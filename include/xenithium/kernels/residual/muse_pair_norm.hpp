#pragma once
// Xenithium · fused Muse sublayer epilogue (ESIMD): optional TP2 mailbox sum + centered post-RMSNorm
// + residual add + next-sublayer RMSNorm + optional QAT g256 int8 prequant in a single work-group-per-row launch.
#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/l2_ahead.hpp"

namespace xenithium::kernels {

// The QAT g256 correction of the matmul whose fp32 output a kernel reads (onednn_qat_g256_repack's: out[r][c] += sum_i rs[r][i] corr[i][c]), added by that kernel
// instead of a launch of its own. rs [rows][ng_pad], corr [ng_pad][ld] at the reader's first column, ng <= 32 live groups. rs == nullptr: nothing to add.
struct QatCorrIn {
  const sycl::ext::oneapi::bfloat16 *rs = nullptr, *corr = nullptr;
  int ng = 0, ng_pad = 0, ld = 0;
};

// Fuses up to three Muse sublayer-boundary kernels into one ESIMD launch (ng = n / 256 items per row work-group,
// each item owning one exact 256-column QAT group):
//   1. When wire != nullptr: TP2 mailbox all-reduce of fp32 partials `part` (bf16 or fp32 wire, parity & 1)
//   2. Centered post-RMSNorm (1 + post_gain, post_eps) + bf16 residual add into `res` (in-place)
//   3. Next-sublayer RMSNorm (pre_gain, centered if pre_centered else plain, pre_eps), optionally writing `xn_out`
//   4. When qat_aq != nullptr: per-group (256-col) QAT int8 prequant (`qat_aq`, `qat_sa`, `qat_rs`, `ng_pad`) with
//      zero extra work-group barrier because each work-item holds its full 256-column group in registers.
// Requires: rows >= 1, n >= 256, n % 256 == 0, n / 256 <= 64.
// When wire != nullptr: requires !wire->quad.on(), !wire->split, rows <= wire->rows_max, n <= wire->n_max,
//   wire->inbox != nullptr, wire->peer_inbox != nullptr, wire->error != nullptr.
// When qat_aq != nullptr: requires qat_sa != nullptr, qat_rs != nullptr, ng_pad >= n / 256.
// At least one of xn_out or qat_aq must be non-null.
sycl::event muse_pair_post_norm_rmsnorm_qat(
    sycl::queue &q,
    const float *part,
    const PairRowsWire *wire,
    int parity,
    sycl::ext::oneapi::bfloat16 *res,
    const sycl::ext::oneapi::bfloat16 *post_gain,
    const sycl::ext::oneapi::bfloat16 *pre_gain,
    int n,
    float post_eps,
    float pre_eps,
    int rows,
    bool pre_centered,
    sycl::ext::oneapi::bfloat16 *xn_out,
    int8_t *qat_aq,
    float *qat_sa,
    sycl::ext::oneapi::bfloat16 *qat_rs,
    int ng_pad,
    const QatCorrIn &corr = {},           // reduce-scatter wire only; its rs may be qat_rs (same ng_pad)
    const L2AheadSet *ahead = nullptr);  // from an L2AheadPool; reduce-scatter wire only: prefetched by the items that have no block to exchange


// ---- TP4 prefill lane exchange (copy-engine transport; see engine_model.cpp lane_exchange) ----
// A row "blob" = n int8 codes (+127 bias) then n/32 bf16 scales: exactly the int8-g32 wire's payload, row-contiguous.
constexpr size_t muse_lane_stride(int n) { return static_cast<size_t>(n) + static_cast<size_t>(n / 32) * 2; }
// part (fp32 [rows][n]) -> blob rows (same quantisation as the in-kernel int8 wire). dep: an earlier event the stores must follow.
sycl::event muse_lane_quant(sycl::queue &q, const float *part, int rows, int n, uint8_t *blob, const sycl::event *dep);
sycl::event muse_lane_quant(sycl::queue &q, const sycl::ext::oneapi::bfloat16 *part, int rows, int n, uint8_t *blob, const sycl::event *dep);
// pair = deq(own) + deq(peer) (fp32), re-quantised into out (hop 2's payload).
sycl::event muse_lane_pair_requant(sycl::queue &q, int rows, int n, const uint8_t *own, const uint8_t *peer, uint8_t *out, const sycl::event *dep);
// One work-item spins until *flag == expect, then fences. Bounded: a timeout sets error[0] (sticky; later waits return at once), and the
// caller must read it before it uses anything computed after the wait.
sycl::event muse_lane_wait(sycl::queue &q, uint32_t *flag, uint32_t expect, uint32_t *error);
// The fused epilogue of muse_pair_post_norm_rmsnorm_qat with the sum taken from two blobs: deq(own) + deq(peer).
sycl::event muse_lane_post_norm_rmsnorm_qat(
    sycl::queue &q, const uint8_t *own, const uint8_t *peer, sycl::ext::oneapi::bfloat16 *res,
    const sycl::ext::oneapi::bfloat16 *post_gain, const sycl::ext::oneapi::bfloat16 *pre_gain, int n, float post_eps,
    float pre_eps, int rows, bool pre_centered, sycl::ext::oneapi::bfloat16 *xn_out, int8_t *qat_aq, float *qat_sa,
    sycl::ext::oneapi::bfloat16 *qat_rs, int ng_pad);

// ---- TP4 reduce-scatter / all-gather exchange: 1.5 x the blob per card on the links, where the two full hops take 2 x ----
// Quarter j of the columns is summed on card j. A lane's buffers hold four quarter blobs, [quarter or source card][row][n / 4 codes, scales].
// quant: the three other cards' quarters of part -> send (quarter j at j). Each goes to card j's recv, at this card's index.
sycl::event muse_rs_quant(sycl::queue &q, const float *part, int rows, int n, int card, uint8_t *send, const sycl::event *dep);
sycl::event muse_rs_quant(sycl::queue &q, const sycl::ext::oneapi::bfloat16 *part, int rows, int n, int card, uint8_t *send, const sycl::event *dep);
// sum: this card's own quarter (fp32) + the three received -> quantised into out (at this card's index); copied to every card's gather buffer.
sycl::event muse_rs_sum(sycl::queue &q, const float *part, int rows, int n, int card, const uint8_t *recv, uint8_t *out, const sycl::event *dep);
sycl::event muse_rs_sum(sycl::queue &q, const sycl::ext::oneapi::bfloat16 *part, int rows, int n, int card, const uint8_t *recv, uint8_t *out, const sycl::event *dep);
// muse_lane_wait on the three other cards' flags (flags[4 * source card]).
sycl::event muse_lane_wait3(sycl::queue &q, uint32_t *flags, int card, uint32_t expect, uint32_t *error);
// The four quarter blobs as plain bf16 rows [rows][n].
sycl::event muse_rs_out(sycl::queue &q, const uint8_t *own, const uint8_t *recv, int card, int rows, int n, sycl::ext::oneapi::bfloat16 *out);
// The epilogue with the sum from the four quarter blobs: this card's in own, the others in recv.
sycl::event muse_rs_post_norm_rmsnorm_qat(
    sycl::queue &q, const uint8_t *own, const uint8_t *recv, int card, sycl::ext::oneapi::bfloat16 *res, const sycl::ext::oneapi::bfloat16 *post_gain,
    const sycl::ext::oneapi::bfloat16 *pre_gain, int n, float post_eps, float pre_eps, int rows, bool pre_centered, sycl::ext::oneapi::bfloat16 *xn_out,
    int8_t *qat_aq, float *qat_sa, sycl::ext::oneapi::bfloat16 *qat_rs, int ng_pad);
// The decode form for the drafter: pair_reduce's four-card sum of 6656 columns by one hop to each block's owner card and one back, int8 codes per
// 32 columns (the slots of the same PairWire, left empty again). Every card writes the same out bits.
sycl::event muse_pair_reduce_rs(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity, sycl::ext::oneapi::bfloat16 *out,
                                const L2AheadSet *ahead = nullptr);  // from an L2AheadPool: prefetched by 64 items of its own

}  // namespace xenithium::kernels
