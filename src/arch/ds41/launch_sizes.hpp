// Xenithium · ds41 launch sizes: the global range of every SYCL launch in the ds41 device code, as plain functions of the call shape.
// HOST ONLY (no SYCL types). Used by tests/host/ds41_launch_sizes.cpp to find every launch whose global range can pass INT_MAX
// (2,147,483,647 work-items) for up to 1M-token contexts and 8 slots, and to check the hard Level Zero limit (group count per
// dimension <= 2^32 - 1).
//
// Why it matters: icpx compiles SYCL id queries with -fsycl-id-queries-range=int by default. A launch whose global range (or
// the product of its dimensions) exceeds INT_MAX then throws "compiled with -fsycl-id-queries-range=int, but the range/offset
// exceeds int" (seen on card 8b, 5 Dec 2026, GemmK of wq_b with 1,724 rows: 1,724 x 32,768 x 128 = 7.2e9). The ds41 device code
// is therefore built with -fsycl-id-queries-range=size_t (src/CMakeLists.txt, tests/ds41_e2e_build.sh, tools/ds41_m2/build.sh) and
// src/kernels/ds41/id_range_guard.hpp refuses to compile a launch TU without it.
//
// Each function mirrors the range expression at its launch site (named in the comment). When a launch is added or changed, change
// its function here; the test lists every parallel_for<Name> of the sources and fails when this table does not cover it.
// Our port on Xenithium (Niluthon, Apache-2.0).
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "ds41/trunk_xmx_layout.hpp"

namespace xenithium::arch::ds41::launch {

inline constexpr uint64_t kIntMax = 2147483647ull;    // what -fsycl-id-queries-range=int allows
inline constexpr uint64_t kGroupMax = 4294967295ull;  // Level Zero: group count per dimension (uint32)

// mirrored constants (the test static_asserts the ones that live in headers it can include)
inline constexpr uint64_t kWg = 128;        // forward_ops.cpp kWg, attn kWG, kPrepWG, moe / router kItems
inline constexpr uint64_t kHcItems = 256;   // kernels/ds41/hc.cpp kItems
inline constexpr uint64_t kSelItems = 1024; // kernels/attention/topk_wg.hpp
inline constexpr uint64_t kColsPerGroup = 4, kExpertsPerGroup = 4, kMoeTile = 16;
inline constexpr uint64_t kD = 512, kWindow = 128, kHG = 16;

// one launch: global range g0 x g1 (g1 = 1 for 1-D), local l0 x l1 (1 x 1 for a plain range<>)
struct Range {
  const char *kernel;
  uint64_t g0, g1, l0, l1;
  uint64_t items() const { return g0 * g1; }
  uint64_t groups0() const { return (g0 + l0 - 1) / l0; }
  uint64_t groups1() const { return (g1 + l1 - 1) / l1; }
};
inline Range r1(const char *k, uint64_t g, uint64_t l = 1) { return {k, g, 1, l, 1}; }
inline Range r2(const char *k, uint64_t g0, uint64_t g1, uint64_t l0 = 1, uint64_t l1 = 1) { return {k, g0, g1, l0, l1}; }

// ---- src/arch/ds41/forward_ops.cpp ----------------------------------------------------------------------------------------------
inline Range embed_expand(uint64_t rows, uint64_t hidden) { return r2("EmbedK", rows, hidden); }
// c693 TP4: rows already gathered on the host into embed_rows -> the same [rows][hidden] fan-out
inline Range embed_expand_rows(uint64_t rows, uint64_t hidden) { return r2("EmbedRowsK", rows, hidden); }
inline Range rmsnorm(uint64_t rows) { return r1("RmsK", rows * kWg, kWg); }
// c743 / c735: the Q8_0 head (4 rows a pass, 2 columns a sub-group, 4 sub-groups a work-group of 64)
inline Range head_q8(uint64_t rows, uint64_t n) { return r1("HeadQ8K", ((n + 7) / 8) * ((rows + 3) / 4) * 64, 64); }
inline Range gemm_bf16(uint64_t rows, uint64_t n) { return r2("GemmK", rows, n * kWg, 1, kWg); }
inline Range gemm_bf16_grouped(uint64_t rows, uint64_t groups, uint64_t ng) { return r2("GemmGK", rows, groups * ng * kWg, 1, kWg); }
inline Range fq_fp8_rows_bf16(uint64_t rows, uint64_t n) { return r2("FqBf16K", rows, n / 32); }
inline Range fq_fp8_rows_f32(uint64_t rows, uint64_t n) { return r2("FqF32K", rows, n / 32); }
inline Range round_bf16_f32(uint64_t n) { return r1("RoundK", n); }
inline Range ring_seed(uint64_t n) { return r2("RingK", n < kWindow ? n : kWindow, kD); }

// ---- src/kernels/ds41/attn_prep.cpp ----------------------------------------------------------------------------------------------
inline Range attn_q_rope(uint64_t tokens, uint64_t heads) { return r1("AttnQRopeK", tokens * heads); }
inline Range attn_kv_prep(uint64_t tokens) { return r1("AttnKvPrepK", tokens * kWg, kWg); }
inline Range dspark_rope_table_fill(uint64_t tokens) { return r1("DsparkRopeTableK", (tokens < kWindow ? tokens : kWindow) * 32ull); }
inline Range attn_kv_prep_dspark3(uint64_t tokens) { return r1("AttnKvPrepDspark3K", 3ull * (tokens < kWindow ? tokens : kWindow) * kWg, kWg); }
inline Range attn_compress(uint64_t groups) { return r1("AttnCompressK", groups * kWg, kWg); }
inline Range attn_comp_state_save(uint64_t tokens_in_tail) { return r2("AttnCompStateK", tokens_in_tail, kD); }

// ---- src/kernels/ds41/kv_fp4.cpp (c715) ----
inline Range attn_kv_fp4_encode(uint64_t rows, bool kv) { return r1("AttnKvFp4EncK", rows * (kv ? 32 : 4)); }
inline Range attn_core_merge_parts(uint64_t tokens, uint64_t hgroups) { return r1("AttnCoreMergePartsK", tokens * hgroups * kWg, kWg); }
inline Range attn_idx_topk_merge(uint64_t tokens) { return r1("AttnIdxTopkMergeK", tokens * kSelItems, kSelItems); }

// ---- src/kernels/ds41/attn_index.cpp ---------------------------------------------------------------------------------------------
inline Range attn_idx_key(uint64_t groups) { return r1("AttnIdxKeyK", groups * kWg, kWg); }
inline Range attn_idx_q(uint64_t tokens, uint64_t idx_heads, uint64_t idx_dim) { return r1("AttnIdxQK", tokens * idx_heads * idx_dim, idx_dim); }
inline Range attn_idx_score(uint64_t tokens, uint64_t rows) { return r1("AttnIdxScoreK", tokens * ((rows + kWg - 1) / kWg) * kWg, kWg); }
inline Range attn_idx_block_select(uint64_t tokens) { return r1("AttnIdxBlockSelK", tokens * kSelItems, kSelItems); }
inline Range attn_idx_select(uint64_t tokens) { return r1("AttnIdxSelK", tokens * kSelItems, kSelItems); }

// ---- src/kernels/ds41/attn_index_fast.cpp (c509 port, XEN_DS41_IDX_FAST default ON): the same shapes as the old kernels ----
inline Range attn_idx_score_fast(uint64_t tokens, uint64_t rows) { return r1("AttnIdxScoreFastK", tokens * ((rows + kWg - 1) / kWg) * kWg, kWg); }
inline Range attn_idx_block_select_fast(uint64_t tokens) { return r1("AttnIdxBlkFastK", tokens * kSelItems, kSelItems); }
inline Range attn_idx_select_fast(uint64_t tokens) { return r1("AttnIdxSelFastK", tokens * kSelItems, kSelItems); }

// ---- src/kernels/ds41/attn_core.cpp ----------------------------------------------------------------------------------------------
inline Range attn_core_part(uint64_t tokens, uint64_t hgroups, uint64_t nsplit) { return r1("AttnCorePartK", tokens * hgroups * nsplit * kWg, kWg); }
inline Range attn_core_merge(uint64_t tokens, uint64_t hgroups) { return r1("AttnCoreMergeK", tokens * hgroups * kWg, kWg); }

// ---- src/kernels/ds41/attn_core_fast.cpp (ds-22 port, XEN_DS41_CORE_FAST default ON): the part kernel is work-group
// 256 (2 dims x 16 heads per item); the merge is the old merge_item at work-group 128 ----
inline Range attn_core_part_fast(uint64_t tokens, uint64_t hgroups, uint64_t nsplit) { return r1("AttnCorePartFastK", tokens * hgroups * nsplit * 256, 256); }
inline Range attn_core_merge_fast(uint64_t tokens, uint64_t hgroups) { return r1("AttnCoreMergeFastK", tokens * hgroups * kWg, kWg); }

// ---- c733 decode kernels: src/kernels/ds41/attn_core_dec.cpp (same shapes as the fast core; the fused variant has no merge launch) and attn_small_dec.cpp ----
inline Range attn_core_part_dec(uint64_t tokens, uint64_t hgroups, uint64_t nsplit) { return r1("AttnCoreDecK", tokens * hgroups * nsplit * 256, 256); }
inline Range attn_core_merge_dec(uint64_t tokens, uint64_t hgroups) { return r1("AttnCoreDecMergeK", tokens * hgroups * kWg, kWg); }
// c754 XEN_DS41_EXT_ATTN (kernels/ds41/attn_core_mla.cpp): only launched for 1 .. 8 rows; the partial pass is one work-group of 16 items per (token, split), the merge 4 work-groups of 256 per token
inline Range attn_mla_part(uint64_t rows, uint64_t nsplit) { const uint64_t r = rows < 8 ? rows : 8; return r1("AttnCoreMlaK", r * nsplit * 16, 16); }
inline Range attn_mla_merge(uint64_t rows) { const uint64_t r = rows < 8 ? rows : 8; return r1("AttnCoreMlaMergeK", r * 4 * 256, 256); }
inline Range attn_idx_key_dec(uint64_t groups) { return r1("AttnIdxKeyDecK", groups * kWg, kWg); }
inline Range attn_idx_q_dec(uint64_t tokens, uint64_t idx_heads, uint64_t idx_dim) { return r1("AttnIdxQDecK", tokens * idx_heads * idx_dim, idx_dim); }
inline Range attn_compress_dec(uint64_t groups) { return r1("AttnCompressDecK", groups * kWg, kWg); }

// ---- src/kernels/ds41/hc.cpp -----------------------------------------------------------------------------------------------------
inline Range hc_partial(uint64_t rows, uint64_t nsplit) { return r2("Ds41HcPartial", rows, nsplit * kHcItems, 1, kHcItems); }
// c693 TP4 row-sliced mixer: only mcount rows of fn per card, partial [rows][nsplit][mcount + 1]
inline Range hc_partial_rows(uint64_t rows, uint64_t nsplit) { return r2("Ds41HcPartialRows", rows, nsplit * kHcItems, 1, kHcItems); }
inline Range hc_rows_finish(uint64_t rows) { return r1("Ds41HcRowsFinish", rows); }
inline Range hc_finish_mixes(uint64_t rows) { return r1("Ds41HcFinishMixes", rows); }
inline Range hc_finish(uint64_t rows) { return r1("Ds41HcFinish", rows); }
inline Range hc_pre(uint64_t rows, uint64_t hidden) { return r2("Ds41HcPre", rows, hidden); }
inline Range hc_post(uint64_t rows, uint64_t hidden) { return r2("Ds41HcPost", rows, hidden); }

// ---- src/kernels/ds41/router.cpp -------------------------------------------------------------------------------------------------
inline Range router_scores(uint64_t rows, uint64_t n_experts) { return r2("Ds41RouterScores", rows, ((n_experts + kExpertsPerGroup - 1) / kExpertsPerGroup) * kWg, 1, kWg); }
inline Range router_select(uint64_t rows) { return r1("Ds41RouterSelect", rows); }
// c734 XEN_DS41_ROUTER_FAST (kernels/ds41/router.cpp router_fast_t / router_select_par): one expert per work-group of 128 at the finest split (epg 1), select = 1 group per row
inline Range router_fast(uint64_t rows, uint64_t n_experts) { return r2("Ds41RouterFast", rows, n_experts * kWg, 1, kWg); }
inline Range router_select_par(uint64_t rows) { return r1("Ds41RouterSelectPar", rows * kWg, kWg); }
// c732 XEN_DS41_HC_NORM (kernels/ds41/hc_norm_fused.cpp): rows x (nsplit + 1) work-groups of the widest WG (1024)
inline Range hc_norm_fused(uint64_t rows, uint64_t nsplit) { return r2("HcNormFused", rows, (nsplit + 1) * 1024, 1, 1024); }
// c738 wo_tile_copy (in-place repack copy-back): one item per byte, a chunk is at most the largest wo matrix slice
inline Range wo_copy(uint64_t bytes) { return r1("WoCopyK", bytes); }

// ---- src/kernels/ds41/moe.cpp ----------------------------------------------------------------------------------------------------
inline Range moe_gate_up(uint64_t rows, uint64_t topk, uint64_t nc) { return r2("Ds41MoeGateUp", rows * topk, (nc / kMoeTile) * kWg, 1, kWg); }
inline Range moe_down(uint64_t rows, uint64_t hidden) { return r2("Ds41MoeDown", rows, (hidden / kMoeTile) * kWg, 1, kWg); }
inline Range shared_gate_up(uint64_t rows, uint64_t nc) { return r2("Ds41SharedGateUp", rows, (nc / kColsPerGroup) * kWg, 1, kWg); }
inline Range shared_down(uint64_t rows, uint64_t hidden) { return r2("Ds41SharedDown", rows, (hidden / kColsPerGroup) * kWg, 1, kWg); }

// ---- c542..c545 fast paths (default on unless noted): fused hc, grouped MoE (prefill >= 8 rows), fp8 GEMM, fused act quant -------------------------------
// HcPartialT<RB, POST> takes RB rows per work-group; RB = 1 is the worst case (most groups).
inline Range hc_partial_t(uint64_t rows, uint64_t nsplit) { return r2("HcPartialT", rows, nsplit * kHcItems, 1, kHcItems); }
inline Range hc_finish4(uint64_t rows) { return r1("HcFinish4", rows * 16, 16); }
inline Range hc_pre_finish(uint64_t rows, uint64_t hidden) { return r2("HcPreFinish", rows, ((hidden + kHcItems - 1) / kHcItems + 1) * kHcItems, 1, kHcItems); }
inline Range hc_post_round_y(uint64_t rows, uint64_t hidden) { return r2("Ds41HcPostRy", rows, hidden); }
inline Range gemm_fp8(uint64_t rows, uint64_t n) { return r2("GemmFp8K", rows, n * kWg, 1, kWg); }
inline Range fq_bf16_to(uint64_t rows, uint64_t n) { return r2("FqBf16ToK", rows, n / 32); }
inline Range fq_f32_2(uint64_t rows_a, uint64_t rows_b, uint64_t n) { return r2("FqF32K2", rows_a + rows_b, n / 32); }
inline constexpr uint64_t kMoeBuildItems = 512;  // moe.cpp kBuildItems
inline Range moe_group_build() { return r1("Ds41MoeGroupBuild", kMoeBuildItems, kMoeBuildItems); }
inline Range moe_group_zero(uint64_t rows, uint64_t topk, uint64_t nc) { return r1("Ds41MoeGroupZero", rows * topk * nc); }
inline Range moe_gu_grouped(uint64_t rows, uint64_t topk, uint64_t n_routed, uint64_t nc) { return r2("Ds41MoeGuGrouped", std::max<uint64_t>(1, std::min(rows * topk, n_routed)), (nc / kMoeTile) * kWg, 1, kWg); }
inline Range moe_dn_grouped(uint64_t rows, uint64_t topk, uint64_t n_routed, uint64_t hidden) { return r2("Ds41MoeDnGrouped", std::max<uint64_t>(1, std::min(rows * topk, n_routed)), (hidden / kMoeTile) * kWg, 1, kWg); }
inline Range moe_dn_combine(uint64_t rows, uint64_t hidden) { return r1("Ds41MoeDnCombine", rows * hidden); }

// ---- src/kernels/ds41/iqk.cpp (compact IQ experts; sub-group 16, topk <= 8) ------------------------------------------------------
inline constexpr uint64_t kIqSg = 16;
inline Range iq_quant_rows(uint64_t rows, uint64_t K) { return r1("IqQuantRows", rows * (K / 32)); }
inline Range iq_moe_gate_up(uint64_t rows, uint64_t topk, uint64_t inter) { return r2("IqMoeGateUp", rows * topk, (inter / 8) * 8 * kIqSg, 1, 8 * kIqSg); }
inline Range iq_moe_gate_up_q8(uint64_t rows, uint64_t topk, uint64_t inter) { return r2("IqMoeGateUpQ8", rows * topk, (inter / 32) * 32 * kIqSg, 1, 32 * kIqSg); }
inline Range iq_moe_down(uint64_t rows, uint64_t topk, uint64_t hidden) { return r2("IqMoeDown", rows, (hidden / 4) * (4 * topk * kIqSg), 1, 4 * topk * kIqSg); }
inline Range iq_moe_down_q8(uint64_t rows, uint64_t topk, uint64_t hidden) { return r2("IqMoeDownQ8", rows, (hidden / 4) * (4 * topk * kIqSg), 1, 4 * topk * kIqSg); }
inline Range iq_gemv_rows(uint64_t N) { return r1("IqGemvRows", (N / 8) * 8 * kIqSg, 8 * kIqSg); }
inline Range iq_gemv_q8(uint64_t N) { return r1("IqGemvQ8", (N / 8) * 8 * kIqSg, 8 * kIqSg); }
// ---- src/kernels/ds41/iqk_xmx.cpp: the ESIMD XMX launches (c681 prefill). Thread counts as launched; global size is rounded up to kWg = 4.
// IqXmx: one thread per (32 activation rows, 16 output columns) of the [M x N] product.
// PfGather: (padded slot, hidden sub-block of 32). PfGateUp: (32-row tile, 32 inter columns). PfDown: (32-row tile, 16 hidden columns).
// PfCombine: (token, hidden column). `slots` is the padded slot count S (a multiple of 32), `tiles` = S / 32.
inline Range pf_gather(uint64_t slots, uint64_t hidden) { return r2("PfGather", slots, hidden / 32); }
inline Range pf_gate_up(uint64_t tiles, uint64_t inter) { return r2("PfGateUp", tiles * (inter / 32), 1, 4, 1); }
inline Range pf_down(uint64_t tiles, uint64_t hidden) { return r2("PfDown", tiles * (hidden / 16), 1, 4, 1); }
// ---- src/arch/ds41/forward_ops.cpp: Engram gate (layers 1 and 14) -------------------------------------------------------------------
inline Range engram_gate(uint64_t rows, uint64_t hc) { return r2("EngramGateK", rows, hc * kWg, 1, kWg); }


// ---- src/kernels/ds41/iqk_xmx.cpp (c677 grouped-MoE prefill XMX kernels; prefill-only, source/model coverage) ----------------
inline Range iq_xmx(uint64_t M, uint64_t N) {
  const uint64_t items = (M / 32) * (N / 16);
  return r1("IqXmx", (items + 3) / 4 * 4, 4);
}
inline uint64_t iq_pf_slots(uint64_t T, uint64_t topk, uint64_t E) {
  const uint64_t pairs = T * topk;
  return (pairs + 32 * std::min<uint64_t>(E, pairs) + 31) / 32 * 32;
}
inline Range pf_gather(uint64_t T, uint64_t topk, uint64_t E, uint64_t hidden) {
  const uint64_t S = iq_pf_slots(T, topk, E);
  return r2("PfGather", S, hidden / 32);
}
inline Range pf_gate_up(uint64_t T, uint64_t topk, uint64_t E, uint64_t inter) {
  const uint64_t ntile = iq_pf_slots(T, topk, E) / 32, items = ntile * (inter / 32);
  return r1("PfGateUp", (items + 3) / 4 * 4, 4);
}
inline Range pf_down(uint64_t T, uint64_t topk, uint64_t E, uint64_t hidden) {
  const uint64_t ntile = iq_pf_slots(T, topk, E) / 32, items = ntile * (hidden / 16);
  return r1("PfDown", (items + 3) / 4 * 4, 4);
}
inline Range pf_combine(uint64_t T, uint64_t hidden) { return r2("PfCombine", T, hidden); }

// ---- src/kernels/ds41/iq_pf_tp.cpp (c763 grouped MoE prefill on the TP4 slices; XEN_DS41_PF_MOE, prompt chunks only) ----------------------------------------
// The ESIMD launches are sized for the WORST tile count (pairs / 32 + min(E, pairs) + 1; threads of tiles past the real count exit at once), rounded up to 4.
inline uint64_t pf_tp_max_tiles(uint64_t rows, uint64_t topk, uint64_t E) { const uint64_t p = rows * topk; return p / 32 + std::min<uint64_t>(E, p) + 1; }
inline Range pf_tp_gate_up(uint64_t rows, uint64_t topk, uint64_t E, uint64_t nc) {  // (tile, 16 columns of gate | up)
  const uint64_t items = pf_tp_max_tiles(rows, topk, E) * (2 * nc / 16);
  return r1("PfTpGateUpK", (items + 3) / 4 * 4, 4);
}
inline Range pf_tp_down(uint64_t rows, uint64_t topk, uint64_t E, uint64_t hc) {  // (tile, 16 output rows of the slice)
  const uint64_t items = pf_tp_max_tiles(rows, topk, E) * (hc / 16);
  return r1("PfTpDownK", (items + 3) / 4 * 4, 4);
}
// c823: the int8 XMX copies (same tile geometry): quantiser = one work-item per (tile slot, 8 sub-blocks), rounded up to 8
inline Range pf_q8_quant(uint64_t rows, uint64_t topk, uint64_t E, uint64_t K) { const uint64_t items = pf_tp_max_tiles(rows, topk, E) * 32 * (K / 256); return r1("PfQ8QuantK", (items + 7) / 8 * 8, 8); }
inline Range pf_q8_gate_up(uint64_t rows, uint64_t topk, uint64_t E, uint64_t nc) { const uint64_t items = pf_tp_max_tiles(rows, topk, E) * (2 * nc / 16); return r1("PfQ8GateUpK", (items + 3) / 4 * 4, 4); }
inline Range pf_q8_down(uint64_t rows, uint64_t topk, uint64_t E, uint64_t hc) { const uint64_t items = pf_tp_max_tiles(rows, topk, E) * (hc / 16); return r1("PfQ8DownK", (items + 3) / 4 * 4, 4); }
inline Range pf_q8_combine(uint64_t rows, uint64_t hc) { return r1("PfQ8CombineK", rows * hc, 1); }
// tools/ds41_serve/iq/inc/iq_pf_exact.hpp (c763 EXACT grouped MoE, KC = 8 columns per work-group, 16 lanes per column): nd_range of (tile x nc/KC) groups of KC*16 items
inline Range pf_ex_gate_up(uint64_t rows, uint64_t topk, uint64_t E, uint64_t nc, uint64_t kc = 8) { return r1("PfExGateUpK", pf_tp_max_tiles(rows, topk, E) * (nc / kc) * kc * 16, kc * 16); }
inline Range pf_ex_down(uint64_t rows, uint64_t topk, uint64_t E, uint64_t hc, uint64_t kc = 8) { return r1("PfExDownK", pf_tp_max_tiles(rows, topk, E) * (hc / kc) * kc * 16, kc * 16); }
// c797: the tile-repacked (XEN_DS41_IQ_FAST) copies of the two exact prefill kernels: same launch geometry
inline Range pf_ex_gate_up_fast(uint64_t rows, uint64_t topk, uint64_t E, uint64_t nc, uint64_t kc = 8) { return r1("PfExGateUpFastK", pf_tp_max_tiles(rows, topk, E) * (nc / kc) * kc * 16, kc * 16); }
inline Range pf_ex_down_fast(uint64_t rows, uint64_t topk, uint64_t E, uint64_t hc, uint64_t kc = 8) { return r1("PfExDownFastK", pf_tp_max_tiles(rows, topk, E) * (hc / kc) * kc * 16, kc * 16); }
inline Range pf_tp_act(uint64_t rows, uint64_t topk, uint64_t nc) { return r1("PfTpActK", rows * topk * nc, 1); }
inline Range pf_tp_combine(uint64_t rows, uint64_t hc) { return r1("PfTpCombineK", rows * hc, 1); }
// src/kernels/ds41/trunk_xmx.cpp (c691 dense fp8 GEMM on XMX; c763 XEN_DS41_PF_TRUNK for TP4 prompt chunks): one thread per (tile rows, tile columns)
// with the c840 auto tile (ds41/trunk_xmx_layout.hpp: 32 rows x 32 columns when the grid fills the device, 32 x 16 otherwise; the c691 tile is the
// worst case for the item count), rounded up to 4.
inline Range trunk_xmx(uint64_t rows, uint64_t ncols) {
  const auto t = xenithium::kernels::ds41::trunk_xmx::trunk_tile(static_cast<int>(rows), static_cast<int>(ncols / 16));
  const uint64_t items = ((rows + static_cast<uint64_t>(t.mb) - 1) / static_cast<uint64_t>(t.mb)) * (ncols / 16 / static_cast<uint64_t>(t.nc));
  return r1("TrunkGemmK", (items + 3) / 4 * 4, 4);
}
// c840: the tile kernel (TrunkGemmTileK, src/kernels/ds41/trunk_xmx.cpp): any env / bench tile; the largest item count is the 32-row x 16-column grid
// (a 64 / 96-row tile or a 2 / 4-column tile has fewer work-items), and the k batch does not change the grid.
inline Range trunk_xmx_tile(uint64_t rows, uint64_t ncols) { const uint64_t items = ((rows + 31) / 32) * (ncols / 16); return r1("TrunkGemmTileK", (items + 3) / 4 * 4, 4); }
// src/kernels/ds41/trunk_xmx.cpp (c691 dense fp8 GEMM on XMX; c763 XEN_DS41_PF_TRUNK for TP4 prompt chunks): one thread per (32 rows, 16 output columns), rounded up to 4.
// c840: src/kernels/ds41/idx_xmx.cpp (XEN_DS41_IDX_XMX=1, default off): the full-row bf16-key indexer score on XMX, one thread per (2 tokens, 16-key tile);
// the tile count is padded to a multiple of 4 (work-group), the global range to a multiple of 4. Same shape as attn_idx_score_fast's rows.
inline Range idx_score_xmx(uint64_t tokens, uint64_t width) {
  const uint64_t items = ((tokens + 1) / 2) * ((((width + 15) / 16) + 3) / 4 * 4);
  return r1("IdxScoreXmxK", (items + 3) / 4 * 4, 4);
}
// c840: src/kernels/ds41/attn_core_xmx.cpp (XEN_DS41_CORE_XMX=1, default off): the prefill attention part kernel on XMX, work-group 8 ESIMD threads
// per (token, head group, split) - the same grid as attn_core_part_fast, 8 threads per group instead of 256.
inline Range attn_core_part_xmx(uint64_t tokens, uint64_t hgroups, uint64_t nsplit) { return r1("AttnCoreXmxK", tokens * hgroups * nsplit * 8, 8); }

// ---- the model's shape -----------------------------------------------------------------------------------------------------------
struct Shape {
  uint64_t hidden, hc_mult, heads, head_dim, q_lora, o_groups, o_lora, idx_heads, idx_dim, vocab, n_routed, topk, moe_inter;
  uint64_t hc_nsplit = 20;   // HcShape::nsplit default (kernels/ds41/hc.hpp)
  uint64_t core_nsplit = 10; // attn_core kMaxSplit (forward default is 5; the worst case is 10)
  uint64_t q_dim() const { return heads * head_dim; }
};

// every launch one layer of Forward::layer makes, for a call of `rows` tokens (prefill chunk, or slots x tokens-per-slot in decode).
// `idx_rows` = key rows the indexer scores per token (full variant: ctx / ratio; candidate variant: blocks x 8), 0 = no indexer.
// `comp_groups` = compressed groups finished by the call (rows / ratio at most), `head_rows` = rows that get logits.
inline std::vector<Range> layer_launches(const Shape &s, uint64_t rows, uint64_t idx_rows, uint64_t comp_groups) {
  std::vector<Range> v;
  const uint64_t hg = s.heads / kHG;
  v.push_back(rmsnorm(rows));
  v.push_back(fq_fp8_rows_bf16(rows, s.hidden));
  v.push_back(gemm_bf16(rows, s.q_lora));                    // wq_a
  v.push_back(rmsnorm(rows));
  v.push_back(fq_fp8_rows_bf16(rows, s.q_lora));
  v.push_back(gemm_bf16(rows, s.q_dim()));                   // wq_b  (the launch that failed on card 8b)
  v.push_back(attn_q_rope(rows, s.heads));
  v.push_back(gemm_bf16(rows, s.head_dim));                  // wkv
  v.push_back(attn_kv_prep(rows));
  v.push_back(dspark_rope_table_fill(rows));
  v.push_back(attn_kv_prep_dspark3(rows));
  v.push_back(ring_seed(rows));
  v.push_back(gemm_bf16(rows, kD));                          // comp_wkv / comp_wgate
  v.push_back(attn_compress(comp_groups));
  v.push_back(attn_comp_state_save(rows));
  v.push_back(attn_compress_dec(comp_groups));  // c733 XEN_DS41_ATTN_DEC
  v.push_back(attn_idx_key_dec(comp_groups));
  v.push_back(attn_idx_key(comp_groups));
  v.push_back(attn_kv_fp4_encode(comp_groups, true));  // c715 XEN_DS41_KV_FP4
  v.push_back(attn_kv_fp4_encode(comp_groups, false));
  v.push_back(attn_core_merge_parts(rows, hg));  // c715 token split
  v.push_back(attn_idx_topk_merge(rows));
  if (idx_rows) {
    v.push_back(gemm_bf16(rows, s.idx_heads * s.idx_dim));   // idx_wq_b
    v.push_back(gemm_bf16(rows, s.idx_heads));               // idx_weights_proj
    v.push_back(attn_idx_q(rows, s.idx_heads, s.idx_dim));
    v.push_back(attn_idx_q_dec(rows, s.idx_heads, s.idx_dim));
    v.push_back(attn_idx_score(rows, idx_rows));
    v.push_back(attn_idx_block_select(rows));
    v.push_back(attn_idx_select(rows));
    v.push_back(idx_score_xmx(rows, idx_rows));          // c840 XEN_DS41_IDX_XMX (default off) replaces the score above for full-row bf16-key calls
    v.push_back(attn_idx_score_fast(rows, idx_rows));    // XEN_DS41_IDX_FAST (default ON) replaces the three above; same ranges
    v.push_back(attn_idx_block_select_fast(rows));
    v.push_back(attn_idx_select_fast(rows));
  }
  v.push_back(attn_core_part(rows, hg, s.core_nsplit));
  v.push_back(attn_core_merge(rows, hg));
  v.push_back(attn_core_part_fast(rows, hg, s.core_nsplit));    // XEN_DS41_CORE_FAST (default ON) replaces the two above; same shape, part kernel at work-group 256
  v.push_back(attn_core_merge_fast(rows, hg));
  v.push_back(attn_core_part_xmx(rows, hg, s.core_nsplit));    // c840 XEN_DS41_CORE_XMX (default off) replaces the part kernel for prefill bf16-pool calls; same partials, shared merge
  v.push_back(attn_core_part_dec(rows, hg, s.core_nsplit));  // c733 XEN_DS41_ATTN_DEC replaces the two above
  v.push_back(attn_core_merge_dec(rows, hg));
  v.push_back(attn_mla_part(rows, s.core_nsplit > 10 ? s.core_nsplit : 10));  // the engine launches kExtSplits = 10 splits (the scratch is sized for them)  // c754 XEN_DS41_EXT_ATTN replaces the core part + merge on decode / verify / drafter rows
  v.push_back(attn_mla_merge(rows));
  v.push_back(gemm_bf16_grouped(rows, s.o_groups, s.o_lora));  // wo_a
  v.push_back(fq_fp8_rows_bf16(rows, s.o_groups * s.o_lora));
  v.push_back(gemm_bf16(rows, s.hidden));                    // wo_b
  v.push_back(hc_partial(rows, s.hc_nsplit));
  v.push_back(hc_partial_rows(rows, s.hc_nsplit));  // c693 TP4 row-sliced mixer (replaces hc_partial on the TP4 path)
  v.push_back(hc_rows_finish(rows));
  v.push_back(hc_finish_mixes(rows));
  v.push_back(hc_finish(rows));
  v.push_back(hc_pre(rows, s.hidden));
  v.push_back(hc_post(rows, s.hidden));
  v.push_back(router_scores(rows, s.n_routed));
  v.push_back(router_select(rows));
  v.push_back(router_fast(rows, s.n_routed));
  v.push_back(router_select_par(rows));
  v.push_back(hc_norm_fused(rows, s.hc_nsplit));
  v.push_back(wo_copy(s.hidden * s.o_groups * s.o_lora));
  v.push_back(moe_gate_up(rows, s.topk, s.moe_inter));
  v.push_back(fq_fp8_rows_f32(rows * s.topk, s.moe_inter));
  v.push_back(moe_down(rows, s.hidden));
  v.push_back(shared_gate_up(rows, s.moe_inter));
  v.push_back(fq_fp8_rows_f32(rows, s.moe_inter));
  v.push_back(shared_down(rows, s.hidden));
  v.push_back(round_bf16_f32(rows * s.hidden));
  return v;
}
// embed and the head (Forward::run): embed over `rows`, the head GEMM over `head_rows` x vocab
inline std::vector<Range> edge_launches(const Shape &s, uint64_t rows, uint64_t head_rows) {
  std::vector<Range> v = {embed_expand(rows, s.hidden), embed_expand_rows(rows, s.hidden), rmsnorm(head_rows), hc_pre(head_rows, s.hidden), gemm_bf16(head_rows, s.vocab), head_q8(head_rows, s.vocab)};
  // optional paths: the Engram gate (XEN_DS41_ENGRAM) and the compact IQ experts (XEN_DS41_IQ), whose launches replace moe_gate_up / moe_down
  v.push_back(engram_gate(rows, s.hc_mult));
  v.push_back(hc_partial_t(rows, s.hc_nsplit));
  v.push_back(hc_finish4(rows));
  v.push_back(hc_pre_finish(rows, s.hidden));
  v.push_back(hc_post_round_y(rows, s.hidden));
  v.push_back(gemm_fp8(rows, s.vocab));
  v.push_back(fq_bf16_to(rows, s.hidden));
  v.push_back(fq_f32_2(rows * s.topk, rows, s.moe_inter));
  v.push_back(moe_group_build());
  // c677 XMX grouped-MoE prefill kernels (iqk_xmx.cpp; T = rows, shape from the model)
  v.push_back(iq_xmx(rows, s.moe_inter));
  v.push_back(pf_gather(rows, s.topk, s.n_routed, s.hidden));
  v.push_back(pf_gate_up(rows, s.topk, s.n_routed, s.moe_inter));
  v.push_back(pf_down(rows, s.topk, s.n_routed, s.hidden));
  v.push_back(pf_combine(rows, s.hidden));
  v.push_back(moe_group_zero(rows, s.topk, s.moe_inter));
  v.push_back(moe_gu_grouped(rows, s.topk, s.n_routed, s.moe_inter));
  v.push_back(moe_dn_grouped(rows, s.topk, s.n_routed, s.hidden));
  v.push_back(moe_dn_combine(rows, s.hidden));
  v.push_back(iq_quant_rows(rows, s.hidden));
  v.push_back(iq_moe_gate_up(rows, s.topk, s.moe_inter));
  v.push_back(iq_moe_gate_up_q8(rows, s.topk, s.moe_inter));
  v.push_back(iq_moe_down(rows, s.topk, s.hidden));
  v.push_back(iq_moe_down_q8(rows, s.topk, s.hidden));
  v.push_back(iq_gemv_rows(s.hidden));
  v.push_back(iq_gemv_q8(s.hidden));
  return v;
}
}  // namespace xenithium::arch::ds41::launch
