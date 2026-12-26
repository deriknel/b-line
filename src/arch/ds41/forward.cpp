// Xenithium · ds41 runtime: the forward skeleton. See forward.hpp. Compile-only until the M2 GPU window.
// Our port on Niluthon's Xenithium (Apache-2.0); the op order follows the DeepSeek-V4.1 reference model.py (MIT).
#include "forward.hpp"
#include "arch/ds41/launch_stats.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "attn_args.hpp"
#include "cand_flow.hpp"
#include "ds41/attn_index_fast.hpp"
#include "ds41/attn.hpp"
#include "attn_ext_switch.hpp"
#include "ds41/head_q8.hpp"
#include "ds41/hc.hpp"
#include "ds41/hc_fused.hpp"
#include "ds41/moe.hpp"
#include "ds41/gemv.hpp"
#include "ds41/gemv_qkv.hpp"
#include "ds41/trunk_dpas.hpp"
#include "ds41/iqk.hpp"
#include "ds41/router.hpp"
#include "ds41/trunk_xmx.hpp"         // c763: c691 dense fp8 GEMM on XMX (+ tiled) for TP4 prompt chunks
#include "ds41/trunk_xmx_layout.hpp"
#include "comp_proj.hpp"
#include "pf_skip.hpp"  // c793
#include "xenithium/rt/graph_policy.hpp"  // c786
#include "forward_ops.hpp"
#include "head_pick_kernel.hpp"
#include "rollback_kernel.hpp"
#include "rollback_plan.hpp"
#include "idx_fast.hpp"
#include "kv_fp4.hpp"
#include "attn_core_fast.hpp"
#include "attn_core_dec.hpp"
#include "gemv_fast.hpp"
#include "wo_tile_switch.hpp"
#include "ds41/wo_tile.hpp"
#include "ds41/hc_norm_fused.hpp"
#include "tp4_sycl.hpp"
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::ds41 {

namespace d = xenithium::arch::deepseek41;
namespace kd = xenithium::kernels::ds41;
namespace A = xenithium::ds41::attn;
namespace cand = xenithium::ds41::cand;
namespace ifast = xenithium::ds41::idx_fast;
namespace cfast = xenithium::ds41::core_fast;
namespace kvfp4 = xenithium::ds41::kvfp4;
using Bf = sycl::ext::oneapi::bfloat16;

namespace {
bool grouped_env() {  // c545: XEN_DS41_MOE_GROUPED, default ON, "0" = the per-pick kernels
  const char *e = std::getenv("XEN_DS41_MOE_GROUPED");
  return !(e && e[0] == '0' && e[1] == '\0');
}
// c734 (default OFF): XEN_DS41_ROUTER_FAST=1, bit identical to the default router
bool router_fast_env() {
  static const bool v = [] { const char *e = std::getenv("XEN_DS41_ROUTER_FAST"); return e && e[0] == '1' && e[1] == '\0'; }();
  return v;
}
[[noreturn]] void fail(const std::string &w) { throw std::runtime_error("ds41 forward: " + w); }
void check_tp_geometry(const d::Config &c, int rk) {  // c757: shared by the constructor (lean plan) and set_tp4 (the exchange)
  if (c.vocab % rk) fail("TP: vocab % ranks != 0");
  if (c.hidden % 256) fail("TP: hidden % 256 != 0");
  if ((c.heads / 16) % rk) fail("TP: (heads / 16) % ranks != 0");
  if (c.q_dim() % rk) fail("TP: q_dim % ranks != 0");
  if (c.o_groups % rk) fail("TP: o_groups % ranks != 0");
}
const Bf *bf(const uint16_t *p) { return reinterpret_cast<const Bf *>(p); }
Bf *bf(uint16_t *p) { return reinterpret_cast<Bf *>(p); }

// c542: the shared expert with bf16 weights (the default: the exact calls this file always made) or, when the layer was uploaded
// DS41_TRUNK=fp8, with the fp8 GEMV kernels (bit identical on the same weights). fp8_mat() is null for every name on the bf16 trunk.
void shared_gate_up(sycl::queue &q, const kd::MoeShape &ms, int R, const uint16_t *xn_q, const LayerWeights &lw, float *sact) {
  ::xenithium::arch::ds41::note_launch();
  const Fp8Mat *w1 = lw.fp8_mat("ffn.shared_experts.w1"), *w3 = lw.fp8_mat("ffn.shared_experts.w3");
  if (w1 || w3) {
    if (!w1 || !w3) fail("layer " + std::to_string(lw.layer) + ": the shared expert's w1 / w3 must both be fp8 or both bf16");
    if (kd::dpas_shared_enabled() && w1->block == 32 && w3->block == 32 && kd::dpas_shared_gate_up(q, ms, R, bf(xn_q), w1->w, w1->s, w3->w, w3->s, sact)) return;  // c747 (XEN_DS41_DPAS_SHARED)
    kd::shared_gate_up_fp8_v2(q, ms, R, bf(xn_q), w1->w, w1->s, w3->w, w3->s, sact);
    return;
  }
  kd::shared_gate_up<Bf, Bf>(q, ms, R, bf(xn_q), bf(lw.sh_w1), bf(lw.sh_w3), sact);
}
void shared_down(sycl::queue &q, const kd::MoeShape &ms, int R, const float *sact, const LayerWeights &lw, float *y) {
  ::xenithium::arch::ds41::note_launch();
  if (const Fp8Mat *w2 = lw.fp8_mat("ffn.shared_experts.w2")) {
    if (kd::dpas_shared_enabled() && w2->block == 32 && kd::dpas_shared_down(q, ms, R, sact, w2->w, w2->s, y)) return;
    kd::shared_down_fp8_v2(q, ms, R, sact, w2->w, w2->s, y);
    return;
  }
  kd::shared_down<Bf>(q, ms, R, sact, bf(lw.sh_w2), y);
}

std::string src_key(const char *kind, int layer) { return std::string(kind) + "." + std::to_string(layer); }
class C542CpuPackK;  // c542: kernel name of the CPU-path pack
class C681WinPrevK;  // c681: the earlier chunks' window rows from the ring into kv_lin
class C554RemotePackK;  // c554: the same pack for the all-cards MoE (a kernel name may name one kernel only)
class C693WinPrevK;    // c693 TP4 chunked prefill: earlier chunks' window rows into kv_lin (same body as C681WinPrevK)
class C555RingRowsK;  // c555: per-row window copies of a verify call
class C555MarkovGatherK;
class C555ArgmaxK;
class C555MainHiddenK;  // c555: mean over the 4 streams entering a DSpark target layer
class C742MainHiddenK;  // c742: the same inside layer_tp4 (a kernel name may name one kernel only)
class C742RingRowsK;    // c742: per-row window copies of a TP4 verify call
class C742MarkovGatherK;
class C742ArgmaxK;
class C742PickK;
class C774RingRowsK;    // c774: per-row window copies of a draft-tree verify call (ancestors at their depth slots)
class C774RemapK;       // c774: selected compressed ids of the tree rows -> stash rows
class C774StreamsK;     // c774: ordered copy streams
class C774LatGatherK;   // c774: the DSpark lattice: Markov embedding rows of a level's expanded nodes
class C774LatScanK;     // c774: top-3 + max + sum of exp over this card's vocab slice
class C774LatMergeK;    // c774: the four cards' top-3 / sums -> the expansion's top-3 and log-sum-exp
class C763ToBf16K;    // c763 bf16 wire: fp32 values that are exact bf16 values -> their bf16 bits
class C763FromBf16K;  // c763 bf16 wire: bf16 bits -> fp32
// c763: exact conversions of the bf16 wire (the values are bf16 values already; RNE of such a value is the value itself)
sycl::event wire_to_bf16(sycl::queue &q, const float *src, uint16_t *dst, int64_t n) {
  return q.parallel_for<C763ToBf16K>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> i) {
    const uint32_t u = sycl::bit_cast<uint32_t>(src[i]);
    dst[i] = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  });
}
sycl::event wire_from_bf16(sycl::queue &q, const uint16_t *src, float *dst, int64_t n) {
  return q.parallel_for<C763FromBf16K>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> i) { dst[i] = sycl::bit_cast<float>(static_cast<uint32_t>(src[i]) << 16); });
}
}  // namespace

// ---- SeqState -------------------------------------------------------------------------------------------------------------------------
SeqState::SeqState(DeviceAllocator &a, const d::Config &c, const std::vector<int> &layers, int64_t max_ctx, DeviceAllocator *host_kv) : fp4_(kvfp4::enabled()) {
  max_ctx_ = max_ctx;  // c774
  std::vector<Arena::Piece> pieces, hpieces;
  if (host_kv && !fp4_) throw std::invalid_argument("XEN_DS41_KV_HOST needs XEN_DS41_KV_FP4=1");
  // c542: a stage cut inside 20..39 keeps a REPLICA of the kv source its layers read (filled by Forward::import_side every call)
  std::vector<int> srcs;
  {
    const auto roles = d::role_table(c);
    for (int l : layers) {
      if (c.is_kv_source(l) && std::find(srcs.begin(), srcs.end(), l) == srcs.end()) srcs.push_back(l);
      const int kf = roles.at(static_cast<size_t>(l)).kv_from;
      if (kf >= 0 && std::find(srcs.begin(), srcs.end(), kf) == srcs.end()) srcs.push_back(kf);
    }
  }
  for (int l : layers) pieces.push_back({src_key("ring", l), static_cast<int64_t>(A::kWindow) * A::kD * 2});
  for (int l : layers) {  // c555: the undo record of a verify call
    pieces.push_back({src_key("rsave", l), static_cast<int64_t>(kMaxVerify) * A::kD * 2});
    if (c.is_kv_source(l) && c.compress_ratios.at(static_cast<size_t>(l)) > 1) pieces.push_back({src_key("csave", l), static_cast<int64_t>(2) * kMaxVerify * A::kD * 4});
  }
  for (int l : srcs) {
    {
      const int ratio = c.compress_ratios.at(static_cast<size_t>(l));
      const int64_t rows = (max_ctx + 63) / 64 * (64 / ratio) + 1 + kMaxVerify;  // whole 64-token pages; c774: + the draft-tree stash rows (stash_row0); c819: also in the nvfp4 / host-KV form
      if (fp4_) {  // c715: nvfp4 rows, 356 B instead of 1280 B
        // c790 XEN_DS41_KV_HOST: the kv rows (720 of the 890 B per token) live in pinned host memory the kernels read over PCIe; the 170 B of index keys stay on the card
        auto &kp = host_kv ? hpieces : pieces;
        kp.push_back({src_key("poolq", l), rows * kvfp4::kKvCodeB});
        kp.push_back({src_key("pools", l), rows * kvfp4::kKvScaleB});
        pieces.push_back({src_key("idxq", l), rows * kvfp4::kIdxCodeB});
        pieces.push_back({src_key("idxs", l), rows * kvfp4::kIdxScaleB});
        pieces.push_back({src_key("tsave", l), kTreeSaveBytesFp4});  // c819
      } else {
        pieces.push_back({src_key("pool", l), rows * A::kD * 2});
        pieces.push_back({src_key("idxk", l), rows * A::kIdxDim * 2});
        pieces.push_back({src_key("tsave", l), kTreeSaveBytes});  // c774
      }
      pieces.push_back({src_key("stkv", l), static_cast<int64_t>(ratio) * A::kD * 4});
      pieces.push_back({src_key("stsc", l), static_cast<int64_t>(ratio) * A::kD * 4});
    }
  }
  arena_ = Arena(a, pieces);
  if (host_kv) harena_ = Arena(*host_kv, hpieces);
  host_ = host_kv != nullptr;
  ring_layers_ = layers;  // c809
  srcs_ = srcs;
  for (int l : srcs) src_ratio_.push_back(c.compress_ratios.at(static_cast<size_t>(l)));
}
// c809: the small state = rings + compressor carry (ratio x 512 f32 kv and score per kv source)
int64_t SeqState::small_bytes() const {
  int64_t b = 0;
  for (size_t i = 0; i < ring_layers_.size(); ++i) b += static_cast<int64_t>(A::kWindow) * A::kD * 2;
  for (int r : src_ratio_) b += 2 * static_cast<int64_t>(r) * A::kD * 4;
  return b;
}
void SeqState::save_small(sycl::queue &q, uint8_t *host) const {
  for (int l : ring_layers_) {
    const size_t n = static_cast<size_t>(A::kWindow) * A::kD * 2;
    q.memcpy(host, ring(l), n);
    host += n;
  }
  for (size_t i = 0; i < srcs_.size(); ++i) {
    const size_t n = static_cast<size_t>(src_ratio_[i]) * A::kD * 4;
    q.memcpy(host, st_kv(srcs_[i]), n);
    host += n;
    q.memcpy(host, st_score(srcs_[i]), n);
    host += n;
  }
  q.wait();
}
void SeqState::load_small(sycl::queue &q, const uint8_t *host) {
  for (int l : ring_layers_) {
    const size_t n = static_cast<size_t>(A::kWindow) * A::kD * 2;
    q.memcpy(ring(l), host, n);
    host += n;
  }
  for (size_t i = 0; i < srcs_.size(); ++i) {
    const size_t n = static_cast<size_t>(src_ratio_[i]) * A::kD * 4;
    q.memcpy(st_kv(srcs_[i]), host, n);
    host += n;
    q.memcpy(st_score(srcs_[i]), host, n);
    host += n;
  }
  q.wait();
}
void SeqState::copy_pool_rows(sycl::queue &q, const SeqState &src, int64_t upto) {
  if (src.fp4_ != fp4_ || src.srcs_ != srcs_) throw std::invalid_argument("SeqState::copy_pool_rows: the sequences differ in layout");
  for (size_t i = 0; i < srcs_.size(); ++i) {
    const int l = srcs_[i];
    const int64_t rows = std::min<int64_t>(upto / src_ratio_[i] + 2, (max_ctx_ + 63) / 64 * (64 / src_ratio_[i]));  // complete groups + the one in flight (its rows are rewritten by the next call)
    if (fp4_) {
      q.memcpy(pool_q(l), src.pool_q(l), static_cast<size_t>(rows * kvfp4::kKvCodeB));
      q.memcpy(pool_s(l), src.pool_s(l), static_cast<size_t>(rows * kvfp4::kKvScaleB));
      q.memcpy(idx_q(l), src.idx_q(l), static_cast<size_t>(rows * kvfp4::kIdxCodeB));
      q.memcpy(idx_s(l), src.idx_s(l), static_cast<size_t>(rows * kvfp4::kIdxScaleB));
    } else {
      q.memcpy(pool(l), src.pool(l), static_cast<size_t>(rows * A::kD * 2));
      q.memcpy(idx_keys(l), src.idx_keys(l), static_cast<size_t>(rows * A::kIdxDim * 2));
    }
  }
  q.wait();
}
void SeqState::reset(sycl::queue &q) {
  q.memset(arena_.base(), 0, static_cast<size_t>(arena_.total()));
  if (host_) q.memset(harena_.base(), 0, static_cast<size_t>(harena_.total()));
  q.wait();  // c542: queue waits, not event waits (XEN_DS41_QUEUE_DISCARD)
  pos = 0;
}
uint16_t *SeqState::ring(int l) const { return arena_.as<uint16_t>(src_key("ring", l)); }
uint16_t *SeqState::pool(int l) const { return fp4_ ? nullptr : arena_.as<uint16_t>(src_key("pool", l)); }
uint16_t *SeqState::idx_keys(int l) const { return fp4_ ? nullptr : arena_.as<uint16_t>(src_key("idxk", l)); }
uint8_t *SeqState::pool_q(int l) const { return (host_ ? harena_ : arena_).as<uint8_t>(src_key("poolq", l)); }
uint8_t *SeqState::pool_s(int l) const { return (host_ ? harena_ : arena_).as<uint8_t>(src_key("pools", l)); }
uint8_t *SeqState::idx_q(int l) const { return arena_.as<uint8_t>(src_key("idxq", l)); }
uint8_t *SeqState::idx_s(int l) const { return arena_.as<uint8_t>(src_key("idxs", l)); }
float *SeqState::st_kv(int l) const { return arena_.as<float>(src_key("stkv", l)); }
float *SeqState::st_score(int l) const { return arena_.as<float>(src_key("stsc", l)); }
uint16_t *SeqState::ring_save(int l) const { return arena_.as<uint16_t>(src_key("rsave", l)); }
float *SeqState::comp_save(int l) const { return arena_.as<float>(src_key("csave", l)); }
uint16_t *SeqState::tree_save(int l) const { return arena_.as<uint16_t>(src_key("tsave", l)); }

// ---- Forward --------------------------------------------------------------------------------------------------------------------------
Forward::Forward(sycl::queue &q, DeviceAllocator &a, const d::Config &c, const std::vector<int> &layers, const ForwardOptions &o) : q_(q), c_(c), o_(o), layers_(layers) {
  if (!q.is_in_order()) fail("the queue must be in-order");
  if (o.core_split < 1 || o.core_split > A::kMaxSplit) fail("core_split out of range");
  if (o.head_rows < 1) fail("head_rows < 1");
  if (c.heads % A::kHG) fail("heads % 16 != 0");
  if (o.tp_ranks > 1) check_tp_geometry(c, o.tp_ranks);  // c750: TP4 geometry the slices assume (c757: the same check runs in set_tp4 against the exchange)
  idx_stride_ = index_stride(c, layers, std::max<int64_t>(o.max_ctx, o.plan_ctx));
  engram_ = xenithium::ds41::engram::enabled();
  {  // c841: prompt-chunk Engram prefetch (default ON; XEN_DS41_ENGRAM_CHUNK_PREFETCH=0 = the synchronous E::step path)
    eg_chunk_prefetch_ = xenithium::ds41::engram::chunk_prefetch_enabled();
    if (engram_) std::fprintf(stderr, "c841: Engram chunk prefetch %s (host gather/dequant on a helper thread from the call start; XEN_DS41_ENGRAM_CHUNK_PREFETCH=0 turns it off)\n", eg_chunk_prefetch_ ? "ON" : "OFF");
  }
  cand_ = cand::enabled();
  idx_fast_ = ifast::enabled();
  core_fast_ = cfast::enabled();
  attn_dec_ = xenithium::ds41::core_dec::enabled();  // c733, default OFF
  ext_attn_ = xenithium::ds41::ext_attn::enabled();  // c754, default OFF; used only by the TP4 layer / drafter code with 16 heads per card (checked in set_tp4, which runs after this constructor)
  if (ext_attn_) std::fprintf(stderr, "c754: XEN_DS41_EXT_ATTN ON (DPAS split-K MLA decode attention, attn_core_mla)\n");
  if (const char *e = std::getenv("XEN_DS41_IQ_LIB")) iq_mode_ = (std::strcmp(e, "exact") == 0) ? 2 : ((e[0] == '\0' || std::strcmp(e, "0") == 0) ? 0 : 1);
  if (cand_) idx_stride_ = cand::score_stride(idx_stride_);  // blocks * 8 candidate scores fit a score row
  idx_tile_ = (o.idx_tile > 0 && o.idx_tile < o.max_rows) ? o.idx_tile : 0;
  ScratchTp4 tpw;
  {
    const char *e = std::getenv("XEN_DS41_IDX_SHARD");  // c793: prompt chunks score + select the indexer's query rows split over the TP4 cards (c786: default on; bit-identical: every step is per token)
    idx_shard_ = !(e && std::string(e) == "0") && o.tp_ranks > 1;  // c786: default ON (needle 32K + k3 identity held, window c771-c786-rc); XEN_DS41_IDX_SHARD=0 turns it off (saves ~0.27 GiB / card of indexer work space at plan-ctx 1M)
  }
  tpw.ranks = o.tp_ranks, tpw.rank = o.tp_rank, tpw.idx_tile = idx_tile_, tpw.mtp = o.mtp, tpw.hc_norm = kd::hc_norm_enabled(), tpw.idx_shard = idx_shard_;
  layout_ = scratch_layout(c, o.max_rows, idx_stride_, std::max(o.head_rows, SeqState::kMaxVerify), ext_attn_ ? std::max(o.core_split, kExtSplits) : o.core_split, cand_ ? c.candidate_blocks : 0, engram_, idx_fast_, o.tp_ranks > 1 ? &tpw : nullptr);
  for (const ScratchBuf &b : layout_) pieces_.push_back({b.name, b.bytes});
  pieces_.push_back({"ring_rows", static_cast<int64_t>(SeqState::kMaxVerify) * A::kWindow * A::kD * 2});  // c555: per-row window copies of a verify call
  if (o.mtp) {  // c555: the DSpark drafter's buffers
    pieces_.push_back({"mtp_mh", static_cast<int64_t>(o.max_rows) * 3 * c.hidden * 2});
    pieces_.push_back({"mtp_ring", static_cast<int64_t>(c.mtp_layers) * A::kWindow * A::kD * 2});
    pieces_.push_back({"mtp_cid", 64 * 4});
    pieces_.push_back({"mtp_ncid", 32 * 4});  // [0, 8): ncid, [16, 24): the drafted ids (on-card Markov)
    pieces_.push_back({"mtp_winn", 32 * 4});
    pieces_.push_back({"mtp_me", 1024});
    pieces_.push_back({"mtp_bias", static_cast<int64_t>(c.vocab) * 4});
    pieces_.push_back({"mtp_dbg", static_cast<int64_t>(c.vocab) * 8});  // c742: 8 rows of one card's vocab slice (check mode)
    pieces_.push_back({"mtp_pair", 64});                               // c742: the cross-card argmax pairs
    pieces_.push_back({"mtp_lat", kLatBytes});                          // c774: the DSpark lattice (embedding rows, per-card / gathered top-3, results)
  }
  if (o.tp_ranks > 1) pieces_.push_back({"repack_tmp", kRepackTmpBytes});  // c743: temp for a one-off in-place repack of a TP4 slice (c738 wo_tile): 16 MiB, never the q scratch (it is 1/4 of q_dim rows now)
  pieces_.push_back({"cpu_sel", 256});                                    // c542: CPU-served picks of a one-row call (int32 [topk])
  pieces_.push_back({"cpu_ext", static_cast<int64_t>(8) * c.hidden * 4});  // c542: their outputs [<= 8][hidden] f32
  pieces_.push_back({"cpu_pack", 128 + static_cast<int64_t>(c.hidden) * 2});  // c542: picks [8] i32, weights [8] f32, xn_q [hidden] bf16: one d2h copy
  if (kvfp4::enabled()) {  // c715: bf16 staging of the rows a call completes; the encode kernel turns them into nvfp4 pool rows
    pieces_.push_back({"kvq_stage", (static_cast<int64_t>(o.max_rows) + 1) * A::kD * 2});
    pieces_.push_back({"idxq_stage", (static_cast<int64_t>(o.max_rows) + 1) * A::kIdxDim * 2});
  }
  grouped_ = grouped_env() && o.tp_ranks <= 1;  // c743: layer_tp4 never reads the grouped-MoE prefill lists
  if (grouped_) {  // c545: expert-grouped prefill MoE scratch: counting-sort lists (int32) + every pick's bf16 expert output [max_rows * topk][hidden]
    pieces_.push_back({"moe_grp", kd::moe_group_ints(o.max_rows, c.topk, c.n_routed) * 4});
    pieces_.push_back({"moe_part", static_cast<int64_t>(o.max_rows) * c.topk * c.hidden * 2});
  }
  s_ = Arena(a, pieces_);
  // inverse frequencies: plain for window-only layers, YaRN with the compress theta for the others
  std::vector<float> inv = A::inv_freq_f32(c.rope_dim, c.rope_theta, 0, 1.0, 0, 0);
  const std::vector<float> yarn = A::inv_freq_f32(c.rope_dim, c.compress_rope_theta, c.yarn_original_len, c.yarn_factor, c.yarn_beta_fast, c.yarn_beta_slow);
  inv.insert(inv.end(), yarn.begin(), yarn.end());
  if (inv.size() != 64) fail("unexpected rope table size");
  inv_ = Buffer(&a, a.alloc(inv.size() * 4, 256), inv.size() * 4);
  a.copy_in(inv_.data(), inv.data(), inv.size() * 4);
  coef_carry_ = s_.as<float>("coef_carry");
  coef_attn_ = s_.as<float>("coef_attn");
  coef_ffn_ = s_.as<float>("coef_ffn");
  hcn_ = kd::hc_norm_enabled();
  if (const char *e = std::getenv("XEN_DS41_PF_XCHG")) pf_wire_ = std::string(e) == "1";  // c763 (default off)
  if (pf_wire_ && (o.tp_ranks != 4 || c.topk != 6))  // c786 (audit c2bf9b9): the bf16 wire's byte layout inside the act buffer (layer_tp4: full / slice / sact offsets in units of np * nc) assumes 4 ranks and 6 routed experts
    fail("XEN_DS41_PF_XCHG=1 (bf16 wire) is only built for 4 TP ranks and top-6 routing (ranks " + std::to_string(o.tp_ranks) + ", topk " + std::to_string(c.topk) + "): unset it");
  if (const char *e = std::getenv("XEN_DS41_PF_TRUNK")) pf_trunk_ = std::string(e) == "1";  // c763 (default off)
  if (const char *e = std::getenv("XEN_DS41_PF_MOE_MIN")) pf_trunk_min_ = std::max(9, std::atoi(e));
  hc_cnt_ = s_.as<int>("hc_counter");
  q_.memset(hc_cnt_, 0, static_cast<size_t>(o.max_rows) * 4).wait();
  if (const char *e = std::getenv("XEN_DS41_TP4_SHARED_SIDEQ"); e && e[0] == '1') {
    side_q_ = std::make_unique<sycl::queue>(q_.get_context(), q_.get_device(), sycl::property_list{sycl::property::queue::in_order()});
    side_q_on_ = true;
  }
  if (const char *e = std::getenv("XEN_DS41_HOSTPROF"); e && e[0] == '1') hp_on_ = true;  // c757
  dspark_fused_commit_ = A::dspark_fused_commit_enabled();
  if (const char *e = std::getenv("XEN_DS41_TP4_STAMP_ROWS"); e && std::atoi(e) >= 1 && std::atoi(e) <= 16) stamp_rows_ = std::atoi(e);  // c757
  if (const char *e = std::getenv("XEN_DS41_TP4_STAMP"); e && e[0] == '1') {  // c721: device-clock stamps at the phase marks (TP4 decode)
    stamp_dev_ = sycl::malloc_device<uint64_t>(kStampMax, q_);
    if (stamp_dev_) {
      stamp_on_ = true;
      stamp_phase_.assign(kStampMax, 0);
      stamp_launch_.assign(kStampMax, 0);
    }
  }
  step_graph_ = step_graph::enabled();
  {  // c786: false / no / off / 0 = off like the DPAS switches; off as well with the nvfp4 / host KV rows (graph_policy.hpp)
    std::string why;
    const int gm = xenithium::rt::graph_policy::resolve(std::getenv("XEN_DS41_GRAPH"), kvfp4::enabled(), xenithium::rt::graph_policy::kv_host_from(std::getenv("XEN_DS41_KV_HOST")), &why);
    if (!why.empty()) std::fprintf(stderr, "tp4 graph: %s\n", why.c_str());
    if (gm > 0) tp4_graph_ = true, tp4_graph_mode_ = gm, std::fprintf(stderr, "tp4 graph: XEN_DS41_GRAPH mode %d on\n", gm);
  }  // c785: the TP4 decode step graph (default off): 1 = plain steps, 2 = plus the verify windows
  if (step_graph_ || tp4_graph_) {  // c694 / c785: fixed device slots for the per-token dynamic indexer widths; no allocation on the eager path
    const auto roles = d::role_table(c_);
    vis_slot_of_layer_.assign(roles.size(), -1);
    for (int L : layers_)
      if (L >= 0 && static_cast<size_t>(L) < roles.size() && roles[static_cast<size_t>(L)].index_source) {
        vis_slot_of_layer_[static_cast<size_t>(L)] = vis_slots_n_++;
      }
    if (vis_slots_n_) {
      vis_slots_ = sycl::malloc_device<int32_t>(static_cast<size_t>(vis_slots_n_) * SeqState::kMaxVerify, q_);  // c785: kMaxVerify rows per layer (the TP4 verify windows; the one-card graph uses the first entry)
      if (!vis_slots_) { step_graph_ = false; fail("step graph visible slot allocation failed"); }
      h_vis_.assign(static_cast<size_t>(vis_slots_n_), 0);
    }
    h_ident_.assign(kd::kHcCoef, 0.f);
    h_ident_[0] = 1.f;
  }
}

struct Forward::StepGraphState {
  using Graph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable>;
  using Exec = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  std::unique_ptr<Graph> graph;
  std::unique_ptr<Exec> exec;
  step_graph::GraphKey key;
  void reset() { exec.reset(); graph.reset(); key.clear(); }
};
struct Forward::Tp4GraphState {  // c785: the recorded TP4 decode steps of one SeqState, one per key
  using Graph = StepGraphState::Graph;
  using Exec = StepGraphState::Exec;
  struct One {
    std::unique_ptr<Exec> exec;
    uint32_t par0 = 0;   // parity of the first collective of the step (the mailbox region the recorded kernels use)
    uint32_t colls = 0;  // collectives in the step (the sequence advances by this on every replay)
    int64_t bucket = 0;  // indexer launch rows
    int n = 0;           // rows of the window
    int hr = 0;
    bool pick = false;
  };
  std::vector<One> v;
};
// c754: the CoreArgs of the MLA decode kernel: kExtSplits splits (the scratch is sized for them when the switch is on), part_m / part_l re-cut for them
A::CoreArgs Forward::ext_args(const A::CoreArgs &ca, int R, int64_t hg) const {
  A::CoreArgs e = ca;
  e.nsplit = kExtSplits;
  e.part_l = ca.part_m + static_cast<int64_t>(R) * hg * kExtSplits * A::kHG;
  return e;
}
void Forward::check_ext_attn_tp4() {
  if (!ext_attn_ || !tp4_) return;
  if (tp4_->ranks() < 1 || c_.heads % tp4_->ranks() || c_.heads / tp4_->ranks() != 16) fail("XEN_DS41_EXT_ATTN needs exactly 16 heads per card (heads " + std::to_string(c_.heads) + ", ranks " + std::to_string(tp4_->ranks()) + ")");
}
Forward::StepGraphInfo Forward::step_graph_info() const {
  StepGraphInfo i;
  i.enabled = step_graph_;
  step_graph_states_.for_each([&](const StepGraphState &g) { i.active = i.active || g.exec != nullptr; });
  i.records = graph_records_;
  i.replays = graph_replays_;
  i.bucket = graph_bucket_rows_;
  i.captured_kernels = graph_captured_kernels_;
  return i;
}

void Forward::tap(const std::string &name, const void *dev, const char *dtype, int64_t rows, int64_t cols, int64_t stride) {
  if (!tap_) return;
  const size_t es = (std::strcmp(dtype, "f32") == 0 || std::strcmp(dtype, "i32") == 0) ? 4 : 2;
  if (stride <= 0 || stride == cols) {
    std::vector<uint8_t> h(static_cast<size_t>(rows * cols) * es);
    q_.memcpy(h.data(), dev, h.size());
    q_.wait();
    tap_(name, h.data(), dtype, rows, cols);
    return;
  }
  // rows of `stride` elements of which the first `cols` count (the indexer score buffer): copy the used part of every row, packed
  std::vector<uint8_t> h(static_cast<size_t>(rows * cols) * es);
  const uint8_t *src = static_cast<const uint8_t *>(dev);
  for (int64_t r = 0; r < rows; ++r) q_.memcpy(h.data() + static_cast<size_t>(r * cols) * es, src + static_cast<size_t>(r * stride) * es, static_cast<size_t>(cols) * es);
  q_.wait();
  tap_(name, h.data(), dtype, rows, cols);
}


bool Forward::graph_eligible(const ModelWeights &, SeqState &, const int32_t *, int n, bool first, bool last, int64_t pos0) const {
  if (!step_graph_ || step_graph_failed_ || !remote_plan_ || !remote_graph_ok_ || provider_ || cpu_plan_ || iq_mode_ != 0) return false;
  if (n != 1 || prof_ || tap_ || o_.fine_taps) return false;
  (void)first; (void)last;
  if (side_im_src_ >= 0 && !side_ready_) return false;
  const auto roles = d::role_table(c_);
  bool any_engram = false;
  for (int L : layers_) {
    if (L < 0 || static_cast<size_t>(L) >= roles.size()) return false;
    const d::LayerRole &r = roles[static_cast<size_t>(L)];
    if (r.engram) any_engram = true;
    if (r.index_source) {
      const int64_t w = step_graph::decode_width(pos0, r.ratio);
      if (w <= 0 || w > idx_stride_) return false;  // position 0 ratio-2 has no compressed row yet; stay eager
    }
  }
  if (any_engram) {
    if (!engram_ || !eg_ids_ || !eg_rows_) return false;
  }
  return true;
}

void Forward::graph_prepare_inputs(const ModelWeights &, SeqState &st, const int32_t *ids_host, int n, bool first, int64_t pos0) {
  namespace E = xenithium::ds41::engram;
  const d::Config &c = c_;
  const auto roles = d::role_table(c);
  if (vis_slots_n_ > 0) {
    for (int L : layers_) {
      if (L < 0 || static_cast<size_t>(L) >= roles.size()) continue;
      const d::LayerRole &r = roles[static_cast<size_t>(L)];
      const int slot = vis_slot_of_layer_[static_cast<size_t>(L)];
      if (r.index_source && slot >= 0) h_vis_[static_cast<size_t>(slot)] = static_cast<int32_t>(step_graph::decode_width(pos0, r.ratio));
    }
    q_.memcpy(vis_slots_, h_vis_.data(), static_cast<size_t>(vis_slots_n_) * 4);
  }
  h_id_ = ids_host[0];
  h_pos_ = pos0;
  q_.memcpy(s_.as<int32_t>("ids"), &h_id_, sizeof(int32_t));
  q_.memcpy(s_.as<int64_t>("pos"), &h_pos_, sizeof(int64_t));
  if (first) {
    if (!graph_first_carry_) graph_first_carry_ = s_.as<float>("coef_carry");
    q_.memcpy(graph_first_carry_, h_ident_.data(), h_ident_.size() * 4);
  }
  bool stage_engram = false;  // only stages that own an Engram layer are wired with set_engram()
  for (int L : layers_)
    if (L >= 0 && static_cast<size_t>(L) < roles.size() && roles[static_cast<size_t>(L)].engram) stage_engram = true;
  if (stage_engram) {
    if (!engram_ || !eg_ids_ || !eg_rows_) fail("step graph Engram: set_engram() was not called");
    const auto &g = eg_ids_->geometry();
    if (eng_slots_.empty()) {
      for (int L : layers_) {
        if (L < 0 || static_cast<size_t>(L) >= roles.size() || !roles[static_cast<size_t>(L)].engram) continue;
        EngramSlot e;
        e.layer = L;
        e.cols = static_cast<int64_t>(g.emb());
        e.rows = 1;
        e.host.assign(static_cast<size_t>(e.cols), 0);
        e.dev = sycl::malloc_device<uint16_t>(static_cast<size_t>(e.cols), q_);
        if (!e.dev) fail("step graph Engram slot allocation failed");
        eng_slots_.push_back(std::move(e));
      }
    }
    std::vector<int64_t> hids(static_cast<size_t>(g.cols()) * static_cast<size_t>(n));
    for (EngramSlot &e : eng_slots_) {
      if (e.cols != static_cast<int64_t>(g.emb()) * n) fail("step graph Engram slot shape changed");
      eg_ids_->ids(e.layer, pos0, n, hids.data());
      E::gather_emb(g, *eg_rows_, e.layer, hids.data(), n, e.host.data());
      q_.memcpy(e.dev, e.host.data(), static_cast<size_t>(e.cols) * 2);
    }
  }
  (void)st;
}

void Forward::graph_stage_kernels(const ModelWeights &w, SeqState &st, int n, bool first, bool last, int64_t pos0) {
  const d::Config &c = c_;
  const int D = c.hidden;
  int32_t *ids = s_.as<int32_t>("ids");
  uint16_t *stream = s_.as<uint16_t>("stream");
  if (first && !w.top.embed_p) fail("embed not uploaded (the host embedding is a TP4-only option)");
  if (first) ops::embed_expand(q_, ids, w.top.embed_p, n, D, c.hc_mult, stream);
  static const ExpertSet kNoExperts;
  for (const LayerWeights &lw : w.layers) layer(w, lw, kNoExperts, st, n, false, pos0);
  if (last) {
    const int hr = std::min(o_.head_rows, n);
    const int64_t r0 = n - hr;
    kd::HcShape hs;
    hs.hidden = D;
    float *y = s_.as<float>("y");
    kd::hc_pre<Bf>(q_, hs, hr, bf(stream) + r0 * c.hc_mult * D, coef_carry_ + r0 * kd::kHcCoef, y);
    uint16_t *xn = s_.as<uint16_t>("xn");
    ops::rmsnorm<float>(q_, y, w.top.norm_p, hr, D, static_cast<float>(c.norm_eps), true, xn);
    float *logits = s_.as<float>("logits");
    if (!w.top.head_p) fail("bf16 head not uploaded (the Q8_0 head is a TP4-only option)");
    ops::gemm_bf16<uint16_t, float>(q_, xn, w.top.head_p, hr, static_cast<int>(c.vocab), D, logits);
  }
}

std::vector<float> Forward::run_stage_graph(const ModelWeights &w, SeqState &st, const int32_t *ids_host, int n, bool first, bool last) {
  namespace E = xenithium::ds41::engram;
  const d::Config &c = c_;
  const int64_t pos0 = st.pos;
  const bool side_was_ready = side_ready_;
  coef_carry_ = s_.as<float>("coef_carry");  // same reset as the eager path: layers swap the two pointers, replays run no host layers
  coef_ffn_ = s_.as<float>("coef_ffn");
  cand_carry_.clear();
  if (side_im_src_ >= 0) {
    if (!side_ready_) fail("run_stage: this stage reads kv source " + std::to_string(side_im_src_) + " of an earlier stage; import_side() first");
    if (side_im_carry_) cand_carry_ = side_carry_;
    side_ready_ = false;
  }
  if (engram_ && eg_ids_) {
    if (eg_ids_->size() == pos0) eg_ids_->push_tokens(ids_host, n);
    else if (eg_ids_->size() != pos0 + n) fail("Engram token history is at " + std::to_string(eg_ids_->size()) + " but the call starts at " + std::to_string(pos0));
  }
  const auto roles = d::role_table(c);
  int64_t maxw = 0;
  bool source_layer = false;
  for (int L : layers_) {
    if (L < 0 || static_cast<size_t>(L) >= roles.size()) continue;
    const d::LayerRole &r = roles[static_cast<size_t>(L)];
    if (r.index_source) maxw = std::max(maxw, step_graph::decode_width(pos0, r.ratio));
    if (r.candidate_source) source_layer = true;
  }
  const int64_t bucket = step_graph::bucket_rows(maxw);
  const int64_t grid_rows = std::min(bucket, idx_stride_);
  if (grid_rows < maxw) fail("step graph grid rows below width");
  StepGraphState &S = step_graph_states_.get(&st);  // c706: this SeqState's own graph and key
  const bool key_match = S.exec && S.key.matches(first, last, grid_rows);
  auto fallback_eager = [&]() -> std::vector<float> {
    // The queue must be usable again; restore the side hand-off state the eager path consumes at its top.
    step_graph_submit_ = false;
    side_ready_ = side_was_ready;
    return run_stage(w, st, ids_host, n, first, last);
  };
  if (!key_match) {
    S.reset();
    if (!graph_first_carry_) graph_first_carry_ = coef_carry_;
    graph_prepare_inputs(w, st, ids_host, n, first, pos0);
    q_.wait();  // inputs copied and queue idle before capture
    graph_bucket_rows_ = grid_rows;
    S.key.set(first, last, grid_rows);
    graph_key_pos0_ = pos0;
    try {
      S.graph = std::make_unique<StepGraphState::Graph>(q_.get_context(), q_.get_device());
      if (remote_hooks_.begin_capture) remote_hooks_.begin_capture();
      S.graph->begin_recording(q_);
      step_graph_submit_ = true;
      const uint64_t k0 = launch_count();
      graph_stage_kernels(w, st, n, first, last, pos0);
      graph_captured_kernels_ = launch_count() - k0;
      step_graph_submit_ = false;
      S.graph->end_recording();
      S.exec = std::make_unique<StepGraphState::Exec>(S.graph->finalize());
      if (remote_hooks_.end_capture) remote_hooks_.end_capture();
      S.graph.reset();
      ++graph_records_;
    } catch (const std::exception &e) {  // c706: any failure while recording (SYCL or the exchange hooks), not only sycl::exception
      step_graph_submit_ = false;
      if (S.graph) {
        try { S.graph->end_recording(); } catch (...) {}
      }
      if (remote_hooks_.abort_capture) remote_hooks_.abort_capture();
      S.reset();
      step_graph_failed_ = true;
      std::fprintf(stderr, "ds41 step graph: capture failed (%s); staying eager\n", e.what());
      return fallback_eager();
    }
  } else {
    graph_prepare_inputs(w, st, ids_host, n, first, pos0);
  }
  {
    // c706: the donor cards' graphs and this stage's graph are submitted together and end_replay runs exactly once. Once begin_replay has submitted
    // the donors, a failed submit of this stage's graph cannot fall back to eager (the donors' counters and flags would be out of step with this card):
    // it is fatal to the request.
    bool donors_submitted = false;
    try {
      if (remote_hooks_.begin_replay) {
        donors_submitted = true;  // from here on any failure is fatal and end_replay (which releases the hook's lock) runs once
        remote_hooks_.begin_replay();
      }
      q_.ext_oneapi_graph(*S.exec);
      ++graph_replays_;
    } catch (const std::exception &e) {
      const std::string what = e.what();
      if (donors_submitted && remote_hooks_.end_replay) remote_hooks_.end_replay();
      if (donors_submitted) fail(std::string("step graph replay failed after the donor graphs were submitted: ") + what);
      S.reset();
      step_graph_failed_ = true;
      std::fprintf(stderr, "ds41 step graph: replay failed (%s); staying eager\n", what.c_str());
      return fallback_eager();
    }
    if (donors_submitted && remote_hooks_.end_replay) remote_hooks_.end_replay();
  }
  // the host carry of the candidate source (for export_side and the next stage's side header)
  if (cand_ && source_layer) {
    for (int L : layers_) {
      if (L < 0 || static_cast<size_t>(L) >= roles.size()) continue;
      const d::LayerRole &r = roles[static_cast<size_t>(L)];
      if (r.candidate_source) {
        const int64_t w = step_graph::decode_width(pos0, r.ratio);
        cand_carry_.valid = true;
        cand_carry_.width = w;
        cand_carry_.blocks = cand::blocks_for(w, c.candidate_blocks);
      }
    }
  }
  if (!last) {
    q_.wait();
    st.pos += n;
    return {};
  }
  const int hr = std::min(o_.head_rows, n);
  const int64_t r0 = n - hr;
  const int64_t logits_off = r0 * static_cast<int64_t>(c.vocab);
  std::vector<float> out(static_cast<size_t>(hr) * static_cast<size_t>(c.vocab));
  const float *logits = s_.as<float>("logits") + logits_off;
  const auto tb = std::chrono::steady_clock::now();
  q_.memcpy(out.data(), logits, out.size() * 4);
  q_.wait();
  t_block_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
  st.pos += n;
  return out;
}

void Forward::engram_layer(const LayerWeights &lw, int n, int64_t pos0) {
  namespace E = xenithium::ds41::engram;
  struct EgT {  // c757: host time of this Engram layer (gather / prefetch wait / uploads), only with XEN_DS41_HOSTPROF
    Forward *f; std::chrono::steady_clock::time_point t0;
    explicit EgT(Forward *ff) : f(ff->hp_on_ ? ff : nullptr), t0(std::chrono::steady_clock::now()) {}
    ~EgT() { if (f) f->hp_eg_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
  } eg_timer{this};
  if (!eg_ids_ || !eg_rows_) fail("layer " + std::to_string(lw.layer) + " has Engram but set_engram() was not called (token history + table rows)");
  if (!lw.eng_wkv || !lw.eng_q || !lw.eng_k) fail("layer " + std::to_string(lw.layer) + ": Engram weights not uploaded (XEN_DS41_ENGRAM must be set before DeviceWeights::upload_layer)");
  const E::Geometry &g = eg_ids_->geometry();
  uint16_t *stream = s_.as<uint16_t>("stream"), *emb = s_.as<uint16_t>("eng_emb"), *kv = s_.as<uint16_t>("eng_kv");
  if (g.dim != c_.hidden || g.hc != c_.hc_mult) fail("Engram geometry does not match the model config");
  if (step_graph_submit_ && lw.eng_wkv_ranks > 1 && !(tp4_graph_ && tp4_)) fail("layer " + std::to_string(lw.layer) + ": the step graph does not capture the TP4 Engram wkv gather");
  if (step_graph_submit_) {  // c694: host gather/upload happened before capture in graph_prepare_inputs; capture only wkv + gate
    const EngramSlot *slot = nullptr;
    for (const EngramSlot &e : eng_slots_)
      if (e.layer == lw.layer) slot = &e;
    if (!slot || !slot->dev) fail("layer " + std::to_string(lw.layer) + ": step graph Engram slot missing");
    if (o_.fine_taps) fail("step graph: fine taps during capture");
    if (lw.eng_wkv_ranks > 1) {  // c785: TP4 lean: this card's rows of the wkv output, then the peer gather (a recordable collective) builds the full rows on every card, as the eager path does
      if (tp4_->ranks() != lw.eng_wkv_ranks || g.kv() % lw.eng_wkv_ranks) fail("layer " + std::to_string(lw.layer) + ": Engram wkv slice does not match the TP4 exchange");
      const int sl = g.kv() / lw.eng_wkv_ranks;
      ops::gemm_bf16<uint16_t, uint16_t>(q_, slot->dev, lw.eng_wkv, n, sl, g.emb(), kv);
      tp4_->gather_rows(tp4_rank_, kv, kv, n, sl, g.kv(), 2);
    } else
    ops::gemm_bf16<uint16_t, uint16_t>(q_, slot->dev, lw.eng_wkv, n, g.kv(), g.emb(), kv);
    ops::engram_gate(q_, stream, kv, lw.eng_q, lw.eng_k, n, g.dim, g.hc, static_cast<float>(g.eps), static_cast<float>(g.clamp));
    return;
  }
  if (egpre_ && egpre_->pos0 == pos0 && egpre_->n == n) {  // c749: Qwen's ple_wait_rows shape: the rows were fetched while the earlier layers ran; wait for them here, copy async (the buffer outlives the call)
    int slot = -1;
    for (size_t i = 0; i < egpre_->layers.size(); ++i)
      if (egpre_->layers[i] == lw.layer) slot = static_cast<int>(i);
    if (slot >= 0) {
      {
        std::unique_lock<std::mutex> lk(egpre_->mu);
        const auto tj = std::chrono::steady_clock::now();
        egpre_->cv.wait(lk, [&] { return egpre_->ready[static_cast<size_t>(slot)] || !egpre_->err.empty(); });
        if (hp_on_) hp_eg_join_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tj).count();
        if (!egpre_->err.empty()) fail("Engram prefetch: " + egpre_->err);
      }
      if (o_.fine_taps) tap("layers." + std::to_string(lw.layer) + ".engram/in0", stream, "bf16", n, static_cast<int64_t>(g.hc) * g.dim);
      q_.memcpy(emb, egpre_->emb[static_cast<size_t>(slot)], static_cast<size_t>(n) * g.emb() * 2);  // c757: pinned host rows (sycl::malloc_host), reused only after the next call's q_.wait()
      if (lw.eng_wkv_ranks > 1) {  // c757: c743 TP4 lean keeps only this card's rows of eng_wkv: the full-row gemm read past the slice (xe memory fault, device lost). Same two steps as the E::step path below.
        if (!tp4_ || tp4_->ranks() != lw.eng_wkv_ranks || g.kv() % lw.eng_wkv_ranks) fail("layer " + std::to_string(lw.layer) + ": Engram wkv slice does not match the TP4 exchange");
        const int sl = g.kv() / lw.eng_wkv_ranks;
        ops::gemm_bf16<uint16_t, uint16_t>(q_, emb, lw.eng_wkv, n, sl, g.emb(), kv);
        tp4_->gather_rows(tp4_rank_, kv, kv, n, sl, g.kv(), 2);
      } else
        ops::gemm_bf16<uint16_t, uint16_t>(q_, emb, lw.eng_wkv, n, g.kv(), g.emb(), kv);
      if (o_.fine_taps) tap("layers." + std::to_string(lw.layer) + ".engram/wkv_out", kv, "bf16", n, g.kv());
      ops::engram_gate(q_, stream, kv, lw.eng_q, lw.eng_k, n, g.dim, g.hc, static_cast<float>(g.eps), static_cast<float>(g.clamp));
      return;
    }
  }
  E::Ops ops;
  ops.upload = [&](const uint16_t *e, int m) { q_.memcpy(emb, e, static_cast<size_t>(m) * g.emb() * 2); q_.wait(); };  // the host rows are a local buffer: wait
  if (lw.eng_wkv_ranks > 1) {  // c743 (TP4): this card's rows of the wkv output, then the exchange gathers them into the full [m][kv] on every card (same dots, same bf16 outputs)
    if (!tp4_ || tp4_->ranks() != lw.eng_wkv_ranks || g.kv() % lw.eng_wkv_ranks) fail("layer " + std::to_string(lw.layer) + ": Engram wkv slice does not match the TP4 exchange");
    const int sl = g.kv() / lw.eng_wkv_ranks;
    ops.wkv = [&, sl](int m) {
      ops::gemm_bf16<uint16_t, uint16_t>(q_, emb, lw.eng_wkv, m, sl, g.emb(), kv);
      tp4_->gather_rows(tp4_rank_, kv, kv, m, sl, g.kv(), 2);
    };
  } else
  ops.wkv = [&](int m) { ops::gemm_bf16<uint16_t, uint16_t>(q_, emb, lw.eng_wkv, m, g.kv(), g.emb(), kv); };
  ops.gate = [&](int m) { ops::engram_gate(q_, stream, kv, lw.eng_q, lw.eng_k, m, g.dim, g.hc, static_cast<float>(g.eps), static_cast<float>(g.clamp)); };
  if (o_.fine_taps) tap("layers." + std::to_string(lw.layer) + ".engram/in0", stream, "bf16", n, static_cast<int64_t>(g.hc) * g.dim);
  E::step(g, *eg_ids_, *eg_rows_, lw.layer, pos0, n, o_.max_rows, ops);
  if (o_.fine_taps) tap("layers." + std::to_string(lw.layer) + ".engram/wkv_out", kv, "bf16", n, g.kv());
}

// c764: the Engram layer of a multi-user decode step: row u's hash ids come from user u's history at its own position; the rows of all users are
// gathered / dequantised on the host into one [R][emb] block (gather_emb is per row), then ONE upload, wkv (+ the TP4 gather) and gate over the R
// rows, the same calls E::step makes for an R-row call. Per row this is E::step(user u, pos_u, n = 1).
void Forward::engram_layer_multi(const LayerWeights &lw, int R) {
  namespace E = xenithium::ds41::engram;
  if (!multi_ || static_cast<int>(multi_->hs.size()) != R) fail("engram_layer_multi outside a multi-user call");
  if (!eg_rows_) fail("layer " + std::to_string(lw.layer) + " has Engram but set_engram() gave no table rows");
  if (!lw.eng_wkv || !lw.eng_q || !lw.eng_k) fail("layer " + std::to_string(lw.layer) + ": Engram weights not uploaded (XEN_DS41_ENGRAM must be set before DeviceWeights::upload_layer)");
  if (R < 1 || R > o_.max_rows) fail("engram_layer_multi: R outside 1 .. max_rows");
  const E::Geometry &g = multi_->hs[0]->geometry();
  if (g.dim != c_.hidden || g.hc != c_.hc_mult) fail("Engram geometry does not match the model config");
  uint16_t *stream = s_.as<uint16_t>("stream"), *emb = s_.as<uint16_t>("eng_emb"), *kv = s_.as<uint16_t>("eng_kv");
  std::vector<int64_t> h(static_cast<size_t>(R) * g.cols());
  for (int u = 0; u < R; ++u) {
    const E::HashState *hs = multi_->hs[static_cast<size_t>(u)];
    if (!hs) fail("engram_layer_multi: user " + std::to_string(u) + " has no Engram history");
    if (hs->layer_index(lw.layer) < 0) fail("engram: layer " + std::to_string(lw.layer) + " has no Engram");
    hs->ids(lw.layer, multi_->pos[static_cast<size_t>(u)], 1, h.data() + static_cast<size_t>(u) * g.cols());
  }
  std::vector<uint16_t> rows(static_cast<size_t>(R) * g.emb());
  E::gather_emb(g, *eg_rows_, lw.layer, h.data(), R, rows.data());
  q_.memcpy(emb, rows.data(), rows.size() * 2);
  q_.wait();  // the host rows are a local buffer
  if (lw.eng_wkv_ranks > 1) {  // c743 TP4 lean: this card's rows of the wkv output, gathered into the full [R][kv] (as engram_layer)
    if (!tp4_ || tp4_->ranks() != lw.eng_wkv_ranks || g.kv() % lw.eng_wkv_ranks) fail("layer " + std::to_string(lw.layer) + ": Engram wkv slice does not match the TP4 exchange");
    const int sl = g.kv() / lw.eng_wkv_ranks;
    ops::gemm_bf16<uint16_t, uint16_t>(q_, emb, lw.eng_wkv, R, sl, g.emb(), kv);
    tp4_->gather_rows(tp4_rank_, kv, kv, R, sl, g.kv(), 2);
  } else
    ops::gemm_bf16<uint16_t, uint16_t>(q_, emb, lw.eng_wkv, R, g.kv(), g.emb(), kv);
  ops::engram_gate(q_, stream, kv, lw.eng_q, lw.eng_k, R, g.dim, g.hc, static_cast<float>(g.eps), static_cast<float>(g.clamp));
}

void Forward::engram_prefetch_join() {
  if (egpre_ && egpre_->th.joinable()) egpre_->th.join();
}

// c749: at the start of a TP4 call gather + dequantise the Engram rows of every Engram layer on a helper thread: the token ids of the call are known now, the
// layers (1 and 14) come later. Same functions as E::step (gather_emb), so the rows are bit-identical.
// c749 used it for decode / verify (n <= kMaxVerify); c841 uses the same helper for PROMPT CHUNKS (n up to max_rows): for a 512-row chunk layer 1 comes after
// layer 0's compute and layer 14 after layer 13's, so the host gather + dequant (the Engram phase's 0.097 ms/token in the host-exchange profile) runs while the
// card computes instead of holding the call; the upload is the async memcpy in layer_tp4 (pinned staging, no q_.wait()). The staging is sized for max_rows.
void Forward::engram_prefetch_start(int n, int64_t pos0) {
  namespace E = xenithium::ds41::engram;
  engram_prefetch_join();
  q_.wait();  // c757: the layers of the previous call upload from egpre_->emb[..] (pageable std::vector) with an asynchronous memcpy: nothing may rewrite those vectors while a copy can still be queued (normally the queue is idle here)
  if (!egpre_) egpre_ = std::make_unique<EgPre>();
  EgPre &p = *egpre_;
  p.layers.clear();
  const auto roles = d::role_table(c_);
  for (int L : layers_)
    if (roles.at(static_cast<size_t>(L)).engram) p.layers.push_back(L);
  p.n = n;
  p.pos0 = pos0;
  p.err.clear();
  p.ready.assign(p.layers.size(), 0);
  if (p.layers.empty()) return;
  const E::Geometry g = eg_ids_->geometry();
  E::RowSource *rows = eg_rows_;
  {  // c757: pinned staging (a pageable std::vector can be read by the async copy after it was reused; pinned memory like the embed staging, one slot per Engram layer, sized for the largest window)
    // c841: the largest window is max_rows (a prompt chunk), not kMaxVerify; 2 slots x 512 x 6144 bf16 = 12.6 MiB of host pinned RAM, no VRAM
    const size_t cap_rows = std::max(static_cast<size_t>(o_.max_rows), static_cast<size_t>(SeqState::kMaxVerify));
    const size_t need = cap_rows * static_cast<size_t>(g.emb());
    if (p.cap_elems < need) {
      for (uint16_t *x : p.emb) if (x) sycl::free(x, q_);
      p.emb.clear();
      p.cap_elems = 0;
    }
    if (p.emb.size() != p.layers.size()) {
      for (uint16_t *x : p.emb) if (x) sycl::free(x, q_);
      p.emb.assign(p.layers.size(), nullptr);
    }
    for (uint16_t *&x : p.emb)
      if (!x) {
        x = sycl::malloc_host<uint16_t>(need, q_);
        if (!x) fail("Engram prefetch: pinned host staging allocation failed");
      }
    p.cap_elems = need;
  }
  // c757: the token-history reads (HashState::ids) happen HERE, on the calling thread, before the helper starts; the helper only reads the immutable row table (RowSource) and its own buffers, so the history can be
  // pushed / truncated by the main thread at any time after this returns.
  std::vector<std::vector<int64_t>> hs(p.layers.size());
  for (size_t i = 0; i < p.layers.size(); ++i) {
    hs[i].resize(static_cast<size_t>(n) * g.cols());
    eg_ids_->ids(p.layers[i], pos0, n, hs[i].data());
  }
  p.th = std::thread([&p, g, rows, n, hs = std::move(hs)] {
    try {
      for (size_t i = 0; i < p.layers.size(); ++i) {
        std::memset(p.emb[i], 0, static_cast<size_t>(n) * g.emb() * 2);
        E::gather_emb(g, *rows, p.layers[i], hs[i].data(), n, p.emb[i]);
        std::lock_guard<std::mutex> lk(p.mu);
        p.ready[i] = 1;
        p.cv.notify_all();
      }
    } catch (const std::exception &ex) {
      std::lock_guard<std::mutex> lk(p.mu);
      p.err = ex.what();
      p.cv.notify_all();
    }
  });
}

int Forward::tp_ranks() const { return tp4_ ? tp4_->ranks() : 1; }
void Forward::set_tp4(xenithium::tp4::Exchange *ex, int rank) {
  if (ex) {
    if (ex->ranks() > 1) check_tp_geometry(c_, ex->ranks());
    if (rank < 0 || rank >= ex->ranks()) fail("set_tp4: rank outside the exchange");
    if (o_.tp_ranks > 1 && (o_.tp_ranks != ex->ranks() || o_.tp_rank != rank)) fail("set_tp4: the lean work-space plan (tp_ranks " + std::to_string(o_.tp_ranks) + ", rank " + std::to_string(o_.tp_rank) + ") does not match the exchange (ranks " + std::to_string(ex->ranks()) + ", rank " + std::to_string(rank) + ")");
  }
  tp4_ = ex, tp4_rank_ = rank;
  check_ext_attn_tp4();  // c754 (c798)
}

static_assert(SeqState::kMaxVerify <= kPlanMaxVerifyRows, "runtime_plan.hpp kPlanMaxVerifyRows must cover SeqState::kMaxVerify");

Forward::~Forward() {
  try {  // c757: nothing is freed while the queue still has work in flight (c749 task / pick buffers, iq_s_*, vis_slots_ ...); a dead device never returns from this wait, the server's drain watchdog (XEN_DS41_DRAIN_S) ends the process then
    q_.wait();
  } catch (...) {
  }
  if (embed_pin_) {  // c750: freed here, while the queue / context are alive (not by a deleter at member destruction); the queue was waited above (c757)
    sycl::free(embed_pin_, q_);
    embed_pin_ = nullptr;
  }
  for (void *p : {static_cast<void *>(iq_s_.xq), static_cast<void *>(iq_s_.aq), static_cast<void *>(iq_s_.xd), static_cast<void *>(iq_s_.ad), static_cast<void *>(iq_s_.xg), static_cast<void *>(iq_s_.ag)})
    if (p) sycl::free(p, q_);
  engram_prefetch_join();
  if (egpre_)
    for (uint16_t *x : egpre_->emb)
      if (x) sycl::free(x, q_);  // c757: pinned prefetch staging (the queue was drained at the top of this destructor)
  if (c749_tasks_dev_) sycl::free(c749_tasks_dev_, q_);
  if (c749_pick_dev_) sycl::free(c749_pick_dev_, q_);
  if (tree_dev_) sycl::free(tree_dev_, q_);  // c774
  if (tree_tasks_dev_) sycl::free(tree_tasks_dev_, q_);
  if (tree_streams_dev_) sycl::free(tree_streams_dev_, q_);
  if (vis_slots_) sycl::free(vis_slots_, q_);
  if (stamp_dev_) sycl::free(stamp_dev_, q_);
  for (EngramSlot &e : eng_slots_)
    if (e.dev) sycl::free(e.dev, q_);
  step_graph_states_.clear();
  tp4_graph_states_.clear();  // c785
  if (tp4g_pin_) sycl::free(tp4g_pin_, q_);
  if (dspark_cache_.kv3_local) sycl::free(dspark_cache_.kv3_local, q_);
  if (dspark_cache_.kv3_full) sycl::free(dspark_cache_.kv3_full, q_);
  if (dspark_cache_.rope_tbl) sycl::free(dspark_cache_.rope_tbl, q_);
  if (dspark_cache_.wkv3_bf16) sycl::free(dspark_cache_.wkv3_bf16, q_);
  if (dspark_cache_.wkv3_fp8) sycl::free(dspark_cache_.wkv3_fp8, q_);
  if (dspark_cache_.wkv3_s) sycl::free(dspark_cache_.wkv3_s, q_);
  for (EngramSlot &e : eng_slots_)
    if (e.pin) sycl::free(e.pin, q_);
}
void Forward::iq_alloc_scratch() {  // q8 activations of the compact-expert path: input [R][hidden], expert activations [R * topk][inter]
  if (iq_s_.xq) return;
  const size_t R = static_cast<size_t>(o_.max_rows), D = static_cast<size_t>(c_.hidden), I = static_cast<size_t>(c_.moe_inter), T = static_cast<size_t>(c_.topk);
  iq_s_.xq = sycl::malloc_device<int8_t>(R * D, q_); iq_s_.xd = sycl::malloc_device<float>(R * D / 32, q_); iq_s_.xg = sycl::malloc_device<int16_t>(R * D / 8, q_);
  iq_s_.aq = sycl::malloc_device<int8_t>(R * T * I, q_); iq_s_.ad = sycl::malloc_device<float>(R * T * I / 32, q_); iq_s_.ag = sycl::malloc_device<int16_t>(R * T * I / 8, q_);
}

// c747 note: the single-card layer() / mtp_block() (full-width matrices, the PP4 / one-card builds) are NOT wired to the DPAS GEMVs: the XEN_DS41_DPAS_* switches act on layer_tp4 / mtp_block_tp4 (QKV, wo_b), the grouped wo_a, and the shared expert (shared in both paths); wo_b in all four.
void Forward::layer(const ModelWeights &w, const LayerWeights &lw, const ExpertSet &es, SeqState &st, int n, bool prefill, int64_t pos0) {
  const d::Config &c = c_;
  const d::LayerRole &role = lw.role;
  const AttnWeights &a = lw.attn;
  const int L = lw.layer, R = n, D = c.hidden;
  if (role.engram && !engram_) fail("layer " + std::to_string(L) + " has Engram: not wired (XEN_DS41_ENGRAM=1 wires it, untested on a card)");
  if (!cand_ && (role.uses_candidates || role.candidate_source)) fail("layer " + std::to_string(L) + " uses the candidate-block indexer: not wired (XEN_DS41_CAND=1 wires it, untested on a card)");
  const IqExpertSet *iq = w.find_iq(L);
  if (iq_mode_ && !iq) fail("layer " + std::to_string(L) + ": XEN_DS41_IQ_LIB is set but the layer has no compact experts (set XEN_DS41_IQ_DIR before DeviceWeights::upload_model)");
  if (!iq_mode_ && iq) fail("layer " + std::to_string(L) + ": compact experts uploaded but XEN_DS41_IQ_LIB is not set");
  if (!iq && !experts_elsewhere()) {  // c537: with a provider the experts come from the slab, not from an ExpertSet (c554: or from the all-cards MoE)
    if (es.first != 0 || es.count != c.n_routed) fail("layer " + std::to_string(L) + ": the forward needs every expert of the layer");
    if (es.fmt != o_.experts) fail("layer " + std::to_string(L) + ": the expert set is " + expert_fmt_name(es.fmt) + " but the forward was asked for " + expert_fmt_name(o_.experts));
  }
  // ds-15 sub-5: DS41_TRUNK=fp8 uploaded these Linears as fp8; a Linear whose GEMM has no fp8 kernel is refused instead of reading the
  // null bf16 pointer. c542: grouped attn.wo_a and the shared experts have fp8 GEMV kernels (XEN_DS41_GEMV on, the default; with
  // XEN_DS41_GEMV=0 they are refused as before). The bf16 default never reaches the list (trunk_fp8 is empty there).
  if (lw.fmt == TrunkFmt::fp8) {
    const std::vector<std::string> un = trunk_fp8_unwired_linears(lw);
    if (!un.empty()) {
      std::string list;
      for (size_t i = 0; i < un.size(); ++i) list += (i ? ", " : "") + un[i];
      fail("layer " + std::to_string(L) + ": DS41_TRUNK=fp8 has no fp8 GEMM for " + list +
           " (their kernels are bf16-only); run the bf16 trunk until an fp8 variant of those kernels exists");
    }
  }
  for (const Fp8Mat &m : lw.trunk_fp8)  // c542: the fp8 GEMV kernels read the checkpoint's 32 x 32 e8m0 blocks
    if (m.block != 32) fail("layer " + std::to_string(L) + ": " + m.name + ": the fp8 trunk kernels take 32 x 32 scale blocks, found " + std::to_string(m.block));
  const float eps = static_cast<float>(c.norm_eps);
  const bool fq = o_.fake_quant;
  const bool cont = prefill && pos0 > 0;  // c555: a continuation (verify) call
  const bool verify = o_.mtp && cont && n <= SeqState::kMaxVerify;  // c749: only a Forward that holds the drafter (ForwardOptions::mtp) takes the verify-window path; plain chunk tails keep the linear path. c555: decode-slot-order window path; c681 linear path keeps larger chunks
  const bool fine = o_.fine_taps && static_cast<bool>(tap_);  // per-op taps inside the layer; off by default (no copy, no wait, no extra launch)

  uint16_t *stream = s_.as<uint16_t>("stream"), *stream2 = s_.as<uint16_t>("stream2");
  int64_t *pos = s_.as<int64_t>("pos");
  float *partial = s_.as<float>("hc_partial");
  float *y = s_.as<float>("y");
  uint16_t *xn = s_.as<uint16_t>("xn"), *xn_q = s_.as<uint16_t>("xn_q");
  const float *inv = static_cast<const float *>(inv_.data()) + (role.ratio ? 32 : 0);

  kd::HcShape hs;
  hs.hidden = D;
  hs.nsplit = kd::hc_split();  // c542: XEN_DS41_HC_SPLIT (default 20 = unchanged)
  // ds-23 sub-2: the fused, bit-identical mHC launches. XEN_DS41_HC_FAST=0 (or a shape the fused kernels cannot take) keeps the
  // as-coded launches of kernels/ds41/hc.cpp; both paths are the same words (tests/ds41_hc_fused.cpp on the host, c510 on the card).
  const bool hcf = kd::hc_fast_enabled() && kd::hc_fused_shape_ok(D, hs.nsplit);
  const int hcrb = R >= 16 ? 4 : 1;  // four rows per work-group from 16 rows up: the fn loads are then shared, the order is not
  auto hc_params = [&](const float *scale) {
    kd::HcParams p;
    for (int i = 0; i < 3; ++i) p.scale[i] = scale[i];
    p.iters = c.hc_iters;
    p.eps = static_cast<float>(c.hc_eps);
    p.norm_eps = eps;
    return p;
  };
  const std::string pre = "layers." + std::to_string(L);
  tap(pre + "/in_h", stream, "bf16", R, 4 * D);
  if (role.engram) {  // before the block: h += gate * value over the 4 streams (the reference runs Engram ahead of the attention mixer)
    engram_layer(lw, R, pos0);
    tap(pre + ".engram/out", stream, "bf16", R, 4 * D);
    pmark(PhaseProfile::kEngram);
  }

  if (o_.mtp) {  // c555: DSpark main hidden = the mean over the streams ENTERING layers 37 / 38 / 39 (after any Engram), every row
    int ti = -1;
    for (size_t i = 0; i < c.dspark_targets.size(); ++i)
      if (c.dspark_targets[i] == L) ti = static_cast<int>(i);
    if (ti >= 0) {
      uint16_t *mh = s_.as<uint16_t>("mtp_mh");
      const uint16_t *sx = stream;
      const int64_t DD = D;
      q_.parallel_for<C555MainHiddenK>(sycl::range<2>(static_cast<size_t>(R), static_cast<size_t>(D)), [=](sycl::id<2> id) {
        const int64_t r = static_cast<int64_t>(id[0]), d = static_cast<int64_t>(id[1]);
        const uint16_t *x = sx + r * 4 * DD + d;
        const float v = (A::bf16f(x[0]) + A::bf16f(x[DD]) + A::bf16f(x[2 * DD]) + A::bf16f(x[3 * DD])) * 0.25f;
        mh[(r * 3 + ti) * DD + d] = A::f2bf(v);
      });
    }
  }

  // ---- attention sublayer --------------------------------------------------------------------------------------------------------
  if (hcf) {  // the partial, then the pre-mix and the finish of this block in one launch (the pre uses the carried coefficients)
    kd::hc_mix_partial_f(q_, hs, R, bf(stream), lw.hc_attn_fn, partial, hcrb);
    kd::hc_pre_finish(q_, hs, R, bf(stream), coef_carry_, y, partial, lw.hc_attn_base, hc_params(lw.hc_attn_scale), coef_attn_);
  } else {
    kd::hc_mix<Bf>(q_, hs, R, bf(stream), lw.hc_attn_fn, lw.hc_attn_base, hc_params(lw.hc_attn_scale), partial, coef_attn_);
    kd::hc_pre<Bf>(q_, hs, R, bf(stream), coef_carry_, y);  // the pre-mix of the previous FFN (identity before layer 0)
  }
  ops::rmsnorm<float>(q_, y, lw.attn_norm, R, D, eps, true, xn);
  tap(pre + ".attn_norm", xn, "bf16", R, D);
  ops::fq_fp8_rows_bf16_to(q_, xn, xn_q, R, D);  // act_quant inside the fp8 Linears (c542: copy + quantise in one kernel)
  pmark(PhaseProfile::kHcAttn);

  uint16_t *qr = s_.as<uint16_t>("qr"), *qr_n = s_.as<uint16_t>("qr_n"), *qb = s_.as<uint16_t>("q"), *kv = s_.as<uint16_t>("kv");
  const Fp8Mat *fp8_wq_a = lw.fp8_mat("attn.wq_a");  // ds-15 sub-5: null on the bf16 default -> trunk_gemm stays gemm_bf16, same args
  ops::trunk_gemm<uint16_t, uint16_t>(q_, xn_q, a.wq_a, fp8_wq_a ? fp8_wq_a->w : nullptr, fp8_wq_a ? fp8_wq_a->s : nullptr, R, c.q_lora, D, qr);
  if (fine) tap(pre + ".attn.wq_a/out", qr, "bf16", R, c.q_lora);
  ops::rmsnorm<uint16_t>(q_, qr, a.q_norm, R, c.q_lora, eps, false, qr_n);
  if (fine) tap(pre + ".attn.q_norm/out", qr_n, "bf16", R, c.q_lora);  // before the fp8 round trip below (the reference hook sees the Linear's raw input)
  ops::fq_fp8_rows_bf16(q_, qr_n, R, c.q_lora);  // input of wq_b and of the indexer's wq_b (both fp8 Linears)
  const Fp8Mat *fp8_wq_b = lw.fp8_mat("attn.wq_b");  // ds-15 sub-5
  ops::trunk_gemm<uint16_t, uint16_t>(q_, qr_n, a.wq_b, fp8_wq_b ? fp8_wq_b->w : nullptr, fp8_wq_b ? fp8_wq_b->s : nullptr, R, c.q_dim(), c.q_lora, qb);
  if (fine) tap(pre + ".attn.wq_b/out", qb, "bf16", R, c.q_dim());
  {
    A::QRopeArgs qa;
    qa.tokens = R;
    qa.heads = c.heads;
    qa.q = qb;
    qa.pos = pos;
    qa.inv = inv;
    kd::attn_q_rope(q_, qa);
  }
  if (fine) tap(pre + ".attn/sparse_attn.q", qb, "bf16", R, c.q_dim());  // per-head norm + rope done; the rope slice (rope.out) is cut by the judge
  const Fp8Mat *fp8_wkv = lw.fp8_mat("attn.wkv");  // ds-15 sub-5
  ops::trunk_gemm<uint16_t, uint16_t>(q_, xn_q, a.wkv, fp8_wkv ? fp8_wkv->w : nullptr, fp8_wkv ? fp8_wkv->s : nullptr, R, c.head_dim, D, kv);
  if (fine) tap(pre + ".attn.wkv/out", kv, "bf16", R, c.head_dim);
  uint16_t *kv_lin = s_.as<uint16_t>("kv_lin");
  // c681 chunked prefill: a call that continues a sequence (pos0 > 0) reads its window linearly too. kv_lin holds the rows of positions lin0 .. pos0 + R - 1
  // where lin0 = max(0, pos0 - 127): first the `prev` rows the earlier chunks left in the ring (read in position order, ring slot p % 128), then this call's rows.
  // c555 verify continuation (n <= kMaxVerify): each row gets its own window copy in decode ring-slot order (matching a decode step), ring slots saved.
  const int64_t lin0 = (prefill && !verify) ? std::max<int64_t>(0, pos0 - (A::kWindow - 1)) : pos0;
  const int prev = static_cast<int>(pos0 - lin0);  // 0 on the first chunk / verify call
  uint16_t *kv_new = kv_lin + static_cast<int64_t>(prev) * c.head_dim;  // this call's rows (== kv_lin when prev == 0)
  {
    A::KvPrepArgs ka;
    ka.tokens = R;
    ka.x = kv;
    ka.norm_w = a.kv_norm;
    ka.eps = eps;
    ka.pos = pos;
    ka.inv = inv;
    ka.fq_fp8 = fq;
    if (!verify && prefill && prev > 0) {
      uint16_t *ring_in = st.ring(L);
      const int64_t l0 = lin0;
      q_.parallel_for<C681WinPrevK>(sycl::range<2>(static_cast<size_t>(prev), static_cast<size_t>(A::kD)), [=](sycl::id<2> id) {
        const int r = static_cast<int>(id[0]), cc = static_cast<int>(id[1]);
        kv_lin[static_cast<int64_t>(r) * A::kD + cc] = ring_in[((l0 + r) % A::kWindow) * A::kD + cc];
      });
    }
    if (prefill) {  // window rows of the whole call are read linearly; the ring is seeded afterwards (no two tokens write one slot)
      ka.lin = kv_lin;
      ka.lin0 = lin0;
    } else {
      ka.ring = st.ring(L);
      ka.ring_tok_stride = 0;
    }
    kd::attn_kv_prep(q_, ka);
    if (verify) {  // c555: a verify call: every row must see the window exactly as a decode step at its position would (ring SLOT order),
                   // so row t gets a copy of the ring with rows 0..t written at their slots; the slots this call overwrites are saved first
      uint16_t *rr = s_.as<uint16_t>("ring_rows"), *ring = st.ring(L), *sv = st.ring_save(L);
      const uint16_t *lin = kv_lin;
      const int64_t p0 = pos0;
      const int nr = R;
      q_.parallel_for<C555RingRowsK>(sycl::range<3>(static_cast<size_t>(R), static_cast<size_t>(A::kWindow), static_cast<size_t>(A::kD)), [=](sycl::id<3> id) {
        const int t = static_cast<int>(id[0]), sl = static_cast<int>(id[1]), cc = static_cast<int>(id[2]);
        uint16_t v = ring[static_cast<int64_t>(sl) * A::kD + cc];
        for (int j = 0; j <= t; ++j)
          if ((p0 + j) % A::kWindow == sl) v = lin[static_cast<int64_t>(j) * A::kD + cc];
        rr[(static_cast<int64_t>(t) * A::kWindow + sl) * A::kD + cc] = v;
        if (t == 0 && sl < nr) sv[static_cast<int64_t>(sl) * A::kD + cc] = ring[((p0 + sl) % A::kWindow) * A::kD + cc];
      });
    }
    if (prefill) ops::ring_seed(q_, kv_new, R, pos0, st.ring(L));
    if (fine && prefill) tap(pre + ".attn/sparse_attn.kv", kv_new, "bf16", R, c.head_dim);  // kv out: norm + rope + fp8; decode keeps the window in a ring (no linear rows)
  }
  pmark(PhaseProfile::kQkv);

  // compressed pool and indexer of this layer (kv owners / index sources)
  int32_t *meta = s_.as<int32_t>("idx_meta");
  int32_t *visible = meta, *nvalid = meta + o_.max_rows;
  int32_t *ids = s_.as<int32_t>("idx_ids");
  if (role.ratio) {
    const int src = role.kv_from;
    if (role.kv_owner) {
      float *ckv = s_.as<float>("comp_kv"), *csc = s_.as<float>("comp_score");
      // reference: ratio > 1 projects in fp32 (no bf16 round of the output); only ratio 1 is a bf16 Linear (see comp_proj.hpp)
      const bool rb = comp_proj_round_bf16(role.ratio);
      ops::gemm_bf16<uint16_t, float>(q_, xn, a.comp_wkv, R, A::kD, D, ckv, rb);
      if (role.has_gate) ops::gemm_bf16<uint16_t, float>(q_, xn, a.comp_wgate, R, A::kD, D, csc, false);
      if (fine) {
        tap(pre + ".attn.compressor.wkv/out", ckv, "f32", R, A::kD);
        if (role.has_gate) tap(pre + ".attn.compressor.wgate/out", csc, "f32", R, A::kD);
      }
      A::CompressArgs ca;
      ca.ratio = role.ratio;
      ca.pos0 = pos0;
      ca.n = R;
      ca.kv = ckv;
      ca.score = role.has_gate ? csc : nullptr;
      ca.st_kv = role.ratio > 1 ? st.st_kv(L) : nullptr;
      ca.st_score = role.ratio > 1 ? st.st_score(L) : nullptr;
      ca.norm_w = a.comp_norm;
      ca.eps = eps;
      ca.inv = inv;
      ca.fq_fp4 = fq && !st.fp4();  // c715: with nvfp4 pools the encode kernel does the round trip (same arithmetic), so the staging rows are pre-quant
      const int64_t cj0 = A::comp_first_group(ca);
      ca.pool = st.fp4() ? s_.as<uint16_t>("kvq_stage") - cj0 * A::kD : st.pool(L);  // staging row g = group cj0 + g
      ca.latent = s_.as<uint16_t>("latent");
      if (step_graph_submit_) ca.pos0_dev = pos;
      kd::attn_compress(q_, ca);
      if (role.ratio > 1) kd::attn_comp_state_save(q_, ca);
      if (verify && role.ratio > 1) {  // c555: this call's compressor rows, for rollback()
        float *cs = st.comp_save(L);
        q_.memcpy(cs, ckv, static_cast<size_t>(R) * A::kD * 4);
        q_.memcpy(cs + static_cast<int64_t>(SeqState::kMaxVerify) * A::kD, csc, static_cast<size_t>(R) * A::kD * 4);
      }
      const int groups = A::comp_groups(ca);
      if (st.fp4() && groups > 0) kd::attn_kv_fp4_encode(q_, s_.as<uint16_t>("kvq_stage"), groups, true, st.pool_q(L) + cj0 * kvfp4::kKvCodeB, st.pool_s(L) + cj0 * kvfp4::kKvScaleB);
      if (fine && groups > 0 && !st.fp4()) {  // groups finished in this call: the pre-rope normed latents, then the stored rows (rope + fp4 round trip when fake quant is on)
        tap(pre + ".attn.compressor.norm/out", ca.latent, "bf16", groups, A::kD);
        tap(pre + ".attn/fakequant_fp4_b16.out", st.pool(L) + A::comp_first_group(ca) * A::kD, "bf16", groups, A::kD);
      }
      if (step_graph_submit_ && role.index_keys) {  // c694: fixed 1-group decode launch, pos0 on device; no group = no-op
        A::IdxKeyArgs ia;
        ia.groups = 1;
        ia.ratio = role.ratio;
        ia.j0 = 0;
        ia.latent = ca.latent;
        ia.wk = a.idx_wk;
        ia.knorm = a.idx_k_norm;
        ia.eps = eps;
        ia.inv = inv;
        if (st.fp4()) fail("XEN_DS41_KV_FP4: the step-graph ratio-1 index key write is not wired for nvfp4 pools (TP4 path only)");
        ia.fq_fp4 = fq;
        ia.index_k = st.idx_keys(L);
        ia.pos0_dev = pos;
        kd::attn_idx_key(q_, ia);
      } else if (role.index_keys && groups > 0) {
        A::IdxKeyArgs ia;
        ia.groups = groups;
        ia.ratio = role.ratio;
        ia.j0 = A::comp_first_group(ca);
        ia.latent = ca.latent;
        ia.wk = a.idx_wk;
        ia.knorm = a.idx_k_norm;
        ia.eps = eps;
        ia.inv = inv;
        ia.fq_fp4 = fq && !st.fp4();
        ia.index_k = st.fp4() ? s_.as<uint16_t>("idxq_stage") - ia.j0 * A::kIdxDim : st.idx_keys(L);
        kd::attn_idx_key(q_, ia);
        if (st.fp4()) kd::attn_kv_fp4_encode(q_, s_.as<uint16_t>("idxq_stage"), groups, false, st.idx_q(L) + ia.j0 * kvfp4::kIdxCodeB, st.idx_s(L) + ia.j0 * kvfp4::kIdxScaleB);
        if (fine && !st.fp4()) tap(pre + ".attn.indexer/fakequant_fp4_b32.out", st.idx_keys(L) + ia.j0 * A::kIdxDim, "bf16", groups, A::kIdxDim);
      }
      pmark(PhaseProfile::kCompress);
    }
    if (role.index_source) {
      // visible compressed rows per token (host -> small copy), then q, weights, scores, top-k
      int32_t *visp = visible;
      if (step_graph_submit_) {  // c694: the fixed slot is refreshed before replay; the graph reads it on device
        const int slot = (static_cast<size_t>(L) < vis_slot_of_layer_.size()) ? vis_slot_of_layer_[static_cast<size_t>(L)] : -1;
        if (slot < 0) fail("step graph: layer " + std::to_string(L) + " has no visible slot");
        visp = vis_slots_ + slot;
      } else {
        std::vector<int32_t> vis(static_cast<size_t>(R));
        for (int t = 0; t < R; ++t) vis[static_cast<size_t>(t)] = static_cast<int32_t>((pos0 + t + 1) / role.ratio);
        q_.memcpy(visible, vis.data(), vis.size() * 4);
      }
      const int64_t width = (pos0 + R) / role.ratio;  // keys written so far
      if (width > idx_stride_) fail("compressed rows exceed the work space (max_ctx)");
      if (width > 0) {
        uint16_t *iq = s_.as<uint16_t>("idx_q"), *iw = s_.as<uint16_t>("idx_w");
        const Fp8Mat *fp8_idx_wqb = lw.fp8_mat("attn.indexer.wq_b");  // ds-15 sub-5
        ops::trunk_gemm<uint16_t, uint16_t>(q_, qr_n, a.idx_wq_b, fp8_idx_wqb ? fp8_idx_wqb->w : nullptr, fp8_idx_wqb ? fp8_idx_wqb->s : nullptr, R, c.index_heads * c.index_dim, c.q_lora, iq);
        if (fine) tap(pre + ".attn.indexer.wq_b/out", iq, "bf16", R, c.index_heads * c.index_dim);
        ops::gemm_bf16<uint16_t, uint16_t>(q_, xn, a.idx_weights_proj, R, c.index_heads, D, iw);
        if (fine) tap(pre + ".attn.indexer.weights_proj/out", iw, "bf16", R, c.index_heads);
        A::IdxQArgs qa;
        qa.tokens = R;
        qa.q = iq;
        qa.pos = pos;
        qa.inv = inv;
        qa.fq_fp4 = fq;
        kd::attn_idx_q(q_, qa);
        if (fine) tap(pre + ".attn.indexer/fakequant_fp4_b32.out#1", iq, "bf16", R, c.index_heads * c.index_dim);  // rope + rotation + fp4: the scored query
        float *score = s_.as<float>("idx_score");
        A::IdxScoreArgs sa;
        sa.tokens = R;
        sa.q = iq;
        sa.w = iw;
        sa.wscale = 1.0f / std::sqrt(static_cast<float>(c.index_dim)) / std::sqrt(static_cast<float>(c.index_heads));
        sa.keys = st.idx_keys(src);
        if (st.fp4()) sa.keysq = st.idx_q(src), sa.keyss = st.idx_s(src);
        sa.keys_tok_stride = 0;
        sa.width = static_cast<int>(width);
        sa.visible = visp;
        sa.score = score;
        sa.stride = idx_stride_;
        A::SelectArgs se;
        se.tokens = R;
        se.score = score;
        se.stride = idx_stride_;
        se.width = static_cast<int>(width);
        se.visible = visp;
        se.topk = c.index_topk;
        se.ids = ids;
        se.nvalid = nvalid;
        if (step_graph_submit_) {  // c694: fixed launch grids, real widths read from visible/t on device
          const int gr = static_cast<int>(graph_bucket_rows_);
          sa.dyn_width = true;
          sa.width = gr;
          sa.grid_rows = gr;
          se.dyn_width = true;
          se.width = gr;
        }
        if (!cand_) {  // default: every index layer scores the full row (layers >= 20 never get here, they threw above)
          // c715 XEN_DS41_IDX_TILE: score + select T tokens at a time, the score row buffer holds T rows (default: the whole chunk in one call, as before)
          const int itile = idx_tile_ > 0 ? idx_tile_ : R;
          for (int t0 = 0; t0 < R; t0 += itile) {
            A::IdxScoreArgs ta = sa;
            A::SelectArgs ts = se;
            ta.tokens = ts.tokens = std::min(itile, R - t0);
            ta.q = sa.q + static_cast<int64_t>(t0) * c.index_heads * c.index_dim;
            ta.w = sa.w + static_cast<int64_t>(t0) * c.index_heads;
            ta.visible = ts.visible = visible + t0;
            ts.ids = ids + static_cast<int64_t>(t0) * c.index_topk;
            ts.nvalid = nvalid + t0;
            if (idx_fast_) {  // XEN_DS41_IDX_FAST (default ON): the c509 exact fast indexer, bit-identical (tests/ds41_indexer_fast.cpp)
              kd::attn_idx_score_fast(q_, ta, s_.as<uint32_t>("idx_tm"), nullptr, nullptr);
              if (fine && idx_tile_ == 0) tap(pre + ".attn.indexer/topk.in", score, "f32", R, width, idx_stride_);  // rows of the scored width; keys a token cannot see are -inf
              kd::attn_idx_select_fast(q_, ts, s_.as<uint32_t>("idx_tm"), nullptr);
            } else {
              kd::attn_idx_score(q_, ta);
              if (fine && idx_tile_ == 0) tap(pre + ".attn.indexer/topk.in", score, "f32", R, width, idx_stride_);  // rows of the scored width; keys a token cannot see are -inf
              kd::attn_idx_select(q_, ts);
            }
          }
        } else {  // XEN_DS41_CAND=1: the two-level flow of cand_flow.hpp, the same order the host test runs against the reference
          int32_t *cblk = s_.as<int32_t>("idx_cblk"), *ncblk = meta + 2 * o_.max_rows;  // idx_meta: visible, nvalid, ncblk
          const bool fast = idx_fast_;
          uint32_t *iftm = fast ? s_.as<uint32_t>("idx_tm") : nullptr;
          uint32_t *ifbm = fast ? s_.as<uint32_t>("idx_bm") : nullptr;
          uint32_t *ifbk = fast ? s_.as<uint32_t>("idx_bk") : nullptr;
          const auto imode = cand::mode_of(role.index_source, role.candidate_source, role.uses_candidates);
          const bool src = imode == cand::Mode::source;  // layer 20: the block select follows, so its score also writes the pinned tile maxima + block keys
          cand::Ops ops;
          ops.score_full = [&] {
            if (fast) kd::attn_idx_score_fast(q_, sa, iftm, src ? ifbm : nullptr, src ? ifbk : nullptr);
            else kd::attn_idx_score(q_, sa);
            if (fine) tap(pre + ".attn.indexer/topk.in", score, "f32", R, width, idx_stride_);
          };
          ops.block_select = [&](int blocks) {
            A::BlockSelectArgs ba;
            ba.tokens = R;
            ba.score = score;
            ba.stride = idx_stride_;
            ba.width = static_cast<int>(width);
            ba.visible = visp;
            ba.blocks = blocks;
            ba.cblk = cblk;
            ba.ncblk = ncblk;
            if (step_graph_submit_) {  // fixed cblk stride, dynamic width read on device
              ba.width = static_cast<int>(graph_bucket_rows_);
              ba.blocks = c.candidate_blocks;
              ba.dyn_width = true;
            }
            if (fast) kd::attn_idx_block_select_fast(q_, ba, ifbm, ifbk, nullptr);
            else kd::attn_idx_block_select(q_, ba);
          };
          ops.score_cand = [&](int blocks) {  // overwrites the score row with ncblk * 8 candidate scores (the source layer is done with it)
            A::IdxScoreArgs ca = sa;
            ca.width = blocks * cand::kBlockRows;
            ca.cblk = cblk;
            ca.cblk_w = blocks;
            ca.ncblk = ncblk;
            if (step_graph_submit_) {  // fixed cblk stride and grid bucket; ncblk on device bounds the scored rows
              ca.width = static_cast<int>(graph_bucket_rows_);
              ca.grid_rows = static_cast<int>(graph_bucket_rows_);
              ca.cblk_w = c.candidate_blocks;
              ca.dyn_width = true;
            }
            if (fast) kd::attn_idx_score_fast(q_, ca, nullptr, nullptr, nullptr);  // the same score phase; no tile outputs needed here
            else kd::attn_idx_score(q_, ca);
          };
          ops.select_full = [&] {
            if (fast) kd::attn_idx_select_fast(q_, se, iftm, nullptr);
            else kd::attn_idx_select(q_, se);
          };
          ops.select_cand = [&](int blocks) {
            A::SelectArgs cs = se;
            cs.width = blocks * cand::kBlockRows;
            cs.cblk = cblk;
            cs.cblk_w = blocks;
            cs.ncblk = ncblk;
            if (step_graph_submit_) {
              cs.width = static_cast<int>(graph_bucket_rows_);
              cs.cblk_w = c.candidate_blocks;
              cs.dyn_width = true;
            }
            kd::attn_idx_select(q_, cs);
          };
          cand::indexer_step(imode, width, c.candidate_blocks, cand_carry_, ops);
        }
        if (fine) tap(pre + ".attn.indexer/out", ids, "i32", R, c.index_topk);  // selected key rows, ascending, -1 fill
      } else {
        q_.memset(nvalid, 0, static_cast<size_t>(R) * 4);  // nothing compressed yet: the window only
        q_.memset(ids, 0xff, static_cast<size_t>(R) * c.index_topk * 4);
      }
      pmark(PhaseProfile::kIndexer);
    }
  }

  // ---- core attention + output projection -------------------------------------------------------------------------------------------
  uint16_t *ao = s_.as<uint16_t>("attn_o");
  {
    const int64_t hg = c.heads / A::kHG;
    float *pm = s_.as<float>("core_part_ml");
    const int64_t per = static_cast<int64_t>(R) * hg * o_.core_split * A::kHG;  // floats in one of m / l
    A::CoreArgs ca;
    ca.tokens = R;
    ca.hgroups = static_cast<int>(hg);
    ca.nsplit = o_.core_split;
    ca.q = qb;
    ca.pos = pos;
    ca.win_ring = !prefill || verify;
    ca.win = verify ? s_.as<uint16_t>("ring_rows") : (prefill ? kv_lin : st.ring(L));
    ca.win_tok_stride = verify ? static_cast<int64_t>(A::kWindow) * A::kD : 0;  // c555: row t reads its own window copy
    ca.lin0 = lin0;
    ca.pool_host = st.host();  // c840: a host-tier compressed pool (XEN_DS41_KV_HOST) keeps the scalar core (XMX reads host rows too slowly)
    if (role.ratio) {
      ca.pool = st.pool(role.kv_from);
      if (st.fp4()) ca.poolq = st.pool_q(role.kv_from), ca.pools = st.pool_s(role.kv_from);
      ca.pool_tok_stride = 0;
      ca.cid = ids;
      ca.cid_w = c.index_topk;
      ca.ncid = nvalid;
    }
    ca.sink = a.attn_sink;
    ca.inv = inv;
    ca.scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    ca.round_p = true;
    ca.inv_rope = true;
    ca.fq_o = fq;
    ca.out = ao;
    ca.part_o = s_.as<float>("core_part_o");
    ca.part_m = pm;
    ca.part_l = pm + per;
    if (core_fast_) kd::attn_core_fast(q_, ca);  // XEN_DS41_CORE_FAST (default ON): the fast core (ds41/attn_core_fast.hpp),
                                                 // bit-identical to the old one (tests/ds41_core_fast.cpp); "0" = old attn_core for A/B
    else kd::attn_core(q_, ca);
  }
  pmark(PhaseProfile::kCore);
  if (fine) tap(pre + ".attn/fakequant_fp8.out#1", ao, "bf16", R, c.q_dim());  // core out after the inverse rope (and the fp8 round trip when on)
  uint16_t *woa = s_.as<uint16_t>("wo_a_out");
  if (const Fp8Mat *fp8_woa = lw.fp8_mat("attn.wo_a")) {  // c542: fp8 weights, bit identical to the bf16 grouped GEMV; null -> the bf16 call below, unchanged
    if (fp8_woa->wo_tiled) fail("wo_a weights are tiled (XEN_DS41_WO_TILE, TP4 only): this untiled path must not read them");
    ops::gemm_fp8_grouped(q_, ao, fp8_woa->w, fp8_woa->s, R, c.o_groups, c.q_dim() / c.o_groups, c.o_lora, woa);
  } else
    ops::gemm_bf16_grouped(q_, ao, a.wo_a, R, c.o_groups, c.q_dim() / c.o_groups, c.o_lora, woa);
  if (fine) tap(pre + ".attn/einsum_wo_a", woa, "bf16", R, c.o_groups * c.o_lora);  // before the fp8 round trip
  ops::fq_fp8_rows_bf16(q_, woa, R, c.o_groups * c.o_lora);  // wo_b is an fp8 Linear
  const Fp8Mat *fp8_wob = lw.fp8_mat("attn.wo_b");  // ds-15 sub-5
  if (fp8_wob && fp8_wob->wo_tiled) fail("wo_b weights are tiled (XEN_DS41_WO_TILE, TP4 only): this untiled path must not read them");
  if (!(fp8_wob && fp8_wob->block == 32 && kd::dpas_wob_enabled() && kd::dpas_gemv(q_, woa, fp8_wob->w, fp8_wob->s, R, D, c.o_groups * c.o_lora, nullptr, y, true)))  // c747 (XEN_DS41_DPAS_WOB, default off)
  ops::trunk_gemm<uint16_t, float>(q_, woa, a.wo_b, fp8_wob ? fp8_wob->w : nullptr, fp8_wob ? fp8_wob->s : nullptr, R, D, c.o_groups * c.o_lora, y, true);
  pmark(PhaseProfile::kWo);
  tap(pre + ".attn/out", y, "f32", R, D);
  // ---- FFN sublayer ---------------------------------------------------------------------------------------------------------------------
  if (hcf) {  // the post and the FFN block's partial in one launch: the post lands in the second stream buffer, out of place
    kd::hc_post_partial(q_, hs, R, y, bf(stream), coef_attn_, bf(stream2), lw.hc_ffn_fn, partial, hcrb);
    kd::hc_finish4(q_, hs, R, partial, lw.hc_ffn_base, hc_params(lw.hc_ffn_scale), coef_ffn_);
    kd::hc_pre<Bf>(q_, hs, R, bf(stream2), coef_attn_, y);  // this block's attention pre-mix
  } else {
    kd::hc_post<Bf>(q_, hs, R, y, bf(stream), coef_attn_, bf(stream));
    kd::hc_mix<Bf>(q_, hs, R, bf(stream), lw.hc_ffn_fn, lw.hc_ffn_base, hc_params(lw.hc_ffn_scale), partial, coef_ffn_);
    kd::hc_pre<Bf>(q_, hs, R, bf(stream), coef_attn_, y);  // this block's attention pre-mix
  }
  ops::rmsnorm<float>(q_, y, lw.ffn_norm, R, D, eps, true, xn);
  tap(pre + ".ffn_norm", xn, "bf16", R, D);
  ops::fq_fp8_rows_bf16_to(q_, xn, xn_q, R, D);  // experts and the shared expert quantise their input; the router reads the raw x
  pmark(PhaseProfile::kHcFfn);

  float *rscore = s_.as<float>("router_score"), *rw = s_.as<float>("router_w");
  int *ridx = s_.as<int>("router_idx");
  {
    kd::RouterParams rp;
    rp.n_experts = c.n_routed;
    rp.topk = c.topk;
    rp.route_scale = static_cast<float>(c.route_scale);
    rp.gate_temp = static_cast<float>(c.gate_temp);
    rp.norm_topk = c.norm_topk;
    kd::router_route<Bf, Bf>(q_, rp, D, R, bf(lw.gate_w), bf(xn), lw.gate_bias, rscore, ridx, rw);
  }
  pmark(PhaseProfile::kRouter);
  if (fine) {
    tap(pre + ".ffn.gate/score", rscore, "f32", R, c.n_routed);  // sqrt(softplus(logit)); the judge derives the golden one from router_logits
    {  // the selection input: score + bias (the reference's topk.in)
      std::vector<float> sc(static_cast<size_t>(R) * static_cast<size_t>(c.n_routed)), bias(static_cast<size_t>(c.n_routed));
      q_.memcpy(sc.data(), rscore, sc.size() * 4);
      q_.memcpy(bias.data(), lw.gate_bias, bias.size() * 4);
      q_.wait();
      for (size_t i = 0; i < sc.size(); ++i) sc[i] += bias[i % static_cast<size_t>(c.n_routed)];
      if (tap_) tap_(pre + ".ffn.gate/topk.in", sc.data(), "f32", R, c.n_routed);
    }
    tap(pre + ".ffn.gate/out.1", ridx, "i32", R, c.topk);
    tap(pre + ".ffn.gate/out.0", rw, "f32", R, c.topk);
  }
  kd::MoeShape ms;
  ms.hidden = D;
  ms.inter = c.moe_inter;
  ms.topk = c.topk;
  ms.limit = static_cast<float>(c.swiglu_limit);
  ms.c0 = 0;
  ms.nc = c.moe_inter;
  float *act = s_.as<float>("moe_act", static_cast<int64_t>(R) * c.topk * c.moe_inter), *sact = s_.as<float>("moe_sact"), *my = s_.as<float>("moe_y");  // c757: checked (the TP4 plan keeps moe_act at kPlanMaxVerifyRows rows; this single-card path takes R rows and must throw, not overrun)
  if (iq) {  // c677 compact experts (ggml IQ blocks, all on this card): FORMATS.md, kernels/ds41/iqk.hpp. Not with a provider / CPU plan / EP4 (checked at upload).
    kd::IqMoeShape is;
    is.hidden = D;
    is.inter = c.moe_inter;
    is.topk = c.topk;
    is.limit = ms.limit;
    const kd::IqExpertTable it{iq->table.gu, iq->table.dn, iq->table.gu_fmt, iq->table.dn_fmt};
    if (iq_mode_ == 2) {  // exact fp32 dequant, the reference's fp8 round trip on w2's input as in the int4 / xf4 path
      kd::iq_moe_gate_up<Bf>(q_, is, R, bf(xn_q), ridx, rw, it, act);
      ops::fq_fp8_rows_f32(q_, act, static_cast<int64_t>(R) * c.topk, c.moe_inter);
      kd::iq_moe_down(q_, is, R, ridx, it, act, my);
    } else {  // q8 activations + dp4a; the expert activations leave gate_up already q8 (no fp8 round trip: error budget in RESULT.md)
      iq_alloc_scratch();
      const kd::IqQ8Buf xb{iq_s_.xq, iq_s_.xd, iq_s_.xg}, ab{iq_s_.aq, iq_s_.ad, iq_s_.ag};
      kd::iq_quant_rows<Bf>(q_, R, D, bf(xn_q), xb);
      kd::iq_moe_gate_up_q8(q_, is, R, kd::IqQ8{xb.q, xb.d, xb.gs}, ridx, rw, it, ab);
      kd::iq_moe_down_q8(q_, is, R, ridx, it, kd::IqQ8{ab.q, ab.d, ab.gs}, my);
    }
    pmark(PhaseProfile::kMoe);
    if (fine) tap(pre + ".ffn/routed_sum", my, "f32", R, D);
    shared_gate_up(q_, ms, R, xn_q, lw, sact);
    ops::fq_fp8_rows_f32(q_, sact, R, c.moe_inter);
    if (fine) {
      q_.memset(y, 0, static_cast<size_t>(R) * D * 4);
      shared_down(q_, ms, R, sact, lw, y);
      tap(pre + ".ffn.shared_experts/out", y, "f32", R, D);
    }
    shared_down(q_, ms, R, sact, lw, my);
  } else if (remote_plan_) {  // c554 (XEN_DS41_EP4): the routed experts on every card (exact TP slices), the shared expert here
    const int np = R * c.topk;
    const bool nohost = step_graph_submit_ || remote_dev_only_;  // c706: dev_only = the callbacks read the device pointers only
    if (!nohost) {  // c694 graph: routing ids/weights/input stay on device (no pack kernel, no d2h, no wait)
    h_picks_.resize(static_cast<size_t>(np));
    h_w_.resize(static_cast<size_t>(np));
    h_x_.resize(static_cast<size_t>(R) * static_cast<size_t>(D));
    const auto tb = std::chrono::steady_clock::now();
    if (R == 1 && np <= 8) {  // one packed d2h copy (as the CPU path): picks [<= 8] i32 at 0, weights at 16, the row at 32
      uint32_t *pk = s_.as<uint32_t>("cpu_pack");
      const uint32_t *ri = reinterpret_cast<const uint32_t *>(ridx), *wi = reinterpret_cast<const uint32_t *>(rw);
      const uint16_t *xs = xn_q;
      const int nw = D / 2;
      ::xenithium::arch::ds41::note_launch();
      q_.parallel_for<C554RemotePackK>(sycl::range<1>(static_cast<size_t>(32 + nw)), [=](sycl::id<1> id) {
        const int i = static_cast<int>(id[0]);
        if (i < 32) {
          if (i < np) pk[i] = ri[i];
          else if (i >= 16 && i - 16 < np) pk[i] = wi[i - 16];
        } else {
          const int j = i - 32;
          pk[32 + j] = static_cast<uint32_t>(xs[2 * j]) | (static_cast<uint32_t>(xs[2 * j + 1]) << 16);
        }
      });
      h_pack_.resize(static_cast<size_t>(32 + nw));
      q_.memcpy(h_pack_.data(), pk, h_pack_.size() * 4);
      q_.wait();
      std::memcpy(h_picks_.data(), h_pack_.data(), static_cast<size_t>(np) * 4);
      std::memcpy(h_w_.data(), h_pack_.data() + 16, static_cast<size_t>(np) * 4);
      std::memcpy(h_x_.data(), h_pack_.data() + 32, static_cast<size_t>(D) * 2);
    } else {
      q_.memcpy(h_picks_.data(), ridx, static_cast<size_t>(np) * 4);
      q_.memcpy(h_w_.data(), rw, static_cast<size_t>(np) * 4);
      q_.memcpy(h_x_.data(), xn_q, h_x_.size() * 2);
      q_.wait();
    }
    t_block_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
    pmark(PhaseProfile::kPicks);
    }
    remote_plan_(L, R, nohost ? nullptr : h_picks_.data(), nohost ? nullptr : h_w_.data(),
                 nohost ? nullptr : h_x_.data(), xn_q, ridx, rw);  // the gate/up slices start on every card
    if (!step_graph_submit_) pmark(PhaseProfile::kProvider);
    shared_gate_up(q_, ms, R, xn_q, lw, sact);  // independent of the routed sum: same numbers
    ops::fq_fp8_rows_f32(q_, sact, R, c.moe_inter);
    const auto tf = std::chrono::steady_clock::now();
    remote_finish_(R, my);  // my = the routed sum (the one-card moe_down bits), queued on q_ before shared_down
    t_block_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tf).count();
    pmark(PhaseProfile::kMoe);
    if (fine) {
      tap(pre + ".ffn/routed_sum", my, "f32", R, D);
      q_.memset(y, 0, static_cast<size_t>(R) * D * 4);
      shared_down(q_, ms, R, sact, lw, y);
      tap(pre + ".ffn.shared_experts/out", y, "f32", R, D);
    }
    shared_down(q_, ms, R, sact, lw, my);
  } else {
  ExpertPtrs ep = es.table;
  const bool cpu_path = cpu_plan_ && R == 1 && !fine;  // c542: decode rows with CPU-served experts
  bool any_cpu = false;                                 // c542: this call has at least one CPU-served pick
  int32_t *cpu_sel = s_.as<int32_t>("cpu_sel");
  float *cpu_ext = s_.as<float>("cpu_ext");
  if (cpu_path) {  // the picks, weights and expert input to the host in one wait, then the plan (CPU work starts asynchronously)
    const int np = R * c.topk;
    h_picks_.resize(static_cast<size_t>(np));
    h_w_.resize(static_cast<size_t>(np));
    h_sel_.assign(static_cast<size_t>(np), -1);
    h_x_.resize(static_cast<size_t>(D));
    if (np > 8) fail("CPU expert path: more than 8 picks a row");
    {  // c542: pack picks, weights and the row into one buffer -> one d2h copy and one wait (three copies cost ~3 x 20 us a layer)
      uint32_t *pk = s_.as<uint32_t>("cpu_pack");
      const uint32_t *ri = reinterpret_cast<const uint32_t *>(ridx), *wi = reinterpret_cast<const uint32_t *>(rw);
      const uint16_t *xs = xn_q;
      const int nw = D / 2;
      q_.parallel_for<C542CpuPackK>(sycl::range<1>(static_cast<size_t>(32 + nw)), [=](sycl::id<1> id) {
        const int i = static_cast<int>(id[0]);
        if (i < 32) {
          if (i < np) pk[i] = ri[i];
          else if (i >= 16 && i - 16 < np) pk[i] = wi[i - 16];
        } else {
          const int j = i - 32;
          pk[32 + j] = static_cast<uint32_t>(xs[2 * j]) | (static_cast<uint32_t>(xs[2 * j + 1]) << 16);
        }
      });
      h_pack_.resize(static_cast<size_t>(32 + nw));
      const auto tb = std::chrono::steady_clock::now();
      q_.memcpy(h_pack_.data(), pk, h_pack_.size() * 4);
      q_.wait();
      t_block_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
      std::memcpy(h_picks_.data(), h_pack_.data(), static_cast<size_t>(np) * 4);
      std::memcpy(h_w_.data(), h_pack_.data() + 16, static_cast<size_t>(np) * 4);
      std::memcpy(h_x_.data(), h_pack_.data() + 32, static_cast<size_t>(D) * 2);
    }
    pmark(PhaseProfile::kPicks);
    ep = cpu_plan_(L, h_picks_.data(), h_w_.data(), np, h_x_.data(), h_sel_.data());
    pmark(PhaseProfile::kProvider);
    for (int j = 0; j < np; ++j) any_cpu = any_cpu || h_sel_[static_cast<size_t>(j)] >= 0;
    if (any_cpu) q_.memcpy(cpu_sel, h_sel_.data(), static_cast<size_t>(np) * 4);  // c542: no CPU pick -> the plain kernels, no upload
  } else if (provider_) {  // c537: the picks to the host (the wait drains the queue: nothing runs while the provider fills the slab), then the slab's table
    std::vector<int32_t> picks(static_cast<size_t>(R) * static_cast<size_t>(c.topk));
    const auto tb = std::chrono::steady_clock::now();
    q_.memcpy(picks.data(), ridx, picks.size() * 4);
    q_.wait();
    t_block_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
    pmark(PhaseProfile::kPicks);
    ep = provider_(L, picks.data(), static_cast<int>(picks.size()));
    pmark(PhaseProfile::kProvider);
  }
  const ExpertFmt efmt = provider_ ? o_.experts : es.fmt;
  kd::ExpertTable tbl;
  tbl.gu_codes = ep.gu_codes;
  tbl.gu_scales = ep.gu_scales;
  tbl.dn_codes = ep.dn_codes;
  tbl.dn_scales = ep.dn_scales;
  if (efmt == ExpertFmt::xf4) {  // DeepSeek's own mxfp4: E2M1 tiles + e8m0 per 32 k, the fp16 scale pointers stay null
    ms.fmt = kd::kMoeFmtXF4;
    tbl.gu_s8 = ep.gu_s8;
    tbl.dn_s8 = ep.dn_s8;
  }
  if (cpu_path) {  // c542: the card's picks and the shared expert's gate/up run while the CPU works; then the CPU rows, then the sum
    kd::moe_gate_up<Bf>(q_, ms, R, bf(xn_q), ridx, rw, tbl, act, any_cpu ? cpu_sel : nullptr);
    shared_gate_up(q_, ms, R, xn_q, lw, sact);  // independent of the routed sum: same numbers
    ops::fq_fp8_rows_f32_2(q_, act, static_cast<int64_t>(R) * c.topk, sact, R, c.moe_inter);  // c542: both act quants in one launch
    int k = 0;
    const auto tb = std::chrono::steady_clock::now();
    const float *rows = cpu_finish_(k);
    t_cpu_wait_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
    if (k < 0 || k > 8) fail("CPU experts returned " + std::to_string(k) + " rows");
    if (k > 0) q_.memcpy(cpu_ext, rows, static_cast<size_t>(k) * D * 4);
    pmark(PhaseProfile::kCpuWait);
    kd::moe_down(q_, ms, R, ridx, tbl, act, my, any_cpu ? cpu_sel : nullptr, any_cpu ? cpu_ext : nullptr);
    pmark(PhaseProfile::kMoe);
    shared_down(q_, ms, R, sact, lw, my);
  } else {
    // c545: XEN_DS41_MOE_GROUPED (default on, "0" = off): prefill calls of >= 8 rows run one work-group per (distinct expert, tile) instead of per pick;
    // bit-identical (tests/ds41_moe_grouped_test.cpp). Whole-inter launches only (this path has no TP slice); decode (R == 1) is untouched.
    const bool grouped = grouped_ && R >= 8 && ms.ref_round && ms.nc == ms.inter;
    int32_t *grp = grouped ? s_.as<int32_t>("moe_grp") : nullptr;
    if (grouped) {
      kd::moe_group_build(q_, R, c.topk, c.n_routed, ridx, nullptr, grp);
      kd::moe_gate_up_grouped<Bf>(q_, ms, R, bf(xn_q), ridx, rw, tbl, act, grp, c.n_routed);
    } else {
      kd::moe_gate_up<Bf>(q_, ms, R, bf(xn_q), ridx, rw, tbl, act);
    }
    ops::fq_fp8_rows_f32(q_, act, static_cast<int64_t>(R) * c.topk, c.moe_inter);  // w2's input: bf16, then fp8 round trip
    if (grouped) kd::moe_down_grouped(q_, ms, R, ridx, tbl, act, my, grp, c.n_routed, s_.as<uint16_t>("moe_part"));
    else kd::moe_down(q_, ms, R, ridx, tbl, act, my);
    pmark(PhaseProfile::kMoe);
    if (fine) tap(pre + ".ffn/routed_sum", my, "f32", R, D);  // routed experts only (fp32 sum of the bf16 expert outputs in id order); the judge builds the golden one from the per-expert outputs
    shared_gate_up(q_, ms, R, xn_q, lw, sact);
    ops::fq_fp8_rows_f32(q_, sact, R, c.moe_inter);
    if (fine) {  // the shared expert alone: shared_down adds into its target, so run it once into the (idle) hc_pre buffer y, cleared first
      q_.memset(y, 0, static_cast<size_t>(R) * D * 4);
      shared_down(q_, ms, R, sact, lw, y);
      tap(pre + ".ffn.shared_experts/out", y, "f32", R, D);
    }
    shared_down(q_, ms, R, sact, lw, my);
  }
  }  // c554: end of the not-remote MoE
  // c542: with no tap reading the rounded FFN output, the bf16 round is folded into hc_post (same values, one launch less)
  const bool fold_round = hcf && !tap_;
  if (!fold_round) ops::round_bf16_f32(q_, my, static_cast<int64_t>(R) * D);
  pmark(PhaseProfile::kShared);
  tap(pre + ".ffn/out", my, "f32", R, D);
  if (fold_round) kd::hc_post_round_y(q_, hs, R, my, bf(stream2), coef_ffn_, bf(stream));
  else if (hcf) kd::hc_post<Bf>(q_, hs, R, my, bf(stream2), coef_ffn_, bf(stream));  // out of place: the fused path's residual is stream2
  else kd::hc_post<Bf>(q_, hs, R, my, bf(stream), coef_ffn_, bf(stream));
  pmark(PhaseProfile::kHcPost);
  tap(pre + "/out_h", stream, "bf16", R, 4 * D);
  std::swap(coef_carry_, coef_ffn_);  // this block's ffn pre-mix is the next attention's (and the final collapse's)
}

namespace {
// c726: all-reduce of a [R][D] fp32 partial; the peer reduce carries up to peer_rows rows per collective, longer calls (prompt chunks) go in pieces
void reduce_rows(tp4::Exchange &ex, int rank, const float *part, float *out, int R, int D) {
  const int step = ex.reduce_max_rows(D);
  for (int r0 = 0; r0 < R; r0 += step) {
    const int n = std::min(step, R - r0);
    ex.reduce_sum(rank, part + static_cast<int64_t>(r0) * D, out + static_cast<int64_t>(r0) * D, static_cast<int64_t>(n) * D);
  }
}
}  // namespace

// ---- c693 TP4 dense trunk ----------------------------------------------------------------------------------------------------------------
// Every card holds all 40 layers; each dense Linear is row-sliced (k never split) and its full output is gathered before the next
// op, so every value on every card is bit-identical to the one-card trunk. The routed experts use the all-cards IQ slices; the
// shared expert runs as local column (gate/up) and output-row (down) slices with two gathers. No per-layer stream gather: the
// hc mixers exchange 24 mixes + ss (hc mixes are row slices of fn, finished with the same split order), and hc_pre / hc_post
// are elementwise replicated on identical streams.
// c731 / c738: in-place repack of the TP4 wo_a / wo_b slices (one matrix at a time through a temp buffer: no extra VRAM beyond the largest matrix)
void Forward::wo_tile_prepare(const ModelWeights &w) {
  if (wo_tiled_ == -2) fail("XEN_DS41_WO_TILE: an earlier repack failed half way (some wo_a / wo_b slices may be scrambled in place): this Forward must not run, restart the server");  // c757
  if (wo_tiled_ != 0) return;
  if (!xenithium::ds41::wo_tile::enabled() || !tp4_) {  // c750: keyed on the attached exchange (set_tp4)
    wo_tiled_ = -1;
    return;
  }
  const d::Config &c = c_;
  // temp space = the idle "q" scratch (the cards are full: a malloc_device of even 10 MB failed with OUT_OF_DEVICE_MEMORY at the first request); the repack is row-local
  // (a row is rewritten inside itself, the scales inside their 32-row block), so it runs in chunks of whole 32-row blocks
  // c750: tp_ranks is > 1 only with the lean work space (XEN_DS41_TP4_LEAN): then c743's 16 MiB repack_tmp piece is the temp (q is 1/4 there); without lean q is the full size and stays the temp
  const bool lean_ws = o_.tp_ranks > 1;
  uint8_t *tmp = lean_ws ? repack_tmp() : s_.as<uint8_t>("q");
  const int64_t avail = lean_ws ? repack_tmp_bytes() : static_cast<int64_t>(o_.max_rows) * c.q_dim() * 2;
  q_.wait();
  int stage = 0, nmat = 0;
  bool wrote = false;  // c757: any in-place write started (then the shared Fp8Mat is poisoned and so is this Forward)
  try {
  for (const LayerWeights &lw : w.layers) {
    if (lw.layer < 0 || lw.layer >= c.layers) continue;  // c750: non-trunk (drafter) layers are never repacked
    for (const char *nm : {"attn.wo_a", "attn.wo_b"}) {
      const Fp8Mat *m = lw.fp8_mat(nm);
      if (!m) fail(std::string("XEN_DS41_WO_TILE: layer without fp8 ") + nm + " (needs the fp8 trunk)");
      {  // c750: the consumer (wo_tile_gemv in layer_tp4) takes its extents from the TP4 geometry; the producer must repack exactly that many rows
        const int64_t rk = tp_ranks();
        const bool kslice = lw.layer < c.layers && (tp4::qwen_bits() & 32) && std::string(nm) == "attn.wo_b";  // c777: the Qwen layout holds wo_b as a K slice: all hidden rows, k / ranks columns
        const int64_t want = (std::string(nm) == "attn.wo_a") ? (c.o_groups / rk) * c.o_lora : (kslice ? c.hidden : c.hidden / rk);
        if (m->n % rk != 0 || m->rows != (kslice ? m->n : m->n / rk) || m->rows != want) fail(std::string("XEN_DS41_WO_TILE: ") + nm + " rows held " + std::to_string(m->rows) + " != TP4 slice " + std::to_string(want));
      }
      if (m->wo_poisoned) fail(std::string("XEN_DS41_WO_TILE: ") + nm + " of layer " + std::to_string(lw.layer) + " is half repacked in place (an earlier repack failed after its first write): the weights are scrambled, restart the server");  // c757
      if (m->wo_tiled) continue;  // another Forward on the same weights already repacked it: never twice (a second repack would scramble the layout)
      if (m->rows != (((lw.layer < c.layers) && (tp4::qwen_bits() & 32) && std::string(nm) == "attn.wo_b") ? m->n : m->n / tp_ranks()) || m->rows < 1 || m->block != 32 || m->k % (128 * kd::kWoTileU) != 0 || (m->rows % 32) != 0) fail(std::string("XEN_DS41_WO_TILE: shape of ") + nm + " is not supported");
      uint8_t *wp = const_cast<uint8_t *>(m->w), *sp = const_cast<uint8_t *>(m->s);
      int64_t crow = std::min<int64_t>(m->rows, std::max<int64_t>(32, avail / m->k / 32 * 32));
      if (avail < 32 * m->k) fail("XEN_DS41_WO_TILE: scratch too small for the repack");
      for (int64_t r0 = 0; r0 < m->rows; r0 += crow) {
        const int64_t nr = std::min(crow, m->rows - r0);
        stage = 1;
        sycl::event e1 = kd::wo_tile_repack_w(q_, wp + r0 * m->k, tmp, nr, static_cast<int>(m->k));  // explicit event chain: no reliance on the queue being in order
        e1.wait();
        stage = 2;
        m->wo_poisoned = true;  // c757: from this first write on the matrix is half repacked until the last chunk is done; a failure BEFORE this point (shape check, scratch, first repack kernel) leaves it untouched
        wrote = true;
        kd::wo_tile_copy(q_, tmp, wp + r0 * m->k, nr * m->k).wait();
        stage = 3;
        sycl::event e2 = kd::wo_tile_repack_s(q_, sp + (r0 / 32) * (m->k / 32), tmp, nr, static_cast<int>(m->k));
        e2.wait();
        stage = 4;
        kd::wo_tile_copy(q_, tmp, sp + (r0 / 32) * (m->k / 32), kd::wo_tile_scale_bytes(nr, m->k)).wait();
      }
      stage = 5;
      m->wo_tiled = true;
      m->wo_poisoned = false;
      ++nmat;
    }
  }
  } catch (const std::exception &e) {
    // c757: the repack is in place, one 32-row block chunk at a time through the temp: a failure after the first chunk of a matrix leaves that matrix half repacked (and not flagged wo_tiled). The state is POISONED
    // (wo_tiled_ = -2): every later call fails at once instead of repacking the scrambled rows a second time or reading them untiled. (The whole matrix does not fit the temp: no swap is possible.)
    if (wrote) wo_tiled_ = -2;  // a failure before any write (shape / scratch checks) leaves everything untiled: the next call just fails the same way
    fail(std::string("XEN_DS41_WO_TILE prepare failed at step ") + std::to_string(stage) + ": " + e.what());
  }
  std::fprintf(stderr, "wo_tile active: %d matrices repacked (%zu layers, rank %d)\n", nmat, w.layers.size(), tp4_rank_);
  wo_tiled_ = 1;
}

void Forward::layer_tp4(const ModelWeights &w, const LayerWeights &lw, SeqState &st, int n, bool prefill, int64_t pos0) {
  if (!tp4_) fail("layer_tp4 without TP4 exchange");
  const d::Config &c = c_;
  const d::LayerRole &role = lw.role;
  const AttnWeights &a = lw.attn;
  const int L = lw.layer, R = n, D = c.hidden;
  if (role.engram && !engram_) fail("layer " + std::to_string(L) + " has Engram: not wired (XEN_DS41_ENGRAM=1 wires it)");
  tp4::Geom g;
  g.ranks = tp4_->ranks();
  g.hidden = c.hidden;
  g.moe_inter = c.moe_inter;
  g.topk = c.topk;
  g.q_lora = c.q_lora;
  g.heads = c.heads;
  g.head_dim = c.head_dim;
  g.o_groups = c.o_groups;
  g.o_lora = c.o_lora;
  g.index_heads = c.index_heads;
  g.index_dim = c.index_dim;
  g.index_topk = c.index_topk;
  g.vocab = c.vocab;
  g.n_routed = c.n_routed;
  g.hc_mult = c.hc_mult;
  g.hc_mix = c.hc_mix();
  g.layers = c.layers;
  g.check();
  const int rank = tp4_rank_;
  const int ranks = g.ranks;
  if (lw.fmt == TrunkFmt::fp8) {
    const std::vector<std::string> un = trunk_fp8_unwired_linears(lw);
    if (!un.empty()) {
      std::string list;
      for (size_t i = 0; i < un.size(); ++i) list += (i ? ", " : "") + un[i];
      fail("layer " + std::to_string(L) + ": DS41_TRUNK=fp8 has no fp8 GEMM for " + list);
    }
  }
  for (const Fp8Mat &m : lw.trunk_fp8)
    if (m.block != 32) fail("layer " + std::to_string(L) + ": " + m.name + ": TP4 fp8 trunk needs 32 x 32 scale blocks");
  const float eps = static_cast<float>(c.norm_eps);
  const bool fq = o_.fake_quant;
  auto &ex = *tp4_;
  // c764: a run_multi_tp4 call (R users, one decode row each): every per-sequence step below runs once per user with the 1-row arguments
  MultiCall *const mu = multi_;
  if (mu && (prefill || static_cast<int>(mu->st.size()) != R)) fail("layer_tp4: a multi-user call is R decode rows (one per user)");
  const int nseq = mu ? R : 1;  // sequences in this call
  auto seq_of = [&](int u) -> SeqState & { return mu ? *mu->st[static_cast<size_t>(u)] : st; };
  auto pos_of = [&](int u) -> int64_t { return mu ? mu->pos[static_cast<size_t>(u)] : pos0; };

  uint16_t *stream = s_.as<uint16_t>("stream");
  int64_t *pos = s_.as<int64_t>("pos");
  float *partial = s_.as<float>("hc_partial");
  float *y = s_.as<float>("y");
  uint16_t *xn = s_.as<uint16_t>("xn"), *xn_q = s_.as<uint16_t>("xn_q");
  const float *inv = static_cast<const float *>(inv_.data()) + (role.ratio ? 32 : 0);
  float *rscore = s_.as<float>("router_score");  // also holds the gathered 24 mixes (R * 24 floats) before the router runs
  float *ss_buf = s_.as<float>("core_part_ml");  // R floats: local ss of the hc mix (identical on every card)
  int32_t *meta = s_.as<int32_t>("idx_meta");
  int32_t *visible = meta, *nvalid = meta + o_.max_rows;
  int32_t *ids = s_.as<int32_t>("idx_ids");

  kd::HcShape hs;
  hs.hidden = D;
  hs.nsplit = kd::hc_split();
  auto hc_params = [&](const float *scale) {
    kd::HcParams p;
    for (int i = 0; i < 3; ++i) p.scale[i] = scale[i];
    p.iters = c.hc_iters;
    p.eps = static_cast<float>(c.hc_eps);
    p.norm_eps = eps;
    return p;
  };
  const int mcount = g.hc_mix_slice();
  const int qwb_ = (L < c.layers) ? tp4::qwen_bits() : 0;  // c726 Qwen-layout mode (XEN_DS41_TP4_QWEN=1, bit mask); c757 (audit 653795a): the same per-layer gate as the loader (device_weights.cpp), so a drafter layer can never take this path
  if ((qwb_ & 1) && (g.hc_mix != kd::kHcMix || g.hc_mix != tp4::kHcMixAll)) fail("XEN_DS41_TP4_QWEN bit 1: hc mixes " + std::to_string(g.hc_mix) + " != " + std::to_string(kd::kHcMix) + " (the full-fn path computes ALL mixes in one launch; mix / partial / coef buffers are sized for kHcMix)");
  const bool q_hc = qwb_ & 1, q_router = qwb_ & 2, q_gather = qwb_ & 4, q_bcast = qwb_ & 8, q_act = qwb_ & 16, q_wob = qwb_ & 32;
  auto hc_mix_slice = [&](const float *fn_local, const float *base, const float *scale, float *coef_out) {
    // local 6 mix rows -> partial [R][nsplit][7] -> local mixes (split order) -> gather full 24 -> same RMS/scale/Sinkhorn
    if (q_hc) {  // c726: the full fn rows are on every card: all 24 mixes locally (same per-mix order, same bits), no gather
      kd::hc_mix_partial_rows<Bf>(q_, hs, R, bf(stream), fn_local, g.hc_mix, partial);
      kd::hc_mix_rows_finish(q_, hs, R, partial, g.hc_mix, rscore, ss_buf);
    } else {
      kd::hc_mix_partial_rows<Bf>(q_, hs, R, bf(stream), fn_local, mcount, partial);
      kd::hc_mix_rows_finish(q_, hs, R, partial, mcount, coef_out, ss_buf);
      ex.gather_rows(rank, coef_out, rscore, R, mcount, g.hc_mix, 4);
    }
    kd::hc_finish_mixes(q_, hs, R, rscore, ss_buf, base, hc_params(scale), coef_out);
  };
  const bool fine = o_.fine_taps && static_cast<bool>(tap_);
  const std::string pre = "layers." + std::to_string(L);
  const bool cont = prefill && pos0 > 0;                   // c742: a continuation (verify) call
  const bool verify = o_.mtp && cont && n <= SeqState::kMaxVerify;   // c749: gated by ForwardOptions::mtp (plain servers are unchanged). c742: decode-slot-order window path (as layer()); larger chunks keep the c693 linear path
  tap(pre + "/in_h", stream, "bf16", R, 4 * D);

  // c793 XEN_DS41_PF_SKIP: prompt rows no later work reads. Layers after the last kv-source layer ls keep nothing but their 128-row window ring (the compressed pool and
  // the indexer keys belong to the kv sources, layers 2 / 8 / 14 / 20 here), and a layer's output only feeds the next layer's input. A row r of the prompt (length N) is
  // read again only by (a) a later query inside the window (r >= N - 128 for the decode, the last row's logits included) and (b) the rows that need it for (a): by induction
  // layer L needs its K/V and output for rows >= N - 128 * (layers - L). So a chunk that ends at or before that bound skips layer L (L > ls) or, for L == ls, keeps only the
  // compressor + indexer keys (every row feeds the pool). Layers before ls and the last chunk run in full. Same bits for every row that is ever read; rows below the bound
  // see zeros in their window ring and are never read.
  PfSkip skip_mode = PfSkip::full;
  if (pf_skip_end_ > 0 && prefill && !verify && !mu && !tap_ && !fine && !c.kv_sources.empty()) {
    skip_mode = pf_skip_mode(L, c.layers, c.kv_sources.back(), A::kWindow, pf_skip_end_, pos0, n);
    if (skip_mode != PfSkip::full) ++pf_skip_done_;
  }
  if (skip_mode == PfSkip::none) return;

  if (role.engram) {
    if (mu) engram_layer_multi(lw, R);
    else engram_layer(lw, R, pos0);
    tap(pre + ".engram/out", stream, "bf16", R, 4 * D);
    pmark(PhaseProfile::kEngram);
  }

  if (o_.mtp && mtp_tap_on_) {  // c742: DSpark main hidden = the mean over the streams ENTERING layers 37 / 38 / 39 (after any Engram), every row (the streams are replicated on every card)
    int ti = -1;
    for (size_t i = 0; i < c.dspark_targets.size(); ++i)
      if (c.dspark_targets[i] == L) ti = static_cast<int>(i);
    if (ti >= 0) {
      uint16_t *mh = s_.as<uint16_t>("mtp_mh");
      const uint16_t *sx = stream;
      const int64_t DD = D;
      q_.parallel_for<C742MainHiddenK>(sycl::range<2>(static_cast<size_t>(R), static_cast<size_t>(D)), [=](sycl::id<2> id) {
        const int64_t r = static_cast<int64_t>(id[0]), d = static_cast<int64_t>(id[1]);
        const uint16_t *x = sx + r * 4 * DD + d;
        const float v = (A::bf16f(x[0]) + A::bf16f(x[DD]) + A::bf16f(x[2 * DD]) + A::bf16f(x[3 * DD])) * 0.25f;
        mh[(r * 3 + ti) * DD + d] = A::f2bf(v);
      });
    }
  }

  // ---- attention sublayer ----------------------------------------------------------------------------------------------------------------
  // c732 / c738 XEN_DS41_HC_NORM (default off): replicated on every card (the whole 24 mixers, no gather): mHC partial + finish + pre-mix + RMS norm + act quant in ONE launch
  const bool hcn = hcn_ && lw.hc_attn_fn_full && lw.hc_ffn_fn_full && R <= kd::kHcNormMaxRows && kd::hc_norm_shape_ok(D, hs.nsplit, R) && !tap_ && !fine;
  // c757: stream2 is used ONLY on the hcn branches below (hc_norm_fused post / hc_post_round_y). Without HC_NORM (or when this call is not hcn) the lean plan keeps a 16-byte piece (runtime_plan.cpp), so no unchecked pointer
  // is taken there: nullptr, and a use outside an hcn branch would fault at once instead of overrunning the arena neighbour. The hcn branch is the checked accessor (throws when the piece is too small).
  uint16_t *stream2 = hcn ? s_.as<uint16_t>("stream2", static_cast<int64_t>(R) * c.hc_mult * c.hidden) : nullptr;
  if (hcn) {
    kd::hc_norm_fused<false, false>(q_, hs, R, bf(stream), nullptr, nullptr, coef_carry_, nullptr, lw.hc_attn_fn_full, lw.hc_attn_base, hc_params(lw.hc_attn_scale), partial,
                                    hc_cnt_, coef_attn_, lw.attn_norm, eps, xn, xn_q);
  } else {
    hc_mix_slice(lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale, coef_attn_);
    kd::hc_pre<Bf>(q_, hs, R, bf(stream), coef_carry_, y);
    ops::rmsnorm<float>(q_, y, lw.attn_norm, R, D, eps, true, xn);
    tap(pre + ".attn_norm", xn, "bf16", R, D);
    ops::fq_fp8_rows_bf16_to(q_, xn, xn_q, R, D);
  }
  pmark(PhaseProfile::kHcAttn);
  // c793: the compressor + indexer-key block of a kv-source layer, one lambda so the full layer and the kv-only layer (prompt rows no later layer reads) run the same code.
  // proj_here: this block runs its own compressor projections + gathers (false when the merged q_gather collective already produced them).
  auto comp_phase = [&](bool proj_here) {
      float *ckv = s_.as<float>("comp_kv"), *csc = s_.as<float>("comp_score");
      const bool rb = comp_proj_round_bf16(role.ratio);
      if (proj_here) {
        ops::gemm_bf16<uint16_t, float>(q_, xn, a.comp_wkv, R, g.comp_slice(), D, ckv, rb);
        ex.gather_rows(rank, ckv, ckv, R, g.comp_slice(), A::kD, 4);
      }
      if (fine) tap(pre + ".attn.compressor.wkv/out", ckv, "f32", R, A::kD);
      if (role.has_gate) {
        if (proj_here) {
          ops::gemm_bf16<uint16_t, float>(q_, xn, a.comp_wgate, R, g.comp_slice(), D, csc, false);
          ex.gather_rows(rank, csc, csc, R, g.comp_slice(), A::kD, 4);
        }
        if (fine) tap(pre + ".attn.compressor.wgate/out", csc, "f32", R, A::kD);
      }
      for (int u = 0; u < nseq; ++u) {  // c764: once (single sequence, the R rows of the call) or per user (row u, the 1-row arguments)
      const int rn = mu ? 1 : R;
      SeqState &su = seq_of(u);
      A::CompressArgs ca;
      ca.ratio = role.ratio;
      ca.pos0 = pos_of(u);
      ca.n = (verify && tree_on_) ? tree_lay_.nc : rn;  // c774: a tree call's chain rows (tile 0); the branch tiles follow below
      ca.kv = ckv + static_cast<int64_t>(u) * A::kD;
      ca.score = role.has_gate ? csc + static_cast<int64_t>(u) * A::kD : nullptr;
      ca.st_kv = role.ratio > 1 ? su.st_kv(L) : nullptr;
      ca.st_score = role.ratio > 1 ? su.st_score(L) : nullptr;
      ca.norm_w = a.comp_norm;
      ca.eps = eps;
      ca.inv = inv;
      const int64_t cj0 = A::comp_first_group(ca);
      ca.fq_fp4 = fq && !su.fp4();  // c790: with nvfp4 pools the encode kernel does the fp4 round trip (same arithmetic); staging row g = group cj0 + g
      ca.pool = su.fp4() ? s_.as<uint16_t>("kvq_stage") - cj0 * A::kD : su.pool(L);
      ca.latent = s_.as<uint16_t>("latent");
      // c733/c738 XEN_DS41_ATTN_DEC: decode rows only, and only for the ratios the decode kernel supports (1 and 2: gated per layer, it throws otherwise)
      if (step_graph_submit_) ca.pos0_dev = pos;  // c785 (graph recording): fixed 1-group launch, pos0 on the device (same bits as the _dec launch)
      if (attn_dec_ && !step_graph_submit_ && !prefill && rn <= 4 && (role.ratio == 1 || role.ratio == 2)) kd::attn_compress_dec(q_, ca);
      else kd::attn_compress(q_, ca);
      if (role.ratio > 1) kd::attn_comp_state_save(q_, ca);
      if (verify && role.ratio > 1) {  // c742 (c555): this call's compressor rows, for rollback()
        float *cs = st.comp_save(L);
        q_.memcpy(cs, ckv, static_cast<size_t>(R) * A::kD * 4);
        q_.memcpy(cs + static_cast<int64_t>(SeqState::kMaxVerify) * A::kD, csc, static_cast<size_t>(R) * A::kD * 4);
      }
      const int groups = A::comp_groups(ca);
      if (su.fp4() && groups > 0) kd::attn_kv_fp4_encode(q_, s_.as<uint16_t>("kvq_stage"), groups, true, su.pool_q(L) + cj0 * kvfp4::kKvCodeB, su.pool_s(L) + cj0 * kvfp4::kKvScaleB);
      if (step_graph_submit_ && role.index_keys) {  // c785 / c694: fixed 1-group decode launch, pos0 on the device; no completed group = the kernel returns
        A::IdxKeyArgs ia;
        ia.groups = (R + role.ratio - 1) / role.ratio;
        ia.ratio = role.ratio;
        ia.j0 = 0;
        ia.latent = ca.latent;
        ia.wk = a.idx_wk;
        ia.knorm = a.idx_k_norm;
        ia.eps = eps;
        ia.inv = inv;
        ia.fq_fp4 = fq;
        ia.index_k = st.idx_keys(L);
        ia.pos0_dev = pos;
        ia.n = R;  // c785: a verify window completes up to ceil(R / ratio) groups
        kd::attn_idx_key(q_, ia);
      } else if (role.index_keys && groups > 0) {
        A::IdxKeyArgs ia;
        ia.groups = groups;
        ia.ratio = role.ratio;
        ia.j0 = A::comp_first_group(ca);
        ia.latent = ca.latent;
        ia.wk = a.idx_wk;
        ia.knorm = a.idx_k_norm;
        ia.eps = eps;
        ia.inv = inv;
        ia.fq_fp4 = fq && !su.fp4();
        ia.index_k = su.fp4() ? s_.as<uint16_t>("idxq_stage") - ia.j0 * A::kIdxDim : su.idx_keys(L);
        if (attn_dec_ && !prefill && rn <= 4) kd::attn_idx_key_dec(q_, ia);
        else kd::attn_idx_key(q_, ia);
        if (su.fp4()) kd::attn_kv_fp4_encode(q_, s_.as<uint16_t>("idxq_stage"), groups, false, su.idx_q(L) + ia.j0 * kvfp4::kIdxCodeB, su.idx_s(L) + ia.j0 * kvfp4::kIdxScaleB);
      }
      if (verify && tree_on_) {  // c774: every branch tile through the same compressor launch (its rows at positions pos0 + d0 .., the parent's input in the
                                 // ratio-2 state slot), its rows copied to the stash, the logical rows and the state restored (tree_prepare's streams)
        for (size_t tt = 1; tt < tree_lay_.tiles.size(); ++tt) {
          const TreeLayout::Tile &tl = tree_lay_.tiles[tt];
          tree_run_stream(tree_stream(L, static_cast<int>(tt), 0));
          A::CompressArgs cb = ca;
          cb.pos0 = pos0 + tl.d0;
          cb.n = tl.m;
          cb.kv = ckv + static_cast<int64_t>(tl.r0) * A::kD;
          cb.score = role.has_gate ? csc + static_cast<int64_t>(tl.r0) * A::kD : nullptr;
          const int64_t cjb = A::comp_first_group(cb);
          if (su.fp4()) cb.pool = s_.as<uint16_t>("kvq_stage") - cjb * A::kD;  // c819: nvfp4 pools: the tile's rows go to the staging buffer (row g = group cjb + g), then the encode kernel writes the pool codes (the stash copy streams read those)
          kd::attn_compress(q_, cb);
          const int gb = A::comp_groups(cb);
          if (su.fp4() && gb > 0) kd::attn_kv_fp4_encode(q_, s_.as<uint16_t>("kvq_stage"), gb, true, su.pool_q(L) + cjb * kvfp4::kKvCodeB, su.pool_s(L) + cjb * kvfp4::kKvScaleB);
          if (role.index_keys && gb > 0) {
            A::IdxKeyArgs ib;
            ib.groups = gb;
            ib.ratio = role.ratio;
            ib.j0 = A::comp_first_group(cb);
            ib.latent = cb.latent;
            ib.wk = a.idx_wk;
            ib.knorm = a.idx_k_norm;
            ib.eps = eps;
            ib.inv = inv;
            ib.fq_fp4 = fq && !su.fp4();
            ib.index_k = su.fp4() ? s_.as<uint16_t>("idxq_stage") - ib.j0 * A::kIdxDim : st.idx_keys(L);
            kd::attn_idx_key(q_, ib);
            if (su.fp4()) kd::attn_kv_fp4_encode(q_, s_.as<uint16_t>("idxq_stage"), gb, false, su.idx_q(L) + ib.j0 * kvfp4::kIdxCodeB, su.idx_s(L) + ib.j0 * kvfp4::kIdxScaleB);  // c819
          }
          tree_run_stream(tree_stream(L, static_cast<int>(tt), 1));
        }
      }
      }  // c764: users
      pmark(PhaseProfile::kCompress);
  };
  const bool comp_here = tp4::comp_proj_here(role.ratio, role.kv_owner);  // c777 audit: ONE predicate for the merged producer and the consumer block below (compressor projections on this layer)
  if (skip_mode == PfSkip::comp_only) {  // c793: layer ls of a prompt chunk below the cone: the compressed pool + indexer keys of its rows, nothing else
    if (!comp_here || !role.ratio) fail("layer_tp4 PF_SKIP: the last kv-source layer has no compressor");
    comp_phase(true);
    return;
  }

  // c730 (XEN_DS41_QKV_V2, default off): the attention-input projections at decode / verify rows (<= 4) take the v2 fp8 GEMV (bit identical to gemv_fp8, proved for rows 1..4 only; gated like trunk_gemm: 32-block scales and XEN_DS41_GEMV on; falls back to gemv_fp8 when its alignment rules fail)
  // c763 XEN_DS41_PF_TRUNK: prompt chunks (>= 64 rows) take the c691 XMX GEMM (bf16 DPAS on the exact e4m3 x e8m0 values; fp32 order differs from the GEMV)
  const bool pft = pf_trunk_ && R >= pf_trunk_min_ && !fine;
  namespace txl = xenithium::kernels::ds41::trunk_xmx;
  auto qkv_gemm = [&](const Fp8Mat *m, const uint16_t *bfw, const uint16_t *x, int n, int k, uint16_t *out) {
    if (m && kd::dpas_qkv_enabled() && m->block == 32 && kd::dpas_gemv(q_, x, m->w, m->s, R, n, k, out, nullptr, false)) return;  // c747 DPAS split-K (XEN_DS41_DPAS_QKV, default off)
    if (pft && m && m->block == 32 && txl::plain_shape_ok(R, n, k)) {
      kd::fp8_gemm_xmx_u16(q_, x, m->w, m->s, R, n, k, out);
      return;
    }
    if (m && R <= 4 && kd::gemv_qkv_enabled() && m->block == 32 && xenithium::ds41::gemv_fast::enabled()) kd::gemv_fp8_v2<uint16_t, uint16_t>(q_, x, m->w, m->s, R, n, k, out, false);
    else ops::trunk_gemm<uint16_t, uint16_t>(q_, x, bfw, m ? m->w : nullptr, m ? m->s : nullptr, R, n, k, out);
  };
  uint16_t *qr = s_.as<uint16_t>("qr"), *qr_n = s_.as<uint16_t>("qr_n"), *qb = s_.as<uint16_t>("q"), *kv = s_.as<uint16_t>("kv");
  const Fp8Mat *fp8_wq_a = lw.fp8_mat("attn.wq_a");
  qkv_gemm(fp8_wq_a, a.wq_a, xn_q, g.q_lora_slice(), D, qr);
  // c726: in the Qwen layout the qr / kv / compressor slices (all functions of xn) leave in ONE collective
  float *ckv_q = nullptr, *csc_q = nullptr;
  if (q_gather) {
    tp4::Exchange::GatherSeg segs[4];
    int ns = 0;
    segs[ns++] = {qr, qr, g.q_lora_slice(), 2, R};
    const Fp8Mat *fp8_wkv0 = lw.fp8_mat("attn.wkv");
    uint16_t *kv0 = s_.as<uint16_t>("kv");
    qkv_gemm(fp8_wkv0, a.wkv, xn_q, g.wkv_slice(), D, kv0);
    segs[ns++] = {kv0, kv0, g.wkv_slice(), 2, R};
    if (comp_here) {
      ckv_q = s_.as<float>("comp_kv");
      csc_q = s_.as<float>("comp_score");
      const bool rb0 = comp_proj_round_bf16(role.ratio);
      ops::gemm_bf16<uint16_t, float>(q_, xn, a.comp_wkv, R, g.comp_slice(), D, ckv_q, rb0);
      segs[ns++] = {ckv_q, ckv_q, g.comp_slice(), 4, R, rb0};  // c814: rb0 = the projection is rounded to bf16 on the card: exact on the bf16 wire (XEN_DS41_XCHG_ALL=2)
      if (role.has_gate) {
        ops::gemm_bf16<uint16_t, float>(q_, xn, a.comp_wgate, R, g.comp_slice(), D, csc_q, false);
        segs[ns++] = {csc_q, csc_q, g.comp_slice(), 4, R};
      }
    }
    ex.gather_multi(rank, segs, ns, false, ex.xchg_all() >= 1);  // c814: batched kernels (XEN_DS41_XCHG_ALL)
  } else {
    ex.gather_rows(rank, qr, qr, R, g.q_lora_slice(), c.q_lora, 2, 0xffffffffu, false, ex.xchg_all() >= 1);
  }
  if (fine) tap(pre + ".attn.wq_a/out", qr, "bf16", R, c.q_lora);
  ops::rmsnorm<uint16_t>(q_, qr, a.q_norm, R, c.q_lora, eps, false, qr_n);
  if (fine) tap(pre + ".attn.q_norm/out", qr_n, "bf16", R, c.q_lora);
  ops::fq_fp8_rows_bf16(q_, qr_n, R, c.q_lora);
  const Fp8Mat *fp8_wq_b = lw.fp8_mat("attn.wq_b");
  qkv_gemm(fp8_wq_b, a.wq_b, qr_n, g.q_dim_slice(), c.q_lora, qb);
  {
    A::QRopeArgs qa;
    qa.tokens = R;
    qa.heads = g.heads_slice();
    qa.q = qb;
    qa.pos = pos;
    qa.inv = inv;
    kd::attn_q_rope(q_, qa);
  }
  const Fp8Mat *fp8_wkv = lw.fp8_mat("attn.wkv");
  if (!q_gather) {
    qkv_gemm(fp8_wkv, a.wkv, xn_q, g.wkv_slice(), D, kv);
    ex.gather_rows(rank, kv, kv, R, g.wkv_slice(), c.head_dim, 2, 0xffffffffu, false, ex.xchg_all() >= 1);
  }
  if (fine) tap(pre + ".attn.wkv/out", kv, "bf16", R, c.head_dim);
  uint16_t *kv_lin = s_.as<uint16_t>("kv_lin");
  const int64_t lin0 = (prefill && !verify) ? std::max<int64_t>(0, pos0 - (A::kWindow - 1)) : pos0;
  const int prev = static_cast<int>(pos0 - lin0);
  uint16_t *kv_new = kv_lin + static_cast<int64_t>(prev) * c.head_dim;
  {
    A::KvPrepArgs ka;
    ka.tokens = R;
    ka.x = kv;
    ka.norm_w = a.kv_norm;
    ka.eps = eps;
    ka.pos = pos;
    ka.inv = inv;
    ka.fq_fp8 = fq;
    ka.lin_by_token = verify && tree_on_;  // c774: tree rows share positions; kv_lin keeps them by row
    if (!verify && prefill && prev > 0) {
      uint16_t *ring_in = st.ring(L);
      const int64_t l0 = lin0;
      q_.parallel_for<C693WinPrevK>(sycl::range<2>(static_cast<size_t>(prev), static_cast<size_t>(A::kD)), [=](sycl::id<2> id) {
        const int r = static_cast<int>(id[0]), cc = static_cast<int>(id[1]);
        kv_lin[static_cast<int64_t>(r) * A::kD + cc] = ring_in[((l0 + r) % A::kWindow) * A::kD + cc];
      });
    }
    if (prefill) {
      ka.lin = kv_lin;
      ka.lin0 = lin0;
      ka.lin_rel = step_graph_submit_;  // c785: a recorded verify window writes row t (lin0 == pos0 there)
    } else {
      ka.ring = st.ring(L);
      ka.ring_tok_stride = 0;
    }
    if (mu) {  // c764: row u into user u's window ring at its own position (the 1-row decode launch of a single-user step)
      for (int u = 0; u < R; ++u) {
        A::KvPrepArgs ku = ka;
        ku.tokens = 1;
        ku.x = kv + static_cast<int64_t>(u) * c.head_dim;
        ku.pos = pos + u;
        ku.ring = seq_of(u).ring(L);
        kd::attn_kv_prep(q_, ku);
      }
    } else
      kd::attn_kv_prep(q_, ka);
    if (verify && tree_on_) {  // c774: a draft-tree call: row t's copy has its ANCESTORS (and itself) at their depth slots (pos0 + depth) % 128, the rest
                               // as before the call (a decode of its path); the slots the physical rows overwrite are saved first, as below
      uint16_t *rr = s_.as<uint16_t>("ring_rows"), *ring = st.ring(L), *sv = st.ring_save(L);
      const uint16_t *lin = kv_lin;
      const int64_t p0 = pos0;
      const int nr = R;
      const uint32_t *anc = tree_dev_, *dep = tree_dev_ + TreeLayout::kMaxRows;
      q_.parallel_for<C774RingRowsK>(sycl::range<3>(static_cast<size_t>(R), static_cast<size_t>(A::kWindow), static_cast<size_t>(A::kD)), [=](sycl::id<3> id) {
        const int t = static_cast<int>(id[0]), sl = static_cast<int>(id[1]), cc = static_cast<int>(id[2]);
        uint16_t v = ring[static_cast<int64_t>(sl) * A::kD + cc];
        const uint32_t m = anc[t];
        for (int j = 0; j <= t; ++j)
          if (((m >> j) & 1u) && (p0 + static_cast<int64_t>(dep[j])) % A::kWindow == sl) v = lin[static_cast<int64_t>(j) * A::kD + cc];
        rr[(static_cast<int64_t>(t) * A::kWindow + sl) * A::kD + cc] = v;
        if (t == 0 && sl < nr) sv[static_cast<int64_t>(sl) * A::kD + cc] = ring[((p0 + sl) % A::kWindow) * A::kD + cc];
      });
    } else if (verify) {  // c742 (c555): a verify call: every row must see the window exactly as a decode step at its position would (ring SLOT order),
                   // so row t gets a copy of the ring with rows 0..t written at their slots; the slots this call overwrites are saved first
      uint16_t *rr = s_.as<uint16_t>("ring_rows"), *ring = st.ring(L), *sv = st.ring_save(L);
      const uint16_t *lin = kv_lin;
      const int64_t p0 = pos0;
      const int64_t *pd = step_graph_submit_ ? pos : nullptr;  // c785: recorded: the window start comes from the device position array
      const int nr = R;
      q_.parallel_for<C742RingRowsK>(sycl::range<3>(static_cast<size_t>(R), static_cast<size_t>(A::kWindow), static_cast<size_t>(A::kD)), [=](sycl::id<3> id) {
        const int t = static_cast<int>(id[0]), sl = static_cast<int>(id[1]), cc = static_cast<int>(id[2]);
        const int64_t pb = pd ? pd[0] : p0;
        uint16_t v = ring[static_cast<int64_t>(sl) * A::kD + cc];
        for (int j = 0; j <= t; ++j)
          if ((pb + j) % A::kWindow == sl) v = lin[static_cast<int64_t>(j) * A::kD + cc];
        rr[(static_cast<int64_t>(t) * A::kWindow + sl) * A::kD + cc] = v;
        if (t == 0 && sl < nr) sv[static_cast<int64_t>(sl) * A::kD + cc] = ring[((pb + sl) % A::kWindow) * A::kD + cc];
      });
    }
    if (prefill) ops::ring_seed(q_, kv_new, R, pos0, st.ring(L), step_graph_submit_ ? pos : nullptr);
  }
  pmark(PhaseProfile::kQkv);

  // compressed pool and indexer
  if (role.ratio) {
    const int src = role.kv_from;
    if (comp_here) {
      comp_phase(!q_gather);
    }
    if (role.index_source) {
      // c721: this copy is ASYNCHRONOUS (nothing waits on the host between the TP4 collectives when the peer exchange is on), so the host source must outlive it:
      // a persistent per-layer slot (rewritten only by the next token, after the logits read-back drained the queue), not a vector that dies at the end of this block
      if (tp4_vis_.size() < static_cast<size_t>(c.layers) * static_cast<size_t>(o_.max_rows)) tp4_vis_.assign(static_cast<size_t>(c.layers) * static_cast<size_t>(o_.max_rows), 0);
      int32_t *visp = visible;
      if (step_graph_submit_) {  // c785: the visible width lives in a fixed per-layer slot that the host refreshes before every replay
        const int slot = (static_cast<size_t>(L) < vis_slot_of_layer_.size()) ? vis_slot_of_layer_[static_cast<size_t>(L)] : -1;
        if (slot < 0) fail("TP4 step graph: layer " + std::to_string(L) + " has no visible slot");
        visp = vis_slots_ + static_cast<size_t>(slot) * SeqState::kMaxVerify;  // c785: kMaxVerify rows per layer slot
      } else {
      int32_t *vis = tp4_vis_.data() + static_cast<size_t>(L) * static_cast<size_t>(o_.max_rows);
      for (int t = 0; t < R; ++t) vis[t] = static_cast<int32_t>((mu ? mu->pos[static_cast<size_t>(t)] + 1 : pos0 + ((verify && tree_on_) ? tree_lay_.depth[t] : t) + 1) / role.ratio);  // c774: a tree row's depth position
      q_.memcpy(visible, vis, static_cast<size_t>(R) * 4);
      }
      const int64_t width = [&] {  // c764: a multi-user call: the widest user (the per-user widths are used below)
        if (!mu) return (pos0 + R) / role.ratio;
        int64_t wm = 0;
        for (int u = 0; u < R; ++u) wm = std::max<int64_t>(wm, (mu->pos[static_cast<size_t>(u)] + 1) / role.ratio);
        return wm;
      }();
      if (width > idx_stride_) fail("compressed rows exceed the work space (max_ctx)");
      if (width > 0) {
        // wq_b is row-sliced by indexer head; every card computes its 8 heads, the owner (rank 0) gathers the full 32-head
        // q, weights_proj (replicated), indexer score + top-512, then broadcasts ids + nvalid to all cards.
        uint16_t *iq = s_.as<uint16_t>("idx_q"), *iw = s_.as<uint16_t>("idx_w", static_cast<int64_t>(R) * c.index_heads);
        const Fp8Mat *fp8_idx_wqb = lw.fp8_mat("attn.indexer.wq_b");
        ops::trunk_gemm<uint16_t, uint16_t>(q_, qr_n, a.idx_wq_b, fp8_idx_wqb ? fp8_idx_wqb->w : nullptr, fp8_idx_wqb ? fp8_idx_wqb->s : nullptr, R,
                                             g.idx_wq_b_slice(), c.q_lora, iq);
        // c793 XEN_DS41_IDX_SHARD: a prompt chunk (>= 64 rows, one sequence) splits its query rows over the cards: every card gets the full q, scores + selects rows [rs, re) with
        // the unchanged per-token kernels (same bits), and the ids / nvalid of every part are broadcast by their owner. Decode / verify / multi-user calls keep the rank-0 path.
        const bool shard = idx_shard_ && prefill && !mu && !verify && ranks > 1 && R >= 64;
        const int rs = shard ? static_cast<int>(static_cast<int64_t>(R) * rank / ranks) : 0, re = shard ? static_cast<int>(static_cast<int64_t>(R) * (rank + 1) / ranks) : R;
        ex.gather_rows(rank, iq, (rank == 0 || shard) ? static_cast<void *>(iq) : nullptr, R, g.idx_wq_b_slice(), c.index_heads * c.index_dim, 2, shard ? 0xffffffffu : 1u);
        if (rank == 0 || shard) {
          ops::gemm_bf16<uint16_t, uint16_t>(q_, xn + static_cast<int64_t>(rs) * D, a.idx_weights_proj, re - rs, c.index_heads, D, iw + static_cast<int64_t>(rs) * c.index_heads);
          A::IdxQArgs qa;
          qa.tokens = re - rs;
          qa.q = iq + static_cast<int64_t>(rs) * c.index_heads * c.index_dim;
          qa.pos = pos + rs;
          qa.inv = inv;
          qa.fq_fp4 = fq;
          if (attn_dec_ && !prefill && R <= 4) kd::attn_idx_q_dec(q_, qa);
          else kd::attn_idx_q(q_, qa);
          // c757: this block runs on rank 0 ONLY (the `if (rank == 0)` above): ranks 1..3 hold a 1-row idx_score (runtime_plan IR) and never reach this checked accessor, whatever R (9 .. 16 verify rows included);
          // rank 0's piece is idx_tile (or max_rows) rows, the accessor asks for min(tile, R) <= that many.
          float *score = s_.as<float>("idx_score", static_cast<int64_t>(std::min(idx_tile_ > 0 ? idx_tile_ : R, R)) * idx_stride_);
          // c743: score + select idx_tile tokens at a time through an idx_tile-row score buffer (0 = the whole call). Every step is per token (cand::indexer_step included, it is
          // idempotent per call), the tile addresses q / w / visible / ids / nvalid / cblk / ncblk with its token offset: the same kernels on the same rows, so the same bits.
          const int itile = idx_tile_ > 0 ? idx_tile_ : R;
          const bool tree_tiles = verify && tree_on_ && !mu;  // c774: tree tiles one after another, each branch tile with its path's stash keys swapped in
          const int ntt = tree_tiles ? static_cast<int>(tree_lay_.tiles.size()) : 1;
          for (int u = 0; u < nseq; ++u) {  // c764: once (single sequence) or per user: row u with user u's keys, width and candidate carry
          const int row0 = mu ? u : rs, rseg = mu ? 1 : (re - rs);
          SeqState &su = seq_of(u);
          const int64_t wseg = mu ? (mu->pos[static_cast<size_t>(u)] + 1) / role.ratio : width;
          if (wseg == 0) {  // only in a multi-user call (width > 0 otherwise): this user has no compressed row yet, as the width-0 branch below
            q_.memset(nvalid + row0, 0, 4);
            q_.memset(ids + static_cast<int64_t>(row0) * c.index_topk, 0xff, static_cast<size_t>(c.index_topk) * 4);
            continue;
          }
          const int64_t cblk_off = static_cast<int64_t>(row0) * c.candidate_blocks;  // mu: row u; c793 shard: this card's first row; else 0  // idx_cblk holds max_rows x candidate_blocks on the owner
          xenithium::ds41::cand::Carry &carry_u = mu ? mu->carry[static_cast<size_t>(u)] : cand_carry_;
          for (int tt = 0; tt < ntt; ++tt) {
          const int ta = tree_tiles ? tree_lay_.tiles[static_cast<size_t>(tt)].r0 : 0;
          const int tb = tree_tiles ? ta + tree_lay_.tiles[static_cast<size_t>(tt)].m : rseg;
          if (tt > 0) tree_run_stream(tree_stream(L, tt, 2));
          for (int t0 = ta; t0 < tb; t0 += itile) {
          const int tn = std::min(itile, tb - t0);
          A::IdxScoreArgs sa;
          sa.tokens = tn;
          sa.q = iq + static_cast<int64_t>(row0 + t0) * c.index_heads * c.index_dim;
          sa.w = iw + static_cast<int64_t>(row0 + t0) * c.index_heads;
          sa.wscale = 1.0f / std::sqrt(static_cast<float>(c.index_dim)) / std::sqrt(static_cast<float>(c.index_heads));
          sa.keys = su.idx_keys(src);
          if (su.fp4()) sa.keysq = su.idx_q(src), sa.keyss = su.idx_s(src);
          sa.keys_tok_stride = 0;
          sa.width = static_cast<int>(wseg);
          sa.visible = visp + row0 + t0;
          sa.score = score;
          sa.stride = idx_stride_;
          A::SelectArgs se;
          se.tokens = tn;
          se.score = score;
          se.stride = idx_stride_;
          se.width = static_cast<int>(wseg);
          se.visible = visp + row0 + t0;
          se.topk = c.index_topk;
          se.ids = ids + static_cast<int64_t>(row0 + t0) * c.index_topk;
          se.nvalid = nvalid + row0 + t0;
          if (step_graph_submit_) {  // c785 / c694: fixed launch grids, the real widths are read from visible[t] on the device
            const int gr = static_cast<int>(graph_bucket_rows_);
            sa.dyn_width = true;
            sa.width = gr;
            sa.grid_rows = gr;
            se.dyn_width = true;
            se.width = gr;
          }
          if (!cand_) {
            if (idx_fast_) {
              kd::attn_idx_score_fast(q_, sa, s_.as<uint32_t>("idx_tm"), nullptr, nullptr);
              kd::attn_idx_select_fast(q_, se, s_.as<uint32_t>("idx_tm"), nullptr);
            } else {
              kd::attn_idx_score(q_, sa);
              kd::attn_idx_select(q_, se);
            }
          } else {  // XEN_DS41_CAND=1: the two-level flow of cand_flow.hpp on the owner; the owner runs all layers in order so its
                    // cand_carry_ is the layer-20 carry for layers 24..36 in this call (the server pushes one history per call)
            int32_t *cblk = s_.as<int32_t>("idx_cblk"), *ncblk = meta + 2 * o_.max_rows;
            const bool fast = idx_fast_;
            uint32_t *iftm = fast ? s_.as<uint32_t>("idx_tm") : nullptr;
            uint32_t *ifbm = fast ? s_.as<uint32_t>("idx_bm") : nullptr;
            uint32_t *ifbk = fast ? s_.as<uint32_t>("idx_bk") : nullptr;
            const auto imode = cand::mode_of(role.index_source, role.candidate_source, role.uses_candidates);
            const bool csrc = imode == cand::Mode::source;
            cand::Ops ops;
            ops.score_full = [&] {
              if (fast) kd::attn_idx_score_fast(q_, sa, iftm, csrc ? ifbm : nullptr, csrc ? ifbk : nullptr);
              else kd::attn_idx_score(q_, sa);
            };
            ops.block_select = [&](int blocks) {
              A::BlockSelectArgs ba;
              ba.tokens = tn;
              ba.score = score;
              ba.stride = idx_stride_;
              ba.width = static_cast<int>(wseg);
              ba.visible = visp + row0 + t0;
              ba.blocks = blocks;
              ba.cblk = cblk + cblk_off + static_cast<int64_t>(t0) * blocks;
              ba.ncblk = ncblk + row0 + t0;
              if (step_graph_submit_) {  // c785: fixed cblk stride, dynamic width read on the device
                ba.width = static_cast<int>(graph_bucket_rows_);
                ba.blocks = c.candidate_blocks;
                ba.dyn_width = true;
              }
              if (fast) kd::attn_idx_block_select_fast(q_, ba, ifbm, ifbk, nullptr);
              else kd::attn_idx_block_select(q_, ba);
            };
            ops.score_cand = [&](int blocks) {
              A::IdxScoreArgs ca = sa;
              ca.width = blocks * cand::kBlockRows;
              ca.cblk = cblk + cblk_off + static_cast<int64_t>(t0) * blocks;
              ca.cblk_w = blocks;
              ca.ncblk = ncblk + row0 + t0;
              if (step_graph_submit_) {  // c785: fixed cblk stride and grid bucket; ncblk on the device bounds the scored rows
                ca.width = static_cast<int>(graph_bucket_rows_);
                ca.grid_rows = static_cast<int>(graph_bucket_rows_);
                ca.cblk_w = c.candidate_blocks;
                ca.dyn_width = true;
              }
              if (fast) kd::attn_idx_score_fast(q_, ca, nullptr, nullptr, nullptr);
              else kd::attn_idx_score(q_, ca);
            };
            ops.select_full = [&] {
              if (fast) kd::attn_idx_select_fast(q_, se, iftm, nullptr);
              else kd::attn_idx_select(q_, se);
            };
            ops.select_cand = [&](int blocks) {
              A::SelectArgs cs = se;
              cs.width = blocks * cand::kBlockRows;
              cs.cblk = cblk + cblk_off + static_cast<int64_t>(t0) * blocks;
              cs.cblk_w = blocks;
              cs.ncblk = ncblk + row0 + t0;
              if (step_graph_submit_) {  // c785
                cs.width = static_cast<int>(graph_bucket_rows_);
                cs.cblk_w = c.candidate_blocks;
                cs.dyn_width = true;
              }
              kd::attn_idx_select(q_, cs);
            };
            cand::indexer_step(imode, wseg, c.candidate_blocks, carry_u, ops);
          }
          }  // tiles
          if (tt > 0) tree_run_stream(tree_stream(L, tt, 3));
          }  // c774 tree tiles
          }  // c764: users
          if (tree_tiles) {  // c774: the tree rows' selected ids of stash groups -> the stash rows (in place: the list order, so the core's order, is unchanged)
            const uint32_t *tb2 = tree_dev_ + 2 * TreeLayout::kMaxRows + (role.ratio == 2 ? kTreeRemap : 0);
            const int topk = c.index_topk, np = kTreeRemapPairs, mr = TreeLayout::kMaxRows;
            int32_t *idp = ids;
            const int32_t *nv = nvalid;
            q_.parallel_for<C774RemapK>(sycl::range<2>(static_cast<size_t>(R), static_cast<size_t>(topk)), [=](sycl::id<2> id) {
              const int t = static_cast<int>(id[0]), cc = static_cast<int>(id[1]);
              const int cnt = static_cast<int>(tb2[t]);
              if (cnt == 0 || cc >= nv[t]) return;
              int32_t *v = idp + static_cast<int64_t>(t) * topk + cc;
              for (int k = 0; k < cnt; ++k)
                if (static_cast<int32_t>(tb2[mr + (t * np + k) * 2]) == *v) {
                  *v = static_cast<int32_t>(tb2[mr + (t * np + k) * 2 + 1]);
                  break;
                }
            });
          }
        }
        if (shard) {  // c793: each card broadcasts the rows it selected (in place: src == dst, as the rank-0 broadcast below)
          for (int o = 0; o < ranks; ++o) {
            const int64_t a0 = static_cast<int64_t>(R) * o / ranks, a1 = static_cast<int64_t>(R) * (o + 1) / ranks;
            int32_t *idp = ids + a0 * c.index_topk, *nvp = nvalid + a0;
            const size_t ib = static_cast<size_t>(a1 - a0) * static_cast<size_t>(c.index_topk) * 4, nb = static_cast<size_t>(a1 - a0) * 4;
            if (q_bcast) ex.broadcast2(rank, o, {idp, idp, ib}, {nvp, nvp, nb});
            else {
              ex.broadcast(rank, o, idp, idp, ib);
              ex.broadcast(rank, o, nvp, nvp, nb);
            }
          }
        } else if (q_bcast) {  // c726: ids + nvalid in one collective
          ex.broadcast2(rank, 0, {ids, ids, static_cast<size_t>(R) * static_cast<size_t>(c.index_topk) * 4}, {nvalid, nvalid, static_cast<size_t>(R) * 4});
        } else {
          ex.broadcast(rank, 0, ids, ids, static_cast<size_t>(R) * static_cast<size_t>(c.index_topk) * 4);
          ex.broadcast(rank, 0, nvalid, nvalid, static_cast<size_t>(R) * 4);
        }
      } else {
        q_.memset(nvalid, 0, static_cast<size_t>(R) * 4);
        q_.memset(ids, 0xff, static_cast<size_t>(R) * c.index_topk * 4);
      }
      pmark(PhaseProfile::kIndexer);
    }
  }

  // ---- core attention + output projection -----------------------------------------------------------------------------------------------
  uint16_t *ao = s_.as<uint16_t>("attn_o");
  {
    const int64_t hg = c.heads / A::kHG / ranks;  // 1 group of 16 heads per card
    float *pm = s_.as<float>("core_part_ml");
    const int64_t per = static_cast<int64_t>(R) * hg * o_.core_split * A::kHG;
    A::CoreArgs ca;
    ca.tokens = R;
    ca.hgroups = static_cast<int>(hg);
    ca.nsplit = o_.core_split;
    ca.q = qb;
    ca.pos = pos;
    ca.win_ring = !prefill || verify;
    ca.win = verify ? s_.as<uint16_t>("ring_rows") : (prefill ? kv_lin : st.ring(L));
    ca.win_tok_stride = verify ? static_cast<int64_t>(A::kWindow) * A::kD : 0;  // c742: row t reads its own window copy
    ca.lin0 = lin0;
    ca.pool_host = st.host();  // c840: a host-tier compressed pool (XEN_DS41_KV_HOST) keeps the scalar core (XMX reads host rows too slowly)
    if (role.ratio) {
      ca.pool = st.pool(role.kv_from);
      if (st.fp4()) ca.poolq = st.pool_q(role.kv_from), ca.pools = st.pool_s(role.kv_from);
      ca.pool_tok_stride = 0;
      ca.cid = ids;
      ca.cid_w = c.index_topk;
      ca.ncid = nvalid;
    }
    ca.sink = a.attn_sink;
    ca.inv = inv;
    ca.scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    ca.round_p = true;
    ca.inv_rope = true;
    ca.fq_o = fq;
    ca.out = ao;
    ca.part_o = s_.as<float>("core_part_o");
    ca.part_m = pm;
    ca.part_l = pm + per;
    if (mu) {  // c764: user u's row against user u's window ring, pool and selected ids: the 1-row decode launch of a single-user step
      const int64_t per1 = hg * o_.core_split * A::kHG;
      const int64_t qrow = g.q_dim_slice();  // q and attention-out row of this card's heads
      for (int u = 0; u < R; ++u) {
        A::CoreArgs cu = ca;
        cu.tokens = 1;
        cu.q = qb + static_cast<int64_t>(u) * qrow;
        cu.pos = pos + u;
        cu.win = seq_of(u).ring(L);
        cu.win_tok_stride = 0;
        cu.lin0 = pos_of(u);
        cu.pool_host = seq_of(u).host();  // c840: per-user host-tier pool -> scalar core (see ca.pool_host)
        if (role.ratio) {
          cu.pool = seq_of(u).pool(role.kv_from);
          if (seq_of(u).fp4()) cu.poolq = seq_of(u).pool_q(role.kv_from), cu.pools = seq_of(u).pool_s(role.kv_from);
          cu.cid = ids + static_cast<int64_t>(u) * c.index_topk;
          cu.ncid = nvalid + u;
        }
        cu.out = ao + static_cast<int64_t>(u) * qrow;
        cu.part_l = pm + per1;
        if (ext_attn_ && kd::attn_mla_supported(ext_args(cu, 1, hg))) kd::attn_core_mla(q_, ext_args(cu, 1, hg));  // c754 (c798: multi-user 1-row launches)
        else if (attn_dec_ && cu.round_p) kd::attn_core_dec(q_, cu);
        else if (core_fast_) kd::attn_core_fast(q_, cu);
        else kd::attn_core(q_, cu);
      }
    } else if (ext_attn_ && ((!prefill && R == 1) || verify) && kd::attn_mla_supported(ext_args(ca, R, hg))) kd::attn_core_mla(q_, ext_args(ca, R, hg));  // c754: decode / verify rows
    else if (attn_dec_ && !prefill && R <= 4 && ca.round_p) kd::attn_core_dec(q_, ca);  // c733, same bits as attn_core_fast
    else if (core_fast_) kd::attn_core_fast(q_, ca);
    else kd::attn_core(q_, ca);
  }
  pmark(PhaseProfile::kCore);
  uint16_t *woa = s_.as<uint16_t>("wo_a_out");
  if (const Fp8Mat *fp8_woa = lw.fp8_mat("attn.wo_a")) {
    if (fp8_woa->wo_tiled != (wo_tiled_ == 1)) fail("wo_a weights are " + std::string(fp8_woa->wo_tiled ? "tiled" : "untiled") + " but this Forward runs with XEN_DS41_WO_TILE " + (wo_tiled_ == 1 ? "on" : "off"));
    const int kg = c.q_dim() / c.o_groups;
    if (pft && fp8_woa->block == 32 && txl::grouped_shape_ok(R, g.o_group_slice(), kg, c.o_lora) && (wo_tiled_ != 1 || kg % 512 == 0)) {  // c763
      if (wo_tiled_ == 1) kd::fp8_gemm_grouped_xmx_tiled(q_, ao, fp8_woa->w, fp8_woa->s, R, g.o_group_slice(), kg, c.o_lora, woa);
      else kd::fp8_gemm_grouped_xmx(q_, ao, fp8_woa->w, fp8_woa->s, R, g.o_group_slice(), kg, c.o_lora, woa);
    } else if (wo_tiled_ == 1) {  // c731 tile layout: kWoTileMaxRows (16) rows per launch
      for (int r0 = 0; r0 < R; r0 += xenithium::ds41::wo_tile::max_rows()) {  // c757: up to 16 rows per launch (the 9th row no longer costs a second pass over the weights)
        const int rr = std::min(xenithium::ds41::wo_tile::max_rows(), R - r0);
        kd::wo_tile_gemv<uint16_t>(q_, ao + static_cast<int64_t>(r0) * g.o_group_slice() * (c.q_dim() / c.o_groups), fp8_woa->w, fp8_woa->s, rr, g.o_group_slice(),
                                   c.q_dim() / c.o_groups, c.o_lora, woa + static_cast<int64_t>(r0) * g.o_group_slice() * c.o_lora, false, 2);
      }
    } else
      ops::gemm_fp8_grouped(q_, ao, fp8_woa->w, fp8_woa->s, R, g.o_group_slice(), c.q_dim() / c.o_groups, c.o_lora, woa);
  } else
    ops::gemm_bf16_grouped(q_, ao, a.wo_a, R, g.o_group_slice(), c.q_dim() / c.o_groups, c.o_lora, woa);
  const Fp8Mat *fp8_wob = lw.fp8_mat("attn.wo_b");
  if (fp8_wob && fp8_wob->wo_tiled != (wo_tiled_ == 1)) fail("wo_b weights are tiled / untiled against this Forward's XEN_DS41_WO_TILE state");
  const bool wire = pf_wire_ && tp4_down16_ && R >= pf_wire_min_ && !o_.fine_taps && !tap_;  // c763 (also used by the MoE gathers below)
  if (q_wob) {
    // c726/c777 row-parallel wo_b: this card's wo_a groups (K = wo_a_slice columns of wo_b) -> a fp32 partial of ALL D outputs; ONE all-reduce
    // (p0 + p1) + (p2 + p3), then the bf16 round the one-card path applies to y. (the 32-wide fp8 round trip is per block, so it is the same on the slice)
    // NOT bit identical to the one-card sum order: judged by the cookbook-16 full-model gate.
    ops::fq_fp8_rows_bf16(q_, woa, R, g.wo_a_slice());
    float *part = s_.as<float>("moe_y");  // [R][D] fp32, free until the MoE
    const int64_t Ks = g.wo_a_slice();
    if (wo_tiled_ == 1 && fp8_wob) {
      for (int r0 = 0; r0 < R; r0 += xenithium::ds41::wo_tile::max_rows()) {  // c757: up to 16 rows per launch (the 9th row no longer costs a second pass over the weights)
        const int rr = std::min(xenithium::ds41::wo_tile::max_rows(), R - r0);
        kd::wo_tile_gemv<float>(q_, woa + static_cast<int64_t>(r0) * Ks, fp8_wob->w, fp8_wob->s, rr, 1, static_cast<int>(Ks), D, part + static_cast<int64_t>(r0) * D, false, 1);
      }
    } else if (!(fp8_wob && fp8_wob->block == 32 && kd::dpas_wob_enabled() && kd::dpas_gemv(q_, woa, fp8_wob->w, fp8_wob->s, R, D, Ks, nullptr, part, false)))
      ops::trunk_gemm<uint16_t, float>(q_, woa, a.wo_b, fp8_wob ? fp8_wob->w : nullptr, fp8_wob ? fp8_wob->s : nullptr, R, D, Ks, part, false);
    reduce_rows(ex, rank, part, y, R, D);
    ops::round_bf16_f32(q_, y, static_cast<int64_t>(R) * D);
  } else {
    ex.gather_rows(rank, woa, woa, R, g.wo_a_slice(), c.o_groups * c.o_lora, 2, 0xffffffffu, false, ex.xchg_all() >= 1);
    if (fine) tap(pre + ".attn/einsum_wo_a", woa, "bf16", R, c.o_groups * c.o_lora);
    ops::fq_fp8_rows_bf16(q_, woa, R, c.o_groups * c.o_lora);
  const int kob = c.o_groups * c.o_lora;
  if (pft && fp8_wob && fp8_wob->block == 32 && txl::plain_shape_ok(R, g.wo_b_slice(), kob) && (wo_tiled_ != 1 || kob % 512 == 0)) {  // c763: round_out as the GEMV path
    if (wo_tiled_ == 1) kd::fp8_gemm_xmx_f32_tiled(q_, woa, fp8_wob->w, fp8_wob->s, R, g.wo_b_slice(), kob, y, true);
    else kd::fp8_gemm_xmx_f32(q_, woa, fp8_wob->w, fp8_wob->s, R, g.wo_b_slice(), kob, y, true);
  } else if (wo_tiled_ == 1 && fp8_wob) {
    for (int r0 = 0; r0 < R; r0 += xenithium::ds41::wo_tile::max_rows()) {  // c757
      const int rr = std::min(xenithium::ds41::wo_tile::max_rows(), R - r0);
      kd::wo_tile_gemv<float>(q_, woa + static_cast<int64_t>(r0) * c.o_groups * c.o_lora, fp8_wob->w, fp8_wob->s, rr, 1, c.o_groups * c.o_lora, g.wo_b_slice(),
                              y + static_cast<int64_t>(r0) * g.wo_b_slice(), true, 1);
    }
  } else if (!(fp8_wob && fp8_wob->block == 32 && kd::dpas_wob_enabled() && kd::dpas_gemv(q_, woa, fp8_wob->w, fp8_wob->s, R, g.wo_b_slice(), kob, nullptr, y, true)))  // c747 (XEN_DS41_DPAS_WOB, default off; never on WO_TILE-tiled weights: that branch is above)
    ops::trunk_gemm<uint16_t, float>(q_, woa, a.wo_b, fp8_wob ? fp8_wob->w : nullptr, fp8_wob ? fp8_wob->s : nullptr, R, g.wo_b_slice(), c.o_groups * c.o_lora, y, true);
  // c763 bf16 wire (XEN_DS41_PF_XCHG=1, prompt chunks): wo_b's output is rounded to bf16 values on the card (round_out), so it travels as bf16 (moe_y is free scratch here)
  if (wire) {
    uint16_t *ys = s_.as<uint16_t>("moe_y"), *yf = ys + static_cast<int64_t>(R) * g.wo_b_slice();
    wire_to_bf16(q_, y, ys, static_cast<int64_t>(R) * g.wo_b_slice());
    ex.gather_rows(rank, ys, yf, R, g.wo_b_slice(), D, 2);
    wire_from_bf16(q_, yf, y, static_cast<int64_t>(R) * D);
  } else  // c814: y is rounded to bf16 on the card (round_out in every branch above): exact on the bf16 wire (XEN_DS41_XCHG_ALL=2)
    ex.gather_rows(rank, y, y, R, g.wo_b_slice(), D, 4, 0xffffffffu, false, ex.xchg_all() >= 1, true);
  }
  tap(pre + ".attn/out", y, "f32", R, D);
  pmark(PhaseProfile::kWo);

  // ---- FFN sublayer ----------------------------------------------------------------------------------------------------------------------
  if (hcn) {  // post (out of place into stream2) + the FFN mix partial / finish + pre-mix + norm + quant: one launch; the stream now lives in stream2 until the end of the layer
    kd::hc_norm_fused<true, false>(q_, hs, R, nullptr, y, bf(stream), coef_attn_, bf(stream2), lw.hc_ffn_fn_full, lw.hc_ffn_base, hc_params(lw.hc_ffn_scale), partial, hc_cnt_,
                                   coef_ffn_, lw.ffn_norm, eps, xn, xn_q);
  } else {
    kd::hc_post<Bf>(q_, hs, R, y, bf(stream), coef_attn_, bf(stream));
    hc_mix_slice(lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale, coef_ffn_);
    kd::hc_pre<Bf>(q_, hs, R, bf(stream), coef_attn_, y);
    ops::rmsnorm<float>(q_, y, lw.ffn_norm, R, D, eps, true, xn);
    tap(pre + ".ffn_norm", xn, "bf16", R, D);
    ops::fq_fp8_rows_bf16_to(q_, xn, xn_q, R, D);
  }
  pmark(PhaseProfile::kHcFfn);

  // router: local 96 scores -> gathered full 384 -> full select with the full bias on every card (identical picks and weights)
  int *ridx = s_.as<int>("router_idx");
  float *rw = s_.as<float>("router_w");
  kd::RouterParams rp_local;
  rp_local.n_experts = g.router_slice();
  rp_local.topk = c.topk;
  rp_local.route_scale = static_cast<float>(c.route_scale);
  rp_local.gate_temp = static_cast<float>(c.gate_temp);
  rp_local.norm_topk = c.norm_topk;
  kd::RouterParams rp_full = rp_local;
  rp_full.n_experts = c.n_routed;
  // c734/c738 XEN_DS41_ROUTER_FAST (default off): scores with 8 loads in flight and the top-6 as parallel arg-max rounds (bit identical), decode rows only (R <= 8)
  const bool rfast = router_fast_env() && R <= 8;
  {
    // c726: with the full router matrix on every card (q_router) all 384 scores are computed locally (the same dot products), no gather
    const kd::RouterParams &rps = q_router ? rp_full : rp_local;
    if (rfast) kd::router_scores_fast<Bf, Bf>(q_, rps, D, R, bf(lw.gate_w), bf(xn), rscore);
    else kd::router_scores<Bf, Bf>(q_, rps, D, R, bf(lw.gate_w), bf(xn), rscore);
    if (!q_router) ex.gather_rows(rank, rscore, rscore, R, g.router_slice(), c.n_routed, 4, 0xffffffffu, false, ex.xchg_all() >= 1);
  }
  if (rfast) kd::router_select_par(q_, rp_full, R, rscore, lw.gate_bias, ridx, rw);
  else kd::router_select(q_, rp_full, R, rscore, lw.gate_bias, ridx, rw);
  tap(pre + ".ffn.gate/score", rscore, "f32", R, c.n_routed);
  if (fine) {
    tap(pre + ".ffn.gate/out.1", ridx, "i32", R, c.topk);
    tap(pre + ".ffn.gate/out.0", rw, "f32", R, c.topk);
  }
  pmark(PhaseProfile::kRouter);

  // experts + shared expert: local routed gate/up slice, local shared gate/up slice, gather both activations, fp8 round trip
  // on every card, local routed down slice + local shared down slice added into the same local output slice, gather y.
  if (!tp4_plan_ || !tp4_down_) fail("layer " + std::to_string(L) + ": TP4 needs set_tp4_moe (routed expert slices)");
  const int np = R * c.topk;
  kd::MoeShape ms_up;
  ms_up.hidden = D;
  ms_up.inter = c.moe_inter;
  ms_up.topk = c.topk;
  ms_up.limit = static_cast<float>(c.swiglu_limit);
  ms_up.c0 = 0;
  ms_up.nc = g.sh_inter_slice();
  float *sact = s_.as<float>("moe_sact"), *my = s_.as<float>("moe_y");
  sycl::event side_done;
  if (side_q_on_) {  // c721: fork: the shared gate/up runs on the side queue (after everything queued so far), concurrently with the routed gate/up
    sycl::event fork = q_.ext_oneapi_submit_barrier();
    side_q_->ext_oneapi_submit_barrier({fork});
    shared_gate_up(*side_q_, ms_up, R, xn_q, lw, sact);
    side_done = side_q_->ext_oneapi_submit_barrier();
  }
  float *act_dev = tp4_plan_(L, R, xn_q, ridx, rw);
  pmark(PhaseProfile::kProvider);
  if (side_q_on_) q_.ext_oneapi_submit_barrier({side_done});  // join: sact is complete before anything on q_ reads it
  else shared_gate_up(q_, ms_up, R, xn_q, lw, sact);
  pmark(PhaseProfile::kSubSharedGu);
  if (wire) {  // c763: fp8 round trip on the card's own slices (nc % 32 == 0: no block straddles a slice, same values), then the bf16 wire; the down reads bf16
    const int64_t nc = g.sh_inter_slice();
    if (nc % 32) fail("c763 bf16 wire: the inter slice is not a multiple of 32");
    ops::fq_fp8_rows_f32_2(q_, act_dev, static_cast<int64_t>(np), sact, R, static_cast<int>(nc));
    // byte layout inside the act buffer (it holds np x inter floats = 16 np nc bytes): full bf16 act [0, 8 np nc), its slice [8, 10) np nc, sact slice [10, 12) np nc, sact full from 12 np nc
    uint8_t *ab = reinterpret_cast<uint8_t *>(act_dev);
    const int64_t u = static_cast<int64_t>(np) * nc;
    if (c.moe_inter != 4 * nc || 12 * u + 2 * static_cast<int64_t>(R) * c.moe_inter > 4 * static_cast<int64_t>(np) * c.moe_inter)  // c786: the offsets below must fit the np x inter floats of the act buffer (4 ranks, np >= 2 R)
      fail("c763 bf16 wire: the byte layout does not fit the act buffer (ranks / topk / rows)");
    uint16_t *a16f = reinterpret_cast<uint16_t *>(ab), *a16s = reinterpret_cast<uint16_t *>(ab + 8 * u), *s16s = reinterpret_cast<uint16_t *>(ab + 10 * u),
             *s16f = reinterpret_cast<uint16_t *>(ab + 12 * u);
    wire_to_bf16(q_, act_dev, a16s, u);
    wire_to_bf16(q_, sact, s16s, static_cast<int64_t>(R) * nc);
    ex.gather_rows(rank, a16s, a16f, np, nc, c.moe_inter, 2);
    ex.gather_rows(rank, s16s, s16f, R, nc, c.moe_inter, 2);
    wire_from_bf16(q_, s16f, sact, static_cast<int64_t>(R) * c.moe_inter);
    pmark(PhaseProfile::kSubFq);
    tp4_down16_(R, a16f, my);
  } else {
    const bool w16 = ex.moe_wire16();
    if (w16 && (g.sh_inter_slice() % 32 || g.sh_hidden_slice() % 2)) fail("XEN_DS41_MOE_XCHG=2: the MoE slices must be multiples of 32 (act) and even (combine)");  // c787b: fp8 round trip on the slices BEFORE the gather (same values: blocks of 32 never straddle a slice), the rows travel as bf16 pairs
    if (w16) ops::fq_fp8_rows_f32_2(q_, act_dev, static_cast<int64_t>(np), sact, R, static_cast<int>(g.sh_inter_slice()));
    if (q_act) {  // c726: both activation slices in ONE collective
      tp4::Exchange::GatherSeg segs[2] = {{act_dev, act_dev, g.sh_inter_slice(), 4, np}, {sact, sact, g.sh_inter_slice(), 4, R}};
      ex.gather_multi(rank, segs, 2, true);
    } else {
      ex.gather_rows(rank, act_dev, act_dev, np, g.sh_inter_slice(), c.moe_inter, 4, 0xffffffffu, true);
      ex.gather_rows(rank, sact, sact, R, g.sh_inter_slice(), c.moe_inter, 4, 0xffffffffu, true);
    }
  if (!w16) ops::fq_fp8_rows_f32_2(q_, act_dev, static_cast<int64_t>(np), sact, R, c.moe_inter);  // c721: both activations in ONE launch (the same per-block arithmetic, c542); c787b: already done on the slices when w16
  pmark(PhaseProfile::kSubFq);
  tp4_down_(R, my);
  }
  pmark(PhaseProfile::kSubDown);
  if (o_.fine_taps) {  // c721: the collective runs on EVERY rank (the option is the same on all stages); only the tap itself needs tap_
    ex.gather_rows(rank, my, y, R, g.sh_hidden_slice(), D, 4);
    if (tap_) tap(pre + ".ffn/routed_sum", y, "f32", R, D);
  }
  kd::MoeShape ms_dn = ms_up;
  ms_dn.hidden = g.sh_hidden_slice();
  ms_dn.inter = c.moe_inter;
  ms_dn.c0 = 0;
  ms_dn.nc = c.moe_inter;
  shared_down(q_, ms_dn, R, sact, lw, my);
  pmark(PhaseProfile::kMoe);
  if (wire) {  // c763: the bf16 round the one-card path applies after the gather (element-wise) runs on the slice first; then the bf16 wire (y is free scratch here)
    ops::round_bf16_f32(q_, my, static_cast<int64_t>(R) * g.sh_hidden_slice());
    uint16_t *ms16 = s_.as<uint16_t>("y"), *mf16 = ms16 + static_cast<int64_t>(R) * g.sh_hidden_slice();
    wire_to_bf16(q_, my, ms16, static_cast<int64_t>(R) * g.sh_hidden_slice());
    ex.gather_rows(rank, ms16, mf16, R, g.sh_hidden_slice(), D, 2);
    wire_from_bf16(q_, mf16, my, static_cast<int64_t>(R) * D);
  } else
    ex.gather_rows(rank, my, my, R, g.sh_hidden_slice(), D, 4, 0xffffffffu, true);
  pmark(PhaseProfile::kShared);

  if (hcn) {  // out of place from stream2 (written by the fused mid launch) into stream, the bf16 round folded in (c542 hc_post_round_y)
    kd::hc_post_round_y(q_, hs, R, my, bf(stream2), coef_ffn_, bf(stream));
  } else {
    ops::round_bf16_f32(q_, my, static_cast<int64_t>(R) * D);
    tap(pre + ".ffn/out", my, "f32", R, D);  // after the round, as in the one-card path
    kd::hc_post<Bf>(q_, hs, R, my, bf(stream), coef_ffn_, bf(stream));
  }
  tap(pre + "/out_h", stream, "bf16", R, 4 * D);
  pmark(PhaseProfile::kHcPost);
  std::swap(coef_carry_, coef_ffn_);
}

// ---- c721 device-clock stamps (XEN_DS41_TP4_STAMP=1) -------------------------------------------------------------------------------------------
namespace {
class C721StampK;
}
void Forward::stamp_mark(int phase) {
  if (stamp_n_ >= kStampMax) return;
  uint64_t *at = stamp_dev_ + stamp_n_;
  q_.parallel_for<C721StampK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    sycl::ext::intel::esimd::simd<uint64_t, 1> v(sycl::ext::intel::esimd::rdtsc());
    v.copy_to(at);
  });
  stamp_phase_[static_cast<size_t>(stamp_n_)] = phase;
  stamp_launch_[static_cast<size_t>(stamp_n_)] = ::xenithium::arch::ds41::launch_count_thread();
  ++stamp_n_;
}
void Forward::hostprof_report(int stage) {  // c757
  if (!hp_on_) return;
  for (auto &kv : hp_) {
    const HostProf &h = kv.second;
    if (h.calls == 0) continue;
    const double k = 1e3 / static_cast<double>(h.calls);
    if (h.graph_calls > 0) std::fprintf(stderr, "hostprof stage %d rows %2d: %5ld graph calls (of %ld) | per call ms: host inputs %.2f graph submit %.2f read-back + card wait %.2f | total %.2f\n", stage, kv.first, h.graph_calls, h.calls, h.pre * k, h.layers * k, h.wait * k, h.total * k);
    else
    std::fprintf(stderr, "hostprof stage %d rows %2d: %5ld calls | per call ms: pre %.2f embed %.2f layers(host launch, no engram) %.2f engram(host, no join) %.2f engram prefetch join %.2f head %.2f final wait(card) %.2f | total %.2f\n", stage, kv.first, h.calls,
                 h.pre * k, h.embed * k, h.layers * k, h.engram * k, h.eg_join * k, h.head * k, h.wait * k, h.total * k);
  }
  std::fflush(stderr);
  hp_.clear();
}

void Forward::stamp_begin() {
  if (!stamp_on_) return;
  q_.wait();
  stamp_n_ = 0;
  stamp_t0_ = std::chrono::steady_clock::now();
  stamp_mark(PhaseProfile::kCount);  // the start
}
void Forward::stamp_end() {
  if (!stamp_on_ || stamp_n_ < 2) return;
  q_.wait();
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - stamp_t0_).count();
  stamp_ticks_.assign(static_cast<size_t>(stamp_n_), 0);
  q_.memcpy(stamp_ticks_.data(), stamp_dev_, static_cast<size_t>(stamp_n_) * 8).wait();
  for (int i = 1; i < stamp_n_; ++i) {
    const int ph = stamp_phase_[static_cast<size_t>(i)];
    stamp_acc_ticks_[ph] += static_cast<double>(stamp_ticks_[static_cast<size_t>(i)] - stamp_ticks_[static_cast<size_t>(i - 1)]);
    stamp_acc_launch_[ph] += static_cast<double>(stamp_launch_[static_cast<size_t>(i)] - stamp_launch_[static_cast<size_t>(i - 1)]);
    ++stamp_acc_calls_[ph];
  }
  stamp_span_ticks_ += static_cast<double>(stamp_ticks_[static_cast<size_t>(stamp_n_ - 1)] - stamp_ticks_[0]);
  stamp_wall_s_ += wall;
  ++stamp_tokens_;
}
void Forward::stamp_report(int stage) {
  if (!stamp_on_ || stamp_tokens_ == 0) return;
  // ticks -> time: the GPU is busy across the span (compute-only probe), so the wall time of the stamped region scales the ticks
  double ns_per_tick = stamp_wall_s_ * 1e9 / std::max(1.0, stamp_span_ticks_);
  if (const char *e = std::getenv("XEN_DS41_TP4_STAMP_MHZ"); e && std::atof(e) > 100.0) ns_per_tick = 1e3 / std::atof(e);  // c757: the device clock rate (the exchange logs it, ~2797 MHz here): real device ms even when the host, not the card, is the limit
  const double tok = static_cast<double>(stamp_tokens_);
  std::fprintf(stderr, "c721 stamps stage %d (rows %d): %lld steps, mean span %.2f ms (device ticks scaled by wall; 1 tick = %.3f ns)\n", stage, stamp_rows_, static_cast<long long>(stamp_tokens_),
               stamp_span_ticks_ * ns_per_tick / tok / 1e6, ns_per_tick);
  for (int p = 0; p < PhaseProfile::kCount; ++p) {
    if (stamp_acc_calls_[p] == 0) continue;
    const double ms = stamp_acc_ticks_[p] * ns_per_tick / tok / 1e6, lau = stamp_acc_launch_[p] / tok, calls = static_cast<double>(stamp_acc_calls_[p]) / tok;
    std::fprintf(stderr, "c721 stamps stage %d: %-26s %7.3f ms/step  %6.1f marks/step %7.1f launches/step  %7.2f us/mark %7.2f us/launch\n", stage, PhaseProfile::name(p), ms, calls, lau,
                 ms * 1e3 / std::max(calls, 1e-9), lau > 0 ? ms * 1e3 / lau : 0.0);
  }
  std::fflush(stderr);
  for (int p = 0; p <= PhaseProfile::kCount; ++p) stamp_acc_ticks_[p] = 0, stamp_acc_launch_[p] = 0, stamp_acc_calls_[p] = 0;
  stamp_span_ticks_ = stamp_wall_s_ = 0;
  stamp_tokens_ = 0;
}

void Forward::embed_rows_tp4(const int32_t *ids_host, int n, const uint16_t *embed_dev, uint16_t *dst_dev) {
  const int D = c_.hidden;
  if (!embed_host_) {
    tp4_->gather_embed_rows(tp4_rank_, ids_host, n, D, static_cast<int>(c_.vocab), embed_dev, dst_dev);
    return;
  }
  const size_t need = static_cast<size_t>(n) * static_cast<size_t>(D);
  if (need > embed_pin_cap_) {  // c750: pinned host memory (pageable copies are a known driver hazard on these cards); the old block is freed after the queue drained (every call waits)
    q_.wait();  // an earlier async memcpy from the old block must be done before it is freed
    if (embed_pin_) sycl::free(embed_pin_, q_);
    embed_pin_ = nullptr, embed_pin_cap_ = 0;
    uint16_t *p = sycl::malloc_host<uint16_t>(need, q_);
    if (!p) fail("embed_rows_tp4: pinned staging allocation failed");
    embed_pin_ = p;
    embed_pin_cap_ = need;
  }
  for (int t = 0; t < n; ++t) {
    const int id = ids_host[t];
    if (id < 0 || id >= c_.vocab) throw std::out_of_range("embed_rows_tp4: token id outside vocab");
    std::memcpy(embed_pin_ + static_cast<size_t>(t) * D, embed_host_ + static_cast<size_t>(id) * D, static_cast<size_t>(D) * 2);
  }
  q_.memcpy(dst_dev, embed_pin_, need * 2);
  q_.wait();  // the staging vector is reused by the next call
}

// c764: the end of a TP4 call, moved here unchanged from run_stage_tp4: final mix, norm and head of the last hr of the n rows; with the c749 pick 12 bytes a row,
// otherwise the card's vocab slice [hr][vocab / ranks]. Waits for the queue.
std::vector<float> Forward::tp4_head_out(const ModelWeights &w, int n, int hr) {
  const d::Config &c = c_;
  const int D = c.hidden;
  uint16_t *stream = s_.as<uint16_t>("stream");
  const int64_t r0 = n - hr;
  kd::HcShape hs;
  hs.hidden = D;
  float *y = s_.as<float>("y");
  kd::hc_pre<Bf>(q_, hs, hr, bf(stream) + r0 * c.hc_mult * D, coef_carry_ + r0 * kd::kHcCoef, y);
  uint16_t *xn = s_.as<uint16_t>("xn");
  ops::rmsnorm<float>(q_, y, w.top.norm_p, hr, D, static_cast<float>(c.norm_eps), true, xn);
  const int vs = c.vocab / tp4_->ranks();
  float *logits = s_.as<float>("logits");
  if (w.top.head_q8_p) kd::head_q8(q_, xn, w.top.head_q8_p, hr, vs, D, logits);  // c743: Q8_0-resident head slice, bit-identical to the bf16 one (c735)
  else ops::gemm_bf16<uint16_t, float>(q_, xn, w.top.head_p, hr, vs, D, logits);
  pmark(PhaseProfile::kHead);
  const bool pick = (c749_ & kC749Pick) != 0 && hr <= SeqState::kMaxVerify;
  std::vector<float> out(pick ? static_cast<size_t>(hr) * kHeadPickWords : static_cast<size_t>(hr) * static_cast<size_t>(vs));
  if (pick) {  // c749: Qwen's greedy_pick shape: the vocab slice never leaves the card; 12 bytes a row come back (the host takes the largest, lowest rank on a tie)
    if (!c749_pick_dev_) c749_pick_dev_ = sycl::malloc_device<int32_t>(static_cast<size_t>(SeqState::kMaxVerify) * kHeadPickWords, q_);
    if (!c749_pick_dev_) fail("c749: head pick buffer allocation failed");
    if (pick_noise_.inv_t > 0.0f) run_head_pick_gumbel(q_, logits, hr, vs, tp4_rank_, c749_pick_dev_, pick_noise_);  // c810: window 2 showed this is the TP4 site (the one below is the step-graph recorder)
    else run_head_pick(q_, logits, hr, vs, tp4_rank_, c749_pick_dev_);
  }
  const auto tb = std::chrono::steady_clock::now();
  if (pick)
    q_.memcpy(out.data(), c749_pick_dev_, out.size() * 4);
  else
    q_.memcpy(out.data(), logits, out.size() * 4);
  q_.wait();
  t_block_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
  pmark(PhaseProfile::kLogits);
  return out;
}

std::vector<float> Forward::run_stage_tp4(const ModelWeights &w, SeqState &st, const int32_t *ids_host, int n, bool last) {
  if (!tp4_) fail("run_stage_tp4 without TP4 exchange");
  const d::Config &c = c_;
  if (n < 1 || n > o_.max_rows) fail("n outside 1 .. max_rows");
  if (st.pos + n > o_.max_ctx) fail("position beyond max_ctx");
  if ((!w.top.embed_p && !embed_host_) || (!w.top.head_p && !w.top.head_q8_p)) fail("embed / head not uploaded");
  if (!ids_host) fail("no token ids");
  st.last_pos0 = undo_record_pos0(o_.mtp, n, st.pos, SeqState::kMaxVerify);  // c742 (c555) / c757: the undo record exists only when the call takes the verify-window path (o_.mtp && cont && n <= kMaxVerify, layer_tp4); otherwise there is nothing to rewind to
  st.last_n = n;
  if (static_cast<int>(w.layers.size()) != c.layers) fail("TP4 needs all layers on every card");
  if (static_cast<int>(layers_.size()) != c.layers) fail("TP4 Forward needs all layers");
  if (!last) fail("TP4 run_stage always returns the head slice (last must be true)");
  const int D = c.hidden;
  const int64_t pos0 = st.pos;
  using HpClock = std::chrono::steady_clock;
  const auto hp0 = HpClock::now();
  if (tp4_graph_ && !tree_next_ && tp4_graph_eligible(w, st, n, last)) {  // c774: a draft-tree call never takes the step graph  // c785 XEN_DS41_GRAPH=1: record once, replay after
    std::vector<float> gout;
    if (run_stage_tp4_graph(w, st, ids_host, n, last, gout)) return gout;
  }
  hp_eg_ = hp_eg_join_ = 0;
  if (prof_) {
    q_.wait();
    prof_->start();
  }
  stamp_act_ = stamp_on_ && n == stamp_rows_;  // c757
  stamp_begin();
  cand_carry_.clear();
  if (engram_ && eg_ids_) {  // the server pushes the token history once before the parallel TP4 stages (idempotent here)
    if (eg_ids_->size() == pos0)
      fail("TP4 Engram token history was not pushed for this call");
    else if (eg_ids_->size() != pos0 + n)
      fail("Engram token history is at " + std::to_string(eg_ids_->size()) + " but the call starts at " + std::to_string(pos0));
  }
  struct PrefetchGuard {  // c749: the helper thread is joined on EVERY exit of this call (return, fail(), exception)
    Forward *f;
    ~PrefetchGuard() { f->engram_prefetch_join(); }
  } prefetch_guard{this};
  // c841: decode / verify (n <= kMaxVerify) keep the c749 bit; a prompt chunk (n > kMaxVerify, up to max_rows) prefetches by default (XEN_DS41_ENGRAM_CHUNK_PREFETCH=0 = off)
  const bool eg_prefetch = xenithium::ds41::engram::prefetch_for_call(engram_, eg_ids_ != nullptr, eg_rows_ != nullptr, n <= SeqState::kMaxVerify, (c749_ & kC749Prefetch) != 0, eg_chunk_prefetch_);
  if (eg_prefetch) engram_prefetch_start(n, pos0);
  else if (egpre_) egpre_->pos0 = -1;
  const auto hp1 = HpClock::now();  // end of "pre": history checks + prefetch start
  // c774: a draft-tree call (set_tree): row r at position pos0 + depth(r); a chain-shaped tree is a plain call
  tree_on_ = tree_last_ = false;
  if (tree_next_) {
    tree_next_ = false;
    if (n != tree_lay_.n || pos0 < 1 || n > SeqState::kMaxVerify || !o_.mtp) fail("set_tree: the next call must feed the tree's rows as a verify call");
    if (!tree_lay_.chain()) {
      tree_on_ = tree_last_ = true;
      tree_prepare(st, pos0);
    }
  }
  std::vector<int64_t> pv(static_cast<size_t>(n));
  for (int t = 0; t < n; ++t) pv[static_cast<size_t>(t)] = pos0 + (tree_on_ ? tree_lay_.depth[t] : t);
  std::vector<float> ident(static_cast<size_t>(n) * kd::kHcCoef, 0.f);
  for (int t = 0; t < n; ++t) ident[static_cast<size_t>(t) * kd::kHcCoef] = 1.f;
  int32_t *ids = s_.as<int32_t>("ids");
  q_.memcpy(ids, ids_host, static_cast<size_t>(n) * 4);
  q_.memcpy(s_.as<int64_t>("pos"), pv.data(), pv.size() * 8);
  coef_carry_ = s_.as<float>("coef_carry");
  coef_ffn_ = s_.as<float>("coef_ffn");
  uint16_t *stream = s_.as<uint16_t>("stream");
  q_.memcpy(coef_carry_, ident.data(), ident.size() * 4);
  // embed: each card copies the token rows it owns from its vocab slice, the exchange gathers the full rows, then fan out
  uint16_t *embed_rows = s_.as<uint16_t>("q");  // q_dim slice is much larger than hidden
  embed_rows_tp4(ids_host, n, w.top.embed_p, embed_rows);
  ops::embed_expand_rows(q_, embed_rows, n, D, c.hc_mult, stream);
  pmark(PhaseProfile::kEmbed);
  const auto hp2 = HpClock::now();

  wo_tile_prepare(w);
  if (hcn_) need_piece("stream2", static_cast<int64_t>(std::min(n, static_cast<int>(kd::kHcNormMaxRows))) * c.hc_mult * D * 2);
  const auto hp2b = HpClock::now();
  for (const LayerWeights &lw : w.layers) layer_tp4(w, lw, st, n, n > 1, pos0);
  const auto hp3 = HpClock::now();
  const int hr = std::min(head_rows_call_ > 0 ? head_rows_call_ : o_.head_rows, n);
  std::vector<float> out = tp4_head_out(w, n, hr);  // c764: moved into tp4_head_out unchanged (run_multi_tp4 shares it)
  if (hp_on_) {  // c757 (c783: the head launch and the wait for it are one span now, tp4_head_out does both)
    const auto hp5 = HpClock::now();
    auto d = [](HpClock::time_point x, HpClock::time_point y) { return std::chrono::duration<double>(y - x).count(); };
    HostProf &h = hp_[n];
    h.pre += d(hp0, hp1);
    h.embed += d(hp1, hp2);
    h.layers += d(hp2b, hp3) - hp_eg_;
    h.engram += hp_eg_ - hp_eg_join_;
    h.eg_join += hp_eg_join_;
    h.head += d(hp3, hp5);
    h.total += d(hp0, hp5);
    ++h.calls;
  }
  engram_prefetch_join();
  if (stamp_act_) stamp_end();  // c757: the calls with stamp_rows_ rows (default 1: decode steps)
  st.pos += n;
  return out;
}

// c764: one decode step for R users (see forward.hpp). The setup mirrors run_stage_tp4 for an R-row call; only the positions (row u at user u's
// position) and the per-sequence steps inside layer_tp4 (multi_) differ.
std::vector<float> Forward::run_multi_tp4(const ModelWeights &w, const std::vector<SeqState *> &sts, const std::vector<xenithium::ds41::engram::HashState *> &hss,
                                          const int32_t *ids_host, int R) {
  if (!tp4_) fail("run_multi_tp4 without TP4 exchange");
  const d::Config &c = c_;
  if (R < 1 || R > o_.max_rows || R > SeqState::kMaxVerify) fail("run_multi_tp4: R outside 1 .. min(max_rows, " + std::to_string(SeqState::kMaxVerify) + ")");
  if (static_cast<int>(sts.size()) != R) fail("run_multi_tp4: one SeqState per row");
  if (engram_ && static_cast<int>(hss.size()) != R) fail("run_multi_tp4: one Engram history per row");
  if ((!w.top.embed_p && !embed_host_) || (!w.top.head_p && !w.top.head_q8_p)) fail("embed / head not uploaded");
  if (!ids_host) fail("no token ids");
  if (static_cast<int>(w.layers.size()) != c.layers) fail("TP4 needs all layers on every card");
  if (static_cast<int>(layers_.size()) != c.layers) fail("TP4 Forward needs all layers");
  if (o_.mtp && mtp_tap_on_) fail("run_multi_tp4: the MTP main-hidden taps are per sequence (call mtp_tap(false) first)");
  if (tap_ || o_.fine_taps) fail("run_multi_tp4: taps are per sequence (not in a multi-user step)");
  if (step_graph_submit_) fail("run_multi_tp4: no step graph");
  MultiCall mc;
  mc.st = sts;
  mc.hs = hss;
  mc.pos.resize(static_cast<size_t>(R));
  mc.carry.assign(static_cast<size_t>(R), xenithium::ds41::cand::Carry());
  for (int u = 0; u < R; ++u) {
    SeqState *s = sts[static_cast<size_t>(u)];
    if (!s) fail("run_multi_tp4: null SeqState");
    for (int v = 0; v < u; ++v)
      if (sts[static_cast<size_t>(v)] == s) fail("run_multi_tp4: the same SeqState in two rows");
    if (s->pos < 1) fail("run_multi_tp4: user " + std::to_string(u) + " has no prompt (a multi-user step is a decode step)");
    if (s->pos + 1 > o_.max_ctx) fail("position beyond max_ctx");
    mc.pos[static_cast<size_t>(u)] = s->pos;
    if (engram_) {
      if (!hss[static_cast<size_t>(u)]) fail("run_multi_tp4: user " + std::to_string(u) + " has no Engram history");
      if (hss[static_cast<size_t>(u)]->size() != s->pos + 1)
        fail("run_multi_tp4: user " + std::to_string(u) + " Engram token history is at " + std::to_string(hss[static_cast<size_t>(u)]->size()) + ", the step needs " + std::to_string(s->pos + 1));
    }
  }
  struct MultiGuard {  // multi_ is cleared on every exit (return, fail(), exception)
    Forward *f;
    ~MultiGuard() { f->multi_ = nullptr; }
  } guard{this};
  multi_ = &mc;
  const int D = c.hidden;
  if (prof_) {
    q_.wait();
    prof_->start();
  }
  stamp_begin();  // c764: per-phase device clocks of a multi-user step (XEN_DS41_TP4_STAMP=1; stamp_report prints them per batch)
  cand_carry_.clear();
  if (egpre_) egpre_->pos0 = -1;  // no c749 Engram prefetch here (engram_layer_multi gathers every user's rows)
  std::vector<int64_t> pv(static_cast<size_t>(R));
  for (int u = 0; u < R; ++u) pv[static_cast<size_t>(u)] = mc.pos[static_cast<size_t>(u)];
  std::vector<float> ident(static_cast<size_t>(R) * kd::kHcCoef, 0.f);
  for (int t = 0; t < R; ++t) ident[static_cast<size_t>(t) * kd::kHcCoef] = 1.f;
  int32_t *ids = s_.as<int32_t>("ids");
  q_.memcpy(ids, ids_host, static_cast<size_t>(R) * 4);
  q_.memcpy(s_.as<int64_t>("pos"), pv.data(), pv.size() * 8);
  coef_carry_ = s_.as<float>("coef_carry");
  coef_ffn_ = s_.as<float>("coef_ffn");
  uint16_t *stream = s_.as<uint16_t>("stream");
  q_.memcpy(coef_carry_, ident.data(), ident.size() * 4);
  uint16_t *embed_rows = s_.as<uint16_t>("q");
  embed_rows_tp4(ids_host, R, w.top.embed_p, embed_rows);
  ops::embed_expand_rows(q_, embed_rows, R, D, c.hc_mult, stream);
  pmark(PhaseProfile::kEmbed);
  wo_tile_prepare(w);
  if (hcn_) need_piece("stream2", static_cast<int64_t>(std::min(R, static_cast<int>(kd::kHcNormMaxRows))) * c.hc_mult * D * 2);
  for (const LayerWeights &lw : w.layers) layer_tp4(w, lw, *sts[0], R, false, mc.pos[0]);
  std::vector<float> out = tp4_head_out(w, R, R);  // the q_.wait() inside: the async host sources above (pv, ident) are consumed
  stamp_end();
  for (int u = 0; u < R; ++u) {
    SeqState *s = sts[static_cast<size_t>(u)];
    s->last_pos0 = -1;  // no undo record: a multi-user step is not a verify call
    s->last_n = 1;
    s->pos += 1;
  }
  return out;
}

// ---- c785: the TP4 decode step as a SYCL command graph ---------------------------------------------------------------------------------------
bool Forward::tp4_graph_eligible(const ModelWeights &, SeqState &st, int n, bool last) const {
  auto no = [&](const char *why) {  // c785: window 1 never recorded; say why, once per reason change and rank
    if (tp4g_why_ != why) {
      tp4g_why_ = why;
      std::fprintf(stderr, "tp4 graph: rank %d rows %d not recorded: %s\n", tp4_rank_, n, why);
    }
    return false;
  };
  if (!tp4_graph_ || !tp4_ || !last) return false;
  if (tp4_graph_failed_) return no("graph path disabled after a failure");
  if (n < 1 || n > SeqState::kMaxVerify || tp4g_bad_.bad(n)) return no("window size out of range or marked bad");
  if (n > 1 && !(tp4_graph_mode_ >= 2 && o_.mtp && st.pos > 0)) return no("multi-row call (prefill chunk, or graph mode 1)");  // prefill chunks stay eager; only the verify windows of an MTP server are recorded
  if (prof_ || tap_ || o_.fine_taps || stamp_on_ || side_q_on_ || step_graph_submit_) return no("profile / tap / stamp / side queue is on");  // window 2: the IQ server sets an expert provider (the DSpark drafter slab); layer_tp4 never reads provider_ / cpu_plan_
  if (!embed_host_) return no("no host embedding (XEN_DS41_EMBED_HOST)");
  if (!tp4_plan_ || !tp4_down_) return no("no TP4 expert callbacks");
  if (!tp4_->graph_ok()) return no("exchange is not the plain peer path (probe / sync / trace / kinds / bcast check)");
  if (!tp4_->peer_rows_ok(n)) return no("rows beyond the peer limit");
  const auto roles = d::role_table(c_);
  bool any_engram = false;
  for (int L : layers_) {
    if (L < 0 || static_cast<size_t>(L) >= roles.size()) return no("layer outside the role table");
    const d::LayerRole &r = roles[static_cast<size_t>(L)];
    if (r.engram) any_engram = true;
    if (r.index_source) {
      const int64_t w0 = step_graph::decode_width(st.pos, r.ratio), w1 = (st.pos + n) / r.ratio;
      if (w0 <= 0 || w1 > idx_stride_) return no("index layer has no compressed row yet, or width beyond the work space");  // no compressed row yet for the first row (the first positions), or past the work space: the eager step decides / fails
    }
  }
  if (any_engram && (!engram_ || !eg_ids_ || !eg_rows_)) return no("Engram not wired");
  return true;
}

bool Forward::run_stage_tp4_graph(const ModelWeights &w, SeqState &st, const int32_t *ids_host, int n, bool last, std::vector<float> &out) {
  namespace E = xenithium::ds41::engram;
  using HpClock = std::chrono::steady_clock;
  const auto hp0 = HpClock::now();
  const d::Config &c = c_;
  const int D = c.hidden, rank = tp4_rank_;
  const int64_t pos0 = st.pos;
  const auto roles = d::role_table(c);
  int64_t maxw = 0;
  bool stage_engram = false;
  for (int L : layers_) {
    const d::LayerRole &r = roles[static_cast<size_t>(L)];
    if (r.index_source) maxw = std::max(maxw, (pos0 + n) / r.ratio);  // the widest row of the window
    if (r.engram) stage_engram = true;
  }
  const int64_t grid_rows = std::min(step_graph::bucket_rows(maxw), idx_stride_);
  if (grid_rows < maxw) return false;
  if (engram_ && eg_ids_) {  // the same history check as the eager call (the server pushes the token once before the parallel stages)
    if (eg_ids_->size() == pos0) fail("TP4 Engram token history was not pushed for this call");
    else if (eg_ids_->size() != pos0 + n) fail("Engram token history is at " + std::to_string(eg_ids_->size()) + " but the call starts at " + std::to_string(pos0));
  }
  engram_prefetch_join();  // c785 audit item 2: an in-flight prefetch task must be finished before this call touches any staging rows
  if (egpre_) egpre_->pos0 = -1;
  cand_carry_.clear();
  const int hr = std::min(head_rows_call_ > 0 ? head_rows_call_ : o_.head_rows, n);
  const bool pick = (c749_ & kC749Pick) != 0 && hr <= SeqState::kMaxVerify;
  if (pick && !c749_pick_dev_) {  // allocated here, outside any recording
    c749_pick_dev_ = sycl::malloc_device<int32_t>(static_cast<size_t>(SeqState::kMaxVerify) * kHeadPickWords, q_);
    if (!c749_pick_dev_) fail("c749: head pick buffer allocation failed");
  }
  wo_tile_prepare(w);
  if (hcn_) need_piece("stream2", static_cast<int64_t>(std::min(n, static_cast<int>(kd::kHcNormMaxRows))) * c.hc_mult * D * 2);
  // ---- host inputs -> fixed device slots (async copies from pinned staging; the previous call ended with a queue wait, so the staging is free) ----
  constexpr int kMV = SeqState::kMaxVerify;
  static_assert(SeqState::kMaxVerify * sizeof(int32_t) <= 64, "the p_id slot of the pinned staging is 64 bytes");
  static_assert(SeqState::kMaxVerify * sizeof(int64_t) <= 8 * SeqState::kMaxVerify + 64, "p_pos slot");
  const size_t pin_need = 64 + 8 * static_cast<size_t>(kMV) + 64 + static_cast<size_t>(kMV) * kd::kHcCoef * 4 + static_cast<size_t>(std::max(vis_slots_n_, 1)) * kMV * 4;
  if (tp4g_pin_bytes_ < pin_need) {
    q_.wait();
    if (tp4g_pin_) sycl::free(tp4g_pin_, q_);
    tp4g_pin_ = static_cast<uint16_t *>(sycl::malloc_host(pin_need + 64, q_));
    if (!tp4g_pin_) fail("TP4 step graph: pinned staging allocation failed");
    std::memset(tp4g_pin_, 0, pin_need + 64);  // c785 audit item 1: nothing the graph reads is ever uninitialised
    tp4g_pin_bytes_ = pin_need;
  }
  uint8_t *pin = reinterpret_cast<uint8_t *>(tp4g_pin_);
  int32_t *p_id = reinterpret_cast<int32_t *>(pin);                                       // [kMV]
  int64_t *p_pos = reinterpret_cast<int64_t *>(pin + 64);                                 // [kMV]
  float *p_ident = reinterpret_cast<float *>(pin + 64 + 8 * static_cast<size_t>(kMV) + 64 - 64 % 64);  // [kMV][kHcCoef]
  int32_t *p_vis = reinterpret_cast<int32_t *>(reinterpret_cast<uint8_t *>(p_ident) + static_cast<size_t>(kMV) * kd::kHcCoef * 4);  // [slots][kMV]
  for (int t = 0; t < n; ++t) {
    if (ids_host[t] < 0 || ids_host[t] >= c.vocab) throw std::out_of_range("TP4 step graph: token id outside vocab");
    p_id[t] = ids_host[t];
    p_pos[t] = pos0 + t;
  }
  std::memset(p_vis, 0, static_cast<size_t>(std::max(vis_slots_n_, 1)) * kMV * 4);  // c785 audit item 1: every slot row is written every call (unused rows 0)
  std::fill(p_ident, p_ident + static_cast<size_t>(n) * kd::kHcCoef, 0.f);
  for (int t = 0; t < n; ++t) p_ident[static_cast<size_t>(t) * kd::kHcCoef] = 1.f;
  if (vis_slots_n_ > 0) {
    for (int L : layers_) {
      const d::LayerRole &r = roles[static_cast<size_t>(L)];
      const int slot = vis_slot_of_layer_[static_cast<size_t>(L)];
      if (r.index_source && slot >= 0)
        for (int t = 0; t < n; ++t) p_vis[static_cast<size_t>(slot) * kMV + t] = static_cast<int32_t>((pos0 + t + 1) / r.ratio);
    }
  }
  float *carry0 = s_.as<float>("coef_carry");
  uint16_t *embed_rows = s_.as<uint16_t>("q");  // the same scratch the eager embed uses
  const size_t erows = static_cast<size_t>(n) * D;
  if (embed_pin_cap_ < erows) {
    q_.wait();
    if (embed_pin_) sycl::free(embed_pin_, q_);
    embed_pin_ = nullptr, embed_pin_cap_ = 0;
    uint16_t *pp = sycl::malloc_host<uint16_t>(erows, q_);
    if (!pp) fail("TP4 step graph: pinned embed staging allocation failed");
    embed_pin_ = pp;
    embed_pin_cap_ = erows;
  }
  for (int t = 0; t < n; ++t) std::memcpy(embed_pin_ + static_cast<size_t>(t) * D, embed_host_ + static_cast<size_t>(ids_host[t]) * D, static_cast<size_t>(D) * 2);
  q_.memcpy(s_.as<int32_t>("ids"), p_id, static_cast<size_t>(n) * 4);
  q_.memcpy(s_.as<int64_t>("pos"), p_pos, static_cast<size_t>(n) * 8);
  q_.memcpy(carry0, p_ident, static_cast<size_t>(n) * kd::kHcCoef * 4);
  if (vis_slots_n_ > 0) q_.memcpy(vis_slots_, p_vis, static_cast<size_t>(vis_slots_n_) * kMV * 4);
  q_.memcpy(embed_rows, embed_pin_, erows * 2);
  if (stage_engram) {  // the Engram rows of this window (host gather + dequantise), uploaded to the fixed per-layer slots the graph reads
    const auto &g = eg_ids_->geometry();
    const int64_t slot_cols = static_cast<int64_t>(g.emb()) * kMV;
    if (eng_slots_.empty()) {
      for (int L : layers_) {
        if (!roles[static_cast<size_t>(L)].engram) continue;
        EngramSlot e;
        e.layer = L;
        e.cols = slot_cols;
        e.rows = kMV;
        e.dev = sycl::malloc_device<uint16_t>(static_cast<size_t>(e.cols), q_);
        if (!e.dev) fail("TP4 step graph: Engram slot allocation failed");
        eng_slots_.push_back(std::move(e));
      }
    }
    std::vector<int64_t> hids(static_cast<size_t>(g.cols()) * static_cast<size_t>(n));
    for (EngramSlot &e : eng_slots_) {
      if (e.cols != slot_cols) fail("TP4 step graph: Engram slot shape changed");
      if (!e.pin) {
        e.pin = sycl::malloc_host<uint16_t>(static_cast<size_t>(e.cols), q_);
        if (!e.pin) fail("TP4 step graph: Engram pinned staging allocation failed");
      }
      const size_t used = static_cast<size_t>(n) * g.emb();
      eg_ids_->ids(e.layer, pos0, n, hids.data());
      std::memset(e.pin, 0, used * 2);
      E::gather_emb(g, *eg_rows_, e.layer, hids.data(), n, e.pin);
      q_.memcpy(e.dev, e.pin, used * 2);
    }
  }
  const auto hp1 = HpClock::now();
  // ---- key lookup, record once ----
  Tp4GraphState &S = tp4_graph_states_.get(&st);
  const uint32_t par0 = (tp4_->graph_seq(rank) + 1u) & 1u;  // the first collective of the step uses want = seq + 1
  Tp4GraphState::One *one = nullptr;
  for (auto &o : S.v)
    if (o.par0 == par0 && o.bucket == grid_rows && o.n == n && o.hr == hr && o.pick == pick) one = &o;
  bool recorded = false;
  if (!one) {
    const uint32_t seq0 = tp4_->graph_seq(rank);
    const auto tr0 = HpClock::now();
    std::unique_ptr<Tp4GraphState::Graph> gr;
    bool rec_stuck = false;
    auto undo = [&]() {
      step_graph_submit_ = false;
      tp4_->graph_capture(rank, false);
      tp4_->graph_restore(rank, seq0);
      if (gr) {
        try { gr->end_recording(); } catch (...) { rec_stuck = true; }  // c785 audit round 2: the queue may still be recording
      }
      coef_carry_ = s_.as<float>("coef_carry");
      coef_ffn_ = s_.as<float>("coef_ffn");
    };
    try {
      q_.wait();  // inputs copied and the queue idle before the recording starts
      if (const char *ff = std::getenv("XEN_DS41_GRAPH_FORCE_FAIL"); ff && std::atoi(ff) == n) {  // c785 audit item 3: fault injection (rows = n), after begin_recording below
        gr = std::make_unique<Tp4GraphState::Graph>(q_.get_context(), q_.get_device());
        gr->begin_recording(q_);
        step_graph_submit_ = true;
        tp4_->graph_capture(rank, true);
        throw std::runtime_error("forced capture failure (XEN_DS41_GRAPH_FORCE_FAIL)");
      }
      gr = std::make_unique<Tp4GraphState::Graph>(q_.get_context(), q_.get_device());
      gr->begin_recording(q_);
      step_graph_submit_ = true;
      tp4_->graph_capture(rank, true);
      graph_bucket_rows_ = grid_rows;
      coef_carry_ = carry0;
      coef_ffn_ = s_.as<float>("coef_ffn");
      uint16_t *stream = s_.as<uint16_t>("stream");
      ops::embed_expand_rows(q_, embed_rows, n, D, c.hc_mult, stream);
      for (const LayerWeights &lw : w.layers) layer_tp4(w, lw, st, n, n > 1, pos0);
      const int64_t r0 = n - hr;
      kd::HcShape hs;
      hs.hidden = D;
      float *y = s_.as<float>("y");
      kd::hc_pre<Bf>(q_, hs, hr, bf(stream) + r0 * c.hc_mult * D, coef_carry_ + r0 * kd::kHcCoef, y);
      uint16_t *xn = s_.as<uint16_t>("xn");
      ops::rmsnorm<float>(q_, y, w.top.norm_p, hr, D, static_cast<float>(c.norm_eps), true, xn);
      const int vs = c.vocab / tp4_->ranks();
      float *logits = s_.as<float>("logits");
      if (w.top.head_q8_p) kd::head_q8(q_, xn, w.top.head_q8_p, hr, vs, D, logits);
      else ops::gemm_bf16<uint16_t, float>(q_, xn, w.top.head_p, hr, vs, D, logits);
      if (pick) {
        if (!c749_pick_dev_) fail("TP4 step graph: the head pick buffer is not allocated");
        if (pick_noise_.inv_t > 0.0f) run_head_pick_gumbel(q_, logits, hr, vs, rank, c749_pick_dev_, pick_noise_);  // c810
        else run_head_pick(q_, logits, hr, vs, rank, c749_pick_dev_);
      }
      step_graph_submit_ = false;
      tp4_->graph_capture(rank, false);
      gr->end_recording();
      Tp4GraphState::One o;
      o.exec = std::make_unique<Tp4GraphState::Exec>(gr->finalize());
      o.par0 = par0, o.colls = tp4_->graph_seq(rank) - seq0, o.bucket = grid_rows, o.n = n, o.hr = hr, o.pick = pick;
      try { tp4g_nodes_ = gr->get_nodes().size(); } catch (...) {}
      gr.reset();
      S.v.push_back(std::move(o));
      one = &S.v.back();
      recorded = true;
      ++tp4g_records_;
      if (rank == 0 || hp_on_) std::fprintf(stderr, "tp4 graph: rank %d recorded a step (rows %d, key parity %u bucket %ld hr %d pick %d): %u collectives, %lu graph nodes, %.0f ms\n", rank, n, par0, static_cast<long>(grid_rows), hr, pick ? 1 : 0, one->colls,
                                             static_cast<unsigned long>(tp4g_nodes_), std::chrono::duration<double, std::milli>(HpClock::now() - tr0).count());
    } catch (const std::exception &e) {
      undo();
      if (rec_stuck) {  // end_recording threw: do not continue eager on a queue that may still be recording; the graph path is off for this process and the request fails clearly
        tp4_graph_failed_ = true;
        fail(std::string("TP4 step graph: capture failed (") + e.what() + ") and end_recording also failed: the queue may still be recording; the graph path is disabled, restart the server");
      }
      tp4g_bad_.mark(n);  // this window size stays eager (e.g. a collective that is not a peer one at this size)
      ++tp4g_fallbacks_;
      std::fprintf(stderr, "tp4 graph: rank %d capture failed for %d rows (%s); this size stays eager\n", rank, n, e.what());
      return false;
    }
  }
  // ---- replay ----
  if (!recorded) tp4_->graph_advance(rank, one->colls);  // the recording already advanced the sequence by its own collectives
  q_.ext_oneapi_graph(*one->exec);
  ++tp4g_replays_;
  const auto hp2 = HpClock::now();
  const int vs = c.vocab / tp4_->ranks();
  out.assign(pick ? static_cast<size_t>(hr) * kHeadPickWords : static_cast<size_t>(hr) * static_cast<size_t>(vs), 0.f);
  const auto tb = HpClock::now();
  q_.memcpy(out.data(), pick ? static_cast<const void *>(c749_pick_dev_) : static_cast<const void *>(s_.as<float>("logits")), out.size() * 4);
  q_.wait();
  t_block_ += std::chrono::duration<double>(HpClock::now() - tb).count();
  if (hp_on_) {
    const auto hp5 = HpClock::now();
    auto dd = [](HpClock::time_point x, HpClock::time_point y) { return std::chrono::duration<double>(y - x).count(); };
    HostProf &h = hp_[n];
    h.pre += dd(hp0, hp1);     // host inputs (ids, pos, embedding row, Engram rows, visible slots)
    h.layers += dd(hp1, hp2);  // graph submit (+ the recording on the first call of a key)
    h.wait += dd(hp2, hp5);    // read-back + wait for the card
    h.total += dd(hp0, hp5);
    ++h.calls;
    ++h.graph_calls;
  }
  st.pos += n;
  (void)last;
  return true;
}

std::vector<float> Forward::run(const ModelWeights &w, SeqState &st, const int32_t *ids_host, int n) { return run_stage(w, st, ids_host, n, true, true); }

int64_t Forward::handoff_bytes(int n) const {
  return static_cast<int64_t>(n) * c_.hc_mult * c_.hidden * 2 + static_cast<int64_t>(n) * kd::kHcCoef * 4;
}
void Forward::export_handoff(int n, void *host) {
  if (n < 1 || n > o_.max_rows) fail("export_handoff: n outside 1 .. max_rows");
  const size_t sb = static_cast<size_t>(n) * static_cast<size_t>(c_.hc_mult) * static_cast<size_t>(c_.hidden) * 2;
  const auto tb = std::chrono::steady_clock::now();
  q_.memcpy(host, s_.as<uint16_t>("stream"), sb);
  q_.memcpy(static_cast<uint8_t *>(host) + sb, coef_carry_, static_cast<size_t>(n) * kd::kHcCoef * 4);
  q_.wait();
  t_block_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();  // c542: drains the stage
}
void Forward::import_handoff(int n, const void *host) {
  if (n < 1 || n > o_.max_rows) fail("import_handoff: n outside 1 .. max_rows");
  const size_t sb = static_cast<size_t>(n) * static_cast<size_t>(c_.hc_mult) * static_cast<size_t>(c_.hidden) * 2;
  q_.memcpy(s_.as<uint16_t>("stream"), host, sb);
  q_.memcpy(s_.as<float>("coef_carry"), static_cast<const uint8_t *>(host) + sb, static_cast<size_t>(n) * kd::kHcCoef * 4);
  q_.wait();
}

// ---- c542: the side hand-off (see forward.hpp) ---------------------------------------------------------------------------------------------
namespace {
struct SideHdr {
  int64_t magic = 0x5344453432435331;  // "c542 side"
  int64_t src = -1, j0 = 0, j1 = 0, n = 0, carry = 0, valid = 0, blocks = 0, width = 0;
};
}  // namespace

void Forward::export_side(const SeqState &st, int n, std::vector<uint8_t> &host) {
  if (side_ex_src_ < 0) fail("export_side: no side export configured");
  const int src = side_ex_src_;
  const int ratio = c_.compress_ratios.at(static_cast<size_t>(src));
  if (ratio < 1) fail("export_side: layer " + std::to_string(src) + " is not a kv source");
  const int64_t pos0 = st.pos - n;
  SideHdr h;
  h.src = src, h.j0 = pos0 / ratio, h.j1 = (pos0 + n) / ratio, h.n = n, h.carry = side_ex_carry_ ? 1 : 0;
  const int64_t rows = h.j1 - h.j0;
  int64_t cb = 0;
  if (side_ex_carry_) {
    h.valid = cand_carry_.valid ? 1 : 0, h.blocks = cand_carry_.blocks, h.width = cand_carry_.width;
    if (cand_carry_.valid) cb = static_cast<int64_t>(n) * cand_carry_.blocks * 4 + static_cast<int64_t>(n) * 4;
  }
  const bool f4 = st.fp4();  // c715: the hand-off carries nvfp4 rows (288 + 68 B each) when both stages run XEN_DS41_KV_FP4
  const size_t pb = static_cast<size_t>(rows) * (f4 ? kvfp4::kKvCodeB + kvfp4::kKvScaleB : A::kD * 2), kb = static_cast<size_t>(rows) * (f4 ? kvfp4::kIdxCodeB + kvfp4::kIdxScaleB : A::kIdxDim * 2);
  host.resize(sizeof(SideHdr) + pb + kb + static_cast<size_t>(cb));
  std::memcpy(host.data(), &h, sizeof h);
  uint8_t *p = host.data() + sizeof(SideHdr);
  if (rows > 0 && f4) {
    const size_t r = static_cast<size_t>(rows);
    q_.memcpy(p, st.pool_q(src) + h.j0 * kvfp4::kKvCodeB, r * kvfp4::kKvCodeB);
    q_.memcpy(p + r * kvfp4::kKvCodeB, st.pool_s(src) + h.j0 * kvfp4::kKvScaleB, r * kvfp4::kKvScaleB);
    q_.memcpy(p + pb, st.idx_q(src) + h.j0 * kvfp4::kIdxCodeB, r * kvfp4::kIdxCodeB);
    q_.memcpy(p + pb + r * kvfp4::kIdxCodeB, st.idx_s(src) + h.j0 * kvfp4::kIdxScaleB, r * kvfp4::kIdxScaleB);
  } else if (rows > 0) {
    q_.memcpy(p, st.pool(src) + h.j0 * A::kD, pb);
    q_.memcpy(p + pb, st.idx_keys(src) + h.j0 * A::kIdxDim, kb);
  }
  if (cb > 0) {
    int32_t *meta = s_.as<int32_t>("idx_meta");
    q_.memcpy(p + pb + kb, s_.as<int32_t>("idx_cblk"), static_cast<size_t>(n) * h.blocks * 4);
    q_.memcpy(p + pb + kb + static_cast<size_t>(n) * h.blocks * 4, meta + 2 * o_.max_rows, static_cast<size_t>(n) * 4);
  }
  q_.wait();
}

void Forward::import_side(SeqState &st, int n, const std::vector<uint8_t> &host) {
  if (side_im_src_ < 0) fail("import_side: no side import configured");
  if (host.size() < sizeof(SideHdr)) fail("import_side: no header");
  SideHdr h;
  std::memcpy(&h, host.data(), sizeof h);
  const int src = side_im_src_;
  const int ratio = c_.compress_ratios.at(static_cast<size_t>(src));
  if (h.magic != SideHdr{}.magic || h.src != src || h.n != n || ratio < 1 || h.j0 != st.pos / ratio || h.j1 != (st.pos + n) / ratio)
    fail("import_side: the side hand-off does not belong to this call (src " + std::to_string(h.src) + ", rows " + std::to_string(h.j0) + ".." +
         std::to_string(h.j1) + ", n " + std::to_string(h.n) + "; this stage: src " + std::to_string(src) + ", pos " + std::to_string(st.pos) + ", n " + std::to_string(n) + ")");
  if (side_im_carry_ && !h.carry) fail("import_side: the carry was not exported");
  const int64_t rows = h.j1 - h.j0;
  const bool f4 = st.fp4();
  const size_t pb = static_cast<size_t>(rows) * (f4 ? kvfp4::kKvCodeB + kvfp4::kKvScaleB : A::kD * 2), kb = static_cast<size_t>(rows) * (f4 ? kvfp4::kIdxCodeB + kvfp4::kIdxScaleB : A::kIdxDim * 2);
  const size_t cb = (h.carry && h.valid) ? static_cast<size_t>(n) * h.blocks * 4 + static_cast<size_t>(n) * 4 : 0;
  if (host.size() != sizeof(SideHdr) + pb + kb + cb) fail("import_side: size mismatch");
  if (h.carry && h.valid && (h.blocks < 0 || h.blocks > c_.candidate_blocks)) fail("import_side: carry blocks out of range");
  const uint8_t *p = host.data() + sizeof(SideHdr);
  if (rows > 0 && f4) {
    const size_t r = static_cast<size_t>(rows);
    q_.memcpy(st.pool_q(src) + h.j0 * kvfp4::kKvCodeB, p, r * kvfp4::kKvCodeB);
    q_.memcpy(st.pool_s(src) + h.j0 * kvfp4::kKvScaleB, p + r * kvfp4::kKvCodeB, r * kvfp4::kKvScaleB);
    q_.memcpy(st.idx_q(src) + h.j0 * kvfp4::kIdxCodeB, p + pb, r * kvfp4::kIdxCodeB);
    q_.memcpy(st.idx_s(src) + h.j0 * kvfp4::kIdxScaleB, p + pb + r * kvfp4::kIdxCodeB, r * kvfp4::kIdxScaleB);
  } else if (rows > 0) {
    q_.memcpy(st.pool(src) + h.j0 * A::kD, p, pb);
    q_.memcpy(st.idx_keys(src) + h.j0 * A::kIdxDim, p + pb, kb);
  }
  side_carry_.clear();
  if (cb > 0) {
    int32_t *meta = s_.as<int32_t>("idx_meta");
    q_.memcpy(s_.as<int32_t>("idx_cblk"), p + pb + kb, static_cast<size_t>(n) * h.blocks * 4);
    q_.memcpy(meta + 2 * o_.max_rows, p + pb + kb + static_cast<size_t>(n) * h.blocks * 4, static_cast<size_t>(n) * 4);
    side_carry_.valid = true, side_carry_.blocks = static_cast<int>(h.blocks), side_carry_.width = h.width;
  }
  q_.wait();
  side_ready_ = true;
}

std::vector<float> Forward::run_stage(const ModelWeights &w, SeqState &st, const int32_t *ids_host, int n, bool first, bool last) {
  if (tp4_) return run_stage_tp4(w, st, ids_host, n, last);
  const d::Config &c = c_;
  if (n < 1 || n > o_.max_rows) fail("n outside 1 .. max_rows");
  const bool prefill = n > 1;
  // c681: a prefill call may continue a sequence (chunked prefill: the window rows of the earlier chunks come back from the ring, see layer()); proven bit-identical to one pass on the cards (docs/deepseek-card-checks.md)
  st.last_pos0 = (prefill && st.pos != 0) ? st.pos : -1;  // c555: the undo record belongs to this call
  st.last_n = n;
  if (st.pos + n > o_.max_ctx) fail("position beyond max_ctx");
  if ((first && !w.top.embed_p) || (last && !w.top.head_p)) fail("embed / head not uploaded");
  if (!ids_host) fail("no token ids");
  const int D = c.hidden;
  const int64_t pos0 = st.pos;
  if (step_graph_ && !step_graph_failed_ && graph_eligible(w, st, ids_host, n, first, last, pos0)) {  // c694: default off = unchanged eager
    const bool side_was_ready = side_ready_;
    try {
      return run_stage_graph(w, st, ids_host, n, first, last);
    } catch (const sycl::exception &e) {
      step_graph_submit_ = false;
      step_graph_failed_ = true;
      step_graph_states_.for_each([](StepGraphState &g) { g.reset(); });
      side_ready_ = side_was_ready;
      std::fprintf(stderr, "ds41 step graph: %s; using eager path\n", e.what());
    }
  }
  if (prof_) {  // c542: the profiled step starts from an idle queue
    q_.wait();
    prof_->start();
  }
  cand_carry_.clear();  // the candidate blocks of layer 20 live for one call
  if (side_im_src_ >= 0) {  // c542: a stage that reads a replica source must have imported this call's rows (and the carry) first
    if (!side_ready_) fail("run_stage: this stage reads kv source " + std::to_string(side_im_src_) + " of an earlier stage; import_side() first");
    if (side_im_carry_) cand_carry_ = side_carry_;
    side_ready_ = false;
  }
  if (engram_ && eg_ids_) {  // the hash ids of an Engram layer need the whole token history; push this call's tokens once (idempotent across stages)
    if (eg_ids_->size() == pos0) eg_ids_->push_tokens(ids_host, n);
    else if (eg_ids_->size() != pos0 + n) fail("Engram token history is at " + std::to_string(eg_ids_->size()) + " but the call starts at " + std::to_string(pos0));
  }

  // host inputs: ids, positions, identity pre-mix
  std::vector<int64_t> pv(static_cast<size_t>(n));
  for (int t = 0; t < n; ++t) pv[static_cast<size_t>(t)] = pos0 + t;
  std::vector<float> ident(static_cast<size_t>(n) * kd::kHcCoef, 0.f);
  for (int t = 0; t < n; ++t) ident[static_cast<size_t>(t) * kd::kHcCoef] = 1.f;
  int32_t *ids = s_.as<int32_t>("ids");
  q_.memcpy(ids, ids_host, static_cast<size_t>(n) * 4);
  q_.memcpy(s_.as<int64_t>("pos"), pv.data(), pv.size() * 8);
  // the carried pre-mix always lives in the buffer coef_carry_ points at (the layers swap the two)
  coef_carry_ = s_.as<float>("coef_carry");
  coef_ffn_ = s_.as<float>("coef_ffn");
  uint16_t *stream = s_.as<uint16_t>("stream");
  if (first) {  // c537: a later stage found the stream and the carried pre-mix in these buffers (import_handoff)
    q_.memcpy(coef_carry_, ident.data(), ident.size() * 4);
    ops::embed_expand(q_, ids, w.top.embed_p, n, D, c.hc_mult, stream);
    tap("embed", stream, "bf16", n, static_cast<int64_t>(c.hc_mult) * D);
  }
  pmark(PhaseProfile::kEmbed);

  static const ExpertSet kNoExperts;  // c537: with a provider no ExpertSet is read
  for (const LayerWeights &lw : w.layers) layer(w, lw, experts_elsewhere() ? kNoExperts : w.expert_set(lw.layer), st, n, prefill, pos0);
  if (!last) {
    q_.wait();  // the host inputs above (ids, positions, identity) are locals: drain before they go
    st.pos += n;
    return {};
  }

  // final collapse with the last FFN pre-mix, norm, head on the last head_rows tokens
  const int hr = std::min(head_rows_call_ > 0 ? head_rows_call_ : o_.head_rows, n);
  const int64_t r0 = n - hr;
  kd::HcShape hs;
  hs.hidden = D;
  float *y = s_.as<float>("y");
  kd::hc_pre<Bf>(q_, hs, hr, bf(stream) + r0 * c.hc_mult * D, coef_carry_ + r0 * kd::kHcCoef, y);
  tap("final/hc_pre", y, "f32", hr, D);
  uint16_t *xn = s_.as<uint16_t>("xn");
  ops::rmsnorm<float>(q_, y, w.top.norm_p, hr, D, static_cast<float>(c.norm_eps), true, xn);
  tap("final/norm", xn, "bf16", hr, D);
  float *logits = s_.as<float>("logits");
  ops::gemm_bf16<uint16_t, float>(q_, xn, w.top.head_p, hr, static_cast<int>(c.vocab), D, logits);
  pmark(PhaseProfile::kHead);
  tap("final/logits", logits, "f32", hr, c.vocab);
  std::vector<float> out(static_cast<size_t>(hr) * static_cast<size_t>(c.vocab));
  const auto tb = std::chrono::steady_clock::now();
  q_.memcpy(out.data(), logits, out.size() * 4);
  q_.wait();
  t_block_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
  pmark(PhaseProfile::kLogits);
  st.pos += n;
  return out;
}

void Forward::rollback(SeqState &st, int keep) {
  const int64_t pos0 = st.last_pos0;
  const int n = st.last_n;
  if (pos0 < 1 || keep < 1 || keep > n || st.pos != pos0 + n) fail("rollback: no verify call to undo (pos0 " + std::to_string(pos0) + ", n " + std::to_string(n) + ", keep " + std::to_string(keep) + ")");
  if (keep < n) {
    const auto roles = d::role_table(c_);
    const bool fused = (c749_ & kC749Rollback) != 0;
    if (fused && !q_.is_in_order()) fail("rollback: the no-wait undo needs an in-order queue");
    if (c749_tasks_inflight_) {  // c757: the previous rollback's async memcpy still reads c749_tasks_ (pageable host vector): it must have completed before the vector is rewritten (normally the verify call in between already waited)
      q_.wait();
      c749_tasks_inflight_ = false;
    }
    c749_tasks_.clear();
    auto add = [&](void *dst, const void *src, int64_t bytes) {
      if (fused) {
        rollback_task_check(dst, src, bytes);
        c749_tasks_.push_back(static_cast<int64_t>(reinterpret_cast<intptr_t>(dst)));
        c749_tasks_.push_back(static_cast<int64_t>(reinterpret_cast<intptr_t>(src)));
        c749_tasks_.push_back(bytes / 4);
      } else {
        q_.memcpy(dst, src, static_cast<size_t>(bytes));
      }
    };
    for (int L : layers_) {
      const d::LayerRole &r = roles.at(static_cast<size_t>(L));
      const auto plan = rollback_plan(pos0, n, keep, r.kv_owner ? r.ratio : 0, A::kWindow, A::kD, SeqState::kMaxVerify);
      for (const UndoCopy &u : plan) {
        switch (u.kind) {
          case UndoCopy::kRing: add(st.ring(L) + u.dst_elem, st.ring_save(L) + u.src_elem, u.bytes); break;
          case UndoCopy::kKv: add(st.st_kv(L) + u.dst_elem, st.comp_save(L) + u.src_elem, u.bytes); break;
          default: add(st.st_score(L) + u.dst_elem, st.comp_save(L) + u.src_elem, u.bytes); break;
        }
      }
    }
    if (fused) {  // c749: Qwen's commit_batch shape: no per-copy submits, no host wait; ONE kernel runs every undo copy of every layer from a task list
      const int nt = static_cast<int>(c749_tasks_.size() / 3);
      if (nt > kC749MaxTasks) fail("rollback: task list overflow (" + std::to_string(nt) + ")");
      if (nt > 0) {
        if (!c749_tasks_dev_) c749_tasks_dev_ = sycl::malloc_device<int64_t>(static_cast<size_t>(kC749MaxTasks) * 3, q_);
        if (!c749_tasks_dev_) fail("c749: rollback task buffer allocation failed");
        q_.memcpy(c749_tasks_dev_, c749_tasks_.data(), c749_tasks_.size() * 8);
        c749_tasks_inflight_ = true;
        run_rollback_tasks(q_, c749_tasks_dev_, nt);
      }
      // no q_.wait(): the queue is in-order, the task list is a member that lives until the next call's logits wait
    } else {
      q_.wait();
    }
  }
  st.pos = pos0 + keep;
  st.last_pos0 = -1;
}


// ---- c774: draft trees (tree_plan.hpp) ------------------------------------------------------------------------------------------------------
void Forward::set_tree(const int *par, int n) {
  if (!par || n <= 0) {
    tree_next_ = false;
    return;
  }
  if (!tp4_ || !o_.mtp) fail("set_tree: draft trees need the TP4 trunk with the DSpark drafter (ForwardOptions::mtp)");
  if (n > SeqState::kMaxVerify || n > TreeLayout::kMaxRows) fail("set_tree: more rows than SeqState::kMaxVerify");
  tree_lay_ = tree_layout(par, n);
  tree_next_ = true;
}

void Forward::tree_task(std::vector<int64_t> &tk, void *dst, const void *src, int64_t bytes) {
  rollback_task_check(dst, src, bytes);
  tk.push_back(static_cast<int64_t>(reinterpret_cast<intptr_t>(dst)));
  tk.push_back(static_cast<int64_t>(reinterpret_cast<intptr_t>(src)));
  tk.push_back(bytes / 4);
}

namespace {
// streams [s0, s0 + ns): work-group g runs stream s0 + g's copies IN ORDER (a group barrier after each), so a copy may read what an earlier one of
// its stream wrote (path moves, save -> install -> restore); different streams never touch the same words.
void run_copy_streams(sycl::queue &q, const int64_t *tk, const int32_t *so, int s0, int ns) {
  ::xenithium::arch::ds41::note_launch();
  q.parallel_for<C774StreamsK>(sycl::nd_range<1>(static_cast<size_t>(ns) * 256, 256), [=](sycl::nd_item<1> it) {
    const int s = s0 + static_cast<int>(it.get_group(0));
    const int li = static_cast<int>(it.get_local_id(0));
    for (int t = so[s]; t < so[s + 1]; ++t) {
      uint32_t *d = reinterpret_cast<uint32_t *>(static_cast<intptr_t>(tk[3 * t]));
      const uint32_t *src = reinterpret_cast<const uint32_t *>(static_cast<intptr_t>(tk[3 * t + 1]));
      const int64_t words = tk[3 * t + 2];
      for (int64_t w = li; w < words; w += 256) d[w] = src[w];
      sycl::group_barrier(it.get_group());
    }
  });
}
}  // namespace

void Forward::tree_run_stream(int s) {
  if (s < 0) return;
  run_copy_streams(q_, tree_tasks_dev_, tree_streams_dev_, s, 1);
}

namespace {
// c819: the pool / index-key rows of a draft-tree call in either KV form. bf16 pools: one row = kD (512) / kIdxDim (128) bf16 values; nvfp4 pools (also the pinned-host rows):
// kv = 256 B codes + 32 B scales, index key = 64 B codes + 4 B scales (kv_fp4.hpp); every copy of a row is the pair of copies. "save" = the tree's scratch (SeqState::tree_save).
struct TreeRows {
  bool f4 = false;
  uint16_t *pool = nullptr, *keys = nullptr, *sv = nullptr, *svk = nullptr;                      // bf16
  uint8_t *poolq = nullptr, *pools = nullptr, *idxq = nullptr, *idxs = nullptr;                  // nvfp4 rows
  uint8_t *svq = nullptr, *svs8 = nullptr, *svkq = nullptr, *svks = nullptr;                      // nvfp4 scratch
  float *state = nullptr;                                                                         // [2][512] kv, [2][512] score (ratio-2 compressor state scratch)
  template <class T>
  void copy_pool(T &&task, bool dsave, int64_t dr, bool ssave, int64_t sr) const {
    if (!f4) {
      const int64_t kD = A::kD;
      task((dsave ? sv : pool) + dr * kD, (ssave ? sv : pool) + sr * kD, kD * 2);
    } else {
      task((dsave ? svq : poolq) + dr * kvfp4::kKvCodeB, (ssave ? svq : poolq) + sr * kvfp4::kKvCodeB, kvfp4::kKvCodeB);
      task((dsave ? svs8 : pools) + dr * kvfp4::kKvScaleB, (ssave ? svs8 : pools) + sr * kvfp4::kKvScaleB, kvfp4::kKvScaleB);
    }
  }
  template <class T>
  void copy_key(T &&task, bool dsave, int64_t dr, bool ssave, int64_t sr) const {
    if (!f4) {
      const int64_t kI = A::kIdxDim;
      task((dsave ? svk : keys) + dr * kI, (ssave ? svk : keys) + sr * kI, kI * 2);
    } else {
      task((dsave ? svkq : idxq) + dr * kvfp4::kIdxCodeB, (ssave ? svkq : idxq) + sr * kvfp4::kIdxCodeB, kvfp4::kIdxCodeB);
      task((dsave ? svks : idxs) + dr * kvfp4::kIdxScaleB, (ssave ? svks : idxs) + sr * kvfp4::kIdxScaleB, kvfp4::kIdxScaleB);
    }
  }
};
TreeRows tree_rows(SeqState &st, int L) {
  TreeRows R;
  R.f4 = st.fp4();
  uint16_t *base = st.tree_save(L);
  const int64_t kV = SeqState::kMaxVerify;
  if (!R.f4) {
    R.pool = st.pool(L), R.keys = st.idx_keys(L), R.sv = base, R.svk = base + kV * A::kD;
    R.state = reinterpret_cast<float *>(R.svk + kV * A::kIdxDim);
  } else {
    R.poolq = st.pool_q(L), R.pools = st.pool_s(L), R.idxq = st.idx_q(L), R.idxs = st.idx_s(L);
    uint8_t *b = reinterpret_cast<uint8_t *>(base);
    R.svq = b, R.svs8 = R.svq + kV * kvfp4::kKvCodeB, R.svkq = R.svs8 + kV * kvfp4::kKvScaleB, R.svks = R.svkq + kV * kvfp4::kIdxCodeB;
    R.state = reinterpret_cast<float *>(R.svks + kV * kvfp4::kIdxScaleB);
  }
  return R;
}
}  // namespace

void Forward::tree_prepare(SeqState &st, int64_t pos0) {
  const TreeLayout &t = tree_lay_;
  const int n = t.n;
  tree_pos0_ = pos0;
  if (step_graph_submit_) fail("draft trees do not run in the step graph");  // c796
  // tables: ancestor masks, depths, and per ratio (1, 2) every row's (logical group -> stash row) pairs for the selected-id remap
  tree_host_.assign(static_cast<size_t>(2 * TreeLayout::kMaxRows + 2 * kTreeRemap), 0u);
  for (int r = 0; r < n; ++r) {
    tree_host_[static_cast<size_t>(r)] = t.anc[r];
    tree_host_[static_cast<size_t>(TreeLayout::kMaxRows + r)] = static_cast<uint32_t>(t.depth[r]);
  }
  for (int ci = 0; ci < 2; ++ci) {
    const int q = ci + 1;
    const size_t base = static_cast<size_t>(2 * TreeLayout::kMaxRows + ci * kTreeRemap);
    const int64_t s0 = st.stash_row0(q);
    for (int r = 0; r < n; ++r) {
      const std::vector<StashUse> u = tree_stash_uses(t, pos0, r, q);
      if (static_cast<int>(u.size()) > kTreeRemapPairs) fail("tree: too many stash rows on one path");
      tree_host_[base + static_cast<size_t>(r)] = static_cast<uint32_t>(u.size());
      for (size_t k = 0; k < u.size(); ++k) {
        if (u[k].group > INT32_MAX || s0 + u[k].row > INT32_MAX) fail("tree: compressed row index above int32");
        const size_t o = base + TreeLayout::kMaxRows + (static_cast<size_t>(r) * kTreeRemapPairs + k) * 2;
        tree_host_[o] = static_cast<uint32_t>(u[k].group);
        tree_host_[o + 1] = static_cast<uint32_t>(s0 + u[k].row);
      }
    }
  }
  if (!tree_dev_) tree_dev_ = sycl::malloc_device<uint32_t>(static_cast<size_t>(2 * TreeLayout::kMaxRows + 2 * kTreeRemap), q_);
  if (!tree_tasks_dev_) tree_tasks_dev_ = sycl::malloc_device<int64_t>(static_cast<size_t>(kTreeMaxTasks) * 3, q_);
  if (!tree_streams_dev_) tree_streams_dev_ = sycl::malloc_device<int32_t>(static_cast<size_t>(kTreeMaxStreams) + 1, q_);
  if (!tree_dev_ || !tree_tasks_dev_ || !tree_streams_dev_) fail("tree: device table allocation failed");
  q_.memcpy(tree_dev_, tree_host_.data(), tree_host_.size() * 4);
  // copy streams of the branch tiles: owner pre / post (compressor of the tile) and index pre / post (rank 0: the tile's path keys swapped in)
  const auto roles = d::role_table(c_);
  tree_tasks_.clear();
  tree_streams_.assign(1, 0);
  tree_stream_of_.assign(static_cast<size_t>(c_.layers) * TreeLayout::kMaxRows * 4, -1);
  auto close = [&](int L, int tile, int phase) {
    const int nt = static_cast<int>(tree_tasks_.size() / 3);
    if (nt == tree_streams_.back()) return;
    tree_streams_.push_back(nt);
    tree_stream_of_[(static_cast<size_t>(L) * TreeLayout::kMaxRows + static_cast<size_t>(tile)) * 4 + static_cast<size_t>(phase)] = static_cast<int>(tree_streams_.size()) - 2;
  };
  const int64_t kD = A::kD;
  for (int L : layers_) {
    const d::LayerRole &r = roles.at(static_cast<size_t>(L));
    if (r.ratio <= 0) continue;
    if (r.kv_owner) {
      const TreeRows R = tree_rows(st, L);
      float *svs = R.state;  // [2][512] kv then [2][512] score
      const int64_t s0 = st.stash_row0(r.ratio);
      auto T = [&](void *d, const void *s, int64_t b) { tree_task(tree_tasks_, d, s, b); };
      for (size_t ti = 1; ti < t.tiles.size(); ++ti) {
        const TreeLayout::Tile &tl = t.tiles[ti];
        for (int a = tl.r0; a < tl.r0 + tl.m; ++a) {
          const int64_t g = tree_group_of(t, pos0, a, r.ratio);
          if (g < 0) continue;
          R.copy_pool(T, true, a, false, g);
          if (r.index_keys) R.copy_key(T, true, a, false, g);
        }
        if (r.ratio == 2) {
          tree_task(tree_tasks_, svs, st.st_kv(L), 2 * kD * 4);
          tree_task(tree_tasks_, svs + 2 * kD, st.st_score(L), 2 * kD * 4);
          const int sr = tree_tile_state_row(t, pos0, tl, 2);
          if (sr >= 0) {
            tree_task(tree_tasks_, st.st_kv(L), st.comp_save(L) + sr * kD, kD * 4);
            tree_task(tree_tasks_, st.st_score(L), st.comp_save(L) + (SeqState::kMaxVerify + sr) * kD, kD * 4);
          }
        }
        close(L, static_cast<int>(ti), 0);
        for (int a = tl.r0; a < tl.r0 + tl.m; ++a) {
          const int64_t g = tree_group_of(t, pos0, a, r.ratio);
          if (g < 0) continue;
          R.copy_pool(T, false, s0 + a, false, g);
          if (r.index_keys) R.copy_key(T, false, s0 + a, false, g);
          R.copy_pool(T, false, g, true, a);
          if (r.index_keys) R.copy_key(T, false, g, true, a);
        }
        if (r.ratio == 2) {
          tree_task(tree_tasks_, st.st_kv(L), svs, 2 * kD * 4);
          tree_task(tree_tasks_, st.st_score(L), svs + 2 * kD, 2 * kD * 4);
        }
        close(L, static_cast<int>(ti), 1);
      }
    }
    if (r.index_source && tp4_rank_ == 0) {
      const int src = r.kv_from;
      const TreeRows R = tree_rows(st, src);
      const int64_t s0 = st.stash_row0(r.ratio);
      auto T = [&](void *d, const void *s, int64_t b) { tree_task(tree_tasks_, d, s, b); };
      for (size_t ti = 1; ti < t.tiles.size(); ++ti) {
        const TreeLayout::Tile &tl = t.tiles[ti];
        const std::vector<StashUse> u = tree_stash_uses(t, pos0, tl.r0 + tl.m - 1, r.ratio);
        for (const StashUse &x : u) {
          R.copy_key(T, true, x.row, false, x.group);
          R.copy_key(T, false, x.group, false, s0 + x.row);
        }
        close(L, static_cast<int>(ti), 2);
        for (const StashUse &x : u) R.copy_key(T, false, x.group, true, x.row);
        close(L, static_cast<int>(ti), 3);
      }
    }
  }
  const int nt = static_cast<int>(tree_tasks_.size() / 3), ns = static_cast<int>(tree_streams_.size()) - 1;
  if (nt > kTreeMaxTasks || ns > kTreeMaxStreams) fail("tree: copy task list overflow (" + std::to_string(nt) + " tasks, " + std::to_string(ns) + " streams)");
  if (nt > 0) {
    q_.memcpy(tree_tasks_dev_, tree_tasks_.data(), tree_tasks_.size() * 8);
    q_.memcpy(tree_streams_dev_, tree_streams_.data(), tree_streams_.size() * 4);
  }
}

void Forward::rollback_tree(SeqState &st, const int *path, int keep) {
  const int64_t pos0 = st.last_pos0;
  const int n = st.last_n;
  if (!tree_last_ || pos0 != tree_pos0_ || n != tree_lay_.n || st.pos != pos0 + n) fail("rollback_tree: the last call was not a draft-tree verify call");
  const TreeLayout &t = tree_lay_;
  const auto roles = d::role_table(c_);
  std::vector<int64_t> &tk = tree_acc_tasks_;
  std::vector<int32_t> &so = tree_acc_streams_;
  tk.clear();
  so.assign(1, 0);
  auto close = [&] {
    const int nt = static_cast<int>(tk.size() / 3);
    if (nt != so.back()) so.push_back(nt);
  };
  const int64_t kD = A::kD;
  for (int L : layers_) {
    const d::LayerRole &r = roles.at(static_cast<size_t>(L));
    const bool owner = r.kv_owner && r.ratio > 0;
    const std::vector<TreeCopy> plan = accept_plan(t, pos0, path, keep, owner ? r.ratio : 0, owner, owner && r.index_keys, A::kWindow, owner ? st.stash_row0(r.ratio) : 0);
    for (const TreeCopy &u : plan) {
      switch (u.kind) {
        case TreeCopy::kRing: tree_task(tk, st.ring(L) + u.dst * kD, st.ring(L) + u.src * kD, kD * 2); break;
        case TreeCopy::kRsave: tree_task(tk, st.ring(L) + u.dst * kD, st.ring_save(L) + u.src * kD, kD * 2); break;
        case TreeCopy::kStKv: tree_task(tk, st.st_kv(L) + u.dst * kD, st.comp_save(L) + u.src * kD, kD * 4); break;
        case TreeCopy::kStSc: tree_task(tk, st.st_score(L) + u.dst * kD, st.comp_save(L) + (SeqState::kMaxVerify + u.src) * kD, kD * 4); break;
        case TreeCopy::kPool: { const TreeRows R = tree_rows(st, L); R.copy_pool([&](void *d, const void *s, int64_t b) { tree_task(tk, d, s, b); }, false, u.dst, false, u.src); break; }
        case TreeCopy::kKeys: { const TreeRows R = tree_rows(st, L); R.copy_key([&](void *d, const void *s, int64_t b) { tree_task(tk, d, s, b); }, false, u.dst, false, u.src); break; }
      }
    }
    close();
  }
  if (o_.mtp && mtp_tap_on_) {  // the path rows' main-hidden taps -> rows 0 .. keep - 1 (ascending: a row is read before any later move writes it)
    uint16_t *mh = s_.as<uint16_t>("mtp_mh");
    const int64_t row = 3 * static_cast<int64_t>(c_.hidden);
    for (int dd = 1; dd < keep; ++dd)
      if (path[dd] != dd) tree_task(tk, mh + dd * row, mh + path[dd] * row, row * 2);
    close();
  }
  const int nt = static_cast<int>(tk.size() / 3), ns = static_cast<int>(so.size()) - 1;
  if (nt > kTreeMaxTasks || ns > kTreeMaxStreams) fail("rollback_tree: copy task list overflow");
  if (nt > 0) {
    q_.memcpy(tree_tasks_dev_, tk.data(), tk.size() * 8);
    q_.memcpy(tree_streams_dev_, so.data(), so.size() * 4);
    run_copy_streams(q_, tree_tasks_dev_, tree_streams_dev_, 0, ns);
  }
  // no wait: the queue is in-order and the host lists are members (the next call's waits cover the copies)
  st.pos = pos0 + keep;
  st.last_pos0 = -1;
  tree_last_ = false;
  tree_on_ = false;
}

// ---- c555: the DSpark drafter (see forward.hpp MtpWeights) ---------------------------------------------------------------------------------
void Forward::mtp_reset() {
  if (!o_.mtp) fail("mtp_reset: ForwardOptions::mtp is off");
  q_.memset(s_.as<uint16_t>("mtp_ring"), 0, static_cast<size_t>(c_.mtp_layers) * A::kWindow * A::kD * 2);
  q_.wait();
}

bool Forward::prepare_dspark_fused_cache(const MtpWeights &w, int slice, bool need_full) {
  if (c_.mtp_layers != A::kDsparkStages || w.blocks.size() < static_cast<size_t>(A::kDsparkStages)) return false;
  if (c_.head_dim != A::kD || slice < 1 || (A::kD % slice) != 0) return false;
  if (need_full && tp4_ && slice * tp4_->ranks() != A::kD) return false;
  const int D = c_.hidden;
  const Fp8Mat *fm[A::kDsparkStages];
  for (int b = 0; b < A::kDsparkStages; ++b) fm[b] = w.blocks[static_cast<size_t>(b)].fp8_mat("attn.wkv");
  const bool all_fp8 = fm[0] && fm[1] && fm[2];
  const bool all_bf16 = !fm[0] && !fm[1] && !fm[2];
  if (!all_fp8 && !all_bf16) return false;
  int blk = 0;
  const void *kw[A::kDsparkStages] = {};
  const void *ks[A::kDsparkStages] = {};
  if (all_fp8) {
    blk = fm[0]->block;
    if (blk != 32 || (slice % blk) != 0 || (D % blk) != 0) return false;
    for (int b = 0; b < A::kDsparkStages; ++b) {
      if (fm[b]->block != blk || !fm[b]->w || !fm[b]->s) return false;
      kw[b] = fm[b]->w;
      ks[b] = fm[b]->s;
    }
  } else {
    for (int b = 0; b < A::kDsparkStages; ++b) {
      if (!w.blocks[static_cast<size_t>(b)].attn.wkv) return false;
      kw[b] = w.blocks[static_cast<size_t>(b)].attn.wkv;
    }
  }
  auto &dc = dspark_cache_;
  const size_t kv3_elems = static_cast<size_t>(A::kWindow) * static_cast<size_t>(A::kDsparkStages) * static_cast<size_t>(A::kD);
  if (!dc.kv3_local) {
    dc.kv3_local = sycl::malloc_device<uint16_t>(kv3_elems, q_);
    if (!dc.kv3_local) fail("dspark fused commit: kv3_local allocation failed");
  }
  if (need_full && !dc.kv3_full) {
    dc.kv3_full = sycl::malloc_device<uint16_t>(kv3_elems, q_);
    if (!dc.kv3_full) fail("dspark fused commit: kv3_full allocation failed");
  }
  if (!dc.rope_tbl) {
    dc.rope_tbl = sycl::malloc_device<float>(static_cast<size_t>(A::kWindow) * static_cast<size_t>(A::kRope), q_);
    if (!dc.rope_tbl) fail("dspark fused commit: rope_tbl allocation failed");
  }
  const bool hit = (dc.key_fp8 == all_fp8 && dc.key_slice == slice && dc.key_D == D && dc.key_block == blk &&
                    dc.key_w[0] == kw[0] && dc.key_w[1] == kw[1] && dc.key_w[2] == kw[2] &&
                    dc.key_s[0] == ks[0] && dc.key_s[1] == ks[1] && dc.key_s[2] == ks[2]);
  if (!hit) {
    q_.wait();
    dc.key_slice = 0;
    dc.key_D = 0;
    dc.key_block = 0;
    for (int b = 0; b < A::kDsparkStages; ++b) { dc.key_w[b] = nullptr; dc.key_s[b] = nullptr; }
    if (dc.wkv3_bf16) { sycl::free(dc.wkv3_bf16, q_); dc.wkv3_bf16 = nullptr; }
    if (dc.wkv3_fp8) { sycl::free(dc.wkv3_fp8, q_); dc.wkv3_fp8 = nullptr; }
    if (dc.wkv3_s) { sycl::free(dc.wkv3_s, q_); dc.wkv3_s = nullptr; }
    if (all_fp8) {
      const size_t wb = static_cast<size_t>(slice) * static_cast<size_t>(D);
      const size_t sb = static_cast<size_t>(slice / blk) * static_cast<size_t>(D / blk);
      dc.wkv3_fp8 = sycl::malloc_device<uint8_t>(static_cast<size_t>(A::kDsparkStages) * wb, q_);
      dc.wkv3_s = sycl::malloc_device<uint8_t>(static_cast<size_t>(A::kDsparkStages) * sb, q_);
      if (!dc.wkv3_fp8 || !dc.wkv3_s) fail("dspark fused commit: stacked fp8 wkv allocation failed");
      for (int b = 0; b < A::kDsparkStages; ++b) {
        q_.memcpy(dc.wkv3_fp8 + static_cast<size_t>(b) * wb, kw[b], wb);
        q_.memcpy(dc.wkv3_s + static_cast<size_t>(b) * sb, ks[b], sb);
      }
    } else {
      const size_t we = static_cast<size_t>(slice) * static_cast<size_t>(D);
      dc.wkv3_bf16 = sycl::malloc_device<uint16_t>(static_cast<size_t>(A::kDsparkStages) * we, q_);
      if (!dc.wkv3_bf16) fail("dspark fused commit: stacked bf16 wkv allocation failed");
      for (int b = 0; b < A::kDsparkStages; ++b) {
        q_.memcpy(dc.wkv3_bf16 + static_cast<size_t>(b) * we, kw[b], we * sizeof(uint16_t));
      }
    }
    dc.key_fp8 = all_fp8;
    dc.key_slice = slice;
    dc.key_D = D;
    dc.key_block = blk;
    for (int b = 0; b < A::kDsparkStages; ++b) { dc.key_w[b] = kw[b]; dc.key_s[b] = ks[b]; }
  }
  return true;
}

void Forward::mtp_append(const MtpWeights &w, int r0, int m, int64_t pos_first) {
  if (tp4_) return mtp_append_tp4(w, r0, m, pos_first);
  const d::Config &c = c_;
  const int D = c.hidden;
  if (!o_.mtp || m < 1 || r0 < 0 || r0 + m > o_.max_rows) fail("mtp_append: rows out of range");
  const float eps = static_cast<float>(c.norm_eps);
  uint16_t *mh = s_.as<uint16_t>("mtp_mh") + static_cast<int64_t>(r0) * 3 * D;
  ops::fq_fp8_rows_bf16(q_, mh, m, 3 * D);  // main_proj is an fp8 Linear in the checkpoint: its input is act-quantised (the tap buffer is used once)
  uint16_t *px = s_.as<uint16_t>("xn"), *mx = s_.as<uint16_t>("stream2"), *xq = s_.as<uint16_t>("xn_q"), *kv = s_.as<uint16_t>("kv"), *kv_lin = s_.as<uint16_t>("kv_lin");
  ops::gemm_bf16<uint16_t, uint16_t>(q_, mh, w.main_proj, m, D, 3 * D, px);
  ops::rmsnorm<uint16_t>(q_, px, w.main_norm, m, D, eps, false, mx);
  mtp_pv_.resize(static_cast<size_t>(m));
  for (int t = 0; t < m; ++t) mtp_pv_[static_cast<size_t>(t)] = pos_first + t;
  int64_t *pos = s_.as<int64_t>("pos");
  q_.memcpy(pos, mtp_pv_.data(), mtp_pv_.size() * 8);
  ops::fq_fp8_rows_bf16_to(q_, mx, xq, m, D);
  const float *inv = static_cast<const float *>(inv_.data());  // ratio 0: theta 10000, no YaRN
  if (dspark_fused_commit_ && prepare_dspark_fused_cache(w, c.head_dim, false)) {
    int t0 = 0;
    const int n_active = A::dspark_active_window(m, t0);
    const uint16_t *xq_act = xq + static_cast<int64_t>(t0) * D;
    ops::trunk_gemm<uint16_t, uint16_t>(q_, xq_act, dspark_cache_.wkv3_bf16, dspark_cache_.wkv3_fp8, dspark_cache_.wkv3_s,
                                        n_active, A::kDsparkStages * c.head_dim, D, dspark_cache_.kv3_local);
    kd::dspark_rope_table_fill(q_, pos, t0, n_active, inv, dspark_cache_.rope_tbl);
    A::DsparkKvPrep3Args da;
    da.tokens = n_active;
    da.stages = A::kDsparkStages;
    da.tp_ranks = 1;
    da.x = dspark_cache_.kv3_local;
    da.x_row_stride = static_cast<int64_t>(A::kDsparkStages) * A::kD;
    for (int b = 0; b < A::kDsparkStages; ++b) da.norm_w[b] = w.blocks[static_cast<size_t>(b)].attn.kv_norm;
    da.eps = eps;
    da.pos = pos + t0;
    da.inv = inv;
    da.rope = {dspark_cache_.rope_tbl, 0, A::kRope};
    da.fq_fp8 = o_.fake_quant;
    da.ring_base = s_.as<uint16_t>("mtp_ring");
    da.ring_stage_stride = static_cast<int64_t>(A::kWindow) * A::kD;
    da.ring_row_stride = A::kD;
    kd::attn_kv_prep_dspark3(q_, da);
    q_.wait();
    return;
  }
  for (int b = 0; b < c.mtp_layers; ++b) {
    const LayerWeights &lw = w.blocks.at(static_cast<size_t>(b));
    const Fp8Mat *f = lw.fp8_mat("attn.wkv");
    ops::trunk_gemm<uint16_t, uint16_t>(q_, xq, lw.attn.wkv, f ? f->w : nullptr, f ? f->s : nullptr, m, c.head_dim, D, kv);
    A::KvPrepArgs ka;
    ka.tokens = m;
    ka.x = kv;
    ka.norm_w = lw.attn.kv_norm;
    ka.eps = eps;
    ka.pos = pos;
    ka.inv = inv;
    ka.fq_fp8 = o_.fake_quant;
    ka.lin = kv_lin;
    ka.lin0 = pos_first;
    kd::attn_kv_prep(q_, ka);
    ops::ring_seed(q_, kv_lin, m, pos_first, s_.as<uint16_t>("mtp_ring") + static_cast<int64_t>(b) * A::kWindow * A::kD);
  }
  q_.wait();
}

// one DSpark block over the R block rows in "stream" (positions in "pos", pre-mix in coef_carry_): Block.forward with DSparkAttention
void Forward::mtp_block(const LayerWeights &lw, int bi, int R) {
  const d::Config &c = c_;
  const AttnWeights &a = lw.attn;
  const int D = c.hidden;
  const float eps = static_cast<float>(c.norm_eps);
  const bool fq = o_.fake_quant;
  uint16_t *stream = s_.as<uint16_t>("stream"), *stream2 = s_.as<uint16_t>("stream2");
  int64_t *pos = s_.as<int64_t>("pos");
  float *partial = s_.as<float>("hc_partial");
  float *y = s_.as<float>("y");
  uint16_t *xn = s_.as<uint16_t>("xn"), *xn_q = s_.as<uint16_t>("xn_q");
  const float *inv = static_cast<const float *>(inv_.data());
  kd::HcShape hs;
  hs.hidden = D;
  hs.nsplit = kd::hc_split();
  const bool hcf = kd::hc_fast_enabled() && kd::hc_fused_shape_ok(D, hs.nsplit);
  auto hc_params = [&](const float *scale) {
    kd::HcParams p;
    for (int i = 0; i < 3; ++i) p.scale[i] = scale[i];
    p.iters = c.hc_iters;
    p.eps = static_cast<float>(c.hc_eps);
    p.norm_eps = eps;
    return p;
  };
  if (hcf) {
    kd::hc_mix_partial_f(q_, hs, R, bf(stream), lw.hc_attn_fn, partial, 1);
    kd::hc_pre_finish(q_, hs, R, bf(stream), coef_carry_, y, partial, lw.hc_attn_base, hc_params(lw.hc_attn_scale), coef_attn_);
  } else {
    kd::hc_mix<Bf>(q_, hs, R, bf(stream), lw.hc_attn_fn, lw.hc_attn_base, hc_params(lw.hc_attn_scale), partial, coef_attn_);
    kd::hc_pre<Bf>(q_, hs, R, bf(stream), coef_carry_, y);
  }
  ops::rmsnorm<float>(q_, y, lw.attn_norm, R, D, eps, true, xn);
  ops::fq_fp8_rows_bf16_to(q_, xn, xn_q, R, D);
  uint16_t *qr = s_.as<uint16_t>("qr"), *qr_n = s_.as<uint16_t>("qr_n"), *qb = s_.as<uint16_t>("q"), *kv = s_.as<uint16_t>("kv"), *kv_lin = s_.as<uint16_t>("kv_lin");
  const Fp8Mat *f1 = lw.fp8_mat("attn.wq_a");
  ops::trunk_gemm<uint16_t, uint16_t>(q_, xn_q, a.wq_a, f1 ? f1->w : nullptr, f1 ? f1->s : nullptr, R, c.q_lora, D, qr);
  ops::rmsnorm<uint16_t>(q_, qr, a.q_norm, R, c.q_lora, eps, false, qr_n);
  ops::fq_fp8_rows_bf16(q_, qr_n, R, c.q_lora);
  const Fp8Mat *f2 = lw.fp8_mat("attn.wq_b");
  ops::trunk_gemm<uint16_t, uint16_t>(q_, qr_n, a.wq_b, f2 ? f2->w : nullptr, f2 ? f2->s : nullptr, R, c.q_dim(), c.q_lora, qb);
  {
    A::QRopeArgs qa;
    qa.tokens = R;
    qa.heads = c.heads;
    qa.q = qb;
    qa.pos = pos;
    qa.inv = inv;
    kd::attn_q_rope(q_, qa);
  }
  const Fp8Mat *f3 = lw.fp8_mat("attn.wkv");
  ops::trunk_gemm<uint16_t, uint16_t>(q_, xn_q, a.wkv, f3 ? f3->w : nullptr, f3 ? f3->s : nullptr, R, c.head_dim, D, kv);
  {
    A::KvPrepArgs ka;
    ka.tokens = R;
    ka.x = kv;
    ka.norm_w = a.kv_norm;
    ka.eps = eps;
    ka.pos = pos;
    ka.inv = inv;
    ka.fq_fp8 = fq;
    ka.lin = kv_lin;
    ka.lin0 = mtp_pv_.at(0);
    kd::attn_kv_prep(q_, ka);
  }
  uint16_t *ao = s_.as<uint16_t>("attn_o");
  {
    const int64_t hg = c.heads / A::kHG;
    float *pm = s_.as<float>("core_part_ml");
    const int64_t per = static_cast<int64_t>(R) * hg * o_.core_split * A::kHG;
    A::CoreArgs ca;
    ca.tokens = R;
    ca.hgroups = static_cast<int>(hg);
    ca.nsplit = o_.core_split;
    ca.q = qb;
    ca.pos = pos;
    ca.win_ring = true;  // the block's ring of main_kv (slots <= p only: win_n), then the 5 block rows as "compressed" keys, every row sees all
    ca.win = s_.as<uint16_t>("mtp_ring") + static_cast<int64_t>(bi) * A::kWindow * A::kD;
    ca.win_tok_stride = 0;
    ca.win_n = s_.as<int32_t>("mtp_winn");
    ca.pool = kv_lin;
    ca.pool_tok_stride = 0;
    ca.cid = s_.as<int32_t>("mtp_cid");
    ca.cid_w = R;
    ca.ncid = s_.as<int32_t>("mtp_ncid");
    ca.sink = a.attn_sink;
    ca.inv = inv;
    ca.scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    ca.round_p = true;
    ca.inv_rope = true;
    ca.fq_o = fq;
    ca.out = ao;
    ca.part_o = s_.as<float>("core_part_o");
    ca.part_m = pm;
    ca.part_l = pm + per;
    if (core_fast_) kd::attn_core_fast(q_, ca);
    else kd::attn_core(q_, ca);
  }
  uint16_t *woa = s_.as<uint16_t>("wo_a_out");
  if (const Fp8Mat *fa = lw.fp8_mat("attn.wo_a")) ops::gemm_fp8_grouped(q_, ao, fa->w, fa->s, R, c.o_groups, c.q_dim() / c.o_groups, c.o_lora, woa);
  else ops::gemm_bf16_grouped(q_, ao, a.wo_a, R, c.o_groups, c.q_dim() / c.o_groups, c.o_lora, woa);
  ops::fq_fp8_rows_bf16(q_, woa, R, c.o_groups * c.o_lora);
  const Fp8Mat *fb = lw.fp8_mat("attn.wo_b");
  if (!(fb && fb->block == 32 && kd::dpas_wob_enabled() && kd::dpas_gemv(q_, woa, fb->w, fb->s, R, D, c.o_groups * c.o_lora, nullptr, y, true)))  // c747 (XEN_DS41_DPAS_WOB, default off)
  ops::trunk_gemm<uint16_t, float>(q_, woa, a.wo_b, fb ? fb->w : nullptr, fb ? fb->s : nullptr, R, D, c.o_groups * c.o_lora, y, true);
  if (hcf) {
    kd::hc_post_partial(q_, hs, R, y, bf(stream), coef_attn_, bf(stream2), lw.hc_ffn_fn, partial, 1);
    kd::hc_finish4(q_, hs, R, partial, lw.hc_ffn_base, hc_params(lw.hc_ffn_scale), coef_ffn_);
    kd::hc_pre<Bf>(q_, hs, R, bf(stream2), coef_attn_, y);
  } else {
    kd::hc_post<Bf>(q_, hs, R, y, bf(stream), coef_attn_, bf(stream));
    kd::hc_mix<Bf>(q_, hs, R, bf(stream), lw.hc_ffn_fn, lw.hc_ffn_base, hc_params(lw.hc_ffn_scale), partial, coef_ffn_);
    kd::hc_pre<Bf>(q_, hs, R, bf(stream), coef_attn_, y);
  }
  ops::rmsnorm<float>(q_, y, lw.ffn_norm, R, D, eps, true, xn);
  ops::fq_fp8_rows_bf16_to(q_, xn, xn_q, R, D);
  // MoE: 128 routed experts, top-3 (+ the shared expert)
  float *rscore = s_.as<float>("router_score"), *rw = s_.as<float>("router_w");
  int *ridx = s_.as<int>("router_idx");
  const int L = lw.layer, ne = c.experts_of(L), tk = c.topk_of(L);
  {
    kd::RouterParams rp;
    rp.n_experts = ne;
    rp.topk = tk;
    rp.route_scale = static_cast<float>(c.route_scale);
    rp.gate_temp = static_cast<float>(c.gate_temp);
    rp.norm_topk = c.norm_topk;
    kd::router_route<Bf, Bf>(q_, rp, D, R, bf(lw.gate_w), bf(xn), lw.gate_bias, rscore, ridx, rw);
  }
  if (!provider_) fail("mtp_block: the drafter's experts come from the expert provider (slab)");
  const int np = R * tk;
  const bool cpu = cpu_plan_ && np <= 64;  // slab misses on the CPU (as decode / verify do) instead of PCIe copies with evictions
  std::vector<int32_t> picks(static_cast<size_t>(np)), sel(static_cast<size_t>(np), -1);
  std::vector<float> wts(static_cast<size_t>(np));
  std::vector<uint16_t> xh(cpu ? static_cast<size_t>(R) * D : 0);
  q_.memcpy(picks.data(), ridx, picks.size() * 4);
  if (cpu) {
    q_.memcpy(wts.data(), rw, wts.size() * 4);
    q_.memcpy(xh.data(), xn_q, xh.size() * 2);
  }
  q_.wait();
  bool any_cpu = false;
  ExpertPtrs ep;
  if (cpu) {
    ep = cpu_plan_(L, picks.data(), wts.data(), np, xh.data(), sel.data());
    for (int j = 0; j < np; ++j) any_cpu = any_cpu || sel[static_cast<size_t>(j)] >= 0;
  } else {
    ep = provider_(L, picks.data(), np);
  }
  int32_t *cpu_sel = s_.as<int32_t>("cpu_sel");
  float *cpu_ext = s_.as<float>("cpu_ext");
  if (any_cpu) q_.memcpy(cpu_sel, sel.data(), static_cast<size_t>(np) * 4);
  kd::MoeShape ms;
  ms.hidden = D;
  ms.inter = c.moe_inter;
  ms.topk = tk;
  ms.limit = static_cast<float>(c.swiglu_limit);
  ms.c0 = 0;
  ms.nc = c.moe_inter;
  kd::ExpertTable tbl;
  tbl.gu_codes = ep.gu_codes;
  tbl.gu_scales = ep.gu_scales;
  tbl.dn_codes = ep.dn_codes;
  tbl.dn_scales = ep.dn_scales;
  if (o_.experts == ExpertFmt::xf4) {
    ms.fmt = kd::kMoeFmtXF4;
    tbl.gu_s8 = ep.gu_s8;
    tbl.dn_s8 = ep.dn_s8;
  }
  float *act = s_.as<float>("moe_act", static_cast<int64_t>(R) * c.topk * c.moe_inter), *sact = s_.as<float>("moe_sact"), *my = s_.as<float>("moe_y");  // c757: checked (the TP4 plan keeps moe_act at kPlanMaxVerifyRows rows; this single-card path takes R rows and must throw, not overrun)
  kd::moe_gate_up<Bf>(q_, ms, R, bf(xn_q), ridx, rw, tbl, act, any_cpu ? cpu_sel : nullptr);
  ops::fq_fp8_rows_f32(q_, act, static_cast<int64_t>(R) * tk, c.moe_inter);
  if (cpu) {
    int k = 0;
    const float *rows = cpu_finish_(k);
    if (k > 0) q_.memcpy(cpu_ext, rows, static_cast<size_t>(k) * D * 4);
  }
  kd::moe_down(q_, ms, R, ridx, tbl, act, my, any_cpu ? cpu_sel : nullptr, any_cpu ? cpu_ext : nullptr);
  shared_gate_up(q_, ms, R, xn_q, lw, sact);
  ops::fq_fp8_rows_f32(q_, sact, R, c.moe_inter);
  shared_down(q_, ms, R, sact, lw, my);
  if (cpu) q_.wait();  // the CPU rows' host buffer is reused by the next plan
  ops::round_bf16_f32(q_, my, static_cast<int64_t>(R) * D);
  if (hcf) kd::hc_post<Bf>(q_, hs, R, my, bf(stream2), coef_ffn_, bf(stream));
  else kd::hc_post<Bf>(q_, hs, R, my, bf(stream), coef_ffn_, bf(stream));
  std::swap(coef_carry_, coef_ffn_);
}

void Forward::mtp_draft(const MtpWeights &w, int64_t p, int bonus, int k, int32_t *out, int64_t ctx_p) {
  if (tp4_) return mtp_draft_tp4(w, p, bonus, k, out, ctx_p);
  if (ctx_p >= 0) fail("mtp_draft: a chained block needs the TP4 path");
  const d::Config &c = c_;
  const int D = c.hidden, R = c.dspark_block, rank = c.dspark_markov_rank;
  const int64_t V = c.vocab;
  if (!o_.mtp || k < 1 || k > R || R > 8 || p < 0) fail("mtp_draft: bad arguments");
  if (static_cast<int64_t>(w.embed_h.size()) != V * D || static_cast<int64_t>(w.markov_embed_h.size()) != V * rank) fail("mtp_draft: host tables missing");
  // inputs: positions p+1 .. p+R, identity pre-mix, the block rows' embeddings on 4 streams, the attention lists
  mtp_pv_.resize(static_cast<size_t>(R));
  for (int t = 0; t < R; ++t) mtp_pv_[static_cast<size_t>(t)] = p + 1 + t;
  mtp_fv_.assign(static_cast<size_t>(R) * kd::kHcCoef, 0.f);
  for (int t = 0; t < R; ++t) mtp_fv_[static_cast<size_t>(t) * kd::kHcCoef] = 1.f;
  mtp_sv_.resize(static_cast<size_t>(R) * 4 * D);
  for (int t = 0; t < R; ++t) {
    const int64_t id = t == 0 ? bonus : c.dspark_noise_token;
    for (int h = 0; h < 4; ++h)
      std::memcpy(mtp_sv_.data() + (static_cast<size_t>(t) * 4 + h) * D, w.embed_h.data() + id * D, static_cast<size_t>(D) * 2);
  }
  mtp_iv_.assign(static_cast<size_t>(R) * R + 2 * R, 0);
  for (int t = 0; t < R; ++t) {
    for (int j = 0; j < R; ++j) mtp_iv_[static_cast<size_t>(t * R + j)] = j;
    mtp_iv_[static_cast<size_t>(R * R + t)] = R;
    mtp_iv_[static_cast<size_t>(R * R + R + t)] = static_cast<int32_t>(std::min<int64_t>(p + 1, A::kWindow));
  }
  coef_carry_ = s_.as<float>("coef_carry");
  coef_ffn_ = s_.as<float>("coef_ffn");
  q_.memcpy(s_.as<int64_t>("pos"), mtp_pv_.data(), mtp_pv_.size() * 8);
  q_.memcpy(coef_carry_, mtp_fv_.data(), mtp_fv_.size() * 4);
  q_.memcpy(s_.as<uint16_t>("stream"), mtp_sv_.data(), mtp_sv_.size() * 2);
  q_.memcpy(s_.as<int32_t>("mtp_cid"), mtp_iv_.data(), static_cast<size_t>(R) * R * 4);
  q_.memcpy(s_.as<int32_t>("mtp_ncid"), mtp_iv_.data() + R * R, static_cast<size_t>(R) * 4);
  q_.memcpy(s_.as<int32_t>("mtp_winn"), mtp_iv_.data() + R * R + R, static_cast<size_t>(R) * 4);
  for (int b = 0; b < c.mtp_layers; ++b) mtp_block(w.blocks.at(static_cast<size_t>(b)), b, R);
  // head: hc_pre with the last pre-mix, mtp.2.norm, the trunk head on the first k rows
  kd::HcShape hs;
  hs.hidden = D;
  float *y = s_.as<float>("y");
  uint16_t *xn = s_.as<uint16_t>("xn");
  kd::hc_pre<Bf>(q_, hs, k, bf(s_.as<uint16_t>("stream")), coef_carry_, y);
  ops::rmsnorm<float>(q_, y, w.norm, k, D, static_cast<float>(c.norm_eps), true, xn);
  float *logits = s_.as<float>("logits");
  if (!w.head) fail("mtp_draft: no head (MtpWeights::head = the trunk head of this stage)");
  ops::gemm_bf16<uint16_t, float>(q_, xn, w.head, k, static_cast<int>(V), D, logits);
  // Markov bias left to right: logits[i] += markov.head @ markov.embed[id_i], id_{i+1} = argmax (greedy). On the card (one wait at the end)
  // when the Markov embedding is there; otherwise row by row through the host.
  uint16_t *me = s_.as<uint16_t>("mtp_me");
  float *bd = s_.as<float>("mtp_bias");
  if (w.markov_embed) {
    int32_t *dids = s_.as<int32_t>("mtp_ncid") + 16;  // [8] ids: [0] = bonus, [i + 1] = draft i
    mtp_bonus_ = bonus;  // a member: the copy runs after the earlier host-to-card copies of this call
    q_.memcpy(dids, &mtp_bonus_, 4);
    const uint16_t *emb = w.markov_embed;
    for (int i = 0; i < k; ++i) {
      q_.parallel_for<C555MarkovGatherK>(sycl::range<1>(static_cast<size_t>(rank)), [=](sycl::id<1> j) { me[j] = emb[static_cast<int64_t>(dids[i]) * rank + static_cast<int64_t>(j)]; });
      ops::gemm_bf16<uint16_t, float>(q_, me, w.markov_head, 1, static_cast<int>(V), rank, bd);
      const float *row = logits + static_cast<int64_t>(i) * V;
      q_.submit([&](sycl::handler &h) {
        h.parallel_for<C555ArgmaxK>(sycl::nd_range<1>(1024, 1024), [=](sycl::nd_item<1> it) {
          const int li = static_cast<int>(it.get_local_id(0));
          float bv = -INFINITY;
          int bi = 0x7fffffff;
          for (int64_t v = li; v < V; v += 1024) {
            const float x = row[v] + bd[v];
            if (x > bv) bv = x, bi = static_cast<int>(v);
          }
          const float m = sycl::reduce_over_group(it.get_group(), bv, sycl::maximum<float>());
          const int idx = sycl::reduce_over_group(it.get_group(), bv == m ? bi : 0x7fffffff, sycl::minimum<int>());
          if (li == 0) dids[i + 1] = idx;
        });
      });
    }
    q_.memcpy(out, dids + 1, static_cast<size_t>(k) * 4);
    q_.wait();
    return;
  }
  std::vector<float> lg(static_cast<size_t>(k) * static_cast<size_t>(V)), bias(static_cast<size_t>(V));
  q_.memcpy(lg.data(), logits, lg.size() * 4);
  q_.wait();
  int32_t id = bonus;
  for (int i = 0; i < k; ++i) {
    q_.memcpy(me, w.markov_embed_h.data() + static_cast<int64_t>(id) * rank, static_cast<size_t>(rank) * 2);
    ops::gemm_bf16<uint16_t, float>(q_, me, w.markov_head, 1, static_cast<int>(V), rank, bd);
    q_.memcpy(bias.data(), bd, bias.size() * 4);
    q_.wait();
    const float *r = lg.data() + static_cast<size_t>(i) * V;
    int64_t best = 0;
    float bv = r[0] + bias[0];
    for (int64_t v = 1; v < V; ++v) {
      const float x = r[v] + bias[static_cast<size_t>(v)];
      if (x > bv) bv = x, best = v;
    }
    id = static_cast<int32_t>(best);
    out[i] = id;
  }
}

// ---- c742: the DSpark drafter on the TP4 trunk (all four cards, one thread each, the same call order on every card) --------------------------------------
namespace {
tp4::Geom mtp_geom(const d::Config &c, int ranks) {
  tp4::Geom g;
  g.ranks = ranks;
  g.hidden = c.hidden;
  g.moe_inter = c.moe_inter;
  g.topk = c.topk;
  g.q_lora = c.q_lora;
  g.heads = c.heads;
  g.head_dim = c.head_dim;
  g.o_groups = c.o_groups;
  g.o_lora = c.o_lora;
  g.index_heads = c.index_heads;
  g.index_dim = c.index_dim;
  g.index_topk = c.index_topk;
  g.vocab = c.vocab;
  g.n_routed = c.n_routed;
  g.hc_mult = c.hc_mult;
  g.hc_mix = c.hc_mix();
  g.layers = c.layers;
  g.check();
  return g;
}
}  // namespace

std::vector<float> Forward::mtp_debug_rows(int k) {
  const size_t vs = static_cast<size_t>(c_.vocab / tp4_->ranks());
  std::vector<float> out(static_cast<size_t>(k) * vs);
  q_.memcpy(out.data(), s_.as<float>("mtp_dbg"), out.size() * 4).wait();
  return out;
}

// the rows r0 .. r0 + m - 1 of the LAST call's main hidden (accepted positions pos_first ..) go into every block's ring. main_proj is a row slice
// (D / ranks outputs over the whole 3 D), gathered; wkv of every block is a row slice, gathered; the rest is local on identical data.
void Forward::mtp_append_tp4(const MtpWeights &w, int r0, int m, int64_t pos_first) {
  need_piece("stream2", static_cast<int64_t>(m) * c_.hidden * 2);
  const d::Config &c = c_;
  const int D = c.hidden;
  auto &ex = *tp4_;
  const int rank = tp4_rank_, ranks = ex.ranks();
  if (!o_.mtp || m < 1 || r0 < 0 || r0 + m > o_.max_rows) fail("mtp_append: rows out of range");
  const tp4::Geom g = mtp_geom(c, ranks);
  const float eps = static_cast<float>(c.norm_eps);
  uint16_t *mh = s_.as<uint16_t>("mtp_mh") + static_cast<int64_t>(r0) * 3 * D;
  ops::fq_fp8_rows_bf16(q_, mh, m, 3 * D);
  uint16_t *px = s_.as<uint16_t>("xn"), *mx = s_.as<uint16_t>("stream2", static_cast<int64_t>(m) * c.hidden), *xq = s_.as<uint16_t>("xn_q"), *kv = s_.as<uint16_t>("kv"), *kv_lin = s_.as<uint16_t>("kv_lin");
  ops::gemm_bf16<uint16_t, uint16_t>(q_, mh, w.main_proj, m, D / ranks, 3 * D, px);
  ex.gather_rows(rank, px, px, m, D / ranks, D, 2);
  ops::rmsnorm<uint16_t>(q_, px, w.main_norm, m, D, eps, false, mx);
  mtp_pv_.resize(static_cast<size_t>(m));
  for (int t = 0; t < m; ++t) mtp_pv_[static_cast<size_t>(t)] = pos_first + t;
  int64_t *pos = s_.as<int64_t>("pos");
  q_.memcpy(pos, mtp_pv_.data(), mtp_pv_.size() * 8);
  ops::fq_fp8_rows_bf16_to(q_, mx, xq, m, D);
  const float *inv = static_cast<const float *>(inv_.data());  // ratio 0: theta 10000, no YaRN
  if (dspark_fused_commit_ && prepare_dspark_fused_cache(w, g.wkv_slice(), true)) {
    int t0 = 0;
    const int n_active = A::dspark_active_window(m, t0);
    const uint16_t *xq_act = xq + static_cast<int64_t>(t0) * D;
    ops::trunk_gemm<uint16_t, uint16_t>(q_, xq_act, dspark_cache_.wkv3_bf16, dspark_cache_.wkv3_fp8, dspark_cache_.wkv3_s,
                                        n_active, A::kDsparkStages * g.wkv_slice(), D, dspark_cache_.kv3_local);
    ex.gather_rows(rank, dspark_cache_.kv3_local, dspark_cache_.kv3_full, n_active,
                   A::kDsparkStages * g.wkv_slice(), A::kDsparkStages * c.head_dim, 2);
    kd::dspark_rope_table_fill(q_, pos, t0, n_active, inv, dspark_cache_.rope_tbl);
    A::DsparkKvPrep3Args da;
    da.tokens = n_active;
    da.stages = A::kDsparkStages;
    da.tp_ranks = ranks;
    da.x = dspark_cache_.kv3_full;
    da.x_row_stride = static_cast<int64_t>(A::kDsparkStages) * A::kD;
    for (int b = 0; b < A::kDsparkStages; ++b) da.norm_w[b] = w.blocks[static_cast<size_t>(b)].attn.kv_norm;
    da.eps = eps;
    da.pos = pos + t0;
    da.inv = inv;
    da.rope = {dspark_cache_.rope_tbl, 0, A::kRope};
    da.fq_fp8 = o_.fake_quant;
    da.ring_base = s_.as<uint16_t>("mtp_ring");
    da.ring_stage_stride = static_cast<int64_t>(A::kWindow) * A::kD;
    da.ring_row_stride = A::kD;
    kd::attn_kv_prep_dspark3(q_, da);
    q_.wait();
    return;
  }
  for (int b = 0; b < c.mtp_layers; ++b) {
    const LayerWeights &lw = w.blocks.at(static_cast<size_t>(b));
    const Fp8Mat *f = lw.fp8_mat("attn.wkv");
    ops::trunk_gemm<uint16_t, uint16_t>(q_, xq, lw.attn.wkv, f ? f->w : nullptr, f ? f->s : nullptr, m, g.wkv_slice(), D, kv);
    ex.gather_rows(rank, kv, kv, m, g.wkv_slice(), c.head_dim, 2);
    A::KvPrepArgs ka;
    ka.tokens = m;
    ka.x = kv;
    ka.norm_w = lw.attn.kv_norm;
    ka.eps = eps;
    ka.pos = pos;
    ka.inv = inv;
    ka.fq_fp8 = o_.fake_quant;
    ka.lin = kv_lin;
    ka.lin0 = pos_first;
    kd::attn_kv_prep(q_, ka);
    ops::ring_seed(q_, kv_lin, m, pos_first, s_.as<uint16_t>("mtp_ring") + static_cast<int64_t>(b) * A::kWindow * A::kD);
  }
  q_.wait();
}

// one DSpark block over the R block rows in "stream" (positions in "pos", pre-mix in coef_carry_) on the TP4 trunk: layer_tp4's exchanges, no compressor / indexer,
// the attention window = the block's ring slots <= p plus the R block rows (non-causal), routed experts = this card's xtp slices of the block's 128 xf4 experts
void Forward::mtp_block_tp4(const LayerWeights &lw, int bi, int R) {
  need_piece("stream2", static_cast<int64_t>(R) * c_.hidden * 2);
  need_piece("moe_act", static_cast<int64_t>(R) * c_.topk * c_.moe_inter * 4);
  const d::Config &c = c_;
  const AttnWeights &a = lw.attn;
  const int D = c.hidden;
  auto &ex = *tp4_;
  const int rank = tp4_rank_, ranks = ex.ranks();
  const tp4::Geom g = mtp_geom(c, ranks);
  const float eps = static_cast<float>(c.norm_eps);
  const bool fq = o_.fake_quant;
  const int L = lw.layer, ne = c.experts_of(L), tk = c.topk_of(L);
  uint16_t *stream = s_.as<uint16_t>("stream");
  int64_t *pos = s_.as<int64_t>("pos");
  float *partial = s_.as<float>("hc_partial");
  float *y = s_.as<float>("y");
  uint16_t *xn = s_.as<uint16_t>("xn"), *xn_q = s_.as<uint16_t>("xn_q");
  const float *inv = static_cast<const float *>(inv_.data());
  float *rscore = s_.as<float>("router_score");
  float *ss_buf = s_.as<float>("core_part_ml");
  kd::HcShape hs;
  hs.hidden = D;
  hs.nsplit = kd::hc_split();
  auto hc_params = [&](const float *scale) {
    kd::HcParams p;
    for (int i = 0; i < 3; ++i) p.scale[i] = scale[i];
    p.iters = c.hc_iters;
    p.eps = static_cast<float>(c.hc_eps);
    p.norm_eps = eps;
    return p;
  };
  const int mcount = g.hc_mix_slice();
  auto hc_mix_slice = [&](const float *fn_local, const float *base, const float *scale, float *coef_out) {
    kd::hc_mix_partial_rows<Bf>(q_, hs, R, bf(stream), fn_local, mcount, partial);
    kd::hc_mix_rows_finish(q_, hs, R, partial, mcount, coef_out, ss_buf);
    ex.gather_rows(rank, coef_out, rscore, R, mcount, g.hc_mix, 4);
    kd::hc_finish_mixes(q_, hs, R, rscore, ss_buf, base, hc_params(scale), coef_out);
  };
  hc_mix_slice(lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale, coef_attn_);
  kd::hc_pre<Bf>(q_, hs, R, bf(stream), coef_carry_, y);
  ops::rmsnorm<float>(q_, y, lw.attn_norm, R, D, eps, true, xn);
  ops::fq_fp8_rows_bf16_to(q_, xn, xn_q, R, D);
  uint16_t *qr = s_.as<uint16_t>("qr"), *qr_n = s_.as<uint16_t>("qr_n"), *qb = s_.as<uint16_t>("q"), *kv = s_.as<uint16_t>("kv"), *kv_lin = s_.as<uint16_t>("kv_lin");
  // c747 (XEN_DS41_DPAS_QKV, default off): the drafter's attention-input projections take the DPAS split-K GEMV too (the drafter runs 5 block rows per pass); off = the exact call this function always made
  auto qkv_dpas = [&](const Fp8Mat *m, const uint16_t *bfw, const uint16_t *x, int nn, int kk, uint16_t *out) {
    if (m && kd::dpas_qkv_enabled() && m->block == 32 && kd::dpas_gemv(q_, x, m->w, m->s, R, nn, kk, out, nullptr, false)) return;
    ops::trunk_gemm<uint16_t, uint16_t>(q_, x, bfw, m ? m->w : nullptr, m ? m->s : nullptr, R, nn, kk, out);
  };
  const Fp8Mat *f1 = lw.fp8_mat("attn.wq_a");
  qkv_dpas(f1, a.wq_a, xn_q, g.q_lora_slice(), D, qr);
  ex.gather_rows(rank, qr, qr, R, g.q_lora_slice(), c.q_lora, 2);
  ops::rmsnorm<uint16_t>(q_, qr, a.q_norm, R, c.q_lora, eps, false, qr_n);
  ops::fq_fp8_rows_bf16(q_, qr_n, R, c.q_lora);
  const Fp8Mat *f2 = lw.fp8_mat("attn.wq_b");
  qkv_dpas(f2, a.wq_b, qr_n, g.q_dim_slice(), c.q_lora, qb);
  {
    A::QRopeArgs qa;
    qa.tokens = R;
    qa.heads = g.heads_slice();
    qa.q = qb;
    qa.pos = pos;
    qa.inv = inv;
    kd::attn_q_rope(q_, qa);
  }
  const Fp8Mat *f3 = lw.fp8_mat("attn.wkv");
  qkv_dpas(f3, a.wkv, xn_q, g.wkv_slice(), D, kv);
  ex.gather_rows(rank, kv, kv, R, g.wkv_slice(), c.head_dim, 2);
  {
    A::KvPrepArgs ka;
    ka.tokens = R;
    ka.x = kv;
    ka.norm_w = a.kv_norm;
    ka.eps = eps;
    ka.pos = pos;
    ka.inv = inv;
    ka.fq_fp8 = fq;
    ka.lin = kv_lin;
    ka.lin0 = mtp_pv_.at(0);
    kd::attn_kv_prep(q_, ka);
  }
  uint16_t *ao = s_.as<uint16_t>("attn_o");
  {
    const int64_t hg = c.heads / A::kHG / ranks;
    float *pm = s_.as<float>("core_part_ml");
    const int64_t per = static_cast<int64_t>(R) * hg * o_.core_split * A::kHG;
    A::CoreArgs ca;
    ca.tokens = R;
    ca.hgroups = static_cast<int>(hg);
    ca.nsplit = o_.core_split;
    ca.q = qb;
    ca.pos = pos;
    ca.win_ring = true;  // the block's ring of main_kv (slots <= p only: win_n), then the block rows as "compressed" keys, every row sees all
    ca.win = s_.as<uint16_t>("mtp_ring") + static_cast<int64_t>(bi) * A::kWindow * A::kD;
    ca.win_tok_stride = 0;
    ca.win_n = s_.as<int32_t>("mtp_winn");
    ca.pool = kv_lin;
    ca.pool_tok_stride = 0;
    ca.cid = s_.as<int32_t>("mtp_cid");
    ca.cid_w = R;
    ca.ncid = s_.as<int32_t>("mtp_ncid");
    ca.sink = a.attn_sink;
    ca.inv = inv;
    ca.scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    ca.round_p = true;
    ca.inv_rope = true;
    ca.fq_o = fq;
    ca.out = ao;
    ca.part_o = s_.as<float>("core_part_o");
    ca.part_m = pm;
    ca.part_l = pm + per;
    if (ext_attn_ && kd::attn_mla_supported(ext_args(ca, R, hg))) kd::attn_core_mla(q_, ext_args(ca, R, hg));  // c754: the drafter's blocks (ring slots < win_n + the block rows)
    else if (core_fast_) kd::attn_core_fast(q_, ca);
    else kd::attn_core(q_, ca);
  }
  uint16_t *woa = s_.as<uint16_t>("wo_a_out");
  if (const Fp8Mat *fa = lw.fp8_mat("attn.wo_a"); fa && fa->wo_tiled) fail("mtp_block_tp4: wo_a is tiled (the drafter's blocks are never repacked)");
  if (const Fp8Mat *fbt = lw.fp8_mat("attn.wo_b"); fbt && fbt->wo_tiled) fail("mtp_block_tp4: wo_b is tiled (the drafter's blocks are never repacked)");
  if (const Fp8Mat *fa = lw.fp8_mat("attn.wo_a")) ops::gemm_fp8_grouped(q_, ao, fa->w, fa->s, R, g.o_group_slice(), c.q_dim() / c.o_groups, c.o_lora, woa);
  else ops::gemm_bf16_grouped(q_, ao, a.wo_a, R, g.o_group_slice(), c.q_dim() / c.o_groups, c.o_lora, woa);
  ex.gather_rows(rank, woa, woa, R, g.wo_a_slice(), c.o_groups * c.o_lora, 2);
  ops::fq_fp8_rows_bf16(q_, woa, R, c.o_groups * c.o_lora);
  const Fp8Mat *fb = lw.fp8_mat("attn.wo_b");
  if (!(fb && fb->block == 32 && kd::dpas_wob_enabled() && kd::dpas_gemv(q_, woa, fb->w, fb->s, R, g.wo_b_slice(), c.o_groups * c.o_lora, nullptr, y, true)))  // c747 (XEN_DS41_DPAS_WOB, default off)
  ops::trunk_gemm<uint16_t, float>(q_, woa, a.wo_b, fb ? fb->w : nullptr, fb ? fb->s : nullptr, R, g.wo_b_slice(), c.o_groups * c.o_lora, y, true);
  ex.gather_rows(rank, y, y, R, g.wo_b_slice(), D, 4);
  kd::hc_post<Bf>(q_, hs, R, y, bf(stream), coef_attn_, bf(stream));
  hc_mix_slice(lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale, coef_ffn_);
  kd::hc_pre<Bf>(q_, hs, R, bf(stream), coef_attn_, y);
  ops::rmsnorm<float>(q_, y, lw.ffn_norm, R, D, eps, true, xn);
  ops::fq_fp8_rows_bf16_to(q_, xn, xn_q, R, D);
  // router: this card's ne / ranks scores, gathered, full select on every card
  int *ridx = s_.as<int>("router_idx");
  float *rw = s_.as<float>("router_w");
  kd::RouterParams rp_local;
  rp_local.n_experts = ne / ranks;
  rp_local.topk = tk;
  rp_local.route_scale = static_cast<float>(c.route_scale);
  rp_local.gate_temp = static_cast<float>(c.gate_temp);
  rp_local.norm_topk = c.norm_topk;
  kd::RouterParams rp_full = rp_local;
  rp_full.n_experts = ne;
  kd::router_scores<Bf, Bf>(q_, rp_local, D, R, bf(lw.gate_w), bf(xn), rscore);
  ex.gather_rows(rank, rscore, rscore, R, ne / ranks, ne, 4);
  kd::router_select(q_, rp_full, R, rscore, lw.gate_bias, ridx, rw);
  // routed experts: the picks go to the host (the slab fills on a miss), this card's slice of each picked expert
  if (!provider_) fail("mtp_block_tp4: the drafter's experts come from the expert provider (slab)");
  const int np = R * tk;
  std::vector<int32_t> picks(static_cast<size_t>(np));
  q_.memcpy(picks.data(), ridx, picks.size() * 4);
  q_.wait();
  const ExpertPtrs ep = provider_(L, picks.data(), np);
  const int nc = c.moe_inter / ranks, hc = D / ranks;
  kd::ExpertTable tbl;
  tbl.gu_codes = ep.gu_codes;
  tbl.gu_scales = ep.gu_scales;
  tbl.dn_codes = ep.dn_codes;
  tbl.dn_scales = ep.dn_scales;
  if (o_.experts != ExpertFmt::xf4) fail("mtp_block_tp4: the drafter's experts are xf4");
  tbl.gu_s8 = ep.gu_s8;
  tbl.dn_s8 = ep.dn_s8;
  kd::MoeShape gu;
  gu.hidden = D;
  gu.inter = nc;
  gu.topk = tk;
  gu.limit = static_cast<float>(c.swiglu_limit);
  gu.c0 = 0;
  gu.nc = nc;
  gu.fmt = kd::kMoeFmtXF4;
  float *act = s_.as<float>("moe_act", static_cast<int64_t>(R) * c.topk * c.moe_inter), *sact = s_.as<float>("moe_sact"), *my = s_.as<float>("moe_y");
  kd::MoeShape ms_up;  // the shared expert's column slice (fp8, as the trunk's)
  ms_up.hidden = D;
  ms_up.inter = c.moe_inter;
  ms_up.topk = tk;
  ms_up.limit = static_cast<float>(c.swiglu_limit);
  ms_up.c0 = 0;
  ms_up.nc = g.sh_inter_slice();
  kd::moe_gate_up<Bf>(q_, gu, R, bf(xn_q), ridx, rw, tbl, act);
  shared_gate_up(q_, ms_up, R, xn_q, lw, sact);
  ex.gather_rows(rank, act, act, np, nc, c.moe_inter, 4);
  ex.gather_rows(rank, sact, sact, R, g.sh_inter_slice(), c.moe_inter, 4);
  ops::fq_fp8_rows_f32_2(q_, act, static_cast<int64_t>(np), sact, R, c.moe_inter);
  kd::MoeShape dn = gu;
  dn.hidden = hc;
  dn.inter = c.moe_inter;
  dn.nc = c.moe_inter;
  kd::moe_down(q_, dn, R, ridx, tbl, act, my);
  kd::MoeShape ms_dn = ms_up;
  ms_dn.hidden = g.sh_hidden_slice();
  ms_dn.inter = c.moe_inter;
  ms_dn.c0 = 0;
  ms_dn.nc = c.moe_inter;
  shared_down(q_, ms_dn, R, sact, lw, my);
  ex.gather_rows(rank, my, my, R, g.sh_hidden_slice(), D, 4);
  ops::round_bf16_f32(q_, my, static_cast<int64_t>(R) * D);
  kd::hc_post<Bf>(q_, hs, R, my, bf(stream), coef_ffn_, bf(stream));
  std::swap(coef_carry_, coef_ffn_);
  (void)hc;
}

void Forward::mtp_draft_tp4(const MtpWeights &w, int64_t p, int bonus, int k, int32_t *out, int64_t ctx_p) {
  const d::Config &c = c_;
  const int D = c.hidden, R = c.dspark_block, mrank = c.dspark_markov_rank;
  auto &ex = *tp4_;
  const int rank = tp4_rank_, ranks = ex.ranks();
  const int64_t V = c.vocab, vs = V / ranks;
  if (!o_.mtp || k < 1 || k > R || R > 8 || p < 0 || ctx_p > p) fail("mtp_draft: bad arguments");
  if ((!w.embed && !embed_host_) || (!w.head && !w.head_q8) || !w.markov_embed || !w.markov_head) fail("mtp_draft_tp4: the card's slices are missing");
  // inputs: positions p+1 .. p+R, identity pre-mix, the block rows' token ids (bonus, then the noise token), the attention lists
  mtp_pv_.resize(static_cast<size_t>(R));
  for (int t = 0; t < R; ++t) mtp_pv_[static_cast<size_t>(t)] = p + 1 + t;
  mtp_fv_.assign(static_cast<size_t>(R) * kd::kHcCoef, 0.f);
  for (int t = 0; t < R; ++t) mtp_fv_[static_cast<size_t>(t) * kd::kHcCoef] = 1.f;
  mtp_ids_.assign(static_cast<size_t>(R), static_cast<int32_t>(c.dspark_noise_token));
  mtp_ids_[0] = bonus;
  mtp_iv_.assign(static_cast<size_t>(R) * R + 2 * R, 0);
  for (int t = 0; t < R; ++t) {
    for (int j = 0; j < R; ++j) mtp_iv_[static_cast<size_t>(t * R + j)] = j;
    mtp_iv_[static_cast<size_t>(R * R + t)] = R;
    mtp_iv_[static_cast<size_t>(R * R + R + t)] = static_cast<int32_t>(std::min<int64_t>((ctx_p >= 0 ? ctx_p : p) + 1, A::kWindow));  // c760: a chained block reads the ring of the verified context
  }
  coef_carry_ = s_.as<float>("coef_carry");
  coef_ffn_ = s_.as<float>("coef_ffn");
  q_.memcpy(s_.as<int64_t>("pos"), mtp_pv_.data(), mtp_pv_.size() * 8);
  q_.memcpy(coef_carry_, mtp_fv_.data(), mtp_fv_.size() * 4);
  q_.memcpy(s_.as<int32_t>("mtp_cid"), mtp_iv_.data(), static_cast<size_t>(R) * R * 4);
  q_.memcpy(s_.as<int32_t>("mtp_ncid"), mtp_iv_.data() + R * R, static_cast<size_t>(R) * 4);
  q_.memcpy(s_.as<int32_t>("mtp_winn"), mtp_iv_.data() + R * R + R, static_cast<size_t>(R) * 4);
  uint16_t *stream = s_.as<uint16_t>("stream");
  uint16_t *embed_rows = s_.as<uint16_t>("q");
  embed_rows_tp4(mtp_ids_.data(), R, w.embed, embed_rows);
  ops::embed_expand_rows(q_, embed_rows, R, D, c.hc_mult, stream);
  for (int b = 0; b < c.mtp_layers; ++b) mtp_block_tp4(w.blocks.at(static_cast<size_t>(b)), b, R);
  // head: hc_pre with the last pre-mix, mtp.2.norm, this card's vocab slice of the trunk head on the first k rows
  kd::HcShape hs;
  hs.hidden = D;
  float *y = s_.as<float>("y");
  uint16_t *xn = s_.as<uint16_t>("xn");
  kd::hc_pre<Bf>(q_, hs, k, bf(stream), coef_carry_, y);
  ops::rmsnorm<float>(q_, y, w.norm, k, D, static_cast<float>(c.norm_eps), true, xn);
  float *logits = s_.as<float>("logits");
  if (w.head_q8) kd::head_q8(q_, xn, w.head_q8, k, static_cast<int>(vs), D, logits);
  else ops::gemm_bf16<uint16_t, float>(q_, xn, w.head, k, static_cast<int>(vs), D, logits);
  // Markov bias left to right: x[v] = logits[i][v] + markov.head[v] . markov.embed[id_i]; id_{i+1} = argmax over the WHOLE vocab. Each card scans its slice, the (max, index)
  // pairs are gathered (8 bytes a card) and every card picks the same winner: the largest value, ties to the lowest index (= the lowest rank: the slices are in vocab order),
  // exactly the full head's rule (strict >, first index).
  uint16_t *me = s_.as<uint16_t>("mtp_me");
  float *bd = s_.as<float>("mtp_bias");
  float *dbg = s_.as<float>("mtp_dbg");
  const bool chk = mtp_check_;
  int32_t *dids = s_.as<int32_t>("mtp_ncid") + 16;  // [8] ids: [0] = bonus, [i + 1] = draft i
  int32_t *pair = s_.as<int32_t>("mtp_pair");       // [0, 2): this card's (value bits, index); [2, 10): the four cards' pairs
  mtp_bonus_ = bonus;  // a member: the copy runs after the earlier host-to-card copies of this call
  q_.memcpy(dids, &mtp_bonus_, 4);
  const uint16_t *emb = w.markov_embed;
  const int rk = rank, nrk = ranks;
  const int64_t vsl = vs;
  for (int i = 0; i < k; ++i) {
    q_.parallel_for<C742MarkovGatherK>(sycl::range<1>(static_cast<size_t>(mrank)), [=](sycl::id<1> j) { me[j] = emb[static_cast<int64_t>(dids[i]) * mrank + static_cast<int64_t>(j)]; });
    ops::gemm_bf16<uint16_t, float>(q_, me, w.markov_head, 1, static_cast<int>(vs), mrank, bd);
    const float *row = logits + static_cast<int64_t>(i) * vs;
    float *drow = chk ? dbg + static_cast<int64_t>(i) * vs : nullptr;
    q_.submit([&](sycl::handler &h) {
      h.parallel_for<C742ArgmaxK>(sycl::nd_range<1>(1024, 1024), [=](sycl::nd_item<1> it) {
        const int li = static_cast<int>(it.get_local_id(0));
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int64_t v = li; v < vsl; v += 1024) {
          const float x = row[v] + bd[v];
          if (drow) drow[v] = x;
          if (x > bv) bv = x, bi = static_cast<int>(rk * vsl + v);
        }
        const float m = sycl::reduce_over_group(it.get_group(), bv, sycl::maximum<float>());
        const int idx = sycl::reduce_over_group(it.get_group(), bv == m ? bi : 0x7fffffff, sycl::minimum<int>());
        if (li == 0) {
          pair[0] = sycl::bit_cast<int32_t>(m);
          pair[1] = idx;
        }
      });
    });
    ex.gather_rows(rank, pair, pair + 2, 1, 2, 2 * ranks, 4);
    q_.parallel_for<C742PickK>(sycl::range<1>(1), [=](sycl::id<1>) {
      float bv = sycl::bit_cast<float>(pair[2]);
      int bi = pair[3];
      for (int r = 1; r < nrk; ++r) {
        const float x = sycl::bit_cast<float>(pair[2 + 2 * r]);
        if (x > bv) bv = x, bi = pair[3 + 2 * r];
      }
      dids[i + 1] = bi;
    });
  }
  q_.memcpy(out, dids + 1, static_cast<size_t>(k) * 4);
  q_.wait();
}

// c774: the DSpark lattice of a draft tree (ds41_tree.hpp). The block rows go through the 3 blocks exactly as mtp_draft_tp4 (positions p + 1 ..
// p + depth, the bonus then the noise token), the head on the first `depth` rows; then level by level: the Markov embedding rows of the level's
// expanded nodes (the bonus, or a candidate of the level before, read on the card), one GEMM for their biases, a per-card scan of
// x = logits[level] + bias (top-3 with the argmax rule: largest, ties to the lowest index; max and sum of exp for the log-sum-exp), the cards'
// 8-word summaries gathered, and a merge every card runs identically. The top-1 of every expansion is the argmax mtp_draft_tp4 would pick.
void Forward::mtp_draft_lattice(const MtpWeights &w, int64_t p, int bonus, const int32_t *exps, int E, int depth, int32_t *ids_out, float *x_out, float *lse_out) {
  if (!tp4_) fail("mtp_draft_lattice: TP4 only");
  const d::Config &c = c_;
  const int D = c.hidden, R = c.dspark_block, mrank = c.dspark_markov_rank;
  auto &ex = *tp4_;
  const int rank = tp4_rank_, ranks = ex.ranks();
  const int64_t V = c.vocab, vs = V / ranks;
  if (!o_.mtp || depth < 1 || depth > R || R > 8 || p < 0 || E < 1 || E > kLatMaxExp) fail("mtp_draft_lattice: bad arguments");
  if ((!w.embed && !embed_host_) || (!w.head && !w.head_q8) || !w.markov_embed || !w.markov_head) fail("mtp_draft_lattice: the card's slices are missing");
  if (static_cast<int64_t>(kLatMaxLevel) * mrank * 2 > kLatMeBytes) fail("mtp_draft_lattice: Markov rank above the scratch");
  if (static_cast<int64_t>(kLatMaxLevel) * vs * 4 > s_.size_of("mtp_bias")) fail("mtp_draft_lattice: bias scratch too small for 4 rows");
  for (int e = 0; e < E; ++e) {
    const int lv = exps[3 * e], pe = exps[3 * e + 1], pk = exps[3 * e + 2];
    if (lv < 0 || lv >= depth || (e > 0 && lv < exps[3 * (e - 1)]) || (lv == 0 ? pe != -1 : (pe < 0 || pe >= e || exps[3 * pe] != lv - 1 || pk < 0 || pk > 2)))
      fail("mtp_draft_lattice: expansion " + std::to_string(e) + " is not a lattice entry");
  }
  // the block rows, exactly as mtp_draft_tp4 (ctx_p = p)
  mtp_pv_.resize(static_cast<size_t>(R));
  for (int t = 0; t < R; ++t) mtp_pv_[static_cast<size_t>(t)] = p + 1 + t;
  mtp_fv_.assign(static_cast<size_t>(R) * kd::kHcCoef, 0.f);
  for (int t = 0; t < R; ++t) mtp_fv_[static_cast<size_t>(t) * kd::kHcCoef] = 1.f;
  mtp_ids_.assign(static_cast<size_t>(R), static_cast<int32_t>(c.dspark_noise_token));
  mtp_ids_[0] = bonus;
  mtp_iv_.assign(static_cast<size_t>(R) * R + 2 * R, 0);
  for (int t = 0; t < R; ++t) {
    for (int j = 0; j < R; ++j) mtp_iv_[static_cast<size_t>(t * R + j)] = j;
    mtp_iv_[static_cast<size_t>(R * R + t)] = R;
    mtp_iv_[static_cast<size_t>(R * R + R + t)] = static_cast<int32_t>(std::min<int64_t>(p + 1, A::kWindow));
  }
  coef_carry_ = s_.as<float>("coef_carry");
  coef_ffn_ = s_.as<float>("coef_ffn");
  q_.memcpy(s_.as<int64_t>("pos"), mtp_pv_.data(), mtp_pv_.size() * 8);
  q_.memcpy(coef_carry_, mtp_fv_.data(), mtp_fv_.size() * 4);
  q_.memcpy(s_.as<int32_t>("mtp_cid"), mtp_iv_.data(), static_cast<size_t>(R) * R * 4);
  q_.memcpy(s_.as<int32_t>("mtp_ncid"), mtp_iv_.data() + R * R, static_cast<size_t>(R) * 4);
  q_.memcpy(s_.as<int32_t>("mtp_winn"), mtp_iv_.data() + R * R + R, static_cast<size_t>(R) * 4);
  uint16_t *stream = s_.as<uint16_t>("stream");
  uint16_t *embed_rows = s_.as<uint16_t>("q");
  embed_rows_tp4(mtp_ids_.data(), R, w.embed, embed_rows);
  ops::embed_expand_rows(q_, embed_rows, R, D, c.hc_mult, stream);
  for (int b = 0; b < c.mtp_layers; ++b) mtp_block_tp4(w.blocks.at(static_cast<size_t>(b)), b, R);
  kd::HcShape hs;
  hs.hidden = D;
  float *y = s_.as<float>("y");
  uint16_t *xn = s_.as<uint16_t>("xn");
  kd::hc_pre<Bf>(q_, hs, depth, bf(stream), coef_carry_, y);
  ops::rmsnorm<float>(q_, y, w.norm, depth, D, static_cast<float>(c.norm_eps), true, xn);
  float *logits = s_.as<float>("logits");
  if (w.head_q8) kd::head_q8(q_, xn, w.head_q8, depth, static_cast<int>(vs), D, logits);
  else ops::gemm_bf16<uint16_t, float>(q_, xn, w.head, depth, static_cast<int>(vs), D, logits);
  // the lattice scratch
  uint8_t *lat = s_.as<uint8_t>("mtp_lat");
  uint16_t *lme = reinterpret_cast<uint16_t *>(lat);
  int32_t *lpair = reinterpret_cast<int32_t *>(lat + kLatMeBytes);                    // [4][8]
  int32_t *lall = lpair + kLatMaxLevel * 8;                                           // [4][8 * ranks]
  int32_t *rid = lall + kLatMaxLevel * 8 * kLatMaxRanks;                              // [E][3]
  float *rx = reinterpret_cast<float *>(rid + kLatMaxExp * 3);                        // [E][3]
  float *rl = rx + kLatMaxExp * 3;                                                    // [E]
  if (ranks > kLatMaxRanks) fail("mtp_draft_lattice: more than 4 ranks");
  float *bd = s_.as<float>("mtp_bias");
  const uint16_t *emb = w.markov_embed;
  const int rk = rank, nrk = ranks;
  const int64_t vsl = vs;
  for (int e0 = 0; e0 < E;) {
    const int lv = exps[3 * e0];
    int M = 0;
    while (e0 + M < E && exps[3 * (e0 + M)] == lv) ++M;
    if (M > kLatMaxLevel) fail("mtp_draft_lattice: more than 4 expansions on a level");
    struct Par {
      int pe[kLatMaxLevel], pk[kLatMaxLevel];
    } par{};
    for (int m = 0; m < M; ++m) par.pe[m] = exps[3 * (e0 + m) + 1], par.pk[m] = exps[3 * (e0 + m) + 2];
    const int32_t bon = bonus;
    const int mr = mrank;
    q_.parallel_for<C774LatGatherK>(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(mrank)), [=](sycl::id<2> id) {
      const int m = static_cast<int>(id[0]), j = static_cast<int>(id[1]);
      int32_t pid = par.pe[m] < 0 ? bon : rid[par.pe[m] * 3 + par.pk[m]];
      if (pid < 0) pid = 0;  // an invalid parent candidate: the host drops its children
      lme[m * mr + j] = emb[static_cast<int64_t>(pid) * mr + j];
    });
    ops::gemm_bf16<uint16_t, float>(q_, lme, w.markov_head, M, static_cast<int>(vs), mrank, bd);
    const float *row = logits + static_cast<int64_t>(lv) * vs;
    q_.submit([&](sycl::handler &h) {
      h.parallel_for<C774LatScanK>(sycl::nd_range<1>(static_cast<size_t>(M) * 1024, 1024), [=](sycl::nd_item<1> it) {
        const int m = static_cast<int>(it.get_group(0)), li = static_cast<int>(it.get_local_id(0));
        const float *bias = bd + static_cast<int64_t>(m) * vsl;
        float tv0 = -INFINITY, tv1 = -INFINITY, tv2 = -INFINITY;
        int ti0 = INT_MAX, ti1 = INT_MAX, ti2 = INT_MAX;
        float mx = -INFINITY, se = 0.f;
        for (int64_t v = li; v < vsl; v += 1024) {
          const float xv = row[v] + bias[v];
          const int gi = static_cast<int>(rk * vsl + v);
          if (xv > tv2) {
            if (xv > tv1) {
              tv2 = tv1, ti2 = ti1;
              if (xv > tv0) tv1 = tv0, ti1 = ti0, tv0 = xv, ti0 = gi;
              else tv1 = xv, ti1 = gi;
            } else {
              tv2 = xv, ti2 = gi;
            }
          }
          if (sycl::isfinite(xv)) {
            if (xv > mx) se = se * sycl::exp(mx - xv) + 1.f, mx = xv;
            else se += sycl::exp(xv - mx);
          }
        }
        const auto g = it.get_group();
        const float gm = sycl::reduce_over_group(g, mx, sycl::maximum<float>());
        const float part = (mx == -INFINITY || gm == -INFINITY) ? 0.f : se * sycl::exp(mx - gm);
        const float gs = sycl::reduce_over_group(g, part, sycl::plus<float>());
        int32_t *o = lpair + m * 8;
        int ptr = 0;
        for (int k = 0; k < 3; ++k) {
          const float hv = ptr == 0 ? tv0 : (ptr == 1 ? tv1 : (ptr == 2 ? tv2 : -INFINITY));
          const int hi = ptr == 0 ? ti0 : (ptr == 1 ? ti1 : (ptr == 2 ? ti2 : INT_MAX));
          const float bm = sycl::reduce_over_group(g, hv, sycl::maximum<float>());
          const int bi = sycl::reduce_over_group(g, hv == bm ? hi : INT_MAX, sycl::minimum<int>());
          if (li == 0) o[2 * k] = sycl::bit_cast<int32_t>(bm), o[2 * k + 1] = bi;
          if (hv == bm && hi == bi && bi != INT_MAX) ++ptr;
        }
        if (li == 0) o[6] = sycl::bit_cast<int32_t>(gm), o[7] = sycl::bit_cast<int32_t>(gs);
      });
    });
    ex.gather_rows(rank, lpair, lall, M, 8, 8 * ranks, 4);
    const int eb = e0;
    q_.parallel_for<C774LatMergeK>(sycl::range<1>(static_cast<size_t>(M)), [=](sycl::id<1> i) {
      const int m = static_cast<int>(i[0]), e = eb + m;
      const int32_t *a = lall + m * 8 * nrk;
      float G = -INFINITY;
      for (int r = 0; r < nrk; ++r) G = sycl::fmax(G, sycl::bit_cast<float>(a[r * 8 + 6]));
      float S = 0.f;
      for (int r = 0; r < nrk; ++r) {
        const float mr2 = sycl::bit_cast<float>(a[r * 8 + 6]), sr = sycl::bit_cast<float>(a[r * 8 + 7]);
        if (mr2 != -INFINITY && G != -INFINITY) S += sr * sycl::exp(mr2 - G);
      }
      float bv[3] = {-INFINITY, -INFINITY, -INFINITY};
      int bi[3] = {INT_MAX, INT_MAX, INT_MAX};
      for (int r = 0; r < nrk; ++r)
        for (int k = 0; k < 3; ++k) {
          const float v = sycl::bit_cast<float>(a[r * 8 + 2 * k]);
          const int ix = a[r * 8 + 2 * k + 1];
          if (ix == INT_MAX) continue;
          for (int s2 = 0; s2 < 3; ++s2)
            if (v > bv[s2] || (v == bv[s2] && ix < bi[s2])) {
              for (int u = 2; u > s2; --u) bv[u] = bv[u - 1], bi[u] = bi[u - 1];
              bv[s2] = v, bi[s2] = ix;
              break;
            }
        }
      for (int k = 0; k < 3; ++k) rid[e * 3 + k] = bi[k] == INT_MAX ? -1 : bi[k], rx[e * 3 + k] = bv[k];
      rl[e] = G + sycl::log(S);
    });
    e0 += M;
  }
  q_.memcpy(ids_out, rid, static_cast<size_t>(E) * 3 * 4);
  q_.memcpy(x_out, rx, static_cast<size_t>(E) * 3 * 4);
  q_.memcpy(lse_out, rl, static_cast<size_t>(E) * 4);
  q_.wait();
}

}  // namespace xenithium::arch::ds41
