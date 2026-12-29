// Xenithium · muse arch: the engine's B70 runtime for Muse-Glimmer-1.5-30B (text only, one or two B70 cards).
// Changed in 2026 by nxtlvltech: new file for the GPU/engine path (not upstream; see NOTICE, CHANGES.md).
//
// Per layer: CenteredRMSNorm (1 + w) on the bf16 residual -> q, k, v, gate W4 GEMMs (engine XMX w4a16_gemm_rows /
// w4a16_gemm_pf, or the QAT g256 w4a8_qat_pf on prefill) -> per-head scaleless RMSNorm on Q (x 3.87) and K, RoPE on the
// local layers only -> gated GQA (window 2048 ring / full NoPE, bf16 KV) -> o GEMM -> x += CenteredRMSNorm(o, eps 1e-8) ->
// pre-FFN norm -> [gate | up] GEMM -> SwiGLU -> down GEMM -> x += CenteredRMSNorm(ffn, eps 1e-8). Final plain RMSNorm,
// lm_head W4 GEMM on the last row, 20 tanh(x * 0.196116135 / 20).
//
// TP2 (two cards): every GEMM is sharded (q/k/v/gate/attn-gate by head rows, o and down along k, [gate|up] by intermediate
// rows: the DenseStore plan slices the g32 matrices, the QAT loader slices the g256 prefill pack) and the o / down fp32
// partials are summed on the two-card wire (kernels/comm/wire.hpp pair_reduce_rows); attention splits the q / kv heads
// (16 q + 1 kv head per card), the residual and the norms are replicated on both cards.
#include "xenithium/arch/muse/engine_model.hpp"
#include "xenithium/arch/muse/host_exchange.hpp"
#include "engram_graft/graft_adapter.hpp"
#include "xenithium/engram_graft/graft_layer.hpp"
#include "xenithium/arch/muse/vision.hpp"

#include <sys/mman.h>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <deque>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "engine_kernels.hpp"
#include "kvqsa.hpp"
#include "mix_kernels.hpp"
#include "xenithium/model/bulk_read.hpp"
#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/common/head_cands.hpp"
#include "xenithium/arch/common/dense_hint.hpp"
#include "xenithium/arch/common/gpu_sample.hpp"
#include "xenithium/arch/common/lm_mat.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/arch/muse/arch.hpp"
#include "xenithium/kernels/attention/gqa.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/residual/muse_pair_norm.hpp"
#include "xenithium/kernels/gemm/onednn_pf.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/hybrid_kv.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/kv_pages.hpp"
#include "xenithium/model/kv_spill.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/kv_capacity_error.hpp"

namespace xenithium::arch::muse {

namespace {
using gpu::bf16;
using gpu::W4E;

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("muse engine: " + what); }

void check_context(int64_t pos, int rows, int64_t cap) {
  if (pos + rows > cap) throw util::KvCapacityError(pos, rows, cap);
}
}  // namespace

struct EngineModel::Impl {
  Fabric &fab;
  Config cfg;
  EngineOptions opts;
  EngineStats stats;
  int num_slots = 1;
  int64_t max_ctx = 8192;
  int rows_max = 256;
  // XEN_MUSE_PARTS=1: a prompt call runs in parts of whole layers (core::StepModel::prefill_begin / prefill_advance, the
  // qwen38 4-card scheme), decode steps of other slots between the parts. Each part runs the wave path over its layer range;
  // the call's residual and the next layer's prequantised input live in their own buffers (pf_res / pf_aq / pf_sa / pf_rs,
  // swapped in for the parts) so the steps between the parts cannot touch them.
  bool part_env = false;
  int wave_layers_ok = -1;  // every layer/card has the wave path's QAT matrices (-1 = not checked yet)
  struct PartRun {
    bool active = false;
    bool whole = false;      // the call cannot run on the wave path: prefill() runs it whole at the first advance
    int slot = 0, n = 0, l = 0;
    int64_t p0 = 0;
    uint32_t ubase = 0;      // the call's lane flag base (lane_use at its first part)
    std::vector<int32_t> toks;   // the rows' ids (image rows: 0, their embeddings in spans)
    std::vector<int32_t> orig;   // the ids as given
    std::vector<ImageEmbedSpan> spans;
    int32_t next = -1;
  };
  PartRun part;
  bool part_bufs = false;
  int C = 1;  // cards: TP1, TP2, or TP4 (fab.size())
  bool row_split = false;  // TP2: the cards split the prompt rows (each runs every layer on its half); else head/k split
  uint32_t pf_parity = 0;
  // ---- TP4 prefill lane exchange: the o / down all-reduce as quantise -> copy-engine hop -> pair sum -> copy-engine hop -> fused tail,
  // software-pipelined over row lanes so the copies run under the next lane's GEMM (XEN_MUSE_PF_LANES=N, 0 = the in-kernel mailbox).
  int lane_n = 0;
  bool host_lanes = false;  // TP2 only: wait for D2H on the host, then copy to local VRAM
  bool lanes_ran = false;  // this run() used the lanes: lane_check() before its result is read
  size_t lane_stride_b = 0;
  uint32_t lane_use = 0;
  // The flags' values repeat after 4,094 uses, and a lane that no call used in between still holds its last one: before that can match,
  // the flags are cleared. At the start of a call, every card idle.
  uint32_t lane_clear_at = 3800;
  void lane_flags_refresh() {
    if (host_lanes) return;  // no peer flags on this path
    if (static_cast<int32_t>(lane_use - lane_clear_at) < 0) return;
    for (size_t c = 0; c < lx.size(); ++c) {
      if (lx[c].side) lx[c].side->wait();
      fab.compute(c).wait();
    }
    for (size_t c = 0; c < lx.size(); ++c) fab.compute(c).memset(lx[c].flags, 0, kLaneFlagWords * 4).wait();
    lane_clear_at = lane_use + 3800;
  }
  struct LaneCard {
    uint8_t *send1 = nullptr, *send2 = nullptr;
    uint8_t *local_peer = nullptr;
    uint8_t *recv1[2] = {nullptr, nullptr}, *recv2[2] = {nullptr, nullptr};
    uint32_t *flags = nullptr;  // peer-written: [hop 2][par 2][lane 8] x 4 words
    uint32_t *tab = nullptr;    // tab[v * 4 + k] = v
    int32_t *pos = nullptr;     // wavefront: per-lane first position (device)
    std::unique_ptr<sycl::queue> side;
    // The last payload copy out of send1 / send2 per lane: the next quantise into those rows follows it. (The send buffers have no
    // parity copy, so one event per lane. The cuts are fixed within a call, and run() drains every card before it returns.)
    sycl::event ev1[8], ev2[8];
    bool have1[8] = {false, false, false, false, false, false, false, false};
    bool have2[8] = {false, false, false, false, false, false, false, false};
  };
  std::vector<LaneCard> lx;
  int wave_n = 0, wave_skew = 1;  // XEN_MUSE_PF_WAVE=N: wavefront prefill over N row lanes; XEN_MUSE_PF_SKEW = stages between lanes
  struct LaneTail { const bf16 *post; const bf16 *next; bool centered; bool qat; bool write_xn; };
  // The lane waits' timeout word of a card: its own word of S.error (the in-kernel mailboxes use the first ones).
  static constexpr size_t kLaneErr = 8;
  uint32_t *lane_err(int c) { return cs[static_cast<size_t>(c)].error + kLaneErr; }
  // After a prompt call, before anything reads its result: a timed-out wait (the lanes' or an in-kernel mailbox's) means the sums took
  // rows that never arrived. Fatal, like every device error here (the engine thread does not catch it): no token, KV or snapshot of
  // the call is used.
  void lane_check() {
    lanes_ran = false;
    if (C < 2) return;
    std::array<std::array<uint32_t, kLaneErr + 1>, 4> e{};
    for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).memcpy(e[static_cast<size_t>(c)].data(), cs[static_cast<size_t>(c)].error, sizeof(e[0]));
    for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait();
    for (int c = 0; c < C; ++c) {
      if (e[static_cast<size_t>(c)][kLaneErr] != 0) fail("prefill lane exchange: card " + std::to_string(c) + " timed out waiting for a peer card's rows");
      if (e[static_cast<size_t>(c)][0] != 0) wire_timeout("a prompt call", c);
    }
  }
  // A mailbox wait of the o / down sums ran into its bound (>= 4 s): the sum is NaN, and the late message stays in the mailbox, so every
  // later sum of that parity would take the one before its own. While serving: fatal (above). In the load and the warm-up (first
  // launches may build kernels while the other cards wait): the mailboxes are emptied and the request's result is thrown away.
  // Audit 158-B: warm_up_done() sets this on the load/warm-up path and wire_timeout() reads it on the engine thread, so
  // it is atomic (relaxed: a plain flag, no data is published through it).
  std::atomic<bool> wire_serving{false};
  void wire_timeout(const char *where, int card) {
    const bool serving = wire_serving.load(std::memory_order_relaxed);
    const std::string msg = std::string(where) + ": card " + std::to_string(card) + " timed out waiting for another card's sums";
    std::fprintf(stderr, "muse: %s%s\n", msg.c_str(), serving ? "" : " (warm-up: mailboxes reset)");
    std::fflush(stderr);
    if (serving) fail(msg);
    wire_reset();
  }
  void wire_reset() {  // every card is idle here
    for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait();
    const int wn = row_split ? 64 : cfg.hidden;
    for (int c = 0; c < C; ++c) {
      CardState &S = cs[static_cast<size_t>(c)];
      sycl::queue &q = fab.compute(static_cast<size_t>(c));
      kernels::pair_rows_wire_init(q, rows_max, wn, S.inbox, C).wait();
      if (S.hop1_inbox) kernels::pair_rows_wire_init(q, rows_max, wn, S.hop1_inbox, 2).wait();
      q.memset(S.error, 0, 64).wait();
    }
  }
  // The drafter's own sums and top-k merge: a timeout there costs drafts, never text, so it is looked at every kDraftWireEvery passes,
  // logged, and its mailboxes are emptied (the context rows written meanwhile leave its window with the text).
  static constexpr uint32_t kDraftWireEvery = 256;
  uint32_t draft_wire_n = 0;
  void draft_wire_check(bool now = false) {
    if (C < 2 || !dflash || (!now && ++draft_wire_n % kDraftWireEvery != 0)) return;
    const uint32_t e = dflash->wire_error();
    if (e == 0) return;
    std::fprintf(stderr, "muse: the drafter's card exchange timed out (bits 0x%x): mailboxes reset, drafts may be poor for up to 2,048 tokens\n", e);
    dflash->wire_reset();
  }
  // [0, rows) in at most n lanes cut at multiples of align: every lane has rows (cuts that rounding merged are dropped).
  static std::vector<int> lane_cuts(int rows, int n, int align) {
    std::vector<int> cut{0};
    for (int i = 1; i < n; ++i) {
      const int64_t x = ((static_cast<int64_t>(rows) * i / n) + align - 1) / align * align;
      if (x > cut.back() && x < rows) cut.push_back(static_cast<int>(x));
    }
    cut.push_back(rows);
    return cut;
  }
  static size_t lane_flag_off(int hop, int par, int lane) { return static_cast<size_t>(((hop * 2 + par) * 8 + lane) * 4); }
  // the reduce-scatter exchange's flags follow: one per source card
  static size_t rs_flag_off(int hop, int par, int lane, int src) { return 128 + static_cast<size_t>((((hop * 2 + par) * 8 + lane) * 4 + src) * 4); }
  static constexpr size_t kLaneFlagWords = 128 + 2 * 2 * 8 * 4 * 4;
  static bool env_on(const char *name) {
    const char *e = std::getenv(name);
    return e && std::string(e) == "1";
  }
  std::array<int, 4> mlp_il = {0, 0, 0, 0};     // per-card intermediate width (256-aligned; TP4: 5120,5120,4864,4864)
  std::array<int, 4> mlp_i_off = {0, 0, 0, 0};  // per-card intermediate offset into [0, cfg.intermediate)
  int mlp_il_max = 0, mlp_il_min = 0;

  int kv_heads_local() const { return row_split ? cfg.kv_heads : std::max(1, cfg.kv_heads / C); }
  int kv_shard_of(int c) const { return row_split ? 0 : (cfg.kv_heads >= C ? c : (c * cfg.kv_heads) / C); }

  model::Checkpoint ck;
  std::unique_ptr<load::DenseStore> dense;
  // QAT g256 matrices (the official INT4 checkpoint: blocks [k/128][n/16][1024], fp16 scales/offsets [k/256][n]).
  // Only prefill calls with rows > 32 read these; decode / head / embed stay on the g32 DenseStore weights. A TP2 column
  // split card's slices are uploaded compact (blocks sliced by tile, scales/offsets by column; k splits as their own
  // buffers with the halved k); the row-split TP2 uploads the full matrix on each card.
  struct QatMat {
    const uint8_t *w = nullptr;
    const sycl::half *s = nullptr, *o = nullptr;
    const bf16 *corr = nullptr;
    int n = 0, k = 0;
  };
  static constexpr int kMixPfTileN = 2048;
  bool mix_on = false;
  bool qat_on = false;
  bool qat_full = false;
  bool qat_onednn = false;
  // XEN_MUSE_QAT_CORR_FUSE=1 (numerics switch, off by default; TP1): the gate | up matmul's g256 correction rs . corr is
  // added inside the swiglu prequant instead of by a second oneDNN matmul over the fp32 output (one read + write less)
  bool qat_corr_fuse = [] { const char *v = std::getenv("XEN_MUSE_QAT_CORR_FUSE"); return v && std::string(v) == "1"; }();
  // XEN_MUSE_CORR_IN_READERS=1: a decode step's o projection leaves its g256 correction (4 live groups) to the exchange kernel that reads its output. The other
  // three matmuls keep theirs in a launch: 20 - 26 groups cost the readers more than the launch does. Four cards, int4 KV, the reduce-scatter wire, fast helpers.
  bool corr_in_readers = [] { const char *v = std::getenv("XEN_MUSE_CORR_IN_READERS"); return v && std::string(v) == "1" && gpu::fast_helpers(); }();
  bool qat_head = false;
  struct LayerW {
    W4E q, k, v, gate, o, mlp_gu, mlp_down;                 // this card's g32 slice
    QatMat q4, k4, v4, gate4, qkvg4, o4, mlp_gu4, down4;  // QAT g256 (qkvg4 fused when onednn=1)
    mix::MixMat q_m, k_m, v_m, gate_m, o_m, mlp_gu_m, mlp_down_m;  // kind=mix ggml weights
    const bf16 *in_norm = nullptr, *post_attn = nullptr, *pre_ffn = nullptr, *post_ffn = nullptr;
  };
  struct CardState {
    std::vector<LayerW> layers;
    W4E embed, head;
    QatMat head4;
    mix::MixMat embed_m, head_m;
    bf16 *mix_pf_w = nullptr;
    const bf16 *final_norm = nullptr;
    float *inv_freq = nullptr;
    std::vector<bf16 *> kv_k, kv_v;         // TP1/TP2 column split: this card's kv head slices
    std::vector<bf16 *> kv_k_full, kv_v_full;  // TP2 row split: the whole KV (the peer's is the other card's, peer-accessible)
    bf16 *kv_peer = nullptr;                // TP2 row split: the peer's KV base (my rows are written into it too)
    std::vector<int> ring_pages, slot_pages, kv_pages;
    int row0 = 0, rows_c = 0;               // TP2 row split: this card's rows [row0, row0 + rows_c) of a step (full when !row_split)
    int q_heads = 0, kv_heads = 0;          // this card's attention heads (full in row split)
    bool row_split = false;
    int32_t *page_table_loc = nullptr, *page_table_glob = nullptr, *pos_word_d = nullptr;
    bf16 *res = nullptr, *xn = nullptr, *q_b = nullptr, *attn_b = nullptr, *ffn_b = nullptr, *ob = nullptr;
    bf16 *pf_xn = nullptr, *pf_feat = nullptr;  // the same for the QSA key input, and the drafter's taps (copied back at the end)
    bf16 *pf_res = nullptr;  // XEN_MUSE_PARTS: a split call's residual and next-layer prequant (swapped with res / qat_* in its parts)
    int8_t *pf_aq = nullptr;
    float *pf_sa = nullptr;
    bf16 *pf_rs = nullptr;
    float *q_f = nullptr, *k_f = nullptr, *v_f = nullptr, *gate_f = nullptr, *qkvg_f = nullptr, *o_f = nullptr, *gu_f = nullptr, *logits_d = nullptr;
    int32_t *ids_d = nullptr;
    uint32_t *inbox = nullptr, *hop1_inbox = nullptr, *error = nullptr;
    kernels::PairRowsWire wire;
    float *dummy_f = nullptr;
    bf16 *dummy_b = nullptr;
    // --kv int8 (TP1 / TP2 weight split): the full KV is int8 codes + one fp32 scale per (token, KV head)
    std::vector<int8_t *> kv_k8, kv_v8;
    std::vector<float *> kv_ks, kv_vs;
    // XEN_MUSE_PF_KV_STAGE: one-layer VRAM scratch for the active slot's global int8 KV (prefill attention)
    uint8_t *kv_pf_k = nullptr, *kv_pf_v = nullptr;
    float *kv_pf_ks = nullptr, *kv_pf_vs = nullptr;
    int32_t *kv_pf_pages = nullptr;
    std::vector<uint8_t *> kv_k4, kv_v4;
    std::vector<uint32_t *> kv_ks4, kv_vs4;
    int32_t *picks_d = nullptr;  // verify/decode: the rows' device argmax picks
    float *vals_d = nullptr;     // verify/decode TP2: per-card max logit values
    int32_t *tree_rec_d = nullptr, *tree_depths_d = nullptr, *path_d = nullptr;
    uint32_t *tree_ancm_d = nullptr;
    int32_t *seg_rec_d = nullptr, *row_slots_d = nullptr, *row_pos_d = nullptr, *row_rope_pos_d = nullptr;
    int32_t *ids_h = nullptr, *pos_h = nullptr, *tree_rec_h = nullptr, *tree_depths_h = nullptr, *path_h = nullptr;
    uint32_t *tree_ancm_h = nullptr;
    int32_t *seg_rec_h = nullptr, *row_slots_h = nullptr, *row_pos_h = nullptr, *row_rope_pos_h = nullptr;
    int32_t *picks_h = nullptr;
    float *vals_h = nullptr;
    uint32_t *err_h = nullptr;  // the step's mailbox timeout word (S.error[0])
    bf16 *df_t = nullptr, *df_tn = nullptr;
    float *df_part = nullptr, *df_ykv = nullptr;
    int8_t *qat_aq = nullptr;
    float *qat_sa = nullptr;
    bf16 *qat_rs = nullptr;
    bf16 *qat_rs2 = nullptr;  // corr_in_readers: the o projection's input row sums (the gate kernel still reads qat_rs while it writes them)
    bf16 *qat_rs_in = nullptr;  // XEN_MUSE_QAT_CORR_FUSE: the gate | up matmul's input row sums (swiglu reads them while it writes qat_rs)
    char *spill_bounce = nullptr;
    size_t spill_bounce_bytes = 0;
  };
  std::vector<CardState> cs;
  // Only the residual, the next layer's normalized or prequantized input, and the draft taps survive a layer boundary.
  // Keep them apart from decode scratch: recorded decode graphs must always see their original addresses.
  struct PrefillBuffers {
    bf16 *res = nullptr, *xn = nullptr, *qat_rs = nullptr, *features = nullptr;
    int8_t *qat_aq = nullptr;
    float *qat_sa = nullptr;
  };
  struct PrefillCall {
    int slot = -1, layer = 0;
    int64_t pos0 = 0;
    std::vector<int32_t> tokens;
    std::vector<ImageEmbedSpan> images;
    std::array<bool, 4> qat_ready{};
  };
  std::vector<PrefillBuffers> split_pf;
  std::optional<PrefillCall> pending_prefill;
  std::vector<float> row_host;
  std::vector<int64_t> pos;
  int32_t last_pick = -1;
  // DFlash-2 drafter (TP1 / TP2 weight split; arch::DFlash): the target's taps, its own rings and scratch.
  std::unique_ptr<arch::DFlash> dflash;
  std::vector<int> feat_of;  // target layer -> feature index (taps), -1 otherwise
  int drafter_depth_max = 0;
  bool kv_i8 = false;
  bool kv_i4 = false;
  bool kv_swa_i8 = false;  // --kv int4-swa8: 39 SWA rings int8 + 13 global layers int4
  bool layer_is_i4(int l) const { return kv_i4 && !(kv_swa_i8 && cfg.local[static_cast<size_t>(l)] != 0); }
  bool layer_is_i8(int l) const { return kv_i8 || (kv_swa_i8 && cfg.local[static_cast<size_t>(l)] != 0); }
  // capture readback: the feature buffer (prefill_features / step_features) of the last run and its rows
  bool cap_on = false;
  const bf16 *cap_src = nullptr;
  int cap_rows = 0;
  std::vector<int32_t> picks_host;
  std::vector<float> vals_host;
  int picks_n = 0;
  std::vector<int> verify_slots;
  std::vector<int64_t> verify_p0s;
  int verify_seg_rows = 0;
  int verify_rows = 0;
  bool verify_is_tree = false;
  int wide_tree_rows = 16;
  // XEN_MUSE_STEP_ROWS (16 = the default, or 32): the rows a verify of five or more sequences may carry in all. One sequence keeps
  // its 16-row (wide_tree_rows) tree. Above 16 --slots goes to 16. head_rows: the rows logits_d / picks / HeadCands hold.
  int step_rows = 16;
  int head_rows = 16;
  // Up to four sequences keep 16 rows: measured on 4x B60, 4 x 8 rows (27.5 ms) yields no more than 4 x 4 (21.7 ms).
  // XEN_MUSE_WIDE_FROM (2..16) moves the switch.
  int wide_from = 5;
  int tree_seqs = 1;  // XEN_MUSE_TREE_SEQS (1..8): steps of up to this many sequences verify trees
  int step_rows_for(int sequences) const { return sequences >= wide_from ? step_rows : 16; }
  bool step_graph_new = false;  // the last run recorded its step graph (step_recorded: not a step time), step_rows > 16 only
  double cost_c0 = 16.0, cost_c1 = 0.36;  // spec_cost: ms = c0 + c1 x rows (XEN_MUSE_STEP_COST="c0,c1")
  int copy_max_rows = 16;
  bool logits_on_device = false;
  bool verify_logits_in_gu = false;
  std::vector<std::vector<int>> tree_parents_;
  std::vector<std::vector<float>> logits_shards;
  std::unique_ptr<arch::HeadCands> cands;
  std::unique_ptr<arch::TpGpuSampler> gpu_sampler;
  std::unique_ptr<MuseKvQsa> kvqsa;
  bool kv_host_global = false;
  bool kv_pf_stage = false;
  std::vector<std::pair<int, void *>> host_kv_ptrs;
  int fetch_arm = -1;
  int fetch_done = 0;
  using StepExec = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  struct StepGraphEntry {
    std::vector<StepExec> exec_l0;
    std::vector<StepExec> exec;
    uint32_t par_delta = 0;
    uint64_t used = 0;  // step_graph_use at its last replay: a full cache gives up the least recently used one
  };
  uint64_t step_graph_use = 0;
  // (n_segs, seg_m, feat_mode, par0, is_tree, qat, multi_slot, slot0_or_neg1, graft_active, is_verify, dec_i8)
  using StepGraphKey = std::tuple<int, int, int, uint32_t, bool, bool, bool, int, bool, bool, bool>;
  kernels::L2AheadPool ahead_pool;  // XEN_MUSE_AHEAD's lists: before the graphs that read them, so freed after
  std::map<StepGraphKey, StepGraphEntry> step_graphs;
  bool graphs_on = true;
  bool graphs_logged = false;
  MuseVisionStore *vision_store = nullptr;
  // Image rows on their way to a card: the copy is asynchronous, its source stays alive until it is done.
  struct ImageCopy {
    sycl::event ev;
    std::shared_ptr<const void> hold;
  };
  std::vector<ImageCopy> img_copies;

  // The call's image rows (ids past the vocabulary): `clean` = the ids with 0 there, `spans` = their embeddings, injected after
  // the embedding. false (clean and spans untouched) = no image row. Throws before anything of the call is on a device.
  bool image_rows(const int32_t *tokens, int n, std::vector<int32_t> &clean, std::vector<ImageEmbedSpan> &spans) {
    const int64_t V = cfg.vocab, ids = vision_store ? vision_store->id_space() : 0;
    bool any = false;
    for (int i = 0; i < n; ++i) {
      if (tokens[i] < 0 || tokens[i] >= V + ids) fail("token id out of range: " + std::to_string(tokens[i]));
      any |= tokens[i] >= V;
    }
    std::erase_if(img_copies, [](const ImageCopy &c) {
      return c.ev.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
    });
    if (!any) return false;
    clean.assign(tokens, tokens + n);
    for (int i = 0; i < n;) {
      if (tokens[i] < V) {
        ++i;
        continue;
      }
      int run = 1;
      while (i + run < n && tokens[i + run] == tokens[i] + run) ++run;
      core::LazyMediaStore::View v = vision_store->view(tokens[i] - V, run);
      spans.push_back(ImageEmbedSpan{i, v.len, v.data, std::move(v.hold)});
      std::fill_n(clean.begin() + i, v.len, 0);
      i += v.len;
    }
    return true;
  }
  engram_graft::GraftLayer *graft = nullptr;
  std::string model_dir;

  // Tier-2 KV spill/restore (Host-RAM swap via --kv-spill-dir ram, or persistent CRC32-checked NVMe KvSpill).
  struct RawBuf {
    char *ptr = nullptr;
    size_t len = 0;
    RawBuf() = default;
    ~RawBuf() { reset(); }
    RawBuf(const RawBuf &) = delete;
    RawBuf &operator=(const RawBuf &) = delete;
    RawBuf(RawBuf &&o) noexcept : ptr(o.ptr), len(o.len) {
      o.ptr = nullptr;
      o.len = 0;
    }
    RawBuf &operator=(RawBuf &&o) noexcept {
      if (this != &o) {
        reset();
        ptr = o.ptr;
        len = o.len;
        o.ptr = nullptr;
        o.len = 0;
      }
      return *this;
    }
    bool alloc(size_t n) {
      reset();
      if (n == 0) return true;
      void *p = std::malloc(n);
      if (!p) return false;
#ifdef MADV_HUGEPAGE
      if (n >= (2ULL << 20)) (void)::madvise(p, n, MADV_HUGEPAGE);
#endif
      ptr = static_cast<char *>(p);
      len = n;
      return true;
    }
    void reset() noexcept {
      if (ptr) std::free(ptr);
      ptr = nullptr;
      len = 0;
    }
    char *data() noexcept { return ptr; }
    const char *data() const noexcept { return ptr; }
    size_t size() const noexcept { return len; }
  };
  struct RamRec {
    model::KvSpill::Meta meta;
    RawBuf data;
  };
  struct DevSpan {
    char *dev = nullptr;
    char *host = nullptr;
    size_t len = 0;
  };
  std::vector<int> kv_reps;            // unique KV-shard representative card indices (TP1:{0}, TP2:{0,1}, TP4:{0,2})
  std::vector<int> kv_shard_idx;       // card c -> index into kv_reps
  size_t loc_shard_bytes = 0;          // bytes of all 39 sliding layers for one slot on one unique KV shard
  size_t glob_page_shard_bytes = 0;    // bytes of 1 global KV page across all 13 global layers on one unique KV shard
  std::vector<size_t> df_card_bytes;   // [C] bytes of one slot's DFlash-2 rings on card c
  bool spill_enabled = false;
  bool spill_ram_mode = false;
  uint64_t spill_tag = 0;
  model::KvSpill disk_spill;
  uint64_t ram_cap = 0;
  uint64_t ram_bytes = 0;
  uint64_t ram_evictions = 0;
  uint64_t ram_next_key = 0;
  std::unordered_map<uint64_t, RamRec> ram_recs;
  std::deque<uint64_t> ram_order;

  static bool is_ram_spill_dir(const std::string &dir) {
    std::string lo;
    lo.reserve(dir.size());
    for (unsigned char ch : dir) lo.push_back(static_cast<char>(std::tolower(ch)));
    return lo == "ram" || lo == "memory" || lo == "host" || lo == ":ram:";
  }

  static uint64_t auto_ram_cap_bytes() {
    constexpr uint64_t kMaxDefault = 64ULL << 30;
    constexpr uint64_t kFallback = 16ULL << 30;
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    uint64_t kib = 0;
    while (f >> key >> kib >> unit) {
      if (key == "MemAvailable:") {
        const uint64_t quarter = (kib * 1024ULL) / 4ULL;
        return std::max<uint64_t>(2ULL << 30, std::min<uint64_t>(kMaxDefault, quarter));
      }
    }
    return kFallback;
  }

  size_t kv_bytes_per_page_layer(int l) const {
    const size_t toks = 64ULL * static_cast<size_t>(kv_heads_local());
    const size_t hd = static_cast<size_t>(cfg.head_dim);
    if (layer_is_i4(l)) return toks * (hd + 16);
    if (layer_is_i8(l)) return toks * (2 * hd + 8);
    return toks * (4 * hd);
  }

  int active_glob_pages(int64_t p) const {
    if (p <= 0) return 0;
    const int64_t need = (p + 63) / 64;
    int max_spg = 0;
    for (int l = 0; l < cfg.layers; ++l) {
      if (cfg.local[static_cast<size_t>(l)] == 0) {
        max_spg = cs[0].slot_pages[static_cast<size_t>(l)];
        break;
      }
    }
    return static_cast<int>(std::min<int64_t>(need, max_spg));
  }

  // ---- shared KV pool for the global layers (opts.kv_pool_tokens > 0) ----
  model::KvPages kvp_;
  int kvp_slot_pages_ = 0;
  int kvp_pool_pages_ = 0;
  bool kv_shared() const { return kvp_.shared(); }

  void kv_upload_glob() {
    if (!kvp_.dirty()) return;
    const size_t lo = kvp_.dirty_lo(), n = kvp_.dirty_hi() - lo;
    for (int c = 0; c < C; ++c)
      fab.compute(static_cast<size_t>(c)).memcpy(cs[static_cast<size_t>(c)].page_table_glob + lo,
                                                 kvp_.table().data() + lo, n * sizeof(int32_t));
    for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait_and_throw();
    kvp_.clear_dirty();
  }

  template <class Fn>
  void global_fields(int c, int l, int32_t phys, int n, Fn &&fn) const {
    const CardState &S = cs[static_cast<size_t>(c)];
    const size_t li = static_cast<size_t>(l), hd = static_cast<size_t>(cfg.head_dim);
    const size_t page = 64ULL * static_cast<size_t>(kv_heads_local());
    const size_t at = static_cast<size_t>(phys) * page, cnt = static_cast<size_t>(n) * page;
    if (layer_is_i4(l)) {
      fn(0, reinterpret_cast<char *>(S.kv_k4[li] + at * (hd / 2)), cnt * (hd / 2));
      fn(1, reinterpret_cast<char *>(S.kv_v4[li] + at * (hd / 2)), cnt * (hd / 2));
      fn(2, reinterpret_cast<char *>(S.kv_ks4[li] + at * 2), cnt * 2 * sizeof(uint32_t));
      fn(3, reinterpret_cast<char *>(S.kv_vs4[li] + at * 2), cnt * 2 * sizeof(uint32_t));
    } else if (layer_is_i8(l)) {
      fn(0, reinterpret_cast<char *>(S.kv_k8[li] + at * hd), cnt * hd);
      fn(1, reinterpret_cast<char *>(S.kv_v8[li] + at * hd), cnt * hd);
      fn(2, reinterpret_cast<char *>(S.kv_ks[li] + at), cnt * sizeof(float));
      fn(3, reinterpret_cast<char *>(S.kv_vs[li] + at), cnt * sizeof(float));
    } else {
      fn(0, reinterpret_cast<char *>(S.kv_k[li] + at * hd), cnt * hd * sizeof(bf16));
      fn(1, reinterpret_cast<char *>(S.kv_v[li] + at * hd), cnt * hd * sizeof(bf16));
    }
  }

  void copy_global_pages(int c, int l, int32_t src_page, int32_t dst_page, int n) {
    if (src_page == dst_page || n <= 0) return;
    char *dst[4] = {};
    global_fields(c, l, dst_page, n, [&](int f, char *p, size_t) { dst[f] = p; });
    global_fields(c, l, src_page, n, [&](int f, char *p, size_t len) {
      fab.compute(static_cast<size_t>(c)).memcpy(dst[f], p, len);
    });
  }

  void kv_cow(int slot, int64_t start) {
    if (!kv_shared()) return;
    const int from = static_cast<int>(start / model::KvPages::kPageTokens);
    const auto moved = kvp_.unshare(slot, from);
    if (moved.empty()) return;
    for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait_and_throw();
    for (int c = 0; c < C; ++c)
      for (const auto &[old_p, new_p] : moved)
        for (int l = 0; l < cfg.layers; ++l)
          if (cfg.local[static_cast<size_t>(l)] == 0) copy_global_pages(c, l, old_p, new_p, 1);
    for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait_and_throw();
    kv_upload_glob();
  }

  void ensure_reserved(int slot, int64_t start, int64_t end) {
    if (slot < 0 || slot >= num_slots) fail("ensure_reserved: slot " + std::to_string(slot) + " out of range");
    if (end <= 0) return;
    if (!kv_shared()) {
      if (end > max_ctx) fail("ensure_reserved: end " + std::to_string(end) + " past context " + std::to_string(max_ctx));
      return;
    }
    const int need = model::KvPages::pages_for(end);
    if (kvp_.held_pages(slot) < need) {
      if (!kvp_.reserve(slot, end))
        fail("ensure_reserved: pool out for slot " + std::to_string(slot) + " at " + std::to_string(end) +
             " tokens (free " + std::to_string(kvp_.free_tokens()) + ")");
      kv_upload_glob();
    }
    kv_cow(slot, start);
  }

  void release_slot(int slot) {
    if (!kv_shared() || slot < 0 || slot >= num_slots) return;
    kvp_.release(slot);
    kv_upload_glob();
  }

  template <class Fn>
  void for_each_global_piece(int c, int l, int slot, int n_pages, Fn &&fn) const {
    if (!kv_shared()) return for_each_kv_piece(c, l, slot, n_pages, fn);
    for (int want = 0; want < 4; ++want)
      for (int i = 0; i < n_pages;) {
        const int n = kvp_run(slot, i, n_pages);
        global_fields(c, l, kvp_.page(slot, i), n, [&](int f, char *p, size_t len) { if (f == want) fn(p, len); });
        i += n;
      }
  }
  int kvp_run(int slot, int i, int n_pages) const {
    int n = 1;
    while (i + n < n_pages && kvp_.page(slot, i + n) == kvp_.page(slot, i) + n) ++n;
    return n;
  }

  template <class Fn>
  void for_each_kv_piece(int c, int l, int slot, int n_pages, Fn &&fn) const {
    if (n_pages <= 0) return;
    const CardState &S = cs[static_cast<size_t>(c)];
    const size_t hkv_l = static_cast<size_t>(kv_heads_local());
    const size_t hd = static_cast<size_t>(cfg.head_dim);
    const size_t spg = static_cast<size_t>(S.slot_pages[static_cast<size_t>(l)]);
    const size_t tok_off = static_cast<size_t>(slot) * spg * 64ULL * hkv_l;
    const size_t tok_cnt = static_cast<size_t>(n_pages) * 64ULL * hkv_l;
    if (layer_is_i4(l)) {
      const size_t q_bytes = tok_cnt * (hd / 2);
      const size_t s_bytes = tok_cnt * 2 * sizeof(uint32_t);
      fn(reinterpret_cast<char *>(S.kv_k4[static_cast<size_t>(l)] + tok_off * (hd / 2)), q_bytes);
      fn(reinterpret_cast<char *>(S.kv_v4[static_cast<size_t>(l)] + tok_off * (hd / 2)), q_bytes);
      fn(reinterpret_cast<char *>(S.kv_ks4[static_cast<size_t>(l)] + tok_off * 2), s_bytes);
      fn(reinterpret_cast<char *>(S.kv_vs4[static_cast<size_t>(l)] + tok_off * 2), s_bytes);
    } else if (layer_is_i8(l)) {
      const size_t q_bytes = tok_cnt * hd;
      const size_t s_bytes = tok_cnt * sizeof(float);
      fn(reinterpret_cast<char *>(S.kv_k8[static_cast<size_t>(l)] + tok_off * hd), q_bytes);
      fn(reinterpret_cast<char *>(S.kv_v8[static_cast<size_t>(l)] + tok_off * hd), q_bytes);
      fn(reinterpret_cast<char *>(S.kv_ks[static_cast<size_t>(l)] + tok_off), s_bytes);
      fn(reinterpret_cast<char *>(S.kv_vs[static_cast<size_t>(l)] + tok_off), s_bytes);
    } else {
      const size_t b_bytes = tok_cnt * hd * sizeof(bf16);
      fn(reinterpret_cast<char *>(S.kv_k[static_cast<size_t>(l)] + tok_off * hd), b_bytes);
      fn(reinterpret_cast<char *>(S.kv_v[static_cast<size_t>(l)] + tok_off * hd), b_bytes);
    }
    if (kvqsa && cfg.local[static_cast<size_t>(l)] == 0) {
      const int gi = kvqsa->global_index(l);
      if (gi >= 0) fn(kvqsa->block_keys(c, gi, slot), static_cast<size_t>(n_pages) * MuseKvQsa::kKeyBytesPerPage);
    }
  }

  bool ensure_bounce(int c) {
    CardState &S = cs[static_cast<size_t>(c)];
    if (S.spill_bounce) return true;
    sycl::queue &qc = fab.compute(static_cast<size_t>(c));
    for (size_t sz : {size_t{32ULL << 20}, size_t{8ULL << 20}}) {
      try {
        S.spill_bounce = sycl::malloc_host<char>(sz, qc);
      } catch (...) {
        S.spill_bounce = nullptr;
      }
      if (S.spill_bounce) {
        S.spill_bounce_bytes = sz;
        return true;
      }
    }
    std::fprintf(stderr, "muse: spill failed to allocate pinned host bounce buffer on card %d\n", c);
    return false;
  }

  // Batched parallel DMA using each card's own SYCL-context pinned bounce buffer (zero cross-context aliasing).
  bool dma_spans_parallel(const std::vector<int> &cards_list, const std::vector<std::vector<DevSpan>> &spans_by_idx, bool d2h) {
    const size_t M = cards_list.size();
    if (M == 0) return true;
    for (size_t i = 0; i < M; ++i)
      if (!ensure_bounce(cards_list[i])) return false;
    std::vector<size_t> si(M, 0), off(M, 0);
    struct Pending {
      char *host;
      size_t bounce_off;
      size_t len;
    };
    std::vector<std::vector<Pending>> pend(M);
    std::vector<bool> active(M, false);
    for (;;) {
      bool any = false;
      for (size_t i = 0; i < M; ++i) {
        pend[i].clear();
        active[i] = false;
        const int c = cards_list[i];
        CardState &S = cs[static_cast<size_t>(c)];
        sycl::queue &qc = fab.compute(static_cast<size_t>(c));
        const auto &spv = spans_by_idx[i];
        size_t used = 0;
        while (si[i] < spv.size() && used < S.spill_bounce_bytes) {
          const DevSpan &sp = spv[si[i]];
          if (sp.len == 0) {
            ++si[i];
            off[i] = 0;
            continue;
          }
          const size_t take = std::min(sp.len - off[i], S.spill_bounce_bytes - used);
          if (d2h) {
            qc.memcpy(S.spill_bounce + used, sp.dev + off[i], take);
            pend[i].push_back({sp.host + off[i], used, take});
          } else {
            std::memcpy(S.spill_bounce + used, sp.host + off[i], take);
            qc.memcpy(sp.dev + off[i], S.spill_bounce + used, take);
          }
          used += take;
          off[i] += take;
          active[i] = true;
          any = true;
          if (off[i] == sp.len) {
            ++si[i];
            off[i] = 0;
          }
        }
      }
      if (!any) break;
      for (size_t i = 0; i < M; ++i)
        if (active[i]) fab.compute(static_cast<size_t>(cards_list[i])).wait();
      if (d2h) {
        for (size_t i = 0; i < M; ++i) {
          const char *b = cs[static_cast<size_t>(cards_list[i])].spill_bounce;
          for (const Pending &p : pend[i]) std::memcpy(p.host, b + p.bounce_off, p.len);
        }
      }
    }
    return true;
  }

  size_t spill_snap_bytes_total() const {
    size_t tot = loc_shard_bytes * kv_reps.size();
    for (size_t b : df_card_bytes) tot += b;
    return tot + graft_rec_bytes();
  }
  // The Engram graft's text window of the snapshot, last in the snapshot part of a record (after the drafter's rings).
  size_t graft_rec_bytes() const { return graft ? engram_graft::GraftLayer::kBridgeRecordBytes : 0; }

  size_t spill_payload_bytes_for_pages(int n_glob_pages) const {
    return spill_snap_bytes_total() + static_cast<size_t>(n_glob_pages) * glob_page_shard_bytes * kv_reps.size();
  }

  void collect_loc_spans(int c, int slot, char *host_base, std::vector<DevSpan> &out) const {
    size_t off = 0;
    for (int l = 0; l < cfg.layers; ++l) {
      if (cfg.local[static_cast<size_t>(l)] == 0) continue;
      const int rp = cs[static_cast<size_t>(c)].ring_pages[static_cast<size_t>(l)];
      for_each_kv_piece(c, l, slot, rp, [&](char *dev, size_t len) {
        out.push_back(DevSpan{dev, host_base + off, len});
        off += len;
      });
    }
    if (kvqsa) {
      for (int l = 0; l < cfg.layers; ++l) {
        if (cfg.local[static_cast<size_t>(l)] != 0) continue;
        const int gi = kvqsa->global_index(l);
        if (gi >= 0) {
          out.push_back(DevSpan{kvqsa->raw_ring(c, gi, slot), host_base + off, MuseKvQsa::kRawRingBytesPerLayer});
          off += MuseKvQsa::kRawRingBytesPerLayer;
        }
      }
    }
  }

  void collect_glob_spans(int c, int slot, int n_pages, char *host_base, std::vector<DevSpan> &out) const {
    size_t off = 0;
    for (int l = 0; l < cfg.layers; ++l) {
      if (cfg.local[static_cast<size_t>(l)] != 0) continue;
      for_each_global_piece(c, l, slot, n_pages, [&](char *dev, size_t len) {
        out.push_back(DevSpan{dev, host_base + off, len});
        off += len;
      });
    }
  }

  void collect_df_spans(int c, int slot, char *host_base, std::vector<DevSpan> &out) const {
    if (!dflash) return;
    size_t off = 0;
    for (const auto &[ptr, len] : dflash->ring_pieces(c, slot)) {
      out.push_back(DevSpan{static_cast<char *>(ptr), host_base + off, len});
      off += len;
    }
    if (off != df_card_bytes[static_cast<size_t>(c)]) fail("collect_df_spans: ring_pieces byte total mismatch");
  }

  void init_spill_layout() {
    kv_reps.clear();
    kv_shard_idx.assign(static_cast<size_t>(C), 0);
    std::map<int, int> shard_to_rep;
    for (int c = 0; c < C; ++c) {
      const int sh = kv_shard_of(c);
      auto it = shard_to_rep.find(sh);
      if (it == shard_to_rep.end()) {
        const int idx = static_cast<int>(kv_reps.size());
        kv_reps.push_back(c);
        shard_to_rep[sh] = idx;
        kv_shard_idx[static_cast<size_t>(c)] = idx;
      } else {
        kv_shard_idx[static_cast<size_t>(c)] = it->second;
      }
    }
    loc_shard_bytes = 0;
    glob_page_shard_bytes = 0;
    int loc_rp = 0;
    for (int l = 0; l < cfg.layers; ++l) {
      const size_t bpp = kv_bytes_per_page_layer(l);
      if (cfg.local[static_cast<size_t>(l)] != 0) {
        loc_rp = cs[0].ring_pages[static_cast<size_t>(l)];
        loc_shard_bytes += static_cast<size_t>(loc_rp) * bpp;
      } else {
        glob_page_shard_bytes += bpp + (kvqsa && kvqsa->global_index(l) >= 0 ? MuseKvQsa::kKeyBytesPerPage : 0);
      }
    }
    if (kvqsa) {
      loc_shard_bytes += static_cast<size_t>(kvqsa->n_global()) * MuseKvQsa::kRawRingBytesPerLayer;
    }
    df_card_bytes.assign(static_cast<size_t>(C), 0);
    if (dflash) {
      for (int c = 0; c < C; ++c) df_card_bytes[static_cast<size_t>(c)] = dflash->ring_slot_bytes(c);
    }
    if (!snaps.empty()) {
      for (int c = 0; c < C; ++c) {
        if (loc_shard_bytes + df_card_bytes[static_cast<size_t>(c)] != snap_card_bytes[static_cast<size_t>(c)])
          fail("init_spill_layout: snap_card_bytes mismatch on card " + std::to_string(c));
      }
    }

    uint64_t h = 14695981039346656037ULL;
    auto mix_u64 = [&](uint64_t v) {
      for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xffULL;
        h *= 1099511628211ULL;
      }
    };
    auto mix_str = [&](const std::string &s) {
      mix_u64(s.size());
      for (unsigned char ch : s) {
        h ^= ch;
        h *= 1099511628211ULL;
      }
    };
    mix_str("muse-kvspill-v1");
    mix_u64(model::KvSpill::kLayoutVersion);
    mix_u64(static_cast<uint64_t>(cfg.vocab));
    mix_u64(static_cast<uint64_t>(cfg.layers));
    mix_u64(static_cast<uint64_t>(cfg.hidden));
    mix_u64(static_cast<uint64_t>(cfg.heads));
    mix_u64(static_cast<uint64_t>(cfg.kv_heads));
    mix_u64(static_cast<uint64_t>(cfg.head_dim));
    mix_u64(static_cast<uint64_t>(cfg.sliding_window));
    mix_u64(static_cast<uint64_t>(cfg.n_local));
    mix_u64(static_cast<uint64_t>(cfg.n_global));
    mix_u64(model::muse_kv_spill_code(kv_swa_i8 ? model::HybridKvMode::int4_swa8 : (kv_i4 ? model::HybridKvMode::int4 : (kv_i8 ? model::HybridKvMode::int8 : model::HybridKvMode::bf16))));
    mix_u64(static_cast<uint64_t>(C));
    mix_u64(static_cast<uint64_t>(kv_reps.size()));
    mix_u64(static_cast<uint64_t>(kv_heads_local()));
    mix_u64(static_cast<uint64_t>(loc_rp));
    mix_u64(static_cast<uint64_t>(stats.parameters));
    mix_u64(dflash ? 1ULL : 0ULL);
    if (kv_shared()) mix_u64(0x6b76706f6f6cULL);  // a pool's records hold no global pages; the fixed layout keeps its tag
    if (dflash) {
      mix_u64(static_cast<uint64_t>(dflash->ring_tokens()));
      for (size_t b : df_card_bytes) mix_u64(static_cast<uint64_t>(b));
      mix_str(opts.drafter_dir);
    }
    mix_u64(kvqsa ? 1ULL : 0ULL);
    if (kvqsa) {
      mix_u64(static_cast<uint64_t>(kvqsa->top_k_blocks()));
      mix_str(opts.qsa_model);
      mix_muse_qsa_spill_tag(true, mix_u64);
    }
    mix_str(model_dir);
    uint64_t base_tag = h ? h : 1ULL;
    spill_tag = engram_graft::combine_spill_tag(
        base_tag, opts.engram_graft_sha256, opts.engram_graft_alpha, opts.engram_graft_tau);
    if (spill_tag == 0ULL) spill_tag = 1ULL;
  }

  void reset_slot_transient(int slot) {
    tree_parents_[static_cast<size_t>(slot)].clear();
    if (num_slots == 1) {
      last_pick = -1;
      picks_n = 0;
      verify_slots.clear();
      verify_p0s.clear();
      verify_seg_rows = 0;
      verify_rows = 0;
      verify_is_tree = false;
      logits_on_device = false;
      verify_logits_in_gu = false;
    } else {
      last_pick = -1;
      logits_on_device = false;
      verify_logits_in_gu = false;
    }
  }

  // Oldest first; a KV image and its snapshot (Meta::companion) leave together. keep: the snapshot of the image being written.
  void ram_evict_to_fit(size_t need_bytes, uint64_t keep = 0) {
    auto drop = [&](uint64_t k) {
      auto it = ram_recs.find(k);
      if (it == ram_recs.end()) return;
      ram_bytes -= it->second.data.size();
      ram_recs.erase(it);
      ++ram_evictions;
    };
    for (size_t i = 0; ram_cap > 0 && ram_bytes + need_bytes > ram_cap && i < ram_order.size();) {
      const uint64_t k = ram_order[i];
      if (keep != 0 && k == keep) {
        ++i;
        continue;
      }
      ram_order.erase(ram_order.begin() + static_cast<std::ptrdiff_t>(i));
      const auto it = ram_recs.find(k);
      if (it == ram_recs.end()) continue;
      const uint64_t partner = it->second.meta.companion;
      drop(k);
      if (partner != 0 && partner != keep) drop(partner);
      for (auto r = ram_recs.begin(); r != ram_recs.end();) {
        const uint64_t rk = r->first;
        const bool mine = r->second.meta.companion == k;
        ++r;
        if (mine) drop(rk);
      }
    }
  }

  // A snapshot's bytes of one card, in pinned host memory: the save after a prompt chunk (and a restore) runs at the link's rate, and on the
  // four cards at once; from pageable memory it went through the driver's staging copy (~25 ms per chunk).
  struct PinnedBytes {
    Fabric *f = nullptr;
    uint8_t *p = nullptr;
    size_t n = 0;
    PinnedBytes() = default;
    PinnedBytes(const PinnedBytes &) = delete;
    PinnedBytes &operator=(const PinnedBytes &) = delete;
    PinnedBytes(PinnedBytes &&o) noexcept : f(o.f), p(std::exchange(o.p, nullptr)), n(std::exchange(o.n, 0)) {}
    ~PinnedBytes() { clear(); }
    void clear() {
      if (p) f->release(p);
      p = nullptr, n = 0;
    }
    void resize(Fabric &fab, size_t bytes) {
      clear();
      f = &fab;
      p = static_cast<uint8_t *>(fab.alloc_host(bytes));
      n = bytes;
    }
    uint8_t *data() const { return p; }
    size_t size() const { return n; }
  };
  // Prefix-cache snapshots (host RAM, 0 GPU VRAM): per-card sliding-layer KV rings (+ DFlash-2 context rings).
  struct Snap {
    int64_t pos = 0;
    int slot = -1;
    std::array<PinnedBytes, 4> host;
  };
  std::vector<Snap> snaps;
  std::array<size_t, 4> snap_card_bytes{};

  void copy_rings(int slot, Snap &s, bool save) {
    if (slot < 0 || slot >= num_slots) fail("copy_rings: slot out of range");
    if (dflash) dflash->settle(slot, save ? std::numeric_limits<int64_t>::max() : 0);
    for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait_and_throw();
    const int hkv_l = kv_heads_local();
    for (int c = 0; c < C; ++c) {
      CardState &S = cs[static_cast<size_t>(c)];
      sycl::queue &q = fab.compute(static_cast<size_t>(c));
      uint8_t *h = s.host[static_cast<size_t>(c)].data();
      size_t at = 0;
      auto cp = [&](void *dev, size_t bytes) {
        if (save) q.memcpy(h + at, dev, bytes);
        else q.memcpy(dev, h + at, bytes);
        at += bytes;
      };
      for (int l = 0; l < cfg.layers; ++l) {
        const size_t rp = static_cast<size_t>(S.ring_pages[static_cast<size_t>(l)]);
        if (!rp) continue;
        const size_t p0 = static_cast<size_t>(slot) * static_cast<size_t>(S.slot_pages[static_cast<size_t>(l)]);
        const size_t elem0 = p0 * 64 * static_cast<size_t>(hkv_l) * static_cast<size_t>(cfg.head_dim);
        const size_t sc0 = p0 * 64 * static_cast<size_t>(hkv_l);
        const size_t n = rp * 64 * static_cast<size_t>(hkv_l) * static_cast<size_t>(cfg.head_dim);
        const size_t sn = rp * 64 * static_cast<size_t>(hkv_l);
        if (layer_is_i4(l)) {
          cp(S.kv_k4[static_cast<size_t>(l)] + elem0 / 2, n / 2);
          cp(S.kv_v4[static_cast<size_t>(l)] + elem0 / 2, n / 2);
          cp(S.kv_ks4[static_cast<size_t>(l)] + sc0 * 2, sn * 2 * sizeof(uint32_t));
          cp(S.kv_vs4[static_cast<size_t>(l)] + sc0 * 2, sn * 2 * sizeof(uint32_t));
        } else if (layer_is_i8(l)) {
          cp(S.kv_k8[static_cast<size_t>(l)] + elem0, n);
          cp(S.kv_v8[static_cast<size_t>(l)] + elem0, n);
          cp(S.kv_ks[static_cast<size_t>(l)] + sc0, sn * sizeof(float));
          cp(S.kv_vs[static_cast<size_t>(l)] + sc0, sn * sizeof(float));
        } else {
          cp(S.kv_k[static_cast<size_t>(l)] + elem0, n * sizeof(bf16));
          cp(S.kv_v[static_cast<size_t>(l)] + elem0, n * sizeof(bf16));
        }
      }
      if (kvqsa) {
        for (int l = 0; l < cfg.layers; ++l) {
          if (cfg.local[static_cast<size_t>(l)] != 0) continue;
          const int gi = kvqsa->global_index(l);
          if (gi >= 0) cp(kvqsa->raw_ring(c, gi, slot), MuseKvQsa::kRawRingBytesPerLayer);
        }
      }
      if (dflash) {
        const size_t db = dflash->ring_slot_bytes(c);
        dflash->ring_copy(c, q, slot, h + at, save);
        at += db;
      }
      if (at != snap_card_bytes[static_cast<size_t>(c)]) fail("copy_rings: byte count mismatch");
    }
    for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait_and_throw();
  }

  void copy_global_kv(int dst, int src, int64_t pos_limit) {
    if (dst < 0 || dst >= num_slots || src < 0 || src >= num_slots || dst == src) fail("copy_global_kv: bad slot");
    const int n_pages = static_cast<int>((pos_limit + 63) / 64);
    if (n_pages <= 0) return;
    if (n_pages > kvp_slot_pages_) fail("copy_global_kv: pos exceeds slot_pages");
    for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait_and_throw();
    for (int c = 0; c < C; ++c)
      for (int i = 0; i < n_pages;) {
        const int n = std::min(kvp_run(src, i, n_pages), kvp_run(dst, i, n_pages));
        for (int l = 0; l < cfg.layers; ++l)
          if (cfg.local[static_cast<size_t>(l)] == 0) copy_global_pages(c, l, kvp_.page(src, i), kvp_.page(dst, i), n);
        i += n;
      }
    for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait_and_throw();
  }
  bool debug = std::getenv("XEN_MUSE_DEBUG") != nullptr;
  bool prof = std::getenv("XEN_MUSE_PROF") != nullptr;
  struct ProfAcc {
    double host_wait_ms = 0, embed_ms = 0, rms_ms = 0, prequant_ms = 0, qkvg_ms = 0, qkprep_ms = 0;
    double attn_loc_ms = 0, attn_glob_ms = 0, kvqsa_ms = 0, gate_o_ms = 0, reduce_ms = 0, mlp_gu_ms = 0, swiglu_ms = 0;
    double mlp_dn_ms = 0, post_ms = 0, head_ms = 0, dflash_ms = 0;
    double step_card_ms = 0;
    int steps = 0, rows_sum = 0;
    void print(const char *tag) const {
      if (!steps) return;
      double tot = host_wait_ms + embed_ms + rms_ms + prequant_ms + qkvg_ms + qkprep_ms + attn_loc_ms + attn_glob_ms + kvqsa_ms + gate_o_ms + reduce_ms + mlp_gu_ms + swiglu_ms + mlp_dn_ms + post_ms + head_ms + dflash_ms;
      std::fprintf(stderr,
        "[MUSE_PROF %s] steps=%d avg_rows=%.2f sum_mod=%.3f ms/step | step_card=%.3f ms\n"
        "  host_wait=%.3f embed=%.3f rms=%.3f prequant=%.3f qkvg=%.3f qkprep=%.3f attn_loc(39L)=%.3f attn_glob(13L)=%.3f kvqsa(13L)=%.3f\n"
        "  gate_o=%.3f reduce(104)=%.3f post(104)=%.3f mlp_gu=%.3f swiglu=%.3f mlp_dn=%.3f head=%.3f dflash=%.3f\n",
        tag, steps, double(rows_sum) / steps, tot / steps, step_card_ms / steps,
        host_wait_ms / steps, embed_ms / steps, rms_ms / steps, prequant_ms / steps, qkvg_ms / steps, qkprep_ms / steps,
        attn_loc_ms / steps, attn_glob_ms / steps, kvqsa_ms / steps, gate_o_ms / steps, reduce_ms / steps, post_ms / steps,
        mlp_gu_ms / steps, swiglu_ms / steps, mlp_dn_ms / steps, head_ms / steps, dflash_ms / steps);
    }
  };
  mutable ProfAcc p_dec{}, p_ver{};
  std::array<gpu::KvCompactLayer *, 4> compact_tab{};  // per card: every layer's KV of kv_compact_i4_layers (fixed after load)

  Impl(Fabric &f, const std::string &dir, const EngineOptions &o) : fab(f), opts(o), ck(model::Checkpoint::open(dir, false)), model_dir(dir) {
    cfg = Config::load(dir);
    C = static_cast<int>(fab.size());
    if (C != 1 && C != 2 && C != 4) fail("the engine runs on 1, 2, or 4 cards (TP1/TP2/TP4), fabric has " + std::to_string(C));
    if (cfg.heads % C || (cfg.kv_heads % C && C % cfg.kv_heads) || (cfg.heads / C) % std::max(1, cfg.kv_heads / C))
      fail("the head counts do not split over " + std::to_string(C) + " cards");
    stats.layers = cfg.layers;
    stats.local_layers = cfg.n_local;
    stats.global_layers = cfg.n_global;
    {
      const int64_t H = cfg.hidden, I = cfg.intermediate, QD = int64_t{cfg.heads} * cfg.head_dim, KD = int64_t{cfg.kv_heads} * cfg.head_dim;
      stats.parameters = 2 * int64_t{cfg.vocab} * H + int64_t{cfg.layers} * (3 * QD * H + 2 * KD * H + 3 * I * H) + 4 * int64_t{cfg.layers} * H + H;
    }
    stats.rows_max = 1;
    max_ctx = std::max<int64_t>(2, opts.context);
    if (max_ctx > INT32_MAX - 64) fail("context " + std::to_string(max_ctx) + " exceeds 32-bit position limit");
    step_rows = opts.drafter_dir.empty() ? 16 : step_rows_env();
    if (const char *ce = std::getenv("XEN_MUSE_STEP_COST"); ce && *ce) {
      double a = 0, b = 0;
      if (std::sscanf(ce, "%lf,%lf", &a, &b) == 2 && a > 0 && b >= 0) cost_c0 = a, cost_c1 = b;
    }
    if (const char *we = std::getenv("XEN_MUSE_WIDE_FROM"); we && *we) {
      wide_from = std::atoi(we);
      if (wide_from < 2 || wide_from > 16) fail("XEN_MUSE_WIDE_FROM: 2..16");
    }
    if (const char *ts = std::getenv("XEN_MUSE_TREE_SEQS"); ts && *ts) tree_seqs = std::clamp(std::atoi(ts), 1, 8);
    const int slots_lim = step_rows > 16 ? 16 : 8;
    if (opts.slots < 1 || opts.slots > slots_lim) fail("slots must be in 1.." + std::to_string(slots_lim) + " (got " + std::to_string(opts.slots) + ")");
    num_slots = opts.slots;
    pos.assign(static_cast<size_t>(num_slots), 0);
    tree_parents_.resize(static_cast<size_t>(num_slots));
    if (cfg.head_dim != 128) fail("the attention kernels are built for head_dim 128 (config has " + std::to_string(cfg.head_dim) + ")");
    if (cfg.heads % cfg.kv_heads) fail("num_attention_heads not a multiple of num_key_value_heads");
    if (opts.kv != "bf16" && opts.kv != "int8" && opts.kv != "int4" && opts.kv != "int4-swa8")
      fail("--kv must be bf16, int8, int4, or int4-swa8 (got " + opts.kv + ")");
    kv_i8 = opts.kv == "int8";
    kv_swa_i8 = opts.kv == "int4-swa8";
    kv_i4 = (opts.kv == "int4" || kv_swa_i8);
    {
      const bool kv_host_env = muse_kv_host_env_on(std::getenv("XEN_MUSE_KV_HOST"));
      const bool need_col = opts.force_col_split || kv_i8 || kv_i4 || num_slots > 1 || !opts.drafter_dir.empty() ||
                            !opts.engram_graft_path.empty() || !opts.qsa_model.empty() || kv_host_env;
      const Tp2RowPolicy tp2_pol = resolve_muse_tp2_row_policy(C, need_col, std::getenv("XEN_MUSE_TP2_ROW"));
      row_split = tp2_pol.row_split;
      if (tp2_pol.conflict)
        fail("--kv int8/int4, --slots > 1, --engram-graft, --qsa-model, XEN_MUSE_KV_HOST=1, and the DFlash-2 drafter require TP1 or TP2/TP4 weight split (unset XEN_MUSE_TP2_ROW or set XEN_MUSE_TP2_ROW=0)");
      if (row_split && cfg.heads % 2) fail("TP2 row split needs an even q head count");
      if (C > 1 && !row_split) {
        const int hkv_l = kv_heads_local();
        if (cfg.vocab % C || (cfg.vocab / C) % 16 || cfg.intermediate % 256 ||
            ((cfg.heads * cfg.head_dim) / C) % 256 || (hkv_l * cfg.head_dim) % 16)
          fail("TP" + std::to_string(C) + " weight split needs vocab, QD/C, and intermediate aligned on 16/256 boundaries");
        const int ng_I = cfg.intermediate / 256;
        int off = 0;
        for (int c = 0; c < C; ++c) {
          const int gc = ng_I / C + (c < (ng_I % C) ? 1 : 0);
          if (gc < 1) fail("TP" + std::to_string(C) + " intermediate too small for 256-aligned sharding");
          mlp_il[static_cast<size_t>(c)] = gc * 256;
          mlp_i_off[static_cast<size_t>(c)] = off;
          off += gc * 256;
        }
        if (off != cfg.intermediate) fail("internal error: MLP shard sum mismatch");
      } else {
        for (int c = 0; c < C; ++c) {
          mlp_il[static_cast<size_t>(c)] = cfg.intermediate;
          mlp_i_off[static_cast<size_t>(c)] = 0;
        }
      }
      mlp_il_max = mlp_il[0];
      mlp_il_min = mlp_il[0];
      for (int c = 1; c < C; ++c) {
        mlp_il_max = std::max(mlp_il_max, mlp_il[static_cast<size_t>(c)]);
        mlp_il_min = std::min(mlp_il_min, mlp_il[static_cast<size_t>(c)]);
      }
      rows_max = std::max({1, std::min(4096, opts.prefill_chunk), num_slots, opts.drafter_dir.empty() ? 1 : step_rows});
      stats.rows_max = rows_max;
      {
        const char *pe = std::getenv("XEN_MUSE_PARTS");
        part_env = pe && std::atoi(pe) > 0 && C == 4 && !row_split;
      }
      if (C > 1 || num_slots > 1) {
        bool all_peer = (C > 1);
        for (int i = 0; i < C && all_peer; ++i)
          for (int j = i + 1; j < C && all_peer; ++j) all_peer = fab.direct_peer(static_cast<size_t>(i), static_cast<size_t>(j));
        std::fprintf(stderr, "muse: TP%d slots=%d context=%lld kv=%s row_split=%d host_staged=%d direct_peer=%d pair_peer=%d\n",
                     C, num_slots, static_cast<long long>(max_ctx), opts.kv.c_str(), static_cast<int>(row_split),
                     static_cast<int>(fab.host_staged()), static_cast<int>(all_peer), static_cast<int>(fab.pair_direct_peer()));
        std::fflush(stderr);
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    load();
    load_drafter();
    copy_max_rows = 16;
    if (opts.copy_lookup && dflash && !row_split) {
      int want = 96;
      if (const char *e = std::getenv("XEN_MUSE_COPY_MAX_ROWS"); e && *e) want = std::clamp(std::atoi(e), 16, 128);
      const int Il = mlp_il_min;
      const int Vl = cfg.vocab / C;
      const int gu_cap = static_cast<int>((static_cast<int64_t>(rows_max) * 2 * Il) / Vl);
      const int cap = std::min({want, rows_max, gu_cap, core::Event::kMaxTokens});
      copy_max_rows = cap > 16 ? cap : 16;  // >16 only when gu_f holds >= copy_max_rows * Vl floats
      std::fprintf(stderr, "muse: context copy lookup enabled (copy_max_rows=%d, gu_cap=%d, zero-VRAM gu_f logit alias)\n",
                   copy_max_rows, gu_cap);
    }
    stats.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // The ct_zp g32 zero-point W4A8 prefill body is opt-in (XEN_MUSE_W4A8=1; ~2x slower than W4A16). The QAT g256 body
    // (prefill rows > 32) only needs the A8 scratch, on every card.
    {
      const char *e = std::getenv("XEN_MUSE_W4A8");
      const bool a8 = e && std::string(e) == "1";
      kernels::w4a16_pf_set_a8(a8);
      if (const char *sh = std::getenv("XEN_MUSE_A8_SHAPE")) kernels::w4a16_pf_set_a8_shape(std::atoi(sh));  // bench: 0..3
      if (a8 || (qat_on && !qat_onednn))
        for (int c = 0; c < C; ++c)
          kernels::w4a16_pf_a8_reserve(fab.compute(static_cast<size_t>(c)), rows_max, std::max({cfg.hidden, cfg.heads * cfg.head_dim, cfg.intermediate}));
    }
    {
      const char *he = std::getenv("XEN_MUSE_KV_HOST");
      kv_host_global = (he && std::string(he) == "1" && !row_split);
      kv_pf_stage = muse_pf_kv_stage_on(std::getenv("XEN_MUSE_PF_KV_STAGE"), kv_host_global, kv_i8, row_split);
    }
    kv_alloc();
    scratch_alloc();
    if (!opts.qsa_model.empty()) {
      const char *me = std::getenv("XEN_MUSE_QSA_MIN_POS");
      const int64_t min_sp = (me && me[0] != '\0') ? std::atoll(me) : 4096;
      kvqsa = MuseKvQsa::load(opts.qsa_model, cfg, fab, max_ctx, num_slots, rows_max, opts.qsa_topk, min_sp);
      if (!opts.quiet) {
        std::fprintf(stderr, "muse: KVQSA active (%d global NoPE layers, top_k=%d blocks, sink_pages=%d, recent_pages=%d, min_pos=%lld, %.1f MiB/card, global_kv=%s, file=%s)\n",
                     kvqsa->n_global(), kvqsa->top_k_blocks(), kvqsa->sink_pages(), kvqsa->recent_pages(),
                     static_cast<long long>(kvqsa->min_sparse_pos()),
                     static_cast<double>(kvqsa->vram_bytes_per_card()) / 1048576.0,
                     kv_host_global ? "host-RAM" : "GPU-VRAM", opts.qsa_model.c_str());
      }
    } else if (kv_host_global && !opts.quiet) {
      std::fprintf(stderr, "muse: global KV allocated in USM host-RAM (XEN_MUSE_KV_HOST=1, dense attention)\n");
      const std::string tip = muse_kv_host_tip(kv_host_global, !opts.qsa_model.empty());
      if (!tip.empty()) std::fprintf(stderr, "%s\n", tip.c_str());
    }
    if (!row_split) {
      const int hkv_l = kv_heads_local();
      for (int c = 0; c < C; ++c) {
        const CardState &S = cs[static_cast<size_t>(c)];
        size_t b = 0;
        for (int l = 0; l < cfg.layers; ++l) {
          const size_t rp = static_cast<size_t>(S.ring_pages[static_cast<size_t>(l)]);
          if (!rp) continue;
          const size_t n = rp * 64 * static_cast<size_t>(hkv_l) * static_cast<size_t>(cfg.head_dim);
          const size_t sn = rp * 64 * static_cast<size_t>(hkv_l);
          if (layer_is_i4(l)) b += n + sn * 4 * sizeof(uint32_t);
          else if (layer_is_i8(l)) b += 2 * n + 2 * sn * sizeof(float);
          else b += 2 * n * sizeof(bf16);
        }
        if (kvqsa) b += static_cast<size_t>(kvqsa->n_global()) * MuseKvQsa::kRawRingBytesPerLayer;
        if (dflash) b += dflash->ring_slot_bytes(c);
        snap_card_bytes[static_cast<size_t>(c)] = b;
      }
      if (opts.snapshots > 0) snaps.resize(static_cast<size_t>(opts.snapshots));
    }
    if (C > 1) wire_init();
    if (C == 2 || C == 4) lane_init();
    for (int c = 0; c < C; ++c) {
      kernels::w4_set_device_integrated(fab.compute(static_cast<size_t>(c)).get_device(),
                                        arch::card_integrated(fab.ze_device(static_cast<size_t>(c))));
      if (cs[static_cast<size_t>(c)].head.w) kernels::w4_set_cached(cs[static_cast<size_t>(c)].head.w);
    }
    if (!row_split) {
      cands = std::make_unique<arch::HeadCands>(fab, cfg.vocab / C, head_rows);
      if (const char *gs = std::getenv("XEN_GPU_SAMPLE"); !gs || std::string(gs) != "0") {
        gpu_sampler = std::make_unique<arch::TpGpuSampler>();
        std::vector<sycl::queue *> qs;
        for (int c = 0; c < C; ++c) qs.push_back(&fab.compute(static_cast<size_t>(c)));
        gpu_sampler->init(qs, std::min(head_rows, arch::TpGpuSampler::kMaxRows));
      }
    }
    {
      const char *ge = std::getenv("XEN_MUSE_GRAPHS");
      graphs_on = !ge || std::string(ge) != "0";
    }
    if (qat_on && qat_onednn && !std::getenv("XEN_MUSE_NO_WARMUP") && cfg.layers > 0) {
      const int m_warm = row_split ? ((rows_max + 1) / 2) : rows_max;
      auto warm_m = [&](int c, int m) {
        if (m <= 0) return;
        CardState &S = cs[static_cast<size_t>(c)];
        LayerW &w = S.layers[0];
        sycl::queue &q = fab.compute(static_cast<size_t>(c));
        const int D = cfg.hidden, QD = cfg.heads * cfg.head_dim;
        const int QDl = row_split ? QD : QD / C, KVDl = kv_heads_local() * cfg.head_dim, Il = mlp_il[static_cast<size_t>(c)];
        const int QKVGl = 2 * QDl + 2 * KVDl;
        if (w.qkvg4.corr) {
          q.memset(S.xn, 0, static_cast<size_t>(m) * D * sizeof(bf16));
          qat_prequant(c, S.xn, m, D);
          kernels::onednn_qat_g256_gemm(q, gemm_rows(m), w.qkvg4.n, w.qkvg4.k, S.qat_aq, S.qat_sa, S.qat_rs, w.qkvg4.w, w.qkvg4.s, w.qkvg4.corr, S.qkvg_f, QKVGl);
        } else {
          if (w.q4.corr) {
            q.memset(S.xn, 0, static_cast<size_t>(m) * D * sizeof(bf16));
            qat_prequant(c, S.xn, m, D);
            kernels::onednn_qat_g256_gemm(q, m, w.q4.n, w.q4.k, S.qat_aq, S.qat_sa, S.qat_rs, w.q4.w, w.q4.s, w.q4.corr, S.q_f, QDl);
          }
          if (w.k4.corr && w.k4.k == D) {
            kernels::onednn_qat_g256_gemm(q, m, w.k4.n, w.k4.k, S.qat_aq, S.qat_sa, S.qat_rs, w.k4.w, w.k4.s, w.k4.corr, S.k_f, KVDl);
          }
        }
        if (w.mlp_gu4.corr && w.mlp_gu4.k == D) {
          kernels::onednn_qat_g256_gemm(q, gemm_rows(m), w.mlp_gu4.n, w.mlp_gu4.k, S.qat_aq, S.qat_sa, S.qat_rs, w.mlp_gu4.w, w.mlp_gu4.s, w.mlp_gu4.corr, S.gu_f, 2 * Il);
        }
        if (S.head4.corr && S.head4.k == D && m <= head_rows) {
          kernels::onednn_qat_g256_gemm(q, m, S.head4.n, S.head4.k, S.qat_aq, S.qat_sa, S.qat_rs, S.head4.w, S.head4.s, S.head4.corr, S.logits_d, S.head4.n);
        }
        if (w.o4.corr) {
          q.memset(S.attn_b, 0, static_cast<size_t>(m) * QDl * sizeof(bf16));
          qat_prequant(c, S.attn_b, m, QDl);
          kernels::onednn_qat_g256_gemm(q, gemm_rows(m), w.o4.n, w.o4.k, S.qat_aq, S.qat_sa, S.qat_rs, w.o4.w, w.o4.s, w.o4.corr, S.o_f, D);
        }
        if (w.down4.corr) {
          q.memset(S.ffn_b, 0, static_cast<size_t>(m) * Il * sizeof(bf16));
          qat_prequant(c, S.ffn_b, m, Il);
          kernels::onednn_qat_g256_gemm(q, gemm_rows(m), w.down4.n, w.down4.k, S.qat_aq, S.qat_sa, S.qat_rs, w.down4.w, w.down4.s, w.down4.corr, S.o_f, D);
        }
        q.wait();
      };
      // The wave prefill's own GEMMs (XEN_MUSE_PF_BF16: bf16 out, other oneDNN kernels) at every row count its lanes run.
      std::set<int> lane_rows;
      if (pf_b16() && parts_or_wave_possible())
        for (int rows = 256; rows <= rows_max; ++rows) {
          const std::vector<int> cut = wave_cuts(rows);
          for (size_t i = 0; i + 1 < cut.size(); ++i) lane_rows.insert(gemm_rows(cut[i + 1] - cut[i], cut[i]));
        }
      if (lane_rows.size() > 64) lane_rows.clear();  // no row grid: a kernel per row count, built when it comes
      auto warm_b16 = [&](int c) {
        CardState &S = cs[static_cast<size_t>(c)];
        const LayerW &w = S.layers[0];
        sycl::queue &q = fab.compute(static_cast<size_t>(c));
        const int QKVGl = 2 * (cfg.heads * cfg.head_dim / C) + 2 * kv_heads_local() * cfg.head_dim;
        const int m = *lane_rows.rbegin();
        q.memset(S.xn, 0, static_cast<size_t>(m) * cfg.hidden * sizeof(bf16));
        auto one = [&](const QatMat &x, float *out, int ld) {
          q.memset(S.qat_aq, 0, static_cast<size_t>(m) * x.k);
          q.memset(S.qat_sa, 0, static_cast<size_t>(m) * (x.k / 256) * sizeof(float));
          q.memset(S.qat_rs, 0, static_cast<size_t>(m) * ((x.k / 256 + 15) & ~15) * sizeof(bf16));
          for (int r : lane_rows) kernels::onednn_qat_g256_gemm_b16(q, r, x.n, x.k, S.qat_aq, S.qat_sa, S.qat_rs, x.w, x.s, x.corr, reinterpret_cast<bf16 *>(out), ld);
        };
        one(w.qkvg4, S.qkvg_f, QKVGl);
        one(w.mlp_gu4, S.gu_f, 2 * mlp_il[static_cast<size_t>(c)]);
        one(w.o4, S.o_f, cfg.hidden);
        one(w.down4, S.o_f, cfg.hidden);
        q.wait();
      };
      for (int c = 0; c < C; ++c) {
        if (!lane_rows.empty()) warm_b16(c);
        if (qat_full || m_warm > 32) warm_m(c, m_warm);
        if (gemm_grid() && C == 4)
          for (int wm = kGemmGrid; wm <= std::min(m_warm - 1, lane_rows.empty() ? 512 : 256); wm += kGemmGrid) warm_m(c, wm);  // the prompt lanes' sizes (bf16 lanes: the calls under 256 rows)
        if (qat_full) {
          const int w_max = std::min(m_warm, (dflash && num_slots > 1) ? step_rows : num_slots);
          for (int wm = 1; wm <= w_max; ++wm) warm_m(c, wm);
          if (dflash && num_slots == 1) {
            if (m_warm >= 8) warm_m(c, 8);
            if (m_warm >= 16) warm_m(c, 16);
          }
          if (dflash && wide_tree_rows > 16 && m_warm >= wide_tree_rows) warm_m(c, wide_tree_rows);
        }
      }
    }
    stats.kv_bytes = 0;
    const auto &pg = cs[0].kv_pages;
    const int hkv_stats = kv_heads_local();
    for (size_t l = 0; l < pg.size(); ++l) {
      const int64_t n = static_cast<int64_t>(pg[l]) * 64 * hkv_stats * cfg.head_dim;
      if (layer_is_i4(static_cast<int>(l)))
        stats.kv_bytes += (n + static_cast<int64_t>(pg[l]) * 64 * hkv_stats * 8 * 2) * C;
      else if (layer_is_i8(static_cast<int>(l)))
        stats.kv_bytes += (n * 2 + static_cast<int64_t>(pg[l]) * 64 * hkv_stats * 4 * 2) * C;
      else
        stats.kv_bytes += n * 2 * 2 * C;
    }
    stats.drafter_bytes = 0;
    if (dflash) for (int c = 0; c < C; ++c) stats.drafter_bytes += static_cast<int64_t>(dflash->card_bytes(static_cast<size_t>(c)));
    init_spill_layout();
  }

  ~Impl() {
    step_graphs.clear();
    gpu_sampler.reset();
    kvqsa.reset();
    for (int c = 0; c < static_cast<int>(cs.size()); ++c) {
      sycl::queue &qc = fab.compute(static_cast<size_t>(c));
      try { qc.wait(); } catch (...) {}
      auto &S = cs[static_cast<size_t>(c)];
      if (S.head.w) kernels::w4_clear_cached(S.head.w);
      for (void *p : {static_cast<void *>(S.ids_h), static_cast<void *>(S.pos_h), static_cast<void *>(S.tree_rec_h),
                      static_cast<void *>(S.tree_depths_h), static_cast<void *>(S.tree_ancm_h), static_cast<void *>(S.path_h),
                      static_cast<void *>(S.seg_rec_h), static_cast<void *>(S.row_slots_h),
                      static_cast<void *>(S.row_pos_h), static_cast<void *>(S.row_rope_pos_h),
                      static_cast<void *>(S.picks_h), static_cast<void *>(S.vals_h), static_cast<void *>(S.err_h),
                      static_cast<void *>(S.spill_bounce)})
        if (p) sycl::free(p, qc);
      S.spill_bounce = nullptr;
      S.spill_bounce_bytes = 0;
    }
    for (const auto &hp : host_kv_ptrs) {
      if (hp.second && hp.first >= 0 && hp.first < static_cast<int>(cs.size()))
        sycl::free(hp.second, fab.compute(static_cast<size_t>(hp.first)));
    }
    host_kv_ptrs.clear();
  }

  template <class T>
  T *alloc(int c, size_t n) {
    return static_cast<T *>(fab.alloc(static_cast<size_t>(c), std::max<size_t>(n * sizeof(T), 4096)));
  }
  template <class T>
  T *alloc_kv(int c, size_t n, bool host_mem) {
    if (!host_mem) return alloc<T>(c, n);
    T *p = sycl::malloc_host<T>(std::max<size_t>(n, 1), fab.compute(static_cast<size_t>(c)));
    if (!p) fail("kv_alloc: sycl::malloc_host failed for global KV");
    host_kv_ptrs.emplace_back(c, p);
    return p;
  }
  W4E w4_of(int c, const char *key) const {
    const auto &dt = dense->at(c, key);
    const load::W4Weights w = dt.w4();
    W4E e;
    e.w = w.w;
    e.scales = w.scales;
    e.zeros = w.zeros;
    e.n = w.n;
    e.k = w.k;
    return e;
  }
  const bf16 *raw_of(int c, const char *key) const { return reinterpret_cast<const bf16 *>(dense->at(c, key).ptr); }

  void load() {
    const auto mc = model::ModelConfig::load(ck.dir());
    const auto arch = model::open_arch(mc);
    if (arch->id() != "muse") fail("the checkpoint is arch " + std::string(arch->id()) + ", not muse");
    dense = std::make_unique<load::DenseStore>(fab);
    mix_on = ck.find("model.language_model.embed_tokens.qblocks") != nullptr ||
             ck.find("lm_head.qblocks") != nullptr ||
             (cfg.layers > 0 && ck.find("model.language_model.layers.0.self_attn.q_proj.qblocks") != nullptr);
    if (mix_on && C > 1 && !row_split)
      fail("kind=mix packs on TP2/TP4 require TP2 row_split (not supported on TP4 or TP2 weight split)");
    std::string qdir = ck.dir() + "/qat";
    {
      const QatPolicy qp = resolve_muse_qat_policy(
          ck.dir(), mix_on,
          std::getenv("XEN_MUSE_QAT_DIR"), std::getenv("XEN_MUSE_QAT"),
          std::getenv("XEN_MUSE_QAT_FULL"), std::getenv("XEN_MUSE_QAT_ONEDNN"),
          std::getenv("XEN_MUSE_QAT_HEAD"));
      if (qp.qat_on) {
        qdir = qp.qdir;
        qat_on = qp.qat_on;
        qat_full = qp.qat_full;
        qat_onednn = qp.qat_onednn;
        qat_head = qp.qat_head;
        if (!opts.quiet) {
          std::fprintf(stderr, "muse: QAT g256 pack active (%s, full=%d, head=%d, onednn=%d; set XEN_MUSE_QAT=0 to disable)\n",
                       qdir.c_str(), static_cast<int>(qat_full), static_cast<int>(qat_head), static_cast<int>(qat_onednn));
        }
      }
    }
    if (C == 4 && (!qat_full || !qat_onednn))
      fail("Muse TP4 requires XEN_MUSE_QAT_FULL=1 with oneDNN QAT g256 pack (leave XEN_MUSE_QAT_ONEDNN unset or 1)");
    model::DeployParams dp;
    dp.cards = C;
    dp.kv_bytes = (kv_i8 || kv_i4) ? 1 : 2;
    dp.kv_v4 = kv_i4;
    dp.kv_swa_i8 = kv_swa_i8;
    dp.seqs = num_slots;
    dp.force_col_split = !row_split;
    auto plan = arch->dense_plan(ck, dp);
    if (qat_full) {
      std::vector<model::DenseSpec> keep;
      for (auto &sp : plan)
        if (sp.store != model::DenseSpec::Store::w4 || sp.key == "embed" || sp.key == "lm_head") keep.push_back(std::move(sp));
      plan.swap(keep);
    }
    if (std::getenv("XEN_MUSE_QAT_DEBUG")) {
      std::fprintf(stderr, "engine: dense load start (plan %zu, qat_full=%d, C=%d)\n", plan.size(), static_cast<int>(qat_full), C);
      std::fflush(stderr);
    }
    dense->load(ck, plan, opts.threads);
    if (std::getenv("XEN_MUSE_QAT_DEBUG")) {
      const auto &ds = dense->stats();
      std::fprintf(stderr, "engine: dense load done (card_alloc");
      for (size_t i = 0; i < ds.card_alloc.size(); ++i) std::fprintf(stderr, " %zu: %.2f GB", i, static_cast<double>(ds.card_alloc[i]) / 1e9);
      std::fprintf(stderr, ")\n");
      std::fflush(stderr);
    }
    auto has_w4 = [&](const std::string &mod) { return ck.find(mod + ".weight_packed") != nullptr; };
    cs.resize(static_cast<size_t>(C));
    for (int c = 0; c < C; ++c) {
      CardState &S = cs[static_cast<size_t>(c)];
      if (has_w4("model.language_model.embed_tokens")) S.embed = w4_of(c, "embed");
      if (has_w4("lm_head")) S.head = w4_of(c, "lm_head");
      S.final_norm = raw_of(c, "final_norm");
      S.layers.resize(static_cast<size_t>(cfg.layers));
      for (int l = 0; l < cfg.layers; ++l) {
        const std::string P = "l" + std::to_string(l) + ".";
        const std::string LP = "model.language_model.layers." + std::to_string(l) + ".";
        LayerW &w = S.layers[static_cast<size_t>(l)];
        if (!qat_full) {
          if (has_w4(LP + "self_attn.q_proj")) w.q = w4_of(c, (P + "q").c_str());
          if (has_w4(LP + "self_attn.k_proj")) w.k = w4_of(c, (P + "k").c_str());
          if (has_w4(LP + "self_attn.v_proj")) w.v = w4_of(c, (P + "v").c_str());
          if (has_w4(LP + "self_attn.gate_proj")) w.gate = w4_of(c, (P + "gate").c_str());
          if (has_w4(LP + "self_attn.o_proj")) w.o = w4_of(c, (P + "o").c_str());
          if (has_w4(LP + "mlp.gate_proj")) w.mlp_gu = w4_of(c, (P + "mlp_gu").c_str());
          if (has_w4(LP + "mlp.down_proj")) w.mlp_down = w4_of(c, (P + "mlp_down").c_str());
        }
        w.in_norm = raw_of(c, (P + "in").c_str());
        w.post_attn = raw_of(c, (P + "post_attn").c_str());
        w.pre_ffn = raw_of(c, (P + "pre_ffn").c_str());
        w.post_ffn = raw_of(c, (P + "post_ffn").c_str());
      }
      std::vector<float> inv(static_cast<size_t>(cfg.head_dim / 2));
      for (int j = 0; j < cfg.head_dim / 2; ++j)
        inv[static_cast<size_t>(j)] = 1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * j) / static_cast<float>(cfg.head_dim));
      S.inv_freq = alloc<float>(c, inv.size());
      fab.compute(static_cast<size_t>(c)).memcpy(S.inv_freq, inv.data(), inv.size() * sizeof(float));
      fab.compute(static_cast<size_t>(c)).wait();
    }
    if (mix_on) {
      load_mix();
    }
    if (qat_on) {
      load_qat(qdir);
      std::fprintf(stderr, "muse: qat g256 matrices loaded from %s (%s, onednn=%d, %s)\n", qdir.c_str(),
                   qat_full ? "prefill + decode" : "prefill rows > 32", static_cast<int>(qat_onednn),
                   row_split ? "TP2 row" : (C == 4 ? "TP4 col" : (C == 2 ? "TP2 col" : "TP1")));
    }
  }

  void load_mix() {
    const int D = cfg.hidden, QD = cfg.heads * cfg.head_dim, KVD = cfg.kv_heads * cfg.head_dim, I = cfg.intermediate, V = cfg.vocab;
    model::BufferPool pool;
    model::BulkOptions bopt;
    bopt.threads = std::max(1, std::min(opts.threads, 16));
    auto upload_single = [&](const std::string &mod, int want_n, int want_k, auto setter) {
      const model::TensorInfo *ti = ck.find(mod + ".qblocks");
      if (!ti) return;
      if (ti->dtype != model::DType::u8 || ti->shape.size() != 2 || ti->dim(0) != want_n)
        fail("mix tensor " + ti->name + " has unexpected shape/dtype");
      const size_t rb = static_cast<size_t>(ti->dim(1));
      const mix::MixFmt fmt = mix::fmt_from_row_bytes(want_k, rb);
      const auto buf = model::bulk_read(ck, {ti}, pool.options(bopt));
      const uint8_t *src = buf.data(*ti);
      std::vector<uint8_t> repacked;
      if (fmt == mix::MixFmt::q8_0) {
        repacked.resize(static_cast<size_t>(want_n) * rb);
        mix::q8_repack_host(src, want_n, want_k, repacked.data());
        src = repacked.data();
      }
      const size_t bytes = static_cast<size_t>(want_n) * rb;
      for (int c = 0; c < C; ++c) {
        uint8_t *dev = alloc<uint8_t>(c, bytes);
        fab.compute(static_cast<size_t>(c)).memcpy(dev, src, bytes).wait();
        setter(c, mix::MixMat{fmt, dev, want_n, want_k, rb});
      }
    };
    upload_single("model.language_model.embed_tokens", V, D, [&](int c, mix::MixMat m) { cs[static_cast<size_t>(c)].embed_m = m; });
    upload_single("lm_head", V, D, [&](int c, mix::MixMat m) { cs[static_cast<size_t>(c)].head_m = m; });
    for (int l = 0; l < cfg.layers; ++l) {
      const std::string LP = "model.language_model.layers." + std::to_string(l) + ".";
      struct Slot { const char *sub; int n; int k; mix::MixMat LayerW::*ptr; };
      const Slot slots[] = {
          {"self_attn.q_proj", QD, D, &LayerW::q_m},
          {"self_attn.k_proj", KVD, D, &LayerW::k_m},
          {"self_attn.v_proj", KVD, D, &LayerW::v_m},
          {"self_attn.gate_proj", QD, D, &LayerW::gate_m},
          {"self_attn.o_proj", D, QD, &LayerW::o_m},
          {"mlp.down_proj", D, I, &LayerW::mlp_down_m},
      };
      std::vector<const model::TensorInfo *> batch;
      for (const auto &sl : slots)
        if (const auto *ti = ck.find(LP + sl.sub + ".qblocks")) batch.push_back(ti);
      const auto *tg = ck.find(LP + "mlp.gate_proj.qblocks");
      const auto *tu = ck.find(LP + "mlp.up_proj.qblocks");
      if ((tg != nullptr) != (tu != nullptr)) fail("mix layer " + std::to_string(l) + ": gate/up format mismatch");
      if (tg) { batch.push_back(tg); batch.push_back(tu); }
      if (batch.empty()) continue;
      const auto buf = model::bulk_read(ck, batch, pool.options(bopt));
      auto push_mat = [&](const model::TensorInfo *ti, int want_n, int want_k, mix::MixMat LayerW::*member) {
        if (!ti) return;
        if (ti->dtype != model::DType::u8 || ti->shape.size() != 2 || ti->dim(0) != want_n)
          fail("mix tensor " + ti->name + " has unexpected shape/dtype");
        const size_t rb = static_cast<size_t>(ti->dim(1));
        const mix::MixFmt fmt = mix::fmt_from_row_bytes(want_k, rb);
        const uint8_t *src = buf.data(*ti);
        std::vector<uint8_t> repacked;
        if (fmt == mix::MixFmt::q8_0) {
          repacked.resize(static_cast<size_t>(want_n) * rb);
          mix::q8_repack_host(src, want_n, want_k, repacked.data());
          src = repacked.data();
        }
        const size_t bytes = static_cast<size_t>(want_n) * rb;
        for (int c = 0; c < C; ++c) {
          uint8_t *dev = alloc<uint8_t>(c, bytes);
          fab.compute(static_cast<size_t>(c)).memcpy(dev, src, bytes).wait();
          cs[static_cast<size_t>(c)].layers[static_cast<size_t>(l)].*member = mix::MixMat{fmt, dev, want_n, want_k, rb};
        }
      };
      for (const auto &sl : slots) push_mat(ck.find(LP + sl.sub + ".qblocks"), sl.n, sl.k, sl.ptr);
      if (tg && tu) {
        if (tg->dtype != model::DType::u8 || tu->dtype != model::DType::u8 || tg->dim(0) != I || tu->dim(0) != I || tg->dim(1) != tu->dim(1))
          fail("mix layer " + std::to_string(l) + ": invalid mlp gate/up qblocks");
        const size_t rb = static_cast<size_t>(tg->dim(1));
        const mix::MixFmt fmt = mix::fmt_from_row_bytes(D, rb);
        const size_t half_b = static_cast<size_t>(I) * rb;
        std::vector<uint8_t> combined(2 * half_b);
        if (fmt == mix::MixFmt::q8_0) {
          mix::q8_repack_host(buf.data(*tg), I, D, combined.data());
          mix::q8_repack_host(buf.data(*tu), I, D, combined.data() + half_b);
        } else {
          std::memcpy(combined.data(), buf.data(*tg), half_b);
          std::memcpy(combined.data() + half_b, buf.data(*tu), half_b);
        }
        for (int c = 0; c < C; ++c) {
          uint8_t *dev = alloc<uint8_t>(c, 2 * half_b);
          fab.compute(static_cast<size_t>(c)).memcpy(dev, combined.data(), 2 * half_b).wait();
          cs[static_cast<size_t>(c)].layers[static_cast<size_t>(l)].mlp_gu_m = mix::MixMat{fmt, dev, 2 * I, D, rb};
        }
      }
    }
    const auto &L0 = cs[0].layers[0];
    std::fprintf(stderr, "muse: kind=mix pack loaded (embed=%s head=%s attn_q=%s mlp_gu=%s mlp_down=%s, TP%d)\n",
                 cs[0].embed_m.valid() ? mix::fmt_name(cs[0].embed_m.fmt) : "W4",
                 cs[0].head_m.valid() ? mix::fmt_name(cs[0].head_m.fmt) : "W4",
                 L0.q_m.valid() ? mix::fmt_name(L0.q_m.fmt) : "W4",
                 L0.mlp_gu_m.valid() ? mix::fmt_name(L0.mlp_gu_m.fmt) : "W4",
                 L0.mlp_down_m.valid() ? mix::fmt_name(L0.mlp_down_m.fmt) : "W4", C);
    std::fflush(stderr);
  }

  // The QAT g256 pack: per layer, 7 matrices in the file in order q, k, v, gate(self_attn), o, mlp_gu([gate|up]), mlp_down;
  // each the engine's W4 blocks U8 [k/128][n/16][1024] then fp16 scales [k/256][n] then fp16 offsets [k/256][n].
  // TP2: q/k/v/gate/gu are column slices (the blocks' tiles stay the full matrix's; the scales/offsets' [k/256][n] are
  // sliced to this card's columns), o/down are k slices (contiguous blocks / scale rows -> their own device buffers).
  // Host -> device through the L0 copy queue (64 MiB chunks, as DenseStore): a large sycl::queue::memcpy of a host pointer
  // failed with UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY at ~2 GB used in this process.
  void load_qat(const std::string &dir) {
    // Host -> device through the L0 copy queue (64 MiB chunks, as DenseStore): a large sycl::queue::memcpy of a host
    // pointer failed with UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY at ~2 GB used in this process.
    auto upload = [&](int c, void *dst, const void *src, size_t bytes) {
      std::vector<l0::Queue::CopyOp> ops;
      for (size_t off = 0; off < bytes; off += (64ull << 20))
        ops.push_back({static_cast<uint8_t *>(dst) + off, static_cast<const uint8_t *>(src) + off, std::min<size_t>(64ull << 20, bytes - off)});
      fab.copy(static_cast<size_t>(c)).copy_batch(ops, true);
    };
    const int D = cfg.hidden, I = cfg.intermediate, QD = cfg.heads * cfg.head_dim, KVD = cfg.kv_heads * cfg.head_dim;
    const int fn[7] = {QD, KVD, KVD, QD, D, 2 * I, D};
    const int fk[7] = {D, D, D, D, QD, D, I};
    size_t max_nb = static_cast<size_t>(2 * QD + 2 * KVD) * D / 2;
    size_t max_nsb = static_cast<size_t>(D / 256) * (2 * QD + 2 * KVD) * 2;
    for (int mi = 0; mi < 7; ++mi) {
      max_nb = std::max(max_nb, static_cast<size_t>(fn[mi]) * fk[mi] / 2);
      max_nsb = std::max(max_nsb, static_cast<size_t>(fk[mi] / 256) * fn[mi] * 2);
    }
    std::vector<uint8_t *> tmp_w(static_cast<size_t>(C), nullptr);
    std::vector<sycl::half *> tmp_o(static_cast<size_t>(C), nullptr);
    if (qat_onednn) {
      for (int c = 0; c < C; ++c) {
        sycl::queue &qc = fab.compute(static_cast<size_t>(c));
        tmp_w[static_cast<size_t>(c)] = sycl::malloc_device<uint8_t>(max_nb, qc);
        tmp_o[static_cast<size_t>(c)] = sycl::malloc_device<sycl::half>(max_nsb / 2, qc);
        if (!tmp_w[static_cast<size_t>(c)] || !tmp_o[static_cast<size_t>(c)]) fail("qat onednn: tmp alloc failed");
      }
    }
    const bool tp_col = (C > 1 && !row_split);
    const int QDl_q = tp_col ? QD / C : QD;
    const int KVDl_q = kv_heads_local() * cfg.head_dim;
    const int n_qkvg = 2 * QDl_q + 2 * KVDl_q;
    const size_t qkvg_nb = static_cast<size_t>(n_qkvg) * D / 2;
    const size_t qkvg_nsb = static_cast<size_t>(D / 256) * n_qkvg * 2;
    const size_t qkvg_tiles = static_cast<size_t>(n_qkvg) / 16;
    const size_t qkvg_tile_off[4] = {0, static_cast<size_t>(QDl_q) / 16, static_cast<size_t>(QDl_q + KVDl_q) / 16,
                                     static_cast<size_t>(QDl_q + 2 * KVDl_q) / 16};
    std::vector<std::vector<uint8_t>> qkvg_b(static_cast<size_t>(C));
    std::vector<std::vector<uint8_t>> qkvg_s(static_cast<size_t>(C));
    std::vector<std::vector<uint8_t>> qkvg_o(static_cast<size_t>(C));
    if (qat_onednn && !row_split) {
      for (int c = 0; c < C; ++c) {
        qkvg_b[static_cast<size_t>(c)].resize(qkvg_nb);
        qkvg_s[static_cast<size_t>(c)].resize(qkvg_nsb);
        qkvg_o[static_cast<size_t>(c)].resize(qkvg_nsb);
      }
    }
    for (int l = 0; l < cfg.layers; ++l) {
      char fnm[1024];
      std::snprintf(fnm, sizeof(fnm), "%s/layer-%03d.bin", dir.c_str(), l);
      std::FILE *f = std::fopen(fnm, "rb");
      if (!f) fail(std::string("qat pack: cannot open ") + fnm);
      for (int mi = 0; mi < 7; ++mi) {
        const int n = fn[mi], k = fk[mi];
        const size_t nb = static_cast<size_t>(n) * k / 2, nsb = static_cast<size_t>(k / 256) * n * 2;
        std::vector<uint8_t> hb(nb), hs(nsb), ho(nsb);
        if (std::fread(hb.data(), 1, nb, f) != nb || std::fread(hs.data(), 1, nsb, f) != nsb || std::fread(ho.data(), 1, nsb, f) != nsb)
          fail(std::string("qat pack: short read ") + fnm);
        for (int c = 0; c < C; ++c) {
          LayerW &w = cs[static_cast<size_t>(c)].layers[static_cast<size_t>(l)];
          QatMat &m = mi == 0 ? w.q4 : mi == 1 ? w.k4 : mi == 2 ? w.v4 : mi == 3 ? w.gate4 : mi == 4 ? w.o4 : mi == 5 ? w.mlp_gu4 : w.down4;
          int nc = n, kc = k;
          const uint8_t *pb = hb.data(), *ps = hs.data(), *po = ho.data();
          size_t nb_c = nb, nsb_c = nsb;
          std::vector<uint8_t> sb, ss, so;
          if (tp_col) {
            if (mi == 4 || mi == 6) {
              // o_proj / mlp_down: Split::cols (k is outer dim; every shard's k_off & kc are exact multiples of 256)
              const int k_off = (mi == 4) ? (c * (k / C)) : mlp_i_off[static_cast<size_t>(c)];
              kc = (mi == 4) ? (k / C) : mlp_il[static_cast<size_t>(c)];
              nb_c = static_cast<size_t>(n) * kc / 2;
              nsb_c = static_cast<size_t>(kc / 256) * n * 2;
              pb = hb.data() + static_cast<size_t>(n) * k_off / 2;
              ps = hs.data() + static_cast<size_t>(k_off / 256) * n * 2;
              po = ho.data() + static_cast<size_t>(k_off / 256) * n * 2;
            } else if (mi == 5) {
              // mlp_gu: [gate(I) | up(I)] -> card c takes [gate_c(mlp_il[c]) | up_c(mlp_il[c])] at mlp_i_off[c]
              const int half_n = mlp_il[static_cast<size_t>(c)];
              const int i_off = mlp_i_off[static_cast<size_t>(c)];
              nc = 2 * half_n;
              const size_t full_tiles = static_cast<size_t>(n) / 16;
              const size_t I_tiles = static_cast<size_t>(I) / 16;
              const size_t off_tiles = static_cast<size_t>(i_off) / 16;
              const size_t half_tiles = static_cast<size_t>(half_n) / 16;
              nb_c = static_cast<size_t>(nc) * k / 2;
              nsb_c = static_cast<size_t>(k / 256) * nc * 2;
              sb.resize(nb_c);
              ss.resize(nsb_c);
              so.resize(nsb_c);
              const size_t kg128 = static_cast<size_t>(k) / 128;
              for (size_t g = 0; g < kg128; ++g) {
                const uint8_t *sg = hb.data() + g * full_tiles * 1024;
                uint8_t *dg = sb.data() + g * (2 * half_tiles) * 1024;
                std::memcpy(dg, sg + off_tiles * 1024, half_tiles * 1024);
                std::memcpy(dg + half_tiles * 1024, sg + (I_tiles + off_tiles) * 1024, half_tiles * 1024);
              }
              const size_t kg256 = static_cast<size_t>(k) / 256;
              for (size_t g = 0; g < kg256; ++g) {
                const size_t s_row = g * static_cast<size_t>(n) * 2;
                const size_t d_row = g * static_cast<size_t>(nc) * 2;
                const size_t hb_bytes = static_cast<size_t>(half_n) * 2;
                std::memcpy(ss.data() + d_row, hs.data() + s_row + static_cast<size_t>(i_off) * 2, hb_bytes);
                std::memcpy(ss.data() + d_row + hb_bytes, hs.data() + s_row + (static_cast<size_t>(I) + static_cast<size_t>(i_off)) * 2, hb_bytes);
                std::memcpy(so.data() + d_row, ho.data() + s_row + static_cast<size_t>(i_off) * 2, hb_bytes);
                std::memcpy(so.data() + d_row + hb_bytes, ho.data() + s_row + (static_cast<size_t>(I) + static_cast<size_t>(i_off)) * 2, hb_bytes);
              }
              pb = sb.data(); ps = ss.data(); po = so.data();
            } else {
              // q, gate: Split::rows by card c; k, v: Split::rows by kv_shard_of(c) (pair-replicated on TP4)
              const bool is_kv = (mi == 1 || mi == 2);
              const int shard = is_kv ? kv_shard_of(c) : c;
              nc = is_kv ? KVDl_q : QDl_q;
              const size_t full_tiles = static_cast<size_t>(n) / 16;
              const size_t c_tiles = static_cast<size_t>(nc) / 16;
              nb_c = static_cast<size_t>(nc) * k / 2;
              nsb_c = static_cast<size_t>(k / 256) * nc * 2;
              sb.resize(nb_c);
              ss.resize(nsb_c);
              so.resize(nsb_c);
              const size_t kg128 = static_cast<size_t>(k) / 128;
              for (size_t g = 0; g < kg128; ++g) {
                std::memcpy(sb.data() + g * c_tiles * 1024,
                            hb.data() + (g * full_tiles + static_cast<size_t>(shard) * c_tiles) * 1024,
                            c_tiles * 1024);
              }
              const size_t kg256 = static_cast<size_t>(k) / 256;
              for (size_t g = 0; g < kg256; ++g) {
                std::memcpy(ss.data() + g * static_cast<size_t>(nc) * 2,
                            hs.data() + (g * static_cast<size_t>(n) + static_cast<size_t>(shard) * nc) * 2,
                            static_cast<size_t>(nc) * 2);
                std::memcpy(so.data() + g * static_cast<size_t>(nc) * 2,
                            ho.data() + (g * static_cast<size_t>(n) + static_cast<size_t>(shard) * nc) * 2,
                            static_cast<size_t>(nc) * 2);
              }
              pb = sb.data(); ps = ss.data(); po = so.data();
            }
          }
          if (qat_onednn && !row_split && mi < 4) {
            // Stack [q | k | v | gate] into one fused qkvg4 matrix per card (cuts 4 main+corr calls to 1).
            if (nc <= 0 || (nc % 16) != 0 || kc <= 0 || (kc % 256) != 0)
              fail("qat pack: qkvg slice dimensions not aligned to 16/256");
            const size_t m_tiles = static_cast<size_t>(nc) / 16;
            const size_t t_off = qkvg_tile_off[mi];
            const size_t c_off = t_off * 16;
            const size_t kg128 = static_cast<size_t>(kc) / 128;
            for (size_t g = 0; g < kg128; ++g) {
              std::memcpy(qkvg_b[static_cast<size_t>(c)].data() + (g * qkvg_tiles + t_off) * 1024,
                          pb + g * m_tiles * 1024, m_tiles * 1024);
            }
            const size_t kg256 = static_cast<size_t>(kc) / 256;
            for (size_t g = 0; g < kg256; ++g) {
              std::memcpy(qkvg_s[static_cast<size_t>(c)].data() + (g * static_cast<size_t>(n_qkvg) + c_off) * 2,
                          ps + g * static_cast<size_t>(nc) * 2, static_cast<size_t>(nc) * 2);
              std::memcpy(qkvg_o[static_cast<size_t>(c)].data() + (g * static_cast<size_t>(n_qkvg) + c_off) * 2,
                          po + g * static_cast<size_t>(nc) * 2, static_cast<size_t>(nc) * 2);
            }
            if (mi == 3) {
              QatMat &qm = w.qkvg4;
              qm.n = n_qkvg;
              qm.k = D;
              qm.w = static_cast<const uint8_t *>(alloc<uint8_t>(c, qkvg_nb));
              qm.s = static_cast<const sycl::half *>(static_cast<const void *>(alloc<uint8_t>(c, qkvg_nsb)));
              const size_t ng_pad = ((static_cast<size_t>(D) / 256) + 15) & ~static_cast<size_t>(15);
              bf16 *cb = alloc<bf16>(c, ng_pad * static_cast<size_t>(n_qkvg));
              upload(c, tmp_w[static_cast<size_t>(c)], qkvg_b[static_cast<size_t>(c)].data(), qkvg_nb);
              upload(c, const_cast<sycl::half *>(qm.s), qkvg_s[static_cast<size_t>(c)].data(), qkvg_nsb);
              upload(c, tmp_o[static_cast<size_t>(c)], qkvg_o[static_cast<size_t>(c)].data(), qkvg_nsb);
              sycl::queue &qc = fab.compute(static_cast<size_t>(c));
              kernels::onednn_qat_g256_repack(qc, tmp_w[static_cast<size_t>(c)], qm.s, tmp_o[static_cast<size_t>(c)], n_qkvg, D,
                                              const_cast<uint8_t *>(qm.w), cb);
              qc.wait();
              qm.corr = cb;
              qm.o = nullptr;
            }
            continue;
          }
          m.n = nc;
          m.k = kc;
          m.w = static_cast<const uint8_t *>(alloc<uint8_t>(c, nb_c));
          m.s = static_cast<const sycl::half *>(static_cast<const void *>(alloc<uint8_t>(c, nsb_c)));
          if (qat_onednn) {
            const size_t ng_pad = ((static_cast<size_t>(kc) / 256) + 15) & ~static_cast<size_t>(15);
            bf16 *cb = alloc<bf16>(c, ng_pad * static_cast<size_t>(nc));
            upload(c, tmp_w[static_cast<size_t>(c)], pb, nb_c);
            upload(c, const_cast<sycl::half *>(m.s), ps, nsb_c);
            upload(c, tmp_o[static_cast<size_t>(c)], po, nsb_c);
            sycl::queue &qc = fab.compute(static_cast<size_t>(c));
            kernels::onednn_qat_g256_repack(qc, tmp_w[static_cast<size_t>(c)], m.s, tmp_o[static_cast<size_t>(c)], nc, kc,
                                            const_cast<uint8_t *>(m.w), cb);
            qc.wait();
            m.corr = cb;
            m.o = nullptr;
          } else {
            m.o = static_cast<const sycl::half *>(static_cast<const void *>(alloc<uint8_t>(c, nsb_c)));
            upload(c, const_cast<uint8_t *>(m.w), pb, nb_c);
            upload(c, const_cast<sycl::half *>(m.s), ps, nsb_c);
            upload(c, const_cast<sycl::half *>(m.o), po, nsb_c);
          }
        }
      }
      std::fclose(f);
      if (l % 8 == 0) {
        std::fprintf(stderr, "qat pack: layer %d\n", l);
        std::fflush(stderr);
      }
    }
    for (int c = 0; c < C; ++c) {
      sycl::queue &qc = fab.compute(static_cast<size_t>(c));
      qc.wait();
      if (tmp_w[static_cast<size_t>(c)]) sycl::free(tmp_w[static_cast<size_t>(c)], qc);
      if (tmp_o[static_cast<size_t>(c)]) sycl::free(tmp_o[static_cast<size_t>(c)], qc);
    }
    if (qat_head && qat_onednn) {
      const int V = cfg.vocab;
      const int Vl = tp_col ? (V / C) : V;
      if (Vl <= 0 || (Vl % 16) != 0 || (tp_col && (V % (16 * C)) != 0) || (D % 256) != 0) fail("qat head: vocab/hidden not aligned to 16*C/256");
      const size_t nb = static_cast<size_t>(V) * D / 2;
      const size_t nsb = static_cast<size_t>(D / 256) * V * 2;
      std::string hpath = dir + "/head.bin";
      std::FILE *hf = std::fopen(hpath.c_str(), "rb");
      if (!hf) fail("qat head: cannot open " + hpath);
      std::vector<uint8_t> hb(nb), hs(nsb), ho(nsb);
      const bool ok = std::fread(hb.data(), 1, nb, hf) == nb &&
                      std::fread(hs.data(), 1, nsb, hf) == nsb &&
                      std::fread(ho.data(), 1, nsb, hf) == nsb;
      std::fclose(hf);
      if (!ok) fail("qat head: short read " + hpath);
      const size_t nb_c = static_cast<size_t>(Vl) * D / 2;
      const size_t nsb_c = static_cast<size_t>(D / 256) * Vl * 2;
      const size_t ng_pad = ((static_cast<size_t>(D) / 256) + 15) & ~static_cast<size_t>(15);
      for (int c = 0; c < C; ++c) {
        const uint8_t *pb = hb.data(), *ps = hs.data(), *po = ho.data();
        std::vector<uint8_t> sb, ss, so;
        if (tp_col) {
          const size_t full_tiles = static_cast<size_t>(V) / 16;
          const size_t c_tiles = static_cast<size_t>(Vl) / 16;
          sb.resize(nb_c);
          ss.resize(nsb_c);
          so.resize(nsb_c);
          const size_t kg128 = static_cast<size_t>(D) / 128;
          for (size_t g = 0; g < kg128; ++g) {
            std::memcpy(sb.data() + g * c_tiles * 1024,
                        hb.data() + (g * full_tiles + static_cast<size_t>(c) * c_tiles) * 1024,
                        c_tiles * 1024);
          }
          const size_t kg256 = static_cast<size_t>(D) / 256;
          for (size_t g = 0; g < kg256; ++g) {
            std::memcpy(ss.data() + g * static_cast<size_t>(Vl) * 2,
                        hs.data() + (g * static_cast<size_t>(V) + static_cast<size_t>(c) * Vl) * 2,
                        static_cast<size_t>(Vl) * 2);
            std::memcpy(so.data() + g * static_cast<size_t>(Vl) * 2,
                        ho.data() + (g * static_cast<size_t>(V) + static_cast<size_t>(c) * Vl) * 2,
                        static_cast<size_t>(Vl) * 2);
          }
          pb = sb.data(); ps = ss.data(); po = so.data();
        }
        CardState &S = cs[static_cast<size_t>(c)];
        sycl::queue &qc = fab.compute(static_cast<size_t>(c));
        uint8_t *tw = sycl::malloc_device<uint8_t>(nb_c, qc);
        sycl::half *to = sycl::malloc_device<sycl::half>(nsb_c / 2, qc);
        if (!tw || !to) {
          if (tw) sycl::free(tw, qc);
          if (to) sycl::free(to, qc);
          fail("qat head: tmp alloc failed");
        }
        S.head4.n = Vl;
        S.head4.k = D;
        S.head4.w = static_cast<const uint8_t *>(alloc<uint8_t>(c, nb_c));
        S.head4.s = static_cast<const sycl::half *>(static_cast<const void *>(alloc<uint8_t>(c, nsb_c)));
        bf16 *cb = alloc<bf16>(c, ng_pad * static_cast<size_t>(Vl));
        upload(c, tw, pb, nb_c);
        upload(c, const_cast<sycl::half *>(S.head4.s), ps, nsb_c);
        upload(c, to, po, nsb_c);
        kernels::onednn_qat_g256_repack(qc, tw, S.head4.s, to, Vl, D, const_cast<uint8_t *>(S.head4.w), cb);
        qc.wait();
        sycl::free(tw, qc);
        sycl::free(to, qc);
        S.head4.corr = cb;
        S.head4.o = nullptr;
      }
      std::fprintf(stderr, "muse: qat g256 lm_head loaded from %s (Vl=%d, TP%d)\n", hpath.c_str(), Vl, C);
      std::fflush(stderr);
    }
  }

  // DFlash-2 drafter (TP1; arch::DFlash, src/arch/common/dflash.cpp): Meta's block-16 assistant loaded through the
  // shared DFlash loop; its embedding = the target's W4-g32 rows (no weight-less norm), its lm_head = the target's
  // W4-g32 head (zero points registered by pointer; full vocabulary, no extra VRAM). Chain drafts only.
  void load_drafter() {
    if (opts.drafter_dir.empty()) return;
    if (!arch::DFlashConfig::is_dflash(opts.drafter_dir))
      fail("--drafter " + opts.drafter_dir + " is not a DFlash 2 / DSpine checkpoint");
    if (opts.drafter_tree < 0 || opts.drafter_tree > 15)
      fail("--drafter-tree must be 0..15 for Muse (got " + std::to_string(opts.drafter_tree) + ")");
    if (opts.drafter_tree_wide < 1 || opts.drafter_tree_wide > kernels::kWideTreeRows - 1)
      fail("--drafter-tree-wide must be 1..31 for Muse (got " + std::to_string(opts.drafter_tree_wide) + ")");
    wide_tree_rows = (opts.drafter_tree > 0 && opts.drafter_tree_wide > 15) ? std::min(opts.drafter_tree_wide + 1, kernels::kWideTreeRows) : 16;
    arch::DFlashOptions dop;
    dop.dense_bytes = opts.drafter_dense_bytes;  // 1 = int8 per row, 2 = bf16, 4 = int4 RTN at load
    dop.threads = opts.threads;
    dop.vocab = (!mix_on && opts.draft_vocab > 0) ? opts.draft_vocab : 0;
    dop.slots = num_slots;
    head_rows = std::max(wide_tree_rows, step_rows);
    dop.rows = head_rows;   // 16 normally, or 17..32 for wide-tree verify feature capture
    dop.prefill_rows = rows_max;
    dop.ctx_defer = 0;
    dop.conf_cut = opts.drafter_cut;
    dop.tree = opts.drafter_tree;
    dop.tree_cut = 0.0;
    dop.tree_seqs = tree_seqs;
    dop.tree_temp = (wide_tree_rows > 16) ? 1.4 : 1.0;
    if (const char *te = std::getenv("XEN_DFLASH_TREE_TEMP"); te && *te) {
      const double tv = std::atof(te);
      if (tv > 0.0 && tv <= 10.0) dop.tree_temp = tv;
    }
    dop.wide = 1;    // the 16-row block of the Muse assistant (kStepRows16)
    dop.tree_wide = std::clamp(opts.drafter_tree_wide, 1, wide_tree_rows - 1);
    dop.rs_wire = env_on("XEN_MUSE_RS");
    dop.local_poll = env_on("XEN_MUSE_LOCAL_POLL");
    dop.profile = (std::getenv("XEN_DFLASH_PROF") != nullptr);
    arch::DFlashTarget tg;
    tg.hidden = cfg.hidden;
    tg.layers = cfg.layers;
    tg.vocab = cfg.vocab;
    tg.eos = {200001, 200008};
    if (cs[0].embed_m.valid()) {
      std::vector<mix::MixMat> ems(static_cast<size_t>(C));
      for (int c = 0; c < C; ++c) ems[static_cast<size_t>(c)] = cs[static_cast<size_t>(c)].embed_m;
      tg.gather = [ems](sycl::queue &q, int c, const int32_t *ids, int rows, bf16 *out) {
        return mix::embed_rows_q8(q, ems[static_cast<size_t>(c)], ids, rows, out);
      };
    } else {
      std::vector<gpu::W4E> ems(static_cast<size_t>(C));
      for (int c = 0; c < C; ++c) ems[static_cast<size_t>(c)] = cs[static_cast<size_t>(c)].embed;
      tg.gather = [ems](sycl::queue &q, int c, const int32_t *ids, int rows, bf16 *out) {
        gpu::embed_rows(q, ems[static_cast<size_t>(c)], ids, rows, out);
        return sycl::event{};
      };
    }
    for (int c = 0; c < C; ++c) {
      arch::LmMat lm;
      if (cs[static_cast<size_t>(c)].head_m.valid()) {
        const mix::MixMat hm = cs[static_cast<size_t>(c)].head_m;
        lm.n = hm.n;
        lm.k = hm.k;
        lm.custom = [hm](sycl::queue &q, int rows, const bf16 *x, float *logits) {
          return mix::mix_gemv(q, hm, x, logits, rows, hm.n);
        };
      } else if (qat_head && qat_onednn && cs[static_cast<size_t>(c)].head4.corr) {
        // Share target QAT g256 head4 with DFlash (zero extra VRAM, matched head quantization, ~2x faster full-vocab lm_head).
        // cs is fixed-size after load() and outlives dflash (declared before dflash in Impl); scratch_alloc() populates qat_aq/sa/rs before any pass().
        CardState *sp = &cs[static_cast<size_t>(c)];
        const QatMat h4 = sp->head4;
        lm.n = h4.n;
        lm.k = h4.k;
        lm.custom = [sp, h4](sycl::queue &q, int rows, const bf16 *x, float *logits) {
          if (!sp->qat_aq || !sp->qat_sa || !sp->qat_rs) fail("dflash qat head: qat scratch not allocated");
          kernels::onednn_qat_g256_quant_rowsum(q, x, rows, h4.k, sp->qat_aq, sp->qat_sa, sp->qat_rs);
          return kernels::onednn_qat_g256_gemm(q, rows, h4.n, h4.k, sp->qat_aq, sp->qat_sa, sp->qat_rs,
                                              h4.w, h4.s, h4.corr, logits, h4.n);
        };
      } else {
        const gpu::W4E &hd = cs[static_cast<size_t>(c)].head;
        lm.w4 = kernels::W4Mat{hd.w, hd.scales, hd.n, hd.k};
        lm.n = hd.n, lm.k = hd.k;
      }
      tg.lm.push_back(std::move(lm));
    }
    dflash = std::make_unique<arch::DFlash>(fab, opts.drafter_dir, ck.dir(), tg, max_ctx, dop);
    const auto [base_i8, base_bf16] = muse_wire_defaults();
    if (C == 2) {
      const bool i8_on = wire_env_on("XEN_MUSE_DFLASH_WIRE_I8", base_i8);
      if (i8_on) {
        dflash->set_wire_i8(true);
      } else {
        const bool on = wire_env_on("XEN_MUSE_DFLASH_WIRE_BF16", base_bf16 && !base_i8);
        if (on) dflash->set_wire_bf16(true);
      }
    } else if (C == 4) {
      const bool on = wire_env_on("XEN_MUSE_DFLASH_WIRE_BF16", base_bf16);
      if (on) dflash->set_wire_bf16(true);
    }
    feat_of.assign(static_cast<size_t>(cfg.layers), -1);
    dflash->ctx_reduce = [this](int m) { return rs_ctx_reduce(m); };
    for (int l = 0; l < cfg.layers; ++l) feat_of[static_cast<size_t>(l)] = dflash->feature_of(l);
    drafter_depth_max = dflash->max_depth();
    int nf = 0;
    for (int x : feat_of) nf += x >= 0;
    if (nf != 5) fail("the drafter's taps do not map onto the target layers (" + std::to_string(nf) + " of 5)");
    std::fprintf(stderr, "muse: DFlash-2 drafter %s: block %d, %d drafts max, taps %d, dense_bytes %d, tree %d/%d, draft_vocab %d\n", opts.drafter_dir.c_str(),
                 dflash->config().block, drafter_depth_max, nf, opts.drafter_dense_bytes, opts.drafter_tree, dop.tree_wide, dop.vocab);
  }

  // KV in the engine GQA page layout ([num_slots * slot_pages][kv_heads][64][head_dim] bf16 or int8): global layers
  // hold every page of the context per slot, sliding layers a ring of ring_pages = (window + rows - 2)/64 + 2 pages
  // per slot. TP2 weight split: each card holds its own kv head.
  void kv_alloc() {
    const int64_t win = cfg.sliding_window;
    const int hkv_l = kv_heads_local();
    const int loc_rp = static_cast<int>((win + rows_max - 2) / 64 + 2);
    // Preserve the +1 guard page in the fixed (non-pooled) layout so default mode is byte-identical;
    // pooled mode uses exact ceil(max_ctx / 64) pages (matching qwen35/qwen38; check_context enforces pos < max_ctx).
    kvp_slot_pages_ = static_cast<int>((max_ctx + 63) / 64) + (opts.kv_pool_tokens > 0 ? 0 : 1);
    const int64_t glob_pages = kvp_slot_pages_;
    if (opts.kv_pool_tokens > 0) {
      kvp_pool_pages_ = static_cast<int>((opts.kv_pool_tokens + 63) / 64);
      if (kvp_pool_pages_ > num_slots * kvp_slot_pages_) kvp_pool_pages_ = num_slots * kvp_slot_pages_;
      if (kvp_pool_pages_ < kvp_slot_pages_)
        fail("KV pool (" + std::to_string(kvp_pool_pages_ * 64) + " tokens) holds less than one max context of " +
             std::to_string(max_ctx) + " tokens (need at least " + std::to_string(kvp_slot_pages_ * 64) + ")");
      kvp_ = model::KvPages(num_slots, kvp_slot_pages_, kvp_pool_pages_, true, opts.kv_pool_scramble);
      std::fprintf(stderr, "muse: KV pool shared by the slots: %d tokens (%d pages, %d slots, scramble=%d)\n",
                   kvp_pool_pages_ * 64, kvp_pool_pages_, num_slots, static_cast<int>(opts.kv_pool_scramble));
    } else {
      kvp_pool_pages_ = num_slots * kvp_slot_pages_;
      kvp_ = model::KvPages(num_slots, kvp_slot_pages_, kvp_pool_pages_, false);
    }
    for (int c = 0; c < C; ++c) {
      CardState &S = cs[static_cast<size_t>(c)];
      S.ring_pages.assign(static_cast<size_t>(cfg.layers), 0);
      S.slot_pages.assign(static_cast<size_t>(cfg.layers), 0);
      S.kv_pages.assign(static_cast<size_t>(cfg.layers), 0);
      S.kv_k.resize(static_cast<size_t>(cfg.layers));
      S.kv_v.resize(static_cast<size_t>(cfg.layers));
      if (kv_i4) {
        S.kv_k4.assign(static_cast<size_t>(cfg.layers), nullptr);
        S.kv_v4.assign(static_cast<size_t>(cfg.layers), nullptr);
        S.kv_ks4.assign(static_cast<size_t>(cfg.layers), nullptr);
        S.kv_vs4.assign(static_cast<size_t>(cfg.layers), nullptr);
      }
      if (kv_i8 || kv_swa_i8) {
        S.kv_k8.assign(static_cast<size_t>(cfg.layers), nullptr);
        S.kv_v8.assign(static_cast<size_t>(cfg.layers), nullptr);
        S.kv_ks.assign(static_cast<size_t>(cfg.layers), nullptr);
        S.kv_vs.assign(static_cast<size_t>(cfg.layers), nullptr);
      }
      for (int l = 0; l < cfg.layers; ++l) {
        const bool local = cfg.local[static_cast<size_t>(l)] != 0;
        const int rp = local ? loc_rp : 0;
        const int spg = local ? loc_rp : kvp_slot_pages_;
        const int pages = local ? num_slots * spg : kvp_pool_pages_;
        S.ring_pages[static_cast<size_t>(l)] = rp;
        S.slot_pages[static_cast<size_t>(l)] = spg;
        S.kv_pages[static_cast<size_t>(l)] = pages;
        const size_t n = static_cast<size_t>(pages) * 64 * hkv_l * cfg.head_dim;
        const bool hkv_host = (!local && kv_host_global);
        if (layer_is_i4(l)) {  // int4 KV: packed 4-bit K/V codes (64 B/head) + 2 packed (bf16 s, bf16 z) uint32 per (token, KV head)
          S.kv_k4[static_cast<size_t>(l)] = alloc_kv<uint8_t>(c, n / 2, hkv_host);
          S.kv_v4[static_cast<size_t>(l)] = alloc_kv<uint8_t>(c, n / 2, hkv_host);
          const size_t sn = static_cast<size_t>(pages) * 64 * hkv_l;
          S.kv_ks4[static_cast<size_t>(l)] = alloc_kv<uint32_t>(c, sn * 2, hkv_host);
          S.kv_vs4[static_cast<size_t>(l)] = alloc_kv<uint32_t>(c, sn * 2, hkv_host);
        } else if (layer_is_i8(l)) {  // TP1 / TP2 weight split int8 KV: K and V int8 codes + one fp32 scale per (token, KV head)
          S.kv_k8[static_cast<size_t>(l)] = alloc_kv<int8_t>(c, n, hkv_host);
          S.kv_v8[static_cast<size_t>(l)] = alloc_kv<int8_t>(c, n, hkv_host);
          const size_t sn = static_cast<size_t>(pages) * 64 * hkv_l;
          S.kv_ks[static_cast<size_t>(l)] = alloc_kv<float>(c, sn, hkv_host);
          S.kv_vs[static_cast<size_t>(l)] = alloc_kv<float>(c, sn, hkv_host);
        } else if (row_split) {  // the peer's attention reads these rows: peer-resident, exported (alloc_mailbox)
          S.kv_k[static_cast<size_t>(l)] = static_cast<bf16 *>(fab.alloc_mailbox(static_cast<size_t>(c), n * 2));
          S.kv_v[static_cast<size_t>(l)] = static_cast<bf16 *>(fab.alloc_mailbox(static_cast<size_t>(c), n * 2));
        } else {
          S.kv_k[static_cast<size_t>(l)] = alloc_kv<bf16>(c, n, hkv_host);
          S.kv_v[static_cast<size_t>(l)] = alloc_kv<bf16>(c, n, hkv_host);
        }
      }
      S.kv_k_full = S.kv_k;
      S.kv_v_full = S.kv_v;
      const size_t glob_pt_n = static_cast<size_t>(num_slots) * static_cast<size_t>(glob_pages);
      const size_t loc_pt_n = static_cast<size_t>(num_slots) * static_cast<size_t>(loc_rp);
      S.page_table_glob = alloc<int32_t>(c, glob_pt_n);
      S.page_table_loc = alloc<int32_t>(c, loc_pt_n);
      std::vector<int32_t> ptl(loc_pt_n);
      for (size_t i = 0; i < loc_pt_n; ++i) ptl[i] = static_cast<int32_t>(i);
      fab.compute(static_cast<size_t>(c)).memcpy(S.page_table_loc, ptl.data(), ptl.size() * sizeof(int32_t));
      fab.compute(static_cast<size_t>(c)).wait();
      if (kv_pf_stage) {
        const size_t pn = static_cast<size_t>(glob_pages) * 64 * static_cast<size_t>(hkv_l) * static_cast<size_t>(cfg.head_dim);
        const size_t sn = static_cast<size_t>(glob_pages) * 64 * static_cast<size_t>(hkv_l);
        S.kv_pf_k = alloc<uint8_t>(c, pn);
        S.kv_pf_v = alloc<uint8_t>(c, pn);
        S.kv_pf_ks = alloc<float>(c, sn);
        S.kv_pf_vs = alloc<float>(c, sn);
        S.kv_pf_pages = alloc<int32_t>(c, static_cast<size_t>(glob_pages));
        std::vector<int32_t> pf_pt(static_cast<size_t>(glob_pages));
        for (size_t i = 0; i < pf_pt.size(); ++i) pf_pt[i] = static_cast<int32_t>(i);
        sycl::queue &pf_q = fab.compute(static_cast<size_t>(c));
        pf_q.memcpy(S.kv_pf_pages, pf_pt.data(), pf_pt.size() * sizeof(int32_t));
        pf_q.wait();
        if (!opts.quiet)
          std::fprintf(stderr, "muse: prefill KV stage on card %d: %.1f MiB VRAM (%zu pages, XEN_MUSE_PF_KV_STAGE=1)\n", c,
                       static_cast<double>(pn * 2 + sn * 2 * sizeof(float) + pf_pt.size() * sizeof(int32_t)) / 1048576.0,
                       static_cast<size_t>(glob_pages));
      }
    }
    kv_upload_glob();
  }
  void scratch_alloc() {
    const int D = cfg.hidden, QD = cfg.heads * cfg.head_dim, I = cfg.intermediate, V = cfg.vocab;
    const int QDl = row_split ? QD : QD / C, KVDl = kv_heads_local() * cfg.head_dim;
    const size_t R = row_split ? static_cast<size_t>((rows_max + 1) / 2) : static_cast<size_t>(rows_max);
    if (opts.prefill_long_parts && C == 1) split_pf.resize(static_cast<size_t>(C));
    for (int c = 0; c < C; ++c) {
      const int Il = mlp_il[static_cast<size_t>(c)];
      CardState &S = cs[static_cast<size_t>(c)];
      S.res = alloc<bf16>(c, R * D);
      S.xn = alloc<bf16>(c, R * D);
      if (!split_pf.empty()) {
        auto &P = split_pf[static_cast<size_t>(c)];
        P.res = alloc<bf16>(c, R * D);
        P.xn = alloc<bf16>(c, R * D);
      }
      S.q_b = alloc<bf16>(c, R * QDl);
      S.attn_b = alloc<bf16>(c, R * QDl);
      S.ffn_b = alloc<bf16>(c, R * Il);
      S.ob = alloc<bf16>(c, R * D);
      S.q_f = alloc<float>(c, R * QDl);
      S.k_f = alloc<float>(c, R * KVDl);
      S.v_f = alloc<float>(c, R * KVDl);
      S.gate_f = alloc<float>(c, R * QDl);
      S.qkvg_f = alloc<float>(c, R * (2 * QDl + 2 * KVDl));
      S.o_f = alloc<float>(c, R * D);
      S.gu_f = alloc<float>(c, R * 2 * Il);
      // a verify's head runs on up to head_rows (16..32) in logits_d (long copy-lookup steps > head_rows alias gu_f)
      const int Vl = row_split ? V : V / C;
      const int v_max = std::max({16, head_rows, copy_max_rows});
      S.logits_d = alloc<float>(c, static_cast<size_t>(std::max(Vl, head_rows * Vl)));
      S.ids_d = alloc<int32_t>(c, static_cast<size_t>(rows_max));
      S.pos_word_d = alloc<int32_t>(c, 1);
      S.picks_d = alloc<int32_t>(c, static_cast<size_t>(v_max));
      S.vals_d = alloc<float>(c, static_cast<size_t>(v_max));
      S.tree_rec_d = alloc<int32_t>(c, kernels::kSegRec);
      S.tree_depths_d = alloc<int32_t>(c, static_cast<size_t>(wide_tree_rows));
      S.tree_ancm_d = alloc<uint32_t>(c, static_cast<size_t>(wide_tree_rows));
      S.path_d = alloc<int32_t>(c, static_cast<size_t>(16 * std::max(8, num_slots)));
      S.seg_rec_d = alloc<int32_t>(c, static_cast<size_t>(std::max(8, num_slots) * kernels::kSegRec));
      S.row_slots_d = alloc<int32_t>(c, static_cast<size_t>(step_rows));
      S.row_pos_d = alloc<int32_t>(c, static_cast<size_t>(step_rows));
      S.row_rope_pos_d = alloc<int32_t>(c, static_cast<size_t>(step_rows));
      sycl::queue &qc = fab.compute(static_cast<size_t>(c));
      S.ids_h = sycl::malloc_host<int32_t>(static_cast<size_t>(v_max), qc);
      S.pos_h = sycl::malloc_host<int32_t>(1, qc);
      S.tree_rec_h = sycl::malloc_host<int32_t>(kernels::kSegRec, qc);
      S.tree_depths_h = sycl::malloc_host<int32_t>(static_cast<size_t>(wide_tree_rows), qc);
      S.tree_ancm_h = sycl::malloc_host<uint32_t>(static_cast<size_t>(wide_tree_rows), qc);
      S.path_h = sycl::malloc_host<int32_t>(static_cast<size_t>(16 * std::max(8, num_slots)), qc);
      S.seg_rec_h = sycl::malloc_host<int32_t>(static_cast<size_t>(std::max(8, num_slots) * kernels::kSegRec), qc);
      S.row_slots_h = sycl::malloc_host<int32_t>(static_cast<size_t>(step_rows), qc);
      S.row_pos_h = sycl::malloc_host<int32_t>(static_cast<size_t>(step_rows), qc);
      S.row_rope_pos_h = sycl::malloc_host<int32_t>(static_cast<size_t>(step_rows), qc);
      S.picks_h = sycl::malloc_host<int32_t>(static_cast<size_t>(v_max), qc);
      S.err_h = sycl::malloc_host<uint32_t>(16, qc);
      std::memset(S.err_h, 0, 64);
      S.vals_h = sycl::malloc_host<float>(static_cast<size_t>(v_max), qc);
      if (!S.ids_h || !S.pos_h || !S.tree_rec_h || !S.tree_depths_h || !S.tree_ancm_h || !S.path_h || !S.seg_rec_h ||
          !S.row_slots_h || !S.row_pos_h || !S.row_rope_pos_h || !S.picks_h || !S.vals_h)
        fail("pinned host staging alloc failed");
      if (qat_on && qat_onednn) {
        const size_t maxK = static_cast<size_t>(std::max({D, QDl, Il}));
        const size_t maxNg = maxK / 256;
        const size_t maxNgPad = (maxNg + 15) & ~static_cast<size_t>(15);
        S.qat_aq = alloc<int8_t>(c, R * maxK);
        S.qat_sa = alloc<float>(c, R * maxNg);
        S.qat_rs = alloc<bf16>(c, R * maxNgPad);
        if (corr_in_readers) S.qat_rs2 = alloc<bf16>(c, 32 * maxNgPad);
        if (qat_corr_fuse) S.qat_rs_in = alloc<bf16>(c, R * maxNgPad);
        if (!split_pf.empty()) {
          auto &P = split_pf[static_cast<size_t>(c)];
          P.qat_aq = alloc<int8_t>(c, R * maxK);
          P.qat_sa = alloc<float>(c, R * maxNg);
          P.qat_rs = alloc<bf16>(c, R * maxNgPad);
        }
      }
      if (mix_on) {
        const size_t maxK = static_cast<size_t>(std::max({D, QD, I}));
        S.mix_pf_w = alloc<bf16>(c, static_cast<size_t>(kMixPfTileN) * maxK);
      }
      if (dflash) {  // per-card prefill_ctx lend buffers
        S.df_t = alloc<bf16>(c, R * D);
        S.df_tn = alloc<bf16>(c, R * D);
        S.df_part = alloc<float>(c, R * D);
        S.df_ykv = alloc<float>(c, R * 2 * static_cast<size_t>(dflash->config().kv_heads) * 128);
        if (!split_pf.empty())
          split_pf[static_cast<size_t>(c)].features = alloc<bf16>(c, static_cast<size_t>(rows_max) * dflash->feat_cols());
      }
    }
    row_host.assign(static_cast<size_t>(head_rows) * V, 0.0f);
    picks_host.assign(static_cast<size_t>(std::max({16, head_rows, copy_max_rows})), 0);
    vals_host.assign(static_cast<size_t>(std::max({16, head_rows, copy_max_rows})), 0.0f);
  }

  void lane_init() {
    const bool eligible = !row_split && cs[0].wire.i8 && qat_on && qat_onednn && !mix_on && cfg.hidden % 256 == 0;
    const char *e = std::getenv("XEN_MUSE_PF_LANES");
    lane_n = prefill_lane_count(C, fab.host_staged(), eligible, e);
    if (!lane_n) {
      if (e && std::atoi(e) > 0)
        std::fprintf(stderr, "muse: XEN_MUSE_PF_LANES ignored (needs TP2 or direct-peer TP4, column split, int8 wire, QAT oneDNN)\n");
      return;
    }
    host_lanes = fab.host_staged();
    const char *w = std::getenv("XEN_MUSE_PF_WAVE"); wave_n = w ? std::min(8, std::max(0, std::atoi(w))) : 0;
    const char *k = std::getenv("XEN_MUSE_PF_SKEW"); wave_skew = k ? std::max(1, std::atoi(k)) : 1;
    if (host_lanes && wave_n > 0) {  // the wave waits on the peer-written flags, which this path does not have
      std::fprintf(stderr, "muse: XEN_MUSE_PF_WAVE ignored (needs direct-peer cards)\n");
      wave_n = 0;
    }
    lane_stride_b = kernels::muse_lane_stride(cfg.hidden);
    const size_t R = static_cast<size_t>(rows_max), B = lane_stride_b;
    std::vector<uint32_t> tab(4096 * 4);
    for (uint32_t v = 0; v < 4096; ++v) for (int k = 0; k < 4; ++k) tab[v * 4 + static_cast<uint32_t>(k)] = v;
    lx.resize(static_cast<size_t>(C));
    for (int c = 0; c < C; ++c) {
      LaneCard &L = lx[static_cast<size_t>(c)];
      L.send1 = alloc<uint8_t>(c, R * B);
      if (C == 4) L.send2 = alloc<uint8_t>(c, R * B);
      for (int p = 0; p < 2; ++p) {
        L.recv1[p] = static_cast<uint8_t *>(fab.alloc_mailbox(static_cast<size_t>(c), R * B));
        if (C == 4) L.recv2[p] = static_cast<uint8_t *>(fab.alloc_mailbox(static_cast<size_t>(c), R * B));
      }
      if (host_lanes) {
        L.local_peer = alloc<uint8_t>(c, R * B);
      } else {
        L.flags = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), kLaneFlagWords * 4));
        L.tab = alloc<uint32_t>(c, tab.size());
        L.pos = alloc<int32_t>(c, 8);
        sycl::queue &qc = fab.compute(static_cast<size_t>(c));
        qc.memcpy(L.tab, tab.data(), tab.size() * 4).wait();
        qc.memset(L.flags, 0, kLaneFlagWords * 4).wait();
      }
      L.side = std::make_unique<sycl::queue>(fab.card_context(static_cast<size_t>(c)), fab.device(static_cast<size_t>(c)), Fabric::queue_props(false));
    }
    if (host_lanes) std::fprintf(stderr, "muse: TP2 prefill host staging (D2H + local H2D, rows > 32)\n");
    std::fprintf(stderr, "muse: TP%d prefill lane exchange on: %d lanes, blob %zu B/row (XEN_MUSE_PF_LANES=0 disables)\n", C, lane_n, B);
  }

  // One QAT g256 projection on rows [r0, r0 + m) of the activation scratch (aq/sa/rs rows are k, k/256, ng_pad(k) wide).
  void lane_gemm(int c, const QatMat &q4, int r0, int m, float *out, int ldc) {
    CardState &S = cs[static_cast<size_t>(c)];
    const size_t k = static_cast<size_t>(q4.k), ngp = ((k / 256) + 15) & ~static_cast<size_t>(15);
    kernels::onednn_qat_g256_gemm(fab.compute(static_cast<size_t>(c)), m, q4.n, q4.k, S.qat_aq + static_cast<size_t>(r0) * k,
                                  S.qat_sa + static_cast<size_t>(r0) * (k / 256), S.qat_rs + static_cast<size_t>(r0) * ngp, q4.w, q4.s, q4.corr,
                                  out + static_cast<size_t>(r0) * static_cast<size_t>(ldc), ldc);
  }

  template <class GemmFn, class TailFn>
  void lane_exchange(int rows, int D, int ng_pad_D, GemmFn &&gemm_lane, TailFn &&tail_of) {
    const std::vector<int> cut = lane_cuts(rows, std::max(1, std::min(lane_n, rows / 128)), 16);
    const int N = static_cast<int>(cut.size()) - 1;
    lanes_ran = true;
    const uint32_t use = lane_use++;
    const int par = static_cast<int>(use & 1u);
    const uint32_t val = use % 4094u + 1u;
    const size_t B = lane_stride_b, ng = static_cast<size_t>(D) / 256;
    auto rng = [&](int i, int &r0, int &m) { r0 = cut[static_cast<size_t>(i)]; m = cut[static_cast<size_t>(i) + 1] - r0; };
    // The tail's prequant writes qat_aq with row stride D, which aliases the later lanes' GEMM input (stride k): every lane's GEMM must be
    // issued before any tail, so the tails run after the loop.
    for (int t = 0; t < N + 1; ++t) {
      if (t < N) {
        int r0, m; rng(t, r0, m);
        if (m > 0)
          for (int c = 0; c < C; ++c) {
            CardState &S = cs[static_cast<size_t>(c)];
            LaneCard &L = lx[static_cast<size_t>(c)], &P = lx[static_cast<size_t>(c ^ 1)];
            sycl::queue &q = fab.compute(static_cast<size_t>(c));
            gemm_lane(c, r0, m);
            sycl::event e1 = kernels::muse_lane_quant(q, S.o_f + static_cast<size_t>(r0) * D, m, D, L.send1 + static_cast<size_t>(r0) * B, L.have1[t] ? &L.ev1[t] : nullptr);
            L.ev1[t] = L.side->memcpy(P.recv1[par] + static_cast<size_t>(r0) * B, L.send1 + static_cast<size_t>(r0) * B, static_cast<size_t>(m) * B, e1);
            if (!host_lanes)
              L.side->memcpy(P.flags + lane_flag_off(0, par, t), L.tab + static_cast<size_t>(val) * 4, 16);  // (in-order queue: the flag lands after the rows)
            L.have1[t] = true;
          }
      }
      if (C == 4 && t >= 1 && t - 1 < N) {
        const int i = t - 1; int r0, m; rng(i, r0, m);
        if (m > 0)
          for (int c = 0; c < C; ++c) {
            LaneCard &L = lx[static_cast<size_t>(c)], &O = lx[static_cast<size_t>(c ^ 2)];
            sycl::queue &q = fab.compute(static_cast<size_t>(c));
            kernels::muse_lane_wait(q, L.flags + lane_flag_off(0, par, i), val, lane_err(c));
            sycl::event e2 = kernels::muse_lane_pair_requant(q, m, D, L.send1 + static_cast<size_t>(r0) * B, L.recv1[par] + static_cast<size_t>(r0) * B,
                                                             L.send2 + static_cast<size_t>(r0) * B, L.have2[i] ? &L.ev2[i] : nullptr);
            L.ev2[i] = L.side->memcpy(O.recv2[par] + static_cast<size_t>(r0) * B, L.send2 + static_cast<size_t>(r0) * B, static_cast<size_t>(m) * B, e2);
            L.side->memcpy(O.flags + lane_flag_off(1, par, i), L.tab + static_cast<size_t>(val) * 4, 16);  // (in-order queue: the flag lands after the rows)
            L.have2[i] = true;
          }
      }
    }
    const int wait_hop = (C == 4) ? 1 : 0;
    for (int i = 0; i < N; ++i) {
      {
        int r0, m; rng(i, r0, m);
        if (m > 0)
          for (int c = 0; c < C; ++c) {
            CardState &S = cs[static_cast<size_t>(c)];
            LaneCard &L = lx[static_cast<size_t>(c)];
            sycl::queue &q = fab.compute(static_cast<size_t>(c));
            const LaneTail tl = tail_of(c);
            const uint8_t *own_b = (C == 4 ? L.send2 : L.send1) + static_cast<size_t>(r0) * B;
            const uint8_t *peer_b = (C == 4 ? L.recv2[par] : L.recv1[par]) + static_cast<size_t>(r0) * B;
            if (host_lanes) {
              auto *local = L.local_peer + static_cast<size_t>(r0) * B;
              stage_prefill_lane(q, lx[static_cast<size_t>(c ^ 1)].ev1[i], peer_b, local, static_cast<size_t>(m) * B);
              peer_b = local;
            } else {
              kernels::muse_lane_wait(q, L.flags + lane_flag_off(wait_hop, par, i), val, lane_err(c));
            }
            kernels::muse_lane_post_norm_rmsnorm_qat(
                q, own_b, peer_b, S.res + static_cast<size_t>(r0) * D, tl.post,
                tl.next, D, cfg.post_norm_eps, cfg.rms_eps, m, tl.centered, tl.write_xn ? S.xn + static_cast<size_t>(r0) * D : nullptr,
                tl.qat ? S.qat_aq + static_cast<size_t>(r0) * D : nullptr, tl.qat ? S.qat_sa + static_cast<size_t>(r0) * ng : nullptr,
                tl.qat ? S.qat_rs + static_cast<size_t>(r0) * static_cast<size_t>(ng_pad_D) : nullptr, ng_pad_D);
          }
      }
    }
  }

  static bool wire_env_on(const char *name, bool def_val) {
    const char *e = std::getenv(name);
    if (!e || !*e) return def_val;
    return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0;
  }

  std::pair<bool, bool> muse_wire_defaults() const {
    if (row_split) return {false, false};
    const bool wb_explicit = wire_env_on("XEN_MUSE_WIRE_BF16", false);
    const bool i8_on = wire_env_on("XEN_MUSE_WIRE_I8", !wb_explicit);
    const bool bf16_on = i8_on || wb_explicit;
    return {i8_on, bf16_on};
  }

  // The two/four-card sum's mailbox (rows_max rows x D columns; TP2 pair or TP4 WireQuad).
  void wire_init() {  // TP2/TP4 column split = the o / down sum wire (rows_max x D); TP2 row split = KV barrier wire (1 x 64)
    const int wn = row_split ? 64 : cfg.hidden;
    const bool pair_dir = (C == 4 && fab.pair_direct_peer());
    for (int c = 0; c < C; ++c) {
      CardState &S = cs[static_cast<size_t>(c)];
      S.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), kernels::pair_rows_wire_words(rows_max, wn, C) * 4));
      if (pair_dir) {
        S.hop1_inbox = static_cast<uint32_t *>(
            fab.alloc_pair_mailbox(static_cast<size_t>(c), static_cast<size_t>(c ^ 1), kernels::pair_rows_wire_words(rows_max, wn, 2) * 4));
      }
      S.error = alloc<uint32_t>(c, 64);
      fab.compute(static_cast<size_t>(c)).memset(S.error, 0, 64);
      S.dummy_f = alloc<float>(c, 64);
      S.dummy_b = alloc<bf16>(c, 64);
    }
    const auto [i8_on, bf16_on] = muse_wire_defaults();
    if (i8_on) std::fprintf(stderr, "muse: decode wire INT8-g32 ON (TP%d, XEN_MUSE_WIRE_I8=0 disables)\n", C);
    for (int c = 0; c < C; ++c) {
      CardState &S = cs[static_cast<size_t>(c)];
      S.wire.inbox = S.inbox;
      S.wire.peer_inbox = (C == 2) ? cs[static_cast<size_t>(1 - c)].inbox : nullptr;
      if (C == 4) {
        S.wire.quad.card = c;
        for (int k = 0; k < 4; ++k) {
          S.wire.quad.inbox[static_cast<size_t>(k)] = cs[static_cast<size_t>(k)].inbox;
          S.wire.quad.hop1_inbox[static_cast<size_t>(k)] = cs[static_cast<size_t>(k)].hop1_inbox;
        }
      }
      S.wire.error = S.error;
      S.wire.rows_max = rows_max;
      S.wire.n_max = wn;
      S.wire.spin_backoff = fab.spin_backoff() | (env_on("XEN_MUSE_LOCAL_POLL") && !fab.host_staged() ? kernels::kWireLocalSlots : 0u);
      S.wire.i8 = i8_on;
      S.wire.rs = C == 4 && i8_on && env_on("XEN_MUSE_RS") && !fab.host_staged();
      S.wire.bf16 = bf16_on;
      kernels::pair_rows_wire_init(fab.compute(static_cast<size_t>(c)), rows_max, wn, S.inbox, C).wait();
      if (S.hop1_inbox) kernels::pair_rows_wire_init(fab.compute(static_cast<size_t>(c)), rows_max, wn, S.hop1_inbox, 2).wait();
    }
  }

  // TP2 row split: both cards' qk_prep (own + peer KV writes) complete before either card's attention reads the KV. One
  // pair_reduce_rows of a 1 x 64 dummy: its uncached mailbox stores / spin give the ordering (and both cards agree on the
  // step's sequence: the same call order on both).
  void barrier() {
    if (!row_split || C < 2) return;
    if (std::getenv("XEN_MUSE_TP2_NOBAR")) return;  // timing only (wrong KV: debug)
    const int par = static_cast<int>(pf_parity++ & 1u);
    for (int c = 0; c < C; ++c) {
      CardState &S = cs[static_cast<size_t>(c)];
      kernels::pair_reduce_rows(fab.compute(static_cast<size_t>(c)), 1, 64, S.dummy_f, &S.wire, par, S.dummy_b);
    }
  }

  void tap(const char *name, const void *p, size_t n, bool is_bf16) {
    if (!debug) return;
    sycl::queue &q = fab.compute(0);
    std::vector<float> h(n);
    if (is_bf16) {
      std::vector<uint16_t> b(n);
      q.memcpy(b.data(), p, n * 2).wait();
      for (size_t i = 0; i < n; ++i) {
        const uint32_t u = static_cast<uint32_t>(b[i]) << 16;
        float f;
        __builtin_memcpy(&f, &u, 4);
        h[i] = f;
      }
    } else {
      q.memcpy(h.data(), p, n * 4).wait();
    }
    float mn = 1e30f, mx = -1e30f;
    size_t nan = 0;
    for (float v : h) {
      if (std::isnan(v)) ++nan;
      else { mn = v < mn ? v : mn; mx = v > mx ? v : mx; }
    }
    std::printf("  [tap] %-10s n=%zu min=%.5g max=%.5g nan=%zu first=%.5g %.5g %.5g\n", name, n, mn, mx, nan, h[0], h.size() > 1 ? h[1] : 0.f,
                h.size() > 2 ? h[2] : 0.f);
    std::fflush(stdout);
    if (const char *d = std::getenv("XEN_MUSE_TAP_DIR")) {  // raw f32 dump for offline comparison
      std::string fn = std::string(d) + "/" + name + ".f32";
      std::FILE *f = std::fopen(fn.c_str(), "wb");
      if (f) { std::fwrite(h.data(), sizeof(float), h.size(), f); std::fclose(f); }
    }
  }

  // One projection on card c: the QAT g256 body on prefill (rows > 32, or everywhere with XEN_MUSE_QAT_FULL) while the
  // g32 W4A16 GEMMs serve decode / the A/B. A is contiguous [rows][k]; the output is written with row stride ldc.
  bool qat_used(int rows) const { return qat_on && (qat_full || rows > 32); }
  // XEN_MUSE_GEMM_GRID=1: the QAT GEMMs' row grid. oneDNN compiles a kernel per row count (tens of ms each, at the first prompt chunk of that
  // size), so a call past the decode sizes runs on the next multiple of 64 (warmed at load). The rows past `m` are scratch of the same buffers.
  static constexpr int kGemmGrid = 64;
  static bool gemm_grid() {
    static const bool on = [] { const char *e = std::getenv("XEN_MUSE_GEMM_GRID"); return e && std::string(e) == "1"; }();
    return on;
  }
  // r0: the call's first row in the buffers. They hold rows_max rows (half on a row split), so the padding stops there.
  int gemm_rows(int m, int r0 = 0) const {
    if (!gemm_grid() || m <= 32) return m;
    const int cap = (row_split ? (rows_max + 1) / 2 : rows_max) - r0;
    return std::min(cap, (m + kGemmGrid - 1) / kGemmGrid * kGemmGrid);
  }
  void qat_prequant(int c, const bf16 *a, int rows, int k) {
    if (!qat_onednn || !qat_used(rows)) return;
    CardState &S = cs[static_cast<size_t>(c)];
    kernels::onednn_qat_g256_quant_rowsum(fab.compute(static_cast<size_t>(c)), a, rows, k, S.qat_aq, S.qat_sa, S.qat_rs);
  }
  // XEN_MUSE_AHEAD="q,o,g,s,r,ga,ra": bytes of every weight column a decode step brings into L2 while the memory idles. Default: none.
  //   q: the next layer's q | k | v | gate, during the exchange before it (256 of every 512 bytes)
  //   o: the o projection, during window attention (XEN_MUSE_WIN_FAST's kernel)
  //   g: gate | up, during the exchange before it (256 of every s bytes, default 1024)
  //   r: the rate of the exchanges' prefetches in GB/s (default 300; 0: at once)
  //   ga: the next bytes of gate | up, during window attention after o; ra: the rate there (default 250)
  // Four cards with the int4 KV and the reduce-scatter wire. Hints only: the results are the same bits.
  std::array<int, 7> ahead_b = [] {
    std::array<int, 7> v{0, 0, 0, 1024, 300, 0, 250};
    const char *e = std::getenv("XEN_MUSE_AHEAD");
    for (size_t i = 0; e && *e && i < v.size(); ++i) {
      v[i] = std::max(0, std::atoi(e));
      e = std::strchr(e, ',');
      if (e) ++e;
    }
    v[3] = std::max(256, v[3] / 256 * 256);
    return v;
  }();
  // adds b bytes of m's columns (256 of every step), its scales and (corr) its correction matrix; false: nothing to add
  static bool ahead_of(kernels::L2AheadSet &a, const QatMat &m, int b, bool corr, int step) {
    const int kb = static_cast<int>(m.k / 2), nb = static_cast<int>(m.n) * 2, ng = static_cast<int>(m.k / 256);
    if (b < 256 || !m.w || kb % 64 || nb % 64) return false;
    if (corr && m.corr) a.add({m.corr, nb, (ng + 15) & ~15, 0, nb});
    a.add({m.s, nb, ng, 0, nb});
    a.add({m.w, kb, static_cast<int>(m.n), 0, std::min((b / 256 - 1) * step + 256, kb), step});
    return true;
  }
  // what an exchange kernel reads after its exchange: the gains and the residual rows
  static kernels::L2AheadSet ahead_exchange(const bf16 *post, const bf16 *pre, const bf16 *res, int n, int rows, int rate) {
    kernels::L2AheadSet a;
    for (const bf16 *g : {post, pre}) a.add({g, n * 2, 1, 0, n * 2});
    a.add({res, n * 2, rows, 0, n * 2});
    if (rate > 0) a.cyc16 = kernels::l2_ahead_pace(rate);
    return a;
  }
  void gemm(int c, const W4E &w, const QatMat *q4, const mix::MixMat *mm, const bf16 *a, float *cout, int rows, int ldc) {
    sycl::queue &q = fab.compute(static_cast<size_t>(c));
    if (mm && mm->valid()) {
      mix::mix_gemm(q, *mm, a, cout, rows, ldc, cs[static_cast<size_t>(c)].mix_pf_w, kMixPfTileN);
      return;
    }
    if (qat_used(rows) && q4 && q4->w) {
      if (qat_onednn && q4->corr) {
        CardState &S = cs[static_cast<size_t>(c)];
        kernels::onednn_qat_g256_gemm(q, gemm_rows(rows), q4->n, q4->k, S.qat_aq, S.qat_sa, S.qat_rs, q4->w, q4->s, q4->corr, cout, ldc);
        return;
      }
      kernels::w4a8_qat_pf(q, rows, a, q4->k, q4->w, q4->s, q4->o, cout, q4->n, q4->k, -1);
      return;
    }
    if (rows <= 32) {
      kernels::w4a16_gemm_rows(q, rows, a, w.w, w.scales, cout, w.n, w.k, 0);
    } else {
      kernels::w4a16_gemm_pf(q, rows, a, w.k, w.w, w.scales, cout, w.n, w.n, w.k);
    }
  }

  // The wave's row lanes of a prompt call (run(), and the sizes to warm at load).
  std::vector<int> wave_cuts(int rows) const {
    static const int walign_env = [] { const char *e = std::getenv("XEN_MUSE_PF_ALIGN"); const int v = e ? std::atoi(e) : 16; return v >= 16 ? v : 16; }();
    const int walign = gemm_grid() ? (walign_env + kGemmGrid - 1) / kGemmGrid * kGemmGrid : walign_env;  // (only the last lane may pad)
    return lane_cuts(rows, std::max(1, std::min(wave_n, rows / 128)), walign);
  }
  bool pf_rs() const {  // XEN_MUSE_PF_RS=1: the lanes' all-reduce as reduce-scatter + all-gather over the four cards (default: two full pair hops)
    static const bool on = env_on("XEN_MUSE_PF_RS");
    return on && C == 4 && cfg.hidden % 512 == 0 && !fab.host_staged();
  }
  bool pf_b16() const {  // XEN_MUSE_PF_BF16=1: the lanes' GEMMs write bf16 (the same buffers, half used): half the traffic of every output and of its reader
    static const bool on = env_on("XEN_MUSE_PF_BF16");
    return on && (C == 2 ? kv_i4 || kv_i8 : pf_rs() && kv_i4 && !kv_swa_i8);
  }
  bool parts_or_wave_possible() { return (C == 2 || C == 4) && !row_split && lane_n > 0 && wave_n > 0 && wave_layers_ready(); }

  // The wave path's per-layer requirements (run()'s wave_ok over every layer and card), checked once.
  bool wave_layers_ready() {
    if (wave_layers_ok < 0) {
      bool ok = true;
      for (int c = 0; c < C && ok; ++c) {
        const CardState &S = cs[static_cast<size_t>(c)];
        if (!S.qat_aq || !S.qat_sa || !S.qat_rs) ok = false;
        for (int l = 0; l < cfg.layers && ok; ++l) {
          const LayerW &w = S.layers[static_cast<size_t>(l)];
          ok = w.qkvg4.w && w.qkvg4.corr && !w.q_m.valid() && w.mlp_gu4.w && w.mlp_gu4.corr && !w.mlp_gu_m.valid() && w.o4.w && w.o4.corr &&
               !w.o_m.valid() && w.down4.w && w.down4.corr && !w.mlp_down_m.valid();
        }
      }
      wave_layers_ok = ok ? 1 : 0;
    }
    return wave_layers_ok == 1;
  }
  // TP1 uses the ordinary prefill kernel, never the TP4 wave path. Optional graft and KVQSA
  // use the upstream whole-call path until their state can be preserved across TP1 parts.
  bool tp1_parts_available() const {
    return C == 1 && opts.prefill_long_parts && !split_pf.empty() && !graft && !kvqsa;
  }

  // XEN_MUSE_PARTS: split calls are available (the wave path's static requirements).
  bool parts_available() {
    return part_env && C == 4 && !graft && !row_split && lane_n > 0 && wave_n > 0 && qat_on && qat_onednn && !mix_on && !debug && !prof && !cap_on &&
           cfg.hidden % 256 == 0 && cfg.hidden / 256 <= 64 && !std::getenv("XEN_MUSE_NO_FUSE_NORM") && !std::getenv("XEN_MUSE_NO_FUSE_PAIR_NORM") &&
           wave_layers_ready();
  }
  // The split call's own residual / prequant buffers, allocated at the first split call (after every other allocation, so the
  // layout of everything else is the one without the flag).
  void part_alloc() {
    if (part_bufs) return;
    const int D = cfg.hidden;
    const size_t R = static_cast<size_t>(rows_max);
    for (int c = 0; c < C; ++c) {
      CardState &S = cs[static_cast<size_t>(c)];
      // at least scratch_alloc's qat_* sizes (its maxK is per card: the largest card's here)
      const size_t maxKa = static_cast<size_t>(std::max({D, cfg.heads * cfg.head_dim / C, mlp_il_max}));
      const size_t maxNga = maxKa / 256, maxNgPada = (maxNga + 15) & ~static_cast<size_t>(15);
      S.pf_res = alloc<bf16>(c, R * D);
      if (kvqsa) S.pf_xn = alloc<bf16>(c, R * D);  // a part's last layer leaves the next global layer's key input there
      // a chain of more than 16 rows (copy lookup, a wide tree sent as a chain) captures its taps as a prompt call does
      if (dflash && std::max(copy_max_rows, wide_tree_rows) > 16) S.pf_feat = alloc<bf16>(c, R * static_cast<size_t>(dflash->feat_cols()));
      S.pf_aq = alloc<int8_t>(c, R * maxKa);
      S.pf_sa = alloc<float>(c, R * maxNga);
      S.pf_rs = alloc<bf16>(c, R * maxNgPada);
    }
    part_bufs = true;
  }
  struct PartSwap {  // swaps the split call's buffers in for one part (and back on every exit)
    Impl &m;
    bool on;
    PartSwap(Impl &mm, bool o) : m(mm), on(o) { if (on) swap(); }
    ~PartSwap() { if (on) swap(); }
    void swap() {
      for (int c = 0; c < m.C; ++c) {
        CardState &S = m.cs[static_cast<size_t>(c)];
        std::swap(S.res, S.pf_res);
        if (S.pf_xn) std::swap(S.xn, S.pf_xn);
        std::swap(S.qat_aq, S.pf_aq);
        std::swap(S.qat_sa, S.pf_sa);
        std::swap(S.qat_rs, S.pf_rs);
      }
    }
  };

  // The one-hop lane exchange for the drafter's context sums (df_part -> df_t), a whole chunk as one lane.
  bool rs_ctx_reduce(int m) {
    static const bool on = env_on("XEN_MUSE_CTX_RS");
    const int D = cfg.hidden;
    if (!on || C != 4 || lx.size() != 4 || row_split || D % 512 != 0 || m < 64 || m > rows_max || fab.host_staged() || !cs[0].df_part || !cs[0].df_t) return false;
    const size_t B = lane_stride_b, qb = static_cast<size_t>(m) * (B / 4);
    lane_flags_refresh();
    const uint32_t use = lane_use;
    lane_use += 2;  // (the parity alternates from call to call through the wave's even count: two values keep it even)
    lanes_ran = true;
    const uint32_t val = use % 4094u + 1u;
    const int par = static_cast<int>(use & 1u);
    auto send = [&](int c, int hop, const uint8_t *src, sycl::event e) {
      LaneCard &L = lx[static_cast<size_t>(c)];
      for (int k = 1; k < 4; ++k) {
        const int p = c ^ k;
        LaneCard &P = lx[static_cast<size_t>(p)];
        e = L.side->memcpy((hop ? P.recv2[par] : P.recv1[par]) + static_cast<size_t>(c) * qb, src + static_cast<size_t>(hop ? c : p) * qb, qb, e);
        L.side->memcpy(P.flags + rs_flag_off(hop, par, 0, c), L.tab + static_cast<size_t>(val) * 4, 16);
      }
    };
    for (int c = 0; c < C; ++c) {
      LaneCard &L = lx[static_cast<size_t>(c)];
      L.side->wait();  // every earlier lane's copies out of the send buffers (this call uses all rows of them)
      send(c, 0, L.send1, kernels::muse_rs_quant(fab.compute(static_cast<size_t>(c)), cs[static_cast<size_t>(c)].df_part, m, D, c, L.send1, nullptr));
    }
    for (int c = 0; c < C; ++c) {
      LaneCard &L = lx[static_cast<size_t>(c)];
      sycl::queue &q = fab.compute(static_cast<size_t>(c));
      kernels::muse_lane_wait3(q, L.flags + rs_flag_off(0, par, 0, 0), c, val, lane_err(c));
      send(c, 1, L.send2, kernels::muse_rs_sum(q, cs[static_cast<size_t>(c)].df_part, m, D, c, L.recv1[par], L.send2, nullptr));
    }
    for (int c = 0; c < C; ++c) {
      LaneCard &L = lx[static_cast<size_t>(c)];
      sycl::queue &q = fab.compute(static_cast<size_t>(c));
      kernels::muse_lane_wait3(q, L.flags + rs_flag_off(1, par, 0, 0), c, val, lane_err(c));
      kernels::muse_rs_out(q, L.send2, L.recv2[par], c, m, D, cs[static_cast<size_t>(c)].df_t);
    }
    return true;
  }

  struct RunSpec {
    int part_l0 = 0, part_l1 = -1;         // XEN_MUSE_PARTS: run layers [part_l0, part_l1) of a split call (-1: a whole call)
    int n_segs = 1;
    int seg_m = 1;
    int feat_mode = 0;               // 0 = none, 1 = prefill_features, 2 = step_features
    bool decode_head = false;        // true = head + softcap + device argmax on all rows; false = last_row -> row_host
    bool multi_slot = false;         // true = use row_slots_d / row_pos_d / row_rope_pos_d + seg_rec_d
    bool is_tree = false;
    bool is_verify = false;
    int slot0 = 0;                   // slot index when !multi_slot
    const int32_t *tokens = nullptr; // [n_segs * seg_m]
    const int *seg_slots = nullptr;       // [n_segs] (when multi_slot)
    const int64_t *seg_p0 = nullptr;      // [n_segs] (when multi_slot)
    const uint64_t *seg_trees = nullptr;  // [n_segs] (when multi_slot && is_tree)
    const int32_t *row_rope_pos = nullptr;  // [n_segs * seg_m] (when multi_slot && is_tree)
    const std::vector<ImageEmbedSpan> *img_spans = nullptr;  // host bf16 image embeddings injected into S.res after embed_norm
    int layer_begin = 0, layer_end = -1;  // [begin, end); -1 = the last layer
    PrefillCall *part = nullptr;          // split prompt's saved fused-QAT readiness and private draft features
  };

  // Run one forward pass: either a single-slot prefill / --slots 1 step (multi_slot=false) or a batched multi-slot
  // decode / speculative verify of n_segs segments x seg_m rows (multi_slot=true, n_segs * seg_m <= step_rows).
  void run(const RunSpec &sp) {
    const int D = cfg.hidden, H = cfg.heads, HD = cfg.head_dim, V = cfg.vocab;
    const bool tp_col = (C > 1 && !row_split);
    const int Hl = tp_col ? H / C : H, KVHl = kv_heads_local();
    const int QDl = Hl * HD, KVDl = KVHl * HD;
    const int Vl = tp_col ? V / C : V;
    // XEN_MUSE_PARTS: a part of a split call runs layers [pl0, pl1) on the wave path (the embedding in the first part, the head in the last)
    const bool parted = sp.part_l1 >= 0;
    const int pl0 = parted ? sp.part_l0 : 0, pl1 = parted ? sp.part_l1 : cfg.layers;
    const bool part_more = parted && pl1 < cfg.layers;
    if (parted && (sp.multi_slot || sp.decode_head || pl0 < 0 || pl1 <= pl0 || pl1 > cfg.layers))
      fail("run: invalid split call part " + std::to_string(pl0) + ".." + std::to_string(pl1));
    PartSwap pswap(*this, parted);
    const int rows = sp.n_segs * sp.seg_m;
    const int layer_end = sp.layer_end < 0 ? cfg.layers : sp.layer_end;
    if (sp.layer_begin < 0 || sp.layer_begin >= layer_end || layer_end > cfg.layers) fail("run: invalid layer part");
    const bool final_part = layer_end == cfg.layers;
    if (!final_part && !sp.part) fail("run: partial layers require a pending prefill");
    if (rows < 1 || rows > rows_max) fail("run: rows " + std::to_string(rows) + " outside 1.." + std::to_string(rows_max));
    if (sp.multi_slot && (sp.n_segs < 1 || sp.n_segs > (step_rows > 16 ? 16 : 8) || sp.seg_m < 1 || sp.seg_m > 16 || rows > step_rows))
      fail("run: invalid multi_slot shape " + std::to_string(sp.n_segs) + "x" + std::to_string(sp.seg_m));
    const int64_t pos0_single = sp.multi_slot ? 0 : pos[static_cast<size_t>(sp.slot0)];
    const bool dec_i8 = sp.decode_head && !sp.multi_slot && kv_i8 && kernels::gqa_muse_dec_i8(rows, pos0_single);
    const bool rs = row_split && rows > 1;
    const bool do_p = prof && !rs && (rows <= 32 || std::getenv("XEN_MUSE_PROF_PF") != nullptr);  // XEN_MUSE_PROF_PF: phase-profile prefill chunks too (sync per phase)
    const bool tap0 = debug && !sp.multi_slot && pos0_single == 0;
    const bool fuse_norm = !std::getenv("XEN_MUSE_NO_FUSE_NORM") && !(tap0 && std::getenv("XEN_MUSE_TAP_DIR"));
    const bool fuse_pair_norm = fuse_norm && !rs && !std::getenv("XEN_MUSE_NO_FUSE_PAIR_NORM") && !tap0 && (D % 256 == 0) && (D / 256 <= 64);
    ProfAcc &PA = sp.decode_head ? p_ver : p_dec;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto sync_q = [&](int c) { fab.compute(static_cast<size_t>(c)).wait(); };
    auto t_step0 = now(), t0 = t_step0;
    const bool graft_on = (graft != nullptr && !rs && graft->alpha() != 0.0f);
    static const bool kvqsa_graphs = [] { const char *e = std::getenv("XEN_MUSE_KVQSA_GRAPHS"); return !e || std::string(e) != "0"; }();
    const bool use_graph = sp.decode_head && graphs_on &&
                           (!kvqsa || (kvqsa_graphs && rows <= MuseKvQsa::kMaxDecodeRows && sp.n_segs <= MuseKvQsa::kMaxSegments)) &&
                           rows <= head_rows &&
                           (!graft_on || rows <= graft->max_rows()) && !rs && !do_p && !debug && !mix_on &&
                           (!sp.img_spans || sp.img_spans->empty()) &&
                           (sp.multi_slot || pos0_single > 0);
    for (int c = 0; c < C; ++c) {
      CardState &S = cs[static_cast<size_t>(c)];
      const int r0 = rs ? (c == 0 ? 0 : rows / 2) : 0;
      const int cnt = rs ? (c == 0 ? rows / 2 : rows - rows / 2) : rows;
      S.row0 = r0;
      S.rows_c = cnt;
      sycl::queue &q = fab.compute(static_cast<size_t>(c));
      if (sp.multi_slot) {
        std::memcpy(S.ids_h, sp.tokens, static_cast<size_t>(cnt) * sizeof(int32_t));
        std::memset(S.seg_rec_h, 0, static_cast<size_t>(sp.n_segs) * kernels::kSegRec * sizeof(int32_t));
        for (int s = 0; s < sp.n_segs; ++s) {
          int32_t *sr = S.seg_rec_h + static_cast<size_t>(s) * kernels::kSegRec;
          sr[kernels::kSegPos] = static_cast<int32_t>(sp.seg_p0[s]);
          sr[kernels::kSegSlot] = static_cast<int32_t>(sp.seg_slots[s]);
          if (sp.is_tree && sp.seg_trees && sp.seg_trees[s] != 0)
            kernels::rec_word_set(sr, kernels::kSegTree, kernels::kSegTreeHi, sp.seg_trees[s]);
          for (int j = 0; j < sp.seg_m; ++j) {
            const int r = s * sp.seg_m + j;
            S.row_slots_h[r] = static_cast<int32_t>(sp.seg_slots[s]);
            S.row_pos_h[r] = static_cast<int32_t>(sp.seg_p0[s] + j);
          }
        }
        q.memcpy(S.ids_d, S.ids_h, static_cast<size_t>(cnt) * sizeof(int32_t));
        q.memcpy(S.row_slots_d, S.row_slots_h, static_cast<size_t>(cnt) * sizeof(int32_t));
        q.memcpy(S.row_pos_d, S.row_pos_h, static_cast<size_t>(cnt) * sizeof(int32_t));
        if (sp.is_tree && sp.row_rope_pos) {
          std::memcpy(S.row_rope_pos_h, sp.row_rope_pos, static_cast<size_t>(cnt) * sizeof(int32_t));
          q.memcpy(S.row_rope_pos_d, S.row_rope_pos_h, static_cast<size_t>(cnt) * sizeof(int32_t));
        }
        q.memcpy(S.seg_rec_d, S.seg_rec_h, static_cast<size_t>(sp.n_segs) * kernels::kSegRec * sizeof(int32_t));
      } else {
        const int32_t pos32 = static_cast<int32_t>(pos0_single + r0);
        if (sp.decode_head && cnt <= std::max({16, head_rows, copy_max_rows}) && !rs) {
          std::memcpy(S.ids_h, sp.tokens + r0, static_cast<size_t>(cnt) * sizeof(int32_t));
          S.pos_h[0] = pos32;
          q.memcpy(S.ids_d, S.ids_h, static_cast<size_t>(cnt) * sizeof(int32_t));
          q.memcpy(S.pos_word_d, S.pos_h, sizeof(int32_t));
        } else if (pl0 == 0) {  // (a split call's later parts: the embedding ran in its first part)
          q.memcpy(S.ids_d, sp.tokens + r0, static_cast<size_t>(cnt) * sizeof(int32_t)).wait();
          q.memcpy(S.pos_word_d, &pos32, sizeof(int32_t)).wait();
        }
      }
    }
    if (do_p) { auto t1 = now(); PA.host_wait_ms += ms(t0, t1); t0 = t1; }
    const int lr = rs ? 1 : 0;  // the card holding the last row (TP1: card 0 = the whole step)
    CardState &L = cs[static_cast<size_t>(lr)];
    const int last_row = L.rows_c - 1;
    auto submit_body = [&](bool in_graph, int l_lo, int l_hi) {
      if (l_lo == 0 && pl0 == 0) {
        for (int c = 0; c < C; ++c) {
          CardState &S = cs[static_cast<size_t>(c)];
          sycl::queue &q = fab.compute(static_cast<size_t>(c));
          if (S.embed_m.valid()) mix::embed_norm_q8(q, S.embed_m, S.ids_d, S.rows_c, cfg.rms_eps, S.res);
          else gpu::embed_norm(q, S.embed, S.ids_d, S.rows_c, cfg.rms_eps, S.res);
        }
        if (sp.img_spans && !sp.img_spans->empty()) {
          for (int c = 0; c < C; ++c) {
            CardState &S = cs[static_cast<size_t>(c)];
            sycl::queue &q = fab.compute(static_cast<size_t>(c));
            for (const ImageEmbedSpan &is : *sp.img_spans) {
              const int lo = std::max(is.row0, S.row0);
              const int hi = std::min(is.row0 + is.len, S.row0 + S.rows_c);
              if (hi > lo) {
                const int off_in = lo - is.row0;
                const int off_out = lo - S.row0;
                sycl::event ev = q.memcpy(S.res + static_cast<size_t>(off_out) * D,
                                          is.data + static_cast<size_t>(off_in) * D,
                                          static_cast<size_t>(hi - lo) * D * sizeof(bf16));
                img_copies.push_back(ImageCopy{std::move(ev), is.hold});
              }
            }
          }
        }
        if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.embed_ms += ms(t0, t1); t0 = t1; }
        if (tap0) tap("embed", cs[0].res, static_cast<size_t>(cs[0].rows_c) * D, true);
      }
    auto can_qat_qkvg = [&](int c, int layer_idx) -> bool {
      const CardState &S = cs[static_cast<size_t>(c)];
      const LayerW &w = S.layers[static_cast<size_t>(layer_idx)];
      return qat_used(S.rows_c) && qat_onednn && w.qkvg4.corr != nullptr && !w.q_m.valid() &&
             S.qat_aq != nullptr && S.qat_sa != nullptr && S.qat_rs != nullptr;
    };
    auto can_qat_mlp = [&](int c, int layer_idx) -> bool {
      const CardState &S = cs[static_cast<size_t>(c)];
      const LayerW &w = S.layers[static_cast<size_t>(layer_idx)];
      return qat_used(S.rows_c) && qat_onednn && w.mlp_gu4.corr != nullptr && !w.mlp_gu_m.valid() &&
             S.qat_aq != nullptr && S.qat_sa != nullptr && S.qat_rs != nullptr;
    };
    auto can_qat_head = [&](int c) -> bool {
      const CardState &S = cs[static_cast<size_t>(c)];
      return sp.decode_head && S.rows_c > 0 && S.rows_c == rows && qat_head && qat_onednn && S.head4.corr != nullptr && !S.head_m.valid() &&
             S.qat_aq != nullptr && S.qat_sa != nullptr && S.qat_rs != nullptr;
    };
    std::array<bool, 4> qat_ready_qkvg = sp.part ? sp.part->qat_ready : std::array<bool, 4>{};
    std::array<bool, 4> qat_ready_head = {false, false, false, false};
    const int ng_pad_D = ((D / 256) + 15) & ~15;

    // ---- wavefront prefill (XEN_MUSE_PF_WAVE=N): N row lanes each advance through every layer on their own; lane i's stage runs `skew`
    // stages behind lane i-1, so one lane's PCIe exchange hides under the other lanes' GEMM / attention. Per layer, 9 stages:
    //   0 qkvg GEMM   1 qk_prep + attention + gate   2 o GEMM + quant + send1   3 wait1 + pair requant + send2   4 wait2 + tail (post-norm, rmsnorm, prequant)
    //   5 gate/up GEMM + swiglu   6 down GEMM + quant + send1   7 wait1 + requant + send2   8 wait2 + tail
    // Two cards need one hop: stages 3 and 7 are empty and the tail waits for the first hop's rows.
    // Each lane owns a private qat_aq/sa/rs region (row r0 at r0 * maxK) so no lane's prequant aliases another lane's GEMM input.
    const bool wave_ok = !graft_on && (C == 2 || C == 4) && l_lo == 0 && l_hi == cfg.layers && wave_n > 0 && lane_n > 0 && tp_col && fuse_pair_norm && rows >= 256 && !do_p && !tap0 && !debug && !sp.decode_head &&
        !sp.multi_slot && !sp.is_tree && qat_used(rows) && [&] {
          for (int l = 0; l < cfg.layers; ++l)
            for (int c = 0; c < C; ++c) {
              const LayerW &w = cs[static_cast<size_t>(c)].layers[static_cast<size_t>(l)];
              if (!(can_qat_qkvg(c, l) && can_qat_mlp(c, l) && w.o4.w && w.o4.corr && !w.o_m.valid() && w.down4.w && w.down4.corr && !w.mlp_down_m.valid() &&
                    w.mlp_gu4.w && w.mlp_gu4.corr && !w.mlp_gu_m.valid() && w.qkvg4.w && w.qkvg4.corr))
                return false;
            }
          return true; }();
    if (parted && !wave_ok) fail("run: a split call needs the wave prefill path (XEN_MUSE_PF_LANES/WAVE, TP4 QAT, >= 256 rows)");
    if (wave_ok) {
      const std::vector<int> cut = wave_cuts(rows);
      const int N = static_cast<int>(cut.size()) - 1;
      lanes_ran = true;
      // a split call keeps its first part's flag base (the parts' flag values are the whole call's)
      if (pl0 == 0) lane_flags_refresh();
      const uint32_t ubase = pl0 == 0 ? lane_use : part.ubase;
      if (pl0 == 0) {
        lane_use += 2u * static_cast<uint32_t>(cfg.layers);
        pf_parity += 2u * static_cast<uint32_t>(cfg.layers);
        if (parted) part.ubase = ubase;
      }
      const size_t B = lane_stride_b;
      const size_t ngD = static_cast<size_t>(D) / 256;
      int nfeat = 0;
      for (int x : feat_of) nfeat += x >= 0;
      const size_t fcols = static_cast<size_t>(nfeat) * static_cast<size_t>(D) / static_cast<size_t>(C);
      const int QKVGl_w = 2 * QDl + 2 * KVDl;
      for (int c = 0; c < (pl0 == 0 ? C : 0); ++c) {
        int32_t hp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < N; ++i) hp[i] = static_cast<int32_t>(pos0_single + cut[static_cast<size_t>(i)]);
        fab.compute(static_cast<size_t>(c)).memcpy(lx[static_cast<size_t>(c)].pos, hp, sizeof(hp)).wait();
      }
      auto maxK = [&](int c) { return static_cast<size_t>(std::max({D, QDl, mlp_il[static_cast<size_t>(c)]})); };
      auto aqp = [&](int c, int r0) { return cs[static_cast<size_t>(c)].qat_aq + static_cast<size_t>(r0) * maxK(c); };
      auto sap = [&](int c, int r0) { return cs[static_cast<size_t>(c)].qat_sa + static_cast<size_t>(r0) * (maxK(c) / 256); };
      auto rsp = [&](int c, int r0) { return cs[static_cast<size_t>(c)].qat_rs + static_cast<size_t>(r0) * (((maxK(c) / 256) + 15) & ~static_cast<size_t>(15)); };
      const bool rs_x = pf_rs(), b16 = pf_b16();
      auto wgemm = [&](sycl::queue &q, int c, int r0, int m, const QatMat &w, float *base, int ld) {
        if (b16)
          kernels::onednn_qat_g256_gemm_b16(q, gemm_rows(m, r0), w.n, w.k, aqp(c, r0), sap(c, r0), rsp(c, r0), w.w, w.s, w.corr,
                                                        reinterpret_cast<bf16 *>(base) + static_cast<size_t>(r0) * ld, ld);
        else
          kernels::onednn_qat_g256_gemm(q, gemm_rows(m, r0), w.n, w.k, aqp(c, r0), sap(c, r0), rsp(c, r0), w.w, w.s, w.corr,
                                                    base + static_cast<size_t>(r0) * ld, ld);
      };
      auto rs_send = [&](int c, int hop, int i, int r0, int m, uint32_t use, const uint8_t *src, sycl::event e) {
        LaneCard &L = lx[static_cast<size_t>(c)];
        const int par = static_cast<int>(use & 1u);
        const size_t qb = static_cast<size_t>(m) * (B / 4), at = static_cast<size_t>(r0) * B;
        for (int k = 1; k < 4; ++k) {  // c ^ 1, c ^ 2, c ^ 3: at any time the four cards' copies go to four different cards
          const int p = c ^ k;
          LaneCard &P = lx[static_cast<size_t>(p)];
          e = L.side->memcpy((hop ? P.recv2[par] : P.recv1[par]) + at + static_cast<size_t>(c) * qb, src + at + static_cast<size_t>(hop ? c : p) * qb, qb, e);
          L.side->memcpy(P.flags + rs_flag_off(hop, par, i, c), L.tab + static_cast<size_t>(use % 4094u + 1u) * 4, 16);
        }
        return e;
      };
      auto send1 = [&](int c, int i, int r0, int m, uint32_t use) {
        CardState &S = cs[static_cast<size_t>(c)];
        if (rs_x) {
          LaneCard &L = lx[static_cast<size_t>(c)];
          sycl::event e = b16 ? kernels::muse_rs_quant(fab.compute(static_cast<size_t>(c)), reinterpret_cast<const bf16 *>(S.o_f) + static_cast<size_t>(r0) * D, m, D, c,
                                                 L.send1 + static_cast<size_t>(r0) * B, L.have1[i] ? &L.ev1[i] : nullptr)
                                                 : kernels::muse_rs_quant(fab.compute(static_cast<size_t>(c)), S.o_f + static_cast<size_t>(r0) * D, m, D, c,
                                                 L.send1 + static_cast<size_t>(r0) * B, L.have1[i] ? &L.ev1[i] : nullptr);
          L.ev1[i] = rs_send(c, 0, i, r0, m, use, L.send1, e);
          L.have1[i] = true;
          return;
        }
        LaneCard &L = lx[static_cast<size_t>(c)], &P = lx[static_cast<size_t>(c ^ 1)];
        const int par = static_cast<int>(use & 1u);
        const uint32_t val = use % 4094u + 1u;
        sycl::queue &q = fab.compute(static_cast<size_t>(c));
        uint8_t *blob = L.send1 + static_cast<size_t>(r0) * B;
        const sycl::event *dep = L.have1[i] ? &L.ev1[i] : nullptr;
        sycl::event e1 = b16 ? kernels::muse_lane_quant(q, reinterpret_cast<const bf16 *>(S.o_f) + static_cast<size_t>(r0) * D, m, D, blob, dep)
                             : kernels::muse_lane_quant(q, S.o_f + static_cast<size_t>(r0) * D, m, D, blob, dep);
        L.ev1[i] = L.side->memcpy(P.recv1[par] + static_cast<size_t>(r0) * B, L.send1 + static_cast<size_t>(r0) * B, static_cast<size_t>(m) * B, e1);
        L.side->memcpy(P.flags + lane_flag_off(0, par, i), L.tab + static_cast<size_t>(val) * 4, 16);  // (in-order queue: the flag lands after the rows)
        L.have1[i] = true;
      };
      auto mid = [&](int c, int i, int r0, int m, uint32_t use) {
        if (C == 2) return;
        CardState &S = cs[static_cast<size_t>(c)];
        LaneCard &L = lx[static_cast<size_t>(c)], &O = lx[static_cast<size_t>(c ^ 2)];
        sycl::queue &q = fab.compute(static_cast<size_t>(c));
        const int par = static_cast<int>(use & 1u);
        const uint32_t val = use % 4094u + 1u;
        if (rs_x) {
          kernels::muse_lane_wait3(q, L.flags + rs_flag_off(0, par, i, 0), c, val, lane_err(c));
          sycl::event e = b16 ? kernels::muse_rs_sum(q, reinterpret_cast<const bf16 *>(S.o_f) + static_cast<size_t>(r0) * D, m, D, c, L.recv1[par] + static_cast<size_t>(r0) * B,
                                               L.send2 + static_cast<size_t>(r0) * B, L.have2[i] ? &L.ev2[i] : nullptr)
                                                 : kernels::muse_rs_sum(q, S.o_f + static_cast<size_t>(r0) * D, m, D, c, L.recv1[par] + static_cast<size_t>(r0) * B,
                                               L.send2 + static_cast<size_t>(r0) * B, L.have2[i] ? &L.ev2[i] : nullptr);
          L.ev2[i] = rs_send(c, 1, i, r0, m, use, L.send2, e);
          L.have2[i] = true;
          return;
        }
        kernels::muse_lane_wait(q, L.flags + lane_flag_off(0, par, i), val, lane_err(c));
        sycl::event e2 = kernels::muse_lane_pair_requant(q, m, D, L.send1 + static_cast<size_t>(r0) * B, L.recv1[par] + static_cast<size_t>(r0) * B,
                                                         L.send2 + static_cast<size_t>(r0) * B, L.have2[i] ? &L.ev2[i] : nullptr);
        L.ev2[i] = L.side->memcpy(O.recv2[par] + static_cast<size_t>(r0) * B, L.send2 + static_cast<size_t>(r0) * B, static_cast<size_t>(m) * B, e2);
        L.side->memcpy(O.flags + lane_flag_off(1, par, i), L.tab + static_cast<size_t>(val) * 4, 16);  // (in-order queue: the flag lands after the rows)
        L.have2[i] = true;
      };
      auto tail = [&](int c, int i, int r0, int m, uint32_t use, const LaneTail &tl) {
        CardState &S = cs[static_cast<size_t>(c)];
        LaneCard &L = lx[static_cast<size_t>(c)];
        sycl::queue &q = fab.compute(static_cast<size_t>(c));
        const int par = static_cast<int>(use & 1u);
        const uint32_t val = use % 4094u + 1u;
        if (rs_x) {
          kernels::muse_lane_wait3(q, L.flags + rs_flag_off(1, par, i, 0), c, val, lane_err(c));
          kernels::muse_rs_post_norm_rmsnorm_qat(
              q, L.send2 + static_cast<size_t>(r0) * B, L.recv2[par] + static_cast<size_t>(r0) * B, c, S.res + static_cast<size_t>(r0) * D, tl.post, tl.next, D,
              cfg.post_norm_eps, cfg.rms_eps, m, tl.centered, tl.write_xn ? S.xn + static_cast<size_t>(r0) * D : nullptr,
              tl.qat ? aqp(c, r0) : nullptr, tl.qat ? sap(c, r0) : nullptr, tl.qat ? rsp(c, r0) : nullptr, ng_pad_D);
          return;
        }
        const uint8_t *own = C == 4 ? L.send2 : L.send1, *peer = C == 4 ? L.recv2[par] : L.recv1[par];
        kernels::muse_lane_wait(q, L.flags + lane_flag_off(C == 4 ? 1 : 0, par, i), val, lane_err(c));
        kernels::muse_lane_post_norm_rmsnorm_qat(
            q, own + static_cast<size_t>(r0) * B, peer + static_cast<size_t>(r0) * B, S.res + static_cast<size_t>(r0) * D, tl.post, tl.next, D,
            cfg.post_norm_eps, cfg.rms_eps, m, tl.centered, tl.write_xn ? S.xn + static_cast<size_t>(r0) * D : nullptr,
            tl.qat ? aqp(c, r0) : nullptr, tl.qat ? sap(c, r0) : nullptr, tl.qat ? rsp(c, r0) : nullptr, ng_pad_D);
        (void)ngD;
      };
      auto stage = [&](int i, int l, int k) {
        const int r0 = cut[static_cast<size_t>(i)], m = cut[static_cast<size_t>(i) + 1] - r0;
        if (m <= 0) return;
        const bool local = cfg.local[static_cast<size_t>(l)] != 0;
        const uint32_t use = ubase + 2u * static_cast<uint32_t>(l) + (k >= 5 ? 1u : 0u);
        for (int c = 0; c < C; ++c) {
          CardState &S = cs[static_cast<size_t>(c)];
          LayerW &w = S.layers[static_cast<size_t>(l)];
          sycl::queue &q = fab.compute(static_cast<size_t>(c));
          const int Il_c = mlp_il[static_cast<size_t>(c)];
          switch (k) {
            case 0: {
              if (l == 0) {
                gpu::rmsnorm_rows(q, S.res + static_cast<size_t>(r0) * D, w.in_norm, D, cfg.rms_eps, m, S.xn + static_cast<size_t>(r0) * D, true);
                kernels::onednn_qat_g256_quant_rowsum(q, S.xn + static_cast<size_t>(r0) * D, m, D, aqp(c, r0), sap(c, r0), rsp(c, r0));
              } else if (dflash && sp.feat_mode != 0 && feat_of[static_cast<size_t>(l - 1)] >= 0) {
                bf16 *fd = parted && S.pf_feat ? S.pf_feat : sp.feat_mode == 1 ? dflash->prefill_features(c) : dflash->step_features(c);
                dflash->capture(c, q, feat_of[static_cast<size_t>(l - 1)], S.res + static_cast<size_t>(r0) * D, m, fd + static_cast<size_t>(r0) * fcols);
              }
              if (kvqsa) {
                const int gi = kvqsa->global_index(l);
                if (gi >= 0) kvqsa->prefill_keys(c, q, gi, sp.slot0, pos0_single + r0, m, S.xn + static_cast<size_t>(r0) * D);
              }
              wgemm(q, c, r0, m, w.qkvg4, S.qkvg_f, QKVGl_w);
              break;
            }
            case 1: {
              const float *q_ptr = S.qkvg_f + static_cast<size_t>(r0) * QKVGl_w;
              const bf16 *q_b16 = reinterpret_cast<const bf16 *>(S.qkvg_f) + static_cast<size_t>(r0) * QKVGl_w;
              const float *k_ptr = q_ptr + QDl, *v_ptr = q_ptr + QDl + KVDl;
              bf16 *qb = S.q_b + static_cast<size_t>(r0) * QDl, *ab = S.attn_b + static_cast<size_t>(r0) * QDl;
              const int spg = S.slot_pages[static_cast<size_t>(l)];
              const int sid = sp.slot0;
              const int32_t *pt = local ? nullptr : S.page_table_glob;
              const int32_t *posw = lx[static_cast<size_t>(c)].pos + i;
              const bool lay_i4 = layer_is_i4(l), lay_i8 = layer_is_i8(l);
              if (lay_i4)
                b16 ? gpu::qk_prep_i4(q, q_b16, q_b16 + QDl, q_b16 + QDl + KVDl, qb, S.kv_k4[static_cast<size_t>(l)], S.kv_v4[static_cast<size_t>(l)], S.kv_ks4[static_cast<size_t>(l)],
                                S.kv_vs4[static_cast<size_t>(l)], m, pos0_single + r0, S.inv_freq, Hl, KVHl, HD, cfg.qk_scale, cfg.rms_eps, local,
                                S.ring_pages[static_cast<size_t>(l)], posw, nullptr, QKVGl_w, QKVGl_w, QKVGl_w, sid, spg, nullptr, nullptr, nullptr, pt)
                    : gpu::qk_prep_i4(q, q_ptr, k_ptr, v_ptr, qb, S.kv_k4[static_cast<size_t>(l)], S.kv_v4[static_cast<size_t>(l)], S.kv_ks4[static_cast<size_t>(l)],
                                S.kv_vs4[static_cast<size_t>(l)], m, pos0_single + r0, S.inv_freq, Hl, KVHl, HD, cfg.qk_scale, cfg.rms_eps, local,
                                S.ring_pages[static_cast<size_t>(l)], posw, nullptr, QKVGl_w, QKVGl_w, QKVGl_w, sid, spg, nullptr, nullptr, nullptr, pt);
              else if (lay_i8)
                b16 ? gpu::qk_prep_i8(q, q_b16, q_b16 + QDl, q_b16 + QDl + KVDl, qb, S.kv_k8[static_cast<size_t>(l)], S.kv_v8[static_cast<size_t>(l)], S.kv_ks[static_cast<size_t>(l)],
                                S.kv_vs[static_cast<size_t>(l)], m, pos0_single + r0, S.inv_freq, Hl, KVHl, HD, cfg.qk_scale, cfg.rms_eps, local,
                                S.ring_pages[static_cast<size_t>(l)], posw, nullptr, QKVGl_w, QKVGl_w, QKVGl_w, sid, spg, nullptr, nullptr, nullptr, pt)
                    : gpu::qk_prep_i8(q, q_ptr, k_ptr, v_ptr, qb, S.kv_k8[static_cast<size_t>(l)], S.kv_v8[static_cast<size_t>(l)], S.kv_ks[static_cast<size_t>(l)],
                                S.kv_vs[static_cast<size_t>(l)], m, pos0_single + r0, S.inv_freq, Hl, KVHl, HD, cfg.qk_scale, cfg.rms_eps, local,
                                S.ring_pages[static_cast<size_t>(l)], posw, nullptr, QKVGl_w, QKVGl_w, QKVGl_w, sid, spg, nullptr, nullptr, nullptr, pt);
              else
                gpu::qk_prep(q, q_ptr, k_ptr, v_ptr, qb, S.kv_k[static_cast<size_t>(l)], S.kv_v[static_cast<size_t>(l)], m, pos0_single + r0, S.inv_freq, Hl, KVHl,
                             HD, cfg.qk_scale, cfg.rms_eps, local, S.ring_pages[static_cast<size_t>(l)], nullptr, nullptr, posw, nullptr, QKVGl_w, QKVGl_w,
                             QKVGl_w, sid, spg, nullptr, nullptr, nullptr, pt);
              kernels::GqaShape as;
              as.hidden = D; as.q_heads = Hl; as.kv_heads = KVHl; as.cards = 1; as.card = 0; as.eps = cfg.rms_eps;
              as.kv = lay_i4 ? kernels::QsaKv::i4 : lay_i8 ? kernels::QsaKv::i8 : kernels::QsaKv::bf16;
              as.head_dim = HD; as.gate = false; as.qk_norm = true; as.norm_plus1 = false; as.rot = local ? HD : 0;
              as.window = local ? static_cast<int>(cfg.sliding_window) : 0;
              kernels::GqaCache gc;
              if (lay_i4) {
                gc.k = S.kv_k4[static_cast<size_t>(l)]; gc.v = S.kv_v4[static_cast<size_t>(l)];
                gc.ks = reinterpret_cast<float *>(S.kv_ks4[static_cast<size_t>(l)]); gc.vs = reinterpret_cast<float *>(S.kv_vs4[static_cast<size_t>(l)]);
              } else if (lay_i8) {
                gc.k = reinterpret_cast<uint8_t *>(S.kv_k8[static_cast<size_t>(l)]); gc.v = reinterpret_cast<uint8_t *>(S.kv_v8[static_cast<size_t>(l)]);
                gc.ks = S.kv_ks[static_cast<size_t>(l)]; gc.vs = S.kv_vs[static_cast<size_t>(l)];
              } else {
                gc.k = reinterpret_cast<uint8_t *>(S.kv_k[static_cast<size_t>(l)]); gc.v = reinterpret_cast<uint8_t *>(S.kv_v[static_cast<size_t>(l)]);
              }
              const int32_t *pt_base = local ? S.page_table_loc : S.page_table_glob;
              gc.max_tokens = static_cast<int>(max_ctx);
              gc.ring_pages = S.ring_pages[static_cast<size_t>(l)];
              gc.pages = pt_base + static_cast<size_t>(sp.slot0) * spg;
              gc.slot_pages = 0;
              kernels::gqa_attn_fa_muse(q, as, m, gc, posw, reinterpret_cast<const kernels::gqa_bf16 *>(qb), reinterpret_cast<kernels::gqa_bf16 *>(ab), local,
                                        nullptr, nullptr, 0, nullptr, nullptr);
              if (lay_i4)
                b16 ? gpu::gate_apply_unrot128_strided_qat_prequant(q, ab, q_b16 + QDl + 2 * KVDl, m, QDl, QKVGl_w, aqp(c, r0), sap(c, r0), rsp(c, r0))
                    : gpu::gate_apply_unrot128_strided_qat_prequant(q, ab, q_ptr + QDl + 2 * KVDl, m, QDl, QKVGl_w, aqp(c, r0), sap(c, r0), rsp(c, r0));
              else
                b16 ? gpu::gate_apply_strided_qat_prequant(q, ab, q_b16 + QDl + 2 * KVDl, m, QDl, QKVGl_w, aqp(c, r0), sap(c, r0), rsp(c, r0))
                    : gpu::gate_apply_strided_qat_prequant(q, ab, q_ptr + QDl + 2 * KVDl, m, QDl, QKVGl_w, aqp(c, r0), sap(c, r0), rsp(c, r0));
              break;
            }
            case 2:
              wgemm(q, c, r0, m, w.o4, S.o_f, D);
              send1(c, i, r0, m, use);
              break;
            case 3: mid(c, i, r0, m, use); break;
            case 4: tail(c, i, r0, m, use, LaneTail{w.post_attn, w.pre_ffn, true, true, false}); break;
            case 5:
              wgemm(q, c, r0, m, w.mlp_gu4, S.gu_f, 2 * Il_c);
              b16 ? gpu::swiglu_qat_prequant(q, reinterpret_cast<const bf16 *>(S.gu_f) + static_cast<size_t>(r0) * 2 * Il_c, Il_c, m, aqp(c, r0), sap(c, r0), rsp(c, r0))
                                      : gpu::swiglu_qat_prequant(q, S.gu_f + static_cast<size_t>(r0) * 2 * Il_c, Il_c, m, aqp(c, r0), sap(c, r0), rsp(c, r0));
              break;
            case 6:
              wgemm(q, c, r0, m, w.down4, S.o_f, D);
              send1(c, i, r0, m, use);
              break;
            case 7: mid(c, i, r0, m, use); break;
            case 8: {
              const bool next_is_layer = (l + 1 < cfg.layers);
              const bf16 *next_norm = next_is_layer ? S.layers[static_cast<size_t>(l + 1)].in_norm : S.final_norm;
              const bool dq = next_is_layer;  // can_qat_qkvg(c, l + 1) holds for every layer on this path; no head prequant (no decode_head)
              const bool keep_xn_w = next_is_layer && kvqsa && kvqsa->global_index(l + 1) >= 0;
              tail(c, i, r0, m, use, LaneTail{w.post_ffn, next_norm, next_is_layer, dq, !dq || keep_xn_w});
              break;
            }
          }
        }
      };
      static const bool wtime = std::getenv("XEN_MUSE_PF_WAVE_TIME") != nullptr;
      const auto tw0 = std::chrono::steady_clock::now();
      const int T0 = pl0 * 9, T = (pl1 - pl0) * 9;  // the call's (a split call's part: its layers') stages
      for (int g = 0; g < T + (N - 1) * wave_skew; ++g)
        for (int i = 0; i < N; ++i) {
          const int st = g - i * wave_skew;
          if (st >= 0 && st < T) stage(i, (T0 + st) / 9, (T0 + st) % 9);
        }
      if (wtime) {
        const auto tw1 = std::chrono::steady_clock::now();
        for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait();
        const auto tw2 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "wave: rows %d lanes %d issue %.1f ms, drain %.1f ms, total %.1f ms\n", rows, N,
                     std::chrono::duration<double, std::milli>(tw1 - tw0).count(), std::chrono::duration<double, std::milli>(tw2 - tw1).count(),
                     std::chrono::duration<double, std::milli>(tw2 - tw0).count());
      }
    }
    for (int l = l_lo; l < (wave_ok ? 0 : l_hi); ++l) {
      const bool local = cfg.local[static_cast<size_t>(l)] != 0;
      const bool lane_here = lane_n > 0 && tp_col && fuse_pair_norm && rows >= (host_lanes ? 33 : 256) && !do_p && !tap0 && !debug && !sp.decode_head && qat_used(rows) &&
          [&] { for (int c = 0; c < C; ++c) { const LayerW &w = cs[static_cast<size_t>(c)].layers[static_cast<size_t>(l)];
                  if (!(w.o4.w && w.o4.corr && !w.o_m.valid() && w.down4.w && w.down4.corr && !w.mlp_down_m.valid())) return false; } return true; }();
      // res holds layer l - 1's output here: one of the drafter's taps (feature layers 1, 13, 25, 37, 49)
      if (dflash && sp.feat_mode != 0 && l > 0 && feat_of[static_cast<size_t>(l - 1)] >= 0) {
        const int fi = feat_of[static_cast<size_t>(l - 1)];
        for (int c = 0; c < C; ++c) {
          bf16 *fd = sp.part ? split_pf[static_cast<size_t>(c)].features :
                   (sp.feat_mode == 1 ? dflash->prefill_features(c) : dflash->step_features(c));
          dflash->capture(c, fab.compute(static_cast<size_t>(c)), fi, cs[static_cast<size_t>(c)].res, cs[static_cast<size_t>(c)].rows_c, fd);
        }
      }
      if (graft_on && l == 1) {
        if (in_graph) {
          for (int c = 0; c < C; ++c)
            graft->apply_layer1_device(c, fab.compute(static_cast<size_t>(c)), cs[static_cast<size_t>(c)].res,
                                       cs[static_cast<size_t>(c)].rows_c);
        } else if (rows <= graft->max_rows()) {
          graft->upload_staged_all(rows);
          for (int c = 0; c < C; ++c)
            graft->apply_layer1_device(c, fab.compute(static_cast<size_t>(c)), cs[static_cast<size_t>(c)].res,
                                       cs[static_cast<size_t>(c)].rows_c);
        } else {
          std::vector<bf16 *> h_devs(static_cast<size_t>(C));
          for (int c = 0; c < C; ++c) h_devs[static_cast<size_t>(c)] = cs[static_cast<size_t>(c)].res;
          graft->apply_prefill_tiled(h_devs, rows);
        }
      }
      if (do_p) t0 = now();
      if (!fuse_norm || l == 0 || (graft_on && l == 1)) {
        for (int c = 0; c < C; ++c) {
          CardState &S = cs[static_cast<size_t>(c)];
          gpu::rmsnorm_rows(fab.compute(static_cast<size_t>(c)), S.res, S.layers[static_cast<size_t>(l)].in_norm, D, cfg.rms_eps, S.rows_c, S.xn, true);
        }
        if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.rms_ms += ms(t0, t1); t0 = t1; }
      }
      {
        bool ran_pq = false;
        for (int c = 0; c < C; ++c) {
          if (!qat_ready_qkvg[static_cast<size_t>(c)]) {
            qat_prequant(c, cs[static_cast<size_t>(c)].xn, cs[static_cast<size_t>(c)].rows_c, D);
            ran_pq = true;
          }
          qat_ready_qkvg[static_cast<size_t>(c)] = false;
        }
        if (do_p && ran_pq) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.prequant_ms += ms(t0, t1); t0 = t1; }
      }
      const bool dec_ahead = sp.decode_head && rows <= 32 && C == 4 && kv_i4 && fuse_pair_norm && !lane_here && qat_onednn && D % 128 == 0 && cs[0].wire.i8 && cs[0].wire.rs;
      const int QKVGl = 2 * QDl + 2 * KVDl;
      const bool cir = [&] {
        if (!corr_in_readers || C != 4 || !layer_is_i4(l) || !fuse_pair_norm || lane_here || !tp_col || debug || rows > 32 || !sp.decode_head) return false;
        for (int c = 0; c < C; ++c) {
          const CardState &S = cs[static_cast<size_t>(c)];
          const LayerW &w = S.layers[static_cast<size_t>(l)];
          if (!S.qat_rs2 || !S.wire.i8 || !S.wire.rs || S.wire.quad.hop1_inbox[static_cast<size_t>(S.wire.quad.card)] || D != 6656 || !can_qat_qkvg(c, l) || !can_qat_mlp(c, l) || !w.o4.w ||
              !w.o4.corr || w.o_m.valid())
            return false;
        }
        return true;
      }();
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        LayerW &w = S.layers[static_cast<size_t>(l)];
        const int cnt = S.rows_c;
        sycl::queue &q = fab.compute(static_cast<size_t>(c));
        const bool fused_qkvg = can_qat_qkvg(c, l);
        if (fused_qkvg) {
          kernels::onednn_qat_g256_gemm(q, gemm_rows(cnt), w.qkvg4.n, w.qkvg4.k, S.qat_aq, S.qat_sa, S.qat_rs,
                                        w.qkvg4.w, w.qkvg4.s, w.qkvg4.corr, S.qkvg_f, QKVGl);
        } else {
          gemm(c, w.q, &w.q4, &w.q_m, S.xn, S.q_f, cnt, QDl);
          gemm(c, w.k, &w.k4, &w.k_m, S.xn, S.k_f, cnt, KVDl);
          gemm(c, w.v, &w.v4, &w.v_m, S.xn, S.v_f, cnt, KVDl);
          gemm(c, w.gate, &w.gate4, &w.gate_m, S.xn, S.gate_f, cnt, QDl);
        }
      }
      if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.qkvg_ms += ms(t0, t1); t0 = t1; }
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        const int cnt = S.rows_c;
        sycl::queue &q = fab.compute(static_cast<size_t>(c));
        const bool fused_qkvg = can_qat_qkvg(c, l);
        if (tap0 && l == 0 && c == 0) {
          tap("xn", S.xn, static_cast<size_t>(cnt) * D, true);
          if (!fused_qkvg) {
            tap("q_f", S.q_f, static_cast<size_t>(cnt) * QDl, false);
            tap("gate_f", S.gate_f, static_cast<size_t>(cnt) * QDl, false);
          }
        }
        bf16 *pk = nullptr, *pv = nullptr;
        if (row_split && C == 2) {
          pk = cs[static_cast<size_t>(1 - c)].kv_k[static_cast<size_t>(l)];
          pv = cs[static_cast<size_t>(1 - c)].kv_v[static_cast<size_t>(l)];
        }
        const int spg = S.slot_pages[static_cast<size_t>(l)];
        const int32_t *td = (!sp.multi_slot && sp.is_tree) ? S.tree_depths_d : nullptr;
        const int32_t *r_slots = sp.multi_slot ? S.row_slots_d : nullptr;
        const int32_t *r_pos = sp.multi_slot ? S.row_pos_d : nullptr;
        const int32_t *r_rope = (sp.multi_slot && sp.is_tree) ? S.row_rope_pos_d : nullptr;
        const int32_t *pt = local ? nullptr : S.page_table_glob;
        const int sid = sp.multi_slot ? 0 : sp.slot0;
        const float *q_ptr = fused_qkvg ? S.qkvg_f : S.q_f;
        const float *k_ptr = fused_qkvg ? (S.qkvg_f + QDl) : S.k_f;
        const float *v_ptr = fused_qkvg ? (S.qkvg_f + QDl + KVDl) : S.v_f;
        const int ld_qkv = fused_qkvg ? QKVGl : 0;
        if (layer_is_i4(l))
          gpu::qk_prep_i4(q, q_ptr, k_ptr, v_ptr, S.q_b, S.kv_k4[static_cast<size_t>(l)], S.kv_v4[static_cast<size_t>(l)],
                          S.kv_ks4[static_cast<size_t>(l)], S.kv_vs4[static_cast<size_t>(l)], cnt, pos0_single + S.row0, S.inv_freq, Hl, KVHl, HD,
                          cfg.qk_scale, cfg.rms_eps, local, S.ring_pages[static_cast<size_t>(l)], S.pos_word_d, td,
                          ld_qkv, ld_qkv, ld_qkv, sid, spg, r_slots, r_pos, r_rope, pt);
        else if (layer_is_i8(l))
          gpu::qk_prep_i8(q, q_ptr, k_ptr, v_ptr, S.q_b, S.kv_k8[static_cast<size_t>(l)], S.kv_v8[static_cast<size_t>(l)],
                          S.kv_ks[static_cast<size_t>(l)], S.kv_vs[static_cast<size_t>(l)], cnt, pos0_single + S.row0, S.inv_freq, Hl, KVHl, HD,
                          cfg.qk_scale, cfg.rms_eps, local, S.ring_pages[static_cast<size_t>(l)], S.pos_word_d, td,
                          ld_qkv, ld_qkv, ld_qkv, sid, spg, r_slots, r_pos, r_rope, pt);
        else
          gpu::qk_prep(q, q_ptr, k_ptr, v_ptr, S.q_b, S.kv_k[static_cast<size_t>(l)], S.kv_v[static_cast<size_t>(l)], cnt, pos0_single + S.row0, S.inv_freq, Hl, KVHl, HD,
                       cfg.qk_scale, cfg.rms_eps, local, S.ring_pages[static_cast<size_t>(l)], pk, pv, S.pos_word_d, td,
                       ld_qkv, ld_qkv, ld_qkv, sid, spg, r_slots, r_pos, r_rope, pt);
      }
      if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.qkprep_ms += ms(t0, t1); t0 = t1; }
      barrier();  // TP2 row split: both cards' KV rows (own + peer writes) before either attention reads them
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        const int cnt = S.rows_c;
        sycl::queue &q = fab.compute(static_cast<size_t>(c));
        {
          const kernels::L2AheadSet *ah_o = nullptr;
          if (dec_ahead && local && layer_is_i4(l)) {  // (a full layer keeps every core busy; swa8 local layers use int8)
            const LayerW &w = S.layers[static_cast<size_t>(l)];
            kernels::L2AheadSet a;
            if (ahead_b[6] > 0) a.cyc16 = kernels::l2_ahead_pace(ahead_b[6]);
            if (ahead_of(a, w.o4, ahead_b[1], true, 256)) {
              const int kb = static_cast<int>(w.mlp_gu4.k / 2), at = ahead_b[2] / 256 * ahead_b[3], len = (ahead_b[5] / 256 - 1) * ahead_b[3] + 256;
              if (ahead_b[5] >= 256 && at + len <= kb) a.add({w.mlp_gu4.w, kb, static_cast<int>(w.mlp_gu4.n), at, len, ahead_b[3]});
              ah_o = ahead_pool.put(q, a);
            }
          }
          kernels::GqaShape as;
          as.hidden = D;
          as.q_heads = Hl;
          as.kv_heads = KVHl;
          as.cards = 1;
          as.card = 0;
          as.eps = cfg.rms_eps;
          const bool lay_i4 = layer_is_i4(l), lay_i8 = layer_is_i8(l);
          as.kv = lay_i4 ? kernels::QsaKv::i4 : lay_i8 ? kernels::QsaKv::i8 : kernels::QsaKv::bf16;
          as.head_dim = HD;
          as.gate = false;
          as.qk_norm = true;
          as.norm_plus1 = false;
          as.rot = local ? HD : 0;
          as.window = local ? static_cast<int>(cfg.sliding_window) : 0;
          kernels::GqaCache gc;
          if (lay_i4) {
            gc.k = S.kv_k4[static_cast<size_t>(l)];
            gc.v = S.kv_v4[static_cast<size_t>(l)];
            gc.ks = reinterpret_cast<float *>(S.kv_ks4[static_cast<size_t>(l)]);
            gc.vs = reinterpret_cast<float *>(S.kv_vs4[static_cast<size_t>(l)]);
          } else if (lay_i8) {
            gc.k = reinterpret_cast<uint8_t *>(S.kv_k8[static_cast<size_t>(l)]);
            gc.v = reinterpret_cast<uint8_t *>(S.kv_v8[static_cast<size_t>(l)]);
            gc.ks = S.kv_ks[static_cast<size_t>(l)];
            gc.vs = S.kv_vs[static_cast<size_t>(l)];
          } else {
            gc.k = reinterpret_cast<uint8_t *>(S.kv_k[static_cast<size_t>(l)]);
            gc.v = reinterpret_cast<uint8_t *>(S.kv_v[static_cast<size_t>(l)]);
          }
          const int32_t *pt_base = local ? S.page_table_loc : S.page_table_glob;
          const int spg = S.slot_pages[static_cast<size_t>(l)];
          gc.max_tokens = static_cast<int>(max_ctx);
          gc.ring_pages = S.ring_pages[static_cast<size_t>(l)];
          if (sp.multi_slot) {
            gc.pages = pt_base;
            gc.slot_pages = spg;
            kernels::GqaTrainedPrefill qplan{};
            const kernels::GqaTrainedPrefill *qplan_ptr = nullptr;
            if (!local && kvqsa && !rs && sp.n_segs <= MuseKvQsa::kMaxSegments && cnt <= MuseKvQsa::kMaxDecodeRows) {
              const int gi = kvqsa->global_index(l);
              if (gi >= 0) {
                auto tq0 = now();
                qplan = kvqsa->decode_plan_multi(c, q, gi, S.seg_rec_d, sp.n_segs, sp.seg_m, S.xn, sp.is_verify);
                qplan_ptr = &qplan;
                if (do_p) { q.wait(); PA.kvqsa_ms += ms(tq0, now()); t0 = now(); }
              }
            }
            kernels::gqa_attn_fa_muse(q, as, cnt, gc, S.pos_word_d, reinterpret_cast<const kernels::gqa_bf16 *>(S.q_b),
                                      reinterpret_cast<kernels::gqa_bf16 *>(S.attn_b), local,
                                      sp.is_tree ? S.seg_rec_d : nullptr, S.seg_rec_d, sp.seg_m,
                                      nullptr, nullptr, qplan_ptr, ah_o);
          } else {
            gc.pages = pt_base + static_cast<size_t>(sp.slot0) * spg;
            gc.slot_pages = 0;
            gc.dec_i8 = dec_i8;
            // XEN_MUSE_PF_KV_STAGE: a prompt chunk's query blocks each re-read the slot's whole global KV prefix. From
            // host RAM that is PCIe-bound and grows with depth; copy the used pages once per layer into VRAM scratch
            // (contiguous, identity page table) and attend there. Host RAM stays the canonical copy.
            const bool stage_this = kv_pf_stage && kv_i8 && kv_host_global && !local && !rs && !sp.decode_head && !sp.is_tree && cnt > 32;
            if (stage_this) {
              const int used_pages = static_cast<int>((pos0_single + cnt + 63) / 64);
              if (used_pages > 0 && used_pages <= spg && S.kv_pf_k && S.kv_pf_v && S.kv_pf_ks && S.kv_pf_vs && S.kv_pf_pages) {
                const size_t page_elems = static_cast<size_t>(64) * KVHl * HD;
                const size_t scale_elems = static_cast<size_t>(64) * KVHl;
                const size_t page0 = static_cast<size_t>(sp.slot0) * static_cast<size_t>(spg);
                const size_t kv_off = page0 * page_elems;
                const size_t ks_off = page0 * scale_elems;
                const size_t kv_bytes = static_cast<size_t>(used_pages) * page_elems;
                const size_t ks_bytes = static_cast<size_t>(used_pages) * scale_elems * sizeof(float);
                auto stage_copy = [&](void *dst, const void *src, size_t bytes) {
                  constexpr size_t kChunk = 64ull << 20;
                  for (size_t off = 0; off < bytes; off += kChunk) {
                    const size_t n = std::min(kChunk, bytes - off);
                    q.memcpy(static_cast<uint8_t *>(dst) + off, static_cast<const uint8_t *>(src) + off, n);
                  }
                };
                stage_copy(S.kv_pf_k, reinterpret_cast<const uint8_t *>(S.kv_k8[static_cast<size_t>(l)]) + kv_off, kv_bytes);
                stage_copy(S.kv_pf_v, reinterpret_cast<const uint8_t *>(S.kv_v8[static_cast<size_t>(l)]) + kv_off, kv_bytes);
                stage_copy(S.kv_pf_ks, S.kv_ks[static_cast<size_t>(l)] + ks_off, ks_bytes);
                stage_copy(S.kv_pf_vs, S.kv_vs[static_cast<size_t>(l)] + ks_off, ks_bytes);
                gc.k = S.kv_pf_k;
                gc.v = S.kv_pf_v;
                gc.ks = S.kv_pf_ks;
                gc.vs = S.kv_pf_vs;
                gc.pages = S.kv_pf_pages;
              }
            }
            const bool wide_t = sp.is_tree && cnt > 16;
            kernels::GqaTrainedPrefill qplan{};
            const kernels::GqaTrainedPrefill *qplan_ptr = nullptr;
            if (!local && kvqsa && !rs) {
              const int gi = kvqsa->global_index(l);
              if (gi >= 0) {
                auto tq0 = now();
                if (!sp.decode_head || cnt > MuseKvQsa::kMaxDecodeRows) {
                  kvqsa->prefill_keys(c, q, gi, sp.slot0, pos0_single, cnt, S.xn);
                } else {
                  qplan = kvqsa->decode_plan(c, q, gi, sp.slot0, S.pos_word_d, cnt, S.xn, sp.is_verify);
                  qplan_ptr = &qplan;
                }
                if (do_p) { q.wait(); PA.kvqsa_ms += ms(tq0, now()); t0 = now(); }
              }
            }
            kernels::gqa_attn_fa_muse(q, as, cnt, gc, S.pos_word_d, reinterpret_cast<const kernels::gqa_bf16 *>(S.q_b),
                                      reinterpret_cast<kernels::gqa_bf16 *>(S.attn_b), local,
                                      (sp.is_tree && !wide_t) ? S.tree_rec_d : nullptr, nullptr, 0,
                                      wide_t ? S.tree_ancm_d : nullptr, wide_t ? S.tree_depths_d : nullptr, qplan_ptr, ah_o);
          }
        }
        if (tap0 && l == 0 && c == 0) {
          tap("q_b", S.q_b, static_cast<size_t>(cnt) * QDl, true);
          tap("attn_b", S.attn_b, static_cast<size_t>(cnt) * QDl, true);
        }
      }
      if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); if (local) PA.attn_loc_ms += ms(t0, t1); else PA.attn_glob_ms += ms(t0, t1); t0 = t1; }
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        LayerW &w = S.layers[static_cast<size_t>(l)];
        const int cnt = S.rows_c;
        sycl::queue &q = fab.compute(static_cast<size_t>(c));
        const bool fused_qkvg = can_qat_qkvg(c, l);
        const bool fused_gate_q = fused_qkvg && w.o4.corr != nullptr && !w.o_m.valid() && !debug && S.qat_aq != nullptr && S.qat_sa != nullptr && S.qat_rs != nullptr;
        if (cir) {
          const int go = QDl + 2 * KVDl;
          gpu::gate_unrot_fast_f32(q, S.attn_b, S.qkvg_f + go, cnt, QDl, QKVGl, S.qat_aq, S.qat_sa, S.qat_rs2);
          kernels::onednn_qat_g256_gemm(q, cnt, w.o4.n, w.o4.k, S.qat_aq, S.qat_sa, S.qat_rs2, w.o4.w, w.o4.s, w.o4.corr, S.o_f, D, false);
        } else if (fused_gate_q) {
          if (layer_is_i4(l))
            gpu::gate_apply_unrot128_strided_qat_prequant(q, S.attn_b, S.qkvg_f + QDl + 2 * KVDl, cnt, QDl, QKVGl,
                                                          S.qat_aq, S.qat_sa, S.qat_rs);
          else
            gpu::gate_apply_strided_qat_prequant(q, S.attn_b, S.qkvg_f + QDl + 2 * KVDl, cnt, QDl, QKVGl,
                                                 S.qat_aq, S.qat_sa, S.qat_rs);
          if (!lane_here) gemm(c, w.o, &w.o4, &w.o_m, S.attn_b, S.o_f, cnt, D);
        } else {
          if (layer_is_i4(l))
            gpu::gate_apply_unrot128_strided(q, S.attn_b, fused_qkvg ? (S.qkvg_f + QDl + 2 * KVDl) : S.gate_f,
                                             cnt, QDl, fused_qkvg ? QKVGl : QDl);
          else if (fused_qkvg)
            gpu::gate_apply_strided(q, S.attn_b, S.qkvg_f + QDl + 2 * KVDl, cnt, QDl, QKVGl);
          else
            gpu::gate_apply(q, S.attn_b, S.gate_f, cnt * QDl);
          if (tap0 && l == 0 && c == 0) tap("gated", S.attn_b, static_cast<size_t>(cnt) * QDl, true);
          qat_prequant(c, S.attn_b, cnt, QDl);
          if (!lane_here) gemm(c, w.o, &w.o4, &w.o_m, S.attn_b, S.o_f, cnt, D);
        }
      }
      if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.gate_o_ms += ms(t0, t1); t0 = t1; }
      if (fuse_pair_norm) {
        const int par = tp_col ? static_cast<int>(pf_parity++ & 1u) : 0;
        std::array<bool, 4> did_qat_mlp = {false, false, false, false};
        if (lane_here) {
          lane_exchange(rows, D, ng_pad_D,
              [&](int c, int r0, int m) { lane_gemm(c, cs[static_cast<size_t>(c)].layers[static_cast<size_t>(l)].o4, r0, m, cs[static_cast<size_t>(c)].o_f, D); },
              [&](int c) {
                const LayerW &w = cs[static_cast<size_t>(c)].layers[static_cast<size_t>(l)];
                const bool dq = can_qat_mlp(c, l);
                did_qat_mlp[static_cast<size_t>(c)] = dq;
                return LaneTail{w.post_attn, w.pre_ffn, true, dq, !dq};
              });
        } else
        for (int c = 0; c < C; ++c) {
          CardState &S = cs[static_cast<size_t>(c)];
          LayerW &w = S.layers[static_cast<size_t>(l)];
          const int cnt = S.rows_c;
          const bool do_qat = can_qat_mlp(c, l);
          did_qat_mlp[static_cast<size_t>(c)] = do_qat;
          kernels::muse_pair_post_norm_rmsnorm_qat(
              fab.compute(static_cast<size_t>(c)), S.o_f, tp_col ? &S.wire : nullptr, par,
              S.res, w.post_attn, w.pre_ffn, D, cfg.post_norm_eps, cfg.rms_eps, cnt, true,
              do_qat ? nullptr : S.xn,
              do_qat ? S.qat_aq : nullptr, do_qat ? S.qat_sa : nullptr, do_qat ? S.qat_rs : nullptr, ng_pad_D,
              cir ? kernels::QatCorrIn{S.qat_rs2, w.o4.corr, QDl / 256, (QDl / 256 + 15) & ~15, D} : kernels::QatCorrIn{},
              [&]() -> const kernels::L2AheadSet * {
                if (!dec_ahead) return nullptr;
                kernels::L2AheadSet a = ahead_exchange(w.post_attn, w.pre_ffn, S.res, D, cnt, ahead_b[4]);
                return ahead_of(a, w.mlp_gu4, ahead_b[2], false, ahead_b[3]) ? ahead_pool.put(fab.compute(static_cast<size_t>(c)), a) : nullptr;
              }());
        }
        if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.post_ms += ms(t0, t1); t0 = t1; }
        bool ran_pq = false;
        for (int c = 0; c < C; ++c) {
          if (!did_qat_mlp[static_cast<size_t>(c)]) {
            qat_prequant(c, cs[static_cast<size_t>(c)].xn, cs[static_cast<size_t>(c)].rows_c, D);
            ran_pq = true;
          }
        }
        if (do_p && ran_pq) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.prequant_ms += ms(t0, t1); t0 = t1; }
      } else {
        if (tp_col) {  // stage-major all-reduce for o_proj partials (no host sync between cards)
          const int par = static_cast<int>(pf_parity++ & 1u);
          for (int c = 0; c < C; ++c) {
            CardState &S = cs[static_cast<size_t>(c)];
            kernels::pair_reduce_rows(fab.compute(static_cast<size_t>(c)), S.rows_c, D, S.o_f, &S.wire, par, S.ob);
          }
          if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.reduce_ms += ms(t0, t1); t0 = t1; }
          if (tap0 && l == 0) {
            gpu::bf16_to_f32(fab.compute(0), cs[0].ob, cs[0].o_f, static_cast<size_t>(cs[0].rows_c) * D);
            tap("o_f", cs[0].o_f, static_cast<size_t>(cs[0].rows_c) * D, false);
          }
        }
        for (int c = 0; c < C; ++c) {
          CardState &S = cs[static_cast<size_t>(c)];
          LayerW &w = S.layers[static_cast<size_t>(l)];
          const int cnt = S.rows_c;
          sycl::queue &q = fab.compute(static_cast<size_t>(c));
          if (!tp_col && tap0 && l == 0 && c == 0) tap("o_f", S.o_f, static_cast<size_t>(cnt) * D, false);
          if (fuse_norm) {
            if (tp_col)
              gpu::post_norm_add_rmsnorm_bf16(q, S.ob, S.res, w.post_attn, w.pre_ffn, D, cfg.post_norm_eps, cfg.rms_eps, cnt, S.xn, true);
            else
              gpu::post_norm_add_rmsnorm(q, S.o_f, S.res, w.post_attn, w.pre_ffn, D, cfg.post_norm_eps, cfg.rms_eps, cnt, S.xn, true);
            if (tap0 && l == 0 && c == 0) tap("res_post", S.res, static_cast<size_t>(cnt) * D, true);
          } else {
            if (tp_col)
              gpu::post_norm_add_bf16(q, S.ob, S.res, w.post_attn, D, cfg.post_norm_eps, cnt);
            else
              gpu::post_norm_add(q, S.o_f, S.res, w.post_attn, D, cfg.post_norm_eps, cnt);
            if (tap0 && l == 0 && c == 0) tap("res_post", S.res, static_cast<size_t>(cnt) * D, true);
            gpu::rmsnorm_rows(q, S.res, w.pre_ffn, D, cfg.rms_eps, cnt, S.xn, true);
          }
        }
        if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.post_ms += ms(t0, t1); t0 = t1; }
        for (int c = 0; c < C; ++c) qat_prequant(c, cs[static_cast<size_t>(c)].xn, cs[static_cast<size_t>(c)].rows_c, D);
        if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.prequant_ms += ms(t0, t1); t0 = t1; }
      }
      auto corr_fused_gu = [&](int c) -> bool {
        const CardState &S = cs[static_cast<size_t>(c)];
        const LayerW &w = S.layers[static_cast<size_t>(l)];
        return qat_corr_fuse && C == 1 && qat_used(S.rows_c) && qat_onednn && w.mlp_gu4.w && w.mlp_gu4.corr && w.mlp_gu4.k == D &&
               !w.mlp_gu_m.valid() && w.down4.corr != nullptr && !w.mlp_down_m.valid() && S.qat_aq && S.qat_sa && S.qat_rs && S.qat_rs_in;
      };
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        LayerW &w = S.layers[static_cast<size_t>(l)];
        if (corr_fused_gu(c)) {
          sycl::queue &q = fab.compute(static_cast<size_t>(c));
          q.memcpy(S.qat_rs_in, S.qat_rs, static_cast<size_t>(S.rows_c) * ng_pad_D * sizeof(bf16));
          kernels::onednn_qat_g256_gemm(q, S.rows_c, w.mlp_gu4.n, w.mlp_gu4.k, S.qat_aq, S.qat_sa, S.qat_rs, w.mlp_gu4.w, w.mlp_gu4.s,
                                        w.mlp_gu4.corr, S.gu_f, 2 * mlp_il[static_cast<size_t>(c)], false);
          continue;
        }
        gemm(c, w.mlp_gu, qat_used(S.rows_c) ? &w.mlp_gu4 : nullptr, &w.mlp_gu_m, S.xn, S.gu_f, S.rows_c, 2 * mlp_il[static_cast<size_t>(c)]);
      }
      if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.mlp_gu_ms += ms(t0, t1); t0 = t1; }
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        LayerW &w = S.layers[static_cast<size_t>(l)];
        const int cnt = S.rows_c;
        const int Il_c = mlp_il[static_cast<size_t>(c)];
        sycl::queue &q = fab.compute(static_cast<size_t>(c));
        const bool fused_swiglu_q = qat_used(cnt) && qat_onednn && w.down4.corr != nullptr && !w.mlp_down_m.valid() && S.qat_aq != nullptr && S.qat_sa != nullptr && S.qat_rs != nullptr;
        if (corr_fused_gu(c)) {
          gpu::swiglu_qat_prequant_corr(q, S.gu_f, Il_c, cnt, S.qat_rs_in, ng_pad_D, w.mlp_gu4.corr, S.qat_aq, S.qat_sa, S.qat_rs);
        } else if (fused_swiglu_q) {
          gpu::swiglu_qat_prequant(q, S.gu_f, Il_c, cnt, S.qat_aq, S.qat_sa, S.qat_rs);
        } else {
          gpu::swiglu(q, S.gu_f, Il_c, cnt, S.ffn_b);
        }
      }
      if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.swiglu_ms += ms(t0, t1); t0 = t1; }
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        LayerW &w = S.layers[static_cast<size_t>(l)];
        const int cnt = S.rows_c;
        const int Il_c = mlp_il[static_cast<size_t>(c)];
        const bool fused_swiglu_q = qat_used(cnt) && qat_onednn && w.down4.corr != nullptr && !w.mlp_down_m.valid() && S.qat_aq != nullptr && S.qat_sa != nullptr && S.qat_rs != nullptr;
        if (!fused_swiglu_q) qat_prequant(c, S.ffn_b, cnt, Il_c);
        if (!lane_here) gemm(c, w.mlp_down, &w.down4, &w.mlp_down_m, S.ffn_b, S.o_f, cnt, D);
      }
      if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.mlp_dn_ms += ms(t0, t1); t0 = t1; }
      if (fuse_pair_norm) {
        const int par = tp_col ? static_cast<int>(pf_parity++ & 1u) : 0;
        const bool next_is_layer = (l + 1 < cfg.layers);
        const bool next_centered = next_is_layer;
        if (lane_here) {
          lane_exchange(rows, D, ng_pad_D,
              [&](int c, int r0, int m) { lane_gemm(c, cs[static_cast<size_t>(c)].layers[static_cast<size_t>(l)].down4, r0, m, cs[static_cast<size_t>(c)].o_f, D); },
              [&](int c) {
                CardState &S = cs[static_cast<size_t>(c)];
                const LayerW &w = S.layers[static_cast<size_t>(l)];
                const bf16 *next_norm = next_is_layer ? S.layers[static_cast<size_t>(l + 1)].in_norm : S.final_norm;
                const bool dq = (graft_on && l == 0) ? false : (next_is_layer ? can_qat_qkvg(c, l + 1) : can_qat_head(c));
                if (next_is_layer) qat_ready_qkvg[static_cast<size_t>(c)] = dq;
                else qat_ready_head[static_cast<size_t>(c)] = dq;
                const bool keep_xn = (!next_is_layer && cap_on) || (next_is_layer && kvqsa && kvqsa->global_index(l + 1) >= 0);
                return LaneTail{w.post_ffn, next_norm, next_centered, dq, !(dq && !keep_xn)};
              });
        } else
        for (int c = 0; c < C; ++c) {
          CardState &S = cs[static_cast<size_t>(c)];
          LayerW &w = S.layers[static_cast<size_t>(l)];
          const int cnt = S.rows_c;
          const bf16 *next_norm = next_is_layer ? S.layers[static_cast<size_t>(l + 1)].in_norm : S.final_norm;
          const bool do_qat = (graft_on && l == 0) ? false : (next_is_layer ? can_qat_qkvg(c, l + 1) : can_qat_head(c));
          if (next_is_layer) qat_ready_qkvg[static_cast<size_t>(c)] = do_qat;
          else qat_ready_head[static_cast<size_t>(c)] = do_qat;
          const bool keep_xn = (!next_is_layer && cap_on) || (next_is_layer && kvqsa && kvqsa->global_index(l + 1) >= 0);
          kernels::muse_pair_post_norm_rmsnorm_qat(
              fab.compute(static_cast<size_t>(c)), S.o_f, tp_col ? &S.wire : nullptr, par,
              S.res, w.post_ffn, next_norm, D, cfg.post_norm_eps, cfg.rms_eps, cnt, next_centered,
              (do_qat && !keep_xn) ? nullptr : S.xn,
              do_qat ? S.qat_aq : nullptr, do_qat ? S.qat_sa : nullptr, do_qat ? S.qat_rs : nullptr, ng_pad_D, {},
              [&]() -> const kernels::L2AheadSet * {
                if (!dec_ahead || !next_is_layer) return nullptr;
                kernels::L2AheadSet a = ahead_exchange(w.post_ffn, next_norm, S.res, D, cnt, ahead_b[4]);
                if (!ahead_of(a, S.layers[static_cast<size_t>(l + 1)].qkvg4, ahead_b[0], true, 512)) return nullptr;
                // the next attention's page table and segment records: it needs them before it can ask for K and V
                const int spg = S.slot_pages[static_cast<size_t>(l + 1)];
                const int32_t *pt = cfg.local[static_cast<size_t>(l + 1)] != 0 ? S.page_table_loc : S.page_table_glob;
                a.add(kernels::l2_ahead_table(sp.multi_slot ? pt : pt + static_cast<size_t>(sp.slot0) * spg, static_cast<size_t>(spg) * 4));
                if (sp.multi_slot) a.add(kernels::l2_ahead_table(S.seg_rec_d, static_cast<size_t>(sp.n_segs) * kernels::kSegRec * 4));
                return ahead_pool.put(fab.compute(static_cast<size_t>(c)), a);
              }());
        }
        if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.post_ms += ms(t0, t1); t0 = t1; }
      } else {
        if (tp_col) {  // stage-major all-reduce for mlp_down partials (no host sync between cards)
          const int par = static_cast<int>(pf_parity++ & 1u);
          for (int c = 0; c < C; ++c) {
            CardState &S = cs[static_cast<size_t>(c)];
            kernels::pair_reduce_rows(fab.compute(static_cast<size_t>(c)), S.rows_c, D, S.o_f, &S.wire, par, S.ob);
          }
          if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.reduce_ms += ms(t0, t1); t0 = t1; }
        }
        for (int c = 0; c < C; ++c) {
          CardState &S = cs[static_cast<size_t>(c)];
          LayerW &w = S.layers[static_cast<size_t>(l)];
          const int cnt = S.rows_c;
          sycl::queue &q = fab.compute(static_cast<size_t>(c));
          if (fuse_norm) {
            const bf16 *next_norm = (l + 1 < cfg.layers) ? S.layers[static_cast<size_t>(l + 1)].in_norm : S.final_norm;
            const bool next_centered = (l + 1 < cfg.layers);
            if (tp_col)
              gpu::post_norm_add_rmsnorm_bf16(q, S.ob, S.res, w.post_ffn, next_norm,
                                              D, cfg.post_norm_eps, cfg.rms_eps, cnt, S.xn, next_centered);
            else
              gpu::post_norm_add_rmsnorm(q, S.o_f, S.res, w.post_ffn, next_norm,
                                         D, cfg.post_norm_eps, cfg.rms_eps, cnt, S.xn, next_centered);
          } else {
            if (tp_col)
              gpu::post_norm_add_bf16(q, S.ob, S.res, w.post_ffn, D, cfg.post_norm_eps, cnt);
            else
              gpu::post_norm_add(q, S.o_f, S.res, w.post_ffn, D, cfg.post_norm_eps, cnt);
          }
        }
        if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.post_ms += ms(t0, t1); t0 = t1; }
      }
    }
    if (!final_part) {
      sp.part->qat_ready = qat_ready_qkvg;
      return;
    }
    if (l_hi == cfg.layers) {
    if (!fuse_norm) {
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        gpu::rmsnorm_rows(fab.compute(static_cast<size_t>(c)), S.res, S.final_norm, D, cfg.rms_eps, S.rows_c, S.xn, false);
      }
    }
    if (tap0) tap("res_final", L.res, static_cast<size_t>(L.rows_c) * D, true);
    if (do_p) { sync_q(lr); t0 = now(); }
      if (sp.decode_head) {
        const bool use_gu_logits = (rows > head_rows);
        if (use_gu_logits && rows > copy_max_rows)
          fail("run: decode_head rows " + std::to_string(rows) + " exceed copy_max_rows " + std::to_string(copy_max_rows));
        if (tp_col) {
          for (int c = 0; c < C; ++c) {
            CardState &S = cs[static_cast<size_t>(c)];
            sycl::queue &qc = fab.compute(static_cast<size_t>(c));
            float *ld = use_gu_logits ? S.gu_f : S.logits_d;
            if (can_qat_head(c)) {
              if (!qat_ready_head[static_cast<size_t>(c)]) kernels::onednn_qat_g256_quant_rowsum(qc, S.xn, rows, D, S.qat_aq, S.qat_sa, S.qat_rs);
              qat_ready_head[static_cast<size_t>(c)] = false;
              kernels::onednn_qat_g256_gemm(qc, rows, Vl, D, S.qat_aq, S.qat_sa, S.qat_rs, S.head4.w, S.head4.s, S.head4.corr, ld, Vl);
            } else {
              gemm(c, S.head, nullptr, &S.head_m, S.xn, ld, rows, Vl);
            }
            gpu::softcap_argmax_rows(qc, ld, rows, Vl, cfg.output_multiplier, cfg.logit_softcap, S.picks_d, S.vals_d);
          }
        } else {
          float *ld = use_gu_logits ? L.gu_f : L.logits_d;
          if (can_qat_head(lr)) {
            if (!qat_ready_head[static_cast<size_t>(lr)]) kernels::onednn_qat_g256_quant_rowsum(fab.compute(0), L.xn, rows, D, L.qat_aq, L.qat_sa, L.qat_rs);
            qat_ready_head[static_cast<size_t>(lr)] = false;
            kernels::onednn_qat_g256_gemm(fab.compute(0), rows, V, D, L.qat_aq, L.qat_sa, L.qat_rs, L.head4.w, L.head4.s, L.head4.corr, ld, V);
          } else {
            gemm(0, L.head, nullptr, &L.head_m, L.xn, ld, rows, V);
          }
          gpu::softcap_argmax_rows(fab.compute(0), ld, rows, V, cfg.output_multiplier, cfg.logit_softcap, L.picks_d, L.vals_d);
        }
      }
      qat_ready_head = {false, false, false, false};
    }
    };
    if (use_graph) {
      const StepGraphKey gkey{sp.n_segs, sp.seg_m, sp.feat_mode, pf_parity & 1u, sp.is_tree, qat_used(rows), sp.multi_slot, sp.multi_slot ? -1 : sp.slot0, graft_on, sp.is_verify, dec_i8};
      auto git = step_graphs.find(gkey);
      step_graph_new = git == step_graphs.end();
      bool replayed = false;
      // Drain every card before a replay. oneAPI 2026.2's Level Zero v1 adapter adds whatever is still queued (this step's
      // input copies) to the graph's wait list and never clears it: each replay then waits on one more event, and after
      // ~13,000 of them the driver aborts (SIGABRT in linear_stream.h). Fixed in intel/llvm 55aecd7666.
      const auto replay_graphs = [&](std::vector<StepExec> &exec) {
        for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait();
        for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).ext_oneapi_graph(exec[static_cast<size_t>(c)]);
      };
      if (git == step_graphs.end()) {
        namespace sx = sycl::ext::oneapi::experimental;
        const uint32_t par0 = pf_parity;
        std::vector<sx::command_graph<sx::graph_state::modifiable>> gs0;
        std::vector<sx::command_graph<sx::graph_state::modifiable>> gs1;
        if (graft_on) {
          for (int c = 0; c < C; ++c) gs0.emplace_back(fab.compute(static_cast<size_t>(c)).get_context(), fab.compute(static_cast<size_t>(c)).get_device());
        }
        for (int c = 0; c < C; ++c) gs1.emplace_back(fab.compute(static_cast<size_t>(c)).get_context(), fab.compute(static_cast<size_t>(c)).get_device());
        bool rec_ok = false;
        try {
          if (graft_on) {
            for (int c = 0; c < C; ++c) gs0[static_cast<size_t>(c)].begin_recording(fab.compute(static_cast<size_t>(c)));
            submit_body(true, 0, 1);
            for (int c = 0; c < C; ++c) gs0[static_cast<size_t>(c)].end_recording();
            for (int c = 0; c < C; ++c) gs1[static_cast<size_t>(c)].begin_recording(fab.compute(static_cast<size_t>(c)));
            submit_body(true, 1, cfg.layers);
            for (int c = 0; c < C; ++c) gs1[static_cast<size_t>(c)].end_recording();
          } else {
            for (int c = 0; c < C; ++c) gs1[static_cast<size_t>(c)].begin_recording(fab.compute(static_cast<size_t>(c)));
            submit_body(true, 0, cfg.layers);
            for (int c = 0; c < C; ++c) gs1[static_cast<size_t>(c)].end_recording();
          }
          StepGraphEntry ent;
          ent.par_delta = pf_parity - par0;
          if (graft_on) {
            for (int c = 0; c < C; ++c) ent.exec_l0.push_back(gs0[static_cast<size_t>(c)].finalize());
          }
          for (int c = 0; c < C; ++c) ent.exec.push_back(gs1[static_cast<size_t>(c)].finalize());
          pf_parity = par0;
          if (step_graphs.size() >= (step_rows > 16 ? 128u : 64u)) {
            for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait();
            step_graphs.erase(std::min_element(step_graphs.begin(), step_graphs.end(), [](const auto &x, const auto &y) { return x.second.used < y.second.used; }));
          }
          git = step_graphs.emplace(gkey, std::move(ent)).first;
          rec_ok = true;
          if (!graphs_logged) {
            graphs_logged = true;
            std::fprintf(stderr, "muse: SYCL step graph recorded (segs=%dx%d, C=%d, tree=%d, qat=%d, ms=%d, graft=%d, qsa=%d)\n",
                         sp.n_segs, sp.seg_m, C, static_cast<int>(sp.is_tree), static_cast<int>(qat_used(rows)), static_cast<int>(sp.multi_slot), static_cast<int>(graft_on), static_cast<int>(kvqsa != nullptr));
          }
        } catch (const std::exception &ex) {
          for (auto &g : gs0) { try { g.end_recording(); } catch (...) {} }
          for (auto &g : gs1) { try { g.end_recording(); } catch (...) {} }
          pf_parity = par0;
          graphs_on = false;
          std::fprintf(stderr, "muse: SYCL step graph unavailable (%s), running eager\n", ex.what());
        }
        if (rec_ok) {
          if (graft_on) {
            replay_graphs(git->second.exec_l0);
            graft->upload_staged_all(rows);
          }
          replay_graphs(git->second.exec);
          pf_parity += git->second.par_delta;
          replayed = true;
        }
      } else {
        if (graft_on) {
          replay_graphs(git->second.exec_l0);
          graft->upload_staged_all(rows);
        }
        replay_graphs(git->second.exec);
        pf_parity += git->second.par_delta;
        replayed = true;
      }
      if (git != step_graphs.end()) git->second.used = ++step_graph_use;
      if (!replayed) submit_body(false, 0, cfg.layers);
    } else {
      submit_body(false, sp.layer_begin, layer_end);
    }
    if (!final_part) {
      // The scheduler times each part and can immediately run another slot's decode.
      for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait();
      return;
    }
    if (part_more) return;  // a split call's part before the last: its rows stay in the part buffers, no head yet
    if (sp.decode_head) {
      const int fT = fetch_arm;
      fetch_arm = -1;
      fetch_done = 0;
      if (cands && fT > 0 && rows <= head_rows) {
        std::vector<const float *> lptrs(static_cast<size_t>(C));
        for (int c = 0; c < C; ++c) lptrs[static_cast<size_t>(c)] = cs[static_cast<size_t>(c)].logits_d;
        cands->submit(lptrs, rows, fT);
        fetch_done = fT;
      }
      if (tp_col) {
        for (int c = 0; c < C; ++c) {
          CardState &S = cs[static_cast<size_t>(c)];
          sycl::queue &qc = fab.compute(static_cast<size_t>(c));
          qc.memcpy(S.picks_h, S.picks_d, static_cast<size_t>(rows) * sizeof(int32_t));
          qc.memcpy(S.vals_h, S.vals_d, static_cast<size_t>(rows) * sizeof(float));
          qc.memcpy(S.err_h, S.error, sizeof(uint32_t));
        }
        for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait();
        for (int c = 0; c < C; ++c)
          if (*cs[static_cast<size_t>(c)].err_h != 0) {
            wire_timeout("a decode step", c);
            break;
          }
        for (int r = 0; r < rows; ++r) {
          int32_t best_id = cs[0].picks_h[r];
          float best_val = cs[0].vals_h[r];
          for (int c = 1; c < C; ++c) {
            const float v = cs[static_cast<size_t>(c)].vals_h[r];
            if (v > best_val) {
              best_val = v;
              best_id = cs[static_cast<size_t>(c)].picks_h[r] + c * Vl;
            }
          }
          picks_host[static_cast<size_t>(r)] = best_id;
          vals_host[static_cast<size_t>(r)] = best_val;
        }
      } else {
        sycl::queue &q0 = fab.compute(0);
        q0.memcpy(cs[0].picks_h, L.picks_d, static_cast<size_t>(rows) * sizeof(int32_t));
        q0.memcpy(cs[0].vals_h, L.vals_d, static_cast<size_t>(rows) * sizeof(float));
        q0.wait();
        std::memcpy(picks_host.data(), cs[0].picks_h, static_cast<size_t>(rows) * sizeof(int32_t));
        std::memcpy(vals_host.data(), cs[0].vals_h, static_cast<size_t>(rows) * sizeof(float));
      }
      if (do_p) { auto t1 = now(); PA.head_ms += ms(t0, t1); PA.step_card_ms += ms(t_step0, t1); PA.steps += 1; PA.rows_sum += rows; }
      picks_n = rows;
      logits_on_device = true;
      verify_logits_in_gu = (rows > head_rows);
      return;
    }
    if (tp_col) {
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        sycl::queue &qc = fab.compute(static_cast<size_t>(c));
        if (qat_head && qat_onednn && S.head4.corr) {
          kernels::onednn_qat_g256_quant_rowsum(qc, S.xn + static_cast<size_t>(last_row) * D, 1, D, S.qat_aq, S.qat_sa, S.qat_rs);
          kernels::onednn_qat_g256_gemm(qc, 1, Vl, D, S.qat_aq, S.qat_sa, S.qat_rs, S.head4.w, S.head4.s, S.head4.corr, S.logits_d, Vl);
        } else {
          gemm(c, S.head, nullptr, &S.head_m, S.xn + static_cast<size_t>(last_row) * D, S.logits_d, 1, Vl);
        }
        gpu::softcap(qc, S.logits_d, Vl, cfg.output_multiplier, cfg.logit_softcap);
        qc.memcpy(row_host.data() + static_cast<size_t>(c) * Vl, S.logits_d, static_cast<size_t>(Vl) * sizeof(float));
      }
      for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait();
      lane_check();
    } else {
      if (qat_head && qat_onednn && L.head4.corr) {
        kernels::onednn_qat_g256_quant_rowsum(fab.compute(static_cast<size_t>(lr)), L.xn + static_cast<size_t>(last_row) * D, 1, D, L.qat_aq, L.qat_sa, L.qat_rs);
        kernels::onednn_qat_g256_gemm(fab.compute(static_cast<size_t>(lr)), 1, V, D, L.qat_aq, L.qat_sa, L.qat_rs, L.head4.w, L.head4.s, L.head4.corr, L.logits_d, V);
      } else {
        gemm(lr, L.head, nullptr, &L.head_m, L.xn + static_cast<size_t>(last_row) * D, L.logits_d, 1, V);
      }
      if (tap0) tap("logits", L.logits_d, static_cast<size_t>(V), false);
      sycl::queue &ql = fab.compute(static_cast<size_t>(lr));
      gpu::softcap(ql, L.logits_d, V, cfg.output_multiplier, cfg.logit_softcap);
      ql.memcpy(row_host.data(), L.logits_d, static_cast<size_t>(V) * sizeof(float)).wait();
    }
    last_pick = 0;
    for (int i = 1; i < V; ++i)
      if (row_host[static_cast<size_t>(i)] > row_host[static_cast<size_t>(last_pick)]) last_pick = i;
    picks_host[0] = last_pick;
    if (do_p) { auto t1 = now(); PA.head_ms += ms(t0, t1); PA.step_card_ms += ms(t_step0, t1); PA.steps += 1; PA.rows_sum += rows; }
    picks_n = 1;
    logits_on_device = false;
    verify_logits_in_gu = false;
  }

  PrefillCall make_prefill(int slot, const int32_t *tokens, int n) {
    if (slot < 0 || slot >= num_slots) fail("prefill: slot " + std::to_string(slot) + " outside 0.." + std::to_string(num_slots - 1));
    if (n < 1 || n > rows_max || !tokens) fail("prefill rows " + std::to_string(n) + " outside 1.." + std::to_string(rows_max));
    PrefillCall call;
    call.slot = slot;
    call.pos0 = pos[static_cast<size_t>(slot)];
    check_context(call.pos0, n, max_ctx);
    if (!image_rows(tokens, n, call.tokens, call.images)) call.tokens.assign(tokens, tokens + n);
    ensure_reserved(slot, call.pos0, call.pos0 + n);
    return call;
  }

  void swap_prefill_scratch() {
    for (int c = 0; c < C; ++c) {
      auto &S = cs[static_cast<size_t>(c)];
      auto &P = split_pf[static_cast<size_t>(c)];
      std::swap(S.res, P.res);
      std::swap(S.xn, P.xn);
      std::swap(S.qat_aq, P.qat_aq);
      std::swap(S.qat_sa, P.qat_sa);
      std::swap(S.qat_rs, P.qat_rs);
    }
  }

  void drain_prefill() noexcept {
    for (int c = 0; c < C; ++c) {
      try { fab.compute(static_cast<size_t>(c)).wait(); } catch (...) {}
    }
  }

  bool advance_prefill(PrefillCall &call, int layers) {
    const int n = static_cast<int>(call.tokens.size());
    if (pos[static_cast<size_t>(call.slot)] != call.pos0) fail("pending prefill slot advanced by another call");
    RunSpec sp;
    sp.n_segs = 1;
    sp.seg_m = n;
    sp.feat_mode = dflash ? 1 : 0;
    sp.slot0 = call.slot;
    sp.tokens = call.tokens.data();
    sp.img_spans = call.images.empty() ? nullptr : &call.images;
    sp.layer_begin = call.layer;
    sp.layer_end = call.layer + std::min(std::max(1, layers), cfg.layers - call.layer);
    sp.part = &call;
    swap_prefill_scratch();
    try {
      run(sp);
    } catch (...) {
      drain_prefill();
      swap_prefill_scratch();
      throw;
    }
    swap_prefill_scratch();
    call.layer = sp.layer_end;
    if (call.layer < cfg.layers) return false;

    if (dflash) {
      // Copy the saved taps back only at completion. Even a long copy-lookup verify on another slot
      // can use the normal prefill_features buffer between parts without erasing this prompt's taps.
      for (int c = 0; c < C; ++c) {
        auto &q = fab.compute(static_cast<size_t>(c));
        auto &P = split_pf[static_cast<size_t>(c)];
        q.memcpy(dflash->prefill_features(c), P.features, static_cast<size_t>(n) * dflash->feat_cols() * sizeof(bf16));
        // The capture tool reads the head input from the ordinary scratch after prefill returns.
        if (cap_on) q.memcpy(cs[static_cast<size_t>(c)].xn, P.xn, static_cast<size_t>(n) * cfg.hidden * sizeof(bf16));
      }
      for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait();
    }
    return true;
  }
};

int step_rows_env() {
  const char *e = std::getenv("XEN_MUSE_STEP_ROWS");
  const int v = e ? std::atoi(e) : 16;
  return v >= 32 ? 32 : 16;  // the drafter head kernel w4a16_gemm_rows takes 1..32 rows
}

EngineModel::EngineModel(Fabric &fab, const std::string &model_dir, const EngineOptions &opts) : impl_(std::make_unique<Impl>(fab, model_dir, opts)) {}
EngineModel::~EngineModel() {
  if (impl_ && impl_->prof) {
    impl_->p_dec.print("decode_1row");
    impl_->p_ver.print("verify_spec");
  }
  if (impl_ && impl_->dflash && impl_->dflash->stage_passes() > 0) {
    const int np = impl_->dflash->stage_passes();
    const double *sm = impl_->dflash->stage_ms();
    const char *const *sn = arch::DFlash::stage_names();
    double tot = 0;
    for (int i = 0; i < arch::DFlash::kStages; ++i) tot += sm[i];
    std::fprintf(stderr, "[DFLASH_PROF] passes=%d sum=%.3f ms/pass\n", np, tot / np);
    for (int i = 0; i < arch::DFlash::kStages; ++i)
      std::fprintf(stderr, "  stage %d (%-28s): %.3f ms\n", i, sn[i], sm[i] / np);
  }
}

const Config &EngineModel::config() const { return impl_->cfg; }
const EngineStats &EngineModel::stats() const { return impl_->stats; }
int EngineModel::slots() const { return impl_->num_slots; }
int64_t EngineModel::capacity() const { return impl_->max_ctx; }
int64_t EngineModel::vocab() const { return impl_->cfg.vocab; }
int EngineModel::max_rows() const { return impl_->dflash ? impl_->head_rows : impl_->num_slots; }
int EngineModel::step_rows_at(int sequences) const {
  return impl_->dflash ? (sequences == 1 ? impl_->wide_tree_rows : impl_->step_rows_for(sequences)) : impl_->num_slots;
}
int EngineModel::seg_rows_max() const { return impl_->dflash ? impl_->wide_tree_rows : 1; }
int EngineModel::lookup_seg_rows_max() const {
  if (!impl_->dflash || impl_->copy_max_rows <= 16) return 0;
  // (a longer verify does not stage its QSA keys, so a partly accepted one would leave the open block's keys unwritten)
  return impl_->kvqsa ? std::min(impl_->copy_max_rows, static_cast<int>(MuseKvQsa::kMaxDecodeRows)) : impl_->copy_max_rows;
}
bool EngineModel::has_drafter() const { return impl_->dflash != nullptr; }
int EngineModel::prefill_chunk() const { return impl_->rows_max; }
int64_t EngineModel::position() const { return impl_->pos[0]; }
int64_t EngineModel::kv_fill_tokens() const {
  int64_t n = 0;
  for (int64_t p : impl_->pos) n += p;
  return n;
}
void EngineModel::kv_release(int slot) {
  if ((impl_->pending_prefill && impl_->pending_prefill->slot == slot) || (impl_->part.active && impl_->part.slot == slot)) prefill_abort();
  if (slot >= 0 && slot < impl_->num_slots) {
    impl_->release_slot(slot);
    impl_->pos[static_cast<size_t>(slot)] = 0;
    if (impl_->graft) impl_->graft->reset_slot(slot);
  }
}

int64_t EngineModel::kv_pool_tokens() const { return impl_->kv_shared() ? impl_->kvp_.pool_tokens() : 0; }
int64_t EngineModel::kv_free_tokens() const { return impl_->kv_shared() ? impl_->kvp_.free_tokens() : 0; }
bool EngineModel::kv_reserve(int slot, int64_t tokens) {
  if (slot < 0 || slot >= impl_->num_slots || tokens < 0 || tokens > impl_->max_ctx) return false;
  if (!impl_->kv_shared()) return true;
  if (!impl_->kvp_.reserve(slot, tokens)) return false;
  impl_->kv_upload_glob();
  return true;
}
void EngineModel::kv_trim(int slot, int64_t tokens) {
  if (slot < 0 || slot >= impl_->num_slots) fail("kv_trim: slot " + std::to_string(slot) + " out of range");
  if (!impl_->kv_shared()) return;
  impl_->kvp_.trim(slot, tokens);
  impl_->kv_upload_glob();
}
int64_t EngineModel::kv_held_tokens(int slot) const {
  if (slot < 0 || slot >= impl_->num_slots) return 0;
  return impl_->kv_shared() ? static_cast<int64_t>(impl_->kvp_.held_pages(slot)) * model::KvPages::kPageTokens : impl_->max_ctx;
}
bool EngineModel::kv_fork_shares() const { return impl_->kv_shared(); }

int EngineModel::draft_depth(int sequences) const {
  if (!impl_->dflash || sequences < 1 || sequences > impl_->num_slots) return 0;
  if (sequences == 1 && impl_->wide_tree_rows > 16 && impl_->opts.drafter_depth >= 15 && impl_->drafter_depth_max >= 15)
    return impl_->wide_tree_rows - 1;
  const int cap = std::max(0, impl_->step_rows_for(sequences) / sequences - 1);
  return std::max(0, std::min({impl_->opts.drafter_depth, impl_->drafter_depth_max, cap}));
}
int64_t EngineModel::kv_ahead(int depth) const {
  if (!impl_->dflash) return 1;
  return std::max({1 + static_cast<int64_t>(std::max(0, depth)),
                   static_cast<int64_t>(impl_->wide_tree_rows),
                   static_cast<int64_t>(impl_->copy_max_rows)});
}

void EngineModel::begin(int slot) {
  if (slot < 0 || slot >= impl_->num_slots) fail("begin: slot " + std::to_string(slot) + " outside 0.." + std::to_string(impl_->num_slots - 1));
  if ((impl_->pending_prefill && impl_->pending_prefill->slot == slot) || (impl_->part.active && impl_->part.slot == slot)) prefill_abort();
  impl_->release_slot(slot);
  impl_->pos[static_cast<size_t>(slot)] = 0;
  impl_->tree_parents_[static_cast<size_t>(slot)].clear();
  if (impl_->graft) impl_->graft->reset_slot(slot);
  if (impl_->dflash) impl_->dflash->settle(slot, 0);
  if (impl_->num_slots == 1) {
    impl_->last_pick = -1;
    impl_->picks_n = 0;
    impl_->verify_slots.clear();
    impl_->verify_p0s.clear();
    impl_->verify_seg_rows = 0;
    impl_->verify_rows = 0;
    impl_->verify_is_tree = false;
    impl_->logits_on_device = false;
    impl_->verify_logits_in_gu = false;
  }
}

int64_t EngineModel::snapshot_bytes(const Config &c, int prefill_chunk, const std::string &kv, int tp, bool with_drafter) {
  const int C = std::max(1, tp);
  const int rows = std::max(1, std::min(4096, prefill_chunk));
  const int64_t ring_pages = (c.sliding_window + rows - 2) / 64 + 2;
  const int64_t hkv_l = std::max(1, c.kv_heads / C);
  const int64_t n = ring_pages * 64 * hkv_l * c.head_dim;
  const int64_t sn = ring_pages * 64 * hkv_l;
  int64_t per_layer = 0;
  if (kv == "int4") per_layer = n + sn * 4 * static_cast<int64_t>(sizeof(uint32_t));
  else if (kv == "int8" || kv == "int4-swa8")  // (int4-swa8: the rings are int8)
    per_layer = 2 * n + 2 * sn * static_cast<int64_t>(sizeof(float));
  else per_layer = 2 * n * static_cast<int64_t>(sizeof(bf16));
  int64_t total = int64_t{C} * int64_t{c.n_local} * per_layer;
  // DFlash-2's 5-layer context ring (DFlash::ring_: a 2,048-token window + 128 = 2,176 tokens, 8 KV heads split across TP)
  if (with_drafter) {
    const int64_t df_hkv_l = std::max(1, 8 / C);
    total += int64_t{C} * 5 * 2 * 2176 * df_hkv_l * 128 * static_cast<int64_t>(sizeof(bf16));
  }
  return total;
}

int64_t EngineModel::snapshot_bytes_actual() const {
  int64_t sum = 0;
  for (int c = 0; c < impl_->C; ++c) sum += static_cast<int64_t>(impl_->snap_card_bytes[static_cast<size_t>(c)]);
  return sum;
}

int EngineModel::snap_capacity() const { return static_cast<int>(impl_->snaps.size()); }

bool EngineModel::snap_live(int slot) const {
  return slot >= 0 && slot < impl_->num_slots && snap_capacity() > 0 && impl_->pos[static_cast<size_t>(slot)] > 0;
}

void EngineModel::resume(int slot) {
  if (!snap_live(slot)) fail("resume: no live sequence on slot " + std::to_string(slot));
  impl_->tree_parents_[static_cast<size_t>(slot)].clear();
  impl_->last_pick = -1;
  impl_->logits_on_device = false;
  impl_->verify_logits_in_gu = false;
}

int EngineModel::snap_save(int slot) {
  if (slot < 0 || slot >= impl_->num_slots || impl_->pos[static_cast<size_t>(slot)] <= 0)
    fail("snap_save: no sequence on slot " + std::to_string(slot));
  for (size_t id = 0; id < impl_->snaps.size(); ++id) {
    Impl::Snap &s = impl_->snaps[id];
    if (s.pos) continue;
    try {
      for (int c = 0; c < impl_->C; ++c) {
        if (s.host[static_cast<size_t>(c)].size() != impl_->snap_card_bytes[static_cast<size_t>(c)])
          s.host[static_cast<size_t>(c)].resize(impl_->fab, impl_->snap_card_bytes[static_cast<size_t>(c)]);
      }
    } catch (const std::exception &) {  // no pinned memory left
      for (int c = 0; c < impl_->C; ++c) s.host[static_cast<size_t>(c)].clear();
      return -1;
    }
    impl_->copy_rings(slot, s, true);
    s.pos = impl_->pos[static_cast<size_t>(slot)];
    s.slot = slot;
    if (impl_->graft) impl_->graft->snap_save(slot, static_cast<int>(id));
    return static_cast<int>(id);
  }
  return -1;
}

void EngineModel::snap_restore(int slot, int id) {
  if (slot < 0 || slot >= impl_->num_slots || id < 0 || id >= snap_capacity())
    fail("snap_restore: slot " + std::to_string(slot) + " id " + std::to_string(id));
  Impl::Snap &s = impl_->snaps[static_cast<size_t>(id)];
  if (s.pos <= 0 || s.slot != slot || s.pos > impl_->pos[static_cast<size_t>(slot)])
    fail("snap_restore: invalid snapshot id " + std::to_string(id) + " (pos " + std::to_string(s.pos) +
         ", snap_slot " + std::to_string(s.slot) + ", slot " + std::to_string(slot) + " at " +
         std::to_string(impl_->pos[static_cast<size_t>(slot)]) + ")");
  impl_->copy_rings(slot, s, false);
  impl_->pos[static_cast<size_t>(slot)] = s.pos;
  impl_->tree_parents_[static_cast<size_t>(slot)].clear();
  if (impl_->graft) impl_->graft->snap_restore(slot, id);
  impl_->last_pick = -1;
  impl_->logits_on_device = false;
  impl_->verify_logits_in_gu = false;
}

void EngineModel::snap_fork(int dst, int src, int id) {
  if (dst < 0 || dst >= impl_->num_slots || src < 0 || src >= impl_->num_slots || dst == src || id < 0 || id >= snap_capacity())
    fail("snap_fork: dst " + std::to_string(dst) + " src " + std::to_string(src) + " id " + std::to_string(id));
  Impl::Snap &s = impl_->snaps[static_cast<size_t>(id)];
  if (s.pos <= 0 || s.slot != src || s.pos > impl_->pos[static_cast<size_t>(src)])
    fail("snap_fork: invalid snapshot id " + std::to_string(id) + " (pos " + std::to_string(s.pos) +
         ", snap_slot " + std::to_string(s.slot) + ", src " + std::to_string(src) + " at " +
         std::to_string(impl_->pos[static_cast<size_t>(src)]) + ")");
  if (impl_->kv_shared() && s.pos % model::KvPages::kPageTokens == 0) {
    if (!impl_->kvp_.share(dst, src, model::KvPages::pages_for(s.pos))) {
      if (!impl_->kvp_.reserve(dst, s.pos))
        fail("snap_fork: pool out for slot " + std::to_string(dst) + " at " + std::to_string(s.pos) + " tokens");
      impl_->kv_upload_glob();
      impl_->copy_global_kv(dst, src, s.pos);
    } else {
      impl_->kv_upload_glob();
    }
  } else {
    if (impl_->kv_shared() && impl_->kvp_.held_pages(dst) < model::KvPages::pages_for(s.pos)) {
      if (!impl_->kvp_.reserve(dst, s.pos))
        fail("snap_fork: pool out for slot " + std::to_string(dst) + " at " + std::to_string(s.pos) + " tokens");
      impl_->kv_upload_glob();
    }
    impl_->copy_global_kv(dst, src, s.pos);
  }
  if (impl_->kvqsa) {
    for (int c = 0; c < impl_->C; ++c)
      impl_->kvqsa->copy_slot(c, impl_->fab.compute(static_cast<size_t>(c)), dst, src, s.pos);
  }
  impl_->copy_rings(dst, s, false);
  impl_->pos[static_cast<size_t>(dst)] = s.pos;
  impl_->tree_parents_[static_cast<size_t>(dst)].clear();
  if (impl_->graft) impl_->graft->snap_fork(dst, id);
  impl_->last_pick = -1;
  impl_->logits_on_device = false;
  impl_->verify_logits_in_gu = false;
}

void EngineModel::snap_free(int id) {
  if (id < 0 || id >= snap_capacity()) fail("snap_free: id " + std::to_string(id));
  impl_->snaps[static_cast<size_t>(id)].pos = 0;
  impl_->snaps[static_cast<size_t>(id)].slot = -1;
  if (impl_->graft) impl_->graft->snap_free(id);
}

void EngineModel::set_vision_store(MuseVisionStore *store) { impl_->vision_store = store; }

void EngineModel::set_engram_graft(engram_graft::GraftLayer *graft) {
  if (impl_->graft != graft) {
    for (int c = 0; c < impl_->C; ++c) impl_->fab.compute(static_cast<size_t>(c)).wait();
    impl_->step_graphs.clear();
  }
  impl_->graft = graft;
  if (graft) graft->init_slots(impl_->num_slots, static_cast<int>(impl_->snaps.size()));
}

void EngineModel::prefill(int slot, const int32_t *tokens, int n, int32_t next) {
  if (impl_->pending_prefill || impl_->part.active) fail("prefill while a split prompt is pending");
  (void)next;
  if (slot < 0 || slot >= impl_->num_slots) fail("prefill: slot " + std::to_string(slot) + " outside 0.." + std::to_string(impl_->num_slots - 1));
  if (n < 1 || n > impl_->rows_max) fail("prefill rows " + std::to_string(n) + " outside 1.." + std::to_string(impl_->rows_max));
  std::vector<int32_t> clean_toks;
  std::vector<ImageEmbedSpan> img_spans;
  const bool has_img = impl_->image_rows(tokens, n, clean_toks, img_spans);
  const int64_t p0 = impl_->pos[static_cast<size_t>(slot)];
  check_context(p0, n, impl_->max_ctx);
  impl_->ensure_reserved(slot, p0, p0 + n);
  if (impl_->graft) impl_->graft->begin_prefill_chunk(slot, tokens, n);
  Impl::RunSpec sp;
  sp.n_segs = 1;
  sp.seg_m = n;
  sp.feat_mode = impl_->dflash ? 1 : 0;
  sp.decode_head = false;
  sp.multi_slot = false;
  sp.is_tree = false;
  sp.slot0 = slot;
  sp.tokens = has_img ? clean_toks.data() : tokens;
  sp.img_spans = has_img ? &img_spans : nullptr;
  static const bool ctime = std::getenv("XEN_MUSE_PF_WAVE_TIME") != nullptr;
  const auto tc0 = std::chrono::steady_clock::now();
  impl_->run(sp);
  if (ctime) for (int c = 0; c < impl_->C; ++c) impl_->fab.compute(static_cast<size_t>(c)).wait();
  const auto tc1 = std::chrono::steady_clock::now();
  prefill_post(slot, n, p0, ctime ? &tc0 : nullptr, tc1);
}

// After a prompt call's forward (prefill() / the last part of a split call): the drafter's context, the slot's position.
void EngineModel::prefill_post(int slot, int n, int64_t p0, const std::chrono::steady_clock::time_point *tc0p, std::chrono::steady_clock::time_point tc1) {
  const bool ctime = tc0p != nullptr;
  impl_->cap_src = impl_->dflash ? impl_->dflash->prefill_features(0) : nullptr;
  impl_->cap_rows = n;
  if (impl_->dflash) {  // the chunk's prompt rows into the drafter's context rings (its K/V from the 5 taps)
    const bool tp_col = (impl_->C > 1 && !impl_->row_split);
    std::vector<arch::DFlash::Lend> lend(static_cast<size_t>(impl_->C));
    for (int c = 0; c < impl_->C; ++c) {
      auto &S = impl_->cs[static_cast<size_t>(c)];
      lend[static_cast<size_t>(c)].t = S.df_t;
      lend[static_cast<size_t>(c)].tn = S.df_tn;
      lend[static_cast<size_t>(c)].part = S.df_part;
      lend[static_cast<size_t>(c)].ykv = S.df_ykv;
      if (tp_col) lend[static_cast<size_t>(c)].wire = &S.wire;
    }
    const int par = tp_col ? static_cast<int>(impl_->pf_parity++ & 1u) : 0;
    impl_->dflash->prefill_ctx(n, p0, slot, lend, par, 0);
  }
  if (ctime) {
    for (int c = 0; c < impl_->C; ++c) impl_->fab.compute(static_cast<size_t>(c)).wait();
    const auto tc2 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "prefill: n %d run %.1f ms, drafter ctx %.1f ms\n", n, std::chrono::duration<double, std::milli>(tc1 - *tc0p).count(),
                 std::chrono::duration<double, std::milli>(tc2 - tc1).count());
  }
  impl_->pos[static_cast<size_t>(slot)] = p0 + n;
}

// ---- split calls (XEN_MUSE_PARTS=1; core::StepModel::prefill_begin / prefill_advance, the qwen38 4-card scheme)
int EngineModel::prefill_layers() const { return prefill_long_parts() ? impl_->cfg.layers : 0; }
bool EngineModel::prefill_long_parts() const { return impl_->tp1_parts_available() || impl_->parts_available(); }

void EngineModel::prefill_begin(int slot, const int32_t *tokens, int n, int32_t next) {
  Impl &m = *impl_;
  if (m.pending_prefill || m.part.active) fail("prefill_begin while a split prefill call is pending");
  if (m.tp1_parts_available()) {
    m.pending_prefill = m.make_prefill(slot, tokens, n);
    return;
  }
  if (!m.parts_available()) fail("prefill_begin: split prefill unavailable");
  if (slot < 0 || slot >= m.num_slots) fail("prefill_begin: slot " + std::to_string(slot) + " outside 0.." + std::to_string(m.num_slots - 1));
  if (n < 1 || n > m.rows_max || !tokens) fail("prefill_begin rows " + std::to_string(n) + " outside 1.." + std::to_string(m.rows_max));
  m.part = Impl::PartRun{};
  m.part.orig.assign(tokens, tokens + n);
  if (!m.image_rows(tokens, n, m.part.toks, m.part.spans)) m.part.toks = m.part.orig;
  m.part.p0 = m.pos[static_cast<size_t>(slot)];
  check_context(m.part.p0, n, m.max_ctx);
  m.ensure_reserved(slot, m.part.p0, m.part.p0 + n);
  m.part.slot = slot;
  m.part.n = n;
  m.part.next = next;
  m.part.l = 0;
  // the wave path's shape (run()'s wave_ok): else prefill() runs the call whole at the first advance
  m.part.whole = !(m.parts_available() && n >= 256 && m.qat_used(n));
  if (!m.part.whole) m.part_alloc();
  m.part.active = true;
}

bool EngineModel::prefill_advance(int layers) {
  Impl &m = *impl_;
  if (m.pending_prefill) {
    try {
      auto &call = *m.pending_prefill;
      if (!m.advance_prefill(call, layers)) return false;
      prefill_post(call.slot, static_cast<int>(call.tokens.size()), call.pos0, nullptr, std::chrono::steady_clock::now());
      m.pending_prefill.reset();
      return true;
    } catch (...) {
      prefill_abort();
      throw;
    }
  }
  if (!m.part.active) fail("prefill_advance without a pending split prefill call");
  if (m.part.whole) {
    m.part.active = false;
    prefill(m.part.slot, m.part.orig.data(), m.part.n, m.part.next);
    return true;
  }
  const int l0 = m.part.l, l1 = std::min(m.cfg.layers, l0 + std::max(1, layers));
  Impl::RunSpec sp;
  sp.part_l0 = l0;
  sp.part_l1 = l1;
  sp.n_segs = 1;
  sp.seg_m = m.part.n;
  sp.feat_mode = m.dflash ? 1 : 0;
  sp.slot0 = m.part.slot;
  sp.tokens = m.part.toks.data();
  sp.img_spans = m.part.spans.empty() ? nullptr : &m.part.spans;
  try {
    m.run(sp);
    // A part before the last drains here: its device time lands in its wall time (the engine's cost model times the parts), its send
    // buffers are free for the next part, and a timed-out lane wait ends the call now (the last part: run() did both).
    if (l1 < m.cfg.layers) {
      for (int c = 0; c < m.C; ++c) m.fab.compute(static_cast<size_t>(c)).wait();
      m.lane_check();
    }
  } catch (...) {
    prefill_abort();  // drains the cards first: no kernel of this part may still run when the next prompt call reuses the buffers
    throw;
  }
  m.part.l = l1;
  if (l1 < m.cfg.layers) return false;
  m.part.active = false;
  if (m.dflash && m.cs[0].pf_feat)
    for (int c = 0; c < m.C; ++c)
      m.fab.compute(static_cast<size_t>(c)).memcpy(m.dflash->prefill_features(c), m.cs[static_cast<size_t>(c)].pf_feat,
                                                   static_cast<size_t>(m.part.n) * static_cast<size_t>(m.dflash->feat_cols()) * sizeof(bf16));
  prefill_post(m.part.slot, m.part.n, m.part.p0, nullptr, std::chrono::steady_clock::now());
  return true;
}

void EngineModel::prefill_abort() {
  Impl &m = *impl_;
  if (m.pending_prefill) {
    m.drain_prefill();
    m.pending_prefill.reset();
  }
  if (!m.part.active) return;
  for (int c = 0; c < m.C; ++c) {
    try { m.fab.compute(static_cast<size_t>(c)).wait(); } catch (...) {}
  }
  for (auto &L : m.lx) {
    try { if (L.side) L.side->wait(); } catch (...) {}
  }
  m.part = Impl::PartRun{};  // (and its image spans) the slot's position is unchanged (the rows written past it are dropped with the slot's begin())
}

int32_t EngineModel::prefill_pick() { return impl_->last_pick; }
void EngineModel::prefill_logits(std::vector<float> &row) {
  row.assign(impl_->row_host.begin(), impl_->row_host.begin() + impl_->cfg.vocab);
}

void EngineModel::step(const std::vector<int> &slots, const int32_t *tokens) {
  const int N = static_cast<int>(slots.size());
  if (N < 1 || N > impl_->num_slots) fail("step: " + std::to_string(N) + " slots outside 1.." + std::to_string(impl_->num_slots));
  uint32_t seen = 0;
  std::vector<int64_t> p0s(static_cast<size_t>(N));
  for (int k = 0; k < N; ++k) {
    const int s = slots[static_cast<size_t>(k)];
    if (s < 0 || s >= impl_->num_slots) fail("step: slot " + std::to_string(s) + " out of range");
    if ((impl_->pending_prefill && impl_->pending_prefill->slot == s) || (impl_->part.active && impl_->part.slot == s)) fail("step on a partially prefilled slot");
    if (seen & (1u << s)) fail("step: duplicate slot " + std::to_string(s));
    seen |= (1u << s);
    if (tokens[k] < 0 || tokens[k] >= impl_->cfg.vocab) fail("token id out of range: " + std::to_string(tokens[k]));
    p0s[static_cast<size_t>(k)] = impl_->pos[static_cast<size_t>(s)];
    check_context(p0s[static_cast<size_t>(k)], 1, impl_->max_ctx);
  }
  for (int k = 0; k < N; ++k) impl_->ensure_reserved(slots[static_cast<size_t>(k)], p0s[static_cast<size_t>(k)], p0s[static_cast<size_t>(k)] + 1);
  impl_->verify_slots = slots;
  impl_->verify_p0s = p0s;
  impl_->verify_seg_rows = 1;
  impl_->verify_rows = N;
  if (impl_->graft) impl_->graft->begin_step_batch(slots, tokens);
  Impl::RunSpec sp;
  sp.n_segs = N;
  sp.seg_m = 1;
  sp.feat_mode = impl_->dflash ? 2 : 0;
  sp.tokens = tokens;
  if (impl_->num_slots == 1) {
    sp.decode_head = !impl_->row_split;
    sp.multi_slot = false;
    sp.slot0 = 0;
  } else {
    sp.decode_head = true;
    sp.multi_slot = true;
    sp.seg_slots = slots.data();
    sp.seg_p0 = p0s.data();
  }
  impl_->run(sp);
  impl_->cap_src = impl_->dflash ? impl_->dflash->step_features(0) : nullptr;
  impl_->cap_rows = N;
  if (impl_->dflash) {
    std::vector<arch::DFlash::Seg> dsegs;
    dsegs.reserve(static_cast<size_t>(N));
    for (int k = 0; k < N; ++k) {
      const int s = slots[static_cast<size_t>(k)];
      dsegs.push_back(arch::DFlash::Seg{s, p0s[static_cast<size_t>(k)], p0s[static_cast<size_t>(k)] + 1, tokens[k]});
    }
    auto res = impl_->dflash->pass(dsegs, 1, 0, 0, N);
    (void)res;
  }
  for (int k = 0; k < N; ++k) impl_->pos[static_cast<size_t>(slots[static_cast<size_t>(k)])] = p0s[static_cast<size_t>(k)] + 1;
}

void EngineModel::draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) {
  if (impl_->dflash && slot >= 0 && slot < impl_->num_slots) impl_->dflash->set_noise(slot, key, pos, inv_t);
}

std::vector<int32_t> EngineModel::first_drafts(int slot, int32_t first, int depth, int sequences) {
  if (slot < 0 || slot >= impl_->num_slots || !impl_->dflash) return {};
  const int max_d = (sequences <= 1 && impl_->wide_tree_rows > 16) ? (impl_->wide_tree_rows - 1) : impl_->drafter_depth_max;
  depth = std::max(0, std::min(depth, max_d));
  if (depth < 1) return {};
  const int64_t start = impl_->pos[static_cast<size_t>(slot)];
  int block = std::min(depth, impl_->drafter_depth_max) + 1;
  block = static_cast<int>(std::min<int64_t>(block, impl_->max_ctx - start));
  if (block < 2 || start < 1) return {};
  auto res = impl_->dflash->pass({arch::DFlash::Seg{slot, 0, start, first}}, 0, block, 0, std::max(1, sequences));
  std::vector<int32_t> d = res.empty() ? std::vector<int32_t>{} : std::move(res[0]);
  const int fit = static_cast<int>(std::min<int64_t>(depth, std::max<int64_t>(0, impl_->max_ctx - start - 1)));
  if (static_cast<int>(d.size()) > fit) d.resize(static_cast<size_t>(fit));
  auto tp = impl_->dflash->tree_parents(0);
  if (tp.size() > d.size() + 1) tp.resize(d.size() + 1);
  bool tp_ok = (tp.size() == d.size() + 1 && !tp.empty() && tp[0] == -1);
  for (size_t j = 1; tp_ok && j < tp.size(); ++j) tp_ok = (tp[j] >= 0 && tp[j] < static_cast<int>(j));
  if (!tp_ok && !tp.empty()) d.clear(), tp.clear();
  impl_->tree_parents_[static_cast<size_t>(slot)] = d.empty() ? std::vector<int>{} : std::move(tp);
  return d;
}

// Both known only with XEN_MUSE_STEP_ROWS > 16: at 16 the depth stays draft_depth(n), as before.
bool EngineModel::step_recorded() const { return impl_->step_rows > 16 && impl_->step_graph_new; }
double EngineModel::spec_cost(int sequences, int rows) const {
  return impl_->step_rows > 16 && sequences >= impl_->wide_from ? impl_->cost_c0 + impl_->cost_c1 * sequences * rows : 0.0;
}

void EngineModel::verify(const std::vector<SpecSeg> &segs) {
  if (!impl_->dflash) fail("verify without a drafter");
  impl_->step_graph_new = false;
  const int N = static_cast<int>(segs.size());
  if (N < 1 || N > impl_->num_slots) fail("verify: " + std::to_string(N) + " segments outside 1.." + std::to_string(impl_->num_slots));
  const int sr = segs[0].rows;
  const bool long_chain = (N == 1 && !segs[0].parent && sr > 16 && sr <= std::max(impl_->copy_max_rows, impl_->wide_tree_rows));
  const bool wide_tree = (N == 1 && segs[0].parent != nullptr && sr > 16 && sr <= impl_->wide_tree_rows);
  if (!long_chain && !wide_tree && (sr < 1 || sr > 16 || N * sr > impl_->step_rows))
    fail("verify: invalid segment shape " + std::to_string(N) + "x" + std::to_string(sr));
  uint32_t seen = 0;
  std::vector<int> vslots(static_cast<size_t>(N));
  std::vector<int64_t> vp0s(static_cast<size_t>(N));
  std::vector<int32_t> toks(static_cast<size_t>(N * sr));
  std::vector<uint64_t> trees(static_cast<size_t>(N), 0);
  std::vector<int32_t> rope_pos(static_cast<size_t>(N * sr), 0);
  bool is_tree = false;
  for (int k = 0; k < N; ++k) {
    const SpecSeg &g = segs[static_cast<size_t>(k)];
    if (g.slot < 0 || g.slot >= impl_->num_slots) fail("verify: slot " + std::to_string(g.slot) + " out of range");
    if ((impl_->pending_prefill && impl_->pending_prefill->slot == g.slot) || (impl_->part.active && impl_->part.slot == g.slot)) fail("verify on a partially prefilled slot");
    if (seen & (1u << g.slot)) fail("verify: duplicate slot " + std::to_string(g.slot));
    seen |= (1u << g.slot);
    if (g.rows != sr || !g.tokens) fail("verify: segments must have equal rows and non-null tokens");
    const int64_t p0 = impl_->pos[static_cast<size_t>(g.slot)];
    check_context(p0, sr, impl_->max_ctx);
    vslots[static_cast<size_t>(k)] = g.slot;
    vp0s[static_cast<size_t>(k)] = p0;
    for (int j = 0; j < sr; ++j) {
      if (g.tokens[j] < 0 || g.tokens[j] >= impl_->cfg.vocab) fail("verify: token id out of range");
      toks[static_cast<size_t>(k * sr + j)] = g.tokens[j];
      rope_pos[static_cast<size_t>(k * sr + j)] = static_cast<int32_t>(p0 + j);
    }
    if (g.parent) {
      is_tree = true;
      uint64_t tw = kernels::kTreeFlag;
      int32_t depths[kernels::kWideTreeRows] = {};
      uint32_t ancm[kernels::kWideTreeRows] = {};
      ancm[0] = 1u;
      for (int j = 1; j < sr; ++j) {
        const int p = g.parent[j];
        if (p < 0 || p >= j) fail("verify: invalid tree parent");
        depths[j] = depths[p] + 1;
        if (depths[j] >= kernels::kTreeRows) fail("verify: tree depth exceeds 15");
        ancm[j] = ancm[p] | (1u << j);
        if (sr <= 16) tw |= static_cast<uint64_t>(p & 15) << (4 * j);
      }
      trees[static_cast<size_t>(k)] = tw;
      for (int j = 0; j < sr; ++j) rope_pos[static_cast<size_t>(k * sr + j)] = static_cast<int32_t>(p0 + depths[j]);
      if (wide_tree || impl_->num_slots == 1) {
        for (int c = 0; c < impl_->C; ++c) {
          auto &S = impl_->cs[static_cast<size_t>(c)];
          sycl::queue &qc = impl_->fab.compute(static_cast<size_t>(c));
          std::memcpy(S.tree_depths_h, depths, static_cast<size_t>(sr) * sizeof(int32_t));
          qc.memcpy(S.tree_depths_d, S.tree_depths_h, static_cast<size_t>(sr) * sizeof(int32_t));
          if (wide_tree) {
            std::memcpy(S.tree_ancm_h, ancm, static_cast<size_t>(sr) * sizeof(uint32_t));
            qc.memcpy(S.tree_ancm_d, S.tree_ancm_h, static_cast<size_t>(sr) * sizeof(uint32_t));
          } else {
            std::memset(S.tree_rec_h, 0, kernels::kSegRec * sizeof(int32_t));
            kernels::rec_word_set(S.tree_rec_h, kernels::kSegTree, kernels::kSegTreeHi, tw);
            qc.memcpy(S.tree_rec_d, S.tree_rec_h, kernels::kSegRec * sizeof(int32_t));
          }
        }
      }
    }
  }
  for (int k = 0; k < N; ++k) impl_->ensure_reserved(vslots[static_cast<size_t>(k)], vp0s[static_cast<size_t>(k)], vp0s[static_cast<size_t>(k)] + sr);
  impl_->verify_slots = std::move(vslots);
  impl_->verify_p0s = std::move(vp0s);
  impl_->verify_seg_rows = sr;
  impl_->verify_rows = N * sr;
  impl_->verify_is_tree = is_tree;
  if (impl_->graft) {
    std::vector<int> seg_lens(static_cast<size_t>(N), sr);
    std::vector<const int *> seg_parents(static_cast<size_t>(N), nullptr);
    for (int k = 0; k < N; ++k) seg_parents[static_cast<size_t>(k)] = segs[static_cast<size_t>(k)].parent;
    impl_->graft->begin_verify_segments(impl_->verify_slots, seg_lens, toks.data(), seg_parents);
  }
  Impl::RunSpec sp;
  sp.n_segs = N;
  sp.seg_m = sr;
  sp.feat_mode = long_chain ? 1 : 2;
  sp.decode_head = true;
  sp.multi_slot = (!long_chain && !wide_tree && impl_->num_slots > 1);
  sp.is_tree = is_tree;
  sp.is_verify = true;
  sp.slot0 = impl_->verify_slots[0];
  sp.tokens = toks.data();
  sp.seg_slots = impl_->verify_slots.data();
  sp.seg_p0 = impl_->verify_p0s.data();
  sp.seg_trees = is_tree ? trees.data() : nullptr;
  sp.row_rope_pos = is_tree ? rope_pos.data() : nullptr;
  impl_->run(sp);
  impl_->cap_src = long_chain ? impl_->dflash->prefill_features(0) : impl_->dflash->step_features(0);
  impl_->cap_rows = N * sr;
}

std::vector<std::vector<int32_t>> EngineModel::accept(const std::vector<SpecAccept> &a) {
  if (!impl_->dflash) fail("accept without a drafter");
  const int N = static_cast<int>(a.size());
  if (N < 1 || N != static_cast<int>(impl_->verify_slots.size())) fail("accept: segment count mismatch");
  const int R = impl_->verify_seg_rows;
  const int total_R = N * R;
  if (impl_->row_split) fail("accept: row_split has no drafter");
  const bool long_chain = (N == 1 && R > 16 && !impl_->verify_is_tree && a[0].path == nullptr);
  const bool wide_tree = (N == 1 && R > 16 && R <= impl_->wide_tree_rows && (impl_->verify_is_tree || a[0].path != nullptr));
  if (long_chain) {
    if (R > std::max(impl_->copy_max_rows, impl_->wide_tree_rows))
      fail("accept: invalid long copy verify shape");
    impl_->logits_on_device = false;
    impl_->verify_logits_in_gu = false;
    const SpecAccept &x = a[0];
    const int slot = impl_->verify_slots[0];
    const int64_t p0 = impl_->verify_p0s[0];
    if (x.n < 1 || x.n > R || !x.next) fail("accept: rows/keep");
    if (impl_->kvqsa && R <= MuseKvQsa::kMaxDecodeRows) {
      for (int c = 0; c < impl_->C; ++c) {
        impl_->kvqsa->commit_accepted(c, impl_->fab.compute(static_cast<size_t>(c)), slot, p0, nullptr, x.n);
      }
    }
    impl_->pos[static_cast<size_t>(slot)] = p0 + x.n;
    if (impl_->graft) impl_->graft->commit_verify(slot, x.n - 1);
    std::vector<std::vector<int32_t>> out(1);
    auto td0 = std::chrono::steady_clock::now();
    const bool tp_col = (impl_->C > 1 && !impl_->row_split);
    std::vector<arch::DFlash::Lend> lend(static_cast<size_t>(impl_->C));
    for (int c = 0; c < impl_->C; ++c) {
      auto &S = impl_->cs[static_cast<size_t>(c)];
      lend[static_cast<size_t>(c)].t = S.df_t;
      lend[static_cast<size_t>(c)].tn = S.df_tn;
      lend[static_cast<size_t>(c)].part = S.df_part;
      lend[static_cast<size_t>(c)].ykv = S.df_ykv;
      if (tp_col) lend[static_cast<size_t>(c)].wire = &S.wire;
    }
    const int par = tp_col ? static_cast<int>(impl_->pf_parity++ & 1u) : 0;
    impl_->dflash->prefill_ctx(x.n, p0, slot, lend, par, 0);
    const int max_d = impl_->wide_tree_rows > 16 ? (impl_->wide_tree_rows - 1) : impl_->drafter_depth_max;
    const int di = std::max(0, std::min(x.depth, max_d));
    int block = di > 0 ? std::min(di, impl_->drafter_depth_max) + 1 : 0;
    if (block > 0) block = static_cast<int>(std::min<int64_t>(block, impl_->max_ctx - impl_->pos[static_cast<size_t>(slot)]));
    if (block >= 2) {
      auto res = impl_->dflash->pass({arch::DFlash::Seg{slot, 0, impl_->pos[static_cast<size_t>(slot)], x.next[x.n - 1]}}, 0, block, 0, 1);
      if (!res.empty()) {
        out[0] = std::move(res[0]);
        const int fit = static_cast<int>(std::min<int64_t>(di, std::max<int64_t>(0, impl_->max_ctx - impl_->pos[static_cast<size_t>(slot)] - 1)));
        if (static_cast<int>(out[0].size()) > fit) out[0].resize(static_cast<size_t>(fit));
      }
      auto tp = impl_->dflash->tree_parents(0);
      if (tp.size() > out[0].size() + 1) tp.resize(out[0].size() + 1);
      bool tp_ok = (tp.size() == out[0].size() + 1 && !tp.empty() && tp[0] == -1);
      for (size_t j = 1; tp_ok && j < tp.size(); ++j) tp_ok = (tp[j] >= 0 && tp[j] < static_cast<int>(j));
      if (!tp_ok && !tp.empty()) out[0].clear(), tp.clear();
      impl_->tree_parents_[static_cast<size_t>(slot)] = out[0].empty() ? std::vector<int>{} : std::move(tp);
    } else {
      impl_->tree_parents_[static_cast<size_t>(slot)].clear();
    }
    if (impl_->prof) {
      impl_->fab.compute(0).wait();
      impl_->p_ver.dflash_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }
    return out;
  }
  if (R < 1 || (!wide_tree && total_R > impl_->step_rows) || (wide_tree && total_R > impl_->wide_tree_rows)) fail("accept: invalid verify rows");
  const int ctx_R = wide_tree ? 16 : R;
  const int stage_n = wide_tree ? ctx_R : total_R;
  int feat_map[arch::DFlash::kRows] = {};
  for (int r = 0; r < stage_n; ++r) feat_map[r] = r;
  bool any_off_chain = false;
  std::array<bool, MuseKvQsa::kMaxSegments> off_chain_qsa_arr{};
  const int KVHl = impl_->kv_heads_local();
  for (int i = 0; i < N; ++i) {
    const SpecAccept &x = a[static_cast<size_t>(i)];
    const int slot = impl_->verify_slots[static_cast<size_t>(i)];
    const int64_t p0 = impl_->verify_p0s[static_cast<size_t>(i)];
    if (x.n < 1 || x.n > R || !x.next) fail("accept: rows/keep");
    // Block-16 DFlash-2 trees have depth <= 15 (enforced in verify()), so any accepted root-to-leaf path has x.n <= 16.
    if (wide_tree && x.n > 16) fail("accept: wide tree accepted path exceeds 16 rows");
    bool off_chain_qsa = false;
    if (x.path) {
      bool off_chain = false;
      for (int r = 0; r < x.n; ++r) {
        if (x.path[r] < 0 || x.path[r] >= R || (r > 0 && x.path[r] <= x.path[r - 1]))
          fail("accept: invalid tree path");
        if (x.path[r] != r) off_chain = true;
      }
      if (off_chain) {
        any_off_chain = true;
        for (int c = 0; c < impl_->C; ++c) {
          auto &S = impl_->cs[static_cast<size_t>(c)];
          sycl::queue &qc = impl_->fab.compute(static_cast<size_t>(c));
          int32_t *ph = S.path_h + static_cast<size_t>(i) * 16;
          int32_t *pd = S.path_d + static_cast<size_t>(i) * 16;
          for (int r = 0; r < x.n; ++r) ph[r] = static_cast<int32_t>(x.path[r]);
          qc.memcpy(pd, ph, static_cast<size_t>(x.n) * sizeof(int32_t));
          static const bool one_launch = [] { const char *e = std::getenv("XEN_MUSE_COMPACT1"); return !e || std::string(e) != "0"; }();
          if (((impl_->kv_i4 && !impl_->kv_swa_i8) || impl_->kv_i8) && impl_->cfg.head_dim == 128 && one_launch) {
            auto &tab = impl_->compact_tab[static_cast<size_t>(c)];
            if (!tab) {
              const size_t NL = static_cast<size_t>(impl_->cfg.layers);
              std::vector<gpu::KvCompactLayer> t(NL);
              for (size_t l = 0; l < NL; ++l)
                t[l] = {impl_->kv_i8 ? reinterpret_cast<uint8_t *>(S.kv_k8[l]) : S.kv_k4[l], impl_->kv_i8 ? reinterpret_cast<uint8_t *>(S.kv_v8[l]) : S.kv_v4[l],
                        impl_->kv_i8 ? reinterpret_cast<uint32_t *>(S.kv_ks[l]) : S.kv_ks4[l], impl_->kv_i8 ? reinterpret_cast<uint32_t *>(S.kv_vs[l]) : S.kv_vs4[l],
                        S.ring_pages[l], S.slot_pages[l], S.ring_pages[l] == 0 ? S.page_table_glob : nullptr};
              tab = impl_->alloc<gpu::KvCompactLayer>(c, NL);
              qc.memcpy(tab, t.data(), NL * sizeof(t[0])).wait();
            }
            (impl_->kv_i8 ? gpu::kv_compact_i8_layers : gpu::kv_compact_i4_layers)(qc, tab, impl_->cfg.layers, KVHl, p0, pd, x.n, slot);
          } else
          for (int l = 0; l < impl_->cfg.layers; ++l) {
            const int spg = S.slot_pages[static_cast<size_t>(l)];
            if (impl_->layer_is_i4(l))
              gpu::kv_compact_i4(qc, S.kv_k4[static_cast<size_t>(l)], S.kv_v4[static_cast<size_t>(l)],
                                 S.kv_ks4[static_cast<size_t>(l)], S.kv_vs4[static_cast<size_t>(l)],
                                 KVHl, impl_->cfg.head_dim, S.ring_pages[static_cast<size_t>(l)], p0, pd, x.n, slot, spg,
                                 S.ring_pages[static_cast<size_t>(l)] == 0 ? S.page_table_glob : nullptr);
            else if (impl_->layer_is_i8(l))
              gpu::kv_compact_i8(qc, S.kv_k8[static_cast<size_t>(l)], S.kv_v8[static_cast<size_t>(l)],
                                 S.kv_ks[static_cast<size_t>(l)], S.kv_vs[static_cast<size_t>(l)],
                                 KVHl, impl_->cfg.head_dim, S.ring_pages[static_cast<size_t>(l)], p0, pd, x.n, slot, spg,
                                 S.ring_pages[static_cast<size_t>(l)] == 0 ? S.page_table_glob : nullptr);
            else
              gpu::kv_compact_bf16(qc, S.kv_k[static_cast<size_t>(l)], S.kv_v[static_cast<size_t>(l)],
                                   KVHl, impl_->cfg.head_dim, S.ring_pages[static_cast<size_t>(l)], p0, pd, x.n, slot, spg,
                                   S.ring_pages[static_cast<size_t>(l)] == 0 ? S.page_table_glob : nullptr);
          }
        }
        off_chain_qsa = true;
        for (int r = 0; r < ctx_R; ++r) feat_map[i * ctx_R + r] = i * R + x.path[std::min(r, x.n - 1)];
      }
    }
    if (i < MuseKvQsa::kMaxSegments) off_chain_qsa_arr[static_cast<size_t>(i)] = off_chain_qsa;
    impl_->pos[static_cast<size_t>(slot)] = p0 + x.n;
    if (impl_->graft) {
      const int accepted_node = x.path ? x.path[x.n - 1] : (x.n - 1);
      impl_->graft->commit_verify(slot, accepted_node);
    }
  }
  if (impl_->kvqsa && N >= 1 && N <= MuseKvQsa::kMaxSegments && total_R <= MuseKvQsa::kMaxDecodeRows) {
    for (int c = 0; c < impl_->C; ++c) {
      auto &S = impl_->cs[static_cast<size_t>(c)];
      sycl::queue &qc = impl_->fab.compute(static_cast<size_t>(c));
      std::array<MuseKvQsa::CommitItem, MuseKvQsa::kMaxSegments> items{};
      for (int i = 0; i < N; ++i) {
        auto &ci = items[static_cast<size_t>(i)];
        ci.slot = impl_->verify_slots[static_cast<size_t>(i)];
        ci.row_offset = i * R;
        ci.n_acc = a[static_cast<size_t>(i)].n;
        ci.p0 = impl_->verify_p0s[static_cast<size_t>(i)];
        ci.path_d = off_chain_qsa_arr[static_cast<size_t>(i)] ? (S.path_d + static_cast<size_t>(i) * 16) : nullptr;
      }
      impl_->kvqsa->commit_accepted_batch(c, qc, items.data(), N);
    }
  }
  if (any_off_chain) {
    impl_->dflash->save_step_features(total_R);
    impl_->dflash->stage_step_features(feat_map, stage_n);
  }
  int going = 0;
  for (int i = 0; i < N; ++i)
    if (a[static_cast<size_t>(i)].depth > 0) ++going;
  const int step_seqs = std::max(1, going);
  const int max_d = (step_seqs == 1 && impl_->wide_tree_rows > 16) ? (impl_->wide_tree_rows - 1) : impl_->drafter_depth_max;
  impl_->draft_wire_check();
  std::vector<std::vector<int32_t>> out(static_cast<size_t>(N));
  auto td0 = std::chrono::steady_clock::now();
  for (int ia = 0; ia < N;) {
    const bool dr = a[static_cast<size_t>(ia)].depth > 0;
    int ib = ia + 1;
    int dmax = std::max(0, std::min(a[static_cast<size_t>(ia)].depth, max_d));
    while (ib < N && (a[static_cast<size_t>(ib)].depth > 0) == dr) {
      dmax = std::max(dmax, std::min(a[static_cast<size_t>(ib)].depth, max_d));
      ++ib;
    }
    int block = dr && dmax > 0 ? std::min(dmax, impl_->drafter_depth_max) + 1 : 0;
    for (int i = ia; i < ib; ++i) {
      const int slot = impl_->verify_slots[static_cast<size_t>(i)];
      if (block > 0) block = static_cast<int>(std::min<int64_t>(block, impl_->max_ctx - impl_->pos[static_cast<size_t>(slot)]));
    }
    if (block < 2) block = 0;
    const int run_n = ib - ia;
    const int g = block > 0 ? std::max(1, impl_->step_rows / block) : run_n;
    for (int i0 = 0; i0 < run_n; i0 += g) {
      const int i1 = std::min(run_n, i0 + g);
      std::vector<arch::DFlash::Seg> part;
      part.reserve(static_cast<size_t>(i1 - i0));
      for (int j = i0; j < i1; ++j) {
        const int idx = ia + j;
        const int slot = impl_->verify_slots[static_cast<size_t>(idx)];
        const SpecAccept &x = a[static_cast<size_t>(idx)];
        part.push_back(arch::DFlash::Seg{slot, impl_->verify_p0s[static_cast<size_t>(idx)], impl_->pos[static_cast<size_t>(slot)], x.next[x.n - 1]});
      }
      auto res = impl_->dflash->pass(part, ctx_R, block, (ia + i0) * ctx_R, step_seqs);
      for (int j = i0; j < i1; ++j) {
        const int idx = ia + j;
        const int slot = impl_->verify_slots[static_cast<size_t>(idx)];
        const int di = std::max(0, std::min(a[static_cast<size_t>(idx)].depth, max_d));
        auto &v = out[static_cast<size_t>(idx)];
        if (static_cast<size_t>(j - i0) < res.size()) v = std::move(res[static_cast<size_t>(j - i0)]);
        const int fit = static_cast<int>(std::min<int64_t>(di, std::max<int64_t>(0, impl_->max_ctx - impl_->pos[static_cast<size_t>(slot)] - 1)));
        if (static_cast<int>(v.size()) > fit) v.resize(static_cast<size_t>(fit));
        auto tp = impl_->dflash->tree_parents(j - i0);
        if (tp.size() > v.size() + 1) tp.resize(v.size() + 1);
        bool tp_ok = (tp.size() == v.size() + 1 && !tp.empty() && tp[0] == -1);
        for (size_t ti = 1; tp_ok && ti < tp.size(); ++ti) tp_ok = (tp[ti] >= 0 && tp[ti] < static_cast<int>(ti));
        if (!tp_ok && !tp.empty()) v.clear(), tp.clear();
        impl_->tree_parents_[static_cast<size_t>(slot)] = v.empty() ? std::vector<int>{} : std::move(tp);
      }
    }
    ia = ib;
  }
  if (impl_->prof) {
    impl_->fab.compute(0).wait();
    impl_->p_ver.dflash_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
  }
  return out;
}

std::vector<int> EngineModel::draft_parents(int slot) const {
  if (slot < 0 || slot >= impl_->num_slots) return {};
  return impl_->tree_parents_[static_cast<size_t>(slot)];
}

void EngineModel::warm_up_done() {
  impl_->draft_wire_check(true);
  impl_->wire_serving.store(true, std::memory_order_release);
}

bool EngineModel::verifies_trees(std::span<const int> slots, std::span<const int>) const {
  return impl_->dflash != nullptr && impl_->opts.drafter_tree > 0 && static_cast<int>(slots.size()) <= impl_->tree_seqs;
}

bool EngineModel::device_sample() const {
  return impl_->gpu_sampler != nullptr && !impl_->row_split;
}

bool EngineModel::sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) {
  if (!impl_->gpu_sampler || impl_->row_split || !impl_->logits_on_device || rows < 1 || rows > impl_->verify_rows)
    return false;
  impl_->fetch_done = 0;
  const int Vl = impl_->cfg.vocab / impl_->C;
  std::vector<const float *> lptrs(static_cast<size_t>(impl_->C));
  for (int c = 0; c < impl_->C; ++c)
    lptrs[static_cast<size_t>(c)] = impl_->verify_logits_in_gu ? impl_->cs[static_cast<size_t>(c)].gu_f : impl_->cs[static_cast<size_t>(c)].logits_d;
  static const bool use_cached_rmax = [] {
    const char *e = std::getenv("XEN_MUSE_CACHED_RMAX");
    if (!e || !*e) return true;
    return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0;
  }();
  const bool have_cached = use_cached_rmax && rows <= impl_->picks_n &&
                           static_cast<int>(impl_->vals_host.size()) >= rows &&
                           static_cast<int>(impl_->picks_host.size()) >= rows;
  return impl_->gpu_sampler->sample(lptrs, Vl, rows, reqs,
                                    have_cached ? impl_->vals_host.data() : nullptr,
                                    have_cached ? impl_->picks_host.data() : nullptr,
                                    out, /*round_bf16=*/false);
}

bool EngineModel::prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) {
  if (!impl_->gpu_sampler || impl_->row_split || impl_->verify_logits_in_gu) return false;
  const int Vl = impl_->cfg.vocab / impl_->C;
  std::vector<const float *> lptrs(static_cast<size_t>(impl_->C));
  for (int c = 0; c < impl_->C; ++c) lptrs[static_cast<size_t>(c)] = impl_->cs[static_cast<size_t>(c)].logits_d;
  return impl_->gpu_sampler->sample(lptrs, Vl, 1, &req, nullptr, nullptr, &out, /*round_bf16=*/false);
}

int EngineModel::cand_tiles() const {
  return impl_->cands ? arch::HeadCands::max_tiles() : 0;
}

void EngineModel::fetch_after_verify(int T) {
  impl_->fetch_arm = T;
}

int EngineModel::logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) {
  if (!impl_->cands || !impl_->logits_on_device || rows < 1 || rows > impl_->verify_rows || T < 1 || T > arch::HeadCands::max_tiles())
    return 0;
  if (impl_->verify_logits_in_gu) {
    impl_->fetch_done = 0;
    const int Vl = (impl_->C > 1 && !impl_->row_split) ? impl_->cfg.vocab / impl_->C : impl_->cfg.vocab;
    ids.clear();
    vals.clear();
    int n_per_row = 0;
    std::vector<int32_t> cids;
    std::vector<float> cvals;
    std::vector<const float *> lptrs(static_cast<size_t>(impl_->C));
    for (int r0 = 0; r0 < rows; r0 += 16) {
      const int chunk = std::min(16, rows - r0);
      for (int c = 0; c < impl_->C; ++c)
        lptrs[static_cast<size_t>(c)] = impl_->cs[static_cast<size_t>(c)].gu_f + static_cast<size_t>(r0) * Vl;
      const int cn = impl_->cands->run(lptrs, chunk, T, cids, cvals);
      if (cn <= 0 || (n_per_row > 0 && cn != n_per_row)) return 0;
      n_per_row = cn;
      ids.insert(ids.end(), cids.begin(), cids.end());
      vals.insert(vals.end(), cvals.begin(), cvals.end());
    }
    return n_per_row;
  }
  if (impl_->fetch_done == T) {
    impl_->fetch_done = 0;
    return impl_->cands->collect(rows, T, ids, vals);
  }
  impl_->fetch_done = 0;
  std::vector<const float *> lptrs(static_cast<size_t>(impl_->C));
  for (int c = 0; c < impl_->C; ++c) lptrs[static_cast<size_t>(c)] = impl_->cs[static_cast<size_t>(c)].logits_d;
  return impl_->cands->run(lptrs, rows, T, ids, vals);
}

void EngineModel::picks(int rows, int32_t *out) {
  if (rows < 1 || rows > impl_->picks_n) fail("picks: " + std::to_string(rows) + " rows, " + std::to_string(impl_->picks_n) + " picked");
  for (int r = 0; r < rows; ++r) out[r] = impl_->picks_host[static_cast<size_t>(r)];
}

void EngineModel::logits(int rows, std::vector<float> &out) {
  const int V = impl_->cfg.vocab;
  if (impl_->logits_on_device) {  // a verify: the rows are still in logits_d (the drafter pass does not touch it)
    if (rows < 1 || rows > impl_->verify_rows) fail("logits: " + std::to_string(rows) + " rows, " + std::to_string(impl_->verify_rows) + " verified");
    out.resize(static_cast<size_t>(rows) * V);
    if (impl_->C > 1 && !impl_->row_split) {
      const int Vl = V / impl_->C;
      const size_t shard_n = static_cast<size_t>(rows) * Vl;
      impl_->logits_shards.resize(static_cast<size_t>(impl_->C));
      for (int c = 0; c < impl_->C; ++c) {
        const float *src = impl_->verify_logits_in_gu ? impl_->cs[static_cast<size_t>(c)].gu_f : impl_->cs[static_cast<size_t>(c)].logits_d;
        impl_->logits_shards[static_cast<size_t>(c)].resize(shard_n);
        impl_->fab.compute(static_cast<size_t>(c)).memcpy(impl_->logits_shards[static_cast<size_t>(c)].data(), src, shard_n * sizeof(float));
      }
      for (int c = 0; c < impl_->C; ++c) impl_->fab.compute(static_cast<size_t>(c)).wait();
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < impl_->C; ++c) {
          std::memcpy(out.data() + static_cast<size_t>(r) * V + static_cast<size_t>(c) * Vl,
                      impl_->logits_shards[static_cast<size_t>(c)].data() + static_cast<size_t>(r) * Vl,
                      static_cast<size_t>(Vl) * sizeof(float));
        }
      }
    } else {
      const float *src0 = impl_->verify_logits_in_gu ? impl_->cs[0].gu_f : impl_->cs[0].logits_d;
      impl_->fab.compute(0).memcpy(out.data(), src0, out.size() * sizeof(float)).wait();
    }
    return;
  }
  if (rows != 1) fail("logits: one row without a verify");
  out.assign(impl_->row_host.begin(), impl_->row_host.begin() + V);
}

void EngineModel::capture_enable(bool on) {
  if (impl_->cap_on != on) impl_->step_graphs.clear();
  impl_->cap_on = on;
  if (!on) impl_->cap_src = nullptr, impl_->cap_rows = 0;
}

bool EngineModel::capture_enabled() const { return impl_->cap_on; }

void EngineModel::capture_take(int rows, std::vector<uint16_t> &taps, std::vector<uint16_t> &head_input) {
  Impl &I = *impl_;
  if (!I.cap_on) fail("capture not enabled");
  if (!I.dflash) fail("capture needs the DFlash-2 drafter loaded (its feature buffers hold the taps)");
  if (!I.cap_src || rows != I.cap_rows) fail("capture_take: rows do not match the last prefill/step/verify");
  const int H = I.cfg.hidden;
  const int F = I.dflash->feat_cols();
  if (F != 5 * H) fail("capture expects the 5 taps of one card (" + std::to_string(F) + " != 5 x " + std::to_string(H) + ")");
  sycl::queue &q = I.fab.compute(0);
  taps.resize(static_cast<size_t>(rows) * F);
  head_input.resize(static_cast<size_t>(rows) * H);
  q.memcpy(taps.data(), I.cap_src, taps.size() * 2).wait();          // the bf16 taps the drafter reads
  q.memcpy(head_input.data(), I.cs[0].xn, head_input.size() * 2).wait();  // the post-final-norm head input
}

bool EngineModel::spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) {
  if (impl_->row_split) {
    if (err) *err = "Muse Tier-2 spill requires XEN_MUSE_TP2_ROW=0";
    return false;
  }
  if (snap_capacity() <= 0) {
    if (err) *err = "Muse Tier-2 spill requires prefix cache snapshots (--prefix-cache 1)";
    return false;
  }
  if (dir.empty()) {
    if (err) *err = "empty spill directory";
    return false;
  }
  spill_clear();
  impl_->disk_spill.close();
  impl_->spill_enabled = false;
  impl_->spill_ram_mode = false;
  impl_->ram_evictions = 0;
  if (Impl::is_ram_spill_dir(dir)) {
    impl_->ram_cap = cap_bytes > 0 ? cap_bytes : Impl::auto_ram_cap_bytes();
    impl_->spill_ram_mode = true;
    impl_->spill_enabled = true;
    return true;
  }
  if (!impl_->disk_spill.open(dir, cap_bytes, err)) return false;
  impl_->spill_ram_mode = false;
  impl_->spill_enabled = true;
  return true;
}

bool EngineModel::spill_on() const { return impl_->spill_enabled; }

bool EngineModel::spill_ephemeral() const { return impl_->spill_enabled && impl_->spill_ram_mode; }

uint64_t EngineModel::spill_model_tag() const { return impl_->spill_tag; }

uint64_t EngineModel::spill_cap_bytes() const {
  if (!impl_->spill_enabled) return 0;
  return impl_->spill_ram_mode ? impl_->ram_cap : impl_->disk_spill.cap_bytes();
}

size_t EngineModel::spill_record_bytes(int64_t tokens) const {
  return impl_->spill_payload_bytes_for_pages(impl_->active_glob_pages(tokens));
}

uint64_t EngineModel::kv_spill(int slot, int64_t tokens) { return kv_spill_for(slot, tokens, 0); }

uint64_t EngineModel::kv_spill_for(int slot, int64_t tokens, uint64_t snap_key) {
  if (!impl_->spill_enabled || slot < 0 || slot >= impl_->num_slots || tokens <= 0) return 0;
  const int n_glob = impl_->active_glob_pages(std::min(tokens, impl_->max_ctx));
  if (n_glob <= 0) return 0;
  if (impl_->kv_shared() && impl_->kvp_.held_pages(slot) < n_glob) return 0;
  const size_t n_reps = impl_->kv_reps.size();
  const size_t glob_shard_bytes = static_cast<size_t>(n_glob) * impl_->glob_page_shard_bytes;
  model::KvSpill::Meta meta;
  meta.kind = model::KvSpill::kSlotKv;
  meta.companion = snap_key;  // the cap keeps or evicts the two together
  meta.slot = slot;
  meta.pos = tokens;
  meta.aux[0] = n_glob;
  meta.aux[1] = static_cast<int64_t>(n_reps);
  meta.aux[2] = static_cast<int64_t>(impl_->C);
  meta.aux[3] = static_cast<int64_t>(impl_->spill_tag);
  meta.bytes = glob_shard_bytes * n_reps;
  if (impl_->spill_ram_mode) {
    if (impl_->ram_cap > 0 && meta.bytes > impl_->ram_cap) return 0;
    for (size_t ri = 0; ri < n_reps; ++ri)
      if (!impl_->ensure_bounce(impl_->kv_reps[ri])) return 0;
    Impl::RamRec rec;
    if (!rec.data.alloc(meta.bytes)) return 0;
    const uint64_t key = ++impl_->ram_next_key;
    meta.key = key;
    rec.meta = meta;
    char *dst_p = rec.data.data();
    std::vector<std::vector<Impl::DevSpan>> spans(n_reps);
    for (size_t ri = 0; ri < n_reps; ++ri)
      impl_->collect_glob_spans(impl_->kv_reps[ri], slot, n_glob, dst_p + ri * glob_shard_bytes, spans[ri]);
    if (!impl_->dma_spans_parallel(impl_->kv_reps, spans, /*d2h=*/true)) return 0;
    impl_->ram_evict_to_fit(rec.data.size(), snap_key);
    if (snap_key != 0 && !impl_->ram_recs.count(snap_key)) return 0;  // no image without its snapshot
    if (impl_->ram_cap > 0 && impl_->ram_bytes + rec.data.size() > impl_->ram_cap) return 0;  // no room beside its snapshot
    impl_->ram_bytes += rec.data.size();
    impl_->ram_recs.emplace(key, std::move(rec));
    impl_->ram_order.push_back(key);
    return key;
  }
  if (!impl_->disk_spill.is_open()) return 0;
  meta.key = impl_->disk_spill.next_key();
  model::KvSpill::Out out;
  std::string err;
  if (!out.open(impl_->disk_spill, meta, &err)) return 0;
  for (size_t ri = 0; ri < n_reps; ++ri) {
    const int c = impl_->kv_reps[ri];
    if (!impl_->ensure_bounce(c)) return 0;
    auto &S = impl_->cs[static_cast<size_t>(c)];
    sycl::queue &qc = impl_->fab.compute(static_cast<size_t>(c));
    std::vector<std::pair<char *, size_t>> pieces;
    for (int l = 0; l < impl_->cfg.layers; ++l) {
      if (impl_->cfg.local[static_cast<size_t>(l)] != 0) continue;
      impl_->for_each_global_piece(c, l, slot, n_glob, [&](char *p, size_t len) { pieces.push_back({p, len}); });
    }
    size_t pi = 0, poff = 0;
    while (pi < pieces.size()) {
      size_t used = 0;
      while (pi < pieces.size() && used < S.spill_bounce_bytes) {
        const size_t take = std::min(pieces[pi].second - poff, S.spill_bounce_bytes - used);
        if (take > 0) qc.memcpy(S.spill_bounce + used, pieces[pi].first + poff, take);
        used += take;
        poff += take;
        if (poff == pieces[pi].second) { ++pi; poff = 0; }
      }
      if (used > 0) {
        qc.wait();
        if (!out.write(S.spill_bounce, used)) return 0;
      }
    }
  }
  if (!out.finish(&err)) return 0;
  return meta.key;
}

bool EngineModel::kv_restore(int slot, uint64_t key, int64_t tokens) {
  if (!impl_->spill_enabled || key == 0 || slot < 0 || slot >= impl_->num_slots || tokens <= 0) return false;
  const size_t n_reps = impl_->kv_reps.size();
  if (impl_->spill_ram_mode) {
    auto it = impl_->ram_recs.find(key);
    if (it == impl_->ram_recs.end()) return false;
    const auto &rec = it->second;
    const model::KvSpill::Meta &m = rec.meta;
    if (m.kind != model::KvSpill::kSlotKv || m.pos != tokens || m.aux[1] != static_cast<int64_t>(n_reps) ||
        m.aux[2] != static_cast<int64_t>(impl_->C) || m.aux[3] != static_cast<int64_t>(impl_->spill_tag)) return false;
    // Audit 160-G: a KV image is only good beside the snapshot it was written with (kv_spill_for sets companion).
    // BatchEngine checks spill_has(snap_key) before it calls here; this is the same check at the model boundary, as
    // ling33 does (engine_gpu.cpp). A record whose snapshot is gone is a miss, not a restore.
    if (m.companion != 0 && !spill_has(m.companion)) return false;
    const int n_glob = static_cast<int>(m.aux[0]);
    if (n_glob <= 0 || impl_->active_glob_pages(m.pos) != n_glob) return false;
    if (impl_->kv_shared() && impl_->kvp_.held_pages(slot) < n_glob) return false;
    const size_t glob_shard_bytes = static_cast<size_t>(n_glob) * impl_->glob_page_shard_bytes;
    if (rec.data.size() != glob_shard_bytes * n_reps) return false;
    std::vector<int> all_cards(static_cast<size_t>(impl_->C));
    std::vector<std::vector<Impl::DevSpan>> spans(static_cast<size_t>(impl_->C));
    for (int c = 0; c < impl_->C; ++c) {
      all_cards[static_cast<size_t>(c)] = c;
      const size_t ri = static_cast<size_t>(impl_->kv_shard_idx[static_cast<size_t>(c)]);
      impl_->collect_glob_spans(c, slot, n_glob, const_cast<char *>(rec.data.data() + ri * glob_shard_bytes),
                                spans[static_cast<size_t>(c)]);
    }
    return impl_->dma_spans_parallel(all_cards, spans, /*d2h=*/false);
  }
  if (!impl_->disk_spill.is_open()) return false;
  model::KvSpill::In in;
  model::KvSpill::Meta m;
  std::string err;
  if (!in.open(impl_->disk_spill, key, &m, &err)) return false;
  if (m.kind != model::KvSpill::kSlotKv || m.pos != tokens || m.aux[1] != static_cast<int64_t>(n_reps) ||
      m.aux[2] != static_cast<int64_t>(impl_->C) || m.aux[3] != static_cast<int64_t>(impl_->spill_tag)) {
    in.close();
    return false;
  }
  // Audit 160-G: the same pairing check as the RAM path above (ling33 engine_gpu.cpp does this too).
  if (m.companion != 0 && !spill_has(m.companion)) {
    in.close();
    return false;
  }
  const int n_glob = static_cast<int>(m.aux[0]);
  if (n_glob <= 0 || impl_->active_glob_pages(m.pos) != n_glob) { in.close(); return false; }
  if (impl_->kv_shared() && impl_->kvp_.held_pages(slot) < n_glob) { in.close(); return false; }
  for (size_t ri = 0; ri < n_reps; ++ri) {
    std::vector<int> targets;
    for (int c = 0; c < impl_->C; ++c)
      if (impl_->kv_shard_idx[static_cast<size_t>(c)] == static_cast<int>(ri)) targets.push_back(c);
    if (targets.empty()) { in.close(); return false; }
    size_t chunk_cap = std::numeric_limits<size_t>::max();
    for (int c : targets) {
      if (!impl_->ensure_bounce(c)) { in.close(); return false; }
      chunk_cap = std::min(chunk_cap, impl_->cs[static_cast<size_t>(c)].spill_bounce_bytes);
    }
    const int rep = targets[0];
    std::vector<std::vector<std::pair<char *, size_t>>> pieces(targets.size());
    for (size_t ti = 0; ti < targets.size(); ++ti)
      for (int l = 0; l < impl_->cfg.layers; ++l) {
        if (impl_->cfg.local[static_cast<size_t>(l)] != 0) continue;
        impl_->for_each_global_piece(targets[ti], l, slot, n_glob,
                                     [&](char *p, size_t len) { pieces[ti].push_back({p, len}); });
      }
    const auto &p0 = pieces[0];
    size_t pi = 0, poff = 0;
    while (pi < p0.size()) {
      struct CopyOp { size_t idx; size_t off; size_t bounce_off; size_t len; };
      std::vector<CopyOp> ops;
      size_t used = 0;
      while (pi < p0.size() && used < chunk_cap) {
        const size_t take = std::min(p0[pi].second - poff, chunk_cap - used);
        if (take > 0) ops.push_back({pi, poff, used, take});
        used += take;
        poff += take;
        if (poff == p0[pi].second) { ++pi; poff = 0; }
      }
      if (used == 0) continue;
      char *rep_b = impl_->cs[static_cast<size_t>(rep)].spill_bounce;
      if (in.read(rep_b, used) != used) { in.close(); return false; }
      for (size_t ti = 0; ti < targets.size(); ++ti) {
        const int c = targets[ti];
        char *cb = impl_->cs[static_cast<size_t>(c)].spill_bounce;
        if (c != rep) std::memcpy(cb, rep_b, used);
        sycl::queue &qc = impl_->fab.compute(static_cast<size_t>(c));
        for (const auto &op : ops) qc.memcpy(pieces[ti][op.idx].first + op.off, cb + op.bounce_off, op.len);
      }
      for (int c : targets) impl_->fab.compute(static_cast<size_t>(c)).wait();
    }
  }
  if (!in.finish(&err)) return false;
  return true;
}

void EngineModel::spill_clear() {
  if (impl_->spill_ram_mode) {
    impl_->ram_recs.clear();
    impl_->ram_order.clear();
    impl_->ram_bytes = 0;
    return;
  }
  if (impl_->disk_spill.is_open()) {
    for (uint64_t k : impl_->disk_spill.keys()) impl_->disk_spill.erase(k);
  }
}

uint64_t EngineModel::snap_spill(int slot, int id) {
  if (!impl_->spill_enabled || slot < 0 || slot >= impl_->num_slots) return 0;
  if (id < 0 || id >= snap_capacity()) return 0;
  const auto &s = impl_->snaps[static_cast<size_t>(id)];
  if (s.pos <= 0 || s.pos > impl_->max_ctx || s.slot != slot) return 0;
  for (int c = 0; c < impl_->C; ++c) {
    if (s.host[static_cast<size_t>(c)].size() != impl_->loc_shard_bytes + impl_->df_card_bytes[static_cast<size_t>(c)])
      return 0;
  }
  const int n_glob = impl_->kv_shared() ? 0 : impl_->active_glob_pages(s.pos);
  const size_t n_reps = impl_->kv_reps.size();
  const size_t total_bytes = impl_->spill_payload_bytes_for_pages(n_glob);
  const size_t glob_shard_bytes = static_cast<size_t>(n_glob) * impl_->glob_page_shard_bytes;

  model::KvSpill::Meta meta;
  meta.kind = model::KvSpill::kSnapshot;
  meta.slot = slot;
  meta.pos = s.pos;
  meta.aux[0] = n_glob;
  meta.aux[1] = static_cast<int64_t>(n_reps);
  meta.aux[2] = static_cast<int64_t>(impl_->C);
  meta.aux[3] = static_cast<int64_t>(impl_->spill_tag);
  meta.bytes = total_bytes;

  if (impl_->spill_ram_mode) {
    if (impl_->ram_cap > 0 && total_bytes > impl_->ram_cap) return 0;
    if (n_glob > 0) {
      for (int rep_c : impl_->kv_reps)
        if (!impl_->ensure_bounce(rep_c)) return 0;
    }
    Impl::RamRec rec;
    if (!rec.data.alloc(total_bytes)) return 0;
    const uint64_t key = ++impl_->ram_next_key;
    meta.key = key;
    rec.meta = meta;
    char *dst_p = rec.data.data();
    // Copy deduplicated sliding rings from s.host[rep] (first loc_shard_bytes of s.host[rep]).
    for (size_t ri = 0; ri < n_reps; ++ri) {
      const int rep_c = impl_->kv_reps[ri];
      if (impl_->loc_shard_bytes > 0) {
        std::memcpy(dst_p, s.host[static_cast<size_t>(rep_c)].data(), impl_->loc_shard_bytes);
        dst_p += impl_->loc_shard_bytes;
      }
    }
    // Copy per-card DFlash-2 rings from s.host[c] (immediately after loc_shard_bytes).
    for (int c = 0; c < impl_->C; ++c) {
      const size_t nb = impl_->df_card_bytes[static_cast<size_t>(c)];
      if (nb > 0) {
        std::memcpy(dst_p, s.host[static_cast<size_t>(c)].data() + impl_->loc_shard_bytes, nb);
        dst_p += nb;
      }
    }
    if (impl_->graft) {
      impl_->graft->snap_write_record(id, dst_p);
      dst_p += impl_->graft_rec_bytes();
    }
    // Stream active global KV pages from unique kv_reps cards in parallel via per-card pinned bounce buffers.
    if (n_glob > 0) {
      std::vector<std::vector<Impl::DevSpan>> spans(n_reps);
      for (size_t ri = 0; ri < n_reps; ++ri) {
        impl_->collect_glob_spans(impl_->kv_reps[ri], slot, n_glob, dst_p + ri * glob_shard_bytes, spans[ri]);
      }
      if (!impl_->dma_spans_parallel(impl_->kv_reps, spans, /*d2h=*/true)) return 0;
    }
    impl_->ram_evict_to_fit(rec.data.size());
    impl_->ram_bytes += rec.data.size();
    impl_->ram_recs.emplace(key, std::move(rec));
    impl_->ram_order.push_back(key);
    return key;
  }

  // Persistent NVMe KvSpill path (streamed via per-card 32 MiB pinned bounce buffer, CRC32 checked).
  if (!impl_->disk_spill.is_open()) return 0;
  meta.key = impl_->disk_spill.next_key();
  model::KvSpill::Out out;
  std::string err;
  if (!out.open(impl_->disk_spill, meta, &err)) {
    std::fprintf(stderr, "muse: Tier-2 disk spill open failed (%s)\n", err.c_str());
    return 0;
  }
  for (size_t ri = 0; ri < n_reps; ++ri) {
    const int rep_c = impl_->kv_reps[ri];
    if (impl_->loc_shard_bytes > 0 && !out.write(s.host[static_cast<size_t>(rep_c)].data(), impl_->loc_shard_bytes)) return 0;
  }
  for (int c = 0; c < impl_->C; ++c) {
    const size_t nb = impl_->df_card_bytes[static_cast<size_t>(c)];
    if (nb > 0 && !out.write(s.host[static_cast<size_t>(c)].data() + impl_->loc_shard_bytes, nb)) return 0;
  }
  if (impl_->graft) {
    std::array<char, engram_graft::GraftLayer::kBridgeRecordBytes> rec{};
    impl_->graft->snap_write_record(id, rec.data());
    if (!out.write(rec.data(), rec.size())) return 0;
  }
  if (n_glob > 0) {
    for (size_t ri = 0; ri < n_reps; ++ri) {
      const int c = impl_->kv_reps[ri];
      if (!impl_->ensure_bounce(c)) return 0;
      auto &S = impl_->cs[static_cast<size_t>(c)];
      sycl::queue &qc = impl_->fab.compute(static_cast<size_t>(c));
      std::vector<std::pair<char *, size_t>> pieces;
      for (int l = 0; l < impl_->cfg.layers; ++l) {
        if (impl_->cfg.local[static_cast<size_t>(l)] != 0) continue;
        impl_->for_each_global_piece(c, l, slot, n_glob, [&](char *p, size_t len) { pieces.push_back({p, len}); });
      }
      size_t pi = 0, poff = 0;
      while (pi < pieces.size()) {
        size_t used = 0;
        while (pi < pieces.size() && used < S.spill_bounce_bytes) {
          const size_t take = std::min(pieces[pi].second - poff, S.spill_bounce_bytes - used);
          if (take > 0) qc.memcpy(S.spill_bounce + used, pieces[pi].first + poff, take);
          used += take;
          poff += take;
          if (poff == pieces[pi].second) {
            ++pi;
            poff = 0;
          }
        }
        if (used > 0) {
          qc.wait();
          if (!out.write(S.spill_bounce, used)) return 0;
        }
      }
    }
  }
  if (!out.finish(&err)) {
    std::fprintf(stderr, "muse: Tier-2 disk spill finish failed (%s)\n", err.c_str());
    return 0;
  }
  return meta.key;
}

bool EngineModel::snap_restore_disk(int slot, uint64_t key) {
  if (!impl_->spill_enabled || key == 0 || slot < 0 || slot >= impl_->num_slots) return false;
  const size_t n_reps = impl_->kv_reps.size();

  auto check_meta = [&](const model::KvSpill::Meta &m) -> bool {
    if (m.kind != model::KvSpill::kSnapshot) return false;
    if (m.pos <= 0 || m.pos > impl_->max_ctx) return false;
    const int n_glob = impl_->kv_shared() ? 0 : impl_->active_glob_pages(m.pos);
    if (m.aux[0] != n_glob || m.aux[1] != static_cast<int64_t>(n_reps) ||
        m.aux[2] != static_cast<int64_t>(impl_->C) || m.aux[3] != static_cast<int64_t>(impl_->spill_tag))
      return false;
    return m.bytes == impl_->spill_payload_bytes_for_pages(n_glob);
  };

  if (impl_->spill_ram_mode) {
    auto it = impl_->ram_recs.find(key);
    if (it == impl_->ram_recs.end()) return false;
    const auto &rec = it->second;
    if (!check_meta(rec.meta) || rec.data.size() != rec.meta.bytes) return false;
    const int n_glob = static_cast<int>(rec.meta.aux[0]);
    const size_t glob_shard_bytes = static_cast<size_t>(n_glob) * impl_->glob_page_shard_bytes;
    const char *base = rec.data.data();
    const char *df_base = base + n_reps * impl_->loc_shard_bytes;
    std::vector<const char *> df_ptrs(static_cast<size_t>(impl_->C), nullptr);
    size_t df_off = 0;
    for (int c = 0; c < impl_->C; ++c) {
      df_ptrs[static_cast<size_t>(c)] = df_base + df_off;
      df_off += impl_->df_card_bytes[static_cast<size_t>(c)];
    }
    const char *graft_rec = df_base + df_off;
    const char *glob_base = graft_rec + impl_->graft_rec_bytes();

    if (impl_->dflash) impl_->dflash->settle(slot, 0);
    std::vector<int> all_cards(static_cast<size_t>(impl_->C));
    std::vector<std::vector<Impl::DevSpan>> spans(static_cast<size_t>(impl_->C));
    for (int c = 0; c < impl_->C; ++c) {
      all_cards[static_cast<size_t>(c)] = c;
      const size_t ri = static_cast<size_t>(impl_->kv_shard_idx[static_cast<size_t>(c)]);
      impl_->collect_loc_spans(c, slot, const_cast<char *>(base + ri * impl_->loc_shard_bytes), spans[static_cast<size_t>(c)]);
      if (impl_->dflash && impl_->df_card_bytes[static_cast<size_t>(c)] > 0)
        impl_->collect_df_spans(c, slot, const_cast<char *>(df_ptrs[static_cast<size_t>(c)]), spans[static_cast<size_t>(c)]);
      if (n_glob > 0)
        impl_->collect_glob_spans(c, slot, n_glob, const_cast<char *>(glob_base + ri * glob_shard_bytes), spans[static_cast<size_t>(c)]);
    }
    if (!impl_->dma_spans_parallel(all_cards, spans, /*d2h=*/false)) {
      impl_->pos[static_cast<size_t>(slot)] = 0;
      impl_->reset_slot_transient(slot);
      return false;
    }
    impl_->reset_slot_transient(slot);
    if (impl_->graft && !impl_->graft->slot_read_record(slot, graft_rec)) {
      impl_->pos[static_cast<size_t>(slot)] = 0;
      return false;
    }
    impl_->pos[static_cast<size_t>(slot)] = rec.meta.pos;
    return true;
  }

  // Persistent NVMe KvSpill restore path: stream global KV chunks into all cards holding each shard, verify CRC32.
  if (!impl_->disk_spill.is_open()) return false;
  model::KvSpill::In in;
  model::KvSpill::Meta meta;
  std::string err;
  if (!in.open(impl_->disk_spill, key, &meta, &err)) return false;
  if (!check_meta(meta)) return false;
  const int n_glob = static_cast<int>(meta.aux[0]);
  const size_t snap_bytes = impl_->spill_snap_bytes_total();
  std::vector<char> snap_buf;
  try {
    snap_buf.resize(snap_bytes);
  } catch (const std::bad_alloc &) {
    return false;
  }
  if (snap_bytes > 0 && in.read(snap_buf.data(), snap_bytes) != snap_bytes) return false;

  if (impl_->dflash) impl_->dflash->settle(slot, 0);
  // Global KV pages stream into device before in.finish() checks CRC32; on CRC failure we return false without
  // advancing pos[slot], and BatchEngine falls back to a cold prefill from token 0 that overwrites those pages.
  if (n_glob > 0) {
    for (size_t ri = 0; ri < n_reps; ++ri) {
      std::vector<int> targets;
      for (int c = 0; c < impl_->C; ++c)
        if (impl_->kv_shard_idx[static_cast<size_t>(c)] == static_cast<int>(ri)) targets.push_back(c);
      size_t chunk_cap = std::numeric_limits<size_t>::max();
      for (int c : targets) {
        if (!impl_->ensure_bounce(c)) {
          impl_->reset_slot_transient(slot);
          return false;
        }
        chunk_cap = std::min(chunk_cap, impl_->cs[static_cast<size_t>(c)].spill_bounce_bytes);
      }
      const int rep = targets[0];
      std::vector<std::vector<std::pair<char *, size_t>>> pieces(targets.size());
      for (size_t ti = 0; ti < targets.size(); ++ti) {
        for (int l = 0; l < impl_->cfg.layers; ++l) {
          if (impl_->cfg.local[static_cast<size_t>(l)] != 0) continue;
          impl_->for_each_global_piece(targets[ti], l, slot, n_glob, [&](char *p, size_t len) { pieces[ti].push_back({p, len}); });
        }
      }
      size_t pi = 0, poff = 0;
      const auto &p0 = pieces[0];
      while (pi < p0.size()) {
        struct CopyOp {
          size_t idx;
          size_t off;
          size_t bounce_off;
          size_t len;
        };
        std::vector<CopyOp> ops;
        size_t used = 0;
        while (pi < p0.size() && used < chunk_cap) {
          const size_t take = std::min(p0[pi].second - poff, chunk_cap - used);
          if (take > 0) ops.push_back({pi, poff, used, take});
          used += take;
          poff += take;
          if (poff == p0[pi].second) {
            ++pi;
            poff = 0;
          }
        }
        if (used == 0) continue;
        char *rep_b = impl_->cs[static_cast<size_t>(rep)].spill_bounce;
        if (in.read(rep_b, used) != used) {
          impl_->reset_slot_transient(slot);
          return false;
        }
        for (size_t ti = 0; ti < targets.size(); ++ti) {
          const int c = targets[ti];
          char *cb = impl_->cs[static_cast<size_t>(c)].spill_bounce;
          if (c != rep) std::memcpy(cb, rep_b, used);
          sycl::queue &qc = impl_->fab.compute(static_cast<size_t>(c));
          for (const auto &op : ops) qc.memcpy(pieces[ti][op.idx].first + op.off, cb + op.bounce_off, op.len);
        }
        for (int c : targets) impl_->fab.compute(static_cast<size_t>(c)).wait();
      }
    }
  }
  if (!in.finish(&err)) {
    std::fprintf(stderr, "muse: Tier-2 disk spill restore failed CRC/check (%s)\n", err.c_str());
    impl_->pos[static_cast<size_t>(slot)] = 0;
    impl_->reset_slot_transient(slot);
    return false;
  }

  // Upload sliding rings and DFlash rings in parallel across all C cards after CRC passes.
  const char *base = snap_buf.data();
  const char *df_base = base + n_reps * impl_->loc_shard_bytes;
  std::vector<const char *> df_ptrs(static_cast<size_t>(impl_->C), nullptr);
  size_t df_off = 0;
  for (int c = 0; c < impl_->C; ++c) {
    df_ptrs[static_cast<size_t>(c)] = df_base + df_off;
    df_off += impl_->df_card_bytes[static_cast<size_t>(c)];
  }
  std::vector<int> all_cards(static_cast<size_t>(impl_->C));
  std::vector<std::vector<Impl::DevSpan>> spans(static_cast<size_t>(impl_->C));
  for (int c = 0; c < impl_->C; ++c) {
    all_cards[static_cast<size_t>(c)] = c;
    const size_t ri = static_cast<size_t>(impl_->kv_shard_idx[static_cast<size_t>(c)]);
    impl_->collect_loc_spans(c, slot, const_cast<char *>(base + ri * impl_->loc_shard_bytes), spans[static_cast<size_t>(c)]);
    if (impl_->dflash && impl_->df_card_bytes[static_cast<size_t>(c)] > 0)
      impl_->collect_df_spans(c, slot, const_cast<char *>(df_ptrs[static_cast<size_t>(c)]), spans[static_cast<size_t>(c)]);
  }
  if (!impl_->dma_spans_parallel(all_cards, spans, /*d2h=*/false)) {
    impl_->pos[static_cast<size_t>(slot)] = 0;
    impl_->reset_slot_transient(slot);
    return false;
  }
  impl_->reset_slot_transient(slot);
  if (impl_->graft && !impl_->graft->slot_read_record(slot, df_base + df_off)) {
    impl_->pos[static_cast<size_t>(slot)] = 0;
    return false;
  }
  impl_->pos[static_cast<size_t>(slot)] = meta.pos;
  return true;
}

void EngineModel::spill_drop(uint64_t kv_key, uint64_t snap_key) {
  if (!impl_->spill_enabled) return;
  for (uint64_t k : {kv_key, snap_key}) {
    if (k == 0) continue;
    if (impl_->spill_ram_mode) {
      auto it = impl_->ram_recs.find(k);
      if (it != impl_->ram_recs.end()) {
        impl_->ram_bytes -= it->second.data.size();
        impl_->ram_recs.erase(it);
      }
      while (!impl_->ram_order.empty() && impl_->ram_recs.find(impl_->ram_order.front()) == impl_->ram_recs.end())
        impl_->ram_order.pop_front();
      if (impl_->ram_order.size() > impl_->ram_recs.size() * 2 + 64) {
        std::deque<uint64_t> live;
        for (uint64_t ok : impl_->ram_order)
          if (impl_->ram_recs.find(ok) != impl_->ram_recs.end()) live.push_back(ok);
        impl_->ram_order.swap(live);
      }
    } else if (impl_->disk_spill.is_open()) {
      impl_->disk_spill.erase(k);
    }
  }
}

bool EngineModel::spill_has(uint64_t key) const {
  if (!impl_->spill_enabled || key == 0) return false;
  if (impl_->spill_ram_mode) return impl_->ram_recs.find(key) != impl_->ram_recs.end();
  return impl_->disk_spill.is_open() && impl_->disk_spill.has(key);
}

uint64_t EngineModel::spill_disk_bytes() const {
  if (!impl_->spill_enabled) return 0;
  return impl_->spill_ram_mode ? impl_->ram_bytes : impl_->disk_spill.stats().bytes;
}

uint64_t EngineModel::spill_evictions() const {
  if (!impl_->spill_enabled) return 0;
  return impl_->spill_ram_mode ? impl_->ram_evictions : impl_->disk_spill.stats().evictions;
}

}  // namespace xenithium::arch::muse
