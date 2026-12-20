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

#include <fstream>
#include <iterator>
#include <limits>
#include "xenithium/arch/muse/vision.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <string>
#include <vector>

#include "engine_kernels.hpp"
#include "mix_kernels.hpp"
#include "xenithium/model/bulk_read.hpp"
#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/common/head_cands.hpp"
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
#include "xenithium/model/config.hpp"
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
  int C = 1;  // cards: TP1, TP2, or TP4 (fab.size())
  bool row_split = false;  // TP2: the cards split the prompt rows (each runs every layer on its half); else head/k split
  uint32_t pf_parity = 0;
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
    float *q_f = nullptr, *k_f = nullptr, *v_f = nullptr, *gate_f = nullptr, *qkvg_f = nullptr, *o_f = nullptr, *gu_f = nullptr, *logits_d = nullptr;
    int32_t *ids_d = nullptr;
    uint32_t *inbox = nullptr, *hop1_inbox = nullptr, *error = nullptr;
    kernels::PairRowsWire wire;
    float *dummy_f = nullptr;
    bf16 *dummy_b = nullptr;
    // --kv int8 (TP1 / TP2 weight split): the full KV is int8 codes + one fp32 scale per (token, KV head)
    std::vector<int8_t *> kv_k8, kv_v8;
    std::vector<float *> kv_ks, kv_vs;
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
    bf16 *df_t = nullptr, *df_tn = nullptr;
    float *df_part = nullptr, *df_ykv = nullptr;
    int8_t *qat_aq = nullptr;
    float *qat_sa = nullptr;
    bf16 *qat_rs = nullptr;
  };
  std::vector<CardState> cs;
  std::vector<float> row_host;
  std::vector<int64_t> pos;
  int32_t last_pick = -1;
  // DFlash-2 drafter (TP1 / TP2 weight split; arch::DFlash): the target's taps, its own rings and scratch.
  std::unique_ptr<arch::DFlash> dflash;
  std::vector<int> feat_of;  // target layer -> feature index (taps), -1 otherwise
  int drafter_depth_max = 0;
  bool kv_i8 = false;
  bool kv_i4 = false;
  // capture readback: the feature buffer (prefill_features / step_features) of the last run and its rows
  bool cap_on = false;
  const bf16 *cap_src = nullptr;
  int cap_rows = 0;
  std::vector<int32_t> picks_host;
  int picks_n = 0;
  std::vector<int> verify_slots;
  std::vector<int64_t> verify_p0s;
  int verify_seg_rows = 0;
  int verify_rows = 0;
  bool verify_is_tree = false;
  int wide_tree_rows = 16;
  int copy_max_rows = 16;
  bool logits_on_device = false;
  bool verify_logits_in_gu = false;
  std::vector<std::vector<int>> tree_parents_;
  std::vector<std::vector<float>> logits_shards;
  std::unique_ptr<arch::HeadCands> cands;
  int fetch_arm = -1;
  int fetch_done = 0;
  using StepExec = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  struct StepGraphEntry {
    std::vector<StepExec> exec;
    uint32_t par_delta = 0;
  };
  // (n_segs, seg_m, feat_mode, par0, is_tree, qat, multi_slot, slot0_or_neg1)
  using StepGraphKey = std::tuple<int, int, int, uint32_t, bool, bool, bool, int>;
  std::map<StepGraphKey, StepGraphEntry> step_graphs;
  bool graphs_on = true;
  bool graphs_logged = false;
  MuseVisionStore *vision_store = nullptr;
  bool debug = std::getenv("XEN_MUSE_DEBUG") != nullptr;
  bool prof = std::getenv("XEN_MUSE_PROF") != nullptr;
  struct ProfAcc {
    double host_wait_ms = 0, embed_ms = 0, rms_ms = 0, prequant_ms = 0, qkvg_ms = 0, qkprep_ms = 0;
    double attn_loc_ms = 0, attn_glob_ms = 0, gate_o_ms = 0, reduce_ms = 0, mlp_gu_ms = 0, swiglu_ms = 0;
    double mlp_dn_ms = 0, post_ms = 0, head_ms = 0, dflash_ms = 0;
    double step_card_ms = 0;
    int steps = 0, rows_sum = 0;
    void print(const char *tag) const {
      if (!steps) return;
      double tot = host_wait_ms + embed_ms + rms_ms + prequant_ms + qkvg_ms + qkprep_ms + attn_loc_ms + attn_glob_ms + gate_o_ms + reduce_ms + mlp_gu_ms + swiglu_ms + mlp_dn_ms + post_ms + head_ms + dflash_ms;
      std::fprintf(stderr,
        "[MUSE_PROF %s] steps=%d avg_rows=%.2f sum_mod=%.3f ms/step | step_card=%.3f ms\n"
        "  host_wait=%.3f embed=%.3f rms=%.3f prequant=%.3f qkvg=%.3f qkprep=%.3f attn_loc(39L)=%.3f attn_glob(13L)=%.3f\n"
        "  gate_o=%.3f reduce(104)=%.3f post(104)=%.3f mlp_gu=%.3f swiglu=%.3f mlp_dn=%.3f head=%.3f dflash=%.3f\n",
        tag, steps, double(rows_sum) / steps, tot / steps, step_card_ms / steps,
        host_wait_ms / steps, embed_ms / steps, rms_ms / steps, prequant_ms / steps, qkvg_ms / steps, qkprep_ms / steps,
        attn_loc_ms / steps, attn_glob_ms / steps, gate_o_ms / steps, reduce_ms / steps, post_ms / steps,
        mlp_gu_ms / steps, swiglu_ms / steps, mlp_dn_ms / steps, head_ms / steps, dflash_ms / steps);
    }
  };
  mutable ProfAcc p_dec{}, p_ver{};

  Impl(Fabric &f, const std::string &dir, const EngineOptions &o) : fab(f), opts(o), ck(model::Checkpoint::open(dir, false)) {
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
    if (opts.slots < 1 || opts.slots > 8) fail("slots must be in 1..8 (got " + std::to_string(opts.slots) + ")");
    num_slots = opts.slots;
    pos.assign(static_cast<size_t>(num_slots), 0);
    tree_parents_.resize(static_cast<size_t>(num_slots));
    if (cfg.head_dim != 128) fail("the attention kernels are built for head_dim 128 (config has " + std::to_string(cfg.head_dim) + ")");
    if (cfg.heads % cfg.kv_heads) fail("num_attention_heads not a multiple of num_key_value_heads");
    if (opts.kv != "bf16" && opts.kv != "int8" && opts.kv != "int4") fail("--kv must be bf16, int8, or int4 (got " + opts.kv + ")");
    kv_i8 = opts.kv == "int8";
    kv_i4 = opts.kv == "int4";
    {
      const char *e = std::getenv("XEN_MUSE_TP2_ROW");
      row_split = C == 2 && (!e || std::string(e) != "0");
      if (row_split && (kv_i8 || kv_i4 || num_slots > 1 || !opts.drafter_dir.empty()))
        fail("--kv int8/int4, --slots > 1, and the DFlash-2 drafter require TP1 or TP2/TP4 weight split (XEN_MUSE_TP2_ROW=0)");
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
      rows_max = std::max({1, std::min(2048, opts.prefill_chunk), num_slots, opts.drafter_dir.empty() ? 1 : 16});
      stats.rows_max = rows_max;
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
    kv_alloc();
    snaps.resize(static_cast<size_t>(row_split ? 0 : std::max(0, opts.snapshots)));
    scratch_alloc();
    if (C > 1) wire_init();
    if (!row_split) cands = std::make_unique<arch::HeadCands>(fab, cfg.vocab / C, wide_tree_rows);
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
          kernels::onednn_qat_g256_gemm(q, m, w.qkvg4.n, w.qkvg4.k, S.qat_aq, S.qat_sa, S.qat_rs, w.qkvg4.w, w.qkvg4.s, w.qkvg4.corr, S.qkvg_f, QKVGl);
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
          kernels::onednn_qat_g256_gemm(q, m, w.mlp_gu4.n, w.mlp_gu4.k, S.qat_aq, S.qat_sa, S.qat_rs, w.mlp_gu4.w, w.mlp_gu4.s, w.mlp_gu4.corr, S.gu_f, 2 * Il);
        }
        if (S.head4.corr && S.head4.k == D && m <= wide_tree_rows) {
          kernels::onednn_qat_g256_gemm(q, m, S.head4.n, S.head4.k, S.qat_aq, S.qat_sa, S.qat_rs, S.head4.w, S.head4.s, S.head4.corr, S.logits_d, S.head4.n);
        }
        if (w.o4.corr) {
          q.memset(S.attn_b, 0, static_cast<size_t>(m) * QDl * sizeof(bf16));
          qat_prequant(c, S.attn_b, m, QDl);
          kernels::onednn_qat_g256_gemm(q, m, w.o4.n, w.o4.k, S.qat_aq, S.qat_sa, S.qat_rs, w.o4.w, w.o4.s, w.o4.corr, S.o_f, D);
        }
        if (w.down4.corr) {
          q.memset(S.ffn_b, 0, static_cast<size_t>(m) * Il * sizeof(bf16));
          qat_prequant(c, S.ffn_b, m, Il);
          kernels::onednn_qat_g256_gemm(q, m, w.down4.n, w.down4.k, S.qat_aq, S.qat_sa, S.qat_rs, w.down4.w, w.down4.s, w.down4.corr, S.o_f, D);
        }
        q.wait();
      };
      for (int c = 0; c < C; ++c) {
        if (qat_full || m_warm > 32) warm_m(c, m_warm);
        if (qat_full) {
          const int w_max = std::min(m_warm, (dflash && num_slots > 1) ? 16 : num_slots);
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
      if (kv_i4)
        stats.kv_bytes += (n + static_cast<int64_t>(pg[l]) * 64 * hkv_stats * 8 * 2) * C;
      else if (kv_i8)
        stats.kv_bytes += (n * 2 + static_cast<int64_t>(pg[l]) * 64 * hkv_stats * 4 * 2) * C;
      else
        stats.kv_bytes += n * 2 * 2 * C;
    }
    stats.drafter_bytes = 0;
    if (dflash) for (int c = 0; c < C; ++c) stats.drafter_bytes += static_cast<int64_t>(dflash->card_bytes(static_cast<size_t>(c)));
  }

  ~Impl() {
    step_graphs.clear();
    for (int c = 0; c < static_cast<int>(cs.size()); ++c) {
      sycl::queue &qc = fab.compute(static_cast<size_t>(c));
      try { qc.wait(); } catch (...) {}
      auto &S = cs[static_cast<size_t>(c)];
      for (void *p : {static_cast<void *>(S.ids_h), static_cast<void *>(S.pos_h), static_cast<void *>(S.tree_rec_h),
                      static_cast<void *>(S.tree_depths_h), static_cast<void *>(S.tree_ancm_h), static_cast<void *>(S.path_h),
                      static_cast<void *>(S.seg_rec_h), static_cast<void *>(S.row_slots_h),
                      static_cast<void *>(S.row_pos_h), static_cast<void *>(S.row_rope_pos_h),
                      static_cast<void *>(S.picks_h), static_cast<void *>(S.vals_h)})
        if (p) sycl::free(p, qc);
    }
  }

  template <class T>
  T *alloc(int c, size_t n) {
    return static_cast<T *>(fab.alloc(static_cast<size_t>(c), std::max<size_t>(n * sizeof(T), 4096)));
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
    if (const char *d = std::getenv("XEN_MUSE_QAT_DIR")) qdir = d;
    {
      const char *e = std::getenv("XEN_MUSE_QAT");
      const char *f = std::getenv("XEN_MUSE_QAT_FULL");
      char probe[1024];
      std::snprintf(probe, sizeof(probe), "%s/layer-000.bin", qdir.c_str());
      std::FILE *pf = (e && std::string(e) == "0") ? nullptr : std::fopen(probe, "rb");
      if (!mix_on && pf) {  // TP1, TP2 row split (replicated), or TP2/TP4 weight split (sharded)
        std::fclose(pf);
        qat_on = true;
        qat_full = f && std::string(f) == "1";
        const char *od = std::getenv("XEN_MUSE_QAT_ONEDNN");
        qat_onednn = !od || std::string(od) != "0";
        const char *qh = std::getenv("XEN_MUSE_QAT_HEAD");
        if (qat_onednn && qh && std::string(qh) == "1") {
          char hprobe[1024];
          std::snprintf(hprobe, sizeof(hprobe), "%s/head.bin", qdir.c_str());
          if (std::FILE *hf = std::fopen(hprobe, "rb")) {
            std::fclose(hf);
            qat_head = true;
          }
        }
      }
    }
    if (C == 4 && (!qat_full || !qat_onednn))
      fail("Muse TP4 requires XEN_MUSE_QAT_FULL=1 with oneDNN QAT g256 pack (leave XEN_MUSE_QAT_ONEDNN unset or 1)");
    model::DeployParams dp;
    dp.cards = C;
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
    dop.rows = wide_tree_rows;   // 16 normally, or 17..32 for wide-tree verify feature capture
    dop.prefill_rows = rows_max;
    dop.ctx_defer = 0;
    dop.conf_cut = opts.drafter_cut;
    dop.tree = opts.drafter_tree;
    dop.tree_cut = 0.0;
    dop.tree_seqs = 1;
    if (const char *te = std::getenv("XEN_DFLASH_TREE_TEMP"); te && *te) {
      const double tv = std::atof(te);
      if (tv > 0.0 && tv <= 10.0) dop.tree_temp = tv;
    }
    dop.wide = 1;    // the 16-row block of the Muse assistant (kStepRows16)
    dop.tree_wide = std::clamp(opts.drafter_tree_wide, 1, wide_tree_rows - 1);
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
    if (C == 2) {
      const char *dwi = std::getenv("XEN_MUSE_DFLASH_WIRE_I8");
      const char *wi = std::getenv("XEN_MUSE_WIRE_I8");
      const bool i8_on = dwi ? (std::atoi(dwi) != 0) : (wi && std::string(wi) == "1");
      if (i8_on) {
        dflash->set_wire_i8(true);
      } else {
        const char *dwb = std::getenv("XEN_MUSE_DFLASH_WIRE_BF16");
        const char *wb = std::getenv("XEN_MUSE_WIRE_BF16");
        const bool on = dwb ? (std::atoi(dwb) != 0) : (wb && std::string(wb) == "1");
        if (on) dflash->set_wire_bf16(true);
      }
    } else if (C == 4) {
      const char *dwb = std::getenv("XEN_MUSE_DFLASH_WIRE_BF16");
      const char *wb = std::getenv("XEN_MUSE_WIRE_BF16");
      const char *wi = std::getenv("XEN_MUSE_WIRE_I8");
      const bool on = dwb ? (std::atoi(dwb) != 0) : ((wb && std::string(wb) == "1") || (wi && std::string(wi) == "1"));
      if (on) dflash->set_wire_bf16(true);
    }
    feat_of.assign(static_cast<size_t>(cfg.layers), -1);
    for (int l = 0; l < cfg.layers; ++l) feat_of[static_cast<size_t>(l)] = dflash->feature_of(l);
    drafter_depth_max = dflash->max_depth();
    int nf = 0;
    for (int x : feat_of) nf += x >= 0;
    if (nf != 5) fail("the drafter's taps do not map onto the target layers (" + std::to_string(nf) + " of 5)");
    std::fprintf(stderr, "muse: DFlash-2 drafter %s: block %d, %d drafts max, taps %d, dense_bytes %d, tree %d/%d, draft_vocab %d\n", opts.drafter_dir.c_str(),
                 dflash->config().block, drafter_depth_max, nf, opts.drafter_dense_bytes, opts.drafter_tree, dop.tree_wide, dop.vocab);
  }

  // ---- the prefix cache (snapshots) and the disk tier -------------------------------------------------------------
  struct Snap {
    int slot = 0;
    int64_t pos = 0;             // 0 = free
    std::vector<char *> rings;   // [card]: the slot's sliding-layer KV (kv_pieces' order)
    std::vector<char *> draft;   // [card]: its drafter rings
  };
  std::vector<Snap> snaps;
  model::KvSpill spill;
  uint64_t spill_tag = 0;
  std::vector<char> bounce;
  static constexpr size_t kBounce = size_t{32} << 20;
  // Slot `slot`'s part of layer l's KV on card c, `pages` pages from its first: fn(pointer, bytes) per buffer (K, V and,
  // for int8 / int4, their per-token scales). The buffers are [page][kv head][64 tokens], so a slot's pages are one range.
  template <class F>
  void kv_pieces(int c, int l, int slot, size_t pages, F &&fn) {
    CardState &S = cs[static_cast<size_t>(c)];
    const size_t L = static_cast<size_t>(l), th = size_t{64} * static_cast<size_t>(kv_heads_local()), hd = static_cast<size_t>(cfg.head_dim);
    const size_t p0 = static_cast<size_t>(slot) * static_cast<size_t>(S.slot_pages[L]);
    if (kv_i4) {
      fn(static_cast<void *>(S.kv_k4[L] + p0 * th * hd / 2), pages * th * hd / 2);
      fn(static_cast<void *>(S.kv_v4[L] + p0 * th * hd / 2), pages * th * hd / 2);
      fn(static_cast<void *>(S.kv_ks4[L] + p0 * th * 2), pages * th * 2 * sizeof(uint32_t));
      fn(static_cast<void *>(S.kv_vs4[L] + p0 * th * 2), pages * th * 2 * sizeof(uint32_t));
    } else if (kv_i8) {
      fn(static_cast<void *>(S.kv_k8[L] + p0 * th * hd), pages * th * hd);
      fn(static_cast<void *>(S.kv_v8[L] + p0 * th * hd), pages * th * hd);
      fn(static_cast<void *>(S.kv_ks[L] + p0 * th), pages * th * sizeof(float));
      fn(static_cast<void *>(S.kv_vs[L] + p0 * th), pages * th * sizeof(float));
    } else {
      fn(static_cast<void *>(S.kv_k[L] + p0 * th * hd), pages * th * hd * sizeof(bf16));
      fn(static_cast<void *>(S.kv_v[L] + p0 * th * hd), pages * th * hd * sizeof(bf16));
    }
  }
  // A slot's rings on card c (every sliding layer's whole ring), and its full-context pages for positions [0, pos).
  template <class F>
  void ring_pieces(int c, int slot, F &&fn) {
    for (int l = 0; l < cfg.layers; ++l)
      if (const int rp = cs[static_cast<size_t>(c)].ring_pages[static_cast<size_t>(l)]) kv_pieces(c, l, slot, static_cast<size_t>(rp), fn);
  }
  template <class F>
  void global_pieces(int c, int slot, int64_t at, F &&fn) {
    for (int l = 0; l < cfg.layers; ++l)
      if (!cs[static_cast<size_t>(c)].ring_pages[static_cast<size_t>(l)]) kv_pieces(c, l, slot, static_cast<size_t>((at + 63) / 64), fn);
  }
  size_t ring_bytes(int c) {
    size_t n = 0;
    ring_pieces(c, 0, [&](void *, size_t b) { n += b; });
    return n;
  }
  size_t global_bytes(int c, int64_t at) {
    size_t n = 0;
    global_pieces(c, 0, at, [&](void *, size_t b) { n += b; });
    return n;
  }
  size_t draft_bytes(int c) const { return dflash ? dflash->ring_slot_bytes(c) : 0; }
  void copy_rings(int c, int slot, char *buf, bool save) {
    sycl::queue &q = fab.compute(static_cast<size_t>(c));
    q.wait_and_throw();
    size_t at = 0;
    ring_pieces(c, slot, [&](void *p, size_t b) {
      if (save) q.memcpy(buf + at, p, b);
      else q.memcpy(p, buf + at, b);
      at += b;
    });
    q.wait_and_throw();
  }
  bool spill_put(sycl::queue &q, model::KvSpill::Out &out, const void *dev, size_t bytes) {
    for (size_t at = 0; at < bytes;) {
      const size_t n = std::min(kBounce, bytes - at);
      q.memcpy(bounce.data(), static_cast<const char *>(dev) + at, n).wait();
      if (!out.write(bounce.data(), n)) return false;
      at += n;
    }
    return true;
  }
  bool spill_get(sycl::queue &q, model::KvSpill::In &in, void *dev, size_t bytes) {
    for (size_t at = 0; at < bytes;) {
      const size_t n = std::min(kBounce, bytes - at);
      if (in.read(bounce.data(), n) != n) return false;
      q.memcpy(static_cast<char *>(dev) + at, bounce.data(), n).wait();
      at += n;
    }
    return true;
  }

  // KV in the engine GQA page layout ([num_slots * slot_pages][kv_heads][64][head_dim] bf16 or int8): global layers
  // hold every page of the context per slot, sliding layers a ring of ring_pages = (window + rows - 2)/64 + 2 pages
  // per slot. TP2 weight split: each card holds its own kv head.
  void kv_alloc() {
    const int64_t win = cfg.sliding_window;
    const int hkv_l = kv_heads_local();
    const int64_t glob_pages = (max_ctx + 63) / 64 + 1;
    const int loc_rp = static_cast<int>((win + rows_max - 2) / 64 + 2);
    for (int c = 0; c < C; ++c) {
      CardState &S = cs[static_cast<size_t>(c)];
      S.ring_pages.assign(static_cast<size_t>(cfg.layers), 0);
      S.slot_pages.assign(static_cast<size_t>(cfg.layers), 0);
      S.kv_pages.assign(static_cast<size_t>(cfg.layers), 0);
      S.kv_k.resize(static_cast<size_t>(cfg.layers));
      S.kv_v.resize(static_cast<size_t>(cfg.layers));
      if (kv_i4) {
        S.kv_k4.resize(static_cast<size_t>(cfg.layers));
        S.kv_v4.resize(static_cast<size_t>(cfg.layers));
        S.kv_ks4.resize(static_cast<size_t>(cfg.layers));
        S.kv_vs4.resize(static_cast<size_t>(cfg.layers));
      } else if (kv_i8) {
        S.kv_k8.resize(static_cast<size_t>(cfg.layers));
        S.kv_v8.resize(static_cast<size_t>(cfg.layers));
        S.kv_ks.resize(static_cast<size_t>(cfg.layers));
        S.kv_vs.resize(static_cast<size_t>(cfg.layers));
      }
      for (int l = 0; l < cfg.layers; ++l) {
        const bool local = cfg.local[static_cast<size_t>(l)] != 0;
        const int rp = local ? loc_rp : 0;
        const int spg = local ? loc_rp : static_cast<int>(glob_pages);
        const int pages = num_slots * spg;
        S.ring_pages[static_cast<size_t>(l)] = rp;
        S.slot_pages[static_cast<size_t>(l)] = spg;
        S.kv_pages[static_cast<size_t>(l)] = pages;
        const size_t n = static_cast<size_t>(pages) * 64 * hkv_l * cfg.head_dim;
        if (kv_i4) {  // int4 KV: packed 4-bit K/V codes (64 B/head) + 2 packed (bf16 s, bf16 z) uint32 per (token, KV head)
          S.kv_k4[static_cast<size_t>(l)] = alloc<uint8_t>(c, n / 2);
          S.kv_v4[static_cast<size_t>(l)] = alloc<uint8_t>(c, n / 2);
          const size_t sn = static_cast<size_t>(pages) * 64 * hkv_l;
          S.kv_ks4[static_cast<size_t>(l)] = alloc<uint32_t>(c, sn * 2);
          S.kv_vs4[static_cast<size_t>(l)] = alloc<uint32_t>(c, sn * 2);
        } else if (kv_i8) {  // TP1 / TP2 weight split int8 KV: K and V int8 codes + one fp32 scale per (token, KV head)
          S.kv_k8[static_cast<size_t>(l)] = alloc<int8_t>(c, n);
          S.kv_v8[static_cast<size_t>(l)] = alloc<int8_t>(c, n);
          const size_t sn = static_cast<size_t>(pages) * 64 * hkv_l;
          S.kv_ks[static_cast<size_t>(l)] = alloc<float>(c, sn);
          S.kv_vs[static_cast<size_t>(l)] = alloc<float>(c, sn);
        } else if (row_split) {  // the peer's attention reads these rows: peer-resident, exported (alloc_mailbox)
          S.kv_k[static_cast<size_t>(l)] = static_cast<bf16 *>(fab.alloc_mailbox(static_cast<size_t>(c), n * 2));
          S.kv_v[static_cast<size_t>(l)] = static_cast<bf16 *>(fab.alloc_mailbox(static_cast<size_t>(c), n * 2));
        } else {
          S.kv_k[static_cast<size_t>(l)] = alloc<bf16>(c, n);
          S.kv_v[static_cast<size_t>(l)] = alloc<bf16>(c, n);
        }
      }
      S.kv_k_full = S.kv_k;
      S.kv_v_full = S.kv_v;
      const size_t glob_pt_n = static_cast<size_t>(num_slots) * static_cast<size_t>(glob_pages);
      const size_t loc_pt_n = static_cast<size_t>(num_slots) * static_cast<size_t>(loc_rp);
      S.page_table_glob = alloc<int32_t>(c, glob_pt_n);
      S.page_table_loc = alloc<int32_t>(c, loc_pt_n);
      std::vector<int32_t> ptg(glob_pt_n), ptl(loc_pt_n);
      for (size_t i = 0; i < glob_pt_n; ++i) ptg[i] = static_cast<int32_t>(i);
      for (size_t i = 0; i < loc_pt_n; ++i) ptl[i] = static_cast<int32_t>(i);
      fab.compute(static_cast<size_t>(c)).memcpy(S.page_table_glob, ptg.data(), ptg.size() * sizeof(int32_t));
      fab.compute(static_cast<size_t>(c)).memcpy(S.page_table_loc, ptl.data(), ptl.size() * sizeof(int32_t));
      fab.compute(static_cast<size_t>(c)).wait();
    }
  }
  void scratch_alloc() {
    const int D = cfg.hidden, QD = cfg.heads * cfg.head_dim, I = cfg.intermediate, V = cfg.vocab;
    const int QDl = row_split ? QD : QD / C, KVDl = kv_heads_local() * cfg.head_dim;
    const size_t R = row_split ? static_cast<size_t>((rows_max + 1) / 2) : static_cast<size_t>(rows_max);
    for (int c = 0; c < C; ++c) {
      const int Il = mlp_il[static_cast<size_t>(c)];
      CardState &S = cs[static_cast<size_t>(c)];
      S.res = alloc<bf16>(c, R * D);
      S.xn = alloc<bf16>(c, R * D);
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
      // a verify's head runs on up to wide_tree_rows (16..32) in logits_d (long copy-lookup steps > wide_tree_rows alias gu_f)
      const int Vl = row_split ? V : V / C;
      const int v_max = std::max({16, wide_tree_rows, copy_max_rows});
      S.logits_d = alloc<float>(c, static_cast<size_t>(std::max(Vl, wide_tree_rows * Vl)));
      S.ids_d = alloc<int32_t>(c, static_cast<size_t>(rows_max));
      S.pos_word_d = alloc<int32_t>(c, 1);
      S.picks_d = alloc<int32_t>(c, static_cast<size_t>(v_max));
      S.vals_d = alloc<float>(c, static_cast<size_t>(v_max));
      S.tree_rec_d = alloc<int32_t>(c, kernels::kSegRec);
      S.tree_depths_d = alloc<int32_t>(c, static_cast<size_t>(wide_tree_rows));
      S.tree_ancm_d = alloc<uint32_t>(c, static_cast<size_t>(wide_tree_rows));
      S.path_d = alloc<int32_t>(c, 16 * 8);
      S.seg_rec_d = alloc<int32_t>(c, 8 * kernels::kSegRec);
      S.row_slots_d = alloc<int32_t>(c, 16);
      S.row_pos_d = alloc<int32_t>(c, 16);
      S.row_rope_pos_d = alloc<int32_t>(c, 16);
      sycl::queue &qc = fab.compute(static_cast<size_t>(c));
      S.ids_h = sycl::malloc_host<int32_t>(static_cast<size_t>(v_max), qc);
      S.pos_h = sycl::malloc_host<int32_t>(1, qc);
      S.tree_rec_h = sycl::malloc_host<int32_t>(kernels::kSegRec, qc);
      S.tree_depths_h = sycl::malloc_host<int32_t>(static_cast<size_t>(wide_tree_rows), qc);
      S.tree_ancm_h = sycl::malloc_host<uint32_t>(static_cast<size_t>(wide_tree_rows), qc);
      S.path_h = sycl::malloc_host<int32_t>(16 * 8, qc);
      S.seg_rec_h = sycl::malloc_host<int32_t>(8 * kernels::kSegRec, qc);
      S.row_slots_h = sycl::malloc_host<int32_t>(16, qc);
      S.row_pos_h = sycl::malloc_host<int32_t>(16, qc);
      S.row_rope_pos_h = sycl::malloc_host<int32_t>(16, qc);
      S.picks_h = sycl::malloc_host<int32_t>(static_cast<size_t>(v_max), qc);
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
      }
    }
    row_host.assign(static_cast<size_t>(wide_tree_rows) * V, 0.0f);
    picks_host.assign(static_cast<size_t>(std::max({16, wide_tree_rows, copy_max_rows})), 0);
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
    const char *wi = std::getenv("XEN_MUSE_WIRE_I8");
    const char *wb = std::getenv("XEN_MUSE_WIRE_BF16");
    const bool i8_on = wi && std::string(wi) == "1";
    const bool bf16_on = i8_on || (wb && std::string(wb) == "1");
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
      S.wire.spin_backoff = fab.spin_backoff();
      S.wire.i8 = i8_on;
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
  void qat_prequant(int c, const bf16 *a, int rows, int k) {
    if (!qat_onednn || !qat_used(rows)) return;
    CardState &S = cs[static_cast<size_t>(c)];
    kernels::onednn_qat_g256_quant_rowsum(fab.compute(static_cast<size_t>(c)), a, rows, k, S.qat_aq, S.qat_sa, S.qat_rs);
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
        kernels::onednn_qat_g256_gemm(q, rows, q4->n, q4->k, S.qat_aq, S.qat_sa, S.qat_rs, q4->w, q4->s, q4->corr, cout, ldc);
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

  struct RunSpec {
    int n_segs = 1;
    int seg_m = 1;
    int feat_mode = 0;               // 0 = none, 1 = prefill_features, 2 = step_features
    bool decode_head = false;        // true = head + softcap + device argmax on all rows; false = last_row -> row_host
    bool multi_slot = false;         // true = use row_slots_d / row_pos_d / row_rope_pos_d + seg_rec_d
    bool is_tree = false;
    int slot0 = 0;                   // slot index when !multi_slot
    const int32_t *tokens = nullptr; // [n_segs * seg_m]
    const int *seg_slots = nullptr;       // [n_segs] (when multi_slot)
    const int64_t *seg_p0 = nullptr;      // [n_segs] (when multi_slot)
    const uint64_t *seg_trees = nullptr;  // [n_segs] (when multi_slot && is_tree)
    const int32_t *row_rope_pos = nullptr;  // [n_segs * seg_m] (when multi_slot && is_tree)
    const std::vector<ImageEmbedSpan> *img_spans = nullptr;  // host bf16 image embeddings injected into S.res after embed_norm
  };

  // Run one forward pass: either a single-slot prefill / --slots 1 step (multi_slot=false) or a batched multi-slot
  // decode / speculative verify of n_segs segments x seg_m rows (multi_slot=true, n_segs * seg_m <= 16).
  void run(const RunSpec &sp) {
    const int D = cfg.hidden, H = cfg.heads, HD = cfg.head_dim, V = cfg.vocab;
    const bool tp_col = (C > 1 && !row_split);
    const int Hl = tp_col ? H / C : H, KVHl = kv_heads_local();
    const int QDl = Hl * HD, KVDl = KVHl * HD;
    const int Vl = tp_col ? V / C : V;
    const int rows = sp.n_segs * sp.seg_m;
    if (rows < 1 || rows > rows_max) fail("run: rows " + std::to_string(rows) + " outside 1.." + std::to_string(rows_max));
    if (sp.multi_slot && (sp.n_segs < 1 || sp.n_segs > 8 || sp.seg_m < 1 || sp.seg_m > 16 || rows > 16))
      fail("run: invalid multi_slot shape " + std::to_string(sp.n_segs) + "x" + std::to_string(sp.seg_m));
    const int64_t pos0_single = sp.multi_slot ? 0 : pos[static_cast<size_t>(sp.slot0)];
    const bool rs = row_split && rows > 1;
    const bool do_p = prof && !rs && rows <= 32;
    const bool tap0 = debug && !sp.multi_slot && pos0_single == 0;
    const bool fuse_norm = !std::getenv("XEN_MUSE_NO_FUSE_NORM") && !(tap0 && std::getenv("XEN_MUSE_TAP_DIR"));
    const bool fuse_pair_norm = fuse_norm && !rs && !std::getenv("XEN_MUSE_NO_FUSE_PAIR_NORM") && !tap0 && (D % 256 == 0) && (D / 256 <= 64);
    ProfAcc &PA = sp.decode_head ? p_ver : p_dec;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto sync_q = [&](int c) { fab.compute(static_cast<size_t>(c)).wait(); };
    auto t_step0 = now(), t0 = t_step0;
    const bool use_graph = sp.decode_head && graphs_on && rows <= wide_tree_rows && !rs && !do_p && !debug && !mix_on &&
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
        if (sp.decode_head && cnt <= std::max({16, wide_tree_rows, copy_max_rows}) && !rs) {
          std::memcpy(S.ids_h, sp.tokens + r0, static_cast<size_t>(cnt) * sizeof(int32_t));
          S.pos_h[0] = pos32;
          q.memcpy(S.ids_d, S.ids_h, static_cast<size_t>(cnt) * sizeof(int32_t));
          q.memcpy(S.pos_word_d, S.pos_h, sizeof(int32_t));
        } else {
          q.memcpy(S.ids_d, sp.tokens + r0, static_cast<size_t>(cnt) * sizeof(int32_t)).wait();
          q.memcpy(S.pos_word_d, &pos32, sizeof(int32_t)).wait();
        }
      }
    }
    if (do_p) { auto t1 = now(); PA.host_wait_ms += ms(t0, t1); t0 = t1; }
    const int lr = rs ? 1 : 0;  // the card holding the last row (TP1: card 0 = the whole step)
    CardState &L = cs[static_cast<size_t>(lr)];
    const int last_row = L.rows_c - 1;
    auto submit_body = [&]() {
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
              q.memcpy(S.res + static_cast<size_t>(off_out) * D,
                       is.data + static_cast<size_t>(off_in) * D,
                       static_cast<size_t>(hi - lo) * D * sizeof(bf16));
            }
          }
        }
      }
      if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.embed_ms += ms(t0, t1); t0 = t1; }
    if (tap0) tap("embed", cs[0].res, static_cast<size_t>(cs[0].rows_c) * D, true);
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
    std::array<bool, 4> qat_ready_qkvg = {false, false, false, false};
    std::array<bool, 4> qat_ready_head = {false, false, false, false};
    const int ng_pad_D = ((D / 256) + 15) & ~15;
    for (int l = 0; l < cfg.layers; ++l) {
      const bool local = cfg.local[static_cast<size_t>(l)] != 0;
      // res holds layer l - 1's output here: one of the drafter's taps (feature layers 1, 13, 25, 37, 49)
      if (dflash && sp.feat_mode != 0 && l > 0 && feat_of[static_cast<size_t>(l - 1)] >= 0) {
        const int fi = feat_of[static_cast<size_t>(l - 1)];
        for (int c = 0; c < C; ++c) {
          bf16 *fd = sp.feat_mode == 1 ? dflash->prefill_features(c) : dflash->step_features(c);
          dflash->capture(c, fab.compute(static_cast<size_t>(c)), fi, cs[static_cast<size_t>(c)].res, cs[static_cast<size_t>(c)].rows_c, fd);
        }
      }
      if (do_p) t0 = now();
      if (!fuse_norm || l == 0) {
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
      const int QKVGl = 2 * QDl + 2 * KVDl;
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        LayerW &w = S.layers[static_cast<size_t>(l)];
        const int cnt = S.rows_c;
        sycl::queue &q = fab.compute(static_cast<size_t>(c));
        const bool fused_qkvg = can_qat_qkvg(c, l);
        if (fused_qkvg) {
          kernels::onednn_qat_g256_gemm(q, cnt, w.qkvg4.n, w.qkvg4.k, S.qat_aq, S.qat_sa, S.qat_rs,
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
        const int sid = sp.multi_slot ? 0 : sp.slot0;
        const float *q_ptr = fused_qkvg ? S.qkvg_f : S.q_f;
        const float *k_ptr = fused_qkvg ? (S.qkvg_f + QDl) : S.k_f;
        const float *v_ptr = fused_qkvg ? (S.qkvg_f + QDl + KVDl) : S.v_f;
        const int ld_qkv = fused_qkvg ? QKVGl : 0;
        if (kv_i4)
          gpu::qk_prep_i4(q, q_ptr, k_ptr, v_ptr, S.q_b, S.kv_k4[static_cast<size_t>(l)], S.kv_v4[static_cast<size_t>(l)],
                          S.kv_ks4[static_cast<size_t>(l)], S.kv_vs4[static_cast<size_t>(l)], cnt, pos0_single + S.row0, S.inv_freq, Hl, KVHl, HD,
                          cfg.qk_scale, cfg.rms_eps, local, S.ring_pages[static_cast<size_t>(l)], S.pos_word_d, td,
                          ld_qkv, ld_qkv, ld_qkv, sid, spg, r_slots, r_pos, r_rope);
        else if (kv_i8)
          gpu::qk_prep_i8(q, q_ptr, k_ptr, v_ptr, S.q_b, S.kv_k8[static_cast<size_t>(l)], S.kv_v8[static_cast<size_t>(l)],
                          S.kv_ks[static_cast<size_t>(l)], S.kv_vs[static_cast<size_t>(l)], cnt, pos0_single + S.row0, S.inv_freq, Hl, KVHl, HD,
                          cfg.qk_scale, cfg.rms_eps, local, S.ring_pages[static_cast<size_t>(l)], S.pos_word_d, td,
                          ld_qkv, ld_qkv, ld_qkv, sid, spg, r_slots, r_pos, r_rope);
        else
          gpu::qk_prep(q, q_ptr, k_ptr, v_ptr, S.q_b, S.kv_k[static_cast<size_t>(l)], S.kv_v[static_cast<size_t>(l)], cnt, pos0_single + S.row0, S.inv_freq, Hl, KVHl, HD,
                       cfg.qk_scale, cfg.rms_eps, local, S.ring_pages[static_cast<size_t>(l)], pk, pv, S.pos_word_d, td,
                       ld_qkv, ld_qkv, ld_qkv, sid, spg, r_slots, r_pos, r_rope);
      }
      if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.qkprep_ms += ms(t0, t1); t0 = t1; }
      barrier();  // TP2 row split: both cards' KV rows (own + peer writes) before either attention reads them
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        const int cnt = S.rows_c;
        sycl::queue &q = fab.compute(static_cast<size_t>(c));
        {
          kernels::GqaShape as;
          as.hidden = D;
          as.q_heads = Hl;
          as.kv_heads = KVHl;
          as.cards = 1;
          as.card = 0;
          as.eps = cfg.rms_eps;
          as.kv = kv_i4 ? kernels::QsaKv::i4 : kv_i8 ? kernels::QsaKv::i8 : kernels::QsaKv::bf16;
          as.head_dim = HD;
          as.gate = false;
          as.qk_norm = true;
          as.norm_plus1 = false;
          as.rot = local ? HD : 0;
          as.window = local ? static_cast<int>(cfg.sliding_window) : 0;
          kernels::GqaCache gc;
          if (kv_i4) {
            gc.k = S.kv_k4[static_cast<size_t>(l)];
            gc.v = S.kv_v4[static_cast<size_t>(l)];
            gc.ks = reinterpret_cast<float *>(S.kv_ks4[static_cast<size_t>(l)]);
            gc.vs = reinterpret_cast<float *>(S.kv_vs4[static_cast<size_t>(l)]);
          } else if (kv_i8) {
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
            kernels::gqa_attn_fa_muse(q, as, cnt, gc, S.pos_word_d, reinterpret_cast<const kernels::gqa_bf16 *>(S.q_b),
                                      reinterpret_cast<kernels::gqa_bf16 *>(S.attn_b), local,
                                      sp.is_tree ? S.seg_rec_d : nullptr, S.seg_rec_d, sp.seg_m);
          } else {
            gc.pages = pt_base + static_cast<size_t>(sp.slot0) * spg;
            gc.slot_pages = 0;
            const bool wide_t = sp.is_tree && cnt > 16;
            kernels::gqa_attn_fa_muse(q, as, cnt, gc, S.pos_word_d, reinterpret_cast<const kernels::gqa_bf16 *>(S.q_b),
                                      reinterpret_cast<kernels::gqa_bf16 *>(S.attn_b), local,
                                      (sp.is_tree && !wide_t) ? S.tree_rec_d : nullptr, nullptr, 0,
                                      wide_t ? S.tree_ancm_d : nullptr, wide_t ? S.tree_depths_d : nullptr);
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
        if (fused_gate_q) {
          if (kv_i4)
            gpu::gate_apply_unrot128_strided_qat_prequant(q, S.attn_b, S.qkvg_f + QDl + 2 * KVDl, cnt, QDl, QKVGl,
                                                          S.qat_aq, S.qat_sa, S.qat_rs);
          else
            gpu::gate_apply_strided_qat_prequant(q, S.attn_b, S.qkvg_f + QDl + 2 * KVDl, cnt, QDl, QKVGl,
                                                 S.qat_aq, S.qat_sa, S.qat_rs);
          gemm(c, w.o, &w.o4, &w.o_m, S.attn_b, S.o_f, cnt, D);
        } else {
          if (kv_i4)
            gpu::gate_apply_unrot128_strided(q, S.attn_b, fused_qkvg ? (S.qkvg_f + QDl + 2 * KVDl) : S.gate_f,
                                             cnt, QDl, fused_qkvg ? QKVGl : QDl);
          else if (fused_qkvg)
            gpu::gate_apply_strided(q, S.attn_b, S.qkvg_f + QDl + 2 * KVDl, cnt, QDl, QKVGl);
          else
            gpu::gate_apply(q, S.attn_b, S.gate_f, cnt * QDl);
          if (tap0 && l == 0 && c == 0) tap("gated", S.attn_b, static_cast<size_t>(cnt) * QDl, true);
          qat_prequant(c, S.attn_b, cnt, QDl);
          gemm(c, w.o, &w.o4, &w.o_m, S.attn_b, S.o_f, cnt, D);
        }
      }
      if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.gate_o_ms += ms(t0, t1); t0 = t1; }
      if (fuse_pair_norm) {
        const int par = tp_col ? static_cast<int>(pf_parity++ & 1u) : 0;
        std::array<bool, 4> did_qat_mlp = {false, false, false, false};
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
              do_qat ? S.qat_aq : nullptr, do_qat ? S.qat_sa : nullptr, do_qat ? S.qat_rs : nullptr, ng_pad_D);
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
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        LayerW &w = S.layers[static_cast<size_t>(l)];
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
        if (fused_swiglu_q) {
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
        gemm(c, w.mlp_down, &w.down4, &w.mlp_down_m, S.ffn_b, S.o_f, cnt, D);
      }
      if (do_p) { for (int cc = 0; cc < C; ++cc) sync_q(cc); auto t1 = now(); PA.mlp_dn_ms += ms(t0, t1); t0 = t1; }
      if (fuse_pair_norm) {
        const int par = tp_col ? static_cast<int>(pf_parity++ & 1u) : 0;
        const bool next_is_layer = (l + 1 < cfg.layers);
        const bool next_centered = next_is_layer;
        for (int c = 0; c < C; ++c) {
          CardState &S = cs[static_cast<size_t>(c)];
          LayerW &w = S.layers[static_cast<size_t>(l)];
          const int cnt = S.rows_c;
          const bf16 *next_norm = next_is_layer ? S.layers[static_cast<size_t>(l + 1)].in_norm : S.final_norm;
          const bool do_qat = next_is_layer ? can_qat_qkvg(c, l + 1) : can_qat_head(c);
          if (next_is_layer) qat_ready_qkvg[static_cast<size_t>(c)] = do_qat;
          else qat_ready_head[static_cast<size_t>(c)] = do_qat;
          const bool keep_xn = (!next_is_layer && cap_on);
          kernels::muse_pair_post_norm_rmsnorm_qat(
              fab.compute(static_cast<size_t>(c)), S.o_f, tp_col ? &S.wire : nullptr, par,
              S.res, w.post_ffn, next_norm, D, cfg.post_norm_eps, cfg.rms_eps, cnt, next_centered,
              (do_qat && !keep_xn) ? nullptr : S.xn,
              do_qat ? S.qat_aq : nullptr, do_qat ? S.qat_sa : nullptr, do_qat ? S.qat_rs : nullptr, ng_pad_D);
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
    if (!fuse_norm) {
      for (int c = 0; c < C; ++c) {
        CardState &S = cs[static_cast<size_t>(c)];
        gpu::rmsnorm_rows(fab.compute(static_cast<size_t>(c)), S.res, S.final_norm, D, cfg.rms_eps, S.rows_c, S.xn, false);
      }
    }
    if (tap0) tap("res_final", L.res, static_cast<size_t>(L.rows_c) * D, true);
    if (do_p) { sync_q(lr); t0 = now(); }
      if (sp.decode_head) {
        const bool use_gu_logits = (rows > wide_tree_rows);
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
          gpu::softcap_argmax_rows(fab.compute(0), ld, rows, V, cfg.output_multiplier, cfg.logit_softcap, L.picks_d, nullptr);
        }
      }
      qat_ready_head = {false, false, false, false};
    };
    if (use_graph) {
      const StepGraphKey gkey{sp.n_segs, sp.seg_m, sp.feat_mode, pf_parity & 1u, sp.is_tree, qat_used(rows), sp.multi_slot, sp.multi_slot ? -1 : sp.slot0};
      auto git = step_graphs.find(gkey);
      bool replayed = false;
      if (git == step_graphs.end()) {
        namespace sx = sycl::ext::oneapi::experimental;
        const uint32_t par0 = pf_parity;
        std::vector<sx::command_graph<sx::graph_state::modifiable>> gs;
        for (int c = 0; c < C; ++c) gs.emplace_back(fab.compute(static_cast<size_t>(c)).get_context(), fab.compute(static_cast<size_t>(c)).get_device());
        bool rec_ok = false;
        try {
          for (int c = 0; c < C; ++c) gs[static_cast<size_t>(c)].begin_recording(fab.compute(static_cast<size_t>(c)));
          submit_body();
          for (int c = 0; c < C; ++c) gs[static_cast<size_t>(c)].end_recording();
          StepGraphEntry ent;
          ent.par_delta = pf_parity - par0;
          for (int c = 0; c < C; ++c) ent.exec.push_back(gs[static_cast<size_t>(c)].finalize());
          pf_parity = par0;
          if (step_graphs.size() >= 64) { for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait(); step_graphs.clear(); }
          git = step_graphs.emplace(gkey, std::move(ent)).first;
          rec_ok = true;
          if (!graphs_logged) {
            graphs_logged = true;
            std::fprintf(stderr, "muse: SYCL step graph recorded (segs=%dx%d, C=%d, tree=%d, qat=%d, ms=%d)\n",
                         sp.n_segs, sp.seg_m, C, static_cast<int>(sp.is_tree), static_cast<int>(qat_used(rows)), static_cast<int>(sp.multi_slot));
          }
        } catch (const std::exception &ex) {
          for (int c = 0; c < C; ++c) {
            try { gs[static_cast<size_t>(c)].end_recording(); } catch (...) {}
          }
          pf_parity = par0;
          graphs_on = false;
          std::fprintf(stderr, "muse: SYCL step graph unavailable (%s), running eager\n", ex.what());
        }
        if (rec_ok) {
          for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).ext_oneapi_graph(git->second.exec[static_cast<size_t>(c)]);
          pf_parity += git->second.par_delta;
          replayed = true;
        }
      } else {
        for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).ext_oneapi_graph(git->second.exec[static_cast<size_t>(c)]);
        pf_parity += git->second.par_delta;
        replayed = true;
      }
      if (!replayed) submit_body();
    } else {
      submit_body();
    }
    if (sp.decode_head) {
      const int fT = fetch_arm;
      fetch_arm = -1;
      fetch_done = 0;
      if (cands && fT > 0 && rows <= wide_tree_rows) {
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
        }
        for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait();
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
        }
      } else {
        fab.compute(0).memcpy(cs[0].picks_h, L.picks_d, static_cast<size_t>(rows) * sizeof(int32_t)).wait();
        std::memcpy(picks_host.data(), cs[0].picks_h, static_cast<size_t>(rows) * sizeof(int32_t));
      }
      if (do_p) { auto t1 = now(); PA.head_ms += ms(t0, t1); PA.step_card_ms += ms(t_step0, t1); PA.steps += 1; PA.rows_sum += rows; }
      picks_n = rows;
      logits_on_device = true;
      verify_logits_in_gu = (rows > wide_tree_rows);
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
};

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
int EngineModel::max_rows() const { return impl_->dflash ? impl_->wide_tree_rows : impl_->num_slots; }
int EngineModel::step_rows_at(int sequences) const {
  return impl_->dflash ? (sequences == 1 ? impl_->wide_tree_rows : 16) : impl_->num_slots;
}
int EngineModel::seg_rows_max() const { return impl_->dflash ? impl_->wide_tree_rows : 1; }
int EngineModel::lookup_seg_rows_max() const { return (impl_->dflash && impl_->copy_max_rows > 16) ? impl_->copy_max_rows : 0; }
bool EngineModel::has_drafter() const { return impl_->dflash != nullptr; }
int EngineModel::prefill_chunk() const { return impl_->rows_max; }
int64_t EngineModel::position() const { return impl_->pos[0]; }

int EngineModel::draft_depth(int sequences) const {
  if (!impl_->dflash || sequences < 1 || sequences > impl_->num_slots) return 0;
  if (sequences == 1 && impl_->wide_tree_rows > 16 && impl_->opts.drafter_depth >= 15 && impl_->drafter_depth_max >= 15)
    return impl_->wide_tree_rows - 1;
  const int cap = std::max(0, 16 / sequences - 1);
  return std::max(0, std::min({impl_->opts.drafter_depth, impl_->drafter_depth_max, cap}));
}
int64_t EngineModel::kv_ahead(int depth) const {
  // DFlash writes no target KV for its drafts: a verify step writes 1 + depth rows; a plain step one.
  return impl_->dflash ? 1 + static_cast<int64_t>(std::max(0, depth)) : 1;
}

void EngineModel::begin(int slot) {
  if (slot < 0 || slot >= impl_->num_slots) fail("begin: slot " + std::to_string(slot) + " outside 0.." + std::to_string(impl_->num_slots - 1));
  impl_->pos[static_cast<size_t>(slot)] = 0;
  impl_->tree_parents_[static_cast<size_t>(slot)].clear();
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

void EngineModel::set_vision_store(MuseVisionStore *store) { impl_->vision_store = store; }

void EngineModel::prefill(int slot, const int32_t *tokens, int n, int32_t next) {
  (void)next;
  if (slot < 0 || slot >= impl_->num_slots) fail("prefill: slot " + std::to_string(slot) + " outside 0.." + std::to_string(impl_->num_slots - 1));
  if (n < 1 || n > impl_->rows_max) fail("prefill rows " + std::to_string(n) + " outside 1.." + std::to_string(impl_->rows_max));
  const int64_t V = impl_->cfg.vocab;
  const int64_t vcap = impl_->vision_store ? impl_->vision_store->capacity_rows() : 0;
  bool has_img = false;
  for (int i = 0; i < n; ++i) {
    const int64_t t = tokens[i];
    if (t < 0 || t >= V + vcap) fail("token id out of range: " + std::to_string(tokens[i]));
    if (t >= V) has_img = true;
  }
  std::vector<int32_t> clean_toks;
  std::vector<ImageEmbedSpan> img_spans;
  if (has_img) {
    clean_toks.assign(tokens, tokens + n);
    const int D = impl_->cfg.hidden;
    for (int i = 0; i < n; ++i) {
      if (clean_toks[static_cast<size_t>(i)] >= V) {
        const int64_t vrow = static_cast<int64_t>(clean_toks[static_cast<size_t>(i)]) - V;
        const uint16_t *ptr = impl_->vision_store->row_ptr(vrow);
        clean_toks[static_cast<size_t>(i)] = 0;
        if (!img_spans.empty() && img_spans.back().row0 + img_spans.back().len == i &&
            img_spans.back().data + static_cast<size_t>(img_spans.back().len) * D == ptr) {
          img_spans.back().len += 1;
        } else {
          img_spans.push_back(ImageEmbedSpan{i, 1, ptr});
        }
      }
    }
  }
  const int64_t p0 = impl_->pos[static_cast<size_t>(slot)];
  check_context(p0, n, impl_->max_ctx);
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
  impl_->run(sp);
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
  impl_->pos[static_cast<size_t>(slot)] = p0 + n;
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
    if (seen & (1u << s)) fail("step: duplicate slot " + std::to_string(s));
    seen |= (1u << s);
    if (tokens[k] < 0 || tokens[k] >= impl_->cfg.vocab) fail("token id out of range: " + std::to_string(tokens[k]));
    p0s[static_cast<size_t>(k)] = impl_->pos[static_cast<size_t>(s)];
    check_context(p0s[static_cast<size_t>(k)], 1, impl_->max_ctx);
  }
  impl_->verify_slots = slots;
  impl_->verify_p0s = p0s;
  impl_->verify_seg_rows = 1;
  impl_->verify_rows = N;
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

void EngineModel::verify(const std::vector<SpecSeg> &segs) {
  if (!impl_->dflash) fail("verify without a drafter");
  const int N = static_cast<int>(segs.size());
  if (N < 1 || N > impl_->num_slots) fail("verify: " + std::to_string(N) + " segments outside 1.." + std::to_string(impl_->num_slots));
  const int sr = segs[0].rows;
  const bool long_chain = (N == 1 && !segs[0].parent && sr > 16 && sr <= std::max(impl_->copy_max_rows, impl_->wide_tree_rows));
  const bool wide_tree = (N == 1 && segs[0].parent != nullptr && sr > 16 && sr <= impl_->wide_tree_rows);
  if (!long_chain && !wide_tree && (sr < 1 || sr > 16 || N * sr > 16))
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
  impl_->verify_slots = std::move(vslots);
  impl_->verify_p0s = std::move(vp0s);
  impl_->verify_seg_rows = sr;
  impl_->verify_rows = N * sr;
  impl_->verify_is_tree = is_tree;
  Impl::RunSpec sp;
  sp.n_segs = N;
  sp.seg_m = sr;
  sp.feat_mode = long_chain ? 1 : 2;
  sp.decode_head = true;
  sp.multi_slot = (!long_chain && !wide_tree && impl_->num_slots > 1);
  sp.is_tree = is_tree;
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
    impl_->pos[static_cast<size_t>(slot)] = p0 + x.n;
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
  if (R < 1 || (!wide_tree && total_R > 16) || (wide_tree && total_R > impl_->wide_tree_rows)) fail("accept: invalid verify rows");
  const int ctx_R = wide_tree ? 16 : R;
  const int stage_n = wide_tree ? ctx_R : total_R;
  int feat_map[arch::DFlash::kRows] = {};
  for (int r = 0; r < stage_n; ++r) feat_map[r] = r;
  bool any_off_chain = false;
  const int KVHl = impl_->kv_heads_local();
  for (int i = 0; i < N; ++i) {
    const SpecAccept &x = a[static_cast<size_t>(i)];
    const int slot = impl_->verify_slots[static_cast<size_t>(i)];
    const int64_t p0 = impl_->verify_p0s[static_cast<size_t>(i)];
    if (x.n < 1 || x.n > R || !x.next) fail("accept: rows/keep");
    // Block-16 DFlash-2 trees have depth <= 15 (enforced in verify()), so any accepted root-to-leaf path has x.n <= 16.
    if (wide_tree && x.n > 16) fail("accept: wide tree accepted path exceeds 16 rows");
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
          for (int l = 0; l < impl_->cfg.layers; ++l) {
            const int spg = S.slot_pages[static_cast<size_t>(l)];
            if (impl_->kv_i4)
              gpu::kv_compact_i4(qc, S.kv_k4[static_cast<size_t>(l)], S.kv_v4[static_cast<size_t>(l)],
                                 S.kv_ks4[static_cast<size_t>(l)], S.kv_vs4[static_cast<size_t>(l)],
                                 KVHl, impl_->cfg.head_dim, S.ring_pages[static_cast<size_t>(l)], p0, pd, x.n, slot, spg);
            else if (impl_->kv_i8)
              gpu::kv_compact_i8(qc, S.kv_k8[static_cast<size_t>(l)], S.kv_v8[static_cast<size_t>(l)],
                                 S.kv_ks[static_cast<size_t>(l)], S.kv_vs[static_cast<size_t>(l)],
                                 KVHl, impl_->cfg.head_dim, S.ring_pages[static_cast<size_t>(l)], p0, pd, x.n, slot, spg);
            else
              gpu::kv_compact_bf16(qc, S.kv_k[static_cast<size_t>(l)], S.kv_v[static_cast<size_t>(l)],
                                   KVHl, impl_->cfg.head_dim, S.ring_pages[static_cast<size_t>(l)], p0, pd, x.n, slot, spg);
          }
        }
        for (int r = 0; r < ctx_R; ++r) feat_map[i * ctx_R + r] = i * R + x.path[std::min(r, x.n - 1)];
      }
    }
    impl_->pos[static_cast<size_t>(slot)] = p0 + x.n;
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
    const int g = block > 0 ? std::max(1, 16 / block) : run_n;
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

bool EngineModel::verifies_trees(std::span<const int> slots, std::span<const int>) const {
  return impl_->dflash != nullptr && impl_->opts.drafter_tree > 0 && slots.size() == 1;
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

// ---- the prefix cache --------------------------------------------------------------------------------------------
int64_t EngineModel::snapshot_bytes(const Config &c, int prefill_chunk, const std::string &kv, int slots, bool drafter) {
  const int64_t rows = std::max<int64_t>({1, std::min(2048, prefill_chunk), slots, drafter ? 16 : 1});  // the engine's rows_max
  const int64_t ring_pages = (c.sliding_window + rows - 2) / 64 + 2;
  const int64_t per_th = kv == "int4" ? c.head_dim / 2 + 8 : kv == "int8" ? c.head_dim + 4 : c.head_dim * 2;  // a token-head's K (or V)
  return int64_t{c.n_local} * 2 * ring_pages * 64 * c.kv_heads * per_th;
}
int64_t EngineModel::kv_fill_tokens() const {
  int64_t n = 0;
  for (int64_t p : impl_->pos) n += p;
  return n;
}
int EngineModel::snap_capacity() const { return static_cast<int>(impl_->snaps.size()); }
bool EngineModel::snap_live(int slot) const {
  return slot >= 0 && slot < impl_->num_slots && snap_capacity() > 0 && impl_->pos[static_cast<size_t>(slot)] > 0;
}
void EngineModel::resume(int slot) {
  if (!snap_live(slot)) fail("resume: no live sequence");
  if (impl_->dflash) impl_->dflash->settle(slot, impl_->pos[static_cast<size_t>(slot)]);
}
int EngineModel::snap_save(int slot) {
  Impl &m = *impl_;
  if (slot < 0 || slot >= m.num_slots || m.pos[static_cast<size_t>(slot)] <= 0) fail("snap_save: no sequence on slot " + std::to_string(slot));
  for (size_t id = 0; id < m.snaps.size(); ++id) {
    Impl::Snap &s = m.snaps[id];
    if (s.pos) continue;
    s.rings.resize(static_cast<size_t>(m.C), nullptr);
    s.draft.resize(static_cast<size_t>(m.C), nullptr);
    if (m.dflash) m.dflash->settle(slot, std::numeric_limits<int64_t>::max());
    for (int c = 0; c < m.C; ++c) {
      const size_t cc = static_cast<size_t>(c);
      if (!s.rings[cc]) s.rings[cc] = m.alloc<char>(c, m.ring_bytes(c));
      m.copy_rings(c, slot, s.rings[cc], true);
      if (m.dflash) {
        if (!s.draft[cc]) s.draft[cc] = m.alloc<char>(c, m.draft_bytes(c));
        sycl::queue &q = m.fab.compute(cc);
        m.dflash->ring_copy(c, q, slot, s.draft[cc], true);
        q.wait_and_throw();
      }
    }
    s.slot = slot;
    s.pos = m.pos[static_cast<size_t>(slot)];
    return static_cast<int>(id);
  }
  return -1;
}
void EngineModel::snap_restore(int slot, int id) {
  Impl &m = *impl_;
  if (slot < 0 || slot >= m.num_slots || id < 0 || id >= snap_capacity()) fail("snap_restore: slot " + std::to_string(slot) + " id " + std::to_string(id));
  const Impl::Snap &s = m.snaps[static_cast<size_t>(id)];
  if (s.slot != slot || s.pos <= 0 || s.pos > m.pos[static_cast<size_t>(slot)])
    fail("snap_restore: snapshot of slot " + std::to_string(s.slot) + " at " + std::to_string(s.pos) + ", slot " + std::to_string(slot) + " at " +
         std::to_string(m.pos[static_cast<size_t>(slot)]));
  if (m.dflash) m.dflash->settle(slot, 0);
  for (int c = 0; c < m.C; ++c) {
    m.copy_rings(c, slot, s.rings[static_cast<size_t>(c)], false);
    if (m.dflash) {
      sycl::queue &q = m.fab.compute(static_cast<size_t>(c));
      m.dflash->ring_copy(c, q, slot, s.draft[static_cast<size_t>(c)], false);
      q.wait_and_throw();
    }
  }
  m.pos[static_cast<size_t>(slot)] = s.pos;
  m.tree_parents_[static_cast<size_t>(slot)].clear();
}
void EngineModel::snap_fork(int dst, int src, int id) {
  Impl &m = *impl_;
  if (dst < 0 || dst >= m.num_slots || src < 0 || src >= m.num_slots || dst == src || id < 0 || id >= snap_capacity())
    fail("snap_fork: slot " + std::to_string(src) + " -> " + std::to_string(dst) + " id " + std::to_string(id));
  const Impl::Snap &s = m.snaps[static_cast<size_t>(id)];
  if (s.slot != src || s.pos <= 0 || s.pos > m.pos[static_cast<size_t>(src)])
    fail("snap_fork: snapshot of slot " + std::to_string(s.slot) + " at " + std::to_string(s.pos) + ", source slot " + std::to_string(src) + " at " +
         std::to_string(m.pos[static_cast<size_t>(src)]));
  if (m.dflash) m.dflash->settle(dst, 0);
  for (int c = 0; c < m.C; ++c) {
    sycl::queue &q = m.fab.compute(static_cast<size_t>(c));
    m.copy_rings(c, dst, s.rings[static_cast<size_t>(c)], false);
    // the source's pages below the snapshot (it writes only at or past its own position), slot to slot on the card
    std::vector<std::pair<void *, size_t>> from, to;
    for (int l = 0; l < m.cfg.layers; ++l) {
      if (m.cs[static_cast<size_t>(c)].ring_pages[static_cast<size_t>(l)]) continue;
      const size_t pages = static_cast<size_t>((s.pos + 63) / 64);
      m.kv_pieces(c, l, src, pages, [&](void *p, size_t b) { from.emplace_back(p, b); });
      m.kv_pieces(c, l, dst, pages, [&](void *p, size_t b) { to.emplace_back(p, b); });
    }
    for (size_t i = 0; i < from.size(); ++i) q.memcpy(to[i].first, from[i].first, from[i].second);
    if (m.dflash) m.dflash->ring_copy(c, q, dst, s.draft[static_cast<size_t>(c)], false);
    q.wait_and_throw();
  }
  m.pos[static_cast<size_t>(dst)] = s.pos;
  m.tree_parents_[static_cast<size_t>(dst)].clear();
}
void EngineModel::snap_free(int id) {
  if (id < 0 || id >= snap_capacity()) fail("snap_free: id " + std::to_string(id));
  impl_->snaps[static_cast<size_t>(id)].pos = 0;
}

// ---- Tier-2 spill ------------------------------------------------------------------------------------------------
bool EngineModel::spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) {
  Impl &m = *impl_;
  m.spill.close();
  if (snap_capacity() <= 0) {
    if (err) *err = "the prefix cache is off (a record is a snapshot's state)";
    return false;
  }
  if (!m.spill.open(dir, cap_bytes, err)) return false;
  m.bounce.assign(Impl::kBounce, 0);
  // the index's tag: what a record's bytes depend on (the pack, the cards, the KV kind and layout, the drafter)
  uint64_t h = 14695981039346656037ull;
  auto mix = [&](const void *p, size_t n) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  };
  auto mix_file = [&](const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const uint64_t n = s.size();
    mix(&n, sizeof n);
    mix(s.data(), s.size());
  };
  uint64_t words[8] = {model::KvSpill::kVersion, model::KvSpill::kLayoutVersion, static_cast<uint64_t>(m.C), static_cast<uint64_t>(m.kv_i4 ? 4 : m.kv_i8 ? 8 : 16),
                       static_cast<uint64_t>(m.cfg.vocab), static_cast<uint64_t>(m.rows_max), static_cast<uint64_t>(m.qat_full ? 1 : 0), 0};
  for (int c = 0; c < m.C; ++c) words[7] += m.ring_bytes(c) + m.draft_bytes(c) * 31 + m.global_bytes(c, 64) * 131;
  mix(words, sizeof words);
  mix_file(m.ck.dir() + "/config.json");
  mix_file(m.ck.dir() + "/manifest.json");
  if (!m.opts.drafter_dir.empty()) mix_file(m.opts.drafter_dir + "/config.json");
  m.spill_tag = h;
  if (err) *err = std::to_string(m.spill.stats().bytes >> 20) + " MiB held";
  return true;
}
bool EngineModel::spill_on() const { return impl_->spill.is_open(); }
uint64_t EngineModel::spill_model_tag() const { return impl_->spill_tag; }
void EngineModel::spill_clear() {
  for (uint64_t k : impl_->spill.keys()) impl_->spill.erase(k);
}
void EngineModel::spill_drop(uint64_t kv_key, uint64_t snap_key) {
  if (kv_key) impl_->spill.erase(kv_key);
  if (snap_key) impl_->spill.erase(snap_key);
}
bool EngineModel::spill_has(uint64_t key) const { return impl_->spill.has(key); }
uint64_t EngineModel::spill_disk_bytes() const { return impl_->spill.stats().bytes; }
uint64_t EngineModel::spill_evictions() const { return impl_->spill.stats().evictions; }
size_t EngineModel::spill_record_bytes(int64_t pos) const {
  Impl &m = *impl_;
  size_t n = 0;
  for (int c = 0; c < m.C; ++c) n += m.ring_bytes(c) + m.draft_bytes(c) + m.global_bytes(c, pos);
  return n;
}

// The record: per card the snapshot's rings, per card its drafter rings, per card the full-context pages below it.
uint64_t EngineModel::snap_spill(int slot, int id) {
  Impl &m = *impl_;
  if (slot < 0 || slot >= m.num_slots || !m.spill.is_open() || id < 0 || id >= snap_capacity()) return 0;
  const Impl::Snap &s = m.snaps[static_cast<size_t>(id)];
  if (s.slot != slot || s.pos <= 0 || s.pos > m.pos[static_cast<size_t>(slot)] || s.rings.empty()) return 0;  // the slot holds the pages below its own position only
  model::KvSpill::Meta meta;
  meta.key = m.spill.next_key();
  meta.kind = model::KvSpill::kSnapshot;
  meta.slot = slot;
  meta.pos = s.pos;
  for (int c = 0; c < m.C; ++c) {
    meta.aux[0] += static_cast<int64_t>(m.ring_bytes(c));
    meta.aux[1] += static_cast<int64_t>(m.draft_bytes(c));
    meta.aux[3] += static_cast<int64_t>(m.global_bytes(c, s.pos));
  }
  meta.aux[2] = m.cfg.n_global;
  model::KvSpill::Out out;
  if (!out.open(m.spill, meta, nullptr)) return 0;
  bool ok = true;
  for (int c = 0; c < m.C; ++c) m.fab.compute(static_cast<size_t>(c)).wait_and_throw();
  for (int c = 0; ok && c < m.C; ++c) ok = m.spill_put(m.fab.compute(static_cast<size_t>(c)), out, s.rings[static_cast<size_t>(c)], m.ring_bytes(c));
  for (int c = 0; ok && c < m.C && m.dflash; ++c) ok = m.spill_put(m.fab.compute(static_cast<size_t>(c)), out, s.draft[static_cast<size_t>(c)], m.draft_bytes(c));
  for (int c = 0; ok && c < m.C; ++c)
    m.global_pieces(c, slot, s.pos, [&](void *p, size_t b) { ok = ok && m.spill_put(m.fab.compute(static_cast<size_t>(c)), out, p, b); });
  std::string e;
  if (!ok || !out.finish(&e)) return 0;
  return meta.key;
}

// A record that fails (gone, another layout, a bad CRC) leaves the slot as begin() does: the engine then reads the
// prompt from token 0, which rewrites whatever part of the record landed.
bool EngineModel::snap_restore_disk(int slot, uint64_t key) {
  Impl &m = *impl_;
  if (slot < 0 || slot >= m.num_slots || !m.spill.is_open()) return false;
  model::KvSpill::In in;
  model::KvSpill::Meta meta;
  std::string e;
  if (!in.open(m.spill, key, &meta, &e)) return false;
  int64_t rb = 0, db = 0, gb = 0;
  if (meta.pos > 0 && meta.pos <= m.max_ctx)
    for (int c = 0; c < m.C; ++c) rb += static_cast<int64_t>(m.ring_bytes(c)), db += static_cast<int64_t>(m.draft_bytes(c)), gb += static_cast<int64_t>(m.global_bytes(c, meta.pos));
  if (meta.kind != model::KvSpill::kSnapshot || meta.pos <= 0 || meta.pos > m.max_ctx || meta.aux[0] != rb || meta.aux[1] != db || meta.aux[2] != m.cfg.n_global ||
      meta.aux[3] != gb)
    return false;
  for (int c = 0; c < m.C; ++c) m.fab.compute(static_cast<size_t>(c)).wait_and_throw();
  bool ok = true;
  for (int c = 0; ok && c < m.C; ++c)
    m.ring_pieces(c, slot, [&](void *p, size_t b) { ok = ok && m.spill_get(m.fab.compute(static_cast<size_t>(c)), in, p, b); });
  if (ok && m.dflash) m.dflash->settle(slot, 0);
  for (int c = 0; ok && c < m.C && m.dflash; ++c) {
    std::vector<char> rings(m.draft_bytes(c));
    ok = in.read(rings.data(), rings.size()) == rings.size();
    if (ok) {
      sycl::queue &q = m.fab.compute(static_cast<size_t>(c));
      m.dflash->ring_copy(c, q, slot, rings.data(), false);
      q.wait_and_throw();
    }
  }
  for (int c = 0; ok && c < m.C; ++c)
    m.global_pieces(c, slot, meta.pos, [&](void *p, size_t b) { ok = ok && m.spill_get(m.fab.compute(static_cast<size_t>(c)), in, p, b); });
  if (ok) ok = in.finish(&e);  // the CRC over the whole record
  m.tree_parents_[static_cast<size_t>(slot)].clear();
  if (!ok) {
    m.pos[static_cast<size_t>(slot)] = 0;
    if (m.dflash) m.dflash->settle(slot, 0);
    return false;
  }
  m.pos[static_cast<size_t>(slot)] = meta.pos;
  return true;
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

}  // namespace xenithium::arch::muse
