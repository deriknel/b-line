// Xenithium · muse arch: the engine's B70 runtime for Muse-Glimmer-1.5-30B (text only, one card).
// Changed in 2026 by nxtlvltech: new file for the GPU/engine path (not upstream; see NOTICE, CHANGES.md).
//
// Per layer: CenteredRMSNorm (1 + w) on the bf16 residual -> q, k, v, gate W4 GEMMs (engine XMX w4a16_gemm_rows /
// w4a16_gemm_pf, ct_zp g32 zero points) -> per-head scaleless RMSNorm on Q (x 3.87) and K, RoPE on the local layers
// only -> gated GQA (window 2048 ring / full NoPE, bf16 KV) -> o GEMM -> x += CenteredRMSNorm(o, eps 1e-8) ->
// pre-FFN norm -> [gate | up] GEMM -> SwiGLU -> down GEMM -> x += CenteredRMSNorm(ffn, eps 1e-8). Final plain RMSNorm,
// lm_head W4 GEMM on the last row, 20 tanh(x * 0.196116135 / 20).
#include "xenithium/arch/muse/engine_model.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine_kernels.hpp"
#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/common/lm_mat.hpp"
#include "xenithium/arch/muse/arch.hpp"
#include "xenithium/arch/common/vision.hpp"
#include "xenithium/model/kv_spill.hpp"
#include "xenithium/kernels/attention/gqa.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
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
  int64_t max_ctx = 8192;
  int rows_max = 256;
  int card = 0;

  model::Checkpoint ck;
  std::unique_ptr<load::DenseStore> dense;
  W4E embed, head;
  struct LayerW {
    W4E q, k, v, gate, o, mlp_gu, mlp_down;
    const bf16 *in_norm = nullptr, *post_attn = nullptr, *pre_ffn = nullptr, *post_ffn = nullptr;
  };
  std::vector<LayerW> layers;
  const bf16 *final_norm = nullptr;
  float *inv_freq = nullptr;

  std::vector<bf16 *> kv_k, kv_v;
  std::vector<int> ring_pages_, kv_pages_;
  int32_t *page_table = nullptr, *pos_word_d = nullptr;
  int max_pages = 0;

  bf16 *res = nullptr, *xn = nullptr, *q_b = nullptr, *attn_b = nullptr, *ffn_b = nullptr;
  float *q_f = nullptr, *k_f = nullptr, *v_f = nullptr, *gate_f = nullptr, *o_f = nullptr, *gu_f = nullptr, *logits_d = nullptr;
  int32_t *ids_d = nullptr;
  // image input: the store, and per row of a call the store row it reads in place of an embedding (-1 = a token)
  arch::VisionStore *vis = nullptr;
  int32_t *vid_d = nullptr;
  std::vector<int32_t> ids_h, vid_h;
  bool has_image = false;
  std::vector<float> row_host;
  int64_t pos = 0;
  int32_t last_pick = -1;

  // Prefix-cache snapshots: the sliding layers' rings (K then V per layer) at pos; pos 0 = free. The buffers are
  // allocated on first use and kept.
  struct Snap {
    int64_t pos = 0;
    bf16 *rings = nullptr;
    void *draft = nullptr;  // the drafter's context rings
  };

  // Tier-2 spill: the store, the model's tag for its index, and the host buffer device copies stream through.
  model::KvSpill spill;
  std::string model_dir;
  uint64_t spill_tag = 0;
  std::vector<char> bounce;
  static constexpr size_t kBounce = size_t{32} << 20;
  // bytes of one full-context layer's K (or V) pages for positions [0, pos)
  size_t global_bytes(int64_t pos) const {
    return static_cast<size_t>((pos + 63) / 64) * 64 * static_cast<size_t>(cfg.kv_heads) * static_cast<size_t>(cfg.head_dim) * sizeof(bf16);
  }
  size_t draft_ring_bytes() const { return df ? df->ring_slot_bytes(0) : 0; }
  // dev -> the record, through the bounce
  bool spill_put(sycl::queue &q, model::KvSpill::Out &out, const void *dev, size_t bytes) {
    for (size_t at = 0; at < bytes;) {
      const size_t n = std::min(kBounce, bytes - at);
      q.memcpy(bounce.data(), static_cast<const char *>(dev) + at, n).wait();
      if (!out.write(bounce.data(), n)) return false;
      at += n;
    }
    return true;
  }
  // the record -> dev
  bool spill_get(sycl::queue &q, model::KvSpill::In &in, void *dev, size_t bytes) {
    for (size_t at = 0; at < bytes;) {
      const size_t n = std::min(kBounce, bytes - at);
      if (in.read(bounce.data(), n) != n) return false;
      q.memcpy(static_cast<char *>(dev) + at, bounce.data(), n).wait();
      at += n;
    }
    return true;
  }

  // The DFlash 2 drafter. Its context is the target's residual after its tap layers at every kept position: a prompt
  // call captures its rows into prefill_features, a verify into step_features. feat_of[l] = the feature of layer l.
  std::unique_ptr<arch::DFlash> df;
  std::vector<int> feat_of;
  int seg_rows = 1;       // rows of one verify
  int vrows = 0;          // rows of the pending verify (0 = none); they sit at pos .. pos + vrows - 1
  int lrows = 1;          // rows the last run left in row_host / picks
  int pf_parity = 0;
  std::vector<int32_t> picks_h;
  uint64_t *keys_d = nullptr;  // [seg_rows][argmax_chunks(vocab)]
  std::vector<uint64_t> keys_h;
  bool logits_fresh = false;   // row_host holds the last run's rows
  bf16 *lend_t = nullptr, *lend_tn = nullptr;
  float *lend_part = nullptr, *lend_ykv = nullptr;
  std::vector<Snap> snaps;
  size_t ring_elems = 0;

  void copy_rings(bf16 *buf, bool save) {
    sycl::queue &q = fab.compute(static_cast<size_t>(card));
    q.wait_and_throw();
    size_t at = 0;
    for (int l = 0; l < cfg.layers; ++l) {
      const size_t n = static_cast<size_t>(ring_pages_[static_cast<size_t>(l)]) * 64 * cfg.kv_heads * cfg.head_dim;
      if (!n) continue;
      for (bf16 *kv : {kv_k[static_cast<size_t>(l)], kv_v[static_cast<size_t>(l)]}) {
        if (save) q.memcpy(buf + at, kv, n * sizeof(bf16));
        else q.memcpy(kv, buf + at, n * sizeof(bf16));
        at += n;
      }
    }
    q.wait_and_throw();
  }

  Impl(Fabric &f, const std::string &dir, const EngineOptions &o) : fab(f), opts(o), ck(model::Checkpoint::open(dir, false)) {
    model_dir = dir;
    cfg = Config::load(dir);
    stats.layers = cfg.layers;
    stats.local_layers = cfg.n_local;
    stats.global_layers = cfg.n_global;
    {
      const int64_t H = cfg.hidden, I = cfg.intermediate, QD = int64_t{cfg.heads} * cfg.head_dim, KD = int64_t{cfg.kv_heads} * cfg.head_dim;
      stats.parameters = 2 * int64_t{cfg.vocab} * H + int64_t{cfg.layers} * (3 * QD * H + 2 * KD * H + 3 * I * H) + 4 * int64_t{cfg.layers} * H + H;
    }
    stats.rows_max = 1;
    max_ctx = std::max<int64_t>(2, opts.context);
    rows_max = std::max(1, std::min(512, opts.prefill_chunk));
    stats.rows_max = rows_max;
    if (cfg.head_dim != 128) fail("the attention kernels are built for head_dim 128 (config has " + std::to_string(cfg.head_dim) + ")");
    if (cfg.heads % cfg.kv_heads) fail("num_attention_heads not a multiple of num_key_value_heads");
    const auto t0 = std::chrono::steady_clock::now();
    load();
    stats.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    seg_rows = opts.drafter_dir.empty() ? 1 : (opts.seg_rows >= 16 ? 16 : 8);
    kv_alloc();
    scratch_alloc();
    if (!opts.drafter_dir.empty()) drafter_load(dir);
    for (int l = 0; l < cfg.layers; ++l) ring_elems += static_cast<size_t>(ring_pages_[static_cast<size_t>(l)]) * 64 * cfg.kv_heads * cfg.head_dim * 2;
    snaps.resize(static_cast<size_t>(std::max(0, opts.snapshots)));
    stats.kv_bytes = 0;
    for (size_t l = 0; l < kv_pages_.size(); ++l) stats.kv_bytes += static_cast<int64_t>(kv_pages_[l]) * 64 * cfg.kv_heads * cfg.head_dim * 2 * 2;
  }

  template <class T>
  T *alloc(size_t n) {
    return static_cast<T *>(fab.alloc(static_cast<size_t>(card), std::max<size_t>(n * sizeof(T), 4096)));
  }
  W4E w4_of(const char *key) const {
    const auto &dt = dense->at(card, key);
    const load::W4Weights w = dt.w4();
    W4E e;
    e.w = w.w;
    e.scales = w.scales;
    e.zeros = w.zeros;
    e.n = w.n;
    e.k = w.k;
    return e;
  }
  const bf16 *raw_of(const char *key) const { return reinterpret_cast<const bf16 *>(dense->at(card, key).ptr); }

  void drafter_load(const std::string &dir) {
    arch::DFlashOptions dop;
    dop.dense_bytes = opts.drafter_dense_bytes;
    dop.threads = opts.threads;
    dop.slots = 1;
    dop.rows = 16;
    dop.prefill_rows = rows_max;
    dop.conf_cut = opts.drafter_cut;
    dop.wide = seg_rows >= 16 ? 1 : 0;
    arch::DFlashTarget tg;
    tg.hidden = cfg.hidden, tg.layers = cfg.layers, tg.vocab = cfg.vocab;
    tg.eos = {cfg.eos_token_id};
    tg.lm.push_back(arch::lm_mat(dense->at(card, "lm_head")));
    // the block rows read the raw embedding rows (vLLM's drafter shares embed_tokens, not the target's embed_norm)
    tg.gather = [e = embed](sycl::queue &q, int, const int32_t *ids, int rows, bf16 *out) { return gpu::embed_rows(q, e, ids, rows, out); };
    df = std::make_unique<arch::DFlash>(fab, opts.drafter_dir, dir, tg, max_ctx, dop);
    feat_of.assign(static_cast<size_t>(cfg.layers), -1);
    for (int l = 0; l < cfg.layers; ++l) feat_of[static_cast<size_t>(l)] = df->feature_of(l);
    const size_t R = static_cast<size_t>(rows_max), D = static_cast<size_t>(cfg.hidden);
    lend_t = alloc<bf16>(R * D);
    lend_tn = alloc<bf16>(R * D);
    lend_part = alloc<float>(R * D);
    lend_ykv = alloc<float>(R * 2 * static_cast<size_t>(df->config().kv_heads) * 128);
  }

  void load() {
    const auto mc = model::ModelConfig::load(ck.dir());
    const auto arch = model::open_arch(mc);
    if (arch->id() != "muse") fail("the checkpoint is arch " + std::string(arch->id()) + ", not muse");
    dense = std::make_unique<load::DenseStore>(fab);
    auto plan = arch->dense_plan(ck, model::DeployParams{});
    dense->load(ck, plan, opts.threads);
    embed = w4_of("embed");
    head = w4_of("lm_head");
    final_norm = raw_of("final_norm");
    layers.resize(static_cast<size_t>(cfg.layers));
    for (int l = 0; l < cfg.layers; ++l) {
      const std::string P = "l" + std::to_string(l) + ".";
      LayerW &w = layers[static_cast<size_t>(l)];
      w.q = w4_of((P + "q").c_str());
      w.k = w4_of((P + "k").c_str());
      w.v = w4_of((P + "v").c_str());
      w.gate = w4_of((P + "gate").c_str());
      w.o = w4_of((P + "o").c_str());
      w.mlp_gu = w4_of((P + "mlp_gu").c_str());
      w.mlp_down = w4_of((P + "mlp_down").c_str());
      w.in_norm = raw_of((P + "in").c_str());
      w.post_attn = raw_of((P + "post_attn").c_str());
      w.pre_ffn = raw_of((P + "pre_ffn").c_str());
      w.post_ffn = raw_of((P + "post_ffn").c_str());
    }
    std::vector<float> inv(static_cast<size_t>(cfg.head_dim / 2));
    for (int j = 0; j < cfg.head_dim / 2; ++j)
      inv[static_cast<size_t>(j)] = 1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * j) / static_cast<float>(cfg.head_dim));
    inv_freq = alloc<float>(inv.size());
    fab.compute(static_cast<size_t>(card)).memcpy(inv_freq, inv.data(), inv.size() * sizeof(float));
    fab.compute(static_cast<size_t>(card)).wait();
  }

  // KV in the engine GQA page layout ([pages][kv_heads][64][head_dim] bf16): global layers hold every page of the
  // context, sliding layers a ring of ring_pages = (window + rows - 2)/64 + 2 pages.
  void kv_alloc() {
    const int64_t win = cfg.sliding_window;
    ring_pages_.assign(static_cast<size_t>(cfg.layers), 0);
    kv_pages_.assign(static_cast<size_t>(cfg.layers), 0);
    kv_k.resize(static_cast<size_t>(cfg.layers));
    kv_v.resize(static_cast<size_t>(cfg.layers));
    const int64_t glob_pages = (max_ctx + 63) / 64 + 1;
    max_pages = static_cast<int>(glob_pages);
    for (int l = 0; l < cfg.layers; ++l) {
      const bool local = cfg.local[static_cast<size_t>(l)] != 0;
      int rp = 0, pages;
      if (local) {
        rp = static_cast<int>((win + rows_max - 2) / 64 + 2);
        pages = rp;
      } else {
        pages = static_cast<int>(glob_pages);
      }
      ring_pages_[static_cast<size_t>(l)] = rp;
      kv_pages_[static_cast<size_t>(l)] = pages;
      if (pages > max_pages) max_pages = pages;
      const size_t n = static_cast<size_t>(pages) * 64 * cfg.kv_heads * cfg.head_dim;
      kv_k[static_cast<size_t>(l)] = alloc<bf16>(n);
      kv_v[static_cast<size_t>(l)] = alloc<bf16>(n);
    }
    page_table = alloc<int32_t>(static_cast<size_t>(max_pages));
    std::vector<int32_t> pt(static_cast<size_t>(max_pages));
    for (int i = 0; i < max_pages; ++i) pt[static_cast<size_t>(i)] = i;
    fab.compute(static_cast<size_t>(card)).memcpy(page_table, pt.data(), pt.size() * sizeof(int32_t));
    fab.compute(static_cast<size_t>(card)).wait();
  }
  void scratch_alloc() {
    const int D = cfg.hidden, QD = cfg.heads * cfg.head_dim, KVD = cfg.kv_heads * cfg.head_dim, I = cfg.intermediate, V = cfg.vocab;
    const size_t R = static_cast<size_t>(rows_max);
    res = alloc<bf16>(R * D);
    xn = alloc<bf16>(R * D);
    q_b = alloc<bf16>(R * QD);
    attn_b = alloc<bf16>(R * QD);
    ffn_b = alloc<bf16>(R * I);
    q_f = alloc<float>(R * QD);
    k_f = alloc<float>(R * KVD);
    v_f = alloc<float>(R * KVD);
    gate_f = alloc<float>(R * QD);
    o_f = alloc<float>(R * D);
    gu_f = alloc<float>(R * 2 * I);
    logits_d = alloc<float>(static_cast<size_t>(V) * static_cast<size_t>(seg_rows));
    ids_d = alloc<int32_t>(R);
    vid_d = alloc<int32_t>(R);
    pos_word_d = alloc<int32_t>(1);
    row_host.assign(static_cast<size_t>(V) * static_cast<size_t>(seg_rows), 0.0f);
    picks_h.assign(static_cast<size_t>(seg_rows), -1);
    keys_d = alloc<uint64_t>(static_cast<size_t>(seg_rows) * static_cast<size_t>(gpu::argmax_chunks(V)));
    keys_h.assign(static_cast<size_t>(seg_rows) * static_cast<size_t>(gpu::argmax_chunks(V)), 0);
  }

  // XEN_MUSE_PROFILE: 1 = wall times of a run's parts that need no extra wait (submit, the cards, the host tail, the
  // drafter); 2 = also a wait after every stage, summed per stage (slower: the stages no longer overlap their
  // submission). Printed per request (begin) to stderr.
  int prof = std::getenv("XEN_MUSE_PROFILE") ? std::atoi(std::getenv("XEN_MUSE_PROFILE")) : 0;
  enum { kPNorm, kPQkvg, kPPrep, kPAttn, kPAttnG, kPGateO, kPMlpGu, kPSwiglu, kPDown, kPHead, kPStages };
  double p_stage[kPStages] = {}, p_submit = 0, p_cards = 0, p_tail = 0, p_draft = 0, p_pf = 0;
  int64_t p_runs = 0, p_rows = 0, p_pf_rows = 0;
  using clk = std::chrono::steady_clock;
  static double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }
  void stage(sycl::queue &q, int s, clk::time_point &t0) {
    if (prof < 2) return;
    q.wait();
    p_stage[s] += ms_since(t0);
    t0 = clk::now();
  }
  void prof_print() {
    if (!prof || (p_runs == 0 && p_pf_rows == 0)) return;
    static const char *names[kPStages] = {"norm", "qkvg", "prep", "attn_local", "attn_global", "gate+o", "mlp_gu", "swiglu", "down", "head"};
    const double n = static_cast<double>(std::max<int64_t>(1, p_runs));
    std::fprintf(stderr, "muse profile: %lld verify runs, %.2f rows each: submit %.2f ms, cards %.2f, host tail %.2f, drafter %.2f per run; prefill %lld rows %.1f ms (%.0f tok/s)\n",
                 static_cast<long long>(p_runs), static_cast<double>(p_rows) / n, p_submit / n, p_cards / n, p_tail / n, p_draft / n,
                 static_cast<long long>(p_pf_rows), p_pf, p_pf > 0 ? static_cast<double>(p_pf_rows) / p_pf * 1e3 : 0.0);
    if (prof >= 2) {
      std::fprintf(stderr, "muse profile stages (ms per run):");
      for (int s = 0; s < kPStages; ++s) std::fprintf(stderr, " %s %.2f", names[s], p_stage[s] / n);
      std::fprintf(stderr, "\n");
    }
    for (double &x : p_stage) x = 0;
    p_submit = p_cards = p_tail = p_draft = p_pf = 0;
    p_runs = p_rows = p_pf_rows = 0;
  }

  bool debug = std::getenv("XEN_MUSE_DEBUG") != nullptr;
  void tap(const char *name, const void *p, size_t n, bool is_bf16) {
    if (!debug) return;
    sycl::queue &q = fab.compute(static_cast<size_t>(card));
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
  }

  void gemm(const W4E &w, const bf16 *a, float *c, int rows) {
    sycl::queue &q = fab.compute(static_cast<size_t>(card));
    if (rows <= 32)
      kernels::w4a16_gemm_rows(q, rows, a, w.w, w.scales, c, w.n, w.k, 0);
    else
      kernels::w4a16_gemm_pf(q, rows, a, w.k, w.w, w.scales, c, w.n, w.n, w.k);
  }

  // rows tokens at positions pos .. pos + rows - 1. A prompt call (verifying false) fills row_host with the logits row
  // of the last token and, with a drafter, prefill_features; a verify fills row_host / picks_h with every row's and
  // step_features.
  void run(const int32_t *tokens, int rows, bool verifying = false) {
    sycl::queue &q = fab.compute(static_cast<size_t>(card));
    const int D = cfg.hidden, H = cfg.heads, KVH = cfg.kv_heads, HD = cfg.head_dim, I = cfg.intermediate, V = cfg.vocab;
    const int QD = H * HD;
    // (no wait: the queue is in order and the run's own wait below comes before `tokens` and pos32 go away)
    q.memcpy(ids_d, tokens, static_cast<size_t>(rows) * sizeof(int32_t));
    const int32_t pos32 = static_cast<int32_t>(pos);
    q.memcpy(pos_word_d, &pos32, sizeof(int32_t));
    const auto t_run = clk::now();
    auto ts = t_run;
    const bool pv = prof >= 2 && verifying;
    gpu::embed_norm(q, embed, ids_d, rows, cfg.rms_eps, res);
    if (has_image) {
      q.memcpy(vid_d, vid_h.data(), static_cast<size_t>(rows) * sizeof(int32_t));
      gpu::embed_overlay(q, vid_d, rows, D, vis->pool(card), res);
    }
    if (pos == 0) tap("embed", res, static_cast<size_t>(rows) * D, true);
    // xn = the layer's input norm of res: layer 0's here, every later one (and the final norm) in the launch that adds
    // the layer before's MLP to res (post_norm_add_norm: the two launches' bits in one)
    gpu::rmsnorm_rows(q, res, layers[0].in_norm, D, cfg.rms_eps, rows, xn, true);
    for (int l = 0; l < cfg.layers; ++l) {
      LayerW &w = layers[static_cast<size_t>(l)];
      const bool local = cfg.local[static_cast<size_t>(l)] != 0;
      const int ring = ring_pages_[static_cast<size_t>(l)];
      if (pv) stage(q, kPNorm, ts);
      gemm(w.q, xn, q_f, rows);
      gemm(w.k, xn, k_f, rows);
      gemm(w.v, xn, v_f, rows);
      gemm(w.gate, xn, gate_f, rows);
      if (pos == 0 && l == 0) {
        tap("xn", xn, static_cast<size_t>(rows) * D, true);
        tap("q_f", q_f, static_cast<size_t>(rows) * QD, false);
        tap("gate_f", gate_f, static_cast<size_t>(rows) * QD, false);
      }
      if (pv) stage(q, kPQkvg, ts);
      gpu::qk_prep(q, q_f, k_f, v_f, q_b, kv_k[static_cast<size_t>(l)], kv_v[static_cast<size_t>(l)], rows, pos, inv_freq, H, KVH, HD, cfg.qk_scale,
                   cfg.rms_eps, local, ring);
      if (pv) stage(q, kPPrep, ts);
      {
        // The engine's XMX gated-GQA core (gqa_fa.cpp's 256-GRF fa body) at Muse's shape: 16 q heads per kv head,
        // head_dim 128, bf16 KV; windowed (ring) on the sliding layers, full NoPE on the global ones. The gate is the
        // separate gate_proj matrix, applied after with the merge's rounding.
        kernels::GqaShape as;
        as.hidden = D;
        as.q_heads = H;
        as.kv_heads = KVH;
        as.cards = 1;
        as.card = 0;
        as.eps = cfg.rms_eps;
        as.kv = kernels::QsaKv::bf16;
        as.head_dim = HD;
        as.gate = false;
        as.qk_norm = true;
        as.norm_plus1 = false;
        as.rot = local ? HD : 0;
        as.window = local ? static_cast<int>(cfg.sliding_window) : 0;
        kernels::GqaCache gc;
        gc.k = reinterpret_cast<uint8_t *>(kv_k[static_cast<size_t>(l)]);
        gc.v = reinterpret_cast<uint8_t *>(kv_v[static_cast<size_t>(l)]);
        gc.pages = page_table;
        gc.max_tokens = static_cast<int>(max_ctx);
        gc.slot_pages = 0;
        gc.ring_pages = ring;
        kernels::gqa_attn_fa_muse(q, as, rows, gc, pos_word_d, reinterpret_cast<const kernels::gqa_bf16 *>(q_b),
                                  reinterpret_cast<kernels::gqa_bf16 *>(attn_b), local);
      }
      if (pos == 0 && l == 0) {
        tap("q_b", q_b, static_cast<size_t>(rows) * QD, true);
        tap("attn_b", attn_b, static_cast<size_t>(rows) * QD, true);
      }
      if (pv) stage(q, local ? kPAttn : kPAttnG, ts);
      gpu::gate_apply(q, attn_b, gate_f, rows * QD);
      if (pos == 0 && l == 0) tap("gated", attn_b, static_cast<size_t>(rows) * QD, true);
      gemm(w.o, attn_b, o_f, rows);
      if (pos == 0 && l == 0) tap("o_f", o_f, static_cast<size_t>(rows) * D, false);
      if (pv) stage(q, kPGateO, ts);
      gpu::post_norm_add_norm(q, o_f, res, w.post_attn, D, cfg.post_norm_eps, rows, w.pre_ffn, cfg.rms_eps, xn, true);
      if (pos == 0 && l == 0) tap("res_post", res, static_cast<size_t>(rows) * D, true);
      if (pv) stage(q, kPNorm, ts);
      gemm(w.mlp_gu, xn, gu_f, rows);
      if (pv) stage(q, kPMlpGu, ts);
      gpu::swiglu(q, gu_f, I, rows, ffn_b);
      if (pv) stage(q, kPSwiglu, ts);
      gemm(w.mlp_down, ffn_b, o_f, rows);
      if (pv) stage(q, kPDown, ts);
      {
        const bool last = l + 1 == cfg.layers;
        gpu::post_norm_add_norm(q, o_f, res, w.post_ffn, D, cfg.post_norm_eps, rows, last ? final_norm : layers[static_cast<size_t>(l) + 1].in_norm, cfg.rms_eps,
                                xn, !last);
      }
      if (df && feat_of[static_cast<size_t>(l)] >= 0)
        df->capture(0, q, feat_of[static_cast<size_t>(l)], res, rows, verifying ? df->step_features(0) : df->prefill_features(0));
    }
    if (pv) stage(q, kPNorm, ts);
    if (pos == 0) tap("res_final", res, static_cast<size_t>(rows) * D, true);
    lrows = verifying ? rows : 1;
    gemm(head, xn + static_cast<size_t>(rows - lrows) * D, logits_d, lrows);
    if (pos == 0) tap("logits", logits_d, static_cast<size_t>(V), false);
    gpu::softcap(q, logits_d, V * lrows, cfg.output_multiplier, cfg.logit_softcap);
    const double submit_ms = ms_since(t_run);
    if (prof) q.wait();
    if (pv) stage(q, kPHead, ts);
    const double cards_ms = ms_since(t_run) - submit_ms;
    const auto t_tail = clk::now();
    // the picks on the card (a row's chunk maxima; the host takes the max of ~50 keys per row); the logits rows stay
    // there until a sampled request asks for them (fetch_logits)
    const int chunks = gpu::argmax_chunks(V);
    gpu::row_argmax(q, logits_d, V, lrows, keys_d);
    q.memcpy(keys_h.data(), keys_d, static_cast<size_t>(lrows) * static_cast<size_t>(chunks) * sizeof(uint64_t)).wait();
    logits_fresh = false;
    for (int r = 0; r < lrows; ++r) {
      const uint64_t *k = keys_h.data() + static_cast<size_t>(r) * static_cast<size_t>(chunks);
      picks_h[static_cast<size_t>(r)] = gpu::argmax_column(*std::max_element(k, k + chunks));
    }
    last_pick = picks_h[static_cast<size_t>(lrows - 1)];
    if (prof) {
      if (verifying) ++p_runs, p_rows += rows, p_submit += submit_ms, p_cards += cards_ms, p_tail += ms_since(t_tail);
      else p_pf_rows += rows, p_pf += ms_since(t_run);
    }
  }

  // row_host = the last run's logits rows (lrows of them), copied once per run and only when asked for.
  void fetch_logits() {
    if (logits_fresh) return;
    sycl::queue &q = fab.compute(static_cast<size_t>(card));
    q.memcpy(row_host.data(), logits_d, static_cast<size_t>(cfg.vocab) * static_cast<size_t>(lrows) * sizeof(float)).wait();
    logits_fresh = true;
  }

  // The drafter after rows were kept: `ctx` of the last verify's rows (at p0 ..) into its context, then a block of
  // up to `depth` drafts after `anchor` at position pos.
  std::vector<int32_t> draft(int64_t p0, int ctx, int32_t anchor, int depth) {
    int block = depth > 0 ? std::min(depth, df->max_depth()) + 1 : 0;
    if (block > 0) block = static_cast<int>(std::min<int64_t>(block, max_ctx - pos));
    if (block < 2) block = 0;
    if (ctx == 0 && block == 0) return {};
    auto d = df->pass({arch::DFlash::Seg{0, p0, pos, anchor}}, ctx, block)[0];
    p_draft += df->draft_ms();
    if (static_cast<int>(d.size()) > depth) d.resize(static_cast<size_t>(std::max(0, depth)));
    return d;
  }
};

EngineModel::EngineModel(Fabric &fab, const std::string &model_dir, const EngineOptions &opts) : impl_(std::make_unique<Impl>(fab, model_dir, opts)) {}
EngineModel::~EngineModel() = default;

const Config &EngineModel::config() const { return impl_->cfg; }
const EngineStats &EngineModel::stats() const { return impl_->stats; }
int64_t EngineModel::capacity() const { return impl_->max_ctx; }
int64_t EngineModel::vocab() const { return impl_->cfg.vocab; }
int EngineModel::prefill_chunk() const { return impl_->rows_max; }
int64_t EngineModel::position() const { return impl_->pos; }

int64_t EngineModel::snapshot_bytes(const Config &c, int prefill_chunk) {
  const int rows = std::max(1, std::min(512, prefill_chunk));
  const int64_t ring_pages = (c.sliding_window + rows - 2) / 64 + 2;  // kv_alloc's
  return int64_t{c.n_local} * 2 * ring_pages * 64 * c.kv_heads * c.head_dim * static_cast<int64_t>(sizeof(bf16));
}

int EngineModel::snap_capacity() const { return static_cast<int>(impl_->snaps.size()); }
bool EngineModel::snap_live(int slot) const { return slot == 0 && snap_capacity() > 0 && impl_->pos > 0 && impl_->vrows == 0; }
int64_t EngineModel::drafter_snapshot_bytes() const { return impl_->df ? static_cast<int64_t>(impl_->df->ring_slot_bytes(0)) : 0; }
size_t EngineModel::drafter_bytes() const { return impl_->df ? impl_->df->card_bytes(0) : 0; }
int EngineModel::max_rows() const { return impl_->seg_rows; }
int64_t EngineModel::kv_fill_tokens() const { return impl_->pos; }
int EngineModel::draft_depth(int) const { return impl_->df ? std::min(impl_->seg_rows - 1, impl_->df->max_depth()) : 0; }

std::vector<int32_t> EngineModel::first_drafts(int slot, int32_t first, int depth, int) {
  if (slot != 0 || !impl_->df) return {};
  return impl_->draft(impl_->pos, 0, first, depth);  // the prompt's rows are in the context (prefill)
}

void EngineModel::verify(const std::vector<SpecSeg> &segs) {
  if (segs.size() != 1 || segs[0].slot != 0) fail("verify: one segment on slot 0");
  const SpecSeg &g = segs[0];
  if (g.parent) fail("verify: a chain (this model verifies no trees)");
  if (g.rows < 1 || g.rows > impl_->seg_rows) fail("verify rows " + std::to_string(g.rows) + " outside 1.." + std::to_string(impl_->seg_rows));
  for (int i = 0; i < g.rows; ++i)
    if (g.tokens[i] < 0 || g.tokens[i] >= impl_->cfg.vocab) fail("token id out of range: " + std::to_string(g.tokens[i]));
  check_context(impl_->pos, g.rows, impl_->max_ctx);
  impl_->run(g.tokens, g.rows, true);
  impl_->vrows = g.rows;
}

// Keeps the verify's first n rows. The rows past them stay in the KV above the position: nothing reads a row above
// its own position, and the tokens that land there later rewrite them (the rings hold the window + a prompt call).
std::vector<std::vector<int32_t>> EngineModel::accept(const std::vector<SpecAccept> &a) {
  if (a.size() != 1 || !impl_->vrows) fail("accept: one segment after a verify");
  const SpecAccept &x = a[0];
  if (x.path || !x.next || x.n < 1 || x.n > impl_->vrows) fail("accept: keeps 1.." + std::to_string(impl_->vrows) + " rows of a chain");
  const int64_t p0 = impl_->pos;
  impl_->pos += x.n;
  impl_->vrows = 0;
  if (!impl_->df) return {{}};
  return {impl_->draft(p0, x.n, x.next[x.n - 1], x.depth)};
}
void EngineModel::resume(int slot) {
  if (!snap_live(slot)) fail("resume: no live sequence");
  if (impl_->df) impl_->df->settle(0, impl_->pos);
  impl_->vrows = 0;
  impl_->last_pick = -1;
}
int EngineModel::snap_save(int slot) {
  if (slot != 0 || impl_->pos <= 0) fail("snap_save: no sequence on slot " + std::to_string(slot));
  for (size_t id = 0; id < impl_->snaps.size(); ++id) {
    Impl::Snap &s = impl_->snaps[id];
    if (s.pos) continue;
    if (!s.rings) s.rings = impl_->alloc<bf16>(impl_->ring_elems);
    impl_->copy_rings(s.rings, true);
    if (impl_->df) {
      impl_->df->settle(0, std::numeric_limits<int64_t>::max());
      if (!s.draft) s.draft = impl_->alloc<char>(impl_->df->ring_slot_bytes(0));
      sycl::queue &q = impl_->fab.compute(static_cast<size_t>(impl_->card));
      impl_->df->ring_copy(0, q, 0, s.draft, true);
      q.wait_and_throw();
    }
    s.pos = impl_->pos;
    return static_cast<int>(id);
  }
  return -1;
}
// The global layers' pages below the snapshot's position are the slot's own (nothing writes below a position), so
// only the rings come back. A snapshot past the slot's position is one of a sequence the slot no longer holds.
void EngineModel::snap_restore(int slot, int id) {
  if (slot != 0 || id < 0 || id >= snap_capacity()) fail("snap_restore: slot " + std::to_string(slot) + " id " + std::to_string(id));
  const Impl::Snap &s = impl_->snaps[static_cast<size_t>(id)];
  if (s.pos <= 0 || s.pos > impl_->pos) fail("snap_restore: snapshot at " + std::to_string(s.pos) + ", slot at " + std::to_string(impl_->pos));
  impl_->copy_rings(s.rings, false);
  if (impl_->df) {
    impl_->df->settle(0, 0);
    sycl::queue &q = impl_->fab.compute(static_cast<size_t>(impl_->card));
    impl_->df->ring_copy(0, q, 0, s.draft, false);
    q.wait_and_throw();
  }
  impl_->pos = s.pos;
  impl_->vrows = 0;
  impl_->last_pick = -1;
}
void EngineModel::snap_free(int id) {
  if (id < 0 || id >= snap_capacity()) fail("snap_free: id " + std::to_string(id));
  impl_->snaps[static_cast<size_t>(id)].pos = 0;
}

// ---- Tier-2 spill ---------------------------------------------------------------------------------------------------
bool EngineModel::spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) {
  Impl &m = *impl_;
  m.spill.close();
  if (snap_capacity() <= 0) {
    if (err) *err = "the prefix cache is off (a record is a snapshot's state)";
    return false;
  }
  if (!m.spill.open(dir, cap_bytes, err)) return false;
  m.bounce.assign(Impl::kBounce, 0);
  // the index's tag: what a record's bytes depend on (the pack, the layout of the rings and pages, the drafter)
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
  const uint64_t words[] = {model::KvSpill::kVersion, model::KvSpill::kLayoutVersion, static_cast<uint64_t>(m.ring_elems), static_cast<uint64_t>(m.cfg.n_global),
                            static_cast<uint64_t>(m.global_bytes(64)), static_cast<uint64_t>(m.draft_ring_bytes()), static_cast<uint64_t>(m.cfg.vocab),
                            static_cast<uint64_t>(m.rows_max)};
  mix(words, sizeof words);
  mix_file(m.model_dir + "/config.json");
  mix_file(m.model_dir + "/manifest.json");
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
  const Impl &m = *impl_;
  return m.ring_elems * sizeof(bf16) + m.draft_ring_bytes() + 2 * static_cast<size_t>(m.cfg.n_global) * m.global_bytes(pos);
}

uint64_t EngineModel::snap_spill(int slot, int id) {
  Impl &m = *impl_;
  if (slot != 0 || !m.spill.is_open() || id < 0 || id >= snap_capacity()) return 0;
  const Impl::Snap &s = m.snaps[static_cast<size_t>(id)];
  if (s.pos <= 0 || s.pos > m.pos || !s.rings) return 0;  // the slot holds the pages below its own position only
  model::KvSpill::Meta meta;
  meta.key = m.spill.next_key();
  meta.kind = model::KvSpill::kSnapshot;
  meta.slot = 0;
  meta.pos = s.pos;
  meta.aux[0] = static_cast<int64_t>(m.ring_elems);
  meta.aux[1] = static_cast<int64_t>(m.draft_ring_bytes());
  meta.aux[2] = m.cfg.n_global;
  meta.aux[3] = static_cast<int64_t>(m.global_bytes(s.pos));
  model::KvSpill::Out out;
  if (!out.open(m.spill, meta, nullptr)) return 0;
  sycl::queue &q = m.fab.compute(static_cast<size_t>(m.card));
  q.wait_and_throw();
  bool ok = m.spill_put(q, out, s.rings, m.ring_elems * sizeof(bf16));
  if (ok && m.df) ok = m.spill_put(q, out, s.draft, m.draft_ring_bytes());
  const size_t gb = m.global_bytes(s.pos);
  for (int l = 0; ok && l < m.cfg.layers; ++l) {
    if (m.ring_pages_[static_cast<size_t>(l)]) continue;  // a sliding layer: its ring is in the snapshot
    ok = m.spill_put(q, out, m.kv_k[static_cast<size_t>(l)], gb) && m.spill_put(q, out, m.kv_v[static_cast<size_t>(l)], gb);
  }
  std::string e;
  if (!ok || !out.finish(&e)) return 0;  // (Out's destructor removes the .tmp)
  return meta.key;
}

// The record's state onto the slot: the rings and the drafter's go live, the full-context pages back below the
// position. A record that fails (gone, another layout, a bad CRC) leaves the slot as begin() does: the engine then
// reads the prompt from token 0, which rewrites whatever part of the record landed.
bool EngineModel::snap_restore_disk(int slot, uint64_t key) {
  Impl &m = *impl_;
  if (slot != 0 || !m.spill.is_open()) return false;
  model::KvSpill::In in;
  model::KvSpill::Meta meta;
  std::string e;
  if (!in.open(m.spill, key, &meta, &e)) return false;
  if (meta.kind != model::KvSpill::kSnapshot || meta.pos <= 0 || meta.pos > m.max_ctx || meta.aux[0] != static_cast<int64_t>(m.ring_elems) ||
      meta.aux[1] != static_cast<int64_t>(m.draft_ring_bytes()) || meta.aux[2] != m.cfg.n_global || meta.aux[3] != static_cast<int64_t>(m.global_bytes(meta.pos)))
    return false;
  sycl::queue &q = m.fab.compute(static_cast<size_t>(m.card));
  q.wait_and_throw();
  bool ok = true;
  for (int l = 0; ok && l < m.cfg.layers; ++l) {  // copy_rings' order
    const size_t n = static_cast<size_t>(m.ring_pages_[static_cast<size_t>(l)]) * 64 * m.cfg.kv_heads * m.cfg.head_dim * sizeof(bf16);
    if (!n) continue;
    ok = m.spill_get(q, in, m.kv_k[static_cast<size_t>(l)], n) && m.spill_get(q, in, m.kv_v[static_cast<size_t>(l)], n);
  }
  if (ok && m.df) {
    std::vector<char> rings(m.draft_ring_bytes());
    ok = in.read(rings.data(), rings.size()) == rings.size();
    if (ok) {
      m.df->settle(0, 0);
      m.df->ring_copy(0, q, 0, rings.data(), false);
      q.wait_and_throw();
    }
  }
  const size_t gb = m.global_bytes(meta.pos);
  for (int l = 0; ok && l < m.cfg.layers; ++l) {
    if (m.ring_pages_[static_cast<size_t>(l)]) continue;
    ok = m.spill_get(q, in, m.kv_k[static_cast<size_t>(l)], gb) && m.spill_get(q, in, m.kv_v[static_cast<size_t>(l)], gb);
  }
  if (ok) ok = in.finish(&e);  // the CRC over the whole record
  m.vrows = 0;
  m.last_pick = -1;
  if (!ok) {
    m.pos = 0;
    if (m.df) m.df->settle(0, 0);
    return false;
  }
  m.pos = meta.pos;
  return true;
}

void EngineModel::set_vision(arch::VisionStore *store) { impl_->vis = store; }

void EngineModel::begin(int slot) {
  if (slot != 0) fail("slot " + std::to_string(slot) + " (one slot)");
  impl_->prof_print();
  impl_->pos = 0;
  impl_->vrows = 0;
  impl_->last_pick = -1;
  if (impl_->df) impl_->df->settle(0, 0);
}

void EngineModel::prefill(int slot, const int32_t *tokens, int n, int32_t next) {
  (void)next;
  if (slot != 0) fail("slot " + std::to_string(slot) + " (one slot)");
  if (n < 1 || n > impl_->rows_max) fail("prefill rows " + std::to_string(n) + " outside 1.." + std::to_string(impl_->rows_max));
  Impl &m = *impl_;
  const int32_t V = static_cast<int32_t>(m.cfg.vocab);
  bool image = false;
  for (int i = 0; i < n; ++i) {
    if (tokens[i] < 0 || (tokens[i] >= V && !m.vis)) fail("token id out of range: " + std::to_string(tokens[i]));
    image = image || tokens[i] >= V;
  }
  check_context(impl_->pos, n, impl_->max_ctx);
  impl_->vrows = 0;
  if (image) {  // the store encodes the images these ids name (once each) and answers vocab + its row per id
    m.ids_h.resize(static_cast<size_t>(n)), m.vid_h.resize(static_cast<size_t>(n));
    m.vis->prepare(tokens, n, m.ids_h.data());
    for (int i = 0; i < n; ++i) {
      const int32_t t = m.ids_h[static_cast<size_t>(i)];
      m.vid_h[static_cast<size_t>(i)] = t >= V ? t - V : -1;
      if (t >= V) m.ids_h[static_cast<size_t>(i)] = 0;  // the embedding read of that row is overwritten
    }
    m.has_image = true;
    impl_->run(m.ids_h.data(), n);
    m.has_image = false;
  } else {
    impl_->run(tokens, n);
  }
  if (impl_->df) {  // every row of the call into the drafter's context
    impl_->df->prefill_ctx(n, impl_->pos, 0, {arch::DFlash::Lend{impl_->lend_t, impl_->lend_tn, impl_->lend_part, impl_->lend_ykv, nullptr}}, impl_->pf_parity);
    impl_->pf_parity ^= 1;
  }
  impl_->pos += n;
}

int32_t EngineModel::prefill_pick() { return impl_->last_pick; }
void EngineModel::prefill_logits(std::vector<float> &row) {
  impl_->fetch_logits();
  row.assign(impl_->row_host.begin(), impl_->row_host.begin() + static_cast<std::ptrdiff_t>(impl_->cfg.vocab));
}

void EngineModel::step(const std::vector<int> &slots, const int32_t *tokens) {
  if (slots.size() != 1 || slots[0] != 0) fail("step: one row on slot 0 (this model serves one slot, one row per step)");
  if (tokens[0] < 0 || tokens[0] >= impl_->cfg.vocab) fail("token id out of range: " + std::to_string(tokens[0]));
  check_context(impl_->pos, 1, impl_->max_ctx);
  impl_->vrows = 0;
  impl_->run(tokens, 1, true);
  if (impl_->df) impl_->df->pass({arch::DFlash::Seg{0, impl_->pos, impl_->pos + 1, 0}}, 1, 0);  // the row into the drafter's context
  impl_->pos += 1;
}

void EngineModel::picks(int rows, int32_t *out) {
  if (rows < 1 || rows > impl_->lrows) fail("picks: " + std::to_string(rows) + " rows of " + std::to_string(impl_->lrows));
  std::copy_n(impl_->picks_h.begin(), rows, out);
}
void EngineModel::logits(int rows, std::vector<float> &out) {
  if (rows < 1 || rows > impl_->lrows) fail("logits: " + std::to_string(rows) + " rows of " + std::to_string(impl_->lrows));
  impl_->fetch_logits();
  out.assign(impl_->row_host.begin(), impl_->row_host.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(rows) * static_cast<size_t>(impl_->cfg.vocab)));
}

}  // namespace xenithium::arch::muse
