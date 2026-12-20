// Xenithium · muse arch: the engine's B70 runtime for Muse-Glimmer-1.5-30B (one card or two).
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
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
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
#include "xenithium/kernels/rows.hpp"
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

  // One card, or two: the layers below `split` on side 0 (with the embedding and the image rows), the rest on side 1
  // (with the head and the drafter). Each side is a one-card fabric with its own store and scratch; a call's rows
  // cross once, through host memory (no peer copies). A prompt call returns when side 0 is done with it and side 1
  // reads it on a worker thread, so side 0 reads the next call's rows meanwhile.
  struct Side {
    Fabric *fab = nullptr;
    std::unique_ptr<load::DenseStore> dense;
    bf16 *res = nullptr, *xn = nullptr, *q_b = nullptr, *attn_b = nullptr, *ffn_b = nullptr;
    float *q_f = nullptr, *k_f = nullptr, *v_f = nullptr, *gate_f = nullptr, *o_f = nullptr, *gu_f = nullptr;
    float *inv_freq = nullptr;
    int32_t *page_table = nullptr, *pos_word_d = nullptr;
    int32_t *tree_rec_d = nullptr;  // a tree verify's record (its kSegTree words)
    bf16 *tap_d = nullptr;   // side 1: a side-0 feature row block on its way to the drafter
    float *o2_f = nullptr;   // the split MLP: the other card's partial sum
    bf16 *w16 = nullptr;     // a bf16 wire's rows on this card (the partial sum, either direction)
    bf16 *x_h = nullptr;     // pinned host: this side's MLP input on its way to the other card
    float *o_h = nullptr;    // pinned host: this side's partial sum on its way back
    size_t ring_elems = 0;   // its sliding layers' rings (K and V)
    sycl::queue &q() const { return fab->compute(0); }
  };
  Side sides[2];
  int nsides = 1, split = 0;  // layers [0, split) on side 0
  int tp_far = 0, tp_own = 0; // the split MLP's hidden columns on the other card / the layer's own (0 = off)
  int side_of(int l) const { return l < split ? 0 : 1; }
  Side &last() { return sides[nsides - 1]; }
  // host staging of a call's rows between the sides, two sets (a prompt call's set is read while the next is written)
  bf16 *hand_h[2] = {nullptr, nullptr};
  std::vector<bf16 *> tap_h[2];  // per side-0 feature layer, in layer order
  int pf_set = 0;

  // The worker of side 1's part of a prompt call (and of a snapshot's side-1 copies): jobs run in order, one at a time.
  struct Worker {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::function<void()>> jobs;
    bool busy = false, stop = false;
    std::exception_ptr err;
    void start() {
      th = std::thread([this] {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
          cv.wait(lk, [this] { return stop || !jobs.empty(); });
          if (jobs.empty()) return;
          auto f = std::move(jobs.front());
          jobs.pop_front();
          busy = true;
          lk.unlock();
          try {
            f();
          } catch (...) {
            lk.lock();
            if (!err) err = std::current_exception();
            lk.unlock();
          }
          lk.lock();
          busy = false;
          cv.notify_all();
        }
      });
    }
    void post(std::function<void()> f) {
      {
        std::lock_guard<std::mutex> lk(mu);
        jobs.push_back(std::move(f));
      }
      cv.notify_all();
    }
    // until every posted job has run; a job's error is thrown here once
    void wait() {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [this] { return jobs.empty() && !busy; });
      if (err) {
        auto e = err;
        err = nullptr;
        std::rethrow_exception(e);
      }
    }
    ~Worker() {
      if (!th.joinable()) return;
      {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
      }
      cv.notify_all();
      th.join();
    }
  };
  std::unique_ptr<Worker> worker;
  bool pf_open = false;  // prompt calls since the last sync (the profile's clock)
  // Every entry but a prompt call and a snapshot's save / free waits for side 1 first.
  void sync() {
    if (worker) worker->wait();
    if (pf_open) {
      p_pf += ms_since(pf_t0);
      pf_open = false;
    }
  }

  model::Checkpoint ck;
  W4E embed, embed_d, head;  // embed_d: the embedding on the drafter's side
  struct LayerW {
    W4E q, k, v, gate, o, mlp_gu, mlp_down;
    W4E tg[2], tu[2], td[2];  // the split MLP: [0] the layer's own card's part (gate rows, up rows, down columns), [1] the other's
    const bf16 *in_norm = nullptr, *post_attn = nullptr, *pre_ffn = nullptr, *post_ffn = nullptr;
  };
  std::vector<LayerW> layers;
  const bf16 *final_norm = nullptr;

  std::vector<bf16 *> kv_k, kv_v;
  std::vector<int> ring_pages_, kv_pages_;
  int max_pages = 0;

  float *logits_d = nullptr;  // the last side
  int32_t *ids_d = nullptr;   // side 0
  // image input: the store, and per row of a call the store row it reads in place of an embedding (-1 = a token)
  arch::VisionStore *vis = nullptr;
  int32_t *vid_d = nullptr;
  std::vector<int32_t> ids_h, vid_h;
  bool has_image = false;
  std::vector<float> row_host;
  // Slots: each a sequence with its own KV (every layer's pages or ring), position and drafter context. A step's rows
  // are the slots' segments one after the other: the projections and the MLPs run on all of them at once (the weights
  // are read once for up to 8 rows), the KV writes and the attention per segment.
  int nslots = 1;
  int step_rows = 8, wide_from = 4;  // the largest step's rows; from wide_from sequences on each has seg_rows rows
  std::vector<int64_t> posv;     // per slot
  std::vector<char> vpend;       // per slot: rows of a verify sit above its position
  struct RSeg {
    int slot = 0, rows = 1;
    int64_t p0 = 0;
  };
  std::vector<RSeg> vsegs;       // the pending verify's segments
  int32_t last_pick = -1;

  // Prefix-cache snapshots: the sliding layers' rings (K then V per layer) at pos; pos 0 = free. The buffers are
  // allocated on first use and kept.
  struct Snap {
    int slot = 0;
    int64_t pos = 0;
    bf16 *rings[2] = {nullptr, nullptr};  // per side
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
  bf16 *&K(int l, int slot) { return kv_k[static_cast<size_t>(l) * static_cast<size_t>(nslots) + static_cast<size_t>(slot)]; }
  bf16 *&V(int l, int slot) { return kv_v[static_cast<size_t>(l) * static_cast<size_t>(nslots) + static_cast<size_t>(slot)]; }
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
  int lrows = 1;          // rows the last run left in row_host / picks
  int pf_parity = 0;
  // draft trees: the pending verify's tree word (0 = a chain), its record on its way to the cards, the last drafts' parents
  uint64_t tree_w = 0;
  int32_t tree_rec_h[kernels::kSegRec] = {};
  std::vector<std::vector<int>> draft_par;  // per slot
  std::vector<int32_t> picks_h;
  uint64_t *keys_d = nullptr;  // [seg_rows][argmax_chunks(vocab)]
  std::vector<uint64_t> keys_h;
  bool logits_fresh = false;   // row_host holds the last run's rows
  bf16 *feat_wide = nullptr;  // a step of more rows than a drafter pass holds: its feature rows ([step_rows][F])
  bf16 *step_feat(int rows) { return rows > 32 ? feat_wide : df->step_features(0); }
  bf16 *lend_t = nullptr, *lend_tn = nullptr;
  float *lend_part = nullptr, *lend_ykv = nullptr;
  std::vector<Snap> snaps;
  size_t ring_elems = 0;

  // side sd's rings <-> buf. Waits unless told not to (a snapshot during a prompt read only submits on side 0).
  void copy_rings(int sd, int slot, bf16 *buf, bool save, bool wait = true) {
    sycl::queue &q = sides[sd].q();
    if (wait) q.wait_and_throw();
    size_t at = 0;
    for (int l = 0; l < cfg.layers; ++l) {
      if (side_of(l) != sd) continue;
      const size_t n = static_cast<size_t>(ring_pages_[static_cast<size_t>(l)]) * 64 * cfg.kv_heads * cfg.head_dim;
      if (!n) continue;
      for (bf16 *kv : {K(l, slot), V(l, slot)}) {
        if (save) q.memcpy(buf + at, kv, n * sizeof(bf16));
        else q.memcpy(kv, buf + at, n * sizeof(bf16));
        at += n;
      }
    }
    if (wait) q.wait_and_throw();
  }

  Impl(Fabric &f, const std::string &dir, const EngineOptions &o) : fab(f), opts(o), ck(model::Checkpoint::open(dir, false)) {
    model_dir = dir;
    cfg = Config::load(dir);
    sides[0].fab = &fab;
    nslots = std::clamp(opts.slots, 1, 8);
    posv.assign(static_cast<size_t>(nslots), 0);
    vpend.assign(static_cast<size_t>(nslots), 0);
    draft_par.resize(static_cast<size_t>(nslots));
    split = cfg.layers;
    if (opts.fab2) {
      nsides = 2;
      sides[1].fab = opts.fab2;
      split = opts.split > 0 ? opts.split : cfg.layers / 2;
      if (split < 1 || split >= cfg.layers) fail("the second card takes layers from 1.." + std::to_string(cfg.layers - 1) + " (split " + std::to_string(split) + ")");
      if (opts.tp_far > 0) {
        tp_far = opts.tp_far * 128;
        tp_own = cfg.intermediate - tp_far;
        if (tp_own < 128 || cfg.intermediate % 128) fail("the split MLP gives the other card 1.." + std::to_string(cfg.intermediate / 128 - 1) + " groups of 128 columns");
      }
    }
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
    step_rows = std::max({seg_rows, nslots, std::min(64, opts.step_rows > 0 ? opts.step_rows : seg_rows * nslots)});
    wide_from = std::max(2, opts.wide_from);
    kv_alloc();
    scratch_alloc();
    if (!opts.drafter_dir.empty()) drafter_load(dir);
    for (int l = 0; l < cfg.layers; ++l) {
      const size_t n = static_cast<size_t>(ring_pages_[static_cast<size_t>(l)]) * 64 * cfg.kv_heads * cfg.head_dim * 2;
      ring_elems += n;
      sides[side_of(l)].ring_elems += n;
    }
    if (nsides == 2) {
      const size_t bytes = static_cast<size_t>(rows_max) * static_cast<size_t>(cfg.hidden) * sizeof(bf16);
      for (int s = 0; s < 2; ++s) {
        hand_h[s] = static_cast<bf16 *>(sides[0].fab->alloc_host(bytes));
        if (df)
          for (int l = 0; l < split; ++l)
            if (feat_of[static_cast<size_t>(l)] >= 0) tap_h[s].push_back(static_cast<bf16 *>(sides[0].fab->alloc_host(bytes)));
      }
      worker = std::make_unique<Worker>();
      worker->start();
    }
    snaps.resize(static_cast<size_t>(std::max(0, opts.snapshots)));
    stats.kv_bytes = 0;
    for (size_t l = 0; l < kv_pages_.size(); ++l) stats.kv_bytes += static_cast<int64_t>(nslots) * kv_pages_[l] * 64 * cfg.kv_heads * cfg.head_dim * 2 * 2;
  }

  ~Impl() {
    if (worker) {
      try {
        worker->wait();
      } catch (...) {
      }
      worker.reset();
    }
  }
  template <class T>
  T *alloc(int sd, size_t n) {
    return static_cast<T *>(sides[sd].fab->alloc(0, std::max<size_t>(n * sizeof(T), 4096)));
  }
  W4E w4_of(int sd, const char *key) const {
    const auto &dt = sides[sd].dense->at(0, key);
    const load::W4Weights w = dt.w4();
    W4E e;
    e.w = w.w;
    e.scales = w.scales;
    e.zeros = w.zeros;
    e.n = w.n;
    e.k = w.k;
    return e;
  }
  const bf16 *raw_of(int sd, const char *key) const { return reinterpret_cast<const bf16 *>(sides[sd].dense->at(0, key).ptr); }

  void drafter_load(const std::string &dir) {
    arch::DFlashOptions dop;
    dop.dense_bytes = opts.drafter_dense_bytes;
    dop.threads = opts.threads;
    dop.slots = nslots;
    dop.rows = std::clamp(step_rows, 16, 32);  // (a pass's rows: the drafter's GEMMs hold 32)
    dop.prefill_rows = rows_max;
    dop.conf_cut = opts.drafter_cut;
    dop.wide = seg_rows >= 16 ? 1 : 0;
    dop.tree = std::clamp(opts.drafter_tree, 0, seg_rows - 1);
    dop.profile = prof >= 3;  // XEN_MUSE_PROFILE=3: the drafter's passes waited and timed per stage
    arch::DFlashTarget tg;
    tg.hidden = cfg.hidden, tg.layers = cfg.layers, tg.vocab = cfg.vocab;
    tg.eos = {cfg.eos_token_id};
    const int ds = nsides - 1;  // the head's side
    tg.lm.push_back(arch::lm_mat(sides[ds].dense->at(0, "lm_head")));
    // the block rows read the raw embedding rows (vLLM's drafter shares embed_tokens, not the target's embed_norm)
    tg.gather = [e = embed_d](sycl::queue &q, int, const int32_t *ids, int rows, bf16 *out) { return gpu::embed_rows(q, e, ids, rows, out); };
    df = std::make_unique<arch::DFlash>(*sides[ds].fab, opts.drafter_dir, dir, tg, max_ctx, dop);
    feat_of.assign(static_cast<size_t>(cfg.layers), -1);
    for (int l = 0; l < cfg.layers; ++l) feat_of[static_cast<size_t>(l)] = df->feature_of(l);
    const size_t R = static_cast<size_t>(rows_max), D = static_cast<size_t>(cfg.hidden);
    lend_t = alloc<bf16>(ds, R * D);
    lend_tn = alloc<bf16>(ds, R * D);
    lend_part = alloc<float>(ds, R * D);
    lend_ykv = alloc<float>(ds, R * 2 * static_cast<size_t>(df->config().kv_heads) * 128);
    if (nsides == 2) sides[1].tap_d = alloc<bf16>(1, R * D);
    if (step_rows > 32) feat_wide = alloc<bf16>(ds, static_cast<size_t>(step_rows) * static_cast<size_t>(df->feature_cols()));
  }

  void load() {
    const auto mc = model::ModelConfig::load(ck.dir());
    const auto arch = model::open_arch(mc);
    if (arch->id() != "muse") fail("the checkpoint is arch " + std::string(arch->id()) + ", not muse");
    const auto plan = arch->dense_plan(ck, model::DeployParams{});
    // a side's part of the plan: its layers; the embedding on side 0 (and on the drafter's), the head and the final
    // norm on the last
    const int ds = nsides - 1;
    for (int sd = 0; sd < nsides; ++sd) {
      std::vector<model::DenseSpec> part;
      for (const auto &sp : plan) {
        const std::string &key = sp.key.empty() ? sp.name : sp.key;
        const bool mine = sp.layer >= 0 ? side_of(sp.layer) == sd
                                        : key == "embed" ? (sd == 0 || (sd == ds && !opts.drafter_dir.empty())) : sd == ds;
        if (mine) part.push_back(sp);
        // the split MLP: this side's part of every layer's gate | up rows and down columns
        if (tp_far && sp.layer >= 0 && (key.ends_with(".mlp_gu") || key.ends_with(".mlp_down"))) {
          const bool own = side_of(sp.layer) == sd;
          const int64_t c0 = own ? 0 : tp_own, cn = own ? tp_own : tp_far;
          const std::string P = "l" + std::to_string(sp.layer) + ".";
          model::DenseSpec t = sp;
          t.append.clear();
          if (key.ends_with(".mlp_down")) {
            t.split = model::DenseSpec::Split::replicate;
            t.col_first = c0, t.col_count = cn;
            t.key = P + "td";
            part.push_back(t);
          } else {
            t.split = model::DenseSpec::Split::rows;
            t.row_ranges = {{c0, c0 + cn}};
            t.key = P + "tg";
            part.push_back(t);
            if (sp.append.size() != 1) fail("the split MLP expects [gate | up] as one appended matrix");
            t.name = sp.append[0];
            t.key = P + "tu";
            part.push_back(t);
          }
        }
      }
      sides[sd].dense = std::make_unique<load::DenseStore>(*sides[sd].fab);
      sides[sd].dense->load(ck, part, opts.threads);
    }
    embed = w4_of(0, "embed");
    embed_d = opts.drafter_dir.empty() ? embed : w4_of(ds, "embed");
    head = w4_of(ds, "lm_head");
    final_norm = raw_of(ds, "final_norm");
    layers.resize(static_cast<size_t>(cfg.layers));
    for (int l = 0; l < cfg.layers; ++l) {
      const std::string P = "l" + std::to_string(l) + ".";
      LayerW &w = layers[static_cast<size_t>(l)];
      const int sd = side_of(l);
      w.q = w4_of(sd, (P + "q").c_str());
      w.k = w4_of(sd, (P + "k").c_str());
      w.v = w4_of(sd, (P + "v").c_str());
      w.gate = w4_of(sd, (P + "gate").c_str());
      w.o = w4_of(sd, (P + "o").c_str());
      w.mlp_gu = w4_of(sd, (P + "mlp_gu").c_str());
      w.mlp_down = w4_of(sd, (P + "mlp_down").c_str());
      w.in_norm = raw_of(sd, (P + "in").c_str());
      w.post_attn = raw_of(sd, (P + "post_attn").c_str());
      w.pre_ffn = raw_of(sd, (P + "pre_ffn").c_str());
      w.post_ffn = raw_of(sd, (P + "post_ffn").c_str());
      if (tp_far)
        for (int f = 0; f < 2; ++f) {
          const int ts = f ? 1 - sd : sd;
          w.tg[f] = w4_of(ts, (P + "tg").c_str());
          w.tu[f] = w4_of(ts, (P + "tu").c_str());
          w.td[f] = w4_of(ts, (P + "td").c_str());
        }
    }
    std::vector<float> inv(static_cast<size_t>(cfg.head_dim / 2));
    for (int j = 0; j < cfg.head_dim / 2; ++j)
      inv[static_cast<size_t>(j)] = 1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * j) / static_cast<float>(cfg.head_dim));
    for (int sd = 0; sd < nsides; ++sd) {
      sides[sd].inv_freq = alloc<float>(sd, inv.size());
      sides[sd].q().memcpy(sides[sd].inv_freq, inv.data(), inv.size() * sizeof(float)).wait();
    }
  }

  // KV in the engine GQA page layout ([pages][kv_heads][64][head_dim] bf16): global layers hold every page of the
  // context, sliding layers a ring of ring_pages = (window + rows - 2)/64 + 2 pages.
  void kv_alloc() {
    const int64_t win = cfg.sliding_window;
    ring_pages_.assign(static_cast<size_t>(cfg.layers), 0);
    kv_pages_.assign(static_cast<size_t>(cfg.layers), 0);
    kv_k.resize(static_cast<size_t>(cfg.layers) * static_cast<size_t>(nslots));
    kv_v.resize(static_cast<size_t>(cfg.layers) * static_cast<size_t>(nslots));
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
      for (int sl = 0; sl < nslots; ++sl) {
        K(l, sl) = alloc<bf16>(side_of(l), n);
        V(l, sl) = alloc<bf16>(side_of(l), n);
      }
    }
    std::vector<int32_t> pt(static_cast<size_t>(max_pages));
    for (int i = 0; i < max_pages; ++i) pt[static_cast<size_t>(i)] = i;
    for (int sd = 0; sd < nsides; ++sd) {
      sides[sd].page_table = alloc<int32_t>(sd, static_cast<size_t>(max_pages));
      sides[sd].q().memcpy(sides[sd].page_table, pt.data(), pt.size() * sizeof(int32_t)).wait();
    }
  }
  void scratch_alloc() {
    const int D = cfg.hidden, QD = cfg.heads * cfg.head_dim, KVD = cfg.kv_heads * cfg.head_dim, I = cfg.intermediate, V = cfg.vocab;
    const size_t R = static_cast<size_t>(rows_max);
    for (int sd = 0; sd < nsides; ++sd) {
      Side &s = sides[sd];
      s.res = alloc<bf16>(sd, R * D);
      s.xn = alloc<bf16>(sd, R * D);
      s.q_b = alloc<bf16>(sd, R * QD);
      s.attn_b = alloc<bf16>(sd, R * QD);
      s.ffn_b = alloc<bf16>(sd, R * I);
      s.q_f = alloc<float>(sd, R * QD);
      s.k_f = alloc<float>(sd, R * KVD);
      s.v_f = alloc<float>(sd, R * KVD);
      s.gate_f = alloc<float>(sd, R * QD);
      s.o_f = alloc<float>(sd, R * D);
      s.gu_f = alloc<float>(sd, R * 2 * I);
      s.pos_word_d = alloc<int32_t>(sd, 8);  // [slot]
      s.tree_rec_d = alloc<int32_t>(sd, kernels::kSegRec);
      if (tp_far) {
        s.w16 = alloc<bf16>(sd, 64 * static_cast<size_t>(D));
        s.o2_f = alloc<float>(sd, 64 * static_cast<size_t>(D));
        s.x_h = static_cast<bf16 *>(s.fab->alloc_host(64 * static_cast<size_t>(D) * sizeof(bf16)));
        s.o_h = static_cast<float *>(s.fab->alloc_host(64 * static_cast<size_t>(D) * sizeof(float)));
      }
    }
    const int ls = nsides - 1;
    const size_t mr = static_cast<size_t>(step_rows);  // a step's rows
    logits_d = alloc<float>(ls, static_cast<size_t>(V) * mr);
    ids_d = alloc<int32_t>(0, R);
    vid_d = alloc<int32_t>(0, R);
    row_host.assign(static_cast<size_t>(V) * mr, 0.0f);
    picks_h.assign(mr, -1);
    keys_d = alloc<uint64_t>(ls, mr * static_cast<size_t>(gpu::argmax_chunks(V)));
    keys_h.assign(mr * static_cast<size_t>(gpu::argmax_chunks(V)), 0);
  }

  // XEN_MUSE_PROFILE: 1 = wall times of a run's parts that need no extra wait (submit, the cards, the host tail, the
  // drafter); 2 = also a wait after every stage, summed per stage (slower: the stages no longer overlap their
  // submission). Printed per request (begin) to stderr.
  int prof = std::getenv("XEN_MUSE_PROFILE") ? std::atoi(std::getenv("XEN_MUSE_PROFILE")) : 0;
  enum { kPNorm, kPQkvg, kPPrep, kPAttn, kPAttnG, kPGateO, kPMlpGu, kPSwiglu, kPDown, kPHead, kPStages };
  double p_stage[kPStages] = {}, p_submit = 0, p_cards = 0, p_tail = 0, p_draft = 0, p_pf = 0;
  std::chrono::steady_clock::time_point pf_t0;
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
    if (df && prof >= 3 && df->stage_passes() > 0) {
      std::fprintf(stderr, "muse profile drafter (ms per pass, %d passes):", df->stage_passes());
      for (int i = 0; i < arch::DFlash::kStages; ++i) std::fprintf(stderr, " %s %.2f", arch::DFlash::stage_names()[i], df->stage_ms()[i] / df->stage_passes());
      std::fprintf(stderr, "\n");
      df->clear_stages();
    }
    for (double &x : p_stage) x = 0;
    p_submit = p_cards = p_tail = p_draft = p_pf = 0;
    p_runs = p_rows = p_pf_rows = 0;
  }

  bool debug = std::getenv("XEN_MUSE_DEBUG") != nullptr;
  void tap(sycl::queue &q, const char *name, const void *p, size_t n, bool is_bf16) {
    if (!debug) return;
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

  void gemm(sycl::queue &q, const W4E &w, const bf16 *a, float *c, int rows) {
    if (rows <= 16)  // (9-16 rows: two launches of the decode GEMMs still beat the many-row GEMMs' fixed cost)
      kernels::w4a16_gemm_rows(q, rows, a, w.w, w.scales, c, w.n, w.k, 0);
    else
      kernels::w4a16_gemm_pf(q, rows, a, w.k, w.w, w.scales, c, w.n, w.n, w.k);
  }

  // A call's start on side 0: the rows' embeddings (image rows from the store) and layer 0's input norm. Submits only;
  // `tokens` and vid_h are read until the side's next wait.
  int32_t pos_h[2][8] = {};  // a side's position words ([slot]) on their way to the card
  void pos_words(int sd, const std::vector<RSeg> &segs) {
    for (const RSeg &g : segs) pos_h[sd][g.slot] = static_cast<int32_t>(g.p0);
    sides[sd].q().memcpy(sides[sd].pos_word_d, pos_h[sd], sizeof pos_h[sd]);
  }
  void front(const int32_t *tokens, int rows, const std::vector<RSeg> &segs) {
    const int64_t p0 = segs[0].p0;
    Side &s = sides[0];
    sycl::queue &q = s.q();
    const int D = cfg.hidden;
    // (no wait: the queue is in order and the call's own wait comes before `tokens` goes away)
    q.memcpy(ids_d, tokens, static_cast<size_t>(rows) * sizeof(int32_t));
    pos_words(0, segs);
    if (tree_w) q.memcpy(s.tree_rec_d, tree_rec_h, sizeof tree_rec_h);
    gpu::embed_norm(q, embed, ids_d, rows, cfg.rms_eps, s.res);
    if (has_image) {
      q.memcpy(vid_d, vid_h.data(), static_cast<size_t>(rows) * sizeof(int32_t));
      gpu::embed_overlay(q, vid_d, rows, D, vis->pool(0), s.res);
    }
    if (p0 == 0) tap(q, "embed", s.res, static_cast<size_t>(rows) * D, true);
    // xn = the layer's input norm of res: layer 0's here, every later one (and the final norm) in the launch that adds
    // the layer before's MLP to res (post_norm_add_norm: the two launches' bits in one)
    gpu::rmsnorm_rows(q, s.res, layers[0].in_norm, D, cfg.rms_eps, rows, s.xn, true);
  }

  // Two cards: side 0's rows of a call to host set `set` (the event of the copy: side 0 is done with the call when it
  // is), and side 1's start from that set: the residual, side 0's feature rows into the drafter's, the next layer's
  // input norm. The same bits as one card: the norm that the launch before would have fused runs here.
  sycl::event cross(int rows, int set) {
    return sides[0].q().memcpy(hand_h[set], sides[0].res, static_cast<size_t>(rows) * static_cast<size_t>(cfg.hidden) * sizeof(bf16));
  }
  void back_begin(int rows, const std::vector<RSeg> &segs, int set, bool verifying) {
    Side &s = sides[1];
    sycl::queue &q = s.q();
    const int D = cfg.hidden;
    const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(D) * sizeof(bf16);
    pos_words(1, segs);
    if (tree_w) q.memcpy(s.tree_rec_d, tree_rec_h, sizeof tree_rec_h);
    q.memcpy(s.res, hand_h[set], bytes);
    if (df) {
      size_t j = 0;
      for (int l = 0; l < split; ++l) {
        if (feat_of[static_cast<size_t>(l)] < 0) continue;
        q.memcpy(s.tap_d, tap_h[set][j++], bytes);  // (in order: the capture below reads it before the next copy lands)
        df->capture(0, q, feat_of[static_cast<size_t>(l)], s.tap_d, rows, verifying ? step_feat(rows) : df->prefill_features(0));
      }
    }
    gpu::rmsnorm_rows(q, s.res, layers[static_cast<size_t>(split)].in_norm, D, cfg.rms_eps, rows, s.xn, true);
  }

  // Layers [l0, l1) of a call on their side sd, rows at positions p0 .. p0 + rows - 1. Submits only (but the profile's
  // stage waits). A drafter's feature rows go to the drafter (its side) or to host set `set` (side 0 of two).
  void run_layers(int sd, int l0, int l1, int rows, const std::vector<RSeg> &segs, bool verifying, bool pv, clk::time_point &ts, int set) {
    const int64_t p0 = segs[0].p0;
    Side &s = sides[sd];
    sycl::queue &q = s.q();
    const int D = cfg.hidden, H = cfg.heads, KVH = cfg.kv_heads, HD = cfg.head_dim, I = cfg.intermediate;
    const int QD = H * HD;
    size_t tapj = 0;
    for (int l = l0; l < l1; ++l) {
      LayerW &w = layers[static_cast<size_t>(l)];
      const bool local = cfg.local[static_cast<size_t>(l)] != 0;
      const int ring = ring_pages_[static_cast<size_t>(l)];
      if (pv) stage(q, kPNorm, ts);
      gemm(q, w.q, s.xn, s.q_f, rows);
      gemm(q, w.k, s.xn, s.k_f, rows);
      gemm(q, w.v, s.xn, s.v_f, rows);
      gemm(q, w.gate, s.xn, s.gate_f, rows);
      if (p0 == 0 && l == 0) {
        tap(q, "xn", s.xn, static_cast<size_t>(rows) * D, true);
        tap(q, "q_f", s.q_f, static_cast<size_t>(rows) * QD, false);
        tap(q, "gate_f", s.gate_f, static_cast<size_t>(rows) * QD, false);
      }
      if (pv) stage(q, kPQkvg, ts);
      const int KD = KVH * HD;
      for (int r0 = 0; const RSeg &g : segs) {  // each segment's rows into its slot's KV
        gpu::qk_prep(q, s.q_f + static_cast<size_t>(r0) * QD, s.k_f + static_cast<size_t>(r0) * KD, s.v_f + static_cast<size_t>(r0) * KD,
                     s.q_b + static_cast<size_t>(r0) * QD, K(l, g.slot), V(l, g.slot), g.rows, g.p0, s.inv_freq, H, KVH, HD, cfg.qk_scale, cfg.rms_eps, local, ring,
                     verifying ? tree_w : 0);
        r0 += g.rows;
      }
      if (pv) stage(q, kPPrep, ts);
      for (int r0 = 0; const RSeg &g : segs) {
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
        gc.k = reinterpret_cast<uint8_t *>(K(l, g.slot));
        gc.v = reinterpret_cast<uint8_t *>(V(l, g.slot));
        gc.pages = s.page_table;
        gc.max_tokens = static_cast<int>(max_ctx);
        gc.slot_pages = 0;
        gc.ring_pages = ring;
        kernels::gqa_attn_fa_muse(q, as, g.rows, gc, s.pos_word_d + g.slot, reinterpret_cast<const kernels::gqa_bf16 *>(s.q_b + static_cast<size_t>(r0) * QD),
                                  reinterpret_cast<kernels::gqa_bf16 *>(s.attn_b + static_cast<size_t>(r0) * QD), local, verifying && tree_w ? s.tree_rec_d : nullptr);
        r0 += g.rows;
      }
      if (p0 == 0 && l == 0) {
        tap(q, "q_b", s.q_b, static_cast<size_t>(rows) * QD, true);
        tap(q, "attn_b", s.attn_b, static_cast<size_t>(rows) * QD, true);
      }
      if (pv) stage(q, local ? kPAttn : kPAttnG, ts);
      gpu::gate_apply(q, s.attn_b, s.gate_f, rows * QD);
      if (p0 == 0 && l == 0) tap(q, "gated", s.attn_b, static_cast<size_t>(rows) * QD, true);
      gemm(q, w.o, s.attn_b, s.o_f, rows);
      if (p0 == 0 && l == 0) tap(q, "o_f", s.o_f, static_cast<size_t>(rows) * D, false);
      if (pv) stage(q, kPGateO, ts);
      gpu::post_norm_add_norm(q, s.o_f, s.res, w.post_attn, D, cfg.post_norm_eps, rows, w.pre_ffn, cfg.rms_eps, s.xn, true);
      if (p0 == 0 && l == 0) tap(q, "res_post", s.res, static_cast<size_t>(rows) * D, true);
      if (pv) stage(q, kPNorm, ts);
      if (tp_far && verifying && rows <= 16) {  // (a wider step's rows cost more to cross than the split saves)
        // The MLP on both cards: this one on the first tp_own hidden columns, the other on the rest. Its input crosses
        // (host) while this card starts; the other's partial sum comes back and is added before the norm.
        Side &o = sides[1 - sd];
        sycl::queue &oq = o.q();
        const size_t xb = static_cast<size_t>(rows) * D * sizeof(bf16), ob = static_cast<size_t>(rows) * D * sizeof(float);
        sycl::event ex = q.memcpy(s.x_h, s.xn, xb);
        gemm(q, w.tg[0], s.xn, s.gu_f, rows);
        gemm(q, w.tu[0], s.xn, s.gu_f + static_cast<size_t>(rows) * tp_own, rows);
        gpu::swiglu2(q, s.gu_f, s.gu_f + static_cast<size_t>(rows) * tp_own, tp_own, rows, s.ffn_b);
        gemm(q, w.td[0], s.ffn_b, s.o_f, rows);
        ex.wait();
        oq.memcpy(o.xn, s.x_h, xb);
        gemm(oq, w.tg[1], o.xn, o.gu_f, rows);
        gemm(oq, w.tu[1], o.xn, o.gu_f + static_cast<size_t>(rows) * tp_far, rows);
        gpu::swiglu2(oq, o.gu_f, o.gu_f + static_cast<size_t>(rows) * tp_far, tp_far, rows, o.ffn_b);
        gemm(oq, w.td[1], o.ffn_b, o.o_f, rows);
        if (opts.tp_wire16) {
          gpu::to_bf16(oq, o.o_f, o.w16, rows * D);
          oq.memcpy(o.o_h, o.w16, xb).wait();
          q.memcpy(s.w16, o.o_h, xb);
          gpu::add_part16(q, s.o_f, s.w16, rows * D);
        } else {
          oq.memcpy(o.o_h, o.o_f, ob).wait();
          q.memcpy(s.o2_f, o.o_h, ob);
          gpu::add_part(q, s.o_f, s.o2_f, rows * D);
        }
        if (pv) stage(q, kPDown, ts);
      } else {
      gemm(q, w.mlp_gu, s.xn, s.gu_f, rows);
      if (pv) stage(q, kPMlpGu, ts);
      gpu::swiglu(q, s.gu_f, I, rows, s.ffn_b);
      if (pv) stage(q, kPSwiglu, ts);
      gemm(q, w.mlp_down, s.ffn_b, s.o_f, rows);
      if (pv) stage(q, kPDown, ts);
      }
      {
        const bool last = l + 1 == cfg.layers;
        if (!last && l + 1 == l1)  // the next layer is the other side's: its input norm runs there (back_begin)
          gpu::post_norm_add(q, s.o_f, s.res, w.post_ffn, D, cfg.post_norm_eps, rows);
        else
          gpu::post_norm_add_norm(q, s.o_f, s.res, w.post_ffn, D, cfg.post_norm_eps, rows, last ? final_norm : layers[static_cast<size_t>(l) + 1].in_norm,
                                  cfg.rms_eps, s.xn, !last);
      }
      if (df && feat_of[static_cast<size_t>(l)] >= 0) {
        if (sd == nsides - 1)
          df->capture(0, q, feat_of[static_cast<size_t>(l)], s.res, rows, verifying ? step_feat(rows) : df->prefill_features(0));
        else
          q.memcpy(tap_h[set][tapj++], s.res, static_cast<size_t>(rows) * static_cast<size_t>(D) * sizeof(bf16));
      }
    }
  }

  // A call's end on the last side: the head on its last row (a verify: every row), the picks. Waits.
  void tail(int rows, bool verifying, clk::time_point t_run, clk::time_point &ts, bool pv, bool count_pf) {
    Side &s = last();
    sycl::queue &q = s.q();
    const int D = cfg.hidden, V = cfg.vocab;
    if (pv) stage(q, kPNorm, ts);
    lrows = verifying ? rows : 1;
    gemm(q, head, s.xn + static_cast<size_t>(rows - lrows) * D, logits_d, lrows);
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
      else if (count_pf) p_pf_rows += rows, p_pf += ms_since(t_run);
    }
  }

  // rows tokens at positions pos .. pos + rows - 1, start to end (one card; on two, a verify or a step). A prompt call
  // (verifying false) leaves the picks of the last token and, with a drafter, prefill_features; a verify every row's and
  // step_features.
  void run(const int32_t *tokens, int rows, const std::vector<RSeg> &segs, bool verifying = false) {
    const auto t_run = clk::now();
    auto ts = t_run;
    const bool pv = prof >= 2 && verifying;
    front(tokens, rows, segs);
    run_layers(0, 0, split, rows, segs, verifying, pv, ts, 0);
    if (nsides == 2) {
      cross(rows, 0).wait();
      back_begin(rows, segs, 0, verifying);
      run_layers(1, split, cfg.layers, rows, segs, verifying, pv, ts, 0);
    }
    tail(rows, verifying, t_run, ts, pv, true);
  }

  // A prompt call on two cards: side 0 reads the rows and the call returns; side 1 reads them on the worker (after the
  // call before), with the drafter's context. sync() before anything reads what side 1 leaves.
  void prefill_two(int slot, const int32_t *tokens, int rows) {
    if (!pf_open) pf_open = true, pf_t0 = clk::now();
    const int set = pf_set;
    pf_set ^= 1;
    const int64_t p0 = posv[static_cast<size_t>(slot)];
    const std::vector<RSeg> segs{RSeg{slot, rows, p0}};
    auto ts = clk::now();
    front(tokens, rows, segs);
    run_layers(0, 0, split, rows, segs, false, false, ts, set);
    cross(rows, set).wait();  // side 0 is done: `tokens` may go
    worker->wait();           // side 1 is done with the call before (its host set is this call's next one)
    worker->post([this, rows, p0, set, slot, segs] {
      const auto t_run = clk::now();
      auto ts2 = t_run;
      back_begin(rows, segs, set, false);
      run_layers(1, split, cfg.layers, rows, segs, false, false, ts2, set);
      tail(rows, false, t_run, ts2, false, false);
      if (df) {  // every row of the call into the drafter's context
        df->prefill_ctx(rows, p0, slot, {arch::DFlash::Lend{lend_t, lend_tn, lend_part, lend_ykv, nullptr}}, pf_parity);
        pf_parity ^= 1;
      }
    });
    p_pf_rows += rows;
  }

  // row_host = the last run's logits rows (lrows of them), copied once per run and only when asked for.
  void fetch_logits() {
    if (logits_fresh) return;
    last().q().memcpy(row_host.data(), logits_d, static_cast<size_t>(cfg.vocab) * static_cast<size_t>(lrows) * sizeof(float)).wait();
    logits_fresh = true;
  }

  // The drafter after rows were kept: `ctx` of the last verify's rows (at p0 ..) into its context, then a block of
  // up to `depth` drafts after `anchor` at position pos.
  std::vector<int32_t> draft(int slot, int64_t p0, int ctx, int32_t anchor, int depth) {
    const int64_t pos = posv[static_cast<size_t>(slot)];
    std::vector<int> &par = draft_par[static_cast<size_t>(slot)];
    par.clear();
    int block = depth > 0 ? std::min(depth, df->max_depth()) + 1 : 0;
    if (block > 0) block = static_cast<int>(std::min<int64_t>(block, max_ctx - pos));
    if (block < 2) block = 0;
    if (ctx == 0 && block == 0) return {};
    auto d = df->pass({arch::DFlash::Seg{slot, p0, pos, anchor}}, ctx, block)[0];
    p_draft += df->draft_ms();
    if (static_cast<int>(d.size()) > depth) d.resize(static_cast<size_t>(std::max(0, depth)));
    // a tree pass: the rows' parents (any prefix of the drafts is a tree); a chain keeps none
    const auto &t = df->tree_parents(0);
    bool chain = true;
    for (size_t r = 1; r <= d.size() && r < t.size(); ++r) chain &= t[r] == static_cast<int>(r) - 1;
    if (!d.empty() && t.size() >= d.size() + 1 && !chain) par.assign(t.begin(), t.begin() + static_cast<std::ptrdiff_t>(d.size() + 1));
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
int64_t EngineModel::position() const { return impl_->posv[0]; }
int EngineModel::slots() const { return impl_->nslots; }

int64_t EngineModel::snapshot_bytes(const Config &c, int prefill_chunk) {
  const int rows = std::max(1, std::min(512, prefill_chunk));
  const int64_t ring_pages = (c.sliding_window + rows - 2) / 64 + 2;  // kv_alloc's
  return int64_t{c.n_local} * 2 * ring_pages * 64 * c.kv_heads * c.head_dim * static_cast<int64_t>(sizeof(bf16));
}
// One slot's KV: the full-context layers' pages for `context` tokens and the sliding layers' rings.
int64_t EngineModel::slot_kv_bytes(const Config &c, int64_t context, int prefill_chunk) {
  const int64_t pages = (std::max<int64_t>(2, context) + 63) / 64 + 1;
  return int64_t{c.n_global} * 2 * pages * 64 * c.kv_heads * c.head_dim * static_cast<int64_t>(sizeof(bf16)) + snapshot_bytes(c, prefill_chunk);
}

int EngineModel::snap_capacity() const { return static_cast<int>(impl_->snaps.size()); }
bool EngineModel::snap_live(int slot) const {
  return slot >= 0 && slot < impl_->nslots && snap_capacity() > 0 && impl_->posv[static_cast<size_t>(slot)] > 0 && !impl_->vpend[static_cast<size_t>(slot)];
}
int EngineModel::cards() const { return impl_->nsides; }
// (trees: a lone sequence's verify only; a step of several verifies chains)
bool EngineModel::verifies_trees(std::span<const int> slots, std::span<const int>) const { return impl_->df && impl_->opts.drafter_tree > 0 && slots.size() == 1; }
std::vector<int> EngineModel::draft_parents(int slot) const {
  return slot >= 0 && slot < impl_->nslots ? impl_->draft_par[static_cast<size_t>(slot)] : std::vector<int>{};
}
int EngineModel::split_layer() const { return impl_->split; }
int64_t EngineModel::drafter_snapshot_bytes() const { return impl_->df ? static_cast<int64_t>(impl_->df->ring_slot_bytes(0)) : 0; }
size_t EngineModel::drafter_bytes() const { return impl_->df ? impl_->df->card_bytes(0) : 0; }
int EngineModel::max_rows() const { return impl_->step_rows; }
int EngineModel::seg_rows_max() const { return std::min(impl_->step_rows, std::max(impl_->seg_rows, 1)); }
int EngineModel::step_rows_at(int sequences) const {
  if (sequences < impl_->wide_from) return std::max(impl_->seg_rows, sequences);
  return std::min(impl_->step_rows, std::max(1, sequences) * impl_->seg_rows);
}
int64_t EngineModel::kv_fill_tokens() const {
  int64_t n = 0;
  for (int64_t p : impl_->posv) n += p;
  return n;
}
// A step's rows are shared: the weights are read once for up to seg_rows rows, so n sequences get seg_rows / n each.
int EngineModel::draft_depth(int sequences) const {
  if (!impl_->df) return 0;
  return std::min({std::max(0, step_rows_at(sequences) / std::max(1, sequences) - 1), impl_->seg_rows - 1, impl_->df->max_depth()});
}

std::vector<int32_t> EngineModel::first_drafts(int slot, int32_t first, int depth, int) {
  if (slot < 0 || slot >= impl_->nslots || !impl_->df) return {};
  impl_->sync();
  return impl_->draft(slot, impl_->posv[static_cast<size_t>(slot)], 0, first, depth);  // the prompt's rows are in the context (prefill)
}

void EngineModel::verify(const std::vector<SpecSeg> &segs) {
  Impl &m = *impl_;
  if (segs.empty() || static_cast<int>(segs.size()) > m.nslots) fail("verify: 1.." + std::to_string(m.nslots) + " segments");
  const int R = segs[0].rows, total = R * static_cast<int>(segs.size());
  if (R < 1 || total > max_rows()) fail("verify: " + std::to_string(segs.size()) + " x " + std::to_string(R) + " rows of at most " + std::to_string(max_rows()));
  std::vector<Impl::RSeg> rs;
  m.ids_h.resize(static_cast<size_t>(total));
  for (size_t i = 0; i < segs.size(); ++i) {
    const SpecSeg &g = segs[i];
    if (g.slot < 0 || g.slot >= m.nslots || g.rows != R) fail("verify: a segment per slot, every one the same rows");
    for (const auto &o : rs)
      if (o.slot == g.slot) fail("verify: a slot twice");
    for (int r = 0; r < R; ++r) {
      if (g.tokens[r] < 0 || g.tokens[r] >= m.cfg.vocab) fail("token id out of range: " + std::to_string(g.tokens[r]));
      m.ids_h[i * static_cast<size_t>(R) + static_cast<size_t>(r)] = g.tokens[r];
    }
    check_context(m.posv[static_cast<size_t>(g.slot)], R, m.max_ctx);
    rs.push_back(Impl::RSeg{g.slot, R, m.posv[static_cast<size_t>(g.slot)]});
  }
  m.sync();
  m.tree_w = 0;
  if (const SpecSeg &g = segs[0]; g.parent) {
    if (segs.size() != 1 || g.parent[0] != -1 || R > kernels::kTreeRows) fail("verify: a tree is a lone segment of up to 16 rows, row 0 its root");
    bool chain = true;
    for (int r = 1; r < R; ++r) chain &= g.parent[r] == r - 1;
    if (!chain) {
      m.tree_w = kernels::tree_word(g.parent, R);
      std::fill(std::begin(m.tree_rec_h), std::end(m.tree_rec_h), 0);
      kernels::rec_word_set(m.tree_rec_h, kernels::kSegTree, kernels::kSegTreeHi, m.tree_w);
    }
  }
  m.run(m.ids_h.data(), total, rs, true);
  m.tree_w = 0;
  m.vsegs = rs;
  for (const auto &g : rs) m.vpend[static_cast<size_t>(g.slot)] = 1;
}

// Keeps each segment's first n rows (a tree's: its kept path). The rows past them stay in the KV above the position:
// nothing reads a row above its own position, and the tokens that land there later rewrite them (the rings hold the
// window + a prompt call).
std::vector<std::vector<int32_t>> EngineModel::accept(const std::vector<SpecAccept> &a) {
  Impl &m = *impl_;
  if (a.size() != m.vsegs.size() || a.empty()) fail("accept: the verify's segments");
  m.sync();
  const int ns = static_cast<int>(a.size()), R = m.vsegs[0].rows;
  std::vector<int64_t> p0(static_cast<size_t>(ns));
  bool staged = false;
  for (int i = 0; i < ns; ++i) {
    const SpecAccept &x = a[static_cast<size_t>(i)];
    const int slot = m.vsegs[static_cast<size_t>(i)].slot;
    if (!x.next || x.n < 1 || x.n > R) fail("accept: keeps 1.." + std::to_string(R) + " rows");
    p0[static_cast<size_t>(i)] = m.posv[static_cast<size_t>(slot)];
    if (x.path) {  // a tree's kept path (row 0 first): its K / V rows and its feature rows into path order
      const uint64_t pw = kernels::tree_path_word(x.path, x.n);
      if (pw) {
        if (ns != 1) fail("accept: a tree is a lone segment");
        for (int l = 0; l < m.cfg.layers; ++l)
          gpu::kv_move(m.sides[m.side_of(l)].q(), m.K(l, slot), m.V(l, slot), m.cfg.kv_heads, m.cfg.head_dim, m.ring_pages_[static_cast<size_t>(l)],
                       p0[0], x.n, pw);
        if (m.df) {
          int map[arch::DFlash::kRows];
          for (int j = 0; j < arch::DFlash::kRows; ++j) map[j] = j < x.n ? x.path[j] : j;
          m.df->save_step_features(R);
          m.df->stage_step_features(map, x.n);
          staged = true;
        }
      }
    }
    m.posv[static_cast<size_t>(slot)] += x.n;
    m.vpend[static_cast<size_t>(slot)] = 0;
  }
  std::vector<std::vector<int32_t>> out(static_cast<size_t>(ns));
  const std::vector<Impl::RSeg> segs = std::move(m.vsegs);
  m.vsegs.clear();
  if (!m.df) return out;
  if (ns == 1) {
    (void)staged;
    out[0] = m.draft(segs[0].slot, p0[0], a[0].n, a[0].next[a[0].n - 1], a[0].depth);
    return out;
  }
  // Several sequences: one pass. Every segment's R verify rows go to its context (rows past its kept ones lie above
  // its position: nothing reads them and its next verify rewrites them), then a block per segment.
  int dmax = 0;
  for (const auto &x : a) dmax = std::max(dmax, x.depth);
  int block = dmax > 0 ? std::min(dmax, m.df->max_depth()) + 1 : 0;
  block = std::min(block, std::max(m.seg_rows, 2));
  std::vector<arch::DFlash::Seg> ds;
  for (int i = 0; i < ns; ++i) {
    const int slot = segs[static_cast<size_t>(i)].slot;
    const int64_t pos = m.posv[static_cast<size_t>(slot)];
    if (block > 0) block = static_cast<int>(std::min<int64_t>(block, m.max_ctx - pos));
    ds.push_back(arch::DFlash::Seg{slot, p0[static_cast<size_t>(i)], pos, a[static_cast<size_t>(i)].next[a[static_cast<size_t>(i)].n - 1]});
    m.draft_par[static_cast<size_t>(slot)].clear();
  }
  if (block < 2) block = 0;
  // a pass holds 32 rows (context or block): the segments in groups, each group's context rows from its first one's
  const int per = std::max(1, std::min(m.step_rows, 32) / std::max(R, std::max(block, 1)));
  for (int i0 = 0; i0 < ns; i0 += per) {
    const int i1 = std::min(ns, i0 + per);
    const bool wide = ns * R > 32;  // the step's feature rows are in feat_wide: this group's into the drafter's
    if (wide)
      m.last().q().memcpy(m.df->step_features(0), m.feat_wide + static_cast<size_t>(i0) * R * static_cast<size_t>(m.df->feature_cols()),
                          static_cast<size_t>(i1 - i0) * R * static_cast<size_t>(m.df->feature_cols()) * sizeof(bf16));
    auto res = m.df->pass(std::vector<arch::DFlash::Seg>(ds.begin() + i0, ds.begin() + i1), R, block, wide ? 0 : i0 * R, ns);
    m.p_draft += m.df->draft_ms();
    for (int i = i0; i < i1; ++i) {
      auto &v = out[static_cast<size_t>(i)] = std::move(res[static_cast<size_t>(i - i0)]);
      if (static_cast<int>(v.size()) > a[static_cast<size_t>(i)].depth) v.resize(static_cast<size_t>(std::max(0, a[static_cast<size_t>(i)].depth)));
    }
  }
  return out;
}
void EngineModel::resume(int slot) {
  if (!snap_live(slot)) fail("resume: no live sequence");
  impl_->sync();
  if (impl_->df) impl_->df->settle(slot, impl_->posv[static_cast<size_t>(slot)]);
  impl_->vpend[static_cast<size_t>(slot)] = 0;
  impl_->last_pick = -1;
}
int EngineModel::snap_save(int slot) {
  Impl &m = *impl_;
  if (slot < 0 || slot >= m.nslots || m.posv[static_cast<size_t>(slot)] <= 0) fail("snap_save: no sequence on slot " + std::to_string(slot));
  for (size_t id = 0; id < m.snaps.size(); ++id) {
    Impl::Snap &s = m.snaps[id];
    if (s.pos) continue;
    const int ds = m.nsides - 1;
    for (int sd = 0; sd < m.nsides; ++sd)
      if (!s.rings[sd]) s.rings[sd] = m.alloc<bf16>(sd, m.sides[sd].ring_elems);
    if (m.df && !s.draft) s.draft = m.alloc<char>(ds, m.df->ring_slot_bytes(0));
    auto last_side = [&m, &s, ds, slot] {
      m.copy_rings(ds, slot, s.rings[ds], true);
      if (m.df) {
        m.df->settle(slot, std::numeric_limits<int64_t>::max());
        sycl::queue &q = m.sides[ds].q();
        m.df->ring_copy(0, q, slot, s.draft, true);
        q.wait_and_throw();
      }
    };
    if (m.nsides == 1) {
      last_side();
    } else {
      // In a prompt read side 0 is at this position now and side 1 gets there on the worker: side 0's copy is
      // submitted (in order before its next call), side 1's runs after its part of the call. The snapshot is whole
      // at the next sync(), which everything that reads one does first.
      m.copy_rings(0, slot, s.rings[0], true, false);
      m.worker->post(last_side);
    }
    s.slot = slot;
    s.pos = m.posv[static_cast<size_t>(slot)];
    return static_cast<int>(id);
  }
  return -1;
}
// The global layers' pages below the snapshot's position are the slot's own (nothing writes below a position), so
// only the rings come back. A snapshot past the slot's position is one of a sequence the slot no longer holds.
void EngineModel::snap_restore(int slot, int id) {
  Impl &m = *impl_;
  if (slot < 0 || slot >= m.nslots || id < 0 || id >= snap_capacity()) fail("snap_restore: slot " + std::to_string(slot) + " id " + std::to_string(id));
  const Impl::Snap &s = m.snaps[static_cast<size_t>(id)];
  if (s.slot != slot || s.pos <= 0 || s.pos > m.posv[static_cast<size_t>(slot)])
    fail("snap_restore: snapshot of slot " + std::to_string(s.slot) + " at " + std::to_string(s.pos) + ", slot " + std::to_string(slot) + " at " +
         std::to_string(m.posv[static_cast<size_t>(slot)]));
  m.sync();
  for (int sd = 0; sd < m.nsides; ++sd) m.copy_rings(sd, slot, s.rings[sd], false);
  if (m.df) {
    m.df->settle(slot, 0);
    sycl::queue &q = m.last().q();
    m.df->ring_copy(0, q, slot, s.draft, false);
    q.wait_and_throw();
  }
  m.posv[static_cast<size_t>(slot)] = s.pos;
  m.vpend[static_cast<size_t>(slot)] = 0;
  m.last_pick = -1;
}
void EngineModel::snap_free(int id) {
  if (id < 0 || id >= snap_capacity()) fail("snap_free: id " + std::to_string(id));
  impl_->snaps[static_cast<size_t>(id)].pos = 0;  // (no sync: a copy still on its way lands in a buffer the next save rewrites, in order)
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
  if (slot < 0 || slot >= m.nslots || !m.spill.is_open() || id < 0 || id >= snap_capacity()) return 0;
  const Impl::Snap &s = m.snaps[static_cast<size_t>(id)];
  if (s.slot != slot || s.pos <= 0 || s.pos > m.posv[static_cast<size_t>(slot)] || !s.rings[0]) return 0;  // the slot holds the pages below its own position only
  model::KvSpill::Meta meta;
  meta.key = m.spill.next_key();
  meta.kind = model::KvSpill::kSnapshot;
  meta.slot = slot;
  meta.pos = s.pos;
  meta.aux[0] = static_cast<int64_t>(m.ring_elems);
  meta.aux[1] = static_cast<int64_t>(m.draft_ring_bytes());
  meta.aux[2] = m.cfg.n_global;
  meta.aux[3] = static_cast<int64_t>(m.global_bytes(s.pos));
  model::KvSpill::Out out;
  if (!out.open(m.spill, meta, nullptr)) return 0;
  m.sync();
  for (int sd = 0; sd < m.nsides; ++sd) m.sides[sd].q().wait_and_throw();
  // the record's order is one card's: the rings in layer order (side 0's layers come first), the drafter's, the pages
  bool ok = true;
  for (int sd = 0; ok && sd < m.nsides; ++sd) ok = m.spill_put(m.sides[sd].q(), out, s.rings[sd], m.sides[sd].ring_elems * sizeof(bf16));
  if (ok && m.df) ok = m.spill_put(m.last().q(), out, s.draft, m.draft_ring_bytes());
  const size_t gb = m.global_bytes(s.pos);
  for (int l = 0; ok && l < m.cfg.layers; ++l) {
    if (m.ring_pages_[static_cast<size_t>(l)]) continue;  // a sliding layer: its ring is in the snapshot
    sycl::queue &q = m.sides[m.side_of(l)].q();
    ok = m.spill_put(q, out, m.K(l, slot), gb) && m.spill_put(q, out, m.V(l, slot), gb);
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
  if (slot < 0 || slot >= m.nslots || !m.spill.is_open()) return false;
  model::KvSpill::In in;
  model::KvSpill::Meta meta;
  std::string e;
  if (!in.open(m.spill, key, &meta, &e)) return false;
  if (meta.kind != model::KvSpill::kSnapshot || meta.pos <= 0 || meta.pos > m.max_ctx || meta.aux[0] != static_cast<int64_t>(m.ring_elems) ||
      meta.aux[1] != static_cast<int64_t>(m.draft_ring_bytes()) || meta.aux[2] != m.cfg.n_global || meta.aux[3] != static_cast<int64_t>(m.global_bytes(meta.pos)))
    return false;
  m.sync();
  for (int sd = 0; sd < m.nsides; ++sd) m.sides[sd].q().wait_and_throw();
  bool ok = true;
  for (int l = 0; ok && l < m.cfg.layers; ++l) {  // copy_rings' order
    const size_t n = static_cast<size_t>(m.ring_pages_[static_cast<size_t>(l)]) * 64 * m.cfg.kv_heads * m.cfg.head_dim * sizeof(bf16);
    if (!n) continue;
    sycl::queue &q = m.sides[m.side_of(l)].q();
    ok = m.spill_get(q, in, m.K(l, slot), n) && m.spill_get(q, in, m.V(l, slot), n);
  }
  if (ok && m.df) {
    std::vector<char> rings(m.draft_ring_bytes());
    ok = in.read(rings.data(), rings.size()) == rings.size();
    if (ok) {
      sycl::queue &q = m.last().q();
      m.df->settle(slot, 0);
      m.df->ring_copy(0, q, slot, rings.data(), false);
      q.wait_and_throw();
    }
  }
  const size_t gb = m.global_bytes(meta.pos);
  for (int l = 0; ok && l < m.cfg.layers; ++l) {
    if (m.ring_pages_[static_cast<size_t>(l)]) continue;
    sycl::queue &q = m.sides[m.side_of(l)].q();
    ok = m.spill_get(q, in, m.K(l, slot), gb) && m.spill_get(q, in, m.V(l, slot), gb);
  }
  if (ok) ok = in.finish(&e);  // the CRC over the whole record
  m.vpend[static_cast<size_t>(slot)] = 0;
  m.last_pick = -1;
  if (!ok) {
    m.posv[static_cast<size_t>(slot)] = 0;
    if (m.df) m.df->settle(slot, 0);
    return false;
  }
  m.posv[static_cast<size_t>(slot)] = meta.pos;
  return true;
}

void EngineModel::set_vision(arch::VisionStore *store) { impl_->vis = store; }

void EngineModel::begin(int slot) {
  if (slot < 0 || slot >= impl_->nslots) fail("slot " + std::to_string(slot) + " of " + std::to_string(impl_->nslots));
  impl_->sync();
  impl_->prof_print();
  impl_->posv[static_cast<size_t>(slot)] = 0;
  impl_->vpend[static_cast<size_t>(slot)] = 0;
  impl_->last_pick = -1;
  if (impl_->df) impl_->df->settle(slot, 0);
}

void EngineModel::prefill(int slot, const int32_t *tokens, int n, int32_t next) {
  (void)next;
  Impl &m = *impl_;
  if (slot < 0 || slot >= m.nslots) fail("slot " + std::to_string(slot) + " of " + std::to_string(m.nslots));
  if (n < 1 || n > m.rows_max) fail("prefill rows " + std::to_string(n) + " outside 1.." + std::to_string(m.rows_max));
  const int32_t V = static_cast<int32_t>(m.cfg.vocab);
  bool image = false;
  for (int i = 0; i < n; ++i) {
    if (tokens[i] < 0 || (tokens[i] >= V && !m.vis)) fail("token id out of range: " + std::to_string(tokens[i]));
    image = image || tokens[i] >= V;
  }
  int64_t &pos = m.posv[static_cast<size_t>(slot)];
  check_context(pos, n, m.max_ctx);
  m.vpend[static_cast<size_t>(slot)] = 0;
  const int32_t *ids = tokens;
  if (image) {  // the store encodes the images these ids name (once each) and answers vocab + its row per id
    m.ids_h.resize(static_cast<size_t>(n)), m.vid_h.resize(static_cast<size_t>(n));
    m.vis->prepare(tokens, n, m.ids_h.data());
    for (int i = 0; i < n; ++i) {
      const int32_t t = m.ids_h[static_cast<size_t>(i)];
      m.vid_h[static_cast<size_t>(i)] = t >= V ? t - V : -1;
      if (t >= V) m.ids_h[static_cast<size_t>(i)] = 0;  // the embedding read of that row is overwritten
    }
    ids = m.ids_h.data();
  }
  m.has_image = image;
  if (m.nsides == 2) {
    m.prefill_two(slot, ids, n);
  } else {
    m.run(ids, n, {Impl::RSeg{slot, n, pos}});
    if (m.df) {  // every row of the call into the drafter's context
      m.df->prefill_ctx(n, pos, slot, {arch::DFlash::Lend{m.lend_t, m.lend_tn, m.lend_part, m.lend_ykv, nullptr}}, m.pf_parity);
      m.pf_parity ^= 1;
    }
  }
  m.has_image = false;
  pos += n;
}

int32_t EngineModel::prefill_pick() {
  impl_->sync();
  return impl_->last_pick;
}
void EngineModel::prefill_logits(std::vector<float> &row) {
  impl_->sync();
  impl_->fetch_logits();
  row.assign(impl_->row_host.begin(), impl_->row_host.begin() + static_cast<std::ptrdiff_t>(impl_->cfg.vocab));
}

// One row per slot (no drafter: with one the engine runs every step through verify + accept).
void EngineModel::step(const std::vector<int> &slots, const int32_t *tokens) {
  Impl &m = *impl_;
  if (slots.empty() || static_cast<int>(slots.size()) > m.nslots) fail("step: 1.." + std::to_string(m.nslots) + " rows, one per slot");
  std::vector<Impl::RSeg> rs;
  for (size_t i = 0; i < slots.size(); ++i) {
    if (slots[i] < 0 || slots[i] >= m.nslots) fail("step: slot " + std::to_string(slots[i]));
    if (tokens[i] < 0 || tokens[i] >= m.cfg.vocab) fail("token id out of range: " + std::to_string(tokens[i]));
    check_context(m.posv[static_cast<size_t>(slots[i])], 1, m.max_ctx);
    rs.push_back(Impl::RSeg{slots[i], 1, m.posv[static_cast<size_t>(slots[i])]});
  }
  m.sync();
  m.run(tokens, static_cast<int>(slots.size()), rs, true);
  for (const auto &g : rs) {
    if (m.df) m.df->pass({arch::DFlash::Seg{g.slot, g.p0, g.p0 + 1, 0}}, 1, 0);  // the row into the drafter's context
    m.posv[static_cast<size_t>(g.slot)] += 1;
    m.vpend[static_cast<size_t>(g.slot)] = 0;
  }
}

void EngineModel::picks(int rows, int32_t *out) {
  impl_->sync();
  if (rows < 1 || rows > impl_->lrows) fail("picks: " + std::to_string(rows) + " rows of " + std::to_string(impl_->lrows));
  std::copy_n(impl_->picks_h.begin(), rows, out);
}
void EngineModel::logits(int rows, std::vector<float> &out) {
  impl_->sync();
  if (rows < 1 || rows > impl_->lrows) fail("logits: " + std::to_string(rows) + " rows of " + std::to_string(impl_->lrows));
  impl_->fetch_logits();
  out.assign(impl_->row_host.begin(), impl_->row_host.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(rows) * static_cast<size_t>(impl_->cfg.vocab)));
}

}  // namespace xenithium::arch::muse
