#include "xenithium/arch/nemotron_h/serve.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "engram_graft/graft_adapter.hpp"
#include "engram_graft/graft_plan.hpp"
#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/nemotron_h/config.hpp"
#include "xenithium/arch/nemotron_h/model.hpp"
#include "xenithium/arch/nemotron_h/vision_bridge.hpp"
#if __has_include("xenithium/arch/inkling2/vision.hpp")
#include "xenithium/arch/inkling2/vision.hpp"
#define XEN_CASCADE3_HAS_INKLING2_VISION 1
#else
#define XEN_CASCADE3_HAS_INKLING2_VISION 0
#endif
#include "xenithium/engram_graft/graft_layer.hpp"
#include "xenithium/serve/backend.hpp"
#include "xenithium/serve/vision_headroom.hpp"

namespace xenithium::arch::nemotron_h {
namespace {

void check_options(const serve::Options &o) {
  if (o.tp != 1 && o.tp != 2)
    throw serve::OptionError("nemotron_h supports --tp 1 or --tp 2");
  if (o.kv != "int8" && o.kv != "int4")
    throw serve::OptionError("nemotron_h supports --kv int8 or --kv int4");
  if (o.slots < 1 || o.slots > 16)
    throw serve::OptionError("nemotron_h supports --slots 1..16");
  if (o.kv_spill_dir == "ram" || o.kv_spill_dir == "memory" || o.kv_spill_dir == "host")
    throw serve::OptionError("nemotron_h --kv-spill-dir takes a directory on disk");
  if (!o.kv_spill_dir.empty() && !o.engram_graft.empty())
    std::fprintf(stderr, "server: nemotron_h: --kv-spill-dir is off with --engram-graft\n");
  if (o.context < 2 || o.context > 1048576)
    throw serve::OptionError("nemotron_h context must be 2..1048576");
  if (o.drafter != 0 && !o.drafter_model.empty()) {
    if (!std::filesystem::exists(o.drafter_model))
      throw serve::OptionError("nemotron_h --drafter-model does not exist: " + o.drafter_model);
    if (!DFlashConfig::is_dflash(o.drafter_model))
      throw serve::OptionError("nemotron_h --drafter-model must be a DFlash2DraftModel directory: " + o.drafter_model);
    try {
      (void)DFlashConfig::load(o.drafter_model);
    } catch (const std::exception &e) {
      throw serve::OptionError(std::string("nemotron_h --drafter-model invalid: ") + e.what());
    }
  }
  if (!o.engram_graft.empty()) {
    try {
      const auto ad = engram_graft::GraftAdapter::load(o.engram_graft);
      const auto l1_json = engram_graft::resolve_layer1_engram_json(o.engram_tables, o.engram_graft);
      (void)engram_graft::load_layer1_plan(l1_json);
      (void)engram_graft::resolve_donor_tokenizer_dir(o.engram_tables);
      if (ad.meta.insertion_layer != 1)
        throw serve::OptionError("nemotron_h --engram-graft requires insertion_layer == 1 (got " +
                                 std::to_string(ad.meta.insertion_layer) + ")");
      if (ad.meta.d_model != 2688)
        throw serve::OptionError("nemotron_h --engram-graft d_model mismatch (expected 2688, got " +
                                 std::to_string(ad.meta.d_model) + ")");
    } catch (const serve::OptionError &) {
      throw;
    } catch (const std::exception &e) {
      throw serve::OptionError(std::string("nemotron_h --engram-graft invalid: ") + e.what());
    }
  }
  if (o.vision != 0 || o.vision_cpu != 0) {
#if XEN_CASCADE3_HAS_INKLING2_VISION
    try {
      (void)inkling2::resolve_inkling2_vision_dir(o.model_dir, o.vision_model);
      (void)resolve_cascade3_vision_bridge_file(o.model_dir, o.vision_bridge);
    } catch (const std::exception &e) {
      throw serve::OptionError(e.what());
    }
#else
    throw serve::OptionError("nemotron_h --vision requires B-Line v1.6.0 shared Inkling2VisionEncoder");
#endif
  }
}

#if XEN_CASCADE3_HAS_INKLING2_VISION
int64_t vision_pixels(const serve::Options &o) {
  return (o.vision_max_pixels > 0) ? o.vision_max_pixels : (int64_t(720) * 720);
}
#endif

double vision_gib(const serve::Options &o) {
#if XEN_CASCADE3_HAS_INKLING2_VISION
  if (o.vision == 0 || o.vision_cpu != 0) return 0.0;
  return 0.34 + static_cast<double>(inkling2::Inkling2VisionConfig{}.scratch_bytes(vision_pixels(o))) / 1073741824.0;
#else
  (void)o;
  return 0.0;
#endif
}

double engram_graft_gib(const serve::Options &o) {
  if (o.engram_graft.empty()) return 0.0;
  std::error_code ec;
  const auto sz = std::filesystem::file_size(o.engram_graft, ec);
  const double bytes = (!ec && sz > 0) ? (static_cast<double>(sz) + 24.0 * 1048576.0) : (88.0 * 1048576.0);
  return std::max(0.10, bytes / 1073741824.0);
}

ModelOptions make_opts(const serve::Options &o) {
  ModelOptions mo;
  mo.model_dir = o.model_dir;
  mo.context = static_cast<int>(o.context);
  mo.slots = o.slots;
  mo.prefill_chunk = o.prefill_chunk > 0 ? std::min(o.prefill_chunk, 1024) : 512;
  mo.kv_mode = (o.kv == "int4") ? 1 : 0;
  mo.tp = o.tp;
  mo.graphs = (o.graphs != 0);
  mo.card = o.card;
  mo.prefix_cache_gib = o.prefix_cache ? o.prefix_cache_gib : 0.0;
  mo.reserve_gib = std::max(0.5, o.reserve_gib) + engram_graft_gib(o) + vision_gib(o);
  if (o.drafter != 0 && !o.drafter_model.empty()) {
    mo.drafter_dir = o.drafter_model;
    mo.drafter_int4 = (o.drafter_int4 != 0);
    mo.drafter_depth = (o.drafter_depth > 0) ? o.drafter_depth
                     : ((o.drafter_wide_explicit && o.drafter_wide > 0) ? o.drafter_wide : 7);
    mo.drafter_cut = o.drafter_cut_explicit ? o.drafter_cut : 0.05;
  }
  mo.copy_lookup = (o.copy_lookup != 0 || o.burst_edit != 0);
  return mo;
}

class Backend final : public serve::Backend {
 public:
  explicit Backend(const serve::Options &o) : model_(make_opts(o)) {
    if (!o.kv_spill_dir.empty()) {
      std::string err;
      if (!model_.spill_init(o.kv_spill_dir, o.kv_spill_gib > 0 ? static_cast<uint64_t>(o.kv_spill_gib * 1073741824.0) : 0, &err))
        throw serve::OptionError("nemotron_h --kv-spill-dir failed: " + err);
      std::fprintf(stderr, "server: nemotron_h Tier-2 KV spill (NVMe): %s (cap %.1f GiB, %.1f MiB for a full context)\n",
                   o.kv_spill_dir.c_str(), o.kv_spill_gib, static_cast<double>(model_.spill_record_bytes(o.context)) / 1048576.0);
    }
#if XEN_CASCADE3_HAS_INKLING2_VISION
    if (o.vision != 0 || o.vision_cpu != 0) {
      const auto vdec = serve::decide_vision_cpu_fallback(
          o.vision_cpu, o.vision_cpu_explicit, serve::card0_vram_free_gib(o.tp == 1 ? o.card : 0), 0.5);
      serve::log_vision_cpu_fallback(vdec);
      const bool cpu_offload = vdec.use_cpu;
      const std::string vdir = inkling2::resolve_inkling2_vision_dir(o.model_dir, o.vision_model);
      const std::string bfile = resolve_cascade3_vision_bridge_file(o.model_dir, o.vision_bridge);
      auto qs = model_.queues();
      auto enc = std::make_shared<inkling2::Inkling2VisionEncoder>(cpu_offload ? nullptr : qs[0], vdir, cpu_offload, 16);
      auto graft = std::make_unique<Cascade3PostVisionGraft>(bfile, 16);
      const auto vst = enc->stats();
      const auto gst = graft->stats();
      const auto gcfg = graft->config();
      const int64_t mpix = vision_pixels(o);
      Cascade3VisionStore::EncodeFn fn = [enc](const util::Image &im, int64_t mp, std::vector<uint16_t> &out2304,
                                               int &ht, int &wt, double &ms, std::string &err) {
        return enc->encode_embeddings(im, mp, out2304, ht, wt, ms, err);
      };
      vision_store_ = std::make_unique<Cascade3VisionStore>(std::move(fn), std::move(graft), model_.vocab(), mpix, o.vision_images);
      media_hook_ = std::make_unique<Cascade3MediaHook>(*vision_store_, o.vision_ffmpeg);
      model_.set_vision_store(vision_store_.get());
      std::fprintf(stderr,
                   "server: nemotron_h vision loaded (tower=%s mode=%s GPU %.2f GiB, post_graft=%s %dL-vis+%dL-xattn CPU %.1f MiB %.2fs, max_pixels=%lld, images=%d)\n",
                   vdir.c_str(), cpu_offload ? "CPU (0.00 GiB VRAM)" : "GPU Q8-g128",
                   static_cast<double>(vst.gpu_bytes) / 1073741824.0,
                   bfile.c_str(), gcfg.vis_layers, gcfg.n_layers,
                   static_cast<double>(gst.host_bytes) / 1048576.0, gst.load_seconds,
                   static_cast<long long>(mpix), o.vision_images);
    }
#endif
    if (!o.engram_graft.empty()) {
      const auto ad = engram_graft::GraftAdapter::load(o.engram_graft);
      const auto l1_json = engram_graft::resolve_layer1_engram_json(o.engram_tables, o.engram_graft);
      const auto l1_plan = engram_graft::load_layer1_plan(l1_json);
      auto store = std::make_shared<engram_graft::GraftRowStore>(l1_plan, engram_graft::default_graft_cache_config());
      const std::string store_desc = store->describe();
      auto hasher = std::make_shared<engram_graft::Layer1Hasher>(l1_plan);
      auto donor_tok = engram_graft::load_donor_tokenizer(engram_graft::resolve_donor_tokenizer_dir(o.engram_tables));
      engram_layer_ = std::make_unique<engram_graft::GraftLayer>(
          model_.queues(), ad, std::move(store), std::move(hasher),
          /*max_rows=*/64, /*hc_streams=*/1,
          static_cast<float>(o.engram_graft_alpha), /*tau_override=*/-1.0f,
          engram_graft::StreamLayout::Planar, std::move(donor_tok));
      engram_layer_->init_slots(model_.slots(), model_.snap_capacity());
      model_.set_engram_graft(engram_layer_.get());
      std::fprintf(stderr,
                   "server: nemotron_h Layer-%d Engram graft loaded (%s, sha256=%.12s, alpha=%.3f, tau=%.4f, tp=%d, GPU %.1f MiB, %s)\n",
                   ad.meta.insertion_layer, o.engram_graft.c_str(), ad.meta.adapter_sha256.c_str(),
                   o.engram_graft_alpha, ad.meta.tau, static_cast<int>(model_.queues().size()),
                   static_cast<double>(engram_layer_->device_bytes()) / 1048576.0, store_desc.c_str());
    }
  }
  void log_cache(const serve::Options &o) const {
    serve::log_prefix_cache(model_.snap_capacity(), static_cast<double>(model_.snapshot_card_bytes(0)),
                            static_cast<double>(model_.snapshot_card_bytes(1)), o, /*first_use=*/true);
  }
  ~Backend() override {
    model_.set_vision_store(nullptr);
    media_hook_.reset();
    vision_store_.reset();
    model_.set_engram_graft(nullptr);
    engram_layer_.reset();
  }
  server::MediaHook *media() override { return media_hook_.get(); }
  core::StepModel &step_model() override { return model_; }
  int64_t vocab() const override { return model_.vocab(); }
  double prefill_part_ms() const override { return 40.0; }
  void start(core::BatchEngine &, const text::Tokenizer &tok, bool warmup) override {
    if (engram_layer_) engram_layer_->bind_recipient_tokenizer(&tok);
    if (!warmup) return;
    const int32_t wtok[2] = {1, 2};
    model_.begin(0);
    model_.prefill(0, wtok, 1, wtok[1]);
    (void)model_.prefill_pick();
    model_.begin(0);
  }
  std::vector<server::Device> devices() const override { return model_.devices(); }
  std::string drafter() const override { return model_.drafter_name(); }

 private:
  Model model_;
  std::unique_ptr<engram_graft::GraftLayer> engram_layer_;
  std::unique_ptr<Cascade3VisionStore> vision_store_;
  std::unique_ptr<Cascade3MediaHook> media_hook_;
};

std::string plan_fn(const serve::Options &o, const model::ModelConfig &, std::string_view) {
  check_options(o);
  const int nc = o.tp;
  const double kv_b = (o.kv == "int4") ? (6.0 * (2.0 / nc) * 2.0 * 80.0) : (6.0 * (2.0 / nc) * 2.0 * 130.0);
  const double kv_gib = (kv_b * static_cast<double>(o.context) * o.slots) / 1073741824.0;
  const double mamba_gib = (47.08 / nc) * o.slots / 1024.0;
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "nemotron_h (B-Line Cascade 3 30B-A3B, tp=%d): ctx=%lld slots=%d kv=%s -> kv=%.3f GiB/card, mamba_state=%.3f GiB/card\n",
                nc, static_cast<long long>(o.context), o.slots, o.kv.c_str(), kv_gib, mamba_gib);
  return std::string(buf);
}

std::unique_ptr<serve::Backend> open_fn(const serve::Options &o, const model::ModelConfig &, std::string_view) {
  check_options(o);
  auto b = std::make_unique<Backend>(o);
  b->log_cache(o);
  return b;
}

}  // namespace

serve::BackendEntry serve_entry() {
  return serve::BackendEntry{"nemotron_h", {"nemotron_h", "cascade3", "nemotron-h"}, open_fn, plan_fn, {}};
}

}  // namespace xenithium::arch::nemotron_h
