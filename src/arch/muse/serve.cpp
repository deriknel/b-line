// Xenithium · muse arch: the serving backend for Muse-Glimmer-1.5-30B (text only, one B70 card).
// Changed in 2026 by nxtlvltech: new file for the GPU/engine path (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/muse/serve.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/muse/engine_model.hpp"
#include "xenithium/arch/muse/vision.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/cards.hpp"

namespace xenithium::arch::muse {
namespace {

// the drafter's depth: Muse uses --drafter-wide N as its fixed chain depth (drafts per pass, 1..15; default 7 = the
// 8-row verify the competitor's n_max 6 also lands on)
int drafter_depth_of(const serve::Options &o) { return o.drafter_wide > 0 ? o.drafter_wide : 7; }

void check(const serve::Options &o) {
  if ((o.tp != 1 && o.tp != 2 && o.tp != 4) || o.card != 0)
    throw serve::OptionError("Muse runs on 1, 2, or 4 cards: --tp 1|2|4 --card 0");
  if (o.kv != "bf16" && o.kv != "int8" && o.kv != "int4")
    throw serve::OptionError("Muse serves --kv bf16, int8, or int4 (int4 KV: all 52 layers rotated g64 asym int4 K/V, 4.5 bits/elem)");
  const char *tp2_row_env = std::getenv("XEN_MUSE_TP2_ROW");
  const bool tp2_row = o.tp == 2 && (!tp2_row_env || std::string(tp2_row_env) != "0");
  const bool vision_on = (o.vision != 0 || o.vision_cpu != 0);
  if (tp2_row && (o.kv == "int8" || o.kv == "int4" || o.slots > 1 || vision_on || (o.drafter != 0 && !o.drafter_model.empty())))
    throw serve::OptionError("Muse TP2 (row split) runs --kv bf16 --slots 1 without vision or a drafter; set XEN_MUSE_TP2_ROW=0 for TP2 weight split with --kv int8|int4 / --slots > 1 / --vision / --drafter-model");
  if (o.slots < 1 || o.slots > 8) throw serve::OptionError("Muse serves --slots 1..8");
  if (!o.mtp.empty()) throw serve::OptionError("Muse has no MTP layer (use --drafter-model for the DFlash 2 drafter)");
  if (vision_on) {
    try {
      (void)resolve_vision_pack_dir(o.vision_model, o.model_dir);
    } catch (const std::exception &e) {
      throw serve::OptionError(e.what());
    }
  }
  if (!o.drafter_model.empty() && o.drafter != 0) {
    if (!DFlashConfig::is_dflash(o.drafter_model))
      throw serve::OptionError("--drafter-model " + o.drafter_model + " is not a DFlash 2 / DSpine checkpoint (the Muse assistant is)");
    const auto dc = DFlashConfig::load(o.drafter_model, 16);
    if (dc.block != 16 || dc.kind != arch::DFlashConfig::Kind::dflash2)
      throw serve::OptionError("--drafter-model " + o.drafter_model + ": the Muse assistant is a DFlash 2 block-16 drafter");
  }
  if (o.context < 2 || o.context > 1048576) throw serve::OptionError("Muse context must be 2..1048576");
}

class Backend final : public serve::Backend {
 public:
  explicit Backend(const serve::Options &o) {
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    fab_ = std::make_unique<Fabric>(*loader_, serve::cards_for(*loader_, o.tp, o.card, "muse", true, true), false);
    EngineOptions eo;
    eo.slots = o.slots;
    eo.context = o.context;
    eo.prefill_chunk = o.prefill_chunk > 0 ? std::min(o.prefill_chunk, 1024) : 1024;
    eo.threads = o.threads;
    eo.kv = o.kv;
    if (o.drafter != 0 && !o.drafter_model.empty()) {
      eo.drafter_dir = o.drafter_model;
      eo.drafter_depth = drafter_depth_of(o);
      eo.drafter_tree = o.drafter_tree;
      eo.drafter_tree_wide = o.drafter_tree_wide;
      eo.draft_vocab = o.draft_vocab;
      eo.drafter_cut = o.drafter_cut;
      eo.drafter_dense_bytes = o.drafter_int4 != 0 ? 4 : 1;
      eo.copy_lookup = o.copy_lookup != 0;
    }
    // The prefix cache: what --prefix-cache-gib holds of one slot's snapshot (its sliding-layer rings), at most 8 a slot.
    const Config mc = Config::load(o.model_dir);
    const double snap_b = static_cast<double>(EngineModel::snapshot_bytes(mc, eo.prefill_chunk, eo.kv, eo.slots, !eo.drafter_dir.empty()));
    if (o.prefix_cache) eo.snapshots = static_cast<int>(std::min(8.0 * eo.slots, o.prefix_cache_gib * 1073741824.0 / snap_b));
    model_ = std::make_unique<EngineModel>(*fab_, o.model_dir, eo);
    if (model_->snap_capacity() > 0)
      std::fprintf(stderr, "server: prefix cache on: up to %d snapshots of %.1f MiB on the cards (a slot's sliding-layer KV rings), mark from %d tokens\n",
                   model_->snap_capacity(), snap_b / 1048576.0, o.prefix_mark_min);
    else
      std::fprintf(stderr, "server: prefix cache off\n");
    // --kv-spill-dir / --kv-spill-gib: a directory that will not open is not fatal, the server runs without the tier
    if (!o.kv_spill_dir.empty()) {
      std::string serr;
      if (model_->spill_init(o.kv_spill_dir, static_cast<uint64_t>(o.kv_spill_gib * 1073741824.0), &serr))
        std::fprintf(stderr, "server: Tier-2 KV spill on: %s (%s); a sequence of 100,000 tokens is %.2f GiB\n", o.kv_spill_dir.c_str(), serr.c_str(),
                     static_cast<double>(model_->spill_record_bytes(100000)) / 1073741824.0);
      else
        std::fprintf(stderr, "server: Tier-2 KV spill OFF (%s): the prefix cache on the cards is the only tier\n", serr.c_str());
    }
    if (o.vision != 0 || o.vision_cpu != 0) {
      const bool cpu_offload = (o.vision_cpu != 0);
      const std::string pack_dir = resolve_vision_pack_dir(o.vision_model, o.model_dir);
      auto enc = std::make_unique<MuseVisionEncoder>(cpu_offload ? nullptr : fab_.get(), pack_dir, cpu_offload, o.threads);
      const VisionStats vst = enc->stats();
      vision_store_ = std::make_unique<MuseVisionStore>(std::move(enc), model_->vocab(), o.vision_max_pixels, o.vision_images);
      media_hook_ = std::make_unique<MuseMediaHook>(*vision_store_);
      model_->set_vision_store(vision_store_.get());
      constexpr double G = 1073741824.0;
      std::fprintf(stderr,
                   "server: muse vision %s (%d layers, GPU VRAM %.3f GiB, host RAM %.3f GiB, store %lld rows, max_pixels %lld, pack %s, load %.2f s)\n",
                   cpu_offload ? "CPU offload" : "GPU card 0", vst.layers, vst.gpu_bytes / G, vst.host_bytes / G,
                   static_cast<long long>(vision_store_->capacity_rows()), static_cast<long long>(o.vision_max_pixels),
                   pack_dir.c_str(), vst.load_seconds);
    }
  }
  core::StepModel &step_model() override { return *model_; }
  int64_t vocab() const override { return model_->vocab(); }
  double prefill_part_ms() const override { return 0.0; }
  server::MediaHook *media() override { return media_hook_.get(); }
  std::vector<server::Device> devices() const override { return serve::devices_of(*loader_, *fab_); }
  void start(core::BatchEngine &engine, const text::Tokenizer &, bool warm) override {
    engine.set_warmup_pending(true);
    if (warm) {
      core::WarmRequest r;
      r.prompt = {model_->config().bos_token_id, 1, 1};
      r.params.temperature = 0;
      r.params.max_tokens = 2;
      r.params.ignore_eos = true;
      engine.warm_up({{r}});
    }
    engine.set_warmup_pending(false);
  }

 private:
  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<EngineModel> model_;
  std::unique_ptr<MuseVisionStore> vision_store_;
  std::unique_ptr<MuseMediaHook> media_hook_;
};

std::string plan(const serve::Options &o, const model::ModelConfig &cfg, std::string_view) {
  check(o);
  constexpr double G = 1073741824.0;
  const auto ck = model::Checkpoint::open(o.model_dir);
  const auto arch = model::open_arch(cfg);
  model::DeployParams p;
  p.cards = o.tp;
  p.context = o.context;
  p.seqs = o.slots;
  p.kv_bytes = o.kv == "bf16" ? 2 : 1;
  p.kv_v4 = o.kv == "int4";
  const model::Budget b = arch->budget(ck, p);
  serve::MemPlan m;
  m.arch = "muse";
  m.exact = true;
  m.cards = o.tp;
  m.slots = o.slots;
  m.card_gib = p.vram_gib;
  m.context = o.context;
  m.kv_tokens = o.context * o.slots;
  for (const auto &r : b.rows) {
    if (r.name.rfind("KV", 0) == 0)
      m.kv_gib += r.resident_bytes / G;
    else
      m.weights_gib += r.resident_bytes / G;
  }
  m.scratch_gib = 0.25 + 0.35 * static_cast<double>(o.prefill_chunk > 0 ? o.prefill_chunk : 256) / 256.0;  // activations (est)
  return serve::plan_json(m);
}

}  // namespace

serve::BackendEntry serve_entry() {
  return {"muse",
          {"muse"},
          [](const serve::Options &o, const model::ModelConfig &, std::string_view) -> std::unique_ptr<serve::Backend> {
            check(o);
            return std::make_unique<Backend>(o);
          },
          plan,
          {}};
}

}  // namespace xenithium::arch::muse
