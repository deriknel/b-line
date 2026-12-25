// Xenithium · muse arch: the serving backend for Muse-Glimmer-1.5-30B (text only, one B70 card).
// Changed in 2026 by nxtlvltech: new file for the GPU/engine path (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/muse/serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/muse/config.hpp"
#include "xenithium/arch/muse/engine_model.hpp"
#include "xenithium/arch/muse/vision.hpp"
#include "engram_graft/graft_adapter.hpp"
#include "engram_graft/graft_plan.hpp"
#include "xenithium/engram_graft/graft_layer.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/serve/vision_headroom.hpp"
#include "xenithium/util/cards.hpp"

namespace xenithium::arch::muse {
namespace {

// Muse DBlaze-2 block-16 drafter depth: default 15 (full block-16) unless explicitly overridden via --drafter-wide.
int drafter_depth_of(const serve::Options &o) {
  return o.drafter_wide_explicit ? (o.drafter_wide > 0 ? o.drafter_wide : 15) : 15;
}

bool muse_needs_col_split(const serve::Options &o) {
  const bool vision_on = (o.vision != 0 || o.vision_cpu != 0);
  const bool kv_host = muse_kv_host_env_on(std::getenv("XEN_MUSE_KV_HOST"));
  return o.kv == "int8" || o.kv == "int4" || o.kv == "int4-swa8" || o.slots > 1 || vision_on || !o.kv_spill_dir.empty() ||
         !o.engram_graft.empty() || !o.qsa_model.empty() || kv_host || (o.drafter != 0 && !o.drafter_model.empty());
}

void check(const serve::Options &o) {
  if ((o.tp != 1 && o.tp != 2 && o.tp != 4) || o.card != 0)
    throw serve::OptionError("Muse runs on 1, 2, or 4 cards: --tp 1|2|4 --card 0");
  if (o.kv != "bf16" && o.kv != "int8" && o.kv != "int4" && o.kv != "int4-swa8")
    throw serve::OptionError("Muse serves --kv bf16, int8, int4, or int4-swa8 (int4-swa8: 39 SWA layers int8 + 13 global layers int4)");
  const bool vision_on = (o.vision != 0 || o.vision_cpu != 0);
  const bool need_col = muse_needs_col_split(o);
  const Tp2RowPolicy tp2_pol = resolve_muse_tp2_row_policy(o.tp, need_col, std::getenv("XEN_MUSE_TP2_ROW"));
  const bool tp2_row = tp2_pol.row_split;
  if (tp2_pol.conflict)
    throw serve::OptionError("Muse TP2 (row split, explicit XEN_MUSE_TP2_ROW=1) runs --kv bf16 --slots 1 without vision, spill, engram-graft, qsa-model, XEN_MUSE_KV_HOST=1, or a drafter; unset XEN_MUSE_TP2_ROW or set XEN_MUSE_TP2_ROW=0 for TP2 weight split");
  const bool step_wide = step_rows_env() > 16 && o.drafter != 0 && !o.drafter_model.empty();
  if (o.slots < 1 || o.slots > (step_wide ? 16 : 8))
    throw serve::OptionError(step_wide ? "Muse serves --slots 1..16 with XEN_MUSE_STEP_ROWS=32" : "Muse serves --slots 1..8 (1..16 with XEN_MUSE_STEP_ROWS=32 and the drafter)");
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
    try {
      const auto dc = DFlashConfig::load(o.drafter_model, 16);
      if (dc.block != 16 || dc.kind != arch::DFlashConfig::Kind::dflash2)
        throw serve::OptionError("--drafter-model " + o.drafter_model + ": the Muse assistant is a DFlash 2 block-16 drafter");
    } catch (const serve::OptionError &) {
      throw;
    } catch (const std::exception &e) {
      throw serve::OptionError("--drafter-model " + o.drafter_model + ": " + e.what());
    }
  }
  if (o.context < 2 || o.context > 1048576) throw serve::OptionError("Muse context must be 2..1048576");
  if (!o.engram_graft.empty()) {
    if (tp2_row)
      throw serve::OptionError("Muse --engram-graft requires TP1 or TP2/TP4 weight split (set XEN_MUSE_TP2_ROW=0)");
    try {
      const auto ad = engram_graft::GraftAdapter::load(o.engram_graft);
      const auto l1_json = engram_graft::resolve_layer1_engram_json(o.engram_tables, o.engram_graft);
      (void)engram_graft::load_layer1_plan(l1_json);
      (void)engram_graft::resolve_donor_tokenizer_dir(o.engram_tables);
      if (ad.meta.insertion_layer != 1)
        throw serve::OptionError("Muse --engram-graft requires insertion_layer == 1 (got " +
                                 std::to_string(ad.meta.insertion_layer) + ")");
      if (ad.meta.d_model != 6656)
        throw serve::OptionError("Muse --engram-graft d_model mismatch (expected 6656, got " +
                                 std::to_string(ad.meta.d_model) + ")");
    } catch (const serve::OptionError &) {
      throw;
    } catch (const std::exception &e) {
      throw serve::OptionError(std::string("Muse --engram-graft invalid: ") + e.what());
    }
  }
}

int chunk_of(const serve::Options &o) { return o.prefill_chunk > 0 ? std::min(o.prefill_chunk, 2048) : 1024; }

bool is_tp2_row(const serve::Options &o) {
  return resolve_muse_tp2_row_policy(o.tp, muse_needs_col_split(o), std::getenv("XEN_MUSE_TP2_ROW")).row_split;
}

// Host-RAM prefix-cache snapshots (0 GPU VRAM): what --prefix-cache-gib holds, up to 8 per slot.
int snapshots_of(const serve::Options &o, const Config &c) {
  if (!o.prefix_cache || o.prefix_cache_gib <= 0.0 || is_tp2_row(o)) return 0;
  const bool df = o.drafter != 0 && !o.drafter_model.empty();
  const int64_t sb = EngineModel::snapshot_bytes(c, chunk_of(o), o.kv, o.tp, df);
  if (sb <= 0) return 0;
  const int max_s = std::max(8, 8 * o.slots);
  return std::max(0, static_cast<int>(std::min(static_cast<double>(max_s), o.prefix_cache_gib * 1073741824.0 / static_cast<double>(sb))));
}

class Backend final : public serve::Backend {
 public:
  explicit Backend(const serve::Options &o) {
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    const auto cards = serve::cards_for(*loader_, o.tp, o.card, "muse", true, true);
    fab_ = std::make_unique<Fabric>(*loader_, cards, false);
    EngineOptions eo;
    const bool igpu = cards.size() == 1 && loader_->info(cards[0]).integrated;
    const char *lp = std::getenv("XEN_MUSE_PF_LONG_PARTS");
    const std::string lp_value = lp ? lp : "";
    if (!lp_value.empty() && lp_value != "0" && lp_value != "1")
      throw serve::OptionError("XEN_MUSE_PF_LONG_PARTS: use 0 or 1");
    const bool enable_lp = lp_value.empty() ? (igpu || o.prefill_part_ms > 0) : lp_value == "1";
    eo.prefill_long_parts = cards.size() == 1 && enable_lp && o.prefill_part_ms != 0 && o.engram_graft.empty() && o.qsa_model.empty();
    prefill_part_ms_ = eo.prefill_long_parts ? (o.prefill_part_ms > 0 ? o.prefill_part_ms : 60.0) : 0.0;
    if (eo.prefill_long_parts)
      std::fprintf(stderr, "muse: long prefill chunks in layer parts (%.1f ms target)\n",
                   o.prefill_part_ms >= 0 ? o.prefill_part_ms : prefill_part_ms_);
    eo.slots = o.slots;
    eo.context = o.context;
    eo.prefill_chunk = chunk_of(o);
    eo.threads = o.threads;
    eo.kv = o.kv;
    eo.force_col_split = muse_needs_col_split(o);
    eo.qsa_model = o.qsa_model;
    eo.qsa_topk = o.qsa_topk;
    const Config cfg_m = Config::load(o.model_dir);
    eo.snapshots = snapshots_of(o, cfg_m);
    if (o.drafter != 0 && !o.drafter_model.empty()) {
      eo.drafter_dir = o.drafter_model;
      eo.drafter_depth = drafter_depth_of(o);
      eo.drafter_tree = o.drafter_tree;
      eo.drafter_tree_wide = o.drafter_tree_wide_explicit ? o.drafter_tree_wide : 23;
      eo.draft_vocab = o.draft_vocab_explicit ? o.draft_vocab : 0;
      eo.drafter_cut = o.drafter_cut_explicit ? o.drafter_cut : 0.0;
      eo.drafter_dense_bytes = o.drafter_int4 != 0 ? 4 : 1;
      eo.copy_lookup = o.copy_lookup != 0;
    }
    if (!o.engram_graft.empty()) {
      const auto ad = engram_graft::GraftAdapter::load(o.engram_graft);
      const auto l1_json = engram_graft::resolve_layer1_engram_json(o.engram_tables, o.engram_graft);
      const auto l1_plan = engram_graft::load_layer1_plan(l1_json);
      auto store = std::make_shared<engram_graft::GraftRowStore>(l1_plan, engram_graft::default_graft_cache_config());
      const std::string store_desc = store->describe();
      auto hasher = std::make_shared<engram_graft::Layer1Hasher>(l1_plan);
      auto donor_tok = engram_graft::load_donor_tokenizer(engram_graft::resolve_donor_tokenizer_dir(o.engram_tables));
      eo.engram_graft_path = o.engram_graft;
      eo.engram_tables_dir = o.engram_tables;
      eo.engram_graft_sha256 = ad.meta.adapter_sha256;
      eo.engram_graft_alpha = static_cast<float>(o.engram_graft_alpha);
      eo.engram_graft_tau = ad.meta.tau;
      std::vector<sycl::queue *> gqs;
      gqs.reserve(static_cast<size_t>(o.tp));
      for (int c = 0; c < o.tp; ++c) gqs.push_back(&fab_->compute(static_cast<size_t>(c)));
      const int graft_max_rows = std::min(
          kernels::kMaxShape,
          std::max({64, o.drafter_tree_wide + 1, step_rows_env(), eo.copy_lookup ? 128 : 64}));
      engram_layer_ = std::make_unique<engram_graft::GraftLayer>(
          gqs, ad, std::move(store), std::move(hasher),
          graft_max_rows, /*hc_streams=*/1,
          static_cast<float>(o.engram_graft_alpha), /*tau_override=*/-1.0f,
          engram_graft::StreamLayout::Planar, std::move(donor_tok));
      std::fprintf(stderr,
                   "server: muse Layer-1 Engram graft loaded (%s, sha256=%.12s, alpha=%.3f, tau=%.4f, TP%d GPU %.1f MiB, %s)\n",
                   o.engram_graft.c_str(), ad.meta.adapter_sha256.c_str(), o.engram_graft_alpha,
                   static_cast<double>(ad.meta.tau), o.tp,
                   static_cast<double>(engram_layer_->device_bytes()) / 1048576.0, store_desc.c_str());
    }
    model_ = std::make_unique<EngineModel>(*fab_, o.model_dir, eo);
    if (engram_layer_) model_->set_engram_graft(engram_layer_.get());
    if (eo.snapshots > 0)
      std::fprintf(stderr,
                   "server: prefix cache on: up to %d snapshots of %.1f MiB in host RAM (sliding + drafter KV rings, 0.000 GiB VRAM), mark from %d tokens\n",
                   eo.snapshots, static_cast<double>(model_->snapshot_bytes_actual()) / 1048576.0, o.prefix_mark_min);
    else
      std::fprintf(stderr, "server: prefix cache off\n");
    if (!o.kv_spill_dir.empty()) {
      std::string serr;
      const uint64_t cap = o.kv_spill_gib > 0.0 ? static_cast<uint64_t>(o.kv_spill_gib * 1073741824.0) : 0ULL;
      if (model_->spill_init(o.kv_spill_dir, cap, &serr)) {
        constexpr double G = 1073741824.0;
        const double cap_g = static_cast<double>(model_->spill_cap_bytes()) / G;
        const int64_t sample_ctx = std::min<int64_t>(o.context, 131072);
        const double rec_g = static_cast<double>(model_->spill_record_bytes(sample_ctx)) / G;
        std::fprintf(stderr, "server: muse Tier-2 KV spill (%s): %s (cap %.2f GiB, ~%.3f GiB/seq @ %lldK %s KV)\n",
                     model_->spill_ephemeral() ? "Host-RAM swap" : "NVMe", o.kv_spill_dir.c_str(), cap_g, rec_g,
                     static_cast<long long>(sample_ctx / 1024), o.kv.c_str());
      } else {
        std::fprintf(stderr, "server: muse Tier-2 KV spill %s unavailable (%s); continuing without Tier-2 spill\n",
                     o.kv_spill_dir.c_str(), serr.c_str());
      }
    }
    if (o.vision != 0 || o.vision_cpu != 0) {
      const auto vdec = serve::decide_vision_cpu_fallback(
          o.vision_cpu, o.vision_cpu_explicit, serve::card0_vram_free_gib(*loader_, *fab_), 2.1);
      serve::log_vision_cpu_fallback(vdec);
      const bool cpu_offload = vdec.use_cpu;
      const std::string pack_dir = resolve_vision_pack_dir(o.vision_model, o.model_dir);
      auto enc = std::make_unique<MuseVisionEncoder>(cpu_offload ? nullptr : fab_.get(), pack_dir, cpu_offload, o.threads);
      const VisionStats vst = enc->stats();
      vision_store_ = std::make_unique<MuseVisionStore>(std::move(enc), model_->vocab(), o.vision_max_pixels, o.vision_images);
      media_hook_ = std::make_unique<MuseMediaHook>(*vision_store_, o.vision_ffmpeg);
      model_->set_vision_store(vision_store_.get());
      constexpr double G = 1073741824.0;
      std::fprintf(stderr,
                   "server: muse vision %s (%d layers, GPU VRAM %.3f GiB, host RAM %.3f GiB, store %lld rows, max_pixels %lld, pack %s, load %.2f s)\n",
                   cpu_offload ? "CPU offload" : "GPU card 0", vst.layers, vst.gpu_bytes / G, vst.host_bytes / G,
                   static_cast<long long>(vision_store_->capacity_rows()), static_cast<long long>(o.vision_max_pixels),
                   pack_dir.c_str(), vst.load_seconds);
    }
  }
  ~Backend() override {
    if (model_) model_->set_engram_graft(nullptr);
    media_hook_.reset();
    vision_store_.reset();
    model_.reset();
    engram_layer_.reset();
  }
  core::StepModel &step_model() override { return *model_; }
  int64_t vocab() const override { return model_->vocab(); }
  // XEN_MUSE_PARTS=1: split prompt calls of about XEN_MUSE_PART_MS (default 90, qwen38's four-card value) while others decode
  // (EngineModel::prefill_begin); --prefill-part-ms overrides. Off: 0 (no split calls).
  double prefill_part_ms() const override {
    if (prefill_part_ms_ > 0) return prefill_part_ms_;  // TP1 LP60
    const char *pe = std::getenv("XEN_MUSE_PARTS");
    if (!pe || std::atoi(pe) <= 0) return 0.0;
    const char *pm = std::getenv("XEN_MUSE_PART_MS");
    const double v = pm ? std::atof(pm) : 90.0;
    return v > 0 ? v : 90.0;
  }
  server::MediaHook *media() override { return media_hook_.get(); }
  std::vector<server::Device> devices() const override { return serve::devices_of(*loader_, *fab_); }
  void start(core::BatchEngine &engine, const text::Tokenizer &tok, bool warm) override {
    if (engram_layer_) engram_layer_->bind_recipient_tokenizer(&tok);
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
  std::unique_ptr<engram_graft::GraftLayer> engram_layer_;
  std::unique_ptr<EngineModel> model_;
  double prefill_part_ms_ = 0.0;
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
  p.kv_v4 = (o.kv == "int4" || o.kv == "int4-swa8");
  p.kv_swa_i8 = (o.kv == "int4-swa8");
  p.force_col_split = muse_needs_col_split(o);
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
  {
    const Config c = Config::load(o.model_dir);
    const bool df = o.drafter != 0 && !o.drafter_model.empty();
    m.prefix_gib = snapshots_of(o, c) * static_cast<double>(EngineModel::snapshot_bytes(c, chunk_of(o), o.kv, o.tp, df)) / G;
  }
  m.scratch_gib = 0.25 + 0.35 * static_cast<double>(chunk_of(o)) / 256.0;  // activations (est)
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
