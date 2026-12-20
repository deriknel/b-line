// Xenithium · muse arch: the serving backend for Muse-Glimmer-1.5-30B (text only, one B70 card).
// Changed in 2026 by nxtlvltech: new file for the GPU/engine path (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/muse/serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

#include "xenithium/arch/muse/config.hpp"
#include "xenithium/arch/muse/engine_model.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/cards.hpp"

namespace xenithium::arch::muse {
namespace {

void check(const serve::Options &o) {
  if (o.tp != 1 || o.card != 0) throw serve::OptionError("Muse runs on one card: use --tp 1 --card 0 (TP2 is a later step)");
  if (o.kv != "bf16") throw serve::OptionError("Muse serves --kv bf16 KV only for now (int8 KV for 1M context is the follow-up)");
  if (o.slots != 1) throw serve::OptionError("Muse currently serves --slots 1 only");
  // (--drafter defaults to 1 for the MTP-carrying archs; Muse has no MTP layer and ignores it. --drafter-model: the
  // DFlash 2 checkpoint, Muse-Glimmer-1.5-30B-assistant)
  if (o.vision || !o.mtp.empty()) throw serve::OptionError("Muse is text only and has no MTP drafter (--drafter-model takes its DFlash 2 drafter)");
  if (o.seg_rows != 8 && o.seg_rows != 16) throw serve::OptionError("Muse verifies --seg-rows 8 or 16");
  if (o.context < 2 || o.context > 1048576) throw serve::OptionError("Muse context must be 2..1048576");
}

int chunk_of(const serve::Options &o) { return o.prefill_chunk > 0 ? std::min(o.prefill_chunk, 512) : 256; }

// Snapshots the prefix cache keeps on the card: what --prefix-cache-gib holds, at most 8.
int snapshots(const serve::Options &o, const Config &c) {
  if (!o.prefix_cache) return 0;
  return static_cast<int>(std::min(8.0, o.prefix_cache_gib * 1073741824.0 / static_cast<double>(EngineModel::snapshot_bytes(c, chunk_of(o)))));
}

// Rows of one verify with a drafter. XEN_MUSE_SEG_ROWS (8 or 16) overrides: a verify of 9-16 rows reads each
// zero-point matrix in two launches, so 8 is the default until 16 is measured to pay.
int seg_rows(const serve::Options &o) {
  if (const char *e = std::getenv("XEN_MUSE_SEG_ROWS")) return std::atoi(e) >= 16 ? 16 : 8;
  (void)o;
  return 8;
}

class Backend final : public serve::Backend {
 public:
  explicit Backend(const serve::Options &o) {
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    fab_ = std::make_unique<Fabric>(*loader_, serve::cards_for(*loader_, o.tp, o.card, "muse", true), false);
    EngineOptions eo;
    eo.context = o.context;
    eo.prefill_chunk = chunk_of(o);
    eo.threads = o.threads;
    const Config c = Config::load(o.model_dir);
    eo.snapshots = snapshots(o, c);
    eo.drafter_dir = o.drafter_model;
    eo.drafter_dense_bytes = o.drafter_int4 ? 4 : 1;
    // XEN_MUSE_DRAFTER_BYTES=2: the drafter's matrices as stored (bf16), to measure what the int4 / int8 load costs in drafts
    if (const char *e = std::getenv("XEN_MUSE_DRAFTER_BYTES"); e && std::atoi(e) == 2) eo.drafter_dense_bytes = 2;
    eo.seg_rows = seg_rows(o);
    eo.drafter_cut = o.drafter_cut;
    model_ = std::make_unique<EngineModel>(*fab_, o.model_dir, eo);
    if (!eo.drafter_dir.empty())
      std::fprintf(stderr, "server: drafter %s: DFlash 2, %s matrices, %.2f GiB on the card, up to %d drafts per step\n", eo.drafter_dir.c_str(),
                   eo.drafter_dense_bytes == 2 ? "bf16" : o.drafter_int4 ? "int4" : "int8", static_cast<double>(model_->drafter_bytes()) / 1073741824.0, model_->draft_depth(1));
    if (eo.snapshots > 0)
      std::fprintf(stderr, "server: prefix cache on: up to %d snapshots of %.1f MiB on the card (the sliding layers' KV rings), mark from %d tokens\n", eo.snapshots,
                   static_cast<double>(EngineModel::snapshot_bytes(c, eo.prefill_chunk)) / 1048576.0, o.prefix_mark_min);
    else
      std::fprintf(stderr, "server: prefix cache off\n");
    // --kv-spill-dir / --kv-spill-gib: a directory that will not open is not fatal, the server runs without the tier
    if (!o.kv_spill_dir.empty()) {
      std::string serr;
      if (model_->spill_init(o.kv_spill_dir, static_cast<uint64_t>(o.kv_spill_gib * 1073741824.0), &serr))
        std::fprintf(stderr, "server: Tier-2 KV spill on: %s (%s); a sequence of 100,000 tokens is %.2f GiB\n", o.kv_spill_dir.c_str(), serr.c_str(),
                     static_cast<double>(model_->spill_record_bytes(100000)) / 1073741824.0);
      else
        std::fprintf(stderr, "server: Tier-2 KV spill OFF (%s): the prefix cache on the card is the only tier\n", serr.c_str());
    }
  }
  core::StepModel &step_model() override { return *model_; }
  int64_t vocab() const override { return model_->vocab(); }
  double prefill_part_ms() const override { return 0.0; }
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
};

std::string plan(const serve::Options &o, const model::ModelConfig &cfg, std::string_view) {
  check(o);
  constexpr double G = 1073741824.0;
  const auto ck = model::Checkpoint::open(o.model_dir);
  const auto arch = model::open_arch(cfg);
  model::DeployParams p;
  p.cards = 1;
  p.context = o.context;
  p.seqs = o.slots;
  p.kv_bytes = o.kv == "bf16" ? 2 : 1;
  const model::Budget b = arch->budget(ck, p);
  serve::MemPlan m;
  m.arch = "muse";
  m.exact = true;
  m.cards = 1;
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
    m.kv_gib += snapshots(o, c) * static_cast<double>(EngineModel::snapshot_bytes(c, chunk_of(o))) / G;  // the snapshots' rings, on the card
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
