// Xenithium · muse arch: the serving backend for Muse-Glimmer-1.5-30B (text only, one B70 card).
// Changed in 2026 by nxtlvltech: new file for the GPU/engine path (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/muse/serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

#include "xenithium/arch/muse/config.hpp"
#include "xenithium/arch/common/vision.hpp"
#include "xenithium/arch/muse/engine_model.hpp"
#include "xenithium/arch/muse/vision.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/util/cards.hpp"

namespace xenithium::arch::muse {
namespace {

void check(const serve::Options &o) {
  // (--card 1 with XEN_MUSE_CARD2=0: the first layers on device 1, the head and the drafter on device 0)
  if (o.tp != 1 || o.card < 0 || o.card > 1) throw serve::OptionError("Muse runs with --tp 1 (a second card: XEN_MUSE_CARD2) and --card 0 or 1");
  if (o.kv != "bf16") throw serve::OptionError("Muse serves --kv bf16 KV only for now (int8 KV for 1M context is the follow-up)");
  if (o.slots < 1 || o.slots > 8) throw serve::OptionError("Muse serves --slots 1..8");
  // (--drafter defaults to 1 for the MTP-carrying archs; Muse has no MTP layer and ignores it. --drafter-model: the
  // DFlash 2 checkpoint, Muse-Glimmer-1.5-30B-assistant)
  if (!o.mtp.empty()) throw serve::OptionError("Muse has no MTP drafter (--drafter-model takes its DFlash 2 drafter)");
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

// The server's image hook: an image -> the encoder's input -> the store's ids. The template prints <|patch|> once per
// image; the server puts <|image_start|> / <|image_end|> around the ids (image_wrap).
class Media final : public server::MediaHook {
 public:
  Media(arch::VisionStore &st, const VisionSpec &vs, int max_tokens) : st_(st), vs_(vs), max_tokens_(max_tokens) {}
  bool add_image(const util::Image &img, Tokens &out, int &status, std::string &err, uint64_t owner) override {
    model::VisionInput in;
    status = 400;
    if (!vision_preprocess(vs_, img, max_tokens_, in, err)) return false;
    auto lease = st_.add(std::move(in), err, owner);
    if (!lease) {
      status = err.rfind("the image needs", 0) == 0 ? 400 : 503;
      return false;
    }
    out.base = lease->base, out.count = lease->tokens;
    out.lease = std::move(lease);
    return true;
  }
  int32_t image_token() const override { return vs_.vc.image_token; }
  int64_t max_pixels() const override { return static_cast<int64_t>(max_tokens_) * vs_.vc.patch * vs_.vc.merge * vs_.vc.patch * vs_.vc.merge; }
  int32_t vision_start() const override { return vs_.vc.vision_start; }
  int32_t vision_end() const override { return vs_.vc.vision_end; }
  bool image_wrap() const override { return true; }

 private:
  arch::VisionStore &st_;
  VisionSpec vs_;
  int max_tokens_;
};

class Backend final : public serve::Backend {
 public:
  explicit Backend(const serve::Options &o) {
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    fab_ = std::make_unique<Fabric>(*loader_, serve::cards_for(*loader_, o.tp, o.card, "muse", true), false);
    EngineOptions eo;
    eo.context = o.context;
    eo.slots = o.slots;
    // XEN_MUSE_STEP_ROWS: the largest step's rows (default 8 a slot, up to 64); XEN_MUSE_WIDE_FROM: the sequences from
    // which each gets its own 8 rows on the many-row GEMMs (default 3; fewer share one 8-row step)
    if (const char *e = std::getenv("XEN_MUSE_STEP_ROWS")) eo.step_rows = std::atoi(e);
    if (const char *e = std::getenv("XEN_MUSE_WIDE_FROM")) eo.wide_from = std::atoi(e);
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
    // XEN_MUSE_TREE=<n>: the drafter drafts a best-first tree of up to n nodes (1..7) instead of a chain
    if (const char *e = std::getenv("XEN_MUSE_TREE")) eo.drafter_tree = std::atoi(e);
    // XEN_MUSE_CARD2=<device>: a second card takes the layers from XEN_MUSE_SPLIT on (default half), the head and the
    // drafter. No peer copies: a call's rows cross once through host memory.
    if (const char *e = std::getenv("XEN_MUSE_CARD2"); e && *e) {
      const int r = std::atoi(e);
      if (r < 0 || static_cast<size_t>(r) >= loader_->size()) throw serve::OptionError("XEN_MUSE_CARD2: no such device");
      fab2_ = std::make_unique<Fabric>(*loader_, std::vector<size_t>{static_cast<size_t>(r)}, false);
      eo.fab2 = fab2_.get();
      if (const char *sp = std::getenv("XEN_MUSE_SPLIT")) eo.split = std::atoi(sp);
      // XEN_MUSE_TP=<n>: a verify's MLPs on both cards at once, the other card on n x 128 of the hidden columns (0 = off)
      if (const char *tp = std::getenv("XEN_MUSE_TP")) eo.tp_far = std::atoi(tp);
      if (const char *w = std::getenv("XEN_MUSE_TP_WIRE")) eo.tp_wire16 = std::string_view(w) == "bf16";
    }
    model_ = std::make_unique<EngineModel>(*fab_, o.model_dir, eo);
    if (o.slots > 1)
      std::fprintf(stderr, "server: %d slots of %lld tokens, %.2f GiB of KV each; a step's %d rows are shared between the sequences decoding\n", o.slots,
                   static_cast<long long>(o.context), static_cast<double>(EngineModel::slot_kv_bytes(c, o.context, eo.prefill_chunk)) / 1073741824.0, model_->max_rows());
    if (model_->cards() == 2)
      std::fprintf(stderr, "server: two cards: layers 0-%d on the first, %d-%d, the head and the drafter on the second; a prompt is read by both at once\n",
                   model_->split_layer() - 1, model_->split_layer(), model_->config().layers - 1);
    if (!eo.drafter_dir.empty())
      std::fprintf(stderr, "server: drafter %s: DFlash 2, %s matrices, %.2f GiB on the card, up to %d drafts per step\n", eo.drafter_dir.c_str(),
                   eo.drafter_dense_bytes == 2 ? "bf16" : o.drafter_int4 ? "int4" : "int8", static_cast<double>(model_->drafter_bytes()) / 1073741824.0, model_->draft_depth(1));
    if (eo.snapshots > 0)
      std::fprintf(stderr, "server: prefix cache on: up to %d snapshots of %.1f MiB on the card (the sliding layers' KV rings), mark from %d tokens\n", eo.snapshots,
                   static_cast<double>(EngineModel::snapshot_bytes(c, eo.prefill_chunk)) / 1048576.0, o.prefix_mark_min);
    else
      std::fprintf(stderr, "server: prefix cache off\n");
    // --vision 1: the image encoder from the folder's vision.safetensors. An image takes at most --vision-max-pixels
    // / (28 x 28) tokens (and never more than the processor's 4096); the store keeps --vision-images of that size.
    if (o.vision) {
      const model::Checkpoint vck = model::Checkpoint::open(o.model_dir, false);
      VisionSpec vs;
      std::string why;
      if (!VisionSpec::load(o.model_dir, vck, vs, why)) throw serve::OptionError("--vision 1: " + why);
      const int unit = vs.vc.patch * vs.vc.merge;
      vis_tokens_ = static_cast<int>(std::clamp<long long>(o.vision_max_pixels / (unit * unit), 64, vs.max_tokens));
      auto tower = std::make_unique<VisionTower>(*fab_, 0, vck, vs, vis_tokens_ * 4);
      const int64_t rows = static_cast<int64_t>(vis_tokens_) * std::max(1, o.vision_images);
      vis_ = std::make_unique<arch::VisionStore>(*fab_, std::move(tower), vs.vc, model_->vocab(), rows);
      model_->set_vision(vis_.get());
      hook_ = std::make_unique<Media>(*vis_, vs, vis_tokens_);
      std::fprintf(stderr, "server: vision on: ViT %d blocks, an image up to %d tokens (%d x %d px patches of %d), %d images held; up to %.2f GiB on the card\n", vs.vc.depth,
                   vis_tokens_, vs.vc.patch, vs.vc.patch, vs.vc.merge * vs.vc.merge, std::max(1, o.vision_images),
                   static_cast<double>(VisionTower::bytes(vs, vis_tokens_ * 4) + arch::VisionStore::pool_bytes(vs.vc, rows)) / 1073741824.0);
    }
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
  server::MediaHook *media() override { return hook_.get(); }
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
  std::unique_ptr<Fabric> fab_, fab2_;
  std::unique_ptr<EngineModel> model_;
  std::unique_ptr<arch::VisionStore> vis_;
  std::unique_ptr<Media> hook_;
  int vis_tokens_ = 0;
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
