// B-Line · Ling-3.3-flash serving backend (--arch ling33, TP4/6/8/12, --graphs, --copy-lookup, --kv-spill-dir, --vision/--vision-cpu, --plan).
#include "xenithium/arch/ling33/serve.hpp"
#include "xenithium/util/page_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "xenithium/arch/ling33/config.hpp"
#include "xenithium/arch/ling33/engine_gpu.hpp"
#include "xenithium/arch/ling33/pack_loader.hpp"
#include "xenithium/core/media_span.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/video.hpp"
#include "xenithium/vision/ling33_vision.hpp"

namespace xenithium::arch::ling33 {

namespace {

constexpr int32_t kLing33ImagePadToken = 157157;
constexpr int32_t kLing33VisionStartToken = 157158;
constexpr int32_t kLing33VisionEndToken = 157159;

inline bool env_bool(const char *name, bool def_val) {
  const char *v = std::getenv(name);
  if (!v || !*v) return def_val;
  return std::atoi(v) != 0;
}

bool ling33_tp_valid(int tp) {
  return tp == 1 || tp == 2 || tp == 4 || tp == 6 || tp == 8 || tp == 12;
}

void check_options(const serve::Options &o, const model::ModelConfig &cfg) {
  (void)cfg;
  if (!ling33_tp_valid(o.tp)) {
    throw serve::OptionError("--tp " + std::to_string(o.tp) + ": ling33 supports --tp 4, 6, 8, or 12 (plus 1/2 for bring-up)");
  }
  if (o.kv != "int8" && o.kv != "int4") {
    throw serve::OptionError("--kv " + o.kv + ": ling33 supports --kv int8 (default) or --kv int4");
  }
  if (o.slots < 1 || o.slots > 16) {
    throw serve::OptionError("--slots " + std::to_string(o.slots) + ": ling33 supports 1..16 slots");
  }
  if (o.context < 128 || o.context > 1048576) {
    throw serve::OptionError("--context " + std::to_string(o.context) + ": ling33 supports 128..1048576");
  }
  // C10/C11 fail-fast hygiene: Ling-3.3 has no trained DBlaze drafter yet (Phase 4 pending).
  if (!o.drafter_model.empty()) {
    throw serve::OptionError("--drafter-model: ling33 has no trained drafter yet (Phase 4 DBlaze-Ling33 pending)");
  }
}

class Ling33VisionStore final : public Ling33VisionHook {
 public:
  Ling33VisionStore(std::unique_ptr<vision::Ling33VisionEncoder> enc, int32_t vocab_base,
                    int64_t max_pixels, int max_images)
      : enc_(std::move(enc)),
        max_pixels_(max_pixels > 0 ? max_pixels : int64_t(4194304)),
        max_images_(std::max(1, max_images)),
        state_(std::make_shared<StoreState>(vocab_base)) {}

  int64_t max_pixels() const { return max_pixels_; }

  bool add_image(const util::Image &img, server::MediaHook::Tokens &out, int &status, std::string &err) {
    const core::MediaHash128 h = core::media_image_hash_128(
        img.rgb.data(), img.rgb.size(), img.w, img.h, "ling33-qwen3vit-v1", max_pixels_);
    std::shared_ptr<const CachedEmb> cached = state_->emb_cache.get(h);
    if (!cached) {
      auto fresh = std::make_shared<CachedEmb>();
      vision::Ling33GridPlan plan;
      double ms = 0.0;
      {
        std::lock_guard<std::mutex> lk(enc_mu_);
        if (!enc_->encode(img, fresh->emb, plan, ms, err, max_pixels_)) {
          status = 400;
          return false;
        }
      }
      fresh->n_tok = plan.out_tokens();
      if (fresh->n_tok <= 0 || fresh->emb.size() != static_cast<size_t>(fresh->n_tok) * 4096u) {
        status = 500;
        err = "ling33 vision encoder returned unexpected embedding shape";
        return false;
      }
      state_->emb_cache.put(h, fresh, fresh->emb.size() * sizeof(uint16_t));
      cached = std::move(fresh);
    }

    std::lock_guard<std::mutex> lk(state_->mu);
    if (static_cast<int>(state_->entries.size()) >= max_images_) {
      status = 503;
      err = "ling33 vision store full; retry";
      return false;
    }
    const int64_t base = state_->next_id;
    state_->next_id += cached->n_tok;
    const uint64_t handle = ++state_->next_handle;
    state_->entries.emplace(handle, Entry{base, cached->n_tok, cached});

    std::weak_ptr<StoreState> weak_st = state_;
    out.base = base;
    out.count = cached->n_tok;
    out.lease = std::shared_ptr<void>(nullptr, [weak_st, handle](void *) {
      if (auto st = weak_st.lock()) {
        std::lock_guard<std::mutex> g(st->mu);
        st->entries.erase(handle);
      }
    });
    return true;
  }

  bool lookup_embedding(int32_t token_id, uint16_t *out_bf16_hidden) const override {
    std::lock_guard<std::mutex> lk(state_->mu);
    for (const auto &kv : state_->entries) {
      const auto &e = kv.second;
      if (token_id >= e.base && token_id < e.base + e.count) {
        const size_t idx = static_cast<size_t>(token_id - e.base);
        std::memcpy(out_bf16_hidden, e.cached->emb.data() + idx * 4096u, 4096u * sizeof(uint16_t));
        return true;
      }
    }
    return false;
  }

 private:
  struct CachedEmb {
    int n_tok = 0;
    std::vector<uint16_t> emb;
  };
  struct Entry {
    int64_t base = 0;
    int count = 0;
    std::shared_ptr<const CachedEmb> cached;
  };
  struct StoreState {
    explicit StoreState(int32_t vb) : next_id(static_cast<int64_t>(vb) + 1024) {}
    core::MediaEmbLruCache<CachedEmb> emb_cache;
    std::mutex mu;
    int64_t next_id = 0;
    uint64_t next_handle = 0;
    std::unordered_map<uint64_t, Entry> entries;
  };
  std::unique_ptr<vision::Ling33VisionEncoder> enc_;
  int64_t max_pixels_ = 4194304;
  int max_images_ = 16;
  mutable std::mutex enc_mu_;
  std::shared_ptr<StoreState> state_;
};

class Ling33MediaHook final : public server::MediaHook {
 public:
  Ling33MediaHook(Ling33VisionStore &store, const std::string &ffmpeg_hint) : store_(store) {
    std::string why;
    const std::string hint = ffmpeg_hint.empty() ? std::string(util::kDefaultFfmpeg) : ffmpeg_hint;
    (void)util::find_video_tools(hint, tools_, why);
  }
  bool add_image(const util::Image &img, Tokens &out, int &status, std::string &err, uint64_t) override {
    return store_.add_image(img, out, status, err);
  }
  int32_t image_token() const override { return kLing33ImagePadToken; }
  int32_t image_start() const override { return kLing33VisionStartToken; }
  int32_t image_end() const override { return kLing33VisionEndToken; }
  int64_t max_pixels() const override { return store_.max_pixels(); }
  std::string media_tag() const override { return "ling33-qwen3vit-v1"; }
  bool decode_image_aux(const std::string &bytes, util::Image &out, std::string &err) override {
    if (tools_.ffmpeg.empty()) return false;
    return util::decode_image_ffmpeg(bytes, tools_, 30.0, out, err);
  }

 private:
  Ling33VisionStore &store_;
  util::VideoTools tools_;
};

class Ling33Backend final : public serve::Backend {
 public:
  Ling33Backend(std::unique_ptr<l0::Loader> loader, std::unique_ptr<Fabric> fab,
                std::unique_ptr<Ling33GpuEngine> eng,
                std::unique_ptr<Ling33VisionStore> vstore,
                std::unique_ptr<Ling33MediaHook> media,
                std::vector<server::Device> devs)
      : loader_(std::move(loader)),
        fab_(std::move(fab)),
        eng_(std::move(eng)),
        vstore_(std::move(vstore)),
        media_(std::move(media)),
        devs_(std::move(devs)) {
    if (vstore_) eng_->set_vision_hook(vstore_.get());
  }

  ~Ling33Backend() noexcept override {
    if (eng_) eng_->set_vision_hook(nullptr);
    media_.reset();
    vstore_.reset();
    eng_.reset();
    fab_.reset();
    loader_.reset();
  }

  core::StepModel &step_model() override { return *eng_; }
  int64_t vocab() const override { return eng_->vocab(); }
  double prefill_part_ms() const override { return 40.0; }
  void start(core::BatchEngine &engine, const text::Tokenizer &tok, bool warmup) override {
    (void)engine, (void)tok, (void)warmup;
  }
  server::MediaHook *media() override { return media_.get(); }
  std::vector<server::Device> devices() const override { return devs_; }
  std::string drafter() const override { return "none"; }

 private:
  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<Ling33GpuEngine> eng_;
  std::unique_ptr<Ling33VisionStore> vstore_;
  std::unique_ptr<Ling33MediaHook> media_;
  std::vector<server::Device> devs_;
};

std::string plan(const serve::Options &o, const model::ModelConfig &cfg, std::string_view arch_id) {
  check_options(o, cfg);
  const Config lcfg = Config::parse(cfg);
  const model::Checkpoint ck = model::Checkpoint::open(o.model_dir, false);
  const Ling33PackSummary sum = detect_ling33_pack_summary(ck, lcfg);
  const double card_gib = (o.emu_card == "b60") ? 23.8 : (o.emu_card == "b50" ? 15.8 : 31.85);
  const double reserve_gib = std::max(1.0, o.reserve_gib);
  const Ling33PlacementPlan pp = plan_ling33_placement(
      lcfg, sum, o.tp, card_gib, reserve_gib, o.context, o.slots,
      (o.kv == "int4") ? 0 : 1, /*cpu_embed=*/true, /*kv_token_split=*/false);

  serve::MemPlan m;
  m.arch = std::string(arch_id);
  m.exact = true;
  m.cards = o.tp;
  m.card_gib = card_gib;
  m.weights_gib = pp.trunk_vram_gib_per_card;
  m.kv_gib = pp.csa_kv_gib_per_card;
  m.state_gib = pp.kda_state_gib_per_card;
  m.scratch_gib = reserve_gib;
  m.hot_gib = pp.hot_routed_vram_gib_per_card;
  m.hot_experts = static_cast<int64_t>(pp.hot_experts_per_layer_per_card) * static_cast<int64_t>(o.tp) *
                  static_cast<int64_t>(sum.n_moe_layers);
  m.experts_total = static_cast<int64_t>(lcfg.n_routed_experts) * static_cast<int64_t>(sum.n_moe_layers);
  m.moe_layers = sum.n_moe_layers;
  m.kv_tokens = static_cast<int64_t>(o.context) * static_cast<int64_t>(o.slots);
  m.context = o.context;
  m.slots = o.slots;
  m.cold_gib = pp.cold_routed_host_gib_total;
  m.embed_gib = (static_cast<double>(lcfg.vocab) * static_cast<double>(lcfg.hidden) * 2.0) / 1073741824.0;
  return serve::plan_json(m);
}

std::unique_ptr<serve::Backend> open(const serve::Options &o, const model::ModelConfig &cfg, std::string_view arch_id) {
  (void)arch_id;
  check_options(o, cfg);
  const Config lcfg = Config::parse(cfg);
  auto loader = std::make_unique<l0::Loader>();
  if (static_cast<int>(loader->size()) < o.tp) {
    throw serve::OptionError("--tp " + std::to_string(o.tp) + ": ling33 needs " + std::to_string(o.tp) +
                             " visible devices, found " + std::to_string(loader->size()));
  }
  std::vector<size_t> ranks;
  if (o.tp == 1) {
    if (static_cast<size_t>(o.card) >= loader->size()) {
      throw serve::OptionError("--card " + std::to_string(o.card) + ": device index OOB");
    }
    ranks.push_back(static_cast<size_t>(o.card));
  } else {
    ranks.reserve(static_cast<size_t>(o.tp));
    for (int i = 0; i < o.tp; ++i) ranks.push_back(static_cast<size_t>(i));
  }

  auto fab = std::make_unique<Fabric>(*loader, ranks, /*profiling=*/false);
  const model::Checkpoint ck = model::Checkpoint::open(o.model_dir, false);

  // C04: Real live Sysman free-VRAM guard (PR #90 / Issue #115) BEFORE sizing hot/cold experts!
  const double live_free_gib = serve::vram_free_gib(*loader, *fab);
  const double emu_gib = (o.emu_card == "b60") ? 23.8 : (o.emu_card == "b50" ? 15.8 : 0.0);

  Ling33GpuOptions gopt;
  gopt.slots = o.slots;
  gopt.max_ctx = o.context;
  gopt.max_rows = std::clamp(o.step_rows > 0 ? o.step_rows : 16, 1, 16);
  gopt.prefill_chunk = std::clamp(o.prefill_chunk > 0 ? o.prefill_chunk : 64, 1, 64);
  gopt.kv_int4 = (o.kv == "int4");
  gopt.cpu_embed = true;
  gopt.wire_i8 = true;
  gopt.bcs_pf_on = env_bool("XEN_LING33_BCS_PREFILL", true);
  gopt.graphs = o.graphs;
  gopt.copy_lookup = (o.copy_lookup != 0) || env_bool("XEN_LING33_COPY_LOOKUP", false);
  gopt.prefix_cache = (o.prefix_cache != 0);
  gopt.prefix_cache_gib = o.prefix_cache_gib;
  gopt.reserve_gib = std::max(1.0, o.reserve_gib);
  const bool vision_on = vision::ling33_vision_enabled(o.vision, o.vision_explicit, o.vision_cpu);
  gopt.release_weight_page_cache = (o.release_weight_page_cache != 0) && !vision_on;
  if (emu_gib > 0.0) {
    gopt.vram_gib = (live_free_gib > 2.0) ? std::min(emu_gib, live_free_gib) : emu_gib;
  } else if (live_free_gib > 2.0) {
    // Clamp to live Sysman free VRAM (never exceeding default 31.85 GiB B70 ceiling unless larger card detected,
    // and always tightening when peer processes occupy VRAM).
    gopt.vram_gib = std::min(live_free_gib, 128.0);
  }

  auto eng = std::make_unique<Ling33GpuEngine>(*fab, ck, lcfg, gopt);

  // C12: Optional Tier-2 persistent NVMe KV spillover (--kv-spill-dir)
  if (!o.kv_spill_dir.empty()) {
    std::string serr;
    const uint64_t cap = (o.kv_spill_gib > 0.0) ? static_cast<uint64_t>(o.kv_spill_gib * 1073741824.0) : 0ULL;
    if (eng->spill_init(o.kv_spill_dir, cap, &serr)) {
      const int64_t sample_ctx = std::min<int64_t>(o.context, 32768);
      std::fprintf(stderr, "server: ling33 Tier-2 KV spill (NVMe): %s (cap %.2f GiB, ~%.3f GiB/seq @ %lldK)\n",
                   o.kv_spill_dir.c_str(), static_cast<double>(eng->spill_cap_bytes()) / 1073741824.0,
                   static_cast<double>(eng->spill_record_bytes(sample_ctx)) / 1073741824.0,
                   static_cast<long long>(sample_ctx / 1024));
    } else {
      std::fprintf(stderr, "server: ling33 Tier-2 KV spill disabled: %s\n", serr.c_str());
    }
  }

  std::unique_ptr<Ling33VisionStore> vstore;
  std::unique_ptr<Ling33MediaHook> media;
  if (vision_on) {
    const bool cpu_only = (o.vision_cpu != 0);
    const std::string vpath = vision::resolve_ling33_vision_path(o.model_dir, o.vision_model);
    const int last_card = static_cast<int>(ranks.back());
    vision::Ling33VisionConfig vcfg;
    auto enc = std::make_unique<vision::Ling33VisionEncoder>(vpath, vcfg, cpu_only, cpu_only ? -1 : last_card);
    std::fprintf(stderr, "server: ling33 vision loaded (%s, card=%d, gpu=%.2f GiB, host=%.2f GiB, %.2fs)\n",
                 enc->stats().cpu_offload ? "CPU-offload" : "GPU-isolated",
                 enc->stats().gpu_card,
                 static_cast<double>(enc->stats().gpu_bytes) / 1073741824.0,
                 static_cast<double>(enc->stats().host_bytes) / 1073741824.0,
                 enc->stats().load_seconds);
    vstore = std::make_unique<Ling33VisionStore>(std::move(enc), lcfg.vocab, o.vision_max_pixels, o.vision_images);
    media = std::make_unique<Ling33MediaHook>(*vstore, o.vision_ffmpeg);
  }

  const auto &pp = eng->placement_plan();
  std::fprintf(stderr,
               "server: ling33 loaded TP%d (sysman_free=%.2f GiB, vram=%.2f GiB/card, free=%.2f GiB/card, hot=%d/exp cold=%d/exp, cold_host=%.2f GiB, wire_i8=%d, bcs_pf=%d, graphs=%d, copy_lookup=%d, snaps=%d, spill=%d, vision=%d)\n",
               o.tp, live_free_gib, pp.total_vram_gib_per_card, pp.free_vram_gib_per_card,
               pp.hot_experts_per_layer_per_card, pp.cold_experts_per_layer_per_card,
               pp.cold_routed_host_gib_total, gopt.wire_i8 ? 1 : 0, gopt.bcs_pf_on ? 1 : 0,
               gopt.graphs ? 1 : 0, gopt.copy_lookup ? 1 : 0, eng->snap_capacity(),
               eng->spill_on() ? 1 : 0, media ? 1 : 0);

  auto devs = serve::devices_of(*loader, *fab);
  if (vision_on && o.release_weight_page_cache != 0) {
    std::vector<std::string> shard_paths;
    shard_paths.reserve(ck.shards().size() + 4);
    auto add_st = [&](const std::string &path) {
      if (path.size() < 12 || path.compare(path.size() - 12, 12, ".safetensors") != 0) return;
      std::error_code cec;
      const auto canon = std::filesystem::weakly_canonical(path, cec);
      const std::string key = cec ? path : canon.string();
      if (std::find(shard_paths.begin(), shard_paths.end(), key) == shard_paths.end())
        shard_paths.push_back(key);
    };
    for (const auto &sh : ck.shards()) add_st(sh.path);
    const std::string vpath = vision::resolve_ling33_vision_path(o.model_dir, o.vision_model);
    std::error_code ec;
    if (std::filesystem::is_directory(vpath, ec)) {
      for (const auto &ent : std::filesystem::recursive_directory_iterator(vpath, ec)) {
        if (ent.is_regular_file(ec)) add_st(ent.path().string());
      }
    } else {
      add_st(vpath);
    }
    util::PageCacheReleaseOptions pco;
    pco.skip_mmap_backed = true;
    pco.skip_open_fds = true;
    const auto pst = util::release_weight_files_page_cache(shard_paths, pco);
    std::fprintf(stderr,
                 "ling33: released OS weight page cache (%zu/%zu shards, %.2f GiB; skipped mmap=%zu open=%zu excl=%zu)\n",
                 pst.files_released, shard_paths.size(),
                 static_cast<double>(pst.bytes_released) / 1073741824.0,
                 pst.files_skipped_mmap, pst.files_skipped_open_fd, pst.files_skipped_excluded);
  }
  return std::make_unique<Ling33Backend>(std::move(loader), std::move(fab), std::move(eng),
                                         std::move(vstore), std::move(media), std::move(devs));
}

}  // namespace

serve::BackendEntry serve_entry() {
  return serve::BackendEntry{
      .name = "ling33",
      .archs = {"ling33"},
      .open = &open,
      .plan = &plan,
      .lora_archs = {},
  };
}

}  // namespace xenithium::arch::ling33
