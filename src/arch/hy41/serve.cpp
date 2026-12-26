#include "xenithium/arch/hy41/serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "xenithium/arch/hy41/config.hpp"
#include "xenithium/core/media_span.hpp"
#include "xenithium/arch/hy41/engram.hpp"
#include "xenithium/arch/hy41/model.hpp"
#include "xenithium/serve/vision_headroom.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/hybrid_kv.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/video.hpp"
#include "xenithium/vision/hy41_vision.hpp"

namespace xenithium::arch::hy41 {

namespace {

constexpr int32_t kHy41ImagePadToken = 120120;  // <｜hy_image▁pad:opensource｜>

std::string resolve_hy41_vision_dir(const std::string &model_dir, const std::string &vision_opt) {
  try {
    return vision::resolve_hy41_vision_path(model_dir, vision_opt);
  } catch (const std::exception &e) {
    throw serve::OptionError(e.what());
  }
}

int64_t hy41_vision_pixels(const serve::Options &o) {
  return (o.vision_max_pixels > 0) ? o.vision_max_pixels : (int64_t(2048) * 2048);
}

// Peak VRAM footprint of Hy4.1 vision on Card 0.
// Hy41VisionEncoder serializes GPU forward passes under enc_mu_ and stores cached image embeddings
// in host RAM (MediaEmbLruCache), so peak GPU scratch is strictly single-image regardless of vision_images.
// check_options() validates resolve_hy41_vision_dir() before Backend construction.
double hy41_vision_vram_gib(const serve::Options &o) {
  if (!vision::hy41_vision_enabled(o.vision, o.vision_explicit, o.vision_cpu) || o.vision_cpu != 0) return 0.0;
  namespace fs = std::filesystem;
  const fs::path vp(resolve_hy41_vision_dir(o.model_dir, o.vision_model));
  const vision::Hy41VisionConfig vcfg = vision::load_hy41_vision_config_from_path(vp.string());
  double weights_gib = 0.87;
  std::error_code ec;
  uint64_t sz = 0;
  if (fs::is_regular_file(vp, ec)) {
    sz = fs::file_size(vp, ec);
  } else if (fs::is_directory(vp, ec)) {
    for (const char *fn : {"hy41_vision.safetensors", "vision_siglip2_q8.safetensors",
                           "vision_siglip2_bf16.safetensors", "vision.safetensors", "model.safetensors"}) {
      if (fs::is_regular_file(vp / fn, ec)) {
        sz = fs::file_size(vp / fn, ec);
        break;
      }
    }
  }
  if (sz > 0) weights_gib = std::clamp(static_cast<double>(sz) / 1073741824.0, 0.55, 1.15);
  const double scratch_gib =
      static_cast<double>(vision::hy41_vision_scratch_bytes(vcfg, hy41_vision_pixels(o))) / 1073741824.0;
  return weights_gib + scratch_gib + 0.15;
}

// Thread-safe virtual-token embedding store for Hy4.1 SigLIP2 AnyRes Vision!
// Leases hold a weak_ptr<StoreState> so teardown with in-flight requests can NEVER dereference a dangling pointer.
class Hy41VisionStore final : public VisionHook {
 public:
  Hy41VisionStore(std::unique_ptr<vision::Hy41VisionEncoder> enc, int32_t vocab_base, int64_t max_pixels, int max_images)
      : enc_(std::move(enc)),
        vocab_base_(vocab_base),
        max_pixels_(max_pixels > 0 ? max_pixels : int64_t(2048) * 2048),
        max_images_(std::max(1, max_images)),
        state_(std::make_shared<StoreState>(vocab_base)) {}

  int64_t max_pixels() const { return max_pixels_; }

  bool add_image(const util::Image &img, server::MediaHook::Tokens &out, int &status, std::string &err) {
    const core::MediaHash128 h = core::media_image_hash_128(
        img.rgb.data(), img.rgb.size(), img.w, img.h, "hy41-siglip2-v1", max_pixels_);
    std::shared_ptr<const CachedEmb> cached = state_->emb_cache.get(h);
    const bool cache_hit = (cached != nullptr);
    double ms = 0.0;
    if (!cached) {
      auto fresh = std::make_shared<CachedEmb>();
      vision::Hy41GridPlan plan;
      {
        std::lock_guard<std::mutex> lk(enc_mu_);
        if (!enc_->encode(img, fresh->emb, plan, ms, err, max_pixels_)) {
          status = 400;
          return false;
        }
      }
      fresh->n_tok = plan.out_tokens();
      if (fresh->n_tok <= 0 || fresh->emb.size() != static_cast<size_t>(fresh->n_tok) * 3072u) {
        status = 500;
        err = "hy41 vision encoder returned unexpected embedding shape";
        return false;
      }
      const size_t entry_bytes = fresh->emb.size() * sizeof(uint16_t);
      state_->emb_cache.put(h, fresh, entry_bytes);
      cached = std::move(fresh);
    }
    const int n_tok = cached->n_tok;

    int64_t base_id = 0;
    uint64_t handle = 0;
    {
      std::lock_guard<std::mutex> lk(state_->mu);
      if (static_cast<int>(state_->entries.size()) >= max_images_) {
        status = 503;
        err = "hy41 vision store full (retry)";
        return false;
      }
      // Allocate collision-free virtual token ID span [base_id .. base_id + n_tok)
      auto overlaps = [&](int64_t b, int c) {
        for (const auto &[eh, e] : state_->entries) {
          (void)eh;
          if (b < e.base + e.count && b + c > e.base) return true;
        }
        return false;
      };
      if (state_->next_id + n_tok > 1000000000ll) state_->next_id = static_cast<int64_t>(vocab_base_) + 1024;
      int guard = 0;
      while (overlaps(state_->next_id, n_tok) && guard < max_images_ + 4) {
        state_->next_id += n_tok + 64;
        if (state_->next_id + n_tok > 1000000000ll) state_->next_id = static_cast<int64_t>(vocab_base_) + 1024;
        ++guard;
      }
      if (overlaps(state_->next_id, n_tok)) {
        status = 503;
        err = "hy41 vision store ID space temporarily full";
        return false;
      }
      base_id = state_->next_id;
      state_->next_id += n_tok;
      handle = ++state_->next_handle;
      state_->entries.emplace(handle, Entry{base_id, n_tok, cached});
    }

    std::weak_ptr<StoreState> weak_state = state_;
    out.lease = std::shared_ptr<void>(nullptr, [weak_state, handle](void *) {
      if (auto st = weak_state.lock()) {
        std::lock_guard<std::mutex> lk(st->mu);
        st->entries.erase(handle);
      }
    });
    out.base = base_id;
    out.count = n_tok;
    out.explicit_ids.clear();
    if (cache_hit) {
      std::fprintf(stderr, "hy41 vision: cache hit %dx%d -> %d tokens (0.0 ms, ViT skipped)\n", img.w, img.h, n_tok);
    }
    return true;
  }

  bool lookup_embedding(int32_t token_id, uint16_t *out_bf16_3072) const override {
    std::lock_guard<std::mutex> lk(state_->mu);
    for (const auto &[h, e] : state_->entries) {
      (void)h;
      if (token_id >= e.base && token_id < e.base + e.count) {
        const size_t idx = static_cast<size_t>(token_id - e.base);
        std::memcpy(out_bf16_3072, e.cached->emb.data() + idx * 3072u, 3072u * sizeof(uint16_t));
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
  std::unique_ptr<vision::Hy41VisionEncoder> enc_;
  int32_t vocab_base_ = 120832;
  int64_t max_pixels_ = 4194304;
  int max_images_ = 8;
  mutable std::mutex enc_mu_;
  std::shared_ptr<StoreState> state_;
};

class Hy41MediaHook final : public server::MediaHook {
 public:
  Hy41MediaHook(Hy41VisionStore &store, const std::string &ffmpeg_hint) : store_(store) {
    std::string why;
    const std::string hint = ffmpeg_hint.empty() ? std::string(util::kDefaultFfmpeg) : ffmpeg_hint;
    (void)util::find_video_tools(hint, tools_, why);
  }
  bool add_image(const util::Image &img, Tokens &out, int &status, std::string &err, uint64_t) override {
    return store_.add_image(img, out, status, err);
  }
  int32_t image_token() const override { return kHy41ImagePadToken; }
  int32_t image_start() const override { return -1; }
  int32_t image_end() const override { return -1; }
  int64_t max_pixels() const override { return store_.max_pixels(); }
  std::string media_tag() const override { return "hy41-siglip2-v1"; }
  bool decode_image_aux(const std::string &bytes, util::Image &out, std::string &err) override {
    if (tools_.ffmpeg.empty()) return false;
    return util::decode_image_ffmpeg(bytes, tools_, 30.0, out, err);
  }

 private:
  Hy41VisionStore &store_;
  util::VideoTools tools_;
};

void load_dfly_config(const std::filesystem::path &cfg_p) {
  std::ifstream ifs(cfg_p);
  std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  json::Value j;
  std::string jerr;
  if (!json::parse(raw, j, &jerr) || !j.is_object() ||
      (!j.get("dfly_target_kv_layers") && !j.get("num_hidden_layers"))) {
    throw serve::OptionError("hy41 --drafter-model has invalid dfly_config.json: " + cfg_p.string());
  }
}

void check_options(const serve::Options &o) {
  const int tp = o.tp > 0 ? o.tp : 4;
  if (tp < 1 || tp > 4) {
    throw serve::OptionError("hy41 supports --tp 1, 2, 3, or 4 (got " + std::to_string(tp) + ")");
  }
  if (o.kv != "int8" && o.kv != "int4" && o.kv != "int4-swa8" && !o.kv.empty()) {
    throw serve::OptionError("hy41 supports --kv int8, int4, or int4-swa8 (got " + o.kv + ")");
  }
  if (o.slots < 1 || o.slots > 16) {
    throw serve::OptionError("hy41 supports --slots 1..16");
  }
  if (o.context < 2 || o.context > 1048576) {
    throw serve::OptionError("hy41 --context must be 2..1048576");
  }
  if (vision::hy41_vision_enabled(o.vision, o.vision_explicit, o.vision_cpu)) {
    (void)resolve_hy41_vision_dir(o.model_dir, o.vision_model);
  }
  // Issue #76 pre-load drafter validation: fail fast before loading target weights onto GPUs
  if (!o.drafter_model.empty() && (!o.drafter_explicit || o.drafter != 0)) {
    const std::filesystem::path ddir(o.drafter_model);
    const auto cfg_p = ddir / "dfly_config.json";
    const bool has_wt = std::filesystem::exists(ddir / "dfly21.safetensors") ||
                        std::filesystem::exists(ddir / "model.safetensors");
    if (!std::filesystem::exists(cfg_p) || !has_wt) {
      throw serve::OptionError(
          "hy41 --drafter-model must point to a DFly2.1 directory containing dfly_config.json and dfly21.safetensors: " +
          o.drafter_model);
    }
    try {
      load_dfly_config(cfg_p);
      const auto ck = model::Checkpoint::open(o.drafter_model);
      for (const auto &ti : ck.tensors()) {
        const auto &name = ti.name;
        if (name.find(".qweight") != std::string::npos ||
            name.find(".qzeros") != std::string::npos) {
          throw serve::OptionError(
              "hy41 --drafter-model uses unsupported pre-quantized format (" + name +
              "); use standard DFly2.1 safetensors");
        }
      }
    } catch (const serve::OptionError &) {
      throw;
    } catch (const std::exception &e) {
      throw serve::OptionError(std::string("hy41 --drafter-model validation failed: ") + e.what());
    }
  }
}

EngramBackend resolve_engram_backend() {
  if (const char *e = std::getenv("XEN_HY41_ENGRAM_BACKEND"); e && std::string(e) == "pread") {
    return EngramBackend::pread;
  }
  return EngramBackend::mmap;
}

// TP-aware DFly2.1 depth & confidence cutoff resolvers (C11: zero-flag optimal depth per card count!)
int resolve_dfly_depth(int tp, int depth_opt, bool depth_explicit) {
  if (depth_explicit && depth_opt > 0) return std::clamp(depth_opt, 1, 7);
  if (tp <= 1) return 4;
  return 5;
}

double resolve_dfly_cut(int /*tp*/, double cut_opt, bool cut_explicit) {
  if (cut_explicit) return std::clamp(cut_opt, 0.0, 1.0);
  return 0.02;
}

class Backend final : public serve::Backend {
 public:
  explicit Backend(const serve::Options &o) : model_(make_opts(o)) {
    if (vision::hy41_vision_enabled(o.vision, o.vision_explicit, o.vision_cpu)) {
      const double need_gib = std::max(0.85, hy41_vision_vram_gib(o));
      const int vis_card = (o.tp == 1) ? o.card : (o.tp > 0 ? o.tp : 4) - 1;
      const auto vdec = serve::decide_vision_cpu_fallback(
          o.vision_cpu, o.vision_cpu_explicit, serve::card0_vram_free_gib(vis_card), need_gib);
      serve::log_vision_cpu_fallback(vdec);
      const bool cpu_offload = vdec.use_cpu;
      const std::string vpath = resolve_hy41_vision_dir(o.model_dir, o.vision_model);
      auto enc = std::make_unique<vision::Hy41VisionEncoder>(
          cpu_offload ? nullptr : &model_.vision_queue(), vpath, cpu_offload, 16);
      const auto vst = enc->stats();
      const int64_t mpix = hy41_vision_pixels(o);
      vision_store_ = std::make_unique<Hy41VisionStore>(
          std::move(enc), static_cast<int32_t>(model_.vocab()), mpix, std::max(4, o.vision_images));
      media_hook_ = std::make_unique<Hy41MediaHook>(*vision_store_, o.vision_ffmpeg);
      model_.set_vision_hook(vision_store_.get());
      const char *mode_str =
          cpu_offload ? "CPU (0.00 GiB VRAM)" : (vst.q8_modules > 0 ? "GPU Q8-g128" : "GPU BF16");
      std::fprintf(stderr,
                   "server: hy41 SigLIP2 vision loaded (%s, mode=%s, %dL, %d Q8 + %d BF16, GPU=%.2f GiB, host=%.2f GiB, %.2fs, max_pixels=%lld, images=%d)\n",
                   vpath.c_str(), mode_str, vst.layers, vst.q8_modules, vst.bf16_tensors,
                   static_cast<double>(vst.gpu_bytes) / 1073741824.0,
                   static_cast<double>(vst.host_bytes) / 1073741824.0, vst.load_seconds,
                   static_cast<long long>(mpix), std::max(4, o.vision_images));
    }
    serve::log_prefix_cache(model_.snap_capacity(), static_cast<double>(model_.snapshot_bytes()), 0.0, o, /*first_use=*/true);
    if (!o.kv_spill_dir.empty()) {
      std::string serr;
      const uint64_t cap = o.kv_spill_gib > 0.0 ? static_cast<uint64_t>(o.kv_spill_gib * 1073741824.0) : 0ULL;
      if (model_.spill_init(o.kv_spill_dir, cap, &serr)) {
        constexpr double G = 1073741824.0;
        const int64_t sample_ctx = std::min<int64_t>(o.context > 0 ? o.context : 32768, 131072);
        std::fprintf(stderr, "server: hy41 Tier-2 KV spill (%s): %s (cap %.2f GiB, ~%.3f GiB/seq @ %lldK)\n",
                     model_.spill_ephemeral() ? "Host-RAM swap" : "NVMe", o.kv_spill_dir.c_str(),
                     static_cast<double>(model_.spill_cap_bytes()) / G,
                     static_cast<double>(model_.spill_record_bytes(sample_ctx)) / G,
                     static_cast<long long>(sample_ctx / 1024));
      } else {
        std::fprintf(stderr, "server: hy41 Tier-2 KV spill disabled: %s\n", serr.c_str());
      }
    }
  }

  ~Backend() override {
    model_.set_vision_hook(nullptr);
    media_hook_.reset();
    vision_store_.reset();
  }

  core::StepModel &step_model() override { return model_; }
  int64_t vocab() const override { return model_.vocab(); }
  double prefill_part_ms() const override { return 80.0; }
  void start(core::BatchEngine &, const text::Tokenizer &, bool) override {}
  server::MediaHook *media() override { return media_hook_.get(); }
  std::vector<server::Device> devices() const override { return model_.devices(); }
  std::string drafter() const override { return model_.drafter_name(); }

 private:
  static ModelOptions make_opts(const serve::Options &o) {
    ModelOptions mo;
    mo.model_dir = o.model_dir;
    mo.engram_dir = !o.ple_dir.empty() ? o.ple_dir : o.engram_tables;
    if (mo.engram_dir.empty()) {
      if (const char *ed = std::getenv("XEN_HY41_ENGRAM_DIR"); ed && *ed) mo.engram_dir = ed;
    }
    mo.engram_backend = resolve_engram_backend();
    const int tp = o.tp > 0 ? o.tp : 4;
    mo.cards.clear();
    if (tp == 1) {
      mo.cards.push_back(static_cast<size_t>(std::max(0, o.card)));
    } else {
      for (int i = 0; i < tp; ++i) mo.cards.push_back(static_cast<size_t>(i));
    }
    mo.max_ctx = o.context > 0 ? static_cast<int>(o.context) : 32768;
    mo.slots = o.slots > 0 ? o.slots : 8;
    mo.batch = o.prefill_chunk > 0 ? std::min(o.prefill_chunk, 4096) : 512;
    mo.kv_mode = model::hy41_kv_mode_code(o.kv, o.kv_explicit);  // 0=int8, 1=int4-g32, 2=int4-swa8
    if (o.hot > 0) mo.hot_experts_override = static_cast<int>(o.hot);
    if (o.reserve_explicit) mo.reserve_vram_gib = std::max(0.0, o.reserve_gib);
    if (vision::hy41_vision_enabled(o.vision, o.vision_explicit, o.vision_cpu) && o.vision_cpu == 0) mo.vision_vram_gib = hy41_vision_vram_gib(o);

    // DFly2.1 speculative drafter: enabled when --drafter-model is passed OR when --drafter 1 (default) and ../DFly2.1 exists
    // (explicit --drafter 0 always disables it!)
    mo.drafter_dir = o.drafter_model;
    mo.drafter_enabled = (!o.drafter_model.empty() && (!o.drafter_explicit || o.drafter != 0)) ||
                         (o.drafter_explicit && o.drafter != 0);
    if (!o.drafter_explicit && o.drafter != 0 && o.drafter_model.empty()) {
      // Auto-enable DFly2.1 when sibling ../DFly2.1/ exists (unless XEN_HY41_DFLY_AUTO=0)
      const char *ea = std::getenv("XEN_HY41_DFLY_AUTO");
      if (!ea || std::atoi(ea) != 0) mo.drafter_enabled = true;
    }
    mo.drafter_depth_explicit = (o.drafter_depth > 0);
    mo.drafter_depth = resolve_dfly_depth(tp, o.drafter_depth, mo.drafter_depth_explicit);
    mo.drafter_cut = resolve_dfly_cut(tp, o.drafter_cut, o.drafter_cut_explicit);
    mo.drafter_adaptive_cut = o.drafter_adaptive_cut;
    mo.drafter_sparse_reuse = (o.drafter_sparse_reuse != 0);
    mo.dyn_cache = o.dyn_cache;
    mo.release_weight_page_cache = (o.release_weight_page_cache != 0);
    mo.drafter_int4 = (o.drafter_int4 != 0);
    mo.graphs = o.graphs;
    mo.copy_lookup = (o.copy_lookup != 0 || o.burst_edit != 0);
    mo.ze_tree = (o.spec_mode != "exact");
    return mo;
  }

  Model model_;
  std::unique_ptr<Hy41VisionStore> vision_store_;
  std::unique_ptr<Hy41MediaHook> media_hook_;
};

std::string plan_fn(const serve::Options &o, const model::ModelConfig &mc, std::string_view) {
  check_options(o);
  const Config c = Config::parse(mc);
  const int tp = o.tp > 0 ? o.tp : 4;
  const int64_t ctx = o.context > 0 ? o.context : 32768;
  const int slots = o.slots > 0 ? o.slots : 8;
  const int chunk = o.prefill_chunk > 0 ? std::min(o.prefill_chunk, 4096) : 512;
  const int swa_cap = ((c.sliding_window + std::max(chunk, 16) + 32 + 15) / 16) * 16;
  const bool i4 = !(o.kv_explicit && o.kv == "int8");
  const double kv_gib = (static_cast<double>(c.n_dsa_layers()) * slots * ctx * 576.0 * (i4 ? 0.5625 : 1.0625) +
                         static_cast<double>(c.n_swa_layers()) * slots * swa_cap * 576.0 * 2.0) /
                        1073741824.0;
  const double exp_gib = 71.35 / static_cast<double>(tp);
  std::ostringstream ss;
  ss << "{\"arch\":\"hy41\",\"tp\":" << tp
     << ",\"experts_per_card\":" << c.expert_range(0, tp).count
     << ",\"dsa_heads_per_card\":" << c.dsa_head_range(0, tp).count
     << ",\"swa_heads_per_card\":" << c.swa_head_range(0, tp).count
     << ",\"kv_gib_per_card\":" << kv_gib
     << ",\"experts_gib_per_card\":" << exp_gib
     << ",\"engram_vram_gib\":0.0}\n";
  return ss.str();
}

}  // namespace

serve::BackendEntry serve_entry() {
  return serve::BackendEntry{
      "hy41",
      {"hy41"},
      [](const serve::Options &opt, const model::ModelConfig &, std::string_view) -> std::unique_ptr<serve::Backend> {
        check_options(opt);
        return std::make_unique<Backend>(opt);
      },
      plan_fn,
      {},
  };
}

}  // namespace xenithium::arch::hy41
