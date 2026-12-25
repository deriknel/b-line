#include "xenithium/arch/dory2/serve.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "engram_graft/graft_adapter.hpp"
#include "engram_graft/graft_plan.hpp"
#include "xenithium/arch/dory2/config.hpp"
#include "xenithium/arch/dory2/model.hpp"
#include "xenithium/arch/nemotron_h/vision_bridge.hpp"
#include "xenithium/engram_graft/graft_layer.hpp"
#include "xenithium/serve/backend.hpp"
#include "xenithium/serve/vision_headroom.hpp"
#include "xenithium/vision/ds41_vision.hpp"

namespace xenithium::arch::dory2 {
namespace {

bool exists_regular(const std::filesystem::path &p) {
  std::error_code ec;
  return std::filesystem::is_regular_file(p, ec);
}

bool is_ds41_vision_dir(const std::filesystem::path &p) {
  return exists_regular(p / "model.safetensors") && exists_regular(p / "config.json");
}

std::string resolve_ds41_vision_dir(const std::string &model_dir, const std::string &vision_opt) {
  namespace fs = std::filesystem;
  if (!vision_opt.empty()) {
    const fs::path p(vision_opt);
    if (is_ds41_vision_dir(p)) return p.string();
    if (exists_regular(p) && is_ds41_vision_dir(p.parent_path())) return p.parent_path().string();
    throw serve::OptionError("dory2 --vision-model does not contain DeepSeek-V4.1 ViT pack (model.safetensors + config.json): " +
                             vision_opt);
  }
  const fs::path md(model_dir);
  const std::vector<fs::path> candidates = {
      md / "DeepSeek-Vision-Q8",
      md / "ds41-vision-vit-q8",
      md / "vision",
      md.parent_path() / "DeepSeek-Vision-Q8",
      md.parent_path() / "ds41-vision-vit-q8",
      md.parent_path() / "vision",
  };
  for (const auto &c : candidates) {
    if (is_ds41_vision_dir(c)) return c.string();
  }
  throw serve::OptionError(
      "dory2 --vision requires DeepSeek-V4.1 ViT-only pack (model.safetensors + config.json); "
      "pass --vision-model <dir> or place it under <model_dir>/DeepSeek-Vision-Q8/");
}

inline uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    uint16_t h = static_cast<uint16_t>(u >> 16);
    if ((u & 0x007FFFFFu) != 0u && (h & 0x007Fu) == 0u) h |= 1u;
    return h;
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

int resolve_loops(const serve::Options &o) {
  if (o.dory_loops > 0) return o.dory_loops;
  if (const char *e = std::getenv("XEN_DORY_LOOPS")) {
    const int v = std::atoi(e);
    if (v >= 1 && v <= 4) return v;
  }
  return 4;
}

KvMode resolve_kv_mode(const serve::Options &o) {
  std::string m = o.dory_kv_mode;
  if (m.empty()) {
    if (const char *e = std::getenv("XEN_DORY_KV_MODE")) m = e;
  }
  if (m == "per_loop") return KvMode::per_loop;
  return KvMode::last_loop;  // Just Works default: 2.5x smaller KV!
}

bool resolve_loop_draft(const serve::Options &o) {
  if (o.dory_loop_draft >= 0) return o.dory_loop_draft != 0;
  if (const char *e = std::getenv("XEN_DORY_LOOP_DRAFT")) return std::atoi(e) != 0;
  if (o.drafter == 0) return false;
  return resolve_loops(o) > 1;  // OOTB zero-flag K=1 -> K=4 self-speculation (exact greedy/coupled parity)
}

int resolve_loop_draft_depth(const serve::Options &o) {
  if (o.drafter_depth > 0) return std::clamp(o.drafter_depth, 1, 7);
  return 4;
}

void check_options(const serve::Options &o) {
  if (o.tp != 1) throw serve::OptionError("dory2 currently supports --tp 1 (4.1B dense fits on 1x B70/B60/B50/B580/B390)");
  if (o.kv != "int4" && o.kv != "int8") throw serve::OptionError("dory2 supports --kv int4 or --kv int8");
  if (o.slots < 1 || o.slots > 32) throw serve::OptionError("dory2 supports --slots 1..32");
  if (o.context < 2 || o.context > 262144) throw serve::OptionError("dory2 context must be 2..262144");
  const int loops = resolve_loops(o);
  if (loops < 1 || loops > 4) throw serve::OptionError("--dory-loops must be in 1..4");
  if (!o.dory_kv_mode.empty() && o.dory_kv_mode != "last_loop" && o.dory_kv_mode != "per_loop") {
    throw serve::OptionError("--dory-kv-mode must be last_loop or per_loop");
  }
  if (o.vision != 0 || o.vision_cpu != 0) {
    try {
      (void)resolve_ds41_vision_dir(o.model_dir, o.vision_model);
      (void)nemotron_h::resolve_dory2_vision_bridge_file(o.model_dir, o.vision_bridge);
    } catch (const serve::OptionError &) {
      throw;
    } catch (const std::exception &e) {
      throw serve::OptionError(e.what());
    }
  }
}

ModelOptions make_opts(const serve::Options &o) {
  ModelOptions mo;
  mo.model_dir = o.model_dir;
  mo.card = o.card;
  mo.max_ctx = o.context;
  mo.slots = o.slots;
  mo.batch = 512;
  mo.kv_bytes = (o.kv == "int4") ? 1 : 0;
  mo.num_loops = resolve_loops(o);
  mo.kv_mode = resolve_kv_mode(o);
  mo.loop_draft = resolve_loop_draft(o);
  mo.draft_depth = resolve_loop_draft_depth(o);
  mo.graphs = (o.graphs != 0);
  mo.copy_lookup = (o.copy_lookup != 0 || o.burst_edit != 0);
  const double vis_headroom = (o.vision != 0 && o.vision_cpu == 0) ? 0.8 : 0.0;
  const double graft_headroom = !o.engram_graft.empty() ? 0.25 : 0.0;
  mo.reserve_vram_gib = std::max(1.25, o.reserve_gib) + vis_headroom + graft_headroom;
  return mo;
}

class Dory2PostVisionHook final : public PostVisionHook {
 public:
  Dory2PostVisionHook(nemotron_h::Cascade3VisionStore &store, int slots)
      : store_(store),
        slots_(std::max(1, slots)),
        slot_vis_(static_cast<size_t>(slots_)),
        slot_vis_sa_(static_cast<size_t>(slots_)),
        slot_vis_sa_pre_verify_len_(static_cast<size_t>(slots_), -1),
        slot_h_in_(static_cast<size_t>(slots_)),
        slot_h_out_(static_cast<size_t>(slots_)) {}

  bool slot_has_image(int slot) const override {
    if (slot < 0 || slot >= slots_) return false;
    return !slot_vis_[static_cast<size_t>(slot)].empty();
  }

  void on_slot_reset(int slot) const override {
    if (slot < 0 || slot >= slots_) return;
    const size_t si = static_cast<size_t>(slot);
    slot_vis_[si].clear();
    slot_vis_sa_[si].clear();
    slot_vis_sa_pre_verify_len_[si] = -1;
  }

  int on_prefill_tokens(int slot, int pos0, const int32_t *tokens, int rows, bool draft_only,
                        std::vector<int32_t> &clean_out) const override {
    if (slot < 0 || slot >= slots_ || tokens == nullptr || rows <= 0) return 0;
    const size_t si = static_cast<size_t>(slot);
    if (!draft_only && pos0 == 0) {
      slot_vis_[si].clear();
      slot_vis_sa_[si].clear();
      slot_vis_sa_pre_verify_len_[si] = -1;
    }
    const int64_t vocab = store_.vocab();
    bool has_virtual = false;
    for (int i = 0; i < rows; ++i) {
      if (static_cast<int64_t>(tokens[i]) >= vocab) {
        has_virtual = true;
        break;
      }
    }
    if (!has_virtual) return 0;

    clean_out.assign(tokens, tokens + rows);
    int replaced = 0;
    const int32_t sub = store_.substitute_token_id();
    for (int i = 0; i < rows; ++i) {
      if (static_cast<int64_t>(clean_out[static_cast<size_t>(i)]) >= vocab) {
        const int64_t img_slot = static_cast<int64_t>(clean_out[static_cast<size_t>(i)]) - vocab;
        if (img_slot < 0 || img_slot >= store_.max_images()) {
          throw std::out_of_range("dory2 post_vision: virtual image token slot out of range (" +
                                  std::to_string(img_slot) + " >= " + std::to_string(store_.max_images()) + ")");
        }
        if (!draft_only) {
          slot_vis_[si].push_back(store_.get_visual_kv(img_slot));
        }
        clean_out[static_cast<size_t>(i)] = sub;
        ++replaced;
      }
    }
    return replaced;
  }

  void on_verify_begin(int slot) const override {
    if (slot < 0 || slot >= slots_) return;
    const size_t si = static_cast<size_t>(slot);
    if (!slot_vis_[si].empty()) {
      slot_vis_sa_pre_verify_len_[si] = slot_vis_sa_[si].len;
    }
  }

  void on_verify_accept(int slot, int keep) const override {
    if (slot < 0 || slot >= slots_) return;
    const size_t si = static_cast<size_t>(slot);
    if (slot_vis_sa_pre_verify_len_[si] >= 0) {
      slot_vis_sa_[si].truncate(slot_vis_sa_pre_verify_len_[si] + std::max(0, keep));
      slot_vis_sa_pre_verify_len_[si] = -1;
    }
  }

  void apply_post_norm_f(sycl::queue &q, int slot, void *h_norm_bf16, int rows, int hidden) const override {
    if (slot < 0 || slot >= slots_ || h_norm_bf16 == nullptr || rows <= 0) return;
    const size_t si = static_cast<size_t>(slot);
    if (slot_vis_[si].empty()) return;
    if (hidden != store_.out_dim()) {
      throw std::runtime_error("dory2 post_vision: hidden size mismatch (model=" +
                               std::to_string(hidden) + ", graft=" + std::to_string(store_.out_dim()) + ")");
    }
    const size_t n_elems = static_cast<size_t>(rows) * static_cast<size_t>(hidden);
    auto &h_in = slot_h_in_[si];
    auto &h_out = slot_h_out_[si];
    h_in.resize(n_elems);
    h_out.resize(n_elems);
    q.memcpy(h_in.data(), h_norm_bf16, n_elems * sizeof(uint16_t)).wait();

    std::vector<const nemotron_h::CachedVisualKV *> kv_ptrs;
    kv_ptrs.reserve(slot_vis_[si].size());
    for (const auto &sp : slot_vis_[si]) kv_ptrs.push_back(sp.get());
    store_.graft().forward_from_kv(h_in.data(), rows, kv_ptrs, h_out.data(), &slot_vis_sa_[si]);

    q.memcpy(h_norm_bf16, h_out.data(), n_elems * sizeof(uint16_t)).wait();
  }

 private:
  nemotron_h::Cascade3VisionStore &store_;
  int slots_ = 1;
  mutable std::vector<std::vector<std::shared_ptr<const nemotron_h::CachedVisualKV>>> slot_vis_;
  mutable std::vector<nemotron_h::PostVisionSaCache> slot_vis_sa_;
  mutable std::vector<int> slot_vis_sa_pre_verify_len_;
  mutable std::vector<std::vector<uint16_t>> slot_h_in_;
  mutable std::vector<std::vector<uint16_t>> slot_h_out_;
};

class Backend final : public serve::Backend {
 public:
  explicit Backend(const serve::Options &o) : model_(make_opts(o)) {
    if (o.vision != 0 || o.vision_cpu != 0) {
      const auto vdec = serve::decide_vision_cpu_fallback(
          o.vision_cpu, o.vision_cpu_explicit, serve::card0_vram_free_gib(o.card), 0.65);
      serve::log_vision_cpu_fallback(vdec);
      const bool cpu_offload = vdec.use_cpu;
      const std::string vdir = resolve_ds41_vision_dir(o.model_dir, o.vision_model);
      const std::string bfile = nemotron_h::resolve_dory2_vision_bridge_file(o.model_dir, o.vision_bridge);
      auto enc = std::make_shared<vision::DeepSeekV41VisionEncoder>(
          cpu_offload ? nullptr : model_.queue(), vdir, cpu_offload, 16);
      auto graft = std::make_unique<nemotron_h::Cascade3PostVisionGraft>(bfile, 16);
      const auto vst = enc->stats();
      const auto gst = graft->stats();
      const auto gcfg = graft->config();
      if (gcfg.d_model != model_.config().hidden) {
        throw serve::OptionError("dory2 --vision-bridge d_model mismatch (expected " +
                                 std::to_string(model_.config().hidden) + ", got " +
                                 std::to_string(gcfg.d_model) + ")");
      }
      const int vit_h_dim = enc->config().hidden;
      int r = gcfg.vit_downsample_r;
      if (r <= 1 && vit_h_dim > 0 && gcfg.in_dim > vit_h_dim && (gcfg.in_dim % vit_h_dim) == 0) {
        const int ratio = gcfg.in_dim / vit_h_dim;
        const int sq = static_cast<int>(std::lround(std::sqrt(static_cast<double>(ratio))));
        if (sq * sq == ratio) r = sq;
      }
      if (r < 1 || vit_h_dim * r * r != gcfg.in_dim) {
        throw serve::OptionError("dory2 --vision-bridge in_dim=" + std::to_string(gcfg.in_dim) +
                                 " incompatible with DeepSeek-V4.1 ViT hidden=" + std::to_string(vit_h_dim) +
                                 " and vit_downsample_r=" + std::to_string(r));
      }
      const int64_t mpix = (o.vision_max_pixels > 0) ? o.vision_max_pixels : (int64_t(1344) * 1344);
      nemotron_h::Cascade3VisionStore::EncodeFn fn =
          [enc, vit_h_dim, r](const util::Image &im, int64_t, std::vector<uint16_t> &out_feats,
                              int &ht, int &wt, double &ms, std::string &err) -> bool {
        std::vector<uint16_t> vit_bf16;
        int n_vit_h = 0, n_vit_w = 0;
        if (!enc->encode_vit(im, vit_bf16, n_vit_h, n_vit_w, ms, err)) return false;
        if (r <= 1) {
          out_feats = std::move(vit_bf16);
          ht = n_vit_h;
          wt = n_vit_w;
          return true;
        }
        std::vector<float> vit_f32(vit_bf16.size());
        for (size_t i = 0; i < vit_bf16.size(); ++i) {
          const uint32_t u = static_cast<uint32_t>(vit_bf16[i]) << 16;
          std::memcpy(&vit_f32[i], &u, sizeof(float));
        }
        std::vector<float> unf_f32;
        vision::unfold_ds41_3x3_f32(vit_f32.data(), n_vit_h, n_vit_w, vit_h_dim, r, unf_f32, ht, wt);
        out_feats.resize(unf_f32.size());
        for (size_t i = 0; i < unf_f32.size(); ++i) {
          out_feats[i] = f32_to_bf16_rne(unf_f32[i]);
        }
        return true;
      };
      vision_store_ = std::make_unique<nemotron_h::Cascade3VisionStore>(
          std::move(fn), std::move(graft), model_.vocab(), mpix, o.vision_images);
      vision_hook_ = std::make_unique<Dory2PostVisionHook>(*vision_store_, model_.slots());
      media_hook_ = std::make_unique<nemotron_h::Cascade3MediaHook>(*vision_store_, o.vision_ffmpeg);
      model_.set_post_vision_hook(vision_hook_.get());
      std::fprintf(stderr,
                   "server: dory2 vision loaded (tower=%s MIT DeepSeek-V4.1 ViT mode=%s GPU %.2f GiB unfold=%dx%d, "
                   "post_graft=%s %dL-vis+%dL-dec CPU %.1f MiB %.2fs, images=%d)\n",
                   vdir.c_str(), cpu_offload ? "CPU (0.00 GiB VRAM)" : "GPU Q8-g128",
                   static_cast<double>(vst.gpu_bytes) / 1073741824.0, r, r,
                   bfile.c_str(), gcfg.vis_layers, gcfg.n_layers,
                   static_cast<double>(gst.host_bytes) / 1048576.0, gst.load_seconds,
                   o.vision_images);
    }

    if (!o.engram_graft.empty()) {
      const auto ad = engram_graft::GraftAdapter::load(o.engram_graft);
      if (ad.meta.insertion_layer != 1 && ad.meta.insertion_layer != 38) {
        throw serve::OptionError("dory2 --engram-graft requires insertion_layer 1 (Prelude L1) or 38 (Post-Loop Coda L38), got " +
                                 std::to_string(ad.meta.insertion_layer));
      }
      const auto l1_json = engram_graft::resolve_layer1_engram_json(o.engram_tables, o.engram_graft);
      const auto l1_plan = engram_graft::load_layer1_plan(l1_json);
      auto store = std::make_shared<engram_graft::GraftRowStore>(l1_plan, engram_graft::default_graft_cache_config());
      auto hasher = std::make_shared<engram_graft::Layer1Hasher>(l1_plan);
      auto donor_tok = engram_graft::load_donor_tokenizer(engram_graft::resolve_donor_tokenizer_dir(o.engram_tables));
      std::vector<sycl::queue *> qs = {model_.queue()};
      graft_ = std::make_unique<engram_graft::GraftLayer>(
          qs, ad, std::move(store), std::move(hasher),
          /*max_rows=*/64, /*hc_streams=*/1,
          static_cast<float>(o.engram_graft_alpha), /*tau_override=*/-1.0f,
          engram_graft::StreamLayout::Planar, std::move(donor_tok));
      graft_->init_slots(model_.slots(), model_.snap_capacity());
      model_.set_engram_graft(graft_.get(), ad.meta.insertion_layer,
                              ad.meta.adapter_sha256, static_cast<float>(o.engram_graft_alpha), ad.meta.tau);
      std::fprintf(stderr, "server: dory2 Layer-%d DeepSeek Engram graft loaded (%s, alpha=%.3f, tau=%.4f)\n",
                   ad.meta.insertion_layer, o.engram_graft.c_str(), o.engram_graft_alpha, ad.meta.tau);
    }

    if (!o.kv_spill_dir.empty()) {
      std::string serr;
      const uint64_t cap = o.kv_spill_gib > 0.0 ? static_cast<uint64_t>(o.kv_spill_gib * 1073741824.0) : 0ULL;
      if (model_.spill_init(o.kv_spill_dir, cap, &serr)) {
        constexpr double G = 1073741824.0;
        const int64_t sample_ctx = std::min<int64_t>(o.context > 0 ? o.context : 32768, 131072);
        std::fprintf(stderr, "server: dory2 Tier-2 KV spill (%s): %s (cap %.2f GiB, ~%.3f GiB/seq @ %lldK)\n",
                     model_.spill_ephemeral() ? "Host-RAM swap" : "NVMe", o.kv_spill_dir.c_str(),
                     static_cast<double>(model_.spill_cap_bytes()) / G,
                     static_cast<double>(model_.spill_record_bytes(sample_ctx)) / G,
                     static_cast<long long>(sample_ctx / 1024));
      } else {
        std::fprintf(stderr, "server: dory2 Tier-2 KV spill disabled: %s\n", serr.c_str());
      }
    }
  }

  ~Backend() override {
    model_.set_post_vision_hook(nullptr);
    media_hook_.reset();
    vision_hook_.reset();
    vision_store_.reset();
    model_.set_engram_graft(nullptr);
    graft_.reset();
  }

  server::MediaHook *media() override { return media_hook_.get(); }
  core::StepModel &step_model() override { return model_; }
  int64_t vocab() const override { return model_.vocab(); }
  double prefill_part_ms() const override { return 40.0; }
  void start(core::BatchEngine &, const text::Tokenizer &tok, bool) override {
    if (graft_) graft_->bind_recipient_tokenizer(&tok);
  }
  std::vector<server::Device> devices() const override { return model_.devices(); }
  std::string drafter() const override { return model_.drafter_name(); }

 private:
  Model model_;
  std::unique_ptr<engram_graft::GraftLayer> graft_;
  std::unique_ptr<nemotron_h::Cascade3VisionStore> vision_store_;
  std::unique_ptr<Dory2PostVisionHook> vision_hook_;
  std::unique_ptr<nemotron_h::Cascade3MediaHook> media_hook_;
};

}  // namespace

serve::BackendEntry serve_entry() {
  return serve::BackendEntry{
      "dory2",
      {"dory2"},
      [](const serve::Options &opt, const model::ModelConfig &, std::string_view) -> std::unique_ptr<serve::Backend> {
        check_options(opt);
        return std::make_unique<Backend>(opt);
      },
      nullptr,
      {},
  };
}

}  // namespace xenithium::arch::dory2
