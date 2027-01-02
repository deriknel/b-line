#include "xenithium/arch/nemochonk/serve.hpp"
#include "xenithium/serve/vision_headroom.hpp"
#include "serve_options.hpp"
#include "xenithium/arch/nemochonk/model.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/host_mem.hpp"
#include "xenithium/util/memory_governor.hpp"
#include <sycl/sycl.hpp>
#include "placement.hpp"
#include "experts.hpp"
#include "prefill.hpp"
#include "staging.hpp"
#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/arch/nemochonk/vision.hpp"
#include "engram_graft/graft_adapter.hpp"
#include "engram_graft/graft_plan.hpp"
#include "xenithium/engram_graft/graft_layer.hpp"
#include "xenithium/kernels/rows.hpp"
#include <cstdio>
#include <filesystem>
#include "gdp.hpp"
#include "mtp_experts.hpp"
namespace xenithium::arch::nemochonk {
namespace {
constexpr double snapshot_gib(bool mtp) {
  return ::xenithium::nemochonk::snapshot_floats(mtp) * sizeof(float) / 1073741824.;
}
KvMode parse_kv(const std::string &kv) {
  if (kv == "int4")
    return KvMode::int4;
  if (kv == "int8-v4")
    return KvMode::int8_v4;
  return KvMode::fp16;
}
int snapshots(const serve::Options &o) {
  if (!o.prefix_cache)
    return 0;
  const double size = snapshot_gib(!resolve_mtp_dir(o, true).empty());
  if (!(o.prefix_cache_gib >= size))
    throw serve::OptionError("NemoChonk needs at least 31 MiB for a snapshot");
  return int(std::min(128., o.prefix_cache_gib / size));
}

void check(const serve::Options &o) {
  validate_serve_options(o, true);
  if (o.drafter != 0 && !o.drafter_model.empty()) {
    if (!DFlashConfig::is_dflash(o.drafter_model))
      throw serve::OptionError("NemoChonk --drafter-model " + o.drafter_model + " is not a DFlash-2 / DBlaze-2 checkpoint");
    try {
      const auto dc = DFlashConfig::load(o.drafter_model, 16);
      if (dc.hidden != 3072 || dc.vocab != 262144)
        throw serve::OptionError("NemoChonk --drafter-model mismatch: expected hidden=3072 vocab=262144");
    } catch (const serve::OptionError &) {
      throw;
    } catch (const std::exception &e) {
      throw serve::OptionError("NemoChonk --drafter-model " + o.drafter_model + ": " + e.what());
    }
    if (o.lookup)
      throw serve::OptionError("NemoChonk DBlaze-2 drafter requires --lookup 0");
  }
  if (!o.engram_graft.empty()) {
    try {
      const auto ad = engram_graft::GraftAdapter::load(o.engram_graft);
      const auto l1_json = engram_graft::resolve_layer1_engram_json(o.engram_tables, o.engram_graft);
      (void)engram_graft::load_layer1_plan(l1_json);
      if (ad.meta.insertion_layer != 1)
        throw serve::OptionError("NemoChonk --engram-graft requires insertion_layer == 1 (got " +
                                 std::to_string(ad.meta.insertion_layer) + ")");
      if (ad.meta.d_model != 3072)
        throw serve::OptionError("NemoChonk --engram-graft d_model mismatch (expected 3072, got " +
                                 std::to_string(ad.meta.d_model) + ")");
      if (ad.meta.mhc_target_stream < 0 || ad.meta.mhc_target_stream >= 3)
        throw serve::OptionError("NemoChonk --engram-graft requires valid mhc_target_stream in 0..2");
      (void)engram_graft::resolve_donor_tokenizer_dir(o.engram_tables);
    } catch (const serve::OptionError &) {
      throw;
    } catch (const std::exception &e) {
      throw serve::OptionError(std::string("NemoChonk --engram-graft invalid: ") + e.what());
    }
  }
}
int64_t vision_pixels(const serve::Options &o) {
  return o.vision_max_pixels > 0 ? o.vision_max_pixels : int64_t(1540) * 1540;
}
// The vision tower's VRAM on card 0: weights, and the scratch of its largest image.
double vision_gib(const serve::Options &o) {
  if (o.vision == 0 || o.vision_cpu != 0)
    return 0.0;
  return pixtral_weights_gib() + double(PixtralConfig{}.scratch_bytes(vision_pixels(o))) / 1073741824.;
}
// Per-card VRAM reserved for the Layer-1 Engram graft (replicated packed BF16 weights + XMX staging).
double engram_graft_gib(const serve::Options &o) {
  if (o.engram_graft.empty())
    return 0.0;
  std::error_code ec;
  const auto sz = std::filesystem::file_size(o.engram_graft, ec);
  const double bytes = (!ec && sz > 0) ? (double(sz) + 24.0 * 1048576.0) : (180.0 * 1048576.0);
  return std::max(0.16, bytes / 1073741824.0);
}
// Tokens of KV the slots share; 0 = each has its own --context.
int64_t kv_pool(const serve::Options &o) {
  return o.kv_pool_tokens > 0 && o.kv_pool_tokens < o.context * o.slots ? o.kv_pool_tokens : 0;
}
class Backend final : public serve::Backend {
  std::unique_ptr<util::MemoryGovernor> gov_;  // declared FIRST: outlives model_ and loop-hook captures
  int card_index_ = 0;
  ::xenithium::nemochonk::Model model_;
  std::unique_ptr<engram_graft::GraftLayer> engram_layer_;
  std::unique_ptr<PixtralVisionStore> vision_store_;
  std::unique_ptr<PixtralMediaHook> media_hook_;

public:
  static ::xenithium::nemochonk::DFlashParams make_dflash_params(const serve::Options &o) {
    ::xenithium::nemochonk::DFlashParams dp;
    if (o.drafter != 0 && !o.drafter_model.empty()) {
      dp.dir = o.drafter_model;
      dp.depth = resolve_dflash_depth(o);
      dp.dense_bytes = resolve_dflash_dense_bytes(o);
      dp.cut = resolve_dflash_cut(o);
      dp.cut_explicit = o.drafter_cut_explicit;
      dp.defer = o.drafter_defer;
      dp.tree = resolve_dflash_tree(o);
      dp.tree_wide = resolve_dflash_tree_wide(o);
      dp.tree_noise = o.drafter_tree_noise;
    }
    return dp;
  }
  explicit Backend(const serve::Options &o)
      : card_index_(o.tp == 1 ? o.card : 0),
        model_(o.model_dir, int(o.context), snapshots(o), o.graphs,
               resolve_mtp_dir(o, true),
               resolve_mtp_dir(o, true).empty() ? 0 : o.mtp_depth,
               parse_kv(o.kv), o.prefill_chunk, o.slots, o.copy_lookup != 0, o.tp, make_dflash_params(o),
               std::max(0.5, o.reserve_gib) + engram_graft_gib(o), vision_gib(o), kv_pool(o)) {
    if (!o.engram_graft.empty()) {
      const auto ad = engram_graft::GraftAdapter::load(o.engram_graft);
      const auto l1_json = engram_graft::resolve_layer1_engram_json(o.engram_tables, o.engram_graft);
      const auto l1_plan = engram_graft::load_layer1_plan(l1_json);
      auto store = std::make_shared<engram_graft::GraftRowStore>(l1_plan, engram_graft::default_graft_cache_config());
      const std::string store_desc = store->describe();
      auto hasher = std::make_shared<engram_graft::Layer1Hasher>(l1_plan);
      auto donor_tok = engram_graft::load_donor_tokenizer(engram_graft::resolve_donor_tokenizer_dir(o.engram_tables));
      const std::vector<sycl::queue *> gqs = model_.card_queues();
      if (!gqs.empty()) {
        const auto layout = model_.is_tp() ? engram_graft::StreamLayout::Planar
                                           : engram_graft::StreamLayout::Interleaved;
        const int graft_max_rows = std::min(
            kernels::kMaxShape,
            std::max({64, model_.max_rows(), o.copy_lookup ? 128 : 64}));
        engram_layer_ = std::make_unique<engram_graft::GraftLayer>(
            gqs, ad, std::move(store), std::move(hasher),
            graft_max_rows, /*hc_streams=*/3,
            static_cast<float>(o.engram_graft_alpha), /*tau_override=*/-1.0f,
            layout, std::move(donor_tok));
        model_.set_engram_graft(engram_layer_.get());
      }
      model_.set_engram_graft_spill_key(
          ad.meta.adapter_sha256, static_cast<float>(o.engram_graft_alpha), ad.meta.tau);
      std::fprintf(stderr,
                   "server: nemochonk Layer-1 Engram graft loaded (%s, sha256=%.12s, stream=%d/3, layout=%s, alpha=%.3f, tau=%.4f, ranks=%zu GPU %.1f MiB, %s)\n",
                   o.engram_graft.c_str(), ad.meta.adapter_sha256.c_str(), ad.meta.mhc_target_stream,
                   model_.is_tp() ? "planar" : "interleaved", o.engram_graft_alpha,
                   static_cast<double>(ad.meta.tau), gqs.size(),
                   engram_layer_ ? static_cast<double>(engram_layer_->device_bytes()) / 1048576.0 : 0.0,
                   store_desc.c_str());
    }
    if (!o.kv_spill_dir.empty()) {
      const uint64_t cap = o.kv_spill_gib > 0 ? static_cast<uint64_t>(o.kv_spill_gib * 1073741824.) : 0;
      std::string err;
      if (!model_.spill_init(o.kv_spill_dir, cap, &err))
        throw serve::OptionError("NemoChonk --kv-spill-dir failed: " + err);
      std::fprintf(stderr, "NemoChonk Tier-2 %s spill enabled: dir=%s cap=%.2f GiB (record@ctx=%.2f MiB)\n",
                   model_.spill_ephemeral() ? "RAM" : "NVMe", o.kv_spill_dir.c_str(), o.kv_spill_gib,
                   double(model_.spill_record_bytes(o.context)) / 1048576.);
    }
    if (o.vision != 0 || o.vision_cpu != 0) {
      const auto vdec = serve::decide_vision_cpu_fallback(
          o.vision_cpu, o.vision_cpu_explicit, serve::card0_vram_free_gib(o.tp == 1 ? o.card : 0), pixtral_weights_gib() + 0.15);
      serve::log_vision_cpu_fallback(vdec);
      const bool cpu_offload = vdec.use_cpu;
      const std::string pack_dir = resolve_vision_pack_dir(o.vision_model, o.model_dir);
      auto enc = std::make_unique<PixtralVisionEncoder>(cpu_offload ? nullptr : model_.card0_queue(), pack_dir,
                                                        cpu_offload, o.threads);
      const PixtralStats vst = enc->stats();
      const int64_t max_pix = vision_pixels(o);
      vision_store_ = std::make_unique<PixtralVisionStore>(std::move(enc), model_.vocab(), max_pix, o.vision_images);
      media_hook_ = std::make_unique<PixtralMediaHook>(*vision_store_, o.vision_ffmpeg);
      model_.set_vision_store(vision_store_.get());
      constexpr double G = 1073741824.0;
      std::fprintf(stderr,
                   "server: nemochonk pixtral vision %s (%d layers, %d bf16 + %d q8, GPU Card0 %.3f GiB, host RAM %.3f GiB, store %lld rows, pack %s, load %.2f s)\n",
                   cpu_offload ? "CPU offload" : "GPU card 0", vst.layers, vst.bf16_modules, vst.q8_modules,
                   vst.gpu_bytes / G, vst.host_bytes / G, static_cast<long long>(vision_store_->capacity_rows()),
                   pack_dir.c_str(), vst.load_seconds);
    }
  }
  ~Backend() override {
    // Detach & destroy GPU allocations BEFORE model_ destroys Card SYCL queues.
    model_.set_engram_graft(nullptr);
    engram_layer_.reset();
    model_.set_vision_store(nullptr);
    media_hook_.reset();
    vision_store_.reset();
  }
  core::StepModel &step_model() override { return model_; }
  int64_t vocab() const override { return model_.vocab(); }
  double prefill_part_ms() const override { return 0.; }
  server::MediaHook *media() override { return media_hook_.get(); }
  bool layer_split() const { return true; }
  std::string drafter() const override {
    if (model_.has_dflash()) return "dflash2";
    return model_.draft_depth(1) ? "mtp" : "none";
  }
  std::vector<server::Device> devices() const override {
    std::vector<server::Device> result;
    for (auto &d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
      auto bytes = d.get_info<sycl::info::device::global_mem_size>();
      result.push_back(
          {d.get_info<sycl::info::device::name>(), bytes, 24, {}, d.get_info<sycl::info::device::driver_version>()});
    }
    return result;
  }
  // The never-OOM memory governor (util/memory_governor.hpp): one poll per scheduler loop, throttled by
  // XEN_NEVER_OOM_POLL_MS (250 ms by default).
  void governor_poll(core::BatchEngine &be) {
    if (!gov_) return;
    const util::PressureLevel lvl = gov_->poll();
    if (lvl == util::PressureLevel::green) {
      be.set_admission_paused(false);
      return;
    }
    const util::ActionPlan p = gov_->plan();
    be.set_admission_paused(p.pause_admission);
    if (p.trim_prefix_cache_to_spill) be.governor_trim_prefix_cache();
    // Runtime hooks not yet exposed on nemochonk::Model (future work per util/memory_governor.hpp):
    // freeze_secondary_graphs / evict_secondary_graphs, shrink_hot_experts, spill_cold_kv,
    // fallback_mmap_to_pread, halve_prefill_chunk (outer/chunk_ fixed at load), and cap_active_slots.
  }

  void init_governor(core::BatchEngine &be) {
    util::GovernorEnv ge = util::governor_env_from_environ(serve::card0_vram_total_gib(card_index_));
    util::settle_vram_thresholds(ge, static_cast<int64_t>(serve::card0_vram_free_gib(card_index_) * 1073741824.0));
    util::GovernorHooks hooks;
    hooks.on_level_change = [](util::PressureLevel from, util::PressureLevel to) {
      std::fprintf(stderr, "server: never-OOM governor %s -> %s\n", util::to_string(from), util::to_string(to));
    };
    gov_ = std::make_unique<util::MemoryGovernor>(
        util::make_system_probe([this]() -> int64_t {
          const double gib = serve::card0_vram_free_gib(card_index_);
          return gib < 0.0 ? int64_t{-1} : static_cast<int64_t>(gib * 1073741824.0);
        }),
        ge.thresholds, std::move(hooks));
    gov_->set_enabled(ge.enabled);
    be.set_loop_hook([this, &be] { governor_poll(be); });
    std::fprintf(stderr, "server: never-OOM governor %s (YELLOW %.2f GiB VRAM / %.1f GiB RAM, ORANGE %.2f / %.1f, RED %.2f / %.1f, poll %llu ms)\n",
                 ge.enabled ? "on" : "off (XEN_NEVER_OOM=0)", static_cast<double>(ge.thresholds.yellow_vram_bytes) / 1073741824.0,
                 static_cast<double>(ge.thresholds.yellow_ram_bytes) / 1073741824.0,
                 static_cast<double>(ge.thresholds.orange_vram_bytes) / 1073741824.0,
                 static_cast<double>(ge.thresholds.orange_ram_bytes) / 1073741824.0,
                 static_cast<double>(ge.thresholds.red_vram_bytes) / 1073741824.0,
                 static_cast<double>(ge.thresholds.red_ram_bytes) / 1073741824.0,
                 static_cast<unsigned long long>(ge.thresholds.poll_interval_ms));
  }

  void start(core::BatchEngine &engine, const text::Tokenizer &tok, bool warm) override {
    if (engram_layer_) engram_layer_->bind_recipient_tokenizer(&tok);
    engine.set_warmup_pending(true);
    if (warm) {
      core::WarmRequest r;
      r.prompt = {1, 1};
      r.params.temperature = 0;
      r.params.max_tokens = 2;
      r.params.ignore_eos = true;
      engine.warm_up({{r}});
    }
    init_governor(engine);
    engine.set_warmup_pending(false);
  }
};
std::string plan(const serve::Options &o, const model::ModelConfig &cfg, std::string_view) {
  check(o);
  constexpr double gib = 1073741824.;
  const std::string mtp_dir = resolve_mtp_dir(o, true);
  if (std::filesystem::exists(std::filesystem::path(cfg.dir()) / "trunk.safetensors")) {
    const KvMode kv_mode = parse_kv(o.kv);
    const double kv_per_tok = double(8 * cache_bytes(kv_mode));
    serve::MemPlan p;
    p.arch = "nemochonk";
    p.exact = false;
    p.cards = o.tp;
    p.slots = o.slots;
    p.card_gib = util::plan_free_gib();
    p.context = o.context;
    const auto pdir = std::filesystem::path(cfg.dir());
    constexpr int kMoeBlocks[] = {3,  4,  5,  7,  8,  9,  10, 12, 13, 14, 15, 17, 18, 19,
                                  20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37};
    uint64_t pack_bytes = 0;
    int found_exp = 0;
    std::error_code ec;
    if (const auto tsz = std::filesystem::file_size(pdir / "trunk.safetensors", ec); !ec)
      pack_bytes += tsz;
    for (int b : kMoeBlocks) {
      char fn[64];
      for (const char *pat : {"experts-mixed-L%02d.safetensors", "experts-iq-L%02d.safetensors",
                              "experts-mxfp4-L%02d.safetensors"}) {
        std::snprintf(fn, sizeof(fn), pat, b);
        ec.clear();
        if (const auto esz = std::filesystem::file_size(pdir / fn, ec); !ec && esz > 0) {
          pack_bytes += esz;
          ++found_exp;
          break;
        }
      }
    }
    const bool is_mixed = std::filesystem::exists(pdir / "experts-mixed-L03.safetensors");
    const bool is_iq = std::filesystem::exists(pdir / "experts-iq-L03.safetensors");
    const double base_w_gib =
        (found_exp == 28 && pack_bytes > uint64_t(1024) * 1024 * 1024)
            ? (double(pack_bytes) / gib)
            : (is_mixed ? 41.4 : (is_iq ? 28.2 : 49.8));
    const double repl_trunk_gib = (o.tp > 1) ? 0.45 : 0.0;
    const bool has_dflash = (o.drafter != 0 && !o.drafter_model.empty());
    const double dflash_sharded_gib = (resolve_dflash_dense_bytes(o) == 4) ? 0.48 : 0.85;
    const double draft_w_gib =
        has_dflash ? (dflash_sharded_gib / double(o.tp) + 0.25) : (mtp_dir.empty() ? 0.0 : 1.72 / double(o.tp));
    p.weights_gib = base_w_gib / double(o.tp) + repl_trunk_gib + draft_w_gib +
                    vision_gib(o) + engram_graft_gib(o);
    const double kv_tokens = kv_pool(o) ? double(kv_pool(o)) : double(o.slots) * double(o.context);
    p.kv_gib = kv_tokens * kv_per_tok / gib + (mtp_dir.empty() ? 0.0 : kv_tokens * double(cache_bytes(kv_mode)) / gib);
    p.state_gib = double(o.slots) * snapshot_gib(false) / double(o.tp);
    p.scratch_gib = std::max(0.5, o.reserve_gib) + 0.65;
    p.prefix_gib = snapshots(o) * (snapshot_gib(!mtp_dir.empty()) + double(o.context) * kv_per_tok / (4. * gib));
    const auto host = util::host_mem();
    p.host_total_gib = host.total / gib;
    p.host_available_gib = host.available / gib;
    return serve::plan_json(p);
  }
  const auto placement = ::xenithium::nemochonk::plan_placement(cfg.dir(), mtp_dir);
  const int gpu = placement.gpu_blocks;
  const int cpu = 14 - gpu;
  serve::MemPlan p;
  p.arch = "nemochonk";
  p.exact = false;
  const KvMode kv_mode = parse_kv(o.kv);
  p.cards = 2;
  p.slots = o.slots;
  p.card_gib = util::plan_free_gib();
  p.context = o.context;
  p.kv_tokens = o.context * o.slots;
  p.weights_gib = std::max(placement.dense[0], placement.dense[1]) / gib;
  p.hot_experts = 2 * gpu * 512 + placement.hot[0] + placement.hot[1];
  p.experts_total = 28 * 512;
  p.moe_layers = 28;
  p.hot_gib = 2. * gpu * 792. / 1024 + std::max(placement.hot[0], placement.hot[1]) * (1632. / 512 / 1024);
  const double layer_kv = double(cache_bytes(kv_mode)) * double(o.context) * double(o.slots) / gib;
  p.kv_gib = 4 * layer_kv;
  p.state_gib = double(o.slots) * 16. * (24 * 64 * 128 + 3 * 16896) * 4 / gib;
  const int rows = std::max(kPrefillRows, ::xenithium::nemochonk::configured_prefill_rows());
  const bool shared = rows > kPrefillRows;
  const int expert_buffers = shared ? 1 : gpu;
  const int keep = ::xenithium::nemochonk::configured_stage_keep();
  const bool exchange = ::xenithium::nemochonk::configured_expert_switch();
  const int wide_ranks = placement.tp_experts && !exchange ? 2 : 1;
  p.scratch_gib = std::max(0.5, o.reserve_gib) + device_scratch(1, o.context, 4, gpu, cpu, 2, rows) / gib;
  // Count the prefill-only cache separately from always-resident decode experts.
  p.scratch_gib += cpu * ::xenithium::nemochonk::PrefillStage::cache_bytes(rows, keep) / gib;
  const int window = ::xenithium::nemochonk::configured_chunk(o.prefill_chunk);
  if (window >= 1024 && rows < window)
    p.scratch_gib += rows * 3. * 3072 * sizeof(float) / gib;
  if (cpu && ::xenithium::nemochonk::prefill_option("XEN_NEMO_STAGE"))
    p.scratch_gib += ::xenithium::nemochonk::PrefillStage::scratch(rows) / gib;
  if (::xenithium::nemochonk::prefill_option("XEN_NEMO_DENSE_A8"))
    p.scratch_gib += (shared ? 1. : 20.) * (placement.tp ? 2 : 1) *
                     (rows * 12288 + ((rows + 15) / 16 * 16) * 96 * sizeof(float)) / gib;
  if (::xenithium::nemochonk::prefill_option("XEN_NEMO_EXPERT_A8"))
    p.scratch_gib += expert_buffers * double(wide_ranks) * rows * 10 *
                     (4096 + 32 * sizeof(float)) / gib;
  if (::xenithium::nemochonk::prefill_option("XEN_NEMO_GDP_CHUNK"))
    p.scratch_gib += (shared ? 1. : 16.) * ::xenithium::nemochonk::gram_floats(rows) * sizeof(float) / gib;
  const int bin_rows = ::xenithium::nemochonk::configured_bin_rows();
  p.scratch_gib += expert_buffers * double(wide_ranks) * rows * 10 * (bin_rows - 4) * sizeof(int) / gib;
  if (exchange) {
    // One exchange tile and a four-row peer workspace per INT4 layer.
    const int activation = ::xenithium::nemochonk::prefill_option("XEN_NEMO_EXPERT_A8") ? 4096 + 128 : 0;
    const int route_bytes = 4096 * 6 + 768 * 4 + bin_rows * 4 + 4 + activation;
    const int peer_bytes = 4 * 10 * route_bytes + 4 * 768 * 4 + 4;
    p.scratch_gib += (::xenithium::nemochonk::Experts::exchange_tile + gpu * peer_bytes) / gib;
  } else {
    if (placement.tp_experts)
      p.scratch_gib += expert_buffers * 4. / 1024 * rows / kPrefillRows;
    if (placement.whole_experts)
      p.scratch_gib += expert_buffers * double(rows) * 10 * (4096 + 768 / 2) * sizeof(float) / gib;
  }
  const int remote_rows = placement.split_prefill ? 4 : rows;
  if (placement.tp)
    p.scratch_gib += (shared ? 1. : 20.) * (rows * 12288 * 4 + remote_rows * (6144 * 4 + 12288 * 2)) / gib;
  if (placement.tp_gdp) {
    // Wide stages keep one GDP pair alongside the normal projection pair.
    const double extra = shared ? rows * 18432 + remote_rows * 9216
                                : 16 * (rows * (18432 - 12288) + remote_rows * (9216 - 6144));
    p.scratch_gib += extra * sizeof(float) / gib;
  }
  p.scratch_gib += std::max(placement.hot_scratch[0], placement.hot_scratch[1]) / gib;
  // Host expert and embedding files are demand-paged rather than pinned.
  // Allow for loader staging, two CPU expert workspaces and pipeline transfers.
  p.host_other_gib = 2. * cpu * 2 * 816. / 1024 + 1.5 + 0.125;
  if (cpu && ::xenithium::nemochonk::prefill_option("XEN_NEMO_STAGE"))
    p.cold_gib += 4. * ::xenithium::nemochonk::PrefillStage::slab_bytes(rows) / gib;
  if (!mtp_dir.empty()) {
    // Conservative maxima on card 1, plus three rollback prefixes per card.
    using ::xenithium::nemochonk::MtpExperts;
    if (MtpExperts::enabled()) {
      p.weights_gib += 2. * MtpExperts::stack_bytes / gib;
      p.scratch_gib += MtpExperts::scratch_bytes / gib;
    }
    // Both placements stage the full sidecar for checksum verification.
    p.kv_gib += layer_kv;
    p.state_gib += 1.5 * snapshot_gib(false);
    p.host_other_gib += 1872648192. / gib;
    // The draft reuses the owner's attention and block slots in wide
    // mode. Its embedding, concat, residual and history remain private.
    p.scratch_gib += shared ? (rows * 3072. * 18 + 2 * 3072 * sizeof(float)) / gib
                            : 0.0625 * rows / kPrefillRows;
  }
  if (o.vision != 0 && o.vision_cpu == 0) {
    p.weights_gib += pixtral_weights_gib();  // Card 0 Pixtral Q8-g128 + BF16 outlier locks
  }
  p.prefix_gib = snapshots(o) * snapshot_gib(!mtp_dir.empty());
  const auto host = util::host_mem();
  p.host_total_gib = host.total / gib;
  p.host_available_gib = host.available / gib;
  return serve::plan_json(p);
}
} // namespace
serve::BackendEntry serve_entry() {
  return {"nemochonk",
          {"nemochonk"},
          [](const serve::Options &o, const model::ModelConfig &, std::string_view) -> std::unique_ptr<serve::Backend> {
            check(o);
            std::fprintf(stderr, "NemoChonk: %s indexer, FP32 recurrence, signed INT4 target overlays (slots=%d, kv=%s, ctx=%lld)\n",
                         o.kv == "int4" ? "FP8 E4M3" : "FP16", o.slots, o.kv.c_str(), static_cast<long long>(o.context));
            return std::make_unique<Backend>(o);
          },
          plan,
          {}};
}
} // namespace xenithium::arch::nemochonk
