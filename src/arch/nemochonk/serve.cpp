#include "xenithium/arch/nemochonk/serve.hpp"
#include "xenithium/arch/nemochonk/model.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/host_mem.hpp"
#include <sycl/sycl.hpp>
#include "placement.hpp"
#include "experts.hpp"
#include "prefill.hpp"
#include "staging.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include <cstdio>
#include "gdp.hpp"
#include "mtp_experts.hpp"
#include "vision.hpp"
#include <cstdlib>
namespace xenithium::arch::nemochonk {
namespace {
constexpr double snapshot_gib(bool mtp) {
  return ::xenithium::nemochonk::snapshot_floats(mtp) * sizeof(float) / 1073741824.;
}
int snapshots(const serve::Options &o) {
  if (!o.prefix_cache)
    return 0;
  const double size = snapshot_gib(!o.mtp.empty());
  if (!(o.prefix_cache_gib >= size))
    throw serve::OptionError("NemoChonk needs at least 31 MiB for a snapshot");
  return int(std::min(32., o.prefix_cache_gib / size));
}
void check(const serve::Options &o) {
  if (o.tp != 2 || o.card != 0)
    throw serve::OptionError("NemoChonk requires a fixed layer split over devices 0 and 1");
  if (o.kv != "fp16" && o.kv != "int8-v4")
    throw serve::OptionError("NemoChonk Preview supports --kv fp16 or int8-v4");
  if (o.slots < 1 || o.slots > kMaxSlots || !context_supported(o.context, 128))
    throw serve::OptionError("NemoChonk Preview needs --slots 1..8 and --context 128..262144");
  if (o.slots > 1 && o.graphs)
    throw serve::OptionError("NemoChonk with several slots needs --graphs 0");
  if (!o.mtp.empty() && (o.mtp_depth < 1 || o.mtp_depth > 3 || o.graphs || o.lookup))
    throw serve::OptionError("NemoChonk MTP needs --mtp-depth 1..3 --graphs 0 --lookup 0");
  if (o.drafter || !o.drafter_model.empty() || !o.kv_spill_dir.empty() || o.prefill_graphs ||
      (o.prefill_chunk && o.prefill_chunk != 128 && o.prefill_chunk != 1024 && o.prefill_chunk != 4096))
    throw serve::OptionError("NemoChonk Preview: set --drafter 0 --prefill-chunk 128, 1024 or 4096. No external drafter or "
                             "KV spill.");
  if (o.kv_pool_tokens > 0 && o.kv_pool_tokens != o.context * o.slots)
    throw serve::OptionError("NemoChonk has one fixed KV cache of --context per slot");
}
// --vision 1: the encoder cut by scripts/nemochonk/prepare_vision.py, from XEN_NEMO_VISION or <model>/vision, on the
// card XEN_NEMO_VISION_CARD names (default 0, the first stage's card: the second also holds the output head).
std::string vision_dir(const serve::Options &o) {
  const char *dir = std::getenv("XEN_NEMO_VISION");
  return dir && *dir ? dir : o.model_dir + "/vision";
}
int vision_card() {
  const char *card = std::getenv("XEN_NEMO_VISION_CARD");
  return card && std::string_view(card) == "1" ? 1 : 0;
}
class Backend final : public serve::Backend {
  ::xenithium::nemochonk::Model model_;
  std::unique_ptr<::xenithium::nemochonk::Vision> vision_;

public:
  explicit Backend(const serve::Options &o)
      : model_(o.model_dir, int(o.context), snapshots(o), o.graphs, o.mtp, o.mtp.empty() ? 0 : o.mtp_depth,
               o.kv == "int8-v4", o.prefill_chunk, int(o.slots)) {
    if (o.vision) {
      vision_ = std::make_unique<::xenithium::nemochonk::Vision>(vision_dir(o), vision_card(), model_.vocab(), 3072,
                                                                 o.vision_max_pixels, o.vision_images);
      model_.set_images(vision_.get());
    }
  }
  server::MediaHook *media() override { return vision_.get(); }
  core::StepModel &step_model() override { return model_; }
  int64_t vocab() const override { return model_.vocab(); }
  double prefill_part_ms() const override { return 0.; }
  bool layer_split() const override { return true; }
  std::string drafter() const override { return model_.draft_depth(1) ? "mtp" : "none"; }
  std::vector<server::Device> devices() const override {
    std::vector<server::Device> result;
    for (auto &d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
      auto bytes = d.get_info<sycl::info::device::global_mem_size>();
      result.push_back(
          {d.get_info<sycl::info::device::name>(), bytes, 24, {}, d.get_info<sycl::info::device::driver_version>()});
    }
    return result;
  }
  void start(core::BatchEngine &engine, const text::Tokenizer &, bool warm) override {
    engine.set_warmup_pending(true);
    if (warm) {
      core::WarmRequest r;
      r.prompt = {1, 1};
      r.params.temperature = 0;
      r.params.max_tokens = 2;
      r.params.ignore_eos = true;
      engine.warm_up({{r}});
    }
    engine.set_warmup_pending(false);
  }
};
std::string plan(const serve::Options &o, const model::ModelConfig &cfg, std::string_view) {
  check(o);
  constexpr double gib = 1073741824.;
  const auto placement = ::xenithium::nemochonk::plan_placement(cfg.dir(), o.mtp);
  const int gpu = placement.gpu_blocks;
  const int cpu = 14 - gpu;
  serve::MemPlan p;
  p.arch = "nemochonk";
  p.exact = false;
  p.cards = 2;
  p.slots = int(o.slots);
  p.card_gib = util::plan_free_gib();
  p.context = o.context;
  p.kv_tokens = o.context * o.slots;
  // The image encoder's weights and workspaces sit on one card beside that card's dense weights.
  double dense[2] = {double(placement.dense[0]), double(placement.dense[1])};
  if (o.vision)
    dense[vision_card()] += double(::xenithium::nemochonk::Vision::plan_bytes(vision_dir(o), o.vision_max_pixels));
  p.weights_gib = std::max(dense[0], dense[1]) / gib;
  p.hot_experts = 2 * gpu * 512 + placement.hot[0] + placement.hot[1];
  p.experts_total = 28 * 512;
  p.moe_layers = 28;
  p.hot_gib = 2. * gpu * 792. / 1024 + std::max(placement.hot[0], placement.hot[1]) * (1632. / 512 / 1024);
  // Every slot has its own caches, recurrent state and per-sequence workspaces.
  const double layer_kv = double(cache_bytes(o.kv == "int8-v4")) * o.context * o.slots / gib;
  p.kv_gib = 4 * layer_kv;
  // Every slot has its own caches, recurrent state and per-sequence workspaces.
  p.state_gib = o.slots * 16. * (24 * 64 * 128 + 3 * 16896) * 4 / gib;
  const int rows = std::max(kPrefillRows, ::xenithium::nemochonk::configured_prefill_rows());
  const bool shared = rows > kPrefillRows;
  const int expert_buffers = shared ? 1 : gpu;
  const int keep = ::xenithium::nemochonk::configured_stage_keep();
  const bool exchange = ::xenithium::nemochonk::configured_expert_switch();
  const int wide_ranks = placement.tp_experts && !exchange ? 2 : 1;
  p.scratch_gib = std::max(0.5, o.reserve_gib) + device_scratch(1, o.context, 4, gpu, cpu, 2, rows) / gib +
                  (o.slots - 1) * sequence_scratch(o.context, 4) / gib;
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
  if (!o.mtp.empty()) {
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
  p.prefix_gib = snapshots(o) * snapshot_gib(!o.mtp.empty());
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
            std::fprintf(stderr, "NemoChonk: FP16 indexer, FP32 recurrence, signed INT4 target overlays\n");
            return std::make_unique<Backend>(o);
          },
          plan,
          {}};
}
} // namespace xenithium::arch::nemochonk
