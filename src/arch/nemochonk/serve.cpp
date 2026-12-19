#include "xenithium/arch/nemochonk/serve.hpp"
#include "xenithium/arch/nemochonk/model.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/host_mem.hpp"
#include <sycl/sycl.hpp>
#include "placement.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include <cstdio>
#include "gdp.hpp"
#include "mtp_experts.hpp"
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
  if (o.drafter || o.vision || !o.drafter_model.empty() || !o.kv_spill_dir.empty() || o.prefill_graphs ||
      (o.prefill_chunk && o.prefill_chunk != 128))
    throw serve::OptionError("NemoChonk Preview is text only. Set --drafter 0 --prefill-chunk 128. No external "
                             "drafter, vision or KV spill.");
  if (o.kv_pool_tokens > 0 && o.kv_pool_tokens != o.context * o.slots)
    throw serve::OptionError("NemoChonk has one fixed KV cache of --context per slot");
}
class Backend final : public serve::Backend {
  ::xenithium::nemochonk::Model model_;

public:
  explicit Backend(const serve::Options &o)
      : model_(o.model_dir, int(o.context), snapshots(o), o.graphs, o.mtp, o.mtp.empty() ? 0 : o.mtp_depth,
               o.kv == "int8-v4", int(o.slots)) {}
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
  p.weights_gib = std::max(placement.dense[0], placement.dense[1]) / gib;
  p.hot_experts = 2 * gpu * 512 + placement.hot[0] + placement.hot[1];
  p.experts_total = 28 * 512;
  p.moe_layers = 28;
  p.hot_gib = 2. * gpu * 792. / 1024 + std::max(placement.hot[0], placement.hot[1]) * (1632. / 512 / 1024);
  // Every slot has its own caches, recurrent state and per-sequence workspaces.
  const double layer_kv = double(cache_bytes(o.kv == "int8-v4")) * o.context * o.slots / gib;
  p.kv_gib = 4 * layer_kv;
  p.state_gib = o.slots * 16. * (24 * 64 * 128 + 3 * 16896) * 4 / gib;
  p.scratch_gib = std::max(0.5, o.reserve_gib) + device_scratch(1, o.context, 4, gpu, cpu, 2) / gib +
                  (o.slots - 1) * sequence_scratch(o.context, 4) / gib;
  if (placement.tp_experts)
    p.scratch_gib += gpu * 4. / 1024; // extra hidden half, route buffers and gathered values
  if (placement.tp)
    p.scratch_gib += 20. * 32 * (12288 * 4 + 6144 * 4 + 12288 * 2) / gib;
  p.scratch_gib += std::max(placement.hot_scratch[0], placement.hot_scratch[1]) / gib;
  // Host expert and embedding files are demand-paged rather than pinned.
  // Allow for loader staging, two CPU expert workspaces and pipeline transfers.
  p.host_other_gib = 2. * cpu * 2 * 816. / 1024 + 1.5 + 0.125;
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
    p.scratch_gib += 0.0625;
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
