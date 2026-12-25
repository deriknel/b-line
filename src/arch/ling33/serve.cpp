// B-Line · Ling-3.3-flash serving backend (--arch ling33, TP4/6/8/12 + --plan).
#include "xenithium/arch/ling33/serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/ling33/config.hpp"
#include "xenithium/arch/ling33/engine_gpu.hpp"
#include "xenithium/arch/ling33/pack_loader.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace xenithium::arch::ling33 {

namespace {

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
}

class Ling33Backend final : public serve::Backend {
 public:
  Ling33Backend(std::unique_ptr<l0::Loader> loader, std::unique_ptr<Fabric> fab,
                std::unique_ptr<Ling33GpuEngine> eng, std::vector<server::Device> devs)
      : loader_(std::move(loader)), fab_(std::move(fab)), eng_(std::move(eng)), devs_(std::move(devs)) {}

  core::StepModel &step_model() override { return *eng_; }
  int64_t vocab() const override { return eng_->vocab(); }
  double prefill_part_ms() const override { return 40.0; }
  void start(core::BatchEngine &engine, const text::Tokenizer &tok, bool warmup) override {
    (void)engine, (void)tok, (void)warmup;
  }
  std::vector<server::Device> devices() const override { return devs_; }
  std::string drafter() const override { return "none"; }

 private:
  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<Ling33GpuEngine> eng_;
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

  Ling33GpuOptions gopt;
  gopt.slots = o.slots;
  gopt.max_ctx = o.context;
  gopt.max_rows = std::clamp(o.step_rows > 0 ? o.step_rows : 16, 1, 16);
  gopt.prefill_chunk = o.prefill_chunk > 0 ? o.prefill_chunk : 512;
  gopt.kv_int4 = (o.kv == "int4");
  gopt.cpu_embed = true;
  gopt.wire_i8 = true;
  gopt.reserve_gib = std::max(1.0, o.reserve_gib);

  auto eng = std::make_unique<Ling33GpuEngine>(*fab, ck, lcfg, gopt);
  const auto &pp = eng->placement_plan();
  std::fprintf(stderr,
               "server: ling33 loaded TP%d (vram=%.2f GiB/card, free=%.2f GiB/card, hot=%d/exp cold=%d/exp, cold_host=%.2f GiB, wire_i8=%d, cpu_embed=%d, gpu_sample=1)\n",
               o.tp, pp.total_vram_gib_per_card, pp.free_vram_gib_per_card,
               pp.hot_experts_per_layer_per_card, pp.cold_experts_per_layer_per_card,
               pp.cold_routed_host_gib_total, gopt.wire_i8 ? 1 : 0, gopt.cpu_embed ? 1 : 0);

  auto devs = serve::devices_of(*loader, *fab);
  return std::make_unique<Ling33Backend>(std::move(loader), std::move(fab), std::move(eng), std::move(devs));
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
