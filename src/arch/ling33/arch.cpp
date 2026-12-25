#include "xenithium/arch/ling33/arch.hpp"

#include <algorithm>
#include <charconv>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/arch/ling33/config.hpp"

namespace xenithium::arch::ling33 {

namespace {

using model::Component;
using model::ModelConfig;

bool parse_int_token(std::string_view sv, int &out) {
  if (sv.empty()) return false;
  int v = 0;
  const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
  if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
  out = v;
  return true;
}

model::TensorRole classify_name(std::string_view name, const Config &cfg) {
  if (name.starts_with("model.visual.") || name.starts_with("linear_proj.")) {
    return {Component::vision, -1, -1};
  }
  if (name == "model.word_embeddings.weight") return {Component::embedding, -1, -1};
  if (name == "lm_head.weight") return {Component::lm_head, -1, -1};
  if (name == "model.norm.weight") return {Component::norm, -1, -1};

  constexpr std::string_view kLayers = "model.layers.";
  if (!name.starts_with(kLayers)) return {Component::other, -1, -1};
  const std::string_view rest = name.substr(kLayers.size());
  const size_t dot = rest.find('.');
  if (dot == std::string_view::npos) return {Component::other, -1, -1};
  int lid = -1;
  if (!parse_int_token(rest.substr(0, dot), lid) || lid < 0 || lid >= cfg.layers) {
    return {Component::other, -1, -1};
  }
  const std::string_view sub = rest.substr(dot + 1);
  if (sub == "input_layernorm.weight" || sub == "post_attention_layernorm.weight") {
    return {Component::norm, lid, -1};
  }
  if (sub.starts_with("attention.")) {
    return {cfg.is_kda_layer(lid) ? Component::linear_attention : Component::attention, lid, -1};
  }
  if (sub.starts_with("mlp.gate.")) return {Component::router, lid, -1};
  if (sub.starts_with("mlp.shared_experts.")) return {Component::shared_expert, lid, -1};
  if (sub.starts_with("mlp.experts.")) {
    const std::string_view er = sub.substr(std::string_view("mlp.experts.").size());
    const size_t edot = er.find('.');
    int eid = -1;
    if (edot != std::string_view::npos && parse_int_token(er.substr(0, edot), eid)) {
      return {Component::routed_experts, lid, eid};
    }
    return {Component::routed_experts, lid, -1};  // packed stacked expert tensor
  }
  if (sub.starts_with("mlp.")) return {Component::dense_mlp, lid, -1};
  return {Component::other, lid, -1};
}

class Ling33Arch final : public model::Arch {
 public:
  explicit Ling33Arch(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "ling33"; }

  std::string describe() const override {
    std::ostringstream o;
    o << "Ling-3.3-flash (" << c_.layers << "L: " << c_.n_kda_layers() << " KDA + " << c_.n_csa_layers()
      << " CSA-MLA, " << c_.first_k_dense_replace << " dense + " << (c_.layers - c_.first_k_dense_replace)
      << " MoE x " << c_.n_routed_experts << "E top-" << c_.topk << " [" << c_.hidden << "x" << c_.moe_intermediate
      << "] + " << c_.n_shared_experts << " shared, vocab=" << c_.vocab
      << ", swiglu_limit=10 on L64..L71, Qwen3-ViT " << c_.vision_layers << "L)\n";
    return o.str();
  }

  model::TensorRole classify(std::string_view name) const override { return classify_name(name, c_); }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *) const override {
    std::vector<std::string> errs;
    auto req = [&](const std::string &name) {
      if (!ck.find(name)) errs.push_back("ling33: missing tensor " + name);
    };
    req("model.word_embeddings.weight");
    req("model.norm.weight");
    req("lm_head.weight");
    for (int i = 0; i < c_.layers; ++i) {
      const std::string p = "model.layers." + std::to_string(i);
      req(p + ".input_layernorm.weight");
      req(p + ".post_attention_layernorm.weight");
      if (c_.is_kda_layer(i)) {
        req(p + ".attention.q_proj.weight");
        req(p + ".attention.k_proj.weight");
        req(p + ".attention.v_proj.weight");
        req(p + ".attention.f_proj.weight");
        req(p + ".attention.g_proj.weight");
        req(p + ".attention.o_proj.weight");
        req(p + ".attention.b_proj.weight");
        req(p + ".attention.q_conv1d.weight");
        req(p + ".attention.k_conv1d.weight");
        req(p + ".attention.v_conv1d.weight");
        req(p + ".attention.A_log");
        req(p + ".attention.dt_bias");
        req(p + ".attention.o_norm.weight");
      } else {
        req(p + ".attention.q_a_proj.weight");
        req(p + ".attention.q_a_layernorm.weight");
        req(p + ".attention.q_b_proj.weight");
        req(p + ".attention.kv_a_proj_with_mqa.weight");
        req(p + ".attention.kv_a_layernorm.weight");
        req(p + ".attention.w_kc");
        req(p + ".attention.w_vc");
        req(p + ".attention.g_proj.weight");
        req(p + ".attention.dense.weight");
      }
      if (c_.is_moe_layer(i)) {
        req(p + ".mlp.gate.weight");
        req(p + ".mlp.gate.expert_bias");
        req(p + ".mlp.shared_experts.gate_proj.weight");
        req(p + ".mlp.shared_experts.up_proj.weight");
        req(p + ".mlp.shared_experts.down_proj.weight");
      } else {
        req(p + ".mlp.gate_proj.weight");
        req(p + ".mlp.up_proj.weight");
        req(p + ".mlp.down_proj.weight");
      }
    }
    return errs;
  }

  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &, const model::DeployParams &) const override {
    return {};
  }

  model::Budget budget(const model::Checkpoint &, const model::DeployParams &p) const override {
    model::Budget b;
    // CSA MLA latent KV: 576 elems/tok across 9 CSA layers (replicated under pure head-TP, sharded under token/CP split).
    const int64_t kv_dim = static_cast<int64_t>(c_.kv_lora_rank + c_.qk_rope_head_dim);
    const double csa_bpt = (p.kv_bytes == 1) ? static_cast<double>(kv_dim) * 1.0625 : static_cast<double>(kv_dim) * 2.0;
    const double total_kv_bpt = static_cast<double>(c_.n_csa_layers()) * csa_bpt;
    const int cards = std::max(1, p.cards);
    b.kv_bytes_per_token = (p.kv_shard == model::DeployParams::KvShard::tokens) ? (total_kv_bpt / cards) : total_kv_bpt;

    // One INT4-g128 routed expert: 3 * 4096 * 1280 * (66/128) bytes = 8,110,080 B (~7.73 MiB)
    const double one_expert = 3.0 * static_cast<double>(c_.hidden) * static_cast<double>(c_.moe_intermediate) * (66.0 / 128.0);
    const int64_t n_moe = c_.layers - c_.first_k_dense_replace;
    b.expert_bytes = one_expert;
    b.experts_per_card = n_moe * c_.expert_range(0, cards).count;
    b.unique_experts = static_cast<double>(c_.topk);
    b.expert_step_bytes = static_cast<double>(n_moe) * static_cast<double>(c_.topk) * one_expert / static_cast<double>(cards);
    return b;
  }

 private:
  Config c_;
};

}  // namespace

model::ArchEntry entry() {
  return model::ArchEntry{
      "ling33",
      "inclusionAI Ling-3.3-flash (72L Hybrid 63 KDA + 9 CSA-MLA, 512E top-8 MoE, MIT)",
      "Ling-3.3-flash",
      "bailing_moe_v3_vl",
      [](const ModelConfig &c) { return Config::matches(c); },
      [](const ModelConfig &c) -> std::unique_ptr<model::Arch> {
        return std::make_unique<Ling33Arch>(Config::parse(c));
      },
  };
}

}  // namespace xenithium::arch::ling33
