#include "xenithium/arch/ling33/config.hpp"
#include "xenithium/kernels/hadamard.hpp"

#include <algorithm>
#include <stdexcept>

namespace xenithium::arch::ling33 {

bool Config::matches(const model::ModelConfig &mc) {
  const std::string mt = mc.model_type();
  if (mt == "bailing_moe_v3_vl" || mt == "bailing_hybrid" || mt == "bailing_moe_v3") return true;
  for (const auto &a : mc.architectures()) {
    if (a == "BailingMoeV3VLForConditionalGeneration" || a == "BailingMoeV3ForCausalLM") return true;
  }
  const auto &tc = mc.text();
  if (tc.is_object()) {
    if (const std::string *tmt = tc.get_string("model_type"); tmt && (*tmt == "bailing_hybrid" || *tmt == "bailing_moe_v3")) {
      return true;
    }
  }
  return false;
}

Config Config::parse(const model::ModelConfig &mc) {
  Config c;
  const auto &root = mc.root();
  const auto &tc = mc.text();

  c.hidden = static_cast<int>(model::ModelConfig::int_or(tc, "hidden_size", c.hidden));
  c.layers = static_cast<int>(model::ModelConfig::int_or(tc, "num_hidden_layers", c.layers));
  c.vocab = static_cast<int>(model::ModelConfig::int_or(tc, "vocab_size", c.vocab));
  c.dense_intermediate = static_cast<int>(model::ModelConfig::int_or(tc, "intermediate_size", c.dense_intermediate));
  c.first_k_dense_replace = static_cast<int>(model::ModelConfig::int_or(tc, "first_k_dense_replace", c.first_k_dense_replace));

  c.n_routed_experts = static_cast<int>(model::ModelConfig::int_or(tc, "num_experts", c.n_routed_experts));
  c.n_shared_experts = static_cast<int>(model::ModelConfig::int_or(tc, "num_shared_experts", c.n_shared_experts));
  c.topk = static_cast<int>(model::ModelConfig::int_or(tc, "num_experts_per_tok", c.topk));
  c.n_group = static_cast<int>(model::ModelConfig::int_or(tc, "n_group", c.n_group));
  c.topk_group = static_cast<int>(model::ModelConfig::int_or(tc, "topk_group", c.topk_group));
  c.moe_intermediate = static_cast<int>(model::ModelConfig::int_or(tc, "moe_intermediate_size", c.moe_intermediate));
  c.moe_shared_intermediate = static_cast<int>(
      model::ModelConfig::int_or(tc, "moe_shared_expert_intermediate_size", c.moe_shared_intermediate));
  c.routed_scaling_factor = static_cast<float>(model::ModelConfig::num_or(tc, "routed_scaling_factor", c.routed_scaling_factor));
  if (const auto *v = tc.get("norm_topk_prob"); v && v->is_bool()) c.norm_topk_prob = v->b;
  if (const auto *v = tc.get("moe_router_enable_expert_bias"); v && v->is_bool()) c.moe_router_enable_expert_bias = v->b;

  c.num_attention_heads = static_cast<int>(model::ModelConfig::int_or(tc, "num_attention_heads", c.num_attention_heads));
  c.head_dim = static_cast<int>(model::ModelConfig::int_or(tc, "head_dim", c.head_dim));
  c.short_conv_kernel_size = static_cast<int>(model::ModelConfig::int_or(tc, "short_conv_kernel_size", c.short_conv_kernel_size));
  if (const auto *v = tc.get("no_kda_lora"); v && v->is_bool()) c.no_kda_lora = v->b;
  if (const auto *v = tc.get("kda_safe_gate"); v && v->is_bool()) c.kda_safe_gate = v->b;
  c.kda_lower_bound = static_cast<float>(model::ModelConfig::num_or(tc, "kda_lower_bound", c.kda_lower_bound));

  c.q_lora_rank = static_cast<int>(model::ModelConfig::int_or(tc, "q_lora_rank", c.q_lora_rank));
  c.kv_lora_rank = static_cast<int>(model::ModelConfig::int_or(tc, "kv_lora_rank", c.kv_lora_rank));
  c.qk_nope_head_dim = static_cast<int>(model::ModelConfig::int_or(tc, "qk_nope_head_dim", c.qk_nope_head_dim));
  c.qk_rope_head_dim = static_cast<int>(model::ModelConfig::int_or(tc, "qk_rope_head_dim", c.qk_rope_head_dim));
  c.v_head_dim = static_cast<int>(model::ModelConfig::int_or(tc, "v_head_dim", c.v_head_dim));
  c.rope_theta = model::ModelConfig::num_or(tc, "rope_theta", c.rope_theta);
  if (const auto *v = tc.get("rope_interleave"); v && v->is_bool()) c.rope_interleave = v->b;
  if (const std::string *g = tc.get_string("gated_attention_proj_granularity_type"); g) {
    c.gated_attention_head_wise = (*g == "head_wise");
  }
  c.index_n_heads = static_cast<int>(model::ModelConfig::int_or(tc, "index_n_heads", c.index_n_heads));
  c.index_head_dim = static_cast<int>(model::ModelConfig::int_or(tc, "index_head_dim", c.index_head_dim));
  c.index_topk = static_cast<int>(model::ModelConfig::int_or(tc, "index_topk", c.index_topk));
  c.index_compress_ratio = static_cast<int>(model::ModelConfig::int_or(tc, "index_compress_ratio", c.index_compress_ratio));
  if (const auto *v = tc.get("index_weighted_pooling"); v && v->is_bool()) c.index_weighted_pooling = v->b;

  c.rms_eps = static_cast<float>(model::ModelConfig::num_or(tc, "rms_norm_eps", c.rms_eps));
  c.max_position_embeddings = static_cast<int>(model::ModelConfig::int_or(tc, "max_position_embeddings", c.max_position_embeddings));
  c.eos_token_id = static_cast<int>(model::ModelConfig::int_or(tc, "eos_token_id", c.eos_token_id));
  c.pad_token_id = static_cast<int>(model::ModelConfig::int_or(tc, "pad_token_id", c.pad_token_id));
  c.image_token_id = static_cast<int>(model::ModelConfig::int_or(root, "image_token_id", c.image_token_id));
  c.vision_start_token_id = static_cast<int>(model::ModelConfig::int_or(root, "vision_start_token_id", c.vision_start_token_id));
  c.vision_end_token_id = static_cast<int>(model::ModelConfig::int_or(root, "vision_end_token_id", c.vision_end_token_id));

  // Hybrid layer pattern: layer_group_size == 1 -> KDA, == 0 -> CSA MLA
  c.is_kda.assign(static_cast<size_t>(c.layers), true);
  if (const auto *lg = tc.get("layer_group_size"); lg && lg->is_array() && static_cast<int>(lg->arr.size()) == c.layers) {
    for (int i = 0; i < c.layers; ++i) {
      c.is_kda[static_cast<size_t>(i)] = (lg->arr[static_cast<size_t>(i)].num != 0);
    }
  } else {
    for (int i = 0; i < c.layers; ++i) {
      c.is_kda[static_cast<size_t>(i)] = ((i + 1) % 8 != 0);
    }
  }

  // Per-layer SwiGLU limits (L0..L63 = 0, L64..L71 = 10)
  auto parse_limits = [&](const char *key, std::vector<float> &dst) {
    dst.assign(static_cast<size_t>(c.layers), 0.0f);
    if (const auto *arr = tc.get(key); arr && arr->is_array() && static_cast<int>(arr->arr.size()) == c.layers) {
      for (int i = 0; i < c.layers; ++i) {
        dst[static_cast<size_t>(i)] = static_cast<float>(arr->arr[static_cast<size_t>(i)].num);
      }
    } else {
      for (int i = std::max(0, c.layers - 8); i < c.layers; ++i) dst[static_cast<size_t>(i)] = 10.0f;
    }
  };
  parse_limits("expert_swiglu_limit_list", c.expert_swiglu_limit);
  parse_limits("share_expert_swiglu_limit_list", c.share_expert_swiglu_limit);

  if (const auto *vc = root.get_object("vision_config")) {
    c.vision_layers = static_cast<int>(model::ModelConfig::int_or(*vc, "depth", c.vision_layers));
    c.vision_hidden = static_cast<int>(model::ModelConfig::int_or(*vc, "hidden_size", c.vision_hidden));
    c.vision_intermediate = static_cast<int>(model::ModelConfig::int_or(*vc, "intermediate_size", c.vision_intermediate));
    c.vision_heads = static_cast<int>(model::ModelConfig::int_or(*vc, "num_heads", c.vision_heads));
    c.vision_patch_size = static_cast<int>(model::ModelConfig::int_or(*vc, "patch_size", c.vision_patch_size));
    c.vision_spatial_merge_size = static_cast<int>(model::ModelConfig::int_or(*vc, "spatial_merge_size", c.vision_spatial_merge_size));
  }
  if (const auto *qc = root.get_object("quantization_config")) {
    if (const auto *wb = qc->get("weight_block_size"); wb && wb->is_array() && !wb->arr.empty()) {
      c.fp8_block_size = static_cast<int>(wb->arr[0].num);
    }
  }
  c.hadamard_block = kernels::parse_hadamard_block_json(root, "ling33");
  if (c.hadamard_block > 0) {
    kernels::validate_hadamard_block(c.hadamard_block, c.hidden, "ling33 hidden");
    kernels::validate_hadamard_block(c.hadamard_block, c.moe_intermediate, "ling33 moe_intermediate");
  }
  return c;
}

int Config::n_kda_layers() const {
  int n = 0;
  for (bool b : is_kda) n += b ? 1 : 0;
  return n;
}

int Config::n_csa_layers() const { return layers - n_kda_layers(); }

ShardRange Config::split_range(int total, int rank, int tp) {
  if (tp <= 1) return {0, total};
  if (rank < 0 || rank >= tp) throw std::runtime_error("ling33: invalid TP rank");
  const int base = total / tp;
  const int rem = total % tp;
  const int begin = rank * base + std::min(rank, rem);
  const int count = base + (rank < rem ? 1 : 0);
  return {begin, count};
}

}  // namespace xenithium::arch::ling33
