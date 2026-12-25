// B-Line · Ling-3.3-flash (BailingMoeV3VLForConditionalGeneration, MIT) architecture configuration.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/model/config.hpp"

namespace xenithium::arch::ling33 {

struct ShardRange {
  int begin = 0;
  int count = 0;
};

struct Config {
  int hidden = 4096;
  int layers = 72;
  int vocab = 157184;
  int dense_intermediate = 10240;
  int first_k_dense_replace = 4;  // L0..L3 dense, L4..L71 MoE

  // Routed + Shared MoE (L4..L71)
  int n_routed_experts = 512;
  int n_shared_experts = 1;
  int topk = 8;
  int n_group = 8;
  int topk_group = 4;
  int moe_intermediate = 1280;
  int moe_shared_intermediate = 1280;
  float routed_scaling_factor = 2.5f;
  bool norm_topk_prob = true;
  bool moe_router_enable_expert_bias = true;

  // Per-layer SwiGLU clamps (0.0f = unclamped on L0..L63; 10.0f on L64..L71)
  std::vector<float> expert_swiglu_limit;
  std::vector<float> share_expert_swiglu_limit;

  // Hybrid Attention: 63 KDA (layer_group_size == 1) + 9 CSA MLA (layer_group_size == 0, (l+1)%8==0)
  std::vector<bool> is_kda;  // length == layers

  // KDA parameters (63 layers)
  int num_attention_heads = 64;
  int head_dim = 128;
  int short_conv_kernel_size = 4;
  bool no_kda_lora = true;
  bool kda_safe_gate = true;
  float kda_lower_bound = -5.0f;

  // CSA MLA parameters (9 layers: L7, 15, 23, 31, 39, 47, 55, 63, 71)
  int q_lora_rank = 1536;
  int kv_lora_rank = 512;
  int qk_nope_head_dim = 128;
  int qk_rope_head_dim = 64;
  int v_head_dim = 128;
  double rope_theta = 20000000.0;
  bool rope_interleave = true;
  bool gated_attention_head_wise = true;
  int index_n_heads = 32;
  int index_head_dim = 128;
  int index_topk = 2048;
  int index_compress_ratio = 4;
  bool index_weighted_pooling = true;

  float rms_eps = 1e-6f;
  int fp8_block_size = 128;
  int hadamard_block = 0;  // bline-quant V3 pre-rotated weights (0 = off, 128 or 256)

  // Special tokens & context
  int max_position_embeddings = 1048576;
  int eos_token_id = 156895;    // <|role_end|>
  int pad_token_id = 156892;    // <|endoftext|>
  int image_token_id = 157157;  // <|image_pad|>
  int vision_start_token_id = 157158;
  int vision_end_token_id = 157159;

  // Vision tower metadata (Qwen3VLMoeVision, 27L BF16)
  int vision_layers = 27;
  int vision_hidden = 1152;
  int vision_intermediate = 4304;
  int vision_heads = 16;
  int vision_patch_size = 16;
  int vision_spatial_merge_size = 2;

  static bool matches(const model::ModelConfig &mc);
  static Config parse(const model::ModelConfig &mc);

  int qk_head_dim() const { return qk_nope_head_dim + qk_rope_head_dim; }
  int n_kda_layers() const;
  int n_csa_layers() const;
  bool is_kda_layer(int lid) const { return lid >= 0 && lid < layers && is_kda[static_cast<size_t>(lid)]; }
  bool is_csa_layer(int lid) const { return lid >= 0 && lid < layers && !is_kda[static_cast<size_t>(lid)]; }
  bool is_moe_layer(int lid) const { return lid >= first_k_dense_replace && lid < layers; }
  float expert_limit(int lid) const {
    return (lid >= 0 && lid < static_cast<int>(expert_swiglu_limit.size())) ? expert_swiglu_limit[static_cast<size_t>(lid)] : 0.0f;
  }
  float shared_limit(int lid) const {
    return (lid >= 0 && lid < static_cast<int>(share_expert_swiglu_limit.size())) ? share_expert_swiglu_limit[static_cast<size_t>(lid)] : 0.0f;
  }

  static ShardRange split_range(int total, int rank, int tp);
  ShardRange expert_range(int rank, int tp) const { return split_range(n_routed_experts, rank, tp); }
  ShardRange head_range(int rank, int tp) const { return split_range(num_attention_heads, rank, tp); }
};

}  // namespace xenithium::arch::ling33
