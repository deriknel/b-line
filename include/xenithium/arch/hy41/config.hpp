// B-Line · Hy4.1-flash (tencent/Hy4.1-flash / HYV4FlashForConditionalGeneration) architecture configuration.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/model/config.hpp"

namespace xenithium::arch::hy41 {

struct ShardRange {
  int begin = 0;
  int count = 0;
};

struct Config {
  int hidden = 3072;
  int layers = 42;
  int vocab = 120832;
  int dense_intermediate = 13824;
  int first_k_dense_replace = 1;

  // LatentMoE (L1..L41)
  int n_routed_experts = 512;
  int n_shared_experts = 1;
  int topk = 16;
  int moe_hidden = 1536;        // routed_expert_hidden_size
  int moe_intermediate = 1536;  // moe_intermediate_size
  int moe_int4_group = 128;     // compressed-tensors INT4-g128 symmetric offset-8
  float routed_scaling_factor = 3.998f;
  float swiglu_limit = 10.0f;
  bool norm_topk_prob = true;

  // Hybrid 3:1 MLA Attention (12 DSA + 30 SWA)
  int dsa_heads = 32;
  int swa_heads = 64;
  int q_lora_rank = 1024;
  int kv_lora_rank = 512;
  int qk_nope_head_dim = 192;
  int qk_rope_head_dim = 64;
  int v_head_dim = 256;
  int sliding_window = 512;
  float dsa_rope_theta = 10000000.0f;
  float swa_rope_theta = 10000.0f;

  // Compressed Lightning Indexer (DSA layers)
  int index_n_heads = 16;
  int index_head_dim = 128;
  int index_topk = 2048;
  int index_compress_ratio = 4;
  int index_group_topk = 512;

  // 4-stream identity Hyper-Connections (iHC)
  int hc_mult = 4;
  float hc_magnitude = 2.0f;
  float hc_eps = 1e-6f;
  float rms_eps = 1e-5f;
  int hadamard_block = 0;  // bline-quant V3 pre-rotated weights (0 = off, 128 or 256)

  // 4-layer Engram (config stores 1-based [2, 12, 22, 32] -> 0-based [1, 11, 21, 31])
  std::vector<int> engram_layers_0based = {1, 11, 21, 31};
  int engram_max_ngram = 3;
  int engram_n_head_per_ngram = 8;
  int engram_embed_per_ngram = 768;  // 8 * 96
  int engram_head_dim = 96;
  int engram_pad_id = 120002;
  int engram_seed = 0;

  // Layer patterns
  std::vector<bool> is_swa;     // length == layers
  std::vector<bool> is_sparse;  // length == layers (MoE vs dense MLP)

  // Special tokens & context
  int max_position_embeddings = 1048576;
  int bos_token_id = 120000;
  int eos_token_id = 120025;
  int pad_token_id = 120002;
  int image_token_id = 120120;

  // DFly2.1 & Vision metadata (for Wave 1 modular sidecars / Wave 1b hooks)
  int dfly_num_layers = 5;
  int dfly_block_size = 8;
  std::vector<int> dfly_target_kv_layers = {25, 29, 33, 37, 41};
  int vision_layers = 27;
  int vision_hidden = 1152;
  int vision_patch_size = 16;

  static bool matches(const model::ModelConfig &mc);
  static Config parse(const model::ModelConfig &mc);

  int qk_head_dim() const { return qk_nope_head_dim + qk_rope_head_dim; }
  int n_dsa_layers() const;
  int n_swa_layers() const;
  bool is_dsa_layer(int lid) const { return lid >= 0 && lid < layers && !is_swa[static_cast<size_t>(lid)]; }
  bool is_swa_layer(int lid) const { return lid >= 0 && lid < layers && is_swa[static_cast<size_t>(lid)]; }
  bool is_moe_layer(int lid) const { return lid >= 0 && lid < layers && is_sparse[static_cast<size_t>(lid)]; }
  int engram_slot(int lid) const;  // returns 0..3 if lid is an Engram layer, else -1
  int dsa_slot(int lid) const;     // returns 0..11 if lid is a global DSA layer, else -1
  int swa_slot(int lid) const;     // returns 0..29 if lid is an SWA layer, else -1

  // Exact contiguous unequal-safe partitioning for TP = 1, 2, 3, 4:
  //   experts (512): TP1={512}, TP2={256,256}, TP3={171,171,170}, TP4={128,128,128,128}
  //   DSA heads (32): TP1={32}, TP2={16,16}, TP3={11,11,10}, TP4={8,8,8,8}
  //   SWA heads (64): TP1={64}, TP2={32,32}, TP3={22,21,21}, TP4={16,16,16,16}
  static ShardRange split_range(int total, int rank, int tp);
  ShardRange expert_range(int rank, int tp) const { return split_range(n_routed_experts, rank, tp); }
  ShardRange dsa_head_range(int rank, int tp) const { return split_range(dsa_heads, rank, tp); }
  ShardRange swa_head_range(int rank, int tp) const { return split_range(swa_heads, rank, tp); }
  ShardRange head_range(int lid, int rank, int tp) const {
    return is_swa_layer(lid) ? swa_head_range(rank, tp) : dsa_head_range(rank, tp);
  }
};

}  // namespace xenithium::arch::hy41
