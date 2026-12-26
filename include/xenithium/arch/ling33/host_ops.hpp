// B-Line · Ling-3.3-flash exact C++20 host reference ops & FP8 block-128 loader (Phase 1 CPU parity).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/arch/ling33/config.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::ling33 {

// Bit-exact IEEE-754 E4M3FN (PyTorch torch.float8_e4m3fn) -> FP32 scalar decoder.
float fp8_e4m3_to_f32(uint8_t bits) noexcept;

// Bit-exact BF16 -> FP32 scalar decoder.
float bf16_to_f32(uint16_t bits) noexcept;

// Exact 2D block-128x128 FP8 dequantizer:
//   out[r * C + c] = fp8_e4m3_to_f32(raw_fp8[r * C + c]) * scale_inv[(r / 128) * sc + (c / 128)]
// Handles non-128-multiple shapes cleanly (e.g. kv_a_proj_with_mqa [576, 4096] with scale_inv [5, 32]).
void dequant_fp8_block128(const uint8_t *raw_fp8, const float *scale_inv, int rows, int cols,
                          int scale_rows, int scale_cols, float *out_f32);

// Core deterministic FP32 math primitives.
void rms_norm(const float *x, const float *w, float *out, int n_rows, int dim, float eps = 1e-6f);

// Exact upstream BailingMoeV3MLP SwiGLU (`modeling_bailing_moe_v3_3.py:354-357`):
// applies silu(gate) FIRST, then clamps gate <= limit and up in [-limit, limit] when limit > 0.
void swiglu_clamped(const float *gate, const float *up, float *out, int n, float limit = 0.0f);

// Multi-threaded deterministic row-major FP32 matmul: out [M, N] = x [M, K] @ w^T [N, K].
void linear_f32(const float *x, const float *w, float *out, int M, int N, int K, int n_threads = 0);

// Exact BailingMoeV3VLRotaryEmbedding text-position cos/sin [T, rotary_dim] (theta = 20e6, rotary_dim = 64).
void build_rope_cos_sin(int seq_len, int rotary_dim, double rope_theta,
                        std::vector<float> &cos_out, std::vector<float> &sin_out);

// Exact adjacent-pair RoPE (`modeling_bailing_moe_v3_3.py:986-1003`) in-place on [n_heads, T, rotary_dim].
void apply_rope_interleave(float *x_htd, int n_heads, int seq_len, int rotary_dim,
                           const float *cos_td, const float *sin_td);

// Exact BailingMoeV3Gate `noaux_tc` routing (FP32 sigmoid + expert_bias + 8-group top-2 + top-4 group mask + top-8).
struct RouteResult {
  std::vector<int> topk_idx;    // [N * topk]
  std::vector<float> topk_w;    // [N * topk]
};

RouteResult route_noaux_tc(const float *x_nh, const float *gate_w_eh, const float *expert_bias_e,
                           int n_tokens, int hidden, int n_experts, int n_group,
                           int topk_group, int topk, float scaling, bool norm_topk_prob = true);

// KDA (Kimi Delta Attention) weights & exact pure-C++20 forward (single sequence [T, hidden]).
struct KdaWeights {
  std::vector<float> q_proj;    // [nh*hd, hidden]
  std::vector<float> k_proj;    // [nh*hd, hidden]
  std::vector<float> v_proj;    // [nh*hd, hidden]
  std::vector<float> f_proj;    // [nh*hd, hidden]
  std::vector<float> g_proj;    // [nh*hd, hidden]
  std::vector<float> o_proj;    // [hidden, nh*hd]
  std::vector<float> b_proj;    // [nh, hidden]
  std::vector<float> q_conv1d;  // [nh*hd, conv_k]
  std::vector<float> k_conv1d;  // [nh*hd, conv_k]
  std::vector<float> v_conv1d;  // [nh*hd, conv_k]
  std::vector<float> a_log;     // [nh]
  std::vector<float> dt_bias;   // [nh*hd] or [nh]
  std::vector<float> o_norm;    // [hd]
};

void kda_attention_forward(const float *x_th, int seq_len, int hidden, int num_heads, int head_dim,
                           int conv_k, float lower_bound, float eps, const KdaWeights &w,
                           float *out_th, int n_threads = 0);

// CSA MLA weights & exact pure-C++20 forward (single sequence [T, hidden], T <= index_topk).
struct CsaWeights {
  std::vector<float> q_a_proj;           // [q_lora, hidden]
  std::vector<float> q_a_layernorm;      // [q_lora]
  std::vector<float> q_b_proj;           // [nh * (qk_nope + qk_rope), q_lora]
  std::vector<float> kv_a_proj_with_mqa; // [kv_lora + qk_rope, hidden]
  std::vector<float> kv_a_layernorm;     // [kv_lora]
  std::vector<float> w_kc;               // [nh, qk_nope, kv_lora]
  std::vector<float> w_vc;               // [nh, kv_lora, v_head]
  std::vector<float> g_proj;             // [nh, hidden]
  std::vector<float> dense;              // [hidden, nh * v_head]
};

void csa_mla_attention_forward(const float *x_th, int seq_len, int hidden, int num_heads,
                               int q_lora, int kv_lora, int qk_nope, int qk_rope, int v_head,
                               int index_topk, double rope_theta, float eps, const CsaWeights &w,
                               float *out_th, int n_threads = 0);

// Direct checkpoint FP32/BF16/FP8-block128 readers (reads only requested tensor bytes from local safetensors).
std::vector<float> load_tensor_f32(const model::Checkpoint &ck, std::string_view name);
std::vector<float> load_linear_f32(const model::Checkpoint &ck, std::string_view prefix);
void load_embeddings_rows_f32(const model::Checkpoint &ck, const std::vector<int> &token_ids,
                              int hidden, std::vector<float> &out_th);

// Execute one full real-weight decoder layer (L0..L71) directly from `ck` on CPU (loads only active routed experts!).
struct LayerTrace {
  std::vector<float> post_attn;  // [T * hidden]
  std::vector<float> out;        // [T * hidden]
  RouteResult routing;           // populated for MoE layers (l >= first_k_dense_replace)
};

LayerTrace run_decoder_layer_cpu(const model::Checkpoint &ck, const Config &cfg, int layer_idx,
                                 const float *h_in_th, int seq_len, int n_threads = 0);

}  // namespace xenithium::arch::ling33
