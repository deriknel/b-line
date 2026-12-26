// SPDX-License-Identifier: Apache-2.0
// B-Line native C++20/SYCL Hy4.1-flash DFly2.1 5-Layer KV/Index-Shared Speculative Drafter (1.190 GiB).
// Exact architecture matching tencent/Hy4.1-flash-INT4 (`dfly21.safetensors`, 131 tensors):
//   - MTP fuse012 input fusion (enorm/hnorm/eh_proj + gate/gate1/gate2 onto slots 0, 1, 2 of 8-slot block)
//   - 5 dense decoder layers (H=3072, I=9216 SwiGLU):
//       * Absorbed Gated MLA (32H, q_lora=1024, kv_lora=512, qk_nope=192, qk_rope=64, v_dim=256)
//       * Interleaved GLM RoPE (theta=1e7) + Learnable attention sinks + Sigmoid output gate + post_proj_norm
//       * KV Share & Index Share: directly reads target layers [25, 29, 33, 37, 41] compressed latents [ctx, 576]
//         through target's sparse top-k index lists (up to 2048 keys) + causal intra-block keys
//       * Native FP8-E4M3 block-[128,128] weights (zero dequant bloat on GPU/CPU)
//   - Final RMSNorm + Private FP8-E4M3 block-[128,128] lm_head (120,832 vocab)
//   - 7-step autoregressive INT4-g128 Logit Correction (rank=128, intermediate=3072, slot_scale[7])
//   - Accept-rate Confidence Head ([3072 + 128 = 3200 -> 1] linear -> sigmoid p_accept)
// Supports BOTH Intel Arc Battlemage GPU (SYCL) AND pure-C++ 0-VRAM CPU execution.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace sycl {
inline namespace _V1 {
class queue;
}
}  // namespace sycl

namespace xenithium::arch::hy41 {

struct Dfly21Config {
  int num_layers = 5;
  int hidden_size = 3072;
  int intermediate_size = 9216;
  int vocab_size = 120832;
  int num_heads = 32;
  int q_lora_rank = 1024;
  int kv_lora_rank = 512;
  int qk_nope_head_dim = 192;
  int qk_rope_head_dim = 64;
  int v_head_dim = 256;
  int block_size = 8;
  int32_t mask_token_id = 120009;
  float rms_norm_eps = 1e-5f;
  float rope_theta = 10000000.0f;
  bool attn_causal = true;
  bool attn_post_proj_norm = true;
  bool use_mtp_fuse012 = true;
  bool sample_from_anchor = true;
  bool enable_logit_correction = true;
  int lc_intermediate_size = 3072;
  int lc_rank = 128;
  int lc_num_slots = 7;
  bool enable_confidence_head = true;
  bool confidence_head_with_lc = true;
  bool has_own_lm_head = true;
  int target_index_topk = 2048;
  std::vector<int> target_kv_layers = {25, 29, 33, 37, 41};
  std::vector<int> target_index_layers = {25, 29, 33, 37, 41};

  int qk_head_dim() const { return qk_nope_head_dim + qk_rope_head_dim; }  // 256
  int latent_dim() const { return kv_lora_rank + qk_rope_head_dim; }       // 576
};

struct Dfly21Stats {
  bool cpu_mode = false;
  double load_seconds = 0.0;
  size_t gpu_bytes = 0;  // 0 in CPU mode
  size_t host_bytes = 0;
  int layers = 0;
  int fp8_tensors = 0;
  int int4_tensors = 0;
  int bf16_tensors = 0;
  bool has_v4_tail = false;
  size_t v4_tail_gpu_bytes = 0;
  bool shared_lm_head = false;
  bool squeeze_int4 = false;
};

// Optional non-owning view of target Card-0 Q8_G32 VNNI lm_head (TP=1 only) for Tier-B zero-duplicate aliasing.
// Strictly fail-closed: only aliased when dfly_config.json provenance.source=="base" AND 64-row cosine >= 0.995!
struct Dfly21SharedLmHead {
  const int8_t *d_vnni_w = nullptr;
  const uint16_t *d_vnni_sc_u16 = nullptr;
  int vocab = 0;
  int hidden = 0;
  const uint16_t *h_ref_rows_bf16 = nullptr;
  int h_ref_n_rows = 0;
};

// Host-side view of target layers [25, 29, 33, 37, 41] compressed MLA KV caches & sparse index lists.
struct Dfly21ContextView {
  int ctx_len = 0;
  // 5 pointers (one per DFly2.1 layer), each pointing to [ctx_len, 576] FP32 host latents
  // (c_kv[512] after kv_a_layernorm || k_pe[64] after GLM interleaved RoPE).
  const float *ctx_latents_f32[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  // Optional 5 per-layer sparse index lists (int32 indices into [0..ctx_len-1]);
  // when sparse_indices[l] == nullptr or n_sel[l] <= 0, attends to all [0..ctx_len-1].
  const int32_t *sparse_indices[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  int n_sel[5] = {0, 0, 0, 0, 0};
};

struct Dfly21DraftOutput {
  std::vector<int32_t> draft_tokens;              // [lc_num_slots = 7]
  std::vector<float> conf_logits;                 // [7]
  std::vector<float> conf_probs;                  // [7] sigmoid(conf_logits)
  std::vector<std::array<std::pair<int32_t, float>, 4>> top4_cands;  // [steps] top-4 Gumbel-perturbed {tok, score} for ZE tree
  std::vector<float> lc_latents;                  // [7 * 128]
  std::vector<float> h_final;                     // [8 * 3072]
  // Optional outputs populated when requested:
  std::vector<float> base_logits;                 // [8 * 120832]
  std::vector<float> corr_logits;                 // [7 * 120832]
  std::vector<float> h_after_fuse;                // [8 * 3072]
  std::vector<std::vector<float>> h_after_layers; // [5][8 * 3072]
};

// Host-testable math primitives (exact parity with compressed-tensors & modeling_hy_v4_flash.py):
float fp8_e4m3fn_to_f32(uint8_t bits);
void dequant_fp8_block128_to_f32(const uint8_t *q, const uint16_t *sc_bf16, int rows, int cols, float *out);
void unpack_int4_g128_to_f32(const int32_t *packed, const uint16_t *sc_bf16, int rows, int cols, float *out);
void apply_rope_glm_interleaved_f32(float *x, int heads, int seq, int rope_dim, int pos0, float theta);

class Hy41Dfly21Drafter {
 public:
  // Callback provided by target model to fetch a single token's [3072] FP32 embedding (avoids duplicating 742 MB embed table).
  using EmbedLookupFn = std::function<void(int32_t tok_id, float *out_hidden)>;

  // gpu_q may be nullptr when cpu_mode == true (0.000 GiB GPU VRAM).
  // pack_dir may be a directory containing dfly21.safetensors + dfly_config.json or direct path to dfly21.safetensors.
  Hy41Dfly21Drafter(sycl::queue *gpu_q, const std::string &pack_dir, bool cpu_mode = false, int threads = 16,
                    bool int4_weights = false, const Dfly21SharedLmHead *shared_lm_head = nullptr);

  // Fail-closed check: returns true ONLY when pack_dir's dfly_config.json has
  // dfly_lm_head_provenance.source=="base" AND dfly21.safetensors lm_head matches
  // target_ref_rows_bf16 ([ref_rows, hidden]) with cosine >= min_cos!
  static bool probe_can_share_base_lm_head(const std::string &pack_dir,
                                           const uint16_t *target_ref_rows_bf16,
                                           int ref_rows, int vocab, int hidden,
                                           double min_cos = 0.995);
  ~Hy41Dfly21Drafter();
  Hy41Dfly21Drafter(const Hy41Dfly21Drafter &) = delete;
  Hy41Dfly21Drafter &operator=(const Hy41Dfly21Drafter &) = delete;

  const Dfly21Config &config() const;
  const Dfly21Stats &stats() const;
  bool has_v4_causal_tail() const;

  static constexpr int kDefaultRingCap = 2048;
  static constexpr int kRingSink = 16;
  static constexpr int kRingMargin = 16;  // rollback-safe margin for 16-row copy-lookup / BurstEdit verify

  // Resident Card-0 BF16 KV ring buffer (0 host<->GPU latent traffic, O(1) attention from ctx=1..1M!)
  void init_gpu_kv_ring(int slots, int ring_cap = kDefaultRingCap);
  int gpu_kv_ring_cap() const;
  void append_gpu_kv_ring(int rows, const int32_t *d_slots, const int32_t *d_pos, float *const dfly_lat_dev[5],
                          const int32_t *d_tree_path = nullptr, int src_rows = 0);
  void save_kv_ring_slot(int slot, std::vector<uint16_t> &out_bf16) const;
  void restore_kv_ring_slot(int slot, const std::vector<uint16_t> &in_bf16);
  void fork_kv_ring_slot(int dst, int src);

  // Coupled Gumbel-max speculative sampling parameters (inv_t <= 0 -> greedy argmax; inv_t > 0 -> logit*inv_t + gpu_gumbel(key, pos+k, tok)).
  void set_noise(int slot, uint64_t key, uint64_t pos, float inv_t);

  // Zero-copy fast GPU draft using resident Card-0 BF16 KV ring, XMX DPAS Q8_G32, persistent SYCL graph,
  // early-stop max_steps (depth) + conf_cut break, and GPU MTP fuse + GPU logit correction!
  bool draft_block_resident_gpu(int slot, int32_t anchor_tok, int block_pos0, int ctx_len,
                                const uint16_t *d_h_tgt_bf16, const uint16_t *embed_host_bf16, int vocab_size,
                                int max_steps, float conf_cut, bool use_graph,
                                Dfly21DraftOutput &out, double &draft_ms, std::string &err,
                                const uint16_t *d_embed_bf16 = nullptr);

  // Run one full 8-slot DFly2.1 speculative draft block (5 absorbed MLA+SwiGLU layers + FP8 lm_head +
  // 7-step autoregressive INT4-g128 logit_correction + confidence_head).
  bool draft_block(int32_t anchor_tok, int block_pos0, const float *h_target_final_f32,
                   const Dfly21ContextView &ctx, const EmbedLookupFn &embed_lookup,
                   Dfly21DraftOutput &out, double &draft_ms, std::string &err,
                   bool want_full_logits = false, bool want_taps = false);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::arch::hy41
