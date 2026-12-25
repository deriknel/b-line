// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5.7 Hy4.1 DBlaze V4 L2-Resident Causal Tail Corrector (17.5 MiB INT4-g128).
// Bolts cleanly onto frozen Hy4.1 DFly2.1 / DBlaze V3 backbones (zero backbone retraining) with
// 100% automatic fallback to stock/V3 when V4 tail weights are absent.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/arch/common/dspine2/config.hpp"

namespace sycl {
inline namespace _V1 {
class queue;
}
}  // namespace sycl

namespace xenithium::arch::hy41 {

struct TailLinearHost {
  int out_rows = 0;
  int in_cols = 0;
  int group_size = 128;
  bool is_int4 = false;
  std::vector<int32_t> packed;   // [out_rows, in_cols / 8] unsigned 4-bit nibbles (sym offset 8)
  std::vector<uint16_t> scales;  // [out_rows, in_cols / group_size] BF16
  std::vector<float> f32;        // [out_rows, in_cols] materialized or direct BF16->F32
};

struct Hy41TailV4WeightsHost {
  dspine2::CausalTailConfig cfg = dspine2::CausalTailConfig::hy41_v4();
  std::vector<float> h_norm;      // [H]
  std::vector<float> embed_norm;  // [H]
  std::vector<float> lm_norm;     // [H]
  std::vector<float> pfx_norm;    // [H]
  TailLinearHost gate_proj;       // [I_t, 3H]
  TailLinearHost up_proj;         // [I_t, 3H]
  TailLinearHost down_proj;       // [H, I_t]
  TailLinearHost pfx_q;           // [D_pfx, H]
  TailLinearHost pfx_k;           // [D_pfx, H]
  TailLinearHost pfx_v;           // [D_pfx, H]
  TailLinearHost pfx_o;           // [H, D_pfx]
  std::vector<float> innov_norm;  // [H]
  std::vector<float> spine_norm;  // [D_sp]
  TailLinearHost innov_down;      // [D_sp, H + D_sp]
  TailLinearHost innov_up;        // [H, D_sp]
};

struct Hy41TailV4Noise {
  uint64_t key = 0;
  uint64_t pos0 = 0;
  float inv_t = 0.0f;  // 0.0f = greedy argmax; >0 = coupled Gumbel-Max
};

struct Hy41TailV4Output {
  std::vector<int32_t> draft_tokens;
  std::vector<std::array<std::pair<int32_t, float>, 4>> top4_cands;
  std::vector<float> cand_scores;
};

struct Hy41TailV4Stats {
  bool loaded = false;
  bool cpu_mode = true;
  bool is_int4 = false;
  size_t host_bytes = 0;
  size_t gpu_bytes = 0;
  int int4_tensors = 0;
  int bf16_tensors = 0;
  std::string source_path;
};

void hy41_tail_v4_vocab_topk_ref(const float *logits, int vocab_size, int k_cand, int32_t *out_ids);

void hy41_tail_v4_forward_ref(
    const Hy41TailV4WeightsHost &w,
    int32_t anchor_tok,
    int steps,
    const float *h_raw_f32,
    const int32_t *cand_ids,
    const std::function<void(int32_t, float *)> &embed_lookup_f32,
    const std::function<void(int32_t, float *)> &lm_head_lookup_f32,
    const Hy41TailV4Noise &noise,
    Hy41TailV4Output &out,
    const float *e_in_last_f32 = nullptr,
    const float *u_spine_f32 = nullptr);

std::string resolve_hy41_tail_v4_path(const std::string &pack_dir);

class Hy41CausalTailV4 {
 public:
  Hy41CausalTailV4(sycl::queue *gpu_q, const std::string &safetensors_path,
                   const dspine2::CausalTailConfig &cfg, bool cpu_mode);
  ~Hy41CausalTailV4();
  Hy41CausalTailV4(const Hy41CausalTailV4 &) = delete;
  Hy41CausalTailV4 &operator=(const Hy41CausalTailV4 &) = delete;

  const dspine2::CausalTailConfig &config() const;
  const Hy41TailV4Stats &stats() const;
  const Hy41TailV4WeightsHost &host_weights() const;

  void forward_cpu(
      int32_t anchor_tok,
      int steps,
      const float *h_raw_f32,
      const int32_t *cand_ids,
      const std::function<void(int32_t, float *)> &embed_lookup_f32,
      const std::function<void(int32_t, float *)> &lm_head_lookup_f32,
      const Hy41TailV4Noise &noise,
      Hy41TailV4Output &out,
      const float *e_in_last_f32 = nullptr,
      const float *u_spine_f32 = nullptr) const;

  void forward_gpu(
      sycl::queue &q,
      int32_t anchor_tok,
      int steps,
      const uint16_t *d_h_raw_bf16,
      const int32_t *d_cand_ids,
      const uint16_t *d_embed_bf16,
      const uint16_t *d_lm_head_bf16,
      int vocab_size,
      const Hy41TailV4Noise &noise,
      int32_t *d_out_tokens,
      int32_t *d_out_top4_ids,
      float *d_out_top4_vals);

  static void launch_vocab_topk_gpu(
      sycl::queue &q,
      int steps,
      int vocab_size,
      int k_cand,
      const float *d_logits_f32,
      int32_t *d_cand_ids,
      int32_t *d_tile_ids_scratch,
      float *d_tile_vals_scratch);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::arch::hy41
