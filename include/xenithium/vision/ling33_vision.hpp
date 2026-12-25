// SPDX-License-Identifier: Apache-2.0
// B-Line · Native C++20/SYCL Qwen3-VL Vision Encoder for inclusionAI/Ling-3.3-flash.
// Architecture (exact port of BailingMoeV3VLVisionModel + linear_proj):
//   - Smart resize (factor=32, min_pixels=4096, max_pixels=4194304, CLIP mean/std)
//   - PatchEmbed Conv3d(3 -> 1152, k=[2,16,16], merge-ordered patches [N, 1536])
//   - Learned 48x48 pos_embed bilinear interpolation (linspace(0, 47, h/w), merge-ordered)
//   - 2D Vision RoPE (head_dim=72, rotary_dim=36, theta=10000, rotate_half)
//   - 27L ViT blocks (d=1152, 16H hd=72 bidirectional SDPA, LayerNorm 1e-6, gelu_pytorch_tanh MLP 1152->4304->1152)
//   - PatchMerger (LayerNorm 1e-6 -> 2x2 spatial concat [N/4, 4608], disable_merger_proj=true)
//   - linear_proj: Linear(4608 -> 4096) -> exact GELU(erf) -> Linear(4096 -> 4096) -> [N/4, 4096] BF16
// Supports BOTH --vision 1 (GPU on last card, isolated single-device sycl::context) AND --vision-cpu 1 (0.000 GiB VRAM).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/util/image.hpp"

namespace sycl {
inline namespace _V1 {
class queue;
}
}  // namespace sycl

namespace xenithium::vision {

struct Ling33VisionConfig {
  int layers = 27;
  int hidden = 1152;
  int heads = 16;
  int intermediate = 4304;
  int in_channels = 3;
  int patch_size = 16;
  int temporal_patch_size = 2;
  int spatial_merge_size = 2;
  int num_position_embeddings = 2304;  // 48 x 48
  int merger_out_dim = 4608;           // 1152 * 4
  int out_hidden_size = 4096;          // Ling-3.3 LLM hidden_size
  int64_t min_pixels = 4096;
  int64_t max_pixels = 4194304;
  float layer_norm_eps = 1e-6f;
  float rope_theta = 10000.0f;
  float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  float std[3] = {0.26862954f, 0.26130258f, 0.27577711f};

  int head_dim() const { return hidden / heads; }  // 72
  int patch_dim() const { return in_channels * temporal_patch_size * patch_size * patch_size; }  // 1536
  int pos_edge() const { return 48; }
  int factor() const { return patch_size * spatial_merge_size; }  // 32
};

struct Ling33GridPlan {
  int resized_height = 0;
  int resized_width = 0;
  int grid_h = 0;
  int grid_w = 0;
  int merged_h = 0;
  int merged_w = 0;
  int vit_patches() const { return grid_h * grid_w; }
  int out_tokens() const { return merged_h * merged_w; }
};

struct Ling33VisionStats {
  bool cpu_offload = true;
  int gpu_card = -1;
  double load_seconds = 0.0;
  size_t gpu_bytes = 0;   // 0 in --vision-cpu 1 mode
  size_t host_bytes = 0;
  int layers = 0;
};

// Host-testable math helpers (100% pure CPU, zero GPU dependency)
Ling33GridPlan plan_ling33_image_grid(int width, int height, const Ling33VisionConfig &cfg,
                                      int64_t max_pixels_override = 0);

// Bicubic resize to factor-32 grid + CLIP normalize + merge-order [N, 1536] patchify (t=2 duplicated for still image).
void preprocess_ling33_image(const util::Image &img, const Ling33VisionConfig &cfg,
                             std::vector<float> &patches_f32, Ling33GridPlan &plan,
                             int64_t max_pixels_override = 0);

// Exact bilinear interpolation of learned pos_embed [2304, 1152] (48x48 grid) in merge order -> [grid_h*grid_w, 1152].
void interpolate_ling33_pos_embed(const float *pos_table_f32, int grid_h, int grid_w,
                                  const Ling33VisionConfig &cfg, std::vector<float> &out_f32);

// Exact 2D Vision RoPE tables in merge order -> cos_out, sin_out [grid_h*grid_w, 72] (IEEE FP64 -> FP32).
void build_ling33_2d_rope(int grid_h, int grid_w, const Ling33VisionConfig &cfg,
                          std::vector<float> &cos_out, std::vector<float> &sin_out);

bool ling33_vision_enabled(int vision_flag, bool vision_explicit, int vision_cpu_flag);
std::string resolve_ling33_vision_path(const std::string &model_dir, const std::string &vision_opt);

class Ling33VisionEncoder {
 public:
  // If cpu_offload == true: 0.000 GiB GPU VRAM (multi-threaded CPU path, never opens a SYCL device!).
  // If cpu_offload == false: opens an isolated single-device sycl::context on `gpu_card` (clean teardown, zero umfPoolDestroy crash!).
  Ling33VisionEncoder(const std::string &weights_path, const Ling33VisionConfig &cfg,
                      bool cpu_offload = true, int gpu_card = -1, int cpu_threads = 0);
  ~Ling33VisionEncoder() noexcept;

  Ling33VisionEncoder(const Ling33VisionEncoder &) = delete;
  Ling33VisionEncoder &operator=(const Ling33VisionEncoder &) = delete;

  // Full image pipeline: resize -> patchify -> 27L ViT -> merger -> linear_proj -> [out_tokens, 4096] BF16.
  bool encode(const util::Image &img, std::vector<uint16_t> &out_bf16, Ling33GridPlan &plan,
              double &elapsed_ms, std::string &err, int64_t max_pixels_override = 0) const;

  // Direct pre-patchified forward ([grid_h * grid_w, 1536] -> [merged_h * merged_w, 4096] BF16) for exact parity tests.
  bool encode_patches(const float *patches_f32, int grid_h, int grid_w,
                      std::vector<uint16_t> &out_bf16, double &elapsed_ms, std::string &err) const;

  const Ling33VisionStats &stats() const { return stats_; }
  const Ling33VisionConfig &config() const { return cfg_; }

 private:
  struct Impl;
  Ling33VisionConfig cfg_;
  Ling33VisionStats stats_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::vision
