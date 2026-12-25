// SPDX-License-Identifier: Apache-2.0
// B-Line native C++20/SYCL/oneDNN Hy4.1-flash SigLIP2-So400m AnyRes Vision Encoder (up to 2048x2048).
// Architecture (exact port of transformers HYV4VLVisionModel + HYV4VLImageProcessor):
//   - AnyRes bicubic smart_resize (factor=32, min_pixels=4096, max_pixels=4194304, mean=0.5, std=0.5)
//   - PatchEmbed Conv2d(3 -> 1152, k=16, s=16) + 128x128 learned pos_embed bilinear interp ((h+0.1)/128, (w+0.1)/128)
//   - 27L SigLIP2 encoder blocks (d=1152, 16H hd=72 bidirectional SDPA, LayerNorm 1e-5, GELU-erf MLP 1152->4304->1152)
//   - Perceive PatchMerger: RMSNorm(1e-5) -> Conv2d(1152->4608, k=2, s=2) -> GELU-erf -> Conv2d(4608->3072, k=1)
//     + row-end image_newline [3072] -> [merged_h * (merged_w + 1), 3072] BF16 tokens
// Supports BOTH --vision 1 (GPU Q8-g128 + BF16, ~0.62 GiB VRAM) AND --vision-cpu 1 (0.000 GiB GPU VRAM).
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

struct Hy41VisionConfig {
  int layers = 27;
  int hidden = 1152;
  int heads = 16;
  int intermediate = 4304;
  int patch_size = 16;
  int spatial_merge_size = 2;
  int out_hidden_size = 3072;
  int max_image_size = 2048;
  int64_t min_pixels = 4096;
  int64_t max_pixels = 4194304;
  float rms_norm_eps = 1e-5f;
  float layer_norm_eps = 1e-5f;
  int group = 128;

  int head_dim() const { return hidden / heads; }                                // 72
  int patch_dim() const { return 3 * patch_size * patch_size; }                  // 768
  int pos_edge() const { return max_image_size / patch_size; }                   // 128
  int factor() const { return patch_size * spatial_merge_size; }                 // 32
  int merge_in_dim() const { return hidden * spatial_merge_size * spatial_merge_size; }  // 4608
};

struct Hy41VisionStats {
  bool cpu_offload = false;
  double load_seconds = 0.0;
  size_t gpu_bytes = 0;  // 0 in --vision-cpu 1 mode
  size_t host_bytes = 0;
  int layers = 0;
  int q8_modules = 0;
  int bf16_tensors = 0;
};

struct Hy41GridPlan {
  int resized_height = 0;
  int resized_width = 0;
  int grid_h = 0;
  int grid_w = 0;
  int merged_h = 0;
  int merged_w = 0;
  int vit_patches() const { return grid_h * grid_w; }
  int out_tokens() const { return merged_h * (merged_w + 1); }  // +1 image_newline per merged row
};

// Host-testable math helpers (exact port of HYV4VLImageProcessor + HYV4VLVisionPatchEmbed + PatchMerger):
Hy41GridPlan plan_hy41_image_grid(int width, int height, const Hy41VisionConfig &cfg,
                                  int64_t max_pixels_override = 0);

// Bicubic resize to smart_resize(h, w, factor=32) + (x/255 - 0.5)/0.5 + row-major [grid_h * grid_w, 768] patchify.
void preprocess_hy41_image(const util::Image &img, const Hy41VisionConfig &cfg,
                           std::vector<float> &patches_f32, Hy41GridPlan &plan,
                           int64_t max_pixels_override = 0);

// Exact bilinear interpolation of learned pos_embed[1:, :] ([pos_edge * pos_edge, hidden]) using
// PyTorch F.interpolate(..., scale_factor=((grid_h + 0.1) / pos_edge, (grid_w + 0.1) / pos_edge),
// mode='bilinear', align_corners=False).
void interpolate_hy41_pos_embed_f32(const float *pos_table_1_to_end, int pos_edge, int hidden,
                                    int grid_h, int grid_w, std::vector<float> &out_pos);

// Exact 2x2 channel-major unfold matching Conv2d(hidden, hidden*m*m, k=m, s=m) weight layout [out_c, in_c, m, m]:
// in_vit: [grid_h * grid_w, hidden] -> out: [(grid_h/m) * (grid_w/m), hidden * m * m] where col = c*m*m + dr*m + dc.
void unfold_hy41_merge_f32(const float *in_vit, int grid_h, int grid_w, int hidden, int m,
                           std::vector<float> &out);

// Resolve a Hy4.1 standalone vision pack directory or direct .safetensors file path.
// Accepts explicit --vision-model (file or directory) or auto-discovers sibling
// Vision-Hy41/, Vision-SigLIP2-Q8/, Vision/, Vision-Q8/, Vision-BF16/, or vision/ beside model_dir.
// Explicit `--vision 0` always disables vision even when `--vision-cpu 1` / `XEN_VISION_CPU=1` is set.
inline bool hy41_vision_enabled(int vision, bool vision_explicit, int vision_cpu) {
  return vision != 0 || (!vision_explicit && vision_cpu != 0);
}

std::string resolve_hy41_vision_path(const std::string &model_dir, const std::string &vision_opt);

// Load Hy4.1 vision config from a pack directory or direct .safetensors path (supports flat vision_config.json /
// config.json, nested HF vision_config, and preprocessor_config.json min_pixels / max_pixels fallback).
Hy41VisionConfig load_hy41_vision_config_from_path(const std::string &pack_path);

// Peak GPU scratch bytes (excluding static weights) for a given max_pixels cap.
size_t hy41_vision_scratch_bytes(const Hy41VisionConfig &cfg, int64_t max_pixels);

class Hy41VisionEncoder {
 public:
  // gpu_q may be nullptr when cpu_offload == true (0.000 GiB GPU VRAM).
  // When cpu_offload == false, constructs a dedicated owned in-order sycl::queue with enable_profiling()
  // in an isolated sycl::context on gpu_q->get_device() so HTTP-thread vision work never races Model queues and
  // satisfies oneDNN v3.13.2 + NEO 26.44 sycl_interop::execute() requirements.
  // pack_dir may be a directory containing hy41_vision.safetensors / vision_siglip2_q8.safetensors /
  // vision_siglip2_bf16.safetensors / vision.safetensors / model.safetensors + config.json/vision_config.json,
  // or a direct path to a single .safetensors file.
  Hy41VisionEncoder(sycl::queue *gpu_q, const std::string &pack_dir, bool cpu_offload, int threads = 16);
  ~Hy41VisionEncoder();
  Hy41VisionEncoder(const Hy41VisionEncoder &) = delete;
  Hy41VisionEncoder &operator=(const Hy41VisionEncoder &) = delete;

  const Hy41VisionConfig &config() const;
  const Hy41VisionStats &stats() const;

  // End-to-end image encoding: preprocess -> PatchEmbed+Pos -> 27L SigLIP2 -> Perceive + image_newline.
  // Output: [plan.out_tokens(), out_hidden_size(3072)] BF16.
  bool encode(const util::Image &img, std::vector<uint16_t> &out_bf16, Hy41GridPlan &plan,
              double &encode_ms, std::string &err, int64_t max_pixels_override = 0);

  // Direct patch input [grid_h * grid_w, 768] FP32 (for exact golden parity independent of image resize).
  bool encode_patches(const float *patches_f32, int grid_h, int grid_w,
                      std::vector<uint16_t> &out_bf16, int &out_tokens,
                      double &encode_ms, std::string &err);

  // Diagnostic variant also returning intermediate PatchEmbed+Pos and 27L ViT last_hidden_state (FP32).
  bool encode_patches_taps(const float *patches_f32, int grid_h, int grid_w,
                           std::vector<float> &out_emb_pos, std::vector<float> &out_vit_last,
                           std::vector<uint16_t> &out_bf16, int &out_tokens,
                           double &encode_ms, std::string &err);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::vision
