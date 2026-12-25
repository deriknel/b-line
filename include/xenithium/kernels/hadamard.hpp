// B-Line · Block-Hadamard pre-rotated weight support (normalized Walsh-Hadamard B = 128 | 256).
// Self-inverse orthogonal transform: H_B = H_B^T, H_B @ H_B^T = I_B (natural Sylvester order, scale 1/sqrt(B)).
// Pure C++ host reference + config metadata helpers; SYCL/ESIMD GPU launchers enabled when SYCL is active.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "xenithium/util/json.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#endif

namespace xenithium::kernels {

inline constexpr bool hadamard_block_valid(int b) { return b == 0 || b == 128 || b == 256; }

inline void validate_hadamard_block(int b, int dim, const char *ctx) {
  const std::string tag = ctx ? std::string(ctx) : std::string("hadamard");
  if (!hadamard_block_valid(b)) {
    throw std::invalid_argument(tag + ": invalid hadamard_block=" + std::to_string(b) +
                                " (expected 0, 128, or 256)");
  }
  if (b > 0 && (dim <= 0 || (dim % b) != 0)) {
    throw std::invalid_argument(tag + ": dimension " + std::to_string(dim) +
                                " is not a positive multiple of hadamard_block=" + std::to_string(b));
  }
}

// Parse optional `hadamard_block` metadata from pack config.json:
// checks quantization_config.hadamard_block first, then top-level hadamard_block; default 0 (unrotated).
inline int parse_hadamard_block_json(const json::Value &root, const char *ctx) {
  const std::string tag = ctx ? std::string(ctx) : std::string("hadamard");
  const json::Value *v = nullptr;
  if (const auto *qc = root.get_object("quantization_config")) {
    v = qc->get("hadamard_block");
  }
  if (!v) v = root.get("hadamard_block");
  if (!v || v->is_null()) return 0;
  if (!v->is_number()) {
    throw std::invalid_argument(tag + ": hadamard_block must be an integer (0, 128, or 256)");
  }
  const double d = v->num;
  if (!std::isfinite(d) || std::floor(d) != d) {
    throw std::invalid_argument(tag + ": hadamard_block must be an integer (0, 128, or 256)");
  }
  const int b = static_cast<int>(d);
  if (!hadamard_block_valid(b)) {
    throw std::invalid_argument(tag + ": unsupported hadamard_block=" + std::to_string(b) +
                                " (expected 0, 128, or 256)");
  }
  return b;
}

namespace hadamard_detail {
inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(uint32_t));
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + bias) >> 16);
}
}  // namespace hadamard_detail

// In-place normalized Sylvester Walsh-Hadamard transform on a single B-element block (B = 128 or 256).
inline void hadamard_block_f32_inplace(float *x, int block_size) {
  if (block_size != 128 && block_size != 256) {
    throw std::invalid_argument("hadamard_block_f32_inplace: block_size must be 128 or 256");
  }
  for (int h = 1; h < block_size; h <<= 1) {
    for (int i = 0; i < block_size; i += 2 * h) {
      for (int j = 0; j < h; ++j) {
        const float a = x[i + j];
        const float b = x[i + j + h];
        x[i + j] = a + b;
        x[i + j + h] = a - b;
      }
    }
  }
  const float inv_sqrt = (block_size == 128) ? 0.08838834764831845f : 0.0625f;
  for (int i = 0; i < block_size; ++i) x[i] *= inv_sqrt;
}

// Batched host FP32 block Walsh-Hadamard transform (in-place or out-of-place).
inline void hadamard_transform_f32(const float *src, float *dst, int rows, int dim, int block_size,
                                   int ld_src = 0, int ld_dst = 0) {
  if (rows < 0) throw std::invalid_argument("hadamard_transform_f32: negative rows");
  if (block_size != 128 && block_size != 256) {
    throw std::invalid_argument("hadamard_transform_f32: block_size must be 128 or 256");
  }
  if (dim <= 0 || (dim % block_size) != 0) {
    throw std::invalid_argument("hadamard_transform_f32: dim must be a positive multiple of block_size");
  }
  const int s_ld = (ld_src > 0) ? ld_src : dim;
  const int d_ld = (ld_dst > 0) ? ld_dst : dim;
  if (s_ld < dim || d_ld < dim) throw std::invalid_argument("hadamard_transform_f32: ld < dim");
  if (src == dst && s_ld != d_ld) throw std::invalid_argument("hadamard_transform_f32: in-place requires ld_src == ld_dst");
  if (rows == 0) return;
  if (!src || !dst) throw std::invalid_argument("hadamard_transform_f32: null pointer");
  const int nb = dim / block_size;
  for (int r = 0; r < rows; ++r) {
    const float *sr = src + static_cast<size_t>(r) * static_cast<size_t>(s_ld);
    float *dr = dst + static_cast<size_t>(r) * static_cast<size_t>(d_ld);
    for (int b = 0; b < nb; ++b) {
      float *db = dr + b * block_size;
      const float *sb = sr + b * block_size;
      if (db != sb) std::memcpy(db, sb, static_cast<size_t>(block_size) * sizeof(float));
      hadamard_block_f32_inplace(db, block_size);
    }
  }
}

// Batched host BF16 block Walsh-Hadamard transform (in-place or out-of-place, RNE BF16 rounding).
inline void hadamard_transform_bf16_host(const uint16_t *src, uint16_t *dst, int rows, int dim, int block_size,
                                         int ld_src = 0, int ld_dst = 0) {
  if (rows < 0) throw std::invalid_argument("hadamard_transform_bf16_host: negative rows");
  if (block_size != 128 && block_size != 256) {
    throw std::invalid_argument("hadamard_transform_bf16_host: block_size must be 128 or 256");
  }
  if (dim <= 0 || (dim % block_size) != 0) {
    throw std::invalid_argument("hadamard_transform_bf16_host: dim must be a positive multiple of block_size");
  }
  const int s_ld = (ld_src > 0) ? ld_src : dim;
  const int d_ld = (ld_dst > 0) ? ld_dst : dim;
  if (s_ld < dim || d_ld < dim) throw std::invalid_argument("hadamard_transform_bf16_host: ld < dim");
  if (src == dst && s_ld != d_ld) throw std::invalid_argument("hadamard_transform_bf16_host: in-place requires ld_src == ld_dst");
  if (rows == 0) return;
  if (!src || !dst) throw std::invalid_argument("hadamard_transform_bf16_host: null pointer");
  const int nb = dim / block_size;
  float buf[256];
  for (int r = 0; r < rows; ++r) {
    const uint16_t *sr = src + static_cast<size_t>(r) * static_cast<size_t>(s_ld);
    uint16_t *dr = dst + static_cast<size_t>(r) * static_cast<size_t>(d_ld);
    for (int b = 0; b < nb; ++b) {
      const uint16_t *sb = sr + b * block_size;
      uint16_t *db = dr + b * block_size;
      for (int i = 0; i < block_size; ++i) buf[i] = hadamard_detail::bf16_to_f32(sb[i]);
      hadamard_block_f32_inplace(buf, block_size);
      for (int i = 0; i < block_size; ++i) db[i] = hadamard_detail::f32_to_bf16_rne(buf[i]);
    }
  }
}

// Offline weight pre-rotation helper: W_rot[out_dim, in_dim] = W @ blockdiag(H_B, ..., H_B).
inline void hadamard_rotate_weight_f32(const float *w_src, float *w_dst, int out_dim, int in_dim, int block_size) {
  hadamard_transform_f32(w_src, w_dst, out_dim, in_dim, block_size);
}

#if defined(SYCL_LANGUAGE_VERSION)
// Zero-spill BMG 128-GRF ESIMD batched block Walsh-Hadamard transform (B = 128 | 256, in-place or out-of-place).
// Optional `dep` chains cleanly on out-of-order queues and SYCL command graphs.
sycl::event hadamard_transform_bf16(sycl::queue &q,
                                    const sycl::ext::oneapi::bfloat16 *src,
                                    sycl::ext::oneapi::bfloat16 *dst,
                                    int rows, int dim, int block_size,
                                    int ld_src = 0, int ld_dst = 0,
                                    const sycl::event *dep = nullptr);

sycl::event hadamard_transform_f32_gpu(sycl::queue &q,
                                       const float *src, float *dst,
                                       int rows, int dim, int block_size,
                                       int ld_src = 0, int ld_dst = 0,
                                       const sycl::event *dep = nullptr);
#endif

}  // namespace xenithium::kernels
