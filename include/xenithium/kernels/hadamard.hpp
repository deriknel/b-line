// B-Line · Block-Hadamard pre-rotated weight support (normalized Walsh-Hadamard B = 128 | 256).
// Self-inverse orthogonal transform: H_B = H_B^T, H_B @ H_B^T = I_B (natural Sylvester order, scale 1/sqrt(B)).
// Pure C++ host reference + config metadata helpers; SYCL/ESIMD GPU launchers enabled when SYCL is active.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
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

#if defined(__AVX2__)
// In-register 8-wide FWHT stages h=1, 2, 4 on a single YMM vector (zero memory traffic).
inline __m256 hadamard_wht8_avx2(__m256 v) {
  const __m256 sign1 = _mm256_setr_ps(1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f);
  v = _mm256_add_ps(_mm256_mul_ps(v, sign1), _mm256_permute_ps(v, 0xB1));
  const __m256 sign2 = _mm256_setr_ps(1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f);
  v = _mm256_add_ps(_mm256_mul_ps(v, sign2), _mm256_permute_ps(v, 0x4E));
  const __m256 lo = _mm256_permute2f128_ps(v, v, 0x00);
  const __m256 hi = _mm256_permute2f128_ps(v, v, 0x11);
  const __m256 sign4 = _mm256_setr_ps(1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f);
  return _mm256_add_ps(lo, _mm256_mul_ps(hi, sign4));
}

inline void hadamard_block128_f32_avx2(float *x, float scale) {
  __m256 v[16];
  for (int k = 0; k < 16; ++k) v[k] = hadamard_wht8_avx2(_mm256_loadu_ps(x + k * 8));
  for (int k = 0; k < 16; k += 2) {
    const __m256 a = v[k], c = v[k + 1];
    v[k] = _mm256_add_ps(a, c);
    v[k + 1] = _mm256_sub_ps(a, c);
  }
  for (int k = 0; k < 16; k += 4) {
    for (int j = 0; j < 2; ++j) {
      const __m256 a = v[k + j], c = v[k + j + 2];
      v[k + j] = _mm256_add_ps(a, c);
      v[k + j + 2] = _mm256_sub_ps(a, c);
    }
  }
  for (int k = 0; k < 16; k += 8) {
    for (int j = 0; j < 4; ++j) {
      const __m256 a = v[k + j], c = v[k + j + 4];
      v[k + j] = _mm256_add_ps(a, c);
      v[k + j + 4] = _mm256_sub_ps(a, c);
    }
  }
  const __m256 vs = _mm256_set1_ps(scale);
  for (int j = 0; j < 8; ++j) {
    const __m256 a = v[j], c = v[j + 8];
    _mm256_storeu_ps(x + j * 8, _mm256_mul_ps(_mm256_add_ps(a, c), vs));
    _mm256_storeu_ps(x + (j + 8) * 8, _mm256_mul_ps(_mm256_sub_ps(a, c), vs));
  }
}
#endif

// In-place normalized Sylvester Walsh-Hadamard transform on a single B-element block (B = 128 or 256).
inline void hadamard_block_f32_inplace(float *x, int block_size) {
  if (block_size != 128 && block_size != 256) {
    throw std::invalid_argument("hadamard_block_f32_inplace: block_size must be 128 or 256");
  }
#if defined(__AVX2__)
  if (block_size == 128) {
    hadamard_block128_f32_avx2(x, 0.08838834764831845f);
    return;
  }
  hadamard_block128_f32_avx2(x, 1.0f);
  hadamard_block128_f32_avx2(x + 128, 1.0f);
  const __m256 vs = _mm256_set1_ps(0.0625f);
  for (int j = 0; j < 128; j += 8) {
    const __m256 a = _mm256_loadu_ps(x + j);
    const __m256 c = _mm256_loadu_ps(x + 128 + j);
    _mm256_storeu_ps(x + j, _mm256_mul_ps(_mm256_add_ps(a, c), vs));
    _mm256_storeu_ps(x + 128 + j, _mm256_mul_ps(_mm256_sub_ps(a, c), vs));
  }
  return;
#else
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
#endif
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
#if defined(__AVX2__)
      for (int i = 0; i < block_size; i += 8) {
        const __m128i h16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sb + i));
        _mm256_storeu_ps(buf + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h16), 16)));
      }
      hadamard_block_f32_inplace(buf, block_size);
      const __m256i v_7fff = _mm256_set1_epi32(0x7FFF);
      const __m256i v_one = _mm256_set1_epi32(1);
      const __m256i v_abs = _mm256_set1_epi32(0x7FFFFFFF);
      const __m256i v_inf = _mm256_set1_epi32(0x7F800000);
      const __m256i v_qnan = _mm256_set1_epi32(0x7FC0);
      for (int i = 0; i < block_size; i += 16) {
        const __m256i u0 = _mm256_castps_si256(_mm256_loadu_ps(buf + i));
        const __m256i u1 = _mm256_castps_si256(_mm256_loadu_ps(buf + i + 8));
        const __m256i nan0 = _mm256_cmpgt_epi32(_mm256_and_si256(u0, v_abs), v_inf);
        const __m256i nan1 = _mm256_cmpgt_epi32(_mm256_and_si256(u1, v_abs), v_inf);
        const __m256i r0 = _mm256_srli_epi32(_mm256_add_epi32(u0, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u0, 16), v_one))), 16);
        const __m256i r1 = _mm256_srli_epi32(_mm256_add_epi32(u1, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u1, 16), v_one))), 16);
        const __m256i b0 = _mm256_blendv_epi8(r0, v_qnan, nan0);
        const __m256i b1 = _mm256_blendv_epi8(r1, v_qnan, nan1);
        const __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi32(b0, b1), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(db + i), pk);
      }
#else
      for (int i = 0; i < block_size; ++i) buf[i] = hadamard_detail::bf16_to_f32(sb[i]);
      hadamard_block_f32_inplace(buf, block_size);
      for (int i = 0; i < block_size; ++i) db[i] = hadamard_detail::f32_to_bf16_rne(buf[i]);
#endif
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
