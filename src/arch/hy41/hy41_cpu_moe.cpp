// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"
#include "xenithium/kernels/hadamard.hpp"
#include "../nemochonk/iq_grids.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace xenithium::arch::hy41 {
namespace {

inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float hy41_swiglu(float g, float u, float limit) {
  if (g > limit) g = limit;
  if (u > limit) u = limit;
  if (u < -limit) u = -limit;
  const float sig = 1.0f / (1.0f + std::exp(-g));
  return (g * sig) * u;
}

// Split contiguous FP32 vector [k] into even-indexed [k/2] and odd-indexed [k/2] elements.
// This aligns 1:1 with packed INT4 bytes (low nibble = even col, high nibble = odd col)
// so the AVX2 inner loop needs ZERO shuffles!
inline void split_even_odd_bf16(const uint16_t *src_bf16, int k, float *even_out, float *odd_out) {
  const int half = k / 2;
  for (int i = 0; i < half; ++i) {
    even_out[i] = bf16_bits_to_f32(src_bf16[2 * i + 0]);
    odd_out[i] = bf16_bits_to_f32(src_bf16[2 * i + 1]);
  }
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(s);
  s = _mm_add_ps(s, shuf);
  shuf = _mm_movehl_ps(shuf, s);
  s = _mm_add_ss(s, shuf);
  return _mm_cvtss_f32(s);
}

// Multi-row (K = 1..8) INT4-g128 dot product for ONE output row against K even/odd-split input vectors.
// Reads the 128-element (64B) weight cache line ONCE and reuses it across all K tokens!
template <int K>
inline void dot_int4_g128_row_avx2(const uint32_t *w_pk, const uint16_t *w_sc, int n_grp,
                                   const float *const *x_even, const float *const *x_odd,
                                   float out[K]) {
  const __m256i mask0f = _mm256_set1_epi32(0x0F);
  const __m256i eight = _mm256_set1_epi32(8);

  __m256 total[K];
  for (int t = 0; t < K; ++t) total[t] = _mm256_setzero_ps();

  const uint8_t *w_bytes = reinterpret_cast<const uint8_t *>(w_pk);
  for (int g = 0; g < n_grp; ++g) {
    const __m256 sc = _mm256_set1_ps(bf16_bits_to_f32(w_sc[g]));
    __m256 grp[K];
    for (int t = 0; t < K; ++t) grp[t] = _mm256_setzero_ps();

    const uint8_t *gb = w_bytes + static_cast<size_t>(g) * 64u;
    const int x_base = g * 64;  // 64 even + 64 odd = 128 elements

    // 64 bytes = 8 iterations of 8 bytes (= 16 INT4 weights = 8 even + 8 odd)
    for (int c = 0; c < 8; ++c) {
      const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(gb + c * 8));
      const __m256i b32 = _mm256_cvtepu8_epi32(raw8);
      const __m256i lo_i = _mm256_sub_epi32(_mm256_and_si256(b32, mask0f), eight);
      const __m256i hi_i = _mm256_sub_epi32(_mm256_srli_epi32(b32, 4), eight);
      const __m256 w_ev = _mm256_cvtepi32_ps(lo_i);
      const __m256 w_od = _mm256_cvtepi32_ps(hi_i);
      const int xoff = x_base + c * 8;
      for (int t = 0; t < K; ++t) {
        const __m256 xv_ev = _mm256_loadu_ps(x_even[t] + xoff);
        const __m256 xv_od = _mm256_loadu_ps(x_odd[t] + xoff);
        grp[t] = _mm256_fmadd_ps(w_ev, xv_ev, grp[t]);
        grp[t] = _mm256_fmadd_ps(w_od, xv_od, grp[t]);
      }
    }
    for (int t = 0; t < K; ++t) {
      total[t] = _mm256_fmadd_ps(grp[t], sc, total[t]);
    }
  }
  for (int t = 0; t < K; ++t) out[t] = hsum256_ps(total[t]);
}
#endif

// Portable scalar multi-row (K = 1..8) fallback with identical math & single-pass weight reuse.
template <int K>
inline void dot_int4_g128_row_scalar(const uint32_t *w_pk, const uint16_t *w_sc, int n_grp,
                                     const float *const *x_even, const float *const *x_odd,
                                     float out[K]) {
  for (int t = 0; t < K; ++t) out[t] = 0.0f;
  const uint8_t *w_bytes = reinterpret_cast<const uint8_t *>(w_pk);
  for (int g = 0; g < n_grp; ++g) {
    const float sc = bf16_bits_to_f32(w_sc[g]);
    float grp[K];
    for (int t = 0; t < K; ++t) grp[t] = 0.0f;
    const uint8_t *gb = w_bytes + static_cast<size_t>(g) * 64u;
    const int x_base = g * 64;
    for (int i = 0; i < 64; ++i) {
      const uint8_t b = gb[i];
      const float w_ev = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
      const float w_od = static_cast<float>(static_cast<int>(b >> 4) - 8);
      for (int t = 0; t < K; ++t) {
        grp[t] += w_ev * x_even[t][x_base + i] + w_od * x_odd[t][x_base + i];
      }
    }
    for (int t = 0; t < K; ++t) out[t] += grp[t] * sc;
  }
}

template <int K>
inline void dot_int4_g128_row(const uint32_t *w_pk, const uint16_t *w_sc, int n_grp,
                              const float *const *x_even, const float *const *x_odd,
                              float out[K]) {
#if defined(__AVX2__)
  dot_int4_g128_row_avx2<K>(w_pk, w_sc, n_grp, x_even, x_odd, out);
#else
  dot_int4_g128_row_scalar<K>(w_pk, w_sc, n_grp, x_even, x_odd, out);
#endif
}

inline uint16_t cpu_read_u16_le(const uint8_t *p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t cpu_read_u32_le(const uint8_t *p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

#if defined(__AVX2__)
// L1D-resident precomputed FP32 IQ grid & sign-flip tables (eliminates per-octet u8->u32->f32 & double lookups!)
struct IqAvx2Tables {
  alignas(32) uint32_t sign_mask[256][8];
  alignas(32) uint32_t sign7_mask[128][8];  // direct 7-bit IQ2_XXS sign index -> 8x FP32 sign masks (4 KB)
  alignas(32) float iq2xxs_f32[256][8];     // 8 KB L1D-resident
  alignas(32) float iq2s_f32[1024][8];      // 32 KB L1D/L2-resident (eliminates per-octet u64->u8->u32->f32!)
  alignas(32) float iq3s_f32[512][4];       // 8 KB L1D-resident
  IqAvx2Tables() {
    for (int s = 0; s < 256; ++s) {
      for (int b = 0; b < 8; ++b) sign_mask[s][b] = ((s >> b) & 1) ? 0x80000000u : 0u;
    }
    for (int s7 = 0; s7 < 128; ++s7) {
      const uint8_t sg = xenithium::nemochonk::iq::kSignsIq2xs[s7];
      for (int b = 0; b < 8; ++b) sign7_mask[s7][b] = ((sg >> b) & 1) ? 0x80000000u : 0u;
    }
    for (int i = 0; i < 256; ++i) {
      const uint64_t g = xenithium::nemochonk::iq::kIq2xxsGrid[i];
      for (int j = 0; j < 8; ++j) iq2xxs_f32[i][j] = static_cast<float>((g >> (8 * j)) & 0xFFu);
    }
    for (int i = 0; i < 1024; ++i) {
      const uint64_t g = xenithium::nemochonk::iq::kIq2sGrid[i];
      for (int j = 0; j < 8; ++j) iq2s_f32[i][j] = static_cast<float>((g >> (8 * j)) & 0xFFu);
    }
    for (int i = 0; i < 512; ++i) {
      const uint32_t g = xenithium::nemochonk::iq::kIq3sGrid[i];
      for (int j = 0; j < 4; ++j) iq3s_f32[i][j] = static_cast<float>((g >> (8 * j)) & 0xFFu);
    }
  }
};

inline const IqAvx2Tables &iq_avx2_tables() {
  static const IqAvx2Tables tbl;
  return tbl;
}

template <int K>
inline void dot_iq_row_avx2(const uint8_t *src_row, int cols, uint8_t fmt,
                            const float *const *x_f32, float out[K]) {
  const auto &tbl = iq_avx2_tables();
  const int nb = cols / 256;
  __m256 total[K];
  for (int t = 0; t < K; ++t) total[t] = _mm256_setzero_ps();

  if (fmt == uint8_t{1}) {
    // IQ2_XXS: direct L1D FP32 grid + direct 7-bit sign mask + scale hoisted ONCE per 32 elements (4x fewer vmulps!)
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 66u;
      const float d = xenithium::nemochonk::iq::fp16_to_f32(cpu_read_u16_le(blk));
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t *q = blk + 2 + 8 * ib;
        const uint32_t a1 = cpu_read_u32_le(q + 4);
        const __m256 db = _mm256_set1_ps(d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f);
        __m256 sub[K];
        for (int t = 0; t < K; ++t) sub[t] = _mm256_setzero_ps();
        const int base = b * 256 + ib * 32;
        for (int l = 0; l < 4; ++l) {
          const __m256 mag = _mm256_load_ps(tbl.iq2xxs_f32[q[l]]);
          const __m256 sm = _mm256_castsi256_ps(
              _mm256_load_si256(reinterpret_cast<const __m256i *>(tbl.sign7_mask[(a1 >> (7 * l)) & 127u])));
          const __m256 w = _mm256_xor_ps(mag, sm);
          const int off = base + l * 8;
          for (int t = 0; t < K; ++t) {
            sub[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_f32[t] + off), sub[t]);
          }
        }
        for (int t = 0; t < K; ++t) total[t] = _mm256_fmadd_ps(sub[t], db, total[t]);
      }
    }
  } else if (fmt == uint8_t{3}) {
    // IQ2_S: scale hoisted ONCE per 16 elements (2x fewer vmulps!)
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 82u;
      const float d = xenithium::nemochonk::iq::fp16_to_f32(cpu_read_u16_le(blk));
      const uint8_t *qs = blk + 2;
      const uint8_t *signs = blk + 34;
      const uint8_t *qh = blk + 66;
      const uint8_t *scales = blk + 74;
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc = scales[ib];
        const __m256 db0 = _mm256_set1_ps(d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f);
        const __m256 db1 = _mm256_set1_ps(d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f);
        const uint8_t qhb = qh[ib];
        const uint8_t *qs_ib = qs + ib * 4;
        const uint8_t *sg_ib = signs + ib * 4;
        const int base = b * 256 + ib * 32;
        __m256 sub0[K], sub1[K];
        for (int t = 0; t < K; ++t) { sub0[t] = _mm256_setzero_ps(); sub1[t] = _mm256_setzero_ps(); }
        for (int l = 0; l < 4; ++l) {
          const int gidx = static_cast<int>(qs_ib[l]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 0x300);
          const __m256 mag = _mm256_load_ps(tbl.iq2s_f32[gidx]);
          const __m256 sm = _mm256_castsi256_ps(
              _mm256_load_si256(reinterpret_cast<const __m256i *>(tbl.sign_mask[sg_ib[l]])));
          const __m256 w = _mm256_xor_ps(mag, sm);
          const int off = base + l * 8;
          if (l < 2) {
            for (int t = 0; t < K; ++t) sub0[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_f32[t] + off), sub0[t]);
          } else {
            for (int t = 0; t < K; ++t) sub1[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_f32[t] + off), sub1[t]);
          }
        }
        for (int t = 0; t < K; ++t) {
          total[t] = _mm256_fmadd_ps(sub0[t], db0, total[t]);
          total[t] = _mm256_fmadd_ps(sub1[t], db1, total[t]);
        }
      }
    }
  } else {
    // IQ3_S: L1D FP32 4-wide grid + scale hoisted ONCE per 32 elements (4x fewer vmulps!)
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 110u;
      const float d = xenithium::nemochonk::iq::fp16_to_f32(cpu_read_u16_le(blk));
      const uint8_t *qs = blk + 2;
      const uint8_t *qh = blk + 66;
      const uint8_t *signs = blk + 74;
      const uint8_t *scales = blk + 106;
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc_byte = scales[ib >> 1];
        const uint8_t sc_nib = (ib & 1) ? static_cast<uint8_t>(sc_byte >> 4) : static_cast<uint8_t>(sc_byte & 0xFu);
        const __m256 db = _mm256_set1_ps(d * static_cast<float>(1u + 2u * sc_nib));
        const uint8_t qhb = qh[ib];
        const uint8_t *qs_ib = qs + ib * 8;
        const uint8_t *sg_ib = signs + ib * 4;
        const int base = b * 256 + ib * 32;
        __m256 sub[K];
        for (int t = 0; t < K; ++t) sub[t] = _mm256_setzero_ps();
        for (int l = 0; l < 4; ++l) {
          const int i1 = static_cast<int>(qs_ib[2 * l + 0]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 256);
          const int i2 = static_cast<int>(qs_ib[2 * l + 1]) | ((static_cast<int>(qhb) << (7 - 2 * l)) & 256);
          const __m128 lo4 = _mm_load_ps(tbl.iq3s_f32[i1]);
          const __m128 hi4 = _mm_load_ps(tbl.iq3s_f32[i2]);
          const __m256 mag = _mm256_insertf128_ps(_mm256_castps128_ps256(lo4), hi4, 1);
          const __m256 sm = _mm256_castsi256_ps(
              _mm256_load_si256(reinterpret_cast<const __m256i *>(tbl.sign_mask[sg_ib[l]])));
          const __m256 w = _mm256_xor_ps(mag, sm);
          const int off = base + l * 8;
          for (int t = 0; t < K; ++t) {
            sub[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_f32[t] + off), sub[t]);
          }
        }
        for (int t = 0; t < K; ++t) total[t] = _mm256_fmadd_ps(sub[t], db, total[t]);
      }
    }
  }
  for (int t = 0; t < K; ++t) out[t] = hsum256_ps(total[t]);
}
#endif

template <int K>
inline void dot_iq_row_scalar(const uint8_t *src_row, int cols, uint8_t fmt,
                              const float *const *x_f32, float out[K]) {
  for (int t = 0; t < K; ++t) out[t] = 0.0f;
  const int nb = cols / 256;
  auto acc8 = [&](uint64_t g64, uint8_t sg, float scale_v, int off) {
    for (int j = 0; j < 8; ++j) {
      const float mag = scale_v * static_cast<float>((g64 >> (8 * j)) & 0xFFu);
      const float w = ((sg >> j) & 1u) ? -mag : mag;
      for (int t = 0; t < K; ++t) out[t] += w * x_f32[t][off + j];
    }
  };
  if (fmt == uint8_t{1}) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 66u;
      const float d = xenithium::nemochonk::iq::fp16_to_f32(cpu_read_u16_le(blk));
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t *q = blk + 2 + 8 * ib;
        const uint32_t a1 = cpu_read_u32_le(q + 4);
        const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
          const uint64_t g = xenithium::nemochonk::iq::kIq2xxsGrid[q[l]];
          const uint8_t sg = xenithium::nemochonk::iq::kSignsIq2xs[(a1 >> (7 * l)) & 127u];
          acc8(g, sg, db, b * 256 + ib * 32 + l * 8);
        }
      }
    }
  } else if (fmt == uint8_t{3}) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 82u;
      const float d = xenithium::nemochonk::iq::fp16_to_f32(cpu_read_u16_le(blk));
      const uint8_t *qs = blk + 2, *signs = blk + 34, *qh = blk + 66, *scales = blk + 74;
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc = scales[ib];
        const float db0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        const uint8_t qhb = qh[ib];
        for (int l = 0; l < 4; ++l) {
          const int gidx = static_cast<int>(qs[ib * 4 + l]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 0x300);
          acc8(xenithium::nemochonk::iq::kIq2sGrid[gidx], signs[ib * 4 + l], (l < 2) ? db0 : db1, b * 256 + ib * 32 + l * 8);
        }
      }
    }
  } else {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 110u;
      const float d = xenithium::nemochonk::iq::fp16_to_f32(cpu_read_u16_le(blk));
      const uint8_t *qs = blk + 2, *qh = blk + 66, *signs = blk + 74, *scales = blk + 106;
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc_byte = scales[ib >> 1];
        const uint8_t sc_nib = (ib & 1) ? static_cast<uint8_t>(sc_byte >> 4) : static_cast<uint8_t>(sc_byte & 0xFu);
        const float db = d * static_cast<float>(1u + 2u * sc_nib);
        const uint8_t qhb = qh[ib];
        for (int l = 0; l < 4; ++l) {
          const int i1 = static_cast<int>(qs[ib * 8 + 2 * l + 0]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 256);
          const int i2 = static_cast<int>(qs[ib * 8 + 2 * l + 1]) | ((static_cast<int>(qhb) << (7 - 2 * l)) & 256);
          const uint64_t g64 = static_cast<uint64_t>(xenithium::nemochonk::iq::kIq3sGrid[i1]) |
                               (static_cast<uint64_t>(xenithium::nemochonk::iq::kIq3sGrid[i2]) << 32);
          acc8(g64, signs[ib * 4 + l], db, b * 256 + ib * 32 + l * 8);
        }
      }
    }
  }
}

template <int K>
inline void dot_iq_row(const uint8_t *src_row, int cols, uint8_t fmt,
                       const float *const *x_f32, float out[K]) {
#if defined(__AVX2__)
  dot_iq_row_avx2<K>(src_row, cols, fmt, x_f32, out);
#else
  dot_iq_row_scalar<K>(src_row, cols, fmt, x_f32, out);
#endif
}

inline void dot_iq_row_dyn(int k, const uint8_t *src_row, int cols, uint8_t fmt,
                           const float *const *x_f32, float *out) {
  switch (k) {
    case 1: dot_iq_row<1>(src_row, cols, fmt, x_f32, out); break;
    case 2: dot_iq_row<2>(src_row, cols, fmt, x_f32, out); break;
    case 3: dot_iq_row<3>(src_row, cols, fmt, x_f32, out); break;
    case 4: dot_iq_row<4>(src_row, cols, fmt, x_f32, out); break;
    case 5: dot_iq_row<5>(src_row, cols, fmt, x_f32, out); break;
    case 6: dot_iq_row<6>(src_row, cols, fmt, x_f32, out); break;
    case 7: dot_iq_row<7>(src_row, cols, fmt, x_f32, out); break;
    default: dot_iq_row<8>(src_row, cols, fmt, x_f32, out); break;
  }
}

// Dispatch runtime k in [1..8] to compile-time specialized K so inner loop unrolls cleanly in YMM regs.
inline void dot_int4_g128_row_dyn(int k, const uint32_t *w_pk, const uint16_t *w_sc, int n_grp,
                                  const float *const *x_even, const float *const *x_odd,
                                  float *out) {
  switch (k) {
    case 1: dot_int4_g128_row<1>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 2: dot_int4_g128_row<2>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 3: dot_int4_g128_row<3>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 4: dot_int4_g128_row<4>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 5: dot_int4_g128_row<5>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 6: dot_int4_g128_row<6>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 7: dot_int4_g128_row<7>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 8: dot_int4_g128_row<8>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    default: throw std::invalid_argument("hy41_cpu_moe: k must be in 1..8");
  }
}

inline uint64_t fnv1a_64(const void *data, size_t bytes) {
  const uint8_t *p = reinterpret_cast<const uint8_t *>(data);
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

}  // namespace

void hy41_cpu_moe_int4_scalar_ref(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                                  const uint16_t *lat_in_bf16,
                                  const Hy41CpuExpertJob *jobs, int n_jobs,
                                  float *lat_out_f32, bool zero_out) {
  if (total_rows <= 0 || moe_hidden <= 0 || moe_inter <= 0 || (moe_hidden % 128) != 0 || (moe_inter % 128) != 0) {
    throw std::invalid_argument("hy41_cpu_moe_int4_scalar_ref: invalid dims");
  }
  if (zero_out) {
    std::memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
  }
  if (!jobs || n_jobs <= 0) return;

  const int h_u32 = moe_hidden / 8;
  const int h_grp = moe_hidden / 128;
  const int i_u32 = moe_inter / 8;
  const int i_grp = moe_inter / 128;

  std::vector<float> act_f32(static_cast<size_t>(moe_inter));
  for (int j = 0; j < n_jobs; ++j) {
    const auto &job = jobs[j];
    for (int t = 0; t < job.n_tok; ++t) {
      const int row = job.tok_pos[t];
      const float tw = job.tok_w[t];
      const uint16_t *x_bf16 = lat_in_bf16 + static_cast<size_t>(row) * static_cast<size_t>(moe_hidden);

      // Gate + Up + SwiGLU (BF16 round between Stage A and Stage B matching GPU act_scratch)
      for (int i = 0; i < moe_inter; ++i) {
        const uint32_t *g_pk = job.gu_packed + static_cast<size_t>(i) * static_cast<size_t>(h_u32);
        const uint32_t *u_pk = job.gu_packed + static_cast<size_t>(i + moe_inter) * static_cast<size_t>(h_u32);
        const uint16_t *g_sc = job.gu_scale_bf16 + static_cast<size_t>(i) * static_cast<size_t>(h_grp);
        const uint16_t *u_sc = job.gu_scale_bf16 + static_cast<size_t>(i + moe_inter) * static_cast<size_t>(h_grp);
        double g_acc = 0.0, u_acc = 0.0;
        for (int g = 0; g < h_grp; ++g) {
          const double sg = static_cast<double>(bf16_bits_to_f32(g_sc[g]));
          const double su = static_cast<double>(bf16_bits_to_f32(u_sc[g]));
          double gb = 0.0, ub = 0.0;
          for (int w = 0; w < 16; ++w) {
            const uint32_t gw = g_pk[g * 16 + w];
            const uint32_t uw = u_pk[g * 16 + w];
            for (int b = 0; b < 8; ++b) {
              const double xv = static_cast<double>(bf16_bits_to_f32(x_bf16[g * 128 + w * 8 + b]));
              const double gf = static_cast<double>(static_cast<int>((gw >> (4 * b)) & 0xFu) - 8);
              const double uf = static_cast<double>(static_cast<int>((uw >> (4 * b)) & 0xFu) - 8);
              gb += xv * gf;
              ub += xv * uf;
            }
          }
          g_acc += gb * sg;
          u_acc += ub * su;
        }
        const float a = hy41_swiglu(static_cast<float>(g_acc), static_cast<float>(u_acc), swiglu_limit);
        act_f32[static_cast<size_t>(i)] = bf16_bits_to_f32(f32_to_bf16_rne(a));
      }

      // Down + weighted accumulate
      float *y_row = lat_out_f32 + static_cast<size_t>(row) * static_cast<size_t>(moe_hidden);
      for (int o = 0; o < moe_hidden; ++o) {
        const uint32_t *d_pk = job.dn_packed + static_cast<size_t>(o) * static_cast<size_t>(i_u32);
        const uint16_t *d_sc = job.dn_scale_bf16 + static_cast<size_t>(o) * static_cast<size_t>(i_grp);
        double acc = 0.0;
        for (int g = 0; g < i_grp; ++g) {
          const double sd = static_cast<double>(bf16_bits_to_f32(d_sc[g]));
          double db = 0.0;
          for (int w = 0; w < 16; ++w) {
            const uint32_t dw = d_pk[g * 16 + w];
            for (int b = 0; b < 8; ++b) {
              const double av = static_cast<double>(act_f32[static_cast<size_t>(g * 128 + w * 8 + b)]);
              const double df = static_cast<double>(static_cast<int>((dw >> (4 * b)) & 0xFu) - 8);
              db += av * df;
            }
          }
          acc += db * sd;
        }
        y_row[o] += static_cast<float>(acc) * tw;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Hy41CpuMoePool::Impl — Persistent low-latency thread pool + async dispatcher
// ---------------------------------------------------------------------------
struct Hy41CpuMoePool::Impl {
  struct SubJob {
    const uint32_t *gu_packed = nullptr;
    const uint16_t *gu_scale = nullptr;
    const uint32_t *dn_packed = nullptr;
    const uint16_t *dn_scale = nullptr;
    const uint8_t *gu_iq_raw = nullptr;
    const uint8_t *dn_iq_raw = nullptr;
    uint8_t gu_fmt = uint8_t{0};
    uint8_t dn_fmt = uint8_t{0};
    int32_t tok_pos[8] = {};
    float tok_w[8] = {};
    int k = 0;  // 1..8
  };

  int n_threads = 1;
  std::vector<std::thread> workers;

  // Low-latency static-partition worker pool synchronization (atomic spin-then-park, zero mutex contention)
  std::mutex pool_mu;
  std::condition_variable pool_cv;
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> wave_gen{0};
  std::atomic<int> sleeping_workers{0};
  std::atomic<int> remaining_workers{0};
  int wave_n_tasks = 0;
  int wave_active_threads = 1;
  const std::function<void(int, int)> *wave_range_fn = nullptr;

  // Async top-level runner thread (so submit_async() returns immediately to GPU caller)
  std::thread async_runner;
  std::mutex async_mu;
  std::condition_variable async_cv;
  std::condition_variable async_done_cv;
  bool async_stop = false;
  bool async_busy = false;
  std::function<void()> async_task;
  std::exception_ptr async_err;

  // Reusable scratch buffers (zero per-step mallocs after warmup!)
  std::vector<float> x_even_buf;   // [total_rows * (moe_hidden / 2)]
  std::vector<float> x_odd_buf;    // [total_rows * (moe_hidden / 2)]
  std::vector<SubJob> sub_jobs;
  std::vector<float> x_f32_buf;    // [total_rows * moe_hidden] (for IQ cold experts)
  std::vector<float> act_even_buf; // [n_sub * 8 * (moe_inter / 2)]
  std::vector<float> act_odd_buf;  // [n_sub * 8 * (moe_inter / 2)]
  std::vector<float> act_f32_buf;  // [n_sub * 8 * moe_inter] (for IQ down_proj)
  std::vector<float> dn_part_buf;  // [n_sub * 8 * moe_hidden]
  std::vector<uint16_t> lat_rot_buf;  // reusable Hadamard input scratch
  std::vector<float> tmp_had_act;     // reusable Hadamard activation scratch

  explicit Impl(int nt) : n_threads(std::max(1, nt)) {
    if (n_threads > 1) {
      workers.reserve(static_cast<size_t>(n_threads - 1));
      for (int tid = 1; tid < n_threads; ++tid) {
        workers.emplace_back([this, tid]() { worker_loop(tid); });
      }
    }
    async_runner = std::thread([this]() { async_loop(); });
  }

  ~Impl() {
    try {
      wait_async();
    } catch (...) {
    }
    {
      std::lock_guard<std::mutex> lk(async_mu);
      async_stop = true;
    }
    async_cv.notify_one();
    if (async_runner.joinable()) async_runner.join();

    {
      std::lock_guard<std::mutex> lk(pool_mu);
      stop.store(true, std::memory_order_release);
      wave_gen.fetch_add(1, std::memory_order_release);
    }
    pool_cv.notify_all();
    for (auto &w : workers) {
      if (w.joinable()) w.join();
    }
  }

  void worker_loop(int tid) {
    uint64_t seen = 0;
    while (true) {
      // Adaptive spin (~2 ms) bridges inter-layer GPU gaps (~250-600 us) with ZERO futex wakeups,
      // then parks cleanly on CV (0% idle CPU!). Dekker seq_cst prevents any missed wakeup.
      uint64_t cur = wave_gen.load(std::memory_order_acquire);
      if (cur == seen) {
        for (int spin = 0; spin < 250000; ++spin) {
          cur = wave_gen.load(std::memory_order_acquire);
          if (cur != seen) break;
#if defined(__x86_64__) || defined(_M_X64)
          _mm_pause();
#endif
        }
      }
      if (cur == seen) {
        sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
        cur = wave_gen.load(std::memory_order_seq_cst);
        if (cur == seen && !stop.load(std::memory_order_acquire)) {
          std::unique_lock<std::mutex> lk(pool_mu);
          pool_cv.wait(lk, [&]() {
            return stop.load(std::memory_order_acquire) || wave_gen.load(std::memory_order_acquire) != seen;
          });
          cur = wave_gen.load(std::memory_order_acquire);
        }
        sleeping_workers.fetch_sub(1, std::memory_order_release);
      }
      if (stop.load(std::memory_order_acquire)) return;
      seen = cur;
      const int active = wave_active_threads;
      if (tid < active) {
        const int n_tasks = wave_n_tasks;
        const int begin = (n_tasks * tid) / active;
        const int end = (n_tasks * (tid + 1)) / active;
        if (begin < end) (*wave_range_fn)(begin, end);
        remaining_workers.fetch_sub(1, std::memory_order_release);
      }
    }
  }

  void parallel_for(int n_tasks, const std::function<void(int)> &task_fn) {
    if (n_tasks <= 0) return;
    if (n_threads <= 1 || n_tasks == 1) {
      for (int i = 0; i < n_tasks; ++i) task_fn(i);
      return;
    }
    std::function<void(int, int)> range_fn = [&](int b, int e) {
      for (int i = b; i < e; ++i) task_fn(i);
    };
    const int active = std::min(n_threads, std::max(1, n_tasks));
    wave_n_tasks = n_tasks;
    wave_active_threads = active;
    wave_range_fn = &range_fn;
    remaining_workers.store(active - 1, std::memory_order_release);
    wave_gen.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_workers.load(std::memory_order_seq_cst) > 0) {
      {
        std::lock_guard<std::mutex> lk(pool_mu);
      }
      pool_cv.notify_all();
    }
    const int begin0 = 0;
    const int end0 = n_tasks / active;
    if (begin0 < end0) range_fn(begin0, end0);
    while (remaining_workers.load(std::memory_order_acquire) > 0) {
#if defined(__x86_64__) || defined(_M_X64)
      _mm_pause();
#endif
    }
  }

  void async_loop() {
    while (true) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lk(async_mu);
        async_cv.wait(lk, [&]() { return async_stop || async_busy; });
        if (async_stop) return;
        task = std::move(async_task);
      }
      std::exception_ptr err;
      try {
        task();
      } catch (...) {
        err = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lk(async_mu);
        async_err = err;
        async_busy = false;
      }
      async_done_cv.notify_one();
    }
  }

  void wait_async() {
    std::exception_ptr err;
    {
      std::unique_lock<std::mutex> lk(async_mu);
      async_done_cv.wait(lk, [&]() { return !async_busy; });
      err = async_err;
      async_err = nullptr;
    }
    if (err) std::rethrow_exception(err);
  }

  void run_sync(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                const uint16_t *lat_in_bf16,
                const Hy41CpuExpertJob *jobs, int n_jobs,
                float *lat_out_f32, bool zero_out, int hadamard_block = 0) {
    if (total_rows <= 0 || moe_hidden <= 0 || moe_inter <= 0 || (moe_hidden % 128) != 0 || (moe_inter % 128) != 0) {
      throw std::invalid_argument("Hy41CpuMoePool: invalid dims (must be multiples of 128)");
    }
    if (zero_out) {
      std::memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
    }
    if (!jobs || n_jobs <= 0) return;

    // 1. Split all active jobs into chunks of <= 8 tokens (for register-tiled multi-row reuse)
    sub_jobs.clear();
    for (int j = 0; j < n_jobs; ++j) {
      const auto &jb = jobs[j];
      if (jb.n_tok <= 0) continue;
      for (int off = 0; off < jb.n_tok; off += 8) {
        SubJob sj;
        sj.gu_packed = jb.gu_packed;
        sj.gu_scale = jb.gu_scale_bf16;
        sj.dn_packed = jb.dn_packed;
        sj.dn_scale = jb.dn_scale_bf16;
        sj.gu_iq_raw = jb.gu_iq_raw;
        sj.dn_iq_raw = jb.dn_iq_raw;
        sj.gu_fmt = jb.gu_fmt;
        sj.dn_fmt = jb.dn_fmt;
        sj.k = std::min(8, jb.n_tok - off);
        for (int t = 0; t < sj.k; ++t) {
          if (jb.tok_pos[off + t] < 0 || jb.tok_pos[off + t] >= total_rows) {
            throw std::out_of_range("Hy41CpuMoePool: tok_pos out of range");
          }
          sj.tok_pos[t] = jb.tok_pos[off + t];
          sj.tok_w[t] = jb.tok_w[off + t];
        }
        sub_jobs.push_back(sj);
      }
    }
    const int n_sub = static_cast<int>(sub_jobs.size());
    if (n_sub == 0) return;

    const int h_half = moe_hidden / 2;
    const int i_half = moe_inter / 2;
    const int h_u32 = moe_hidden / 8;
    const int h_grp = moe_hidden / 128;
    const int i_u32 = moe_inter / 8;
    const int i_grp = moe_inter / 128;

    bool any_gu_int4 = false, any_gu_iq = false, any_dn_int4 = false, any_dn_iq = false;
    for (const auto &sj : sub_jobs) {
      if ((0u != sj.gu_fmt)) any_gu_iq = true; else any_gu_int4 = true;
      if ((0u != sj.dn_fmt)) any_dn_iq = true; else any_dn_int4 = true;
    }
    if ((any_gu_iq && (moe_hidden % 256) != 0) || (any_dn_iq && (moe_inter % 256) != 0)) {
      throw std::invalid_argument("Hy41CpuMoePool: IQ format requires dims multiples of 256");
    }
    const uint16_t *lat_in_use = lat_in_bf16;
    if (hadamard_block > 0) {
      kernels::validate_hadamard_block(hadamard_block, moe_hidden, "hy41 cpu_moe hidden");
      kernels::validate_hadamard_block(hadamard_block, moe_inter, "hy41 cpu_moe inter");
      lat_rot_buf.resize(static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden));
      kernels::hadamard_transform_bf16_host(lat_in_bf16, lat_rot_buf.data(), total_rows, moe_hidden, hadamard_block);
      lat_in_use = lat_rot_buf.data();
    }
    if (any_gu_int4) {
      x_even_buf.resize(static_cast<size_t>(total_rows) * static_cast<size_t>(h_half));
      x_odd_buf.resize(static_cast<size_t>(total_rows) * static_cast<size_t>(h_half));
      for (int r = 0; r < total_rows; ++r) {
        split_even_odd_bf16(lat_in_use + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden),
                            moe_hidden,
                            x_even_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(h_half),
                            x_odd_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(h_half));
      }
    }
    if (any_gu_iq) {
      x_f32_buf.resize(static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden));
      for (int r = 0; r < total_rows; ++r) {
        const uint16_t *src = lat_in_use + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);
        float *dst = x_f32_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);
        int c = 0;
#if defined(__AVX2__)
        for (; c + 8 <= moe_hidden; c += 8) {
          const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + c));
          const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
          _mm256_storeu_ps(dst + c, _mm256_castsi256_ps(u32));
        }
#endif
        for (; c < moe_hidden; ++c) dst[c] = bf16_bits_to_f32(src[c]);
      }
    }
    if (any_dn_int4) {
      act_even_buf.resize(static_cast<size_t>(n_sub) * 8u * static_cast<size_t>(i_half));
      act_odd_buf.resize(static_cast<size_t>(n_sub) * 8u * static_cast<size_t>(i_half));
    }
    if (any_dn_iq) {
      act_f32_buf.resize(static_cast<size_t>(n_sub) * 8u * static_cast<size_t>(moe_inter));
    }
    dn_part_buf.resize(static_cast<size_t>(n_sub) * 8u * static_cast<size_t>(moe_hidden));

    // 2. Stage A: gate_up + SwiGLU(limit) + BF16 rounding -> even/odd split activations
    // Tile size = 32 output rows (16 even/odd pairs -> zero false sharing!)
    const int tile_a = (n_sub <= 2 && !any_dn_int4 && (moe_inter % 16) == 0) ? 16 : 32;
    const int gu_tiles = (moe_inter + tile_a - 1) / tile_a;
    parallel_for(n_sub * gu_tiles, [&](int task_id) {
      const int sj_idx = task_id / gu_tiles;
      const int tile = task_id % gu_tiles;
      const int r0 = tile * tile_a;
      const int r1 = std::min(moe_inter, r0 + tile_a);
      const SubJob &sj = sub_jobs[static_cast<size_t>(sj_idx)];
      const int k = sj.k;

      const bool gu_iq = (0u != sj.gu_fmt);
      const bool dn_iq = (0u != sj.dn_fmt);
      const float *xe[8];
      const float *xo[8];
      const float *xf[8];
      for (int t = 0; t < k; ++t) {
        if (gu_iq) {
          xf[t] = x_f32_buf.data() + static_cast<size_t>(sj.tok_pos[t]) * static_cast<size_t>(moe_hidden);
        } else {
          const size_t off = static_cast<size_t>(sj.tok_pos[t]) * static_cast<size_t>(h_half);
          xe[t] = x_even_buf.data() + off;
          xo[t] = x_odd_buf.data() + off;
        }
      }

      float *ae_base = dn_iq ? nullptr : (act_even_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(i_half));
      float *ao_base = dn_iq ? nullptr : (act_odd_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(i_half));
      float *af_base = dn_iq ? (act_f32_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(moe_inter)) : nullptr;
      const size_t gu_iq_rb = gu_iq ? (static_cast<size_t>(moe_hidden / 256) * (sj.gu_fmt == 4 ? 110u : (sj.gu_fmt == 3 ? 82u : 66u))) : 0u;

      for (int i = r0; i < r1; ++i) {
        float g_out[8], u_out[8];
        if (gu_iq) {
          dot_iq_row_dyn(k, sj.gu_iq_raw + static_cast<size_t>(i) * gu_iq_rb, moe_hidden, sj.gu_fmt, xf, g_out);
          dot_iq_row_dyn(k, sj.gu_iq_raw + static_cast<size_t>(i + moe_inter) * gu_iq_rb, moe_hidden, sj.gu_fmt, xf, u_out);
        } else {
          const uint32_t *g_pk = sj.gu_packed + static_cast<size_t>(i) * static_cast<size_t>(h_u32);
          const uint32_t *u_pk = sj.gu_packed + static_cast<size_t>(i + moe_inter) * static_cast<size_t>(h_u32);
          const uint16_t *g_sc = sj.gu_scale + static_cast<size_t>(i) * static_cast<size_t>(h_grp);
          const uint16_t *u_sc = sj.gu_scale + static_cast<size_t>(i + moe_inter) * static_cast<size_t>(h_grp);
          dot_int4_g128_row_dyn(k, g_pk, g_sc, h_grp, xe, xo, g_out);
          dot_int4_g128_row_dyn(k, u_pk, u_sc, h_grp, xe, xo, u_out);
        }
        const int half_i = i >> 1;
        const bool is_odd = (i & 1) != 0;
        for (int t = 0; t < k; ++t) {
          const float a = bf16_bits_to_f32(f32_to_bf16_rne(hy41_swiglu(g_out[t], u_out[t], swiglu_limit)));
          if (dn_iq) {
            af_base[static_cast<size_t>(t) * static_cast<size_t>(moe_inter) + static_cast<size_t>(i)] = a;
          } else if (is_odd) {
            ao_base[static_cast<size_t>(t) * static_cast<size_t>(i_half) + static_cast<size_t>(half_i)] = a;
          } else {
            ae_base[static_cast<size_t>(t) * static_cast<size_t>(i_half) + static_cast<size_t>(half_i)] = a;
          }
        }
      }
    });

    if (hadamard_block > 0) {
      tmp_had_act.resize(static_cast<size_t>(moe_inter));
      auto &tmp_act = tmp_had_act;
      for (int sj_idx = 0; sj_idx < n_sub; ++sj_idx) {
        const SubJob &sj = sub_jobs[static_cast<size_t>(sj_idx)];
        const bool dn_iq = (0u != sj.dn_fmt);
        for (int t = 0; t < sj.k; ++t) {
          if (dn_iq) {
            float *af = act_f32_buf.data() + (static_cast<size_t>(sj_idx) * 8u + static_cast<size_t>(t)) * static_cast<size_t>(moe_inter);
            kernels::hadamard_transform_f32(af, af, 1, moe_inter, hadamard_block);
            for (int c = 0; c < moe_inter; ++c) af[c] = bf16_bits_to_f32(f32_to_bf16_rne(af[c]));
          } else {
            float *ae = act_even_buf.data() + (static_cast<size_t>(sj_idx) * 8u + static_cast<size_t>(t)) * static_cast<size_t>(i_half);
            float *ao = act_odd_buf.data() + (static_cast<size_t>(sj_idx) * 8u + static_cast<size_t>(t)) * static_cast<size_t>(i_half);
            for (int h = 0; h < i_half; ++h) { tmp_act[static_cast<size_t>(2 * h)] = ae[h]; tmp_act[static_cast<size_t>(2 * h + 1)] = ao[h]; }
            kernels::hadamard_transform_f32(tmp_act.data(), tmp_act.data(), 1, moe_inter, hadamard_block);
            for (int h = 0; h < i_half; ++h) {
              ae[h] = bf16_bits_to_f32(f32_to_bf16_rne(tmp_act[static_cast<size_t>(2 * h)]));
              ao[h] = bf16_bits_to_f32(f32_to_bf16_rne(tmp_act[static_cast<size_t>(2 * h + 1)]));
            }
          }
        }
      }
    }

    // 3. Stage B: down_proj * tok_w -> per-subjob partial buffers (100% deterministic!)
    const int tile_b = (n_sub <= 2 && (moe_hidden % 16) == 0) ? 16 : 32;
    const int dn_tiles = (moe_hidden + tile_b - 1) / tile_b;
    parallel_for(n_sub * dn_tiles, [&](int task_id) {
      const int sj_idx = task_id / dn_tiles;
      const int tile = task_id % dn_tiles;
      const int r0 = tile * tile_b;
      const int r1 = std::min(moe_hidden, r0 + tile_b);
      const SubJob &sj = sub_jobs[static_cast<size_t>(sj_idx)];
      const int k = sj.k;

      const bool dn_iq = (0u != sj.dn_fmt);
      const float *ae[8];
      const float *ao[8];
      const float *af[8];
      if (dn_iq) {
        const float *af_base = act_f32_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(moe_inter);
        for (int t = 0; t < k; ++t) af[t] = af_base + static_cast<size_t>(t) * static_cast<size_t>(moe_inter);
      } else {
        const float *ae_base = act_even_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(i_half);
        const float *ao_base = act_odd_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(i_half);
        for (int t = 0; t < k; ++t) {
          ae[t] = ae_base + static_cast<size_t>(t) * static_cast<size_t>(i_half);
          ao[t] = ao_base + static_cast<size_t>(t) * static_cast<size_t>(i_half);
        }
      }
      const size_t dn_iq_rb = dn_iq ? (static_cast<size_t>(moe_inter / 256) * (sj.dn_fmt == 4 ? 110u : (sj.dn_fmt == 3 ? 82u : 66u))) : 0u;
      float *p_base = dn_part_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(moe_hidden);

      for (int o = r0; o < r1; ++o) {
        float d_out[8];
        if (dn_iq) {
          dot_iq_row_dyn(k, sj.dn_iq_raw + static_cast<size_t>(o) * dn_iq_rb, moe_inter, sj.dn_fmt, af, d_out);
        } else {
          const uint32_t *d_pk = sj.dn_packed + static_cast<size_t>(o) * static_cast<size_t>(i_u32);
          const uint16_t *d_sc = sj.dn_scale + static_cast<size_t>(o) * static_cast<size_t>(i_grp);
          dot_int4_g128_row_dyn(k, d_pk, d_sc, i_grp, ae, ao, d_out);
        }
        for (int t = 0; t < k; ++t) {
          p_base[static_cast<size_t>(t) * static_cast<size_t>(moe_hidden) + static_cast<size_t>(o)] =
              d_out[t] * sj.tok_w[t];
        }
      }
    });

    // 4. Deterministic reduction into lat_out_f32 [total_rows, moe_hidden] (tiny: <= 8 * 1536 floats)
    for (int sj_idx = 0; sj_idx < n_sub; ++sj_idx) {
      const SubJob &sj = sub_jobs[static_cast<size_t>(sj_idx)];
      const float *p_base = dn_part_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(moe_hidden);
      for (int t = 0; t < sj.k; ++t) {
        float *dst = lat_out_f32 + static_cast<size_t>(sj.tok_pos[t]) * static_cast<size_t>(moe_hidden);
        const float *src = p_base + static_cast<size_t>(t) * static_cast<size_t>(moe_hidden);
        int o = 0;
#if defined(__AVX2__)
        for (; o + 8 <= moe_hidden; o += 8) {
          const __m256 a = _mm256_loadu_ps(dst + o);
          const __m256 b = _mm256_loadu_ps(src + o);
          _mm256_storeu_ps(dst + o, _mm256_add_ps(a, b));
        }
#endif
        for (; o < moe_hidden; ++o) dst[o] += src[o];
      }
    }
  }
};

Hy41CpuMoePool::Hy41CpuMoePool(int threads) {
  int nt = threads;
  if (nt <= 0) {
    if (const char *e = std::getenv("XEN_HY41_CPU_THREADS"); e && *e) {
      nt = std::atoi(e);
    }
  }
  if (nt <= 0) {
    const unsigned hw = std::thread::hardware_concurrency();
    // On EPYC 64C/128T, using physical core count (or up to 64 threads) saturates 8-ch DDR4 cleanly.
    nt = hw > 2 ? static_cast<int>(std::min<unsigned>(64u, std::max<unsigned>(1u, hw / 2u))) : 1;
  }
  n_threads_ = std::max(1, nt);
  impl_ = std::make_unique<Impl>(n_threads_);
}

Hy41CpuMoePool::~Hy41CpuMoePool() = default;

bool Hy41CpuMoePool::using_avx2() const {
#if defined(__AVX2__)
  return true;
#else
  return false;
#endif
}

void Hy41CpuMoePool::execute(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                             const uint16_t *lat_in_bf16,
                             const Hy41CpuExpertJob *jobs, int n_jobs,
                             float *lat_out_f32, bool zero_out, int hadamard_block) {
  impl_->wait_async();
  impl_->run_sync(total_rows, moe_hidden, moe_inter, swiglu_limit, lat_in_bf16, jobs, n_jobs, lat_out_f32, zero_out, hadamard_block);
}

void Hy41CpuMoePool::submit_async(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                                  const uint16_t *lat_in_bf16,
                                  const Hy41CpuExpertJob *jobs, int n_jobs,
                                  float *lat_out_f32, bool zero_out) {
  std::exception_ptr prev_err;
  {
    std::unique_lock<std::mutex> lk(impl_->async_mu);
    impl_->async_done_cv.wait(lk, [&]() { return !impl_->async_busy; });
    prev_err = impl_->async_err;
    impl_->async_err = nullptr;
    if (!prev_err) {
      impl_->async_busy = true;
      impl_->async_task = [this, total_rows, moe_hidden, moe_inter, swiglu_limit,
                           lat_in_bf16, jobs, n_jobs, lat_out_f32, zero_out]() {
        impl_->run_sync(total_rows, moe_hidden, moe_inter, swiglu_limit, lat_in_bf16, jobs, n_jobs, lat_out_f32, zero_out);
      };
    }
  }
  if (prev_err) std::rethrow_exception(prev_err);
  impl_->async_cv.notify_one();
}

void Hy41CpuMoePool::wait_async() { impl_->wait_async(); }

// ---------------------------------------------------------------------------
// Hy41HotRanker (HY41XRC1 / hy41.xrc / XEN_HOT_RANK)
// ---------------------------------------------------------------------------
Hy41HotRanker::Hy41HotRanker(int n_moe_layers, int n_experts)
    : n_layers_(n_moe_layers),
      n_experts_(n_experts),
      counts_(static_cast<size_t>(std::max(0, n_moe_layers)) * static_cast<size_t>(std::max(0, n_experts)), 0ull) {}

void Hy41HotRanker::record(int moe_layer, const int32_t *topk_ids, int count_n) {
  if (moe_layer < 0 || moe_layer >= n_layers_ || !topk_ids || count_n <= 0) return;
  const size_t base = static_cast<size_t>(moe_layer) * static_cast<size_t>(n_experts_);
  for (int i = 0; i < count_n; ++i) {
    const int e = topk_ids[i];
    if (e >= 0 && e < n_experts_) counts_[base + static_cast<size_t>(e)] += 1ull;
  }
}

uint64_t Hy41HotRanker::count(int moe_layer, int expert_id) const {
  if (moe_layer < 0 || moe_layer >= n_layers_ || expert_id < 0 || expert_id >= n_experts_) return 0ull;
  return counts_[static_cast<size_t>(moe_layer) * static_cast<size_t>(n_experts_) + static_cast<size_t>(expert_id)];
}

uint64_t Hy41HotRanker::layer_total(int moe_layer) const {
  if (moe_layer < 0 || moe_layer >= n_layers_) return 0ull;
  const size_t base = static_cast<size_t>(moe_layer) * static_cast<size_t>(n_experts_);
  uint64_t s = 0;
  for (int e = 0; e < n_experts_; ++e) s += counts_[base + static_cast<size_t>(e)];
  return s;
}

Hy41HotPlacement Hy41HotRanker::build_placement(int moe_layer, int e_begin, int e_local, int hot_experts) const {
  Hy41HotPlacement p;
  p.e_begin = e_begin;
  p.e_local = std::max(0, e_local);
  p.hot_experts = std::clamp(hot_experts, 0, p.e_local);
  p.slot_to_global.resize(static_cast<size_t>(p.e_local));
  for (int i = 0; i < p.e_local; ++i) p.slot_to_global[static_cast<size_t>(i)] = e_begin + i;

  if (moe_layer >= 0 && moe_layer < n_layers_) {
    std::stable_sort(p.slot_to_global.begin(), p.slot_to_global.end(), [&](int32_t a, int32_t b) {
      const uint64_t ca = count(moe_layer, a);
      const uint64_t cb = count(moe_layer, b);
      if (ca != cb) return ca > cb;
      return a < b;
    });
  }

  p.local_global_to_slot.assign(static_cast<size_t>(p.e_local), -1);
  for (int slot = 0; slot < p.e_local; ++slot) {
    const int loc = p.slot_to_global[static_cast<size_t>(slot)] - e_begin;
    if (loc >= 0 && loc < p.e_local) p.local_global_to_slot[static_cast<size_t>(loc)] = slot;
  }
  return p;
}

double Hy41HotRanker::hot_hit_rate(int moe_layer, const Hy41HotPlacement &placement) const {
  if (moe_layer < 0 || moe_layer >= n_layers_ || placement.e_local <= 0) return 0.0;
  uint64_t total = 0, hot = 0;
  for (int slot = 0; slot < placement.e_local; ++slot) {
    const uint64_t c = count(moe_layer, placement.slot_to_global[static_cast<size_t>(slot)]);
    total += c;
    if (slot < placement.hot_experts) hot += c;
  }
  return total > 0 ? static_cast<double>(hot) / static_cast<double>(total) : 0.0;
}

namespace {
struct XrcHeader {
  uint32_t magic;
  uint32_t arch_tag;
  uint32_t n_layers;
  uint32_t n_experts;
  uint64_t checksum_fnv1a;
};
static_assert(sizeof(XrcHeader) == 24, "XrcHeader must be 24 bytes packed");
}  // namespace

bool Hy41HotRanker::save(const std::string &path, std::string *err) const {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    if (err) *err = "failed to open for write: " + path;
    return false;
  }
  XrcHeader hdr{kMagic, kArchTag, static_cast<uint32_t>(n_layers_), static_cast<uint32_t>(n_experts_),
                fnv1a_64(counts_.data(), counts_.size() * sizeof(uint64_t))};
  out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
  out.write(reinterpret_cast<const char *>(counts_.data()), static_cast<std::streamsize>(counts_.size() * sizeof(uint64_t)));
  if (!out.good()) {
    if (err) *err = "write failed: " + path;
    return false;
  }
  return true;
}

bool Hy41HotRanker::load(const std::string &path, std::string *err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (err) *err = "failed to open for read: " + path;
    return false;
  }
  XrcHeader hdr{};
  in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
  if (!in.good() || hdr.magic != kMagic || hdr.arch_tag != kArchTag) {
    if (err) *err = "invalid HY41XRC1 header: " + path;
    return false;
  }
  if (static_cast<int>(hdr.n_layers) != n_layers_ || static_cast<int>(hdr.n_experts) != n_experts_) {
    if (err) *err = "HY41XRC1 dimension mismatch";
    return false;
  }
  std::vector<uint64_t> tmp(counts_.size());
  in.read(reinterpret_cast<char *>(tmp.data()), static_cast<std::streamsize>(tmp.size() * sizeof(uint64_t)));
  if (!in.good()) {
    if (err) *err = "truncated HY41XRC1 payload: " + path;
    return false;
  }
  if (fnv1a_64(tmp.data(), tmp.size() * sizeof(uint64_t)) != hdr.checksum_fnv1a) {
    if (err) *err = "HY41XRC1 checksum mismatch: " + path;
    return false;
  }
  counts_.swap(tmp);
  return true;
}

std::string Hy41HotRanker::resolve_path(const std::string &model_dir) {
  if (const char *env = std::getenv("XEN_HOT_RANK"); env && *env) return std::string(env);
  if (!model_dir.empty()) {
    std::error_code ec;
    const std::filesystem::path cand = std::filesystem::path(model_dir) / "hy41.xrc";
    if (std::filesystem::is_regular_file(cand, ec)) return cand.string();
  }
  return {};
}

}  // namespace xenithium::arch::hy41
