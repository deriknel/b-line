// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"
#include "xenithium/arch/hy41/cold_fastpath.hpp"
#include "xenithium/kernels/hadamard.hpp"
#include "../nemochonk/iq_grids.hpp"

#include <algorithm>
#include <chrono>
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

inline float fp16_bits_to_f32_fast(uint16_t h) {
#if defined(__F16C__)
  return _cvtsh_ss(h);
#else
  return xenithium::nemochonk::iq::fp16_to_f32(h);
#endif
}

inline float hy41_swiglu(float g, float u, float limit) {
  if (g > limit) g = limit;
  if (u > limit) u = limit;
  if (u < -limit) u = -limit;
  const float sig = 1.0f / (1.0f + std::exp(-g));
  return (g * sig) * u;
}

inline void split_even_odd_bf16(const uint16_t *src_bf16, int k, float *even_out, float *odd_out) {
  const int half = k / 2;
  for (int i = 0; i < half; ++i) {
    even_out[i] = bf16_bits_to_f32(src_bf16[2 * i + 0]);
    odd_out[i] = bf16_bits_to_f32(src_bf16[2 * i + 1]);
  }
}

inline uint16_t cpu_read_u16_le(const uint8_t *p) {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint32_t cpu_read_u32_le(const uint8_t *p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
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

// Zero-spill multi-row (K = 1..4) INT4-g128 dot product (total[K] + grp[K] <= 8 YMM, 0 stack spills!)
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
    const int x_base = g * 64;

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

#if defined(__AVX2__)
// L1D-resident precomputed Q8 (15 KiB) & exact FP32 IQ tables
struct IqAvx2Tables {
  alignas(64) uint64_t grid_xxs_u8[256];   // 2 KiB
  alignas(64) uint64_t grid_2s_u8[1024];   // 8 KiB
  alignas(64) uint32_t grid_3s_u8[512];    // 2 KiB
  alignas(64) uint64_t sign7_i8[128];      // 1 KiB (+1 / -1 per byte)
  alignas(64) uint64_t sign8_i8[256];      // 2 KiB (+1 / -1 per byte)

  alignas(32) uint32_t sign_mask[256][8];
  alignas(32) uint32_t sign7_mask[128][8];
  alignas(32) float iq2xxs_f32[256][8];
  alignas(32) float iq2s_f32[1024][8];
  alignas(32) float iq3s_f32[512][4];
  alignas(32) uint64_t grid_1s_i8[2048];      // 16 KB L1D: 8x signed int8 in {-1, 0, +1} (exact for vpsignb!)
  alignas(32) uint64_t iq1m_delta4_i8[16][4]; // 512 B L1D: 4-bit delta mask -> 32x int8 (+1/-1 per octet)
  alignas(32) float iq1s_f32[2048][8];        // 64 KB L2: exact FP32 grid values in {-1.f, 0.f, +1.f}

  IqAvx2Tables() {
    for (int s = 0; s < 256; ++s) {
      uint64_t v = 0;
      for (int b = 0; b < 8; ++b) {
        const bool neg = ((s >> b) & 1) != 0;
        sign_mask[s][b] = neg ? 0x80000000u : 0u;
        v |= static_cast<uint64_t>(neg ? 0xFFu : 0x01u) << (8 * b);
      }
      sign8_i8[s] = v;
    }
    for (int s7 = 0; s7 < 128; ++s7) {
      const uint8_t sg = xenithium::nemochonk::iq::kSignsIq2xs[s7];
      sign7_i8[s7] = sign8_i8[sg];
      for (int b = 0; b < 8; ++b) sign7_mask[s7][b] = ((sg >> b) & 1) ? 0x80000000u : 0u;
    }
    for (int i = 0; i < 256; ++i) {
      const uint64_t g = xenithium::nemochonk::iq::kIq2xxsGrid[i];
      grid_xxs_u8[i] = g;
      for (int j = 0; j < 8; ++j) iq2xxs_f32[i][j] = static_cast<float>((g >> (8 * j)) & 0xFFu);
    }
    for (int i = 0; i < 1024; ++i) {
      const uint64_t g = xenithium::nemochonk::iq::kIq2sGrid[i];
      grid_2s_u8[i] = g;
      for (int j = 0; j < 8; ++j) iq2s_f32[i][j] = static_cast<float>((g >> (8 * j)) & 0xFFu);
    }
    for (int i = 0; i < 512; ++i) {
      const uint32_t g = xenithium::nemochonk::iq::kIq3sGrid[i];
      grid_3s_u8[i] = g;
      for (int j = 0; j < 4; ++j) iq3s_f32[i][j] = static_cast<float>((g >> (8 * j)) & 0xFFu);
    }
    for (int i = 0; i < 2048; ++i) {
      const uint64_t g = xenithium::nemochonk::iq::kIq1sGrid[i];
      grid_1s_i8[i] = g;
      for (int j = 0; j < 8; ++j) {
        iq1s_f32[i][j] = static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 0xFFu));
      }
    }
    for (int m = 0; m < 16; ++m) {
      for (int l = 0; l < 4; ++l) {
        iq1m_delta4_i8[m][l] = ((m >> l) & 1) ? 0xFFFFFFFFFFFFFFFFull : 0x0101010101010101ull;
      }
    }
  }
};

inline const IqAvx2Tables &iq_avx2_tables() {
  static const IqAvx2Tables tbl;
  return tbl;
}

// Pure-XMM 4 x u64 gather -> YMM (zero GPR->XMM crossing penalty!)
inline __m256i load4_u64_xmm(const uint64_t *tbl, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
  const __m128i lo = _mm_unpacklo_epi64(
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(tbl + i0)),
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(tbl + i1)));
  const __m128i hi = _mm_unpacklo_epi64(
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(tbl + i2)),
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(tbl + i3)));
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// Symmetric int8 quantization strictly clamped to [-127, +127] (never -128 -> safe for vpsignb!)
template <int BlockSize>
inline void quant_f32_to_q8_avx2(const float *src, int cols, int8_t *dst, float *scales) {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256i v_max127 = _mm256_set1_epi32(127);
  const __m256i v_min127 = _mm256_set1_epi32(-127);
  const int nblk = cols / BlockSize;
  for (int b = 0; b < nblk; ++b) {
    const float *x = src + static_cast<size_t>(b) * BlockSize;
    int8_t *q = dst + static_cast<size_t>(b) * BlockSize;
    __m256 vmax = _mm256_setzero_ps();
    for (int i = 0; i < BlockSize; i += 8) {
      vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(x + i), abs_mask));
    }
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    const float mx = _mm_cvtss_f32(m128);
    scales[b] = mx * (1.0f / 127.0f);
    const __m256 vinv = _mm256_set1_ps((mx > 0.0f) ? (127.0f / mx) : 0.0f);
    for (int i = 0; i < BlockSize; i += 32) {
      __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 0), vinv));
      __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vinv));
      __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 16), vinv));
      __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 24), vinv));
      i0 = _mm256_max_epi32(_mm256_min_epi32(i0, v_max127), v_min127);
      i1 = _mm256_max_epi32(_mm256_min_epi32(i1, v_max127), v_min127);
      i2 = _mm256_max_epi32(_mm256_min_epi32(i2, v_max127), v_min127);
      i3 = _mm256_max_epi32(_mm256_min_epi32(i3, v_max127), v_min127);
      const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
      const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
      const __m256i p8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(q + i), p8);
    }
  }
}

// Fast zero-spill Q8_256 / Q8_32 vpmaddubsw + vpmaddwd AVX2 dot product for IQ2_XXS / IQ2_S / IQ3_S (K = 1..4).
// Overflow proof:
//   max(|grid|) = 43 (IQ2_XXS/IQ2_S) or 15 (IQ3_S), max(|qx|) = 127 (clamped, never -128).
//   maddubs_epi16 pair max = 2 * 43 * 127 = 10,922 <= 32,767 (3x headroom, 0 saturation!).
//   madd_epi16 * sc(<=31) across 8 sub-blocks max = 8 * 2 * 10,922 * 31 = 5.42e6 << 2.14e9 (0 int32 overflow!).
// Bit-exact self-consistency: output for token r is bit-identical across K = 1, 2, 3, 4 (M=1 == M=8 verify!).
template <int K, bool Per32>
inline void dot_iq_q8_row_avx2(const uint8_t *src_row, int cols, uint8_t fmt,
                               const int8_t *const *qx, const float *const *xsc,
                               float out[K]) {
  const auto &tbl = iq_avx2_tables();
  const int nb = cols / 256;
  __m256 tot[K];
  for (int t = 0; t < K; ++t) tot[t] = _mm256_setzero_ps();

  if (fmt == uint8_t{1}) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 66u;
      const float d8 = fp16_bits_to_f32_fast(cpu_read_u16_le(blk)) * 0.125f;
      __m256i sum_sb[K];
      if constexpr (!Per32) {
        for (int t = 0; t < K; ++t) sum_sb[t] = _mm256_setzero_si256();
      }
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t *q = blk + 2 + 8 * ib;
        const uint32_t a1 = cpu_read_u32_le(q + 4);
        const __m256i mag = load4_u64_xmm(tbl.grid_xxs_u8, q[0], q[1], q[2], q[3]);
        const __m256i sgn = load4_u64_xmm(tbl.sign7_i8, a1 & 127u, (a1 >> 7) & 127u, (a1 >> 14) & 127u, (a1 >> 21) & 127u);
        const __m256i sc_i = _mm256_set1_epi16(static_cast<int16_t>(2u * (a1 >> 28) + 1u));
        const int blk_idx = b * 8 + ib;
        const int off = blk_idx * 32;
        for (int t = 0; t < K; ++t) {
          const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qx[t] + off));
          const __m256i p16 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(xv, sgn));
          const __m256i p32 = _mm256_madd_epi16(p16, sc_i);
          if constexpr (Per32) {
            tot[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d8 * xsc[t][blk_idx]), tot[t]);
          } else {
            sum_sb[t] = _mm256_add_epi32(sum_sb[t], p32);
          }
        }
      }
      if constexpr (!Per32) {
        for (int t = 0; t < K; ++t) {
          tot[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum_sb[t]), _mm256_set1_ps(d8 * xsc[t][b]), tot[t]);
        }
      }
    }
  } else if (fmt == uint8_t{2}) {
    // IQ1_S (50 B / 256): w = d * (2*ls + 1) * (g + delta) = (d/8) * (2*ls + 1) * (8*g +- 1).
    // vpsignb(xv, g_i8) computes exact g*xv in 1 cycle! Zero overflow: max = 8*2*(2032+254)*15 = 548,640 << 2.14e9.
    const __m256i v_8 = _mm256_set1_epi8(8);
    const __m256i v_1 = _mm256_set1_epi8(1);
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 50u;
      const float d8 = fp16_bits_to_f32_fast(cpu_read_u16_le(blk)) * 0.125f;
      const uint8_t *qs = blk + 2;
      const uint8_t *qh_ptr = blk + 34;
      __m256i sum_sb[K];
      if constexpr (!Per32) {
        for (int t = 0; t < K; ++t) sum_sb[t] = _mm256_setzero_si256();
      }
      for (int ib = 0; ib < 8; ++ib) {
        const uint32_t qh = cpu_read_u16_le(qh_ptr + 2 * ib);
        const __m256i sc_i = _mm256_set1_epi16(static_cast<int16_t>(2u * ((qh >> 12) & 7u) + 1u));
        const bool neg_delta = (qh & 0x8000u) != 0u;
        const uint8_t *qs_ib = qs + 4 * ib;
        const uint32_t i0 = static_cast<uint32_t>(qs_ib[0]) | ((qh & 7u) << 8);
        const uint32_t i1 = static_cast<uint32_t>(qs_ib[1]) | (((qh >> 3) & 7u) << 8);
        const uint32_t i2 = static_cast<uint32_t>(qs_ib[2]) | (((qh >> 6) & 7u) << 8);
        const uint32_t i3 = static_cast<uint32_t>(qs_ib[3]) | (((qh >> 9) & 7u) << 8);
        const __m256i g_i8 = load4_u64_xmm(tbl.grid_1s_i8, i0, i1, i2, i3);
        const int blk_idx = b * 8 + ib;
        const int off = blk_idx * 32;
        for (int t = 0; t < K; ++t) {
          const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qx[t] + off));
          const __m256i p16 = _mm256_maddubs_epi16(v_8, _mm256_sign_epi8(xv, g_i8));
          const __m256i d16 = _mm256_maddubs_epi16(v_1, xv);
          const __m256i c16 = neg_delta ? _mm256_sub_epi16(p16, d16) : _mm256_add_epi16(p16, d16);
          const __m256i p32 = _mm256_madd_epi16(c16, sc_i);
          if constexpr (Per32) {
            tot[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d8 * xsc[t][blk_idx]), tot[t]);
          } else {
            sum_sb[t] = _mm256_add_epi32(sum_sb[t], p32);
          }
        }
      }
      if constexpr (!Per32) {
        for (int t = 0; t < K; ++t) {
          tot[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum_sb[t]), _mm256_set1_ps(d8 * xsc[t][b]), tot[t]);
        }
      }
    }
  } else if (fmt == uint8_t{5}) {
    // IQ1_M (56 B / 256): qs[32] @0, qh[16] @32, scales[8] @48 (fp16 d packed in top nibbles of 4 u16).
    const __m256i v_8 = _mm256_set1_epi8(8);
    const __m256i v_1 = _mm256_set1_epi8(1);
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 56u;
      const uint16_t s0 = cpu_read_u16_le(blk + 48);
      const uint16_t s1 = cpu_read_u16_le(blk + 50);
      const uint16_t s2 = cpu_read_u16_le(blk + 52);
      const uint16_t s3 = cpu_read_u16_le(blk + 54);
      const uint16_t dbits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
      const float d8 = fp16_bits_to_f32_fast(dbits) * 0.125f;
      __m256i sum_sb[K];
      if constexpr (!Per32) {
        for (int t = 0; t < K; ++t) sum_sb[t] = _mm256_setzero_si256();
      }
      for (int ib = 0; ib < 8; ++ib) {
        const uint16_t sc = cpu_read_u16_le(blk + 48 + 2 * (ib >> 1));
        const int16_t sc0 = static_cast<int16_t>(2u * ((sc >> (6 * (ib & 1) + 0)) & 7u) + 1u);
        const int16_t sc1 = static_cast<int16_t>(2u * ((sc >> (6 * (ib & 1) + 3)) & 7u) + 1u);
        const __m256i sc_i = _mm256_set_m128i(_mm_set1_epi16(sc1), _mm_set1_epi16(sc0));
        const uint8_t *qs_ib = blk + 4 * ib;
        const uint8_t qh0 = blk[32 + 2 * ib + 0];
        const uint8_t qh1 = blk[32 + 2 * ib + 1];
        const uint32_t i0 = static_cast<uint32_t>(qs_ib[0]) | ((static_cast<uint32_t>(qh0) << 8) & 0x700u);
        const uint32_t i1 = static_cast<uint32_t>(qs_ib[1]) | ((static_cast<uint32_t>(qh0) << 4) & 0x700u);
        const uint32_t i2 = static_cast<uint32_t>(qs_ib[2]) | ((static_cast<uint32_t>(qh1) << 8) & 0x700u);
        const uint32_t i3 = static_cast<uint32_t>(qs_ib[3]) | ((static_cast<uint32_t>(qh1) << 4) & 0x700u);
        const uint32_t dmask = ((qh0 >> 3) & 1u) | (((qh0 >> 7) & 1u) << 1) |
                               (((qh1 >> 3) & 1u) << 2) | (((qh1 >> 7) & 1u) << 3);
        const __m256i g_i8 = load4_u64_xmm(tbl.grid_1s_i8, i0, i1, i2, i3);
        const __m256i d_i8 = _mm256_load_si256(reinterpret_cast<const __m256i *>(tbl.iq1m_delta4_i8[dmask]));
        const int blk_idx = b * 8 + ib;
        const int off = blk_idx * 32;
        for (int t = 0; t < K; ++t) {
          const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qx[t] + off));
          const __m256i p16 = _mm256_maddubs_epi16(v_8, _mm256_sign_epi8(xv, g_i8));
          const __m256i d16 = _mm256_maddubs_epi16(v_1, _mm256_sign_epi8(xv, d_i8));
          const __m256i c16 = _mm256_add_epi16(p16, d16);
          const __m256i p32 = _mm256_madd_epi16(c16, sc_i);
          if constexpr (Per32) {
            tot[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d8 * xsc[t][blk_idx]), tot[t]);
          } else {
            sum_sb[t] = _mm256_add_epi32(sum_sb[t], p32);
          }
        }
      }
      if constexpr (!Per32) {
        for (int t = 0; t < K; ++t) {
          tot[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum_sb[t]), _mm256_set1_ps(d8 * xsc[t][b]), tot[t]);
        }
      }
    }
  } else if (fmt == uint8_t{3}) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 82u;
      const float d8 = fp16_bits_to_f32_fast(cpu_read_u16_le(blk)) * 0.125f;
      const uint8_t *qs = blk + 2;
      const uint8_t *signs = blk + 34;
      const uint8_t *qh = blk + 66;
      const uint8_t *scales = blk + 74;
      __m256i sum_sb[K];
      if constexpr (!Per32) {
        for (int t = 0; t < K; ++t) sum_sb[t] = _mm256_setzero_si256();
      }
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc = scales[ib];
        const int16_t sc0 = static_cast<int16_t>(2u * (sc & 0xFu) + 1u);
        const int16_t sc1 = static_cast<int16_t>(2u * (sc >> 4) + 1u);
        const __m256i sc_i = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_set1_epi16(sc0)), _mm_set1_epi16(sc1), 1);
        const uint32_t qhb = qh[ib];
        const uint8_t *qs_ib = qs + ib * 4;
        const uint8_t *sg_ib = signs + ib * 4;
        const uint32_t g0 = static_cast<uint32_t>(qs_ib[0]) | ((qhb << 8) & 0x300u);
        const uint32_t g1 = static_cast<uint32_t>(qs_ib[1]) | ((qhb << 6) & 0x300u);
        const uint32_t g2 = static_cast<uint32_t>(qs_ib[2]) | ((qhb << 4) & 0x300u);
        const uint32_t g3 = static_cast<uint32_t>(qs_ib[3]) | ((qhb << 2) & 0x300u);
        const __m256i mag = load4_u64_xmm(tbl.grid_2s_u8, g0, g1, g2, g3);
        const __m256i sgn = load4_u64_xmm(tbl.sign8_i8, sg_ib[0], sg_ib[1], sg_ib[2], sg_ib[3]);
        const int blk_idx = b * 8 + ib;
        const int off = blk_idx * 32;
        for (int t = 0; t < K; ++t) {
          const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qx[t] + off));
          const __m256i p16 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(xv, sgn));
          const __m256i p32 = _mm256_madd_epi16(p16, sc_i);
          if constexpr (Per32) {
            tot[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d8 * xsc[t][blk_idx]), tot[t]);
          } else {
            sum_sb[t] = _mm256_add_epi32(sum_sb[t], p32);
          }
        }
      }
      if constexpr (!Per32) {
        for (int t = 0; t < K; ++t) {
          tot[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum_sb[t]), _mm256_set1_ps(d8 * xsc[t][b]), tot[t]);
        }
      }
    }
  } else {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 110u;
      const float d = fp16_bits_to_f32_fast(cpu_read_u16_le(blk));
      const uint8_t *qs = blk + 2;
      const uint8_t *qh = blk + 66;
      const uint8_t *signs = blk + 74;
      const uint8_t *scales = blk + 106;
      __m256i sum_sb[K];
      if constexpr (!Per32) {
        for (int t = 0; t < K; ++t) sum_sb[t] = _mm256_setzero_si256();
      }
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc_byte = scales[ib >> 1];
        const uint8_t sc_nib = (ib & 1) ? static_cast<uint8_t>(sc_byte >> 4) : static_cast<uint8_t>(sc_byte & 0xFu);
        const __m256i sc_i = _mm256_set1_epi16(static_cast<int16_t>(1u + 2u * sc_nib));
        const uint32_t qhb = qh[ib];
        const uint8_t *qs_ib = qs + ib * 8;
        const uint8_t *sg_ib = signs + ib * 4;
        const uint32_t i0a = static_cast<uint32_t>(qs_ib[0]) | ((qhb << 8) & 256u);
        const uint32_t i0b = static_cast<uint32_t>(qs_ib[1]) | ((qhb << 7) & 256u);
        const uint32_t i1a = static_cast<uint32_t>(qs_ib[2]) | ((qhb << 6) & 256u);
        const uint32_t i1b = static_cast<uint32_t>(qs_ib[3]) | ((qhb << 5) & 256u);
        const uint32_t i2a = static_cast<uint32_t>(qs_ib[4]) | ((qhb << 4) & 256u);
        const uint32_t i2b = static_cast<uint32_t>(qs_ib[5]) | ((qhb << 3) & 256u);
        const uint32_t i3a = static_cast<uint32_t>(qs_ib[6]) | ((qhb << 2) & 256u);
        const uint32_t i3b = static_cast<uint32_t>(qs_ib[7]) | ((qhb << 1) & 256u);
        const __m256i mag = _mm256_setr_epi32(
            static_cast<int32_t>(tbl.grid_3s_u8[i0a]), static_cast<int32_t>(tbl.grid_3s_u8[i0b]),
            static_cast<int32_t>(tbl.grid_3s_u8[i1a]), static_cast<int32_t>(tbl.grid_3s_u8[i1b]),
            static_cast<int32_t>(tbl.grid_3s_u8[i2a]), static_cast<int32_t>(tbl.grid_3s_u8[i2b]),
            static_cast<int32_t>(tbl.grid_3s_u8[i3a]), static_cast<int32_t>(tbl.grid_3s_u8[i3b]));
        const __m256i sgn = load4_u64_xmm(tbl.sign8_i8, sg_ib[0], sg_ib[1], sg_ib[2], sg_ib[3]);
        const int blk_idx = b * 8 + ib;
        const int off = blk_idx * 32;
        for (int t = 0; t < K; ++t) {
          const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qx[t] + off));
          const __m256i p16 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(xv, sgn));
          const __m256i p32 = _mm256_madd_epi16(p16, sc_i);
          if constexpr (Per32) {
            tot[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d * xsc[t][blk_idx]), tot[t]);
          } else {
            sum_sb[t] = _mm256_add_epi32(sum_sb[t], p32);
          }
        }
      }
      if constexpr (!Per32) {
        for (int t = 0; t < K; ++t) {
          tot[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum_sb[t]), _mm256_set1_ps(d * xsc[t][b]), tot[t]);
        }
      }
    }
  }
  for (int t = 0; t < K; ++t) out[t] = hsum256_ps(tot[t]);
}

// Exact FP32 AVX2 dot product for IQ2_XXS / IQ2_S / IQ3_S (K = 1..4, zero YMM spills!).
template <int K>
inline void dot_iq_row_avx2(const uint8_t *src_row, int cols, uint8_t fmt,
                            const float *const *x_f32, float out[K]) {
  const auto &tbl = iq_avx2_tables();
  const int nb = cols / 256;
  __m256 total[K];
  for (int t = 0; t < K; ++t) total[t] = _mm256_setzero_ps();

  if (fmt == uint8_t{1}) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 66u;
      const float d = fp16_bits_to_f32_fast(cpu_read_u16_le(blk));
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
  } else if (fmt == uint8_t{2}) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 50u;
      const float d = fp16_bits_to_f32_fast(cpu_read_u16_le(blk));
      const uint8_t *qs = blk + 2;
      const uint8_t *qh_ptr = blk + 34;
      for (int ib = 0; ib < 8; ++ib) {
        const uint32_t qh = cpu_read_u16_le(qh_ptr + 2 * ib);
        const __m256 dl = _mm256_set1_ps(d * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u));
        const __m256 vdelta = _mm256_set1_ps((qh & 0x8000u) ? -0.125f : 0.125f);
        __m256 sub[K];
        for (int t = 0; t < K; ++t) sub[t] = _mm256_setzero_ps();
        const uint8_t *qs_ib = qs + 4 * ib;
        const int base = b * 256 + ib * 32;
        for (int l = 0; l < 4; ++l) {
          const uint32_t idx = static_cast<uint32_t>(qs_ib[l]) | (((qh >> (3 * l)) & 7u) << 8);
          const __m256 w = _mm256_add_ps(_mm256_load_ps(tbl.iq1s_f32[idx]), vdelta);
          const int off = base + l * 8;
          for (int t = 0; t < K; ++t) {
            sub[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_f32[t] + off), sub[t]);
          }
        }
        for (int t = 0; t < K; ++t) total[t] = _mm256_fmadd_ps(sub[t], dl, total[t]);
      }
    }
  } else if (fmt == uint8_t{5}) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 56u;
      const uint16_t s0 = cpu_read_u16_le(blk + 48);
      const uint16_t s1 = cpu_read_u16_le(blk + 50);
      const uint16_t s2 = cpu_read_u16_le(blk + 52);
      const uint16_t s3 = cpu_read_u16_le(blk + 54);
      const uint16_t dbits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
      const float d = fp16_bits_to_f32_fast(dbits);
      for (int ib = 0; ib < 8; ++ib) {
        const uint16_t sc = cpu_read_u16_le(blk + 48 + 2 * (ib >> 1));
        const __m256 dl0 = _mm256_set1_ps(d * static_cast<float>(2u * ((sc >> (6 * (ib & 1) + 0)) & 7u) + 1u));
        const __m256 dl1 = _mm256_set1_ps(d * static_cast<float>(2u * ((sc >> (6 * (ib & 1) + 3)) & 7u) + 1u));
        const uint8_t *qs_ib = blk + 4 * ib;
        const uint8_t qh0 = blk[32 + 2 * ib + 0];
        const uint8_t qh1 = blk[32 + 2 * ib + 1];
        const uint32_t idx[4] = {
            static_cast<uint32_t>(qs_ib[0]) | ((static_cast<uint32_t>(qh0) << 8) & 0x700u),
            static_cast<uint32_t>(qs_ib[1]) | ((static_cast<uint32_t>(qh0) << 4) & 0x700u),
            static_cast<uint32_t>(qs_ib[2]) | ((static_cast<uint32_t>(qh1) << 8) & 0x700u),
            static_cast<uint32_t>(qs_ib[3]) | ((static_cast<uint32_t>(qh1) << 4) & 0x700u),
        };
        const float dlt[4] = {
            (qh0 & 0x08u) ? -0.125f : 0.125f, (qh0 & 0x80u) ? -0.125f : 0.125f,
            (qh1 & 0x08u) ? -0.125f : 0.125f, (qh1 & 0x80u) ? -0.125f : 0.125f,
        };
        const int base = b * 256 + ib * 32;
        __m256 sub0[K], sub1[K];
        for (int t = 0; t < K; ++t) { sub0[t] = _mm256_setzero_ps(); sub1[t] = _mm256_setzero_ps(); }
        for (int l = 0; l < 2; ++l) {
          const __m256 w = _mm256_add_ps(_mm256_load_ps(tbl.iq1s_f32[idx[l]]), _mm256_set1_ps(dlt[l]));
          for (int t = 0; t < K; ++t) sub0[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_f32[t] + base + l * 8), sub0[t]);
        }
        for (int l = 2; l < 4; ++l) {
          const __m256 w = _mm256_add_ps(_mm256_load_ps(tbl.iq1s_f32[idx[l]]), _mm256_set1_ps(dlt[l]));
          for (int t = 0; t < K; ++t) sub1[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_f32[t] + base + l * 8), sub1[t]);
        }
        for (int t = 0; t < K; ++t) {
          total[t] = _mm256_fmadd_ps(sub0[t], dl0, total[t]);
          total[t] = _mm256_fmadd_ps(sub1[t], dl1, total[t]);
        }
      }
    }
  } else if (fmt == uint8_t{3}) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 82u;
      const float d = fp16_bits_to_f32_fast(cpu_read_u16_le(blk));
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
        for (int half = 0; half < 2; ++half) {
          __m256 sub[K];
          for (int t = 0; t < K; ++t) sub[t] = _mm256_setzero_ps();
          for (int j = 0; j < 2; ++j) {
            const int l = half * 2 + j;
            const int gidx = static_cast<int>(qs_ib[l]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 0x300);
            const __m256 mag = _mm256_load_ps(tbl.iq2s_f32[gidx]);
            const __m256 sm = _mm256_castsi256_ps(
                _mm256_load_si256(reinterpret_cast<const __m256i *>(tbl.sign_mask[sg_ib[l]])));
            const __m256 w = _mm256_xor_ps(mag, sm);
            const int off = base + l * 8;
            for (int t = 0; t < K; ++t) sub[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_f32[t] + off), sub[t]);
          }
          const __m256 db = (half == 0) ? db0 : db1;
          for (int t = 0; t < K; ++t) total[t] = _mm256_fmadd_ps(sub[t], db, total[t]);
        }
      }
    }
  } else {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 110u;
      const float d = fp16_bits_to_f32_fast(cpu_read_u16_le(blk));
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
          const __m128 lo = _mm_load_ps(tbl.iq3s_f32[i1]);
          const __m128 hi = _mm_load_ps(tbl.iq3s_f32[i2]);
          const __m256 mag = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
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

inline void dot_iq_q8_row_dyn(int k, bool per32, const uint8_t *src_row, int cols, uint8_t fmt,
                              const int8_t *const *qx, const float *const *xsc, float *out) {
  if (per32) {
    switch (k) {
      case 1: dot_iq_q8_row_avx2<1, true>(src_row, cols, fmt, qx, xsc, out); break;
      case 2: dot_iq_q8_row_avx2<2, true>(src_row, cols, fmt, qx, xsc, out); break;
      case 3: dot_iq_q8_row_avx2<3, true>(src_row, cols, fmt, qx, xsc, out); break;
      case 4: dot_iq_q8_row_avx2<4, true>(src_row, cols, fmt, qx, xsc, out); break;
      default: throw std::invalid_argument("hy41_cpu_moe: q8 k must be in 1..4");
    }
  } else {
    switch (k) {
      case 1: dot_iq_q8_row_avx2<1, false>(src_row, cols, fmt, qx, xsc, out); break;
      case 2: dot_iq_q8_row_avx2<2, false>(src_row, cols, fmt, qx, xsc, out); break;
      case 3: dot_iq_q8_row_avx2<3, false>(src_row, cols, fmt, qx, xsc, out); break;
      case 4: dot_iq_q8_row_avx2<4, false>(src_row, cols, fmt, qx, xsc, out); break;
      default: throw std::invalid_argument("hy41_cpu_moe: q8 k must be in 1..4");
    }
  }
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
      const float d = fp16_bits_to_f32_fast(cpu_read_u16_le(blk));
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
  } else if (fmt == uint8_t{2}) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 50u;
      const float d = fp16_bits_to_f32_fast(cpu_read_u16_le(blk));
      const uint8_t *qs = blk + 2;
      const uint8_t *qh_ptr = blk + 34;
      for (int ib = 0; ib < 8; ++ib) {
        const uint32_t qh = cpu_read_u16_le(qh_ptr + 2 * ib);
        const float dl = d * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint8_t *qs_ib = qs + 4 * ib;
        for (int l = 0; l < 4; ++l) {
          const uint32_t idx = static_cast<uint32_t>(qs_ib[l]) | (((qh >> (3 * l)) & 7u) << 8);
          const uint64_t g = xenithium::nemochonk::iq::kIq1sGrid[idx];
          const int base = b * 256 + ib * 32 + l * 8;
          for (int j = 0; j < 8; ++j) {
            const float w = dl * (static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 0xFFu)) + delta);
            for (int t = 0; t < K; ++t) out[t] += w * x_f32[t][base + j];
          }
        }
      }
    }
  } else if (fmt == uint8_t{5}) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 56u;
      const uint16_t s0 = cpu_read_u16_le(blk + 48);
      const uint16_t s1 = cpu_read_u16_le(blk + 50);
      const uint16_t s2 = cpu_read_u16_le(blk + 52);
      const uint16_t s3 = cpu_read_u16_le(blk + 54);
      const uint16_t dbits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
      const float d = fp16_bits_to_f32_fast(dbits);
      for (int ib = 0; ib < 8; ++ib) {
        const uint16_t sc = cpu_read_u16_le(blk + 48 + 2 * (ib >> 1));
        const float dl0 = d * static_cast<float>(2u * ((sc >> (6 * (ib & 1) + 0)) & 7u) + 1u);
        const float dl1 = d * static_cast<float>(2u * ((sc >> (6 * (ib & 1) + 3)) & 7u) + 1u);
        const uint8_t *qs_ib = blk + 4 * ib;
        const uint8_t qh0 = blk[32 + 2 * ib + 0];
        const uint8_t qh1 = blk[32 + 2 * ib + 1];
        const uint32_t idx[4] = {
            static_cast<uint32_t>(qs_ib[0]) | ((static_cast<uint32_t>(qh0) << 8) & 0x700u),
            static_cast<uint32_t>(qs_ib[1]) | ((static_cast<uint32_t>(qh0) << 4) & 0x700u),
            static_cast<uint32_t>(qs_ib[2]) | ((static_cast<uint32_t>(qh1) << 8) & 0x700u),
            static_cast<uint32_t>(qs_ib[3]) | ((static_cast<uint32_t>(qh1) << 4) & 0x700u),
        };
        const float dlt[4] = {
            (qh0 & 0x08u) ? -0.125f : 0.125f, (qh0 & 0x80u) ? -0.125f : 0.125f,
            (qh1 & 0x08u) ? -0.125f : 0.125f, (qh1 & 0x80u) ? -0.125f : 0.125f,
        };
        for (int l = 0; l < 4; ++l) {
          const uint64_t g = xenithium::nemochonk::iq::kIq1sGrid[idx[l]];
          const float dl = (l < 2) ? dl0 : dl1;
          const int base = b * 256 + ib * 32 + l * 8;
          for (int j = 0; j < 8; ++j) {
            const float w = dl * (static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 0xFFu)) + dlt[l]);
            for (int t = 0; t < K; ++t) out[t] += w * x_f32[t][base + j];
          }
        }
      }
    }
  } else if (fmt == uint8_t{3}) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 82u;
      const float d = fp16_bits_to_f32_fast(cpu_read_u16_le(blk));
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
      const float d = fp16_bits_to_f32_fast(cpu_read_u16_le(blk));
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
    default: throw std::invalid_argument("hy41_cpu_moe: iq k must be in 1..4");
  }
}

inline void dot_int4_g128_row_dyn(int k, const uint32_t *w_pk, const uint16_t *w_sc, int n_grp,
                                  const float *const *x_even, const float *const *x_odd, float *out) {
  switch (k) {
    case 1: dot_int4_g128_row<1>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 2: dot_int4_g128_row<2>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 3: dot_int4_g128_row<3>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 4: dot_int4_g128_row<4>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    default: throw std::invalid_argument("hy41_cpu_moe: int4 k must be in 1..4");
  }
}

inline int resolve_cpu_iq_q8_mode() {
#if defined(__AVX2__)
  if (const char *e = std::getenv("XEN_HY41_CPU_IQ_Q8"); e && *e) {
    const int v = std::atoi(e);
    return (v == 0 || v == 1 || v == 2) ? v : 1;
  }
  return 1;  // default: Q8_32 fused Stage-A vpmaddubsw (0.99992 50x-spike cosine, bit-exact M=1==M=8; =2 Q8_256, =0 FP32)
#else
  return 0;
#endif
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

  std::vector<float> x_f32(static_cast<size_t>(moe_hidden));
  std::vector<float> act_f32(static_cast<size_t>(moe_inter));

  for (int j = 0; j < n_jobs; ++j) {
    const auto &jb = jobs[j];
    for (int t = 0; t < jb.n_tok; ++t) {
      const int r = jb.tok_pos[t];
      const float tw = jb.tok_w[t];
      const uint16_t *x_row = lat_in_bf16 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);
      for (int c = 0; c < moe_hidden; ++c) x_f32[static_cast<size_t>(c)] = bf16_bits_to_f32(x_row[c]);

      for (int i = 0; i < moe_inter; ++i) {
        const uint8_t *g_b = reinterpret_cast<const uint8_t *>(jb.gu_packed + static_cast<size_t>(i) * static_cast<size_t>(h_u32));
        const uint16_t *g_s = jb.gu_scale_bf16 + static_cast<size_t>(i) * static_cast<size_t>(h_grp);
        const uint8_t *u_b = reinterpret_cast<const uint8_t *>(jb.gu_packed + static_cast<size_t>(i + moe_inter) * static_cast<size_t>(h_u32));
        const uint16_t *u_s = jb.gu_scale_bf16 + static_cast<size_t>(i + moe_inter) * static_cast<size_t>(h_grp);
        double ga = 0.0, ua = 0.0;
        for (int g = 0; g < h_grp; ++g) {
          const double sg = static_cast<double>(bf16_bits_to_f32(g_s[g]));
          const double su = static_cast<double>(bf16_bits_to_f32(u_s[g]));
          double gs = 0.0, us = 0.0;
          for (int k = 0; k < 64; ++k) {
            const uint8_t bg = g_b[g * 64 + k];
            const uint8_t bu = u_b[g * 64 + k];
            const double x0 = static_cast<double>(x_f32[static_cast<size_t>(g * 128 + 2 * k + 0)]);
            const double x1 = static_cast<double>(x_f32[static_cast<size_t>(g * 128 + 2 * k + 1)]);
            gs += static_cast<double>(static_cast<int>(bg & 0x0Fu) - 8) * x0 +
                  static_cast<double>(static_cast<int>(bg >> 4) - 8) * x1;
            us += static_cast<double>(static_cast<int>(bu & 0x0Fu) - 8) * x0 +
                  static_cast<double>(static_cast<int>(bu >> 4) - 8) * x1;
          }
          ga += gs * sg;
          ua += us * su;
        }
        const float a = hy41_swiglu(static_cast<float>(ga), static_cast<float>(ua), swiglu_limit);
        act_f32[static_cast<size_t>(i)] = bf16_bits_to_f32(f32_to_bf16_rne(a));
      }

      float *y_row = lat_out_f32 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);
      for (int o = 0; o < moe_hidden; ++o) {
        const uint8_t *d_b = reinterpret_cast<const uint8_t *>(jb.dn_packed + static_cast<size_t>(o) * static_cast<size_t>(i_u32));
        const uint16_t *d_s = jb.dn_scale_bf16 + static_cast<size_t>(o) * static_cast<size_t>(i_grp);
        double acc = 0.0;
        for (int g = 0; g < i_grp; ++g) {
          const double sd = static_cast<double>(bf16_bits_to_f32(d_s[g]));
          double ds = 0.0;
          for (int k = 0; k < 64; ++k) {
            const uint8_t bd = d_b[g * 64 + k];
            const double a0 = static_cast<double>(act_f32[static_cast<size_t>(g * 128 + 2 * k + 0)]);
            const double a1 = static_cast<double>(act_f32[static_cast<size_t>(g * 128 + 2 * k + 1)]);
            ds += static_cast<double>(static_cast<int>(bd & 0x0Fu) - 8) * a0 +
                  static_cast<double>(static_cast<int>(bd >> 4) - 8) * a1;
          }
          acc += ds * sd;
        }
        y_row[o] += static_cast<float>(acc) * tw;
      }
    }
  }
}

struct Hy41CpuMoePool::Impl {
  static constexpr int kMaxSubK = 4;  // strictly <= 4 tokens/sub-job -> 0 YMM spills on AVX2!
  static constexpr int kHotTierMaxThreads = 32;

  struct SubJob {
    const uint32_t *gu_packed = nullptr;
    const uint16_t *gu_scale = nullptr;
    const uint32_t *dn_packed = nullptr;
    const uint16_t *dn_scale = nullptr;
    const uint8_t *gu_iq_raw = nullptr;
    const uint8_t *dn_iq_raw = nullptr;
    uint8_t gu_fmt = uint8_t{0};
    uint8_t dn_fmt = uint8_t{0};
    int32_t tok_pos[kMaxSubK] = {};
    float tok_w[kMaxSubK] = {};
    int k = 0;  // 1..4
  };

  // Per-worker cache-line-isolated wake/done/sleep state:
  // Eliminates shared-mutex futex thundering herd AND shared remaining_workers cache-line bouncing,
  // and allows strict subset dispatch [1 .. active - 1] so idle burst threads stay peacefully asleep!
  struct alignas(64) WorkerSlot {
    std::atomic<uint64_t> wake_gen{0};
    std::atomic<uint64_t> done_gen{0};
    std::atomic<bool> sleeping{false};
    std::mutex mu;
    std::condition_variable cv;
  };

  int n_threads = 1;
  bool fastpath_on = true;
  int hot_tier_threads = 1;
  int64_t hot_spin_ns = 6000000;
  int64_t burst_spin_ns = 1500000;
  std::unique_ptr<WorkerSlot[]> slots;
  std::vector<uint64_t> target_gen;
  std::vector<std::thread> workers;

  std::atomic<bool> stop{false};
  alignas(64) std::atomic<int> wave_next_task{0};
  int wave_n_tasks = 0;
  int wave_static_end = 0;
  int wave_chunk = 2;
  int wave_active_threads = 1;
  void (*wave_fn)(void *, int, int) = nullptr;
  void *wave_ctx = nullptr;

  std::thread async_runner;
  std::mutex async_mu;
  std::condition_variable async_cv;
  std::condition_variable async_done_cv;
  bool async_stop = false;
  bool async_busy = false;
  std::function<void()> async_task;
  std::exception_ptr async_err;

  std::vector<float> x_even_buf;
  std::vector<float> x_odd_buf;
  std::vector<SubJob> sub_jobs;
  std::vector<uint8_t> row_touched_buf;
  std::vector<int> touched_rows_buf;
  std::vector<float> x_f32_buf;
  std::vector<int8_t> x_q8_buf;
  std::vector<float> x_q8_sc_buf;
  std::vector<float> act_even_buf;
  std::vector<float> act_odd_buf;
  std::vector<float> act_f32_buf;
  std::vector<int8_t> act_q8_buf;
  std::vector<float> act_q8_sc_buf;
  std::vector<float> dn_part_buf;
  std::vector<uint16_t> lat_rot_buf;
  std::vector<float> tmp_had_act;

  explicit Impl(int nt)
      : n_threads(std::max(1, nt)),
        fastpath_on(hy41_cold_fastpath_enabled()),
        hot_tier_threads(fastpath_on ? std::min(n_threads, kHotTierMaxThreads) : n_threads),
        hot_spin_ns(hy41_parse_env_i64("XEN_HY41_CPU_HOT_SPIN_US", fastpath_on ? 6000 : 1500, 0, 50000) * 1000LL),
        burst_spin_ns(hy41_parse_env_i64("XEN_HY41_CPU_BURST_SPIN_US", 1500, 0, 50000) * 1000LL) {
    if (n_threads > 1) {
      const size_t nw = static_cast<size_t>(n_threads - 1);
      slots = std::make_unique<WorkerSlot[]>(nw);
      target_gen.assign(nw, uint64_t{0});
      workers.reserve(nw);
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

    stop.store(true, std::memory_order_seq_cst);
    for (int tid = 1; tid < n_threads; ++tid) {
      auto &sl = slots[static_cast<size_t>(tid - 1)];
      {
        std::lock_guard<std::mutex> lk(sl.mu);
      }
      sl.cv.notify_one();
    }
    for (auto &w : workers) {
      if (w.joinable()) w.join();
    }
  }

  inline void drain_steal_queue(int tid) {
    const int n_tasks = wave_n_tasks;
    const int active = wave_active_threads;
    const int static_end = wave_static_end;
    const int chunk = wave_chunk;
    auto fn = wave_fn;
    void *ctx = wave_ctx;
    if (static_end > 0) {
      const int sb = static_cast<int>((static_cast<int64_t>(static_end) * tid) / active);
      const int se = static_cast<int>((static_cast<int64_t>(static_end) * (tid + 1)) / active);
      if (sb < se) fn(ctx, sb, se);
    }
    if (static_end >= n_tasks) return;
    while (true) {
      const int b = wave_next_task.fetch_add(chunk, std::memory_order_relaxed);
      if (b >= n_tasks) break;
      const int e = (b + chunk < n_tasks) ? (b + chunk) : n_tasks;
      fn(ctx, b, e);
    }
  }

  void worker_loop(int tid) {
    WorkerSlot &sl = slots[static_cast<size_t>(tid - 1)];
    const int64_t spin_ns = (tid < hot_tier_threads) ? hot_spin_ns : burst_spin_ns;
    uint64_t seen = 0;
    while (true) {
      uint64_t cur = sl.wake_gen.load(std::memory_order_acquire);
      if (cur == seen) {
        // Tight pause burst avoids clock_gettime on back-to-back Stage A -> Stage B waves
        for (int spin = 0; spin < 4096; ++spin) {
          cur = sl.wake_gen.load(std::memory_order_acquire);
          if (cur != seen || stop.load(std::memory_order_acquire)) break;
#if defined(__x86_64__) || defined(_M_X64)
          _mm_pause();
#endif
        }
        if (cur == seen && !stop.load(std::memory_order_acquire) && spin_ns > 0) {
          const auto t0 = std::chrono::steady_clock::now();
          while (cur == seen && !stop.load(std::memory_order_acquire)) {
            for (int k = 0; k < 512; ++k) {
              cur = sl.wake_gen.load(std::memory_order_acquire);
              if (cur != seen || stop.load(std::memory_order_acquire)) break;
#if defined(__x86_64__) || defined(_M_X64)
              _mm_pause();
#endif
            }
            if (cur != seen || stop.load(std::memory_order_acquire)) break;
            const int64_t elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= spin_ns) break;
          }
        }
      }
      if (cur == seen && !stop.load(std::memory_order_acquire)) {
        // Classic C++11 seq_cst Dekker handshake with master wake path (zero lost wakeups)
        sl.sleeping.store(true, std::memory_order_seq_cst);
        cur = sl.wake_gen.load(std::memory_order_seq_cst);
        if (cur == seen && !stop.load(std::memory_order_seq_cst)) {
          std::unique_lock<std::mutex> lk(sl.mu);
          sl.cv.wait(lk, [&]() {
            return stop.load(std::memory_order_acquire) ||
                   sl.wake_gen.load(std::memory_order_acquire) != seen;
          });
          cur = sl.wake_gen.load(std::memory_order_acquire);
        }
        sl.sleeping.store(false, std::memory_order_release);
      }
      if (stop.load(std::memory_order_acquire)) return;
      seen = cur;
      // Master strictly joins done_gen == target_gen[tid-1] for every woken worker before returning,
      // and never bumps wake_gen for tid >= active; keep tid < wave_active_threads as defense-in-depth.
      if (tid < wave_active_threads) {
        drain_steal_queue(tid);
      }
      sl.done_gen.store(cur, std::memory_order_release);
    }
  }

  template <typename Fn>
  void parallel_for_capped(int n_tasks, int max_active, Fn &&task_fn) {
    if (n_tasks <= 0) return;
    const int cap = std::min(n_threads, std::max(1, max_active));
    if (cap <= 1 || n_tasks == 1) {
      for (int i = 0; i < n_tasks; ++i) task_fn(i);
      return;
    }
    const int active = std::min(cap, n_tasks);
    wave_n_tasks = n_tasks;
    // Zero-atomic contiguous static split for small/uniform hot-tier waves; guided 50% static + 50% steal for bursts
    const int static_end =
        (fastpath_on && active <= kHotTierMaxThreads && n_tasks <= active * 6)
            ? n_tasks
            : ((n_tasks >= active * 4) ? ((n_tasks / 2 / active) * active) : 0);
    wave_static_end = static_end;
    const int rem_tasks = n_tasks - static_end;
    wave_chunk = (rem_tasks > active * 4) ? 2 : 1;
    wave_active_threads = active;
    if (static_end < n_tasks) {
      wave_next_task.store(static_end, std::memory_order_relaxed);
    }
    wave_ctx = &task_fn;
    wave_fn = [](void *c, int b, int e) {
      auto &f = *static_cast<std::remove_reference_t<Fn> *>(c);
      for (int i = b; i < e; ++i) f(i);
    };

    // Pass 1: publish wake_gen for spinning hot workers immediately (0 locks!)
    for (int tid = 1; tid < active; ++tid) {
      const size_t idx = static_cast<size_t>(tid - 1);
      const uint64_t g = ++target_gen[idx];
      slots[idx].wake_gen.store(g, std::memory_order_seq_cst);
    }
    // Pass 2: notify only workers that actually entered sleep (Dekker seq_cst pair)
    for (int tid = 1; tid < active; ++tid) {
      auto &sl = slots[static_cast<size_t>(tid - 1)];
      if (sl.sleeping.load(std::memory_order_seq_cst)) {
        {
          std::lock_guard<std::mutex> lk(sl.mu);
        }
        sl.cv.notify_one();
      }
    }

    drain_steal_queue(0);

    for (int tid = 1; tid < active; ++tid) {
      const size_t idx = static_cast<size_t>(tid - 1);
      const uint64_t g = target_gen[idx];
      auto &sl = slots[idx];
      while (sl.done_gen.load(std::memory_order_acquire) != g) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
      }
    }
  }

  template <typename Fn>
  void parallel_for(int n_tasks, Fn &&task_fn) {
    parallel_for_capped(n_tasks, n_threads, std::forward<Fn>(task_fn));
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

    sub_jobs.clear();
    row_touched_buf.assign(static_cast<size_t>(total_rows), uint8_t{0});
    touched_rows_buf.clear();
    int total_tok_work = 0;
    for (int j = 0; j < n_jobs; ++j) {
      const auto &jb = jobs[j];
      if (jb.n_tok <= 0) continue;
      for (int off = 0; off < jb.n_tok; off += kMaxSubK) {
        SubJob sj;
        sj.gu_packed = jb.gu_packed;
        sj.gu_scale = jb.gu_scale_bf16;
        sj.dn_packed = jb.dn_packed;
        sj.dn_scale = jb.dn_scale_bf16;
        sj.gu_iq_raw = jb.gu_iq_raw;
        sj.dn_iq_raw = jb.dn_iq_raw;
        sj.gu_fmt = jb.gu_fmt;
        sj.dn_fmt = jb.dn_fmt;
        sj.k = std::min(kMaxSubK, jb.n_tok - off);
        for (int t = 0; t < sj.k; ++t) {
          const int r = jb.tok_pos[off + t];
          if (r < 0 || r >= total_rows) {
            throw std::out_of_range("Hy41CpuMoePool: tok_pos out of range");
          }
          sj.tok_pos[t] = r;
          sj.tok_w[t] = jb.tok_w[off + t];
          if (row_touched_buf[static_cast<size_t>(r)] == 0u) {
            row_touched_buf[static_cast<size_t>(r)] = 1u;
            touched_rows_buf.push_back(r);
          }
        }
        total_tok_work += sj.k;
        sub_jobs.push_back(sj);
      }
    }
    const int n_sub = static_cast<int>(sub_jobs.size());
    if (n_sub == 0) return;
    if (!fastpath_on) {
      touched_rows_buf.resize(static_cast<size_t>(total_rows));
      std::iota(touched_rows_buf.begin(), touched_rows_buf.end(), 0);
    }
    const int n_touched = static_cast<int>(touched_rows_buf.size());
    const int active_cap = select_hy41_cpu_active_threads(n_threads, n_sub, total_tok_work, fastpath_on);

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

    const int iq_q8_mode = (any_gu_iq || any_dn_iq) ? resolve_cpu_iq_q8_mode() : 0;
    const bool use_iq_q8 = (iq_q8_mode != 0);
    const bool iq_q8_per32 = (iq_q8_mode == 1);
    const int h_sc_n = iq_q8_per32 ? (moe_hidden / 32) : (moe_hidden / 256);
    const int i_sc_n = iq_q8_per32 ? (moe_inter / 32) : (moe_inter / 256);

    const uint16_t *lat_in_use = lat_in_bf16;
    if (hadamard_block > 0) {
      kernels::validate_hadamard_block(hadamard_block, moe_hidden, "hy41 cpu_moe hidden");
      kernels::validate_hadamard_block(hadamard_block, moe_inter, "hy41 cpu_moe inter");
      lat_rot_buf.resize(static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden));
      const int par_had_thresh = fastpath_on ? 16 : 8;
      if (n_touched >= par_had_thresh) {
        parallel_for_capped(n_touched, std::min(active_cap, n_touched), [&](int idx) {
          const int r = touched_rows_buf[static_cast<size_t>(idx)];
          kernels::hadamard_transform_bf16_host(
              lat_in_bf16 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden),
              lat_rot_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden),
              1, moe_hidden, hadamard_block);
        });
      } else {
        for (int r : touched_rows_buf) {
          kernels::hadamard_transform_bf16_host(
              lat_in_bf16 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden),
              lat_rot_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden),
              1, moe_hidden, hadamard_block);
        }
      }
      lat_in_use = lat_rot_buf.data();
    }
    if (any_gu_int4) {
      x_even_buf.resize(static_cast<size_t>(total_rows) * static_cast<size_t>(h_half));
      x_odd_buf.resize(static_cast<size_t>(total_rows) * static_cast<size_t>(h_half));
      for (int r : touched_rows_buf) {
        split_even_odd_bf16(lat_in_use + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden),
                            moe_hidden,
                            x_even_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(h_half),
                            x_odd_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(h_half));
      }
    }
    if (any_gu_iq) {
      x_f32_buf.resize(static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden));
      for (int r : touched_rows_buf) {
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
#if defined(__AVX2__)
      if (use_iq_q8) {
        x_q8_buf.resize(static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden));
        x_q8_sc_buf.resize(static_cast<size_t>(total_rows) * static_cast<size_t>(h_sc_n));
        for (int r : touched_rows_buf) {
          const float *src = x_f32_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);
          int8_t *dq = x_q8_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);
          float *ds = x_q8_sc_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(h_sc_n);
          if (iq_q8_per32) quant_f32_to_q8_avx2<32>(src, moe_hidden, dq, ds);
          else quant_f32_to_q8_avx2<256>(src, moe_hidden, dq, ds);
        }
      }
#endif
    }
    if (any_dn_int4) {
      act_even_buf.resize(static_cast<size_t>(n_sub) * kMaxSubK * static_cast<size_t>(i_half));
      act_odd_buf.resize(static_cast<size_t>(n_sub) * kMaxSubK * static_cast<size_t>(i_half));
    }
    if (any_dn_iq) {
      act_f32_buf.resize(static_cast<size_t>(n_sub) * kMaxSubK * static_cast<size_t>(moe_inter));
#if defined(__AVX2__)
      if (use_iq_q8) {
        act_q8_buf.resize(static_cast<size_t>(n_sub) * kMaxSubK * static_cast<size_t>(moe_inter));
        act_q8_sc_buf.resize(static_cast<size_t>(n_sub) * kMaxSubK * static_cast<size_t>(i_sc_n));
      }
#endif
    }

    // Check single-subjob distinct-token direct-write eligibility (skips dn_part_buf write + Step 4 serial reduction!)
    bool direct_write_out = false;
    if (fastpath_on && zero_out && n_sub == 1) {
      const SubJob &sj0 = sub_jobs[0];
      direct_write_out = true;
      for (int a = 0; a < sj0.k && direct_write_out; ++a) {
        for (int b = a + 1; b < sj0.k; ++b) {
          if (sj0.tok_pos[a] == sj0.tok_pos[b]) {
            direct_write_out = false;
            break;
          }
        }
      }
    }
    if (!direct_write_out) {
      dn_part_buf.resize(static_cast<size_t>(n_sub) * kMaxSubK * static_cast<size_t>(moe_hidden));
    }

    // 2. Stage A: gate_up + SwiGLU(limit) + BF16 rounding
    const int tile_a = select_hy41_cpu_tile_a(
        n_sub, moe_inter, any_dn_int4, any_dn_iq, use_iq_q8, iq_q8_per32, hadamard_block, active_cap, fastpath_on);
    const int gu_tiles = (moe_inter + tile_a - 1) / tile_a;
    parallel_for_capped(n_sub * gu_tiles, active_cap, [&](int task_id) {
      const int sj_idx = task_id / gu_tiles;
      const int tile = task_id % gu_tiles;
      const int r0 = tile * tile_a;
      const int r1 = std::min(moe_inter, r0 + tile_a);
      const SubJob &sj = sub_jobs[static_cast<size_t>(sj_idx)];
      const int k = sj.k;

      const bool gu_iq = (0u != sj.gu_fmt);
      const bool dn_iq = (0u != sj.dn_fmt);
      const float *xe[kMaxSubK];
      const float *xo[kMaxSubK];
      const float *xf[kMaxSubK];
      const int8_t *xq[kMaxSubK];
      const float *xs[kMaxSubK];
      for (int t = 0; t < k; ++t) {
        if (gu_iq) {
          xf[t] = x_f32_buf.data() + static_cast<size_t>(sj.tok_pos[t]) * static_cast<size_t>(moe_hidden);
          if (use_iq_q8) {
            xq[t] = x_q8_buf.data() + static_cast<size_t>(sj.tok_pos[t]) * static_cast<size_t>(moe_hidden);
            xs[t] = x_q8_sc_buf.data() + static_cast<size_t>(sj.tok_pos[t]) * static_cast<size_t>(h_sc_n);
          }
        } else {
          const size_t off = static_cast<size_t>(sj.tok_pos[t]) * static_cast<size_t>(h_half);
          xe[t] = x_even_buf.data() + off;
          xo[t] = x_odd_buf.data() + off;
        }
      }

      float *ae_base = dn_iq ? nullptr : (act_even_buf.data() + static_cast<size_t>(sj_idx) * kMaxSubK * static_cast<size_t>(i_half));
      float *ao_base = dn_iq ? nullptr : (act_odd_buf.data() + static_cast<size_t>(sj_idx) * kMaxSubK * static_cast<size_t>(i_half));
      float *af_base = dn_iq ? (act_f32_buf.data() + static_cast<size_t>(sj_idx) * kMaxSubK * static_cast<size_t>(moe_inter)) : nullptr;
      auto iq_blk_b = [](uint8_t f) -> size_t { return f == 4 ? 110u : (f == 3 ? 82u : (f == 1 ? 66u : (f == 5 ? 56u : 50u))); };
      const size_t gu_iq_rb = gu_iq ? (static_cast<size_t>(moe_hidden / 256) * iq_blk_b(sj.gu_fmt)) : 0u;

      for (int i = r0; i < r1; ++i) {
        float g_out[kMaxSubK], u_out[kMaxSubK];
        if (gu_iq) {
#if defined(__AVX2__)
          if (use_iq_q8) {
            dot_iq_q8_row_dyn(k, iq_q8_per32, sj.gu_iq_raw + static_cast<size_t>(i) * gu_iq_rb, moe_hidden, sj.gu_fmt, xq, xs, g_out);
            dot_iq_q8_row_dyn(k, iq_q8_per32, sj.gu_iq_raw + static_cast<size_t>(i + moe_inter) * gu_iq_rb, moe_hidden, sj.gu_fmt, xq, xs, u_out);
          } else
#endif
          {
            dot_iq_row_dyn(k, sj.gu_iq_raw + static_cast<size_t>(i) * gu_iq_rb, moe_hidden, sj.gu_fmt, xf, g_out);
            dot_iq_row_dyn(k, sj.gu_iq_raw + static_cast<size_t>(i + moe_inter) * gu_iq_rb, moe_hidden, sj.gu_fmt, xf, u_out);
          }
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
#if defined(__AVX2__)
      if (dn_iq && use_iq_q8 && iq_q8_per32 && hadamard_block == 0 && tile_a == 32 && (r1 - r0) == 32) {
        const int blk_idx = r0 >> 5;
        for (int t = 0; t < k; ++t) {
          const size_t base_idx = static_cast<size_t>(sj_idx) * kMaxSubK + static_cast<size_t>(t);
          quant_f32_to_q8_avx2<32>(
              af_base + static_cast<size_t>(t) * static_cast<size_t>(moe_inter) + r0, 32,
              act_q8_buf.data() + base_idx * static_cast<size_t>(moe_inter) + r0,
              act_q8_sc_buf.data() + base_idx * static_cast<size_t>(i_sc_n) + blk_idx);
        }
      }
#endif
    });

    bool mid_had_did_q8 = false;
    if (hadamard_block > 0) {
      const bool fuse_mid_q8 = fastpath_on && any_dn_iq && use_iq_q8;
      auto run_mid_had = [&](int sj_idx) {
        const SubJob &sj = sub_jobs[static_cast<size_t>(sj_idx)];
        const bool dn_iq = (0u != sj.dn_fmt);
        std::vector<float> local_tmp;
        if (!dn_iq) local_tmp.resize(static_cast<size_t>(moe_inter));
        for (int t = 0; t < sj.k; ++t) {
          const size_t base_idx = static_cast<size_t>(sj_idx) * kMaxSubK + static_cast<size_t>(t);
          if (dn_iq) {
            float *af = act_f32_buf.data() + base_idx * static_cast<size_t>(moe_inter);
            kernels::hadamard_transform_f32(af, af, 1, moe_inter, hadamard_block);
            for (int c = 0; c < moe_inter; ++c) af[c] = bf16_bits_to_f32(f32_to_bf16_rne(af[c]));
#if defined(__AVX2__)
            if (fuse_mid_q8) {
              int8_t *dq = act_q8_buf.data() + base_idx * static_cast<size_t>(moe_inter);
              float *ds = act_q8_sc_buf.data() + base_idx * static_cast<size_t>(i_sc_n);
              if (iq_q8_per32) quant_f32_to_q8_avx2<32>(af, moe_inter, dq, ds);
              else quant_f32_to_q8_avx2<256>(af, moe_inter, dq, ds);
            }
#endif
          } else {
            float *ae = act_even_buf.data() + base_idx * static_cast<size_t>(i_half);
            float *ao = act_odd_buf.data() + base_idx * static_cast<size_t>(i_half);
            for (int h = 0; h < i_half; ++h) { local_tmp[static_cast<size_t>(2 * h)] = ae[h]; local_tmp[static_cast<size_t>(2 * h + 1)] = ao[h]; }
            kernels::hadamard_transform_f32(local_tmp.data(), local_tmp.data(), 1, moe_inter, hadamard_block);
            for (int h = 0; h < i_half; ++h) {
              ae[h] = bf16_bits_to_f32(f32_to_bf16_rne(local_tmp[static_cast<size_t>(2 * h)]));
              ao[h] = bf16_bits_to_f32(f32_to_bf16_rne(local_tmp[static_cast<size_t>(2 * h + 1)]));
            }
          }
        }
      };
      if (n_sub >= 4) {
        parallel_for_capped(n_sub, active_cap, run_mid_had);
      } else {
        for (int sj_idx = 0; sj_idx < n_sub; ++sj_idx) run_mid_had(sj_idx);
      }
#if defined(__AVX2__)
      mid_had_did_q8 = fuse_mid_q8;
#endif
    }

#if defined(__AVX2__)
    if (!mid_had_did_q8 && any_dn_iq && use_iq_q8 && (!iq_q8_per32 || hadamard_block > 0 || tile_a != 32)) {
      for (int sj_idx = 0; sj_idx < n_sub; ++sj_idx) {
        const SubJob &sj = sub_jobs[static_cast<size_t>(sj_idx)];
        if (0u == sj.dn_fmt) continue;
        for (int t = 0; t < sj.k; ++t) {
          const size_t base_idx = static_cast<size_t>(sj_idx) * kMaxSubK + static_cast<size_t>(t);
          const float *src = act_f32_buf.data() + base_idx * static_cast<size_t>(moe_inter);
          int8_t *dq = act_q8_buf.data() + base_idx * static_cast<size_t>(moe_inter);
          float *ds = act_q8_sc_buf.data() + base_idx * static_cast<size_t>(i_sc_n);
          if (iq_q8_per32) quant_f32_to_q8_avx2<32>(src, moe_inter, dq, ds);
          else quant_f32_to_q8_avx2<256>(src, moe_inter, dq, ds);
        }
      }
    }
#endif

    // 3. Stage B: down_proj * tok_w -> direct-write (n_sub == 1 distinct tokens) or per-subjob partial buffers
    const int tile_b = select_hy41_cpu_tile_b(n_sub, moe_hidden, fastpath_on);
    const int dn_tiles = (moe_hidden + tile_b - 1) / tile_b;
    parallel_for_capped(n_sub * dn_tiles, active_cap, [&](int task_id) {
      const int sj_idx = task_id / dn_tiles;
      const int tile = task_id % dn_tiles;
      const int r0 = tile * tile_b;
      const int r1 = std::min(moe_hidden, r0 + tile_b);
      const SubJob &sj = sub_jobs[static_cast<size_t>(sj_idx)];
      const int k = sj.k;

      const bool dn_iq = (0u != sj.dn_fmt);
      const float *ae[kMaxSubK];
      const float *ao[kMaxSubK];
      const float *af[kMaxSubK];
      const int8_t *aq[kMaxSubK];
      const float *as[kMaxSubK];
      if (dn_iq) {
        const float *af_base = act_f32_buf.data() + static_cast<size_t>(sj_idx) * kMaxSubK * static_cast<size_t>(moe_inter);
        for (int t = 0; t < k; ++t) {
          af[t] = af_base + static_cast<size_t>(t) * static_cast<size_t>(moe_inter);
          if (use_iq_q8) {
            const size_t bi = static_cast<size_t>(sj_idx) * kMaxSubK + static_cast<size_t>(t);
            aq[t] = act_q8_buf.data() + bi * static_cast<size_t>(moe_inter);
            as[t] = act_q8_sc_buf.data() + bi * static_cast<size_t>(i_sc_n);
          }
        }
      } else {
        const float *ae_base = act_even_buf.data() + static_cast<size_t>(sj_idx) * kMaxSubK * static_cast<size_t>(i_half);
        const float *ao_base = act_odd_buf.data() + static_cast<size_t>(sj_idx) * kMaxSubK * static_cast<size_t>(i_half);
        for (int t = 0; t < k; ++t) {
          ae[t] = ae_base + static_cast<size_t>(t) * static_cast<size_t>(i_half);
          ao[t] = ao_base + static_cast<size_t>(t) * static_cast<size_t>(i_half);
        }
      }
      auto iq_blk_b = [](uint8_t f) -> size_t { return f == 4 ? 110u : (f == 3 ? 82u : (f == 1 ? 66u : (f == 5 ? 56u : 50u))); };
      const size_t dn_iq_rb = dn_iq ? (static_cast<size_t>(moe_inter / 256) * iq_blk_b(sj.dn_fmt)) : 0u;
      float *p_base = direct_write_out
          ? nullptr
          : (dn_part_buf.data() + static_cast<size_t>(sj_idx) * kMaxSubK * static_cast<size_t>(moe_hidden));

      for (int o = r0; o < r1; ++o) {
        float d_out[kMaxSubK];
        if (dn_iq) {
#if defined(__AVX2__)
          if (use_iq_q8) {
            dot_iq_q8_row_dyn(k, iq_q8_per32, sj.dn_iq_raw + static_cast<size_t>(o) * dn_iq_rb, moe_inter, sj.dn_fmt, aq, as, d_out);
          } else
#endif
          {
            dot_iq_row_dyn(k, sj.dn_iq_raw + static_cast<size_t>(o) * dn_iq_rb, moe_inter, sj.dn_fmt, af, d_out);
          }
        } else {
          const uint32_t *d_pk = sj.dn_packed + static_cast<size_t>(o) * static_cast<size_t>(i_u32);
          const uint16_t *d_sc = sj.dn_scale + static_cast<size_t>(o) * static_cast<size_t>(i_grp);
          dot_int4_g128_row_dyn(k, d_pk, d_sc, i_grp, ae, ao, d_out);
        }
        if (direct_write_out) {
          for (int t = 0; t < k; ++t) {
            float *dst = lat_out_f32 + static_cast<size_t>(sj.tok_pos[t]) * static_cast<size_t>(moe_hidden) + static_cast<size_t>(o);
            const float val = d_out[t] * sj.tok_w[t];
            *dst = (val == 0.0f) ? 0.0f : val;
          }
        } else {
          for (int t = 0; t < k; ++t) {
            p_base[static_cast<size_t>(t) * static_cast<size_t>(moe_hidden) + static_cast<size_t>(o)] =
                d_out[t] * sj.tok_w[t];
          }
        }
      }
    });

    // 4. Deterministic AVX2 reduction into lat_out_f32 [total_rows, moe_hidden]
    if (!direct_write_out) {
      for (int sj_idx = 0; sj_idx < n_sub; ++sj_idx) {
        const SubJob &sj = sub_jobs[static_cast<size_t>(sj_idx)];
        const float *p_base = dn_part_buf.data() + static_cast<size_t>(sj_idx) * kMaxSubK * static_cast<size_t>(moe_hidden);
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

// ---------------------------------------------------------------------------
// Host-Staged BF16 AllReduce (AVX2+FMA + Multi-Threaded Persistent Pool)
// ---------------------------------------------------------------------------
#if defined(__clang__) || defined(__INTEL_LLVM_COMPILER)
#pragma float_control(precise, on, push)
#endif
namespace {

inline uint16_t host_ar_f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;  // canonical quiet NaN
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + (0x7FFFu + lsb)) >> 16);
}

inline void host_ar_scalar_range(uint16_t *const *bufs, int tp, size_t begin, size_t end) {
  uint16_t *dst = bufs[0];
  for (size_t i = begin; i < end; ++i) {
    float acc = bf16_bits_to_f32(dst[i]);
    for (int r = 1; r < tp; ++r) {
      acc += bf16_bits_to_f32(bufs[r][i]);
    }
    dst[i] = host_ar_f32_to_bf16_rne(acc);
  }
}

#if defined(__AVX2__)
inline __m256 load_bf16x8_to_f32_avx2(const uint16_t *p) {
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

inline __m256i f32x8_to_bf16_rne_u32_avx2(__m256 v) {
  const __m256i u = _mm256_castps_si256(v);
  const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
  const __m256i mant_mask = _mm256_set1_epi32(0x007FFFFF);
  const __m256i is_inf_nan = _mm256_cmpeq_epi32(_mm256_and_si256(u, exp_mask), exp_mask);
  const __m256i has_mant = _mm256_cmpgt_epi32(_mm256_and_si256(u, mant_mask), _mm256_setzero_si256());
  const __m256i is_nan = _mm256_and_si256(is_inf_nan, has_mant);
  const __m256i hi16 = _mm256_srli_epi32(u, 16);
  const __m256i lsb = _mm256_and_si256(hi16, _mm256_set1_epi32(1));
  const __m256i rne = _mm256_add_epi32(u, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb));
  const __m256i fin_b16 = _mm256_srli_epi32(rne, 16);
  // Canonical quiet NaN 0x7FC0 for all NaN results (strict bit-exact parity across ISAs
  // regardless of IEEE-754 NaN+NaN operand commutation); exact hi16 for +-Inf.
  const __m256i inf_or_fin = _mm256_blendv_epi8(fin_b16, hi16, is_inf_nan);
  return _mm256_blendv_epi8(inf_or_fin, _mm256_set1_epi32(0x7FC0), is_nan);
}

inline void store_f32x16_to_bf16_avx2(uint16_t *dst, __m256 v0, __m256 v1) {
  const __m256i r0 = f32x8_to_bf16_rne_u32_avx2(v0);
  const __m256i r1 = f32x8_to_bf16_rne_u32_avx2(v1);
  const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(r0, r1), 0xD8);
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst), packed);
}

template <int kTp>
inline void host_ar_avx2_fixed_tp(uint16_t *const *bufs, size_t begin, size_t end) {
  uint16_t *b0 = bufs[0];
  const uint16_t *b1 = bufs[1];
  const uint16_t *b2 = (kTp >= 3) ? bufs[2] : nullptr;
  const uint16_t *b3 = (kTp >= 4) ? bufs[3] : nullptr;
  size_t i = begin;
  for (; i + 16u <= end; i += 16u) {
    __m256 a0 = _mm256_add_ps(load_bf16x8_to_f32_avx2(b0 + i), load_bf16x8_to_f32_avx2(b1 + i));
    __m256 a1 = _mm256_add_ps(load_bf16x8_to_f32_avx2(b0 + i + 8u), load_bf16x8_to_f32_avx2(b1 + i + 8u));
    if constexpr (kTp >= 3) {
      a0 = _mm256_add_ps(a0, load_bf16x8_to_f32_avx2(b2 + i));
      a1 = _mm256_add_ps(a1, load_bf16x8_to_f32_avx2(b2 + i + 8u));
    }
    if constexpr (kTp >= 4) {
      a0 = _mm256_add_ps(a0, load_bf16x8_to_f32_avx2(b3 + i));
      a1 = _mm256_add_ps(a1, load_bf16x8_to_f32_avx2(b3 + i + 8u));
    }
    store_f32x16_to_bf16_avx2(b0 + i, a0, a1);
  }
  if (i < end) host_ar_scalar_range(bufs, kTp, i, end);
}
#endif

}  // namespace

void hy41_host_allreduce_bf16_scalar_ref(uint16_t *const *bufs, int tp, size_t n) {
  if (!bufs || tp <= 1 || n == 0u || !bufs[0]) return;
  host_ar_scalar_range(bufs, tp, 0u, n);
}

void hy41_host_allreduce_bf16_range(uint16_t *const *bufs, int tp, size_t begin, size_t end) {
  if (!bufs || tp <= 1 || begin >= end || !bufs[0]) return;
#if defined(__AVX2__)
  if (tp == 2) {
    host_ar_avx2_fixed_tp<2>(bufs, begin, end);
    return;
  }
  if (tp == 3) {
    host_ar_avx2_fixed_tp<3>(bufs, begin, end);
    return;
  }
  if (tp == 4) {
    host_ar_avx2_fixed_tp<4>(bufs, begin, end);
    return;
  }
  uint16_t *b0 = bufs[0];
  size_t i = begin;
  for (; i + 16u <= end; i += 16u) {
    __m256 a0 = load_bf16x8_to_f32_avx2(b0 + i);
    __m256 a1 = load_bf16x8_to_f32_avx2(b0 + i + 8u);
    for (int r = 1; r < tp; ++r) {
      a0 = _mm256_add_ps(a0, load_bf16x8_to_f32_avx2(bufs[r] + i));
      a1 = _mm256_add_ps(a1, load_bf16x8_to_f32_avx2(bufs[r] + i + 8u));
    }
    store_f32x16_to_bf16_avx2(b0 + i, a0, a1);
  }
  if (i < end) host_ar_scalar_range(bufs, tp, i, end);
#else
  host_ar_scalar_range(bufs, tp, begin, end);
#endif
}

void hy41_host_allreduce_compute_splits(const uint16_t *dst, size_t n, int active, size_t *starts_out) {
  if (!starts_out || active <= 0) return;
  starts_out[0] = 0u;
  if (active == 1 || n == 0u) {
    for (int t = 1; t <= active; ++t) starts_out[t] = n;
    return;
  }
  const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
  const size_t rem_bytes = static_cast<size_t>(addr & 63u);
  // Distance in uint16_t elements from `dst` to the next 64-byte physical cache-line boundary (0..31).
  const size_t lead = ((rem_bytes & 1u) == 0u && rem_bytes != 0u) ? ((64u - rem_bytes) >> 1) : 0u;
  if (n <= lead) {
    // Entire range sits within one 64-byte cache line: keep exclusively on worker 0.
    for (int t = 1; t <= active; ++t) starts_out[t] = n;
    return;
  }
  const size_t tail = n - lead;
  // Number of 64-byte (32-element) cache lines covering `tail`, strictly overflow-free up to SIZE_MAX.
  const size_t n_blocks = (tail / 32u) + ((tail % 32u) != 0u ? 1u : 0u);
  const size_t u_active = static_cast<size_t>(active);
  const size_t q = n_blocks / u_active;
  const size_t r = n_blocks % u_active;

  size_t cur = 0u;
  for (int t = 0; t < active; ++t) {
    const size_t cnt = q + (static_cast<size_t>(t) < r ? 1u : 0u);
    if (t == active - 1) {
      cur = n;
    } else if (t == 0) {
      // Worker 0 absorbs the `lead` prefix elements plus `cnt` full 64-byte cache lines.
      cur = (cnt <= tail / 32u) ? (lead + cnt * 32u) : n;
    } else {
      const size_t avail = n - cur;
      cur += (cnt <= avail / 32u) ? (cnt * 32u) : avail;
    }
    starts_out[t + 1] = cur;
  }
}

bool hy41_host_allreduce_fast_enabled() {
  const char *e = std::getenv("XEN_HY41_HOST_AR_FAST");
  if (!e || !*e) return true;
  return !(e[0] == '0' && e[1] == '\0');
}

struct Hy41HostAllReducePool::Impl {
  static constexpr int kMaxThreads = 64;
  static constexpr size_t kParallelMinElems = 65536u;   // 128 KiB: stay 1T for decode
  static constexpr size_t kMinElemsPerThread = 32768u;  // 64 KiB per worker
  static constexpr int kSpinIters = 8192;               // ~50 us brief spin, then CV park (0% idle CPU)

  // Dedicated 64-byte cache-line-aligned per-worker slot.
  // Because each worker has its own private `gen` and job descriptor, waves with
  // `active < n_threads` NEVER wake or race with inactive workers `tid >= active`,
  // and every activated worker's previous wave strictly happens-before main writes
  // the worker's next job (via remaining_workers fetch_sub(release) -> load(acquire)).
  struct alignas(64) WorkerSlot {
    std::atomic<uint64_t> gen{0};
    std::atomic<uint32_t> sleeping{0};
    uint16_t *const *bufs = nullptr;
    int tp = 0;
    size_t begin = 0;
    size_t end = 0;
  };

  int n_threads = 1;
  std::unique_ptr<WorkerSlot[]> slots;
  std::vector<std::thread> workers;

  std::mutex pool_mu;
  std::condition_variable pool_cv;
  std::atomic<bool> stop{false};
  alignas(64) std::atomic<int> remaining_workers{0};

  explicit Impl(int nt) : n_threads(nt) {
    if (n_threads > 1) {
      slots = std::make_unique<WorkerSlot[]>(static_cast<size_t>(n_threads));
      workers.reserve(static_cast<size_t>(n_threads - 1));
      for (int tid = 1; tid < n_threads; ++tid) {
        workers.emplace_back([this, tid]() { worker_loop(tid); });
      }
    }
  }

  ~Impl() {
    {
      std::lock_guard<std::mutex> lk(pool_mu);
      stop.store(true, std::memory_order_seq_cst);
    }
    pool_cv.notify_all();
    for (auto &w : workers) {
      if (w.joinable()) w.join();
    }
  }

  void worker_loop(int tid) {
    WorkerSlot &slot = slots[static_cast<size_t>(tid)];
    uint64_t seen = 0;
    for (;;) {
      uint64_t cur = slot.gen.load(std::memory_order_acquire);
      if (cur == seen) {
        for (int spin = 0; spin < kSpinIters; ++spin) {
          cur = slot.gen.load(std::memory_order_acquire);
          if (cur != seen || stop.load(std::memory_order_acquire)) break;
#if defined(__x86_64__) || defined(_M_X64)
          _mm_pause();
#endif
        }
      }
      if (cur == seen) {
        if (stop.load(std::memory_order_acquire)) return;
        // Dekker seq_cst fence against main's gen.fetch_add(seq_cst) + sleeping.load(seq_cst).
        slot.sleeping.store(1u, std::memory_order_seq_cst);
        cur = slot.gen.load(std::memory_order_seq_cst);
        if (cur == seen && !stop.load(std::memory_order_seq_cst)) {
          std::unique_lock<std::mutex> lk(pool_mu);
          pool_cv.wait(lk, [&]() {
            return stop.load(std::memory_order_acquire) ||
                   slot.gen.load(std::memory_order_acquire) != seen;
          });
          cur = slot.gen.load(std::memory_order_acquire);
        }
        slot.sleeping.store(0u, std::memory_order_relaxed);
      }
      if (cur == seen) {
        // Reachable only when stop == true with no new wave published for this worker.
        return;
      }
      seen = cur;
      if (slot.begin < slot.end) {
        hy41_host_allreduce_bf16_range(slot.bufs, slot.tp, slot.begin, slot.end);
      }
      // Synchronizes-with main's remaining_workers.load(acquire) == 0:
      // guarantees all reads of `slot` and writes to `bufs[0]` happen-before main returns.
      remaining_workers.fetch_sub(1, std::memory_order_release);
    }
  }

  void reduce(uint16_t *const *bufs, int tp, size_t n) {
    if (!bufs || tp <= 1 || n == 0u || !bufs[0]) return;
    if (n_threads <= 1 || n < kParallelMinElems) {
      hy41_host_allreduce_bf16_range(bufs, tp, 0u, n);
      return;
    }
    const int max_useful = static_cast<int>(std::max<size_t>(1u, n / kMinElemsPerThread));
    const int active = std::min(n_threads, max_useful);
    if (active <= 1) {
      hy41_host_allreduce_bf16_range(bufs, tp, 0u, n);
      return;
    }

    size_t starts[kMaxThreads + 1];
    hy41_host_allreduce_compute_splits(bufs[0], n, active, starts);

    remaining_workers.store(active - 1, std::memory_order_relaxed);
    bool any_sleeping = false;
    for (int t = 1; t < active; ++t) {
      WorkerSlot &s = slots[static_cast<size_t>(t)];
      s.bufs = bufs;
      s.tp = tp;
      s.begin = starts[t];
      s.end = starts[t + 1];
      // Releases job descriptor writes and establishes seq_cst Dekker ordering with sleeping.
      s.gen.fetch_add(1, std::memory_order_seq_cst);
      if (s.sleeping.load(std::memory_order_seq_cst) != 0u) {
        any_sleeping = true;
      }
    }
    if (any_sleeping) {
      {
        std::lock_guard<std::mutex> lk(pool_mu);
      }
      pool_cv.notify_all();
    }

    if (starts[0] < starts[1]) {
      hy41_host_allreduce_bf16_range(bufs, tp, starts[0], starts[1]);
    }
    while (remaining_workers.load(std::memory_order_acquire) > 0) {
#if defined(__x86_64__) || defined(_M_X64)
      _mm_pause();
#endif
    }
  }
};

Hy41HostAllReducePool::Hy41HostAllReducePool(int threads) {
  int nt = threads;
  if (nt <= 0) {
    if (const char *et = std::getenv("XEN_HY41_HOST_AR_THREADS"); et && *et) {
      nt = std::atoi(et);
    }
  }
  if (nt <= 0) {
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    nt = std::clamp(hw > 1 ? hw / 2 : 1, 1, 16);
  }
  n_threads_ = std::clamp(nt, 1, Impl::kMaxThreads);
  impl_ = std::make_unique<Impl>(n_threads_);
}

Hy41HostAllReducePool::~Hy41HostAllReducePool() = default;

int Hy41HostAllReducePool::worker_count() const {
  return static_cast<int>(impl_->workers.size());
}

bool Hy41HostAllReducePool::using_avx2() const {
#if defined(__AVX2__)
  return true;
#else
  return false;
#endif
}

void Hy41HostAllReducePool::reduce_sum_bf16(uint16_t *const *bufs, int tp, size_t n) {
  impl_->reduce(bufs, tp, n);
}
#if defined(__clang__) || defined(__INTEL_LLVM_COMPILER)
#pragma float_control(pop)
#endif

}  // namespace xenithium::arch::hy41
