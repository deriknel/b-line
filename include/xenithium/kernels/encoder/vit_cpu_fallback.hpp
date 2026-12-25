// SPDX-License-Identifier: Apache-2.0
// Pure-host CPU fallback for vit_linear_cpu (Apache-2.0; see LICENSE, NOTICE).
// Provides a portable scalar reference and a runtime-dispatched x86-64 AVX2+FMA tiled kernel
// so --vision-cpu 1 stays fast even when libdnnl is built only with a SYCL CPU backend
// and ONEAPI_DEVICE_SELECTOR restricts the process to Level Zero GPUs.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__SYCL_DEVICE_ONLY__)
#define XENITHIUM_VIT_CPU_X86_AVX2_DISPATCH 1
#include <immintrin.h>
#else
#define XENITHIUM_VIT_CPU_X86_AVX2_DISPATCH 0
#endif

namespace xenithium::kernels {

// Post-op matching VitAct enum values: 0 = none, 1 = gelu_tanh, 2 = gelu_erf.
inline float vit_apply_postop(float v, const float *bias, int c, int act, const float *rrow) {
  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  v += (bias ? bias[c] : 0.0f);
  if (act == 2) {
    v = 0.5f * v * (1.0f + std::erf(v * kInvSqrt2));
  } else if (act == 1) {
    v = 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
  }
  if (rrow) v += rrow[c];
  return v;
}

// Guard against a / out overlap (res == out is safe because each element is read before being overwritten).
inline const float *vit_prepare_a_src(int m, int n, int k, const float *a, int lda, const float *out, int ldo,
                                      std::vector<float> &a_copy) {
  const size_t a_span = static_cast<size_t>(m - 1) * static_cast<size_t>(lda) + static_cast<size_t>(k);
  const size_t o_span = static_cast<size_t>(m - 1) * static_cast<size_t>(ldo) + static_cast<size_t>(n);
  const std::uintptr_t a_lo = reinterpret_cast<std::uintptr_t>(a);
  const std::uintptr_t a_hi = a_lo + a_span * sizeof(float);
  const std::uintptr_t o_lo = reinterpret_cast<std::uintptr_t>(out);
  const std::uintptr_t o_hi = o_lo + o_span * sizeof(float);
  if (o_lo < a_hi && a_lo < o_hi) {
    a_copy.assign(a, a + a_span);
    return a_copy.data();
  }
  return a;
}

inline void vit_linear_cpu_fallback_scalar(int m, int n, int k, const float *a, int lda, const float *w,
                                           const float *bias, int act, const float *res, float *out, int ldo) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  std::vector<float> a_copy;
  const float *a_src = vit_prepare_a_src(m, n, k, a, lda, out, ldo, a_copy);
  const int nblocks = (n + 7) / 8;
  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  const int n_threads = std::min(m, std::max(1, std::min(16, hw > 0 ? hw : 4)));
  std::atomic<int> next_row{0};
  auto worker = [&]() {
    for (;;) {
      const int r = next_row.fetch_add(1, std::memory_order_relaxed);
      if (r >= m) break;
      const float *ar = a_src + static_cast<size_t>(r) * static_cast<size_t>(lda);
      const float *rrow = res ? (res + static_cast<size_t>(r) * static_cast<size_t>(ldo)) : nullptr;
      float *orow = out + static_cast<size_t>(r) * static_cast<size_t>(ldo);
      for (int nb = 0; nb < nblocks; ++nb) {
        const int c0 = nb * 8;
        const int cmax = std::min(8, n - c0);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (cmax == 8) {
          const float *w0 = w + static_cast<size_t>(c0 + 0) * static_cast<size_t>(k);
          const float *w1 = w + static_cast<size_t>(c0 + 1) * static_cast<size_t>(k);
          const float *w2 = w + static_cast<size_t>(c0 + 2) * static_cast<size_t>(k);
          const float *w3 = w + static_cast<size_t>(c0 + 3) * static_cast<size_t>(k);
          const float *w4 = w + static_cast<size_t>(c0 + 4) * static_cast<size_t>(k);
          const float *w5 = w + static_cast<size_t>(c0 + 5) * static_cast<size_t>(k);
          const float *w6 = w + static_cast<size_t>(c0 + 6) * static_cast<size_t>(k);
          const float *w7 = w + static_cast<size_t>(c0 + 7) * static_cast<size_t>(k);
          for (int j = 0; j < k; ++j) {
            const float av = ar[j];
            acc[0] += av * w0[j];
            acc[1] += av * w1[j];
            acc[2] += av * w2[j];
            acc[3] += av * w3[j];
            acc[4] += av * w4[j];
            acc[5] += av * w5[j];
            acc[6] += av * w6[j];
            acc[7] += av * w7[j];
          }
        } else {
          for (int c = 0; c < cmax; ++c) {
            const float *wc = w + static_cast<size_t>(c0 + c) * static_cast<size_t>(k);
            float sum = 0.0f;
            for (int j = 0; j < k; ++j) sum += ar[j] * wc[j];
            acc[c] = sum;
          }
        }
        for (int c = 0; c < cmax; ++c) {
          orow[c0 + c] = vit_apply_postop(acc[c], bias, c0 + c, act, rrow);
        }
      }
    }
  };
  if (n_threads <= 1) {
    worker();
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(n_threads - 1));
  for (int t = 1; t < n_threads; ++t) threads.emplace_back(worker);
  worker();
  for (auto &th : threads) th.join();
}

#if XENITHIUM_VIT_CPU_X86_AVX2_DISPATCH
__attribute__((target("avx2,fma"))) inline float vit_hsum_avx2(__m256 v) {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

constexpr int kVitCpuMC = 64;
constexpr int kVitCpuNB = 24;
constexpr int kVitCpuKB = 512;

// N-outer, K-blocked panel microkernel: keeps W panels hot in L2/L3 and the 6 KB accumulator in L1d.
__attribute__((target("avx2,fma"))) inline void vit_cpu_panel_avx2(int r_begin, int r_end, int c0, int cend, int k,
                                                                  const float *a_src, int lda, const float *w,
                                                                  const float *bias, int act, const float *res,
                                                                  float *out, int ldo) {
  const int rows = r_end - r_begin;
  const int cols = cend - c0;
  float buf[kVitCpuMC * kVitCpuNB];
  for (int i = 0; i < rows * cols; ++i) buf[i] = 0.0f;

  for (int k0 = 0; k0 < k; k0 += kVitCpuKB) {
    const int klen = std::min(kVitCpuKB, k - k0);
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
      const float *a0 = a_src + static_cast<size_t>(r_begin + r + 0) * static_cast<size_t>(lda) + k0;
      const float *a1 = a_src + static_cast<size_t>(r_begin + r + 1) * static_cast<size_t>(lda) + k0;
      const float *a2 = a_src + static_cast<size_t>(r_begin + r + 2) * static_cast<size_t>(lda) + k0;
      const float *a3 = a_src + static_cast<size_t>(r_begin + r + 3) * static_cast<size_t>(lda) + k0;
      int cc = 0;
      // 4x3 register-blocked microkernel: 12 YMM accumulators + 3 vw + 1 va = 16 YMM registers.
      for (; cc + 3 <= cols; cc += 3) {
        const float *w0 = w + static_cast<size_t>(c0 + cc + 0) * static_cast<size_t>(k) + k0;
        const float *w1 = w + static_cast<size_t>(c0 + cc + 1) * static_cast<size_t>(k) + k0;
        const float *w2 = w + static_cast<size_t>(c0 + cc + 2) * static_cast<size_t>(k) + k0;
        __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps(), s02 = _mm256_setzero_ps();
        __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps(), s12 = _mm256_setzero_ps();
        __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps(), s22 = _mm256_setzero_ps();
        __m256 s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps(), s32 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= klen; j += 8) {
          const __m256 vw0 = _mm256_loadu_ps(w0 + j);
          const __m256 vw1 = _mm256_loadu_ps(w1 + j);
          const __m256 vw2 = _mm256_loadu_ps(w2 + j);
          __m256 va = _mm256_loadu_ps(a0 + j);
          s00 = _mm256_fmadd_ps(va, vw0, s00);
          s01 = _mm256_fmadd_ps(va, vw1, s01);
          s02 = _mm256_fmadd_ps(va, vw2, s02);
          va = _mm256_loadu_ps(a1 + j);
          s10 = _mm256_fmadd_ps(va, vw0, s10);
          s11 = _mm256_fmadd_ps(va, vw1, s11);
          s12 = _mm256_fmadd_ps(va, vw2, s12);
          va = _mm256_loadu_ps(a2 + j);
          s20 = _mm256_fmadd_ps(va, vw0, s20);
          s21 = _mm256_fmadd_ps(va, vw1, s21);
          s22 = _mm256_fmadd_ps(va, vw2, s22);
          va = _mm256_loadu_ps(a3 + j);
          s30 = _mm256_fmadd_ps(va, vw0, s30);
          s31 = _mm256_fmadd_ps(va, vw1, s31);
          s32 = _mm256_fmadd_ps(va, vw2, s32);
        }
        float acc[4][3] = {
            {vit_hsum_avx2(s00), vit_hsum_avx2(s01), vit_hsum_avx2(s02)},
            {vit_hsum_avx2(s10), vit_hsum_avx2(s11), vit_hsum_avx2(s12)},
            {vit_hsum_avx2(s20), vit_hsum_avx2(s21), vit_hsum_avx2(s22)},
            {vit_hsum_avx2(s30), vit_hsum_avx2(s31), vit_hsum_avx2(s32)},
        };
        for (; j < klen; ++j) {
          const float fw0 = w0[j], fw1 = w1[j], fw2 = w2[j];
          const float fa0 = a0[j], fa1 = a1[j], fa2 = a2[j], fa3 = a3[j];
          acc[0][0] += fa0 * fw0; acc[0][1] += fa0 * fw1; acc[0][2] += fa0 * fw2;
          acc[1][0] += fa1 * fw0; acc[1][1] += fa1 * fw1; acc[1][2] += fa1 * fw2;
          acc[2][0] += fa2 * fw0; acc[2][1] += fa2 * fw1; acc[2][2] += fa2 * fw2;
          acc[3][0] += fa3 * fw0; acc[3][1] += fa3 * fw1; acc[3][2] += fa3 * fw2;
        }
        for (int i = 0; i < 4; ++i) {
          buf[(r + i) * cols + cc + 0] += acc[i][0];
          buf[(r + i) * cols + cc + 1] += acc[i][1];
          buf[(r + i) * cols + cc + 2] += acc[i][2];
        }
      }
      // Remaining 1..2 columns for these 4 rows.
      for (; cc < cols; ++cc) {
        const float *wc = w + static_cast<size_t>(c0 + cc) * static_cast<size_t>(k) + k0;
        const float *ap[4] = {a0, a1, a2, a3};
        for (int i = 0; i < 4; ++i) {
          __m256 sv = _mm256_setzero_ps();
          int j = 0;
          for (; j + 8 <= klen; j += 8) {
            sv = _mm256_fmadd_ps(_mm256_loadu_ps(ap[i] + j), _mm256_loadu_ps(wc + j), sv);
          }
          float sum = vit_hsum_avx2(sv);
          for (; j < klen; ++j) sum += ap[i][j] * wc[j];
          buf[(r + i) * cols + cc] += sum;
        }
      }
    }
    // Remaining 1..3 rows for all columns.
    for (; r < rows; ++r) {
      const float *ai = a_src + static_cast<size_t>(r_begin + r) * static_cast<size_t>(lda) + k0;
      for (int cc = 0; cc < cols; ++cc) {
        const float *wc = w + static_cast<size_t>(c0 + cc) * static_cast<size_t>(k) + k0;
        __m256 sv = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= klen; j += 8) {
          sv = _mm256_fmadd_ps(_mm256_loadu_ps(ai + j), _mm256_loadu_ps(wc + j), sv);
        }
        float sum = vit_hsum_avx2(sv);
        for (; j < klen; ++j) sum += ai[j] * wc[j];
        buf[r * cols + cc] += sum;
      }
    }
  }

  for (int r = 0; r < rows; ++r) {
    float *orow = out + static_cast<size_t>(r_begin + r) * static_cast<size_t>(ldo) + c0;
    const float *rrow = res ? (res + static_cast<size_t>(r_begin + r) * static_cast<size_t>(ldo)) : nullptr;
    for (int cc = 0; cc < cols; ++cc) {
      orow[cc] = vit_apply_postop(buf[r * cols + cc], bias, c0 + cc, act, rrow);
    }
  }
}

inline void vit_linear_cpu_fallback_avx2(int m, int n, int k, const float *a, int lda, const float *w,
                                         const float *bias, int act, const float *res, float *out, int ldo) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  std::vector<float> a_copy;
  const float *a_src = vit_prepare_a_src(m, n, k, a, lda, out, ldo, a_copy);

  const int m_tiles = (m + kVitCpuMC - 1) / kVitCpuMC;
  const int n_tiles = (n + kVitCpuNB - 1) / kVitCpuNB;
  const int total_tiles = m_tiles * n_tiles;
  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  const int n_threads = std::min(total_tiles, std::max(1, std::min(64, hw > 0 ? hw : 4)));
  std::atomic<int> next_tile{0};

  auto worker = [&]() {
    for (;;) {
      const int tid = next_tile.fetch_add(1, std::memory_order_relaxed);
      if (tid >= total_tiles) break;
      // N-outer scheduling so threads keep each W panel resident across M tiles.
      const int nti = tid / m_tiles;
      const int mti = tid % m_tiles;
      const int r0 = mti * kVitCpuMC;
      const int r_end = std::min(r0 + kVitCpuMC, m);
      const int c0 = nti * kVitCpuNB;
      const int cend = std::min(c0 + kVitCpuNB, n);
      vit_cpu_panel_avx2(r0, r_end, c0, cend, k, a_src, lda, w, bias, act, res, out, ldo);
    }
  };

  if (n_threads <= 1) {
    worker();
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(n_threads - 1));
  for (int t = 1; t < n_threads; ++t) threads.emplace_back(worker);
  worker();
  for (auto &th : threads) th.join();
}

// N-outer, K-blocked AVX-512F panel microkernel: 4x6 ZMM blocking (24 acc + 6 vw + 1 va = 31/32 ZMM regs).
__attribute__((target("avx512f"))) inline void vit_cpu_panel_avx512(int r_begin, int r_end, int c0, int cend, int k,
                                                                    const float *a_src, int lda, const float *w,
                                                                    const float *bias, int act, const float *res,
                                                                    float *out, int ldo) {
  const int rows = r_end - r_begin;
  const int cols = cend - c0;
  float buf[kVitCpuMC * kVitCpuNB];
  for (int i = 0; i < rows * cols; ++i) buf[i] = 0.0f;

  for (int k0 = 0; k0 < k; k0 += kVitCpuKB) {
    const int klen = std::min(kVitCpuKB, k - k0);
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
      const float *a0 = a_src + static_cast<size_t>(r_begin + r + 0) * static_cast<size_t>(lda) + k0;
      const float *a1 = a_src + static_cast<size_t>(r_begin + r + 1) * static_cast<size_t>(lda) + k0;
      const float *a2 = a_src + static_cast<size_t>(r_begin + r + 2) * static_cast<size_t>(lda) + k0;
      const float *a3 = a_src + static_cast<size_t>(r_begin + r + 3) * static_cast<size_t>(lda) + k0;
      int cc = 0;
      for (; cc + 6 <= cols; cc += 6) {
        const float *w0 = w + static_cast<size_t>(c0 + cc + 0) * static_cast<size_t>(k) + k0;
        const float *w1 = w + static_cast<size_t>(c0 + cc + 1) * static_cast<size_t>(k) + k0;
        const float *w2 = w + static_cast<size_t>(c0 + cc + 2) * static_cast<size_t>(k) + k0;
        const float *w3 = w + static_cast<size_t>(c0 + cc + 3) * static_cast<size_t>(k) + k0;
        const float *w4 = w + static_cast<size_t>(c0 + cc + 4) * static_cast<size_t>(k) + k0;
        const float *w5 = w + static_cast<size_t>(c0 + cc + 5) * static_cast<size_t>(k) + k0;
        __m512 s00 = _mm512_setzero_ps(), s01 = _mm512_setzero_ps(), s02 = _mm512_setzero_ps();
        __m512 s03 = _mm512_setzero_ps(), s04 = _mm512_setzero_ps(), s05 = _mm512_setzero_ps();
        __m512 s10 = _mm512_setzero_ps(), s11 = _mm512_setzero_ps(), s12 = _mm512_setzero_ps();
        __m512 s13 = _mm512_setzero_ps(), s14 = _mm512_setzero_ps(), s15 = _mm512_setzero_ps();
        __m512 s20 = _mm512_setzero_ps(), s21 = _mm512_setzero_ps(), s22 = _mm512_setzero_ps();
        __m512 s23 = _mm512_setzero_ps(), s24 = _mm512_setzero_ps(), s25 = _mm512_setzero_ps();
        __m512 s30 = _mm512_setzero_ps(), s31 = _mm512_setzero_ps(), s32 = _mm512_setzero_ps();
        __m512 s33 = _mm512_setzero_ps(), s34 = _mm512_setzero_ps(), s35 = _mm512_setzero_ps();
        int j = 0;
        for (; j + 16 <= klen; j += 16) {
          const __m512 vw0 = _mm512_loadu_ps(w0 + j);
          const __m512 vw1 = _mm512_loadu_ps(w1 + j);
          const __m512 vw2 = _mm512_loadu_ps(w2 + j);
          const __m512 vw3 = _mm512_loadu_ps(w3 + j);
          const __m512 vw4 = _mm512_loadu_ps(w4 + j);
          const __m512 vw5 = _mm512_loadu_ps(w5 + j);
          __m512 va = _mm512_loadu_ps(a0 + j);
          s00 = _mm512_fmadd_ps(va, vw0, s00); s01 = _mm512_fmadd_ps(va, vw1, s01); s02 = _mm512_fmadd_ps(va, vw2, s02);
          s03 = _mm512_fmadd_ps(va, vw3, s03); s04 = _mm512_fmadd_ps(va, vw4, s04); s05 = _mm512_fmadd_ps(va, vw5, s05);
          va = _mm512_loadu_ps(a1 + j);
          s10 = _mm512_fmadd_ps(va, vw0, s10); s11 = _mm512_fmadd_ps(va, vw1, s11); s12 = _mm512_fmadd_ps(va, vw2, s12);
          s13 = _mm512_fmadd_ps(va, vw3, s13); s14 = _mm512_fmadd_ps(va, vw4, s14); s15 = _mm512_fmadd_ps(va, vw5, s15);
          va = _mm512_loadu_ps(a2 + j);
          s20 = _mm512_fmadd_ps(va, vw0, s20); s21 = _mm512_fmadd_ps(va, vw1, s21); s22 = _mm512_fmadd_ps(va, vw2, s22);
          s23 = _mm512_fmadd_ps(va, vw3, s23); s24 = _mm512_fmadd_ps(va, vw4, s24); s25 = _mm512_fmadd_ps(va, vw5, s25);
          va = _mm512_loadu_ps(a3 + j);
          s30 = _mm512_fmadd_ps(va, vw0, s30); s31 = _mm512_fmadd_ps(va, vw1, s31); s32 = _mm512_fmadd_ps(va, vw2, s32);
          s33 = _mm512_fmadd_ps(va, vw3, s33); s34 = _mm512_fmadd_ps(va, vw4, s34); s35 = _mm512_fmadd_ps(va, vw5, s35);
        }
        float acc[4][6] = {
            {_mm512_reduce_add_ps(s00), _mm512_reduce_add_ps(s01), _mm512_reduce_add_ps(s02),
             _mm512_reduce_add_ps(s03), _mm512_reduce_add_ps(s04), _mm512_reduce_add_ps(s05)},
            {_mm512_reduce_add_ps(s10), _mm512_reduce_add_ps(s11), _mm512_reduce_add_ps(s12),
             _mm512_reduce_add_ps(s13), _mm512_reduce_add_ps(s14), _mm512_reduce_add_ps(s15)},
            {_mm512_reduce_add_ps(s20), _mm512_reduce_add_ps(s21), _mm512_reduce_add_ps(s22),
             _mm512_reduce_add_ps(s23), _mm512_reduce_add_ps(s24), _mm512_reduce_add_ps(s25)},
            {_mm512_reduce_add_ps(s30), _mm512_reduce_add_ps(s31), _mm512_reduce_add_ps(s32),
             _mm512_reduce_add_ps(s33), _mm512_reduce_add_ps(s34), _mm512_reduce_add_ps(s35)},
        };
        for (; j < klen; ++j) {
          const float fw[6] = {w0[j], w1[j], w2[j], w3[j], w4[j], w5[j]};
          const float fa[4] = {a0[j], a1[j], a2[j], a3[j]};
          for (int i = 0; i < 4; ++i)
            for (int q = 0; q < 6; ++q) acc[i][q] += fa[i] * fw[q];
        }
        for (int i = 0; i < 4; ++i)
          for (int q = 0; q < 6; ++q) buf[(r + i) * cols + cc + q] += acc[i][q];
      }
      // Remaining 1..5 columns for these 4 rows.
      for (; cc < cols; ++cc) {
        const float *wc = w + static_cast<size_t>(c0 + cc) * static_cast<size_t>(k) + k0;
        const float *ap[4] = {a0, a1, a2, a3};
        for (int i = 0; i < 4; ++i) {
          __m512 sv = _mm512_setzero_ps();
          int j = 0;
          for (; j + 16 <= klen; j += 16) {
            sv = _mm512_fmadd_ps(_mm512_loadu_ps(ap[i] + j), _mm512_loadu_ps(wc + j), sv);
          }
          float sum = _mm512_reduce_add_ps(sv);
          for (; j < klen; ++j) sum += ap[i][j] * wc[j];
          buf[(r + i) * cols + cc] += sum;
        }
      }
    }
    // Remaining 1..3 rows for all columns.
    for (; r < rows; ++r) {
      const float *ai = a_src + static_cast<size_t>(r_begin + r) * static_cast<size_t>(lda) + k0;
      for (int cc = 0; cc < cols; ++cc) {
        const float *wc = w + static_cast<size_t>(c0 + cc) * static_cast<size_t>(k) + k0;
        __m512 sv = _mm512_setzero_ps();
        int j = 0;
        for (; j + 16 <= klen; j += 16) {
          sv = _mm512_fmadd_ps(_mm512_loadu_ps(ai + j), _mm512_loadu_ps(wc + j), sv);
        }
        float sum = _mm512_reduce_add_ps(sv);
        for (; j < klen; ++j) sum += ai[j] * wc[j];
        buf[r * cols + cc] += sum;
      }
    }
  }

  for (int r = 0; r < rows; ++r) {
    float *orow = out + static_cast<size_t>(r_begin + r) * static_cast<size_t>(ldo) + c0;
    const float *rrow = res ? (res + static_cast<size_t>(r_begin + r) * static_cast<size_t>(ldo)) : nullptr;
    for (int cc = 0; cc < cols; ++cc) {
      orow[cc] = vit_apply_postop(buf[r * cols + cc], bias, c0 + cc, act, rrow);
    }
  }
}

inline void vit_linear_cpu_fallback_avx512(int m, int n, int k, const float *a, int lda, const float *w,
                                           const float *bias, int act, const float *res, float *out, int ldo) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  std::vector<float> a_copy;
  const float *a_src = vit_prepare_a_src(m, n, k, a, lda, out, ldo, a_copy);

  const int m_tiles = (m + kVitCpuMC - 1) / kVitCpuMC;
  const int n_tiles = (n + kVitCpuNB - 1) / kVitCpuNB;
  const int total_tiles = m_tiles * n_tiles;
  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  const int n_threads = std::min(total_tiles, std::max(1, std::min(64, hw > 0 ? hw : 4)));
  std::atomic<int> next_tile{0};

  auto worker = [&]() {
    for (;;) {
      const int tid = next_tile.fetch_add(1, std::memory_order_relaxed);
      if (tid >= total_tiles) break;
      const int nti = tid / m_tiles;
      const int mti = tid % m_tiles;
      const int r0 = mti * kVitCpuMC;
      const int r_end = std::min(r0 + kVitCpuMC, m);
      const int c0 = nti * kVitCpuNB;
      const int cend = std::min(c0 + kVitCpuNB, n);
      vit_cpu_panel_avx512(r0, r_end, c0, cend, k, a_src, lda, w, bias, act, res, out, ldo);
    }
  };

  if (n_threads <= 1) {
    worker();
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(n_threads - 1));
  for (int t = 1; t < n_threads; ++t) threads.emplace_back(worker);
  worker();
  for (auto &th : threads) th.join();
}
#endif

inline void vit_linear_cpu_fallback(int m, int n, int k, const float *a, int lda, const float *w, const float *bias,
                                    int act, const float *res, float *out, int ldo) {
#if XENITHIUM_VIT_CPU_X86_AVX2_DISPATCH
  static const bool has_avx512f = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f");
  }();
  if (has_avx512f) {
    vit_linear_cpu_fallback_avx512(m, n, k, a, lda, w, bias, act, res, out, ldo);
    return;
  }
  static const bool has_avx2_fma = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  }();
  if (has_avx2_fma) {
    vit_linear_cpu_fallback_avx2(m, n, k, a, lda, w, bias, act, res, out, ldo);
    return;
  }
#endif
  vit_linear_cpu_fallback_scalar(m, n, k, a, lda, w, bias, act, res, out, ldo);
}

}  // namespace xenithium::kernels
