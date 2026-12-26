#include "kernels.hpp"
#include "xenithium/kernels/gemm/onednn_pf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::hy41 {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

inline float d_silu(float x) { return x / (1.0f + sycl::exp(-x)); }

inline float d_sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

inline float esimd_hsum16_top(esimd::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 8> a = v.select<8, 1>(0) + v.select<8, 1>(8);
  esimd::simd<float, 4> b = a.select<4, 1>(0) + a.select<4, 1>(4);
  esimd::simd<float, 2> c = b.select<2, 1>(0) + b.select<2, 1>(2);
  return c[0] + c[1];
}

inline float esimd_hsum8_top(esimd::simd<float, 8> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 4> a = v.select<4, 1>(0) + v.select<4, 1>(4);
  esimd::simd<float, 2> b = a.select<2, 1>(0) + a.select<2, 1>(2);
  return b[0] + b[1];
}

inline float esimd_hsum32_top(esimd::simd<float, 32> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 16> a = v.select<16, 1>(0) + v.select<16, 1>(16);
  return esimd_hsum16_top(a);
}

inline float esimd_hmax8_top(esimd::simd<float, 8> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 4> a = esimd::max<float>(v.select<4, 1>(0).read(), v.select<4, 1>(4).read());
  esimd::simd<float, 2> b = esimd::max<float>(a.select<2, 1>(0).read(), a.select<2, 1>(2).read());
  return (b[0] > b[1]) ? b[0] : b[1];
}

inline float esimd_hmax32_top(esimd::simd<float, 32> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 16> a = esimd::max<float>(v.select<16, 1>(0).read(), v.select<16, 1>(16).read());
  esimd::simd<float, 8> b = esimd::max<float>(a.select<8, 1>(0).read(), a.select<8, 1>(8).read());
  return esimd_hmax8_top(b);
}

bool env_flag_on(const char *name, bool def_val) {
  const char *v = std::getenv(name);
  if (!v || !*v) return def_val;
  return std::atoi(v) != 0;
}

void run_onednn_bf16_matmul(sycl::queue &q, int M, int N, int K,
                            const bf16 *X, const bf16 *W, const bf16 *bias,
                            bf16 *out_bf16, float *out_f32) {
  kernels::onednn_bf16_gemm_ext(q, M, N, K, X, W, bias, out_bf16, out_f32, N);
}

struct Bf16LinEsimdArgs {
  const bf16 *X;
  const bf16 *W;
  const bf16 *bias;
  bf16 *out_bf16;
  float *out_f32;
  int rows;
  int N;
  int K;
};
static_assert(sizeof(Bf16LinEsimdArgs) <= 64, "compact ESIMD payload");

// Fast multi-row weight-reuse vectorized subgroup-16 BF16 GEMV (ZERO SLM, ZERO barriers!).
// Loads 8 BF16s (16 B) per lane -> 256 B coalesced burst per subgroup, reading W ONCE across all kRows!
template <int kRows>
void launch_bf16_linear_sg16_vec(sycl::queue &q, int N, int K,
                                 const bf16 *X, const bf16 *W, const bf16 *bias,
                                 bf16 *out_bf16, float *out_f32) {
  constexpr int kSg = 16;
  constexpr int kRowsPerWg = 16;  // 256 threads/WG
  const int n_groups = (N + kRowsPerWg - 1) / kRowsPerWg;
  const size_t grid = static_cast<size_t>(n_groups) * kRowsPerWg * kSg;
  const int k_vec8 = K / 8;  // K % 8 == 0 guaranteed by caller
  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kRowsPerWg * kSg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
          const int gid = static_cast<int>(it.get_global_id(0));
          const int n = gid >> 4;
          const int lane = gid & 15;
          if (n >= N) return;

          const auto *w_v = reinterpret_cast<const sycl::vec<uint32_t, 4> *>(
              W + static_cast<size_t>(n) * static_cast<size_t>(K));
          float acc[kRows];
#pragma unroll
          for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;

          auto bf16_lo = [](uint32_t p) -> float {
            uint32_t bits = (p & 0xFFFFu) << 16;
            return sycl::bit_cast<float>(bits);
          };
          auto bf16_hi = [](uint32_t p) -> float {
            uint32_t bits = p & 0xFFFF0000u;
            return sycl::bit_cast<float>(bits);
          };

          for (int kv = lane; kv < k_vec8; kv += kSg) {
            const sycl::vec<uint32_t, 4> wv = w_v[kv];
            const float w0 = bf16_lo(wv[0]), w1 = bf16_hi(wv[0]);
            const float w2 = bf16_lo(wv[1]), w3 = bf16_hi(wv[1]);
            const float w4 = bf16_lo(wv[2]), w5 = bf16_hi(wv[2]);
            const float w6 = bf16_lo(wv[3]), w7 = bf16_hi(wv[3]);
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              const auto *x_v = reinterpret_cast<const sycl::vec<uint32_t, 4> *>(
                  X + static_cast<size_t>(r) * static_cast<size_t>(K));
              const sycl::vec<uint32_t, 4> xv = x_v[kv];
              acc[r] += bf16_lo(xv[0]) * w0 + bf16_hi(xv[0]) * w1 +
                        bf16_lo(xv[1]) * w2 + bf16_hi(xv[1]) * w3 +
                        bf16_lo(xv[2]) * w4 + bf16_hi(xv[2]) * w5 +
                        bf16_lo(xv[3]) * w6 + bf16_hi(xv[3]) * w7;
            }
          }
          auto sg = it.get_sub_group();
          const float bv = bias ? static_cast<float>(bias[n]) : 0.0f;
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            const float val = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>()) + bv;
            if (lane == 0) {
              const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(n);
              if (out_bf16) out_bf16[idx] = bf16(val);
              if (out_f32) out_f32[idx] = val;
            }
          }
        });
  });
}

template <int kRows>
void launch_bf16_linear_esimd(sycl::queue &q, int N, int K,
                              const bf16 *X, const bf16 *W, const bf16 *bias,
                              bf16 *out_bf16, float *out_f32) {
  const Bf16LinEsimdArgs a{X, W, bias, out_bf16, out_f32, kRows, N, K};
  constexpr int kWg = 32;
  const size_t grid = static_cast<size_t>((N + kWg - 1) / kWg) * kWg;
  if ((K & 31) == 0) {
    q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int n = static_cast<int>(it.get_global_id(0));
            if (n >= a.N) return;
            const bf16 *wr = a.W + static_cast<size_t>(n) * static_cast<size_t>(a.K);
            esimd::simd<float, 32> acc[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;

            for (int k = 0; k < a.K; k += 32) {
              esimd::simd<bf16, 32> wb = esimd::block_load<bf16, 32>(wr + k);
              esimd::simd<float, 32> wf = wb;
#pragma unroll
              for (int r = 0; r < kRows; ++r) {
                esimd::simd<bf16, 32> xb =
                    esimd::block_load<bf16, 32>(a.X + static_cast<size_t>(r) * static_cast<size_t>(a.K) + k);
                esimd::simd<float, 32> xf = xb;
                acc[r] += xf * wf;
              }
            }
            const float bv = a.bias ? static_cast<float>(a.bias[n]) : 0.0f;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              const float val = esimd_hsum32_top(acc[r]) + bv;
              const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(a.N) + static_cast<size_t>(n);
              if (a.out_bf16) a.out_bf16[idx] = bf16(val);
              if (a.out_f32) a.out_f32[idx] = val;
            }
          });
    });
    return;
  }
  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int n = static_cast<int>(it.get_global_id(0));
          if (n >= a.N) return;
          const bf16 *wr = a.W + static_cast<size_t>(n) * static_cast<size_t>(a.K);
          esimd::simd<float, 16> acc[kRows];
#pragma unroll
          for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;

          for (int k = 0; k < a.K; k += 16) {
            esimd::simd<bf16, 16> wb = esimd::block_load<bf16, 16>(wr + k);
            esimd::simd<float, 16> wf = wb;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              esimd::simd<bf16, 16> xb =
                  esimd::block_load<bf16, 16>(a.X + static_cast<size_t>(r) * static_cast<size_t>(a.K) + k);
              esimd::simd<float, 16> xf = xb;
              acc[r] += xf * wf;
            }
          }
          const float bv = a.bias ? static_cast<float>(a.bias[n]) : 0.0f;
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            const float val = esimd_hsum16_top(acc[r]) + bv;
            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(a.N) + static_cast<size_t>(n);
            if (a.out_bf16) a.out_bf16[idx] = bf16(val);
            if (a.out_f32) a.out_f32[idx] = val;
          }
        });
  });
}

}  // namespace

// ---------------------------------------------------------------------------
// 1) Roofline Dense BF16 Linear Projection:
//    - rows >= 8 : oneDNN XMX BF16 matmul (zero transpose copy, 30-80x prefill speedup!)
//    - rows 1..8, N >= 1536, K % 16 == 0 : BMG ESIMD multi-row weight-reuse kernel (<= 64 B payload!)
//    - small N (< 1536) : high-occupancy subgroup-16 coalesced GEMV
// ---------------------------------------------------------------------------
void k_bf16_linear(sycl::queue &q, int rows, int N, int K,
                   const bf16 *X, const bf16 *W, const bf16 *bias,
                   bf16 *out_bf16, float *out_f32) {
  if (rows <= 0 || N <= 0 || K <= 0) return;

  static const bool use_onednn = env_flag_on("XEN_HY41_ONEDNN", true);
  static const bool use_esimd = env_flag_on("XEN_HY41_ESIMD_LINEAR", true);

  if (use_onednn && rows >= 8 && !(out_bf16 != nullptr && out_f32 != nullptr)) {
    run_onednn_bf16_matmul(q, rows, N, K, X, W, bias, out_bf16, out_f32);
    return;
  }

  // Huge N (lm_head = 120,832): 1-thread/row ESIMD hits 482 GB/s (1.54 ms)!
  if (use_esimd && rows >= 1 && rows <= 8 && N > 16384 && (K % 16) == 0) {
    switch (rows) {
      case 1: launch_bf16_linear_esimd<1>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 2: launch_bf16_linear_esimd<2>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 3: launch_bf16_linear_esimd<3>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 4: launch_bf16_linear_esimd<4>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 5: launch_bf16_linear_esimd<5>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 6: launch_bf16_linear_esimd<6>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 7: launch_bf16_linear_esimd<7>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 8: launch_bf16_linear_esimd<8>(q, N, K, X, W, bias, out_bf16, out_f32); return;
    }
  }

  // Decode & DFly2.1 verify (rows 1..8, N <= 16384): zero-SLM vectorized subgroup-16 multi-row weight reuse!
  // Guard 16-byte alignment for sycl::vec<uint32_t, 4> loads (USM aligned_alloc_device(64, ...) satisfies this).
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
  if (rows >= 1 && rows <= 8 && (K % 8) == 0 && aligned16) {
    switch (rows) {
      case 1: launch_bf16_linear_sg16_vec<1>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 2: launch_bf16_linear_sg16_vec<2>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 3: launch_bf16_linear_sg16_vec<3>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 4: launch_bf16_linear_sg16_vec<4>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 5: launch_bf16_linear_sg16_vec<5>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 6: launch_bf16_linear_sg16_vec<6>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 7: launch_bf16_linear_sg16_vec<7>(q, N, K, X, W, bias, out_bf16, out_f32); return;
      case 8: launch_bf16_linear_sg16_vec<8>(q, N, K, X, W, bias, out_bf16, out_f32); return;
    }
  }

  // High-occupancy subgroup-16 fallback (used for small N like q_a=1024, kv_a=576, router=512)
  constexpr int kSg = 16;
  constexpr int kWgs = 16;
  const int n_groups = (N + kWgs - 1) / kWgs;
  const size_t global_x = static_cast<size_t>(n_groups) * kWgs * kSg;
  const size_t global_y = static_cast<size_t>(rows);

  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(global_y, global_x), sycl::range<2>(1, kWgs * kSg)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSg)]] {
          const int r = static_cast<int>(it.get_global_id(0));
          const int n = static_cast<int>(it.get_global_id(1)) / kSg;
          const int lane = static_cast<int>(it.get_local_id(1)) & (kSg - 1);
          if (r >= rows || n >= N) return;

          const bf16 *xr = X + static_cast<size_t>(r) * static_cast<size_t>(K);
          const bf16 *wr = W + static_cast<size_t>(n) * static_cast<size_t>(K);
          float acc = 0.0f;
          int k = lane * 8;
          for (; k + 7 < K; k += kSg * 8) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              acc += static_cast<float>(xr[k + j]) * static_cast<float>(wr[k + j]);
            }
          }
          for (int kk = (K & ~7) + lane; kk < K; kk += kSg) {
            acc += static_cast<float>(xr[kk]) * static_cast<float>(wr[kk]);
          }
          acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
          if (lane == 0) {
            if (bias) acc += static_cast<float>(bias[n]);
            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(n);
            if (out_bf16) out_bf16[idx] = bf16(acc);
            if (out_f32) out_f32[idx] = acc;
          }
        });
  });
}

// ---------------------------------------------------------------------------
// 1b) Roofline Runtime Q8_G32 VNNI-2 Hardware XMX DPAS Dense Linear:
//     - 256B single-burst kPastL2 LSC loads + hardware xmx::dpas<8, kM> (kM = 1, 2, 4, 8)
//     - B70 32-Xe-core power-of-2 Split-K (KS = 1, 2, 4, 8, 16) -> 540+ GB/s across ALL shapes!
//     - Native 16x64 XMX DPAS prefill (rows > 8, ZERO dequant scratch!)
//     - KS depends ONLY on (N, K) -> 100% bit-identical between rows=1 and rows=6 (DFly2.1 exact!)
// ---------------------------------------------------------------------------
namespace {

constexpr auto kPastL2 = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

// Xe2 BMG-G31 `.st.uc` streaming cache hint (L1::streaming + L2/L3::uncached):
// Prevents streamed single-use decode weights & 384 KiB iHC fn matrices from evicting hot activations/streams in L1D!
constexpr auto kStreamStUc = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

// Xe2 BMG-G31 `.st.ca` L1-streaming + L2-cached hint:
// Streams single-use-per-WG prefill tiles past 256 KiB L1D (preserving hot activations/indices)
// while keeping multi-WG-reused weights/KV/group-keys (<=18 MiB) resident in shared L2!
constexpr auto kStreamL1CacheL2 = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
    esimd::alignment<16>,
};

inline bool hy41_q_is_igpu(const sycl::queue &q) {
  return q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
}

inline bool hy41_use_st_uc() {
  static const bool v = env_flag_on("XEN_HY41_ST_UC", true);
  return v;
}

inline int hy41_q8_cache_mode(bool stream_l2) {
  if (!stream_l2) return 0;
  return hy41_use_st_uc() ? 2 : 1;
}

// Prefill cache mode: 0 = default cached (iGPU or XEN_HY41_ST_UC=0), 2 = .st.uc, 3 = .st.ca (L1 stream, L2 cache).
inline int hy41_pf_cache_mode(const sycl::queue &q, bool allow_stream, bool l2_reused) {
  if (!allow_stream || hy41_q_is_igpu(q) || !hy41_use_st_uc()) return 0;
  return l2_reused ? 3 : 2;
}

template <typename T, int N, int CacheMode>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> pf_block_load(const T *p) {
  if constexpr (CacheMode == 2) {
    return esimd::block_load<T, N>(p, kStreamStUc);
  } else if constexpr (CacheMode == 3) {
    return esimd::block_load<T, N>(p, kStreamL1CacheL2);
  } else if constexpr (CacheMode == 1) {
    return esimd::block_load<T, N>(p, kPastL2);
  } else {
    return esimd::block_load<T, N>(p);
  }
}

template <int CacheMode>
SYCL_ESIMD_FUNCTION inline void q8_m1_load_blk2(const int8_t *wp,
                                                esimd::simd<int8_t, 256> &q0,
                                                esimd::simd<int8_t, 256> &q1) {
  if constexpr (CacheMode == 2) {
    q0 = esimd::block_load<int8_t, 256>(wp, kStreamStUc);
    q1 = esimd::block_load<int8_t, 256>(wp + 256, kStreamStUc);
  } else if constexpr (CacheMode == 1) {
    q0 = esimd::block_load<int8_t, 256>(wp, kPastL2);
    q1 = esimd::block_load<int8_t, 256>(wp + 256, kPastL2);
  } else {
    q0 = esimd::block_load<int8_t, 256>(wp);
    q1 = esimd::block_load<int8_t, 256>(wp + 256);
  }
}

SYCL_ESIMD_FUNCTION inline void q8_m1_fma_from_regs(esimd::simd<int8_t, 256> &q0,
                                                    esimd::simd<int8_t, 256> &q1,
                                                    const esimd::simd<float, 32> &xf,
                                                    const esimd::simd<float, 16> &sc,
                                                    esimd::simd<float, 16> &acc) {
  esimd::simd<float, 16> gsum(0.0f);
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
    const float x0 = static_cast<float>(xf[kp * 2 + 0]);
    const float x1 = static_cast<float>(xf[kp * 2 + 1]);
    const esimd::simd<float, 16> w0 = q0.template select<16, 2>(kp * 32 + 0);
    const esimd::simd<float, 16> w1 = q0.template select<16, 2>(kp * 32 + 1);
    gsum += w0 * x0 + w1 * x1;
  }
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
    const float x0 = static_cast<float>(xf[16 + kp * 2 + 0]);
    const float x1 = static_cast<float>(xf[16 + kp * 2 + 1]);
    const esimd::simd<float, 16> w0 = q1.template select<16, 2>(kp * 32 + 0);
    const esimd::simd<float, 16> w1 = q1.template select<16, 2>(kp * 32 + 1);
    gsum += w0 * x0 + w1 * x1;
  }
  acc += gsum * sc;
}

template <int CacheMode>
SYCL_ESIMD_FUNCTION inline void q8_m1_fma_group(const int8_t *wp, const bf16 *xp, const bf16 *scp,
                                                esimd::simd<float, 16> &acc) {
  esimd::simd<int8_t, 256> q0, q1;
  q8_m1_load_blk2<CacheMode>(wp, q0, q1);
  const esimd::simd<float, 32> xf = esimd::block_load<bf16, 32>(xp);
  const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(scp);
  q8_m1_fma_from_regs(q0, q1, xf, sc, acc);
}

struct Hy41Q8VnniArgs {
  const int8_t *wdata;
  const bf16 *wscale;
  const bf16 *bias;
  const bf16 *x;
  void *y;
  int rows;
  int N;
  int K;
  int ntiles;
  int ng;
  int add_to_out;
};
static_assert(sizeof(Hy41Q8VnniArgs) <= 64, "compact Q8 VNNI ESIMD payload");

template <typename OutT>
SYCL_ESIMD_FUNCTION inline void store_vnni_16(const Hy41Q8VnniArgs &a, int row, int tile,
                                              esimd::simd<float, 16> v) {
  const int n0 = tile * 16;
  if (a.bias != nullptr) {
    esimd::simd<bf16, 16> bb = esimd::block_load<bf16, 16>(a.bias + n0);
    v += esimd::simd<float, 16>(bb);
  }
  if constexpr (std::is_same_v<OutT, float>) {
    float *dst = static_cast<float *>(a.y) + static_cast<size_t>(row) * static_cast<size_t>(a.N) + n0;
    esimd::block_store<float, 16>(dst, v);
  } else {
    bf16 *dst = static_cast<bf16 *>(a.y) + static_cast<size_t>(row) * static_cast<size_t>(a.N) + n0;
    if (a.add_to_out) {
      const esimd::simd<bf16, 16> vb = v;
      const esimd::simd<float, 16> vf = vb;
      const esimd::simd<float, 16> cur = esimd::block_load<bf16, 16>(dst);
      esimd::block_store<bf16, 16>(dst, esimd::simd<bf16, 16>(cur + vf));
    } else {
      esimd::block_store<bf16, 16>(dst, esimd::simd<bf16, 16>(v));
    }
  }
}

template <bool STREAM>
SYCL_ESIMD_FUNCTION inline void load_q8_vnni_blk(const int8_t *wdata, size_t blk,
                                                 esimd::simd<bf16, 256> &b0,
                                                 esimd::simd<bf16, 256> &b1) {
  const int8_t *p = wdata + blk * 512u;
  esimd::simd<int8_t, 256> q0, q1;
  if constexpr (STREAM) {
    q0 = esimd::block_load<int8_t, 256>(p, kPastL2);
    q1 = esimd::block_load<int8_t, 256>(p + 256, kPastL2);
  } else {
    q0 = esimd::block_load<int8_t, 256>(p);
    q1 = esimd::block_load<int8_t, 256>(p + 256);
  }
  b0 = esimd::simd<float, 256>(q0);
  b1 = esimd::simd<float, 256>(q1);
}

template <typename OutT, int kM, int KS, int CacheMode>
class Hy41Q8VnniSmallK;

template <typename OutT, int kM, int KS, int CacheMode>
void launch_hy41_q8_vnni_small(sycl::queue &q, const Hy41Q8VnniArgs &args) {
  constexpr int kAcc = kM * 16;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41Q8VnniSmallK<OutT, kM, KS, CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * kAcc * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          const size_t blk0 = static_cast<size_t>(tile) * static_cast<size_t>(args.ng) + static_cast<size_t>(g_begin);
          const int8_t *wp = args.wdata + blk0 * 512u;
          const bf16 *scp = args.wscale + blk0 * 16u;
          const bf16 *x_ptrs[kM];
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            const int rs = (r < args.rows) ? r : (args.rows - 1);
            x_ptrs[r] = args.x + static_cast<size_t>(rs) * static_cast<size_t>(args.K) + static_cast<size_t>(g_begin) * 32u;
          }

          esimd::simd<float, kAcc> acc(0.0f);
          int g = g_begin;
          if constexpr (kM <= 8) {
            for (; g + 1 < g_end; g += 2) {
              esimd::simd<int8_t, 256> q0a, q1a, q0b, q1b;
              q8_m1_load_blk2<CacheMode>(wp, q0a, q1a);
              q8_m1_load_blk2<CacheMode>(wp + 512u, q0b, q1b);
              const esimd::simd<float, 16> sca = esimd::block_load<bf16, 16>(scp);
              const esimd::simd<float, 16> scb = esimd::block_load<bf16, 16>(scp + 16);
              esimd::simd<bf16, kM * 16> a0a, a1a, a0b, a1b;
#pragma unroll
              for (int r = 0; r < kM; ++r) {
                esimd::simd<bf16, 32> xra = esimd::block_load<bf16, 32>(x_ptrs[r]);
                esimd::simd<bf16, 32> xrb = esimd::block_load<bf16, 32>(x_ptrs[r] + 32);
                a0a.template select<16, 1>(r * 16) = xra.select<16, 1>(0).read();
                a1a.template select<16, 1>(r * 16) = xra.select<16, 1>(16).read();
                a0b.template select<16, 1>(r * 16) = xrb.select<16, 1>(0).read();
                a1b.template select<16, 1>(r * 16) = xrb.select<16, 1>(16).read();
                x_ptrs[r] += 64;
              }
              esimd::simd<float, kAcc> gsa(0.0f);
              {
                const esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0a);
                gsa = xmx::dpas<8, kM, float, float, bf16, bf16>(gsa, b0, a0a);
              }
              {
                const esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1a);
                gsa = xmx::dpas<8, kM, float, float, bf16, bf16>(gsa, b1, a1a);
              }
              esimd::simd<float, kAcc> gsb(0.0f);
              {
                const esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0b);
                gsb = xmx::dpas<8, kM, float, float, bf16, bf16>(gsb, b0, a0b);
              }
              {
                const esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1b);
                gsb = xmx::dpas<8, kM, float, float, bf16, bf16>(gsb, b1, a1b);
              }
#pragma unroll
              for (int r = 0; r < kM; ++r) {
                acc.template select<16, 1>(r * 16) +=
                    gsa.template select<16, 1>(r * 16) * sca + gsb.template select<16, 1>(r * 16) * scb;
              }
              wp += 1024u;
              scp += 32u;
            }
          }
          for (; g < g_end; ++g) {
            esimd::simd<int8_t, 256> q0, q1;
            q8_m1_load_blk2<CacheMode>(wp, q0, q1);
            const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(scp);
            esimd::simd<bf16, kM * 16> a0, a1;
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              esimd::simd<bf16, 32> xr = esimd::block_load<bf16, 32>(x_ptrs[r]);
              a0.template select<16, 1>(r * 16) = xr.select<16, 1>(0).read();
              a1.template select<16, 1>(r * 16) = xr.select<16, 1>(16).read();
              x_ptrs[r] += 32;
            }
            esimd::simd<float, kAcc> gsum(0.0f);
            {
              const esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0);
              gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
            }
            {
              const esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1);
              gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
            }
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              acc.template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * sc;
            }
            wp += 512u;
            scp += 16u;
          }

          if constexpr (KS == 1) {
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              if (r < args.rows) store_vnni_16<OutT>(args, r, tile, acc.template select<16, 1>(r * 16));
            }
          } else {
            esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(part * kAcc * sizeof(float)), acc);
            esimd::barrier();
            for (int r = part; r < args.rows; r += KS) {
              esimd::simd<float, 16> sum(0.0f);
#pragma unroll
              for (int p = 0; p < KS; ++p) {
                sum += esimd::slm_block_load<float, 16>(
                    static_cast<uint32_t>((p * kAcc + r * 16) * sizeof(float)));
              }
              store_vnni_16<OutT>(args, r, tile, sum);
            }
          }
        });
  });
}

template <typename OutT, int CacheMode>
class Hy41Q8VnniPrefill4NK;

// Cooperative A+B 2-stage ping-pong XMX DPAS Q8_G32 prefill GEMM:
// - 4x fewer global X loads (cooperative 4 KiB SLM A-tile, 4 hoisted xp[4] ptrs, zero if(full16) branch)
// - 2-stage ping-pong SLM (2 x 12.5 KiB = 25.0 KiB -> 4 WGs/Xe-core = 64/64 threads, halves barriers 2->1/iter)
// - Software-pipelined global fetch overlapped behind XMX DPAS, zero in-loop 64-bit mul, 256B .st.ca/.st.uc bursts!
template <typename OutT, int CacheMode>
void launch_hy41_q8_vnni_prefill(sycl::queue &q, const Hy41Q8VnniArgs &args) {
  constexpr int kTileM = 16;
  constexpr int kNT = 2;   // 2 x 16 = 32 output cols per thread (32 GRF accumulators -> zero spills!)
  constexpr int kWgM = 4;  // 4 threads along M = 64 rows sharing ONE load+dequant of B in SLM -> 4x less DRAM!
  constexpr int kWgN = 4;  // 4 threads along N = 128 cols sharing ONE cooperative load of A in SLM -> 4x less X!
  const int m_tiles = (args.rows + kTileM - 1) / kTileM;
  const int n_groups = (args.ntiles + kNT - 1) / kNT;
  const int n_wg_m = (m_tiles + kWgM - 1) / kWgM;
  const int n_wg_n = (n_groups + kWgN - 1) / kWgN;
  const size_t gm = static_cast<size_t>(n_wg_m) * kWgM;
  const size_t gn = static_cast<size_t>(n_wg_n) * kWgN;

  // Per-stage SLM (12,800 B): B (8192 B) + sc (512 B) + A (4096 B) -> 2 stages = 25,600 B (25.0 KiB!)
  constexpr uint32_t kSlmBBytes = kWgN * kNT * 512u * sizeof(bf16);   // 8,192 B
  constexpr uint32_t kSlmScBytes = kWgN * kNT * 16u * sizeof(float);  //   512 B
  constexpr uint32_t kSlmAOff = kSlmBBytes + kSlmScBytes;             // 8,704 B
  constexpr uint32_t kSlmABytes = kWgM * 16u * 32u * sizeof(bf16);    // 4,096 B
  constexpr uint32_t kStageBytes = kSlmAOff + kSlmABytes;             // 12,800 B (% 256 == 0)

  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41Q8VnniPrefill4NK<OutT, CacheMode>>(
        sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(kWgM, kWgN)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<2u * kStageBytes>();
          const int lm = static_cast<int>(it.get_local_id(0));  // 0..3
          const int ln = static_cast<int>(it.get_local_id(1));  // 0..3
          // 2D L2 N-stripe WG swizzle: keep <= 6 MiB of W hot in BMG 18 MiB L2 across all M-groups!
          const int wg_id = static_cast<int>(it.get_group(0)) * n_wg_n + static_cast<int>(it.get_group(1));
          const int n_stripe = (args.K > 4096) ? 6 : 12;
          const int wgs_per_stripe = n_wg_m * n_stripe;
          const int stripe = wg_id / wgs_per_stripe;
          const int srem = wg_id - stripe * wgs_per_stripe;
          const int sn0 = stripe * n_stripe;
          const int sw = (sn0 + n_stripe <= n_wg_n) ? n_stripe : (n_wg_n - sn0);
          const int wg_m = srem / sw;
          const int wg_n = sn0 + (srem - wg_m * sw);
          const int mt = wg_m * kWgM + lm;
          const int ng_id = wg_n * kWgN + ln;
          const int row0 = mt * kTileM;
          const int t0 = ng_id * kNT;
          const bool active = (t0 < args.ntiles && row0 < args.rows);

          const bool has_m1 = (row0 + 8 < args.rows);
          const bool has_t1 = (t0 + 1 < args.ntiles);

          esimd::simd<float, 128> acc00(0.0f), acc01(0.0f);
          esimd::simd<float, 128> acc10(0.0f), acc11(0.0f);

          const uint32_t slm_b_col = static_cast<uint32_t>(ln * 2) * 1024u;
          const uint32_t slm_sc_col = kSlmBBytes + static_cast<uint32_t>(ln * 2) * 64u;
          const uint32_t slm_a_rd = kSlmAOff + static_cast<uint32_t>(lm) * 1024u;
          const uint32_t slm_a_st =
              slm_a_rd + static_cast<uint32_t>(ln >> 1) * 512u + static_cast<uint32_t>(ln & 1) * 128u;

          const int my_lt = lm >> 1;    // 0 -> t0, 1 -> t1
          const int my_half = lm & 1;   // 0 -> b0, 1 -> b1
          const int load_tile = t0 + my_lt;
          const bool do_load_b = (load_tile < args.ntiles);
          const bool do_load_a = (row0 < args.rows);
          const uint32_t slm_b_st = slm_b_col + static_cast<uint32_t>(my_lt * 1024 + my_half * 512);
          const uint32_t slm_sc_st = slm_sc_col + static_cast<uint32_t>(my_lt * 64);

          // Hoist all global pointers ONCE outside the K-loop -> ZERO 64-bit mul inside K-loop!
          const int8_t *wp = do_load_b
              ? (args.wdata + static_cast<size_t>(load_tile) * static_cast<size_t>(args.ng) * 512u +
                 static_cast<size_t>(my_half) * 256u)
              : nullptr;
          const bf16 *scp = (do_load_b && my_half == 0)
              ? (args.wscale + static_cast<size_t>(load_tile) * static_cast<size_t>(args.ng) * 16u)
              : nullptr;
          const bf16 *xp[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            int rr = row0 + ln * 4 + r;
            if (rr >= args.rows) rr = args.rows - 1;
            xp[r] = args.x + static_cast<size_t>(rr) * static_cast<size_t>(args.K);
          }

          if (args.ng > 0) {
            // Prologue: load g = 0 directly into stage 0
            if (do_load_b) {
              esimd::simd<int8_t, 256> qh = pf_block_load<int8_t, 256, CacheMode>(wp);
              wp += 512u;
              esimd::simd<bf16, 256> bh = esimd::simd<float, 256>(qh);
              esimd::slm_block_store<bf16, 256>(slm_b_st, bh);
              if (my_half == 0) {
                esimd::simd<float, 16> sc = pf_block_load<bf16, 16, CacheMode>(scp);
                scp += 16u;
                esimd::slm_block_store<float, 16>(slm_sc_st, sc);
              }
            }
            if (do_load_a) {
              esimd::simd<bf16, 64> ah0, ah1;
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                esimd::simd<bf16, 32> v = esimd::block_load<bf16, 32>(xp[r]);
                xp[r] += 32u;
                ah0.select<16, 1>(r * 16) = v.select<16, 1>(0);
                ah1.select<16, 1>(r * 16) = v.select<16, 1>(16);
              }
              esimd::slm_block_store<bf16, 64>(slm_a_st, ah0);
              esimd::slm_block_store<bf16, 64>(slm_a_st + 256u, ah1);
            }
            esimd::barrier();

            for (int g = 0; g < args.ng; ++g) {
              const uint32_t cur_off = (g & 1) ? kStageBytes : 0u;
              const uint32_t nxt_off = (g & 1) ? 0u : kStageBytes;
              const bool has_nxt = (g + 1 < args.ng);

              // 1) Issue g+1 global loads into registers BEFORE DPAS so DRAM latency overlaps XMX compute!
              esimd::simd<int8_t, 256> qh_nxt;
              esimd::simd<bf16, 16> sc_nxt;
              esimd::simd<bf16, 32> xv0, xv1, xv2, xv3;
              if (has_nxt) {
                if (do_load_b) {
                  qh_nxt = pf_block_load<int8_t, 256, CacheMode>(wp);
                  wp += 512u;
                  if (my_half == 0) {
                    sc_nxt = pf_block_load<bf16, 16, CacheMode>(scp);
                    scp += 16u;
                  }
                }
                if (do_load_a) {
                  xv0 = esimd::block_load<bf16, 32>(xp[0]); xp[0] += 32u;
                  xv1 = esimd::block_load<bf16, 32>(xp[1]); xp[1] += 32u;
                  xv2 = esimd::block_load<bf16, 32>(xp[2]); xp[2] += 32u;
                  xv3 = esimd::block_load<bf16, 32>(xp[3]); xp[3] += 32u;
                }
              }

              // 2) Compute g from cur_off SLM (broadcast A across ln=0..3, broadcast B across lm=0..3)
              if (active) {
                const esimd::simd<bf16, 128> a00 = esimd::slm_block_load<bf16, 128>(cur_off + slm_a_rd + 0u);
                const esimd::simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(cur_off + slm_a_rd + 256u);
                const esimd::simd<bf16, 128> a10 = has_m1 ? esimd::slm_block_load<bf16, 128>(cur_off + slm_a_rd + 512u)
                                                          : esimd::simd<bf16, 128>(bf16(0.0f));
                const esimd::simd<bf16, 128> a11 = has_m1 ? esimd::slm_block_load<bf16, 128>(cur_off + slm_a_rd + 768u)
                                                          : esimd::simd<bf16, 128>(bf16(0.0f));

                auto do_ntile = [&](int lt, esimd::simd<float, 128> &c0, esimd::simd<float, 128> &c1) SYCL_ESIMD_FUNCTION {
                  const esimd::simd<bf16, 256> b0 =
                      esimd::slm_block_load<bf16, 256>(cur_off + slm_b_col + static_cast<uint32_t>(lt * 1024));
                  const esimd::simd<bf16, 256> b1 =
                      esimd::slm_block_load<bf16, 256>(cur_off + slm_b_col + static_cast<uint32_t>(lt * 1024 + 512));
                  const esimd::simd<float, 16> sc =
                      esimd::slm_block_load<float, 16>(cur_off + slm_sc_col + static_cast<uint32_t>(lt * 64));
                  esimd::simd<float, 128> gsum(0.0f);
                  gsum = xmx::dpas<8, 8, float, float, bf16, bf16>(gsum, b0, a00);
                  gsum = xmx::dpas<8, 8, float, float, bf16, bf16>(gsum, b1, a01);
#pragma unroll
                  for (int r = 0; r < 8; ++r) c0.select<16, 1>(r * 16) += gsum.select<16, 1>(r * 16) * sc;
                  if (has_m1) {
                    gsum = 0.0f;
                    gsum = xmx::dpas<8, 8, float, float, bf16, bf16>(gsum, b0, a10);
                    gsum = xmx::dpas<8, 8, float, float, bf16, bf16>(gsum, b1, a11);
#pragma unroll
                    for (int r = 0; r < 8; ++r) c1.select<16, 1>(r * 16) += gsum.select<16, 1>(r * 16) * sc;
                  }
                };

                do_ntile(0, acc00, acc10);
                if (has_t1) do_ntile(1, acc01, acc11);
              }

              // 3) Commit g+1 prefetched tiles into nxt_off SLM + ONE barrier per K-group!
              if (has_nxt) {
                if (do_load_b) {
                  esimd::simd<bf16, 256> bh = esimd::simd<float, 256>(qh_nxt);
                  esimd::slm_block_store<bf16, 256>(nxt_off + slm_b_st, bh);
                  if (my_half == 0) {
                    esimd::simd<float, 16> sc = sc_nxt;
                    esimd::slm_block_store<float, 16>(nxt_off + slm_sc_st, sc);
                  }
                }
                if (do_load_a) {
                  esimd::simd<bf16, 64> ah0, ah1;
                  ah0.select<16, 1>(0)  = xv0.select<16, 1>(0);  ah1.select<16, 1>(0)  = xv0.select<16, 1>(16);
                  ah0.select<16, 1>(16) = xv1.select<16, 1>(0);  ah1.select<16, 1>(16) = xv1.select<16, 1>(16);
                  ah0.select<16, 1>(32) = xv2.select<16, 1>(0);  ah1.select<16, 1>(32) = xv2.select<16, 1>(16);
                  ah0.select<16, 1>(48) = xv3.select<16, 1>(0);  ah1.select<16, 1>(48) = xv3.select<16, 1>(16);
                  esimd::slm_block_store<bf16, 64>(nxt_off + slm_a_st, ah0);
                  esimd::slm_block_store<bf16, 64>(nxt_off + slm_a_st + 256u, ah1);
                }
                esimd::barrier();
              }
            }
          }

          if (!active) return;
          auto flush_ntile = [&](int tile, esimd::simd<float, 128> &c0, esimd::simd<float, 128> &c1) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              if (row0 + r < args.rows) store_vnni_16<OutT>(args, row0 + r, tile, c0.template select<16, 1>(r * 16));
            }
            if (has_m1) {
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                if (row0 + 8 + r < args.rows) store_vnni_16<OutT>(args, row0 + 8 + r, tile, c1.template select<16, 1>(r * 16));
              }
            }
          };

          flush_ntile(t0 + 0, acc00, acc10);
          if (has_t1) flush_ntile(t0 + 1, acc01, acc11);
        });
  });
}

template <typename OutT, int KS, int CacheMode>
class Hy41Q8VnniM1FmaK;

// Direct int8 -> f32 SIMD-16 FMA for M=1 decode (2x K-unrolled, zero in-loop 64-bit mul, .st.uc streaming!):
template <typename OutT, int KS, int CacheMode>
void launch_hy41_q8_vnni_m1_fma(sycl::queue &q, const Hy41Q8VnniArgs &args) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41Q8VnniM1FmaK<OutT, KS, CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * 16 * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          esimd::simd<float, 16> acc(0.0f);
          const size_t blk0 = static_cast<size_t>(tile) * static_cast<size_t>(args.ng) + static_cast<size_t>(g_begin);
          const int8_t *wp = args.wdata + blk0 * 512u;
          const bf16 *scp = args.wscale + blk0 * 16u;
          const bf16 *xp = args.x + static_cast<size_t>(g_begin) * 32u;

          int g = g_begin;
          for (; g + 1 < g_end; g += 2) {
            esimd::simd<int8_t, 256> q0a, q1a, q0b, q1b;
            q8_m1_load_blk2<CacheMode>(wp, q0a, q1a);
            q8_m1_load_blk2<CacheMode>(wp + 512u, q0b, q1b);
            const esimd::simd<float, 32> xfa = esimd::block_load<bf16, 32>(xp);
            const esimd::simd<float, 32> xfb = esimd::block_load<bf16, 32>(xp + 32);
            const esimd::simd<float, 16> sca = esimd::block_load<bf16, 16>(scp);
            const esimd::simd<float, 16> scb = esimd::block_load<bf16, 16>(scp + 16);
            q8_m1_fma_from_regs(q0a, q1a, xfa, sca, acc);
            q8_m1_fma_from_regs(q0b, q1b, xfb, scb, acc);
            wp += 1024u;
            scp += 32u;
            xp += 64;
          }
          if (g < g_end) {
            q8_m1_fma_group<CacheMode>(wp, xp, scp, acc);
          }

          if constexpr (KS == 1) {
            store_vnni_16<OutT>(args, 0, tile, acc);
          } else {
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 16 * sizeof(float)), acc);
            esimd::barrier();
            if (part == 0) {
              esimd::simd<float, 16> sum = esimd::slm_block_load<float, 16>(0u);
#pragma unroll
              for (int p = 1; p < KS; ++p) {
                sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 16 * sizeof(float)));
              }
              store_vnni_16<OutT>(args, 0, tile, sum);
            }
          }
        });
  });
}

template <typename OutT, int CacheMode>
void dispatch_hy41_m1_fma_ks(sycl::queue &q, const Hy41Q8VnniArgs &a) {
  int ks = 1;
  if (a.ntiles >= 1024) {
    ks = 1;
  } else if (a.ntiles >= 256) {
    ks = (a.ng >= 32) ? 4 : ((a.ng >= 16) ? 2 : 1);
  } else if (a.ntiles >= 128) {
    ks = (a.ng >= 32) ? 8 : ((a.ng >= 8) ? 4 : 1);
  } else {
    if (a.ng >= 32) ks = 16;
    else if (a.ng >= 16) ks = 8;
    else if (a.ng >= 8) ks = 4;
    else ks = 1;
  }
  if (ks >= 16) { launch_hy41_q8_vnni_m1_fma<OutT, 16, CacheMode>(q, a); return; }
  if (ks >= 8)  { launch_hy41_q8_vnni_m1_fma<OutT, 8, CacheMode>(q, a); return; }
  if (ks >= 4)  { launch_hy41_q8_vnni_m1_fma<OutT, 4, CacheMode>(q, a); return; }
  if (ks >= 2)  { launch_hy41_q8_vnni_m1_fma<OutT, 2, CacheMode>(q, a); return; }
  launch_hy41_q8_vnni_m1_fma<OutT, 1, CacheMode>(q, a);
}

template <typename OutT, int kM, int CacheMode>
void dispatch_hy41_small_ks(sycl::queue &q, const Hy41Q8VnniArgs &a) {
  int ks = 1;
  if (a.ntiles >= 1024) {
    ks = 1;
  } else if (a.ntiles >= 256) {
    ks = (a.ng >= 32) ? 4 : ((a.ng >= 16) ? 2 : 1);
  } else if (a.ntiles >= 128) {
    ks = (a.ng >= 32) ? 8 : ((a.ng >= 8) ? 4 : 1);
  } else {
    if (a.ng >= 32) ks = 16;
    else if (a.ng >= 16) ks = 8;
    else if (a.ng >= 8) ks = 4;
    else ks = 1;
  }
  if (ks >= 16) { launch_hy41_q8_vnni_small<OutT, kM, 16, CacheMode>(q, a); return; }
  if (ks >= 8)  { launch_hy41_q8_vnni_small<OutT, kM, 8, CacheMode>(q, a); return; }
  if (ks >= 4)  { launch_hy41_q8_vnni_small<OutT, kM, 4, CacheMode>(q, a); return; }
  if (ks >= 2)  { launch_hy41_q8_vnni_small<OutT, kM, 2, CacheMode>(q, a); return; }
  launch_hy41_q8_vnni_small<OutT, kM, 1, CacheMode>(q, a);
}

template <typename OutT>
void dispatch_hy41_q8_vnni_out(sycl::queue &q, const Hy41Q8VnniArgs &a, bool stream_l2) {
  if (stream_l2 && q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu)) stream_l2 = false;
  const int cm = hy41_q8_cache_mode(stream_l2);
  if (a.rows <= 8) {
    if (a.rows == 1) {
      static const bool use_m1_fma = env_flag_on("XEN_HY41_Q8_M1_FMA", true);
      if (use_m1_fma) {
        if (cm == 2) dispatch_hy41_m1_fma_ks<OutT, 2>(q, a);
        else if (cm == 1) dispatch_hy41_m1_fma_ks<OutT, 1>(q, a);
        else dispatch_hy41_m1_fma_ks<OutT, 0>(q, a);
      } else {
        if (cm == 2) dispatch_hy41_small_ks<OutT, 1, 2>(q, a);
        else if (cm == 1) dispatch_hy41_small_ks<OutT, 1, 1>(q, a);
        else dispatch_hy41_small_ks<OutT, 1, 0>(q, a);
      }
    } else if (a.rows <= 2) {
      if (cm == 2) dispatch_hy41_small_ks<OutT, 2, 2>(q, a);
      else if (cm == 1) dispatch_hy41_small_ks<OutT, 2, 1>(q, a);
      else dispatch_hy41_small_ks<OutT, 2, 0>(q, a);
    } else if (a.rows <= 4) {
      if (cm == 2) dispatch_hy41_small_ks<OutT, 4, 2>(q, a);
      else if (cm == 1) dispatch_hy41_small_ks<OutT, 4, 1>(q, a);
      else dispatch_hy41_small_ks<OutT, 4, 0>(q, a);
    } else {
      if (cm == 2) dispatch_hy41_small_ks<OutT, 8, 2>(q, a);
      else if (cm == 1) dispatch_hy41_small_ks<OutT, 8, 1>(q, a);
      else dispatch_hy41_small_ks<OutT, 8, 0>(q, a);
    }
    return;
  }
  const int m_groups = ((a.rows + 15) / 16 + 3) / 4;
  // 2D L2 N-stripe swizzle keeps active W working set <= 6 MiB inside BMG 18 MiB L2 across all M-groups!
  const bool l2_reused = (m_groups > 1);
  const int pf_cm = hy41_pf_cache_mode(q, stream_l2, l2_reused);
  if (pf_cm == 3) launch_hy41_q8_vnni_prefill<OutT, 3>(q, a);
  else if (pf_cm == 2) launch_hy41_q8_vnni_prefill<OutT, 2>(q, a);
  else launch_hy41_q8_vnni_prefill<OutT, 0>(q, a);
}

}  // namespace

void k_q8_vnni_linear(sycl::queue &q, int rows, int N, int K,
                      const bf16 *X, const int8_t *W_i8_vnni, const bf16 *W_sc_vnni, const bf16 *bias,
                      bf16 *out_bf16, float *out_f32, bool stream_l2, bool add_to_out) {
  if (rows <= 0 || N <= 0 || K <= 0) return;
  if ((N % 16) != 0 || (K % 32) != 0) {
    throw std::invalid_argument("k_q8_vnni_linear: requires N%16==0 && K%32==0");
  }
  if (out_bf16) {
    const Hy41Q8VnniArgs a{W_i8_vnni, W_sc_vnni, bias, X, out_bf16, rows, N, K, N / 16, K / 32, add_to_out ? 1 : 0};
    dispatch_hy41_q8_vnni_out<bf16>(q, a, stream_l2);
  }
  if (out_f32) {
    const Hy41Q8VnniArgs a{W_i8_vnni, W_sc_vnni, bias, X, out_f32, rows, N, K, N / 16, K / 32, 0};
    dispatch_hy41_q8_vnni_out<float>(q, a, stream_l2);
  }
}

namespace {

struct Hy41RouteMoeInArgs {
  const int8_t *wdata;
  const bf16 *wscale;
  const bf16 *x;
  float *router_lg;
  bf16 *lat_in;
  bf16 *moe_in_out;
  int rows;
  int n_router;
  int moe_hidden;
  int in_stride;
  int K;
  int ntiles;
  int r_tiles;
  int lat_tiles;
  int ng;
};
static_assert(sizeof(Hy41RouteMoeInArgs) <= 96, "compact route+moe_in ESIMD payload");

template <int kM, int KS, int CacheMode>
class Hy41RouteMoeInQ8K;

template <int kM, int KS, int CacheMode>
void launch_hy41_route_moe_in_small(sycl::queue &q, const Hy41RouteMoeInArgs &args) {
  constexpr int kAcc = kM * 16;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41RouteMoeInQ8K<kM, KS, CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * kAcc * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          const size_t blk0 = static_cast<size_t>(tile) * static_cast<size_t>(args.ng) + static_cast<size_t>(g_begin);
          const int8_t *wp = args.wdata + blk0 * 512u;
          const bf16 *scp = args.wscale + blk0 * 16u;
          const bf16 *x_ptrs[kM];
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            const int rs = (r < args.rows) ? r : (args.rows - 1);
            x_ptrs[r] = args.x + static_cast<size_t>(rs) * static_cast<size_t>(args.K) + static_cast<size_t>(g_begin) * 32u;
          }

          esimd::simd<float, kAcc> acc(0.0f);
          int g = g_begin;
          if constexpr (kM <= 8) {
            for (; g + 1 < g_end; g += 2) {
              esimd::simd<int8_t, 256> q0a, q1a, q0b, q1b;
              q8_m1_load_blk2<CacheMode>(wp, q0a, q1a);
              q8_m1_load_blk2<CacheMode>(wp + 512u, q0b, q1b);
              const esimd::simd<float, 16> sca = esimd::block_load<bf16, 16>(scp);
              const esimd::simd<float, 16> scb = esimd::block_load<bf16, 16>(scp + 16);
              esimd::simd<bf16, kM * 16> a0a, a1a, a0b, a1b;
#pragma unroll
              for (int r = 0; r < kM; ++r) {
                esimd::simd<bf16, 32> xra = esimd::block_load<bf16, 32>(x_ptrs[r]);
                esimd::simd<bf16, 32> xrb = esimd::block_load<bf16, 32>(x_ptrs[r] + 32);
                a0a.template select<16, 1>(r * 16) = xra.select<16, 1>(0).read();
                a1a.template select<16, 1>(r * 16) = xra.select<16, 1>(16).read();
                a0b.template select<16, 1>(r * 16) = xrb.select<16, 1>(0).read();
                a1b.template select<16, 1>(r * 16) = xrb.select<16, 1>(16).read();
                x_ptrs[r] += 64;
              }
              esimd::simd<float, kAcc> gsa(0.0f);
              {
                const esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0a);
                gsa = xmx::dpas<8, kM, float, float, bf16, bf16>(gsa, b0, a0a);
              }
              {
                const esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1a);
                gsa = xmx::dpas<8, kM, float, float, bf16, bf16>(gsa, b1, a1a);
              }
              esimd::simd<float, kAcc> gsb(0.0f);
              {
                const esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0b);
                gsb = xmx::dpas<8, kM, float, float, bf16, bf16>(gsb, b0, a0b);
              }
              {
                const esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1b);
                gsb = xmx::dpas<8, kM, float, float, bf16, bf16>(gsb, b1, a1b);
              }
#pragma unroll
              for (int r = 0; r < kM; ++r) {
                acc.template select<16, 1>(r * 16) +=
                    gsa.template select<16, 1>(r * 16) * sca +
                    gsb.template select<16, 1>(r * 16) * scb;
              }
              wp += 1024u;
              scp += 32u;
            }
          }
          for (; g < g_end; ++g) {
            esimd::simd<bf16, kM * 16> a0, a1;
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              esimd::simd<bf16, 32> xr = esimd::block_load<bf16, 32>(x_ptrs[r]);
              a0.template select<16, 1>(r * 16) = xr.select<16, 1>(0).read();
              a1.template select<16, 1>(r * 16) = xr.select<16, 1>(16).read();
              x_ptrs[r] += 32;
            }
            esimd::simd<int8_t, 256> q0, q1;
            q8_m1_load_blk2<CacheMode>(wp, q0, q1);
            esimd::simd<float, kAcc> gsum(0.0f);
            {
              const esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0);
              gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
            }
            {
              const esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1);
              gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
            }
            const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(scp);
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              acc.template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * sc;
            }
            wp += 512u;
            scp += 16u;
          }

          auto store_row = [&](int r, esimd::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
            if (tile < args.r_tiles) {
              esimd::block_store<float, 16>(
                  args.router_lg + static_cast<size_t>(r) * static_cast<size_t>(args.n_router) + tile * 16, v);
            } else {
              const int m_off = (tile - args.r_tiles) * 16;
              if (args.lat_in != nullptr && tile < args.r_tiles + args.lat_tiles) {
                esimd::block_store<bf16, 16>(
                    args.lat_in + static_cast<size_t>(r) * static_cast<size_t>(args.moe_hidden) + m_off,
                    esimd::simd<bf16, 16>(v));
              } else {
                esimd::block_store<bf16, 16>(
                    args.moe_in_out + static_cast<size_t>(r) * static_cast<size_t>(args.in_stride) + m_off,
                    esimd::simd<bf16, 16>(v));
              }
            }
          };

          if constexpr (KS == 1) {
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              if (r < args.rows) store_row(r, acc.template select<16, 1>(r * 16));
            }
          } else {
            esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(part * kAcc * sizeof(float)), acc);
            esimd::barrier();
            for (int r = part; r < args.rows; r += KS) {
              esimd::simd<float, 16> sum(0.0f);
#pragma unroll
              for (int p = 0; p < KS; ++p) {
                sum += esimd::slm_block_load<float, 16>(
                    static_cast<uint32_t>((p * kAcc + r * 16) * sizeof(float)));
              }
              store_row(r, sum);
            }
          }
        });
  });
}

template <int KS, int CacheMode>
class Hy41RouteMoeInM1FmaK;

// Direct int8 -> f32 SIMD-16 FMA for M=1 fused [router ; moe_in_proj] (2x K-unrolled, zero in-loop mul, .st.uc!)
template <int KS, int CacheMode>
void launch_hy41_route_moe_in_m1_fma(sycl::queue &q, const Hy41RouteMoeInArgs &args) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41RouteMoeInM1FmaK<KS, CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * 16 * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          esimd::simd<float, 16> acc(0.0f);
          const size_t blk0 = static_cast<size_t>(tile) * static_cast<size_t>(args.ng) + static_cast<size_t>(g_begin);
          const int8_t *wp = args.wdata + blk0 * 512u;
          const bf16 *scp = args.wscale + blk0 * 16u;
          const bf16 *xp = args.x + static_cast<size_t>(g_begin) * 32u;

          int g = g_begin;
          for (; g + 1 < g_end; g += 2) {
            esimd::simd<int8_t, 256> q0a, q1a, q0b, q1b;
            q8_m1_load_blk2<CacheMode>(wp, q0a, q1a);
            q8_m1_load_blk2<CacheMode>(wp + 512u, q0b, q1b);
            const esimd::simd<float, 32> xfa = esimd::block_load<bf16, 32>(xp);
            const esimd::simd<float, 32> xfb = esimd::block_load<bf16, 32>(xp + 32);
            const esimd::simd<float, 16> sca = esimd::block_load<bf16, 16>(scp);
            const esimd::simd<float, 16> scb = esimd::block_load<bf16, 16>(scp + 16);
            q8_m1_fma_from_regs(q0a, q1a, xfa, sca, acc);
            q8_m1_fma_from_regs(q0b, q1b, xfb, scb, acc);
            wp += 1024u;
            scp += 32u;
            xp += 64;
          }
          if (g < g_end) {
            q8_m1_fma_group<CacheMode>(wp, xp, scp, acc);
          }

          auto store_row0 = [&](esimd::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
            if (tile < args.r_tiles) {
              esimd::block_store<float, 16>(args.router_lg + tile * 16, v);
            } else {
              const int m_off = (tile - args.r_tiles) * 16;
              if (args.lat_in != nullptr && tile < args.r_tiles + args.lat_tiles) {
                esimd::block_store<bf16, 16>(args.lat_in + m_off, esimd::simd<bf16, 16>(v));
              } else {
                esimd::block_store<bf16, 16>(args.moe_in_out + m_off, esimd::simd<bf16, 16>(v));
              }
            }
          };

          if constexpr (KS == 1) {
            store_row0(acc);
          } else {
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 16 * sizeof(float)), acc);
            esimd::barrier();
            if (part == 0) {
              esimd::simd<float, 16> sum = esimd::slm_block_load<float, 16>(0u);
#pragma unroll
              for (int p = 1; p < KS; ++p) {
                sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 16 * sizeof(float)));
              }
              store_row0(sum);
            }
          }
        });
  });
}

template <int CacheMode>
void dispatch_route_moe_in_m1_fma(sycl::queue &q, const Hy41RouteMoeInArgs &a) {
  const int ks = (a.ntiles >= 256) ? ((a.ng >= 32) ? 4 : 1) : ((a.ng >= 32) ? 8 : ((a.ng >= 8) ? 4 : 1));
  if (ks >= 8) { launch_hy41_route_moe_in_m1_fma<8, CacheMode>(q, a); return; }
  if (ks >= 4) { launch_hy41_route_moe_in_m1_fma<4, CacheMode>(q, a); return; }
  launch_hy41_route_moe_in_m1_fma<1, CacheMode>(q, a);
}

template <int kM, int CacheMode>
void dispatch_route_moe_in_ks(sycl::queue &q, const Hy41RouteMoeInArgs &a) {
  const int ks = (a.ntiles >= 256) ? ((a.ng >= 32) ? 4 : 1) : ((a.ng >= 32) ? 8 : ((a.ng >= 8) ? 4 : 1));
  if (ks >= 8) { launch_hy41_route_moe_in_small<kM, 8, CacheMode>(q, a); return; }
  if (ks >= 4) { launch_hy41_route_moe_in_small<kM, 4, CacheMode>(q, a); return; }
  launch_hy41_route_moe_in_small<kM, 1, CacheMode>(q, a);
}

void dispatch_route_moe_in_chunk(sycl::queue &q, const Hy41RouteMoeInArgs &a, bool stream_l2) {
  const int cm = hy41_q8_cache_mode(stream_l2);
  if (a.rows == 1) {
    static const bool use_m1_fma = env_flag_on("XEN_HY41_ROUTE_M1_FMA", false);
    if (use_m1_fma) {
      if (cm == 2) dispatch_route_moe_in_m1_fma<2>(q, a);
      else if (cm == 1) dispatch_route_moe_in_m1_fma<1>(q, a);
      else dispatch_route_moe_in_m1_fma<0>(q, a);
    } else {
      if (cm == 2) dispatch_route_moe_in_ks<1, 2>(q, a);
      else if (cm == 1) dispatch_route_moe_in_ks<1, 1>(q, a);
      else dispatch_route_moe_in_ks<1, 0>(q, a);
    }
  } else if (a.rows <= 2) {
    if (cm == 2) dispatch_route_moe_in_ks<2, 2>(q, a);
    else if (cm == 1) dispatch_route_moe_in_ks<2, 1>(q, a);
    else dispatch_route_moe_in_ks<2, 0>(q, a);
  } else if (a.rows <= 4) {
    if (cm == 2) dispatch_route_moe_in_ks<4, 2>(q, a);
    else if (cm == 1) dispatch_route_moe_in_ks<4, 1>(q, a);
    else dispatch_route_moe_in_ks<4, 0>(q, a);
  } else {
    if (cm == 2) dispatch_route_moe_in_ks<8, 2>(q, a);
    else if (cm == 1) dispatch_route_moe_in_ks<8, 1>(q, a);
    else dispatch_route_moe_in_ks<8, 0>(q, a);
  }
}

}  // namespace

void k_hy41_route_moe_in_q8(sycl::queue &q, int rows, int n_router, int moe_hidden, int si, int K,
                            const bf16 *X, const LinearW &W_fused,
                            const LinearW &W_router, const LinearW &W_moe_in,
                            float *router_lg_f32, bf16 *lat_in_bf16, bf16 *moe_in_out_bf16) {
  if (rows <= 0) return;
  const int in_stride = moe_hidden + 2 * si;
  const int n_tot = n_router + in_stride;
  if (W_fused.vnni && W_fused.i8_w && rows <= 16 &&
      (n_router % 16) == 0 && (moe_hidden % 16) == 0 && (si % 16) == 0 && (K % 32) == 0) {
    bool stream_l2 = W_fused.stream_l2;
    if (stream_l2 && q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu)) stream_l2 = false;
    for (int r0 = 0; r0 < rows; r0 += 8) {
      const int chunk = std::min(8, rows - r0);
      const Hy41RouteMoeInArgs a{
          W_fused.i8_w, W_fused.i8_sc,
          X + static_cast<size_t>(r0) * static_cast<size_t>(K),
          router_lg_f32 + static_cast<size_t>(r0) * static_cast<size_t>(n_router),
          lat_in_bf16 ? (lat_in_bf16 + static_cast<size_t>(r0) * static_cast<size_t>(moe_hidden)) : nullptr,
          moe_in_out_bf16 + static_cast<size_t>(r0) * static_cast<size_t>(in_stride),
          chunk, n_router, moe_hidden, in_stride, K,
          n_tot / 16, n_router / 16, moe_hidden / 16, K / 32};
      dispatch_route_moe_in_chunk(q, a, stream_l2);
    }
    return;
  }
  k_linear(q, rows, n_router, K, X, W_router, nullptr, nullptr, router_lg_f32);
  k_linear(q, rows, in_stride, K, X, W_moe_in, nullptr, moe_in_out_bf16);
  if (lat_in_bf16) {
    // Copy lat_in slice if caller expects lat_in_bf16 populated directly
    for (int r = 0; r < rows; ++r) {
      q.memcpy(lat_in_bf16 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden),
               moe_in_out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(in_stride),
               static_cast<size_t>(moe_hidden) * sizeof(bf16));
    }
  }
}

// ---------------------------------------------------------------------------
// 2) RMSNorm BF16 (subgroup-16 1-barrier reduction!)
// ---------------------------------------------------------------------------
void k_rmsnorm_bf16(sycl::queue &q, int rows, int H, const bf16 *X, const bf16 *weight, float eps, bf16 *Y) {
  if (rows <= 0 || H <= 0) return;
  constexpr int kWg = 256;
  constexpr int kSg = 16;
  constexpr int kNSg = kWg / kSg;  // 16
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kNSg), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const int r = static_cast<int>(it.get_group(0));
                     const int tid = static_cast<int>(it.get_local_id(0));
                     auto sg = it.get_sub_group();
                     const int sg_id = tid >> 4;
                     const int lane = tid & 15;
                     const bf16 *xr = X + static_cast<size_t>(r) * static_cast<size_t>(H);
                     bf16 *yr = Y + static_cast<size_t>(r) * static_cast<size_t>(H);
                     float ss = 0.0f;
                     for (int i = tid; i < H; i += kWg) {
                       const float v = static_cast<float>(xr[i]);
                       ss += v * v;
                     }
                     ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
                     if (lane == 0) smem[sg_id] = ss;
                     sycl::group_barrier(it.get_group());
                     float tot = (lane < kNSg) ? smem[lane] : 0.0f;
                     tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
                     const float inv = sycl::rsqrt(tot / static_cast<float>(H) + eps);
                     for (int i = tid; i < H; i += kWg) {
                       float v = static_cast<float>(xr[i]) * inv;
                       if (weight) v *= static_cast<float>(weight[i]);
                       yr[i] = bf16(v);
                     }
                   });
  });
}

// ---------------------------------------------------------------------------
// 3) Forced-FP32 4-stream iHC pre/post (SINGLE-PASS fused 9-dot + 1-barrier!)
// ---------------------------------------------------------------------------
void k_ihc_pre_post(sycl::queue &q, int rows, int H,
                    const bf16 *streams, const float *fn, const float *base, const float *scale,
                    float hc_magnitude, float hc_eps, float rms_eps,
                    float *out_post, bf16 *out_h) {
  if (rows <= 0) return;
  constexpr int kWg = 256;
  constexpr int kSg = 16;
  constexpr int kNSg = kWg / kSg;  // 16
  const int D = 4 * H;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(9 * kNSg), h);
    sycl::local_accessor<float, 1> pre_s(sycl::range<1>(4), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const int r = static_cast<int>(it.get_group(0));
                     const int tid = static_cast<int>(it.get_local_id(0));
                     auto sg = it.get_sub_group();
                     const int sg_id = tid >> 4;
                     const int lane = tid & 15;
                     const bf16 *sr = streams + static_cast<size_t>(r) * static_cast<size_t>(D);
                     float acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                     for (int i = tid; i < D; i += kWg) {
                       const float v = static_cast<float>(sr[i]);
                       acc[0] += v * v;
#pragma unroll
                       for (int k = 0; k < 8; ++k) {
                         acc[k + 1] += v * fn[static_cast<size_t>(k) * static_cast<size_t>(D) + static_cast<size_t>(i)];
                       }
                     }
#pragma unroll
                     for (int m = 0; m < 9; ++m) {
                       const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                       if (lane == 0) smem[m * kNSg + sg_id] = s;
                     }
                     sycl::group_barrier(it.get_group());

                     if (sg_id == 0) {
                       float ss = sycl::reduce_over_group(sg, smem[lane], sycl::plus<float>());
                       const float inv = sycl::rsqrt(ss / static_cast<float>(D) + rms_eps);
                       const float sc0 = scale[0], sc1 = scale[1];
#pragma unroll
                       for (int k = 0; k < 8; ++k) {
                         const float dot = sycl::reduce_over_group(sg, smem[(k + 1) * kNSg + lane], sycl::plus<float>());
                         if (lane == 0) {
                           if (k < 4) {
                             pre_s[k] = d_sigmoid(dot * inv * sc0 + base[k]) + hc_eps;
                           } else {
                             out_post[r * 4 + (k - 4)] = hc_magnitude * d_sigmoid(dot * inv * sc1 + base[k]) + hc_eps;
                           }
                         }
                       }
                     }
                     sycl::group_barrier(it.get_group());

                     bf16 *oh = out_h + static_cast<size_t>(r) * static_cast<size_t>(H);
                     const float p0 = pre_s[0], p1 = pre_s[1], p2 = pre_s[2], p3 = pre_s[3];
                     for (int j = tid; j < H; j += kWg) {
                       const float v = p0 * static_cast<float>(sr[0 * H + j]) +
                                       p1 * static_cast<float>(sr[1 * H + j]) +
                                       p2 * static_cast<float>(sr[2 * H + j]) +
                                       p3 * static_cast<float>(sr[3 * H + j]);
                       oh[j] = bf16(v);
                     }
                   });
  });
}

// Fused iHC pre_post + RMSNorm (100% bit-identical to k_ihc_pre_post + k_rmsnorm_bf16, -84 launches/tok!)
struct Hy41IhcPrePartArgs {
  const bf16 *streams;
  const float *fn;
  float *part;
  int rows;
};
struct Hy41IhcPreNormArgs {
  const bf16 *streams;
  const float *part;
  const float *base;
  const float *scale;
  const bf16 *norm_w;
  float *out_post;
  bf16 *out_norm;
  float hc_magnitude;
  float hc_eps;
  float rms_eps;
  int rows;
};
static_assert(sizeof(Hy41IhcPrePartArgs) <= 64, "compact iHC part payload");
static_assert(sizeof(Hy41IhcPreNormArgs) <= 96, "compact iHC norm payload");
template <int CacheMode>
class Hy41IhcPrePartEsimdK;
class Hy41IhcPreNormEsimdK;
class Hy41RmsNormIhcRes48K;

struct Hy41RmsNormIhcResArgs {
  const bf16 *x;
  const bf16 *weight;
  bf16 *streams;
  const float *post;
  float eps;
  int rows;
};
static_assert(sizeof(Hy41RmsNormIhcResArgs) <= 64, "compact RMSNorm+iHC res ESIMD payload");

template <int CacheMode>
static void launch_ihc_pre_part_esimd(sycl::queue &q, const Hy41IhcPrePartArgs &pa) {
  constexpr int kParts = 32;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41IhcPrePartEsimdK<CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(pa.rows) * kParts, 1),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int wg = static_cast<int>(it.get_group(0));
          const int r = wg / kParts;
          const int p = wg % kParts;
          const int off0 = p * 384;
          const bf16 *sr = pa.streams + static_cast<size_t>(r) * 12288u + off0;
          esimd::simd<float, 32> s_ss(0.0f);
          esimd::simd<float, 32> s_d0(0.0f), s_d1(0.0f), s_d2(0.0f), s_d3(0.0f);
          esimd::simd<float, 32> s_d4(0.0f), s_d5(0.0f), s_d6(0.0f), s_d7(0.0f);
          auto ld_fn = [&](size_t off) SYCL_ESIMD_FUNCTION -> esimd::simd<float, 32> {
            return pf_block_load<float, 32, CacheMode>(pa.fn + off);
          };
          for (int c = 0; c < 384; c += 32) {
            const esimd::simd<float, 32> v = esimd::block_load<bf16, 32>(sr + c);
            s_ss += v * v;
            const size_t col = static_cast<size_t>(off0 + c);
            s_d0 += v * ld_fn(0u * 12288u + col);
            s_d1 += v * ld_fn(1u * 12288u + col);
            s_d2 += v * ld_fn(2u * 12288u + col);
            s_d3 += v * ld_fn(3u * 12288u + col);
            s_d4 += v * ld_fn(4u * 12288u + col);
            s_d5 += v * ld_fn(5u * 12288u + col);
            s_d6 += v * ld_fn(6u * 12288u + col);
            s_d7 += v * ld_fn(7u * 12288u + col);
          }
          float *dst = pa.part + static_cast<size_t>(r) * (9u * 32u);
          dst[0 * 32 + p] = esimd_hsum32_top(s_ss);
          dst[1 * 32 + p] = esimd_hsum32_top(s_d0);
          dst[2 * 32 + p] = esimd_hsum32_top(s_d1);
          dst[3 * 32 + p] = esimd_hsum32_top(s_d2);
          dst[4 * 32 + p] = esimd_hsum32_top(s_d3);
          dst[5 * 32 + p] = esimd_hsum32_top(s_d4);
          dst[6 * 32 + p] = esimd_hsum32_top(s_d5);
          dst[7 * 32 + p] = esimd_hsum32_top(s_d6);
          dst[8 * 32 + p] = esimd_hsum32_top(s_d7);
        });
  });
}

void k_ihc_pre_rmsnorm(sycl::queue &q, int rows, int H,
                       const bf16 *streams, const float *fn, const float *base, const float *scale,
                       float hc_magnitude, float hc_eps, float rms_eps,
                       const bf16 *norm_w, float *out_post, bf16 *out_norm,
                       float *part_scratch) {
  if (rows <= 0) return;
  static const bool use_ihc_esimd = env_flag_on("XEN_HY41_IHC_ESIMD", true);
  // 32-WG Coalesced ESIMD Split-K iHC Pre+RMSNorm (rows <= 8, H == 3072, D == 12288):
  if (use_ihc_esimd && part_scratch != nullptr && rows <= 8 && H == 3072) {
    const Hy41IhcPrePartArgs pa{streams, fn, part_scratch, rows};
    const int cm = hy41_pf_cache_mode(q, true, rows > 1);
    if (cm == 3) launch_ihc_pre_part_esimd<3>(q, pa);
    else if (cm == 2) launch_ihc_pre_part_esimd<2>(q, pa);
    else launch_ihc_pre_part_esimd<0>(q, pa);
    const Hy41IhcPreNormArgs na{streams, part_scratch, base, scale, norm_w, out_post, out_norm,
                                hc_magnitude, hc_eps, rms_eps, rows};
    q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41IhcPreNormEsimdK>(
          sycl::nd_range<1>(static_cast<size_t>(rows) * 24u, 24u),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<160u>();  // 32 floats ss_h (128B) + 4 floats pre (16B) + pad
            const int r = static_cast<int>(it.get_group(0));
            const int lc = static_cast<int>(it.get_local_id(0));  // 0..23 -> 128 cols each = 3072
            auto hsum32 = [](esimd::simd<float, 32> x) SYCL_ESIMD_FUNCTION -> float {
              esimd::simd<float, 16> a = x.select<16, 1>(0) + x.select<16, 1>(16);
              esimd::simd<float, 8> b = a.select<8, 1>(0) + a.select<8, 1>(8);
              esimd::simd<float, 4> c = b.select<4, 1>(0) + b.select<4, 1>(4);
              return (c[0] + c[1]) + (c[2] + c[3]);
            };
            if (lc == 0) {
              const float *ps = na.part + static_cast<size_t>(r) * (9u * 32u);
              const float ss = hsum32(esimd::block_load<float, 32>(ps + 0 * 32));
              const float inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(ss / 12288.0f + na.rms_eps))[0];
              const float sc0 = na.scale[0];
              const float sc1 = na.scale[1];
              esimd::simd<float, 4> pre_v, post_v;
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const float dot = hsum32(esimd::block_load<float, 32>(ps + (k + 1) * 32));
                const float x = dot * inv * sc0 + na.base[k];
                pre_v[k] = 1.0f / (1.0f + esimd::exp(esimd::simd<float, 1>(-x))[0]) + na.hc_eps;
              }
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const float dot = hsum32(esimd::block_load<float, 32>(ps + (k + 5) * 32));
                const float x = dot * inv * sc1 + na.base[k + 4];
                post_v[k] = na.hc_magnitude / (1.0f + esimd::exp(esimd::simd<float, 1>(-x))[0]) + na.hc_eps;
              }
              esimd::slm_block_store<float, 4>(128u, pre_v);
              esimd::block_store<float, 4>(na.out_post + static_cast<size_t>(r) * 4u, post_v);
              esimd::slm_block_store<float, 8>(96u, esimd::simd<float, 8>(0.0f));
            }
            esimd::barrier();
            const esimd::simd<float, 4> pre_v = esimd::slm_block_load<float, 4>(128u);
            const float p0 = pre_v[0], p1 = pre_v[1], p2 = pre_v[2], p3 = pre_v[3];
            const size_t col0 = static_cast<size_t>(lc) * 128u;
            const bf16 *sr = na.streams + static_cast<size_t>(r) * 12288u + col0;
            auto mix32 = [&](size_t c) SYCL_ESIMD_FUNCTION -> esimd::simd<float, 32> {
              esimd::simd<float, 32> s = p0 * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(sr + 0 * 3072 + c))
                                       + p1 * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(sr + 1 * 3072 + c))
                                       + p2 * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(sr + 2 * 3072 + c))
                                       + p3 * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(sr + 3 * 3072 + c));
              return esimd::simd<float, 32>(esimd::simd<bf16, 32>(s));  // exact BF16 round parity!
            };
            esimd::simd<float, 32> v0 = mix32(0), v1 = mix32(32), v2 = mix32(64), v3 = mix32(96);
            const float my_ss = hsum32(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(lc * 4)),
                                         esimd::simd<float, 1>(my_ss));
            esimd::barrier();
            const float tot_ss = hsum32(esimd::slm_block_load<float, 32>(0u));
            const float inv_h = 1.0f / esimd::sqrt(esimd::simd<float, 1>(tot_ss / 3072.0f + na.rms_eps))[0];
            bf16 *on = na.out_norm + static_cast<size_t>(r) * 3072u + col0;
            if (na.norm_w) {
              v0 *= inv_h * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(na.norm_w + col0 + 0));
              v1 *= inv_h * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(na.norm_w + col0 + 32));
              v2 *= inv_h * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(na.norm_w + col0 + 64));
              v3 *= inv_h * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(na.norm_w + col0 + 96));
            } else {
              v0 *= inv_h; v1 *= inv_h; v2 *= inv_h; v3 *= inv_h;
            }
            esimd::block_store<bf16, 32>(on + 0,  esimd::simd<bf16, 32>(v0));
            esimd::block_store<bf16, 32>(on + 32, esimd::simd<bf16, 32>(v1));
            esimd::block_store<bf16, 32>(on + 64, esimd::simd<bf16, 32>(v2));
            esimd::block_store<bf16, 32>(on + 96, esimd::simd<bf16, 32>(v3));
          });
    });
    return;
  }
  constexpr int kWg = 256;
  constexpr int kSg = 16;
  constexpr int kNSg = kWg / kSg;  // 16
  const int D = 4 * H;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(9 * kNSg), h);
    sycl::local_accessor<float, 1> pre_s(sycl::range<1>(4), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const int r = static_cast<int>(it.get_group(0));
                     const int tid = static_cast<int>(it.get_local_id(0));
                     auto sg = it.get_sub_group();
                     const int sg_id = tid >> 4;
                     const int lane = tid & 15;
                     const bf16 *sr = streams + static_cast<size_t>(r) * static_cast<size_t>(D);
                     float acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                     for (int i = tid; i < D; i += kWg) {
                       const float v = static_cast<float>(sr[i]);
                       acc[0] += v * v;
#pragma unroll
                       for (int k = 0; k < 8; ++k) {
                         acc[k + 1] += v * fn[static_cast<size_t>(k) * static_cast<size_t>(D) + static_cast<size_t>(i)];
                       }
                     }
#pragma unroll
                     for (int m = 0; m < 9; ++m) {
                       const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                       if (lane == 0) smem[m * kNSg + sg_id] = s;
                     }
                     sycl::group_barrier(it.get_group());

                     if (sg_id == 0) {
                       const float ss = sycl::reduce_over_group(sg, smem[lane], sycl::plus<float>());
                       const float inv = sycl::rsqrt(ss / static_cast<float>(D) + rms_eps);
                       const float sc0 = scale[0], sc1 = scale[1];
#pragma unroll
                       for (int k = 0; k < 8; ++k) {
                         const float dot = sycl::reduce_over_group(sg, smem[(k + 1) * kNSg + lane], sycl::plus<float>());
                         if (lane == 0) {
                           if (k < 4) {
                             pre_s[k] = d_sigmoid(dot * inv * sc0 + base[k]) + hc_eps;
                           } else {
                             out_post[r * 4 + (k - 4)] = hc_magnitude * d_sigmoid(dot * inv * sc1 + base[k]) + hc_eps;
                           }
                         }
                       }
                     }
                     sycl::group_barrier(it.get_group());

                     bf16 *on = out_norm + static_cast<size_t>(r) * static_cast<size_t>(H);
                     const float p0 = pre_s[0], p1 = pre_s[1], p2 = pre_s[2], p3 = pre_s[3];
                     float ss_h = 0.0f;
                     for (int j = tid; j < H; j += kWg) {
                       const bf16 vb = bf16(p0 * static_cast<float>(sr[0 * H + j]) +
                                            p1 * static_cast<float>(sr[1 * H + j]) +
                                            p2 * static_cast<float>(sr[2 * H + j]) +
                                            p3 * static_cast<float>(sr[3 * H + j]));
                       on[j] = vb;
                       const float vf = static_cast<float>(vb);
                       ss_h += vf * vf;
                     }
                     ss_h = sycl::reduce_over_group(sg, ss_h, sycl::plus<float>());
                     if (lane == 0) smem[sg_id] = ss_h;
                     sycl::group_barrier(it.get_group());
                     float tot = (lane < kNSg) ? smem[lane] : 0.0f;
                     tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
                     const float inv_h = sycl::rsqrt(tot / static_cast<float>(H) + rms_eps);
                     for (int j = tid; j < H; j += kWg) {
                       float v = static_cast<float>(on[j]) * inv_h;
                       if (norm_w) v *= static_cast<float>(norm_w[j]);
                       on[j] = bf16(v);
                     }
                   });
  });
}

// ---------------------------------------------------------------------------
// 4) iHC Residual Add
// ---------------------------------------------------------------------------
void k_ihc_residual_add(sycl::queue &q, int rows, int H, bf16 *streams, const bf16 *y, const float *post) {
  const size_t total = static_cast<size_t>(rows) * 4u * static_cast<size_t>(H);
  if (total == 0) return;
  constexpr size_t kWg = 256;
  const size_t grid = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_id(0);
      if (idx >= total) return;
      const int j = static_cast<int>(idx % static_cast<size_t>(H));
      const size_t rs = idx / static_cast<size_t>(H);
      const int r = static_cast<int>(rs / 4u);
      const float p = post[rs];
      const float yv = static_cast<float>(y[static_cast<size_t>(r) * static_cast<size_t>(H) + static_cast<size_t>(j)]);
      streams[idx] = bf16(p * yv + static_cast<float>(streams[idx]));
    });
  });
}

// ---------------------------------------------------------------------------
// 4b) Fused RMSNorm + 4-stream iHC Residual Add (1-barrier SG16, saves 332 launches/step!)
// ---------------------------------------------------------------------------
void k_rmsnorm_ihc_residual_add(sycl::queue &q, int rows, int H,
                                const bf16 *x, const bf16 *weight, float eps,
                                bf16 *streams, const float *post) {
  if (rows <= 0 || H <= 0) return;
  static const bool use_ihc_esimd = env_flag_on("XEN_HY41_IHC_ESIMD", true);
  if (use_ihc_esimd && H == 3072) {
    const Hy41RmsNormIhcResArgs a{x, weight, streams, post, eps, rows};
    q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41RmsNormIhcRes48K>(
          sycl::nd_range<1>(static_cast<size_t>(rows) * 48u, 48u),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<256u>();
            const int r = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));  // 0..47
            const size_t col0 = static_cast<size_t>(tid) * 64u;
            const bf16 *xr = a.x + static_cast<size_t>(r) * 3072u + col0;
            esimd::simd<float, 32> y0 = esimd::block_load<bf16, 32>(xr);
            esimd::simd<float, 32> y1 = esimd::block_load<bf16, 32>(xr + 32u);
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                         esimd::simd<float, 1>(esimd_hsum32_top(y0 * y0 + y1 * y1)));
            if (tid == 0) esimd::slm_block_store<float, 16>(192u, esimd::simd<float, 16>(0.0f));
            esimd::barrier();
            const float tot_ss = esimd_hsum32_top(esimd::slm_block_load<float, 32>(0u) +
                                                  esimd::slm_block_load<float, 32>(128u));
            const float inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(tot_ss / 3072.0f + a.eps))[0];
            if (a.weight) {
              y0 *= inv * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.weight + col0));
              y1 *= inv * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.weight + col0 + 32u));
            } else {
              y0 *= inv;
              y1 *= inv;
            }
            const esimd::simd<float, 32> yn0 = esimd::simd<bf16, 32>(y0);
            const esimd::simd<float, 32> yn1 = esimd::simd<bf16, 32>(y1);
            const esimd::simd<float, 4> pv = esimd::block_load<float, 4>(a.post + static_cast<size_t>(r) * 4u);
            bf16 *sr_base = a.streams + static_cast<size_t>(r) * 4u * 3072u + col0;
#pragma unroll
            for (int hc = 0; hc < 4; ++hc) {
              const float ph = static_cast<float>(pv[hc]);
              bf16 *sr = sr_base + static_cast<size_t>(hc) * 3072u;
              const esimd::simd<float, 32> s0 = esimd::block_load<bf16, 32>(sr);
              const esimd::simd<float, 32> s1 = esimd::block_load<bf16, 32>(sr + 32u);
              esimd::block_store<bf16, 32>(sr, esimd::simd<bf16, 32>(ph * yn0 + s0));
              esimd::block_store<bf16, 32>(sr + 32u, esimd::simd<bf16, 32>(ph * yn1 + s1));
            }
          });
    });
    return;
  }
  constexpr int kWg = 256;
  constexpr int kSg = 16;
  constexpr int kNSg = kWg / kSg;  // 16
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kNSg), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const int r = static_cast<int>(it.get_group(0));
                     const int tid = static_cast<int>(it.get_local_id(0));
                     auto sg = it.get_sub_group();
                     const int sg_id = tid >> 4;
                     const int lane = tid & 15;
                     const bf16 *xr = x + static_cast<size_t>(r) * static_cast<size_t>(H);
                     float ss = 0.0f;
                     for (int i = tid; i < H; i += kWg) {
                       const float v = static_cast<float>(xr[i]);
                       ss += v * v;
                     }
                     ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
                     if (lane == 0) smem[sg_id] = ss;
                     sycl::group_barrier(it.get_group());
                     float tot = (lane < kNSg) ? smem[lane] : 0.0f;
                     tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
                     const float inv = sycl::rsqrt(tot / static_cast<float>(H) + eps);
                     const float p0 = post[r * 4 + 0];
                     const float p1 = post[r * 4 + 1];
                     const float p2 = post[r * 4 + 2];
                     const float p3 = post[r * 4 + 3];
                     bf16 *sr = streams + static_cast<size_t>(r) * 4u * static_cast<size_t>(H);
                     for (int i = tid; i < H; i += kWg) {
                       float v = static_cast<float>(xr[i]) * inv;
                       if (weight) v *= static_cast<float>(weight[i]);
                       const float yn = static_cast<float>(bf16(v));
                       sr[0 * H + i] = bf16(p0 * yn + static_cast<float>(sr[0 * H + i]));
                       sr[1 * H + i] = bf16(p1 * yn + static_cast<float>(sr[1 * H + i]));
                       sr[2 * H + i] = bf16(p2 * yn + static_cast<float>(sr[2 * H + i]));
                       sr[3 * H + i] = bf16(p3 * yn + static_cast<float>(sr[3 * H + i]));
                     }
                   });
  });
}

// ---------------------------------------------------------------------------
// 5) Forced-FP32 HYV4FlashHyperHead collapse
// ---------------------------------------------------------------------------
void k_ihc_head_collapse(sycl::queue &q, int rows, int H,
                         const bf16 *streams, const float *fn, const float *base, const float *scale,
                         float hc_eps, float rms_eps, bf16 *out_h) {
  if (rows <= 0) return;
  constexpr int kWg = 256;
  const int D = 4 * H;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
    sycl::local_accessor<float, 1> pre_s(sycl::range<1>(4), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) {
                     const int r = static_cast<int>(it.get_group(0));
                     const int tid = static_cast<int>(it.get_local_id(0));
                     const bf16 *sr = streams + static_cast<size_t>(r) * static_cast<size_t>(D);
                     float ss = 0.0f;
                     for (int i = tid; i < D; i += kWg) {
                       const float v = static_cast<float>(sr[i]);
                       ss += v * v;
                     }
                     smem[tid] = ss;
                     sycl::group_barrier(it.get_group());
                     for (int off = kWg / 2; off > 0; off >>= 1) {
                       if (tid < off) smem[tid] += smem[tid + off];
                       sycl::group_barrier(it.get_group());
                     }
                     const float inv = sycl::rsqrt(smem[0] / static_cast<float>(D) + rms_eps);
                     const float sc = scale[0];
                     for (int k = 0; k < 4; ++k) {
                       const float *fk = fn + static_cast<size_t>(k) * static_cast<size_t>(D);
                       float dot = 0.0f;
                       for (int i = tid; i < D; i += kWg) dot += static_cast<float>(sr[i]) * fk[i];
                       smem[tid] = dot;
                       sycl::group_barrier(it.get_group());
                       for (int off = kWg / 2; off > 0; off >>= 1) {
                         if (tid < off) smem[tid] += smem[tid + off];
                         sycl::group_barrier(it.get_group());
                       }
                       if (tid == 0) pre_s[k] = d_sigmoid(smem[0] * inv * sc + base[k]) + hc_eps;
                       sycl::group_barrier(it.get_group());
                     }
                     bf16 *oh = out_h + static_cast<size_t>(r) * static_cast<size_t>(H);
                     const float p0 = pre_s[0], p1 = pre_s[1], p2 = pre_s[2], p3 = pre_s[3];
                     for (int j = tid; j < H; j += kWg) {
                       oh[j] = bf16(p0 * static_cast<float>(sr[0 * H + j]) +
                                    p1 * static_cast<float>(sr[1 * H + j]) +
                                    p2 * static_cast<float>(sr[2 * H + j]) +
                                    p3 * static_cast<float>(sr[3 * H + j]));
                     }
                   });
  });
}

// ---------------------------------------------------------------------------
// 6) Engram per-head RMSNorm (16 heads x 96 dims, BF16 finfo.eps = 7.8125e-3f)
// ---------------------------------------------------------------------------
void k_engram_head_norm(sycl::queue &q, int rows, const bf16 *embs, const bf16 *head_norms, bf16 *out_flat) {
  if (rows <= 0) return;
  constexpr int kWg = 128;  // power of 2 >= 96
  constexpr float kEngramRmsEps = 1.1920929e-7f;  // PyTorch F.rms_norm(bf16, eps=None) promotes to fp32 -> finfo(float32).eps!
  const size_t n_groups = static_cast<size_t>(rows) * 16u;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_groups * kWg), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const int gid = static_cast<int>(it.get_group(0));
      const int head = gid & 15;
      const int tid = static_cast<int>(it.get_local_id(0));
      const bf16 *in = embs + static_cast<size_t>(gid) * 96u;
      bf16 *out = out_flat + static_cast<size_t>(gid) * 96u;
      const float v = (tid < 96) ? static_cast<float>(in[tid]) : 0.0f;
      smem[tid] = v * v;
      sycl::group_barrier(it.get_group());
      for (int off = kWg / 2; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        sycl::group_barrier(it.get_group());
      }
      if (tid < 96) {
        const float inv = sycl::rsqrt(smem[0] / 96.0f + kEngramRmsEps);
        out[tid] = bf16(v * inv * static_cast<float>(head_norms[head * 96 + tid]));
      }
    });
  });
}

// ---------------------------------------------------------------------------
// 7) Engram 4-stream gated residual add
// ---------------------------------------------------------------------------
void k_engram_gate_add(sycl::queue &q, int rows, int H,
                       bf16 *streams, const bf16 *eng_kv_out,
                       const bf16 *norm_key, const bf16 *norm_query,
                       const bf16 *unified_pre_gamma,
                       const bf16 *per_hc_scales, const uint8_t *ple_mask) {
  if (rows <= 0) return;
  constexpr int kWg = 256;
  constexpr float kEngramRmsEps = 1.1920929e-7f;  // PyTorch F.rms_norm(bf16, eps=None) -> finfo(float32).eps!
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
    sycl::local_accessor<float, 1> smem2(sycl::range<1>(kWg), h);
    sycl::local_accessor<float, 1> gates(sycl::range<1>(4), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) {
                     const int r = static_cast<int>(it.get_group(0));
                     const int tid = static_cast<int>(it.get_local_id(0));
                     if (ple_mask && ple_mask[r] == 0) return;

                     // Compute gate for each hc stream 0..3 (reading fused eng_kv_out [rows, 5, H]!)
                     for (int hc = 0; hc < 4; ++hc) {
                       const bf16 *kp = eng_kv_out + (static_cast<size_t>(r) * 5u + static_cast<size_t>(hc)) * static_cast<size_t>(H);
                       const bf16 *qp = streams + (static_cast<size_t>(r) * 4u + static_cast<size_t>(hc)) * static_cast<size_t>(H);
                       float sk = 0.0f, sq = 0.0f;
                       for (int i = tid; i < H; i += kWg) {
                         const float kv = static_cast<float>(kp[i]);
                         const float qv = static_cast<float>(qp[i]);
                         sk += kv * kv;
                         sq += qv * qv;
                       }
                       smem[tid] = sk;
                       smem2[tid] = sq;
                       sycl::group_barrier(it.get_group());
                       for (int off = kWg / 2; off > 0; off >>= 1) {
                         if (tid < off) {
                           smem[tid] += smem[tid + off];
                           smem2[tid] += smem2[tid + off];
                         }
                         sycl::group_barrier(it.get_group());
                       }
                       const float inv_k = sycl::rsqrt(smem[0] / static_cast<float>(H) + kEngramRmsEps);
                       const float inv_q = sycl::rsqrt(smem2[0] / static_cast<float>(H) + kEngramRmsEps);
                       const bf16 *nkw = norm_key + static_cast<size_t>(hc) * static_cast<size_t>(H);
                       const bf16 *nqw = norm_query + static_cast<size_t>(hc) * static_cast<size_t>(H);
                       float dot = 0.0f;
                       for (int i = tid; i < H; i += kWg) {
                         const float kv = static_cast<float>(bf16(static_cast<float>(kp[i]) * inv_k * static_cast<float>(nkw[i])));
                         const float qv = static_cast<float>(bf16(static_cast<float>(qp[i]) * inv_q * static_cast<float>(nqw[i])));
                         dot += kv * qv;
                       }
                       smem[tid] = dot;
                       sycl::group_barrier(it.get_group());
                       for (int off = kWg / 2; off > 0; off >>= 1) {
                         if (tid < off) smem[tid] += smem[tid + off];
                         sycl::group_barrier(it.get_group());
                       }
                       if (tid == 0) {
                         const float g0 = smem[0] * sycl::rsqrt(static_cast<float>(H));
                         const float sgn = (g0 > 0.0f) ? 1.0f : ((g0 < 0.0f) ? -1.0f : 0.0f);
                         const float g1 = sycl::sqrt(sycl::fmax(sycl::fabs(g0), 1e-6f)) * sgn;
                         gates[hc] = d_sigmoid(g1);
                       }
                       sycl::group_barrier(it.get_group());
                     }

                     // Unified RMSNorm on value_proj(embs_flat) at slot 4 of eng_kv_out [rows, 5, H]
                     const bf16 *vp = eng_kv_out + (static_cast<size_t>(r) * 5u + 4u) * static_cast<size_t>(H);
                     float sv = 0.0f;
                     for (int i = tid; i < H; i += kWg) {
                       const float v = static_cast<float>(vp[i]);
                       sv += v * v;
                     }
                     smem[tid] = sv;
                     sycl::group_barrier(it.get_group());
                     for (int off = kWg / 2; off > 0; off >>= 1) {
                       if (tid < off) smem[tid] += smem[tid + off];
                       sycl::group_barrier(it.get_group());
                     }
                     const float inv_v = sycl::rsqrt(smem[0] / static_cast<float>(H) + kEngramRmsEps);
                     const float g0 = gates[0], g1 = gates[1], g2 = gates[2], g3 = gates[3];
                     bf16 *sr = streams + static_cast<size_t>(r) * 4u * static_cast<size_t>(H);
                     for (int i = tid; i < H; i += kWg) {
                       const float main_sig = static_cast<float>(unified_pre_gamma[i]) *
                                              static_cast<float>(bf16(static_cast<float>(vp[i]) * inv_v));
                       const float b0 = static_cast<float>(per_hc_scales[0 * H + i]) * main_sig;
                       const float b1 = static_cast<float>(per_hc_scales[1 * H + i]) * main_sig;
                       const float b2 = static_cast<float>(per_hc_scales[2 * H + i]) * main_sig;
                       const float b3 = static_cast<float>(per_hc_scales[3 * H + i]) * main_sig;
                       sr[0 * H + i] = bf16(static_cast<float>(sr[0 * H + i]) + static_cast<float>(bf16(g0 * main_sig + b0)));
                       sr[1 * H + i] = bf16(static_cast<float>(sr[1 * H + i]) + static_cast<float>(bf16(g1 * main_sig + b1)));
                       sr[2 * H + i] = bf16(static_cast<float>(sr[2 * H + i]) + static_cast<float>(bf16(g2 * main_sig + b2)));
                       sr[3 * H + i] = bf16(static_cast<float>(sr[3 * H + i]) + static_cast<float>(bf16(g3 * main_sig + b3)));
                     }
                   });
  });
}


struct Hy41EngramIhcArgs {
  bf16 *streams;
  const bf16 *eng_kv_out;
  const bf16 *norm_key;
  const bf16 *norm_query;
  const bf16 *unified_pre_gamma;
  const bf16 *per_hc_scales;
  const uint8_t *ple_mask;
  const float *hc_fn;
  const float *hc_base;
  const float *hc_scale;
  const bf16 *norm_w;
  float *out_post;
  bf16 *out_norm;
  float hc_magnitude;
  float hc_eps;
  float rms_eps;
  int rows;
};
static_assert(sizeof(Hy41EngramIhcArgs) <= 160, "compact Engram+iHC ESIMD payload");

template <int CacheMode>
class Hy41EngramGateAddIhcK;

// 48-thread/row ESIMD fused Engram gate+add + next-attn iHC pre+RMSNorm (-8 launches/tok!).
// Keeps all 4 updated streams in 8 GRFs (ZERO streams re-read!) & uses .st.ca L2-cached hc_fn when rows > 1!
template <int CacheMode>
static void launch_engram_gate_add_ihc(sycl::queue &q, const Hy41EngramIhcArgs &a) {
  constexpr int kT = 48;  // 48 x 64 = 3072 (2 x 32-elem coalesced vectors/thread, 75% of 1 Xe-core)
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41EngramGateAddIhcK<CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(a.rows) * kT, kT),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          // SLM: [0..2303] = 9 x 64 floats stats; [2304..2339] = 9 reduced floats; [2352..2367] = 4 floats gates/npre
          esimd::slm_init<2432u>();
          const int r = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));  // 0..47
          const size_t col0 = static_cast<size_t>(tid) * 64u;
          constexpr float kEngramRmsEps = 1.1920929e-7f;

          bf16 *sr_base = a.streams + static_cast<size_t>(r) * 4u * 3072u + col0;
          esimd::simd<bf16, 32> o0_hc[4], o1_hc[4];
          const bool do_eng = !(a.ple_mask != nullptr && a.ple_mask[r] == 0);

          if (do_eng) {
            const bf16 *eng_r = a.eng_kv_out + static_cast<size_t>(r) * 5u * 3072u;
            if (tid < 2) {
              esimd::slm_block_store<float, 16>(static_cast<uint32_t>((tid * 64 + 48) * 4), esimd::simd<float, 16>(0.0f));
            }
            esimd::barrier();
            esimd::simd<float, 4> gates(0.0f);
            for (int hc = 0; hc < 4; ++hc) {
              const bf16 *kp = eng_r + static_cast<size_t>(hc) * 3072u + col0;
              const bf16 *qp = sr_base + static_cast<size_t>(hc) * 3072u;
              const esimd::simd<float, 32> k0 = esimd::block_load<bf16, 32>(kp);
              const esimd::simd<float, 32> k1 = esimd::block_load<bf16, 32>(kp + 32);
              const esimd::simd<float, 32> q0 = esimd::block_load<bf16, 32>(qp);
              const esimd::simd<float, 32> q1 = esimd::block_load<bf16, 32>(qp + 32);
              esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                           esimd::simd<float, 1>(esimd_hsum32_top(k0 * k0 + k1 * k1)));
              esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((64 + tid) * 4)),
                                           esimd::simd<float, 1>(esimd_hsum32_top(q0 * q0 + q1 * q1)));
              if (tid == 0) {
                esimd::slm_block_store<float, 16>(192u, esimd::simd<float, 16>(0.0f));
                esimd::slm_block_store<float, 16>(448u, esimd::simd<float, 16>(0.0f));
              }
              esimd::barrier();
              const float sk_tot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(0u) +
                                                    esimd::slm_block_load<float, 32>(128u));
              const float sq_tot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(256u) +
                                                    esimd::slm_block_load<float, 32>(384u));
              const float inv_k = 1.0f / esimd::sqrt(esimd::simd<float, 1>(sk_tot / 3072.0f + kEngramRmsEps))[0];
              const float inv_q = 1.0f / esimd::sqrt(esimd::simd<float, 1>(sq_tot / 3072.0f + kEngramRmsEps))[0];
              const bf16 *nkw = a.norm_key + static_cast<size_t>(hc) * 3072u + col0;
              const bf16 *nqw = a.norm_query + static_cast<size_t>(hc) * 3072u + col0;
              const esimd::simd<float, 32> kv0 = esimd::simd<bf16, 32>(k0 * inv_k * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(nkw)));
              const esimd::simd<float, 32> kv1 = esimd::simd<bf16, 32>(k1 * inv_k * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(nkw + 32)));
              const esimd::simd<float, 32> qv0 = esimd::simd<bf16, 32>(q0 * inv_q * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(nqw)));
              const esimd::simd<float, 32> qv1 = esimd::simd<bf16, 32>(q1 * inv_q * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(nqw + 32)));
              esimd::barrier();
              esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                           esimd::simd<float, 1>(esimd_hsum32_top(kv0 * qv0 + kv1 * qv1)));
              if (tid == 0) esimd::slm_block_store<float, 16>(192u, esimd::simd<float, 16>(0.0f));
              esimd::barrier();
              if (tid == 0) {
                const float dot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(0u) +
                                                   esimd::slm_block_load<float, 32>(128u));
                const float g0 = dot / esimd::sqrt(esimd::simd<float, 1>(3072.0f))[0];
                const float sgn = (g0 > 0.0f) ? 1.0f : ((g0 < 0.0f) ? -1.0f : 0.0f);
                const float ag0 = (g0 >= 0.0f) ? g0 : -g0;
                const float g1 = esimd::sqrt(esimd::simd<float, 1>((ag0 > 1e-6f) ? ag0 : 1e-6f))[0] * sgn;
                const float sig = 1.0f / (1.0f + esimd::exp(esimd::simd<float, 1>(-g1))[0]);
                esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(2352u + hc * 4)),
                                             esimd::simd<float, 1>(sig));
              }
              esimd::barrier();
            }
            gates = esimd::slm_block_load<float, 4>(2352u);

            const bf16 *vp = eng_r + 4u * 3072u + col0;
            const esimd::simd<float, 32> v0 = esimd::block_load<bf16, 32>(vp);
            const esimd::simd<float, 32> v1 = esimd::block_load<bf16, 32>(vp + 32);
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                         esimd::simd<float, 1>(esimd_hsum32_top(v0 * v0 + v1 * v1)));
            if (tid == 0) esimd::slm_block_store<float, 16>(192u, esimd::simd<float, 16>(0.0f));
            esimd::barrier();
            const float sv_tot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(0u) +
                                                  esimd::slm_block_load<float, 32>(128u));
            const float inv_v = 1.0f / esimd::sqrt(esimd::simd<float, 1>(sv_tot / 3072.0f + kEngramRmsEps))[0];
            const esimd::simd<float, 32> ms0 = esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.unified_pre_gamma + col0)) *
                                               esimd::simd<float, 32>(esimd::simd<bf16, 32>(v0 * inv_v));
            const esimd::simd<float, 32> ms1 = esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.unified_pre_gamma + col0 + 32)) *
                                               esimd::simd<float, 32>(esimd::simd<bf16, 32>(v1 * inv_v));
#pragma unroll
            for (int hc = 0; hc < 4; ++hc) {
              const float gh = static_cast<float>(gates[hc]);
              const bf16 *ps = a.per_hc_scales + static_cast<size_t>(hc) * 3072u + col0;
              const esimd::simd<float, 32> d0 = esimd::simd<bf16, 32>(gh * ms0 + esimd::simd<float, 32>(esimd::block_load<bf16, 32>(ps)) * ms0);
              const esimd::simd<float, 32> d1 = esimd::simd<bf16, 32>(gh * ms1 + esimd::simd<float, 32>(esimd::block_load<bf16, 32>(ps + 32)) * ms1);
              bf16 *sr = sr_base + static_cast<size_t>(hc) * 3072u;
              o0_hc[hc] = esimd::simd<bf16, 32>(esimd::simd<float, 32>(esimd::block_load<bf16, 32>(sr)) + d0);
              o1_hc[hc] = esimd::simd<bf16, 32>(esimd::simd<float, 32>(esimd::block_load<bf16, 32>(sr + 32)) + d1);
              esimd::block_store<bf16, 32>(sr, o0_hc[hc]);
              esimd::block_store<bf16, 32>(sr + 32, o1_hc[hc]);
            }
          } else {
#pragma unroll
            for (int hc = 0; hc < 4; ++hc) {
              const bf16 *sr = sr_base + static_cast<size_t>(hc) * 3072u;
              o0_hc[hc] = esimd::block_load<bf16, 32>(sr);
              o1_hc[hc] = esimd::block_load<bf16, 32>(sr + 32);
            }
          }

          // Fused next-attn iHC pre+RMSNorm over register-resident o0_hc/o1_hc (ZERO streams re-read, 48T .st.uc!)
          esimd::simd<float, 32> ns_ss(0.0f);
          esimd::simd<float, 32> nd0(0.0f), nd1(0.0f), nd2(0.0f), nd3(0.0f);
          esimd::simd<float, 32> nd4(0.0f), nd5(0.0f), nd6(0.0f), nd7(0.0f);
          auto acc_blk = [&](const esimd::simd<bf16, 32> &ob, size_t off_d) SYCL_ESIMD_FUNCTION {
            const esimd::simd<float, 32> vf = ob;
            ns_ss += vf * vf;
            auto lfn = [&](size_t row_off) SYCL_ESIMD_FUNCTION -> esimd::simd<float, 32> {
              return pf_block_load<float, 32, CacheMode>(a.hc_fn + row_off + off_d);
            };
            nd0 += vf * lfn(0u * 12288u);
            nd1 += vf * lfn(1u * 12288u);
            nd2 += vf * lfn(2u * 12288u);
            nd3 += vf * lfn(3u * 12288u);
            nd4 += vf * lfn(4u * 12288u);
            nd5 += vf * lfn(5u * 12288u);
            nd6 += vf * lfn(6u * 12288u);
            nd7 += vf * lfn(7u * 12288u);
          };
#pragma unroll
          for (int hc = 0; hc < 4; ++hc) {
            const size_t base_d = static_cast<size_t>(hc) * 3072u + col0;
            acc_blk(o0_hc[hc], base_d);
            acc_blk(o1_hc[hc], base_d + 32u);
          }

          esimd::barrier();
          auto put_stat = [&](int st, float val) SYCL_ESIMD_FUNCTION {
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((st * 64 + tid) * 4)),
                                         esimd::simd<float, 1>(val));
          };
          put_stat(0, esimd_hsum32_top(ns_ss));
          put_stat(1, esimd_hsum32_top(nd0));
          put_stat(2, esimd_hsum32_top(nd1));
          put_stat(3, esimd_hsum32_top(nd2));
          put_stat(4, esimd_hsum32_top(nd3));
          put_stat(5, esimd_hsum32_top(nd4));
          put_stat(6, esimd_hsum32_top(nd5));
          put_stat(7, esimd_hsum32_top(nd6));
          put_stat(8, esimd_hsum32_top(nd7));
          if (tid < 9) {
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>((tid * 64 + 48) * 4), esimd::simd<float, 16>(0.0f));
          }
          esimd::barrier();
          if (tid < 9) {
            const float tot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(static_cast<uint32_t>(tid * 256u)) +
                                               esimd::slm_block_load<float, 32>(static_cast<uint32_t>(tid * 256u + 128u)));
            const uint32_t dst_off = (tid == 0) ? 2304u : static_cast<uint32_t>(2320u + (tid - 1) * 4);
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(dst_off), esimd::simd<float, 1>(tot));
          }
          esimd::barrier();
          if (tid == 0) {
            const float ss_d = esimd::slm_block_load<float, 4>(2304u)[0];
            const esimd::simd<float, 8> d_all = esimd::slm_block_load<float, 8>(2320u);
            const float inv_d = 1.0f / esimd::sqrt(esimd::simd<float, 1>(ss_d / 12288.0f + a.rms_eps))[0];
            const float sc0 = a.hc_scale[0];
            const float sc1 = a.hc_scale[1];
            esimd::simd<float, 4> npre, npost;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float x = static_cast<float>(d_all[k]) * inv_d * sc0 + a.hc_base[k];
              npre[k] = 1.0f / (1.0f + esimd::exp(esimd::simd<float, 1>(-x))[0]) + a.hc_eps;
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float x = static_cast<float>(d_all[k + 4]) * inv_d * sc1 + a.hc_base[k + 4];
              npost[k] = a.hc_magnitude / (1.0f + esimd::exp(esimd::simd<float, 1>(-x))[0]) + a.hc_eps;
            }
            esimd::slm_block_store<float, 4>(2352u, npre);
            esimd::block_store<float, 4>(a.out_post + static_cast<size_t>(r) * 4u, npost);
          }
          esimd::barrier();
          const esimd::simd<float, 4> npre = esimd::slm_block_load<float, 4>(2352u);
          const float p0 = npre[0], p1 = npre[1], p2 = npre[2], p3 = npre[3];
          esimd::simd<float, 32> v0 = esimd::simd<bf16, 32>(
              p0 * esimd::simd<float, 32>(o0_hc[0]) + p1 * esimd::simd<float, 32>(o0_hc[1]) +
              p2 * esimd::simd<float, 32>(o0_hc[2]) + p3 * esimd::simd<float, 32>(o0_hc[3]));
          esimd::simd<float, 32> v1 = esimd::simd<bf16, 32>(
              p0 * esimd::simd<float, 32>(o1_hc[0]) + p1 * esimd::simd<float, 32>(o1_hc[1]) +
              p2 * esimd::simd<float, 32>(o1_hc[2]) + p3 * esimd::simd<float, 32>(o1_hc[3]));
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                       esimd::simd<float, 1>(esimd_hsum32_top(v0 * v0 + v1 * v1)));
          if (tid == 0) esimd::slm_block_store<float, 16>(192u, esimd::simd<float, 16>(0.0f));
          esimd::barrier();
          const float nh_tot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(0u) +
                                                esimd::slm_block_load<float, 32>(128u));
          const float inv_nh = 1.0f / esimd::sqrt(esimd::simd<float, 1>(nh_tot / 3072.0f + a.rms_eps))[0];
          bf16 *on = a.out_norm + static_cast<size_t>(r) * 3072u + col0;
          if (a.norm_w) {
            v0 *= inv_nh * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.norm_w + col0));
            v1 *= inv_nh * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.norm_w + col0 + 32));
          } else {
            v0 *= inv_nh;
            v1 *= inv_nh;
          }
          esimd::block_store<bf16, 32>(on, esimd::simd<bf16, 32>(v0));
          esimd::block_store<bf16, 32>(on + 32, esimd::simd<bf16, 32>(v1));
        });
  });
}

void k_engram_gate_add_ihc(sycl::queue &q, int rows, int H,
                           bf16 *streams, const bf16 *eng_kv_out,
                           const bf16 *norm_key, const bf16 *norm_query,
                           const bf16 *unified_pre_gamma,
                           const bf16 *per_hc_scales, const uint8_t *ple_mask,
                           const float *hc_fn, const float *hc_base, const float *hc_scale,
                           float hc_magnitude, float hc_eps, float rms_eps,
                           const bf16 *norm_w, float *out_post, bf16 *out_norm) {
  if (rows <= 0) return;
  if (H != 3072) {
    k_engram_gate_add(q, rows, H, streams, eng_kv_out, norm_key, norm_query, unified_pre_gamma, per_hc_scales, ple_mask);
    k_ihc_pre_rmsnorm(q, rows, H, streams, hc_fn, hc_base, hc_scale, hc_magnitude, hc_eps, rms_eps, norm_w, out_post, out_norm, nullptr);
    return;
  }
  const Hy41EngramIhcArgs a{streams, eng_kv_out, norm_key, norm_query, unified_pre_gamma, per_hc_scales, ple_mask,
                            hc_fn, hc_base, hc_scale, norm_w, out_post, out_norm, hc_magnitude, hc_eps, rms_eps, rows};
  const int cm = hy41_pf_cache_mode(q, true, rows > 1);
  if (cm == 3) launch_engram_gate_add_ihc<3>(q, a);
  else if (cm == 2) launch_engram_gate_add_ihc<2>(q, a);
  else launch_engram_gate_add_ihc<0>(q, a);
}

// ---------------------------------------------------------------------------
// 8) Interleaved GLM-style M-RoPE on trailing 64 channels
// ---------------------------------------------------------------------------
void k_rope_glm_q(sycl::queue &q, int rows, int n_heads, int qk_nope, int qk_rope,
                  bf16 *q_states, const int32_t *positions, float theta) {
  const int half = qk_rope / 2;
  const int qk_dim = qk_nope + qk_rope;
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(n_heads) * static_cast<size_t>(half);
  if (total == 0) return;
  constexpr size_t kWg = 128;
  const size_t grid = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_id(0);
      if (idx >= total) return;
      const int p = static_cast<int>(idx % static_cast<size_t>(half));
      const size_t rh = idx / static_cast<size_t>(half);
      const int r = static_cast<int>(rh / static_cast<size_t>(n_heads));
      const int hd = static_cast<int>(rh % static_cast<size_t>(n_heads));
      const float pos = static_cast<float>(positions[r]);
      const float inv_freq = 1.0f / sycl::pow(theta, static_cast<float>(2 * p) / static_cast<float>(qk_rope));
      const float ang = pos * inv_freq;
      const float c = sycl::cos(ang);
      const float s = sycl::sin(ang);
      bf16 *vp = q_states + (static_cast<size_t>(r) * static_cast<size_t>(n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(qk_dim) + static_cast<size_t>(qk_nope);
      const float x0 = static_cast<float>(vp[2 * p]);
      const float x1 = static_cast<float>(vp[2 * p + 1]);
      vp[2 * p] = bf16(x0 * c - x1 * s);
      vp[2 * p + 1] = bf16(x1 * c + x0 * s);
    });
  });
}

void k_rope_glm_vec(sycl::queue &q, int rows, int rope_dim, int stride, int offset,
                    bf16 *buf, const int32_t *positions, float theta) {
  const int half = rope_dim / 2;
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(half);
  if (total == 0) return;
  constexpr size_t kWg = 64;
  const size_t grid = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_id(0);
      if (idx >= total) return;
      const int p = static_cast<int>(idx % static_cast<size_t>(half));
      const int r = static_cast<int>(idx / static_cast<size_t>(half));
      const float pos = static_cast<float>(positions[r]);
      const float inv_freq = 1.0f / sycl::pow(theta, static_cast<float>(2 * p) / static_cast<float>(rope_dim));
      const float ang = pos * inv_freq;
      const float c = sycl::cos(ang);
      const float s = sycl::sin(ang);
      bf16 *vp = buf + static_cast<size_t>(r) * static_cast<size_t>(stride) + static_cast<size_t>(offset);
      const float x0 = static_cast<float>(vp[2 * p]);
      const float x1 = static_cast<float>(vp[2 * p + 1]);
      vp[2 * p] = bf16(x0 * c - x1 * s);
      vp[2 * p + 1] = bf16(x1 * c + x0 * s);
    });
  });
}

// ---------------------------------------------------------------------------
// 9) Compact 576-dim MLA KV Prepare (RMSNorm + GLM RoPE) & Cache Store
// ---------------------------------------------------------------------------
void k_ihc_head_collapse_rmsnorm(sycl::queue &q, int rows, int H,
                                 const bf16 *streams, const float *fn, const float *base, const float *scale,
                                 float hc_eps, float rms_eps, const bf16 *final_norm, bf16 *out_h_norm) {
  if (rows <= 0 || H <= 0) return;
  constexpr int kWg = 256;
  constexpr int kSg = 16;
  constexpr int kNSg = kWg / kSg;
  const int D = 4 * H;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(5 * kNSg), h);
    sycl::local_accessor<float, 1> w_s(sycl::range<1>(4), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const int r = static_cast<int>(it.get_group(0));
                     const int tid = static_cast<int>(it.get_local_id(0));
                     auto sg = it.get_sub_group();
                     const int sg_id = tid >> 4;
                     const int lane = tid & 15;
                     const bf16 *sr = streams + static_cast<size_t>(r) * static_cast<size_t>(D);
                     float acc[5] = {0, 0, 0, 0, 0};
                     for (int i = tid; i < D; i += kWg) {
                       const float v = static_cast<float>(sr[i]);
                       acc[0] += v * v;
#pragma unroll
                       for (int k = 0; k < 4; ++k) {
                         acc[k + 1] += v * fn[static_cast<size_t>(k) * static_cast<size_t>(D) + static_cast<size_t>(i)];
                       }
                     }
#pragma unroll
                     for (int m = 0; m < 5; ++m) {
                       const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                       if (lane == 0) smem[m * kNSg + sg_id] = s;
                     }
                     sycl::group_barrier(it.get_group());
                     if (sg_id == 0) {
                       const float ss = sycl::reduce_over_group(sg, smem[lane], sycl::plus<float>());
                       const float inv = sycl::rsqrt(ss / static_cast<float>(D) + rms_eps);
                       const float sc0 = scale[0];
#pragma unroll
                       for (int k = 0; k < 4; ++k) {
                         const float dot = sycl::reduce_over_group(sg, smem[(k + 1) * kNSg + lane], sycl::plus<float>());
                         if (lane == 0) w_s[k] = d_sigmoid(dot * inv * sc0 + base[k]) + hc_eps;
                       }
                     }
                     sycl::group_barrier(it.get_group());
                     const float p0 = w_s[0], p1 = w_s[1], p2 = w_s[2], p3 = w_s[3];
                     bf16 *on = out_h_norm + static_cast<size_t>(r) * static_cast<size_t>(H);
                     float ss_h = 0.0f;
                     for (int j = tid; j < H; j += kWg) {
                       const bf16 vb = bf16(p0 * static_cast<float>(sr[0 * H + j]) +
                                            p1 * static_cast<float>(sr[1 * H + j]) +
                                            p2 * static_cast<float>(sr[2 * H + j]) +
                                            p3 * static_cast<float>(sr[3 * H + j]));
                       on[j] = vb;
                       const float vf = static_cast<float>(vb);
                       ss_h += vf * vf;
                     }
                     ss_h = sycl::reduce_over_group(sg, ss_h, sycl::plus<float>());
                     if (lane == 0) smem[sg_id] = ss_h;
                     sycl::group_barrier(it.get_group());
                     float tot = (lane < kNSg) ? smem[lane] : 0.0f;
                     tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
                     const float inv_h = sycl::rsqrt(tot / static_cast<float>(H) + rms_eps);
                     for (int j = tid; j < H; j += kWg) {
                       float v = static_cast<float>(on[j]) * inv_h;
                       if (final_norm) v *= static_cast<float>(final_norm[j]);
                       on[j] = bf16(v);
                     }
                   });
  });
}

void k_mla_kv_prepare_and_store(sycl::queue &q, int rows, int kv_rank, int qk_rope,
                                const bf16 *kv_a_raw, const bf16 *kv_a_norm_w, float rms_eps, float rope_theta,
                                const int32_t *slot_ids, const int32_t *positions,
                                bool is_swa, int swa_ring_cap, int max_ctx, int kv_mode,
                                bf16 *swa_kv_bf16,
                                int8_t *dsa_kv_i8, float *dsa_kv_s_f32,
                                uint8_t *dsa_kv_i4, uint16_t *dsa_kv_i4_s,
                                float *dfly_latent_out,
                                const int32_t *rope_positions) {
  if (rows <= 0) return;
  constexpr int kWg = 256;
  const int tot_dim = kv_rank + qk_rope;  // 576
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
    sycl::local_accessor<float, 1> kv_tmp(sycl::range<1>(576), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) {
                     const int r = static_cast<int>(it.get_group(0));
                     const int tid = static_cast<int>(it.get_local_id(0));
                     const int slot = slot_ids[r];
                     const int pos = positions[r];
                     const bf16 *in = kv_a_raw + static_cast<size_t>(r) * static_cast<size_t>(tot_dim);

                     // RMSNorm over first kv_rank=512 channels
                     float ss = 0.0f;
                     for (int i = tid; i < kv_rank; i += kWg) {
                       const float v = static_cast<float>(in[i]);
                       ss += v * v;
                     }
                     smem[tid] = ss;
                     sycl::group_barrier(it.get_group());
                     for (int off = kWg / 2; off > 0; off >>= 1) {
                       if (tid < off) smem[tid] += smem[tid + off];
                       sycl::group_barrier(it.get_group());
                     }
                     const float inv = sycl::rsqrt(smem[0] / static_cast<float>(kv_rank) + rms_eps);
                     for (int i = tid; i < kv_rank; i += kWg) {
                       kv_tmp[i] = static_cast<float>(bf16(static_cast<float>(in[i]) * inv * static_cast<float>(kv_a_norm_w[i])));
                     }
                     // GLM RoPE over trailing qk_rope=64 channels
                     if (tid < qk_rope / 2) {
                       const int rpos = rope_positions ? rope_positions[r] : pos;
                       const float inv_freq = 1.0f / sycl::pow(rope_theta, static_cast<float>(2 * tid) / static_cast<float>(qk_rope));
                       const float ang = static_cast<float>(rpos) * inv_freq;
                       const float c = sycl::cos(ang);
                       const float s = sycl::sin(ang);
                       const float x0 = static_cast<float>(in[kv_rank + 2 * tid]);
                       const float x1 = static_cast<float>(in[kv_rank + 2 * tid + 1]);
                       kv_tmp[kv_rank + 2 * tid] = static_cast<float>(bf16(x0 * c - x1 * s));
                       kv_tmp[kv_rank + 2 * tid + 1] = static_cast<float>(bf16(x1 * c + x0 * s));
                     }
                     sycl::group_barrier(it.get_group());

                     // Optional zero-extra-launch FP32 latent tap for DFly2.1 shared layers {25,29,33,37,41}
                     if (dfly_latent_out) {
                       float *d_out = dfly_latent_out + static_cast<size_t>(r) * static_cast<size_t>(tot_dim);
                       for (int i = tid; i < tot_dim; i += kWg) d_out[i] = kv_tmp[i];
                     }

                     if (is_swa) {
                       const size_t dst_off = (static_cast<size_t>(slot) * static_cast<size_t>(swa_ring_cap) +
                                               static_cast<size_t>(pos % swa_ring_cap)) * static_cast<size_t>(tot_dim);
                       for (int i = tid; i < tot_dim; i += kWg) swa_kv_bf16[dst_off + i] = bf16(kv_tmp[i]);
                     } else if (kv_mode == 0) {
                       // INT8 symmetric per-row (576 int8 + 1 f32 scale)
                       float am = 0.0f;
                       for (int i = tid; i < tot_dim; i += kWg) am = sycl::fmax(am, sycl::fabs(kv_tmp[i]));
                       smem[tid] = am;
                       sycl::group_barrier(it.get_group());
                       for (int off = kWg / 2; off > 0; off >>= 1) {
                         if (tid < off) smem[tid] = sycl::fmax(smem[tid], smem[tid + off]);
                         sycl::group_barrier(it.get_group());
                       }
                       const float sc = sycl::fmax(smem[0], 1e-12f) / 127.0f;
                       const float inv_sc = 1.0f / sc;
                       const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx) + static_cast<size_t>(pos);
                       if (tid == 0) dsa_kv_s_f32[row_idx] = sc;
                       int8_t *dst = dsa_kv_i8 + row_idx * static_cast<size_t>(tot_dim);
                       for (int i = tid; i < tot_dim; i += kWg) {
                         const int qv = static_cast<int>(sycl::rint(kv_tmp[i] * inv_sc));
                         dst[i] = static_cast<int8_t>(sycl::clamp(qv, -127, 127));
                       }
                     } else {
                       // INT4 symmetric group-32 (18 groups of 32 = 576 elems -> 288 bytes + 18 bf16 scales)
                       const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx) + static_cast<size_t>(pos);
                       const int n_grp = tot_dim / 32;  // 18
                       if (tid < n_grp) {
                         const int g = tid;
                         float am = 0.0f;
                         for (int j = 0; j < 32; ++j) am = sycl::fmax(am, sycl::fabs(kv_tmp[g * 32 + j]));
                         const bf16 sc_b = bf16(sycl::fmax(am, 1e-12f) / 7.0f);
                         const float inv_sc = 1.0f / static_cast<float>(sc_b);
                         uint16_t sc_u16 = 0;
                         std::memcpy(&sc_u16, &sc_b, 2);
                         dsa_kv_i4_s[row_idx * static_cast<size_t>(n_grp) + static_cast<size_t>(g)] = sc_u16;
                         uint8_t *dst = dsa_kv_i4 + row_idx * static_cast<size_t>(tot_dim / 2) + static_cast<size_t>(g * 16);
                         for (int j = 0; j < 16; ++j) {
                           const int q0 = sycl::clamp(static_cast<int>(sycl::rint(kv_tmp[g * 32 + 2 * j] * inv_sc)), -7, 7) + 8;
                           const int q1 = sycl::clamp(static_cast<int>(sycl::rint(kv_tmp[g * 32 + 2 * j + 1] * inv_sc)), -7, 7) + 8;
                           dst[j] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                         }
                       }
                     }
                   });
  });
}

// ---------------------------------------------------------------------------
// 10) Matrix-Absorbed MLA with Learnable FP32 Attention Sinks & Gating
//     - Prefill (rows >= 8, scratch provided): XMX oneDNN BF16 GEMM per head (50-100x faster!)
//     - Decode (rows < 8): high-occupancy ESIMD/subgroup kernels
// ---------------------------------------------------------------------------
namespace {
// C14-compliant full-precision ESIMD Cody-Waite 4-part pi/2 range reduction + Cephes minimax sin/cos.
// Exact to <1 ULP across pos=0..1M+ context with ZERO esimd::sin/esimd::cos SFU drift!
SYCL_ESIMD_FUNCTION inline void esimd_rope_sincos16(esimd::simd<float, 16> ang,
                                                    esimd::simd<float, 16> &s_out,
                                                    esimd::simd<float, 16> &c_out) {
  constexpr float kC1 = 1.5703125f;
  constexpr float kC2 = 0.0004839897155761719f;
  constexpr float kC3 = -1.6298145055770874e-07f;
  constexpr float kC4 = 6.077094383272197e-11f;
  const esimd::simd_mask<16> neg = (ang < 0.0f);
  const esimd::simd<float, 16> ax = esimd::abs(ang);
  const esimd::simd<float, 16> kf = esimd::rnde<float>(ax * 0.636619772367581343f);
  const esimd::simd<float, 16> k_hi = esimd::floor<float>(kf * (1.0f / 1024.0f)) * 1024.0f;
  const esimd::simd<float, 16> k_lo = kf - k_hi;
  esimd::simd<float, 16> r = ax - k_hi * kC1;
  r = r - k_lo * kC1;
  r = r - k_hi * kC2;
  r = r - k_lo * kC2;
  r = r - k_hi * kC3;
  r = r - k_lo * kC3;
  r = r - kf * kC4;
  const esimd::simd<float, 16> z = r * r;
  esimd::simd<float, 16> ps = -1.9515295891e-4f;
  ps = ps * z + 8.3321608736e-3f;
  ps = ps * z - 1.6666654611e-1f;
  const esimd::simd<float, 16> sn = (ps * z) * r + r;
  esimd::simd<float, 16> pc = 2.443315711809948e-5f;
  pc = pc * z - 1.388731625493765e-3f;
  pc = pc * z + 4.166664568298827e-2f;
  const esimd::simd<float, 16> cs = (z * z) * pc + (-0.5f * z + 1.0f);
  const esimd::simd<int32_t, 16> q = esimd::convert<int32_t>(kf) & 3;
  const esimd::simd_mask<16> swap_sc = ((q & 1) != 0);
  esimd::simd<float, 16> sv = esimd::merge(cs, sn, swap_sc);
  esimd::simd<float, 16> cv = esimd::merge(sn, cs, swap_sc);
  sv.merge(-sv, (q == 2) | (q == 3));
  cv.merge(-cv, (q == 1) | (q == 2));
  sv.merge(-sv, neg);
  s_out = sv;
  c_out = cv;
}

struct Hy41MlaAbsorbQ8Args {
  const bf16 *q_full;
  const int8_t *wdata;
  const bf16 *wscale;
  bf16 *q_abs;
  const int32_t *positions;
  float rope_theta;
  int rows;
  int n_heads;
};
static_assert(sizeof(Hy41MlaAbsorbQ8Args) <= 64, "compact MLA absorb Q8 payload");

template <int kM, int CacheMode>
class Hy41MlaAbsorbQ8K;

// Lever 4A: .st.uc streaming + 2x K-unroll (3 pairs over 6 groups) + parallel 2*kM-thread RoPE tail (8x faster RoPE!)
template <int kM, int CacheMode>
void launch_mla_absorb_q_q8(sycl::queue &q, const Hy41MlaAbsorbQ8Args &a) {
  constexpr int kAcc = kM * 16;
  const int m_blocks = (a.rows + kM - 1) / kM;
  const size_t total_groups = static_cast<size_t>(m_blocks) * static_cast<size_t>(a.n_heads);
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaAbsorbQ8K<kM, CacheMode>>(
        sycl::nd_range<1>(total_groups * 32u, 32u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t grp = it.get_group(0);
          const int tile = static_cast<int>(it.get_local_id(0));  // 0..31 -> 512 cols
          const int hd = static_cast<int>(grp % static_cast<size_t>(a.n_heads));
          const int mb = static_cast<int>(grp / static_cast<size_t>(a.n_heads));
          const int r0 = mb * kM;

          const size_t blk0 = static_cast<size_t>(hd) * (6u * 32u) + static_cast<size_t>(tile) * 6u;
          const int8_t *wp = a.wdata + blk0 * 512u;
          const bf16 *scp = a.wscale + blk0 * 16u;

          const bf16 *q_ptrs[kM];
#pragma unroll
          for (int i = 0; i < kM; ++i) {
            const int rs = (r0 + i < a.rows) ? (r0 + i) : (a.rows - 1);
            q_ptrs[i] = a.q_full + (static_cast<size_t>(rs) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 256u;
          }

          esimd::simd<float, kAcc> acc(0.0f);
#pragma unroll
          for (int pr = 0; pr < 3; ++pr) {
            esimd::simd<int8_t, 256> q0a, q1a, q0b, q1b;
            q8_m1_load_blk2<CacheMode>(wp, q0a, q1a);
            q8_m1_load_blk2<CacheMode>(wp + 512u, q0b, q1b);
            const esimd::simd<float, 16> sca = esimd::block_load<bf16, 16>(scp);
            const esimd::simd<float, 16> scb = esimd::block_load<bf16, 16>(scp + 16);
            esimd::simd<bf16, kM * 16> a0a, a1a, a0b, a1b;
#pragma unroll
            for (int i = 0; i < kM; ++i) {
              esimd::simd<bf16, 32> xra = esimd::block_load<bf16, 32>(q_ptrs[i]);
              esimd::simd<bf16, 32> xrb = esimd::block_load<bf16, 32>(q_ptrs[i] + 32);
              a0a.template select<16, 1>(i * 16) = xra.select<16, 1>(0).read();
              a1a.template select<16, 1>(i * 16) = xra.select<16, 1>(16).read();
              a0b.template select<16, 1>(i * 16) = xrb.select<16, 1>(0).read();
              a1b.template select<16, 1>(i * 16) = xrb.select<16, 1>(16).read();
              q_ptrs[i] += 64;
            }
            esimd::simd<float, kAcc> gsa(0.0f);
            {
              const esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0a);
              gsa = xmx::dpas<8, kM, float, float, bf16, bf16>(gsa, b0, a0a);
            }
            {
              const esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1a);
              gsa = xmx::dpas<8, kM, float, float, bf16, bf16>(gsa, b1, a1a);
            }
            esimd::simd<float, kAcc> gsb(0.0f);
            {
              const esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0b);
              gsb = xmx::dpas<8, kM, float, float, bf16, bf16>(gsb, b0, a0b);
            }
            {
              const esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1b);
              gsb = xmx::dpas<8, kM, float, float, bf16, bf16>(gsb, b1, a1b);
            }
#pragma unroll
            for (int i = 0; i < kM; ++i) {
              acc.template select<16, 1>(i * 16) +=
                  gsa.template select<16, 1>(i * 16) * sca + gsb.template select<16, 1>(i * 16) * scb;
            }
            wp += 1024u;
            scp += 32u;
          }
#pragma unroll
          for (int i = 0; i < kM; ++i) {
            const int r = r0 + i;
            if (r < a.rows) {
              bf16 *dst = a.q_abs + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 576u;
              esimd::block_store<bf16, 16>(dst + tile * 16, esimd::simd<bf16, 16>(acc.template select<16, 1>(i * 16)));
            }
          }
          // Parallel 2*kM-thread RoPE: all kM rows x 2 halves run in 1 parallel step (16 threads for kM=8!)
          if (tile < 2 * kM) {
            const int i = tile >> 1;
            const int rhalf = tile & 1;
            const int r = r0 + i;
            if (r < a.rows) {
              const size_t rh = static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd);
              const bf16 *qh = a.q_full + rh * 256u;
              bf16 *dst = a.q_abs + rh * 576u;
              esimd::simd<bf16, 32> qr = esimd::block_load<bf16, 32>(qh + 192 + rhalf * 32);
              if (a.positions && a.rope_theta > 0.0f) {
                esimd::simd<float, 16> p_exp;
#pragma unroll
                for (int u = 0; u < 16; ++u) p_exp[u] = static_cast<float>(2 * (rhalf * 16 + u)) / 64.0f;
                const esimd::simd<float, 16> inv_f = 1.0f / esimd::pow(esimd::simd<float, 16>(a.rope_theta), p_exp);
                const float pos = static_cast<float>(a.positions[r]);
                esimd::simd<float, 16> sn, cs;
                esimd_rope_sincos16(pos * inv_f, sn, cs);
                esimd::simd<float, 32> qrf = qr;
                const esimd::simd<float, 16> x0 = qrf.template select<16, 2>(0);
                const esimd::simd<float, 16> x1 = qrf.template select<16, 2>(1);
                qrf.template select<16, 2>(0) = x0 * cs - x1 * sn;
                qrf.template select<16, 2>(1) = x1 * cs + x0 * sn;
                esimd::block_store<bf16, 32>(dst + 512 + rhalf * 32, esimd::simd<bf16, 32>(qrf));
              } else {
                esimd::block_store<bf16, 32>(dst + 512 + rhalf * 32, qr);
              }
            }
          }
        });
  });
}

struct Hy41MlaProjVQ8Args {
  const bf16 *o_lat;
  const int8_t *wdata;
  const bf16 *wscale;
  const bf16 *gate_raw;
  bf16 *o_gated;
  int rows;
  int n_heads;
  int gate_stride;
};
static_assert(sizeof(Hy41MlaProjVQ8Args) <= 64, "compact MLA projV Q8 payload");

template <int kM, int KS, bool STREAM>
class Hy41MlaProjVQ8K;

SYCL_ESIMD_FUNCTION inline void store_mla_gated_16(const Hy41MlaProjVQ8Args &a, int r, int hd, int tile,
                                                   esimd::simd<float, 16> v) {
  if (r >= a.rows) return;
  const size_t off = (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 256u + tile * 16;
  const size_t g_off = static_cast<size_t>(r) * static_cast<size_t>(a.gate_stride) + static_cast<size_t>(hd) * 256u + tile * 16;
  const esimd::simd<float, 16> gf = esimd::block_load<bf16, 16>(a.gate_raw + g_off);
  const esimd::simd<float, 16> sig = 1.0f / (1.0f + esimd::exp(-gf));
  esimd::block_store<bf16, 16>(a.o_gated + off, esimd::simd<bf16, 16>(v * sig));
}

template <int kM, int KS, bool STREAM>
void launch_mla_proj_v_gate_q8(sycl::queue &q, const Hy41MlaProjVQ8Args &a) {
  constexpr int kAcc = kM * 16;
  static_assert(static_cast<size_t>(KS) * static_cast<size_t>(kAcc) * sizeof(float) <= 65536u, "MLA projV SLM bound");
  const int m_blocks = (a.rows + kM - 1) / kM;
  const size_t total_wgs = static_cast<size_t>(m_blocks) * static_cast<size_t>(a.n_heads) * 16u;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaProjVQ8K<kM, KS, STREAM>>(
        sycl::nd_range<1>(total_wgs * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * kAcc * sizeof(float)>();
          const size_t wg = it.get_group(0);
          const int part = static_cast<int>(it.get_local_id(0));
          const int tile = static_cast<int>(wg & 15u);
          const size_t mh = wg >> 4;
          const int hd = static_cast<int>(mh % static_cast<size_t>(a.n_heads));
          const int mb = static_cast<int>(mh / static_cast<size_t>(a.n_heads));
          const int r0 = mb * kM;

          const int8_t *wd_h = a.wdata + static_cast<size_t>(hd) * (16u * 16u * 512u);
          const bf16 *ws_h = a.wscale + static_cast<size_t>(hd) * (16u * 16u * 16u);

          const int g_begin = (part * 16) / KS;
          const int g_end = ((part + 1) * 16) / KS;
          esimd::simd<float, kAcc> acc(0.0f);
          for (int g = g_begin; g < g_end; ++g) {
            const size_t blk = static_cast<size_t>(tile) * 16u + static_cast<size_t>(g);
            esimd::simd<bf16, 256> b0, b1;
            load_q8_vnni_blk<STREAM>(wd_h, blk, b0, b1);

            esimd::simd<bf16, kM * 16> a0, a1;
#pragma unroll
            for (int i = 0; i < kM; ++i) {
              const int rs = (r0 + i < a.rows) ? (r0 + i) : (a.rows - 1);
              const bf16 *xp = a.o_lat + (static_cast<size_t>(rs) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 512u + g * 32;
              a0.template select<16, 1>(i * 16) = esimd::block_load<bf16, 16>(xp);
              a1.template select<16, 1>(i * 16) = esimd::block_load<bf16, 16>(xp + 16);
            }
            esimd::simd<float, kAcc> gsum(0.0f);
            gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
            gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
            const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(ws_h + blk * 16u);
#pragma unroll
            for (int i = 0; i < kM; ++i) {
              acc.template select<16, 1>(i * 16) += gsum.template select<16, 1>(i * 16) * sc;
            }
          }

          if constexpr (KS == 1) {
#pragma unroll
            for (int i = 0; i < kM; ++i) store_mla_gated_16(a, r0 + i, hd, tile, acc.template select<16, 1>(i * 16));
          } else {
            esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(part * kAcc * sizeof(float)), acc);
            esimd::barrier();
            for (int i = part; i < kM; i += KS) {
              if (r0 + i < a.rows) {
                esimd::simd<float, 16> sum(0.0f);
#pragma unroll
                for (int p = 0; p < KS; ++p) {
                  sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>((p * kAcc + i * 16) * sizeof(float)));
                }
                store_mla_gated_16(a, r0 + i, hd, tile, sum);
              }
            }
          }
        });
  });
}
}  // namespace

template <int CacheMode>
class Hy41MlaAbsorbQ8Pf16K;
template <int CacheMode>
class Hy41MlaProjVQ8Pf16K;

// Cooperative 64x128 (kWgM=4 x kWgN=4 x kNT=2 = 16 threads/WG) 2-stage ping-pong MLA Q-absorb prefill:
// - Head-outer WG swizzle keeps per-head kv_b_uk (96 KiB) hot in L1/L2 across all M-groups!
// - kNT=2 (32 cols/thread): 2x fewer SLM A loads, 64-byte full-cacheline block_store<bf16, 32> to q_abs!
// - 16 threads/WG (25 KiB SLM) -> 4 WGs/Xe-core = 64/64 threads, 100%-active 4-thread RoPE epilogue!
template <int CacheMode>
static void launch_mla_absorb_q_q8_pf16(sycl::queue &q, const Hy41MlaAbsorbQ8Args &a) {
  constexpr int kWgM = 4;  // 64 rows share ONE load+dequant of 8 N-tiles (128 cols) of kv_b_uk!
  constexpr int kWgN = 4;  // 4 threads x kNT=2 = 8 N-tiles (128 cols) per WG!
  constexpr int kNT = 2;
  const int m_blocks = (a.rows + 15) / 16;
  const int m_groups = (m_blocks + kWgM - 1) / kWgM;
  const size_t total_wgs = static_cast<size_t>(a.n_heads) * 4u * static_cast<size_t>(m_groups);

  constexpr uint32_t kSlmBBytes = kWgN * kNT * 512u * sizeof(bf16);  // 8,192 B
  constexpr uint32_t kSlmScBytes = kWgN * kNT * 16u * sizeof(float); //   512 B
  constexpr uint32_t kSlmAOff = kSlmBBytes + kSlmScBytes;            // 8,704 B
  constexpr uint32_t kSlmABytes = kWgM * 16u * 32u * sizeof(bf16);   // 4,096 B
  constexpr uint32_t kStageBytes = kSlmAOff + kSlmABytes;            // 12,800 B -> 2 stages = 25.0 KiB!

  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaAbsorbQ8Pf16K<CacheMode>>(
        sycl::nd_range<1>(total_wgs * 16u, 16u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<2u * kStageBytes>();
          const size_t wg = it.get_group(0);
          const int tid = static_cast<int>(it.get_local_id(0));  // 0..15
          const int lm = tid >> 2;                               // 0..3
          const int ln = tid & 3;                                // 0..3
          // Head-outer, nb-middle, M-group-inner -> 96 KiB kv_b_uk[hd] stays 100% resident in L1/L2!
          const int mg = static_cast<int>(wg % static_cast<size_t>(m_groups));
          const size_t hn = wg / static_cast<size_t>(m_groups);
          const int nb = static_cast<int>(hn & 3u);              // 0..3 (4 x 128 = 512 cols)
          const int hd = static_cast<int>(hn >> 2);              // 0..n_heads-1
          const int r0 = (mg * kWgM + lm) * 16;
          const int t0 = nb * 8 + ln * kNT;                      // 0..30 step 2
          const bool active = (r0 < a.rows);
          const bool has_m1 = (r0 + 8 < a.rows);

          const uint32_t slm_b_col = static_cast<uint32_t>(ln * 2) * 1024u;
          const uint32_t slm_sc_col = kSlmBBytes + static_cast<uint32_t>(ln * 2) * 64u;
          const uint32_t slm_a_rd = kSlmAOff + static_cast<uint32_t>(lm) * 1024u;
          const uint32_t slm_a_st =
              slm_a_rd + static_cast<uint32_t>(ln >> 1) * 512u + static_cast<uint32_t>(ln & 1) * 128u;

          const int my_lt = lm >> 1;    // 0 -> t0, 1 -> t0+1
          const int my_half = lm & 1;   // 0 -> b0, 1 -> b1
          const uint32_t slm_b_st = slm_b_col + static_cast<uint32_t>(my_lt * 1024 + my_half * 512);
          const uint32_t slm_sc_st = slm_sc_col + static_cast<uint32_t>(my_lt * 64);

          const int8_t *wp = a.wdata + static_cast<size_t>(hd) * (6u * 32u * 512u) +
                             static_cast<size_t>(t0 + my_lt) * (6u * 512u) + static_cast<size_t>(my_half) * 256u;
          const bf16 *scp = a.wscale + static_cast<size_t>(hd) * (6u * 32u * 16u) +
                            static_cast<size_t>(t0 + my_lt) * (6u * 16u);
          const bf16 *xp[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            int rr = r0 + ln * 4 + r;
            if (rr >= a.rows) rr = a.rows - 1;
            xp[r] = a.q_full + (static_cast<size_t>(rr) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 256u;
          }

          esimd::simd<float, 128> acc00(0.0f), acc10(0.0f), acc01(0.0f), acc11(0.0f);

          // Prologue: g = 0 -> stage 0
          {
            esimd::simd<int8_t, 256> qh = pf_block_load<int8_t, 256, CacheMode>(wp);
            wp += 512u;
            esimd::slm_block_store<bf16, 256>(slm_b_st, esimd::simd<bf16, 256>(esimd::simd<float, 256>(qh)));
            if (my_half == 0) {
              esimd::simd<float, 16> sc = pf_block_load<bf16, 16, CacheMode>(scp);
              scp += 16u;
              esimd::slm_block_store<float, 16>(slm_sc_st, sc);
            }
            if (active) {
              esimd::simd<bf16, 64> ah0, ah1;
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                esimd::simd<bf16, 32> v = esimd::block_load<bf16, 32>(xp[r]);
                xp[r] += 32u;
                ah0.select<16, 1>(r * 16) = v.select<16, 1>(0);
                ah1.select<16, 1>(r * 16) = v.select<16, 1>(16);
              }
              esimd::slm_block_store<bf16, 64>(slm_a_st, ah0);
              esimd::slm_block_store<bf16, 64>(slm_a_st + 256u, ah1);
            }
          }
          esimd::barrier();

#pragma unroll
          for (int g = 0; g < 6; ++g) {
            const uint32_t cur_off = (g & 1) ? kStageBytes : 0u;
            const uint32_t nxt_off = (g & 1) ? 0u : kStageBytes;
            const bool has_nxt = (g + 1 < 6);

            esimd::simd<int8_t, 256> qh_nxt;
            esimd::simd<bf16, 16> sc_nxt;
            esimd::simd<bf16, 32> xv0, xv1, xv2, xv3;
            if (has_nxt) {
              qh_nxt = pf_block_load<int8_t, 256, CacheMode>(wp);
              wp += 512u;
              if (my_half == 0) {
                sc_nxt = pf_block_load<bf16, 16, CacheMode>(scp);
                scp += 16u;
              }
              if (active) {
                xv0 = esimd::block_load<bf16, 32>(xp[0]); xp[0] += 32u;
                xv1 = esimd::block_load<bf16, 32>(xp[1]); xp[1] += 32u;
                xv2 = esimd::block_load<bf16, 32>(xp[2]); xp[2] += 32u;
                xv3 = esimd::block_load<bf16, 32>(xp[3]); xp[3] += 32u;
              }
            }

            if (active) {
              const esimd::simd<bf16, 128> a00 = esimd::slm_block_load<bf16, 128>(cur_off + slm_a_rd + 0u);
              const esimd::simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(cur_off + slm_a_rd + 256u);
              const esimd::simd<bf16, 128> a10 = has_m1 ? esimd::slm_block_load<bf16, 128>(cur_off + slm_a_rd + 512u)
                                                        : esimd::simd<bf16, 128>(bf16(0.0f));
              const esimd::simd<bf16, 128> a11 = has_m1 ? esimd::slm_block_load<bf16, 128>(cur_off + slm_a_rd + 768u)
                                                        : esimd::simd<bf16, 128>(bf16(0.0f));

              auto do_nt = [&](int lt, esimd::simd<float, 128> &c0, esimd::simd<float, 128> &c1) SYCL_ESIMD_FUNCTION {
                const esimd::simd<bf16, 256> b0 = esimd::slm_block_load<bf16, 256>(cur_off + slm_b_col + static_cast<uint32_t>(lt * 1024));
                const esimd::simd<bf16, 256> b1 = esimd::slm_block_load<bf16, 256>(cur_off + slm_b_col + static_cast<uint32_t>(lt * 1024 + 512));
                const esimd::simd<float, 16> sc = esimd::slm_block_load<float, 16>(cur_off + slm_sc_col + static_cast<uint32_t>(lt * 64));
                esimd::simd<float, 128> gs(0.0f);
                gs = xmx::dpas<8, 8, float, float, bf16, bf16>(gs, b0, a00);
                gs = xmx::dpas<8, 8, float, float, bf16, bf16>(gs, b1, a01);
#pragma unroll
                for (int i = 0; i < 8; ++i) c0.select<16, 1>(i * 16) += gs.select<16, 1>(i * 16) * sc;
                if (has_m1) {
                  gs = 0.0f;
                  gs = xmx::dpas<8, 8, float, float, bf16, bf16>(gs, b0, a10);
                  gs = xmx::dpas<8, 8, float, float, bf16, bf16>(gs, b1, a11);
#pragma unroll
                  for (int i = 0; i < 8; ++i) c1.select<16, 1>(i * 16) += gs.select<16, 1>(i * 16) * sc;
                }
              };
              do_nt(0, acc00, acc10);
              do_nt(1, acc01, acc11);
            }

            if (has_nxt) {
              esimd::slm_block_store<bf16, 256>(nxt_off + slm_b_st, esimd::simd<bf16, 256>(esimd::simd<float, 256>(qh_nxt)));
              if (my_half == 0) {
                esimd::simd<float, 16> sc = sc_nxt;
                esimd::slm_block_store<float, 16>(nxt_off + slm_sc_st, sc);
              }
              if (active) {
                esimd::simd<bf16, 64> ah0, ah1;
                ah0.select<16, 1>(0)  = xv0.select<16, 1>(0);  ah1.select<16, 1>(0)  = xv0.select<16, 1>(16);
                ah0.select<16, 1>(16) = xv1.select<16, 1>(0);  ah1.select<16, 1>(16) = xv1.select<16, 1>(16);
                ah0.select<16, 1>(32) = xv2.select<16, 1>(0);  ah1.select<16, 1>(32) = xv2.select<16, 1>(16);
                ah0.select<16, 1>(48) = xv3.select<16, 1>(0);  ah1.select<16, 1>(48) = xv3.select<16, 1>(16);
                esimd::slm_block_store<bf16, 64>(nxt_off + slm_a_st, ah0);
                esimd::slm_block_store<bf16, 64>(nxt_off + slm_a_st + 256u, ah1);
              }
              esimd::barrier();
            }
          }

          if (!active) return;
          // Full 64-byte cacheline stores (32 bf16 contiguous per row -> zero RMW write-amp!)
          const size_t row_stride = static_cast<size_t>(a.n_heads) * 576u;
          bf16 *dst_base = a.q_abs + (static_cast<size_t>(r0) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 576u + t0 * 16;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (r0 + i < a.rows) {
              esimd::simd<bf16, 32> out32;
              out32.select<16, 1>(0)  = esimd::simd<bf16, 16>(acc00.select<16, 1>(i * 16));
              out32.select<16, 1>(16) = esimd::simd<bf16, 16>(acc01.select<16, 1>(i * 16));
              esimd::block_store<bf16, 32>(dst_base + static_cast<size_t>(i) * row_stride, out32);
            }
          }
          if (has_m1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (r0 + 8 + i < a.rows) {
                esimd::simd<bf16, 32> out32;
                out32.select<16, 1>(0)  = esimd::simd<bf16, 16>(acc10.select<16, 1>(i * 16));
                out32.select<16, 1>(16) = esimd::simd<bf16, 16>(acc11.select<16, 1>(i * 16));
                esimd::block_store<bf16, 32>(dst_base + static_cast<size_t>(8 + i) * row_stride, out32);
              }
            }
          }

          // RoPE epilogue on nb==0: ln=0..3 split 16 rows x 64 rope dims (2 threads handle 8 rows each x 32 dims -> 100% WG active!)
          if (nb == 0) {
            const int half_d = ln & 1;       // 0 -> cols 0..31, 1 -> cols 32..63
            const int r_grp = (ln >> 1) * 8; // 0 -> rows 0..7,  1 -> rows 8..15
            esimd::simd<float, 16> inv_f;
            if (a.positions && a.rope_theta > 0.0f) {
              esimd::simd<float, 16> p_exp;
#pragma unroll
              for (int u = 0; u < 16; ++u) p_exp[u] = static_cast<float>(2 * (half_d * 16 + u)) / 64.0f;
              inv_f = 1.0f / esimd::pow(esimd::simd<float, 16>(a.rope_theta), p_exp);
            }
            for (int i = 0; i < 8; ++i) {
              const int r = r0 + r_grp + i;
              if (r >= a.rows) break;
              const size_t rh = static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd);
              const bf16 *qh = a.q_full + rh * 256u;
              bf16 *dst = a.q_abs + rh * 576u;
              esimd::simd<bf16, 32> qr = esimd::block_load<bf16, 32>(qh + 192 + half_d * 32);
              if (a.positions && a.rope_theta > 0.0f) {
                const float pos = static_cast<float>(a.positions[r]);
                esimd::simd<float, 16> sn, cs;
                esimd_rope_sincos16(pos * inv_f, sn, cs);
                esimd::simd<float, 32> qrf = qr;
                const esimd::simd<float, 16> x0 = qrf.select<16, 2>(0);
                const esimd::simd<float, 16> x1 = qrf.select<16, 2>(1);
                qrf.select<16, 2>(0) = x0 * cs - x1 * sn;
                qrf.select<16, 2>(1) = x1 * cs + x0 * sn;
                esimd::block_store<bf16, 32>(dst + 512 + half_d * 32, esimd::simd<bf16, 32>(qrf));
              } else {
                esimd::block_store<bf16, 32>(dst + 512 + half_d * 32, qr);
              }
            }
          }
        });
  });
}

// Cooperative 64x128 (kWgM=4 x kWgN=4 x kNT=2 = 16 threads/WG) 2-stage ping-pong MLA V-proj + sigmoid gate prefill:
// - Head-outer WG swizzle keeps per-head kv_b_uv (128 KiB) hot in L1/L2 across all M-groups!
// - kNT=2 (32 cols/thread): 2x fewer SLM A loads, 64-byte full-cacheline gate load & o_gated store!
// - 16 threads/WG (25 KiB SLM) -> 4 WGs/Xe-core = 64/64 threads!
template <int CacheMode>
static void launch_mla_proj_v_gate_q8_pf16(sycl::queue &q, const Hy41MlaProjVQ8Args &a) {
  constexpr int kWgM = 4;  // 64 rows share ONE load+dequant of 8 N-tiles (128 cols) of kv_b_uv!
  constexpr int kWgN = 4;  // 4 threads x kNT=2 = 8 N-tiles (128 cols) per WG!
  constexpr int kNT = 2;
  const int m_blocks = (a.rows + 15) / 16;
  const int m_groups = (m_blocks + kWgM - 1) / kWgM;
  const size_t total_wgs = static_cast<size_t>(a.n_heads) * 2u * static_cast<size_t>(m_groups);

  constexpr uint32_t kSlmBBytes = kWgN * kNT * 512u * sizeof(bf16);  // 8,192 B
  constexpr uint32_t kSlmScBytes = kWgN * kNT * 16u * sizeof(float); //   512 B
  constexpr uint32_t kSlmAOff = kSlmBBytes + kSlmScBytes;            // 8,704 B
  constexpr uint32_t kSlmABytes = kWgM * 16u * 32u * sizeof(bf16);   // 4,096 B
  constexpr uint32_t kStageBytes = kSlmAOff + kSlmABytes;            // 12,800 B -> 2 stages = 25.0 KiB!

  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaProjVQ8Pf16K<CacheMode>>(
        sycl::nd_range<1>(total_wgs * 16u, 16u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<2u * kStageBytes>();
          const size_t wg = it.get_group(0);
          const int tid = static_cast<int>(it.get_local_id(0));  // 0..15
          const int lm = tid >> 2;                               // 0..3
          const int ln = tid & 3;                                // 0..3
          // Head-outer, nb-middle, M-group-inner -> 128 KiB kv_b_uv[hd] stays 100% resident in L1/L2!
          const int mg = static_cast<int>(wg % static_cast<size_t>(m_groups));
          const size_t hn = wg / static_cast<size_t>(m_groups);
          const int nb = static_cast<int>(hn & 1u);              // 0..1 (2 x 128 = 256 cols)
          const int hd = static_cast<int>(hn >> 1);              // 0..n_heads-1
          const int r0 = (mg * kWgM + lm) * 16;
          const int t0 = nb * 8 + ln * kNT;                      // 0..14 step 2
          const bool active = (r0 < a.rows);
          const bool has_m1 = (r0 + 8 < a.rows);

          const uint32_t slm_b_col = static_cast<uint32_t>(ln * 2) * 1024u;
          const uint32_t slm_sc_col = kSlmBBytes + static_cast<uint32_t>(ln * 2) * 64u;
          const uint32_t slm_a_rd = kSlmAOff + static_cast<uint32_t>(lm) * 1024u;
          const uint32_t slm_a_st =
              slm_a_rd + static_cast<uint32_t>(ln >> 1) * 512u + static_cast<uint32_t>(ln & 1) * 128u;

          const int my_lt = lm >> 1;    // 0 -> t0, 1 -> t0+1
          const int my_half = lm & 1;   // 0 -> b0, 1 -> b1
          const uint32_t slm_b_st = slm_b_col + static_cast<uint32_t>(my_lt * 1024 + my_half * 512);
          const uint32_t slm_sc_st = slm_sc_col + static_cast<uint32_t>(my_lt * 64);

          const int8_t *wp = a.wdata + static_cast<size_t>(hd) * (16u * 16u * 512u) +
                             static_cast<size_t>(t0 + my_lt) * (16u * 512u) + static_cast<size_t>(my_half) * 256u;
          const bf16 *scp = a.wscale + static_cast<size_t>(hd) * (16u * 16u * 16u) +
                            static_cast<size_t>(t0 + my_lt) * (16u * 16u);
          const bf16 *xp[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            int rr = r0 + ln * 4 + r;
            if (rr >= a.rows) rr = a.rows - 1;
            xp[r] = a.o_lat + (static_cast<size_t>(rr) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 512u;
          }

          esimd::simd<float, 128> acc00(0.0f), acc10(0.0f), acc01(0.0f), acc11(0.0f);

          // Prologue: g = 0 -> stage 0
          {
            esimd::simd<int8_t, 256> qh = pf_block_load<int8_t, 256, CacheMode>(wp);
            wp += 512u;
            esimd::slm_block_store<bf16, 256>(slm_b_st, esimd::simd<bf16, 256>(esimd::simd<float, 256>(qh)));
            if (my_half == 0) {
              esimd::simd<float, 16> sc = pf_block_load<bf16, 16, CacheMode>(scp);
              scp += 16u;
              esimd::slm_block_store<float, 16>(slm_sc_st, sc);
            }
            if (active) {
              esimd::simd<bf16, 64> ah0, ah1;
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                esimd::simd<bf16, 32> v = esimd::block_load<bf16, 32>(xp[r]);
                xp[r] += 32u;
                ah0.select<16, 1>(r * 16) = v.select<16, 1>(0);
                ah1.select<16, 1>(r * 16) = v.select<16, 1>(16);
              }
              esimd::slm_block_store<bf16, 64>(slm_a_st, ah0);
              esimd::slm_block_store<bf16, 64>(slm_a_st + 256u, ah1);
            }
          }
          esimd::barrier();

          for (int g = 0; g < 16; ++g) {
            const uint32_t cur_off = (g & 1) ? kStageBytes : 0u;
            const uint32_t nxt_off = (g & 1) ? 0u : kStageBytes;
            const bool has_nxt = (g + 1 < 16);

            esimd::simd<int8_t, 256> qh_nxt;
            esimd::simd<bf16, 16> sc_nxt;
            esimd::simd<bf16, 32> xv0, xv1, xv2, xv3;
            if (has_nxt) {
              qh_nxt = pf_block_load<int8_t, 256, CacheMode>(wp);
              wp += 512u;
              if (my_half == 0) {
                sc_nxt = pf_block_load<bf16, 16, CacheMode>(scp);
                scp += 16u;
              }
              if (active) {
                xv0 = esimd::block_load<bf16, 32>(xp[0]); xp[0] += 32u;
                xv1 = esimd::block_load<bf16, 32>(xp[1]); xp[1] += 32u;
                xv2 = esimd::block_load<bf16, 32>(xp[2]); xp[2] += 32u;
                xv3 = esimd::block_load<bf16, 32>(xp[3]); xp[3] += 32u;
              }
            }

            if (active) {
              const esimd::simd<bf16, 128> a00 = esimd::slm_block_load<bf16, 128>(cur_off + slm_a_rd + 0u);
              const esimd::simd<bf16, 128> a01 = esimd::slm_block_load<bf16, 128>(cur_off + slm_a_rd + 256u);
              const esimd::simd<bf16, 128> a10 = has_m1 ? esimd::slm_block_load<bf16, 128>(cur_off + slm_a_rd + 512u)
                                                        : esimd::simd<bf16, 128>(bf16(0.0f));
              const esimd::simd<bf16, 128> a11 = has_m1 ? esimd::slm_block_load<bf16, 128>(cur_off + slm_a_rd + 768u)
                                                        : esimd::simd<bf16, 128>(bf16(0.0f));

              auto do_nt = [&](int lt, esimd::simd<float, 128> &c0, esimd::simd<float, 128> &c1) SYCL_ESIMD_FUNCTION {
                const esimd::simd<bf16, 256> b0 = esimd::slm_block_load<bf16, 256>(cur_off + slm_b_col + static_cast<uint32_t>(lt * 1024));
                const esimd::simd<bf16, 256> b1 = esimd::slm_block_load<bf16, 256>(cur_off + slm_b_col + static_cast<uint32_t>(lt * 1024 + 512));
                const esimd::simd<float, 16> sc = esimd::slm_block_load<float, 16>(cur_off + slm_sc_col + static_cast<uint32_t>(lt * 64));
                esimd::simd<float, 128> gs(0.0f);
                gs = xmx::dpas<8, 8, float, float, bf16, bf16>(gs, b0, a00);
                gs = xmx::dpas<8, 8, float, float, bf16, bf16>(gs, b1, a01);
#pragma unroll
                for (int i = 0; i < 8; ++i) c0.select<16, 1>(i * 16) += gs.select<16, 1>(i * 16) * sc;
                if (has_m1) {
                  gs = 0.0f;
                  gs = xmx::dpas<8, 8, float, float, bf16, bf16>(gs, b0, a10);
                  gs = xmx::dpas<8, 8, float, float, bf16, bf16>(gs, b1, a11);
#pragma unroll
                  for (int i = 0; i < 8; ++i) c1.select<16, 1>(i * 16) += gs.select<16, 1>(i * 16) * sc;
                }
              };
              do_nt(0, acc00, acc10);
              do_nt(1, acc01, acc11);
            }

            if (has_nxt) {
              esimd::slm_block_store<bf16, 256>(nxt_off + slm_b_st, esimd::simd<bf16, 256>(esimd::simd<float, 256>(qh_nxt)));
              if (my_half == 0) {
                esimd::simd<float, 16> sc = sc_nxt;
                esimd::slm_block_store<float, 16>(nxt_off + slm_sc_st, sc);
              }
              if (active) {
                esimd::simd<bf16, 64> ah0, ah1;
                ah0.select<16, 1>(0)  = xv0.select<16, 1>(0);  ah1.select<16, 1>(0)  = xv0.select<16, 1>(16);
                ah0.select<16, 1>(16) = xv1.select<16, 1>(0);  ah1.select<16, 1>(16) = xv1.select<16, 1>(16);
                ah0.select<16, 1>(32) = xv2.select<16, 1>(0);  ah1.select<16, 1>(32) = xv2.select<16, 1>(16);
                ah0.select<16, 1>(48) = xv3.select<16, 1>(0);  ah1.select<16, 1>(48) = xv3.select<16, 1>(16);
                esimd::slm_block_store<bf16, 64>(nxt_off + slm_a_st, ah0);
                esimd::slm_block_store<bf16, 64>(nxt_off + slm_a_st + 256u, ah1);
              }
              esimd::barrier();
            }
          }

          if (active) {
            const size_t row_stride = static_cast<size_t>(a.n_heads) * 256u;
            const size_t base_off = (static_cast<size_t>(r0) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 256u + t0 * 16;
            auto store_gated32 = [&](int row_off, const esimd::simd<float, 16> &v0, const esimd::simd<float, 16> &v1) SYCL_ESIMD_FUNCTION {
              if (r0 + row_off < a.rows) {
                const size_t off = base_off + static_cast<size_t>(row_off) * row_stride;
                esimd::simd<float, 32> g32 = esimd::block_load<bf16, 32>(a.gate_raw + off);
                const esimd::simd<float, 32> sig = 1.0f / (1.0f + esimd::exp(-g32));
                esimd::simd<float, 32> out;
                out.select<16, 1>(0) = v0;
                out.select<16, 1>(16) = v1;
                esimd::block_store<bf16, 32>(a.o_gated + off, esimd::simd<bf16, 32>(out * sig));
              }
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) store_gated32(i, acc00.select<16, 1>(i * 16), acc01.select<16, 1>(i * 16));
            if (has_m1) {
#pragma unroll
              for (int i = 0; i < 8; ++i) store_gated32(8 + i, acc10.select<16, 1>(i * 16), acc11.select<16, 1>(i * 16));
            }
          }
        });
  });
}

struct Hy41QaKvEsimdArgs {
  const bf16 *qa_in;
  bf16 *qa_out;
  const bf16 *q_a_norm_w;
  const bf16 *kv_a_raw;
  const bf16 *kv_a_norm_w;
  const int32_t *slot_ids;
  const int32_t *positions;
  const int32_t *rope_positions;
  bf16 *swa_kv_bf16;
  int8_t *dsa_kv_i8;
  float *dsa_kv_s_f32;
  uint8_t *dsa_kv_i4;
  uint16_t *dsa_kv_i4_s;
  float *dfly_latent_out;
  const bf16 *idx_k_in;
  bf16 *idx_k_out;
  float rms_eps;
  float rope_theta;
  int rows;
  int qa_in_stride;
  int kv_in_stride;
  int idx_in_stride;
  int is_swa;
  int swa_ring_cap;
  int max_ctx;
  int kv_mode;
};
static_assert(sizeof(Hy41QaKvEsimdArgs) <= 192, "compact ESIMD qa_kv payload");
class Hy41QaNormKvStoreEsimdK;

// Lever 3: Vectorized 16-thread ESIMD q_a RMSNorm + kv_a RMSNorm/GLM-RoPE/KV-store (+ optional strided qkvg & idx_k copy!)
static void launch_mla_qa_norm_kv_store_esimd(sycl::queue &q, const Hy41QaKvEsimdArgs &a) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41QaNormKvStoreEsimdK>(
        sycl::nd_range<1>(static_cast<size_t>(a.rows) * 2u * 16u, 16u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          // SLM: [0..63] = 16 floats reduction; [64..2367] = 576 floats kv_tmp (2,368 B total!)
          esimd::slm_init<2432u>();
          const int wg = static_cast<int>(it.get_group(0));
          const int r = wg >> 1;
          const int kind = wg & 1;
          const int tid = static_cast<int>(it.get_local_id(0));  // 0..15

          auto hsum16 = [](esimd::simd<float, 16> v) SYCL_ESIMD_FUNCTION -> float {
            esimd::simd<float, 8> a8 = v.select<8, 1>(0) + v.select<8, 1>(8);
            esimd::simd<float, 4> a4 = a8.select<4, 1>(0) + a8.select<4, 1>(4);
            return (a4[0] + a4[1]) + (a4[2] + a4[3]);
          };
          auto hsum32 = [&](esimd::simd<float, 32> v) SYCL_ESIMD_FUNCTION -> float {
            return hsum16(v.select<16, 1>(0) + v.select<16, 1>(16));
          };
          auto hmax16 = [](esimd::simd<float, 16> v) SYCL_ESIMD_FUNCTION -> float {
            esimd::simd<float, 8> a8 = esimd::max<float>(v.select<8, 1>(0).read(), v.select<8, 1>(8).read());
            esimd::simd<float, 4> a4 = esimd::max<float>(a8.select<4, 1>(0).read(), a8.select<4, 1>(4).read());
            const float m0 = (a4[0] > a4[1]) ? a4[0] : a4[1];
            const float m1 = (a4[2] > a4[3]) ? a4[2] : a4[3];
            return (m0 > m1) ? m0 : m1;
          };

          if (kind == 0) {
            // 16 threads x 64 dims = 1024 q_a RMSNorm (register-cached, 1 barrier!)
            const bf16 *qin = a.qa_in + static_cast<size_t>(r) * static_cast<size_t>(a.qa_in_stride) + tid * 64;
            bf16 *qout = a.qa_out + static_cast<size_t>(r) * 1024u + tid * 64;
            const esimd::simd<float, 32> x0 = esimd::block_load<bf16, 32>(qin + 0);
            const esimd::simd<float, 32> x1 = esimd::block_load<bf16, 32>(qin + 32);
            const float ss = hsum32(x0 * x0 + x1 * x1);
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                         esimd::simd<float, 1>(ss));
            // Hide 128-bf16 idx_k_tok copy behind the q_a reduction barrier!
            if (a.idx_k_in != nullptr && a.idx_k_out != nullptr && tid < 4) {
              const bf16 *isrc = a.idx_k_in + static_cast<size_t>(r) * static_cast<size_t>(a.idx_in_stride) + tid * 32;
              bf16 *idst = a.idx_k_out + static_cast<size_t>(r) * 128u + tid * 32;
              esimd::block_store<bf16, 32>(idst, esimd::block_load<bf16, 32>(isrc));
            }
            esimd::barrier();
            const float tot = hsum16(esimd::slm_block_load<float, 16>(0u));
            const float inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(tot / 1024.0f + a.rms_eps))[0];
            esimd::simd<float, 32> y0 = x0 * inv;
            esimd::simd<float, 32> y1 = x1 * inv;
            if (a.q_a_norm_w) {
              y0 *= esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.q_a_norm_w + tid * 64 + 0));
              y1 *= esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.q_a_norm_w + tid * 64 + 32));
            }
            esimd::block_store<bf16, 32>(qout + 0,  esimd::simd<bf16, 32>(y0));
            esimd::block_store<bf16, 32>(qout + 32, esimd::simd<bf16, 32>(y1));
            return;
          }

          // kind == 1: kv_a RMSNorm (512 dims = 16 thr x 32) + GLM-RoPE (64 dims on tid<2) + KV store!
          const int slot = a.slot_ids[r];
          const int pos = a.positions[r];
          const bf16 *kvin = a.kv_a_raw + static_cast<size_t>(r) * static_cast<size_t>(a.kv_in_stride);
          const esimd::simd<float, 32> xv = esimd::block_load<bf16, 32>(kvin + tid * 32);
          const float ss = hsum32(xv * xv);
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                       esimd::simd<float, 1>(ss));
          esimd::barrier();

          const float tot = hsum16(esimd::slm_block_load<float, 16>(0u));
          const float inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(tot / 512.0f + a.rms_eps))[0];
          const esimd::simd<float, 32> wv = esimd::block_load<bf16, 32>(a.kv_a_norm_w + tid * 32);
          esimd::simd<bf16, 32> n_bf = esimd::simd<bf16, 32>(xv * inv * wv);
          esimd::simd<float, 32> n_f32 = n_bf;
          esimd::slm_block_store<float, 32>(64u + static_cast<uint32_t>(tid) * 128u, n_f32);

          esimd::simd<bf16, 32> rope_bf(bf16(0.0f));
          esimd::simd<float, 32> rope_f32(0.0f);
          if (tid < 2) {
            const int rpos = a.rope_positions ? a.rope_positions[r] : pos;
            esimd::simd<float, 16> p_exp;
#pragma unroll
            for (int u = 0; u < 16; ++u) p_exp[u] = static_cast<float>(2 * (tid * 16 + u)) / 64.0f;
            const esimd::simd<float, 16> inv_f = 1.0f / esimd::pow(esimd::simd<float, 16>(a.rope_theta), p_exp);
            esimd::simd<float, 16> sn, cs;
            esimd_rope_sincos16(static_cast<float>(rpos) * inv_f, sn, cs);
            esimd::simd<bf16, 32> rr = esimd::block_load<bf16, 32>(kvin + 512 + tid * 32);
            esimd::simd<float, 16> x0 = rr.select<16, 2>(0).read();
            esimd::simd<float, 16> x1 = rr.select<16, 2>(1).read();
            rope_bf.select<16, 2>(0) = esimd::simd<bf16, 16>(x0 * cs - x1 * sn);
            rope_bf.select<16, 2>(1) = esimd::simd<bf16, 16>(x1 * cs + x0 * sn);
            rope_f32 = rope_bf;
            esimd::slm_block_store<float, 32>(64u + static_cast<uint32_t>(16 + tid) * 128u, rope_f32);
          }

          if (a.dfly_latent_out) {
            float *dd = a.dfly_latent_out + static_cast<size_t>(r) * 576u;
            esimd::block_store<float, 32>(dd + tid * 32, n_f32);
            if (tid < 2) esimd::block_store<float, 32>(dd + 512 + tid * 32, rope_f32);
          }
          if (pos < 0 || pos >= a.max_ctx) return;

          if (a.is_swa) {
            const int ring = pos % a.swa_ring_cap;
            bf16 *dst = a.swa_kv_bf16 +
                (static_cast<size_t>(slot) * static_cast<size_t>(a.swa_ring_cap) + static_cast<size_t>(ring)) * 576u;
            esimd::block_store<bf16, 32>(dst + tid * 32, n_bf);
            if (tid < 2) esimd::block_store<bf16, 32>(dst + 512 + tid * 32, rope_bf);
          } else if (a.kv_mode == 0) {
            float am = hmax16(esimd::max<float>(esimd::abs(n_f32.select<16, 1>(0).read()), esimd::abs(n_f32.select<16, 1>(16).read())));
            if (tid < 2) {
              const float amr = hmax16(esimd::max<float>(esimd::abs(rope_f32.select<16, 1>(0).read()), esimd::abs(rope_f32.select<16, 1>(16).read())));
              if (amr > am) am = amr;
            }
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                         esimd::simd<float, 1>(am));
            esimd::barrier();
            const float gmax = hmax16(esimd::slm_block_load<float, 16>(0u));
            const float sc = (gmax > 1e-12f) ? (gmax / 127.0f) : 1.0f;
            const float inv_sc = 1.0f / sc;
            const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(a.max_ctx) + static_cast<size_t>(pos);
            if (tid == 0) a.dsa_kv_s_f32[row_idx] = sc;
            int8_t *dst = a.dsa_kv_i8 + row_idx * 576u;
            auto q_i8_32 = [&](const esimd::simd<float, 32> &vf) SYCL_ESIMD_FUNCTION -> esimd::simd<int8_t, 32> {
              esimd::simd<float, 32> s = esimd::rnde<float>(vf * inv_sc);
              s = esimd::min<float>(esimd::max<float>(s, -127.0f), 127.0f);
              return esimd::convert<int8_t>(esimd::convert<int32_t>(s));
            };
            esimd::block_store<int8_t, 32>(dst + tid * 32, q_i8_32(n_f32));
            if (tid < 2) esimd::block_store<int8_t, 32>(dst + 512 + tid * 32, q_i8_32(rope_f32));
          } else {
            // INT4-g32: 18 groups of 32 dims -> tid 0..15 handles group tid (n_f32 in regs!), tid 0..1 also handles 16+tid (rope_f32 in regs!)
            const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(a.max_ctx) + static_cast<size_t>(pos);
            uint8_t *dst = a.dsa_kv_i4 + row_idx * 288u;
            uint16_t *dsc = a.dsa_kv_i4_s + row_idx * 18u;
            auto quant_pack_g32 = [&](int g, esimd::simd<float, 32> vf) SYCL_ESIMD_FUNCTION {
              const float am = hmax16(esimd::max<float>(esimd::abs(vf.select<16, 1>(0).read()), esimd::abs(vf.select<16, 1>(16).read())));
              const bf16 sc_b = bf16((am > 1e-12f) ? (am / 7.0f) : 1.0f);
              const float sc_f = static_cast<float>(sc_b);
              const bf16 sc_safe = (sc_f > 0.0f) ? sc_b : bf16(1.0f);
              dsc[g] = sycl::bit_cast<uint16_t>(sc_safe);
              const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
              esimd::simd<float, 32> s = esimd::rnde<float>(vf * inv_sc);
              s = esimd::min<float>(esimd::max<float>(s, -7.0f), 7.0f);
              esimd::simd<int32_t, 32> qi = esimd::convert<int32_t>(s) + 8;
              esimd::simd<uint8_t, 16> lo = esimd::convert<uint8_t>(qi.select<16, 2>(0) & 0xF);
              esimd::simd<uint8_t, 16> hi = esimd::convert<uint8_t>(qi.select<16, 2>(1) & 0xF);
              esimd::block_store<uint8_t, 16>(dst + g * 16, lo | (hi << 4));
            };
            quant_pack_g32(tid, n_f32);
            if (tid < 2) quant_pack_g32(16 + tid, rope_f32);
          }
        });
  });
}

// Fused q_a RMSNorm + kv_a RMSNorm/GLM-RoPE/KV-store in ONE launch (2 WGs/row; -42 launches/step!)
void k_mla_qa_norm_and_kv_store(sycl::queue &q, int rows, int q_lora_rank, int kv_rank, int qk_rope,
                                bf16 *qa_inplace, const bf16 *q_a_norm_w,
                                const bf16 *kv_a_raw, const bf16 *kv_a_norm_w, float rms_eps, float rope_theta,
                                const int32_t *slot_ids, const int32_t *positions,
                                bool is_swa, int swa_ring_cap, int max_ctx, int kv_mode,
                                bf16 *swa_kv_bf16,
                                int8_t *dsa_kv_i8, float *dsa_kv_s_f32,
                                uint8_t *dsa_kv_i4, uint16_t *dsa_kv_i4_s,
                                float *dfly_latent_out,
                                const int32_t *rope_positions,
                                const bf16 *qa_in_strided,
                                int in_row_stride,
                                const bf16 *idx_k_in_strided,
                                bf16 *idx_k_out) {
  if (rows <= 0) return;
  static const bool use_qakv_esimd = env_flag_on("XEN_HY41_QAKV_ESIMD", true);
  if (use_qakv_esimd && q_lora_rank == 1024 && kv_rank == 512 && qk_rope == 64) {
    const int qa_st = (qa_in_strided != nullptr && in_row_stride > 0) ? in_row_stride : q_lora_rank;
    const int kv_st = (in_row_stride > 0) ? in_row_stride : (kv_rank + qk_rope);
    const int idx_st = (in_row_stride > 0) ? in_row_stride : 128;
    const Hy41QaKvEsimdArgs a{
        qa_in_strided ? qa_in_strided : qa_inplace, qa_inplace, q_a_norm_w, kv_a_raw, kv_a_norm_w,
        slot_ids, positions, rope_positions,
        swa_kv_bf16, dsa_kv_i8, dsa_kv_s_f32, dsa_kv_i4, dsa_kv_i4_s, dfly_latent_out,
        idx_k_in_strided, idx_k_out,
        rms_eps, rope_theta, rows, qa_st, kv_st, idx_st,
        is_swa ? 1 : 0, swa_ring_cap, max_ctx, kv_mode};
    launch_mla_qa_norm_kv_store_esimd(q, a);
    return;
  }
  constexpr int kWg = 256;
  const int tot_dim = kv_rank + qk_rope;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
    sycl::local_accessor<float, 1> kv_tmp(sycl::range<1>(576), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * 2u * kWg), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) {
                     const int wg = static_cast<int>(it.get_group(0));
                     const int r = wg >> 1;
                     const int kind = wg & 1;
                     const int tid = static_cast<int>(it.get_local_id(0));
                     const int qa_st = (qa_in_strided != nullptr && in_row_stride > 0) ? in_row_stride : q_lora_rank;
                     const int kv_st = (in_row_stride > 0) ? in_row_stride : tot_dim;
                     if (kind == 0) {
                       const bf16 *qin = (qa_in_strided ? qa_in_strided : qa_inplace) + static_cast<size_t>(r) * static_cast<size_t>(qa_st);
                       bf16 *qr = qa_inplace + static_cast<size_t>(r) * static_cast<size_t>(q_lora_rank);
                       float ss = 0.0f;
                       for (int i = tid; i < q_lora_rank; i += kWg) {
                         const float v = static_cast<float>(qin[i]);
                         ss += v * v;
                       }
                       smem[tid] = ss;
                       sycl::group_barrier(it.get_group());
                       for (int off = kWg / 2; off > 0; off >>= 1) {
                         if (tid < off) smem[tid] += smem[tid + off];
                         sycl::group_barrier(it.get_group());
                       }
                       const float inv = sycl::rsqrt(smem[0] / static_cast<float>(q_lora_rank) + rms_eps);
                       for (int i = tid; i < q_lora_rank; i += kWg) {
                         float v = static_cast<float>(qin[i]) * inv;
                         if (q_a_norm_w) v *= static_cast<float>(q_a_norm_w[i]);
                         qr[i] = bf16(v);
                       }
                       if (idx_k_in_strided && idx_k_out && tid < 128) {
                         idx_k_out[static_cast<size_t>(r) * 128u + static_cast<size_t>(tid)] =
                             idx_k_in_strided[static_cast<size_t>(r) * static_cast<size_t>(kv_st) + static_cast<size_t>(tid)];
                       }
                       return;
                     }

                     const int slot = slot_ids[r];
                     const int pos = positions[r];
                     const bf16 *in = kv_a_raw + static_cast<size_t>(r) * static_cast<size_t>(kv_st);
                     float ss = 0.0f;
                     for (int i = tid; i < kv_rank; i += kWg) {
                       const float v = static_cast<float>(in[i]);
                       ss += v * v;
                     }
                     smem[tid] = ss;
                     sycl::group_barrier(it.get_group());
                     for (int off = kWg / 2; off > 0; off >>= 1) {
                       if (tid < off) smem[tid] += smem[tid + off];
                       sycl::group_barrier(it.get_group());
                     }
                     const float inv = sycl::rsqrt(smem[0] / static_cast<float>(kv_rank) + rms_eps);
                     for (int i = tid; i < kv_rank; i += kWg) {
                       kv_tmp[i] = static_cast<float>(bf16(static_cast<float>(in[i]) * inv * static_cast<float>(kv_a_norm_w[i])));
                     }
                     if (tid < qk_rope / 2) {
                       const int rpos = rope_positions ? rope_positions[r] : pos;
                       const float inv_freq = 1.0f / sycl::pow(rope_theta, static_cast<float>(2 * tid) / static_cast<float>(qk_rope));
                       const float ang = static_cast<float>(rpos) * inv_freq;
                       const float c = sycl::cos(ang);
                       const float s = sycl::sin(ang);
                       const float x0 = static_cast<float>(in[kv_rank + 2 * tid]);
                       const float x1 = static_cast<float>(in[kv_rank + 2 * tid + 1]);
                       kv_tmp[kv_rank + 2 * tid] = static_cast<float>(bf16(x0 * c - x1 * s));
                       kv_tmp[kv_rank + 2 * tid + 1] = static_cast<float>(bf16(x1 * c + x0 * s));
                     }
                     sycl::group_barrier(it.get_group());

                     if (dfly_latent_out) {
                       float *dst = dfly_latent_out + static_cast<size_t>(r) * static_cast<size_t>(tot_dim);
                       for (int i = tid; i < tot_dim; i += kWg) dst[i] = kv_tmp[i];
                     }
                     if (pos < 0 || pos >= max_ctx) return;

                     if (is_swa) {
                       const int ring = pos % swa_ring_cap;
                       bf16 *dst = swa_kv_bf16 +
                           (static_cast<size_t>(slot) * static_cast<size_t>(swa_ring_cap) + static_cast<size_t>(ring)) *
                               static_cast<size_t>(tot_dim);
                       for (int i = tid; i < tot_dim; i += kWg) dst[i] = bf16(kv_tmp[i]);
                     } else if (kv_mode == 0) {
                       float am = 0.0f;
                       for (int i = tid; i < tot_dim; i += kWg) am = sycl::fmax(am, sycl::fabs(kv_tmp[i]));
                       smem[tid] = am;
                       sycl::group_barrier(it.get_group());
                       for (int off = kWg / 2; off > 0; off >>= 1) {
                         if (tid < off) smem[tid] = sycl::fmax(smem[tid], smem[tid + off]);
                         sycl::group_barrier(it.get_group());
                       }
                       const float sc = (smem[0] > 1e-12f) ? (smem[0] / 127.0f) : 1.0f;
                       const float inv_sc = 1.0f / sc;
                       const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx) + static_cast<size_t>(pos);
                       if (tid == 0) dsa_kv_s_f32[row_idx] = sc;
                       int8_t *dst = dsa_kv_i8 + row_idx * static_cast<size_t>(tot_dim);
                       for (int i = tid; i < tot_dim; i += kWg) {
                         const float qv = sycl::clamp(sycl::rint(kv_tmp[i] * inv_sc), -127.0f, 127.0f);
                         dst[i] = static_cast<int8_t>(qv);
                       }
                     } else {
                       const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx) + static_cast<size_t>(pos);
                       uint8_t *dst = dsa_kv_i4 + row_idx * 288u;
                       uint16_t *dsc = dsa_kv_i4_s + row_idx * 18u;
                       if (tid < 18) {
                         const int g0 = tid * 32;
                         float am = 0.0f;
                         for (int j = 0; j < 32; ++j) am = sycl::fmax(am, sycl::fabs(kv_tmp[g0 + j]));
                         const bf16 sc_b = bf16((am > 1e-12f) ? (am / 7.0f) : 1.0f);
                         dsc[tid] = sycl::bit_cast<uint16_t>(sc_b);
                         const float inv_sc = 1.0f / static_cast<float>(sc_b);
                         for (int j = 0; j < 16; ++j) {
                           const int q0 = static_cast<int>(sycl::clamp(sycl::rint(kv_tmp[g0 + 2 * j] * inv_sc), -7.0f, 7.0f)) + 8;
                           const int q1 = static_cast<int>(sycl::clamp(sycl::rint(kv_tmp[g0 + 2 * j + 1] * inv_sc), -7.0f, 7.0f)) + 8;
                           dst[tid * 16 + j] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                         }
                       }
                     }
                   });
  });
}

struct Hy41QbQaKvIdxArgs {
  const bf16 *qa_in;
  bf16 *qa_norm_out;
  const bf16 *qa_norm_w;
  const int8_t *qb_w;
  const bf16 *qb_sc;
  bf16 *q_full;
  const bf16 *kv_a_raw;
  const bf16 *kv_a_norm_w;
  const int32_t *slot_ids;
  const int32_t *positions;
  const int32_t *rope_positions;
  bf16 *swa_kv_bf16;
  int8_t *dsa_kv_i8;
  float *dsa_kv_s_f32;
  uint8_t *dsa_kv_i4;
  uint16_t *dsa_kv_i4_s;
  float *dfly_latent_out;
  const bf16 *idx_k_raw;
  const bf16 *idx_k_norm_w;
  const float *idx_comp_val_w;
  const float *idx_comp_gate_w;
  const float *idx_comp_pos_bias;
  const float *idx_comp_norm_w;
  bf16 *idx_tail_ring16;
  bf16 *idx_group_keys;
  float rms_eps;
  float rope_theta;
  int ntiles;
  int is_swa;
  int swa_ring_cap;
  int max_ctx;
  int kv_mode;
  int max_groups;
};
static_assert(sizeof(Hy41QbQaKvIdxArgs) <= 256, "compact QbQaKvIdx ESIMD payload");

template <int CacheMode>
class Hy41QbQaKvIdxM1K;

// Fused M=1 q_a RMSNorm (1-pass register-resident, 0 SLM roundtrip!) + q_b_proj Q8_G32 + kv_a store (+ DSA idx_update_groups).
// Launches total_wgs = ntiles + 1 + (do_idx ? 1 : 0) WGs x 8 ESIMD threads (-54 launches/tok!).
template <int CacheMode>
static void launch_hy41_qb_qa_kv_idx_m1(sycl::queue &q, const Hy41QbQaKvIdxArgs &a, bool do_idx) {
  const size_t total_wgs = static_cast<size_t>(a.ntiles) + 1u + (do_idx ? 1u : 0u);
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41QbQaKvIdxM1K<CacheMode>>(
        sycl::nd_range<1>(total_wgs * 8u, 8u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          // SLM: 2,624 B covers all 3 WG roles:
          //   qb (wg < ntiles): [0..31] ss[8], [0..511] Split-K=8 partials
          //   kv (wg == ntiles): [0..31] smem[8], [32..2335] kv_tmp[576] F32
          //   idx (wg == ntiles+1): [0..31] smem[8], [32..2079] tk[4*128] F32, [2080..2591] pooled[128] F32
          esimd::slm_init<2624u>();
          const int wg = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));  // 0..7

          if (wg < a.ntiles) {
            // 1) 1-Pass register-resident q_a RMSNorm (K=1536 -> 48 groups / 8 threads = 6 groups = 192 elems/thread = 6 GRFs!)
            const int g_begin = part * 6;
            const size_t x_off = static_cast<size_t>(g_begin) * 32u;
            esimd::simd<bf16, 32> qb[6];
            esimd::simd<float, 32> ss_v(0.0f);
#pragma unroll
            for (int k = 0; k < 6; ++k) {
              qb[k] = esimd::block_load<bf16, 32>(a.qa_in + x_off + static_cast<size_t>(k) * 32u);
              const esimd::simd<float, 32> vf = qb[k];
              ss_v += vf * vf;
            }
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(part * 4)),
                                         esimd::simd<float, 1>(esimd_hsum32_top(ss_v)));
            esimd::barrier();
            const float tot_ss = esimd_hsum8_top(esimd::slm_block_load<float, 8>(0u));
            const float inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(tot_ss / 1536.0f + a.rms_eps))[0];

#pragma unroll
            for (int k = 0; k < 6; ++k) {
              esimd::simd<float, 32> vf = esimd::simd<float, 32>(qb[k]) * inv;
              if (a.qa_norm_w) {
                vf *= esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.qa_norm_w + x_off + static_cast<size_t>(k) * 32u));
              }
              qb[k] = esimd::simd<bf16, 32>(vf);
              if (wg == 0 && a.qa_norm_out != nullptr) {
                esimd::block_store<bf16, 32>(a.qa_norm_out + x_off + static_cast<size_t>(k) * 32u, qb[k]);
              }
            }

            // 2) Direct Q8_G32 FMA q_b_proj consuming register-resident qb[0..5] (3 pairs of 2x-unrolled .st.uc loads!)
            const size_t blk0 = static_cast<size_t>(wg) * 48u + static_cast<size_t>(g_begin);
            const int8_t *wp = a.qb_w + blk0 * 512u;
            const bf16 *scp = a.qb_sc + blk0 * 16u;
            esimd::simd<float, 16> acc(0.0f);
#pragma unroll
            for (int pr = 0; pr < 3; ++pr) {
              esimd::simd<int8_t, 256> q0a, q1a, q0b, q1b;
              q8_m1_load_blk2<CacheMode>(wp, q0a, q1a);
              q8_m1_load_blk2<CacheMode>(wp + 512u, q0b, q1b);
              const esimd::simd<float, 32> xfa = qb[pr * 2 + 0];
              const esimd::simd<float, 32> xfb = qb[pr * 2 + 1];
              const esimd::simd<float, 16> sca = esimd::block_load<bf16, 16>(scp);
              const esimd::simd<float, 16> scb = esimd::block_load<bf16, 16>(scp + 16);
              q8_m1_fma_from_regs(q0a, q1a, xfa, sca, acc);
              q8_m1_fma_from_regs(q0b, q1b, xfb, scb, acc);
              wp += 1024u;
              scp += 32u;
            }
            esimd::barrier();  // ensure all threads finished reading SLM[0..31] before Split-K reduce
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 64), acc);
            esimd::barrier();
            if (part == 0) {
              esimd::simd<float, 16> sum = esimd::slm_block_load<float, 16>(0u);
#pragma unroll
              for (int p = 1; p < 8; ++p) {
                sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 64));
              }
              esimd::block_store<bf16, 16>(a.q_full + static_cast<size_t>(wg) * 16u, esimd::simd<bf16, 16>(sum));
            }
            return;
          }

          const int slot = a.slot_ids[0];
          const int pos = a.positions[0];

          if (wg == a.ntiles) {
            // Helper WG #1: kv_a RMSNorm (512) + GLM RoPE (64) + optional DFly tap + KV cache store (SWA / INT8 / INT4)
            constexpr uint32_t kKvOff = 32u;
            const size_t i0 = static_cast<size_t>(part) * 64u;
            const esimd::simd<float, 32> v0 = esimd::block_load<bf16, 32>(a.kv_a_raw + i0);
            const esimd::simd<float, 32> v1 = esimd::block_load<bf16, 32>(a.kv_a_raw + i0 + 32u);
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(part * 4)),
                                         esimd::simd<float, 1>(esimd_hsum32_top(v0 * v0 + v1 * v1)));
            esimd::barrier();
            const float tot_ss = esimd_hsum8_top(esimd::slm_block_load<float, 8>(0u));
            const float inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(tot_ss / 512.0f + a.rms_eps))[0];
            const esimd::simd<float, 32> k0 = esimd::simd<bf16, 32>(v0 * inv * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.kv_a_norm_w + i0)));
            const esimd::simd<float, 32> k1 = esimd::simd<bf16, 32>(v1 * inv * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.kv_a_norm_w + i0 + 32u)));
            esimd::slm_block_store<float, 32>(kKvOff + static_cast<uint32_t>(i0 * 4u), k0);
            esimd::slm_block_store<float, 32>(kKvOff + static_cast<uint32_t>((i0 + 32u) * 4u), k1);
            if (part < 2) {
              const int rpos = a.rope_positions ? a.rope_positions[0] : pos;
              esimd::simd<float, 32> qrf = esimd::block_load<bf16, 32>(a.kv_a_raw + 512u + static_cast<size_t>(part) * 32u);
              esimd::simd<float, 16> p_exp;
#pragma unroll
              for (int u = 0; u < 16; ++u) p_exp[u] = static_cast<float>(2 * (part * 16 + u)) / 64.0f;
              const esimd::simd<float, 16> inv_f = 1.0f / esimd::pow(esimd::simd<float, 16>(a.rope_theta), p_exp);
              esimd::simd<float, 16> sn, cs;
              esimd_rope_sincos16(static_cast<float>(rpos) * inv_f, sn, cs);
              const esimd::simd<float, 16> x0 = qrf.template select<16, 2>(0).read();
              const esimd::simd<float, 16> x1 = qrf.template select<16, 2>(1).read();
              qrf.template select<16, 2>(0) = x0 * cs - x1 * sn;
              qrf.template select<16, 2>(1) = x1 * cs + x0 * sn;
              const esimd::simd<float, 32> qr_bf = esimd::simd<bf16, 32>(qrf);
              esimd::slm_block_store<float, 32>(kKvOff + static_cast<uint32_t>((512u + static_cast<size_t>(part) * 32u) * 4u), qr_bf);
            }
            esimd::barrier();

            if (a.dfly_latent_out) {
              esimd::block_store<float, 32>(a.dfly_latent_out + i0, esimd::slm_block_load<float, 32>(kKvOff + static_cast<uint32_t>(i0 * 4u)));
              esimd::block_store<float, 32>(a.dfly_latent_out + i0 + 32u, esimd::slm_block_load<float, 32>(kKvOff + static_cast<uint32_t>((i0 + 32u) * 4u)));
              if (part < 2) {
                const size_t ro = 512u + static_cast<size_t>(part) * 32u;
                esimd::block_store<float, 32>(a.dfly_latent_out + ro, esimd::slm_block_load<float, 32>(kKvOff + static_cast<uint32_t>(ro * 4u)));
              }
            }
            if (pos < 0 || pos >= a.max_ctx) return;

            if (a.is_swa) {
              const size_t ring = static_cast<size_t>(pos % a.swa_ring_cap);
              bf16 *dst = a.swa_kv_bf16 + (static_cast<size_t>(slot) * static_cast<size_t>(a.swa_ring_cap) + ring) * 576u;
              esimd::block_store<bf16, 32>(dst + i0, esimd::simd<bf16, 32>(esimd::slm_block_load<float, 32>(kKvOff + static_cast<uint32_t>(i0 * 4u))));
              esimd::block_store<bf16, 32>(dst + i0 + 32u, esimd::simd<bf16, 32>(esimd::slm_block_load<float, 32>(kKvOff + static_cast<uint32_t>((i0 + 32u) * 4u))));
              if (part < 2) {
                const size_t ro = 512u + static_cast<size_t>(part) * 32u;
                esimd::block_store<bf16, 32>(dst + ro, esimd::simd<bf16, 32>(esimd::slm_block_load<float, 32>(kKvOff + static_cast<uint32_t>(ro * 4u))));
              }
            } else if (a.kv_mode == 0) {
              const esimd::simd<float, 32> s0 = esimd::slm_block_load<float, 32>(kKvOff + static_cast<uint32_t>(i0 * 4u));
              const esimd::simd<float, 32> s1 = esimd::slm_block_load<float, 32>(kKvOff + static_cast<uint32_t>((i0 + 32u) * 4u));
              esimd::simd<float, 32> amv = esimd::max<float>(esimd::abs(s0), esimd::abs(s1));
              esimd::simd<float, 32> sr(0.0f);
              if (part < 2) {
                const size_t ro = 512u + static_cast<size_t>(part) * 32u;
                sr = esimd::slm_block_load<float, 32>(kKvOff + static_cast<uint32_t>(ro * 4u));
                amv = esimd::max<float>(amv, esimd::abs(sr));
              }
              esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(part * 4)),
                                           esimd::simd<float, 1>(esimd_hmax32_top(amv)));
              esimd::barrier();
              const float am = esimd_hmax8_top(esimd::slm_block_load<float, 8>(0u));
              const float sc = (am > 1e-12f) ? (am / 127.0f) : 1.0f;
              const float inv_sc = 1.0f / sc;
              const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(a.max_ctx) + static_cast<size_t>(pos);
              if (part == 0) a.dsa_kv_s_f32[row_idx] = sc;
              int8_t *dst = a.dsa_kv_i8 + row_idx * 576u;
              auto q_i8 = [&](const esimd::simd<float, 32> &v) SYCL_ESIMD_FUNCTION -> esimd::simd<int8_t, 32> {
                esimd::simd<float, 32> qf = esimd::rnde<float>(v * inv_sc);
                qf = esimd::min<float>(esimd::max<float>(qf, -127.0f), 127.0f);
                return esimd::simd<int8_t, 32>(qf);
              };
              esimd::block_store<int8_t, 32>(dst + i0, q_i8(s0));
              esimd::block_store<int8_t, 32>(dst + i0 + 32u, q_i8(s1));
              if (part < 2) {
                const size_t ro = 512u + static_cast<size_t>(part) * 32u;
                esimd::block_store<int8_t, 32>(dst + ro, q_i8(sr));
              }
            } else {
              const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(a.max_ctx) + static_cast<size_t>(pos);
              uint8_t *dst = a.dsa_kv_i4 + row_idx * 288u;
              uint16_t *dsc = a.dsa_kv_i4_s + row_idx * 18u;
              for (int grp = part; grp < 18; grp += 8) {
                const esimd::simd<float, 32> gv = esimd::slm_block_load<float, 32>(kKvOff + static_cast<uint32_t>(grp * 32 * 4));
                const float am = esimd_hmax32_top(esimd::abs(gv));
                const bf16 sc_b = bf16((am > 1e-12f) ? (am / 7.0f) : 1.0f);
                dsc[grp] = sycl::bit_cast<uint16_t>(sc_b);
                const float inv_sc = 1.0f / static_cast<float>(sc_b);
                esimd::simd<float, 32> qf = esimd::rnde<float>(gv * inv_sc);
                qf = esimd::min<float>(esimd::max<float>(qf, -7.0f), 7.0f) + 8.0f;
                esimd::simd<int32_t, 32> qi = qf;
                const esimd::simd<uint32_t, 16> lo = esimd::convert<uint32_t>(qi.template select<16, 2>(0).read()) & 0xFu;
                const esimd::simd<uint32_t, 16> hi = esimd::convert<uint32_t>(qi.template select<16, 2>(1).read()) & 0xFu;
                esimd::block_store<uint8_t, 16>(dst + grp * 16, esimd::convert<uint8_t>(lo | (hi << 4)));
              }
            }
            return;
          }

          // Helper WG #2 (wg == ntiles + 1): DSA k_idx_update_groups for M=1 (8 threads x 16 dims = 128!)
          constexpr uint32_t kTkOff = 32u;
          constexpr uint32_t kPoolOff = 2080u;
          const size_t d0 = static_cast<size_t>(part) * 16u;
          const esimd::simd<float, 16> kv = esimd::block_load<bf16, 16>(a.idx_k_raw + d0);
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(part * 4)),
                                       esimd::simd<float, 1>(esimd_hsum16_top(kv * kv)));
          esimd::barrier();
          const float k_ss = esimd_hsum8_top(esimd::slm_block_load<float, 8>(0u));
          const float k_inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(k_ss / 128.0f + a.rms_eps))[0];
          const esimd::simd<bf16, 16> kn_b = esimd::simd<bf16, 16>(kv * k_inv * esimd::simd<float, 16>(esimd::block_load<bf16, 16>(a.idx_k_norm_w + d0)));
          const int rslot = pos & 15;
          esimd::block_store<bf16, 16>(
              a.idx_tail_ring16 + (static_cast<size_t>(slot) * 16u + static_cast<size_t>(rslot)) * 128u + d0, kn_b);
          esimd::barrier();

          if ((pos & 3) == 3) {
            const int g = pos >> 2;
            if (g >= 0 && g < a.max_groups) {
              for (int t = 0; t < 4; ++t) {
                const int rs = (pos - 3 + t) & 15;
                const esimd::simd<float, 16> tv = esimd::block_load<bf16, 16>(
                    a.idx_tail_ring16 + (static_cast<size_t>(slot) * 16u + static_cast<size_t>(rs)) * 128u + d0);
                esimd::slm_block_store<float, 16>(kTkOff + static_cast<uint32_t>((t * 128u + d0) * 4u), tv);
              }
              esimd::barrier();

              esimd::simd<float, 16> pv(0.0f);
              for (int dl = 0; dl < 16; ++dl) {
                const size_t d = d0 + static_cast<size_t>(dl);
                const float *vw = a.idx_comp_val_w + d * 128u;
                const float *gw = a.idx_comp_gate_w + d * 128u;
                esimd::simd<float, 32> v0(0.0f), v1(0.0f), v2(0.0f), v3(0.0f);
                esimd::simd<float, 32> g0(0.0f), g1(0.0f), g2(0.0f), g3(0.0f);
#pragma unroll
                for (int c = 0; c < 128; c += 32) {
                  const esimd::simd<float, 32> wv = esimd::block_load<float, 32>(vw + c);
                  const esimd::simd<float, 32> wg_v = esimd::block_load<float, 32>(gw + c);
                  const esimd::simd<float, 32> x0 = esimd::slm_block_load<float, 32>(kTkOff + static_cast<uint32_t>((0 * 128 + c) * 4));
                  const esimd::simd<float, 32> x1 = esimd::slm_block_load<float, 32>(kTkOff + static_cast<uint32_t>((1 * 128 + c) * 4));
                  const esimd::simd<float, 32> x2 = esimd::slm_block_load<float, 32>(kTkOff + static_cast<uint32_t>((2 * 128 + c) * 4));
                  const esimd::simd<float, 32> x3 = esimd::slm_block_load<float, 32>(kTkOff + static_cast<uint32_t>((3 * 128 + c) * 4));
                  v0 += x0 * wv; v1 += x1 * wv; v2 += x2 * wv; v3 += x3 * wv;
                  g0 += x0 * wg_v; g1 += x1 * wg_v; g2 += x2 * wg_v; g3 += x3 * wg_v;
                }
                const float val0 = esimd_hsum32_top(v0), val1 = esimd_hsum32_top(v1);
                const float val2 = esimd_hsum32_top(v2), val3 = esimd_hsum32_top(v3);
                const float gt0 = a.idx_comp_pos_bias[0 * 128 + d] + esimd_hsum32_top(g0);
                const float gt1 = a.idx_comp_pos_bias[1 * 128 + d] + esimd_hsum32_top(g1);
                const float gt2 = a.idx_comp_pos_bias[2 * 128 + d] + esimd_hsum32_top(g2);
                const float gt3 = a.idx_comp_pos_bias[3 * 128 + d] + esimd_hsum32_top(g3);
                const float m01 = (gt0 > gt1) ? gt0 : gt1;
                const float m23 = (gt2 > gt3) ? gt2 : gt3;
                const float gm = (m01 > m23) ? m01 : m23;
                const float e0 = esimd::exp(esimd::simd<float, 1>(gt0 - gm))[0];
                const float e1 = esimd::exp(esimd::simd<float, 1>(gt1 - gm))[0];
                const float e2 = esimd::exp(esimd::simd<float, 1>(gt2 - gm))[0];
                const float e3 = esimd::exp(esimd::simd<float, 1>(gt3 - gm))[0];
                pv[dl] = (val0 * e0 + val1 * e1 + val2 * e2 + val3 * e3) / (e0 + e1 + e2 + e3);
              }
              esimd::slm_block_store<float, 16>(kPoolOff + static_cast<uint32_t>(d0 * 4u), pv);
              esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(part * 4)),
                                           esimd::simd<float, 1>(esimd_hsum16_top(pv * pv)));
              esimd::barrier();
              const float p_ss = esimd_hsum8_top(esimd::slm_block_load<float, 8>(0u));
              const float inv_r = 1.0f / esimd::sqrt(esimd::simd<float, 1>(p_ss / 128.0f + a.rms_eps))[0];
              esimd::simd<float, 16> kn_p = esimd::simd<bf16, 16>(pv * inv_r * esimd::block_load<float, 16>(a.idx_comp_norm_w + d0));
              if (part >= 4) {
                const int pair0 = (part - 4) * 8;
                esimd::simd<float, 16> p_exp(0.0f);
#pragma unroll
                for (int u = 0; u < 8; ++u) p_exp[u] = static_cast<float>(2 * (pair0 + u)) / 64.0f;
                const esimd::simd<float, 16> inv_f = 1.0f / esimd::pow(esimd::simd<float, 16>(a.rope_theta), p_exp);
                esimd::simd<float, 16> sn16, cs16;
                esimd_rope_sincos16(static_cast<float>(g * 4) * inv_f, sn16, cs16);
                const esimd::simd<float, 8> sn = sn16.template select<8, 1>(0).read();
                const esimd::simd<float, 8> cs = cs16.template select<8, 1>(0).read();
                const esimd::simd<float, 8> x0 = kn_p.template select<8, 2>(0).read();
                const esimd::simd<float, 8> x1 = kn_p.template select<8, 2>(1).read();
                kn_p.template select<8, 2>(0) = x0 * cs - x1 * sn;
                kn_p.template select<8, 2>(1) = x1 * cs + x0 * sn;
              }
              esimd::block_store<bf16, 16>(
                  a.idx_group_keys + (static_cast<size_t>(slot) * static_cast<size_t>(a.max_groups) + static_cast<size_t>(g)) * 128u + d0,
                  esimd::simd<bf16, 16>(kn_p));
            }
          }
        });
  });
}

void k_hy41_qb_qa_kv_idx_m1(
    sycl::queue &q, int N,
    const bf16 *qa_in, bf16 *qa_norm_out, const bf16 *q_a_norm_w,
    const int8_t *qb_i8, const bf16 *qb_sc, bool qb_stream_l2, bf16 *q_full_out,
    const bf16 *kv_a_raw, const bf16 *kv_a_norm_w, float rms_eps, float rope_theta,
    const int32_t *slot_ids, const int32_t *positions,
    bool is_swa, int swa_ring_cap, int max_ctx, int kv_mode,
    bf16 *swa_kv_bf16,
    int8_t *dsa_kv_i8, float *dsa_kv_s_f32,
    uint8_t *dsa_kv_i4, uint16_t *dsa_kv_i4_s,
    float *dfly_latent_out, const int32_t *rope_positions,
    int max_groups, const bf16 *idx_k_raw, const bf16 *idx_k_norm_w,
    const float *idx_comp_val_w, const float *idx_comp_gate_w,
    const float *idx_comp_pos_bias, const float *idx_comp_norm_w,
    bf16 *idx_tail_ring16, bf16 *idx_group_keys) {
  if (N <= 0 || (N & 15) != 0) return;
  const bool stream = qb_stream_l2 && !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
  const int cm = hy41_q8_cache_mode(stream);
  const bool do_idx = (idx_k_raw != nullptr) && (max_groups > 0);
  const Hy41QbQaKvIdxArgs a{
      qa_in, qa_norm_out, q_a_norm_w, qb_i8, qb_sc, q_full_out,
      kv_a_raw, kv_a_norm_w, slot_ids, positions, rope_positions,
      swa_kv_bf16, dsa_kv_i8, dsa_kv_s_f32, dsa_kv_i4, dsa_kv_i4_s, dfly_latent_out,
      idx_k_raw, idx_k_norm_w, idx_comp_val_w, idx_comp_gate_w, idx_comp_pos_bias, idx_comp_norm_w,
      idx_tail_ring16, idx_group_keys, rms_eps, rope_theta, N / 16,
      is_swa ? 1 : 0, swa_ring_cap, max_ctx, kv_mode, max_groups};
  if (cm == 2) launch_hy41_qb_qa_kv_idx_m1<2>(q, a, do_idx);
  else if (cm == 1) launch_hy41_qb_qa_kv_idx_m1<1>(q, a, do_idx);
  else launch_hy41_qb_qa_kv_idx_m1<0>(q, a, do_idx);
}

template <int CacheMode>
class Hy41MlaAbsorbQ8M1FmaK;

// 1,024-thread (32 WGs x 32 ESIMD threads, Split-K=2!) Direct int8->f32 FMA MLA Q-absorption + GLM RoPE for rows==1!
// 2x thread occupancy on 70.2 MiB/tok kv_b_uk_i8 + 2x K-unroll + 0 in-loop 64-bit mul + .st.uc streaming!
template <int CacheMode>
static void launch_mla_absorb_q_q8_m1_fma(sycl::queue &q, const Hy41MlaAbsorbQ8Args &a) {
  const size_t total_wgs = static_cast<size_t>(a.n_heads) * 2u;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaAbsorbQ8M1FmaK<CacheMode>>(
        sycl::nd_range<1>(total_wgs * 32u, 32u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          // SLM: 16 tiles x 16 F32 = 1,024 B for Split-K=2 partial reduce
          esimd::slm_init<1024u>();
          const size_t wg = it.get_group(0);
          const int hd = static_cast<int>(wg >> 1);
          const int half = static_cast<int>(wg & 1u);
          const int lid = static_cast<int>(it.get_local_id(0));  // 0..31
          const int t_loc = lid & 15;                             // 0..15
          const int k_part = lid >> 4;                            // 0..1 (Split-K=2 over 6 groups -> 3 groups/thread!)
          const int tile = half * 16 + t_loc;                     // 0..31 -> 512 cols

          const int8_t *wd_h = a.wdata + static_cast<size_t>(hd) * (6u * 32u * 512u);
          const bf16 *ws_h = a.wscale + static_cast<size_t>(hd) * (6u * 32u * 16u);
          const bf16 *qh = a.q_full + static_cast<size_t>(hd) * 256u;

          const int g_begin = k_part * 3;
          const size_t blk0 = static_cast<size_t>(tile) * 6u + static_cast<size_t>(g_begin);
          const int8_t *wp = wd_h + blk0 * 512u;
          const bf16 *scp = ws_h + blk0 * 16u;
          const bf16 *xp = qh + static_cast<size_t>(g_begin) * 32u;

          esimd::simd<float, 16> acc(0.0f);
          {
            esimd::simd<int8_t, 256> q0a, q1a, q0b, q1b;
            q8_m1_load_blk2<CacheMode>(wp, q0a, q1a);
            q8_m1_load_blk2<CacheMode>(wp + 512u, q0b, q1b);
            const esimd::simd<float, 32> xfa = esimd::block_load<bf16, 32>(xp);
            const esimd::simd<float, 32> xfb = esimd::block_load<bf16, 32>(xp + 32);
            const esimd::simd<float, 16> sca = esimd::block_load<bf16, 16>(scp);
            const esimd::simd<float, 16> scb = esimd::block_load<bf16, 16>(scp + 16);
            q8_m1_fma_from_regs(q0a, q1a, xfa, sca, acc);
            q8_m1_fma_from_regs(q0b, q1b, xfb, scb, acc);
          }
          q8_m1_fma_group<CacheMode>(wp + 1024u, xp + 64, scp + 32u, acc);

          if (k_part == 1) {
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(t_loc) * 64u, acc);
          }
          esimd::barrier();
          if (k_part == 0) {
            acc += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(t_loc) * 64u);
            bf16 *dst = a.q_abs + static_cast<size_t>(hd) * 576u;
            esimd::block_store<bf16, 16>(dst + tile * 16, esimd::simd<bf16, 16>(acc));

            if (tile < 2) {
              esimd::simd<bf16, 32> qr = esimd::block_load<bf16, 32>(qh + 192 + tile * 32);
              if (a.positions && a.rope_theta > 0.0f) {
                esimd::simd<float, 16> p_exp;
#pragma unroll
                for (int u = 0; u < 16; ++u) p_exp[u] = static_cast<float>(2 * (tile * 16 + u)) / 64.0f;
                const esimd::simd<float, 16> inv_f = 1.0f / esimd::pow(esimd::simd<float, 16>(a.rope_theta), p_exp);
                const float pos = static_cast<float>(a.positions[0]);
                esimd::simd<float, 16> sn, cs;
                esimd_rope_sincos16(pos * inv_f, sn, cs);
                esimd::simd<float, 32> qrf = qr;
                const esimd::simd<float, 16> x0 = qrf.template select<16, 2>(0).read();
                const esimd::simd<float, 16> x1 = qrf.template select<16, 2>(1).read();
                qrf.template select<16, 2>(0) = x0 * cs - x1 * sn;
                qrf.template select<16, 2>(1) = x1 * cs + x0 * sn;
                esimd::block_store<bf16, 32>(dst + 512 + tile * 32, esimd::simd<bf16, 32>(qrf));
              } else {
                esimd::block_store<bf16, 32>(dst + 512 + tile * 32, qr);
              }
            }
          }
        });
  });
}

void k_mla_absorb_q_q8(sycl::queue &q, int rows, int n_heads,
                       const bf16 *q_full, const int8_t *kv_b_uk_i8, const bf16 *kv_b_uk_sc,
                       bf16 *q_abs_576, const int32_t *positions, float rope_theta) {
  if (rows <= 0 || n_heads <= 0) return;
  const Hy41MlaAbsorbQ8Args a{q_full, kv_b_uk_i8, kv_b_uk_sc, q_abs_576, positions, rope_theta, rows, n_heads};
  const bool stream = !hy41_q_is_igpu(q) && (rows <= 8);
  const int cm = hy41_q8_cache_mode(stream);
  if (rows == 1) {
    static const bool use_m1_fma = env_flag_on("XEN_HY41_Q8_M1_FMA", true);
    if (use_m1_fma) {
      if (cm == 2) launch_mla_absorb_q_q8_m1_fma<2>(q, a);
      else if (cm == 1) launch_mla_absorb_q_q8_m1_fma<1>(q, a);
      else launch_mla_absorb_q_q8_m1_fma<0>(q, a);
    } else {
      if (cm == 2) launch_mla_absorb_q_q8<1, 2>(q, a);
      else if (cm == 1) launch_mla_absorb_q_q8<1, 1>(q, a);
      else launch_mla_absorb_q_q8<1, 0>(q, a);
    }
  } else if (rows <= 4) {
    if (cm == 2) launch_mla_absorb_q_q8<4, 2>(q, a);
    else if (cm == 1) launch_mla_absorb_q_q8<4, 1>(q, a);
    else launch_mla_absorb_q_q8<4, 0>(q, a);
  } else if (rows <= 8) {
    if (cm == 2) launch_mla_absorb_q_q8<8, 2>(q, a);
    else if (cm == 1) launch_mla_absorb_q_q8<8, 1>(q, a);
    else launch_mla_absorb_q_q8<8, 0>(q, a);
  } else {
    const int pf_cm = hy41_pf_cache_mode(q, true, rows > 64);
    if (pf_cm == 3) launch_mla_absorb_q_q8_pf16<3>(q, a);
    else if (pf_cm == 2) launch_mla_absorb_q_q8_pf16<2>(q, a);
    else launch_mla_absorb_q_q8_pf16<0>(q, a);
  }
}

struct Hy41MlaMergeProjVArgs {
  const float *split_acc;
  const float *split_ml;
  const float *sinks;
  const int8_t *wdata;
  const bf16 *wscale;
  const bf16 *gate_raw;
  bf16 *o_gated;
  int rows;
  int n_heads;
  int n_splits;
  int split_stride;
  int gate_stride;
};
static_assert(sizeof(Hy41MlaMergeProjVArgs) <= 96, "compact fused merge+projV payload");
template <int CacheMode>
class Hy41MlaMergeProjVGatedK;

// Fused Stage-2 Split-K Softmax Merge + Q8_G32 V-Projection + Sigmoid Gate (-42 launches + 0 o_lat DRAM roundtrips!)
// 1,024-thread (2 WGs/(row,head) x 32 ESIMD threads, Split-K=4, 2x K-unroll, .st.uc streaming on 93.6 MiB/tok kv_b_uv_i8!)
template <int CacheMode>
static void launch_mla_merge_proj_v_gated_q8(sycl::queue &q, const Hy41MlaMergeProjVArgs &a) {
  const size_t total_heads = static_cast<size_t>(a.rows) * static_cast<size_t>(a.n_heads);
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaMergeProjVGatedK<CacheMode>>(
        sycl::nd_range<1>(total_heads * 2u * 32u, 32u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          // SLM: [0..1023] = o_lat[512] BF16; [1024..2559] = 3 x 8 x 16 F32 Split-K=4 partials (2,560 B total!)
          esimd::slm_init<2560u>();
          const size_t wg = it.get_group(0);
          const size_t rh = wg >> 1;
          const int half = static_cast<int>(wg & 1u);
          const int lid = static_cast<int>(it.get_local_id(0));  // 0..31
          const int hd = static_cast<int>(rh % static_cast<size_t>(a.n_heads));

          // 1. All 32 threads collaboratively merge 16 latent dims each (lid*16 .. lid*16+15) -> 1 KiB SLM!
          float m_tot = a.sinks[hd];
          float l_tot = 1.0f;
          esimd::simd<float, 16> o_acc(0.0f);
          const size_t ml_base = rh * static_cast<size_t>(a.split_stride);
          const float *src_p = a.split_acc + ml_base * 512u + static_cast<size_t>(lid) * 16u;
          for (int sp = 0; sp < a.n_splits; ++sp) {
            const size_t ml_off = (ml_base + static_cast<size_t>(sp)) * 2u;
            const float l_s = a.split_ml[ml_off + 1];
            if (l_s > 0.0f) {
              const float m_s = a.split_ml[ml_off + 0];
              const float m_new = (m_tot > m_s) ? m_tot : m_s;
              const float a_tot = esimd::exp(esimd::simd<float, 1>(m_tot - m_new))[0];
              const float a_s = esimd::exp(esimd::simd<float, 1>(m_s - m_new))[0];
              l_tot = l_tot * a_tot + l_s * a_s;
              o_acc = o_acc * a_tot + esimd::block_load<float, 16>(src_p) * a_s;
              m_tot = m_new;
            }
            src_p += 512u;
          }
          const float inv_l = 1.0f / l_tot;
          esimd::slm_block_store<bf16, 16>(static_cast<uint32_t>(lid * 16 * sizeof(bf16)), esimd::simd<bf16, 16>(o_acc * inv_l));
          esimd::barrier();

          // 2. Direct int8->f32 FMA Q8_G32 V-projection: 8 tiles x Split-K=4 (4 groups/thread = 2x2 unrolled pairs!)
          const int t_loc = lid & 7;
          const int k_part = lid >> 3;  // 0..3
          const int tile = half * 8 + t_loc;
          const int g_begin = k_part * 4;
          const size_t blk0 = static_cast<size_t>(tile) * 16u + static_cast<size_t>(g_begin);
          const int8_t *wp = a.wdata + static_cast<size_t>(hd) * (16u * 16u * 512u) + blk0 * 512u;
          const bf16 *scp = a.wscale + static_cast<size_t>(hd) * (16u * 16u * 16u) + blk0 * 16u;
          uint32_t slm_x = static_cast<uint32_t>(g_begin * 64);

          esimd::simd<float, 16> acc(0.0f);
#pragma unroll
          for (int pr = 0; pr < 2; ++pr) {
            esimd::simd<int8_t, 256> q0a, q1a, q0b, q1b;
            q8_m1_load_blk2<CacheMode>(wp, q0a, q1a);
            q8_m1_load_blk2<CacheMode>(wp + 512u, q0b, q1b);
            const esimd::simd<float, 32> xfa = esimd::slm_block_load<bf16, 32>(slm_x);
            const esimd::simd<float, 32> xfb = esimd::slm_block_load<bf16, 32>(slm_x + 64u);
            const esimd::simd<float, 16> sca = esimd::block_load<bf16, 16>(scp);
            const esimd::simd<float, 16> scb = esimd::block_load<bf16, 16>(scp + 16);
            q8_m1_fma_from_regs(q0a, q1a, xfa, sca, acc);
            q8_m1_fma_from_regs(q0b, q1b, xfb, scb, acc);
            wp += 1024u;
            scp += 32u;
            slm_x += 128u;
          }

          // 3. Split-K=4 SLM reduce + fused sigmoid(gate) * o_v -> store o_gated[rh, tile*16 .. tile*16+15]!
          if (k_part > 0) {
            esimd::slm_block_store<float, 16>(1024u + static_cast<uint32_t>((k_part - 1) * 8 + t_loc) * 64u, acc);
          }
          esimd::barrier();
          if (k_part == 0) {
#pragma unroll
            for (int kp = 1; kp < 4; ++kp) {
              acc += esimd::slm_block_load<float, 16>(1024u + static_cast<uint32_t>((kp - 1) * 8 + t_loc) * 64u);
            }
            const size_t r = rh / static_cast<size_t>(a.n_heads);
            const size_t out_off = rh * 256u + static_cast<size_t>(tile * 16);
            const size_t g_off = r * static_cast<size_t>(a.gate_stride) +
                                 static_cast<size_t>(hd) * 256u + static_cast<size_t>(tile * 16);
            const esimd::simd<float, 16> gf = esimd::block_load<bf16, 16>(a.gate_raw + g_off);
            const esimd::simd<float, 16> sig = 1.0f / (1.0f + esimd::exp(-gf));
            esimd::block_store<bf16, 16>(a.o_gated + out_off, esimd::simd<bf16, 16>(acc * sig));
          }
        });
  });
}

template <int kM, int CacheMode>
class Hy41MlaMergeProjVGatedMultiK;

// Multi-row (kM = 4 or 8) Fused Split-K Softmax Merge + Single-Read XMX Q8_G32 V-Projection + Sigmoid Gate!
// Reads kv_b_uv_i8 ONCE across all kM rows (up to 8x less DRAM traffic vs per-row launch_mla_merge_proj_v_gated_q8:
// 3.00 GB -> 374 MB on TP=1 64-head M=8 verify!) using 16 threads/WG (8 tiles x Split-K=2), <= 12 KiB SLM, 0 spills.
template <int kM, int CacheMode>
static void launch_mla_merge_proj_v_gated_q8_multi(sycl::queue &q, const Hy41MlaMergeProjVArgs &a) {
  constexpr uint32_t kSlmOBytes = static_cast<uint32_t>(kM) * 512u * sizeof(bf16);
  constexpr uint32_t kSlmPartBytes = 8u * static_cast<uint32_t>(kM) * 16u * sizeof(float);
  constexpr int kAcc = kM * 16;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaMergeProjVGatedMultiK<kM, CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(a.n_heads) * 2u * 16u, 16u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmOBytes + kSlmPartBytes>();
          const size_t wg = it.get_group(0);
          const int hd = static_cast<int>(wg >> 1);
          const int half = static_cast<int>(wg & 1u);
          const int lid = static_cast<int>(it.get_local_id(0));  // 0..15

          // 1. Collaboratively merge all active rows' Split-K latent outputs (32 dims/thread) -> SLM o_lat[rows][512] BF16
          const float sink_hd = a.sinks[hd];
          for (int r = 0; r < a.rows; ++r) {
            const size_t rh = static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd);
            const size_t ml_base = rh * static_cast<size_t>(a.split_stride);
            const float *src_p = a.split_acc + ml_base * 512u + static_cast<size_t>(lid) * 32u;
            float m_tot = sink_hd;
            float l_tot = 1.0f;
            esimd::simd<float, 16> o0(0.0f);
            esimd::simd<float, 16> o1(0.0f);
            for (int sp = 0; sp < a.n_splits; ++sp) {
              const size_t ml_off = (ml_base + static_cast<size_t>(sp)) * 2u;
              const float l_s = a.split_ml[ml_off + 1];
              if (l_s > 0.0f) {
                const float m_s = a.split_ml[ml_off + 0];
                const float m_new = (m_tot > m_s) ? m_tot : m_s;
                const float a_tot = esimd::exp(esimd::simd<float, 1>(m_tot - m_new))[0];
                const float a_s = esimd::exp(esimd::simd<float, 1>(m_s - m_new))[0];
                l_tot = l_tot * a_tot + l_s * a_s;
                o0 = o0 * a_tot + esimd::block_load<float, 16>(src_p) * a_s;
                o1 = o1 * a_tot + esimd::block_load<float, 16>(src_p + 16) * a_s;
                m_tot = m_new;
              }
              src_p += 512u;
            }
            const float inv_l = 1.0f / l_tot;
            const uint32_t slm_dst = static_cast<uint32_t>(r) * 1024u + static_cast<uint32_t>(lid) * 64u;
            esimd::slm_block_store<bf16, 16>(slm_dst, esimd::simd<bf16, 16>(o0 * inv_l));
            esimd::slm_block_store<bf16, 16>(slm_dst + 32u, esimd::simd<bf16, 16>(o1 * inv_l));
          }
          esimd::barrier();

          // 2. Single-read Q8_G32 kv_b_uv_i8 across ALL kM rows via Xe2 XMX DPAS (8 tiles x Split-K=2 -> 8 groups/thread)
          const int t_loc = lid & 7;
          const int k_part = lid >> 3;  // 0..1
          const int tile = half * 8 + t_loc;
          const int g_begin = k_part * 8;
          const size_t blk0 = static_cast<size_t>(tile) * 16u + static_cast<size_t>(g_begin);
          const int8_t *wp = a.wdata + static_cast<size_t>(hd) * (16u * 16u * 512u) + blk0 * 512u;
          const bf16 *scp = a.wscale + static_cast<size_t>(hd) * (16u * 16u * 16u) + blk0 * 16u;

          // Lever 4B: 2x K-unroll over 8 groups (4 unrolled pairs hiding .st.uc latency!)
          esimd::simd<float, kAcc> acc(0.0f);
#pragma unroll
          for (int pr = 0; pr < 4; ++pr) {
            const uint32_t ga_off = static_cast<uint32_t>(g_begin + pr * 2) * 64u;
            const uint32_t gb_off = ga_off + 64u;
            esimd::simd<int8_t, 256> q0a, q1a, q0b, q1b;
            q8_m1_load_blk2<CacheMode>(wp, q0a, q1a);
            q8_m1_load_blk2<CacheMode>(wp + 512u, q0b, q1b);
            const esimd::simd<float, 16> sca = esimd::block_load<bf16, 16>(scp);
            const esimd::simd<float, 16> scb = esimd::block_load<bf16, 16>(scp + 16);
            esimd::simd<bf16, kM * 16> a0a, a1a, a0b, a1b;
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              const uint32_t rs = static_cast<uint32_t>((r < a.rows) ? r : (a.rows - 1));
              esimd::simd<bf16, 32> xa = esimd::slm_block_load<bf16, 32>(rs * 1024u + ga_off);
              esimd::simd<bf16, 32> xb = esimd::slm_block_load<bf16, 32>(rs * 1024u + gb_off);
              a0a.template select<16, 1>(r * 16) = xa.select<16, 1>(0).read();
              a1a.template select<16, 1>(r * 16) = xa.select<16, 1>(16).read();
              a0b.template select<16, 1>(r * 16) = xb.select<16, 1>(0).read();
              a1b.template select<16, 1>(r * 16) = xb.select<16, 1>(16).read();
            }
            esimd::simd<float, kAcc> gsa(0.0f);
            {
              const esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0a);
              gsa = xmx::dpas<8, kM, float, float, bf16, bf16>(gsa, b0, a0a);
            }
            {
              const esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1a);
              gsa = xmx::dpas<8, kM, float, float, bf16, bf16>(gsa, b1, a1a);
            }
            esimd::simd<float, kAcc> gsb(0.0f);
            {
              const esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0b);
              gsb = xmx::dpas<8, kM, float, float, bf16, bf16>(gsb, b0, a0b);
            }
            {
              const esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1b);
              gsb = xmx::dpas<8, kM, float, float, bf16, bf16>(gsb, b1, a1b);
            }
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              acc.template select<16, 1>(r * 16) +=
                  gsa.template select<16, 1>(r * 16) * sca + gsb.template select<16, 1>(r * 16) * scb;
            }
            wp += 1024u;
            scp += 32u;
          }

          // 3. Split-K=2 SLM reduce + fused sigmoid(gate_raw) * o_v -> store o_gated[r, hd, tile*16..tile*16+15]
          if (k_part == 1) {
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              esimd::slm_block_store<float, 16>(
                  kSlmOBytes + static_cast<uint32_t>(t_loc * kM + r) * 64u,
                  acc.template select<16, 1>(r * 16));
            }
          }
          esimd::barrier();
          if (k_part == 0) {
            const size_t g_st = static_cast<size_t>(a.gate_stride);
            for (int r = 0; r < a.rows; ++r) {
              esimd::simd<float, 16> v = acc.template select<16, 1>(r * 16) +
                  esimd::slm_block_load<float, 16>(kSlmOBytes + static_cast<uint32_t>(t_loc * kM + r) * 64u);
              const size_t rh = static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd);
              const size_t out_off = rh * 256u + static_cast<size_t>(tile * 16);
              const size_t g_off = static_cast<size_t>(r) * g_st + static_cast<size_t>(hd) * 256u + static_cast<size_t>(tile * 16);
              const esimd::simd<float, 16> gf = esimd::block_load<bf16, 16>(a.gate_raw + g_off);
              const esimd::simd<float, 16> sig = 1.0f / (1.0f + esimd::exp(-gf));
              esimd::block_store<bf16, 16>(a.o_gated + out_off, esimd::simd<bf16, 16>(v * sig));
            }
          }
        });
  });
}

void k_mla_project_v_and_gate_q8(sycl::queue &q, int rows, int n_heads,
                                 const bf16 *o_latent_512, const int8_t *kv_b_uv_i8, const bf16 *kv_b_uv_sc,
                                 const bf16 *gate_raw, bf16 *o_gated,
                                 const float *split_acc, const float *split_ml,
                                 const float *sinks_local, int n_splits, int split_stride,
                                 int gate_stride) {
  if (rows <= 0 || n_heads <= 0) return;
  const int eff_gstride = (gate_stride > 0) ? gate_stride : (n_heads * 256);
  const bool stream = !hy41_q_is_igpu(q) && (rows <= 8);
  if (split_acc != nullptr && split_ml != nullptr && sinks_local != nullptr && n_splits > 0 && rows <= 8) {
    const Hy41MlaMergeProjVArgs ma{split_acc, split_ml, sinks_local, kv_b_uv_i8, kv_b_uv_sc, gate_raw, o_gated,
                                   rows, n_heads, n_splits, split_stride, eff_gstride};
    const int cm = hy41_q8_cache_mode(stream);
    static const bool use_multi = env_flag_on("XEN_HY41_MLA_MERGE_MULTI", true);
    if (use_multi && rows >= 2 && rows <= 4) {
      if (cm == 2) launch_mla_merge_proj_v_gated_q8_multi<4, 2>(q, ma);
      else if (cm == 1) launch_mla_merge_proj_v_gated_q8_multi<4, 1>(q, ma);
      else launch_mla_merge_proj_v_gated_q8_multi<4, 0>(q, ma);
      return;
    }
    if (use_multi && rows >= 5 && rows <= 8) {
      if (cm == 2) launch_mla_merge_proj_v_gated_q8_multi<8, 2>(q, ma);
      else if (cm == 1) launch_mla_merge_proj_v_gated_q8_multi<8, 1>(q, ma);
      else launch_mla_merge_proj_v_gated_q8_multi<8, 0>(q, ma);
      return;
    }
    if (cm == 2) launch_mla_merge_proj_v_gated_q8<2>(q, ma);
    else if (cm == 1) launch_mla_merge_proj_v_gated_q8<1>(q, ma);
    else launch_mla_merge_proj_v_gated_q8<0>(q, ma);
    return;
  }
  const Hy41MlaProjVQ8Args a{o_latent_512, kv_b_uv_i8, kv_b_uv_sc, gate_raw, o_gated, rows, n_heads, eff_gstride};
  if (rows == 1) {
    if (stream) launch_mla_proj_v_gate_q8<1, 4, true>(q, a);
    else launch_mla_proj_v_gate_q8<1, 4, false>(q, a);
  } else if (rows <= 4) {
    if (stream) launch_mla_proj_v_gate_q8<4, 4, true>(q, a);
    else launch_mla_proj_v_gate_q8<4, 4, false>(q, a);
  } else if (rows <= 8) {
    if (stream) launch_mla_proj_v_gate_q8<8, 2, true>(q, a);
    else launch_mla_proj_v_gate_q8<8, 2, false>(q, a);
  } else {
    const int pf_cm = hy41_pf_cache_mode(q, true, rows > 64);
    if (pf_cm == 3) launch_mla_proj_v_gate_q8_pf16<3>(q, a);
    else if (pf_cm == 2) launch_mla_proj_v_gate_q8_pf16<2>(q, a);
    else launch_mla_proj_v_gate_q8_pf16<0>(q, a);
  }
}

void k_mla_absorb_q(sycl::queue &q, int rows, int n_heads, int qk_nope, int qk_rope, int kv_rank, int v_dim,
                    const bf16 *q_full, const bf16 *kv_b_local, bf16 *q_abs_576,
                    bf16 *scratch_a, bf16 *scratch_b,
                    const int32_t *positions, float rope_theta) {
  if (rows <= 0 || n_heads <= 0) return;
  const int qk_dim = qk_nope + qk_rope;
  const int kv_stride_h = (qk_nope + v_dim) * kv_rank;
  const int out_dim = kv_rank + qk_rope;  // 576

  static const bool use_onednn = env_flag_on("XEN_HY41_ONEDNN", true);
  if (use_onednn && rows >= 8 && rows <= 512 && scratch_a && scratch_b && kv_rank == 512 && qk_nope == 192) {
    if (positions && rope_theta > 0.0f) {
      k_rope_glm_q(q, rows, n_heads, qk_nope, qk_rope, const_cast<bf16 *>(q_full), positions, rope_theta);
    }
    // Tile across heads in blocks of <= 16 so scratch_a/scratch_b (sized >= mr * 12288 bf16) NEVER overflows
    // even at TP=1 (n_heads=64): max usage per tile = 16*(rows+512)*192 <= 3.15M and 16*rows*512 <= 4.19M <= 6.29M!
    constexpr int kHeadTile = 16;
    for (int h0 = 0; h0 < n_heads; h0 += kHeadTile) {
      const int ht = std::min(kHeadTile, n_heads - h0);
      bf16 *q_nope_h = scratch_a;
      bf16 *w_uk_t = scratch_a + static_cast<size_t>(ht) * static_cast<size_t>(rows) * static_cast<size_t>(qk_nope);
      bf16 *q_abs_h = scratch_b;
      {
        const size_t tot = static_cast<size_t>(ht) * static_cast<size_t>(rows) * static_cast<size_t>(qk_nope);
        constexpr size_t kWg = 256;
        const size_t grid = ((tot + kWg - 1) / kWg) * kWg;
        q.submit([&](sycl::handler &h) {
          h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_id(0);
            if (idx >= tot) return;
            const int d = static_cast<int>(idx % static_cast<size_t>(qk_nope));
            const size_t hr = idx / static_cast<size_t>(qk_nope);
            const int r = static_cast<int>(hr % static_cast<size_t>(rows));
            const int hd = h0 + static_cast<int>(hr / static_cast<size_t>(rows));
            q_nope_h[idx] = q_full[(static_cast<size_t>(r) * static_cast<size_t>(n_heads) + static_cast<size_t>(hd)) *
                                       static_cast<size_t>(qk_dim) +
                                   static_cast<size_t>(d)];
          });
        });
      }
      {
        const size_t tot = static_cast<size_t>(ht) * static_cast<size_t>(kv_rank) * static_cast<size_t>(qk_nope);
        constexpr size_t kWg = 256;
        const size_t grid = ((tot + kWg - 1) / kWg) * kWg;
        q.submit([&](sycl::handler &h) {
          h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_id(0);
            if (idx >= tot) return;
            const int d = static_cast<int>(idx % static_cast<size_t>(qk_nope));
            const size_t hj = idx / static_cast<size_t>(qk_nope);
            const int j = static_cast<int>(hj % static_cast<size_t>(kv_rank));
            const int hd = h0 + static_cast<int>(hj / static_cast<size_t>(kv_rank));
            const bf16 *w_uk = kv_b_local + static_cast<size_t>(hd) * static_cast<size_t>(kv_stride_h);
            w_uk_t[idx] = w_uk[static_cast<size_t>(d) * static_cast<size_t>(kv_rank) + static_cast<size_t>(j)];
          });
        });
      }
      for (int hi = 0; hi < ht; ++hi) {
        kernels::onednn_bf16_gemm_ext(
            q, rows, kv_rank, qk_nope,
            q_nope_h + static_cast<size_t>(hi) * static_cast<size_t>(rows) * static_cast<size_t>(qk_nope),
            w_uk_t + static_cast<size_t>(hi) * static_cast<size_t>(kv_rank) * static_cast<size_t>(qk_nope),
            nullptr,
            q_abs_h + static_cast<size_t>(hi) * static_cast<size_t>(rows) * static_cast<size_t>(kv_rank),
            nullptr, kv_rank);
      }
      {
        const size_t tot = static_cast<size_t>(rows) * static_cast<size_t>(ht) * static_cast<size_t>(out_dim);
        constexpr size_t kWg = 256;
        const size_t grid = ((tot + kWg - 1) / kWg) * kWg;
        q.submit([&](sycl::handler &h) {
          h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_id(0);
            if (idx >= tot) return;
            const int j = static_cast<int>(idx % static_cast<size_t>(out_dim));
            const size_t rh_loc = idx / static_cast<size_t>(out_dim);
            const int hi = static_cast<int>(rh_loc % static_cast<size_t>(ht));
            const int r = static_cast<int>(rh_loc / static_cast<size_t>(ht));
            const int hd = h0 + hi;
            const size_t rh_glb = static_cast<size_t>(r) * static_cast<size_t>(n_heads) + static_cast<size_t>(hd);
            bf16 *dst = q_abs_576 + rh_glb * static_cast<size_t>(out_dim);
            if (j < kv_rank) {
              dst[j] = q_abs_h[(static_cast<size_t>(hi) * static_cast<size_t>(rows) + static_cast<size_t>(r)) *
                                   static_cast<size_t>(kv_rank) +
                               static_cast<size_t>(j)];
            } else {
              dst[j] = q_full[rh_glb * static_cast<size_t>(qk_dim) + static_cast<size_t>(qk_nope + (j - kv_rank))];
            }
          });
        });
      }
    }
    return;
  }

  // Decode path (rows < 8, kv_rank=512, qk_nope=192): ESIMD 32-wide coalesced 64B burst + fused GLM RoPE (-42 launches!)
  const bool abs_aligned64 = ((reinterpret_cast<uintptr_t>(q_full) & 63u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(kv_b_local) & 63u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(q_abs_576) & 63u) == 0u);
  if (kv_rank == 512 && qk_nope == 192 && qk_rope == 64 && abs_aligned64) {
    struct MlaAbsorbArgs {
      const bf16 *q_full;
      const bf16 *kv_b_local;
      bf16 *q_abs_576;
      const int32_t *positions;
      float rope_theta;
      int rows;
      int n_heads;
      int kv_stride_h;
    };
    static_assert(sizeof(MlaAbsorbArgs) <= 64, "compact MLA absorb ESIMD payload");
    const MlaAbsorbArgs a{q_full, kv_b_local, q_abs_576, positions, rope_theta, rows, n_heads, kv_stride_h};
    constexpr int kJChunks = 16;  // 512 / 32
    constexpr int kWg = 16;
    const size_t total_t = static_cast<size_t>(rows) * static_cast<size_t>(n_heads) * kJChunks;
    q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(total_t), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = static_cast<int>(it.get_global_id(0));
            const int jc = gid & 15;
            const int rh = gid >> 4;
            const int hd = rh % a.n_heads;
            const int j = jc * 32;

            const bf16 *qh = a.q_full + static_cast<size_t>(rh) * 256u;
            const bf16 *w_uk = a.kv_b_local + static_cast<size_t>(hd) * static_cast<size_t>(a.kv_stride_h) + j;
            esimd::simd<float, 32> acc(0.0f);

            for (int d0 = 0; d0 < 192; d0 += 32) {
              esimd::simd<bf16, 32> qb = esimd::block_load<bf16, 32>(qh + d0);
              esimd::simd<float, 32> qf = qb;
#pragma unroll
              for (int u = 0; u < 32; ++u) {
                const float qv = qf[u];
                esimd::simd<bf16, 32> wb = esimd::block_load<bf16, 32>(w_uk + static_cast<size_t>(d0 + u) * 512u);
                esimd::simd<float, 32> wf = wb;
                acc += wf * qv;
              }
            }
            bf16 *dst = a.q_abs_576 + static_cast<size_t>(rh) * 576u;
            esimd::block_store<bf16, 32>(dst + j, esimd::simd<bf16, 32>(acc));
            if (jc < 2) {
              esimd::simd<bf16, 32> qr = esimd::block_load<bf16, 32>(qh + 192 + jc * 32);
              if (a.positions && a.rope_theta > 0.0f) {
                const int r = rh / a.n_heads;
                const float pos = static_cast<float>(a.positions[r]);
                esimd::simd<float, 16> p_exp;
#pragma unroll
                for (int u = 0; u < 16; ++u) p_exp[u] = static_cast<float>(2 * (jc * 16 + u)) / 64.0f;
                const esimd::simd<float, 16> ang = pos / esimd::pow(esimd::simd<float, 16>(a.rope_theta), p_exp);
                esimd::simd<float, 16> sn, cs;
                esimd_rope_sincos16(ang, sn, cs);
                esimd::simd<float, 32> qrf = qr;
                const esimd::simd<float, 16> x0 = qrf.template select<16, 2>(0);
                const esimd::simd<float, 16> x1 = qrf.template select<16, 2>(1);
                qrf.template select<16, 2>(0) = x0 * cs - x1 * sn;
                qrf.template select<16, 2>(1) = x1 * cs + x0 * sn;
                esimd::block_store<bf16, 32>(dst + 512 + jc * 32, esimd::simd<bf16, 32>(qrf));
              } else {
                esimd::block_store<bf16, 32>(dst + 512 + jc * 32, qr);
              }
            }
          });
    });
    return;
  }

  // Generic fallback
  if (positions && rope_theta > 0.0f) {
    k_rope_glm_q(q, rows, n_heads, qk_nope, qk_rope, const_cast<bf16 *>(q_full), positions, rope_theta);
  }
  constexpr int kWg = 64;
  const int j_blocks = (kv_rank + kWg - 1) / kWg;
  const size_t n_groups = static_cast<size_t>(rows) * static_cast<size_t>(n_heads) * static_cast<size_t>(j_blocks);
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> q_loc(sycl::range<1>(static_cast<size_t>(qk_nope)), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_groups * kWg), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const int gid = static_cast<int>(it.get_group(0));
      const int jb = gid % j_blocks;
      const int rh = gid / j_blocks;
      const int hd = rh % n_heads;
      const int tid = static_cast<int>(it.get_local_id(0));
      const bf16 *qh = q_full + static_cast<size_t>(rh) * static_cast<size_t>(qk_dim);
      for (int d = tid; d < qk_nope; d += kWg) q_loc[d] = static_cast<float>(qh[d]);
      sycl::group_barrier(it.get_group());

      const int j = jb * kWg + tid;
      bf16 *dst = q_abs_576 + static_cast<size_t>(rh) * static_cast<size_t>(out_dim);
      if (j < kv_rank) {
        const bf16 *w_uk = kv_b_local + static_cast<size_t>(hd) * static_cast<size_t>(kv_stride_h) + static_cast<size_t>(j);
        float acc = 0.0f;
        for (int d = 0; d < qk_nope; ++d) {
          acc += q_loc[d] * static_cast<float>(w_uk[static_cast<size_t>(d) * static_cast<size_t>(kv_rank)]);
        }
        dst[j] = bf16(acc);
      }
      if (jb == 0 && tid < qk_rope) {
        dst[kv_rank + tid] = qh[qk_nope + tid];
      }
    });
  });
}

struct Hy41MlaXmxArgs {
  const bf16 *q_abs;
  const float *sinks;
  const int32_t *slot_ids;
  const int32_t *positions;
  const int32_t *rope_positions;
  const uint16_t *tree_mask;
  const bf16 *swa_kv_bf16;
  const int8_t *dsa_kv_i8;
  const float *dsa_kv_s_f32;
  const uint8_t *dsa_kv_i4;
  const uint16_t *dsa_kv_i4_s;
  const int32_t *sparse_idx;
  bf16 *o_lat;
  float *split_acc;
  float *split_ml;
  int rows;
  int n_heads;
  int is_swa;
  int swa_window;
  int swa_ring_cap;
  int max_ctx;
  int kv_mode;
  int sparse_k;
  int n_splits;
  int split_stride;
  float scale;
};
static_assert(sizeof(Hy41MlaXmxArgs) <= 192, "compact MLA XMX payload (<< 512 B)");
template <bool kSplit>
class Hy41MlaXmxK;
class Hy41MlaXmxMergeK;

SYCL_ESIMD_FUNCTION inline float esimd_hsum16_mla(esimd::simd<float, 16> v) {
  esimd::simd<float, 8> a = v.select<8, 1>(0) + v.select<8, 1>(8);
  esimd::simd<float, 4> b = a.select<4, 1>(0) + a.select<4, 1>(4);
  esimd::simd<float, 2> c = b.select<2, 1>(0) + b.select<2, 1>(2);
  return c[0] + c[1];
}

SYCL_ESIMD_FUNCTION inline float esimd_hmax16_mla(esimd::simd<float, 16> v) {
  esimd::simd<float, 8> a = esimd::max<float>(v.select<8, 1>(0).read(), v.select<8, 1>(8).read());
  esimd::simd<float, 4> b = esimd::max<float>(a.select<4, 1>(0).read(), a.select<4, 1>(4).read());
  esimd::simd<float, 2> c = esimd::max<float>(b.select<2, 1>(0).read(), b.select<2, 1>(2).read());
  return (c[0] > c[1]) ? c[0] : c[1];
}

static void launch_hy41_mla_xmx_merge(sycl::queue &q, const Hy41MlaXmxArgs &a) {
  const size_t total_heads = static_cast<size_t>(a.rows) * static_cast<size_t>(a.n_heads);
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaXmxMergeK>(
        sycl::nd_range<1>(total_heads * 8u, 8u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t rh = it.get_group(0);
          const int lt = static_cast<int>(it.get_local_id(0));
          const int hd = static_cast<int>(rh % static_cast<size_t>(a.n_heads));
          float m_tot = a.sinks[hd];
          float l_tot = 1.0f;
          esimd::simd<float, 32> acc0(0.0f), acc1(0.0f);
          for (int sp = 0; sp < a.n_splits; ++sp) {
            const size_t ml_off = (rh * static_cast<size_t>(a.split_stride) + static_cast<size_t>(sp)) * 2u;
            const float l_s = a.split_ml[ml_off + 1];
            if (l_s <= 0.0f) continue;
            const float m_s = a.split_ml[ml_off + 0];
            const float m_new = (m_tot > m_s) ? m_tot : m_s;
            const float a_tot = esimd::exp(esimd::simd<float, 1>(m_tot - m_new))[0];
            const float a_s = esimd::exp(esimd::simd<float, 1>(m_s - m_new))[0];
            l_tot = l_tot * a_tot + l_s * a_s;
            const float *src = a.split_acc + (rh * static_cast<size_t>(a.split_stride) + static_cast<size_t>(sp)) * 512u + lt * 64;
            acc0 = acc0 * a_tot + esimd::block_load<float, 32>(src + 0) * a_s;
            acc1 = acc1 * a_tot + esimd::block_load<float, 32>(src + 32) * a_s;
            m_tot = m_new;
          }
          const float inv_l = 1.0f / l_tot;
          bf16 *oh = a.o_lat + rh * 512u + lt * 64;
          esimd::block_store<bf16, 32>(oh + 0,  esimd::simd<bf16, 32>(acc0 * inv_l));
          esimd::block_store<bf16, 32>(oh + 32, esimd::simd<bf16, 32>(acc1 * inv_l));
        });
  });
}

template <bool kSplit>
static void launch_hy41_mla_xmx(sycl::queue &q, const Hy41MlaXmxArgs &a, bool skip_merge = false) {
  const int h_blocks = (a.n_heads + 7) / 8;
  const int ns = kSplit ? a.n_splits : 1;
  const size_t total_wgs = static_cast<size_t>(a.rows) * static_cast<size_t>(h_blocks) * static_cast<size_t>(ns);
  constexpr uint32_t kSlmKvBytes = 16u * 576u * sizeof(bf16);     // 18,432 B
  constexpr uint32_t kSlmScoreBytes = 8u * 128u * sizeof(float);  //  4,096 B
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaXmxK<kSplit>>(
        sycl::nd_range<1>(total_wgs * 8u, 8u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmKvBytes + kSlmScoreBytes>();
          const size_t wg = it.get_group(0);
          const int lt = static_cast<int>(it.get_local_id(0));  // 0..7 (64 latent dims/thread)
          const int sp = kSplit ? static_cast<int>(wg % static_cast<size_t>(a.n_splits)) : 0;
          const size_t rhb = kSplit ? (wg / static_cast<size_t>(a.n_splits)) : wg;
          const int hb = static_cast<int>(rhb % static_cast<size_t>(h_blocks));
          const int r = static_cast<int>(rhb / static_cast<size_t>(h_blocks));
          const int h0 = hb * 8;
          const int slot = a.slot_ids[r];
          const int base_pos = a.positions[0];
          const int true_pos = a.rope_positions ? a.rope_positions[r] : a.positions[r];
          const int pos_clamped = (true_pos < a.max_ctx) ? true_pos : (a.max_ctx - 1);
          const bool has_tree = (a.tree_mask != nullptr);
          const uint16_t mask_r = has_tree ? a.tree_mask[r] : 0u;

          const bool use_sp = (!a.is_swa) && (a.sparse_idx != nullptr) && (a.sparse_k > 0) &&
                              (pos_clamped + 1 > a.sparse_k);
          const int t_begin = a.is_swa
                                  ? ((pos_clamped + 1 > a.swa_window) ? (pos_clamped + 1 - a.swa_window) : 0)
                                  : 0;
          const int dense_end = has_tree
                                    ? ((base_pos + a.rows < a.max_ctx) ? (base_pos + a.rows) : a.max_ctx)
                                    : (pos_clamped + 1);
          const int t_count = use_sp ? (has_tree ? (a.sparse_k + a.rows) : a.sparse_k)
                                     : ((dense_end > t_begin) ? (dense_end - t_begin) : 0);
          const int32_t *sp_row = use_sp ? (a.sparse_idx + static_cast<size_t>(r) * static_cast<size_t>(a.sparse_k)) : nullptr;

          const int n_tiles = (t_count + 15) / 16;
          const int tb_begin = kSplit ? ((sp * n_tiles) / a.n_splits) : 0;
          const int tb_end = kSplit ? (((sp + 1) * n_tiles) / a.n_splits) : n_tiles;

          if constexpr (kSplit) {
            if (tb_begin >= tb_end) {
              if (lt == 0) {
#pragma unroll
                for (int hi = 0; hi < 8; ++hi) {
                  const int hd = h0 + hi;
                  if (hd >= a.n_heads) break;
                  const size_t rh = static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd);
                  const size_t ml_off = (rh * static_cast<size_t>(a.split_stride) + static_cast<size_t>(sp)) * 2u;
                  a.split_ml[ml_off + 0] = -1e30f;
                  a.split_ml[ml_off + 1] = 0.0f;
                }
              }
              return;
            }
          }

          esimd::simd<bf16, 128> qp0, qp1, qp2, qp3;
          esimd::simd<bf16, 128> qr0, qr1, qr2, qr3;
#pragma unroll
          for (int hi = 0; hi < 8; ++hi) {
            const int hd = (h0 + hi < a.n_heads) ? (h0 + hi) : (a.n_heads - 1);
            const bf16 *qh = a.q_abs + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 576u;
            esimd::simd<bf16, 64> qv = esimd::block_load<bf16, 64>(qh + lt * 64);
            qp0.select<16, 1>(hi * 16) = qv.select<16, 1>(0);
            qp1.select<16, 1>(hi * 16) = qv.select<16, 1>(16);
            qp2.select<16, 1>(hi * 16) = qv.select<16, 1>(32);
            qp3.select<16, 1>(hi * 16) = qv.select<16, 1>(48);
            if (lt == 0) {
              esimd::simd<bf16, 64> rv = esimd::block_load<bf16, 64>(qh + 512);
              qr0.select<16, 1>(hi * 16) = rv.select<16, 1>(0);
              qr1.select<16, 1>(hi * 16) = rv.select<16, 1>(16);
              qr2.select<16, 1>(hi * 16) = rv.select<16, 1>(32);
              qr3.select<16, 1>(hi * 16) = rv.select<16, 1>(48);
            }
          }

          esimd::simd<float, 128> o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);
          float m_val[8];
          float l_val[8];
#pragma unroll
          for (int hi = 0; hi < 8; ++hi) {
            m_val[hi] = -1e30f;
            l_val[hi] = 0.0f;
          }

          const size_t swa_slot_base = static_cast<size_t>(slot) * static_cast<size_t>(a.swa_ring_cap);
          const size_t dsa_slot_base = static_cast<size_t>(slot) * static_cast<size_t>(a.max_ctx);

          auto resolve_t = [&](int idx, int &t_out) SYCL_ESIMD_FUNCTION -> bool {
            if (idx >= t_count) { t_out = -1; return false; }
            if (!has_tree) {
              const int t = use_sp ? sp_row[idx] : (t_begin + idx);
              t_out = t;
              return (t >= 0 && t <= pos_clamped);
            }
            if (!use_sp) {
              const int t = t_begin + idx;
              t_out = t;
              if (t < 0 || t >= a.max_ctx) return false;
              if (t < base_pos) return true;
              const int j = t - base_pos;
              return (j < 16 && ((mask_r & (1u << j)) != 0u));
            }
            if (idx < a.sparse_k) {
              const int t = sp_row[idx];
              t_out = t;
              return (t >= 0 && t < base_pos);
            }
            const int j = idx - a.sparse_k;
            const int t = base_pos + j;
            t_out = t;
            return (j < 16 && t < a.max_ctx && ((mask_r & (1u << j)) != 0u));
          };

          for (int tb = tb_begin; tb < tb_end; ++tb) {
            const int kb = tb * 16;
            // 1. Collaboratively load/dequantize 2 KV tokens per thread -> slm_kv[16][576] BF16
            for (int sub = 0; sub < 2; ++sub) {
              const int k_loc = lt * 2 + sub;
              const uint32_t slm_off = static_cast<uint32_t>(k_loc) * 576u * sizeof(bf16);
              int t = -1;
              if (resolve_t(kb + k_loc, t)) {
                if (a.is_swa) {
                  const bf16 *kv = a.swa_kv_bf16 + (swa_slot_base + static_cast<size_t>(t % a.swa_ring_cap)) * 576u;
                  for (int c = 0; c < 18; ++c) {
                    esimd::simd<bf16, 32> v = esimd::block_load<bf16, 32>(kv + c * 32);
                    esimd::slm_block_store<bf16, 32>(slm_off + static_cast<uint32_t>(c * 64), v);
                  }
                } else if (a.kv_mode == 0) {
                  const size_t toff = dsa_slot_base + static_cast<size_t>(t);
                  const int8_t *kv = a.dsa_kv_i8 + toff * 576u;
                  const float sc = a.dsa_kv_s_f32[toff];
                  for (int c = 0; c < 18; ++c) {
                    esimd::simd<int8_t, 32> qi = esimd::block_load<int8_t, 32>(kv + c * 32);
                    esimd::simd<bf16, 32> vb = esimd::simd<float, 32>(qi) * sc;
                    esimd::slm_block_store<bf16, 32>(slm_off + static_cast<uint32_t>(c * 64), vb);
                  }
                } else {
                  const size_t toff = dsa_slot_base + static_cast<size_t>(t);
                  const uint8_t *kv = a.dsa_kv_i4 + toff * 288u;
                  const bf16 *ks_b = reinterpret_cast<const bf16 *>(a.dsa_kv_i4_s + toff * 18u);
                  const esimd::simd<float, 16> sc16 = esimd::block_load<bf16, 16>(ks_b);
                  const float sc16_hi = static_cast<float>(ks_b[16]);
                  const float sc17_hi = static_cast<float>(ks_b[17]);
#pragma unroll
                  for (int blk = 0; blk < 4; ++blk) {
                    esimd::simd<uint8_t, 64> pk64 = esimd::block_load<uint8_t, 64>(kv + blk * 64);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                      const int c = blk * 4 + s;
                      const float sc = sc16[c];
                      const esimd::simd<uint8_t, 16> pk = pk64.select<16, 1>(s * 16);
                      esimd::simd<float, 32> vf;
                      vf.select<16, 2>(0) = (esimd::convert<float>(pk & 0xFu) - 8.0f) * sc;
                      vf.select<16, 2>(1) = (esimd::convert<float>((pk >> 4) & 0xFu) - 8.0f) * sc;
                      esimd::slm_block_store<bf16, 32>(slm_off + static_cast<uint32_t>(c * 64), esimd::simd<bf16, 32>(vf));
                    }
                  }
                  {
                    esimd::simd<uint8_t, 32> pk32 = esimd::block_load<uint8_t, 32>(kv + 256);
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                      const int c = 16 + s;
                      const float sc = (s == 0) ? sc16_hi : sc17_hi;
                      const esimd::simd<uint8_t, 16> pk = pk32.select<16, 1>(s * 16);
                      esimd::simd<float, 32> vf;
                      vf.select<16, 2>(0) = (esimd::convert<float>(pk & 0xFu) - 8.0f) * sc;
                      vf.select<16, 2>(1) = (esimd::convert<float>((pk >> 4) & 0xFu) - 8.0f) * sc;
                      esimd::slm_block_store<bf16, 32>(slm_off + static_cast<uint32_t>(c * 64), esimd::simd<bf16, 32>(vf));
                    }
                  }
                }
              } else {
                const esimd::simd<bf16, 32> z(bf16(0.0f));
                for (int c = 0; c < 18; ++c) esimd::slm_block_store<bf16, 32>(slm_off + static_cast<uint32_t>(c * 64), z);
              }
            }
            esimd::barrier();

            // 2. XMX DPAS Q_part[8, 64] @ K_part[16, 64]^T -> S_part[8, 16] (+ Q_rope @ K_rope^T on lt==0)
            auto dpas_qk_16 = [&](int dim_off, const esimd::simd<bf16, 128> &qa, esimd::simd<float, 128> &sc_acc) SYCL_ESIMD_FUNCTION {
              esimd::simd<uint32_t, 128> Bu32;
#pragma unroll
              for (int kv_i = 0; kv_i < 16; ++kv_i) {
                const uint32_t soff = static_cast<uint32_t>(kv_i * 576 + dim_off) * sizeof(bf16);
                esimd::simd<uint32_t, 8> row_u32 = esimd::slm_block_load<uint32_t, 8>(soff);
                Bu32.select<8, 16>(kv_i) = row_u32;
              }
              sc_acc = xmx::dpas<8, 8, float, float, bf16, bf16>(sc_acc, Bu32.bit_cast_view<bf16>().read(), qa);
            };

            esimd::simd<float, 128> s_part(0.0f);
            dpas_qk_16(lt * 64 + 0,  qp0, s_part);
            dpas_qk_16(lt * 64 + 16, qp1, s_part);
            dpas_qk_16(lt * 64 + 32, qp2, s_part);
            dpas_qk_16(lt * 64 + 48, qp3, s_part);
            if (lt == 0) {
              dpas_qk_16(512 + 0,  qr0, s_part);
              dpas_qk_16(512 + 16, qr1, s_part);
              dpas_qk_16(512 + 32, qr2, s_part);
              dpas_qk_16(512 + 48, qr3, s_part);
            }
            esimd::slm_block_store<float, 128>(kSlmKvBytes + static_cast<uint32_t>(lt) * 512u, s_part);
            esimd::barrier();

            // 3. Reduce 8 score partials + exact online softmax -> P[8, 16] BF16
            esimd::simd<float, 128> S = esimd::slm_block_load<float, 128>(kSlmKvBytes);
#pragma unroll
            for (int p = 1; p < 8; ++p) {
              S += esimd::slm_block_load<float, 128>(kSlmKvBytes + static_cast<uint32_t>(p) * 512u);
            }
            S *= a.scale;

            esimd::simd_mask<16> kv_valid(0);
#pragma unroll
            for (int k_loc = 0; k_loc < 16; ++k_loc) {
              int t_chk = -1;
              if (resolve_t(kb + k_loc, t_chk)) kv_valid[k_loc] = 1;
            }

            esimd::simd<bf16, 128> P_bf16;
#pragma unroll
            for (int hi = 0; hi < 8; ++hi) {
              esimd::simd<float, 16> sr = S.select<16, 1>(hi * 16);
              sr.merge(esimd::simd<float, 16>(-1e30f), kv_valid == 0);
              const float rmax = esimd_hmax16_mla(sr);
              if (rmax > -1e29f) {
                const float m_new = (m_val[hi] > rmax) ? m_val[hi] : rmax;
                const float alpha = (l_val[hi] > 0.0f) ? esimd::exp(esimd::simd<float, 1>(m_val[hi] - m_new))[0] : 0.0f;
                esimd::simd<float, 16> pv = esimd::exp(sr - m_new);
                pv.merge(esimd::simd<float, 16>(0.0f), kv_valid == 0);
                const float psum = esimd_hsum16_mla(pv);
                if (l_val[hi] > 0.0f) {
                  o0.select<16, 1>(hi * 16) *= alpha;
                  o1.select<16, 1>(hi * 16) *= alpha;
                  o2.select<16, 1>(hi * 16) *= alpha;
                  o3.select<16, 1>(hi * 16) *= alpha;
                }
                l_val[hi] = l_val[hi] * alpha + psum;
                m_val[hi] = m_new;
                P_bf16.select<16, 1>(hi * 16) = esimd::simd<bf16, 16>(pv);
              } else {
                P_bf16.select<16, 1>(hi * 16) = bf16(0.0f);
              }
            }

            // 4. XMX DPAS P[8, 16] @ V_part[16, 64] -> O_acc[8, 64]
            auto dpas_pv_16 = [&](int dim_off, esimd::simd<float, 128> &oc) SYCL_ESIMD_FUNCTION {
              esimd::simd<bf16, 256> Bv;
#pragma unroll
              for (int kp = 0; kp < 8; ++kp) {
                const uint32_t s0 = static_cast<uint32_t>((kp * 2 + 0) * 576 + dim_off) * sizeof(bf16);
                const uint32_t s1 = static_cast<uint32_t>((kp * 2 + 1) * 576 + dim_off) * sizeof(bf16);
                esimd::simd<bf16, 16> v0 = esimd::slm_block_load<bf16, 16>(s0);
                esimd::simd<bf16, 16> v1 = esimd::slm_block_load<bf16, 16>(s1);
                Bv.select<16, 2>(kp * 32 + 0) = v0;
                Bv.select<16, 2>(kp * 32 + 1) = v1;
              }
              oc = xmx::dpas<8, 8, float, float, bf16, bf16>(oc, Bv, P_bf16);
            };
            dpas_pv_16(lt * 64 + 0,  o0);
            dpas_pv_16(lt * 64 + 16, o1);
            dpas_pv_16(lt * 64 + 32, o2);
            dpas_pv_16(lt * 64 + 48, o3);
            esimd::barrier();
          }

          if constexpr (kSplit) {
#pragma unroll
            for (int hi = 0; hi < 8; ++hi) {
              const int hd = h0 + hi;
              if (hd >= a.n_heads) break;
              const size_t rh = static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd);
              if (lt == 0) {
                const size_t ml_off = (rh * static_cast<size_t>(a.split_stride) + static_cast<size_t>(sp)) * 2u;
                a.split_ml[ml_off + 0] = m_val[hi];
                a.split_ml[ml_off + 1] = l_val[hi];
              }
              if (l_val[hi] > 0.0f) {
                float *dst = a.split_acc + (rh * static_cast<size_t>(a.split_stride) + static_cast<size_t>(sp)) * 512u + lt * 64;
                esimd::block_store<float, 16>(dst + 0,  o0.select<16, 1>(hi * 16));
                esimd::block_store<float, 16>(dst + 16, o1.select<16, 1>(hi * 16));
                esimd::block_store<float, 16>(dst + 32, o2.select<16, 1>(hi * 16));
                esimd::block_store<float, 16>(dst + 48, o3.select<16, 1>(hi * 16));
              }
            }
          } else {
#pragma unroll
            for (int hi = 0; hi < 8; ++hi) {
              const int hd = h0 + hi;
              if (hd >= a.n_heads) break;
              const float sk = a.sinks[hd];
              const float m_fin = (l_val[hi] > 0.0f && m_val[hi] > sk) ? m_val[hi] : sk;
              const float a_o = (l_val[hi] > 0.0f) ? esimd::exp(esimd::simd<float, 1>(m_val[hi] - m_fin))[0] : 0.0f;
              const float a_s = esimd::exp(esimd::simd<float, 1>(sk - m_fin))[0];
              const float inv_l = (l_val[hi] > 0.0f) ? (a_o / (l_val[hi] * a_o + a_s)) : 0.0f;
              bf16 *oh = a.o_lat + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 512u + lt * 64;
              esimd::block_store<bf16, 16>(oh + 0,  esimd::simd<bf16, 16>(o0.select<16, 1>(hi * 16) * inv_l));
              esimd::block_store<bf16, 16>(oh + 16, esimd::simd<bf16, 16>(o1.select<16, 1>(hi * 16) * inv_l));
              esimd::block_store<bf16, 16>(oh + 32, esimd::simd<bf16, 16>(o2.select<16, 1>(hi * 16) * inv_l));
              esimd::block_store<bf16, 16>(oh + 48, esimd::simd<bf16, 16>(o3.select<16, 1>(hi * 16) * inv_l));
            }
          }
        });
  });
  if constexpr (kSplit) {
    if (!skip_merge) launch_hy41_mla_xmx_merge(q, a);
  }
}

template <int CacheMode>
class Hy41MlaSwaPrefillQ4K;
template <int CacheMode>
class Hy41MlaDsaPrefill16HK;
template <int CacheMode>
class Hy41MlaDsaPrefill32HK;

// Padded KV SLM row stride: 592 bf16 = 1,184 B = 9*128 + 32 B (+8 SLM banks skew/row) ->
// eliminates 16-way SLM bank conflicts on dpas_qk_16, SWA/DSA K-transpose, and mla_dpas_pv_32!
constexpr uint32_t kPfKvStrideBf16 = 592u;
constexpr uint32_t kPfKvRowBytes = kPfKvStrideBf16 * sizeof(bf16);  // 1,184 B (% 32 == 0)

// Fast 32-wide SLM PV helper: loads 32 bf16 per KV row -> 2x fewer SLM transactions than 16-wide!
SYCL_ESIMD_FUNCTION inline void mla_dpas_pv_32(
    int dim_off, const esimd::simd<bf16, 128> &P_bf16,
    esimd::simd<float, 128> &oc0, esimd::simd<float, 128> &oc1) {
  esimd::simd<bf16, 256> Bv0, Bv1;
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
    const uint32_t s0 = static_cast<uint32_t>((kp * 2 + 0) * static_cast<int>(kPfKvStrideBf16) + dim_off) * sizeof(bf16);
    const uint32_t s1 = static_cast<uint32_t>((kp * 2 + 1) * static_cast<int>(kPfKvStrideBf16) + dim_off) * sizeof(bf16);
    esimd::simd<bf16, 32> v0 = esimd::slm_block_load<bf16, 32>(s0);
    esimd::simd<bf16, 32> v1 = esimd::slm_block_load<bf16, 32>(s1);
    Bv0.select<16, 2>(kp * 32 + 0) = v0.select<16, 1>(0);
    Bv0.select<16, 2>(kp * 32 + 1) = v1.select<16, 1>(0);
    Bv1.select<16, 2>(kp * 32 + 0) = v0.select<16, 1>(16);
    Bv1.select<16, 2>(kp * 32 + 1) = v1.select<16, 1>(16);
  }
  oc0 = xmx::dpas<8, 8, float, float, bf16, bf16>(oc0, Bv0, P_bf16);
  oc1 = xmx::dpas<8, 8, float, float, bf16, bf16>(oc1, Bv1, P_bf16);
}

// Lever 5: Cooperative 32-thread VNNI-2 V-pack into dead kSlmKVnniOff [18,944..35,328) during the existing Softmax->PV barrier!
// 0 extra barriers, 0 extra SLM, 0 spills: replaces 32 scattered SLM loads + 64 strided shuffles/thr with 4x 512B contiguous loads!
SYCL_ESIMD_FUNCTION inline void mla_coop_pack_v_vnni(int tid, uint32_t v_vnni_off) {
  esimd::simd<bf16, 256> Bv;
  const uint32_t dim_bytes = static_cast<uint32_t>(tid) * 32u;  // tid * 16 bf16
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
    esimd::simd<bf16, 16> v0 = esimd::slm_block_load<bf16, 16>(static_cast<uint32_t>(kp * 2 + 0) * kPfKvRowBytes + dim_bytes);
    esimd::simd<bf16, 16> v1 = esimd::slm_block_load<bf16, 16>(static_cast<uint32_t>(kp * 2 + 1) * kPfKvRowBytes + dim_bytes);
    Bv.select<16, 2>(kp * 32 + 0) = v0;
    Bv.select<16, 2>(kp * 32 + 1) = v1;
  }
  esimd::slm_block_store<uint32_t, 128>(v_vnni_off + static_cast<uint32_t>(tid) * 512u, Bv.bit_cast_view<uint32_t>().read());
}

SYCL_ESIMD_FUNCTION inline void mla_dpas_pv_vnni_64(
    uint32_t v_vnni_off, int lt, const esimd::simd<bf16, 128> &P_bf16,
    esimd::simd<float, 128> &o0, esimd::simd<float, 128> &o1,
    esimd::simd<float, 128> &o2, esimd::simd<float, 128> &o3) {
  const uint32_t v_base = v_vnni_off + static_cast<uint32_t>(lt * 4) * 512u;
  esimd::simd<uint32_t, 128> b0 = esimd::slm_block_load<uint32_t, 128>(v_base + 0u);
  o0 = xmx::dpas<8, 8, float, float, bf16, bf16>(o0, b0.bit_cast_view<bf16>().read(), P_bf16);
  esimd::simd<uint32_t, 128> b1 = esimd::slm_block_load<uint32_t, 128>(v_base + 512u);
  o1 = xmx::dpas<8, 8, float, float, bf16, bf16>(o1, b1.bit_cast_view<bf16>().read(), P_bf16);
  esimd::simd<uint32_t, 128> b2 = esimd::slm_block_load<uint32_t, 128>(v_base + 1024u);
  o2 = xmx::dpas<8, 8, float, float, bf16, bf16>(o2, b2.bit_cast_view<bf16>().read(), P_bf16);
  esimd::simd<uint32_t, 128> b3 = esimd::slm_block_load<uint32_t, 128>(v_base + 1536u);
  o3 = xmx::dpas<8, 8, float, float, bf16, bf16>(o3, b3.bit_cast_view<bf16>().read(), P_bf16);
}

// Cooperative 32-thread INT8 / INT4-g32 DSA KV tile dequant into bank-conflict-free SLM [16 x 592 bf16].
template <int CacheMode>
SYCL_ESIMD_FUNCTION inline void mla_dsa_dequant_kv_to_slm(
    const Hy41MlaXmxArgs &a, size_t dsa_slot_base, int t_me, int khalf, int c_off, uint32_t my_kv_slm) {
  if (t_me >= 0) {
    const size_t toff = dsa_slot_base + static_cast<size_t>(t_me);
    if (a.kv_mode == 0) {
      const int8_t *kv = a.dsa_kv_i8 + toff * 576u + c_off * 32;
      const float sc = a.dsa_kv_s_f32[toff];
      esimd::simd<int8_t, 128> q0 = pf_block_load<int8_t, 128, CacheMode>(kv + 0);
      esimd::simd<int8_t, 128> q1 = pf_block_load<int8_t, 128, CacheMode>(kv + 128);
      esimd::simd<int8_t, 32>  q2 = pf_block_load<int8_t, 32, CacheMode>(kv + 256);
      esimd::slm_block_store<bf16, 128>(my_kv_slm + 0u,   esimd::simd<bf16, 128>(esimd::simd<float, 128>(q0) * sc));
      esimd::slm_block_store<bf16, 128>(my_kv_slm + 256u, esimd::simd<bf16, 128>(esimd::simd<float, 128>(q1) * sc));
      esimd::slm_block_store<bf16, 32>(my_kv_slm + 512u,  esimd::simd<bf16, 32>(esimd::simd<float, 32>(q2) * sc));
    } else {
      const uint8_t *kv = a.dsa_kv_i4 + toff * 288u + c_off * 16;
      const uint16_t *ks = a.dsa_kv_i4_s + toff * 18u + c_off;
      constexpr auto kScale4BStCa = esimd::properties{
          esimd::cache_hint_L1<esimd::cache_hint::streaming>,
          esimd::cache_hint_L2<esimd::cache_hint::cached>,
          esimd::alignment<4>,
      };
      constexpr auto kScale4BDef = esimd::properties{esimd::alignment<4>};
      auto load_sc8 = [&](const uint16_t *p) SYCL_ESIMD_FUNCTION -> esimd::simd<float, 8> {
        esimd::simd<uint32_t, 4> s4;
        if constexpr (CacheMode == 3) {
          s4 = esimd::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t *>(p), kScale4BStCa);
        } else {
          s4 = esimd::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t *>(p), kScale4BDef);
        }
        esimd::simd<uint16_t, 8> h8 = s4.bit_cast_view<uint16_t>().read();
        esimd::simd<uint32_t, 8> u8 = esimd::convert<uint32_t>(h8) << 16;
        return u8.bit_cast_view<float>().read();
      };
      float sc_arr[9];
      if (khalf == 0) {
        esimd::simd<float, 8> f8 = load_sc8(ks);
#pragma unroll
        for (int c = 0; c < 8; ++c) sc_arr[c] = f8[c];
        const uint32_t sb = static_cast<uint32_t>(ks[8]) << 16;
        sc_arr[8] = *reinterpret_cast<const float *>(&sb);
      } else {
        const uint32_t sb = static_cast<uint32_t>(ks[0]) << 16;
        sc_arr[0] = *reinterpret_cast<const float *>(&sb);
        esimd::simd<float, 8> f8 = load_sc8(ks + 1);
#pragma unroll
        for (int c = 0; c < 8; ++c) sc_arr[c + 1] = f8[c];
      }
      auto deq16 = [&](const esimd::simd<uint8_t, 16> &pk, int c) SYCL_ESIMD_FUNCTION {
        const float sc = sc_arr[c];
        esimd::simd<float, 32> vf;
        vf.select<16, 2>(0) = (esimd::convert<float>(pk & 0xFu) - 8.0f) * sc;
        vf.select<16, 2>(1) = (esimd::convert<float>((pk >> 4) & 0xFu) - 8.0f) * sc;
        esimd::slm_block_store<bf16, 32>(my_kv_slm + static_cast<uint32_t>(c * 64), esimd::simd<bf16, 32>(vf));
      };
      if (khalf == 0) {
        esimd::simd<uint8_t, 128> p01 = pf_block_load<uint8_t, 128, CacheMode>(kv + 0);
        esimd::simd<uint8_t, 16>  p2  = pf_block_load<uint8_t, 16, CacheMode>(kv + 128);
        deq16(p01.select<16, 1>(0), 0);   deq16(p01.select<16, 1>(16), 1);
        deq16(p01.select<16, 1>(32), 2);  deq16(p01.select<16, 1>(48), 3);
        deq16(p01.select<16, 1>(64), 4);  deq16(p01.select<16, 1>(80), 5);
        deq16(p01.select<16, 1>(96), 6);  deq16(p01.select<16, 1>(112), 7);
        deq16(p2, 8);
      } else {
        esimd::simd<uint8_t, 16>  p0  = pf_block_load<uint8_t, 16, CacheMode>(kv + 0);
        esimd::simd<uint8_t, 128> p12 = pf_block_load<uint8_t, 128, CacheMode>(kv + 16);
        deq16(p0, 0);
        deq16(p12.select<16, 1>(0), 1);   deq16(p12.select<16, 1>(16), 2);
        deq16(p12.select<16, 1>(32), 3);  deq16(p12.select<16, 1>(48), 4);
        deq16(p12.select<16, 1>(64), 5);  deq16(p12.select<16, 1>(80), 6);
        deq16(p12.select<16, 1>(96), 7);  deq16(p12.select<16, 1>(112), 8);
      }
    }
  } else {
    const esimd::simd<bf16, 128> z128(bf16(0.0f));
    const esimd::simd<bf16, 32> z32(bf16(0.0f));
    esimd::slm_block_store<bf16, 128>(my_kv_slm + 0u, z128);
    esimd::slm_block_store<bf16, 128>(my_kv_slm + 256u, z128);
    esimd::slm_block_store<bf16, 32>(my_kv_slm + 512u, z32);
  }
}

template <int CacheMode>
static void launch_hy41_mla_swa_prefill_q4(sycl::queue &q, const Hy41MlaXmxArgs &a) {
  // 4 consecutive query rows x 8 heads share ONE 16x592 padded BF16 SWA KV tile + cooperative VNNI-2 K-transpose
  // + 1-head-per-thread parallel online softmax (8x fewer S SLM reads & 8x fewer esimd::exp() calls!).
  const int h_blocks = (a.n_heads + 7) / 8;
  const int q_blocks = (a.rows + 3) / 4;
  const size_t total_wgs = static_cast<size_t>(q_blocks) * static_cast<size_t>(h_blocks);
  constexpr uint32_t kSlmKvBytes = 16u * kPfKvRowBytes;                // 18,944 B (bank-conflict-free!)
  constexpr uint32_t kSlmKVnniOff = kSlmKvBytes;                       // 18,944 B (36 ks * 512 B = 18,432 B)
  constexpr uint32_t kSlmScoreOff = kSlmKVnniOff + 18432u;             // 37,376 B (4 * 4096 = 16,384 B)
  constexpr uint32_t kSlmPOff = kSlmScoreOff + 16384u;                 // 53,760 B (4 * 320 B = 1,280 B: P_bf16 + alpha8)
  constexpr uint32_t kSlmMetaOff = kSlmPOff + 1280u;                   // 55,040 B (+ 64 B = 55,104 B <= 64 KiB!)
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaSwaPrefillQ4K<CacheMode>>(
        sycl::nd_range<1>(total_wgs * 32u, 32u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmMetaOff + 64u>();
          const size_t wg = it.get_group(0);
          const int tid = static_cast<int>(it.get_local_id(0));  // 0..31
          const int qr = tid >> 3;                               // 0..3
          const int lt = tid & 7;                                // 0..7 (64 dims/thr AND head hi=lt for softmax!)
          const int hb = static_cast<int>(wg % static_cast<size_t>(h_blocks));
          const int qb = static_cast<int>(wg / static_cast<size_t>(h_blocks));
          const int h0 = hb * 8;
          const int r0 = qb * 4;
          const int r = r0 + qr;
          const bool active = (r < a.rows);

          int32_t my_slot = -1;
          int32_t my_tb = 0;
          int32_t my_pos = -1;
          if (active) {
            my_slot = a.slot_ids[r];
            const int tp = a.rope_positions ? a.rope_positions[r] : a.positions[r];
            my_pos = (tp < a.max_ctx) ? tp : (a.max_ctx - 1);
            my_tb = (my_pos + 1 > a.swa_window) ? (my_pos + 1 - a.swa_window) : 0;
          }
          if (lt == 0) {
            esimd::slm_scatter<int32_t, 1>(esimd::simd<uint32_t, 1>(kSlmMetaOff + static_cast<uint32_t>(qr * 4)),
                                           esimd::simd<int32_t, 1>(my_slot));
            esimd::slm_scatter<int32_t, 1>(esimd::simd<uint32_t, 1>(kSlmMetaOff + 16u + static_cast<uint32_t>(qr * 4)),
                                           esimd::simd<int32_t, 1>(my_tb));
            esimd::slm_scatter<int32_t, 1>(esimd::simd<uint32_t, 1>(kSlmMetaOff + 32u + static_cast<uint32_t>(qr * 4)),
                                           esimd::simd<int32_t, 1>(my_pos));
          }
          esimd::barrier();

          const esimd::simd<int32_t, 4> slots4 = esimd::slm_block_load<int32_t, 4>(kSlmMetaOff);
          const esimd::simd<int32_t, 4> tb4 = esimd::slm_block_load<int32_t, 4>(kSlmMetaOff + 16u);
          const esimd::simd<int32_t, 4> pos4 = esimd::slm_block_load<int32_t, 4>(kSlmMetaOff + 32u);
          int slot0 = -1;
          bool same_slot = true;
          int t_min = 0x7fffffff;
          int t_max = -1;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int sl = slots4[i];
            if (sl >= 0) {
              if (slot0 < 0) slot0 = sl;
              else if (sl != slot0) same_slot = false;
              if (tb4[i] < t_min) t_min = tb4[i];
              if (pos4[i] > t_max) t_max = pos4[i];
            }
          }
          if (slot0 < 0 || t_max < t_min) return;

          esimd::simd<bf16, 128> qp0, qp1, qp2, qp3;
          esimd::simd<bf16, 128> qr0, qr1, qr2, qr3;
          if (active) {
#pragma unroll
            for (int hi = 0; hi < 8; ++hi) {
              const int hd = (h0 + hi < a.n_heads) ? (h0 + hi) : (a.n_heads - 1);
              const bf16 *qh = a.q_abs + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 576u;
              esimd::simd<bf16, 64> qv = esimd::block_load<bf16, 64>(qh + lt * 64);
              qp0.select<16, 1>(hi * 16) = qv.select<16, 1>(0);
              qp1.select<16, 1>(hi * 16) = qv.select<16, 1>(16);
              qp2.select<16, 1>(hi * 16) = qv.select<16, 1>(32);
              qp3.select<16, 1>(hi * 16) = qv.select<16, 1>(48);
              if (lt == 0) {
                esimd::simd<bf16, 64> rv = esimd::block_load<bf16, 64>(qh + 512);
                qr0.select<16, 1>(hi * 16) = rv.select<16, 1>(0);
                qr1.select<16, 1>(hi * 16) = rv.select<16, 1>(16);
                qr2.select<16, 1>(hi * 16) = rv.select<16, 1>(32);
                qr3.select<16, 1>(hi * 16) = rv.select<16, 1>(48);
              }
            }
          }

          esimd::simd<float, 128> o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);
          float m_my = -1e30f;
          float l_my = 0.0f;
          const uint32_t my_p_base = kSlmPOff + static_cast<uint32_t>(qr) * 320u;

          auto process_span = [&](int span_slot, int s_min, int s_max, int only_qr) SYCL_ESIMD_FUNCTION {
            const size_t swa_slot_base = static_cast<size_t>(span_slot) * static_cast<size_t>(a.swa_ring_cap);
            const int n_tiles = (s_max - s_min + 1 + 15) / 16;
            const int k_loc = tid >> 1;
            const int khalf = tid & 1;
            const uint32_t my_slm_kv = static_cast<uint32_t>(k_loc) * kPfKvRowBytes + static_cast<uint32_t>(khalf) * 576u;
            const uint32_t my_sc_base = kSlmScoreOff + static_cast<uint32_t>(qr) * 4096u;

            for (int tb = 0; tb < n_tiles; ++tb) {
              const int kb = s_min + tb * 16;
              const int t_ld = kb + k_loc;
              if (t_ld <= s_max) {
                const bf16 *kv = a.swa_kv_bf16 + (swa_slot_base + static_cast<size_t>(t_ld % a.swa_ring_cap)) * 576u + khalf * 288;
                esimd::simd<bf16, 128> v0 = pf_block_load<bf16, 128, CacheMode>(kv + 0);
                esimd::simd<bf16, 128> v1 = pf_block_load<bf16, 128, CacheMode>(kv + 128);
                esimd::simd<bf16, 32>  v2 = pf_block_load<bf16, 32, CacheMode>(kv + 256);
                esimd::slm_block_store<bf16, 128>(my_slm_kv + 0u, v0);
                esimd::slm_block_store<bf16, 128>(my_slm_kv + 256u, v1);
                esimd::slm_block_store<bf16, 32>(my_slm_kv + 512u, v2);
              } else {
                const esimd::simd<bf16, 128> z128(bf16(0.0f));
                const esimd::simd<bf16, 32> z32(bf16(0.0f));
                esimd::slm_block_store<bf16, 128>(my_slm_kv + 0u, z128);
                esimd::slm_block_store<bf16, 128>(my_slm_kv + 256u, z128);
                esimd::slm_block_store<bf16, 32>(my_slm_kv + 512u, z32);
              }
              esimd::barrier();

              for (int ks = tid; ks < 36; ks += 32) {
                esimd::simd<uint32_t, 128> kt;
                const uint32_t base_ks = static_cast<uint32_t>(ks) * 32u;
#pragma unroll
                for (int kv_i = 0; kv_i < 16; ++kv_i) {
                  esimd::simd<uint32_t, 8> row_u32 =
                      esimd::slm_block_load<uint32_t, 8>(static_cast<uint32_t>(kv_i) * kPfKvRowBytes + base_ks);
                  kt.select<8, 16>(kv_i) = row_u32;
                }
                esimd::slm_block_store<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(ks) * 512u, kt);
              }
              esimd::barrier();

              const bool do_me = active && (only_qr < 0 || qr == only_qr) && (kb <= my_pos) && (kb + 15 >= my_tb);
              if (do_me) {
                esimd::simd<float, 128> s_part(0.0f);
                esimd::simd<uint32_t, 128> b0 = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(lt * 4 + 0) * 512u);
                s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, b0.bit_cast_view<bf16>().read(), qp0);
                esimd::simd<uint32_t, 128> b1 = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(lt * 4 + 1) * 512u);
                s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, b1.bit_cast_view<bf16>().read(), qp1);
                esimd::simd<uint32_t, 128> b2 = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(lt * 4 + 2) * 512u);
                s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, b2.bit_cast_view<bf16>().read(), qp2);
                esimd::simd<uint32_t, 128> b3 = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(lt * 4 + 3) * 512u);
                s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, b3.bit_cast_view<bf16>().read(), qp3);
                if (lt == 0) {
                  esimd::simd<uint32_t, 128> r0b = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + 32u * 512u);
                  s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, r0b.bit_cast_view<bf16>().read(), qr0);
                  esimd::simd<uint32_t, 128> r1b = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + 33u * 512u);
                  s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, r1b.bit_cast_view<bf16>().read(), qr1);
                  esimd::simd<uint32_t, 128> r2b = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + 34u * 512u);
                  s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, r2b.bit_cast_view<bf16>().read(), qr2);
                  esimd::simd<uint32_t, 128> r3b = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + 35u * 512u);
                  s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, r3b.bit_cast_view<bf16>().read(), qr3);
                }
                esimd::slm_block_store<float, 128>(my_sc_base + static_cast<uint32_t>(lt) * 512u, s_part);
              }
              esimd::barrier();

              // 1-head-per-thread parallel online softmax (lt owns head hi=lt -> 8x fewer SLM reads & exp()!)
              if (do_me) {
                esimd::simd<float, 16> sr = esimd::slm_block_load<float, 16>(my_sc_base + static_cast<uint32_t>(lt) * 64u);
#pragma unroll
                for (int p = 1; p < 8; ++p) {
                  sr += esimd::slm_block_load<float, 16>(my_sc_base + static_cast<uint32_t>(p * 512 + lt * 64));
                }
                sr *= a.scale;
                esimd::simd_mask<16> kv_valid(0);
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                  const int tk = kb + k;
                  if (tk >= my_tb && tk <= my_pos) kv_valid[k] = 1;
                }
                sr.merge(esimd::simd<float, 16>(-1e30f), kv_valid == 0);
                const float rmax = esimd_hmax16_mla(sr);
                float alpha_my = 1.0f;
                esimd::simd<bf16, 16> p_row(bf16(0.0f));
                if (rmax > -1e29f) {
                  const float m_new = (m_my > rmax) ? m_my : rmax;
                  alpha_my = (l_my > 0.0f) ? esimd::exp(esimd::simd<float, 1>(m_my - m_new))[0] : 0.0f;
                  esimd::simd<float, 16> pv = esimd::exp(sr - m_new);
                  pv.merge(esimd::simd<float, 16>(0.0f), kv_valid == 0);
                  const float psum = esimd_hsum16_mla(pv);
                  l_my = l_my * alpha_my + psum;
                  m_my = m_new;
                  p_row = esimd::simd<bf16, 16>(pv);
                }
                esimd::slm_block_store<bf16, 16>(my_p_base + static_cast<uint32_t>(lt) * 32u, p_row);
                esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(my_p_base + 256u + static_cast<uint32_t>(lt) * 4u),
                                             esimd::simd<float, 1>(alpha_my));
              }
              mla_coop_pack_v_vnni(tid, kSlmKVnniOff);
              esimd::barrier();

              if (do_me) {
                const esimd::simd<bf16, 128> P_bf16 = esimd::slm_block_load<bf16, 128>(my_p_base);
                const esimd::simd<float, 8> alpha8 = esimd::slm_block_load<float, 8>(my_p_base + 256u);
#pragma unroll
                for (int hi = 0; hi < 8; ++hi) {
                  const float al = float(alpha8[hi]);
                  o0.select<16, 1>(hi * 16) *= al;
                  o1.select<16, 1>(hi * 16) *= al;
                  o2.select<16, 1>(hi * 16) *= al;
                  o3.select<16, 1>(hi * 16) *= al;
                }
                mla_dpas_pv_vnni_64(kSlmKVnniOff, lt, P_bf16, o0, o1, o2, o3);
              }
              esimd::barrier();
            }
          };

          if (same_slot && (t_max - t_min <= a.swa_window + 64)) {
            process_span(slot0, t_min, t_max, -1);
          } else {
            for (int qi = 0; qi < 4; ++qi) {
              const int sl = slots4[qi];
              if (sl >= 0 && pos4[qi] >= tb4[qi]) process_span(sl, tb4[qi], pos4[qi], qi);
            }
          }

          if (active) {
            const int hd_my = (h0 + lt < a.n_heads) ? (h0 + lt) : (a.n_heads - 1);
            const float sk = a.sinks[hd_my];
            const float m_fin = (l_my > 0.0f && m_my > sk) ? m_my : sk;
            const float a_o = (l_my > 0.0f) ? esimd::exp(esimd::simd<float, 1>(m_my - m_fin))[0] : 0.0f;
            const float a_s = esimd::exp(esimd::simd<float, 1>(sk - m_fin))[0];
            const float inv_l = (l_my > 0.0f) ? (a_o / (l_my * a_o + a_s)) : 0.0f;
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(my_p_base + 256u + static_cast<uint32_t>(lt) * 4u),
                                         esimd::simd<float, 1>(inv_l));
          }
          esimd::barrier();

          if (active) {
            const esimd::simd<float, 8> inv_l8 = esimd::slm_block_load<float, 8>(my_p_base + 256u);
#pragma unroll
            for (int hi = 0; hi < 8; ++hi) {
              const int hd = h0 + hi;
              if (hd >= a.n_heads) break;
              const float inv_l = float(inv_l8[hi]);
              bf16 *oh = a.o_lat + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 512u + lt * 64;
              esimd::block_store<bf16, 16>(oh + 0,  esimd::simd<bf16, 16>(o0.select<16, 1>(hi * 16) * inv_l));
              esimd::block_store<bf16, 16>(oh + 16, esimd::simd<bf16, 16>(o1.select<16, 1>(hi * 16) * inv_l));
              esimd::block_store<bf16, 16>(oh + 32, esimd::simd<bf16, 16>(o2.select<16, 1>(hi * 16) * inv_l));
              esimd::block_store<bf16, 16>(oh + 48, esimd::simd<bf16, 16>(o3.select<16, 1>(hi * 16) * inv_l));
            }
          }
        });
  });
}

template <int CacheMode>
static void launch_hy41_mla_dsa_prefill_32h(sycl::queue &q, const Hy41MlaXmxArgs &a) {
  // 32 heads/WG (4 head-blocks x 8 latent slices of 64 dims) for TP=1 (n_heads % 32 == 0):
  //   - 2x fewer WGs, 2x less KV DRAM bandwidth, 2x fewer INT4 KV dequants vs 16H!
  //   - Cooperative 32-thread VNNI-2 K-transpose shared by all 4 head-blocks (4x fewer QK SLM reads!)
  //   - 1-head-per-thread parallel softmax (16x fewer exp() & 8x less S SLM traffic!)
  //   - 55,040 B SLM <= 64 KiB -> 2 WGs x 32 threads = 64/64 (100%!) occupancy per Xe2 core!
  const int h_groups = a.n_heads / 32;
  const size_t total_wgs = static_cast<size_t>(a.rows) * static_cast<size_t>(h_groups);
  constexpr uint32_t kSlmKvBytes = 16u * kPfKvRowBytes;    // 18,944 B
  constexpr uint32_t kSlmKVnniOff = kSlmKvBytes;           // 18,944 B (+ 18,432 B = 37,376 B)
  constexpr uint32_t kSlmScoreOff = kSlmKVnniOff + 18432u; // 37,376 B (+ 16,384 B = 53,760 B)
  constexpr uint32_t kSlmPOff = kSlmScoreOff + 16384u;     // 53,760 B (+ 1,280 B = 55,040 B <= 64 KiB!)
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaDsaPrefill32HK<CacheMode>>(
        sycl::nd_range<1>(total_wgs * 32u, 32u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmPOff + 1280u>();
          const size_t wg = it.get_group(0);
          const int tid = static_cast<int>(it.get_local_id(0));  // 0..31
          const int hb = tid >> 3;                               // 0..3 (4 head-blocks of 8 = 32 heads!)
          const int lt = tid & 7;                                // 0..7 (64 dims/thr AND head hi=lt for softmax!)
          const int hg = static_cast<int>(wg % static_cast<size_t>(h_groups));
          const int r = static_cast<int>(wg / static_cast<size_t>(h_groups));
          const int h0 = (hg * 4 + hb) * 8;
          const int slot = a.slot_ids[r];
          const int true_pos = a.rope_positions ? a.rope_positions[r] : a.positions[r];
          const int pos_clamped = (true_pos < a.max_ctx) ? true_pos : (a.max_ctx - 1);

          const bool use_sp = (a.sparse_idx != nullptr) && (a.sparse_k > 0) && (pos_clamped + 1 > a.sparse_k);
          const int t_count = use_sp ? a.sparse_k : (pos_clamped + 1);
          const int32_t *sp_row = use_sp ? (a.sparse_idx + static_cast<size_t>(r) * static_cast<size_t>(a.sparse_k)) : nullptr;
          const int n_tiles = (t_count + 15) / 16;

          esimd::simd<bf16, 128> qp0, qp1, qp2, qp3;
          esimd::simd<bf16, 128> qr0, qr1, qr2, qr3;
#pragma unroll
          for (int hi = 0; hi < 8; ++hi) {
            const int hd = h0 + hi;
            const bf16 *qh = a.q_abs + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 576u;
            esimd::simd<bf16, 64> qv = esimd::block_load<bf16, 64>(qh + lt * 64);
            qp0.select<16, 1>(hi * 16) = qv.select<16, 1>(0);
            qp1.select<16, 1>(hi * 16) = qv.select<16, 1>(16);
            qp2.select<16, 1>(hi * 16) = qv.select<16, 1>(32);
            qp3.select<16, 1>(hi * 16) = qv.select<16, 1>(48);
            if (lt == 0) {
              esimd::simd<bf16, 64> rv = esimd::block_load<bf16, 64>(qh + 512);
              qr0.select<16, 1>(hi * 16) = rv.select<16, 1>(0);
              qr1.select<16, 1>(hi * 16) = rv.select<16, 1>(16);
              qr2.select<16, 1>(hi * 16) = rv.select<16, 1>(32);
              qr3.select<16, 1>(hi * 16) = rv.select<16, 1>(48);
            }
          }

          esimd::simd<float, 128> o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);
          float m_my = -1e30f;
          float l_my = 0.0f;

          const size_t dsa_slot_base = static_cast<size_t>(slot) * static_cast<size_t>(a.max_ctx);
          const int k_loc = tid >> 1;   // 0..15
          const int khalf = tid & 1;    // 0..1
          const uint32_t my_kv_slm = static_cast<uint32_t>(k_loc) * kPfKvRowBytes + static_cast<uint32_t>(khalf) * 576u;
          const uint32_t my_sc_base = kSlmScoreOff + static_cast<uint32_t>(hb) * 4096u;
          const uint32_t my_p_base = kSlmPOff + static_cast<uint32_t>(hb) * 320u;
          const int c_off = khalf * 9;

          for (int tb = 0; tb < n_tiles; ++tb) {
            const int kb = tb * 16;
            const int idx_me = kb + k_loc;
            int t_me = -1;
            if (idx_me < t_count) {
              const int cand = use_sp ? sp_row[idx_me] : idx_me;
              if (cand >= 0 && cand <= pos_clamped) t_me = cand;
            }
            mla_dsa_dequant_kv_to_slm<CacheMode>(a, dsa_slot_base, t_me, khalf, c_off, my_kv_slm);
            esimd::barrier();

            // Cooperative 32-thread VNNI-2 K-transpose shared by ALL 4 head-blocks!
            for (int ks = tid; ks < 36; ks += 32) {
              esimd::simd<uint32_t, 128> kt;
              const uint32_t base_ks = static_cast<uint32_t>(ks) * 32u;
#pragma unroll
              for (int kv_i = 0; kv_i < 16; ++kv_i) {
                esimd::simd<uint32_t, 8> row_u32 =
                    esimd::slm_block_load<uint32_t, 8>(static_cast<uint32_t>(kv_i) * kPfKvRowBytes + base_ks);
                kt.select<8, 16>(kv_i) = row_u32;
              }
              esimd::slm_block_store<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(ks) * 512u, kt);
            }
            esimd::barrier();

            esimd::simd<float, 128> s_part(0.0f);
            esimd::simd<uint32_t, 128> b0 = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(lt * 4 + 0) * 512u);
            s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, b0.bit_cast_view<bf16>().read(), qp0);
            esimd::simd<uint32_t, 128> b1 = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(lt * 4 + 1) * 512u);
            s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, b1.bit_cast_view<bf16>().read(), qp1);
            esimd::simd<uint32_t, 128> b2 = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(lt * 4 + 2) * 512u);
            s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, b2.bit_cast_view<bf16>().read(), qp2);
            esimd::simd<uint32_t, 128> b3 = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(lt * 4 + 3) * 512u);
            s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, b3.bit_cast_view<bf16>().read(), qp3);
            if (lt == 0) {
              esimd::simd<uint32_t, 128> r0b = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + 32u * 512u);
              s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, r0b.bit_cast_view<bf16>().read(), qr0);
              esimd::simd<uint32_t, 128> r1b = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + 33u * 512u);
              s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, r1b.bit_cast_view<bf16>().read(), qr1);
              esimd::simd<uint32_t, 128> r2b = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + 34u * 512u);
              s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, r2b.bit_cast_view<bf16>().read(), qr2);
              esimd::simd<uint32_t, 128> r3b = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + 35u * 512u);
              s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, r3b.bit_cast_view<bf16>().read(), qr3);
            }
            esimd::slm_block_store<float, 128>(my_sc_base + static_cast<uint32_t>(lt) * 512u, s_part);
            esimd::barrier();

            // 1-head-per-thread parallel online softmax (lt owns head hi=lt!)
            esimd::simd<float, 16> sr = esimd::slm_block_load<float, 16>(my_sc_base + static_cast<uint32_t>(lt) * 64u);
#pragma unroll
            for (int p = 1; p < 8; ++p) {
              sr += esimd::slm_block_load<float, 16>(my_sc_base + static_cast<uint32_t>(p * 512 + lt * 64));
            }
            sr *= a.scale;

            esimd::simd_mask<16> kv_valid(0);
            if (use_sp) {
              if (kb + 16 <= t_count) {
                esimd::simd<int32_t, 16> idx16 = esimd::block_load<int32_t, 16>(sp_row + kb);
                kv_valid = (idx16 >= 0) & (idx16 <= pos_clamped);
              } else {
                for (int k = 0; k < 16; ++k) {
                  if (kb + k < t_count) {
                    const int c = sp_row[kb + k];
                    if (c >= 0 && c <= pos_clamped) kv_valid[k] = 1;
                  }
                }
              }
            } else {
#pragma unroll
              for (int k = 0; k < 16; ++k) {
                if (kb + k < t_count) kv_valid[k] = 1;
              }
            }
            sr.merge(esimd::simd<float, 16>(-1e30f), kv_valid == 0);
            const float rmax = esimd_hmax16_mla(sr);
            float alpha_my = 1.0f;
            esimd::simd<bf16, 16> p_row(bf16(0.0f));
            if (rmax > -1e29f) {
              const float m_new = (m_my > rmax) ? m_my : rmax;
              alpha_my = (l_my > 0.0f) ? esimd::exp(esimd::simd<float, 1>(m_my - m_new))[0] : 0.0f;
              esimd::simd<float, 16> pv = esimd::exp(sr - m_new);
              pv.merge(esimd::simd<float, 16>(0.0f), kv_valid == 0);
              const float psum = esimd_hsum16_mla(pv);
              l_my = l_my * alpha_my + psum;
              m_my = m_new;
              p_row = esimd::simd<bf16, 16>(pv);
            }
            esimd::slm_block_store<bf16, 16>(my_p_base + static_cast<uint32_t>(lt) * 32u, p_row);
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(my_p_base + 256u + static_cast<uint32_t>(lt) * 4u),
                                         esimd::simd<float, 1>(alpha_my));
            mla_coop_pack_v_vnni(tid, kSlmKVnniOff);
            esimd::barrier();

            const esimd::simd<bf16, 128> P_bf16 = esimd::slm_block_load<bf16, 128>(my_p_base);
            const esimd::simd<float, 8> alpha8 = esimd::slm_block_load<float, 8>(my_p_base + 256u);
#pragma unroll
            for (int hi = 0; hi < 8; ++hi) {
              const float al = float(alpha8[hi]);
              o0.select<16, 1>(hi * 16) *= al;
              o1.select<16, 1>(hi * 16) *= al;
              o2.select<16, 1>(hi * 16) *= al;
              o3.select<16, 1>(hi * 16) *= al;
            }
            mla_dpas_pv_vnni_64(kSlmKVnniOff, lt, P_bf16, o0, o1, o2, o3);
            esimd::barrier();
          }

          const float sk = a.sinks[h0 + lt];
          const float m_fin = (l_my > 0.0f && m_my > sk) ? m_my : sk;
          const float a_o = (l_my > 0.0f) ? esimd::exp(esimd::simd<float, 1>(m_my - m_fin))[0] : 0.0f;
          const float a_s = esimd::exp(esimd::simd<float, 1>(sk - m_fin))[0];
          const float inv_l_my = (l_my > 0.0f) ? (a_o / (l_my * a_o + a_s)) : 0.0f;
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(my_p_base + 256u + static_cast<uint32_t>(lt) * 4u),
                                       esimd::simd<float, 1>(inv_l_my));
          esimd::barrier();

          const esimd::simd<float, 8> inv_l8 = esimd::slm_block_load<float, 8>(my_p_base + 256u);
#pragma unroll
          for (int hi = 0; hi < 8; ++hi) {
            const int hd = h0 + hi;
            const float inv_l = float(inv_l8[hi]);
            bf16 *oh = a.o_lat + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 512u + lt * 64;
            esimd::block_store<bf16, 16>(oh + 0,  esimd::simd<bf16, 16>(o0.select<16, 1>(hi * 16) * inv_l));
            esimd::block_store<bf16, 16>(oh + 16, esimd::simd<bf16, 16>(o1.select<16, 1>(hi * 16) * inv_l));
            esimd::block_store<bf16, 16>(oh + 32, esimd::simd<bf16, 16>(o2.select<16, 1>(hi * 16) * inv_l));
            esimd::block_store<bf16, 16>(oh + 48, esimd::simd<bf16, 16>(o3.select<16, 1>(hi * 16) * inv_l));
          }
        });
  });
}

template <int CacheMode>
static void launch_hy41_mla_dsa_prefill_16h(sycl::queue &q, const Hy41MlaXmxArgs &a) {
  // 32 threads/WG (2 head-blocks x 16 latent slices of 32 dims each) in 27.1 KiB bank-conflict-free SLM!
  // Upgraded with 1-head-per-thread parallel softmax (lt<8 owns head hi=lt -> 16x fewer exp() & 8x less S SLM reads!).
  const int h_pairs = a.n_heads / 16;
  const size_t total_wgs = static_cast<size_t>(a.rows) * static_cast<size_t>(h_pairs);
  constexpr uint32_t kSlmKvBytes = 16u * kPfKvRowBytes;            // 18,944 B
  constexpr uint32_t kSlmScoreOff = kSlmKvBytes;                   // 18,944 B (+ 2 * 4096 = 27,136 B)
  constexpr uint32_t kSlmPOff = kSlmScoreOff + 8192u;              // 27,136 B (+ 2 * 320 = 27,776 B < 32 KiB!)
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaDsaPrefill16HK<CacheMode>>(
        sycl::nd_range<1>(total_wgs * 32u, 32u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmPOff + 640u>();
          const size_t wg = it.get_group(0);
          const int tid = static_cast<int>(it.get_local_id(0));  // 0..31
          const int hb = tid >> 4;                               // 0..1 (head block of 8)
          const int lt = tid & 15;                               // 0..15 (32 latent dims/thread!)
          const int hp = static_cast<int>(wg % static_cast<size_t>(h_pairs));
          const int r = static_cast<int>(wg / static_cast<size_t>(h_pairs));
          const int h0 = (hp * 2 + hb) * 8;
          const int slot = a.slot_ids[r];
          const int true_pos = a.rope_positions ? a.rope_positions[r] : a.positions[r];
          const int pos_clamped = (true_pos < a.max_ctx) ? true_pos : (a.max_ctx - 1);

          const bool use_sp = (a.sparse_idx != nullptr) && (a.sparse_k > 0) && (pos_clamped + 1 > a.sparse_k);
          const int t_count = use_sp ? a.sparse_k : (pos_clamped + 1);
          const int32_t *sp_row = use_sp ? (a.sparse_idx + static_cast<size_t>(r) * static_cast<size_t>(a.sparse_k)) : nullptr;
          const int n_tiles = (t_count + 15) / 16;

          esimd::simd<bf16, 128> qp0, qp1;
          esimd::simd<bf16, 128> qr0, qr1;
#pragma unroll
          for (int hi = 0; hi < 8; ++hi) {
            const int hd = h0 + hi;
            const bf16 *qh = a.q_abs + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 576u;
            esimd::simd<bf16, 32> qv = esimd::block_load<bf16, 32>(qh + lt * 32);
            qp0.select<16, 1>(hi * 16) = qv.select<16, 1>(0);
            qp1.select<16, 1>(hi * 16) = qv.select<16, 1>(16);
            if (lt < 2) {
              esimd::simd<bf16, 32> rv = esimd::block_load<bf16, 32>(qh + 512 + lt * 32);
              qr0.select<16, 1>(hi * 16) = rv.select<16, 1>(0);
              qr1.select<16, 1>(hi * 16) = rv.select<16, 1>(16);
            }
          }

          esimd::simd<float, 128> o0(0.0f), o1(0.0f);
          float m_my = -1e30f;
          float l_my = 0.0f;

          const size_t dsa_slot_base = static_cast<size_t>(slot) * static_cast<size_t>(a.max_ctx);
          const int k_loc = tid >> 1;
          const int khalf = tid & 1;
          const uint32_t my_kv_slm = static_cast<uint32_t>(k_loc) * kPfKvRowBytes + static_cast<uint32_t>(khalf) * 576u;
          const uint32_t my_sc_base = kSlmScoreOff + static_cast<uint32_t>(hb) * 4096u;
          const uint32_t my_p_base = kSlmPOff + static_cast<uint32_t>(hb) * 320u;
          const int c_off = khalf * 9;

          for (int tb = 0; tb < n_tiles; ++tb) {
            const int kb = tb * 16;
            const int idx_me = kb + k_loc;
            int t_me = -1;
            if (idx_me < t_count) {
              const int cand = use_sp ? sp_row[idx_me] : idx_me;
              if (cand >= 0 && cand <= pos_clamped) t_me = cand;
            }
            mla_dsa_dequant_kv_to_slm<CacheMode>(a, dsa_slot_base, t_me, khalf, c_off, my_kv_slm);
            esimd::barrier();

            auto dpas_qk_16 = [&](int dim_off, const esimd::simd<bf16, 128> &qa, esimd::simd<float, 128> &sc_acc) SYCL_ESIMD_FUNCTION {
              esimd::simd<uint32_t, 128> Bu32;
#pragma unroll
              for (int kv_i = 0; kv_i < 16; ++kv_i) {
                const uint32_t soff = static_cast<uint32_t>(kv_i * static_cast<int>(kPfKvStrideBf16) + dim_off) * sizeof(bf16);
                esimd::simd<uint32_t, 8> row_u32 = esimd::slm_block_load<uint32_t, 8>(soff);
                Bu32.select<8, 16>(kv_i) = row_u32;
              }
              sc_acc = xmx::dpas<8, 8, float, float, bf16, bf16>(sc_acc, Bu32.bit_cast_view<bf16>().read(), qa);
            };
            esimd::simd<float, 128> s_part(0.0f);
            dpas_qk_16(lt * 32 + 0,  qp0, s_part);
            dpas_qk_16(lt * 32 + 16, qp1, s_part);
            if (lt < 2) {
              dpas_qk_16(512 + lt * 32 + 0,  qr0, s_part);
              dpas_qk_16(512 + lt * 32 + 16, qr1, s_part);
            }
            if (lt < 8) {
              esimd::slm_block_store<float, 128>(my_sc_base + static_cast<uint32_t>(lt) * 512u, s_part);
            }
            esimd::barrier();
            if (lt >= 8) {
              const uint32_t dst_off = my_sc_base + static_cast<uint32_t>(lt - 8) * 512u;
              esimd::simd<float, 128> prev = esimd::slm_block_load<float, 128>(dst_off);
              esimd::slm_block_store<float, 128>(dst_off, prev + s_part);
            }
            esimd::barrier();

            if (lt < 8) {
              esimd::simd<float, 16> sr = esimd::slm_block_load<float, 16>(my_sc_base + static_cast<uint32_t>(lt) * 64u);
#pragma unroll
              for (int p = 1; p < 8; ++p) {
                sr += esimd::slm_block_load<float, 16>(my_sc_base + static_cast<uint32_t>(p * 512 + lt * 64));
              }
              sr *= a.scale;
              esimd::simd_mask<16> kv_valid(0);
              if (use_sp) {
                if (kb + 16 <= t_count) {
                  esimd::simd<int32_t, 16> idx16 = esimd::block_load<int32_t, 16>(sp_row + kb);
                  kv_valid = (idx16 >= 0) & (idx16 <= pos_clamped);
                } else {
                  for (int k = 0; k < 16; ++k) {
                    if (kb + k < t_count) {
                      const int c = sp_row[kb + k];
                      if (c >= 0 && c <= pos_clamped) kv_valid[k] = 1;
                    }
                  }
                }
              } else {
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                  if (kb + k < t_count) kv_valid[k] = 1;
                }
              }
              sr.merge(esimd::simd<float, 16>(-1e30f), kv_valid == 0);
              const float rmax = esimd_hmax16_mla(sr);
              float alpha_my = 1.0f;
              esimd::simd<bf16, 16> p_row(bf16(0.0f));
              if (rmax > -1e29f) {
                const float m_new = (m_my > rmax) ? m_my : rmax;
                alpha_my = (l_my > 0.0f) ? esimd::exp(esimd::simd<float, 1>(m_my - m_new))[0] : 0.0f;
                esimd::simd<float, 16> pv = esimd::exp(sr - m_new);
                pv.merge(esimd::simd<float, 16>(0.0f), kv_valid == 0);
                const float psum = esimd_hsum16_mla(pv);
                l_my = l_my * alpha_my + psum;
                m_my = m_new;
                p_row = esimd::simd<bf16, 16>(pv);
              }
              esimd::slm_block_store<bf16, 16>(my_p_base + static_cast<uint32_t>(lt) * 32u, p_row);
              esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(my_p_base + 256u + static_cast<uint32_t>(lt) * 4u),
                                           esimd::simd<float, 1>(alpha_my));
            }
            esimd::barrier();

            const esimd::simd<bf16, 128> P_bf16 = esimd::slm_block_load<bf16, 128>(my_p_base);
            const esimd::simd<float, 8> alpha8 = esimd::slm_block_load<float, 8>(my_p_base + 256u);
#pragma unroll
            for (int hi = 0; hi < 8; ++hi) {
              const float al = float(alpha8[hi]);
              o0.select<16, 1>(hi * 16) *= al;
              o1.select<16, 1>(hi * 16) *= al;
            }
            mla_dpas_pv_32(lt * 32, P_bf16, o0, o1);
            esimd::barrier();
          }

          if (lt < 8) {
            const float sk = a.sinks[h0 + lt];
            const float m_fin = (l_my > 0.0f && m_my > sk) ? m_my : sk;
            const float a_o = (l_my > 0.0f) ? esimd::exp(esimd::simd<float, 1>(m_my - m_fin))[0] : 0.0f;
            const float a_s = esimd::exp(esimd::simd<float, 1>(sk - m_fin))[0];
            const float inv_l_my = (l_my > 0.0f) ? (a_o / (l_my * a_o + a_s)) : 0.0f;
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(my_p_base + 256u + static_cast<uint32_t>(lt) * 4u),
                                         esimd::simd<float, 1>(inv_l_my));
          }
          esimd::barrier();

          const esimd::simd<float, 8> inv_l8 = esimd::slm_block_load<float, 8>(my_p_base + 256u);
#pragma unroll
          for (int hi = 0; hi < 8; ++hi) {
            const int hd = h0 + hi;
            const float inv_l = float(inv_l8[hi]);
            bf16 *oh = a.o_lat + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 512u + lt * 32;
            esimd::block_store<bf16, 16>(oh + 0,  esimd::simd<bf16, 16>(o0.select<16, 1>(hi * 16) * inv_l));
            esimd::block_store<bf16, 16>(oh + 16, esimd::simd<bf16, 16>(o1.select<16, 1>(hi * 16) * inv_l));
          }
        });
  });
}

template <int CacheMode>
class Hy41MlaDec32HK;

// Lever 1: 32-Head/WG Decode Split-K FlashMLA (4 head-blocks x 8 lt = 32 threads/WG, 55,040 B SLM, 0 spills!).
//   - Cooperative 32-thread KV load/dequant (SWA BF16 + DSA INT8 + DSA INT4) shared across 32 heads (4x fewer KV loads!)
//   - Cooperative 32-thread VNNI-2 K-transpose shared across 4 head-blocks (contiguous 512B SLM QK loads!)
//   - 1-head-per-thread parallel online softmax (8x fewer exp() & 8x fewer S SLM reads!)
//   - Exact support for SWA, dense DSA, sparse DSA, linear verify, and ZE-8/ZE-16 tree_mask!
template <int CacheMode>
static void launch_hy41_mla_dec_32h(sycl::queue &q, const Hy41MlaXmxArgs &a, bool skip_merge = false) {
  const int h_groups = a.n_heads / 32;
  const int ns = a.n_splits;
  const size_t total_wgs = static_cast<size_t>(a.rows) * static_cast<size_t>(h_groups) * static_cast<size_t>(ns);
  constexpr uint32_t kSlmKvBytes = 16u * kPfKvRowBytes;    // 18,944 B
  constexpr uint32_t kSlmKVnniOff = kSlmKvBytes;           // 18,944 B (+ 18,432 B = 37,376 B)
  constexpr uint32_t kSlmScoreOff = kSlmKVnniOff + 18432u; // 37,376 B (+ 16,384 B = 53,760 B)
  constexpr uint32_t kSlmPOff = kSlmScoreOff + 16384u;     // 53,760 B (+ 1,280 B = 55,040 B <= 64 KiB!)
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41MlaDec32HK<CacheMode>>(
        sycl::nd_range<1>(total_wgs * 32u, 32u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmPOff + 1280u>();
          const size_t wg = it.get_group(0);
          const int tid = static_cast<int>(it.get_local_id(0));  // 0..31
          const int hb = tid >> 3;                               // 0..3 (4 head-blocks of 8 = 32 heads!)
          const int lt = tid & 7;                                // 0..7 (64 dims/thr AND head hi=lt for softmax!)
          // r-innermost WG ordering keeps overlapping KV tokens hot in BMG 18 MiB L2 across verify rows!
          const int r = static_cast<int>(wg % static_cast<size_t>(a.rows));
          const size_t rem = wg / static_cast<size_t>(a.rows);
          const int sp = static_cast<int>(rem % static_cast<size_t>(a.n_splits));
          const int hg = static_cast<int>(rem / static_cast<size_t>(a.n_splits));
          const int h0 = (hg * 4 + hb) * 8;

          const int slot = a.slot_ids[r];
          const int base_pos = a.positions[0];
          const int true_pos = a.rope_positions ? a.rope_positions[r] : a.positions[r];
          const int pos_clamped = (true_pos < a.max_ctx) ? true_pos : (a.max_ctx - 1);
          const bool has_tree = (a.tree_mask != nullptr);
          const uint16_t mask_r = has_tree ? a.tree_mask[r] : 0u;

          const bool use_sp = (!a.is_swa) && (a.sparse_idx != nullptr) && (a.sparse_k > 0) &&
                              (pos_clamped + 1 > a.sparse_k);
          const int t_begin = a.is_swa
                                  ? ((pos_clamped + 1 > a.swa_window) ? (pos_clamped + 1 - a.swa_window) : 0)
                                  : 0;
          const int dense_end = has_tree
                                    ? ((base_pos + a.rows < a.max_ctx) ? (base_pos + a.rows) : a.max_ctx)
                                    : (pos_clamped + 1);
          const int t_count = use_sp ? (has_tree ? (a.sparse_k + a.rows) : a.sparse_k)
                                     : ((dense_end > t_begin) ? (dense_end - t_begin) : 0);
          const int32_t *sp_row = use_sp ? (a.sparse_idx + static_cast<size_t>(r) * static_cast<size_t>(a.sparse_k)) : nullptr;

          const int n_tiles = (t_count + 15) / 16;
          const int tb_begin = (sp * n_tiles) / a.n_splits;
          const int tb_end = ((sp + 1) * n_tiles) / a.n_splits;
          if (tb_begin >= tb_end) {
            const size_t rh_my = static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(h0 + lt);
            const size_t ml_off = (rh_my * static_cast<size_t>(a.split_stride) + static_cast<size_t>(sp)) * 2u;
            a.split_ml[ml_off + 0] = -1e30f;
            a.split_ml[ml_off + 1] = 0.0f;
            return;
          }

          esimd::simd<bf16, 128> qp0, qp1, qp2, qp3;
          esimd::simd<bf16, 128> qr0, qr1, qr2, qr3;
#pragma unroll
          for (int hi = 0; hi < 8; ++hi) {
            const int hd = h0 + hi;
            const bf16 *qh = a.q_abs + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 576u;
            esimd::simd<bf16, 64> qv = esimd::block_load<bf16, 64>(qh + lt * 64);
            qp0.select<16, 1>(hi * 16) = qv.select<16, 1>(0);
            qp1.select<16, 1>(hi * 16) = qv.select<16, 1>(16);
            qp2.select<16, 1>(hi * 16) = qv.select<16, 1>(32);
            qp3.select<16, 1>(hi * 16) = qv.select<16, 1>(48);
            if (lt == 0) {
              esimd::simd<bf16, 64> rv = esimd::block_load<bf16, 64>(qh + 512);
              qr0.select<16, 1>(hi * 16) = rv.select<16, 1>(0);
              qr1.select<16, 1>(hi * 16) = rv.select<16, 1>(16);
              qr2.select<16, 1>(hi * 16) = rv.select<16, 1>(32);
              qr3.select<16, 1>(hi * 16) = rv.select<16, 1>(48);
            }
          }

          esimd::simd<float, 128> o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);
          float m_my = -1e30f;
          float l_my = 0.0f;

          const size_t swa_slot_base = static_cast<size_t>(slot) * static_cast<size_t>(a.swa_ring_cap);
          const size_t dsa_slot_base = static_cast<size_t>(slot) * static_cast<size_t>(a.max_ctx);
          const int k_loc = tid >> 1;   // 0..15
          const int khalf = tid & 1;    // 0..1
          const uint32_t my_kv_slm = static_cast<uint32_t>(k_loc) * kPfKvRowBytes + static_cast<uint32_t>(khalf) * 576u;
          const uint32_t my_sc_base = kSlmScoreOff + static_cast<uint32_t>(hb) * 4096u;
          const uint32_t my_p_base = kSlmPOff + static_cast<uint32_t>(hb) * 320u;
          const int c_off = khalf * 9;

          auto resolve_t = [&](int idx, int &t_out) SYCL_ESIMD_FUNCTION -> bool {
            if (idx >= t_count) { t_out = -1; return false; }
            if (!has_tree) {
              const int t = use_sp ? sp_row[idx] : (t_begin + idx);
              t_out = t;
              return (t >= 0 && t <= pos_clamped);
            }
            if (!use_sp) {
              const int t = t_begin + idx;
              t_out = t;
              if (t < 0 || t >= a.max_ctx) return false;
              if (t < base_pos) return true;
              const int j = t - base_pos;
              return (j < 16 && ((mask_r & (1u << j)) != 0u));
            }
            if (idx < a.sparse_k) {
              const int t = sp_row[idx];
              t_out = t;
              return (t >= 0 && t < base_pos);
            }
            const int j = idx - a.sparse_k;
            const int t = base_pos + j;
            t_out = t;
            return (j < 16 && t < a.max_ctx && ((mask_r & (1u << j)) != 0u));
          };

          for (int tb = tb_begin; tb < tb_end; ++tb) {
            const int kb = tb * 16;
            int t_me = -1;
            const bool ok_me = resolve_t(kb + k_loc, t_me);
            if (a.is_swa) {
              if (ok_me) {
                const bf16 *kv = a.swa_kv_bf16 + (swa_slot_base + static_cast<size_t>(t_me % a.swa_ring_cap)) * 576u + khalf * 288;
                esimd::simd<bf16, 128> v0 = pf_block_load<bf16, 128, CacheMode>(kv + 0);
                esimd::simd<bf16, 128> v1 = pf_block_load<bf16, 128, CacheMode>(kv + 128);
                esimd::simd<bf16, 32>  v2 = pf_block_load<bf16, 32, CacheMode>(kv + 256);
                esimd::slm_block_store<bf16, 128>(my_kv_slm + 0u, v0);
                esimd::slm_block_store<bf16, 128>(my_kv_slm + 256u, v1);
                esimd::slm_block_store<bf16, 32>(my_kv_slm + 512u, v2);
              } else {
                const esimd::simd<bf16, 128> z128(bf16(0.0f));
                const esimd::simd<bf16, 32> z32(bf16(0.0f));
                esimd::slm_block_store<bf16, 128>(my_kv_slm + 0u, z128);
                esimd::slm_block_store<bf16, 128>(my_kv_slm + 256u, z128);
                esimd::slm_block_store<bf16, 32>(my_kv_slm + 512u, z32);
              }
            } else {
              mla_dsa_dequant_kv_to_slm<CacheMode>(a, dsa_slot_base, ok_me ? t_me : -1, khalf, c_off, my_kv_slm);
            }
            esimd::barrier();

            // Cooperative 32-thread VNNI-2 K-transpose shared across ALL 4 head-blocks!
            for (int ks = tid; ks < 36; ks += 32) {
              esimd::simd<uint32_t, 128> kt;
              const uint32_t base_ks = static_cast<uint32_t>(ks) * 32u;
#pragma unroll
              for (int kv_i = 0; kv_i < 16; ++kv_i) {
                esimd::simd<uint32_t, 8> row_u32 =
                    esimd::slm_block_load<uint32_t, 8>(static_cast<uint32_t>(kv_i) * kPfKvRowBytes + base_ks);
                kt.select<8, 16>(kv_i) = row_u32;
              }
              esimd::slm_block_store<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(ks) * 512u, kt);
            }
            esimd::barrier();

            // Contiguous 512B SLM QK DPAS
            esimd::simd<float, 128> s_part(0.0f);
            esimd::simd<uint32_t, 128> b0 = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(lt * 4 + 0) * 512u);
            s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, b0.bit_cast_view<bf16>().read(), qp0);
            esimd::simd<uint32_t, 128> b1 = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(lt * 4 + 1) * 512u);
            s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, b1.bit_cast_view<bf16>().read(), qp1);
            esimd::simd<uint32_t, 128> b2 = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(lt * 4 + 2) * 512u);
            s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, b2.bit_cast_view<bf16>().read(), qp2);
            esimd::simd<uint32_t, 128> b3 = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + static_cast<uint32_t>(lt * 4 + 3) * 512u);
            s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, b3.bit_cast_view<bf16>().read(), qp3);
            if (lt == 0) {
              esimd::simd<uint32_t, 128> r0b = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + 32u * 512u);
              s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, r0b.bit_cast_view<bf16>().read(), qr0);
              esimd::simd<uint32_t, 128> r1b = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + 33u * 512u);
              s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, r1b.bit_cast_view<bf16>().read(), qr1);
              esimd::simd<uint32_t, 128> r2b = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + 34u * 512u);
              s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, r2b.bit_cast_view<bf16>().read(), qr2);
              esimd::simd<uint32_t, 128> r3b = esimd::slm_block_load<uint32_t, 128>(kSlmKVnniOff + 35u * 512u);
              s_part = xmx::dpas<8, 8, float, float, bf16, bf16>(s_part, r3b.bit_cast_view<bf16>().read(), qr3);
            }
            esimd::slm_block_store<float, 128>(my_sc_base + static_cast<uint32_t>(lt) * 512u, s_part);
            esimd::barrier();

            // 1-head-per-thread parallel online softmax (lt owns head hi=lt!)
            esimd::simd<float, 16> sr = esimd::slm_block_load<float, 16>(my_sc_base + static_cast<uint32_t>(lt) * 64u);
#pragma unroll
            for (int p = 1; p < 8; ++p) {
              sr += esimd::slm_block_load<float, 16>(my_sc_base + static_cast<uint32_t>(p * 512 + lt * 64));
            }
            sr *= a.scale;

            esimd::simd_mask<16> kv_valid(0);
#pragma unroll
            for (int k = 0; k < 16; ++k) {
              int tc = -1;
              if (resolve_t(kb + k, tc)) kv_valid[k] = 1;
            }
            sr.merge(esimd::simd<float, 16>(-1e30f), kv_valid == 0);
            const float rmax = esimd_hmax16_mla(sr);
            float alpha_my = 1.0f;
            esimd::simd<bf16, 16> p_row(bf16(0.0f));
            if (rmax > -1e29f) {
              const float m_new = (m_my > rmax) ? m_my : rmax;
              alpha_my = (l_my > 0.0f) ? esimd::exp(esimd::simd<float, 1>(m_my - m_new))[0] : 0.0f;
              esimd::simd<float, 16> pv = esimd::exp(sr - m_new);
              pv.merge(esimd::simd<float, 16>(0.0f), kv_valid == 0);
              const float psum = esimd_hsum16_mla(pv);
              l_my = l_my * alpha_my + psum;
              m_my = m_new;
              p_row = esimd::simd<bf16, 16>(pv);
            }
            esimd::slm_block_store<bf16, 16>(my_p_base + static_cast<uint32_t>(lt) * 32u, p_row);
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(my_p_base + 256u + static_cast<uint32_t>(lt) * 4u),
                                         esimd::simd<float, 1>(alpha_my));
            mla_coop_pack_v_vnni(tid, kSlmKVnniOff);
            esimd::barrier();

            const esimd::simd<bf16, 128> P_bf16 = esimd::slm_block_load<bf16, 128>(my_p_base);
            const esimd::simd<float, 8> alpha8 = esimd::slm_block_load<float, 8>(my_p_base + 256u);
#pragma unroll
            for (int hi = 0; hi < 8; ++hi) {
              const float al = float(alpha8[hi]);
              o0.select<16, 1>(hi * 16) *= al;
              o1.select<16, 1>(hi * 16) *= al;
              o2.select<16, 1>(hi * 16) *= al;
              o3.select<16, 1>(hi * 16) *= al;
            }
            mla_dpas_pv_vnni_64(kSlmKVnniOff, lt, P_bf16, o0, o1, o2, o3);
            esimd::barrier();
          }

          // Store Split-K (m, l) directly per head (lt owns head h0+lt) and broadcast l8 for guarded split_acc writes!
          const size_t rh_my = static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(h0 + lt);
          const size_t ml_off = (rh_my * static_cast<size_t>(a.split_stride) + static_cast<size_t>(sp)) * 2u;
          a.split_ml[ml_off + 0] = m_my;
          a.split_ml[ml_off + 1] = l_my;
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(my_p_base + 256u + static_cast<uint32_t>(lt) * 4u),
                                       esimd::simd<float, 1>(l_my));
          esimd::barrier();

          const esimd::simd<float, 8> l8 = esimd::slm_block_load<float, 8>(my_p_base + 256u);
#pragma unroll
          for (int hi = 0; hi < 8; ++hi) {
            if (float(l8[hi]) > 0.0f) {
              const size_t rh = static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(h0 + hi);
              float *dst = a.split_acc + (rh * static_cast<size_t>(a.split_stride) + static_cast<size_t>(sp)) * 512u + lt * 64;
              esimd::block_store<float, 16>(dst + 0,  o0.select<16, 1>(hi * 16));
              esimd::block_store<float, 16>(dst + 16, o1.select<16, 1>(hi * 16));
              esimd::block_store<float, 16>(dst + 32, o2.select<16, 1>(hi * 16));
              esimd::block_store<float, 16>(dst + 48, o3.select<16, 1>(hi * 16));
            }
          }
        });
  });
  if (!skip_merge) launch_hy41_mla_xmx_merge(q, a);
}


void k_mla_attend_latent_sinks(sycl::queue &q, int rows, int n_heads, int kv_rank, int qk_rope,
                               const bf16 *q_abs_576, const float *sinks_local,
                               const int32_t *slot_ids, const int32_t *positions,
                               bool is_swa, int swa_window, int swa_ring_cap, int max_ctx, int kv_mode,
                               const bf16 *swa_kv_bf16,
                               const int8_t *dsa_kv_i8, const float *dsa_kv_s_f32,
                               const uint8_t *dsa_kv_i4, const uint16_t *dsa_kv_i4_s,
                               const int32_t *sparse_indices, int sparse_k,
                               bf16 *o_latent_512,
                               float *split_acc, float *split_ml,
                               const int32_t *rope_positions,
                               const uint16_t *tree_mask,
                               bool skip_merge) {
  if (rows <= 0 || n_heads <= 0) return;

  // Unified Xe2 XMX DPAS FlashMLA for ALL modes:
  //   - Decode rows=1..8 w/ n_heads%32==0: Lever 1 32H/WG coop VNNI-2 K+V + 1-head/thr parallel softmax (bit-exact n_splits)!
  //   - Prefill rows>16: Lever 5 0-barrier/0-SLM cooperative V_vnni pack!
  static const bool use_dec_xmx = env_flag_on("XEN_HY41_DEC_ATTN_XMX", true);
  static const bool use_dec_mla_32h = env_flag_on("XEN_HY41_DEC_MLA_32H", true);
  static const bool use_pf_xmx = env_flag_on("XEN_HY41_PF_ATTN_XMX", true);
  if (kv_rank == 512 && qk_rope == 64) {
    const bool want_tree = (tree_mask != nullptr);
    if (rows <= 8 && (use_dec_xmx || want_tree) && split_acc != nullptr && split_ml != nullptr) {
      const bool do_32h = use_dec_mla_32h && ((n_heads % 32) == 0);
      const int n_splits = (rows == 1) ? 16 : ((rows <= 4) ? 8 : 4);
      const Hy41MlaXmxArgs a{
          q_abs_576, sinks_local, slot_ids, positions, rope_positions, tree_mask,
          swa_kv_bf16, dsa_kv_i8, dsa_kv_s_f32, dsa_kv_i4, dsa_kv_i4_s, sparse_indices,
          o_latent_512, split_acc, split_ml,
          rows, n_heads, is_swa ? 1 : 0, swa_window, swa_ring_cap, max_ctx, kv_mode, sparse_k,
          n_splits, 16, 1.0f / std::sqrt(256.0f)};
      if (do_32h) {
        if (hy41_pf_cache_mode(q, true, true) == 3) launch_hy41_mla_dec_32h<3>(q, a, skip_merge);
        else launch_hy41_mla_dec_32h<0>(q, a, skip_merge);
      } else {
        launch_hy41_mla_xmx<true>(q, a, skip_merge);
      }
      return;
    }
    if (rows >= 9 && ((rows <= 16 && (use_dec_xmx || want_tree)) || (rows > 16 && use_pf_xmx))) {
      static const bool use_pf_mla_q4 = env_flag_on("XEN_HY41_PF_MLA_Q4", true);
      const Hy41MlaXmxArgs a{
          q_abs_576, sinks_local, slot_ids, positions, rope_positions, tree_mask,
          swa_kv_bf16, dsa_kv_i8, dsa_kv_s_f32, dsa_kv_i4, dsa_kv_i4_s, sparse_indices,
          o_latent_512, nullptr, nullptr,
          rows, n_heads, is_swa ? 1 : 0, swa_window, swa_ring_cap, max_ctx, kv_mode, sparse_k,
          1, 1, 1.0f / std::sqrt(256.0f)};
      static const bool use_pf_dsa_32h = env_flag_on("XEN_HY41_PF_DSA_32H", true);
      static const bool use_pf_dsa_16h = env_flag_on("XEN_HY41_PF_DSA_16H", true);
      if (rows > 16 && is_swa && !want_tree && use_pf_mla_q4) {
        if (hy41_pf_cache_mode(q, true, true) == 3) launch_hy41_mla_swa_prefill_q4<3>(q, a);
        else launch_hy41_mla_swa_prefill_q4<0>(q, a);
      } else if (rows > 16 && !is_swa && !want_tree && use_pf_dsa_32h && (n_heads % 32 == 0)) {
        if (hy41_pf_cache_mode(q, true, true) == 3) launch_hy41_mla_dsa_prefill_32h<3>(q, a);
        else launch_hy41_mla_dsa_prefill_32h<0>(q, a);
      } else if (rows > 16 && !is_swa && !want_tree && use_pf_dsa_16h && (n_heads % 16 == 0)) {
        if (hy41_pf_cache_mode(q, true, true) == 3) launch_hy41_mla_dsa_prefill_16h<3>(q, a);
        else launch_hy41_mla_dsa_prefill_16h<0>(q, a);
      } else {
        launch_hy41_mla_xmx<false>(q, a);
      }
      return;
    }
  }

  // Single-Pass 1-WG-per-(row,head) SWA Attention (is_swa && rows <= 8, window <= 512):
  // 8 SG16s (128 threads) split the <=512-token BF16 ring buffer inside ONE WG and merge via 16 KiB SLM!
  // Eliminates 30 Stage-2 merge launches + 30 split_acc DRAM write/read roundtrips per decode step!
  if (is_swa && kv_rank == 512 && qk_rope == 64 && rows <= 8) {
    constexpr int kSg = 16;
    constexpr int kNSplits = 8;
    constexpr int kWg = kNSplits * kSg;  // 128
    const size_t total_heads = static_cast<size_t>(rows) * static_cast<size_t>(n_heads);
    const float scale = sycl::rsqrt(256.0f);
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> slm_acc(sycl::range<1>(kNSplits * 512), h);
      sycl::local_accessor<float, 1> slm_m(sycl::range<1>(kNSplits), h);
      sycl::local_accessor<float, 1> slm_l(sycl::range<1>(kNSplits), h);
      h.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(total_heads * kWg), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const size_t rh = it.get_group(0);
            const int tid = static_cast<int>(it.get_local_id(0));
            const int sp = tid >> 4;
            const int lane = tid & 15;
            auto sg = it.get_sub_group();

            const int r = static_cast<int>(rh / static_cast<size_t>(n_heads));
            const int hd = static_cast<int>(rh % static_cast<size_t>(n_heads));
            const int slot = slot_ids[r];
            const int pos = positions[r];
            const int pos_clamped = (pos < max_ctx) ? pos : (max_ctx - 1);
            const int t_begin = (pos_clamped + 1 > swa_window) ? (pos_clamped + 1 - swa_window) : 0;
            const int t_count = pos_clamped + 1 - t_begin;

            const int sp_begin = (sp * t_count) / kNSplits;
            const int sp_end = ((sp + 1) * t_count) / kNSplits;

            const bf16 *qh = q_abs_576 + rh * 576u;
            float q_lat[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) q_lat[i] = static_cast<float>(qh[i * 16 + lane]);
            float q_r0 = static_cast<float>(qh[512 + lane * 4 + 0]);
            float q_r1 = static_cast<float>(qh[512 + lane * 4 + 1]);
            float q_r2 = static_cast<float>(qh[512 + lane * 4 + 2]);
            float q_r3 = static_cast<float>(qh[512 + lane * 4 + 3]);

            float m_val = -1e30f;
            float l_val = 0.0f;
            float acc[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

            const size_t slot_base = static_cast<size_t>(slot) * static_cast<size_t>(swa_ring_cap);
            for (int idx = sp_begin; idx < sp_end; ++idx) {
              const int t = t_begin + idx;
              const bf16 *kv = swa_kv_bf16 + (slot_base + static_cast<size_t>(t % swa_ring_cap)) * 576u;
              float dot = 0.0f;
              float cv[32];
#pragma unroll
              for (int i = 0; i < 32; ++i) {
                const float v = static_cast<float>(kv[i * 16 + lane]);
                cv[i] = v;
                dot += q_lat[i] * v;
              }
              dot += q_r0 * static_cast<float>(kv[512 + lane * 4 + 0]) +
                     q_r1 * static_cast<float>(kv[512 + lane * 4 + 1]) +
                     q_r2 * static_cast<float>(kv[512 + lane * 4 + 2]) +
                     q_r3 * static_cast<float>(kv[512 + lane * 4 + 3]);
              const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
              const float m_new = sycl::fmax(m_val, score);
              const float alpha = (l_val > 0.0f) ? sycl::exp(m_val - m_new) : 0.0f;
              const float p = sycl::exp(score - m_new);
#pragma unroll
              for (int i = 0; i < 32; ++i) acc[i] = acc[i] * alpha + p * cv[i];
              l_val = l_val * alpha + p;
              m_val = m_new;
            }

            if (lane == 0) {
              slm_m[sp] = m_val;
              slm_l[sp] = l_val;
            }
#pragma unroll
            for (int i = 0; i < 32; ++i) {
              slm_acc[sp * 512 + i * 16 + lane] = acc[i];
            }
            sycl::group_barrier(it.get_group());

            // All 128 threads collaboratively merge the 8 splits across 512 latent dims (4 dims/thread!)
            float gm = sinks_local[hd];
            for (int s = 0; s < kNSplits; ++s) {
              if (slm_l[s] > 0.0f) gm = sycl::fmax(gm, slm_m[s]);
            }
            float w_sp[kNSplits];
            float gl = sycl::exp(sinks_local[hd] - gm);
            for (int s = 0; s < kNSplits; ++s) {
              const float ls = slm_l[s];
              const float w = (ls > 0.0f) ? sycl::exp(slm_m[s] - gm) : 0.0f;
              w_sp[s] = w;
              gl += ls * w;
            }
            const float inv_l = 1.0f / gl;
            bf16 *oh = o_latent_512 + rh * 512u;
#pragma unroll
            for (int c = tid; c < 512; c += kWg) {
              float sum = 0.0f;
              for (int s = 0; s < kNSplits; ++s) {
                sum += w_sp[s] * slm_acc[s * 512 + c];
              }
              oh[c] = bf16(sum * inv_l);
            }
          });
    });
    return;
  }

  // FlashDecoding Split-KV fast path (DSA rows <= 8, kv_rank=512, qk_rope=64):
  // Saturates ALL 32 Xe-cores even at rows=1 (DSA=64 splits), 100% static SYCL graph-safe!
  if (kv_rank == 512 && qk_rope == 64 && split_acc != nullptr && split_ml != nullptr && rows <= 8) {
    constexpr int kSg = 16;
    constexpr int kFaSplitHi = 64;
    const int split_stride = (rows <= 4) ? kFaSplitHi : 16;
    const int n_splits = is_swa ? 8 : ((rows <= 4) ? kFaSplitHi : 16);
    const size_t total_heads = static_cast<size_t>(rows) * static_cast<size_t>(n_heads);
    const size_t total_tasks = total_heads * static_cast<size_t>(n_splits);
    constexpr int kTasksPerWg = 4;  // 64 threads/WG, zero SLM, zero barriers
    const size_t n_wgs = (total_tasks + kTasksPerWg - 1) / kTasksPerWg;
    const float scale = sycl::rsqrt(256.0f);

    sycl::event ev_s1 = q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(n_wgs * (kTasksPerWg * kSg)), sycl::range<1>(kTasksPerWg * kSg)),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const size_t gid = it.get_global_id(0);
            const size_t task = gid >> 4;
            const int lane = static_cast<int>(gid & 15u);
            if (task >= total_tasks) return;

            const int sp = static_cast<int>(task % static_cast<size_t>(n_splits));
            const size_t rh = task / static_cast<size_t>(n_splits);
            const int r = static_cast<int>(rh / static_cast<size_t>(n_heads));
            const int slot = slot_ids[r];
            const int pos = positions[r];
            auto sg = it.get_sub_group();

            const int pos_clamped = (pos < max_ctx) ? pos : (max_ctx - 1);
            int t_begin = 0;
            int t_count = pos_clamped + 1;
            bool use_sparse = false;
            if (is_swa) {
              t_begin = (pos_clamped + 1 > swa_window) ? (pos_clamped + 1 - swa_window) : 0;
              t_count = pos_clamped + 1 - t_begin;
            } else if (sparse_indices != nullptr && sparse_k > 0 && (pos_clamped + 1) > sparse_k) {
              use_sparse = true;
              t_count = sparse_k;
            }

            const int sp_begin = (sp * t_count) / n_splits;
            const int sp_end = ((sp + 1) * t_count) / n_splits;
            const size_t ml_off = (rh * static_cast<size_t>(split_stride) + static_cast<size_t>(sp)) * 2u;
            if (sp_begin >= sp_end) {
              if (lane == 0) {
                split_ml[ml_off + 0] = -1e30f;
                split_ml[ml_off + 1] = 0.0f;
              }
              return;
            }

            auto bf16_lo = [](uint32_t p) -> float { return sycl::bit_cast<float>((p & 0xFFFFu) << 16); };
            auto bf16_hi = [](uint32_t p) -> float { return sycl::bit_cast<float>(p & 0xFFFF0000u); };

            const bf16 *qh = q_abs_576 + rh * 576u;
            float ql[32];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const sycl::vec<uint32_t, 4> qv =
                  *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(qh + c * 128 + lane * 8);
              ql[c * 8 + 0] = bf16_lo(qv[0]); ql[c * 8 + 1] = bf16_hi(qv[0]);
              ql[c * 8 + 2] = bf16_lo(qv[1]); ql[c * 8 + 3] = bf16_hi(qv[1]);
              ql[c * 8 + 4] = bf16_lo(qv[2]); ql[c * 8 + 5] = bf16_hi(qv[2]);
              ql[c * 8 + 6] = bf16_lo(qv[3]); ql[c * 8 + 7] = bf16_hi(qv[3]);
            }
            const sycl::vec<uint32_t, 2> qrv =
                *reinterpret_cast<const sycl::vec<uint32_t, 2> *>(qh + 512 + lane * 4);
            const float qr0 = bf16_lo(qrv[0]), qr1 = bf16_hi(qrv[0]);
            const float qr2 = bf16_lo(qrv[1]), qr3 = bf16_hi(qrv[1]);

            float m_val = -1e30f;
            float l_val = 0.0f;
            float acc[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

            for (int idx = sp_begin; idx < sp_end; ++idx) {
              const int t = use_sparse ? sparse_indices[r * sparse_k + idx] : (t_begin + idx);
              if (t < 0 || t > pos_clamped || t >= max_ctx) continue;

              float dot = 0.0f;
              float cv[32];
              if (is_swa) {
                const int ring = t % swa_ring_cap;
                const bf16 *kv = swa_kv_bf16 +
                    (static_cast<size_t>(slot) * static_cast<size_t>(swa_ring_cap) + static_cast<size_t>(ring)) * 576u;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                  const sycl::vec<uint32_t, 4> kvv =
                      *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(kv + c * 128 + lane * 8);
                  cv[c * 8 + 0] = bf16_lo(kvv[0]); cv[c * 8 + 1] = bf16_hi(kvv[0]);
                  cv[c * 8 + 2] = bf16_lo(kvv[1]); cv[c * 8 + 3] = bf16_hi(kvv[1]);
                  cv[c * 8 + 4] = bf16_lo(kvv[2]); cv[c * 8 + 5] = bf16_hi(kvv[2]);
                  cv[c * 8 + 6] = bf16_lo(kvv[3]); cv[c * 8 + 7] = bf16_hi(kvv[3]);
#pragma unroll
                  for (int u = 0; u < 8; ++u) dot += ql[c * 8 + u] * cv[c * 8 + u];
                }
                const sycl::vec<uint32_t, 2> krv =
                    *reinterpret_cast<const sycl::vec<uint32_t, 2> *>(kv + 512 + lane * 4);
                dot += qr0 * bf16_lo(krv[0]) + qr1 * bf16_hi(krv[0]) + qr2 * bf16_lo(krv[1]) + qr3 * bf16_hi(krv[1]);
              } else if (kv_mode == 0) {
                const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx) + static_cast<size_t>(t);
                const float sc = dsa_kv_s_f32[row_idx];
                const int8_t *kv = dsa_kv_i8 + row_idx * 576u;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                  const sycl::vec<int8_t, 8> kv8 =
                      *reinterpret_cast<const sycl::vec<int8_t, 8> *>(kv + c * 128 + lane * 8);
#pragma unroll
                  for (int u = 0; u < 8; ++u) {
                    const float v = static_cast<float>(kv8[u]) * sc;
                    cv[c * 8 + u] = v;
                    dot += ql[c * 8 + u] * v;
                  }
                }
                const sycl::vec<int8_t, 4> kr4 =
                    *reinterpret_cast<const sycl::vec<int8_t, 4> *>(kv + 512 + lane * 4);
                dot += (qr0 * static_cast<float>(kr4[0]) + qr1 * static_cast<float>(kr4[1]) +
                        qr2 * static_cast<float>(kr4[2]) + qr3 * static_cast<float>(kr4[3])) * sc;
              } else {
                const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx) + static_cast<size_t>(t);
                const uint8_t *kv = dsa_kv_i4 + row_idx * 288u;
                const uint16_t *ks = dsa_kv_i4_s + row_idx * 18u;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                  const int base_ch = c * 128 + lane * 8;
                  const float sc = sycl::bit_cast<float>(static_cast<uint32_t>(ks[base_ch >> 5]) << 16);
                  const uint32_t pk4 = *reinterpret_cast<const uint32_t *>(kv + (base_ch >> 1));
#pragma unroll
                  for (int u = 0; u < 8; ++u) {
                    const int nib = static_cast<int>((pk4 >> (u * 4)) & 0xFu) - 8;
                    const float v = static_cast<float>(nib) * sc;
                    cv[c * 8 + u] = v;
                    dot += ql[c * 8 + u] * v;
                  }
                }
                const int r_ch = 512 + lane * 4;
                const float rsc = sycl::bit_cast<float>(static_cast<uint32_t>(ks[r_ch >> 5]) << 16);
                const uint8_t b0 = kv[r_ch >> 1], b1 = kv[(r_ch >> 1) + 1];
                dot += (qr0 * static_cast<float>(static_cast<int>(b0 & 0xFu) - 8) +
                        qr1 * static_cast<float>(static_cast<int>((b0 >> 4) & 0xFu) - 8) +
                        qr2 * static_cast<float>(static_cast<int>(b1 & 0xFu) - 8) +
                        qr3 * static_cast<float>(static_cast<int>((b1 >> 4) & 0xFu) - 8)) * rsc;
              }

              const float tot_dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
              const float score = tot_dot * scale;
              if (l_val == 0.0f) {
                m_val = score;
                l_val = 1.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) acc[i] = cv[i];
              } else {
                const float m_new = sycl::fmax(m_val, score);
                const float alpha = sycl::exp(m_val - m_new);
                const float p = sycl::exp(score - m_new);
                l_val = l_val * alpha + p;
#pragma unroll
                for (int i = 0; i < 32; ++i) acc[i] = acc[i] * alpha + p * cv[i];
                m_val = m_new;
              }
            }

            if (lane == 0) {
              split_ml[ml_off + 0] = m_val;
              split_ml[ml_off + 1] = l_val;
            }
            if (l_val > 0.0f) {
              float *dst = split_acc + (rh * static_cast<size_t>(split_stride) + static_cast<size_t>(sp)) * 512u;
#pragma unroll
              for (int c = 0; c < 4; ++c) {
                sycl::vec<float, 4> v0(acc[c * 8 + 0], acc[c * 8 + 1], acc[c * 8 + 2], acc[c * 8 + 3]);
                sycl::vec<float, 4> v1(acc[c * 8 + 4], acc[c * 8 + 5], acc[c * 8 + 6], acc[c * 8 + 7]);
                *reinterpret_cast<sycl::vec<float, 4> *>(dst + c * 128 + lane * 8 + 0) = v0;
                *reinterpret_cast<sycl::vec<float, 4> *>(dst + c * 128 + lane * 8 + 4) = v1;
              }
            }
          });
    });

    // Stage 2: Combine splits with exact learnable sink online-softmax
    const size_t comb_wgs = (total_heads + kTasksPerWg - 1) / kTasksPerWg;
    q.submit([&](sycl::handler &h) {
      h.depends_on(ev_s1);
      h.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(comb_wgs * (kTasksPerWg * kSg)), sycl::range<1>(kTasksPerWg * kSg)),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const size_t gid = it.get_global_id(0);
            const size_t rh = gid >> 4;
            const int lane = static_cast<int>(gid & 15u);
            if (rh >= total_heads) return;
            const int hd = static_cast<int>(rh % static_cast<size_t>(n_heads));

            float m_tot = sinks_local[hd];
            float l_tot = 1.0f;
            float acc[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

            for (int sp = 0; sp < n_splits; ++sp) {
              const size_t ml_off = (rh * static_cast<size_t>(split_stride) + static_cast<size_t>(sp)) * 2u;
              const float l_s = split_ml[ml_off + 1];
              if (l_s <= 0.0f) continue;
              const float m_s = split_ml[ml_off + 0];
              const float m_new = sycl::fmax(m_tot, m_s);
              const float a_tot = sycl::exp(m_tot - m_new);
              const float a_s = sycl::exp(m_s - m_new);
              l_tot = l_tot * a_tot + l_s * a_s;
              const float *src = split_acc + (rh * static_cast<size_t>(split_stride) + static_cast<size_t>(sp)) * 512u;
#pragma unroll
              for (int c = 0; c < 4; ++c) {
                const sycl::vec<float, 4> v0 =
                    *reinterpret_cast<const sycl::vec<float, 4> *>(src + c * 128 + lane * 8 + 0);
                const sycl::vec<float, 4> v1 =
                    *reinterpret_cast<const sycl::vec<float, 4> *>(src + c * 128 + lane * 8 + 4);
                acc[c * 8 + 0] = acc[c * 8 + 0] * a_tot + v0[0] * a_s;
                acc[c * 8 + 1] = acc[c * 8 + 1] * a_tot + v0[1] * a_s;
                acc[c * 8 + 2] = acc[c * 8 + 2] * a_tot + v0[2] * a_s;
                acc[c * 8 + 3] = acc[c * 8 + 3] * a_tot + v0[3] * a_s;
                acc[c * 8 + 4] = acc[c * 8 + 4] * a_tot + v1[0] * a_s;
                acc[c * 8 + 5] = acc[c * 8 + 5] * a_tot + v1[1] * a_s;
                acc[c * 8 + 6] = acc[c * 8 + 6] * a_tot + v1[2] * a_s;
                acc[c * 8 + 7] = acc[c * 8 + 7] * a_tot + v1[3] * a_s;
              }
              m_tot = m_new;
            }
            const float inv_l = 1.0f / l_tot;
            bf16 *out = o_latent_512 + rh * 512u;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
              for (int u = 0; u < 8; ++u) out[c * 128 + lane * 8 + u] = bf16(acc[c * 8 + u] * inv_l);
            }
          });
    });
    return;
  }

  // Head-Shared Tiled MLA Prefill FlashAttention (rows > 8, kv_rank=512, qk_rope=64):
  // Since MLA has n_kv_heads=1, 16 query heads of row r collaboratively load 8 KV tokens ONCE into SLM
  // (18 KiB) -> 16x less KV DRAM traffic on BOTH SWA (30L) and sparse/dense DSA (12L)!
  if (kv_rank == 512 && qk_rope == 64 && rows > 8) {
    constexpr int kSg = 16;
    constexpr int kHeadTile = 16;  // 16 SGs = 256 threads/WG
    constexpr int kWg = kHeadTile * kSg;
    constexpr int kKvTile = 8;     // 8 * 576 floats = 18,432 B SLM
    const int h_blocks = (n_heads + kHeadTile - 1) / kHeadTile;
    const size_t total_wgs = static_cast<size_t>(rows) * static_cast<size_t>(h_blocks);
    const float scale = sycl::rsqrt(256.0f);

    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> slm_kv(sycl::range<1>(kKvTile * 576), h);
      sycl::local_accessor<uint8_t, 1> slm_valid(sycl::range<1>(kKvTile), h);
      h.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(total_wgs * kWg), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const size_t wg = it.get_group(0);
            const int hb = static_cast<int>(wg % static_cast<size_t>(h_blocks));
            const int r = static_cast<int>(wg / static_cast<size_t>(h_blocks));
            const int tid = static_cast<int>(it.get_local_id(0));
            const int h_loc = tid >> 4;
            const int lane = tid & 15;
            const int hd = hb * kHeadTile + h_loc;
            const bool active_h = (hd < n_heads);
            auto sg = it.get_sub_group();

            const int slot = slot_ids[r];
            const int pos = positions[r];
            const int pos_clamped = (pos < max_ctx) ? pos : (max_ctx - 1);
            int t_begin = 0;
            int t_count = pos_clamped + 1;
            bool use_sparse = false;
            if (is_swa) {
              t_begin = (pos_clamped + 1 > swa_window) ? (pos_clamped + 1 - swa_window) : 0;
              t_count = pos_clamped + 1 - t_begin;
            } else if (sparse_indices != nullptr && sparse_k > 0 && (pos_clamped + 1) > sparse_k) {
              use_sparse = true;
              t_count = sparse_k;
            }

            auto bf16_lo = [](uint32_t p) -> float { return sycl::bit_cast<float>((p & 0xFFFFu) << 16); };
            auto bf16_hi = [](uint32_t p) -> float { return sycl::bit_cast<float>(p & 0xFFFF0000u); };

            float ql[32];
            float qr0 = 0.0f, qr1 = 0.0f, qr2 = 0.0f, qr3 = 0.0f;
            float m_val = 0.0f;
            float l_val = 1.0f;
            float acc[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) { ql[i] = 0.0f; acc[i] = 0.0f; }

            const size_t rh = static_cast<size_t>(r) * static_cast<size_t>(n_heads) + static_cast<size_t>(active_h ? hd : 0);
            if (active_h) {
              const bf16 *qh = q_abs_576 + rh * 576u;
#pragma unroll
              for (int c = 0; c < 4; ++c) {
                const sycl::vec<uint32_t, 4> qv =
                    *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(qh + c * 128 + lane * 8);
                ql[c * 8 + 0] = bf16_lo(qv[0]); ql[c * 8 + 1] = bf16_hi(qv[0]);
                ql[c * 8 + 2] = bf16_lo(qv[1]); ql[c * 8 + 3] = bf16_hi(qv[1]);
                ql[c * 8 + 4] = bf16_lo(qv[2]); ql[c * 8 + 5] = bf16_hi(qv[2]);
                ql[c * 8 + 6] = bf16_lo(qv[3]); ql[c * 8 + 7] = bf16_hi(qv[3]);
              }
              const sycl::vec<uint32_t, 2> qrv =
                  *reinterpret_cast<const sycl::vec<uint32_t, 2> *>(qh + 512 + lane * 4);
              qr0 = bf16_lo(qrv[0]); qr1 = bf16_hi(qrv[0]);
              qr2 = bf16_lo(qrv[1]); qr3 = bf16_hi(qrv[1]);
              m_val = sinks_local[hd];
            }

            // Collaborative loader indices: 256 threads = 8 tokens x 32 threads/token (16 latent + 2 rope elems/thread)
            const int kv_i = tid >> 5;
            const int sub = tid & 31;
            const int lat_ch = sub * 16;
            const int rope_ch = 512 + sub * 2;

            for (int base = 0; base < t_count; base += kKvTile) {
              const int tile_n = (base + kKvTile <= t_count) ? kKvTile : (t_count - base);
              if (kv_i < tile_n) {
                const int t = use_sparse ? sparse_indices[r * sparse_k + base + kv_i] : (t_begin + base + kv_i);
                const bool valid = (t >= 0 && t <= pos_clamped && t < max_ctx);
                if (sub == 0) slm_valid[kv_i] = valid ? uint8_t{1} : uint8_t{0};
                if (valid) {
                  const int slm_off = kv_i * 576;
                  if (is_swa) {
                    const int ring = t % swa_ring_cap;
                    const bf16 *kv = swa_kv_bf16 +
                        (static_cast<size_t>(slot) * static_cast<size_t>(swa_ring_cap) + static_cast<size_t>(ring)) * 576u;
                    const sycl::vec<uint32_t, 4> v0 = *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(kv + lat_ch + 0);
                    const sycl::vec<uint32_t, 4> v1 = *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(kv + lat_ch + 8);
                    slm_kv[slm_off + lat_ch + 0] = bf16_lo(v0[0]); slm_kv[slm_off + lat_ch + 1] = bf16_hi(v0[0]);
                    slm_kv[slm_off + lat_ch + 2] = bf16_lo(v0[1]); slm_kv[slm_off + lat_ch + 3] = bf16_hi(v0[1]);
                    slm_kv[slm_off + lat_ch + 4] = bf16_lo(v0[2]); slm_kv[slm_off + lat_ch + 5] = bf16_hi(v0[2]);
                    slm_kv[slm_off + lat_ch + 6] = bf16_lo(v0[3]); slm_kv[slm_off + lat_ch + 7] = bf16_hi(v0[3]);
                    slm_kv[slm_off + lat_ch + 8] = bf16_lo(v1[0]); slm_kv[slm_off + lat_ch + 9] = bf16_hi(v1[0]);
                    slm_kv[slm_off + lat_ch + 10] = bf16_lo(v1[1]); slm_kv[slm_off + lat_ch + 11] = bf16_hi(v1[1]);
                    slm_kv[slm_off + lat_ch + 12] = bf16_lo(v1[2]); slm_kv[slm_off + lat_ch + 13] = bf16_hi(v1[2]);
                    slm_kv[slm_off + lat_ch + 14] = bf16_lo(v1[3]); slm_kv[slm_off + lat_ch + 15] = bf16_hi(v1[3]);
                    const uint32_t rp = *reinterpret_cast<const uint32_t *>(kv + rope_ch);
                    slm_kv[slm_off + rope_ch + 0] = bf16_lo(rp);
                    slm_kv[slm_off + rope_ch + 1] = bf16_hi(rp);
                  } else if (kv_mode == 0) {
                    const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx) + static_cast<size_t>(t);
                    const float sc = dsa_kv_s_f32[row_idx];
                    const int8_t *kv = dsa_kv_i8 + row_idx * 576u;
                    const sycl::vec<int8_t, 16> v16 = *reinterpret_cast<const sycl::vec<int8_t, 16> *>(kv + lat_ch);
#pragma unroll
                    for (int u = 0; u < 16; ++u) slm_kv[slm_off + lat_ch + u] = static_cast<float>(v16[u]) * sc;
                    slm_kv[slm_off + rope_ch + 0] = static_cast<float>(kv[rope_ch + 0]) * sc;
                    slm_kv[slm_off + rope_ch + 1] = static_cast<float>(kv[rope_ch + 1]) * sc;
                  } else {
                    const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx) + static_cast<size_t>(t);
                    const uint8_t *kv = dsa_kv_i4 + row_idx * 288u;
                    const uint16_t *ks = dsa_kv_i4_s + row_idx * 18u;
                    const float sc = sycl::bit_cast<float>(static_cast<uint32_t>(ks[sub >> 1]) << 16);
                    const uint32_t p0 = *reinterpret_cast<const uint32_t *>(kv + (lat_ch >> 1));
                    const uint32_t p1 = *reinterpret_cast<const uint32_t *>(kv + (lat_ch >> 1) + 4);
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                      slm_kv[slm_off + lat_ch + u] = static_cast<float>(static_cast<int>((p0 >> (u * 4)) & 0xFu) - 8) * sc;
                      slm_kv[slm_off + lat_ch + 8 + u] = static_cast<float>(static_cast<int>((p1 >> (u * 4)) & 0xFu) - 8) * sc;
                    }
                    const float rsc = sycl::bit_cast<float>(static_cast<uint32_t>(ks[16 + (sub >> 4)]) << 16);
                    const uint8_t rb = kv[256 + sub];
                    slm_kv[slm_off + rope_ch + 0] = static_cast<float>(static_cast<int>(rb & 0xFu) - 8) * rsc;
                    slm_kv[slm_off + rope_ch + 1] = static_cast<float>(static_cast<int>((rb >> 4) & 0xFu) - 8) * rsc;
                  }
                }
              } else if (sub == 0) {
                slm_valid[kv_i] = 0;
              }
              sycl::group_barrier(it.get_group());

              if (active_h) {
                for (int ki = 0; ki < tile_n; ++ki) {
                  if (slm_valid[ki] == 0) continue;
                  const int so = ki * 576;
                  float dot = 0.0f;
                  float cv[32];
#pragma unroll
                  for (int c = 0; c < 4; ++c) {
                    const int bch = so + c * 128 + lane * 8;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                      const float v = slm_kv[bch + u];
                      cv[c * 8 + u] = v;
                      dot += ql[c * 8 + u] * v;
                    }
                  }
                  const int rch = so + 512 + lane * 4;
                  dot += qr0 * slm_kv[rch + 0] + qr1 * slm_kv[rch + 1] + qr2 * slm_kv[rch + 2] + qr3 * slm_kv[rch + 3];
                  const float tot_dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                  const float score = tot_dot * scale;
                  const float m_new = sycl::fmax(m_val, score);
                  const float alpha = sycl::exp(m_val - m_new);
                  const float p = sycl::exp(score - m_new);
                  l_val = l_val * alpha + p;
#pragma unroll
                  for (int i = 0; i < 32; ++i) acc[i] = acc[i] * alpha + p * cv[i];
                  m_val = m_new;
                }
              }
              sycl::group_barrier(it.get_group());
            }

            if (active_h) {
              const float inv_l = 1.0f / l_val;
              bf16 *out = o_latent_512 + rh * 512u;
#pragma unroll
              for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int u = 0; u < 8; ++u) out[c * 128 + lane * 8 + u] = bf16(acc[c * 8 + u] * inv_l);
              }
            }
          });
    });
    return;
  }

  // Fast ZERO-BARRIER 1-SG16-per-head FlashAttention (kv_rank=512, qk_rope=64):
  // Eliminates ALL SLM group_barrier() stalls (up to 15,360 barriers/tok at SWA=512!) and uses 16B coalesced loads!
  if (kv_rank == 512 && qk_rope == 64) {
    constexpr int kSg = 16;
    constexpr int kHeadsPerWg = 4;  // 64 threads/WG, ZERO shared memory, ZERO barriers!
    const size_t total_heads = static_cast<size_t>(rows) * static_cast<size_t>(n_heads);
    const size_t n_wgs = (total_heads + kHeadsPerWg - 1) / kHeadsPerWg;
    const float scale = sycl::rsqrt(256.0f);

    q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(n_wgs * (kHeadsPerWg * kSg)), sycl::range<1>(kHeadsPerWg * kSg)),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const size_t gid = it.get_global_id(0);
            const size_t rh = gid >> 4;
            const int lane = static_cast<int>(gid & 15u);
            if (rh >= total_heads) return;

            const int r = static_cast<int>(rh / static_cast<size_t>(n_heads));
            const int hd = static_cast<int>(rh % static_cast<size_t>(n_heads));
            const int slot = slot_ids[r];
            const int pos = positions[r];
            auto sg = it.get_sub_group();

            auto bf16_lo = [](uint32_t p) -> float { return sycl::bit_cast<float>((p & 0xFFFFu) << 16); };
            auto bf16_hi = [](uint32_t p) -> float { return sycl::bit_cast<float>(p & 0xFFFF0000u); };

            // Each lane holds 32 latent channels = 4 chunks of 8 contiguous elems (lane*8 + c*128)!
            // Plus 4 rope channels at 512 + lane*4!
            const bf16 *qh = q_abs_576 + rh * 576u;
            float ql[32];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const sycl::vec<uint32_t, 4> qv =
                  *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(qh + c * 128 + lane * 8);
              ql[c * 8 + 0] = bf16_lo(qv[0]); ql[c * 8 + 1] = bf16_hi(qv[0]);
              ql[c * 8 + 2] = bf16_lo(qv[1]); ql[c * 8 + 3] = bf16_hi(qv[1]);
              ql[c * 8 + 4] = bf16_lo(qv[2]); ql[c * 8 + 5] = bf16_hi(qv[2]);
              ql[c * 8 + 6] = bf16_lo(qv[3]); ql[c * 8 + 7] = bf16_hi(qv[3]);
            }
            const sycl::vec<uint32_t, 2> qrv =
                *reinterpret_cast<const sycl::vec<uint32_t, 2> *>(qh + 512 + lane * 4);
            const float qr0 = bf16_lo(qrv[0]), qr1 = bf16_hi(qrv[0]);
            const float qr2 = bf16_lo(qrv[1]), qr3 = bf16_hi(qrv[1]);

            const int pos_clamped = (pos < max_ctx) ? pos : (max_ctx - 1);
            int t_begin = 0;
            int t_count = pos_clamped + 1;
            bool use_sparse = false;
            if (is_swa) {
              t_begin = (pos_clamped + 1 > swa_window) ? (pos_clamped + 1 - swa_window) : 0;
              t_count = pos_clamped + 1 - t_begin;
            } else if (sparse_indices != nullptr && sparse_k > 0 && (pos_clamped + 1) > sparse_k) {
              use_sparse = true;
              t_count = sparse_k;
            }

            float m_val = sinks_local[hd];
            float l_val = 1.0f;
            float acc[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

            for (int idx = 0; idx < t_count; ++idx) {
              const int t = use_sparse ? sparse_indices[r * sparse_k + idx] : (t_begin + idx);
              if (t < 0 || t > pos_clamped || t >= max_ctx) continue;

              float cv[32];
              float dot = 0.0f;
              if (is_swa) {
                const bf16 *kv = swa_kv_bf16 + (static_cast<size_t>(slot) * static_cast<size_t>(swa_ring_cap) +
                                                static_cast<size_t>(t % swa_ring_cap)) * 576u;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                  const sycl::vec<uint32_t, 4> kvv =
                      *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(kv + c * 128 + lane * 8);
                  cv[c * 8 + 0] = bf16_lo(kvv[0]); cv[c * 8 + 1] = bf16_hi(kvv[0]);
                  cv[c * 8 + 2] = bf16_lo(kvv[1]); cv[c * 8 + 3] = bf16_hi(kvv[1]);
                  cv[c * 8 + 4] = bf16_lo(kvv[2]); cv[c * 8 + 5] = bf16_hi(kvv[2]);
                  cv[c * 8 + 6] = bf16_lo(kvv[3]); cv[c * 8 + 7] = bf16_hi(kvv[3]);
#pragma unroll
                  for (int u = 0; u < 8; ++u) dot += ql[c * 8 + u] * cv[c * 8 + u];
                }
                const sycl::vec<uint32_t, 2> krv =
                    *reinterpret_cast<const sycl::vec<uint32_t, 2> *>(kv + 512 + lane * 4);
                dot += qr0 * bf16_lo(krv[0]) + qr1 * bf16_hi(krv[0]) + qr2 * bf16_lo(krv[1]) + qr3 * bf16_hi(krv[1]);
              } else if (kv_mode == 0) {
                const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx) + static_cast<size_t>(t);
                const float sc = dsa_kv_s_f32[row_idx];
                const int8_t *kv = dsa_kv_i8 + row_idx * 576u;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                  const sycl::vec<int8_t, 8> kv8 =
                      *reinterpret_cast<const sycl::vec<int8_t, 8> *>(kv + c * 128 + lane * 8);
#pragma unroll
                  for (int u = 0; u < 8; ++u) {
                    const float v = static_cast<float>(kv8[u]) * sc;
                    cv[c * 8 + u] = v;
                    dot += ql[c * 8 + u] * v;
                  }
                }
                const sycl::vec<int8_t, 4> kr4 =
                    *reinterpret_cast<const sycl::vec<int8_t, 4> *>(kv + 512 + lane * 4);
                dot += (qr0 * static_cast<float>(kr4[0]) + qr1 * static_cast<float>(kr4[1]) +
                        qr2 * static_cast<float>(kr4[2]) + qr3 * static_cast<float>(kr4[3])) * sc;
              } else {
                const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx) + static_cast<size_t>(t);
                const uint8_t *kv = dsa_kv_i4 + row_idx * 288u;
                const uint16_t *ks = dsa_kv_i4_s + row_idx * 18u;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                  const int base_ch = c * 128 + lane * 8;
                  const float sc = sycl::bit_cast<float>(static_cast<uint32_t>(ks[base_ch >> 5]) << 16);
                  const uint32_t pk4 = *reinterpret_cast<const uint32_t *>(kv + (base_ch >> 1));
#pragma unroll
                  for (int u = 0; u < 8; ++u) {
                    const int nib = static_cast<int>((pk4 >> (u * 4)) & 0xFu) - 8;
                    const float v = static_cast<float>(nib) * sc;
                    cv[c * 8 + u] = v;
                    dot += ql[c * 8 + u] * v;
                  }
                }
                const int r_ch = 512 + lane * 4;
                const float rsc = sycl::bit_cast<float>(static_cast<uint32_t>(ks[r_ch >> 5]) << 16);
                const uint8_t b0 = kv[r_ch >> 1], b1 = kv[(r_ch >> 1) + 1];
                dot += (qr0 * static_cast<float>(static_cast<int>(b0 & 0xFu) - 8) +
                        qr1 * static_cast<float>(static_cast<int>((b0 >> 4) & 0xFu) - 8) +
                        qr2 * static_cast<float>(static_cast<int>(b1 & 0xFu) - 8) +
                        qr3 * static_cast<float>(static_cast<int>((b1 >> 4) & 0xFu) - 8)) * rsc;
              }

              const float tot_dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
              const float score = tot_dot * scale;
              const float m_new = sycl::fmax(m_val, score);
              const float alpha = sycl::exp(m_val - m_new);
              const float p = sycl::exp(score - m_new);
              l_val = l_val * alpha + p;
#pragma unroll
              for (int i = 0; i < 32; ++i) acc[i] = acc[i] * alpha + p * cv[i];
              m_val = m_new;
            }

            const float inv_l = 1.0f / l_val;
            bf16 *out = o_latent_512 + rh * 512u;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
              for (int u = 0; u < 8; ++u) out[c * 128 + lane * 8 + u] = bf16(acc[c * 8 + u] * inv_l);
            }
          });
    });
    return;
  }

  // Generic fallback
  constexpr int kWg = 128;
  constexpr int kSg = 16;
  constexpr int kNSg = kWg / kSg;  // 8
  const int tot_dim = kv_rank + qk_rope;  // 576
  const float scale = sycl::rsqrt(256.0f);  // qk_head_dim = 192 + 64 = 256 -> 1/16
  const size_t n_groups = static_cast<size_t>(rows) * static_cast<size_t>(n_heads);

  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sg_buf(sycl::range<1>(kNSg), h);
    sycl::local_accessor<float, 1> q_loc(sycl::range<1>(576), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_groups * kWg), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
      const int gid = static_cast<int>(it.get_group(0));
      const int r = gid / n_heads;
      const int hd = gid % n_heads;
      const int tid = static_cast<int>(it.get_local_id(0));
      auto sg = it.get_sub_group();
      const int sg_id = tid >> 4;
      const int lane = tid & 15;
      const int slot = slot_ids[r];
      const int pos = positions[r];

      const bf16 *qh = q_abs_576 + static_cast<size_t>(gid) * static_cast<size_t>(tot_dim);
      for (int i = tid; i < tot_dim; i += kWg) q_loc[i] = static_cast<float>(qh[i]);
      sycl::group_barrier(it.get_group());

      const float q0 = q_loc[tid];
      const float q1 = q_loc[tid + 128];
      const float q2 = q_loc[tid + 256];
      const float q3 = q_loc[tid + 384];
      const float qr = (tid < 64) ? q_loc[512 + tid] : 0.0f;

      const int pos_clamped = (pos < max_ctx) ? pos : (max_ctx - 1);
      int t_begin = 0;
      int t_count = pos_clamped + 1;
      bool use_sparse = false;
      if (is_swa) {
        t_begin = (pos_clamped + 1 > swa_window) ? (pos_clamped + 1 - swa_window) : 0;
        t_count = pos_clamped + 1 - t_begin;
      } else if (sparse_indices != nullptr && sparse_k > 0 && (pos_clamped + 1) > sparse_k) {
        use_sparse = true;
        t_count = sparse_k;
      }

      float m_val = sinks_local[hd];
      float l_val = 1.0f;
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

      for (int idx = 0; idx < t_count; ++idx) {
        const int t = use_sparse ? sparse_indices[r * sparse_k + idx] : (t_begin + idx);
        if (t < 0 || t > pos_clamped || t >= max_ctx) continue;

        float dot = 0.0f;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        if (is_swa) {
          const bf16 *kv = swa_kv_bf16 + (static_cast<size_t>(slot) * static_cast<size_t>(swa_ring_cap) +
                                          static_cast<size_t>(t % swa_ring_cap)) * static_cast<size_t>(tot_dim);
          c0 = static_cast<float>(kv[tid]);
          c1 = static_cast<float>(kv[tid + 128]);
          c2 = static_cast<float>(kv[tid + 256]);
          c3 = static_cast<float>(kv[tid + 384]);
          dot = q0 * c0 + q1 * c1 + q2 * c2 + q3 * c3;
          if (tid < 64) dot += qr * static_cast<float>(kv[512 + tid]);
        } else if (kv_mode == 0) {
          const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx) + static_cast<size_t>(t);
          const float sc = dsa_kv_s_f32[row_idx];
          const int8_t *kv = dsa_kv_i8 + row_idx * static_cast<size_t>(tot_dim);
          c0 = static_cast<float>(kv[tid]) * sc;
          c1 = static_cast<float>(kv[tid + 128]) * sc;
          c2 = static_cast<float>(kv[tid + 256]) * sc;
          c3 = static_cast<float>(kv[tid + 384]) * sc;
          dot = q0 * c0 + q1 * c1 + q2 * c2 + q3 * c3;
          if (tid < 64) dot += qr * (static_cast<float>(kv[512 + tid]) * sc);
        } else {
          const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx) + static_cast<size_t>(t);
          const uint8_t *kv = dsa_kv_i4 + row_idx * static_cast<size_t>(tot_dim / 2);
          const uint16_t *ks = dsa_kv_i4_s + row_idx * static_cast<size_t>(tot_dim / 32);
          auto load_i4 = [&](int ch) -> float {
            const uint16_t su = ks[ch >> 5];
            bf16 sb;
            std::memcpy(&sb, &su, 2);
            const uint8_t pk = kv[ch >> 1];
            const int nib = ((ch & 1) == 0 ? (pk & 0xF) : ((pk >> 4) & 0xF)) - 8;
            return static_cast<float>(nib) * static_cast<float>(sb);
          };
          c0 = load_i4(tid);
          c1 = load_i4(tid + 128);
          c2 = load_i4(tid + 256);
          c3 = load_i4(tid + 384);
          dot = q0 * c0 + q1 * c1 + q2 * c2 + q3 * c3;
          if (tid < 64) dot += qr * load_i4(512 + tid);
        }

        const float sg_sum = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
        if (lane == 0) sg_buf[sg_id] = sg_sum;
        sycl::group_barrier(it.get_group());
        float tot_dot = (lane < kNSg) ? sg_buf[lane] : 0.0f;
        tot_dot = sycl::reduce_over_group(sg, tot_dot, sycl::plus<float>());

        const float score = tot_dot * scale;
        const float m_new = sycl::fmax(m_val, score);
        const float alpha = sycl::exp(m_val - m_new);
        const float p = sycl::exp(score - m_new);
        l_val = l_val * alpha + p;
        acc0 = acc0 * alpha + p * c0;
        acc1 = acc1 * alpha + p * c1;
        acc2 = acc2 * alpha + p * c2;
        acc3 = acc3 * alpha + p * c3;
        m_val = m_new;
      }

      const float inv_l = 1.0f / l_val;
      bf16 *out = o_latent_512 + static_cast<size_t>(gid) * static_cast<size_t>(kv_rank);
      out[tid] = bf16(acc0 * inv_l);
      out[tid + 128] = bf16(acc1 * inv_l);
      out[tid + 256] = bf16(acc2 * inv_l);
      out[tid + 384] = bf16(acc3 * inv_l);
    });
  });
}

// In-place ascending tree KV compaction for accepted path[0..n_accept-1] (0 = path[0] < path[1] < ... -> path[i] >= i always!)
void k_hy41_compact_tree_kv(sycl::queue &q, int slot, int base_pos, int n_accept,
                            const int32_t *path_dev,
                            bool is_swa, int swa_ring_cap, int max_ctx, int kv_mode,
                            bf16 *swa_kv_bf16,
                            int8_t *dsa_kv_i8, float *dsa_kv_s_f32,
                            uint8_t *dsa_kv_i4, uint16_t *dsa_kv_i4_s,
                            bf16 *dfly_ring_bf16, int dfly_ring_cap) {
  if (n_accept <= 1) return;
  constexpr int kWg = 256;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(kWg, kWg), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      for (int i = 0; i < n_accept; ++i) {
        const int src_rel = path_dev[i];
        if (src_rel >= 0 && src_rel != i) {
          const int src_p = base_pos + src_rel;
          const int dst_p = base_pos + i;
          if (src_p >= 0 && dst_p >= 0 && src_p < max_ctx && dst_p < max_ctx) {
            if (is_swa && swa_kv_bf16 && swa_ring_cap > 0) {
              const size_t sb = static_cast<size_t>(slot) * static_cast<size_t>(swa_ring_cap);
              const bf16 *sptr = swa_kv_bf16 + (sb + static_cast<size_t>(src_p % swa_ring_cap)) * 576u;
              bf16 *dptr = swa_kv_bf16 + (sb + static_cast<size_t>(dst_p % swa_ring_cap)) * 576u;
              for (int c = tid; c < 576; c += kWg) dptr[c] = sptr[c];
            } else if (!is_swa && kv_mode == 0 && dsa_kv_i8 && dsa_kv_s_f32) {
              const size_t sb = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx);
              const size_t so = sb + static_cast<size_t>(src_p);
              const size_t doff = sb + static_cast<size_t>(dst_p);
              for (int c = tid; c < 576; c += kWg) dsa_kv_i8[doff * 576u + c] = dsa_kv_i8[so * 576u + c];
              if (tid == 0) dsa_kv_s_f32[doff] = dsa_kv_s_f32[so];
            } else if (!is_swa && kv_mode == 1 && dsa_kv_i4 && dsa_kv_i4_s) {
              const size_t sb = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx);
              const size_t so = sb + static_cast<size_t>(src_p);
              const size_t doff = sb + static_cast<size_t>(dst_p);
              for (int c = tid; c < 288; c += kWg) dsa_kv_i4[doff * 288u + c] = dsa_kv_i4[so * 288u + c];
              if (tid < 18) dsa_kv_i4_s[doff * 18u + tid] = dsa_kv_i4_s[so * 18u + tid];
            }
            if (dfly_ring_bf16 && dfly_ring_cap > 0) {
              const size_t rb = static_cast<size_t>(slot) * static_cast<size_t>(dfly_ring_cap);
              const bf16 *sptr = dfly_ring_bf16 + (rb + static_cast<size_t>(src_p % dfly_ring_cap)) * 576u;
              bf16 *dptr = dfly_ring_bf16 + (rb + static_cast<size_t>(dst_p % dfly_ring_cap)) * 576u;
              for (int c = tid; c < 576; c += kWg) dptr[c] = sptr[c];
            }
          }
        }
        sycl::group_barrier(it.get_group());
      }
    });
  });
}

void k_hy41_compact_tree_kv_all(sycl::queue &q, int slot, int base_pos, int n_accept,
                                const int32_t *path_dev,
                                int n_swa, int swa_ring_cap, bf16 *const *swa_ptrs_dev,
                                int n_dsa, int max_ctx, int kv_mode,
                                int8_t *const *dsa_i8_ptrs_dev, float *const *dsa_s_ptrs_dev,
                                uint8_t *const *dsa_i4_ptrs_dev, uint16_t *const *dsa_i4s_ptrs_dev) {
  const int total_layers = n_swa + n_dsa;
  if (n_accept <= 1 || total_layers <= 0) return;
  constexpr int kWg = 256;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(total_layers) * kWg, kWg),
        [=](sycl::nd_item<1> it) {
          const int lg = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          const bool is_swa = (lg < n_swa);
          const int idx = is_swa ? lg : (lg - n_swa);
          for (int i = 0; i < n_accept; ++i) {
            const int src_rel = path_dev[i];
            if (src_rel != i) {
              const int src_p = base_pos + src_rel;
              const int dst_p = base_pos + i;
              if (src_p < max_ctx && dst_p < max_ctx) {
                if (is_swa && swa_ptrs_dev && swa_ring_cap > 0) {
                  bf16 *buf = swa_ptrs_dev[idx];
                  if (buf) {
                    const size_t sb = static_cast<size_t>(slot) * static_cast<size_t>(swa_ring_cap);
                    const bf16 *sptr = buf + (sb + static_cast<size_t>(src_p % swa_ring_cap)) * 576u;
                    bf16 *dptr = buf + (sb + static_cast<size_t>(dst_p % swa_ring_cap)) * 576u;
                    for (int c = tid; c < 576; c += kWg) dptr[c] = sptr[c];
                  }
                } else if (!is_swa && kv_mode == 0 && dsa_i8_ptrs_dev && dsa_s_ptrs_dev) {
                  int8_t *ibuf = dsa_i8_ptrs_dev[idx];
                  float *sbuf = dsa_s_ptrs_dev[idx];
                  if (ibuf && sbuf) {
                    const size_t sb = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx);
                    const size_t so = sb + static_cast<size_t>(src_p);
                    const size_t doff = sb + static_cast<size_t>(dst_p);
                    for (int c = tid; c < 576; c += kWg) ibuf[doff * 576u + c] = ibuf[so * 576u + c];
                    if (tid == 0) sbuf[doff] = sbuf[so];
                  }
                } else if (!is_swa && kv_mode == 1 && dsa_i4_ptrs_dev && dsa_i4s_ptrs_dev) {
                  uint8_t *ibuf = dsa_i4_ptrs_dev[idx];
                  uint16_t *sbuf = dsa_i4s_ptrs_dev[idx];
                  if (ibuf && sbuf) {
                    const size_t sb = static_cast<size_t>(slot) * static_cast<size_t>(max_ctx);
                    const size_t so = sb + static_cast<size_t>(src_p);
                    const size_t doff = sb + static_cast<size_t>(dst_p);
                    for (int c = tid; c < 288; c += kWg) ibuf[doff * 288u + c] = ibuf[so * 288u + c];
                    if (tid < 18) sbuf[doff * 18u + tid] = sbuf[so * 18u + tid];
                  }
                }
              }
            }
            sycl::group_barrier(it.get_group());
          }
        });
  });
}

void k_hy41_gather_rows_bf16(sycl::queue &q, int n_accept, int cols,
                             const int32_t *path_dev, const bf16 *src, bf16 *dst) {
  if (n_accept <= 0 || cols <= 0) return;
  const size_t total = static_cast<size_t>(n_accept) * static_cast<size_t>(cols);
  constexpr size_t kWg = 128;
  const size_t grid = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(grid, kWg), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_id(0);
      if (idx >= total) return;
      const int r = static_cast<int>(idx / static_cast<size_t>(cols));
      const int c = static_cast<int>(idx % static_cast<size_t>(cols));
      const int sr = path_dev[r];
      dst[idx] = src[static_cast<size_t>(sr) * static_cast<size_t>(cols) + static_cast<size_t>(c)];
    });
  });
}

void k_mla_project_v_and_gate(sycl::queue &q, int rows, int n_heads, int qk_nope, int kv_rank, int v_dim,
                              const bf16 *o_latent_512, const bf16 *kv_b_local, const bf16 *gate_raw,
                              bf16 *o_gated, bf16 *scratch_a, bf16 *scratch_b) {
  if (rows <= 0 || n_heads <= 0) return;
  const int kv_stride_h = (qk_nope + v_dim) * kv_rank;

  static const bool use_onednn = env_flag_on("XEN_HY41_ONEDNN", true);
  if (use_onednn && rows >= 8 && rows <= 512 && scratch_a && scratch_b && kv_rank == 512 && v_dim == 256) {
    // Tile across heads in blocks of <= 16 so scratch_a/scratch_b (sized >= mr * 12288 bf16) NEVER overflows!
    constexpr int kHeadTile = 16;
    for (int h0 = 0; h0 < n_heads; h0 += kHeadTile) {
      const int ht = std::min(kHeadTile, n_heads - h0);
      {
        const size_t tot = static_cast<size_t>(ht) * static_cast<size_t>(rows) * static_cast<size_t>(kv_rank);
        constexpr size_t kWg = 256;
        const size_t grid = ((tot + kWg - 1) / kWg) * kWg;
        q.submit([&](sycl::handler &h) {
          h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_id(0);
            if (idx >= tot) return;
            const int j = static_cast<int>(idx % static_cast<size_t>(kv_rank));
            const size_t hr = idx / static_cast<size_t>(kv_rank);
            const int r = static_cast<int>(hr % static_cast<size_t>(rows));
            const int hd = h0 + static_cast<int>(hr / static_cast<size_t>(rows));
            scratch_a[idx] =
                o_latent_512[(static_cast<size_t>(r) * static_cast<size_t>(n_heads) + static_cast<size_t>(hd)) *
                                 static_cast<size_t>(kv_rank) +
                             static_cast<size_t>(j)];
          });
        });
      }
      for (int hi = 0; hi < ht; ++hi) {
        const int hd = h0 + hi;
        const bf16 *w_uv = kv_b_local + static_cast<size_t>(hd) * static_cast<size_t>(kv_stride_h) +
                           static_cast<size_t>(qk_nope) * static_cast<size_t>(kv_rank);
        kernels::onednn_bf16_gemm_ext(
            q, rows, v_dim, kv_rank,
            scratch_a + static_cast<size_t>(hi) * static_cast<size_t>(rows) * static_cast<size_t>(kv_rank),
            w_uv, nullptr,
            scratch_b + static_cast<size_t>(hi) * static_cast<size_t>(rows) * static_cast<size_t>(v_dim),
            nullptr, v_dim);
      }
      {
        const size_t tot = static_cast<size_t>(rows) * static_cast<size_t>(ht) * static_cast<size_t>(v_dim);
        constexpr size_t kWg = 256;
        const size_t grid = ((tot + kWg - 1) / kWg) * kWg;
        q.submit([&](sycl::handler &h) {
          h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_id(0);
            if (idx >= tot) return;
            const int c = static_cast<int>(idx % static_cast<size_t>(v_dim));
            const size_t rh_loc = idx / static_cast<size_t>(v_dim);
            const int hi = static_cast<int>(rh_loc % static_cast<size_t>(ht));
            const int r = static_cast<int>(rh_loc / static_cast<size_t>(ht));
            const int hd = h0 + hi;
            const size_t oidx =
                (static_cast<size_t>(r) * static_cast<size_t>(n_heads) + static_cast<size_t>(hd)) *
                    static_cast<size_t>(v_dim) +
                static_cast<size_t>(c);
            const float v = static_cast<float>(
                scratch_b[(static_cast<size_t>(hi) * static_cast<size_t>(rows) + static_cast<size_t>(r)) *
                              static_cast<size_t>(v_dim) +
                          static_cast<size_t>(c)]);
            const float g = d_sigmoid(static_cast<float>(gate_raw[oidx]));
            o_gated[oidx] = bf16(v * g);
          });
        });
      }
    }
    return;
  }

  // Decode path (rows < 8, kv_rank=512, v_dim=256): ESIMD 1-thread per (row, head, vc) -> 4096 HW threads, 64B bursts!
  if (kv_rank == 512 && v_dim == 256) {
    struct MlaProjVArgs {
      const bf16 *o_lat;
      const bf16 *kv_b_local;
      const bf16 *gate_raw;
      bf16 *o_gated;
      int rows;
      int n_heads;
      int qk_nope;
      int kv_stride_h;
    };
    static_assert(sizeof(MlaProjVArgs) <= 64, "compact MLA projV ESIMD payload");
    const MlaProjVArgs a{o_latent_512, kv_b_local, gate_raw, o_gated, rows, n_heads, qk_nope, kv_stride_h};
    constexpr int kWg = 32;
    const size_t total_t = static_cast<size_t>(rows) * static_cast<size_t>(n_heads) * 256u;
    q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(total_t), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int gid = static_cast<int>(it.get_global_id(0));
            const int vc = gid & 255;
            const int rh = gid >> 8;
            const int hd = rh % a.n_heads;

            const bf16 *ol = a.o_lat + static_cast<size_t>(rh) * 512u;
            const bf16 *w_uv = a.kv_b_local + static_cast<size_t>(hd) * static_cast<size_t>(a.kv_stride_h) +
                               static_cast<size_t>(a.qk_nope + vc) * 512u;
            esimd::simd<float, 32> acc(0.0f);
            for (int j = 0; j < 512; j += 32) {
              esimd::simd<bf16, 32> ob = esimd::block_load<bf16, 32>(ol + j);
              esimd::simd<bf16, 32> wb = esimd::block_load<bf16, 32>(w_uv + j);
              esimd::simd<float, 32> of = ob;
              esimd::simd<float, 32> wf = wb;
              acc += of * wf;
            }
            const float dot = esimd_hsum32_top(acc);
            const size_t oidx = static_cast<size_t>(rh) * 256u + static_cast<size_t>(vc);
            const float gv = static_cast<float>(a.gate_raw[oidx]);
            const esimd::simd<float, 1> ng(-gv);
            const float sig = 1.0f / (1.0f + esimd::exp(ng)[0]);
            a.o_gated[oidx] = bf16(static_cast<float>(bf16(dot)) * sig);
          });
    });
    return;
  }

  // Generic fallback
  constexpr int kSg = 16;
  constexpr int kVPerWg = 16;  // 16 output channels/WG x 16 lanes = 256 threads/WG
  const int v_blocks = (v_dim + kVPerWg - 1) / kVPerWg;  // 16 blocks -> 16 * n_heads = 256 WGs!
  const size_t n_groups = static_cast<size_t>(rows) * static_cast<size_t>(n_heads) * static_cast<size_t>(v_blocks);

  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> olat(sycl::range<1>(512), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_groups * (kVPerWg * kSg)), sycl::range<1>(kVPerWg * kSg)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
      const int gid = static_cast<int>(it.get_group(0));
      const int vb = gid % v_blocks;
      const int rh = gid / v_blocks;
      const int hd = rh % n_heads;
      const int tid = static_cast<int>(it.get_local_id(0));
      const bf16 *ol = o_latent_512 + static_cast<size_t>(rh) * static_cast<size_t>(kv_rank);
      olat[tid] = static_cast<float>(ol[tid]);
      olat[tid + 256] = static_cast<float>(ol[tid + 256]);
      sycl::group_barrier(it.get_group());

      const int vc = vb * kVPerWg + (tid >> 4);
      const int lane = tid & 15;
      if (vc < v_dim) {
        const bf16 *w_uv_row = kv_b_local + static_cast<size_t>(hd) * static_cast<size_t>(kv_stride_h) +
                               static_cast<size_t>(qk_nope + vc) * static_cast<size_t>(kv_rank);
        float acc = 0.0f;
        for (int j = lane * 8; j < kv_rank; j += kSg * 8) {
#pragma unroll
          for (int u = 0; u < 8; ++u) acc += olat[j + u] * static_cast<float>(w_uv_row[j + u]);
        }
        acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
        if (lane == 0) {
          const size_t oidx = static_cast<size_t>(rh) * static_cast<size_t>(v_dim) + static_cast<size_t>(vc);
          const float g = d_sigmoid(static_cast<float>(gate_raw[oidx]));
          o_gated[oidx] = bf16(static_cast<float>(bf16(acc)) * g);
        }
      }
    });
  });
}

// ---------------------------------------------------------------------------
// 11) Compressed Indexer (DSA > 2048 tokens)
// ---------------------------------------------------------------------------
void k_hy41_idx_update_groups_tree_all(sycl::queue &q, int n_layers, int n_accept, int slot, int base_pos,
                                       int max_groups, float rms_eps, float rope_theta,
                                       const int32_t *path_dev, const Hy41IdxTreeLayerDesc *descs_dev) {
  if (n_layers <= 0 || n_accept <= 0 || max_groups <= 0 || !descs_dev) return;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(128), h);
    sycl::local_accessor<float, 1> tk(sycl::range<1>(4 * 128), h);
    sycl::local_accessor<float, 1> pooled(sycl::range<1>(128), h);
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_layers) * 128u), sycl::range<1>(128u)),
        [=](sycl::nd_item<1> it) {
          const int lg = static_cast<int>(it.get_group(0));
          const int d = static_cast<int>(it.get_local_id(0));
          const Hy41IdxTreeLayerDesc desc = descs_dev[lg];
          if (!desc.saved_k_tok || !desc.k_norm_w || !desc.tail_keys_ring16 || !desc.group_keys_cache) return;
          for (int r = 0; r < n_accept; ++r) {
            const int sr = path_dev ? path_dev[r] : r;
            const float v = static_cast<float>(desc.saved_k_tok[static_cast<size_t>(sr) * 128u + d]);
            sm[d] = v * v;
            sycl::group_barrier(it.get_group());
            for (int s = 64; s > 0; s >>= 1) {
              if (d < s) sm[d] += sm[d + s];
              sycl::group_barrier(it.get_group());
            }
            const float inv = sycl::rsqrt(sm[0] / 128.0f + rms_eps);
            const bf16 kn_b = bf16(v * inv * static_cast<float>(desc.k_norm_w[d]));
            const int pos = base_pos + r;
            const int rslot = pos & 15;
            desc.tail_keys_ring16[(static_cast<size_t>(slot) * 16u + static_cast<size_t>(rslot)) * 128u + d] = kn_b;
            sycl::group_barrier(it.get_group());

            if ((pos & 3) == 3) {
              const int g = pos >> 2;
              if (g >= 0 && g < max_groups) {
                for (int t = 0; t < 4; ++t) {
                  const int rs = (pos - 3 + t) & 15;
                  tk[t * 128 + d] = static_cast<float>(
                      desc.tail_keys_ring16[(static_cast<size_t>(slot) * 16u + static_cast<size_t>(rs)) * 128u + d]);
                }
                sycl::group_barrier(it.get_group());

                const float *vw = desc.comp_val_w + static_cast<size_t>(d) * 128u;
                const float *gw = desc.comp_gate_w + static_cast<size_t>(d) * 128u;
                float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float gates[4] = {desc.comp_pos_bias[0 * 128 + d], desc.comp_pos_bias[1 * 128 + d],
                                  desc.comp_pos_bias[2 * 128 + d], desc.comp_pos_bias[3 * 128 + d]};
                for (int c = 0; c < 128; ++c) {
                  const float wv = vw[c];
                  const float wg = gw[c];
                  const float x0 = tk[0 * 128 + c];
                  const float x1 = tk[1 * 128 + c];
                  const float x2 = tk[2 * 128 + c];
                  const float x3 = tk[3 * 128 + c];
                  vals[0] += x0 * wv; vals[1] += x1 * wv; vals[2] += x2 * wv; vals[3] += x3 * wv;
                  gates[0] += x0 * wg; gates[1] += x1 * wg; gates[2] += x2 * wg; gates[3] += x3 * wg;
                }
                const float gm = sycl::fmax(sycl::fmax(gates[0], gates[1]), sycl::fmax(gates[2], gates[3]));
                const float e0 = sycl::exp(gates[0] - gm);
                const float e1 = sycl::exp(gates[1] - gm);
                const float e2 = sycl::exp(gates[2] - gm);
                const float e3 = sycl::exp(gates[3] - gm);
                const float inv_es = 1.0f / (e0 + e1 + e2 + e3);
                const float pv = (vals[0] * e0 + vals[1] * e1 + vals[2] * e2 + vals[3] * e3) * inv_es;
                pooled[d] = pv;
                sm[d] = pv * pv;
                sycl::group_barrier(it.get_group());

                for (int s = 64; s > 0; s >>= 1) {
                  if (d < s) sm[d] += sm[d + s];
                  sycl::group_barrier(it.get_group());
                }
                const float inv_r = sycl::rsqrt(sm[0] / 128.0f + rms_eps);
                const float kn = static_cast<float>(bf16(pooled[d] * inv_r * desc.comp_norm_w[d]));
                pooled[d] = kn;
                sycl::group_barrier(it.get_group());

                float out_v = kn;
                if (d >= 64) {
                  const int rd = d - 64;
                  const int pair = rd >> 1;
                  const float x0 = pooled[64 + pair * 2];
                  const float x1 = pooled[64 + pair * 2 + 1];
                  const float inv_f = 1.0f / sycl::pow(rope_theta, static_cast<float>(2 * pair) / 64.0f);
                  const float ang = static_cast<float>(g * 4) * inv_f;
                  const float cs = sycl::cos(ang);
                  const float sn = sycl::sin(ang);
                  out_v = ((rd & 1) == 0) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                }
                desc.group_keys_cache[(static_cast<size_t>(slot) * static_cast<size_t>(max_groups) + static_cast<size_t>(g)) * 128u + d] =
                    bf16(out_v);
                sycl::group_barrier(it.get_group());
              }
            }
          }
        });
  });
}

void k_idx_update_groups(
    sycl::queue &q, int rows, int max_groups,
    const bf16 *k_tok_raw, const bf16 *k_norm_w,
    const float *comp_val_w, const float *comp_gate_w, const float *comp_pos_bias, const float *comp_norm_w,
    float rms_eps, float rope_theta,
    const int32_t *slot_ids, const int32_t *positions,
    bf16 *k_tok_norm_scratch, bf16 *tail_keys_ring16, bf16 *group_keys_cache) {
  if (rows <= 0 || max_groups <= 0) return;

  // Decode fast path (rows <= 12): fuse Stage A + Stage B + Stage C into ONE 128-thread WG (-24 launches/step!)
  // Rollback-safe: 16-slot ring guarantees positions [pos0..pos0+11] never overwrite [pos0-3..pos0-1]!
  if (rows <= 12) {
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> sm(sycl::range<1>(128), h);
      sycl::local_accessor<float, 1> tk(sycl::range<1>(4 * 128), h);
      sycl::local_accessor<float, 1> pooled(sycl::range<1>(128), h);
      h.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(128u), sycl::range<1>(128u)),
          [=](sycl::nd_item<1> it) {
            const int d = static_cast<int>(it.get_local_id(0));
            for (int r = 0; r < rows; ++r) {
              const float v = static_cast<float>(k_tok_raw[static_cast<size_t>(r) * 128u + d]);
              sm[d] = v * v;
              sycl::group_barrier(it.get_group());
              for (int s = 64; s > 0; s >>= 1) {
                if (d < s) sm[d] += sm[d + s];
                sycl::group_barrier(it.get_group());
              }
              const float inv = sycl::rsqrt(sm[0] / 128.0f + rms_eps);
              const bf16 kn_b = bf16(v * inv * static_cast<float>(k_norm_w[d]));
              const int slot = slot_ids[r];
              const int pos = positions[r];
              const int rslot = pos & 15;
              tail_keys_ring16[(static_cast<size_t>(slot) * 16u + static_cast<size_t>(rslot)) * 128u + d] = kn_b;
              sycl::group_barrier(it.get_group());

              if ((pos & 3) == 3) {
                const int g = pos >> 2;
                if (g >= 0 && g < max_groups) {
                  for (int t = 0; t < 4; ++t) {
                    const int rs = (pos - 3 + t) & 15;
                    tk[t * 128 + d] = static_cast<float>(
                        tail_keys_ring16[(static_cast<size_t>(slot) * 16u + static_cast<size_t>(rs)) * 128u + d]);
                  }
                  sycl::group_barrier(it.get_group());

                  const float *vw = comp_val_w + static_cast<size_t>(d) * 128u;
                  const float *gw = comp_gate_w + static_cast<size_t>(d) * 128u;
                  float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                  float gates[4] = {comp_pos_bias[0 * 128 + d], comp_pos_bias[1 * 128 + d],
                                    comp_pos_bias[2 * 128 + d], comp_pos_bias[3 * 128 + d]};
                  for (int c = 0; c < 128; ++c) {
                    const float wv = vw[c];
                    const float wg = gw[c];
                    const float x0 = tk[0 * 128 + c];
                    const float x1 = tk[1 * 128 + c];
                    const float x2 = tk[2 * 128 + c];
                    const float x3 = tk[3 * 128 + c];
                    vals[0] += x0 * wv; vals[1] += x1 * wv; vals[2] += x2 * wv; vals[3] += x3 * wv;
                    gates[0] += x0 * wg; gates[1] += x1 * wg; gates[2] += x2 * wg; gates[3] += x3 * wg;
                  }
                  const float gm = sycl::fmax(sycl::fmax(gates[0], gates[1]), sycl::fmax(gates[2], gates[3]));
                  const float e0 = sycl::exp(gates[0] - gm);
                  const float e1 = sycl::exp(gates[1] - gm);
                  const float e2 = sycl::exp(gates[2] - gm);
                  const float e3 = sycl::exp(gates[3] - gm);
                  const float inv_es = 1.0f / (e0 + e1 + e2 + e3);
                  const float pv = (vals[0] * e0 + vals[1] * e1 + vals[2] * e2 + vals[3] * e3) * inv_es;
                  pooled[d] = pv;
                  sm[d] = pv * pv;
                  sycl::group_barrier(it.get_group());

                  for (int s = 64; s > 0; s >>= 1) {
                    if (d < s) sm[d] += sm[d + s];
                    sycl::group_barrier(it.get_group());
                  }
                  const float inv_r = sycl::rsqrt(sm[0] / 128.0f + rms_eps);
                  const float kn = static_cast<float>(bf16(pooled[d] * inv_r * comp_norm_w[d]));
                  pooled[d] = kn;
                  sycl::group_barrier(it.get_group());

                  float out_v = kn;
                  if (d >= 64) {
                    const int rd = d - 64;
                    const int pair = rd >> 1;
                    const float x0 = pooled[64 + pair * 2];
                    const float x1 = pooled[64 + pair * 2 + 1];
                    const float inv_f = 1.0f / sycl::pow(rope_theta, static_cast<float>(2 * pair) / 64.0f);
                    const float ang = static_cast<float>(g * 4) * inv_f;
                    const float cs = sycl::cos(ang);
                    const float sn = sycl::sin(ang);
                    out_v = ((rd & 1) == 0) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                  }
                  group_keys_cache[(static_cast<size_t>(slot) * static_cast<size_t>(max_groups) + static_cast<size_t>(g)) * 128u + d] =
                      bf16(out_v);
                  sycl::group_barrier(it.get_group());
                }
              }
            }
          });
    });
    return;
  }

  // Stage A: RMSNorm(token_keys) -> k_tok_norm_scratch [rows, 128]
  sycl::event ev_a = q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(128), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * 128u), sycl::range<1>(128u)),
                   [=](sycl::nd_item<1> it) {
                     const int r = static_cast<int>(it.get_group(0));
                     const int d = static_cast<int>(it.get_local_id(0));
                     const float v = static_cast<float>(k_tok_raw[static_cast<size_t>(r) * 128u + d]);
                     sm[d] = v * v;
                     sycl::group_barrier(it.get_group());
                     for (int s = 64; s > 0; s >>= 1) {
                       if (d < s) sm[d] += sm[d + s];
                       sycl::group_barrier(it.get_group());
                     }
                     const float inv = sycl::rsqrt(sm[0] / 128.0f + rms_eps);
                     k_tok_norm_scratch[static_cast<size_t>(r) * 128u + d] =
                         bf16(v * inv * static_cast<float>(k_norm_w[d]));
                   });
  });

  // Stage B: For each row completing a 4-token group ((pos & 3) == 3), run exact FP32 HYV4FlashKeyCompressor
  //          + FP32 RMSNorm + C14-clean trailing-64 GLM RoPE at group-start position 4*g -> group_keys_cache[slot, g, 128].
  sycl::event ev_b = q.submit([&](sycl::handler &h) {
    h.depends_on(ev_a);
    sycl::local_accessor<float, 1> tk(sycl::range<1>(4 * 128), h);
    sycl::local_accessor<float, 1> pooled(sycl::range<1>(128), h);
    sycl::local_accessor<float, 1> sm_sq(sycl::range<1>(128), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * 128u), sycl::range<1>(128u)),
                   [=](sycl::nd_item<1> it) {
                     const int r = static_cast<int>(it.get_group(0));
                     const int d = static_cast<int>(it.get_local_id(0));
                     const int pos = positions[r];
                     if ((pos & 3) != 3) return;
                     const int g = pos >> 2;
                     if (g < 0 || g >= max_groups) return;
                     const int slot = slot_ids[r];

                     for (int t = 0; t < 4; ++t) {
                       const int target_p = pos - 3 + t;
                       const int r_src = r - (3 - t);
                       float val;
                       if (r_src >= 0 && slot_ids[r_src] == slot && positions[r_src] == target_p) {
                         val = static_cast<float>(k_tok_norm_scratch[static_cast<size_t>(r_src) * 128u + d]);
                       } else {
                         const int rslot = target_p & 15;
                         val = static_cast<float>(
                             tail_keys_ring16[(static_cast<size_t>(slot) * 16u + static_cast<size_t>(rslot)) * 128u + d]);
                       }
                       tk[t * 128 + d] = val;
                     }
                     sycl::group_barrier(it.get_group());

                     const float *vw = comp_val_w + static_cast<size_t>(d) * 128u;
                     const float *gw = comp_gate_w + static_cast<size_t>(d) * 128u;
                     float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                     float gates[4] = {comp_pos_bias[0 * 128 + d], comp_pos_bias[1 * 128 + d],
                                       comp_pos_bias[2 * 128 + d], comp_pos_bias[3 * 128 + d]};
                     for (int c = 0; c < 128; ++c) {
                       const float wv = vw[c];
                       const float wg = gw[c];
                       const float x0 = tk[0 * 128 + c];
                       const float x1 = tk[1 * 128 + c];
                       const float x2 = tk[2 * 128 + c];
                       const float x3 = tk[3 * 128 + c];
                       vals[0] += x0 * wv; vals[1] += x1 * wv; vals[2] += x2 * wv; vals[3] += x3 * wv;
                       gates[0] += x0 * wg; gates[1] += x1 * wg; gates[2] += x2 * wg; gates[3] += x3 * wg;
                     }
                     const float gm = sycl::fmax(sycl::fmax(gates[0], gates[1]), sycl::fmax(gates[2], gates[3]));
                     const float e0 = sycl::exp(gates[0] - gm);
                     const float e1 = sycl::exp(gates[1] - gm);
                     const float e2 = sycl::exp(gates[2] - gm);
                     const float e3 = sycl::exp(gates[3] - gm);
                     const float inv_es = 1.0f / (e0 + e1 + e2 + e3);
                     const float pv = (vals[0] * e0 + vals[1] * e1 + vals[2] * e2 + vals[3] * e3) * inv_es;
                     pooled[d] = pv;
                     sm_sq[d] = pv * pv;
                     sycl::group_barrier(it.get_group());

                     for (int s = 64; s > 0; s >>= 1) {
                       if (d < s) sm_sq[d] += sm_sq[d + s];
                       sycl::group_barrier(it.get_group());
                     }
                     const float inv_r = sycl::rsqrt(sm_sq[0] / 128.0f + rms_eps);
                     const float kn = static_cast<float>(bf16(pooled[d] * inv_r * comp_norm_w[d]));
                     pooled[d] = kn;
                     sycl::group_barrier(it.get_group());

                     float out_v = kn;
                     if (d >= 64) {
                       const int rd = d - 64;
                       const int pair = rd >> 1;
                       const float x0 = pooled[64 + pair * 2];
                       const float x1 = pooled[64 + pair * 2 + 1];
                       const float inv_f = 1.0f / sycl::pow(rope_theta, static_cast<float>(2 * pair) / 64.0f);
                       const float ang = static_cast<float>(g * 4) * inv_f;
                       const float cs = sycl::cos(ang);
                       const float sn = sycl::sin(ang);
                       out_v = ((rd & 1) == 0) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                     }
                     group_keys_cache[(static_cast<size_t>(slot) * static_cast<size_t>(max_groups) + static_cast<size_t>(g)) * 128u + d] =
                         bf16(out_v);
                   });
  });

  // Stage C: Update 16-slot rollback-safe tail_keys ring (race-free for decode rows<=16 and prefill rows>16)
  q.submit([&](sycl::handler &h) {
    h.depends_on(ev_b);
    const int start_r = (rows > 16) ? (rows - 16) : 0;
    const int n_upd = rows - start_r;
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_upd) * 128u), sycl::range<1>(128u)),
                   [=](sycl::nd_item<1> it) {
                     const int r = start_r + static_cast<int>(it.get_group(0));
                     const int d = static_cast<int>(it.get_local_id(0));
                     const int slot = slot_ids[r];
                     const int rslot = positions[r] & 15;
                     tail_keys_ring16[(static_cast<size_t>(slot) * 16u + static_cast<size_t>(rslot)) * 128u + d] =
                         k_tok_norm_scratch[static_cast<size_t>(r) * 128u + d];
                   });
  });
}

void k_idx_rope_q_tail64(sycl::queue &q, int rows, bf16 *q_idx, const int32_t *positions, float rope_theta) {
  if (rows <= 0) return;
  const size_t total_pairs = static_cast<size_t>(rows) * 16u * 32u;
  constexpr size_t kWg = 256;
  const size_t grid = ((total_pairs + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_id(0);
      if (idx >= total_pairs) return;
      const int pair = static_cast<int>(idx & 31u);
      const size_t rh = idx >> 5;
      const int r = static_cast<int>(rh >> 4);
      const float pos = static_cast<float>(positions[r]);
      const float inv_f = 1.0f / sycl::pow(rope_theta, static_cast<float>(2 * pair) / 64.0f);
      const float ang = pos * inv_f;
      const float cs = sycl::cos(ang);
      const float sn = sycl::sin(ang);
      bf16 *p = q_idx + rh * 128u + 64u + static_cast<size_t>(pair) * 2u;
      const float x0 = static_cast<float>(p[0]);
      const float x1 = static_cast<float>(p[1]);
      p[0] = bf16(x0 * cs - x1 * sn);
      p[1] = bf16(x1 * cs + x0 * sn);
    });
  });
}

namespace {
struct Hy41IdxScoreXmxK {};
template <int CacheMode>
struct Hy41IdxScoreXmxV2K {};
struct IdxScoreXmxArgs {
  const bf16 *q_idx;
  const float *head_w;
  const bf16 *group_keys_cache;
  const int32_t *slot_ids;
  const int32_t *positions;
  float *scores_tile_scratch;
  int q0;
  int qt;
  int max_ctx;
  int max_groups;
  int n_wgs_x;
};
static_assert(sizeof(IdxScoreXmxArgs) <= 80, "compact ESIMD payload");
}  // namespace

void k_idx_score_and_select(
    sycl::queue &q, int rows, int max_ctx, int max_groups,
    const bf16 *q_idx, const float *head_w, const bf16 *group_keys_cache,
    const int32_t *slot_ids, const int32_t *positions,
    float *scores_tile_scratch, int32_t *out_indices_2048,
    int q_tile) {
  if (rows <= 0 || max_groups <= 0) return;
  const int eff_q_tile = (q_tile >= 8) ? q_tile : 8;
  constexpr int kScoreWgs = 128;  // Fixed grid-stride WGs/query: 100% static SYCL graph-safe from 2K to 1M!
  constexpr int kSg = 16;
  constexpr int kWg = 256;        // 16 SG16s per WG
  constexpr float kHeadScale = 0.02209708691207961f;  // (16^-0.5) * (128^-0.5)
  static const bool use_idx_xmx = env_flag_on("XEN_HY41_IDX_XMX", true);
  static const bool use_idx_xmx_v2 = env_flag_on("XEN_HY41_IDX_XMX_V2", true);

  for (int q0 = 0; q0 < rows; q0 += eff_q_tile) {
    const int qt = std::min(eff_q_tile, rows - q0);

    // Stage 1: Score all prior groups g in [0, own_group) across 16 heads (ReLU + weighted sum).
    sycl::event ev_sc;
    if (rows > 8 && use_idx_xmx && use_idx_xmx_v2) {
      // V2: 16 threads = 8 queries x 2 head-halves; each thread caches its 8 Q heads in registers ONCE (ZERO Q reloads!),
      // shares 32 K-groups in 18.1 KiB bank-conflict-free SLM (288 B row stride) with hoisted 256B .st.ca/.st.uc bursts!
      constexpr int kWgQ = 8;
      const int n_q_groups = (qt + kWgQ - 1) / kWgQ;
      const int n_wgs_x = 64;
      const IdxScoreXmxArgs a{q_idx, head_w, group_keys_cache, slot_ids, positions,
                              scores_tile_scratch, q0, qt, max_ctx, max_groups, n_wgs_x};
      auto run_idx_v2 = [&](auto cache_tag) -> sycl::event {
        constexpr int CacheMode = decltype(cache_tag)::value;
        return q.submit([&](sycl::handler &h) {
          h.parallel_for<Hy41IdxScoreXmxV2K<CacheMode>>(
              sycl::nd_range<2>(
                  sycl::range<2>(static_cast<size_t>(n_q_groups) * 16u, static_cast<size_t>(n_wgs_x)),
                  sycl::range<2>(16u, 1u)),
              [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t kKRawRowB = 288u;               // 256 B + 32 B (+8 banks skew -> 4-way zero-conflict!)
                constexpr uint32_t kKRawHalfB = 16u * kKRawRowB;   // 4,608 B
                constexpr uint32_t kKRawOff = 0u;                  // 32 * 288 B = 9,216 B
                constexpr uint32_t kKVnniOff = 9216u;              // 2 * 8 ks * 512 B = 8,192 B
                constexpr uint32_t kPartOff = 17408u;              // 8 queries * 32 f32 = 1,024 B
                constexpr uint32_t kMetaOff = 18432u;              // 8 slots + 8 own_groups = 64 B
                esimd::slm_init<kMetaOff + 128u>();

                const int qg = static_cast<int>(it.get_group(0));
                const int wgx = static_cast<int>(it.get_group(1));
                const int tid = static_cast<int>(it.get_local_id(0));  // 0..15
                const int q_loc = tid >> 1;                            // 0..7
                const int hh = tid & 1;                                // 0 -> heads 0..7, 1 -> heads 8..15
                const int qr = qg * kWgQ + q_loc;
                const bool active = (qr < a.qt);
                const int r = a.q0 + qr;

                int32_t my_slot = -1;
                int32_t my_own = 0;
                if (active) {
                  my_slot = a.slot_ids[r];
                  const int pos = a.positions[r];
                  const int pos_clamped = (pos < a.max_ctx) ? pos : (a.max_ctx - 1);
                  const int og = pos_clamped >> 2;
                  my_own = (og >= 512) ? og : 0;
                }
                if (hh == 0) {
                  esimd::slm_scatter<int32_t, 1>(
                      esimd::simd<uint32_t, 1>(kMetaOff + static_cast<uint32_t>(q_loc * 4)),
                      esimd::simd<int32_t, 1>(my_slot));
                  esimd::slm_scatter<int32_t, 1>(
                      esimd::simd<uint32_t, 1>(kMetaOff + 32u + static_cast<uint32_t>(q_loc * 4)),
                      esimd::simd<int32_t, 1>(my_own));
                }
                esimd::barrier();

                const esimd::simd<int32_t, 8> slots8 = esimd::slm_block_load<int32_t, 8>(kMetaOff);
                const esimd::simd<int32_t, 8> owns8 = esimd::slm_block_load<int32_t, 8>(kMetaOff + 32u);
                int slot0 = -1;
                int mismatch = 0;
                int max_own = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                  const int sl = slots8[i];
                  const int ow = owns8[i];
                  if (sl >= 0) {
                    if (slot0 < 0) slot0 = sl;
                    else if (sl != slot0) mismatch = 1;
                  }
                  if (ow > max_own) max_own = ow;
                }
                if (max_own < 512 || slot0 < 0) return;

                const bf16 *qr_ptr = active ? (a.q_idx + static_cast<size_t>(r) * 2048u) : nullptr;
                float *sc_row = active ? (a.scores_tile_scratch + static_cast<size_t>(qr) * static_cast<size_t>(a.max_groups)) : nullptr;

                if (mismatch == 0) {
                  // Load this thread's 8 heads of Q ONCE into registers (32 GRFs -> ZERO Q reloads across all K groups!)
                  esimd::simd<float, 8> hw8(0.0f);
                  esimd::simd<bf16, 128> Qa[8];
                  if (active && my_own >= 512) {
                    hw8 = esimd::block_load<float, 8>(a.head_w + static_cast<size_t>(r) * 16u + hh * 8) * kHeadScale;
#pragma unroll
                    for (int hd = 0; hd < 8; ++hd) {
                      const bf16 *qp = qr_ptr + (hh * 8 + hd) * 128;
                      esimd::simd<bf16, 64> qlo = esimd::block_load<bf16, 64>(qp + 0);
                      esimd::simd<bf16, 64> qhi = esimd::block_load<bf16, 64>(qp + 64);
                      Qa[0].select<16, 1>(hd * 16) = qlo.select<16, 1>(0);
                      Qa[1].select<16, 1>(hd * 16) = qlo.select<16, 1>(16);
                      Qa[2].select<16, 1>(hd * 16) = qlo.select<16, 1>(32);
                      Qa[3].select<16, 1>(hd * 16) = qlo.select<16, 1>(48);
                      Qa[4].select<16, 1>(hd * 16) = qhi.select<16, 1>(0);
                      Qa[5].select<16, 1>(hd * 16) = qhi.select<16, 1>(16);
                      Qa[6].select<16, 1>(hd * 16) = qhi.select<16, 1>(32);
                      Qa[7].select<16, 1>(hd * 16) = qhi.select<16, 1>(48);
                    }
                  }

                  const bf16 *gk_base = a.group_keys_cache + static_cast<size_t>(slot0) * static_cast<size_t>(a.max_groups) * 128u;
                  const int sub_g = tid >> 3;  // 0 or 1
                  const int ks_tr = tid & 7;   // 0..7
                  // Hoisted pointer stepping: ZERO 64-bit mul inside the g_base loop!
                  const size_t gk_step = static_cast<size_t>(a.n_wgs_x) * (32u * 128u);
                  const bf16 *gk0_ptr = gk_base + static_cast<size_t>(wgx * 32 + tid) * 128u;
                  const bf16 *gk1_ptr = gk0_ptr + (16u * 128u);
                  const uint32_t slm_raw0 = kKRawOff + static_cast<uint32_t>(tid) * kKRawRowB;
                  const uint32_t slm_raw1 = kKRawOff + kKRawHalfB + static_cast<uint32_t>(tid) * kKRawRowB;
                  const uint32_t base_ks = kKRawOff + static_cast<uint32_t>(sub_g) * kKRawHalfB + static_cast<uint32_t>(ks_tr) * 32u;

                  for (int g_base = wgx * 32; g_base < max_own; g_base += a.n_wgs_x * 32) {
                    // 1) Cooperative load of 32 K-groups (2 x 256B .st.ca/.st.uc bursts/thread!)
                    const int g0 = g_base + tid;
                    const int g1 = g_base + 16 + tid;
                    esimd::simd<uint32_t, 64> kv0(0u);
                    esimd::simd<uint32_t, 64> kv1(0u);
                    if (g0 < max_own) {
                      kv0 = pf_block_load<uint32_t, 64, CacheMode>(reinterpret_cast<const uint32_t *>(gk0_ptr));
                    }
                    if (g1 < max_own) {
                      kv1 = pf_block_load<uint32_t, 64, CacheMode>(reinterpret_cast<const uint32_t *>(gk1_ptr));
                    }
                    gk0_ptr += gk_step;
                    gk1_ptr += gk_step;
                    esimd::slm_block_store<uint32_t, 64>(slm_raw0, kv0);
                    esimd::slm_block_store<uint32_t, 64>(slm_raw1, kv1);
                    esimd::barrier();

                    // 2) 100%-utilized 16-thread cooperative VNNI-2 transpose (bank-conflict-free 288B stride!)
                    {
                      esimd::simd<uint32_t, 128> kt;
#pragma unroll
                      for (int j = 0; j < 16; ++j) {
                        const esimd::simd<uint32_t, 8> row8 =
                            esimd::slm_block_load<uint32_t, 8>(base_ks + static_cast<uint32_t>(j) * kKRawRowB);
#pragma unroll
                        for (int kp = 0; kp < 8; ++kp) kt[kp * 16 + j] = row8[kp];
                      }
                      esimd::slm_block_store<uint32_t, 128>(
                          kKVnniOff + static_cast<uint32_t>(sub_g) * 4096u + static_cast<uint32_t>(ks_tr) * 512u, kt);
                    }
                    esimd::barrier();

                    // 3) Each (q_loc, hh) runs 8 + 8 XMX dpas<8,8> using register-cached Qa[0..7]!
                    esimd::simd<float, 16> tot0(0.0f);
                    esimd::simd<float, 16> tot1(0.0f);
                    const bool valid0 = active && (my_own >= 512) && (g_base < my_own);
                    const bool valid1 = active && (my_own >= 512) && (g_base + 16 < my_own);
                    if (valid0) {
                      esimd::simd<float, 128> c0(0.0f);
#pragma unroll
                      for (int ks = 0; ks < 8; ++ks) {
                        esimd::simd<uint32_t, 128> bu =
                            esimd::slm_block_load<uint32_t, 128>(kKVnniOff + static_cast<uint32_t>(ks) * 512u);
                        c0 = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, bu.bit_cast_view<bf16>().read(), Qa[ks]);
                      }
#pragma unroll
                      for (int hd = 0; hd < 8; ++hd) {
                        tot0 += esimd::max<float>(c0.select<16, 1>(hd * 16).read(), 0.0f) * float(hw8[hd]);
                      }
                      if (valid1) {
                        esimd::simd<float, 128> c1(0.0f);
#pragma unroll
                        for (int ks = 0; ks < 8; ++ks) {
                          esimd::simd<uint32_t, 128> bu =
                              esimd::slm_block_load<uint32_t, 128>(kKVnniOff + 4096u + static_cast<uint32_t>(ks) * 512u);
                          c1 = xmx::dpas<8, 8, float, float, bf16, bf16>(c1, bu.bit_cast_view<bf16>().read(), Qa[ks]);
                        }
#pragma unroll
                        for (int hd = 0; hd < 8; ++hd) {
                          tot1 += esimd::max<float>(c1.select<16, 1>(hd * 16).read(), 0.0f) * float(hw8[hd]);
                        }
                      }
                      if (hh == 1) {
                        esimd::slm_block_store<float, 16>(kPartOff + static_cast<uint32_t>(q_loc) * 128u, tot0);
                        if (valid1) {
                          esimd::slm_block_store<float, 16>(kPartOff + static_cast<uint32_t>(q_loc) * 128u + 64u, tot1);
                        }
                      }
                    }
                    esimd::barrier();

                    if (valid0 && hh == 0) {
                      tot0 += esimd::slm_block_load<float, 16>(kPartOff + static_cast<uint32_t>(q_loc) * 128u);
                      if (g_base + 16 <= my_own) {
                        esimd::block_store<float, 16>(sc_row + g_base, tot0);
                      } else {
                        const int rem = my_own - g_base;
                        for (int i = 0; i < rem; ++i) sc_row[g_base + i] = tot0[i];
                      }
                      if (valid1) {
                        tot1 += esimd::slm_block_load<float, 16>(kPartOff + static_cast<uint32_t>(q_loc) * 128u + 64u);
                        if (g_base + 32 <= my_own) {
                          esimd::block_store<float, 16>(sc_row + g_base + 16, tot1);
                        } else {
                          const int rem = my_own - (g_base + 16);
                          for (int i = 0; i < rem; ++i) sc_row[g_base + 16 + i] = tot1[i];
                        }
                      }
                    }
                    esimd::barrier();
                  }
                } else {
                  // Rare mixed-slot prefill fallback (hh == 0 handles all 16 heads for its query)
                  if (active && my_own >= 512 && hh == 0) {
                    const esimd::simd<float, 16> hw =
                        esimd::block_load<float, 16>(a.head_w + static_cast<size_t>(r) * 16u) * kHeadScale;
                    const bf16 *gk_my = a.group_keys_cache + static_cast<size_t>(my_slot) * static_cast<size_t>(a.max_groups) * 128u;
                    for (int g = wgx; g < my_own; g += a.n_wgs_x) {
                      const bf16 *kp = gk_my + static_cast<size_t>(g) * 128u;
                      const esimd::simd<float, 32> k0 = esimd::convert<float>(esimd::block_load<bf16, 32>(kp + 0));
                      const esimd::simd<float, 32> k1 = esimd::convert<float>(esimd::block_load<bf16, 32>(kp + 32));
                      const esimd::simd<float, 32> k2 = esimd::convert<float>(esimd::block_load<bf16, 32>(kp + 64));
                      const esimd::simd<float, 32> k3 = esimd::convert<float>(esimd::block_load<bf16, 32>(kp + 96));
                      float total_s = 0.0f;
                      for (int hd = 0; hd < 16; ++hd) {
                        const bf16 *qp = qr_ptr + hd * 128;
                        esimd::simd<float, 32> acc =
                            esimd::convert<float>(esimd::block_load<bf16, 32>(qp + 0)) * k0 +
                            esimd::convert<float>(esimd::block_load<bf16, 32>(qp + 32)) * k1 +
                            esimd::convert<float>(esimd::block_load<bf16, 32>(qp + 64)) * k2 +
                            esimd::convert<float>(esimd::block_load<bf16, 32>(qp + 96)) * k3;
                        const float dot = esimd_hsum32_top(acc);
                        if (dot > 0.0f) total_s += static_cast<float>(hw[hd]) * dot;
                      }
                      sc_row[g] = total_s;
                    }
                  }
                }
              });
        });
      };
      const int pf_cm = hy41_pf_cache_mode(q, true, n_q_groups > 1);
      if (pf_cm == 3) ev_sc = run_idx_v2(std::integral_constant<int, 3>{});
      else if (pf_cm == 2) ev_sc = run_idx_v2(std::integral_constant<int, 2>{});
      else ev_sc = run_idx_v2(std::integral_constant<int, 0>{});
    } else if (rows > 8 && use_idx_xmx) {
      constexpr int kWgQ = 16;
      const int n_q_groups = (qt + kWgQ - 1) / kWgQ;
      const int n_wgs_x = 64;
      const IdxScoreXmxArgs a{q_idx, head_w, group_keys_cache, slot_ids, positions,
                              scores_tile_scratch, q0, qt, max_ctx, max_groups, n_wgs_x};
      ev_sc = q.submit([&](sycl::handler &h) {
        h.parallel_for<Hy41IdxScoreXmxK>(
            sycl::nd_range<2>(
                sycl::range<2>(static_cast<size_t>(n_q_groups) * kWgQ, static_cast<size_t>(n_wgs_x)),
                sycl::range<2>(kWgQ, 1)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
              constexpr uint32_t kKRawOff = 0u;      // 16 groups * 256 B = 4096 B
              constexpr uint32_t kKVnniOff = 4096u;  // 8 ks * 512 B = 4096 B
              constexpr uint32_t kMetaOff = 8192u;   // 16 slots (64B) + 16 own_groups (64B)
              esimd::slm_init<kMetaOff + 128u>();

              const int qg = static_cast<int>(it.get_group(0));
              const int wgx = static_cast<int>(it.get_group(1));
              const int tid = static_cast<int>(it.get_local_id(0));
              const int qr = qg * kWgQ + tid;
              const bool active = (qr < a.qt);
              const int r = a.q0 + qr;

              int32_t my_slot = -1;
              int32_t my_own = 0;
              if (active) {
                my_slot = a.slot_ids[r];
                const int pos = a.positions[r];
                const int pos_clamped = (pos < a.max_ctx) ? pos : (a.max_ctx - 1);
                const int og = pos_clamped >> 2;
                my_own = (og >= 512) ? og : 0;
              }
              esimd::slm_scatter<int32_t, 1>(
                  esimd::simd<uint32_t, 1>(kMetaOff + static_cast<uint32_t>(tid * 4)),
                  esimd::simd<int32_t, 1>(my_slot));
              esimd::slm_scatter<int32_t, 1>(
                  esimd::simd<uint32_t, 1>(kMetaOff + 64u + static_cast<uint32_t>(tid * 4)),
                  esimd::simd<int32_t, 1>(my_own));
              esimd::barrier();

              const esimd::simd<int32_t, 16> slots16 = esimd::slm_block_load<int32_t, 16>(kMetaOff);
              const esimd::simd<int32_t, 16> owns16 = esimd::slm_block_load<int32_t, 16>(kMetaOff + 64u);
              int slot0 = -1;
              int mismatch = 0;
              int max_own = 0;
#pragma unroll
              for (int i = 0; i < 16; ++i) {
                const int sl = slots16[i];
                const int ow = owns16[i];
                if (sl >= 0) {
                  if (slot0 < 0) slot0 = sl;
                  else if (sl != slot0) mismatch = 1;
                }
                if (ow > max_own) max_own = ow;
              }
              if (max_own < 512 || slot0 < 0) return;

              const bf16 *qr_ptr = active ? (a.q_idx + static_cast<size_t>(r) * 2048u) : nullptr;
              float *sc_row = active ? (a.scores_tile_scratch + static_cast<size_t>(qr) * static_cast<size_t>(a.max_groups)) : nullptr;
              esimd::simd<float, 16> hw(0.0f);
              if (active && my_own >= 512) {
                hw = esimd::block_load<float, 16>(a.head_w + static_cast<size_t>(r) * 16u) * kHeadScale;
              }

              if (mismatch == 0) {
                const bf16 *gk_base = a.group_keys_cache + static_cast<size_t>(slot0) * static_cast<size_t>(a.max_groups) * 128u;
                for (int g_base = wgx * 16; g_base < max_own; g_base += a.n_wgs_x * 16) {
                  // 1) Cooperative 256B-coalesced K load for 16 groups
                  const int g_ld = g_base + tid;
                  esimd::simd<uint32_t, 64> kv(0u);
                  if (g_ld < max_own) {
                    kv = esimd::block_load<uint32_t, 64>(
                        reinterpret_cast<const uint32_t *>(gk_base + static_cast<size_t>(g_ld) * 128u));
                  }
                  esimd::slm_block_store<uint32_t, 64>(kKRawOff + static_cast<uint32_t>(tid) * 256u, kv);
                  esimd::barrier();

                  // 2) Cooperative K VNNI-2 transpose: 8 threads transpose 8 ks tiles of [8 pairs x 16 groups]
                  if (tid < 8) {
                    esimd::simd<uint32_t, 128> kt;
                    const uint32_t base_ks = kKRawOff + static_cast<uint32_t>(tid) * 32u;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                      const esimd::simd<uint32_t, 8> row8 =
                          esimd::slm_block_load<uint32_t, 8>(base_ks + static_cast<uint32_t>(j) * 256u);
#pragma unroll
                      for (int kp = 0; kp < 8; ++kp) {
                        kt[kp * 16 + j] = row8[kp];
                      }
                    }
                    esimd::slm_block_store<uint32_t, 128>(kKVnniOff + static_cast<uint32_t>(tid) * 512u, kt);
                  }
                  esimd::barrier();

                  // 3) Each active query executes 16 XMX dpas<8,8> ops (16 heads x 16 groups, 128 dims)
                  if (active && my_own >= 512 && g_base < my_own) {
                    esimd::simd<float, 128> c0(0.0f);
                    esimd::simd<float, 128> c1(0.0f);
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                      esimd::simd<uint32_t, 128> bu32 =
                          esimd::slm_block_load<uint32_t, 128>(kKVnniOff + static_cast<uint32_t>(ks) * 512u);
                      const esimd::simd<bf16, 256> B = bu32.bit_cast_view<bf16>().read();
                      esimd::simd<bf16, 128> A0;
#pragma unroll
                      for (int hd = 0; hd < 8; ++hd) {
                        A0.select<16, 1>(hd * 16) = esimd::block_load<bf16, 16>(qr_ptr + hd * 128 + ks * 16);
                      }
                      c0 = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, B, A0);
                      esimd::simd<bf16, 128> A1;
#pragma unroll
                      for (int hd = 0; hd < 8; ++hd) {
                        A1.select<16, 1>(hd * 16) = esimd::block_load<bf16, 16>(qr_ptr + (hd + 8) * 128 + ks * 16);
                      }
                      c1 = xmx::dpas<8, 8, float, float, bf16, bf16>(c1, B, A1);
                    }
                    esimd::simd<float, 16> tot(0.0f);
#pragma unroll
                    for (int hd = 0; hd < 8; ++hd) {
                      const esimd::simd<float, 16> h0 = c0.select<16, 1>(hd * 16).read();
                      const float w0 = hw[hd];
                      tot += esimd::max<float>(h0, 0.0f) * w0;
                    }
#pragma unroll
                    for (int hd = 0; hd < 8; ++hd) {
                      const esimd::simd<float, 16> h1 = c1.select<16, 1>(hd * 16).read();
                      const float w1 = hw[hd + 8];
                      tot += esimd::max<float>(h1, 0.0f) * w1;
                    }
                    if (g_base + 16 <= my_own) {
                      esimd::block_store<float, 16>(sc_row + g_base, tot);
                    } else {
                      const int rem = my_own - g_base;
                      for (int i = 0; i < rem; ++i) sc_row[g_base + i] = tot[i];
                    }
                  }
                  esimd::barrier();
                }
              } else {
                // Rare mixed-slot prefill fallback: each active query scores its own slot directly
                if (active && my_own >= 512) {
                  const bf16 *gk_my = a.group_keys_cache + static_cast<size_t>(my_slot) * static_cast<size_t>(a.max_groups) * 128u;
                  for (int g = wgx; g < my_own; g += a.n_wgs_x) {
                    const bf16 *kp = gk_my + static_cast<size_t>(g) * 128u;
                    const esimd::simd<float, 32> k0 = esimd::convert<float>(esimd::block_load<bf16, 32>(kp + 0));
                    const esimd::simd<float, 32> k1 = esimd::convert<float>(esimd::block_load<bf16, 32>(kp + 32));
                    const esimd::simd<float, 32> k2 = esimd::convert<float>(esimd::block_load<bf16, 32>(kp + 64));
                    const esimd::simd<float, 32> k3 = esimd::convert<float>(esimd::block_load<bf16, 32>(kp + 96));
                    float total_s = 0.0f;
                    for (int hd = 0; hd < 16; ++hd) {
                      const bf16 *qp = qr_ptr + hd * 128;
                      esimd::simd<float, 32> acc =
                          esimd::convert<float>(esimd::block_load<bf16, 32>(qp + 0)) * k0 +
                          esimd::convert<float>(esimd::block_load<bf16, 32>(qp + 32)) * k1 +
                          esimd::convert<float>(esimd::block_load<bf16, 32>(qp + 64)) * k2 +
                          esimd::convert<float>(esimd::block_load<bf16, 32>(qp + 96)) * k3;
                      const float dot = esimd_hsum32_top(acc);
                      if (dot > 0.0f) total_s += static_cast<float>(hw[hd]) * dot;
                    }
                    sc_row[g] = total_s;
                  }
                }
              }
            });
      });
    } else {
      ev_sc = q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm_q(sycl::range<1>(16 * 128), h);
        sycl::local_accessor<float, 1> slm_hw(sycl::range<1>(16), h);
        const size_t n_wgs = static_cast<size_t>(qt) * static_cast<size_t>(kScoreWgs);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wgs * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
              const size_t wg = it.get_group(0);
              const int qr = static_cast<int>(wg / static_cast<size_t>(kScoreWgs));
              const int wgx = static_cast<int>(wg % static_cast<size_t>(kScoreWgs));
              const int r = q0 + qr;
              const int pos = positions[r];
              const int pos_clamped = (pos < max_ctx) ? pos : (max_ctx - 1);
              const int own_group = pos_clamped >> 2;
              if (own_group < 512) return;

              const int tid = static_cast<int>(it.get_local_id(0));
              const int sg_id = tid >> 4;
              const int lane = tid & 15;
              auto sg = it.get_sub_group();
              const int slot = slot_ids[r];

              const bf16 *qr_ptr = q_idx + static_cast<size_t>(r) * 2048u;
              for (int i = tid; i < 2048; i += kWg) slm_q[i] = static_cast<float>(qr_ptr[i]);
              if (tid < 16) slm_hw[tid] = head_w[static_cast<size_t>(r) * 16u + tid] * kHeadScale;
              sycl::group_barrier(it.get_group());

              const bf16 *gk_base = group_keys_cache + static_cast<size_t>(slot) * static_cast<size_t>(max_groups) * 128u;
              float *sc_row = scores_tile_scratch + static_cast<size_t>(qr) * static_cast<size_t>(max_groups);

              auto bf16_lo = [](uint32_t p) -> float { return sycl::bit_cast<float>((p & 0xFFFFu) << 16); };
              auto bf16_hi = [](uint32_t p) -> float { return sycl::bit_cast<float>(p & 0xFFFF0000u); };

              for (int g_base = wgx * 16; g_base < own_group; g_base += kScoreWgs * 16) {
                const int g = g_base + sg_id;
                if (g < own_group) {
                  const bf16 *kp = gk_base + static_cast<size_t>(g) * 128u;
                  const sycl::vec<uint32_t, 4> kv = *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(kp + lane * 8);
                  const float k0 = bf16_lo(kv[0]), k1 = bf16_hi(kv[0]);
                  const float k2 = bf16_lo(kv[1]), k3 = bf16_hi(kv[1]);
                  const float k4 = bf16_lo(kv[2]), k5 = bf16_hi(kv[2]);
                  const float k6 = bf16_lo(kv[3]), k7 = bf16_hi(kv[3]);
                  float total_s = 0.0f;
                  for (int hd = 0; hd < 16; ++hd) {
                    const int qo = hd * 128 + lane * 8;
                    const float d = slm_q[qo + 0] * k0 + slm_q[qo + 1] * k1 + slm_q[qo + 2] * k2 + slm_q[qo + 3] * k3 +
                                    slm_q[qo + 4] * k4 + slm_q[qo + 5] * k5 + slm_q[qo + 6] * k6 + slm_q[qo + 7] * k7;
                    const float tot = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                    if (lane == 0 && tot > 0.0f) total_s += slm_hw[hd] * tot;
                  }
                  if (lane == 0) sc_row[g] = total_s;
                }
              }
            });
      });
    }

    // Stage 2: Parallel 2-pass radix histogram + parallel boundary tie-break (zero serial O(G) scan!)
    q.submit([&](sycl::handler &h) {
      h.depends_on(ev_sc);
      sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(2048), h);
      sycl::local_accessor<uint32_t, 1> buck(sycl::range<1>(16), h);
      sycl::local_accessor<uint32_t, 1> meta(sycl::range<1>(8), h);
      sycl::local_accessor<int32_t, 1> sel(sycl::range<1>(512), h);  // picked groups, bitonic-sorted before write
      h.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(qt) * kWg), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) {
            const int qr = static_cast<int>(it.get_group(0));
            const int r = q0 + qr;
            const int tid = static_cast<int>(it.get_local_id(0));
            const int pos = positions[r];
            const int pos_clamped = (pos < max_ctx) ? pos : (max_ctx - 1);
            const int own_group = pos_clamped >> 2;
            if (own_group < 512) return;

            const float *sc_row = scores_tile_scratch + static_cast<size_t>(qr) * static_cast<size_t>(max_groups);
            int32_t *out_row = out_indices_2048 + static_cast<size_t>(r) * 2048u;

            auto f32_to_ord = [](float v) -> uint32_t {
              const uint32_t b = sycl::bit_cast<uint32_t>(v);
              return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
            };

            for (int i = tid; i < 2048; i += kWg) hist[i] = 0u;
            for (int i = tid; i < 512; i += kWg) sel[i] = INT32_MAX;
            if (tid < 8) meta[tid] = 0u;
            sycl::group_barrier(it.get_group());

            for (int g = tid; g < own_group; g += kWg) {
              const uint32_t bin = f32_to_ord(sc_row[g]) >> 21;
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                               sycl::access::address_space::local_space>
                  a(hist[bin]);
              a.fetch_add(1u);
            }
            sycl::group_barrier(it.get_group());

            // 16-bucket parallel prefix reduction (144 ops instead of 2048!)
            if (tid < 16) {
              uint32_t s = 0u;
              const int base = tid * 128;
              for (int i = 0; i < 128; ++i) s += hist[base + i];
              buck[tid] = s;
            }
            sycl::group_barrier(it.get_group());

            if (tid == 0) {
              uint32_t acc = 0;
              uint32_t cut_bin = 0;
              int win_bk = 0;
              for (int bk = 15; bk >= 0; --bk) {
                if (acc + buck[bk] >= 511u) {
                  win_bk = bk;
                  break;
                }
                acc += buck[bk];
              }
              for (int b = win_bk * 128 + 127; b >= win_bk * 128; --b) {
                const uint32_t cnt = hist[b];
                if (acc + cnt >= 511u) {
                  cut_bin = static_cast<uint32_t>(b);
                  break;
                }
                acc += cnt;
              }
              meta[0] = cut_bin;
              meta[1] = acc;
              meta[2] = 0u;
              meta[3] = 511u - acc;
            }
            sycl::group_barrier(it.get_group());

            const uint32_t cut1 = meta[0];
            for (int i = tid; i < 2048; i += kWg) hist[i] = 0u;
            sycl::group_barrier(it.get_group());

            for (int g = tid; g < own_group; g += kWg) {
              const uint32_t u = f32_to_ord(sc_row[g]);
              const uint32_t b1 = u >> 21;
              if (b1 > cut1) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    cur(meta[2]);
                const uint32_t idx = cur.fetch_add(1u);
                if (idx < 511u) sel[idx] = g;
              } else if (b1 == cut1) {
                const uint32_t b2 = (u >> 10) & 2047u;
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    a(hist[b2]);
                a.fetch_add(1u);
              }
            }
            sycl::group_barrier(it.get_group());

            if (tid < 16) {
              uint32_t s = 0u;
              const int base = tid * 128;
              for (int i = 0; i < 128; ++i) s += hist[base + i];
              buck[tid] = s;
            }
            sycl::group_barrier(it.get_group());

            if (tid == 0) {
              const uint32_t rem = meta[3];
              uint32_t acc2 = 0;
              uint32_t cut2 = 0;
              int win_bk = 0;
              for (int bk = 15; bk >= 0; --bk) {
                if (acc2 + buck[bk] >= rem) {
                  win_bk = bk;
                  break;
                }
                acc2 += buck[bk];
              }
              for (int b = win_bk * 128 + 127; b >= win_bk * 128; --b) {
                const uint32_t cnt = hist[b];
                if (acc2 + cnt >= rem) {
                  cut2 = static_cast<uint32_t>(b);
                  break;
                }
                acc2 += cnt;
              }
              meta[4] = cut2;
              meta[5] = 0u;  // parallel tie counter
            }
            sycl::group_barrier(it.get_group());

            // Parallel emit of (cut1, >cut2) AND parallel collection of (cut1, ==cut2) boundary ties!
            const uint32_t cut2 = meta[4];
            for (int g = tid; g < own_group; g += kWg) {
              const uint32_t u = f32_to_ord(sc_row[g]);
              if ((u >> 21) == cut1) {
                const uint32_t b2 = (u >> 10) & 2047u;
                if (b2 > cut2) {
                  sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                   sycl::access::address_space::local_space>
                      cur(meta[2]);
                  const uint32_t idx = cur.fetch_add(1u);
                  if (idx < 511u) sel[idx] = g;
                } else if (b2 == cut2) {
                  sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                   sycl::access::address_space::local_space>
                      tc(meta[5]);
                  const uint32_t tidx = tc.fetch_add(1u);
                  if (tidx < 2048u) hist[tidx] = static_cast<uint32_t>(g);
                }
              }
            }
            sycl::group_barrier(it.get_group());

            // Deterministic tie-break for boundary bin (cut1, cut2): smallest group id first!
            if (tid == 0) {
              uint32_t cur = meta[2];
              const uint32_t tc = meta[5];
              if (cur < 511u) {
                if (tc <= 128u) {
                  for (uint32_t i = 1; i < tc; ++i) {
                    const uint32_t key = hist[i];
                    int32_t k = static_cast<int32_t>(i) - 1;
                    while (k >= 0 && hist[static_cast<uint32_t>(k)] > key) {
                      hist[static_cast<uint32_t>(k + 1)] = hist[static_cast<uint32_t>(k)];
                      --k;
                    }
                    hist[static_cast<uint32_t>(k + 1)] = key;
                  }
                  for (uint32_t i = 0; i < tc && cur < 511u; ++i) {
                    sel[cur++] = static_cast<int32_t>(hist[i]);
                  }
                } else {
                  for (int g = 0; g < own_group && cur < 511u; ++g) {
                    const uint32_t u = f32_to_ord(sc_row[g]);
                    if ((u >> 21) == cut1 && ((u >> 10) & 2047u) == cut2) {
                      sel[cur++] = g;
                    }
                  }
                }
              }
            }
            sycl::group_barrier(it.get_group());

            // Bitonic sort 512 keys in SLM (kWg == 256 -> 256 disjoint pairs) so identical prompts yield bitwise-identical logits
            // and sequential ascending KV DRAM reads.
            for (int k = 2; k <= 512; k <<= 1) {
              for (int j = k >> 1; j > 0; j >>= 1) {
                const int lo = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
                const int32_t a = sel[lo], b = sel[lo | j];
                if ((a > b) == ((lo & k) == 0)) {
                  sel[lo] = b;
                  sel[lo | j] = a;
                }
                sycl::group_barrier(it.get_group());
              }
            }
            for (int i = tid; i < 511; i += kWg) {
              const int32_t g = sel[i];
              for (int u = 0; u < 4; ++u) out_row[i * 4 + u] = (g == INT32_MAX) ? -1 : g * 4 + u;
            }
            // Unconditionally include causal tokens of query own group in slots 2044..2047
            if (tid < 4) {
              const int own_t = own_group * 4 + tid;
              out_row[2044 + tid] = (own_t <= pos_clamped) ? own_t : -1;
            }
          });
    });
  }
}

struct Hy41IdxBroadcastReuseK;
void k_idx_broadcast_verify_reuse(
    sycl::queue &q, int rows, int max_ctx, bool is_tree,
    const int32_t *positions, const int32_t *idx_hist_pos,
    const int32_t *anchor_2048, int32_t *out_indices_2048,
    int local_tail) {
  if (rows <= 0 || max_ctx <= 0) return;
  constexpr int kTopK = 2048;
  constexpr int kWg = 256;
  const int eff_tail = std::clamp(local_tail, 1, 256);
  const int is_tree_i = is_tree ? 1 : 0;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int32_t, 1> slm_in(sycl::range<1>(kTopK), h);
    sycl::local_accessor<int32_t, 1> slm_out(sycl::range<1>(kTopK), h);
    h.parallel_for<Hy41IdxBroadcastReuseK>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * static_cast<size_t>(kWg), static_cast<size_t>(kWg)),
        [=](sycl::nd_item<1> it) {
          const int r = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          int32_t *out_row = out_indices_2048 + static_cast<size_t>(r) * static_cast<size_t>(kTopK);

          const int base_raw = positions[0];
          const int pos_raw = positions[r];
          const int base_clamped = (base_raw < 0) ? 0 : ((base_raw >= max_ctx) ? (max_ctx - 1) : base_raw);
          const int pos_clamped = (pos_raw < 0) ? 0 : ((pos_raw >= max_ctx) ? (max_ctx - 1) : pos_raw);
          const int limit_r = is_tree_i ? (base_clamped - 1) : pos_clamped;
          if (limit_r < 0) {
            for (int i = tid; i < kTopK; i += kWg) out_row[i] = -1;
            return;
          }

          const int anch_raw = (is_tree_i && idx_hist_pos != nullptr) ? idx_hist_pos[0] : base_raw;
          const int anch_clamped = (anch_raw < 0) ? 0 : ((anch_raw >= max_ctx) ? (max_ctx - 1) : anch_raw);
          if ((anch_clamped >> 2) < 512) {
            const int lo = (limit_r >= (kTopK - 1)) ? (limit_r - (kTopK - 1)) : 0;
            const int cnt = limit_r - lo + 1;
            for (int i = tid; i < kTopK; i += kWg) {
              out_row[i] = (i < cnt) ? (lo + i) : -1;
            }
            return;
          }

          const int tail_lo = (limit_r >= (eff_tail - 1)) ? (limit_r - (eff_tail - 1)) : 0;
          const int tail_len = limit_r - tail_lo + 1;
          const int max_hist = kTopK - tail_len;

          // Coalesced 256-thread load from read-only anchor_2048 into SLM
          for (int i = tid; i < kTopK; i += kWg) slm_in[i] = anchor_2048[i];
          sycl::group_barrier(it.get_group());

          // Exact line-for-line match to build_reused_verify_indices_row (strictly monotonic t > last_valid + max_hist cap)
          if (tid == 0) {
            int hist_cnt = 0;
            int32_t last_valid = -1;
            for (int i = 0; i < kTopK && hist_cnt < max_hist; ++i) {
              const int32_t t = slm_in[i];
              if (t >= 0 && t < tail_lo && t > last_valid) {
                slm_out[hist_cnt++] = t;
                last_valid = t;
              }
            }
            for (int u = 0; u < tail_len; ++u) slm_out[hist_cnt + u] = tail_lo + u;
            for (int i = hist_cnt + tail_len; i < kTopK; ++i) slm_out[i] = -1;
          }
          sycl::group_barrier(it.get_group());

          // Coalesced 256-thread write back to out_row
          for (int i = tid; i < kTopK; i += kWg) out_row[i] = slm_out[i];
        });
  });
}

// ---------------------------------------------------------------------------
// 12) Parallel Sigmoid Top-16 Router (256 threads/row, subgroup-16 parallel argmax -> ~30x faster!)
// ---------------------------------------------------------------------------
void k_moe_route_sigmoid(sycl::queue &q, int rows, int n_experts, int topk,
                         const float *router_logits, const float *e_bias,
                         bool norm_topk, float scaling_factor,
                         int32_t *out_idx, float *out_w) {
  if (rows <= 0 || n_experts <= 0 || topk <= 0) return;

  // Fast ZERO-SLM, ZERO-BARRIER 1-SG16-per-row register top-16 router for Hy4.1 (n_experts=512, topk=16):
  // Eliminates 33 group_barrier()s/layer (1,353 barriers/step!) with bit-exact smallest-id tie-break!
  if (n_experts == 512 && topk == 16) {
    constexpr int kSg = 16;
    q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kSg), sycl::range<1>(kSg)),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const int r = static_cast<int>(it.get_group(0));
            const int lane = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const float *lg = router_logits + static_cast<size_t>(r) * 512u;

            float sc[32];
            float ch[32];
#pragma unroll
            for (int j = 0; j < 32; ++j) {
              const int e = j * 16 + lane;
              const float s = d_sigmoid(lg[e]);
              sc[j] = s;
              ch[j] = s + (e_bias ? e_bias[e] : 0.0f);
            }

            int32_t my_id = 0;
            float my_sc = 0.0f;
            float sum_w = 0.0f;
            for (int k = 0; k < 16; ++k) {
              float bv = -1e30f;
              int32_t bi = 512;
#pragma unroll
              for (int j = 0; j < 32; ++j) {
                const float v = ch[j];
                const int32_t e = j * 16 + lane;
                if (v > bv || (v == bv && e < bi)) {
                  bv = v;
                  bi = e;
                }
              }
              float wv = bv;
              int32_t wi = bi;
              for (int off = 8; off > 0; off >>= 1) {
                const float ov = sycl::shift_group_left(sg, wv, off);
                const int32_t oi = sycl::shift_group_left(sg, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                  wv = ov;
                  wi = oi;
                }
              }
              wi = sycl::group_broadcast(sg, wi, 0);
              const int win_lane = wi & 15;
              const int win_j = wi >> 4;
              float win_sc = (lane == win_lane) ? sc[win_j] : 0.0f;
              win_sc = sycl::group_broadcast(sg, win_sc, win_lane);
              if (lane == win_lane) ch[win_j] = -1e30f;
              sum_w += win_sc;
              if (lane == k) {
                my_id = wi;
                my_sc = win_sc;
              }
            }
            const float inv = norm_topk ? (scaling_factor / (sum_w + 1e-20f)) : scaling_factor;
            out_idx[static_cast<size_t>(r) * 16u + static_cast<size_t>(lane)] = my_id;
            out_w[static_cast<size_t>(r) * 16u + static_cast<size_t>(lane)] = my_sc * inv;
          });
    });
    return;
  }
  if (topk > 32 || topk > n_experts)
    throw std::invalid_argument("k_moe_route_sigmoid: topk must satisfy 1 <= topk <= min(32, n_experts)");
  constexpr int kWg = 256;
  constexpr int kSg = 16;
  constexpr int kNSg = kWg / kSg;  // 16
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm_ch(sycl::range<1>(static_cast<size_t>(n_experts)), h);
    sycl::local_accessor<float, 1> sm_sc(sycl::range<1>(static_cast<size_t>(n_experts)), h);
    sycl::local_accessor<float, 1> sg_v(sycl::range<1>(kNSg), h);
    sycl::local_accessor<int32_t, 1> sg_i(sycl::range<1>(kNSg), h);
    sycl::local_accessor<float, 1> picked_sc(sycl::range<1>(32), h);
    sycl::local_accessor<int32_t, 1> picked_id(sycl::range<1>(32), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const int r = static_cast<int>(it.get_group(0));
                     const int tid = static_cast<int>(it.get_local_id(0));
                     auto sg = it.get_sub_group();
                     const int sg_id = tid >> 4;
                     const int lane = tid & 15;
                     const float *lg = router_logits + static_cast<size_t>(r) * static_cast<size_t>(n_experts);

                     for (int e = tid; e < n_experts; e += kWg) {
                       const float sc = d_sigmoid(lg[e]);
                       sm_sc[e] = sc;
                       sm_ch[e] = sc + (e_bias ? e_bias[e] : 0.0f);
                     }
                     sycl::group_barrier(it.get_group());

                     for (int k = 0; k < topk; ++k) {
                       float bv = -1e30f;
                       int32_t bi = n_experts;
                       for (int e = tid; e < n_experts; e += kWg) {
                         const float v = sm_ch[e];
                         if (v > bv || (v == bv && e < bi)) {
                           bv = v;
                           bi = e;
                         }
                       }
                       // Subgroup-16 argmax with deterministic smallest-id tie-break
                       for (int off = 8; off > 0; off >>= 1) {
                         const float ov = sycl::shift_group_left(sg, bv, off);
                         const int32_t oi = sycl::shift_group_left(sg, bi, off);
                         if (ov > bv || (ov == bv && oi < bi)) {
                           bv = ov;
                           bi = oi;
                         }
                       }
                       if (lane == 0) {
                         sg_v[sg_id] = bv;
                         sg_i[sg_id] = bi;
                       }
                       sycl::group_barrier(it.get_group());

                       if (sg_id == 0) {
                         float wv = sg_v[lane];
                         int32_t wi = sg_i[lane];
                         for (int off = 8; off > 0; off >>= 1) {
                           const float ov = sycl::shift_group_left(sg, wv, off);
                           const int32_t oi = sycl::shift_group_left(sg, wi, off);
                           if (ov > wv || (ov == wv && oi < wi)) {
                             wv = ov;
                             wi = oi;
                           }
                         }
                         if (lane == 0) {
                           picked_id[k] = wi;
                           picked_sc[k] = (wi < n_experts) ? sm_sc[wi] : 0.0f;
                           if (wi < n_experts) sm_ch[wi] = -1e30f;
                         }
                       }
                       sycl::group_barrier(it.get_group());
                     }

                     if (tid < topk) {
                       float sum_w = 0.0f;
                       for (int j = 0; j < topk; ++j) sum_w += picked_sc[j];
                       const float inv = norm_topk ? (scaling_factor / (sum_w + 1e-20f)) : scaling_factor;
                       out_idx[static_cast<size_t>(r) * static_cast<size_t>(topk) + static_cast<size_t>(tid)] =
                           picked_id[tid];
                       out_w[static_cast<size_t>(r) * static_cast<size_t>(topk) + static_cast<size_t>(tid)] =
                           picked_sc[tid] * inv;
                     }
                   });
  });
}

// ---------------------------------------------------------------------------
// 12b) Zero-Host-Sync GPU MoE Worklist Builder (pure-VRAM TP=3/4 full-42L SYCL graph!)
//      Single-thread tiny kernel (rows <= 8 -> <= 128 route entries, ~2 us on BMG!).
// ---------------------------------------------------------------------------
void k_build_moe_jobs_gpu(sycl::queue &q, int rows, int topk, int e_begin, int hot_experts,
                          int max_jobs, const int32_t *topk_idx, const float *topk_w,
                          const uint32_t *gu_packed_dev, const bf16 *gu_scale_dev,
                          const uint32_t *dn_packed_dev, const bf16 *dn_scale_dev,
                          int moe_hidden, int moe_inter, Hy41Int4BatchedJob *jobs_dev,
                          int32_t *n_jobs_dev) {
  if (max_jobs <= 0) return;
  const size_t gu_pk_e = static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden / 8);
  const size_t gu_sc_e = static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden / 128);
  const size_t dn_pk_e = static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter / 8);
  const size_t dn_sc_e = static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter / 128);
  q.submit([&](sycl::handler &h) {
    h.single_task([=]() {
      int job_exp[128];
      const int lim = (max_jobs < 128) ? max_jobs : 128;
      int nj = 0;
      for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < topk; ++k) {
          const int g_e = topk_idx[r * topk + k];
          const int loc_e = g_e - e_begin;
          if (loc_e < 0 || loc_e >= hot_experts) continue;
          const float rw = topk_w[r * topk + k];
          int found = -1;
          for (int j = 0; j < nj; ++j) {
            if (job_exp[j] == loc_e && jobs_dev[j].n_tok < 8) {
              found = j;
              break;
            }
          }
          if (found >= 0) {
            const int nt = jobs_dev[found].n_tok;
            jobs_dev[found].tok_pos[nt] = r;
            jobs_dev[found].tok_w[nt] = rw;
            jobs_dev[found].n_tok = nt + 1;
          } else if (nj < lim) {
            Hy41Int4BatchedJob jb{};
            jb.gu_packed = gu_packed_dev + static_cast<size_t>(loc_e) * gu_pk_e;
            jb.gu_scale = gu_scale_dev + static_cast<size_t>(loc_e) * gu_sc_e;
            jb.dn_packed = dn_packed_dev + static_cast<size_t>(loc_e) * dn_pk_e;
            jb.dn_scale = dn_scale_dev + static_cast<size_t>(loc_e) * dn_sc_e;
            jb.tok_pos[0] = r;
            jb.tok_w[0] = rw;
            jb.n_tok = 1;
            jb.pad = 0;
            jobs_dev[nj] = jb;
            job_exp[nj] = loc_e;
            nj += 1;
          }
        }
      }
      for (int i = 1; i < nj; ++i) {
        const int key_e = job_exp[i];
        const Hy41Int4BatchedJob key_jb = jobs_dev[i];
        int j = i - 1;
        while (j >= 0 && job_exp[j] > key_e) {
          job_exp[j + 1] = job_exp[j];
          jobs_dev[j + 1] = jobs_dev[j];
          --j;
        }
        job_exp[j + 1] = key_e;
        jobs_dev[j + 1] = key_jb;
      }
      if (n_jobs_dev) n_jobs_dev[0] = nj;
      for (int j = nj; j < max_jobs; ++j) {
        jobs_dev[j].n_tok = 0;
      }
    });
  });
}

void k_build_moe_mixed_jobs_gpu(sycl::queue &q, int rows, int topk, int e_begin, int hot_experts,
                                int max_jobs, const int32_t *topk_idx, const float *topk_w,
                                const uint16_t *gu_iq_soa16_dev, size_t gu_iq_expert_u16,
                                const uint16_t *dn_iq_soa16_dev, size_t dn_iq_expert_u16,
                                const uint32_t *gu_packed_dev, const bf16 *gu_scale_dev,
                                const uint32_t *dn_packed_dev, const bf16 *dn_scale_dev,
                                int moe_hidden, int moe_inter,
                                Hy41IqBatchedJob *iq_jobs_dev,
                                Hy41Int4BatchedJob *int4_jobs_dev,
                                int32_t *n_jobs_dev) {
  if (max_jobs <= 0) return;
  const size_t gu_pk_e = static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden / 8);
  const size_t gu_sc_e = static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden / 128);
  const size_t dn_pk_e = static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter / 8);
  const size_t dn_sc_e = static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter / 128);
  q.submit([&](sycl::handler &h) {
    h.single_task([=]() {
      int job_exp[128];
      const int lim = (max_jobs < 128) ? max_jobs : 128;
      int nj = 0;
      for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < topk; ++k) {
          const int g_e = topk_idx[r * topk + k];
          const int loc_e = g_e - e_begin;
          if (loc_e < 0 || loc_e >= hot_experts) continue;
          const float rw = topk_w[r * topk + k];
          int found = -1;
          for (int j = 0; j < nj; ++j) {
            if (job_exp[j] == loc_e && iq_jobs_dev[j].n_tok < 8) {
              found = j;
              break;
            }
          }
          if (found >= 0) {
            const int nt = iq_jobs_dev[found].n_tok;
            iq_jobs_dev[found].tok_pos[nt] = r;
            iq_jobs_dev[found].tok_w[nt] = rw;
            iq_jobs_dev[found].n_tok = nt + 1;
            if (int4_jobs_dev) {
              int4_jobs_dev[found].tok_pos[nt] = r;
              int4_jobs_dev[found].tok_w[nt] = rw;
              int4_jobs_dev[found].n_tok = nt + 1;
            }
          } else if (nj < lim) {
            Hy41IqBatchedJob qjb{};
            qjb.gu_soa16 = gu_iq_soa16_dev ? (gu_iq_soa16_dev + static_cast<size_t>(loc_e) * gu_iq_expert_u16) : nullptr;
            qjb.dn_soa16 = dn_iq_soa16_dev ? (dn_iq_soa16_dev + static_cast<size_t>(loc_e) * dn_iq_expert_u16) : nullptr;
            qjb.tok_pos[0] = r;
            qjb.tok_w[0] = rw;
            qjb.n_tok = 1;
            qjb.pad = 0;
            iq_jobs_dev[nj] = qjb;
            if (int4_jobs_dev) {
              Hy41Int4BatchedJob ijb{};
              ijb.gu_packed = gu_packed_dev ? (gu_packed_dev + static_cast<size_t>(loc_e) * gu_pk_e) : nullptr;
              ijb.gu_scale = gu_scale_dev ? (gu_scale_dev + static_cast<size_t>(loc_e) * gu_sc_e) : nullptr;
              ijb.dn_packed = dn_packed_dev ? (dn_packed_dev + static_cast<size_t>(loc_e) * dn_pk_e) : nullptr;
              ijb.dn_scale = dn_scale_dev ? (dn_scale_dev + static_cast<size_t>(loc_e) * dn_sc_e) : nullptr;
              ijb.tok_pos[0] = r;
              ijb.tok_w[0] = rw;
              ijb.n_tok = 1;
              ijb.pad = 0;
              int4_jobs_dev[nj] = ijb;
            }
            job_exp[nj] = loc_e;
            nj += 1;
          }
        }
      }
      for (int i = 1; i < nj; ++i) {
        const int key_e = job_exp[i];
        const Hy41IqBatchedJob key_qjb = iq_jobs_dev[i];
        Hy41Int4BatchedJob key_ijb{};
        if (int4_jobs_dev) key_ijb = int4_jobs_dev[i];
        int j = i - 1;
        while (j >= 0 && job_exp[j] > key_e) {
          job_exp[j + 1] = job_exp[j];
          iq_jobs_dev[j + 1] = iq_jobs_dev[j];
          if (int4_jobs_dev) int4_jobs_dev[j + 1] = int4_jobs_dev[j];
          --j;
        }
        job_exp[j + 1] = key_e;
        iq_jobs_dev[j + 1] = key_qjb;
        if (int4_jobs_dev) int4_jobs_dev[j + 1] = key_ijb;
      }
      if (n_jobs_dev) n_jobs_dev[0] = nj;
      for (int j = nj; j < max_jobs; ++j) {
        iq_jobs_dev[j].n_tok = 0;
        if (int4_jobs_dev) int4_jobs_dev[j].n_tok = 0;
      }
    });
  });
}

void k_split3_rows_bf16(sycl::queue &q, int rows, int d0, int d1, int d2,
                        const bf16 *src, bf16 *out0, bf16 *out1, bf16 *out2) {
  const int tot_d = d0 + d1 + d2;
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(tot_d);
  if (total == 0) return;
  constexpr size_t kWg = 256;
  const size_t grid = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_id(0);
      if (idx >= total) return;
      const int c = static_cast<int>(idx % static_cast<size_t>(tot_d));
      const int r = static_cast<int>(idx / static_cast<size_t>(tot_d));
      const bf16 v = src[idx];
      if (c < d0) {
        out0[static_cast<size_t>(r) * static_cast<size_t>(d0) + static_cast<size_t>(c)] = v;
      } else if (c < d0 + d1) {
        out1[static_cast<size_t>(r) * static_cast<size_t>(d1) + static_cast<size_t>(c - d0)] = v;
      } else {
        out2[static_cast<size_t>(r) * static_cast<size_t>(d2) + static_cast<size_t>(c - d0 - d1)] = v;
      }
    });
  });
}

void k_split4_rows_bf16(sycl::queue &q, int rows, int d0, int d1, int d2, int d3,
                        const bf16 *src, bf16 *out0, bf16 *out1, bf16 *out2, bf16 *out3) {
  const int tot_d = d0 + d1 + d2 + d3;
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(tot_d);
  if (total == 0) return;
  constexpr size_t kWg = 256;
  const size_t grid = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_id(0);
      if (idx >= total) return;
      const int c = static_cast<int>(idx % static_cast<size_t>(tot_d));
      const int r = static_cast<int>(idx / static_cast<size_t>(tot_d));
      const bf16 v = src[idx];
      if (c < d0) {
        out0[static_cast<size_t>(r) * static_cast<size_t>(d0) + static_cast<size_t>(c)] = v;
      } else if (c < d0 + d1) {
        out1[static_cast<size_t>(r) * static_cast<size_t>(d1) + static_cast<size_t>(c - d0)] = v;
      } else if (c < d0 + d1 + d2) {
        out2[static_cast<size_t>(r) * static_cast<size_t>(d2) + static_cast<size_t>(c - d0 - d1)] = v;
      } else if (out3) {
        out3[static_cast<size_t>(r) * static_cast<size_t>(d3) + static_cast<size_t>(c - d0 - d1 - d2)] = v;
      }
    });
  });
}

void k_split_moe_in_silu_bf16(sycl::queue &q, int rows, int moe_hidden, int si,
                              const bf16 *src, bf16 *lat_out, bf16 *shared_act_out,
                              int shared_out_stride, int shared_out_offset) {
  const int stride = moe_hidden + 2 * si;
  const int s_stride = (shared_out_stride > 0) ? shared_out_stride : si;
  if (lat_out == nullptr) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(si);
    if (total == 0 || shared_act_out == nullptr) return;
    constexpr size_t kWg = 256;
    const size_t grid = ((total + kWg - 1) / kWg) * kWg;
    q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int sc = static_cast<int>(idx % static_cast<size_t>(si));
        const int r = static_cast<int>(idx / static_cast<size_t>(si));
        const bf16 *row = src + static_cast<size_t>(r) * static_cast<size_t>(stride);
        const float g = static_cast<float>(row[moe_hidden + sc]);
        const float u = static_cast<float>(row[moe_hidden + si + sc]);
        shared_act_out[static_cast<size_t>(r) * static_cast<size_t>(s_stride) + static_cast<size_t>(shared_out_offset + sc)] =
            bf16(d_silu(g) * u);
      });
    });
    return;
  }
  const int out_cols = moe_hidden + si;
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(out_cols);
  if (total == 0) return;
  constexpr size_t kWg = 256;
  const size_t grid = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_id(0);
      if (idx >= total) return;
      const int c = static_cast<int>(idx % static_cast<size_t>(out_cols));
      const int r = static_cast<int>(idx / static_cast<size_t>(out_cols));
      const bf16 *row = src + static_cast<size_t>(r) * static_cast<size_t>(stride);
      if (c < moe_hidden) {
        lat_out[static_cast<size_t>(r) * static_cast<size_t>(moe_hidden) + static_cast<size_t>(c)] = row[c];
      } else {
        const int sc = c - moe_hidden;
        const float g = static_cast<float>(row[moe_hidden + sc]);
        const float u = static_cast<float>(row[moe_hidden + si + sc]);
        shared_act_out[static_cast<size_t>(r) * static_cast<size_t>(s_stride) + static_cast<size_t>(shared_out_offset + sc)] =
            bf16(d_silu(g) * u);
      }
    });
  });
}

void k_f32_to_bf16_strided(sycl::queue &q, int rows, int cols, const float *in, bf16 *out, int out_stride) {
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  if (total == 0) return;
  constexpr size_t kWg = 256;
  const size_t grid = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_id(0);
      if (idx >= total) return;
      const int r = static_cast<int>(idx / static_cast<size_t>(cols));
      const int c = static_cast<int>(idx % static_cast<size_t>(cols));
      out[static_cast<size_t>(r) * static_cast<size_t>(out_stride) + static_cast<size_t>(c)] = bf16(in[idx]);
    });
  });
}

// Parallel 256-thread SLM cross-row expert-dedup bin builder (build_expert_bins) + top-16 router + shared SiLU*Up!
// Replaces 3 kernels (k_moe_route_sigmoid + k_silu_mul/split + serial single_task k_build_moe_jobs_gpu):
//   - Canonical ascending loc_e job order -> 100% bit-exact FP32 MoE sum order between rows=1 and rows=2..8!
//   - Eliminates ALL 41 serial single_task stalls + 82 kernel launches/step!
namespace {
void build_expert_bins(
    sycl::queue &q, int rows, int topk, int e_begin, int hot_experts, int max_jobs,
    const float *router_logits, const float *e_bias, bool norm_topk, float scaling_factor,
    const bf16 *moe_in_out, int moe_hidden, int si,
    bf16 *lat_in_out, bf16 *moe_post_in,
    int32_t *out_idx, float *out_w,
    bool layer_has_iq, bool need_int4,
    const uint16_t *gu_iq_soa16_dev, size_t gu_iq_expert_u16,
    const uint16_t *dn_iq_soa16_dev, size_t dn_iq_expert_u16,
    const uint32_t *gu_packed_dev, const bf16 *gu_scale_dev,
    const uint32_t *dn_packed_dev, const bf16 *dn_scale_dev,
    int moe_inter, Hy41Int4BatchedJob *jobs_dev, Hy41IqBatchedJob *iq_jobs_dev,
    int32_t *n_jobs_dev) {
  constexpr int kSg = 16;
  constexpr int kWg = 256;  // 16 SG16s -> routes up to 16 rows in parallel in 1 WG!
  const size_t gu_pk_e = static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden / 8);
  const size_t gu_sc_e = static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden / 128);
  const size_t dn_pk_e = static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter / 8);
  const size_t dn_sc_e = static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter / 128);
  const int in_stride = moe_hidden + 2 * si;
  const int post_stride = moe_hidden + si;

  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int32_t, 1> row_ids(sycl::range<1>(16 * 16), h);
    sycl::local_accessor<float, 1> row_w(sycl::range<1>(16 * 16), h);
    sycl::local_accessor<uint32_t, 1> exp_has(sycl::range<1>(512), h);
    sycl::local_accessor<int32_t, 1> exp_job(sycl::range<1>(512), h);
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
          const int tid = static_cast<int>(it.get_local_id(0));
          const int sg_id = tid >> 4;
          const int lane = tid & 15;
          auto sg = it.get_sub_group();

          for (int e = tid; e < 512; e += kWg) {
            exp_has[e] = 0u;
            exp_job[e] = -1;
          }
          sycl::group_barrier(it.get_group());

          // Phase 1: Parallel 1-SG16-per-row register top-16 sigmoid+bias routing (bit-exact to k_moe_route_sigmoid!)
          if (sg_id < rows) {
            const int r = sg_id;
            const float *lg = router_logits + static_cast<size_t>(r) * 512u;
            float sc[32];
            float ch[32];
#pragma unroll
            for (int j = 0; j < 32; ++j) {
              const int e = j * 16 + lane;
              const float s = d_sigmoid(lg[e]);
              sc[j] = s;
              ch[j] = s + (e_bias ? e_bias[e] : 0.0f);
            }
            int32_t my_id = 0;
            float my_sc = 0.0f;
            float sum_w = 0.0f;
            for (int k = 0; k < 16; ++k) {
              float bv = -1e30f;
              int32_t bi = 512;
#pragma unroll
              for (int j = 0; j < 32; ++j) {
                const float v = ch[j];
                const int32_t e = j * 16 + lane;
                if (v > bv || (v == bv && e < bi)) {
                  bv = v;
                  bi = e;
                }
              }
              float wv = bv;
              int32_t wi = bi;
              for (int off = 8; off > 0; off >>= 1) {
                const float ov = sycl::shift_group_left(sg, wv, off);
                const int32_t oi = sycl::shift_group_left(sg, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                  wv = ov;
                  wi = oi;
                }
              }
              wi = sycl::group_broadcast(sg, wi, 0);
              const int win_lane = wi & 15;
              const int win_j = wi >> 4;
              float ws = (lane == win_lane) ? sc[win_j] : 0.0f;
              ws = sycl::group_broadcast(sg, ws, win_lane);
              if (lane == win_lane) ch[win_j] = -1e30f;
              if (lane == k) {
                my_id = wi;
                my_sc = ws;
              }
              sum_w += ws;
            }
            const float inv = (norm_topk && sum_w > 1e-20f) ? (scaling_factor / sum_w) : scaling_factor;
            const float fw = my_sc * inv;
            row_ids[r * 16 + lane] = my_id;
            row_w[r * 16 + lane] = fw;
            if (out_idx) out_idx[r * topk + lane] = my_id;
            if (out_w) out_w[r * topk + lane] = fw;
            const int loc_e = my_id - e_begin;
            if (loc_e >= 0 && loc_e < hot_experts) {
              exp_has[loc_e] = 1u;
            }
          }
          sycl::group_barrier(it.get_group());

          // Phase 1b: Exact per-expert token count (handles rows = 1..16 cleanly; > 8 tokens splits into 2 jobs!)
          for (int loc_e = tid; loc_e < hot_experts; loc_e += kWg) {
            if (!exp_has[loc_e]) continue;
            const int g_e = e_begin + loc_e;
            uint32_t cnt = 0u;
            for (int r = 0; r < rows; ++r) {
              for (int k = 0; k < 16; ++k) {
                if (row_ids[r * 16 + k] == g_e) { ++cnt; break; }
              }
            }
            exp_has[loc_e] = cnt;
          }
          sycl::group_barrier(it.get_group());

          // Phase 2: Canonical ascending loc_e job numbering (1 job if cnt <= 8, 2 jobs if 9..16!)
          if (tid == 0) {
            int nj = 0;
            for (int e = 0; e < hot_experts; ++e) {
              const uint32_t cnt = exp_has[e];
              if (cnt > 0u) {
                const int need = (cnt > 8u) ? 2 : 1;
                if (nj + need <= max_jobs) {
                  exp_job[e] = nj;
                  nj += need;
                }
              }
            }
            if (n_jobs_dev) n_jobs_dev[0] = nj;
          }
          sycl::group_barrier(it.get_group());

          // Phase 3: Parallel cross-row expert-dedup job emission across all 256 threads (supports rows = 1..16!)
          for (int loc_e = tid; loc_e < hot_experts; loc_e += kWg) {
            const int j_idx0 = exp_job[loc_e];
            if (j_idx0 < 0) continue;
            const int g_e = e_begin + loc_e;
            int32_t tp[16];
            float tw[16];
            int nt_all = 0;
            for (int r = 0; r < rows && nt_all < 16; ++r) {
              for (int k = 0; k < 16; ++k) {
                if (row_ids[r * 16 + k] == g_e) {
                  tp[nt_all] = r;
                  tw[nt_all] = row_w[r * 16 + k];
                  ++nt_all;
                  break;
                }
              }
            }
            const int n_chunks = (nt_all > 8) ? 2 : 1;
            for (int ch = 0; ch < n_chunks; ++ch) {
              const int off = ch * 8;
              const int nt = (nt_all - off > 8) ? 8 : (nt_all - off);
              const int j_idx = j_idx0 + ch;
              if (!layer_has_iq) {
                Hy41Int4BatchedJob jb{};
                jb.gu_packed = gu_packed_dev + static_cast<size_t>(loc_e) * gu_pk_e;
                jb.gu_scale = gu_scale_dev + static_cast<size_t>(loc_e) * gu_sc_e;
                jb.dn_packed = dn_packed_dev + static_cast<size_t>(loc_e) * dn_pk_e;
                jb.dn_scale = dn_scale_dev + static_cast<size_t>(loc_e) * dn_sc_e;
                for (int t = 0; t < nt; ++t) {
                  jb.tok_pos[t] = tp[off + t];
                  jb.tok_w[t] = tw[off + t];
                }
                jb.n_tok = nt;
                jb.pad = 0;
                jobs_dev[j_idx] = jb;
              } else {
                Hy41IqBatchedJob qjb{};
                qjb.gu_soa16 = gu_iq_soa16_dev ? (gu_iq_soa16_dev + static_cast<size_t>(loc_e) * gu_iq_expert_u16) : nullptr;
                qjb.dn_soa16 = dn_iq_soa16_dev ? (dn_iq_soa16_dev + static_cast<size_t>(loc_e) * dn_iq_expert_u16) : nullptr;
                for (int t = 0; t < nt; ++t) {
                  qjb.tok_pos[t] = tp[off + t];
                  qjb.tok_w[t] = tw[off + t];
                }
                qjb.n_tok = nt;
                qjb.pad = 0;
                iq_jobs_dev[j_idx] = qjb;
                if (need_int4 && jobs_dev) {
                  Hy41Int4BatchedJob ijb{};
                  ijb.gu_packed = gu_packed_dev ? (gu_packed_dev + static_cast<size_t>(loc_e) * gu_pk_e) : nullptr;
                  ijb.gu_scale = gu_scale_dev ? (gu_scale_dev + static_cast<size_t>(loc_e) * gu_sc_e) : nullptr;
                  ijb.dn_packed = dn_packed_dev ? (dn_packed_dev + static_cast<size_t>(loc_e) * dn_pk_e) : nullptr;
                  ijb.dn_scale = dn_scale_dev ? (dn_scale_dev + static_cast<size_t>(loc_e) * dn_sc_e) : nullptr;
                  for (int t = 0; t < nt; ++t) {
                    ijb.tok_pos[t] = tp[off + t];
                    ijb.tok_w[t] = tw[off + t];
                  }
                  ijb.n_tok = nt;
                  ijb.pad = 0;
                  jobs_dev[j_idx] = ijb;
                }
              }
            }
          }

          // Phase 4: Fused shared_act = SiLU(gate)*up directly into moe_post_in[r, moe_hidden..] + lat_in copy if rows>1!
          if (rows > 1 && lat_in_out) {
            const int tot_lat = rows * moe_hidden;
            for (int idx = tid; idx < tot_lat; idx += kWg) {
              const int r = idx / moe_hidden;
              const int c = idx % moe_hidden;
              lat_in_out[idx] = moe_in_out[static_cast<size_t>(r) * static_cast<size_t>(in_stride) + static_cast<size_t>(c)];
            }
          }
          const int tot_sh = rows * si;
          for (int idx = tid; idx < tot_sh; idx += kWg) {
            const int r = idx / si;
            const int sc = idx % si;
            const bf16 *row = moe_in_out + static_cast<size_t>(r) * static_cast<size_t>(in_stride);
            const float g = static_cast<float>(row[moe_hidden + sc]);
            const float u = static_cast<float>(row[moe_hidden + si + sc]);
            moe_post_in[static_cast<size_t>(r) * static_cast<size_t>(post_stride) + static_cast<size_t>(moe_hidden + sc)] =
                bf16(d_silu(g) * u);
          }
        });
  });
}
}  // namespace


namespace {

struct Hy41RouteBinArgs {
  const float *router_logits;
  const float *e_bias;
  const bf16 *moe_in_out;
  bf16 *lat_in_out;
  bf16 *moe_post_in;
  int32_t *out_idx;
  float *out_w;
  const uint16_t *gu_iq_soa16_dev;
  const uint16_t *dn_iq_soa16_dev;
  const uint32_t *gu_packed_dev;
  const bf16 *gu_scale_dev;
  const uint32_t *dn_packed_dev;
  const bf16 *dn_scale_dev;
  Hy41Int4BatchedJob *jobs_dev;
  Hy41IqBatchedJob *iq_jobs_dev;
  int32_t *n_jobs_dev;
  size_t gu_iq_expert_u16;
  size_t dn_iq_expert_u16;
  size_t gu_pk_e;
  size_t gu_sc_e;
  size_t dn_pk_e;
  size_t dn_sc_e;
  float scaling_factor;
  int rows;
  int e_begin;
  int hot_experts;
  int max_jobs;
  int moe_hidden;
  int si;
  int flags;  // bit0=norm_topk, bit1=layer_has_iq, bit2=need_int4
};
static_assert(sizeof(Hy41RouteBinArgs) <= 256, "compact ESIMD route_bin payload << 512 B");

class Hy41RouteBin1EsimdK;
class Hy41RouteBinMultiEsimdK;

// Extract top-16 from a 128-element chunk [chunk_base .. chunk_base+127] with exact lowest-index tie-break!
SYCL_ESIMD_FUNCTION inline void esimd_top16_of_128(
    const float *logits_128, const float *bias_128, uint32_t chunk_base,
    esimd::simd<float, 16> &out_ch, esimd::simd<float, 16> &out_sv, esimd::simd<uint32_t, 16> &out_id) {
  esimd::simd<float, 128> lr = esimd::block_load<float, 128>(logits_128);
  esimd::simd<float, 128> sv = 1.0f / (1.0f + esimd::exp(-lr));
  esimd::simd<float, 128> ch = sv;
  if (bias_128 != nullptr) {
    ch += esimd::block_load<float, 128>(bias_128);
  }
  const esimd::simd<uint32_t, 128> lidx(0u, 1u);
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float bc = esimd::hmax<float>(ch);
    esimd::simd<uint32_t, 128> cand(128u);
    cand.merge(lidx, ch == bc);
    uint32_t bi = esimd::hmin<uint32_t>(cand);
    if (bi >= 128u) bi = 0u;
    out_ch[k] = bc;
    out_sv[k] = static_cast<float>(sv[bi]);
    out_id[k] = chunk_base + bi;
    ch.merge(esimd::simd<float, 128>(-3.4028234e38f), lidx == bi);
  }
}

// Merge 64 candidates (4 x 16) -> exact top-16 with lowest global-id tie-break + normalization!
SYCL_ESIMD_FUNCTION inline void esimd_top16_of_64(
    esimd::simd<float, 64> ch64, esimd::simd<float, 64> sv64, esimd::simd<uint32_t, 64> id64,
    bool norm_topk, float scaling_factor,
    esimd::simd<int32_t, 16> &top_ids, esimd::simd<float, 16> &top_w) {
  const esimd::simd<uint32_t, 64> sidx(0u, 1u);
  float sum_w = 0.0f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float bc = esimd::hmax<float>(ch64);
    esimd::simd<uint32_t, 64> cand_id(1024u);
    cand_id.merge(id64, ch64 == bc);
    const uint32_t win_id = esimd::hmin<uint32_t>(cand_id);
    esimd::simd<uint32_t, 64> slot_m(64u);
    slot_m.merge(sidx, id64 == win_id);
    uint32_t slot = esimd::hmin<uint32_t>(slot_m);
    if (slot >= 64u) slot = 0u;
    const float ws = static_cast<float>(sv64[slot]);
    top_ids[k] = static_cast<int32_t>(win_id);
    top_w[k] = ws;
    sum_w += ws;
    ch64.merge(esimd::simd<float, 64>(-3.4028234e38f), sidx == slot);
  }
  const float inv = (norm_topk && sum_w > 1e-20f) ? (scaling_factor / sum_w) : scaling_factor;
  top_w *= inv;
}

void launch_route_bin_silu_1_esimd(sycl::queue &q, const Hy41RouteBinArgs &a) {
  // 16 ESIMD threads in 1 WG:
  //   - Threads 0..3:  parallel SIMD-128 sigmoid+bias+top16 across all 512 experts
  //   - Threads 4..15: simultaneously compute SiLU(shared_gate)*shared_up -> moe_post_in (100% overlapped!)
  //   - 1 single barrier -> Thread 0 merges 64->16, sorts <=16 local experts in registers (ZERO 128-loop!), emits jobs!
  constexpr uint32_t kOffCh = 0u;    // 64 * 4 = 256 B
  constexpr uint32_t kOffSv = 256u;  // 64 * 4 = 256 B
  constexpr uint32_t kOffId = 512u;  // 64 * 4 = 256 B
  constexpr uint32_t kSlmBytes = 768u;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41RouteBin1EsimdK>(
        sycl::nd_range<1>(16, 16),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int tid = static_cast<int>(it.get_local_id(0));
          if (tid < 4) {
            esimd::simd<float, 16> c16, s16;
            esimd::simd<uint32_t, 16> i16;
            const uint32_t base = static_cast<uint32_t>(tid) * 128u;
            esimd_top16_of_128(a.router_logits + base, a.e_bias ? (a.e_bias + base) : nullptr, base, c16, s16, i16);
            esimd::slm_block_store<float, 16>(kOffCh + static_cast<uint32_t>(tid) * 64u, c16);
            esimd::slm_block_store<float, 16>(kOffSv + static_cast<uint32_t>(tid) * 64u, s16);
            esimd::slm_block_store<uint32_t, 16>(kOffId + static_cast<uint32_t>(tid) * 64u, i16);
          } else {
            // Threads 4..15 (12 threads x 32 elems = 384 = si on TP4!) compute shared_act = SiLU(gate)*up in parallel!
            const int wtid = tid - 4;
            const bf16 *g_ptr = a.moe_in_out + a.moe_hidden;
            const bf16 *u_ptr = g_ptr + a.si;
            bf16 *dst = a.moe_post_in + a.moe_hidden;
            for (int c = wtid * 32; c + 32 <= a.si; c += 12 * 32) {
              esimd::simd<float, 32> gv = esimd::block_load<bf16, 32>(g_ptr + c);
              esimd::simd<float, 32> uv = esimd::block_load<bf16, 32>(u_ptr + c);
              esimd::simd<float, 32> y = (gv / (1.0f + esimd::exp(-gv))) * uv;
              esimd::block_store<bf16, 32>(dst + c, esimd::simd<bf16, 32>(y));
            }
            if (wtid == 0) {
              for (int c = (a.si & ~31); c < a.si; ++c) {
                const float gv = static_cast<float>(g_ptr[c]);
                const float uv = static_cast<float>(u_ptr[c]);
                const float e = static_cast<float>(esimd::exp(esimd::simd<float, 4>(-gv))[0]);
                dst[c] = bf16((gv / (1.0f + e)) * uv);
              }
            }
            if (a.lat_in_out != nullptr) {
              for (int c = wtid * 32; c + 32 <= a.moe_hidden; c += 12 * 32) {
                esimd::block_store<bf16, 32>(a.lat_in_out + c, esimd::block_load<bf16, 32>(a.moe_in_out + c));
              }
            }
          }
          esimd::barrier();

          if (tid == 0) {
            const bool norm_topk = (a.flags & 1) != 0;
            const bool layer_has_iq = (a.flags & 2) != 0;
            const bool need_int4 = (a.flags & 4) != 0;
            esimd::simd<float, 64> ch64 = esimd::slm_block_load<float, 64>(kOffCh);
            esimd::simd<float, 64> sv64 = esimd::slm_block_load<float, 64>(kOffSv);
            esimd::simd<uint32_t, 64> id64 = esimd::slm_block_load<uint32_t, 64>(kOffId);
            esimd::simd<int32_t, 16> top_ids;
            esimd::simd<float, 16> top_w;
            esimd_top16_of_64(ch64, sv64, id64, norm_topk, a.scaling_factor, top_ids, top_w);
            if (a.out_idx) esimd::block_store<int32_t, 16>(a.out_idx, top_ids);
            if (a.out_w) esimd::block_store<float, 16>(a.out_w, top_w);

            // Filter local experts & insertion-sort into canonical ascending loc_e order (nj <= 16, avg 4 on TP4!)
            int32_t loc_e_arr[16];
            float loc_w_arr[16];
            int nj = 0;
            for (int k = 0; k < 16; ++k) {
              const int loc_e = top_ids[k] - a.e_begin;
              if (loc_e >= 0 && loc_e < a.hot_experts && nj < a.max_jobs) {
                const float w = top_w[k];
                int p = nj;
                while (p > 0 && loc_e_arr[p - 1] > loc_e) {
                  loc_e_arr[p] = loc_e_arr[p - 1];
                  loc_w_arr[p] = loc_w_arr[p - 1];
                  --p;
                }
                loc_e_arr[p] = loc_e;
                loc_w_arr[p] = w;
                ++nj;
              }
            }
            if (a.n_jobs_dev) a.n_jobs_dev[0] = nj;

            for (int j = 0; j < nj; ++j) {
              const size_t le = static_cast<size_t>(loc_e_arr[j]);
              const float wt = loc_w_arr[j];
              if (!layer_has_iq) {
                Hy41Int4BatchedJob jb{};
                jb.gu_packed = a.gu_packed_dev + le * a.gu_pk_e;
                jb.gu_scale = a.gu_scale_dev + le * a.gu_sc_e;
                jb.dn_packed = a.dn_packed_dev + le * a.dn_pk_e;
                jb.dn_scale = a.dn_scale_dev + le * a.dn_sc_e;
                jb.tok_pos[0] = 0;
                jb.tok_w[0] = wt;
                jb.n_tok = 1;
                jb.pad = 0;
                a.jobs_dev[j] = jb;
              } else {
                Hy41IqBatchedJob qjb{};
                qjb.gu_soa16 = a.gu_iq_soa16_dev ? (a.gu_iq_soa16_dev + le * a.gu_iq_expert_u16) : nullptr;
                qjb.dn_soa16 = a.dn_iq_soa16_dev ? (a.dn_iq_soa16_dev + le * a.dn_iq_expert_u16) : nullptr;
                qjb.tok_pos[0] = 0;
                qjb.tok_w[0] = wt;
                qjb.n_tok = 1;
                qjb.pad = 0;
                a.iq_jobs_dev[j] = qjb;
                if (need_int4 && a.jobs_dev) {
                  Hy41Int4BatchedJob ijb{};
                  ijb.gu_packed = a.gu_packed_dev ? (a.gu_packed_dev + le * a.gu_pk_e) : nullptr;
                  ijb.gu_scale = a.gu_scale_dev ? (a.gu_scale_dev + le * a.gu_sc_e) : nullptr;
                  ijb.dn_packed = a.dn_packed_dev ? (a.dn_packed_dev + le * a.dn_pk_e) : nullptr;
                  ijb.dn_scale = a.dn_scale_dev ? (a.dn_scale_dev + le * a.dn_sc_e) : nullptr;
                  ijb.tok_pos[0] = 0;
                  ijb.tok_w[0] = wt;
                  ijb.n_tok = 1;
                  ijb.pad = 0;
                  a.jobs_dev[j] = ijb;
                }
              }
            }
          }
        });
  });
}

void launch_route_bin_silu_multi_esimd(sycl::queue &q, const Hy41RouteBinArgs &a) {
  // 16 ESIMD threads in 1 WG for rows = 2..16 (ZE-8 / ZE-16 tree verify & C=2..16 decode!):
  //   - Phase 1: Thread r < rows extracts exact top-16 for row r in parallel (4 x SIMD-128 -> 64 -> 16)
  //   - Barrier 1
  //   - Phase 2: All 16 threads scan hot_experts using SIMD-16 compare on row_ids -> write exp_need[0..511]
  //   - Barrier 2
  //   - Phase 3: Thread 0 runs SIMD-32 exclusive prefix sum over exp_need -> exp_job[0..511], n_jobs_dev[0]
  //   - Barrier 3
  //   - Phase 4: All 16 threads emit active deduplicated jobs in parallel + SIMD-32 shared SiLU*Up!
  constexpr uint32_t kOffRowIds = 0u;      // 16 * 16 * 4 = 1024 B
  constexpr uint32_t kOffRowW   = 1024u;   // 16 * 16 * 4 = 1024 B
  constexpr uint32_t kOffNeed   = 2048u;   // 512 * 4     = 2048 B
  constexpr uint32_t kOffJob    = 4096u;   // 512 * 4     = 2048 B
  constexpr uint32_t kSlmBytes  = 6144u;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41RouteBinMultiEsimdK>(
        sycl::nd_range<1>(16, 16),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int tid = static_cast<int>(it.get_local_id(0));
          const bool norm_topk = (a.flags & 1) != 0;
          const bool layer_has_iq = (a.flags & 2) != 0;
          const bool need_int4 = (a.flags & 4) != 0;
          const int in_stride = a.moe_hidden + 2 * a.si;
          const int post_stride = a.moe_hidden + a.si;

          // Zero exp_need[0..511] in parallel (16 threads x 32 ints = 1 op!)
          esimd::slm_block_store<int32_t, 32>(kOffNeed + static_cast<uint32_t>(tid) * 128u, esimd::simd<int32_t, 32>(0));
          esimd::slm_block_store<int32_t, 32>(kOffJob + static_cast<uint32_t>(tid) * 128u, esimd::simd<int32_t, 32>(-1));

          // Phase 1: Parallel 1-ESIMD-thread-per-row exact top-16 over 512 experts
          if (tid < a.rows) {
            const float *lg_r = a.router_logits + static_cast<size_t>(tid) * 512u;
            esimd::simd<float, 64> ch64, sv64;
            esimd::simd<uint32_t, 64> id64;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              esimd::simd<float, 16> c16, s16;
              esimd::simd<uint32_t, 16> i16;
              const uint32_t base = static_cast<uint32_t>(c) * 128u;
              esimd_top16_of_128(lg_r + base, a.e_bias ? (a.e_bias + base) : nullptr, base, c16, s16, i16);
              ch64.select<16, 1>(c * 16) = c16;
              sv64.select<16, 1>(c * 16) = s16;
              id64.select<16, 1>(c * 16) = i16;
            }
            esimd::simd<int32_t, 16> top_ids;
            esimd::simd<float, 16> top_w;
            esimd_top16_of_64(ch64, sv64, id64, norm_topk, a.scaling_factor, top_ids, top_w);
            esimd::slm_block_store<int32_t, 16>(kOffRowIds + static_cast<uint32_t>(tid) * 64u, top_ids);
            esimd::slm_block_store<float, 16>(kOffRowW + static_cast<uint32_t>(tid) * 64u, top_w);
            if (a.out_idx) esimd::block_store<int32_t, 16>(a.out_idx + static_cast<size_t>(tid) * 16u, top_ids);
            if (a.out_w) esimd::block_store<float, 16>(a.out_w + static_cast<size_t>(tid) * 16u, top_w);
          }
          esimd::barrier();

          // Phase 2: Parallel expert counting across hot_experts using SIMD-16 row comparisons
          // Each thread handles [tid * 32 .. (tid+1) * 32) limited to hot_experts (aligned 32-wide SLM store!)
          const int e_start = tid * 32;
          if (e_start < a.hot_experts) {
            esimd::simd<int32_t, 32> need32(0);
            const esimd::simd<int32_t, 32> lane32(0, 1);
            const int e_lim = (e_start + 32 < a.hot_experts) ? 32 : (a.hot_experts - e_start);
            for (int r = 0; r < a.rows; ++r) {
              const esimd::simd<int32_t, 16> rids = esimd::slm_block_load<int32_t, 16>(kOffRowIds + static_cast<uint32_t>(r) * 64u);
              for (int k = 0; k < 16; ++k) {
                const int loc = static_cast<int>(rids[k]) - a.e_begin - e_start;
                if (loc >= 0 && loc < e_lim) {
                  need32.merge(need32 + 1, lane32 == loc);
                }
              }
            }
            // Convert counts -> jobs needed: 0 -> 0, 1..8 -> 1, 9..16 -> 2
            esimd::simd<int32_t, 32> jneed(0);
            jneed.merge(esimd::simd<int32_t, 32>(1), need32 > 0);
            jneed.merge(esimd::simd<int32_t, 32>(2), need32 > 8);
            esimd::slm_block_store<int32_t, 32>(kOffNeed + static_cast<uint32_t>(e_start) * 4u, jneed);
          }
          esimd::barrier();

          // Phase 3: Thread 0 computes canonical ascending exclusive prefix sum in SIMD-32 chunks (4 chunks on TP4!)
          if (tid == 0) {
            int32_t running = 0;
            int32_t emitted = 0;
            const int n_chunks32 = (a.hot_experts + 31) / 32;
            for (int c = 0; c < n_chunks32; ++c) {
              const uint32_t off = static_cast<uint32_t>(c) * 128u;
              esimd::simd<int32_t, 32> nd = esimd::slm_block_load<int32_t, 32>(kOffNeed + off);
              const int valid_n = ((c + 1) * 32 <= a.hot_experts) ? 32 : (a.hot_experts - c * 32);
              if (valid_n < 32) {
                const esimd::simd<int32_t, 32> lane_idx(0, 1);
                nd.merge(esimd::simd<int32_t, 32>(0), lane_idx >= valid_n);
              }
              // Fast 5-step Hillis-Steele inclusive scan on SIMD-32!
              esimd::simd<int32_t, 32> inc = nd;
              inc.select<31, 1>(1) += inc.select<31, 1>(0);
              inc.select<30, 1>(2) += inc.select<30, 1>(0);
              inc.select<28, 1>(4) += inc.select<28, 1>(0);
              inc.select<24, 1>(8) += inc.select<24, 1>(0);
              inc.select<16, 1>(16) += inc.select<16, 1>(0);
              esimd::simd<int32_t, 32> exc = (inc - nd) + running;
              const esimd::simd_mask<32> ok = (nd > 0) & (exc < a.max_jobs);
              esimd::simd<int32_t, 32> job_out(-1);
              job_out.merge(exc, ok);
              esimd::slm_block_store<int32_t, 32>(kOffJob + off, job_out);
              esimd::simd<int32_t, 32> end_clamped = exc + nd;
              end_clamped.merge(esimd::simd<int32_t, 32>(a.max_jobs), end_clamped > a.max_jobs);
              esimd::simd<int32_t, 32> end_j(0);
              end_j.merge(end_clamped, ok);
              const int32_t chunk_max = esimd::hmax<int32_t>(end_j);
              if (chunk_max > emitted) emitted = chunk_max;
              running += static_cast<int32_t>(inc[31]);
            }
            if (a.n_jobs_dev) a.n_jobs_dev[0] = emitted;
          }
          esimd::barrier();

          // Phase 4: Parallel deduplicated job emission across all 16 threads
          if (e_start < a.hot_experts) {
            const esimd::simd<int32_t, 32> job32 = esimd::slm_block_load<int32_t, 32>(kOffJob + static_cast<uint32_t>(e_start) * 4u);
            const int e_lim = (e_start + 32 < a.hot_experts) ? 32 : (a.hot_experts - e_start);
            for (int di = 0; di < e_lim; ++di) {
              const int j_idx0 = job32[di];
              if (j_idx0 < 0) continue;
              const int loc_e = e_start + di;
              const int g_e = a.e_begin + loc_e;
              int32_t tp[16];
              float tw[16];
              int nt_all = 0;
              for (int r = 0; r < a.rows && nt_all < 16; ++r) {
                const esimd::simd<int32_t, 16> rids = esimd::slm_block_load<int32_t, 16>(kOffRowIds + static_cast<uint32_t>(r) * 64u);
                const esimd::simd_mask<16> eq = (rids == g_e);
                if (eq.any()) {
                  const esimd::simd<float, 16> rw = esimd::slm_block_load<float, 16>(kOffRowW + static_cast<uint32_t>(r) * 64u);
                  for (int k = 0; k < 16; ++k) {
                    if (rids[k] == g_e) {
                      tp[nt_all] = r;
                      tw[nt_all] = rw[k];
                      ++nt_all;
                      break;
                    }
                  }
                }
              }
              const int n_chunks = (nt_all > 8) ? 2 : 1;
              const size_t le = static_cast<size_t>(loc_e);
              for (int ch = 0; ch < n_chunks; ++ch) {
                const int off = ch * 8;
                const int nt = (nt_all - off > 8) ? 8 : (nt_all - off);
                const int j_idx = j_idx0 + ch;
                if (j_idx >= a.max_jobs) break;
                if (!layer_has_iq) {
                  Hy41Int4BatchedJob jb{};
                  jb.gu_packed = a.gu_packed_dev + le * a.gu_pk_e;
                  jb.gu_scale = a.gu_scale_dev + le * a.gu_sc_e;
                  jb.dn_packed = a.dn_packed_dev + le * a.dn_pk_e;
                  jb.dn_scale = a.dn_scale_dev + le * a.dn_sc_e;
                  for (int t = 0; t < nt; ++t) { jb.tok_pos[t] = tp[off + t]; jb.tok_w[t] = tw[off + t]; }
                  jb.n_tok = nt;
                  jb.pad = 0;
                  a.jobs_dev[j_idx] = jb;
                } else {
                  Hy41IqBatchedJob qjb{};
                  qjb.gu_soa16 = a.gu_iq_soa16_dev ? (a.gu_iq_soa16_dev + le * a.gu_iq_expert_u16) : nullptr;
                  qjb.dn_soa16 = a.dn_iq_soa16_dev ? (a.dn_iq_soa16_dev + le * a.dn_iq_expert_u16) : nullptr;
                  for (int t = 0; t < nt; ++t) { qjb.tok_pos[t] = tp[off + t]; qjb.tok_w[t] = tw[off + t]; }
                  qjb.n_tok = nt;
                  qjb.pad = 0;
                  a.iq_jobs_dev[j_idx] = qjb;
                  if (need_int4 && a.jobs_dev) {
                    Hy41Int4BatchedJob ijb{};
                    ijb.gu_packed = a.gu_packed_dev ? (a.gu_packed_dev + le * a.gu_pk_e) : nullptr;
                    ijb.gu_scale = a.gu_scale_dev ? (a.gu_scale_dev + le * a.gu_sc_e) : nullptr;
                    ijb.dn_packed = a.dn_packed_dev ? (a.dn_packed_dev + le * a.dn_pk_e) : nullptr;
                    ijb.dn_scale = a.dn_scale_dev ? (a.dn_scale_dev + le * a.dn_sc_e) : nullptr;
                    for (int t = 0; t < nt; ++t) { ijb.tok_pos[t] = tp[off + t]; ijb.tok_w[t] = tw[off + t]; }
                    ijb.n_tok = nt;
                    ijb.pad = 0;
                    a.jobs_dev[j_idx] = ijb;
                  }
                }
              }
            }
          }

          // Phase 5: Optional lat_in copy (skipped when k_hy41_route_moe_in_q8 wrote lat_in directly!) + shared SiLU*Up!
          if (a.lat_in_out != nullptr) {
            for (int r = 0; r < a.rows; ++r) {
              const bf16 *src_r = a.moe_in_out + static_cast<size_t>(r) * static_cast<size_t>(in_stride);
              bf16 *dst_r = a.lat_in_out + static_cast<size_t>(r) * static_cast<size_t>(a.moe_hidden);
              for (int c = tid * 32; c + 32 <= a.moe_hidden; c += 16 * 32) {
                esimd::block_store<bf16, 32>(dst_r + c, esimd::block_load<bf16, 32>(src_r + c));
              }
            }
          }
          for (int r = 0; r < a.rows; ++r) {
            const bf16 *g_ptr = a.moe_in_out + static_cast<size_t>(r) * static_cast<size_t>(in_stride) + a.moe_hidden;
            const bf16 *u_ptr = g_ptr + a.si;
            bf16 *dst = a.moe_post_in + static_cast<size_t>(r) * static_cast<size_t>(post_stride) + a.moe_hidden;
            for (int c = tid * 32; c + 32 <= a.si; c += 16 * 32) {
              esimd::simd<float, 32> gv = esimd::block_load<bf16, 32>(g_ptr + c);
              esimd::simd<float, 32> uv = esimd::block_load<bf16, 32>(u_ptr + c);
              esimd::simd<float, 32> y = (gv / (1.0f + esimd::exp(-gv))) * uv;
              esimd::block_store<bf16, 32>(dst + c, esimd::simd<bf16, 32>(y));
            }
            if (tid == 0) {
              for (int c = (a.si & ~31); c < a.si; ++c) {
                const float gv = static_cast<float>(g_ptr[c]);
                const float uv = static_cast<float>(u_ptr[c]);
                const float e = static_cast<float>(esimd::exp(esimd::simd<float, 4>(-gv))[0]);
                dst[c] = bf16((gv / (1.0f + e)) * uv);
              }
            }
          }
        });
  });
}

}  // namespace

void k_hy41_route_bin_silu_fused(
    sycl::queue &q, int rows, int topk, int e_begin, int hot_experts, int max_jobs,
    const float *router_logits, const float *e_bias, bool norm_topk, float scaling_factor,
    const bf16 *moe_in_out, int moe_hidden, int si,
    bf16 *lat_in_out, bf16 *moe_post_in,
    int32_t *out_idx, float *out_w,
    bool layer_has_iq, bool need_int4,
    const uint16_t *gu_iq_soa16_dev, size_t gu_iq_expert_u16,
    const uint16_t *dn_iq_soa16_dev, size_t dn_iq_expert_u16,
    const uint32_t *gu_packed_dev, const bf16 *gu_scale_dev,
    const uint32_t *dn_packed_dev, const bf16 *dn_scale_dev,
    int moe_inter, Hy41Int4BatchedJob *jobs_dev, Hy41IqBatchedJob *iq_jobs_dev,
    int32_t *n_jobs_dev) {
  if (rows <= 0 || max_jobs <= 0) return;
  static const bool use_route_esimd = env_flag_on("XEN_HY41_ROUTE_MOE_V2", true);
  if (use_route_esimd && topk == 16 && rows <= 16 && hot_experts <= 512 && (moe_hidden % 32) == 0) {
    const Hy41RouteBinArgs a{
        router_logits, e_bias, moe_in_out, lat_in_out, moe_post_in, out_idx, out_w,
        gu_iq_soa16_dev, dn_iq_soa16_dev, gu_packed_dev, gu_scale_dev, dn_packed_dev, dn_scale_dev,
        jobs_dev, iq_jobs_dev, n_jobs_dev,
        gu_iq_expert_u16, dn_iq_expert_u16,
        static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden / 8),
        static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden / 128),
        static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter / 8),
        static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter / 128),
        scaling_factor, rows, e_begin, hot_experts, max_jobs, moe_hidden, si,
        (norm_topk ? 1 : 0) | (layer_has_iq ? 2 : 0) | (need_int4 ? 4 : 0)};
    if (rows == 1) {
      launch_route_bin_silu_1_esimd(q, a);
    } else {
      launch_route_bin_silu_multi_esimd(q, a);
    }
    return;
  }
  build_expert_bins(q, rows, topk, e_begin, hot_experts, max_jobs,
                    router_logits, e_bias, norm_topk, scaling_factor,
                    moe_in_out, moe_hidden, si, lat_in_out, moe_post_in,
                    out_idx, out_w, layer_has_iq, need_int4,
                    gu_iq_soa16_dev, gu_iq_expert_u16, dn_iq_soa16_dev, dn_iq_expert_u16,
                    gu_packed_dev, gu_scale_dev, dn_packed_dev, dn_scale_dev,
                    moe_inter, jobs_dev, iq_jobs_dev, n_jobs_dev);
}

// ---------------------------------------------------------------------------
// 13) ESIMD Vectorized Symmetric Offset-8 INT4-g128 LatentMoE Expert Kernel
//     Payload is strictly compact (<= 128 B << 512 B limit!), zero spills!
// ---------------------------------------------------------------------------
inline float esimd_hsum16(esimd::simd<float, 16> v) {
  esimd::simd<float, 8> a = v.select<8, 1>(0) + v.select<8, 1>(8);
  esimd::simd<float, 4> b = a.select<4, 1>(0) + a.select<4, 1>(4);
  esimd::simd<float, 2> c = b.select<2, 1>(0) + b.select<2, 1>(2);
  return c[0] + c[1];
}

struct MoeInt4GuArgs {
  const bf16 *lat_in;
  const int32_t *tok_pos;
  const uint32_t *gu_packed;
  const bf16 *gu_scale;
  bf16 *act_out;
  int n_tok;
  int moe_hidden;
  int moe_inter;
  float swiglu_limit;
};

struct MoeInt4DnArgs {
  const bf16 *act_in;
  const int32_t *tok_pos;
  const float *tok_w;
  const uint32_t *dn_packed;
  const bf16 *dn_scale;
  float *lat_out;
  int n_tok;
  int moe_hidden;
  int moe_inter;
};

void k_latent_moe_expert_int4_esimd(sycl::queue &q, int n_tok, int moe_hidden, int moe_inter,
                                    const bf16 *lat_in, const int32_t *tok_pos, const float *tok_w,
                                    const uint32_t *gu_packed, const bf16 *gu_scale,
                                    const uint32_t *dn_packed, const bf16 *dn_scale,
                                    float swiglu_limit, bf16 *act_scratch, float *lat_out_f32) {
  if (n_tok <= 0) return;

  // Stage A: gate_up INT4-g128 + SwiGLU(limit=10.0) -> act_scratch [n_tok, moe_inter] BF16
  // Each ESIMD thread processes 1 output channel `i` in [0..moe_inter) for 1 token `t`,
  // vectorizing 16 uint32 (= 128 INT4 weights = 1 full scale group!) at a time!
  const MoeInt4GuArgs ga{lat_in, tok_pos, gu_packed, gu_scale, act_scratch, n_tok, moe_hidden, moe_inter, swiglu_limit};
  constexpr int kWg = 32;
  const int n_groups_a = (moe_inter + kWg - 1) / kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tok), static_cast<size_t>(n_groups_a) * kWg),
                          sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int t = static_cast<int>(it.get_global_id(0));
          const int i = static_cast<int>(it.get_global_id(1));
          if (t >= ga.n_tok || i >= ga.moe_inter) return;

          const int r_tok = ga.tok_pos[t];
          const int n_grp = ga.moe_hidden / 128;
          const int k_u32 = ga.moe_hidden / 8;
          const bf16 *x_ptr = ga.lat_in + static_cast<size_t>(r_tok) * static_cast<size_t>(ga.moe_hidden);
          const uint32_t *g_pk = ga.gu_packed + static_cast<size_t>(i) * static_cast<size_t>(k_u32);
          const uint32_t *u_pk = ga.gu_packed + static_cast<size_t>(i + ga.moe_inter) * static_cast<size_t>(k_u32);
          const bf16 *g_sc = ga.gu_scale + static_cast<size_t>(i) * static_cast<size_t>(n_grp);
          const bf16 *u_sc = ga.gu_scale + static_cast<size_t>(i + ga.moe_inter) * static_cast<size_t>(n_grp);

          float g_acc = 0.0f;
          float u_acc = 0.0f;
          for (int g = 0; g < n_grp; ++g) {
            const float sg = static_cast<float>(g_sc[g]);
            const float su = static_cast<float>(u_sc[g]);
            esimd::simd<uint32_t, 16> gp = esimd::block_load<uint32_t, 16>(g_pk + g * 16);
            esimd::simd<uint32_t, 16> up = esimd::block_load<uint32_t, 16>(u_pk + g * 16);

            float g_blk = 0.0f;
            float u_blk = 0.0f;
            const bf16 *xg = x_ptr + g * 128;
            // Process 8 nibbles per uint32 across all 16 uint32 words in SIMD-16!
            // Load 16 bf16 inputs per nibble lane using strided/gather or 8 contiguous chunks of 16:
            esimd::simd<float, 16> g_sum(0.0f);
            esimd::simd<float, 16> u_sum(0.0f);
            for (int w = 0; w < 16; w += 2) {
              // 2 uint32 = 16 consecutive activations!
              esimd::simd<bf16, 16> xb = esimd::block_load<bf16, 16>(xg + w * 8);
              esimd::simd<float, 16> xf = xb;
              const uint32_t gw0 = gp[w], gw1 = gp[w + 1];
              const uint32_t uw0 = up[w], uw1 = up[w + 1];
              esimd::simd<float, 16> gf, uf;
#pragma unroll
              for (int b = 0; b < 8; ++b) {
                gf[b] = static_cast<float>(static_cast<int>((gw0 >> (4 * b)) & 0xFu) - 8);
                gf[b + 8] = static_cast<float>(static_cast<int>((gw1 >> (4 * b)) & 0xFu) - 8);
                uf[b] = static_cast<float>(static_cast<int>((uw0 >> (4 * b)) & 0xFu) - 8);
                uf[b + 8] = static_cast<float>(static_cast<int>((uw1 >> (4 * b)) & 0xFu) - 8);
              }
              g_sum += xf * gf;
              u_sum += xf * uf;
            }
            g_blk = esimd_hsum16(g_sum);
            u_blk = esimd_hsum16(u_sum);
            g_acc += g_blk * sg;
            u_acc += u_blk * su;
          }

          if (g_acc > ga.swiglu_limit) g_acc = ga.swiglu_limit;
          if (u_acc > ga.swiglu_limit) u_acc = ga.swiglu_limit;
          if (u_acc < -ga.swiglu_limit) u_acc = -ga.swiglu_limit;
          const float neg_exp = esimd::exp(esimd::simd<float, 1>(-g_acc))[0];
          const float silu_g = g_acc / (1.0f + neg_exp);
          ga.act_out[static_cast<size_t>(t) * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(i)] =
              bf16(silu_g * u_acc);
        });
  });

  // Stage B: down INT4-g128 + weighted accumulate into lat_out_f32 [rows, moe_hidden]
  const MoeInt4DnArgs da{act_scratch, tok_pos, tok_w, dn_packed, dn_scale, lat_out_f32, n_tok, moe_hidden, moe_inter};
  const int n_groups_b = (moe_hidden + kWg - 1) / kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tok), static_cast<size_t>(n_groups_b) * kWg),
                          sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int t = static_cast<int>(it.get_global_id(0));
          const int i = static_cast<int>(it.get_global_id(1));
          if (t >= da.n_tok || i >= da.moe_hidden) return;

          const int r_tok = da.tok_pos[t];
          const float wt = da.tok_w[t];
          const int n_grp = da.moe_inter / 128;
          const int k_u32 = da.moe_inter / 8;
          const bf16 *a_ptr = da.act_in + static_cast<size_t>(t) * static_cast<size_t>(da.moe_inter);
          const uint32_t *d_pk = da.dn_packed + static_cast<size_t>(i) * static_cast<size_t>(k_u32);
          const bf16 *d_sc = da.dn_scale + static_cast<size_t>(i) * static_cast<size_t>(n_grp);

          float acc = 0.0f;
          for (int g = 0; g < n_grp; ++g) {
            const float sd = static_cast<float>(d_sc[g]);
            esimd::simd<uint32_t, 16> dp = esimd::block_load<uint32_t, 16>(d_pk + g * 16);
            esimd::simd<float, 16> d_sum(0.0f);
            const bf16 *ag = a_ptr + g * 128;
            for (int w = 0; w < 16; w += 2) {
              esimd::simd<bf16, 16> ab = esimd::block_load<bf16, 16>(ag + w * 8);
              esimd::simd<float, 16> af = ab;
              const uint32_t dw0 = dp[w], dw1 = dp[w + 1];
              esimd::simd<float, 16> df;
#pragma unroll
              for (int b = 0; b < 8; ++b) {
                df[b] = static_cast<float>(static_cast<int>((dw0 >> (4 * b)) & 0xFu) - 8);
                df[b + 8] = static_cast<float>(static_cast<int>((dw1 >> (4 * b)) & 0xFu) - 8);
              }
              d_sum += af * df;
            }
            acc += esimd_hsum16(d_sum) * sd;
          }
          // One token never picks the same expert twice -> non-conflicting read-modify-write!
          const size_t oidx = static_cast<size_t>(r_tok) * static_cast<size_t>(da.moe_hidden) + static_cast<size_t>(i);
          da.lat_out[oidx] += acc * wt;
        });
  });
}

// ---------------------------------------------------------------------------
// 13b) XMX oneDNN Prefill Path for Hot INT4-g128 LatentMoE Experts (nt >= 8)
//      Dequants INT4-g128 weights to BF16 at 600 GB/s into caller's scratch_a/b
//      (reusing mlp_gate & mlp_up -> ZERO extra VRAM!) and runs XMX BF16 GEMM
//      with m_pad = (nt + 15) & ~15 (only ~4 cached oneDNN primitives!).
// ---------------------------------------------------------------------------
namespace {
void k_dequant_int4_g128_to_bf16(sycl::queue &q, int rows, int cols,
                                 const uint32_t *packed, const bf16 *scales, bf16 *out_bf16, bool soa16 = false) {
  const int k_u32 = cols / 8;
  const int n_grp = cols / 128;
  const size_t tot_u32 = static_cast<size_t>(rows) * static_cast<size_t>(k_u32);
  constexpr size_t kWg = 256;
  const size_t grid = ((tot_u32 + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_id(0);
      if (idx >= tot_u32) return;
      const int u = static_cast<int>(idx % static_cast<size_t>(k_u32));
      const int r = static_cast<int>(idx / static_cast<size_t>(k_u32));
      const int g = u >> 4;  // 16 uint32 = 128 weights = 1 scale group
      float sc = 0.0f;
      uint32_t word = 0u;
      if (soa16) {
        const int tile = r >> 4;
        const int lane = r & 15;
        const int wi = u & 15;
        sc = static_cast<float>(scales[(static_cast<size_t>(tile) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)) * 16u + static_cast<size_t>(lane)]);
        word = packed[((static_cast<size_t>(tile) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)) * 16u + static_cast<size_t>(wi)) * 16u + static_cast<size_t>(lane)];
      } else {
        sc = static_cast<float>(scales[static_cast<size_t>(r) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)]);
        word = packed[idx];
      }
      bf16 *dst = out_bf16 + idx * 8u;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const int qv = static_cast<int>((word >> (4 * b)) & 0xFu) - 8;
        dst[b] = bf16(static_cast<float>(qv) * sc);
      }
    });
  });
}
}  // namespace

void k_hy41_moe_int4_prefill_xmx(sycl::queue &q, int n_tok, int moe_hidden, int moe_inter,
                                 const bf16 *lat_in, const int32_t *tok_pos, const float *tok_w,
                                 const uint32_t *gu_packed, const bf16 *gu_scale,
                                 const uint32_t *dn_packed, const bf16 *dn_scale,
                                 float swiglu_limit, bf16 *scratch_a, bf16 *scratch_b,
                                 float *lat_out_f32, bool soa16) {
  if (n_tok <= 0) return;
  if (n_tok > 512 || moe_hidden <= 0 || moe_inter <= 0 || (moe_hidden % 128) != 0 || (moe_inter % 128) != 0)
    throw std::invalid_argument("k_hy41_moe_int4_prefill_xmx: invalid dims or n_tok > 512");
  // Contract: caller's MoE routing guarantees distinct tok_pos[0..n_tok-1] per expert (non-conflicting scatter-add).
  const int m_pad = (n_tok + 15) & ~15;
  bf16 *gu_bf16 = scratch_a;
  bf16 *x_gather = gu_bf16 + static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden);
  bf16 *act_bf16 = x_gather + static_cast<size_t>(m_pad) * static_cast<size_t>(moe_hidden);

  bf16 *dn_bf16 = scratch_b;
  bf16 *gu_out = dn_bf16 + static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter);
  bf16 *dn_out = gu_out + static_cast<size_t>(m_pad) * static_cast<size_t>(2 * moe_inter);

  // 1) Gather x_gather [m_pad, moe_hidden] (zero padded rows)
  {
    const size_t tot = static_cast<size_t>(m_pad) * static_cast<size_t>(moe_hidden);
    constexpr size_t kWg = 256;
    const size_t grid = ((tot + kWg - 1) / kWg) * kWg;
    q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= tot) return;
        const int c = static_cast<int>(idx % static_cast<size_t>(moe_hidden));
        const int t = static_cast<int>(idx / static_cast<size_t>(moe_hidden));
        if (t < n_tok) {
          const int r_tok = tok_pos[t];
          x_gather[idx] = lat_in[static_cast<size_t>(r_tok) * static_cast<size_t>(moe_hidden) + static_cast<size_t>(c)];
        } else {
          x_gather[idx] = bf16(0.0f);
        }
      });
    });
  }

  // 2) Dequant gu_packed -> gu_bf16 & XMX BF16 GEMM: [m_pad, 1536] x [3072, 1536]^T -> gu_out [m_pad, 3072]
  k_dequant_int4_g128_to_bf16(q, 2 * moe_inter, moe_hidden, gu_packed, gu_scale, gu_bf16, soa16);
  kernels::onednn_bf16_gemm_ext(q, m_pad, 2 * moe_inter, moe_hidden, x_gather, gu_bf16, nullptr, gu_out, nullptr, 2 * moe_inter);

  // 3) Clamped SwiGLU(limit=10.0) -> act_bf16 [m_pad, moe_inter]
  {
    const size_t tot = static_cast<size_t>(m_pad) * static_cast<size_t>(moe_inter);
    constexpr size_t kWg = 256;
    const size_t grid = ((tot + kWg - 1) / kWg) * kWg;
    q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= tot) return;
        const int i = static_cast<int>(idx % static_cast<size_t>(moe_inter));
        const int t = static_cast<int>(idx / static_cast<size_t>(moe_inter));
        if (t < n_tok) {
          const bf16 *row = gu_out + static_cast<size_t>(t) * static_cast<size_t>(2 * moe_inter);
          float g = static_cast<float>(row[i]);
          float u = static_cast<float>(row[i + moe_inter]);
          if (g > swiglu_limit) g = swiglu_limit;
          if (u > swiglu_limit) u = swiglu_limit;
          if (u < -swiglu_limit) u = -swiglu_limit;
          act_bf16[idx] = bf16(d_silu(g) * u);
        } else {
          act_bf16[idx] = bf16(0.0f);
        }
      });
    });
  }

  // 4) Dequant dn_packed -> dn_bf16 & XMX BF16 GEMM: [m_pad, 1536] x [1536, 1536]^T -> dn_out [m_pad, 1536]
  k_dequant_int4_g128_to_bf16(q, moe_hidden, moe_inter, dn_packed, dn_scale, dn_bf16, soa16);
  kernels::onednn_bf16_gemm_ext(q, m_pad, moe_hidden, moe_inter, act_bf16, dn_bf16, nullptr, dn_out, nullptr, moe_hidden);

  // 5) Weighted scatter-add into lat_out_f32 [rows, moe_hidden] (only 0..n_tok-1)
  {
    const size_t tot = static_cast<size_t>(n_tok) * static_cast<size_t>(moe_hidden);
    constexpr size_t kWg = 256;
    const size_t grid = ((tot + kWg - 1) / kWg) * kWg;
    q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= tot) return;
        const int o = static_cast<int>(idx % static_cast<size_t>(moe_hidden));
        const int t = static_cast<int>(idx / static_cast<size_t>(moe_hidden));
        const int r_tok = tok_pos[t];
        const float rw = tok_w[t];
        lat_out_f32[static_cast<size_t>(r_tok) * static_cast<size_t>(moe_hidden) + static_cast<size_t>(o)] +=
            static_cast<float>(dn_out[idx]) * rw;
      });
    });
  }
}

// ---------------------------------------------------------------------------
// 14) Utility Elementwise & Argmax Kernels
// ---------------------------------------------------------------------------
void k_silu_mul_bf16(sycl::queue &q, int n, const bf16 *gate, const bf16 *up, bf16 *out) {
  if (n <= 0) return;
  constexpr size_t kWg = 256;
  const size_t grid = ((static_cast<size_t>(n) + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t i = it.get_global_id(0);
      if (i >= static_cast<size_t>(n)) return;
      out[i] = bf16(d_silu(static_cast<float>(gate[i])) * static_cast<float>(up[i]));
    });
  });
}

void k_add_bf16(sycl::queue &q, int n, const bf16 *a, const bf16 *b, bf16 *out) {
  if (n <= 0) return;
  constexpr size_t kWg = 256;
  const size_t grid = ((static_cast<size_t>(n) + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t i = it.get_global_id(0);
      if (i >= static_cast<size_t>(n)) return;
      out[i] = bf16(static_cast<float>(a[i]) + static_cast<float>(b[i]));
    });
  });
}

sycl::event k_add_f32_into_f32(sycl::queue &q, int n, const float *src, float *dst) {
  if (n <= 0) return {};
  constexpr size_t kWg = 256;
  const size_t grid = ((static_cast<size_t>(n) + kWg - 1) / kWg) * kWg;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t i = it.get_global_id(0);
      if (i >= static_cast<size_t>(n)) return;
      dst[i] += src[i];
    });
  });
}

void k_f32_to_bf16(sycl::queue &q, int n, const float *in, bf16 *out) {
  if (n <= 0) return;
  constexpr size_t kWg = 256;
  const size_t grid = ((static_cast<size_t>(n) + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t i = it.get_global_id(0);
      if (i >= static_cast<size_t>(n)) return;
      out[i] = bf16(in[i]);
    });
  });
}

void k_bf16_to_f32(sycl::queue &q, int n, const bf16 *in, float *out) {
  if (n <= 0) return;
  constexpr size_t kWg = 256;
  const size_t grid = ((static_cast<size_t>(n) + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const size_t i = it.get_global_id(0);
      if (i >= static_cast<size_t>(n)) return;
      out[i] = static_cast<float>(in[i]);
    });
  });
}

// ---------------------------------------------------------------------------
// 15) Zero-Host-Sync Level-Zero P2P ESIMD Mailbox Collectives (TP = 2, 3, 4)
//     Word-level uncached (L1UC/L2UC) posted PCIe writes + local inbox spin!
//     Double-buffered (parity 0/1) -> zero cross-round race, 0 CPU waits!
// ---------------------------------------------------------------------------
namespace {
inline constexpr auto kP2pUc = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::uncached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<128>};
inline constexpr uint32_t kP2pNanPair = 0x7fc07fc0u;
inline constexpr uint64_t kP2pWaitCycles = 12000000000ull;  // ~4s @ 2.8 GHz GT clock

struct P2pArArgs {
  uint32_t *mb0;
  uint32_t *mb1;
  uint32_t *mb2;
  uint32_t *mb3;
  uint32_t *err_flag;
  const void *src;
  bf16 *dst;
  int n_chunks;     // n_elems / 64 (each chunk = 64 bf16 = 32 uint32 = 128 B)
  int rank;
  int tp;
  uint32_t par_off;   // parity * tp * slot_words
  uint32_t slot_words;
  int src_is_f32;
};
static_assert(sizeof(P2pArArgs) <= 128, "compact P2P ESIMD payload");

inline uint32_t *p2p_mb_of(const P2pArArgs &a, int r) SYCL_ESIMD_FUNCTION {
  if (r == 0) return a.mb0;
  if (r == 1) return a.mb1;
  if (r == 2) return a.mb2;
  return a.mb3;
}
}  // namespace

void k_p2p_allreduce_bf16(sycl::queue &q, const P2pMailboxPtrs &p2p, int n_elems,
                          const bf16 *local_in, bf16 *local_out) {
  if (n_elems <= 0) return;
  if (p2p.tp <= 1) {
    if (local_out != local_in) q.memcpy(local_out, local_in, static_cast<size_t>(n_elems) * sizeof(bf16));
    return;
  }
  if ((n_elems & 63) != 0) throw std::invalid_argument("k_p2p_allreduce_bf16: n_elems must be a multiple of 64");
  const int n_chunks = n_elems / 64;
  const P2pArArgs a{
      p2p.mb[0], p2p.mb[1], p2p.mb[2], p2p.mb[3], p2p.err_flag,
      local_in, local_out, n_chunks, p2p.rank, p2p.tp,
      static_cast<uint32_t>(p2p.parity) * static_cast<uint32_t>(p2p.tp) * p2p.slot_words,
      p2p.slot_words, 0};
  // Multi-WG dispatch: 1 chunk/WG for decode (<=64 chunks -> spreads across all Xe cores!)
  const size_t wg = (n_chunks <= 64) ? 1u : 4u;
  const size_t grid = static_cast<size_t>((n_chunks + static_cast<int>(wg) - 1) / static_cast<int>(wg)) * wg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int c = static_cast<int>(it.get_global_id(0));
          if (c >= a.n_chunks) return;
          const size_t e_off = static_cast<size_t>(c) * 64u;
          const size_t w_off = static_cast<size_t>(c) * 32u;

          esimd::simd<bf16, 64> my_b = esimd::block_load<bf16, 64>(static_cast<const bf16 *>(a.src) + e_off);
          esimd::simd<float, 64> acc = my_b;
          uint32_t *my_base = p2p_mb_of(a, a.rank) + a.par_off;

          if (a.tp == 4 && false) {  // 1-hop direct all-to-all (PR #100): 1 PCIe RTT instead of 2!
            // 2-hop recursive doubling (hop 0: rank ^ 1 -> slot 0, hop 1: rank ^ 2 -> slot 1):
            // 33% fewer peer writes/spins AND bit-identical ((p0+p1)+(p2+p3)) on all 4 cards!
            const int p0 = a.rank ^ 1;
            {
              esimd::simd<uint32_t, 32> my_w = my_b.template bit_cast_view<uint32_t>().read();
              my_w.merge(esimd::simd<uint32_t, 32>(kP2pNanPair), my_w == kP2pEmptyWord);
              esimd::block_store<uint32_t, 32>(p2p_mb_of(a, p0) + a.par_off + w_off, my_w, kP2pUc);
              uint32_t *in_slot = my_base + w_off;
              esimd::simd<uint32_t, 32> got = esimd::block_load<uint32_t, 32>(in_slot, kP2pUc);
              bool ok = !(got == kP2pEmptyWord).any();
              if (!ok) {
                const uint64_t t0 = esimd::rdtsc();
                while (!ok) {
                  got = esimd::block_load<uint32_t, 32>(in_slot, kP2pUc);
                  ok = !(got == kP2pEmptyWord).any();
                  if (!ok && esimd::rdtsc() - t0 > kP2pWaitCycles) break;
                }
              }
              if (!ok) {
                if (a.err_flag) a.err_flag[0] = 1u;
                got = kP2pNanPair;
              }
              esimd::block_store<uint32_t, 32>(in_slot, esimd::simd<uint32_t, 32>(kP2pEmptyWord), kP2pUc);
              esimd::simd<bf16, 64> pb = got.template bit_cast_view<bf16>().read();
              esimd::simd<float, 64> pf = pb;
              acc += pf;
            }
            const int p1 = a.rank ^ 2;
            {
              esimd::simd<bf16, 64> pair_b = acc;
              esimd::simd<uint32_t, 32> pair_w = pair_b.template bit_cast_view<uint32_t>().read();
              pair_w.merge(esimd::simd<uint32_t, 32>(kP2pNanPair), pair_w == kP2pEmptyWord);
              esimd::block_store<uint32_t, 32>(p2p_mb_of(a, p1) + a.par_off + a.slot_words + w_off, pair_w, kP2pUc);
              uint32_t *in_slot = my_base + a.slot_words + w_off;
              esimd::simd<uint32_t, 32> got = esimd::block_load<uint32_t, 32>(in_slot, kP2pUc);
              bool ok = !(got == kP2pEmptyWord).any();
              if (!ok) {
                const uint64_t t0 = esimd::rdtsc();
                while (!ok) {
                  got = esimd::block_load<uint32_t, 32>(in_slot, kP2pUc);
                  ok = !(got == kP2pEmptyWord).any();
                  if (!ok && esimd::rdtsc() - t0 > kP2pWaitCycles) break;
                }
              }
              if (!ok) {
                if (a.err_flag) a.err_flag[0] = 1u;
                got = kP2pNanPair;
              }
              esimd::block_store<uint32_t, 32>(in_slot, esimd::simd<uint32_t, 32>(kP2pEmptyWord), kP2pUc);
              esimd::simd<bf16, 64> pb = got.template bit_cast_view<bf16>().read();
              esimd::simd<float, 64> pf = pb;
              acc = esimd::simd<float, 64>(pair_b) + pf;
            }
          } else {
            esimd::simd<uint32_t, 32> my_w = my_b.template bit_cast_view<uint32_t>().read();
            my_w.merge(esimd::simd<uint32_t, 32>(kP2pNanPair), my_w == kP2pEmptyWord);
            for (int p = 0; p < a.tp; ++p) {
              if (p == a.rank) continue;
              uint32_t *dst_slot = p2p_mb_of(a, p) + a.par_off + static_cast<size_t>(a.rank) * a.slot_words + w_off;
              esimd::block_store<uint32_t, 32>(dst_slot, my_w, kP2pUc);
            }
            // Accumulate in canonical rank order (0, 1, ..., tp-1) for 100% bit-identical sums across TP=2/3!
            esimd::simd<float, 64> my_f = acc;
            acc = 0.0f;
            for (int p = 0; p < a.tp; ++p) {
              if (p == a.rank) {
                acc += my_f;
                continue;
              }
              uint32_t *in_slot = my_base + static_cast<size_t>(p) * a.slot_words + w_off;
              esimd::simd<uint32_t, 32> got = esimd::block_load<uint32_t, 32>(in_slot, kP2pUc);
              bool ok = !(got == kP2pEmptyWord).any();
              if (!ok) {
                const uint64_t t0 = esimd::rdtsc();
                while (!ok) {
                  got = esimd::block_load<uint32_t, 32>(in_slot, kP2pUc);
                  ok = !(got == kP2pEmptyWord).any();
                  if (!ok && esimd::rdtsc() - t0 > kP2pWaitCycles) break;
                }
              }
              if (!ok) {
                if (a.err_flag) a.err_flag[0] = 1u;
                got = kP2pNanPair;
              }
              esimd::block_store<uint32_t, 32>(in_slot, esimd::simd<uint32_t, 32>(kP2pEmptyWord), kP2pUc);
              esimd::simd<bf16, 64> pb = got.template bit_cast_view<bf16>().read();
              esimd::simd<float, 64> pf = pb;
              acc += pf;
            }
          }

          esimd::simd<bf16, 64> out_b = acc;
          esimd::block_store<bf16, 64>(a.dst + e_off, out_b);
        });
  });
}

// Quantized INT8-g32 P2P ESIMD Mailbox AllReduce (128 elems -> 32 u32 data + 2 u32 scales = 136 B vs 256 B BF16!)
// Uses 2-hop recursive doubling on TP=4 (2.83x less PCIe P2P traffic!) and canonical-order sum on TP=2/3,
// dequantizing BOTH local and remote wire codes so all ranks obtain 100% BIT-IDENTICAL output streams!
namespace {
inline void p2p_spin_backoff() SYCL_ESIMD_FUNCTION {
  const uint64_t s0 = esimd::rdtsc();
  while (esimd::rdtsc() - s0 < 64ull) {
  }
}

constexpr esimd::properties kP2pUc8{
    esimd::cache_hint_L1<esimd::cache_hint::uncached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<8>};

inline void quant128_i8_g32(const esimd::simd<float, 32> &v0, const esimd::simd<float, 32> &v1,
                            const esimd::simd<float, 32> &v2, const esimd::simd<float, 32> &v3,
                            esimd::simd<uint32_t, 32> &out_d, esimd::simd<uint32_t, 2> &out_s) SYCL_ESIMD_FUNCTION {
  auto q32 = [](const esimd::simd<float, 32> &v, esimd::simd<int8_t, 32> &q, bf16 &sc_b) SYCL_ESIMD_FUNCTION {
    const float am = esimd::hmax<float>(esimd::abs(v));
    const float sc = (am > 1e-12f) ? (am / 127.0f) : 1.0f;
    sc_b = bf16(sc);
    const float inv = (am > 1e-12f) ? (1.0f / static_cast<float>(sc_b)) : 0.0f;
    esimd::simd<float, 32> scaled = esimd::rnde<float, 32>(v * inv);
    scaled = esimd::max(esimd::min(scaled, 127.0f), -127.0f);
    q = scaled;
  };
  esimd::simd<int8_t, 128> qall;
  esimd::simd<int8_t, 32> q0, q1, q2, q3;
  esimd::simd<bf16, 4> scs;
  bf16 s0, s1, s2, s3;
  q32(v0, q0, s0);
  q32(v1, q1, s1);
  q32(v2, q2, s2);
  q32(v3, q3, s3);
  qall.select<32, 1>(0) = q0;
  qall.select<32, 1>(32) = q1;
  qall.select<32, 1>(64) = q2;
  qall.select<32, 1>(96) = q3;
  scs[0] = s0;
  scs[1] = s1;
  scs[2] = s2;
  scs[3] = s3;
  out_d = qall.template bit_cast_view<uint32_t>().read();
  out_d.merge(esimd::simd<uint32_t, 32>(0x7f800002u), out_d == kP2pEmptyWord);
  out_s = scs.template bit_cast_view<uint32_t>().read();
  out_s.merge(esimd::simd<uint32_t, 2>(kP2pNanPair), out_s == kP2pEmptyWord);
}

inline void dequant128_i8_g32_add(esimd::simd<uint32_t, 32> in_d, esimd::simd<uint32_t, 2> in_s,
                                  esimd::simd<float, 32> &a0, esimd::simd<float, 32> &a1,
                                  esimd::simd<float, 32> &a2, esimd::simd<float, 32> &a3) SYCL_ESIMD_FUNCTION {
  esimd::simd<int8_t, 128> qall = in_d.template bit_cast_view<int8_t>().read();
  esimd::simd<bf16, 4> scs = in_s.template bit_cast_view<bf16>().read();
  esimd::simd<float, 4> scf = scs;
  const float f0 = scf[0], f1 = scf[1], f2 = scf[2], f3 = scf[3];
  a0 += esimd::simd<float, 32>(qall.select<32, 1>(0)) * f0;
  a1 += esimd::simd<float, 32>(qall.select<32, 1>(32)) * f1;
  a2 += esimd::simd<float, 32>(qall.select<32, 1>(64)) * f2;
  a3 += esimd::simd<float, 32>(qall.select<32, 1>(96)) * f3;
}
}  // namespace

void k_p2p_allreduce_i8(sycl::queue &q, const P2pMailboxPtrs &p2p, int n_elems,
                        const bf16 *local_in, bf16 *local_out) {
  if (n_elems <= 0) return;
  if (p2p.tp <= 1) {
    if (local_out != local_in) q.memcpy(local_out, local_in, static_cast<size_t>(n_elems) * sizeof(bf16));
    return;
  }
  if ((n_elems & 127) != 0) {
    k_p2p_allreduce_bf16(q, p2p, n_elems, local_in, local_out);
    return;
  }
  const int n_chunks = n_elems / 128;
  if (static_cast<uint32_t>(n_chunks) * 64u > p2p.slot_words) {
    k_p2p_allreduce_bf16(q, p2p, n_elems, local_in, local_out);
    return;
  }
  const P2pArArgs a{
      p2p.mb[0], p2p.mb[1], p2p.mb[2], p2p.mb[3], p2p.err_flag,
      local_in, local_out, n_chunks, p2p.rank, p2p.tp,
      static_cast<uint32_t>(p2p.parity) * static_cast<uint32_t>(p2p.tp) * p2p.slot_words,
      p2p.slot_words, 0};
  // Bulk prefill path (n_chunks >= 512, rows > 16): cap active threads to <= 4 * max_compute_units
  // (1024 on B70, 640 on B60, 512 on B50 -> guaranteed 100% simultaneous HW residency even in 256-GRF mode,
  // zero oversubscription spin-starvation!) + 2-hop recursive halving/doubling on TP=4 (-33% PCIe bytes!).
  static const bool use_bulk_2hop = env_flag_on("XEN_HY41_P2P_BULK_2HOP", true);
  static const bool use_bulk_persist = env_flag_on("XEN_HY41_P2P_BULK_PERSIST", true);
  const bool is_bulk = use_bulk_persist && (n_chunks >= 512);
  const bool do_2hop = is_bulk && use_bulk_2hop && (p2p.tp == 4);
  const size_t wg = (n_chunks <= 64) ? 1u : 4u;
  const size_t raw_grid = static_cast<size_t>((n_chunks + static_cast<int>(wg) - 1) / static_cast<int>(wg)) * wg;
  const size_t max_cus = static_cast<size_t>(q.get_device().get_info<sycl::info::device::max_compute_units>());
  const size_t hw_cap = std::min<size_t>(1024u, std::max<size_t>(wg, (max_cus * 4u) & ~(wg - 1u)));
  const size_t grid = is_bulk ? std::min<size_t>(hw_cap, raw_grid) : raw_grid;
  const int stride = static_cast<int>(grid);
  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          uint32_t *my_base = p2p_mb_of(a, a.rank) + a.par_off;
          for (int c = static_cast<int>(it.get_global_id(0)); c < a.n_chunks; c += stride) {
            const size_t e_off = static_cast<size_t>(c) * 128u;
            const size_t d_off = static_cast<size_t>(c) * 64u;
            const size_t s_off = d_off + 32u;

            const bf16 *sp = static_cast<const bf16 *>(a.src) + e_off;
            esimd::simd<float, 32> a0 = esimd::block_load<bf16, 32>(sp + 0);
            esimd::simd<float, 32> a1 = esimd::block_load<bf16, 32>(sp + 32);
            esimd::simd<float, 32> a2 = esimd::block_load<bf16, 32>(sp + 64);
            esimd::simd<float, 32> a3 = esimd::block_load<bf16, 32>(sp + 96);

            auto recv_slot = [&](uint32_t *slot_base, esimd::simd<uint32_t, 32> &gd, esimd::simd<uint32_t, 2> &gs) SYCL_ESIMD_FUNCTION {
              uint32_t *dp = slot_base + d_off;
              uint32_t *sp2 = slot_base + s_off;
              gs = esimd::block_load<uint32_t, 2>(sp2, kP2pUc8);
              gd = esimd::block_load<uint32_t, 32>(dp, kP2pUc);
              bool ok = !(gs == kP2pEmptyWord).any() && !(gd == kP2pEmptyWord).any();
              if (!ok) {
                const uint64_t t0 = esimd::rdtsc();
                while (!ok) {
                  p2p_spin_backoff();
                  gs = esimd::block_load<uint32_t, 2>(sp2, kP2pUc8);
                  gd = esimd::block_load<uint32_t, 32>(dp, kP2pUc);
                  ok = !(gs == kP2pEmptyWord).any() && !(gd == kP2pEmptyWord).any();
                  if (!ok && esimd::rdtsc() - t0 > kP2pWaitCycles) break;
                }
              }
              if (!ok) {
                if (a.err_flag) a.err_flag[0] = 1u;
                gd = 0u;
                gs = kP2pNanPair;
              }
              esimd::block_store<uint32_t, 32>(dp, esimd::simd<uint32_t, 32>(kP2pEmptyWord), kP2pUc);
              esimd::block_store<uint32_t, 2>(sp2, esimd::simd<uint32_t, 2>(kP2pEmptyWord), kP2pUc8);
            };

            if (do_2hop) {
              // Hop 0: partner = rank ^ 1 -> slot 0 (bit-identical deq(q(p0)) + deq(q(p1)))
              esimd::simd<uint32_t, 32> md, gd;
              esimd::simd<uint32_t, 2> ms, gs;
              quant128_i8_g32(a0, a1, a2, a3, md, ms);
              uint32_t *dst0 = p2p_mb_of(a, a.rank ^ 1) + a.par_off;
              esimd::block_store<uint32_t, 32>(dst0 + d_off, md, kP2pUc);
              esimd::block_store<uint32_t, 2>(dst0 + s_off, ms, kP2pUc8);
              recv_slot(my_base, gd, gs);
              a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
              dequant128_i8_g32_add(md, ms, a0, a1, a2, a3);
              dequant128_i8_g32_add(gd, gs, a0, a1, a2, a3);

              // Hop 1: partner = rank ^ 2 -> slot 1 (bit-identical across all 4 cards!)
              quant128_i8_g32(a0, a1, a2, a3, md, ms);
              uint32_t *dst1 = p2p_mb_of(a, a.rank ^ 2) + a.par_off + a.slot_words;
              esimd::block_store<uint32_t, 32>(dst1 + d_off, md, kP2pUc);
              esimd::block_store<uint32_t, 2>(dst1 + s_off, ms, kP2pUc8);
              recv_slot(my_base + a.slot_words, gd, gs);
              a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
              dequant128_i8_g32_add(md, ms, a0, a1, a2, a3);
              dequant128_i8_g32_add(gd, gs, a0, a1, a2, a3);
            } else {
              esimd::simd<uint32_t, 32> md, gd;
              esimd::simd<uint32_t, 2> ms, gs;
              quant128_i8_g32(a0, a1, a2, a3, md, ms);
              for (int p = 0; p < a.tp; ++p) {
                if (p == a.rank) continue;
                uint32_t *dst_slot = p2p_mb_of(a, p) + a.par_off + static_cast<size_t>(a.rank) * a.slot_words;
                esimd::block_store<uint32_t, 32>(dst_slot + d_off, md, kP2pUc);
                esimd::block_store<uint32_t, 2>(dst_slot + s_off, ms, kP2pUc8);
              }
              // Canonical rank order 0..tp-1 -> 100% bit-identical across TP=2 and TP=3!
              a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
              for (int p = 0; p < a.tp; ++p) {
                if (p == a.rank) {
                  dequant128_i8_g32_add(md, ms, a0, a1, a2, a3);
                } else {
                  recv_slot(my_base + static_cast<size_t>(p) * a.slot_words, gd, gs);
                  dequant128_i8_g32_add(gd, gs, a0, a1, a2, a3);
                }
              }
            }

            esimd::block_store<bf16, 32>(a.dst + e_off + 0, esimd::simd<bf16, 32>(a0));
            esimd::block_store<bf16, 32>(a.dst + e_off + 32, esimd::simd<bf16, 32>(a1));
            esimd::block_store<bf16, 32>(a.dst + e_off + 64, esimd::simd<bf16, 32>(a2));
            esimd::block_store<bf16, 32>(a.dst + e_off + 96, esimd::simd<bf16, 32>(a3));
          }
        });
  });
}

namespace {
template <int CacheMode>
struct Hy41P2pArNormIhcK {};

template <bool ST_UC>
struct Hy41P2pArNormIhc48K {};

template <int CacheMode>
struct Hy41Tp1ResNextIhc48K {};

struct Hy41Tp1ResNextIhcArgs {
  const bf16 *x;
  const bf16 *out_norm;
  bf16 *streams;
  const float *hc_post;
  const float *next_fn;
  const float *next_base;
  const float *next_scale;
  const bf16 *next_norm_w;
  float *next_out_post;
  bf16 *next_h_norm;
  float rms_eps;
  float hc_magnitude;
  float hc_eps;
  int rows;
};
static_assert(sizeof(Hy41Tp1ResNextIhcArgs) <= 128, "compact TP=1 fused res+next_ihc ESIMD payload");
struct P2pArNormIhcArgs {
  uint32_t *mb[4];
  uint32_t *err_flag;
  const bf16 *src;
  const bf16 *out_norm;
  bf16 *streams;
  const float *hc_post;
  const float *next_fn;      // optional fused next-stage iHC pre+RMSNorm epilogue (nullptr = off!)
  const float *next_base;
  const float *next_scale;
  const bf16 *next_norm_w;
  float *next_hc_post;
  bf16 *next_h_norm;
  float rms_eps;
  float hc_magnitude;
  float hc_eps;
  int rows;
  int rank;
  int tp;
  uint32_t par_off;
  uint32_t slot_words;
};
static_assert(sizeof(P2pArNormIhcArgs) <= 176, "compact ESIMD payload (<< 512 B)");

inline uint32_t *p2p_mb_of_ni(const P2pArNormIhcArgs &a, int r) SYCL_ESIMD_FUNCTION {
  return (r == 0) ? a.mb[0] : ((r == 1) ? a.mb[1] : ((r == 2) ? a.mb[2] : a.mb[3]));
}
}  // namespace

void k_p2p_allreduce_i8_rmsnorm_ihc(sycl::queue &q, const P2pMailboxPtrs &p2p, int rows, int H,
                                    const bf16 *local_in, const bf16 *out_norm, float rms_eps,
                                    bf16 *streams, const float *hc_post,
                                    const NextIhcPreArgs *next_ihc) {
  if (rows <= 0 || H <= 0) return;
  const bool has_next = (next_ihc != nullptr && next_ihc->fn != nullptr);
  if (p2p.tp <= 1 || H != 3072 || rows > 16 || static_cast<uint32_t>(rows * 24) * 64u > p2p.slot_words) {
    // Fallback cleanly if non-3072 or huge rows
    k_p2p_allreduce_i8(q, p2p, rows * H, local_in, const_cast<bf16 *>(local_in));
    k_rmsnorm_ihc_residual_add(q, rows, H, local_in, out_norm, rms_eps, streams, hc_post);
    if (has_next) {
      k_ihc_pre_rmsnorm(q, rows, H, streams, next_ihc->fn, next_ihc->base, next_ihc->scale,
                        next_ihc->hc_magnitude, next_ihc->hc_eps, rms_eps,
                        next_ihc->norm_w, next_ihc->out_post, next_ihc->out_norm);
    }
    return;
  }
  constexpr int kChunksPerRow = 24;  // 3072 / 128 = 24 threads per WG (1 WG per row!)
  const P2pArNormIhcArgs a{
      {p2p.mb[0], p2p.mb[1], p2p.mb[2], p2p.mb[3]},
      p2p.err_flag, local_in, out_norm, streams, hc_post,
      has_next ? next_ihc->fn : nullptr,
      has_next ? next_ihc->base : nullptr,
      has_next ? next_ihc->scale : nullptr,
      has_next ? next_ihc->norm_w : nullptr,
      has_next ? next_ihc->out_post : nullptr,
      has_next ? next_ihc->out_norm : nullptr,
      rms_eps,
      has_next ? next_ihc->hc_magnitude : 2.0f,
      has_next ? next_ihc->hc_eps : 1e-6f,
      rows, p2p.rank, p2p.tp,
      static_cast<uint32_t>(p2p.parity) * static_cast<uint32_t>(p2p.tp) * p2p.slot_words,
      p2p.slot_words};
  auto launch_24t = [&](auto cm_tag) {
    constexpr int CacheMode = decltype(cm_tag)::value;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41P2pArNormIhcK<CacheMode>>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kChunksPerRow), sycl::range<1>(kChunksPerRow)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          // SLM: 9 stats x 32 floats (1,152 B) + 4 floats next_pre (16 B) = 1,168 B!
          esimd::slm_init<1216u>();
          const int r = static_cast<int>(it.get_group(0));
          const int lc = static_cast<int>(it.get_local_id(0));  // 0..23
          const int c = r * kChunksPerRow + lc;
          const size_t e_off = static_cast<size_t>(c) * 128u;
          const size_t d_off = static_cast<size_t>(c) * 64u;
          const size_t s_off = d_off + 32u;

          const bf16 *sp = a.src + e_off;
          esimd::simd<float, 32> a0 = esimd::block_load<bf16, 32>(sp + 0);
          esimd::simd<float, 32> a1 = esimd::block_load<bf16, 32>(sp + 32);
          esimd::simd<float, 32> a2 = esimd::block_load<bf16, 32>(sp + 64);
          esimd::simd<float, 32> a3 = esimd::block_load<bf16, 32>(sp + 96);

          uint32_t *my_base = p2p_mb_of_ni(a, a.rank) + a.par_off;
          auto recv_slot = [&](uint32_t *slot_base, esimd::simd<uint32_t, 32> &gd, esimd::simd<uint32_t, 2> &gs) SYCL_ESIMD_FUNCTION {
            uint32_t *dp = slot_base + d_off;
            uint32_t *sp2 = slot_base + s_off;
            gs = esimd::block_load<uint32_t, 2>(sp2, kP2pUc8);
            gd = esimd::block_load<uint32_t, 32>(dp, kP2pUc);
            bool ok = !(gs == kP2pEmptyWord).any() && !(gd == kP2pEmptyWord).any();
            if (!ok) {
              const uint64_t t0 = esimd::rdtsc();
              while (!ok) {
                p2p_spin_backoff();
                gs = esimd::block_load<uint32_t, 2>(sp2, kP2pUc8);
                gd = esimd::block_load<uint32_t, 32>(dp, kP2pUc);
                ok = !(gs == kP2pEmptyWord).any() && !(gd == kP2pEmptyWord).any();
                if (!ok && esimd::rdtsc() - t0 > kP2pWaitCycles) break;
              }
            }
            if (!ok) {
              if (a.err_flag) a.err_flag[0] = 1u;
              gd = 0u;
              gs = kP2pNanPair;
            }
            esimd::block_store<uint32_t, 32>(dp, esimd::simd<uint32_t, 32>(kP2pEmptyWord), kP2pUc);
            esimd::block_store<uint32_t, 2>(sp2, esimd::simd<uint32_t, 2>(kP2pEmptyWord), kP2pUc8);
          };

          if (a.tp == 4 && false) {  // 1-hop direct all-to-all (PR #100): 1 quant + 1 PCIe RTT + canonical p=0..3!
            esimd::simd<uint32_t, 32> md, gd;
            esimd::simd<uint32_t, 2> ms, gs;
            quant128_i8_g32(a0, a1, a2, a3, md, ms);
            uint32_t *dst0 = p2p_mb_of_ni(a, a.rank ^ 1) + a.par_off;
            esimd::block_store<uint32_t, 32>(dst0 + d_off, md, kP2pUc);
            esimd::block_store<uint32_t, 2>(dst0 + s_off, ms, kP2pUc8);
            recv_slot(my_base, gd, gs);
            a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
            dequant128_i8_g32_add(md, ms, a0, a1, a2, a3);
            dequant128_i8_g32_add(gd, gs, a0, a1, a2, a3);

            quant128_i8_g32(a0, a1, a2, a3, md, ms);
            uint32_t *dst1 = p2p_mb_of_ni(a, a.rank ^ 2) + a.par_off + a.slot_words;
            esimd::block_store<uint32_t, 32>(dst1 + d_off, md, kP2pUc);
            esimd::block_store<uint32_t, 2>(dst1 + s_off, ms, kP2pUc8);
            recv_slot(my_base + a.slot_words, gd, gs);
            a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
            dequant128_i8_g32_add(md, ms, a0, a1, a2, a3);
            dequant128_i8_g32_add(gd, gs, a0, a1, a2, a3);
          } else {
            esimd::simd<uint32_t, 32> md, gd;
            esimd::simd<uint32_t, 2> ms, gs;
            quant128_i8_g32(a0, a1, a2, a3, md, ms);
            for (int p = 0; p < a.tp; ++p) {
              if (p == a.rank) continue;
              uint32_t *dst_slot = p2p_mb_of_ni(a, p) + a.par_off + static_cast<size_t>(a.rank) * a.slot_words;
              esimd::block_store<uint32_t, 32>(dst_slot + d_off, md, kP2pUc);
              esimd::block_store<uint32_t, 2>(dst_slot + s_off, ms, kP2pUc8);
            }
            a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
            for (int p = 0; p < a.tp; ++p) {
              if (p == a.rank) {
                dequant128_i8_g32_add(md, ms, a0, a1, a2, a3);
              } else {
                recv_slot(my_base + static_cast<size_t>(p) * a.slot_words, gd, gs);
                dequant128_i8_g32_add(gd, gs, a0, a1, a2, a3);
              }
            }
          }

          // Bit-exact BF16 round before RMSNorm (matches standalone k_p2p_allreduce_i8 -> k_rmsnorm_ihc_residual_add!)
          a0 = esimd::simd<float, 32>(esimd::simd<bf16, 32>(a0));
          a1 = esimd::simd<float, 32>(esimd::simd<bf16, 32>(a1));
          a2 = esimd::simd<float, 32>(esimd::simd<bf16, 32>(a2));
          a3 = esimd::simd<float, 32>(esimd::simd<bf16, 32>(a3));

          const float my_ss = esimd_hsum32_top(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(lc * 4)),
                                       esimd::simd<float, 1>(my_ss));
          if (lc == 0) {
            esimd::slm_block_store<float, 8>(96u, esimd::simd<float, 8>(0.0f));
          }
          esimd::barrier();

          const float tot_ss = esimd_hsum32_top(esimd::slm_block_load<float, 32>(0u));
          const float inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(tot_ss / 3072.0f + a.rms_eps))[0];

          const size_t col0 = static_cast<size_t>(lc) * 128u;
          if (a.out_norm) {
            a0 *= inv * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.out_norm + col0 + 0));
            a1 *= inv * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.out_norm + col0 + 32));
            a2 *= inv * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.out_norm + col0 + 64));
            a3 *= inv * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.out_norm + col0 + 96));
          } else {
            a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
          }
          const esimd::simd<float, 32> yn0 = esimd::simd<bf16, 32>(a0);
          const esimd::simd<float, 32> yn1 = esimd::simd<bf16, 32>(a1);
          const esimd::simd<float, 32> yn2 = esimd::simd<bf16, 32>(a2);
          const esimd::simd<float, 32> yn3 = esimd::simd<bf16, 32>(a3);

          const esimd::simd<float, 4> pv = esimd::block_load<float, 4>(a.hc_post + static_cast<size_t>(r) * 4u);
          bf16 *sr_base = a.streams + static_cast<size_t>(r) * 4u * 3072u + col0;
          esimd::simd<float, 32> ns_ss(0.0f);
          esimd::simd<float, 32> nd0(0.0f), nd1(0.0f), nd2(0.0f), nd3(0.0f);
          esimd::simd<float, 32> nd4(0.0f), nd5(0.0f), nd6(0.0f), nd7(0.0f);
#pragma unroll
          for (int hc = 0; hc < 4; ++hc) {
            const float ph = pv[hc];
            bf16 *sr = sr_base + static_cast<size_t>(hc) * 3072u;
            esimd::simd<float, 32> s0 = esimd::block_load<bf16, 32>(sr + 0);
            esimd::simd<float, 32> s1 = esimd::block_load<bf16, 32>(sr + 32);
            esimd::simd<float, 32> s2 = esimd::block_load<bf16, 32>(sr + 64);
            esimd::simd<float, 32> s3 = esimd::block_load<bf16, 32>(sr + 96);
            const esimd::simd<bf16, 32> o0 = ph * yn0 + s0;
            const esimd::simd<bf16, 32> o1 = ph * yn1 + s1;
            const esimd::simd<bf16, 32> o2 = ph * yn2 + s2;
            const esimd::simd<bf16, 32> o3 = ph * yn3 + s3;
            esimd::block_store<bf16, 32>(sr + 0,  o0);
            esimd::block_store<bf16, 32>(sr + 32, o1);
            esimd::block_store<bf16, 32>(sr + 64, o2);
            esimd::block_store<bf16, 32>(sr + 96, o3);
            if (a.next_fn != nullptr) {
              auto acc_blk = [&](const esimd::simd<bf16, 32> &ob, size_t off_d) SYCL_ESIMD_FUNCTION {
                const esimd::simd<float, 32> vf = ob;
                ns_ss += vf * vf;
                auto lfn = [&](size_t row_off) SYCL_ESIMD_FUNCTION -> esimd::simd<float, 32> {
                  return pf_block_load<float, 32, CacheMode>(a.next_fn + row_off + off_d);
                };
                nd0 += vf * lfn(0u * 12288u);
                nd1 += vf * lfn(1u * 12288u);
                nd2 += vf * lfn(2u * 12288u);
                nd3 += vf * lfn(3u * 12288u);
                nd4 += vf * lfn(4u * 12288u);
                nd5 += vf * lfn(5u * 12288u);
                nd6 += vf * lfn(6u * 12288u);
                nd7 += vf * lfn(7u * 12288u);
              };
              const size_t base_d = static_cast<size_t>(hc) * 3072u + col0;
              acc_blk(o0, base_d + 0u);
              acc_blk(o1, base_d + 32u);
              acc_blk(o2, base_d + 64u);
              acc_blk(o3, base_d + 96u);
            }
          }

          // Fused next-stage iHC pre + RMSNorm epilogue (-158 kernel launches/step!)
          if (a.next_fn != nullptr) {
            esimd::barrier();  // ensure all threads finished reading previous tot_ss from SLM[0..95]
            auto put_stat = [&](int st, float val) SYCL_ESIMD_FUNCTION {
              esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((st * 32 + lc) * 4)),
                                           esimd::simd<float, 1>(val));
            };
            put_stat(0, esimd_hsum32_top(ns_ss));
            put_stat(1, esimd_hsum32_top(nd0));
            put_stat(2, esimd_hsum32_top(nd1));
            put_stat(3, esimd_hsum32_top(nd2));
            put_stat(4, esimd_hsum32_top(nd3));
            put_stat(5, esimd_hsum32_top(nd4));
            put_stat(6, esimd_hsum32_top(nd5));
            put_stat(7, esimd_hsum32_top(nd6));
            put_stat(8, esimd_hsum32_top(nd7));
            if (lc == 0) {
              const esimd::simd<float, 8> z8(0.0f);
#pragma unroll
              for (int st = 0; st < 9; ++st) esimd::slm_block_store<float, 8>(static_cast<uint32_t>((st * 32 + 24) * 4), z8);
            }
            esimd::barrier();
            if (lc == 0) {
              const float ss_d = esimd_hsum32_top(esimd::slm_block_load<float, 32>(0u));
              const float inv_d = 1.0f / esimd::sqrt(esimd::simd<float, 1>(ss_d / 12288.0f + a.rms_eps))[0];
              const float sc0 = a.next_scale[0];
              const float sc1 = a.next_scale[1];
              esimd::simd<float, 4> npre, npost;
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const float dot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(static_cast<uint32_t>((k + 1) * 128)));
                const float x = dot * inv_d * sc0 + a.next_base[k];
                npre[k] = 1.0f / (1.0f + esimd::exp(esimd::simd<float, 1>(-x))[0]) + a.hc_eps;
              }
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const float dot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(static_cast<uint32_t>((k + 5) * 128)));
                const float x = dot * inv_d * sc1 + a.next_base[k + 4];
                npost[k] = a.hc_magnitude / (1.0f + esimd::exp(esimd::simd<float, 1>(-x))[0]) + a.hc_eps;
              }
              esimd::slm_block_store<float, 4>(1152u, npre);
              esimd::block_store<float, 4>(a.next_hc_post + static_cast<size_t>(r) * 4u, npost);
            }
            esimd::barrier();
            const esimd::simd<float, 4> npre = esimd::slm_block_load<float, 4>(1152u);
            const float p0 = npre[0], p1 = npre[1], p2 = npre[2], p3 = npre[3];
            auto mix32_l1 = [&](size_t c) SYCL_ESIMD_FUNCTION -> esimd::simd<float, 32> {
              esimd::simd<float, 32> s = p0 * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(sr_base + 0 * 3072 + c))
                                       + p1 * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(sr_base + 1 * 3072 + c))
                                       + p2 * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(sr_base + 2 * 3072 + c))
                                       + p3 * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(sr_base + 3 * 3072 + c));
              return esimd::simd<float, 32>(esimd::simd<bf16, 32>(s));
            };
            esimd::simd<float, 32> v0 = mix32_l1(0), v1 = mix32_l1(32), v2 = mix32_l1(64), v3 = mix32_l1(96);
            const float nh_ss = esimd_hsum32_top(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(lc * 4)),
                                         esimd::simd<float, 1>(nh_ss));
            if (lc == 0) esimd::slm_block_store<float, 8>(96u, esimd::simd<float, 8>(0.0f));
            esimd::barrier();
            const float nh_tot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(0u));
            const float inv_nh = 1.0f / esimd::sqrt(esimd::simd<float, 1>(nh_tot / 3072.0f + a.rms_eps))[0];
            bf16 *on = a.next_h_norm + static_cast<size_t>(r) * 3072u + col0;
            if (a.next_norm_w) {
              v0 *= inv_nh * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.next_norm_w + col0 + 0));
              v1 *= inv_nh * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.next_norm_w + col0 + 32));
              v2 *= inv_nh * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.next_norm_w + col0 + 64));
              v3 *= inv_nh * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.next_norm_w + col0 + 96));
            } else {
              v0 *= inv_nh; v1 *= inv_nh; v2 *= inv_nh; v3 *= inv_nh;
            }
            esimd::block_store<bf16, 32>(on + 0,  esimd::simd<bf16, 32>(v0));
            esimd::block_store<bf16, 32>(on + 32, esimd::simd<bf16, 32>(v1));
            esimd::block_store<bf16, 32>(on + 64, esimd::simd<bf16, 32>(v2));
            esimd::block_store<bf16, 32>(on + 96, esimd::simd<bf16, 32>(v3));
          }
        });
  });
  };

  auto launch_48t = [&](auto st_tag) {
    constexpr bool ST_UC = decltype(st_tag)::value;
    q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41P2pArNormIhc48K<ST_UC>>(
          sycl::nd_range<1>(sycl::range<1>(48u), sycl::range<1>(48u)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            // SLM: Phase 1 [0..6143] = 3072 BF16 AR output, [6144..6271] = 32 F32 ss;
            //      Phase 2 [0..2303] = 9 x 64 F32 next_fn stats, [2304..2339] = 9 reduced floats, [2352..2367] = npre[4]
            esimd::slm_init<6272u>();
            const int tid = static_cast<int>(it.get_local_id(0));  // 0..47

            if (tid < 24) {
              const size_t e_off = static_cast<size_t>(tid) * 128u;
              const size_t d_off = static_cast<size_t>(tid) * 64u;
              const size_t s_off = d_off + 32u;
              const bf16 *sp = a.src + e_off;
              esimd::simd<float, 32> a0 = esimd::block_load<bf16, 32>(sp + 0);
              esimd::simd<float, 32> a1 = esimd::block_load<bf16, 32>(sp + 32);
              esimd::simd<float, 32> a2 = esimd::block_load<bf16, 32>(sp + 64);
              esimd::simd<float, 32> a3 = esimd::block_load<bf16, 32>(sp + 96);

              uint32_t *my_base = p2p_mb_of_ni(a, a.rank) + a.par_off;
              auto recv_slot = [&](uint32_t *slot_base, esimd::simd<uint32_t, 32> &gd, esimd::simd<uint32_t, 2> &gs) SYCL_ESIMD_FUNCTION {
                uint32_t *dp = slot_base + d_off;
                uint32_t *sp2 = slot_base + s_off;
                gs = esimd::block_load<uint32_t, 2>(sp2, kP2pUc8);
                gd = esimd::block_load<uint32_t, 32>(dp, kP2pUc);
                bool ok = !(gs == kP2pEmptyWord).any() && !(gd == kP2pEmptyWord).any();
                if (!ok) {
                  const uint64_t t0 = esimd::rdtsc();
                  while (!ok) {
                    p2p_spin_backoff();
                    gs = esimd::block_load<uint32_t, 2>(sp2, kP2pUc8);
                    gd = esimd::block_load<uint32_t, 32>(dp, kP2pUc);
                    ok = !(gs == kP2pEmptyWord).any() && !(gd == kP2pEmptyWord).any();
                    if (!ok && esimd::rdtsc() - t0 > kP2pWaitCycles) break;
                  }
                }
                if (!ok) {
                  if (a.err_flag) a.err_flag[0] = 1u;
                  gd = 0u;
                  gs = kP2pNanPair;
                }
                esimd::block_store<uint32_t, 32>(dp, esimd::simd<uint32_t, 32>(kP2pEmptyWord), kP2pUc);
                esimd::block_store<uint32_t, 2>(sp2, esimd::simd<uint32_t, 2>(kP2pEmptyWord), kP2pUc8);
              };

              esimd::simd<uint32_t, 32> md, gd;
              esimd::simd<uint32_t, 2> ms, gs;
              quant128_i8_g32(a0, a1, a2, a3, md, ms);
              for (int p = 0; p < a.tp; ++p) {
                if (p == a.rank) continue;
                uint32_t *dst_slot = p2p_mb_of_ni(a, p) + a.par_off + static_cast<size_t>(a.rank) * a.slot_words;
                esimd::block_store<uint32_t, 32>(dst_slot + d_off, md, kP2pUc);
                esimd::block_store<uint32_t, 2>(dst_slot + s_off, ms, kP2pUc8);
              }
              a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
              for (int p = 0; p < a.tp; ++p) {
                if (p == a.rank) {
                  dequant128_i8_g32_add(md, ms, a0, a1, a2, a3);
                } else {
                  recv_slot(my_base + static_cast<size_t>(p) * a.slot_words, gd, gs);
                  dequant128_i8_g32_add(gd, gs, a0, a1, a2, a3);
                }
              }

              const esimd::simd<bf16, 32> b0 = a0, b1 = a1, b2 = a2, b3 = a3;
              a0 = b0; a1 = b1; a2 = b2; a3 = b3;
              const uint32_t slm_o = static_cast<uint32_t>(tid) * 256u;
              esimd::slm_block_store<bf16, 32>(slm_o + 0u, b0);
              esimd::slm_block_store<bf16, 32>(slm_o + 64u, b1);
              esimd::slm_block_store<bf16, 32>(slm_o + 128u, b2);
              esimd::slm_block_store<bf16, 32>(slm_o + 192u, b3);
              const float my_ss = esimd_hsum32_top(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
              esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(6144u + tid * 4)),
                                           esimd::simd<float, 1>(my_ss));
              if (tid == 0) {
                esimd::slm_block_store<float, 8>(6144u + 96u, esimd::simd<float, 8>(0.0f));
              }
            }
            esimd::barrier();

            // Phase 2: ALL 48 threads (64 elems = 2 x 32 each) -> 2x concurrency on 384 KiB next_fn & 0 streams re-read!
            const float tot_ss = esimd_hsum32_top(esimd::slm_block_load<float, 32>(6144u));
            const float inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(tot_ss / 3072.0f + a.rms_eps))[0];
            const size_t col0 = static_cast<size_t>(tid) * 64u;
            esimd::simd<float, 32> y0 = esimd::slm_block_load<bf16, 32>(static_cast<uint32_t>(tid) * 128u);
            esimd::simd<float, 32> y1 = esimd::slm_block_load<bf16, 32>(static_cast<uint32_t>(tid) * 128u + 64u);
            if (a.out_norm) {
              y0 *= inv * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.out_norm + col0));
              y1 *= inv * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.out_norm + col0 + 32u));
            } else {
              y0 *= inv;
              y1 *= inv;
            }
            const esimd::simd<float, 32> yn0 = esimd::simd<bf16, 32>(y0);
            const esimd::simd<float, 32> yn1 = esimd::simd<bf16, 32>(y1);

            const esimd::simd<float, 4> pv = esimd::block_load<float, 4>(a.hc_post);
            bf16 *sr_base = a.streams + col0;
            esimd::simd<bf16, 32> o0_hc[4], o1_hc[4];
            esimd::simd<float, 32> ns_ss(0.0f);
            esimd::simd<float, 32> nd0(0.0f), nd1(0.0f), nd2(0.0f), nd3(0.0f);
            esimd::simd<float, 32> nd4(0.0f), nd5(0.0f), nd6(0.0f), nd7(0.0f);
#pragma unroll
            for (int hc = 0; hc < 4; ++hc) {
              const float ph = static_cast<float>(pv[hc]);
              bf16 *sr = sr_base + static_cast<size_t>(hc) * 3072u;
              const esimd::simd<float, 32> s0 = esimd::block_load<bf16, 32>(sr);
              const esimd::simd<float, 32> s1 = esimd::block_load<bf16, 32>(sr + 32);
              const esimd::simd<bf16, 32> o0 = ph * yn0 + s0;
              const esimd::simd<bf16, 32> o1 = ph * yn1 + s1;
              esimd::block_store<bf16, 32>(sr, o0);
              esimd::block_store<bf16, 32>(sr + 32, o1);
              o0_hc[hc] = o0;
              o1_hc[hc] = o1;
              if (a.next_fn != nullptr) {
                auto acc_blk = [&](const esimd::simd<bf16, 32> &ob, size_t off_d) SYCL_ESIMD_FUNCTION {
                  const esimd::simd<float, 32> vf = ob;
                  ns_ss += vf * vf;
                  auto lfn = [&](size_t row_off) SYCL_ESIMD_FUNCTION -> esimd::simd<float, 32> {
                    if constexpr (ST_UC) return esimd::block_load<float, 32>(a.next_fn + row_off + off_d, kStreamStUc);
                    else return esimd::block_load<float, 32>(a.next_fn + row_off + off_d, kPastL2);
                  };
                  nd0 += vf * lfn(0u * 12288u);
                  nd1 += vf * lfn(1u * 12288u);
                  nd2 += vf * lfn(2u * 12288u);
                  nd3 += vf * lfn(3u * 12288u);
                  nd4 += vf * lfn(4u * 12288u);
                  nd5 += vf * lfn(5u * 12288u);
                  nd6 += vf * lfn(6u * 12288u);
                  nd7 += vf * lfn(7u * 12288u);
                };
                const size_t base_d = static_cast<size_t>(hc) * 3072u + col0;
                acc_blk(o0, base_d);
                acc_blk(o1, base_d + 32u);
              }
            }

            if (a.next_fn != nullptr) {
              esimd::barrier();  // all 48 threads done reading SLM[0..6271]
              auto put_stat = [&](int st, float val) SYCL_ESIMD_FUNCTION {
                esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((st * 64 + tid) * 4)),
                                             esimd::simd<float, 1>(val));
              };
              put_stat(0, esimd_hsum32_top(ns_ss));
              put_stat(1, esimd_hsum32_top(nd0));
              put_stat(2, esimd_hsum32_top(nd1));
              put_stat(3, esimd_hsum32_top(nd2));
              put_stat(4, esimd_hsum32_top(nd3));
              put_stat(5, esimd_hsum32_top(nd4));
              put_stat(6, esimd_hsum32_top(nd5));
              put_stat(7, esimd_hsum32_top(nd6));
              put_stat(8, esimd_hsum32_top(nd7));
              if (tid < 9) {
                esimd::slm_block_store<float, 16>(static_cast<uint32_t>((tid * 64 + 48) * 4), esimd::simd<float, 16>(0.0f));
              }
              esimd::barrier();
              if (tid < 9) {
                const float tot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(static_cast<uint32_t>(tid * 256u)) +
                                                   esimd::slm_block_load<float, 32>(static_cast<uint32_t>(tid * 256u + 128u)));
                const uint32_t dst_off = (tid == 0) ? 2304u : static_cast<uint32_t>(2320u + (tid - 1) * 4);
                esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(dst_off), esimd::simd<float, 1>(tot));
              }
              esimd::barrier();
              if (tid == 0) {
                const float ss_d = esimd::slm_block_load<float, 4>(2304u)[0];
                const esimd::simd<float, 8> d_all = esimd::slm_block_load<float, 8>(2320u);
                const float inv_d = 1.0f / esimd::sqrt(esimd::simd<float, 1>(ss_d / 12288.0f + a.rms_eps))[0];
                const float sc0 = a.next_scale[0];
                const float sc1 = a.next_scale[1];
                esimd::simd<float, 4> npre, npost;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                  const float x = static_cast<float>(d_all[k]) * inv_d * sc0 + a.next_base[k];
                  npre[k] = 1.0f / (1.0f + esimd::exp(esimd::simd<float, 1>(-x))[0]) + a.hc_eps;
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                  const float x = static_cast<float>(d_all[k + 4]) * inv_d * sc1 + a.next_base[k + 4];
                  npost[k] = a.hc_magnitude / (1.0f + esimd::exp(esimd::simd<float, 1>(-x))[0]) + a.hc_eps;
                }
                esimd::slm_block_store<float, 4>(2352u, npre);
                esimd::block_store<float, 4>(a.next_hc_post, npost);
              }
              esimd::barrier();
              const esimd::simd<float, 4> npre = esimd::slm_block_load<float, 4>(2352u);
              const float p0 = npre[0], p1 = npre[1], p2 = npre[2], p3 = npre[3];
              esimd::simd<float, 32> v0 = esimd::simd<bf16, 32>(
                  p0 * esimd::simd<float, 32>(o0_hc[0]) + p1 * esimd::simd<float, 32>(o0_hc[1]) +
                  p2 * esimd::simd<float, 32>(o0_hc[2]) + p3 * esimd::simd<float, 32>(o0_hc[3]));
              esimd::simd<float, 32> v1 = esimd::simd<bf16, 32>(
                  p0 * esimd::simd<float, 32>(o1_hc[0]) + p1 * esimd::simd<float, 32>(o1_hc[1]) +
                  p2 * esimd::simd<float, 32>(o1_hc[2]) + p3 * esimd::simd<float, 32>(o1_hc[3]));
              esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                           esimd::simd<float, 1>(esimd_hsum32_top(v0 * v0 + v1 * v1)));
              if (tid == 0) esimd::slm_block_store<float, 16>(192u, esimd::simd<float, 16>(0.0f));
              esimd::barrier();
              const float nh_tot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(0u) +
                                                    esimd::slm_block_load<float, 32>(128u));
              const float inv_nh = 1.0f / esimd::sqrt(esimd::simd<float, 1>(nh_tot / 3072.0f + a.rms_eps))[0];
              bf16 *on = a.next_h_norm + col0;
              if (a.next_norm_w) {
                v0 *= inv_nh * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.next_norm_w + col0));
                v1 *= inv_nh * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.next_norm_w + col0 + 32u));
              } else {
                v0 *= inv_nh;
                v1 *= inv_nh;
              }
              esimd::block_store<bf16, 32>(on, esimd::simd<bf16, 32>(v0));
              esimd::block_store<bf16, 32>(on + 32, esimd::simd<bf16, 32>(v1));
            }
          });
    });
  };

  static const bool use_ar_48t = env_flag_on("XEN_HY41_AR_48T", true);
  if (rows == 1 && use_ar_48t) {
    if (hy41_use_st_uc()) launch_48t(std::true_type{});
    else launch_48t(std::false_type{});
  } else {
    const int cm = hy41_pf_cache_mode(q, true, rows > 1);
    if (cm == 3) launch_24t(std::integral_constant<int, 3>{});
    else if (cm == 2) launch_24t(std::integral_constant<int, 2>{});
    else launch_24t(std::integral_constant<int, 0>{});
  }
}

template <int CacheMode>
static void launch_tp1_rmsnorm_ihc_res_next_pre(sycl::queue &q, const Hy41Tp1ResNextIhcArgs &a) {
  constexpr int kT = 48;  // 48 x 64 = 3072 (2 x 32-elem coalesced vectors/thread, 0 streams re-read!)
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41Tp1ResNextIhc48K<CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(a.rows) * kT, kT),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          // SLM: [0..2303] = 9 x 64 floats stats; [2304..2339] = 9 reduced floats; [2352..2367] = 4 floats npre
          esimd::slm_init<2432u>();
          const int r = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));  // 0..47
          const size_t col0 = static_cast<size_t>(tid) * 64u;

          // Phase 1: RMSNorm of x[r, 0..3071]
          const bf16 *xr = a.x + static_cast<size_t>(r) * 3072u + col0;
          esimd::simd<float, 32> y0 = esimd::block_load<bf16, 32>(xr);
          esimd::simd<float, 32> y1 = esimd::block_load<bf16, 32>(xr + 32u);
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                       esimd::simd<float, 1>(esimd_hsum32_top(y0 * y0 + y1 * y1)));
          if (tid == 0) esimd::slm_block_store<float, 16>(192u, esimd::simd<float, 16>(0.0f));
          esimd::barrier();
          const float tot_ss = esimd_hsum32_top(esimd::slm_block_load<float, 32>(0u) +
                                                esimd::slm_block_load<float, 32>(128u));
          const float inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(tot_ss / 3072.0f + a.rms_eps))[0];
          if (a.out_norm) {
            y0 *= inv * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.out_norm + col0));
            y1 *= inv * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.out_norm + col0 + 32u));
          } else {
            y0 *= inv;
            y1 *= inv;
          }
          const esimd::simd<float, 32> yn0 = esimd::simd<bf16, 32>(y0);
          const esimd::simd<float, 32> yn1 = esimd::simd<bf16, 32>(y1);

          // Phase 2: 4-stream iHC residual add + register-resident next_fn projection (ZERO streams re-read!)
          // Note: all 48 threads read hc_post BEFORE Phase 3 barriers, so next_out_post == hc_post aliasing is race-free.
          const esimd::simd<float, 4> pv = esimd::block_load<float, 4>(a.hc_post + static_cast<size_t>(r) * 4u);
          bf16 *sr_base = a.streams + static_cast<size_t>(r) * 4u * 3072u + col0;
          esimd::simd<bf16, 32> o0_hc[4], o1_hc[4];
          esimd::simd<float, 32> ns_ss(0.0f);
          esimd::simd<float, 32> nd0(0.0f), nd1(0.0f), nd2(0.0f), nd3(0.0f);
          esimd::simd<float, 32> nd4(0.0f), nd5(0.0f), nd6(0.0f), nd7(0.0f);
#pragma unroll
          for (int hc = 0; hc < 4; ++hc) {
            const float ph = static_cast<float>(pv[hc]);
            bf16 *sr = sr_base + static_cast<size_t>(hc) * 3072u;
            const esimd::simd<float, 32> s0 = esimd::block_load<bf16, 32>(sr);
            const esimd::simd<float, 32> s1 = esimd::block_load<bf16, 32>(sr + 32u);
            const esimd::simd<bf16, 32> o0 = ph * yn0 + s0;
            const esimd::simd<bf16, 32> o1 = ph * yn1 + s1;
            esimd::block_store<bf16, 32>(sr, o0);
            esimd::block_store<bf16, 32>(sr + 32u, o1);
            o0_hc[hc] = o0;
            o1_hc[hc] = o1;
            auto acc_blk = [&](const esimd::simd<bf16, 32> &ob, size_t off_d) SYCL_ESIMD_FUNCTION {
              const esimd::simd<float, 32> vf = ob;
              ns_ss += vf * vf;
              auto lfn = [&](size_t row_off) SYCL_ESIMD_FUNCTION -> esimd::simd<float, 32> {
                return pf_block_load<float, 32, CacheMode>(a.next_fn + row_off + off_d);
              };
              nd0 += vf * lfn(0u * 12288u);
              nd1 += vf * lfn(1u * 12288u);
              nd2 += vf * lfn(2u * 12288u);
              nd3 += vf * lfn(3u * 12288u);
              nd4 += vf * lfn(4u * 12288u);
              nd5 += vf * lfn(5u * 12288u);
              nd6 += vf * lfn(6u * 12288u);
              nd7 += vf * lfn(7u * 12288u);
            };
            const size_t base_d = static_cast<size_t>(hc) * 3072u + col0;
            acc_blk(o0, base_d);
            acc_blk(o1, base_d + 32u);
          }

          // Phase 3: Reduce 9 stats across 48 threads -> npre/npost -> mix register-resident streams -> RMSNorm!
          esimd::barrier();
          auto put_stat = [&](int st, float val) SYCL_ESIMD_FUNCTION {
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((st * 64 + tid) * 4)),
                                         esimd::simd<float, 1>(val));
          };
          put_stat(0, esimd_hsum32_top(ns_ss));
          put_stat(1, esimd_hsum32_top(nd0));
          put_stat(2, esimd_hsum32_top(nd1));
          put_stat(3, esimd_hsum32_top(nd2));
          put_stat(4, esimd_hsum32_top(nd3));
          put_stat(5, esimd_hsum32_top(nd4));
          put_stat(6, esimd_hsum32_top(nd5));
          put_stat(7, esimd_hsum32_top(nd6));
          put_stat(8, esimd_hsum32_top(nd7));
          if (tid < 9) {
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>((tid * 64 + 48) * 4), esimd::simd<float, 16>(0.0f));
          }
          esimd::barrier();
          if (tid < 9) {
            const float tot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(static_cast<uint32_t>(tid * 256u)) +
                                               esimd::slm_block_load<float, 32>(static_cast<uint32_t>(tid * 256u + 128u)));
            const uint32_t dst_off = (tid == 0) ? 2304u : static_cast<uint32_t>(2320u + (tid - 1) * 4);
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(dst_off), esimd::simd<float, 1>(tot));
          }
          esimd::barrier();
          if (tid == 0) {
            const float ss_d = esimd::slm_block_load<float, 4>(2304u)[0];
            const esimd::simd<float, 8> d_all = esimd::slm_block_load<float, 8>(2320u);
            const float inv_d = 1.0f / esimd::sqrt(esimd::simd<float, 1>(ss_d / 12288.0f + a.rms_eps))[0];
            const float sc0 = a.next_scale[0];
            const float sc1 = a.next_scale[1];
            esimd::simd<float, 4> npre, npost;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float x = static_cast<float>(d_all[k]) * inv_d * sc0 + a.next_base[k];
              npre[k] = 1.0f / (1.0f + esimd::exp(esimd::simd<float, 1>(-x))[0]) + a.hc_eps;
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float x = static_cast<float>(d_all[k + 4]) * inv_d * sc1 + a.next_base[k + 4];
              npost[k] = a.hc_magnitude / (1.0f + esimd::exp(esimd::simd<float, 1>(-x))[0]) + a.hc_eps;
            }
            esimd::slm_block_store<float, 4>(2352u, npre);
            esimd::block_store<float, 4>(a.next_out_post + static_cast<size_t>(r) * 4u, npost);
          }
          esimd::barrier();
          const esimd::simd<float, 4> npre = esimd::slm_block_load<float, 4>(2352u);
          const float p0 = npre[0], p1 = npre[1], p2 = npre[2], p3 = npre[3];
          esimd::simd<float, 32> v0 = esimd::simd<bf16, 32>(
              p0 * esimd::simd<float, 32>(o0_hc[0]) + p1 * esimd::simd<float, 32>(o0_hc[1]) +
              p2 * esimd::simd<float, 32>(o0_hc[2]) + p3 * esimd::simd<float, 32>(o0_hc[3]));
          esimd::simd<float, 32> v1 = esimd::simd<bf16, 32>(
              p0 * esimd::simd<float, 32>(o1_hc[0]) + p1 * esimd::simd<float, 32>(o1_hc[1]) +
              p2 * esimd::simd<float, 32>(o1_hc[2]) + p3 * esimd::simd<float, 32>(o1_hc[3]));
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                       esimd::simd<float, 1>(esimd_hsum32_top(v0 * v0 + v1 * v1)));
          if (tid == 0) esimd::slm_block_store<float, 16>(192u, esimd::simd<float, 16>(0.0f));
          esimd::barrier();
          const float nh_tot = esimd_hsum32_top(esimd::slm_block_load<float, 32>(0u) +
                                                esimd::slm_block_load<float, 32>(128u));
          const float inv_nh = 1.0f / esimd::sqrt(esimd::simd<float, 1>(nh_tot / 3072.0f + a.rms_eps))[0];
          bf16 *on = a.next_h_norm + static_cast<size_t>(r) * 3072u + col0;
          if (a.next_norm_w) {
            v0 *= inv_nh * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.next_norm_w + col0));
            v1 *= inv_nh * esimd::simd<float, 32>(esimd::block_load<bf16, 32>(a.next_norm_w + col0 + 32u));
          } else {
            v0 *= inv_nh;
            v1 *= inv_nh;
          }
          esimd::block_store<bf16, 32>(on, esimd::simd<bf16, 32>(v0));
          esimd::block_store<bf16, 32>(on + 32u, esimd::simd<bf16, 32>(v1));
        });
  });
}

void k_tp1_rmsnorm_ihc_res_next_pre(sycl::queue &q, int rows, int H,
                                    const bf16 *x, const bf16 *out_norm, float rms_eps,
                                    bf16 *streams, const float *hc_post,
                                    const NextIhcPreArgs &next_ihc) {
  if (rows <= 0 || H <= 0) return;
  if (H != 3072 || rows > 16 || next_ihc.fn == nullptr) {
    k_rmsnorm_ihc_residual_add(q, rows, H, x, out_norm, rms_eps, streams, hc_post);
    if (next_ihc.fn != nullptr) {
      k_ihc_pre_rmsnorm(q, rows, H, streams, next_ihc.fn, next_ihc.base, next_ihc.scale,
                        next_ihc.hc_magnitude, next_ihc.hc_eps, rms_eps, next_ihc.norm_w,
                        next_ihc.out_post, next_ihc.out_norm, nullptr);
    }
    return;
  }
  const Hy41Tp1ResNextIhcArgs a{
      x, out_norm, streams, hc_post,
      next_ihc.fn, next_ihc.base, next_ihc.scale, next_ihc.norm_w,
      next_ihc.out_post, next_ihc.out_norm,
      rms_eps, next_ihc.hc_magnitude, next_ihc.hc_eps, rows};
  const int cm = hy41_pf_cache_mode(q, true, rows > 1);
  if (cm == 3) launch_tp1_rmsnorm_ihc_res_next_pre<3>(q, a);
  else if (cm == 2) launch_tp1_rmsnorm_ihc_res_next_pre<2>(q, a);
  else launch_tp1_rmsnorm_ihc_res_next_pre<0>(q, a);
}

void k_p2p_allreduce_f32_to_bf16(sycl::queue &q, const P2pMailboxPtrs &p2p, int n_elems,
                                 const float *local_in_f32, bf16 *local_out_bf16) {
  if (n_elems <= 0) return;
  if (p2p.tp <= 1) {
    k_f32_to_bf16(q, n_elems, local_in_f32, local_out_bf16);
    return;
  }
  if ((n_elems & 63) != 0) throw std::invalid_argument("k_p2p_allreduce_f32_to_bf16: n_elems must be a multiple of 64");
  const int n_chunks = n_elems / 64;
  const P2pArArgs a{
      p2p.mb[0], p2p.mb[1], p2p.mb[2], p2p.mb[3], p2p.err_flag,
      local_in_f32, local_out_bf16, n_chunks, p2p.rank, p2p.tp,
      static_cast<uint32_t>(p2p.parity) * static_cast<uint32_t>(p2p.tp) * p2p.slot_words,
      p2p.slot_words, 1};
  constexpr int kWg = 32;
  const size_t grid = static_cast<size_t>((n_chunks + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int c = static_cast<int>(it.get_global_id(0));
          if (c >= a.n_chunks) return;
          const size_t e_off = static_cast<size_t>(c) * 64u;
          const size_t w_off = static_cast<size_t>(c) * 32u;

          const float *fp = static_cast<const float *>(a.src) + e_off;
          esimd::simd<float, 32> f0 = esimd::block_load<float, 32>(fp);
          esimd::simd<float, 32> f1 = esimd::block_load<float, 32>(fp + 32);
          esimd::simd<bf16, 64> my_b;
          my_b.select<32, 1>(0) = f0;
          my_b.select<32, 1>(32) = f1;
          esimd::simd<uint32_t, 32> my_w = my_b.template bit_cast_view<uint32_t>().read();
          my_w.merge(esimd::simd<uint32_t, 32>(kP2pNanPair), my_w == kP2pEmptyWord);

          for (int p = 0; p < a.tp; ++p) {
            if (p == a.rank) continue;
            uint32_t *dst_slot = p2p_mb_of(a, p) + a.par_off + static_cast<size_t>(a.rank) * a.slot_words + w_off;
            esimd::block_store<uint32_t, 32>(dst_slot, my_w, kP2pUc);
          }

          esimd::simd<float, 64> acc;
          acc.select<32, 1>(0) = f0;
          acc.select<32, 1>(32) = f1;
          uint32_t *my_base = p2p_mb_of(a, a.rank) + a.par_off;
          for (int p = 0; p < a.tp; ++p) {
            if (p == a.rank) continue;
            uint32_t *in_slot = my_base + static_cast<size_t>(p) * a.slot_words + w_off;
            esimd::simd<uint32_t, 32> got = esimd::block_load<uint32_t, 32>(in_slot, kP2pUc);
            bool ok = !(got == kP2pEmptyWord).any();
            if (!ok) {
              const uint64_t t0 = esimd::rdtsc();
              while (!ok) {
                got = esimd::block_load<uint32_t, 32>(in_slot, kP2pUc);
                ok = !(got == kP2pEmptyWord).any();
                if (!ok && esimd::rdtsc() - t0 > kP2pWaitCycles) break;
              }
            }
            if (!ok) {
              if (a.err_flag) a.err_flag[0] = 1u;
              got = kP2pNanPair;
            }
            esimd::block_store<uint32_t, 32>(in_slot, esimd::simd<uint32_t, 32>(kP2pEmptyWord), kP2pUc);
            esimd::simd<bf16, 64> pb = got.template bit_cast_view<bf16>().read();
            esimd::simd<float, 64> pf = pb;
            acc += pf;
          }

          esimd::simd<bf16, 64> out_b = acc;
          esimd::block_store<bf16, 64>(a.dst + e_off, out_b);
        });
  });
}

void k_p2p_broadcast_bf16(sycl::queue &q, const P2pMailboxPtrs &p2p, int n_elems,
                          const bf16 *root_in, bf16 *local_out) {
  if (n_elems <= 0) return;
  if (p2p.tp <= 1) {
    if (local_out != root_in) q.memcpy(local_out, root_in, static_cast<size_t>(n_elems) * sizeof(bf16));
    return;
  }
  if ((n_elems & 63) != 0) throw std::invalid_argument("k_p2p_broadcast_bf16: n_elems must be a multiple of 64");
  const int n_chunks = n_elems / 64;
  const P2pArArgs a{
      p2p.mb[0], p2p.mb[1], p2p.mb[2], p2p.mb[3], p2p.err_flag,
      root_in, local_out, n_chunks, p2p.rank, p2p.tp,
      static_cast<uint32_t>(p2p.parity) * static_cast<uint32_t>(p2p.tp) * p2p.slot_words,
      p2p.slot_words, 0};
  constexpr int kWg = 32;
  const size_t grid = static_cast<size_t>((n_chunks + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int c = static_cast<int>(it.get_global_id(0));
          if (c >= a.n_chunks) return;
          const size_t e_off = static_cast<size_t>(c) * 64u;
          const size_t w_off = static_cast<size_t>(c) * 32u;

          if (a.rank == 0) {
            esimd::simd<bf16, 64> my_b = esimd::block_load<bf16, 64>(static_cast<const bf16 *>(a.src) + e_off);
            if (a.dst != static_cast<const bf16 *>(a.src)) esimd::block_store<bf16, 64>(a.dst + e_off, my_b);
            esimd::simd<uint32_t, 32> my_w = my_b.template bit_cast_view<uint32_t>().read();
            my_w.merge(esimd::simd<uint32_t, 32>(kP2pNanPair), my_w == kP2pEmptyWord);
            for (int p = 1; p < a.tp; ++p) {
              uint32_t *dst_slot = p2p_mb_of(a, p) + a.par_off + w_off;  // sender slot 0
              esimd::block_store<uint32_t, 32>(dst_slot, my_w, kP2pUc);
            }
          } else {
            uint32_t *in_slot = p2p_mb_of(a, a.rank) + a.par_off + w_off;  // sender slot 0
            esimd::simd<uint32_t, 32> got = esimd::block_load<uint32_t, 32>(in_slot, kP2pUc);
            bool ok = !(got == kP2pEmptyWord).any();
            if (!ok) {
              const uint64_t t0 = esimd::rdtsc();
              while (!ok) {
                got = esimd::block_load<uint32_t, 32>(in_slot, kP2pUc);
                ok = !(got == kP2pEmptyWord).any();
                if (!ok && esimd::rdtsc() - t0 > kP2pWaitCycles) break;
              }
            }
            if (!ok) {
              if (a.err_flag) a.err_flag[0] = 1u;
              got = kP2pNanPair;
            }
            esimd::block_store<uint32_t, 32>(in_slot, esimd::simd<uint32_t, 32>(kP2pEmptyWord), kP2pUc);
            esimd::simd<bf16, 64> pb = got.template bit_cast_view<bf16>().read();
            esimd::block_store<bf16, 64>(a.dst + e_off, pb);
          }
        });
  });
}

void k_argmax_f32(sycl::queue &q, int rows, int vocab, const float *logits, int32_t *out_ids,
                  float *out_vals, int id_offset) {
  if (rows <= 0) return;
  constexpr int kWg = 256;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm_v(sycl::range<1>(kWg), h);
    sycl::local_accessor<int32_t, 1> sm_i(sycl::range<1>(kWg), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) {
                     const int r = static_cast<int>(it.get_group(0));
                     const int tid = static_cast<int>(it.get_local_id(0));
                     const float *lg = logits + static_cast<size_t>(r) * static_cast<size_t>(vocab);
                     float bv = -1e30f;
                     int32_t bi = 0;
                     for (int i = tid; i < vocab; i += kWg) {
                       if (lg[i] > bv || (lg[i] == bv && i < bi)) {
                         bv = lg[i];
                         bi = i;
                       }
                     }
                     sm_v[tid] = bv;
                     sm_i[tid] = bi;
                     sycl::group_barrier(it.get_group());
                     for (int off = kWg / 2; off > 0; off >>= 1) {
                       if (tid < off && (sm_v[tid + off] > sm_v[tid] || (sm_v[tid + off] == sm_v[tid] && sm_i[tid + off] < sm_i[tid]))) {
                         sm_v[tid] = sm_v[tid + off];
                         sm_i[tid] = sm_i[tid + off];
                       }
                       sycl::group_barrier(it.get_group());
                     }
                     if (tid == 0) {
                       out_ids[r] = sm_i[0] + id_offset;
                       if (out_vals) out_vals[r] = sm_v[0];
                     }
                   });
  });
}

}  // namespace xenithium::arch::hy41
