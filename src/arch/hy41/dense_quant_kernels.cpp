// B-Line · Hy4.1-flash SOA-16 I4_G32 & Q6_G32 Dense Linear + Tile-Banded ESIMD Kernels.
// Xe2 BMG-G31 ISA discipline:
//   - Zero mul/macl inside hot K-loops (pre-incremented 64B-aligned byte pointers).
//   - Dedicated M=1 direct hoisted-bias SIMD-16 FMA (sum(u_k*x_k) - B*sum(x_k): zero fsub/K, zero bitcast, zero dpas<8,1>!).
//   - 3-way A/B cache hint support via XEN_HY41_DENSE_CACHE=uc|stuc|cuc (L1UC_L3UC vs L1S_L3UC .st.uc vs L1C_L2UC kPastL2).
//   - Zero-divergence tile-homogeneous row/K banding preserving 100% of existing kernel fusions across TP=1..4.
#include "kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::hy41 {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

constexpr auto kDenseHintCached = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
    esimd::alignment<16>,
};

constexpr auto kDenseHintUc = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::uncached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

constexpr auto kDenseHintStUc = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

constexpr auto kDenseHintCUc = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

template <typename T, int N, int CACHE_MODE>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> dense_load(const T *p) {
  if constexpr (CACHE_MODE == 1) {
    return esimd::block_load<T, N>(p, kDenseHintUc);
  } else if constexpr (CACHE_MODE == 2) {
    return esimd::block_load<T, N>(p, kDenseHintStUc);
  } else if constexpr (CACHE_MODE == 3) {
    return esimd::block_load<T, N>(p, kDenseHintCUc);
  } else {
    return esimd::block_load<T, N>(p, kDenseHintCached);
  }
}

SYCL_ESIMD_FUNCTION inline float reduce_sum32(esimd::simd<float, 32> xf) {
  esimd::simd<float, 16> s16 = xf.select<16, 1>(0) + xf.select<16, 1>(16);
  esimd::simd<float, 8> s8 = s16.select<8, 1>(0) + s16.select<8, 1>(8);
  esimd::simd<float, 4> s4 = s8.select<4, 1>(0) + s8.select<4, 1>(4);
  const float f0 = s4[0], f1 = s4[1], f2 = s4[2], f3 = s4[3];
  return (f0 + f1) + (f2 + f3);
}

// Unpack one 16x16 half-block (32 u32 = 128 B) of I4_G32 into 256 BF16 in Xe2 dpas VNNI-2 B-layout.
template <int CACHE_MODE>
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 256> unpack_i4_half_bf16(const uint32_t *wp) {
  esimd::simd<uint32_t, 32> w32 = dense_load<uint32_t, 32, CACHE_MODE>(wp);
  const esimd::simd<uint32_t, 16> w_a = w32.select<16, 1>(0);
  const esimd::simd<uint32_t, 16> w_b = w32.select<16, 1>(16);
  const esimd::simd<float, 16> f8(8.0f);
  esimd::simd<uint32_t, 128> Bu32;
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    esimd::simd<float, 16> fe = esimd::convert<float>((w_a >> (8 * qi)) & 0xFu) - f8;
    esimd::simd<float, 16> fo = esimd::convert<float>((w_a >> (8 * qi + 4)) & 0xFu) - f8;
    Bu32.select<16, 1>(qi * 16) =
        (fe.bit_cast_view<uint32_t>() >> 16) | (fo.bit_cast_view<uint32_t>() & 0xFFFF0000u);
  }
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    esimd::simd<float, 16> fe = esimd::convert<float>((w_b >> (8 * qi)) & 0xFu) - f8;
    esimd::simd<float, 16> fo = esimd::convert<float>((w_b >> (8 * qi + 4)) & 0xFu) - f8;
    Bu32.select<16, 1>((4 + qi) * 16) =
        (fe.bit_cast_view<uint32_t>() >> 16) | (fo.bit_cast_view<uint32_t>() & 0xFFFF0000u);
  }
  return Bu32.bit_cast_view<bf16>().read();
}

// Unpack one 16x16 half-block (32 u32 lo4 + 16 u32 hi2 = 192 B) of Q6_G32 into 256 BF16 in dpas VNNI-2 B-layout.
template <int CACHE_MODE>
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 256> unpack_q6_half_bf16(const uint32_t *wp, const uint32_t *hp) {
  esimd::simd<uint32_t, 32> w32 = dense_load<uint32_t, 32, CACHE_MODE>(wp);
  esimd::simd<uint32_t, 16> h32 = dense_load<uint32_t, 16, CACHE_MODE>(hp);
  const esimd::simd<uint32_t, 16> w_a = w32.select<16, 1>(0);
  const esimd::simd<uint32_t, 16> w_b = w32.select<16, 1>(16);
  const esimd::simd<float, 16> f32(32.0f);
  esimd::simd<uint32_t, 128> Bu32;
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    const esimd::simd<uint32_t, 16> ue = ((w_a >> (8 * qi)) & 0xFu) | (((h32 >> (4 * qi)) & 0x3u) << 4);
    const esimd::simd<uint32_t, 16> uo = ((w_a >> (8 * qi + 4)) & 0xFu) | (((h32 >> (4 * qi + 2)) & 0x3u) << 4);
    esimd::simd<float, 16> fe = esimd::convert<float>(ue) - f32;
    esimd::simd<float, 16> fo = esimd::convert<float>(uo) - f32;
    Bu32.select<16, 1>(qi * 16) =
        (fe.bit_cast_view<uint32_t>() >> 16) | (fo.bit_cast_view<uint32_t>() & 0xFFFF0000u);
  }
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    const esimd::simd<uint32_t, 16> ue = ((w_b >> (8 * qi)) & 0xFu) | (((h32 >> (16 + 4 * qi)) & 0x3u) << 4);
    const esimd::simd<uint32_t, 16> uo = ((w_b >> (8 * qi + 4)) & 0xFu) | (((h32 >> (16 + 4 * qi + 2)) & 0x3u) << 4);
    esimd::simd<float, 16> fe = esimd::convert<float>(ue) - f32;
    esimd::simd<float, 16> fo = esimd::convert<float>(uo) - f32;
    Bu32.select<16, 1>((4 + qi) * 16) =
        (fe.bit_cast_view<uint32_t>() >> 16) | (fo.bit_cast_view<uint32_t>() & 0xFFFF0000u);
  }
  return Bu32.bit_cast_view<bf16>().read();
}

template <int CACHE_MODE>
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 256> unpack_q8_half_bf16(const int8_t *q8p) {
  esimd::simd<int8_t, 256> q = dense_load<int8_t, 256, CACHE_MODE>(q8p);
  return esimd::simd<bf16, 256>(esimd::simd<float, 256>(q));
}

struct DenseBandGpu {
  const void *w_lo;
  const void *w_hi;
  const bf16 *w_sc;
  int start;  // tile_start (row_banded) or g_start (k_banded)
  int end;    // tile_end   (row_banded) or g_end   (k_banded)
  int fmt;    // static_cast<int>(DenseFmt): 1=q8, 2=i4, 3=q6
  int pad;
};
static_assert(sizeof(DenseBandGpu) == 40, "compact DenseBandGpu");

struct Hy41DenseRowBandArgs {
  DenseBandGpu bands[4];
  const bf16 *bias;
  const bf16 *x;
  void *y;
  int rows;
  int N;
  int K;
  int ntiles;
  int ng;
  int n_bands;
  int add_to_out;
};
static_assert(sizeof(Hy41DenseRowBandArgs) <= 256, "compact row-band ESIMD payload");

struct Hy41DenseKBandArgs {
  DenseBandGpu bands[2];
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
static_assert(sizeof(Hy41DenseKBandArgs) <= 160, "compact k-band ESIMD payload");

struct Hy41RouteMoeInMixedArgs {
  DenseBandGpu bands[4];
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
  int n_bands;
};
static_assert(sizeof(Hy41RouteMoeInMixedArgs) <= 256, "compact route_moe_in mixed ESIMD payload");

template <typename OutT>
SYCL_ESIMD_FUNCTION inline void store_dense_16(const bf16 *bias, void *y, int N, int add_to_out,
                                               int row, int tile, esimd::simd<float, 16> v) {
  const int n0 = tile * 16;
  if (bias != nullptr) {
    esimd::simd<bf16, 16> bb = esimd::block_load<bf16, 16>(bias + n0);
    v += esimd::simd<float, 16>(bb);
  }
  if constexpr (std::is_same_v<OutT, float>) {
    float *dst = static_cast<float *>(y) + static_cast<size_t>(row) * static_cast<size_t>(N) + n0;
    esimd::block_store<float, 16>(dst, v);
  } else {
    bf16 *dst = static_cast<bf16 *>(y) + static_cast<size_t>(row) * static_cast<size_t>(N) + n0;
    if (add_to_out) {
      const esimd::simd<bf16, 16> vb = v;
      const esimd::simd<float, 16> vf = vb;
      const esimd::simd<float, 16> cur = esimd::block_load<bf16, 16>(dst);
      esimd::block_store<bf16, 16>(dst, esimd::simd<bf16, 16>(cur + vf));
    } else {
      esimd::block_store<bf16, 16>(dst, esimd::simd<bf16, 16>(v));
    }
  }
}

// ===========================================================================
// M=1 Direct Hoisted-Bias SIMD-16 FMA K-Loop (ZERO fsub/K, ZERO bitcast, ZERO dpas<8,1>!)
//   I4_G32: 1x 256B load + 32B scale = 288B/blk (1.89x less DRAM traffic than Q8_G32!)
//   Q6_G32: 1x 256B lo4 + 1x 128B hi2 + 32B scale = 416B/blk (1.31x less DRAM traffic than Q8_G32!)
//   Q8_G32: 2x 256B int8 + 32B scale = 544B/blk (exact match to launch_hy41_q8_vnni_m1_fma!)
// ===========================================================================
template <int CACHE_MODE>
SYCL_ESIMD_FUNCTION inline void run_band_kloop_m1_fma(
    const DenseBandGpu &b, int local_tile, int ng_band,
    int g_begin_local, int g_end_local, int x_g_offset,
    const bf16 *x, esimd::simd<float, 16> &acc) {
  if (g_begin_local >= g_end_local) return;
  const int n_steps = g_end_local - g_begin_local;
  const size_t blk0 = static_cast<size_t>(local_tile) * static_cast<size_t>(ng_band) +
                      static_cast<size_t>(g_begin_local);
  const bf16 *sp = b.w_sc + blk0 * 16u;
  const bf16 *xp = x + static_cast<size_t>(x_g_offset + g_begin_local) * 32u;

  if (b.fmt == static_cast<int>(DenseFmt::i4_g32)) {
    const uint32_t *wp = static_cast<const uint32_t *>(b.w_lo) + blk0 * 64u;
    for (int s = 0; s < n_steps; ++s) {
      esimd::simd<uint32_t, 64> w64 = dense_load<uint32_t, 64, CACHE_MODE>(wp);
      esimd::simd<float, 32> xf = esimd::block_load<bf16, 32>(xp);
      esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(sp);
      wp += 64;
      xp += 32;
      sp += 16;
      const float bias_sub = -8.0f * reduce_sum32(xf);
      esimd::simd<float, 16> gsum(bias_sub);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        esimd::simd<uint32_t, 16> w = w64.select<16, 1>(q * 16);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float xv = xf[q * 8 + j];
          gsum += esimd::convert<float>(w & 0xFu) * xv;
          if (j < 7) w >>= 4;
        }
      }
      acc += gsum * sc;
    }
  } else if (b.fmt == static_cast<int>(DenseFmt::q6_g32)) {
    const uint32_t *wp = static_cast<const uint32_t *>(b.w_lo) + blk0 * 64u;
    const uint32_t *hp = static_cast<const uint32_t *>(b.w_hi) + blk0 * 32u;
    for (int s = 0; s < n_steps; ++s) {
      esimd::simd<uint32_t, 64> w64 = dense_load<uint32_t, 64, CACHE_MODE>(wp);
      esimd::simd<uint32_t, 32> h32 = dense_load<uint32_t, 32, CACHE_MODE>(hp);
      esimd::simd<float, 32> xf = esimd::block_load<bf16, 32>(xp);
      esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(sp);
      wp += 64;
      hp += 32;
      xp += 32;
      sp += 16;
      const float bias_sub = -32.0f * reduce_sum32(xf);
      esimd::simd<float, 16> gsum(bias_sub);
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        esimd::simd<uint32_t, 16> h = h32.select<16, 1>(hi * 16);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          esimd::simd<uint32_t, 16> w = w64.select<16, 1>((hi * 2 + q) * 16);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            esimd::simd<uint32_t, 16> u6 = (w & 0xFu) | ((h & 0x3u) << 4);
            const float xv = xf[hi * 16 + q * 8 + j];
            gsum += esimd::convert<float>(u6) * xv;
            if (j < 7) w >>= 4;
            // h holds 16 2-bit hi-bits spanning both q=0 (k=0..7) and q=1 (k=8..15);
            // skip only the final dead shift at (q==1 && j==7).
            if (q == 0 || j < 7) h >>= 2;
          }
        }
      }
      acc += gsum * sc;
    }
  } else {
    const int8_t *q8p = static_cast<const int8_t *>(b.w_lo) + blk0 * 512u;
    for (int s = 0; s < n_steps; ++s) {
      esimd::simd<int8_t, 256> q0 = dense_load<int8_t, 256, CACHE_MODE>(q8p);
      esimd::simd<int8_t, 256> q1 = dense_load<int8_t, 256, CACHE_MODE>(q8p + 256);
      esimd::simd<float, 32> xf = esimd::block_load<bf16, 32>(xp);
      esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(sp);
      q8p += 512;
      xp += 32;
      sp += 16;
      esimd::simd<float, 16> gsum(0.0f);
#pragma unroll
      for (int kp = 0; kp < 8; ++kp) {
        const float x0 = xf[kp * 2 + 0];
        const float x1 = xf[kp * 2 + 1];
        esimd::simd<float, 16> w0 = q0.template select<16, 2>(kp * 32 + 0);
        esimd::simd<float, 16> w1 = q0.template select<16, 2>(kp * 32 + 1);
        gsum += w0 * x0 + w1 * x1;
      }
#pragma unroll
      for (int kp = 0; kp < 8; ++kp) {
        const float x0 = xf[16 + kp * 2 + 0];
        const float x1 = xf[16 + kp * 2 + 1];
        esimd::simd<float, 16> w0 = q1.template select<16, 2>(kp * 32 + 0);
        esimd::simd<float, 16> w1 = q1.template select<16, 2>(kp * 32 + 1);
        gsum += w0 * x0 + w1 * x1;
      }
      acc += gsum * sc;
    }
  }
}

template <typename OutT, int KS, int CACHE_MODE>
class Hy41DenseRowBandM1FmaK;

template <typename OutT, int KS, int CACHE_MODE>
void launch_row_band_m1_fma(sycl::queue &q, const Hy41DenseRowBandArgs &args) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41DenseRowBandM1FmaK<OutT, KS, CACHE_MODE>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * 16 * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          int bi = 0;
          if (args.n_bands > 1) {
            if (tile >= args.bands[0].end) bi = 1;
            if (args.n_bands > 2 && tile >= args.bands[1].end) bi = 2;
            if (args.n_bands > 3 && tile >= args.bands[2].end) bi = 3;
          }
          const DenseBandGpu b = args.bands[bi];
          const int local_tile = tile - b.start;

          esimd::simd<float, 16> acc(0.0f);
          run_band_kloop_m1_fma<CACHE_MODE>(b, local_tile, args.ng, g_begin, g_end, 0, args.x, acc);

          if constexpr (KS == 1) {
            store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, 0, tile, acc);
          } else {
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 16 * sizeof(float)), acc);
            esimd::barrier();
            if (part == 0) {
              esimd::simd<float, 16> sum = esimd::slm_block_load<float, 16>(0u);
#pragma unroll
              for (int p = 1; p < KS; ++p) {
                sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 16 * sizeof(float)));
              }
              store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, 0, tile, sum);
            }
          }
        });
  });
}

template <typename OutT, int KS, int CACHE_MODE>
class Hy41DenseKBandM1FmaK;

template <typename OutT, int KS, int CACHE_MODE>
void launch_k_band_m1_fma(sycl::queue &q, const Hy41DenseKBandArgs &args) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41DenseKBandM1FmaK<OutT, KS, CACHE_MODE>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * 16 * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          const int k_split = args.bands[0].end;
          const int ng0 = k_split;
          const int ng1 = args.ng - k_split;

          esimd::simd<float, 16> acc(0.0f);
          const int g0_end = (g_end < k_split) ? g_end : k_split;
          if (g_begin < g0_end) {
            run_band_kloop_m1_fma<CACHE_MODE>(args.bands[0], tile, ng0, g_begin, g0_end, 0, args.x, acc);
          }
          const int g1_beg = (g_begin > k_split) ? g_begin : k_split;
          if (g1_beg < g_end) {
            run_band_kloop_m1_fma<CACHE_MODE>(args.bands[1], tile, ng1, g1_beg - k_split, g_end - k_split,
                                              k_split, args.x, acc);
          }

          if constexpr (KS == 1) {
            store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, 0, tile, acc);
          } else {
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 16 * sizeof(float)), acc);
            esimd::barrier();
            if (part == 0) {
              esimd::simd<float, 16> sum = esimd::slm_block_load<float, 16>(0u);
#pragma unroll
              for (int p = 1; p < KS; ++p) {
                sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 16 * sizeof(float)));
              }
              store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, 0, tile, sum);
            }
          }
        });
  });
}

template <int KS, int CACHE_MODE>
class Hy41RouteMoeInMixedM1FmaK;

template <int KS, int CACHE_MODE>
void launch_route_moe_in_mixed_m1_fma(sycl::queue &q, const Hy41RouteMoeInMixedArgs &args) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41RouteMoeInMixedM1FmaK<KS, CACHE_MODE>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * 16 * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          int bi = 0;
          if (args.n_bands > 1) {
            if (tile >= args.bands[0].end) bi = 1;
            if (args.n_bands > 2 && tile >= args.bands[1].end) bi = 2;
            if (args.n_bands > 3 && tile >= args.bands[2].end) bi = 3;
          }
          const DenseBandGpu b = args.bands[bi];
          const int local_tile = tile - b.start;

          esimd::simd<float, 16> acc(0.0f);
          run_band_kloop_m1_fma<CACHE_MODE>(b, local_tile, args.ng, g_begin, g_end, 0, args.x, acc);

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

// ===========================================================================
// M=1..8 DPAS K-Loop (DFly2.1 / ZE-8 / C=2..8 batched verify, or M=1 when M1_FMA=0)
// ===========================================================================
template <int kM, int CACHE_MODE>
SYCL_ESIMD_FUNCTION inline void run_band_kloop_small(
    const DenseBandGpu &b, int local_tile, int ng_band,
    int g_begin_local, int g_end_local, int x_g_offset,
    const bf16 *x, int rows, int K, esimd::simd<float, kM * 16> &acc) {
  if (g_begin_local >= g_end_local) return;
  const int n_steps = g_end_local - g_begin_local;
  const size_t blk0 = static_cast<size_t>(local_tile) * static_cast<size_t>(ng_band) +
                      static_cast<size_t>(g_begin_local);
  const bf16 *sp = b.w_sc + blk0 * 16u;
  const bf16 *xp_r[kM];
  const size_t x_off0 = static_cast<size_t>(x_g_offset + g_begin_local) * 32u;
#pragma unroll
  for (int r = 0; r < kM; ++r) {
    const int rs = (r < rows) ? r : (rows - 1);
    xp_r[r] = x + static_cast<size_t>(rs) * static_cast<size_t>(K) + x_off0;
  }

  if (b.fmt == static_cast<int>(DenseFmt::i4_g32)) {
    const uint32_t *wp = static_cast<const uint32_t *>(b.w_lo) + blk0 * 64u;
    for (int s = 0; s < n_steps; ++s) {
      esimd::simd<bf16, kM * 16> a0, a1;
#pragma unroll
      for (int r = 0; r < kM; ++r) {
        a0.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp_r[r]);
        a1.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp_r[r] + 16);
        xp_r[r] += 32;
      }
      esimd::simd<float, kM * 16> gsum(0.0f);
      {
        const esimd::simd<bf16, 256> b0 = unpack_i4_half_bf16<CACHE_MODE>(wp);
        gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
      }
      {
        const esimd::simd<bf16, 256> b1 = unpack_i4_half_bf16<CACHE_MODE>(wp + 32);
        gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
      }
      const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(sp);
      wp += 64;
      sp += 16;
#pragma unroll
      for (int r = 0; r < kM; ++r) {
        acc.template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * sc;
      }
    }
  } else if (b.fmt == static_cast<int>(DenseFmt::q6_g32)) {
    const uint32_t *wp = static_cast<const uint32_t *>(b.w_lo) + blk0 * 64u;
    const uint32_t *hp = static_cast<const uint32_t *>(b.w_hi) + blk0 * 32u;
    for (int s = 0; s < n_steps; ++s) {
      esimd::simd<bf16, kM * 16> a0, a1;
#pragma unroll
      for (int r = 0; r < kM; ++r) {
        a0.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp_r[r]);
        a1.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp_r[r] + 16);
        xp_r[r] += 32;
      }
      esimd::simd<float, kM * 16> gsum(0.0f);
      {
        const esimd::simd<bf16, 256> b0 = unpack_q6_half_bf16<CACHE_MODE>(wp, hp);
        gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
      }
      {
        const esimd::simd<bf16, 256> b1 = unpack_q6_half_bf16<CACHE_MODE>(wp + 32, hp + 16);
        gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
      }
      const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(sp);
      wp += 64;
      hp += 32;
      sp += 16;
#pragma unroll
      for (int r = 0; r < kM; ++r) {
        acc.template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * sc;
      }
    }
  } else {
    const int8_t *q8p = static_cast<const int8_t *>(b.w_lo) + blk0 * 512u;
    for (int s = 0; s < n_steps; ++s) {
      esimd::simd<bf16, kM * 16> a0, a1;
#pragma unroll
      for (int r = 0; r < kM; ++r) {
        a0.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp_r[r]);
        a1.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(xp_r[r] + 16);
        xp_r[r] += 32;
      }
      esimd::simd<float, kM * 16> gsum(0.0f);
      {
        const esimd::simd<bf16, 256> b0 = unpack_q8_half_bf16<CACHE_MODE>(q8p);
        gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
      }
      {
        const esimd::simd<bf16, 256> b1 = unpack_q8_half_bf16<CACHE_MODE>(q8p + 256);
        gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
      }
      const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(sp);
      q8p += 512;
      sp += 16;
#pragma unroll
      for (int r = 0; r < kM; ++r) {
        acc.template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * sc;
      }
    }
  }
}

template <typename OutT, int kM, int KS, int CACHE_MODE>
class Hy41DenseRowBandSmallK;

template <typename OutT, int kM, int KS, int CACHE_MODE>
void launch_row_band_small(sycl::queue &q, const Hy41DenseRowBandArgs &args) {
  constexpr int kAcc = kM * 16;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41DenseRowBandSmallK<OutT, kM, KS, CACHE_MODE>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * kAcc * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          int bi = 0;
          if (args.n_bands > 1) {
            if (tile >= args.bands[0].end) bi = 1;
            if (args.n_bands > 2 && tile >= args.bands[1].end) bi = 2;
            if (args.n_bands > 3 && tile >= args.bands[2].end) bi = 3;
          }
          const DenseBandGpu b = args.bands[bi];
          const int local_tile = tile - b.start;

          esimd::simd<float, kAcc> acc(0.0f);
          run_band_kloop_small<kM, CACHE_MODE>(b, local_tile, args.ng, g_begin, g_end, 0,
                                               args.x, args.rows, args.K, acc);

          if constexpr (KS == 1) {
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              if (r < args.rows) {
                store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, r, tile,
                                     acc.template select<16, 1>(r * 16));
              }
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
              store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, r, tile, sum);
            }
          }
        });
  });
}

template <typename OutT, int kM, int KS, int CACHE_MODE>
class Hy41DenseKBandSmallK;

template <typename OutT, int kM, int KS, int CACHE_MODE>
void launch_k_band_small(sycl::queue &q, const Hy41DenseKBandArgs &args) {
  constexpr int kAcc = kM * 16;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41DenseKBandSmallK<OutT, kM, KS, CACHE_MODE>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * kAcc * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          const int k_split = args.bands[0].end;
          const int ng0 = k_split;
          const int ng1 = args.ng - k_split;

          esimd::simd<float, kAcc> acc(0.0f);
          const int g0_end = (g_end < k_split) ? g_end : k_split;
          if (g_begin < g0_end) {
            run_band_kloop_small<kM, CACHE_MODE>(args.bands[0], tile, ng0, g_begin, g0_end, 0,
                                                 args.x, args.rows, args.K, acc);
          }
          const int g1_beg = (g_begin > k_split) ? g_begin : k_split;
          if (g1_beg < g_end) {
            run_band_kloop_small<kM, CACHE_MODE>(args.bands[1], tile, ng1, g1_beg - k_split, g_end - k_split,
                                                 k_split, args.x, args.rows, args.K, acc);
          }

          if constexpr (KS == 1) {
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              if (r < args.rows) {
                store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, r, tile,
                                     acc.template select<16, 1>(r * 16));
              }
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
              store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, r, tile, sum);
            }
          }
        });
  });
}

template <int kM, int KS, int CACHE_MODE>
class Hy41RouteMoeInMixedK;

template <int kM, int KS, int CACHE_MODE>
void launch_route_moe_in_mixed(sycl::queue &q, const Hy41RouteMoeInMixedArgs &args) {
  constexpr int kAcc = kM * 16;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41RouteMoeInMixedK<kM, KS, CACHE_MODE>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * kAcc * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          int bi = 0;
          if (args.n_bands > 1) {
            if (tile >= args.bands[0].end) bi = 1;
            if (args.n_bands > 2 && tile >= args.bands[1].end) bi = 2;
            if (args.n_bands > 3 && tile >= args.bands[2].end) bi = 3;
          }
          const DenseBandGpu b = args.bands[bi];
          const int local_tile = tile - b.start;

          esimd::simd<float, kAcc> acc(0.0f);
          run_band_kloop_small<kM, CACHE_MODE>(b, local_tile, args.ng, g_begin, g_end, 0,
                                               args.x, args.rows, args.K, acc);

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

// ===========================================================================
// Cooperative 4x4 SLM Prefill Kernels (rows > 8, exact clone of Hy41Q8VnniPrefill4NK)
// ===========================================================================
template <typename OutT>
class Hy41DenseRowBandPrefill4NK;

template <typename OutT>
void launch_row_band_prefill(sycl::queue &q, const Hy41DenseRowBandArgs &args) {
  constexpr int kTileM = 16;
  constexpr int kNT = 2;
  constexpr int kWgM = 4;
  constexpr int kWgN = 4;
  const int m_tiles = (args.rows + kTileM - 1) / kTileM;
  const int n_groups = (args.ntiles + kNT - 1) / kNT;
  const size_t gm = static_cast<size_t>((m_tiles + kWgM - 1) / kWgM) * kWgM;
  const size_t gn = static_cast<size_t>((n_groups + kWgN - 1) / kWgN) * kWgN;

  constexpr uint32_t kSlmBBytes = kWgN * kNT * 512u * sizeof(bf16);
  constexpr uint32_t kSlmScBytes = kWgN * kNT * 16u * sizeof(float);

  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41DenseRowBandPrefill4NK<OutT>>(
        sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(kWgM, kWgN)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBBytes + kSlmScBytes>();
          const int mt = static_cast<int>(it.get_global_id(0));
          const int ng_id = static_cast<int>(it.get_global_id(1));
          const int lm = static_cast<int>(it.get_local_id(0));
          const int ln = static_cast<int>(it.get_local_id(1));
          const int row0 = mt * kTileM;
          const int t0 = ng_id * kNT;
          const bool active = (t0 < args.ntiles && row0 < args.rows);
          const bool has_m1 = (row0 + 8 < args.rows);
          const bool has_t1 = (t0 + 1 < args.ntiles);
          const bool full16 = (row0 + 16 <= args.rows);

          esimd::simd<float, 128> acc00(0.0f), acc01(0.0f);
          esimd::simd<float, 128> acc10(0.0f), acc11(0.0f);

          const uint32_t slm_b_col = static_cast<uint32_t>(ln * 2) * 1024u;
          const uint32_t slm_sc_col = kSlmBBytes + static_cast<uint32_t>(ln * 2) * 64u;
          const int my_lt = lm >> 1;
          const int my_half = lm & 1;
          const int load_tile = t0 + my_lt;
          const bool do_load_b = (load_tile < args.ntiles);

          int bi = 0;
          if (do_load_b && args.n_bands > 1) {
            if (load_tile >= args.bands[0].end) bi = 1;
            if (args.n_bands > 2 && load_tile >= args.bands[1].end) bi = 2;
            if (args.n_bands > 3 && load_tile >= args.bands[2].end) bi = 3;
          }
          const DenseBandGpu lb = args.bands[bi];
          const size_t blk_base = do_load_b
              ? (static_cast<size_t>(load_tile - lb.start) * static_cast<size_t>(args.ng))
              : 0u;

          const uint32_t *wp = do_load_b ? (static_cast<const uint32_t *>(lb.w_lo) + blk_base * 64u + my_half * 32) : nullptr;
          const uint32_t *hp = (do_load_b && lb.w_hi) ? (static_cast<const uint32_t *>(lb.w_hi) + blk_base * 32u + my_half * 16) : nullptr;
          const int8_t *q8p = do_load_b ? (static_cast<const int8_t *>(lb.w_lo) + blk_base * 512u + my_half * 256) : nullptr;
          const bf16 *sp = do_load_b ? (lb.w_sc + blk_base * 16u) : nullptr;

          for (int g = 0; g < args.ng; ++g) {
            if (do_load_b) {
              esimd::simd<bf16, 256> bh;
              if (lb.fmt == static_cast<int>(DenseFmt::i4_g32)) {
                bh = unpack_i4_half_bf16<0>(wp);
                wp += 64;
              } else if (lb.fmt == static_cast<int>(DenseFmt::q6_g32)) {
                bh = unpack_q6_half_bf16<0>(wp, hp);
                wp += 64;
                hp += 32;
              } else {
                bh = unpack_q8_half_bf16<0>(q8p);
                q8p += 512;
              }
              esimd::slm_block_store<bf16, 256>(slm_b_col + static_cast<uint32_t>(my_lt * 1024 + my_half * 512), bh);
              if (my_half == 0) {
                esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(sp);
                esimd::slm_block_store<float, 16>(slm_sc_col + static_cast<uint32_t>(my_lt * 64), sc);
              }
              sp += 16;
            }
            esimd::barrier();

            if (active) {
              esimd::simd<bf16, 128> a00, a01, a10, a11;
              if (full16) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                  const bf16 *xp = args.x + static_cast<size_t>(row0 + r) * static_cast<size_t>(args.K) + g * 32;
                  esimd::simd<bf16, 32> v = esimd::block_load<bf16, 32>(xp);
                  a00.select<16, 1>(r * 16) = v.select<16, 1>(0);
                  a01.select<16, 1>(r * 16) = v.select<16, 1>(16);
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                  const bf16 *xp = args.x + static_cast<size_t>(row0 + 8 + r) * static_cast<size_t>(args.K) + g * 32;
                  esimd::simd<bf16, 32> v = esimd::block_load<bf16, 32>(xp);
                  a10.select<16, 1>(r * 16) = v.select<16, 1>(0);
                  a11.select<16, 1>(r * 16) = v.select<16, 1>(16);
                }
              } else {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                  const int rs = (row0 + r < args.rows) ? (row0 + r) : (args.rows - 1);
                  const bf16 *xp = args.x + static_cast<size_t>(rs) * static_cast<size_t>(args.K) + g * 32;
                  esimd::simd<bf16, 32> v = esimd::block_load<bf16, 32>(xp);
                  a00.select<16, 1>(r * 16) = v.select<16, 1>(0);
                  a01.select<16, 1>(r * 16) = v.select<16, 1>(16);
                }
                if (has_m1) {
#pragma unroll
                  for (int r = 0; r < 8; ++r) {
                    const int rs = (row0 + 8 + r < args.rows) ? (row0 + 8 + r) : (args.rows - 1);
                    const bf16 *xp = args.x + static_cast<size_t>(rs) * static_cast<size_t>(args.K) + g * 32;
                    esimd::simd<bf16, 32> v = esimd::block_load<bf16, 32>(xp);
                    a10.select<16, 1>(r * 16) = v.select<16, 1>(0);
                    a11.select<16, 1>(r * 16) = v.select<16, 1>(16);
                  }
                }
              }

              auto do_ntile = [&](int lt, esimd::simd<float, 128> &c0, esimd::simd<float, 128> &c1) SYCL_ESIMD_FUNCTION {
                const esimd::simd<bf16, 256> b0 = esimd::slm_block_load<bf16, 256>(slm_b_col + static_cast<uint32_t>(lt * 1024));
                const esimd::simd<bf16, 256> b1 = esimd::slm_block_load<bf16, 256>(slm_b_col + static_cast<uint32_t>(lt * 1024 + 512));
                const esimd::simd<float, 16> sc = esimd::slm_block_load<float, 16>(slm_sc_col + static_cast<uint32_t>(lt * 64));
                esimd::simd<float, 128> g0(0.0f);
                g0 = xmx::dpas<8, 8, float, float, bf16, bf16>(g0, b0, a00);
                g0 = xmx::dpas<8, 8, float, float, bf16, bf16>(g0, b1, a01);
#pragma unroll
                for (int r = 0; r < 8; ++r) c0.select<16, 1>(r * 16) += g0.select<16, 1>(r * 16) * sc;
                if (has_m1) {
                  esimd::simd<float, 128> g1(0.0f);
                  g1 = xmx::dpas<8, 8, float, float, bf16, bf16>(g1, b0, a10);
                  g1 = xmx::dpas<8, 8, float, float, bf16, bf16>(g1, b1, a11);
#pragma unroll
                  for (int r = 0; r < 8; ++r) c1.select<16, 1>(r * 16) += g1.select<16, 1>(r * 16) * sc;
                }
              };
              do_ntile(0, acc00, acc10);
              if (has_t1) do_ntile(1, acc01, acc11);
            }
            esimd::barrier();
          }

          if (!active) return;
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            if (row0 + r < args.rows) {
              store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, row0 + r, t0, acc00.select<16, 1>(r * 16));
              if (has_t1) {
                store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, row0 + r, t0 + 1, acc01.select<16, 1>(r * 16));
              }
            }
          }
          if (has_m1) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              if (row0 + 8 + r < args.rows) {
                store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, row0 + 8 + r, t0, acc10.select<16, 1>(r * 16));
                if (has_t1) {
                  store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, row0 + 8 + r, t0 + 1, acc11.select<16, 1>(r * 16));
                }
              }
            }
          }
        });
  });
}

template <typename OutT>
class Hy41DenseKBandPrefill4NK;

template <typename OutT>
void launch_k_band_prefill(sycl::queue &q, const Hy41DenseKBandArgs &args) {
  constexpr int kTileM = 16;
  constexpr int kNT = 2;
  constexpr int kWgM = 4;
  constexpr int kWgN = 4;
  const int m_tiles = (args.rows + kTileM - 1) / kTileM;
  const int n_groups = (args.ntiles + kNT - 1) / kNT;
  const size_t gm = static_cast<size_t>((m_tiles + kWgM - 1) / kWgM) * kWgM;
  const size_t gn = static_cast<size_t>((n_groups + kWgN - 1) / kWgN) * kWgN;

  constexpr uint32_t kSlmBBytes = kWgN * kNT * 512u * sizeof(bf16);
  constexpr uint32_t kSlmScBytes = kWgN * kNT * 16u * sizeof(float);

  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41DenseKBandPrefill4NK<OutT>>(
        sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(kWgM, kWgN)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBBytes + kSlmScBytes>();
          const int mt = static_cast<int>(it.get_global_id(0));
          const int ng_id = static_cast<int>(it.get_global_id(1));
          const int lm = static_cast<int>(it.get_local_id(0));
          const int ln = static_cast<int>(it.get_local_id(1));
          const int row0 = mt * kTileM;
          const int t0 = ng_id * kNT;
          const bool active = (t0 < args.ntiles && row0 < args.rows);
          const bool has_m1 = (row0 + 8 < args.rows);
          const bool has_t1 = (t0 + 1 < args.ntiles);
          const bool full16 = (row0 + 16 <= args.rows);

          esimd::simd<float, 128> acc00(0.0f), acc01(0.0f);
          esimd::simd<float, 128> acc10(0.0f), acc11(0.0f);

          const uint32_t slm_b_col = static_cast<uint32_t>(ln * 2) * 1024u;
          const uint32_t slm_sc_col = kSlmBBytes + static_cast<uint32_t>(ln * 2) * 64u;
          const int my_lt = lm >> 1;
          const int my_half = lm & 1;
          const int load_tile = t0 + my_lt;
          const bool do_load_b = (load_tile < args.ntiles);

          auto run_kband = [&](const DenseBandGpu &lb, int g_off, int ng_b) SYCL_ESIMD_FUNCTION {
            const size_t blk_base = do_load_b ? (static_cast<size_t>(load_tile) * static_cast<size_t>(ng_b)) : 0u;
            const uint32_t *wp = do_load_b ? (static_cast<const uint32_t *>(lb.w_lo) + blk_base * 64u + my_half * 32) : nullptr;
            const uint32_t *hp = (do_load_b && lb.w_hi) ? (static_cast<const uint32_t *>(lb.w_hi) + blk_base * 32u + my_half * 16) : nullptr;
            const int8_t *q8p = do_load_b ? (static_cast<const int8_t *>(lb.w_lo) + blk_base * 512u + my_half * 256) : nullptr;
            const bf16 *sp = do_load_b ? (lb.w_sc + blk_base * 16u) : nullptr;

            for (int gl = 0; gl < ng_b; ++gl) {
              if (do_load_b) {
                esimd::simd<bf16, 256> bh;
                if (lb.fmt == static_cast<int>(DenseFmt::i4_g32)) {
                  bh = unpack_i4_half_bf16<0>(wp);
                  wp += 64;
                } else if (lb.fmt == static_cast<int>(DenseFmt::q6_g32)) {
                  bh = unpack_q6_half_bf16<0>(wp, hp);
                  wp += 64;
                  hp += 32;
                } else {
                  bh = unpack_q8_half_bf16<0>(q8p);
                  q8p += 512;
                }
                esimd::slm_block_store<bf16, 256>(slm_b_col + static_cast<uint32_t>(my_lt * 1024 + my_half * 512), bh);
                if (my_half == 0) {
                  esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(sp);
                  esimd::slm_block_store<float, 16>(slm_sc_col + static_cast<uint32_t>(my_lt * 64), sc);
                }
                sp += 16;
              }
              esimd::barrier();

              if (active) {
                const int g = g_off + gl;
                esimd::simd<bf16, 128> a00, a01, a10, a11;
                if (full16) {
#pragma unroll
                  for (int r = 0; r < 8; ++r) {
                    const bf16 *xp = args.x + static_cast<size_t>(row0 + r) * static_cast<size_t>(args.K) + g * 32;
                    esimd::simd<bf16, 32> v = esimd::block_load<bf16, 32>(xp);
                    a00.select<16, 1>(r * 16) = v.select<16, 1>(0);
                    a01.select<16, 1>(r * 16) = v.select<16, 1>(16);
                  }
#pragma unroll
                  for (int r = 0; r < 8; ++r) {
                    const bf16 *xp = args.x + static_cast<size_t>(row0 + 8 + r) * static_cast<size_t>(args.K) + g * 32;
                    esimd::simd<bf16, 32> v = esimd::block_load<bf16, 32>(xp);
                    a10.select<16, 1>(r * 16) = v.select<16, 1>(0);
                    a11.select<16, 1>(r * 16) = v.select<16, 1>(16);
                  }
                } else {
#pragma unroll
                  for (int r = 0; r < 8; ++r) {
                    const int rs = (row0 + r < args.rows) ? (row0 + r) : (args.rows - 1);
                    const bf16 *xp = args.x + static_cast<size_t>(rs) * static_cast<size_t>(args.K) + g * 32;
                    esimd::simd<bf16, 32> v = esimd::block_load<bf16, 32>(xp);
                    a00.select<16, 1>(r * 16) = v.select<16, 1>(0);
                    a01.select<16, 1>(r * 16) = v.select<16, 1>(16);
                  }
                  if (has_m1) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                      const int rs = (row0 + 8 + r < args.rows) ? (row0 + 8 + r) : (args.rows - 1);
                      const bf16 *xp = args.x + static_cast<size_t>(rs) * static_cast<size_t>(args.K) + g * 32;
                      esimd::simd<bf16, 32> v = esimd::block_load<bf16, 32>(xp);
                      a10.select<16, 1>(r * 16) = v.select<16, 1>(0);
                      a11.select<16, 1>(r * 16) = v.select<16, 1>(16);
                    }
                  }
                }

                auto do_ntile = [&](int lt, esimd::simd<float, 128> &c0, esimd::simd<float, 128> &c1) SYCL_ESIMD_FUNCTION {
                  const esimd::simd<bf16, 256> b0 = esimd::slm_block_load<bf16, 256>(slm_b_col + static_cast<uint32_t>(lt * 1024));
                  const esimd::simd<bf16, 256> b1 = esimd::slm_block_load<bf16, 256>(slm_b_col + static_cast<uint32_t>(lt * 1024 + 512));
                  const esimd::simd<float, 16> sc = esimd::slm_block_load<float, 16>(slm_sc_col + static_cast<uint32_t>(lt * 64));
                  esimd::simd<float, 128> g0(0.0f);
                  g0 = xmx::dpas<8, 8, float, float, bf16, bf16>(g0, b0, a00);
                  g0 = xmx::dpas<8, 8, float, float, bf16, bf16>(g0, b1, a01);
#pragma unroll
                  for (int r = 0; r < 8; ++r) c0.select<16, 1>(r * 16) += g0.select<16, 1>(r * 16) * sc;
                  if (has_m1) {
                    esimd::simd<float, 128> g1(0.0f);
                    g1 = xmx::dpas<8, 8, float, float, bf16, bf16>(g1, b0, a10);
                    g1 = xmx::dpas<8, 8, float, float, bf16, bf16>(g1, b1, a11);
#pragma unroll
                    for (int r = 0; r < 8; ++r) c1.select<16, 1>(r * 16) += g1.select<16, 1>(r * 16) * sc;
                  }
                };
                do_ntile(0, acc00, acc10);
                if (has_t1) do_ntile(1, acc01, acc11);
              }
              esimd::barrier();
            }
          };

          const int k_split = args.bands[0].end;
          run_kband(args.bands[0], 0, k_split);
          run_kband(args.bands[1], k_split, args.ng - k_split);

          if (!active) return;
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            if (row0 + r < args.rows) {
              store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, row0 + r, t0, acc00.select<16, 1>(r * 16));
              if (has_t1) {
                store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, row0 + r, t0 + 1, acc01.select<16, 1>(r * 16));
              }
            }
          }
          if (has_m1) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              if (row0 + 8 + r < args.rows) {
                store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, row0 + 8 + r, t0, acc10.select<16, 1>(r * 16));
                if (has_t1) {
                  store_dense_16<OutT>(args.bias, args.y, args.N, args.add_to_out, row0 + 8 + r, t0 + 1, acc11.select<16, 1>(r * 16));
                }
              }
            }
          }
        });
  });
}

// Match dispatch_hy41_m1_fma_ks / dispatch_hy41_small_ks occupancy schedule for 32-Xe-core BMG!
inline int pick_dense_m1_ks(int ntiles, int ng) {
  if (ntiles >= 1024) return 1;
  if (ntiles >= 256) return (ng >= 32) ? 4 : ((ng >= 16) ? 2 : 1);
  if (ntiles >= 128) return (ng >= 32) ? 8 : ((ng >= 8) ? 4 : 1);
  if (ng >= 32) return 16;
  if (ng >= 16) return 8;
  if (ng >= 8) return 4;
  return 1;
}

inline int pick_dense_small_ks(int ntiles, int ng) {
  if (ntiles >= 2048) return 1;
  if (ntiles >= 512) return (ng >= 32) ? 2 : 1;
  if (ntiles >= 256) return (ng >= 64) ? 4 : ((ng >= 16) ? 2 : 1);
  if (ntiles >= 128) return (ng >= 64) ? 8 : ((ng >= 8) ? 4 : 1);
  if (ng >= 32) return 16;
  if (ng >= 16) return 8;
  if (ng >= 8) return 4;
  return 1;
}

template <typename OutT, int CACHE_MODE>
void dispatch_row_band_m1_fma(sycl::queue &q, const Hy41DenseRowBandArgs &a) {
  const int ks = pick_dense_m1_ks(a.ntiles, a.ng);
  if (ks >= 16) { launch_row_band_m1_fma<OutT, 16, CACHE_MODE>(q, a); return; }
  if (ks >= 8)  { launch_row_band_m1_fma<OutT, 8, CACHE_MODE>(q, a); return; }
  if (ks >= 4)  { launch_row_band_m1_fma<OutT, 4, CACHE_MODE>(q, a); return; }
  if (ks >= 2)  { launch_row_band_m1_fma<OutT, 2, CACHE_MODE>(q, a); return; }
  launch_row_band_m1_fma<OutT, 1, CACHE_MODE>(q, a);
}

template <typename OutT, int kM, int CACHE_MODE>
void dispatch_row_band_ks(sycl::queue &q, const Hy41DenseRowBandArgs &a) {
  const int ks = pick_dense_small_ks(a.ntiles, a.ng);
  if (ks >= 16) { launch_row_band_small<OutT, kM, 16, CACHE_MODE>(q, a); return; }
  if (ks >= 8)  { launch_row_band_small<OutT, kM, 8, CACHE_MODE>(q, a); return; }
  if (ks >= 4)  { launch_row_band_small<OutT, kM, 4, CACHE_MODE>(q, a); return; }
  if (ks >= 2)  { launch_row_band_small<OutT, kM, 2, CACHE_MODE>(q, a); return; }
  launch_row_band_small<OutT, kM, 1, CACHE_MODE>(q, a);
}

template <typename OutT, int CACHE_MODE>
void dispatch_row_band_m(sycl::queue &q, const Hy41DenseRowBandArgs &a, bool use_m1_fma) {
  if (a.rows == 1) {
    if (use_m1_fma) { dispatch_row_band_m1_fma<OutT, CACHE_MODE>(q, a); return; }
    dispatch_row_band_ks<OutT, 1, CACHE_MODE>(q, a);
    return;
  }
  if (a.rows <= 2) { dispatch_row_band_ks<OutT, 2, CACHE_MODE>(q, a); return; }
  if (a.rows <= 4) { dispatch_row_band_ks<OutT, 4, CACHE_MODE>(q, a); return; }
  dispatch_row_band_ks<OutT, 8, CACHE_MODE>(q, a);
}

template <typename OutT, int CACHE_MODE>
void dispatch_k_band_m1_fma(sycl::queue &q, const Hy41DenseKBandArgs &a) {
  const int ks = pick_dense_m1_ks(a.ntiles, a.ng);
  if (ks >= 16) { launch_k_band_m1_fma<OutT, 16, CACHE_MODE>(q, a); return; }
  if (ks >= 8)  { launch_k_band_m1_fma<OutT, 8, CACHE_MODE>(q, a); return; }
  if (ks >= 4)  { launch_k_band_m1_fma<OutT, 4, CACHE_MODE>(q, a); return; }
  if (ks >= 2)  { launch_k_band_m1_fma<OutT, 2, CACHE_MODE>(q, a); return; }
  launch_k_band_m1_fma<OutT, 1, CACHE_MODE>(q, a);
}

template <typename OutT, int kM, int CACHE_MODE>
void dispatch_k_band_ks(sycl::queue &q, const Hy41DenseKBandArgs &a) {
  const int ks = pick_dense_small_ks(a.ntiles, a.ng);
  if (ks >= 16) { launch_k_band_small<OutT, kM, 16, CACHE_MODE>(q, a); return; }
  if (ks >= 8)  { launch_k_band_small<OutT, kM, 8, CACHE_MODE>(q, a); return; }
  if (ks >= 4)  { launch_k_band_small<OutT, kM, 4, CACHE_MODE>(q, a); return; }
  if (ks >= 2)  { launch_k_band_small<OutT, kM, 2, CACHE_MODE>(q, a); return; }
  launch_k_band_small<OutT, kM, 1, CACHE_MODE>(q, a);
}

template <typename OutT, int CACHE_MODE>
void dispatch_k_band_m(sycl::queue &q, const Hy41DenseKBandArgs &a, bool use_m1_fma) {
  if (a.rows == 1) {
    if (use_m1_fma) { dispatch_k_band_m1_fma<OutT, CACHE_MODE>(q, a); return; }
    dispatch_k_band_ks<OutT, 1, CACHE_MODE>(q, a);
    return;
  }
  if (a.rows <= 2) { dispatch_k_band_ks<OutT, 2, CACHE_MODE>(q, a); return; }
  if (a.rows <= 4) { dispatch_k_band_ks<OutT, 4, CACHE_MODE>(q, a); return; }
  dispatch_k_band_ks<OutT, 8, CACHE_MODE>(q, a);
}

template <int CACHE_MODE>
void dispatch_route_mixed_m1_fma(sycl::queue &q, const Hy41RouteMoeInMixedArgs &a) {
  const int ks = (a.ntiles >= 256) ? ((a.ng >= 32) ? 4 : 1) : ((a.ng >= 32) ? 8 : ((a.ng >= 8) ? 4 : 1));
  if (ks >= 8) { launch_route_moe_in_mixed_m1_fma<8, CACHE_MODE>(q, a); return; }
  if (ks >= 4) { launch_route_moe_in_mixed_m1_fma<4, CACHE_MODE>(q, a); return; }
  launch_route_moe_in_mixed_m1_fma<1, CACHE_MODE>(q, a);
}

template <int kM, int CACHE_MODE>
void dispatch_route_mixed_ks(sycl::queue &q, const Hy41RouteMoeInMixedArgs &a) {
  const int ks = (a.ntiles >= 256) ? ((a.ng >= 32) ? 4 : 1) : ((a.ng >= 32) ? 8 : ((a.ng >= 8) ? 4 : 1));
  if (ks >= 8) { launch_route_moe_in_mixed<kM, 8, CACHE_MODE>(q, a); return; }
  if (ks >= 4) { launch_route_moe_in_mixed<kM, 4, CACHE_MODE>(q, a); return; }
  launch_route_moe_in_mixed<kM, 1, CACHE_MODE>(q, a);
}

template <int CACHE_MODE>
void dispatch_route_mixed_m(sycl::queue &q, const Hy41RouteMoeInMixedArgs &a, bool use_m1_fma) {
  if (a.rows == 1) {
    if (use_m1_fma) { dispatch_route_mixed_m1_fma<CACHE_MODE>(q, a); return; }
    dispatch_route_mixed_ks<1, CACHE_MODE>(q, a);
    return;
  }
  if (a.rows <= 2) { dispatch_route_mixed_ks<2, CACHE_MODE>(q, a); return; }
  if (a.rows <= 4) { dispatch_route_mixed_ks<4, CACHE_MODE>(q, a); return; }
  dispatch_route_mixed_ks<8, CACHE_MODE>(q, a);
}

inline int resolve_cache_mode(const sycl::queue &q, bool stream_l2) {
  if (!stream_l2) return 0;
  if (q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu)) return 0;
  static const int cm = parse_hy41_dense_cache_mode();
  return cm;
}

inline bool resolve_m1_fma() {
  static const bool on = parse_hy41_dense_m1_fma();
  return on;
}

inline DenseBandGpu to_gpu_band(const DenseBand &b) {
  if (b.fmt != DenseFmt::q8_g32 && b.fmt != DenseFmt::i4_g32 && b.fmt != DenseFmt::q6_g32) {
    throw std::invalid_argument("hy41: DenseBand requires q8_g32/i4_g32/q6_g32 format");
  }
  if (!b.w_lo || !b.w_sc || (b.fmt == DenseFmt::q6_g32 && !b.w_hi)) {
    throw std::invalid_argument("hy41: DenseBand has null device weight/scale pointer");
  }
  return DenseBandGpu{b.w_lo, b.w_hi, b.w_sc, b.start, b.end, static_cast<int>(b.fmt), 0};
}

}  // namespace

void k_hy41_dense_mixed_linear(sycl::queue &q, int rows, int N, int K,
                               const bf16 *X, const LinearW &W, const bf16 *bias,
                               bf16 *out_bf16, float *out_f32, bool add_to_out) {
  if (rows <= 0 || N <= 0 || K <= 0) return;
  if ((N % 16) != 0 || (K % 32) != 0) {
    throw std::invalid_argument("k_hy41_dense_mixed_linear: requires N%16==0 && K%32==0");
  }
  const int ntiles = N / 16;
  const int ng = K / 32;
  const int cm = resolve_cache_mode(q, W.stream_l2);
  const bool use_m1_fma = resolve_m1_fma();

  if (W.fmt == DenseFmt::k_banded) {
    if (W.n_bands != 2 || W.bands[0].start != 0 || W.bands[0].end <= 0 ||
        W.bands[1].start != W.bands[0].end || W.bands[1].end != ng) {
      throw std::invalid_argument("k_hy41_dense_mixed_linear: invalid k_banded partition");
    }
    auto run_out = [&](auto tag, void *y_ptr, int add_flag) {
      using OutT = decltype(tag);
      Hy41DenseKBandArgs a{};
      a.bands[0] = to_gpu_band(W.bands[0]);
      a.bands[1] = to_gpu_band(W.bands[1]);
      a.bias = bias;
      a.x = X;
      a.y = y_ptr;
      a.rows = rows;
      a.N = N;
      a.K = K;
      a.ntiles = ntiles;
      a.ng = ng;
      a.add_to_out = add_flag;
      if (rows <= 8) {
        if (cm == 1) dispatch_k_band_m<OutT, 1>(q, a, use_m1_fma);
        else if (cm == 2) dispatch_k_band_m<OutT, 2>(q, a, use_m1_fma);
        else if (cm == 3) dispatch_k_band_m<OutT, 3>(q, a, use_m1_fma);
        else dispatch_k_band_m<OutT, 0>(q, a, use_m1_fma);
      } else {
        launch_k_band_prefill<OutT>(q, a);
      }
    };
    if (out_bf16) run_out(bf16{}, out_bf16, add_to_out ? 1 : 0);
    if (out_f32) run_out(float{}, out_f32, 0);
    return;
  }

  auto run_row_out = [&](auto tag, void *y_ptr, int add_flag) {
    using OutT = decltype(tag);
    Hy41DenseRowBandArgs a{};
    if (W.fmt == DenseFmt::row_banded) {
      if (W.n_bands < 1 || W.n_bands > 4) {
        throw std::invalid_argument("k_hy41_dense_mixed_linear: row_banded requires n_bands in [1,4]");
      }
      int cur = 0;
      for (int i = 0; i < W.n_bands; ++i) {
        if (W.bands[i].start != cur || W.bands[i].end <= W.bands[i].start) {
          throw std::invalid_argument("k_hy41_dense_mixed_linear: non-monotonic row_banded partition");
        }
        cur = W.bands[i].end;
        a.bands[i] = to_gpu_band(W.bands[i]);
      }
      if (cur != ntiles) {
        throw std::invalid_argument("k_hy41_dense_mixed_linear: row_banded end != ntiles");
      }
      a.n_bands = W.n_bands;
    } else {
      if (W.fmt != DenseFmt::i4_g32 && W.fmt != DenseFmt::q6_g32 && W.fmt != DenseFmt::q8_g32) {
        throw std::invalid_argument("k_hy41_dense_mixed_linear: unsupported standalone DenseFmt");
      }
      const void *lo = (W.fmt == DenseFmt::q8_g32) ? static_cast<const void *>(W.i8_w) : W.w_lo;
      const bf16 *sc = (W.fmt == DenseFmt::q8_g32) ? W.i8_sc : W.w_sc;
      if (!lo || !sc || (W.fmt == DenseFmt::q6_g32 && !W.w_hi)) {
        throw std::invalid_argument("k_hy41_dense_mixed_linear: null standalone weight/scale pointer");
      }
      a.n_bands = 1;
      a.bands[0] = DenseBandGpu{lo, W.w_hi, sc, 0, ntiles, static_cast<int>(W.fmt), 0};
    }
    a.bias = bias;
    a.x = X;
    a.y = y_ptr;
    a.rows = rows;
    a.N = N;
    a.K = K;
    a.ntiles = ntiles;
    a.ng = ng;
    a.add_to_out = add_flag;
    if (rows <= 8) {
      if (cm == 1) dispatch_row_band_m<OutT, 1>(q, a, use_m1_fma);
      else if (cm == 2) dispatch_row_band_m<OutT, 2>(q, a, use_m1_fma);
      else if (cm == 3) dispatch_row_band_m<OutT, 3>(q, a, use_m1_fma);
      else dispatch_row_band_m<OutT, 0>(q, a, use_m1_fma);
    } else {
      launch_row_band_prefill<OutT>(q, a);
    }
  };
  if (out_bf16) run_row_out(bf16{}, out_bf16, add_to_out ? 1 : 0);
  if (out_f32) run_row_out(float{}, out_f32, 0);
}

void k_hy41_route_moe_in_mixed(sycl::queue &q, int rows, int n_router, int moe_hidden, int si, int K,
                               const bf16 *X, const LinearW &W_fused,
                               float *router_lg_f32, bf16 *lat_in_bf16, bf16 *moe_in_out_bf16) {
  if (rows <= 0) return;
  if ((n_router % 16) != 0 || (moe_hidden % 16) != 0 || (si % 16) != 0 || (K % 32) != 0) {
    throw std::invalid_argument("k_hy41_route_moe_in_mixed: requires n_router/moe_hidden/si%16==0 && K%32==0");
  }
  const int in_stride = moe_hidden + 2 * si;
  const int n_tot = n_router + in_stride;
  const int ntiles = n_tot / 16;
  if (W_fused.fmt != DenseFmt::row_banded || W_fused.n_bands < 1 || W_fused.n_bands > 4) {
    throw std::invalid_argument("k_hy41_route_moe_in_mixed: requires row_banded W_fused with 1..4 bands");
  }
  {
    int cur = 0;
    for (int i = 0; i < W_fused.n_bands; ++i) {
      if (W_fused.bands[i].start != cur || W_fused.bands[i].end <= W_fused.bands[i].start) {
        throw std::invalid_argument("k_hy41_route_moe_in_mixed: non-monotonic W_fused bands");
      }
      cur = W_fused.bands[i].end;
    }
    if (cur != ntiles) {
      throw std::invalid_argument("k_hy41_route_moe_in_mixed: W_fused band coverage != ntiles");
    }
  }
  const int cm = resolve_cache_mode(q, W_fused.stream_l2);
  const bool use_m1_fma = resolve_m1_fma();
  for (int r0 = 0; r0 < rows; r0 += 8) {
    const int chunk = std::min(8, rows - r0);
    Hy41RouteMoeInMixedArgs a{};
    a.n_bands = W_fused.n_bands;
    for (int i = 0; i < W_fused.n_bands && i < 4; ++i) a.bands[i] = to_gpu_band(W_fused.bands[i]);
    a.x = X + static_cast<size_t>(r0) * static_cast<size_t>(K);
    a.router_lg = router_lg_f32 + static_cast<size_t>(r0) * static_cast<size_t>(n_router);
    a.lat_in = lat_in_bf16 ? (lat_in_bf16 + static_cast<size_t>(r0) * static_cast<size_t>(moe_hidden)) : nullptr;
    a.moe_in_out = moe_in_out_bf16 + static_cast<size_t>(r0) * static_cast<size_t>(in_stride);
    a.rows = chunk;
    a.n_router = n_router;
    a.moe_hidden = moe_hidden;
    a.in_stride = in_stride;
    a.K = K;
    a.ntiles = n_tot / 16;
    a.r_tiles = n_router / 16;
    a.lat_tiles = moe_hidden / 16;
    a.ng = K / 32;
    if (cm == 1) dispatch_route_mixed_m<1>(q, a, use_m1_fma);
    else if (cm == 2) dispatch_route_mixed_m<2>(q, a, use_m1_fma);
    else if (cm == 3) dispatch_route_mixed_m<3>(q, a, use_m1_fma);
    else dispatch_route_mixed_m<0>(q, a, use_m1_fma);
  }
}

}  // namespace xenithium::arch::hy41
