#include <cstring>
#include <sycl/ext/intel/esimd.hpp>
// Xenithium · muse arch: the B70 (SYCL) small kernels of the engine path.
// Changed in 2026 by nxtlvltech: new file for the GPU path (not upstream; see NOTICE, CHANGES.md).
#include "engine_kernels.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace xenithium::arch::muse::gpu {
namespace {

inline float bf16_round(float f) {
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  return __builtin_bit_cast(float, u);
}
inline float bf16_round(bf16 v) { return static_cast<float>(v); }
inline float b2f(bf16 v) { return static_cast<float>(v); }
inline bf16 f2b(float v) { return bf16(v); }
inline float sigmoidf(float x) { return 1.f / (1.f + sycl::exp(-x)); }

// Balanced 128-bit Rademacher sign vector (32 +1 / 32 -1 in each 64-dim half) for randomized Hadamard H_128 * D.
// Forward applies (1/sqrt(128)) * H_128 * D; inverse applies (1/sqrt(128)) * D * H_128 (exact since H^T = H, H^2 = 128 I, D^2 = I).
inline constexpr uint64_t kRotMaskLo = 0xa4edd986d2cf1984ull;
inline constexpr uint64_t kRotMaskHi = 0xf68a3b3890a6c375ull;
inline constexpr float kInvSqrt128 = 0.08838834764831845f;
inline float rot128_sign(int j) {
  const uint64_t bit = j < 64 ? ((kRotMaskLo >> j) & 1ull) : ((kRotMaskHi >> (j - 64)) & 1ull);
  return bit ? 1.0f : -1.0f;
}
inline uint32_t bf16_u16_of(float f) {
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}
inline uint32_t pack_bf16_pair(float s, float z) {
  return bf16_u16_of(s) | (bf16_u16_of(z) << 16);
}

inline float butterfly16(sycl::sub_group sg, float v) {
  v += sycl::permute_group_by_xor(sg, v, 8);
  v += sycl::permute_group_by_xor(sg, v, 4);
  v += sycl::permute_group_by_xor(sg, v, 2);
  v += sycl::permute_group_by_xor(sg, v, 1);
  return v;
}

// One W4 ct_zp g32 code: block (g, t) byte (kp*16 + lane) holds codes k = 128 g + 2 kp and + 1 of row t*16 + lane.
// Returns w = bf16_round((q - z) * s) for (row r, k index kk).
inline float w4_value(const W4E &m, int r, int kk) {
  const int g = kk >> 7, kg = kk & 127, t = r >> 4, lane = r & 15;
  const uint8_t byte = m.w[(static_cast<size_t>(g) * (m.n >> 4) + t) * 1024 + (kg >> 1) * 16 + lane];
  const int q = (kg & 1) ? (byte >> 4) : (byte & 15);
  const int zgrp = kk >> 5, zbyte = m.zeros[static_cast<size_t>(zgrp >> 1) * m.n + r];
  const int z = (zgrp & 1) ? (zbyte >> 4) : (zbyte & 15);
  const float s = static_cast<float>(m.scales[static_cast<size_t>(zgrp) * m.n + r]);
  return bf16_round((static_cast<float>(q) - static_cast<float>(z)) * s);
}

}  // namespace

// ---- embedding: W4 dequant + weight-less RMSNorm ----------------------------------------------------------------
namespace {
class EmbedNormK;
}
void embed_norm(sycl::queue &q, const W4E &embed, const int32_t *ids, int rows, float eps, bf16 *res) {
  const int D = embed.k;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(256), cgh);
    cgh.parallel_for<EmbedNormK>(sycl::nd_range<1>(static_cast<size_t>(rows) * 256, 256), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const int tok = ids[row];
      const int per = (D + 255) / 256;
      float ss = 0.0f;
      float vals[32];
      int n = 0;
      for (int i = 0; i < per && n < 32; ++i, ++n) {
        const int j = tid + i * 256;
        const float v = j < D ? w4_value(embed, tok, j) : 0.0f;
        vals[n] = v;
        ss += v * v;
      }
      red[tid] = ss;
      sycl::group_barrier(it.get_group());
      for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        sycl::group_barrier(it.get_group());
      }
      const float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(D) + eps);
      for (int i = 0; i < n; ++i) {
        const int j = tid + i * 256;
        if (j < D) res[static_cast<size_t>(row) * D + j] = f2b(vals[i] * inv);
      }
    });
  });
}

// ---- embedding rows without the norm (the DFlash-2 drafter's block embedding) -----------------------------------
namespace {
class EmbedRowsK;
}
void embed_rows(sycl::queue &q, const W4E &embed, const int32_t *ids, int rows, bf16 *out) {
  const int D = embed.k;
  q.parallel_for<EmbedRowsK>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(D)), [=](sycl::id<2> ix) {
    const int row = static_cast<int>(ix[0]), j = static_cast<int>(ix[1]);
    out[static_cast<size_t>(row) * D + j] = f2b(w4_value(embed, ids[row], j));
  });
}

// ---- RMSNorm rows / post-norm add -------------------------------------------------------------------------------
namespace {
class RmsRowsK;
class PostNormAddK;
class PostNormAddRmsK;
}
namespace {
class RmsRowsVecK;
class PostNormAddVecK;
class PostNormAddRmsVecK;
class PostNormAddBf16K;
class PostNormAddBf16VecK;
class PostNormAddRmsBf16K;
class PostNormAddRmsBf16VecK;
class GateApplyStridedK;
template <class T> class GateApplyStridedQatPrequantK;
template <class T> class SwiGluQatPrequantK;
class SwiGluQatPrequantCorrK;
}

void rmsnorm_rows(sycl::queue &q, const bf16 *x, const bf16 *gain, int n, float eps, int rows, bf16 *out, bool centered) {
  constexpr int kWg = 512;
  constexpr int kMaxPer = 16;
  if (n <= 0 || n > kWg * kMaxPer) throw std::invalid_argument("rmsnorm_rows: n > 8192");
  if (rows > 0 && (n & 3) == 0) {
    const int n4 = n >> 2;
    q.parallel_for<RmsRowsVecK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const bf16 *xr = x + static_cast<size_t>(row) * n;
      bf16 *yr = out + static_cast<size_t>(row) * n;
      float ss = 0.0f;
      sycl::vec<float, 4> vals[4];
      int cnt = 0;
      for (int j4 = tid; j4 < n4 && cnt < 4; j4 += kWg, ++cnt) {
        bf16 tmp[4];
        std::memcpy(tmp, xr + (j4 << 2), sizeof(tmp));
        sycl::vec<float, 4> v(b2f(tmp[0]), b2f(tmp[1]), b2f(tmp[2]), b2f(tmp[3]));
        vals[cnt] = v;
        ss += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
      }
      const float total_ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
      const float inv = 1.0f / sycl::sqrt(total_ss / static_cast<float>(n) + eps);
      for (int i = 0; i < cnt; ++i) {
        const int j = (tid + i * kWg) << 2;
        bf16 gtmp[4];
        std::memcpy(gtmp, gain + j, sizeof(gtmp));
        const float g0 = centered ? (1.0f + b2f(gtmp[0])) : b2f(gtmp[0]);
        const float g1 = centered ? (1.0f + b2f(gtmp[1])) : b2f(gtmp[1]);
        const float g2 = centered ? (1.0f + b2f(gtmp[2])) : b2f(gtmp[2]);
        const float g3 = centered ? (1.0f + b2f(gtmp[3])) : b2f(gtmp[3]);
        bf16 ytmp[4] = {
            f2b((vals[i].x() * inv) * g0),
            f2b((vals[i].y() * inv) * g1),
            f2b((vals[i].z() * inv) * g2),
            f2b((vals[i].w() * inv) * g3),
        };
        std::memcpy(yr + j, ytmp, sizeof(ytmp));
      }
    });
    return;
  }
  q.parallel_for<RmsRowsK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int tid = static_cast<int>(it.get_local_id(0));
    const int row = static_cast<int>(it.get_group(0));
    const bf16 *xr = x + static_cast<size_t>(row) * n;
    bf16 *yr = out + static_cast<size_t>(row) * n;
    const int per = (n + kWg - 1) / kWg;
    float ss = 0.0f;
    float vals[kMaxPer];
    int cnt = 0;
    for (int i = 0; i < per && cnt < kMaxPer; ++i, ++cnt) {
      const int j = tid + i * kWg;
      const float v = j < n ? b2f(xr[j]) : 0.0f;
      vals[cnt] = v;
      ss += v * v;
    }
    const float total_ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float inv = 1.0f / sycl::sqrt(total_ss / static_cast<float>(n) + eps);
    for (int i = 0; i < cnt; ++i) {
      const int j = tid + i * kWg;
      if (j >= n) break;
      const float g = centered ? (1.0f + b2f(gain[j])) : b2f(gain[j]);
      yr[j] = f2b((vals[i] * inv) * g);
    }
  });
}

void post_norm_add(sycl::queue &q, const float *o, bf16 *res, const bf16 *gain, int n, float eps, int rows) {
  constexpr int kWg = 512;
  constexpr int kMaxPer = 16;
  if (n <= 0 || n > kWg * kMaxPer) throw std::invalid_argument("post_norm_add: n > 8192");
  if (rows > 0 && (n & 3) == 0) {
    const int n4 = n >> 2;
    q.parallel_for<PostNormAddVecK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const float *orow = o + static_cast<size_t>(row) * n;
      bf16 *rr = res + static_cast<size_t>(row) * n;
      float ss = 0.0f;
      sycl::vec<float, 4> vals[4];
      int cnt = 0;
      for (int j4 = tid; j4 < n4 && cnt < 4; j4 += kWg, ++cnt) {
        float otmp[4];
        std::memcpy(otmp, orow + (j4 << 2), sizeof(otmp));
        sycl::vec<float, 4> v(bf16_round(otmp[0]), bf16_round(otmp[1]), bf16_round(otmp[2]), bf16_round(otmp[3]));
        vals[cnt] = v;
        ss += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
      }
      const float total_ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
      const float inv = 1.0f / sycl::sqrt(total_ss / static_cast<float>(n) + eps);
      for (int i = 0; i < cnt; ++i) {
        const int j = (tid + i * kWg) << 2;
        bf16 gtmp[4], rtmp[4];
        std::memcpy(gtmp, gain + j, sizeof(gtmp));
        std::memcpy(rtmp, rr + j, sizeof(rtmp));
        bf16 out_r[4] = {
            f2b(b2f(rtmp[0]) + bf16_round((vals[i].x() * inv) * (1.0f + b2f(gtmp[0])))),
            f2b(b2f(rtmp[1]) + bf16_round((vals[i].y() * inv) * (1.0f + b2f(gtmp[1])))),
            f2b(b2f(rtmp[2]) + bf16_round((vals[i].z() * inv) * (1.0f + b2f(gtmp[2])))),
            f2b(b2f(rtmp[3]) + bf16_round((vals[i].w() * inv) * (1.0f + b2f(gtmp[3])))),
        };
        std::memcpy(rr + j, out_r, sizeof(out_r));
      }
    });
    return;
  }
  q.parallel_for<PostNormAddK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int tid = static_cast<int>(it.get_local_id(0));
    const int row = static_cast<int>(it.get_group(0));
    const float *orow = o + static_cast<size_t>(row) * n;
    bf16 *rr = res + static_cast<size_t>(row) * n;
    const int per = (n + kWg - 1) / kWg;
    float ss = 0.0f;
    float vals[kMaxPer];
    int cnt = 0;
    for (int i = 0; i < per && cnt < kMaxPer; ++i, ++cnt) {
      const int j = tid + i * kWg;
      const float v = j < n ? bf16_round(orow[j]) : 0.0f;
      vals[cnt] = v;
      ss += v * v;
    }
    const float total_ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float inv = 1.0f / sycl::sqrt(total_ss / static_cast<float>(n) + eps);
    for (int i = 0; i < cnt; ++i) {
      const int j = tid + i * kWg;
      if (j >= n) break;
      const float g = 1.0f + b2f(gain[j]);
      rr[j] = f2b(b2f(rr[j]) + bf16_round((vals[i] * inv) * g));
    }
  });
}

void post_norm_add_bf16(sycl::queue &q, const bf16 *o, bf16 *res, const bf16 *gain, int n, float eps, int rows) {
  constexpr int kWg = 512;
  constexpr int kMaxPer = 16;
  if (n <= 0 || n > kWg * kMaxPer) throw std::invalid_argument("post_norm_add_bf16: n > 8192");
  if (rows > 0 && (n & 3) == 0) {
    const int n4 = n >> 2;
    q.parallel_for<PostNormAddBf16VecK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const bf16 *orow = o + static_cast<size_t>(row) * n;
      bf16 *rr = res + static_cast<size_t>(row) * n;
      float ss = 0.0f;
      sycl::vec<float, 4> vals[4];
      int cnt = 0;
      for (int j4 = tid; j4 < n4 && cnt < 4; j4 += kWg, ++cnt) {
        bf16 otmp[4];
        std::memcpy(otmp, orow + (j4 << 2), sizeof(otmp));
        sycl::vec<float, 4> v(b2f(otmp[0]), b2f(otmp[1]), b2f(otmp[2]), b2f(otmp[3]));
        vals[cnt] = v;
        ss += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
      }
      const float total_ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
      const float inv = 1.0f / sycl::sqrt(total_ss / static_cast<float>(n) + eps);
      for (int i = 0; i < cnt; ++i) {
        const int j = (tid + i * kWg) << 2;
        bf16 gtmp[4], rtmp[4];
        std::memcpy(gtmp, gain + j, sizeof(gtmp));
        std::memcpy(rtmp, rr + j, sizeof(rtmp));
        bf16 out_r[4] = {
            f2b(b2f(rtmp[0]) + bf16_round((vals[i].x() * inv) * (1.0f + b2f(gtmp[0])))),
            f2b(b2f(rtmp[1]) + bf16_round((vals[i].y() * inv) * (1.0f + b2f(gtmp[1])))),
            f2b(b2f(rtmp[2]) + bf16_round((vals[i].z() * inv) * (1.0f + b2f(gtmp[2])))),
            f2b(b2f(rtmp[3]) + bf16_round((vals[i].w() * inv) * (1.0f + b2f(gtmp[3])))),
        };
        std::memcpy(rr + j, out_r, sizeof(out_r));
      }
    });
    return;
  }
  q.parallel_for<PostNormAddBf16K>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int tid = static_cast<int>(it.get_local_id(0));
    const int row = static_cast<int>(it.get_group(0));
    const bf16 *orow = o + static_cast<size_t>(row) * n;
    bf16 *rr = res + static_cast<size_t>(row) * n;
    const int per = (n + kWg - 1) / kWg;
    float ss = 0.0f;
    float vals[kMaxPer];
    int cnt = 0;
    for (int i = 0; i < per && cnt < kMaxPer; ++i, ++cnt) {
      const int j = tid + i * kWg;
      const float v = j < n ? b2f(orow[j]) : 0.0f;
      vals[cnt] = v;
      ss += v * v;
    }
    const float total_ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float inv = 1.0f / sycl::sqrt(total_ss / static_cast<float>(n) + eps);
    for (int i = 0; i < cnt; ++i) {
      const int j = tid + i * kWg;
      if (j >= n) break;
      const float g = 1.0f + b2f(gain[j]);
      rr[j] = f2b(b2f(rr[j]) + bf16_round((vals[i] * inv) * g));
    }
  });
}

void post_norm_add_rmsnorm_bf16(sycl::queue &q, const bf16 *o, bf16 *res, const bf16 *post_gain, const bf16 *pre_gain,
                                int n, float post_eps, float pre_eps, int rows, bf16 *xn_out, bool pre_centered) {
  constexpr int kWg = 512;
  constexpr int kMaxPer = 16;
  if (n <= 0 || n > kWg * kMaxPer) throw std::invalid_argument("post_norm_add_rmsnorm_bf16: n > 8192");
  if (rows > 0 && (n & 3) == 0) {
    const int n4 = n >> 2;
    q.parallel_for<PostNormAddRmsBf16VecK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const bf16 *orow = o + static_cast<size_t>(row) * n;
      bf16 *rr = res + static_cast<size_t>(row) * n;
      bf16 *xr_out = xn_out + static_cast<size_t>(row) * n;
      float ss1 = 0.0f;
      sycl::vec<float, 4> vals[4];
      int cnt = 0;
      for (int j4 = tid; j4 < n4 && cnt < 4; j4 += kWg, ++cnt) {
        bf16 otmp[4];
        std::memcpy(otmp, orow + (j4 << 2), sizeof(otmp));
        sycl::vec<float, 4> v(b2f(otmp[0]), b2f(otmp[1]), b2f(otmp[2]), b2f(otmp[3]));
        vals[cnt] = v;
        ss1 += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
      }
      const float total_ss1 = sycl::reduce_over_group(it.get_group(), ss1, sycl::plus<float>());
      const float inv1 = 1.0f / sycl::sqrt(total_ss1 / static_cast<float>(n) + post_eps);
      float ss2 = 0.0f;
      for (int i = 0; i < cnt; ++i) {
        const int j = (tid + i * kWg) << 2;
        bf16 g1tmp[4], rtmp[4];
        std::memcpy(g1tmp, post_gain + j, sizeof(g1tmp));
        std::memcpy(rtmp, rr + j, sizeof(rtmp));
        const float r0 = bf16_round(b2f(rtmp[0]) + bf16_round((vals[i].x() * inv1) * (1.0f + b2f(g1tmp[0]))));
        const float r1 = bf16_round(b2f(rtmp[1]) + bf16_round((vals[i].y() * inv1) * (1.0f + b2f(g1tmp[1]))));
        const float r2 = bf16_round(b2f(rtmp[2]) + bf16_round((vals[i].z() * inv1) * (1.0f + b2f(g1tmp[2]))));
        const float r3 = bf16_round(b2f(rtmp[3]) + bf16_round((vals[i].w() * inv1) * (1.0f + b2f(g1tmp[3]))));
        bf16 out_r[4] = {f2b(r0), f2b(r1), f2b(r2), f2b(r3)};
        std::memcpy(rr + j, out_r, sizeof(out_r));
        vals[i] = sycl::vec<float, 4>(r0, r1, r2, r3);
        ss2 += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
      }
      const float total_ss2 = sycl::reduce_over_group(it.get_group(), ss2, sycl::plus<float>());
      const float inv2 = 1.0f / sycl::sqrt(total_ss2 / static_cast<float>(n) + pre_eps);
      for (int i = 0; i < cnt; ++i) {
        const int j = (tid + i * kWg) << 2;
        bf16 g2tmp[4];
        std::memcpy(g2tmp, pre_gain + j, sizeof(g2tmp));
        const float g0 = pre_centered ? (1.0f + b2f(g2tmp[0])) : b2f(g2tmp[0]);
        const float g1 = pre_centered ? (1.0f + b2f(g2tmp[1])) : b2f(g2tmp[1]);
        const float g2 = pre_centered ? (1.0f + b2f(g2tmp[2])) : b2f(g2tmp[2]);
        const float g3 = pre_centered ? (1.0f + b2f(g2tmp[3])) : b2f(g2tmp[3]);
        bf16 out_x[4] = {
            f2b((vals[i].x() * inv2) * g0),
            f2b((vals[i].y() * inv2) * g1),
            f2b((vals[i].z() * inv2) * g2),
            f2b((vals[i].w() * inv2) * g3),
        };
        std::memcpy(xr_out + j, out_x, sizeof(out_x));
      }
    });
    return;
  }
  q.parallel_for<PostNormAddRmsBf16K>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int tid = static_cast<int>(it.get_local_id(0));
    const int row = static_cast<int>(it.get_group(0));
    const bf16 *orow = o + static_cast<size_t>(row) * n;
    bf16 *rr = res + static_cast<size_t>(row) * n;
    bf16 *xr_out = xn_out + static_cast<size_t>(row) * n;
    const int per = (n + kWg - 1) / kWg;
    float ss1 = 0.0f;
    float vals[kMaxPer];
    int cnt = 0;
    for (int i = 0; i < per && cnt < kMaxPer; ++i, ++cnt) {
      const int j = tid + i * kWg;
      const float v = j < n ? b2f(orow[j]) : 0.0f;
      vals[cnt] = v;
      ss1 += v * v;
    }
    const float total_ss1 = sycl::reduce_over_group(it.get_group(), ss1, sycl::plus<float>());
    const float inv1 = 1.0f / sycl::sqrt(total_ss1 / static_cast<float>(n) + post_eps);
    float ss2 = 0.0f;
    for (int i = 0; i < cnt; ++i) {
      const int j = tid + i * kWg;
      if (j >= n) break;
      const float g1 = 1.0f + b2f(post_gain[j]);
      const float r = bf16_round(b2f(rr[j]) + bf16_round((vals[i] * inv1) * g1));
      rr[j] = f2b(r);
      vals[i] = r;
      ss2 += r * r;
    }
    const float total_ss2 = sycl::reduce_over_group(it.get_group(), ss2, sycl::plus<float>());
    const float inv2 = 1.0f / sycl::sqrt(total_ss2 / static_cast<float>(n) + pre_eps);
    for (int i = 0; i < cnt; ++i) {
      const int j = tid + i * kWg;
      if (j >= n) break;
      const float g2 = pre_centered ? (1.0f + b2f(pre_gain[j])) : b2f(pre_gain[j]);
      xr_out[j] = f2b((vals[i] * inv2) * g2);
    }
  });
}

void post_norm_add_rmsnorm(sycl::queue &q, const float *o, bf16 *res, const bf16 *post_gain, const bf16 *pre_gain,
                           int n, float post_eps, float pre_eps, int rows, bf16 *xn_out, bool pre_centered) {
  constexpr int kWg = 512;
  constexpr int kMaxPer = 16;
  if (n <= 0 || n > kWg * kMaxPer) throw std::invalid_argument("post_norm_add_rmsnorm: n > 8192");
  if (rows > 0 && (n & 3) == 0) {
    const int n4 = n >> 2;
    q.parallel_for<PostNormAddRmsVecK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const float *orow = o + static_cast<size_t>(row) * n;
      bf16 *rr = res + static_cast<size_t>(row) * n;
      bf16 *xr_out = xn_out + static_cast<size_t>(row) * n;
      float ss1 = 0.0f;
      sycl::vec<float, 4> vals[4];
      int cnt = 0;
      for (int j4 = tid; j4 < n4 && cnt < 4; j4 += kWg, ++cnt) {
        float otmp[4];
        std::memcpy(otmp, orow + (j4 << 2), sizeof(otmp));
        sycl::vec<float, 4> v(bf16_round(otmp[0]), bf16_round(otmp[1]), bf16_round(otmp[2]), bf16_round(otmp[3]));
        vals[cnt] = v;
        ss1 += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
      }
      const float total_ss1 = sycl::reduce_over_group(it.get_group(), ss1, sycl::plus<float>());
      const float inv1 = 1.0f / sycl::sqrt(total_ss1 / static_cast<float>(n) + post_eps);
      float ss2 = 0.0f;
      for (int i = 0; i < cnt; ++i) {
        const int j = (tid + i * kWg) << 2;
        bf16 g1tmp[4], rtmp[4];
        std::memcpy(g1tmp, post_gain + j, sizeof(g1tmp));
        std::memcpy(rtmp, rr + j, sizeof(rtmp));
        const float r0 = bf16_round(b2f(rtmp[0]) + bf16_round((vals[i].x() * inv1) * (1.0f + b2f(g1tmp[0]))));
        const float r1 = bf16_round(b2f(rtmp[1]) + bf16_round((vals[i].y() * inv1) * (1.0f + b2f(g1tmp[1]))));
        const float r2 = bf16_round(b2f(rtmp[2]) + bf16_round((vals[i].z() * inv1) * (1.0f + b2f(g1tmp[2]))));
        const float r3 = bf16_round(b2f(rtmp[3]) + bf16_round((vals[i].w() * inv1) * (1.0f + b2f(g1tmp[3]))));
        bf16 out_r[4] = {f2b(r0), f2b(r1), f2b(r2), f2b(r3)};
        std::memcpy(rr + j, out_r, sizeof(out_r));
        vals[i] = sycl::vec<float, 4>(r0, r1, r2, r3);
        ss2 += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
      }
      const float total_ss2 = sycl::reduce_over_group(it.get_group(), ss2, sycl::plus<float>());
      const float inv2 = 1.0f / sycl::sqrt(total_ss2 / static_cast<float>(n) + pre_eps);
      for (int i = 0; i < cnt; ++i) {
        const int j = (tid + i * kWg) << 2;
        bf16 g2tmp[4];
        std::memcpy(g2tmp, pre_gain + j, sizeof(g2tmp));
        const float g0 = pre_centered ? (1.0f + b2f(g2tmp[0])) : b2f(g2tmp[0]);
        const float g1 = pre_centered ? (1.0f + b2f(g2tmp[1])) : b2f(g2tmp[1]);
        const float g2 = pre_centered ? (1.0f + b2f(g2tmp[2])) : b2f(g2tmp[2]);
        const float g3 = pre_centered ? (1.0f + b2f(g2tmp[3])) : b2f(g2tmp[3]);
        bf16 out_x[4] = {
            f2b((vals[i].x() * inv2) * g0),
            f2b((vals[i].y() * inv2) * g1),
            f2b((vals[i].z() * inv2) * g2),
            f2b((vals[i].w() * inv2) * g3),
        };
        std::memcpy(xr_out + j, out_x, sizeof(out_x));
      }
    });
    return;
  }
  q.parallel_for<PostNormAddRmsK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int tid = static_cast<int>(it.get_local_id(0));
    const int row = static_cast<int>(it.get_group(0));
    const float *orow = o + static_cast<size_t>(row) * n;
    bf16 *rr = res + static_cast<size_t>(row) * n;
    bf16 *xr_out = xn_out + static_cast<size_t>(row) * n;
    const int per = (n + kWg - 1) / kWg;
    float ss1 = 0.0f;
    float vals[kMaxPer];
    int cnt = 0;
    for (int i = 0; i < per && cnt < kMaxPer; ++i, ++cnt) {
      const int j = tid + i * kWg;
      const float v = j < n ? bf16_round(orow[j]) : 0.0f;
      vals[cnt] = v;
      ss1 += v * v;
    }
    const float total_ss1 = sycl::reduce_over_group(it.get_group(), ss1, sycl::plus<float>());
    const float inv1 = 1.0f / sycl::sqrt(total_ss1 / static_cast<float>(n) + post_eps);
    float ss2 = 0.0f;
    for (int i = 0; i < cnt; ++i) {
      const int j = tid + i * kWg;
      if (j >= n) {
        vals[i] = 0.0f;
        continue;
      }
      const float g1 = 1.0f + b2f(post_gain[j]);
      const float r_new = bf16_round(b2f(rr[j]) + bf16_round((vals[i] * inv1) * g1));
      rr[j] = f2b(r_new);
      vals[i] = r_new;
      ss2 += r_new * r_new;
    }
    const float total_ss2 = sycl::reduce_over_group(it.get_group(), ss2, sycl::plus<float>());
    const float inv2 = 1.0f / sycl::sqrt(total_ss2 / static_cast<float>(n) + pre_eps);
    for (int i = 0; i < cnt; ++i) {
      const int j = tid + i * kWg;
      if (j >= n) break;
      const float g2 = pre_centered ? (1.0f + b2f(pre_gain[j])) : b2f(pre_gain[j]);
      xr_out[j] = f2b((vals[i] * inv2) * g2);
    }
  });
}

// ---- Q/K per-head norm, RoPE (local only) and bf16 KV write -------------------------------------------------------
namespace {
class QkPrepK;
}
void qk_prep(sycl::queue &q, const float *q_in, const float *k_in, const float *v_in, bf16 *q_out, bf16 *kcache, bf16 *vcache, int rows, int64_t pos0,
             const float *inv_freq, int heads, int kv_heads, int head_dim, float qk_scale, float eps, bool rope, int ring_pages,
             bf16 *kcache_peer, bf16 *vcache_peer, const int32_t *pos_word, const int32_t *tree_depths,
             int ld_q, int ld_k, int ld_v,
             int slot_id, int slot_pages, const int32_t *row_slots, const int32_t *row_pos, const int32_t *row_rope_pos,
             const int32_t *page_table) {
  const int half = head_dim / 2;
  const int groups = heads + kv_heads;
  const int64_t stride_q = ld_q > 0 ? ld_q : static_cast<int64_t>(heads) * head_dim;
  const int64_t stride_k = ld_k > 0 ? ld_k : static_cast<int64_t>(kv_heads) * head_dim;
  const int64_t stride_v = ld_v > 0 ? ld_v : static_cast<int64_t>(kv_heads) * head_dim;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(64), cgh);
    cgh.parallel_for<QkPrepK>(sycl::nd_range<1>(static_cast<size_t>(rows) * groups * half, half), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int64_t gid = static_cast<int64_t>(it.get_group(0));
      const int hi = static_cast<int>(gid % groups);
      const int row = static_cast<int>(gid / groups);
      int64_t pos, pos_rope;
      int slot;
      if (row_pos) {
        slot = row_slots ? static_cast<int>(row_slots[row]) : slot_id;
        pos = static_cast<int64_t>(row_pos[row]);
        pos_rope = row_rope_pos ? static_cast<int64_t>(row_rope_pos[row]) : pos;
      } else {
        slot = slot_id;
        const int64_t p_base = pos_word ? static_cast<int64_t>(pos_word[0]) : pos0;
        pos = p_base + row;
        pos_rope = tree_depths ? (p_base + static_cast<int64_t>(tree_depths[row])) : pos;
      }
      const int64_t page_in_slot = ring_pages > 0 ? ((pos >> 6) % ring_pages) : (pos >> 6);
      const int64_t page = (page_table && ring_pages == 0)
                               ? static_cast<int64_t>(page_table[static_cast<size_t>(slot) * static_cast<size_t>(slot_pages) + static_cast<size_t>(page_in_slot)])
                               : static_cast<int64_t>(slot) * slot_pages + page_in_slot;
      const int off = static_cast<int>(pos & 63);
      const size_t slot_base = ((static_cast<size_t>(page) * kv_heads + (hi < heads ? 0 : (hi - heads))) * 64 + static_cast<size_t>(off)) * head_dim;
      const float *src = hi < heads ? (q_in + static_cast<int64_t>(row) * stride_q + static_cast<int64_t>(hi) * head_dim)
                                    : (k_in + static_cast<int64_t>(row) * stride_k + static_cast<int64_t>(hi - heads) * head_dim);
      const float a = bf16_round(src[tid]), b = bf16_round(src[tid + half]);
      red[tid] = a * a + b * b;
      sycl::group_barrier(it.get_group());
      for (int stride = half / 2; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        sycl::group_barrier(it.get_group());
      }
      const float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(head_dim) + eps);
      if (hi < heads) {
        bf16 *dst = q_out + (static_cast<int64_t>(row) * heads + hi) * head_dim;
        const float aa = a * (inv * qk_scale), bb = b * (inv * qk_scale);
        if (rope) {
          const float f = static_cast<float>(pos_rope) * inv_freq[tid];
          const float c = sycl::cos(f), s = sycl::sin(f);
          dst[tid] = f2b(aa * c - bb * s);
          dst[tid + half] = f2b(bb * c + aa * s);
        } else {
          dst[tid] = f2b(aa);
          dst[tid + half] = f2b(bb);
        }
      } else {
        const int kh = hi - heads;
        bf16 *kdst = kcache + slot_base;
        const float aa = a * inv, bb = b * inv;
        bf16 k0, k1;
        if (rope) {
          const float f = static_cast<float>(pos_rope) * inv_freq[tid];
          const float c = sycl::cos(f), s = sycl::sin(f);
          k0 = f2b(aa * c - bb * s);
          k1 = f2b(bb * c + aa * s);
        } else {
          k0 = f2b(aa);
          k1 = f2b(bb);
        }
        kdst[tid] = k0;
        kdst[tid + half] = k1;
        const float *vsrc = v_in + static_cast<int64_t>(row) * stride_v + static_cast<int64_t>(kh) * head_dim;
        bf16 *vdst = vcache + slot_base;
        const bf16 v0 = f2b(bf16_round(vsrc[tid])), v1 = f2b(bf16_round(vsrc[tid + half]));
        vdst[tid] = v0;
        vdst[tid + half] = v1;
        if (kcache_peer) {  // TP2 row split: the peer's KV holds this row too (it is read locally by the peer's attention)
          bf16 *kdp = kcache_peer + slot_base, *vdp = vcache_peer + slot_base;
          kdp[tid] = k0;
          kdp[tid + half] = k1;
          vdp[tid] = v0;
          vdp[tid + half] = v1;
        }
      }
    });
  });
}

// ---- Q/K per-head norm, RoPE (local only) and int8 KV write (one fp32 scale per token-head) ------------------------
namespace {
template <class T> class QkPrepI8K;
}
template <class T>
static void qk_prep_i8_t(sycl::queue &q, const T *q_in, const T *k_in, const T *v_in, bf16 *q_out, int8_t *kcache, int8_t *vcache,
                float *kscale, float *vscale, int rows, int64_t pos0, const float *inv_freq, int heads, int kv_heads, int head_dim,
                float qk_scale, float eps, bool rope, int ring_pages, const int32_t *pos_word, const int32_t *tree_depths,
                int ld_q, int ld_k, int ld_v,
                int slot_id, int slot_pages, const int32_t *row_slots, const int32_t *row_pos, const int32_t *row_rope_pos,
                const int32_t *page_table) {
  const int half = head_dim / 2;
  const int groups = heads + kv_heads;
  const int64_t stride_q = ld_q > 0 ? ld_q : static_cast<int64_t>(heads) * head_dim;
  const int64_t stride_k = ld_k > 0 ? ld_k : static_cast<int64_t>(kv_heads) * head_dim;
  const int64_t stride_v = ld_v > 0 ? ld_v : static_cast<int64_t>(kv_heads) * head_dim;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(64), cgh);
    cgh.parallel_for<QkPrepI8K<T>>(sycl::nd_range<1>(static_cast<size_t>(rows) * groups * half, half), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int64_t gid = static_cast<int64_t>(it.get_group(0));
      const int hi = static_cast<int>(gid % groups);
      const int row = static_cast<int>(gid / groups);
      int64_t pos, pos_rope;
      int slot;
      if (row_pos) {
        slot = row_slots ? static_cast<int>(row_slots[row]) : slot_id;
        pos = static_cast<int64_t>(row_pos[row]);
        pos_rope = row_rope_pos ? static_cast<int64_t>(row_rope_pos[row]) : pos;
      } else {
        slot = slot_id;
        const int64_t p_base = pos_word ? static_cast<int64_t>(pos_word[0]) : pos0;
        pos = p_base + row;
        pos_rope = tree_depths ? (p_base + static_cast<int64_t>(tree_depths[row])) : pos;
      }
      const int64_t page_in_slot = ring_pages > 0 ? ((pos >> 6) % ring_pages) : (pos >> 6);
      const int64_t page = (page_table && ring_pages == 0)
                               ? static_cast<int64_t>(page_table[static_cast<size_t>(slot) * static_cast<size_t>(slot_pages) + static_cast<size_t>(page_in_slot)])
                               : static_cast<int64_t>(slot) * slot_pages + page_in_slot;
      const int off = static_cast<int>(pos & 63);
      const size_t slot_base = ((static_cast<size_t>(page) * kv_heads + (hi < heads ? 0 : (hi - heads))) * 64 + static_cast<size_t>(off)) * head_dim;
      const size_t scale_idx = (static_cast<size_t>(page) * kv_heads + (hi < heads ? 0 : (hi - heads))) * 64 + static_cast<size_t>(off);
      const T *src = hi < heads ? (q_in + static_cast<int64_t>(row) * stride_q + static_cast<int64_t>(hi) * head_dim)
                                    : (k_in + static_cast<int64_t>(row) * stride_k + static_cast<int64_t>(hi - heads) * head_dim);
      const float a = bf16_round(static_cast<float>(src[tid])), b = bf16_round(static_cast<float>(src[tid + half]));
      red[tid] = a * a + b * b;
      sycl::group_barrier(it.get_group());
      for (int stride = half / 2; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        sycl::group_barrier(it.get_group());
      }
      const float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(head_dim) + eps);
      // all threads must have read the RMS sum before the K branch reuses `red` for the amax reductions (the shared
      // slot is per work-group; without this barrier a sub-group's read could see the amax and corrupt the K norm)
      sycl::group_barrier(it.get_group());
      if (hi < heads) {
        bf16 *dst = q_out + (static_cast<int64_t>(row) * heads + hi) * head_dim;
        const float aa = a * (inv * qk_scale), bb = b * (inv * qk_scale);
        if (rope) {
          const float f = static_cast<float>(pos_rope) * inv_freq[tid];
          const float c = sycl::cos(f), s = sycl::sin(f);
          dst[tid] = f2b(aa * c - bb * s);
          dst[tid + half] = f2b(bb * c + aa * s);
        } else {
          dst[tid] = f2b(aa);
          dst[tid + half] = f2b(bb);
        }
      } else {
        const int kh = hi - heads;
        int8_t *kdst = kcache + slot_base;
        float *ks = kscale + scale_idx;
        const float aa = a * inv, bb = b * inv;
        float k0, k1;
        if (rope) {
          const float f = static_cast<float>(pos_rope) * inv_freq[tid];
          const float c = sycl::cos(f), s = sycl::sin(f);
          k0 = bf16_round(aa * c - bb * s);
          k1 = bf16_round(bb * c + aa * s);
        } else {
          k0 = bf16_round(aa);
          k1 = bf16_round(bb);
        }
        // one scale per (token, kv head): the amax over the bf16 head vector (qsa_ref_i8: s = amax / 127, rne).
        // The head's 128 dims are 64 threads' pairs, reduced in the group's shared slot (as the RMS above).
        red[tid] = sycl::fmax(sycl::fabs(k0), sycl::fabs(k1));
        sycl::group_barrier(it.get_group());
        for (int stride = half / 2; stride > 0; stride >>= 1) {
          if (tid < stride) red[tid] = sycl::fmax(red[tid], red[tid + stride]);
          sycl::group_barrier(it.get_group());
        }
        const float amx = red[0];
        const float ks_inv = amx > 0.0f ? 127.0f / amx : 0.0f;
        const float kv = amx > 0.0f ? amx / 127.0f : 0.0f;
        if (tid == 0) *ks = kv;
        kdst[tid] = static_cast<int8_t>(sycl::rint(sycl::fmin(sycl::fmax(k0 * ks_inv, -127.0f), 127.0f)));
        kdst[tid + half] = static_cast<int8_t>(sycl::rint(sycl::fmin(sycl::fmax(k1 * ks_inv, -127.0f), 127.0f)));
        // V: the same over the bf16-rounded value row
        const T *vsrc = v_in + static_cast<int64_t>(row) * stride_v + static_cast<int64_t>(kh) * head_dim;
        const float v0 = bf16_round(static_cast<float>(vsrc[tid])), v1 = bf16_round(static_cast<float>(vsrc[tid + half]));
        sycl::group_barrier(it.get_group());
        red[tid] = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
        sycl::group_barrier(it.get_group());
        for (int stride = half / 2; stride > 0; stride >>= 1) {
          if (tid < stride) red[tid] = sycl::fmax(red[tid], red[tid + stride]);
          sycl::group_barrier(it.get_group());
        }
        const float vmx = red[0];
        const float vs_inv = vmx > 0.0f ? 127.0f / vmx : 0.0f;
        const float vv = vmx > 0.0f ? vmx / 127.0f : 0.0f;
        if (tid == 0) vscale[scale_idx] = vv;
        int8_t *vdst = vcache + slot_base;
        vdst[tid] = static_cast<int8_t>(sycl::rint(sycl::fmin(sycl::fmax(v0 * vs_inv, -127.0f), 127.0f)));
        vdst[tid + half] = static_cast<int8_t>(sycl::rint(sycl::fmin(sycl::fmax(v1 * vs_inv, -127.0f), 127.0f)));
      }
    });
  });
}
void qk_prep_i8(sycl::queue &q, const float *q_in, const float *k_in, const float *v_in, bf16 *q_out, int8_t *kcache, int8_t *vcache,
                float *kscale, float *vscale, int rows, int64_t pos0, const float *inv_freq, int heads, int kv_heads, int head_dim,
                float qk_scale, float eps, bool rope, int ring_pages, const int32_t *pos_word, const int32_t *tree_depths,
                int ld_q, int ld_k, int ld_v,
                int slot_id, int slot_pages, const int32_t *row_slots, const int32_t *row_pos, const int32_t *row_rope_pos,
                const int32_t *page_table) {
  qk_prep_i8_t(q, q_in, k_in, v_in, q_out, kcache, vcache, kscale, vscale, rows, pos0, inv_freq, heads, kv_heads, head_dim, qk_scale, eps, rope, ring_pages, pos_word, tree_depths, ld_q, ld_k, ld_v, slot_id, slot_pages, row_slots, row_pos, row_rope_pos, page_table);
}
void qk_prep_i8(sycl::queue &q, const bf16 *q_in, const bf16 *k_in, const bf16 *v_in, bf16 *q_out, int8_t *kcache, int8_t *vcache,
                float *kscale, float *vscale, int rows, int64_t pos0, const float *inv_freq, int heads, int kv_heads, int head_dim,
                float qk_scale, float eps, bool rope, int ring_pages, const int32_t *pos_word, const int32_t *tree_depths,
                int ld_q, int ld_k, int ld_v,
                int slot_id, int slot_pages, const int32_t *row_slots, const int32_t *row_pos, const int32_t *row_rope_pos,
                const int32_t *page_table) {
  qk_prep_i8_t(q, q_in, k_in, v_in, q_out, kcache, vcache, kscale, vscale, rows, pos0, inv_freq, heads, kv_heads, head_dim, qk_scale, eps, rope, ring_pages, pos_word, tree_depths, ld_q, ld_k, ld_v, slot_id, slot_pages, row_slots, row_pos, row_rope_pos, page_table);
}

// ---- Q/K per-head norm, RoPE (local only), randomized Hadamard H_128*D, and asymmetric g64 int4 KV write -----------
namespace {
template <class T> class QkPrepI4K;
}
// ---- XEN_MUSE_FAST_HELPERS=1: the decode step's small kernels as one ESIMD thread per (row, head) or (row, 256 columns), everything in registers: no SLM and
// no barriers (the SIMT forms take up to 20 per launch). The same arithmetic in the same order; exp, sin and cos may differ in the last fp32 bit.
bool fast_helpers() {
  static const bool v = [] { const char *e = std::getenv("XEN_MUSE_FAST_HELPERS"); return e && std::string(e) == "1"; }();
  return v;
}
namespace {
namespace ei = sycl::ext::intel::esimd;
template <class T> class QkPrepI4FastK;
template <class T> class GateUnrotFastK;
template <class T> class SwiGluFastK;
template <int N>
SYCL_ESIMD_FUNCTION inline ei::simd<float, N> bfr(ei::simd<float, N> x) { return ei::simd<float, N>(ei::simd<bf16, N>(x)); }
template <int N>
SYCL_ESIMD_FUNCTION inline ei::simd<float, N> load_f(const float *p) {
  ei::simd<float, N> v;
#pragma unroll
  for (int i = 0; i < N; i += 64) v.template select<64, 1>(i) = ei::block_load<float, 64>(p + i);
  return bfr<N>(v);
}
template <int N>
SYCL_ESIMD_FUNCTION inline ei::simd<float, N> load_f(const bf16 *p) {
  ei::simd<bf16, N> v;
#pragma unroll
  for (int i = 0; i < N; i += 128) v.template select<128, 1>(i) = ei::block_load<bf16, 128>(p + i);
  return ei::simd<float, N>(v);
}
SYCL_ESIMD_FUNCTION inline ei::simd<float, 128> rot_signs() {
  ei::simd<uint32_t, 4> w;
  w[0] = static_cast<uint32_t>(kRotMaskLo), w[1] = static_cast<uint32_t>(kRotMaskLo >> 32), w[2] = static_cast<uint32_t>(kRotMaskHi), w[3] = static_cast<uint32_t>(kRotMaskHi >> 32);
  ei::simd<float, 128> s;
  const ei::simd<uint32_t, 32> sh(0, 1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const ei::simd<uint32_t, 32> b = (ei::simd<uint32_t, 32>(static_cast<uint32_t>(w[i])) >> sh) & 1u;
    s.template select<32, 1>(i * 32) = ei::simd<float, 32>(b) * 2.f - 1.f;
  }
  return s;
}
// H_128 v (natural order), the butterflies from the closest pair to the farthest: each pass takes neighbours and leaves sums | differences, so 7 passes
// bring the order back.
SYCL_ESIMD_FUNCTION inline ei::simd<float, 128> fwht128_v(ei::simd<float, 128> v) {
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const ei::simd<float, 64> a = v.template select<64, 2>(0), b = v.template select<64, 2>(1);
    v.template select<64, 1>(0) = a + b;
    v.template select<64, 1>(64) = a - b;
  }
  return v;
}
// sin and cos of 64 angles in [0, 2^17]: reduced by pi / 2 in two fused steps, then minimax polynomials (< 1e-7 absolute)
SYCL_ESIMD_FUNCTION inline void sincos64(ei::simd<float, 64> x, ei::simd<float, 64> &s, ei::simd<float, 64> &c) {
  const ei::simd<float, 64> k = ei::rnde<float, 64>(x * 0.636619772367581343f);
  ei::simd<float, 64> r = sycl::ext::intel::experimental::esimd::fma(k, ei::simd<float, 64>(-1.57079637050628662109375f), x);
  r = sycl::ext::intel::experimental::esimd::fma(k, ei::simd<float, 64>(4.37113900018624283e-8f), r);
  const ei::simd<float, 64> z = r * r;
  const ei::simd<float, 64> sp = r + r * z * (-1.6666654611e-1f + z * (8.3321608736e-3f + z * -1.9515295891e-4f));
  const ei::simd<float, 64> cp = 1.f - 0.5f * z + z * z * (4.166664568298827e-2f + z * (-1.388731625493765e-3f + z * 2.443315711809948e-5f));
  const ei::simd<int32_t, 64> qi = k;
  const ei::simd_mask<64> sw = (qi & 1) != 0, sn = (qi & 2) != 0, cn = ((qi + 1) & 2) != 0;
  s = sp, s.merge(cp, sw), c = cp, c.merge(sp, sw);
  s.merge(-s, sn), c.merge(-c, cn);
}
// 256 activations -> int8 codes; the group's scale and row sum go to SLM and the row's first thread writes them in whole blocks (a 2- or 4-byte store per thread
// into a shared line costs about 1 us per launch). One work-group per row, ng threads.
constexpr int kFastGroups = 32;  // the most 256-column groups per row
SYCL_ESIMD_FUNCTION inline void qat_store(ei::simd<float, 256> x, int8_t *dst, float *sa, bf16 *rs, int g, int ng, int ng_pad) {
  const float amax = ei::hmax<float>(ei::simd<float, 256>(ei::abs(x)));
  const float rsum = ei::reduce<float>(x, std::plus<>());
  const float s = amax > 0.0f ? (amax / 127.0f) : 0.0f, inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
  ei::slm_block_store<float, 1>(g * 4, ei::simd<float, 1>(s));
  ei::slm_block_store<float, 1>(kFastGroups * 4 + g * 4, ei::simd<float, 1>(rsum));
#pragma unroll
  for (int i = 0; i < 256; i += 128) {
    ei::simd<float, 128> q = ei::rnde<float, 128>(ei::simd<float, 128>(x.template select<128, 1>(i)) * inv);
    q = ei::max<float, 128>(ei::min<float, 128>(q, ei::simd<float, 128>(127.f)), ei::simd<float, 128>(-127.f));
    ei::simd<int8_t, 128> b = ei::simd<int32_t, 128>(q);
    ei::block_store<uint32_t, 32>(reinterpret_cast<uint32_t *>(dst + i), b.template bit_cast_view<uint32_t>().read());
  }
  ei::barrier();
  if (g) return;
  ei::simd<float, kFastGroups> sv = ei::slm_block_load<float, kFastGroups>(0), rv = ei::slm_block_load<float, kFastGroups>(kFastGroups * 4);
  rv.merge(0.f, ei::simd<int32_t, kFastGroups>(0, 1) >= ng);
  ei::simd<bf16, kFastGroups> rb = rv;
  int at = 0;  // ng floats: 16, 16, 8, 4, 2, 1
  auto put = [&]<int N>() SYCL_ESIMD_FUNCTION {
    if (ng - at >= N) {
      ei::simd<float, N> v;
#pragma unroll
      for (int k = 0; k < N; ++k) v[k] = static_cast<float>(sv[at + k]);
      ei::block_store<float, N>(sa + at, v);
      at += N;
    }
  };
  if (ng >= 16) {
    ei::block_store<float, 16>(sa, sv.template select<16, 1>(0));
    at = 16;
  }
  if (ng >= 32) {
    ei::block_store<float, 16>(sa + 16, sv.template select<16, 1>(16));
    at = 32;
  }
  put.template operator()<8>(), put.template operator()<4>(), put.template operator()<2>(), put.template operator()<1>();
  ei::block_store<uint32_t, 8>(reinterpret_cast<uint32_t *>(rs), rb.template bit_cast_view<uint32_t>().template select<8, 1>(0).read());
  if (ng_pad > 16) ei::block_store<uint32_t, 8>(reinterpret_cast<uint32_t *>(rs + 16), rb.template bit_cast_view<uint32_t>().template select<8, 1>(8).read());
}
template <class T>
void swiglu_fast(sycl::queue &q, const T *gu, int inter, int rows, int8_t *aq, float *sa, bf16 *rs) {
  const int ng = inter / 256, ng_pad = (ng + 15) & ~15;
  q.parallel_for<SwiGluFastK<T>>(sycl::nd_range<1>(static_cast<size_t>(rows) * ng, ng), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    ei::slm_init<kFastGroups * 8>();
    const int r = static_cast<int>(it.get_group(0)), g = static_cast<int>(it.get_local_id(0));
    const T *p = gu + static_cast<size_t>(r) * 2 * inter + g * 256;
    ei::simd<float, 256> x;
#pragma unroll
    for (int i = 0; i < 256; i += 128) {
      const ei::simd<float, 128> gv = load_f<128>(p + i), uv = load_f<128>(p + inter + i);
      const ei::simd<float, 128> sg = ei::inv(ei::simd<float, 128>(1.f + ei::exp<float, 128>(-gv)));
      x.template select<128, 1>(i) = bfr<128>(bfr<128>(gv * sg) * uv);
    }
    qat_store(x, aq + static_cast<size_t>(r) * inter + g * 256, sa + static_cast<size_t>(r) * ng, rs + static_cast<size_t>(r) * ng_pad, g, ng, ng_pad);
  });
}
template <class T>
void gate_unrot_fast(sycl::queue &q, const bf16 *attn, const T *gate, int rows, int cols, int ld_gate, int8_t *aq, float *sa, bf16 *rs) {
  const int ng = cols / 256, ng_pad = (ng + 15) & ~15;
  q.parallel_for<GateUnrotFastK<T>>(sycl::nd_range<1>(static_cast<size_t>(rows) * ng, ng), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    ei::slm_init<kFastGroups * 8>();
    const int r = static_cast<int>(it.get_group(0)), g = static_cast<int>(it.get_local_id(0));
    const ei::simd<float, 128> sgn = rot_signs();
    ei::simd<float, 256> x;
#pragma unroll
    for (int i = 0; i < 256; i += 128) {
      const ei::simd<float, 128> a = load_f<128>(attn + static_cast<size_t>(r) * cols + g * 256 + i);
      const ei::simd<float, 128> gv = load_f<128>(gate + static_cast<size_t>(r) * ld_gate + g * 256 + i);
      const ei::simd<float, 128> sg = bfr<128>(ei::inv(ei::simd<float, 128>(1.f + ei::exp<float, 128>(-gv))));
      x.template select<128, 1>(i) = bfr<128>(bfr<128>(fwht128_v(a) * kInvSqrt128 * sgn) * sg);
    }
    qat_store(x, aq + static_cast<size_t>(r) * cols + g * 256, sa + static_cast<size_t>(r) * ng, rs + static_cast<size_t>(r) * ng_pad, g, ng, ng_pad);
  });
}
// 128 rotated values -> int4 codes with one scale and minimum per 64 (quant_store_g64)
SYCL_ESIMD_FUNCTION inline void i4_store(ei::simd<float, 128> x, uint8_t *dst, uint32_t *sc) {
  ei::simd<uint8_t, 64> out;
  ei::simd<uint32_t, 2> w;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const ei::simd<float, 64> v = x.template select<64, 1>(h * 64);
    const ei::simd<float, 1> z = bfr<1>(ei::simd<float, 1>(ei::hmin<float>(v)));
    const float zf = z[0], mx = ei::hmax<float>(v);
    const float sf = bfr<1>(ei::simd<float, 1>((mx > zf ? mx - zf : 0.f) / 15.0f))[0];
    const float inv_s = sf > 0.0f ? 1.0f / sf : 0.0f;
    w[h] = (sycl::bit_cast<uint32_t>(sf) >> 16) | (sycl::bit_cast<uint32_t>(zf) & 0xffff0000u);
    ei::simd<float, 64> c = (v - zf) * inv_s;
    c = ei::rnde<float, 64>(ei::min<float, 64>(ei::max<float, 64>(c, ei::simd<float, 64>(0.f)), ei::simd<float, 64>(15.f)));
    ei::simd<uint16_t, 64> u = ei::simd<int32_t, 64>(c);
    out.template select<32, 1>(h * 32) = ei::simd<uint16_t, 32>(ei::simd<uint16_t, 32>(u.template select<32, 2>(0)) | (ei::simd<uint16_t, 32>(u.template select<32, 2>(1)) << 4));
  }
  ei::block_store<uint32_t, 16>(reinterpret_cast<uint32_t *>(dst), out.template bit_cast_view<uint32_t>().read());
  ei::block_store<uint32_t, 2>(sc, w);
}
template <class T>
void qk_prep_fast(sycl::queue &q, const T *q_in, const T *k_in, const T *v_in, bf16 *q_out, uint8_t *kcache, uint8_t *vcache, uint32_t *kscale, uint32_t *vscale, int rows,
                  int64_t pos0, const float *inv_freq, int heads, int kv_heads, float qk_scale, float eps, bool rope, int ring_pages, const int32_t *pos_word,
                  const int32_t *tree_depths, int64_t stride_q, int64_t stride_k, int64_t stride_v, int slot_id, int slot_pages, const int32_t *row_slots, const int32_t *row_pos,
                  const int32_t *row_rope_pos, const int32_t *page_table) {
  const int units = heads + 2 * kv_heads;
  q.parallel_for<QkPrepI4FastK<T>>(sycl::nd_range<1>(static_cast<size_t>(rows) * units, units), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int hi = static_cast<int>(it.get_local_id(0)), row = static_cast<int>(it.get_group(0));
    const bool is_q = hi < heads, is_v = hi >= heads + kv_heads;
    const T *src = is_q ? q_in + static_cast<int64_t>(row) * stride_q + static_cast<int64_t>(hi) * 128
                 : is_v ? v_in + static_cast<int64_t>(row) * stride_v + static_cast<int64_t>(hi - heads - kv_heads) * 128
                        : k_in + static_cast<int64_t>(row) * stride_k + static_cast<int64_t>(hi - heads) * 128;
    ei::simd<float, 128> x = load_f<128>(src);
    int64_t pos, pos_rope;
    int slot = slot_id;
    if (row_pos) {
      if (row_slots) slot = row_slots[row];
      pos = row_pos[row];
      pos_rope = row_rope_pos ? static_cast<int64_t>(row_rope_pos[row]) : pos;
    } else {
      const int64_t p_base = pos_word ? static_cast<int64_t>(pos_word[0]) : pos0;
      pos = p_base + row;
      pos_rope = tree_depths ? (p_base + static_cast<int64_t>(tree_depths[row])) : pos;
    }
    if (!is_v) {
      ei::simd<float, 64> a = x.template select<64, 1>(0), b = x.template select<64, 1>(64);
      const float ss = ei::reduce<float>(ei::simd<float, 64>(a * a + b * b), std::plus<>());
      const float inv = ei::div_ieee(ei::simd<float, 1>(1.0f), ei::sqrt_ieee(ei::simd<float, 1>(ss / 128.0f + eps)))[0] * (is_q ? qk_scale : 1.0f);
      a *= inv, b *= inv;
      if (rope) {
        ei::simd<float, 64> sn, cs;
        sincos64(ei::block_load<float, 64>(inv_freq) * static_cast<float>(static_cast<int32_t>(pos_rope)), sn, cs);
        x.template select<64, 1>(0) = a * cs - b * sn;
        x.template select<64, 1>(64) = b * cs + a * sn;
      } else {
        x.template select<64, 1>(0) = a;
        x.template select<64, 1>(64) = b;
      }
      if (!is_q) x = bfr<128>(x);
    }
    x = fwht128_v(x * rot_signs()) * kInvSqrt128;
    if (is_q) {
      ei::block_store<bf16, 128>(q_out + (static_cast<int64_t>(row) * heads + hi) * 128, ei::simd<bf16, 128>(x));
      return;
    }
    const int kh = is_v ? hi - heads - kv_heads : hi - heads;
    const int32_t pg = static_cast<int32_t>(pos >> 6), page_in_slot = ring_pages > 0 ? pg % ring_pages : pg;
    const int64_t page = (page_table && ring_pages == 0)
                             ? static_cast<int64_t>(page_table[static_cast<size_t>(slot) * static_cast<size_t>(slot_pages) + static_cast<size_t>(page_in_slot)])
                             : static_cast<int64_t>(slot) * slot_pages + page_in_slot;
    const size_t tok_idx = (static_cast<size_t>(page) * kv_heads + kh) * 64 + static_cast<size_t>(pos & 63);
    i4_store(x, (is_v ? vcache : kcache) + tok_idx * 64, (is_v ? vscale : kscale) + tok_idx * 2);
  });
}
}  // namespace
void gate_unrot_fast_f32(sycl::queue &q, const bf16 *attn, const float *gate, int rows, int cols, int ld_gate, int8_t *aq, float *sa, bf16 *rs) {
  gate_unrot_fast<float>(q, attn, gate, rows, cols, ld_gate, aq, sa, rs);
}
template <class T>
static void qk_prep_i4_t(sycl::queue &q, const T *q_in, const T *k_in, const T *v_in, bf16 *q_out, uint8_t *kcache, uint8_t *vcache,
                uint32_t *kscale, uint32_t *vscale, int rows, int64_t pos0, const float *inv_freq, int heads, int kv_heads, int head_dim,
                float qk_scale, float eps, bool rope, int ring_pages, const int32_t *pos_word, const int32_t *tree_depths,
                int ld_q, int ld_k, int ld_v,
                int slot_id, int slot_pages, const int32_t *row_slots, const int32_t *row_pos, const int32_t *row_rope_pos,
                const int32_t *page_table) {
  if (head_dim != 128) throw std::invalid_argument("qk_prep_i4: head_dim must be 128");
  constexpr int half = 64;
  const int groups = heads + kv_heads;
  const int64_t stride_q = ld_q > 0 ? ld_q : static_cast<int64_t>(heads) * 128;
  const int64_t stride_k = ld_k > 0 ? ld_k : static_cast<int64_t>(kv_heads) * 128;
  const int64_t stride_v = ld_v > 0 ? ld_v : static_cast<int64_t>(kv_heads) * 128;
  if (fast_helpers())
    return qk_prep_fast<T>(q, q_in, k_in, v_in, q_out, kcache, vcache, kscale, vscale, rows, pos0, inv_freq, heads, kv_heads, qk_scale, eps, rope, ring_pages, pos_word, tree_depths, stride_q,
                           stride_k, stride_v, slot_id, slot_pages, row_slots, row_pos, row_rope_pos, page_table);
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(128), cgh);
    cgh.parallel_for<QkPrepI4K<T>>(sycl::nd_range<1>(static_cast<size_t>(rows) * groups * half, half), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int64_t gid = static_cast<int64_t>(it.get_group(0));
      const int hi = static_cast<int>(gid % groups);
      const int row = static_cast<int>(gid / groups);
      int64_t pos, pos_rope;
      int slot;
      if (row_pos) {
        slot = row_slots ? static_cast<int>(row_slots[row]) : slot_id;
        pos = static_cast<int64_t>(row_pos[row]);
        pos_rope = row_rope_pos ? static_cast<int64_t>(row_rope_pos[row]) : pos;
      } else {
        slot = slot_id;
        const int64_t p_base = pos_word ? static_cast<int64_t>(pos_word[0]) : pos0;
        pos = p_base + row;
        pos_rope = tree_depths ? (p_base + static_cast<int64_t>(tree_depths[row])) : pos;
      }
      const int64_t page_in_slot = ring_pages > 0 ? ((pos >> 6) % ring_pages) : (pos >> 6);
      const int64_t page = (page_table && ring_pages == 0)
                               ? static_cast<int64_t>(page_table[static_cast<size_t>(slot) * static_cast<size_t>(slot_pages) + static_cast<size_t>(page_in_slot)])
                               : static_cast<int64_t>(slot) * slot_pages + page_in_slot;
      const int off = static_cast<int>(pos & 63);
      const T *src = hi < heads ? (q_in + static_cast<int64_t>(row) * stride_q + static_cast<int64_t>(hi) * 128)
                                    : (k_in + static_cast<int64_t>(row) * stride_k + static_cast<int64_t>(hi - heads) * 128);
      const float a = bf16_round(src[tid]), b = bf16_round(src[tid + half]);
      smem[tid] = a * a + b * b;
      sycl::group_barrier(it.get_group());
      for (int stride = half / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        sycl::group_barrier(it.get_group());
      }
      const float inv = 1.0f / sycl::sqrt(smem[0] / 128.0f + eps);
      sycl::group_barrier(it.get_group());

      auto fwht128 = [&]() {
        for (int h = 1; h < 128; h <<= 1) {
          const int blk = tid / h;
          const int loc = tid % h;
          const int i0 = blk * (2 * h) + loc;
          const int i1 = i0 + h;
          const float u = smem[i0], v = smem[i1];
          smem[i0] = u + v;
          smem[i1] = u - v;
          sycl::group_barrier(it.get_group());
        }
      };

      if (hi < heads) {
        bf16 *dst = q_out + (static_cast<int64_t>(row) * heads + hi) * 128;
        const float aa = a * (inv * qk_scale), bb = b * (inv * qk_scale);
        float q0, q1;
        if (rope) {
          const float f = static_cast<float>(pos_rope) * inv_freq[tid];
          const float c = sycl::cos(f), s = sycl::sin(f);
          q0 = aa * c - bb * s;
          q1 = bb * c + aa * s;
        } else {
          q0 = aa;
          q1 = bb;
        }
        smem[tid] = q0 * rot128_sign(tid);
        smem[tid + half] = q1 * rot128_sign(tid + half);
        sycl::group_barrier(it.get_group());
        fwht128();
        dst[tid] = f2b(smem[tid] * kInvSqrt128);
        dst[tid + half] = f2b(smem[tid + half] * kInvSqrt128);
      } else {
        const int kh = hi - heads;
        const size_t tok_idx = (static_cast<size_t>(page) * kv_heads + kh) * 64 + static_cast<size_t>(off);
        const int g = tid >> 5;
        const int local = tid & 31;
        const int base = tid & 32;

        auto quant_store_g64 = [&](uint8_t *dst_q, uint32_t *dst_s) {
          const float x0 = smem[tid * 2] * kInvSqrt128;
          const float x1 = smem[tid * 2 + 1] * kInvSqrt128;
          sycl::group_barrier(it.get_group());
          smem[tid] = sycl::fmin(x0, x1);
          smem[64 + tid] = sycl::fmax(x0, x1);
          sycl::group_barrier(it.get_group());
          for (int stride = 16; stride > 0; stride >>= 1) {
            if (local < stride) {
              smem[base + local] = sycl::fmin(smem[base + local], smem[base + local + stride]);
              smem[64 + base + local] = sycl::fmax(smem[64 + base + local], smem[64 + base + local + stride]);
            }
            sycl::group_barrier(it.get_group());
          }
          const float mn = smem[g * 32];
          const float mx = smem[64 + g * 32];
          const float z = bf16_round(mn);
          const float sc = bf16_round(sycl::fmax(mx - z, 0.0f) / 15.0f);
          const float inv_s = sc > 0.0f ? 1.0f / sc : 0.0f;
          if (local == 0) dst_s[g] = pack_bf16_pair(sc, z);
          const uint32_t q0 = static_cast<uint32_t>(sycl::rint(sycl::fmin(sycl::fmax((x0 - z) * inv_s, 0.0f), 15.0f)));
          const uint32_t q1 = static_cast<uint32_t>(sycl::rint(sycl::fmin(sycl::fmax((x1 - z) * inv_s, 0.0f), 15.0f)));
          dst_q[tid] = static_cast<uint8_t>(q0 | (q1 << 4));
        };

        const float aa = a * inv, bb = b * inv;
        float k0, k1;
        if (rope) {
          const float f = static_cast<float>(pos_rope) * inv_freq[tid];
          const float c = sycl::cos(f), s = sycl::sin(f);
          k0 = bf16_round(aa * c - bb * s);
          k1 = bf16_round(bb * c + aa * s);
        } else {
          k0 = bf16_round(aa);
          k1 = bf16_round(bb);
        }
        smem[tid] = k0 * rot128_sign(tid);
        smem[tid + half] = k1 * rot128_sign(tid + half);
        sycl::group_barrier(it.get_group());
        fwht128();
        quant_store_g64(kcache + tok_idx * 64, kscale + tok_idx * 2);

        sycl::group_barrier(it.get_group());
        const T *vsrc = v_in + static_cast<int64_t>(row) * stride_v + static_cast<int64_t>(kh) * 128;
        const float v0 = bf16_round(vsrc[tid]), v1 = bf16_round(vsrc[tid + half]);
        smem[tid] = v0 * rot128_sign(tid);
        smem[tid + half] = v1 * rot128_sign(tid + half);
        sycl::group_barrier(it.get_group());
        fwht128();
        quant_store_g64(vcache + tok_idx * 64, vscale + tok_idx * 2);
      }
    });
  });
}
void qk_prep_i4(sycl::queue &q, const float *q_in, const float *k_in, const float *v_in, bf16 *q_out, uint8_t *kcache, uint8_t *vcache,
                uint32_t *kscale, uint32_t *vscale, int rows, int64_t pos0, const float *inv_freq, int heads, int kv_heads, int head_dim,
                float qk_scale, float eps, bool rope, int ring_pages, const int32_t *pos_word, const int32_t *tree_depths,
                int ld_q, int ld_k, int ld_v,
                int slot_id, int slot_pages, const int32_t *row_slots, const int32_t *row_pos, const int32_t *row_rope_pos,
                const int32_t *page_table) { qk_prep_i4_t(q, q_in, k_in, v_in, q_out, kcache, vcache, kscale, vscale, rows, pos0, inv_freq, heads, kv_heads, head_dim, qk_scale, eps, rope, ring_pages, pos_word, tree_depths, ld_q, ld_k, ld_v, slot_id, slot_pages, row_slots, row_pos, row_rope_pos, page_table); }
void qk_prep_i4(sycl::queue &q, const bf16 *q_in, const bf16 *k_in, const bf16 *v_in, bf16 *q_out, uint8_t *kcache, uint8_t *vcache,
                uint32_t *kscale, uint32_t *vscale, int rows, int64_t pos0, const float *inv_freq, int heads, int kv_heads, int head_dim,
                float qk_scale, float eps, bool rope, int ring_pages, const int32_t *pos_word, const int32_t *tree_depths,
                int ld_q, int ld_k, int ld_v,
                int slot_id, int slot_pages, const int32_t *row_slots, const int32_t *row_pos, const int32_t *row_rope_pos,
                const int32_t *page_table) { qk_prep_i4_t(q, q_in, k_in, v_in, q_out, kcache, vcache, kscale, vscale, rows, pos0, inv_freq, heads, kv_heads, head_dim, qk_scale, eps, rope, ring_pages, pos_word, tree_depths, ld_q, ld_k, ld_v, slot_id, slot_pages, row_slots, row_pos, row_rope_pos, page_table); }

// ---- argmax rows (per-row pick of the head's fp32 logits) ----------------------------------------------------------
namespace {
class ArgmaxRowsK;
}
void argmax_rows(sycl::queue &q, const float *logits, int rows, int n, int32_t *out) {
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> bv(sycl::range<1>(256), cgh);
    sycl::local_accessor<int32_t, 1> bi(sycl::range<1>(256), cgh);
    cgh.parallel_for<ArgmaxRowsK>(sycl::nd_range<1>(static_cast<size_t>(rows) * 256, 256), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const float *r = logits + static_cast<size_t>(row) * n;
      float best = -3.4e38f;
      int32_t bidx = 0;
      for (int j = tid; j < n; j += 256) {
        const float v = r[j];
        if (v > best || (v == best && j < bidx)) best = v, bidx = j;
      }
      bv[tid] = best;
      bi[tid] = bidx;
      sycl::group_barrier(it.get_group());
      for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
          const float ov = bv[tid + stride];
          const int32_t oi = bi[tid + stride];
          if (ov > bv[tid] || (ov == bv[tid] && oi < bi[tid])) bv[tid] = ov, bi[tid] = oi;
        }
        sycl::group_barrier(it.get_group());
      }
      if (tid == 0) out[row] = bi[0];
    });
  });
}

namespace {
class ArgmaxValRowsK;
}
void argmax_val_rows(sycl::queue &q, const float *logits, int rows, int n, int32_t *out_idx, float *out_val) {
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> bv(sycl::range<1>(256), cgh);
    sycl::local_accessor<int32_t, 1> bi(sycl::range<1>(256), cgh);
    cgh.parallel_for<ArgmaxValRowsK>(sycl::nd_range<1>(static_cast<size_t>(rows) * 256, 256), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const float *r = logits + static_cast<size_t>(row) * n;
      float best = -3.4e38f;
      int32_t bidx = 0;
      for (int j = tid; j < n; j += 256) {
        const float v = r[j];
        if (v > best || (v == best && j < bidx)) best = v, bidx = j;
      }
      bv[tid] = best;
      bi[tid] = bidx;
      sycl::group_barrier(it.get_group());
      for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
          const float ov = bv[tid + stride];
          const int32_t oi = bi[tid + stride];
          if (ov > bv[tid] || (ov == bv[tid] && oi < bi[tid])) bv[tid] = ov, bi[tid] = oi;
        }
        sycl::group_barrier(it.get_group());
      }
      if (tid == 0) out_idx[row] = bi[0], out_val[row] = bv[0];
    });
  });
}

namespace {
class KvCompactBf16K;
class KvCompactI8K;
class KvCompactI4K;
}
void kv_compact_bf16(sycl::queue &q, bf16 *kcache, bf16 *vcache, int kv_heads, int head_dim, int ring_pages,
                     int64_t pos0, const int32_t *path_d, int keep, int slot_id, int slot_pages,
                     const int32_t *page_table) {
  if (keep <= 1) return;
  const int64_t page_base = static_cast<int64_t>(slot_id) * slot_pages;
  q.parallel_for<KvCompactBf16K>(sycl::nd_range<1>(static_cast<size_t>(kv_heads) * head_dim, head_dim), [=](sycl::nd_item<1> it) {
    const int kh = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_id(0));
    for (int r = 0; r < keep; ++r) {
      const int src_r = path_d[r];
      if (src_r != r) {
        const int64_t sp = pos0 + src_r, dp = pos0 + r;
        const int64_t spg = page_table && ring_pages == 0 ? static_cast<int64_t>(page_table[static_cast<size_t>(slot_id) * static_cast<size_t>(slot_pages) + static_cast<size_t>(sp >> 6)]) : page_base + (ring_pages > 0 ? ((sp >> 6) % ring_pages) : (sp >> 6));
        const int64_t dpg = page_table && ring_pages == 0 ? static_cast<int64_t>(page_table[static_cast<size_t>(slot_id) * static_cast<size_t>(slot_pages) + static_cast<size_t>(dp >> 6)]) : page_base + (ring_pages > 0 ? ((dp >> 6) % ring_pages) : (dp >> 6));
        const size_t sb = ((static_cast<size_t>(spg) * kv_heads + kh) * 64 + static_cast<size_t>(sp & 63)) * head_dim + tid;
        const size_t db = ((static_cast<size_t>(dpg) * kv_heads + kh) * 64 + static_cast<size_t>(dp & 63)) * head_dim + tid;
        kcache[db] = kcache[sb];
        vcache[db] = vcache[sb];
      }
      sycl::group_barrier(it.get_group());
    }
  });
}
void kv_compact_i8(sycl::queue &q, int8_t *kcache, int8_t *vcache, float *kscale, float *vscale,
                   int kv_heads, int head_dim, int ring_pages, int64_t pos0, const int32_t *path_d, int keep,
                   int slot_id, int slot_pages, const int32_t *page_table) {
  if (keep <= 1) return;
  const int64_t page_base = static_cast<int64_t>(slot_id) * slot_pages;
  q.parallel_for<KvCompactI8K>(sycl::nd_range<1>(static_cast<size_t>(kv_heads) * head_dim, head_dim), [=](sycl::nd_item<1> it) {
    const int kh = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_id(0));
    for (int r = 0; r < keep; ++r) {
      const int src_r = path_d[r];
      if (src_r != r) {
        const int64_t sp = pos0 + src_r, dp = pos0 + r;
        const int64_t spg = page_table && ring_pages == 0 ? static_cast<int64_t>(page_table[static_cast<size_t>(slot_id) * static_cast<size_t>(slot_pages) + static_cast<size_t>(sp >> 6)]) : page_base + (ring_pages > 0 ? ((sp >> 6) % ring_pages) : (sp >> 6));
        const int64_t dpg = page_table && ring_pages == 0 ? static_cast<int64_t>(page_table[static_cast<size_t>(slot_id) * static_cast<size_t>(slot_pages) + static_cast<size_t>(dp >> 6)]) : page_base + (ring_pages > 0 ? ((dp >> 6) % ring_pages) : (dp >> 6));
        const size_t ss = (static_cast<size_t>(spg) * kv_heads + kh) * 64 + static_cast<size_t>(sp & 63);
        const size_t ds = (static_cast<size_t>(dpg) * kv_heads + kh) * 64 + static_cast<size_t>(dp & 63);
        kcache[ds * head_dim + tid] = kcache[ss * head_dim + tid];
        vcache[ds * head_dim + tid] = vcache[ss * head_dim + tid];
        if (tid == 0) kscale[ds] = kscale[ss], vscale[ds] = vscale[ss];
      }
      sycl::group_barrier(it.get_group());
    }
  });
}
void kv_compact_i4(sycl::queue &q, uint8_t *kcache, uint8_t *vcache, uint32_t *kscale, uint32_t *vscale,
                   int kv_heads, int head_dim, int ring_pages, int64_t pos0, const int32_t *path_d, int keep,
                   int slot_id, int slot_pages, const int32_t *page_table) {
  if (head_dim != 128) throw std::invalid_argument("kv_compact_i4: head_dim must be 128");
  if (keep <= 1) return;
  const int64_t page_base = static_cast<int64_t>(slot_id) * slot_pages;
  q.parallel_for<KvCompactI4K>(sycl::nd_range<1>(static_cast<size_t>(kv_heads) * 64, 64), [=](sycl::nd_item<1> it) {
    const int kh = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_id(0));
    for (int r = 0; r < keep; ++r) {
      const int src_r = path_d[r];
      if (src_r != r) {
        const int64_t sp = pos0 + src_r, dp = pos0 + r;
        const int64_t spg = page_table && ring_pages == 0 ? static_cast<int64_t>(page_table[static_cast<size_t>(slot_id) * static_cast<size_t>(slot_pages) + static_cast<size_t>(sp >> 6)]) : page_base + (ring_pages > 0 ? ((sp >> 6) % ring_pages) : (sp >> 6));
        const int64_t dpg = page_table && ring_pages == 0 ? static_cast<int64_t>(page_table[static_cast<size_t>(slot_id) * static_cast<size_t>(slot_pages) + static_cast<size_t>(dp >> 6)]) : page_base + (ring_pages > 0 ? ((dp >> 6) % ring_pages) : (dp >> 6));
        const size_t ss = (static_cast<size_t>(spg) * kv_heads + kh) * 64 + static_cast<size_t>(sp & 63);
        const size_t ds = (static_cast<size_t>(dpg) * kv_heads + kh) * 64 + static_cast<size_t>(dp & 63);
        kcache[ds * 64 + tid] = kcache[ss * 64 + tid];
        vcache[ds * 64 + tid] = vcache[ss * 64 + tid];
        if (tid < 2) {
          kscale[ds * 2 + tid] = kscale[ss * 2 + tid];
          vscale[ds * 2 + tid] = vscale[ss * 2 + tid];
        }
      }
      sycl::group_barrier(it.get_group());
    }
  });
}

template <int kBytes, int kScales> class KvCompactLayersK;
// kBytes: a row's K (or V) codes per kv head; kScales: its 32-bit scales
template <int kBytes, int kScales>
static void kv_compact_layers(sycl::queue &q, const KvCompactLayer *tab, int layers, int kv_heads, int64_t pos0, const int32_t *path_d, int keep, int slot_id) {
  if (keep <= 1 || layers < 1) return;
  q.parallel_for<KvCompactLayersK<kBytes, kScales>>(sycl::nd_range<1>(static_cast<size_t>(layers) * kv_heads * kBytes, kBytes), [=](sycl::nd_item<1> it) {
    const int gi = static_cast<int>(it.get_group(0)), kh = gi % kv_heads;
    const int tid = static_cast<int>(it.get_local_id(0));
    const KvCompactLayer t = tab[gi / kv_heads];
    const int64_t page_base = static_cast<int64_t>(slot_id) * t.slot_pages;
    for (int r = 0; r < keep; ++r) {
      const int src_r = path_d[r];
      if (src_r != r) {
        const int64_t sp = pos0 + src_r, dp = pos0 + r;
        const int64_t spg = t.page_table && t.ring_pages == 0 ? static_cast<int64_t>(t.page_table[static_cast<size_t>(slot_id) * static_cast<size_t>(t.slot_pages) + static_cast<size_t>(sp >> 6)]) : page_base + (t.ring_pages > 0 ? ((sp >> 6) % t.ring_pages) : (sp >> 6));
        const int64_t dpg = t.page_table && t.ring_pages == 0 ? static_cast<int64_t>(t.page_table[static_cast<size_t>(slot_id) * static_cast<size_t>(t.slot_pages) + static_cast<size_t>(dp >> 6)]) : page_base + (t.ring_pages > 0 ? ((dp >> 6) % t.ring_pages) : (dp >> 6));
        const size_t ss = (static_cast<size_t>(spg) * kv_heads + kh) * 64 + static_cast<size_t>(sp & 63);
        const size_t ds = (static_cast<size_t>(dpg) * kv_heads + kh) * 64 + static_cast<size_t>(dp & 63);
        t.k[ds * kBytes + tid] = t.k[ss * kBytes + tid];
        t.v[ds * kBytes + tid] = t.v[ss * kBytes + tid];
        if (tid < kScales) {
          t.ks[ds * kScales + tid] = t.ks[ss * kScales + tid];
          t.vs[ds * kScales + tid] = t.vs[ss * kScales + tid];
        }
      }
      sycl::group_barrier(it.get_group());
    }
  });
}
void kv_compact_i4_layers(sycl::queue &q, const KvCompactLayer *tab, int layers, int kv_heads, int64_t pos0, const int32_t *path_d, int keep, int slot_id) {
  kv_compact_layers<64, 2>(q, tab, layers, kv_heads, pos0, path_d, keep, slot_id);
}
void kv_compact_i8_layers(sycl::queue &q, const KvCompactLayer *tab, int layers, int kv_heads, int64_t pos0, const int32_t *path_d, int keep, int slot_id) {
  kv_compact_layers<128, 1>(q, tab, layers, kv_heads, pos0, path_d, keep, slot_id);
}

// ---- gated output (the gqa merge's rounding points) -----------------------------------------------------------------
namespace {
class GateApplyK;
class GateApplyUnrot128StridedK;
template <class T> class GateApplyUnrot128StridedQatPrequantK;
}
void gate_apply(sycl::queue &q, bf16 *attn, const float *gate, int n) {
  q.parallel_for<GateApplyK>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const float a = b2f(attn[i]);
    const float g = bf16_round(gate[i]);
    const float sg = bf16_round(sigmoidf(g));
    attn[i] = f2b(bf16_round(a * sg));
  });
}

void gate_apply_strided(sycl::queue &q, bf16 *attn, const float *gate, int rows, int cols, int ld_gate) {
  const int64_t total = static_cast<int64_t>(rows) * cols;
  q.parallel_for<GateApplyStridedK>(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const int64_t r = i / cols, j = i - r * cols;
    const float a = b2f(attn[i]);
    const float g = bf16_round(gate[r * ld_gate + j]);
    const float sg = bf16_round(sigmoidf(g));
    attn[i] = f2b(bf16_round(a * sg));
  });
}

template <class T>
static void gate_apply_strided_qat_prequant_t(sycl::queue &q, const bf16 *attn, const T *gate, int rows, int cols, int ld_gate,
                                     int8_t *aq, float *sa, bf16 *rs_bf16) {
  if (rows < 1 || cols < 256 || (cols % 256) != 0 || ld_gate < cols)
    throw std::invalid_argument("gate_apply_strided_qat_prequant: invalid dims");
  const int ng = cols / 256;
  const int ng_pad = (ng + 15) & ~15;
  constexpr int kWg = 64;
  q.parallel_for<GateApplyStridedQatPrequantK<T>>(sycl::nd_range<1>(static_cast<size_t>(rows) * ng * kWg, kWg), [=](sycl::nd_item<1> it) {
    const size_t grp = it.get_group(0);
    const int lid = static_cast<int>(it.get_local_id(0));
    const int r = static_cast<int>(grp / ng);
    const int g = static_cast<int>(grp % ng);
    const int col0 = g * 256 + lid * 4;
    bf16 atmp[4];
    T gtmp[4];
    std::memcpy(atmp, attn + static_cast<size_t>(r) * cols + col0, sizeof(atmp));
    std::memcpy(gtmp, gate + static_cast<size_t>(r) * ld_gate + col0, sizeof(gtmp));
    float v[4];
    float lamax = 0.0f, lsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float a = b2f(atmp[i]);
      const float gv = bf16_round(static_cast<float>(gtmp[i]));
      const float sg = bf16_round(sigmoidf(gv));
      const float x = b2f(f2b(bf16_round(a * sg)));
      v[i] = x;
      const float ax = sycl::fabs(x);
      if (ax > lamax) lamax = ax;
      lsum += x;
    }
    const float amax = sycl::reduce_over_group(it.get_group(), lamax, sycl::maximum<float>());
    const float rsum = sycl::reduce_over_group(it.get_group(), lsum, sycl::plus<float>());
    const float s = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    if (lid == 0) {
      sa[grp] = s;
      const size_t row_off = static_cast<size_t>(r) * ng_pad;
      rs_bf16[row_off + g] = f2b(rsum);
      if (g == 0) {
        for (int gp = ng; gp < ng_pad; ++gp) rs_bf16[row_off + gp] = f2b(0.0f);
      }
    }
    int8_t *dst = aq + static_cast<size_t>(r) * cols + col0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float qv = sycl::rint(v[i] * inv);
      if (qv > 127.0f) qv = 127.0f;
      if (qv < -127.0f) qv = -127.0f;
      dst[i] = static_cast<int8_t>(static_cast<int>(qv));
    }
  });
}
void gate_apply_strided_qat_prequant(sycl::queue &q, const bf16 *attn, const float *gate, int rows, int cols, int ld_gate,
                                     int8_t *aq, float *sa, bf16 *rs_bf16) { gate_apply_strided_qat_prequant_t(q, attn, gate, rows, cols, ld_gate, aq, sa, rs_bf16); }
void gate_apply_strided_qat_prequant(sycl::queue &q, const bf16 *attn, const bf16 *gate, int rows, int cols, int ld_gate,
                                     int8_t *aq, float *sa, bf16 *rs_bf16) { gate_apply_strided_qat_prequant_t(q, attn, gate, rows, cols, ld_gate, aq, sa, rs_bf16); }

void gate_apply_unrot128_strided(sycl::queue &q, bf16 *attn, const float *gate, int rows, int cols, int ld_gate) {
  if (rows <= 0) return;
  if (cols < 128 || (cols % 128) != 0 || ld_gate < cols)
    throw std::invalid_argument("gate_apply_unrot128_strided: invalid dims");
  const int heads_per_row = cols / 128;
  constexpr int half = 64;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(128), cgh);
    cgh.parallel_for<GateApplyUnrot128StridedK>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * heads_per_row * half, half), [=](sycl::nd_item<1> it) {
          const int tid = static_cast<int>(it.get_local_id(0));
          const size_t gid = it.get_group(0);
          const size_t r = gid / static_cast<size_t>(heads_per_row);
          const size_t h_idx = gid % static_cast<size_t>(heads_per_row);
          const size_t abase = r * static_cast<size_t>(cols) + h_idx * 128;
          const size_t gbase = r * static_cast<size_t>(ld_gate) + h_idx * 128;
          smem[tid] = b2f(attn[abase + tid]);
          smem[tid + half] = b2f(attn[abase + tid + half]);
          sycl::group_barrier(it.get_group());
          for (int h = 1; h < 128; h <<= 1) {
            const int blk = tid / h;
            const int loc = tid % h;
            const int i0 = blk * (2 * h) + loc;
            const int i1 = i0 + h;
            const float u = smem[i0], v = smem[i1];
            smem[i0] = u + v;
            smem[i1] = u - v;
            sycl::group_barrier(it.get_group());
          }
          const float a0 = bf16_round(smem[tid] * kInvSqrt128 * rot128_sign(tid));
          const float a1 = bf16_round(smem[tid + half] * kInvSqrt128 * rot128_sign(tid + half));
          const float g0 = bf16_round(gate[gbase + tid]);
          const float g1 = bf16_round(gate[gbase + tid + half]);
          const float s0 = bf16_round(sigmoidf(g0));
          const float s1 = bf16_round(sigmoidf(g1));
          attn[abase + tid] = f2b(bf16_round(a0 * s0));
          attn[abase + tid + half] = f2b(bf16_round(a1 * s1));
        });
  });
}

template <class T>
static void gate_apply_unrot128_strided_qat_prequant_t(sycl::queue &q, const bf16 *attn, const T *gate, int rows, int cols, int ld_gate,
                                              int8_t *aq, float *sa, bf16 *rs_bf16) {
  if (rows < 1 || cols < 256 || (cols % 256) != 0 || ld_gate < cols)
    throw std::invalid_argument("gate_apply_unrot128_strided_qat_prequant: invalid dims");
  if (fast_helpers() && cols / 256 <= kFastGroups) return gate_unrot_fast<T>(q, attn, gate, rows, cols, ld_gate, aq, sa, rs_bf16);
  const int ng = cols / 256;
  const int ng_pad = (ng + 15) & ~15;
  constexpr int kWg = 128;  // 2 x 64-thread halves, one per 128-dim head in the 256-elem QAT group
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(256), cgh);
    cgh.parallel_for<GateApplyUnrot128StridedQatPrequantK<T>>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * ng * kWg, kWg), [=](sycl::nd_item<1> it) {
          const size_t grp = it.get_group(0);
          const int lid = static_cast<int>(it.get_local_id(0));
          const int r = static_cast<int>(grp / ng);
          const int g = static_cast<int>(grp % ng);
          const int h_local = lid >> 6;  // 0 or 1
          const int tid = lid & 63;      // 0..63
          const int smem_base = h_local * 128;
          const int col_h = g * 256 + smem_base;
          const size_t abase = static_cast<size_t>(r) * cols + col_h;
          const size_t gbase = static_cast<size_t>(r) * ld_gate + col_h;
          smem[smem_base + tid] = b2f(attn[abase + tid]);
          smem[smem_base + tid + 64] = b2f(attn[abase + tid + 64]);
          sycl::group_barrier(it.get_group());
          for (int h = 1; h < 128; h <<= 1) {
            const int blk = tid / h;
            const int loc = tid % h;
            const int i0 = smem_base + blk * (2 * h) + loc;
            const int i1 = i0 + h;
            const float u = smem[i0], v = smem[i1];
            smem[i0] = u + v;
            smem[i1] = u - v;
            sycl::group_barrier(it.get_group());
          }
          const float a0 = bf16_round(smem[smem_base + tid] * kInvSqrt128 * rot128_sign(tid));
          const float a1 = bf16_round(smem[smem_base + tid + 64] * kInvSqrt128 * rot128_sign(tid + 64));
          const float gv0 = bf16_round(gate[gbase + tid]);
          const float gv1 = bf16_round(gate[gbase + tid + 64]);
          const float x0 = b2f(f2b(bf16_round(a0 * bf16_round(sigmoidf(gv0)))));
          const float x1 = b2f(f2b(bf16_round(a1 * bf16_round(sigmoidf(gv1)))));
          const float amax = sycl::reduce_over_group(it.get_group(), sycl::fmax(sycl::fabs(x0), sycl::fabs(x1)), sycl::maximum<float>());
          const float rsum = sycl::reduce_over_group(it.get_group(), x0 + x1, sycl::plus<float>());
          const float s = amax > 0.0f ? (amax / 127.0f) : 0.0f;
          const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
          if (lid == 0) {
            sa[grp] = s;
            const size_t row_off = static_cast<size_t>(r) * ng_pad;
            rs_bf16[row_off + g] = f2b(rsum);
            if (g == 0) {
              for (int gp = ng; gp < ng_pad; ++gp) rs_bf16[row_off + gp] = f2b(0.0f);
            }
          }
          auto quant_i8 = [&](float x) -> int8_t {
            float qv = sycl::rint(x * inv);
            if (qv > 127.0f) qv = 127.0f;
            if (qv < -127.0f) qv = -127.0f;
            return static_cast<int8_t>(static_cast<int>(qv));
          };
          int8_t *dst = aq + static_cast<size_t>(r) * cols + col_h;
          dst[tid] = quant_i8(x0);
          dst[tid + 64] = quant_i8(x1);
        });
  });
}
void gate_apply_unrot128_strided_qat_prequant(sycl::queue &q, const bf16 *attn, const float *gate, int rows, int cols, int ld_gate,
                                              int8_t *aq, float *sa, bf16 *rs_bf16) { gate_apply_unrot128_strided_qat_prequant_t(q, attn, gate, rows, cols, ld_gate, aq, sa, rs_bf16); }
void gate_apply_unrot128_strided_qat_prequant(sycl::queue &q, const bf16 *attn, const bf16 *gate, int rows, int cols, int ld_gate,
                                              int8_t *aq, float *sa, bf16 *rs_bf16) { gate_apply_unrot128_strided_qat_prequant_t(q, attn, gate, rows, cols, ld_gate, aq, sa, rs_bf16); }

// ---- SwiGLU + softcap ---------------------------------------------------------------------------------------------
namespace {
class SwiGluK;
class SoftcapK;
class CastBf16F32K;
}
// dst[i] = float(src[i]): the two-card sum's bf16 output back to fp32 for post_norm_add (TP2).
void bf16_to_f32(sycl::queue &q, const bf16 *src, float *dst, size_t n) {
  q.parallel_for<CastBf16F32K>(sycl::range<1>(static_cast<size_t>((n + 255) / 256 * 256)), [=](sycl::id<1> id) {
    const size_t i = id[0];
    if (i < n) dst[i] = static_cast<float>(src[i]);
  });
}
void swiglu(sycl::queue &q, const float *gu, int inter, int rows, bf16 *h) {
  const int64_t total = static_cast<int64_t>(inter) * rows;
  q.parallel_for<SwiGluK>(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const int64_t r = i / inter, j = i - r * inter;
    const float g = bf16_round(gu[r * 2 * inter + j]);
    const float u = bf16_round(gu[r * 2 * inter + inter + j]);
    h[i] = f2b(bf16_round(g * sigmoidf(g)) * u);
  });
}

template <class T>
static void swiglu_qat_prequant_t(sycl::queue &q, const T *gu, int inter, int rows, int8_t *aq, float *sa, bf16 *rs_bf16) {
  if (rows < 1 || inter < 256 || (inter % 256) != 0)
    throw std::invalid_argument("swiglu_qat_prequant: invalid dims");
  if (fast_helpers() && inter / 256 <= kFastGroups) return swiglu_fast<T>(q, gu, inter, rows, aq, sa, rs_bf16);
  const int ng = inter / 256;
  const int ng_pad = (ng + 15) & ~15;
  constexpr int kWg = 64;
  q.parallel_for<SwiGluQatPrequantK<T>>(sycl::nd_range<1>(static_cast<size_t>(rows) * ng * kWg, kWg), [=](sycl::nd_item<1> it) {
    const size_t grp = it.get_group(0);
    const int lid = static_cast<int>(it.get_local_id(0));
    const int r = static_cast<int>(grp / ng);
    const int g = static_cast<int>(grp % ng);
    const int col0 = g * 256 + lid * 4;
    const size_t row_off2 = static_cast<size_t>(r) * (static_cast<size_t>(2) * inter);
    T gtmp[4], utmp[4];
    std::memcpy(gtmp, gu + row_off2 + col0, sizeof(gtmp));
    std::memcpy(utmp, gu + row_off2 + inter + col0, sizeof(utmp));
    float v[4];
    float lamax = 0.0f, lsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float gv = bf16_round(gtmp[i]);
      const float uv = bf16_round(utmp[i]);
      const float x = b2f(f2b(bf16_round(gv * sigmoidf(gv)) * uv));
      v[i] = x;
      const float ax = sycl::fabs(x);
      if (ax > lamax) lamax = ax;
      lsum += x;
    }
    const float amax = sycl::reduce_over_group(it.get_group(), lamax, sycl::maximum<float>());
    const float rsum = sycl::reduce_over_group(it.get_group(), lsum, sycl::plus<float>());
    const float s = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    if (lid == 0) {
      sa[grp] = s;
      const size_t row_off = static_cast<size_t>(r) * ng_pad;
      rs_bf16[row_off + g] = f2b(rsum);
      if (g == 0) {
        for (int gp = ng; gp < ng_pad; ++gp) rs_bf16[row_off + gp] = f2b(0.0f);
      }
    }
    int8_t *dst = aq + static_cast<size_t>(r) * inter + col0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float qv = sycl::rint(v[i] * inv);
      if (qv > 127.0f) qv = 127.0f;
      if (qv < -127.0f) qv = -127.0f;
      dst[i] = static_cast<int8_t>(static_cast<int>(qv));
    }
  });
}
void swiglu_qat_prequant(sycl::queue &q, const float *gu, int inter, int rows, int8_t *aq, float *sa, bf16 *rs_bf16) { swiglu_qat_prequant_t(q, gu, inter, rows, aq, sa, rs_bf16); }
void swiglu_qat_prequant(sycl::queue &q, const bf16 *gu, int inter, int rows, int8_t *aq, float *sa, bf16 *rs_bf16) { swiglu_qat_prequant_t(q, gu, inter, rows, aq, sa, rs_bf16); }

void swiglu_qat_prequant_corr(sycl::queue &q, const float *gu, int inter, int rows, const bf16 *rs_in, int ng_in_pad, const bf16 *corr,
                              int8_t *aq, float *sa, bf16 *rs_bf16) {
  if (rows < 1 || inter < 256 || (inter % 256) != 0 || ng_in_pad < 1 || ng_in_pad > 128)
    throw std::invalid_argument("swiglu_qat_prequant_corr: invalid dims");
  const int ng = inter / 256;
  const int ng_pad = (ng + 15) & ~15;
  const size_t ldc = static_cast<size_t>(2) * inter;
  constexpr int kWg = 64;
  q.parallel_for<SwiGluQatPrequantCorrK>(sycl::nd_range<1>(static_cast<size_t>(rows) * ng * kWg, kWg), [=](sycl::nd_item<1> it) {
    const size_t grp = it.get_group(0);
    const int lid = static_cast<int>(it.get_local_id(0));
    const int r = static_cast<int>(grp / ng);
    const int g = static_cast<int>(grp % ng);
    const int col0 = g * 256 + lid * 4;
    const size_t row_off2 = static_cast<size_t>(r) * ldc;
    float gtmp[4], utmp[4];
    std::memcpy(gtmp, gu + row_off2 + col0, sizeof(gtmp));
    std::memcpy(utmp, gu + row_off2 + inter + col0, sizeof(utmp));
    float cg[4] = {0.f, 0.f, 0.f, 0.f}, cu[4] = {0.f, 0.f, 0.f, 0.f};
    const bf16 *rr = rs_in + static_cast<size_t>(r) * ng_in_pad;
    for (int i = 0; i < ng_in_pad; ++i) {
      const float x = b2f(rr[i]);
      const bf16 *cr = corr + static_cast<size_t>(i) * ldc + col0;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        cg[e] = sycl::fma(x, b2f(cr[e]), cg[e]);
        cu[e] = sycl::fma(x, b2f(cr[inter + e]), cu[e]);
      }
    }
    float v[4];
    float lamax = 0.0f, lsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float gv = bf16_round(gtmp[i] + cg[i]);
      const float uv = bf16_round(utmp[i] + cu[i]);
      const float x = b2f(f2b(bf16_round(gv * sigmoidf(gv)) * uv));
      v[i] = x;
      const float ax = sycl::fabs(x);
      if (ax > lamax) lamax = ax;
      lsum += x;
    }
    const float amax = sycl::reduce_over_group(it.get_group(), lamax, sycl::maximum<float>());
    const float rsum = sycl::reduce_over_group(it.get_group(), lsum, sycl::plus<float>());
    const float s = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    if (lid == 0) {
      sa[grp] = s;
      const size_t row_off = static_cast<size_t>(r) * ng_pad;
      rs_bf16[row_off + g] = f2b(rsum);
      if (g == 0) {
        for (int gp = ng; gp < ng_pad; ++gp) rs_bf16[row_off + gp] = f2b(0.0f);
      }
    }
    int8_t *dst = aq + static_cast<size_t>(r) * inter + col0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float qv = sycl::rint(v[i] * inv);
      if (qv > 127.0f) qv = 127.0f;
      if (qv < -127.0f) qv = -127.0f;
      dst[i] = static_cast<int8_t>(static_cast<int>(qv));
    }
  });
}

void softcap(sycl::queue &q, float *logits, int n, float mult, float cap) {
  q.parallel_for<SoftcapK>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    logits[i] = sycl::tanh((logits[i] * mult) / cap) * cap;
  });
}

namespace {
class SoftcapArgmaxVecK;
class SoftcapArgmaxScalarK;
}
void softcap_argmax_rows(sycl::queue &q, float *logits, int rows, int n, float mult, float cap, int32_t *out_idx, float *out_val) {
  if (rows <= 0 || n <= 0) return;
  constexpr int kWg = 512;
  const float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
  const float neg_inf = -std::numeric_limits<float>::infinity();
  auto better = [](float ov, int32_t oi, float cur_v, int32_t cur_i, int n_lim) {
    if (oi >= n_lim) return false;
    if (cur_i >= n_lim) return true;
    const bool o_nan = (ov != ov), c_nan = (cur_v != cur_v);
    if (o_nan != c_nan) return o_nan;  // propagate NaN deterministically (lowest index on NaN tie)
    if (o_nan && c_nan) return oi < cur_i;
    return (ov > cur_v) || (ov == cur_v && oi < cur_i);
  };
  if ((n & 3) == 0) {
    const int n4 = n >> 2;
    q.submit([&](sycl::handler &cgh) {
      sycl::local_accessor<float, 1> bv(sycl::range<1>(kWg), cgh);
      sycl::local_accessor<int32_t, 1> bi(sycl::range<1>(kWg), cgh);
      cgh.parallel_for<SoftcapArgmaxVecK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
        const int tid = static_cast<int>(it.get_local_id(0));
        const int row = static_cast<int>(it.get_group(0));
        float *r = logits + static_cast<size_t>(row) * n;
        float best = neg_inf;
        int32_t bidx = n;
        for (int j4 = tid; j4 < n4; j4 += kWg) {
          const int j = j4 << 2;
          float tmp[4];
          std::memcpy(tmp, r + j, sizeof(tmp));
          if (cap > 0.0f) {
            tmp[0] = sycl::tanh((tmp[0] * mult) * inv_cap) * cap;
            tmp[1] = sycl::tanh((tmp[1] * mult) * inv_cap) * cap;
            tmp[2] = sycl::tanh((tmp[2] * mult) * inv_cap) * cap;
            tmp[3] = sycl::tanh((tmp[3] * mult) * inv_cap) * cap;
            std::memcpy(r + j, tmp, sizeof(tmp));
          }
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float v = tmp[k];
            const int32_t idx = j + k;
            if (better(v, idx, best, bidx, n)) best = v, bidx = idx;
          }
        }
        bv[tid] = best;
        bi[tid] = bidx;
        sycl::group_barrier(it.get_group());
        for (int stride = kWg >> 1; stride > 0; stride >>= 1) {
          if (tid < stride) {
            if (better(bv[tid + stride], bi[tid + stride], bv[tid], bi[tid], n)) {
              bv[tid] = bv[tid + stride];
              bi[tid] = bi[tid + stride];
            }
          }
          sycl::group_barrier(it.get_group());
        }
        if (tid == 0) {
          out_idx[row] = (bi[0] < n) ? bi[0] : 0;
          if (out_val) out_val[row] = (bi[0] < n) ? bv[0] : r[0];
        }
      });
    });
    return;
  }
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> bv(sycl::range<1>(kWg), cgh);
    sycl::local_accessor<int32_t, 1> bi(sycl::range<1>(kWg), cgh);
    cgh.parallel_for<SoftcapArgmaxScalarK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      float *r = logits + static_cast<size_t>(row) * n;
      float best = neg_inf;
      int32_t bidx = n;
      for (int j = tid; j < n; j += kWg) {
        float v = r[j];
        if (cap > 0.0f) {
          v = sycl::tanh((v * mult) * inv_cap) * cap;
          r[j] = v;
        }
        if (better(v, j, best, bidx, n)) best = v, bidx = j;
      }
      bv[tid] = best;
      bi[tid] = bidx;
      sycl::group_barrier(it.get_group());
      for (int stride = kWg >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
          if (better(bv[tid + stride], bi[tid + stride], bv[tid], bi[tid], n)) {
            bv[tid] = bv[tid + stride];
            bi[tid] = bi[tid + stride];
          }
        }
        sycl::group_barrier(it.get_group());
      }
      if (tid == 0) {
        out_idx[row] = (bi[0] < n) ? bi[0] : 0;
        if (out_val) out_val[row] = (bi[0] < n) ? bv[0] : r[0];
      }
    });
  });
}

}  // namespace xenithium::arch::muse::gpu
