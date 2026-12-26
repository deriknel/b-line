// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/arch/hy41/hy41_moe_esimd.hpp"
#include "../nemochonk/iq_grids.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace xenithium::arch::hy41 {

namespace esimd = sycl::ext::intel::esimd;

namespace {


inline bool moe_env_flag_on(const char *name, bool def_val) {
  const char *v = std::getenv(name);
  if (!v || !*v) return def_val;
  return std::atoi(v) != 0;
}

inline bool hy41_moe_stream_l2(const sycl::queue &q) {
  static const bool env_on = moe_env_flag_on("XEN_HY41_ST_UC", true);
  return env_on && !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
}

template <typename Fn>
decltype(auto) hy41_moe_dispatch_stream(const sycl::queue &q, Fn &&fn) {
  if (hy41_moe_stream_l2(q)) return fn(std::true_type{});
  return fn(std::false_type{});
}

template <typename T, int N, bool StreamL2 = true>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> iq_stream_load(const T *ptr) {
  if constexpr (StreamL2) {
    return esimd::block_load<T, N>(ptr, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                                          esimd::cache_hint_L2<esimd::cache_hint::uncached>});
  } else {
    return esimd::block_load<T, N>(ptr);
  }
}

inline float host_bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t host_f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline uint16_t read_u16_le(const uint8_t *p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t *p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

SYCL_ESIMD_FUNCTION inline float esimd_hsum16(esimd::simd<float, 16> v) {
  esimd::simd<float, 8> a = v.select<8, 1>(0) + v.select<8, 1>(8);
  esimd::simd<float, 4> b = a.select<4, 1>(0) + a.select<4, 1>(4);
  esimd::simd<float, 2> c = b.select<2, 1>(0) + b.select<2, 1>(2);
  return c[0] + c[1];
}

SYCL_ESIMD_FUNCTION inline float esimd_hy41_swiglu_scalar(float g, float u, float limit) {
  if (g > limit) g = limit;
  if (u > limit) u = limit;
  if (u < -limit) u = -limit;
  const esimd::simd<float, 1> ng(-g);
  const float e = esimd::exp(ng)[0];
  return (g / (1.0f + e)) * u;
}

SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> esimd_hy41_swiglu16(esimd::simd<float, 16> g,
                                                                      esimd::simd<float, 16> u,
                                                                      float limit) {
  g = esimd::min<float>(g, limit);
  u = esimd::min<float>(esimd::max<float>(u, -limit), limit);
  esimd::simd<float, 16> sig = 1.0f / (1.0f + esimd::exp(-g));
  return (g * sig) * u;
}

// ===========================================================================
// PART 1: Multi-Row (k=1..8) Vectorized BMG ESIMD INT4-g128 LatentMoE Kernels
// ===========================================================================
// Compact kernel argument structs (strictly << 512 B ESIMD payload limit!).
struct Int4MultiGuArgs {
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
static_assert(sizeof(Int4MultiGuArgs) <= 64, "compact ESIMD payload");

struct Int4MultiDnArgs {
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
static_assert(sizeof(Int4MultiDnArgs) <= 64, "compact ESIMD payload");

struct Int4BatchedGuArgs {
  const bf16 *lat_in;
  const Hy41Int4BatchedJob *jobs;
  const int32_t *n_jobs_dev;
  bf16 *act_out;  // [n_jobs * 8, moe_inter]
  int n_jobs;
  int moe_hidden;
  int moe_inter;
  float swiglu_limit;
};
static_assert(sizeof(Int4BatchedGuArgs) <= 56, "compact ESIMD payload");

struct Int4BatchedDnArgs {
  const bf16 *act_in;  // [n_jobs * 8, moe_inter]
  const Hy41Int4BatchedJob *jobs;
  const int32_t *n_jobs_dev;
  float *part_out;     // [n_jobs * 8, moe_hidden]
  int n_jobs;
  int moe_hidden;
  int moe_inter;
};
static_assert(sizeof(Int4BatchedDnArgs) <= 56, "compact ESIMD payload");

struct Hy41BatchedReduceBf16K;
struct Hy41IqReduceBf16K;

template <bool StreamL2> struct Hy41Int4MultiGuK;
template <bool StreamL2> struct Hy41Int4MultiDnK;
template <bool StreamL2> struct Hy41Int4BatchedGuK;
template <bool StreamL2> struct Hy41Int4BatchedDnK;
struct Hy41BatchedReduceK;

// Helper: vectorized SIMD-16 INT4-g128 dot product for ONE group of 128 weights across 1 token!
// Uses 100% ESIMD SIMD-16 nibble extraction (zero scalar lane inserts!) and keeps GRFs tiny (~14 GRFs).
SYCL_ESIMD_FUNCTION inline void int4_g128_group_gu_1tok(const bf16 *xg,
                                                        esimd::simd<uint32_t, 16> gp,
                                                        esimd::simd<uint32_t, 16> up,
                                                        float sg, float su,
                                                        float &g_acc, float &u_acc) {
  esimd::simd<bf16, 128> xb = esimd::block_load<bf16, 128>(xg);
  esimd::simd<float, 16> gs(0.0f);
  esimd::simd<float, 16> us(0.0f);
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    esimd::simd<float, 16> xf = xb.select<16, 8>(b);
    esimd::simd<int32_t, 16> gi = esimd::simd<int32_t, 16>((gp >> (4 * b)) & 0xFu) - 8;
    esimd::simd<int32_t, 16> ui = esimd::simd<int32_t, 16>((up >> (4 * b)) & 0xFu) - 8;
    gs += xf * esimd::simd<float, 16>(gi);
    us += xf * esimd::simd<float, 16>(ui);
  }
  g_acc += esimd_hsum16(gs) * sg;
  u_acc += esimd_hsum16(us) * su;
}

SYCL_ESIMD_FUNCTION inline void int4_g128_group_dn_1tok(const bf16 *ag,
                                                        esimd::simd<uint32_t, 16> dp,
                                                        float sd,
                                                        float &d_acc) {
  esimd::simd<bf16, 128> ab = esimd::block_load<bf16, 128>(ag);
  esimd::simd<float, 16> ds(0.0f);
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    esimd::simd<float, 16> af = ab.select<16, 8>(b);
    esimd::simd<int32_t, 16> di = esimd::simd<int32_t, 16>((dp >> (4 * b)) & 0xFu) - 8;
    ds += af * esimd::simd<float, 16>(di);
  }
  d_acc += esimd_hsum16(ds) * sd;
}

}  // namespace

void k_hy41_moe_int4_multirow_esimd(sycl::queue &q, int n_tok, int moe_hidden, int moe_inter,
                                    const bf16 *lat_in, const int32_t *tok_pos, const float *tok_w,
                                    const uint32_t *gu_packed, const bf16 *gu_scale,
                                    const uint32_t *dn_packed, const bf16 *dn_scale,
                                    float swiglu_limit, bf16 *act_scratch, float *lat_out_f32) {
  if (n_tok <= 0) return;
  if (n_tok > 8) throw std::invalid_argument("k_hy41_moe_int4_multirow_esimd: n_tok must be 1..8");
  if ((moe_hidden % 128) != 0 || (moe_inter % 128) != 0) {
    throw std::invalid_argument("k_hy41_moe_int4_multirow_esimd: dims must be multiples of 128");
  }

  constexpr int kWg = 32;
  const Int4MultiGuArgs ga{lat_in, tok_pos, gu_packed, gu_scale, act_scratch, n_tok, moe_hidden, moe_inter, swiglu_limit};
  const int n_grp_a = (moe_inter + kWg - 1) / kWg;
  sycl::event ev_gu = hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41Int4MultiGuK<StreamL2>>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_grp_a) * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int i = static_cast<int>(it.get_global_id(0));
          if (i >= ga.moe_inter) return;

          const int nt = ga.n_tok;
          int32_t rpos[8];
          for (int t = 0; t < nt; ++t) rpos[t] = ga.tok_pos[t];

          const int n_grp = ga.moe_hidden / 128;
          const int k_u32 = ga.moe_hidden / 8;
          const uint32_t *g_pk = ga.gu_packed + static_cast<size_t>(i) * static_cast<size_t>(k_u32);
          const uint32_t *u_pk = ga.gu_packed + static_cast<size_t>(i + ga.moe_inter) * static_cast<size_t>(k_u32);
          const bf16 *g_sc = ga.gu_scale + static_cast<size_t>(i) * static_cast<size_t>(n_grp);
          const bf16 *u_sc = ga.gu_scale + static_cast<size_t>(i + ga.moe_inter) * static_cast<size_t>(n_grp);

          float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          float u_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

          const bf16 *x_ptrs[8];
          for (int t = 0; t < nt; ++t) x_ptrs[t] = ga.lat_in + static_cast<size_t>(rpos[t]) * static_cast<size_t>(ga.moe_hidden);
          // Each 128-weight group streamed ONCE via `.st.uc` and reused across all nt tokens (1..8), 0 in-loop 64b mul!
          for (int g = 0; g < n_grp; ++g, g_pk += 16, u_pk += 16, g_sc += 1, u_sc += 1) {
            const float sg = static_cast<float>(*g_sc);
            const float su = static_cast<float>(*u_sc);
            const esimd::simd<uint32_t, 16> gp = iq_stream_load<uint32_t, 16, StreamL2>(g_pk);
            const esimd::simd<uint32_t, 16> up = iq_stream_load<uint32_t, 16, StreamL2>(u_pk);
            for (int t = 0; t < nt; ++t) {
              int4_g128_group_gu_1tok(x_ptrs[t], gp, up, sg, su, g_acc[t], u_acc[t]);
              x_ptrs[t] += 128;
            }
          }
          for (int t = 0; t < nt; ++t) {
            const float a = esimd_hy41_swiglu_scalar(g_acc[t], u_acc[t], ga.swiglu_limit);
            ga.act_out[static_cast<size_t>(t) * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(i)] = bf16(a);
          }
        });
  });
  });

  const Int4MultiDnArgs da{act_scratch, tok_pos, tok_w, dn_packed, dn_scale, lat_out_f32, n_tok, moe_hidden, moe_inter};
  const int n_grp_b = (moe_hidden + kWg - 1) / kWg;
  hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_gu);
    h.parallel_for<Hy41Int4MultiDnK<StreamL2>>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_grp_b) * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int o = static_cast<int>(it.get_global_id(0));
          if (o >= da.moe_hidden) return;

          const int nt = da.n_tok;
          int32_t rpos[8];
          float tw[8];
          for (int t = 0; t < nt; ++t) {
            rpos[t] = da.tok_pos[t];
            tw[t] = da.tok_w[t];
          }

          const int n_grp = da.moe_inter / 128;
          const int k_u32 = da.moe_inter / 8;
          const uint32_t *d_pk = da.dn_packed + static_cast<size_t>(o) * static_cast<size_t>(k_u32);
          const bf16 *d_sc = da.dn_scale + static_cast<size_t>(o) * static_cast<size_t>(n_grp);

          const bf16 *a_ptrs[8];
          for (int t = 0; t < nt; ++t) a_ptrs[t] = da.act_in + static_cast<size_t>(t) * static_cast<size_t>(da.moe_inter);
          float d_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          for (int g = 0; g < n_grp; ++g, d_pk += 16, d_sc += 1) {
            const float sd = static_cast<float>(*d_sc);
            const esimd::simd<uint32_t, 16> dp = iq_stream_load<uint32_t, 16, StreamL2>(d_pk);
            for (int t = 0; t < nt; ++t) {
              int4_g128_group_dn_1tok(a_ptrs[t], dp, sd, d_acc[t]);
              a_ptrs[t] += 128;
            }
          }
          for (int t = 0; t < nt; ++t) {
            da.lat_out[static_cast<size_t>(rpos[t]) * static_cast<size_t>(da.moe_hidden) + static_cast<size_t>(o)] +=
                d_acc[t] * tw[t];
          }
        });
  });
  });
}

namespace {

sycl::event submit_int4_gu_stage(sycl::queue &q, int n_jobs, const int32_t *n_jobs_dev,
                                 int moe_hidden, int moe_inter,
                                 const bf16 *lat_in, const Hy41Int4BatchedJob *jobs_dev,
                                 float swiglu_limit, bf16 *act_scratch, int eff_cap) {
  constexpr int kWg = 32;
  const Int4BatchedGuArgs ga{lat_in, jobs_dev, n_jobs_dev, act_scratch, n_jobs, moe_hidden, moe_inter, swiglu_limit};
  const int n_grp_a = (moe_inter + kWg - 1) / kWg;
  return hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41Int4BatchedGuK<StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs), static_cast<size_t>(n_grp_a) * kWg),
                          sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int j = static_cast<int>(it.get_global_id(0));
          const int i = static_cast<int>(it.get_global_id(1));
          const int nj = ga.n_jobs_dev ? ga.n_jobs_dev[0] : ga.n_jobs;
          if (j >= nj || j >= ga.n_jobs || i >= ga.moe_inter) return;

          const Hy41Int4BatchedJob job = ga.jobs[j];
          const int nt = (job.n_tok < eff_cap) ? job.n_tok : eff_cap;
          if (nt <= 0) return;

          const int n_grp = ga.moe_hidden / 128;
          const int k_u32 = ga.moe_hidden / 8;
          const uint32_t *g_pk = job.gu_packed + static_cast<size_t>(i) * static_cast<size_t>(k_u32);
          const uint32_t *u_pk = job.gu_packed + static_cast<size_t>(i + ga.moe_inter) * static_cast<size_t>(k_u32);
          const bf16 *g_sc = job.gu_scale + static_cast<size_t>(i) * static_cast<size_t>(n_grp);
          const bf16 *u_sc = job.gu_scale + static_cast<size_t>(i + ga.moe_inter) * static_cast<size_t>(n_grp);

          const bf16 *x_ptrs[8];
          for (int t = 0; t < nt; ++t) x_ptrs[t] = ga.lat_in + static_cast<size_t>(job.tok_pos[t]) * static_cast<size_t>(ga.moe_hidden);
          float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          float u_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          for (int g = 0; g < n_grp; ++g, g_pk += 16, u_pk += 16, g_sc += 1, u_sc += 1) {
            const float sg = static_cast<float>(*g_sc);
            const float su = static_cast<float>(*u_sc);
            const esimd::simd<uint32_t, 16> gp = iq_stream_load<uint32_t, 16, StreamL2>(g_pk);
            const esimd::simd<uint32_t, 16> up = iq_stream_load<uint32_t, 16, StreamL2>(u_pk);
            for (int t = 0; t < nt; ++t) {
              int4_g128_group_gu_1tok(x_ptrs[t], gp, up, sg, su, g_acc[t], u_acc[t]);
              x_ptrs[t] += 128;
            }
          }
          bf16 *a_base = ga.act_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(ga.moe_inter);
          for (int t = 0; t < nt; ++t) {
            const float a = esimd_hy41_swiglu_scalar(g_acc[t], u_acc[t], ga.swiglu_limit);
            a_base[static_cast<size_t>(t) * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(i)] = bf16(a);
          }
        });
  });
  });
}

sycl::event submit_int4_dn_stage(sycl::queue &q, int n_jobs, const int32_t *n_jobs_dev,
                                 int moe_hidden, int moe_inter,
                                 const bf16 *act_scratch, const Hy41Int4BatchedJob *jobs_dev,
                                 float *part_scratch, sycl::event ev_gu, int eff_cap) {
  constexpr int kWg = 32;
  const Int4BatchedDnArgs da{act_scratch, jobs_dev, n_jobs_dev, part_scratch, n_jobs, moe_hidden, moe_inter};
  const int n_grp_b = (moe_hidden + kWg - 1) / kWg;
  return hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_gu);
    h.parallel_for<Hy41Int4BatchedDnK<StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs), static_cast<size_t>(n_grp_b) * kWg),
                          sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int j = static_cast<int>(it.get_global_id(0));
          const int o = static_cast<int>(it.get_global_id(1));
          const int nj = da.n_jobs_dev ? da.n_jobs_dev[0] : da.n_jobs;
          if (j >= nj || j >= da.n_jobs || o >= da.moe_hidden) return;

          const Hy41Int4BatchedJob job = da.jobs[j];
          const int nt = (job.n_tok < eff_cap) ? job.n_tok : eff_cap;
          if (nt <= 0) return;

          const int n_grp = da.moe_inter / 128;
          const int k_u32 = da.moe_inter / 8;
          const uint32_t *d_pk = job.dn_packed + static_cast<size_t>(o) * static_cast<size_t>(k_u32);
          const bf16 *d_sc = job.dn_scale + static_cast<size_t>(o) * static_cast<size_t>(n_grp);
          const bf16 *a_base = da.act_in + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_inter);

          const bf16 *a_ptrs[8];
          for (int t = 0; t < nt; ++t) a_ptrs[t] = a_base + static_cast<size_t>(t) * static_cast<size_t>(da.moe_inter);
          float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          for (int g = 0; g < n_grp; ++g, d_pk += 16, d_sc += 1) {
            const float sd = static_cast<float>(*d_sc);
            const esimd::simd<uint32_t, 16> dp = iq_stream_load<uint32_t, 16, StreamL2>(d_pk);
            for (int t = 0; t < nt; ++t) {
              int4_g128_group_dn_1tok(a_ptrs[t], dp, sd, acc[t]);
              a_ptrs[t] += 128;
            }
          }
          float *p_base = da.part_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_hidden);
          for (int t = 0; t < nt; ++t) {
            p_base[static_cast<size_t>(t) * static_cast<size_t>(da.moe_hidden) + static_cast<size_t>(o)] =
                acc[t] * job.tok_w[t];
          }
        });
  });
  });
}

template <typename KernelName, typename JobT>
void submit_moe_reduce_stage_slm(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden,
                                 const JobT *jobs_dev, const float *part_scratch,
                                 float *lat_out_f32, sycl::event ev_dn, bool has_zero, sycl::event ev_zero,
                                 int eff_cap, int slot_stride = 8) {
  constexpr int kWg = 256;
  constexpr uint32_t kMaxSlm = 64u;
  q.submit([&](sycl::handler &h) {
    h.depends_on(ev_dn);
    if (has_zero) h.depends_on(ev_zero);
    sycl::local_accessor<int32_t, 1> match_slot(sycl::range<1>(kMaxSlm), h);
    sycl::local_accessor<uint32_t, 1> match_cnt(sycl::range<1>(1), h);
    h.parallel_for<KernelName>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_rows) * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
          const int r = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          if (tid == 0) match_cnt[0] = 0u;
          sycl::group_barrier(it.get_group());

          // Scan jobs_dev ONCE per row (vs moe_hidden times -> ~1536x less metadata traffic on prefill!)
          for (int j = tid; j < n_jobs; j += kWg) {
            const int nt = (jobs_dev[j].n_tok < eff_cap) ? jobs_dev[j].n_tok : eff_cap;
            for (int t = 0; t < nt; ++t) {
              if (jobs_dev[j].tok_pos[t] == r) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    cnt_ref(match_cnt[0]);
                const uint32_t idx = cnt_ref.fetch_add(1u);
                if (idx < kMaxSlm) match_slot[idx] = j * slot_stride + t;
              }
            }
          }
          sycl::group_barrier(it.get_group());

          const uint32_t cnt = match_cnt[0];
          if (cnt == 0u) return;

          float *out_row = lat_out_f32 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);
          if (cnt <= kMaxSlm) {
            // Deterministic ascending (j*8+t) sort -> bit-exact FP32 reduction order across runs
            if (tid == 0) {
              for (uint32_t i = 1; i < cnt; ++i) {
                const int32_t key = match_slot[i];
                int32_t k = static_cast<int32_t>(i) - 1;
                while (k >= 0 && match_slot[static_cast<uint32_t>(k)] > key) {
                  match_slot[static_cast<uint32_t>(k + 1)] = match_slot[static_cast<uint32_t>(k)];
                  --k;
                }
                match_slot[static_cast<uint32_t>(k + 1)] = key;
              }
            }
            sycl::group_barrier(it.get_group());

            for (int o = tid; o < moe_hidden; o += kWg) {
              float sum = out_row[o];
              for (uint32_t m = 0; m < cnt; ++m) {
                sum += part_scratch[static_cast<size_t>(match_slot[m]) * static_cast<size_t>(moe_hidden) +
                                    static_cast<size_t>(o)];
              }
              out_row[o] = sum;
            }
          } else {
            // Overflow fallback (synthetic tests with >64 matches on one row)
            for (int o = tid; o < moe_hidden; o += kWg) {
              float sum = out_row[o];
              for (int j = 0; j < n_jobs; ++j) {
                const int nt = (jobs_dev[j].n_tok < eff_cap) ? jobs_dev[j].n_tok : eff_cap;
                for (int t = 0; t < nt; ++t) {
                  if (jobs_dev[j].tok_pos[t] == r) {
                    sum += part_scratch[(static_cast<size_t>(j) * static_cast<size_t>(slot_stride) +
                                         static_cast<size_t>(t)) *
                                            static_cast<size_t>(moe_hidden) +
                                        static_cast<size_t>(o)];
                  }
                }
              }
              out_row[o] = sum;
            }
          }
        });
  });
}

void submit_int4_reduce_stage(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden,
                              const Hy41Int4BatchedJob *jobs_dev, const float *part_scratch,
                              float *lat_out_f32, sycl::event ev_dn, bool has_zero, sycl::event ev_zero,
                              int eff_cap) {
  submit_moe_reduce_stage_slm<Hy41BatchedReduceK, Hy41Int4BatchedJob>(
      q, total_rows, n_jobs, moe_hidden, jobs_dev, part_scratch, lat_out_f32, ev_dn, has_zero, ev_zero, eff_cap);
}

}  // namespace

void k_hy41_moe_int4_batched_esimd(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden, int moe_inter,
                                   const bf16 *lat_in, const Hy41Int4BatchedJob *jobs_dev,
                                   float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                   float *lat_out_f32, bool zero_out) {
  if (total_rows <= 0) return;
  sycl::event ev_zero;
  bool has_zero = false;
  if (zero_out) {
    ev_zero = q.memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
    has_zero = true;
  }
  if (n_jobs <= 0) return;
  if ((moe_hidden % 128) != 0 || (moe_inter % 128) != 0) {
    throw std::invalid_argument("k_hy41_moe_int4_batched_esimd: dims must be multiples of 128");
  }
  sycl::event ev_gu = submit_int4_gu_stage(q, n_jobs, nullptr, moe_hidden, moe_inter, lat_in, jobs_dev, swiglu_limit, act_scratch, 8);
  sycl::event ev_dn = submit_int4_dn_stage(q, n_jobs, nullptr, moe_hidden, moe_inter, act_scratch, jobs_dev, part_scratch, ev_gu, 8);
  submit_int4_reduce_stage(q, total_rows, n_jobs, moe_hidden, jobs_dev, part_scratch, lat_out_f32, ev_dn, has_zero, ev_zero, 8);
}

namespace {
struct Int4ReduceBf16Args {
  const Hy41Int4BatchedJob *jobs;
  const int32_t *n_jobs_dev;
  const float *part;
  bf16 *out;
  int total_rows;
  int max_jobs;
  int moe_hidden;
  int eff_cap;
  int out_stride;
};
static_assert(sizeof(Int4ReduceBf16Args) <= 64, "compact ESIMD payload");

template <typename KernelName, typename JobT>
void submit_moe_reduce_bf16_stage_slm(sycl::queue &q, int total_rows, int max_jobs, const int32_t *n_jobs_dev,
                                      int moe_hidden, const JobT *jobs_dev,
                                      const float *part_scratch, bf16 *lat_out_bf16,
                                      sycl::event ev_dn, int eff_cap, int out_row_stride = 0) {
  const int stride = (out_row_stride > 0) ? out_row_stride : moe_hidden;
  constexpr int kWg = 256;
  constexpr uint32_t kMaxSlm = 64u;
  q.submit([&](sycl::handler &h) {
    h.depends_on(ev_dn);
    sycl::local_accessor<int32_t, 1> match_slot(sycl::range<1>(kMaxSlm), h);
    sycl::local_accessor<uint32_t, 1> match_cnt(sycl::range<1>(1), h);
    h.parallel_for<KernelName>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_rows) * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
          const int r = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          const int nj_raw = n_jobs_dev ? n_jobs_dev[0] : max_jobs;
          const int nj = (nj_raw < max_jobs) ? nj_raw : max_jobs;
          if (tid == 0) match_cnt[0] = 0u;
          sycl::group_barrier(it.get_group());

          for (int j = tid; j < nj; j += kWg) {
            const int nt = (jobs_dev[j].n_tok < eff_cap) ? jobs_dev[j].n_tok : eff_cap;
            for (int t = 0; t < nt; ++t) {
              if (jobs_dev[j].tok_pos[t] == r) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    cnt_ref(match_cnt[0]);
                const uint32_t idx = cnt_ref.fetch_add(1u);
                if (idx < kMaxSlm) match_slot[idx] = j * 8 + t;
              }
            }
          }
          sycl::group_barrier(it.get_group());

          const uint32_t cnt = match_cnt[0];
          bf16 *out_row = lat_out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(stride);
          if (cnt == 0u) {
            for (int o = tid; o < moe_hidden; o += kWg) out_row[o] = bf16(0.0f);
            return;
          }
          if (cnt <= kMaxSlm) {
            if (tid == 0) {
              for (uint32_t i = 1; i < cnt; ++i) {
                const int32_t key = match_slot[i];
                int32_t k = static_cast<int32_t>(i) - 1;
                while (k >= 0 && match_slot[static_cast<uint32_t>(k)] > key) {
                  match_slot[static_cast<uint32_t>(k + 1)] = match_slot[static_cast<uint32_t>(k)];
                  --k;
                }
                match_slot[static_cast<uint32_t>(k + 1)] = key;
              }
            }
            sycl::group_barrier(it.get_group());
            for (int o = tid; o < moe_hidden; o += kWg) {
              float sum = 0.0f;
              for (uint32_t m = 0; m < cnt; ++m) {
                sum += part_scratch[static_cast<size_t>(match_slot[m]) * static_cast<size_t>(moe_hidden) +
                                    static_cast<size_t>(o)];
              }
              out_row[o] = bf16(sum);
            }
          } else {
            for (int o = tid; o < moe_hidden; o += kWg) {
              float sum = 0.0f;
              for (int j = 0; j < nj; ++j) {
                const int nt = (jobs_dev[j].n_tok < eff_cap) ? jobs_dev[j].n_tok : eff_cap;
                for (int t = 0; t < nt; ++t) {
                  if (jobs_dev[j].tok_pos[t] == r) {
                    sum += part_scratch[(static_cast<size_t>(j) * 8u + static_cast<size_t>(t)) *
                                            static_cast<size_t>(moe_hidden) +
                                        static_cast<size_t>(o)];
                  }
                }
              }
              out_row[o] = bf16(sum);
            }
          }
        });
  });
}

struct Hy41BatchedReduceBf16SlmK;
struct Hy41IqReduceBf16SlmK;

void submit_int4_reduce_bf16_stage(sycl::queue &q, int total_rows, int max_jobs, const int32_t *n_jobs_dev,
                                   int moe_hidden, const Hy41Int4BatchedJob *jobs_dev,
                                   const float *part_scratch, bf16 *lat_out_bf16,
                                   sycl::event ev_dn, int eff_cap, int out_row_stride = 0) {
  if (total_rows > 1 && moe_env_flag_on("XEN_HY41_ROUTE_MOE_V2", true)) {
    submit_moe_reduce_bf16_stage_slm<Hy41BatchedReduceBf16SlmK, Hy41Int4BatchedJob>(
        q, total_rows, max_jobs, n_jobs_dev, moe_hidden, jobs_dev, part_scratch, lat_out_bf16, ev_dn, eff_cap, out_row_stride);
    return;
  }
  const int stride = (out_row_stride > 0) ? out_row_stride : moe_hidden;
  const Int4ReduceBf16Args a{jobs_dev, n_jobs_dev, part_scratch, lat_out_bf16, total_rows, max_jobs, moe_hidden, eff_cap, stride};
  const int n_tiles = moe_hidden / 16;
  constexpr int kWg = 16;
  const int g_tiles = ((n_tiles + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.depends_on(ev_dn);
    h.parallel_for<Hy41BatchedReduceBf16K>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(total_rows), static_cast<size_t>(g_tiles)),
                          sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int r = static_cast<int>(it.get_global_id(0));
          const int tile = static_cast<int>(it.get_global_id(1));
          const int o = tile * 16;
          if (r >= a.total_rows || o >= a.moe_hidden) return;
          const int nj_raw = a.n_jobs_dev ? a.n_jobs_dev[0] : a.max_jobs;
          const int nj = (nj_raw < a.max_jobs) ? nj_raw : a.max_jobs;
          esimd::simd<float, 16> sum(0.0f);
          for (int j = 0; j < nj; ++j) {
            const int nt = (a.jobs[j].n_tok < a.eff_cap) ? a.jobs[j].n_tok : a.eff_cap;
            for (int t = 0; t < nt; ++t) {
              if (a.jobs[j].tok_pos[t] == r) {
                sum += esimd::block_load<float, 16>(
                    a.part + (static_cast<size_t>(j) * 8u + static_cast<size_t>(t)) *
                                 static_cast<size_t>(a.moe_hidden) +
                    static_cast<size_t>(o));
              }
            }
          }
          esimd::block_store<bf16, 16>(
              a.out + static_cast<size_t>(r) * static_cast<size_t>(a.out_stride) + static_cast<size_t>(o),
              esimd::simd<bf16, 16>(sum));
        });
  });
}
}  // namespace

void k_hy41_moe_int4_batched_esimd_bf16(sycl::queue &q, int total_rows, int max_jobs,
                                        const int32_t *n_jobs_dev, int moe_hidden, int moe_inter,
                                        const bf16 *lat_in, const Hy41Int4BatchedJob *jobs_dev,
                                        float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                        bf16 *lat_out_bf16, int out_row_stride) {
  if (total_rows <= 0 || max_jobs <= 0) return;
  if ((moe_hidden % 128) != 0 || (moe_inter % 128) != 0) {
    throw std::invalid_argument("k_hy41_moe_int4_batched_esimd_bf16: dims must be multiples of 128");
  }
  sycl::event ev_gu = submit_int4_gu_stage(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, jobs_dev, swiglu_limit, act_scratch, 8);
  sycl::event ev_dn = submit_int4_dn_stage(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, jobs_dev, part_scratch, ev_gu, 8);
  submit_int4_reduce_bf16_stage(q, total_rows, max_jobs, n_jobs_dev, moe_hidden, jobs_dev, part_scratch, lat_out_bf16, ev_dn, 8, out_row_stride);
}

// ===========================================================================
// PART 2: Wave 2 SOA-16 IQ3_S / IQ2_S / IQ2_XXS Repacker, Host Ref & ESIMD
// ===========================================================================
void repack_hy41_iq_soa16(const uint8_t *src, uint8_t *dst,
                          int n_exp, int out_dim, int cols, Hy41IqFmt fmt) {
  const size_t blk_bytes = hy41_iq_block_bytes(fmt);
  if (!src || !dst || n_exp <= 0 || out_dim <= 0 || cols <= 0 || (out_dim % 16) != 0 ||
      (cols % 256) != 0 || blk_bytes == 0 || (blk_bytes % 2) != 0) {
    throw std::invalid_argument("repack_hy41_iq_soa16: invalid geometry");
  }
  const int nb = cols / 256;
  const int n_tiles = out_dim / 16;
  const int n_u16 = static_cast<int>(blk_bytes / 2);
  const size_t src_row_u16 = static_cast<size_t>(nb) * static_cast<size_t>(n_u16);
  const size_t src_exp_u16 = static_cast<size_t>(out_dim) * src_row_u16;
  const size_t dst_sb_u16 = static_cast<size_t>(n_u16) * 16u;
  const size_t dst_tile_u16 = static_cast<size_t>(nb) * dst_sb_u16;
  const size_t dst_exp_u16 = static_cast<size_t>(n_tiles) * dst_tile_u16;

  const auto *s16 = reinterpret_cast<const uint16_t *>(src);
  auto *d16 = reinterpret_cast<uint16_t *>(dst);

  for (int e = 0; e < n_exp; ++e) {
    const uint16_t *se = s16 + static_cast<size_t>(e) * src_exp_u16;
    uint16_t *de = d16 + static_cast<size_t>(e) * dst_exp_u16;
    for (int nt = 0; nt < n_tiles; ++nt) {
      const uint16_t *st = se + static_cast<size_t>(nt * 16) * src_row_u16;
      uint16_t *dt = de + static_cast<size_t>(nt) * dst_tile_u16;
      for (int b = 0; b < nb; ++b) {
        uint16_t *dsb = dt + static_cast<size_t>(b) * dst_sb_u16;
        for (int lane = 0; lane < 16; ++lane) {
          const uint16_t *sb = st + static_cast<size_t>(lane) * src_row_u16 + static_cast<size_t>(b) * static_cast<size_t>(n_u16);
          for (int u = 0; u < n_u16; ++u) {
            dsb[static_cast<size_t>(u) * 16u + static_cast<size_t>(lane)] = sb[u];
          }
        }
      }
    }
  }
}

void dequant_hy41_iq_row_host(const uint8_t *src_row, float *dst_f32, int cols, Hy41IqFmt fmt) {
  if (!src_row || !dst_f32 || cols <= 0 || (cols % 256) != 0) {
    throw std::invalid_argument("dequant_hy41_iq_row_host: cols must be positive multiple of 256");
  }
  const int nb = cols / 256;
  if (fmt == Hy41IqFmt::iq3s) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 110u;
      const float d = xenithium::nemochonk::iq::fp16_to_f32(read_u16_le(blk));
      const uint8_t *qs = blk + 2;
      const uint8_t *qh = blk + 66;
      const uint8_t *signs = blk + 74;
      const uint8_t *scales = blk + 106;
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc_byte = scales[ib >> 1];
        const uint8_t sc_nib = (ib & 1) ? static_cast<uint8_t>(sc_byte >> 4) : static_cast<uint8_t>(sc_byte & 0xFu);
        const float db = d * static_cast<float>(1u + 2u * sc_nib);
        const uint8_t qhb = qh[ib];
        const uint8_t *qs_ib = qs + ib * 8;
        const uint8_t *sg_ib = signs + ib * 4;
        for (int l = 0; l < 4; ++l) {
          const int i1 = static_cast<int>(qs_ib[2 * l + 0]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 256);
          const int i2 = static_cast<int>(qs_ib[2 * l + 1]) | ((static_cast<int>(qhb) << (7 - 2 * l)) & 256);
          const uint32_t g1 = xenithium::nemochonk::iq::kIq3sGrid[i1];
          const uint32_t g2 = xenithium::nemochonk::iq::kIq3sGrid[i2];
          const uint8_t sg_m = sg_ib[l];
          const int base = b * 256 + ib * 32 + l * 8;
          for (int j = 0; j < 4; ++j) {
            const float w0 = db * static_cast<float>((g1 >> (8 * j)) & 0xFFu);
            const float w4 = db * static_cast<float>((g2 >> (8 * j)) & 0xFFu);
            dst_f32[base + j] = (sg_m & (1u << j)) ? -w0 : w0;
            dst_f32[base + j + 4] = (sg_m & (1u << (j + 4))) ? -w4 : w4;
          }
        }
      }
    }
  } else if (fmt == Hy41IqFmt::iq2s) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 82u;
      const float d = xenithium::nemochonk::iq::fp16_to_f32(read_u16_le(blk));
      const uint8_t *qs = blk + 2;
      const uint8_t *signs = blk + 34;
      const uint8_t *qh = blk + 66;
      const uint8_t *scales = blk + 74;
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc = scales[ib];
        const float db0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        const uint8_t qhb = qh[ib];
        const uint8_t *qs_ib = qs + ib * 4;
        const uint8_t *sg_ib = signs + ib * 4;
        for (int l = 0; l < 4; ++l) {
          const float dl = (l < 2) ? db0 : db1;
          const int gidx = static_cast<int>(qs_ib[l]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 0x300);
          const uint64_t g = xenithium::nemochonk::iq::kIq2sGrid[gidx];
          const uint8_t sg_m = sg_ib[l];
          const int base = b * 256 + ib * 32 + l * 8;
          for (int j = 0; j < 8; ++j) {
            const float w = dl * static_cast<float>((g >> (8 * j)) & 0xFFu);
            dst_f32[base + j] = (sg_m & (1u << j)) ? -w : w;
          }
        }
      }
    }
  } else if (fmt == Hy41IqFmt::iq2xxs) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 66u;
      const float d = xenithium::nemochonk::iq::fp16_to_f32(read_u16_le(blk));
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t *q = blk + 2 + 8 * ib;
        const uint32_t a1 = read_u32_le(q + 4);
        const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
          const uint64_t g = xenithium::nemochonk::iq::kIq2xxsGrid[q[l]];
          const uint8_t sg = xenithium::nemochonk::iq::kSignsIq2xs[(a1 >> (7 * l)) & 127u];
          const int base = b * 256 + ib * 32 + l * 8;
          for (int j = 0; j < 8; ++j) {
            const float w = db * static_cast<float>((g >> (8 * j)) & 0xFFu);
            dst_f32[base + j] = ((sg >> j) & 1u) ? -w : w;
          }
        }
      }
    }
  } else {
    throw std::invalid_argument("dequant_hy41_iq_row_host: unknown fmt");
  }
}

void hy41_moe_iq_host_ref(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                          Hy41IqFmt fmt, const uint16_t *lat_in_bf16,
                          const Hy41IqHostJob *jobs, int n_jobs,
                          float *lat_out_f32, bool zero_out) {
  if (total_rows <= 0 || moe_hidden <= 0 || moe_inter <= 0 || (moe_hidden % 256) != 0 || (moe_inter % 256) != 0) {
    throw std::invalid_argument("hy41_moe_iq_host_ref: dims must be multiples of 256");
  }
  if (zero_out) {
    std::memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
  }
  if (!jobs || n_jobs <= 0) return;

  const size_t h_rb = static_cast<size_t>(moe_hidden / 256) * hy41_iq_block_bytes(fmt);
  const size_t i_rb = static_cast<size_t>(moe_inter / 256) * hy41_iq_block_bytes(fmt);
  std::vector<float> w_row(static_cast<size_t>(std::max(moe_hidden, moe_inter)));
  std::vector<float> act(static_cast<size_t>(moe_inter));

  for (int j = 0; j < n_jobs; ++j) {
    const auto &jb = jobs[j];
    for (int t = 0; t < jb.n_tok; ++t) {
      const int r = jb.tok_pos[t];
      const float tw = jb.tok_w[t];
      const uint16_t *x_row = lat_in_bf16 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);

      for (int i = 0; i < moe_inter; ++i) {
        dequant_hy41_iq_row_host(jb.gu_raw + static_cast<size_t>(i) * h_rb, w_row.data(), moe_hidden, fmt);
        double ga = 0.0;
        for (int c = 0; c < moe_hidden; ++c) ga += static_cast<double>(host_bf16_to_f32(x_row[c])) * w_row[static_cast<size_t>(c)];

        dequant_hy41_iq_row_host(jb.gu_raw + static_cast<size_t>(i + moe_inter) * h_rb, w_row.data(), moe_hidden, fmt);
        double ua = 0.0;
        for (int c = 0; c < moe_hidden; ++c) ua += static_cast<double>(host_bf16_to_f32(x_row[c])) * w_row[static_cast<size_t>(c)];

        float g = static_cast<float>(ga), u = static_cast<float>(ua);
        if (g > swiglu_limit) g = swiglu_limit;
        if (u > swiglu_limit) u = swiglu_limit;
        if (u < -swiglu_limit) u = -swiglu_limit;
        const float a = (g / (1.0f + std::exp(-g))) * u;
        act[static_cast<size_t>(i)] = host_bf16_to_f32(host_f32_to_bf16_rne(a));
      }

      float *y_row = lat_out_f32 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);
      for (int o = 0; o < moe_hidden; ++o) {
        dequant_hy41_iq_row_host(jb.dn_raw + static_cast<size_t>(o) * i_rb, w_row.data(), moe_inter, fmt);
        double acc = 0.0;
        for (int c = 0; c < moe_inter; ++c) acc += static_cast<double>(act[static_cast<size_t>(c)]) * w_row[static_cast<size_t>(c)];
        y_row[o] += static_cast<float>(acc) * tw;
      }
    }
  }
}

namespace {

inline uint16_t u8_to_bf16_bits(uint8_t v) {
  float f = static_cast<float>(v);
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<uint16_t>(u >> 16);
}

inline void build_iq3s_bf16_table(uint64_t out[512]) {
  for (int i = 0; i < 512; ++i) {
    const uint32_t g = xenithium::nemochonk::iq::kIq3sGrid[i];
    const uint64_t b0 = u8_to_bf16_bits(static_cast<uint8_t>((g >> 0) & 0xFFu));
    const uint64_t b1 = u8_to_bf16_bits(static_cast<uint8_t>((g >> 8) & 0xFFu));
    const uint64_t b2 = u8_to_bf16_bits(static_cast<uint8_t>((g >> 16) & 0xFFu));
    const uint64_t b3 = u8_to_bf16_bits(static_cast<uint8_t>((g >> 24) & 0xFFu));
    out[i] = b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);
  }
}

inline void build_iq2_bf16_table(const uint64_t *src, int n, uint64_t *out) {
  for (int i = 0; i < n; ++i) {
    const uint64_t g = src[i];
    uint64_t lo = 0, hi = 0;
    for (int j = 0; j < 4; ++j) {
      lo |= static_cast<uint64_t>(u8_to_bf16_bits(static_cast<uint8_t>((g >> (8 * j)) & 0xFFu))) << (16 * j);
      hi |= static_cast<uint64_t>(u8_to_bf16_bits(static_cast<uint8_t>((g >> (8 * (j + 4))) & 0xFFu))) << (16 * j);
    }
    out[2 * i + 0] = lo;
    out[2 * i + 1] = hi;
  }
}

}  // namespace

Hy41IqTablesDev upload_hy41_iq_tables(sycl::queue &q) {
  uint64_t h3[512];
  uint64_t h2[2048];
  uint64_t h2x[512];
  build_iq3s_bf16_table(h3);
  build_iq2_bf16_table(xenithium::nemochonk::iq::kIq2sGrid, 1024, h2);
  build_iq2_bf16_table(xenithium::nemochonk::iq::kIq2xxsGrid, 256, h2x);

  Hy41IqTablesDev t;
  t.iq3s_bf16 = sycl::malloc_device<uint64_t>(512, q);
  t.iq2s_bf16 = sycl::malloc_device<uint64_t>(2048, q);
  t.iq2xxs_bf16 = sycl::malloc_device<uint64_t>(512, q);
  t.ksigns_128 = sycl::malloc_device<uint8_t>(256, q);
  sycl::event ev_ks = q.memset(t.ksigns_128, 0, 256);
  q.memcpy(t.iq3s_bf16, h3, sizeof(h3));
  q.memcpy(t.iq2s_bf16, h2, sizeof(h2));
  q.memcpy(t.iq2xxs_bf16, h2x, sizeof(h2x));
  q.memcpy(t.ksigns_128, xenithium::nemochonk::iq::kSignsIq2xs, 128, ev_ks);
  q.wait();
  return t;
}

void free_hy41_iq_tables(sycl::queue &q, Hy41IqTablesDev &t) {
  if (t.iq3s_bf16) sycl::free(t.iq3s_bf16, q);
  if (t.iq2s_bf16) sycl::free(t.iq2s_bf16, q);
  if (t.iq2xxs_bf16) sycl::free(t.iq2xxs_bf16, q);
  if (t.ksigns_128) sycl::free(t.ksigns_128, q);
  t = {};
}

namespace {

namespace xmx = sycl::ext::intel::esimd::xmx;

struct IqXmxGuArgs {
  const bf16 *lat_in;
  const Hy41IqBatchedJob *jobs;
  const int32_t *n_jobs_dev;
  const uint64_t *grid_bf16;
  const uint8_t *ksigns_128;
  bf16 *act_out;  // [n_jobs * 8, moe_inter]
  int n_jobs;
  int moe_hidden;
  int moe_inter;
  float swiglu_limit;
};
static_assert(sizeof(IqXmxGuArgs) <= 72, "compact IQ XMX ESIMD payload");

struct IqXmxDnArgs {
  const bf16 *act_in;  // [n_jobs * 8, moe_inter]
  const Hy41IqBatchedJob *jobs;
  const int32_t *n_jobs_dev;
  const uint64_t *grid_bf16;
  const uint8_t *ksigns_128;
  float *part_out;     // [n_jobs * 8, moe_hidden]
  int n_jobs;
  int moe_hidden;
  int moe_inter;
};
static_assert(sizeof(IqXmxDnArgs) <= 72, "compact IQ XMX ESIMD payload");

template <int FmtId, int M, bool StreamL2> struct Hy41IqXmxGuK;
template <int FmtId, int M, bool StreamL2> struct Hy41IqXmxDnK;
template <int FmtId, int M> struct Hy41IqReduceK;

// 6-instruction zero-float VNNI-2 BF16 sign-flip directly into Bu32!
SYCL_ESIMD_FUNCTION inline void pack4_iq_bf16_xor(esimd::simd<uint32_t, 128> &Bu32, int kpair0,
                                                  esimd::simd<uint64_t, 16> g64,
                                                  esimd::simd<uint32_t, 16> sg, int sbit) {
  auto gv = g64.bit_cast_view<uint32_t>();
  const esimd::simd<uint32_t, 16> lo = gv.select<16, 2>(0).read();
  const esimd::simd<uint32_t, 16> hi = gv.select<16, 2>(1).read();
  const esimd::simd<uint32_t, 16> s = (sbit == 0) ? sg : (sg >> 4);
  const esimd::simd<uint32_t, 16> m0 = ((s & 1u) << 15) | ((s & 2u) << 30);
  const esimd::simd<uint32_t, 16> m1 = ((s & 4u) << 13) | ((s & 8u) << 28);
  Bu32.select<16, 1>((kpair0 + 0) * 16) = lo ^ m0;
  Bu32.select<16, 1>((kpair0 + 1) * 16) = hi ^ m1;
}

// Accumulate superblocks [b0, b1) of ONE 16-row SOA-16 tile into C [M * 16] FP32 using Xe2 XMX dpas<8, M>!
template <int FmtId, int M, bool StreamL2>
SYCL_ESIMD_FUNCTION inline void iq_xmx_accum_range(const uint16_t *tile_ptr, int cols, int b0, int b1,
                                                   int nt, const bf16 *x_base, const int32_t *tok_pos,
                                                   bool use_tok_pos, const uint64_t *grid_bf16,
                                                   const uint8_t *ksigns_128,
                                                   esimd::simd<float, M * 16> &C) {
  constexpr size_t kBlkU16 = (FmtId == 4) ? 55u : (FmtId == 3 ? 41u : 33u);
  constexpr size_t kSbStride = kBlkU16 * 16u;
  const bf16 *x_ptrs[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const int mt = (m < nt) ? m : 0;
    const int r = use_tok_pos ? tok_pos[mt] : mt;
    x_ptrs[m] = x_base + static_cast<size_t>(r) * static_cast<size_t>(cols) + (static_cast<size_t>(b0) << 8);
  }

  const uint16_t *sb = tile_ptr + static_cast<size_t>(b0) * kSbStride;
  for (int b = b0; b < b1; ++b, sb += kSbStride) {
    const esimd::simd<float, 16> d_vec =
        esimd::convert<float>(iq_stream_load<sycl::half, 16, StreamL2>(reinterpret_cast<const sycl::half *>(sb)));

    if constexpr (FmtId == 4 || FmtId == 3) {
      esimd::simd<uint16_t, 64> qh_all = iq_stream_load<uint16_t, 64, StreamL2>(sb + 33 * 16);
      esimd::simd<uint16_t, (FmtId == 4 ? 32 : 64)> sc_all =
          iq_stream_load<uint16_t, (FmtId == 4 ? 32 : 64), StreamL2>(sb + (FmtId == 4 ? 53 : 37) * 16);

      // 2x ib software-pipelined `.st.uc` weight loads + coalesced 64B (32xbf16) activation loads!
      for (int ib0 = 0; ib0 < 8; ib0 += 2) {
        constexpr int kQsW = (FmtId == 4) ? 64 : 32;
        constexpr int kQsStep = (FmtId == 4) ? 4 : 2;
        constexpr int kSgBase = (FmtId == 4) ? 37 : 17;
        esimd::simd<uint16_t, kQsW> qs_pair0 = iq_stream_load<uint16_t, kQsW, StreamL2>(sb + (1 + ib0 * kQsStep) * 16);
        esimd::simd<uint16_t, 32> sg_pair0 = iq_stream_load<uint16_t, 32, StreamL2>(sb + (kSgBase + ib0 * 2) * 16);
        esimd::simd<uint16_t, kQsW> qs_pair1 = iq_stream_load<uint16_t, kQsW, StreamL2>(sb + (1 + (ib0 + 1) * kQsStep) * 16);
        esimd::simd<uint16_t, 32> sg_pair1 = iq_stream_load<uint16_t, 32, StreamL2>(sb + (kSgBase + (ib0 + 1) * 2) * 16);

        const esimd::simd<uint32_t, 16> qh16(qh_all.select<16, 1>((ib0 >> 1) * 16).read());
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int ib = ib0 + sub;
          const esimd::simd<uint32_t, 16> qhb = (sub == 1) ? (qh16 >> 8) : (qh16 & 0xFFu);
          esimd::simd<float, 16> db0, db1;
          if constexpr (FmtId == 4) {
            const esimd::simd<uint32_t, 16> sc_w(
                (ib < 4) ? sc_all.template select<16, 1>(0).read() : sc_all.template select<16, 1>(16).read());
            const esimd::simd<uint32_t, 16> sc_n = (sc_w >> (4 * (ib & 3))) & 0xFu;
            db0 = d_vec * (esimd::convert<float>(sc_n) * 2.0f + 1.0f);
            db1 = db0;
          } else {
            const esimd::simd<uint32_t, 16> sc16(sc_all.template select<16, 1>((ib >> 1) * 16).read());
            const esimd::simd<uint32_t, 16> sc = (sub == 1) ? (sc16 >> 8) : (sc16 & 0xFFu);
            db0 = d_vec * (esimd::convert<float>(sc & 0xFu) + 0.5f) * 0.25f;
            db1 = d_vec * (esimd::convert<float>(sc >> 4) + 0.5f) * 0.25f;
          }

          esimd::simd<uint16_t, kQsW> &qs_ib = (sub == 0) ? qs_pair0 : qs_pair1;
          esimd::simd<uint16_t, 32> &sg_ib = (sub == 0) ? sg_pair0 : sg_pair1;

          // Single coalesced 64B (32xbf16) load per row covers both hh=0 and hh=1!
          esimd::simd<bf16, M * 16> A0, A1;
          const int ib_off = ib * 32;
#pragma unroll
          for (int m = 0; m < M; ++m) {
            esimd::simd<bf16, 32> xm = esimd::block_load<bf16, 32>(x_ptrs[m] + ib_off);
            A0.template select<16, 1>(m * 16) = xm.select<16, 1>(0).read();
            A1.template select<16, 1>(m * 16) = xm.select<16, 1>(16).read();
          }

#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            esimd::simd<uint32_t, 128> Bu32;
            const int l0 = 2 * hh;
            const int l1 = 2 * hh + 1;
            const esimd::simd<uint32_t, 16> sgw(sg_ib.select<16, 1>(hh * 16).read());
            const esimd::simd<uint32_t, 16> sg0 = sgw & 0xFFu;
            const esimd::simd<uint32_t, 16> sg1 = sgw >> 8;

            if constexpr (FmtId == 4) {
              const esimd::simd<uint32_t, 16> qw0(qs_ib.template select<16, 1>((hh * 2 + 0) * 16).read());
              const esimd::simd<uint32_t, 16> qw1(qs_ib.template select<16, 1>((hh * 2 + 1) * 16).read());
              const esimd::simd<uint32_t, 16> i0a = (qw0 & 0xFFu) | ((qhb << (8 - 2 * l0)) & 256u);
              const esimd::simd<uint32_t, 16> i0b = (qw0 >> 8) | ((qhb << (7 - 2 * l0)) & 256u);
              const esimd::simd<uint32_t, 16> i1a = (qw1 & 0xFFu) | ((qhb << (8 - 2 * l1)) & 256u);
              const esimd::simd<uint32_t, 16> i1b = (qw1 >> 8) | ((qhb << (7 - 2 * l1)) & 256u);
              pack4_iq_bf16_xor(Bu32, 0, esimd::gather<uint64_t, 16>(grid_bf16, i0a << 3), sg0, 0);
              pack4_iq_bf16_xor(Bu32, 2, esimd::gather<uint64_t, 16>(grid_bf16, i0b << 3), sg0, 4);
              pack4_iq_bf16_xor(Bu32, 4, esimd::gather<uint64_t, 16>(grid_bf16, i1a << 3), sg1, 0);
              pack4_iq_bf16_xor(Bu32, 6, esimd::gather<uint64_t, 16>(grid_bf16, i1b << 3), sg1, 4);
            } else {
              const esimd::simd<uint32_t, 16> qw(qs_ib.template select<16, 1>(hh * 16).read());
              const esimd::simd<uint32_t, 16> i0 = (qw & 0xFFu) | ((qhb << (8 - 2 * l0)) & 0x300u);
              const esimd::simd<uint32_t, 16> i1 = (qw >> 8) | ((qhb << (8 - 2 * l1)) & 0x300u);
              const esimd::simd<uint32_t, 16> o0 = i0 << 4;
              const esimd::simd<uint32_t, 16> o1 = i1 << 4;
              pack4_iq_bf16_xor(Bu32, 0, esimd::gather<uint64_t, 16>(grid_bf16, o0), sg0, 0);
              pack4_iq_bf16_xor(Bu32, 2, esimd::gather<uint64_t, 16>(grid_bf16, o0 + 8u), sg0, 4);
              pack4_iq_bf16_xor(Bu32, 4, esimd::gather<uint64_t, 16>(grid_bf16, o1), sg1, 0);
              pack4_iq_bf16_xor(Bu32, 6, esimd::gather<uint64_t, 16>(grid_bf16, o1 + 8u), sg1, 4);
            }

            esimd::simd<bf16, 256> B = Bu32.bit_cast_view<bf16>().read();
            const esimd::simd<float, M * 16> db_rep = ((hh == 0) ? db0 : db1).template replicate_w<M, 16>(0);
            C += xmx::dpas<8, M, float, float, bf16, bf16>(esimd::simd<float, M * 16>(0.0f), B, (hh == 0) ? A0 : A1) * db_rep;
          }
        }
      }
    } else {
      // IQ2_XXS: 66 B = fp16 d (u16[0]) + 8 * 4 u16 sub-blocks (2x ib 256B pipelined `.st.uc` + 64B activation loads!)
      for (int ib0 = 0; ib0 < 8; ib0 += 2) {
        esimd::simd<uint16_t, 64> raw_pair0 = iq_stream_load<uint16_t, 64, StreamL2>(sb + (1 + ib0 * 4) * 16);
        esimd::simd<uint16_t, 64> raw_pair1 = iq_stream_load<uint16_t, 64, StreamL2>(sb + (1 + (ib0 + 1) * 4) * 16);

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int ib = ib0 + sub;
          esimd::simd<uint16_t, 64> &raw_ib = (sub == 0) ? raw_pair0 : raw_pair1;
          const esimd::simd<uint32_t, 16> a_lo(raw_ib.select<16, 1>(32).read());
          const esimd::simd<uint32_t, 16> a_hi(raw_ib.select<16, 1>(48).read());
          const esimd::simd<uint32_t, 16> a1 = a_lo | (a_hi << 16);
          const esimd::simd<float, 16> db = d_vec * (esimd::convert<float>(a1 >> 28) + 0.5f) * 0.25f;
          const esimd::simd<float, M * 16> db_rep = db.template replicate_w<M, 16>(0);

          esimd::simd<bf16, M * 16> A0, A1;
          const int ib_off = ib * 32;
#pragma unroll
          for (int m = 0; m < M; ++m) {
            esimd::simd<bf16, 32> xm = esimd::block_load<bf16, 32>(x_ptrs[m] + ib_off);
            A0.template select<16, 1>(m * 16) = xm.select<16, 1>(0).read();
            A1.template select<16, 1>(m * 16) = xm.select<16, 1>(16).read();
          }

#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            esimd::simd<uint32_t, 128> Bu32;
            const esimd::simd<uint32_t, 16> qw(raw_ib.select<16, 1>(hh * 16).read());
            const esimd::simd<uint32_t, 16> o0 = (qw & 0xFFu) << 4;
            const esimd::simd<uint32_t, 16> o1 = (qw >> 8) << 4;
            const esimd::simd<uint32_t, 16> s0 = esimd::gather<uint8_t, 16>(ksigns_128, (a1 >> (7 * (2 * hh + 0))) & 127u);
            const esimd::simd<uint32_t, 16> s1 = esimd::gather<uint8_t, 16>(ksigns_128, (a1 >> (7 * (2 * hh + 1))) & 127u);
            pack4_iq_bf16_xor(Bu32, 0, esimd::gather<uint64_t, 16>(grid_bf16, o0), s0, 0);
            pack4_iq_bf16_xor(Bu32, 2, esimd::gather<uint64_t, 16>(grid_bf16, o0 + 8u), s0, 4);
            pack4_iq_bf16_xor(Bu32, 4, esimd::gather<uint64_t, 16>(grid_bf16, o1), s1, 0);
            pack4_iq_bf16_xor(Bu32, 6, esimd::gather<uint64_t, 16>(grid_bf16, o1 + 8u), s1, 4);

            esimd::simd<bf16, 256> B = Bu32.bit_cast_view<bf16>().read();
            C += xmx::dpas<8, M, float, float, bf16, bf16>(esimd::simd<float, M * 16>(0.0f), B, (hh == 0) ? A0 : A1) * db_rep;
          }
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) x_ptrs[m] += 256;
  }
}

template <int FmtId, int M>
sycl::event submit_iq_gu_stage_m(sycl::queue &q, int n_jobs, const int32_t *n_jobs_dev,
                                 int moe_hidden, int moe_inter,
                                 const Hy41IqTablesDev &tables, const bf16 *lat_in,
                                 const Hy41IqBatchedJob *jobs_dev, float swiglu_limit, bf16 *act_scratch) {
  constexpr size_t kBlkU16 = (FmtId == 4) ? 55u : (FmtId == 3 ? 41u : 33u);
  constexpr int kSplit = 2;
  const uint64_t *grid = (FmtId == 4) ? tables.iq3s_bf16 : (FmtId == 3 ? tables.iq2s_bf16 : tables.iq2xxs_bf16);
  const int h_nb = moe_hidden / 256;
  const int gu_tiles = moe_inter / 16;

  const IqXmxGuArgs ga{lat_in, jobs_dev, n_jobs_dev, grid, tables.ksigns_128, act_scratch, n_jobs, moe_hidden, moe_inter, swiglu_limit};
  return hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41IqXmxGuK<FmtId, M, StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs) * static_cast<size_t>(gu_tiles), static_cast<size_t>(kSplit)),
                          sycl::range<2>(1, static_cast<size_t>(kSplit))),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          constexpr uint32_t kSliceFloats = static_cast<uint32_t>(M * 16);
          constexpr uint32_t kSlmBytes = static_cast<uint32_t>(2 * kSplit) * kSliceFloats * 4u;
          esimd::slm_init<kSlmBytes>();

          const int gidx = static_cast<int>(it.get_group(0));
          const int j = gidx / gu_tiles;
          const int tile = gidx % gu_tiles;
          const int ks = static_cast<int>(it.get_local_id(1));
          const int nj = ga.n_jobs_dev ? ga.n_jobs_dev[0] : ga.n_jobs;
          if (j >= nj || j >= ga.n_jobs) return;

          const Hy41IqBatchedJob job = ga.jobs[j];
          const int nt = (job.n_tok < M) ? job.n_tok : M;
          if (nt <= 0) return;

          const int b_per = (h_nb + kSplit - 1) / kSplit;
          const int b0 = ks * b_per;
          const int b1 = (b0 + b_per < h_nb) ? (b0 + b_per) : h_nb;
          const size_t tile_u16 = static_cast<size_t>(h_nb) * (kBlkU16 * 16u);

          esimd::simd<float, M * 16> Cg(0.0f);
          if (b0 < b1) {
            const uint16_t *g_tile = job.gu_soa16 + static_cast<size_t>(tile) * tile_u16;
            iq_xmx_accum_range<FmtId, M, StreamL2>(g_tile, ga.moe_hidden, b0, b1, nt, ga.lat_in, job.tok_pos, true,
                                         ga.grid_bf16, ga.ksigns_128, Cg);
          }
          esimd::slm_block_store<float, M * 16>(static_cast<uint32_t>(ks) * kSliceFloats * 4u, Cg);

          esimd::simd<float, M * 16> Cu(0.0f);
          if (b0 < b1) {
            const uint16_t *u_tile = job.gu_soa16 + static_cast<size_t>(tile + gu_tiles) * tile_u16;
            iq_xmx_accum_range<FmtId, M, StreamL2>(u_tile, ga.moe_hidden, b0, b1, nt, ga.lat_in, job.tok_pos, true,
                                         ga.grid_bf16, ga.ksigns_128, Cu);
          }
          esimd::slm_block_store<float, M * 16>(static_cast<uint32_t>(kSplit + ks) * kSliceFloats * 4u, Cu);
          esimd::barrier();

          if (ks == 0) {
            for (int s = 1; s < kSplit; ++s) {
              Cg += esimd::slm_block_load<float, M * 16>(static_cast<uint32_t>(s) * kSliceFloats * 4u);
              Cu += esimd::slm_block_load<float, M * 16>(static_cast<uint32_t>(kSplit + s) * kSliceFloats * 4u);
            }
            bf16 *a_base = ga.act_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(ga.moe_inter);
            for (int m = 0; m < nt; ++m) {
              const esimd::simd<float, 16> g16 = Cg.template select<16, 1>(m * 16);
              const esimd::simd<float, 16> u16 = Cu.template select<16, 1>(m * 16);
              const esimd::simd<bf16, 16> act_b = esimd_hy41_swiglu16(g16, u16, ga.swiglu_limit);
              esimd::block_store<bf16, 16>(
                  a_base + static_cast<size_t>(m) * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(tile * 16),
                  act_b);
            }
          }
        });
  });
  });
}

template <int FmtId, int M>
sycl::event submit_iq_dn_stage_m(sycl::queue &q, int n_jobs, const int32_t *n_jobs_dev,
                                 int moe_hidden, int moe_inter,
                                 const Hy41IqTablesDev &tables, const bf16 *act_scratch,
                                 const Hy41IqBatchedJob *jobs_dev, float *part_scratch, sycl::event ev_gu) {
  constexpr size_t kBlkU16 = (FmtId == 4) ? 55u : (FmtId == 3 ? 41u : 33u);
  constexpr int kSplit = 2;
  const uint64_t *grid = (FmtId == 4) ? tables.iq3s_bf16 : (FmtId == 3 ? tables.iq2s_bf16 : tables.iq2xxs_bf16);
  const int i_nb = moe_inter / 256;
  const int dn_tiles = moe_hidden / 16;

  const IqXmxDnArgs da{act_scratch, jobs_dev, n_jobs_dev, grid, tables.ksigns_128, part_scratch, n_jobs, moe_hidden, moe_inter};
  return hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_gu);
    h.parallel_for<Hy41IqXmxDnK<FmtId, M, StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs) * static_cast<size_t>(dn_tiles), static_cast<size_t>(kSplit)),
                          sycl::range<2>(1, static_cast<size_t>(kSplit))),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          constexpr uint32_t kSliceFloats = static_cast<uint32_t>(M * 16);
          constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kSplit) * kSliceFloats * 4u;
          esimd::slm_init<kSlmBytes>();

          const int gidx = static_cast<int>(it.get_group(0));
          const int j = gidx / dn_tiles;
          const int tile = gidx % dn_tiles;
          const int ks = static_cast<int>(it.get_local_id(1));
          const int nj = da.n_jobs_dev ? da.n_jobs_dev[0] : da.n_jobs;
          if (j >= nj || j >= da.n_jobs) return;

          const Hy41IqBatchedJob job = da.jobs[j];
          const int nt = (job.n_tok < M) ? job.n_tok : M;
          if (nt <= 0) return;

          const int b_per = (i_nb + kSplit - 1) / kSplit;
          const int b0 = ks * b_per;
          const int b1 = (b0 + b_per < i_nb) ? (b0 + b_per) : i_nb;
          const size_t tile_u16 = static_cast<size_t>(i_nb) * (kBlkU16 * 16u);
          const bf16 *a_base = da.act_in + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_inter);

          esimd::simd<float, M * 16> Cd(0.0f);
          if (b0 < b1) {
            const uint16_t *d_tile = job.dn_soa16 + static_cast<size_t>(tile) * tile_u16;
            iq_xmx_accum_range<FmtId, M, StreamL2>(d_tile, da.moe_inter, b0, b1, nt, a_base, nullptr, false,
                                         da.grid_bf16, da.ksigns_128, Cd);
          }
          esimd::slm_block_store<float, M * 16>(static_cast<uint32_t>(ks) * kSliceFloats * 4u, Cd);
          esimd::barrier();

          if (ks == 0) {
            for (int s = 1; s < kSplit; ++s) {
              Cd += esimd::slm_block_load<float, M * 16>(static_cast<uint32_t>(s) * kSliceFloats * 4u);
            }
            float *p_base = da.part_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_hidden);
            for (int m = 0; m < nt; ++m) {
              const esimd::simd<float, 16> out16 = Cd.template select<16, 1>(m * 16) * job.tok_w[m];
              esimd::block_store<float, 16>(
                  p_base + static_cast<size_t>(m) * static_cast<size_t>(da.moe_hidden) + static_cast<size_t>(tile * 16),
                  out16);
            }
          }
        });
  });
  });
}

void submit_iq_reduce_stage(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden,
                            const Hy41IqBatchedJob *jobs_dev, const float *part_scratch,
                            float *lat_out_f32, sycl::event ev_dn, bool has_zero, sycl::event ev_zero,
                            int eff_cap) {
  submit_moe_reduce_stage_slm<Hy41IqReduceK<0, 0>, Hy41IqBatchedJob>(
      q, total_rows, n_jobs, moe_hidden, jobs_dev, part_scratch, lat_out_f32, ev_dn, has_zero, ev_zero, eff_cap);
}

struct IqReduceBf16Args {
  const Hy41IqBatchedJob *jobs;
  const int32_t *n_jobs_dev;
  const float *part;
  bf16 *out;
  int total_rows;
  int max_jobs;
  int moe_hidden;
  int eff_cap;
  int out_stride;
};
static_assert(sizeof(IqReduceBf16Args) <= 64, "compact ESIMD payload");

struct IqDnReduce1Bf16Args {
  const bf16 *act_in;
  const Hy41IqBatchedJob *jobs;
  const int32_t *n_jobs_dev;
  const uint64_t *grid_bf16;
  const uint8_t *ksigns_128;
  bf16 *out_bf16;
  int max_jobs;
  int moe_hidden;
  int moe_inter;
};
static_assert(sizeof(IqDnReduce1Bf16Args) <= 72, "compact IQ dn+reduce ESIMD payload");

struct IqGuCompact1Args {
  const bf16 *lat_in;
  const Hy41IqBatchedJob *jobs;
  const int32_t *n_jobs_dev;
  const uint64_t *grid_bf16;
  const uint8_t *ksigns_128;
  bf16 *act_out;
  int max_jobs;
  int n_slots;
  int moe_hidden;
  int moe_inter;
  float swiglu_limit;
};
static_assert(sizeof(IqGuCompact1Args) <= 80, "compact IQ GU Compact1 ESIMD payload");

template <int FmtId, int kSplit, bool StreamL2> struct Hy41IqGuCompact1K;
template <int FmtId, bool StreamL2> struct Hy41IqDnReduce1Bf16K;

// Compact rows==1 Wave 2 IQ (IQ2_XXS / IQ2_S / IQ3_S) gate+up+SwiGLU:
// Eliminates 50-75% dead WGs + upgrades Split-K=2 -> kSplit=3 (matches h_nb=6 -> 2 exact superblocks/thread)!
template <int FmtId, int kSplit = 3>
sycl::event submit_iq_gu_compact1(sycl::queue &q, int max_jobs, const int32_t *n_jobs_dev,
                                  int moe_hidden, int moe_inter,
                                  const Hy41IqTablesDev &tables, const bf16 *lat_in,
                                  const Hy41IqBatchedJob *jobs_dev, float swiglu_limit, bf16 *act_scratch) {
  constexpr size_t kBlkU16 = (FmtId == 4) ? 55u : (FmtId == 3 ? 41u : 33u);
  const uint64_t *grid = (FmtId == 4) ? tables.iq3s_bf16 : (FmtId == 3 ? tables.iq2s_bf16 : tables.iq2xxs_bf16);
  const int h_nb = moe_hidden / 256;
  const int gu_tiles = moe_inter / 16;
  const int n_slots = (max_jobs < 8) ? max_jobs : 8;
  const IqGuCompact1Args ga{lat_in, jobs_dev, n_jobs_dev, grid, tables.ksigns_128, act_scratch,
                            max_jobs, n_slots, moe_hidden, moe_inter, swiglu_limit};
  return hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41IqGuCompact1K<FmtId, kSplit, StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_slots) * static_cast<size_t>(gu_tiles), static_cast<size_t>(kSplit)),
                          sycl::range<2>(1, static_cast<size_t>(kSplit))),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          constexpr uint32_t kSlmBytes = static_cast<uint32_t>(2 * kSplit * 16 * 4);  // 384 B
          esimd::slm_init<kSlmBytes>();
          const int gidx = static_cast<int>(it.get_group(0));
          const int slot = gidx / gu_tiles;
          const int tile = gidx % gu_tiles;
          const int ks = static_cast<int>(it.get_local_id(1));
          const int nj_raw = ga.n_jobs_dev ? ga.n_jobs_dev[0] : ga.max_jobs;
          const int nj = (nj_raw < ga.max_jobs) ? nj_raw : ga.max_jobs;
          if (slot >= nj) return;

          const int b_per = (h_nb + kSplit - 1) / kSplit;
          const int b0 = ks * b_per;
          const int b1 = (b0 + b_per < h_nb) ? (b0 + b_per) : h_nb;
          const size_t tile_u16 = static_cast<size_t>(h_nb) * (kBlkU16 * 16u);

          for (int j = slot; j < nj; j += ga.n_slots) {
            const Hy41IqBatchedJob job = ga.jobs[j];
            esimd::simd<float, 16> Cg(0.0f), Cu(0.0f);
            if (job.n_tok > 0 && b0 < b1) {
              const uint16_t *g_tile = job.gu_soa16 + static_cast<size_t>(tile) * tile_u16;
              const uint16_t *u_tile = job.gu_soa16 + static_cast<size_t>(tile + gu_tiles) * tile_u16;
              iq_xmx_accum_range<FmtId, 1, StreamL2>(g_tile, ga.moe_hidden, b0, b1, 1, ga.lat_in, job.tok_pos, true,
                                           ga.grid_bf16, ga.ksigns_128, Cg);
              iq_xmx_accum_range<FmtId, 1, StreamL2>(u_tile, ga.moe_hidden, b0, b1, 1, ga.lat_in, job.tok_pos, true,
                                           ga.grid_bf16, ga.ksigns_128, Cu);
            }
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(ks) * 64u, Cg);
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(kSplit + ks) * 64u, Cu);
            esimd::barrier();
            if (ks == 0 && job.n_tok > 0) {
              for (int s = 1; s < kSplit; ++s) {
                Cg += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(s) * 64u);
                Cu += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kSplit + s) * 64u);
              }
              const esimd::simd<bf16, 16> act_b = esimd_hy41_swiglu16(Cg, Cu, ga.swiglu_limit);
              bf16 *a_base = ga.act_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(ga.moe_inter);
              esimd::block_store<bf16, 16>(a_base + static_cast<size_t>(tile * 16), act_b);
            }
            if (j + ga.n_slots < nj) esimd::barrier();
          }
        });
  });
  });
}

// Fused rows==1 Wave 2 IQ down + exact canonical ascending-j reduce directly into BF16 (-41 launches, 0 part_scratch traffic!)
// Grid: dn_tiles (96) WGs x 12 ESIMD threads (4 expert workers x kSplit=3, i_nb=6 -> 2 superblocks/thread = 1,152 threads, 0 dead WGs!)
template <int FmtId>
void submit_iq_dn_reduce1_bf16(sycl::queue &q, int max_jobs, const int32_t *n_jobs_dev,
                               int moe_hidden, int moe_inter,
                               const Hy41IqTablesDev &tables, const bf16 *act_scratch,
                               const Hy41IqBatchedJob *jobs_dev, bf16 *lat_out_bf16,
                               sycl::event ev_gu) {
  constexpr size_t kBlkU16 = (FmtId == 4) ? 55u : (FmtId == 3 ? 41u : 33u);
  constexpr int kExpW = 4;
  constexpr int kSplit = 3;
  constexpr int kWg = kExpW * kSplit;  // 12 threads/WG
  const uint64_t *grid = (FmtId == 4) ? tables.iq3s_bf16 : (FmtId == 3 ? tables.iq2s_bf16 : tables.iq2xxs_bf16);
  const int i_nb = moe_inter / 256;
  const int dn_tiles = moe_hidden / 16;
  const IqDnReduce1Bf16Args da{act_scratch, jobs_dev, n_jobs_dev, grid, tables.ksigns_128, lat_out_bf16,
                               max_jobs, moe_hidden, moe_inter};
  hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_gu);
    h.parallel_for<Hy41IqDnReduce1Bf16K<FmtId, StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(dn_tiles), static_cast<size_t>(kWg)),
                          sycl::range<2>(1, static_cast<size_t>(kWg))),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kWg * 16 * 4);  // 768 B
          esimd::slm_init<kSlmBytes>();
          const int tile = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(1));
          const int ew = tid / kSplit;  // 0..3
          const int ks = tid % kSplit;  // 0..2
          const int nj_raw = da.n_jobs_dev ? da.n_jobs_dev[0] : da.max_jobs;
          const int nj = (nj_raw < da.max_jobs) ? nj_raw : da.max_jobs;

          const int b_per = (i_nb + kSplit - 1) / kSplit;
          const int b0 = ks * b_per;
          const int b1 = (b0 + b_per < i_nb) ? (b0 + b_per) : i_nb;
          const size_t tile_u16 = static_cast<size_t>(i_nb) * (kBlkU16 * 16u);

          esimd::simd<float, 16> tot(0.0f);
          for (int w = 0; w < nj; w += kExpW) {
            const int j = w + ew;
            esimd::simd<float, 16> Cd(0.0f);
            if (j < nj && b0 < b1) {
              const Hy41IqBatchedJob job = da.jobs[j];
              if (job.n_tok > 0 && job.tok_pos[0] == 0) {
                const bf16 *a_base = da.act_in + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_inter);
                const uint16_t *d_tile = job.dn_soa16 + static_cast<size_t>(tile) * tile_u16;
                iq_xmx_accum_range<FmtId, 1, StreamL2>(d_tile, da.moe_inter, b0, b1, 1, a_base, nullptr, false,
                                             da.grid_bf16, da.ksigns_128, Cd);
              }
            }
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(tid) * 64u, Cd);
            esimd::barrier();
            if (tid == 0) {
              for (int e = 0; e < kExpW; ++e) {
                const int je = w + e;
                if (je < nj) {
                  const Hy41IqBatchedJob job = da.jobs[je];
                  if (job.n_tok > 0 && job.tok_pos[0] == 0) {
                    esimd::simd<float, 16> s = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(e * kSplit + 0) * 64u);
                    for (int k = 1; k < kSplit; ++k) {
                      s += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(e * kSplit + k) * 64u);
                    }
                    tot += s * job.tok_w[0];
                  }
                }
              }
            }
            if (w + kExpW < nj) esimd::barrier();
          }
          if (tid == 0) {
            esimd::block_store<bf16, 16>(da.out_bf16 + static_cast<size_t>(tile * 16), esimd::simd<bf16, 16>(tot));
          }
        });
  });
  });
}

void submit_iq_reduce_bf16_stage(sycl::queue &q, int total_rows, int max_jobs, const int32_t *n_jobs_dev,
                                 int moe_hidden, const Hy41IqBatchedJob *jobs_dev,
                                 const float *part_scratch, bf16 *lat_out_bf16,
                                 sycl::event ev_dn, int eff_cap, int out_row_stride = 0) {
  if (total_rows > 1 && moe_env_flag_on("XEN_HY41_ROUTE_MOE_V2", true)) {
    submit_moe_reduce_bf16_stage_slm<Hy41IqReduceBf16SlmK, Hy41IqBatchedJob>(
        q, total_rows, max_jobs, n_jobs_dev, moe_hidden, jobs_dev, part_scratch, lat_out_bf16, ev_dn, eff_cap, out_row_stride);
    return;
  }
  const int stride = (out_row_stride > 0) ? out_row_stride : moe_hidden;
  const IqReduceBf16Args a{jobs_dev, n_jobs_dev, part_scratch, lat_out_bf16, total_rows, max_jobs, moe_hidden, eff_cap, stride};
  const int n_tiles = moe_hidden / 16;
  constexpr int kWg = 16;
  const int g_tiles = ((n_tiles + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.depends_on(ev_dn);
    h.parallel_for<Hy41IqReduceBf16K>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(total_rows), static_cast<size_t>(g_tiles)),
                          sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int r = static_cast<int>(it.get_global_id(0));
          const int tile = static_cast<int>(it.get_global_id(1));
          const int o = tile * 16;
          if (r >= a.total_rows || o >= a.moe_hidden) return;
          const int nj_raw = a.n_jobs_dev ? a.n_jobs_dev[0] : a.max_jobs;
          const int nj = (nj_raw < a.max_jobs) ? nj_raw : a.max_jobs;
          esimd::simd<float, 16> sum(0.0f);
          for (int j = 0; j < nj; ++j) {
            const int nt = (a.jobs[j].n_tok < a.eff_cap) ? a.jobs[j].n_tok : a.eff_cap;
            for (int t = 0; t < nt; ++t) {
              if (a.jobs[j].tok_pos[t] == r) {
                sum += esimd::block_load<float, 16>(
                    a.part + (static_cast<size_t>(j) * 8u + static_cast<size_t>(t)) *
                                 static_cast<size_t>(a.moe_hidden) +
                    static_cast<size_t>(o));
              }
            }
          }
          esimd::block_store<bf16, 16>(
              a.out + static_cast<size_t>(r) * static_cast<size_t>(a.out_stride) + static_cast<size_t>(o),
              esimd::simd<bf16, 16>(sum));
        });
  });
}

template <int FmtId>
sycl::event dispatch_iq_gu(sycl::queue &q, int n_jobs, const int32_t *n_jobs_dev, int moe_hidden, int moe_inter,
                           const Hy41IqTablesDev &tables, const bf16 *lat_in,
                           const Hy41IqBatchedJob *jobs_dev, float swiglu_limit, bf16 *act_scratch, int m_cap) {
  if (m_cap <= 1) return submit_iq_gu_stage_m<FmtId, 1>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, tables, lat_in, jobs_dev, swiglu_limit, act_scratch);
  if (m_cap <= 4) return submit_iq_gu_stage_m<FmtId, 4>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, tables, lat_in, jobs_dev, swiglu_limit, act_scratch);
  return submit_iq_gu_stage_m<FmtId, 8>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, tables, lat_in, jobs_dev, swiglu_limit, act_scratch);
}

template <int FmtId>
sycl::event dispatch_iq_dn(sycl::queue &q, int n_jobs, const int32_t *n_jobs_dev, int moe_hidden, int moe_inter,
                           const Hy41IqTablesDev &tables, const bf16 *act_scratch,
                           const Hy41IqBatchedJob *jobs_dev, float *part_scratch, sycl::event ev_gu, int m_cap) {
  if (m_cap <= 1) return submit_iq_dn_stage_m<FmtId, 1>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, tables, act_scratch, jobs_dev, part_scratch, ev_gu);
  if (m_cap <= 4) return submit_iq_dn_stage_m<FmtId, 4>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, tables, act_scratch, jobs_dev, part_scratch, ev_gu);
  return submit_iq_dn_stage_m<FmtId, 8>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, tables, act_scratch, jobs_dev, part_scratch, ev_gu);
}

inline void dequant_int4_row_host(const uint32_t *pk, const uint16_t *sc, int cols, float *dst) {
  const int n_grp = cols / 128;
  for (int g = 0; g < n_grp; ++g) {
    const float s = host_bf16_to_f32(sc[g]);
    for (int w = 0; w < 16; ++w) {
      const uint32_t word = pk[g * 16 + w];
      for (int b = 0; b < 8; ++b) {
        dst[g * 128 + w * 8 + b] = static_cast<float>(static_cast<int>((word >> (4 * b)) & 0xFu) - 8) * s;
      }
    }
  }
}

// ===========================================================================
// PART 1B: Wave 1 INT4-g128 SOA-16 + Xe2 XMX DPAS + Intra-WG SLM Split-K (kSplit=2)
// ===========================================================================
template <int M, bool StreamL2> struct Hy41Int4XmxGuK;
template <int M, bool StreamL2> struct Hy41Int4XmxDnK;

// Exact zero-gather BF16 unpack + Xe2 XMX dpas<8, M> over INT4-g128 groups [g0, g1).
// Every integer in [-8..+7] has identically zero low 16 bits in IEEE-754 FP32, so
// (fe_u32 >> 16) | fo_u32 produces 100% bit-exact VNNI-2 BF16 pairs in 4 ALU ops!
template <int M, bool StreamL2>
SYCL_ESIMD_FUNCTION inline void int4_xmx_accum_range(const uint32_t *tile_pk, const bf16 *tile_sc,
                                                     int cols, int g0, int g1, int nt,
                                                     const bf16 *x_base, const int32_t *tok_pos,
                                                     bool use_tok_pos,
                                                     esimd::simd<float, M * 16> &C) {
  const bf16 *x_ptrs[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const int mt = (m < nt) ? m : 0;
    const int r = use_tok_pos ? tok_pos[mt] : mt;
    x_ptrs[m] = x_base + static_cast<size_t>(r) * static_cast<size_t>(cols) + (static_cast<size_t>(g0) << 7);
  }

  const uint32_t *gpk = tile_pk + (static_cast<size_t>(g0) << 8);
  const bf16 *gsc = tile_sc + (static_cast<size_t>(g0) << 4);
  for (int g = g0; g < g1; ++g, gpk += 256, gsc += 16) {
    const esimd::simd<float, 16> sc16 = esimd::convert<float>(iq_stream_load<bf16, 16, StreamL2>(gsc));
    esimd::simd<float, M * 16> G(0.0f);

#pragma unroll
    for (int qb = 0; qb < 4; ++qb) {
      // 256B single-burst `.st.uc` load covers 2 DPAS steps (4x fewer LSC weight ops!) + 64B full-line A load!
      esimd::simd<uint32_t, 64> w64 = iq_stream_load<uint32_t, 64, StreamL2>(gpk + static_cast<size_t>(qb) * 64u);
      esimd::simd<uint32_t, M * 8> Au0, Au1;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint32_t *xp = reinterpret_cast<const uint32_t *>(x_ptrs[m] + qb * 32);
        esimd::simd<uint32_t, 16> xm = esimd::block_load<uint32_t, 16>(xp);
        Au0.template select<8, 1>(m * 8) = xm.select<8, 1>(0).read();
        Au1.template select<8, 1>(m * 8) = xm.select<8, 1>(8).read();
      }
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const esimd::simd<uint32_t, 16> w0 = w64.select<16, 1>(sub * 32 + 0).read();
        const esimd::simd<uint32_t, 16> w1 = w64.select<16, 1>(sub * 32 + 16).read();
        esimd::simd<uint32_t, 128> Bu32;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          esimd::simd<float, 16> fe = esimd::convert<float>(esimd::simd<int32_t, 16>((w0 >> (8 * q)) & 0xFu) - 8);
          esimd::simd<float, 16> fo = esimd::convert<float>(esimd::simd<int32_t, 16>((w0 >> (8 * q + 4)) & 0xFu) - 8);
          Bu32.select<16, 1>(q * 16) = (fe.bit_cast_view<uint32_t>() >> 16) | fo.bit_cast_view<uint32_t>();
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          esimd::simd<float, 16> fe = esimd::convert<float>(esimd::simd<int32_t, 16>((w1 >> (8 * q)) & 0xFu) - 8);
          esimd::simd<float, 16> fo = esimd::convert<float>(esimd::simd<int32_t, 16>((w1 >> (8 * q + 4)) & 0xFu) - 8);
          Bu32.select<16, 1>((q + 4) * 16) = (fe.bit_cast_view<uint32_t>() >> 16) | fo.bit_cast_view<uint32_t>();
        }
        G = xmx::dpas<8, M, float, float, bf16, bf16>(
            G, Bu32.bit_cast_view<bf16>().read(),
            ((sub == 0) ? Au0 : Au1).template bit_cast_view<bf16>().read());
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      C.template select<16, 1>(m * 16) += G.template select<16, 1>(m * 16) * sc16;
      x_ptrs[m] += 128;
    }
  }
}


// Direct zero-Bu32 SIMD-16 FMA accumulator for M=1 INT4-g128 SOA-16 (exact FP32, 0 DPAS packing overhead, 0 spills!):
// Uses algebra: sum_k (u_k - 8) * x_k = sum_k (u_k * x_k) - 8 * sum_k x_k (eliminates 128 subtractions/group!).
template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline void int4_m1_direct_accum_range(const uint32_t *tile_pk, const bf16 *tile_sc,
                                                           int cols, int g0, int g1,
                                                           const bf16 *x_row,
                                                           esimd::simd<float, 16> &C) {
  (void)cols;
  const uint32_t *gpk = tile_pk + (static_cast<size_t>(g0) << 8);
  const bf16 *gsc = tile_sc + (static_cast<size_t>(g0) << 4);
  const bf16 *xg = x_row + (static_cast<size_t>(g0) << 7);
  for (int g = g0; g < g1; ++g, gpk += 256, gsc += 16, xg += 128) {
    const esimd::simd<float, 16> sc16 = esimd::convert<float>(iq_stream_load<bf16, 16, StreamL2>(gsc));
    esimd::simd<float, 16> G(0.0f);
    float x_sum = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      // 256B single-burst `.st.uc` weight load + 64B full cache-line activation load (4x fewer LSC loads!)
      esimd::simd<uint32_t, 64> pw64 = iq_stream_load<uint32_t, 64, StreamL2>(gpk + static_cast<size_t>(q) * 64u);
      esimd::simd<float, 32> xf32 = esimd::block_load<bf16, 32>(xg + q * 32);
      esimd::simd<float, 16> s16 = xf32.select<16, 1>(0) + xf32.select<16, 1>(16);
      esimd::simd<float, 8> s8 = s16.select<8, 1>(0) + s16.select<8, 1>(8);
      esimd::simd<float, 4> s4 = s8.select<4, 1>(0) + s8.select<4, 1>(4);
      x_sum += (static_cast<float>(s4[0]) + static_cast<float>(s4[1])) +
               (static_cast<float>(s4[2]) + static_cast<float>(s4[3]));
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const esimd::simd<uint32_t, 16> pw = pw64.select<16, 1>(sub * 16).read();
        const int xb = sub * 8;
        G += esimd::convert<float>(pw & 0xFu) * static_cast<float>(xf32[xb + 0]);
        G += esimd::convert<float>((pw >> 4) & 0xFu) * static_cast<float>(xf32[xb + 1]);
        G += esimd::convert<float>((pw >> 8) & 0xFu) * static_cast<float>(xf32[xb + 2]);
        G += esimd::convert<float>((pw >> 12) & 0xFu) * static_cast<float>(xf32[xb + 3]);
        G += esimd::convert<float>((pw >> 16) & 0xFu) * static_cast<float>(xf32[xb + 4]);
        G += esimd::convert<float>((pw >> 20) & 0xFu) * static_cast<float>(xf32[xb + 5]);
        G += esimd::convert<float>((pw >> 24) & 0xFu) * static_cast<float>(xf32[xb + 6]);
        G += esimd::convert<float>(pw >> 28) * static_cast<float>(xf32[xb + 7]);
      }
    }
    C += (G - 8.0f * x_sum) * sc16;
  }
}

// Direct 128-GRF SIMD-16 FMA accumulator for M=2 INT4-g128 SOA-16 (1 weight read per 2 tokens, 0 Bu32/DPAS register bloat!)
template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline void int4_m2_direct_accum_range(const uint32_t *tile_pk, const bf16 *tile_sc,
                                                           int cols, int g0, int g1,
                                                           const bf16 *x_row0, const bf16 *x_row1,
                                                           esimd::simd<float, 16> &C0, esimd::simd<float, 16> &C1) {
  (void)cols;
  const uint32_t *gpk = tile_pk + (static_cast<size_t>(g0) << 8);
  const bf16 *gsc = tile_sc + (static_cast<size_t>(g0) << 4);
  const bf16 *xg0 = x_row0 + (static_cast<size_t>(g0) << 7);
  const bf16 *xg1 = x_row1 + (static_cast<size_t>(g0) << 7);
  for (int g = g0; g < g1; ++g, gpk += 256, gsc += 16, xg0 += 128, xg1 += 128) {
    const esimd::simd<float, 16> sc16 = esimd::convert<float>(iq_stream_load<bf16, 16, StreamL2>(gsc));
    esimd::simd<float, 16> G0(0.0f), G1(0.0f);
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      // 256B single-burst `.st.uc` weight load + 64B full cache-line activation loads (4x fewer LSC loads!)
      esimd::simd<uint32_t, 64> pw64 = iq_stream_load<uint32_t, 64, StreamL2>(gpk + static_cast<size_t>(q) * 64u);
      esimd::simd<float, 32> xf0 = esimd::block_load<bf16, 32>(xg0 + q * 32);
      esimd::simd<float, 32> xf1 = esimd::block_load<bf16, 32>(xg1 + q * 32);
      esimd::simd<float, 16> a16 = xf0.select<16, 1>(0) + xf0.select<16, 1>(16);
      esimd::simd<float, 8> a8 = a16.select<8, 1>(0) + a16.select<8, 1>(8);
      esimd::simd<float, 4> a4 = a8.select<4, 1>(0) + a8.select<4, 1>(4);
      s0 += (static_cast<float>(a4[0]) + static_cast<float>(a4[1])) + (static_cast<float>(a4[2]) + static_cast<float>(a4[3]));
      esimd::simd<float, 16> b16 = xf1.select<16, 1>(0) + xf1.select<16, 1>(16);
      esimd::simd<float, 8> b8 = b16.select<8, 1>(0) + b16.select<8, 1>(8);
      esimd::simd<float, 4> b4 = b8.select<4, 1>(0) + b8.select<4, 1>(4);
      s1 += (static_cast<float>(b4[0]) + static_cast<float>(b4[1])) + (static_cast<float>(b4[2]) + static_cast<float>(b4[3]));
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const esimd::simd<uint32_t, 16> pw = pw64.select<16, 1>(sub * 16).read();
        const int xb = sub * 8;
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
          const esimd::simd<float, 16> fv = (nb == 7) ? esimd::convert<float>(pw >> 28)
                                                      : esimd::convert<float>((pw >> (4 * nb)) & 0xFu);
          G0 += fv * static_cast<float>(xf0[xb + nb]);
          G1 += fv * static_cast<float>(xf1[xb + nb]);
        }
      }
    }
    C0 += (G0 - 8.0f * s0) * sc16;
    C1 += (G1 - 8.0f * s1) * sc16;
  }
}

template <int kSplit, bool StreamL2> struct Hy41Int4GuDirectMultiK;
template <int kSplit, bool StreamL2> struct Hy41Int4DnDirectMultiK;

// 128-GRF High-Occupancy Direct-FMA Multi-Row (rows=2..8) INT4-g128 Gate+Up+SwiGLU!
// Eliminates the 256-GRF register cliff of Hy41Int4XmxGuK<8> (421->900 GB/s on nt=1, 270->550+ GB/s on nt=2..8!).
template <int kSplit = 4>
sycl::event submit_int4_gu_direct_multi(sycl::queue &q, int n_jobs, const int32_t *n_jobs_dev,
                                        int moe_hidden, int moe_inter, const bf16 *lat_in,
                                        const Hy41Int4BatchedJob *jobs_dev, float swiglu_limit,
                                        bf16 *act_scratch, int m_cap) {
  const int h_ng = moe_hidden / 128;
  const int gu_tiles = moe_inter / 16;
  const int cap = (m_cap < 8) ? m_cap : 8;
  const int n_slots = (n_jobs_dev != nullptr && n_jobs > 32) ? 32 : n_jobs;
  const Int4BatchedGuArgs ga{lat_in, jobs_dev, n_jobs_dev, act_scratch, n_jobs, moe_hidden, moe_inter, swiglu_limit};
  return hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41Int4GuDirectMultiK<kSplit, StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_slots) * static_cast<size_t>(gu_tiles), static_cast<size_t>(kSplit)),
                          sycl::range<2>(1, static_cast<size_t>(kSplit))),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          // SLM: 4 buffers (Cg0, Cu0, Cg1, Cu1) x kSplit x 16 F32 = 1,024 B at kSplit=4!
          constexpr uint32_t kSlmBytes = static_cast<uint32_t>(4 * kSplit * 16 * 4);
          esimd::slm_init<kSlmBytes>();
          const int gidx = static_cast<int>(it.get_group(0));
          const int slot = gidx / gu_tiles;
          const int tile = gidx % gu_tiles;
          const int ks = static_cast<int>(it.get_local_id(1));
          const int nj_raw = ga.n_jobs_dev ? ga.n_jobs_dev[0] : ga.n_jobs;
          const int nj = (nj_raw < ga.n_jobs) ? nj_raw : ga.n_jobs;
          if (slot >= nj) return;

          const int g_per = (h_ng + kSplit - 1) / kSplit;
          const int g0 = ks * g_per;
          const int g1 = (g0 + g_per < h_ng) ? (g0 + g_per) : h_ng;
          const size_t tile_pk_u32 = static_cast<size_t>(h_ng) * 256u;
          const size_t tile_sc_b16 = static_cast<size_t>(h_ng) * 16u;

          for (int j = slot; j < nj; j += n_slots) {
            const Hy41Int4BatchedJob job = ga.jobs[j];
            const int nt = (job.n_tok < cap) ? job.n_tok : cap;
            if (nt <= 0) continue;
            bf16 *a_base = ga.act_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(ga.moe_inter);
            const uint32_t *g_pk = job.gu_packed + static_cast<size_t>(tile) * tile_pk_u32;
            const bf16 *g_sc = job.gu_scale + static_cast<size_t>(tile) * tile_sc_b16;
            const uint32_t *u_pk = job.gu_packed + static_cast<size_t>(tile + gu_tiles) * tile_pk_u32;
            const bf16 *u_sc = job.gu_scale + static_cast<size_t>(tile + gu_tiles) * tile_sc_b16;

            for (int m0 = 0; m0 < nt; m0 += 2) {
              const bool pair = (m0 + 1 < nt);
              esimd::simd<float, 16> cg0(0.0f), cu0(0.0f), cg1(0.0f), cu1(0.0f);
              if (g0 < g1) {
                const bf16 *xr0 = ga.lat_in + static_cast<size_t>(job.tok_pos[m0]) * static_cast<size_t>(ga.moe_hidden);
                if (pair) {
                  const bf16 *xr1 = ga.lat_in + static_cast<size_t>(job.tok_pos[m0 + 1]) * static_cast<size_t>(ga.moe_hidden);
                  int4_m2_direct_accum_range<StreamL2>(g_pk, g_sc, ga.moe_hidden, g0, g1, xr0, xr1, cg0, cg1);
                  int4_m2_direct_accum_range<StreamL2>(u_pk, u_sc, ga.moe_hidden, g0, g1, xr0, xr1, cu0, cu1);
                } else {
                  int4_m1_direct_accum_range<StreamL2>(g_pk, g_sc, ga.moe_hidden, g0, g1, xr0, cg0);
                  int4_m1_direct_accum_range<StreamL2>(u_pk, u_sc, ga.moe_hidden, g0, g1, xr0, cu0);
                }
              }
              esimd::slm_block_store<float, 16>(static_cast<uint32_t>(0 * kSplit + ks) * 64u, cg0);
              esimd::slm_block_store<float, 16>(static_cast<uint32_t>(1 * kSplit + ks) * 64u, cu0);
              if (pair) {
                esimd::slm_block_store<float, 16>(static_cast<uint32_t>(2 * kSplit + ks) * 64u, cg1);
                esimd::slm_block_store<float, 16>(static_cast<uint32_t>(3 * kSplit + ks) * 64u, cu1);
              }
              esimd::barrier();
              if (ks == 0) {
                for (int s = 1; s < kSplit; ++s) {
                  cg0 += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(0 * kSplit + s) * 64u);
                  cu0 += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(1 * kSplit + s) * 64u);
                }
                esimd::block_store<bf16, 16>(
                    a_base + static_cast<size_t>(m0) * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(tile * 16),
                    esimd_hy41_swiglu16(cg0, cu0, ga.swiglu_limit));
                if (pair) {
                  for (int s = 1; s < kSplit; ++s) {
                    cg1 += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(2 * kSplit + s) * 64u);
                    cu1 += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(3 * kSplit + s) * 64u);
                  }
                  esimd::block_store<bf16, 16>(
                      a_base + static_cast<size_t>(m0 + 1) * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(tile * 16),
                      esimd_hy41_swiglu16(cg1, cu1, ga.swiglu_limit));
                }
              }
              if (m0 + 2 < nt || j + n_slots < nj) esimd::barrier();
            }
          }
        });
  });
  });
}

template <int kSplit = 4>
sycl::event submit_int4_dn_direct_multi(sycl::queue &q, int n_jobs, const int32_t *n_jobs_dev,
                                        int moe_hidden, int moe_inter,
                                        const bf16 *act_scratch, const Hy41Int4BatchedJob *jobs_dev,
                                        float *part_scratch, sycl::event ev_gu, int m_cap) {
  const int i_ng = moe_inter / 128;
  const int dn_tiles = moe_hidden / 16;
  const int cap = (m_cap < 8) ? m_cap : 8;
  const int n_slots = (n_jobs_dev != nullptr && n_jobs > 32) ? 32 : n_jobs;
  const Int4BatchedDnArgs da{act_scratch, jobs_dev, n_jobs_dev, part_scratch, n_jobs, moe_hidden, moe_inter};
  return hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_gu);
    h.parallel_for<Hy41Int4DnDirectMultiK<kSplit, StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_slots) * static_cast<size_t>(dn_tiles), static_cast<size_t>(kSplit)),
                          sycl::range<2>(1, static_cast<size_t>(kSplit))),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          constexpr uint32_t kSlmBytes = static_cast<uint32_t>(2 * kSplit * 16 * 4);  // 512 B at kSplit=4
          esimd::slm_init<kSlmBytes>();
          const int gidx = static_cast<int>(it.get_group(0));
          const int slot = gidx / dn_tiles;
          const int tile = gidx % dn_tiles;
          const int ks = static_cast<int>(it.get_local_id(1));
          const int nj_raw = da.n_jobs_dev ? da.n_jobs_dev[0] : da.n_jobs;
          const int nj = (nj_raw < da.n_jobs) ? nj_raw : da.n_jobs;
          if (slot >= nj) return;

          const int g_per = (i_ng + kSplit - 1) / kSplit;
          const int g0 = ks * g_per;
          const int g1 = (g0 + g_per < i_ng) ? (g0 + g_per) : i_ng;
          const size_t tile_pk_u32 = static_cast<size_t>(i_ng) * 256u;
          const size_t tile_sc_b16 = static_cast<size_t>(i_ng) * 16u;

          for (int j = slot; j < nj; j += n_slots) {
            const Hy41Int4BatchedJob job = da.jobs[j];
            const int nt = (job.n_tok < cap) ? job.n_tok : cap;
            if (nt <= 0) continue;
            const bf16 *a_base = da.act_in + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_inter);
            float *p_base = da.part_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_hidden);
            const uint32_t *d_pk = job.dn_packed + static_cast<size_t>(tile) * tile_pk_u32;
            const bf16 *d_sc = job.dn_scale + static_cast<size_t>(tile) * tile_sc_b16;

            for (int m0 = 0; m0 < nt; m0 += 2) {
              const bool pair = (m0 + 1 < nt);
              esimd::simd<float, 16> cd0(0.0f), cd1(0.0f);
              if (g0 < g1) {
                const bf16 *ar0 = a_base + static_cast<size_t>(m0) * static_cast<size_t>(da.moe_inter);
                if (pair) {
                  const bf16 *ar1 = a_base + static_cast<size_t>(m0 + 1) * static_cast<size_t>(da.moe_inter);
                  int4_m2_direct_accum_range<StreamL2>(d_pk, d_sc, da.moe_inter, g0, g1, ar0, ar1, cd0, cd1);
                } else {
                  int4_m1_direct_accum_range<StreamL2>(d_pk, d_sc, da.moe_inter, g0, g1, ar0, cd0);
                }
              }
              esimd::slm_block_store<float, 16>(static_cast<uint32_t>(0 * kSplit + ks) * 64u, cd0);
              if (pair) {
                esimd::slm_block_store<float, 16>(static_cast<uint32_t>(1 * kSplit + ks) * 64u, cd1);
              }
              esimd::barrier();
              if (ks == 0) {
                for (int s = 1; s < kSplit; ++s) {
                  cd0 += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(0 * kSplit + s) * 64u);
                }
                esimd::block_store<float, 16>(
                    p_base + static_cast<size_t>(m0) * static_cast<size_t>(da.moe_hidden) + static_cast<size_t>(tile * 16),
                    cd0 * job.tok_w[m0]);
                if (pair) {
                  for (int s = 1; s < kSplit; ++s) {
                    cd1 += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(1 * kSplit + s) * 64u);
                  }
                  esimd::block_store<float, 16>(
                      p_base + static_cast<size_t>(m0 + 1) * static_cast<size_t>(da.moe_hidden) + static_cast<size_t>(tile * 16),
                      cd1 * job.tok_w[m0 + 1]);
                }
              }
              if (m0 + 2 < nt || j + n_slots < nj) esimd::barrier();
            }
          }
        });
  });
  });
}

struct Int4GuCompact1Args {
  const bf16 *lat_in;
  const Hy41Int4BatchedJob *jobs;
  const int32_t *n_jobs_dev;
  bf16 *act_out;
  int max_jobs;
  int n_slots;
  int moe_hidden;
  int moe_inter;
  float swiglu_limit;
};
static_assert(sizeof(Int4GuCompact1Args) <= 64, "compact INT4 gu1 ESIMD payload");

struct Int4DnReduce1Bf16Args {
  const bf16 *act_in;
  const Hy41Int4BatchedJob *jobs;
  const int32_t *n_jobs_dev;
  bf16 *out_bf16;
  int max_jobs;
  int moe_hidden;
  int moe_inter;
};
static_assert(sizeof(Int4DnReduce1Bf16Args) <= 64, "compact INT4 dn+reduce1 ESIMD payload");

template <bool DirectM1, int kSplit, bool StreamL2> struct Hy41Int4GuCompact1K;
template <bool DirectM1, int kSplit, bool StreamL2> struct Hy41Int4DnReduce1Bf16K;

// High-occupancy compact rows==1 INT4-g128 SOA-16 gate_up + SwiGLU:
// kSplit=4 or 6 (3 or 2 groups/thread @ H=1536 -> 2x-3x more active threads!) + compact n_slots=min(max_jobs,8) strided loop!
template <bool DirectM1, int kSplit = 4>
sycl::event submit_int4_gu_compact1(sycl::queue &q, int max_jobs, const int32_t *n_jobs_dev,
                                    int moe_hidden, int moe_inter,
                                    const bf16 *lat_in, const Hy41Int4BatchedJob *jobs_dev,
                                    float swiglu_limit, bf16 *act_scratch) {
  const int h_ng = moe_hidden / 128;
  const int gu_tiles = moe_inter / 16;
  const int n_slots = (max_jobs < 8) ? max_jobs : 8;
  const Int4GuCompact1Args ga{lat_in, jobs_dev, n_jobs_dev, act_scratch, max_jobs, n_slots, moe_hidden, moe_inter, swiglu_limit};
  return hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41Int4GuCompact1K<DirectM1, kSplit, StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_slots) * static_cast<size_t>(gu_tiles), static_cast<size_t>(kSplit)),
                          sycl::range<2>(1, static_cast<size_t>(kSplit))),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          constexpr uint32_t kSlmBytes = static_cast<uint32_t>(2 * kSplit * 16 * 4);  // 512 B
          esimd::slm_init<kSlmBytes>();
          const int gidx = static_cast<int>(it.get_group(0));
          const int slot = gidx / gu_tiles;
          const int tile = gidx % gu_tiles;
          const int ks = static_cast<int>(it.get_local_id(1));
          const int nj_raw = ga.n_jobs_dev ? ga.n_jobs_dev[0] : ga.max_jobs;
          const int nj = (nj_raw < ga.max_jobs) ? nj_raw : ga.max_jobs;
          if (slot >= nj) return;

          const int g_per = (h_ng + kSplit - 1) / kSplit;
          const int g0 = ks * g_per;
          const int g1 = (g0 + g_per < h_ng) ? (g0 + g_per) : h_ng;
          const size_t tile_pk_u32 = static_cast<size_t>(h_ng) * 256u;
          const size_t tile_sc_b16 = static_cast<size_t>(h_ng) * 16u;

          // All 4 threads in WG share uniform (slot, nj, n_slots) -> 100% uniform barriers!
          for (int j = slot; j < nj; j += ga.n_slots) {
            const Hy41Int4BatchedJob job = ga.jobs[j];
            esimd::simd<float, 16> Cg(0.0f), Cu(0.0f);
            if (job.n_tok > 0 && g0 < g1) {
              const bf16 *x_row = ga.lat_in + static_cast<size_t>(job.tok_pos[0]) * static_cast<size_t>(ga.moe_hidden);
              if constexpr (DirectM1) {
                int4_m1_direct_accum_range<StreamL2>(job.gu_packed + static_cast<size_t>(tile) * tile_pk_u32,
                                           job.gu_scale + static_cast<size_t>(tile) * tile_sc_b16,
                                           ga.moe_hidden, g0, g1, x_row, Cg);
                int4_m1_direct_accum_range<StreamL2>(job.gu_packed + static_cast<size_t>(tile + gu_tiles) * tile_pk_u32,
                                           job.gu_scale + static_cast<size_t>(tile + gu_tiles) * tile_sc_b16,
                                           ga.moe_hidden, g0, g1, x_row, Cu);
              } else {
                int4_xmx_accum_range<1, StreamL2>(job.gu_packed + static_cast<size_t>(tile) * tile_pk_u32,
                                        job.gu_scale + static_cast<size_t>(tile) * tile_sc_b16,
                                        ga.moe_hidden, g0, g1, 1, ga.lat_in, job.tok_pos, true, Cg);
                int4_xmx_accum_range<1, StreamL2>(job.gu_packed + static_cast<size_t>(tile + gu_tiles) * tile_pk_u32,
                                        job.gu_scale + static_cast<size_t>(tile + gu_tiles) * tile_sc_b16,
                                        ga.moe_hidden, g0, g1, 1, ga.lat_in, job.tok_pos, true, Cu);
              }
            }
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(ks) * 64u, Cg);
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(kSplit + ks) * 64u, Cu);
            esimd::barrier();
            if (ks == 0 && job.n_tok > 0) {
              for (int s = 1; s < kSplit; ++s) {
                Cg += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(s) * 64u);
                Cu += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kSplit + s) * 64u);
              }
              const esimd::simd<bf16, 16> act_b = esimd_hy41_swiglu16(Cg, Cu, ga.swiglu_limit);
              bf16 *a_base = ga.act_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(ga.moe_inter);
              esimd::block_store<bf16, 16>(a_base + static_cast<size_t>(tile * 16), act_b);
            }
            if (j + ga.n_slots < nj) esimd::barrier();
          }
        });
  });
  });
}

// Fused rows==1 INT4-g128 SOA-16 down + exact canonical ascending-j reduce directly into BF16 (-41 launches, 0 part_scratch traffic!)
// Grid: dn_tiles (96) WGs x 16 ESIMD threads (4 expert workers x kSplit=4 = 1,536 threads, ZERO dead WGs!)
template <bool DirectM1, int kSplit = 4>
void submit_int4_dn_reduce1_bf16(sycl::queue &q, int max_jobs, const int32_t *n_jobs_dev,
                                 int moe_hidden, int moe_inter,
                                 const bf16 *act_scratch, const Hy41Int4BatchedJob *jobs_dev,
                                 bf16 *lat_out_bf16, sycl::event ev_gu) {
  constexpr int kExpW = 4;
  constexpr int kWg = kExpW * kSplit;  // 16 or 24 threads/WG
  const int i_ng = moe_inter / 128;
  const int dn_tiles = moe_hidden / 16;
  const Int4DnReduce1Bf16Args da{act_scratch, jobs_dev, n_jobs_dev, lat_out_bf16, max_jobs, moe_hidden, moe_inter};
  hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_gu);
    h.parallel_for<Hy41Int4DnReduce1Bf16K<DirectM1, kSplit, StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(dn_tiles), static_cast<size_t>(kWg)),
                          sycl::range<2>(1, static_cast<size_t>(kWg))),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kWg * 16 * 4);  // 1024 B or 1536 B
          esimd::slm_init<kSlmBytes>();
          const int tile = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(1));
          const int ew = tid / kSplit;  // 0..3
          const int ks = tid % kSplit;  // 0..kSplit-1
          const int nj_raw = da.n_jobs_dev ? da.n_jobs_dev[0] : da.max_jobs;
          const int nj = (nj_raw < da.max_jobs) ? nj_raw : da.max_jobs;

          const int g_per = (i_ng + kSplit - 1) / kSplit;
          const int g0 = ks * g_per;
          const int g1 = (g0 + g_per < i_ng) ? (g0 + g_per) : i_ng;
          const size_t tile_pk_u32 = static_cast<size_t>(i_ng) * 256u;
          const size_t tile_sc_b16 = static_cast<size_t>(i_ng) * 16u;

          esimd::simd<float, 16> tot(0.0f);
          for (int w = 0; w < nj; w += kExpW) {
            const int j = w + ew;
            esimd::simd<float, 16> Cd(0.0f);
            if (j < nj && g0 < g1) {
              const Hy41Int4BatchedJob job = da.jobs[j];
              if (job.n_tok > 0 && job.tok_pos[0] == 0) {
                const bf16 *a_base = da.act_in + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_inter);
                if constexpr (DirectM1) {
                  int4_m1_direct_accum_range<StreamL2>(job.dn_packed + static_cast<size_t>(tile) * tile_pk_u32,
                                             job.dn_scale + static_cast<size_t>(tile) * tile_sc_b16,
                                             da.moe_inter, g0, g1, a_base, Cd);
                } else {
                  int4_xmx_accum_range<1, StreamL2>(job.dn_packed + static_cast<size_t>(tile) * tile_pk_u32,
                                          job.dn_scale + static_cast<size_t>(tile) * tile_sc_b16,
                                          da.moe_inter, g0, g1, 1, a_base, nullptr, false, Cd);
                }
              }
            }
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(tid) * 64u, Cd);
            esimd::barrier();
            if (tid == 0) {
              for (int e = 0; e < kExpW; ++e) {
                const int je = w + e;
                if (je < nj) {
                  const Hy41Int4BatchedJob job = da.jobs[je];
                  if (job.n_tok > 0 && job.tok_pos[0] == 0) {
                    esimd::simd<float, 16> s = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(e * kSplit + 0) * 64u);
                    for (int k = 1; k < kSplit; ++k) {
                      s += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(e * kSplit + k) * 64u);
                    }
                    tot += s * job.tok_w[0];
                  }
                }
              }
            }
            if (w + kExpW < nj) esimd::barrier();
          }
          if (tid == 0) {
            esimd::block_store<bf16, 16>(da.out_bf16 + static_cast<size_t>(tile * 16), esimd::simd<bf16, 16>(tot));
          }
        });
  });
  });
}

template <int M>
sycl::event submit_int4_xmx_gu_stage_m(sycl::queue &q, int n_jobs, const int32_t *n_jobs_dev,
                                       int moe_hidden, int moe_inter,
                                       const bf16 *lat_in, const Hy41Int4BatchedJob *jobs_dev,
                                       float swiglu_limit, bf16 *act_scratch) {
  constexpr int kSplit = 2;
  const int h_ng = moe_hidden / 128;
  const int gu_tiles = moe_inter / 16;
  const int n_slots = (n_jobs_dev != nullptr && n_jobs > 64) ? 64 : n_jobs;
  const Int4BatchedGuArgs ga{lat_in, jobs_dev, n_jobs_dev, act_scratch, n_jobs, moe_hidden, moe_inter, swiglu_limit};
  return hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41Int4XmxGuK<M, StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_slots) * static_cast<size_t>(gu_tiles), static_cast<size_t>(kSplit)),
                          sycl::range<2>(1, static_cast<size_t>(kSplit))),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          constexpr uint32_t kSliceFloats = static_cast<uint32_t>(M * 16);
          constexpr uint32_t kSlmBytes = static_cast<uint32_t>(2 * kSplit) * kSliceFloats * 4u;
          esimd::slm_init<kSlmBytes>();

          const int gidx = static_cast<int>(it.get_group(0));
          const int slot = gidx / gu_tiles;
          const int tile = gidx % gu_tiles;
          const int ks = static_cast<int>(it.get_local_id(1));
          const int nj_raw = ga.n_jobs_dev ? ga.n_jobs_dev[0] : ga.n_jobs;
          const int nj = (nj_raw < ga.n_jobs) ? nj_raw : ga.n_jobs;
          if (slot >= nj) return;

          const int g_per = (h_ng + kSplit - 1) / kSplit;
          const int g0 = ks * g_per;
          const int g1 = (g0 + g_per < h_ng) ? (g0 + g_per) : h_ng;
          const size_t tile_pk_u32 = static_cast<size_t>(h_ng) * 256u;
          const size_t tile_sc_b16 = static_cast<size_t>(h_ng) * 16u;

          for (int j = slot; j < nj; j += n_slots) {
            const Hy41Int4BatchedJob job = ga.jobs[j];
            const int nt = (job.n_tok < M) ? job.n_tok : M;
            if (nt <= 0) continue;

            if constexpr (M > 1) {
              if (nt == 1) {
                esimd::simd<float, 16> cg1(0.0f), cu1(0.0f);
                if (g0 < g1) {
                  const bf16 *x_row = ga.lat_in + static_cast<size_t>(job.tok_pos[0]) * static_cast<size_t>(ga.moe_hidden);
                  int4_m1_direct_accum_range<StreamL2>(job.gu_packed + static_cast<size_t>(tile) * tile_pk_u32,
                                             job.gu_scale + static_cast<size_t>(tile) * tile_sc_b16,
                                             ga.moe_hidden, g0, g1, x_row, cg1);
                  int4_m1_direct_accum_range<StreamL2>(job.gu_packed + static_cast<size_t>(tile + gu_tiles) * tile_pk_u32,
                                             job.gu_scale + static_cast<size_t>(tile + gu_tiles) * tile_sc_b16,
                                             ga.moe_hidden, g0, g1, x_row, cu1);
                }
                esimd::slm_block_store<float, 16>(static_cast<uint32_t>(ks) * 64u, cg1);
                esimd::slm_block_store<float, 16>(static_cast<uint32_t>(kSplit + ks) * 64u, cu1);
                esimd::barrier();
                if (ks == 0) {
                  for (int s = 1; s < kSplit; ++s) {
                    cg1 += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(s) * 64u);
                    cu1 += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(kSplit + s) * 64u);
                  }
                  bf16 *a_base = ga.act_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(ga.moe_inter);
                  esimd::block_store<bf16, 16>(a_base + static_cast<size_t>(tile * 16),
                                               esimd_hy41_swiglu16(cg1, cu1, ga.swiglu_limit));
                }
                if (j + n_slots < nj) esimd::barrier();
                continue;
              }
            }

            esimd::simd<float, M * 16> Cg(0.0f);
            if (g0 < g1) {
              int4_xmx_accum_range<M, StreamL2>(job.gu_packed + static_cast<size_t>(tile) * tile_pk_u32,
                                      job.gu_scale + static_cast<size_t>(tile) * tile_sc_b16,
                                      ga.moe_hidden, g0, g1, nt, ga.lat_in, job.tok_pos, true, Cg);
            }
            esimd::slm_block_store<float, M * 16>(static_cast<uint32_t>(ks) * kSliceFloats * 4u, Cg);

            esimd::simd<float, M * 16> Cu(0.0f);
            if (g0 < g1) {
              int4_xmx_accum_range<M, StreamL2>(job.gu_packed + static_cast<size_t>(tile + gu_tiles) * tile_pk_u32,
                                      job.gu_scale + static_cast<size_t>(tile + gu_tiles) * tile_sc_b16,
                                      ga.moe_hidden, g0, g1, nt, ga.lat_in, job.tok_pos, true, Cu);
            }
            esimd::slm_block_store<float, M * 16>(static_cast<uint32_t>(kSplit + ks) * kSliceFloats * 4u, Cu);
            esimd::barrier();

            if (ks == 0) {
              for (int s = 1; s < kSplit; ++s) {
                Cg += esimd::slm_block_load<float, M * 16>(static_cast<uint32_t>(s) * kSliceFloats * 4u);
                Cu += esimd::slm_block_load<float, M * 16>(static_cast<uint32_t>(kSplit + s) * kSliceFloats * 4u);
              }
              bf16 *a_base = ga.act_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(ga.moe_inter);
              for (int m = 0; m < nt; ++m) {
                const esimd::simd<float, 16> g16 = Cg.template select<16, 1>(m * 16);
                const esimd::simd<float, 16> u16 = Cu.template select<16, 1>(m * 16);
                const esimd::simd<bf16, 16> act_b = esimd_hy41_swiglu16(g16, u16, ga.swiglu_limit);
                esimd::block_store<bf16, 16>(
                    a_base + static_cast<size_t>(m) * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(tile * 16),
                    act_b);
              }
            }
            if (j + n_slots < nj) esimd::barrier();
          }
        });
  });
  });
}

template <int M>
sycl::event submit_int4_xmx_dn_stage_m(sycl::queue &q, int n_jobs, const int32_t *n_jobs_dev,
                                       int moe_hidden, int moe_inter,
                                       const bf16 *act_scratch, const Hy41Int4BatchedJob *jobs_dev,
                                       float *part_scratch, sycl::event ev_gu) {
  constexpr int kSplit = 2;
  const int i_ng = moe_inter / 128;
  const int dn_tiles = moe_hidden / 16;
  const int n_slots = (n_jobs_dev != nullptr && n_jobs > 64) ? 64 : n_jobs;
  const Int4BatchedDnArgs da{act_scratch, jobs_dev, n_jobs_dev, part_scratch, n_jobs, moe_hidden, moe_inter};
  return hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_gu);
    h.parallel_for<Hy41Int4XmxDnK<M, StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_slots) * static_cast<size_t>(dn_tiles), static_cast<size_t>(kSplit)),
                          sycl::range<2>(1, static_cast<size_t>(kSplit))),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          constexpr uint32_t kSliceFloats = static_cast<uint32_t>(M * 16);
          constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kSplit) * kSliceFloats * 4u;
          esimd::slm_init<kSlmBytes>();

          const int gidx = static_cast<int>(it.get_group(0));
          const int slot = gidx / dn_tiles;
          const int tile = gidx % dn_tiles;
          const int ks = static_cast<int>(it.get_local_id(1));
          const int nj_raw = da.n_jobs_dev ? da.n_jobs_dev[0] : da.n_jobs;
          const int nj = (nj_raw < da.n_jobs) ? nj_raw : da.n_jobs;
          if (slot >= nj) return;

          const int g_per = (i_ng + kSplit - 1) / kSplit;
          const int g0 = ks * g_per;
          const int g1 = (g0 + g_per < i_ng) ? (g0 + g_per) : i_ng;
          const size_t tile_pk_u32 = static_cast<size_t>(i_ng) * 256u;
          const size_t tile_sc_b16 = static_cast<size_t>(i_ng) * 16u;

          for (int j = slot; j < nj; j += n_slots) {
            const Hy41Int4BatchedJob job = da.jobs[j];
            const int nt = (job.n_tok < M) ? job.n_tok : M;
            if (nt <= 0) continue;

            const bf16 *a_base = da.act_in + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_inter);
            if constexpr (M > 1) {
              if (nt == 1) {
                esimd::simd<float, 16> cd1(0.0f);
                if (g0 < g1) {
                  int4_m1_direct_accum_range<StreamL2>(job.dn_packed + static_cast<size_t>(tile) * tile_pk_u32,
                                             job.dn_scale + static_cast<size_t>(tile) * tile_sc_b16,
                                             da.moe_inter, g0, g1, a_base, cd1);
                }
                esimd::slm_block_store<float, 16>(static_cast<uint32_t>(ks) * 64u, cd1);
                esimd::barrier();
                if (ks == 0) {
                  for (int s = 1; s < kSplit; ++s) {
                    cd1 += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(s) * 64u);
                  }
                  float *p_base = da.part_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_hidden);
                  esimd::block_store<float, 16>(p_base + static_cast<size_t>(tile * 16), cd1 * job.tok_w[0]);
                }
                if (j + n_slots < nj) esimd::barrier();
                continue;
              }
            }

            esimd::simd<float, M * 16> Cd(0.0f);
            if (g0 < g1) {
              int4_xmx_accum_range<M, StreamL2>(job.dn_packed + static_cast<size_t>(tile) * tile_pk_u32,
                                      job.dn_scale + static_cast<size_t>(tile) * tile_sc_b16,
                                      da.moe_inter, g0, g1, nt, a_base, nullptr, false, Cd);
            }
            esimd::slm_block_store<float, M * 16>(static_cast<uint32_t>(ks) * kSliceFloats * 4u, Cd);
            esimd::barrier();

            if (ks == 0) {
              for (int s = 1; s < kSplit; ++s) {
                Cd += esimd::slm_block_load<float, M * 16>(static_cast<uint32_t>(s) * kSliceFloats * 4u);
              }
              float *p_base = da.part_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_hidden);
              for (int m = 0; m < nt; ++m) {
                const esimd::simd<float, 16> out16 = Cd.template select<16, 1>(m * 16) * job.tok_w[m];
                esimd::block_store<float, 16>(
                    p_base + static_cast<size_t>(m) * static_cast<size_t>(da.moe_hidden) + static_cast<size_t>(tile * 16),
                    out16);
              }
            }
            if (j + n_slots < nj) esimd::barrier();
          }
        });
  });
  });
}

sycl::event dispatch_int4_xmx_gu(sycl::queue &q, int n_jobs, const int32_t *n_jobs_dev,
                                 int moe_hidden, int moe_inter, const bf16 *lat_in,
                                 const Hy41Int4BatchedJob *jobs_dev, float swiglu_limit,
                                 bf16 *act_scratch, int m_cap) {
  static const bool use_multi_direct = moe_env_flag_on("XEN_HY41_MOE_MULTI_DIRECT", true);
  if (use_multi_direct && m_cap > 1) {
    return submit_int4_gu_direct_multi<4>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, jobs_dev, swiglu_limit, act_scratch, m_cap);
  }
  if (m_cap <= 1) return submit_int4_xmx_gu_stage_m<1>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, jobs_dev, swiglu_limit, act_scratch);
  if (m_cap <= 4) return submit_int4_xmx_gu_stage_m<4>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, jobs_dev, swiglu_limit, act_scratch);
  return submit_int4_xmx_gu_stage_m<8>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, jobs_dev, swiglu_limit, act_scratch);
}

sycl::event dispatch_int4_xmx_dn(sycl::queue &q, int n_jobs, const int32_t *n_jobs_dev,
                                 int moe_hidden, int moe_inter, const bf16 *act_scratch,
                                 const Hy41Int4BatchedJob *jobs_dev, float *part_scratch,
                                 sycl::event ev_gu, int m_cap) {
  static const bool use_multi_direct = moe_env_flag_on("XEN_HY41_MOE_MULTI_DIRECT", true);
  if (use_multi_direct && m_cap > 1) {
    return submit_int4_dn_direct_multi<4>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, jobs_dev, part_scratch, ev_gu, m_cap);
  }
  if (m_cap <= 1) return submit_int4_xmx_dn_stage_m<1>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, jobs_dev, part_scratch, ev_gu);
  if (m_cap <= 4) return submit_int4_xmx_dn_stage_m<4>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, jobs_dev, part_scratch, ev_gu);
  return submit_int4_xmx_dn_stage_m<8>(q, n_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, jobs_dev, part_scratch, ev_gu);
}

}  // namespace

void repack_hy41_int4_soa16(const uint32_t *pk_in, const uint16_t *sc_in,
                            int n_exp, int out_dim, int cols,
                            uint32_t *pk_out, uint16_t *sc_out) {
  if (n_exp <= 0 || out_dim <= 0 || cols <= 0) return;
  if ((out_dim % 16) != 0 || (cols % 128) != 0) {
    throw std::invalid_argument("repack_hy41_int4_soa16: out_dim%16==0 and cols%128==0 required");
  }
  const int n_tiles = out_dim / 16;
  const int n_grp = cols / 128;
  const size_t k_u32 = static_cast<size_t>(cols / 8);
  for (int e = 0; e < n_exp; ++e) {
    const uint32_t *epk_in = pk_in + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * k_u32;
    const uint16_t *esc_in = sc_in + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * static_cast<size_t>(n_grp);
    uint32_t *epk_out = pk_out + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * k_u32;
    uint16_t *esc_out = sc_out + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * static_cast<size_t>(n_grp);
    for (int t = 0; t < n_tiles; ++t) {
      uint32_t *tpk = epk_out + static_cast<size_t>(t) * static_cast<size_t>(n_grp) * 256u;
      uint16_t *tsc = esc_out + static_cast<size_t>(t) * static_cast<size_t>(n_grp) * 16u;
      for (int g = 0; g < n_grp; ++g) {
        for (int l = 0; l < 16; ++l) {
          const int row = t * 16 + l;
          tsc[static_cast<size_t>(g) * 16u + static_cast<size_t>(l)] =
              esc_in[static_cast<size_t>(row) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)];
          const uint32_t *src_w = epk_in + static_cast<size_t>(row) * k_u32 + static_cast<size_t>(g) * 16u;
          for (int w = 0; w < 16; ++w) {
            tpk[(static_cast<size_t>(g) * 16u + static_cast<size_t>(w)) * 16u + static_cast<size_t>(l)] = src_w[w];
          }
        }
      }
    }
  }
}

void k_hy41_moe_int4_soa16_xmx_batched_esimd(sycl::queue &q, int total_rows, int n_jobs,
                                             int moe_hidden, int moe_inter,
                                             const bf16 *lat_in, const Hy41Int4BatchedJob *jobs_dev,
                                             float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                             float *lat_out_f32, bool zero_out, int max_nt_hint) {
  if (total_rows <= 0) return;
  sycl::event ev_zero;
  bool has_zero = false;
  if (zero_out) {
    ev_zero = q.memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
    has_zero = true;
  }
  if (n_jobs <= 0) return;
  if ((moe_hidden % 128) != 0 || (moe_inter % 128) != 0) {
    throw std::invalid_argument("k_hy41_moe_int4_soa16_xmx_batched_esimd: dims must be multiples of 128");
  }
  if (max_nt_hint > 8) {
    throw std::invalid_argument("hy41_moe_esimd: max_nt_hint > 8 requires prefill path, not batched M<=8 kernel");
  }
  const int hint = (max_nt_hint > 0) ? max_nt_hint : 8;
  const int m_cap = (hint <= 1) ? 1 : (hint <= 4 ? 4 : 8);
  sycl::event ev_gu = dispatch_int4_xmx_gu(q, n_jobs, nullptr, moe_hidden, moe_inter, lat_in, jobs_dev, swiglu_limit, act_scratch, m_cap);
  sycl::event ev_dn = dispatch_int4_xmx_dn(q, n_jobs, nullptr, moe_hidden, moe_inter, act_scratch, jobs_dev, part_scratch, ev_gu, m_cap);
  submit_int4_reduce_stage(q, total_rows, n_jobs, moe_hidden, jobs_dev, part_scratch, lat_out_f32, ev_dn, has_zero, ev_zero, m_cap);
}

void k_hy41_moe_int4_soa16_xmx_batched_esimd_bf16(sycl::queue &q, int total_rows, int max_jobs,
                                                  const int32_t *n_jobs_dev, int moe_hidden, int moe_inter,
                                                  const bf16 *lat_in, const Hy41Int4BatchedJob *jobs_dev,
                                                  float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                                  bf16 *lat_out_bf16, int max_nt_hint, int out_row_stride) {
  if (total_rows <= 0 || max_jobs <= 0) return;
  if ((moe_hidden % 128) != 0 || (moe_inter % 128) != 0) {
    throw std::invalid_argument("k_hy41_moe_int4_soa16_xmx_batched_esimd_bf16: dims must be multiples of 128");
  }
  if (max_nt_hint > 8) {
    throw std::invalid_argument("hy41_moe_esimd: max_nt_hint > 8 requires prefill path, not batched M<=8 kernel");
  }
  const int hint = (max_nt_hint > 0) ? max_nt_hint : 8;
  const int m_cap = (hint <= 1) ? 1 : (hint <= 4 ? 4 : 8);
  static const bool use_moe_v2 = moe_env_flag_on("XEN_HY41_ROUTE_MOE_V2", true);
  static const bool use_m1_direct = moe_env_flag_on("XEN_HY41_MOE_M1_DIRECT", true);
  static const bool use_ksplit6 = moe_env_flag_on("XEN_HY41_MOE_KSPLIT6", false);
  if (use_moe_v2 && total_rows == 1 && m_cap == 1) {
    if (use_ksplit6) {
      if (use_m1_direct) {
        sycl::event ev_gu = submit_int4_gu_compact1<true, 6>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, jobs_dev, swiglu_limit, act_scratch);
        submit_int4_dn_reduce1_bf16<true, 6>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, jobs_dev, lat_out_bf16, ev_gu);
      } else {
        sycl::event ev_gu = submit_int4_gu_compact1<false, 6>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, jobs_dev, swiglu_limit, act_scratch);
        submit_int4_dn_reduce1_bf16<false, 6>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, jobs_dev, lat_out_bf16, ev_gu);
      }
    } else {
      if (use_m1_direct) {
        sycl::event ev_gu = submit_int4_gu_compact1<true, 4>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, jobs_dev, swiglu_limit, act_scratch);
        submit_int4_dn_reduce1_bf16<true, 4>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, jobs_dev, lat_out_bf16, ev_gu);
      } else {
        sycl::event ev_gu = submit_int4_gu_compact1<false, 4>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, jobs_dev, swiglu_limit, act_scratch);
        submit_int4_dn_reduce1_bf16<false, 4>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, jobs_dev, lat_out_bf16, ev_gu);
      }
    }
    return;
  }
  sycl::event ev_gu = dispatch_int4_xmx_gu(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, jobs_dev, swiglu_limit, act_scratch, m_cap);
  sycl::event ev_dn = dispatch_int4_xmx_dn(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, jobs_dev, part_scratch, ev_gu, m_cap);
  submit_int4_reduce_bf16_stage(q, total_rows, max_jobs, n_jobs_dev, moe_hidden, jobs_dev, part_scratch, lat_out_bf16, ev_dn, m_cap, out_row_stride);
}

namespace {

}  // namespace

void k_hy41_moe_iq_batched_esimd(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden, int moe_inter,
                                 Hy41IqFmt fmt, const Hy41IqTablesDev &tables,
                                 const bf16 *lat_in, const Hy41IqBatchedJob *jobs_dev,
                                 float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                 float *lat_out_f32, bool zero_out, int max_nt_hint) {
  if (total_rows <= 0) return;
  sycl::event ev_zero;
  bool has_zero = false;
  if (zero_out) {
    ev_zero = q.memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
    has_zero = true;
  }
  if (n_jobs <= 0) return;
  if ((moe_hidden % 256) != 0 || (moe_inter % 256) != 0) {
    throw std::invalid_argument("k_hy41_moe_iq_batched_esimd: dims must be multiples of 256");
  }
  if (max_nt_hint > 8) {
    throw std::invalid_argument("hy41_moe_esimd: max_nt_hint > 8 requires prefill path, not batched M<=8 kernel");
  }
  const int hint = (max_nt_hint > 0) ? max_nt_hint : 8;
  const int m_cap = (hint <= 1) ? 1 : (hint <= 4 ? 4 : 8);
  sycl::event ev_gu, ev_dn;
  switch (fmt) {
    case Hy41IqFmt::iq3s:
      ev_gu = dispatch_iq_gu<4>(q, n_jobs, nullptr, moe_hidden, moe_inter, tables, lat_in, jobs_dev, swiglu_limit, act_scratch, m_cap);
      ev_dn = dispatch_iq_dn<4>(q, n_jobs, nullptr, moe_hidden, moe_inter, tables, act_scratch, jobs_dev, part_scratch, ev_gu, m_cap);
      break;
    case Hy41IqFmt::iq2s:
      ev_gu = dispatch_iq_gu<3>(q, n_jobs, nullptr, moe_hidden, moe_inter, tables, lat_in, jobs_dev, swiglu_limit, act_scratch, m_cap);
      ev_dn = dispatch_iq_dn<3>(q, n_jobs, nullptr, moe_hidden, moe_inter, tables, act_scratch, jobs_dev, part_scratch, ev_gu, m_cap);
      break;
    case Hy41IqFmt::iq2xxs:
      ev_gu = dispatch_iq_gu<1>(q, n_jobs, nullptr, moe_hidden, moe_inter, tables, lat_in, jobs_dev, swiglu_limit, act_scratch, m_cap);
      ev_dn = dispatch_iq_dn<1>(q, n_jobs, nullptr, moe_hidden, moe_inter, tables, act_scratch, jobs_dev, part_scratch, ev_gu, m_cap);
      break;
    default:
      throw std::invalid_argument("k_hy41_moe_iq_batched_esimd: unsupported format");
  }
  submit_iq_reduce_stage(q, total_rows, n_jobs, moe_hidden, jobs_dev, part_scratch, lat_out_f32, ev_dn, has_zero, ev_zero, m_cap);
}

// ===========================================================================
// PART 3: Unified Mixed-Matrix (gu_fmt, dn_fmt) Host Oracle & Device Dispatch
// ===========================================================================
void hy41_moe_mixed_host_ref(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                             Hy41MatrixFmt gu_fmt, Hy41MatrixFmt dn_fmt,
                             const uint16_t *lat_in_bf16,
                             const Hy41MixedHostJob *jobs, int n_jobs,
                             float *lat_out_f32, bool zero_out) {
  if (total_rows <= 0 || moe_hidden <= 0 || moe_inter <= 0 || (moe_hidden % 256) != 0 || (moe_inter % 256) != 0) {
    throw std::invalid_argument("hy41_moe_mixed_host_ref: dims must be multiples of 256");
  }
  if (zero_out) {
    std::memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
  }
  if (!jobs || n_jobs <= 0) return;

  const size_t h_u32 = static_cast<size_t>(moe_hidden / 8);
  const size_t h_grp = static_cast<size_t>(moe_hidden / 128);
  const size_t i_u32 = static_cast<size_t>(moe_inter / 8);
  const size_t i_grp = static_cast<size_t>(moe_inter / 128);
  const size_t gu_iq_rb = hy41_fmt_is_iq(gu_fmt) ? static_cast<size_t>(moe_hidden / 256) * hy41_iq_block_bytes(hy41_to_iq_fmt(gu_fmt)) : 0;
  const size_t dn_iq_rb = hy41_fmt_is_iq(dn_fmt) ? static_cast<size_t>(moe_inter / 256) * hy41_iq_block_bytes(hy41_to_iq_fmt(dn_fmt)) : 0;

  std::vector<float> w_row(static_cast<size_t>(std::max(moe_hidden, moe_inter)));
  std::vector<float> act(static_cast<size_t>(moe_inter));

  for (int j = 0; j < n_jobs; ++j) {
    const auto &jb = jobs[j];
    for (int t = 0; t < jb.n_tok; ++t) {
      const int r = jb.tok_pos[t];
      const float tw = jb.tok_w[t];
      const uint16_t *x_row = lat_in_bf16 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);

      for (int i = 0; i < moe_inter; ++i) {
        if (gu_fmt == Hy41MatrixFmt::int4) {
          dequant_int4_row_host(jb.gu_int4_packed + static_cast<size_t>(i) * h_u32,
                                jb.gu_int4_scale + static_cast<size_t>(i) * h_grp, moe_hidden, w_row.data());
        } else {
          dequant_hy41_iq_row_host(jb.gu_iq_raw + static_cast<size_t>(i) * gu_iq_rb,
                                   w_row.data(), moe_hidden, hy41_to_iq_fmt(gu_fmt));
        }
        double ga = 0.0;
        for (int c = 0; c < moe_hidden; ++c) ga += static_cast<double>(host_bf16_to_f32(x_row[c])) * w_row[static_cast<size_t>(c)];

        if (gu_fmt == Hy41MatrixFmt::int4) {
          dequant_int4_row_host(jb.gu_int4_packed + static_cast<size_t>(i + moe_inter) * h_u32,
                                jb.gu_int4_scale + static_cast<size_t>(i + moe_inter) * h_grp, moe_hidden, w_row.data());
        } else {
          dequant_hy41_iq_row_host(jb.gu_iq_raw + static_cast<size_t>(i + moe_inter) * gu_iq_rb,
                                   w_row.data(), moe_hidden, hy41_to_iq_fmt(gu_fmt));
        }
        double ua = 0.0;
        for (int c = 0; c < moe_hidden; ++c) ua += static_cast<double>(host_bf16_to_f32(x_row[c])) * w_row[static_cast<size_t>(c)];

        float g = static_cast<float>(ga), u = static_cast<float>(ua);
        if (g > swiglu_limit) g = swiglu_limit;
        if (u > swiglu_limit) u = swiglu_limit;
        if (u < -swiglu_limit) u = -swiglu_limit;
        const float a = (g / (1.0f + std::exp(-g))) * u;
        act[static_cast<size_t>(i)] = host_bf16_to_f32(host_f32_to_bf16_rne(a));
      }

      float *y_row = lat_out_f32 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);
      for (int o = 0; o < moe_hidden; ++o) {
        if (dn_fmt == Hy41MatrixFmt::int4) {
          dequant_int4_row_host(jb.dn_int4_packed + static_cast<size_t>(o) * i_u32,
                                jb.dn_int4_scale + static_cast<size_t>(o) * i_grp, moe_inter, w_row.data());
        } else {
          dequant_hy41_iq_row_host(jb.dn_iq_raw + static_cast<size_t>(o) * dn_iq_rb,
                                   w_row.data(), moe_inter, hy41_to_iq_fmt(dn_fmt));
        }
        double acc = 0.0;
        for (int c = 0; c < moe_inter; ++c) acc += static_cast<double>(act[static_cast<size_t>(c)]) * w_row[static_cast<size_t>(c)];
        y_row[o] += static_cast<float>(acc) * tw;
      }
    }
  }
}

void k_hy41_moe_mixed_batched_esimd(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden, int moe_inter,
                                    Hy41MatrixFmt gu_fmt, Hy41MatrixFmt dn_fmt,
                                    const Hy41IqTablesDev *tables, const bf16 *lat_in,
                                    const Hy41Int4BatchedJob *int4_jobs_dev, const Hy41IqBatchedJob *iq_jobs_dev,
                                    float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                    float *lat_out_f32, bool zero_out, int max_nt_hint, bool int4_soa16) {
  if (total_rows <= 0) return;
  sycl::event ev_zero;
  bool has_zero = false;
  if (zero_out) {
    ev_zero = q.memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
    has_zero = true;
  }
  if (n_jobs <= 0) return;
  if ((moe_hidden % 256) != 0 || (moe_inter % 256) != 0) {
    throw std::invalid_argument("k_hy41_moe_mixed_batched_esimd: dims must be multiples of 256");
  }
  const bool need_iq = hy41_fmt_is_iq(gu_fmt) || hy41_fmt_is_iq(dn_fmt);
  const bool need_int4 = (gu_fmt == Hy41MatrixFmt::int4) || (dn_fmt == Hy41MatrixFmt::int4);
  if (need_iq && (!tables || !iq_jobs_dev)) {
    throw std::invalid_argument("k_hy41_moe_mixed_batched_esimd: IQ tables/jobs required");
  }
  if (need_int4 && !int4_jobs_dev) {
    throw std::invalid_argument("k_hy41_moe_mixed_batched_esimd: INT4 jobs required");
  }
  if (max_nt_hint > 8) {
    throw std::invalid_argument("hy41_moe_esimd: max_nt_hint > 8 requires prefill path, not batched M<=8 kernel");
  }
  const int hint = (max_nt_hint > 0) ? max_nt_hint : 8;
  const int m_cap = (hint <= 1) ? 1 : (hint <= 4 ? 4 : 8);
  const int eff_cap = (need_iq || int4_soa16) ? m_cap : 8;

  sycl::event ev_gu;
  switch (gu_fmt) {
    case Hy41MatrixFmt::int4:
      ev_gu = int4_soa16
                  ? dispatch_int4_xmx_gu(q, n_jobs, nullptr, moe_hidden, moe_inter, lat_in, int4_jobs_dev, swiglu_limit, act_scratch, m_cap)
                  : submit_int4_gu_stage(q, n_jobs, nullptr, moe_hidden, moe_inter, lat_in, int4_jobs_dev, swiglu_limit, act_scratch, eff_cap);
      break;
    case Hy41MatrixFmt::iq3s:
      ev_gu = dispatch_iq_gu<4>(q, n_jobs, nullptr, moe_hidden, moe_inter, *tables, lat_in, iq_jobs_dev, swiglu_limit, act_scratch, eff_cap);
      break;
    case Hy41MatrixFmt::iq2s:
      ev_gu = dispatch_iq_gu<3>(q, n_jobs, nullptr, moe_hidden, moe_inter, *tables, lat_in, iq_jobs_dev, swiglu_limit, act_scratch, eff_cap);
      break;
    case Hy41MatrixFmt::iq2xxs:
      ev_gu = dispatch_iq_gu<1>(q, n_jobs, nullptr, moe_hidden, moe_inter, *tables, lat_in, iq_jobs_dev, swiglu_limit, act_scratch, eff_cap);
      break;
  }

  sycl::event ev_dn;
  switch (dn_fmt) {
    case Hy41MatrixFmt::int4:
      ev_dn = int4_soa16
                  ? dispatch_int4_xmx_dn(q, n_jobs, nullptr, moe_hidden, moe_inter, act_scratch, int4_jobs_dev, part_scratch, ev_gu, m_cap)
                  : submit_int4_dn_stage(q, n_jobs, nullptr, moe_hidden, moe_inter, act_scratch, int4_jobs_dev, part_scratch, ev_gu, eff_cap);
      break;
    case Hy41MatrixFmt::iq3s:
      ev_dn = dispatch_iq_dn<4>(q, n_jobs, nullptr, moe_hidden, moe_inter, *tables, act_scratch, iq_jobs_dev, part_scratch, ev_gu, eff_cap);
      break;
    case Hy41MatrixFmt::iq2s:
      ev_dn = dispatch_iq_dn<3>(q, n_jobs, nullptr, moe_hidden, moe_inter, *tables, act_scratch, iq_jobs_dev, part_scratch, ev_gu, eff_cap);
      break;
    case Hy41MatrixFmt::iq2xxs:
      ev_dn = dispatch_iq_dn<1>(q, n_jobs, nullptr, moe_hidden, moe_inter, *tables, act_scratch, iq_jobs_dev, part_scratch, ev_gu, eff_cap);
      break;
  }

  if (need_iq) {
    submit_iq_reduce_stage(q, total_rows, n_jobs, moe_hidden, iq_jobs_dev, part_scratch, lat_out_f32, ev_dn, has_zero, ev_zero, eff_cap);
  } else {
    submit_int4_reduce_stage(q, total_rows, n_jobs, moe_hidden, int4_jobs_dev, part_scratch, lat_out_f32, ev_dn, has_zero, ev_zero, eff_cap);
  }
}

void k_hy41_moe_mixed_batched_esimd_bf16(sycl::queue &q, int total_rows, int max_jobs,
                                         const int32_t *n_jobs_dev, int moe_hidden, int moe_inter,
                                         Hy41MatrixFmt gu_fmt, Hy41MatrixFmt dn_fmt,
                                         const Hy41IqTablesDev *tables, const bf16 *lat_in,
                                         const Hy41Int4BatchedJob *int4_jobs_dev, const Hy41IqBatchedJob *iq_jobs_dev,
                                         float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                         bf16 *lat_out_bf16, int max_nt_hint, bool int4_soa16,
                                         int out_row_stride) {
  if (total_rows <= 0 || max_jobs <= 0) return;
  if ((moe_hidden % 256) != 0 || (moe_inter % 256) != 0) {
    throw std::invalid_argument("k_hy41_moe_mixed_batched_esimd_bf16: dims must be multiples of 256");
  }
  const bool need_iq = hy41_fmt_is_iq(gu_fmt) || hy41_fmt_is_iq(dn_fmt);
  const bool need_int4 = (gu_fmt == Hy41MatrixFmt::int4) || (dn_fmt == Hy41MatrixFmt::int4);
  if (need_iq && (!tables || !iq_jobs_dev)) {
    throw std::invalid_argument("k_hy41_moe_mixed_batched_esimd_bf16: IQ tables/jobs required");
  }
  if (need_int4 && !int4_jobs_dev) {
    throw std::invalid_argument("k_hy41_moe_mixed_batched_esimd_bf16: INT4 jobs required");
  }
  if (max_nt_hint > 8) {
    throw std::invalid_argument("hy41_moe_esimd: max_nt_hint > 8 requires prefill path, not batched M<=8 kernel");
  }
  const int hint = (max_nt_hint > 0) ? max_nt_hint : 8;
  const int m_cap = (hint <= 1) ? 1 : (hint <= 4 ? 4 : 8);
  const int eff_cap = (need_iq || int4_soa16) ? m_cap : 8;

  static const bool use_moe_v2 = moe_env_flag_on("XEN_HY41_ROUTE_MOE_V2", true);
  static const bool use_m1_direct = moe_env_flag_on("XEN_HY41_MOE_M1_DIRECT", true);
  const bool fused1 = use_moe_v2 && (total_rows == 1) && (m_cap == 1) && (!need_int4 || int4_soa16);

  sycl::event ev_gu;
  switch (gu_fmt) {
    case Hy41MatrixFmt::int4:
      if (fused1 && int4_soa16) {
        ev_gu = use_m1_direct
                    ? submit_int4_gu_compact1<true>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, int4_jobs_dev, swiglu_limit, act_scratch)
                    : submit_int4_gu_compact1<false>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, int4_jobs_dev, swiglu_limit, act_scratch);
      } else {
        ev_gu = int4_soa16
                    ? dispatch_int4_xmx_gu(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, int4_jobs_dev, swiglu_limit, act_scratch, m_cap)
                    : submit_int4_gu_stage(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, lat_in, int4_jobs_dev, swiglu_limit, act_scratch, eff_cap);
      }
      break;
    case Hy41MatrixFmt::iq3s:
      ev_gu = fused1 ? submit_iq_gu_compact1<4>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, *tables, lat_in, iq_jobs_dev, swiglu_limit, act_scratch)
                     : dispatch_iq_gu<4>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, *tables, lat_in, iq_jobs_dev, swiglu_limit, act_scratch, eff_cap);
      break;
    case Hy41MatrixFmt::iq2s:
      ev_gu = fused1 ? submit_iq_gu_compact1<3>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, *tables, lat_in, iq_jobs_dev, swiglu_limit, act_scratch)
                     : dispatch_iq_gu<3>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, *tables, lat_in, iq_jobs_dev, swiglu_limit, act_scratch, eff_cap);
      break;
    case Hy41MatrixFmt::iq2xxs:
      ev_gu = fused1 ? submit_iq_gu_compact1<1>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, *tables, lat_in, iq_jobs_dev, swiglu_limit, act_scratch)
                     : dispatch_iq_gu<1>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, *tables, lat_in, iq_jobs_dev, swiglu_limit, act_scratch, eff_cap);
      break;
  }

  if (fused1) {
    switch (dn_fmt) {
      case Hy41MatrixFmt::int4:
        if (use_m1_direct) {
          submit_int4_dn_reduce1_bf16<true>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, int4_jobs_dev, lat_out_bf16, ev_gu);
        } else {
          submit_int4_dn_reduce1_bf16<false>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, int4_jobs_dev, lat_out_bf16, ev_gu);
        }
        return;
      case Hy41MatrixFmt::iq3s:
        submit_iq_dn_reduce1_bf16<4>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, *tables, act_scratch, iq_jobs_dev, lat_out_bf16, ev_gu);
        return;
      case Hy41MatrixFmt::iq2s:
        submit_iq_dn_reduce1_bf16<3>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, *tables, act_scratch, iq_jobs_dev, lat_out_bf16, ev_gu);
        return;
      case Hy41MatrixFmt::iq2xxs:
        submit_iq_dn_reduce1_bf16<1>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, *tables, act_scratch, iq_jobs_dev, lat_out_bf16, ev_gu);
        return;
    }
  }

  sycl::event ev_dn;
  switch (dn_fmt) {
    case Hy41MatrixFmt::int4:
      ev_dn = int4_soa16
                  ? dispatch_int4_xmx_dn(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, int4_jobs_dev, part_scratch, ev_gu, m_cap)
                  : submit_int4_dn_stage(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, act_scratch, int4_jobs_dev, part_scratch, ev_gu, eff_cap);
      break;
    case Hy41MatrixFmt::iq3s:
      ev_dn = dispatch_iq_dn<4>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, *tables, act_scratch, iq_jobs_dev, part_scratch, ev_gu, eff_cap);
      break;
    case Hy41MatrixFmt::iq2s:
      ev_dn = dispatch_iq_dn<3>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, *tables, act_scratch, iq_jobs_dev, part_scratch, ev_gu, eff_cap);
      break;
    case Hy41MatrixFmt::iq2xxs:
      ev_dn = dispatch_iq_dn<1>(q, max_jobs, n_jobs_dev, moe_hidden, moe_inter, *tables, act_scratch, iq_jobs_dev, part_scratch, ev_gu, eff_cap);
      break;
  }

  if (need_iq) {
    submit_iq_reduce_bf16_stage(q, total_rows, max_jobs, n_jobs_dev, moe_hidden, iq_jobs_dev, part_scratch, lat_out_bf16, ev_dn, eff_cap, out_row_stride);
  } else {
    submit_int4_reduce_bf16_stage(q, total_rows, max_jobs, n_jobs_dev, moe_hidden, int4_jobs_dev, part_scratch, lat_out_bf16, ev_dn, eff_cap, out_row_stride);
  }
}


// ===========================================================================
// PART 4: M=16 Single-Read-Per-Expert Grouped XMX MoE Prefill (2x less DRAM!)
// ===========================================================================
template <bool StreamL2> struct Hy41Int4Pf16GuK;
template <bool StreamL2> struct Hy41Int4Pf16DnK;
struct Hy41Int4Pf16RedK;

struct Int4Pf16GuArgs {
  const bf16 *lat_in;
  const Hy41Int4PrefillJob *jobs;
  bf16 *act_out;
  int n_jobs;
  int moe_hidden;
  int moe_inter;
  float swiglu_limit;
};
static_assert(sizeof(Int4Pf16GuArgs) <= 64, "compact ESIMD payload");

struct Int4Pf16DnArgs {
  const bf16 *act_in;
  const Hy41Int4PrefillJob *jobs;
  float *part_out;
  int n_jobs;
  int moe_hidden;
  int moe_inter;
};
static_assert(sizeof(Int4Pf16DnArgs) <= 64, "compact ESIMD payload");

template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline void int4_xmx_accum_m16(
    const uint32_t *pk_tile, const bf16 *sc_tile, int cols, int n_grp,
    int nt, const bf16 *x_base, const int32_t *tok_pos, bool indexed_x,
    esimd::simd<float, 128> &C0, esimd::simd<float, 128> &C1) {
  const int nt0 = (nt < 8) ? nt : 8;
  const int nt1 = (nt > 8) ? (nt - 8) : 0;
  int32_t rows0[8], rows1[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int rm = (m < nt0) ? m : 0;
    rows0[m] = indexed_x ? tok_pos[rm] : rm;
  }
  if (nt1 > 0) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const int rm = 8 + ((m < nt1) ? m : 0);
      rows1[m] = indexed_x ? tok_pos[rm] : rm;
    }
  }
  for (int g = 0; g < n_grp; ++g) {
    const uint32_t *gp = pk_tile + static_cast<size_t>(g) * 256u;
    const esimd::simd<float, 16> sc = esimd::convert<float>(iq_stream_load<bf16, 16, StreamL2>(sc_tile + static_cast<size_t>(g) * 16u));
    esimd::simd<float, 128> gacc0(0.0f);
    esimd::simd<float, 128> gacc1(0.0f);
#pragma unroll
    for (int k_blk = 0; k_blk < 8; ++k_blk) {
      const esimd::simd<uint32_t, 16> w_lo = iq_stream_load<uint32_t, 16, StreamL2>(gp + static_cast<size_t>(k_blk * 2 + 0) * 16u);
      const esimd::simd<uint32_t, 16> w_hi = iq_stream_load<uint32_t, 16, StreamL2>(gp + static_cast<size_t>(k_blk * 2 + 1) * 16u);
      esimd::simd<uint32_t, 128> Bu32;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        esimd::simd<float, 16> fe = esimd::convert<float>(esimd::simd<int32_t, 16>((w_lo >> (8 * q)) & 0xFu) - 8);
        esimd::simd<float, 16> fo = esimd::convert<float>(esimd::simd<int32_t, 16>((w_lo >> (8 * q + 4)) & 0xFu) - 8);
        Bu32.select<16, 1>(q * 16) = (fe.bit_cast_view<uint32_t>() >> 16) | fo.bit_cast_view<uint32_t>();
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        esimd::simd<float, 16> fe = esimd::convert<float>(esimd::simd<int32_t, 16>((w_hi >> (8 * q)) & 0xFu) - 8);
        esimd::simd<float, 16> fo = esimd::convert<float>(esimd::simd<int32_t, 16>((w_hi >> (8 * q + 4)) & 0xFu) - 8);
        Bu32.select<16, 1>((4 + q) * 16) = (fe.bit_cast_view<uint32_t>() >> 16) | fo.bit_cast_view<uint32_t>();
      }
      const esimd::simd<bf16, 256> B = Bu32.bit_cast_view<bf16>().read();
      const int k_off = g * 128 + k_blk * 16;
      esimd::simd<uint32_t, 64> A0;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const uint32_t *xp = reinterpret_cast<const uint32_t *>(
            x_base + static_cast<size_t>(rows0[m]) * static_cast<size_t>(cols) + static_cast<size_t>(k_off));
        A0.select<8, 1>(m * 8) = esimd::block_load<uint32_t, 8>(xp);
      }
      gacc0 = xmx::dpas<8, 8, float, float, bf16, bf16>(gacc0, B, A0.bit_cast_view<bf16>().read());
      if (nt1 > 0) {
        esimd::simd<uint32_t, 64> A1;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          const uint32_t *xp = reinterpret_cast<const uint32_t *>(
              x_base + static_cast<size_t>(rows1[m]) * static_cast<size_t>(cols) + static_cast<size_t>(k_off));
          A1.select<8, 1>(m * 8) = esimd::block_load<uint32_t, 8>(xp);
        }
        gacc1 = xmx::dpas<8, 8, float, float, bf16, bf16>(gacc1, B, A1.bit_cast_view<bf16>().read());
      }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      C0.select<16, 1>(m * 16) += gacc0.select<16, 1>(m * 16) * sc;
    }
    if (nt1 > 0) {
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        C1.select<16, 1>(m * 16) += gacc1.select<16, 1>(m * 16) * sc;
      }
    }
  }
}

template <bool StreamL2> struct Hy41Int4Pf16GuS8K;
template <bool StreamL2> struct Hy41Int4Pf16DnS8K;
struct Hy41Int4Pf16RedBf16K;

SYCL_ESIMD_FUNCTION inline float esimd_hmax32_pf(esimd::simd<float, 32> v) {
  esimd::simd<float, 16> a = esimd::max<float>(v.select<16, 1>(0).read(), v.select<16, 1>(16).read());
  esimd::simd<float, 8> b = esimd::max<float>(a.select<8, 1>(0).read(), a.select<8, 1>(8).read());
  esimd::simd<float, 4> c = esimd::max<float>(b.select<4, 1>(0).read(), b.select<4, 1>(4).read());
  esimd::simd<float, 2> d = esimd::max<float>(c.select<2, 1>(0).read(), c.select<2, 1>(2).read());
  return (d[0] > d[1]) ? d[0] : d[1];
}

SYCL_ESIMD_FUNCTION inline void slm_quant_row_s8_128(
    const bf16 *xp, int m, uint32_t slm_sc_off) {
  const esimd::simd<float, 32> x0 = esimd::block_load<bf16, 32>(xp + 0);
  const esimd::simd<float, 32> x1 = esimd::block_load<bf16, 32>(xp + 32);
  const esimd::simd<float, 32> x2 = esimd::block_load<bf16, 32>(xp + 64);
  const esimd::simd<float, 32> x3 = esimd::block_load<bf16, 32>(xp + 96);
  const esimd::simd<float, 32> mx = esimd::max<float>(
      esimd::max<float>(esimd::abs(x0), esimd::abs(x1)),
      esimd::max<float>(esimd::abs(x2), esimd::abs(x3)));
  const float amax = esimd_hmax32_pf(mx);
  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
  const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
  esimd::simd<int8_t, 32> q0 = esimd::convert<int8_t>(
      esimd::max<float>(esimd::min<float>(esimd::rnde<float, 32>(x0 * inv), 127.0f), -127.0f));
  esimd::simd<int8_t, 32> q1 = esimd::convert<int8_t>(
      esimd::max<float>(esimd::min<float>(esimd::rnde<float, 32>(x1 * inv), 127.0f), -127.0f));
  esimd::simd<int8_t, 32> q2 = esimd::convert<int8_t>(
      esimd::max<float>(esimd::min<float>(esimd::rnde<float, 32>(x2 * inv), 127.0f), -127.0f));
  esimd::simd<int8_t, 32> q3 = esimd::convert<int8_t>(
      esimd::max<float>(esimd::min<float>(esimd::rnde<float, 32>(x3 * inv), 127.0f), -127.0f));
  const uint32_t m_off = static_cast<uint32_t>(m) * 32u;
  esimd::slm_block_store<uint8_t, 32>(0u * 512u + m_off, q0.bit_cast_view<uint8_t>().read());
  esimd::slm_block_store<uint8_t, 32>(1u * 512u + m_off, q1.bit_cast_view<uint8_t>().read());
  esimd::slm_block_store<uint8_t, 32>(2u * 512u + m_off, q2.bit_cast_view<uint8_t>().read());
  esimd::slm_block_store<uint8_t, 32>(3u * 512u + m_off, q3.bit_cast_view<uint8_t>().read());
  esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(slm_sc_off + static_cast<uint32_t>(m * 4)),
                               esimd::simd<float, 1>(sc));
}

SYCL_ESIMD_FUNCTION inline void slm_zero_row_s8_128(int m, uint32_t slm_sc_off) {
  const esimd::simd<uint8_t, 32> z(0u);
  const uint32_t m_off = static_cast<uint32_t>(m) * 32u;
  esimd::slm_block_store<uint8_t, 32>(0u * 512u + m_off, z);
  esimd::slm_block_store<uint8_t, 32>(1u * 512u + m_off, z);
  esimd::slm_block_store<uint8_t, 32>(2u * 512u + m_off, z);
  esimd::slm_block_store<uint8_t, 32>(3u * 512u + m_off, z);
  esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(slm_sc_off + static_cast<uint32_t>(m * 4)),
                               esimd::simd<float, 1>(0.0f));
}

template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline void int4_s4s8_group_accum(
    const uint32_t *gp, const bf16 *sc_ptr, int nt1,
    const esimd::simd<float, 16> &a_sc,
    esimd::simd<float, 128> &C0, esimd::simd<float, 128> &C1) {
  namespace xmx = esimd::xmx;
  esimd::simd<int32_t, 128> gacc0(0);
  esimd::simd<int32_t, 128> gacc1(0);
#pragma unroll
  for (int k_blk = 0; k_blk < 4; ++k_blk) {
    esimd::simd<uint32_t, 64> bw = iq_stream_load<uint32_t, 64, StreamL2>(gp + static_cast<size_t>(k_blk) * 64u) ^ 0x88888888u;
    const esimd::simd<uint8_t, 256> B = bw.bit_cast_view<uint8_t>().read();
    const esimd::simd<uint8_t, 256> A0 = esimd::slm_block_load<uint8_t, 256>(static_cast<uint32_t>(k_blk) * 512u);
    gacc0 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t,
                      xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 128, 256, 256>(gacc0, B, A0);
    if (nt1 > 0) {
      const esimd::simd<uint8_t, 256> A1 = esimd::slm_block_load<uint8_t, 256>(static_cast<uint32_t>(k_blk) * 512u + 256u);
      gacc1 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t,
                        xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 128, 256, 256>(gacc1, B, A1);
    }
  }
  const esimd::simd<float, 16> wsc = esimd::convert<float>(iq_stream_load<bf16, 16, StreamL2>(sc_ptr));
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    C0.select<16, 1>(m * 16) += esimd::convert<float>(gacc0.select<16, 1>(m * 16).read()) * (wsc * float(a_sc[m]));
  }
  if (nt1 > 0) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      C1.select<16, 1>(m * 16) += esimd::convert<float>(gacc1.select<16, 1>(m * 16).read()) * (wsc * float(a_sc[8 + m]));
    }
  }
}

static void submit_moe_reduce_bf16_pf16(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden,
                                        const Hy41Int4PrefillJob *jobs_dev, const float *part_scratch,
                                        bf16 *lat_out_bf16, sycl::event ev_dn, int out_row_stride) {
  constexpr int kWg = 256;
  constexpr uint32_t kMaxSlm = 64u;
  const int stride = (out_row_stride > 0) ? out_row_stride : moe_hidden;
  q.submit([&](sycl::handler &h) {
    h.depends_on(ev_dn);
    sycl::local_accessor<int32_t, 1> match_slot(sycl::range<1>(kMaxSlm), h);
    sycl::local_accessor<uint32_t, 1> match_cnt(sycl::range<1>(1), h);
    h.parallel_for<Hy41Int4Pf16RedBf16K>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_rows) * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
          const int r = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          if (tid == 0) match_cnt[0] = 0u;
          sycl::group_barrier(it.get_group());

          for (int j = tid; j < n_jobs; j += kWg) {
            const int nt = (jobs_dev[j].n_tok < 16) ? jobs_dev[j].n_tok : 16;
            for (int t = 0; t < nt; ++t) {
              if (jobs_dev[j].tok_pos[t] == r) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    cnt_ref(match_cnt[0]);
                const uint32_t idx = cnt_ref.fetch_add(1u);
                if (idx < kMaxSlm) match_slot[idx] = j * 16 + t;
              }
            }
          }
          sycl::group_barrier(it.get_group());

          bf16 *out_row = lat_out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(stride);
          const uint32_t cnt = match_cnt[0];
          if (cnt == 0u) {
            for (int o = tid; o < moe_hidden; o += kWg) out_row[o] = bf16(0.0f);
            return;
          }
          if (cnt <= kMaxSlm) {
            if (tid == 0) {
              for (uint32_t i = 1; i < cnt; ++i) {
                const int32_t key = match_slot[i];
                int32_t k = static_cast<int32_t>(i) - 1;
                while (k >= 0 && match_slot[static_cast<uint32_t>(k)] > key) {
                  match_slot[static_cast<uint32_t>(k + 1)] = match_slot[static_cast<uint32_t>(k)];
                  --k;
                }
                match_slot[static_cast<uint32_t>(k + 1)] = key;
              }
            }
            sycl::group_barrier(it.get_group());

            for (int o = tid; o < moe_hidden; o += kWg) {
              float sum = 0.0f;
              for (uint32_t m = 0; m < cnt; ++m) {
                sum += part_scratch[static_cast<size_t>(match_slot[m]) * static_cast<size_t>(moe_hidden) +
                                    static_cast<size_t>(o)];
              }
              out_row[o] = bf16(sum);
            }
          } else {
            for (int o = tid; o < moe_hidden; o += kWg) {
              float sum = 0.0f;
              for (int j = 0; j < n_jobs; ++j) {
                const int nt = (jobs_dev[j].n_tok < 16) ? jobs_dev[j].n_tok : 16;
                for (int t = 0; t < nt; ++t) {
                  if (jobs_dev[j].tok_pos[t] == r) {
                    sum += part_scratch[(static_cast<size_t>(j) * 16u + static_cast<size_t>(t)) *
                                            static_cast<size_t>(moe_hidden) +
                                        static_cast<size_t>(o)];
                  }
                }
              }
              out_row[o] = bf16(sum);
            }
          }
        });
  });
}

void k_hy41_moe_int4_soa16_prefill_xmx(sycl::queue &q, int total_rows, int n_jobs,
                                       int moe_hidden, int moe_inter,
                                       const bf16 *lat_in, const Hy41Int4PrefillJob *jobs_dev,
                                       float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                       float *lat_out_f32, bool zero_out,
                                       bf16 *lat_out_bf16, int out_row_stride) {
  if (total_rows <= 0) return;
  const bool direct_bf16 = (lat_out_bf16 != nullptr);
  sycl::event ev_zero;
  bool has_zero = false;
  if (!direct_bf16 && zero_out) {
    ev_zero = q.memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
    has_zero = true;
  }
  if (n_jobs <= 0) {
    if (direct_bf16) {
      // Zero all moe_hidden columns cleanly when a rank has 0 active experts
      const int stride = (out_row_stride > 0) ? out_row_stride : moe_hidden;
      q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_rows) * 256u), sycl::range<1>(256u)),
                       [=](sycl::nd_item<1> it) {
                         const int r = static_cast<int>(it.get_group(0));
                         const int tid = static_cast<int>(it.get_local_id(0));
                         bf16 *out_row = lat_out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(stride);
                         for (int o = tid; o < moe_hidden; o += 256) out_row[o] = bf16(0.0f);
                       });
      });
    }
    return;
  }
  const int n_tiles_gu = moe_inter / 16;
  const int n_tiles_dn = moe_hidden / 16;
  const int h_ng = moe_hidden / 128;
  const int i_ng = moe_inter / 128;

  static const bool use_s4s8 = []() {
    const char *v = std::getenv("XEN_HY41_MOE_PF_S8");
    if (!v || !*v) return true;
    return std::atoi(v) != 0;
  }();

  const Int4Pf16GuArgs ga{lat_in, jobs_dev, act_scratch, n_jobs, moe_hidden, moe_inter, swiglu_limit};
  const Int4Pf16DnArgs da{act_scratch, jobs_dev, part_scratch, n_jobs, moe_hidden, moe_inter};
  sycl::event ev_gu;
  sycl::event ev_dn;

  if (use_s4s8 && (n_tiles_gu % 8) == 0 && (n_tiles_dn % 8) == 0) {
    // Hardware s4 x s8 direct DPAS (400 TOPS, 0 nibble unpack!) + 8-way cooperative SLM A_s8 + fused gate+up!
    ev_gu = hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41Int4Pf16GuS8K<StreamL2>>(
          sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs), static_cast<size_t>(n_tiles_gu)),
                            sycl::range<2>(1, 8)),
          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            constexpr uint32_t kSlmScOff = 2048u;
            esimd::slm_init<kSlmScOff + 64u>();  // 2,112 B: [4 k_blks][16 rows][32 B] + 16 f32 scales
            const int j = static_cast<int>(it.get_global_id(0));
            const int tile = static_cast<int>(it.get_global_id(1));
            const int lt = static_cast<int>(it.get_local_id(1));  // 0..7
            const Hy41Int4PrefillJob job = ga.jobs[j];
            const int nt = (job.n_tok < 16) ? job.n_tok : 16;
            if (nt <= 0) return;
            const int nt1 = (nt > 8) ? (nt - 8) : 0;
            const size_t tile_pk_u32 = static_cast<size_t>(h_ng) * 256u;
            const size_t tile_sc_b16 = static_cast<size_t>(h_ng) * 16u;
            const size_t up_tile = static_cast<size_t>(tile + n_tiles_gu);
            const uint32_t *g_pk_base = job.gu_packed + static_cast<size_t>(tile) * tile_pk_u32;
            const bf16 *g_sc_base = job.gu_scale + static_cast<size_t>(tile) * tile_sc_b16;
            const uint32_t *u_pk_base = job.gu_packed + up_tile * tile_pk_u32;
            const bf16 *u_sc_base = job.gu_scale + up_tile * tile_sc_b16;

            esimd::simd<float, 128> Cg0(0.0f), Cg1(0.0f), Cu0(0.0f), Cu1(0.0f);
            for (int g = 0; g < h_ng; ++g) {
#pragma unroll
              for (int sub = 0; sub < 2; ++sub) {
                const int m = lt * 2 + sub;
                if (m < nt) {
                  const bf16 *xp = ga.lat_in + static_cast<size_t>(job.tok_pos[m]) * static_cast<size_t>(ga.moe_hidden) + g * 128;
                  slm_quant_row_s8_128(xp, m, kSlmScOff);
                } else {
                  slm_zero_row_s8_128(m, kSlmScOff);
                }
              }
              esimd::barrier();
              const esimd::simd<float, 16> a_sc = esimd::slm_block_load<float, 16>(kSlmScOff);
              int4_s4s8_group_accum<StreamL2>(g_pk_base + static_cast<size_t>(g) * 256u, g_sc_base + static_cast<size_t>(g) * 16u,
                                    nt1, a_sc, Cg0, Cg1);
              int4_s4s8_group_accum<StreamL2>(u_pk_base + static_cast<size_t>(g) * 256u, u_sc_base + static_cast<size_t>(g) * 16u,
                                    nt1, a_sc, Cu0, Cu1);
              if (g + 1 < h_ng) esimd::barrier();
            }

            bf16 *a_base = ga.act_out + static_cast<size_t>(j) * 16u * static_cast<size_t>(ga.moe_inter);
            const int nt0 = (nt < 8) ? nt : 8;
            for (int m = 0; m < nt0; ++m) {
              const esimd::simd<float, 16> act = esimd_hy41_swiglu16(
                  Cg0.select<16, 1>(m * 16), Cu0.select<16, 1>(m * 16), ga.swiglu_limit);
              esimd::block_store<bf16, 16>(a_base + static_cast<size_t>(m) * static_cast<size_t>(ga.moe_inter) + tile * 16,
                                           esimd::simd<bf16, 16>(act));
            }
            for (int m = 8; m < nt; ++m) {
              const int m1 = m - 8;
              const esimd::simd<float, 16> act = esimd_hy41_swiglu16(
                  Cg1.select<16, 1>(m1 * 16), Cu1.select<16, 1>(m1 * 16), ga.swiglu_limit);
              esimd::block_store<bf16, 16>(a_base + static_cast<size_t>(m) * static_cast<size_t>(ga.moe_inter) + tile * 16,
                                           esimd::simd<bf16, 16>(act));
            }
          });
    });
  });

    ev_dn = hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.depends_on(ev_gu);
      h.parallel_for<Hy41Int4Pf16DnS8K<StreamL2>>(
          sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs), static_cast<size_t>(n_tiles_dn)),
                            sycl::range<2>(1, 8)),
          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            constexpr uint32_t kSlmScOff = 2048u;
            esimd::slm_init<kSlmScOff + 64u>();
            const int j = static_cast<int>(it.get_global_id(0));
            const int tile = static_cast<int>(it.get_global_id(1));
            const int lt = static_cast<int>(it.get_local_id(1));  // 0..7
            const Hy41Int4PrefillJob job = da.jobs[j];
            const int nt = (job.n_tok < 16) ? job.n_tok : 16;
            if (nt <= 0) return;
            const int nt1 = (nt > 8) ? (nt - 8) : 0;
            const size_t tile_pk_u32 = static_cast<size_t>(i_ng) * 256u;
            const size_t tile_sc_b16 = static_cast<size_t>(i_ng) * 16u;
            const bf16 *a_base = da.act_in + static_cast<size_t>(j) * 16u * static_cast<size_t>(da.moe_inter);
            const uint32_t *d_pk_base = job.dn_packed + static_cast<size_t>(tile) * tile_pk_u32;
            const bf16 *d_sc_base = job.dn_scale + static_cast<size_t>(tile) * tile_sc_b16;

            esimd::simd<float, 128> Cd0(0.0f), Cd1(0.0f);
            for (int g = 0; g < i_ng; ++g) {
#pragma unroll
              for (int sub = 0; sub < 2; ++sub) {
                const int m = lt * 2 + sub;
                if (m < nt) {
                  const bf16 *xp = a_base + static_cast<size_t>(m) * static_cast<size_t>(da.moe_inter) + g * 128;
                  slm_quant_row_s8_128(xp, m, kSlmScOff);
                } else {
                  slm_zero_row_s8_128(m, kSlmScOff);
                }
              }
              esimd::barrier();
              const esimd::simd<float, 16> a_sc = esimd::slm_block_load<float, 16>(kSlmScOff);
              int4_s4s8_group_accum<StreamL2>(d_pk_base + static_cast<size_t>(g) * 256u, d_sc_base + static_cast<size_t>(g) * 16u,
                                    nt1, a_sc, Cd0, Cd1);
              if (g + 1 < i_ng) esimd::barrier();
            }

            float *p_base = da.part_out + static_cast<size_t>(j) * 16u * static_cast<size_t>(da.moe_hidden);
            const int nt0 = (nt < 8) ? nt : 8;
            for (int m = 0; m < nt0; ++m) {
              esimd::block_store<float, 16>(p_base + static_cast<size_t>(m) * static_cast<size_t>(da.moe_hidden) + tile * 16,
                                            Cd0.select<16, 1>(m * 16) * job.tok_w[m]);
            }
            for (int m = 8; m < nt; ++m) {
              esimd::block_store<float, 16>(p_base + static_cast<size_t>(m) * static_cast<size_t>(da.moe_hidden) + tile * 16,
                                            Cd1.select<16, 1>((m - 8) * 16) * job.tok_w[m]);
            }
          });
    });
  });
  } else {
    ev_gu = hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41Int4Pf16GuK<StreamL2>>(
          sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs), static_cast<size_t>(n_tiles_gu)),
                            sycl::range<2>(1, 1)),
          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            const int j = static_cast<int>(it.get_global_id(0));
            const int tile = static_cast<int>(it.get_global_id(1));
            const Hy41Int4PrefillJob job = ga.jobs[j];
            const int nt = (job.n_tok < 16) ? job.n_tok : 16;
            if (nt <= 0) return;
            const size_t tile_pk_u32 = static_cast<size_t>(h_ng) * 256u;
            const size_t tile_sc_b16 = static_cast<size_t>(h_ng) * 16u;
            const size_t up_tile = static_cast<size_t>(tile + n_tiles_gu);

            esimd::simd<float, 128> Cg0(0.0f), Cg1(0.0f), Cu0(0.0f), Cu1(0.0f);
            int4_xmx_accum_m16<StreamL2>(job.gu_packed + static_cast<size_t>(tile) * tile_pk_u32,
                               job.gu_scale + static_cast<size_t>(tile) * tile_sc_b16,
                               ga.moe_hidden, h_ng, nt, ga.lat_in, job.tok_pos, true, Cg0, Cg1);
            int4_xmx_accum_m16<StreamL2>(job.gu_packed + up_tile * tile_pk_u32,
                               job.gu_scale + up_tile * tile_sc_b16,
                               ga.moe_hidden, h_ng, nt, ga.lat_in, job.tok_pos, true, Cu0, Cu1);

            bf16 *a_base = ga.act_out + static_cast<size_t>(j) * 16u * static_cast<size_t>(ga.moe_inter);
            const int nt0 = (nt < 8) ? nt : 8;
            for (int m = 0; m < nt0; ++m) {
              const esimd::simd<float, 16> act = esimd_hy41_swiglu16(
                  Cg0.select<16, 1>(m * 16), Cu0.select<16, 1>(m * 16), ga.swiglu_limit);
              esimd::block_store<bf16, 16>(a_base + static_cast<size_t>(m) * static_cast<size_t>(ga.moe_inter) + tile * 16,
                                           esimd::simd<bf16, 16>(act));
            }
            for (int m = 8; m < nt; ++m) {
              const int m1 = m - 8;
              const esimd::simd<float, 16> act = esimd_hy41_swiglu16(
                  Cg1.select<16, 1>(m1 * 16), Cu1.select<16, 1>(m1 * 16), ga.swiglu_limit);
              esimd::block_store<bf16, 16>(a_base + static_cast<size_t>(m) * static_cast<size_t>(ga.moe_inter) + tile * 16,
                                           esimd::simd<bf16, 16>(act));
            }
          });
    });
  });

    ev_dn = hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.depends_on(ev_gu);
      h.parallel_for<Hy41Int4Pf16DnK<StreamL2>>(
          sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs), static_cast<size_t>(n_tiles_dn)),
                            sycl::range<2>(1, 1)),
          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            const int j = static_cast<int>(it.get_global_id(0));
            const int tile = static_cast<int>(it.get_global_id(1));
            const Hy41Int4PrefillJob job = da.jobs[j];
            const int nt = (job.n_tok < 16) ? job.n_tok : 16;
            if (nt <= 0) return;
            const size_t tile_pk_u32 = static_cast<size_t>(i_ng) * 256u;
            const size_t tile_sc_b16 = static_cast<size_t>(i_ng) * 16u;
            const bf16 *a_base = da.act_in + static_cast<size_t>(j) * 16u * static_cast<size_t>(da.moe_inter);

            esimd::simd<float, 128> Cd0(0.0f), Cd1(0.0f);
            int4_xmx_accum_m16<StreamL2>(job.dn_packed + static_cast<size_t>(tile) * tile_pk_u32,
                               job.dn_scale + static_cast<size_t>(tile) * tile_sc_b16,
                               da.moe_inter, i_ng, nt, a_base, nullptr, false, Cd0, Cd1);

            float *p_base = da.part_out + static_cast<size_t>(j) * 16u * static_cast<size_t>(da.moe_hidden);
            const int nt0 = (nt < 8) ? nt : 8;
            for (int m = 0; m < nt0; ++m) {
              esimd::block_store<float, 16>(p_base + static_cast<size_t>(m) * static_cast<size_t>(da.moe_hidden) + tile * 16,
                                            Cd0.select<16, 1>(m * 16) * job.tok_w[m]);
            }
            for (int m = 8; m < nt; ++m) {
              esimd::block_store<float, 16>(p_base + static_cast<size_t>(m) * static_cast<size_t>(da.moe_hidden) + tile * 16,
                                            Cd1.select<16, 1>((m - 8) * 16) * job.tok_w[m]);
            }
          });
    });
  });
  }

  if (direct_bf16) {
    submit_moe_reduce_bf16_pf16(q, total_rows, n_jobs, moe_hidden, jobs_dev, part_scratch, lat_out_bf16, ev_dn, out_row_stride);
  } else {
    submit_moe_reduce_stage_slm<Hy41Int4Pf16RedK, Hy41Int4PrefillJob>(
        q, total_rows, n_jobs, moe_hidden, jobs_dev, part_scratch, lat_out_f32, ev_dn, has_zero, ev_zero, 16, 16);
  }
}


// ===========================================================================
// PART 5: M=32 Cooperative SLM A_s8 + Cooperative SLM B_s4 Hardware s4x8 Prefill
// ===========================================================================
template <bool StreamL2> struct Hy41Int4Pf32GuS8K;
template <bool StreamL2> struct Hy41Int4Pf32DnS8K;
struct Hy41Int4Pf32RedF32K;
struct Hy41Int4Pf32RedBf16K;

struct Int4Pf32GuArgs {
  const bf16 *lat_in;
  const Hy41Int4Prefill32Job *jobs;
  bf16 *act_out;
  int n_jobs;
  int moe_hidden;
  int moe_inter;
  float swiglu_limit;
};
static_assert(sizeof(Int4Pf32GuArgs) <= 64, "compact ESIMD payload");

struct Int4Pf32DnArgs {
  const bf16 *act_in;
  const Hy41Int4Prefill32Job *jobs;
  float *part_out;
  int n_jobs;
  int moe_hidden;
  int moe_inter;
};
static_assert(sizeof(Int4Pf32DnArgs) <= 64, "compact ESIMD payload");

SYCL_ESIMD_FUNCTION inline void slm_quant_row_s8_128_m32(
    const bf16 *xp, int m, uint32_t slm_sc_off) {
  const esimd::simd<float, 32> x0 = esimd::block_load<bf16, 32>(xp + 0);
  const esimd::simd<float, 32> x1 = esimd::block_load<bf16, 32>(xp + 32);
  const esimd::simd<float, 32> x2 = esimd::block_load<bf16, 32>(xp + 64);
  const esimd::simd<float, 32> x3 = esimd::block_load<bf16, 32>(xp + 96);
  const esimd::simd<float, 32> mx = esimd::max<float>(
      esimd::max<float>(esimd::abs(x0), esimd::abs(x1)),
      esimd::max<float>(esimd::abs(x2), esimd::abs(x3)));
  const float amax = esimd_hmax32_pf(mx);
  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
  const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
  esimd::simd<int8_t, 32> q0 = esimd::convert<int8_t>(
      esimd::max<float>(esimd::min<float>(esimd::rnde<float, 32>(x0 * inv), 127.0f), -127.0f));
  esimd::simd<int8_t, 32> q1 = esimd::convert<int8_t>(
      esimd::max<float>(esimd::min<float>(esimd::rnde<float, 32>(x1 * inv), 127.0f), -127.0f));
  esimd::simd<int8_t, 32> q2 = esimd::convert<int8_t>(
      esimd::max<float>(esimd::min<float>(esimd::rnde<float, 32>(x2 * inv), 127.0f), -127.0f));
  esimd::simd<int8_t, 32> q3 = esimd::convert<int8_t>(
      esimd::max<float>(esimd::min<float>(esimd::rnde<float, 32>(x3 * inv), 127.0f), -127.0f));
  const uint32_t m_off = static_cast<uint32_t>(m) * 32u;
  // Layout: [k_blk=0..3][m=0..31][32 B] -> stride 1024 B per k_blk
  esimd::slm_block_store<uint8_t, 32>(0u * 1024u + m_off, q0.bit_cast_view<uint8_t>().read());
  esimd::slm_block_store<uint8_t, 32>(1u * 1024u + m_off, q1.bit_cast_view<uint8_t>().read());
  esimd::slm_block_store<uint8_t, 32>(2u * 1024u + m_off, q2.bit_cast_view<uint8_t>().read());
  esimd::slm_block_store<uint8_t, 32>(3u * 1024u + m_off, q3.bit_cast_view<uint8_t>().read());
  esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(slm_sc_off + static_cast<uint32_t>(m * 4)),
                               esimd::simd<float, 1>(sc));
}

SYCL_ESIMD_FUNCTION inline void slm_zero_row_s8_128_m32(int m, uint32_t slm_sc_off) {
  const esimd::simd<uint8_t, 32> z(0u);
  const uint32_t m_off = static_cast<uint32_t>(m) * 32u;
  esimd::slm_block_store<uint8_t, 32>(0u * 1024u + m_off, z);
  esimd::slm_block_store<uint8_t, 32>(1u * 1024u + m_off, z);
  esimd::slm_block_store<uint8_t, 32>(2u * 1024u + m_off, z);
  esimd::slm_block_store<uint8_t, 32>(3u * 1024u + m_off, z);
  esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(slm_sc_off + static_cast<uint32_t>(m * 4)),
                               esimd::simd<float, 1>(0.0f));
}

template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline void int4_s4s8_slm_b_accum(
    uint32_t slm_b_off, const bf16 *sc_ptr, uint32_t a_half_off, int my_nt1,
    const esimd::simd<float, 16> &a_sc,
    esimd::simd<float, 128> &C0, esimd::simd<float, 128> &C1) {
  namespace xmx = esimd::xmx;
  esimd::simd<int32_t, 128> gacc0(0);
  esimd::simd<int32_t, 128> gacc1(0);
#pragma unroll
  for (int k_blk = 0; k_blk < 4; ++k_blk) {
    const esimd::simd<uint8_t, 256> B = esimd::slm_block_load<uint8_t, 256>(slm_b_off + static_cast<uint32_t>(k_blk) * 256u);
    const esimd::simd<uint8_t, 256> A0 = esimd::slm_block_load<uint8_t, 256>(static_cast<uint32_t>(k_blk) * 1024u + a_half_off);
    gacc0 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t,
                      xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 128, 256, 256>(gacc0, B, A0);
    if (my_nt1 > 0) {
      const esimd::simd<uint8_t, 256> A1 = esimd::slm_block_load<uint8_t, 256>(static_cast<uint32_t>(k_blk) * 1024u + a_half_off + 256u);
      gacc1 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t,
                        xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 128, 256, 256>(gacc1, B, A1);
    }
  }
  const esimd::simd<float, 16> wsc = esimd::convert<float>(iq_stream_load<bf16, 16, StreamL2>(sc_ptr));
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    C0.select<16, 1>(m * 16) += esimd::convert<float>(gacc0.select<16, 1>(m * 16).read()) * (wsc * float(a_sc[m]));
  }
  if (my_nt1 > 0) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      C1.select<16, 1>(m * 16) += esimd::convert<float>(gacc1.select<16, 1>(m * 16).read()) * (wsc * float(a_sc[8 + m]));
    }
  }
}

static void submit_moe_reduce_bf16_pf32(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden,
                                        const Hy41Int4Prefill32Job *jobs_dev, const float *part_scratch,
                                        bf16 *lat_out_bf16, sycl::event ev_dn, int out_row_stride) {
  constexpr int kWg = 256;
  constexpr uint32_t kMaxSlm = 64u;
  const int stride = (out_row_stride > 0) ? out_row_stride : moe_hidden;
  q.submit([&](sycl::handler &h) {
    h.depends_on(ev_dn);
    sycl::local_accessor<int32_t, 1> match_slot(sycl::range<1>(kMaxSlm), h);
    sycl::local_accessor<uint32_t, 1> match_cnt(sycl::range<1>(1), h);
    h.parallel_for<Hy41Int4Pf32RedBf16K>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_rows) * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
          const int r = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          if (tid == 0) match_cnt[0] = 0u;
          sycl::group_barrier(it.get_group());

          for (int j = tid; j < n_jobs; j += kWg) {
            const int nt = (jobs_dev[j].n_tok < 32) ? jobs_dev[j].n_tok : 32;
            for (int t = 0; t < nt; ++t) {
              if (jobs_dev[j].tok_pos[t] == r) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    cnt_ref(match_cnt[0]);
                const uint32_t idx = cnt_ref.fetch_add(1u);
                if (idx < kMaxSlm) match_slot[idx] = j * 32 + t;
              }
            }
          }
          sycl::group_barrier(it.get_group());

          bf16 *out_row = lat_out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(stride);
          const uint32_t cnt = match_cnt[0];
          if (cnt == 0u) {
            for (int o = tid; o < moe_hidden; o += kWg) out_row[o] = bf16(0.0f);
            return;
          }
          if (cnt <= kMaxSlm) {
            if (tid == 0) {
              for (uint32_t i = 1; i < cnt; ++i) {
                const int32_t key = match_slot[i];
                int32_t k = static_cast<int32_t>(i) - 1;
                while (k >= 0 && match_slot[static_cast<uint32_t>(k)] > key) {
                  match_slot[static_cast<uint32_t>(k + 1)] = match_slot[static_cast<uint32_t>(k)];
                  --k;
                }
                match_slot[static_cast<uint32_t>(k + 1)] = key;
              }
            }
            sycl::group_barrier(it.get_group());

            for (int o = tid; o < moe_hidden; o += kWg) {
              float sum = 0.0f;
              for (uint32_t m = 0; m < cnt; ++m) {
                sum += part_scratch[static_cast<size_t>(match_slot[m]) * static_cast<size_t>(moe_hidden) +
                                    static_cast<size_t>(o)];
              }
              out_row[o] = bf16(sum);
            }
          } else {
            for (int o = tid; o < moe_hidden; o += kWg) {
              float sum = 0.0f;
              for (int j = 0; j < n_jobs; ++j) {
                const int nt = (jobs_dev[j].n_tok < 32) ? jobs_dev[j].n_tok : 32;
                for (int t = 0; t < nt; ++t) {
                  if (jobs_dev[j].tok_pos[t] == r) {
                    sum += part_scratch[(static_cast<size_t>(j) * 32u + static_cast<size_t>(t)) *
                                            static_cast<size_t>(moe_hidden) +
                                        static_cast<size_t>(o)];
                  }
                }
              }
              out_row[o] = bf16(sum);
            }
          }
        });
  });
}

void k_hy41_moe_int4_soa16_prefill32_xmx(sycl::queue &q, int total_rows, int n_jobs,
                                         int moe_hidden, int moe_inter,
                                         const bf16 *lat_in, const Hy41Int4Prefill32Job *jobs_dev,
                                         float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                         float *lat_out_f32, bool zero_out,
                                         bf16 *lat_out_bf16, int out_row_stride) {
  if (total_rows <= 0) return;
  const bool direct_bf16 = (lat_out_bf16 != nullptr);
  sycl::event ev_zero;
  bool has_zero = false;
  if (!direct_bf16 && zero_out) {
    ev_zero = q.memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
    has_zero = true;
  }
  if (n_jobs <= 0) {
    if (direct_bf16) {
      const int stride = (out_row_stride > 0) ? out_row_stride : moe_hidden;
      q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_rows) * 256u), sycl::range<1>(256u)),
                       [=](sycl::nd_item<1> it) {
                         const int r = static_cast<int>(it.get_group(0));
                         const int tid = static_cast<int>(it.get_local_id(0));
                         bf16 *out_row = lat_out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(stride);
                         for (int o = tid; o < moe_hidden; o += 256) out_row[o] = bf16(0.0f);
                       });
      });
    }
    return;
  }
  const int n_tiles_gu = moe_inter / 16;
  const int n_tiles_dn = moe_hidden / 16;
  const int h_ng = moe_hidden / 128;
  const int i_ng = moe_inter / 128;

  const Int4Pf32GuArgs ga{lat_in, jobs_dev, act_scratch, n_jobs, moe_hidden, moe_inter, swiglu_limit};
  const Int4Pf32DnArgs da{act_scratch, jobs_dev, part_scratch, n_jobs, moe_hidden, moe_inter};

  // local_size = (2, 8): hm=0 handles rows 0..15 & loads gate B_s4; hm=1 handles rows 16..31 & loads up B_s4!
  // Both halves share B_s4 in 16 KiB SLM -> EACH EXPERT READ ONCE PER 32 TOKENS, ~60 GRFs (0 spills!), 2x weight BW!
  sycl::event ev_gu = hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41Int4Pf32GuS8K<StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs) * 2u, static_cast<size_t>(n_tiles_gu)),
                          sycl::range<2>(2u, 8u)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          constexpr uint32_t kSlmScOff = 4096u;   // 32 f32 scales = 128 B
          constexpr uint32_t kSlmBOff = 4224u;    // 64B-aligned! 8 tiles * 2 (g/u) * 1024 B = 16,384 B
          esimd::slm_init<kSlmBOff + 16384u>();   // 20,608 B total
          const int j = static_cast<int>(it.get_group(0));
          const int hm = static_cast<int>(it.get_local_id(0));  // 0 -> rows 0..15, 1 -> rows 16..31
          const int tile = static_cast<int>(it.get_global_id(1));
          const int lt = static_cast<int>(it.get_local_id(1));  // 0..7
          const int tid = hm * 8 + lt;                          // 0..15
          const Hy41Int4Prefill32Job job = ga.jobs[j];
          const int nt = (job.n_tok < 32) ? job.n_tok : 32;
          if (nt <= 0) return;

          const int m_base = hm * 16;
          const int my_nt = (nt > m_base) ? ((nt - m_base < 16) ? (nt - m_base) : 16) : 0;
          const int my_nt1 = (my_nt > 8) ? (my_nt - 8) : 0;
          const uint32_t a_half_off = static_cast<uint32_t>(hm) * 512u;

          const size_t tile_pk_u32 = static_cast<size_t>(h_ng) * 256u;
          const size_t tile_sc_b16 = static_cast<size_t>(h_ng) * 16u;
          const size_t up_tile = static_cast<size_t>(tile + n_tiles_gu);
          const uint32_t *g_pk_base = job.gu_packed + static_cast<size_t>(tile) * tile_pk_u32;
          const bf16 *g_sc_base = job.gu_scale + static_cast<size_t>(tile) * tile_sc_b16;
          const uint32_t *u_pk_base = job.gu_packed + up_tile * tile_pk_u32;
          const bf16 *u_sc_base = job.gu_scale + up_tile * tile_sc_b16;
          const uint32_t *my_b_pk = (hm == 0) ? g_pk_base : u_pk_base;
          const uint32_t my_b_slm = kSlmBOff + static_cast<uint32_t>(lt * 2 + hm) * 1024u;
          const uint32_t slm_bg = kSlmBOff + static_cast<uint32_t>(lt * 2 + 0) * 1024u;
          const uint32_t slm_bu = kSlmBOff + static_cast<uint32_t>(lt * 2 + 1) * 1024u;

          esimd::simd<float, 128> Cg0(0.0f), Cg1(0.0f), Cu0(0.0f), Cu1(0.0f);
          for (int g = 0; g < h_ng; ++g) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
              const int m = tid * 2 + sub;
              if (m < nt) {
                const bf16 *xp = ga.lat_in + static_cast<size_t>(job.tok_pos[m]) * static_cast<size_t>(ga.moe_hidden) + g * 128;
                slm_quant_row_s8_128_m32(xp, m, kSlmScOff);
              } else {
                slm_zero_row_s8_128_m32(m, kSlmScOff);
              }
            }
            // Cooperative s4 weight load + u4->s4 XOR into SLM (hm=0 loads gate, hm=1 loads up!)
            const uint32_t *bp = my_b_pk + static_cast<size_t>(g) * 256u;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
              esimd::simd<uint32_t, 64> bw = iq_stream_load<uint32_t, 64, StreamL2>(bp + static_cast<size_t>(kb) * 64u) ^ 0x88888888u;
              esimd::slm_block_store<uint8_t, 256>(my_b_slm + static_cast<uint32_t>(kb) * 256u, bw.bit_cast_view<uint8_t>().read());
            }
            esimd::barrier();
            if (my_nt > 0) {
              const esimd::simd<float, 16> a_sc = esimd::slm_block_load<float, 16>(kSlmScOff + static_cast<uint32_t>(hm) * 64u);
              int4_s4s8_slm_b_accum<StreamL2>(slm_bg, g_sc_base + static_cast<size_t>(g) * 16u, a_half_off, my_nt1, a_sc, Cg0, Cg1);
              int4_s4s8_slm_b_accum<StreamL2>(slm_bu, u_sc_base + static_cast<size_t>(g) * 16u, a_half_off, my_nt1, a_sc, Cu0, Cu1);
            }
            if (g + 1 < h_ng) esimd::barrier();
          }

          if (my_nt > 0) {
            bf16 *a_base = ga.act_out + static_cast<size_t>(j) * 32u * static_cast<size_t>(ga.moe_inter);
            const int nt0 = (my_nt < 8) ? my_nt : 8;
            for (int m = 0; m < nt0; ++m) {
              const esimd::simd<float, 16> act = esimd_hy41_swiglu16(
                  Cg0.select<16, 1>(m * 16), Cu0.select<16, 1>(m * 16), ga.swiglu_limit);
              esimd::block_store<bf16, 16>(
                  a_base + static_cast<size_t>(m_base + m) * static_cast<size_t>(ga.moe_inter) + tile * 16,
                  esimd::simd<bf16, 16>(act));
            }
            for (int m = 8; m < my_nt; ++m) {
              const int m1 = m - 8;
              const esimd::simd<float, 16> act = esimd_hy41_swiglu16(
                  Cg1.select<16, 1>(m1 * 16), Cu1.select<16, 1>(m1 * 16), ga.swiglu_limit);
              esimd::block_store<bf16, 16>(
                  a_base + static_cast<size_t>(m_base + m) * static_cast<size_t>(ga.moe_inter) + tile * 16,
                  esimd::simd<bf16, 16>(act));
            }
          }
        });
  });
  });

  sycl::event ev_dn = hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_gu);
    h.parallel_for<Hy41Int4Pf32DnS8K<StreamL2>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs) * 2u, static_cast<size_t>(n_tiles_dn)),
                          sycl::range<2>(2u, 8u)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          constexpr uint32_t kSlmScOff = 4096u;
          constexpr uint32_t kSlmBOff = 4224u;   // 8 tiles * 1024 B = 8,192 B -> 12,416 B total
          esimd::slm_init<kSlmBOff + 8192u>();
          const int j = static_cast<int>(it.get_group(0));
          const int hm = static_cast<int>(it.get_local_id(0));
          const int tile = static_cast<int>(it.get_global_id(1));
          const int lt = static_cast<int>(it.get_local_id(1));
          const int tid = hm * 8 + lt;
          const Hy41Int4Prefill32Job job = da.jobs[j];
          const int nt = (job.n_tok < 32) ? job.n_tok : 32;
          if (nt <= 0) return;

          const int m_base = hm * 16;
          const int my_nt = (nt > m_base) ? ((nt - m_base < 16) ? (nt - m_base) : 16) : 0;
          const int my_nt1 = (my_nt > 8) ? (my_nt - 8) : 0;
          const uint32_t a_half_off = static_cast<uint32_t>(hm) * 512u;

          const size_t tile_pk_u32 = static_cast<size_t>(i_ng) * 256u;
          const size_t tile_sc_b16 = static_cast<size_t>(i_ng) * 16u;
          const bf16 *a_base = da.act_in + static_cast<size_t>(j) * 32u * static_cast<size_t>(da.moe_inter);
          const uint32_t *d_pk_base = job.dn_packed + static_cast<size_t>(tile) * tile_pk_u32;
          const bf16 *d_sc_base = job.dn_scale + static_cast<size_t>(tile) * tile_sc_b16;
          const uint32_t slm_bd = kSlmBOff + static_cast<uint32_t>(lt) * 1024u;

          esimd::simd<float, 128> Cd0(0.0f), Cd1(0.0f);
          for (int g = 0; g < i_ng; ++g) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
              const int m = tid * 2 + sub;
              if (m < nt) {
                const bf16 *xp = a_base + static_cast<size_t>(m) * static_cast<size_t>(da.moe_inter) + g * 128;
                slm_quant_row_s8_128_m32(xp, m, kSlmScOff);
              } else {
                slm_zero_row_s8_128_m32(m, kSlmScOff);
              }
            }
            // hm=0 loads k_blk 0..1, hm=1 loads k_blk 2..3 into shared SLM!
            const uint32_t *bp = d_pk_base + static_cast<size_t>(g) * 256u + static_cast<size_t>(hm) * 128u;
            const uint32_t dst_b = slm_bd + static_cast<uint32_t>(hm) * 512u;
            esimd::simd<uint32_t, 64> bw0 = iq_stream_load<uint32_t, 64, StreamL2>(bp + 0) ^ 0x88888888u;
            esimd::simd<uint32_t, 64> bw1 = iq_stream_load<uint32_t, 64, StreamL2>(bp + 64) ^ 0x88888888u;
            esimd::slm_block_store<uint8_t, 256>(dst_b + 0u, bw0.bit_cast_view<uint8_t>().read());
            esimd::slm_block_store<uint8_t, 256>(dst_b + 256u, bw1.bit_cast_view<uint8_t>().read());
            esimd::barrier();
            if (my_nt > 0) {
              const esimd::simd<float, 16> a_sc = esimd::slm_block_load<float, 16>(kSlmScOff + static_cast<uint32_t>(hm) * 64u);
              int4_s4s8_slm_b_accum<StreamL2>(slm_bd, d_sc_base + static_cast<size_t>(g) * 16u, a_half_off, my_nt1, a_sc, Cd0, Cd1);
            }
            if (g + 1 < i_ng) esimd::barrier();
          }

          if (my_nt > 0) {
            float *p_base = da.part_out + static_cast<size_t>(j) * 32u * static_cast<size_t>(da.moe_hidden);
            const int nt0 = (my_nt < 8) ? my_nt : 8;
            for (int m = 0; m < nt0; ++m) {
              esimd::block_store<float, 16>(
                  p_base + static_cast<size_t>(m_base + m) * static_cast<size_t>(da.moe_hidden) + tile * 16,
                  Cd0.select<16, 1>(m * 16) * job.tok_w[m_base + m]);
            }
            for (int m = 8; m < my_nt; ++m) {
              esimd::block_store<float, 16>(
                  p_base + static_cast<size_t>(m_base + m) * static_cast<size_t>(da.moe_hidden) + tile * 16,
                  Cd1.select<16, 1>((m - 8) * 16) * job.tok_w[m_base + m]);
            }
          }
        });
  });
  });

  if (direct_bf16) {
    submit_moe_reduce_bf16_pf32(q, total_rows, n_jobs, moe_hidden, jobs_dev, part_scratch, lat_out_bf16, ev_dn, out_row_stride);
  } else {
    submit_moe_reduce_stage_slm<Hy41Int4Pf32RedF32K, Hy41Int4Prefill32Job>(
        q, total_rows, n_jobs, moe_hidden, jobs_dev, part_scratch, lat_out_f32, ev_dn, has_zero, ev_zero, 32, 32);
  }
}


// ===========================================================================
// PART 6: M=32 IQ3_S / IQ2_S / IQ2_XXS prefill: each expert's weights are decoded ONCE per 32 tokens
// ===========================================================================
// The M<=8 kernels look up the grid entries and flip the signs again for every 8 tokens, and that costs far more than
// the dpas itself. Here one decoded VNNI block (Bu32) meets up to four 8-row groups before the next block is decoded.
template <int FmtId, bool StreamL2> struct Hy41IqPf32GuK;
template <int FmtId, bool StreamL2> struct Hy41IqPf32DnK;
struct Hy41IqPf32RedK;

struct IqPf32Args {
  const bf16 *x;  // gate/up: lat_in [total_rows, cols]; down: activations [n_jobs * 32, cols]
  const Hy41IqPrefill32Job *jobs;
  const uint64_t *grid_bf16;
  const uint8_t *ksigns_128;
  void *out;      // gate/up: bf16 activations; down: float parts, both [n_jobs * 32, rows of the matrix]
  int cols;
  int out_dim;
  float swiglu_limit;
};
static_assert(sizeof(IqPf32Args) <= 64, "compact ESIMD payload");

// Adds superblocks [0, nb) of ONE 16-row SOA-16 tile, times nt (1..32) token rows, to C.
template <int FmtId, bool StreamL2>
SYCL_ESIMD_FUNCTION inline void iq_xmx_accum_m32(const uint16_t *tile_ptr, int cols, int nb, int nt, const bf16 *x_base,
                                                 const int32_t *tok_pos, const uint64_t *grid_bf16,
                                                 const uint8_t *ksigns_128, esimd::simd<float, 512> &C) {
  constexpr size_t kSbStride = ((FmtId == 4) ? 55u : (FmtId == 3 ? 41u : 33u)) * 16u;
  constexpr int kQsW = (FmtId == 3) ? 32 : 64;  // u16 words per 32-weight sub-block x 16 rows
  const bf16 *x_ptrs[32];
#pragma unroll
  for (int m = 0; m < 32; ++m) {
    const int mt = (m < nt) ? m : 0;
    x_ptrs[m] = x_base + static_cast<size_t>(tok_pos ? tok_pos[mt] : mt) * static_cast<size_t>(cols);
  }
  const uint16_t *sb = tile_ptr;
  for (int b = 0; b < nb; ++b, sb += kSbStride) {
    const esimd::simd<float, 16> d_vec =
        esimd::convert<float>(iq_stream_load<sycl::half, 16, StreamL2>(reinterpret_cast<const sycl::half *>(sb)));
    esimd::simd<uint16_t, 64> qh_all, sc_all;
    if constexpr (FmtId != 1) qh_all = iq_stream_load<uint16_t, 64, StreamL2>(sb + 33 * 16);
    if constexpr (FmtId == 3) sc_all = iq_stream_load<uint16_t, 64, StreamL2>(sb + 37 * 16);
    if constexpr (FmtId == 4) sc_all.select<32, 1>(0) = iq_stream_load<uint16_t, 32, StreamL2>(sb + 53 * 16);

    for (int ib = 0; ib < 8; ++ib) {
      esimd::simd<uint16_t, kQsW> qs = iq_stream_load<uint16_t, kQsW, StreamL2>(sb + (1 + ib * (kQsW / 16)) * 16);
      esimd::simd<uint32_t, 256> Bu;  // both 16-weight halves, 8 VNNI pairs x 16 rows each
      auto B0 = Bu.select<128, 1>(0);
      auto B1 = Bu.select<128, 1>(128);
      esimd::simd<float, 16> db0, db1;
      esimd::simd<uint32_t, 16> qhb, a1;
      esimd::simd<uint16_t, 32> sg;
      if constexpr (FmtId == 1) {
        a1 = esimd::simd<uint32_t, 16>(qs.template select<16, 1>(32).read()) |
             (esimd::simd<uint32_t, 16>(qs.template select<16, 1>(48).read()) << 16);
        db0 = d_vec * (esimd::convert<float>(esimd::simd<uint32_t, 16>(a1 >> 28)) + 0.5f) * 0.25f;
        db1 = db0;
      } else {
        sg = iq_stream_load<uint16_t, 32, StreamL2>(sb + (((FmtId == 4) ? 37 : 17) + ib * 2) * 16);
        qhb = (esimd::simd<uint32_t, 16>(qh_all.select<16, 1>((ib >> 1) * 16).read()) >> ((ib & 1) * 8)) & 0xFFu;
        if constexpr (FmtId == 4) {
          const esimd::simd<uint32_t, 16> sc_w(sc_all.select<16, 1>((ib >> 2) * 16).read());
          db0 = d_vec * (esimd::convert<float>(esimd::simd<uint32_t, 16>((sc_w >> (4 * (ib & 3))) & 0xFu)) * 2.0f + 1.0f);
          db1 = db0;
        } else {
          const esimd::simd<uint32_t, 16> sc16(sc_all.select<16, 1>((ib >> 1) * 16).read());
          const esimd::simd<uint32_t, 16> sc = (sc16 >> ((ib & 1) * 8)) & 0xFFu;
          db0 = d_vec * (esimd::convert<float>(esimd::simd<uint32_t, 16>(sc & 0xFu)) + 0.5f) * 0.25f;
          db1 = d_vec * (esimd::convert<float>(esimd::simd<uint32_t, 16>(sc >> 4)) + 0.5f) * 0.25f;
        }
      }
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        esimd::simd<uint32_t, 128> Bu32;
        const int l0 = 2 * hh;
        const int l1 = 2 * hh + 1;
        esimd::simd<uint32_t, 16> s0, s1;
        if constexpr (FmtId == 1) {
          s0 = esimd::gather<uint8_t, 16>(ksigns_128, (a1 >> (7 * l0)) & 127u);
          s1 = esimd::gather<uint8_t, 16>(ksigns_128, (a1 >> (7 * l1)) & 127u);
        } else {
          const esimd::simd<uint32_t, 16> sgw(sg.select<16, 1>(hh * 16).read());
          s0 = sgw & 0xFFu;
          s1 = sgw >> 8;
        }
        esimd::simd<uint32_t, 16> o0a, o0b, o1a, o1b;  // byte offsets of the four 4-weight grid entries per row
        if constexpr (FmtId == 4) {
          const esimd::simd<uint32_t, 16> qw0(qs.template select<16, 1>(l0 * 16).read());
          const esimd::simd<uint32_t, 16> qw1(qs.template select<16, 1>(l1 * 16).read());
          o0a = ((qw0 & 0xFFu) | ((qhb << (8 - 2 * l0)) & 256u)) << 3;
          o0b = ((qw0 >> 8) | ((qhb << (7 - 2 * l0)) & 256u)) << 3;
          o1a = ((qw1 & 0xFFu) | ((qhb << (8 - 2 * l1)) & 256u)) << 3;
          o1b = ((qw1 >> 8) | ((qhb << (7 - 2 * l1)) & 256u)) << 3;
        } else {
          const esimd::simd<uint32_t, 16> qw(qs.template select<16, 1>(hh * 16).read());
          o0a = qw & 0xFFu;
          o1a = qw >> 8;
          if constexpr (FmtId == 3) {
            o0a |= (qhb << (8 - 2 * l0)) & 0x300u;
            o1a |= (qhb << (8 - 2 * l1)) & 0x300u;
          }
          o0a <<= 4;
          o1a <<= 4;
          o0b = o0a + 8u;
          o1b = o1a + 8u;
        }
        pack4_iq_bf16_xor(Bu32, 0, esimd::gather<uint64_t, 16>(grid_bf16, o0a), s0, 0);
        pack4_iq_bf16_xor(Bu32, 2, esimd::gather<uint64_t, 16>(grid_bf16, o0b), s0, 4);
        pack4_iq_bf16_xor(Bu32, 4, esimd::gather<uint64_t, 16>(grid_bf16, o1a), s1, 0);
        pack4_iq_bf16_xor(Bu32, 6, esimd::gather<uint64_t, 16>(grid_bf16, o1b), s1, 4);
        if (hh == 0) B0 = Bu32; else B1 = Bu32;
      }

#pragma unroll
      for (int g = 0; g < 4; ++g) {
        if (g * 8 < nt) {
          esimd::simd<bf16, 128> A0, A1;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            esimd::simd<bf16, 32> xm = esimd::block_load<bf16, 32>(x_ptrs[g * 8 + m] + ib * 32);
            A0.select<16, 1>(m * 16) = xm.select<16, 1>(0).read();
            A1.select<16, 1>(m * 16) = xm.select<16, 1>(16).read();
          }
          esimd::simd<float, 128> T0 = xmx::dpas<8, 8, float, float, bf16, bf16>(
              esimd::simd<float, 128>(0.0f), esimd::simd<bf16, 256>(B0.template bit_cast_view<bf16>().read()), A0);
          esimd::simd<float, 128> T1 = xmx::dpas<8, 8, float, float, bf16, bf16>(
              esimd::simd<float, 128>(0.0f), esimd::simd<bf16, 256>(B1.template bit_cast_view<bf16>().read()), A1);
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            C.select<16, 1>((g * 8 + m) * 16) += T0.select<16, 1>(m * 16) * db0;
            C.select<16, 1>((g * 8 + m) * 16) += T1.select<16, 1>(m * 16) * db1;
          }
        }
      }
    }
#pragma unroll
    for (int m = 0; m < 32; ++m) x_ptrs[m] += 256;
  }
}

// One thread per tile and matrix; the gate thread hands its sums to the up thread through SLM. A work-group is 8 tiles,
// so 16 threads share the token rows in one core's L1.
template <int FmtId>
sycl::event submit_iq_pf32_gu(sycl::queue &q, int n_jobs, const IqPf32Args &a) {
  constexpr int kTiles = 8;
  const int tiles = a.out_dim / 16;
  const int nb = a.cols / 256;
  return hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41IqPf32GuK<FmtId, StreamL2>>(
          sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs), static_cast<size_t>(2 * tiles)),
                            sycl::range<2>(1, 2 * kTiles)),
          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            constexpr size_t kTileU16 = ((FmtId == 4) ? 55u : (FmtId == 3 ? 41u : 33u)) * 16u;
            esimd::slm_init<kTiles * 2048u>();
            const int j = static_cast<int>(it.get_global_id(0));
            const int tile = static_cast<int>(it.get_global_id(1)) / 2;
            const bool up = (it.get_global_id(1) & 1u) != 0u;
            const uint32_t slm_off = static_cast<uint32_t>(it.get_local_id(1) / 2) * 2048u;
            const Hy41IqPrefill32Job &job = a.jobs[j];
            const int nt = (job.n_tok < 32) ? job.n_tok : 32;
            if (nt <= 0) return;

            esimd::simd<float, 512> C(0.0f);
            iq_xmx_accum_m32<FmtId, StreamL2>(
                job.gu_soa16 + static_cast<size_t>(tile + (up ? tiles : 0)) * static_cast<size_t>(nb) * kTileU16, a.cols, nb,
                nt, a.x, job.tok_pos, a.grid_bf16, a.ksigns_128, C);
            if (!up) {
#pragma unroll
              for (int g = 0; g < 4; ++g) {
                esimd::slm_block_store<float, 128>(slm_off + static_cast<uint32_t>(g) * 512u, C.select<128, 1>(g * 128).read());
              }
            }
            esimd::barrier();
            if (up) {
              bf16 *out = static_cast<bf16 *>(a.out) + static_cast<size_t>(j) * 32u * static_cast<size_t>(a.out_dim) + tile * 16;
              for (int m = 0; m < nt; ++m) {
                const esimd::simd<float, 16> gate = esimd::slm_block_load<float, 16>(slm_off + static_cast<uint32_t>(m) * 64u);
                esimd::block_store<bf16, 16>(out + static_cast<size_t>(m) * static_cast<size_t>(a.out_dim),
                                             esimd_hy41_swiglu16(gate, C.select<16, 1>(m * 16).read(), a.swiglu_limit));
              }
            }
          });
    });
  });
}

template <int FmtId>
sycl::event submit_iq_pf32_dn(sycl::queue &q, int n_jobs, const IqPf32Args &a, sycl::event ev_gu) {
  const int tiles = a.out_dim / 16;
  const int nb = a.cols / 256;
  return hy41_moe_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.depends_on(ev_gu);
      h.parallel_for<Hy41IqPf32DnK<FmtId, StreamL2>>(
          sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs), static_cast<size_t>(tiles)), sycl::range<2>(1, 16)),
          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            constexpr size_t kTileU16 = ((FmtId == 4) ? 55u : (FmtId == 3 ? 41u : 33u)) * 16u;
            const int j = static_cast<int>(it.get_global_id(0));
            const int tile = static_cast<int>(it.get_global_id(1));
            const Hy41IqPrefill32Job &job = a.jobs[j];
            const int nt = (job.n_tok < 32) ? job.n_tok : 32;
            if (nt <= 0) return;

            esimd::simd<float, 512> C(0.0f);
            iq_xmx_accum_m32<FmtId, StreamL2>(job.dn_soa16 + static_cast<size_t>(tile) * static_cast<size_t>(nb) * kTileU16,
                                              a.cols, nb, nt, a.x + static_cast<size_t>(j) * 32u * static_cast<size_t>(a.cols),
                                              nullptr, a.grid_bf16, a.ksigns_128, C);
            float *out = static_cast<float *>(a.out) + static_cast<size_t>(j) * 32u * static_cast<size_t>(a.out_dim) + tile * 16;
            for (int m = 0; m < nt; ++m) {
              esimd::block_store<float, 16>(out + static_cast<size_t>(m) * static_cast<size_t>(a.out_dim),
                                            C.select<16, 1>(m * 16).read() * job.tok_w[m]);
            }
          });
    });
  });
}

void k_hy41_moe_iq_soa16_prefill32_xmx(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden, int moe_inter,
                                       Hy41IqFmt gu_fmt, Hy41IqFmt dn_fmt, const Hy41IqTablesDev &tables,
                                       const bf16 *lat_in, const Hy41IqPrefill32Job *jobs_dev, float swiglu_limit,
                                       bf16 *act_scratch, float *part_scratch, float *lat_out_f32) {
  if (total_rows <= 0) return;
  if ((moe_hidden % 256) != 0 || (moe_inter % 256) != 0) {
    throw std::invalid_argument("k_hy41_moe_iq_soa16_prefill32_xmx: dims must be multiples of 256");
  }
  sycl::event ev = q.memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
  const auto grid = [&](Hy41IqFmt f) {
    return (f == Hy41IqFmt::iq3s) ? tables.iq3s_bf16 : (f == Hy41IqFmt::iq2s ? tables.iq2s_bf16 : tables.iq2xxs_bf16);
  };
  // The scratch holds kHy41IqPrefill32Wave jobs; later waves reuse it on the (in-order) queue, so nothing waits here.
  for (int w0 = 0; w0 < n_jobs; w0 += kHy41IqPrefill32Wave) {
    const int nj = std::min(kHy41IqPrefill32Wave, n_jobs - w0);
    const Hy41IqPrefill32Job *jobs = jobs_dev + w0;
    const IqPf32Args ga{lat_in, jobs, grid(gu_fmt), tables.ksigns_128, act_scratch, moe_hidden, moe_inter, swiglu_limit};
    const IqPf32Args da{act_scratch, jobs, grid(dn_fmt), tables.ksigns_128, part_scratch, moe_inter, moe_hidden, 0.0f};
    switch (gu_fmt) {
      case Hy41IqFmt::iq3s: ev = submit_iq_pf32_gu<4>(q, nj, ga); break;
      case Hy41IqFmt::iq2s: ev = submit_iq_pf32_gu<3>(q, nj, ga); break;
      case Hy41IqFmt::iq2xxs: ev = submit_iq_pf32_gu<1>(q, nj, ga); break;
    }
    switch (dn_fmt) {
      case Hy41IqFmt::iq3s: ev = submit_iq_pf32_dn<4>(q, nj, da, ev); break;
      case Hy41IqFmt::iq2s: ev = submit_iq_pf32_dn<3>(q, nj, da, ev); break;
      case Hy41IqFmt::iq2xxs: ev = submit_iq_pf32_dn<1>(q, nj, da, ev); break;
    }
    submit_moe_reduce_stage_slm<Hy41IqPf32RedK, Hy41IqPrefill32Job>(q, total_rows, nj, moe_hidden, jobs, part_scratch,
                                                                    lat_out_f32, ev, false, {}, 32, 32);
  }
}

}  // namespace xenithium::arch::hy41
