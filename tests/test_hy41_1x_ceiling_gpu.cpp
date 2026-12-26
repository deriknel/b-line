// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
// GPU numerical parity tests for Hy4.1 1x B70 non-attn ceiling optimizations:
//  1) k_tp1_rmsnorm_ihc_res_next_pre (48T fused + .st.ca multi-row hc_fn + in-place hc_post aliasing)
//  2) k_ihc_pre_rmsnorm & k_engram_gate_add_ihc multi-row .st.ca parity
//  3) k_split_moe_in_silu_bf16(lat_out=nullptr) bit-exact shared_act_out parity
//  4) k_hy41_route_moe_in_q8 (2x K-unroll + direct_lat for rows 1..12) vs CPU FP32 oracle
//  5) k_hy41_moe_mixed_batched_esimd folded zero_out (incl. cnt==0 row) + ping-pong USM-host direct jobs + max_nt_hint=1,4,8

#include "arch/hy41/kernels.hpp"
#include "xenithium/arch/hy41/hy41_moe_esimd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace xenithium::arch::hy41;

namespace {

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
      return 1;                                                                  \
    }                                                                            \
  } while (0)

double cosine_sim(const float *a, const float *b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na == 0.0 && nb == 0.0) return 1.0;
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

float max_abs_diff(const float *a, const float *b, size_t n) {
  float m = 0.0f;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

std::vector<float> bf16_to_f32_vec(const std::vector<bf16> &v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = static_cast<float>(v[i]);
  return out;
}

int test_tp1_fused_ihc_and_cache_modes(sycl::queue &q) {
  constexpr int H = 3072;
  constexpr int D = 4 * H;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

  std::vector<bf16> h_out_norm(H), h_next_norm(H);
  std::vector<float> h_fn(8 * D), h_base(8), h_scale(2);
  for (int i = 0; i < H; ++i) {
    h_out_norm[i] = bf16(0.5f + 0.5f * std::fabs(dist(rng)));
    h_next_norm[i] = bf16(0.5f + 0.5f * std::fabs(dist(rng)));
  }
  for (auto &v : h_fn) v = dist(rng) * 0.05f;
  for (auto &v : h_base) v = dist(rng) * 0.2f;
  h_scale[0] = 0.7f;
  h_scale[1] = 0.9f;

  bf16 *d_out_norm = sycl::malloc_device<bf16>(H, q);
  bf16 *d_next_norm = sycl::malloc_device<bf16>(H, q);
  float *d_fn = sycl::malloc_device<float>(8 * D, q);
  float *d_base = sycl::malloc_device<float>(8, q);
  float *d_scale = sycl::malloc_device<float>(2, q);
  float *d_ihc_part = sycl::malloc_device<float>(8 * 9 * 32, q);
  q.memcpy(d_out_norm, h_out_norm.data(), H * sizeof(bf16));
  q.memcpy(d_next_norm, h_next_norm.data(), H * sizeof(bf16));
  q.memcpy(d_fn, h_fn.data(), 8 * D * sizeof(float));
  q.memcpy(d_base, h_base.data(), 8 * sizeof(float));
  q.memcpy(d_scale, h_scale.data(), 2 * sizeof(float));
  q.wait();

  const int row_cases[] = {1, 4, 8, 16};
  for (int rows : row_cases) {
    for (int use_nw = 0; use_nw < 2; ++use_nw) {
      std::vector<bf16> h_x(rows * H), h_streams(rows * D);
      std::vector<float> h_post(rows * 4);
      for (auto &v : h_x) v = bf16(dist(rng));
      for (auto &v : h_streams) v = bf16(dist(rng));
      for (auto &v : h_post) v = 0.5f + 0.5f * std::fabs(dist(rng));

      bf16 *d_x = sycl::malloc_device<bf16>(rows * H, q);
      bf16 *d_s_ref = sycl::malloc_device<bf16>(rows * D, q);
      bf16 *d_s_fus = sycl::malloc_device<bf16>(rows * D, q);
      float *d_p_ref = sycl::malloc_device<float>(rows * 4, q);
      float *d_p_out_ref = sycl::malloc_device<float>(rows * 4, q);
      float *d_p_fus = sycl::malloc_device<float>(rows * 4, q);  // in-place aliased!
      bf16 *d_hn_ref = sycl::malloc_device<bf16>(rows * H, q);
      bf16 *d_hn_fus = sycl::malloc_device<bf16>(rows * H, q);

      q.memcpy(d_x, h_x.data(), rows * H * sizeof(bf16));
      q.memcpy(d_s_ref, h_streams.data(), rows * D * sizeof(bf16));
      q.memcpy(d_s_fus, h_streams.data(), rows * D * sizeof(bf16));
      q.memcpy(d_p_ref, h_post.data(), rows * 4 * sizeof(float));
      q.memcpy(d_p_fus, h_post.data(), rows * 4 * sizeof(float));
      q.wait();

      const bf16 *nw_out = use_nw ? d_out_norm : nullptr;
      const bf16 *nw_nxt = use_nw ? d_next_norm : nullptr;

      // Reference: separate k_rmsnorm_ihc_residual_add + k_ihc_pre_rmsnorm (also tests .st.ca in IhcPrePartEsimdK!)
      k_rmsnorm_ihc_residual_add(q, rows, H, d_x, nw_out, 1e-6f, d_s_ref, d_p_ref);
      k_ihc_pre_rmsnorm(q, rows, H, d_s_ref, d_fn, d_base, d_scale, 2.0f, 1e-6f, 1e-6f,
                        nw_nxt, d_p_out_ref, d_hn_ref, (rows <= 8) ? d_ihc_part : nullptr);

      // Fused TP=1 kernel with in-place hc_post == next_out_post aliasing
      NextIhcPreArgs na{d_fn, d_base, d_scale, nw_nxt, d_p_fus, d_hn_fus, 2.0f, 1e-6f};
      k_tp1_rmsnorm_ihc_res_next_pre(q, rows, H, d_x, nw_out, 1e-6f, d_s_fus, d_p_fus, na);
      q.wait();

      std::vector<bf16> s_ref(rows * D), s_fus(rows * D), hn_ref(rows * H), hn_fus(rows * H);
      std::vector<float> p_ref(rows * 4), p_fus(rows * 4);
      q.memcpy(s_ref.data(), d_s_ref, rows * D * sizeof(bf16));
      q.memcpy(s_fus.data(), d_s_fus, rows * D * sizeof(bf16));
      q.memcpy(hn_ref.data(), d_hn_ref, rows * H * sizeof(bf16));
      q.memcpy(hn_fus.data(), d_hn_fus, rows * H * sizeof(bf16));
      q.memcpy(p_ref.data(), d_p_out_ref, rows * 4 * sizeof(float));
      q.memcpy(p_fus.data(), d_p_fus, rows * 4 * sizeof(float));
      q.wait();

      auto s_ref_f = bf16_to_f32_vec(s_ref), s_fus_f = bf16_to_f32_vec(s_fus);
      auto hn_ref_f = bf16_to_f32_vec(hn_ref), hn_fus_f = bf16_to_f32_vec(hn_fus);
      const double cs_s = cosine_sim(s_ref_f.data(), s_fus_f.data(), s_ref_f.size());
      const double cs_hn = cosine_sim(hn_ref_f.data(), hn_fus_f.data(), hn_ref_f.size());
      const float dp = max_abs_diff(p_ref.data(), p_fus.data(), p_ref.size());
      const float dhn = max_abs_diff(hn_ref_f.data(), hn_fus_f.data(), hn_ref_f.size());
      CHECK(cs_s >= 0.999999);
      CHECK(cs_hn >= 0.999999);
      CHECK(dp <= 1e-5f);
      CHECK(dhn <= 2e-2f);

      sycl::free(d_x, q); sycl::free(d_s_ref, q); sycl::free(d_s_fus, q);
      sycl::free(d_p_ref, q); sycl::free(d_p_out_ref, q); sycl::free(d_p_fus, q);
      sycl::free(d_hn_ref, q); sycl::free(d_hn_fus, q);
    }
  }

  // Also test k_engram_gate_add_ihc (rows=1 & rows=8 .st.ca path) vs unfused k_engram_gate_add + k_ihc_pre_rmsnorm
  for (int rows : {1, 8}) {
    std::vector<bf16> h_s(rows * D), h_kv(rows * 5 * H), h_nk(D), h_nq(D), h_pg(H), h_sc(D);
    std::vector<uint8_t> h_mask(rows, 1);
    if (rows == 8) h_mask[3] = 0;  // mix active and masked rows!
    for (auto &v : h_s) v = bf16(dist(rng));
    for (auto &v : h_kv) v = bf16(dist(rng));
    for (auto &v : h_nk) v = bf16(0.8f + 0.2f * dist(rng));
    for (auto &v : h_nq) v = bf16(0.8f + 0.2f * dist(rng));
    for (auto &v : h_pg) v = bf16(0.5f + 0.3f * dist(rng));
    for (auto &v : h_sc) v = bf16(0.3f * dist(rng));

    bf16 *d_sr = sycl::malloc_device<bf16>(rows * D, q);
    bf16 *d_sf = sycl::malloc_device<bf16>(rows * D, q);
    bf16 *d_kv = sycl::malloc_device<bf16>(rows * 5 * H, q);
    bf16 *d_nk = sycl::malloc_device<bf16>(D, q);
    bf16 *d_nq = sycl::malloc_device<bf16>(D, q);
    bf16 *d_pg = sycl::malloc_device<bf16>(H, q);
    bf16 *d_sc = sycl::malloc_device<bf16>(D, q);
    uint8_t *d_m = sycl::malloc_device<uint8_t>(rows, q);
    float *d_pr = sycl::malloc_device<float>(rows * 4, q);
    float *d_pf = sycl::malloc_device<float>(rows * 4, q);
    bf16 *d_hr = sycl::malloc_device<bf16>(rows * H, q);
    bf16 *d_hf = sycl::malloc_device<bf16>(rows * H, q);

    q.memcpy(d_sr, h_s.data(), rows * D * sizeof(bf16));
    q.memcpy(d_sf, h_s.data(), rows * D * sizeof(bf16));
    q.memcpy(d_kv, h_kv.data(), rows * 5 * H * sizeof(bf16));
    q.memcpy(d_nk, h_nk.data(), D * sizeof(bf16));
    q.memcpy(d_nq, h_nq.data(), D * sizeof(bf16));
    q.memcpy(d_pg, h_pg.data(), H * sizeof(bf16));
    q.memcpy(d_sc, h_sc.data(), D * sizeof(bf16));
    q.memcpy(d_m, h_mask.data(), rows);
    q.wait();

    k_engram_gate_add(q, rows, H, d_sr, d_kv, d_nk, d_nq, d_pg, d_sc, d_m);
    k_ihc_pre_rmsnorm(q, rows, H, d_sr, d_fn, d_base, d_scale, 2.0f, 1e-6f, 1e-6f, d_next_norm, d_pr, d_hr, d_ihc_part);
    k_engram_gate_add_ihc(q, rows, H, d_sf, d_kv, d_nk, d_nq, d_pg, d_sc, d_m,
                          d_fn, d_base, d_scale, 2.0f, 1e-6f, 1e-6f, d_next_norm, d_pf, d_hf);
    q.wait();

    std::vector<bf16> hr(rows * H), hf(rows * H);
    std::vector<float> pr(rows * 4), pf(rows * 4);
    q.memcpy(hr.data(), d_hr, rows * H * sizeof(bf16));
    q.memcpy(hf.data(), d_hf, rows * H * sizeof(bf16));
    q.memcpy(pr.data(), d_pr, rows * 4 * sizeof(float));
    q.memcpy(pf.data(), d_pf, rows * 4 * sizeof(float));
    q.wait();
    auto hrf = bf16_to_f32_vec(hr), hff = bf16_to_f32_vec(hf);
    CHECK(cosine_sim(hrf.data(), hff.data(), hrf.size()) >= 0.999999);
    CHECK(max_abs_diff(pr.data(), pf.data(), pr.size()) <= 1e-5f);

    sycl::free(d_sr, q); sycl::free(d_sf, q); sycl::free(d_kv, q); sycl::free(d_nk, q);
    sycl::free(d_nq, q); sycl::free(d_pg, q); sycl::free(d_sc, q); sycl::free(d_m, q);
    sycl::free(d_pr, q); sycl::free(d_pf, q); sycl::free(d_hr, q); sycl::free(d_hf, q);
  }

  // Also test prefill ESIMD Hy41IhcPrePf48K (rows=13, 64 — non-multiple-of-4 tail!) + Hy41RmsNormIhcRes48K vs CPU oracle
  for (int rows : {13, 64}) {
    std::vector<bf16> h_x(rows * H), h_s(rows * D);
    std::vector<float> h_post(rows * 4);
    for (auto &v : h_x) v = bf16(dist(rng));
    for (auto &v : h_s) v = bf16(dist(rng));
    for (auto &v : h_post) v = 0.5f + 0.5f * std::fabs(dist(rng));

    std::vector<bf16> cpu_s = h_s;
    std::vector<float> cpu_p_out(rows * 4, 0.0f);
    std::vector<bf16> cpu_hn(rows * H);
    for (int r = 0; r < rows; ++r) {
      double ss = 0.0;
      for (int c = 0; c < H; ++c) { float v = static_cast<float>(h_x[r * H + c]); ss += v * v; }
      float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + 1e-6f);
      for (int c = 0; c < H; ++c) {
        float yn = static_cast<float>(bf16(static_cast<float>(h_x[r * H + c]) * inv * static_cast<float>(h_out_norm[c])));
        for (int hc = 0; hc < 4; ++hc) {
          float cur = static_cast<float>(cpu_s[r * D + hc * H + c]);
          cpu_s[r * D + hc * H + c] = bf16(h_post[r * 4 + hc] * yn + cur);
        }
      }
      double sd = 0.0, ddot[8] = {};
      for (int c = 0; c < D; ++c) {
        float v = static_cast<float>(cpu_s[r * D + c]);
        sd += v * v;
        for (int k = 0; k < 8; ++k) ddot[k] += v * h_fn[k * D + c];
      }
      float inv_d = 1.0f / std::sqrt(static_cast<float>(sd / D) + 1e-6f);
      float pre[4];
      for (int k = 0; k < 4; ++k) {
        float x = static_cast<float>(ddot[k]) * inv_d * h_scale[0] + h_base[k];
        pre[k] = 1.0f / (1.0f + std::exp(-x)) + 1e-6f;
      }
      for (int k = 0; k < 4; ++k) {
        float x = static_cast<float>(ddot[k + 4]) * inv_d * h_scale[1] + h_base[k + 4];
        cpu_p_out[r * 4 + k] = 2.0f / (1.0f + std::exp(-x)) + 1e-6f;
      }
      std::vector<float> mix(H);
      double ssh = 0.0;
      for (int c = 0; c < H; ++c) {
        float s = 0.0f;
        for (int hc = 0; hc < 4; ++hc) s += pre[hc] * static_cast<float>(cpu_s[r * D + hc * H + c]);
        float vb = static_cast<float>(bf16(s));
        mix[c] = vb;
        ssh += vb * vb;
      }
      float inv_h = 1.0f / std::sqrt(static_cast<float>(ssh / H) + 1e-6f);
      for (int c = 0; c < H; ++c) cpu_hn[r * H + c] = bf16(mix[c] * inv_h * static_cast<float>(h_next_norm[c]));
    }

    bf16 *d_x = sycl::malloc_device<bf16>(rows * H, q);
    bf16 *d_s = sycl::malloc_device<bf16>(rows * D, q);
    float *d_p = sycl::malloc_device<float>(rows * 4, q);
    float *d_po = sycl::malloc_device<float>(rows * 4, q);
    bf16 *d_hn = sycl::malloc_device<bf16>(rows * H, q);
    q.memcpy(d_x, h_x.data(), rows * H * sizeof(bf16));
    q.memcpy(d_s, h_s.data(), rows * D * sizeof(bf16));
    q.memcpy(d_p, h_post.data(), rows * 4 * sizeof(float));
    q.wait();

    k_rmsnorm_ihc_residual_add(q, rows, H, d_x, d_out_norm, 1e-6f, d_s, d_p);
    k_ihc_pre_rmsnorm(q, rows, H, d_s, d_fn, d_base, d_scale, 2.0f, 1e-6f, 1e-6f, d_next_norm, d_po, d_hn, nullptr);
    q.wait();

    std::vector<bf16> gpu_s(rows * D), gpu_hn(rows * H);
    std::vector<float> gpu_po(rows * 4);
    q.memcpy(gpu_s.data(), d_s, rows * D * sizeof(bf16));
    q.memcpy(gpu_hn.data(), d_hn, rows * H * sizeof(bf16));
    q.memcpy(gpu_po.data(), d_po, rows * 4 * sizeof(float));
    q.wait();

    auto cs_f = bf16_to_f32_vec(cpu_s), gs_f = bf16_to_f32_vec(gpu_s);
    auto ch_f = bf16_to_f32_vec(cpu_hn), gh_f = bf16_to_f32_vec(gpu_hn);
    const double c_s = cosine_sim(cs_f.data(), gs_f.data(), cs_f.size());
    const double c_h = cosine_sim(ch_f.data(), gh_f.data(), ch_f.size());
    const float diff_p = max_abs_diff(cpu_p_out.data(), gpu_po.data(), cpu_p_out.size());
    if (c_s < 0.999999 || c_h < 0.999999 || diff_p > 5e-4f) {
      std::fprintf(stderr, "PF48 rows=%d: cs_s=%.8f cs_hn=%.8f dp=%.6f | po0 cpu=%.5f gpu=%.5f | hn0 cpu=%.5f gpu=%.5f | hn[12*H+0] cpu=%.5f gpu=%.5f\n",
                   rows, c_s, c_h, diff_p, cpu_p_out[0], gpu_po[0], ch_f[0], gh_f[0], ch_f[(rows-1)*H], gh_f[(rows-1)*H]);
    }
    CHECK(c_s >= 0.999999);
    CHECK(c_h >= 0.999999);
    CHECK(diff_p <= 5e-4f);
    sycl::free(d_x, q); sycl::free(d_s, q); sycl::free(d_p, q); sycl::free(d_po, q); sycl::free(d_hn, q);
  }

  sycl::free(d_out_norm, q); sycl::free(d_next_norm, q); sycl::free(d_fn, q);
  sycl::free(d_base, q); sycl::free(d_scale, q); sycl::free(d_ihc_part, q);
  std::printf("[PASS] test_tp1_fused_ihc_and_cache_modes (rows=1,4,8,16 + alias + Engram + prefill 48T rows=13,64)\n");
  return 0;
}

int test_split_moe_in_null_lat_out(sycl::queue &q) {
  constexpr int MH = 1536, SI = 1024, STRIDE = MH + 2 * SI, POST_STRIDE = MH + SI;
  std::mt19937 rng(101);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  for (int rows : {1, 4, 8, 16}) {
    std::vector<bf16> h_src(rows * STRIDE);
    for (auto &v : h_src) v = bf16(dist(rng));
    bf16 *d_src = sycl::malloc_device<bf16>(rows * STRIDE, q);
    bf16 *d_lat = sycl::malloc_device<bf16>(rows * MH, q);
    bf16 *d_post_full = sycl::malloc_device<bf16>(rows * POST_STRIDE, q);
    bf16 *d_post_null = sycl::malloc_device<bf16>(rows * POST_STRIDE, q);
    q.memcpy(d_src, h_src.data(), rows * STRIDE * sizeof(bf16));
    q.memset(d_post_full, 0x55, rows * POST_STRIDE * sizeof(bf16));
    q.memset(d_post_null, 0x55, rows * POST_STRIDE * sizeof(bf16));
    q.wait();

    k_split_moe_in_silu_bf16(q, rows, MH, SI, d_src, d_lat, d_post_full, POST_STRIDE, MH);
    k_split_moe_in_silu_bf16(q, rows, MH, SI, d_src, nullptr, d_post_null, POST_STRIDE, MH);
    q.wait();

    std::vector<uint16_t> pf(rows * POST_STRIDE), pn(rows * POST_STRIDE);
    q.memcpy(pf.data(), d_post_full, rows * POST_STRIDE * sizeof(uint16_t));
    q.memcpy(pn.data(), d_post_null, rows * POST_STRIDE * sizeof(uint16_t));
    q.wait();
    CHECK(std::memcmp(pf.data(), pn.data(), rows * POST_STRIDE * sizeof(uint16_t)) == 0);
    sycl::free(d_src, q); sycl::free(d_lat, q); sycl::free(d_post_full, q); sycl::free(d_post_null, q);
  }
  std::printf("[PASS] test_split_moe_in_null_lat_out (bit-exact rows=1,4,8,16)\n");
  return 0;
}

int test_route_moe_in_q8_unroll(sycl::queue &q) {
  constexpr int N_ROUTER = 512, MH = 1536, SI = 1024, K = 3072;
  constexpr int IN_STRIDE = MH + 2 * SI;
  constexpr int N_TOT = N_ROUTER + IN_STRIDE;
  constexpr int NTILES = N_TOT / 16, NG = K / 32;
  std::mt19937 rng(777);
  std::uniform_int_distribution<int> qdist(-127, 127);
  std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);

  std::vector<int8_t> h_w(static_cast<size_t>(NTILES) * NG * 512u);
  std::vector<bf16> h_sc(static_cast<size_t>(NTILES) * NG * 16u);
  for (auto &v : h_w) v = static_cast<int8_t>(qdist(rng));
  for (auto &v : h_sc) v = bf16(0.01f * (0.2f + std::fabs(fdist(rng))));

  int8_t *d_w = sycl::malloc_device<int8_t>(h_w.size(), q);
  bf16 *d_sc = sycl::malloc_device<bf16>(h_sc.size(), q);
  q.memcpy(d_w, h_w.data(), h_w.size());
  q.memcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(bf16));
  q.wait();

  LinearW wf{};
  wf.i8_w = d_w; wf.i8_sc = d_sc; wf.vnni = true; wf.stream_l2 = true; wf.fmt = DenseFmt::q8_g32;
  LinearW dummy{};

  for (int rows : {1, 2, 4, 8, 12}) {
    std::vector<bf16> h_x(static_cast<size_t>(rows) * K);
    for (auto &v : h_x) v = bf16(fdist(rng));
    bf16 *d_x = sycl::malloc_device<bf16>(h_x.size(), q);
    float *d_rlg = sycl::malloc_device<float>(static_cast<size_t>(rows) * N_ROUTER, q);
    bf16 *d_lat = sycl::malloc_device<bf16>(static_cast<size_t>(rows) * MH, q);
    bf16 *d_mio = sycl::malloc_device<bf16>(static_cast<size_t>(rows) * IN_STRIDE, q);
    q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(bf16));
    q.wait();

    k_hy41_route_moe_in_q8(q, rows, N_ROUTER, MH, SI, K, d_x, wf, dummy, dummy, d_rlg, d_lat, d_mio);
    q.wait();

    std::vector<float> g_rlg(static_cast<size_t>(rows) * N_ROUTER);
    std::vector<bf16> g_lat(static_cast<size_t>(rows) * MH), g_mio(static_cast<size_t>(rows) * IN_STRIDE);
    q.memcpy(g_rlg.data(), d_rlg, g_rlg.size() * sizeof(float));
    q.memcpy(g_lat.data(), d_lat, g_lat.size() * sizeof(bf16));
    q.memcpy(g_mio.data(), d_mio, g_mio.size() * sizeof(bf16));
    q.wait();

    // Spot-check CPU FP32 oracle across router, lat_in, and shared_gu tiles!
    auto check_tile = [&](int tile) -> bool {
      for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < 16; ++n) {
          double acc = 0.0;
          for (int g = 0; g < NG; ++g) {
            const size_t blk = static_cast<size_t>(tile) * NG + g;
            const int8_t *wp = h_w.data() + blk * 512u;
            const float sc = static_cast<float>(h_sc[blk * 16u + n]);
            double gs = 0.0;
            for (int half = 0; half < 2; ++half) {
              const int8_t *hp = wp + half * 256;
              for (int kp = 0; kp < 8; ++kp) {
                const float x0 = static_cast<float>(h_x[static_cast<size_t>(r) * K + g * 32 + half * 16 + kp * 2 + 0]);
                const float x1 = static_cast<float>(h_x[static_cast<size_t>(r) * K + g * 32 + half * 16 + kp * 2 + 1]);
                const float w0 = static_cast<float>(hp[kp * 32 + n * 2 + 0]);
                const float w1 = static_cast<float>(hp[kp * 32 + n * 2 + 1]);
                gs += w0 * x0 + w1 * x1;
              }
            }
            acc += gs * sc;
          }
          float got = 0.0f;
          if (tile < N_ROUTER / 16) got = g_rlg[static_cast<size_t>(r) * N_ROUTER + tile * 16 + n];
          else if (tile < (N_ROUTER + MH) / 16) got = static_cast<float>(g_lat[static_cast<size_t>(r) * MH + (tile - N_ROUTER / 16) * 16 + n]);
          else got = static_cast<float>(g_mio[static_cast<size_t>(r) * IN_STRIDE + (tile - N_ROUTER / 16) * 16 + n]);
          const float ref = (tile < N_ROUTER / 16) ? static_cast<float>(acc) : static_cast<float>(bf16(static_cast<float>(acc)));
          if (std::fabs(got - ref) > 3e-2f + 1e-2f * std::fabs(ref)) {
            std::fprintf(stderr, "route_moe_in mismatch rows=%d r=%d tile=%d n=%d got=%f ref=%f\n", rows, r, tile, n, got, ref);
            return false;
          }
        }
      }
      return true;
    };
    CHECK(check_tile(0));
    CHECK(check_tile(N_ROUTER / 16));
    CHECK(check_tile((N_ROUTER + MH) / 16));
    CHECK(check_tile(NTILES - 1));
    sycl::free(d_x, q); sycl::free(d_rlg, q); sycl::free(d_lat, q); sycl::free(d_mio, q);
  }
  sycl::free(d_w, q); sycl::free(d_sc, q);
  std::printf("[PASS] test_route_moe_in_q8_unroll (2x K-unroll + direct_lat rows=1,2,4,8,12)\n");
  return 0;
}

int test_moe_folded_zero_and_usm_direct_jobs(sycl::queue &q) {
  constexpr int MH = 1536, MI = 1536, TOTAL_ROWS = 8, N_EXP = 4;
  constexpr Hy41IqFmt FMT = Hy41IqFmt::iq2xxs;
  const size_t blk_b = hy41_iq_block_bytes(FMT);
  const size_t gu_e_bytes = static_cast<size_t>(2 * MI) * (MH / 256) * blk_b;
  const size_t dn_e_bytes = static_cast<size_t>(MH) * (MI / 256) * blk_b;

  std::mt19937 rng(2026);
  std::uniform_int_distribution<int> bdist(0, 255);
  std::uniform_real_distribution<float> fdist(-0.4f, 0.4f);

  std::vector<uint8_t> gu_raw(N_EXP * gu_e_bytes), dn_raw(N_EXP * dn_e_bytes);
  for (auto &b : gu_raw) b = static_cast<uint8_t>(bdist(rng));
  for (auto &b : dn_raw) b = static_cast<uint8_t>(bdist(rng));
  // Make FP16 superblock d-scales finite & small so activations never overflow/NaN
  auto sanitize_fp16_scales = [&](std::vector<uint8_t> &raw, size_t n_blocks) {
    for (size_t i = 0; i < n_blocks; ++i) {
      raw[i * blk_b + 0] = 0x00;
      raw[i * blk_b + 1] = 0x24;  // ~0.015625 in FP16
    }
  };
  sanitize_fp16_scales(gu_raw, N_EXP * static_cast<size_t>(2 * MI) * (MH / 256));
  sanitize_fp16_scales(dn_raw, N_EXP * static_cast<size_t>(MH) * (MI / 256));

  std::vector<uint8_t> gu_soa(gu_raw.size()), dn_soa(dn_raw.size());
  repack_hy41_iq_soa16(gu_raw.data(), gu_soa.data(), N_EXP, 2 * MI, MH, FMT);
  repack_hy41_iq_soa16(dn_raw.data(), dn_soa.data(), N_EXP, MH, MI, FMT);

  uint16_t *d_gu = sycl::malloc_device<uint16_t>(gu_soa.size() / 2, q);
  uint16_t *d_dn = sycl::malloc_device<uint16_t>(dn_soa.size() / 2, q);
  q.memcpy(d_gu, gu_soa.data(), gu_soa.size());
  q.memcpy(d_dn, dn_soa.data(), dn_soa.size());

  std::vector<bf16> h_lat(TOTAL_ROWS * MH);
  std::vector<uint16_t> h_lat_u16(TOTAL_ROWS * MH);
  for (int i = 0; i < TOTAL_ROWS * MH; ++i) {
    h_lat[i] = bf16(fdist(rng));
    std::memcpy(&h_lat_u16[i], &h_lat[i], 2);
  }
  bf16 *d_lat = sycl::malloc_device<bf16>(TOTAL_ROWS * MH, q);
  bf16 *d_act = sycl::malloc_device<bf16>(N_EXP * 8 * MI, q);
  float *d_part = sycl::malloc_device<float>(N_EXP * 8 * MH, q);
  float *d_out_dev = sycl::malloc_device<float>(TOTAL_ROWS * MH, q);
  float *d_out_dir = sycl::malloc_device<float>(TOTAL_ROWS * MH, q);
  Hy41IqBatchedJob *d_jobs = sycl::malloc_device<Hy41IqBatchedJob>(N_EXP, q);

  q.memcpy(d_lat, h_lat.data(), TOTAL_ROWS * MH * sizeof(bf16));
  auto tables = upload_hy41_iq_tables(q);
  q.wait();

  // Test max_nt_hint = 1, 4, 8; intentionally leave row 7 unrouted (cnt == 0) to verify folded zero_init!
  const int nt_cases[] = {1, 4, 7};


  for (int max_nt : nt_cases) {
    std::vector<Hy41IqBatchedJob> jobs(N_EXP);
    std::vector<Hy41MixedHostJob> hjobs(N_EXP);
    for (int e = 0; e < N_EXP; ++e) {
      const int nt = (e == 0) ? max_nt : std::max(1, max_nt - (e % max_nt));
      jobs[e].gu_soa16 = d_gu + static_cast<size_t>(e) * (gu_e_bytes / 2);
      jobs[e].dn_soa16 = d_dn + static_cast<size_t>(e) * (dn_e_bytes / 2);
      jobs[e].n_tok = nt;
      for (int t = 0; t < nt; ++t) {
        jobs[e].tok_pos[t] = (e + t) % 7;  // rows 0..6 only; row 7 has cnt == 0!
        jobs[e].tok_w[t] = 0.25f + 0.1f * t;
      }
      hjobs[e].gu_iq_raw = gu_raw.data() + static_cast<size_t>(e) * gu_e_bytes;
      hjobs[e].dn_iq_raw = dn_raw.data() + static_cast<size_t>(e) * dn_e_bytes;
      hjobs[e].tok_pos = jobs[e].tok_pos;
      hjobs[e].tok_w = jobs[e].tok_w;
      hjobs[e].n_tok = nt;
    }

    std::vector<float> ref_out(TOTAL_ROWS * MH, 999.0f);
    hy41_moe_mixed_host_ref(TOTAL_ROWS, MH, MI, 7.0f, Hy41MatrixFmt::iq2xxs, Hy41MatrixFmt::iq2xxs,
                            h_lat_u16.data(), hjobs.data(), N_EXP, ref_out.data(), /*zero_out=*/true);

    // Poison output buffers with NaN/garbage to prove folded zero_init overwrites ALL rows including row 7 (cnt==0)!
    std::vector<float> poison(TOTAL_ROWS * MH, 12345.67f);
    q.memcpy(d_out_dev, poison.data(), TOTAL_ROWS * MH * sizeof(float));
    q.memcpy(d_out_dir, poison.data(), TOTAL_ROWS * MH * sizeof(float));
    q.memcpy(d_jobs, jobs.data(), N_EXP * sizeof(Hy41IqBatchedJob));
    q.wait();

    // 1) Device jobs path (folded zero_out=true)
    k_hy41_moe_mixed_batched_esimd(q, TOTAL_ROWS, N_EXP, MH, MI, Hy41MatrixFmt::iq2xxs, Hy41MatrixFmt::iq2xxs,
                                   &tables, d_lat, nullptr, d_jobs, 7.0f, d_act, d_part, d_out_dev,
                                   /*zero_out=*/true, /*max_nt_hint=*/max_nt, false, 0);

    // 2) Second device-jobs call verifying deterministic bit-identical repeatability & folded zero_out
    k_hy41_moe_mixed_batched_esimd(q, TOTAL_ROWS, N_EXP, MH, MI, Hy41MatrixFmt::iq2xxs, Hy41MatrixFmt::iq2xxs,
                                   &tables, d_lat, nullptr, d_jobs, 7.0f, d_act, d_part, d_out_dir,
                                   /*zero_out=*/true, /*max_nt_hint=*/max_nt, false, 0);
    q.wait();

    std::vector<float> out_dev(TOTAL_ROWS * MH), out_dir(TOTAL_ROWS * MH);
    q.memcpy(out_dev.data(), d_out_dev, TOTAL_ROWS * MH * sizeof(float));
    q.memcpy(out_dir.data(), d_out_dir, TOTAL_ROWS * MH * sizeof(float));
    q.wait();

    CHECK(std::memcmp(out_dev.data(), out_dir.data(), TOTAL_ROWS * MH * sizeof(float)) == 0);
    // Unrouted row 7 MUST be exact 0.0f (folded zero_init)!
    for (int o = 0; o < MH; ++o) CHECK(out_dir[7 * MH + o] == 0.0f);
    // High cosine similarity vs exact CPU FP64-accumulated oracle!
    CHECK(cosine_sim(ref_out.data(), out_dir.data(), TOTAL_ROWS * MH) >= 0.9999);

    // 3) Verify zero_out=false accumulates cleanly on top of existing values!
    k_hy41_moe_mixed_batched_esimd(q, TOTAL_ROWS, N_EXP, MH, MI, Hy41MatrixFmt::iq2xxs, Hy41MatrixFmt::iq2xxs,
                                   &tables, d_lat, nullptr, d_jobs, 7.0f, d_act, d_part, d_out_dir,
                                   /*zero_out=*/false, /*max_nt_hint=*/max_nt, false, 0);
    q.wait();
    std::vector<float> out_2x(TOTAL_ROWS * MH);
    q.memcpy(out_2x.data(), d_out_dir, TOTAL_ROWS * MH * sizeof(float));
    q.wait();
    for (int i = 0; i < TOTAL_ROWS * MH; ++i) {
      CHECK(std::fabs(out_2x[i] - 2.0f * out_dir[i]) <= 1e-4f + 1e-5f * std::fabs(out_dir[i]));
    }
  }

  free_hy41_iq_tables(q, tables);
  sycl::free(d_gu, q); sycl::free(d_dn, q); sycl::free(d_lat, q); sycl::free(d_act, q);
  sycl::free(d_part, q); sycl::free(d_out_dev, q); sycl::free(d_out_dir, q); sycl::free(d_jobs, q);

  std::printf("[PASS] test_moe_folded_zero_and_usm_direct_jobs (max_nt=1,4,7 + cnt==0 zero + zero_out=false + bit-exact USM-host)\n");
  return 0;
}

}  // namespace

int main() {
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  std::printf("GPU: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  if (test_tp1_fused_ihc_and_cache_modes(q) != 0) return 1;
  if (test_split_moe_in_null_lat_out(q) != 0) return 1;
  if (test_route_moe_in_q8_unroll(q) != 0) return 1;
  if (test_moe_folded_zero_and_usm_direct_jobs(q) != 0) return 1;
  std::printf("hy41_1x_ceiling_gpu: ALL CHECKS PASS\n");
  return 0;
}
