// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/arch/hy41/cold_fastpath.hpp"
#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace xenithium::arch::hy41;

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                              \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));          \
      ++g_fail;                                                                       \
    }                                                                                 \
  } while (0)

uint16_t f32_to_bf16_simple(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

void set_env_str(const char *k, const char *v) {
#if defined(_WIN32)
  _putenv_s(k, v ? v : "");
#else
  if (v) setenv(k, v, 1);
  else unsetenv(k);
#endif
}

void test_adaptive_thread_and_tile_policies() {
  // Adaptive thread policy
  for (int nt : {1, 4, 8, 16, 24, 32, 64}) {
    CHECK(select_hy41_cpu_active_threads(nt, 0, 0, true) == 1, "n_sub=0 -> 1");
    CHECK(select_hy41_cpu_active_threads(nt, 1, 1, false) == nt, "fastpath=false -> full n_threads");
    const int a1_s = select_hy41_cpu_active_threads(nt, 1, 1, true);
    const int a1_l = select_hy41_cpu_active_threads(nt, 1, 4, true);
    const int a2_s = select_hy41_cpu_active_threads(nt, 2, 2, true);
    const int a3_s = select_hy41_cpu_active_threads(nt, 3, 3, true);
    const int a4 = select_hy41_cpu_active_threads(nt, 4, 4, true);
    const int a16 = select_hy41_cpu_active_threads(nt, 16, 16, true);
    CHECK(a1_s >= 1 && a1_s <= nt, "a1_s bounds");
    CHECK(a1_l >= a1_s && a1_l <= nt, "a1_l bounds");
    CHECK(a2_s >= a1_s && a2_s <= nt, "a2_s bounds");
    CHECK(a3_s >= a1_s && a3_s <= nt, "a3_s bounds");
    CHECK(a4 >= a3_s && a4 <= std::min(nt, 32), "n_sub=4 stays in hot tier <=32");
    CHECK(a16 == nt, "n_sub>=16 uses full n_threads");
  }
  CHECK(select_hy41_cpu_active_threads(64, 1, 1, true) == 24, "64T ne=1 k=1 -> 24T");
  CHECK(select_hy41_cpu_active_threads(64, 1, 4, true) == 32, "64T ne=1 k=4 -> 32T");
  CHECK(select_hy41_cpu_active_threads(64, 2, 2, true) == 32, "64T ne=2 k=2 -> 32T");
  CHECK(select_hy41_cpu_active_threads(64, 3, 3, true) == 32, "64T ne=3 k=3 -> 32T");
  CHECK(select_hy41_cpu_active_threads(64, 8, 8, true) == 32, "64T ne=8 -> 32T hot tier");
  CHECK(select_hy41_cpu_active_threads(64, 16, 16, true) == 64, "64T ne=16 -> 64T burst tier");
  CHECK(select_hy41_cpu_active_threads(16, 1, 1, true) == 16, "16T ne=1 -> 16T");
  CHECK(select_hy41_cpu_active_threads(16, 2, 2, true) == 16, "16T ne=2 -> 16T");

  // Stage A tile_a: keeps fused Q8_32 (tile_a==32) when H=0, uses tile_a==16 when H=128 at ne<=3
  CHECK(select_hy41_cpu_tile_a(1, 1536, false, true, true, true, 0, 24, true) == 32,
        "H=0 IQ Q8_32 ne=1 keeps tile_a=32 for fused parallel Q8");
  CHECK(select_hy41_cpu_tile_a(2, 1536, false, true, true, true, 0, 32, true) == 32,
        "H=0 IQ Q8_32 ne=2 keeps tile_a=32 for fused parallel Q8");
  CHECK(select_hy41_cpu_tile_a(1, 1536, false, true, true, true, 128, 24, true) == 16,
        "H=128 ne=1 uses tile_a=16");
  CHECK(select_hy41_cpu_tile_a(3, 1536, false, true, true, true, 128, 32, true) == 16,
        "H=128 ne=3 uses tile_a=16");
  CHECK(select_hy41_cpu_tile_a(4, 1536, false, true, true, true, 128, 64, true) == 32,
        "H=128 ne=4 uses tile_a=32");
  CHECK(select_hy41_cpu_tile_a(1, 1536, false, true, true, true, 0, 24, false) == 16,
        "legacy mode keeps tile_a=16 at ne=1");

  // Stage B tile_b
  CHECK(select_hy41_cpu_tile_b(3, 1536, true) == 16, "fastpath tile_b=16 at ne=3");
  CHECK(select_hy41_cpu_tile_b(3, 1536, false) == 32, "legacy tile_b=32 at ne=3");
  CHECK(select_hy41_cpu_tile_b(4, 1536, true) == 32, "fastpath tile_b=32 at ne=4");
}

void test_row_span() {
  const auto sp0 = compute_hy41_cold_row_span(8, nullptr, 0);
  CHECK(sp0.empty() && sp0.span_rows() == 0, "empty jobs -> empty span");

  int32_t p1[1] = {5};
  Hy41CpuExpertJob j1{};
  j1.tok_pos = p1;
  j1.n_tok = 1;
  const auto sp1 = compute_hy41_cold_row_span(8, &j1, 1);
  CHECK(!sp1.empty() && sp1.min_row == 5 && sp1.max_row == 5 && sp1.n_touched == 1 && sp1.span_rows() == 1,
        "single middle row span");

  int32_t p2[3] = {6, 2, 6};
  Hy41CpuExpertJob j2{};
  j2.tok_pos = p2;
  j2.n_tok = 3;
  Hy41CpuExpertJob both[2] = {j1, j2};
  const auto sp2 = compute_hy41_cold_row_span(8, both, 2);
  CHECK(sp2.min_row == 2 && sp2.max_row == 6 && sp2.n_touched == 3 && sp2.span_rows() == 5,
        "multi-job sparse span with dup");

  // Large total_rows > 64 path
  int32_t p3[2] = {10, 95};
  Hy41CpuExpertJob j3{};
  j3.tok_pos = p3;
  j3.n_tok = 2;
  const auto sp3 = compute_hy41_cold_row_span(128, &j3, 1);
  CHECK(sp3.min_row == 10 && sp3.max_row == 95 && sp3.n_touched == 2 && sp3.span_rows() == 86,
        "total_rows > 64 span");

  // Out-of-range throws
  bool threw = false;
  int32_t pbad[1] = {8};
  Hy41CpuExpertJob jbad{};
  jbad.tok_pos = pbad;
  jbad.n_tok = 1;
  try {
    (void)compute_hy41_cold_row_span(8, &jbad, 1);
  } catch (const std::out_of_range &) {
    threw = true;
  }
  CHECK(threw, "out-of-range tok_pos throws");
}

void test_int4_and_iq_parity() {
  const int H = 512, I = 512, rows = 8;
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<uint16_t> lat_in(static_cast<size_t>(rows) * H);
  for (auto &v : lat_in) v = f32_to_bf16_simple(dist(rng));

  // Build synthetic INT4 experts
  const int n_exp = 6;
  const size_t gu_pk_e = static_cast<size_t>(2 * I) * (H / 8);
  const size_t gu_sc_e = static_cast<size_t>(2 * I) * (H / 128);
  const size_t dn_pk_e = static_cast<size_t>(H) * (I / 8);
  const size_t dn_sc_e = static_cast<size_t>(H) * (I / 128);
  std::vector<std::vector<uint32_t>> gu_pk(n_exp), dn_pk(n_exp);
  std::vector<std::vector<uint16_t>> gu_sc(n_exp), dn_sc(n_exp);
  for (int e = 0; e < n_exp; ++e) {
    gu_pk[e].resize(gu_pk_e);
    dn_pk[e].resize(dn_pk_e);
    gu_sc[e].resize(gu_sc_e);
    dn_sc[e].resize(dn_sc_e);
    for (auto &u : gu_pk[e]) u = rng();
    for (auto &u : dn_pk[e]) u = rng();
    for (auto &s : gu_sc[e]) s = f32_to_bf16_simple(0.01f + 0.02f * std::abs(dist(rng)));
    for (auto &s : dn_sc[e]) s = f32_to_bf16_simple(0.01f + 0.02f * std::abs(dist(rng)));
  }

  // Build synthetic IQ weights for IQ2_XXS(1), IQ1_S(2), IQ1_M(5)
  auto iq_blk_b = [](uint8_t f) -> size_t { return f == 4 ? 110u : (f == 3 ? 82u : (f == 1 ? 66u : (f == 5 ? 56u : 50u))); };
  auto make_iq_buf = [&](size_t rows_m, size_t cols_k, uint8_t fmt) {
    const size_t blk_b = iq_blk_b(fmt);
    const size_t nb = rows_m * (cols_k / 256u);
    std::vector<uint8_t> buf(nb * blk_b, 0u);
    for (size_t b = 0; b < nb; ++b) {
      uint8_t *p = buf.data() + b * blk_b;
      // Set valid small FP16 scale at offset 0 (0x2800 = 0.03125) except IQ1_M where scales live in tail
      if (fmt != 5) {
        p[0] = 0x00;
        p[1] = 0x28;
        for (size_t k = 2; k < blk_b; ++k) p[k] = static_cast<uint8_t>(rng() & 0xFFu);
      } else {
        for (size_t k = 0; k < blk_b; ++k) p[k] = static_cast<uint8_t>(rng() & 0x3Fu);
      }
    }
    return buf;
  };

  set_env_str("XEN_HY41_COLD_FASTPATH", "0");
  Hy41CpuMoePool pool_ref(16);
  set_env_str("XEN_HY41_COLD_FASTPATH", "1");
  Hy41CpuMoePool pool_fast_1(1);
  Hy41CpuMoePool pool_fast_16(16);
  Hy41CpuMoePool pool_fast_32(32);

  // Test 1: INT4 sparse single-row (direct_write_out!), multi-expert, zero_out=true/false, and duplicate tok_pos guard!
  struct Case {
    int ne;
    std::vector<int32_t> pos;
    std::vector<float> w;
    bool zero_out;
    int had;
  };
  const std::vector<Case> int4_cases = {
      {1, {5}, {0.75f}, true, 0},              // direct_write_out + sparse single row
      {1, {2, 6}, {0.4f, 0.6f}, false, 0},     // direct_write_out + zero_out=false
      {1, {3, 3}, {0.3f, 0.7f}, true, 0},      // duplicate tok_pos guard (MUST NOT race!)
      {1, {1, 4, 7}, {0.2f, 0.5f, 0.3f}, true, 128},  // H128 + direct_write_out
      {2, {0, 5}, {0.6f, 0.4f}, true, 128},    // ne=2 H128
      {3, {1, 3, 7}, {0.3f, 0.3f, 0.4f}, true, 0},
      {6, {0, 2, 4, 6}, {0.25f, 0.25f, 0.25f, 0.25f}, true, 128},
  };
  for (const auto &c : int4_cases) {
    std::vector<Hy41CpuExpertJob> jobs(static_cast<size_t>(c.ne));
    for (int e = 0; e < c.ne; ++e) {
      jobs[static_cast<size_t>(e)].gu_packed = gu_pk[static_cast<size_t>(e)].data();
      jobs[static_cast<size_t>(e)].gu_scale_bf16 = gu_sc[static_cast<size_t>(e)].data();
      jobs[static_cast<size_t>(e)].dn_packed = dn_pk[static_cast<size_t>(e)].data();
      jobs[static_cast<size_t>(e)].dn_scale_bf16 = dn_sc[static_cast<size_t>(e)].data();
      jobs[static_cast<size_t>(e)].tok_pos = c.pos.data();
      jobs[static_cast<size_t>(e)].tok_w = c.w.data();
      jobs[static_cast<size_t>(e)].n_tok = static_cast<int>(c.pos.size());
    }
    std::vector<float> ref(static_cast<size_t>(rows) * H, c.zero_out ? 99.0f : 1.25f);
    std::vector<float> out1(ref), out16(ref), out32(ref);
    pool_ref.execute(rows, H, I, 7.0f, lat_in.data(), jobs.data(), c.ne, ref.data(), c.zero_out, c.had);
    pool_fast_1.execute(rows, H, I, 7.0f, lat_in.data(), jobs.data(), c.ne, out1.data(), c.zero_out, c.had);
    pool_fast_16.execute(rows, H, I, 7.0f, lat_in.data(), jobs.data(), c.ne, out16.data(), c.zero_out, c.had);
    pool_fast_32.execute(rows, H, I, 7.0f, lat_in.data(), jobs.data(), c.ne, out32.data(), c.zero_out, c.had);
    CHECK(std::memcmp(ref.data(), out1.data(), ref.size() * sizeof(float)) == 0, "INT4 fast(1T) bit-exact vs ref");
    CHECK(std::memcmp(ref.data(), out16.data(), ref.size() * sizeof(float)) == 0, "INT4 fast(16T) bit-exact vs ref");
    CHECK(std::memcmp(ref.data(), out32.data(), ref.size() * sizeof(float)) == 0, "INT4 fast(32T) bit-exact vs ref");
    if (c.had == 0 && c.zero_out) {
      std::vector<float> scalar(static_cast<size_t>(rows) * H, 0.0f);
      hy41_cpu_moe_int4_scalar_ref(rows, H, I, 7.0f, lat_in.data(), jobs.data(), c.ne, scalar.data(), true);
      float max_diff = 0.0f;
      for (size_t i = 0; i < scalar.size(); ++i) max_diff = std::max(max_diff, std::abs(scalar[i] - out32[i]));
      CHECK(max_diff < 1e-4f, "INT4 fast matches scalar oracle");
    }
  }

  // Test 2: IQ2_XXS(1), IQ1_S(2), IQ1_M(5) across H=0 and H=128, ne=1,2,3,4 (exact bit parity vs ref!)
  for (uint8_t fmt : {uint8_t{1}, uint8_t{2}, uint8_t{5}}) {
    std::vector<std::vector<uint8_t>> gu_iq(4), dn_iq(4);
    for (int e = 0; e < 4; ++e) {
      gu_iq[static_cast<size_t>(e)] = make_iq_buf(static_cast<size_t>(2 * I), static_cast<size_t>(H), fmt);
      dn_iq[static_cast<size_t>(e)] = make_iq_buf(static_cast<size_t>(H), static_cast<size_t>(I), fmt);
    }
    for (int had : {0, 128}) {
      for (int ne : {1, 2, 3, 4}) {
        int32_t pos[2] = {2, 6};
        float w[2] = {0.55f, 0.45f};
        std::vector<Hy41CpuExpertJob> jobs(static_cast<size_t>(ne));
        for (int e = 0; e < ne; ++e) {
          jobs[static_cast<size_t>(e)].gu_iq_raw = gu_iq[static_cast<size_t>(e)].data();
          jobs[static_cast<size_t>(e)].dn_iq_raw = dn_iq[static_cast<size_t>(e)].data();
          jobs[static_cast<size_t>(e)].gu_fmt = fmt;
          jobs[static_cast<size_t>(e)].dn_fmt = fmt;
          jobs[static_cast<size_t>(e)].tok_pos = pos;
          jobs[static_cast<size_t>(e)].tok_w = w;
          jobs[static_cast<size_t>(e)].n_tok = (ne == 1) ? 1 : 2;
        }
        std::vector<float> ref(static_cast<size_t>(rows) * H, 7.0f);
        std::vector<float> fast(static_cast<size_t>(rows) * H, 7.0f);
        pool_ref.execute(rows, H, I, 7.0f, lat_in.data(), jobs.data(), ne, ref.data(), true, had);
        pool_fast_32.execute(rows, H, I, 7.0f, lat_in.data(), jobs.data(), ne, fast.data(), true, had);
        CHECK(std::memcmp(ref.data(), fast.data(), ref.size() * sizeof(float)) == 0,
              "IQ fastpath bit-exact vs legacy ref");
        // Verify untouched rows are strictly 0.0f
        for (int r = 0; r < rows; ++r) {
          if (r == 2 || (ne > 1 && r == 6)) continue;
          for (int c = 0; c < H; ++c) {
            if (fast[static_cast<size_t>(r) * H + static_cast<size_t>(c)] != 0.0f) {
              CHECK(false, "untouched row must remain 0.0f");
              break;
            }
          }
        }
      }
    }
  }
}

void test_dekker_sleep_wake_torture() {
  // Force aggressive spin->sleep transitions across hot & burst tiers to torture-test Dekker wake protocol!
  set_env_str("XEN_HY41_COLD_FASTPATH", "1");
  set_env_str("XEN_HY41_CPU_HOT_SPIN_US", "20");
  set_env_str("XEN_HY41_CPU_BURST_SPIN_US", "10");

  const int H = 256, I = 256, rows = 4;
  std::mt19937 rng(777);
  std::vector<uint16_t> lat_in(static_cast<size_t>(rows) * H, f32_to_bf16_simple(0.25f));
  const size_t gu_pk_e = static_cast<size_t>(2 * I) * (H / 8);
  const size_t gu_sc_e = static_cast<size_t>(2 * I) * (H / 128);
  const size_t dn_pk_e = static_cast<size_t>(H) * (I / 8);
  const size_t dn_sc_e = static_cast<size_t>(H) * (I / 128);
  std::vector<uint32_t> gu_pk(gu_pk_e, 0x88889999u), dn_pk(dn_pk_e, 0x99998888u);
  std::vector<uint16_t> gu_sc(gu_sc_e, f32_to_bf16_simple(0.02f)), dn_sc(dn_sc_e, f32_to_bf16_simple(0.02f));
  int32_t pos[2] = {1, 3};
  float w[2] = {0.5f, 0.5f};

  Hy41CpuMoePool pool(40);  // exercises 40T burst (ne=16) <-> 24T (ne=1) <-> 32T (ne=2,4) active-set transitions
  const int nes[4] = {1, 2, 4, 16};
  std::vector<float> expected_ne[4];
  for (int idx = 0; idx < 4; ++idx) {
    const int ne = nes[idx];
    std::vector<Hy41CpuExpertJob> jobs(static_cast<size_t>(ne));
    for (int e = 0; e < ne; ++e) {
      jobs[static_cast<size_t>(e)].gu_packed = gu_pk.data();
      jobs[static_cast<size_t>(e)].gu_scale_bf16 = gu_sc.data();
      jobs[static_cast<size_t>(e)].dn_packed = dn_pk.data();
      jobs[static_cast<size_t>(e)].dn_scale_bf16 = dn_sc.data();
      jobs[static_cast<size_t>(e)].tok_pos = pos;
      jobs[static_cast<size_t>(e)].tok_w = w;
      jobs[static_cast<size_t>(e)].n_tok = 2;
    }
    expected_ne[idx].resize(static_cast<size_t>(rows) * H, 0.0f);
    pool.execute(rows, H, I, 7.0f, lat_in.data(), jobs.data(), ne, expected_ne[idx].data(), true, 0);
  }

  std::vector<float> got(static_cast<size_t>(rows) * H, 0.0f);
  for (int iter = 0; iter < 300; ++iter) {
    const int idx = iter % 4;
    const int ne = nes[idx];  // alternates ne=1,2,4 (hot tier) and ne=16 (burst tier)!
    if ((iter % 3) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(15 + (iter % 60)));
    }
    std::vector<Hy41CpuExpertJob> jobs(static_cast<size_t>(ne));
    for (int e = 0; e < ne; ++e) {
      jobs[static_cast<size_t>(e)].gu_packed = gu_pk.data();
      jobs[static_cast<size_t>(e)].gu_scale_bf16 = gu_sc.data();
      jobs[static_cast<size_t>(e)].dn_packed = dn_pk.data();
      jobs[static_cast<size_t>(e)].dn_scale_bf16 = dn_sc.data();
      jobs[static_cast<size_t>(e)].tok_pos = pos;
      jobs[static_cast<size_t>(e)].tok_w = w;
      jobs[static_cast<size_t>(e)].n_tok = 2;
    }
    pool.execute(rows, H, I, 7.0f, lat_in.data(), jobs.data(), ne, got.data(), true, 0);
    if (std::memcmp(got.data(), expected_ne[idx].data(), got.size() * sizeof(float)) != 0) {
      CHECK(false, "Dekker stress wave output mismatch");
      break;
    }
  }
  set_env_str("XEN_HY41_CPU_HOT_SPIN_US", nullptr);
  set_env_str("XEN_HY41_CPU_BURST_SPIN_US", nullptr);
}

}  // namespace

int main() {
  test_adaptive_thread_and_tile_policies();
  test_row_span();
  test_int4_and_iq_parity();
  test_dekker_sleep_wake_torture();
  if (g_fail != 0) {
    std::fprintf(stderr, "test_hy41_cold_fastpath_host: %d FAILURES\n", g_fail);
    return 1;
  }
  std::printf("PASS: test_hy41_cold_fastpath_host (policies, row_span, INT4+IQ bit-exact parity, 300-wave Dekker stress)\n");
  return 0;
}
