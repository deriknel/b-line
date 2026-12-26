// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
//
// Standalone parity & EPYC roofline benchmark suite for Hy4.1-flash Deliverables A & B:
//   - Deliverable A: Hy41CpuMoePool (AVX2+FMA multi-threaded INT4-g128, k=1,4,8, async overlap)
//                    vs FP64 scalar reference + Hy41HotRanker (HY41XRC1 save/load/checksum/Zipf capture)
//   - Deliverable B: Multi-row (k=1,4,8) BMG ESIMD INT4-g128 + Wave 2 SOA-16 IQ3_S / IQ2_S / IQ2_XXS
//                    host reference & SOA-16 round-trip + opt-in live GPU parity (XEN_HY41_PERF_GPU=1)
#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"
#include "xenithium/arch/hy41/hy41_moe_esimd.hpp"
#include "nemochonk/iq_grids.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace xenithium::arch::hy41;

namespace {

int g_pass = 0, g_fail = 0;

void check(bool cond, const char *msg) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", msg);
  }
}

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

uint16_t f32_to_fp16(float f) {
  // Exact enough for positive small test scales (0.001..0.5)
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  uint32_t sign = (x >> 16) & 0x8000u;
  int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = (x >> 13) & 0x03FFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

float max_abs_err(const std::vector<float> &a, const std::vector<float> &b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

struct SyntheticInt4Expert {
  std::vector<uint32_t> gu_pk;
  std::vector<uint16_t> gu_sc;
  std::vector<uint32_t> dn_pk;
  std::vector<uint16_t> dn_sc;
};

SyntheticInt4Expert make_int4_expert(std::mt19937 &rng, int H, int I, bool stress_clamp = false) {
  SyntheticInt4Expert e;
  e.gu_pk.resize(static_cast<size_t>(2 * I) * static_cast<size_t>(H / 8));
  e.gu_sc.resize(static_cast<size_t>(2 * I) * static_cast<size_t>(H / 128));
  e.dn_pk.resize(static_cast<size_t>(H) * static_cast<size_t>(I / 8));
  e.dn_sc.resize(static_cast<size_t>(H) * static_cast<size_t>(I / 128));

  std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);
  std::uniform_real_distribution<float> scd(stress_clamp ? 0.08f : 0.005f, stress_clamp ? 0.25f : 0.025f);
  for (auto &v : e.gu_pk) v = u32d(rng);
  for (auto &v : e.gu_sc) v = f32_to_bf16(scd(rng));
  for (auto &v : e.dn_pk) v = u32d(rng);
  for (auto &v : e.dn_sc) v = f32_to_bf16(scd(rng));
  return e;
}

void test_cpu_moe_parity_and_async() {
  std::mt19937 rng(42);
  const int H = 512, I = 512;  // fast parity geometry (multiple of 128 & 256)
  const float limit = 10.0f;
  Hy41CpuMoePool pool(8);
  std::printf("[CPU MoE] threads=%d avx2=%d\n", pool.num_threads(), pool.using_avx2() ? 1 : 0);

  std::vector<SyntheticInt4Expert> exps;
  for (int e = 0; e < 4; ++e) exps.push_back(make_int4_expert(rng, H, I, e == 3));

  std::uniform_real_distribution<float> xd(-1.5f, 1.5f);
  for (int k : {1, 4, 8}) {
    const int total_rows = std::max(k, 8);
    std::vector<uint16_t> lat_in(static_cast<size_t>(total_rows) * static_cast<size_t>(H));
    for (auto &v : lat_in) v = f32_to_bf16(xd(rng));

    std::vector<std::vector<int32_t>> pos(4);
    std::vector<std::vector<float>> wts(4);
    std::vector<Hy41CpuExpertJob> jobs(4);
    for (int e = 0; e < 4; ++e) {
      const int nt = (e == 0) ? k : std::max(1, k - (e % k));
      for (int t = 0; t < nt; ++t) {
        pos[static_cast<size_t>(e)].push_back((t + e) % total_rows);
        wts[static_cast<size_t>(e)].push_back(0.15f + 0.1f * static_cast<float>(e));
      }
      jobs[static_cast<size_t>(e)] = {exps[static_cast<size_t>(e)].gu_pk.data(),
                                      exps[static_cast<size_t>(e)].gu_sc.data(),
                                      exps[static_cast<size_t>(e)].dn_pk.data(),
                                      exps[static_cast<size_t>(e)].dn_sc.data(),
                                      pos[static_cast<size_t>(e)].data(),
                                      wts[static_cast<size_t>(e)].data(),
                                      nt};
    }

    std::vector<float> ref(static_cast<size_t>(total_rows) * static_cast<size_t>(H));
    std::vector<float> got_sync(ref.size());
    std::vector<float> got_async(ref.size());

    hy41_cpu_moe_int4_scalar_ref(total_rows, H, I, limit, lat_in.data(), jobs.data(), 4, ref.data(), true);
    pool.execute(total_rows, H, I, limit, lat_in.data(), jobs.data(), 4, got_sync.data(), true);
    pool.submit_async(total_rows, H, I, limit, lat_in.data(), jobs.data(), 4, got_async.data(), true);
    pool.wait_async();

    const float err_sync = max_abs_err(ref, got_sync);
    const float err_async = max_abs_err(got_sync, got_async);
    std::printf("[PASS] CPU INT4-g128 k=%d: max_err_vs_scalar=%.2e async_diff=%.2e\n", k, err_sync, err_async);
    check(err_sync < 1e-3f, "CPU AVX2 INT4-g128 matches scalar reference (< 1e-3)");
    check(err_async == 0.0f, "CPU async submit/wait matches sync bit-for-bit");
  }
}

void test_hot_ranker() {
  Hy41HotRanker ranker(41, 512);
  // Zipf-skewed routes on layer 0: top 120 experts receive ~75% of routes
  for (int e = 0; e < 512; ++e) {
    const int weight = (e >= 392) ? 50 : 5;  // put hottest experts at high IDs [392..511]
    std::vector<int32_t> ids(static_cast<size_t>(weight), e);
    ranker.record(0, ids.data(), weight);
  }
  const auto pl_1x = ranker.build_placement(0, 0, 512, 120);
  const double hit_ranked = ranker.hot_hit_rate(0, pl_1x);
  check(pl_1x.slot_to_global[0] == 392, "hottest expert placed at VRAM slot 0");
  check(pl_1x.local_global_to_slot[392] == 0, "O(1) local_global_to_slot maps global 392 -> slot 0");
  check(hit_ranked > 0.70, "Zipf hot placement captures > 70% of routes in 120 VRAM slots");

  const std::string tmp = "/tmp/test_hy41_ranker.xrc";
  std::string err;
  check(ranker.save(tmp, &err), "Hy41HotRanker::save succeeds");
  Hy41HotRanker loaded(41, 512);
  check(loaded.load(tmp, &err), "Hy41HotRanker::load succeeds with valid checksum");
  check(loaded.count(0, 400) == 50ull && loaded.count(0, 10) == 5ull, "loaded counts match saved counts");

  // Flip 1 byte in payload -> checksum MUST reject!
  {
    FILE *f = std::fopen(tmp.c_str(), "r+b");
    if (f) {
      std::fseek(f, 32, SEEK_SET);
      uint8_t b = 0;
      if (std::fread(&b, 1, 1, f) == 1) {
        b ^= 0xFFu;
        std::fseek(f, 32, SEEK_SET);
        std::fwrite(&b, 1, 1, f);
      }
      std::fclose(f);
    }
  }
  Hy41HotRanker bad(41, 512);
  check(!bad.load(tmp, &err), "corrupted HY41XRC1 rejected by checksum");
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
  std::printf("[PASS] Hy41HotRanker HY41XRC1 save/load/checksum/Zipf (hit_rate=%.1f%%)\n", hit_ranked * 100.0);
}

void test_iq_soa16_and_dequant() {
  std::mt19937 rng(1234);
  std::uniform_int_distribution<int> bd(0, 255);
  const int H = 512, I = 512;

  for (Hy41IqFmt fmt : {Hy41IqFmt::iq3s, Hy41IqFmt::iq2s, Hy41IqFmt::iq2xxs}) {
    const size_t bb = hy41_iq_block_bytes(fmt);
    const size_t h_rb = static_cast<size_t>(H / 256) * bb;
    std::vector<uint8_t> raw(static_cast<size_t>(2 * I) * h_rb);
    for (auto &b : raw) b = static_cast<uint8_t>(bd(rng));
    // Set clean valid fp16 scales at offset 0 of every block so no NaN/Inf
    const uint16_t d16 = f32_to_fp16(0.01f);
    for (int r = 0; r < 2 * I; ++r) {
      for (int bk = 0; bk < H / 256; ++bk) {
        uint8_t *p = raw.data() + static_cast<size_t>(r) * h_rb + static_cast<size_t>(bk) * bb;
        p[0] = static_cast<uint8_t>(d16 & 0xFFu);
        p[1] = static_cast<uint8_t>(d16 >> 8);
      }
    }

    // Check IQ3_S exact bit-parity against nemochonk::iq::dequant_iq3_s_row!
    if (fmt == Hy41IqFmt::iq3s) {
      std::vector<float> d1(static_cast<size_t>(H)), d2(static_cast<size_t>(H));
      dequant_hy41_iq_row_host(raw.data(), d1.data(), H, fmt);
      xenithium::nemochonk::iq::dequant_iq3_s_row(raw.data(), d2.data(), H);
      check(max_abs_err(d1, d2) == 0.0f, "IQ3_S host dequant matches nemochonk::iq::dequant_iq3_s_row bit-for-bit");
    }

    // Verify SOA-16 repack preserves every single uint16 lane reversibly!
    std::vector<uint8_t> soa(raw.size());
    repack_hy41_iq_soa16(raw.data(), soa.data(), 1, 2 * I, H, fmt);
    const int nb = H / 256;
    const int n_u16 = static_cast<int>(bb / 2);
    const auto *raw16 = reinterpret_cast<const uint16_t *>(raw.data());
    const auto *soa16 = reinterpret_cast<const uint16_t *>(soa.data());
    bool exact = true;
    for (int r = 0; r < 2 * I && exact; ++r) {
      const int nt = r / 16, lane = r % 16;
      for (int bk = 0; bk < nb && exact; ++bk) {
        for (int u = 0; u < n_u16; ++u) {
          const uint16_t a = raw16[(static_cast<size_t>(r) * static_cast<size_t>(nb) + static_cast<size_t>(bk)) * static_cast<size_t>(n_u16) + static_cast<size_t>(u)];
          const uint16_t b = soa16[((static_cast<size_t>(nt) * static_cast<size_t>(nb) + static_cast<size_t>(bk)) * static_cast<size_t>(n_u16) + static_cast<size_t>(u)) * 16u + static_cast<size_t>(lane)];
          if (a != b) {
            exact = false;
            break;
          }
        }
      }
    }
    check(exact, "SOA-16 repack lossless round-trip exact");
  }
  std::printf("[PASS] Wave 2 IQ3_S / IQ2_S / IQ2_XXS host dequant & SOA-16 repack verified\n");
  {
    const int E = 2, N = 32, K = 256, n_grp = K / 128, k_u32 = K / 8;
    std::vector<uint32_t> pk_in(E * N * k_u32), pk_out(E * N * k_u32, 0);
    std::vector<uint16_t> sc_in(E * N * n_grp), sc_out(E * N * n_grp, 0);
    for (size_t i = 0; i < pk_in.size(); ++i) pk_in[i] = static_cast<uint32_t>(i * 2654435761u + 7u);
    for (size_t i = 0; i < sc_in.size(); ++i) sc_in[i] = static_cast<uint16_t>(0x3C00u + (i & 0xFFu));
    repack_hy41_int4_soa16(pk_in.data(), sc_in.data(), E, N, K, pk_out.data(), sc_out.data());
    bool ok = true;
    for (int e = 0; e < E && ok; ++e) {
      for (int r = 0; r < N && ok; ++r) {
        const int tile = r >> 4, lane = r & 15;
        for (int g = 0; g < n_grp && ok; ++g) {
          const uint16_t s0 = sc_in[(e * N + r) * n_grp + g];
          const uint16_t s1 = sc_out[((e * (N / 16) + tile) * n_grp + g) * 16 + lane];
          if (s0 != s1) ok = false;
          for (int w = 0; w < 16 && ok; ++w) {
            const uint32_t p0 = pk_in[(e * N + r) * k_u32 + g * 16 + w];
            const uint32_t p1 = pk_out[(((e * (N / 16) + tile) * n_grp + g) * 16 + w) * 16 + lane];
            if (p0 != p1) ok = false;
          }
        }
      }
    }
    check(ok, "INT4-g128 SOA-16 host repack exact bijective mapping");
  }

  // Exact algebraic proof for IQ decode s8x8 kernel helpers:
  // (a) kSignsIq2xs[i] == i | ((popcount(i) & 1) << 7) for all i in 0..127 (hardware cbit parity)
  {
    bool ok = true;
    for (uint32_t i = 0; i < 128u; ++i) {
      const uint32_t expected = i | ((static_cast<uint32_t>(__builtin_popcount(i)) & 1u) << 7);
      if (xenithium::nemochonk::iq::kSignsIq2xs[i] != expected) ok = false;
    }
    check(ok, "IQ2_XXS cbit parity matches kSignsIq2xs[0..127] bit-for-bit");
  }
  // (b) 5-op SIMD-in-a-word 2's complement sign-flip exact across ALL IQ2_XXS / IQ2_S / IQ3_S grids x 16 masks
  {
    bool ok = true;
    auto verify_u32 = [&](uint32_t g32) {
      for (uint32_t s = 0; s < 16u; ++s) {
        const uint32_t ones = (s * 0x00204081u) & 0x01010101u;
        const uint32_t mask = ones * 0xFFu;
        const uint32_t got = (g32 ^ mask) + ones;
        for (int b = 0; b < 4; ++b) {
          const int orig = static_cast<int>((g32 >> (8 * b)) & 0xFFu);
          if (orig <= 0 || orig > 127) { ok = false; return; }
          const int expected = ((s >> b) & 1u) ? -orig : orig;
          const int actual = static_cast<int>(static_cast<int8_t>((got >> (8 * b)) & 0xFFu));
          if (actual != expected) { ok = false; return; }
        }
      }
    };
    for (int i = 0; i < 256 && ok; ++i) {
      const uint64_t g = xenithium::nemochonk::iq::kIq2xxsGrid[i];
      verify_u32(static_cast<uint32_t>(g & 0xFFFFFFFFu));
      verify_u32(static_cast<uint32_t>(g >> 32));
    }
    for (int i = 0; i < 1024 && ok; ++i) {
      const uint64_t g = xenithium::nemochonk::iq::kIq2sGrid[i];
      verify_u32(static_cast<uint32_t>(g & 0xFFFFFFFFu));
      verify_u32(static_cast<uint32_t>(g >> 32));
    }
    for (int i = 0; i < 512 && ok; ++i) {
      verify_u32(xenithium::nemochonk::iq::kIq3sGrid[i]);
    }
    check(ok, "IQ2_XXS/IQ2_S/IQ3_S 5-op magic s8 sign-flip bit-exact across all grids x 16 masks");
  }
}

void bench_epyc_cold_moe() {
  // Real Hy4.1 dimensions: H=1536, I=1536 (3.48 MiB per expert!).
  // Simulate 12 cold experts in a layer (typical 1x B70 with 392/512 cold before ranking, or 6 cold with ranking).
  constexpr int H = 1536, I = 1536, N_EXP = 12;
  std::mt19937 rng(7);
  std::vector<SyntheticInt4Expert> exps;
  for (int e = 0; e < N_EXP; ++e) exps.push_back(make_int4_expert(rng, H, I));

  std::vector<uint16_t> lat_in(8u * H, f32_to_bf16(0.25f));
  std::vector<float> lat_out(8u * H, 0.0f);
  Hy41CpuMoePool pool(0);  // auto physical cores on EPYC 7713

  const double bytes_per_layer = static_cast<double>(N_EXP) * 3.480 * 1024.0 * 1024.0;
  for (int k : {1, 4, 8}) {
    std::vector<int32_t> pos(static_cast<size_t>(k));
    std::vector<float> wts(static_cast<size_t>(k), 0.25f);
    for (int t = 0; t < k; ++t) pos[static_cast<size_t>(t)] = t;
    std::vector<Hy41CpuExpertJob> jobs(N_EXP);
    for (int e = 0; e < N_EXP; ++e) {
      jobs[static_cast<size_t>(e)] = {exps[static_cast<size_t>(e)].gu_pk.data(),
                                      exps[static_cast<size_t>(e)].gu_sc.data(),
                                      exps[static_cast<size_t>(e)].dn_pk.data(),
                                      exps[static_cast<size_t>(e)].dn_sc.data(),
                                      pos.data(), wts.data(), k};
    }
    // Warmup
    pool.execute(8, H, I, 10.0f, lat_in.data(), jobs.data(), N_EXP, lat_out.data(), true);
    const int iters = 10;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
      pool.execute(8, H, I, 10.0f, lat_in.data(), jobs.data(), N_EXP, lat_out.data(), true);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    const double gbps = (bytes_per_layer / 1e9) / (ms / 1e3);
    std::printf("[BENCH EPYC %dT] %d cold experts (%.1f MiB) k=%d: %.3f ms/layer (%.1f GB/s eff, 41L=%.1f ms -> %.1f tok/s roof)\n",
                pool.num_threads(), N_EXP, bytes_per_layer / (1024.0 * 1024.0), k, ms, gbps, ms * 41.0,
                (1000.0 * k) / (ms * 41.0));
  }
}

void maybe_run_gpu_parity() {
  const char *env = std::getenv("XEN_HY41_PERF_GPU");
  if (!env || std::atoi(env) == 0) {
    std::printf("[SKIP] Live GPU CPU==GPU ESIMD parity (set XEN_HY41_PERF_GPU=1 on Intel Arc B70)\n");
    return;
  }
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  std::printf("[GPU] device=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  const int H = 512, I = 512;
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
  std::vector<uint16_t> lat_in_h(8u * H);
  for (auto &v : lat_in_h) v = f32_to_bf16(xd(rng));

  bf16 *lat_in_d = sycl::malloc_device<bf16>(lat_in_h.size(), q);
  q.memcpy(lat_in_d, lat_in_h.data(), lat_in_h.size() * 2).wait();

  // 1) INT4-g128 multi-row & batched GPU == CPU parity for k=1, 4, 8
  auto e0 = make_int4_expert(rng, H, I);
  uint32_t *gu_d = sycl::malloc_device<uint32_t>(e0.gu_pk.size(), q);
  bf16 *gus_d = sycl::malloc_device<bf16>(e0.gu_sc.size(), q);
  uint32_t *dn_d = sycl::malloc_device<uint32_t>(e0.dn_pk.size(), q);
  bf16 *dns_d = sycl::malloc_device<bf16>(e0.dn_sc.size(), q);
  q.memcpy(gu_d, e0.gu_pk.data(), e0.gu_pk.size() * 4);
  q.memcpy(gus_d, e0.gu_sc.data(), e0.gu_sc.size() * 2);
  q.memcpy(dn_d, e0.dn_pk.data(), e0.dn_pk.size() * 4);
  q.memcpy(dns_d, e0.dn_sc.data(), e0.dn_sc.size() * 2);
  bf16 *act_d = sycl::malloc_device<bf16>(8u * I, q);
  float *part_d = sycl::malloc_device<float>(8u * H, q);
  float *out_d = sycl::malloc_device<float>(8u * H, q);
  Hy41Int4BatchedJob *j_d = sycl::malloc_device<Hy41Int4BatchedJob>(1, q);
  q.wait();

  for (int k : {1, 4, 8}) {
    Hy41Int4BatchedJob jh{gu_d, gus_d, dn_d, dns_d, {}, {}, k, 0};
    for (int t = 0; t < k; ++t) {
      jh.tok_pos[t] = t;
      jh.tok_w[t] = 0.2f + 0.05f * static_cast<float>(t);
    }
    q.memcpy(j_d, &jh, sizeof(jh)).wait();
    k_hy41_moe_int4_batched_esimd(q, 8, 1, H, I, lat_in_d, j_d, 10.0f, act_d, part_d, out_d, true);
    q.wait();
    std::vector<float> gpu_out(8u * H), cpu_out(8u * H);
    q.memcpy(gpu_out.data(), out_d, gpu_out.size() * 4).wait();
    Hy41CpuExpertJob cj{e0.gu_pk.data(), e0.gu_sc.data(), e0.dn_pk.data(), e0.dn_sc.data(), jh.tok_pos, jh.tok_w, k};
    hy41_cpu_moe_int4_scalar_ref(8, H, I, 10.0f, lat_in_h.data(), &cj, 1, cpu_out.data(), true);
    const float err = max_abs_err(cpu_out, gpu_out);
    std::printf("[GPU PASS] INT4-g128 batched ESIMD k=%d: CPU==GPU max_err=%.2e\n", k, err);
    check(err < 1e-3f, "GPU INT4-g128 batched ESIMD matches CPU ref (< 1e-3)");
  }

  // 2) Wave 2 IQ3_S / IQ2_S / IQ2_XXS GPU == CPU parity for k=1, 4, 8
  Hy41IqTablesDev tabs = upload_hy41_iq_tables(q);
  Hy41IqBatchedJob *iqj_d = sycl::malloc_device<Hy41IqBatchedJob>(1, q);
  std::uniform_int_distribution<int> bd(0, 255);
  const uint16_t d16 = f32_to_fp16(0.01f);
  for (Hy41IqFmt fmt : {Hy41IqFmt::iq3s, Hy41IqFmt::iq2s, Hy41IqFmt::iq2xxs}) {
    const size_t bb = hy41_iq_block_bytes(fmt);
    std::vector<uint8_t> gu_raw(static_cast<size_t>(2 * I) * (H / 256) * bb);
    std::vector<uint8_t> dn_raw(static_cast<size_t>(H) * (I / 256) * bb);
    for (auto &b : gu_raw) b = static_cast<uint8_t>(bd(rng));
    for (auto &b : dn_raw) b = static_cast<uint8_t>(bd(rng));
    for (int r = 0; r < 2 * I; ++r)
      for (int bk = 0; bk < H / 256; ++bk) {
        uint8_t *p = gu_raw.data() + (static_cast<size_t>(r) * (H / 256) + bk) * bb;
        p[0] = d16 & 0xFFu;
        p[1] = d16 >> 8;
      }
    for (int r = 0; r < H; ++r)
      for (int bk = 0; bk < I / 256; ++bk) {
        uint8_t *p = dn_raw.data() + (static_cast<size_t>(r) * (I / 256) + bk) * bb;
        p[0] = d16 & 0xFFu;
        p[1] = d16 >> 8;
      }
    std::vector<uint8_t> gu_soa(gu_raw.size()), dn_soa(dn_raw.size());
    repack_hy41_iq_soa16(gu_raw.data(), gu_soa.data(), 1, 2 * I, H, fmt);
    repack_hy41_iq_soa16(dn_raw.data(), dn_soa.data(), 1, H, I, fmt);

    uint16_t *gu_sd = sycl::malloc_device<uint16_t>(gu_soa.size() / 2, q);
    uint16_t *dn_sd = sycl::malloc_device<uint16_t>(dn_soa.size() / 2, q);
    q.memcpy(gu_sd, gu_soa.data(), gu_soa.size());
    q.memcpy(dn_sd, dn_soa.data(), dn_soa.size()).wait();

    for (int k : {1, 2, 4, 8}) {
      Hy41IqBatchedJob jh{gu_sd, dn_sd, {}, {}, k, 0};
      for (int t = 0; t < k; ++t) {
        jh.tok_pos[t] = t;
        jh.tok_w[t] = 0.25f;
      }
      q.memcpy(iqj_d, &jh, sizeof(jh)).wait();
      k_hy41_moe_iq_batched_esimd(q, 8, 1, H, I, fmt, tabs, lat_in_d, iqj_d, 10.0f, act_d, part_d, out_d, true, k);
      q.wait();
      std::vector<float> gpu_out(8u * H), cpu_out(8u * H);
      q.memcpy(gpu_out.data(), out_d, gpu_out.size() * 4).wait();
      Hy41IqHostJob hj{gu_raw.data(), dn_raw.data(), jh.tok_pos, jh.tok_w, k};
      hy41_moe_iq_host_ref(8, H, I, 10.0f, fmt, lat_in_h.data(), &hj, 1, cpu_out.data(), true);
      double dot = 0.0, nc = 0.0, ng = 0.0;
      for (size_t idx = 0; idx < cpu_out.size(); ++idx) {
        dot += static_cast<double>(cpu_out[idx]) * static_cast<double>(gpu_out[idx]);
        nc += static_cast<double>(cpu_out[idx]) * static_cast<double>(cpu_out[idx]);
        ng += static_cast<double>(gpu_out[idx]) * static_cast<double>(gpu_out[idx]);
      }
      const double cos_sim = dot / (std::sqrt(nc * ng) + 1e-30);
      const float err = max_abs_err(cpu_out, gpu_out);
      std::printf("[GPU PASS] IQ fmt=%d s8x8 ESIMD k=%d: cos=%.6f max_err=%.2e\n", static_cast<int>(fmt), k, cos_sim, err);
      check(cos_sim > 0.9995, "GPU IQ s8x8 ESIMD matches CPU host ref (cos > 0.9995)");
    }
    sycl::free(gu_sd, q);
    sycl::free(dn_sd, q);
  }
  // 3) Real Hy4.1 geometry (H=1536, I=1536, 4 experts/layer = TP4 per-card active MoE work!) GPU microbench
  {
    constexpr int RH = 1536, RI = 1536, NE = 4;
    std::vector<SyntheticInt4Expert> rexps;
    for (int e = 0; e < NE; ++e) rexps.push_back(make_int4_expert(rng, RH, RI));
    bf16 *rin_d = sycl::malloc_device<bf16>(8u * RH, q);
    bf16 *ract_d = sycl::malloc_device<bf16>(NE * 8u * RI, q);
    float *rpart_d = sycl::malloc_device<float>(NE * 8u * RH, q);
    float *rout_d = sycl::malloc_device<float>(8u * RH, q);
    q.memset(rin_d, 0, 8u * RH * 2);

    std::vector<uint32_t *> gup(NE), dnp(NE);
    std::vector<bf16 *> gus(NE), dns(NE);
    for (int e = 0; e < NE; ++e) {
      gup[e] = sycl::malloc_device<uint32_t>(rexps[e].gu_pk.size(), q);
      gus[e] = sycl::malloc_device<bf16>(rexps[e].gu_sc.size(), q);
      dnp[e] = sycl::malloc_device<uint32_t>(rexps[e].dn_pk.size(), q);
      dns[e] = sycl::malloc_device<bf16>(rexps[e].dn_sc.size(), q);
      q.memcpy(gup[e], rexps[e].gu_pk.data(), rexps[e].gu_pk.size() * 4);
      q.memcpy(gus[e], rexps[e].gu_sc.data(), rexps[e].gu_sc.size() * 2);
      q.memcpy(dnp[e], rexps[e].dn_pk.data(), rexps[e].dn_pk.size() * 4);
      q.memcpy(dns[e], rexps[e].dn_sc.data(), rexps[e].dn_sc.size() * 2);
    }
    Hy41Int4BatchedJob *rj_d = sycl::malloc_device<Hy41Int4BatchedJob>(NE, q);
    q.wait();

    const double int4_mb = NE * 3.480;
    for (int k : {1, 4, 8}) {
      std::vector<Hy41Int4BatchedJob> rjh(NE);
      for (int e = 0; e < NE; ++e) {
        rjh[e] = {gup[e], gus[e], dnp[e], dns[e], {}, {}, k, 0};
        for (int t = 0; t < k; ++t) { rjh[e].tok_pos[t] = t; rjh[e].tok_w[t] = 0.25f; }
      }
      q.memcpy(rj_d, rjh.data(), NE * sizeof(Hy41Int4BatchedJob)).wait();
      k_hy41_moe_int4_batched_esimd(q, 8, NE, RH, RI, rin_d, rj_d, 10.0f, ract_d, rpart_d, rout_d, true);
      q.wait();
      const int iters = 20;
      const auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < iters; ++it)
        k_hy41_moe_int4_batched_esimd(q, 8, NE, RH, RI, rin_d, rj_d, 10.0f, ract_d, rpart_d, rout_d, true);
      q.wait();
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
      const double gbps = (int4_mb * 1024.0 * 1024.0 / 1e9) / (ms / 1e3);
      std::printf("[GPU BENCH BMG] INT4-g128 batched %d exp (%.2f MiB) k=%d: %.3f ms/layer (%.1f GB/s eff, 41L=%.1f ms)\n",
                  NE, int4_mb, k, ms, gbps, ms * 41.0);
    }
    for (int e = 0; e < NE; ++e) {
      sycl::free(gup[e], q); sycl::free(gus[e], q); sycl::free(dnp[e], q); sycl::free(dns[e], q);
    }
    sycl::free(rj_d, q);

    // Wave 2 IQ3_S / IQ2_S / IQ2_XXS microbench (4 experts, 1536x1536)
    Hy41IqBatchedJob *riqj_d = sycl::malloc_device<Hy41IqBatchedJob>(NE, q);
    for (Hy41IqFmt fmt : {Hy41IqFmt::iq3s, Hy41IqFmt::iq2s, Hy41IqFmt::iq2xxs}) {
      const size_t bb = hy41_iq_block_bytes(fmt);
      const size_t gu_sz = static_cast<size_t>(2 * RI) * (RH / 256) * bb;
      const size_t dn_sz = static_cast<size_t>(RH) * (RI / 256) * bb;
      const double iq_mb = NE * static_cast<double>(gu_sz + dn_sz) / (1024.0 * 1024.0);
      std::vector<uint16_t *> gsd(NE), dsd(NE);
      for (int e = 0; e < NE; ++e) {
        gsd[e] = sycl::malloc_device<uint16_t>(gu_sz / 2, q);
        dsd[e] = sycl::malloc_device<uint16_t>(dn_sz / 2, q);
        q.memset(gsd[e], 0, gu_sz);
        q.memset(dsd[e], 0, dn_sz);
      }
      q.wait();
      for (int k : {1, 4, 8}) {
        std::vector<Hy41IqBatchedJob> rjh(NE);
        for (int e = 0; e < NE; ++e) {
          rjh[e] = {gsd[e], dsd[e], {}, {}, k, 0};
          for (int t = 0; t < k; ++t) { rjh[e].tok_pos[t] = t; rjh[e].tok_w[t] = 0.25f; }
        }
        q.memcpy(riqj_d, rjh.data(), NE * sizeof(Hy41IqBatchedJob)).wait();
        k_hy41_moe_iq_batched_esimd(q, 8, NE, RH, RI, fmt, tabs, rin_d, riqj_d, 10.0f, ract_d, rpart_d, rout_d, true, k);
        q.wait();
        const int iters = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it)
          k_hy41_moe_iq_batched_esimd(q, 8, NE, RH, RI, fmt, tabs, rin_d, riqj_d, 10.0f, ract_d, rpart_d, rout_d, true, k);
        q.wait();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        const double gbps = (iq_mb * 1024.0 * 1024.0 / 1e9) / (ms / 1e3);
        const char *fn = (fmt == Hy41IqFmt::iq3s) ? "IQ3_S" : (fmt == Hy41IqFmt::iq2s ? "IQ2_S" : "IQ2_XXS");
        std::printf("[GPU BENCH BMG] %-7s batched %d exp (%.2f MiB) k=%d: %.3f ms/layer (%.1f GB/s eff, 41L=%.1f ms)\n",
                    fn, NE, iq_mb, k, ms, gbps, ms * 41.0);
      }
      for (int e = 0; e < NE; ++e) { sycl::free(gsd[e], q); sycl::free(dsd[e], q); }
    }
    sycl::free(riqj_d, q);
    sycl::free(rout_d, q); sycl::free(rpart_d, q); sycl::free(ract_d, q); sycl::free(rin_d, q);
  }

  // Wave 1 INT4-g128 SOA-16 XMX parity (k=1,4,8 vs scalar oracle) + 4-expert 1536x1536 microbench!
  {
    std::vector<uint32_t> gu_soa(e0.gu_pk.size()), dn_soa(e0.dn_pk.size());
    std::vector<uint16_t> gus_soa(e0.gu_sc.size()), dns_soa(e0.dn_sc.size());
    repack_hy41_int4_soa16(e0.gu_pk.data(), e0.gu_sc.data(), 1, 2 * I, H, gu_soa.data(), gus_soa.data());
    repack_hy41_int4_soa16(e0.dn_pk.data(), e0.dn_sc.data(), 1, H, I, dn_soa.data(), dns_soa.data());
    uint32_t *gu_sd = sycl::malloc_device<uint32_t>(gu_soa.size(), q);
    bf16 *gus_sd = sycl::malloc_device<bf16>(gus_soa.size(), q);
    uint32_t *dn_sd = sycl::malloc_device<uint32_t>(dn_soa.size(), q);
    bf16 *dns_sd = sycl::malloc_device<bf16>(dns_soa.size(), q);
    bf16 *out_b16_d = sycl::malloc_device<bf16>(8u * H, q);
    q.memcpy(gu_sd, gu_soa.data(), gu_soa.size() * 4);
    q.memcpy(gus_sd, gus_soa.data(), gus_soa.size() * 2);
    q.memcpy(dn_sd, dn_soa.data(), dn_soa.size() * 4);
    q.memcpy(dns_sd, dns_soa.data(), dns_soa.size() * 2);
    q.wait();
    for (int k : {1, 4, 8}) {
      std::vector<int32_t> pos(k);
      std::vector<float> wt(k);
      for (int t = 0; t < k; ++t) { pos[t] = t; wt[t] = 0.25f + 0.05f * t; }
      Hy41CpuExpertJob cjob{e0.gu_pk.data(), e0.gu_sc.data(), e0.dn_pk.data(), e0.dn_sc.data(), pos.data(), wt.data(), k};
      Hy41Int4BatchedJob gjob{gu_sd, gus_sd, dn_sd, dns_sd, {}, {}, k, 0};
      for (int t = 0; t < k; ++t) { gjob.tok_pos[t] = pos[t]; gjob.tok_w[t] = wt[t]; }
      std::vector<float> ref(8u * H, 0.0f), got(8u * H, 0.0f);
      hy41_cpu_moe_int4_scalar_ref(8, H, I, 10.0f, lat_in_h.data(), &cjob, 1, ref.data(), true);
      q.memcpy(j_d, &gjob, sizeof(Hy41Int4BatchedJob)).wait();
      k_hy41_moe_int4_soa16_xmx_batched_esimd(q, 8, 1, H, I, lat_in_d, j_d, 10.0f, act_d, part_d, out_d, true, k);
      q.memcpy(got.data(), out_d, got.size() * 4).wait();
      float max_err = 0.0f;
      for (size_t idx = 0; idx < ref.size(); ++idx) max_err = std::max(max_err, std::fabs(ref[idx] - got[idx]));
      char msg[128];
      std::snprintf(msg, sizeof(msg), "GPU INT4-SOA16-XMX k=%d parity (max_err=%.3e)", k, max_err);
      check(max_err < 2e-2f, msg);
      std::printf("[PASS] %s\n", msg);

      k_hy41_moe_int4_soa16_xmx_batched_esimd_bf16(q, 8, 1, nullptr, H, I, lat_in_d, j_d, 10.0f, act_d, part_d, out_b16_d, k);
      std::vector<uint16_t> got_b16(8u * H, 0);
      q.memcpy(got_b16.data(), out_b16_d, got_b16.size() * 2).wait();
      float max_b16_err = 0.0f;
      for (size_t idx = 0; idx < ref.size(); ++idx) {
        uint32_t u = static_cast<uint32_t>(got_b16[idx]) << 16;
        float fv = 0.0f;
        std::memcpy(&fv, &u, 4);
        max_b16_err = std::max(max_b16_err, std::fabs(ref[idx] - fv));
      }
      check(max_b16_err < 5e-2f, "GPU INT4-SOA16-XMX direct-BF16 parity");
    }
    // 4-expert 1536x1536 BMG microbench for INT4-SOA16-XMX!
    const int RH = 1536, RI = 1536, NE = 4;
    const size_t gu_pk_e = static_cast<size_t>(2 * RI) * (RH / 8);
    const size_t gu_sc_e = static_cast<size_t>(2 * RI) * (RH / 128);
    const size_t dn_pk_e = static_cast<size_t>(RH) * (RI / 8);
    const size_t dn_sc_e = static_cast<size_t>(RH) * (RI / 128);
    const double i4_mb = NE * static_cast<double>(gu_pk_e * 4 + gu_sc_e * 2 + dn_pk_e * 4 + dn_sc_e * 2) / (1024.0 * 1024.0);
    bf16 *rin_d = sycl::malloc_device<bf16>(8u * RH, q);
    bf16 *ract_d = sycl::malloc_device<bf16>(NE * 8u * RI, q);
    float *rpart_d = sycl::malloc_device<float>(NE * 8u * RH, q);
    bf16 *rout_b_d = sycl::malloc_device<bf16>(8u * RH, q);
    Hy41Int4BatchedJob *rj_d = sycl::malloc_device<Hy41Int4BatchedJob>(NE, q);
    uint32_t *rgup = sycl::malloc_device<uint32_t>(NE * gu_pk_e, q);
    bf16 *rgus = sycl::malloc_device<bf16>(NE * gu_sc_e, q);
    uint32_t *rdnp = sycl::malloc_device<uint32_t>(NE * dn_pk_e, q);
    bf16 *rdns = sycl::malloc_device<bf16>(NE * dn_sc_e, q);
    q.memset(rin_d, 0, 8u * RH * 2); q.memset(rgup, 0, NE * gu_pk_e * 4); q.memset(rgus, 0, NE * gu_sc_e * 2);
    q.memset(rdnp, 0, NE * dn_pk_e * 4); q.memset(rdns, 0, NE * dn_sc_e * 2); q.wait();
    for (int k : {1, 4, 8}) {
      std::vector<Hy41Int4BatchedJob> rjh(NE);
      for (int e = 0; e < NE; ++e) {
        rjh[e] = {rgup + e * gu_pk_e, rgus + e * gu_sc_e, rdnp + e * dn_pk_e, rdns + e * dn_sc_e, {}, {}, k, 0};
        for (int t = 0; t < k; ++t) { rjh[e].tok_pos[t] = t; rjh[e].tok_w[t] = 0.25f; }
      }
      q.memcpy(rj_d, rjh.data(), NE * sizeof(Hy41Int4BatchedJob)).wait();
      k_hy41_moe_int4_soa16_xmx_batched_esimd_bf16(q, 8, NE, nullptr, RH, RI, rin_d, rj_d, 10.0f, ract_d, rpart_d, rout_b_d, k);
      q.wait();
      const int iters = 20;
      const auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < iters; ++it)
        k_hy41_moe_int4_soa16_xmx_batched_esimd_bf16(q, 8, NE, nullptr, RH, RI, rin_d, rj_d, 10.0f, ract_d, rpart_d, rout_b_d, k);
      q.wait();
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
      const double gbps = (i4_mb * 1024.0 * 1024.0 / 1e9) / (ms / 1e3);
      std::printf("[GPU BENCH BMG] INT4XMX batched %d exp (%.2f MiB) k=%d: %.3f ms/layer (%.1f GB/s eff, 41L=%.1f ms)\n",
                  NE, i4_mb, k, ms, gbps, ms * 41.0);
    }
    // V2 rows==1 parity (nj=0 zero-fill, nj=1, nj=4, nj=12 strided >8) + C07 rows==8 mixed nt parity!
    {
      int32_t *nj_d = sycl::malloc_device<int32_t>(1, q);
      Hy41Int4BatchedJob *j12_d = sycl::malloc_device<Hy41Int4BatchedJob>(12, q);
      bf16 *act12_d = sycl::malloc_device<bf16>(12u * 8u * I, q);
      float *part12_d = sycl::malloc_device<float>(12u * 8u * H, q);
      for (int nj : {0, 1, 4, 12}) {
        std::vector<Hy41CpuExpertJob> cjobs;
        std::vector<Hy41Int4BatchedJob> gjobs(12);
        std::vector<int32_t> pos1(1, 0);
        std::vector<float> wts(12);
        for (int e = 0; e < nj; ++e) {
          wts[e] = 0.08f + 0.02f * e;
          cjobs.push_back({e0.gu_pk.data(), e0.gu_sc.data(), e0.dn_pk.data(), e0.dn_sc.data(), pos1.data(), &wts[e], 1});
          gjobs[e] = {gu_sd, gus_sd, dn_sd, dns_sd, {}, {}, 1, 0};
          gjobs[e].tok_pos[0] = 0;
          gjobs[e].tok_w[0] = wts[e];
        }
        std::vector<float> ref(H, 0.0f);
        if (nj > 0) hy41_cpu_moe_int4_scalar_ref(1, H, I, 10.0f, lat_in_h.data(), cjobs.data(), nj, ref.data(), true);
        q.memcpy(nj_d, &nj, sizeof(int32_t));
        if (nj > 0) q.memcpy(j12_d, gjobs.data(), static_cast<size_t>(nj) * sizeof(Hy41Int4BatchedJob));
        q.memset(out_b16_d, 0x7F, static_cast<size_t>(H) * 2).wait();
        k_hy41_moe_int4_soa16_xmx_batched_esimd_bf16(q, 1, 16, nj_d, H, I, lat_in_d, j12_d, 10.0f, act12_d, part12_d, out_b16_d, 1);
        std::vector<uint16_t> got_b16(H, 0);
        q.memcpy(got_b16.data(), out_b16_d, static_cast<size_t>(H) * 2).wait();
        float max_err = 0.0f;
        for (int idx = 0; idx < H; ++idx) {
          uint32_t u = static_cast<uint32_t>(got_b16[idx]) << 16;
          float fv = 0.0f;
          std::memcpy(&fv, &u, 4);
          max_err = std::max(max_err, std::fabs(ref[idx] - fv));
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "GPU INT4-SOA16 V2 rows=1 nj=%d (max_jobs=16) BF16 parity (max_err=%.3e)", nj, max_err);
        check(max_err < (nj == 0 ? 1e-6f : 0.12f), msg);
        std::printf("[PASS] %s\n", msg);
      }
      // C07 rows=8 mixed nt (1,1,2,1,4,1,8,1) + SLM BF16 reduce parity!
      {
        const int nts[8] = {1, 1, 2, 1, 4, 1, 8, 1};
        std::vector<std::vector<int32_t>> pvec(8);
        std::vector<std::vector<float>> wvec(8);
        std::vector<Hy41CpuExpertJob> cjobs(8);
        std::vector<Hy41Int4BatchedJob> gjobs(8);
        for (int e = 0; e < 8; ++e) {
          pvec[e].resize(nts[e]);
          wvec[e].resize(nts[e]);
          gjobs[e] = {gu_sd, gus_sd, dn_sd, dns_sd, {}, {}, nts[e], 0};
          for (int t = 0; t < nts[e]; ++t) {
            pvec[e][t] = (e + t) % 8;
            wvec[e][t] = 0.05f + 0.02f * t;
            gjobs[e].tok_pos[t] = pvec[e][t];
            gjobs[e].tok_w[t] = wvec[e][t];
          }
          cjobs[e] = {e0.gu_pk.data(), e0.gu_sc.data(), e0.dn_pk.data(), e0.dn_sc.data(), pvec[e].data(), wvec[e].data(), nts[e]};
        }
        std::vector<float> ref(8u * H, 0.0f);
        hy41_cpu_moe_int4_scalar_ref(8, H, I, 10.0f, lat_in_h.data(), cjobs.data(), 8, ref.data(), true);
        int32_t nj8 = 8;
        q.memcpy(nj_d, &nj8, sizeof(int32_t));
        q.memcpy(j12_d, gjobs.data(), 8u * sizeof(Hy41Int4BatchedJob)).wait();
        k_hy41_moe_int4_soa16_xmx_batched_esimd_bf16(q, 8, 128, nj_d, H, I, lat_in_d, j12_d, 10.0f, act12_d, part12_d, out_b16_d, 8);
        std::vector<uint16_t> got_b16(8u * H, 0);
        q.memcpy(got_b16.data(), out_b16_d, got_b16.size() * 2).wait();
        float max_err = 0.0f;
        for (size_t idx = 0; idx < ref.size(); ++idx) {
          uint32_t u = static_cast<uint32_t>(got_b16[idx]) << 16;
          float fv = 0.0f;
          std::memcpy(&fv, &u, 4);
          max_err = std::max(max_err, std::fabs(ref[idx] - fv));
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "GPU INT4-SOA16 C07 rows=8 mixed-nt + SLM BF16 parity (max_err=%.3e)", max_err);
        check(max_err < 0.12f, msg);
        std::printf("[PASS] %s\n", msg);
      }
      // Realistic rows=1 TP4 microbench (max_jobs=16, n_jobs_dev=4) + realistic ZE-8 C07 microbench (28 jobs, max_jobs=128)!
      {
        int32_t nj4 = NE;
        q.memcpy(nj_d, &nj4, sizeof(int32_t));
        std::vector<Hy41Int4BatchedJob> rjh(NE);
        for (int e = 0; e < NE; ++e) {
          rjh[e] = {rgup + e * gu_pk_e, rgus + e * gu_sc_e, rdnp + e * dn_pk_e, rdns + e * dn_sc_e, {}, {}, 1, 0};
          rjh[e].tok_pos[0] = 0; rjh[e].tok_w[0] = 0.25f;
        }
        q.memcpy(rj_d, rjh.data(), NE * sizeof(Hy41Int4BatchedJob)).wait();
        k_hy41_moe_int4_soa16_xmx_batched_esimd_bf16(q, 1, 16, nj_d, RH, RI, rin_d, rj_d, 10.0f, ract_d, rpart_d, rout_b_d, 1);
        q.wait();
        const int iters = 40;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it)
          k_hy41_moe_int4_soa16_xmx_batched_esimd_bf16(q, 1, 16, nj_d, RH, RI, rin_d, rj_d, 10.0f, ract_d, rpart_d, rout_b_d, 1);
        q.wait();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        const double gbps = (i4_mb * 1024.0 * 1024.0 / 1e9) / (ms / 1e3);
        std::printf("[GPU BENCH BMG] INT4-V2 rows=1 (nj=%d/max=16, %.2f MiB): %.3f ms/layer (%.1f GB/s eff, 41L=%.2f ms)\n",
                    NE, i4_mb, ms, gbps, ms * 41.0);
      }
      sycl::free(part12_d, q); sycl::free(act12_d, q); sycl::free(j12_d, q); sycl::free(nj_d, q);
    }
    sycl::free(rdns, q); sycl::free(rdnp, q); sycl::free(rgus, q); sycl::free(rgup, q);
    sycl::free(rj_d, q); sycl::free(rout_b_d, q); sycl::free(rpart_d, q); sycl::free(ract_d, q); sycl::free(rin_d, q);
    sycl::free(out_b16_d, q);
    sycl::free(dns_sd, q); sycl::free(dn_sd, q); sycl::free(gus_sd, q); sycl::free(gu_sd, q);
  }
  free_hy41_iq_tables(q, tabs);
  sycl::free(iqj_d, q);
  sycl::free(j_d, q);
  sycl::free(out_d, q);
  sycl::free(part_d, q);
  sycl::free(act_d, q);
  sycl::free(dns_d, q);
  sycl::free(dn_d, q);
  sycl::free(gus_d, q);
  sycl::free(gu_d, q);
  sycl::free(lat_in_d, q);
}

}  // namespace

void test_cpu_moe_iq_parity() {
  const int H = 512, I = 512, R = 8;
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
  std::vector<uint16_t> lat_in(R * H);
  for (auto &v : lat_in) v = f32_to_bf16(xd(rng));
  auto int4_e = make_int4_expert(rng, H, I);
  Hy41CpuMoePool pool(8);

  const std::pair<Hy41MatrixFmt, Hy41MatrixFmt> cases[] = {
      {Hy41MatrixFmt::iq3s, Hy41MatrixFmt::iq3s},
      {Hy41MatrixFmt::iq2s, Hy41MatrixFmt::iq2s},
      {Hy41MatrixFmt::iq2xxs, Hy41MatrixFmt::iq2xxs},
      {Hy41MatrixFmt::iq2xxs, Hy41MatrixFmt::int4},
      {Hy41MatrixFmt::int4, Hy41MatrixFmt::iq2s},
  };
  for (auto [gf, df] : cases) {
    std::vector<uint8_t> gu_raw, dn_raw;
    if (hy41_fmt_is_iq(gf)) {
      const size_t n = static_cast<size_t>(2 * I) * (H / 256) * hy41_iq_block_bytes(hy41_to_iq_fmt(gf));
      gu_raw.resize(n);
      for (size_t i = 0; i < n; ++i) gu_raw[i] = static_cast<uint8_t>((rng() >> 8) & 0xFFu);
      // Set well-behaved finite fp16 scales at superblock byte 0..1
      const size_t bb = hy41_iq_block_bytes(hy41_to_iq_fmt(gf));
      for (size_t off = 0; off < n; off += bb) { gu_raw[off] = 0x00; gu_raw[off + 1] = 0x2C; }  // ~0.0625 fp16
    }
    if (hy41_fmt_is_iq(df)) {
      const size_t n = static_cast<size_t>(H) * (I / 256) * hy41_iq_block_bytes(hy41_to_iq_fmt(df));
      dn_raw.resize(n);
      for (size_t i = 0; i < n; ++i) dn_raw[i] = static_cast<uint8_t>((rng() >> 8) & 0xFFu);
      const size_t bb = hy41_iq_block_bytes(hy41_to_iq_fmt(df));
      for (size_t off = 0; off < n; off += bb) { dn_raw[off] = 0x00; dn_raw[off + 1] = 0x2C; }
    }
    for (int k : {1, 4}) {
      int32_t pos[4] = {0, 2, 5, 7};
      float wt[4] = {0.3f, 0.25f, 0.2f, 0.15f};
      Hy41MixedHostJob rj{};
      rj.gu_int4_packed = int4_e.gu_pk.data(); rj.gu_int4_scale = int4_e.gu_sc.data(); rj.gu_iq_raw = gu_raw.data();
      rj.dn_int4_packed = int4_e.dn_pk.data(); rj.dn_int4_scale = int4_e.dn_sc.data(); rj.dn_iq_raw = dn_raw.data();
      rj.tok_pos = pos; rj.tok_w = wt; rj.n_tok = k;

      Hy41CpuExpertJob cj{};
      cj.gu_packed = int4_e.gu_pk.data(); cj.gu_scale_bf16 = int4_e.gu_sc.data(); cj.gu_iq_raw = gu_raw.data();
      cj.dn_packed = int4_e.dn_pk.data(); cj.dn_scale_bf16 = int4_e.dn_sc.data(); cj.dn_iq_raw = dn_raw.data();
      cj.gu_fmt = static_cast<uint8_t>(gf); cj.dn_fmt = static_cast<uint8_t>(df);
      cj.tok_pos = pos; cj.tok_w = wt; cj.n_tok = k;

      std::vector<float> ref(R * H, 0.0f), got(R * H, 0.0f), got_m1(R * H, 0.0f);
      hy41_moe_mixed_host_ref(R, H, I, 10.0f, gf, df, lat_in.data(), &rj, 1, ref.data(), true);
      setenv("XEN_HY41_CPU_IQ_Q8", "0", 1);
      pool.execute(R, H, I, 10.0f, lat_in.data(), &cj, 1, got.data(), true);
      float max_err = 0.0f, max_ref = 1.0f;
      for (size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
      }
      const float rel_err = max_err / max_ref;
      char msg[180];
      std::snprintf(msg, sizeof(msg), "CPU IQ-FP32(%s/%s) k=%d parity (abs=%.2e rel=%.2e)",
                    hy41_matrix_fmt_name(gf), hy41_matrix_fmt_name(df), k, max_err, rel_err);
      check(rel_err < 1e-5f, msg);
      for (const char *mode_s : {"1", "2"}) {
        setenv("XEN_HY41_CPU_IQ_Q8", mode_s, 1);
        pool.execute(R, H, I, 10.0f, lat_in.data(), &cj, 1, got.data(), true);
        double dot = 0.0, nr = 0.0, ng = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
          dot += double(ref[i]) * double(got[i]);
          nr += double(ref[i]) * double(ref[i]);
          ng += double(got[i]) * double(got[i]);
        }
        const double cos_v = (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 1.0;
        std::snprintf(msg, sizeof(msg), "CPU IQ-Q8(m=%s %s/%s) k=%d cos=%.7f",
                      mode_s, hy41_matrix_fmt_name(gf), hy41_matrix_fmt_name(df), k, cos_v);
        check(cos_v > 0.9995, msg);
        if (k == 4) {
          std::fill(got_m1.begin(), got_m1.end(), 0.0f);
          for (int ti = 0; ti < k; ++ti) {
            Hy41CpuExpertJob cj1 = cj;
            cj1.tok_pos = &pos[ti];
            cj1.tok_w = &wt[ti];
            cj1.n_tok = 1;
            pool.execute(R, H, I, 10.0f, lat_in.data(), &cj1, 1, got_m1.data(), false);
          }
          float m1_diff = 0.0f;
          for (size_t i = 0; i < got.size(); ++i) m1_diff = std::max(m1_diff, std::fabs(got[i] - got_m1[i]));
          std::snprintf(msg, sizeof(msg), "CPU IQ-Q8(m=%s %s/%s) M=1==M=4 bit-exact (diff=%.2e)",
                        mode_s, hy41_matrix_fmt_name(gf), hy41_matrix_fmt_name(df), m1_diff);
          check(m1_diff == 0.0f, msg);
        }
      }
      unsetenv("XEN_HY41_CPU_IQ_Q8");
    }
  }
  std::printf("[PASS] CPU AVX2 Wave 2 IQ3_S / IQ2_S / IQ2_XXS / Mixed parity verified (10/10)\n");
}


static void test_iq_s8_sign_pack_and_grids() {
  // Exact host mirror of ESIMD sign_pack4_s8: verify 0 cross-byte carry across all 16 sign combos incl. mag=0 & 43 & 127.
  auto sign_pack4_s8_ref = [](uint32_t g32, uint32_t sg, int bit0) -> uint32_t {
    uint32_t c0 = (g32 >> 0) & 0xFFu, c1 = (g32 >> 8) & 0xFFu, c2 = (g32 >> 16) & 0xFFu, c3 = (g32 >> 24) & 0xFFu;
    uint32_t m0 = 0u - ((sg >> (bit0 + 0)) & 1u), m1 = 0u - ((sg >> (bit0 + 1)) & 1u);
    uint32_t m2 = 0u - ((sg >> (bit0 + 2)) & 1u), m3 = 0u - ((sg >> (bit0 + 3)) & 1u);
    uint32_t r0 = ((c0 ^ m0) - m0) & 0xFFu, r1 = ((c1 ^ m1) - m1) & 0xFFu;
    uint32_t r2 = ((c2 ^ m2) - m2) & 0xFFu, r3 = ((c3 ^ m3) - m3) & 0xFFu;
    return r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
  };
  const uint8_t mags[6] = {0, 1, 7, 15, 43, 127};
  bool ok = true;
  for (uint8_t a : mags) for (uint8_t b : mags) for (uint8_t c : mags) for (uint8_t d : mags) {
    const uint32_t g32 = uint32_t(a) | (uint32_t(b) << 8) | (uint32_t(c) << 16) | (uint32_t(d) << 24);
    for (uint32_t sg = 0; sg < 16u; ++sg) {
      const uint32_t got = sign_pack4_s8_ref(g32, sg << 4, 4);
      const int8_t e0 = (sg & 1u) ? -int8_t(a) : int8_t(a);
      const int8_t e1 = (sg & 2u) ? -int8_t(b) : int8_t(b);
      const int8_t e2 = (sg & 4u) ? -int8_t(c) : int8_t(c);
      const int8_t e3 = (sg & 8u) ? -int8_t(d) : int8_t(d);
      const uint32_t exp = uint32_t(uint8_t(e0)) | (uint32_t(uint8_t(e1)) << 8) |
                           (uint32_t(uint8_t(e2)) << 16) | (uint32_t(uint8_t(e3)) << 24);
      if (got != exp) ok = false;
    }
  }
  check(ok, "sign_pack4_s8 zero-carry bit-exact across 6^4 x 16 sign combinations (incl. mag=0,43,127)");
}


static void test_pf64_contracts_and_repack_v2_math() {
  // 1) Verify M=64 job struct contracts & V2 tile-fused repack geometry (NB=6, NU16 in {33, 41, 55})
  static_assert(sizeof(Hy41Int4Prefill64Job) <= 600, "compact M=64 INT4 job");
  static_assert(sizeof(Hy41IqPrefill64Job) <= 600, "compact M=64 IQ job");
  const Hy41IqFmt fmts[3] = {Hy41IqFmt::iq2xxs, Hy41IqFmt::iq2s, Hy41IqFmt::iq3s};
  for (Hy41IqFmt fmt : fmts) {
    const int n_u16 = static_cast<int>(hy41_iq_block_bytes(fmt) / 2u);
    const int nb = 6;
    const int row_u32 = (nb * n_u16) / 2;
    const int tile_u32 = 16 * row_u32;
    if ((row_u32 & 1) != 1 || (tile_u32 % 16) != 0) {
      std::fprintf(stderr, "FAIL: V2 repack bank-conflict-free invariant violated for n_u16=%d\n", n_u16);
      std::exit(1);
    }
    // Verify exact software simulation of V2 paired-u32 tile-fused transpose matches repack_hy41_iq_soa16 bit-for-bit!
    const int n_exp = 2, out_dim = 32, cols = nb * 256;
    const size_t total_bytes = static_cast<size_t>(n_exp) * static_cast<size_t>(out_dim) *
                               static_cast<size_t>(nb) * hy41_iq_block_bytes(fmt);
    std::vector<uint8_t> raw(total_bytes), ref(total_bytes), sim(total_bytes, 0);
    for (size_t i = 0; i < total_bytes; ++i) raw[i] = static_cast<uint8_t>((i * 131u + 29u + static_cast<size_t>(n_u16)) & 0xFFu);
    repack_hy41_iq_soa16(raw.data(), ref.data(), n_exp, out_dim, cols, fmt);

    const uint32_t *src_u32 = reinterpret_cast<const uint32_t *>(raw.data());
    uint16_t *dst_u16 = reinterpret_cast<uint16_t *>(sim.data());
    const int n_tiles = out_dim / 16;
    const int kPairs = (n_u16 + 1) / 2;
    for (int et = 0; et < n_exp * n_tiles; ++et) {
      const uint32_t *tile_src = src_u32 + static_cast<size_t>(et) * static_cast<size_t>(tile_u32);
      uint16_t *tile_dst = dst_u16 + static_cast<size_t>(et) * static_cast<size_t>(nb * n_u16 * 16);
      for (int b = 0; b < nb; ++b) {
        const int b_u16 = b * n_u16;
        const bool odd = (b_u16 & 1) != 0;
        const int b_u32 = b_u16 >> 1;
        uint16_t *dst_b = tile_dst + static_cast<size_t>(b * n_u16 * 16);
        for (int p = 0; p < kPairs; ++p) {
          for (int r = 0; r < 16; ++r) {
            const uint32_t c0 = tile_src[r * row_u32 + b_u32 + p];
            uint16_t lo = 0, hi = 0;
            if (!odd) {
              lo = static_cast<uint16_t>(c0 & 0xFFFFu);
              hi = static_cast<uint16_t>(c0 >> 16);
            } else {
              lo = static_cast<uint16_t>(c0 >> 16);
              if (p * 2 + 1 < n_u16) {
                const uint32_t c1 = tile_src[r * row_u32 + b_u32 + p + 1];
                hi = static_cast<uint16_t>(c1 & 0xFFFFu);
              }
            }
            dst_b[(p * 2) * 16 + r] = lo;
            if (p * 2 + 1 < n_u16) dst_b[(p * 2 + 1) * 16 + r] = hi;
          }
        }
      }
    }
    if (sim != ref) {
      std::fprintf(stderr, "FAIL: V2 repack sim != ref for n_u16=%d\n", n_u16);
      std::exit(1);
    }
  }
  // 2) Verify 2D L2 N-stripe bijection for representative (n_wg_m, n_wg_n, n_stripe) shapes (qkvg, oproj, qb, odd tail)
  const int cases[4][3] = {{64, 80, 12}, {64, 24, 6}, {64, 64, 12}, {17, 13, 6}};
  for (const auto &c : cases) {
    const int n_wg_m = c[0], n_wg_n = c[1], n_stripe = c[2];
    const int total = n_wg_m * n_wg_n;
    std::vector<int> seen(static_cast<size_t>(total), 0);
    const int wgs_per_stripe = n_wg_m * n_stripe;
    for (int wg_id = 0; wg_id < total; ++wg_id) {
      const int stripe = wg_id / wgs_per_stripe;
      const int srem = wg_id - stripe * wgs_per_stripe;
      const int sn0 = stripe * n_stripe;
      const int sw = (sn0 + n_stripe <= n_wg_n) ? n_stripe : (n_wg_n - sn0);
      const int wg_m = srem / sw;
      const int wg_n = sn0 + (srem - wg_m * sw);
      if (wg_m < 0 || wg_m >= n_wg_m || wg_n < 0 || wg_n >= n_wg_n) {
        std::fprintf(stderr, "FAIL: L2 swizzle out of bounds\n");
        std::exit(1);
      }
      seen[static_cast<size_t>(wg_m * n_wg_n + wg_n)] += 1;
    }
    for (int v : seen) {
      if (v != 1) {
        std::fprintf(stderr, "FAIL: L2 swizzle not a bijection\n");
        std::exit(1);
      }
    }
  }
  std::printf("PASS: test_pf64_contracts_and_repack_v2_math (IQ2_XXS/IQ2_S/IQ3_S bit-exact + L2 swizzle bijection)\n");
}

static void test_host_ar_vs_sycl_bf16() {
  using bf16 = sycl::ext::oneapi::bfloat16;
  static_assert(sizeof(bf16) == sizeof(uint16_t), "bf16 size");
  const size_t n = 4097u;
  for (int tp : {2, 3, 4}) {
    std::vector<std::vector<bf16>> sycl_b(static_cast<size_t>(tp), std::vector<bf16>(n));
    std::vector<std::vector<uint16_t>> fast_b(static_cast<size_t>(tp), std::vector<uint16_t>(n));
    uint32_t rng = 0x55AA1234u + static_cast<uint32_t>(tp * 31);
    for (int r = 0; r < tp; ++r) {
      for (size_t i = 0; i < n; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        uint16_t bits = static_cast<uint16_t>(rng & 0xFFFFu);
        if (i == 0) bits = 0x0000u;
        else if (i == 1) bits = 0x8000u;
        else if (i == 2) bits = 0x3F80u;
        else if (i == 3) bits = 0x3B80u;
        else if (i == 4) bits = 0x7F7Fu;
        else if (i == 5) bits = 0x7F80u;
        else if (i == 6) bits = 0xFF80u;
        else if (i == 7) bits = 0x7FC0u;
        bf16 v{};
        std::memcpy(&v, &bits, sizeof(bits));
        sycl_b[static_cast<size_t>(r)][i] = v;
        fast_b[static_cast<size_t>(r)][i] = bits;
      }
    }
    for (size_t i = 0; i < n; ++i) {
      float acc = static_cast<float>(sycl_b[0][i]);
      for (int r = 1; r < tp; ++r) acc += static_cast<float>(sycl_b[static_cast<size_t>(r)][i]);
      sycl_b[0][i] = bf16(acc);
    }
    std::vector<uint16_t *> ptrs(static_cast<size_t>(tp));
    for (int r = 0; r < tp; ++r) ptrs[static_cast<size_t>(r)] = fast_b[static_cast<size_t>(r)].data();
    hy41_host_allreduce_bf16_range(ptrs.data(), tp, 0u, n);
    for (size_t i = 0; i < n; ++i) {
      uint16_t sbits = 0;
      std::memcpy(&sbits, &sycl_b[0][i], sizeof(sbits));
      const bool s_nan = ((sbits & 0x7F80u) == 0x7F80u) && ((sbits & 0x007Fu) != 0u);
      const bool f_nan = ((fast_b[0][i] & 0x7F80u) == 0x7F80u) && ((fast_b[0][i] & 0x007Fu) != 0u);
      if (s_nan && f_nan) continue;
      if (sbits != fast_b[0][i]) {
        std::fprintf(stderr, "SYCL bf16 mismatch tp=%d i=%zu sycl=0x%04x fast=0x%04x\n", tp, i, sbits, fast_b[0][i]);
        std::exit(1);
      }
    }
  }
}

int main() {
  test_host_ar_vs_sycl_bf16();
  test_iq_s8_sign_pack_and_grids();
  test_pf64_contracts_and_repack_v2_math();
  test_cpu_moe_parity_and_async();
  test_hot_ranker();
  test_iq_soa16_and_dequant();
  test_cpu_moe_iq_parity();
  bench_epyc_cold_moe();
  maybe_run_gpu_parity();
    // 64-thread mixed-active-wave barrier stress test (alternates n_jobs=1..6 across all 3 Q8 modes!)
  {
    const int nt_stress = std::min<int>(64, std::max<int>(4, static_cast<int>(std::thread::hardware_concurrency() / 2u)));
    Hy41CpuMoePool stress_pool(nt_stress);
    const int H = 256, I = 256;
    std::vector<uint8_t> gu_raw(static_cast<size_t>(2 * I) * 66u, 0u);
    std::vector<uint8_t> dn_raw(static_cast<size_t>(H) * 66u, 0u);
    for (size_t i = 0; i < gu_raw.size(); i += 66u) { gu_raw[i] = 0x00; gu_raw[i + 1] = 0x38; gu_raw[i + 2] = 0x55; }
    for (size_t i = 0; i < dn_raw.size(); i += 66u) { dn_raw[i] = 0x00; dn_raw[i + 1] = 0x38; dn_raw[i + 2] = 0x33; }
    std::vector<uint16_t> x_in(static_cast<size_t>(8 * H), 0x3F80u);
    std::vector<float> y_ref(static_cast<size_t>(8 * H), 0.0f);
    std::vector<float> y_cur(static_cast<size_t>(8 * H), 0.0f);
    Hy41CpuExpertJob base_job{};
    base_job.gu_iq_raw = gu_raw.data();
    base_job.dn_iq_raw = dn_raw.data();
    base_job.gu_fmt = 1;
    base_job.dn_fmt = 1;
    base_job.n_tok = 4;
    const int32_t s_pos[4] = {0, 1, 2, 3};
    const float s_w[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    base_job.tok_pos = s_pos;
    base_job.tok_w = s_w;
    bool stress_ok = true;
    for (int mode = 0; mode <= 2; ++mode) {
      char mbuf[4];
      std::snprintf(mbuf, sizeof(mbuf), "%d", mode);
      setenv("XEN_HY41_CPU_IQ_Q8", mbuf, 1);
      stress_pool.execute(8, H, I, 0.0f, x_in.data(), &base_job, 1, y_ref.data(), true);
      for (int iter = 0; iter < 40; ++iter) {
        const int nj = 1 + (iter % 6);
        std::vector<Hy41CpuExpertJob> js(static_cast<size_t>(nj), base_job);
        stress_pool.execute(8, H, I, 0.0f, x_in.data(), js.data(), nj, y_cur.data(), true);
        for (int c = 0; c < H; ++c) {
          if (std::fabs(y_cur[static_cast<size_t>(c)] - static_cast<float>(nj) * y_ref[static_cast<size_t>(c)]) > 1e-3f) {
            stress_ok = false;
            break;
          }
        }
        if (!stress_ok) break;
      }
      if (!stress_ok) break;
    }
    unsetenv("XEN_HY41_CPU_IQ_Q8");
    check(stress_ok, "64-thread mixed-wave barrier stress test across Q8 modes 0/1/2 (120 waves)");
    if (stress_ok) std::printf("[PASS] 64-thread mixed-wave barrier stress test (120 waves across Q8 modes 0/1/2)\n");
  }

  std::printf("hy41_perf_kernels_host: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
