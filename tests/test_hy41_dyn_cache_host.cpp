// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
// Host unit tests for DynamicExpertCache (LRU/frequency admission, active-slot safety, bijection,
// domain-shift hit-rate lift, and bit-exact INT4 MoE numerical parity across dynamic swaps).

#include "xenithium/rt/dyn_expert_cache.hpp"
#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

#define CHECK(cond)                                                                              \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);                    \
      return 1;                                                                                  \
    }                                                                                            \
  } while (0)

using namespace xenithium::rt;

// Test 1: Rank-seeded initial recency protects global hub slot 0 and evicts coldest rank hot-1 first.
int test_rank_seeded_eviction_and_active_guard() {
  const int E = 16, H = 6;
  std::vector<int> l2s(E, -1);
  // Initial placement: expert i -> slot i for i in 0..5
  for (int i = 0; i < H; ++i) l2s[i] = i;

  LayerDynamicExpertCache cache;
  cache.init(E, H, l2s.data());
  CHECK(cache.active());
  CHECK(cache.verify_invariants(l2s.data()));

  // Step 1: experts 0, 1 hot; expert 7 cold miss (promote_thresh=1) -> must evict slot 5 (expert 5)!
  int32_t act_e[] = {0, 1, 7};
  int32_t act_nt[] = {1, 1, 1};
  std::vector<ExpertPromotionOp> ops;
  uint64_t sh = 0, sm = 0;
  DynCacheConfig cfg;
  cfg.promote_thresh = 1;
  cfg.max_promote_per_step = 4;
  cache.plan_step(l2s.data(), act_e, act_nt, 3, cfg, ops, sh, sm);
  CHECK(sh == 2 && sm == 1);
  CHECK(ops.size() == 1);
  CHECK(ops[0].loc_e == 7 && ops[0].victim_slot == 5 && ops[0].evicted_e == 5);
  // Verify l2s was NOT mutated before commit_step!
  CHECK(l2s[5] == 5 && l2s[7] == -1);
  cache.commit_step(l2s.data(), ops);
  CHECK(l2s[5] == -1 && l2s[7] == 5);
  CHECK(cache.verify_invariants(l2s.data()));

  // Step 2: ALL 6 hot slots are active + 2 cold misses -> ZERO evictions allowed (Invariant I1)!
  int32_t all_act_e[] = {0, 1, 2, 3, 4, 7, 8, 9};
  int32_t all_act_nt[] = {1, 1, 1, 1, 1, 1, 2, 2};
  cache.plan_step(l2s.data(), all_act_e, all_act_nt, 8, cfg, ops, sh, sm);
  CHECK(sh == 6 && sm == 4);
  CHECK(ops.empty());
  CHECK(cache.verify_invariants(l2s.data()));

  // Step 3a: min_idle_age=16 anti-thrash blocks evicting slots touched 1 step ago!
  cfg.pin_top_slots = 2;
  {
    int32_t probe_e[] = {8};
    int32_t probe_nt[] = {1};
    cache.plan_step(l2s.data(), probe_e, probe_nt, 1, cfg, ops, sh, sm);
    CHECK(ops.empty());
  }
  // Step 3b: with min_idle_age=1 & use_tinylfu=false, pin_top_slots=2 + 4 cold misses -> never evicts slots 0 or 1!
  cfg.min_idle_age = 1;
  cfg.use_tinylfu = false;
  int32_t miss4_e[] = {8, 9, 10, 11};
  int32_t miss4_nt[] = {1, 3, 2, 4};
  cache.plan_step(l2s.data(), miss4_e, miss4_nt, 4, cfg, ops, sh, sm);
  CHECK(ops.size() == 4);
  // Highest nt (11 with nt=4) must be promoted first!
  CHECK(ops[0].loc_e == 11);
  for (const auto &op : ops) {
    CHECK(op.victim_slot >= 2 && op.victim_slot < H);
  }
  cache.commit_step(l2s.data(), ops);
  CHECK(l2s[0] == 0 && l2s[1] == 1);
  CHECK(cache.verify_invariants(l2s.data()));
  std::printf("[PASS] test_rank_seeded_eviction_and_active_guard\n");
  return 0;
}

// Test 2: Admission filter (promote_thresh=2) rejects one-hit wonders and promotes repeated cold misses.
int test_admission_threshold_and_stress_bijection() {
  const int E = 64, H = 24;
  std::vector<int> l2s(E, -1);
  for (int i = 0; i < H; ++i) l2s[i] = i;
  LayerDynamicExpertCache cache;
  cache.init(E, H, l2s.data());

  DynCacheConfig cfg;
  cfg.promote_thresh = 2;
  cfg.max_promote_per_step = 4;

  std::vector<ExpertPromotionOp> ops;
  uint64_t sh = 0, sm = 0;
  // First miss on expert 40 -> NOT promoted yet
  int32_t e1[] = {40};
  int32_t n1[] = {1};
  cache.plan_step(l2s.data(), e1, n1, 1, cfg, ops, sh, sm);
  CHECK(ops.empty());
  // Second miss on expert 40 -> promoted!
  cache.plan_step(l2s.data(), e1, n1, 1, cfg, ops, sh, sm);
  CHECK(ops.size() == 1 && ops[0].loc_e == 40);
  cache.commit_step(l2s.data(), ops);
  CHECK(l2s[40] >= 0 && l2s[40] < H);
  CHECK(cache.verify_invariants(l2s.data()));

  // Stress 5,000 random multi-token steps verifying bijection & zero active-slot eviction!
  std::mt19937 rng(20261225);
  for (int step = 0; step < 5000; ++step) {
    int32_t ae[8];
    int32_t an[8];
    bool used[64] = {};
    int na = 0;
    for (int k = 0; k < 8; ++k) {
      int e = static_cast<int>(rng() % E);
      if (!used[e]) { used[e] = true; ae[na] = e; an[na] = 1 + static_cast<int>(rng() % 3); ++na; }
    }
    cache.plan_step(l2s.data(), ae, an, na, cfg, ops, sh, sm);
    // Invariant I1: none of the victim slots may hold an active expert!
    for (const auto &op : ops) {
      for (int i = 0; i < na; ++i) CHECK(op.evicted_e != ae[i]);
    }
    cache.commit_step(l2s.data(), ops);
    if ((step % 50) == 0) CHECK(cache.verify_invariants(l2s.data()));
  }
  CHECK(cache.verify_invariants(l2s.data()));
  std::printf("[PASS] test_admission_threshold_and_stress_bijection (5000 steps)\n");
  return 0;
}

// Test 3: Realistic Hy4.1 domain-shift simulation (512 experts, 290 hot slots, 86% static -> >=97% dynamic warm!).
int test_hy41_domain_shift_hit_rate() {
  const int E = 512, H = 290;
  std::vector<int> l2s_static(E, -1), l2s_dyn(E, -1);
  for (int i = 0; i < H; ++i) { l2s_static[i] = i; l2s_dyn[i] = i; }

  ModelDynamicExpertCache mcache;
  mcache.resize(2);
  mcache.init_layer(1, E, H, l2s_dyn.data());

  // Domain working set: 100 global hot hubs [0..99] (86% mass) + 35 domain-specific cold experts [300..334] (14% mass)!
  std::mt19937 rng(42);
  DynCacheConfig cfg;
  cfg.promote_thresh = 1;
  cfg.max_promote_per_step = 4;

  uint64_t static_h = 0, static_m = 0;
  std::vector<ExpertPromotionOp> ops;
  for (int step = 0; step < 300; ++step) {
    int32_t ae[16], an[16];
    bool seen[512] = {};
    int na = 0;
    for (int k = 0; k < 16; ++k) {
      const bool cold_pick = (rng() % 100) < 14;
      const int e = cold_pick ? (300 + static_cast<int>(rng() % 35)) : static_cast<int>(rng() % 100);
      if (!seen[e]) { seen[e] = true; ae[na] = e; an[na] = 1; ++na; }
    }
    for (int i = 0; i < na; ++i) {
      if (l2s_static[ae[i]] >= 0 && l2s_static[ae[i]] < H) ++static_h; else ++static_m;
    }
    mcache.plan_layer(1, l2s_dyn.data(), ae, an, na, cfg, ops);
    mcache.commit_layer(1, l2s_dyn.data(), ops, 0.08);
  }
  const double st_hr = static_cast<double>(static_h) / static_cast<double>(static_h + static_m);
  const double dyn_hr = mcache.stats().hit_rate();
  CHECK(st_hr >= 0.82 && st_hr <= 0.90);
  CHECK(dyn_hr >= 0.96);
  CHECK(mcache.layer(1).verify_invariants(l2s_dyn.data()));
  const std::string tel = mcache.format_telemetry();
  CHECK(tel.find("dyn_cache: hits=") != std::string::npos);
  std::printf("[PASS] test_hy41_domain_shift_hit_rate (static=%.1f%% -> dynamic=%.1f%%, %s)\n",
              st_hr * 100.0, dyn_hr * 100.0, tel.c_str());
  return 0;
}

// Test 4: Bit-exact numerical parity (cos == 1.0, max_abs == 0.0) across dynamic hot<->cold swaps!
int test_bit_exact_moe_parity_across_swaps() {
  using namespace xenithium::arch::hy41;
  const int E = 12, H_SLOTS = 5, D = 128, I = 128;
  const size_t gu_pk_e = static_cast<size_t>(2 * I) * static_cast<size_t>(D / 8);
  const size_t gu_sc_e = static_cast<size_t>(2 * I) * static_cast<size_t>(D / 128);
  const size_t dn_pk_e = static_cast<size_t>(D) * static_cast<size_t>(I / 8);
  const size_t dn_sc_e = static_cast<size_t>(D) * static_cast<size_t>(I / 128);

  std::mt19937 rng(777);
  // Full immutable host store [0..E)
  std::vector<uint32_t> host_gu_pk(static_cast<size_t>(E) * gu_pk_e);
  std::vector<uint16_t> host_gu_sc(static_cast<size_t>(E) * gu_sc_e);
  std::vector<uint32_t> host_dn_pk(static_cast<size_t>(E) * dn_pk_e);
  std::vector<uint16_t> host_dn_sc(static_cast<size_t>(E) * dn_sc_e);
  for (auto &v : host_gu_pk) v = rng();
  for (auto &v : host_dn_pk) v = rng();
  for (auto &v : host_gu_sc) v = 0x3C00u;  // BF16 ~0.0078125? 0x3B80 = 0.00390625, 0x3C00 = 0.0078125
  for (auto &v : host_dn_sc) v = 0x3C00u;

  // Simulated VRAM hot buffer [0..H_SLOTS) initialized with experts 0..H_SLOTS-1
  std::vector<uint32_t> vram_gu_pk(static_cast<size_t>(H_SLOTS) * gu_pk_e);
  std::vector<uint16_t> vram_gu_sc(static_cast<size_t>(H_SLOTS) * gu_sc_e);
  std::vector<uint32_t> vram_dn_pk(static_cast<size_t>(H_SLOTS) * dn_pk_e);
  std::vector<uint16_t> vram_dn_sc(static_cast<size_t>(H_SLOTS) * dn_sc_e);
  std::memcpy(vram_gu_pk.data(), host_gu_pk.data(), vram_gu_pk.size() * 4);
  std::memcpy(vram_gu_sc.data(), host_gu_sc.data(), vram_gu_sc.size() * 2);
  std::memcpy(vram_dn_pk.data(), host_dn_pk.data(), vram_dn_pk.size() * 4);
  std::memcpy(vram_dn_sc.data(), host_dn_sc.data(), vram_dn_sc.size() * 2);

  std::vector<int> l2s(E, -1);
  for (int s = 0; s < H_SLOTS; ++s) l2s[s] = s;
  LayerDynamicExpertCache cache;
  cache.init(E, H_SLOTS, l2s.data());

  std::vector<uint16_t> lat_in(static_cast<size_t>(2 * D), 0x3F00u);  // BF16 0.5
  DynCacheConfig cfg;
  cfg.promote_thresh = 1;
  cfg.max_promote_per_step = 2;
  cfg.min_idle_age = 1;
  cfg.use_tinylfu = false;

  double max_abs = 0.0;
  uint64_t swaps = 0;
  for (int step = 0; step < 100; ++step) {
    // Route 3 unique experts across 2 rows
    int32_t ae[3] = {static_cast<int32_t>((step * 3) % E),
                     static_cast<int32_t>((step * 3 + 4) % E),
                     static_cast<int32_t>((step * 3 + 9) % E)};
    int32_t an[3] = {1, 2, 1};
    int32_t pos0[1] = {0}, pos1[2] = {0, 1}, pos2[1] = {1};
    float wt0[1] = {0.4f}, wt1[2] = {0.3f, 0.5f}, wt2[1] = {0.5f};
    const int32_t *pos_arr[3] = {pos0, pos1, pos2};
    const float *wt_arr[3] = {wt0, wt1, wt2};

    // Reference: execute all 3 experts from immutable host store
    std::vector<Hy41CpuExpertJob> ref_jobs(3);
    for (int i = 0; i < 3; ++i) {
      const size_t e = static_cast<size_t>(ae[i]);
      ref_jobs[i].gu_packed = host_gu_pk.data() + e * gu_pk_e;
      ref_jobs[i].gu_scale_bf16 = host_gu_sc.data() + e * gu_sc_e;
      ref_jobs[i].dn_packed = host_dn_pk.data() + e * dn_pk_e;
      ref_jobs[i].dn_scale_bf16 = host_dn_sc.data() + e * dn_sc_e;
      ref_jobs[i].tok_pos = pos_arr[i];
      ref_jobs[i].tok_w = wt_arr[i];
      ref_jobs[i].n_tok = an[i];
    }
    std::vector<float> ref_out(static_cast<size_t>(2 * D), 0.0f);
    hy41_cpu_moe_int4_scalar_ref(2, D, I, 7.0f, lat_in.data(), ref_jobs.data(), 3, ref_out.data(), true);

    // Dynamic split: hot experts from vram_*, cold experts from host_*
    std::vector<Hy41CpuExpertJob> dyn_jobs(3);
    for (int i = 0; i < 3; ++i) {
      const int e = ae[i];
      const int s = l2s[static_cast<size_t>(e)];
      if (s >= 0 && s < H_SLOTS) {
        const size_t su = static_cast<size_t>(s);
        dyn_jobs[i].gu_packed = vram_gu_pk.data() + su * gu_pk_e;
        dyn_jobs[i].gu_scale_bf16 = vram_gu_sc.data() + su * gu_sc_e;
        dyn_jobs[i].dn_packed = vram_dn_pk.data() + su * dn_pk_e;
        dyn_jobs[i].dn_scale_bf16 = vram_dn_sc.data() + su * dn_sc_e;
      } else {
        const size_t eu = static_cast<size_t>(e);
        dyn_jobs[i].gu_packed = host_gu_pk.data() + eu * gu_pk_e;
        dyn_jobs[i].gu_scale_bf16 = host_gu_sc.data() + eu * gu_sc_e;
        dyn_jobs[i].dn_packed = host_dn_pk.data() + eu * dn_pk_e;
        dyn_jobs[i].dn_scale_bf16 = host_dn_sc.data() + eu * dn_sc_e;
      }
      dyn_jobs[i].tok_pos = pos_arr[i];
      dyn_jobs[i].tok_w = wt_arr[i];
      dyn_jobs[i].n_tok = an[i];
    }
    std::vector<float> dyn_out(static_cast<size_t>(2 * D), 0.0f);
    hy41_cpu_moe_int4_scalar_ref(2, D, I, 7.0f, lat_in.data(), dyn_jobs.data(), 3, dyn_out.data(), true);

    for (size_t k = 0; k < ref_out.size(); ++k) {
      max_abs = std::max(max_abs, static_cast<double>(std::fabs(ref_out[k] - dyn_out[k])));
    }

    // Plan, copy promoted experts into vram_*[victim_slot], and commit!
    std::vector<ExpertPromotionOp> ops;
    uint64_t sh = 0, sm = 0;
    cache.plan_step(l2s.data(), ae, an, 3, cfg, ops, sh, sm);
    for (const auto &op : ops) {
      const size_t eu = static_cast<size_t>(op.loc_e);
      const size_t su = static_cast<size_t>(op.victim_slot);
      std::memcpy(vram_gu_pk.data() + su * gu_pk_e, host_gu_pk.data() + eu * gu_pk_e, gu_pk_e * 4);
      std::memcpy(vram_gu_sc.data() + su * gu_sc_e, host_gu_sc.data() + eu * gu_sc_e, gu_sc_e * 2);
      std::memcpy(vram_dn_pk.data() + su * dn_pk_e, host_dn_pk.data() + eu * dn_pk_e, dn_pk_e * 4);
      std::memcpy(vram_dn_sc.data() + su * dn_sc_e, host_dn_sc.data() + eu * dn_sc_e, dn_sc_e * 2);
      ++swaps;
    }
    cache.commit_step(l2s.data(), ops);
    CHECK(cache.verify_invariants(l2s.data()));
  }
  CHECK(max_abs == 0.0);
  CHECK(swaps > 50);
  std::printf("[PASS] test_bit_exact_moe_parity_across_swaps (max_abs=0.0, swaps=%llu)\n",
              static_cast<unsigned long long>(swaps));
  return 0;
}


int test_all_6_formats_and_h128_swaps() {
  // Verify all 6 Hy4.1 expert formats (INT4, IQ3_S, IQ2_S, IQ2_XXS, IQ1_M, IQ1_S) fit inside
  // the 4 MiB/promotion BCS staging slab at real Hy4.1 geometry (1536 x 1536) with 64 B alignment,
  // and verify bit-exact MoE parity across W-TinyLFU swaps for all 5 IQ formats with hadamard_block=128.
  constexpr size_t kSlabPerPromo = 4u << 20;
  auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t{63}; };
  constexpr int kRealH = 1536;
  constexpr int kRealI = 1536;
  // INT4-g128: gu (3072 x 1536) + dn (1536 x 1536)
  const size_t int4_bytes =
      align64(static_cast<size_t>(2 * kRealI) * (kRealH / 8) * 4u) +
      align64(static_cast<size_t>(2 * kRealI) * (kRealH / 128) * 2u) +
      align64(static_cast<size_t>(kRealH) * (kRealI / 8) * 4u) +
      align64(static_cast<size_t>(kRealH) * (kRealI / 128) * 2u);
  CHECK(int4_bytes <= kSlabPerPromo);

  struct FmtSpec {
    uint8_t fmt;
    size_t blk_bytes;
    const char *name;
  };
  const FmtSpec iq_fmts[] = {
      {1, 66, "iq2xxs"},
      {2, 50, "iq1s"},
      {3, 82, "iq2s"},
      {4, 110, "iq3s"},
      {5, 56, "iq1m"},
  };
  for (const auto &fs : iq_fmts) {
    const size_t gu_b = static_cast<size_t>(2 * kRealI) * (kRealH / 256) * fs.blk_bytes;
    const size_t dn_b = static_cast<size_t>(kRealH) * (kRealI / 256) * fs.blk_bytes;
    CHECK(align64(gu_b) + align64(dn_b) <= kSlabPerPromo);
    CHECK((fs.blk_bytes % 2u) == 0u && (fs.blk_bytes / 2u) <= 64u);
  }

  // Bit-exact swap parity with Hy41CpuMoePool + hadamard_block=128 across all 5 IQ formats (incl. IQ1_S & IQ1_M!)
  constexpr int D = 256;
  constexpr int I = 256;
  constexpr int E = 12;
  constexpr int H_SLOTS = 4;
  std::mt19937 rng(0x51A1128u);
  std::vector<uint16_t> lat_in(static_cast<size_t>(2 * D));
  for (auto &h : lat_in) {
    float v = static_cast<float>(static_cast<int>(rng() % 200) - 100) * 0.01f;
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    h = static_cast<uint16_t>(u >> 16);
  }
  xenithium::arch::hy41::Hy41CpuMoePool pool(2);

  for (const auto &fs : iq_fmts) {
    const size_t gu_e = static_cast<size_t>(2 * I) * (D / 256) * fs.blk_bytes;
    const size_t dn_e = static_cast<size_t>(D) * (I / 256) * fs.blk_bytes;
    std::vector<uint8_t> host_gu(static_cast<size_t>(E) * gu_e);
    std::vector<uint8_t> host_dn(static_cast<size_t>(E) * dn_e);
    for (size_t i = 0; i < host_gu.size(); ++i) host_gu[i] = static_cast<uint8_t>(rng() & 0xFFu);
    for (size_t i = 0; i < host_dn.size(); ++i) host_dn[i] = static_cast<uint8_t>(rng() & 0xFFu);
    // Keep FP16 superblock scale bytes finite and small (0x3800 = 0.5f) so no NaN/Inf from random bytes.
    auto sanitize_scales = [&](std::vector<uint8_t> &buf) {
      for (size_t off = 0; off < buf.size(); off += fs.blk_bytes) {
        if (fs.fmt == 5) {
          // IQ1_M (56 B) packs FP16 d across the top nibbles of the 4 u16 scales at bytes 48..55:
          // dbits = (s0>>12) | ((s1>>8)&0xF0) | ((s2>>4)&0xF00) | (s3&0xF000) -> 0x3800 (0.5f)
          buf[off + 49] = static_cast<uint8_t>((buf[off + 49] & 0x0Fu) | 0x00u);
          buf[off + 51] = static_cast<uint8_t>((buf[off + 51] & 0x0Fu) | 0x00u);
          buf[off + 53] = static_cast<uint8_t>((buf[off + 53] & 0x0Fu) | 0x80u);
          buf[off + 55] = static_cast<uint8_t>((buf[off + 55] & 0x0Fu) | 0x30u);
          continue;
        }
        buf[off + 0] = 0x00u;
        buf[off + 1] = 0x38u;  // 0.5 in IEEE FP16
      }
    };
    sanitize_scales(host_gu);
    sanitize_scales(host_dn);

    std::vector<uint8_t> vram_gu(static_cast<size_t>(H_SLOTS) * gu_e);
    std::vector<uint8_t> vram_dn(static_cast<size_t>(H_SLOTS) * dn_e);
    std::memcpy(vram_gu.data(), host_gu.data(), vram_gu.size());
    std::memcpy(vram_dn.data(), host_dn.data(), vram_dn.size());

    std::vector<int> l2s(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) l2s[static_cast<size_t>(e)] = e;
    LayerDynamicExpertCache cache;
    cache.init(E, H_SLOTS, l2s.data());

    DynCacheConfig cfg{};
    cfg.promote_thresh = 1;
    cfg.max_promote_per_step = 2;
    cfg.min_idle_age = 1;
    cfg.use_tinylfu = true;

    double max_abs = 0.0;
    uint64_t swaps = 0;
    for (int step = 0; step < 30; ++step) {
      const int ae[2] = {4 + (step % 8), (step + 5) % E};
      const int an[2] = {1, 2};
      const int32_t pos0[1] = {0};
      const float wt0[1] = {0.6f};
      const int32_t pos1[2] = {0, 1};
      const float wt1[2] = {0.25f, 0.75f};
      const int32_t *pos_arr[2] = {pos0, pos1};
      const float *wt_arr[2] = {wt0, wt1};

      std::vector<xenithium::arch::hy41::Hy41CpuExpertJob> ref_jobs(2), dyn_jobs(2);
      for (int i = 0; i < 2; ++i) {
        const size_t eu = static_cast<size_t>(ae[i]);
        ref_jobs[i].gu_fmt = fs.fmt;
        ref_jobs[i].dn_fmt = fs.fmt;
        ref_jobs[i].gu_iq_raw = host_gu.data() + eu * gu_e;
        ref_jobs[i].dn_iq_raw = host_dn.data() + eu * dn_e;
        ref_jobs[i].tok_pos = pos_arr[i];
        ref_jobs[i].tok_w = wt_arr[i];
        ref_jobs[i].n_tok = an[i];

        const int s = l2s[eu];
        dyn_jobs[i] = ref_jobs[i];
        if (s >= 0 && s < H_SLOTS) {
          const size_t su = static_cast<size_t>(s);
          dyn_jobs[i].gu_iq_raw = vram_gu.data() + su * gu_e;
          dyn_jobs[i].dn_iq_raw = vram_dn.data() + su * dn_e;
        }
      }
      std::vector<float> ref_out(static_cast<size_t>(2 * D), 0.0f);
      std::vector<float> dyn_out(static_cast<size_t>(2 * D), 0.0f);
      pool.execute(2, D, I, 7.0f, lat_in.data(), ref_jobs.data(), 2, ref_out.data(), true, 128);
      pool.execute(2, D, I, 7.0f, lat_in.data(), dyn_jobs.data(), 2, dyn_out.data(), true, 128);
      for (size_t k = 0; k < ref_out.size(); ++k) {
        CHECK(std::isfinite(ref_out[k]) && std::isfinite(dyn_out[k]));
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(ref_out[k] - dyn_out[k])));
      }

      std::vector<ExpertPromotionOp> ops;
      uint64_t sh = 0, sm = 0;
      cache.plan_step(l2s.data(), ae, an, 2, cfg, ops, sh, sm);
      for (const auto &op : ops) {
        const size_t eu = static_cast<size_t>(op.loc_e);
        const size_t su = static_cast<size_t>(op.victim_slot);
        std::memcpy(vram_gu.data() + su * gu_e, host_gu.data() + eu * gu_e, gu_e);
        std::memcpy(vram_dn.data() + su * dn_e, host_dn.data() + eu * dn_e, dn_e);
        ++swaps;
      }
      cache.commit_step(l2s.data(), ops);
      CHECK(cache.verify_invariants(l2s.data()));
    }
    CHECK(max_abs == 0.0);
    CHECK(swaps > 0);
  }

  // Also verify INT4-g128 (fmt=0) swap parity with hadamard_block=128 via Hy41CpuMoePool!
  {
    const size_t gu_pk_e = static_cast<size_t>(2 * I) * (D / 8);
    const size_t gu_sc_e = static_cast<size_t>(2 * I) * (D / 128);
    const size_t dn_pk_e = static_cast<size_t>(D) * (I / 8);
    const size_t dn_sc_e = static_cast<size_t>(D) * (I / 128);
    std::vector<uint32_t> host_gu_pk(static_cast<size_t>(E) * gu_pk_e);
    std::vector<uint16_t> host_gu_sc(static_cast<size_t>(E) * gu_sc_e, 0x3C00u);  // BF16 ~0.0078
    std::vector<uint32_t> host_dn_pk(static_cast<size_t>(E) * dn_pk_e);
    std::vector<uint16_t> host_dn_sc(static_cast<size_t>(E) * dn_sc_e, 0x3C00u);
    for (auto &w : host_gu_pk) w = rng();
    for (auto &w : host_dn_pk) w = rng();

    std::vector<uint32_t> vram_gu_pk(static_cast<size_t>(H_SLOTS) * gu_pk_e);
    std::vector<uint16_t> vram_gu_sc(static_cast<size_t>(H_SLOTS) * gu_sc_e);
    std::vector<uint32_t> vram_dn_pk(static_cast<size_t>(H_SLOTS) * dn_pk_e);
    std::vector<uint16_t> vram_dn_sc(static_cast<size_t>(H_SLOTS) * dn_sc_e);
    std::memcpy(vram_gu_pk.data(), host_gu_pk.data(), vram_gu_pk.size() * 4);
    std::memcpy(vram_gu_sc.data(), host_gu_sc.data(), vram_gu_sc.size() * 2);
    std::memcpy(vram_dn_pk.data(), host_dn_pk.data(), vram_dn_pk.size() * 4);
    std::memcpy(vram_dn_sc.data(), host_dn_sc.data(), vram_dn_sc.size() * 2);

    std::vector<int> l2s(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) l2s[static_cast<size_t>(e)] = e;
    LayerDynamicExpertCache cache;
    cache.init(E, H_SLOTS, l2s.data());
    DynCacheConfig cfg{};
    cfg.promote_thresh = 1;
    cfg.max_promote_per_step = 2;
    cfg.min_idle_age = 1;
    cfg.use_tinylfu = true;

    double max_abs = 0.0;
    uint64_t swaps = 0;
    for (int step = 0; step < 30; ++step) {
      const int ae[2] = {4 + (step % 8), (step + 5) % E};
      const int an[2] = {1, 2};
      const int32_t pos0[1] = {0};
      const float wt0[1] = {0.6f};
      const int32_t pos1[2] = {0, 1};
      const float wt1[2] = {0.25f, 0.75f};
      const int32_t *pos_arr[2] = {pos0, pos1};
      const float *wt_arr[2] = {wt0, wt1};

      std::vector<xenithium::arch::hy41::Hy41CpuExpertJob> ref_jobs(2), dyn_jobs(2);
      for (int i = 0; i < 2; ++i) {
        const size_t eu = static_cast<size_t>(ae[i]);
        ref_jobs[i].gu_fmt = 0;
        ref_jobs[i].dn_fmt = 0;
        ref_jobs[i].gu_packed = host_gu_pk.data() + eu * gu_pk_e;
        ref_jobs[i].gu_scale_bf16 = host_gu_sc.data() + eu * gu_sc_e;
        ref_jobs[i].dn_packed = host_dn_pk.data() + eu * dn_pk_e;
        ref_jobs[i].dn_scale_bf16 = host_dn_sc.data() + eu * dn_sc_e;
        ref_jobs[i].tok_pos = pos_arr[i];
        ref_jobs[i].tok_w = wt_arr[i];
        ref_jobs[i].n_tok = an[i];

        const int s = l2s[eu];
        dyn_jobs[i] = ref_jobs[i];
        if (s >= 0 && s < H_SLOTS) {
          const size_t su = static_cast<size_t>(s);
          dyn_jobs[i].gu_packed = vram_gu_pk.data() + su * gu_pk_e;
          dyn_jobs[i].gu_scale_bf16 = vram_gu_sc.data() + su * gu_sc_e;
          dyn_jobs[i].dn_packed = vram_dn_pk.data() + su * dn_pk_e;
          dyn_jobs[i].dn_scale_bf16 = vram_dn_sc.data() + su * dn_sc_e;
        }
      }
      std::vector<float> ref_out(static_cast<size_t>(2 * D), 0.0f);
      std::vector<float> dyn_out(static_cast<size_t>(2 * D), 0.0f);
      pool.execute(2, D, I, 7.0f, lat_in.data(), ref_jobs.data(), 2, ref_out.data(), true, 128);
      pool.execute(2, D, I, 7.0f, lat_in.data(), dyn_jobs.data(), 2, dyn_out.data(), true, 128);
      for (size_t k = 0; k < ref_out.size(); ++k) {
        CHECK(std::isfinite(ref_out[k]) && std::isfinite(dyn_out[k]));
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(ref_out[k] - dyn_out[k])));
      }

      std::vector<ExpertPromotionOp> ops;
      uint64_t sh = 0, sm = 0;
      cache.plan_step(l2s.data(), ae, an, 2, cfg, ops, sh, sm);
      for (const auto &op : ops) {
        const size_t eu = static_cast<size_t>(op.loc_e);
        const size_t su = static_cast<size_t>(op.victim_slot);
        std::memcpy(vram_gu_pk.data() + su * gu_pk_e, host_gu_pk.data() + eu * gu_pk_e, gu_pk_e * 4);
        std::memcpy(vram_gu_sc.data() + su * gu_sc_e, host_gu_sc.data() + eu * gu_sc_e, gu_sc_e * 2);
        std::memcpy(vram_dn_pk.data() + su * dn_pk_e, host_dn_pk.data() + eu * dn_pk_e, dn_pk_e * 4);
        std::memcpy(vram_dn_sc.data() + su * dn_sc_e, host_dn_sc.data() + eu * dn_sc_e, dn_sc_e * 2);
        ++swaps;
      }
      cache.commit_step(l2s.data(), ops);
      CHECK(cache.verify_invariants(l2s.data()));
    }
    CHECK(max_abs == 0.0);
    CHECK(swaps > 0);
  }
  std::printf("[PASS] test_all_6_formats_and_h128_swaps (INT4/IQ3_S/IQ2_S/IQ2_XXS/IQ1_M/IQ1_S + H128, max_abs=0.0)\n");
  return 0;
}


// Test 6: Wave-0 High-Confidence Prefill-Seeded W-TinyLFU warm-start:
// - Short prompts (<64 tok) skip seeding (zero TTFT tax on short turns; decode W-TinyLFU already warms in 1 turn).
// - Substantial prompts (>=64 tok) promote top <=4 repeated cold hubs (nt>=4) BEFORE Token #1!
int test_prefill_seed_warm_start() {
  const int E = 512, H = 290;
  std::vector<int> l2s(E, -1);
  for (int i = 0; i < H; ++i) l2s[i] = i;

  ModelDynamicExpertCache mc;
  mc.resize(2);
  mc.init_layer(1, E, H, l2s.data());

  std::vector<int32_t> ae, an;
  for (int i = 0; i < 12; ++i) { ae.push_back(i); an.push_back(10); }
  for (int i = 0; i < 10; ++i) { ae.push_back(310 + i); an.push_back(1 + i); }  // nt = 1..10 (313..319 have nt>=4)

  DynCacheConfig cfg;
  cfg.prefill_max_promote = 4;
  cfg.use_tinylfu = true;

  std::vector<ExpertPromotionOp> ops;
  // Short prompt (32 tok) -> must NOT seed noise (zero TTFT tax!)
  mc.plan_prefill_layer(1, l2s.data(), ae.data(), an.data(), static_cast<int>(ae.size()), 32, cfg, ops);
  CHECK(ops.empty());

  // Substantial prompt (128 tok) -> promotes top 4 repeated cold hubs [319, 318, 317, 316] (nt=10,9,8,7)!
  mc.plan_prefill_layer(1, l2s.data(), ae.data(), an.data(), static_cast<int>(ae.size()), 128, cfg, ops);
  CHECK(ops.size() == 4);
  for (const auto &op : ops) {
    CHECK(op.loc_e >= 316 && op.loc_e <= 319);
    CHECK(op.evicted_e >= 12);
  }
  mc.commit_prefill_layer(1, l2s.data(), ops, 0.04);
  CHECK(mc.stats().prefill_seeded == 4);
  CHECK(mc.stats().hits == 0 && mc.stats().misses == 0);
  CHECK(mc.layer(1).verify_invariants(l2s.data()));

  // First decode token routing to seeded hubs [319, 318] must IMMEDIATELY hit in VRAM!
  int32_t dec_e[] = {0, 1, 319, 318};
  int32_t dec_n[] = {1, 1, 1, 1};
  mc.plan_layer(1, l2s.data(), dec_e, dec_n, 4, cfg, ops);
  CHECK(mc.stats().hits == 4 && mc.stats().misses == 0);
  std::printf("[PASS] test_prefill_seed_warm_start (short=0 noise, long=4 hubs seeded, Turn-0 hit=4/4=100%%)\n");
  return 0;
}

// Test 7: Symmetric token-weighted cold admission (+nt matching slot_hits_ += nt) + legacy +1 mode + max_promote=4.
int test_token_weighted_cold_symmetric_admission() {
  const int E = 64, H = 24;
  std::vector<int> l2s_tw(E, -1), l2s_leg(E, -1);
  for (int i = 0; i < H; ++i) { l2s_tw[i] = i; l2s_leg[i] = i; }

  LayerDynamicExpertCache c_tw, c_leg;
  c_tw.init(E, H, l2s_tw.data());
  c_leg.init(E, H, l2s_leg.data());

  DynCacheConfig cfg_tw, cfg_leg;
  cfg_tw.promote_thresh = 2;
  cfg_tw.max_promote_per_step = 4;
  cfg_tw.token_weighted_cold = true;
  cfg_leg = cfg_tw;
  cfg_leg.token_weighted_cold = false;

  std::vector<ExpertPromotionOp> ops_tw, ops_leg;
  uint64_t sh = 0, sm = 0;

  // One-hit wonder (nt=1) must still be rejected under BOTH modes (1 < thresh=2)!
  int32_t e_one[] = {40};
  int32_t n_one[] = {1};
  c_tw.plan_step(l2s_tw.data(), e_one, n_one, 1, cfg_tw, ops_tw, sh, sm);
  c_leg.plan_step(l2s_leg.data(), e_one, n_one, 1, cfg_leg, ops_leg, sh, sm);
  CHECK(ops_tw.empty());
  CHECK(ops_leg.empty());

  // Burst cold experts in a single ZE-8 step (nt=3, 2, 4, 2 -> 4 repeated cold hubs in one step!):
  // token_weighted_cold=true promotes all 4 immediately (max_promote_per_step=4); legacy +1 promotes 0!
  int32_t e_burst[] = {41, 42, 43, 44};
  int32_t n_burst[] = {3, 2, 4, 2};
  c_tw.plan_step(l2s_tw.data(), e_burst, n_burst, 4, cfg_tw, ops_tw, sh, sm);
  c_leg.plan_step(l2s_leg.data(), e_burst, n_burst, 4, cfg_leg, ops_leg, sh, sm);
  CHECK(ops_tw.size() == 4);
  CHECK(ops_tw[0].loc_e == 43);  // highest nt (4) promoted first
  CHECK(ops_leg.empty());
  c_tw.commit_step(l2s_tw.data(), ops_tw);
  CHECK(c_tw.verify_invariants(l2s_tw.data()));
  for (int e : e_burst) CHECK(l2s_tw[e] >= 0 && l2s_tw[e] < H);

  // Verify 65535 saturation guard under huge nt does not overflow uint32/uint16 logic.
  int32_t e_sat[] = {50};
  int32_t n_sat[] = {70000};
  c_tw.plan_step(l2s_tw.data(), e_sat, n_sat, 1, cfg_tw, ops_tw, sh, sm);
  CHECK(ops_tw.size() == 1 && ops_tw[0].loc_e == 50);
  c_tw.commit_step(l2s_tw.data(), ops_tw);
  CHECK(c_tw.verify_invariants(l2s_tw.data()));

  std::printf("[PASS] test_token_weighted_cold_symmetric_admission (1-hit rejected, ZE-8 burst=4 promoted, legacy=0)\n");
  return 0;
}

}  // namespace

int main() {
  if (test_rank_seeded_eviction_and_active_guard() != 0) return 1;
  if (test_admission_threshold_and_stress_bijection() != 0) return 1;
  if (test_hy41_domain_shift_hit_rate() != 0) return 1;
  if (test_bit_exact_moe_parity_across_swaps() != 0) return 1;
  if (test_all_6_formats_and_h128_swaps() != 0) return 1;
  if (test_prefill_seed_warm_start() != 0) return 1;
  if (test_token_weighted_cold_symmetric_admission() != 0) return 1;
  std::printf("hy41_dyn_cache_host: ALL CHECKS PASS\n");
  return 0;
}
