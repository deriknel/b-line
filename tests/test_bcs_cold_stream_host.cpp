// B-Line · Host unit tests for PORTING-COOKBOOK §B.7 #4 BCS PCIe-Streamed Cold-Expert Prefill:
//   1. SlabLayout & align64_bytes across all 9 Hy4.1 + Ling-3.3 formats (incl. mixed layers)
//   2. Deterministic plan_cold_expert_groups + contiguous-run DMA coalescing + ping-pong slab assignment
//   3. Exact job-cap splitting (job_m_cap in {8, 16, 32}, M=2048 prefill-chunk stress, single-expert isolation)
//   4. Bit-exact INT4-g128 & odd-width IQ3_S/IQ2_S/IQ2_XS/IQ2_XXS SOA-16 repack kernel math parity
//   5. hadamard_block in {0, 128, 256} end-to-end invariance across raw -> SOA-16 repack
//   6. C03 iGPU auto-off, C04 48 MiB VRAM deduction, cold_ram == 0 zero-byte guard, slab MB clamping
//
// No GPU, no checkpoint, no network.
// Copyright 2026 nxtlvltech. Apache-2.0 (see LICENSE, NOTICE).

#define XEN_BCS_COLD_STREAM_HOST_ONLY 1
#include "xenithium/rt/bcs_cold_stream.hpp"
#include "xenithium/kernels/hadamard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xenithium;

namespace {

int g_pass = 0;
int g_fail = 0;

void expect(bool cond, const std::string &msg) {
  if (cond) {
    ++g_pass;
    std::printf("[PASS] %s\n", msg.c_str());
  } else {
    ++g_fail;
    std::printf("[FAIL] %s\n", msg.c_str());
  }
}

// Reference CPU repack_hy41_int4_soa16 (mirrors src/arch/hy41/hy41_moe_esimd.cpp:2309)
void ref_repack_int4_soa16(const uint32_t *pk_in, const uint16_t *sc_in,
                           int n_exp, int out_dim, int cols,
                           uint32_t *pk_out, uint16_t *sc_out) {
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

// Exact mirror of Hy41RepackInt4Soa16K ESIMD kernel (stride-17 SLM transpose)
void sim_esimd_repack_int4_soa16(const uint32_t *pk_in, const uint16_t *sc_in,
                                 int n_exp, int out_dim, int cols,
                                 uint32_t *pk_out, uint16_t *sc_out) {
  const int n_tiles = out_dim / 16;
  const int n_grp = cols / 128;
  const int k_u32 = cols / 8;
  const size_t blk_per_e = static_cast<size_t>(n_tiles) * static_cast<size_t>(n_grp);
  const size_t total_blocks = static_cast<size_t>(n_exp) * blk_per_e;
  const size_t out_dim_sz = static_cast<size_t>(n_tiles) * 16u;
  for (size_t blk = 0; blk < total_blocks; ++blk) {
    const size_t e = blk / blk_per_e;
    const size_t rem = blk - e * blk_per_e;
    const size_t t = rem / static_cast<size_t>(n_grp);
    const size_t g = rem - t * static_cast<size_t>(n_grp);
    uint32_t slm_pk[16 * 17] = {};
    uint32_t slm_sc[16] = {};
    for (int l = 0; l < 16; ++l) {
      const size_t row = t * 16u + static_cast<size_t>(l);
      const size_t pk_in_off = (e * out_dim_sz + row) * static_cast<size_t>(k_u32) + g * 16u;
      for (int w = 0; w < 16; ++w) slm_pk[l * 17 + w] = pk_in[pk_in_off + static_cast<size_t>(w)];
      slm_sc[l] = sc_in[(e * out_dim_sz + row) * static_cast<size_t>(n_grp) + g];
    }
    for (int w = 0; w < 16; ++w) {
      const size_t pk_out_off =
          ((e * static_cast<size_t>(n_tiles) + t) * static_cast<size_t>(n_grp) + g) * 256u +
          static_cast<size_t>(w) * 16u;
      for (int r = 0; r < 16; ++r) pk_out[pk_out_off + static_cast<size_t>(r)] = slm_pk[r * 17 + w];
    }
    const size_t sc_out_off = ((e * static_cast<size_t>(n_tiles) + t) * static_cast<size_t>(n_grp) + g) * 16u;
    for (int r = 0; r < 16; ++r) sc_out[sc_out_off + static_cast<size_t>(r)] = static_cast<uint16_t>(slm_sc[r]);
  }
}

// Reference CPU repack_hy41_iq_soa16 (mirrors src/arch/hy41/hy41_moe_esimd.cpp:692)
void ref_repack_iq_soa16(const uint16_t *src, uint16_t *dst,
                         int n_exp, int out_dim, int cols, int n_u16) {
  const int nb = cols / 256;
  const int n_tiles = out_dim / 16;
  const size_t src_row_u16 = static_cast<size_t>(nb) * static_cast<size_t>(n_u16);
  const size_t src_exp_u16 = static_cast<size_t>(out_dim) * src_row_u16;
  const size_t dst_sb_u16 = static_cast<size_t>(n_u16) * 16u;
  const size_t dst_tile_u16 = static_cast<size_t>(nb) * dst_sb_u16;
  const size_t dst_exp_u16 = static_cast<size_t>(n_tiles) * dst_tile_u16;
  for (int e = 0; e < n_exp; ++e) {
    const uint16_t *se = src + static_cast<size_t>(e) * src_exp_u16;
    uint16_t *de = dst + static_cast<size_t>(e) * dst_exp_u16;
    for (int nt = 0; nt < n_tiles; ++nt) {
      const uint16_t *st = se + static_cast<size_t>(nt * 16) * src_row_u16;
      uint16_t *dt = de + static_cast<size_t>(nt) * dst_tile_u16;
      for (int b = 0; b < nb; ++b) {
        uint16_t *dsb = dt + static_cast<size_t>(b) * dst_sb_u16;
        for (int lane = 0; lane < 16; ++lane) {
          const uint16_t *sb = st + static_cast<size_t>(lane) * src_row_u16 + static_cast<size_t>(b) * static_cast<size_t>(n_u16);
          for (int w = 0; w < n_u16; ++w) {
            dsb[static_cast<size_t>(w) * 16u + static_cast<size_t>(lane)] = sb[w];
          }
        }
      }
    }
  }
}

// Exact mirror of Hy41RepackIqSoa16K ESIMD kernel (bounds-exact 2B scalar load, stride-65 SLM)
void sim_esimd_repack_iq_soa16(const uint16_t *src, size_t src_len, uint16_t *dst,
                               int n_exp, int out_dim, int cols, int n_u16) {
  const int n_tiles = out_dim / 16;
  const int nb = cols / 256;
  const size_t blk_per_e = static_cast<size_t>(n_tiles) * static_cast<size_t>(nb);
  const size_t total_blocks = static_cast<size_t>(n_exp) * blk_per_e;
  const size_t out_dim_sz = static_cast<size_t>(n_tiles) * 16u;
  for (size_t blk = 0; blk < total_blocks; ++blk) {
    const size_t e = blk / blk_per_e;
    const size_t rem = blk - e * blk_per_e;
    const size_t t = rem / static_cast<size_t>(nb);
    const size_t b = rem - t * static_cast<size_t>(nb);
    uint32_t slm[16 * 65] = {};
    for (int lane = 0; lane < 16; ++lane) {
      const size_t row = t * 16u + static_cast<size_t>(lane);
      const size_t src_base = ((e * out_dim_sz + row) * static_cast<size_t>(nb) + b) * static_cast<size_t>(n_u16);
      for (int w = 0; w < n_u16; ++w) {
        const size_t idx = src_base + static_cast<size_t>(w);
        if (idx >= src_len) throw std::out_of_range("IQ repack overread detected!");
        slm[lane * 65 + w] = src[idx];
      }
    }
    const size_t dst_base =
        ((e * static_cast<size_t>(n_tiles) + t) * static_cast<size_t>(nb) + b) * static_cast<size_t>(n_u16) * 16u;
    for (int w = 0; w < n_u16; ++w) {
      // Every output store starts on a 32-byte aligned address (multiple of 16 uint16)
      if (((dst_base + static_cast<size_t>(w) * 16u) % 16u) != 0u) {
        throw std::runtime_error("IQ output store not 32B-aligned!");
      }
      for (int r = 0; r < 16; ++r) {
        dst[dst_base + static_cast<size_t>(w) * 16u + static_cast<size_t>(r)] =
            static_cast<uint16_t>(slm[r * 65 + w]);
      }
    }
  }
}

void test_slab_layouts() {
  expect(rt::align64_bytes(0) == 0 && rt::align64_bytes(1) == 64 &&
             rt::align64_bytes(64) == 64 && rt::align64_bytes(65) == 128,
         "align64_bytes: align64(0)==0 and 64B rounding exact");

  // Hy4.1 16 MiB slab across all 4 formats
  constexpr size_t kHySlab = 16u * 1024u * 1024u;
  const auto hy_i4 = rt::compute_slab_layout(kHySlab, 2359296u, 73728u, 1179648u, 36864u);
  const auto hy_q3 = rt::compute_slab_layout(kHySlab, 2027520u, 0u, 1013760u, 0u);
  const auto hy_q2s = rt::compute_slab_layout(kHySlab, 1511424u, 0u, 755712u, 0u);
  const auto hy_q2xxs = rt::compute_slab_layout(kHySlab, 1216512u, 0u, 608256u, 0u);
  const auto hy_mix = rt::compute_slab_layout(kHySlab, 2359296u, 73728u, 755712u, 0u);  // INT4 GU + IQ2_S DN
  expect(hy_i4.g_cap == 4 && hy_q3.g_cap == 5 && hy_q2s.g_cap == 7 && hy_q2xxs.g_cap == 9 && hy_mix.g_cap == 5,
         "Hy4.1 16 MiB slab G_layer exact: INT4=4, IQ3_S=5, IQ2_S=7, IQ2_XXS=9, mixed=5");
  expect((hy_i4.gu_b_off % 64u) == 0u && (hy_i4.dn_a_off % 64u) == 0u && (hy_i4.dn_b_off % 64u) == 0u &&
             hy_q2xxs.gu_b_off == hy_q2xxs.dn_a_off && hy_q2xxs.total_bytes <= kHySlab,
         "Hy4.1 slab offsets 64B-aligned with zero wasted pad on empty gu_b/dn_b");

  // Ling-3.3 24 MiB slab across all 5 formats
  constexpr size_t kL33Slab = 24u * 1024u * 1024u;
  const auto l_i4 = rt::compute_slab_layout(kL33Slab, 5242880u, 163840u, 2621440u, 81920u);
  const auto l_q3 = rt::compute_slab_layout(kL33Slab, 4505600u, 0u, 2252800u, 0u);
  const auto l_q2s = rt::compute_slab_layout(kL33Slab, 3358720u, 0u, 1679360u, 0u);
  const auto l_q2xs = rt::compute_slab_layout(kL33Slab, 3031040u, 0u, 1515520u, 0u);
  const auto l_q2xxs = rt::compute_slab_layout(kL33Slab, 2703360u, 0u, 1351680u, 0u);
  expect(l_i4.g_cap == 3 && l_q3.g_cap == 3 && l_q2s.g_cap == 4 && l_q2xs.g_cap == 5 && l_q2xxs.g_cap == 6,
         "Ling-3.3 24 MiB slab G_layer exact: INT4=3, IQ3_S=3, IQ2_S=4, IQ2_XS=5, IQ2_XXS=6");

  bool threw = false;
  try {
    (void)rt::compute_slab_layout(1024u * 1024u, 2359296u, 73728u, 1179648u, 36864u);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  expect(threw, "compute_slab_layout rejects slab smaller than 1 cold expert");
}

void test_coalesced_planner() {
  constexpr size_t kHySlab = 16u * 1024u * 1024u;
  const auto lay_iq = rt::compute_slab_layout(kHySlab, 1216512u, 0u, 608256u, 0u);  // G=9
  uint8_t *base_host_gu = reinterpret_cast<uint8_t *>(0x100000000ull);
  uint8_t *base_host_dn = reinterpret_cast<uint8_t *>(0x200000000ull);
  uint8_t *slab0 = reinterpret_cast<uint8_t *>(0x300000000ull);
  uint8_t *slab1 = reinterpret_cast<uint8_t *>(0x400000000ull);
  rt::ColdExpertHostBases hb{base_host_gu, nullptr, base_host_dn, nullptr};

  std::vector<rt::ColdExpertGroup> groups;
  std::vector<int32_t> ces;
  std::vector<rt::BcsCopySpan> spans;

  // 1. Dense 100% active: 217 cold experts (1x B70 IQ2_XXS @ M=1024, 32 tok/expert -> 4 M=8 jobs/expert)
  std::vector<int32_t> cnt_dense(217, 32);
  rt::plan_cold_expert_groups(cnt_dense.data(), 217, lay_iq, hb, slab0, slab1, 8, 256, groups, ces, spans);
  bool ping_pong_ok = (groups.size() == 25u && ces.size() == 217u && spans.size() == 50u);
  for (size_t k = 0; k < groups.size() && ping_pong_ok; ++k) {
    const auto &g = groups[k];
    const uint8_t *want_slab = ((k & 1u) != 0u) ? slab1 : slab0;
    const auto &sp_gu = spans[static_cast<size_t>(g.span_begin)];
    const auto &sp_dn = spans[static_cast<size_t>(g.span_begin + 1)];
    if (g.n_spans != 2 || sp_gu.dst_dev != want_slab + lay_iq.gu_a_off ||
        sp_dn.dst_dev != want_slab + lay_iq.dn_a_off ||
        sp_gu.bytes != static_cast<size_t>(g.n_exp) * lay_iq.gu_a_e ||
        sp_dn.bytes != static_cast<size_t>(g.n_exp) * lay_iq.dn_a_e) {
      ping_pong_ok = false;
    }
  }
  expect(ping_pong_ok,
         "dense 217-expert IQ2_XXS plan: 25 groups, 2 coalesced DMA spans/group, exact stage[0]/stage[1] ping-pong");

  // 2. Sparse active: {0, 5, 6, 7, 12} -> 1 group of 5 experts, 3 coalesced runs per tensor (6 spans total)
  std::vector<int32_t> cnt_sparse(20, 0);
  cnt_sparse[0] = 4;
  cnt_sparse[5] = 8;
  cnt_sparse[6] = 12;
  cnt_sparse[7] = 1;
  cnt_sparse[12] = 9;
  rt::plan_cold_expert_groups(cnt_sparse.data(), 20, lay_iq, hb, slab0, slab1, 8, 256, groups, ces, spans);
  bool sparse_ok = (groups.size() == 1u && groups[0].n_exp == 5 && groups[0].n_spans == 6 &&
                    groups[0].n_jobs == (1 + 1 + 2 + 1 + 2));
  if (sparse_ok) {
    // GU spans: [0..1) -> slot 0; [5..8) -> slot 1..3; [12..13) -> slot 4
    sparse_ok = sparse_ok &&
                spans[0].src_host == base_host_gu + 0 * lay_iq.gu_a_e &&
                spans[0].dst_dev == slab0 + lay_iq.gu_a_off + 0 * lay_iq.gu_a_e &&
                spans[0].bytes == 1 * lay_iq.gu_a_e &&
                spans[1].src_host == base_host_gu + 5 * lay_iq.gu_a_e &&
                spans[1].dst_dev == slab0 + lay_iq.gu_a_off + 1 * lay_iq.gu_a_e &&
                spans[1].bytes == 3 * lay_iq.gu_a_e &&
                spans[2].src_host == base_host_gu + 12 * lay_iq.gu_a_e &&
                spans[2].dst_dev == slab0 + lay_iq.gu_a_off + 4 * lay_iq.gu_a_e &&
                spans[2].bytes == 1 * lay_iq.gu_a_e;
  }
  expect(sparse_ok, "sparse {0,5,6,7,12} coalesces to exact 3 spans/tensor with exact group-local slots 0, 1..3, 4");

  // 3. Empty active -> 0 groups, 0 spans
  std::vector<int32_t> cnt_zero(16, 0);
  rt::plan_cold_expert_groups(cnt_zero.data(), 16, lay_iq, hb, slab0, slab1, 8, 256, groups, ces, spans);
  expect(groups.empty() && ces.empty() && spans.empty(), "zero active cold experts produces 0 groups / 0 spans");

  // 4. M=2048 prefill-chunk skewed routing & single-expert >256-job wave isolation (DeepSeek N4!)
  std::vector<int32_t> cnt_skew = {1000, 1000, 2048, 3000, 16};  // M=8 jobs: 125, 125, 256, 375, 2
  rt::plan_cold_expert_groups(cnt_skew.data(), 5, lay_iq, hb, slab0, slab1, 8, 256, groups, ces, spans);
  // Expect: group0={0,1} (250 jobs <= 256), group1={2} (256 jobs isolated), group2={3} (375 jobs isolated), group3={4} (2 jobs)
  expect(groups.size() == 4u &&
             groups[0].n_exp == 2 && groups[0].n_jobs == 250 &&
             groups[1].n_exp == 1 && groups[1].n_jobs == 256 &&
             groups[2].n_exp == 1 && groups[2].n_jobs == 375 &&
             groups[3].n_exp == 1 && groups[3].n_jobs == 2,
         "M=2048 job-cap splitting & >256-job single-expert isolation (never merges spans across waves)");

  // 5. Determinism check across repeated calls
  std::vector<rt::ColdExpertGroup> g2;
  std::vector<int32_t> c2;
  std::vector<rt::BcsCopySpan> s2;
  rt::plan_cold_expert_groups(cnt_skew.data(), 5, lay_iq, hb, slab0, slab1, 8, 256, g2, c2, s2);
  bool det_ok = (g2.size() == groups.size() && c2 == ces && s2.size() == spans.size());
  for (size_t i = 0; i < s2.size() && det_ok; ++i) {
    det_ok = det_ok && s2[i].dst_dev == spans[i].dst_dev && s2[i].src_host == spans[i].src_host && s2[i].bytes == spans[i].bytes;
  }
  expect(det_ok, "plan_cold_expert_groups is 100% deterministic across calls");
}

void test_repack_and_hadamard_parity() {
  std::mt19937 rng(20261225u);

  // 1. Bit-exact INT4-g128 ESIMD repack parity across multiple shapes
  for (int n_exp : {1, 2, 4}) {
    for (int out_dim : {32, 64}) {
      for (int cols : {128, 256, 512}) {
        const size_t pk_n = static_cast<size_t>(n_exp) * static_cast<size_t>(out_dim) * static_cast<size_t>(cols / 8);
        const size_t sc_n = static_cast<size_t>(n_exp) * static_cast<size_t>(out_dim) * static_cast<size_t>(cols / 128);
        std::vector<uint32_t> pk_in(pk_n), pk_ref(pk_n), pk_sim(pk_n);
        std::vector<uint16_t> sc_in(sc_n), sc_ref(sc_n), sc_sim(sc_n);
        for (auto &v : pk_in) v = rng();
        for (auto &v : sc_in) v = static_cast<uint16_t>(rng() & 0xffffu);
        ref_repack_int4_soa16(pk_in.data(), sc_in.data(), n_exp, out_dim, cols, pk_ref.data(), sc_ref.data());
        sim_esimd_repack_int4_soa16(pk_in.data(), sc_in.data(), n_exp, out_dim, cols, pk_sim.data(), sc_sim.data());
        expect(pk_ref == pk_sim && sc_ref == sc_sim,
               "INT4 SOA-16 ESIMD repack bit-exact: E=" + std::to_string(n_exp) + " O=" + std::to_string(out_dim) +
                   " K=" + std::to_string(cols));
      }
    }
  }

  // 2. Bit-exact odd-width IQ3_S (55 u16), IQ2_S (41 u16), IQ2_XS (37 u16), IQ2_XXS (33 u16) ESIMD repack parity
  for (int n_u16 : {33, 37, 41, 55}) {
    for (int n_exp : {1, 3}) {
      const int out_dim = 48;
      const int cols = 512;
      const size_t total_u16 = static_cast<size_t>(n_exp) * static_cast<size_t>(out_dim) * static_cast<size_t>(cols / 256) * static_cast<size_t>(n_u16);
      std::vector<uint16_t> src(total_u16), ref(total_u16), sim(total_u16);
      for (auto &v : src) v = static_cast<uint16_t>(rng() & 0xffffu);
      ref_repack_iq_soa16(src.data(), ref.data(), n_exp, out_dim, cols, n_u16);
      sim_esimd_repack_iq_soa16(src.data(), src.size(), sim.data(), n_exp, out_dim, cols, n_u16);
      expect(ref == sim,
             "IQ SOA-16 ESIMD repack bit-exact & 0-overread: n_u16=" + std::to_string(n_u16) +
                 " E=" + std::to_string(n_exp));
    }
  }

  // 3. hadamard_block in {0, 128, 256} invariance across raw -> SOA-16 INT4 repack
  std::normal_distribution<float> nd(0.0f, 0.25f);
  const int O = 32, K = 512;
  std::vector<float> w_orig(static_cast<size_t>(O) * static_cast<size_t>(K));
  std::vector<float> x_orig(static_cast<size_t>(K));
  for (auto &v : w_orig) v = nd(rng);
  for (auto &v : x_orig) v = nd(rng);

  for (int B : {0, 128, 256}) {
    std::vector<float> w_use = w_orig;
    std::vector<float> x_use = x_orig;
    if (B > 0) {
      kernels::hadamard_rotate_weight_f32(w_orig.data(), w_use.data(), O, K, B);
      kernels::hadamard_transform_f32(x_orig.data(), x_use.data(), 1, K, B);
    }
    // Quantize w_use to signed INT4-g128 (u4 stored as q+8, scale BF16)
    const int n_grp = K / 128;
    const int k_u32 = K / 8;
    std::vector<uint32_t> pk_raw(static_cast<size_t>(O) * static_cast<size_t>(k_u32), 0u);
    std::vector<uint16_t> sc_raw(static_cast<size_t>(O) * static_cast<size_t>(n_grp), 0u);
    std::vector<float> y_raw(static_cast<size_t>(O), 0.0f);
    for (int r = 0; r < O; ++r) {
      for (int g = 0; g < n_grp; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::abs(w_use[r * K + g * 128 + i]));
        const float sc = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
        const uint16_t sc_bf = kernels::hadamard_detail::f32_to_bf16_rne(sc);
        sc_raw[r * n_grp + g] = sc_bf;
        const float sc_q = kernels::hadamard_detail::bf16_to_f32(sc_bf);
        for (int w = 0; w < 16; ++w) {
          uint32_t word = 0u;
          for (int b = 0; b < 8; ++b) {
            const float val = w_use[r * K + g * 128 + w * 8 + b];
            const int q = std::clamp(static_cast<int>(std::lround(val / sc_q)), -7, 7);
            word |= (static_cast<uint32_t>(q + 8) & 0xFu) << (4 * b);
            y_raw[r] += x_use[g * 128 + w * 8 + b] * (static_cast<float>(q) * sc_q);
          }
          pk_raw[r * k_u32 + g * 16 + w] = word;
        }
      }
    }
    // Repack raw -> SOA-16 via exact ESIMD kernel math & compute matmul from SOA-16
    std::vector<uint32_t> pk_soa(pk_raw.size());
    std::vector<uint16_t> sc_soa(sc_raw.size());
    sim_esimd_repack_int4_soa16(pk_raw.data(), sc_raw.data(), 1, O, K, pk_soa.data(), sc_soa.data());
    std::vector<float> y_soa(static_cast<size_t>(O), 0.0f);
    for (int r = 0; r < O; ++r) {
      const int t = r / 16, l = r & 15;
      for (int g = 0; g < n_grp; ++g) {
        const float sc_q = kernels::hadamard_detail::bf16_to_f32(sc_soa[(t * n_grp + g) * 16 + l]);
        for (int w = 0; w < 16; ++w) {
          const uint32_t word = pk_soa[((t * n_grp + g) * 16 + w) * 16 + l];
          for (int b = 0; b < 8; ++b) {
            const int q = static_cast<int>((word >> (4 * b)) & 0xFu) - 8;
            y_soa[r] += x_use[g * 128 + w * 8 + b] * (static_cast<float>(q) * sc_q);
          }
        }
      }
    }
    float max_soa_diff = 0.0f;
    for (int r = 0; r < O; ++r) max_soa_diff = std::max(max_soa_diff, std::abs(y_raw[r] - y_soa[r]));
    expect(max_soa_diff == 0.0f,
           "hadamard_block=" + std::to_string(B) + " raw vs ESIMD SOA-16 matmul bit-exact (max_diff=0)");
  }
}

void test_c03_c04_guards() {
  // Default opt-in OFF -> 0 bytes
  const auto b_off = rt::compute_bcs_stream_budget(false, false, 217, 16, 8, 64, true);
  expect(!b_off.enabled && b_off.total_vram_bytes == 0u, "default opt-in OFF allocates 0 B VRAM");

  // C03 iGPU auto-off -> 0 bytes even when opted in!
  const auto b_igpu = rt::compute_bcs_stream_budget(true, true, 217, 16, 8, 64, true);
  expect(!b_igpu.enabled && b_igpu.total_vram_bytes == 0u, "C03 iGPU guard disables BCS streaming (0 B VRAM)");

  // Pure VRAM (cold_ram == 0) -> 0 bytes even when opted in!
  const auto b_pure = rt::compute_bcs_stream_budget(true, false, 0, 16, 8, 64, true);
  expect(!b_pure.enabled && b_pure.total_vram_bytes == 0u, "cold_ram == 0 pure-VRAM tier allocates 0 B VRAM");

  // C04 Hy4.1 16 MiB default (3 slabs = 48 MiB + 512 KiB meta)
  const auto b_hy = rt::compute_bcs_stream_budget(true, false, 217, 16, 8, 64, true);
  expect(b_hy.enabled && b_hy.slab_bytes == 16u * 1024u * 1024u &&
             b_hy.total_vram_bytes == 48u * 1024u * 1024u + 512u * 1024u,
         "C04 Hy4.1 VRAM budget deduction: 3 x 16 MiB + 512 KiB = 48.5 MiB");

  // C04 Ling-3.3 24 MiB default (2 slabs = 48 MiB + 512 KiB meta)
  const auto b_l33 = rt::compute_bcs_stream_budget(true, false, 128, 24, 16, 64, false);
  expect(b_l33.enabled && b_l33.slab_bytes == 24u * 1024u * 1024u &&
             b_l33.total_vram_bytes == 48u * 1024u * 1024u + 512u * 1024u,
         "C04 Ling-3.3 VRAM budget deduction: 2 x 24 MiB + 512 KiB = 48.5 MiB");

  // Hy4.1 32 MiB slab (max_g=32) doubles experts/group & halves BCS barriers across all 4 formats
  constexpr size_t kHySlab32 = 32u * 1024u * 1024u;
  const auto hy32_i4 = rt::compute_slab_layout(kHySlab32, 2359296u, 73728u, 1179648u, 36864u, 32);
  const auto hy32_q3 = rt::compute_slab_layout(kHySlab32, 2027520u, 0u, 1013760u, 0u, 32);
  const auto hy32_q2s = rt::compute_slab_layout(kHySlab32, 1511424u, 0u, 755712u, 0u, 32);
  const auto hy32_q2xxs = rt::compute_slab_layout(kHySlab32, 1216512u, 0u, 608256u, 0u, 32);
  expect(hy32_i4.g_cap == 9 && hy32_q3.g_cap == 11 && hy32_q2s.g_cap == 14 && hy32_q2xxs.g_cap == 18,
         "Hy4.1 32 MiB slab max_g=32 exact: INT4=9, IQ3_S=11, IQ2_S=14, IQ2_XXS=18");
  const auto b_hy32 = rt::compute_bcs_stream_budget(true, false, 210, 32, 8, 64, true);
  expect(b_hy32.enabled && b_hy32.slab_bytes == kHySlab32 &&
             b_hy32.total_vram_bytes == 96u * 1024u * 1024u + 512u * 1024u,
         "C04 Hy4.1 32 MiB VRAM budget deduction: 3 x 32 MiB + 512 KiB = 96.5 MiB");

  // Slab MB clamping
  const auto b_lo = rt::compute_bcs_stream_budget(true, false, 10, 2, 8, 64, true);
  const auto b_hi = rt::compute_bcs_stream_budget(true, false, 10, 256, 16, 64, false);
  expect(b_lo.slab_bytes == 8u * 1024u * 1024u && b_hi.slab_bytes == 64u * 1024u * 1024u,
         "slab_mb clamping exact (2->8 MiB Hy4.1, 256->64 MiB Ling-3.3)");
}

}  // namespace

int main() {
  try {
    test_slab_layouts();
    test_coalesced_planner();
    test_repack_and_hadamard_parity();
    test_c03_c04_guards();
  } catch (const std::exception &ex) {
    std::printf("[FAIL] uncaught exception: %s\n", ex.what());
    ++g_fail;
  }
  std::printf("SUMMARY: %d/%d PASS, %d FAIL\n", g_pass, g_pass + g_fail, g_fail);
  return g_fail == 0 ? 0 : 1;
}
