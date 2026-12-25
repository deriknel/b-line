// SPDX-License-Identifier: Apache-2.0
// Dedicated correctness & speed proof for Hy4.1 IQ1_S (50B) / IQ1_M (56B) + Hadamard B=128 (H128):
//   - Bit-exact GGML IQ1_S & IQ1_M dequant vs ds41::iq_sub_dequant
//   - CPU AVX2 H128/H256 FWHT parity + speedup vs scalar
//   - CPU AVX2 V2 Q8 & FP32 MoE parity + M=1==M=4 bit-exactness for IQ1_S / IQ1_M / Mixed + H128
//   - Live 1x B70 GPU ESIMD proofs (when XEN_HY41_IQ1_GPU=1):
//       * Zero-SLM 1-thread H128 FWHT parity + latency
//       * GPU SOA-16 repack bit-exactness for IQ1_S & IQ1_M
//       * Decode M=1 Compact, M=4, M=8 (H=0 & H=128) for (iq1_s,iq1_s), (iq1_s,iq1_m), (iq1_m,iq2_xxs)
//       * Prefill M=32 s8x8 SLM-LUT XMX (H=0 & H=128) for (iq1_s,iq1_s), (iq1_s,iq1_m), (iq1_m,iq2_xxs) vs iq2_xxs
#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"
#include "xenithium/arch/hy41/hy41_iq_loader.hpp"
#include "xenithium/arch/hy41/hy41_moe_esimd.hpp"
#include "xenithium/kernels/hadamard.hpp"

#include "../src/kernels/ds41/iqk_body.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace xenithium::arch::hy41;
namespace kernels = xenithium::kernels;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char *msg) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "[FAIL] %s\n", msg);
  }
}

uint32_t xorshift32(uint32_t &s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

uint16_t f32_to_bf16_u16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float bf16_u16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na == 0.0 || nb == 0.0) return (na == nb) ? 1.0 : 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

// Fill valid random GGML IQ blocks with finite FP16 superblock scales (exponent in [8..13] -> ~0.008..0.25).
void fill_random_iq_matrix(std::vector<uint8_t> &buf, int rows, int cols, Hy41IqFmt fmt, uint32_t &rng) {
  const size_t blk_b = hy41_iq_block_bytes(fmt);
  const int nb = cols / 256;
  buf.resize(static_cast<size_t>(rows) * static_cast<size_t>(nb) * blk_b);
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < nb; ++b) {
      uint8_t *blk = buf.data() + (static_cast<size_t>(r) * static_cast<size_t>(nb) + static_cast<size_t>(b)) * blk_b;
      for (size_t i = 0; i < blk_b; ++i) blk[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
      // Clean finite fp16 scale in ~[0.01, 0.12]
      const uint16_t exp = static_cast<uint16_t>(9u + (xorshift32(rng) % 4u));
      const uint16_t mant = static_cast<uint16_t>(xorshift32(rng) & 0x3FFu);
      const uint16_t d16 = static_cast<uint16_t>((exp << 10) | mant);
      if (fmt == Hy41IqFmt::iq1m) {
        // Pack d16 into top nibbles of scales[0..3] @ bytes 48..55
        for (int k = 0; k < 4; ++k) {
          uint16_t sc = static_cast<uint16_t>((xorshift32(rng) & 0x0FFFu) | (((d16 >> (4 * k)) & 0xFu) << 12));
          blk[48 + 2 * k + 0] = static_cast<uint8_t>(sc & 0xFFu);
          blk[48 + 2 * k + 1] = static_cast<uint8_t>(sc >> 8);
        }
      } else {
        blk[0] = static_cast<uint8_t>(d16 & 0xFFu);
        blk[1] = static_cast<uint8_t>(d16 >> 8);
      }
    }
  }
}

// Exact FP64-accumulated host oracle with optional hadamard_block > 0!
void host_ref_mixed_hadamard(int R, int H, int I, float swiglu_limit,
                             Hy41MatrixFmt gu_fmt, Hy41MatrixFmt dn_fmt,
                             const std::vector<uint16_t> &lat_in_bf16,
                             const std::vector<Hy41MixedHostJob> &jobs,
                             int hadamard_block, std::vector<float> &out_f32) {
  std::vector<uint16_t> x_eff = lat_in_bf16;
  if (hadamard_block > 0) {
    kernels::hadamard_transform_bf16_host(lat_in_bf16.data(), x_eff.data(), R, H, hadamard_block);
  }
  out_f32.assign(static_cast<size_t>(R) * static_cast<size_t>(H), 0.0f);
  const size_t gu_rb = static_cast<size_t>(H / 256) * hy41_iq_block_bytes(hy41_to_iq_fmt(gu_fmt));
  const size_t dn_rb = static_cast<size_t>(I / 256) * hy41_iq_block_bytes(hy41_to_iq_fmt(dn_fmt));
  std::vector<float> w_row(static_cast<size_t>(std::max(H, I)));
  std::vector<float> act(static_cast<size_t>(I));

  for (const auto &jb : jobs) {
    for (int t = 0; t < jb.n_tok; ++t) {
      const int r = jb.tok_pos[t];
      const float tw = jb.tok_w[t];
      const uint16_t *xr = x_eff.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
      for (int i = 0; i < I; ++i) {
        dequant_hy41_iq_row_host(jb.gu_iq_raw + static_cast<size_t>(i) * gu_rb, w_row.data(), H, hy41_to_iq_fmt(gu_fmt));
        double ga = 0.0;
        for (int c = 0; c < H; ++c) ga += static_cast<double>(bf16_u16_to_f32(xr[c])) * w_row[static_cast<size_t>(c)];
        dequant_hy41_iq_row_host(jb.gu_iq_raw + static_cast<size_t>(i + I) * gu_rb, w_row.data(), H, hy41_to_iq_fmt(gu_fmt));
        double ua = 0.0;
        for (int c = 0; c < H; ++c) ua += static_cast<double>(bf16_u16_to_f32(xr[c])) * w_row[static_cast<size_t>(c)];
        float g = static_cast<float>(ga), u = static_cast<float>(ua);
        if (swiglu_limit > 0.0f) {
          if (g > swiglu_limit) g = swiglu_limit;
          if (u > swiglu_limit) u = swiglu_limit;
          if (u < -swiglu_limit) u = -swiglu_limit;
        }
        const float a = (g / (1.0f + std::exp(-g))) * u;
        act[static_cast<size_t>(i)] = bf16_u16_to_f32(f32_to_bf16_u16(a));
      }
      if (hadamard_block > 0) {
        kernels::hadamard_transform_f32(act.data(), act.data(), 1, I, hadamard_block);
        for (int i = 0; i < I; ++i) act[static_cast<size_t>(i)] = bf16_u16_to_f32(f32_to_bf16_u16(act[static_cast<size_t>(i)]));
      }
      float *yr = out_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
      for (int o = 0; o < H; ++o) {
        dequant_hy41_iq_row_host(jb.dn_iq_raw + static_cast<size_t>(o) * dn_rb, w_row.data(), I, hy41_to_iq_fmt(dn_fmt));
        double acc = 0.0;
        for (int c = 0; c < I; ++c) acc += static_cast<double>(act[static_cast<size_t>(c)]) * w_row[static_cast<size_t>(c)];
        yr[o] += static_cast<float>(acc) * tw;
      }
    }
  }
}

void scalar_wht_ref(float *x, int block_size) {
  for (int h = 1; h < block_size; h <<= 1) {
    for (int i = 0; i < block_size; i += 2 * h) {
      for (int j = 0; j < h; ++j) {
        const float a = x[i + j];
        const float b = x[i + j + h];
        x[i + j] = a + b;
        x[i + j + h] = a - b;
      }
    }
  }
  const float inv = (block_size == 128) ? 0.08838834764831845f : 0.0625f;
  for (int i = 0; i < block_size; ++i) x[i] *= inv;
}

void test_ggml_dequant_bit_exact() {
  uint32_t rng = 0x12345678u;
  constexpr int kCols = 1536;
  constexpr int kRows = 16;
  for (auto [fmt, ds_fmt, name] : std::vector<std::tuple<Hy41IqFmt, int, const char *>>{
           {Hy41IqFmt::iq1s, xenithium::kernels::ds41::kIqS, "IQ1_S"},
           {Hy41IqFmt::iq1m, xenithium::kernels::ds41::kIqM, "IQ1_M"}}) {
    std::vector<uint8_t> raw;
    fill_random_iq_matrix(raw, kRows, kCols, fmt, rng);
    const size_t blk_b = hy41_iq_block_bytes(fmt);
    const size_t rb = static_cast<size_t>(kCols / 256) * blk_b;
    float max_diff = 0.0f;
    std::vector<float> got(kCols), ref(kCols);
    for (int r = 0; r < kRows; ++r) {
      const uint8_t *row = raw.data() + static_cast<size_t>(r) * rb;
      dequant_hy41_iq_row_host(row, got.data(), kCols, fmt);
      for (int b = 0; b < kCols / 256; ++b) {
        for (int ib = 0; ib < 8; ++ib) {
          xenithium::kernels::ds41::iq_sub_dequant(ds_fmt, row + static_cast<size_t>(b) * blk_b, ib,
                                                   ref.data() + b * 256 + ib * 32);
        }
      }
      for (int c = 0; c < kCols; ++c) max_diff = std::max(max_diff, std::fabs(got[c] - ref[c]));
    }
    char msg[128];
    std::snprintf(msg, sizeof(msg), "%s host dequant matches GGML ds41::iq_sub_dequant bit-exact (max_diff=%.2e)", name, max_diff);
    check(max_diff == 0.0f, msg);
  }
  std::printf("[PASS] GGML IQ1_S (50B) & IQ1_M (56B) bit-exact dequant verified\n");
}

void test_cpu_avx2_hadamard() {
  uint32_t rng = 0xABCDEF01u;
  for (int B : {128, 256}) {
    constexpr int kRows = 64, kDim = 1536;
    std::vector<float> src(kRows * kDim), got(kRows * kDim), ref(kRows * kDim);
    for (auto &v : src) v = static_cast<float>(static_cast<int>(xorshift32(rng) % 2001) - 1000) * 0.003f;
    kernels::hadamard_transform_f32(src.data(), got.data(), kRows, kDim, B);
    ref = src;
    for (int r = 0; r < kRows; ++r) {
      for (int b = 0; b < kDim; b += B) scalar_wht_ref(ref.data() + r * kDim + b, B);
    }
    float max_e = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) max_e = std::max(max_e, std::fabs(got[i] - ref[i]));
    double c = cosine_sim(got, ref);
    char msg[128];
    std::snprintf(msg, sizeof(msg), "CPU AVX2 FWHT B=%d parity (cos=%.8f, max_err=%.2e)", B, c, max_e);
    check(c > 0.9999999 && max_e < 1e-5f, msg);
    if (B == 128) {
      // Quick microbench vs scalar
      auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < 20; ++it) kernels::hadamard_transform_f32(src.data(), got.data(), kRows, kDim, 128);
      auto t1 = std::chrono::steady_clock::now();
      for (int it = 0; it < 20; ++it) {
        for (int r = 0; r < kRows; ++r)
          for (int b = 0; b < kDim; b += 128) scalar_wht_ref(ref.data() + r * kDim + b, 128);
      }
      auto t2 = std::chrono::steady_clock::now();
      const double avx_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (20.0 * kRows);
      const double sca_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / (20.0 * kRows);
      std::printf("[BENCH CPU H128] dim=1536: scalar=%.2f us/row vs AVX2=%.2f us/row (%.2fx)\n",
                  sca_us, avx_us, sca_us / std::max(avx_us, 1e-6));
    }
  }
}

void test_cpu_moe_iq1_h128() {
  uint32_t rng = 0x51A7C0DEu;
  constexpr int R = 4, H = 512, I = 512;
  std::vector<uint16_t> lat_in(R * H);
  for (auto &v : lat_in) v = f32_to_bf16_u16(static_cast<float>(static_cast<int>(xorshift32(rng) % 2001) - 1000) * 0.002f);

  Hy41CpuMoePool pool(8);
  const std::vector<std::pair<Hy41MatrixFmt, Hy41MatrixFmt>> pairs = {
      {Hy41MatrixFmt::iq1s, Hy41MatrixFmt::iq1s},
      {Hy41MatrixFmt::iq1s, Hy41MatrixFmt::iq1m},
      {Hy41MatrixFmt::iq1m, Hy41MatrixFmt::iq2xxs},
  };
  const int32_t pos[4] = {0, 1, 2, 3};
  const float wt[4] = {0.35f, 0.25f, 0.20f, 0.20f};

  for (auto [gf, df] : pairs) {
    std::vector<uint8_t> gu_raw, dn_raw;
    fill_random_iq_matrix(gu_raw, 2 * I, H, hy41_to_iq_fmt(gf), rng);
    fill_random_iq_matrix(dn_raw, H, I, hy41_to_iq_fmt(df), rng);
    Hy41MixedHostJob hj{};
    hj.gu_iq_raw = gu_raw.data();
    hj.dn_iq_raw = dn_raw.data();
    hj.tok_pos = pos;
    hj.tok_w = wt;
    hj.n_tok = 4;

    Hy41CpuExpertJob cj{};
    cj.gu_iq_raw = gu_raw.data();
    cj.dn_iq_raw = dn_raw.data();
    cj.gu_fmt = static_cast<uint8_t>(gf);
    cj.dn_fmt = static_cast<uint8_t>(df);
    cj.tok_pos = pos;
    cj.tok_w = wt;
    cj.n_tok = 4;

    for (int hb : {0, 128}) {
      std::vector<float> ref;
      host_ref_mixed_hadamard(R, H, I, 10.0f, gf, df, lat_in, {hj}, hb, ref);
      for (int q8_mode : {0, 1, 2}) {
        char mb[4];
        std::snprintf(mb, sizeof(mb), "%d", q8_mode);
        setenv("XEN_HY41_CPU_IQ_Q8", mb, 1);
        std::vector<float> got(R * H, 0.0f);
        pool.execute(R, H, I, 10.0f, lat_in.data(), &cj, 1, got.data(), true, hb);
        const double c = cosine_sim(got, ref);
        const double thr = (q8_mode == 0) ? 0.99999 : 0.9990;
        char msg[160];
        std::snprintf(msg, sizeof(msg), "CPU (%s/%s, H=%d, Q8=%d) cos=%.6f",
                      hy41_matrix_fmt_name(gf), hy41_matrix_fmt_name(df), hb, q8_mode, c);
        check(c >= thr, msg);

        // Verify M=1 == M=4 bit-exact!
        std::vector<float> got1(R * H, 0.0f);
        for (int ti = 0; ti < 4; ++ti) {
          Hy41CpuExpertJob c1 = cj;
          c1.tok_pos = &pos[ti];
          c1.tok_w = &wt[ti];
          c1.n_tok = 1;
          pool.execute(R, H, I, 10.0f, lat_in.data(), &c1, 1, got1.data(), false, hb);
        }
        float d14 = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) d14 = std::max(d14, std::fabs(got[i] - got1[i]));
        std::snprintf(msg, sizeof(msg), "CPU (%s/%s, H=%d, Q8=%d) M=1==M=4 bit-exact (diff=%.2e)",
                      hy41_matrix_fmt_name(gf), hy41_matrix_fmt_name(df), hb, q8_mode, d14);
        check(d14 == 0.0f, msg);
      }
      unsetenv("XEN_HY41_CPU_IQ_Q8");
    }
  }
  std::printf("[PASS] CPU AVX2 V2 IQ1_S / IQ1_M / Mixed + H128 parity & M=1==M=4 bit-exact verified\n");
}

void maybe_run_gpu_iq1_h128_proof() {
  const char *en = std::getenv("XEN_HY41_IQ1_GPU");
  if (!en || std::atoi(en) == 0) {
    std::printf("[SKIP] Live GPU IQ1_S/IQ1_M + H128 proof (set XEN_HY41_IQ1_GPU=1)\n");
    return;
  }
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  std::printf("[GPU] Running IQ1_S / IQ1_M + H128 ESIMD Proof on: %s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str());

  Hy41IqTablesDev tables = upload_hy41_iq_tables(q);
  uint32_t rng = 0x77771234u;
  constexpr int H = 1536, I = 1536;

  // 1. GPU Zero-SLM 1-thread H128 FWHT parity + microbench
  {
    constexpr int R_h = 512;
    std::vector<uint16_t> h_in(R_h * H), h_ref(R_h * H), h_got(R_h * H);
    for (auto &v : h_in) v = f32_to_bf16_u16(static_cast<float>(static_cast<int>(xorshift32(rng) % 2001) - 1000) * 0.002f);
    kernels::hadamard_transform_bf16_host(h_in.data(), h_ref.data(), R_h, H, 128);
    bf16 *d_x = sycl::malloc_device<bf16>(R_h * H, q);
    q.memcpy(d_x, h_in.data(), R_h * H * 2u).wait();
    kernels::hadamard_transform_bf16(q, d_x, d_x, R_h, H, 128).wait();
    q.memcpy(h_got.data(), d_x, R_h * H * 2u).wait();
    std::vector<float> fg(R_h * H), fr(R_h * H);
    for (size_t i = 0; i < fg.size(); ++i) { fg[i] = bf16_u16_to_f32(h_got[i]); fr[i] = bf16_u16_to_f32(h_ref[i]); }
    const double c = cosine_sim(fg, fr);
    check(c > 0.999999, "GPU Zero-SLM H128 FWHT parity cos > 0.999999");

    // Microbench decode (12 rows) and prefill (512 rows)
    for (int rows_b : {12, 512}) {
      for (int w = 0; w < 5; ++w) kernels::hadamard_transform_bf16(q, d_x, d_x, rows_b, H, 128);
      q.wait();
      auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < 50; ++it) kernels::hadamard_transform_bf16(q, d_x, d_x, rows_b, H, 128);
      q.wait();
      auto t1 = std::chrono::steady_clock::now();
      const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 50.0;
      std::printf("[BENCH GPU Zero-SLM H128] rows=%d dim=%d: %.2f us (%.1f GB/s)\n",
                  rows_b, H, us, (2.0 * rows_b * H * 2.0) / (us * 1e3));
    }
    sycl::free(d_x, q);
  }

  // 2. GPU SOA-16 repack bit-exactness for IQ1_S & IQ1_M
  for (auto [fmt, name] : std::vector<std::pair<Hy41IqFmt, const char *>>{
           {Hy41IqFmt::iq1s, "IQ1_S"}, {Hy41IqFmt::iq1m, "IQ1_M"}}) {
    std::vector<uint8_t> raw;
    fill_random_iq_matrix(raw, 2 * I, H, fmt, rng);
    std::vector<uint8_t> h_soa(raw.size()), g_soa(raw.size());
    repack_hy41_iq_soa16(raw.data(), h_soa.data(), 1, 2 * I, H, fmt);
    uint16_t *d_raw = sycl::malloc_device<uint16_t>(raw.size() / 2, q);
    uint16_t *d_soa = sycl::malloc_device<uint16_t>(raw.size() / 2, q);
    q.memcpy(d_raw, raw.data(), raw.size()).wait();
    k_hy41_repack_iq_raw_to_soa16_esimd(q, 1, 2 * I, H, fmt, d_raw, d_soa).wait();
    q.memcpy(g_soa.data(), d_soa, raw.size()).wait();
    char msg[128];
    std::snprintf(msg, sizeof(msg), "GPU SOA-16 repack bit-exact for %s", name);
    check(h_soa == g_soa, msg);
    sycl::free(d_raw, q);
    sycl::free(d_soa, q);
  }

  // 3. GPU Decode (M=1 Compact, M=4, M=8) & Prefill (M=32 s8x8 SLM-LUT) parity + speed on exact Hy4.1 1536x1536 geometry!
  const std::vector<std::tuple<Hy41MatrixFmt, Hy41MatrixFmt, const char *>> pairs = {
      {Hy41MatrixFmt::iq1s, Hy41MatrixFmt::iq1s, "IQ1_S/IQ1_S"},
      {Hy41MatrixFmt::iq1s, Hy41MatrixFmt::iq1m, "IQ1_S/IQ1_M"},
      {Hy41MatrixFmt::iq1m, Hy41MatrixFmt::iq2xxs, "IQ1_M/IQ2_XXS"},
      {Hy41MatrixFmt::iq2xxs, Hy41MatrixFmt::iq2xxs, "IQ2_XXS/IQ2_XXS"},
  };

  constexpr int kExpDecode = 12;  // exact Hy4.1 top-12 active experts per token!
  for (auto [gf, df, pname] : pairs) {
    // Allocate 12 distinct experts (exact 1-layer decode working set!)
    const size_t gu_e_b = hy41_matrix_expert_bytes(2 * I, H, gf);
    const size_t dn_e_b = hy41_matrix_expert_bytes(H, I, df);
    std::vector<uint8_t> gu_raw(kExpDecode * gu_e_b), dn_raw(kExpDecode * dn_e_b);
    std::vector<uint8_t> gu_soa(kExpDecode * gu_e_b), dn_soa(kExpDecode * dn_e_b);
    for (int e = 0; e < kExpDecode; ++e) {
      std::vector<uint8_t> g1, d1;
      fill_random_iq_matrix(g1, 2 * I, H, hy41_to_iq_fmt(gf), rng);
      fill_random_iq_matrix(d1, H, I, hy41_to_iq_fmt(df), rng);
      std::memcpy(gu_raw.data() + e * gu_e_b, g1.data(), gu_e_b);
      std::memcpy(dn_raw.data() + e * dn_e_b, d1.data(), dn_e_b);
    }
    repack_hy41_iq_soa16(gu_raw.data(), gu_soa.data(), kExpDecode, 2 * I, H, hy41_to_iq_fmt(gf));
    repack_hy41_iq_soa16(dn_raw.data(), dn_soa.data(), kExpDecode, H, I, hy41_to_iq_fmt(df));

    uint16_t *d_gu = sycl::malloc_device<uint16_t>(gu_soa.size() / 2, q);
    uint16_t *d_dn = sycl::malloc_device<uint16_t>(dn_soa.size() / 2, q);
    q.memcpy(d_gu, gu_soa.data(), gu_soa.size());
    q.memcpy(d_dn, dn_soa.data(), dn_soa.size());
    q.wait();

    // --- 3A. Decode M=1 Compact (fused1, max_jobs=12) and M=4 (max_jobs=12), BOTH H=0 & H=128! ---
    for (int M_dec : {1, 4}) {
      std::vector<uint16_t> h_lat(M_dec * H);
      for (auto &v : h_lat) v = f32_to_bf16_u16(static_cast<float>(static_cast<int>(xorshift32(rng) % 2001) - 1000) * 0.002f);
      bf16 *d_lat = sycl::malloc_device<bf16>(M_dec * H, q);
      bf16 *d_rot = sycl::malloc_device<bf16>(M_dec * H, q);
      bf16 *d_act = sycl::malloc_device<bf16>(kExpDecode * 8 * I, q);
      float *d_part = sycl::malloc_device<float>(kExpDecode * 8 * H, q);
      bf16 *d_out = sycl::malloc_device<bf16>(M_dec * H, q);
      Hy41IqBatchedJob *d_jobs = sycl::malloc_device<Hy41IqBatchedJob>(kExpDecode, q);
      int32_t *d_nj = sycl::malloc_device<int32_t>(1, q);

      std::vector<Hy41IqBatchedJob> h_jobs(kExpDecode);
      std::vector<Hy41MixedHostJob> ref_jobs(kExpDecode);
      static const int32_t pos4[4] = {0, 1, 2, 3};
      static const float wt4[4] = {0.10f, 0.08f, 0.09f, 0.07f};
      for (int e = 0; e < kExpDecode; ++e) {
        h_jobs[e].gu_soa16 = d_gu + static_cast<size_t>(e) * (gu_e_b / 2u);
        h_jobs[e].dn_soa16 = d_dn + static_cast<size_t>(e) * (dn_e_b / 2u);
        h_jobs[e].n_tok = M_dec;
        for (int t = 0; t < M_dec; ++t) { h_jobs[e].tok_pos[t] = pos4[t]; h_jobs[e].tok_w[t] = wt4[t]; }
        ref_jobs[e].gu_iq_raw = gu_raw.data() + static_cast<size_t>(e) * gu_e_b;
        ref_jobs[e].dn_iq_raw = dn_raw.data() + static_cast<size_t>(e) * dn_e_b;
        ref_jobs[e].tok_pos = pos4;
        ref_jobs[e].tok_w = wt4;
        ref_jobs[e].n_tok = M_dec;
      }
      const int32_t nj_val = kExpDecode;
      q.memcpy(d_lat, h_lat.data(), M_dec * H * 2u);
      q.memcpy(d_jobs, h_jobs.data(), kExpDecode * sizeof(Hy41IqBatchedJob));
      q.memcpy(d_nj, &nj_val, sizeof(int32_t));
      q.wait();

      for (int hb : {0, 128}) {
        const bf16 *in_ptr = d_lat;
        if (hb > 0) {
          kernels::hadamard_transform_bf16(q, d_lat, d_rot, M_dec, H, hb);
          in_ptr = d_rot;
        }
        k_hy41_moe_mixed_batched_esimd_bf16(q, M_dec, kExpDecode, d_nj, H, I, gf, df, &tables,
                                            in_ptr, nullptr, d_jobs, 10.0f, d_act, d_part, d_out,
                                            M_dec, true, 0, hb);
        q.wait();

        std::vector<uint16_t> h_out_u16(M_dec * H);
        q.memcpy(h_out_u16.data(), d_out, M_dec * H * 2u).wait();
        std::vector<float> got(M_dec * H), ref;
        for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_u16_to_f32(h_out_u16[i]);
        host_ref_mixed_hadamard(M_dec, H, I, 10.0f, gf, df, h_lat, ref_jobs, hb, ref);
        const double c = cosine_sim(got, ref);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "GPU Decode M=%d (%s, H=%d) cos=%.6f", M_dec, pname, hb, c);
        check(c >= 0.99995, msg);

        // Microbench 12-expert decode layer (30 iters)
        for (int w = 0; w < 5; ++w) {
          if (hb > 0) kernels::hadamard_transform_bf16(q, d_lat, d_rot, M_dec, H, hb);
          k_hy41_moe_mixed_batched_esimd_bf16(q, M_dec, kExpDecode, d_nj, H, I, gf, df, &tables,
                                              in_ptr, nullptr, d_jobs, 10.0f, d_act, d_part, d_out,
                                              M_dec, true, 0, hb);
        }
        q.wait();
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 40; ++it) {
          if (hb > 0) kernels::hadamard_transform_bf16(q, d_lat, d_rot, M_dec, H, hb);
          k_hy41_moe_mixed_batched_esimd_bf16(q, M_dec, kExpDecode, d_nj, H, I, gf, df, &tables,
                                              in_ptr, nullptr, d_jobs, 10.0f, d_act, d_part, d_out,
                                              M_dec, true, 0, hb);
        }
        q.wait();
        auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 40.0;
        const double bytes = static_cast<double>(kExpDecode) * static_cast<double>(gu_e_b + dn_e_b);
        std::printf("[BENCH GPU DECODE M=%d] %-16s H=%-3d: %6.1f us/layer (%5.1f GB/s, 41L=%.2f ms) cos=%.6f\n",
                    M_dec, pname, hb, us, bytes / (us * 1e3), us * 41.0 / 1000.0, c);
      }

      sycl::free(d_lat, q); sycl::free(d_rot, q); sycl::free(d_act, q);
      sycl::free(d_part, q); sycl::free(d_out, q); sycl::free(d_jobs, q); sycl::free(d_nj, q);
    }

    // --- 3B. Prefill M=32 s8x8 SLM-LUT XMX (32 tokens across 12 jobs -> exact parity; 96 jobs -> throughput bench!) ---
    {
      constexpr int R_pf = 32;
      std::vector<uint16_t> h_lat(R_pf * H);
      for (auto &v : h_lat) v = f32_to_bf16_u16(static_cast<float>(static_cast<int>(xorshift32(rng) % 2001) - 1000) * 0.002f);
      bf16 *d_lat = sycl::malloc_device<bf16>(R_pf * H, q);
      bf16 *d_rot = sycl::malloc_device<bf16>(R_pf * H, q);
      constexpr int kJobsBench = 96;  // 96 jobs x 32 tok = 3072 routed expert-tokens (256 prompt tokens x 12 experts!)
      bf16 *d_act = sycl::malloc_device<bf16>(kJobsBench * 32 * I, q);
      float *d_part = sycl::malloc_device<float>(kJobsBench * 32 * H, q);
      bf16 *d_out = sycl::malloc_device<bf16>(R_pf * H, q);
      Hy41IqPrefill32Job *d_jobs = sycl::malloc_device<Hy41IqPrefill32Job>(kJobsBench, q);

      std::vector<Hy41IqPrefill32Job> h_jobs(kJobsBench);
      std::vector<Hy41MixedHostJob> ref_jobs(4);
      int32_t pos32[32];
      float wt32[32];
      for (int t = 0; t < 32; ++t) { pos32[t] = t; wt32[t] = 0.08f + 0.002f * static_cast<float>(t & 7); }
      for (int j = 0; j < kJobsBench; ++j) {
        const int e = j % kExpDecode;
        h_jobs[j].gu_soa16 = d_gu + static_cast<size_t>(e) * (gu_e_b / 2u);
        h_jobs[j].dn_soa16 = d_dn + static_cast<size_t>(e) * (dn_e_b / 2u);
        h_jobs[j].n_tok = 32;
        for (int t = 0; t < 32; ++t) { h_jobs[j].tok_pos[t] = pos32[t]; h_jobs[j].tok_w[t] = wt32[t]; }
        if (j < 4) {
          ref_jobs[j].gu_iq_raw = gu_raw.data() + static_cast<size_t>(e) * gu_e_b;
          ref_jobs[j].dn_iq_raw = dn_raw.data() + static_cast<size_t>(e) * dn_e_b;
          ref_jobs[j].tok_pos = pos32;
          ref_jobs[j].tok_w = wt32;
          ref_jobs[j].n_tok = 32;
        }
      }
      q.memcpy(d_lat, h_lat.data(), R_pf * H * 2u);
      q.memcpy(d_jobs, h_jobs.data(), kJobsBench * sizeof(Hy41IqPrefill32Job));
      q.wait();

      for (int hb : {0, 128}) {
        const bf16 *in_ptr = d_lat;
        if (hb > 0) {
          kernels::hadamard_transform_bf16(q, d_lat, d_rot, R_pf, H, hb);
          in_ptr = d_rot;
        }
        // Parity on 4 jobs x 32 tokens
        k_hy41_moe_mixed_prefill32_xmx(q, R_pf, 4, H, I, gf, df, &tables, in_ptr, nullptr, d_jobs,
                                       10.0f, d_act, d_part, nullptr, false, d_out, 0, hb);
        q.wait();
        std::vector<uint16_t> h_out_u16(R_pf * H);
        q.memcpy(h_out_u16.data(), d_out, R_pf * H * 2u).wait();
        std::vector<float> got(R_pf * H), ref;
        for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_u16_to_f32(h_out_u16[i]);
        host_ref_mixed_hadamard(R_pf, H, I, 10.0f, gf, df, h_lat, ref_jobs, hb, ref);
        const double c = cosine_sim(got, ref);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "GPU Pf32 s8x8 (%s, H=%d) cos=%.6f", pname, hb, c);
        check(c >= 0.9990, msg);

        // Throughput bench on 96 jobs x 32 tokens = 3072 routed expert-tokens (256 prompt tokens x 12 experts)
        for (int w = 0; w < 3; ++w) {
          k_hy41_moe_mixed_prefill32_xmx(q, R_pf, kJobsBench, H, I, gf, df, &tables, in_ptr, nullptr, d_jobs,
                                         10.0f, d_act, d_part, nullptr, false, d_out, 0, hb);
        }
        q.wait();
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 15; ++it) {
          k_hy41_moe_mixed_prefill32_xmx(q, R_pf, kJobsBench, H, I, gf, df, &tables, in_ptr, nullptr, d_jobs,
                                         10.0f, d_act, d_part, nullptr, false, d_out, 0, hb);
        }
        q.wait();
        auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 15.0;
        // Total FLOPs = 96 jobs * 32 tok * 3 matmuls * 2 * 1536 * 1536
        const double flops = static_cast<double>(kJobsBench) * 32.0 * 3.0 * 2.0 * H * I;
        const double tflops = flops / (ms * 1e9);
        const double eq_tok_s = (256.0 / (ms * 41.0 / 1000.0));  // MoE-only 41-layer prefill ceiling
        std::printf("[BENCH GPU PF32 s8x8] %-16s H=%-3d: %6.2f ms/layer (%5.1f TFLOPS, 41L MoE-roof=%6.0f tok/s) cos=%.6f\n",
                    pname, hb, ms, tflops, eq_tok_s, c);
      }
      sycl::free(d_lat, q); sycl::free(d_rot, q); sycl::free(d_act, q);
      sycl::free(d_part, q); sycl::free(d_out, q); sycl::free(d_jobs, q);
    }

    sycl::free(d_gu, q);
    sycl::free(d_dn, q);
  }

  free_hy41_iq_tables(q, tables);
}

}  // namespace

int main() {
  test_ggml_dequant_bit_exact();
  test_cpu_avx2_hadamard();
  test_cpu_moe_iq1_h128();
  maybe_run_gpu_iq1_h128_proof();
  std::printf("hy41_iq1_h128: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
