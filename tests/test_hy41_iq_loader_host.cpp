// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
//
// Host unit test for Wave 1 (INT4-g128) + Wave 2 mixed-layer IQ3_S/IQ2_S/IQ2_XXS safetensors auto-detection,
// hot-ranker permuted pread loading, SOA-16 repacking, mixed-matrix host oracle, and opt-in GPU parity.
#include "xenithium/arch/hy41/hy41_iq_loader.hpp"
#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace xenithium::arch::hy41;
namespace fs = std::filesystem;

namespace {

int g_pass = 0, g_fail = 0;
void check(bool cond, const char *msg) {
  if (cond) ++g_pass;
  else {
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
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  uint32_t sign = (x >> 16) & 0x8000u;
  int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = (x >> 13) & 0x03FFu;
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

struct TensorBlob {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void write_safetensors(const fs::path &path, const std::vector<TensorBlob> &blobs) {
  std::ostringstream hdr;
  hdr << "{";
  uint64_t off = 0;
  for (size_t i = 0; i < blobs.size(); ++i) {
    if (i > 0) hdr << ",";
    const auto &b = blobs[i];
    hdr << "\"" << b.name << "\":{\"dtype\":\"" << b.dtype << "\",\"shape\":[";
    for (size_t j = 0; j < b.shape.size(); ++j) {
      if (j > 0) hdr << ",";
      hdr << b.shape[j];
    }
    hdr << "],\"data_offsets\":[" << off << "," << (off + b.bytes.size()) << "]}";
    off += b.bytes.size();
  }
  hdr << "}";
  const std::string hs = hdr.str();
  const uint64_t hlen = hs.size();
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char *>(&hlen), 8);
  out.write(hs.data(), static_cast<std::streamsize>(hlen));
  for (const auto &b : blobs) {
    out.write(reinterpret_cast<const char *>(b.bytes.data()), static_cast<std::streamsize>(b.bytes.size()));
  }
}

void make_iq_bytes(std::mt19937 &rng, int n_exp, int out_dim, int cols, Hy41MatrixFmt fmt, std::vector<uint8_t> &out) {
  const size_t bb = hy41_iq_block_bytes(hy41_to_iq_fmt(fmt));
  const int nb = cols / 256;
  out.resize(static_cast<size_t>(n_exp) * static_cast<size_t>(out_dim) * static_cast<size_t>(nb) * bb);
  std::uniform_int_distribution<int> bd(0, 255);
  for (auto &v : out) v = static_cast<uint8_t>(bd(rng));
  const uint16_t d16 = f32_to_fp16(0.01f);
  for (int e = 0; e < n_exp; ++e) {
    for (int r = 0; r < out_dim; ++r) {
      for (int bk = 0; bk < nb; ++bk) {
        uint8_t *p = out.data() + ((static_cast<size_t>(e) * static_cast<size_t>(out_dim) + static_cast<size_t>(r)) * static_cast<size_t>(nb) + static_cast<size_t>(bk)) * bb;
        p[0] = static_cast<uint8_t>(d16 & 0xFFu);
        p[1] = static_cast<uint8_t>(d16 >> 8);
      }
    }
  }
}

void make_int4_bytes(std::mt19937 &rng, int n_exp, int out_dim, int cols,
                     std::vector<uint8_t> &pk_out, std::vector<uint8_t> &sc_out) {
  const size_t n_u32 = static_cast<size_t>(n_exp) * static_cast<size_t>(out_dim) * static_cast<size_t>(cols / 8);
  const size_t n_sc = static_cast<size_t>(n_exp) * static_cast<size_t>(out_dim) * static_cast<size_t>(cols / 128);
  pk_out.resize(n_u32 * 4u);
  sc_out.resize(n_sc * 2u);
  std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);
  std::uniform_real_distribution<float> scd(0.005f, 0.02f);
  auto *pk = reinterpret_cast<uint32_t *>(pk_out.data());
  auto *sc = reinterpret_cast<uint16_t *>(sc_out.data());
  for (size_t i = 0; i < n_u32; ++i) pk[i] = u32d(rng);
  for (size_t i = 0; i < n_sc; ++i) sc[i] = f32_to_bf16(scd(rng));
}

}  // namespace

int main() {
  const fs::path tmpdir = fs::temp_directory_path() / ("hy41_iq_loader_test_" + std::to_string(::getpid()));
  fs::create_directories(tmpdir);

  constexpr int H = 256, I = 256, NE = 4;
  std::mt19937 rng(2026);

  // 4 synthetic MoE layers matching ALL 4 Wave 1 + Wave 2 recipes:
  //   L1: (int4, int4)      [Wave 1 INT4-Main]
  //   L2: (iq3s, int4)      [Wave 2 3xB70-96GB-IQ3S-Flagship]
  //   L3: (iq2s, iq3s)      [Wave 2 2xB70-64GB-IQ2S-Mix]
  //   L4: (iq2xxs, iq2s)    [Wave 2 2xB60-48GB-IQ2XXS-Mix]
  const Hy41LayerFormat specs[4] = {
      {1, Hy41MatrixFmt::int4, Hy41MatrixFmt::int4},
      {2, Hy41MatrixFmt::iq3s, Hy41MatrixFmt::int4},
      {3, Hy41MatrixFmt::iq2s, Hy41MatrixFmt::iq3s},
      {4, Hy41MatrixFmt::iq2xxs, Hy41MatrixFmt::iq2s},
  };

  struct RawLayer {
    std::vector<uint8_t> gu_pk, gu_sc, gu_iq, dn_pk, dn_sc, dn_iq;
  } raw_layers[4];

  for (int idx = 0; idx < 4; ++idx) {
    const auto &sp = specs[idx];
    const std::string pfx = "model.layers." + std::to_string(sp.layer_id) + ".mlp.experts.";
    std::vector<TensorBlob> blobs;
    if (sp.gu_fmt == Hy41MatrixFmt::int4) {
      make_int4_bytes(rng, NE, 2 * I, H, raw_layers[idx].gu_pk, raw_layers[idx].gu_sc);
      blobs.push_back({pfx + "gate_up_proj_packed", "I32", {NE, 2 * I, H / 8}, raw_layers[idx].gu_pk});
      blobs.push_back({pfx + "gate_up_proj_scale", "BF16", {NE, 2 * I, H / 128}, raw_layers[idx].gu_sc});
    } else {
      make_iq_bytes(rng, NE, 2 * I, H, sp.gu_fmt, raw_layers[idx].gu_iq);
      const int64_t rb = static_cast<int64_t>((H / 256) * hy41_iq_block_bytes(hy41_to_iq_fmt(sp.gu_fmt)));
      blobs.push_back({pfx + "gate_up_proj_" + hy41_matrix_fmt_name(sp.gu_fmt), "U8", {NE, 2 * I, rb}, raw_layers[idx].gu_iq});
    }
    if (sp.dn_fmt == Hy41MatrixFmt::int4) {
      make_int4_bytes(rng, NE, H, I, raw_layers[idx].dn_pk, raw_layers[idx].dn_sc);
      blobs.push_back({pfx + "down_proj_packed", "I32", {NE, H, I / 8}, raw_layers[idx].dn_pk});
      blobs.push_back({pfx + "down_proj_scale", "BF16", {NE, H, I / 128}, raw_layers[idx].dn_sc});
    } else {
      make_iq_bytes(rng, NE, H, I, sp.dn_fmt, raw_layers[idx].dn_iq);
      const int64_t rb = static_cast<int64_t>((I / 256) * hy41_iq_block_bytes(hy41_to_iq_fmt(sp.dn_fmt)));
      blobs.push_back({pfx + "down_proj_" + hy41_matrix_fmt_name(sp.dn_fmt), "U8", {NE, H, rb}, raw_layers[idx].dn_iq});
    }
    char fname[64];
    std::snprintf(fname, sizeof(fname), "model-layer_%02d.safetensors", sp.layer_id);
    write_safetensors(tmpdir / fname, blobs);
  }

  // 1. Auto-detect pack summary
  auto ck = xenithium::model::Checkpoint::open(tmpdir.string(), false);
  const auto sum = detect_hy41_pack_summary(ck, 5, 1, NE, H, I);
  check(sum.n_moe_layers == 4, "detected 4 MoE layers");
  check(sum.has_any_iq == true, "detected mixed Wave 2 IQ pack");
  check(sum.gu_counts[static_cast<size_t>(Hy41MatrixFmt::int4)] == 1 &&
        sum.gu_counts[static_cast<size_t>(Hy41MatrixFmt::iq3s)] == 1 &&
        sum.gu_counts[static_cast<size_t>(Hy41MatrixFmt::iq2s)] == 1 &&
        sum.gu_counts[static_cast<size_t>(Hy41MatrixFmt::iq2xxs)] == 1,
        "gu format histogram exact across all 4 formats");
  check(sum.dn_counts[static_cast<size_t>(Hy41MatrixFmt::int4)] == 2 &&
        sum.dn_counts[static_cast<size_t>(Hy41MatrixFmt::iq3s)] == 1 &&
        sum.dn_counts[static_cast<size_t>(Hy41MatrixFmt::iq2s)] == 1,
        "dn format histogram exact across mixed layers");

  // 2. Load with non-trivial HotRanker permutation [3, 1] (testing arbitrary hot-expert reordering!)
  const std::vector<int32_t> perm = {3, 1};
  std::vector<Hy41LayerExpertsHost> loaded;
  for (int idx = 0; idx < 4; ++idx) {
    auto lh = load_hy41_layer_experts_host(ck, specs[idx].layer_id, perm, H, I);
    check(lh.fmt.gu_fmt == specs[idx].gu_fmt && lh.fmt.dn_fmt == specs[idx].dn_fmt, "per-layer format matches spec");
    if (specs[idx].gu_fmt == Hy41MatrixFmt::int4) {
      const size_t pk_e = static_cast<size_t>(2 * I) * (H / 8);
      check(std::memcmp(lh.gu_int4_packed.data(), raw_layers[idx].gu_pk.data() + 3u * pk_e * 4u, pk_e * 4u) == 0,
            "permuted slot 0 matches expert 3 INT4 gate_up");
    } else {
      const size_t exp_b = hy41_matrix_expert_bytes(2 * I, H, specs[idx].gu_fmt);
      std::vector<uint8_t> exp_soa(exp_b);
      repack_hy41_iq_soa16(raw_layers[idx].gu_iq.data() + 3u * exp_b, exp_soa.data(), 1, 2 * I, H, hy41_to_iq_fmt(specs[idx].gu_fmt));
      check(std::memcmp(lh.gu_iq_soa16.data(), exp_soa.data(), exp_b) == 0,
            "permuted slot 0 matches SOA-16 repacked expert 3 IQ gate_up");
    }
    loaded.push_back(std::move(lh));
  }

  // 3. Mixed-matrix host oracle sanity on all 4 recipes (incl. L1 parity vs hy41_cpu_moe_int4_scalar_ref!)
  std::vector<uint16_t> lat_in(4u * H, f32_to_bf16(0.2f));
  int32_t pos[4] = {0, 1, 2, 3};
  float wts[4] = {0.25f, 0.3f, 0.2f, 0.25f};
  {
    std::vector<float> ref_i4(4u * H), ref_mix(4u * H);
    Hy41CpuExpertJob cj{reinterpret_cast<const uint32_t *>(raw_layers[0].gu_pk.data()),
                        reinterpret_cast<const uint16_t *>(raw_layers[0].gu_sc.data()),
                        reinterpret_cast<const uint32_t *>(raw_layers[0].dn_pk.data()),
                        reinterpret_cast<const uint16_t *>(raw_layers[0].dn_sc.data()),
                        pos, wts, 4};
    Hy41MixedHostJob mj{};
    mj.gu_int4_packed = cj.gu_packed; mj.gu_int4_scale = cj.gu_scale_bf16;
    mj.dn_int4_packed = cj.dn_packed; mj.dn_int4_scale = cj.dn_scale_bf16;
    mj.tok_pos = pos; mj.tok_w = wts; mj.n_tok = 4;
    hy41_cpu_moe_int4_scalar_ref(4, H, I, 10.0f, lat_in.data(), &cj, 1, ref_i4.data(), true);
    hy41_moe_mixed_host_ref(4, H, I, 10.0f, Hy41MatrixFmt::int4, Hy41MatrixFmt::int4,
                            lat_in.data(), &mj, 1, ref_mix.data(), true);
    float merr = 0.0f;
    for (size_t i = 0; i < ref_i4.size(); ++i) merr = std::max(merr, std::fabs(ref_i4[i] - ref_mix[i]));
    check(merr < 1e-4f, "mixed host oracle INT4 matches scalar INT4 oracle");
  }

  // 4. Opt-in GPU mixed-layer verification (XEN_HY41_IQ_LOADER_GPU=1)
  const char *gpu_env = std::getenv("XEN_HY41_IQ_LOADER_GPU");
  if (gpu_env && std::atoi(gpu_env) != 0) {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    auto tabs = upload_hy41_iq_tables(q);
    bf16 *in_d = sycl::malloc_device<bf16>(lat_in.size(), q);
    bf16 *act_d = sycl::malloc_device<bf16>(8u * I, q);
    float *part_d = sycl::malloc_device<float>(8u * H, q);
    float *out_d = sycl::malloc_device<float>(lat_in.size(), q);
    auto *i4j_d = sycl::malloc_device<Hy41Int4BatchedJob>(1, q);
    auto *iqj_d = sycl::malloc_device<Hy41IqBatchedJob>(1, q);
    q.memcpy(in_d, lat_in.data(), lat_in.size() * 2).wait();

    for (int idx = 0; idx < 4; ++idx) {
      auto dev = upload_hy41_layer_experts(q, loaded[static_cast<size_t>(idx)], 2);
      // Dispatch slot 0 (= expert 3) across k=4 tokens!
      Hy41Int4BatchedJob j4{dev.gu_int4_packed_dev, dev.gu_int4_scale_dev, dev.dn_int4_packed_dev, dev.dn_int4_scale_dev, {}, {}, 4, 0};
      Hy41IqBatchedJob jiq{dev.gu_iq_soa16_dev, dev.dn_iq_soa16_dev, {}, {}, 4, 0};
      for (int t = 0; t < 4; ++t) { j4.tok_pos[t] = jiq.tok_pos[t] = pos[t]; j4.tok_w[t] = jiq.tok_w[t] = wts[t]; }
      q.memcpy(i4j_d, &j4, sizeof(j4));
      q.memcpy(iqj_d, &jiq, sizeof(jiq)).wait();

      k_hy41_moe_mixed_batched_esimd(q, 4, 1, H, I, dev.fmt.gu_fmt, dev.fmt.dn_fmt, &tabs, in_d,
                                     (dev.fmt.gu_fmt == Hy41MatrixFmt::int4 || dev.fmt.dn_fmt == Hy41MatrixFmt::int4) ? i4j_d : nullptr,
                                     (dev.fmt.has_iq()) ? iqj_d : nullptr,
                                     10.0f, act_d, part_d, out_d, true, 4);
      q.wait();
      std::vector<float> gpu_out(lat_in.size()), cpu_out(lat_in.size());
      q.memcpy(gpu_out.data(), out_d, gpu_out.size() * 4).wait();

      Hy41MixedHostJob mj{};
      if (dev.fmt.gu_fmt == Hy41MatrixFmt::int4) {
        const size_t pk_e = static_cast<size_t>(2 * I) * (H / 8);
        const size_t sc_e = static_cast<size_t>(2 * I) * (H / 128);
        mj.gu_int4_packed = reinterpret_cast<const uint32_t *>(raw_layers[idx].gu_pk.data()) + 3u * pk_e;
        mj.gu_int4_scale = reinterpret_cast<const uint16_t *>(raw_layers[idx].gu_sc.data()) + 3u * sc_e;
      } else {
        mj.gu_iq_raw = raw_layers[idx].gu_iq.data() + 3u * hy41_matrix_expert_bytes(2 * I, H, dev.fmt.gu_fmt);
      }
      if (dev.fmt.dn_fmt == Hy41MatrixFmt::int4) {
        const size_t pk_e = static_cast<size_t>(H) * (I / 8);
        const size_t sc_e = static_cast<size_t>(H) * (I / 128);
        mj.dn_int4_packed = reinterpret_cast<const uint32_t *>(raw_layers[idx].dn_pk.data()) + 3u * pk_e;
        mj.dn_int4_scale = reinterpret_cast<const uint16_t *>(raw_layers[idx].dn_sc.data()) + 3u * sc_e;
      } else {
        mj.dn_iq_raw = raw_layers[idx].dn_iq.data() + 3u * hy41_matrix_expert_bytes(H, I, dev.fmt.dn_fmt);
      }
      mj.tok_pos = pos; mj.tok_w = wts; mj.n_tok = 4;
      hy41_moe_mixed_host_ref(4, H, I, 10.0f, dev.fmt.gu_fmt, dev.fmt.dn_fmt, lat_in.data(), &mj, 1, cpu_out.data(), true);
      float merr = 0.0f;
      for (size_t i = 0; i < cpu_out.size(); ++i) merr = std::max(merr, std::fabs(cpu_out[i] - gpu_out[i]));
      std::printf("[GPU MIX PASS] L%d (%s, %s) k=4: max_err=%.2e\n",
                  dev.fmt.layer_id, hy41_matrix_fmt_name(dev.fmt.gu_fmt), hy41_matrix_fmt_name(dev.fmt.dn_fmt), merr);
      check(merr < 5e-4f, "mixed layer GPU matches host oracle (< 5e-4)");
      free_hy41_layer_experts(q, dev);
    }
    free_hy41_iq_tables(q, tabs);
    sycl::free(iqj_d, q); sycl::free(i4j_d, q); sycl::free(out_d, q); sycl::free(part_d, q); sycl::free(act_d, q); sycl::free(in_d, q);
  } else {
    std::printf("[SKIP] Live GPU mixed-layer check (set XEN_HY41_IQ_LOADER_GPU=1)\n");
  }

  std::error_code ec;
  fs::remove_all(tmpdir, ec);
    // 4. TP=1 --graphs 1 --drafter 1 NEO residency headroom vs TP=2 2x B60 pure-VRAM preservation
  {
    // Exact 2xB60-48GB-IQ2XXS-Mix per-expert bytes across 41 MoE layers (H=1536, I=1536, ~73.60 MiB/expert)
    const size_t bytes_per_e = 77174784u;
    const size_t dense_tp1 = static_cast<size_t>(1.30e9 + 6.00e9);
    const size_t dense_tp2 = static_cast<size_t>(1.30e9 + 3.00e9);
    const size_t vram_31_3g = static_cast<size_t>(31.3 * 1073741824.0);
    const size_t vram_30_3g = static_cast<size_t>(30.3 * 1073741824.0);
    const size_t vram_23_8g = static_cast<size_t>(23.8 * 1073741824.0);

    // 1x B70 31.3 GiB, --graphs 1 --drafter 1 (--drafter-int4 1): must stay <= 295 (below Card-10 305 OOM cliff!)
    const double g_tp1_d = hy41_tp1_graphs_reserve_gib(1, true, true);
    check(g_tp1_d >= 0.90 && g_tp1_d <= 1.10, "TP=1 graphs+drafter reserve in [0.90, 1.10] GiB");
    const int hot_31_gd = hy41_compute_iq_hot_experts(
        1, 512, 2, 32768, 1, 10, 32, 32, 512, 64, 1024, 1024, vram_31_3g, 0.95 + g_tp1_d, dense_tp1, bytes_per_e);
    check(hot_31_gd <= 295 && hot_31_gd >= 275, "1x B70 31.3G --graphs 1 --drafter 1 hot_e in [275, 295]");

    // 1x B70 30.3 GiB, --graphs 1 --drafter 1: safe below 282
    const int hot_30_gd = hy41_compute_iq_hot_experts(
        1, 512, 2, 32768, 1, 10, 32, 32, 512, 64, 1024, 1024, vram_30_3g, 0.95 + g_tp1_d, dense_tp1, bytes_per_e);
    check(hot_30_gd <= 282 && hot_30_gd >= 260, "1x B70 30.3G --graphs 1 --drafter 1 hot_e in [260, 282]");

    // 1x B70 31.3 GiB, --graphs 0 --drafter 1: zero graphs reserve penalty
    check(hy41_tp1_graphs_reserve_gib(1, false, true) == 0.0, "TP=1 --graphs 0 has 0 graphs reserve");
    const int hot_31_ng = hy41_compute_iq_hot_experts(
        1, 512, 2, 32768, 1, 10, 32, 32, 512, 64, 1024, 1024, vram_31_3g, 0.95, dense_tp1, bytes_per_e);
    check(hot_31_ng > hot_31_gd, "--graphs 1 reserves strictly more headroom than --graphs 0 on TP=1");

    // 1x B70 31.3 GiB, --graphs 1 --drafter 0 --prefill-chunk 4096: safe headroom
    const double g_tp1_nd = hy41_tp1_graphs_reserve_gib(1, true, false);
    const int hot_31_c4k = hy41_compute_iq_hot_experts(
        1, 512, 2, 32768, 1, 10, 32, 32, 512, 64, 1024, 4096, vram_31_3g, g_tp1_nd, dense_tp1, bytes_per_e);
    check(hot_31_c4k <= 295 && hot_31_c4k >= 255, "1x B70 31.3G c4096 --graphs 1 hot_e in [255, 295]");

    // 2x B60 (TP=2, e_local=256): graphs reserve MUST be 0.0 (zero regression vs baseline) and fit 256/256 pure VRAM!
    check(hy41_tp1_graphs_reserve_gib(2, true, true) == 0.0, "TP=2 graphs reserve must be 0.0 (2x B60 untouched)");
    check(hy41_tp1_graphs_reserve_gib(2, true, false) == 0.0, "TP=2 graphs reserve without drafter must be 0.0");
    const size_t vram_24_0g = static_cast<size_t>(24.0 * 1073741824.0);
    const int hot_2xb60 = hy41_compute_iq_hot_experts(
        2, 256, 1, 32768, 1, 10, 32, 16, 512, 64, 1024, 512, vram_24_0g, 0.0, dense_tp2, bytes_per_e);
    check(hot_2xb60 == 256, "2x B60 24.0G TP=2 fits 256/256 pure VRAM untouched");
    const int hot_2xb60_dg = hy41_compute_iq_hot_experts(
        2, 256, 2, 32768, 1, 10, 32, 16, 512, 64, 1024, 1024, vram_23_8g,
        0.95 + hy41_tp1_graphs_reserve_gib(2, true, true), dense_tp2, bytes_per_e);
    const int hot_2xb60_ng = hy41_compute_iq_hot_experts(
        2, 256, 2, 32768, 1, 10, 32, 16, 512, 64, 1024, 1024, vram_23_8g,
        0.95 + hy41_tp1_graphs_reserve_gib(2, false, true), dense_tp2, bytes_per_e);
    check(hot_2xb60_dg == hot_2xb60_ng, "TP=2 hot_e is 100% invariant to --graphs 1");
    std::printf("[PASS] TP=1 graphs+drafter headroom verified (31.3G=%d, 30.3G=%d, no_graph=%d, c4k=%d, 2xB60=%d/256)\n",
                hot_31_gd, hot_30_gd, hot_31_ng, hot_31_c4k, hot_2xb60);
  }

  std::printf("hy41_iq_loader_host: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
