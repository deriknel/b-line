#include <cstdlib>
// SPDX-License-Identifier: Apache-2.0
// Host unit tests for Hy4.1 DBlaze V4 L2-Resident Causal Tail Corrector (17.5 MiB INT4-g128).
#include "xenithium/arch/hy41/hy41_tail_v4.hpp"
#include "xenithium/arch/common/drafter_archs.hpp"
#include "xenithium/util/gumbel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace xenithium::arch::hy41;
using namespace xenithium::arch::dspine2;

namespace {

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                         \
      return 1;                                                                                    \
    }                                                                                              \
  } while (0)

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct StEntry {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> data;
};

void write_safetensors(const std::filesystem::path &path, const std::vector<StEntry> &entries) {
  std::string hdr = "{";
  size_t off = 0;
  for (size_t i = 0; i < entries.size(); ++i) {
    if (i > 0) hdr += ",";
    const auto &e = entries[i];
    hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
    for (size_t d = 0; d < e.shape.size(); ++d) {
      if (d > 0) hdr += ",";
      hdr += std::to_string(e.shape[d]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + e.data.size()) + "]}";
    off += e.data.size();
  }
  hdr += "}";
  while ((hdr.size() % 8u) != 0) hdr.push_back(' ');
  const uint64_t hlen = hdr.size();
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char *>(&hlen), 8);
  f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  for (const auto &e : entries) {
    f.write(reinterpret_cast<const char *>(e.data.data()), static_cast<std::streamsize>(e.data.size()));
  }
}

TailLinearHost make_rand_f32_linear(int rows, int cols, std::mt19937 &rng, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  TailLinearHost m;
  m.out_rows = rows;
  m.in_cols = cols;
  m.f32.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  for (auto &v : m.f32) v = dist(rng);
  return m;
}

TailLinearHost make_zero_linear(int rows, int cols) {
  TailLinearHost m;
  m.out_rows = rows;
  m.in_cols = cols;
  m.f32.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
  return m;
}

Hy41TailV4WeightsHost make_synth_weights(const CausalTailConfig &cfg, std::mt19937 &rng, bool zero_res) {
  Hy41TailV4WeightsHost w;
  w.cfg = cfg;
  const int H = cfg.hidden_size;
  const int It = cfg.tail_intermediate_size;
  const int Dp = cfg.tail_pfx_dim;
  w.h_norm.assign(static_cast<size_t>(H), 1.0f);
  w.embed_norm.assign(static_cast<size_t>(H), 0.9f);
  w.lm_norm.assign(static_cast<size_t>(H), 1.1f);
  w.pfx_norm.assign(static_cast<size_t>(H), 1.0f);
  w.gate_proj = make_rand_f32_linear(It, 3 * H, rng, 0.12f);
  w.up_proj = make_rand_f32_linear(It, 3 * H, rng, 0.12f);
  w.down_proj = zero_res ? make_zero_linear(H, It) : make_rand_f32_linear(H, It, rng, 0.10f);
  w.pfx_q = make_rand_f32_linear(Dp, H, rng, 0.12f);
  w.pfx_k = make_rand_f32_linear(Dp, H, rng, 0.12f);
  w.pfx_v = make_rand_f32_linear(Dp, H, rng, 0.12f);
  w.pfx_o = zero_res ? make_zero_linear(H, Dp) : make_rand_f32_linear(H, Dp, rng, 0.10f);
  if (cfg.use_innov && cfg.spine_dim > 0) {
    w.innov_norm.assign(static_cast<size_t>(H), 1.0f);
    w.spine_norm.assign(static_cast<size_t>(cfg.spine_dim), 1.0f);
    w.innov_down = make_rand_f32_linear(cfg.spine_dim, H + cfg.spine_dim, rng, 0.10f);
    w.innov_up = zero_res ? make_zero_linear(H, cfg.spine_dim) : make_rand_f32_linear(H, cfg.spine_dim, rng, 0.08f);
  }
  return w;
}

int test_budget_and_arch_registry() {
  const auto hcfg = CausalTailConfig::hy41_v4();
  CHECK(hcfg.hidden_size == 3072 && hcfg.tail_intermediate_size == 1024);
  CHECK(hcfg.tail_pfx_dim == 1024 && hcfg.tail_num_heads == 8 && hcfg.tail_head_dim == 128);
  const double mib_hy41 = static_cast<double>(hcfg.int4_g128_bytes()) / (1024.0 * 1024.0);
  CHECK(mib_hy41 > 16.5 && mib_hy41 < 18.0);
  CHECK(hcfg.param_count() > 34000000u && hcfg.param_count() < 36000000u);

  const auto qcfg = CausalTailConfig::qwen4_dspine2();
  const double mib_qwen4 = static_cast<double>(qcfg.int4_g128_bytes()) / (1024.0 * 1024.0);
  CHECK(mib_qwen4 > 22.0 && mib_qwen4 < 25.5);

  CHECK(std::fabs(hcfg.alibi_slope(0) + 0.25f) < 1e-6f);
  CHECK(std::fabs(hcfg.alibi_slope(7) + 0.50f) < 1e-6f);
  for (int h = 1; h < hcfg.tail_num_heads; ++h) CHECK(hcfg.alibi_slope(h) < hcfg.alibi_slope(h - 1));

  CHECK(xenithium::arch::is_block_drafter_arch("DFlash2DraftModel"));
  CHECK(xenithium::arch::is_block_drafter_arch("DFlashDraftModel"));
  CHECK(xenithium::arch::is_block_drafter_arch("DSpineDraftModel"));
  CHECK(xenithium::arch::is_dspine2_arch("Qwen4DSpine2DraftModel"));
  CHECK(xenithium::arch::is_dspine2_arch("BLineDBlazeV4DraftModel"));
  CHECK(xenithium::arch::is_block_drafter_arch("Qwen4DSpine2DraftModel"));
  CHECK(!xenithium::arch::is_dspine2_arch("DFlash2DraftModel"));
  std::printf("[PASS] test_budget_and_arch_registry (hy41_v4=%.2f MiB INT4-g128, qwen4=%.2f MiB)\n",
              mib_hy41, mib_qwen4);
  return 0;
}

int test_zero_init_invariance_and_causality() {
  std::mt19937 rng(42);
  CausalTailConfig cfg;
  cfg.hidden_size = 128;
  cfg.tail_intermediate_size = 128;
  cfg.tail_pfx_dim = 128;
  cfg.tail_num_heads = 4;
  cfg.tail_head_dim = 32;
  cfg.block_proposals = 7;
  cfg.k_cand = 16;
  cfg.use_innov = false;

  const int V = 64;
  const int H = cfg.hidden_size;
  std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
  std::vector<float> embed_tbl(static_cast<size_t>(V) * H), lm_tbl(static_cast<size_t>(V) * H);
  for (auto &v : embed_tbl) v = ud(rng);
  for (auto &v : lm_tbl) v = ud(rng);
  auto emb_fn = [&](int32_t tok, float *out) { std::memcpy(out, &embed_tbl[static_cast<size_t>(tok) * H], H * 4u); };
  auto lm_fn = [&](int32_t tok, float *out) { std::memcpy(out, &lm_tbl[static_cast<size_t>(tok) * H], H * 4u); };

  std::vector<float> h_raw(7u * H);
  for (auto &v : h_raw) v = ud(rng);
  std::vector<int32_t> cids(7u * cfg.k_cand);
  for (int s = 0; s < 7; ++s) {
    for (int k = 0; k < cfg.k_cand; ++k) cids[s * cfg.k_cand + k] = (s * 7 + k) % V;
  }

  // 1. Zero-init residual gates => bit-exact Pass-1 logits!
  {
    auto wz = make_synth_weights(cfg, rng, /*zero_res=*/true);
    Hy41TailV4Output out;
    hy41_tail_v4_forward_ref(wz, /*anchor=*/3, 7, h_raw.data(), cids.data(), emb_fn, lm_fn, {}, out);
    for (int s = 0; s < 7; ++s) {
      for (int k = 0; k < cfg.k_cand; ++k) {
        const int32_t tid = cids[s * cfg.k_cand + k];
        double ref = 0.0;
        for (int i = 0; i < H; ++i) ref += static_cast<double>(bf16_to_f32(f32_to_bf16(h_raw[s * H + i]))) * lm_tbl[tid * H + i];
        CHECK(std::fabs(out.cand_scores[s * cfg.k_cand + k] - static_cast<float>(ref)) < 1e-5f);
      }
    }
  }

  // 2. Strict causality mask test: perturbing future steps t+1..6 changes steps 0..t by 0.0!
  {
    auto w = make_synth_weights(cfg, rng, /*zero_res=*/false);
    Hy41TailV4Output base_out;
    hy41_tail_v4_forward_ref(w, 5, 7, h_raw.data(), cids.data(), emb_fn, lm_fn, {}, base_out);

    for (int t = 0; t < 6; ++t) {
      auto h_pert = h_raw;
      auto c_pert = cids;
      for (int s = t + 1; s < 7; ++s) {
        for (int i = 0; i < H; ++i) h_pert[s * H + i] += 3.7f;
        for (int k = 0; k < cfg.k_cand; ++k) c_pert[s * cfg.k_cand + k] = (c_pert[s * cfg.k_cand + k] + 13) % V;
      }
      Hy41TailV4Output pert_out;
      hy41_tail_v4_forward_ref(w, 5, 7, h_pert.data(), c_pert.data(), emb_fn, lm_fn, {}, pert_out);
      for (int s = 0; s <= t; ++s) {
        CHECK(pert_out.draft_tokens[s] == base_out.draft_tokens[s]);
        for (int k = 0; k < cfg.k_cand; ++k) {
          CHECK(pert_out.cand_scores[s * cfg.k_cand + k] == base_out.cand_scores[s * cfg.k_cand + k]);
        }
      }
    }
  }

  // 3. Coupled Gumbel-Max determinism + edge step counts (1, 3, 7) + use_innov=true
  {
    auto cfg_in = cfg;
    cfg_in.use_innov = true;
    cfg_in.spine_dim = 64;
    auto wi = make_synth_weights(cfg_in, rng, /*zero_res=*/false);
    std::vector<float> e_in(7u * H, 0.1f), u_sp(7u * 64, -0.05f);
    Hy41TailV4Noise ns{0xCAFEBABE12345678ull, 1024, 1.0f};
    for (int steps : {1, 3, 7}) {
      Hy41TailV4Output o1, o2;
      hy41_tail_v4_forward_ref(wi, 2, steps, h_raw.data(), cids.data(), emb_fn, lm_fn, ns, o1, e_in.data(), u_sp.data());
      hy41_tail_v4_forward_ref(wi, 2, steps, h_raw.data(), cids.data(), emb_fn, lm_fn, ns, o2, e_in.data(), u_sp.data());
      CHECK(o1.draft_tokens == o2.draft_tokens);
      CHECK(o1.cand_scores == o2.cand_scores);
      CHECK(static_cast<int>(o1.top4_cands.size()) == steps);
      for (int s = 0; s < steps; ++s) {
        CHECK(o1.top4_cands[s][0].first == o1.draft_tokens[s]);
        for (int m = 1; m < 4; ++m) CHECK(o1.top4_cands[s][m - 1].second >= o1.top4_cands[s][m].second);
      }
    }
  }

  std::printf("[PASS] test_zero_init_invariance_and_causality\n");
  return 0;
}

int test_safetensors_loader_and_fallback() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / "bline_test_hy41_tail_v4";
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  CHECK(resolve_hy41_tail_v4_path(tmp.string()).empty());

  CausalTailConfig cfg;
  cfg.hidden_size = 128;
  cfg.tail_intermediate_size = 128;
  cfg.tail_pfx_dim = 128;
  cfg.tail_num_heads = 4;
  cfg.tail_head_dim = 32;
  cfg.block_proposals = 7;
  cfg.k_cand = 16;
  cfg.use_innov = false;
  cfg.int4_group_size = 128;

  std::vector<StEntry> ents;
  auto add_norm = [&](const std::string &name) {
    std::vector<uint8_t> b(static_cast<size_t>(cfg.hidden_size) * 2u);
    const uint16_t one = f32_to_bf16(1.0f);
    for (int i = 0; i < cfg.hidden_size; ++i) std::memcpy(b.data() + i * 2, &one, 2);
    ents.push_back({name, "BF16", {cfg.hidden_size}, std::move(b)});
  };
  auto add_i4 = [&](const std::string &base, int rows, int cols, uint8_t nib) {
    const int cu32 = cols / 8;
    const int ngrp = cols / 128;
    uint32_t word = 0;
    for (int b = 0; b < 8; ++b) word |= static_cast<uint32_t>(nib & 0xFu) << (b * 4);
    std::vector<uint8_t> pk(static_cast<size_t>(rows) * cu32 * 4u);
    for (size_t i = 0; i < static_cast<size_t>(rows) * cu32; ++i) std::memcpy(pk.data() + i * 4u, &word, 4);
    std::vector<uint8_t> sc(static_cast<size_t>(rows) * ngrp * 2u);
    const uint16_t sc1 = f32_to_bf16(0.05f);
    for (size_t i = 0; i < static_cast<size_t>(rows) * ngrp; ++i) std::memcpy(sc.data() + i * 2u, &sc1, 2);
    ents.push_back({base + ".weight_packed", "I32", {rows, cu32}, std::move(pk)});
    ents.push_back({base + ".weight_scale", "BF16", {rows, ngrp}, std::move(sc)});
  };

  add_norm("tail_corrector.h_norm.weight");
  add_norm("tail_corrector.embed_norm.weight");
  add_norm("tail_corrector.lm_norm.weight");
  add_norm("tail_corrector.pfx_norm.weight");
  add_i4("tail_corrector.gate_proj", 128, 384, 9);
  add_i4("tail_corrector.up_proj", 128, 384, 9);
  add_i4("tail_corrector.down_proj", 128, 128, 8);
  add_i4("tail_corrector.pfx_q", 128, 128, 9);
  add_i4("tail_corrector.pfx_k", 128, 128, 9);
  add_i4("tail_corrector.pfx_v", 128, 128, 9);
  add_i4("tail_corrector.pfx_o", 128, 128, 8);

  const fs::path v4_file = tmp / "dfly21_v4_tail.safetensors";
  write_safetensors(v4_file, ents);
  CHECK(resolve_hy41_tail_v4_path(tmp.string()) == v4_file.string());

  Hy41CausalTailV4 tail(nullptr, v4_file.string(), cfg, /*cpu_mode=*/true);
  CHECK(tail.stats().loaded && tail.stats().cpu_mode && tail.stats().is_int4);
  CHECK(tail.stats().int4_tensors == 7 && tail.stats().bf16_tensors == 4);

  std::vector<float> logits = {0.1f, 5.2f, -1.0f, 5.2f, 3.3f, 9.0f};
  std::vector<int32_t> top3(3);
  hy41_tail_v4_vocab_topk_ref(logits.data(), 6, 3, top3.data());
  CHECK(top3[0] == 5 && top3[1] == 1 && top3[2] == 3);

  std::vector<float> h_raw(3u * 128u, 0.25f);
  std::vector<int32_t> cids(3u * 16u);
  for (int i = 0; i < 48; ++i) cids[i] = i % 16;
  auto lookup = [&](int32_t tid, float *o) {
    for (int i = 0; i < 128; ++i) o[i] = 0.01f * static_cast<float>(tid + 1);
  };
  Hy41TailV4Output out;
  tail.forward_cpu(0, 3, h_raw.data(), cids.data(), lookup, lookup, {}, out);
  CHECK(out.draft_tokens.size() == 3u && out.draft_tokens[0] == 15);

  fs::remove_all(tmp);
  std::printf("[PASS] test_safetensors_loader_and_fallback\n");
  return 0;
}

}  // namespace

int test_lm_head_view_decode_parity() {
  constexpr int V = 32;
  constexpr int H = 256;
  std::vector<float> ref(static_cast<size_t>(V) * H);
  for (int r = 0; r < V; ++r) {
    for (int c = 0; c < H; ++c) {
      ref[static_cast<size_t>(r) * H + c] = std::sin(static_cast<float>(r * 13 + c * 7) * 0.031f) * 0.75f;
    }
  }
  auto to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
  };
  auto from_bf16 = [](uint16_t b) -> float {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
  };

  std::vector<uint16_t> w_bf16(ref.size());
  for (size_t i = 0; i < ref.size(); ++i) w_bf16[i] = to_bf16(ref[i]);
  Hy41TailLmHeadView v_bf16{w_bf16.data(), nullptr, nullptr, TailLmKind::kBf16, V};

  const int n_tiles = V / 16, n_grp = H / 128;
  std::vector<uint32_t> i4_pk(static_cast<size_t>(n_tiles) * n_grp * 256u, 0u);
  std::vector<uint16_t> i4_sc(static_cast<size_t>(n_tiles) * n_grp * 16u, 0u);
  for (int tile = 0; tile < n_tiles; ++tile) {
    for (int g = 0; g < n_grp; ++g) {
      uint32_t *gp = i4_pk.data() + (static_cast<size_t>(tile) * n_grp + g) * 256u;
      uint16_t *sp = i4_sc.data() + (static_cast<size_t>(tile) * n_grp + g) * 16u;
      for (int lane = 0; lane < 16; ++lane) {
        const int r = tile * 16 + lane;
        const float *src = ref.data() + static_cast<size_t>(r) * H + g * 128;
        float am = 0.0f;
        for (int i = 0; i < 128; ++i) am = std::max(am, std::fabs(src[i]));
        const uint16_t sb = to_bf16(am > 1e-12f ? am / 7.0f : 1.0f);
        sp[lane] = sb;
        const float inv = (am > 1e-12f) ? (1.0f / from_bf16(sb)) : 0.0f;
        for (int kb = 0; kb < 8; ++kb) {
          uint32_t w_lo = 0u, w_hi = 0u;
          for (int b = 0; b < 8; ++b) {
            int q0 = std::clamp(static_cast<int>(std::lrintf(src[kb * 16 + b] * inv)) + 8, 0, 15);
            int q1 = std::clamp(static_cast<int>(std::lrintf(src[kb * 16 + 8 + b] * inv)) + 8, 0, 15);
            w_lo |= static_cast<uint32_t>(q0) << (4 * b);
            w_hi |= static_cast<uint32_t>(q1) << (4 * b);
          }
          gp[kb * 32 + lane] = w_lo;
          gp[kb * 32 + 16 + lane] = w_hi;
        }
      }
    }
  }
  Hy41TailLmHeadView v_i4{i4_pk.data(), i4_sc.data(), nullptr, TailLmKind::kInt4Soa16, V};

  const int ng = H / 32;
  std::vector<int8_t> q8_w(static_cast<size_t>(V) * H, 0);
  std::vector<uint16_t> q8_sc(static_cast<size_t>(V) * ng, 0u);
  for (int g = 0; g < ng; ++g) {
    for (int t = 0; t < n_tiles; ++t) {
      const size_t blk = static_cast<size_t>(t) * ng + g;
      uint16_t *sdst = q8_sc.data() + blk * 16u;
      int8_t *b0 = q8_w.data() + blk * 512u;
      int8_t *b1 = b0 + 256u;
      for (int lane = 0; lane < 16; ++lane) {
        const int r = t * 16 + lane;
        const float *src = ref.data() + static_cast<size_t>(r) * H + g * 32;
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(src[i]));
        const uint16_t sb = to_bf16(am > 1e-12f ? am / 127.0f : 1.0f);
        sdst[lane] = sb;
        const float inv = (am > 1e-12f) ? (1.0f / from_bf16(sb)) : 0.0f;
        for (int kp = 0; kp < 8; ++kp) {
          b0[kp * 32 + lane * 2 + 0] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(src[kp * 2 + 0] * inv)), -127, 127));
          b0[kp * 32 + lane * 2 + 1] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(src[kp * 2 + 1] * inv)), -127, 127));
          b1[kp * 32 + lane * 2 + 0] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(src[16 + kp * 2 + 0] * inv)), -127, 127));
          b1[kp * 32 + lane * 2 + 1] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(src[16 + kp * 2 + 1] * inv)), -127, 127));
        }
      }
    }
  }
  Hy41TailLmHeadView v_q8{q8_w.data(), q8_sc.data(), nullptr, TailLmKind::kQ8Vnni, V};

  auto cos_sim = [](const float *a, const float *b, int n) -> double {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (int i = 0; i < n; ++i) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
    return ab / std::sqrt(aa * bb);
  };
  std::vector<float> o_bf16(H), o_i4(H), o_q8(H);
  for (int r : {0, 7, 15, 16, 23, 31}) {
    hy41_tail_v4_decode_lm_row_ref(v_bf16, r, H, o_bf16.data());
    hy41_tail_v4_decode_lm_row_ref(v_i4, r, H, o_i4.data());
    hy41_tail_v4_decode_lm_row_ref(v_q8, r, H, o_q8.data());
    CHECK(cos_sim(o_bf16.data(), ref.data() + static_cast<size_t>(r) * H, H) > 0.99999);
    CHECK(cos_sim(o_q8.data(), ref.data() + static_cast<size_t>(r) * H, H) > 0.9999);
    CHECK(cos_sim(o_i4.data(), ref.data() + static_cast<size_t>(r) * H, H) > 0.994);
  }
  std::printf("[PASS] test_lm_head_view_decode_parity (BF16/Q8_VNNI/INT4_SoA16)\n");
  return 0;
}

int main() {
  if (test_budget_and_arch_registry() != 0) return 1;
  if (test_zero_init_invariance_and_causality() != 0) return 1;
  if (test_safetensors_loader_and_fallback() != 0) return 1;
  if (test_lm_head_view_decode_parity() != 0) return 1;
  {
    // Verify V4-V2 strictly additive zero-init == exact V3 logits + strict causality when non-zero!
    Hy41TailV4WeightsHost w;
    w.cfg = xenithium::arch::dspine2::CausalTailConfig::hy41_v4();
    w.cfg.hidden_size = 128;
    w.cfg.tail_intermediate_size = 128;
    w.cfg.tail_pfx_dim = 128;
    w.cfg.tail_num_heads = 4;
    w.cfg.tail_head_dim = 32;
    w.cfg.block_proposals = 4;
    w.cfg.k_cand = 16;
    w.h_norm.assign(128, 1.0f);
    w.embed_norm.assign(128, 1.0f);
    w.lm_norm.assign(128, 1.0f);
    w.pfx_norm.assign(128, 1.0f);
    auto mk = [](int r, int c, float val) {
      TailLinearHost m; m.out_rows = r; m.in_cols = c; m.f32.assign(static_cast<size_t>(r) * c, val); return m;
    };
    w.gate_proj = mk(128, 384, 0.02f);
    w.up_proj = mk(128, 384, 0.02f);
    w.down_proj = mk(128, 128, 0.0f);  // zero-init
    w.pfx_q = mk(128, 128, 0.02f);
    w.pfx_k = mk(128, 128, 0.02f);
    w.pfx_v = mk(128, 128, 0.02f);
    w.pfx_o = mk(128, 128, 0.0f);      // zero-init

    std::vector<float> h_raw(4u * 128u, 0.25f);
    std::vector<int32_t> cids(4u * 16u);
    std::vector<float> v3_lg(4u * 16u);
    for (int s = 0; s < 4; ++s) {
      for (int k = 0; k < 16; ++k) {
        cids[static_cast<size_t>(s) * 16u + k] = k;
        v3_lg[static_cast<size_t>(s) * 16u + k] = (k == ((s + 3) % 16)) ? 9.5f : (0.1f * static_cast<float>(k));
      }
    }
    auto lk = [](int32_t tid, float *o) { for (int i = 0; i < 128; ++i) o[i] = 0.05f * static_cast<float>((tid + i) % 7 - 3); };
    Hy41TailV4Output out0;
    hy41_tail_v4_forward_additive_ref(w, 1, 4, h_raw.data(), cids.data(), v3_lg.data(), lk, lk, {}, out0);
    for (size_t i = 0; i < v3_lg.size(); ++i) CHECK(std::fabs(out0.cand_scores[i] - v3_lg[i]) == 0.0f);
    for (int s = 0; s < 4; ++s) CHECK(out0.draft_tokens[static_cast<size_t>(s)] == (s + 3) % 16);

    // Non-zero pfx_o: mutating step 3 h_raw must have 0.0 effect on steps 0..2 (strict causality!)
    w.down_proj = mk(128, 128, 0.01f);
    w.pfx_o = mk(128, 128, 0.01f);
    Hy41TailV4Output out1, out2;
    hy41_tail_v4_forward_additive_ref(w, 1, 4, h_raw.data(), cids.data(), v3_lg.data(), lk, lk, {}, out1);
    auto h_mut = h_raw;
    for (int i = 0; i < 128; ++i) h_mut[3u * 128u + i] = -1.75f;
    hy41_tail_v4_forward_additive_ref(w, 1, 4, h_mut.data(), cids.data(), v3_lg.data(), lk, lk, {}, out2);
    for (size_t i = 0; i < 3u * 16u; ++i) CHECK(out1.cand_scores[i] == out2.cand_scores[i]);
    double diff3 = 0.0;
    for (size_t i = 3u * 16u; i < 4u * 16u; ++i) diff3 = std::max(diff3, static_cast<double>(std::fabs(out1.cand_scores[i] - out2.cand_scores[i])));
    CHECK(diff3 > 1e-4);
    std::printf("[PASS] test_v4_v2_additive_zero_init_and_causality (zero_diff=0.0, future_shift=%.4f)\n", diff3);
  }
  if (const char *fdir_c = std::getenv("XEN_V4V2_FIXTURE_DIR"); fdir_c && fdir_c[0]) {
    const std::filesystem::path fdir(fdir_c);
    Hy41CausalTailV4 tail(nullptr, (fdir / "dfly21_v4_tail.safetensors").string(),
                          xenithium::arch::dspine2::CausalTailConfig::hy41_v4(), /*cpu_mode=*/true);
    Hy41TailV4WeightsHost fw = tail.host_weights();
    const int H = fw.cfg.hidden_size;
    const int S = fw.cfg.block_proposals;
    const int K = 64;
    const int V = 128;
    fw.cfg.k_cand = K;
    auto rd_f32 = [&](const char *fn, size_t n) -> std::vector<float> {
      std::vector<float> v(n);
      std::ifstream f(fdir / fn, std::ios::binary);
      if (!f.good()) return {};
      f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
      if (f.gcount() != static_cast<std::streamsize>(n * sizeof(float))) return {};
      return v;
    };
    auto rd_i32 = [&](const char *fn, size_t n) -> std::vector<int32_t> {
      std::vector<int32_t> v(n);
      std::ifstream f(fdir / fn, std::ios::binary);
      if (!f.good()) return {};
      f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * sizeof(int32_t)));
      if (f.gcount() != static_cast<std::streamsize>(n * sizeof(int32_t))) return {};
      return v;
    };
    auto h_raw = rd_f32("h_raw.f32", static_cast<size_t>(S) * H); CHECK(!h_raw.empty());
    auto emb = rd_f32("embed.f32", static_cast<size_t>(V) * H); CHECK(!emb.empty());
    auto lm = rd_f32("lm_head.f32", static_cast<size_t>(V) * H); CHECK(!lm.empty());
    auto cids = rd_i32("cand_ids.i32", static_cast<size_t>(S) * K); CHECK(!cids.empty());
    auto v3_lg = rd_f32("v3_cand_logits.f32", static_cast<size_t>(S) * K); CHECK(!v3_lg.empty());
    auto py_sc = rd_f32("py_cand_scores.f32", static_cast<size_t>(S) * K); CHECK(!py_sc.empty());
    auto py_tok = rd_i32("py_draft_tokens.i32", static_cast<size_t>(S)); CHECK(!py_tok.empty());
    auto lk_e = [&](int32_t tid, float *o) { std::memcpy(o, emb.data() + static_cast<size_t>(tid) * H, static_cast<size_t>(H) * 4u); };
    auto lk_l = [&](int32_t tid, float *o) { std::memcpy(o, lm.data() + static_cast<size_t>(tid) * H, static_cast<size_t>(H) * 4u); };
    Hy41TailV4Output cpp_out;
    hy41_tail_v4_forward_additive_ref(fw, 17, S, h_raw.data(), cids.data(), v3_lg.data(), lk_e, lk_l, {}, cpp_out);
    double ab = 0.0, aa = 0.0, bb = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < py_sc.size(); ++i) {
      const double a = cpp_out.cand_scores[i], b = py_sc[i];
      ab += a * b; aa += a * a; bb += b * b;
      max_abs = std::max(max_abs, std::fabs(a - b));
    }
    const double cos = ab / std::sqrt(aa * bb);
    int tok_match = 0;
    for (int s = 0; s < S; ++s) if (cpp_out.draft_tokens[static_cast<size_t>(s)] == py_tok[static_cast<size_t>(s)]) ++tok_match;
    CHECK(cos >= 0.99999);
    CHECK(tok_match == S);
    std::printf("[PASS] test_v4_v2_python_cpp_h3072_parity (cos=%.8f, max_abs=%.3e, tok_match=%d/%d)\n", cos, max_abs, tok_match, S);
  }
  std::printf("hy41_tail_v4_host: ALL CHECKS PASS\n");
  return 0;
}
