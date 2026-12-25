// SPDX-License-Identifier: Apache-2.0
// Host & GPU golden parity test for B-Line Hy4.1-flash DFly2.1 5-Layer KV/Index-Shared Drafter.
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "xenithium/arch/hy41/hy41_dfly21.hpp"
#include "xenithium/arch/hy41/engram.hpp"

using namespace xenithium::arch::hy41;

#define CHECK(cond)                                                               \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
      return 1;                                                                   \
    }                                                                             \
  } while (0)

static double cosine_f32(const std::vector<float> &a, const std::vector<float> &b, float &max_abs) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  max_abs = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

static uint16_t f32_to_bf16_u16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

static int test_primitives() {
  // 1. Exact float8_e4m3fn decoding checks
  CHECK(fp8_e4m3fn_to_f32(0x00) == 0.0f);
  CHECK(fp8_e4m3fn_to_f32(0x38) == 1.0f);         // e=7, m=0 -> 1.0
  CHECK(fp8_e4m3fn_to_f32(0xB8) == -1.0f);        // -1.0
  CHECK(fp8_e4m3fn_to_f32(0x7E) == 448.0f);       // max finite E4M3FN = 1.75 * 2^8 = 448.0
  CHECK(fp8_e4m3fn_to_f32(0xFE) == -448.0f);
  CHECK(std::fabs(fp8_e4m3fn_to_f32(0x01) - (1.0f / 512.0f)) < 1e-7f);  // smallest subnormal 2^-9
  CHECK(std::isnan(fp8_e4m3fn_to_f32(0x7F)));
  CHECK(std::isnan(fp8_e4m3fn_to_f32(0xFF)));

  // 2. INT4-g128 offset-8 unpack round-trip
  std::vector<int32_t> pk(16, 0);
  for (int wi = 0; wi < 16; ++wi) {
    uint32_t w = 0;
    for (int bi = 0; bi < 8; ++bi) {
      int q = ((wi * 8 + bi) % 15) - 7;  // [-7..7]
      w |= static_cast<uint32_t>(q + 8) << (4 * bi);
    }
    pk[static_cast<size_t>(wi)] = static_cast<int32_t>(w);
  }
  uint16_t sc = f32_to_bf16_u16(0.25f);
  std::vector<float> out(128);
  unpack_int4_g128_to_f32(pk.data(), &sc, 1, 128, out.data());
  for (int i = 0; i < 128; ++i) {
    const float ref = static_cast<float>((i % 15) - 7) * 0.25f;
    CHECK(std::fabs(out[static_cast<size_t>(i)] - ref) < 1e-6f);
  }

  // 3. Interleaved GLM RoPE orthogonality (norm preservation)
  std::vector<float> x(2 * 4 * 64);
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.13f * static_cast<float>(i + 1));
  double n0 = 0.0;
  for (float v : x) n0 += static_cast<double>(v) * v;
  apply_rope_glm_interleaved_f32(x.data(), 2, 4, 64, 17, 10000000.0f);
  double n1 = 0.0;
  for (float v : x) n1 += static_cast<double>(v) * v;
  CHECK(std::fabs(n0 - n1) / (n0 + 1e-12) < 1e-5);

  std::printf("[PASS] test_primitives (fp8_e4m3fn, int4_g128, rope_glm)\n");
  return 0;
}

struct GoldenDflyCase {
  uint32_t anchor_tok = 0, block_pos0 = 0, ctx_len = 0, n_sel = 0, block_size = 0, lc_slots = 0, vocab = 0;
  std::vector<float> h_target_final;
  std::vector<float> anchor_embed;
  std::vector<float> mask_embed;
  std::vector<float> ctx_latents;
  std::vector<int32_t> sparse_indices;
  std::vector<float> prev_embeds;
  std::vector<float> h_after_fuse;
  std::vector<float> h_after_layers;
  std::vector<float> h_final;
  std::vector<float> base_logits;
  std::vector<float> corr_logits;
  std::vector<float> lc_latents;
  std::vector<float> conf_logits;
  std::vector<int32_t> draft_tokens;
};

static bool load_golden(const std::string &path, std::vector<GoldenDflyCase> &cases) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  char magic[8] = {};
  in.read(magic, 8);
  if (!in || std::memcmp(magic, "HY41DFL1", 8) != 0) return false;
  uint32_t n = 0;
  in.read(reinterpret_cast<char *>(&n), 4);
  cases.resize(n);
  auto rd_f32 = [&](std::vector<float> &v, size_t cnt) {
    v.resize(cnt);
    in.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(cnt * 4));
  };
  auto rd_i32 = [&](std::vector<int32_t> &v, size_t cnt) {
    v.resize(cnt);
    in.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(cnt * 4));
  };
  for (uint32_t i = 0; i < n; ++i) {
    auto &c = cases[i];
    uint32_t h[7] = {};
    in.read(reinterpret_cast<char *>(h), sizeof(h));
    c.anchor_tok = h[0];
    c.block_pos0 = h[1];
    c.ctx_len = h[2];
    c.n_sel = h[3];
    c.block_size = h[4];
    c.lc_slots = h[5];
    c.vocab = h[6];
    rd_f32(c.h_target_final, 3072);
    rd_f32(c.anchor_embed, 3072);
    rd_f32(c.mask_embed, 3072);
    rd_f32(c.ctx_latents, 5ULL * c.ctx_len * 576);
    rd_i32(c.sparse_indices, 5ULL * c.n_sel);
    rd_f32(c.prev_embeds, static_cast<size_t>(c.lc_slots) * 3072);
    rd_f32(c.h_after_fuse, static_cast<size_t>(c.block_size) * 3072);
    rd_f32(c.h_after_layers, 5ULL * c.block_size * 3072);
    rd_f32(c.h_final, static_cast<size_t>(c.block_size) * 3072);
    rd_f32(c.base_logits, static_cast<size_t>(c.block_size) * c.vocab);
    rd_f32(c.corr_logits, static_cast<size_t>(c.lc_slots) * c.vocab);
    rd_f32(c.lc_latents, static_cast<size_t>(c.lc_slots) * 128);
    rd_f32(c.conf_logits, c.lc_slots);
    rd_i32(c.draft_tokens, c.lc_slots);
    if (!in) return false;
  }
  return true;
}

static int run_golden_suite(const std::string &pack_dir, const std::string &golden_path, bool use_gpu) {
  std::vector<GoldenDflyCase> cases;
  CHECK(load_golden(golden_path, cases));
  CHECK(!cases.empty());

  std::unique_ptr<sycl::queue> q;
  if (use_gpu) {
    q = std::make_unique<sycl::queue>(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("[GPU] device=%s\n", q->get_device().get_info<sycl::info::device::name>().c_str());
  }

  Hy41Dfly21Drafter dfly(use_gpu ? q.get() : nullptr, pack_dir, !use_gpu, 16);
  const auto &st = dfly.stats();
  std::printf("[%s] loaded layers=%d fp8=%d int4=%d bf16=%d gpu=%.3f GiB host=%.3f GiB load=%.2fs\n",
              use_gpu ? "GPU" : "CPU", st.layers, st.fp8_tensors, st.int4_tensors, st.bf16_tensors,
              static_cast<double>(st.gpu_bytes) / 1073741824.0,
              static_cast<double>(st.host_bytes) / 1073741824.0, st.load_seconds);
  if (!use_gpu) CHECK(st.gpu_bytes == 0);
  CHECK(st.layers == 5 && st.fp8_tensors == 31 && st.int4_tensors == 4);

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto &c = cases[ci];
    // Build exact token -> embed_tokens[tok] map from golden fixture
    std::unordered_map<int32_t, const float *> emap;
    emap[static_cast<int32_t>(c.anchor_tok)] = c.anchor_embed.data();
    emap[dfly.config().mask_token_id] = c.mask_embed.data();
    for (uint32_t k = 0; k < c.lc_slots; ++k) {
      const int32_t prev_id = (k == 0) ? static_cast<int32_t>(c.anchor_tok) : c.draft_tokens[k - 1];
      emap[prev_id] = c.prev_embeds.data() + static_cast<size_t>(k) * 3072;
    }
    auto lookup = [&](int32_t tid, float *dst) {
      auto it = emap.find(tid);
      if (it == emap.end()) throw std::runtime_error("unexpected draft token lookup: " + std::to_string(tid));
      std::memcpy(dst, it->second, 3072 * sizeof(float));
    };

    Dfly21ContextView ctx;
    ctx.ctx_len = static_cast<int>(c.ctx_len);
    for (int l = 0; l < 5; ++l) {
      ctx.ctx_latents_f32[l] = c.ctx_latents.data() + static_cast<size_t>(l) * c.ctx_len * 576;
      ctx.sparse_indices[l] = c.sparse_indices.data() + static_cast<size_t>(l) * c.n_sel;
      ctx.n_sel[l] = static_cast<int>(c.n_sel);
    }

    // Warmup + timed run on GPU (single run on CPU)
    Dfly21DraftOutput out;
    double ms = 0.0;
    std::string err;
    if (use_gpu) {
      CHECK(dfly.draft_block(static_cast<int32_t>(c.anchor_tok), static_cast<int>(c.block_pos0),
                             c.h_target_final.data(), ctx, lookup, out, ms, err, false, false));
    }
    double ms_fast = 0.0;
    CHECK(dfly.draft_block(static_cast<int32_t>(c.anchor_tok), static_cast<int>(c.block_pos0),
                           c.h_target_final.data(), ctx, lookup, out, ms_fast, err, false, false));
    CHECK(dfly.draft_block(static_cast<int32_t>(c.anchor_tok), static_cast<int>(c.block_pos0),
                           c.h_target_final.data(), ctx, lookup, out, ms, err, true, true));

    float mf = 0, mh = 0, mb = 0, mc = 0, mlc = 0;
    const double cf = cosine_f32(out.h_after_fuse, c.h_after_fuse, mf);
    const double ch = cosine_f32(out.h_final, c.h_final, mh);
    const double cb = cosine_f32(out.base_logits, c.base_logits, mb);
    const double cc = cosine_f32(out.corr_logits, c.corr_logits, mc);
    const double clc = cosine_f32(out.lc_latents, c.lc_latents, mlc);
    float conf_max = 0.0f;
    float conf_pmax = 0.0f;
    for (uint32_t k = 0; k < c.lc_slots; ++k) {
      conf_max = std::max(conf_max, std::fabs(out.conf_logits[k] - c.conf_logits[k]));
      const float gprob = 1.0f / (1.0f + std::exp(-c.conf_logits[k]));
      conf_pmax = std::max(conf_pmax, std::fabs(out.conf_probs[k] - gprob));
    }
    int exact = 0;
    for (uint32_t k = 0; k < c.lc_slots; ++k) {
      if (out.draft_tokens[k] == c.draft_tokens[k]) ++exact;
    }
    std::printf("[%s Case %zu ctx=%u sel=%u] draft=%.2f ms (full=%.2f ms) | cos_fuse=%.7f cos_h=%.7f cos_base=%.7f cos_corr=%.7f cos_lc=%.7f conf_logit_err=%.4f conf_prob_err=%.4f | tokens=%d/%u\n",
                use_gpu ? "GPU" : "CPU", ci, c.ctx_len, c.n_sel, ms_fast, ms, cf, ch, cb, cc, clc, conf_max, conf_pmax, exact, c.lc_slots);
    CHECK(cf >= 0.9999);
    CHECK(ch >= 0.999);
    CHECK(cb >= 0.999);
    CHECK(cc >= 0.999);
    CHECK(clc >= 0.999);
    CHECK(conf_max < 0.10f);
    CHECK(conf_pmax < 0.02f);
    CHECK(exact == static_cast<int>(c.lc_slots));
  }
  return 0;
}


static int test_shared_lm_head_guard() {
  namespace fs = std::filesystem;
  const fs::path tmpdir = fs::temp_directory_path() / ("hy41_dfly_share_test_" + std::to_string(::getpid()));
  fs::create_directories(tmpdir);

  // Build synthetic FP8 block-128 lm_head [128, 128] + matching BF16 ref rows
  const int V = 128, H = 128;
  std::vector<uint8_t> fp8_w(static_cast<size_t>(V) * H);
  std::vector<uint16_t> fp8_sc(1, 0x3F80u);  // BF16 1.0
  std::vector<uint16_t> ref_bf16(static_cast<size_t>(V) * H);
  std::vector<uint16_t> bad_bf16(static_cast<size_t>(V) * H);
  for (int r = 0; r < V; ++r) {
    for (int c = 0; c < H; ++c) {
      // Non-zero clean E4M3FN byte codes (exp=7..8, mant=0..7, alternating signs)
      const uint8_t code = static_cast<uint8_t>((((r + c) & 1) << 7) | (7u << 3) | ((r * 3 + c) & 7u));
      fp8_w[static_cast<size_t>(r) * H + c] = code;
      const float val = fp8_e4m3fn_to_f32(code);
      ref_bf16[static_cast<size_t>(r) * H + c] = f32_to_bf16_rne(val);
      bad_bf16[static_cast<size_t>(r) * H + c] = f32_to_bf16_rne(-val);  // opposite sign -> cos = -1.0!
    }
  }

  // Write minimal safetensors file containing lm_head.weight + lm_head.weight_scale
  const std::string st_p = (tmpdir / "dfly21.safetensors").string();
  const std::string cfg_p = (tmpdir / "dfly_config.json").string();
  {
    const std::string hdr =
        "{\"model.dfly_layers.lm_head.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[128,128],\"data_offsets\":[0,16384]},"
        "\"model.dfly_layers.lm_head.weight_scale\":{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[16384,16386]}}";
    const uint64_t hlen = hdr.size();
    std::ofstream sf(st_p, std::ios::binary);
    sf.write(reinterpret_cast<const char *>(&hlen), 8);
    sf.write(hdr.data(), static_cast<std::streamsize>(hlen));
    sf.write(reinterpret_cast<const char *>(fp8_w.data()), static_cast<std::streamsize>(fp8_w.size()));
    sf.write(reinterpret_cast<const char *>(fp8_sc.data()), 2);
  }
  auto write_cfg = [&](const std::string &src) {
    std::ofstream cf(cfg_p, std::ios::binary);
    cf << "{\"dfly_lm_head_provenance\":{\"source\":\"" << src << "\"}}";
  };

  // Case 1: source=="base" + matching weights -> MUST return true
  write_cfg("base");
  CHECK(Hy41Dfly21Drafter::probe_can_share_base_lm_head(tmpdir.string(), ref_bf16.data(), 64, V, H));

  // Case 2: source=="finetuned" + matching weights -> MUST fail closed (false)
  write_cfg("finetuned");
  CHECK(!Hy41Dfly21Drafter::probe_can_share_base_lm_head(tmpdir.string(), ref_bf16.data(), 64, V, H));

  // Case 3: source=="base" + mismatched weights (cos=-1.0) -> MUST fail closed (false)
  write_cfg("base");
  CHECK(!Hy41Dfly21Drafter::probe_can_share_base_lm_head(tmpdir.string(), bad_bf16.data(), 64, V, H));

  // Case 4: null ref or wrong vocab -> MUST fail closed (false)
  CHECK(!Hy41Dfly21Drafter::probe_can_share_base_lm_head(tmpdir.string(), nullptr, 64, V, H));
  CHECK(!Hy41Dfly21Drafter::probe_can_share_base_lm_head(tmpdir.string(), ref_bf16.data(), 64, V + 16, H));

  std::printf("[PASS] DFly2.1 shared lm_head fail-closed guard verified (match=true, finetuned=false, mismatch=false, null/shape=false)\n");
  std::error_code ec;
  fs::remove_all(tmpdir, ec);
  return 0;
}

int main() {
  if (test_primitives() != 0) return 1;
  if (test_shared_lm_head_guard() != 0) return 1;

  const char *pack = std::getenv("XEN_HY41_DFLY_PACK");
  const char *gold = std::getenv("XEN_HY41_DFLY_GOLDEN");
  if (pack && *pack && gold && *gold) {
    const bool run_gpu = std::getenv("XEN_HY41_DFLY_GPU") && std::atoi(std::getenv("XEN_HY41_DFLY_GPU")) != 0;
    if (run_golden_suite(pack, gold, run_gpu) != 0) return 1;
  } else {
    std::printf("[SKIP] real-weight golden parity (set XEN_HY41_DFLY_PACK & XEN_HY41_DFLY_GOLDEN)\n");
  }
  std::printf("hy41_dfly21_host: ALL CHECKS PASS\n");
  return 0;
}
