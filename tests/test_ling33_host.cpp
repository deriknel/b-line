// B-Line host gate: Ling-3.3-flash config, arch classification, FP8 block-128, KDA/CSA/MoE host ops & L0..L7 real parity.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "xenithium/arch/ling33/arch.hpp"
#include "xenithium/arch/ling33/config.hpp"
#include "xenithium/arch/ling33/host_ops.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/util/json.hpp"

using namespace xenithium;
using namespace xenithium::arch::ling33;

namespace {

int g_pass = 0, g_fail = 0;

void check(bool ok, const std::string &what) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

// Minimal NPY v1/v2 float32 loader (reads header + flat float32 payload).
std::vector<float> load_npy_f32(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open npy: " + path);
  char magic[6];
  f.read(magic, 6);
  if (std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error("bad npy magic: " + path);
  uint8_t ver[2];
  f.read(reinterpret_cast<char *>(ver), 2);
  uint32_t hlen = 0;
  if (ver[0] == 1) {
    uint16_t h16 = 0;
    f.read(reinterpret_cast<char *>(&h16), 2);
    hlen = h16;
  } else {
    f.read(reinterpret_cast<char *>(&hlen), 4);
  }
  std::string hdr(hlen, '\0');
  f.read(hdr.data(), static_cast<std::streamsize>(hlen));
  const auto cur = f.tellg();
  f.seekg(0, std::ios::end);
  const auto end = f.tellg();
  if (cur < 0 || end < cur || ((end - cur) % static_cast<std::streamoff>(sizeof(float))) != 0) {
    throw std::runtime_error("bad npy payload size: " + path);
  }
  const size_t nbytes = static_cast<size_t>(end - cur);
  f.seekg(cur, std::ios::beg);
  std::vector<float> out(nbytes / sizeof(float));
  f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(nbytes));
  if (!f) throw std::runtime_error("short npy read: " + path);
  return out;
}

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = a[i], y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  return dot / (std::sqrt(na * nb) + 1e-30);
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

void test_fp8_and_block128() {
  check(fp8_e4m3_to_f32(0x00) == 0.0f, "fp8 +0");
  check(fp8_e4m3_to_f32(0x80) == 0.0f && std::signbit(fp8_e4m3_to_f32(0x80)), "fp8 -0");
  check(std::fabs(fp8_e4m3_to_f32(0x01) - std::ldexp(1.0f, -9)) < 1e-12f, "fp8 min subnormal 2^-9");
  check(fp8_e4m3_to_f32(0x38) == 1.0f, "fp8 1.0");
  check(fp8_e4m3_to_f32(0xB8) == -1.0f, "fp8 -1.0");
  check(fp8_e4m3_to_f32(0x7E) == 448.0f, "fp8 max normal 448.0");
  check(fp8_e4m3_to_f32(0xFE) == -448.0f, "fp8 -448.0");
  check(std::isnan(fp8_e4m3_to_f32(0x7F)) && std::isnan(fp8_e4m3_to_f32(0xFF)), "fp8 NaN");

  // Non-128-multiple block-128 test: kv_a_proj_with_mqa shape [576, 4096], scale_inv [5, 32]
  const int R = 576, C = 4096, SR = 5, SC = 32;
  std::vector<uint8_t> raw(static_cast<size_t>(R) * static_cast<size_t>(C), 0x38);  // 1.0
  raw[static_cast<size_t>(575) * static_cast<size_t>(C) + 4095] = 0xB8;             // -1.0 at tail
  std::vector<float> scale(static_cast<size_t>(SR) * static_cast<size_t>(SC), 0.25f);
  scale[4 * SC + 31] = 0.5f;  // last block (rows 512..575, cols 3968..4095)
  std::vector<float> out(static_cast<size_t>(R) * static_cast<size_t>(C));
  dequant_fp8_block128(raw.data(), scale.data(), R, C, SR, SC, out.data());
  check(out[0] == 0.25f, "block128 [0,0] = 0.25");
  check(out[static_cast<size_t>(575) * static_cast<size_t>(C) + 4095] == -0.5f, "block128 [575,4095] = -0.5");
}

void test_synthetic_ops() {
  // SwiGLU limit=10 exact upstream semantics: silu(gate).clamp(max=10) * up.clamp(-10, 10)
  const float g[2] = {100.0f, -100.0f};
  const float u[2] = {100.0f, -100.0f};
  float o[2] = {};
  swiglu_clamped(g, u, o, 2, 10.0f);
  check(std::fabs(o[0] - 100.0f) < 1e-4f, "swiglu_clamped(100,100,10) == 100");
  check(std::fabs(o[1]) < 1e-6f, "swiglu_clamped(-100,-100,10) == 0");

  // Analytic 1-head 2-token KDA check (matches Python self-test exactly!)
  KdaWeights kw;
  kw.q_proj = {1, 0, 0, 1};
  kw.k_proj = {1, 0, 0, 1};
  kw.v_proj = {1, 0, 0, 1};
  kw.o_proj = {1, 0, 0, 1};
  kw.f_proj = {0, 0, 0, 0};
  kw.g_proj = {0, 0, 0, 0};
  kw.b_proj = {0, 0};
  kw.q_conv1d = {0, 0, 0, 1, 0, 0, 0, 1};
  kw.k_conv1d = {0, 0, 0, 1, 0, 0, 0, 1};
  kw.v_conv1d = {0, 0, 0, 1, 0, 0, 0, 1};
  kw.a_log = {0.0f};
  kw.dt_bias = {0.0f, 0.0f};
  kw.o_norm = {1.0f, 1.0f};
  const float x[4] = {1.0f, 0.0f, 0.0f, 1.0f};
  float y[4] = {};
  kda_attention_forward(x, 2, 2, 1, 2, 4, -5.0f, 1e-6f, kw, y, 1);
  const float exp_t0 = std::sqrt(2.0f) * 0.5f;
  check(std::fabs(y[0] - exp_t0) < 1e-4f && std::fabs(y[1]) < 1e-5f, "analytic KDA t=0 exact");

  // Route noaux_tc weights sum to routed_scaling_factor (2.5)
  std::vector<float> rx(2 * 8, 0.25f), rg(16 * 8, 0.1f), rb(16, 0.0f);
  for (int e = 0; e < 16; ++e) rb[static_cast<size_t>(e)] = 0.01f * static_cast<float>(e);
  auto rr = route_noaux_tc(rx.data(), rg.data(), rb.data(), 2, 8, 16, 4, 2, 4, 2.5f);
  float wsum = 0.0f;
  for (int k = 0; k < 4; ++k) wsum += rr.topk_w[static_cast<size_t>(k)];
  check(std::fabs(wsum - 2.5f) < 1e-5f, "route_noaux_tc weight sum == 2.5");
  check(rr.topk_idx[0] == 15, "route_noaux_tc picks highest biased expert first");

  // Split range check across TP = 1, 4, 6, 8, 12
  for (int tp : {1, 4, 6, 8, 12}) {
    int sum = 0;
    for (int r = 0; r < tp; ++r) {
      auto sr = Config::split_range(512, r, tp);
      check(sr.begin == sum, "split_range contiguous");
      sum += sr.count;
    }
    check(sum == 512, "split_range sums to 512");
  }
}

void test_real_nvme_parity() {
  const char *env_src = std::getenv("LING33_TEST_SRC_DIR");
  const char *env_gold = std::getenv("LING33_GOLDEN_DIR");
  const std::string src_dir = (env_src && env_src[0]) ? std::string(env_src) : std::string();
  const std::string golden_dir = (env_gold && env_gold[0]) ? (std::string(env_gold) + "/golden_l0_l7") : std::string();
  if (src_dir.empty() || golden_dir.empty() || !std::filesystem::exists(src_dir + "/config.json") ||
      !std::filesystem::exists(golden_dir + "/meta.json")) {
    std::printf("ling33-host: skipping real-weight L0..L7 parity (set LING33_TEST_SRC_DIR and LING33_GOLDEN_DIR)\n");
    return;
  }

  // 1. Config & Arch registry match + tensor classification + budget
  auto mc = model::ModelConfig::load(src_dir);
  check(Config::matches(mc), "Config::matches real Ling-3.3-flash config.json");
  auto cfg = Config::parse(mc);
  check(cfg.layers == 72 && cfg.n_kda_layers() == 63 && cfg.n_csa_layers() == 9, "72L = 63 KDA + 9 CSA");
  check(cfg.hidden == 4096 && cfg.moe_intermediate == 1280 && cfg.n_routed_experts == 512 && cfg.topk == 8, "MoE dims");
  check(cfg.expert_limit(63) == 0.0f && cfg.expert_limit(64) == 10.0f && cfg.shared_limit(71) == 10.0f, "swiglu_limit L64..L71");
  check(cfg.is_csa_layer(7) && cfg.is_kda_layer(4) && !cfg.is_moe_layer(3) && cfg.is_moe_layer(4), "layer types");

  auto arch = model::open_arch(mc);
  check(arch != nullptr && arch->id() == "ling33", "open_arch resolves ling33");
  check(arch->classify("model.layers.0.attention.q_proj.weight").comp == model::Component::linear_attention, "classify KDA");
  check(arch->classify("model.layers.7.attention.kv_a_proj_with_mqa.weight").comp == model::Component::attention, "classify CSA");
  auto r_exp = arch->classify("model.layers.4.mlp.experts.17.down_proj.weight");
  check(r_exp.comp == model::Component::routed_experts && r_exp.layer == 4 && r_exp.expert == 17, "classify routed expert");
  check(arch->classify("model.visual.blocks.0.attn.qkv.weight").comp == model::Component::vision, "classify vision");

  // 2. Open local NVMe checkpoint (cross_check_index=false since 32/53 shards are downloaded during hold)
  auto ck = model::Checkpoint::open(src_dir, false);
  check(ck.shards().size() >= 2, "checkpoint opened >= 2 local shards");
  check(ck.find("model.layers.7.attention.kv_a_proj_with_mqa.weight") != nullptr, "found CSA kv_a_proj");

  // 3. Load PyTorch golden meta & verify exact end-to-end L0..L7 parity!
  json::Value meta;
  check(json::parse(model::read_text_file(golden_dir + "/meta.json"), meta), "parse golden meta.json");
  std::vector<int> ids;
  for (const auto &v : meta.get("ids")->arr) ids.push_back(static_cast<int>(v.num));
  const int T = static_cast<int>(ids.size());

  std::vector<float> h;
  load_embeddings_rows_f32(ck, ids, cfg.hidden, h);
  auto g_emb = load_npy_f32(golden_dir + "/h_embed.npy");
  check(max_abs_diff(h, g_emb) == 0.0f, "embedding bit-exact parity");

  for (int l = 0; l < 8; ++l) {
    auto tr = run_decoder_layer_cpu(ck, cfg, l, h.data(), T, 16);
    auto g_pa = load_npy_f32(golden_dir + "/h_post_attn_L" + std::to_string(l) + ".npy");
    auto g_out = load_npy_f32(golden_dir + "/h_out_L" + std::to_string(l) + ".npy");
    const double cos_pa = cosine_sim(tr.post_attn, g_pa);
    const float mad_pa = max_abs_diff(tr.post_attn, g_pa);
    const double cos_out = cosine_sim(tr.out, g_out);
    const float mad_out = max_abs_diff(tr.out, g_out);
    std::printf("  [parity L%d] post_attn: cos=%.8f mad=%.2e | out: cos=%.8f mad=%.2e\n",
                l, cos_pa, mad_pa, cos_out, mad_out);
    check(cos_pa >= 0.99999 && mad_pa < 1e-3f, "L" + std::to_string(l) + " post_attn parity");
    check(cos_out >= 0.99999 && mad_out < 1e-3f, "L" + std::to_string(l) + " output parity");

    if (cfg.is_moe_layer(l)) {
      const auto *lm = meta.get("layers")->get(std::to_string(l));
      const auto &gt_idx = lm->get("topk_idx")->arr;
      int top1_ok = 0, top5_ok = 0, top8_ok = 0;
      for (int t = 0; t < T; ++t) {
        const auto &row = gt_idx[static_cast<size_t>(t)].arr;
        const int c0 = tr.routing.topk_idx[static_cast<size_t>(t * cfg.topk)];
        if (c0 == static_cast<int>(row[0].num)) ++top1_ok;
        bool ok5 = true, ok8 = true;
        for (int k = 0; k < 8; ++k) {
          const int ce = tr.routing.topk_idx[static_cast<size_t>(t * cfg.topk + k)];
          const int ge = static_cast<int>(row[static_cast<size_t>(k)].num);
          if (ce != ge) {
            if (k < 5) ok5 = false;
            ok8 = false;
          }
        }
        if (ok5) ++top5_ok;
        if (ok8) ++top8_ok;
      }
      std::printf("  [route  L%d] top1=%d/%d top5=%d/%d top8=%d/%d\n", l, top1_ok, T, top5_ok, T, top8_ok, T);
      check(top1_ok == T && top5_ok == T && top8_ok == T, "L" + std::to_string(l) + " exact routing agreement");
    }
    h = std::move(tr.out);
  }
}

}  // namespace

void test_real_nvme_l64_l71_and_head_parity() {
  const char *env_src = std::getenv("LING33_TEST_SRC_DIR");
  const char *env_gold = std::getenv("LING33_GOLDEN_DIR");
  const std::string src_dir = (env_src && env_src[0]) ? std::string(env_src) : std::string();
  const std::string golden_dir = (env_gold && env_gold[0]) ? (std::string(env_gold) + "/golden_l64_l71") : std::string();
  if (src_dir.empty() || golden_dir.empty() || !std::filesystem::exists(src_dir + "/config.json") ||
      !std::filesystem::exists(golden_dir + "/meta.json")) {
    std::printf("ling33-host: skipping real-weight L64..L71 + lm_head parity (set LING33_TEST_SRC_DIR and LING33_GOLDEN_DIR)\n");
    return;
  }

  auto mc = model::ModelConfig::load(src_dir);
  auto cfg = Config::parse(mc);
  // Full 53/53 shard checkpoint open WITH cross_check_index=true!
  auto ck = model::Checkpoint::open(src_dir, /*cross_check_index=*/true);
  check(ck.shards().size() == 53, "full 53/53 shards opened with cross_check_index=true");

  json::Value meta;
  check(json::parse(model::read_text_file(golden_dir + "/meta.json"), meta), "parse L64..L71 meta.json");
  const int T = static_cast<int>(meta.get("ids")->arr.size());

  std::vector<float> h = load_npy_f32(golden_dir + "/h_in_L64.npy");
  check(static_cast<int>(h.size()) == T * cfg.hidden, "h_in_L64 shape");

  for (int l = 64; l < 72; ++l) {
    auto tr = run_decoder_layer_cpu(ck, cfg, l, h.data(), T, 16);
    auto g_out = load_npy_f32(golden_dir + "/h_out_L" + std::to_string(l) + ".npy");
    const double cos_out = cosine_sim(tr.out, g_out);
    const float mad_out = max_abs_diff(tr.out, g_out);
    std::printf("  [parity L%d lim=%.1f] out: cos=%.8f mad=%.2e\n", l, cfg.expert_limit(l), cos_out, mad_out);
    check(cos_out >= 0.99999 && mad_out < 5e-3f, "L" + std::to_string(l) + " swiglu_limit=10 output parity");
    h = std::move(tr.out);
  }

  // Final RMSNorm + lm_head on last token (pos T-1) vs full 157,184-vocab PyTorch golden!
  std::vector<float> fn_w = load_tensor_f32(ck, "model.norm.weight");
  std::vector<float> h_last(static_cast<size_t>(cfg.hidden));
  rms_norm(h.data() + static_cast<size_t>(T - 1) * static_cast<size_t>(cfg.hidden),
               fn_w.data(), h_last.data(), 1, cfg.hidden, cfg.rms_eps);
  std::vector<float> lm_w = load_tensor_f32(ck, "lm_head.weight");
  std::vector<float> logits(static_cast<size_t>(cfg.vocab), 0.0f);
  linear_f32(h_last.data(), lm_w.data(), logits.data(), 1, cfg.vocab, cfg.hidden, 16);

  auto g_logits = load_npy_f32(golden_dir + "/final_logits_last.npy");
  const double cos_lg = cosine_sim(logits, g_logits);
  const float mad_lg = max_abs_diff(logits, g_logits);
  std::printf("  [parity lm_head 157184] cos=%.8f mad=%.2e\n", cos_lg, mad_lg);
  check(cos_lg >= 0.999999 && mad_lg < 5e-3f, "final norm + lm_head 157184-vocab logit parity");

  // Top-10 token order exact match!
  std::vector<int> ord(static_cast<size_t>(cfg.vocab));
  for (int i = 0; i < cfg.vocab; ++i) ord[static_cast<size_t>(i)] = i;
  std::partial_sort(ord.begin(), ord.begin() + 10, ord.end(),
                    [&](int a, int b) { return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)]; });
  const auto &gt_top10 = meta.get("top10")->arr;
  int top10_ok = 0;
  for (int k = 0; k < 10; ++k) {
    const int gid = static_cast<int>(gt_top10[static_cast<size_t>(k)].get("id")->num);
    if (ord[static_cast<size_t>(k)] == gid) ++top10_ok;
  }
  std::printf("  [parity top-10 tokens] exact_match=%d/10 (top1 id=%d logit=%.4f)\n",
              top10_ok, ord[0], logits[static_cast<size_t>(ord[0])]);
  check(top10_ok == 10, "10/10 exact top-10 lm_head token parity");
}

int main() {
  test_fp8_and_block128();
  test_synthetic_ops();
  test_real_nvme_parity();
  test_real_nvme_l64_l71_and_head_parity();
  std::printf("ling33-host: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
