// Host unit tests for B-Line Dory 2.0 (src/arch/dory2/):
// 1. Config::parse on exact 52-layer NVIDIA-Nemotron-Labs-Dory2.0-4B config
//    (14 prelude + 24xK recurrent + 14 coda, 23 GDP + 23 ReLU^2 MLP + 6 NoPE GQA)
// 2. Architecture registry lookup (open_arch), classify(), and budget() (per_loop vs last_loop)
// 3. Sinusoidal loop conditioning embedding & loop_table_row bijection (14 rows for K=1..4)
// 4. gated_group_rms_norm_f32 (norm_before_gate=False, group_size=384)
// 5. Householder-3 Gated DeltaProduct recurrence (decay on step 0 only, L2Norm eps=1e-6,
//    beta=sigmoid(b) without 2x, readout after step 2 with 1/sqrt(K))
// 6. Q8_0 (g32) and W4_G32 (signed nibble [-7..7]+8, g32) pack/dequant round-trip parity
// 7. Optional live real-weight parity vs PyTorch golden fixture (DORY2_GOLDEN_TEST=1)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "xenithium/arch/dory2/arch.hpp"
#include "xenithium/arch/dory2/config.hpp"
#include "arch/dory2/spill_tag.hpp"
#include "xenithium/arch/dory2/host_model.hpp"
#include "xenithium/arch/nemotron_h/vision_bridge.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"

using namespace xenithium::arch::dory2;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      return 1;                                                                  \
    }                                                                            \
  } while (0)

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

static double kl_div_logits(const std::vector<float> &p_logits, const std::vector<float> &q_logits) {
  const size_t n = p_logits.size();
  double mp = -1e30, mq = -1e30;
  for (size_t i = 0; i < n; ++i) {
    if (p_logits[i] > mp) mp = p_logits[i];
    if (q_logits[i] > mq) mq = q_logits[i];
  }
  double zp = 0.0, zq = 0.0;
  for (size_t i = 0; i < n; ++i) {
    zp += std::exp(static_cast<double>(p_logits[i]) - mp);
    zq += std::exp(static_cast<double>(q_logits[i]) - mq);
  }
  const double lzp = std::log(zp), lzq = std::log(zq);
  double kl = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double lp = static_cast<double>(p_logits[i]) - mp - lzp;
    const double lq = static_cast<double>(q_logits[i]) - mq - lzq;
    const double p = std::exp(lp);
    if (p > 1e-18) kl += p * (lp - lq);
  }
  return kl;
}

static int argmax_f32(const std::vector<float> &v) {
  int best = 0;
  for (size_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[best]) best = static_cast<int>(i);
  }
  return best;
}

static std::vector<float> read_st_f32(const xenithium::model::Checkpoint &ck, const std::string &name) {
  const auto &ti = ck.at(name);
  const auto &sh = ck.shards().at(ti.shard);
  std::ifstream in(sh.path, std::ios::binary);
  in.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
  std::vector<float> out(static_cast<size_t>(ti.numel()));
  in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(ti.bytes));
  return out;
}

static int test_config_and_arch() {
  const std::string tmp = "/tmp/xenithium_test_dory2_cfg";
  std::filesystem::create_directories(tmp);
  const std::string cfg_json = R"({
    "architectures": ["Dory2ForCausalLM"],
    "model_type": "dory2",
    "vocab_size": 131072,
    "hidden_size": 3072,
    "tie_word_embeddings": false,
    "rms_norm_eps": 1e-05,
    "max_position_embeddings": 262144,
    "bos_token_id": 1,
    "eos_token_id": 11,
    "pad_token_id": 11,
    "num_hidden_layers": 52,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 12288,
    "hidden_act": "relu2",
    "linear_num_value_heads": 96,
    "linear_value_head_dim": 32,
    "linear_num_key_heads": 8,
    "linear_key_head_dim": 64,
    "linear_conv_kernel_dim": 4,
    "linear_num_householder": 3,
    "n_input_layers": 14,
    "n_recurrent_layers": 24,
    "n_output_layers": 14,
    "n_recurrent_loops": 4,
    "loop_conditioning_hidden_size": 256,
    "loop_conditioning_max_loops": 4,
    "loop_adapter_rank": 256,
    "loop_input_mixing": true,
    "layer_types": [
      "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
      "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
      "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
      "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
      "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
      "linear_attention","mlp","linear_attention","mlp","linear_attention","mlp","linear_attention",
      "full_attention","mlp","linear_attention","mlp","linear_attention","mlp","linear_attention",
      "mlp","linear_attention","mlp"
    ]
  })";
  {
    std::ofstream f(tmp + "/config.json");
    f << cfg_json;
  }

  const auto mc = xenithium::model::ModelConfig::load(tmp);
  CHECK(Config::matches(mc));
  const auto c = Config::parse(mc);
  CHECK(c.hidden == 3072);
  CHECK(c.layers == 52);
  CHECK(c.n_gdp == 23);
  CHECK(c.n_mlp == 23);
  CHECK(c.n_attn == 6);
  CHECK(c.n_rec_gdp == 11);
  CHECK(c.n_rec_attn == 3);
  CHECK(c.gdp_key_dim() == 512);
  CHECK(c.gdp_value_dim() == 3072);
  CHECK(c.gdp_conv_dim() == 11264);
  CHECK(c.gdp_norm_group_size() == 384);
  CHECK(c.effective_layers(1) == 52);
  CHECK(c.effective_layers(2) == 76);
  CHECK(c.effective_layers(4) == 124);
  CHECK(c.total_gdp_state_slots(4) == 56);
  CHECK(c.total_attn_kv_slots(4, KvMode::per_loop) == 15);
  CHECK(c.total_attn_kv_slots(4, KvMode::last_loop) == 6);
  CHECK(c.loop_table_rows() == 14);
  CHECK(Config::loop_table_row(1, 0) == 0);
  CHECK(Config::loop_table_row(1, 1) == 1);
  CHECK(Config::loop_table_row(2, 0) == 2);
  CHECK(Config::loop_table_row(4, 4) == 13);
  CHECK(!c.is_conditioned(13));
  CHECK(c.is_conditioned(14));
  CHECK(c.is_conditioned(38));
  CHECK(c.is_conditioned(51));

  // Verify registry open_arch + classify
  auto arch = xenithium::model::open_arch(mc);
  CHECK(arch->id() == "dory2");
  CHECK(arch->classify("model.embed_tokens.weight").comp == xenithium::model::Component::embedding);
  CHECK(arch->classify("lm_head.weight").comp == xenithium::model::Component::lm_head);
  CHECK(arch->classify("model.layers.14.loop_conditioning.beta_head.weight").comp ==
        xenithium::model::Component::hyper_connection);
  CHECK(arch->classify("model.layers.1.mixer.up_proj.weight").comp == xenithium::model::Component::dense_mlp);
  CHECK(arch->classify("model.layers.0.mixer.conv1d.weight").comp == xenithium::model::Component::linear_attention);
  CHECK(arch->classify("model.layers.5.mixer.o_proj.weight").comp == xenithium::model::Component::attention);

  std::filesystem::remove_all(tmp);
  std::printf("[PASS] test_config_and_arch\n");
  return 0;
}

static int test_math_primitives() {
  // 1. Sinusoidal embedding check
  std::vector<float> emb;
  sinusoidal_embedding(0.25f, 256, emb);
  CHECK(emb.size() == 256);
  CHECK(std::fabs(emb[0] - round_bf16(std::cos(25.0f))) < 1e-6f);
  CHECK(std::fabs(emb[128] - round_bf16(std::sin(25.0f))) < 1e-6f);

  // 2. gated_group_rms_norm_f32 (norm_before_gate=False)
  const int D = 768, G = 384;
  std::vector<float> x(D), z(D), w(D), out(D);
  for (int i = 0; i < D; ++i) {
    x[i] = 0.01f * static_cast<float>((i % 19) - 9);
    z[i] = 0.05f * static_cast<float>((i % 13) - 6);
    w[i] = 1.0f + 0.002f * static_cast<float>(i % 7);
  }
  gated_group_rms_norm_f32(x.data(), z.data(), w.data(), out.data(), D, G, 1e-5f);
  // Independently verify group 0
  double ss0 = 0.0;
  std::vector<double> y0(G);
  for (int i = 0; i < G; ++i) {
    y0[i] = x[i] * (z[i] / (1.0 + std::exp(-z[i])));
    ss0 += y0[i] * y0[i];
  }
  const double rstd0 = 1.0 / std::sqrt(ss0 / G + 1e-5);
  for (int i = 0; i < G; ++i) {
    const float ref = round_bf16(static_cast<float>(y0[i] * rstd0 * w[i]));
    CHECK(std::fabs(out[i] - ref) <= 1e-5f);
  }

  // 3. Householder-3 GDP exact step verification (small M=3, H=1, HV=2, K=4, V=2)
  const int M = 3, H = 1, HV = 2, K = 4, V = 2;
  const int conv_dim = M * HV * V + (M + 1) * H * K;
  std::vector<float> conv_row(conv_dim);
  for (int i = 0; i < conv_dim; ++i) conv_row[i] = 0.1f * static_cast<float>((i % 7) - 3);
  std::vector<float> b_row = {0.2f, -0.3f, 0.5f, 0.1f, -0.4f, 0.7f};
  std::vector<float> a_row = {0.3f, -0.2f};
  std::vector<float> A_log = {-0.5f, -0.1f};
  std::vector<float> dt_bias = {0.2f, 0.4f};
  std::vector<float> ssm(HV * V * K, 0.0f);
  std::vector<float> out_row(HV * V, 0.0f);
  gdp_recurrence_token(conv_row.data(), b_row.data(), a_row.data(), A_log.data(), dt_bias.data(),
                       ssm.data(), out_row.data(), M, H, HV, K, V);
  // Check non-zero finite outputs & states
  double s_norm = 0.0, o_norm = 0.0;
  for (float v : ssm) { CHECK(std::isfinite(v)); s_norm += v * v; }
  for (float v : out_row) { CHECK(std::isfinite(v)); o_norm += v * v; }
  CHECK(s_norm > 1e-4 && o_norm > 1e-6);

  // 4. Q8_0 and W4_G32 round-trip dequant check
  const int cols = 64;
  std::vector<float> src(cols);
  for (int i = 0; i < cols; ++i) src[i] = std::sin(0.17f * i) * (i < 32 ? 1.5f : 0.25f);
  std::vector<int8_t> q8(cols);
  std::vector<uint8_t> w4(cols / 2);
  std::vector<uint16_t> s8(cols / 32), s4(cols / 32);
  for (int g = 0; g < cols / 32; ++g) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[g * 32 + i]));
    s8[g] = f32_to_bf16_bits(amax / 127.0f);
    s4[g] = f32_to_bf16_bits(amax / 7.0f);
    const float sc8 = bf16_bits_to_f32(s8[g]);
    const float sc4 = bf16_bits_to_f32(s4[g]);
    for (int i = 0; i < 32; ++i) {
      q8[g * 32 + i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(src[g * 32 + i] / sc8)), -127, 127));
    }
    for (int j = 0; j < 16; ++j) {
      const int v0 = std::clamp(static_cast<int>(std::lround(src[g * 32 + 2 * j] / sc4)), -7, 7) + 8;
      const int v1 = std::clamp(static_cast<int>(std::lround(src[g * 32 + 2 * j + 1] / sc4)), -7, 7) + 8;
      w4[g * 16 + j] = static_cast<uint8_t>((v0 & 0xF) | ((v1 & 0xF) << 4));
    }
  }
  std::vector<float> d8(cols), d4(cols);
  dequant_q8_0_row(q8.data(), s8.data(), d8.data(), cols);
  dequant_w4_g32_row(w4.data(), s4.data(), d4.data(), cols);
  CHECK(cosine_sim(src, d8) > 0.9999);
  CHECK(cosine_sim(src, d4) > 0.995);

  std::printf("[PASS] test_math_primitives (q8_cos=%.6f w4_cos=%.6f)\n", cosine_sim(src, d8), cosine_sim(src, d4));
  return 0;
}

static int test_golden_real_weights() {
  const char *env = std::getenv("DORY2_GOLDEN_TEST");
  if (!env || std::string(env) != "1") {
    std::printf("[SKIP] test_golden_real_weights (set DORY2_GOLDEN_TEST=1 to run live real-weight parity)\n");
    return 0;
  }
  const std::string ref_dir = "/mnt/nas/dory2-4b/ref";
  const auto ref_ck = xenithium::model::Checkpoint::open(ref_dir, false);
  // Prompt IDs for "The capital of France is" — read dynamically from golden_dory2_ref.json
  const auto gj_str = xenithium::model::read_text_file(ref_dir + "/golden_dory2_ref.json");
  xenithium::json::Value gj;
  CHECK(xenithium::json::parse(gj_str, gj));
  std::vector<int> prompt_ids;
  const auto *pids = gj.get_array("prompt_ids");
  CHECK(pids != nullptr);
  for (const auto &v : pids->arr) prompt_ids.push_back(static_cast<int>(std::llround(v.num)));

  struct Case {
    std::string label;
    std::string dir;
    double min_cos;
    double max_kl;
    bool check_taps;
  };
  std::vector<Case> cases = {
      {"BF16", "/mnt/nas/dory2-4b/src-hf", 0.9995, 0.005, true},
      {"Q8_0", "/mnt/nas/dory2-4b/packs/Q8_0", 0.9990, 0.025, false},
      {"W4_G32-Q8", "/mnt/nas/dory2-4b/packs/W4_G32-Q8", 0.97, 0.35, false},
  };

  for (const auto &cs : cases) {
    if (!std::filesystem::exists(cs.dir)) continue;
    const auto model = HostModel::load(cs.dir);
    // Validate checkpoint via Arch::validate
    const auto mc = xenithium::model::ModelConfig::load(cs.dir);
    const auto ck = xenithium::model::Checkpoint::open(cs.dir, false);
    auto arch = xenithium::model::open_arch(mc);
    const auto errs = arch->validate(ck, nullptr);
    CHECK(errs.empty());

    struct RunSpec { int k; KvMode mode; std::string tag; };
    std::vector<RunSpec> runs = {
        {1, KvMode::per_loop, "k1_per_loop"},
        {2, KvMode::per_loop, "k2_per_loop"},
        {4, KvMode::per_loop, "k4_per_loop"},
        {4, KvMode::last_loop, "k4_last_loop"},
    };
    for (const auto &rs : runs) {
      HostState st;
      st.reset(rs.k, rs.mode);
      HostTaps taps;
      const auto logits = model.forward(prompt_ids, st, 0, rs.k, cs.check_taps ? &taps : nullptr);
      const auto ref_logits = read_st_f32(ref_ck, rs.tag + "__logits_full");
      const double cos = cosine_sim(logits, ref_logits);
      const double kl = kl_div_logits(ref_logits, logits);
      const int top1 = argmax_f32(logits);
      const int ref_top1 = argmax_f32(ref_logits);
      std::printf("[%s | %s] cos=%.6f kl=%.6f top1=%d (ref=%d)\n",
                  cs.label.c_str(), rs.tag.c_str(), cos, kl, top1, ref_top1);
      CHECK(cos >= cs.min_cos);
      CHECK(kl <= cs.max_kl);
      if (cs.label != "W4_G32-Q8") CHECK(top1 == ref_top1);
      if (cs.check_taps) {
        const double c_l0 = cosine_sim(taps.after_L0, read_st_f32(ref_ck, rs.tag + "__after_L0"));
        const double c_l5 = cosine_sim(taps.after_L5, read_st_f32(ref_ck, rs.tag + "__after_L5"));
        const double c_l13 = cosine_sim(taps.after_L13, read_st_f32(ref_ck, rs.tag + "__after_L13"));
        const double c_nf = cosine_sim(taps.after_norm_f, read_st_f32(ref_ck, rs.tag + "__after_norm_f"));
        std::printf("   taps cos: L0=%.6f L5=%.6f L13=%.6f norm_f=%.6f\n", c_l0, c_l5, c_l13, c_nf);
        CHECK(c_l0 > 0.9999 && c_l5 > 0.9999 && c_l13 > 0.9999 && c_nf > 0.9990);
      }
      // Step-1 incremental decode parity on k4_per_loop
      if (rs.tag == "k4_per_loop") {
        const auto l1 = model.forward({ref_top1}, st, static_cast<int>(prompt_ids.size()), rs.k, nullptr);
        const int s1_top1 = argmax_f32(l1);
        const auto *runs_obj = gj.get_object("runs");
        CHECK(runs_obj != nullptr);
        const auto *run_obj = runs_obj->get_object(rs.tag);
        CHECK(run_obj != nullptr);
        const auto *gen_arr = run_obj->get_array("gen_ids");
        CHECK(gen_arr != nullptr && gen_arr->arr.size() >= 2);
        const int ref_s1 = static_cast<int>(std::llround(gen_arr->arr[1].num));
        std::printf("   step-1 decode top1=%d (ref=%d)\n", s1_top1, ref_s1);
        if (cs.label != "W4_G32-Q8") CHECK(s1_top1 == ref_s1);
      }
    }
  }
  std::printf("[PASS] test_golden_real_weights\n");
  return 0;
}


static int test_exact_numerics_and_bounds() {
  // 1. Exact closed-form analytical Householder-3 GDP check (M=3, H=1, HV=1, K=2, V=1):
  //    Pick A_log=0 -> neg_A=-1; a=0, dt_bias=0 -> softplus(0)=ln(2) -> decay=exp(-ln(2))=0.5
  //    Initial S=[2.0, 0.0] -> after decay S=[1.0, 0.0]
  //    Substep 0: k0=[1,0] (norm=1/sqrt(1+1e-6)), v0=3.0, b0=0 -> beta=0.5
  //      pred = 1.0*k0[0], delta = (3.0 - pred)*0.5, S[0] += delta*k0[0] -> ~2.0
  //    Substep 1: k1=[0,1], v1=4.0, b1=0 -> beta=0.5 -> S[1] ~ 2.0
  //    Substep 2: k2=[1,0], v2=2.0, b2=0 -> beta=0.5 -> S[0] stays ~2.0
  //    Readout q=[1,0] * (1/sqrt(2)) -> out ~ 2.0 / sqrt(2) = 1.41421356
  std::vector<float> conv_row = {
      3.0f, 4.0f, 2.0f,         // v0, v1, v2 (3 * 1)
      1.0f, 0.0f,               // k0
      0.0f, 1.0f,               // k1
      1.0f, 0.0f,               // k2
      1.0f, 0.0f                // q
  };
  std::vector<float> b_row = {0.0f, 0.0f, 0.0f};
  std::vector<float> a_row = {0.0f};
  std::vector<float> A_log = {0.0f};
  std::vector<float> dt_bias = {0.0f};
  std::vector<float> ssm = {2.0f, 0.0f};
  std::vector<float> out_row(1, 0.0f);
  gdp_recurrence_token(conv_row.data(), b_row.data(), a_row.data(), A_log.data(), dt_bias.data(),
                       ssm.data(), out_row.data(), 3, 1, 1, 2, 1);
  CHECK(std::fabs(ssm[0] - 2.0f) < 1e-4f);
  CHECK(std::fabs(ssm[1] - 2.0f) < 1e-4f);
  CHECK(std::fabs(out_row[0] - round_bf16(std::sqrt(2.0f))) < 1e-3f);

  // 2. StateUpdate + LoopSeam exact formula check (step 0 prior=1.0 vs step 1 prior=0.0)
  const float state0 = 1.0f, x_out = 5.0f, logit = 0.0f, base_alpha_raw = 0.0f;
  const float beta = (1.0f / (1.0f + std::exp(-logit))) * std::log1p(std::exp(base_alpha_raw));
  const float ns = state0 + beta * (x_out - state0);
  const float exit0 = state0 + (1.0f + 0.0f) * (ns - state0);  // step 0: prior=1.0 -> full update
  const float exit1 = state0 + (0.0f + 0.0f) * (ns - state0);  // step > 0: prior=0.0 -> identity if gate=0
  CHECK(std::fabs(exit0 - (1.0f + 2.0f * std::log(2.0f))) < 1e-5f);
  CHECK(std::fabs(exit1 - state0) < 1e-6f);

  // 3. Negative bounds check on Config::parse (reject conv_w < 2 and householder < 1)
  const std::string tmp = "/tmp/xenithium_test_dory2_bad";
  std::filesystem::create_directories(tmp);
  const std::string bad_json = R"({
    "model_type": "dory2", "vocab_size": 128, "hidden_size": 64, "num_hidden_layers": 3,
    "n_input_layers": 1, "n_recurrent_layers": 1, "n_output_layers": 1,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    "intermediate_size": 64, "linear_num_key_heads": 2, "linear_key_head_dim": 16,
    "linear_num_value_heads": 4, "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 1, "linear_num_householder": 3,
    "layer_types": ["linear_attention", "mlp", "full_attention"]
  })";
  { std::ofstream f(tmp + "/config.json"); f << bad_json; }
  bool threw = false;
  try {
    const auto mc = xenithium::model::ModelConfig::load(tmp);
    (void)Config::parse(mc);
  } catch (const std::exception &) {
    threw = true;
  }
  std::filesystem::remove_all(tmp);
  CHECK(threw);
  std::printf("[PASS] test_exact_numerics_and_bounds\n");
  return 0;
}


static int test_vnni2_dpas_pack_parity() {
  // Verify exact DPAS VNNI-2 group-32 packed GEMM matches linear_host() for Q8_0, W4_G32, and BF16.
  const int M = 5, N = 48, K = 96;
  const int ntiles = N / 16, ng = K / 32;
  std::vector<float> x(static_cast<size_t>(M) * K);
  for (int i = 0; i < M * K; ++i) x[i] = round_bf16(0.13f * std::sin(0.31f * i) + 0.05f * std::cos(0.17f * i));

  // Build Q8_0, W4_G32, BF16 HostMatrix
  HostMatrix mq8, mw4, mbf;
  mq8.fmt = WeightFormat::q8_0; mq8.rows = N; mq8.cols = K; mq8.q8.resize(N * K); mq8.scale.resize(N * ng);
  mw4.fmt = WeightFormat::w4_g32; mw4.rows = N; mw4.cols = K; mw4.w4.resize(N * (K / 2)); mw4.scale.resize(N * ng);
  mbf.fmt = WeightFormat::bf16; mbf.rows = N; mbf.cols = K; mbf.bf16.resize(N * K);
  for (int r = 0; r < N; ++r) {
    for (int g = 0; g < ng; ++g) {
      mq8.scale[r * ng + g] = f32_to_bf16_bits(0.01f + 0.003f * ((r + g) % 9));
      mw4.scale[r * ng + g] = f32_to_bf16_bits(0.05f + 0.01f * ((r * 3 + g) % 7));
      for (int c = 0; c < 32; ++c) {
        const int idx = r * K + g * 32 + c;
        mq8.q8[idx] = static_cast<int8_t>(((r * 17 + g * 31 + c * 7) % 251) - 125);
        mbf.bf16[idx] = f32_to_bf16_bits(0.02f * static_cast<float>(((r + c * 5 + g) % 23) - 11));
      }
      for (int j = 0; j < 16; ++j) {
        const uint8_t lo = static_cast<uint8_t>(((r * 5 + g * 3 + j) % 15) + 1);
        const uint8_t hi = static_cast<uint8_t>(((r * 7 + g * 11 + j * 2) % 15) + 1);
        mw4.w4[r * (K / 2) + g * 16 + j] = static_cast<uint8_t>((lo & 0xFu) | ((hi & 0xFu) << 4));
      }
    }
  }

  std::vector<float> ref_q8(M * N), ref_w4(M * N), ref_bf(M * N);
  linear_host(mq8, nullptr, x.data(), ref_q8.data(), M);
  linear_host(mw4, nullptr, x.data(), ref_w4.data(), M);
  linear_host(mbf, nullptr, x.data(), ref_bf.data(), M);

  std::vector<int8_t> q8p; std::vector<uint16_t> s8p;
  pack_dory2_q8_vnni(mq8.q8.data(), mq8.scale.data(), N, K, q8p, s8p);
  std::vector<uint8_t> w4p; std::vector<uint16_t> s4p;
  pack_dory2_w4_vnni(mw4.w4.data(), mw4.scale.data(), N, K, w4p, s4p);
  std::vector<uint16_t> bfp;
  pack_dory2_bf16_vnni(mbf.bf16.data(), N, K, bfp);

  // Simulate exact hardware DPAS<8, M> VNNI-2 indexing on CPU
  auto run_dpas_sim = [&](int mode) {
    std::vector<float> out(M * N, 0.0f);
    for (int t = 0; t < ntiles; ++t) {
      for (int g = 0; g < ng; ++g) {
        const size_t blk = static_cast<size_t>(g) * ntiles + t;
        for (int m = 0; m < M; ++m) {
          for (int lane = 0; lane < 16; ++lane) {
            float gsum = 0.0f;
            for (int j = 0; j < 2; ++j) {
              for (int kp = 0; kp < 8; ++kp) {
                const float a0 = x[m * K + g * 32 + j * 16 + kp * 2 + 0];
                const float a1 = x[m * K + g * 32 + j * 16 + kp * 2 + 1];
                float b0 = 0.0f, b1 = 0.0f;
                if (mode == 0) {
                  const int8_t *bp = q8p.data() + (blk * 2 + j) * 256;
                  b0 = static_cast<float>(bp[kp * 32 + lane * 2 + 0]);
                  b1 = static_cast<float>(bp[kp * 32 + lane * 2 + 1]);
                } else if (mode == 1) {
                  const uint8_t byte = w4p[(blk * 2 + j) * 128 + kp * 16 + lane];
                  b0 = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                  b1 = static_cast<float>(static_cast<int>(byte >> 4) - 8);
                } else {
                  const uint16_t *bp = bfp.data() + (blk * 2 + j) * 256;
                  b0 = bf16_bits_to_f32(bp[kp * 32 + lane * 2 + 0]);
                  b1 = bf16_bits_to_f32(bp[kp * 32 + lane * 2 + 1]);
                }
                gsum += a0 * b0 + a1 * b1;
              }
            }
            if (mode == 0) out[m * N + t * 16 + lane] += gsum * bf16_bits_to_f32(s8p[blk * 16 + lane]);
            else if (mode == 1) out[m * N + t * 16 + lane] += gsum * bf16_bits_to_f32(s4p[blk * 16 + lane]);
            else out[m * N + t * 16 + lane] += gsum;
          }
        }
      }
    }
    return out;
  };

  const auto dq8 = run_dpas_sim(0);
  const auto dw4 = run_dpas_sim(1);
  const auto dbf = run_dpas_sim(2);
  float err_q8 = 0.0f, err_w4 = 0.0f, err_bf = 0.0f;
  for (size_t i = 0; i < ref_q8.size(); ++i) {
    err_q8 = std::max(err_q8, std::fabs(round_bf16(dq8[i]) - ref_q8[i]));
    err_w4 = std::max(err_w4, std::fabs(round_bf16(dw4[i]) - ref_w4[i]));
    err_bf = std::max(err_bf, std::fabs(round_bf16(dbf[i]) - ref_bf[i]));
  }
  CHECK(err_q8 < 1e-4f);
  CHECK(err_w4 < 1e-4f);
  CHECK(err_bf < 1e-5f);
  std::printf("[PASS] test_vnni2_dpas_pack_parity (max_err q8=%.2e w4=%.2e bf16=%.2e)\n", err_q8, err_w4, err_bf);
  return 0;
}


static int test_gdp_wy_chunk8_parity() {
  // Verify Chunk-8 forward-decay WY Householder-3 GDP math against token-by-token recurrence (C=8, M=3, K=64, V=32).
  constexpr int C = 8, M = 3, K = 64, V = 32, U = C * M;
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(K));
  std::vector<float> S_ref(V * K), S_wy(V * K);
  for (int i = 0; i < V * K; ++i) {
    const float v = 0.05f * std::sin(0.13f * i) - 0.03f * std::cos(0.29f * i);
    S_ref[i] = v;
    S_wy[i] = v;
  }
  float g_step[C], G[C], beta[U];
  float k[U][K], q[C][K], v[U][V];
  for (int t = 0; t < C; ++t) {
    g_step[t] = -0.05f - 0.25f * static_cast<float>((t * 3 + 1) % 7) / 7.0f;
    G[t] = (t == 0 ? 0.0f : G[t - 1]) + g_step[t];
    float sq = 0.0f;
    for (int d = 0; d < K; ++d) {
      q[t][d] = std::sin(0.19f * (t * 64 + d) + 0.5f);
      sq += q[t][d] * q[t][d];
    }
    const float invq = q_scale / std::sqrt(sq + 1e-6f);
    for (int d = 0; d < K; ++d) q[t][d] *= invq;
    for (int s = 0; s < M; ++s) {
      const int u = t * M + s;
      beta[u] = 0.15f + 0.65f * static_cast<float>((u * 5 + 2) % 11) / 11.0f;
      float sk = 0.0f;
      for (int d = 0; d < K; ++d) {
        k[u][d] = std::cos(0.23f * (u * 64 + d) - 0.3f);
        sk += k[u][d] * k[u][d];
      }
      const float invk = 1.0f / std::sqrt(sk + 1e-6f);
      for (int d = 0; d < K; ++d) k[u][d] *= invk;
      for (int vr = 0; vr < V; ++vr) v[u][vr] = 0.4f * std::sin(0.37f * (u * 32 + vr));
    }
  }

  // Token-by-token reference
  float out_ref[C][V];
  for (int t = 0; t < C; ++t) {
    const float dec = std::exp(g_step[t]);
    for (int i = 0; i < V * K; ++i) S_ref[i] *= dec;
    for (int s = 0; s < M; ++s) {
      const int u = t * M + s;
      for (int vr = 0; vr < V; ++vr) {
        float pred = 0.0f;
        for (int d = 0; d < K; ++d) pred += S_ref[vr * K + d] * k[u][d];
        const float del = beta[u] * (v[u][vr] - pred);
        for (int d = 0; d < K; ++d) S_ref[vr * K + d] += del * k[u][d];
      }
    }
    for (int vr = 0; vr < V; ++vr) {
      float acc = 0.0f;
      for (int d = 0; d < K; ++d) acc += S_ref[vr * K + d] * q[t][d];
      out_ref[t][vr] = acc;
    }
  }

  // Forward-decay WY Chunk-8
  float A[U][U] = {}, T[U][U] = {};
  for (int u = 0; u < U; ++u) {
    T[u][u] = 1.0f;
    for (int j = 0; j < u; ++j) {
      float dot = 0.0f;
      for (int d = 0; d < K; ++d) dot += k[u][d] * k[j][d];
      A[u][j] = beta[u] * std::exp(G[u / 3] - G[j / 3]) * dot;
    }
  }
  for (int u = 1; u < U; ++u) {
    for (int j = 0; j < u; ++j) {
      float acc = 0.0f;
      for (int r = j; r < u; ++r) acc += A[u][r] * T[r][j];
      T[u][j] = -acc;
    }
  }
  float U_mat[V][U] = {}, W[U][K] = {}, Delta[V][U] = {};
  for (int vr = 0; vr < V; ++vr) {
    for (int u = 0; u < U; ++u) {
      float acc = 0.0f;
      for (int j = 0; j <= u; ++j) acc += T[u][j] * beta[j] * v[j][vr];
      U_mat[vr][u] = acc;
    }
  }
  for (int u = 0; u < U; ++u) {
    for (int d = 0; d < K; ++d) {
      float acc = 0.0f;
      for (int j = 0; j <= u; ++j) acc += T[u][j] * beta[j] * std::exp(G[j / 3]) * k[j][d];
      W[u][d] = acc;
    }
  }
  for (int vr = 0; vr < V; ++vr) {
    for (int u = 0; u < U; ++u) {
      float p = 0.0f;
      for (int d = 0; d < K; ++d) p += S_wy[vr * K + d] * W[u][d];
      Delta[vr][u] = U_mat[vr][u] - p;
    }
  }
  float out_wy[C][V] = {};
  for (int t = 0; t < C; ++t) {
    const float gfac = std::exp(G[t]);
    for (int vr = 0; vr < V; ++vr) {
      float acc = 0.0f;
      for (int d = 0; d < K; ++d) acc += S_wy[vr * K + d] * (gfac * q[t][d]);
      for (int u = 0; u <= t * 3 + 2; ++u) {
        float dot = 0.0f;
        for (int d = 0; d < K; ++d) dot += q[t][d] * k[u][d];
        acc += Delta[vr][u] * (std::exp(G[t] - G[u / 3]) * dot);
      }
      out_wy[t][vr] = acc;
    }
  }
  const float g_end = std::exp(G[C - 1]);
  for (int vr = 0; vr < V; ++vr) {
    for (int d = 0; d < K; ++d) {
      float acc = g_end * S_wy[vr * K + d];
      for (int u = 0; u < U; ++u) acc += Delta[vr][u] * (std::exp(G[C - 1] - G[u / 3]) * k[u][d]);
      S_wy[vr * K + d] = acc;
    }
  }
  float err_o = 0.0f, err_s = 0.0f;
  for (int t = 0; t < C; ++t) for (int vr = 0; vr < V; ++vr) err_o = std::max(err_o, std::fabs(out_wy[t][vr] - out_ref[t][vr]));
  for (int i = 0; i < V * K; ++i) err_s = std::max(err_s, std::fabs(S_wy[i] - S_ref[i]));
  CHECK(err_o < 1e-5f);
  CHECK(err_s < 1e-5f);
  std::printf("[PASS] test_gdp_wy_chunk8_parity (out_err=%.2e state_err=%.2e)\n", err_o, err_s);
  return 0;
}

static int test_dory2_post_vision_v3() {
  namespace fs = std::filesystem;
  using namespace xenithium::arch::nemotron_h;

  struct StRec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
  };
  auto make_f32 = [](int n, float scale, int seed) {
    std::vector<float> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = scale * std::sin(0.19f * static_cast<float>(i + seed));
    return v;
  };
  auto make_bf16 = [](int n, float scale, int seed) {
    std::vector<uint16_t> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      v[static_cast<size_t>(i)] = f32_to_bf16_bits(scale * std::sin(0.17f * static_cast<float>(i + seed)));
    }
    return v;
  };
  auto add_f32 = [](std::vector<StRec> &ts, const std::string &name, std::vector<int64_t> sh, const std::vector<float> &v) {
    StRec r{name, "F32", std::move(sh), std::vector<uint8_t>(v.size() * 4)};
    std::memcpy(r.bytes.data(), v.data(), r.bytes.size());
    ts.push_back(std::move(r));
  };
  auto add_bf16 = [](std::vector<StRec> &ts, const std::string &name, std::vector<int64_t> sh, const std::vector<uint16_t> &v) {
    StRec r{name, "BF16", std::move(sh), std::vector<uint8_t>(v.size() * 2)};
    std::memcpy(r.bytes.data(), v.data(), r.bytes.size());
    ts.push_back(std::move(r));
  };
  auto write_st = [](const fs::path &p, const std::vector<StRec> &ts) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
      if (i) hdr += ",";
      hdr += "\"" + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[";
      for (size_t j = 0; j < ts[i].shape.size(); ++j) {
        if (j) hdr += ",";
        hdr += std::to_string(ts[i].shape[j]);
      }
      const uint64_t end = off + ts[i].bytes.size();
      hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
      off = end;
    }
    hdr += "}";
    const uint64_t hlen = hdr.size();
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&hlen), 8);
    out.write(hdr.data(), static_cast<std::streamsize>(hlen));
    for (const auto &t : ts) out.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
  };

  const fs::path tmp_dir = "/tmp/xenithium_test_dory2_postvis_v3";
  fs::remove_all(tmp_dir);
  const fs::path vg_dir = tmp_dir / "Vision-Graft";
  fs::create_directories(vg_dir);

  const int Nlayers = 2, Vlayers = 1, I = 64, Dv = 16, Vh = 4, Vff = 24, D = 32, Dc = 16, Nh = 4, Dff = 20, P = 16;
  {
    std::ofstream cf(vg_dir / "config.json");
    cf << "{\"architecture\":\"Dory2PostVisionGraft\",\"version\":\"3.0\","
       << "\"n_layers\":" << Nlayers << ",\"vis_layers\":" << Vlayers
       << ",\"in_dim\":" << I << ",\"d_vis\":" << Dv << ",\"vis_heads\":" << Vh
       << ",\"vis_ff\":" << Vff << ",\"d_model\":" << D << ",\"d_dec\":" << Dc
       << ",\"n_heads\":" << Nh << ",\"d_ff\":" << Dff << ",\"pos_dim\":" << P
       << ",\"vit_downsample_r\":2,\"causal_self_attn\":true}\n";
  }
  std::vector<StRec> ts;
  add_f32(ts, "vis_mean", {I}, make_f32(I, 0.25f, 11));
  add_bf16(ts, "vis_in_ln.weight", {I}, make_bf16(I, 1.0f, 12));
  add_bf16(ts, "vis_in_ln.bias", {I}, make_bf16(I, 0.1f, 13));
  add_bf16(ts, "vis_in_proj.weight", {Dv, I}, make_bf16(Dv * I, 0.15f, 14));
  add_bf16(ts, "pos_proj.weight", {Dv, P}, make_bf16(Dv * P, 0.08f, 15));
  for (int ml = 0; ml < Vlayers; ++ml) {
    const std::string p = "vis_mixer." + std::to_string(ml) + ".";
    const int s = 30 + ml * 10;
    add_bf16(ts, p + "norm1.weight", {Dv}, make_bf16(Dv, 1.0f, s + 1));
    add_bf16(ts, p + "qkv.weight", {3 * Dv, Dv}, make_bf16(3 * Dv * Dv, 0.12f, s + 2));
    add_bf16(ts, p + "proj.weight", {Dv, Dv}, make_bf16(Dv * Dv, 0.12f, s + 3));
    add_bf16(ts, p + "norm2.weight", {Dv}, make_bf16(Dv, 1.0f, s + 4));
    add_bf16(ts, p + "gate_proj.weight", {Vff, Dv}, make_bf16(Vff * Dv, 0.12f, s + 5));
    add_bf16(ts, p + "up_proj.weight", {Vff, Dv}, make_bf16(Vff * Dv, 0.12f, s + 6));
    add_bf16(ts, p + "down_proj.weight", {Dv, Vff}, make_bf16(Dv * Vff, 0.12f, s + 7));
  }
  add_bf16(ts, "h_in_norm.weight", {D}, make_bf16(D, 1.0f, 60));
  add_bf16(ts, "h_in_proj.weight", {Dc, D}, make_bf16(Dc * D, 0.12f, 61));
  for (int b = 0; b < Nlayers; ++b) {
    const std::string p = "blocks." + std::to_string(b) + ".";
    const int s = 80 + b * 20;
    add_bf16(ts, p + "sa_norm.weight", {Dc}, make_bf16(Dc, 1.0f, s + 1));
    add_bf16(ts, p + "sa_qkv.weight", {3 * Dc, Dc}, make_bf16(3 * Dc * Dc, 0.12f, s + 2));
    add_bf16(ts, p + "sa_proj.weight", {Dc, Dc}, make_bf16(Dc * Dc, 0.12f, s + 3));
    add_bf16(ts, p + "ca_q_norm.weight", {Dc}, make_bf16(Dc, 1.0f, s + 4));
    add_bf16(ts, p + "ca_kv_norm.weight", {Dv}, make_bf16(Dv, 1.0f, s + 5));
    add_bf16(ts, p + "ca_q.weight", {Dc, Dc}, make_bf16(Dc * Dc, 0.12f, s + 6));
    add_bf16(ts, p + "ca_k.weight", {Dc, Dv}, make_bf16(Dc * Dv, 0.12f, s + 7));
    add_bf16(ts, p + "ca_v.weight", {Dc, Dv}, make_bf16(Dc * Dv, 0.12f, s + 8));
    add_bf16(ts, p + "ca_o.weight", {Dc, Dc}, make_bf16(Dc * Dc, 0.12f, s + 9));
    add_bf16(ts, p + "ff_norm.weight", {Dc}, make_bf16(Dc, 1.0f, s + 10));
    add_bf16(ts, p + "ff_gate.weight", {Dff, Dc}, make_bf16(Dff * Dc, 0.12f, s + 11));
    add_bf16(ts, p + "ff_up.weight", {Dff, Dc}, make_bf16(Dff * Dc, 0.12f, s + 12));
    add_bf16(ts, p + "ff_down.weight", {Dc, Dff}, make_bf16(Dc * Dff, 0.12f, s + 13));
  }
  add_bf16(ts, "h_out_norm.weight", {Dc}, make_bf16(Dc, 1.0f, 160));
  add_bf16(ts, "h_out_proj.weight", {D, Dc}, make_bf16(D * Dc, 0.12f, 161));
  write_st(vg_dir / "dory2_ds41_vision_graft_v1.safetensors", ts);

  const std::string resolved = resolve_dory2_vision_bridge_file(tmp_dir.string(), "");
  CHECK(resolved == (vg_dir / "dory2_ds41_vision_graft_v1.safetensors").string());

  Cascade3PostVisionGraft g(vg_dir.string(), 4);
  CHECK(g.config().causal_self_attn);
  CHECK(g.config().vit_downsample_r == 2);
  CHECK(g.config().in_dim == I);
  CHECK(g.config().d_model == D);
  CHECK(g.config().d_dec == Dc);

  const auto vis_in = make_bf16(6 * I, 0.5f, 201);
  CachedVisualKV kv;
  g.encode_visual_kv(vis_in.data(), 2, 3, kv);

  const int T = 5;
  const auto h_in = make_bf16(T * D, 0.7f, 202);
  std::vector<uint16_t> out_par(static_cast<size_t>(T) * D);
  g.forward_from_kv(h_in.data(), T, {&kv}, out_par.data(), nullptr);
  CHECK(out_par != h_in);

  PostVisionSaCache sa;
  std::vector<uint16_t> out_step(static_cast<size_t>(T) * D);
  for (int r = 0; r < T; ++r) {
    g.forward_from_kv(h_in.data() + static_cast<size_t>(r) * D, 1, {&kv},
                      out_step.data() + static_cast<size_t>(r) * D, &sa);
  }
  CHECK(sa.len == T);
  CHECK(out_step == out_par);

  // Speculative rollback truncate(2) + re-decode rows 2..4 must match bit-identically
  sa.truncate(2);
  CHECK(sa.len == 2);
  std::vector<uint16_t> out_spec(static_cast<size_t>(T - 2) * D);
  g.forward_from_kv(h_in.data() + static_cast<size_t>(2) * D, T - 2, {&kv}, out_spec.data(), &sa);
  CHECK(sa.len == T);
  for (size_t i = 0; i < out_spec.size(); ++i) CHECK(out_spec[i] == out_par[static_cast<size_t>(2) * D + i]);

  // Text-only bypass must be bit-identical and leave sa_cache untouched
  std::vector<uint16_t> out_bypass(static_cast<size_t>(D), 0);
  g.forward_from_kv(h_in.data(), 1, {}, out_bypass.data(), &sa);
  CHECK(sa.len == T);
  for (int i = 0; i < D; ++i) CHECK(out_bypass[static_cast<size_t>(i)] == h_in[static_cast<size_t>(i)]);

  fs::remove_all(tmp_dir);

  // Optional real PyTorch Dory2PostVisionGraft V3 golden fixture check
  if (const char *fdir = std::getenv("XEN_DORY2_POSTVIS_FIXTURE"); fdir && *fdir) {
    const fs::path fd(fdir);
    const std::string ckpt = resolve_dory2_vision_bridge_file(fd.string(), "");
    Cascade3PostVisionGraft pg(ckpt, 8);
    CHECK(pg.config().causal_self_attn);
    CHECK(pg.config().d_model == 3072);
    CHECK(pg.config().in_dim == 4096);
    CHECK(pg.config().vit_downsample_r == 2);

    auto read_bin_u16 = [](const fs::path &p) {
      std::ifstream f(p, std::ios::binary);
      const size_t n = static_cast<size_t>(fs::file_size(p)) / 2;
      std::vector<uint16_t> v(n);
      f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * 2));
      return v;
    };
    auto read_bin_f32 = [](const fs::path &p) {
      std::ifstream f(p, std::ios::binary);
      const size_t n = static_cast<size_t>(fs::file_size(p)) / 4;
      std::vector<float> v(n);
      f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * 4));
      return v;
    };

    std::ifstream mf(fd / "meta.txt");
    CHECK(mf.good());
    int ht = 0, wt = 0, rows = 0;
    mf >> ht >> wt >> rows;
    const auto vis_in_r = read_bin_u16(fd / "vis_in.bf16");
    const auto h_in_r = read_bin_u16(fd / "h_in.bf16");
    const auto ref_k0 = read_bin_f32(fd / "ref_k0.f32");
    const auto ref_v0 = read_bin_f32(fd / "ref_v0.f32");
    const auto ref_out = read_bin_f32(fd / "ref_out.f32");

    CachedVisualKV rkv;
    pg.encode_visual_kv(vis_in_r.data(), ht, wt, rkv);
    const double cos_k = cosine_sim(rkv.layer_k[0], ref_k0);
    const double cos_v = cosine_sim(rkv.layer_v[0], ref_v0);

    std::vector<uint16_t> got_u16(static_cast<size_t>(rows) * pg.config().d_model);
    pg.forward_from_kv(h_in_r.data(), rows, {&rkv}, got_u16.data());
    std::vector<float> got_f32(got_u16.size());
    for (size_t i = 0; i < got_u16.size(); ++i) got_f32[i] = bf16_bits_to_f32(got_u16[i]);
    const double cos_out = cosine_sim(got_f32, ref_out);
    std::printf("[DORY2 PYTORCH V3 PARITY ht=%d wt=%d rows=%d] cos_k0=%.7f cos_v0=%.7f cos_out=%.7f\n",
                ht, wt, rows, cos_k, cos_v, cos_out);
    CHECK(cos_k >= 0.9999);
    CHECK(cos_v >= 0.9999);
    CHECK(cos_out >= 0.9999);

    PostVisionSaCache rsc;
    const int Dm = pg.config().d_model;
    std::vector<uint16_t> rstep_u16(static_cast<size_t>(rows) * Dm);
    for (int r = 0; r < rows; ++r) {
      pg.forward_from_kv(h_in_r.data() + static_cast<size_t>(r) * Dm, 1, {&rkv},
                         rstep_u16.data() + static_cast<size_t>(r) * Dm, &rsc);
    }
    CHECK(rsc.len == rows);
    CHECK(rstep_u16 == got_u16);
    std::printf("[DORY2 PYTORCH V3 PARITY] step-by-step PostVisionSaCache bit-exact across %d rows!\n", rows);
  }

  std::printf("[PASS] test_dory2_post_vision_v3\n");
  return 0;
}

int test_pr90_vram_fit_and_kv_budget() {
  Config cfg;
  // Default 6-layer last_loop int4 KV: 6 * 8 * 2 * (64 + 16) = 7680 B/tok/slot
  const size_t bpt_i4 = cfg.kv_bytes_per_tok_slot(6, 1);
  const size_t bpt_i8 = cfg.kv_bytes_per_tok_slot(6, 0);
  CHECK(bpt_i4 == 7680u);
  CHECK(bpt_i8 == 12480u);

  // 1. Plenty of free VRAM (24 GiB free): keeps requested 8 slots x 32K untouched
  {
    const auto r = fit_batch(24.0, 1.5, bpt_i4, 16u << 20, 8, 32768);
    CHECK(r.fits && !r.clamped && r.slots == 8 && r.max_ctx == 32768);
  }
  // 2. Tight B580 (3.0 GiB free, 1.5 GiB reserve -> 1.5 GiB avail; 1 slot @ 131072 = ~0.95 GiB):
  //    clamps slots from 8 -> 1 cleanly!
  {
    const auto r = fit_batch(3.0, 1.5, bpt_i4, 32u << 20, 8, 131072);
    CHECK(r.fits && r.clamped && r.slots == 1 && r.max_ctx == 131072);
  }
  // 3. Very tight VRAM (2.0 GiB free, 1.5 GiB reserve -> 0.5 GiB avail; 1 slot @ 262144 needs ~1.9 GiB):
  //    clamps to 1 slot + 256-aligned max_ctx!
  {
    const auto r = fit_batch(2.0, 1.5, bpt_i4, 16u << 20, 4, 262144);
    CHECK(r.fits && r.clamped && r.slots == 1 && r.max_ctx >= 512 && (r.max_ctx % 256) == 0 && r.max_ctx < 262144);
  }
  // 4. Exhausted VRAM (1.0 GiB free < 1.5 GiB reserve): reports fits=false (triggers clean error / draft fallback)
  {
    const auto r = fit_batch(1.0, 1.5, bpt_i4, 16u << 20, 4, 32768);
    CHECK(!r.fits && r.clamped);
  }
  // 5. Sysman unknown (free_gib <= 0): preserves requested options
  {
    const auto r = fit_batch(-1.0, 1.5, bpt_i4, 16u << 20, 8, 65536);
    CHECK(r.fits && !r.clamped && r.slots == 8 && r.max_ctx == 65536);
  }
  std::printf("[PASS] test_pr90_vram_fit_and_kv_budget\n");
  return 0;
}

int test_spill_tag_engram_graft_invalidation() {
  const uint64_t base = 0x123456789abcdef0ull;
  const std::string sha_a(64, 'a');
  const std::string sha_b(64, 'b');
  // 1. Ungrafted or alpha==0 preserves base_tag identically
  CHECK(compute_dory2_spill_tag(base, "", 1.0f, 0.5f, 1) == base);
  CHECK(compute_dory2_spill_tag(base, sha_a, 0.0f, 0.5f, 1) == base);
  // 2. Grafted tag differs from ungrafted and is non-zero & deterministic
  const uint64_t t_l1 = compute_dory2_spill_tag(base, sha_a, 1.0f, 0.5f, 1);
  const uint64_t t_l38 = compute_dory2_spill_tag(base, sha_a, 1.0f, 0.5f, 38);
  CHECK(t_l1 != 0 && t_l1 != base);
  CHECK(t_l38 != 0 && t_l38 != base);
  CHECK(t_l1 == compute_dory2_spill_tag(base, sha_a, 1.0f, 0.5f, 1));
  // 3. Different insertion_layer (Prelude L1 vs Post-Loop Coda L38) invalidates spill_tag
  CHECK(t_l1 != t_l38);
  // 4. Different adapter SHA, alpha, or tau invalidates spill_tag
  CHECK(t_l1 != compute_dory2_spill_tag(base, sha_b, 1.0f, 0.5f, 1));
  CHECK(t_l1 != compute_dory2_spill_tag(base, sha_a, 0.75f, 0.5f, 1));
  CHECK(t_l1 != compute_dory2_spill_tag(base, sha_a, 1.0f, 0.35f, 1));
  std::printf("[PASS] test_spill_tag_engram_graft_invalidation\n");
  return 0;
}

int main() {
  if (test_config_and_arch() != 0) return 1;
  if (test_pr90_vram_fit_and_kv_budget() != 0) return 1;
  if (test_spill_tag_engram_graft_invalidation() != 0) return 1;
  if (test_math_primitives() != 0) return 1;
  if (test_exact_numerics_and_bounds() != 0) return 1;
  if (test_vnni2_dpas_pack_parity() != 0) return 1;
  if (test_gdp_wy_chunk8_parity() != 0) return 1;
  if (test_dory2_post_vision_v3() != 0) return 1;

  if (test_golden_real_weights() != 0) return 1;
  return 0;
}
