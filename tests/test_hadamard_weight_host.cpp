// Host verification for Block-Hadamard pre-rotated weights (bline-quant V3, hadamard_block = 0 | 128 | 256):
// 1) Self-inverse exactness WHT(WHT(x)) == x (< 1e-6) for B=128 & B=256 (in-place, out-of-place, strided).
// 2) Exact inner-product invariance (WHT(x)) @ (WHT(W))^T == x @ W^T (< 1e-5) + real INT4-g128 & Hy41CpuMoePool parity!
// 3) Spiky-outlier (50x spike) INT4-g128 quantization MSE drop proof (> 5x reduction for B=128 & B=256).
// 4) Config metadata parsing + fail-fast guards across qwen38, hy41, and ling33 (default 0 unchanged!).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/hy41/config.hpp"
#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"
#include "xenithium/arch/ling33/config.hpp"
#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/kernels/hadamard.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/util/json.hpp"

namespace K = xenithium::kernels;
namespace json = xenithium::json;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char *name) {
  if (cond) {
    ++g_pass;
    std::printf("  [PASS] %s\n", name);
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s\n", name);
  }
}

uint32_t xorshift32(uint32_t &s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

float rand_f(uint32_t &s, float lo = -1.5f, float hi = 1.5f) {
  const float u = static_cast<float>(xorshift32(s) & 0x00ffffffu) / static_cast<float>(0x01000000u);
  return lo + (hi - lo) * u;
}

struct QuantInt4G128 {
  std::vector<uint32_t> packed;  // [out_dim, in_dim / 8]
  std::vector<uint16_t> scale;   // [out_dim, in_dim / 128] BF16
  std::vector<float> deq;        // [out_dim, in_dim]
};

QuantInt4G128 quantize_int4_g128(const std::vector<float> &w, int out_dim, int in_dim) {
  QuantInt4G128 q;
  const int n_u32 = in_dim / 8;
  const int n_grp = in_dim / 128;
  q.packed.assign(static_cast<size_t>(out_dim) * static_cast<size_t>(n_u32), 0u);
  q.scale.assign(static_cast<size_t>(out_dim) * static_cast<size_t>(n_grp), 0u);
  q.deq.assign(static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim), 0.0f);
  for (int o = 0; o < out_dim; ++o) {
    for (int g = 0; g < n_grp; ++g) {
      float amax = 0.0f;
      for (int k = 0; k < 128; ++k) {
        amax = std::max(amax, std::fabs(w[static_cast<size_t>(o) * static_cast<size_t>(in_dim) + static_cast<size_t>(g * 128 + k)]));
      }
      const float raw_sc = std::max(amax / 7.0f, 1e-6f);
      const uint16_t sc_bf = K::hadamard_detail::f32_to_bf16_rne(raw_sc);
      const float sc = K::hadamard_detail::bf16_to_f32(sc_bf);
      q.scale[static_cast<size_t>(o) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)] = sc_bf;
      const float inv_sc = 1.0f / sc;
      for (int u = 0; u < 16; ++u) {
        uint32_t word = 0u;
        for (int b = 0; b < 8; ++b) {
          const int c = g * 128 + u * 8 + b;
          const float v = w[static_cast<size_t>(o) * static_cast<size_t>(in_dim) + static_cast<size_t>(c)];
          int qi = static_cast<int>(std::nearbyint(v * inv_sc));
          qi = std::clamp(qi, -7, 7);
          word |= (static_cast<uint32_t>(qi + 8) & 0xFu) << (4 * b);
          q.deq[static_cast<size_t>(o) * static_cast<size_t>(in_dim) + static_cast<size_t>(c)] = static_cast<float>(qi) * sc;
        }
        q.packed[static_cast<size_t>(o) * static_cast<size_t>(n_u32) + static_cast<size_t>(g * 16 + u)] = word;
      }
    }
  }
  return q;
}

void test_self_inverse() {
  uint32_t rng = 0x12345678u;
  for (int B : {128, 256}) {
    for (int dim : {512, 1536, 2048}) {
      const int rows = 5;
      const int ld = dim + 32;
      std::vector<float> src(static_cast<size_t>(rows) * static_cast<size_t>(ld), 99.0f);
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < dim; ++c)
          src[static_cast<size_t>(r) * static_cast<size_t>(ld) + static_cast<size_t>(c)] = rand_f(rng, -3.0f, 3.0f);

      std::vector<float> mid(static_cast<size_t>(rows) * static_cast<size_t>(ld), -77.0f);
      K::hadamard_transform_f32(src.data(), mid.data(), rows, dim, B, ld, ld);
      K::hadamard_transform_f32(mid.data(), mid.data(), rows, dim, B, ld, ld);

      float max_abs = 0.0f;
      bool pad_ok = true;
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < dim; ++c) {
          const float d = std::fabs(src[static_cast<size_t>(r) * static_cast<size_t>(ld) + static_cast<size_t>(c)] -
                                    mid[static_cast<size_t>(r) * static_cast<size_t>(ld) + static_cast<size_t>(c)]);
          max_abs = std::max(max_abs, d);
        }
        for (int c = dim; c < ld; ++c) {
          if (mid[static_cast<size_t>(r) * static_cast<size_t>(ld) + static_cast<size_t>(c)] != -77.0f) pad_ok = false;
        }
      }
      char msg[140];
      std::snprintf(msg, sizeof(msg), "WHT(WHT(x)) == x (B=%d, dim=%d, strided) max_abs=%.3g", B, dim, max_abs);
      check(max_abs < 1e-6f && pad_ok, msg);
    }
  }
}

void test_inner_product_and_cpu_moe_parity() {
  uint32_t rng = 0xCAFEBABEu;
  for (int B : {128, 256}) {
    const int rows = 4, Kdim = 512, Ndim = 64;
    std::vector<float> x(static_cast<size_t>(rows) * Kdim);
    std::vector<float> w(static_cast<size_t>(Ndim) * Kdim);
    for (auto &v : x) v = rand_f(rng, -2.0f, 2.0f);
    for (auto &v : w) v = rand_f(rng, -0.8f, 0.8f);

    std::vector<float> x_rot(x.size()), w_rot(w.size());
    K::hadamard_transform_f32(x.data(), x_rot.data(), rows, Kdim, B);
    K::hadamard_rotate_weight_f32(w.data(), w_rot.data(), Ndim, Kdim, B);

    float max_abs = 0.0f;
    for (int r = 0; r < rows; ++r) {
      for (int o = 0; o < Ndim; ++o) {
        double ref = 0.0, rot = 0.0;
        for (int c = 0; c < Kdim; ++c) {
          ref += static_cast<double>(x[static_cast<size_t>(r) * Kdim + c]) *
                 static_cast<double>(w[static_cast<size_t>(o) * Kdim + c]);
          rot += static_cast<double>(x_rot[static_cast<size_t>(r) * Kdim + c]) *
                 static_cast<double>(w_rot[static_cast<size_t>(o) * Kdim + c]);
        }
        max_abs = std::max(max_abs, static_cast<float>(std::fabs(ref - rot)));
      }
    }
    char msg[140];
    std::snprintf(msg, sizeof(msg), "inner-product invariance WHT(x) @ WHT(W)^T == x @ W^T (B=%d) max_abs=%.3g", B, max_abs);
    check(max_abs < 1e-5f, msg);
  }

  // Real INT4-g128 end-to-end Hy41CpuMoePool parity: rotated weights + online hadamard_block == rotated deq oracle!
  for (int B : {128, 256}) {
    const int rows = 2, H = 256, I = 256;
    std::vector<uint16_t> lat_bf16(static_cast<size_t>(rows) * H);
    for (auto &v : lat_bf16) v = K::hadamard_detail::f32_to_bf16_rne(rand_f(rng, -1.0f, 1.0f));

    std::vector<float> gu_w(static_cast<size_t>(2 * I) * H), dn_w(static_cast<size_t>(H) * I);
    for (auto &v : gu_w) v = rand_f(rng, -0.25f, 0.25f);
    for (auto &v : dn_w) v = rand_f(rng, -0.25f, 0.25f);

    std::vector<float> gu_rot(gu_w.size()), dn_rot(dn_w.size());
    K::hadamard_rotate_weight_f32(gu_w.data(), gu_rot.data(), 2 * I, H, B);
    K::hadamard_rotate_weight_f32(dn_w.data(), dn_rot.data(), H, I, B);

    const auto q_gu_rot = quantize_int4_g128(gu_rot, 2 * I, H);
    const auto q_dn_rot = quantize_int4_g128(dn_rot, H, I);

    xenithium::arch::hy41::Hy41CpuMoePool pool(2);
    xenithium::arch::hy41::Hy41CpuExpertJob job;
    job.gu_packed = q_gu_rot.packed.data();
    job.gu_scale_bf16 = q_gu_rot.scale.data();
    job.dn_packed = q_dn_rot.packed.data();
    job.dn_scale_bf16 = q_dn_rot.scale.data();
    const int32_t pos[2] = {0, 1};
    const float wts[2] = {0.6f, 0.4f};
    job.tok_pos = pos;
    job.tok_w = wts;
    job.n_tok = 2;

    std::vector<float> out_pool(static_cast<size_t>(rows) * H, 0.0f);
    pool.execute(rows, H, I, 7.0f, lat_bf16.data(), &job, 1, out_pool.data(), true, B);

    std::vector<uint16_t> lat_rot_bf16(lat_bf16.size());
    K::hadamard_transform_bf16_host(lat_bf16.data(), lat_rot_bf16.data(), rows, H, B);
    std::vector<float> out_ref(static_cast<size_t>(rows) * H, 0.0f);
    for (int t = 0; t < rows; ++t) {
      std::vector<float> act(I, 0.0f);
      for (int i = 0; i < I; ++i) {
        double g = 0.0, u = 0.0;
        for (int c = 0; c < H; ++c) {
          const double xv = static_cast<double>(K::hadamard_detail::bf16_to_f32(lat_rot_bf16[static_cast<size_t>(t) * H + c]));
          g += xv * static_cast<double>(q_gu_rot.deq[static_cast<size_t>(i) * H + c]);
          u += xv * static_cast<double>(q_gu_rot.deq[static_cast<size_t>(i + I) * H + c]);
        }
        const float gc = std::min(static_cast<float>(g), 7.0f);
        const float uc = std::clamp(static_cast<float>(u), -7.0f, 7.0f);
        const float sw = (gc / (1.0f + std::exp(-gc))) * uc;
        act[static_cast<size_t>(i)] = K::hadamard_detail::bf16_to_f32(K::hadamard_detail::f32_to_bf16_rne(sw));
      }
      K::hadamard_transform_f32(act.data(), act.data(), 1, I, B);
      for (int i = 0; i < I; ++i) act[static_cast<size_t>(i)] = K::hadamard_detail::bf16_to_f32(K::hadamard_detail::f32_to_bf16_rne(act[static_cast<size_t>(i)]));
      for (int o = 0; o < H; ++o) {
        double d = 0.0;
        for (int i = 0; i < I; ++i) d += static_cast<double>(act[static_cast<size_t>(i)]) * static_cast<double>(q_dn_rot.deq[static_cast<size_t>(o) * I + i]);
        out_ref[static_cast<size_t>(t) * H + o] = static_cast<float>(d) * wts[t];
      }
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < out_pool.size(); ++i) max_diff = std::max(max_diff, std::fabs(out_pool[i] - out_ref[i]));
    char msg[140];
    std::snprintf(msg, sizeof(msg), "Hy41CpuMoePool rotated INT4-g128 parity (B=%d) max_diff=%.3g", B, max_diff);
    check(max_diff < 1e-4f, msg);
  }
}

void test_spiky_outlier_mse_drop() {
  uint32_t rng = 0x50505050u;
  const int rows = 8, Kdim = 512, Ndim = 64;
  std::vector<float> x(static_cast<size_t>(rows) * Kdim);
  std::vector<float> w(static_cast<size_t>(Ndim) * Kdim);
  for (auto &v : x) v = rand_f(rng, -1.0f, 1.0f);
  for (int o = 0; o < Ndim; ++o) {
    for (int c = 0; c < Kdim; ++c) {
      float v = rand_f(rng, -0.5f, 0.5f);
      if ((c % 128) == (o % 17)) v = ((o & 1) ? 25.0f : -25.0f);
      w[static_cast<size_t>(o) * Kdim + c] = v;
    }
  }

  std::vector<float> y_fp32(static_cast<size_t>(rows) * Ndim, 0.0f);
  for (int r = 0; r < rows; ++r)
    for (int o = 0; o < Ndim; ++o) {
      double acc = 0.0;
      for (int c = 0; c < Kdim; ++c) acc += static_cast<double>(x[static_cast<size_t>(r) * Kdim + c]) * static_cast<double>(w[static_cast<size_t>(o) * Kdim + c]);
      y_fp32[static_cast<size_t>(r) * Ndim + o] = static_cast<float>(acc);
    }

  const auto q_plain = quantize_int4_g128(w, Ndim, Kdim);
  double mse_plain = 0.0;
  for (int r = 0; r < rows; ++r)
    for (int o = 0; o < Ndim; ++o) {
      double acc = 0.0;
      for (int c = 0; c < Kdim; ++c) acc += static_cast<double>(x[static_cast<size_t>(r) * Kdim + c]) * static_cast<double>(q_plain.deq[static_cast<size_t>(o) * Kdim + c]);
      const double e = acc - static_cast<double>(y_fp32[static_cast<size_t>(r) * Ndim + o]);
      mse_plain += e * e;
    }
  mse_plain /= static_cast<double>(rows * Ndim);

  for (int B : {128, 256}) {
    std::vector<float> x_rot(x.size()), w_rot(w.size());
    K::hadamard_transform_f32(x.data(), x_rot.data(), rows, Kdim, B);
    K::hadamard_rotate_weight_f32(w.data(), w_rot.data(), Ndim, Kdim, B);
    const auto q_rot = quantize_int4_g128(w_rot, Ndim, Kdim);

    double mse_rot = 0.0;
    for (int r = 0; r < rows; ++r)
      for (int o = 0; o < Ndim; ++o) {
        double acc = 0.0;
        for (int c = 0; c < Kdim; ++c) acc += static_cast<double>(x_rot[static_cast<size_t>(r) * Kdim + c]) * static_cast<double>(q_rot.deq[static_cast<size_t>(o) * Kdim + c]);
        const double e = acc - static_cast<double>(y_fp32[static_cast<size_t>(r) * Ndim + o]);
        mse_rot += e * e;
      }
    mse_rot /= static_cast<double>(rows * Ndim);
    const double ratio = mse_plain / std::max(mse_rot, 1e-12);
    char msg[160];
    std::snprintf(msg, sizeof(msg), "50x-spike INT4-g128 MSE drop (B=%d): plain=%.4f -> rot=%.4f (%.1fx lower)",
                  B, mse_plain, mse_rot, ratio);
    check(ratio > 5.0, msg);
  }
}

xenithium::model::ModelConfig make_mc(const std::string &js) {
  namespace fs = std::filesystem;
  static int seq = 0;
  const fs::path dir = fs::temp_directory_path() / ("xen_hadamard_test_" + std::to_string(::getpid()) + "_" + std::to_string(++seq));
  fs::create_directories(dir);
  {
    std::ofstream f(dir / "config.json", std::ios::binary);
    f << js;
  }
  auto mc = xenithium::model::ModelConfig::load(dir.string());
  std::error_code ec;
  fs::remove_all(dir, ec);
  return mc;
}

void test_config_parsing_all_3_archs() {
  {
    const std::string base = R"({"model_type":"hy_v4_flash","hidden_size":3072,"moe_hidden_size":1536,"moe_intermediate_size":1536,"num_hidden_layers":2,"layer_types":["sliding_attention","deepseek_sparse_attention"]})";
    auto c0 = xenithium::arch::hy41::Config::parse(make_mc(base));
    check(c0.hadamard_block == 0, "hy41 default hadamard_block == 0 (unrotated packs unchanged)");

    const std::string h128 = R"({"model_type":"hy_v4_flash","hidden_size":3072,"moe_hidden_size":1536,"moe_intermediate_size":1536,"num_hidden_layers":2,"quantization_config":{"hadamard_block":128}})";
    auto c128 = xenithium::arch::hy41::Config::parse(make_mc(h128));
    check(c128.hadamard_block == 128, "hy41 quantization_config.hadamard_block=128 parsed");

    const std::string h256 = R"({"model_type":"hy_v4_flash","hidden_size":3072,"moe_hidden_size":1536,"moe_intermediate_size":1536,"num_hidden_layers":2,"hadamard_block":256})";
    auto c256 = xenithium::arch::hy41::Config::parse(make_mc(h256));
    check(c256.hadamard_block == 256, "hy41 top-level hadamard_block=256 parsed");

    bool threw_bad = false;
    try {
      (void)xenithium::arch::hy41::Config::parse(make_mc(R"({"model_type":"hy_v4_flash","hidden_size":3072,"moe_hidden_size":1536,"moe_intermediate_size":1536,"num_hidden_layers":2,"hadamard_block":64})"));
    } catch (const std::invalid_argument &) { threw_bad = true; }
    check(threw_bad, "hy41 rejects invalid hadamard_block=64 fail-fast");

    bool threw_dim = false;
    try {
      (void)xenithium::arch::hy41::Config::parse(make_mc(R"({"model_type":"hy_v4_flash","hidden_size":3072,"moe_hidden_size":1408,"moe_intermediate_size":1536,"num_hidden_layers":2,"hadamard_block":256})"));
    } catch (const std::invalid_argument &) { threw_dim = true; }
    check(threw_dim, "hy41 rejects moe_hidden=1408 not divisible by hadamard_block=256 fail-fast");
  }

  {
    const std::string base = R"({"architectures":["BailingMoeV3VLForConditionalGeneration"],"hidden_size":6144,"moe_intermediate_size":1024,"num_hidden_layers":2})";
    auto c0 = xenithium::arch::ling33::Config::parse(make_mc(base));
    check(c0.hadamard_block == 0, "ling33 default hadamard_block == 0 (unrotated packs unchanged)");

    const std::string h256 = R"({"architectures":["BailingMoeV3VLForConditionalGeneration"],"hidden_size":6144,"moe_intermediate_size":1024,"num_hidden_layers":2,"quantization_config":{"hadamard_block":256}})";
    auto c256 = xenithium::arch::ling33::Config::parse(make_mc(h256));
    check(c256.hadamard_block == 256, "ling33 quantization_config.hadamard_block=256 parsed");

    bool threw_dim = false;
    try {
      (void)xenithium::arch::ling33::Config::parse(make_mc(R"({"architectures":["BailingMoeV3VLForConditionalGeneration"],"hidden_size":6144,"moe_intermediate_size":640,"num_hidden_layers":2,"hadamard_block":256})"));
    } catch (const std::invalid_argument &) { threw_dim = true; }
    check(threw_dim, "ling33 rejects moe_intermediate=640 not divisible by hadamard_block=256 fail-fast");
  }

  {
    auto qwen_json = [](const std::string &qextra) {
      return std::string(R"({"architectures":["Qwen3_5MoeForConditionalGeneration"],"model_type":"qwen3_5_moe","vocab_size":151936,"hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":128,"rms_norm_eps":1e-6,"max_position_embeddings":32768,"full_attention_interval":4,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"linear_num_key_heads":16,"linear_key_head_dim":128,"linear_num_value_heads":32,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"num_experts":64,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"indexer_n_heads":8,"indexer_kv_heads":1,"indexer_head_dim":64,"indexer_top_k":512,"indexer_budget":512,"indexer_compress_ratio":4,"rope_parameters":{"rope_theta":1000000},"partial_rotary_factor":0.25,"output_gate_type":"sigmoid","hc_count":4,"hc_lowrank":64,"ple_layer_ids":[1],"ngram_size":3,"heads_per_ngram":8,"ple_embed_dim":256,"ple_conv_kernel_size":3,"split_ngram_parts":2,"ngram_vocab_size_base":1024,"tie_word_embeddings":false,"quantization_config":{"bits":4,"group_size":128,"sym":true,"packing_format":"auto_round:auto_gptq")") + qextra + "}}";
    };
    auto c0 = xenithium::arch::qwen38::Config::parse(make_mc(qwen_json("")));
    check(c0.hadamard_block == 0, "qwen38 default hadamard_block == 0 (unrotated packs unchanged)");

    auto c128 = xenithium::arch::qwen38::Config::parse(make_mc(qwen_json(R"(,"hadamard_block":128)")));
    check(c128.hadamard_block == 128, "qwen38 quantization_config.hadamard_block=128 parsed");

    auto c256 = xenithium::arch::qwen38::Config::parse(make_mc(qwen_json(R"(,"hadamard_block":256)")));
    check(c256.hadamard_block == 256, "qwen38 quantization_config.hadamard_block=256 parsed");

    bool threw_conflict = false;
    try {
      (void)xenithium::arch::qwen38::Config::parse(make_mc(qwen_json(R"(,"xenithium_rotation":"hadamard-x128-h64","hadamard_block":128)")));
    } catch (const std::exception &) { threw_conflict = true; }
    check(threw_conflict, "qwen38 rejects conflicting xenithium_rotation + hadamard_block fail-fast");

    bool threw_bad = false;
    try {
      (void)xenithium::arch::qwen38::Config::parse(make_mc(qwen_json(R"(,"hadamard_block":512)")));
    } catch (const std::exception &) { threw_bad = true; }
    check(threw_bad, "qwen38 rejects invalid hadamard_block=512 fail-fast");
  }
}

}  // namespace

int main() {
  std::printf("=== hadamard-weight-host ===\n");
  test_self_inverse();
  test_inner_product_and_cpu_moe_parity();
  test_spiky_outlier_mse_drop();
  test_config_parsing_all_3_archs();
  {
    std::vector<float> f(512, 1.0f);
    std::vector<uint16_t> b(512, 0x3f80u);
    bool t1 = false, t2 = false;
    try { K::hadamard_transform_f32(f.data(), f.data(), 2, 128, 128, 128, 160); } catch (const std::invalid_argument &) { t1 = true; }
    try { K::hadamard_transform_bf16_host(b.data(), b.data(), 2, 128, 128, 128, 160); } catch (const std::invalid_argument &) { t2 = true; }
    check(t1 && t2, "reject overlapping in-place strided (src == dst && ld_src != ld_dst)");
  }
  std::printf("SUMMARY: %d/%d passed (%d failed)\n", g_pass, g_pass + g_fail, g_fail);
  return g_fail == 0 ? 0 : 1;
}
