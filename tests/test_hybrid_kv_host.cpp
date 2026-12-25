// Host unit tests for Mixed-Precision Hybrid KV (--kv int4-swa8: SWA >= int8 + Global = int4)
// across Muse (39 SWA + 13 Global) and Hy4.1 (30 SWA + 12 Global).
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/hybrid_kv.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>

using namespace xenithium::model;

namespace {

int g_fail = 0;
void check(bool ok, const char *what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) ++g_fail;
}

uint64_t fnv_spill_tag(uint64_t kv_code) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      h ^= (v >> (i * 8)) & 0xffULL;
      h *= 1099511628211ULL;
    }
  };
  mix(52ULL);
  mix(2048ULL);
  mix(kv_code);
  return h ? h : 1ULL;
}

}  // namespace

int main() {
  // 1. Parse hybrid KV modes
  HybridKvMode m = HybridKvMode::bf16;
  check(parse_hybrid_kv_mode("bf16", m) && m == HybridKvMode::bf16, "parse bf16");
  check(parse_hybrid_kv_mode("int8", m) && m == HybridKvMode::int8, "parse int8");
  check(parse_hybrid_kv_mode("int4", m) && m == HybridKvMode::int4, "parse int4");
  check(parse_hybrid_kv_mode("int4-swa8", m) && m == HybridKvMode::int4_swa8, "parse int4-swa8");
  check(!parse_hybrid_kv_mode("int4-invalid", m), "reject unknown mode");

  // 2. Muse (39 SWA + 13 Global) per-layer routing
  check(muse_layer_kv_dtype(HybridKvMode::int4_swa8, /*is_local_swa=*/true) == KvDtype::int8,
        "Muse int4-swa8 routes SWA layers (39) to int8");
  check(muse_layer_kv_dtype(HybridKvMode::int4_swa8, /*is_local_swa=*/false) == KvDtype::int4,
        "Muse int4-swa8 routes Global layers (13) to int4");
  check(muse_layer_kv_dtype(HybridKvMode::int4, true) == KvDtype::int4 &&
            muse_layer_kv_dtype(HybridKvMode::int4, false) == KvDtype::int4,
        "Muse default int4 routes all 52 layers to int4 (unchanged)");
  check(muse_layer_kv_dtype(HybridKvMode::int8, true) == KvDtype::int8 &&
            muse_layer_kv_dtype(HybridKvMode::int8, false) == KvDtype::int8,
        "Muse default int8 routes all 52 layers to int8 (unchanged)");

  // 3. Muse exact VRAM budget math (39 SWA window=2048, 13 Global ctx=1048576, 1 slot, TP2 hkv_local=2, hd=128)
  const auto mb_i4 = muse_kv_budget_bytes(HybridKvMode::int4, 39, 13, 2048, 1048576, 1, 2, 128);
  const auto mb_mix = muse_kv_budget_bytes(HybridKvMode::int4_swa8, 39, 13, 2048, 1048576, 1, 2, 128);
  const auto mb_i8 = muse_kv_budget_bytes(HybridKvMode::int8, 39, 13, 2048, 1048576, 1, 2, 128);

  const uint64_t exp_swa_i4 = 39ULL * 2048ULL * 288ULL;
  const uint64_t exp_swa_i8 = 39ULL * 2048ULL * 528ULL;
  const uint64_t exp_glob_i4 = 13ULL * 1048576ULL * 288ULL;
  const uint64_t exp_glob_i8 = 13ULL * 1048576ULL * 528ULL;

  check(mb_i4.swa_ring_bytes == exp_swa_i4 && mb_i4.global_bytes == exp_glob_i4,
        "Muse int4 VRAM math exact");
  check(mb_mix.swa_ring_bytes == exp_swa_i8 && mb_mix.global_bytes == exp_glob_i4,
        "Muse int4-swa8 VRAM math exact (SWA=int8 + Global=int4)");
  check(mb_mix.global_bytes_per_token == mb_i4.global_bytes_per_token,
        "Muse int4-swa8 keeps identical 1M global bytes/token as int4");
  check(mb_mix.total_bytes > mb_i4.total_bytes && mb_mix.total_bytes < mb_i8.total_bytes,
        "Muse int4-swa8 total VRAM sits strictly between int4 (+19.17 MiB/slot) and int8 (-3.05 GiB/slot)");
  check(mb_i8.swa_ring_bytes == exp_swa_i8 && mb_i8.global_bytes == exp_glob_i8,
        "Muse int8 VRAM math exact");

  // 3b. Cross-check directly against real Muse Arch::budget() via model::open_arch!
  {
    const std::string cfg_json = R"({
      "model_type": "muse_glimmer",
      "architectures": ["MuseGlimmerForConditionalGeneration"],
      "text_config": {
        "vocab_size": 202048,
        "hidden_size": 5120,
        "intermediate_size": 16384,
        "num_hidden_layers": 52,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "sliding_window": 2048,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "qk_scale_factor": 1.0,
        "final_logit_softcapping": 20.0,
        "output_multiplier": 1.0,
        "layer_types": [
          "sliding_attention","sliding_attention","sliding_attention","full_attention",
          "sliding_attention","sliding_attention","sliding_attention","full_attention",
          "sliding_attention","sliding_attention","sliding_attention","full_attention",
          "sliding_attention","sliding_attention","sliding_attention","full_attention",
          "sliding_attention","sliding_attention","sliding_attention","full_attention",
          "sliding_attention","sliding_attention","sliding_attention","full_attention",
          "sliding_attention","sliding_attention","sliding_attention","full_attention",
          "sliding_attention","sliding_attention","sliding_attention","full_attention",
          "sliding_attention","sliding_attention","sliding_attention","full_attention",
          "sliding_attention","sliding_attention","sliding_attention","full_attention",
          "sliding_attention","sliding_attention","sliding_attention","full_attention",
          "sliding_attention","sliding_attention","sliding_attention","full_attention",
          "sliding_attention","sliding_attention","sliding_attention","full_attention"
        ]
      }
    })";
    const auto tmp = std::filesystem::temp_directory_path() / ("bline_hkv_test_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);
    { std::ofstream f(tmp / "config.json"); f << cfg_json; }
    const ModelConfig mc = ModelConfig::load(tmp.string());
    const auto arch = open_arch(mc);
    Checkpoint empty_ck;

    DeployParams p_i4;
    p_i4.cards = 2; p_i4.context = 1048576; p_i4.seqs = 1;
    p_i4.kv_bytes = 1; p_i4.kv_v4 = true; p_i4.kv_swa_i8 = false; p_i4.force_col_split = true;

    DeployParams p_mix = p_i4;
    p_mix.kv_swa_i8 = true;

    DeployParams p_i8 = p_i4;
    p_i8.kv_v4 = false; p_i8.kv_swa_i8 = false;

    const Budget b_i4 = arch->budget(empty_ck, p_i4);
    const Budget b_mix = arch->budget(empty_ck, p_mix);
    const Budget b_i8 = arch->budget(empty_ck, p_i8);

    auto kv_row_bytes = [](const Budget &b) -> double {
      for (const auto &r : b.rows)
        if (r.name.rfind("KV cache", 0) == 0) return r.resident_bytes;
      return -1.0;
    };
    const double r_i4 = kv_row_bytes(b_i4);
    const double r_mix = kv_row_bytes(b_mix);
    const double r_i8 = kv_row_bytes(b_i8);

    check(std::abs(r_i4 - static_cast<double>(mb_i4.total_bytes)) < 1.0,
          "Muse Arch::budget(int4) matches exact hybrid_kv math");
    check(std::abs(r_mix - static_cast<double>(mb_mix.total_bytes)) < 1.0,
          "Muse Arch::budget(int4-swa8) matches exact hybrid_kv math (SWA=int8 + Global=int4)");
    check(std::abs(r_i8 - static_cast<double>(mb_i8.total_bytes)) < 1.0,
          "Muse Arch::budget(int8) matches exact hybrid_kv math");
    check(std::abs(b_mix.kv_bytes_per_token - b_i4.kv_bytes_per_token) < 1e-6,
          "Muse Arch::budget(int4-swa8) preserves exact 1M global kv_bytes_per_token");
    std::filesystem::remove_all(tmp, ec);
  }

  // 4. Hy4.1 (30 SWA + 12 Global) routing, kernel mode, and VRAM budget
  check(hy41_kv_mode_code("", false) == 1 && hy41_kv_mode_code("int4", true) == 1,
        "Hy4.1 default / int4 resolves to kv_mode=1 (unchanged)");
  check(hy41_kv_mode_code("int8", true) == 0, "Hy4.1 int8 resolves to kv_mode=0 (unchanged)");
  check(hy41_kv_mode_code("int4-swa8", true) == 2, "Hy4.1 int4-swa8 resolves to distinct kv_mode=2");

  check(hy41_dsa_kernel_kv_mode(0) == 0 && hy41_dsa_kernel_kv_mode(1) == 1 && hy41_dsa_kernel_kv_mode(2) == 1,
        "Hy4.1 dsa_kernel_kv_mode maps int4 and int4-swa8 both to proven int4-g32 DSA kernel (1)");
  check(hy41_layer_kv_dtype(2, /*is_swa=*/true) == KvDtype::bf16 &&
            hy41_layer_kv_dtype(2, /*is_swa=*/false) == KvDtype::int4,
        "Hy4.1 int4-swa8 keeps 30 SWA rings at native lossless bf16 (>= int8) + 12 Global DSA at int4");

  const auto hb_i4 = hy41_kv_budget_bytes(1, 30, 12, 528, 1048576, 1);
  const auto hb_mix = hy41_kv_budget_bytes(2, 30, 12, 528, 1048576, 1);
  const auto hb_i8 = hy41_kv_budget_bytes(0, 30, 12, 528, 1048576, 1);
  check(hb_mix.total_bytes == hb_i4.total_bytes && hb_mix.dsa_global_bytes < hb_i8.dsa_global_bytes,
        "Hy4.1 int4-swa8 preserves 1M int4-g32 global VRAM footprint (~3.80 GiB) vs int8 (~6.80 GiB)");

  // 5. Spill-tag separation across ALL modes (zero silent collision!)
  {
    const uint64_t c_bf16 = muse_kv_spill_code(HybridKvMode::bf16);
    const uint64_t c_i8 = muse_kv_spill_code(HybridKvMode::int8);
    const uint64_t c_i4 = muse_kv_spill_code(HybridKvMode::int4);
    const uint64_t c_mix = muse_kv_spill_code(HybridKvMode::int4_swa8);
    check(c_bf16 == 16ULL && c_i8 == 8ULL && c_i4 == 4ULL && c_mix == 48ULL,
          "Muse spill codes preserve legacy 4/8/16 and assign distinct 48 to int4-swa8");
    const std::set<uint64_t> muse_tags = {
        fnv_spill_tag(c_bf16), fnv_spill_tag(c_i8), fnv_spill_tag(c_i4), fnv_spill_tag(c_mix)};
    check(muse_tags.size() == 4, "Muse spill_tag strictly separates bf16, int8, int4, and int4-swa8");

    const std::set<uint64_t> hy41_tags = {
        fnv_spill_tag(static_cast<uint64_t>(hy41_kv_mode_code("int8", true))),
        fnv_spill_tag(static_cast<uint64_t>(hy41_kv_mode_code("int4", true))),
        fnv_spill_tag(static_cast<uint64_t>(hy41_kv_mode_code("int4-swa8", true)))};
    check(hy41_tags.size() == 3, "Hy4.1 spill_tag strictly separates int8, int4, and int4-swa8");
  }

  if (g_fail != 0) {
    std::fprintf(stderr, "test_hybrid_kv_host: %d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("test_hybrid_kv_host: ALL CHECKS PASS\n");
  return 0;
}
