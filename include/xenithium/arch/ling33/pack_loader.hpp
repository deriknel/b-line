// B-Line · Ling-3.3-flash binary pack contract, SOA-16 tile repacker, and TP4/6/8/12 hot/cold planner.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/arch/ling33/config.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::ling33 {

enum class Ling33ExpertFmt : uint8_t {
  fp8_e4m3 = 0,
  int4_g128 = 1,
  iq3_s = 2,
  iq2_s = 3,
  iq2_xs = 4,
  iq2_xxs = 5,
};

constexpr bool ling33_fmt_is_iq(Ling33ExpertFmt f) noexcept {
  return f == Ling33ExpertFmt::iq3_s || f == Ling33ExpertFmt::iq2_s ||
         f == Ling33ExpertFmt::iq2_xs || f == Ling33ExpertFmt::iq2_xxs;
}

// GGML super-block (256 weights) byte width for IQ formats (0 for non-IQ).
constexpr int ling33_iq_block_bytes(Ling33ExpertFmt f) noexcept {
  switch (f) {
    case Ling33ExpertFmt::iq3_s: return 110;
    case Ling33ExpertFmt::iq2_s: return 82;
    case Ling33ExpertFmt::iq2_xs: return 74;
    case Ling33ExpertFmt::iq2_xxs: return 66;
    default: return 0;
  }
}

const char *ling33_fmt_name(Ling33ExpertFmt f) noexcept;

// Exact payload bytes for ONE routed expert matrix of shape [out_dim, in_dim] in format `f`.
size_t ling33_matrix_expert_bytes(int out_dim, int in_dim, Ling33ExpertFmt f);

struct Ling33LayerFormat {
  int layer_id = 0;
  Ling33ExpertFmt gu_fmt = Ling33ExpertFmt::fp8_e4m3;
  Ling33ExpertFmt dn_fmt = Ling33ExpertFmt::fp8_e4m3;
  bool stacked = false;  // true for packed RCO V2 tensors ([512, ...]), false for upstream per-expert keys
};

struct Ling33PackSummary {
  int n_moe_layers = 0;
  std::vector<Ling33LayerFormat> layers;  // length == n_moe_layers (lid = first_k_dense_replace + i)
  std::array<int, 6> gu_counts{};
  std::array<int, 6> dn_counts{};
  uint64_t routed_bytes_total = 0;
};

// Auto-detect per-layer routed format directly from `ck` (matches 01_bake_ling33_rco_cuda.py schemas + upstream FP8).
Ling33LayerFormat detect_ling33_layer_format(const model::Checkpoint &ck, const Config &cfg, int lid);
Ling33PackSummary detect_ling33_pack_summary(const model::Checkpoint &ck, const Config &cfg);

// Exact per-card placement & 4x/6x/8x/12x B70 Hot-VRAM / Cold-Pinned-Host-RAM planner.
struct Ling33PlacementPlan {
  int tp = 4;
  bool cpu_embed = true;
  bool kv_token_split = false;
  int kv_bytes = 1;
  int64_t max_ctx = 32768;
  int slots = 8;

  int experts_per_layer_per_card = 0;
  int hot_experts_per_layer_per_card = 0;
  int cold_experts_per_layer_per_card = 0;

  double trunk_vram_gib_per_card = 0.0;
  double kda_state_gib_per_card = 0.0;
  double csa_kv_gib_per_card = 0.0;
  double hot_routed_vram_gib_per_card = 0.0;
  double cold_routed_host_gib_total = 0.0;
  double total_vram_gib_per_card = 0.0;
  double free_vram_gib_per_card = 0.0;
  bool fits_pure_vram = false;
};

Ling33PlacementPlan plan_ling33_placement(const Config &cfg, const Ling33PackSummary &summary,
                                          int tp, double vram_gib = 31.85, double reserve_gib = 1.50,
                                          int64_t max_ctx = 32768, int slots = 8,
                                          int kv_bytes = 1, bool cpu_embed = true,
                                          bool kv_token_split = false);

// Lossless on-load SOA-16 tile repack for INT4-g128 (+0 bytes VRAM, 64B cache-line coalesced for Xe2 DPAS):
//   In : pk [n_exp, out_dim, cols/8] uint32, sc [n_exp, out_dim, cols/128] uint16 (fp16 bits)
//   Out: pk [n_exp, out_dim/16, cols/128, 16, 16] uint32, sc [n_exp, out_dim/16, cols/128, 16] uint16
void repack_ling33_int4_soa16(const uint32_t *pk_in, const uint16_t *sc_in,
                              int n_exp, int out_dim, int cols,
                              uint32_t *pk_out, uint16_t *sc_out);
void unpack_ling33_int4_soa16(const uint32_t *pk_soa, const uint16_t *sc_soa,
                              int n_exp, int out_dim, int cols,
                              uint32_t *pk_out, uint16_t *sc_out);

// Lossless on-load SOA-16 tile repack for IQ3_S (110B), IQ2_S (82B), IQ2_XS (74B), IQ2_XXS (66B) (+0 bytes VRAM):
//   In : raw [n_exp, out_dim, (cols/256)*bb] uint8
//   Out: soa [n_exp, out_dim/16, cols/256, bb/2, 16] uint16
void repack_ling33_iq_soa16(const uint8_t *raw_in, int n_exp, int out_dim, int cols,
                            int block_bytes, uint16_t *soa_out);
void unpack_ling33_iq_soa16(const uint16_t *soa_in, int n_exp, int out_dim, int cols,
                            int block_bytes, uint8_t *raw_out);

// Symmetric per-row INT8 trunk quantization (keeps high-outlier 42-128x trunk tensors safe at half BF16 bytes).
void quantize_trunk_q8_row(const float *w_f32, int rows, int cols,
                           int8_t *q_out, float *scale_out);
void dequantize_trunk_q8_row(const int8_t *q_in, const float *scale_in, int rows, int cols,
                             float *w_out);

// Host-staged per-rank routed experts for ONE MoE layer (bounds-checked reader).
struct Ling33LayerExpertsHost {
  Ling33LayerFormat fmt;
  int rank = 0;
  int tp = 1;
  int expert_begin = 0;
  int expert_count = 0;
  bool soa16 = false;

  // INT4-g128 payloads
  std::vector<uint32_t> gu_int4_qw;
  std::vector<uint16_t> gu_int4_sc;
  std::vector<uint32_t> dn_int4_qw;
  std::vector<uint16_t> dn_int4_sc;

  // IQ3_S / IQ2_S / IQ2_XS / IQ2_XXS payloads
  std::vector<uint16_t> gu_iq_soa16;
  std::vector<uint8_t> gu_iq_raw;
  std::vector<uint16_t> dn_iq_soa16;
  std::vector<uint8_t> dn_iq_raw;
};

// C07: Cross-row expert-deduplicated MoE binning (shared by host tests & GPU verify kernels).
struct Ling33ExpertBins {
  static constexpr int kMaxUnique = 128;      // <= 16 rows * 8 topk
  static constexpr int kMaxHitsPerExp = 16;   // <= 16 rows
  int32_t n_unique = 0;
  int32_t uniq_eid[kMaxUnique]{};
  int32_t hit_count[kMaxUnique]{};
  int32_t hit_rk[kMaxUnique * kMaxHitsPerExp]{};  // flat (r * topk + k) indices
};

void build_expert_bins_host(const int32_t *topk_ids, int rows, int topk,
                            int expert_begin, int total_count, Ling33ExpertBins &out);

Ling33LayerExpertsHost load_ling33_layer_experts_rank(const model::Checkpoint &ck, const Config &cfg,
                                                      int lid, int rank, int tp, bool repack_soa16 = true);

}  // namespace xenithium::arch::ling33
