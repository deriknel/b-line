// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
//
// Auto-detecting Wave 1 (INT4-g128) + Wave 2 (mixed per-layer IQ3_S / IQ2_S / IQ2_XXS / INT4)
// safetensors expert loader with on-load SOA-16 tile repacking (+0 B VRAM) and zero user flags.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/arch/hy41/hy41_moe_esimd.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::hy41 {

struct Hy41LayerFormat {
  int layer_id = 0;  // 1..41
  Hy41MatrixFmt gu_fmt = Hy41MatrixFmt::int4;
  Hy41MatrixFmt dn_fmt = Hy41MatrixFmt::int4;
  bool is_pure_int4() const { return gu_fmt == Hy41MatrixFmt::int4 && dn_fmt == Hy41MatrixFmt::int4; }
  bool has_iq() const { return hy41_fmt_is_iq(gu_fmt) || hy41_fmt_is_iq(dn_fmt); }
};

struct Hy41PackSummary {
  int n_moe_layers = 0;
  bool has_any_iq = false;
  std::vector<Hy41LayerFormat> layers;  // [0..n_moe_layers-1] for layer_id = first_k_dense + idx
  std::array<int, 5> gu_counts{};       // indexed by static_cast<int>(Hy41MatrixFmt)
  std::array<int, 5> dn_counts{};
  size_t routed_bytes_all_experts = 0;  // exact weight bytes for all 512 experts across all MoE layers
};

// Inspect a single MoE layer `lid` (1..41) in `ck` and auto-detect (gu_fmt, dn_fmt).
// Supports Wave 1 (`_packed`/`_scale`) and Wave 2 (`_iq3_s`, `_iq2_s`, `_iq2_xxs`) tensor names.
Hy41LayerFormat detect_hy41_layer_formats(const model::Checkpoint &ck, int lid);

// Inspect all MoE layers [first_k_dense .. n_layers-1] and compute exact pack format summary & VRAM footprint.
Hy41PackSummary detect_hy41_pack_summary(const model::Checkpoint &ck, int n_layers = 42, int first_k_dense = 1,
                                         int n_experts = 512, int moe_hidden = 1536, int moe_inter = 1536);

// Exact per-expert byte count for a given matrix shape (out_dim x cols) and format.
size_t hy41_matrix_expert_bytes(int out_dim, int cols, Hy41MatrixFmt fmt);

// Host-staged expert payload for ONE layer on ONE EP rank (already repacked into SOA-16 for IQ matrices!).
struct Hy41LayerExpertsHost {
  Hy41LayerFormat fmt;
  int moe_hidden = 1536;
  int moe_inter = 1536;
  int e_local = 0;
  std::vector<int32_t> slot_to_global;

  // Populated when fmt.gu_fmt == int4:
  std::vector<uint32_t> gu_int4_packed;
  std::vector<uint16_t> gu_int4_scale;
  // Populated when fmt.gu_fmt is iq3s/iq2s/iq2xxs (SOA-16 if !keep_raw_iq, raw GGML bytes if keep_raw_iq):
  std::vector<uint16_t> gu_iq_soa16;
  std::vector<uint8_t> gu_iq_raw;

  // Populated when fmt.dn_fmt == int4:
  std::vector<uint32_t> dn_int4_packed;
  std::vector<uint16_t> dn_int4_scale;
  // Populated when fmt.dn_fmt is iq3s/iq2s/iq2xxs (SOA-16 if !keep_raw_iq, raw GGML bytes if keep_raw_iq):
  std::vector<uint16_t> dn_iq_soa16;
  std::vector<uint8_t> dn_iq_raw;
};

// Read local experts for layer `lid` directly from `ck` via POSIX pread (supporting arbitrary hot-ranker
// `slot_to_global` ordering!) and repack any IQ matrices into SOA-16 in-memory (+0 B VRAM).
Hy41LayerExpertsHost load_hy41_layer_experts_host(const model::Checkpoint &ck, int lid,
                                                  const std::vector<int32_t> &slot_to_global,
                                                  int moe_hidden = 1536, int moe_inter = 1536,
                                                  bool keep_raw_iq = false);

// Device-resident expert buffers for ONE layer on ONE card (plugs directly into LayerWeights / Model).
struct Hy41LayerExpertsDev {
  Hy41LayerFormat fmt;
  int e_local = 0;
  int hot_experts = 0;
  int moe_hidden = 1536;
  int moe_inter = 1536;

  // VRAM-resident hot experts [0 .. hot_experts):
  uint32_t *gu_int4_packed_dev = nullptr;
  bf16 *gu_int4_scale_dev = nullptr;
  uint16_t *gu_iq_soa16_dev = nullptr;
  uint32_t *dn_int4_packed_dev = nullptr;
  bf16 *dn_int4_scale_dev = nullptr;
  uint16_t *dn_iq_soa16_dev = nullptr;

  // Pinned Host-RAM cold experts [hot_experts .. e_local) (empty on pure-VRAM Wave 2 packs!):
  uint32_t *gu_int4_packed_host = nullptr;
  uint16_t *gu_int4_scale_host = nullptr;
  uint16_t *gu_iq_soa16_host = nullptr;
  uint32_t *dn_int4_packed_host = nullptr;
  uint16_t *dn_int4_scale_host = nullptr;
  uint16_t *dn_iq_soa16_host = nullptr;
};

// Upload host-loaded layer experts to GPU VRAM (hot_experts) + optional pinned Host RAM (cold experts).
Hy41LayerExpertsDev upload_hy41_layer_experts(sycl::queue &q, const Hy41LayerExpertsHost &host, int hot_experts);
void free_hy41_layer_experts(sycl::queue &q, Hy41LayerExpertsDev &dev);

}  // namespace xenithium::arch::hy41
