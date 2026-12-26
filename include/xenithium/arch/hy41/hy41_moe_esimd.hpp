// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
//
// Deliverable B:
//   1. Multi-row (k=1..8) vectorized BMG ESIMD INT4-g128 LatentMoE kernels (single-expert &
//      2-launch batched multi-expert worklist dispatch, reading every 1536x1536 weight ONCE across
//      all k drafted tokens, <= 128 B ESIMD payload, 0 [bmg] register spills).
//   2. Wave 2 SOA-16 multi-row (k=1..8) BMG ESIMD IQ3_S (110 B/256), IQ2_S (82 B/256), and
//      IQ2_XXS (66 B/256) LatentMoE kernels + repacker + host reference oracle.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

namespace xenithium::arch::hy41 {

using bf16 = sycl::ext::oneapi::bfloat16;

// ---------------------------------------------------------------------------
// 1) Multi-Row (k=1..8) & Batched Multi-Expert INT4-g128 ESIMD Kernels
// ---------------------------------------------------------------------------

// Device-readable worklist entry for batched 2-launch dispatch of all active hot experts in a layer.
// Keep k <= 8 (experts with > 8 routed tokens are split into multiple <= 8-token jobs by the host).
struct Hy41Int4BatchedJob {
  const uint32_t *gu_packed;  // [2 * moe_inter, moe_hidden / 8]
  const bf16 *gu_scale;       // [2 * moe_inter, moe_hidden / 128]
  const uint32_t *dn_packed;  // [moe_hidden, moe_inter / 8]
  const bf16 *dn_scale;       // [moe_hidden, moe_inter / 128]
  int32_t tok_pos[8];         // token row indices into lat_in [total_rows, moe_hidden]
  float tok_w[8];             // routing weights
  int32_t n_tok;              // 1..8
  int32_t pad;
};
static_assert(sizeof(Hy41Int4BatchedJob) == 104, "compact POD job descriptor");

// Single-expert multi-row (k=1..8) INT4-g128 ESIMD kernel.
// Reads gate_up & down weights ONCE across all n_tok rows (up to 8x less weight traffic vs 1-row!).
// act_scratch: [n_tok, moe_inter] BF16. Accumulates into pre-zeroed lat_out_f32; caller must pass distinct tok_pos[0..n_tok-1].
void k_hy41_moe_int4_multirow_esimd(sycl::queue &q, int n_tok, int moe_hidden, int moe_inter,
                                    const bf16 *lat_in, const int32_t *tok_pos, const float *tok_w,
                                    const uint32_t *gu_packed, const bf16 *gu_scale,
                                    const uint32_t *dn_packed, const bf16 *dn_scale,
                                    float swiglu_limit, bf16 *act_scratch, float *lat_out_f32);

// 2-launch (+ deterministic reduce) batched multi-expert INT4-g128 ESIMD dispatch for an entire layer!
// jobs_dev: device-readable array of n_jobs Hy41Int4BatchedJob entries.
// act_scratch: [n_jobs * 8, moe_inter] BF16.
// part_scratch: [n_jobs * 8, moe_hidden] F32 (deterministic zero-atomic reduction into lat_out_f32).
void k_hy41_moe_int4_batched_esimd(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden, int moe_inter,
                                   const bf16 *lat_in, const Hy41Int4BatchedJob *jobs_dev,
                                   float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                   float *lat_out_f32, bool zero_out = true, int hadamard_block = 0);

// Graph-optimized pure-VRAM overload: ZERO q.memset, direct BF16 output (eliminates k_f32_to_bf16!),
// and device-side *n_jobs_dev early exit so static SYCL graphs skip empty slots on rows=1..8!
void k_hy41_moe_int4_batched_esimd_bf16(sycl::queue &q, int total_rows, int max_jobs,
                                        const int32_t *n_jobs_dev, int moe_hidden, int moe_inter,
                                        const bf16 *lat_in, const Hy41Int4BatchedJob *jobs_dev,
                                        float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                        bf16 *lat_out_bf16, int out_row_stride = 0, int hadamard_block = 0);

// Lossless on-load SOA-16 tile repack for Wave 1 INT4-g128 (+0 bytes VRAM, exact 64B cache-line loads):
// Input  pk: [n_exp, out_dim, cols/8] uint32_t, sc: [n_exp, out_dim, cols/128] uint16_t (BF16 bits)
// Output pk: [n_exp, out_dim/16, cols/128, 16, 16] uint32_t, sc: [n_exp, out_dim/16, cols/128, 16] uint16_t
void repack_hy41_int4_soa16(const uint32_t *pk_in, const uint16_t *sc_in,
                            int n_exp, int out_dim, int cols,
                            uint32_t *pk_out, uint16_t *sc_out);

// Battlemage XMX DPAS + SOA-16 + intra-WG SLM Split-K (kSplit=2) INT4-g128 MoE batched kernels!
// Reads every 1536x1536 expert ONCE across all M=1..8 rows via xmx::dpas<8, M> with L2::uncached streaming.
void k_hy41_moe_int4_soa16_xmx_batched_esimd(sycl::queue &q, int total_rows, int n_jobs,
                                             int moe_hidden, int moe_inter,
                                             const bf16 *lat_in, const Hy41Int4BatchedJob *jobs_dev,
                                             float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                             float *lat_out_f32, bool zero_out = true, int max_nt_hint = 8,
                                             int hadamard_block = 0);

void k_hy41_moe_int4_soa16_xmx_batched_esimd_bf16(sycl::queue &q, int total_rows, int max_jobs,
                                                  const int32_t *n_jobs_dev, int moe_hidden, int moe_inter,
                                                  const bf16 *lat_in, const Hy41Int4BatchedJob *jobs_dev,
                                                  float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                                  bf16 *lat_out_bf16, int max_nt_hint = 8, int out_row_stride = 0,
                                                  int hadamard_block = 0);

// M=16 Single-Read-Per-Expert Grouped XMX MoE Prefill (reads each 3.65 MiB expert ONCE per 16 tokens -> 2x faster MoE prefill!)
struct Hy41Int4PrefillJob {
  const uint32_t *gu_packed;
  const bf16 *gu_scale;
  const uint32_t *dn_packed;
  const bf16 *dn_scale;
  int32_t tok_pos[16];
  float tok_w[16];
  int32_t n_tok;  // 1..16
  int32_t pad;
};
static_assert(sizeof(Hy41Int4PrefillJob) == 168, "compact M=16 prefill job descriptor");

void k_hy41_moe_int4_soa16_prefill_xmx(sycl::queue &q, int total_rows, int n_jobs,
                                       int moe_hidden, int moe_inter,
                                       const bf16 *lat_in, const Hy41Int4PrefillJob *jobs_dev,
                                       float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                       float *lat_out_f32, bool zero_out = true,
                                       bf16 *lat_out_bf16 = nullptr, int out_row_stride = 0,
                                       int hadamard_block = 0);

// M=32 Single-Read-Per-Expert Cooperative SLM s4x8 XMX MoE Prefill (2x less DRAM @ batch=1024, -30% jobs @ batch=512!)
struct Hy41Int4Prefill32Job {
  const uint32_t *gu_packed;
  const bf16 *gu_scale;
  const uint32_t *dn_packed;
  const bf16 *dn_scale;
  int32_t tok_pos[32];
  float tok_w[32];
  int32_t n_tok;  // 1..32
  int32_t pad;
};
static_assert(sizeof(Hy41Int4Prefill32Job) == 296, "compact M=32 prefill job descriptor");

void k_hy41_moe_int4_soa16_prefill32_xmx(sycl::queue &q, int total_rows, int n_jobs,
                                         int moe_hidden, int moe_inter,
                                         const bf16 *lat_in, const Hy41Int4Prefill32Job *jobs_dev,
                                         float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                         float *lat_out_f32, bool zero_out = true,
                                         bf16 *lat_out_bf16 = nullptr, int out_row_stride = 0,
                                         int hadamard_block = 0);

// ---------------------------------------------------------------------------
// 2) Wave 2 SOA-16 IQ3_S / IQ2_S / IQ2_XXS Multi-Row (k=1..8) ESIMD Kernels
// ---------------------------------------------------------------------------
enum class Hy41IqFmt : uint8_t {
  iq2xxs = 1,  // 66 B / 256 weights
  iq1s = 2,    // 50 B / 256 weights
  iq2s = 3,    // 82 B / 256 weights
  iq3s = 4,    // 110 B / 256 weights
  iq1m = 5,    // 56 B / 256 weights
};

inline constexpr size_t hy41_iq_block_bytes(Hy41IqFmt fmt) {
  switch (fmt) {
    case Hy41IqFmt::iq2xxs: return 66;
    case Hy41IqFmt::iq1s: return 50;
    case Hy41IqFmt::iq2s: return 82;
    case Hy41IqFmt::iq3s: return 110;
    case Hy41IqFmt::iq1m: return 56;
  }
  return 0;
}

// Lossless in-memory SOA-16 tile repack (+0 bytes VRAM, 32-byte aligned per 16-lane slice):
// Input : [n_exp, out_dim, nb, blk_bytes] row-major GGML IQ3_S / IQ2_S / IQ2_XXS blocks (out_dim % 16 == 0).
// Output: [n_exp, out_dim/16, nb, blk_bytes/2, 16] uint16_t.
void repack_hy41_iq_soa16(const uint8_t *src, uint8_t *dst,
                          int n_exp, int out_dim, int cols, Hy41IqFmt fmt);

// Exact GGML host row dequantizers (for host parity tests & CPU fallback; cols % 256 == 0).
void dequant_hy41_iq_row_host(const uint8_t *src_row, float *dst_f32, int cols, Hy41IqFmt fmt);

// Exact host reference oracle for Wave 2 IQ3_S / IQ2_S / IQ2_XXS LatentMoE (row-major GGML weights).
struct Hy41IqHostJob {
  const uint8_t *gu_raw = nullptr;  // [2 * moe_inter, (moe_hidden/256) * blk_bytes]
  const uint8_t *dn_raw = nullptr;  // [moe_hidden, (moe_inter/256) * blk_bytes]
  const int32_t *tok_pos = nullptr;
  const float *tok_w = nullptr;
  int n_tok = 0;
};

void hy41_moe_iq_host_ref(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                          Hy41IqFmt fmt, const uint16_t *lat_in_bf16,
                          const Hy41IqHostJob *jobs, int n_jobs,
                          float *lat_out_f32, bool zero_out = true);

// Device BF16 VNNI-2 lookup tables uploaded once per card (24.25 KB total, 100% L1-resident!).
// Every GGML grid integer (0..64) is exact in BF16 (0 ULP error) -> 6-instruction BF16-XOR + Xe2 XMX dpas!
struct Hy41IqTablesDev {
  uint64_t *iq3s_bf16 = nullptr;    // [512]   (4 KB: 4 BF16 per u64)
  uint64_t *iq2s_bf16 = nullptr;    // [2048]  (16 KB: 2 u64 = 8 BF16 per entry)
  uint64_t *iq2xxs_bf16 = nullptr;  // [512]   (4 KB: 2 u64 = 8 BF16 per entry)
  uint8_t *ksigns_128 = nullptr;    // [256]   (256 B zero-padded)
  uint32_t *iq3s_u32 = nullptr;       // [512]   (2 KB: 4 u8 magnitudes per u32 for SLM s8x8 XMX)
  uint64_t *iq2xxs_u64 = nullptr;     // [256]   (2 KB: 8 u8 magnitudes per u64 for SLM XMX)
  uint64_t *iq2s_u64 = nullptr;       // [1024]  (8 KB: 8 u8 magnitudes per u64 for SLM XMX)
  uint32_t *ksigns_u32 = nullptr;     // [128]   (512 B: 8-bit sign mask widened to u32 for 4B slm_gather)
  uint64_t *iq1s_bf16_delta = nullptr;// [8192]  (64 KB: 4096 entries x 2 u64 = 8 exact BF16 (grid +- 0.125) for IQ1_S/IQ1_M decode)
  uint64_t *iq1s_u64_x8 = nullptr;    // [2048]  (16 KB: 8x int8 in {-8, 0, +8} for IQ1_S SLM s8x8 XMX)
  uint64_t *iq1s_u64_s8 = nullptr;    // [2048]  (16 KB: 8x int8 in {-1, 0, +1} for IQ1_M SLM s8x8 XMX)
};

Hy41IqTablesDev upload_hy41_iq_tables(sycl::queue &q);
void free_hy41_iq_tables(sycl::queue &q, Hy41IqTablesDev &tab);

// Device-readable worklist entry for batched Wave 2 IQ3_S / IQ2_S / IQ2_XXS dispatch (SOA-16 layout).
struct Hy41IqBatchedJob {
  const uint16_t *gu_soa16;  // [(2 * moe_inter)/16, moe_hidden/256, blk_bytes/2, 16]
  const uint16_t *dn_soa16;  // [moe_hidden/16, moe_inter/256, blk_bytes/2, 16]
  int32_t tok_pos[8];
  float tok_w[8];
  int32_t n_tok;             // 1..8
  int32_t pad;
};
static_assert(sizeof(Hy41IqBatchedJob) == 88, "compact POD IQ job descriptor");

// Batched multi-row (k=1..8) SOA-16 BMG ESIMD Wave 2 LatentMoE kernel for IQ3_S, IQ2_S, and IQ2_XXS!
// Strict <= 128 B ESIMD payload, 0 [bmg] register spills, deterministic zero-atomic reduction.
// max_nt_hint must be >= max(job.n_tok) across jobs_dev (default 8; kernel clamps nt <= M for memory safety).
void k_hy41_moe_iq_batched_esimd(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden, int moe_inter,
                                 Hy41IqFmt fmt, const Hy41IqTablesDev &tables,
                                 const bf16 *lat_in, const Hy41IqBatchedJob *jobs_dev,
                                 float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                 float *lat_out_f32, bool zero_out = true, int max_nt_hint = 8);


// ---------------------------------------------------------------------------
// 3) Unified Mixed-Matrix (gu_fmt, dn_fmt) Wave 1 + Wave 2 Dispatch
//    Supports every Team 1 Wave 1 & Wave 2 per-layer mix with 0 extra user flags:
//      (int4, int4), (iq3s, int4), (iq3s, iq3s), (iq2s, iq3s), (iq2s, iq2s),
//      (iq2xxs, iq2s), (iq2xxs, iq2xxs).
// ---------------------------------------------------------------------------
enum class Hy41MatrixFmt : uint8_t {
  int4 = 0,    // Wave 1 official INT4-g128 offset-8 (132 B / 256 weights incl. BF16 scales)
  iq2xxs = 1,  // GGML IQ2_XXS (66 B / 256)
  iq1s = 2,    // GGML IQ1_S   (50 B / 256)
  iq2s = 3,    // GGML IQ2_S   (82 B / 256)
  iq3s = 4,    // GGML IQ3_S   (110 B / 256)
  iq1m = 5,    // GGML IQ1_M   (56 B / 256)
};

inline constexpr bool hy41_fmt_is_iq(Hy41MatrixFmt f) { return f != Hy41MatrixFmt::int4; }

inline constexpr Hy41IqFmt hy41_to_iq_fmt(Hy41MatrixFmt f) {
  switch (f) {
    case Hy41MatrixFmt::iq2xxs: return Hy41IqFmt::iq2xxs;
    case Hy41MatrixFmt::iq1s: return Hy41IqFmt::iq1s;
    case Hy41MatrixFmt::iq2s: return Hy41IqFmt::iq2s;
    case Hy41MatrixFmt::iq3s: return Hy41IqFmt::iq3s;
    case Hy41MatrixFmt::iq1m: return Hy41IqFmt::iq1m;
    default: return Hy41IqFmt::iq3s;
  }
}

inline constexpr const char *hy41_matrix_fmt_name(Hy41MatrixFmt f) {
  switch (f) {
    case Hy41MatrixFmt::int4: return "int4";
    case Hy41MatrixFmt::iq3s: return "iq3_s";
    case Hy41MatrixFmt::iq2s: return "iq2_s";
    case Hy41MatrixFmt::iq2xxs: return "iq2_xxs";
    case Hy41MatrixFmt::iq1s: return "iq1_s";
    case Hy41MatrixFmt::iq1m: return "iq1_m";
  }
  return "unknown";
}

// Host golden oracle for any mixed (gu_fmt, dn_fmt) layer (raw GGML bytes for IQ, u32+bf16 for INT4).
struct Hy41MixedHostJob {
  const uint32_t *gu_int4_packed = nullptr;
  const uint16_t *gu_int4_scale = nullptr;
  const uint8_t *gu_iq_raw = nullptr;
  const uint32_t *dn_int4_packed = nullptr;
  const uint16_t *dn_int4_scale = nullptr;
  const uint8_t *dn_iq_raw = nullptr;
  const int32_t *tok_pos = nullptr;
  const float *tok_w = nullptr;
  int n_tok = 0;
};

void hy41_moe_mixed_host_ref(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                             Hy41MatrixFmt gu_fmt, Hy41MatrixFmt dn_fmt,
                             const uint16_t *lat_in_bf16,
                             const Hy41MixedHostJob *jobs, int n_jobs,
                             float *lat_out_f32, bool zero_out = true);

// Unified device dispatcher for ANY (gu_fmt, dn_fmt) layer combination!
// Caller populates int4_jobs_dev if either gu_fmt or dn_fmt is int4, and iq_jobs_dev if either is IQ.
// Reuses the exact 0-spill <=124 B BMG ESIMD/XMX kernels with explicit sycl::event chaining.
void k_hy41_moe_mixed_batched_esimd(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden, int moe_inter,
                                    Hy41MatrixFmt gu_fmt, Hy41MatrixFmt dn_fmt,
                                    const Hy41IqTablesDev *tables,
                                    const bf16 *lat_in,
                                    const Hy41Int4BatchedJob *int4_jobs_dev,
                                    const Hy41IqBatchedJob *iq_jobs_dev,
                                    float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                    float *lat_out_f32, bool zero_out = true, int max_nt_hint = 8,
                                    bool int4_soa16 = false, int hadamard_block = 0);

// Graph-optimized pure-VRAM Wave 1+2 mixed-matrix overload: ZERO q.memset, direct BF16 output,
// device-side *n_jobs_dev early exit -> 100% capturable inside L0-42L-single SYCL graph!
void k_hy41_moe_mixed_batched_esimd_bf16(sycl::queue &q, int total_rows, int max_jobs,
                                         const int32_t *n_jobs_dev, int moe_hidden, int moe_inter,
                                         Hy41MatrixFmt gu_fmt, Hy41MatrixFmt dn_fmt,
                                         const Hy41IqTablesDev *tables,
                                         const bf16 *lat_in,
                                         const Hy41Int4BatchedJob *int4_jobs_dev,
                                         const Hy41IqBatchedJob *iq_jobs_dev,
                                         float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                         bf16 *lat_out_bf16, int max_nt_hint = 8,
                                         bool int4_soa16 = false, int out_row_stride = 0,
                                         int hadamard_block = 0);

// M=32 Cooperative-SLM XMX prefill job for Wave 2 IQ (IQ3_S / IQ2_S / IQ2_XXS) & mixed (INT4/IQ) experts.
// Reads & decodes every IQ superblock ONCE per 32 tokens (4x fewer weight reads & grid gathers vs M=8).
struct Hy41IqPrefill32Job {
  const uint16_t *gu_soa16 = nullptr;
  const uint16_t *dn_soa16 = nullptr;
  int32_t tok_pos[32] = {};
  float tok_w[32] = {};
  int n_tok = 0;
  int pad = 0;
};

void k_hy41_moe_mixed_prefill32_xmx(sycl::queue &q, int total_rows, int n_jobs,
                                    int moe_hidden, int moe_inter,
                                    Hy41MatrixFmt gu_fmt, Hy41MatrixFmt dn_fmt,
                                    const Hy41IqTablesDev *tables, const bf16 *lat_in,
                                    const Hy41Int4Prefill32Job *int4_jobs_dev,
                                    const Hy41IqPrefill32Job *iq_jobs_dev,
                                    float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                    float *lat_out_f32, bool zero_out = true,
                                    bf16 *lat_out_bf16 = nullptr, int out_row_stride = 0,
                                    int hadamard_block = 0);

// M=64 Cooperative-SLM 32-thread (4x8) XMX prefill jobs:
// Reads & decodes every IQ/INT4 weight block ONCE per 64 tokens (2x fewer jobs & weight decodes vs M=32)
// while fitting inside <= 29.5 KiB SLM (2 WGs/Xe-core = 64/64 threads) with 0 B BMG register spills!
struct Hy41Int4Prefill64Job {
  const uint32_t *gu_packed = nullptr;
  const bf16 *gu_scale = nullptr;
  const uint32_t *dn_packed = nullptr;
  const bf16 *dn_scale = nullptr;
  int32_t tok_pos[64] = {};
  float tok_w[64] = {};
  int n_tok = 0;
  int pad = 0;
};

struct Hy41IqPrefill64Job {
  const uint16_t *gu_soa16 = nullptr;
  const uint16_t *dn_soa16 = nullptr;
  int32_t tok_pos[64] = {};
  float tok_w[64] = {};
  int n_tok = 0;
  int pad = 0;
};

void k_hy41_moe_int4_soa16_prefill64_xmx(sycl::queue &q, int total_rows, int n_jobs,
                                         int moe_hidden, int moe_inter,
                                         const bf16 *lat_in, const Hy41Int4Prefill64Job *jobs_dev,
                                         float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                         float *lat_out_f32, bool zero_out = true,
                                         bf16 *lat_out_bf16 = nullptr, int out_row_stride = 0,
                                         int hadamard_block = 0);

void k_hy41_moe_mixed_prefill64_xmx(sycl::queue &q, int total_rows, int n_jobs,
                                    int moe_hidden, int moe_inter,
                                    Hy41MatrixFmt gu_fmt, Hy41MatrixFmt dn_fmt,
                                    const Hy41IqTablesDev *tables, const bf16 *lat_in,
                                    const Hy41Int4Prefill64Job *int4_jobs_dev,
                                    const Hy41IqPrefill64Job *iq_jobs_dev,
                                    float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                    float *lat_out_f32, bool zero_out = true,
                                    bf16 *lat_out_bf16 = nullptr, int out_row_stride = 0,
                                    int hadamard_block = 0);

// Zero-spill 128-GRF BMG ESIMD raw -> SOA-16 on-device repack kernels for BCS PCIe cold-expert streaming
// (PORTING-COOKBOOK §B.7 #4). Bit-identical to repack_hy41_int4_soa16 / repack_hy41_iq_soa16.
sycl::event k_hy41_repack_int4_raw_to_soa16_esimd(
    sycl::queue &q, int n_exp, int out_dim, int cols,
    const uint32_t *pk_in, const uint16_t *sc_in,
    uint32_t *pk_out, uint16_t *sc_out);

sycl::event k_hy41_repack_iq_raw_to_soa16_esimd(
    sycl::queue &q, int n_exp, int out_dim, int cols, Hy41IqFmt fmt,
    const uint16_t *src_raw, uint16_t *dst_soa16);

}  // namespace xenithium::arch::hy41
