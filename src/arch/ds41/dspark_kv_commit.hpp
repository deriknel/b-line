// Xenithium · ds41 DSpark fused 3-stage KV commit, shared zero-stride RoPE table, and scale-before-divide KV packers.
// Pure C++ (host + SYCL device): one contract shared by src/kernels/ds41/attn_prep.cpp, src/arch/ds41/forward.cpp,
// and tests/test_ds41_dspark_kv_host.cpp.
// Our port on Xenithium (Niluthon, Apache-2.0).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "attn_args.hpp"
#include "attn_core.hpp"

namespace xenithium::ds41::attn {

constexpr int kDsparkStages = 3;

inline bool dspark_fused_commit_enabled() {
  const char *e = std::getenv("XEN_DS41_DSPARK_FUSED_COMMIT");
  return e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0);
}

// Active window rows of an m-row commit that survive ring_seed (the last min(m, kWindow) rows).
inline int dspark_active_window(int m, int &t0) {
  if (m <= 0) {
    t0 = 0;
    return 0;
  }
  const int n_active = m < kWindow ? m : kWindow;
  t0 = m - n_active;
  return n_active;
}

// ---- shared zero-stride RoPE table ([T, 64] interleaved cos/sin, optional [3, T, 64] fallback) -------------------------------
struct DsparkRopeView {
  const float *cos_sin = nullptr;  // interleaved [cos_0, sin_0, ..., cos_31, sin_31] per row; nullptr = compute from inv[]
  int64_t stage_stride = 0;        // 0 = shared zero-stride [T, 64] across all stages; >0 = per-stage [stages, T, 64]
  int64_t row_stride = kRope;      // floats between consecutive token rows (>= kRope)
};

inline void dspark_rope_pair_fill(int64_t pos, const float *inv, int pair_idx, float *cos_sin_row) {
  const float ang = static_cast<float>(pos) * inv[pair_idx];
  float s = 0.f, c = 1.f;
  fsincos(ang, s, c);
  cos_sin_row[2 * pair_idx] = c;
  cos_sin_row[2 * pair_idx + 1] = s;
}

inline void dspark_rope_row_fill(int64_t pos, const float *inv, float *cos_sin_row) {
  for (int i = 0; i < kRope / 2; ++i) dspark_rope_pair_fill(pos, inv, i, cos_sin_row);
}

inline void build_dspark_rope_table_host(const int64_t *pos, int t0, int n_active, const float *inv,
                                         float *cos_sin_out, int64_t row_stride = kRope) {
  if (n_active < 0 || t0 < 0 || row_stride < kRope)
    throw std::invalid_argument("build_dspark_rope_table_host: invalid range or row_stride");
  if (n_active == 0) return;
  if (!pos || !inv || !cos_sin_out)
    throw std::invalid_argument("build_dspark_rope_table_host: null pointer");
  for (int r = 0; r < n_active; ++r) {
    dspark_rope_row_fill(pos[t0 + r], inv, cos_sin_out + static_cast<int64_t>(r) * row_stride);
  }
}

inline void rope_tail_from_table(float *x, const float *cos_sin_row) {
  for (int i = 0; i < kRope / 2; ++i) {
    const float c = cos_sin_row[2 * i];
    const float s = cos_sin_row[2 * i + 1];
    const float a = x[2 * i], b = x[2 * i + 1];
    x[2 * i] = a * c - b * s;
    x[2 * i + 1] = a * s + b * c;
  }
}

// ---- fused 3-stage DSpark KV prep + direct ring commit (TP1 contiguous or TP4 rank-interleaved) ------------------------------
struct DsparkKvPrep3Args {
  int tokens = 0;                 // active rows to commit (typically min(m, kWindow))
  int stages = kDsparkStages;     // 3 for DSpark layers 40..42
  int tp_ranks = 1;               // 1: x row is [stage][kD]; >1: x row is [rank][stage][kD / tp_ranks]
  const uint16_t *x = nullptr;    // stacked wkv output [tokens][x_row_stride] bf16
  int64_t x_row_stride = static_cast<int64_t>(kDsparkStages) * kD;
  const float *norm_w[kDsparkStages] = {nullptr, nullptr, nullptr};  // [kD] f32 per stage
  float eps = 1e-20f;
  const int64_t *pos = nullptr;   // [tokens] absolute positions (starting at pos_first + t0)
  const float *inv = nullptr;     // [32] fallback inverse freqs when rope.cos_sin == nullptr
  DsparkRopeView rope{};          // optional shared zero-stride (stage_stride==0) or per-stage RoPE table
  bool fq_fp8 = false;            // optional FP8 block-32 fake quant (matches KvPrepArgs::fq_fp8)
  uint16_t *ring_base = nullptr;  // stage s writes ring_base + s * ring_stage_stride + (pos[r] % kWindow) * ring_row_stride
  int64_t ring_stage_stride = static_cast<int64_t>(kWindow) * kD;
  int64_t ring_row_stride = kD;   // >= kD; trailing elements [kD, ring_row_stride) are NEVER touched
  bool f64 = false;               // host-only double angle fallback when rope.cos_sin == nullptr
};

inline void dspark_prep3_validate(const DsparkKvPrep3Args &a) {
  if (a.tokens < 0) throw std::invalid_argument("dspark_kv_prep3: negative tokens");
  if (a.stages < 1 || a.stages > kDsparkStages) throw std::invalid_argument("dspark_kv_prep3: stages out of range");
  if (a.tp_ranks < 1 || (kD % a.tp_ranks) != 0) throw std::invalid_argument("dspark_kv_prep3: invalid tp_ranks");
  if (a.x_row_stride < static_cast<int64_t>(a.stages) * kD)
    throw std::invalid_argument("dspark_kv_prep3: x_row_stride too small");
  if (a.ring_row_stride < kD) throw std::invalid_argument("dspark_kv_prep3: ring_row_stride < kD");
  if (a.ring_stage_stride < static_cast<int64_t>(kWindow) * a.ring_row_stride)
    throw std::invalid_argument("dspark_kv_prep3: ring_stage_stride too small");
  if (a.tokens == 0) return;
  if (!a.x || !a.pos || !a.ring_base) throw std::invalid_argument("dspark_kv_prep3: null x/pos/ring_base");
  for (int s = 0; s < a.stages; ++s)
    if (!a.norm_w[s]) throw std::invalid_argument("dspark_kv_prep3: null norm_w");
  if (a.rope.cos_sin) {
    if (a.rope.row_stride < kRope) throw std::invalid_argument("dspark_kv_prep3: rope.row_stride < kRope");
  } else if (!a.inv) {
    throw std::invalid_argument("dspark_kv_prep3: both rope.cos_sin and inv are null");
  }
}

// Shared device+host load phase: de-interleaves TP4 [rank][stage][slice] without a separate transpose kernel.
inline void dspark_prep3_load_bf16(int li, const uint16_t *row_base, int stage, int stages, int tp_ranks, float *tmp) {
  if (tp_ranks <= 1) {
    const uint16_t *src = row_base + static_cast<int64_t>(stage) * kD;
    for (int i = 0; i < 4; ++i) tmp[li * 4 + i] = bf16f(src[li * 4 + i]);
  } else {
    const int slice = kD / tp_ranks;
    for (int i = 0; i < 4; ++i) {
      const int c = li * 4 + i;
      const int rk = c / slice;
      const int off = c - rk * slice;
      const int idx = (rk * stages + stage) * slice + off;
      tmp[c] = bf16f(row_base[idx]);
    }
  }
}

// Shared device+host RoPE phase: reads shared zero-stride [T, 64] table (or [3, T, 64]), else falls back to inv[32].
inline void dspark_prep3_rope(PrepSlm &S, int li, int stage, int r, const DsparkKvPrep3Args &a) {
  if (li != 0) return;
  if (a.rope.cos_sin) {
    const float *cs = a.rope.cos_sin + static_cast<int64_t>(stage) * a.rope.stage_stride +
                      static_cast<int64_t>(r) * a.rope.row_stride;
    rope_tail_from_table(S.row + kD - kRope, cs);
  } else {
#if !defined(__SYCL_DEVICE_ONLY__)
    if (a.f64) rope_tail<false, true>(S.row + kD - kRope, a.inv, a.pos[r]);
    else
#endif
      rope_tail<false>(S.row + kD - kRope, a.inv, a.pos[r]);
  }
  for (int i = kD - kRope; i < kD; ++i) S.row[i] = bfround(S.row[i]);
}

// Shared device+host store phase: writes strictly [0, kD), preserving any trailing row padding [kD, ring_row_stride).
inline void dspark_prep3_store_ring(const PrepSlm &S, int li, uint16_t *dst_row) {
  for (int i = 0; i < 4; ++i) dst_row[li * 4 + i] = f2bf(S.row[li * 4 + i]);
}

// Exact host emulation of AttnKvPrepDspark3K (matches GPU work-group phases line-for-line).
inline void dspark_kv_prep3_host(const DsparkKvPrep3Args &a) {
  dspark_prep3_validate(a);
  if (a.tokens == 0) return;
  PrepSlm S{};
  float tmp[kD];
  for (int stage = 0; stage < a.stages; ++stage) {
    for (int r = 0; r < a.tokens; ++r) {
      if (a.pos[r] < 0) throw std::invalid_argument("dspark_kv_prep3_host: negative position");
      const uint16_t *row_base = a.x + static_cast<int64_t>(r) * a.x_row_stride;
      for (int li = 0; li < kPrepWG; ++li) {
        dspark_prep3_load_bf16(li, row_base, stage, a.stages, a.tp_ranks, tmp);
        rmsnorm_a(S, li, tmp, kD);
      }
      for (int li = 0; li < kPrepWG; ++li) rmsnorm_b(S, li, a.norm_w[stage], kD, a.eps);
      dspark_prep3_rope(S, 0, stage, r, a);
      if (a.fq_fp8) {
        for (int li = 0; li < kD / 32; ++li) fq_fp8_block(S.row + li * 32, 32, 32);
      }
      uint16_t *dst = a.ring_base + static_cast<int64_t>(stage) * a.ring_stage_stride +
                      static_cast<int64_t>(a.pos[r] % kWindow) * a.ring_row_stride;
      for (int li = 0; li < kPrepWG; ++li) dspark_prep3_store_ring(S, li, dst);
    }
  }
}

// ---- quantized-KV scale-before-divide guards & trailing padding preservation -------------------------------------------------
// ALWAYS round the block scale to its stored dtype (BF16 / E4M3) BEFORE dividing (`inv_sc = 1.0f / sc_stored`).
// Dividing by an unrounded FP32 scale causes rounding-boundary drift on quantized KV rows.
// Row encoders write strictly [0, payload_bytes) and NEVER touch trailing padding bytes [payload_bytes, row_stride_bytes).
struct QuantScaleBf16 {
  uint16_t bits;
  float value;
};

inline QuantScaleBf16 quant_scale_bf16_first(float amax, float qmax, float min_scale = 1e-6f) {
  const float raw = fmax_(amax / qmax, min_scale);
  uint16_t bits = f2bf(raw);
  float val = bf16f(bits);
  if (val <= 0.f) {
    bits = 0x0080u;  // smallest positive normal BF16 (2^-126)
    val = bf16f(bits);
  }
  return {bits, val};
}

inline constexpr int64_t kv_row_i8_bf16_payload_bytes(int n, int block) {
  return static_cast<int64_t>(n) + static_cast<int64_t>(n / block) * 2;
}

inline constexpr int64_t kv_row_nvfp4_e4m3_payload_bytes(int n) {
  return static_cast<int64_t>(n / 2) + static_cast<int64_t>(n / 16);
}

// INT8 symmetric per-block KV row with BF16 scales: [n int8 codes][n/block uint16_t BF16 scales].
// Rounds scale to BF16 BEFORE dividing; strictly preserves [payload_bytes, row_stride_bytes).
inline void quant_kv_row_i8_bf16_scale_first(const float *x, int n, int block,
                                             uint8_t *dst_row, int64_t row_stride_bytes,
                                             float min_scale = 1e-6f) {
  if (!x || !dst_row || n <= 0 || block <= 0 || (n % block) != 0)
    throw std::invalid_argument("quant_kv_row_i8_bf16_scale_first: bad arguments");
  const int64_t payload = kv_row_i8_bf16_payload_bytes(n, block);
  if (row_stride_bytes < payload)
    throw std::invalid_argument("quant_kv_row_i8_bf16_scale_first: row_stride_bytes < payload");
  const int nb = n / block;
  for (int b = 0; b < nb; ++b) {
    float amax = 0.f;
    const float *xb = x + b * block;
    for (int j = 0; j < block; ++j) amax = fmax_(amax, fabs_(xb[j]));
    const QuantScaleBf16 sc = quant_scale_bf16_first(amax, 127.0f, min_scale);
    const float inv_sc = 1.0f / sc.value;
    for (int j = 0; j < block; ++j) {
      float qf = frint(xb[j] * inv_sc);
      if (qf > 127.0f) qf = 127.0f;
      if (qf < -127.0f) qf = -127.0f;
      dst_row[b * block + j] = static_cast<uint8_t>(static_cast<int8_t>(qf));
    }
    std::memcpy(dst_row + n + b * 2, &sc.bits, sizeof(uint16_t));
  }
}

inline void dequant_kv_row_i8_bf16_scale(const uint8_t *src_row, int n, int block, float *out) {
  if (!src_row || !out || n <= 0 || block <= 0 || (n % block) != 0)
    throw std::invalid_argument("dequant_kv_row_i8_bf16_scale: bad arguments");
  const int nb = n / block;
  for (int b = 0; b < nb; ++b) {
    uint16_t sc_bits = 0;
    std::memcpy(&sc_bits, src_row + n + b * 2, sizeof(uint16_t));
    const float sc = bf16f(sc_bits);
    for (int j = 0; j < block; ++j) {
      const int8_t q = static_cast<int8_t>(src_row[b * block + j]);
      out[b * block + j] = static_cast<float>(q) * sc;
    }
  }
}

// NVFP4 (block-16, E4M3 scale) KV row: [n/2 packed nibble bytes][n/16 E4M3 scale bytes].
// Uses fp4_enc_block (which rounds scale via q_e4m3 BEFORE dividing); strictly preserves [payload_bytes, row_stride_bytes).
inline void quant_kv_row_nvfp4_e4m3_scale_first(const float *x, int n,
                                                uint8_t *dst_row, int64_t row_stride_bytes) {
  if (!x || !dst_row || n <= 0 || (n % 16) != 0)
    throw std::invalid_argument("quant_kv_row_nvfp4_e4m3_scale_first: bad arguments");
  const int64_t payload = kv_row_nvfp4_e4m3_payload_bytes(n);
  if (row_stride_bytes < payload)
    throw std::invalid_argument("quant_kv_row_nvfp4_e4m3_scale_first: row_stride_bytes < payload");
  const int nb = n / 16;
  uint8_t *codes = dst_row;
  uint8_t *scales = dst_row + n / 2;
  for (int b = 0; b < nb; ++b) {
    fp4_enc_block(x + b * 16, 16, true, codes + b * 8, scales + b);
  }
}

inline void dequant_kv_row_nvfp4_e4m3_scale(const uint8_t *src_row, int n, float *out) {
  if (!src_row || !out || n <= 0 || (n % 16) != 0)
    throw std::invalid_argument("dequant_kv_row_nvfp4_e4m3_scale: bad arguments");
  const uint8_t *codes = src_row;
  const uint8_t *scales = src_row + n / 2;
  for (int e = 0; e < n; ++e) out[e] = fp4_dec_elem(codes, scales, e, 16, true);
}

}  // namespace xenithium::ds41::attn
