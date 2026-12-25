// B-Line · Mixed-precision hybrid KV cache policy (--kv int4-swa8: SWA >= int8 + Global = int4).
// Pure header shared across Muse (39 SWA + 13 Global) and Hy4.1 (30 SWA + 12 Global) for:
//   - per-layer KV dtype routing,
//   - exact VRAM budget calculation,
//   - collision-free KV spill-tag mode codes (strictly separating int4 vs int4-swa8 vs int8 vs bf16).
#pragma once

#include <cstdint>
#include <string_view>

namespace xenithium::model {

enum class KvDtype : uint8_t { bf16 = 0, int8 = 1, int4 = 2 };

enum class HybridKvMode : uint8_t { bf16 = 0, int8 = 1, int4 = 2, int4_swa8 = 3 };

inline bool parse_hybrid_kv_mode(std::string_view kv, HybridKvMode &out) noexcept {
  if (kv == "bf16") {
    out = HybridKvMode::bf16;
    return true;
  }
  if (kv == "int8") {
    out = HybridKvMode::int8;
    return true;
  }
  if (kv == "int4") {
    out = HybridKvMode::int4;
    return true;
  }
  if (kv == "int4-swa8") {
    out = HybridKvMode::int4_swa8;
    return true;
  }
  return false;
}

// ---- Muse (39 SWA sliding-window layers + 13 Global full-attention layers) ------------------------------------------

inline KvDtype muse_layer_kv_dtype(HybridKvMode mode, bool is_local_swa) noexcept {
  switch (mode) {
    case HybridKvMode::bf16: return KvDtype::bf16;
    case HybridKvMode::int8: return KvDtype::int8;
    case HybridKvMode::int4: return KvDtype::int4;
    case HybridKvMode::int4_swa8: return is_local_swa ? KvDtype::int8 : KvDtype::int4;
  }
  return KvDtype::bf16;
}

// Distinct spill_tag code per KV layout (legacy 4 / 8 / 16 preserved bit-exact; int4-swa8 uses 48).
inline uint64_t muse_kv_spill_code(HybridKvMode mode) noexcept {
  switch (mode) {
    case HybridKvMode::bf16: return 16ULL;
    case HybridKvMode::int8: return 8ULL;
    case HybridKvMode::int4: return 4ULL;
    case HybridKvMode::int4_swa8: return 48ULL;
  }
  return 16ULL;
}

inline uint64_t muse_kv_bytes_per_token_layer(KvDtype dt, int hkv_local, int head_dim) noexcept {
  if (hkv_local <= 0 || head_dim <= 0) return 0ULL;
  const uint64_t h = static_cast<uint64_t>(hkv_local);
  const uint64_t hd = static_cast<uint64_t>(head_dim);
  switch (dt) {
    case KvDtype::int4: return h * (hd + 16ULL);         // 4-bit K/V (hd/2 * 2) + 2x2 packed uint32 (s,z) = 16 B
    case KvDtype::int8: return h * (2ULL * hd + 8ULL);   // 8-bit K/V (hd * 2) + 2 fp32 scales = 8 B
    case KvDtype::bf16: return h * (4ULL * hd);          // bf16 K/V (2 * hd * 2)
  }
  return 0ULL;
}

struct MuseKvBudget {
  uint64_t swa_ring_bytes = 0;
  uint64_t global_bytes = 0;
  uint64_t total_bytes = 0;
  uint64_t global_bytes_per_token = 0;
};

inline MuseKvBudget muse_kv_budget_bytes(HybridKvMode mode, int n_local, int n_global, int swa_window,
                                         int64_t context, int slots, int hkv_local, int head_dim) noexcept {
  MuseKvBudget b;
  if (n_local < 0 || n_global < 0 || swa_window < 0 || context < 0 || slots <= 0) return b;
  const uint64_t loc_per_tok = muse_kv_bytes_per_token_layer(muse_layer_kv_dtype(mode, true), hkv_local, head_dim);
  const uint64_t glob_per_tok = muse_kv_bytes_per_token_layer(muse_layer_kv_dtype(mode, false), hkv_local, head_dim);
  b.global_bytes_per_token = static_cast<uint64_t>(n_global) * glob_per_tok;
  b.swa_ring_bytes = static_cast<uint64_t>(n_local) * static_cast<uint64_t>(swa_window) * loc_per_tok *
                     static_cast<uint64_t>(slots);
  b.global_bytes = b.global_bytes_per_token * static_cast<uint64_t>(context) * static_cast<uint64_t>(slots);
  b.total_bytes = b.swa_ring_bytes + b.global_bytes;
  return b;
}

// ---- Hy4.1 (30 SWA MLA rings + 12 Global DSA MLA layers) ------------------------------------------------------------
// Hy4.1 kv_mode codes (mixed directly into spill_tag and KvSpill meta.aux[0]):
//   0 = int8      (30 SWA=bf16 native ring, 12 Global=int8)
//   1 = int4      (30 SWA=bf16 native ring, 12 Global=int4-g32; default)
//   2 = int4-swa8 (30 SWA=bf16 native lossless ring >= int8, 12 Global=int4-g32; distinct spill tag 2)

inline int hy41_kv_mode_code(std::string_view kv, bool kv_explicit) noexcept {
  if (!kv_explicit) return 1;
  if (kv == "int8") return 0;
  if (kv == "int4-swa8") return 2;
  return 1;
}

inline int hy41_dsa_kernel_kv_mode(int kv_mode) noexcept {
  return (kv_mode == 0) ? 0 : 1;
}

inline KvDtype hy41_layer_kv_dtype(int kv_mode, bool is_swa) noexcept {
  if (is_swa) return KvDtype::bf16;  // Hy4.1 SWA rings run at native lossless BF16 (>= int8)
  return (kv_mode == 0) ? KvDtype::int8 : KvDtype::int4;
}

struct Hy41KvBudget {
  uint64_t swa_ring_bytes = 0;
  uint64_t dsa_global_bytes = 0;
  uint64_t total_bytes = 0;
};

inline Hy41KvBudget hy41_kv_budget_bytes(int kv_mode, int n_swa, int n_dsa, int swa_ring_cap,
                                         int64_t max_ctx, int slots) noexcept {
  Hy41KvBudget b;
  if (n_swa < 0 || n_dsa < 0 || swa_ring_cap < 0 || max_ctx < 0 || slots <= 0) return b;
  const uint64_t s = static_cast<uint64_t>(slots);
  // SWA ring: 576 bf16 elems/tok (1,152 B/tok)
  b.swa_ring_bytes = static_cast<uint64_t>(n_swa) * s * static_cast<uint64_t>(swa_ring_cap) * 576ULL * 2ULL;
  // DSA global: int8 = 576 B + 4 B f32 scale = 580 B/tok; int4-g32 = 288 B + 36 B bf16 scales = 324 B/tok
  const uint64_t dsa_per_tok = (kv_mode == 0) ? (576ULL + 4ULL) : (288ULL + 36ULL);
  b.dsa_global_bytes = static_cast<uint64_t>(n_dsa) * s * static_cast<uint64_t>(max_ctx) * dsa_per_tok;
  b.total_bytes = b.swa_ring_bytes + b.dsa_global_bytes;
  return b;
}

}  // namespace xenithium::model
