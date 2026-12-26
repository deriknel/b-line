// B-Line · Hy4.1 opt-in sparse indexer reuse across speculative verify tokens (--drafter-sparse-reuse 0|1).
// During single-slot M=2..16 speculative verify on Hy4.1's 12 DSA MLA layers, runs the expensive
// 96-tensor compressed sparse indexer ONCE for the anchor row, unions with the guaranteed local
// causal tail window [max(0, limit_r - W_local + 1) .. limit_r], and broadcasts strictly causal,
// deduplicated, ascending-sorted 2048-entry index rows to rows 0..M-1.
// Default OFF (0): 100% bit-exact legacy per-row indexing.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace xenithium::arch::hy41 {

inline constexpr int kSparseReuseTopK = 2048;
inline constexpr int kSparseReuseLocalTail = 32;  // Covers all M <= 16 in-block tokens + >= 16 recent preceding tokens
inline constexpr int kSparseReuseMaxRows = 16;

// Strict eligibility guard: only single-slot contiguous M=2..16 verify blocks (chain or ZE tree).
inline bool can_reuse_verify_sparse_indices(bool enabled, int rows, bool is_tree,
                                            const int32_t *slots, const int32_t *positions) noexcept {
  if (!enabled || rows < 2 || rows > kSparseReuseMaxRows || !slots || !positions) return false;
  const int32_t s0 = slots[0];
  const int32_t p0 = positions[0];
  for (int r = 1; r < rows; ++r) {
    if (slots[r] != s0) return false;
    if (!is_tree && positions[r] != p0 + r) return false;
  }
  return true;
}

// Deterministic per-row union of anchor historical indices + guaranteed local causal tail window.
// Matches GPU kernel k_idx_broadcast_verify_reuse element-for-element:
//   - Chain (!is_tree): limit_r = clamp(pos_r, 0, max_ctx - 1); every emitted t in [0, limit_r].
//   - Tree  (is_tree):  limit_r = clamp(base_pos, 0, max_ctx - 1) - 1; every emitted t in [0, base_pos - 1]
//                       (in-tree tokens base_pos + j are appended by Hy41MlaXmx via tree_mask).
//   - Seam guard (anchor_pos >> 2 < 512): fills exact contiguous causal range [max(0, limit_r - 2047) .. limit_r].
inline void build_reused_verify_indices_row(const int32_t *anchor_2048,
                                            int anchor_pos, int pos_r, int base_pos, int max_ctx,
                                            bool is_tree, int32_t *out_row_2048,
                                            int local_tail = kSparseReuseLocalTail) noexcept {
  if (!out_row_2048) return;
  if (max_ctx <= 0) {
    for (int i = 0; i < kSparseReuseTopK; ++i) out_row_2048[i] = -1;
    return;
  }
  const int base_clamped = std::clamp(base_pos, 0, max_ctx - 1);
  const int pos_clamped = std::clamp(pos_r, 0, max_ctx - 1);
  const int limit_r = is_tree ? (base_clamped - 1) : pos_clamped;
  if (limit_r < 0) {
    for (int i = 0; i < kSparseReuseTopK; ++i) out_row_2048[i] = -1;
    return;
  }

  const int anch_clamped = std::clamp(anchor_pos, 0, max_ctx - 1);
  // Exact 2047 -> 2048 seam guard: if anchor had own_group < 512, k_idx_score_and_select skipped writing anchor_2048.
  if (!anchor_2048 || (anch_clamped >> 2) < 512) {
    const int lo = std::max(0, limit_r - (kSparseReuseTopK - 1));
    const int cnt = limit_r - lo + 1;
    for (int i = 0; i < cnt; ++i) out_row_2048[i] = lo + i;
    for (int i = cnt; i < kSparseReuseTopK; ++i) out_row_2048[i] = -1;
    return;
  }

  const int eff_tail = std::clamp(local_tail, 1, 256);
  const int tail_lo = std::max(0, limit_r - eff_tail + 1);
  const int tail_len = limit_r - tail_lo + 1;
  const int max_hist = kSparseReuseTopK - tail_len;

  // Filter strictly ascending unique historical indices 0 <= t < tail_lo from sorted anchor_2048.
  int hist_cnt = 0;
  int32_t last_valid = -1;
  for (int i = 0; i < kSparseReuseTopK && hist_cnt < max_hist; ++i) {
    const int32_t t = anchor_2048[i];
    if (t >= 0 && t < tail_lo && t > last_valid) {
      out_row_2048[hist_cnt++] = t;
      last_valid = t;
    }
  }
  // Append guaranteed local causal tail [tail_lo .. limit_r] in ascending order.
  for (int u = 0; u < tail_len; ++u) {
    out_row_2048[hist_cnt + u] = tail_lo + u;
  }
  for (int i = hist_cnt + tail_len; i < kSparseReuseTopK; ++i) {
    out_row_2048[i] = -1;
  }
}

// Reference block helper (OFF mode copies exact per_row_exact_indices untouched; ON mode uses anchor row 0).
inline void build_reused_verify_indices_block(bool enabled, int rows, int max_ctx, bool is_tree,
                                              const int32_t *slots, const int32_t *positions,
                                              const int32_t *idx_hist_pos,
                                              const int32_t *per_row_exact_2048,
                                              int32_t *out_2048,
                                              int local_tail = kSparseReuseLocalTail) noexcept {
  if (rows <= 0 || !per_row_exact_2048 || !out_2048) return;
  if (!can_reuse_verify_sparse_indices(enabled, rows, is_tree, slots, positions)) {
    std::memcpy(out_2048, per_row_exact_2048,
                static_cast<size_t>(rows) * static_cast<size_t>(kSparseReuseTopK) * sizeof(int32_t));
    return;
  }
  const int anchor_pos = (is_tree && idx_hist_pos) ? idx_hist_pos[0] : positions[0];
  const int base_pos = positions[0];
  for (int r = 0; r < rows; ++r) {
    build_reused_verify_indices_row(
        per_row_exact_2048, anchor_pos, positions[r], base_pos, max_ctx, is_tree,
        out_2048 + static_cast<size_t>(r) * static_cast<size_t>(kSparseReuseTopK), local_tail);
  }
}

}  // namespace xenithium::arch::hy41
