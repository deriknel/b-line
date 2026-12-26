// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
//
// Pure-C++ helpers for Hy4.1 high-hit-rate W-TinyLFU small-cold-miss fast paths:
//   - Active row-span clamping (eliminates untouched-row H2D/GPU-add traffic on M=1..16 misses)
//   - Adaptive CPU thread-cap & tile selection (eliminates 64T oversubscription/wake storms on 1..3 cold experts)
//   - Clean runtime env kill-switches (XEN_HY41_COLD_FASTPATH, XEN_HY41_COLD_DIRECT_ADD)
#pragma once

#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace xenithium::arch::hy41 {

struct Hy41RowSpan {
  int min_row = 0;
  int max_row = -1;
  int n_touched = 0;

  bool empty() const noexcept { return n_touched <= 0 || max_row < min_row; }
  int span_rows() const noexcept { return empty() ? 0 : (max_row - min_row + 1); }
};

inline bool hy41_parse_env_bool(const char *name, bool default_val) noexcept {
  const char *v = std::getenv(name);
  if (!v || !*v) return default_val;
  std::string s(v);
  for (char &ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (s == "0" || s == "false" || s == "off" || s == "no") return false;
  if (s == "1" || s == "true" || s == "on" || s == "yes") return true;
  return default_val;
}

inline bool hy41_cold_fastpath_enabled() noexcept {
  return hy41_parse_env_bool("XEN_HY41_COLD_FASTPATH", true);
}

inline bool hy41_cold_direct_add_enabled() noexcept {
  return hy41_parse_env_bool("XEN_HY41_COLD_DIRECT_ADD", true);
}

inline int64_t hy41_parse_env_i64(const char *name, int64_t default_val, int64_t lo, int64_t hi) noexcept {
  const char *v = std::getenv(name);
  if (!v || !*v) return default_val;
  errno = 0;
  char *end = nullptr;
  const long long parsed = std::strtoll(v, &end, 10);
  if (end == v || errno == ERANGE) return default_val;
  return std::clamp<int64_t>(static_cast<int64_t>(parsed), lo, hi);
}

// Compute exact active row span [min_row, max_row] and unique touched row count across cold jobs.
// Validates 0 <= tok_pos < total_rows (throws std::out_of_range on invalid index).
inline Hy41RowSpan compute_hy41_cold_row_span(int total_rows, const Hy41CpuExpertJob *jobs, int n_jobs) {
  Hy41RowSpan sp{};
  if (total_rows <= 0 || !jobs || n_jobs <= 0) return sp;
  int mn = total_rows;
  int mx = -1;
  uint64_t mask64 = 0u;
  std::vector<uint8_t> seen_big;
  if (total_rows > 64) seen_big.assign(static_cast<size_t>(total_rows), uint8_t{0});
  int touched = 0;
  for (int j = 0; j < n_jobs; ++j) {
    const auto &jb = jobs[j];
    if (jb.n_tok <= 0) continue;
    if (!jb.tok_pos) throw std::invalid_argument("hy41 cold row span: null tok_pos with n_tok > 0");
    for (int t = 0; t < jb.n_tok; ++t) {
      const int r = jb.tok_pos[t];
      if (r < 0 || r >= total_rows) {
        throw std::out_of_range("hy41 cold row span: tok_pos out of range");
      }
      if (r < mn) mn = r;
      if (r > mx) mx = r;
      if (total_rows <= 64) {
        const uint64_t bit = uint64_t{1} << static_cast<unsigned>(r);
        if ((mask64 & bit) == 0u) {
          mask64 |= bit;
          ++touched;
        }
      } else {
        if (seen_big[static_cast<size_t>(r)] == 0u) {
          seen_big[static_cast<size_t>(r)] = 1u;
          ++touched;
        }
      }
    }
  }
  if (touched > 0) {
    sp.min_row = mn;
    sp.max_row = mx;
    sp.n_touched = touched;
  }
  return sp;
}

// Adaptive thread count for CPU cold-expert execution:
// Keeps tiny 1..3 cold-expert misses inside the always-warm hot tier (<= 32 threads on 64T EPYC,
// full thread count on <= 24T desktops) so sleeping burst threads are NEVER woken for micro-waves,
// while scaling to full n_threads on cold-start/prefill bursts (n_sub >= 4).
inline int select_hy41_cpu_active_threads(int n_threads, int n_sub, int total_tok_work, bool fastpath_on) noexcept {
  if (n_threads <= 1 || n_sub <= 0) return 1;
  if (!fastpath_on) return n_threads;
  int cap = n_threads;
  if (n_sub == 1) {
    cap = (total_tok_work <= 2) ? 24 : 32;
  } else if (n_sub <= 15) {
    // Stay strictly inside the always-warm 32-thread hot tier across all decode/spec-verify cold waves:
    // eliminates sleeping-burst futex wakeups and 64T CFS straggler spikes (1,950-3,600 us -> 100-400 us!).
    cap = 32;
  }
  return std::clamp(cap, 1, n_threads);
}

// Stage-A output tile height:
// Preserves fused parallel Q8_32 activation quantization (requires tile_a == 32) on non-Hadamard IQ packs
// whenever there are enough 32-row tiles to feed active_threads; uses finer 16-row tiles for H128/non-fused small waves.
inline int select_hy41_cpu_tile_a(int n_sub, int moe_inter, bool any_dn_int4, bool any_dn_iq,
                                  bool use_iq_q8, bool iq_q8_per32, int hadamard_block,
                                  int active_threads, bool fastpath_on) noexcept {
  if (!fastpath_on) {
    return (n_sub <= 2 && !any_dn_int4 && (moe_inter % 16) == 0) ? 16 : 32;
  }
  const bool can_fuse_q8 =
      any_dn_iq && use_iq_q8 && iq_q8_per32 && (hadamard_block == 0) && ((moe_inter % 32) == 0);
  if (can_fuse_q8 && n_sub > 0 && active_threads > 0 &&
      (static_cast<int64_t>(n_sub) * static_cast<int64_t>(moe_inter / 32) >= static_cast<int64_t>(active_threads))) {
    return 32;
  }
  return (n_sub <= 3 && !any_dn_int4 && (moe_inter % 16) == 0) ? 16 : 32;
}

inline int select_hy41_cpu_tile_b(int n_sub, int moe_hidden, bool fastpath_on) noexcept {
  if (!fastpath_on) {
    return (n_sub <= 2 && (moe_hidden % 16) == 0) ? 16 : 32;
  }
  return (n_sub <= 3 && (moe_hidden % 16) == 0) ? 16 : 32;
}

}  // namespace xenithium::arch::hy41
