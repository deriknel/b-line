// SPDX-License-Identifier: Apache-2.0
// Tail-capacity guard for heterogeneous qwen38 speculative verify groups (Apache-2.0; see LICENSE, NOTICE).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace xenithium::arch::qwen38 {

// Partitions `grp` into sub-groups whose padded verify width never runs past `cap`:
// each segment already fits its own row count (ctx_p0 + rows <= cap), so padding every
// segment to the widest row count in the group can only overflow when max(ctx_p0) + max(rows) > cap.
// When safe (or when `batch_code >= 0` or `grp.size() < 2`), returns `grp` unchanged in one pass.
// Otherwise peels off the widest segments and recurses on the narrower remainder.
template <class Fn>
inline void dispatch_tail_guarded(int batch_code, int64_t cap, const std::vector<int> &rows,
                                  const std::vector<int64_t> &ctx_p0, const std::vector<int> &grp,
                                  Fn &&on_split) {
  if (batch_code >= 0 || grp.size() < 2) {
    on_split(grp, /*did_split=*/false, 0, 0, 0);
    return;
  }
  int width = 0;
  int64_t last_p0 = 0;
  for (int i : grp) {
    width = std::max(width, rows[static_cast<size_t>(i)]);
    last_p0 = std::max<int64_t>(last_p0, ctx_p0[static_cast<size_t>(i)]);
  }
  if (last_p0 + width <= cap) {
    on_split(grp, /*did_split=*/false, width, 0, cap - last_p0);
    return;
  }
  std::vector<int> wide, narrow;
  wide.reserve(grp.size());
  narrow.reserve(grp.size());
  for (int i : grp) {
    (rows[static_cast<size_t>(i)] == width ? wide : narrow).push_back(i);
  }
  if (narrow.empty()) {
    on_split(grp, /*did_split=*/false, width, 0, cap - last_p0);
    return;
  }
  on_split(wide, /*did_split=*/true, width, narrow.size(), cap - last_p0);
  dispatch_tail_guarded(batch_code, cap, rows, ctx_p0, narrow, on_split);
}

}  // namespace xenithium::arch::qwen38
