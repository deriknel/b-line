// SPDX-License-Identifier: Apache-2.0
// Host gate for qwen38 heterogeneous verify tail-capacity guard (include/xenithium/arch/qwen38/tail_guard.hpp).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <vector>

#include "xenithium/arch/qwen38/tail_guard.hpp"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char *msg) {
  ++g_checks;
  if (!ok) {
    std::printf("[FAIL] %s\n", msg);
    ++g_failures;
  }
}

struct GroupOut {
  std::vector<int> items;
  bool did_split = false;
  int width = 0;
};

std::vector<GroupOut> run_guard(int batch_code, int64_t cap, const std::vector<int> &rows,
                                const std::vector<int64_t> &ctx_p0, const std::vector<int> &grp) {
  std::vector<GroupOut> out;
  xenithium::arch::qwen38::dispatch_tail_guarded(
      batch_code, cap, rows, ctx_p0, grp,
      [&](const std::vector<int> &sub, bool split, int width, size_t, int64_t) {
        out.push_back({sub, split, width});
      });
  return out;
}

void verify_no_oob_and_partition(int64_t cap, const std::vector<int> &rows,
                                 const std::vector<int64_t> &ctx_p0, const std::vector<int> &grp,
                                 const std::vector<GroupOut> &passes, int64_t &oob_count) {
  std::multiset<int> orig(grp.begin(), grp.end()), seen;
  for (const auto &p : passes) {
    int max_w = 0;
    int64_t max_p0 = 0;
    for (int i : p.items) {
      seen.insert(i);
      max_w = std::max(max_w, rows[static_cast<size_t>(i)]);
      max_p0 = std::max<int64_t>(max_p0, ctx_p0[static_cast<size_t>(i)]);
    }
    if (max_p0 + max_w > cap) ++oob_count;
  }
  check(orig == seen, "partition preserves every segment exactly once");
}

}  // namespace

int main() {
  // 1. Exhaustive 2-segment boundary sweep across two capacities (matches field invariant suite).
  int64_t tested = 0, before_crossed = 0, after_crossed = 0, changed_valid = 0;
  for (int64_t cap : {int64_t{8192}, int64_t{262144}}) {
    for (int w0 = 1; w0 <= 8; ++w0) {
      for (int w1 = 1; w1 <= 8; ++w1) {
        for (int off0 = 0; off0 <= 9; ++off0) {
          for (int off1 = 0; off1 <= 9; ++off1) {
            const int64_t p0 = cap - w0 - off0;
            const int64_t p1 = cap - w1 - off1;
            const std::vector<int> rows{w0, w1};
            const std::vector<int64_t> pos{p0, p1};
            const std::vector<int> grp{0, 1};
            const int max_w = std::max(w0, w1);
            const int64_t max_p0 = std::max(p0, p1);
            const bool overflows = (max_p0 + max_w > cap);
            if (overflows) ++before_crossed;
            const auto passes = run_guard(/*batch_code=*/-1, cap, rows, pos, grp);
            verify_no_oob_and_partition(cap, rows, pos, grp, passes, after_crossed);
            if (!overflows && (passes.size() != 1 || passes[0].items != grp)) ++changed_valid;
            ++tested;
          }
        }
      }
    }
  }
  check(before_crossed > 0, "sweep exercises overflowing combinations");
  check(after_crossed == 0, "zero overflowing combinations after guard");
  check(changed_valid == 0, "zero valid combinations altered");

  // 2. 3-distinct-width recursive split near cap: {8 rows far from cap, 4 rows near cap, 1 row at cap-1}.
  {
    const int64_t cap = 8192;
    const std::vector<int> rows{8, 4, 1};
    const std::vector<int64_t> pos{8184, 8188, 8191};
    const std::vector<int> grp{0, 1, 2};
    int64_t oob = 0;
    const auto passes = run_guard(-1, cap, rows, pos, grp);
    verify_no_oob_and_partition(cap, rows, pos, grp, passes, oob);
    check(oob == 0, "3-width recursive split eliminates all OOB");
    check(passes.size() == 3, "3-width cascading overflow splits into 3 safe passes");
  }

  // 3. Explicit batch_code >= 0 and single-segment groups pass through untouched.
  {
    const auto single = run_guard(-1, 8192, {4}, {8188}, {0});
    check(single.size() == 1 && !single[0].did_split, "single segment untouched");
    const auto forced = run_guard(0, 8192, {8, 1}, {8184, 8191}, {0, 1});
    check(forced.size() == 1 && !forced[0].did_split, "explicit batch_code bypasses split");
  }

  // 4. All-equal widths that somehow overflow terminate without infinite recursion.
  {
    const auto eq = run_guard(-1, 16, {4, 4}, {13, 13}, {0, 1});
    check(eq.size() == 1 && !eq[0].did_split, "equal-width group terminates safely without empty split");
  }

  std::printf("qwen38-rowguard-host: tested=%lld before_crossed=%lld after_crossed=%lld changed_valid=%lld checks=%d failed=%d\n",
              static_cast<long long>(tested), static_cast<long long>(before_crossed),
              static_cast<long long>(after_crossed), static_cast<long long>(changed_valid),
              g_checks, g_failures);
  return g_failures ? 1 : 0;
}
