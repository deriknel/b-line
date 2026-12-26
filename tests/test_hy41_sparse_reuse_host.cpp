// Host unit tests for Hy4.1 opt-in sparse indexer reuse across speculative verify tokens.
#include "xenithium/arch/hy41/sparse_verify_reuse.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

using namespace xenithium::arch::hy41;

namespace {

int g_fail = 0;
void check(bool ok, const char *what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) ++g_fail;
}

std::vector<int32_t> make_anchor_indices(int anchor_pos, std::mt19937 &rng) {
  std::vector<int32_t> out(kSparseReuseTopK, -1);
  const int own_g = anchor_pos >> 2;
  if (own_g < 512) return out;
  std::vector<int32_t> gs;
  gs.reserve(static_cast<size_t>(own_g));
  for (int g = 0; g < own_g; ++g) gs.push_back(g);
  std::shuffle(gs.begin(), gs.end(), rng);
  gs.resize(511);
  std::sort(gs.begin(), gs.end());
  for (int i = 0; i < 511; ++i) {
    for (int u = 0; u < 4; ++u) out[static_cast<size_t>(i * 4 + u)] = gs[static_cast<size_t>(i)] * 4 + u;
  }
  for (int u = 0; u < 4; ++u) {
    const int32_t tok = own_g * 4 + u;
    out[static_cast<size_t>(2044 + u)] = (tok <= anchor_pos) ? tok : -1;
  }
  return out;
}

}  // namespace

int main() {
  std::mt19937 rng(20261225u);

  // 1. Eligibility gate tests
  {
    const int32_t sl_same[8] = {2, 2, 2, 2, 2, 2, 2, 2};
    const int32_t pos_contig[8] = {4096, 4097, 4098, 4099, 4100, 4101, 4102, 4103};
    const int32_t pos_gap[8] = {4096, 4097, 4099, 4100, 4101, 4102, 4103, 4104};
    const int32_t sl_multi[8] = {0, 0, 0, 0, 1, 1, 1, 1};

    check(!can_reuse_verify_sparse_indices(false, 8, false, sl_same, pos_contig),
          "OFF mode (enabled=false) always disables reuse");
    check(!can_reuse_verify_sparse_indices(true, 1, false, sl_same, pos_contig),
          "rows=1 disables reuse (plain decode unchanged)");
    check(!can_reuse_verify_sparse_indices(true, 17, false, sl_same, pos_contig),
          "rows>16 disables reuse (prefill untouched)");
    check(!can_reuse_verify_sparse_indices(true, 8, false, sl_multi, pos_contig),
          "multi-slot batch disables reuse");
    check(!can_reuse_verify_sparse_indices(true, 8, false, sl_same, pos_gap),
          "non-contiguous chain positions disable reuse");
    check(can_reuse_verify_sparse_indices(true, 8, false, sl_same, pos_contig),
          "single-slot contiguous M=8 chain verify enables reuse");
    check(can_reuse_verify_sparse_indices(true, 8, true, sl_same, pos_gap),
          "single-slot ZE tree enables reuse (tree uses base_pos history)");
  }

  // 2. OFF mode bit-exactness
  {
    const int rows = 8;
    const int32_t slots[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int32_t pos[8] = {8192, 8193, 8194, 8195, 8196, 8197, 8198, 8199};
    std::vector<int32_t> exact(static_cast<size_t>(rows) * kSparseReuseTopK);
    for (int r = 0; r < rows; ++r) {
      const auto a = make_anchor_indices(pos[r], rng);
      std::copy(a.begin(), a.end(), exact.begin() + static_cast<ptrdiff_t>(r * kSparseReuseTopK));
    }
    std::vector<int32_t> out(exact.size(), -99);
    build_reused_verify_indices_block(false, rows, 131072, false, slots, pos, nullptr, exact.data(), out.data());
    check(out == exact, "OFF mode reproduces per-row exact indices bit-for-bit");
  }

  // 3. ON mode chain verify: strict causality, 100% local causal tail coverage, zero duplicates, zero OOB
  {
    bool causal_ok = true;
    bool tail_ok = true;
    bool dedup_sorted_ok = true;
    bool bounds_ok = true;
    const int max_ctx = 131072;

    for (int trial = 0; trial < 100; ++trial) {
      const int rows = 2 + (trial % 15);
      const int base_pos = 2048 + (trial * 791) % 60000;
      std::vector<int32_t> slots(static_cast<size_t>(rows), 1);
      std::vector<int32_t> pos(static_cast<size_t>(rows));
      for (int r = 0; r < rows; ++r) pos[static_cast<size_t>(r)] = base_pos + r;

      const auto anchor = make_anchor_indices(base_pos, rng);
      std::vector<int32_t> exact_in(static_cast<size_t>(rows) * kSparseReuseTopK, -1);
      std::copy(anchor.begin(), anchor.end(), exact_in.begin());

      std::vector<int32_t> out(exact_in.size(), -99);
      build_reused_verify_indices_block(true, rows, max_ctx, false, slots.data(), pos.data(), nullptr,
                                        exact_in.data(), out.data(), kSparseReuseLocalTail);

      for (int r = 0; r < rows; ++r) {
        const int32_t *row = out.data() + static_cast<size_t>(r) * kSparseReuseTopK;
        const int lim = pos[static_cast<size_t>(r)];
        const int tail_lo = std::max(0, lim - kSparseReuseLocalTail + 1);
        std::set<int32_t> seen;
        bool saw_pad = false;
        int32_t prev = -1;
        for (int i = 0; i < kSparseReuseTopK; ++i) {
          const int32_t t = row[i];
          if (t == -1) {
            saw_pad = true;
            continue;
          }
          if (saw_pad) dedup_sorted_ok = false;
          if (t < 0 || t >= max_ctx) bounds_ok = false;
          if (t > lim) causal_ok = false;
          if (t <= prev) dedup_sorted_ok = false;
          prev = t;
          seen.insert(t);
        }
        for (int t = tail_lo; t <= lim; ++t) {
          if (seen.count(t) == 0) tail_ok = false;
        }
      }
    }
    check(causal_ok, "chain ON mode enforces strict causality (token r NEVER attends to > pos_r, 100 blocks)");
    check(tail_ok, "chain ON mode covers 100% of local causal tail [pos_r - 31 .. pos_r] & all in-block tokens");
    check(dedup_sorted_ok, "chain ON mode outputs strictly ascending, duplicate-free indices with trailing -1 pad");
    check(bounds_ok, "chain ON mode produces 0 out-of-range KV indices");
  }

  // 4. ON mode ZE tree verify: strictly historical (< base_pos), 100% recent historical tail [base_pos-32 .. base_pos-1]
  {
    const int rows = 8;
    const int base_pos = 16384;
    const int max_ctx = 131072;
    const int32_t slots[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int32_t pos[8] = {base_pos, base_pos + 1, base_pos + 2, base_pos + 3,
                            base_pos + 4, base_pos + 5, base_pos + 6, base_pos + 7};
    const int32_t hist_pos[8] = {base_pos - 1, base_pos - 1, base_pos - 1, base_pos - 1,
                                 base_pos - 1, base_pos - 1, base_pos - 1, base_pos - 1};
    const auto anchor = make_anchor_indices(base_pos - 1, rng);
    std::vector<int32_t> exact_in(static_cast<size_t>(rows) * kSparseReuseTopK, -1);
    std::copy(anchor.begin(), anchor.end(), exact_in.begin());

    std::vector<int32_t> out(exact_in.size(), -99);
    build_reused_verify_indices_block(true, rows, max_ctx, true, slots, pos, hist_pos, exact_in.data(), out.data());

    bool tree_strict_hist = true;
    bool tree_tail_ok = true;
    bool tree_broadcast_ident = true;
    for (int r = 0; r < rows; ++r) {
      const int32_t *row = out.data() + static_cast<size_t>(r) * kSparseReuseTopK;
      std::set<int32_t> seen;
      for (int i = 0; i < kSparseReuseTopK; ++i) {
        if (row[i] != out[static_cast<size_t>(i)]) tree_broadcast_ident = false;
        if (row[i] >= 0) {
          if (row[i] >= base_pos) tree_strict_hist = false;
          seen.insert(row[i]);
        }
      }
      for (int t = base_pos - kSparseReuseLocalTail; t < base_pos; ++t) {
        if (seen.count(t) == 0) tree_tail_ok = false;
      }
    }
    check(tree_strict_hist, "ZE tree ON mode keeps all sparse indices strictly historical (< base_pos)");
    check(tree_tail_ok, "ZE tree ON mode covers 100% of recent historical tail [base_pos - 32 .. base_pos - 1]");
    check(tree_broadcast_ident, "ZE tree ON mode broadcasts identical historical top-K to all tree nodes");
  }

  // 5. Exact 2047 -> 2048 seam safety
  {
    const int rows = 8;
    const int32_t slots[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int32_t pos[8] = {2044, 2045, 2046, 2047, 2048, 2049, 2050, 2051};
    std::vector<int32_t> garbage(static_cast<size_t>(rows) * kSparseReuseTopK, 9999999);
    std::vector<int32_t> out(garbage.size(), -99);
    build_reused_verify_indices_block(true, rows, 4096, false, slots, pos, nullptr, garbage.data(), out.data());

    bool seam_ok = true;
    for (int r = 0; r < rows; ++r) {
      const int32_t *row = out.data() + static_cast<size_t>(r) * kSparseReuseTopK;
      const int lim = pos[r];
      const int exp_lo = std::max(0, lim - (kSparseReuseTopK - 1));
      const int exp_cnt = lim - exp_lo + 1;
      for (int i = 0; i < exp_cnt; ++i) {
        if (row[i] != exp_lo + i) seam_ok = false;
      }
      for (int i = exp_cnt; i < kSparseReuseTopK; ++i) {
        if (row[i] != -1) seam_ok = false;
      }
    }
    check(seam_ok, "2047->2048 seam (anchor_pos=2044, rows=8) fills exact causal contiguous window with 0 garbage");
  }

  // 6. Adversarial anchor input with duplicates, negative sentinels, and OOB entries
  {
    std::vector<int32_t> adv(kSparseReuseTopK, -1);
    adv[0] = 10;
    adv[1] = 10;
    adv[2] = -5;
    adv[3] = 500;
    adv[4] = 500;
    adv[5] = 99999;
    std::vector<int32_t> out(kSparseReuseTopK, -99);
    build_reused_verify_indices_row(adv.data(), 4096, 4100, 4096, 8192, false, out.data(), kSparseReuseLocalTail);
    const int exp_tail_lo = 4100 - kSparseReuseLocalTail + 1;
    const size_t exp_end = static_cast<size_t>(2 + kSparseReuseLocalTail);
    bool adv_ok = (out[0] == 10 && out[1] == 500 && out[2] == exp_tail_lo &&
                   out[exp_end - 1] == 4100 && out[exp_end] == -1);
    check(adv_ok, "adversarial anchor (dups, negatives, future OOB) deduplicated and strictly clamped");
  }

  if (g_fail != 0) {
    std::fprintf(stderr, "test_hy41_sparse_reuse_host: %d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("test_hy41_sparse_reuse_host: ALL CHECKS PASS\n");
  return 0;
}
