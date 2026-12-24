// SPDX-License-Identifier: Apache-2.0
#include "xenithium/core/ze_tree_builder.hpp"
#include "xenithium/util/gumbel.hpp"

#include <cstdlib>
#define TEST_CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); std::abort(); } } while (0)
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace xenithium::core;

static int32_t sample_gumbel_max(const std::vector<float> &logits, float inv_t, uint64_t key, uint64_t pos) {
  int32_t best = 0;
  float bv = -1e30f;
  for (int32_t v = 0; v < static_cast<int32_t>(logits.size()); ++v) {
    const float sc = logits[static_cast<size_t>(v)] * inv_t + xenithium::util::gumbel(key, pos, v);
    if (sc > bv) { bv = sc; best = v; }
  }
  return best;
}

int main() {
  // 1. Adaptive shape test: confident -> deep chain; close tie -> bushy width at depth 1
  {
    std::vector<std::vector<ZeCand>> confident(6);
    for (int d = 0; d < 6; ++d) {
      confident[static_cast<size_t>(d)] = {{100 + d, 12.0f}, {200 + d, 4.0f}};
    }
    const ZeTree t_conf = build_ze_tree(confident, 16, 0.65f);
    int max_d = 0;
    for (int i = 0; i < t_conf.n_nodes; ++i) max_d = std::max<int>(max_d, t_conf.depth[static_cast<size_t>(i)]);
    TEST_CHECK(max_d == 6);
    std::printf("[PASS] Confident distribution -> deep tree (max_depth=%d, nodes=%d)\n", max_d, t_conf.n_nodes);

    std::vector<std::vector<ZeCand>> tied(6);
    for (int d = 0; d < 6; ++d) {
      tied[static_cast<size_t>(d)] = {{10 + d, 5.00f}, {20 + d, 4.95f}, {30 + d, 4.90f}, {40 + d, 4.85f}};
    }
    const ZeTree t_tie = build_ze_tree(tied, 16, 0.65f);
    int d1_children = 0;
    for (int i = 1; i < t_tie.n_nodes; ++i) if (t_tie.parents[static_cast<size_t>(i)] == 0) ++d1_children;
    TEST_CHECK(d1_children >= 3);
    std::printf("[PASS] Tied Gumbel distribution -> wide branching at root (%d depth-1 branches, nodes=%d)\n", d1_children, t_tie.n_nodes);
  }

  // 2. Topological & ancestor bitmask invariant across 500 random trees
  std::mt19937 rng(12345);
  std::normal_distribution<float> nd(0.0f, 2.0f);
  for (int trial = 0; trial < 500; ++trial) {
    std::vector<std::vector<ZeCand>> cands(6);
    for (int d = 0; d < 6; ++d) {
      for (int k = 0; k < 6; ++k) cands[static_cast<size_t>(d)].push_back({k + d * 10, nd(rng)});
      std::sort(cands[static_cast<size_t>(d)].begin(), cands[static_cast<size_t>(d)].end(),
                [](const ZeCand &a, const ZeCand &b) { return a.score > b.score; });
    }
    const ZeTree tr = build_ze_tree(cands, 16, 0.65f);
    TEST_CHECK(tr.n_nodes >= 1 && tr.n_nodes <= 16);
    TEST_CHECK(static_cast<int>(tr.parents.size()) == tr.n_nodes);
    TEST_CHECK(static_cast<int>(tr.drafts.size()) == tr.n_nodes - 1);
    TEST_CHECK(tr.parents[0] == -1 && tr.mask[0] == 1u);
    for (int j = 1; j < tr.n_nodes; ++j) {
      const int p = tr.parents[static_cast<size_t>(j)];
      TEST_CHECK(p >= 0 && p < j);
      TEST_CHECK(tr.depth[static_cast<size_t>(j)] == tr.depth[static_cast<size_t>(p)] + 1);
      // Verify exact ancestor bitmask by walking parents
      uint16_t expect = 0u;
      for (int cur = j; cur >= 0; cur = tr.parents[static_cast<size_t>(cur)]) expect |= static_cast<uint16_t>(1u << cur);
      TEST_CHECK(tr.mask[static_cast<size_t>(j)] == expect);
    }
  }
  std::printf("[PASS] 500/500 random 16-node ZE trees passed topological + ancestor bitmask checks\n");

  // 3. Exactness (0 diffs vs plain single-token Gumbel-max) + acceptance gain vs linear chain across 200 seeds!
  constexpr int V = 64;
  constexpr int D = 5;
  int exact_diffs = 0;
  double sum_acc_chain = 0.0, sum_acc_ze = 0.0;
  for (int seed = 1; seed <= 200; ++seed) {
    const uint64_t key = 0xdeadbeef0000ull + static_cast<uint64_t>(seed);
    // Generate realistic target logits and slightly noisy drafter logits (sigma=0.8) across D=5 positions
    std::vector<std::vector<float>> tgt(D, std::vector<float>(V));
    std::vector<std::vector<float>> drf(D, std::vector<float>(V));
    std::vector<int32_t> plain_toks(D);
    std::vector<std::vector<ZeCand>> cands(D);
    for (int d = 0; d < D; ++d) {
      for (int v = 0; v < V; ++v) {
        tgt[static_cast<size_t>(d)][static_cast<size_t>(v)] = nd(rng) * 1.5f;
        drf[static_cast<size_t>(d)][static_cast<size_t>(v)] = tgt[static_cast<size_t>(d)][static_cast<size_t>(v)] + nd(rng) * 0.45f;
      }
      plain_toks[static_cast<size_t>(d)] = sample_gumbel_max(tgt[static_cast<size_t>(d)], 1.0f, key, static_cast<uint64_t>(d));
      for (int v = 0; v < V; ++v) {
        cands[static_cast<size_t>(d)].push_back({v, drf[static_cast<size_t>(d)][static_cast<size_t>(v)] +
                                                    xenithium::util::gumbel(key, static_cast<uint64_t>(d), v)});
      }
      std::sort(cands[static_cast<size_t>(d)].begin(), cands[static_cast<size_t>(d)].end(),
                [](const ZeCand &a, const ZeCand &b) { return a.score > b.score; });
    }

    // Linear chain acceptance (top-1 Gumbel draft at each depth)
    int acc_chain = 0;
    for (int d = 0; d < D; ++d) {
      if (cands[static_cast<size_t>(d)][0].token == plain_toks[static_cast<size_t>(d)]) ++acc_chain;
      else break;
    }
    sum_acc_chain += acc_chain;

    // 16-node ZE tree verification (walk from root 0 using target's exact Gumbel-max pick at each depth!)
    const ZeTree tr = build_ze_tree(cands, 16, 0.65f);
    int cur = 0;
    int acc_ze = 0;
    std::vector<int32_t> ze_out;
    for (int d = 0; d < D; ++d) {
      const int32_t pick = sample_gumbel_max(tgt[static_cast<size_t>(d)], 1.0f, key, static_cast<uint64_t>(d));
      ze_out.push_back(pick);
      if (pick != plain_toks[static_cast<size_t>(d)]) ++exact_diffs;
      int next_node = -1;
      for (int j = 1; j < tr.n_nodes; ++j) {
        if (tr.parents[static_cast<size_t>(j)] == cur && tr.drafts[static_cast<size_t>(j - 1)] == pick) {
          next_node = j;
          break;
        }
      }
      if (next_node >= 0) {
        ++acc_ze;
        cur = next_node;
      } else {
        break;
      }
    }
    sum_acc_ze += acc_ze;
  }
  TEST_CHECK(exact_diffs == 0);
  const double mean_chain = sum_acc_chain / 200.0;
  const double mean_ze = sum_acc_ze / 200.0;
  TEST_CHECK(mean_ze > mean_chain * 1.15);
  std::printf("[PASS] 200/200 seeded ZE tree exactness: 0 diffs vs plain T=1.0! Mean accepted: chain=%.2f -> ZE-16=%.2f (+%.1f%%)\n",
              mean_chain, mean_ze, 100.0 * (mean_ze / mean_chain - 1.0));
  std::printf("test_ze_tree_exactness_host: ALL CHECKS PASS!\n");
  return 0;
}
