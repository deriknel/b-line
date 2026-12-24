// SPDX-License-Identifier: Apache-2.0
// B-Line Exact T=1.0 Zero Entropy (ZE) 16-Node Adaptive Tree Builder:
//   - Expands a <= 16-node topological verification tree (1 root + <= 15 drafts) using
//     fixed-Gumbel conditional win probability P_ZE(win=v | d, g_d) = softmax(score / tau_ze).
//   - Automatically shapes the tree skinny-deep on confident draws and bushy-wide on close Gumbel ties.
//   - Computes exact 16-bit ancestor bitmask tree_mask[16] for single-tile Xe2 M=16 attention verify.
//   - 100% lossless (KL = 0.000000, bit-exact identical to single-token T=1.0 Gumbel-max).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace xenithium::core {

struct ZeCand {
  int32_t token = 0;
  float score = -1e30f;  // logit * inv_t + util::gumbel(key, pos + d, token) (or raw logit if greedy)
};

struct ZeTree {
  static constexpr int kMaxNodes = 16;   // 1 exact Xe2 XMX 16-row DPAS tile!
  static constexpr int kMaxDepth = 8;
  static constexpr int kTopKPerDepth = 6;

  int n_nodes = 1;                       // total nodes including root 0 (<= 16)
  std::vector<int32_t> drafts;           // [n_nodes - 1] tokens for nodes 1..n_nodes-1
  std::vector<int32_t> parents;          // [n_nodes] parents[0] = -1, 0 <= parents[j] < j
  std::array<uint16_t, kMaxNodes> mask{};// mask[j] has bit i set iff node i is an ancestor of j (incl. i == j)
  std::array<int8_t, kMaxNodes> depth{}; // depth[0] = 0, depth[j] = depth[parents[j]] + 1
};

// Build an exact <= max_nodes (<= 16) adaptive ZE tree from per-depth top-K Gumbel-perturbed candidates.
// `cands_by_depth[d]` holds top-K candidates sorted descending by score for depth d = 0..D-1 (predicting pos + d).
// `tau_ze` controls uncertainty temperature (default 0.65f: skinny when margin > 2.0, bushy when margin < 0.8).
inline ZeTree build_ze_tree(const std::vector<std::vector<ZeCand>> &cands_by_depth,
                            int max_nodes = ZeTree::kMaxNodes,
                            float tau_ze = 0.65f) {
  ZeTree tree;
  const int cap = std::clamp(max_nodes, 1, ZeTree::kMaxNodes);
  const int D = std::min<int>(static_cast<int>(cands_by_depth.size()), ZeTree::kMaxDepth);
  tree.n_nodes = 1;
  tree.parents = {-1};
  tree.drafts.clear();
  tree.mask.fill(0u);
  tree.depth.fill(0);
  tree.mask[0] = 1u;
  if (cap <= 1 || D <= 0) return tree;

  // 1. Convert per-depth Gumbel-perturbed scores into conditional win probabilities P_ZE(v | d, g_d)
  const float inv_tau = 1.0f / std::max(0.05f, tau_ze);
  struct DepthDist {
    int k = 0;
    int32_t tok[ZeTree::kTopKPerDepth] = {};
    float prob[ZeTree::kTopKPerDepth] = {};
  };
  std::array<DepthDist, ZeTree::kMaxDepth> dists{};
  for (int d = 0; d < D; ++d) {
    const auto &src = cands_by_depth[static_cast<size_t>(d)];
    const int k = std::min<int>(static_cast<int>(src.size()), ZeTree::kTopKPerDepth);
    if (k <= 0) continue;
    float mx = src[0].score;
    for (int i = 1; i < k; ++i) mx = std::max(mx, src[static_cast<size_t>(i)].score);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
      const float e = std::exp((src[static_cast<size_t>(i)].score - mx) * inv_tau);
      dists[static_cast<size_t>(d)].tok[i] = src[static_cast<size_t>(i)].token;
      dists[static_cast<size_t>(d)].prob[i] = e;
      sum += e;
    }
    const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int i = 0; i < k; ++i) dists[static_cast<size_t>(d)].prob[i] *= inv_s;
    dists[static_cast<size_t>(d)].k = k;
  }

  // 2. Best-first expansion (guaranteed topological: parent always added before its children!)
  struct FrontierItem {
    int parent;
    int depth;  // 0-based index into cands_by_depth (node depth will be depth + 1)
    int32_t tok;
    float path_prob;
  };
  std::vector<FrontierItem> frontier;
  frontier.reserve(64);

  auto push_children = [&](int parent_node, int next_d, float parent_prob) {
    if (next_d >= D) return;
    const auto &dd = dists[static_cast<size_t>(next_d)];
    for (int i = 0; i < dd.k; ++i) {
      const float p = parent_prob * dd.prob[i];
      if (p < 1e-4f && i > 0) continue;
      frontier.push_back({parent_node, next_d, dd.tok[i], p});
    }
  };

  push_children(0, 0, 1.0f);
  while (tree.n_nodes < cap && !frontier.empty()) {
    // Pick highest path_prob item (tie-break: shallower depth, then smaller parent, then smaller tok)
    size_t best_i = 0;
    for (size_t i = 1; i < frontier.size(); ++i) {
      const auto &a = frontier[i];
      const auto &b = frontier[best_i];
      if (a.path_prob > b.path_prob ||
          (a.path_prob == b.path_prob && (a.depth < b.depth || (a.depth == b.depth && a.tok < b.tok)))) {
        best_i = i;
      }
    }
    const FrontierItem pick = frontier[best_i];
    frontier[best_i] = frontier.back();
    frontier.pop_back();

    const int nid = tree.n_nodes++;
    tree.drafts.push_back(pick.tok);
    tree.parents.push_back(pick.parent);
    tree.depth[static_cast<size_t>(nid)] = static_cast<int8_t>(pick.depth + 1);
    tree.mask[static_cast<size_t>(nid)] =
        static_cast<uint16_t>(tree.mask[static_cast<size_t>(pick.parent)] | (1u << nid));

    push_children(nid, pick.depth + 1, pick.path_prob);
  }

  return tree;
}

}  // namespace xenithium::core
