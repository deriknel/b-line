// SPDX-License-Identifier: Apache-2.0
#include "xenithium/core/suffix_drafter.hpp"

#include <algorithm>
#include <cmath>

namespace xenithium::core {

SuffixDrafterV5::SuffixDrafterV5(Config cfg)
    : cfg_(cfg), head2_(1u << kHashBits, -1), head4_(1u << kHashBits, -1) {}

uint32_t SuffixDrafterV5::hash2(int32_t a, int32_t b) {
  uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ull) ^
               (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ull);
  h ^= h >> 30;
  h *= 0x94d049bb133111ebull;
  return static_cast<uint32_t>((h >> 32) ^ h) & kHashMask;
}

uint32_t SuffixDrafterV5::hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
  uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a));
  h = (h * 0x9e3779b97f4a7c15ull) ^ static_cast<uint64_t>(static_cast<uint32_t>(b));
  h = (h * 0xbf58476d1ce4e5b9ull) ^ static_cast<uint64_t>(static_cast<uint32_t>(c));
  h = (h * 0x94d049bb133111ebull) ^ static_cast<uint64_t>(static_cast<uint32_t>(d));
  h ^= h >> 29;
  return static_cast<uint32_t>((h >> 32) ^ h) & kHashMask;
}

void SuffixDrafterV5::index_pos(int32_t pos) {
  if (pos >= 1) {
    const uint32_t h2 = hash2(stream_[static_cast<size_t>(pos - 1)], stream_[static_cast<size_t>(pos)]);
    prev2_[static_cast<size_t>(pos)] = head2_[h2];
    head2_[h2] = pos;
  }
  if (pos >= 3) {
    const uint32_t h4 = hash4(stream_[static_cast<size_t>(pos - 3)], stream_[static_cast<size_t>(pos - 2)],
                              stream_[static_cast<size_t>(pos - 1)], stream_[static_cast<size_t>(pos)]);
    prev4_[static_cast<size_t>(pos)] = head4_[h4];
    head4_[h4] = pos;
  }
}

void SuffixDrafterV5::reset(const int32_t *prompt_tokens, size_t n) {
  std::fill(head2_.begin(), head2_.end(), -1);
  std::fill(head4_.begin(), head4_.end(), -1);
  stream_.clear();
  prev2_.clear();
  prev4_.clear();
  edit_cursor_ = -1;
  edit_miss_ = 0;
  streak_ = 0;
  if (!prompt_tokens || n == 0) return;

  const size_t cap = static_cast<size_t>(std::max(1, cfg_.max_index_tokens));
  const size_t start = (n > cap) ? (n - cap) : 0;
  const size_t keep = n - start;
  stream_.reserve(keep + 1024);
  prev2_.reserve(keep + 1024);
  prev4_.reserve(keep + 1024);
  for (size_t i = 0; i < keep; ++i) {
    const int32_t pos = static_cast<int32_t>(stream_.size());
    stream_.push_back(prompt_tokens[start + i]);
    prev2_.push_back(-1);
    prev4_.push_back(-1);
    index_pos(pos);
  }
}

void SuffixDrafterV5::append(int32_t token) {
  const int32_t pos = static_cast<int32_t>(stream_.size());
  stream_.push_back(token);
  prev2_.push_back(-1);
  prev4_.push_back(-1);
  index_pos(pos);
}

void SuffixDrafterV5::append(const int32_t *tokens, size_t n) {
  if (!tokens || n == 0) return;
  for (size_t i = 0; i < n; ++i) append(tokens[i]);
}

void SuffixDrafterV5::on_step_result(bool was_burst, int accepted_drafts, int emitted_total, int32_t prev_src_pos) {
  if (was_burst && accepted_drafts >= 3 && prev_src_pos >= 0) {
    const int32_t next_cur = prev_src_pos + accepted_drafts;
    if (next_cur > 0 && next_cur < static_cast<int32_t>(stream_.size())) {
      edit_cursor_ = next_cur;
      edit_miss_ = 0;
      streak_ = std::min(streak_ + 1, 16);
      return;
    }
  }
  streak_ = 0;
  if (edit_cursor_ >= 0) {
    edit_miss_ += std::max(1, emitted_total);
    if (edit_miss_ > cfg_.max_edit_miss) {
      edit_cursor_ = -1;
      edit_miss_ = 0;
    }
  }
}

int SuffixDrafterV5::match_back(int32_t cand_end, int32_t hist_end, int max_check) const {
  int ml = 0;
  while (ml < max_check && cand_end - ml >= 0 && hist_end - ml >= 0 &&
         stream_[static_cast<size_t>(cand_end - ml)] == stream_[static_cast<size_t>(hist_end - ml)]) {
    ++ml;
  }
  return ml;
}

SuffixDrafterV5::Proposal SuffixDrafterV5::propose(int cap, bool allow_tree) const {
  Proposal out;
  const int eff_cap = std::clamp(cap, 0, cfg_.max_burst_drafts);
  const int32_t n = static_cast<int32_t>(stream_.size());
  if (eff_cap < 1 || n < 4) return out;
  const int32_t tail = n - 1;

  // 1. Direct Active Edit-Cursor Continuation (ml >= 2)
  if (edit_cursor_ >= 2 && edit_miss_ == 0 && edit_cursor_ < tail) {
    const int32_t cand_end = edit_cursor_ - 1;
    const int ml = match_back(cand_end, tail, 32);
    if (ml >= 2) {
      const int avail = std::min(eff_cap, tail - edit_cursor_);
      if (avail >= std::min(cfg_.min_chain_span, eff_cap)) {
        out.kind = Kind::burst_chain;
        out.match_len = ml;
        out.src_pos = edit_cursor_;
        out.via_bridge = true;
        out.drafts.assign(stream_.begin() + edit_cursor_, stream_.begin() + edit_cursor_ + avail);
        return out;
      }
    }
  }

  // 2. Edit-Bridge Local Window Re-Sync ([edit_cursor - bridge_back, edit_cursor + bridge_ahead])
  if (edit_cursor_ >= 2 && edit_miss_ > 0 && edit_miss_ <= cfg_.max_edit_miss) {
    const int32_t lo = std::max<int32_t>(2, edit_cursor_ - cfg_.bridge_back);
    const int32_t hi = std::min<int32_t>(tail - cfg_.min_chain_span, edit_cursor_ + cfg_.bridge_ahead);
    int best_ml = 0;
    int32_t best_src = -1;
    int best_dist = 1 << 20;
    int count_ml2 = 0;
    for (int32_t src = lo; src <= hi; ++src) {
      const int ml = match_back(src - 1, tail, 16);
      if (ml < 2) continue;
      if (ml == 2) ++count_ml2;
      const int dist = std::abs(src - (edit_cursor_ + edit_miss_));
      if (ml > best_ml || (ml == best_ml && dist < best_dist)) {
        best_ml = ml;
        best_src = src;
        best_dist = dist;
      }
    }
    if (best_src >= 0 && (best_ml >= 3 || (best_ml == 2 && count_ml2 == 1))) {
      const int avail = std::min(eff_cap, tail - best_src);
      if (avail >= std::min(cfg_.min_chain_span, eff_cap)) {
        out.kind = Kind::burst_chain;
        out.match_len = best_ml;
        out.src_pos = best_src;
        out.via_bridge = true;
        out.drafts.assign(stream_.begin() + best_src, stream_.begin() + best_src + avail);
        return out;
      }
    }
  }

  // 3. Global 4-Gram Exact Longest-Suffix Lookup
  {
    const uint32_t h4 = hash4(stream_[static_cast<size_t>(tail - 3)], stream_[static_cast<size_t>(tail - 2)],
                              stream_[static_cast<size_t>(tail - 1)], stream_[static_cast<size_t>(tail)]);
    int best_ml = 0;
    int32_t best_src = -1;
    int walked = 0;
    for (int32_t p = head4_[h4]; p >= 3 && walked < kMaxChainWalk; p = prev4_[static_cast<size_t>(p)]) {
      if (p >= tail - 1) continue;
      ++walked;
      const int avail = tail - (p + 1);
      if (avail < std::min(cfg_.min_chain_span, eff_cap)) continue;
      const int ml = match_back(p, tail, 64);
      if (ml > best_ml) {
        best_ml = ml;
        best_src = p + 1;
        if (best_ml >= 32) break;
      }
    }
    if (best_src >= 0 && best_ml >= cfg_.min_cold_match) {
      const int avail = std::min(eff_cap, tail - best_src);
      out.kind = Kind::burst_chain;
      out.match_len = best_ml;
      out.src_pos = best_src;
      out.drafts.assign(stream_.begin() + best_src, stream_.begin() + best_src + avail);
      return out;
    }
  }

  // 4. Optional Multi-Branch 16-Node Suffix Tree (when 2..4 distinct ml == 2..3 sites exist)
  if (allow_tree && eff_cap >= 4 && cfg_.max_tree_nodes >= 5) {
    const uint32_t h2 = hash2(stream_[static_cast<size_t>(tail - 1)], stream_[static_cast<size_t>(tail)]);
    struct Branch {
      int32_t src;
      int ml;
    };
    std::vector<Branch> branches;
    branches.reserve(4);
    int walked = 0;
    for (int32_t p = head2_[h2]; p >= 1 && walked < kMaxChainWalk; p = prev2_[static_cast<size_t>(p)]) {
      if (p >= tail - 2) continue;
      ++walked;
      const int ml = match_back(p, tail, 16);
      if (ml < 2) continue;
      const int32_t src = p + 1;
      const int32_t first_tok = stream_[static_cast<size_t>(src)];
      bool dup = false;
      for (const auto &b : branches) {
        if (stream_[static_cast<size_t>(b.src)] == first_tok) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        branches.push_back({src, ml});
        if (branches.size() == 4) break;
      }
    }
    if (branches.size() >= 2) {
      std::sort(branches.begin(), branches.end(), [](const Branch &a, const Branch &b) {
        return (a.ml != b.ml) ? (a.ml > b.ml) : (a.src > b.src);
      });
      const int max_drafts = std::min(eff_cap, cfg_.max_tree_nodes - 1);
      const int per_branch = std::max(2, max_drafts / static_cast<int>(branches.size()));
      out.kind = Kind::suffix_tree;
      out.match_len = branches[0].ml;
      out.src_pos = branches[0].src;
      out.parents.clear();
      out.parents.push_back(-1);
      out.drafts.clear();
      for (const auto &b : branches) {
        int parent = 0;
        const int take = std::min({per_branch, tail - b.src, max_drafts - static_cast<int>(out.drafts.size())});
        for (int j = 0; j < take; ++j) {
          out.drafts.push_back(stream_[static_cast<size_t>(b.src + j)]);
          out.parents.push_back(parent);
          parent = static_cast<int>(out.drafts.size());
        }
        if (static_cast<int>(out.drafts.size()) >= max_drafts) break;
      }
      if (!out.drafts.empty()) return out;
      out.kind = Kind::none;
      out.parents.clear();
    }
  }

  return out;
}

}  // namespace xenithium::core
