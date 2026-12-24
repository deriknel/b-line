// SPDX-License-Identifier: Apache-2.0
// B-Line Lossless BurstEdit M=32 (SuffixDrafterV5):
//   - Zero-VRAM, 100% lossless (KL = 0.000000) prompt + online-generation suffix drafter
//   - Edit-Bridge local cursor re-sync across 1..12 token code edits ([cursor - 8, cursor + 48])
//   - Fixed M=32 Xe2 XMX-aligned burst chains + 16-node multi-branch suffix trees
//   - Opt-in via --burst-edit 1 (default OFF per docs/RELEASE-CONDITIONS.md)
#pragma once

#include <cstdint>
#include <vector>

namespace xenithium::core {

class SuffixDrafterV5 {
 public:
  enum class Kind : uint8_t { none = 0, burst_chain = 1, suffix_tree = 2 };

  struct Config {
    int max_burst_drafts = 31;     // M=32 total rows (1 root + 31 drafts)
    int max_tree_nodes = 16;       // 1 root + up to 15 tree draft nodes
    int min_cold_match = 4;        // minimum cold suffix match length for chain
    int min_chain_span = 4;        // minimum draft tokens to fire a chain
    int bridge_back = 8;           // Edit-Bridge local scan window behind cursor
    int bridge_ahead = 48;         // Edit-Bridge local scan window ahead of cursor
    int max_edit_miss = 12;        // max consecutive miss tokens while Edit-Bridge stays armed
    int max_index_tokens = 131072; // cap indexed prompt tokens (keeps build < 2 ms @ 32K)
  };

  struct Proposal {
    Kind kind = Kind::none;
    std::vector<int32_t> drafts;   // draft tokens (excluding root); length <= max_burst_drafts (or max_tree_nodes - 1)
    std::vector<int32_t> parents;  // empty for burst_chain; length = drafts.size() + 1 for suffix_tree (parents[0] = -1)
    int match_len = 0;             // matched suffix length
    int32_t src_pos = -1;          // source position in combined stream where drafts[0] came from
    bool via_bridge = false;       // true if snapped via Edit-Bridge local cursor
  };

  SuffixDrafterV5() : SuffixDrafterV5(Config{}) {}
  explicit SuffixDrafterV5(Config cfg);

  void reset(const int32_t *prompt_tokens, size_t n);
  void append(int32_t token);
  void append(const int32_t *tokens, size_t n);
  void on_step_result(bool was_burst, int accepted_drafts, int emitted_total, int32_t prev_src_pos);
  Proposal propose(int cap, bool allow_tree = true) const;

  size_t size() const { return stream_.size(); }
  int32_t edit_cursor() const { return edit_cursor_; }
  int edit_miss_tokens() const { return edit_miss_; }
  int streak() const { return streak_; }

 private:
  static constexpr uint32_t kHashBits = 16;  // 65,536 buckets (256 KB head table, L2-resident!)
  static constexpr uint32_t kHashMask = (1u << kHashBits) - 1u;
  static constexpr int kMaxChainWalk = 24;   // bounded per-bucket walk -> guaranteed O(1) < 5 us propose!

  static uint32_t hash2(int32_t a, int32_t b);
  static uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d);

  void index_pos(int32_t pos);
  int match_back(int32_t cand_end, int32_t hist_end, int max_check) const;

  Config cfg_;
  std::vector<int32_t> stream_;
  std::vector<int32_t> head2_;
  std::vector<int32_t> prev2_;
  std::vector<int32_t> head4_;
  std::vector<int32_t> prev4_;

  int32_t edit_cursor_ = -1;
  int edit_miss_ = 0;
  int streak_ = 0;
};

}  // namespace xenithium::core
