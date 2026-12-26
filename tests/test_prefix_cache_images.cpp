// Host-only gate for B-Line v1.5.4 Content-Hashed Post-Image KV Prefix Caching:
//   1. FIPS 180-4 SHA-256 vectors + 128-bit media digest sensitivity (1 pixel, dims, tag, max_pixels).
//   2. media_lcp2() & clamp invariants (identical image w/ new virtual ids, 1-px modified image w/ reused
//      virtual ids, 2-image partial hit, Pixtral explicit_ids structural tokens, mid-image truncation,
//      malformed spans, un-hashed virtual tokens, text-only parity).
//   3. BatchEngine RAM prefix cache:
//      - Identical image multi-turn cache HIT past image (different ephemeral virtual ids).
//      - 1-pixel modified image cache MISS cleanly before image (even with identical virtual ids).
//      - 2-image chat: HIT past image 1 + middle text, MISS cleanly at modified image 2 start.
//      - Mid-image alignment / prefix_mark clamp: never snapshots or resumes strictly inside an image span.
//      - Text-only prefix caching unchanged.
//   4. Tier-2 KvSpillIndex ver=1 (text-only backward compat) and ver=2 (media_spans persistence + anti-collision)
//      + full BatchEngine Tier-2 eviction & reload over an image-bearing prefix.
//   5. MediaEmbLruCache bounded LRU behavior (ViT skip on cache hit, 1-px miss, LRU eviction, cap=0 disable) and its
//      XEN_VISION_EMB_CACHE_MB size.
//
// No GPU, no checkpoint, no network.
// Copyright 2026 nxtlvltech. Apache-2.0 (see LICENSE, NOTICE).
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/core/media_span.hpp"
#include "xenithium/model/kv_spill.hpp"

namespace core = xenithium::core;
namespace model = xenithium::model;

namespace {

int g_failures = 0;

void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

std::string sha256_hex_of(const std::string &s) {
  core::MediaSha256 h;
  h.update(s.data(), s.size());
  uint8_t d[32];
  h.finish(d);
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (int i = 0; i < 32; ++i) {
    out[static_cast<size_t>(i * 2 + 0)] = kHex[(d[i] >> 4) & 0xf];
    out[static_cast<size_t>(i * 2 + 1)] = kHex[d[i] & 0xf];
  }
  return out;
}

constexpr int32_t kEos = 0;
constexpr int64_t kVocab = 512;

// Scripted StepModel that records every token fed to prefill, every snapshot position taken,
// and computes deterministic outputs from canonical token history (mapping each virtual token id
// through a canonical content table so identical images produce identical model states regardless
// of ephemeral virtual token ids, while modified images produce distinct states).
class ScriptedVisionModel final : public core::StepModel {
 public:
  ScriptedVisionModel(int slots, int snap_cap, int align, int chunk, bool enable_spill = false)
      : slots_(slots),
        snap_cap_(snap_cap),
        align_(align),
        chunk_(chunk),
        spill_(enable_spill),
        slot_hist_(static_cast<size_t>(slots)),
        slot_live_(static_cast<size_t>(slots), false),
        snaps_(static_cast<size_t>(snap_cap)) {}

  // Map a virtual token id -> canonical value (simulating content-derived vision embeddings).
  void bind_virtual_range(int32_t base, int count, uint64_t content_tag) {
    std::lock_guard<std::mutex> lk(mu_);
    for (int i = 0; i < count; ++i) {
      virt_canon_[base + i] = static_cast<uint64_t>(content_tag * 1315423911ull + static_cast<uint64_t>(i) + 1ull);
    }
  }

  int64_t vocab() const override { return kVocab; }
  int64_t capacity() const override { return 4096; }
  int slots() const override { return slots_; }
  int max_rows() const override { return slots_; }
  int prefill_chunk() const override { return chunk_; }
  int snap_capacity() const override { return snap_cap_; }
  int snap_align() const override { return align_; }
  bool snap_live(int slot) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return slot >= 0 && slot < slots_ && slot_live_[static_cast<size_t>(slot)] &&
           !slot_hist_[static_cast<size_t>(slot)].empty();
  }

  void begin(int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    slot_hist_[static_cast<size_t>(slot)].clear();
    slot_live_[static_cast<size_t>(slot)] = true;
  }

  void resume(int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    slot_live_[static_cast<size_t>(slot)] = true;
  }

  void prefill(int slot, const int32_t *tokens, int m, int32_t next) override {
    (void)next;
    std::lock_guard<std::mutex> lk(mu_);
    auto &h = slot_hist_[static_cast<size_t>(slot)];
    const int64_t start_pos = static_cast<int64_t>(h.size());
    prefill_calls_.push_back({slot, start_pos, m});
    for (int i = 0; i < m; ++i) {
      const int32_t t = tokens[i];
      prefilled_tokens_.push_back(t);
      h.push_back(canon_of_locked(t));
    }
    pf_slot_ = slot;
  }

  int32_t prefill_pick() override {
    std::lock_guard<std::mutex> lk(mu_);
    return pick_of(slot_hist_[static_cast<size_t>(pf_slot_)]);
  }

  void prefill_logits(std::vector<float> &row) override {
    std::lock_guard<std::mutex> lk(mu_);
    row.assign(static_cast<size_t>(kVocab), -5.0f);
    row[static_cast<size_t>(pick_of(slot_hist_[static_cast<size_t>(pf_slot_)]))] = 10.0f;
  }

  void step(const std::vector<int> &sl, const int32_t *t) override {
    std::lock_guard<std::mutex> lk(mu_);
    picks_.clear();
    for (size_t i = 0; i < sl.size(); ++i) {
      auto &h = slot_hist_[static_cast<size_t>(sl[i])];
      h.push_back(canon_of_locked(t[i]));
      picks_.push_back(pick_of(h));
    }
  }

  void picks(int rows, int32_t *out) override {
    std::lock_guard<std::mutex> lk(mu_);
    for (int i = 0; i < rows; ++i) out[i] = picks_[static_cast<size_t>(i)];
  }

  void logits(int rows, std::vector<float> &out) override {
    std::lock_guard<std::mutex> lk(mu_);
    out.assign(static_cast<size_t>(rows) * static_cast<size_t>(kVocab), -5.0f);
    for (int r = 0; r < rows && r < static_cast<int>(picks_.size()); ++r) {
      out[static_cast<size_t>(r) * static_cast<size_t>(kVocab) + static_cast<size_t>(picks_[static_cast<size_t>(r)])] =
          10.0f;
    }
  }

  int snap_save(int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    for (int id = 0; id < snap_cap_; ++id) {
      if (!snaps_[static_cast<size_t>(id)].used) {
        Snap &sn = snaps_[static_cast<size_t>(id)];
        sn.used = true;
        sn.hist = slot_hist_[static_cast<size_t>(slot)];
        snap_positions_taken_.push_back(static_cast<int64_t>(sn.hist.size()));
        return id;
      }
    }
    return -1;
  }

  void snap_restore(int slot, int id) override {
    std::lock_guard<std::mutex> lk(mu_);
    slot_hist_[static_cast<size_t>(slot)] = snaps_[static_cast<size_t>(id)].hist;
    slot_live_[static_cast<size_t>(slot)] = true;
  }

  void snap_fork(int dst, int, int id) override {
    std::lock_guard<std::mutex> lk(mu_);
    slot_hist_[static_cast<size_t>(dst)] = snaps_[static_cast<size_t>(id)].hist;
    slot_live_[static_cast<size_t>(dst)] = true;
  }

  void snap_free(int id) override {
    std::lock_guard<std::mutex> lk(mu_);
    snaps_[static_cast<size_t>(id)].used = false;
    snaps_[static_cast<size_t>(id)].hist.clear();
  }

  // Optional Tier-2 spill support for end-to-end spill eviction/reload verification.
  bool spill_on() const override { return spill_; }
  uint64_t snap_spill(int, int id) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (!spill_ || id < 0 || id >= snap_cap_ || !snaps_[static_cast<size_t>(id)].used) return 0;
    const uint64_t key = ++next_key_;
    disk_snap_[key] = snaps_[static_cast<size_t>(id)].hist;
    ++disk_saves_;
    return key;
  }
  bool snap_restore_disk(int slot, uint64_t key) override {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = disk_snap_.find(key);
    if (it == disk_snap_.end()) return false;
    slot_hist_[static_cast<size_t>(slot)] = it->second;
    slot_live_[static_cast<size_t>(slot)] = true;
    ++disk_reloads_;
    return true;
  }
  void spill_drop(uint64_t, uint64_t snap_key) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (snap_key != 0) disk_snap_.erase(snap_key);
  }
  bool spill_has(uint64_t key) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return disk_snap_.count(key) > 0;
  }

  std::vector<int32_t> reference_greedy(const std::vector<int32_t> &prompt, int max_tokens) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<uint64_t> h;
    h.reserve(prompt.size() + static_cast<size_t>(max_tokens));
    for (int32_t t : prompt) h.push_back(canon_of_locked(t));
    std::vector<int32_t> out;
    for (int i = 0; i < max_tokens; ++i) {
      const int32_t t = pick_of(h);
      out.push_back(t);
      if (t == kEos) break;
      h.push_back(canon_of_locked(t));
    }
    return out;
  }

  struct PfCall {
    int slot = 0;
    int64_t start_pos = 0;
    int rows = 0;
  };

  void clear_trace() {
    std::lock_guard<std::mutex> lk(mu_);
    prefill_calls_.clear();
    prefilled_tokens_.clear();
    snap_positions_taken_.clear();
  }

  std::vector<int32_t> prefilled_tokens() const {
    std::lock_guard<std::mutex> lk(mu_);
    return prefilled_tokens_;
  }
  std::vector<int64_t> snap_positions_taken() const {
    std::lock_guard<std::mutex> lk(mu_);
    return snap_positions_taken_;
  }
  int disk_saves() const {
    std::lock_guard<std::mutex> lk(mu_);
    return disk_saves_;
  }
  int disk_reloads() const {
    std::lock_guard<std::mutex> lk(mu_);
    return disk_reloads_;
  }

 private:
  uint64_t canon_of_locked(int32_t t) const {
    if (t < kVocab) return static_cast<uint64_t>(static_cast<uint32_t>(t)) + 1ull;
    auto it = virt_canon_.find(t);
    if (it != virt_canon_.end()) return it->second;
    return 0xdeadbeef00000000ull ^ static_cast<uint64_t>(static_cast<uint32_t>(t));
  }

  static int32_t pick_of(const std::vector<uint64_t> &h) {
    uint64_t x = 1469598103934665603ull;
    for (uint64_t v : h) {
      x ^= v;
      x *= 1099511628211ull;
    }
    x ^= x >> 29;
    return static_cast<int32_t>(10 + (x % 400));
  }

  struct Snap {
    bool used = false;
    std::vector<uint64_t> hist;
  };
  mutable std::mutex mu_;
  int slots_ = 2, snap_cap_ = 16, align_ = 16, chunk_ = 256;
  bool spill_ = false;
  int pf_slot_ = 0;
  std::vector<std::vector<uint64_t>> slot_hist_;
  std::vector<bool> slot_live_;
  std::vector<Snap> snaps_;
  std::vector<int32_t> picks_;
  std::unordered_map<int32_t, uint64_t> virt_canon_;
  std::map<uint64_t, std::vector<uint64_t>> disk_snap_;
  uint64_t next_key_ = 0;
  int disk_saves_ = 0, disk_reloads_ = 0;
  std::vector<PfCall> prefill_calls_;
  std::vector<int32_t> prefilled_tokens_;
  std::vector<int64_t> snap_positions_taken_;
};

struct Collector final : core::EventSink {
  struct Done {
    std::vector<int32_t> tokens;
    int32_t cached = 0;
    core::Finish finish = core::Finish::none;
    std::string error;
  };
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, Done> res;

  void on_events(const core::Event *evs, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      const auto &e = evs[i];
      auto &d = res[e.id];
      if (e.cached_tokens >= 0) d.cached = e.cached_tokens;
      for (int k = 0; k < e.n; ++k) d.tokens.push_back(e.tokens[k]);
      if (e.finish != core::Finish::none) {
        d.finish = e.finish;
        d.error = e.error;
      }
    }
    cv.notify_all();
  }

  Done wait(uint64_t id) {
    std::unique_lock<std::mutex> lk(mu);
    const bool ok = cv.wait_for(lk, std::chrono::seconds(10), [&] {
      auto it = res.find(id);
      return it != res.end() && it->second.finish != core::Finish::none;
    });
    if (!ok) throw std::runtime_error("timeout waiting for request " + std::to_string(id));
    return res[id];
  }
};

std::vector<int32_t> make_text(int n, int32_t base = 20) {
  std::vector<int32_t> v(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = static_cast<int32_t>(base + (i % 100));
  return v;
}

void test_sha256_and_media_hashes() {
  expect(sha256_hex_of("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
         "sha256: empty NIST vector");
  expect(sha256_hex_of("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
         "sha256: 'abc' NIST vector");

  std::vector<uint8_t> img_a(16 * 16 * 3, 42);
  std::vector<uint8_t> img_b = img_a;
  img_b[77] ^= 1u;  // 1-bit flip in 1 pixel!

  const auto ha1 = core::media_image_hash_128(img_a.data(), img_a.size(), 16, 16, "muse", 1048576);
  const auto ha2 = core::media_image_hash_128(img_a.data(), img_a.size(), 16, 16, "muse", 1048576);
  const auto hb = core::media_image_hash_128(img_b.data(), img_b.size(), 16, 16, "muse", 1048576);
  const auto h_dims = core::media_image_hash_128(img_a.data(), img_a.size(), 32, 8, "muse", 1048576);
  const auto h_tag = core::media_image_hash_128(img_a.data(), img_a.size(), 16, 16, "pixtral", 1048576);
  const auto h_mpix = core::media_image_hash_128(img_a.data(), img_a.size(), 16, 16, "muse", 524288);

  expect(ha1 == ha2, "hash: identical RGB + dims + tag + max_pixels matches");
  expect(ha1 != hb, "hash: 1-bit pixel flip changes 128-bit digest");
  expect(ha1 != h_dims, "hash: different (w,h) with same pixel buffer changes digest");
  expect(ha1 != h_tag, "hash: different vision-model tag changes digest");
  expect(ha1 != h_mpix, "hash: different max_pixels changes digest");
}

void test_media_lcp2_and_clamps() {
  const core::MediaHash128 h1{0x1111ull, 0x2222ull};
  const core::MediaHash128 h2{0x3333ull, 0x4444ull};
  const core::MediaHash128 h2_mod{0x3333ull, 0x4445ull};

  // 1. Identical image with DIFFERENT virtual IDs -> matches past image + tail text
  std::vector<int32_t> p1 = make_text(10, 20);
  for (int i = 0; i < 8; ++i) p1.push_back(static_cast<int32_t>(kVocab + i));
  auto tail = make_text(12, 150);
  p1.insert(p1.end(), tail.begin(), tail.end());
  std::vector<core::MediaSpan> s1 = {{10, 8, h1.lo, h1.hi}};

  std::vector<int32_t> p2 = make_text(10, 20);
  for (int i = 0; i < 8; ++i) p2.push_back(static_cast<int32_t>(kVocab + 500 + i));
  p2.insert(p2.end(), tail.begin(), tail.end());
  p2.push_back(300);
  std::vector<core::MediaSpan> s2 = {{10, 8, h1.lo, h1.hi}};

  const std::vector<int32_t> empty_b2;
  expect(core::media_lcp2(p2, s2, p1.data(), p1.size(), empty_b2, s1, kVocab) == 30,
         "media_lcp2: identical image with different ephemeral virtual IDs matches all 30 tokens");

  // 2. Modified image with IDENTICAL virtual IDs -> stops cleanly at span.pos (10)
  std::vector<int32_t> p_mod = p1;
  std::vector<core::MediaSpan> s_mod = {{10, 8, h2.lo, h2.hi}};
  expect(core::media_lcp2(p_mod, s_mod, p1.data(), p1.size(), empty_b2, s1, kVocab) == 10,
         "media_lcp2: modified image with SAME virtual IDs stops cleanly at span.pos=10");

  // 3. Un-hashed virtual tokens (empty spans) -> stops at 10 (conservative legacy behavior)
  expect(core::media_lcp2(p1, {}, p1.data(), p1.size(), empty_b2, {}, kVocab) == 10,
         "media_lcp2: un-hashed virtual tokens stop at first virtual token (legacy safe)");

  // 4. Mid-image truncation: shorter sequence ends at index 14 (inside [10, 18)) -> must stop at 10!
  std::vector<int32_t> p_trunc(p2.begin(), p2.begin() + 14);
  std::vector<core::MediaSpan> s_trunc = {{10, 8, h1.lo, h1.hi}};
  expect(core::media_lcp2(p_trunc, s_trunc, p1.data(), p1.size(), empty_b2, s1, kVocab) == 10,
         "media_lcp2: truncated prompt inside image stops at span.pos=10, never mid-image");

  // 5. 2-image chat: Img1 identical, middle text identical, Img2 modified -> stops at Img2.pos
  std::vector<int32_t> two_a = make_text(8, 20);
  for (int i = 0; i < 6; ++i) two_a.push_back(static_cast<int32_t>(kVocab + i));         // Img1 [8..14)
  auto mid = make_text(10, 80);
  two_a.insert(two_a.end(), mid.begin(), mid.end());                                      // mid [14..24)
  for (int i = 0; i < 6; ++i) two_a.push_back(static_cast<int32_t>(kVocab + 100 + i));   // Img2 [24..30)
  two_a.push_back(200);
  std::vector<core::MediaSpan> two_sa = {{8, 6, h1.lo, h1.hi}, {24, 6, h2.lo, h2.hi}};

  std::vector<int32_t> two_b = make_text(8, 20);
  for (int i = 0; i < 6; ++i) two_b.push_back(static_cast<int32_t>(kVocab + 700 + i));   // Img1 diff vids
  two_b.insert(two_b.end(), mid.begin(), mid.end());
  for (int i = 0; i < 6; ++i) two_b.push_back(static_cast<int32_t>(kVocab + 100 + i));   // Img2 SAME vids, diff hash
  two_b.push_back(200);
  std::vector<core::MediaSpan> two_sb = {{8, 6, h1.lo, h1.hi}, {24, 6, h2_mod.lo, h2_mod.hi}};
  expect(core::media_lcp2(two_b, two_sb, two_a.data(), two_a.size(), empty_b2, two_sa, kVocab) == 24,
         "media_lcp2: 2-image chat matches past Img1+mid and stops cleanly at modified Img2.pos=24");

  // 6. Pixtral explicit_ids (interleaved virtual tokens and <vocab [IMG_BREAK]/[IMG_END] tokens)
  std::vector<int32_t> px_a = {5, 6, static_cast<int32_t>(kVocab + 0), static_cast<int32_t>(kVocab + 1), 12,
                               static_cast<int32_t>(kVocab + 2), static_cast<int32_t>(kVocab + 3), 13, 99};
  std::vector<int32_t> px_b = {5, 6, static_cast<int32_t>(kVocab + 40), static_cast<int32_t>(kVocab + 41), 12,
                               static_cast<int32_t>(kVocab + 42), static_cast<int32_t>(kVocab + 43), 13, 99};
  std::vector<int32_t> px_bad_break = {5, 6, static_cast<int32_t>(kVocab + 40), static_cast<int32_t>(kVocab + 41), 14,
                                       static_cast<int32_t>(kVocab + 42), static_cast<int32_t>(kVocab + 43), 13, 99};
  std::vector<core::MediaSpan> px_sp = {{2, 6, h1.lo, h1.hi}};
  expect(core::media_lcp2(px_b, px_sp, px_a.data(), px_a.size(), empty_b2, px_sp, kVocab) == 9,
         "media_lcp2: Pixtral explicit_ids with [IMG_BREAK]/[IMG_END] matches past span");
  expect(core::media_lcp2(px_bad_break, px_sp, px_a.data(), px_a.size(), empty_b2, px_sp, kVocab) == 2,
         "media_lcp2: Pixtral structural token mismatch inside span rejects entire span at pos=2");

  // 7. Clamp & boundary checks
  expect(!core::pos_inside_media_span(two_sa, 8), "clamp: pos == span.pos is safe boundary");
  expect(core::pos_inside_media_span(two_sa, 9), "clamp: pos strictly inside span detected");
  expect(core::pos_inside_media_span(two_sa, 13), "clamp: pos at span.pos+count-1 detected");
  expect(!core::pos_inside_media_span(two_sa, 14), "clamp: pos == span.pos+count is safe boundary");
  expect(core::clamp_before_media_span(two_sa, 11) == 8, "clamp: mid-span clamps to span.pos=8");
  expect(core::clamp_before_media_span(two_sa, 27) == 24, "clamp: mid-Img2 clamps to span.pos=24");
  expect(core::clamp_before_media_span(two_sa, 16) == 16, "clamp: text between images unchanged");

  // 8. Text-only parity
  auto tx_a = make_text(40, 10);
  auto tx_b = tx_a;
  tx_b[25] = 444;
  expect(core::media_lcp2(tx_b, {}, tx_a.data(), tx_a.size(), empty_b2, {}, kVocab) == 25,
         "media_lcp2: text-only parity unchanged");
}

void test_batch_engine_post_image_cache() {
  ScriptedVisionModel m(/*slots=*/2, /*snap_cap=*/16, /*align=*/16, /*chunk=*/256);
  m.bind_virtual_range(static_cast<int32_t>(kVocab + 0), 32, 101);     // Turn 1 Img1
  m.bind_virtual_range(static_cast<int32_t>(kVocab + 100), 32, 101);   // Turn 2 Img1 (same content, NEW virtual IDs!)

  std::vector<uint8_t> rgb1(8 * 8 * 3, 10);
  std::vector<uint8_t> rgb1_mod = rgb1;
  rgb1_mod[0] ^= 1u;  // 1-pixel change
  const auto h1 = core::media_image_hash_128(rgb1.data(), rgb1.size(), 8, 8, "muse", 1048576);
  const auto h1_mod = core::media_image_hash_128(rgb1_mod.data(), rgb1_mod.size(), 8, 8, "muse", 1048576);

  core::BatchConfig cfg;
  cfg.prefix_cache = true;
  cfg.prefix_min_tokens = 16;
  cfg.prefix_mark_min = 16;
  cfg.prefix_live = true;
  cfg.prefix_share = false;
  cfg.eos_ids = {kEos};
  core::BatchEngine eng(m, cfg);
  Collector col;
  eng.start(&col);

  // Turn 1: [sys:16] [Img1:32 @ 16..48] [q1:32 @ 48..80] -> total 80 tokens, prefix_mark=64 (aligned, past Img1!)
  std::vector<int32_t> p1 = make_text(16, 20);
  for (int i = 0; i < 32; ++i) p1.push_back(static_cast<int32_t>(kVocab + i));
  auto q1 = make_text(32, 120);
  p1.insert(p1.end(), q1.begin(), q1.end());

  core::SamplingParams sp1;
  sp1.temperature = 0.0f;
  sp1.max_tokens = 4;
  sp1.prefix_mark = 64;
  sp1.media_spans = {{16, 32, h1.lo, h1.hi}};

  eng.submit(1, p1, sp1);
  auto r1 = col.wait(1);
  const auto ref1 = m.reference_greedy(p1, 4);
  expect(r1.finish == core::Finish::length && r1.tokens == ref1 && r1.cached == 0,
         "engine turn 1: cold prefill matches reference (cached=0)");

  // Turn 2: same sys + SAME Img1 (with DIFFERENT virtual IDs kVocab+100..131!) + q1 + r1.tokens + q2
  std::vector<int32_t> p2 = make_text(16, 20);
  for (int i = 0; i < 32; ++i) p2.push_back(static_cast<int32_t>(kVocab + 100 + i));
  p2.insert(p2.end(), q1.begin(), q1.end());
  p2.insert(p2.end(), r1.tokens.begin(), r1.tokens.end());
  auto q2 = make_text(20, 220);
  p2.insert(p2.end(), q2.begin(), q2.end());

  core::SamplingParams sp2;
  sp2.temperature = 0.0f;
  sp2.max_tokens = 4;
  sp2.prefix_mark = 80;
  sp2.media_spans = {{16, 32, h1.lo, h1.hi}};

  m.clear_trace();
  eng.submit(2, p2, sp2);
  auto r2 = col.wait(2);
  const auto ref2 = m.reference_greedy(p2, 4);
  bool any_virt_prefilled = false;
  for (int32_t t : m.prefilled_tokens())
    if (t >= kVocab) any_virt_prefilled = true;
  expect(r2.finish == core::Finish::length && r2.tokens == ref2 && r2.cached >= 64 && !any_virt_prefilled,
         "engine turn 2: identical image (new virtual IDs) hits cache PAST image (cached=" +
             std::to_string(r2.cached) + ", 0 image tokens re-prefilled, exact output match)");

  // Turn 3: 1-pixel modified image reusing Turn 1's EXACT virtual IDs (kVocab+0..31) -> MUST MISS before image!
  m.bind_virtual_range(static_cast<int32_t>(kVocab + 0), 32, 102);
  std::vector<int32_t> p3 = make_text(16, 20);
  for (int i = 0; i < 32; ++i) p3.push_back(static_cast<int32_t>(kVocab + i));
  p3.insert(p3.end(), q1.begin(), q1.end());
  p3.insert(p3.end(), q2.begin(), q2.end());

  core::SamplingParams sp3;
  sp3.temperature = 0.0f;
  sp3.max_tokens = 4;
  sp3.media_spans = {{16, 32, h1_mod.lo, h1_mod.hi}};

  m.clear_trace();
  eng.submit(3, p3, sp3);
  auto r3 = col.wait(3);
  const auto ref3 = m.reference_greedy(p3, 4);
  int virt_prefilled_3 = 0;
  for (int32_t t : m.prefilled_tokens())
    if (t >= kVocab) ++virt_prefilled_3;
  expect(r3.finish == core::Finish::length && r3.tokens == ref3 && r3.cached <= 16 && virt_prefilled_3 == 32,
         "engine turn 3: 1-px modified image (SAME virtual IDs) misses cleanly at/before image start (cached=" +
             std::to_string(r3.cached) + ", all 32 new image tokens prefilled, exact output match)");

  eng.stop();
}

void test_batch_engine_two_images_and_mid_image_clamp() {
  ScriptedVisionModel m(/*slots=*/2, /*snap_cap=*/16, /*align=*/16, /*chunk=*/32);
  m.bind_virtual_range(static_cast<int32_t>(kVocab + 0), 32, 301);    // Img1 (turn 1)
  m.bind_virtual_range(static_cast<int32_t>(kVocab + 32), 32, 302);   // Img2 (turn 1)
  m.bind_virtual_range(static_cast<int32_t>(kVocab + 200), 32, 301);  // Img1 (turn 2, same content)
  m.bind_virtual_range(static_cast<int32_t>(kVocab + 232), 32, 303);  // Img2_mod (turn 2, modified)

  const core::MediaHash128 h1{0xaaaa0001ull, 0xbbbb0001ull};
  const core::MediaHash128 h2{0xaaaa0002ull, 0xbbbb0002ull};
  const core::MediaHash128 h2_mod{0xaaaa0002ull, 0xbbbb0003ull};

  core::BatchConfig cfg;
  cfg.prefix_cache = true;
  cfg.prefix_min_tokens = 16;
  cfg.prefix_mark_min = 16;
  cfg.prefix_live = false;
  cfg.prefix_share = false;
  cfg.eos_ids = {kEos};
  core::BatchEngine eng(m, cfg);
  Collector col;
  eng.start(&col);

  // Prompt layout:
  // [sys:16 (0..16)] [Img1:32 (16..48)] [mid:32 (48..80)] [Img2:32 (80..112)] [tail:16 (112..128)]
  // With chunk=32 & align=16, chunk boundaries land at 32 (MID-Img1!), 64 (in mid), 96 (MID-Img2!), 128.
  // Also set prefix_mark = 96 (MID-Img2!) -> pc_cut MUST clamp to 80 (Img2.pos), NEVER 96!
  std::vector<int32_t> p1 = make_text(16, 10);
  for (int i = 0; i < 32; ++i) p1.push_back(static_cast<int32_t>(kVocab + i));
  auto mid = make_text(32, 80);
  p1.insert(p1.end(), mid.begin(), mid.end());
  for (int i = 0; i < 32; ++i) p1.push_back(static_cast<int32_t>(kVocab + 32 + i));
  auto tail = make_text(16, 200);
  p1.insert(p1.end(), tail.begin(), tail.end());

  core::SamplingParams sp1;
  sp1.temperature = 0.0f;
  sp1.max_tokens = 3;
  sp1.prefix_mark = 96;  // strictly inside Img2 [80..112)!
  sp1.media_spans = {{16, 32, h1.lo, h1.hi}, {80, 32, h2.lo, h2.hi}};

  eng.submit(10, p1, sp1);
  auto r1 = col.wait(10);
  const auto ref1 = m.reference_greedy(p1, 3);
  bool any_mid_image_snap = false;
  for (int64_t pos : m.snap_positions_taken()) {
    if (core::pos_inside_media_span(sp1.media_spans, pos)) any_mid_image_snap = true;
  }
  expect(r1.finish == core::Finish::length && r1.tokens == ref1 && !any_mid_image_snap,
         "2-image + mid-image clamp: zero snapshots taken strictly inside [16..48) or [80..112)");

  // Turn 2: same Img1 (new vids) + same mid + modified Img2 -> must resume at R=80 (past Img1+mid, right before Img2)!
  std::vector<int32_t> p2 = make_text(16, 10);
  for (int i = 0; i < 32; ++i) p2.push_back(static_cast<int32_t>(kVocab + 200 + i));
  p2.insert(p2.end(), mid.begin(), mid.end());
  for (int i = 0; i < 32; ++i) p2.push_back(static_cast<int32_t>(kVocab + 232 + i));
  p2.insert(p2.end(), tail.begin(), tail.end());

  core::SamplingParams sp2;
  sp2.temperature = 0.0f;
  sp2.max_tokens = 3;
  sp2.media_spans = {{16, 32, h1.lo, h1.hi}, {80, 32, h2_mod.lo, h2_mod.hi}};

  m.clear_trace();
  eng.submit(11, p2, sp2);
  auto r2 = col.wait(11);
  const auto ref2 = m.reference_greedy(p2, 3);
  expect(r2.finish == core::Finish::length && r2.tokens == ref2 && r2.cached == 80,
         "2-image turn 2: resumed at exact R=80 (past Img1+mid, cleanly before modified Img2; cached=" +
             std::to_string(r2.cached) + ")");

  // Text-only regression check on same engine
  auto tx1 = make_text(64, 50);
  core::SamplingParams spt;
  spt.temperature = 0.0f;
  spt.max_tokens = 3;
  spt.prefix_mark = 48;
  eng.submit(12, tx1, spt);
  auto rt1 = col.wait(12);
  auto tx2 = tx1;
  tx2.push_back(401);
  tx2.push_back(402);
  eng.submit(13, tx2, spt);
  auto rt2 = col.wait(13);
  expect(rt1.tokens == m.reference_greedy(tx1, 3) && rt2.tokens == m.reference_greedy(tx2, 3) && rt2.cached >= 48,
         "text-only regression: standard prefix cache still hits (cached=" + std::to_string(rt2.cached) + ")");

  eng.stop();
}

void test_kv_spill_index_and_engine_reload() {
  const std::string dir = "/tmp/bline-imgcache-spill-" + std::to_string(static_cast<long>(::getpid()));
  std::filesystem::create_directories(dir);
  const std::string idx_text = dir + "/index_text.bin";
  const std::string idx_media = dir + "/index_media.bin";

  // 1. Text-only index stays ver=1 (100% backward compatible)
  {
    model::KvSpillIndex idx;
    model::KvSpillIndex::Entry e;
    e.hist = make_text(40, 10);
    e.pos = 32;
    e.tier = 0;
    e.kv_key = 10;
    e.snap_key = 11;
    idx.add(std::move(e));
    const auto raw = idx.serialize_index(0x1234ull);
    uint32_t ver = 0;
    std::memcpy(&ver, raw.data() + 4, 4);
    expect(ver == 1u, "KvSpillIndex: text-only serializes as backward-compatible ver=1");
    expect(idx.save_index(idx_text, 0x1234ull), "KvSpillIndex: save text-only ver=1");
    model::KvSpillIndex reloaded;
    expect(reloaded.load_index(idx_text, 0x1234ull) && reloaded.size() == 1,
           "KvSpillIndex: reload text-only ver=1");
  }

  // 2. Media-bearing index serializes as ver=2, persists media_spans, and blocks hash collisions
  {
    const core::MediaHash128 h1{0xdeadbeef1111ull, 0xcafebabe2222ull};
    const core::MediaHash128 h2{0xdeadbeef1111ull, 0xcafebabe2223ull};

    std::vector<int32_t> hist = make_text(16, 10);
    for (int i = 0; i < 16; ++i) hist.push_back(static_cast<int32_t>(kVocab + i));
    auto tail = make_text(16, 90);
    hist.insert(hist.end(), tail.begin(), tail.end());  // total 48

    model::KvSpillIndex idx;
    model::KvSpillIndex::Entry e;
    e.hist = hist;
    e.media_spans = {{16, 16, h1.lo, h1.hi}};
    e.pos = 40;
    e.tier = 0;
    e.kv_key = 20;
    e.snap_key = 21;
    idx.add(std::move(e));

    const auto raw = idx.serialize_index(0x5678ull);
    uint32_t ver = 0;
    std::memcpy(&ver, raw.data() + 4, 4);
    expect(ver == 2u, "KvSpillIndex: media-bearing index serializes as ver=2");
    expect(idx.save_index(idx_media, 0x5678ull), "KvSpillIndex: save media ver=2");

    model::KvSpillIndex reloaded;
    expect(reloaded.load_index(idx_media, 0x5678ull) && reloaded.size() == 1 &&
               reloaded.get(0)->media_spans.size() == 1 && reloaded.get(0)->media_spans[0].hash_lo == h1.lo,
           "KvSpillIndex: reload media ver=2 preserves media_spans");

    // Prompt with identical image (different virtual IDs) -> HIT!
    std::vector<int32_t> q_same = make_text(16, 10);
    for (int i = 0; i < 16; ++i) q_same.push_back(static_cast<int32_t>(kVocab + 300 + i));
    q_same.insert(q_same.end(), tail.begin(), tail.end());
    q_same.push_back(250);
    const std::vector<core::MediaSpan> sp_same = {{16, 16, h1.lo, h1.hi}};
    expect(reloaded.match(q_same, 0, 16, kVocab, sp_same) == 0,
           "KvSpillIndex: reloaded ver=2 matches identical image with different virtual IDs");

    // Prompt with 1-px modified image (SAME virtual IDs as spilled record!) -> MISS!
    std::vector<int32_t> q_diff = hist;
    q_diff.push_back(250);
    const std::vector<core::MediaSpan> sp_diff = {{16, 16, h2.lo, h2.hi}};
    expect(reloaded.match(q_diff, 0, 16, kVocab, sp_diff) == -1,
           "KvSpillIndex: reloaded ver=2 rejects modified image even with identical virtual IDs");

    // holds() dedup: identical image with different virtual IDs recognized as already on disk; modified image is not!
    expect(reloaded.holds(q_same, 40, sp_same, kVocab),
           "KvSpillIndex::holds: detects duplicate image sequence despite new virtual IDs");
    expect(!reloaded.holds(q_diff, 40, sp_diff, kVocab),
           "KvSpillIndex::holds: distinguishes modified image despite identical virtual IDs");
  }

  // 3. Full BatchEngine Tier-2 eviction & reload over an image-bearing prefix (1 slot -> eviction triggers spill!)
  {
    const std::string spill_dir = dir + "/tier2";
    std::filesystem::create_directories(spill_dir);
    ScriptedVisionModel m(/*slots=*/1, /*snap_cap=*/4, /*align=*/16, /*chunk=*/256, /*enable_spill=*/true);
    m.bind_virtual_range(static_cast<int32_t>(kVocab + 0), 32, 701);    // Turn 1 ImgA
    m.bind_virtual_range(static_cast<int32_t>(kVocab + 100), 32, 701);  // Turn 3 ImgA (new virtual IDs!)
    const core::MediaHash128 hA{0x77770001ull, 0x88880001ull};

    core::BatchConfig cfg;
    cfg.prefix_cache = true;
    cfg.prefix_min_tokens = 16;
    cfg.prefix_mark_min = 16;
    cfg.prefix_live = false;
    cfg.kv_spill_dir = spill_dir;
    cfg.kv_spill_min_tokens = 16;
    cfg.eos_ids = {kEos};
    core::BatchEngine eng(m, cfg);
    Collector col;
    eng.start(&col);

    // Req 1: [sys:16] [ImgA:32] [tail:32] -> parked on slot 0 with snapshot at 64
    std::vector<int32_t> p1 = make_text(16, 15);
    for (int i = 0; i < 32; ++i) p1.push_back(static_cast<int32_t>(kVocab + i));
    auto t1 = make_text(32, 110);
    p1.insert(p1.end(), t1.begin(), t1.end());
    core::SamplingParams sp1;
    sp1.temperature = 0.0f;
    sp1.max_tokens = 3;
    sp1.prefix_mark = 64;
    sp1.media_spans = {{16, 32, hA.lo, hA.hi}};
    eng.submit(100, p1, sp1);
    auto r1 = col.wait(100);
    expect(r1.finish == core::Finish::length, "tier2 engine req 1 finished");

    // Req 2: completely unrelated text prompt -> evicts slot 0 to Tier-2 spill!
    auto other = make_text(64, 300);
    core::SamplingParams sp2;
    sp2.temperature = 0.0f;
    sp2.max_tokens = 2;
    eng.submit(101, other, sp2);
    auto r2 = col.wait(101);
    expect(r2.finish == core::Finish::length && m.disk_saves() >= 1,
           "tier2 engine req 2 evicted image session to Tier-2 (saves=" + std::to_string(m.disk_saves()) + ")");

    // Req 3: follow-up turn with SAME ImgA (different virtual IDs kVocab+100..131) -> reloads from Tier-2 past ImgA!
    std::vector<int32_t> p3 = make_text(16, 15);
    for (int i = 0; i < 32; ++i) p3.push_back(static_cast<int32_t>(kVocab + 100 + i));
    p3.insert(p3.end(), t1.begin(), t1.end());
    p3.push_back(420);
    core::SamplingParams sp3;
    sp3.temperature = 0.0f;
    sp3.max_tokens = 3;
    sp3.media_spans = {{16, 32, hA.lo, hA.hi}};
    eng.submit(102, p3, sp3);
    auto r3 = col.wait(102);
    const auto ref3 = m.reference_greedy(p3, 3);
    expect(r3.finish == core::Finish::length && r3.tokens == ref3 && r3.cached >= 64 && m.disk_reloads() >= 1,
           "tier2 engine req 3 reloaded spilled image session past ImgA (cached=" + std::to_string(r3.cached) +
               ", reloads=" + std::to_string(m.disk_reloads()) + ", exact output match)");

    eng.stop();
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

void test_media_emb_lru_cache() {
  struct DummyEmb {
    std::vector<uint16_t> data;
  };
  core::MediaEmbLruCache<DummyEmb> cache(/*max_bytes=*/2048);

  const core::MediaHash128 k1{1, 10}, k2{2, 20}, k3{3, 30};
  expect(cache.get(k1) == nullptr && cache.misses() == 1, "emb cache: initial miss");

  auto e1 = std::make_shared<DummyEmb>(DummyEmb{{1, 2, 3}});
  auto e2 = std::make_shared<DummyEmb>(DummyEmb{{4, 5, 6}});
  auto e3 = std::make_shared<DummyEmb>(DummyEmb{{7, 8, 9}});
  cache.put(k1, e1, 1024);
  cache.put(k2, e2, 1024);
  expect(cache.size() == 2 && cache.bytes() == 2048, "emb cache: holds 2 entries at cap");

  // Touch k1 so k2 becomes LRU, then insert k3 -> k2 evicted, k1 & k3 kept!
  auto got1 = cache.get(k1);
  expect(got1 != nullptr && got1->data == e1->data && cache.hits() == 1,
         "emb cache: hit returns exact cached embeddings (ViT skipped)");
  cache.put(k3, e3, 1024);
  expect(cache.size() == 2 && cache.bytes() == 2048 && cache.get(k2) == nullptr && cache.get(k1) != nullptr &&
             cache.get(k3) != nullptr,
         "emb cache: LRU evicts k2 while keeping hot k1 and new k3");

  // Cap 0 disables caching completely
  core::MediaEmbLruCache<DummyEmb> off(/*max_bytes=*/0);
  off.put(k1, e1, 64);
  expect(off.size() == 0 && off.get(k1) == nullptr, "emb cache: max_bytes=0 disables cache cleanly");
}

// XEN_VISION_EMB_CACHE_MB: a long screenshot session needs more than 4 GiB (13 KiB per image token on Muse), and an LRU
// smaller than the conversation's images misses on every one of them each turn.
void test_media_emb_cache_env() {
  const char *old = std::getenv("XEN_VISION_EMB_CACHE_MB");
  const std::string saved = old ? old : "";
  auto bytes_for = [](const char *v) {
    if (v) ::setenv("XEN_VISION_EMB_CACHE_MB", v, 1);
    else ::unsetenv("XEN_VISION_EMB_CACHE_MB");
    return core::media_emb_cache_default_bytes();
  };
  constexpr size_t kMiB = 1024ull * 1024ull;
  expect(bytes_for(nullptr) == 128 * kMiB && bytes_for("") == 128 * kMiB && bytes_for("12x") == 128 * kMiB && bytes_for("-1") == 128 * kMiB,
         "emb cache env: 128 MiB when unset, empty or not a number");
  expect(bytes_for("0") == 0, "emb cache env: 0 turns the cache off");
  expect(bytes_for("4096") == 4096 * kMiB && bytes_for("16384") == 16384 * kMiB, "emb cache env: 4 GiB and 16 GiB are taken as given");
  expect(bytes_for("99999999") == 65536 * kMiB, "emb cache env: clamped to 64 GiB");
  bytes_for(old ? saved.c_str() : nullptr);
}

}  // namespace

int main() {
  try {
    test_sha256_and_media_hashes();
    test_media_lcp2_and_clamps();
    test_batch_engine_post_image_cache();
    test_batch_engine_two_images_and_mid_image_clamp();
    test_kv_spill_index_and_engine_reload();
    test_media_emb_lru_cache();
    test_media_emb_cache_env();
  } catch (const std::exception &ex) {
    std::printf("[FAIL] uncaught exception: %s\n", ex.what());
    ++g_failures;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
