// B-Line · content-hashed media spans for post-image / post-video KV prefix caching.
//
// Image and video tokens in a prompt carry ephemeral virtual ids (>= vocab) whose pool rows are
// reused across requests. A MediaSpan pairs a contiguous prompt token range [pos, pos + count)
// with a 128-bit FIPS 180-4 SHA-256 content digest of the decoded media bytes, dimensions, and
// vision-model tag so BatchEngine::lcp2() and KvSpillIndex::continues() can safely match prefixes
// past identical images without ever confusing two different images that reused the same virtual
// token ids, and without ever resuming or snapshotting mid-image.
//
// Copyright 2026 nxtlvltech. Apache-2.0 (see LICENSE, NOTICE).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace xenithium::core {

struct MediaHash128 {
  uint64_t lo = 0;
  uint64_t hi = 0;
  bool operator==(const MediaHash128 &o) const { return lo == o.lo && hi == o.hi; }
  bool operator!=(const MediaHash128 &o) const { return !(*this == o); }
};

struct MediaHash128Hasher {
  size_t operator()(const MediaHash128 &h) const noexcept {
    uint64_t x = h.lo ^ (h.hi * 0x9e3779b97f4a7c15ull + 0x517cc1b727220a95ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    return static_cast<size_t>(x);
  }
};

struct MediaSpan {
  int64_t pos = 0;       // start token index in prompt (0-based, inclusive)
  int32_t count = 0;     // number of prompt tokens in [pos, pos + count)
  uint64_t hash_lo = 0;  // lower 64 bits of 128-bit SHA-256 content digest
  uint64_t hash_hi = 0;  // upper 64 bits of 128-bit SHA-256 content digest
  bool operator==(const MediaSpan &o) const {
    return pos == o.pos && count == o.count && hash_lo == o.hash_lo && hash_hi == o.hash_hi;
  }
  bool operator!=(const MediaSpan &o) const { return !(*this == o); }
};

// Self-contained FIPS 180-4 SHA-256 for media content hashing (zero external dependencies).
class MediaSha256 {
 public:
  MediaSha256() { reset(); }

  void reset() {
    h_[0] = 0x6a09e667u;
    h_[1] = 0xbb67ae85u;
    h_[2] = 0x3c6ef372u;
    h_[3] = 0xa54ff53au;
    h_[4] = 0x510e527fu;
    h_[5] = 0x9b05688cu;
    h_[6] = 0x1f83d9abu;
    h_[7] = 0x5be0cd19u;
    total_bytes_ = 0;
    buf_len_ = 0;
  }

  void update(const void *data, size_t len) {
    if (len == 0 || !data) return;
    const auto *p = static_cast<const uint8_t *>(data);
    total_bytes_ += static_cast<uint64_t>(len);
    if (buf_len_ > 0) {
      const size_t take = std::min(size_t{64} - buf_len_, len);
      std::memcpy(buf_ + buf_len_, p, take);
      buf_len_ += take;
      p += take;
      len -= take;
      if (buf_len_ == 64) {
        compress(buf_);
        buf_len_ = 0;
      }
    }
    while (len >= 64) {
      compress(p);
      p += 64;
      len -= 64;
    }
    if (len > 0) {
      std::memcpy(buf_, p, len);
      buf_len_ = len;
    }
  }

  void update_u64_le(uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xffu);
    update(b, 8);
  }

  void update_i64_le(int64_t v) { update_u64_le(static_cast<uint64_t>(v)); }

  void update_str(std::string_view s) {
    update_u64_le(static_cast<uint64_t>(s.size()));
    if (!s.empty()) update(s.data(), s.size());
  }

  void finish(uint8_t out[32]) {
    const uint64_t total_bits = total_bytes_ * 8ull;
    uint8_t pad[64] = {};
    pad[0] = 0x80u;
    const size_t pad_len = (buf_len_ < 56) ? (56 - buf_len_) : (120 - buf_len_);
    update(pad, pad_len);
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((total_bits >> ((7 - i) * 8)) & 0xffu);
    update(len_be, 8);
    for (int i = 0; i < 8; ++i) {
      out[i * 4 + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xffu);
      out[i * 4 + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xffu);
      out[i * 4 + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xffu);
      out[i * 4 + 3] = static_cast<uint8_t>(h_[i] & 0xffu);
    }
  }

  MediaHash128 finish_128() {
    uint8_t d[32];
    finish(d);
    auto rd_be64 = [](const uint8_t *p) -> uint64_t {
      return (uint64_t{p[0]} << 56) | (uint64_t{p[1]} << 48) | (uint64_t{p[2]} << 40) | (uint64_t{p[3]} << 32) |
             (uint64_t{p[4]} << 24) | (uint64_t{p[5]} << 16) | (uint64_t{p[6]} << 8) | uint64_t{p[7]};
    };
    return MediaHash128{rd_be64(d + 8), rd_be64(d)};
  }

 private:
  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

  void compress(const uint8_t blk[64]) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t{blk[i * 4 + 0]} << 24) | (uint32_t{blk[i * 4 + 1]} << 16) |
             (uint32_t{blk[i * 4 + 2]} << 8) | uint32_t{blk[i * 4 + 3]};
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = h + S1 + ch + K[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += h;
  }

  uint32_t h_[8] = {};
  uint64_t total_bytes_ = 0;
  uint8_t buf_[64] = {};
  size_t buf_len_ = 0;
};

// 128-bit SHA-256 content digest for a decoded RGB image + dimensions + vision model/config tag.
inline MediaHash128 media_image_hash_128(const uint8_t *rgb, size_t nbytes, int w, int h,
                                         std::string_view vision_tag, int64_t max_pixels) {
  MediaSha256 s;
  s.update_str("bline-img-v1");
  s.update_str(vision_tag);
  s.update_i64_le(max_pixels);
  s.update_i64_le(w);
  s.update_i64_le(h);
  s.update_u64_le(static_cast<uint64_t>(nbytes));
  if (nbytes > 0 && rgb) s.update(rgb, nbytes);
  return s.finish_128();
}

// 128-bit SHA-256 content digest for a video temporal frame + timestamp + vision model/config tag.
inline MediaHash128 media_video_frame_hash_128(const uint8_t *video_bytes, size_t nbytes, size_t frame_idx,
                                               std::string_view stamp, std::string_view vision_tag,
                                               int64_t max_pixels) {
  MediaSha256 s;
  s.update_str("bline-vid-v1");
  s.update_str(vision_tag);
  s.update_i64_le(max_pixels);
  s.update_u64_le(static_cast<uint64_t>(frame_idx));
  s.update_str(stamp);
  s.update_u64_le(static_cast<uint64_t>(nbytes));
  if (nbytes > 0 && video_bytes) s.update(video_bytes, nbytes);
  return s.finish_128();
}

// True iff spans are strictly sorted, non-overlapping, have positive counts, and lie within [0, seq_len].
inline bool media_spans_valid(const std::vector<MediaSpan> &spans, int64_t seq_len) {
  if (seq_len < 0) return false;
  int64_t prev_end = 0;
  for (const MediaSpan &s : spans) {
    if (s.pos < prev_end || s.count <= 0) return false;
    if (s.pos > seq_len - static_cast<int64_t>(s.count)) return false;
    prev_end = s.pos + static_cast<int64_t>(s.count);
  }
  return true;
}

// True iff `pos` falls strictly inside any span (s.pos < pos < s.pos + s.count).
// Exact boundaries pos == s.pos (right before media) and pos == s.pos + s.count (right after) are safe.
inline bool pos_inside_media_span(const std::vector<MediaSpan> &spans, int64_t pos) {
  for (const MediaSpan &s : spans) {
    if (s.count <= 0) continue;
    if (pos > s.pos && pos - s.pos < static_cast<int64_t>(s.count)) return true;
  }
  return false;
}

// If `pos` falls strictly inside any media span [s.pos, s.pos + s.count), clamps it back to s.pos.
inline int64_t clamp_before_media_span(const std::vector<MediaSpan> &spans, int64_t pos) {
  int64_t out = pos;
  for (const MediaSpan &s : spans) {
    if (s.count <= 0) continue;
    if (pos > s.pos && pos - s.pos < static_cast<int64_t>(s.count)) out = std::min(out, s.pos);
  }
  return out;
}

// Keeps only whole, valid spans that lie completely within [0, limit]. Partial spans are dropped.
inline std::vector<MediaSpan> clip_media_spans(const std::vector<MediaSpan> &spans, int64_t limit) {
  std::vector<MediaSpan> out;
  if (limit <= 0 || spans.empty()) return out;
  int64_t prev_end = 0;
  for (const MediaSpan &s : spans) {
    if (s.pos < prev_end || s.count <= 0) return {};  // malformed input -> conservative empty
    if (s.pos > limit - static_cast<int64_t>(s.count)) break;
    out.push_back(s);
    prev_end = s.pos + static_cast<int64_t>(s.count);
  }
  return out;
}

// True iff every virtual token (>= vocab) in seq[0, limit) is covered by a valid MediaSpan in `spans`.
inline bool media_spans_cover_virtual(const std::vector<int32_t> &seq, int64_t limit,
                                      const std::vector<MediaSpan> &spans, int64_t vocab) {
  if (limit <= 0) return true;
  if (limit > static_cast<int64_t>(seq.size())) return false;
  if (!media_spans_valid(spans, limit)) {
    for (int64_t i = 0; i < limit; ++i)
      if (seq[static_cast<size_t>(i)] >= vocab) return false;
    return true;
  }
  size_t si = 0;
  for (int64_t i = 0; i < limit; ++i) {
    while (si < spans.size() && spans[si].pos + static_cast<int64_t>(spans[si].count) <= i) ++si;
    const bool in_span = (si < spans.size() && i >= spans[si].pos && i < spans[si].pos + static_cast<int64_t>(spans[si].count));
    if (!in_span && seq[static_cast<size_t>(i)] >= vocab) return false;
  }
  return true;
}

// Content-hashed longest common prefix of `a` and `b1 ++ b2`.
//
// Text tokens (< vocab) outside any MediaSpan match by exact token id.
// Virtual tokens (>= vocab) outside any MediaSpan NEVER match (conservative legacy behavior).
// Media spans match ONLY as atomic whole spans with identical (pos, count, hash_lo, hash_hi),
// matching structural (< vocab) tokens inside the span (e.g. Pixtral [IMG_BREAK]/[IMG_END]),
// and matching virtual-vs-text positions at every relative offset inside the span.
// Never returns a prefix length strictly inside a MediaSpan.
inline int64_t media_lcp2(const std::vector<int32_t> &a, const std::vector<MediaSpan> &a_spans,
                          const int32_t *b1, size_t n1, const std::vector<int32_t> &b2,
                          const std::vector<MediaSpan> &b_spans, int64_t vocab) {
  const size_t nb = n1 + b2.size();
  const size_t n = std::min(a.size(), nb);
  static const std::vector<MediaSpan> kEmpty;
  const std::vector<MediaSpan> &as = media_spans_valid(a_spans, static_cast<int64_t>(a.size())) ? a_spans : kEmpty;
  const std::vector<MediaSpan> &bs = media_spans_valid(b_spans, static_cast<int64_t>(n1)) ? b_spans : kEmpty;

  auto b_at = [&](size_t idx) -> int32_t { return idx < n1 ? b1[idx] : b2[idx - n1]; };

  size_t i = 0, ia = 0, ib = 0;
  while (i < n) {
    const int64_t pos = static_cast<int64_t>(i);
    while (ia < as.size() && as[ia].pos + static_cast<int64_t>(as[ia].count) <= pos) ++ia;
    while (ib < bs.size() && bs[ib].pos + static_cast<int64_t>(bs[ib].count) <= pos) ++ib;
    const bool in_a = (ia < as.size() && pos >= as[ia].pos && pos < as[ia].pos + static_cast<int64_t>(as[ia].count));
    const bool in_b = (ib < bs.size() && pos >= bs[ib].pos && pos < bs[ib].pos + static_cast<int64_t>(bs[ib].count));
    if (!in_a && !in_b) {
      const int32_t ta = a[i];
      const int32_t tb = b_at(i);
      if (ta >= vocab || tb >= vocab || ta != tb) break;
      ++i;
      continue;
    }
    if (in_a != in_b) break;
    const MediaSpan &sa = as[ia];
    const MediaSpan &sb = bs[ib];
    if (pos != sa.pos || sa != sb) break;
    const size_t span_end = i + static_cast<size_t>(sa.count);
    if (span_end > n) break;  // never partially match a truncated image span
    bool ok = true;
    for (size_t k = i; k < span_end; ++k) {
      const int32_t ta = a[k];
      const int32_t tb = b_at(k);
      const bool va = (ta >= vocab);
      const bool vb = (tb >= vocab);
      if (va != vb) {
        ok = false;
        break;
      }
      if (!va && ta != tb) {
        ok = false;
        break;
      }
    }
    if (!ok) break;
    i = span_end;
  }
  return static_cast<int64_t>(i);
}

// Default host-RAM cap for per-VisionStore ViT embedding LRU caches (XEN_VISION_EMB_CACHE_MB, default 128 MiB, 0 = off,
// at most 64 GiB).
inline size_t media_emb_cache_default_bytes() {
  constexpr size_t kDefaultMb = 128;
  constexpr size_t kMaxMb = 65536;
  const char *v = std::getenv("XEN_VISION_EMB_CACHE_MB");
  if (!v || !*v) return kDefaultMb * 1024ull * 1024ull;
  char *end = nullptr;
  const long long mb = std::strtoll(v, &end, 10);
  if (end == v || *end != '\0' || mb < 0) return kDefaultMb * 1024ull * 1024ull;
  const size_t clamped = static_cast<size_t>(std::min<long long>(mb, static_cast<long long>(kMaxMb)));
  return clamped * 1024ull * 1024ull;
}

// Bounded thread-safe LRU cache mapping 128-bit image content digests -> immutable encoded vision embeddings.
// Lets multi-turn chats skip redundant ViT encoding when the same image recurs across turns.
template <class T>
class MediaEmbLruCache {
 public:
  explicit MediaEmbLruCache(size_t max_bytes = media_emb_cache_default_bytes()) : max_bytes_(max_bytes) {}

  std::shared_ptr<const T> get(MediaHash128 key) {
    if (max_bytes_ == 0) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it == map_.end()) {
      ++misses_;
      return nullptr;
    }
    it->second.tick = ++tick_;
    ++hits_;
    return it->second.val;
  }

  void put(MediaHash128 key, std::shared_ptr<const T> val, size_t entry_bytes) {
    if (max_bytes_ == 0 || !val || entry_bytes == 0 || entry_bytes > max_bytes_) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it != map_.end()) {
      cur_bytes_ -= it->second.bytes;
      it->second.val = std::move(val);
      it->second.bytes = entry_bytes;
      it->second.tick = ++tick_;
      cur_bytes_ += entry_bytes;
    } else {
      map_.emplace(key, Slot{std::move(val), entry_bytes, ++tick_});
      cur_bytes_ += entry_bytes;
    }
    while (cur_bytes_ > max_bytes_ && map_.size() > 1) {
      auto victim = map_.end();
      for (auto e = map_.begin(); e != map_.end(); ++e) {
        if (e->first == key) continue;
        if (victim == map_.end() || e->second.tick < victim->second.tick) victim = e;
      }
      if (victim == map_.end()) break;
      cur_bytes_ -= victim->second.bytes;
      map_.erase(victim);
    }
  }

  uint64_t hits() const {
    std::lock_guard<std::mutex> lk(mu_);
    return hits_;
  }
  uint64_t misses() const {
    std::lock_guard<std::mutex> lk(mu_);
    return misses_;
  }
  size_t size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return map_.size();
  }
  size_t bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cur_bytes_;
  }

 private:
  struct Slot {
    std::shared_ptr<const T> val;
    size_t bytes = 0;
    uint64_t tick = 0;
  };
  size_t max_bytes_ = 0;
  mutable std::mutex mu_;
  std::unordered_map<MediaHash128, Slot, MediaHash128Hasher> map_;
  size_t cur_bytes_ = 0;
  uint64_t tick_ = 0;
  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
};

}  // namespace xenithium::core
