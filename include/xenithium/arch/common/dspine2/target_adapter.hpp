// B-Line v1.5.7 · DSpine2 target state adapter, 3-tap GDN boundary shift ring,
// and 58 KiB per-slot prefix-cache snapshot serialization.
//
// Zero-copy architecture (zero_draft_kv = true):
//   - QSA layers [23,27,31,35,39] are read directly from target QsaCache.
//   - GDN layers [34,38] are read directly from target GdnState::S (read-only).
//   - Only ~58 KiB/slot of persistent drafter state is allocated per slot
//     (0.93 MiB @ 16 slots vs ~346 MiB DFlash2 draft KV ring = -345 MiB net VRAM).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "xenithium/arch/common/dspine2/config.hpp"

namespace xenithium::arch::dspine2 {

inline uint16_t f32_to_bf16_bits(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
  }
  const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + round_bias) >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

// 3-tap boundary input shift ring for one GDN target layer (conv1d kernel size = 4).
// Stores up to 3 most-recent committed hidden vectors in chronological order:
//   tap[0] = oldest (t-3), tap[1] = middle (t-2), tap[2] = newest (t-1).
// Valid count `valid` in [0..3] masks unfilled taps strictly to zero so fresh
// sequences and non-contiguous RadixCache restores never leak stale boundary state.
struct DSpine2GdnBndRing {
  int hidden = 0;
  int valid = 0;  // 0..3 valid oldest-to-newest trailing taps
  std::vector<uint16_t> taps_bf16;  // [3, hidden]

  void init(int h) {
    hidden = h;
    valid = 0;
    taps_bf16.assign(static_cast<size_t>(3) * static_cast<size_t>(h), 0u);
  }

  void reset() {
    valid = 0;
    std::fill(taps_bf16.begin(), taps_bf16.end(), static_cast<uint16_t>(0u));
  }

  // Push `commit_len` committed hidden rows [commit_len, hidden] (chronological).
  // When `is_cont == false` (RadixCache prefix miss/restore or sequence reset),
  // clears prior taps BEFORE shifting so zero stale boundary context leaks.
  void push_commit(const float *committed_h, int commit_len, bool is_cont) {
    if (hidden <= 0) return;
    if (!is_cont) reset();
    if (commit_len <= 0 || !committed_h) return;
    const size_t H = static_cast<size_t>(hidden);
    auto write_tap = [&](int dst_tap, const float *src_row) {
      uint16_t *dst = taps_bf16.data() + static_cast<size_t>(dst_tap) * H;
      for (size_t d = 0; d < H; ++d) dst[d] = f32_to_bf16_bits(src_row[d]);
    };
    if (commit_len == 1) {
      // Shift left by 1: tap[0]=old[1], tap[1]=old[2], tap[2]=new[0]
      std::memmove(taps_bf16.data(), taps_bf16.data() + H, 2u * H * sizeof(uint16_t));
      write_tap(2, committed_h);
      valid = std::min(3, valid + 1);
    } else if (commit_len == 2) {
      // Shift left by 2: tap[0]=old[2], tap[1]=new[0], tap[2]=new[1]
      std::memmove(taps_bf16.data(), taps_bf16.data() + 2u * H, H * sizeof(uint16_t));
      write_tap(1, committed_h);
      write_tap(2, committed_h + H);
      valid = std::min(3, valid + 2);
    } else {
      // commit_len >= 3: overwrite all 3 taps with the final 3 committed rows
      const int base = commit_len - 3;
      write_tap(0, committed_h + static_cast<size_t>(base) * H);
      write_tap(1, committed_h + static_cast<size_t>(base + 1) * H);
      write_tap(2, committed_h + static_cast<size_t>(base + 2) * H);
      valid = 3;
    }
  }

  // Returns whether boundary tap `t` (0=t-3, 1=t-2, 2=t-1) is valid.
  bool tap_is_valid(int t) const {
    if (t < 0 || t > 2) return false;
    return t >= (3 - valid);
  }

  float tap_value(int t, int d) const {
    if (!tap_is_valid(t) || d < 0 || d >= hidden) return 0.0f;
    return bf16_bits_to_f32(taps_bf16[static_cast<size_t>(t) * static_cast<size_t>(hidden) + static_cast<size_t>(d)]);
  }
};

// Exact per-slot persistent state (~58 KiB for Qwen4 H=2048, D_sp=512, B_sel=64, 5 QSA, 2 GDN).
struct DSpine2SlotSnapshot {
  static constexpr uint32_t kMagic = 0x32505344u;  // "DSP2"
  static constexpr uint32_t kVersion = 1u;

  int hidden = 2048;
  int d_sp = 512;
  int b_sel = 64;
  int num_qsa = 5;
  int num_gdn = 2;

  int32_t sdcb_valid = 0;
  int64_t committed_pos = 0;
  std::vector<uint16_t> h_prev_bf16;    // [hidden]
  std::vector<uint16_t> aux_prev_bf16;  // [d_sp]
  std::vector<DSpine2GdnBndRing> gdn_bnd;  // [num_gdn]
  std::vector<int32_t> qsa_sel_blocks;  // [num_qsa * b_sel]
  std::vector<int32_t> qsa_sel_lens;    // [num_qsa]

  void init(const DSpine2Config &cfg) {
    hidden = cfg.hidden_size;
    d_sp = cfg.sdcb_spine_dim;
    b_sel = 64;
    num_qsa = std::max(1, static_cast<int>(cfg.qsa_target_layers.size()));
    int gdn_cnt = 0;
    for (int l : cfg.gdn_layer_map) {
      if (l >= 0) ++gdn_cnt;
    }
    num_gdn = std::max(1, gdn_cnt);
    sdcb_valid = 0;
    committed_pos = 0;
    h_prev_bf16.assign(static_cast<size_t>(hidden), 0u);
    aux_prev_bf16.assign(static_cast<size_t>(d_sp), 0u);
    gdn_bnd.resize(static_cast<size_t>(num_gdn));
    for (auto &r : gdn_bnd) r.init(hidden);
    qsa_sel_blocks.assign(static_cast<size_t>(num_qsa) * static_cast<size_t>(b_sel), -1);
    qsa_sel_lens.assign(static_cast<size_t>(num_qsa), 0);
  }

  void reset() {
    sdcb_valid = 0;
    committed_pos = 0;
    std::fill(h_prev_bf16.begin(), h_prev_bf16.end(), static_cast<uint16_t>(0u));
    std::fill(aux_prev_bf16.begin(), aux_prev_bf16.end(), static_cast<uint16_t>(0u));
    for (auto &r : gdn_bnd) r.reset();
    std::fill(qsa_sel_blocks.begin(), qsa_sel_blocks.end(), -1);
    std::fill(qsa_sel_lens.begin(), qsa_sel_lens.end(), 0);
  }

  size_t byte_size() const {
    const size_t hdr = 8u * sizeof(uint32_t) + sizeof(int64_t);
    const size_t h_b = static_cast<size_t>(hidden) * sizeof(uint16_t);
    const size_t aux_b = static_cast<size_t>(d_sp) * sizeof(uint16_t);
    const size_t gdn_b = static_cast<size_t>(num_gdn) * (sizeof(int32_t) + 3u * static_cast<size_t>(hidden) * sizeof(uint16_t));
    const size_t qsa_b = static_cast<size_t>(num_qsa) * (sizeof(int32_t) + static_cast<size_t>(b_sel) * sizeof(int32_t));
    return hdr + h_b + aux_b + gdn_b + qsa_b;
  }

  std::vector<uint8_t> serialize() const {
    std::vector<uint8_t> buf(byte_size(), 0u);
    size_t off = 0;
    auto put = [&](const void *p, size_t n) {
      std::memcpy(buf.data() + off, p, n);
      off += n;
    };
    const uint32_t hdr[8] = {
        kMagic,
        kVersion,
        static_cast<uint32_t>(hidden),
        static_cast<uint32_t>(d_sp),
        static_cast<uint32_t>(b_sel),
        static_cast<uint32_t>(num_qsa),
        static_cast<uint32_t>(num_gdn),
        static_cast<uint32_t>(sdcb_valid),
    };
    put(hdr, sizeof(hdr));
    put(&committed_pos, sizeof(committed_pos));
    put(h_prev_bf16.data(), h_prev_bf16.size() * sizeof(uint16_t));
    put(aux_prev_bf16.data(), aux_prev_bf16.size() * sizeof(uint16_t));
    for (int g = 0; g < num_gdn; ++g) {
      const int32_t v = gdn_bnd[static_cast<size_t>(g)].valid;
      put(&v, sizeof(v));
      put(gdn_bnd[static_cast<size_t>(g)].taps_bf16.data(),
          gdn_bnd[static_cast<size_t>(g)].taps_bf16.size() * sizeof(uint16_t));
    }
    put(qsa_sel_lens.data(), qsa_sel_lens.size() * sizeof(int32_t));
    put(qsa_sel_blocks.data(), qsa_sel_blocks.size() * sizeof(int32_t));
    return buf;
  }

  void deserialize(const uint8_t *src, size_t n) {
    if (!src || n < 8u * sizeof(uint32_t) + sizeof(int64_t)) {
      throw std::runtime_error("dspine2 snapshot: truncated header");
    }
    size_t off = 0;
    auto get = [&](void *p, size_t bytes) {
      if (off + bytes > n) throw std::runtime_error("dspine2 snapshot: truncated payload");
      std::memcpy(p, src + off, bytes);
      off += bytes;
    };
    uint32_t hdr[8] = {};
    get(hdr, sizeof(hdr));
    if (hdr[0] != kMagic || hdr[1] != kVersion) {
      throw std::runtime_error("dspine2 snapshot: invalid magic/version");
    }
    hidden = static_cast<int>(hdr[2]);
    d_sp = static_cast<int>(hdr[3]);
    b_sel = static_cast<int>(hdr[4]);
    num_qsa = static_cast<int>(hdr[5]);
    num_gdn = static_cast<int>(hdr[6]);
    sdcb_valid = static_cast<int32_t>(hdr[7]);
    get(&committed_pos, sizeof(committed_pos));
    h_prev_bf16.resize(static_cast<size_t>(hidden));
    aux_prev_bf16.resize(static_cast<size_t>(d_sp));
    get(h_prev_bf16.data(), h_prev_bf16.size() * sizeof(uint16_t));
    get(aux_prev_bf16.data(), aux_prev_bf16.size() * sizeof(uint16_t));
    gdn_bnd.resize(static_cast<size_t>(num_gdn));
    for (int g = 0; g < num_gdn; ++g) {
      gdn_bnd[static_cast<size_t>(g)].init(hidden);
      int32_t v = 0;
      get(&v, sizeof(v));
      gdn_bnd[static_cast<size_t>(g)].valid = std::clamp(v, 0, 3);
      get(gdn_bnd[static_cast<size_t>(g)].taps_bf16.data(),
          gdn_bnd[static_cast<size_t>(g)].taps_bf16.size() * sizeof(uint16_t));
    }
    qsa_sel_lens.resize(static_cast<size_t>(num_qsa));
    qsa_sel_blocks.resize(static_cast<size_t>(num_qsa) * static_cast<size_t>(b_sel));
    get(qsa_sel_lens.data(), qsa_sel_lens.size() * sizeof(int32_t));
    get(qsa_sel_blocks.data(), qsa_sel_blocks.size() * sizeof(int32_t));
  }
};

// Zero-copy descriptor binding DSpine2 to the target model's resident KV/GDN buffers.
struct DSpine2TargetView {
  static constexpr int kMaxQsaRefs = 8;
  static constexpr int kMaxGdnRefs = 4;

  int cards = 1;
  int card = 0;
  bool qsa_kv_split_by_tokens = false;  // TP4 QsaKvSplit::tokens ownership mode

  int num_qsa = 0;
  int qsa_layers[kMaxQsaRefs] = {};
  const void *qsa_k_cache[kMaxQsaRefs] = {};
  const void *qsa_v_cache[kMaxQsaRefs] = {};

  int num_gdn = 0;
  int gdn_layers[kMaxGdnRefs] = {};
  const float *gdn_S_readonly[kMaxGdnRefs] = {};  // read-only pointer into target GdnState::S
  const void *gdn_win_readonly[kMaxGdnRefs] = {};
};

}  // namespace xenithium::arch::dspine2
