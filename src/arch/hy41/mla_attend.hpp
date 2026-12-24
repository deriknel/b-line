// SPDX-License-Identifier: Apache-2.0
// Absorbed MLA attention over latents (512 + 64 rope) with a learnable sink: the target's two caches and DFly2.1's.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>

namespace xenithium::arch::hy41 {

struct MlaCache {
  bool swa;  // a ring of ring_cap bf16 rows per slot; else kv_mode's int8 / int4 rows, max_ctx per slot
  int window, ring_cap, max_ctx, kv_mode;
  const sycl::ext::oneapi::bfloat16 *swa_kv;
  const int8_t *i8;
  const float *i8_scale;
  const uint8_t *i4;
  const uint16_t *i4_scale;
  const int32_t *sparse;  // [rows, sparse_k] or nullptr
  int sparse_k;
};

namespace mla_detail {
using bf16 = sycl::ext::oneapi::bfloat16;

inline float bf16_lo(uint32_t p) { return sycl::bit_cast<float>((p & 0xFFFFu) << 16); }
inline float bf16_hi(uint32_t p) { return sycl::bit_cast<float>(p & 0xFFFF0000u); }

// Online softmax over some of a head's keys: one lane holds latent channels c * 128 + lane * 8 + (0..7), c = 0..3.
struct Partial {
  float m, l, acc[32];
};

// One row's head: its query, the keys it may see, and the walk over a part of them.
struct Head {
  float ql[32], qr0, qr1, qr2, qr3;
  int r, slot, pos_clamped, t_begin, t_count;
  bool use_sparse;

  Head(const MlaCache &kv, int row, const bf16 *qh, int slot_id, int pos, int lane) : r(row), slot(slot_id) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const sycl::vec<uint32_t, 4> qv = *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(qh + c * 128 + lane * 8);
#pragma unroll
      for (int u = 0; u < 4; ++u) ql[c * 8 + 2 * u] = bf16_lo(qv[u]), ql[c * 8 + 2 * u + 1] = bf16_hi(qv[u]);
    }
    const sycl::vec<uint32_t, 2> qrv = *reinterpret_cast<const sycl::vec<uint32_t, 2> *>(qh + 512 + lane * 4);
    qr0 = bf16_lo(qrv[0]), qr1 = bf16_hi(qrv[0]), qr2 = bf16_lo(qrv[1]), qr3 = bf16_hi(qrv[1]);
    pos_clamped = (pos < kv.max_ctx) ? pos : (kv.max_ctx - 1);
    t_begin = (kv.swa && pos_clamped + 1 > kv.window) ? (pos_clamped + 1 - kv.window) : 0;
    t_count = pos_clamped + 1 - t_begin;
    use_sparse = !kv.swa && kv.sparse != nullptr && kv.sparse_k > 0 && t_count > kv.sparse_k;
    if (use_sparse) t_count = kv.sparse_k;
  }

  void walk(const MlaCache &kv, const sycl::sub_group &sg, int lane, int from, int to, Partial &p) const {
    const float scale = 1.0f / 16.0f;  // 1 / sqrt(192 + 64)
    for (int idx = from; idx < to; ++idx) {
      const int t = use_sparse ? kv.sparse[r * kv.sparse_k + idx] : (t_begin + idx);
      if (t < 0 || t > pos_clamped || t >= kv.max_ctx) continue;

      float cv[32];
      float dot = 0.0f;
      if (kv.swa) {
        const bf16 *row = kv.swa_kv + (static_cast<size_t>(slot) * static_cast<size_t>(kv.ring_cap) +
                                        static_cast<size_t>(t % kv.ring_cap)) * 576u;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const sycl::vec<uint32_t, 4> kvv =
              *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(row + c * 128 + lane * 8);
          cv[c * 8 + 0] = bf16_lo(kvv[0]); cv[c * 8 + 1] = bf16_hi(kvv[0]);
          cv[c * 8 + 2] = bf16_lo(kvv[1]); cv[c * 8 + 3] = bf16_hi(kvv[1]);
          cv[c * 8 + 4] = bf16_lo(kvv[2]); cv[c * 8 + 5] = bf16_hi(kvv[2]);
          cv[c * 8 + 6] = bf16_lo(kvv[3]); cv[c * 8 + 7] = bf16_hi(kvv[3]);
#pragma unroll
          for (int u = 0; u < 8; ++u) dot += ql[c * 8 + u] * cv[c * 8 + u];
        }
        const sycl::vec<uint32_t, 2> krv =
            *reinterpret_cast<const sycl::vec<uint32_t, 2> *>(row + 512 + lane * 4);
        dot += qr0 * bf16_lo(krv[0]) + qr1 * bf16_hi(krv[0]) + qr2 * bf16_lo(krv[1]) + qr3 * bf16_hi(krv[1]);
      } else if (kv.kv_mode == 0) {
        const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(kv.max_ctx) + static_cast<size_t>(t);
        const float sc = kv.i8_scale[row_idx];
        const int8_t *row = kv.i8 + row_idx * 576u;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const sycl::vec<int8_t, 8> kv8 =
              *reinterpret_cast<const sycl::vec<int8_t, 8> *>(row + c * 128 + lane * 8);
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const float v = static_cast<float>(kv8[u]) * sc;
            cv[c * 8 + u] = v;
            dot += ql[c * 8 + u] * v;
          }
        }
        const sycl::vec<int8_t, 4> kr4 =
            *reinterpret_cast<const sycl::vec<int8_t, 4> *>(row + 512 + lane * 4);
        dot += (qr0 * static_cast<float>(kr4[0]) + qr1 * static_cast<float>(kr4[1]) +
                qr2 * static_cast<float>(kr4[2]) + qr3 * static_cast<float>(kr4[3])) * sc;
      } else {
        const size_t row_idx = static_cast<size_t>(slot) * static_cast<size_t>(kv.max_ctx) + static_cast<size_t>(t);
        const uint8_t *row = kv.i4 + row_idx * 288u;
        const uint16_t *ks = kv.i4_scale + row_idx * 18u;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int base_ch = c * 128 + lane * 8;
          const float sc = sycl::bit_cast<float>(static_cast<uint32_t>(ks[base_ch >> 5]) << 16);
          const uint32_t pk4 = *reinterpret_cast<const uint32_t *>(row + (base_ch >> 1));
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int nib = static_cast<int>((pk4 >> (u * 4)) & 0xFu) - 8;
            const float v = static_cast<float>(nib) * sc;
            cv[c * 8 + u] = v;
            dot += ql[c * 8 + u] * v;
          }
        }
        const int r_ch = 512 + lane * 4;
        const float rsc = sycl::bit_cast<float>(static_cast<uint32_t>(ks[r_ch >> 5]) << 16);
        const uint8_t b0 = row[r_ch >> 1], b1 = row[(r_ch >> 1) + 1];
        dot += (qr0 * static_cast<float>(static_cast<int>(b0 & 0xFu) - 8) +
                qr1 * static_cast<float>(static_cast<int>((b0 >> 4) & 0xFu) - 8) +
                qr2 * static_cast<float>(static_cast<int>(b1 & 0xFu) - 8) +
                qr3 * static_cast<float>(static_cast<int>((b1 >> 4) & 0xFu) - 8)) * rsc;
      }

      const float tot_dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
      const float score = tot_dot * scale;
      const float m_new = sycl::fmax(p.m, score);
      const float alpha = sycl::exp(p.m - m_new);
      const float w = sycl::exp(score - m_new);
      p.l = p.l * alpha + w;
#pragma unroll
      for (int i = 0; i < 32; ++i) p.acc[i] = p.acc[i] * alpha + w * cv[i];
      p.m = m_new;
    }
  }
};
}  // namespace mla_detail

// Few rows leave most of the card's threads idle while one thread per head walks the whole context, so the keys of a head
// are split over `parts` threads that join their softmax at the end. A full prefill chunk keeps one thread per head.
inline void mla_attend(sycl::queue &q, int rows, int n_heads, const sycl::ext::oneapi::bfloat16 *q_abs, const float *sinks,
                       const int32_t *slot_ids, const int32_t *positions, const MlaCache &kv,
                       sycl::ext::oneapi::bfloat16 *o_latent) {
  using namespace mla_detail;
  constexpr int kSg = 16, kMaxParts = 32;
  static const size_t threads = static_cast<size_t>(q.get_device().get_info<sycl::info::device::max_compute_units>()) * 8u;
  const size_t heads = static_cast<size_t>(rows) * static_cast<size_t>(n_heads);
  int parts = 1;
  while (parts < kMaxParts && heads * static_cast<size_t>(parts) * 2u <= threads) parts *= 2;

  if (parts == 1) {
    constexpr int kHeadsPerWg = 4;
    const size_t n_wgs = (heads + kHeadsPerWg - 1) / kHeadsPerWg;
    q.parallel_for(sycl::nd_range<1>(n_wgs * (kHeadsPerWg * kSg), kHeadsPerWg * kSg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
      const size_t rh = it.get_global_id(0) >> 4;
      const int lane = static_cast<int>(it.get_global_id(0) & 15u);
      if (rh >= heads) return;
      const int r = static_cast<int>(rh / static_cast<size_t>(n_heads));
      const Head head(kv, r, q_abs + rh * 576u, slot_ids[r], positions[r], lane);
      Partial p{sinks[rh % static_cast<size_t>(n_heads)], 1.0f, {}};
      head.walk(kv, it.get_sub_group(), lane, 0, head.t_count, p);
      const float inv_l = 1.0f / p.l;
      bf16 *out = o_latent + rh * 512u;
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int u = 0; u < 8; ++u) out[c * 128 + lane * 8 + u] = bf16(p.acc[c * 8 + u] * inv_l);
    });
    return;
  }

  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<size_t>(parts) * 512u), h);
    const size_t wg = static_cast<size_t>(parts) * kSg;
    h.parallel_for(sycl::nd_range<1>(heads * wg, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
      const size_t rh = it.get_group(0);
      const int part = static_cast<int>(it.get_local_id(0) >> 4), lane = static_cast<int>(it.get_local_id(0) & 15u);
      const int r = static_cast<int>(rh / static_cast<size_t>(n_heads));
      const Head head(kv, r, q_abs + rh * 576u, slot_ids[r], positions[r], lane);
      // part 0 starts at the sink, the others at nothing
      Partial p{part == 0 ? sinks[rh % static_cast<size_t>(n_heads)] : -1e30f, part == 0 ? 1.0f : 0.0f, {}};
      const auto edge = [&](int i) { return static_cast<int>(static_cast<int64_t>(head.t_count) * i / parts); };
      head.walk(kv, it.get_sub_group(), lane, edge(part), edge(part + 1), p);

      const float m = sycl::reduce_over_group(it.get_group(), p.m, sycl::maximum<float>());
      const float w = sycl::exp(p.m - m);
      const float inv_l = 1.0f / sycl::reduce_over_group(it.get_group(), lane == 0 ? p.l * w : 0.0f, sycl::plus<float>());
      float *mine = slm.get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(part) * 512u;
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int u = 0; u < 8; ++u) mine[c * 128 + lane * 8 + u] = p.acc[c * 8 + u] * w;
      sycl::group_barrier(it.get_group());
      const int span = 512 / parts;  // each thread sums this many of the output's channels
      for (int ch = part * span + lane; ch < (part + 1) * span; ch += kSg) {
        float sum = 0.0f;
        for (int i = 0; i < parts; ++i) sum += slm[static_cast<size_t>(i) * 512u + static_cast<size_t>(ch)];
        o_latent[rh * 512u + static_cast<size_t>(ch)] = bf16(sum * inv_l);
      }
    });
  });
}

}  // namespace xenithium::arch::hy41
