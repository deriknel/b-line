// Xenithium · muse arch: the B70 (SYCL) small kernels of the engine path.
// Changed in 2026 by nxtlvltech: new file for the GPU path (not upstream; see NOTICE, CHANGES.md).
#include "engine_kernels.hpp"
#include "xenithium/kernels/rows.hpp"

#include <cmath>
#include <cstdint>

namespace xenithium::arch::muse::gpu {
namespace {

inline float bf16_round(float f) {
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  return __builtin_bit_cast(float, u);
}
inline float b2f(bf16 v) { return static_cast<float>(v); }
inline bf16 f2b(float v) { return bf16(v); }
inline float sigmoidf(float x) { return 1.f / (1.f + sycl::exp(-x)); }

inline float butterfly16(sycl::sub_group sg, float v) {
  v += sycl::permute_group_by_xor(sg, v, 8);
  v += sycl::permute_group_by_xor(sg, v, 4);
  v += sycl::permute_group_by_xor(sg, v, 2);
  v += sycl::permute_group_by_xor(sg, v, 1);
  return v;
}

// One W4 ct_zp g32 code: block (g, t) byte (kp*16 + lane) holds codes k = 128 g + 2 kp and + 1 of row t*16 + lane.
// Returns w = bf16_round((q - z) * s) for (row r, k index kk).
inline float w4_value(const W4E &m, int r, int kk) {
  const int g = kk >> 7, kg = kk & 127, t = r >> 4, lane = r & 15;
  const uint8_t byte = m.w[(static_cast<size_t>(g) * (m.n >> 4) + t) * 1024 + (kg >> 1) * 16 + lane];
  const int q = (kg & 1) ? (byte >> 4) : (byte & 15);
  const int zgrp = kk >> 5, zbyte = m.zeros[static_cast<size_t>(zgrp >> 1) * m.n + r];
  const int z = (zgrp & 1) ? (zbyte >> 4) : (zbyte & 15);
  const float s = static_cast<float>(m.scales[static_cast<size_t>(zgrp) * m.n + r]);
  return bf16_round((static_cast<float>(q) - static_cast<float>(z)) * s);
}

}  // namespace

// ---- embedding: W4 dequant + weight-less RMSNorm ----------------------------------------------------------------
namespace {
class EmbedNormK;
}
void embed_norm(sycl::queue &q, const W4E &embed, const int32_t *ids, int rows, float eps, bf16 *res) {
  const int D = embed.k;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(256), cgh);
    cgh.parallel_for<EmbedNormK>(sycl::nd_range<1>(static_cast<size_t>(rows) * 256, 256), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const int tok = ids[row];
      const int per = (D + 255) / 256;
      float ss = 0.0f;
      float vals[32];
      int n = 0;
      for (int i = 0; i < per && n < 32; ++i, ++n) {
        const int j = tid + i * 256;
        const float v = j < D ? w4_value(embed, tok, j) : 0.0f;
        vals[n] = v;
        ss += v * v;
      }
      red[tid] = ss;
      sycl::group_barrier(it.get_group());
      for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        sycl::group_barrier(it.get_group());
      }
      const float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(D) + eps);
      for (int i = 0; i < n; ++i) {
        const int j = tid + i * 256;
        if (j < D) res[static_cast<size_t>(row) * D + j] = f2b(vals[i] * inv);
      }
    });
  });
}

namespace {
class EmbedRowsK;
}
namespace {
class EmbedOverlayK;
}
sycl::event embed_overlay(sycl::queue &q, const int32_t *vid, int rows, int D, const void *pool, bf16 *res) {
  const auto *src = static_cast<const uint16_t *>(pool);
  auto *dst = reinterpret_cast<uint16_t *>(res);
  return q.parallel_for<EmbedOverlayK>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(D)), [=](sycl::id<2> id) {
    const int32_t v = vid[id[0]];
    if (v >= 0) dst[id[0] * static_cast<size_t>(D) + id[1]] = src[static_cast<size_t>(v) * D + id[1]];
  });
}

sycl::event embed_rows(sycl::queue &q, const W4E &embed, const int32_t *ids, int rows, bf16 *out) {
  const int D = embed.k;
  return q.parallel_for<EmbedRowsK>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(D)), [=](sycl::id<2> id) {
    const int row = static_cast<int>(id[0]), j = static_cast<int>(id[1]);
    out[static_cast<size_t>(row) * D + j] = f2b(w4_value(embed, ids[row], j));
  });
}

// ---- RMSNorm rows / post-norm add -------------------------------------------------------------------------------
namespace {
class RmsRowsK;
class PostNormAddK;
}
void rmsnorm_rows(sycl::queue &q, const bf16 *x, const bf16 *gain, int n, float eps, int rows, bf16 *out, bool centered) {
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(256), cgh);
    cgh.parallel_for<RmsRowsK>(sycl::nd_range<1>(static_cast<size_t>(rows) * 256, 256), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const bf16 *xr = x + static_cast<size_t>(row) * n;
      bf16 *yr = out + static_cast<size_t>(row) * n;
      const int per = (n + 255) / 256;
      float ss = 0.0f;
      float vals[32];
      int cnt = 0;
      for (int i = 0; i < per && cnt < 32; ++i, ++cnt) {
        const int j = tid + i * 256;
        const float v = j < n ? b2f(xr[j]) : 0.0f;
        vals[cnt] = v;
        ss += v * v;
      }
      red[tid] = ss;
      sycl::group_barrier(it.get_group());
      for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        sycl::group_barrier(it.get_group());
      }
      const float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(n) + eps);
      for (int i = 0; i < cnt; ++i) {
        const int j = tid + i * 256;
        if (j >= n) break;
        const float g = centered ? (1.0f + b2f(gain[j])) : b2f(gain[j]);
        yr[j] = f2b((vals[i] * inv) * g);
      }
    });
  });
}

void post_norm_add(sycl::queue &q, const float *o, bf16 *res, const bf16 *gain, int n, float eps, int rows) {
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(256), cgh);
    cgh.parallel_for<PostNormAddK>(sycl::nd_range<1>(static_cast<size_t>(rows) * 256, 256), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const float *orow = o + static_cast<size_t>(row) * n;
      bf16 *rr = res + static_cast<size_t>(row) * n;
      const int per = (n + 255) / 256;
      float ss = 0.0f;
      float vals[32];
      int cnt = 0;
      for (int i = 0; i < per && cnt < 32; ++i, ++cnt) {
        const int j = tid + i * 256;
        const float v = j < n ? bf16_round(orow[j]) : 0.0f;
        vals[cnt] = v;
        ss += v * v;
      }
      red[tid] = ss;
      sycl::group_barrier(it.get_group());
      for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        sycl::group_barrier(it.get_group());
      }
      const float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(n) + eps);
      for (int i = 0; i < cnt; ++i) {
        const int j = tid + i * 256;
        if (j >= n) break;
        const float g = 1.0f + b2f(gain[j]);
        rr[j] = f2b(b2f(rr[j]) + bf16_round((vals[i] * inv) * g));
      }
    });
  });
}

namespace {
class PostNormAddNormK;
class RowArgmaxK;
}
void post_norm_add_norm(sycl::queue &q, const float *o, bf16 *res, const bf16 *gain, int n, float eps, int rows, const bf16 *gain2, float eps2, bf16 *out,
                        bool centered) {
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(256), cgh);
    cgh.parallel_for<PostNormAddNormK>(sycl::nd_range<1>(static_cast<size_t>(rows) * 256, 256), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const float *orow = o + static_cast<size_t>(row) * n;
      bf16 *rr = res + static_cast<size_t>(row) * n;
      bf16 *yr = out + static_cast<size_t>(row) * n;
      const int per = (n + 255) / 256;
      float ss = 0.0f;
      float vals[32];
      int cnt = 0;
      for (int i = 0; i < per && cnt < 32; ++i, ++cnt) {
        const int j = tid + i * 256;
        const float v = j < n ? bf16_round(orow[j]) : 0.0f;
        vals[cnt] = v;
        ss += v * v;
      }
      red[tid] = ss;
      sycl::group_barrier(it.get_group());
      for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        sycl::group_barrier(it.get_group());
      }
      const float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(n) + eps);
      sycl::group_barrier(it.get_group());  // every item has read red[0] before the second sum overwrites it
      // the new residual (what post_norm_add stores), kept as the bf16 value rmsnorm_rows would read back
      ss = 0.0f;
      for (int i = 0; i < cnt; ++i) {
        const int j = tid + i * 256;
        float v = 0.0f;
        if (j < n) {
          const bf16 nb = f2b(b2f(rr[j]) + bf16_round((vals[i] * inv) * (1.0f + b2f(gain[j]))));
          rr[j] = nb;
          v = b2f(nb);
        }
        vals[i] = v;
        ss += v * v;
      }
      red[tid] = ss;
      sycl::group_barrier(it.get_group());
      for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        sycl::group_barrier(it.get_group());
      }
      const float inv2 = 1.0f / sycl::sqrt(red[0] / static_cast<float>(n) + eps2);
      for (int i = 0; i < cnt; ++i) {
        const int j = tid + i * 256;
        if (j >= n) break;
        const float g = centered ? (1.0f + b2f(gain2[j])) : b2f(gain2[j]);
        yr[j] = f2b((vals[i] * inv2) * g);
      }
    });
  });
}

sycl::event row_argmax(sycl::queue &q, const float *logits, int n, int rows, uint64_t *keys) {
  const int chunks = argmax_chunks(n);
  constexpr int kLocal = 256, kPer = kArgmaxChunk / kLocal;
  return q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<uint64_t, 1> red(sycl::range<1>(kLocal), cgh);
    cgh.parallel_for<RowArgmaxK>(sycl::nd_range<1>(static_cast<size_t>(rows) * chunks * kLocal, kLocal), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int64_t gid = static_cast<int64_t>(it.get_group(0));
      const int chunk = static_cast<int>(gid % chunks);
      const int64_t row = gid / chunks;
      const float *x = logits + row * n;
      uint64_t best = 0;
      for (int i = 0; i < kPer; ++i) {
        const int j = chunk * kArgmaxChunk + tid * kPer + i;
        if (j >= n) break;
        float v = x[j];
        if (!(v == v)) continue;  // a NaN compares false on the host too
        if (v == 0.0f) v = 0.0f;  // -0 == +0
        const uint32_t b = sycl::bit_cast<uint32_t>(v);
        const uint32_t ord = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
        const uint64_t key = (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(j));
        best = key > best ? key : best;
      }
      red[tid] = best;
      sycl::group_barrier(it.get_group());
      for (int stride = kLocal / 2; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] = red[tid + stride] > red[tid] ? red[tid + stride] : red[tid];
        sycl::group_barrier(it.get_group());
      }
      if (tid == 0) keys[gid] = red[0];
    });
  });
}

// ---- Q/K per-head norm, RoPE (local only) and bf16 KV write -------------------------------------------------------
namespace {
class QkPrepK;
}
void qk_prep(sycl::queue &q, const float *q_in, const float *k_in, const float *v_in, bf16 *q_out, bf16 *kcache, bf16 *vcache, int rows, int64_t pos0,
             const float *inv_freq, int heads, int kv_heads, int head_dim, float qk_scale, float eps, bool rope, int ring_pages, uint64_t tree) {
  const int half = head_dim / 2;
  const int groups = heads + kv_heads;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(64), cgh);
    cgh.parallel_for<QkPrepK>(sycl::nd_range<1>(static_cast<size_t>(rows) * groups * half, half), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int64_t gid = static_cast<int64_t>(it.get_group(0));
      const int hi = static_cast<int>(gid % groups);
      const int row = static_cast<int>(gid / groups);
      const int64_t slot = pos0 + row;                                         // where its K / V go
      const int64_t pos = tree ? pos0 + kernels::tree_depth(tree, row) : slot;  // what its rope turns by
      const int64_t page = ring_pages > 0 ? ((slot >> 6) % ring_pages) : (slot >> 6);
      const int off = static_cast<int>(slot & 63);
      const size_t slot_base = ((static_cast<size_t>(page) * kv_heads + (hi < heads ? 0 : (hi - heads))) * 64 + static_cast<size_t>(off)) * head_dim;
      const float *src = hi < heads ? q_in + (static_cast<int64_t>(row) * heads + hi) * head_dim : k_in + (static_cast<int64_t>(row) * kv_heads + (hi - heads)) * head_dim;
      const float a = bf16_round(src[tid]), b = bf16_round(src[tid + half]);
      red[tid] = a * a + b * b;
      sycl::group_barrier(it.get_group());
      for (int stride = half / 2; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        sycl::group_barrier(it.get_group());
      }
      const float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(head_dim) + eps);
      if (hi < heads) {
        bf16 *dst = q_out + (static_cast<int64_t>(row) * heads + hi) * head_dim;
        const float aa = a * (inv * qk_scale), bb = b * (inv * qk_scale);
        if (rope) {
          const float f = static_cast<float>(pos) * inv_freq[tid];
          const float c = sycl::cos(f), s = sycl::sin(f);
          dst[tid] = f2b(aa * c - bb * s);
          dst[tid + half] = f2b(bb * c + aa * s);
        } else {
          dst[tid] = f2b(aa);
          dst[tid + half] = f2b(bb);
        }
      } else {
        const int kh = hi - heads;
        bf16 *kdst = kcache + slot_base;
        const float aa = a * inv, bb = b * inv;
        if (rope) {
          const float f = static_cast<float>(pos) * inv_freq[tid];
          const float c = sycl::cos(f), s = sycl::sin(f);
          kdst[tid] = f2b(aa * c - bb * s);
          kdst[tid + half] = f2b(bb * c + aa * s);
        } else {
          kdst[tid] = f2b(aa);
          kdst[tid + half] = f2b(bb);
        }
        const float *vsrc = v_in + (static_cast<int64_t>(row) * kv_heads + kh) * head_dim;
        bf16 *vdst = vcache + slot_base;
        vdst[tid] = f2b(bf16_round(vsrc[tid]));
        vdst[tid + half] = f2b(bf16_round(vsrc[tid + half]));
      }
    });
  });
}

// ---- gated output (the gqa merge's rounding points) -----------------------------------------------------------------
namespace {
class GateApplyK;
}
void gate_apply(sycl::queue &q, bf16 *attn, const float *gate, int n) {
  q.parallel_for<GateApplyK>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const float a = b2f(attn[i]);
    const float g = bf16_round(gate[i]);
    const float sg = bf16_round(sigmoidf(g));
    attn[i] = f2b(bf16_round(a * sg));
  });
}

// ---- SwiGLU + softcap ---------------------------------------------------------------------------------------------
namespace {
class SwiGluK;
class SoftcapK;
}
void swiglu(sycl::queue &q, const float *gu, int inter, int rows, bf16 *h) {
  const int64_t total = static_cast<int64_t>(inter) * rows;
  q.parallel_for<SwiGluK>(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const int64_t r = i / inter, j = i - r * inter;
    const float g = bf16_round(gu[r * 2 * inter + j]);
    const float u = bf16_round(gu[r * 2 * inter + inter + j]);
    h[i] = f2b(bf16_round(g * sigmoidf(g)) * u);
  });
}

namespace {
class KvMoveK;
}
sycl::event kv_move(sycl::queue &q, bf16 *kcache, bf16 *vcache, int kv_heads, int head_dim, int ring_pages, int64_t pos0, int n, uint64_t path) {
  // one item per (kv head, dim): the rows in order, so a slot is read before a later row lands on it
  return q.parallel_for<KvMoveK>(sycl::range<1>(static_cast<size_t>(kv_heads) * head_dim), [=](sycl::id<1> id) {
    const size_t h = id[0] / static_cast<size_t>(head_dim), d = id[0] % static_cast<size_t>(head_dim);
    auto at = [=](int64_t p) {
      const int64_t page = ring_pages > 0 ? ((p >> 6) % ring_pages) : (p >> 6);
      return ((static_cast<size_t>(page) * kv_heads + h) * 64 + static_cast<size_t>(p & 63)) * head_dim + d;
    };
    for (int i = 1; i < n; ++i) {
      const int from = static_cast<int>((path >> (4 * i)) & 15u);
      if (from == i) continue;
      const size_t s = at(pos0 + from), t = at(pos0 + i);
      kcache[t] = kcache[s];
      vcache[t] = vcache[s];
    }
  });
}

namespace {
class SwiGlu2K;
class AddPartK;
}
void swiglu2(sycl::queue &q, const float *g_in, const float *u_in, int inter, int rows, bf16 *h) {
  const int64_t total = static_cast<int64_t>(inter) * rows;
  q.parallel_for<SwiGlu2K>(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const float g = bf16_round(g_in[i]);
    const float u = bf16_round(u_in[i]);
    h[i] = f2b(bf16_round(g * sigmoidf(g)) * u);
  });
}
namespace {
class AddPart16K;
class ToBf16K;
}
sycl::event add_part16(sycl::queue &q, float *o, const bf16 *part, int n) {
  return q.parallel_for<AddPart16K>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) { o[id[0]] += b2f(part[id[0]]); });
}
sycl::event to_bf16(sycl::queue &q, const float *x, bf16 *out, int n) {
  return q.parallel_for<ToBf16K>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) { out[id[0]] = f2b(bf16_round(x[id[0]])); });
}
sycl::event add_part(sycl::queue &q, float *o, const float *part, int n) {
  return q.parallel_for<AddPartK>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) { o[id[0]] += part[id[0]]; });
}

void softcap(sycl::queue &q, float *logits, int n, float mult, float cap) {
  q.parallel_for<SoftcapK>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    logits[i] = sycl::tanh((logits[i] * mult) / cap) * cap;
  });
}

}  // namespace xenithium::arch::muse::gpu
