#pragma once
// Shared N-shard (C = 1..4) on-device SYCL GPU sampler for all B-Line architectures.
// Eliminates full-vocab D2H logits copy (up to 16+ MiB/step) + CPU softmax at temp=1.0, top_p=0.95, top_k=0/64.
// Strictly FP32 + integer ops (no FP64 on Intel Arc Pro B60/B70 / Xe2).
// Supports both raw FP32 logits (NemoChonk, Muse) and BF16-rounded logits (Qwen4/qwen38, Qwen3.5/qwen35, Flint).
// Returns false (without mutating `out`) if any row overflows kMaxCands (4096) -> seamless exact CPU fallback.

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/util/gumbel.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace xenithium::arch {

struct TpGpuSampler {
  static constexpr int kMaxRows = 16;
  static constexpr int kWG = 256;
  static constexpr int kPartWGs = 16;
  static constexpr int kGatherChunk = 4096;
  static constexpr int kFastBins = 256;        // d in [0, 12.75) at 0.05 width; bin 255 = register tail d >= 12.75
  static constexpr float kBinScale = 20.0f;    // bin width = 0.05 in (rmax - x)/T
  static constexpr float kFastTailD = 12.75f;  // (kFastBins - 1) / kBinScale
  static constexpr int kInlineBinMax = 180;    // d < 9.05 (exp(-9.05) = 1.17e-4): covers top_p=0.95 on >99.5% of steps
  static constexpr int kInlineCap = 256;       // inline candidates per card per row
  static constexpr int kMaxCands = 4096;       // host-side sort cap
  static_assert(kFastBins == kWG, "launch_hist_fast_inline assumes 1 bin per thread");

  struct RowParam {
    uint64_t rng_key = 0;
    uint64_t rng_pos = 0;
    float row_max = 0.0f;
    float inv_t = 0.0f;  // 0.0f => greedy passthrough
    float floor_x = -std::numeric_limits<float>::infinity();
    float top_p = 1.0f;
    float min_p = 0.0f;
    int32_t top_k = 0;
    int32_t greedy = 0;
    int32_t coupled = 0;
  };
  struct BatchParams {
    RowParam p[kMaxRows];
  };
  struct BatchBcut {
    int32_t b[kMaxRows];
  };
  static_assert(sizeof(RowParam) == 48, "compact RowParam layout");
  static_assert(sizeof(BatchParams) <= 1024, "BatchParams fits within Level Zero kernel arg limits");
  static_assert(sizeof(BatchBcut) == 64, "compact BatchBcut layout");

  struct alignas(64) RowStage {
    uint32_t hist_cnt[kFastBins];
    float hist_mass[kFastBins];
    float cand_val[kInlineCap];
    int32_t cand_id[kInlineCap];
    uint32_t cand_count;
    uint32_t _pad[15];
  };
  static_assert(sizeof(RowStage) == (kFastBins * 2 + kInlineCap * 2 + 16) * sizeof(uint32_t), "compact RowStage");

  struct RowMaxOut {
    float val;
    int32_t id;
  };

  struct Cand {
    float val;
    int32_t id;
  };

  int C = 0;
  int max_rows = 0;
  std::vector<sycl::queue *> qs;

  // Per-card device buffers
  std::vector<uint32_t *> part_cnt;
  std::vector<float *> part_mass;
  std::vector<RowStage *> d_stage;
  std::vector<float *> cand_val;
  std::vector<int32_t *> cand_id;
  std::vector<uint32_t *> cand_count;
  std::vector<float *> d_part_max;
  std::vector<int32_t *> d_part_id;
  std::vector<RowMaxOut *> d_rmax;

  // Per-card host-pinned staging buffers
  std::vector<RowStage *> h_stage;
  std::vector<uint32_t *> h_cand_count;
  std::vector<float *> h_cand_val;
  std::vector<int32_t *> h_cand_id;
  std::vector<RowMaxOut *> h_rmax;

  // Reusable heap scratch for host-side candidate sort/softmax
  std::vector<Cand> cands_scratch;
  std::vector<float> wts_scratch;

  TpGpuSampler() = default;
  TpGpuSampler(const TpGpuSampler &) = delete;
  TpGpuSampler &operator=(const TpGpuSampler &) = delete;

  static inline float bf16_round_f(float x) {
    uint32_t u = sycl::bit_cast<uint32_t>(x);
    if ((u & 0x7fffffffu) <= 0x7f800000u) {
      u += 0x7fffu + ((u >> 16) & 1u);
      u &= 0xffff0000u;
    }
    return sycl::bit_cast<float>(u);
  }

  template <bool RoundBf16>
  static inline float load_logit(float x) {
    if constexpr (RoundBf16) {
      return bf16_round_f(x);
    } else {
      return x;
    }
  }

  static inline int bin_of(float d) {
    if (d <= 0.0f) return 0;
    if (d >= kFastTailD) return kFastBins - 1;
    const int b = int(d * kBinScale);
    return b < 0 ? 0 : (b >= kFastBins ? kFastBins - 1 : b);
  }

  static inline float gpu_uniform(uint64_t key, uint64_t pos) {
    const uint64_t h = util::mix64(key ^ util::mix64(pos ^ 0x5851f42d4c957f2dull));
    return (float(uint32_t(h >> 40)) + 0.5f) * (1.0f / 16777216.0f);
  }

  static inline float gpu_gumbel(uint64_t key, uint64_t pos, int32_t token) {
    const uint64_t h =
        util::mix64(key ^ util::mix64(pos * 0x9e3779b97f4a7c15ull ^ uint64_t(uint32_t(token))));
    const float u = sycl::fmin((float(uint32_t(h >> 40)) + 0.5f) * (1.0f / 16777216.0f), 0x1.fffffep-1f);
    return -sycl::log(-sycl::log(u));
  }

  // Rows with top_p >= 1.0 and top_k <= 0 on the coupled Gumbel-max path need neither histogram nor top-p cut:
  // one single-pass on-GPU argmax of (x - row_max) * inv_t + gpu_gumbel(...) returns the exact token in 8 B/row.
  static inline bool is_direct_gumbel(const RowParam &rp) {
    return rp.inv_t > 0.0f && rp.coupled != 0 && rp.top_p >= 1.0f && rp.top_k <= 0;
  }

  // Single-pass full-vocab (or min_p-filtered) coupled Gumbel-max argmax on device (8 B D2H per card per row).
  template <bool RoundBf16>
  static void launch_gumbel_argmax(sycl::queue &q, const float *logits, int rows, int cols, int col_base,
                                   const BatchParams &bp, float *part_max, int32_t *part_id, RowMaxOut *rmax_out) {
    const int chunk = (cols + kPartWGs - 1) / kPartWGs;
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> s_val(kWG, h);
      sycl::local_accessor<int32_t, 1> s_id(kWG, h);
      h.parallel_for(sycl::nd_range<1>(size_t(rows) * size_t(kPartWGs) * kWG, kWG), [=](sycl::nd_item<1> it) {
        const int g = int(it.get_group_linear_id());
        const int r = g / kPartWGs;
        const int c = g % kPartWGs;
        const int tid = int(it.get_local_linear_id());
        const RowParam rp = bp.p[r];
        if (!is_direct_gumbel(rp)) return;
        const size_t row_base = size_t(r) * size_t(cols);
        const int col0 = c * chunk;
        const int col_end = sycl::min(cols, col0 + chunk);
        const float inv_t = rp.inv_t;
        const float rmax = rp.row_max;
        const bool has_min_p = rp.min_p > 0.0f;
        const float log_min_p = has_min_p ? sycl::log(rp.min_p) : -std::numeric_limits<float>::infinity();
        const uint64_t rng_key = rp.rng_key;
        const uint64_t rng_pos = rp.rng_pos;
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = -1;
        for (int col = col0 + tid; col < col_end; col += kWG) {
          const float x = load_logit<RoundBf16>(logits[row_base + size_t(col)]);
          if (!sycl::isfinite(x)) continue;
          const float dx = (x - rmax) * inv_t;
          if (has_min_p && dx < log_min_p) continue;
          const int32_t gid = col_base + col;
          const float s = dx + gpu_gumbel(rng_key, rng_pos, gid);
          if (sycl::isnan(s)) continue;
          if (best_id < 0 || s > best_v || (s == best_v && gid < best_id)) {
            best_v = s;
            best_id = gid;
          }
        }
        s_val[tid] = best_v;
        s_id[tid] = best_id;
        sycl::group_barrier(it.get_group());
        for (int off = kWG >> 1; off > 0; off >>= 1) {
          if (tid < off) {
            const float ov = s_val[tid + off];
            const int32_t oid = s_id[tid + off];
            if (oid >= 0 && (s_id[tid] < 0 || ov > s_val[tid] || (ov == s_val[tid] && oid < s_id[tid]))) {
              s_val[tid] = ov;
              s_id[tid] = oid;
            }
          }
          sycl::group_barrier(it.get_group());
        }
        if (tid == 0) {
          const size_t pidx = size_t(r) * size_t(kPartWGs) + size_t(c);
          part_max[pidx] = s_val[0];
          part_id[pidx] = s_id[0];
        }
      });
    });
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * kPartWGs, kPartWGs), [=](sycl::nd_item<1> it) {
      const int r = int(it.get_group_linear_id());
      const int tid = int(it.get_local_linear_id());
      if (tid != 0) return;
      if (!is_direct_gumbel(bp.p[r])) {
        rmax_out[r] = RowMaxOut{-std::numeric_limits<float>::infinity(), -1};
        return;
      }
      const size_t pbase = size_t(r) * size_t(kPartWGs);
      float best_v = -std::numeric_limits<float>::infinity();
      int32_t best_id = -1;
      for (int p = 0; p < kPartWGs; ++p) {
        const float v = part_max[pbase + size_t(p)];
        const int32_t id = part_id[pbase + size_t(p)];
        if (id >= 0 && (best_id < 0 || v > best_v || (v == best_v && id < best_id))) {
          best_v = v;
          best_id = id;
        }
      }
      rmax_out[r] = RowMaxOut{best_v, best_id};
    });
  }

  // Phase 0 (only when caller does not supply precomputed row_maxes/greedy_picks):
  // 16 WGs/row parallel FP32 argmax + 1 WG/row finalize (~0.02 ms total, 128 B D2H per card).
  template <bool RoundBf16>
  static void launch_argmax_max(sycl::queue &q, const float *logits, int rows, int cols, int col_base,
                                float *part_max, int32_t *part_id, RowMaxOut *rmax_out) {
    const int chunk = (cols + kPartWGs - 1) / kPartWGs;
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> s_val(kWG, h);
      sycl::local_accessor<int32_t, 1> s_id(kWG, h);
      h.parallel_for(sycl::nd_range<1>(size_t(rows) * size_t(kPartWGs) * kWG, kWG), [=](sycl::nd_item<1> it) {
        const int g = int(it.get_group_linear_id());
        const int r = g / kPartWGs;
        const int c = g % kPartWGs;
        const int tid = int(it.get_local_linear_id());
        const size_t row_base = size_t(r) * size_t(cols);
        const int col0 = c * chunk;
        const int col_end = sycl::min(cols, col0 + chunk);
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = -1;
        for (int col = col0 + tid; col < col_end; col += kWG) {
          const float x = load_logit<RoundBf16>(logits[row_base + size_t(col)]);
          if (!sycl::isfinite(x)) continue;
          const int32_t gid = col_base + col;
          if (best_id < 0 || x > best_v || (x == best_v && gid < best_id)) {
            best_v = x;
            best_id = gid;
          }
        }
        s_val[tid] = best_v;
        s_id[tid] = best_id;
        sycl::group_barrier(it.get_group());
        for (int off = kWG >> 1; off > 0; off >>= 1) {
          if (tid < off) {
            const float ov = s_val[tid + off];
            const int32_t oid = s_id[tid + off];
            if (oid >= 0 && (s_id[tid] < 0 || ov > s_val[tid] || (ov == s_val[tid] && oid < s_id[tid]))) {
              s_val[tid] = ov;
              s_id[tid] = oid;
            }
          }
          sycl::group_barrier(it.get_group());
        }
        if (tid == 0) {
          const size_t pidx = size_t(r) * size_t(kPartWGs) + size_t(c);
          part_max[pidx] = s_val[0];
          part_id[pidx] = s_id[0];
        }
      });
    });
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * kPartWGs, kPartWGs), [=](sycl::nd_item<1> it) {
      const int r = int(it.get_group_linear_id());
      const int tid = int(it.get_local_linear_id());
      if (tid != 0) return;
      const size_t pbase = size_t(r) * size_t(kPartWGs);
      float best_v = -std::numeric_limits<float>::infinity();
      int32_t best_id = -1;
      for (int p = 0; p < kPartWGs; ++p) {
        const float v = part_max[pbase + size_t(p)];
        const int32_t id = part_id[pbase + size_t(p)];
        if (id >= 0 && (best_id < 0 || v > best_v || (v == best_v && id < best_id))) {
          best_v = v;
          best_id = id;
        }
      }
      rmax_out[r] = RowMaxOut{best_v, best_id};
    });
  }

  // Phase 1: 256-bin register-tail histogram + inline candidate gather into ONE contiguous RowStage per row.
  template <bool RoundBf16>
  static void launch_hist_fast_inline(sycl::queue &q, const float *logits, int rows, int cols, int col_base,
                                      const BatchParams &bp, uint32_t *part_cnt_buf, float *part_mass_buf,
                                      uint32_t *c_cnt, RowStage *stage) {
    q.memset(c_cnt, 0, size_t(rows) * sizeof(uint32_t));
    const int chunk = (cols + kPartWGs - 1) / kPartWGs;
    const uint32_t u_cap = static_cast<uint32_t>(kInlineCap);
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<uint32_t, 1> l_cnt(kFastBins, h);
      sycl::local_accessor<float, 1> l_mass(kFastBins, h);
      h.parallel_for(sycl::nd_range<1>(size_t(rows) * size_t(kPartWGs) * kWG, kWG), [=](sycl::nd_item<1> it) {
        const int g = int(it.get_group_linear_id());
        const int r = g / kPartWGs;
        const int c = g % kPartWGs;
        const int tid = int(it.get_local_linear_id());
        const RowParam rp = bp.p[r];
        if (rp.inv_t <= 0.0f || is_direct_gumbel(rp)) return;
        l_cnt[tid] = 0u;
        l_mass[tid] = 0.0f;
        sycl::group_barrier(it.get_group());

        const size_t row_base = size_t(r) * size_t(cols);
        const int col0 = c * chunk;
        const int col_end = sycl::min(cols, col0 + chunk);
        const float rmax_scaled = rp.row_max * rp.inv_t;
        uint32_t tail_cnt = 0u;
        float tail_mass = 0.0f;
        for (int col = col0 + tid; col < col_end; col += kWG) {
          const float x = load_logit<RoundBf16>(logits[row_base + size_t(col)]);
          if (!sycl::isfinite(x)) continue;
          const float xs = x * rp.inv_t;
          if (xs < rp.floor_x) continue;
          const float d = sycl::fmax(0.0f, rmax_scaled - xs);
          if (d >= kFastTailD) {
            ++tail_cnt;
            tail_mass += sycl::native::exp(-d);
          } else {
            const float w = sycl::native::exp(-d);
            const int b = sycl::clamp(int(d * kBinScale), 0, kFastBins - 2);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>(l_cnt[b])
                .fetch_add(1u);
            if (w > 0.0f) {
              sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                               sycl::access::address_space::local_space>(l_mass[b])
                  .fetch_add(w);
            }
            if (b <= kInlineBinMax) {
              const uint32_t pos = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                    sycl::access::address_space::global_space>(c_cnt[r])
                                       .fetch_add(1u);
              if (pos < u_cap) {
                stage[r].cand_val[pos] = x;
                stage[r].cand_id[pos] = col_base + col;
              }
            }
          }
        }
        const uint32_t wg_tc = sycl::reduce_over_group(it.get_group(), tail_cnt, sycl::plus<uint32_t>());
        const float wg_tm = sycl::reduce_over_group(it.get_group(), tail_mass, sycl::plus<float>());
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          l_cnt[kFastBins - 1] = wg_tc;
          l_mass[kFastBins - 1] = wg_tm;
        }
        sycl::group_barrier(it.get_group());

        const size_t poff = (size_t(r) * size_t(kPartWGs) + size_t(c)) * kFastBins;
        part_cnt_buf[poff + size_t(tid)] = l_cnt[tid];
        part_mass_buf[poff + size_t(tid)] = l_mass[tid];
      });
    });
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int r = int(it.get_group_linear_id());
      const int tid = int(it.get_local_linear_id());
      const RowParam rp = bp.p[r];
      if (rp.inv_t <= 0.0f || is_direct_gumbel(rp)) {
        stage[r].hist_cnt[tid] = 0u;
        stage[r].hist_mass[tid] = 0.0f;
        if (tid == 0) stage[r].cand_count = 0u;
        return;
      }
      const size_t rbase = size_t(r) * size_t(kPartWGs) * kFastBins;
      uint32_t sc = 0u;
      float sm = 0.0f;
#pragma unroll
      for (int p = 0; p < kPartWGs; ++p) {
        const size_t idx = rbase + size_t(p) * kFastBins + size_t(tid);
        sc += part_cnt_buf[idx];
        sm += part_mass_buf[idx];
      }
      stage[r].hist_cnt[tid] = sc;
      stage[r].hist_mass[tid] = sm;
      if (tid == 0) stage[r].cand_count = c_cnt[r];
    });
  }

  // Phase 2 (rare fallback when inline cap exceeded): coarsened candidate gather with by-value bcut.
  template <bool RoundBf16>
  static void launch_gather_bcut(sycl::queue &q, const float *logits, int rows, int cols, int col_base,
                                 const BatchParams &bp, const BatchBcut &bcuts, int stride, float *c_val,
                                 int32_t *c_id, uint32_t *c_cnt) {
    q.memset(c_cnt, 0, size_t(rows) * sizeof(uint32_t));
    const int n_chunks = (cols + kGatherChunk - 1) / kGatherChunk;
    const uint32_t u_stride = static_cast<uint32_t>(stride);
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * size_t(n_chunks) * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int g = int(it.get_group_linear_id());
      const int r = g / n_chunks;
      const int c = g % n_chunks;
      const int tid = int(it.get_local_linear_id());
      const RowParam rp = bp.p[r];
      const int bcut = bcuts.b[r];
      if (rp.inv_t <= 0.0f || bcut < 0) return;
      const size_t row_base = size_t(r) * size_t(cols);
      const int col0 = c * kGatherChunk;
      const int col_end = sycl::min(cols, col0 + kGatherChunk);
      const float rmax_scaled = rp.row_max * rp.inv_t;
      const size_t out_base = size_t(r) * size_t(stride);
      for (int col = col0 + tid; col < col_end; col += kWG) {
        const float x = load_logit<RoundBf16>(logits[row_base + size_t(col)]);
        if (!sycl::isfinite(x)) continue;
        const float xs = x * rp.inv_t;
        if (xs < rp.floor_x) continue;
        const float d = sycl::fmax(0.0f, rmax_scaled - xs);
        if (bin_of(d) <= bcut) {
          const uint32_t pos = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                sycl::access::address_space::global_space>(c_cnt[r])
                                   .fetch_add(1u);
          if (pos < u_stride) {
            c_val[out_base + size_t(pos)] = x;
            c_id[out_base + size_t(pos)] = col_base + col;
          }
        }
      }
    });
  }

  void init(const std::vector<sycl::queue *> &queues, int max_r) {
    free_all();
    C = static_cast<int>(queues.size());
    max_rows = std::min(max_r, kMaxRows);
    qs = queues;
    if (C < 1 || max_rows < 1) return;
    const size_t R = static_cast<size_t>(max_rows);
    const size_t uC = static_cast<size_t>(C);
    part_cnt.resize(uC, nullptr);
    part_mass.resize(uC, nullptr);
    d_stage.resize(uC, nullptr);
    cand_val.resize(uC, nullptr);
    cand_id.resize(uC, nullptr);
    cand_count.resize(uC, nullptr);
    d_part_max.resize(uC, nullptr);
    d_part_id.resize(uC, nullptr);
    d_rmax.resize(uC, nullptr);
    h_stage.resize(uC, nullptr);
    h_cand_count.resize(uC, nullptr);
    h_cand_val.resize(uC, nullptr);
    h_cand_id.resize(uC, nullptr);
    h_rmax.resize(uC, nullptr);
    cands_scratch.resize(kMaxCands);
    wts_scratch.resize(kMaxCands);
    for (int c = 0; c < C; ++c) {
      const size_t uc = static_cast<size_t>(c);
      auto &q = *qs[uc];
      part_cnt[uc] = sycl::aligned_alloc_device<uint32_t>(4096, R * kPartWGs * kFastBins, q);
      part_mass[uc] = sycl::aligned_alloc_device<float>(4096, R * kPartWGs * kFastBins, q);
      d_stage[uc] = sycl::aligned_alloc_device<RowStage>(4096, R, q);
      cand_val[uc] = sycl::aligned_alloc_device<float>(4096, R * kMaxCands, q);
      cand_id[uc] = sycl::aligned_alloc_device<int32_t>(4096, R * kMaxCands, q);
      cand_count[uc] = sycl::aligned_alloc_device<uint32_t>(4096, R, q);
      d_part_max[uc] = sycl::aligned_alloc_device<float>(4096, R * kPartWGs, q);
      d_part_id[uc] = sycl::aligned_alloc_device<int32_t>(4096, R * kPartWGs, q);
      d_rmax[uc] = sycl::aligned_alloc_device<RowMaxOut>(4096, R, q);
      h_stage[uc] = sycl::malloc_host<RowStage>(R, q);
      h_cand_count[uc] = sycl::malloc_host<uint32_t>(R, q);
      h_cand_val[uc] = sycl::malloc_host<float>(R * kMaxCands, q);
      h_cand_id[uc] = sycl::malloc_host<int32_t>(R * kMaxCands, q);
      h_rmax[uc] = sycl::malloc_host<RowMaxOut>(R, q);
      if (!part_cnt[uc] || !part_mass[uc] || !d_stage[uc] || !cand_val[uc] || !cand_id[uc] || !cand_count[uc] ||
          !d_part_max[uc] || !d_part_id[uc] || !d_rmax[uc] ||
          !h_stage[uc] || !h_cand_count[uc] || !h_cand_val[uc] || !h_cand_id[uc] || !h_rmax[uc]) {
        free_all();
        throw std::runtime_error("TpGpuSampler: device/host-pinned staging allocation failed");
      }
    }
  }

  void free_all() {
    if (qs.empty()) return;
    for (int c = 0; c < C; ++c) {
      const size_t uc = static_cast<size_t>(c);
      auto &q = *qs[uc];
      try { q.wait(); } catch (...) {}
      auto fr = [&](void *p) { if (p) { try { sycl::free(p, q); } catch (...) {} } };
      if (uc < part_cnt.size()) fr(part_cnt[uc]);
      if (uc < part_mass.size()) fr(part_mass[uc]);
      if (uc < d_stage.size()) fr(d_stage[uc]);
      if (uc < cand_val.size()) fr(cand_val[uc]);
      if (uc < cand_id.size()) fr(cand_id[uc]);
      if (uc < cand_count.size()) fr(cand_count[uc]);
      if (uc < d_part_max.size()) fr(d_part_max[uc]);
      if (uc < d_part_id.size()) fr(d_part_id[uc]);
      if (uc < d_rmax.size()) fr(d_rmax[uc]);
      if (uc < h_stage.size()) fr(h_stage[uc]);
      if (uc < h_cand_count.size()) fr(h_cand_count[uc]);
      if (uc < h_cand_val.size()) fr(h_cand_val[uc]);
      if (uc < h_cand_id.size()) fr(h_cand_id[uc]);
      if (uc < h_rmax.size()) fr(h_rmax[uc]);
    }
    part_cnt.clear();
    part_mass.clear();
    d_stage.clear();
    cand_val.clear();
    cand_id.clear();
    cand_count.clear();
    d_part_max.clear();
    d_part_id.clear();
    d_rmax.clear();
    h_stage.clear();
    h_cand_count.clear();
    h_cand_val.clear();
    h_cand_id.clear();
    h_rmax.clear();
    qs.clear();
    C = 0;
  }

  ~TpGpuSampler() { free_all(); }

 private:
  template <bool RoundBf16>
  bool sample_chunk(const std::vector<const float *> &shard_logits, int vpc, int rows,
                    const core::StepModel::GpuSampleReq *reqs, const float *row_maxes,
                    const int32_t *greedy_picks, int32_t *out) {
    if (C < 1 || rows < 1 || rows > max_rows || vpc < 1 || static_cast<int>(shard_logits.size()) != C)
      return false;

    std::array<float, kMaxRows> local_rmax{};
    std::array<int32_t, kMaxRows> local_pick{};
    if (!row_maxes || !greedy_picks) {
      for (int c = 0; c < C; ++c) {
        const size_t uc = static_cast<size_t>(c);
        auto &q = *qs[uc];
        launch_argmax_max<RoundBf16>(q, shard_logits[uc], rows, vpc, c * vpc,
                                     d_part_max[uc], d_part_id[uc], d_rmax[uc]);
        q.memcpy(h_rmax[uc], d_rmax[uc], static_cast<size_t>(rows) * sizeof(RowMaxOut));
      }
      for (int c = 0; c < C; ++c)
        qs[static_cast<size_t>(c)]->wait_and_throw();
      for (int r = 0; r < rows; ++r) {
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bid = -1;
        for (int c = 0; c < C; ++c) {
          const RowMaxOut m = h_rmax[static_cast<size_t>(c)][r];
          if (m.id >= 0 && std::isfinite(m.val) && (bid < 0 || m.val > bv || (m.val == bv && m.id < bid))) {
            bv = m.val;
            bid = m.id;
          }
        }
        local_rmax[static_cast<size_t>(r)] = bv;
        local_pick[static_cast<size_t>(r)] = bid;
      }
      row_maxes = local_rmax.data();
      greedy_picks = local_pick.data();
    }

    BatchParams bp{};
    std::array<int32_t, kMaxRows> staged_out{};
    std::array<bool, kMaxRows> row_done{};
    bool any_direct_gumbel = false;
    bool any_hist = false;
    for (int r = 0; r < rows; ++r) {
      auto &rp = bp.p[r];
      rp.row_max = row_maxes[r];
      rp.greedy = greedy_picks[r];
      if (!std::isfinite(rp.row_max) || rp.greedy < 0)
        return false;
      if (reqs[r].temperature <= 0.0f) {
        rp.inv_t = 0.0f;
        staged_out[static_cast<size_t>(r)] = rp.greedy;
        row_done[static_cast<size_t>(r)] = true;
      } else {
        rp.inv_t = 1.0f / reqs[r].temperature;
        if (!std::isfinite(rp.inv_t)) return false;
        rp.top_p = reqs[r].top_p;
        rp.min_p = reqs[r].min_p;
        rp.top_k = reqs[r].top_k;
        rp.rng_key = reqs[r].rng_key;
        rp.rng_pos = reqs[r].rng_pos;
        rp.coupled = reqs[r].coupled ? 1 : 0;
        rp.floor_x = rp.min_p > 0.0f ? (rp.row_max * rp.inv_t + std::log(rp.min_p))
                                     : -std::numeric_limits<float>::infinity();
        if (rp.min_p > 0.0f && !std::isfinite(rp.floor_x)) return false;
        if (is_direct_gumbel(rp)) {
          any_direct_gumbel = true;
        } else {
          any_hist = true;
        }
      }
    }
    if (!any_direct_gumbel && !any_hist) {
      for (int r = 0; r < rows; ++r)
        out[r] = staged_out[static_cast<size_t>(r)];
      return true;
    }

    // Fast path for unfiltered / min_p-only coupled Gumbel-max rows (e.g. OpenAI/Hy4.1 default top_p=1.0, top_k=0):
    // 1 single-pass on-device reduction + 8 B D2H/card/row, bypassing histogram & CPU fallback completely.
    if (any_direct_gumbel) {
      for (int c = 0; c < C; ++c) {
        const size_t uc = static_cast<size_t>(c);
        auto &q = *qs[uc];
        launch_gumbel_argmax<RoundBf16>(q, shard_logits[uc], rows, vpc, c * vpc, bp,
                                        d_part_max[uc], d_part_id[uc], d_rmax[uc]);
        q.memcpy(h_rmax[uc], d_rmax[uc], static_cast<size_t>(rows) * sizeof(RowMaxOut));
      }
      for (int c = 0; c < C; ++c)
        qs[static_cast<size_t>(c)]->wait_and_throw();
      for (int r = 0; r < rows; ++r) {
        if (!is_direct_gumbel(bp.p[r])) continue;
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bid = -1;
        for (int c = 0; c < C; ++c) {
          const RowMaxOut m = h_rmax[static_cast<size_t>(c)][r];
          if (m.id >= 0 && !std::isnan(m.val) && (bid < 0 || m.val > bv || (m.val == bv && m.id < bid))) {
            bv = m.val;
            bid = m.id;
          }
        }
        if (bid < 0) return false;
        staged_out[static_cast<size_t>(r)] = bid;
        row_done[static_cast<size_t>(r)] = true;
      }
      if (!any_hist) {
        for (int r = 0; r < rows; ++r)
          out[r] = staged_out[static_cast<size_t>(r)];
        return true;
      }
    }

    // Phase 1: 256-bin register-tail histogram + inline gather into ONE contiguous RowStage D2H memcpy per card.
    const size_t stage_bytes = static_cast<size_t>(rows) * sizeof(RowStage);
    for (int c = 0; c < C; ++c) {
      const size_t uc = static_cast<size_t>(c);
      auto &q = *qs[uc];
      launch_hist_fast_inline<RoundBf16>(q, shard_logits[uc], rows, vpc, c * vpc, bp,
                                         part_cnt[uc], part_mass[uc], cand_count[uc], d_stage[uc]);
      q.memcpy(h_stage[uc], d_stage[uc], stage_bytes);
    }
    for (int c = 0; c < C; ++c)
      qs[static_cast<size_t>(c)]->wait_and_throw();

    auto sample_row_from_host = [&](int r, bool use_inline, int cur_stride, float z_row) -> bool {
      const auto &rp = bp.p[r];
      auto &cands = cands_scratch;
      auto &wts = wts_scratch;
      int n = 0;
      for (int c = 0; c < C; ++c) {
        const size_t uc = static_cast<size_t>(c);
        const uint32_t cnt = use_inline ? h_stage[uc][r].cand_count : h_cand_count[uc][r];
        if (cnt > static_cast<uint32_t>(cur_stride) || n + static_cast<int>(cnt) > kMaxCands)
          return false;
        const float *vp = use_inline ? h_stage[uc][r].cand_val
                                     : (h_cand_val[uc] + static_cast<size_t>(r) * static_cast<size_t>(cur_stride));
        const int32_t *ip = use_inline ? h_stage[uc][r].cand_id
                                       : (h_cand_id[uc] + static_cast<size_t>(r) * static_cast<size_t>(cur_stride));
        for (uint32_t i = 0; i < cnt; ++i)
          cands[static_cast<size_t>(n++)] = {vp[i], ip[i]};
      }
      if (n == 0) return false;
      std::sort(cands.begin(), cands.begin() + n, [](const Cand &a, const Cand &b) {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
      });
      int keep = n;
      if (rp.top_k > 0 && keep > rp.top_k) keep = rp.top_k;
      const float rmax_s = rp.row_max * rp.inv_t;
      int kept = 0;
      float z_kept = 0.0f, zcomp = 0.0f;
      for (int i = 0; i < keep; ++i) {
        const float xs = cands[static_cast<size_t>(i)].val * rp.inv_t;
        if (xs < rp.floor_x) break;
        const float w = std::exp(xs - rmax_s);
        wts[static_cast<size_t>(kept)] = w;
        const float y = w - zcomp;
        const float t = z_kept + y;
        zcomp = (t - z_kept) - y;
        z_kept = t;
        ++kept;
      }
      if (kept <= 0 || !(z_kept > 0.0f)) return false;
      if (rp.top_p < 1.0f) {
        const float z_ref = (rp.top_k > 0) ? z_kept : std::max(z_kept, z_row);
        const float need = rp.top_p * z_ref;
        float before = 0.0f, bcomp = 0.0f;
        int kp = 0;
        while (kp < kept && (kp == 0 || before < need)) {
          const float y = wts[static_cast<size_t>(kp)] - bcomp;
          const float t = before + y;
          bcomp = (t - before) - y;
          before = t;
          ++kp;
        }
        if (rp.top_k == 0 && before < need) return false;
        kept = kp;
      }
      if (rp.coupled) {
        int32_t chosen = cands[0].id;
        float best_s = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < kept; ++i) {
          if (!(wts[static_cast<size_t>(i)] > 0.0f)) continue;
          const float log_w = cands[static_cast<size_t>(i)].val * rp.inv_t - rmax_s;
          const float s = log_w + gpu_gumbel(rp.rng_key, rp.rng_pos, cands[static_cast<size_t>(i)].id);
          if (s > best_s) {
            best_s = s;
            chosen = cands[static_cast<size_t>(i)].id;
          }
        }
        staged_out[static_cast<size_t>(r)] = chosen;
      } else {
        float total = 0.0f, tcomp = 0.0f;
        for (int i = 0; i < kept; ++i) {
          const float y = wts[static_cast<size_t>(i)] - tcomp;
          const float t = total + y;
          tcomp = (t - total) - y;
          total = t;
        }
        if (!(total > 0.0f)) {
          staged_out[static_cast<size_t>(r)] = cands[0].id;
        } else {
          float u = gpu_uniform(rp.rng_key, rp.rng_pos) * total;
          int32_t chosen = cands[0].id;
          for (int i = 0; i < kept; ++i) {
            const float w = wts[static_cast<size_t>(i)];
            if (w <= 0.0f) continue;
            chosen = cands[static_cast<size_t>(i)].id;
            if (u < w) break;
            u -= w;
          }
          staged_out[static_cast<size_t>(r)] = chosen;
        }
      }
      return true;
    };

    BatchBcut bcut{};
    std::array<float, kMaxRows> z_full{};
    bool need_phase2 = false;
    uint32_t max_selected = 0u;
    for (int r = 0; r < rows; ++r) {
      bcut.b[r] = -1;
      const auto &rp = bp.p[r];
      if (row_done[static_cast<size_t>(r)] || rp.inv_t <= 0.0f) {
        row_done[static_cast<size_t>(r)] = true;
        z_full[static_cast<size_t>(r)] = 0.0f;
        continue;
      }
      std::array<uint32_t, kFastBins> mcnt{};
      std::array<float, kFastBins> mmass{};
      for (int b = 0; b < kFastBins; ++b) {
        uint32_t s_c = h_stage[0][r].hist_cnt[b];
        float s_m = h_stage[0][r].hist_mass[b];
        for (int c = 1; c < C; ++c) {
          const size_t uc = static_cast<size_t>(c);
          s_c += h_stage[uc][r].hist_cnt[b];
          s_m += h_stage[uc][r].hist_mass[b];
        }
        mcnt[static_cast<size_t>(b)] = s_c;
        mmass[static_cast<size_t>(b)] = s_m;
      }
      float z = 0.0f, comp = 0.0f;
      for (int b = 0; b < kFastBins; ++b) {
        const float y = mmass[static_cast<size_t>(b)] - comp;
        const float t = z + y;
        comp = (t - z) - y;
        z = t;
      }
      z_full[static_cast<size_t>(r)] = z;
      if (!(z > 0.0f)) return false;
      const float target = rp.top_p < 1.0f ? (rp.top_p * z) : z;
      uint32_t cum_cnt = 0u;
      float cum_mass = 0.0f, mcomp = 0.0f;
      int cut = kFastBins - 1;
      for (int b = 0; b < kFastBins; ++b) {
        cum_cnt += mcnt[static_cast<size_t>(b)];
        const float y = mmass[static_cast<size_t>(b)] - mcomp;
        const float t = cum_mass + y;
        mcomp = (t - cum_mass) - y;
        cum_mass = t;
        const bool ok_k = (rp.top_k > 0) && (cum_cnt >= static_cast<uint32_t>(rp.top_k));
        const bool ok_p = (rp.top_p < 1.0f) && (cum_mass >= target * 1.0001f) && (cum_cnt >= 1u);
        if (ok_k || ok_p) {
          cut = b;
          break;
        }
      }
      if (cut >= kFastBins - 1) return false;
      uint32_t total_selected = 0u;
      for (int b = 0; b <= cut; ++b)
        total_selected += mcnt[static_cast<size_t>(b)];
      if (total_selected == 0u || total_selected > static_cast<uint32_t>(kMaxCands))
        return false;

      bool inline_ok = (cut <= kInlineBinMax);
      uint32_t inline_tot = 0u;
      if (inline_ok) {
        for (int c = 0; c < C; ++c) {
          const uint32_t cnt = h_stage[static_cast<size_t>(c)][r].cand_count;
          if (cnt > static_cast<uint32_t>(kInlineCap)) {
            inline_ok = false;
            break;
          }
          inline_tot += cnt;
        }
        if (inline_tot == 0u || inline_tot > static_cast<uint32_t>(kMaxCands))
          inline_ok = false;
      }
      if (inline_ok && sample_row_from_host(r, true, kInlineCap, z)) {
        row_done[static_cast<size_t>(r)] = true;
      } else {
        need_phase2 = true;
        bcut.b[r] = cut;
        if (total_selected > max_selected)
          max_selected = total_selected;
      }
    }

    if (need_phase2) {
      const int stride = std::min<int>(kMaxCands, std::max<int>(32, static_cast<int>(max_selected)));
      const size_t cand_elems = static_cast<size_t>(rows) * static_cast<size_t>(stride);
      for (int c = 0; c < C; ++c) {
        const size_t uc = static_cast<size_t>(c);
        auto &q = *qs[uc];
        launch_gather_bcut<RoundBf16>(q, shard_logits[uc], rows, vpc, c * vpc, bp, bcut, stride,
                                      cand_val[uc], cand_id[uc], cand_count[uc]);
        q.memcpy(h_cand_count[uc], cand_count[uc], static_cast<size_t>(rows) * sizeof(uint32_t));
        q.memcpy(h_cand_val[uc], cand_val[uc], cand_elems * sizeof(float));
        q.memcpy(h_cand_id[uc], cand_id[uc], cand_elems * sizeof(int32_t));
      }
      for (int c = 0; c < C; ++c)
        qs[static_cast<size_t>(c)]->wait_and_throw();
      for (int r = 0; r < rows; ++r) {
        if (row_done[static_cast<size_t>(r)]) continue;
        if (!sample_row_from_host(r, false, stride, z_full[static_cast<size_t>(r)]))
          return false;
      }
    }

    for (int r = 0; r < rows; ++r)
      out[r] = staged_out[static_cast<size_t>(r)];
    return true;
  }

 public:
  // Sample arbitrary `rows >= 1` (chunks automatically when rows > max_rows).
  // `row_maxes` and `greedy_picks` are optional: pass nullptr to compute them on-device via Phase 0.
  // Never mutates `out` unless every row succeeds.
  // Exact host reference matching launch_gumbel_argmax (for CPU unit tests & parity checks).
  static bool direct_gumbel_cpu_ref(const float *logits, int64_t vocab,
                                    const core::StepModel::GpuSampleReq &req, int32_t &out_tok) {
    if (req.temperature <= 0.0f || !req.coupled || req.top_p < 1.0f || req.top_k > 0 || vocab <= 0)
      return false;
    const float inv_t = 1.0f / req.temperature;
    if (!std::isfinite(inv_t)) return false;
    float rmax = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < vocab; ++i)
      if (std::isfinite(logits[i]) && logits[i] > rmax) rmax = logits[i];
    if (!std::isfinite(rmax)) return false;
    const bool has_min_p = req.min_p > 0.0f;
    const float log_min_p = has_min_p ? std::log(req.min_p) : -std::numeric_limits<float>::infinity();
    float best_v = -std::numeric_limits<float>::infinity();
    int32_t best_id = -1;
    for (int64_t i = 0; i < vocab; ++i) {
      const float x = logits[i];
      if (!std::isfinite(x)) continue;
      const float dx = (x - rmax) * inv_t;
      if (has_min_p && dx < log_min_p) continue;
      const int32_t gid = static_cast<int32_t>(i);
      const float s = dx + util::gumbel(req.rng_key, req.rng_pos, gid);
      if (std::isnan(s)) continue;
      if (best_id < 0 || s > best_v || (s == best_v && gid < best_id)) {
        best_v = s;
        best_id = gid;
      }
    }
    if (best_id < 0) return false;
    out_tok = best_id;
    return true;
  }

  bool sample(const std::vector<const float *> &shard_logits, int vpc, int rows,
              const core::StepModel::GpuSampleReq *reqs, const float *row_maxes,
              const int32_t *greedy_picks, int32_t *out, bool round_bf16 = false) {
    if (C < 1 || max_rows < 1 || rows < 1 || vpc < 1 || static_cast<int>(shard_logits.size()) != C)
      return false;
    if (rows <= max_rows) {
      return round_bf16
                 ? sample_chunk<true>(shard_logits, vpc, rows, reqs, row_maxes, greedy_picks, out)
                 : sample_chunk<false>(shard_logits, vpc, rows, reqs, row_maxes, greedy_picks, out);
    }
    std::vector<int32_t> all_out(static_cast<size_t>(rows));
    std::vector<const float *> ptrs(static_cast<size_t>(C));
    for (int r0 = 0; r0 < rows; r0 += max_rows) {
      const int chunk = std::min(max_rows, rows - r0);
      for (int c = 0; c < C; ++c)
        ptrs[static_cast<size_t>(c)] = shard_logits[static_cast<size_t>(c)] + static_cast<size_t>(r0) * static_cast<size_t>(vpc);
      const float *rm = row_maxes ? (row_maxes + r0) : nullptr;
      const int32_t *gp = greedy_picks ? (greedy_picks + r0) : nullptr;
      const bool ok = round_bf16
                          ? sample_chunk<true>(ptrs, vpc, chunk, reqs + r0, rm, gp, all_out.data() + r0)
                          : sample_chunk<false>(ptrs, vpc, chunk, reqs + r0, rm, gp, all_out.data() + r0);
      if (!ok) return false;
    }
    for (int r = 0; r < rows; ++r) out[r] = all_out[static_cast<size_t>(r)];
    return true;
  }

  // Convenience overload for prefill or offset rows: starts at `row_offset * vpc` on each card.
  bool sample_at(const std::vector<const float *> &shard_logits, int row_offset, int vpc, int rows,
                 const core::StepModel::GpuSampleReq *reqs, int32_t *out, bool round_bf16 = false) {
    if (row_offset < 0 || static_cast<int>(shard_logits.size()) != C) return false;
    if (row_offset == 0) return sample(shard_logits, vpc, rows, reqs, nullptr, nullptr, out, round_bf16);
    std::vector<const float *> ptrs(static_cast<size_t>(C));
    for (int c = 0; c < C; ++c)
      ptrs[static_cast<size_t>(c)] = shard_logits[static_cast<size_t>(c)] + static_cast<size_t>(row_offset) * static_cast<size_t>(vpc);
    return sample(ptrs, vpc, rows, reqs, nullptr, nullptr, out, round_bf16);
  }
};

}  // namespace xenithium::arch
