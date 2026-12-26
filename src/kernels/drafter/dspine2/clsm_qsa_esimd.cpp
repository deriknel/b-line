// B-Line v1.5.7 · DSpine2 CLSM QSA shared-KV reader ESIMD kernels (128 GRF, 0 spills).
// Uses precomputed FP64-derived NeoX RoPE cos/sin table (ZERO SFU trig) and iGPU-guarded .st.uc KV loads.
#include "xenithium/kernels/drafter/dspine2.hpp"

#include <cmath>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels::dspine2 {

namespace esimd = sycl::ext::intel::esimd;

namespace {

constexpr int kVec = 16;

template <bool StreamL2, typename T, int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> load_kv_vec(const T *ptr) {
  if constexpr (StreamL2) {
    return esimd::block_load<T, N>(
        ptr, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                               esimd::cache_hint_L2<esimd::cache_hint::uncached>});
  } else {
    return esimd::block_load<T, N>(ptr);
  }
}

struct Ds2QsaQkvPrepK {
  const float *q_in;
  const float *k_in;
  const float *q_norm_w;
  const float *k_norm_w;
  const float *rope_cos_sin;
  float *q_out;
  float *k_out;
  int num_q_heads;
  int num_kv_heads;
  int head_dim;
  int32_t base_pos;
  float eps;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int gid = static_cast<int>(it.get_group(0));
    const int total_heads = num_q_heads + num_kv_heads;
    const int row = gid / total_heads;
    const int hidx = gid % total_heads;
    const bool is_q = (hidx < num_q_heads);
    const int h = is_q ? hidx : (hidx - num_q_heads);
    const int nh = is_q ? num_q_heads : num_kv_heads;
    const float *src = (is_q ? q_in : k_in) + (static_cast<size_t>(row) * static_cast<size_t>(nh) + static_cast<size_t>(h)) * static_cast<size_t>(head_dim);
    const float *nw = is_q ? q_norm_w : k_norm_w;
    float *dst = (is_q ? q_out : k_out) + (static_cast<size_t>(row) * static_cast<size_t>(nh) + static_cast<size_t>(h)) * static_cast<size_t>(head_dim);

    esimd::simd<float, kVec> acc = 0.0f;
    for (int d = 0; d < head_dim; d += kVec) {
      esimd::simd<float, kVec> v = esimd::block_load<float, kVec>(src + d);
      acc += v * v;
    }
    const float ss = esimd::reduce<float>(acc, std::plus<>{});
    const float inv = esimd::rsqrt(ss / static_cast<float>(head_dim) + eps);

    // Gemma (1 + w) RMSNorm + precomputed FP64-derived NeoX RoPE table lookup
    const int half = head_dim / 2;
    const float *rc = rope_cos_sin + static_cast<size_t>(base_pos + row) * static_cast<size_t>(head_dim);

    for (int d = 0; d < half; d += kVec) {
      esimd::simd<float, kVec> x0 = esimd::block_load<float, kVec>(src + d);
      esimd::simd<float, kVec> x1 = esimd::block_load<float, kVec>(src + half + d);
      esimd::simd<float, kVec> w0 = esimd::block_load<float, kVec>(nw + d);
      esimd::simd<float, kVec> w1 = esimd::block_load<float, kVec>(nw + half + d);
      x0 = x0 * inv * (1.0f + w0);
      x1 = x1 * inv * (1.0f + w1);

      esimd::simd<float, kVec> cs = esimd::block_load<float, kVec>(rc + d);
      esimd::simd<float, kVec> sn = esimd::block_load<float, kVec>(rc + half + d);
      esimd::block_store<float, kVec>(dst + d, x0 * cs - x1 * sn);
      esimd::block_store<float, kVec>(dst + half + d, x1 * cs + x0 * sn);
    }
  }
};

template <bool StreamL2>
struct Ds2QsaSplitKIndirectK {
  const float *q_rot;
  const bf16 *k_tgt_cache;
  const bf16 *v_tgt_cache;
  const int32_t *pos_list;
  float *part_out;
  float *part_lse;
  int rows;
  int num_pos;
  int num_q_heads;
  int num_kv_heads;
  int head_dim;
  int num_splits;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int gid = static_cast<int>(it.get_group(0));
    const int sp = gid % num_splits;
    const int rh = gid / num_splits;
    const int row = rh / num_q_heads;
    const int qh = rh % num_q_heads;
    if (row >= rows) return;

    const int gqa_rep = num_q_heads / num_kv_heads;
    const int kh = qh / gqa_rep;
    const int chunk = (num_pos + num_splits - 1) / num_splits;
    const int p0 = sp * chunk;
    const int p1 = (p0 + chunk < num_pos) ? (p0 + chunk) : num_pos;

    const size_t q_off = (static_cast<size_t>(row) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(head_dim);
    const size_t out_off = static_cast<size_t>(gid) * static_cast<size_t>(head_dim);

    if (p0 >= p1) {
      part_lse[gid] = -1e30f;
      esimd::simd<float, kVec> z = 0.0f;
      for (int d = 0; d < head_dim; d += kVec) esimd::block_store<float, kVec>(part_out + out_off + d, z);
      return;
    }

    const float scale = esimd::rsqrt(static_cast<float>(head_dim));
    float m_run = -1e30f;
    float l_run = 0.0f;

    // Zero output accumulator in memory first so register pressure stays strictly <= 128 GRF.
    esimd::simd<float, kVec> z = 0.0f;
    for (int d = 0; d < head_dim; d += kVec) esimd::block_store<float, kVec>(part_out + out_off + d, z);

    for (int i = p0; i < p1; ++i) {
      const int32_t pos = pos_list[i];
      const size_t kv_off = (static_cast<size_t>(pos) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
      esimd::simd<float, kVec> dot_v = 0.0f;
      for (int d = 0; d < head_dim; d += kVec) {
        esimd::simd<float, kVec> qv = esimd::block_load<float, kVec>(q_rot + q_off + d);
        esimd::simd<float, kVec> kv = load_kv_vec<StreamL2, bf16, kVec>(k_tgt_cache + kv_off + d);
        dot_v += qv * kv;
      }
      const float s = esimd::reduce<float>(dot_v, std::plus<>{}) * scale;
      const float m_new = (s > m_run) ? s : m_run;
      const float alpha = esimd::exp(m_run - m_new);
      const float beta = esimd::exp(s - m_new);
      l_run = l_run * alpha + beta;
      m_run = m_new;
      for (int d = 0; d < head_dim; d += kVec) {
        esimd::simd<float, kVec> acc = esimd::block_load<float, kVec>(part_out + out_off + d);
        esimd::simd<float, kVec> vv = load_kv_vec<StreamL2, bf16, kVec>(v_tgt_cache + kv_off + d);
        esimd::block_store<float, kVec>(part_out + out_off + d, acc * alpha + vv * beta);
      }
    }
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (int d = 0; d < head_dim; d += kVec) {
      esimd::simd<float, kVec> acc = esimd::block_load<float, kVec>(part_out + out_off + d);
      esimd::block_store<float, kVec>(part_out + out_off + d, acc * inv_l);
    }
    part_lse[gid] = m_run + esimd::log(l_run > 1e-30f ? l_run : 1e-30f);
  }
};

struct Ds2QsaCombineBlk7SinkGateK {
  const float *q_rot;
  const float *k_blk;
  const float *v_blk;
  const float *part_out;
  const float *part_lse;
  const float *sink_logits;
  const float *gate_w;
  float *out;
  int rows;
  int num_q_heads;
  int num_kv_heads;
  int head_dim;
  int num_splits;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int rh = static_cast<int>(it.get_group(0));
    const int row = rh / num_q_heads;
    const int qh = rh % num_q_heads;
    if (row >= rows) return;

    const int gqa_rep = num_q_heads / num_kv_heads;
    const int kh = qh / gqa_rep;
    const size_t q_off = static_cast<size_t>(rh) * static_cast<size_t>(head_dim);
    const float scale = esimd::rsqrt(static_cast<float>(head_dim));

    float max_lse = sink_logits ? sink_logits[qh] : -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
      const float lv = part_lse[rh * num_splits + sp];
      if (lv > max_lse) max_lse = lv;
    }
    float blk_scores[8] = {};
    for (int j = 0; j <= row; ++j) {
      const size_t koff = (static_cast<size_t>(j) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
      esimd::simd<float, kVec> dv = 0.0f;
      for (int d = 0; d < head_dim; d += kVec) {
        esimd::simd<float, kVec> qv = esimd::block_load<float, kVec>(q_rot + q_off + d);
        esimd::simd<float, kVec> kv = esimd::block_load<float, kVec>(k_blk + koff + d);
        dv += qv * kv;
      }
      const float s = esimd::reduce<float>(dv, std::plus<>{}) * scale;
      blk_scores[j] = s;
      if (s > max_lse) max_lse = s;
    }

    float denom = sink_logits ? esimd::exp(sink_logits[qh] - max_lse) : 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
      const float lv = part_lse[rh * num_splits + sp];
      if (lv > -1e20f) denom += esimd::exp(lv - max_lse);
    }
    for (int j = 0; j <= row; ++j) denom += esimd::exp(blk_scores[j] - max_lse);

    const float inv_d = 1.0f / (denom > 1e-30f ? denom : 1e-30f);
    const float gate = gate_w ? (1.0f / (1.0f + esimd::exp(-gate_w[qh]))) : 1.0f;

    for (int d = 0; d < head_dim; d += kVec) {
      esimd::simd<float, kVec> acc = 0.0f;
      for (int sp = 0; sp < num_splits; ++sp) {
        const float lv = part_lse[rh * num_splits + sp];
        if (lv > -1e20f) {
          const float w = esimd::exp(lv - max_lse) * inv_d;
          const size_t poff = static_cast<size_t>(rh * num_splits + sp) * static_cast<size_t>(head_dim) + static_cast<size_t>(d);
          acc += esimd::block_load<float, kVec>(part_out + poff) * w;
        }
      }
      for (int j = 0; j <= row; ++j) {
        const float w = esimd::exp(blk_scores[j] - max_lse) * inv_d;
        const size_t voff = (static_cast<size_t>(j) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim) + static_cast<size_t>(d);
        acc += esimd::block_load<float, kVec>(v_blk + voff) * w;
      }
      esimd::block_store<float, kVec>(out + q_off + d, acc * gate);
    }
  }
};

}  // namespace

sycl::event clsm_qsa_qkv_prep(sycl::queue &q,
                              const float *q_in,
                              const float *k_in,
                              const float *q_norm_w,
                              const float *k_norm_w,
                              const float *rope_cos_sin,
                              float *q_out,
                              float *k_out,
                              int rows,
                              int num_q_heads,
                              int num_kv_heads,
                              int head_dim,
                              int32_t base_pos,
                              float eps) {
  if (rows <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim % (2 * kVec)) != 0)
    throw std::invalid_argument("dspine2 clsm_qsa_qkv_prep: invalid shape");
  Ds2QsaQkvPrepK k{q_in, k_in, q_norm_w, k_norm_w, rope_cos_sin, q_out, k_out, num_q_heads, num_kv_heads, head_dim, base_pos, eps};
  const size_t gsz = static_cast<size_t>(rows) * static_cast<size_t>(num_q_heads + num_kv_heads);
  return q.parallel_for(sycl::nd_range<1>(gsz, 1u), k);
}

sycl::event clsm_qsa_splitk_indirect(sycl::queue &q,
                                     const float *q_rot,
                                     const bf16 *k_tgt_cache,
                                     const bf16 *v_tgt_cache,
                                     const int32_t *pos_list,
                                     float *part_out,
                                     float *part_lse,
                                     int rows,
                                     int num_pos,
                                     int num_q_heads,
                                     int num_kv_heads,
                                     int head_dim,
                                     int num_splits) {
  if (rows <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
      head_dim <= 0 || (head_dim % kVec) != 0 || num_splits <= 0)
    throw std::invalid_argument("dspine2 clsm_qsa_splitk_indirect: invalid shape");
  const bool st_uc = !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
  const size_t gsz = static_cast<size_t>(rows) * static_cast<size_t>(num_q_heads) * static_cast<size_t>(num_splits);
  if (st_uc) {
    Ds2QsaSplitKIndirectK<true> k{q_rot, k_tgt_cache, v_tgt_cache, pos_list, part_out, part_lse,
                                  rows, num_pos, num_q_heads, num_kv_heads, head_dim, num_splits};
    return q.parallel_for(sycl::nd_range<1>(gsz, 1u), k);
  }
  Ds2QsaSplitKIndirectK<false> k{q_rot, k_tgt_cache, v_tgt_cache, pos_list, part_out, part_lse,
                                 rows, num_pos, num_q_heads, num_kv_heads, head_dim, num_splits};
  return q.parallel_for(sycl::nd_range<1>(gsz, 1u), k);
}

sycl::event clsm_qsa_combine_blk7_sink_gate(sycl::queue &q,
                                            const float *q_rot,
                                            const float *k_blk,
                                            const float *v_blk,
                                            const float *part_out,
                                            const float *part_lse,
                                            const float *sink_logits,
                                            const float *gate_w,
                                            float *out,
                                            int rows,
                                            int num_q_heads,
                                            int num_kv_heads,
                                            int head_dim,
                                            int num_splits) {
  if (rows < 1 || rows > 8 || num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
      head_dim <= 0 || (head_dim % kVec) != 0 || num_splits <= 0)
    throw std::invalid_argument("dspine2 clsm_qsa_combine_blk7_sink_gate: invalid shape (rows must be 1..8)");
  Ds2QsaCombineBlk7SinkGateK k{q_rot, k_blk, v_blk, part_out, part_lse, sink_logits, gate_w, out,
                               rows, num_q_heads, num_kv_heads, head_dim, num_splits};
  const size_t gsz = static_cast<size_t>(rows) * static_cast<size_t>(num_q_heads);
  return q.parallel_for(sycl::nd_range<1>(gsz, 1u), k);
}

}  // namespace xenithium::kernels::dspine2
