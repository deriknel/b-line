// B-Line v1.5.7 · DSpine2 SDCB (QSP-Bridge) Battlemage ESIMD kernels (128 GRF, 0 spills).
#include "xenithium/kernels/drafter/dspine2.hpp"

#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels::dspine2 {

namespace esimd = sycl::ext::intel::esimd;

namespace {

constexpr int kVec = 16;

template <bool StreamL2, typename T, int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> load_vocab_vec(const T *ptr) {
  if constexpr (StreamL2) {
    return esimd::block_load<T, N>(
        ptr, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                               esimd::cache_hint_L2<esimd::cache_hint::uncached>});
  } else {
    return esimd::block_load<T, N>(ptr);
  }
}

template <bool StreamL2>
struct Ds2GatherDot2DK {
  const float *query;
  const bf16 *lm_weight;
  const int32_t *token_ids;
  float *logits_out;
  int rows;
  int num_cands;
  int hidden;
  float inv_temp;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int gid = static_cast<int>(it.get_global_id(0));
    if (gid < 0 || gid >= rows * num_cands) return;
    const int row = gid / num_cands;
    const int ci = gid % num_cands;

    const int32_t tid = token_ids[row * num_cands + ci];
    const float *qr = query + static_cast<size_t>(row) * static_cast<size_t>(hidden);
    const bf16 *wr = lm_weight + static_cast<size_t>(tid) * static_cast<size_t>(hidden);
    esimd::simd<float, kVec> acc = 0.0f;
    for (int d = 0; d < hidden; d += kVec) {
      esimd::simd<float, kVec> qv = esimd::block_load<float, kVec>(qr + d);
      esimd::simd<float, kVec> wv = load_vocab_vec<StreamL2, bf16, kVec>(wr + d);
      acc += qv * wv;
    }
    logits_out[gid] = esimd::reduce<float>(acc, std::plus<>{}) * inv_temp;
  }
};

struct Ds2CoreDynSoftmaxK {
  const float *logits_in;
  const uint8_t *dup_mask;
  float *probs_out;
  int rows;
  int num_cands;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_group(0));
    if (row >= rows) return;
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(num_cands);
    float max_l = -1e30f;
    for (int i = 0; i < num_cands; ++i) {
      const float lv = (dup_mask && dup_mask[off + i]) ? -1e9f : logits_in[off + i];
      if (lv > max_l) max_l = lv;
    }
    float denom = 0.0f;
    for (int i = 0; i < num_cands; ++i) {
      const bool masked = (dup_mask && dup_mask[off + i] != 0);
      const float e = masked ? 0.0f : esimd::exp(logits_in[off + i] - max_l);
      probs_out[off + i] = e;
      denom += e;
    }
    const float inv_d = 1.0f / (denom > 1e-30f ? denom : 1e-30f);
    for (int i = 0; i < num_cands; ++i) probs_out[off + i] *= inv_d;
  }
};

struct Ds2WeightedGatherAccK {
  const float *probs;
  const int32_t *token_ids;
  const bf16 *embed_weight;
  float *e_out;
  int rows;
  int num_cands;
  int hidden;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_group(0));
    const int c = static_cast<int>(it.get_local_id(0)) * kVec;
    if (row >= rows || c >= hidden) return;
    const size_t po = static_cast<size_t>(row) * static_cast<size_t>(num_cands);
    esimd::simd<float, kVec> acc = 0.0f;
    for (int i = 0; i < num_cands; ++i) {
      const float p = probs[po + i];
      if (p <= 0.0f) continue;
      const int32_t tid = token_ids[po + i];
      esimd::simd<float, kVec> ev = esimd::block_load<bf16, kVec>(embed_weight + static_cast<size_t>(tid) * static_cast<size_t>(hidden) + c);
      acc += ev * p;
    }
    esimd::block_store<float, kVec>(e_out + static_cast<size_t>(row) * static_cast<size_t>(hidden) + c, acc);
  }
};

struct Ds2QspSpine7FusedK {
  const float *q_sp;
  const float *k_sp;
  const float *v_sp;
  const float *alibi_slopes;
  const float *aux_prev;
  const float *rec_gate_b;
  float *aux_out;
  int rows;
  int num_heads;
  int head_dim;
  int prev_valid;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int rh = static_cast<int>(it.get_group(0));
    const int row = rh / num_heads;
    const int h = rh % num_heads;
    if (row >= rows) return;

    const int D = num_heads * head_dim;
    const float scale = esimd::rsqrt(static_cast<float>(head_dim));
    const float slope = alibi_slopes[h];
    const size_t qoff = static_cast<size_t>(row) * static_cast<size_t>(D) + static_cast<size_t>(h * head_dim);

    float scores[8] = {};
    float max_s = -1e30f;
    for (int j = 0; j <= row; ++j) {
      const size_t koff = static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(h * head_dim);
      esimd::simd<float, kVec> dv = 0.0f;
      for (int d = 0; d < head_dim; d += kVec) {
        esimd::simd<float, kVec> qv = esimd::block_load<float, kVec>(q_sp + qoff + d);
        esimd::simd<float, kVec> kv = esimd::block_load<float, kVec>(k_sp + koff + d);
        dv += qv * kv;
      }
      const float s = esimd::reduce<float>(dv, std::plus<>{}) * scale - slope * static_cast<float>(row - j);
      scores[j] = s;
      if (s > max_s) max_s = s;
    }
    float denom = 0.0f;
    for (int j = 0; j <= row; ++j) {
      scores[j] = esimd::exp(scores[j] - max_s);
      denom += scores[j];
    }
    const float inv_d = 1.0f / (denom > 1e-30f ? denom : 1e-30f);

    for (int d = 0; d < head_dim; d += kVec) {
      esimd::simd<float, kVec> acc = 0.0f;
      for (int j = 0; j <= row; ++j) {
        const size_t voff = static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(h * head_dim) + static_cast<size_t>(d);
        acc += esimd::block_load<float, kVec>(v_sp + voff) * (scores[j] * inv_d);
      }
      esimd::simd<float, kVec> gb = rec_gate_b ? esimd::block_load<float, kVec>(rec_gate_b + h * head_dim + d) : esimd::simd<float, kVec>(0.0f);
      esimd::simd<float, kVec> g = 1.0f / (1.0f + esimd::exp(-gb));
      esimd::simd<float, kVec> pv = (prev_valid && aux_prev) ? esimd::block_load<float, kVec>(aux_prev + h * head_dim + d) : esimd::simd<float, kVec>(0.0f);
      esimd::block_store<float, kVec>(aux_out + qoff + d, g * acc + (1.0f - g) * pv);
    }
  }
};

struct Ds2WritebackCtxNormK {
  float *h_inout;
  const float *wb_raw;
  const float *wb_norm_w;
  float wb_scale;
  int hidden;
  float eps;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_group(0));
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(hidden);
    esimd::simd<float, kVec> acc = 0.0f;
    for (int c = 0; c < hidden; c += kVec) {
      esimd::simd<float, kVec> v = esimd::block_load<float, kVec>(wb_raw + off + c);
      acc += v * v;
    }
    const float ss = esimd::reduce<float>(acc, std::plus<>{});
    const float inv = esimd::rsqrt(ss / static_cast<float>(hidden) + eps);
    for (int c = 0; c < hidden; c += kVec) {
      esimd::simd<float, kVec> h = esimd::block_load<float, kVec>(h_inout + off + c);
      esimd::simd<float, kVec> v = esimd::block_load<float, kVec>(wb_raw + off + c);
      esimd::simd<float, kVec> w = esimd::block_load<float, kVec>(wb_norm_w + c);
      esimd::block_store<float, kVec>(h_inout + off + c, h + (v * inv * w) * wb_scale);
    }
  }
};

}  // namespace

sycl::event sdcb_gather_dot_2d(sycl::queue &q,
                               const float *query,
                               const bf16 *lm_weight,
                               const int32_t *token_ids,
                               float *logits_out,
                               int rows,
                               int num_cands,
                               int hidden,
                               float inv_temp) {
  if (rows <= 0 || num_cands <= 0 || hidden <= 0 || (hidden % kVec) != 0)
    throw std::invalid_argument("dspine2 sdcb_gather_dot_2d: invalid shape");
  const bool st_uc = !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(num_cands);
  const size_t lsz = 16u;
  const size_t gsz = ((total + lsz - 1u) / lsz) * lsz;
  if (st_uc) {
    Ds2GatherDot2DK<true> k{query, lm_weight, token_ids, logits_out, rows, num_cands, hidden, inv_temp};
    return q.parallel_for(sycl::nd_range<1>(gsz, lsz), k);
  }
  Ds2GatherDot2DK<false> k{query, lm_weight, token_ids, logits_out, rows, num_cands, hidden, inv_temp};
  return q.parallel_for(sycl::nd_range<1>(gsz, lsz), k);
}

sycl::event sdcb_core_dyn_softmax(sycl::queue &q,
                                  const float *logits_in,
                                  const uint8_t *dup_mask,
                                  float *probs_out,
                                  int rows,
                                  int num_cands) {
  if (rows <= 0 || num_cands <= 0)
    throw std::invalid_argument("dspine2 sdcb_core_dyn_softmax: invalid shape");
  Ds2CoreDynSoftmaxK k{logits_in, dup_mask, probs_out, rows, num_cands};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows), 1u), k);
}

sycl::event sdcb_weighted_gather_acc(sycl::queue &q,
                                     const float *probs,
                                     const int32_t *token_ids,
                                     const bf16 *embed_weight,
                                     float *e_out,
                                     int rows,
                                     int num_cands,
                                     int hidden) {
  if (rows <= 0 || num_cands <= 0 || hidden <= 0 || (hidden % kVec) != 0)
    throw std::invalid_argument("dspine2 sdcb_weighted_gather_acc: invalid shape");
  const size_t lsz = static_cast<size_t>(hidden / kVec);
  Ds2WeightedGatherAccK k{probs, token_ids, embed_weight, e_out, rows, num_cands, hidden};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * lsz, lsz), k);
}

sycl::event sdcb_qsp_spine7_fused(sycl::queue &q,
                                  const float *q_sp,
                                  const float *k_sp,
                                  const float *v_sp,
                                  const float *alibi_slopes,
                                  const float *aux_prev,
                                  const float *rec_gate_b,
                                  float *aux_out,
                                  int rows,
                                  int num_heads,
                                  int head_dim,
                                  int prev_valid) {
  if (rows < 1 || rows > 8 || num_heads <= 0 || head_dim <= 0 || (head_dim % kVec) != 0)
    throw std::invalid_argument("dspine2 sdcb_qsp_spine7_fused: requires rows in 1..8 and head_dim % 16 == 0");
  Ds2QspSpine7FusedK k{q_sp, k_sp, v_sp, alibi_slopes, aux_prev, rec_gate_b, aux_out, rows, num_heads, head_dim, prev_valid};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * static_cast<size_t>(num_heads), 1u), k);
}

sycl::event sdcb_writeback_ctx_norm(sycl::queue &q,
                                    float *h_inout,
                                    const float *wb_raw,
                                    const float *wb_norm_w,
                                    float wb_scale,
                                    int rows,
                                    int hidden,
                                    float eps) {
  if (rows <= 0 || hidden <= 0 || (hidden % kVec) != 0)
    throw std::invalid_argument("dspine2 sdcb_writeback_ctx_norm: invalid shape");
  Ds2WritebackCtxNormK k{h_inout, wb_raw, wb_norm_w, wb_scale, hidden, eps};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows), 1u), k);
}

}  // namespace xenithium::kernels::dspine2
