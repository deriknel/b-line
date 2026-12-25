// B-Line v1.5.7 · DSpine2 shared Causal Tail Corrector ESIMD kernels (128 GRF, 0 spills).
#include "xenithium/kernels/drafter/dspine2.hpp"
#include "xenithium/util/gumbel.hpp"

#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels::dspine2 {

namespace esimd = sycl::ext::intel::esimd;

namespace {

constexpr int kVec = 16;

struct Ds2TailTripleNormK {
  const float *h_in;
  const float *e_in;
  const float *innov_in;
  const float *h_norm_w;
  const float *e_norm_w;
  const float *innov_norm_w;
  float *cat_out;
  int hidden;
  int use_innov;
  float eps;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_group(0));
    const int part = static_cast<int>(it.get_local_id(0));  // 0=h, 1=e, 2=innov
    const size_t H = static_cast<size_t>(hidden);
    const size_t src_off = static_cast<size_t>(row) * H;
    const size_t dst_off = static_cast<size_t>(row) * (3u * H) + static_cast<size_t>(part) * H;

    if (part == 2 && (!use_innov || !innov_in)) {
      esimd::simd<float, kVec> z = 0.0f;
      for (int c = 0; c < hidden; c += kVec) esimd::block_store<float, kVec>(cat_out + dst_off + c, z);
      return;
    }

    const float *src = (part == 0) ? (h_in + src_off) : ((part == 1) ? (e_in + src_off) : (innov_in + src_off));
    const float *nw = (part == 0) ? h_norm_w : ((part == 1) ? e_norm_w : innov_norm_w);

    esimd::simd<float, kVec> acc = 0.0f;
    for (int c = 0; c < hidden; c += kVec) {
      esimd::simd<float, kVec> v = esimd::block_load<float, kVec>(src + c);
      acc += v * v;
    }
    const float ss = esimd::reduce<float>(acc, std::plus<>{});
    const float inv = esimd::rsqrt(ss / static_cast<float>(hidden) + eps);
    for (int c = 0; c < hidden; c += kVec) {
      esimd::simd<float, kVec> v = esimd::block_load<float, kVec>(src + c);
      esimd::simd<float, kVec> w = nw ? esimd::block_load<float, kVec>(nw + c) : esimd::simd<float, kVec>(1.0f);
      esimd::block_store<float, kVec>(cat_out + dst_off + c, v * inv * w);
    }
  }
};

struct Ds2TailPfxAttnK {
  const float *q_in;
  const float *k_in;
  const float *v_in;
  float *out;
  int rows;
  int num_heads;
  int head_dim;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int rh = static_cast<int>(it.get_group(0));
    const int row = rh / num_heads;
    const int h = rh % num_heads;
    if (row >= rows) return;

    const int D = num_heads * head_dim;
    const float scale = esimd::rsqrt(static_cast<float>(head_dim));
    const size_t qoff = static_cast<size_t>(row) * static_cast<size_t>(D) + static_cast<size_t>(h * head_dim);

    float sc[8] = {};
    float max_s = -1e30f;
    for (int j = 0; j <= row; ++j) {
      const size_t koff = static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(h * head_dim);
      esimd::simd<float, kVec> dv = 0.0f;
      for (int d = 0; d < head_dim; d += kVec) {
        esimd::simd<float, kVec> qv = esimd::block_load<float, kVec>(q_in + qoff + d);
        esimd::simd<float, kVec> kv = esimd::block_load<float, kVec>(k_in + koff + d);
        dv += qv * kv;
      }
      const float s = esimd::reduce<float>(dv, std::plus<>{}) * scale;
      sc[j] = s;
      if (s > max_s) max_s = s;
    }
    float denom = 0.0f;
    for (int j = 0; j <= row; ++j) {
      sc[j] = esimd::exp(sc[j] - max_s);
      denom += sc[j];
    }
    const float inv_d = 1.0f / (denom > 1e-30f ? denom : 1e-30f);
    for (int d = 0; d < head_dim; d += kVec) {
      esimd::simd<float, kVec> acc = 0.0f;
      for (int j = 0; j <= row; ++j) {
        const size_t voff = static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(h * head_dim) + static_cast<size_t>(d);
        acc += esimd::block_load<float, kVec>(v_in + voff) * (sc[j] * inv_d);
      }
      esimd::block_store<float, kVec>(out + qoff + d, acc);
    }
  }
};

struct Ds2CandCoupledSampleK {
  const float *logits_in;
  const int32_t *cand_ids;
  int32_t *top4_ids_out;
  float *top4_scores_out;
  int rows;
  int k_cand;
  uint64_t gumbel_key;
  uint64_t base_pos;
  float inv_temp;
  int greedy;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_group(0));
    if (row >= rows) return;
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(k_cand);
    int32_t best_id[4] = {-1, -1, -1, -1};
    float best_sc[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    const uint64_t pos = base_pos + static_cast<uint64_t>(row);

    for (int i = 0; i < k_cand; ++i) {
      const int32_t tid = cand_ids[off + i];
      float sc = logits_in[off + i];
      if (!greedy) sc = sc * inv_temp + util::gumbel(gumbel_key, pos, tid);
      for (int t = 0; t < 4; ++t) {
        if (sc > best_sc[t] || (sc == best_sc[t] && (best_id[t] < 0 || tid < best_id[t]))) {
          for (int m = 3; m > t; --m) {
            best_sc[m] = best_sc[m - 1];
            best_id[m] = best_id[m - 1];
          }
          best_sc[t] = sc;
          best_id[t] = tid;
          break;
        }
      }
    }
    for (int t = 0; t < 4; ++t) {
      top4_ids_out[row * 4 + t] = best_id[t];
      top4_scores_out[row * 4 + t] = best_sc[t];
    }
  }
};

}  // namespace

sycl::event tail_triple_norm(sycl::queue &q,
                             const float *h_in,
                             const float *e_in,
                             const float *innov_in,
                             const float *h_norm_w,
                             const float *e_norm_w,
                             const float *innov_norm_w,
                             float *cat_out,
                             int rows,
                             int hidden,
                             int use_innov,
                             float eps) {
  if (rows <= 0 || hidden <= 0 || (hidden % kVec) != 0)
    throw std::invalid_argument("dspine2 tail_triple_norm: invalid shape");
  Ds2TailTripleNormK k{h_in, e_in, innov_in, h_norm_w, e_norm_w, innov_norm_w, cat_out, hidden, use_innov, eps};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * 3u, 3u), k);
}

sycl::event tail_pfx_attn(sycl::queue &q,
                          const float *q_in,
                          const float *k_in,
                          const float *v_in,
                          float *out,
                          int rows,
                          int num_heads,
                          int head_dim) {
  if (rows < 1 || rows > 8 || num_heads <= 0 || head_dim <= 0 || (head_dim % kVec) != 0)
    throw std::invalid_argument("dspine2 tail_pfx_attn: requires rows in 1..8 and head_dim % 16 == 0");
  Ds2TailPfxAttnK k{q_in, k_in, v_in, out, rows, num_heads, head_dim};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * static_cast<size_t>(num_heads), 1u), k);
}

sycl::event tail_cand_coupled_sample(sycl::queue &q,
                                     const float *logits_in,
                                     const int32_t *cand_ids,
                                     int32_t *top4_ids_out,
                                     float *top4_scores_out,
                                     int rows,
                                     int k_cand,
                                     uint64_t gumbel_key,
                                     uint64_t base_pos,
                                     float inv_temp,
                                     int greedy) {
  if (rows <= 0 || k_cand <= 0)
    throw std::invalid_argument("dspine2 tail_cand_coupled_sample: invalid shape");
  Ds2CandCoupledSampleK k{logits_in, cand_ids, top4_ids_out, top4_scores_out, rows, k_cand, gumbel_key, base_pos, inv_temp, greedy};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows), 1u), k);
}

}  // namespace xenithium::kernels::dspine2
