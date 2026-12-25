// B-Line v1.5.7 · DSpine2 entry dual-norm, slot init, and sub-layer conv2 ESIMD kernels.
#include "xenithium/kernels/drafter/dspine2.hpp"

#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels::dspine2 {

namespace esimd = sycl::ext::intel::esimd;

namespace {

constexpr int kVec = 16;

struct Ds2EntryAuxDualNormK {
  const bf16 *h_in;
  const bf16 *aux_in;
  const float *h_norm_w;
  const float *aux_norm_w;
  float *h_out;
  float *aux_out;
  int hidden;
  int d_sp;
  float eps;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_group(0));
    const int kind = static_cast<int>(it.get_local_id(0));  // 0 = h, 1 = aux
    if (kind == 0) {
      const bf16 *src = h_in + static_cast<size_t>(row) * static_cast<size_t>(hidden);
      float *dst = h_out + static_cast<size_t>(row) * static_cast<size_t>(hidden);
      esimd::simd<float, kVec> acc = 0.0f;
      for (int c = 0; c < hidden; c += kVec) {
        esimd::simd<float, kVec> v = esimd::block_load<bf16, kVec>(src + c);
        acc += v * v;
      }
      const float ss = esimd::reduce<float>(acc, std::plus<>{});
      const float inv = esimd::rsqrt(ss / static_cast<float>(hidden) + eps);
      for (int c = 0; c < hidden; c += kVec) {
        esimd::simd<float, kVec> v = esimd::block_load<bf16, kVec>(src + c);
        esimd::simd<float, kVec> w = esimd::block_load<float, kVec>(h_norm_w + c);
        esimd::block_store<float, kVec>(dst + c, v * inv * w);
      }
    } else if (kind == 1 && aux_in && aux_out && aux_norm_w && d_sp > 0) {
      const bf16 *src = aux_in + static_cast<size_t>(row) * static_cast<size_t>(d_sp);
      float *dst = aux_out + static_cast<size_t>(row) * static_cast<size_t>(d_sp);
      esimd::simd<float, kVec> acc = 0.0f;
      for (int c = 0; c < d_sp; c += kVec) {
        esimd::simd<float, kVec> v = esimd::block_load<bf16, kVec>(src + c);
        acc += v * v;
      }
      const float ss = esimd::reduce<float>(acc, std::plus<>{});
      const float inv = esimd::rsqrt(ss / static_cast<float>(d_sp) + eps);
      for (int c = 0; c < d_sp; c += kVec) {
        esimd::simd<float, kVec> v = esimd::block_load<bf16, kVec>(src + c);
        esimd::simd<float, kVec> w = esimd::block_load<float, kVec>(aux_norm_w + c);
        esimd::block_store<float, kVec>(dst + c, v * inv * w);
      }
    }
  }
};

struct Ds2SlotInitCtx0K {
  bf16 *h_prev;
  bf16 *aux_prev;
  bf16 *gdn_bnd;
  int32_t *gdn_bnd_valid;
  int hidden;
  int d_sp;
  int num_gdn;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int tid = static_cast<int>(it.get_global_id(0));
    const int base = tid * kVec;
    esimd::simd<bf16, kVec> z = static_cast<bf16>(0.0f);
    if (h_prev && base < hidden) esimd::block_store<bf16, kVec>(h_prev + base, z);
    if (aux_prev && base < d_sp) esimd::block_store<bf16, kVec>(aux_prev + base, z);
    if (gdn_bnd && base < 3 * num_gdn * hidden) esimd::block_store<bf16, kVec>(gdn_bnd + base, z);
    if (tid == 0 && gdn_bnd_valid) {
      for (int g = 0; g < num_gdn; ++g) gdn_bnd_valid[g] = 0;
    }
  }
};

struct Ds2Conv2PrepSteerK {
  const float *h_in;
  const float *q_steer;
  const bf16 *h_prev;
  const float *conv2_w;
  float *out;
  int rows;
  int hidden;
  int prev_valid;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_group(0));
    const int c = static_cast<int>(it.get_local_id(0)) * kVec;
    if (row >= rows || c >= hidden) return;
    const size_t H = static_cast<size_t>(hidden);
    esimd::simd<float, kVec> cur = esimd::block_load<float, kVec>(h_in + static_cast<size_t>(row) * H + c);
    esimd::simd<float, kVec> prev = 0.0f;
    if (row > 0) {
      prev = esimd::block_load<float, kVec>(h_in + static_cast<size_t>(row - 1) * H + c);
    } else if (prev_valid && h_prev) {
      prev = esimd::block_load<bf16, kVec>(h_prev + c);
    }
    esimd::simd<float, kVec> w0 = esimd::block_load<float, kVec>(conv2_w + c);
    esimd::simd<float, kVec> w1 = esimd::block_load<float, kVec>(conv2_w + H + c);
    esimd::simd<float, kVec> y = prev * w0 + cur * w1;
    if (q_steer) {
      esimd::simd<float, kVec> st = esimd::block_load<float, kVec>(q_steer + static_cast<size_t>(row) * H + c);
      y += st;
    }
    esimd::block_store<float, kVec>(out + static_cast<size_t>(row) * H + c, y);
  }
};

struct Ds2Conv2FinishNormK {
  const float *x_in;
  const float *norm_w;
  float *out;
  int hidden;
  float eps;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_group(0));
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(hidden);
    esimd::simd<float, kVec> acc = 0.0f;
    for (int c = 0; c < hidden; c += kVec) {
      esimd::simd<float, kVec> v = esimd::block_load<float, kVec>(x_in + off + c);
      acc += v * v;
    }
    const float ss = esimd::reduce<float>(acc, std::plus<>{});
    const float inv = esimd::rsqrt(ss / static_cast<float>(hidden) + eps);
    for (int c = 0; c < hidden; c += kVec) {
      esimd::simd<float, kVec> v = esimd::block_load<float, kVec>(x_in + off + c);
      esimd::simd<float, kVec> w = esimd::block_load<float, kVec>(norm_w + c);
      esimd::block_store<float, kVec>(out + off + c, v * inv * w);
    }
  }
};

}  // namespace

sycl::event entry_aux_dual_norm(sycl::queue &q,
                                const bf16 *h_in,
                                const bf16 *aux_in,
                                const float *h_norm_w,
                                const float *aux_norm_w,
                                float *h_out,
                                float *aux_out,
                                int rows,
                                int hidden,
                                int d_sp,
                                float eps) {
  if (rows <= 0 || hidden <= 0 || (hidden % kVec) != 0 || (d_sp > 0 && (d_sp % kVec) != 0))
    throw std::invalid_argument("dspine2 entry_aux_dual_norm: invalid shape");
  Ds2EntryAuxDualNormK k{h_in, aux_in, h_norm_w, aux_norm_w, h_out, aux_out, hidden, d_sp, eps};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * 2u, 2u), k);
}

sycl::event slot_init_ctx0(sycl::queue &q,
                           bf16 *h_prev,
                           bf16 *aux_prev,
                           bf16 *gdn_bnd,
                           int32_t *gdn_bnd_valid,
                           int hidden,
                           int d_sp,
                           int num_gdn) {
  if (hidden <= 0 || (hidden % kVec) != 0 || d_sp < 0 || (d_sp % kVec) != 0 || num_gdn < 0)
    throw std::invalid_argument("dspine2 slot_init_ctx0: requires hidden > 0, hidden/d_sp % 16 == 0");
  const int max_elems = std::max({hidden, d_sp, 3 * std::max(1, num_gdn) * hidden});
  const size_t n_vec = static_cast<size_t>((max_elems + kVec - 1) / kVec);
  const size_t lsz = 16u;
  const size_t gsz = ((n_vec + lsz - 1u) / lsz) * lsz;
  Ds2SlotInitCtx0K k{h_prev, aux_prev, gdn_bnd, gdn_bnd_valid, hidden, d_sp, num_gdn};
  return q.parallel_for(sycl::nd_range<1>(gsz, lsz), k);
}

sycl::event conv2_prep_steer(sycl::queue &q,
                             const float *h_in,
                             const float *q_steer,
                             const bf16 *h_prev,
                             const float *conv2_w,
                             float *out,
                             int rows,
                             int hidden,
                             int prev_valid) {
  if (rows <= 0 || hidden <= 0 || (hidden % kVec) != 0)
    throw std::invalid_argument("dspine2 conv2_prep_steer: invalid shape");
  const size_t lsz = static_cast<size_t>(hidden / kVec);
  Ds2Conv2PrepSteerK k{h_in, q_steer, h_prev, conv2_w, out, rows, hidden, prev_valid};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * lsz, lsz), k);
}

sycl::event conv2_finish_norm(sycl::queue &q,
                              const float *x_in,
                              const float *norm_w,
                              float *out,
                              int rows,
                              int hidden,
                              float eps) {
  if (rows <= 0 || hidden <= 0 || (hidden % kVec) != 0)
    throw std::invalid_argument("dspine2 conv2_finish_norm: invalid shape");
  Ds2Conv2FinishNormK k{x_in, norm_w, out, hidden, eps};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows), 1u), k);
}

}  // namespace xenithium::kernels::dspine2
