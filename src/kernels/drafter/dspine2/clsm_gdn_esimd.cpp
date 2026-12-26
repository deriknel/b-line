// B-Line v1.5.7 · DSpine2 CLSM GDN reader + exact 7x7 nilpotent WY inverse + eager 2L commit ESIMD kernels.
#include "xenithium/kernels/drafter/dspine2.hpp"

#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels::dspine2 {

namespace esimd = sycl::ext::intel::esimd;

namespace {

constexpr int kVec = 16;

template <bool StreamL2, typename T, int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> load_state_vec(const T *ptr) {
  if constexpr (StreamL2) {
    return esimd::block_load<T, N>(
        ptr, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                               esimd::cache_hint_L2<esimd::cache_hint::uncached>});
  } else {
    return esimd::block_load<T, N>(ptr);
  }
}

struct Ds2GdnConv4PrepK {
  const bf16 *bnd_x;
  int bnd_valid;
  const float *x_blk;
  const float *conv_w;
  float *y_out;
  int rows;
  int channels;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_group(0));
    const int c = static_cast<int>(it.get_local_id(0)) * kVec;
    if (row >= rows || c >= channels) return;

    const int first_valid = 3 - (bnd_valid < 0 ? 0 : (bnd_valid > 3 ? 3 : bnd_valid));
    const size_t C = static_cast<size_t>(channels);
    esimd::simd<float, kVec> acc = 0.0f;

    for (int tap = 0; tap < 4; ++tap) {
      const int src_row = row - (3 - tap);
      esimd::simd<float, kVec> xv = 0.0f;
      if (src_row >= 0) {
        xv = esimd::block_load<float, kVec>(x_blk + static_cast<size_t>(src_row) * C + c);
      } else {
        const int btap = 3 + src_row;
        if (btap >= first_valid && bnd_x) {
          xv = esimd::block_load<bf16, kVec>(bnd_x + static_cast<size_t>(btap) * C + c);
        }
      }
      esimd::simd<float, kVec> wv = esimd::block_load<float, kVec>(conv_w + static_cast<size_t>(tap) * C + c);
      acc += xv * wv;
    }
    esimd::simd<float, kVec> sig = 1.0f / (1.0f + esimd::exp(-acc));
    esimd::block_store<float, kVec>(y_out + static_cast<size_t>(row) * C + c, acc * sig);
  }
};

// Exact 7x7 nilpotent WY inverse + read-only S_0 projection + gated RMSNorm (128 GRF, 0 spills).
// Each work-group handles one value head `vh`; each lane `r` in [0..head_dim) processes one V row of S_0.
template <bool StreamL2>
struct Ds2GdnStateWy7NormK {
  const float *S_readonly;
  const float *q_blk;
  const float *k_blk;
  const float *v_blk;
  const float *g_blk;
  const float *beta_blk;
  const float *norm_w;
  const float *z_blk;
  float *out;
  int rows;
  int num_v_heads;
  int num_k_heads;
  int head_dim;
  float eps;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int vh = static_cast<int>(it.get_group(0));
    const int r = static_cast<int>(it.get_local_id(0));  // 0..head_dim-1 (one V-row per thread)
    if (vh >= num_v_heads || r >= head_dim) return;

    const int rep = num_v_heads / num_k_heads;
    const int kh = vh / rep;
    const int M = (rows > 7) ? 7 : rows;

    // SLM layout (validated head_dim == 128, M in 1..7):
    //   [0..48]: T[7][7] (196 B), [49..55]: G[7] (28 B), [56..104]: qk_dec[7][7] (196 B),
    //   [kSlmOutBase..kSlmOutBase + 7*128 - 1]: o_tmp[7][128] (3584 B) -> exact 4096 B total.
    constexpr uint32_t kSlmOutBase = 128u;
    static_assert(kSlmOutBase >= 105u && (kSlmOutBase + 7u * 128u) * 4u <= 4096u, "SLM overflow");
    esimd::slm_init(4096u);

    if (r == 0) {
      float G[7] = {};
      float L[7][7] = {};
      for (int i = 0; i < M; ++i) {
        const float gi = g_blk[i * num_v_heads + vh];
        G[i] = (i == 0 ? 0.0f : G[i - 1]) + gi;
        esimd::slm_scalar_store<float>(static_cast<uint32_t>((49 + i) * 4), G[i]);
      }
      for (int i = 0; i < M; ++i) {
        const float bi = beta_blk[i * num_v_heads + vh];
        const size_t ki_off = (static_cast<size_t>(i) * static_cast<size_t>(num_k_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
        for (int j = 0; j < i; ++j) {
          const size_t kj_off = (static_cast<size_t>(j) * static_cast<size_t>(num_k_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
          esimd::simd<float, kVec> dv = 0.0f;
          for (int d = 0; d < head_dim; d += kVec) {
            esimd::simd<float, kVec> a = esimd::block_load<float, kVec>(k_blk + ki_off + d);
            esimd::simd<float, kVec> b = esimd::block_load<float, kVec>(k_blk + kj_off + d);
            dv += a * b;
          }
          L[i][j] = bi * esimd::exp(G[i] - G[j]) * esimd::reduce<float>(dv, std::plus<>{});
        }
        const size_t qi_off = ki_off;
        for (int j = 0; j <= i; ++j) {
          const size_t kj_off = (static_cast<size_t>(j) * static_cast<size_t>(num_k_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
          esimd::simd<float, kVec> dv = 0.0f;
          for (int d = 0; d < head_dim; d += kVec) {
            esimd::simd<float, kVec> a = esimd::block_load<float, kVec>(q_blk + qi_off + d);
            esimd::simd<float, kVec> b = esimd::block_load<float, kVec>(k_blk + kj_off + d);
            dv += a * b;
          }
          const float qkd = esimd::exp(G[i] - G[j]) * esimd::reduce<float>(dv, std::plus<>{});
          esimd::slm_scalar_store<float>(static_cast<uint32_t>((56 + i * 7 + j) * 4), qkd);
        }
      }
      // Exact nilpotent inverse (I - L)(I + L^2)(I + L^4)
      float L2[7][7] = {};
      float L4[7][7] = {};
      float T1[7][7] = {};
      for (int i = 2; i < M; ++i) {
        for (int j = 0; j <= i - 2; ++j) {
          float s = 0.0f;
          for (int p = j + 1; p < i; ++p) s += L[i][p] * L[p][j];
          L2[i][j] = s;
        }
      }
      for (int i = 4; i < M; ++i) {
        for (int j = 0; j <= i - 4; ++j) {
          float s = 0.0f;
          for (int p = j + 2; p <= i - 2; ++p) s += L2[i][p] * L2[p][j];
          L4[i][j] = s;
        }
      }
      for (int i = 0; i < M; ++i) {
        for (int j = 0; j <= i; ++j) {
          float s = (i == j) ? 1.0f : -L[i][j];
          if (j <= i - 2) {
            s += L2[i][j];
            for (int p = j + 2; p < i; ++p) s -= L[i][p] * L2[p][j];
          }
          T1[i][j] = s;
        }
      }
      for (int i = 0; i < M; ++i) {
        for (int j = 0; j <= i; ++j) {
          float s = T1[i][j];
          if (j <= i - 4) {
            for (int p = j + 4; p <= i; ++p) s += T1[i][p] * L4[p][j];
          }
          esimd::slm_scalar_store<float>(static_cast<uint32_t>((i * 7 + j) * 4), s);
        }
      }
    }
    esimd::barrier();

    // Each thread `r` loads its S_0[vh, r, :] row read-only and computes Sk[0..M-1], Sq[0..M-1].
    const float *srow = S_readonly + (static_cast<size_t>(vh) * static_cast<size_t>(head_dim) + static_cast<size_t>(r)) * static_cast<size_t>(head_dim);
    float rhs[7] = {};
    float sq[7] = {};
    float G_loc[7] = {};
    for (int i = 0; i < M; ++i) G_loc[i] = esimd::slm_scalar_load<float>(static_cast<uint32_t>((49 + i) * 4));

    for (int i = 0; i < M; ++i) {
      const size_t k_off = (static_cast<size_t>(i) * static_cast<size_t>(num_k_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
      esimd::simd<float, kVec> acc_k = 0.0f;
      esimd::simd<float, kVec> acc_q = 0.0f;
      for (int d = 0; d < head_dim; d += kVec) {
        esimd::simd<float, kVec> sv = load_state_vec<StreamL2, float, kVec>(srow + d);
        esimd::simd<float, kVec> kv = esimd::block_load<float, kVec>(k_blk + k_off + d);
        esimd::simd<float, kVec> qv = esimd::block_load<float, kVec>(q_blk + k_off + d);
        acc_k += sv * kv;
        acc_q += sv * qv;
      }
      const float sk_i = esimd::reduce<float>(acc_k, std::plus<>{});
      sq[i] = esimd::reduce<float>(acc_q, std::plus<>{});
      const float v_ir = v_blk[(static_cast<size_t>(i) * static_cast<size_t>(num_v_heads) + static_cast<size_t>(vh)) * static_cast<size_t>(head_dim) + static_cast<size_t>(r)];
      const float bi = beta_blk[i * num_v_heads + vh];
      rhs[i] = bi * (v_ir - esimd::exp(G_loc[i]) * sk_i);
    }

    float U[7] = {};
    for (int i = 0; i < M; ++i) {
      float s = 0.0f;
      for (int j = 0; j <= i; ++j) {
        s += esimd::slm_scalar_load<float>(static_cast<uint32_t>((i * 7 + j) * 4)) * rhs[j];
      }
      U[i] = s;
    }

    for (int i = 0; i < M; ++i) {
      float o_ir = esimd::exp(G_loc[i]) * sq[i];
      for (int j = 0; j <= i; ++j) {
        o_ir += esimd::slm_scalar_load<float>(static_cast<uint32_t>((56 + i * 7 + j) * 4)) * U[j];
      }
      esimd::slm_scalar_store<float>(static_cast<uint32_t>((kSlmOutBase + static_cast<uint32_t>(i * head_dim + r)) * 4u), o_ir);
    }
    esimd::barrier();

    // Per-row RMSNorm + sigmoid(z) gate
    for (int i = 0; i < M; ++i) {
      float ss = 0.0f;
      for (int d = 0; d < head_dim; ++d) {
        const float v = esimd::slm_scalar_load<float>(static_cast<uint32_t>((kSlmOutBase + static_cast<uint32_t>(i * head_dim + d)) * 4u));
        ss += v * v;
      }
      const float inv = esimd::rsqrt(ss / static_cast<float>(head_dim) + eps);
      const float o_ir = esimd::slm_scalar_load<float>(static_cast<uint32_t>((kSlmOutBase + static_cast<uint32_t>(i * head_dim + r)) * 4u));
      const size_t ooff = (static_cast<size_t>(i) * static_cast<size_t>(num_v_heads) + static_cast<size_t>(vh)) * static_cast<size_t>(head_dim) + static_cast<size_t>(r);
      const float gate = z_blk ? (1.0f / (1.0f + esimd::exp(-z_blk[ooff]))) : 1.0f;
      out[ooff] = o_ir * inv * norm_w[r] * gate;
    }
  }
};

struct Ds2ClsmGateAddK {
  float *h_inout;
  const float *clsm_out;
  const float *gate_alpha;
  int rows;
  int hidden;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_group(0));
    const int c = static_cast<int>(it.get_local_id(0)) * kVec;
    if (row >= rows || c >= hidden) return;
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(hidden) + static_cast<size_t>(c);
    esimd::simd<float, kVec> h = esimd::block_load<float, kVec>(h_inout + off);
    esimd::simd<float, kVec> y = esimd::block_load<float, kVec>(clsm_out + off);
    esimd::simd<float, kVec> a = esimd::block_load<float, kVec>(gate_alpha + c);
    esimd::block_store<float, kVec>(h_inout + off, h + y * a);
  }
};

// Eager 2-layer commit kernel: replays `accept_rows` committed rows into `S_inout` in-place.
struct Ds2GdnReplayCommitOnlyK {
  float *S_inout;
  const float *k_log;
  const float *v_log;
  const float *g_log;
  const float *beta_log;
  int accept_rows;
  int num_v_heads;
  int num_k_heads;
  int head_dim;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int vh = static_cast<int>(it.get_group(0));
    const int r = static_cast<int>(it.get_local_id(0));
    if (vh >= num_v_heads || r >= head_dim || accept_rows <= 0) return;

    const int rep = num_v_heads / num_k_heads;
    const int kh = vh / rep;
    float *srow = S_inout + (static_cast<size_t>(vh) * static_cast<size_t>(head_dim) + static_cast<size_t>(r)) * static_cast<size_t>(head_dim);

    for (int t = 0; t < accept_rows; ++t) {
      const float dec = esimd::exp(g_log[t * num_v_heads + vh]);
      const float bt = beta_log[t * num_v_heads + vh];
      const size_t k_off = (static_cast<size_t>(t) * static_cast<size_t>(num_k_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
      const float vr = v_log[(static_cast<size_t>(t) * static_cast<size_t>(num_v_heads) + static_cast<size_t>(vh)) * static_cast<size_t>(head_dim) + static_cast<size_t>(r)];

      esimd::simd<float, kVec> dot_v = 0.0f;
      for (int d = 0; d < head_dim; d += kVec) {
        esimd::simd<float, kVec> sv = esimd::block_load<float, kVec>(srow + d) * dec;
        esimd::simd<float, kVec> kv = esimd::block_load<float, kVec>(k_log + k_off + d);
        esimd::block_store<float, kVec>(srow + d, sv);
        dot_v += sv * kv;
      }
      const float delta = (vr - esimd::reduce<float>(dot_v, std::plus<>{})) * bt;
      for (int d = 0; d < head_dim; d += kVec) {
        esimd::simd<float, kVec> sv = esimd::block_load<float, kVec>(srow + d);
        esimd::simd<float, kVec> kv = esimd::block_load<float, kVec>(k_log + k_off + d);
        esimd::block_store<float, kVec>(srow + d, sv + delta * kv);
      }
    }
  }
};

}  // namespace

sycl::event clsm_gdn_conv4_prep(sycl::queue &q,
                                const bf16 *bnd_x,
                                int bnd_valid,
                                const float *x_blk,
                                const float *conv_w,
                                float *y_out,
                                int rows,
                                int channels) {
  if (rows <= 0 || channels <= 0 || (channels % kVec) != 0)
    throw std::invalid_argument("dspine2 clsm_gdn_conv4_prep: invalid shape");
  const size_t lsz = static_cast<size_t>(channels / kVec);
  Ds2GdnConv4PrepK k{bnd_x, bnd_valid, x_blk, conv_w, y_out, rows, channels};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * lsz, lsz), k);
}

sycl::event clsm_gdn_state_wy7_norm(sycl::queue &q,
                                    const float *S_readonly,
                                    const float *q_blk,
                                    const float *k_blk,
                                    const float *v_blk,
                                    const float *g_blk,
                                    const float *beta_blk,
                                    const float *norm_w,
                                    const float *z_blk,
                                    float *out,
                                    int rows,
                                    int num_v_heads,
                                    int num_k_heads,
                                    int head_dim,
                                    float eps) {
  if (rows < 1 || rows > 7 || head_dim != 128 || num_v_heads <= 0 || num_k_heads <= 0 || (num_v_heads % num_k_heads) != 0)
    throw std::invalid_argument("dspine2 clsm_gdn_state_wy7_norm: requires rows in 1..7, head_dim == 128, valid GQA heads");
  const bool st_uc = !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
  const size_t lsz = static_cast<size_t>(head_dim);
  const size_t gsz = static_cast<size_t>(num_v_heads) * lsz;
  if (st_uc) {
    Ds2GdnStateWy7NormK<true> k{S_readonly, q_blk, k_blk, v_blk, g_blk, beta_blk, norm_w, z_blk, out,
                                rows, num_v_heads, num_k_heads, head_dim, eps};
    return q.parallel_for(sycl::nd_range<1>(gsz, lsz), k);
  }
  Ds2GdnStateWy7NormK<false> k{S_readonly, q_blk, k_blk, v_blk, g_blk, beta_blk, norm_w, z_blk, out,
                               rows, num_v_heads, num_k_heads, head_dim, eps};
  return q.parallel_for(sycl::nd_range<1>(gsz, lsz), k);
}

sycl::event clsm_gdn_gate_add(sycl::queue &q,
                              float *h_inout,
                              const float *clsm_out,
                              const float *gate_alpha,
                              int rows,
                              int hidden) {
  if (rows <= 0 || hidden <= 0 || (hidden % kVec) != 0)
    throw std::invalid_argument("dspine2 clsm_gdn_gate_add: invalid shape");
  const size_t lsz = static_cast<size_t>(hidden / kVec);
  Ds2ClsmGateAddK k{h_inout, clsm_out, gate_alpha, rows, hidden};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * lsz, lsz), k);
}

sycl::event gdn_replay_commit_only(sycl::queue &q,
                                   float *S_inout,
                                   const float *k_log,
                                   const float *v_log,
                                   const float *g_log,
                                   const float *beta_log,
                                   int accept_rows,
                                   int num_v_heads,
                                   int num_k_heads,
                                   int head_dim) {
  if (accept_rows < 0 || accept_rows > 16 || head_dim <= 0 || (head_dim % kVec) != 0 || num_v_heads <= 0 || num_k_heads <= 0 || (num_v_heads % num_k_heads) != 0)
    throw std::invalid_argument("dspine2 gdn_replay_commit_only: invalid shape");
  const size_t lsz = static_cast<size_t>(head_dim);
  const size_t gsz = static_cast<size_t>(num_v_heads) * lsz;
  Ds2GdnReplayCommitOnlyK k{S_inout, k_log, v_log, g_log, beta_log, accept_rows, num_v_heads, num_k_heads, head_dim};
  return q.parallel_for(sycl::nd_range<1>(gsz, lsz), k);
}

}  // namespace xenithium::kernels::dspine2
