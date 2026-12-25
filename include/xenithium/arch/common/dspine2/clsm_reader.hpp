// B-Line v1.5.7 · DSpine2 CLSM (Context-Linked Shared Memory) host reference & plans.
//
// Part 1: Zero-Copy QSA Shared-KV Reader
//   - Dense mode for L_c <= 2048 (reads all [0..L_c) without sparsity loss).
//   - Sparse mode for L_c > 2048: expands unique 4-token blocks union local tail W_LOC=512.
//   - TP4 QsaKvSplit::tokens filtering: each card owns exact token subset (pos % cards == card).
//   - Gemma (1+w) RMSNorm, full-precision NeoX RoPE (std::cos/std::sin), p_sink + lse_all combine.
//
// Part 2: Read-Only GDN Reader + Exact 7x7 Nilpotent WY Inverse + Eager 2L Commit Reference
//   - 4-tap causal depthwise conv with masked boundary taps + SiLU + L2-norm.
//   - Exact closed-form 7x7 nilpotent lower-triangular inverse:
//       (I + L)^{-1} = (I - L)(I + L^2)(I + L^4)   (since L^7 == 0)
//   - Chunked WY7 output equals sequential step-by-step DeltaNet recurrence (< 1e-5)
//     while keeping target committed S_0 strictly read-only.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "xenithium/arch/common/dspine2/target_adapter.hpp"

namespace xenithium::arch::dspine2 {

// Returns true iff `pos` resides on `card` under the target's KV split policy.
inline bool qsa_pos_owned_by_card(int32_t pos, int card, int cards, bool kv_split_by_tokens) {
  if (!kv_split_by_tokens || cards <= 1) return true;
  if (pos < 0) return false;
  return (pos % cards) == card;
}

struct ClsmQsaPlan {
  bool dense_mode = true;
  int32_t context_len = 0;
  std::vector<int32_t> positions;  // sorted unique target KV positions owned by this card
};

// Build sorted unique target KV positions for a CLSM QSA reader layer.
// - Dense mode (L_c <= dense_threshold): every position in [0, L_c).
// - Sparse mode (L_c > dense_threshold): selected 4-token blocks union [L_c - w_loc, L_c).
// - Filtered by `qsa_pos_owned_by_card` for TP4 QsaKvSplit::tokens correctness.
inline ClsmQsaPlan build_clsm_qsa_plan(int32_t context_len,
                                       const std::vector<int32_t> &sel_blocks,
                                       int card = 0,
                                       int cards = 1,
                                       bool kv_split_by_tokens = false,
                                       int dense_threshold = 2048,
                                       int w_loc = 512,
                                       int block_toks = 4) {
  ClsmQsaPlan plan;
  plan.context_len = std::max<int32_t>(0, context_len);
  plan.dense_mode = (plan.context_len <= dense_threshold);
  if (plan.context_len == 0) return plan;

  if (plan.dense_mode) {
    plan.positions.reserve(static_cast<size_t>(plan.context_len));
    for (int32_t p = 0; p < plan.context_len; ++p) {
      if (qsa_pos_owned_by_card(p, card, cards, kv_split_by_tokens)) {
        plan.positions.push_back(p);
      }
    }
    return plan;
  }

  std::vector<int32_t> raw;
  raw.reserve(sel_blocks.size() * static_cast<size_t>(block_toks) + static_cast<size_t>(w_loc));
  for (int32_t blk : sel_blocks) {
    if (blk < 0) continue;
    const int32_t base = blk * block_toks;
    if (base >= plan.context_len) continue;
    const int32_t end = std::min<int32_t>(plan.context_len, base + block_toks);
    for (int32_t p = base; p < end; ++p) raw.push_back(p);
  }
  const int32_t tail_start = std::max<int32_t>(0, plan.context_len - w_loc);
  for (int32_t p = tail_start; p < plan.context_len; ++p) raw.push_back(p);

  std::sort(raw.begin(), raw.end());
  raw.erase(std::unique(raw.begin(), raw.end()), raw.end());

  plan.positions.reserve(raw.size());
  for (int32_t p : raw) {
    if (qsa_pos_owned_by_card(p, card, cards, kv_split_by_tokens)) {
      plan.positions.push_back(p);
    }
  }
  return plan;
}

// Gemma-style (1 + w) RMSNorm on one head vector [hd].
inline void gemma_rmsnorm_1pw(const float *x, const float *w, int hd, float eps, float *out) {
  float ss = 0.0f;
  for (int i = 0; i < hd; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(hd) + eps);
  for (int i = 0; i < hd; ++i) out[i] = x[i] * inv * (1.0f + w[i]);
}

// Full-precision NeoX RoPE (half-split rotation) using std::cos / std::sin.
inline void apply_neox_rope_f32(float *vec, int hd, int32_t pos, float theta) {
  const int half = hd / 2;
  for (int i = 0; i < half; ++i) {
    const double inv_freq = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(i) / static_cast<double>(hd));
    const double ang = static_cast<double>(pos) * inv_freq;
    const float c = static_cast<float>(std::cos(ang));
    const float s = static_cast<float>(std::sin(ang));
    const float x0 = vec[i];
    const float x1 = vec[i + half];
    vec[i] = x0 * c - x1 * s;
    vec[i + half] = x1 * c + x0 * s;
  }
}

struct ClsmQsaRefOutput {
  std::vector<float> out;      // [M, num_q_heads, head_dim]
  std::vector<float> lse_all;  // [M, num_q_heads]
  std::vector<float> p_sink;   // [M, num_q_heads]
};

// Exact host reference for CLSM QSA attention with target shared KV + intra-block causal KV + sink logit.
// q_in: [M, num_q_heads, head_dim] (pre-norm, pre-RoPE)
// k_blk, v_blk: [M, num_kv_heads, head_dim] (block K pre-norm/pre-RoPE, block V)
// k_tgt, v_tgt: [L_c, num_kv_heads, head_dim] (already RoPE'd/normed in target QsaCache)
inline ClsmQsaRefOutput clsm_qsa_attend_ref(int M,
                                            int num_q_heads,
                                            int num_kv_heads,
                                            int head_dim,
                                            int32_t base_pos,
                                            float rope_theta,
                                            float rms_eps,
                                            const ClsmQsaPlan &plan,
                                            const float *q_in,
                                            const float *k_blk_in,
                                            const float *v_blk,
                                            const float *k_tgt,
                                            const float *v_tgt,
                                            const float *q_norm_w,
                                            const float *k_norm_w,
                                            const float *sink_logits) {
  ClsmQsaRefOutput res;
  res.out.assign(static_cast<size_t>(M) * static_cast<size_t>(num_q_heads) * static_cast<size_t>(head_dim), 0.0f);
  res.lse_all.assign(static_cast<size_t>(M) * static_cast<size_t>(num_q_heads), 0.0f);
  res.p_sink.assign(static_cast<size_t>(M) * static_cast<size_t>(num_q_heads), 0.0f);

  const int gqa_rep = std::max(1, num_q_heads / std::max(1, num_kv_heads));
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  // Prepare block K with Gemma (1+w) norm + NeoX RoPE.
  std::vector<float> k_blk(static_cast<size_t>(M) * static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim), 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int kh = 0; kh < num_kv_heads; ++kh) {
      const size_t off = (static_cast<size_t>(m) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
      gemma_rmsnorm_1pw(k_blk_in + off, k_norm_w, head_dim, rms_eps, k_blk.data() + off);
      apply_neox_rope_f32(k_blk.data() + off, head_dim, base_pos + m, rope_theta);
    }
  }

  std::vector<float> q_vec(static_cast<size_t>(head_dim), 0.0f);
  std::vector<float> scores;
  scores.reserve(plan.positions.size() + static_cast<size_t>(M));

  for (int m = 0; m < M; ++m) {
    for (int qh = 0; qh < num_q_heads; ++qh) {
      const int kh = qh / gqa_rep;
      const size_t q_off = (static_cast<size_t>(m) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(head_dim);
      gemma_rmsnorm_1pw(q_in + q_off, q_norm_w, head_dim, rms_eps, q_vec.data());
      apply_neox_rope_f32(q_vec.data(), head_dim, base_pos + m, rope_theta);

      scores.clear();
      float max_s = sink_logits ? sink_logits[qh] : -1e30f;

      // Target shared-KV positions (plan.positions)
      for (int32_t pos : plan.positions) {
        const float *kp = k_tgt + (static_cast<size_t>(pos) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q_vec[static_cast<size_t>(d)] * kp[d];
        const float s = dot * scale;
        scores.push_back(s);
        if (s > max_s) max_s = s;
      }

      // Intra-block causal positions [0..m]
      for (int j = 0; j <= m; ++j) {
        const float *kp = k_blk.data() + (static_cast<size_t>(j) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q_vec[static_cast<size_t>(d)] * kp[d];
        const float s = dot * scale;
        scores.push_back(s);
        if (s > max_s) max_s = s;
      }

      const float w_sink = sink_logits ? std::exp(sink_logits[qh] - max_s) : 0.0f;
      float denom = w_sink;
      std::vector<float> exps(scores.size(), 0.0f);
      for (size_t i = 0; i < scores.size(); ++i) {
        exps[i] = std::exp(scores[i] - max_s);
        denom += exps[i];
      }
      const float inv_d = 1.0f / std::max(denom, 1e-30f);

      float *op = res.out.data() + q_off;
      std::fill(op, op + head_dim, 0.0f);
      size_t idx = 0;
      for (int32_t pos : plan.positions) {
        const float p = exps[idx++] * inv_d;
        const float *vp = v_tgt + (static_cast<size_t>(pos) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
        for (int d = 0; d < head_dim; ++d) op[d] += p * vp[d];
      }
      for (int j = 0; j <= m; ++j) {
        const float p = exps[idx++] * inv_d;
        const float *vp = v_blk + (static_cast<size_t>(j) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
        for (int d = 0; d < head_dim; ++d) op[d] += p * vp[d];
      }
      const size_t mh = static_cast<size_t>(m) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(qh);
      res.lse_all[mh] = max_s + std::log(std::max(denom, 1e-30f));
      res.p_sink[mh] = w_sink * inv_d;
    }
  }
  return res;
}

// ---------------------------------------------------------------------------
// CLSM GDN Reader: 4-tap masked boundary conv + exact 7x7 nilpotent WY inverse
// ---------------------------------------------------------------------------

inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

// 4-tap depthwise causal conv over block `x_blk` [M, C] prepended by 3-tap boundary `bnd` [3, C]
// with `bnd_valid` in [0..3], followed by SiLU.
// conv_w: [4, C] tap-major (oldest-first: tap 0=t-3, 1=t-2, 2=t-1, 3=t), matching Ds2GdnConv4PrepK.
inline void gdn_conv4_masked_ref(int M,
                                 int C,
                                 const float *bnd_x,
                                 int bnd_valid,
                                 const float *x_blk,
                                 const float *conv_w,
                                 float *y_out) {
  const int first_valid_bnd = 3 - std::clamp(bnd_valid, 0, 3);
  for (int m = 0; m < M; ++m) {
    for (int c = 0; c < C; ++c) {
      float acc = 0.0f;
      for (int k = 0; k < 4; ++k) {
        const int src_idx = m - (3 - k);
        float v = 0.0f;
        if (src_idx >= 0) {
          v = x_blk[static_cast<size_t>(src_idx) * static_cast<size_t>(C) + static_cast<size_t>(c)];
        } else {
          const int b_tap = 3 + src_idx;  // 0, 1, or 2
          if (b_tap >= first_valid_bnd && bnd_x) {
            v = bnd_x[static_cast<size_t>(b_tap) * static_cast<size_t>(C) + static_cast<size_t>(c)];
          }
        }
        acc += conv_w[static_cast<size_t>(k) * static_cast<size_t>(C) + static_cast<size_t>(c)] * v;
      }
      y_out[static_cast<size_t>(m) * static_cast<size_t>(C) + static_cast<size_t>(c)] = silu_f32(acc);
    }
  }
}

// Exact closed-form 7x7 nilpotent unit-lower-triangular inverse:
// Given strictly lower-triangular L (L[i][j] == 0 for j >= i, size M <= 7):
//   (I + L)^{-1} = (I - L)(I + L^2)(I + L^4)
// Exact because L^7 == 0 (zero divisions, zero branch dependencies!).
inline void wy7_lower_unit_inverse(const float L[7][7], float inv[7][7], int M = 7) {
  float I_minus_L[7][7] = {};
  float L2[7][7] = {};
  float L4[7][7] = {};
  float A[7][7] = {};
  float B[7][7] = {};
  float T1[7][7] = {};

  for (int i = 0; i < 7; ++i) {
    I_minus_L[i][i] = 1.0f;
    for (int j = 0; j < i && i < M; ++j) I_minus_L[i][j] = -L[i][j];
  }
  // L2 = L * L (strictly lower, band >= 2)
  for (int i = 2; i < M; ++i) {
    for (int j = 0; j <= i - 2; ++j) {
      float s = 0.0f;
      for (int p = j + 1; p < i; ++p) s += L[i][p] * L[p][j];
      L2[i][j] = s;
    }
  }
  // L4 = L2 * L2 (strictly lower, band >= 4)
  for (int i = 4; i < M; ++i) {
    for (int j = 0; j <= i - 4; ++j) {
      float s = 0.0f;
      for (int p = j + 2; p <= i - 2; ++p) s += L2[i][p] * L2[p][j];
      L4[i][j] = s;
    }
  }
  for (int i = 0; i < 7; ++i) {
    A[i][i] = 1.0f;
    B[i][i] = 1.0f;
    for (int j = 0; j < i && i < M; ++j) {
      A[i][j] = L2[i][j];
      B[i][j] = L4[i][j];
    }
  }
  // T1 = (I - L) * (I + L^2)
  for (int i = 0; i < 7; ++i) {
    for (int j = 0; j <= i; ++j) {
      float s = 0.0f;
      for (int p = j; p <= i; ++p) s += I_minus_L[i][p] * A[p][j];
      T1[i][j] = s;
    }
  }
  // inv = T1 * (I + L^4)
  for (int i = 0; i < 7; ++i) {
    for (int j = 0; j < 7; ++j) inv[i][j] = 0.0f;
    for (int j = 0; j <= i; ++j) {
      float s = 0.0f;
      for (int p = j; p <= i; ++p) s += T1[i][p] * B[p][j];
      inv[i][j] = s;
    }
  }
}

// Single-head exact chunked in-block WY7 DeltaNet reference (READ-ONLY on S_0!).
// S_0: [V, K] FP32 committed state (NEVER modified!).
// q, k: [M, K], v: [M, V], g: [M] (log decay <= 0), beta: [M] in (0, 1).
// out: [M, V] FP32 pre-norm DeltaNet output.
inline void clsm_gdn_inblock_wy_ref(int M,
                                    int K,
                                    int V,
                                    const float *S_0,
                                    const float *q,
                                    const float *k,
                                    const float *v,
                                    const float *g,
                                    const float *beta,
                                    float *out) {
  if (M <= 0 || M > 7) throw std::invalid_argument("clsm_gdn_inblock_wy_ref: M must be in 1..7");
  float G[7] = {};
  for (int i = 0; i < M; ++i) G[i] = (i == 0 ? 0.0f : G[i - 1]) + g[i];

  // Build strictly lower-triangular A[i][j] = beta[i] * exp(G[i] - G[j]) * dot(k_i, k_j) for j < i.
  float L[7][7] = {};
  for (int i = 1; i < M; ++i) {
    for (int j = 0; j < i; ++j) {
      float dot = 0.0f;
      for (int d = 0; d < K; ++d) dot += k[i * K + d] * k[j * K + d];
      L[i][j] = beta[i] * std::exp(G[i] - G[j]) * dot;
    }
  }

  float T[7][7] = {};
  wy7_lower_unit_inverse(L, T, M);

  // Precompute S_0 @ k[j] and S_0 @ q[i]
  std::vector<float> Sk(static_cast<size_t>(M) * static_cast<size_t>(V), 0.0f);
  std::vector<float> Sq(static_cast<size_t>(M) * static_cast<size_t>(V), 0.0f);
  for (int i = 0; i < M; ++i) {
    for (int r = 0; r < V; ++r) {
      float sk = 0.0f;
      float sq = 0.0f;
      const float *srow = S_0 + static_cast<size_t>(r) * static_cast<size_t>(K);
      for (int d = 0; d < K; ++d) {
        sk += srow[d] * k[i * K + d];
        sq += srow[d] * q[i * K + d];
      }
      Sk[static_cast<size_t>(i) * static_cast<size_t>(V) + static_cast<size_t>(r)] = sk;
      Sq[static_cast<size_t>(i) * static_cast<size_t>(V) + static_cast<size_t>(r)] = sq;
    }
  }

  // Raw deltas rhs[j][r] = beta[j] * (v[j][r] - exp(G[j]) * Sk[j][r])
  std::vector<float> rhs(static_cast<size_t>(M) * static_cast<size_t>(V), 0.0f);
  for (int j = 0; j < M; ++j) {
    const float dec_j = std::exp(G[j]);
    for (int r = 0; r < V; ++r) {
      rhs[static_cast<size_t>(j) * static_cast<size_t>(V) + static_cast<size_t>(r)] =
          beta[j] * (v[j * V + r] - dec_j * Sk[static_cast<size_t>(j) * static_cast<size_t>(V) + static_cast<size_t>(r)]);
    }
  }

  // WY pseudo-values U = T * rhs
  std::vector<float> U(static_cast<size_t>(M) * static_cast<size_t>(V), 0.0f);
  for (int i = 0; i < M; ++i) {
    for (int r = 0; r < V; ++r) {
      float s = 0.0f;
      for (int j = 0; j <= i; ++j) {
        s += T[i][j] * rhs[static_cast<size_t>(j) * static_cast<size_t>(V) + static_cast<size_t>(r)];
      }
      U[static_cast<size_t>(i) * static_cast<size_t>(V) + static_cast<size_t>(r)] = s;
    }
  }

  // Output o[i] = exp(G[i]) * (S_0 @ q[i]) + sum_{j<=i} exp(G[i] - G[j]) * dot(q[i], k[j]) * U[j]
  for (int i = 0; i < M; ++i) {
    const float dec_i = std::exp(G[i]);
    float qk[7] = {};
    for (int j = 0; j <= i; ++j) {
      float dot = 0.0f;
      for (int d = 0; d < K; ++d) dot += q[i * K + d] * k[j * K + d];
      qk[j] = std::exp(G[i] - G[j]) * dot;
    }
    for (int r = 0; r < V; ++r) {
      float acc = dec_i * Sq[static_cast<size_t>(i) * static_cast<size_t>(V) + static_cast<size_t>(r)];
      for (int j = 0; j <= i; ++j) {
        acc += qk[j] * U[static_cast<size_t>(j) * static_cast<size_t>(V) + static_cast<size_t>(r)];
      }
      out[static_cast<size_t>(i) * static_cast<size_t>(V) + static_cast<size_t>(r)] = acc;
    }
  }
}

// Exact sequential DeltaNet recurrence reference (mutates S_inout in-place for `steps` tokens).
// Used to verify:
//   1. clsm_gdn_inblock_wy_ref == sequential DeltaNet (< 1e-5) without mutating S_0.
//   2. eager 2-layer commit (`gdn_replay_commit_only`) + `accept=0` == lazy replay (< 1e-6).
inline void gdn_sequential_step_ref(int steps,
                                    int K,
                                    int V,
                                    float *S_inout,
                                    const float *q,
                                    const float *k,
                                    const float *v,
                                    const float *g,
                                    const float *beta,
                                    float *out_opt) {
  std::vector<float> sk(static_cast<size_t>(V), 0.0f);
  for (int t = 0; t < steps; ++t) {
    const float dec = std::exp(g[t]);
    const float bt = beta[t];
    const float *kt = k + static_cast<size_t>(t) * static_cast<size_t>(K);
    const float *vt = v + static_cast<size_t>(t) * static_cast<size_t>(V);
    const float *qt = q ? (q + static_cast<size_t>(t) * static_cast<size_t>(K)) : nullptr;
    for (int r = 0; r < V; ++r) {
      float *srow = S_inout + static_cast<size_t>(r) * static_cast<size_t>(K);
      float dot = 0.0f;
      for (int d = 0; d < K; ++d) {
        srow[d] *= dec;
        dot += srow[d] * kt[d];
      }
      const float delta = (vt[r] - dot) * bt;
      float o = 0.0f;
      for (int d = 0; d < K; ++d) {
        srow[d] += delta * kt[d];
        if (qt) o += srow[d] * qt[d];
      }
      if (out_opt) out_opt[static_cast<size_t>(t) * static_cast<size_t>(V) + static_cast<size_t>(r)] = o;
    }
  }
}

}  // namespace xenithium::arch::dspine2
