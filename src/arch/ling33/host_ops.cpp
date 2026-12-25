#include "xenithium/arch/ling33/host_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>

namespace xenithium::arch::ling33 {

namespace {

std::array<float, 256> build_e4m3fn_lut() noexcept {
  std::array<float, 256> lut{};
  for (int i = 0; i < 256; ++i) {
    const int sign = (i >> 7) & 1;
    const int exp = (i >> 3) & 0xF;
    const int mant = i & 0x7;
    if (exp == 15 && mant == 7) {
      lut[static_cast<size_t>(i)] = std::numeric_limits<float>::quiet_NaN();
      continue;
    }
    float val = 0.0f;
    if (exp == 0) {
      val = std::ldexp(static_cast<float>(mant), -9);  // 2^-6 * (mant / 8)
    } else {
      val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
    }
    lut[static_cast<size_t>(i)] = sign ? -val : val;
  }
  return lut;
}

const std::array<float, 256> &e4m3fn_lut() noexcept {
  static const std::array<float, 256> kLut = build_e4m3fn_lut();
  return kLut;
}

inline float sigmoid_f32(float x) noexcept {
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

inline float silu_f32(float x) noexcept { return x * sigmoid_f32(x); }

int resolve_threads(int n_threads, int work_items) {
  int t = n_threads > 0 ? n_threads : static_cast<int>(std::thread::hardware_concurrency());
  if (t <= 0) t = 1;
  t = std::min(t, 16);
  t = std::min(t, std::max(1, work_items));
  return t;
}

template <typename Fn>
void parallel_for_rows(int total_rows, int n_threads, Fn &&fn) {
  const int t = resolve_threads(n_threads, total_rows);
  if (t <= 1 || total_rows <= 64) {
    fn(0, total_rows);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(t));
  for (int tid = 0; tid < t; ++tid) {
    const int r0 = static_cast<int>((static_cast<int64_t>(tid) * total_rows) / t);
    const int r1 = static_cast<int>((static_cast<int64_t>(tid + 1) * total_rows) / t);
    if (r0 < r1) {
      workers.emplace_back([&, r0, r1]() { fn(r0, r1); });
    }
  }
  for (auto &w : workers) w.join();
}

void read_bytes_exact(const std::string &path, uint64_t offset, uint64_t nbytes, void *dst) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("ling33: cannot open shard " + path);
  f.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  f.read(static_cast<char *>(dst), static_cast<std::streamsize>(nbytes));
  if (!f || static_cast<uint64_t>(f.gcount()) != nbytes) {
    throw std::runtime_error("ling33: short read on shard " + path);
  }
}

void causal_depthwise_conv1d_silu(const float *in_td, const float *cw_dk, float *out_td,
                                  int seq_len, int dim, int conv_k) {
  for (int t = 0; t < seq_len; ++t) {
    float *o = out_td + static_cast<size_t>(t) * static_cast<size_t>(dim);
    for (int d = 0; d < dim; ++d) {
      const float *w = cw_dk + static_cast<size_t>(d) * static_cast<size_t>(conv_k);
      float acc = 0.0f;
      for (int k = 0; k < conv_k; ++k) {
        const int src_t = t - (conv_k - 1 - k);
        if (src_t >= 0) {
          acc += in_td[static_cast<size_t>(src_t) * static_cast<size_t>(dim) + static_cast<size_t>(d)] * w[k];
        }
      }
      o[d] = silu_f32(acc);
    }
  }
}

}  // namespace

float fp8_e4m3_to_f32(uint8_t bits) noexcept { return e4m3fn_lut()[bits]; }

float bf16_to_f32(uint16_t bits) noexcept {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void dequant_fp8_block128(const uint8_t *raw_fp8, const float *scale_inv, int rows, int cols,
                          int scale_rows, int scale_cols, float *out_f32) {
  if (rows <= 0 || cols <= 0) throw std::runtime_error("ling33: dequant_fp8_block128 non-positive dims");
  const int exp_sr = (rows + 127) / 128;
  const int exp_sc = (cols + 127) / 128;
  if (scale_rows != exp_sr || scale_cols != exp_sc) {
    throw std::runtime_error("ling33: FP8 scale_inv shape mismatch");
  }
  const auto &lut = e4m3fn_lut();
  parallel_for_rows(rows, 0, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float *srow = scale_inv + static_cast<size_t>(r / 128) * static_cast<size_t>(scale_cols);
      const uint8_t *src = raw_fp8 + static_cast<size_t>(r) * static_cast<size_t>(cols);
      float *dst = out_f32 + static_cast<size_t>(r) * static_cast<size_t>(cols);
      for (int cb = 0; cb < scale_cols; ++cb) {
        const float sc = srow[cb];
        const int c0 = cb * 128;
        const int c1 = std::min(c0 + 128, cols);
        for (int c = c0; c < c1; ++c) {
          dst[c] = lut[src[c]] * sc;
        }
      }
    }
  });
}

void rms_norm(const float *x, const float *w, float *out, int n_rows, int dim, float eps) {
  for (int r = 0; r < n_rows; ++r) {
    const float *xr = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
    float *yr = out + static_cast<size_t>(r) * static_cast<size_t>(dim);
    double sum_sq = 0.0;
    for (int c = 0; c < dim; ++c) sum_sq += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
    const float inv = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps)));
    for (int c = 0; c < dim; ++c) yr[c] = xr[c] * inv * w[c];
  }
}

void swiglu_clamped(const float *gate, const float *up, float *out, int n, float limit) {
  for (int i = 0; i < n; ++i) {
    float g = silu_f32(gate[i]);
    float u = up[i];
    if (limit > 0.0f) {
      if (g > limit) g = limit;
      if (u > limit) u = limit;
      if (u < -limit) u = -limit;
    }
    out[i] = g * u;
  }
}

void linear_f32(const float *x, const float *w, float *out, int M, int N, int K, int n_threads) {
  parallel_for_rows(N, n_threads, [&](int n0, int n1) {
    for (int n = n0; n < n1; ++n) {
      const float *wn = w + static_cast<size_t>(n) * static_cast<size_t>(K);
      for (int m = 0; m < M; ++m) {
        const float *xm = x + static_cast<size_t>(m) * static_cast<size_t>(K);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int k = 0;
        for (; k + 3 < K; k += 4) {
          s0 += xm[k] * wn[k];
          s1 += xm[k + 1] * wn[k + 1];
          s2 += xm[k + 2] * wn[k + 2];
          s3 += xm[k + 3] * wn[k + 3];
        }
        float acc = (s0 + s1) + (s2 + s3);
        for (; k < K; ++k) acc += xm[k] * wn[k];
        out[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
      }
    }
  });
}

void build_rope_cos_sin(int seq_len, int rotary_dim, double rope_theta,
                        std::vector<float> &cos_out, std::vector<float> &sin_out) {
  if (seq_len < 0 || rotary_dim <= 0 || (rotary_dim % 2) != 0) {
    throw std::runtime_error("ling33: build_rope_cos_sin requires seq_len >= 0 and positive even rotary_dim");
  }
  const int half = rotary_dim / 2;
  cos_out.resize(static_cast<size_t>(seq_len) * static_cast<size_t>(rotary_dim));
  sin_out.resize(static_cast<size_t>(seq_len) * static_cast<size_t>(rotary_dim));
  std::vector<double> inv_freq(static_cast<size_t>(half));
  for (int i = 0; i < half; ++i) {
    inv_freq[static_cast<size_t>(i)] = 1.0 / std::pow(rope_theta, static_cast<double>(2 * i) / static_cast<double>(rotary_dim));
  }
  for (int t = 0; t < seq_len; ++t) {
    float *ct = cos_out.data() + static_cast<size_t>(t) * static_cast<size_t>(rotary_dim);
    float *st = sin_out.data() + static_cast<size_t>(t) * static_cast<size_t>(rotary_dim);
    for (int i = 0; i < half; ++i) {
      const double ang = static_cast<double>(t) * inv_freq[static_cast<size_t>(i)];
      const float c = static_cast<float>(std::cos(ang));
      const float s = static_cast<float>(std::sin(ang));
      ct[i] = c;
      ct[i + half] = c;
      st[i] = s;
      st[i + half] = s;
    }
  }
}

void apply_rope_interleave(float *x_htd, int n_heads, int seq_len, int rotary_dim,
                           const float *cos_td, const float *sin_td) {
  if (rotary_dim <= 0 || (rotary_dim % 2) != 0) {
    throw std::runtime_error("ling33: apply_rope_interleave requires positive even rotary_dim");
  }
  const int half = rotary_dim / 2;
  for (int h = 0; h < n_heads; ++h) {
    for (int t = 0; t < seq_len; ++t) {
      float *v = x_htd + (static_cast<size_t>(h) * static_cast<size_t>(seq_len) + static_cast<size_t>(t)) *
                             static_cast<size_t>(rotary_dim);
      const float *ct = cos_td + static_cast<size_t>(t) * static_cast<size_t>(rotary_dim);
      const float *st = sin_td + static_cast<size_t>(t) * static_cast<size_t>(rotary_dim);
      for (int p = 0; p < half; ++p) {
        const float xe = v[2 * p];
        const float xo = v[2 * p + 1];
        const float c = ct[p];
        const float s = st[p];
        v[2 * p] = xe * c - xo * s;
        v[2 * p + 1] = xo * c + xe * s;
      }
    }
  }
}

RouteResult route_noaux_tc(const float *x_nh, const float *gate_w_eh, const float *expert_bias_e,
                           int n_tokens, int hidden, int n_experts, int n_group,
                           int topk_group, int topk, float scaling, bool norm_topk_prob) {
  if (n_tokens < 0 || hidden <= 0 || n_group <= 0 || n_experts <= 0 || n_experts % n_group != 0) {
    throw std::runtime_error("ling33: invalid n_group / n_experts");
  }
  const int per_group = n_experts / n_group;
  const int active_groups = std::min(topk_group, n_group);
  if (topk <= 0 || topk_group <= 0 || topk > active_groups * per_group) {
    throw std::runtime_error("ling33: route_noaux_tc topk exceeds selected group capacity");
  }
  std::vector<float> logits(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_experts));
  linear_f32(x_nh, gate_w_eh, logits.data(), n_tokens, n_experts, hidden, 0);

  RouteResult res;
  res.topk_idx.resize(static_cast<size_t>(n_tokens) * static_cast<size_t>(topk));
  res.topk_w.resize(static_cast<size_t>(n_tokens) * static_cast<size_t>(topk));

  std::vector<float> scores(static_cast<size_t>(n_experts));
  std::vector<float> biased(static_cast<size_t>(n_experts));
  std::vector<std::pair<float, int>> g_scores(static_cast<size_t>(n_group));
  std::vector<uint8_t> g_keep(static_cast<size_t>(n_group));
  std::vector<std::pair<float, int>> cand;
  cand.reserve(static_cast<size_t>(n_experts));

  for (int t = 0; t < n_tokens; ++t) {
    const float *lt = logits.data() + static_cast<size_t>(t) * static_cast<size_t>(n_experts);
    for (int e = 0; e < n_experts; ++e) {
      const float s = sigmoid_f32(lt[e]);
      scores[static_cast<size_t>(e)] = s;
      biased[static_cast<size_t>(e)] = s + expert_bias_e[e];
    }
    for (int g = 0; g < n_group; ++g) {
      float m1 = -std::numeric_limits<float>::infinity();
      float m2 = -std::numeric_limits<float>::infinity();
      for (int i = 0; i < per_group; ++i) {
        const float v = biased[static_cast<size_t>(g * per_group + i)];
        if (v > m1) {
          m2 = m1;
          m1 = v;
        } else if (v > m2) {
          m2 = v;
        }
      }
      g_scores[static_cast<size_t>(g)] = {m1 + m2, g};
    }
    std::stable_sort(g_scores.begin(), g_scores.end(), [](const auto &a, const auto &b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    });
    std::fill(g_keep.begin(), g_keep.end(), 0);
    for (int i = 0; i < std::min(topk_group, n_group); ++i) {
      g_keep[static_cast<size_t>(g_scores[static_cast<size_t>(i)].second)] = 1;
    }

    cand.clear();
    for (int e = 0; e < n_experts; ++e) {
      if (g_keep[static_cast<size_t>(e / per_group)]) {
        cand.push_back({biased[static_cast<size_t>(e)], e});
      }
    }
    std::stable_sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    });

    double wsum = 0.0;
    for (int k = 0; k < topk; ++k) {
      const int eid = cand[static_cast<size_t>(k)].second;
      res.topk_idx[static_cast<size_t>(t) * static_cast<size_t>(topk) + static_cast<size_t>(k)] = eid;
      wsum += static_cast<double>(scores[static_cast<size_t>(eid)]);
    }
    const double denom = (norm_topk_prob && topk > 1) ? (wsum + 1e-20) : 1.0;
    for (int k = 0; k < topk; ++k) {
      const int eid = res.topk_idx[static_cast<size_t>(t) * static_cast<size_t>(topk) + static_cast<size_t>(k)];
      res.topk_w[static_cast<size_t>(t) * static_cast<size_t>(topk) + static_cast<size_t>(k)] =
          static_cast<float>((static_cast<double>(scores[static_cast<size_t>(eid)]) / denom) * static_cast<double>(scaling));
    }
  }
  return res;
}

void kda_attention_forward(const float *x_th, int seq_len, int hidden, int num_heads, int head_dim,
                           int conv_k, float lower_bound, float eps, const KdaWeights &w,
                           float *out_th, int n_threads) {
  if (seq_len < 0 || hidden <= 0 || num_heads <= 0 || head_dim <= 0 || conv_k <= 0) {
    throw std::runtime_error("ling33: invalid KDA dimensions");
  }
  const int proj_dim = num_heads * head_dim;
  const size_t ph = static_cast<size_t>(proj_dim) * static_cast<size_t>(hidden);
  const size_t pc = static_cast<size_t>(proj_dim) * static_cast<size_t>(conv_k);
  const bool dt_per_head = (static_cast<int>(w.dt_bias.size()) == num_heads);
  if ((!dt_per_head && static_cast<int>(w.dt_bias.size()) != proj_dim) ||
      w.q_proj.size() != ph || w.k_proj.size() != ph || w.v_proj.size() != ph ||
      w.f_proj.size() != ph || w.g_proj.size() != ph || w.o_proj.size() != ph ||
      w.b_proj.size() != static_cast<size_t>(num_heads) * static_cast<size_t>(hidden) ||
      w.q_conv1d.size() != pc || w.k_conv1d.size() != pc || w.v_conv1d.size() != pc ||
      w.a_log.size() != static_cast<size_t>(num_heads) || w.o_norm.size() != static_cast<size_t>(head_dim)) {
    throw std::runtime_error("ling33: KdaWeights tensor size mismatch");
  }

  std::vector<float> q_raw(static_cast<size_t>(seq_len) * static_cast<size_t>(proj_dim));
  std::vector<float> k_raw(static_cast<size_t>(seq_len) * static_cast<size_t>(proj_dim));
  std::vector<float> v_raw(static_cast<size_t>(seq_len) * static_cast<size_t>(proj_dim));
  std::vector<float> f_raw(static_cast<size_t>(seq_len) * static_cast<size_t>(proj_dim));
  std::vector<float> g_raw(static_cast<size_t>(seq_len) * static_cast<size_t>(proj_dim));
  std::vector<float> b_raw(static_cast<size_t>(seq_len) * static_cast<size_t>(num_heads));

  linear_f32(x_th, w.q_proj.data(), q_raw.data(), seq_len, proj_dim, hidden, n_threads);
  linear_f32(x_th, w.k_proj.data(), k_raw.data(), seq_len, proj_dim, hidden, n_threads);
  linear_f32(x_th, w.v_proj.data(), v_raw.data(), seq_len, proj_dim, hidden, n_threads);
  linear_f32(x_th, w.f_proj.data(), f_raw.data(), seq_len, proj_dim, hidden, n_threads);
  linear_f32(x_th, w.g_proj.data(), g_raw.data(), seq_len, proj_dim, hidden, n_threads);
  linear_f32(x_th, w.b_proj.data(), b_raw.data(), seq_len, num_heads, hidden, n_threads);

  std::vector<float> q_c(q_raw.size()), k_c(k_raw.size()), v_c(v_raw.size());
  causal_depthwise_conv1d_silu(q_raw.data(), w.q_conv1d.data(), q_c.data(), seq_len, proj_dim, conv_k);
  causal_depthwise_conv1d_silu(k_raw.data(), w.k_conv1d.data(), k_c.data(), seq_len, proj_dim, conv_k);
  causal_depthwise_conv1d_silu(v_raw.data(), w.v_conv1d.data(), v_c.data(), seq_len, proj_dim, conv_k);

  const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> o_gated(static_cast<size_t>(seq_len) * static_cast<size_t>(proj_dim));

  // Heads are completely independent: parallelize across heads cleanly!
  parallel_for_rows(num_heads, n_threads, [&](int h0, int h1) {
    std::vector<float> S(static_cast<size_t>(head_dim) * static_cast<size_t>(head_dim));
    std::vector<float> qn(static_cast<size_t>(head_dim));
    std::vector<float> kn(static_cast<size_t>(head_dim));
    std::vector<float> kv_mem(static_cast<size_t>(head_dim));
    std::vector<float> delta(static_cast<size_t>(head_dim));
    std::vector<float> o_t(static_cast<size_t>(head_dim));

    for (int h = h0; h < h1; ++h) {
      std::fill(S.begin(), S.end(), 0.0f);
      const float a_exp = std::exp(w.a_log[static_cast<size_t>(h)]);
      for (int t = 0; t < seq_len; ++t) {
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(proj_dim) + static_cast<size_t>(h * head_dim);
        const float *qt = q_c.data() + base;
        const float *kt = k_c.data() + base;
        const float *vt = v_c.data() + base;
        const float *ft = f_raw.data() + base;
        const float *gt = g_raw.data() + base;
        const float beta = sigmoid_f32(b_raw[static_cast<size_t>(t) * static_cast<size_t>(num_heads) + static_cast<size_t>(h)]);

        double q_ss = 0.0, k_ss = 0.0;
        for (int d = 0; d < head_dim; ++d) {
          q_ss += static_cast<double>(qt[d]) * static_cast<double>(qt[d]);
          k_ss += static_cast<double>(kt[d]) * static_cast<double>(kt[d]);
        }
        const float q_inv = static_cast<float>(1.0 / std::sqrt(q_ss + 1e-6)) * q_scale;
        const float k_inv = static_cast<float>(1.0 / std::sqrt(k_ss + 1e-6));
        for (int d = 0; d < head_dim; ++d) {
          qn[static_cast<size_t>(d)] = qt[d] * q_inv;
          kn[static_cast<size_t>(d)] = kt[d] * k_inv;
        }

        // Decay state along key axis: S[dk, dv] *= exp(lower_bound * sigmoid(exp(A_log) * (f + dt_bias)))
        for (int dk = 0; dk < head_dim; ++dk) {
          const float dtb = dt_per_head ? w.dt_bias[static_cast<size_t>(h)]
                                        : w.dt_bias[static_cast<size_t>(h * head_dim + dk)];
          const float g_log = lower_bound * sigmoid_f32(a_exp * (ft[dk] + dtb));
          const float dec = std::exp(g_log);
          float *srow = S.data() + static_cast<size_t>(dk) * static_cast<size_t>(head_dim);
          for (int dv = 0; dv < head_dim; ++dv) srow[dv] *= dec;
        }

        // kv_mem[dv] = sum_dk kn[dk] * S[dk, dv]
        std::fill(kv_mem.begin(), kv_mem.end(), 0.0f);
        for (int dk = 0; dk < head_dim; ++dk) {
          const float kd = kn[static_cast<size_t>(dk)];
          const float *srow = S.data() + static_cast<size_t>(dk) * static_cast<size_t>(head_dim);
          for (int dv = 0; dv < head_dim; ++dv) kv_mem[static_cast<size_t>(dv)] += kd * srow[dv];
        }

        for (int dv = 0; dv < head_dim; ++dv) {
          delta[static_cast<size_t>(dv)] = (vt[dv] - kv_mem[static_cast<size_t>(dv)]) * beta;
        }

        // S[dk, dv] += kn[dk] * delta[dv]; o_t[dv] = sum_dk qn[dk] * S[dk, dv]
        std::fill(o_t.begin(), o_t.end(), 0.0f);
        for (int dk = 0; dk < head_dim; ++dk) {
          const float kd = kn[static_cast<size_t>(dk)];
          const float qd = qn[static_cast<size_t>(dk)];
          float *srow = S.data() + static_cast<size_t>(dk) * static_cast<size_t>(head_dim);
          for (int dv = 0; dv < head_dim; ++dv) {
            const float sv = srow[dv] + kd * delta[static_cast<size_t>(dv)];
            srow[dv] = sv;
            o_t[static_cast<size_t>(dv)] += qd * sv;
          }
        }

        // FusedRMSNormGated(head_dim, eps, activation='sigmoid', norm_before_gate=True)
        double oss = 0.0;
        for (int dv = 0; dv < head_dim; ++dv) oss += static_cast<double>(o_t[static_cast<size_t>(dv)]) * static_cast<double>(o_t[static_cast<size_t>(dv)]);
        const float o_inv = static_cast<float>(1.0 / std::sqrt(oss / static_cast<double>(head_dim) + static_cast<double>(eps)));
        float *dst = o_gated.data() + base;
        for (int dv = 0; dv < head_dim; ++dv) {
          dst[dv] = (o_t[static_cast<size_t>(dv)] * o_inv * w.o_norm[static_cast<size_t>(dv)]) * sigmoid_f32(gt[dv]);
        }
      }
    }
  });

  linear_f32(o_gated.data(), w.o_proj.data(), out_th, seq_len, hidden, proj_dim, n_threads);
}

void csa_mla_attention_forward(const float *x_th, int seq_len, int hidden, int num_heads,
                               int q_lora, int kv_lora, int qk_nope, int qk_rope, int v_head,
                               int index_topk, double rope_theta, float eps, const CsaWeights &w,
                               float *out_th, int n_threads) {
  if (seq_len < 0 || hidden <= 0 || num_heads <= 0 || q_lora <= 0 || kv_lora <= 0 ||
      qk_nope <= 0 || qk_rope <= 0 || (qk_rope % 2) != 0 || v_head <= 0) {
    throw std::runtime_error("ling33: invalid CSA MLA dimensions");
  }
  if (seq_len > index_topk) {
    throw std::runtime_error("ling33: CSA seq_len > index_topk requires sparse indexer path");
  }
  const int qk_head = qk_nope + qk_rope;
  if (w.q_a_proj.size() != static_cast<size_t>(q_lora) * static_cast<size_t>(hidden) ||
      w.q_a_layernorm.size() != static_cast<size_t>(q_lora) ||
      w.q_b_proj.size() != static_cast<size_t>(num_heads) * static_cast<size_t>(qk_head) * static_cast<size_t>(q_lora) ||
      w.kv_a_proj_with_mqa.size() != static_cast<size_t>(kv_lora + qk_rope) * static_cast<size_t>(hidden) ||
      w.kv_a_layernorm.size() != static_cast<size_t>(kv_lora) ||
      w.w_kc.size() != static_cast<size_t>(num_heads) * static_cast<size_t>(qk_nope) * static_cast<size_t>(kv_lora) ||
      w.w_vc.size() != static_cast<size_t>(num_heads) * static_cast<size_t>(kv_lora) * static_cast<size_t>(v_head) ||
      w.g_proj.size() != static_cast<size_t>(num_heads) * static_cast<size_t>(hidden) ||
      w.dense.size() != static_cast<size_t>(hidden) * static_cast<size_t>(num_heads) * static_cast<size_t>(v_head)) {
    throw std::runtime_error("ling33: CsaWeights tensor size mismatch");
  }

  std::vector<float> q_a(static_cast<size_t>(seq_len) * static_cast<size_t>(q_lora));
  linear_f32(x_th, w.q_a_proj.data(), q_a.data(), seq_len, q_lora, hidden, n_threads);
  rms_norm(q_a.data(), w.q_a_layernorm.data(), q_a.data(), seq_len, q_lora, eps);

  std::vector<float> q_b(static_cast<size_t>(seq_len) * static_cast<size_t>(num_heads * qk_head));
  linear_f32(q_a.data(), w.q_b_proj.data(), q_b.data(), seq_len, num_heads * qk_head, q_lora, n_threads);

  std::vector<float> comp_kv(static_cast<size_t>(seq_len) * static_cast<size_t>(kv_lora + qk_rope));
  linear_f32(x_th, w.kv_a_proj_with_mqa.data(), comp_kv.data(), seq_len, kv_lora + qk_rope, hidden, n_threads);

  std::vector<float> latent(static_cast<size_t>(seq_len) * static_cast<size_t>(kv_lora));
  std::vector<float> k_rot(static_cast<size_t>(seq_len) * static_cast<size_t>(qk_rope));
  for (int t = 0; t < seq_len; ++t) {
    const float *row = comp_kv.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_lora + qk_rope);
    std::memcpy(latent.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_lora), row, sizeof(float) * static_cast<size_t>(kv_lora));
    std::memcpy(k_rot.data() + static_cast<size_t>(t) * static_cast<size_t>(qk_rope), row + kv_lora, sizeof(float) * static_cast<size_t>(qk_rope));
  }
  rms_norm(latent.data(), w.kv_a_layernorm.data(), latent.data(), seq_len, kv_lora, eps);

  std::vector<float> q_pass(static_cast<size_t>(num_heads) * static_cast<size_t>(seq_len) * static_cast<size_t>(qk_nope));
  std::vector<float> q_rot(static_cast<size_t>(num_heads) * static_cast<size_t>(seq_len) * static_cast<size_t>(qk_rope));
  for (int t = 0; t < seq_len; ++t) {
    for (int h = 0; h < num_heads; ++h) {
      const float *src = q_b.data() + (static_cast<size_t>(t) * static_cast<size_t>(num_heads) + static_cast<size_t>(h)) *
                                          static_cast<size_t>(qk_head);
      std::memcpy(q_pass.data() + (static_cast<size_t>(h) * static_cast<size_t>(seq_len) + static_cast<size_t>(t)) *
                                      static_cast<size_t>(qk_nope),
                  src, sizeof(float) * static_cast<size_t>(qk_nope));
      std::memcpy(q_rot.data() + (static_cast<size_t>(h) * static_cast<size_t>(seq_len) + static_cast<size_t>(t)) *
                                     static_cast<size_t>(qk_rope),
                  src + qk_nope, sizeof(float) * static_cast<size_t>(qk_rope));
    }
  }

  std::vector<float> cos_td, sin_td;
  build_rope_cos_sin(seq_len, qk_rope, rope_theta, cos_td, sin_td);
  apply_rope_interleave(q_rot.data(), num_heads, seq_len, qk_rope, cos_td.data(), sin_td.data());
  apply_rope_interleave(k_rot.data(), 1, seq_len, qk_rope, cos_td.data(), sin_td.data());

  // Head-wise output gate: sigmoid(g_proj(x)) [T, num_heads]
  std::vector<float> gate_th(static_cast<size_t>(seq_len) * static_cast<size_t>(num_heads));
  linear_f32(x_th, w.g_proj.data(), gate_th.data(), seq_len, num_heads, hidden, n_threads);
  for (float &v : gate_th) v = sigmoid_f32(v);

  // Exact upstream scaling: qk_head ** -0.5 (`modeling_bailing_moe_v3_3.py:1145,1188`)
  const float scale = 1.0f / std::sqrt(static_cast<float>(qk_head));
  std::vector<float> attn_flat(static_cast<size_t>(seq_len) * static_cast<size_t>(num_heads * v_head));

  parallel_for_rows(num_heads, n_threads, [&](int h0, int h1) {
    std::vector<float> q_abs(static_cast<size_t>(seq_len) * static_cast<size_t>(kv_lora));
    std::vector<float> scores(static_cast<size_t>(seq_len));
    std::vector<float> ctx(static_cast<size_t>(kv_lora));

    for (int h = h0; h < h1; ++h) {
      const float *wkc_h = w.w_kc.data() + static_cast<size_t>(h) * static_cast<size_t>(qk_nope) * static_cast<size_t>(kv_lora);
      const float *wvc_h = w.w_vc.data() + static_cast<size_t>(h) * static_cast<size_t>(kv_lora) * static_cast<size_t>(v_head);
      const float *qp_h = q_pass.data() + static_cast<size_t>(h) * static_cast<size_t>(seq_len) * static_cast<size_t>(qk_nope);
      const float *qr_h = q_rot.data() + static_cast<size_t>(h) * static_cast<size_t>(seq_len) * static_cast<size_t>(qk_rope);

      // Absorbed query: q_abs[t, r] = sum_d qp_h[t, d] * wkc_h[d, r]
      std::fill(q_abs.begin(), q_abs.end(), 0.0f);
      for (int t = 0; t < seq_len; ++t) {
        const float *qpt = qp_h + static_cast<size_t>(t) * static_cast<size_t>(qk_nope);
        float *qat = q_abs.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_lora);
        for (int d = 0; d < qk_nope; ++d) {
          const float qv = qpt[d];
          const float *wr = wkc_h + static_cast<size_t>(d) * static_cast<size_t>(kv_lora);
          for (int r = 0; r < kv_lora; ++r) qat[r] += qv * wr[r];
        }
      }

      for (int tq = 0; tq < seq_len; ++tq) {
        const float *qat = q_abs.data() + static_cast<size_t>(tq) * static_cast<size_t>(kv_lora);
        const float *qrt = qr_h + static_cast<size_t>(tq) * static_cast<size_t>(qk_rope);
        float max_l = -std::numeric_limits<float>::infinity();
        for (int tk = 0; tk <= tq; ++tk) {
          const float *lt = latent.data() + static_cast<size_t>(tk) * static_cast<size_t>(kv_lora);
          const float *krt = k_rot.data() + static_cast<size_t>(tk) * static_cast<size_t>(qk_rope);
          float dot = 0.0f;
          for (int r = 0; r < kv_lora; ++r) dot += qat[r] * lt[r];
          for (int r = 0; r < qk_rope; ++r) dot += qrt[r] * krt[r];
          const float sc = dot * scale;
          scores[static_cast<size_t>(tk)] = sc;
          if (sc > max_l) max_l = sc;
        }
        double esum = 0.0;
        for (int tk = 0; tk <= tq; ++tk) {
          const float e = std::exp(scores[static_cast<size_t>(tk)] - max_l);
          scores[static_cast<size_t>(tk)] = e;
          esum += static_cast<double>(e);
        }
        const float inv_e = static_cast<float>(1.0 / esum);
        std::fill(ctx.begin(), ctx.end(), 0.0f);
        for (int tk = 0; tk <= tq; ++tk) {
          const float p = scores[static_cast<size_t>(tk)] * inv_e;
          const float *lt = latent.data() + static_cast<size_t>(tk) * static_cast<size_t>(kv_lora);
          for (int r = 0; r < kv_lora; ++r) ctx[static_cast<size_t>(r)] += p * lt[r];
        }
        // Output projection per head: out[tq, h, d] = (sum_r ctx[r] * wvc_h[r, d]) * gate[tq, h]
        const float gh = gate_th[static_cast<size_t>(tq) * static_cast<size_t>(num_heads) + static_cast<size_t>(h)];
        float *dst = attn_flat.data() +
                     (static_cast<size_t>(tq) * static_cast<size_t>(num_heads) + static_cast<size_t>(h)) *
                         static_cast<size_t>(v_head);
        std::fill(dst, dst + v_head, 0.0f);
        for (int r = 0; r < kv_lora; ++r) {
          const float cv = ctx[static_cast<size_t>(r)];
          const float *wr = wvc_h + static_cast<size_t>(r) * static_cast<size_t>(v_head);
          for (int d = 0; d < v_head; ++d) dst[d] += cv * wr[d];
        }
        for (int d = 0; d < v_head; ++d) dst[d] *= gh;
      }
    }
  });

  linear_f32(attn_flat.data(), w.dense.data(), out_th, seq_len, hidden, num_heads * v_head, n_threads);
}

std::vector<float> load_tensor_f32(const model::Checkpoint &ck, std::string_view name) {
  const auto &ti = ck.at(name);
  const auto &sh = ck.shards()[ti.shard];
  const int64_t n = ti.numel();
  const uint64_t elem_sz = model::dtype_size(ti.dtype);
  if (n < 0 || elem_sz == 0 || ti.bytes != static_cast<uint64_t>(n) * elem_sz) {
    throw std::runtime_error("ling33: tensor byte-size mismatch for " + std::string(name));
  }
  std::vector<float> out(static_cast<size_t>(n));
  if (ti.dtype == model::DType::f32) {
    read_bytes_exact(sh.path, ti.offset, ti.bytes, out.data());
  } else if (ti.dtype == model::DType::bf16) {
    std::vector<uint16_t> raw(static_cast<size_t>(n));
    read_bytes_exact(sh.path, ti.offset, ti.bytes, raw.data());
    for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = bf16_to_f32(raw[static_cast<size_t>(i)]);
  } else if (ti.dtype == model::DType::f8_e4m3) {
    std::vector<uint8_t> raw(static_cast<size_t>(n));
    read_bytes_exact(sh.path, ti.offset, ti.bytes, raw.data());
    for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = fp8_e4m3_to_f32(raw[static_cast<size_t>(i)]);
  } else {
    throw std::runtime_error("ling33: unsupported dtype in load_tensor_f32 for " + std::string(name));
  }
  return out;
}

std::vector<float> load_linear_f32(const model::Checkpoint &ck, std::string_view prefix) {
  const std::string wk = std::string(prefix) + ".weight";
  const std::string sk = std::string(prefix) + ".weight_scale_inv";
  const auto &ti = ck.at(wk);
  if (ti.shape.size() != 2) throw std::runtime_error("ling33: expected 2D weight for " + wk);
  if (ti.dtype == model::DType::f8_e4m3) {
    const auto &si = ck.at(sk);
    if (ti.shape.size() != 2 || si.shape.size() != 2) {
      throw std::runtime_error("ling33: expected 2D FP8 weight + scale_inv for " + wk);
    }
    const int rows = static_cast<int>(ti.shape[0]);
    const int cols = static_cast<int>(ti.shape[1]);
    const int sr = static_cast<int>(si.shape[0]);
    const int sc = static_cast<int>(si.shape[1]);
    if (ti.numel() < 0 || ti.bytes != static_cast<uint64_t>(ti.numel())) {
      throw std::runtime_error("ling33: FP8 weight byte-size mismatch for " + wk);
    }
    std::vector<uint8_t> raw(static_cast<size_t>(ti.numel()));
    read_bytes_exact(ck.shards()[ti.shard].path, ti.offset, ti.bytes, raw.data());
    std::vector<float> scale = load_tensor_f32(ck, sk);
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    dequant_fp8_block128(raw.data(), scale.data(), rows, cols, sr, sc, out.data());
    return out;
  }
  return load_tensor_f32(ck, wk);
}

void load_embeddings_rows_f32(const model::Checkpoint &ck, const std::vector<int> &token_ids,
                              int hidden, std::vector<float> &out_th) {
  const auto &ti = ck.at("model.word_embeddings.weight");
  if (ti.dtype != model::DType::bf16 || ti.shape.size() != 2 || ti.shape[1] != hidden ||
      ti.bytes != static_cast<uint64_t>(ti.shape[0]) * static_cast<uint64_t>(hidden) * 2ULL) {
    throw std::runtime_error("ling33: invalid BF16 word_embeddings shape/bytes");
  }
  const auto &sh = ck.shards()[ti.shard];
  out_th.resize(token_ids.size() * static_cast<size_t>(hidden));
  std::vector<uint16_t> row(static_cast<size_t>(hidden));
  std::ifstream f(sh.path, std::ios::binary);
  if (!f) throw std::runtime_error("ling33: cannot open embedding shard " + sh.path);
  for (size_t i = 0; i < token_ids.size(); ++i) {
    const int id = token_ids[i];
    if (id < 0 || id >= ti.shape[0]) throw std::runtime_error("ling33: token id out of vocab range");
    const uint64_t off = ti.offset + static_cast<uint64_t>(id) * static_cast<uint64_t>(hidden) * 2ULL;
    f.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    f.read(reinterpret_cast<char *>(row.data()), static_cast<std::streamsize>(hidden * 2));
    if (!f) throw std::runtime_error("ling33: short read on embedding row");
    float *dst = out_th.data() + i * static_cast<size_t>(hidden);
    for (int d = 0; d < hidden; ++d) dst[d] = bf16_to_f32(row[static_cast<size_t>(d)]);
  }
}

LayerTrace run_decoder_layer_cpu(const model::Checkpoint &ck, const Config &cfg, int layer_idx,
                                 const float *h_in_th, int seq_len, int n_threads) {
  const int H = cfg.hidden;
  const size_t nh_elems = static_cast<size_t>(seq_len) * static_cast<size_t>(H);
  const std::string lp = "model.layers." + std::to_string(layer_idx);

  LayerTrace trace;
  trace.post_attn.resize(nh_elems);
  trace.out.resize(nh_elems);

  // 1. input_layernorm + KDA / CSA MLA attention + residual
  auto req_sz = [](const std::vector<float> &v, size_t want, const std::string &what) {
    if (v.size() != want) throw std::runtime_error("ling33: size mismatch for " + what);
  };
  if (seq_len < 0 || H <= 0) throw std::runtime_error("ling33: invalid seq_len/hidden");
  std::vector<float> in_ln = load_tensor_f32(ck, lp + ".input_layernorm.weight");
  req_sz(in_ln, static_cast<size_t>(H), lp + ".input_layernorm.weight");
  std::vector<float> xn(nh_elems);
  rms_norm(h_in_th, in_ln.data(), xn.data(), seq_len, H, cfg.rms_eps);

  std::vector<float> attn_out(nh_elems);
  const std::string ap = lp + ".attention";
  if (cfg.is_kda_layer(layer_idx)) {
    KdaWeights kw;
    kw.q_proj = load_linear_f32(ck, ap + ".q_proj");
    kw.k_proj = load_linear_f32(ck, ap + ".k_proj");
    kw.v_proj = load_linear_f32(ck, ap + ".v_proj");
    kw.f_proj = load_linear_f32(ck, ap + ".f_proj");
    kw.g_proj = load_linear_f32(ck, ap + ".g_proj");
    kw.o_proj = load_linear_f32(ck, ap + ".o_proj");
    kw.b_proj = load_tensor_f32(ck, ap + ".b_proj.weight");
    kw.q_conv1d = load_tensor_f32(ck, ap + ".q_conv1d.weight");
    kw.k_conv1d = load_tensor_f32(ck, ap + ".k_conv1d.weight");
    kw.v_conv1d = load_tensor_f32(ck, ap + ".v_conv1d.weight");
    kw.a_log = load_tensor_f32(ck, ap + ".A_log");
    kw.dt_bias = load_tensor_f32(ck, ap + ".dt_bias");
    kw.o_norm = load_tensor_f32(ck, ap + ".o_norm.weight");
    kda_attention_forward(xn.data(), seq_len, H, cfg.num_attention_heads, cfg.head_dim,
                          cfg.short_conv_kernel_size, cfg.kda_lower_bound, cfg.rms_eps, kw,
                          attn_out.data(), n_threads);
  } else {
    CsaWeights cw;
    cw.q_a_proj = load_linear_f32(ck, ap + ".q_a_proj");
    cw.q_a_layernorm = load_tensor_f32(ck, ap + ".q_a_layernorm.weight");
    cw.q_b_proj = load_linear_f32(ck, ap + ".q_b_proj");
    cw.kv_a_proj_with_mqa = load_linear_f32(ck, ap + ".kv_a_proj_with_mqa");
    cw.kv_a_layernorm = load_tensor_f32(ck, ap + ".kv_a_layernorm.weight");
    cw.w_kc = load_tensor_f32(ck, ap + ".w_kc");
    cw.w_vc = load_tensor_f32(ck, ap + ".w_vc");
    cw.g_proj = load_tensor_f32(ck, ap + ".g_proj.weight");
    cw.dense = load_linear_f32(ck, ap + ".dense");
    csa_mla_attention_forward(xn.data(), seq_len, H, cfg.num_attention_heads, cfg.q_lora_rank,
                              cfg.kv_lora_rank, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim,
                              cfg.v_head_dim, cfg.index_topk, cfg.rope_theta, cfg.rms_eps, cw,
                              attn_out.data(), n_threads);
  }
  for (size_t i = 0; i < nh_elems; ++i) trace.post_attn[i] = h_in_th[i] + attn_out[i];

  // 2. post_attention_layernorm + Dense MLP (L0..L3) or MoE + Shared Expert (L4..L71)
  std::vector<float> post_ln = load_tensor_f32(ck, lp + ".post_attention_layernorm.weight");
  req_sz(post_ln, static_cast<size_t>(H), lp + ".post_attention_layernorm.weight");
  rms_norm(trace.post_attn.data(), post_ln.data(), xn.data(), seq_len, H, cfg.rms_eps);

  std::vector<float> mlp_out(nh_elems, 0.0f);
  if (!cfg.is_moe_layer(layer_idx)) {
    const int I = cfg.dense_intermediate;
    std::vector<float> wg = load_linear_f32(ck, lp + ".mlp.gate_proj");
    std::vector<float> wu = load_linear_f32(ck, lp + ".mlp.up_proj");
    std::vector<float> wd = load_linear_f32(ck, lp + ".mlp.down_proj");
    const size_t ih = static_cast<size_t>(I) * static_cast<size_t>(H);
    req_sz(wg, ih, lp + ".mlp.gate_proj"); req_sz(wu, ih, lp + ".mlp.up_proj"); req_sz(wd, ih, lp + ".mlp.down_proj");
    std::vector<float> g(static_cast<size_t>(seq_len) * static_cast<size_t>(I));
    std::vector<float> u(static_cast<size_t>(seq_len) * static_cast<size_t>(I));
    linear_f32(xn.data(), wg.data(), g.data(), seq_len, I, H, n_threads);
    linear_f32(xn.data(), wu.data(), u.data(), seq_len, I, H, n_threads);
    swiglu_clamped(g.data(), u.data(), g.data(), seq_len * I, 0.0f);
    linear_f32(g.data(), wd.data(), mlp_out.data(), seq_len, H, I, n_threads);
  } else {
    const int I = cfg.moe_intermediate;
    const int Is = cfg.moe_shared_intermediate * cfg.n_shared_experts;
    const float exp_lim = cfg.expert_limit(layer_idx);
    const float sh_lim = cfg.shared_limit(layer_idx);

    // Shared expert
    {
      const std::string sp = lp + ".mlp.shared_experts";
      std::vector<float> wg = load_linear_f32(ck, sp + ".gate_proj");
      std::vector<float> wu = load_linear_f32(ck, sp + ".up_proj");
      std::vector<float> wd = load_linear_f32(ck, sp + ".down_proj");
      const size_t ish = static_cast<size_t>(Is) * static_cast<size_t>(H);
      req_sz(wg, ish, sp + ".gate_proj"); req_sz(wu, ish, sp + ".up_proj"); req_sz(wd, ish, sp + ".down_proj");
      std::vector<float> g(static_cast<size_t>(seq_len) * static_cast<size_t>(Is));
      std::vector<float> u(static_cast<size_t>(seq_len) * static_cast<size_t>(Is));
      linear_f32(xn.data(), wg.data(), g.data(), seq_len, Is, H, n_threads);
      linear_f32(xn.data(), wu.data(), u.data(), seq_len, Is, H, n_threads);
      swiglu_clamped(g.data(), u.data(), g.data(), seq_len * Is, sh_lim);
      linear_f32(g.data(), wd.data(), mlp_out.data(), seq_len, H, Is, n_threads);
    }

    // Router + sparse active routed experts (strictly ascending unique expert ID order!)
    std::vector<float> gate_w = load_tensor_f32(ck, lp + ".mlp.gate.weight");
    std::vector<float> exp_bias = load_tensor_f32(ck, lp + ".mlp.gate.expert_bias");
    req_sz(gate_w, static_cast<size_t>(cfg.n_routed_experts) * static_cast<size_t>(H), lp + ".mlp.gate.weight");
    req_sz(exp_bias, static_cast<size_t>(cfg.n_routed_experts), lp + ".mlp.gate.expert_bias");
    trace.routing = route_noaux_tc(xn.data(), gate_w.data(), exp_bias.data(), seq_len, H,
                                   cfg.n_routed_experts, cfg.n_group, cfg.topk_group, cfg.topk,
                                   cfg.routed_scaling_factor, cfg.norm_topk_prob);

    std::vector<int> uniq_e = trace.routing.topk_idx;
    std::sort(uniq_e.begin(), uniq_e.end());
    uniq_e.erase(std::unique(uniq_e.begin(), uniq_e.end()), uniq_e.end());

    std::vector<float> g1(static_cast<size_t>(I)), u1(static_cast<size_t>(I)), y1(static_cast<size_t>(H));
    for (int eid : uniq_e) {
      const std::string ep = lp + ".mlp.experts." + std::to_string(eid);
      std::vector<float> wg = load_linear_f32(ck, ep + ".gate_proj");
      std::vector<float> wu = load_linear_f32(ck, ep + ".up_proj");
      std::vector<float> wd = load_linear_f32(ck, ep + ".down_proj");
      const size_t ih = static_cast<size_t>(I) * static_cast<size_t>(H);
      req_sz(wg, ih, ep + ".gate_proj"); req_sz(wu, ih, ep + ".up_proj"); req_sz(wd, ih, ep + ".down_proj");
      for (int t = 0; t < seq_len; ++t) {
        for (int k = 0; k < cfg.topk; ++k) {
          const size_t rk = static_cast<size_t>(t) * static_cast<size_t>(cfg.topk) + static_cast<size_t>(k);
          if (trace.routing.topk_idx[rk] != eid) continue;
          const float rw = trace.routing.topk_w[rk];
          const float *xt = xn.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
          linear_f32(xt, wg.data(), g1.data(), 1, I, H, n_threads);
          linear_f32(xt, wu.data(), u1.data(), 1, I, H, n_threads);
          swiglu_clamped(g1.data(), u1.data(), g1.data(), I, exp_lim);
          linear_f32(g1.data(), wd.data(), y1.data(), 1, H, I, n_threads);
          float *dst = mlp_out.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
          for (int d = 0; d < H; ++d) dst[d] += y1[static_cast<size_t>(d)] * rw;
        }
      }
    }
  }

  for (size_t i = 0; i < nh_elems; ++i) trace.out[i] = trace.post_attn[i] + mlp_out[i];
  return trace;
}

}  // namespace xenithium::arch::ling33
