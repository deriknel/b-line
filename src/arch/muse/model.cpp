// Xenithium · muse arch: host forward. See model.hpp for the scope and the reference graph.
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/muse/model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define XEN_MUSE_X86 1
#endif

#include "xenithium/arch/muse/pool.hpp"
#include "xenithium/arch/muse/weights.hpp"

namespace xenithium::arch::muse {

namespace {

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("muse model: " + what); }

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float siluf(float x) { return x * sigmoidf(x); }

int default_threads() {
  const unsigned n = std::thread::hardware_concurrency();
  return n == 0 ? 1 : static_cast<int>(std::min<unsigned>(n, 128));
}

#if defined(XEN_MUSE_X86)
bool cpu_has_avx2() {
  static const bool yes = [] {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  }();
  return yes;
}

// bf16 round-to-nearest-even of 8 floats in parallel: bits += 0x7fff + ((bits >> 16) & 1); bits &= 0xffff0000.
__attribute__((target("avx2,fma"), always_inline)) static inline __m256 bf16r_avx(__m256 v) {
  __m256i u = _mm256_castps_si256(v);
  const __m256i one = _mm256_set1_epi32(1);
  u = _mm256_add_epi32(u, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), _mm256_and_si256(_mm256_srli_epi32(u, 16), one)));
  u = _mm256_and_si256(u, _mm256_set1_epi32(static_cast<int>(0xffff0000u)));
  return _mm256_castsi256_ps(u);
}

// One INT4 row: sum over 256-wide groups of bf16((q + offset) * scale) * x, with x deinterleaved into even/odd
// columns (xe[k] = x[2k], xo[k] = x[2k+1]); 16 weights (8 bytes) per iteration into separate even/odd accumulators.
__attribute__((target("avx2,fma"))) float dot_int4_row_avx2(const uint8_t *p, const uint16_t *sc, const uint16_t *of, int groups,
                                                             const float *xe, const float *xo) {
  const __m256i mask = _mm256_set1_epi32(0x0f);
  __m256 acc = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps();
  for (int g = 0; g < groups; ++g) {
    const float s = f16_to_f32(sc[g]), o = f16_to_f32(of[g]);
    const __m256 vs = _mm256_set1_ps(s), vo = _mm256_set1_ps(o);
    const uint8_t *pg = p + g * 128;
    const float *xeg = xe + g * 128, *xog = xo + g * 128;
    for (int k = 0; k < 16; ++k) {
      const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pg + k * 8));
      const __m256i b32 = _mm256_cvtepu8_epi32(b8);
      __m256 fl = _mm256_cvtepi32_ps(_mm256_and_si256(b32, mask));
      __m256 fh = _mm256_cvtepi32_ps(_mm256_srli_epi32(b32, 4));
      fl = bf16r_avx(_mm256_mul_ps(_mm256_add_ps(fl, vo), vs));
      fh = bf16r_avx(_mm256_mul_ps(_mm256_add_ps(fh, vo), vs));
      acc = _mm256_fmadd_ps(fl, _mm256_loadu_ps(xeg + k * 8), acc);
      acc2 = _mm256_fmadd_ps(fh, _mm256_loadu_ps(xog + k * 8), acc2);
    }
  }
  acc = _mm256_add_ps(acc, acc2);
  __m128 lo = _mm256_castps256_ps128(acc);
  lo = _mm_add_ps(lo, _mm256_extractf128_ps(acc, 1));
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  return _mm_cvtss_f32(lo);
}

// One BF16 row: bf16 -> f32 is the top 16 bits (shift), then FMA with x.
__attribute__((target("avx2,fma"))) float dot_bf16_row_avx2(const uint16_t *row, const float *x, int cols) {
  __m256 acc = _mm256_setzero_ps();
  int j = 0;
  for (; j + 8 <= cols; j += 8) {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(row + j));
    const __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
    acc = _mm256_fmadd_ps(_mm256_castsi256_ps(u), _mm256_loadu_ps(x + j), acc);
  }
  __m128 lo = _mm256_castps256_ps128(acc);
  lo = _mm_add_ps(lo, _mm256_extractf128_ps(acc, 1));
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  float sum = _mm_cvtss_f32(lo);
  for (; j < cols; ++j) sum += bf16_to_f32(row[j]) * x[j];
  return sum;
}
#endif

}  // namespace

struct Model::Impl {
  Config cfg;
  ModelOptions opts;
  Weights w;
  ModelStats st;
  std::unique_ptr<Pool> pool;
  int threads = 1;

  // KV cache: per layer, [cap][kv_heads][head_dim] F32 for K and V. Local layers are a ring of
  // min(sliding_window, max_context) rows; global layers hold max_context rows.
  struct LayerKV {
    int cap = 0;
    std::vector<float> k, v;
  };
  std::vector<LayerKV> kv;
  int64_t pos = 0;
  int64_t max_ctx = 0;

  // Scratch (sized in open()).
  std::vector<float> h, resid, normed, q, k, v, gate, attn, o, ffn_act, ffn_up, xr, logits;
  std::vector<float> inv_freq, rope_cos, rope_sin;
  std::vector<float> xe, xo;  // deinterleaved activation for the AVX2 INT4 kernel
  std::vector<std::vector<float>> head_scores;  // one [ctx] buffer per query head

  void matvec(const Dense &M, const float *x, float *y);
  void rms_norm(const float *x, int n, float eps, const float *gain, float *out) const;
  void rope(float *vec, int heads) const;
  std::vector<float> step(int32_t token);
};

// y = M @ x over the checkpoint's F32 values. INT4: w = bf16((q + offset) * scale) per 256-wide group.
void Model::Impl::matvec(const Dense &M, const float *x, float *y) {
  const int rows = M.rows, cols = M.cols;
  if (M.kind == Dense::Kind::w4g32) {
    // The CPU reference of the GPU path: w = bf16((q - z) * scale) per 32-wide group, F32 accumulation.
    const uint32_t *codes = M.codes.data(), *zero = M.zero.data();
    const uint16_t *scale = M.scale.data();
    pool->run(rows, [&](int r) {
      const uint32_t *c = codes + static_cast<size_t>(r) * (cols / 8);
      const uint16_t *sc = scale + static_cast<size_t>(r) * (cols / 32);
      const uint32_t *zp = zero + static_cast<size_t>(r / 8) * (cols / 32);
      const int shift = 4 * (r % 8);
      float acc = 0.0f;
      for (int g = 0; g < cols / 32; ++g) {
        const float s = f16_to_f32(sc[g]);
        const int z = static_cast<int>((zp[g] >> shift) & 15u);
        const float *xg = x + g * 32;
        float gacc = 0.0f;
        for (int w = 0; w < 4; ++w) {
          const uint32_t word = c[g * 4 + w];
          for (int i = 0; i < 8; ++i)
            gacc += bf16_round_fast(static_cast<float>(static_cast<int>((word >> (4 * i)) & 15u) - z) * s) * xg[w * 8 + i];
        }
        acc += gacc;
      }
      y[r] = acc;
    });
    return;
  }
#if defined(XEN_MUSE_X86)
  if (cpu_has_avx2()) {
    if (M.kind == Dense::Kind::bf16) {
      const uint16_t *bits = M.bits.data();
      pool->run(rows, [&](int r) { y[r] = dot_bf16_row_avx2(bits + static_cast<size_t>(r) * cols, x, cols); });
      return;
    }
    const int groups = cols / 256;
    const uint8_t *packed = M.packed.data();
    const uint16_t *scale = M.scale.data();
    const uint16_t *offset = M.offset.data();
    xe.resize(cols / 2);
    xo.resize(cols / 2);
    for (int k = 0; k < cols / 2; ++k) {
      xe[k] = x[2 * k];
      xo[k] = x[2 * k + 1];
    }
    pool->run(rows, [&](int r) {
      y[r] = dot_int4_row_avx2(packed + static_cast<size_t>(r) * (cols / 2), scale + static_cast<size_t>(r) * groups,
                               offset + static_cast<size_t>(r) * groups, groups, xe.data(), xo.data());
    });
    return;
  }
#endif
  if (M.kind == Dense::Kind::bf16) {
    const uint16_t *bits = M.bits.data();
    pool->run(rows, [&](int r) {
      const uint16_t *row = bits + static_cast<size_t>(r) * cols;
      float acc = 0.0f;
      for (int j = 0; j < cols; ++j) acc += bf16_to_f32(row[j]) * x[j];
      y[r] = acc;
    });
    return;
  }
  const int groups = cols / 256;
  const uint8_t *packed = M.packed.data();
  const uint16_t *scale = M.scale.data();
  const uint16_t *offset = M.offset.data();
  pool->run(rows, [&](int r) {
    const uint8_t *p = packed + static_cast<size_t>(r) * (cols / 2);
    const uint16_t *sc = scale + static_cast<size_t>(r) * groups;
    const uint16_t *of = offset + static_cast<size_t>(r) * groups;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
      const float s = f16_to_f32(sc[g]), o = f16_to_f32(of[g]);
      const uint8_t *pg = p + g * 128;
      const float *xg = x + g * 256;
      float gacc = 0.0f;
      for (int k = 0; k < 128; ++k) {
        const uint8_t b = pg[k];
        const float w0 = bf16_round_fast((static_cast<float>(b & 0x0f) + o) * s);
        const float w1 = bf16_round_fast((static_cast<float>(b >> 4) + o) * s);
        gacc += w0 * xg[2 * k] + w1 * xg[2 * k + 1];
      }
      acc += gacc;
    }
    y[r] = acc;
  });
}

// out = x / sqrt(mean(x^2) + eps) * (gain ? gain : 1). The gains of the four layer norms are pre-centered
// (1 + weight) and those of the final norm are as stored.
void Model::Impl::rms_norm(const float *x, int n, float eps, const float *gain, float *out) const {
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  if (gain) {
    for (int i = 0; i < n; ++i) out[i] = (x[i] * inv) * gain[i];
  } else {
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv;
  }
}

// HF half-split rotary embedding: for j in [0, hd/2): out[j] = a*cos - b*sin, out[j+hd/2] = b*cos + a*sin,
// with a = vec[j], b = vec[j+hd/2] and cos/sin = cos/sin(pos * inv_freq[j]).
void Model::Impl::rope(float *vec, int heads) const {
  const int hd = cfg.head_dim, half = hd / 2;
  for (int hh = 0; hh < heads; ++hh) {
    float *v = vec + hh * hd;
    for (int j = 0; j < half; ++j) {
      const float a = v[j], b = v[j + half];
      const float c = rope_cos[j], s = rope_sin[j];
      v[j] = a * c - b * s;
      v[j + half] = b * c + a * s;
    }
  }
}

std::vector<float> Model::Impl::step(int32_t token) {
  const int D = cfg.hidden, H = cfg.heads, KVH = cfg.kv_heads, HD = cfg.head_dim, I = cfg.intermediate, V = cfg.vocab;
  const int q_dim = H * HD, kv_dim = KVH * HD;
  if (token < 0 || token >= V) fail("token id out of range: " + std::to_string(token));
  if (pos >= max_ctx) fail("context " + std::to_string(pos + 1) + " exceeds --max-context " + std::to_string(max_ctx));

  // --- embeddings: lookup (trained BF16 values), then the weight-less RMSNorm ---
  w.embed.row_f32(token, h.data());
  rms_norm(h.data(), D, cfg.rms_eps, nullptr, normed.data());
  std::copy(normed.begin(), normed.end(), h.begin());

  // RoPE cos/sin for this position (only the local layers use them, but they are cheap).
  for (int j = 0; j < HD / 2; ++j) {
    const float f = static_cast<float>(pos) * inv_freq[j];
    rope_cos[j] = std::cos(f);
    rope_sin[j] = std::sin(f);
  }

  for (int il = 0; il < cfg.layers; ++il) {
    const LayerW &lw = w.layers[il];
    const bool local = cfg.local[il] != 0;
    std::copy(h.begin(), h.end(), resid.begin());

    // --- pre-attention CenteredRMSNorm ---
    rms_norm(h.data(), D, cfg.rms_eps, lw.input_norm.data(), normed.data());

    // --- Q / K / V / gate projections on the normed hidden ---
    matvec(lw.q, normed.data(), q.data());
    matvec(lw.k, normed.data(), k.data());
    matvec(lw.v, normed.data(), v.data());
    matvec(lw.gate, normed.data(), gate.data());

    // --- per-head scaleless RMSNorm: Q scaled by qk_scale_factor, K unscaled ---
    for (int hh = 0; hh < H; ++hh) {
      float *qh = q.data() + hh * HD;
      float ss = 0.0f;
      for (int j = 0; j < HD; ++j) ss += qh[j] * qh[j];
      const float inv = 1.0f / std::sqrt(ss / static_cast<float>(HD) + cfg.rms_eps);
      for (int j = 0; j < HD; ++j) qh[j] = (qh[j] * inv) * cfg.qk_scale;
    }
    for (int hh = 0; hh < KVH; ++hh) {
      float *kh = k.data() + hh * HD;
      float ss = 0.0f;
      for (int j = 0; j < HD; ++j) ss += kh[j] * kh[j];
      const float inv = 1.0f / std::sqrt(ss / static_cast<float>(HD) + cfg.rms_eps);
      for (int j = 0; j < HD; ++j) kh[j] = kh[j] * inv;
    }

    // --- RoPE on the local (sliding-attention) layers only ---
    if (local) {
      rope(q.data(), H);
      rope(k.data(), KVH);
    }

    // --- KV cache write; local layers are a ring of min(sliding_window, max_context) rows ---
    LayerKV &ckv = kv[il];
    const int slot = local ? static_cast<int>(pos % ckv.cap) : static_cast<int>(pos);
    std::memcpy(ckv.k.data() + static_cast<size_t>(slot) * kv_dim, k.data(), sizeof(float) * kv_dim);
    std::memcpy(ckv.v.data() + static_cast<size_t>(slot) * kv_dim, v.data(), sizeof(float) * kv_dim);

    // --- causal attention ---
    const int64_t j0 = local ? std::max<int64_t>(0, pos - (cfg.sliding_window - 1)) : 0;
    const int ctx = static_cast<int>(pos - j0 + 1);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int rep = H / KVH;
    pool->run(H, [&](int hh) {
      std::vector<float> &s = head_scores[hh];
      s.resize(ctx);
      const float *qh = q.data() + hh * HD;
      const int kvh = hh / rep;
      float mx = -std::numeric_limits<float>::infinity();
      for (int j = 0; j < ctx; ++j) {
        const int64_t pos_j = j0 + j;
        const int kslot = local ? static_cast<int>(pos_j % ckv.cap) : static_cast<int>(pos_j);
        const float *kj = ckv.k.data() + (static_cast<size_t>(kslot) * KVH + kvh) * HD;
        float d = 0.0f;
        for (int t = 0; t < HD; ++t) d += qh[t] * kj[t];
        d *= attn_scale;
        s[j] = d;
        mx = std::max(mx, d);
      }
      float sum = 0.0f;
      for (int j = 0; j < ctx; ++j) {
        s[j] = std::exp(s[j] - mx);
        sum += s[j];
      }
      const float inv = 1.0f / sum;
      float *out = attn.data() + hh * HD;
      std::fill(out, out + HD, 0.0f);
      for (int j = 0; j < ctx; ++j) {
        const float p = s[j] * inv;
        const int64_t pos_j = j0 + j;
        const int kslot = local ? static_cast<int>(pos_j % ckv.cap) : static_cast<int>(pos_j);
        const float *vj = ckv.v.data() + (static_cast<size_t>(kslot) * KVH + kvh) * HD;
        for (int t = 0; t < HD; ++t) out[t] += p * vj[t];
      }
    });

    // --- output gate: sigmoid(gate_proj(h)) * attention output, then o_proj ---
    for (int i = 0; i < q_dim; ++i) attn[i] *= sigmoidf(gate[i]);
    matvec(lw.o, attn.data(), o.data());

    // --- post-attention CenteredRMSNorm (eps 1e-8) and residual ---
    rms_norm(o.data(), D, cfg.post_norm_eps, lw.post_attn_norm.data(), normed.data());
    for (int i = 0; i < D; ++i) h[i] = resid[i] + normed[i];

    // --- FFN: pre-FFN CenteredRMSNorm, SwiGLU, post-FFN CenteredRMSNorm (eps 1e-8), residual ---
    std::copy(h.begin(), h.end(), resid.begin());
    rms_norm(h.data(), D, cfg.rms_eps, lw.pre_ffn_norm.data(), normed.data());
    matvec(lw.mlp_gate, normed.data(), ffn_act.data());
    matvec(lw.mlp_up, normed.data(), ffn_up.data());
    for (int i = 0; i < I; ++i) ffn_act[i] = siluf(ffn_act[i]) * ffn_up[i];
    matvec(lw.mlp_down, ffn_act.data(), o.data());
    rms_norm(o.data(), D, cfg.post_norm_eps, lw.post_ffn_norm.data(), normed.data());
    for (int i = 0; i < D; ++i) h[i] = resid[i] + normed[i];
  }

  // --- final RMSNorm (plain weight), lm_head, output multiplier and tanh softcap ---
  rms_norm(h.data(), D, cfg.rms_eps, w.final_norm.data(), xr.data());
  matvec(w.head, xr.data(), logits.data());
  const float mult = cfg.output_multiplier, cap = cfg.logit_softcap;
  for (float &x : logits) {
    const float y = (x * mult) / cap;
    x = std::tanh(y) * cap;
  }
  ++pos;
  return logits;
}

Model::Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Model::~Model() = default;
Model::Model(Model &&) noexcept = default;
Model &Model::operator=(Model &&) noexcept = default;

Model Model::open(const std::string &model_dir, const ModelOptions &opts) {
  auto im = std::make_unique<Impl>();
  im->cfg = Config::load(model_dir);
  im->opts = opts;
  im->threads = opts.threads > 0 ? opts.threads : default_threads();
  if (im->threads < 1) im->threads = 1;
  im->pool = std::make_unique<Pool>(im->threads);
  const auto t0 = std::chrono::steady_clock::now();
  im->w = load_weights(model_dir, im->cfg);
  im->st.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  im->st.weight_bytes = im->w.bytes;
  im->st.parameters = im->w.parameters;
  im->st.format = im->w.format;
  im->st.layers = im->cfg.layers;
  im->st.local_layers = im->cfg.n_local;
  im->st.global_layers = im->cfg.n_global;

  const Config &c = im->cfg;
  im->max_ctx = opts.max_context > 0 ? opts.max_context : 8192;
  if (im->max_ctx < c.sliding_window) im->max_ctx = std::max<int64_t>(im->max_ctx, 1);
  const int q_dim = c.heads * c.head_dim, kv_dim = c.kv_heads * c.head_dim;
  im->kv.resize(c.layers);
  for (int i = 0; i < c.layers; ++i) {
    const bool local = c.local[i] != 0;
    im->kv[i].cap = local ? static_cast<int>(std::min<int64_t>(c.sliding_window, im->max_ctx)) : static_cast<int>(im->max_ctx);
    im->kv[i].k.assign(static_cast<size_t>(im->kv[i].cap) * kv_dim, 0.0f);
    im->kv[i].v.assign(static_cast<size_t>(im->kv[i].cap) * kv_dim, 0.0f);
    im->st.kv_bytes += static_cast<int64_t>(im->kv[i].k.size() + im->kv[i].v.size()) * 4;
  }
  im->h.assign(c.hidden, 0.0f);
  im->resid.assign(c.hidden, 0.0f);
  im->normed.assign(c.hidden, 0.0f);
  im->o.assign(c.hidden, 0.0f);
  im->xr.assign(c.hidden, 0.0f);
  im->q.assign(q_dim, 0.0f);
  im->k.assign(kv_dim, 0.0f);
  im->v.assign(kv_dim, 0.0f);
  im->gate.assign(q_dim, 0.0f);
  im->attn.assign(q_dim, 0.0f);
  im->ffn_act.assign(c.intermediate, 0.0f);
  im->ffn_up.assign(c.intermediate, 0.0f);
  im->logits.assign(c.vocab, 0.0f);
  im->inv_freq.resize(c.head_dim / 2);
  for (int j = 0; j < c.head_dim / 2; ++j)
    im->inv_freq[j] = 1.0f / std::pow(c.rope_theta, static_cast<float>(2 * j) / static_cast<float>(c.head_dim));
  im->rope_cos.assign(c.head_dim / 2, 0.0f);
  im->xe.assign(static_cast<size_t>(std::max({c.hidden, q_dim, c.intermediate})) / 2, 0.0f);
  im->xo.assign(im->xe.size(), 0.0f);
  im->rope_sin.assign(c.head_dim / 2, 0.0f);
  im->head_scores.resize(c.heads);
  im->pos = 0;
  return Model(std::move(im));
}

const Config &Model::config() const { return impl_->cfg; }
const ModelOptions &Model::options() const { return impl_->opts; }
const ModelStats &Model::stats() const { return impl_->st; }

void Model::reset() { impl_->pos = 0; }
int64_t Model::position() const { return impl_->pos; }

std::vector<float> Model::forward(const std::vector<int32_t> &tokens) {
  if (tokens.empty()) fail("forward() with no tokens");
  for (size_t i = 0; i < tokens.size(); ++i) {
    std::vector<float> row = impl_->step(tokens[i]);
    if (i + 1 == tokens.size()) return row;
  }
  return {};
}

std::vector<std::vector<float>> Model::forward_all(const std::vector<int32_t> &tokens) {
  std::vector<std::vector<float>> rows;
  rows.reserve(tokens.size());
  for (int32_t t : tokens) rows.push_back(impl_->step(t));
  return rows;
}

int32_t Model::argmax(const std::vector<float> &logits) {
  if (logits.empty()) return -1;
  int32_t best = 0;
  for (int32_t i = 1; i < static_cast<int32_t>(logits.size()); ++i)
    if (logits[i] > logits[best]) best = i;
  return best;
}

std::vector<std::string> Model::validate(const std::string &model_dir) {
  try {
    return ::xenithium::arch::muse::validate(model_dir, Config::load(model_dir));
  } catch (const std::exception &e) {
    return {std::string("config: ") + e.what()};
  }
}

}  // namespace xenithium::arch::muse
