// Xenithium · nemochonk arch: 30-layer Pixtral Vision Tower + Mistral3 2x2 PatchMerger + Adapter
// Supports --vision 1 (Card-0 GPU only) and --vision-cpu 1 (zero-VRAM host CPU offload).
#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/core/media_span.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::nemochonk {
namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
namespace fs = std::filesystem;

constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kClipStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

[[noreturn]] void vfail(const std::string &msg) { throw std::runtime_error("nemochonk vision: " + msg); }

PixtralConfig load_pixtral_config(const std::string &path) {
  std::ifstream ifs(path);
  if (!ifs) vfail("cannot open " + path);
  std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  std::string jerr;
  json::Value root;
  if (!json::parse(raw, root, &jerr) || !root.is_object()) vfail("bad JSON in " + path + ": " + jerr);

  auto gi = [&](const char *k, int def) {
    const json::Value *v = root.get(k);
    return (v && v->is_number()) ? static_cast<int>(std::llround(v->num)) : def;
  };
  auto gf = [&](const char *k, float def) {
    const json::Value *v = root.get(k);
    return (v && v->is_number()) ? static_cast<float>(v->num) : def;
  };

  PixtralConfig c;
  c.hidden = gi("hidden_size", 2048);
  c.intermediate = gi("intermediate_size", 6144);
  c.heads = gi("num_attention_heads", 16);
  c.layers = gi("num_hidden_layers", 30);
  c.patch_size = gi("patch_size", 14);
  c.spatial_merge = gi("spatial_merge_size", 2);
  c.max_image_size = gi("max_image_size", 1540);
  c.rope_theta = gf("rope_theta", 10000.0f);
  c.norm_eps = gf("norm_eps", 1e-5f);
  c.text_hidden = gi("text_hidden_size", 3072);
  c.image_token_id = gi("image_token_id", 10);
  c.image_break_id = gi("image_break_token_id", 12);
  c.image_end_id = gi("image_end_token_id", 13);
  c.group = gi("group", 128);
  if (c.hidden <= 0 || c.heads <= 0 || (c.hidden % c.heads) != 0 || (c.head_dim() % 4) != 0)
    vfail("invalid hidden/heads in " + path);
  if (c.spatial_merge != 2) vfail("only spatial_merge_size=2 is supported");
  if (c.group != 128 && c.group != 64 && c.group != 32) vfail("unsupported Q8 group size " + std::to_string(c.group));
  return c;
}

// ---- Exact mistral_common 1.13.1 resize & CLIP normalization --------------------------------------------------------

inline float cubic_weight(float x) {
  // OpenCV INTER_CUBIC Keys kernel (a = -0.75)
  constexpr float a = -0.75f;
  x = std::fabs(x);
  if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
  if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
  return 0.0f;
}

struct CubicAxis {
  std::vector<int> idx;     // [dst * 4]
  std::vector<float> w;     // [dst * 4]
};

CubicAxis build_cubic_axis(int src_n, int dst_n) {
  CubicAxis ax;
  ax.idx.resize(static_cast<size_t>(dst_n) * 4);
  ax.w.resize(static_cast<size_t>(dst_n) * 4);
  const double scale = static_cast<double>(src_n) / static_cast<double>(dst_n);
  for (int i = 0; i < dst_n; ++i) {
    const double src_f = (static_cast<double>(i) + 0.5) * scale - 0.5;
    const int base = static_cast<int>(std::floor(src_f));
    const float frac = static_cast<float>(src_f - base);
    float sum = 0.0f;
    for (int k = 0; k < 4; ++k) {
      const int p = std::clamp(base - 1 + k, 0, src_n - 1);
      const float wk = cubic_weight(frac - static_cast<float>(k - 1));
      ax.idx[static_cast<size_t>(i) * 4 + k] = p;
      ax.w[static_cast<size_t>(i) * 4 + k] = wk;
      sum += wk;
    }
    if (sum != 0.0f) {
      const float inv = 1.0f / sum;
      for (int k = 0; k < 4; ++k) ax.w[static_cast<size_t>(i) * 4 + k] *= inv;
    }
  }
  return ax;
}

void preprocess_pixtral(const util::Image &img, const PixtralConfig &cfg, int64_t max_pixels,
                        int &out_ht, int &out_wt, std::vector<float> &pv_out) {
  int w = img.w, h = img.h;
  const double max_sz = static_cast<double>(cfg.max_image_size);
  double ratio = std::max(static_cast<double>(h) / max_sz, static_cast<double>(w) / max_sz);
  if (ratio > 1.0) {
    w = std::max(1, static_cast<int>(std::llround(static_cast<double>(w) / ratio)));
    h = std::max(1, static_cast<int>(std::llround(static_cast<double>(h) / ratio)));
  }
  const int factor = cfg.merge_factor();
  if (max_pixels > 0) {
    const int64_t max_merged = std::max<int64_t>(1, max_pixels / (static_cast<int64_t>(factor) * factor));
    int wt_try = (w - 1) / factor + 1;
    int ht_try = (h - 1) / factor + 1;
    if (static_cast<int64_t>(wt_try) * ht_try > max_merged) {
      const double sc = std::sqrt(static_cast<double>(max_pixels) / (static_cast<double>(w) * h));
      w = std::max(1, static_cast<int>(std::floor(w * sc)));
      h = std::max(1, static_cast<int>(std::floor(h * sc)));
    }
  }
  out_wt = (w - 1) / factor + 1;
  out_ht = (h - 1) / factor + 1;
  const int dst_w = out_wt * factor;
  const int dst_h = out_ht * factor;

  // Resize (or direct copy if dimensions already match) -> normalized HWC float32
  std::vector<float> norm(static_cast<size_t>(dst_h) * dst_w * 3);
  if (dst_w == img.w && dst_h == img.h) {
    const size_t npix = static_cast<size_t>(dst_h) * dst_w;
    for (size_t i = 0; i < npix; ++i) {
      for (int c = 0; c < 3; ++c) {
        const float v = static_cast<float>(img.rgb[i * 3 + c]) * (1.0f / 255.0f);
        norm[i * 3 + c] = (v - kClipMean[c]) / kClipStd[c];
      }
    }
  } else {
    const CubicAxis ax_x = build_cubic_axis(img.w, dst_w);
    const CubicAxis ax_y = build_cubic_axis(img.h, dst_h);
    std::vector<float> tmp(static_cast<size_t>(img.h) * dst_w * 3);
    for (int y = 0; y < img.h; ++y) {
      const uint8_t *srow = img.rgb.data() + static_cast<size_t>(y) * img.w * 3;
      float *drow = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
      for (int x = 0; x < dst_w; ++x) {
        const int *ix = ax_x.idx.data() + static_cast<size_t>(x) * 4;
        const float *wx = ax_x.w.data() + static_cast<size_t>(x) * 4;
        for (int c = 0; c < 3; ++c) {
          float acc = 0.0f;
          for (int k = 0; k < 4; ++k) acc += static_cast<float>(srow[static_cast<size_t>(ix[k]) * 3 + c]) * wx[k];
          drow[static_cast<size_t>(x) * 3 + c] = acc;
        }
      }
    }
    for (int y = 0; y < dst_h; ++y) {
      const int *iy = ax_y.idx.data() + static_cast<size_t>(y) * 4;
      const float *wy = ax_y.w.data() + static_cast<size_t>(y) * 4;
      float *drow = norm.data() + static_cast<size_t>(y) * dst_w * 3;
      for (int x = 0; x < dst_w; ++x) {
        for (int c = 0; c < 3; ++c) {
          float acc = 0.0f;
          for (int k = 0; k < 4; ++k)
            acc += tmp[(static_cast<size_t>(iy[k]) * dst_w + x) * 3 + c] * wy[k];
          const float v = std::clamp(acc, 0.0f, 255.0f) * (1.0f / 255.0f);
          drow[static_cast<size_t>(x) * 3 + c] = (v - kClipMean[c]) / kClipStd[c];
        }
      }
    }
  }

  // Patchify into [gh * gw, 3 * ps * ps] in (c, py, px) order matching patch_conv [H, 3, ps, ps]
  const int ps = cfg.patch_size;
  const int gh = dst_h / ps;
  const int gw = dst_w / ps;
  const int pdim = cfg.patch_dim();
  pv_out.resize(static_cast<size_t>(gh) * gw * pdim);
  for (int pr = 0; pr < gh; ++pr) {
    for (int pc = 0; pc < gw; ++pc) {
      float *dst = pv_out.data() + static_cast<size_t>(pr * gw + pc) * pdim;
      for (int c = 0; c < 3; ++c) {
        for (int py = 0; py < ps; ++py) {
          const int sy = pr * ps + py;
          const float *srow = norm.data() + static_cast<size_t>(sy) * dst_w * 3;
          float *d = dst + (c * ps + py) * ps;
          for (int px = 0; px < ps; ++px) {
            d[px] = srow[static_cast<size_t>(pc * ps + px) * 3 + c];
          }
        }
      }
    }
  }
}

void build_pixtral_rope_2d(int gh, int gw, int hd, float rope_theta,
                           std::vector<float> &cos_out, std::vector<float> &sin_out) {
  const int n = gh * gw;
  const int half = hd / 2;
  const int qtr = hd / 4;
  std::vector<double> inv_h(static_cast<size_t>(qtr));
  std::vector<double> inv_w(static_cast<size_t>(qtr));
  for (int k = 0; k < qtr; ++k) {
    // PixtralVisionRotaryEmbedding: inv_freq = 1 / theta^(2i/hd); H takes even i=2k -> 4k/hd, W takes odd i=2k+1 -> (4k+2)/hd
    inv_h[static_cast<size_t>(k)] = 1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(4 * k) / hd);
    inv_w[static_cast<size_t>(k)] = 1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(4 * k + 2) / hd);
  }
  cos_out.resize(static_cast<size_t>(n) * half);
  sin_out.resize(static_cast<size_t>(n) * half);
  for (int r = 0; r < gh; ++r) {
    for (int c = 0; c < gw; ++c) {
      const size_t base = static_cast<size_t>(r * gw + c) * half;
      for (int k = 0; k < qtr; ++k) {
        const double ah = static_cast<double>(r) * inv_h[static_cast<size_t>(k)];
        const double aw = static_cast<double>(c) * inv_w[static_cast<size_t>(k)];
        cos_out[base + k] = static_cast<float>(std::cos(ah));
        sin_out[base + k] = static_cast<float>(std::sin(ah));
        cos_out[base + qtr + k] = static_cast<float>(std::cos(aw));
        sin_out[base + qtr + k] = static_cast<float>(std::sin(aw));
      }
    }
  }
}

// ---- GPU SYCL helper kernels (Card 0 only) --------------------------------------------------------------------------

class PixtralDequantS8K;
template <class In, class Out> class PixtralRmsNormK;
class PixtralAddBf16ToF32K;
class PixtralSwigluK;
class PixtralPatchMergeK;

void gpu_dequant_s8_to_bf16(sycl::queue &q, int n, int k, int group, const int8_t *w_s8, const float *scales, bf16 *out) {
  const size_t total = static_cast<size_t>(n) * k;
  const int groups_per_row = k / group;
  constexpr size_t kWg = 256;
  const size_t gsize = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<PixtralDequantS8K>(sycl::nd_range<1>(gsize, kWg), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_linear_id();
      if (idx >= total) return;
      const size_t r = idx / static_cast<size_t>(k);
      const size_t c = idx - r * static_cast<size_t>(k);
      const float sc = scales[r * static_cast<size_t>(groups_per_row) + (c / static_cast<size_t>(group))];
      out[idx] = bf16(static_cast<float>(w_s8[idx]) * sc);
    });
  });
}

// FP32-accumulated RMSNorm supporting BF16/F32 inputs & outputs (credit @deriknel PR #55: FP32 residual avoids
// BF16 rounding loss on Pixtral patches with activations near 2e5).
template <class In, class Out>
void gpu_rmsnorm(sycl::queue &q, int m, int d, const In *x, const float *gamma, float eps, Out *y) {
  constexpr int kWg = 256;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(kWg), cgh);
    cgh.parallel_for<PixtralRmsNormK<In, Out>>(sycl::nd_range<1>(static_cast<size_t>(m) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int row = static_cast<int>(it.get_group_linear_id());
      const int tid = static_cast<int>(it.get_local_linear_id());
      const In *xr = x + static_cast<size_t>(row) * d;
      Out *yr = y + static_cast<size_t>(row) * d;
      float ss = 0.0f;
      for (int c = tid; c < d; c += kWg) {
        const float v = static_cast<float>(xr[c]);
        ss += v * v;
      }
      sm[tid] = ss;
      sycl::group_barrier(it.get_group());
      for (int s = kWg >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        sycl::group_barrier(it.get_group());
      }
      const float inv = sycl::rsqrt(sm[0] / static_cast<float>(d) + eps);
      for (int c = tid; c < d; c += kWg) {
        yr[c] = Out(static_cast<float>(xr[c]) * inv * gamma[c]);
      }
    });
  });
}

void gpu_add_bf16_to_f32(sycl::queue &q, size_t total, float *x, const bf16 *upd) {
  constexpr size_t kWg = 256;
  const size_t gsize = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<PixtralAddBf16ToF32K>(sycl::nd_range<1>(gsize, kWg), [=](sycl::nd_item<1> it) {
      const size_t i = it.get_global_linear_id();
      if (i < total) x[i] += static_cast<float>(upd[i]);
    });
  });
}

void gpu_swiglu_inplace_bf16(sycl::queue &q, size_t total, bf16 *gate, const bf16 *up) {
  constexpr size_t kWg = 256;
  const size_t gsize = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<PixtralSwigluK>(sycl::nd_range<1>(gsize, kWg), [=](sycl::nd_item<1> it) {
      const size_t i = it.get_global_linear_id();
      if (i >= total) return;
      const float g = static_cast<float>(gate[i]);
      const float u = static_cast<float>(up[i]);
      const float sg = g / (1.0f + sycl::exp(-g));
      gate[i] = bf16(sg * u);
    });
  });
}

// Channel-major 2x2 spatial unfold matching Mistral3PatchMerger (F.unfold on [1, H, gh, gw]):
// dst[m * (4*H) + c * 4 + dr * 2 + dc] = src[((2*mr + dr) * gw + (2*mc + dc)) * H + c]
void gpu_patch_merge_2x2_bf16(sycl::queue &q, int ht, int wt, int h, const bf16 *src, bf16 *dst) {
  const int m = ht * wt;
  const int gw = wt * 2;
  const size_t total = static_cast<size_t>(m) * h * 4;
  constexpr size_t kWg = 256;
  const size_t gsize = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<PixtralPatchMergeK>(sycl::nd_range<1>(gsize, kWg), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_linear_id();
      if (idx >= total) return;
      const size_t row_stride = static_cast<size_t>(h) * 4;
      const int tok = static_cast<int>(idx / row_stride);
      const int rem = static_cast<int>(idx - static_cast<size_t>(tok) * row_stride);
      const int c = rem >> 2;
      const int sub = rem & 3;
      const int dr = sub >> 1;
      const int dc = sub & 1;
      const int mr = tok / wt;
      const int mc = tok - mr * wt;
      const int sr = mr * 2 + dr;
      const int sc = mc * 2 + dc;
      dst[idx] = src[static_cast<size_t>(sr * gw + sc) * h + c];
    });
  });
}

// ---- Multi-threaded CPU helpers (zero GPU VRAM) ---------------------------------------------------------------------

template <class Fn>
void cpu_parallel_for(int count, int nthreads, Fn &&fn) {
  if (count <= 0) return;
  const int nt = std::max(1, std::min(nthreads, count));
  if (nt == 1) {
    fn(0, count);
    return;
  }
  std::vector<std::thread> ts;
  ts.reserve(static_cast<size_t>(nt - 1));
  const int chunk = (count + nt - 1) / nt;
  for (int t = 1; t < nt; ++t) {
    const int i0 = t * chunk;
    const int i1 = std::min(count, i0 + chunk);
    if (i0 < i1) ts.emplace_back(fn, i0, i1);
  }
  fn(0, std::min(count, chunk));
  for (auto &th : ts) th.join();
}

void cpu_dequant_s8_to_f32(int n, int k, int group, const int8_t *w_s8, const float *scales, float *out, int nt) {
  const int groups = k / group;
  cpu_parallel_for(n, nt, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const int8_t *wr = w_s8 + static_cast<size_t>(r) * k;
      const float *sr = scales + static_cast<size_t>(r) * groups;
      float *orow = out + static_cast<size_t>(r) * k;
      for (int g = 0; g < groups; ++g) {
        const float s = sr[g];
        const int base = g * group;
        for (int j = 0; j < group; ++j) orow[base + j] = static_cast<float>(wr[base + j]) * s;
      }
    }
  });
}

void cpu_rmsnorm(int m, int d, const float *x, const float *gamma, float eps, float *y, int nt) {
  cpu_parallel_for(m, nt, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float *xr = x + static_cast<size_t>(r) * d;
      float *yr = y + static_cast<size_t>(r) * d;
      double ss = 0.0;
      for (int c = 0; c < d; ++c) ss += static_cast<double>(xr[c]) * xr[c];
      const float inv = 1.0f / std::sqrt(static_cast<float>(ss / d) + eps);
      for (int c = 0; c < d; ++c) yr[c] = xr[c] * inv * gamma[c];
    }
  });
}

void cpu_rope_inplace(int n, int heads, int hd, const float *cs, const float *sn, float *qkv, int nt) {
  const int half = hd / 2;
  const int row_stride = 3 * heads * hd;
  cpu_parallel_for(n, nt, [&](int p0, int p1) {
    for (int p = p0; p < p1; ++p) {
      const float *cp = cs + static_cast<size_t>(p) * half;
      const float *sp = sn + static_cast<size_t>(p) * half;
      float *row = qkv + static_cast<size_t>(p) * row_stride;
      for (int h = 0; h < 2 * heads; ++h) {
        float *b = row + static_cast<size_t>(h) * hd;
        for (int i = 0; i < half; ++i) {
          const float x1 = b[i], x2 = b[i + half];
          const float c = cp[i], s = sp[i];
          b[i] = x1 * c - x2 * s;
          b[i + half] = x2 * c + x1 * s;
        }
      }
    }
  });
}

void cpu_attention_full(int seq, int heads, int hd, const float *qkv, float scale, float *o, int nt) {
  const int d = heads * hd;
  const int qkv_stride = 3 * d;
  const int total_jobs = heads * seq;
  cpu_parallel_for(total_jobs, nt, [&](int j0, int j1) {
    std::vector<float> scores(static_cast<size_t>(seq));
    for (int job = j0; job < j1; ++job) {
      const int h = job / seq;
      const int qi = job - h * seq;
      const float *q = qkv + static_cast<size_t>(qi) * qkv_stride + static_cast<size_t>(h) * hd;
      float mx = -std::numeric_limits<float>::infinity();
      for (int ki = 0; ki < seq; ++ki) {
        const float *k = qkv + static_cast<size_t>(ki) * qkv_stride + d + static_cast<size_t>(h) * hd;
        float dot = 0.0f;
        for (int c = 0; c < hd; ++c) dot += q[c] * k[c];
        const float s = dot * scale;
        scores[static_cast<size_t>(ki)] = s;
        if (s > mx) mx = s;
      }
      float sum = 0.0f;
      for (int ki = 0; ki < seq; ++ki) {
        const float e = std::exp(scores[static_cast<size_t>(ki)] - mx);
        scores[static_cast<size_t>(ki)] = e;
        sum += e;
      }
      const float inv = 1.0f / sum;
      float *out = o + static_cast<size_t>(qi) * d + static_cast<size_t>(h) * hd;
      for (int c = 0; c < hd; ++c) out[c] = 0.0f;
      for (int ki = 0; ki < seq; ++ki) {
        const float p = scores[static_cast<size_t>(ki)] * inv;
        const float *v = qkv + static_cast<size_t>(ki) * qkv_stride + 2 * d + static_cast<size_t>(h) * hd;
        for (int c = 0; c < hd; ++c) out[c] += p * v[c];
      }
    }
  });
}

void cpu_swiglu_inplace(int m, int inter, float *gate, const float *up, int nt) {
  cpu_parallel_for(m, nt, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      float *g = gate + static_cast<size_t>(r) * inter;
      const float *u = up + static_cast<size_t>(r) * inter;
      for (int c = 0; c < inter; ++c) {
        const float gv = g[c];
        g[c] = (gv / (1.0f + std::exp(-gv))) * u[c];
      }
    }
  });
}

void cpu_patch_merge_2x2(int ht, int wt, int h, const float *src, float *dst, int nt) {
  const int m = ht * wt;
  const int gw = wt * 2;
  cpu_parallel_for(m, nt, [&](int m0, int m1) {
    for (int tok = m0; tok < m1; ++tok) {
      const int mr = tok / wt;
      const int mc = tok - mr * wt;
      const float *p00 = src + static_cast<size_t>((mr * 2 + 0) * gw + (mc * 2 + 0)) * h;
      const float *p01 = src + static_cast<size_t>((mr * 2 + 0) * gw + (mc * 2 + 1)) * h;
      const float *p10 = src + static_cast<size_t>((mr * 2 + 1) * gw + (mc * 2 + 0)) * h;
      const float *p11 = src + static_cast<size_t>((mr * 2 + 1) * gw + (mc * 2 + 1)) * h;
      float *out = dst + static_cast<size_t>(tok) * (4 * h);
      for (int c = 0; c < h; ++c) {
        out[c * 4 + 0] = p00[c];
        out[c * 4 + 1] = p01[c];
        out[c * 4 + 2] = p10[c];
        out[c * 4 + 3] = p11[c];
      }
    }
  });
}

}  // namespace

// ---- PixtralVisionEncoder::Impl -------------------------------------------------------------------------------------

struct PixtralVisionEncoder::Impl {
  sycl::queue *gpu_q = nullptr;
  bool cpu_offload = false;
  int threads = 16;
  PixtralConfig cfg;
  PixtralStats stats;
  std::mutex enc_mu;

  struct GpuMat {
    bool is_q8 = false;
    int8_t *w_i8 = nullptr;
    float *s = nullptr;
    bf16 *w_bf16 = nullptr;
  };
  struct GpuLayer {
    float *attn_norm = nullptr;
    float *ffn_norm = nullptr;
    GpuMat qkv, wo, w1, w2, w3;
  };
  std::vector<void *> gpu_weight_allocs;
  bf16 *g_patch_w = nullptr;
  float *g_ln_pre_w = nullptr;
  float *g_pre_proj_norm = nullptr;
  bf16 *g_merger_w = nullptr;
  bf16 *g_ad_in_w = nullptr;
  bf16 *g_ad_out_w = nullptr;
  float *g_scale = nullptr;
  bf16 *g_w_tmp = nullptr;
  bool weights_in_ram = false;   // q8 matrices in pinned host RAM, copied to g_i8_tmp one at a time as they are used
  int8_t *g_i8_tmp = nullptr;
  std::vector<GpuLayer> g_layers;

  int g_cap_n = 0;
  std::vector<void *> gpu_scratch_allocs;
  float *g_x_res = nullptr;
  bf16 *g_pv = nullptr, *g_x0 = nullptr, *g_x1 = nullptr, *g_xn = nullptr;
  bf16 *g_qkv = nullptr, *g_o = nullptr, *g_mlp1 = nullptr, *g_mlp3 = nullptr;
  bf16 *g_merged = nullptr, *g_ad1 = nullptr, *g_out = nullptr;
  float *g_cos = nullptr, *g_sin = nullptr;

  struct CpuMat {
    bool is_q8 = false;
    std::vector<int8_t> w_i8;
    std::vector<float> s;
    std::vector<float> w_f32;
  };
  struct CpuLayer {
    std::vector<float> attn_norm, ffn_norm;
    CpuMat qkv, wo, w1, w2, w3;
  };
  std::vector<float> h_patch_w, h_ln_pre_w, h_pre_proj_norm;
  std::vector<float> h_merger_w, h_ad_in_w, h_ad_out_w, h_w_tmp;
  std::vector<CpuLayer> h_layers;

  template <class T>
  T *gpu_alloc(size_t count, std::vector<void *> &track, bool count_vram = true) {
    const size_t bytes = count * sizeof(T);
    void *p = sycl::aligned_alloc_device(64, bytes, gpu_q->get_device(), gpu_q->get_context());
    if (!p) vfail("Card 0 GPU allocation failed (" + std::to_string(bytes) + " bytes)");
    track.push_back(p);
    if (count_vram) stats.gpu_bytes += bytes;
    return static_cast<T *>(p);
  }

  void free_gpu_scratch() {
    if (!gpu_q) return;
    gpu_q->wait();
    for (void *p : gpu_scratch_allocs) sycl::free(p, gpu_q->get_context());
    gpu_scratch_allocs.clear();
    g_cap_n = 0;
  }

  ~Impl() {
    if (gpu_q) {
      gpu_q->wait();
      for (void *p : gpu_scratch_allocs) sycl::free(p, gpu_q->get_context());
      for (void *p : gpu_weight_allocs) sycl::free(p, gpu_q->get_context());
    }
  }

  void ensure_gpu_scratch(int n) {
    if (n <= g_cap_n) return;
    free_gpu_scratch();
    const int m = (n + 3) / 4;
    const int H = cfg.hidden, I = cfg.intermediate, T = cfg.text_hidden;
    const int Pdim = cfg.patch_dim(), half = cfg.head_dim() / 2;
    g_x_res = gpu_alloc<float>(static_cast<size_t>(n) * H, gpu_scratch_allocs, false);
    g_pv = gpu_alloc<bf16>(static_cast<size_t>(n) * Pdim, gpu_scratch_allocs, false);
    g_x0 = gpu_alloc<bf16>(static_cast<size_t>(n) * H, gpu_scratch_allocs, false);
    g_x1 = gpu_alloc<bf16>(static_cast<size_t>(n) * H, gpu_scratch_allocs, false);
    g_xn = gpu_alloc<bf16>(static_cast<size_t>(n) * H, gpu_scratch_allocs, false);
    g_qkv = gpu_alloc<bf16>(static_cast<size_t>(n) * 3 * H, gpu_scratch_allocs, false);
    g_o = gpu_alloc<bf16>(static_cast<size_t>(n) * H, gpu_scratch_allocs, false);
    g_mlp1 = gpu_alloc<bf16>(static_cast<size_t>(n) * I, gpu_scratch_allocs, false);
    g_mlp3 = gpu_alloc<bf16>(static_cast<size_t>(n) * I, gpu_scratch_allocs, false);
    g_merged = gpu_alloc<bf16>(static_cast<size_t>(m) * 4 * H, gpu_scratch_allocs, false);
    g_ad1 = gpu_alloc<bf16>(static_cast<size_t>(m) * T, gpu_scratch_allocs, false);
    g_out = gpu_alloc<bf16>(static_cast<size_t>(m) * T, gpu_scratch_allocs, false);
    g_cos = gpu_alloc<float>(static_cast<size_t>(n) * half, gpu_scratch_allocs, false);
    g_sin = gpu_alloc<float>(static_cast<size_t>(n) * half, gpu_scratch_allocs, false);
    g_cap_n = n;
    // The scratch is Card-0 VRAM the engine sized for (PixtralConfig::scratch_bytes, passed as card0_later_gib), but
    // it was allocated with count_vram = false, so the ready line under-reported it by up to ~1.75 GiB.
    stats.gpu_bytes += static_cast<size_t>(n) * (static_cast<size_t>(H) * (4 + 2 * 4 + 2 * 3 + 2) +
                                                 static_cast<size_t>(I) * 2 * 2 + static_cast<size_t>(Pdim) * 2 +
                                                 static_cast<size_t>(T) + static_cast<size_t>(half) * 4 * 2);
  }

  void load_pack(const std::string &pack_dir) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string cfg_path = (fs::path(pack_dir) / "vision_config.json").string();
    cfg = load_pixtral_config(cfg_path);
    const std::string st_path = (fs::path(pack_dir) / ("pixtral_vision_q8g" + std::to_string(cfg.group) + ".safetensors")).string();
    stats.cpu_offload = cpu_offload;
    stats.layers = cfg.layers;

    model::ShardInfo shard;
    const auto tensors = model::read_safetensors_header(st_path, &shard);
    std::unordered_map<std::string, model::TensorInfo> tmap;
    tmap.reserve(tensors.size());
    for (const auto &ti : tensors) tmap.emplace(ti.name, ti);

    std::ifstream ifs(st_path, std::ios::binary);
    if (!ifs) vfail("cannot open " + st_path);

    auto read_raw = [&](const std::string &name, std::vector<uint8_t> &buf) -> const model::TensorInfo & {
      auto it = tmap.find(name);
      if (it == tmap.end()) vfail("missing tensor  + name +  in " + st_path);
      const auto &ti = it->second;
      buf.resize(ti.bytes);
      ifs.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
      ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(ti.bytes));
      if (!ifs) vfail("short read on tensor  + name + ");
      return ti;
    };

    auto bf16_bytes_to_f32 = [](const std::vector<uint8_t> &raw, std::vector<float> &out) {
      const size_t n = raw.size() / 2;
      out.resize(n);
      const uint16_t *p = reinterpret_cast<const uint16_t *>(raw.data());
      for (size_t i = 0; i < n; ++i) out[i] = kernels::bf16_value(p[i]);
    };

    std::vector<uint8_t> tmp;
    if (cpu_offload) {
      auto read_f32 = [&](const std::string &name, std::vector<float> &dst) {
        const auto &ti = read_raw(name, tmp);
        if (ti.dtype == model::DType::f32) {
          dst.resize(tmp.size() / 4);
          std::memcpy(dst.data(), tmp.data(), tmp.size());
        } else if (ti.dtype == model::DType::bf16) {
          bf16_bytes_to_f32(tmp, dst);
        } else {
          vfail("unexpected dtype for " + name);
        }
        stats.host_bytes += dst.size() * sizeof(float);
      };
      auto read_mat = [&](const std::string &prefix, CpuMat &m) {
        const auto &ti = read_raw(prefix + ".weight", tmp);
        if (ti.dtype == model::DType::i8) {
          m.is_q8 = true;
          m.w_i8.resize(tmp.size());
          std::memcpy(m.w_i8.data(), tmp.data(), tmp.size());
          stats.host_bytes += m.w_i8.size();
          read_f32(prefix + ".scale", m.s);
          ++stats.q8_modules;
        } else if (ti.dtype == model::DType::bf16) {
          m.is_q8 = false;
          bf16_bytes_to_f32(tmp, m.w_f32);
          stats.host_bytes += m.w_f32.size() * sizeof(float);
          ++stats.bf16_modules;
        } else {
          vfail("unexpected weight dtype for " + prefix);
        }
      };

      read_f32("patch_conv.weight", h_patch_w);
      read_f32("ln_pre.weight", h_ln_pre_w);
      read_f32("pre_mm_projector_norm.weight", h_pre_proj_norm);
      read_f32("patch_merger.merging_layer.weight", h_merger_w);
      read_f32("vision_language_adapter.w_in.weight", h_ad_in_w);
      read_f32("vision_language_adapter.w_out.weight", h_ad_out_w);

      h_layers.resize(static_cast<size_t>(cfg.layers));
      for (int l = 0; l < cfg.layers; ++l) {
        const std::string p = "layers." + std::to_string(l);
        auto &L = h_layers[static_cast<size_t>(l)];
        read_f32(p + ".attention_norm.weight", L.attn_norm);
        read_f32(p + ".ffn_norm.weight", L.ffn_norm);
        read_mat(p + ".attention.qkv", L.qkv);
        read_mat(p + ".attention.wo", L.wo);
        read_mat(p + ".feed_forward.w1", L.w1);
        read_mat(p + ".feed_forward.w2", L.w2);
        read_mat(p + ".feed_forward.w3", L.w3);
      }
      const size_t max_w = static_cast<size_t>(std::max(3 * cfg.hidden, cfg.intermediate)) * cfg.hidden;
      h_w_tmp.resize(max_w);
      stats.host_bytes += max_w * sizeof(float);
    } else {
      if (!gpu_q) vfail("GPU vision mode requires Card 0 SYCL queue");
      auto upload_bf16 = [&](const std::string &name) -> bf16 * {
        const auto &ti = read_raw(name, tmp);
        if (ti.dtype != model::DType::bf16) vfail("expected BF16 for " + name);
        bf16 *d = gpu_alloc<bf16>(tmp.size() / 2, gpu_weight_allocs);
        gpu_q->memcpy(d, tmp.data(), tmp.size()).wait();
        return d;
      };
      auto upload_f32 = [&](const std::string &name) -> float * {
        const auto &ti = read_raw(name, tmp);
        if (ti.dtype != model::DType::f32) vfail("expected F32 for " + name);
        float *d = gpu_alloc<float>(tmp.size() / 4, gpu_weight_allocs);
        gpu_q->memcpy(d, tmp.data(), tmp.size()).wait();
        return d;
      };
      auto upload_mat = [&](const std::string &prefix, GpuMat &m) {
        const auto &ti = read_raw(prefix + ".weight", tmp);
        if (ti.dtype == model::DType::i8) {
          m.is_q8 = true;
          if (weights_in_ram) {
            m.w_i8 = static_cast<int8_t *>(sycl::aligned_alloc_host(64, tmp.size(), gpu_q->get_context()));
            if (!m.w_i8) vfail("pinned host allocation failed (" + std::to_string(tmp.size()) + " bytes)");
            gpu_weight_allocs.push_back(m.w_i8);
            std::memcpy(m.w_i8, tmp.data(), tmp.size());
            stats.host_bytes += tmp.size();
          } else {
            m.w_i8 = gpu_alloc<int8_t>(tmp.size(), gpu_weight_allocs);
            gpu_q->memcpy(m.w_i8, tmp.data(), tmp.size()).wait();
          }
          m.s = upload_f32(prefix + ".scale");
          ++stats.q8_modules;
        } else if (ti.dtype == model::DType::bf16) {
          m.is_q8 = false;
          m.w_bf16 = gpu_alloc<bf16>(tmp.size() / 2, gpu_weight_allocs);
          gpu_q->memcpy(m.w_bf16, tmp.data(), tmp.size()).wait();
          ++stats.bf16_modules;
        } else {
          vfail("unexpected GPU weight dtype for " + prefix);
        }
      };

      g_patch_w = upload_bf16("patch_conv.weight");
      g_ln_pre_w = upload_f32("ln_pre.weight");
      g_pre_proj_norm = upload_f32("pre_mm_projector_norm.weight");
      g_merger_w = upload_bf16("patch_merger.merging_layer.weight");
      g_ad_in_w = upload_bf16("vision_language_adapter.w_in.weight");
      g_ad_out_w = upload_bf16("vision_language_adapter.w_out.weight");

      g_layers.resize(static_cast<size_t>(cfg.layers));
      for (int l = 0; l < cfg.layers; ++l) {
        const std::string p = "layers." + std::to_string(l);
        auto &L = g_layers[static_cast<size_t>(l)];
        L.attn_norm = upload_f32(p + ".attention_norm.weight");
        L.ffn_norm = upload_f32(p + ".ffn_norm.weight");
        upload_mat(p + ".attention.qkv", L.qkv);
        upload_mat(p + ".attention.wo", L.wo);
        upload_mat(p + ".feed_forward.w1", L.w1);
        upload_mat(p + ".feed_forward.w2", L.w2);
        upload_mat(p + ".feed_forward.w3", L.w3);
      }

      const float scale_val = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim()));
      g_scale = gpu_alloc<float>(1, gpu_weight_allocs);
      gpu_q->memcpy(g_scale, &scale_val, sizeof(float)).wait();
      const size_t max_w = static_cast<size_t>(std::max(3 * cfg.hidden, cfg.intermediate)) * cfg.hidden;
      g_w_tmp = gpu_alloc<bf16>(max_w, gpu_weight_allocs);
      if (weights_in_ram) g_i8_tmp = gpu_alloc<int8_t>(max_w, gpu_weight_allocs);
    }

    stats.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  const bf16 *gpu_resolve_mat(const GpuMat &m, int n, int k) {
    if (!m.is_q8) return m.w_bf16;
    // g_w_tmp is ONE shared buffer: every q8 matrix of a layer is dequantised into it in turn. The consumer GEMM is
    // submitted on the same queue, but the *next* gpu_resolve_mat overwrites g_w_tmp, so the previous GEMM must have
    // finished reading it first. Without this wait the GEMM can read half-dequantised weights (garbage decode) and
    // the dequant kernel can write a buffer under concurrent read (GPU page fault on both cards, issue #167).
    gpu_q->wait_and_throw();
    const int8_t *w = m.w_i8;
    if (weights_in_ram) {
      // Waited on: the queue need not be in order, and the dequant must not read a half-copied matrix.
      gpu_q->memcpy(g_i8_tmp, m.w_i8, static_cast<size_t>(n) * k).wait_and_throw();
      w = g_i8_tmp;
    }
    gpu_dequant_s8_to_bf16(*gpu_q, n, k, cfg.group, w, m.s, g_w_tmp);
    return g_w_tmp;
  }

  const float *cpu_resolve_mat(const CpuMat &m, int n, int k) {
    if (!m.is_q8) return m.w_f32.data();
    cpu_dequant_s8_to_f32(n, k, cfg.group, m.w_i8.data(), m.s.data(), h_w_tmp.data(), threads);
    return h_w_tmp.data();
  }

  void run_gpu(const std::vector<float> &pv_f32, int ht, int wt,
               const std::vector<float> &cos_v, const std::vector<float> &sin_v,
               std::vector<uint16_t> &out_bf16) {
    sycl::queue &q = *gpu_q;
    const int gh = ht * 2, gw = wt * 2;
    const int N = gh * gw, M = ht * wt;
    const int H = cfg.hidden, I = cfg.intermediate, T = cfg.text_hidden;
    const int Pdim = cfg.patch_dim(), heads = cfg.heads, hd = cfg.head_dim();
    ensure_gpu_scratch(N);

    std::vector<uint16_t> pv_bf16(pv_f32.size());
    for (size_t i = 0; i < pv_f32.size(); ++i) pv_bf16[i] = kernels::bf16_bits(pv_f32[i]);
    q.memcpy(g_pv, pv_bf16.data(), pv_bf16.size() * 2);
    q.memcpy(g_cos, cos_v.data(), cos_v.size() * sizeof(float));
    q.memcpy(g_sin, sin_v.data(), sin_v.size() * sizeof(float));

    // 1. patch_conv + ln_pre into FP32 residual stream g_x_res
    kernels::vit_linear(q, N, H, Pdim, g_pv, Pdim, g_patch_w, nullptr, kernels::VitAct::none, nullptr, g_x1, H);
    gpu_rmsnorm<bf16, float>(q, N, H, g_x1, g_ln_pre_w, cfg.norm_eps, g_x_res);

    // 2. 30 Pixtral transformer layers (FP32 residual stream, full bidirectional SDPA + SwiGLU)
    for (int l = 0; l < cfg.layers; ++l) {
      const auto &L = g_layers[static_cast<size_t>(l)];
      gpu_rmsnorm<float, bf16>(q, N, H, g_x_res, L.attn_norm, cfg.norm_eps, g_xn);
      const bf16 *wqkv = gpu_resolve_mat(L.qkv, 3 * H, H);
      kernels::vit_linear(q, N, 3 * H, H, g_xn, H, wqkv, nullptr, kernels::VitAct::none, nullptr, g_qkv, 3 * H);
      kernels::vit_rope(q, N, heads, hd, g_cos, g_sin, g_qkv);
      kernels::vit_attention(q, N, heads, hd, g_qkv, g_scale, g_o);
      const bf16 *wwo = gpu_resolve_mat(L.wo, H, H);
      kernels::vit_linear(q, N, H, H, g_o, H, wwo, nullptr, kernels::VitAct::none, nullptr, g_x1, H);
      gpu_add_bf16_to_f32(q, static_cast<size_t>(N) * H, g_x_res, g_x1);

      gpu_rmsnorm<float, bf16>(q, N, H, g_x_res, L.ffn_norm, cfg.norm_eps, g_xn);
      const bf16 *ww1 = gpu_resolve_mat(L.w1, I, H);
      kernels::vit_linear(q, N, I, H, g_xn, H, ww1, nullptr, kernels::VitAct::none, nullptr, g_mlp1, I);
      const bf16 *ww3 = gpu_resolve_mat(L.w3, I, H);
      kernels::vit_linear(q, N, I, H, g_xn, H, ww3, nullptr, kernels::VitAct::none, nullptr, g_mlp3, I);
      gpu_swiglu_inplace_bf16(q, static_cast<size_t>(N) * I, g_mlp1, g_mlp3);
      const bf16 *ww2 = gpu_resolve_mat(L.w2, H, I);
      kernels::vit_linear(q, N, H, I, g_mlp1, I, ww2, nullptr, kernels::VitAct::none, nullptr, g_x1, H);
      gpu_add_bf16_to_f32(q, static_cast<size_t>(N) * H, g_x_res, g_x1);
    }

    // 3. pre_mm_projector_norm -> 2x2 channel-major patch_merger -> adapter (GELU tanh)
    gpu_rmsnorm<float, bf16>(q, N, H, g_x_res, g_pre_proj_norm, cfg.norm_eps, g_x1);
    gpu_patch_merge_2x2_bf16(q, ht, wt, H, g_x1, g_merged);
    kernels::vit_linear(q, M, H, 4 * H, g_merged, 4 * H, g_merger_w, nullptr, kernels::VitAct::none, nullptr, g_x0, H);
    kernels::vit_linear(q, M, T, H, g_x0, H, g_ad_in_w, nullptr, kernels::VitAct::gelu_tanh, nullptr, g_ad1, T);
    kernels::vit_linear(q, M, T, T, g_ad1, T, g_ad_out_w, nullptr, kernels::VitAct::none, nullptr, g_out, T);

    out_bf16.resize(static_cast<size_t>(M) * T);
    q.memcpy(out_bf16.data(), g_out, out_bf16.size() * 2).wait();
    // Drain the whole Card-0 queue before returning. The vision tower submits ~200 kernels per image onto the queue
    // the decode engine also replays its step graphs on; oneAPI 2026.2's Level Zero v1 adapter appends whatever is
    // still queued to a graph's wait list and never clears it, so each replay waits on one more event and the driver
    // eventually aborts (SIGABRT in linear_stream.h:90) with a bcs engine reset on both cards. Same workaround as
    // src/arch/muse/engine_model.cpp:3546.
    q.wait_and_throw();
  }

  void run_cpu(const std::vector<float> &pv_f32, int ht, int wt,
               const std::vector<float> &cos_v, const std::vector<float> &sin_v,
               std::vector<uint16_t> &out_bf16) {
    const int gh = ht * 2, gw = wt * 2;
    const int N = gh * gw, M = ht * wt;
    const int H = cfg.hidden, I = cfg.intermediate, T = cfg.text_hidden;
    const int Pdim = cfg.patch_dim(), heads = cfg.heads, hd = cfg.head_dim();
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int nt = std::max(1, threads);

    std::vector<float> x0(static_cast<size_t>(N) * H);
    std::vector<float> x1(static_cast<size_t>(N) * H);
    std::vector<float> xn(static_cast<size_t>(N) * H);
    std::vector<float> qkv(static_cast<size_t>(N) * 3 * H);
    std::vector<float> o(static_cast<size_t>(N) * H);
    std::vector<float> mlp1(static_cast<size_t>(N) * I);
    std::vector<float> mlp3(static_cast<size_t>(N) * I);

    // 1. patch_conv + ln_pre
    kernels::vit_linear_cpu(N, H, Pdim, pv_f32.data(), Pdim, h_patch_w.data(), nullptr, kernels::VitAct::none, nullptr, x1.data(), H);
    cpu_rmsnorm(N, H, x1.data(), h_ln_pre_w.data(), cfg.norm_eps, x0.data(), nt);

    // 2. 30 Pixtral transformer layers
    for (int l = 0; l < cfg.layers; ++l) {
      const auto &L = h_layers[static_cast<size_t>(l)];
      cpu_rmsnorm(N, H, x0.data(), L.attn_norm.data(), cfg.norm_eps, xn.data(), nt);
      const float *wqkv = cpu_resolve_mat(L.qkv, 3 * H, H);
      kernels::vit_linear_cpu(N, 3 * H, H, xn.data(), H, wqkv, nullptr, kernels::VitAct::none, nullptr, qkv.data(), 3 * H);
      cpu_rope_inplace(N, heads, hd, cos_v.data(), sin_v.data(), qkv.data(), nt);
      cpu_attention_full(N, heads, hd, qkv.data(), scale, o.data(), nt);
      const float *wwo = cpu_resolve_mat(L.wo, H, H);
      kernels::vit_linear_cpu(N, H, H, o.data(), H, wwo, nullptr, kernels::VitAct::none, x0.data(), x1.data(), H);

      cpu_rmsnorm(N, H, x1.data(), L.ffn_norm.data(), cfg.norm_eps, xn.data(), nt);
      const float *ww1 = cpu_resolve_mat(L.w1, I, H);
      kernels::vit_linear_cpu(N, I, H, xn.data(), H, ww1, nullptr, kernels::VitAct::none, nullptr, mlp1.data(), I);
      const float *ww3 = cpu_resolve_mat(L.w3, I, H);
      kernels::vit_linear_cpu(N, I, H, xn.data(), H, ww3, nullptr, kernels::VitAct::none, nullptr, mlp3.data(), I);
      cpu_swiglu_inplace(N, I, mlp1.data(), mlp3.data(), nt);
      const float *ww2 = cpu_resolve_mat(L.w2, H, I);
      kernels::vit_linear_cpu(N, H, I, mlp1.data(), I, ww2, nullptr, kernels::VitAct::none, x1.data(), x0.data(), H);
    }

    // 3. pre_mm_projector_norm -> 2x2 patch_merger -> adapter (GELU tanh)
    cpu_rmsnorm(N, H, x0.data(), h_pre_proj_norm.data(), cfg.norm_eps, x1.data(), nt);
    std::vector<float> merged(static_cast<size_t>(M) * 4 * H);
    cpu_patch_merge_2x2(ht, wt, H, x1.data(), merged.data(), nt);
    std::vector<float> pm(static_cast<size_t>(M) * H);
    kernels::vit_linear_cpu(M, H, 4 * H, merged.data(), 4 * H, h_merger_w.data(), nullptr, kernels::VitAct::none, nullptr, pm.data(), H);
    std::vector<float> ad1(static_cast<size_t>(M) * T);
    kernels::vit_linear_cpu(M, T, H, pm.data(), H, h_ad_in_w.data(), nullptr, kernels::VitAct::gelu_tanh, nullptr, ad1.data(), T);
    std::vector<float> out_f32(static_cast<size_t>(M) * T);
    kernels::vit_linear_cpu(M, T, T, ad1.data(), T, h_ad_out_w.data(), nullptr, kernels::VitAct::none, nullptr, out_f32.data(), T);

    out_bf16.resize(out_f32.size());
    for (size_t i = 0; i < out_f32.size(); ++i) out_bf16[i] = kernels::bf16_bits(out_f32[i]);
  }
};

PixtralVisionEncoder::PixtralVisionEncoder(sycl::queue *card0_q, const std::string &pack_dir, bool cpu_offload, int threads)
    : impl_(std::make_unique<Impl>()) {
  impl_->gpu_q = cpu_offload ? nullptr : card0_q;
  impl_->cpu_offload = cpu_offload;
  impl_->weights_in_ram = !cpu_offload && pixtral_weights_in_ram();
  impl_->threads = std::max(1, threads);
  impl_->load_pack(pack_dir);
}

PixtralVisionEncoder::~PixtralVisionEncoder() = default;

const PixtralConfig &PixtralVisionEncoder::config() const { return impl_->cfg; }
const PixtralStats &PixtralVisionEncoder::stats() const { return impl_->stats; }

bool PixtralVisionEncoder::encode_image(const util::Image &img, int64_t max_pixels, std::vector<uint16_t> &out_bf16,
                                        int &out_ht, int &out_wt, double &encode_ms, std::string &err) {
  if (img.w <= 0 || img.h <= 0 || img.rgb.size() != static_cast<size_t>(img.w) * img.h * 3) {
    err = "invalid RGB image buffer";
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  try {
    std::vector<float> pv;
    preprocess_pixtral(img, impl_->cfg, max_pixels, out_ht, out_wt, pv);
    std::vector<float> cos_v, sin_v;
    build_pixtral_rope_2d(out_ht * 2, out_wt * 2, impl_->cfg.head_dim(), impl_->cfg.rope_theta, cos_v, sin_v);
    std::lock_guard<std::mutex> lk(impl_->enc_mu);
    if (impl_->cpu_offload)
      impl_->run_cpu(pv, out_ht, out_wt, cos_v, sin_v, out_bf16);
    else
      impl_->run_gpu(pv, out_ht, out_wt, cos_v, sin_v, out_bf16);
    if (const char *dump = std::getenv("XEN_PIXTRAL_DUMP_EMB"); dump && *dump) {
      std::vector<float> f32(out_bf16.size());
      for (size_t i = 0; i < out_bf16.size(); ++i) f32[i] = kernels::bf16_value(out_bf16[i]);
      std::ofstream ofs(dump, std::ios::binary);
      if (ofs) ofs.write(reinterpret_cast<const char *>(f32.data()), static_cast<std::streamsize>(f32.size() * sizeof(float)));
    }
  } catch (const std::exception &e) {
    err = e.what();
    return false;
  }
  encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

// ---- PixtralVisionStore (Host-RAM embedding pool, 0 GPU VRAM) -------------------------------------------------------

struct PixtralVisionStore::AllocState {
  struct CachedEmb {
    std::vector<uint16_t> emb;
    int ht = 0;
    int wt = 0;
  };
  core::MediaEmbLruCache<CachedEmb> emb_cache;
  std::mutex mu;
  std::condition_variable cv;
  int64_t cap = 0;
  int64_t total_held = 0;
  std::unordered_map<uint64_t, int64_t> owner_held;
  std::vector<std::pair<int64_t, int64_t>> free_spans;

  int64_t try_alloc_locked(int64_t n, uint64_t owner) {
    for (size_t i = 0; i < free_spans.size(); ++i) {
      if (free_spans[i].second >= n) {
        const int64_t base = free_spans[i].first;
        free_spans[i].first += n;
        free_spans[i].second -= n;
        if (free_spans[i].second == 0) free_spans.erase(free_spans.begin() + static_cast<std::ptrdiff_t>(i));
        total_held += n;
        if (owner != 0) owner_held[owner] += n;
        return base;
      }
    }
    return -1;
  }

  void release(int64_t base, int64_t n, uint64_t owner) {
    std::lock_guard<std::mutex> lk(mu);
    total_held -= n;
    if (owner != 0) {
      auto it = owner_held.find(owner);
      if (it != owner_held.end()) {
        it->second -= n;
        if (it->second <= 0) owner_held.erase(it);
      }
    }
    auto pos = std::lower_bound(free_spans.begin(), free_spans.end(), base,
                                [](const auto &s, int64_t b) { return s.first < b; });
    auto ins = free_spans.insert(pos, {base, n});
    if (ins + 1 != free_spans.end() && ins->first + ins->second == (ins + 1)->first) {
      ins->second += (ins + 1)->second;
      free_spans.erase(ins + 1);
    }
    if (ins != free_spans.begin()) {
      auto prev = ins - 1;
      if (prev->first + prev->second == ins->first) {
        prev->second += ins->second;
        free_spans.erase(ins);
      }
    }
    cv.notify_all();
  }
};

PixtralVisionStore::PixtralVisionStore(std::unique_ptr<PixtralVisionEncoder> enc, int64_t vocab,
                                       int64_t max_pixels, int max_images)
    : enc_(std::move(enc)), vocab_(vocab), max_pixels_(max_pixels) {
  text_hidden_ = enc_->config().text_hidden;
  const int factor = enc_->config().merge_factor();
  const int64_t cap_pix = max_pixels > 0 ? max_pixels
                                         : static_cast<int64_t>(enc_->config().max_image_size) * enc_->config().max_image_size;
  const int64_t per_img = std::min<int64_t>(3025, std::max<int64_t>(1, (cap_pix + factor * factor - 1) / (static_cast<int64_t>(factor) * factor) + 128));
  cap_rows_ = std::max<int64_t>(per_img, static_cast<int64_t>(std::max(1, max_images)) * per_img);
  pool_.assign(static_cast<size_t>(cap_rows_) * text_hidden_, 0);
  alloc_ = std::make_shared<AllocState>();
  alloc_->cap = cap_rows_;
  alloc_->free_spans.push_back({0, cap_rows_});
}

PixtralVisionStore::~PixtralVisionStore() = default;

bool PixtralVisionStore::add_image(const util::Image &img, server::MediaHook::Tokens &out,
                                   int &status, std::string &err, uint64_t owner) {
  const core::MediaHash128 h = core::media_image_hash_128(
      img.rgb.data(), img.rgb.size(), img.w, img.h, "pixtral-emb-v1", max_pixels_);
  std::shared_ptr<const AllocState::CachedEmb> cached = alloc_->emb_cache.get(h);
  const bool cache_hit = (cached != nullptr);
  double ms = 0.0;
  if (!cached) {
    auto fresh = std::make_shared<AllocState::CachedEmb>();
    if (!enc_->encode_image(img, max_pixels_, fresh->emb, fresh->ht, fresh->wt, ms, err)) {
      status = 400;
      return false;
    }
    const int nm = fresh->ht * fresh->wt;
    if (nm <= 0 || nm > cap_rows_) {
      status = 400;
      err = "image produces " + std::to_string(nm) + " tokens, exceeding vision store capacity " + std::to_string(cap_rows_);
      return false;
    }
    alloc_->emb_cache.put(h, fresh, fresh->emb.size() * sizeof(uint16_t));
    cached = std::move(fresh);
  }
  const int ht = cached->ht, wt = cached->wt;
  const int n_merged = ht * wt;
  if (n_merged <= 0 || n_merged > cap_rows_) {
    status = 400;
    err = "image produces " + std::to_string(n_merged) + " tokens, exceeding vision store capacity " + std::to_string(cap_rows_);
    return false;
  }

  int64_t base_row = -1;
  {
    std::unique_lock<std::mutex> lk(alloc_->mu);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    for (;;) {
      base_row = alloc_->try_alloc_locked(n_merged, owner);
      if (base_row >= 0) break;
      const int64_t mine = (owner != 0 && alloc_->owner_held.count(owner)) ? alloc_->owner_held[owner] : 0;
      if (alloc_->total_held <= mine) break;
      if (alloc_->cv.wait_until(lk, deadline) == std::cv_status::timeout) break;
    }
  }
  if (base_row < 0) {
    status = 503;
    err = "vision store full (" + std::to_string(cap_rows_) + " rows busy); retry";
    return false;
  }

  std::memcpy(pool_.data() + static_cast<size_t>(base_row) * text_hidden_, cached->emb.data(),
              cached->emb.size() * sizeof(uint16_t));
  auto st = alloc_;
  out.lease = std::shared_ptr<void>(nullptr, [st, base_row, n_merged, owner](void *) {
    st->release(base_row, n_merged, owner);
  });
  out.base = vocab_ + base_row;
  out.count = n_merged;
  // Exact Tekken v15 / mistral_common 1.13.1 row layout:
  // each row: wt virtual [IMG] tokens + [IMG_BREAK] (12), final row ends with [IMG_END] (13).
  out.explicit_ids.clear();
  out.explicit_ids.reserve(static_cast<size_t>(ht) * (wt + 1));
  const auto &c = enc_->config();
  for (int r = 0; r < ht; ++r) {
    for (int col = 0; col < wt; ++col) {
      out.explicit_ids.push_back(static_cast<int32_t>(vocab_ + base_row + static_cast<int64_t>(r) * wt + col));
    }
    out.explicit_ids.push_back((r + 1 < ht) ? c.image_break_id : c.image_end_id);
  }

  if (cache_hit) {
    std::fprintf(stderr, "nemochonk vision: cache hit %dx%d -> %dx%d (%d img + %d breaks/end, 0.0 ms, ViT skipped)\n",
                 img.w, img.h, ht, wt, n_merged, ht);
  } else {
    std::fprintf(stderr, "nemochonk vision: encoded %dx%d -> %dx%d (%d img + %d breaks/end) in %.1f ms (%s)\n",
                 img.w, img.h, ht, wt, n_merged, ht, ms,
                 enc_->stats().cpu_offload ? "CPU offload" : "GPU card 0");
  }
  return true;
}

const uint16_t *PixtralVisionStore::row_ptr(int64_t row) const {
  if (row < 0 || row >= cap_rows_)
    vfail("vision row " + std::to_string(row) + " out of range 0.." + std::to_string(cap_rows_ - 1));
  return pool_.data() + static_cast<size_t>(row) * text_hidden_;
}

std::string resolve_vision_pack_dir(const std::string &vision_model_opt, const std::string &model_dir) {
  auto has_pack = [](const fs::path &d) {
    std::error_code ec;
    return fs::is_regular_file(d / "vision_config.json", ec) &&
           (fs::is_regular_file(d / "pixtral_vision_q8g128.safetensors", ec) ||
            fs::is_regular_file(d / "pixtral_vision_q8g64.safetensors", ec) ||
            fs::is_regular_file(d / "pixtral_vision_q8g32.safetensors", ec));
  };
  auto normalize_dir = [](const fs::path &p) -> fs::path {
    std::error_code ec;
    if (fs::is_regular_file(p, ec) || (!fs::is_directory(p, ec) && p.extension() == ".safetensors")) {
      const fs::path par = p.parent_path();
      return par.empty() ? fs::path(".") : par;
    }
    return p;
  };
  if (!vision_model_opt.empty()) {
    const fs::path dir = normalize_dir(fs::path(vision_model_opt));
    if (has_pack(dir)) return dir.string();
    vfail("--vision-model " + vision_model_opt + " does not contain pixtral_vision_q8g*.safetensors and vision_config.json");
  }
  if (const char *env = std::getenv("XEN_NEMO_VISION_MODEL"); env && *env) {
    const fs::path dir = normalize_dir(fs::path(env));
    if (has_pack(dir)) return dir.string();
    vfail("XEN_NEMO_VISION_MODEL=" + std::string(env) + " does not contain pixtral_vision_q8g*.safetensors and vision_config.json");
  }
  std::string md_clean = model_dir;
  while (md_clean.size() > 1 && (md_clean.back() == '/' || md_clean.back() == '\\')) md_clean.pop_back();
  fs::path md(md_clean);
  if (md.parent_path().empty()) {
    std::error_code ec;
    const fs::path abs_md = fs::absolute(md, ec);
    if (!ec && !abs_md.empty()) md = abs_md;
  }
  for (const fs::path &cand : {md / "vision-pack", md / "Vision-Q8", md,
                               md.parent_path() / "Vision-Q8", md.parent_path() / "vision-pack"}) {
    if (has_pack(cand)) return cand.string();
  }
  vfail("no Pixtral vision pack found; pass --vision-model DIR (or XEN_NEMO_VISION_MODEL)");
}

}  // namespace xenithium::arch::nemochonk
