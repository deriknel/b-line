// Xenithium · muse arch: Muse-Glimmer-1.5-30B Vision Encoder (GPU + zero-VRAM CPU offload),
// host-RAM VisionStore, and OpenAI / Anthropic MediaHook.
#include "xenithium/arch/muse/vision.hpp"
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
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::muse {
namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
namespace fs = std::filesystem;

[[noreturn]] void vfail(const std::string &msg) { throw std::runtime_error("muse vision: " + msg); }

// ---- JSON & Safetensors helpers -------------------------------------------------------------------------------------

VisionPackConfig load_vision_config(const std::string &path) {
  std::ifstream ifs(path);
  if (!ifs) vfail("cannot open " + path);
  std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  std::string jerr;
  json::Value root;
  if (!json::parse(raw, root, &jerr) || !root.is_object()) vfail("bad JSON in " + path + ": " + jerr);

  auto gi = [&](const char *k, int def) -> int {
    const json::Value *v = root.get(k);
    return (v && v->is_number()) ? static_cast<int>(std::llround(v->num)) : def;
  };
  auto gf = [&](const char *k, float def) -> float {
    const json::Value *v = root.get(k);
    return (v && v->is_number()) ? static_cast<float>(v->num) : def;
  };

  VisionPackConfig c;
  c.hidden = gi("hidden_size", 1536);
  c.intermediate = gi("intermediate_size", 8960);
  c.heads = gi("num_attention_heads", 16);
  c.layers = gi("num_hidden_layers", 50);
  c.patch_size = gi("patch_size", 14);
  c.patch_temporal = gi("patch_temporal", 2);
  c.merge_size = gi("merge_size", 2);
  c.pos_emb_h = gi("pos_emb_height", 32);
  c.pos_emb_w = gi("pos_emb_width", 32);
  c.ln_eps = gf("layer_norm_eps", 1e-5f);
  c.rope_theta = gf("rope_theta", 10000.0f);
  c.out_hidden = gi("out_hidden_size", 6144);
  c.projector_hidden = gi("projector_hidden_size", 4096);
  c.text_hidden = gi("text_hidden_size", 6656);
  c.text_rms_eps = gf("text_rms_norm_eps", 1e-5f);
  c.image_token_id = static_cast<int32_t>(gi("image_token_id", 200092));
  c.image_start_id = static_cast<int32_t>(gi("image_start_token_id", 200080));
  c.image_end_id = static_cast<int32_t>(gi("image_end_token_id", 200081));
  c.video_token_id = static_cast<int32_t>(gi("video_token_id", 200091));

  c.is_full_attn.assign(static_cast<size_t>(c.layers), 0);
  if (const json::Value *lt = root.get_array("layer_types")) {
    if (static_cast<int>(lt->arr.size()) != c.layers)
      vfail("vision_config.json layer_types length mismatch");
    for (int l = 0; l < c.layers; ++l) {
      if (lt->arr[static_cast<size_t>(l)].is_string() && lt->arr[static_cast<size_t>(l)].str == "full_attention")
        c.is_full_attn[static_cast<size_t>(l)] = 1;
    }
  } else {
    for (int l = 0; l < c.layers; ++l)
      c.is_full_attn[static_cast<size_t>(l)] = (((l + 1) % 4 == 0) || (l == c.layers - 1)) ? 1 : 0;
  }

  if (c.hidden <= 0 || c.heads <= 0 || (c.hidden % c.heads) != 0) vfail("invalid hidden/heads");
  if ((c.head_dim() % 4) != 0) vfail("head_dim must be divisible by 4 for 2D axial RoPE");
  if ((c.hidden % 128) != 0 || (c.intermediate % 128) != 0) vfail("hidden/intermediate must be divisible by 128 for g128 Q8");
  if (c.out_hidden != c.hidden * c.merge_size * c.merge_size) vfail("out_hidden must equal hidden * merge_size^2");
  if (c.pos_emb_h != c.pos_emb_w || c.pos_emb_h <= 0) vfail("pos_emb grid must be square and positive");
  return c;
}

// ---- Exact MuseGlimmerImageProcessor preprocessing ------------------------------------------------------------------

std::pair<int, int> muse_smart_resize(int height, int width, int factor, int max_tokens) {
  if (height <= 0 || width <= 0) vfail("empty image dimensions");
  double ideal_h = static_cast<double>(height) / factor;
  double ideal_w = static_cast<double>(width) / factor;
  const double ratio = ideal_h > 0.0 ? ideal_w / ideal_h : 1.0;
  if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
    ideal_h = std::sqrt(static_cast<double>(max_tokens) / ratio);
    ideal_w = ideal_h * ratio;
  }
  const int fh = static_cast<int>(std::floor(ideal_h));
  const int ch = static_cast<int>(std::ceil(ideal_h));
  const int fw = static_cast<int>(std::floor(ideal_w));
  const int cw = static_cast<int>(std::ceil(ideal_w));
  std::vector<std::pair<int, int>> cands;
  const int hs[2] = {fh, ch};
  const int ws[2] = {fw, cw};
  for (int ph : hs) {
    for (int pw : ws) {
      if (ph >= 1 && pw >= 1 && static_cast<int64_t>(ph) * pw <= max_tokens) {
        bool dup = false;
        for (const auto &p : cands)
          if (p.first == ph && p.second == pw) dup = true;
        if (!dup) cands.push_back({ph, pw});
      }
    }
  }
  if (cands.empty()) {
    cands.push_back({std::max(1, static_cast<int>(std::llround(ideal_h))),
                     std::max(1, static_cast<int>(std::llround(ideal_w)))});
  }
  const double target_r = static_cast<double>(height) / static_cast<double>(width);
  auto best = cands[0];
  double best_err = std::fabs(static_cast<double>(best.first) / best.second - target_r);
  for (size_t i = 1; i < cands.size(); ++i) {
    const double err = std::fabs(static_cast<double>(cands[i].first) / cands[i].second - target_r);
    if (err < best_err) best = cands[i], best_err = err;
  }
  return {best.first * factor, best.second * factor};
}

inline double sinc_pi(double x) {
  if (std::fabs(x) < 1e-12) return 1.0;
  const double px = 3.14159265358979323846 * x;
  return std::sin(px) / px;
}

inline double lanczos3(double x) {
  x = std::fabs(x);
  if (x >= 3.0) return 0.0;
  return sinc_pi(x) * sinc_pi(x / 3.0);
}

struct AxisFilter {
  std::vector<int> start;
  std::vector<int> len;
  std::vector<int> off;
  std::vector<float> weights;
};

AxisFilter build_lanczos3_filter(int src_n, int dst_n) {
  AxisFilter f;
  f.start.resize(static_cast<size_t>(dst_n));
  f.len.resize(static_cast<size_t>(dst_n));
  f.off.resize(static_cast<size_t>(dst_n));
  const double scale = static_cast<double>(src_n) / static_cast<double>(dst_n);
  const double fscale = std::max(1.0, scale);
  const double support = 3.0 * fscale;
  for (int i = 0; i < dst_n; ++i) {
    const double center = (static_cast<double>(i) + 0.5) * scale - 0.5;
    const int x0 = std::max(0, static_cast<int>(std::floor(center - support + 0.5)));
    const int x1 = std::min(src_n - 1, static_cast<int>(std::ceil(center + support - 0.5)));
    f.start[static_cast<size_t>(i)] = x0;
    f.off[static_cast<size_t>(i)] = static_cast<int>(f.weights.size());
    double sum = 0.0;
    for (int x = x0; x <= x1; ++x) {
      const double w = lanczos3((static_cast<double>(x) - center) / fscale);
      f.weights.push_back(static_cast<float>(w));
      sum += w;
    }
    const int cnt = x1 - x0 + 1;
    f.len[static_cast<size_t>(i)] = cnt;
    if (sum != 0.0) {
      const float inv = static_cast<float>(1.0 / sum);
      for (int k = 0; k < cnt; ++k) f.weights[static_cast<size_t>(f.off[static_cast<size_t>(i)] + k)] *= inv;
    } else if (cnt > 0) {
      f.weights[static_cast<size_t>(f.off[static_cast<size_t>(i)])] = 1.0f;
    }
  }
  return f;
}

// Separable Lanczos-3 resize -> normalized float RGB in [-1, 1] ([dst_h][dst_w][3]).
void resize_normalize_lanczos3(const util::Image &img, int dst_h, int dst_w, std::vector<float> &out) {
  const int sh = img.h, sw = img.w;
  out.resize(static_cast<size_t>(dst_h) * dst_w * 3);
  if (sh == dst_h && sw == dst_w) {
    const size_t n = static_cast<size_t>(sh) * sw * 3;
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(img.rgb[i]) * (2.0f / 255.0f) - 1.0f;
    return;
  }
  const AxisFilter fx = build_lanczos3_filter(sw, dst_w);
  const AxisFilter fy = build_lanczos3_filter(sh, dst_h);
  std::vector<float> tmp(static_cast<size_t>(sh) * dst_w * 3);
  for (int y = 0; y < sh; ++y) {
    const uint8_t *srow = img.rgb.data() + static_cast<size_t>(y) * sw * 3;
    float *drow = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
    for (int x = 0; x < dst_w; ++x) {
      const int x0 = fx.start[static_cast<size_t>(x)];
      const int cnt = fx.len[static_cast<size_t>(x)];
      const float *w = fx.weights.data() + fx.off[static_cast<size_t>(x)];
      float r = 0.f, g = 0.f, b = 0.f;
      for (int k = 0; k < cnt; ++k) {
        const uint8_t *p = srow + static_cast<size_t>(x0 + k) * 3;
        const float wk = w[k];
        r += wk * p[0];
        g += wk * p[1];
        b += wk * p[2];
      }
      drow[static_cast<size_t>(x) * 3 + 0] = r;
      drow[static_cast<size_t>(x) * 3 + 1] = g;
      drow[static_cast<size_t>(x) * 3 + 2] = b;
    }
  }
  for (int y = 0; y < dst_h; ++y) {
    const int y0 = fy.start[static_cast<size_t>(y)];
    const int cnt = fy.len[static_cast<size_t>(y)];
    const float *w = fy.weights.data() + fy.off[static_cast<size_t>(y)];
    float *drow = out.data() + static_cast<size_t>(y) * dst_w * 3;
    for (int x = 0; x < dst_w; ++x) {
      float r = 0.f, g = 0.f, b = 0.f;
      for (int k = 0; k < cnt; ++k) {
        const float *p = tmp.data() + (static_cast<size_t>(y0 + k) * dst_w + x) * 3;
        const float wk = w[k];
        r += wk * p[0];
        g += wk * p[1];
        b += wk * p[2];
      }
      r = std::clamp(r, 0.0f, 255.0f);
      g = std::clamp(g, 0.0f, 255.0f);
      b = std::clamp(b, 0.0f, 255.0f);
      drow[static_cast<size_t>(x) * 3 + 0] = r * (2.0f / 255.0f) - 1.0f;
      drow[static_cast<size_t>(x) * 3 + 1] = g * (2.0f / 255.0f) - 1.0f;
      drow[static_cast<size_t>(x) * 3 + 2] = b * (2.0f / 255.0f) - 1.0f;
    }
  }
}

struct GridPlan {
  int gh = 0, gw = 0, n_patches = 0, n_merged = 0;
  std::vector<int32_t> pos_idx;      // [N * 4]
  std::vector<float> pos_w_f32;      // [N * 4]
  std::vector<uint16_t> pos_w_bf16;  // [N * 4]
  std::vector<int32_t> win_idx;      // [N]
  std::vector<int32_t> inv_idx;      // [N]
  std::vector<int32_t> cu_win;       // [n_win + 1]
  std::vector<float> rope_cos;       // [N * (hd/2)]
  std::vector<float> rope_sin;       // [N * (hd/2)]
  std::vector<int32_t> shuf_idx;     // [N]
};

GridPlan build_grid_plan(const VisionPackConfig &cfg, int gh, int gw) {
  GridPlan g;
  g.gh = gh;
  g.gw = gw;
  g.n_patches = gh * gw;
  const int ms = cfg.merge_size;
  if ((gh % ms) != 0 || (gw % ms) != 0) vfail("grid dimensions must be multiples of merge_size");
  g.n_merged = (gh / ms) * (gw / ms);

  // 1. Bilinear pos_emb interpolation (align_corners=False, padding="zeros")
  const int side = cfg.pos_emb_h;
  auto axis_taps = [side](int idx, int size, int &t0, int &t1, float &w0, float &w1) {
    const float src = (static_cast<float>(idx) + 0.5f) * static_cast<float>(side) / static_cast<float>(size) - 0.5f;
    const float fl = std::floor(src);
    const int i0 = static_cast<int>(fl);
    const int i1 = i0 + 1;
    w1 = src - fl;
    w0 = 1.0f - w1;
    if (i0 < 0 || i0 >= side) w0 = 0.0f;
    if (i1 < 0 || i1 >= side) w1 = 0.0f;
    t0 = std::clamp(i0, 0, side - 1);
    t1 = std::clamp(i1, 0, side - 1);
  };
  g.pos_idx.resize(static_cast<size_t>(g.n_patches) * 4);
  g.pos_w_f32.resize(static_cast<size_t>(g.n_patches) * 4);
  g.pos_w_bf16.resize(static_cast<size_t>(g.n_patches) * 4);
  for (int r = 0; r < gh; ++r) {
    int th0, th1;
    float wh0, wh1;
    axis_taps(r, gh, th0, th1, wh0, wh1);
    for (int c = 0; c < gw; ++c) {
      int tw0, tw1;
      float ww0, ww1;
      axis_taps(c, gw, tw0, tw1, ww0, ww1);
      const size_t base = static_cast<size_t>(r * gw + c) * 4;
      const int32_t idxs[4] = {th0 * side + tw0, th0 * side + tw1, th1 * side + tw0, th1 * side + tw1};
      const float ws[4] = {wh0 * ww0, wh0 * ww1, wh1 * ww0, wh1 * ww1};
      for (int k = 0; k < 4; ++k) {
        g.pos_idx[base + k] = idxs[k];
        g.pos_w_f32[base + k] = ws[k];
        g.pos_w_bf16[base + k] = kernels::bf16_bits(ws[k]);
      }
    }
  }

  // 2. Window permutation (W_win = 32 patches)
  const int wwin = cfg.window_patches();
  const int nwh = (gh + wwin - 1) / wwin;
  const int nww = (gw + wwin - 1) / wwin;
  g.win_idx.reserve(static_cast<size_t>(g.n_patches));
  g.cu_win.push_back(0);
  for (int wh = 0; wh < nwh; ++wh) {
    for (int ww = 0; ww < nww; ++ww) {
      const int r0 = wh * wwin, r1 = std::min(gh, r0 + wwin);
      const int c0 = ww * wwin, c1 = std::min(gw, c0 + wwin);
      int cnt = 0;
      for (int r = r0; r < r1; ++r)
        for (int c = c0; c < c1; ++c) {
          g.win_idx.push_back(r * gw + c);
          ++cnt;
        }
      if (cnt > 0) g.cu_win.push_back(g.cu_win.back() + cnt);
    }
  }
  g.inv_idx.resize(static_cast<size_t>(g.n_patches));
  for (int i = 0; i < g.n_patches; ++i) g.inv_idx[static_cast<size_t>(g.win_idx[static_cast<size_t>(i)])] = i;

  // 3. 2D Axial RoPE (position_ids.flip(-1) + 1 -> (col+1, row+1), inv_freq over spatial_dim = hd/2)
  const int hd = cfg.head_dim();
  const int half = hd / 2;
  const int qtr = hd / 4;
  std::vector<double> inv_freq(static_cast<size_t>(qtr));
  for (int k = 0; k < qtr; ++k)
    inv_freq[static_cast<size_t>(k)] = 1.0 / std::pow(static_cast<double>(cfg.rope_theta), static_cast<double>(2 * k) / static_cast<double>(half));
  g.rope_cos.resize(static_cast<size_t>(g.n_patches) * half);
  g.rope_sin.resize(static_cast<size_t>(g.n_patches) * half);
  for (int i = 0; i < g.n_patches; ++i) {
    const int p = g.win_idx[static_cast<size_t>(i)];
    const double pr = static_cast<double>(p / gw) + 1.0;
    const double pc = static_cast<double>(p % gw) + 1.0;
    float *co = g.rope_cos.data() + static_cast<size_t>(i) * half;
    float *so = g.rope_sin.data() + static_cast<size_t>(i) * half;
    for (int k = 0; k < qtr; ++k) {
      const double a0 = pc * inv_freq[static_cast<size_t>(k)];
      const double a1 = pr * inv_freq[static_cast<size_t>(k)];
      co[k] = static_cast<float>(std::cos(a0));
      so[k] = static_cast<float>(std::sin(a0));
      co[qtr + k] = static_cast<float>(std::cos(a1));
      so[qtr + k] = static_cast<float>(std::sin(a1));
    }
  }

  // 4. Pixel shuffle index (groups each 2x2 block into 4 consecutive rows)
  g.shuf_idx.resize(static_cast<size_t>(g.n_patches));
  const int bh = gh / ms, bw = gw / ms;
  size_t out_i = 0;
  for (int br = 0; br < bh; ++br)
    for (int bc = 0; bc < bw; ++bc)
      for (int dr = 0; dr < ms; ++dr)
        for (int dc = 0; dc < ms; ++dc)
          g.shuf_idx[out_i++] = (br * ms + dr) * gw + (bc * ms + dc);

  return g;
}

// ---- GPU Helper SYCL Kernels (Muse Vision) --------------------------------------------------------------------------

class MuseVisDequantS8G128K;
class MuseVisGatherBf16K;
class MuseVisPixelShuffleK;
class MuseVisRmsNormK;

void gpu_dequant_s8_g128_to_bf16(sycl::queue &q, int n, int k, const int8_t *w_s8, const float *scales, bf16 *out) {
  const int groups = k / 128;
  const size_t total = static_cast<size_t>(n) * k;
  constexpr size_t kWg = 256;
  const size_t gsize = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MuseVisDequantS8G128K>(sycl::nd_range<1>(gsize, kWg), [=](sycl::nd_item<1> it) {
      const size_t idx = it.get_global_id(0);
      if (idx >= total) return;
      const int row = static_cast<int>(idx / k);
      const int col = static_cast<int>(idx - static_cast<size_t>(row) * k);
      const float s = scales[static_cast<size_t>(row) * groups + (col >> 7)];
      out[idx] = bf16(static_cast<float>(w_s8[idx]) * s);
    });
  });
}

void gpu_gather_rows_bf16(sycl::queue &q, int n, int d, const bf16 *src, const int32_t *idx, bf16 *dst) {
  const size_t total = static_cast<size_t>(n) * d;
  constexpr size_t kWg = 256;
  const size_t gsize = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MuseVisGatherBf16K>(sycl::nd_range<1>(gsize, kWg), [=](sycl::nd_item<1> it) {
      const size_t p = it.get_global_id(0);
      if (p >= total) return;
      const int row = static_cast<int>(p / d);
      const int col = static_cast<int>(p - static_cast<size_t>(row) * d);
      const int srow = idx[row];
      dst[p] = src[static_cast<size_t>(srow) * d + col];
    });
  });
}

// Dim-major 2x2 pixel shuffle: out[b, c * 4 + k] = src[shuf_idx[b * 4 + k], c]
void gpu_pixel_shuffle_2x2_bf16(sycl::queue &q, int m, int d, const bf16 *src, const int32_t *shuf_idx, bf16 *dst) {
  const size_t total = static_cast<size_t>(m) * d * 4;
  constexpr size_t kWg = 256;
  const size_t gsize = ((total + kWg - 1) / kWg) * kWg;
  q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MuseVisPixelShuffleK>(sycl::nd_range<1>(gsize, kWg), [=](sycl::nd_item<1> it) {
      const size_t p = it.get_global_id(0);
      if (p >= total) return;
      const int k = static_cast<int>(p & 3u);
      const size_t bc = p >> 2;
      const int b = static_cast<int>(bc / d);
      const int c = static_cast<int>(bc - static_cast<size_t>(b) * d);
      const int srow = shuf_idx[b * 4 + k];
      dst[p] = src[static_cast<size_t>(srow) * d + c];
    });
  });
}

// In-place weightless RMSNorm (perception_emb_norm): x[r, c] *= rsqrt(mean(x[r]^2) + eps)
void gpu_rmsnorm_weightless_bf16(sycl::queue &q, int m, int d, bf16 *x, float eps) {
  constexpr int kWg = 256;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(kWg), cgh);
    cgh.parallel_for<MuseVisRmsNormK>(sycl::nd_range<1>(static_cast<size_t>(m) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int row = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      bf16 *xr = x + static_cast<size_t>(row) * d;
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
      for (int c = tid; c < d; c += kWg) xr[c] = bf16(static_cast<float>(xr[c]) * inv);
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

void cpu_dequant_s8_g128_to_f32(int n, int k, const int8_t *w_s8, const float *scales, float *out, int nthreads) {
  const int groups = k / 128;
  cpu_parallel_for(n, nthreads, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const int8_t *wr = w_s8 + static_cast<size_t>(r) * k;
      const float *sr = scales + static_cast<size_t>(r) * groups;
      float *orow = out + static_cast<size_t>(r) * k;
      for (int g = 0; g < groups; ++g) {
        const float s = sr[g];
        const int base = g * 128;
        for (int j = 0; j < 128; ++j) orow[base + j] = static_cast<float>(wr[base + j]) * s;
      }
    }
  });
}

void cpu_layer_norm(int m, int d, const float *x, const float *gamma, const float *beta, float eps, float *y, int nthreads) {
  cpu_parallel_for(m, nthreads, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float *xr = x + static_cast<size_t>(r) * d;
      float *yr = y + static_cast<size_t>(r) * d;
      double sum = 0.0;
      for (int c = 0; c < d; ++c) sum += xr[c];
      const float mean = static_cast<float>(sum / d);
      double var = 0.0;
      for (int c = 0; c < d; ++c) {
        const float df = xr[c] - mean;
        var += static_cast<double>(df) * df;
      }
      const float rstd = 1.0f / std::sqrt(static_cast<float>(var / d) + eps);
      for (int c = 0; c < d; ++c) yr[c] = (xr[c] - mean) * rstd * gamma[c] + beta[c];
    }
  });
}

void cpu_rope_inplace(int n, int heads, int hd, const float *cs, const float *sn, float *qkv, int nthreads) {
  const int half = hd / 2;
  const int row_stride = 3 * heads * hd;
  cpu_parallel_for(n, nthreads, [&](int p0, int p1) {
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

// Bidirectional multi-head attention over [s0, s1) slice of qkv [N][3][H][hd] -> o [N][H][hd]
void cpu_attention_slice(int seq, int heads, int hd, const float *qkv_base, float scale, float *o_base, int nthreads) {
  const int d = heads * hd;
  const int qkv_stride = 3 * d;
  // Parallelize over (head, query_row)
  const int total_jobs = heads * seq;
  cpu_parallel_for(total_jobs, nthreads, [&](int j0, int j1) {
    std::vector<float> scores(static_cast<size_t>(seq));
    for (int job = j0; job < j1; ++job) {
      const int h = job / seq;
      const int qi = job - h * seq;
      const float *q = qkv_base + static_cast<size_t>(qi) * qkv_stride + static_cast<size_t>(h) * hd;
      float mx = -std::numeric_limits<float>::infinity();
      for (int ki = 0; ki < seq; ++ki) {
        const float *k = qkv_base + static_cast<size_t>(ki) * qkv_stride + d + static_cast<size_t>(h) * hd;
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
      float *out = o_base + static_cast<size_t>(qi) * d + static_cast<size_t>(h) * hd;
      std::memset(out, 0, static_cast<size_t>(hd) * sizeof(float));
      for (int ki = 0; ki < seq; ++ki) {
        const float p = scores[static_cast<size_t>(ki)] * inv;
        const float *v = qkv_base + static_cast<size_t>(ki) * qkv_stride + 2 * d + static_cast<size_t>(h) * hd;
        for (int c = 0; c < hd; ++c) out[c] += p * v[c];
      }
    }
  });
}

}  // namespace

// ---- MuseVisionEncoder::Impl ----------------------------------------------------------------------------------------

struct MuseVisionEncoder::Impl {
  VisionPackConfig cfg;
  VisionStats stats;
  Fabric *fab = nullptr;
  bool cpu_offload = false;
  int threads = 16;
  std::mutex enc_mu;

  // Host weights (used in CPU offload mode; released after GPU upload in GPU mode)
  struct CpuQ8Mat {
    std::vector<int8_t> w;
    std::vector<float> s;
    std::vector<float> b;
  };
  struct CpuLayer {
    std::vector<float> n1_w, n1_b, n2_w, n2_b;
    CpuQ8Mat qkv, proj, fc1, fc2;
  };
  std::vector<float> h_patch_w, h_pos_table, h_ln_pre_w, h_ln_pre_b, h_ln_post_w, h_ln_post_b;
  std::vector<float> h_ad1_w, h_ad2_w, h_proj_w;
  std::vector<CpuLayer> h_layers;
  std::vector<float> h_w_tmp;  // reusable [8960 * 1536] dequant scratch in CPU mode

  // GPU weights & scratch (Card 0 only; untouched when cpu_offload == true)
  struct GpuQ8Mat {
    int8_t *w = nullptr;
    float *s = nullptr;
    bf16 *b = nullptr;
  };
  struct GpuLayer {
    float *n1_w = nullptr, *n1_b = nullptr, *n2_w = nullptr, *n2_b = nullptr;
    GpuQ8Mat qkv, proj, fc1, fc2;
  };
  bf16 *g_patch_w = nullptr, *g_pos_table = nullptr;
  float *g_ln_pre_w = nullptr, *g_ln_pre_b = nullptr, *g_ln_post_w = nullptr, *g_ln_post_b = nullptr;
  bf16 *g_ad1_w = nullptr, *g_ad2_w = nullptr, *g_proj_w = nullptr;
  bf16 *g_w_tmp = nullptr;
  float *g_attn_scale = nullptr;
  std::vector<GpuLayer> g_layers;
  std::vector<void *> gpu_weight_allocs;

  // Dynamic GPU activation scratch (grown on demand, freed in ~Impl)
  int scratch_n = 0;
  int scratch_m = 0;
  bf16 *g_pv = nullptr, *g_x0 = nullptr, *g_x1 = nullptr, *g_xn = nullptr;
  bf16 *g_qkv = nullptr, *g_o = nullptr, *g_mlp = nullptr;
  bf16 *g_shuf = nullptr, *g_ad1 = nullptr, *g_ad2 = nullptr, *g_out = nullptr;
  bf16 *g_pos_w = nullptr;
  int32_t *g_pos_idx = nullptr, *g_win_idx = nullptr, *g_inv_idx = nullptr, *g_shuf_idx = nullptr;
  float *g_cos = nullptr, *g_sin = nullptr;
  std::vector<void *> gpu_scratch_allocs;
  // The encoder's own in-order queue on card 0. Pictures are encoded on the HTTP thread while the engine thread
  // records its step graph on compute(0): work submitted to that queue in between would be recorded into the graph
  // and replayed with every later step, on scratch that a larger picture has freed by then (page fault, device lost).
  std::unique_ptr<sycl::queue> vis_q;

  template <class T>
  T *gpu_alloc(size_t count, std::vector<void *> &track) {
    sycl::queue &q = *vis_q;
    T *p = sycl::malloc_device<T>(count, q);
    if (!p) vfail("sycl::malloc_device failed (" + std::to_string(count * sizeof(T)) + " bytes)");
    track.push_back(p);
    stats.gpu_bytes += count * sizeof(T);
    return p;
  }

  void free_gpu_scratch() {
    if (!vis_q || gpu_scratch_allocs.empty()) return;
    sycl::queue &q = *vis_q;
    q.wait();
    for (void *p : gpu_scratch_allocs) sycl::free(p, q);
    gpu_scratch_allocs.clear();
    scratch_n = 0;
    scratch_m = 0;
  }

  void ensure_gpu_scratch(int n, int m) {
    if (n <= scratch_n && m <= scratch_m) return;
    free_gpu_scratch();
    const int sn = std::max(n, 1024);
    const int sm = std::max(m, sn / (cfg.merge_size * cfg.merge_size));
    const int H = cfg.hidden, I = cfg.intermediate, half = cfg.head_dim() / 2;
    g_pv = gpu_alloc<bf16>(static_cast<size_t>(sn) * cfg.patch_dim(), gpu_scratch_allocs);
    g_x0 = gpu_alloc<bf16>(static_cast<size_t>(sn) * H, gpu_scratch_allocs);
    g_x1 = gpu_alloc<bf16>(static_cast<size_t>(sn) * H, gpu_scratch_allocs);
    g_xn = gpu_alloc<bf16>(static_cast<size_t>(sn) * H, gpu_scratch_allocs);
    g_qkv = gpu_alloc<bf16>(static_cast<size_t>(sn) * 3 * H, gpu_scratch_allocs);
    g_o = gpu_alloc<bf16>(static_cast<size_t>(sn) * H, gpu_scratch_allocs);
    g_mlp = gpu_alloc<bf16>(static_cast<size_t>(sn) * I, gpu_scratch_allocs);
    g_shuf = gpu_alloc<bf16>(static_cast<size_t>(sm) * cfg.out_hidden, gpu_scratch_allocs);
    g_ad1 = gpu_alloc<bf16>(static_cast<size_t>(sm) * cfg.projector_hidden, gpu_scratch_allocs);
    g_ad2 = gpu_alloc<bf16>(static_cast<size_t>(sm) * cfg.projector_hidden, gpu_scratch_allocs);
    g_out = gpu_alloc<bf16>(static_cast<size_t>(sm) * cfg.text_hidden, gpu_scratch_allocs);
    g_pos_w = gpu_alloc<bf16>(static_cast<size_t>(sn) * 4, gpu_scratch_allocs);
    g_pos_idx = gpu_alloc<int32_t>(static_cast<size_t>(sn) * 4, gpu_scratch_allocs);
    g_win_idx = gpu_alloc<int32_t>(static_cast<size_t>(sn), gpu_scratch_allocs);
    g_inv_idx = gpu_alloc<int32_t>(static_cast<size_t>(sn), gpu_scratch_allocs);
    g_shuf_idx = gpu_alloc<int32_t>(static_cast<size_t>(sn), gpu_scratch_allocs);
    g_cos = gpu_alloc<float>(static_cast<size_t>(sn) * half, gpu_scratch_allocs);
    g_sin = gpu_alloc<float>(static_cast<size_t>(sn) * half, gpu_scratch_allocs);
    scratch_n = sn;
    scratch_m = sm;
  }

  ~Impl() {
    free_gpu_scratch();
    if (vis_q && !gpu_weight_allocs.empty()) {
      sycl::queue &q = *vis_q;
      q.wait();
      for (void *p : gpu_weight_allocs) sycl::free(p, q);
      gpu_weight_allocs.clear();
    }
  }

  void load_pack(const std::string &pack_dir) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string cfg_path = (fs::path(pack_dir) / "vision_config.json").string();
    const std::string st_path = (fs::path(pack_dir) / "muse_vision_q8g128.safetensors").string();
    cfg = load_vision_config(cfg_path);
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
      if (it == tmap.end()) vfail("missing tensor '" + name + "' in " + st_path);
      const auto &ti = it->second;
      buf.resize(ti.bytes);
      ifs.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
      ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(ti.bytes));
      if (!ifs) vfail("short read on tensor '" + name + "'");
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
      auto read_q8 = [&](const std::string &prefix, CpuQ8Mat &m) {
        read_raw(prefix + ".weight", tmp);
        m.w.resize(tmp.size());
        std::memcpy(m.w.data(), tmp.data(), tmp.size());
        stats.host_bytes += m.w.size();
        read_f32(prefix + ".scale", m.s);
        read_f32(prefix + ".bias", m.b);
      };
      read_f32("patch_embedding.weight", h_patch_w);
      read_f32("position_embedding_table.weight", h_pos_table);
      read_f32("ln_pre.weight", h_ln_pre_w);
      read_f32("ln_pre.bias", h_ln_pre_b);
      read_f32("ln_post.weight", h_ln_post_w);
      read_f32("ln_post.bias", h_ln_post_b);
      read_f32("adapter.fc1.weight", h_ad1_w);
      read_f32("adapter.fc2.weight", h_ad2_w);
      read_f32("projection.weight", h_proj_w);

      h_layers.resize(static_cast<size_t>(cfg.layers));
      for (int l = 0; l < cfg.layers; ++l) {
        const std::string p = "layers." + std::to_string(l);
        auto &L = h_layers[static_cast<size_t>(l)];
        read_f32(p + ".norm1.weight", L.n1_w);
        read_f32(p + ".norm1.bias", L.n1_b);
        read_f32(p + ".norm2.weight", L.n2_w);
        read_f32(p + ".norm2.bias", L.n2_b);
        read_q8(p + ".attn.qkv", L.qkv);
        read_q8(p + ".attn.proj", L.proj);
        read_q8(p + ".mlp.fc1", L.fc1);
        read_q8(p + ".mlp.fc2", L.fc2);
      }
      const size_t max_w = static_cast<size_t>(std::max(3 * cfg.hidden, cfg.intermediate)) * cfg.hidden;
      h_w_tmp.resize(max_w);
      stats.host_bytes += max_w * sizeof(float);
    } else {
      if (!fab) vfail("GPU vision mode requires a valid Fabric");
      sycl::queue &eq = fab->compute(0);
      vis_q = std::make_unique<sycl::queue>(eq.get_context(), eq.get_device(), sycl::property::queue::in_order{});
      sycl::queue &q = *vis_q;
      auto upload_bf16 = [&](const std::string &name) -> bf16 * {
        const auto &ti = read_raw(name, tmp);
        if (ti.dtype != model::DType::bf16) vfail("expected BF16 for " + name);
        bf16 *d = gpu_alloc<bf16>(tmp.size() / 2, gpu_weight_allocs);
        q.memcpy(d, tmp.data(), tmp.size()).wait();
        return d;
      };
      auto upload_f32 = [&](const std::string &name) -> float * {
        const auto &ti = read_raw(name, tmp);
        if (ti.dtype != model::DType::f32) vfail("expected F32 for " + name);
        float *d = gpu_alloc<float>(tmp.size() / 4, gpu_weight_allocs);
        q.memcpy(d, tmp.data(), tmp.size()).wait();
        return d;
      };
      auto upload_q8 = [&](const std::string &prefix, GpuQ8Mat &m) {
        const auto &tw = read_raw(prefix + ".weight", tmp);
        if (tw.dtype != model::DType::i8) vfail("expected I8 for " + prefix + ".weight");
        m.w = gpu_alloc<int8_t>(tmp.size(), gpu_weight_allocs);
        q.memcpy(m.w, tmp.data(), tmp.size()).wait();
        m.s = upload_f32(prefix + ".scale");
        m.b = upload_bf16(prefix + ".bias");
      };

      g_patch_w = upload_bf16("patch_embedding.weight");
      g_pos_table = upload_bf16("position_embedding_table.weight");
      g_ln_pre_w = upload_f32("ln_pre.weight");
      g_ln_pre_b = upload_f32("ln_pre.bias");
      g_ln_post_w = upload_f32("ln_post.weight");
      g_ln_post_b = upload_f32("ln_post.bias");
      g_ad1_w = upload_bf16("adapter.fc1.weight");
      g_ad2_w = upload_bf16("adapter.fc2.weight");
      g_proj_w = upload_bf16("projection.weight");

      g_layers.resize(static_cast<size_t>(cfg.layers));
      for (int l = 0; l < cfg.layers; ++l) {
        const std::string p = "layers." + std::to_string(l);
        auto &L = g_layers[static_cast<size_t>(l)];
        L.n1_w = upload_f32(p + ".norm1.weight");
        L.n1_b = upload_f32(p + ".norm1.bias");
        L.n2_w = upload_f32(p + ".norm2.weight");
        L.n2_b = upload_f32(p + ".norm2.bias");
        upload_q8(p + ".attn.qkv", L.qkv);
        upload_q8(p + ".attn.proj", L.proj);
        upload_q8(p + ".mlp.fc1", L.fc1);
        upload_q8(p + ".mlp.fc2", L.fc2);
      }

      const size_t max_w = static_cast<size_t>(std::max(3 * cfg.hidden, cfg.intermediate)) * cfg.hidden;
      g_w_tmp = gpu_alloc<bf16>(max_w, gpu_weight_allocs);
      g_attn_scale = gpu_alloc<float>(1, gpu_weight_allocs);
      const float sc = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim()));
      q.memcpy(g_attn_scale, &sc, sizeof(float)).wait();
    }
    stats.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  void run_gpu(const float *pv_f32, const GridPlan &g, std::vector<uint16_t> &out_bf16) {
    const int N = g.n_patches, M = g.n_merged;
    const int H = cfg.hidden, I = cfg.intermediate, Pdim = cfg.patch_dim();
    const int heads = cfg.heads, hd = cfg.head_dim();
    ensure_gpu_scratch(N, M);
    sycl::queue &q = *vis_q;

    std::vector<uint16_t> pv_bf16(static_cast<size_t>(N) * Pdim);
    for (size_t i = 0; i < pv_bf16.size(); ++i) pv_bf16[i] = kernels::bf16_bits(pv_f32[i]);

    q.memcpy(g_pv, pv_bf16.data(), pv_bf16.size() * 2);
    q.memcpy(g_pos_idx, g.pos_idx.data(), g.pos_idx.size() * 4);
    q.memcpy(g_pos_w, g.pos_w_bf16.data(), g.pos_w_bf16.size() * 2);
    q.memcpy(g_win_idx, g.win_idx.data(), g.win_idx.size() * 4);
    q.memcpy(g_inv_idx, g.inv_idx.data(), g.inv_idx.size() * 4);
    q.memcpy(g_shuf_idx, g.shuf_idx.data(), g.shuf_idx.size() * 4);
    q.memcpy(g_cos, g.rope_cos.data(), g.rope_cos.size() * 4);
    q.memcpy(g_sin, g.rope_sin.data(), g.rope_sin.size() * 4);

    // Patch embed + pos_emb + ln_pre + window permute
    kernels::vit_linear(q, N, H, Pdim, g_pv, Pdim, g_patch_w, nullptr, kernels::VitAct::none, nullptr, g_x0, H);
    kernels::vit_pos_add(q, N, H, g_pos_table, g_pos_idx, g_pos_w, g_x0);
    kernels::vit_layer_norm(q, N, H, g_x0, g_ln_pre_w, g_ln_pre_b, cfg.ln_eps, g_x1);
    gpu_gather_rows_bf16(q, N, H, g_x1, g_win_idx, g_x0);

    for (int l = 0; l < cfg.layers; ++l) {
      const auto &L = g_layers[static_cast<size_t>(l)];
      kernels::vit_layer_norm(q, N, H, g_x0, L.n1_w, L.n1_b, cfg.ln_eps, g_xn);
      gpu_dequant_s8_g128_to_bf16(q, 3 * H, H, L.qkv.w, L.qkv.s, g_w_tmp);
      kernels::vit_linear(q, N, 3 * H, H, g_xn, H, g_w_tmp, L.qkv.b, kernels::VitAct::none, nullptr, g_qkv, 3 * H);
      kernels::vit_rope(q, N, heads, hd, g_cos, g_sin, g_qkv);
      if (cfg.is_full_attn[static_cast<size_t>(l)]) {
        kernels::vit_attention(q, N, heads, hd, g_qkv, g_attn_scale, g_o);
      } else {
        for (size_t wi = 0; wi + 1 < g.cu_win.size(); ++wi) {
          const int s0 = g.cu_win[wi], s1 = g.cu_win[wi + 1];
          if (s1 > s0)
            kernels::vit_attention(q, s1 - s0, heads, hd, g_qkv + static_cast<size_t>(s0) * 3 * H, g_attn_scale,
                                   g_o + static_cast<size_t>(s0) * H);
        }
      }
      gpu_dequant_s8_g128_to_bf16(q, H, H, L.proj.w, L.proj.s, g_w_tmp);
      kernels::vit_linear(q, N, H, H, g_o, H, g_w_tmp, L.proj.b, kernels::VitAct::none, g_x0, g_x1, H);
      kernels::vit_layer_norm(q, N, H, g_x1, L.n2_w, L.n2_b, cfg.ln_eps, g_xn);
      gpu_dequant_s8_g128_to_bf16(q, I, H, L.fc1.w, L.fc1.s, g_w_tmp);
      kernels::vit_linear(q, N, I, H, g_xn, H, g_w_tmp, L.fc1.b, kernels::VitAct::gelu_erf, nullptr, g_mlp, I);
      gpu_dequant_s8_g128_to_bf16(q, H, I, L.fc2.w, L.fc2.s, g_w_tmp);
      kernels::vit_linear(q, N, H, I, g_mlp, I, g_w_tmp, L.fc2.b, kernels::VitAct::none, g_x1, g_x0, H);
    }

    // Unpermute + ln_post + dim-major 2x2 pixel_shuffle + adapter + projection + perception_emb_norm
    gpu_gather_rows_bf16(q, N, H, g_x0, g_inv_idx, g_x1);
    kernels::vit_layer_norm(q, N, H, g_x1, g_ln_post_w, g_ln_post_b, cfg.ln_eps, g_x0);
    gpu_pixel_shuffle_2x2_bf16(q, M, H, g_x0, g_shuf_idx, g_shuf);
    kernels::vit_linear(q, M, cfg.projector_hidden, cfg.out_hidden, g_shuf, cfg.out_hidden, g_ad1_w, nullptr,
                        kernels::VitAct::gelu_erf, nullptr, g_ad1, cfg.projector_hidden);
    kernels::vit_linear(q, M, cfg.projector_hidden, cfg.projector_hidden, g_ad1, cfg.projector_hidden, g_ad2_w, nullptr,
                        kernels::VitAct::gelu_erf, nullptr, g_ad2, cfg.projector_hidden);
    kernels::vit_linear(q, M, cfg.text_hidden, cfg.projector_hidden, g_ad2, cfg.projector_hidden, g_proj_w, nullptr,
                        kernels::VitAct::none, nullptr, g_out, cfg.text_hidden);
    gpu_rmsnorm_weightless_bf16(q, M, cfg.text_hidden, g_out, cfg.text_rms_eps);

    out_bf16.resize(static_cast<size_t>(M) * cfg.text_hidden);
    q.memcpy(out_bf16.data(), g_out, out_bf16.size() * 2).wait();
  }

  void run_cpu(const float *pv_f32, const GridPlan &g, std::vector<uint16_t> &out_bf16) {
    const int N = g.n_patches, M = g.n_merged;
    const int H = cfg.hidden, I = cfg.intermediate, Pdim = cfg.patch_dim();
    const int heads = cfg.heads, hd = cfg.head_dim();
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int nt = std::max(1, threads);

    std::vector<float> x0(static_cast<size_t>(N) * H);
    std::vector<float> x1(static_cast<size_t>(N) * H);
    std::vector<float> xn(static_cast<size_t>(N) * H);
    std::vector<float> qkv(static_cast<size_t>(N) * 3 * H);
    std::vector<float> o(static_cast<size_t>(N) * H);
    std::vector<float> mlp(static_cast<size_t>(N) * I);

    // 1. Patch embedding + bilinear pos_emb
    kernels::vit_linear_cpu(N, H, Pdim, pv_f32, Pdim, h_patch_w.data(), nullptr, kernels::VitAct::none, nullptr, x0.data(), H);
    cpu_parallel_for(N, nt, [&](int p0, int p1) {
      for (int p = p0; p < p1; ++p) {
        float *xr = x0.data() + static_cast<size_t>(p) * H;
        const int32_t *idx = g.pos_idx.data() + static_cast<size_t>(p) * 4;
        const float *w = g.pos_w_f32.data() + static_cast<size_t>(p) * 4;
        for (int k = 0; k < 4; ++k) {
          const float wk = w[k];
          if (wk == 0.0f) continue;
          const float *tr = h_pos_table.data() + static_cast<size_t>(idx[k]) * H;
          for (int c = 0; c < H; ++c) xr[c] += tr[c] * wk;
        }
      }
    });

    // 2. ln_pre + window permute
    cpu_layer_norm(N, H, x0.data(), h_ln_pre_w.data(), h_ln_pre_b.data(), cfg.ln_eps, x1.data(), nt);
    cpu_parallel_for(N, nt, [&](int i0, int i1) {
      for (int i = i0; i < i1; ++i)
        std::memcpy(x0.data() + static_cast<size_t>(i) * H,
                    x1.data() + static_cast<size_t>(g.win_idx[static_cast<size_t>(i)]) * H,
                    static_cast<size_t>(H) * sizeof(float));
    });

    // 3. 50 Vision encoder layers
    for (int l = 0; l < cfg.layers; ++l) {
      const auto &L = h_layers[static_cast<size_t>(l)];
      cpu_layer_norm(N, H, x0.data(), L.n1_w.data(), L.n1_b.data(), cfg.ln_eps, xn.data(), nt);
      cpu_dequant_s8_g128_to_f32(3 * H, H, L.qkv.w.data(), L.qkv.s.data(), h_w_tmp.data(), nt);
      kernels::vit_linear_cpu(N, 3 * H, H, xn.data(), H, h_w_tmp.data(), L.qkv.b.data(), kernels::VitAct::none, nullptr, qkv.data(), 3 * H);
      cpu_rope_inplace(N, heads, hd, g.rope_cos.data(), g.rope_sin.data(), qkv.data(), nt);
      if (cfg.is_full_attn[static_cast<size_t>(l)]) {
        cpu_attention_slice(N, heads, hd, qkv.data(), scale, o.data(), nt);
      } else {
        for (size_t wi = 0; wi + 1 < g.cu_win.size(); ++wi) {
          const int s0 = g.cu_win[wi], s1 = g.cu_win[wi + 1];
          if (s1 > s0)
            cpu_attention_slice(s1 - s0, heads, hd, qkv.data() + static_cast<size_t>(s0) * 3 * H, scale,
                                o.data() + static_cast<size_t>(s0) * H, nt);
        }
      }
      cpu_dequant_s8_g128_to_f32(H, H, L.proj.w.data(), L.proj.s.data(), h_w_tmp.data(), nt);
      kernels::vit_linear_cpu(N, H, H, o.data(), H, h_w_tmp.data(), L.proj.b.data(), kernels::VitAct::none, x0.data(), x1.data(), H);
      cpu_layer_norm(N, H, x1.data(), L.n2_w.data(), L.n2_b.data(), cfg.ln_eps, xn.data(), nt);
      cpu_dequant_s8_g128_to_f32(I, H, L.fc1.w.data(), L.fc1.s.data(), h_w_tmp.data(), nt);
      kernels::vit_linear_cpu(N, I, H, xn.data(), H, h_w_tmp.data(), L.fc1.b.data(), kernels::VitAct::gelu_erf, nullptr, mlp.data(), I);
      cpu_dequant_s8_g128_to_f32(H, I, L.fc2.w.data(), L.fc2.s.data(), h_w_tmp.data(), nt);
      kernels::vit_linear_cpu(N, H, I, mlp.data(), I, h_w_tmp.data(), L.fc2.b.data(), kernels::VitAct::none, x1.data(), x0.data(), H);
    }

    // 4. Unpermute + ln_post + dim-major 2x2 pixel shuffle
    cpu_parallel_for(N, nt, [&](int i0, int i1) {
      for (int i = i0; i < i1; ++i)
        std::memcpy(x1.data() + static_cast<size_t>(i) * H,
                    x0.data() + static_cast<size_t>(g.inv_idx[static_cast<size_t>(i)]) * H,
                    static_cast<size_t>(H) * sizeof(float));
    });
    cpu_layer_norm(N, H, x1.data(), h_ln_post_w.data(), h_ln_post_b.data(), cfg.ln_eps, x0.data(), nt);

    std::vector<float> shuf(static_cast<size_t>(M) * cfg.out_hidden);
    cpu_parallel_for(M, nt, [&](int b0, int b1) {
      for (int b = b0; b < b1; ++b) {
        const float *r0 = x0.data() + static_cast<size_t>(g.shuf_idx[static_cast<size_t>(b) * 4 + 0]) * H;
        const float *r1 = x0.data() + static_cast<size_t>(g.shuf_idx[static_cast<size_t>(b) * 4 + 1]) * H;
        const float *r2 = x0.data() + static_cast<size_t>(g.shuf_idx[static_cast<size_t>(b) * 4 + 2]) * H;
        const float *r3 = x0.data() + static_cast<size_t>(g.shuf_idx[static_cast<size_t>(b) * 4 + 3]) * H;
        float *dst = shuf.data() + static_cast<size_t>(b) * cfg.out_hidden;
        for (int c = 0; c < H; ++c) {
          dst[c * 4 + 0] = r0[c];
          dst[c * 4 + 1] = r1[c];
          dst[c * 4 + 2] = r2[c];
          dst[c * 4 + 3] = r3[c];
        }
      }
    });

    // 5. Adapter + projection + perception_emb_norm -> bf16
    std::vector<float> ad1(static_cast<size_t>(M) * cfg.projector_hidden);
    std::vector<float> ad2(static_cast<size_t>(M) * cfg.projector_hidden);
    std::vector<float> out_f(static_cast<size_t>(M) * cfg.text_hidden);
    kernels::vit_linear_cpu(M, cfg.projector_hidden, cfg.out_hidden, shuf.data(), cfg.out_hidden, h_ad1_w.data(), nullptr,
                            kernels::VitAct::gelu_erf, nullptr, ad1.data(), cfg.projector_hidden);
    kernels::vit_linear_cpu(M, cfg.projector_hidden, cfg.projector_hidden, ad1.data(), cfg.projector_hidden, h_ad2_w.data(), nullptr,
                            kernels::VitAct::gelu_erf, nullptr, ad2.data(), cfg.projector_hidden);
    kernels::vit_linear_cpu(M, cfg.text_hidden, cfg.projector_hidden, ad2.data(), cfg.projector_hidden, h_proj_w.data(), nullptr,
                            kernels::VitAct::none, nullptr, out_f.data(), cfg.text_hidden);

    out_bf16.resize(static_cast<size_t>(M) * cfg.text_hidden);
    const int TD = cfg.text_hidden;
    cpu_parallel_for(M, nt, [&](int r0, int r1) {
      for (int r = r0; r < r1; ++r) {
        const float *xr = out_f.data() + static_cast<size_t>(r) * TD;
        uint16_t *yr = out_bf16.data() + static_cast<size_t>(r) * TD;
        double ss = 0.0;
        for (int c = 0; c < TD; ++c) ss += static_cast<double>(xr[c]) * xr[c];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / TD) + cfg.text_rms_eps);
        for (int c = 0; c < TD; ++c) yr[c] = kernels::bf16_bits(xr[c] * inv);
      }
    });
  }
};

MuseVisionEncoder::MuseVisionEncoder(Fabric *fab, const std::string &pack_dir, bool cpu_offload, int threads)
    : impl_(std::make_unique<Impl>()) {
  impl_->fab = cpu_offload ? nullptr : fab;
  impl_->cpu_offload = cpu_offload;
  impl_->threads = std::max(1, threads);
  impl_->load_pack(pack_dir);
}

MuseVisionEncoder::~MuseVisionEncoder() = default;
const VisionPackConfig &MuseVisionEncoder::config() const { return impl_->cfg; }
const VisionStats &MuseVisionEncoder::stats() const { return impl_->stats; }

void MuseVisionEncoder::encode_patches(const float *pv, int gh, int gw, std::vector<uint16_t> &out_bf16, double &encode_ms) {
  std::lock_guard<std::mutex> lk(impl_->enc_mu);
  const auto t0 = std::chrono::steady_clock::now();
  const GridPlan plan = build_grid_plan(impl_->cfg, gh, gw);
  if (impl_->cpu_offload) impl_->run_cpu(pv, plan, out_bf16);
  else impl_->run_gpu(pv, plan, out_bf16);
  encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool MuseVisionEncoder::encode_image(const util::Image &img, int64_t max_pixels, std::vector<uint16_t> &out_bf16, int &n_merged,
                                     double &encode_ms, std::string &err) {
  if (img.w <= 0 || img.h <= 0 || img.rgb.size() < static_cast<size_t>(img.w) * img.h * 3) {
    err = "invalid image buffer";
    return false;
  }
  const auto &cfg = impl_->cfg;
  const int factor = cfg.patch_size * cfg.merge_size;  // 28
  const int64_t cap_from_px = std::max<int64_t>(1, max_pixels / (static_cast<int64_t>(factor) * factor));
  const int max_tokens = static_cast<int>(std::min<int64_t>(4096, cap_from_px));
  const auto [rh, rw] = muse_smart_resize(img.h, img.w, factor, max_tokens);
  const int gh = rh / cfg.patch_size;
  const int gw = rw / cfg.patch_size;
  const int N = gh * gw;
  const int P = cfg.patch_size;
  const int Pdim = cfg.patch_dim();  // 1176 = 2 * 3 * 14 * 14
  const int frame_dim = 3 * P * P;   // 588

  std::vector<float> norm_rgb;
  resize_normalize_lanczos3(img, rh, rw, norm_rgb);

  std::vector<float> pv(static_cast<size_t>(N) * Pdim);
  for (int pr = 0; pr < gh; ++pr) {
    for (int pc = 0; pc < gw; ++pc) {
      float *dst = pv.data() + static_cast<size_t>(pr * gw + pc) * Pdim;
      for (int c = 0; c < 3; ++c) {
        for (int dy = 0; dy < P; ++dy) {
          const int y = pr * P + dy;
          for (int dx = 0; dx < P; ++dx) {
            const int x = pc * P + dx;
            const float v = norm_rgb[(static_cast<size_t>(y) * rw + x) * 3 + c];
            const int off = c * P * P + dy * P + dx;
            dst[off] = v;
            dst[frame_dim + off] = v;
          }
        }
      }
    }
  }

  try {
    encode_patches(pv.data(), gh, gw, out_bf16, encode_ms);
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
  n_merged = (gh / cfg.merge_size) * (gw / cfg.merge_size);
  return true;
}

// ---- MuseVisionStore (Host-RAM ring, 0.00 GiB GPU VRAM) -------------------------------------------------------------

struct MuseVisionStore::AllocState {
  struct CachedEmb {
    std::vector<uint16_t> emb;
    int n_merged = 0;
  };
  core::MediaEmbLruCache<CachedEmb> emb_cache;
  std::mutex mu;
  std::condition_variable cv;
  int64_t cap = 0;
  int64_t total_held = 0;
  std::vector<std::pair<int64_t, int64_t>> free_spans;  // sorted non-overlapping [start, len)
  std::unordered_map<uint64_t, int64_t> owner_held;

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
    // Coalesce with next
    if (ins + 1 != free_spans.end() && ins->first + ins->second == (ins + 1)->first) {
      ins->second += (ins + 1)->second;
      free_spans.erase(ins + 1);
    }
    // Coalesce with prev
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

MuseVisionStore::MuseVisionStore(std::unique_ptr<MuseVisionEncoder> enc, int64_t vocab, int64_t max_pixels, int max_images)
    : enc_(std::move(enc)), vocab_(vocab), max_pixels_(max_pixels) {
  text_hidden_ = enc_->config().text_hidden;
  const int factor = enc_->config().patch_size * enc_->config().merge_size;
  const int64_t per_img = std::min<int64_t>(4096, std::max<int64_t>(1, max_pixels / (static_cast<int64_t>(factor) * factor)));
  cap_rows_ = std::max<int64_t>(per_img, static_cast<int64_t>(std::max(1, max_images)) * per_img);
  pool_.assign(static_cast<size_t>(cap_rows_) * text_hidden_, 0);
  alloc_ = std::make_shared<AllocState>();
  alloc_->cap = cap_rows_;
  alloc_->free_spans.push_back({0, cap_rows_});
}

MuseVisionStore::~MuseVisionStore() = default;

bool MuseVisionStore::add_image(const util::Image &img, server::MediaHook::Tokens &out, int &status, std::string &err, uint64_t owner) {
  const core::MediaHash128 h = core::media_image_hash_128(
      img.rgb.data(), img.rgb.size(), img.w, img.h, "muse-emb-v1", max_pixels_);
  std::shared_ptr<const AllocState::CachedEmb> cached = alloc_->emb_cache.get(h);
  const bool cache_hit = (cached != nullptr);
  double ms = 0.0;
  if (!cached) {
    auto fresh = std::make_shared<AllocState::CachedEmb>();
    if (!enc_->encode_image(img, max_pixels_, fresh->emb, fresh->n_merged, ms, err)) {
      status = 400;
      return false;
    }
    if (fresh->n_merged <= 0 || fresh->n_merged > cap_rows_) {
      status = 400;
      err = "image produces " + std::to_string(fresh->n_merged) + " tokens, exceeding vision store capacity " + std::to_string(cap_rows_);
      return false;
    }
    const size_t entry_bytes = fresh->emb.size() * sizeof(uint16_t);
    alloc_->emb_cache.put(h, fresh, entry_bytes);
    cached = std::move(fresh);
  }
  const int n_merged = cached->n_merged;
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
      if (alloc_->total_held <= mine) break;  // no other request to wait on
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
  if (cache_hit) {
    std::fprintf(stderr, "muse vision: cache hit %dx%d -> %d tokens (0.0 ms, ViT skipped)\n", img.w, img.h, n_merged);
  } else {
    std::fprintf(stderr, "muse vision: encoded %dx%d -> %d tokens in %.1f ms (%s)\n", img.w, img.h, n_merged, ms,
                 enc_->stats().cpu_offload ? "CPU offload" : "GPU card 0");
  }
  return true;
}

const uint16_t *MuseVisionStore::row_ptr(int64_t row) const {
  if (row < 0 || row >= cap_rows_) vfail("vision row " + std::to_string(row) + " out of range 0.." + std::to_string(cap_rows_ - 1));
  return pool_.data() + static_cast<size_t>(row) * text_hidden_;
}

std::string resolve_vision_pack_dir(const std::string &vision_model_opt, const std::string &model_dir) {
  auto has_pack = [](const fs::path &d) {
    std::error_code ec;
    return fs::is_regular_file(d / "muse_vision_q8g128.safetensors", ec) &&
           fs::is_regular_file(d / "vision_config.json", ec);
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
    vfail("--vision-model " + vision_model_opt + " does not contain muse_vision_q8g128.safetensors and vision_config.json");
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
  vfail("no Muse vision pack found; pass --vision-model DIR (or XEN_MUSE_VISION_MODEL) containing muse_vision_q8g128.safetensors");
}

}  // namespace xenithium::arch::muse
