// SPDX-License-Identifier: Apache-2.0
// B-Line · Native C++20/SYCL Qwen3-VL Vision Encoder for inclusionAI/Ling-3.3-flash.
#include "xenithium/vision/ling33_vision.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "xenithium/model/checkpoint.hpp"

namespace xenithium::vision {

namespace {

inline float bf16_to_f32(uint16_t b) noexcept {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float gelu_tanh_f32(float x) noexcept {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float x3 = x * x * x;
  return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x3)));
}

inline float gelu_erf_f32(float x) noexcept {
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

inline float cubic_weight(float x) noexcept {
  x = std::fabs(x);
  if (x <= 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
  if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
  return 0.0f;
}

void resize_bicubic_rgb(const uint8_t *src, int sw, int sh, int dw, int dh, std::vector<float> &dst_hwc) {
  dst_hwc.resize(static_cast<size_t>(dh) * static_cast<size_t>(dw) * 3u);
  const float scale_x = static_cast<float>(sw) / static_cast<float>(dw);
  const float scale_y = static_cast<float>(sh) / static_cast<float>(dh);
  for (int dy = 0; dy < dh; ++dy) {
    const float sy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
    const int iy = static_cast<int>(std::floor(sy));
    float wy[4];
    int yidx[4];
    for (int k = 0; k < 4; ++k) {
      yidx[k] = std::clamp(iy + k - 1, 0, sh - 1);
      wy[k] = cubic_weight(sy - static_cast<float>(iy + k - 1));
    }
    for (int dx = 0; dx < dw; ++dx) {
      const float sx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
      const int ix = static_cast<int>(std::floor(sx));
      float wx[4];
      int xidx[4];
      for (int k = 0; k < 4; ++k) {
        xidx[k] = std::clamp(ix + k - 1, 0, sw - 1);
        wx[k] = cubic_weight(sx - static_cast<float>(ix + k - 1));
      }
      float acc[3] = {0.0f, 0.0f, 0.0f};
      float wsum = 0.0f;
      for (int ky = 0; ky < 4; ++ky) {
        for (int kx = 0; kx < 4; ++kx) {
          const float w = wy[ky] * wx[kx];
          wsum += w;
          const uint8_t *p = src + (static_cast<size_t>(yidx[ky]) * static_cast<size_t>(sw) + static_cast<size_t>(xidx[kx])) * 3u;
          acc[0] += w * static_cast<float>(p[0]);
          acc[1] += w * static_cast<float>(p[1]);
          acc[2] += w * static_cast<float>(p[2]);
        }
      }
      const float inv = (wsum > 1e-8f) ? (1.0f / (wsum * 255.0f)) : (1.0f / 255.0f);
      float *out = dst_hwc.data() + (static_cast<size_t>(dy) * static_cast<size_t>(dw) + static_cast<size_t>(dx)) * 3u;
      out[0] = std::clamp(acc[0] * inv, 0.0f, 1.0f);
      out[1] = std::clamp(acc[1] * inv, 0.0f, 1.0f);
      out[2] = std::clamp(acc[2] * inv, 0.0f, 1.0f);
    }
  }
}

void load_vision_tensor_f32(const model::Checkpoint &ck, const std::string &name,
                            std::vector<float> &out, size_t expected_elems) {
  const model::TensorInfo *t = ck.find(name);
  if (!t) throw std::runtime_error("ling33_vision: missing tensor " + name);
  size_t elems = 1;
  for (int64_t d : t->shape) {
    if (d <= 0) throw std::runtime_error("ling33_vision: invalid dim in " + name);
    elems *= static_cast<size_t>(d);
  }
  if (expected_elems > 0 && elems != expected_elems) {
    throw std::runtime_error("ling33_vision: shape mismatch for " + name);
  }
  const std::string &shard_path = ck.shards().at(t->shard).path;
  std::ifstream f(shard_path, std::ios::binary);
  if (!f) throw std::runtime_error("ling33_vision: cannot open shard " + shard_path);
  f.seekg(static_cast<std::streamoff>(t->offset), std::ios::beg);
  out.resize(elems);
  if (t->dtype_str == "BF16") {
    std::vector<uint16_t> raw(elems);
    f.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(elems * 2u));
    if (!f) throw std::runtime_error("ling33_vision: short read on " + name);
    for (size_t i = 0; i < elems; ++i) out[i] = bf16_to_f32(raw[i]);
  } else if (t->dtype_str == "F32") {
    f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(elems * 4u));
    if (!f) throw std::runtime_error("ling33_vision: short read on " + name);
  } else if (t->dtype_str == "F16") {
    std::vector<uint16_t> raw(elems);
    f.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(elems * 2u));
    if (!f) throw std::runtime_error("ling33_vision: short read on " + name);
    for (size_t i = 0; i < elems; ++i) {
      sycl::half h = sycl::bit_cast<sycl::half>(raw[i]);
      out[i] = static_cast<float>(h);
    }
  } else {
    throw std::runtime_error("ling33_vision: unsupported dtype " + t->dtype_str + " for " + name);
  }
}

void parallel_for_i(int n, int n_threads, const std::function<void(int, int)> &fn) {
  if (n <= 0) return;
  const int nt = std::clamp(n_threads > 0 ? n_threads : 1, 1, std::max(1, n));
  if (nt == 1) {
    fn(0, n);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt));
  for (int t = 0; t < nt; ++t) {
    const int b = (n * t) / nt;
    const int e = (n * (t + 1)) / nt;
    if (b < e) pool.emplace_back([&, b, e]() { fn(b, e); });
  }
  for (auto &th : pool) th.join();
}

void cpu_layernorm(const float *x, const float *w, const float *b, float *y, int rows, int dim, float eps) {
  for (int r = 0; r < rows; ++r) {
    const float *xr = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
    float *yr = y + static_cast<size_t>(r) * static_cast<size_t>(dim);
    double mean = 0.0;
    for (int c = 0; c < dim; ++c) mean += static_cast<double>(xr[c]);
    mean /= static_cast<double>(dim);
    double var = 0.0;
    for (int c = 0; c < dim; ++c) {
      const double d = static_cast<double>(xr[c]) - mean;
      var += d * d;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(dim) + static_cast<double>(eps)));
    const float mf = static_cast<float>(mean);
    for (int c = 0; c < dim; ++c) {
      yr[c] = (xr[c] - mf) * inv * w[c] + b[c];
    }
  }
}

void cpu_linear_bias(const float *x, const float *w, const float *bias, float *y,
                     int rows, int out_dim, int in_dim, int n_threads) {
  parallel_for_i(out_dim, n_threads, [&](int o0, int o1) {
    for (int o = o0; o < o1; ++o) {
      const float *wo = w + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
      const float bo = bias ? bias[o] : 0.0f;
      for (int r = 0; r < rows; ++r) {
        const float *xr = x + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int c = 0;
        for (; c + 3 < in_dim; c += 4) {
          acc0 += xr[c + 0] * wo[c + 0];
          acc1 += xr[c + 1] * wo[c + 1];
          acc2 += xr[c + 2] * wo[c + 2];
          acc3 += xr[c + 3] * wo[c + 3];
        }
        float sum = (acc0 + acc1) + (acc2 + acc3);
        for (; c < in_dim; ++c) sum += xr[c] * wo[c];
        y[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] = sum + bo;
      }
    }
  });
}

// GPU matmul kernel (isolated single-device SYCL queue, compact 32B args)
struct Ling33VisLinearK;
struct VisLinearArgs {
  const float *x;
  const float *w;
  const float *b;
  float *y;
  int rows;
  int out_dim;
  int in_dim;
};
static_assert(sizeof(VisLinearArgs) <= 512, "VisLinearArgs <= 512 B");

void gpu_linear_bias(sycl::queue &q, const float *x_d, const float *w_d, const float *b_d, float *y_d,
                     int rows, int out_dim, int in_dim) {
  const VisLinearArgs a{x_d, w_d, b_d, y_d, rows, out_dim, in_dim};
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(out_dim);
  constexpr size_t kWg = 64;
  const size_t gs = ((total + kWg - 1u) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33VisLinearK>(
        sycl::nd_range<1>(sycl::range<1>(gs), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
          const size_t gid = it.get_global_id(0);
          const size_t lim = static_cast<size_t>(a.rows) * static_cast<size_t>(a.out_dim);
          if (gid >= lim) return;
          const int r = static_cast<int>(gid / static_cast<size_t>(a.out_dim));
          const int o = static_cast<int>(gid - static_cast<size_t>(r) * static_cast<size_t>(a.out_dim));
          const float *xr = a.x + static_cast<size_t>(r) * static_cast<size_t>(a.in_dim);
          const float *wo = a.w + static_cast<size_t>(o) * static_cast<size_t>(a.in_dim);
          float acc = a.b ? a.b[o] : 0.0f;
          for (int c = 0; c < a.in_dim; ++c) acc += xr[c] * wo[c];
          a.y[gid] = acc;
        });
  });
}

}  // namespace

Ling33GridPlan plan_ling33_image_grid(int width, int height, const Ling33VisionConfig &cfg,
                                      int64_t max_pixels_override) {
  if (width <= 0 || height <= 0) throw std::invalid_argument("plan_ling33_image_grid: invalid image dimensions");
  const int factor = cfg.factor();  // 32
  const int64_t max_px = (max_pixels_override > 0) ? max_pixels_override : cfg.max_pixels;
  const int64_t min_px = cfg.min_pixels;

  int h_bar = std::max(factor, static_cast<int>(std::llround(static_cast<double>(height) / factor)) * factor);
  int w_bar = std::max(factor, static_cast<int>(std::llround(static_cast<double>(width) / factor)) * factor);
  const int64_t cur_px = static_cast<int64_t>(h_bar) * static_cast<int64_t>(w_bar);
  if (cur_px > max_px) {
    const double beta = std::sqrt(static_cast<double>(height) * static_cast<double>(width) / static_cast<double>(max_px));
    h_bar = std::max(factor, static_cast<int>(std::floor(static_cast<double>(height) / beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int>(std::floor(static_cast<double>(width) / beta / factor)) * factor);
  } else if (cur_px < min_px) {
    const double beta = std::sqrt(static_cast<double>(min_px) / (static_cast<double>(height) * static_cast<double>(width)));
    h_bar = std::max(factor, static_cast<int>(std::ceil(static_cast<double>(height) * beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int>(std::ceil(static_cast<double>(width) * beta / factor)) * factor);
  }

  Ling33GridPlan p;
  p.resized_height = h_bar;
  p.resized_width = w_bar;
  p.grid_h = h_bar / cfg.patch_size;
  p.grid_w = w_bar / cfg.patch_size;
  p.merged_h = p.grid_h / cfg.spatial_merge_size;
  p.merged_w = p.grid_w / cfg.spatial_merge_size;
  return p;
}

void preprocess_ling33_image(const util::Image &img, const Ling33VisionConfig &cfg,
                             std::vector<float> &patches_f32, Ling33GridPlan &plan,
                             int64_t max_pixels_override) {
  plan = plan_ling33_image_grid(img.w, img.h, cfg, max_pixels_override);
  std::vector<float> hwc;
  resize_bicubic_rgb(img.rgb.data(), img.w, img.h, plan.resized_width, plan.resized_height, hwc);

  const int W = plan.resized_width;
  const int P = cfg.patch_size;          // 16
  const int M = cfg.spatial_merge_size;  // 2
  const int T = cfg.temporal_patch_size; // 2
  const int pdim = cfg.patch_dim();      // 1536
  const int N = plan.vit_patches();
  patches_f32.assign(static_cast<size_t>(N) * static_cast<size_t>(pdim), 0.0f);

  // Merge-ordered patches: (mh, mw, my, mx) -> [C=3, T=2 (duplicated), P=16, P=16]
  int pid = 0;
  for (int mh = 0; mh < plan.merged_h; ++mh) {
    for (int mw = 0; mw < plan.merged_w; ++mw) {
      for (int my = 0; my < M; ++my) {
        for (int mx = 0; mx < M; ++mx) {
          const int y0 = (mh * M + my) * P;
          const int x0 = (mw * M + mx) * P;
          float *dst = patches_f32.data() + static_cast<size_t>(pid++) * static_cast<size_t>(pdim);
          for (int c = 0; c < 3; ++c) {
            const float mean = cfg.mean[c];
            const float inv_std = 1.0f / cfg.std[c];
            for (int t = 0; t < T; ++t) {
              float *cdst = dst + (static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(t)) *
                                      static_cast<size_t>(P * P);
              for (int py = 0; py < P; ++py) {
                for (int px = 0; px < P; ++px) {
                  const float v = hwc[(static_cast<size_t>(y0 + py) * static_cast<size_t>(W) + static_cast<size_t>(x0 + px)) * 3u + static_cast<size_t>(c)];
                  cdst[py * P + px] = (v - mean) * inv_std;
                }
              }
            }
          }
        }
      }
    }
  }
}

void interpolate_ling33_pos_embed(const float *pos_table_f32, int grid_h, int grid_w,
                                  const Ling33VisionConfig &cfg, std::vector<float> &out_f32) {
  const int S = cfg.pos_edge();  // 48
  const int M = cfg.spatial_merge_size;
  const int H = cfg.hidden;
  if (grid_h <= 0 || grid_w <= 0 || (grid_h % M) != 0 || (grid_w % M) != 0) {
    throw std::invalid_argument("interpolate_ling33_pos_embed: grid dims must be positive multiples of merge_size");
  }
  const int N = grid_h * grid_w;
  out_f32.assign(static_cast<size_t>(N) * static_cast<size_t>(H), 0.0f);

  std::vector<float> h_idx(static_cast<size_t>(grid_h)), w_idx(static_cast<size_t>(grid_w));
  for (int i = 0; i < grid_h; ++i) {
    h_idx[static_cast<size_t>(i)] = (grid_h == 1) ? 0.0f : (static_cast<float>(S - 1) * static_cast<float>(i) / static_cast<float>(grid_h - 1));
  }
  for (int j = 0; j < grid_w; ++j) {
    w_idx[static_cast<size_t>(j)] = (grid_w == 1) ? 0.0f : (static_cast<float>(S - 1) * static_cast<float>(j) / static_cast<float>(grid_w - 1));
  }

  const int mh_n = grid_h / M;
  const int mw_n = grid_w / M;
  int pid = 0;
  for (int mh = 0; mh < mh_n; ++mh) {
    for (int mw = 0; mw < mw_n; ++mw) {
      for (int my = 0; my < M; ++my) {
        for (int mx = 0; mx < M; ++mx) {
          const float hy = h_idx[static_cast<size_t>(mh * M + my)];
          const float wx = w_idx[static_cast<size_t>(mw * M + mx)];
          const int hf = static_cast<int>(hy);
          const int wf = static_cast<int>(wx);
          const int hc = std::min(hf + 1, S - 1);
          const int wc = std::min(wf + 1, S - 1);
          const float dh = hy - static_cast<float>(hf);
          const float dw = wx - static_cast<float>(wf);
          const float w11 = dh * dw;
          const float w10 = dh - w11;
          const float w01 = dw - w11;
          const float w00 = 1.0f - dh - w01;

          const float *p00 = pos_table_f32 + static_cast<size_t>(hf * S + wf) * static_cast<size_t>(H);
          const float *p01 = pos_table_f32 + static_cast<size_t>(hf * S + wc) * static_cast<size_t>(H);
          const float *p10 = pos_table_f32 + static_cast<size_t>(hc * S + wf) * static_cast<size_t>(H);
          const float *p11 = pos_table_f32 + static_cast<size_t>(hc * S + wc) * static_cast<size_t>(H);
          float *dst = out_f32.data() + static_cast<size_t>(pid++) * static_cast<size_t>(H);
          for (int c = 0; c < H; ++c) {
            dst[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
          }
        }
      }
    }
  }
}

void build_ling33_2d_rope(int grid_h, int grid_w, const Ling33VisionConfig &cfg,
                          std::vector<float> &cos_out, std::vector<float> &sin_out) {
  const int M = cfg.spatial_merge_size;
  const int hd = cfg.head_dim();  // 72
  const int rdim = hd / 2;        // 36
  const int half_r = rdim / 2;    // 18
  const int N = grid_h * grid_w;
  cos_out.resize(static_cast<size_t>(N) * static_cast<size_t>(hd));
  sin_out.resize(static_cast<size_t>(N) * static_cast<size_t>(hd));

  std::vector<double> inv_f(static_cast<size_t>(half_r));
  for (int i = 0; i < half_r; ++i) {
    inv_f[static_cast<size_t>(i)] = 1.0 / std::pow(static_cast<double>(cfg.rope_theta), static_cast<double>(2 * i) / static_cast<double>(rdim));
  }

  const int mh_n = grid_h / M;
  const int mw_n = grid_w / M;
  int pid = 0;
  for (int mh = 0; mh < mh_n; ++mh) {
    for (int mw = 0; mw < mw_n; ++mw) {
      for (int my = 0; my < M; ++my) {
        for (int mx = 0; mx < M; ++mx) {
          const int hpos = mh * M + my;
          const int wpos = mw * M + mx;
          float *cd = cos_out.data() + static_cast<size_t>(pid) * static_cast<size_t>(hd);
          float *sd = sin_out.data() + static_cast<size_t>(pid) * static_cast<size_t>(hd);
          for (int i = 0; i < half_r; ++i) {
            const double ah = static_cast<double>(hpos) * inv_f[static_cast<size_t>(i)];
            const double aw = static_cast<double>(wpos) * inv_f[static_cast<size_t>(i)];
            const float ch = static_cast<float>(std::cos(ah));
            const float sh = static_cast<float>(std::sin(ah));
            const float cw = static_cast<float>(std::cos(aw));
            const float sw = static_cast<float>(std::sin(aw));
            cd[i] = ch;
            cd[half_r + i] = cw;
            cd[rdim + i] = ch;
            cd[rdim + half_r + i] = cw;
            sd[i] = sh;
            sd[half_r + i] = sw;
            sd[rdim + i] = sh;
            sd[rdim + half_r + i] = sw;
          }
          ++pid;
        }
      }
    }
  }
}

bool ling33_vision_enabled(int vision_flag, bool vision_explicit, int vision_cpu_flag) {
  if (vision_cpu_flag != 0) return true;
  if (vision_explicit) return vision_flag != 0;
  return vision_flag != 0;
}

std::string resolve_ling33_vision_path(const std::string &model_dir, const std::string &vision_opt) {
  namespace fs = std::filesystem;
  if (!vision_opt.empty()) {
    if (!fs::exists(vision_opt)) {
      throw std::runtime_error("--vision-model: path does not exist: " + vision_opt);
    }
    return vision_opt;
  }
  const fs::path md(model_dir);
  for (const char *cand : {"vision", "ling33_vision_bf16.safetensors", "ling33_vision.safetensors"}) {
    if (fs::exists(md / cand)) return (md / cand).string();
  }
  return model_dir;
}

struct Ling33VisionEncoder::Impl {
  struct BlockW {
    std::vector<float> norm1_w, norm1_b;
    std::vector<float> qkv_w, qkv_b;
    std::vector<float> proj_w, proj_b;
    std::vector<float> norm2_w, norm2_b;
    std::vector<float> fc1_w, fc1_b;
    std::vector<float> fc2_w, fc2_b;

    // Optional GPU copies (allocated ONLY when !cpu_offload on isolated single-device context!)
    float *qkv_w_d = nullptr, *qkv_b_d = nullptr;
    float *proj_w_d = nullptr, *proj_b_d = nullptr;
    float *fc1_w_d = nullptr, *fc1_b_d = nullptr;
    float *fc2_w_d = nullptr, *fc2_b_d = nullptr;
  };

  bool cpu_offload = true;
  int cpu_threads = 8;

  // Isolated single-device SYCL objects (strict teardown order: free USM -> wait -> destroy queue -> context!)
  std::unique_ptr<sycl::context> gpu_ctx;
  std::unique_ptr<sycl::queue> gpu_q;

  std::vector<float> patch_w, patch_b;
  std::vector<float> pos_embed;
  std::vector<BlockW> blocks;
  std::vector<float> merger_norm_w, merger_norm_b;
  std::vector<float> lp0_w, lp0_b;
  std::vector<float> lp2_w, lp2_b;

  float *patch_w_d = nullptr, *patch_b_d = nullptr;
  float *lp0_w_d = nullptr, *lp0_b_d = nullptr;
  float *lp2_w_d = nullptr, *lp2_b_d = nullptr;

  ~Impl() noexcept {
    if (gpu_q) {
      try {
        gpu_q->wait();
        auto fr = [&](float *&p) {
          if (p) { sycl::free(p, *gpu_q); p = nullptr; }
        };
        fr(patch_w_d); fr(patch_b_d);
        fr(lp0_w_d); fr(lp0_b_d);
        fr(lp2_w_d); fr(lp2_b_d);
        for (auto &b : blocks) {
          fr(b.qkv_w_d); fr(b.qkv_b_d);
          fr(b.proj_w_d); fr(b.proj_b_d);
          fr(b.fc1_w_d); fr(b.fc1_b_d);
          fr(b.fc2_w_d); fr(b.fc2_b_d);
        }
        gpu_q->wait();
      } catch (...) {
      }
      gpu_q.reset();
      gpu_ctx.reset();
    }
  }

  float *upload_vec(const std::vector<float> &v, size_t &gpu_bytes) {
    float *p = sycl::malloc_device<float>(v.size(), *gpu_q);
    gpu_q->memcpy(p, v.data(), v.size() * sizeof(float)).wait();
    gpu_bytes += v.size() * sizeof(float);
    return p;
  }

  void run_linear(const std::vector<float> &x_h, const std::vector<float> &w_h, const std::vector<float> &b_h,
                  const float *w_d, const float *b_d, std::vector<float> &y_h,
                  int rows, int out_dim, int in_dim) const {
    y_h.resize(static_cast<size_t>(rows) * static_cast<size_t>(out_dim));
    if (cpu_offload || !gpu_q || !w_d) {
      cpu_linear_bias(x_h.data(), w_h.data(), b_h.data(), y_h.data(), rows, out_dim, in_dim, cpu_threads);
      return;
    }
    float *x_d = sycl::malloc_device<float>(x_h.size(), *gpu_q);
    float *y_d = sycl::malloc_device<float>(y_h.size(), *gpu_q);
    try {
      gpu_q->memcpy(x_d, x_h.data(), x_h.size() * sizeof(float));
      gpu_linear_bias(*gpu_q, x_d, w_d, b_d, y_d, rows, out_dim, in_dim);
      gpu_q->memcpy(y_h.data(), y_d, y_h.size() * sizeof(float)).wait();
    } catch (...) {
      sycl::free(x_d, *gpu_q);
      sycl::free(y_d, *gpu_q);
      throw;
    }
    sycl::free(x_d, *gpu_q);
    sycl::free(y_d, *gpu_q);
  }
};

Ling33VisionEncoder::Ling33VisionEncoder(const std::string &weights_path, const Ling33VisionConfig &cfg,
                                         bool cpu_offload, int gpu_card, int cpu_threads)
    : cfg_(cfg), impl_(std::make_unique<Impl>()) {
  const auto t0 = std::chrono::steady_clock::now();
  impl_->cpu_offload = cpu_offload;
  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  impl_->cpu_threads = (cpu_threads > 0) ? cpu_threads : std::clamp(hw > 0 ? hw / 2 : 8, 1, 16);

  // Open either a single safetensors file or a directory containing Shard 1
  namespace fs = std::filesystem;
  const std::string open_dir = fs::is_regular_file(weights_path) ? fs::path(weights_path).parent_path().string() : weights_path;
  const model::Checkpoint ck = model::Checkpoint::open(open_dir, false);

  const int H = cfg_.hidden;
  const int I = cfg_.intermediate;
  const int pdim = cfg_.patch_dim();

  load_vision_tensor_f32(ck, "model.visual.patch_embed.proj.weight", impl_->patch_w, static_cast<size_t>(H) * static_cast<size_t>(pdim));
  load_vision_tensor_f32(ck, "model.visual.patch_embed.proj.bias", impl_->patch_b, static_cast<size_t>(H));
  load_vision_tensor_f32(ck, "model.visual.pos_embed.weight", impl_->pos_embed, static_cast<size_t>(cfg_.num_position_embeddings) * static_cast<size_t>(H));

  impl_->blocks.resize(static_cast<size_t>(cfg_.layers));
  for (int l = 0; l < cfg_.layers; ++l) {
    auto &b = impl_->blocks[static_cast<size_t>(l)];
    const std::string bp = "model.visual.blocks." + std::to_string(l) + ".";
    load_vision_tensor_f32(ck, bp + "norm1.weight", b.norm1_w, static_cast<size_t>(H));
    load_vision_tensor_f32(ck, bp + "norm1.bias", b.norm1_b, static_cast<size_t>(H));
    load_vision_tensor_f32(ck, bp + "attn.qkv.weight", b.qkv_w, static_cast<size_t>(3 * H) * static_cast<size_t>(H));
    load_vision_tensor_f32(ck, bp + "attn.qkv.bias", b.qkv_b, static_cast<size_t>(3 * H));
    load_vision_tensor_f32(ck, bp + "attn.proj.weight", b.proj_w, static_cast<size_t>(H) * static_cast<size_t>(H));
    load_vision_tensor_f32(ck, bp + "attn.proj.bias", b.proj_b, static_cast<size_t>(H));
    load_vision_tensor_f32(ck, bp + "norm2.weight", b.norm2_w, static_cast<size_t>(H));
    load_vision_tensor_f32(ck, bp + "norm2.bias", b.norm2_b, static_cast<size_t>(H));
    load_vision_tensor_f32(ck, bp + "mlp.linear_fc1.weight", b.fc1_w, static_cast<size_t>(I) * static_cast<size_t>(H));
    load_vision_tensor_f32(ck, bp + "mlp.linear_fc1.bias", b.fc1_b, static_cast<size_t>(I));
    load_vision_tensor_f32(ck, bp + "mlp.linear_fc2.weight", b.fc2_w, static_cast<size_t>(H) * static_cast<size_t>(I));
    load_vision_tensor_f32(ck, bp + "mlp.linear_fc2.bias", b.fc2_b, static_cast<size_t>(H));
  }

  load_vision_tensor_f32(ck, "model.visual.merger.norm.weight", impl_->merger_norm_w, static_cast<size_t>(H));
  load_vision_tensor_f32(ck, "model.visual.merger.norm.bias", impl_->merger_norm_b, static_cast<size_t>(H));
  load_vision_tensor_f32(ck, "linear_proj.0.weight", impl_->lp0_w, static_cast<size_t>(cfg_.out_hidden_size) * static_cast<size_t>(cfg_.merger_out_dim));
  load_vision_tensor_f32(ck, "linear_proj.0.bias", impl_->lp0_b, static_cast<size_t>(cfg_.out_hidden_size));
  load_vision_tensor_f32(ck, "linear_proj.2.weight", impl_->lp2_w, static_cast<size_t>(cfg_.out_hidden_size) * static_cast<size_t>(cfg_.out_hidden_size));
  load_vision_tensor_f32(ck, "linear_proj.2.bias", impl_->lp2_b, static_cast<size_t>(cfg_.out_hidden_size));

  size_t host_bytes = (impl_->patch_w.size() + impl_->patch_b.size() + impl_->pos_embed.size() +
                       impl_->merger_norm_w.size() + impl_->merger_norm_b.size() +
                       impl_->lp0_w.size() + impl_->lp0_b.size() + impl_->lp2_w.size() + impl_->lp2_b.size()) * sizeof(float);
  for (const auto &b : impl_->blocks) {
    host_bytes += (b.norm1_w.size() + b.norm1_b.size() + b.qkv_w.size() + b.qkv_b.size() +
                   b.proj_w.size() + b.proj_b.size() + b.norm2_w.size() + b.norm2_b.size() +
                   b.fc1_w.size() + b.fc1_b.size() + b.fc2_w.size() + b.fc2_b.size()) * sizeof(float);
  }

  size_t gpu_bytes = 0;
  if (!cpu_offload) {
    auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (gpus.empty()) {
      impl_->cpu_offload = true;
    } else {
      const size_t pick = (gpu_card >= 0 && static_cast<size_t>(gpu_card) < gpus.size())
                              ? static_cast<size_t>(gpu_card)
                              : (gpus.size() - 1u);
      // Isolated single-device sycl::context -> zero shared context umfPoolDestroy teardown crashes!
      impl_->gpu_ctx = std::make_unique<sycl::context>(gpus[pick]);
      impl_->gpu_q = std::make_unique<sycl::queue>(*impl_->gpu_ctx, gpus[pick], sycl::property::queue::in_order{});
      stats_.gpu_card = static_cast<int>(pick);

      impl_->patch_w_d = impl_->upload_vec(impl_->patch_w, gpu_bytes);
      impl_->patch_b_d = impl_->upload_vec(impl_->patch_b, gpu_bytes);
      impl_->lp0_w_d = impl_->upload_vec(impl_->lp0_w, gpu_bytes);
      impl_->lp0_b_d = impl_->upload_vec(impl_->lp0_b, gpu_bytes);
      impl_->lp2_w_d = impl_->upload_vec(impl_->lp2_w, gpu_bytes);
      impl_->lp2_b_d = impl_->upload_vec(impl_->lp2_b, gpu_bytes);
      for (auto &b : impl_->blocks) {
        b.qkv_w_d = impl_->upload_vec(b.qkv_w, gpu_bytes);
        b.qkv_b_d = impl_->upload_vec(b.qkv_b, gpu_bytes);
        b.proj_w_d = impl_->upload_vec(b.proj_w, gpu_bytes);
        b.proj_b_d = impl_->upload_vec(b.proj_b, gpu_bytes);
        b.fc1_w_d = impl_->upload_vec(b.fc1_w, gpu_bytes);
        b.fc1_b_d = impl_->upload_vec(b.fc1_b, gpu_bytes);
        b.fc2_w_d = impl_->upload_vec(b.fc2_w, gpu_bytes);
        b.fc2_b_d = impl_->upload_vec(b.fc2_b, gpu_bytes);
      }
    }
  }

  stats_.cpu_offload = impl_->cpu_offload;
  stats_.gpu_bytes = gpu_bytes;
  stats_.host_bytes = host_bytes;
  stats_.layers = cfg_.layers;
  stats_.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Ling33VisionEncoder::~Ling33VisionEncoder() noexcept = default;

bool Ling33VisionEncoder::encode_patches(const float *patches_f32, int grid_h, int grid_w,
                                         std::vector<uint16_t> &out_bf16, double &elapsed_ms,
                                         std::string &err) const {
  const auto t0 = std::chrono::steady_clock::now();
  try {
    const int M = cfg_.spatial_merge_size;
    if (!patches_f32 || grid_h <= 0 || grid_w <= 0 || (grid_h % M) != 0 || (grid_w % M) != 0) {
      err = "ling33_vision: invalid patch grid dimensions";
      return false;
    }
    const int N = grid_h * grid_w;
    const int H = cfg_.hidden;
    const int I = cfg_.intermediate;
    const int nh = cfg_.heads;
    const int hd = cfg_.head_dim();  // 72
    const int half_hd = hd / 2;      // 36
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    // 1. PatchEmbed + bilinear pos_embed
    std::vector<float> patches_vec(patches_f32, patches_f32 + static_cast<size_t>(N) * static_cast<size_t>(cfg_.patch_dim()));
    std::vector<float> x, pos, norm_buf, qkv, attn_out, proj_out, mlp1, mlp2;
    impl_->run_linear(patches_vec, impl_->patch_w, impl_->patch_b, impl_->patch_w_d, impl_->patch_b_d, x, N, H, cfg_.patch_dim());
    interpolate_ling33_pos_embed(impl_->pos_embed.data(), grid_h, grid_w, cfg_, pos);
    for (size_t i = 0; i < x.size(); ++i) x[i] += pos[i];

    // 2. 2D RoPE cos/sin [N, 72]
    std::vector<float> rope_cos, rope_sin;
    build_ling33_2d_rope(grid_h, grid_w, cfg_, rope_cos, rope_sin);

    norm_buf.resize(x.size());
    attn_out.resize(x.size());

    // 3. 27L Qwen3 ViT encoder blocks
    for (int l = 0; l < cfg_.layers; ++l) {
      const auto &b = impl_->blocks[static_cast<size_t>(l)];

      cpu_layernorm(x.data(), b.norm1_w.data(), b.norm1_b.data(), norm_buf.data(), N, H, cfg_.layer_norm_eps);
      impl_->run_linear(norm_buf, b.qkv_w, b.qkv_b, b.qkv_w_d, b.qkv_b_d, qkv, N, 3 * H, H);

      // Apply 2D RoPE (rotate_half) on Q and K in-place inside qkv [N, 3, nh, hd]
      for (int t = 0; t < N; ++t) {
        const float *cs = rope_cos.data() + static_cast<size_t>(t) * static_cast<size_t>(hd);
        const float *sn = rope_sin.data() + static_cast<size_t>(t) * static_cast<size_t>(hd);
        float *row = qkv.data() + static_cast<size_t>(t) * static_cast<size_t>(3 * H);
        for (int qk = 0; qk < 2; ++qk) {
          float *base = row + static_cast<size_t>(qk) * static_cast<size_t>(H);
          for (int h = 0; h < nh; ++h) {
            float *vh = base + static_cast<size_t>(h) * static_cast<size_t>(hd);
            for (int d = 0; d < half_hd; ++d) {
              const float a = vh[d];
              const float b0 = vh[d + half_hd];
              vh[d] = a * cs[d] - b0 * sn[d];
              vh[d + half_hd] = b0 * cs[d + half_hd] + a * sn[d + half_hd];
            }
          }
        }
      }

      // Bidirectional multi-head SDPA across all N patches (parallel over heads)
      parallel_for_i(nh, impl_->cpu_threads, [&](int h0, int h1) {
        std::vector<float> scores(static_cast<size_t>(N));
        for (int h = h0; h < h1; ++h) {
          for (int qi = 0; qi < N; ++qi) {
            const float *qp = qkv.data() + static_cast<size_t>(qi) * static_cast<size_t>(3 * H) + static_cast<size_t>(h) * static_cast<size_t>(hd);
            float mx = -1e30f;
            for (int ki = 0; ki < N; ++ki) {
              const float *kp = qkv.data() + static_cast<size_t>(ki) * static_cast<size_t>(3 * H) + static_cast<size_t>(H) + static_cast<size_t>(h) * static_cast<size_t>(hd);
              float dot = 0.0f;
              for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
              const float s = dot * attn_scale;
              scores[static_cast<size_t>(ki)] = s;
              if (s > mx) mx = s;
            }
            float lsum = 0.0f;
            for (int ki = 0; ki < N; ++ki) {
              const float e = std::exp(scores[static_cast<size_t>(ki)] - mx);
              scores[static_cast<size_t>(ki)] = e;
              lsum += e;
            }
            const float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
            float *op = attn_out.data() + static_cast<size_t>(qi) * static_cast<size_t>(H) + static_cast<size_t>(h) * static_cast<size_t>(hd);
            for (int d = 0; d < hd; ++d) op[d] = 0.0f;
            for (int ki = 0; ki < N; ++ki) {
              const float w = scores[static_cast<size_t>(ki)] * inv;
              const float *vp = qkv.data() + static_cast<size_t>(ki) * static_cast<size_t>(3 * H) + static_cast<size_t>(2 * H) + static_cast<size_t>(h) * static_cast<size_t>(hd);
              for (int d = 0; d < hd; ++d) op[d] += w * vp[d];
            }
          }
        }
      });

      impl_->run_linear(attn_out, b.proj_w, b.proj_b, b.proj_w_d, b.proj_b_d, proj_out, N, H, H);
      for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];

      cpu_layernorm(x.data(), b.norm2_w.data(), b.norm2_b.data(), norm_buf.data(), N, H, cfg_.layer_norm_eps);
      impl_->run_linear(norm_buf, b.fc1_w, b.fc1_b, b.fc1_w_d, b.fc1_b_d, mlp1, N, I, H);
      for (float &v : mlp1) v = gelu_tanh_f32(v);
      impl_->run_linear(mlp1, b.fc2_w, b.fc2_b, b.fc2_w_d, b.fc2_b_d, mlp2, N, H, I);
      for (size_t i = 0; i < x.size(); ++i) x[i] += mlp2[i];
    }

    // 4. PatchMerger: LayerNorm(1152, eps=1e-6) -> reshape [N/4, 4608] (disable_merger_proj=true)
    cpu_layernorm(x.data(), impl_->merger_norm_w.data(), impl_->merger_norm_b.data(), norm_buf.data(), N, H, cfg_.layer_norm_eps);
    const int n_out = N / (M * M);

    // 5. linear_proj: Linear(4608 -> 4096) -> GELU(erf) -> Linear(4096 -> 4096)
    std::vector<float> p0, p2;
    impl_->run_linear(norm_buf, impl_->lp0_w, impl_->lp0_b, impl_->lp0_w_d, impl_->lp0_b_d, p0, n_out, cfg_.out_hidden_size, cfg_.merger_out_dim);
    for (float &v : p0) v = gelu_erf_f32(v);
    impl_->run_linear(p0, impl_->lp2_w, impl_->lp2_b, impl_->lp2_w_d, impl_->lp2_b_d, p2, n_out, cfg_.out_hidden_size, cfg_.out_hidden_size);

    out_bf16.resize(p2.size());
    for (size_t i = 0; i < p2.size(); ++i) out_bf16[i] = f32_to_bf16(p2[i]);

    elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
  } catch (const std::exception &e) {
    err = e.what();
    return false;
  }
}

bool Ling33VisionEncoder::encode(const util::Image &img, std::vector<uint16_t> &out_bf16, Ling33GridPlan &plan,
                                 double &elapsed_ms, std::string &err, int64_t max_pixels_override) const {
  try {
    std::vector<float> patches;
    preprocess_ling33_image(img, cfg_, patches, plan, max_pixels_override);
    return encode_patches(patches.data(), plan.grid_h, plan.grid_w, out_bf16, elapsed_ms, err);
  } catch (const std::exception &e) {
    err = e.what();
    return false;
  }
}

}  // namespace xenithium::vision
