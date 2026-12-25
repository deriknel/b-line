// SPDX-License-Identifier: Apache-2.0
// B-Line native C++20/SYCL/oneDNN Hy4.1-flash SigLIP2-So400m AnyRes Vision Encoder (up to 2048x2048).
// Supports BOTH --vision 1 (GPU Q8-g128 + BF16, ~0.62 GiB VRAM) AND --vision-cpu 1 (0.000 GiB GPU VRAM).
#include "xenithium/vision/hy41_vision.hpp"

#include <sycl/ext/intel/math.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::vision {
namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
namespace fs = std::filesystem;

[[noreturn]] void vfail(const std::string &msg) { throw std::runtime_error("hy41 vision: " + msg); }

bool exists_regular(const fs::path &p) {
  std::error_code ec;
  return fs::is_regular_file(p, ec);
}

inline uint16_t f32_to_bf16_bits(float v) { return kernels::bf16_bits(v); }
inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

bool has_hy41_vision_config(const fs::path &dir) {
  return exists_regular(dir / "vision_config.json") || exists_regular(dir / "config.json");
}

const std::vector<const char *> &preferred_vision_weight_names() {
  static const std::vector<const char *> kNames = {
      "hy41_vision.safetensors",
      "vision_siglip2_q8.safetensors",
      "vision_siglip2_bf16.safetensors",
      "vision.safetensors",
      "model.safetensors",
  };
  return kNames;
}

bool is_hy41_vision_file(const fs::path &p) {
  return exists_regular(p) && p.extension() == ".safetensors" && has_hy41_vision_config(p.parent_path());
}

bool is_hy41_vision_dir(const fs::path &p) {
  std::error_code ec;
  if (!fs::is_directory(p, ec) || !has_hy41_vision_config(p)) return false;
  for (const char *name : preferred_vision_weight_names()) {
    if (exists_regular(p / name)) return true;
  }
  return false;
}

void apply_preprocessor_pixels(const fs::path &dir, Hy41VisionConfig &c, bool has_min, bool has_max) {
  if (has_min && has_max) return;
  fs::path pp = exists_regular(dir / "preprocessor_config.json")
                    ? (dir / "preprocessor_config.json")
                    : (exists_regular(dir / "processor_config.json") ? (dir / "processor_config.json") : fs::path());
  if (pp.empty()) return;
  std::ifstream ifs(pp);
  if (!ifs) return;
  std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  json::Value root;
  std::string jerr;
  if (!json::parse(raw, root, &jerr) || !root.is_object()) return;
  const json::Value *ip = root.get("image_processor");
  const json::Value &obj = (ip && ip->is_object()) ? *ip : root;
  const json::Value *sz = obj.get("size");
  if (!has_min) {
    if (const json::Value *v = obj.get("min_pixels"); v && v->is_number())
      c.min_pixels = static_cast<int64_t>(std::llround(v->num));
    else if (sz && sz->is_object()) {
      if (const json::Value *v2 = sz->get("shortest_edge"); v2 && v2->is_number())
        c.min_pixels = static_cast<int64_t>(std::llround(v2->num));
    }
  }
  if (!has_max) {
    if (const json::Value *v = obj.get("max_pixels"); v && v->is_number())
      c.max_pixels = static_cast<int64_t>(std::llround(v->num));
    else if (sz && sz->is_object()) {
      if (const json::Value *v2 = sz->get("longest_edge"); v2 && v2->is_number())
        c.max_pixels = static_cast<int64_t>(std::llround(v2->num));
    }
  }
}

Hy41VisionConfig load_hy41_vision_config(const fs::path &cfg_path) {
  std::ifstream ifs(cfg_path);
  if (!ifs) vfail("cannot open " + cfg_path.string());
  std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  std::string jerr;
  json::Value root;
  if (!json::parse(raw, root, &jerr) || !root.is_object())
    vfail("bad JSON in " + cfg_path.string() + ": " + jerr);

  const json::Value *vc = root.get("vision_config");
  const json::Value &obj = (vc && vc->is_object()) ? *vc : root;

  auto gi = [&](const char *k, int def) {
    const json::Value *v = obj.get(k);
    return (v && v->is_number()) ? static_cast<int>(std::llround(v->num)) : def;
  };
  auto gi64 = [&](const char *k, int64_t def) {
    const json::Value *v = obj.get(k);
    return (v && v->is_number()) ? static_cast<int64_t>(std::llround(v->num)) : def;
  };
  auto gf = [&](const char *k, float def) {
    const json::Value *v = obj.get(k);
    return (v && v->is_number()) ? static_cast<float>(v->num) : def;
  };

  Hy41VisionConfig c;
  c.layers = gi("num_hidden_layers", 27);
  c.hidden = gi("hidden_size", 1152);
  c.heads = gi("num_attention_heads", 16);
  c.intermediate = gi("intermediate_size", 4304);
  c.patch_size = gi("patch_size", 16);
  c.spatial_merge_size = gi("spatial_merge_size", 2);
  c.out_hidden_size = gi("out_hidden_size", gi("text_hidden_size", 3072));
  c.max_image_size = gi("max_image_size", 2048);
  const bool has_min = (obj.get("min_pixels") && obj.get("min_pixels")->is_number());
  const bool has_max = (obj.get("max_pixels") && obj.get("max_pixels")->is_number());
  c.min_pixels = gi64("min_pixels", 4096);
  c.max_pixels = gi64("max_pixels", static_cast<int64_t>(c.max_image_size) * c.max_image_size);
  apply_preprocessor_pixels(cfg_path.parent_path(), c, has_min, has_max);
  c.rms_norm_eps = gf("rms_norm_eps", 1e-5f);
  c.layer_norm_eps = gf("layer_norm_eps", c.rms_norm_eps);
  c.group = gi("group", 128);

  if (c.layers <= 0 || c.hidden <= 0 || c.heads <= 0 || (c.hidden % c.heads) != 0 ||
      c.intermediate <= 0 || c.out_hidden_size <= 0)
    vfail("invalid layers/hidden/heads/intermediate/out_hidden_size in " + cfg_path.string());
  if (c.patch_size <= 0 || c.spatial_merge_size <= 0 || c.max_image_size <= 0 ||
      (c.max_image_size % c.patch_size) != 0 || c.min_pixels <= 0 || c.max_pixels < c.min_pixels)
    vfail("invalid patch_size/spatial_merge_size/max_image_size/pixels in " + cfg_path.string());
  if (c.group != 128 && c.group != 64 && c.group != 32)
    vfail("unsupported Q8 group size " + std::to_string(c.group));
  return c;
}

// ---- GPU Kernels (strict power-of-2 work-groups!) -------------------------------------------------------------------

class Hy41VisF32ToBf16K;
class Hy41VisDequantS8K;
class Hy41VisAddBf16K;
class Hy41VisRmsNormK;
class Hy41VisUnfoldMergeK;
class Hy41VisAppendNewlineK;

void gpu_f32_to_bf16(sycl::queue &q, size_t n, const float *src, bf16 *dst) {
  constexpr size_t kWg = 256;
  const size_t gsz = ((n + kWg - 1) / kWg) * kWg;
  q.parallel_for<Hy41VisF32ToBf16K>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_id(0);
    if (i < n) dst[i] = bf16(src[i]);
  });
}

void gpu_dequant_s8_to_bf16(sycl::queue &q, int n, int k, int group, const int8_t *w_s8,
                            const float *scales, bf16 *out) {
  const int ng = k / group;
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(k);
  constexpr size_t kWg = 256;
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<Hy41VisDequantS8K>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t idx = it.get_global_id(0);
    if (idx >= total) return;
    const size_t row = idx / static_cast<size_t>(k);
    const size_t col = idx - row * static_cast<size_t>(k);
    const size_t grp = col / static_cast<size_t>(group);
    out[idx] = bf16(static_cast<float>(w_s8[idx]) * scales[row * static_cast<size_t>(ng) + grp]);
  });
}

void gpu_add_bf16_inplace(sycl::queue &q, size_t n, bf16 *dst, const bf16 *src) {
  constexpr size_t kWg = 256;
  const size_t gsz = ((n + kWg - 1) / kWg) * kWg;
  q.parallel_for<Hy41VisAddBf16K>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_id(0);
    if (i < n) dst[i] = bf16(static_cast<float>(dst[i]) + static_cast<float>(src[i]));
  });
}

void gpu_rmsnorm_bf16(sycl::queue &q, int rows, int hidden, const bf16 *x, const bf16 *w,
                      float eps, bf16 *y) {
  constexpr int L = 16;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> part(sycl::range<1>(L), h);
    h.parallel_for<Hy41VisRmsNormK>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * L, L),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const size_t r = it.get_group(0);
          const int l = static_cast<int>(it.get_local_id(0));
          const bf16 *xr = x + r * static_cast<size_t>(hidden);
          bf16 *yr = y + r * static_cast<size_t>(hidden);
          float s = 0.0f;
          for (int c = l; c < hidden; c += L) {
            const float v = static_cast<float>(xr[c]);
            s += v * v;
          }
          part[l] = s;
          sycl::group_barrier(it.get_group());
          float ss = 0.0f;
          for (int k = 0; k < L; ++k) ss += part[k];
          namespace imf = sycl::ext::intel::math;
          const float rstd = imf::fdiv_rn(1.0f, imf::fsqrt_rn(imf::fdiv_rn(ss, static_cast<float>(hidden)) + eps));
          for (int c = l; c < hidden; c += L) {
            const float xn = static_cast<float>(bf16(static_cast<float>(xr[c]) * rstd));
            yr[c] = bf16(static_cast<float>(w[c]) * xn);
          }
        });
  });
}

void gpu_unfold_merge_bf16(sycl::queue &q, int grid_h, int grid_w, int hidden, int m,
                           const bf16 *in_vit, bf16 *out) {
  const int mh = grid_h / m;
  const int mw = grid_w / m;
  const int mm = m * m;
  const int out_dim = hidden * mm;
  const size_t total = static_cast<size_t>(mh) * mw * out_dim;
  constexpr size_t kWg = 256;
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<Hy41VisUnfoldMergeK>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t gid = it.get_global_id(0);
    if (gid >= total) return;
    const size_t tok = gid / static_cast<size_t>(out_dim);
    const int col = static_cast<int>(gid - tok * static_cast<size_t>(out_dim));
    const int oh = static_cast<int>(tok) / mw;
    const int ow = static_cast<int>(tok) - oh * mw;
    const int ch = col / mm;
    const int rem = col - ch * mm;
    const int dr = rem / m;
    const int dc = rem - dr * m;
    const int ih = oh * m + dr;
    const int iw = ow * m + dc;
    out[gid] = in_vit[(static_cast<size_t>(ih) * grid_w + iw) * hidden + ch];
  });
}

void gpu_append_newline_bf16(sycl::queue &q, int merged_h, int merged_w, int out_dim,
                             const bf16 *merged_in, const bf16 *newline_vec, bf16 *out) {
  const int row_toks = merged_w + 1;
  const size_t total = static_cast<size_t>(merged_h) * row_toks * out_dim;
  constexpr size_t kWg = 256;
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<Hy41VisAppendNewlineK>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t gid = it.get_global_id(0);
    if (gid >= total) return;
    const size_t tok = gid / static_cast<size_t>(out_dim);
    const int col = static_cast<int>(gid - tok * static_cast<size_t>(out_dim));
    const int r = static_cast<int>(tok) / row_toks;
    const int c = static_cast<int>(tok) - r * row_toks;
    if (c < merged_w) {
      out[gid] = merged_in[(static_cast<size_t>(r) * merged_w + c) * out_dim + col];
    } else {
      out[gid] = newline_vec[col];
    }
  });
}

// ---- CPU Helpers (0.000 GiB GPU VRAM!) ------------------------------------------------------------------------------

void cpu_parallel_for(int n_items, int max_threads, const std::function<void(int, int)> &fn) {
  if (n_items <= 0) return;
  const int nt = std::max(1, std::min(max_threads, n_items));
  if (nt == 1) {
    fn(0, n_items);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt - 1));
  const int chunk = (n_items + nt - 1) / nt;
  for (int t = 1; t < nt; ++t) {
    const int b = t * chunk;
    const int e = std::min(n_items, b + chunk);
    if (b < e) pool.emplace_back([&, b, e] { fn(b, e); });
  }
  fn(0, std::min(n_items, chunk));
  for (auto &th : pool) th.join();
}

void cpu_dequant_s8_to_f32(int n, int k, int group, const int8_t *w_s8, const float *scales,
                           float *out, int threads) {
  const int ng = k / group;
  cpu_parallel_for(n, threads, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const int8_t *sr = w_s8 + static_cast<size_t>(r) * k;
      const float *scr = scales + static_cast<size_t>(r) * ng;
      float *dr = out + static_cast<size_t>(r) * k;
      for (int g = 0; g < ng; ++g) {
        const float sc = scr[g];
        const int base = g * group;
        for (int j = 0; j < group; ++j) dr[base + j] = static_cast<float>(sr[base + j]) * sc;
      }
    }
  });
}

void cpu_layernorm_f32(int rows, int hidden, const float *x, const float *gamma, const float *beta,
                       float eps, float *y, int threads) {
  cpu_parallel_for(rows, threads, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float *xr = x + static_cast<size_t>(r) * hidden;
      float *yr = y + static_cast<size_t>(r) * hidden;
      double sum = 0.0;
      for (int c = 0; c < hidden; ++c) sum += static_cast<double>(xr[c]);
      const double mean = sum / static_cast<double>(hidden);
      double ss = 0.0;
      for (int c = 0; c < hidden; ++c) {
        const double d = static_cast<double>(xr[c]) - mean;
        ss += d * d;
      }
      const double rstd = 1.0 / std::sqrt(ss / static_cast<double>(hidden) + static_cast<double>(eps));
      for (int c = 0; c < hidden; ++c) {
        yr[c] = static_cast<float>((static_cast<double>(xr[c]) - mean) * rstd * gamma[c] + beta[c]);
      }
    }
  });
}

void cpu_rmsnorm_f32(int rows, int hidden, const float *x, const float *w, float eps, float *y, int threads) {
  cpu_parallel_for(rows, threads, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float *xr = x + static_cast<size_t>(r) * hidden;
      float *yr = y + static_cast<size_t>(r) * hidden;
      double s2 = 0.0;
      for (int c = 0; c < hidden; ++c) s2 += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
      const float inv = 1.0f / std::sqrt(static_cast<float>(s2 / static_cast<double>(hidden)) + eps);
      for (int c = 0; c < hidden; ++c) yr[c] = xr[c] * inv * w[c];
    }
  });
}

void cpu_sdpa_f32(int seq, int heads, int hd, const float *qkv, float *out, int threads) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int stride = 3 * heads * hd;
  const int hdim = heads * hd;
  cpu_parallel_for(heads, threads, [&](int h0, int h1) {
    std::vector<float> scores(static_cast<size_t>(seq));
    for (int h = h0; h < h1; ++h) {
      const int q_off = h * hd;
      const int k_off = hdim + h * hd;
      const int v_off = 2 * hdim + h * hd;
      for (int qi = 0; qi < seq; ++qi) {
        const float *qp = qkv + static_cast<size_t>(qi) * stride + q_off;
        float mx = -1e30f;
        for (int ki = 0; ki < seq; ++ki) {
          const float *kp = qkv + static_cast<size_t>(ki) * stride + k_off;
          float dot = 0.0f;
          for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
          const float sc = dot * scale;
          scores[static_cast<size_t>(ki)] = sc;
          if (sc > mx) mx = sc;
        }
        double z = 0.0;
        for (int ki = 0; ki < seq; ++ki) {
          const float e = std::exp(scores[static_cast<size_t>(ki)] - mx);
          scores[static_cast<size_t>(ki)] = e;
          z += static_cast<double>(e);
        }
        const float inv_z = static_cast<float>(1.0 / (z + 1e-30));
        float *op = out + static_cast<size_t>(qi) * hdim + q_off;
        for (int d = 0; d < hd; ++d) op[d] = 0.0f;
        for (int ki = 0; ki < seq; ++ki) {
          const float p = scores[static_cast<size_t>(ki)] * inv_z;
          const float *vp = qkv + static_cast<size_t>(ki) * stride + v_off;
          for (int d = 0; d < hd; ++d) op[d] += p * vp[d];
        }
      }
    }
  });
}

// ---- Weight Storage Structures --------------------------------------------------------------------------------------

struct LinearWeight {
  int n = 0, k = 0;
  bool is_q8 = false;
  // GPU buffers
  int8_t *d_q8 = nullptr;
  float *d_sc = nullptr;
  bf16 *d_bf16 = nullptr;
  bf16 *d_bias = nullptr;
  // Host buffers (when cpu_offload)
  std::vector<int8_t> h_q8;
  std::vector<float> h_sc;
  std::vector<float> h_f32;
  std::vector<float> h_bias;
};

struct BlockWeights {
  // LayerNorms stored in FP32 for vit_layer_norm (GPU & CPU)
  float *d_ln1_w = nullptr;
  float *d_ln1_b = nullptr;
  float *d_ln2_w = nullptr;
  float *d_ln2_b = nullptr;
  std::vector<float> h_ln1_w;
  std::vector<float> h_ln1_b;
  std::vector<float> h_ln2_w;
  std::vector<float> h_ln2_b;
  LinearWeight wqkv;  // fused [3*H, H]
  LinearWeight wo;    // [H, H]
  LinearWeight fc1;   // [I, H]
  LinearWeight fc2;   // [H, I]
};

class VisionWeightSource {
 public:
  static VisionWeightSource open(const fs::path &pack_path) {
    VisionWeightSource ws;
    if (exists_regular(pack_path)) {
      ws.open_single_file(pack_path);
      return ws;
    }
    if (!fs::is_directory(pack_path)) vfail("vision pack path does not exist: " + pack_path.string());
    for (const char *name : preferred_vision_weight_names()) {
      const fs::path cand = pack_path / name;
      if (exists_regular(cand)) {
        ws.open_single_file(cand);
        return ws;
      }
    }
    ws.ckpt_ = model::Checkpoint::open(pack_path.string(), /*cross_check_index=*/false);
    return ws;
  }

  const model::TensorInfo *find(std::string_view name) const {
    if (ckpt_) return ckpt_->find(name);
    auto it = single_by_name_.find(std::string(name));
    return it == single_by_name_.end() ? nullptr : &single_tensors_[it->second];
  }

  const model::TensorInfo &at(std::string_view name) const {
    if (const auto *ti = find(name)) return *ti;
    vfail("missing tensor " + std::string(name));
  }

  std::vector<uint8_t> read_bytes(const model::TensorInfo &ti) const {
    const std::string &path = ckpt_ ? ckpt_->shards().at(ti.shard).path : single_path_;
    std::ifstream in(path, std::ios::binary);
    if (!in) vfail("cannot open shard " + path);
    in.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
    std::vector<uint8_t> buf(ti.bytes);
    if (!in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(ti.bytes)))
      vfail("short read on tensor " + ti.name);
    return buf;
  }

 private:
  void open_single_file(const fs::path &sf_path) {
    model::ShardInfo si;
    single_tensors_ = model::read_safetensors_header(sf_path.string(), &si);
    single_path_ = si.path.empty() ? sf_path.string() : si.path;
    single_by_name_.reserve(single_tensors_.size());
    for (size_t i = 0; i < single_tensors_.size(); ++i) {
      single_by_name_.emplace(single_tensors_[i].name, i);
    }
  }

  std::optional<model::Checkpoint> ckpt_;
  std::string single_path_;
  std::vector<model::TensorInfo> single_tensors_;
  std::unordered_map<std::string, size_t> single_by_name_;
};

std::vector<float> read_tensor_f32(const VisionWeightSource &ck, const std::string &name) {
  const auto &ti = ck.at(name);
  const auto raw = ck.read_bytes(ti);
  const size_t n = static_cast<size_t>(ti.numel());
  std::vector<float> out(n);
  if (ti.dtype == model::DType::bf16) {
    const auto *src = reinterpret_cast<const uint16_t *>(raw.data());
    for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(src[i]);
  } else if (ti.dtype == model::DType::f32) {
    std::memcpy(out.data(), raw.data(), n * sizeof(float));
  } else {
    vfail("unsupported dtype for " + name);
  }
  return out;
}

std::vector<bf16> read_tensor_bf16(const VisionWeightSource &ck, const std::string &name) {
  const auto &ti = ck.at(name);
  const auto raw = ck.read_bytes(ti);
  const size_t n = static_cast<size_t>(ti.numel());
  std::vector<bf16> out(n);
  if (ti.dtype == model::DType::bf16) {
    std::memcpy(out.data(), raw.data(), n * sizeof(bf16));
  } else if (ti.dtype == model::DType::f32) {
    const auto *src = reinterpret_cast<const float *>(raw.data());
    for (size_t i = 0; i < n; ++i) out[i] = bf16(src[i]);
  } else {
    vfail("unsupported dtype for " + name);
  }
  return out;
}

}  // namespace

// ---- Host-Testable Public Math Functions ----------------------------------------------------------------------------

Hy41GridPlan plan_hy41_image_grid(int width, int height, const Hy41VisionConfig &cfg,
                                  int64_t max_pixels_override) {
  if (width <= 0 || height <= 0) vfail("image dimensions must be positive");
  const double ratio = static_cast<double>(std::max(height, width)) /
                       static_cast<double>(std::min(height, width));
  if (ratio > 200.0) vfail("image aspect ratio exceeds 200");

  const int factor = cfg.factor();  // 32
  const int64_t min_px = std::max<int64_t>(static_cast<int64_t>(factor) * factor, cfg.min_pixels);
  const int64_t max_px = (max_pixels_override > 0) ? max_pixels_override : cfg.max_pixels;

  // Exact port of transformers HYV4VLImageProcessor smart_resize() (Python round-half-to-even)
  auto py_round_even = [](double x) -> int64_t {
    const double fl = std::floor(x);
    const double frac = x - fl;
    if (frac > 0.5) return static_cast<int64_t>(fl) + 1;
    if (frac < 0.5) return static_cast<int64_t>(fl);
    const int64_t f = static_cast<int64_t>(fl);
    return (f % 2 == 0) ? f : (f + 1);
  };

  int64_t h_bar = std::max<int64_t>(factor, py_round_even(static_cast<double>(height) / factor) * factor);
  int64_t w_bar = std::max<int64_t>(factor, py_round_even(static_cast<double>(width) / factor) * factor);
  if (h_bar * w_bar > max_px) {
    const double beta = std::sqrt((static_cast<double>(height) * width) / static_cast<double>(max_px));
    h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / factor)) * factor);
    w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / factor)) * factor);
  } else if (h_bar * w_bar < min_px) {
    const double beta = std::sqrt(static_cast<double>(min_px) / (static_cast<double>(height) * width));
    h_bar = static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / factor)) * factor;
    w_bar = static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / factor)) * factor;
  }

  Hy41GridPlan plan;
  plan.resized_height = static_cast<int>(h_bar);
  plan.resized_width = static_cast<int>(w_bar);
  plan.grid_h = plan.resized_height / cfg.patch_size;
  plan.grid_w = plan.resized_width / cfg.patch_size;
  plan.merged_h = plan.grid_h / cfg.spatial_merge_size;
  plan.merged_w = plan.grid_w / cfg.spatial_merge_size;
  return plan;
}

void preprocess_hy41_image(const util::Image &img, const Hy41VisionConfig &cfg,
                           std::vector<float> &patches_f32, Hy41GridPlan &plan,
                           int64_t max_pixels_override) {
  if (img.w <= 0 || img.h <= 0 || img.rgb.size() < static_cast<size_t>(img.w) * img.h * 3)
    vfail("invalid input image");
  plan = plan_hy41_image_grid(img.w, img.h, cfg, max_pixels_override);

  util::Image resized;
  if (img.w == plan.resized_width && img.h == plan.resized_height) {
    resized = img;
  } else {
    model::resize_bicubic_u8(img, plan.resized_width, plan.resized_height, resized);
  }

  // Exact HYV4VLImageProcessor: rescale 1/255, normalize (x - 0.5)/0.5 = x/127.5 - 1.0,
  // row-major patchify [grid_h, grid_w, C=3, patch_size=16, patch_size=16].
  const int p = cfg.patch_size;
  const int pp = p * p;
  const int pdim = 3 * pp;
  const int gh = plan.grid_h;
  const int gw = plan.grid_w;
  const int rw = plan.resized_width;
  patches_f32.resize(static_cast<size_t>(gh) * gw * pdim);

  for (int pr = 0; pr < gh; ++pr) {
    for (int pc = 0; pc < gw; ++pc) {
      float *dst = patches_f32.data() + (static_cast<size_t>(pr) * gw + pc) * pdim;
      for (int dr = 0; dr < p; ++dr) {
        const int y = pr * p + dr;
        for (int dc = 0; dc < p; ++dc) {
          const int x = pc * p + dc;
          const uint8_t *px = resized.rgb.data() + (static_cast<size_t>(y) * rw + x) * 3;
          const int off = dr * p + dc;
          dst[0 * pp + off] = (static_cast<float>(px[0]) / 255.0f - 0.5f) / 0.5f;
          dst[1 * pp + off] = (static_cast<float>(px[1]) / 255.0f - 0.5f) / 0.5f;
          dst[2 * pp + off] = (static_cast<float>(px[2]) / 255.0f - 0.5f) / 0.5f;
        }
      }
    }
  }
}

void interpolate_hy41_pos_embed_f32(const float *pos_table_1_to_end, int pos_edge, int hidden,
                                    int grid_h, int grid_w, std::vector<float> &out_pos) {
  if (!pos_table_1_to_end || pos_edge <= 0 || hidden <= 0 || grid_h <= 0 || grid_w <= 0)
    vfail("invalid arguments to interpolate_hy41_pos_embed_f32");

  // Exact PyTorch F.interpolate(scale_factor=((h+0.1)/edge, (w+0.1)/edge), mode='bilinear', align_corners=False)
  // With default recompute_scale_factor=None, area_pixel_compute_scale uses 1.0 / scale_factor!
  const double inv_scale_h = static_cast<double>(pos_edge) / (static_cast<double>(grid_h) + 0.1);
  const double inv_scale_w = static_cast<double>(pos_edge) / (static_cast<double>(grid_w) + 0.1);

  std::vector<int> y0v(static_cast<size_t>(grid_h)), y1v(static_cast<size_t>(grid_h));
  std::vector<float> wy0v(static_cast<size_t>(grid_h)), wy1v(static_cast<size_t>(grid_h));
  for (int r = 0; r < grid_h; ++r) {
    double sy = (static_cast<double>(r) + 0.5) * inv_scale_h - 0.5;
    if (sy < 0.0) sy = 0.0;
    const int y0 = std::min(pos_edge - 1, static_cast<int>(std::floor(sy)));
    const int y1 = std::min(pos_edge - 1, y0 + 1);
    const double wy1 = (y0 == y1) ? 0.0 : (sy - static_cast<double>(y0));
    y0v[static_cast<size_t>(r)] = y0;
    y1v[static_cast<size_t>(r)] = y1;
    wy1v[static_cast<size_t>(r)] = static_cast<float>(wy1);
    wy0v[static_cast<size_t>(r)] = static_cast<float>(1.0 - wy1);
  }

  std::vector<int> x0v(static_cast<size_t>(grid_w)), x1v(static_cast<size_t>(grid_w));
  std::vector<float> wx0v(static_cast<size_t>(grid_w)), wx1v(static_cast<size_t>(grid_w));
  for (int c = 0; c < grid_w; ++c) {
    double sx = (static_cast<double>(c) + 0.5) * inv_scale_w - 0.5;
    if (sx < 0.0) sx = 0.0;
    const int x0 = std::min(pos_edge - 1, static_cast<int>(std::floor(sx)));
    const int x1 = std::min(pos_edge - 1, x0 + 1);
    const double wx1 = (x0 == x1) ? 0.0 : (sx - static_cast<double>(x0));
    x0v[static_cast<size_t>(c)] = x0;
    x1v[static_cast<size_t>(c)] = x1;
    wx1v[static_cast<size_t>(c)] = static_cast<float>(wx1);
    wx0v[static_cast<size_t>(c)] = static_cast<float>(1.0 - wx1);
  }

  out_pos.resize(static_cast<size_t>(grid_h) * grid_w * hidden);
  for (int r = 0; r < grid_h; ++r) {
    const int y0 = y0v[static_cast<size_t>(r)];
    const int y1 = y1v[static_cast<size_t>(r)];
    const float wy0 = wy0v[static_cast<size_t>(r)];
    const float wy1 = wy1v[static_cast<size_t>(r)];
    for (int c = 0; c < grid_w; ++c) {
      const int x0 = x0v[static_cast<size_t>(c)];
      const int x1 = x1v[static_cast<size_t>(c)];
      const float wx0 = wx0v[static_cast<size_t>(c)];
      const float wx1 = wx1v[static_cast<size_t>(c)];
      const float w00 = wy0 * wx0;
      const float w01 = wy0 * wx1;
      const float w10 = wy1 * wx0;
      const float w11 = wy1 * wx1;
      const float *p00 = pos_table_1_to_end + (static_cast<size_t>(y0) * pos_edge + x0) * hidden;
      const float *p01 = pos_table_1_to_end + (static_cast<size_t>(y0) * pos_edge + x1) * hidden;
      const float *p10 = pos_table_1_to_end + (static_cast<size_t>(y1) * pos_edge + x0) * hidden;
      const float *p11 = pos_table_1_to_end + (static_cast<size_t>(y1) * pos_edge + x1) * hidden;
      float *dst = out_pos.data() + (static_cast<size_t>(r) * grid_w + c) * hidden;
      for (int d = 0; d < hidden; ++d) {
        dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
      }
    }
  }
}

void unfold_hy41_merge_f32(const float *in_vit, int grid_h, int grid_w, int hidden, int m,
                           std::vector<float> &out) {
  if (!in_vit || grid_h <= 0 || grid_w <= 0 || hidden <= 0 || m <= 0 ||
      (grid_h % m) != 0 || (grid_w % m) != 0)
    vfail("invalid arguments to unfold_hy41_merge_f32");
  const int mh = grid_h / m;
  const int mw = grid_w / m;
  const int mm = m * m;
  const int out_dim = hidden * mm;
  out.resize(static_cast<size_t>(mh) * mw * out_dim);
  for (int oh = 0; oh < mh; ++oh) {
    for (int ow = 0; ow < mw; ++ow) {
      float *dst = out.data() + (static_cast<size_t>(oh) * mw + ow) * out_dim;
      for (int dr = 0; dr < m; ++dr) {
        const int ih = oh * m + dr;
        for (int dc = 0; dc < m; ++dc) {
          const int iw = ow * m + dc;
          const float *src = in_vit + (static_cast<size_t>(ih) * grid_w + iw) * hidden;
          const int sub = dr * m + dc;
          for (int c = 0; c < hidden; ++c) {
            dst[c * mm + sub] = src[c];
          }
        }
      }
    }
  }
}

std::string resolve_hy41_vision_path(const std::string &model_dir, const std::string &vision_opt) {
  if (!vision_opt.empty()) {
    const fs::path p(vision_opt);
    if (is_hy41_vision_file(p)) return fs::canonical(p).string();
    if (is_hy41_vision_dir(p)) return fs::canonical(p).string();
    vfail("--vision-model does not point to a valid Hy4.1 vision pack "
          "(need hy41_vision.safetensors or vision_siglip2_q8.safetensors + config.json/vision_config.json): " +
          vision_opt);
  }
  const fs::path md(model_dir);
  const fs::path parent = md.parent_path();
  const std::vector<const char *> dir_names = {
      "Vision-Hy41",
      "Vision-SigLIP2-Q8",
      "Vision",
      "Vision-Q8",
      "Vision-BF16",
      "vision",
  };
  for (const char *name : dir_names) {
    const fs::path c1 = md / name;
    if (is_hy41_vision_dir(c1)) return fs::canonical(c1).string();
    if (!parent.empty()) {
      const fs::path c2 = parent / name;
      if (is_hy41_vision_dir(c2)) return fs::canonical(c2).string();
    }
  }
  vfail("--vision requires a Hy4.1 vision pack; pass --vision-model <dir-or-safetensors> "
        "or place Vision-Hy41/ (or Vision-SigLIP2-Q8/ / Vision/) beside the model");
}

Hy41VisionConfig load_hy41_vision_config_from_path(const std::string &pack_path) {
  const fs::path p(pack_path);
  const fs::path dir = fs::is_directory(p) ? p : p.parent_path();
  const fs::path cfg_path = exists_regular(dir / "vision_config.json") ? (dir / "vision_config.json")
                                                                       : (dir / "config.json");
  return load_hy41_vision_config(cfg_path);
}

size_t hy41_vision_scratch_bytes(const Hy41VisionConfig &cfg, int64_t max_pixels) {
  const int64_t mpix = (max_pixels > 0) ? max_pixels : cfg.max_pixels;
  const int64_t patch_area = static_cast<int64_t>(cfg.patch_size) * static_cast<int64_t>(cfg.patch_size);
  const size_t seq = static_cast<size_t>(std::max<int64_t>(1, (mpix + patch_area - 1) / patch_area));
  const size_t seq_pad = (seq + 15u) & ~size_t(15u);
  const size_t mm = static_cast<size_t>(cfg.spatial_merge_size) * static_cast<size_t>(cfg.spatial_merge_size);
  const size_t mseq = (seq + mm - 1u) / mm;
  const size_t mseq_pad = (mseq + 15u) & ~size_t(15u);
  const size_t out_toks = mseq + static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(mseq)))) + 8u;
  const size_t H = static_cast<size_t>(cfg.hidden);
  const size_t I = static_cast<size_t>(cfg.intermediate);
  const size_t P = static_cast<size_t>(cfg.patch_dim());
  const size_t M = static_cast<size_t>(cfg.merge_in_dim());
  const size_t O = static_cast<size_t>(cfg.out_hidden_size);
  size_t bytes = 0;
  bytes += seq_pad * P * (sizeof(float) + sizeof(bf16));
  bytes += seq_pad * H * (sizeof(float) + 5u * sizeof(bf16));  // pos_f32 + pos_bf16 + x + y + xn + attn_o
  bytes += seq_pad * (3u * H + I) * sizeof(bf16);              // qkv + mlp_h
  bytes += mseq_pad * (2u * M + O) * sizeof(bf16);             // merge_in + merge_h + merge_o
  bytes += out_toks * O * sizeof(bf16);                        // final_o
  bytes += std::max(static_cast<size_t>(3u * H) * H, I * H) * sizeof(bf16);  // d_wtmp
  return bytes;
}

// ---- Hy41VisionEncoder::Impl ----------------------------------------------------------------------------------------

struct Hy41VisionEncoder::Impl {
  Hy41VisionConfig cfg;
  Hy41VisionStats stats;
  std::optional<sycl::queue> own_q;
  sycl::queue *gpu_q = nullptr;
  int threads = 16;
  std::mutex enc_mu;

  // Patch embed (BF16 on GPU / FP32 on CPU)
  bf16 *d_pe_w = nullptr;
  bf16 *d_pe_b = nullptr;
  std::vector<float> h_pe_w;
  std::vector<float> h_pe_b;

  // Learned positional embedding [pos_edge * pos_edge, hidden] (row 0 CLS dropped) kept in FP32 on host
  std::vector<float> h_pos_table;

  // 27 SigLIP2 encoder blocks
  std::vector<BlockWeights> blocks;

  // Perceive PatchMerger
  bf16 *d_perceive_norm = nullptr;
  bf16 *d_p0_w = nullptr;
  bf16 *d_p0_b = nullptr;
  bf16 *d_p2_w = nullptr;
  bf16 *d_p2_b = nullptr;
  bf16 *d_newline = nullptr;
  std::vector<float> h_perceive_norm;
  std::vector<float> h_p0_w;
  std::vector<float> h_p0_b;
  std::vector<float> h_p2_w;
  std::vector<float> h_p2_b;
  std::vector<float> h_newline;

  // Owned static GPU pointers
  std::vector<void *> gpu_ptrs;
  float *d_scale = nullptr;
  bf16 *d_wtmp = nullptr;
  size_t wtmp_elems = 0;

  // Dynamic GPU sequence scratch
  size_t sc_seq_cap = 0;
  size_t sc_mseq_cap = 0;
  size_t sc_out_cap = 0;
  size_t dyn_bytes = 0;
  float *d_patches_f32 = nullptr;
  bf16 *d_patches_bf16 = nullptr;
  float *d_pos_f32 = nullptr;
  bf16 *d_pos_bf16 = nullptr;
  bf16 *d_x = nullptr;
  bf16 *d_y = nullptr;
  bf16 *d_xn = nullptr;
  bf16 *d_qkv = nullptr;
  bf16 *d_attn_o = nullptr;
  bf16 *d_mlp_h = nullptr;
  bf16 *d_merge_in = nullptr;
  bf16 *d_merge_h = nullptr;
  bf16 *d_merge_o = nullptr;
  bf16 *d_final_o = nullptr;

  template <typename T>
  T *alloc_gpu(size_t count) {
    T *p = sycl::malloc_device<T>(count, *gpu_q);
    if (!p) vfail("sycl::malloc_device failed (" + std::to_string(count * sizeof(T)) + " bytes)");
    gpu_ptrs.push_back(p);
    stats.gpu_bytes += count * sizeof(T);
    return p;
  }

  template <typename T>
  T *alloc_dyn(size_t count) {
    T *p = sycl::malloc_device<T>(count, *gpu_q);
    if (!p) vfail("sycl::malloc_device (scratch) failed (" + std::to_string(count * sizeof(T)) + " bytes)");
    dyn_bytes += count * sizeof(T);
    stats.gpu_bytes += count * sizeof(T);
    return p;
  }

  void free_dyn_scratch() {
    if (!gpu_q) return;
    auto fre = [&](auto *&p) {
      if (p) {
        sycl::free(p, *gpu_q);
        p = nullptr;
      }
    };
    fre(d_patches_f32);
    fre(d_patches_bf16);
    fre(d_pos_f32);
    fre(d_pos_bf16);
    fre(d_x);
    fre(d_y);
    fre(d_xn);
    fre(d_qkv);
    fre(d_attn_o);
    fre(d_mlp_h);
    fre(d_merge_in);
    fre(d_merge_h);
    fre(d_merge_o);
    fre(d_final_o);
    if (stats.gpu_bytes >= dyn_bytes) stats.gpu_bytes -= dyn_bytes;
    dyn_bytes = 0;
    sc_seq_cap = 0;
    sc_mseq_cap = 0;
    sc_out_cap = 0;
  }

  void ensure_dyn_scratch(size_t seq, size_t mseq, size_t out_toks) {
    if (seq <= sc_seq_cap && mseq <= sc_mseq_cap && out_toks <= sc_out_cap) return;
    free_dyn_scratch();
    const size_t H = static_cast<size_t>(cfg.hidden);
    const size_t I = static_cast<size_t>(cfg.intermediate);
    const size_t P = static_cast<size_t>(cfg.patch_dim());
    const size_t M = static_cast<size_t>(cfg.merge_in_dim());
    const size_t O = static_cast<size_t>(cfg.out_hidden_size);
    d_patches_f32 = alloc_dyn<float>(seq * P);
    d_patches_bf16 = alloc_dyn<bf16>(seq * P);
    d_pos_f32 = alloc_dyn<float>(seq * H);
    d_pos_bf16 = alloc_dyn<bf16>(seq * H);
    d_x = alloc_dyn<bf16>(seq * H);
    d_y = alloc_dyn<bf16>(seq * H);
    d_xn = alloc_dyn<bf16>(seq * H);
    d_qkv = alloc_dyn<bf16>(seq * 3 * H);
    d_attn_o = alloc_dyn<bf16>(seq * H);
    d_mlp_h = alloc_dyn<bf16>(seq * I);
    d_merge_in = alloc_dyn<bf16>(mseq * M);
    d_merge_h = alloc_dyn<bf16>(mseq * M);
    d_merge_o = alloc_dyn<bf16>(mseq * O);
    d_final_o = alloc_dyn<bf16>(out_toks * O);
    sc_seq_cap = seq;
    sc_mseq_cap = mseq;
    sc_out_cap = out_toks;
  }

  ~Impl() {
    if (gpu_q) {
      try {
        gpu_q->wait();
      } catch (...) {
      }
      free_dyn_scratch();
      for (void *p : gpu_ptrs) {
        if (p) sycl::free(p, *gpu_q);
      }
      gpu_ptrs.clear();
      kernels::vit_release_queue(*gpu_q);
      gpu_q = nullptr;
    }
    own_q.reset();
  }

  void load_linear(const VisionWeightSource &ck, const std::string &base, int exp_n, int exp_k,
                   LinearWeight &dst) {
    dst.n = exp_n;
    dst.k = exp_k;
    const auto b_bf16 = read_tensor_bf16(ck, base + ".bias");
    if (static_cast<int>(b_bf16.size()) != exp_n) vfail("bias size mismatch for " + base);
    if (!stats.cpu_offload) {
      dst.d_bias = alloc_gpu<bf16>(static_cast<size_t>(exp_n));
      gpu_q->memcpy(dst.d_bias, b_bf16.data(), static_cast<size_t>(exp_n) * sizeof(bf16)).wait();
    } else {
      dst.h_bias.resize(static_cast<size_t>(exp_n));
      for (int i = 0; i < exp_n; ++i) dst.h_bias[static_cast<size_t>(i)] = static_cast<float>(b_bf16[static_cast<size_t>(i)]);
      stats.host_bytes += dst.h_bias.size() * sizeof(float);
    }

    if (const auto *qti = ck.find(base + ".q")) {
      const auto &sti = ck.at(base + ".s");
      if ((exp_k % cfg.group) != 0)
        vfail("Q8 input dim not divisible by group for " + base);
      if (qti->shape.size() != 2 || qti->shape[0] != exp_n || qti->shape[1] != exp_k)
        vfail("Q8 shape mismatch for " + base);
      const int ng = exp_k / cfg.group;
      if (sti.shape.size() != 2 || sti.shape[0] != exp_n || sti.shape[1] != ng)
        vfail("Q8 scale shape mismatch for " + base);
      const auto qraw = ck.read_bytes(*qti);
      const auto sraw = read_tensor_f32(ck, base + ".s");
      dst.is_q8 = true;
      ++stats.q8_modules;
      if (!stats.cpu_offload) {
        dst.d_q8 = alloc_gpu<int8_t>(qraw.size());
        dst.d_sc = alloc_gpu<float>(sraw.size());
        gpu_q->memcpy(dst.d_q8, qraw.data(), qraw.size()).wait();
        gpu_q->memcpy(dst.d_sc, sraw.data(), sraw.size() * sizeof(float)).wait();
      } else {
        dst.h_q8.resize(qraw.size());
        std::memcpy(dst.h_q8.data(), qraw.data(), qraw.size());
        dst.h_sc = std::move(sraw);
        stats.host_bytes += dst.h_q8.size() + dst.h_sc.size() * sizeof(float);
      }
    } else {
      const auto &wti = ck.at(base + ".weight");
      if (wti.shape.size() != 2 || wti.shape[0] != exp_n || wti.shape[1] != exp_k)
        vfail("BF16 weight shape mismatch for " + base);
      dst.is_q8 = false;
      ++stats.bf16_tensors;
      if (!stats.cpu_offload) {
        const auto w = read_tensor_bf16(ck, base + ".weight");
        dst.d_bf16 = alloc_gpu<bf16>(w.size());
        gpu_q->memcpy(dst.d_bf16, w.data(), w.size() * sizeof(bf16)).wait();
      } else {
        dst.h_f32 = read_tensor_f32(ck, base + ".weight");
        stats.host_bytes += dst.h_f32.size() * sizeof(float);
      }
    }
  }

  void load_fused_qkv(const VisionWeightSource &ck, const std::string &prefix, int H, LinearWeight &dst) {
    const std::string qk = prefix + "q_proj";
    const std::string kk = prefix + "k_proj";
    const std::string vk = prefix + "v_proj";
    dst.n = 3 * H;
    dst.k = H;
    const auto bq = read_tensor_bf16(ck, qk + ".bias");
    const auto bk = read_tensor_bf16(ck, kk + ".bias");
    const auto bv = read_tensor_bf16(ck, vk + ".bias");
    std::vector<bf16> bcat(static_cast<size_t>(3 * H));
    std::memcpy(bcat.data() + 0 * H, bq.data(), static_cast<size_t>(H) * sizeof(bf16));
    std::memcpy(bcat.data() + 1 * H, bk.data(), static_cast<size_t>(H) * sizeof(bf16));
    std::memcpy(bcat.data() + 2 * H, bv.data(), static_cast<size_t>(H) * sizeof(bf16));
    if (!stats.cpu_offload) {
      dst.d_bias = alloc_gpu<bf16>(bcat.size());
      gpu_q->memcpy(dst.d_bias, bcat.data(), bcat.size() * sizeof(bf16)).wait();
    } else {
      dst.h_bias.resize(bcat.size());
      for (size_t i = 0; i < bcat.size(); ++i) dst.h_bias[i] = static_cast<float>(bcat[i]);
      stats.host_bytes += dst.h_bias.size() * sizeof(float);
    }

    if (ck.find(qk + ".q") && ck.find(kk + ".q") && ck.find(vk + ".q")) {
      if ((H % cfg.group) != 0) vfail("QKV Q8 hidden not divisible by group");
      const int ng = H / cfg.group;
      const auto qq = ck.read_bytes(ck.at(qk + ".q"));
      const auto kq = ck.read_bytes(ck.at(kk + ".q"));
      const auto vq = ck.read_bytes(ck.at(vk + ".q"));
      const auto qs = read_tensor_f32(ck, qk + ".s");
      const auto ks = read_tensor_f32(ck, kk + ".s");
      const auto vs = read_tensor_f32(ck, vk + ".s");
      const size_t w_sz = static_cast<size_t>(H) * H;
      const size_t s_sz = static_cast<size_t>(H) * ng;
      if (qq.size() != w_sz || kq.size() != w_sz || vq.size() != w_sz ||
          qs.size() != s_sz || ks.size() != s_sz || vs.size() != s_sz)
        vfail("QKV Q8 size mismatch at " + prefix);
      std::vector<int8_t> qcat(3 * w_sz);
      std::memcpy(qcat.data() + 0 * w_sz, qq.data(), w_sz);
      std::memcpy(qcat.data() + 1 * w_sz, kq.data(), w_sz);
      std::memcpy(qcat.data() + 2 * w_sz, vq.data(), w_sz);
      std::vector<float> scat(3 * s_sz);
      std::memcpy(scat.data() + 0 * s_sz, qs.data(), s_sz * sizeof(float));
      std::memcpy(scat.data() + 1 * s_sz, ks.data(), s_sz * sizeof(float));
      std::memcpy(scat.data() + 2 * s_sz, vs.data(), s_sz * sizeof(float));
      dst.is_q8 = true;
      stats.q8_modules += 3;
      if (!stats.cpu_offload) {
        dst.d_q8 = alloc_gpu<int8_t>(qcat.size());
        dst.d_sc = alloc_gpu<float>(scat.size());
        gpu_q->memcpy(dst.d_q8, qcat.data(), qcat.size()).wait();
        gpu_q->memcpy(dst.d_sc, scat.data(), scat.size() * sizeof(float)).wait();
      } else {
        dst.h_q8 = std::move(qcat);
        dst.h_sc = std::move(scat);
        stats.host_bytes += dst.h_q8.size() + dst.h_sc.size() * sizeof(float);
      }
    } else {
      const auto qw = read_tensor_bf16(ck, qk + ".weight");
      const auto kw = read_tensor_bf16(ck, kk + ".weight");
      const auto vw = read_tensor_bf16(ck, vk + ".weight");
      const size_t w_sz = static_cast<size_t>(H) * H;
      std::vector<bf16> wcat(3 * w_sz);
      std::memcpy(wcat.data() + 0 * w_sz, qw.data(), w_sz * sizeof(bf16));
      std::memcpy(wcat.data() + 1 * w_sz, kw.data(), w_sz * sizeof(bf16));
      std::memcpy(wcat.data() + 2 * w_sz, vw.data(), w_sz * sizeof(bf16));
      dst.is_q8 = false;
      stats.bf16_tensors += 3;
      if (!stats.cpu_offload) {
        dst.d_bf16 = alloc_gpu<bf16>(wcat.size());
        gpu_q->memcpy(dst.d_bf16, wcat.data(), wcat.size() * sizeof(bf16)).wait();
      } else {
        dst.h_f32.resize(wcat.size());
        for (size_t i = 0; i < wcat.size(); ++i) dst.h_f32[i] = static_cast<float>(wcat[i]);
        stats.host_bytes += dst.h_f32.size() * sizeof(float);
      }
    }
  }

  void run_linear_gpu(int m, const bf16 *a, const LinearWeight &w, kernels::VitAct act,
                      const bf16 *res, bf16 *out) {
    const bf16 *wptr = w.d_bf16;
    if (w.is_q8) {
      gpu_dequant_s8_to_bf16(*gpu_q, w.n, w.k, cfg.group, w.d_q8, w.d_sc, d_wtmp);
      wptr = d_wtmp;
    }
    kernels::vit_linear(*gpu_q, m, w.n, w.k, a, w.k, wptr, w.d_bias, act, res, out, w.n);
  }

  void run_linear_cpu(int m, const float *a, const LinearWeight &w, kernels::VitAct act,
                      const float *res, float *out, std::vector<float> &wtmp) {
    const float *wptr = w.h_f32.data();
    if (w.is_q8) {
      wtmp.resize(static_cast<size_t>(w.n) * w.k);
      cpu_dequant_s8_to_f32(w.n, w.k, cfg.group, w.h_q8.data(), w.h_sc.data(), wtmp.data(), threads);
      wptr = wtmp.data();
    }
    kernels::vit_linear_cpu(m, w.n, w.k, a, w.k, wptr, w.h_bias.data(), act, res, out, w.n);
  }

  void run_forward_gpu(const float *patches_f32, int grid_h, int grid_w,
                       std::vector<float> *out_emb_pos, std::vector<float> *out_vit_last,
                       std::vector<uint16_t> &out_bf16, int &out_tokens) {
    const int seq = grid_h * grid_w;
    const int seq_pad = (seq + 15) & ~15;
    const int m = cfg.spatial_merge_size;
    const int mh = grid_h / m;
    const int mw = grid_w / m;
    const int mseq = mh * mw;
    const int mseq_pad = (mseq + 15) & ~15;
    out_tokens = mh * (mw + 1);
    const int H = cfg.hidden;
    const int I = cfg.intermediate;
    const int P = cfg.patch_dim();
    const int Mdim = cfg.merge_in_dim();
    const int Odim = cfg.out_hidden_size;

    ensure_dyn_scratch(static_cast<size_t>(seq_pad), static_cast<size_t>(mseq_pad), static_cast<size_t>(out_tokens));

    // 1. PatchEmbed + bilinear interpolated 128x128 learned position_embedding
    std::vector<float> pos_f32;
    interpolate_hy41_pos_embed_f32(h_pos_table.data(), cfg.pos_edge(), H, grid_h, grid_w, pos_f32);
    gpu_q->memcpy(d_patches_f32, patches_f32, static_cast<size_t>(seq) * P * sizeof(float));
    gpu_q->memcpy(d_pos_f32, pos_f32.data(), static_cast<size_t>(seq) * H * sizeof(float));
    gpu_f32_to_bf16(*gpu_q, static_cast<size_t>(seq) * P, d_patches_f32, d_patches_bf16);
    gpu_f32_to_bf16(*gpu_q, static_cast<size_t>(seq) * H, d_pos_f32, d_pos_bf16);
    if (seq_pad > seq) {
      const size_t pad = static_cast<size_t>(seq_pad - seq);
      gpu_q->memset(d_patches_bf16 + static_cast<size_t>(seq) * P, 0, pad * P * sizeof(bf16));
      gpu_q->memset(d_pos_bf16 + static_cast<size_t>(seq) * H, 0, pad * H * sizeof(bf16));
      gpu_q->memset(d_x + static_cast<size_t>(seq) * H, 0, pad * H * sizeof(bf16));
      gpu_q->memset(d_y + static_cast<size_t>(seq) * H, 0, pad * H * sizeof(bf16));
      gpu_q->memset(d_xn + static_cast<size_t>(seq) * H, 0, pad * H * sizeof(bf16));
      gpu_q->memset(d_attn_o + static_cast<size_t>(seq) * H, 0, pad * H * sizeof(bf16));
      gpu_q->memset(d_mlp_h + static_cast<size_t>(seq) * I, 0, pad * I * sizeof(bf16));
    }
    if (mseq_pad > mseq) {
      const size_t mpad = static_cast<size_t>(mseq_pad - mseq);
      gpu_q->memset(d_merge_in + static_cast<size_t>(mseq) * Mdim, 0, mpad * Mdim * sizeof(bf16));
      gpu_q->memset(d_merge_h + static_cast<size_t>(mseq) * Mdim, 0, mpad * Mdim * sizeof(bf16));
    }

    kernels::vit_linear(*gpu_q, seq_pad, H, P, d_patches_bf16, P, d_pe_w, d_pe_b,
                        kernels::VitAct::none, nullptr, d_x, H);
    gpu_add_bf16_inplace(*gpu_q, static_cast<size_t>(seq) * H, d_x, d_pos_bf16);

    if (out_emb_pos) {
      std::vector<uint16_t> tmp(static_cast<size_t>(seq) * H);
      gpu_q->memcpy(tmp.data(), d_x, tmp.size() * sizeof(uint16_t)).wait();
      out_emb_pos->resize(tmp.size());
      for (size_t i = 0; i < tmp.size(); ++i) (*out_emb_pos)[i] = bf16_bits_to_f32(tmp[i]);
    }

    // 2. 27 SigLIP2 encoder blocks (non-aliasing ping-pong d_x <-> d_y!)
    for (int l = 0; l < cfg.layers; ++l) {
      const auto &b = blocks[static_cast<size_t>(l)];
      kernels::vit_layer_norm(*gpu_q, seq, H, d_x, b.d_ln1_w, b.d_ln1_b, cfg.layer_norm_eps, d_xn);
      run_linear_gpu(seq_pad, d_xn, b.wqkv, kernels::VitAct::none, nullptr, d_qkv);
      kernels::vit_attention(*gpu_q, seq, cfg.heads, cfg.head_dim(), d_qkv, d_scale, d_attn_o);
      run_linear_gpu(seq_pad, d_attn_o, b.wo, kernels::VitAct::none, d_x, d_y);

      kernels::vit_layer_norm(*gpu_q, seq, H, d_y, b.d_ln2_w, b.d_ln2_b, cfg.layer_norm_eps, d_xn);
      run_linear_gpu(seq_pad, d_xn, b.fc1, kernels::VitAct::gelu_erf, nullptr, d_mlp_h);
      run_linear_gpu(seq_pad, d_mlp_h, b.fc2, kernels::VitAct::none, d_y, d_x);
    }

    if (out_vit_last) {
      std::vector<uint16_t> tmp(static_cast<size_t>(seq) * H);
      gpu_q->memcpy(tmp.data(), d_x, tmp.size() * sizeof(uint16_t)).wait();
      out_vit_last->resize(tmp.size());
      for (size_t i = 0; i < tmp.size(); ++i) (*out_vit_last)[i] = bf16_bits_to_f32(tmp[i]);
    }

    // 3. Perceive PatchMerger: RMSNorm -> 2x2 unfold -> proj.0 + GELU-erf -> proj.2 -> append image_newline
    gpu_rmsnorm_bf16(*gpu_q, seq, H, d_x, d_perceive_norm, cfg.rms_norm_eps, d_xn);
    gpu_unfold_merge_bf16(*gpu_q, grid_h, grid_w, H, m, d_xn, d_merge_in);
    kernels::vit_linear(*gpu_q, mseq_pad, Mdim, Mdim, d_merge_in, Mdim, d_p0_w, d_p0_b,
                        kernels::VitAct::gelu_erf, nullptr, d_merge_h, Mdim);
    kernels::vit_linear(*gpu_q, mseq_pad, Odim, Mdim, d_merge_h, Mdim, d_p2_w, d_p2_b,
                        kernels::VitAct::none, nullptr, d_merge_o, Odim);
    gpu_append_newline_bf16(*gpu_q, mh, mw, Odim, d_merge_o, d_newline, d_final_o);

    out_bf16.resize(static_cast<size_t>(out_tokens) * Odim);
    gpu_q->memcpy(out_bf16.data(), d_final_o, out_bf16.size() * sizeof(uint16_t)).wait();
  }

  void run_forward_cpu(const float *patches_f32, int grid_h, int grid_w,
                       std::vector<float> *out_emb_pos, std::vector<float> *out_vit_last,
                       std::vector<uint16_t> &out_bf16, int &out_tokens) {
    const int seq = grid_h * grid_w;
    const int m = cfg.spatial_merge_size;
    const int mh = grid_h / m;
    const int mw = grid_w / m;
    const int mseq = mh * mw;
    out_tokens = mh * (mw + 1);
    const int H = cfg.hidden;
    const int I = cfg.intermediate;
    const int P = cfg.patch_dim();
    const int Mdim = cfg.merge_in_dim();
    const int Odim = cfg.out_hidden_size;

    std::vector<float> x(static_cast<size_t>(seq) * H);
    std::vector<float> y(static_cast<size_t>(seq) * H);
    std::vector<float> xn(static_cast<size_t>(seq) * H);
    std::vector<float> qkv(static_cast<size_t>(seq) * 3 * H);
    std::vector<float> attn_o(static_cast<size_t>(seq) * H);
    std::vector<float> mlp_h(static_cast<size_t>(seq) * I);
    std::vector<float> wtmp;

    // 1. PatchEmbed + interpolated pos_embed
    kernels::vit_linear_cpu(seq, H, P, patches_f32, P, h_pe_w.data(), h_pe_b.data(),
                            kernels::VitAct::none, nullptr, x.data(), H);
    std::vector<float> pos_f32;
    interpolate_hy41_pos_embed_f32(h_pos_table.data(), cfg.pos_edge(), H, grid_h, grid_w, pos_f32);
    for (size_t i = 0; i < x.size(); ++i) x[i] += pos_f32[i];
    if (out_emb_pos) *out_emb_pos = x;

    // 2. 27 SigLIP2 encoder blocks (non-aliasing ping-pong x <-> y)
    for (int l = 0; l < cfg.layers; ++l) {
      const auto &b = blocks[static_cast<size_t>(l)];
      cpu_layernorm_f32(seq, H, x.data(), b.h_ln1_w.data(), b.h_ln1_b.data(), cfg.layer_norm_eps, xn.data(), threads);
      run_linear_cpu(seq, xn.data(), b.wqkv, kernels::VitAct::none, nullptr, qkv.data(), wtmp);
      cpu_sdpa_f32(seq, cfg.heads, cfg.head_dim(), qkv.data(), attn_o.data(), threads);
      run_linear_cpu(seq, attn_o.data(), b.wo, kernels::VitAct::none, x.data(), y.data(), wtmp);

      cpu_layernorm_f32(seq, H, y.data(), b.h_ln2_w.data(), b.h_ln2_b.data(), cfg.layer_norm_eps, xn.data(), threads);
      run_linear_cpu(seq, xn.data(), b.fc1, kernels::VitAct::gelu_erf, nullptr, mlp_h.data(), wtmp);
      run_linear_cpu(seq, mlp_h.data(), b.fc2, kernels::VitAct::none, y.data(), x.data(), wtmp);
    }
    if (out_vit_last) *out_vit_last = x;

    // 3. Perceive PatchMerger
    cpu_rmsnorm_f32(seq, H, x.data(), h_perceive_norm.data(), cfg.rms_norm_eps, xn.data(), threads);
    std::vector<float> merge_in;
    unfold_hy41_merge_f32(xn.data(), grid_h, grid_w, H, m, merge_in);
    std::vector<float> merge_h(static_cast<size_t>(mseq) * Mdim);
    std::vector<float> merge_o(static_cast<size_t>(mseq) * Odim);
    kernels::vit_linear_cpu(mseq, Mdim, Mdim, merge_in.data(), Mdim, h_p0_w.data(), h_p0_b.data(),
                            kernels::VitAct::gelu_erf, nullptr, merge_h.data(), Mdim);
    kernels::vit_linear_cpu(mseq, Odim, Mdim, merge_h.data(), Mdim, h_p2_w.data(), h_p2_b.data(),
                            kernels::VitAct::none, nullptr, merge_o.data(), Odim);

    out_bf16.resize(static_cast<size_t>(out_tokens) * Odim);
    for (int r = 0; r < mh; ++r) {
      for (int c = 0; c < mw; ++c) {
        const float *src = merge_o.data() + (static_cast<size_t>(r) * mw + c) * Odim;
        uint16_t *dst = out_bf16.data() + (static_cast<size_t>(r) * (mw + 1) + c) * Odim;
        for (int d = 0; d < Odim; ++d) dst[d] = f32_to_bf16_bits(src[d]);
      }
      uint16_t *nl_dst = out_bf16.data() + (static_cast<size_t>(r) * (mw + 1) + mw) * Odim;
      for (int d = 0; d < Odim; ++d) nl_dst[d] = f32_to_bf16_bits(h_newline[static_cast<size_t>(d)]);
    }
  }
};

// ---- Public Hy41VisionEncoder Methods -------------------------------------------------------------------------------

Hy41VisionEncoder::Hy41VisionEncoder(sycl::queue *gpu_q, const std::string &pack_dir,
                                     bool cpu_offload, int threads)
    : impl_(std::make_unique<Impl>()) {
  const auto t0 = std::chrono::steady_clock::now();
  if (!cpu_offload) {
    if (!gpu_q) vfail("gpu_q must be non-null when cpu_offload == false");
    // Dedicated in-order queue with enable_profiling(): isolates HTTP-thread vision work from
    // Model::vision_queue() AND satisfies oneDNN v3.13.2 + NEO 26.44 sycl_interop::execute().
    // Construct with an isolated single-device sycl::context (do not share Fabric multi-card interop context)
    // so vision oneDNN/UMF teardown is completely independent of Model::~Model() under UR Level Zero v1.
    impl_->own_q.emplace(
        gpu_q->get_device(),
        sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
    impl_->gpu_q = &*impl_->own_q;
  }
  impl_->threads = std::max(1, threads);
  impl_->stats.cpu_offload = cpu_offload;

  fs::path p(pack_dir);
  fs::path dir = fs::is_directory(p) ? p : p.parent_path();
  fs::path cfg_path = exists_regular(dir / "vision_config.json") ? (dir / "vision_config.json")
                                                                 : (dir / "config.json");
  impl_->cfg = load_hy41_vision_config(cfg_path);
  impl_->stats.layers = impl_->cfg.layers;

  const auto ck = VisionWeightSource::open(p);
  const int H = impl_->cfg.hidden;
  const int I = impl_->cfg.intermediate;
  const int P = impl_->cfg.patch_dim();
  const int Mdim = impl_->cfg.merge_in_dim();
  const int Odim = impl_->cfg.out_hidden_size;

  // 1. Patch embedding & learned position_embedding
  {
    const auto &pe_ti = ck.at("vit.embeddings.patch_embedding.weight");
    if (pe_ti.numel() != static_cast<int64_t>(H) * P) vfail("patch_embedding.weight numel mismatch");
    if (!cpu_offload) {
      const auto pe_w = read_tensor_bf16(ck, "vit.embeddings.patch_embedding.weight");
      const auto pe_b = read_tensor_bf16(ck, "vit.embeddings.patch_embedding.bias");
      impl_->d_pe_w = impl_->alloc_gpu<bf16>(pe_w.size());
      impl_->d_pe_b = impl_->alloc_gpu<bf16>(pe_b.size());
      impl_->gpu_q->memcpy(impl_->d_pe_w, pe_w.data(), pe_w.size() * sizeof(bf16)).wait();
      impl_->gpu_q->memcpy(impl_->d_pe_b, pe_b.data(), pe_b.size() * sizeof(bf16)).wait();
    } else {
      impl_->h_pe_w = read_tensor_f32(ck, "vit.embeddings.patch_embedding.weight");
      impl_->h_pe_b = read_tensor_f32(ck, "vit.embeddings.patch_embedding.bias");
      impl_->stats.host_bytes += (impl_->h_pe_w.size() + impl_->h_pe_b.size()) * sizeof(float);
    }
    ++impl_->stats.bf16_tensors;

    const auto pos_all = read_tensor_f32(ck, "vit.embeddings.position_embedding.weight");
    const size_t grid_pos = static_cast<size_t>(impl_->cfg.pos_edge()) * impl_->cfg.pos_edge();
    if (pos_all.size() != (grid_pos + 1) * static_cast<size_t>(H))
      vfail("position_embedding.weight shape mismatch (expected [edge*edge+1, hidden])");
    // Drop row 0 (unused CLS token), keep [1..grid_pos] for bilinear interpolation
    impl_->h_pos_table.assign(pos_all.begin() + static_cast<std::ptrdiff_t>(H), pos_all.end());
    impl_->stats.host_bytes += impl_->h_pos_table.size() * sizeof(float);
    ++impl_->stats.bf16_tensors;
  }

  // 2. 27 SigLIP2 encoder blocks
  impl_->blocks.resize(static_cast<size_t>(impl_->cfg.layers));
  for (int l = 0; l < impl_->cfg.layers; ++l) {
    const std::string pfx = "vit.layers." + std::to_string(l) + ".";
    auto &b = impl_->blocks[static_cast<size_t>(l)];
    const auto ln1_w = read_tensor_f32(ck, pfx + "input_layernorm.weight");
    const auto ln1_b = read_tensor_f32(ck, pfx + "input_layernorm.bias");
    const auto ln2_w = read_tensor_f32(ck, pfx + "post_attention_layernorm.weight");
    const auto ln2_b = read_tensor_f32(ck, pfx + "post_attention_layernorm.bias");
    if (!cpu_offload) {
      b.d_ln1_w = impl_->alloc_gpu<float>(static_cast<size_t>(H));
      b.d_ln1_b = impl_->alloc_gpu<float>(static_cast<size_t>(H));
      b.d_ln2_w = impl_->alloc_gpu<float>(static_cast<size_t>(H));
      b.d_ln2_b = impl_->alloc_gpu<float>(static_cast<size_t>(H));
      impl_->gpu_q->memcpy(b.d_ln1_w, ln1_w.data(), static_cast<size_t>(H) * sizeof(float)).wait();
      impl_->gpu_q->memcpy(b.d_ln1_b, ln1_b.data(), static_cast<size_t>(H) * sizeof(float)).wait();
      impl_->gpu_q->memcpy(b.d_ln2_w, ln2_w.data(), static_cast<size_t>(H) * sizeof(float)).wait();
      impl_->gpu_q->memcpy(b.d_ln2_b, ln2_b.data(), static_cast<size_t>(H) * sizeof(float)).wait();
    } else {
      b.h_ln1_w = ln1_w;
      b.h_ln1_b = ln1_b;
      b.h_ln2_w = ln2_w;
      b.h_ln2_b = ln2_b;
      impl_->stats.host_bytes += 4 * static_cast<size_t>(H) * sizeof(float);
    }

    impl_->load_fused_qkv(ck, pfx + "self_attn.", H, b.wqkv);
    impl_->load_linear(ck, pfx + "self_attn.o_proj", H, H, b.wo);
    impl_->load_linear(ck, pfx + "mlp.dense_h_to_4h", I, H, b.fc1);
    impl_->load_linear(ck, pfx + "mlp.dense_4h_to_h", H, I, b.fc2);
  }

  // 3. Perceive PatchMerger (vit.perceive.*)
  {
    const auto &p0_ti = ck.at("vit.perceive.proj.0.weight");
    const auto &p2_ti = ck.at("vit.perceive.proj.2.weight");
    if (p0_ti.numel() != static_cast<int64_t>(Mdim) * Mdim) vfail("perceive.proj.0.weight numel mismatch");
    if (p2_ti.numel() != static_cast<int64_t>(Odim) * Mdim) vfail("perceive.proj.2.weight numel mismatch");
    if (!cpu_offload) {
      const auto pn = read_tensor_bf16(ck, "vit.perceive.norm.weight");
      const auto p0w = read_tensor_bf16(ck, "vit.perceive.proj.0.weight");
      const auto p0b = read_tensor_bf16(ck, "vit.perceive.proj.0.bias");
      const auto p2w = read_tensor_bf16(ck, "vit.perceive.proj.2.weight");
      const auto p2b = read_tensor_bf16(ck, "vit.perceive.proj.2.bias");
      const auto nl = read_tensor_bf16(ck, "vit.perceive.image_newline");
      impl_->d_perceive_norm = impl_->alloc_gpu<bf16>(pn.size());
      impl_->d_p0_w = impl_->alloc_gpu<bf16>(p0w.size());
      impl_->d_p0_b = impl_->alloc_gpu<bf16>(p0b.size());
      impl_->d_p2_w = impl_->alloc_gpu<bf16>(p2w.size());
      impl_->d_p2_b = impl_->alloc_gpu<bf16>(p2b.size());
      impl_->d_newline = impl_->alloc_gpu<bf16>(nl.size());
      impl_->gpu_q->memcpy(impl_->d_perceive_norm, pn.data(), pn.size() * sizeof(bf16)).wait();
      impl_->gpu_q->memcpy(impl_->d_p0_w, p0w.data(), p0w.size() * sizeof(bf16)).wait();
      impl_->gpu_q->memcpy(impl_->d_p0_b, p0b.data(), p0b.size() * sizeof(bf16)).wait();
      impl_->gpu_q->memcpy(impl_->d_p2_w, p2w.data(), p2w.size() * sizeof(bf16)).wait();
      impl_->gpu_q->memcpy(impl_->d_p2_b, p2b.data(), p2b.size() * sizeof(bf16)).wait();
      impl_->gpu_q->memcpy(impl_->d_newline, nl.data(), nl.size() * sizeof(bf16)).wait();

      impl_->d_scale = impl_->alloc_gpu<float>(1);
      const float sc = 1.0f / std::sqrt(static_cast<float>(impl_->cfg.head_dim()));
      impl_->gpu_q->memcpy(impl_->d_scale, &sc, sizeof(float)).wait();
      if (impl_->stats.q8_modules > 0) {
        impl_->wtmp_elems = std::max(static_cast<size_t>(3 * H) * H, static_cast<size_t>(I) * H);
        impl_->d_wtmp = impl_->alloc_gpu<bf16>(impl_->wtmp_elems);
      }
    } else {
      impl_->h_perceive_norm = read_tensor_f32(ck, "vit.perceive.norm.weight");
      impl_->h_p0_w = read_tensor_f32(ck, "vit.perceive.proj.0.weight");
      impl_->h_p0_b = read_tensor_f32(ck, "vit.perceive.proj.0.bias");
      impl_->h_p2_w = read_tensor_f32(ck, "vit.perceive.proj.2.weight");
      impl_->h_p2_b = read_tensor_f32(ck, "vit.perceive.proj.2.bias");
      impl_->h_newline = read_tensor_f32(ck, "vit.perceive.image_newline");
      impl_->stats.host_bytes +=
          (impl_->h_perceive_norm.size() + impl_->h_p0_w.size() + impl_->h_p0_b.size() +
           impl_->h_p2_w.size() + impl_->h_p2_b.size() + impl_->h_newline.size()) *
          sizeof(float);
    }
    impl_->stats.bf16_tensors += 4;
  }

  impl_->stats.load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Hy41VisionEncoder::~Hy41VisionEncoder() = default;

const Hy41VisionConfig &Hy41VisionEncoder::config() const { return impl_->cfg; }
const Hy41VisionStats &Hy41VisionEncoder::stats() const { return impl_->stats; }

bool Hy41VisionEncoder::encode_patches_taps(const float *patches_f32, int grid_h, int grid_w,
                                            std::vector<float> &out_emb_pos,
                                            std::vector<float> &out_vit_last,
                                            std::vector<uint16_t> &out_bf16, int &out_tokens,
                                            double &encode_ms, std::string &err) {
  std::lock_guard<std::mutex> lk(impl_->enc_mu);
  try {
    const int m = impl_->cfg.spatial_merge_size;
    if (!patches_f32 || grid_h <= 0 || grid_w <= 0 || (grid_h % m) != 0 || (grid_w % m) != 0) {
      err = "invalid patch grid dimensions (must be positive multiples of spatial_merge_size)";
      return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (impl_->stats.cpu_offload) {
      impl_->run_forward_cpu(patches_f32, grid_h, grid_w, &out_emb_pos, &out_vit_last, out_bf16, out_tokens);
    } else {
      impl_->run_forward_gpu(patches_f32, grid_h, grid_w, &out_emb_pos, &out_vit_last, out_bf16, out_tokens);
    }
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
}

bool Hy41VisionEncoder::encode_patches(const float *patches_f32, int grid_h, int grid_w,
                                       std::vector<uint16_t> &out_bf16, int &out_tokens,
                                       double &encode_ms, std::string &err) {
  std::lock_guard<std::mutex> lk(impl_->enc_mu);
  try {
    const int m = impl_->cfg.spatial_merge_size;
    if (!patches_f32 || grid_h <= 0 || grid_w <= 0 || (grid_h % m) != 0 || (grid_w % m) != 0) {
      err = "invalid patch grid dimensions (must be positive multiples of spatial_merge_size)";
      return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (impl_->stats.cpu_offload) {
      impl_->run_forward_cpu(patches_f32, grid_h, grid_w, nullptr, nullptr, out_bf16, out_tokens);
    } else {
      impl_->run_forward_gpu(patches_f32, grid_h, grid_w, nullptr, nullptr, out_bf16, out_tokens);
    }
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
}

bool Hy41VisionEncoder::encode(const util::Image &img, std::vector<uint16_t> &out_bf16,
                               Hy41GridPlan &plan, double &encode_ms, std::string &err,
                               int64_t max_pixels_override) {
  try {
    std::vector<float> patches;
    preprocess_hy41_image(img, impl_->cfg, patches, plan, max_pixels_override);
    int out_tokens = 0;
    return encode_patches(patches.data(), plan.grid_h, plan.grid_w, out_bf16, out_tokens, encode_ms, err);
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
}

}  // namespace xenithium::vision
