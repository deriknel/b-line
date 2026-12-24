// SPDX-License-Identifier: Apache-2.0
// B-Line native C++20/SYCL Hy4.1-flash DFly2.1 5-Layer KV/Index-Shared Speculative Drafter (1.190 GiB).
// Supports BOTH Intel Arc Battlemage GPU (SYCL) AND pure-C++ 0-VRAM CPU execution.
#include "xenithium/arch/hy41/hy41_dfly21.hpp"
#include "mla_attend.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::arch::hy41 {
namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
namespace fs = std::filesystem;

[[noreturn]] void dfail(const std::string &msg) { throw std::runtime_error("hy41 dfly21: " + msg); }

bool exists_regular(const fs::path &p) {
  std::error_code ec;
  return fs::is_regular_file(p, ec);
}

inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// Exact float8_e4m3fn -> float32 (sign=1, exp=4 bias=7, mant=3, no Inf, 0x7F/0xFF=NaN).
// Device-callable and bit-exact with PyTorch torch.float8_e4m3fn.float().
inline float fp8_e4m3fn_decode_inline(uint8_t bits) {
  const uint32_t s = static_cast<uint32_t>(bits >> 7) << 31;
  const uint32_t e = (bits >> 3) & 0xFu;
  const uint32_t m = bits & 0x7u;
  uint32_t fbits = 0;
  if (e == 0) {
    if (m == 0) {
      fbits = s;
    } else {
      // Subnormal: m * 2^-9
      int shift = 0;
      uint32_t mm = m;
      while ((mm & 0x8u) == 0u) {
        mm <<= 1;
        ++shift;
      }
      const uint32_t fexp = static_cast<uint32_t>(127 - 6 - shift);
      const uint32_t fmant = (mm & 0x7u) << 20;
      fbits = s | (fexp << 23) | fmant;
    }
  } else if (e == 15 && m == 7) {
    fbits = s | 0x7FC00000u;  // canonical quiet NaN
  } else {
    const uint32_t fexp = e + (127u - 7u);
    fbits = s | (fexp << 23) | (m << 20);
  }
  float out = 0.0f;
  std::memcpy(&out, &fbits, sizeof(out));
  return out;
}

// Lightweight self-contained safetensors reader supporting F8_E4M3, BF16, F32, I32, I64.
struct StEntry {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t off0 = 0;
  uint64_t off1 = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
};

struct StFile {
  fs::path path;
  uint64_t data_off = 0;
  std::unordered_map<std::string, StEntry> entries;

  static StFile open(const fs::path &p) {
    StFile sf;
    sf.path = p;
    std::ifstream in(p, std::ios::binary);
    if (!in) dfail("cannot open safetensors: " + p.string());
    const uint64_t fsz = fs::file_size(p);
    if (fsz < 8) dfail("truncated safetensors: " + p.string());
    uint64_t hlen = 0;
    in.read(reinterpret_cast<char *>(&hlen), 8);
    if (!in || hlen == 0 || hlen > (64ULL << 20) || hlen > fsz - 8)
      dfail("invalid safetensors header length in " + p.string());
    std::string hstr(static_cast<size_t>(hlen), '\0');
    in.read(hstr.data(), static_cast<std::streamsize>(hlen));
    if (!in) dfail("failed reading safetensors header: " + p.string());
    sf.data_off = 8 + hlen;

    json::Value root;
    std::string jerr;
    if (!json::parse(hstr, root, &jerr) || !root.is_object())
      dfail("invalid JSON header in " + p.string() + ": " + jerr);
    const uint64_t data_sz = fsz - sf.data_off;
    for (const auto &[k, v] : root.obj) {
      if (k == "__metadata__") continue;
      if (!v.is_object()) dfail("bad tensor metadata: " + k);
      const auto *dt = v.get("dtype");
      const auto *sh = v.get("shape");
      const auto *offs = v.get("data_offsets");
      if (!dt || !dt->is_string() || !sh || !sh->is_array() || !offs || !offs->is_array() ||
          offs->arr.size() != 2)
        dfail("malformed tensor entry: " + k);
      StEntry e;
      e.dtype = dt->str;
      for (const auto &d : sh->arr) {
        if (d.num < 0) dfail("negative shape dim for " + k);
        e.shape.push_back(static_cast<int64_t>(d.num));
      }
      if (offs->arr[0].num < 0 || offs->arr[1].num < 0) dfail("negative offsets for " + k);
      e.off0 = static_cast<uint64_t>(offs->arr[0].num);
      e.off1 = static_cast<uint64_t>(offs->arr[1].num);
      if (e.off1 < e.off0 || e.off1 > data_sz) dfail("out-of-range offsets for " + k);
      sf.entries.emplace(k, std::move(e));
    }
    return sf;
  }

  const StEntry &at(const std::string &name) const {
    auto it = entries.find(name);
    if (it == entries.end()) dfail("missing required tensor: " + name);
    return it->second;
  }

  std::vector<uint8_t> read_raw(const std::string &name) const {
    const auto &e = at(name);
    std::ifstream in(path, std::ios::binary);
    if (!in) dfail("cannot open " + path.string());
    in.seekg(static_cast<std::streamoff>(data_off + e.off0), std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(e.off1 - e.off0));
    if (!in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size())))
      dfail("short read on tensor " + name);
    return buf;
  }

  std::vector<uint16_t> read_bf16_u16(const std::string &name) const {
    const auto &e = at(name);
    const auto raw = read_raw(name);
    const size_t n = static_cast<size_t>(e.numel());
    std::vector<uint16_t> out(n);
    if (e.dtype == "BF16") {
      if (raw.size() != n * 2) dfail("BF16 byte size mismatch: " + name);
      std::memcpy(out.data(), raw.data(), raw.size());
    } else if (e.dtype == "F32") {
      if (raw.size() != n * 4) dfail("F32 byte size mismatch: " + name);
      const auto *src = reinterpret_cast<const float *>(raw.data());
      for (size_t i = 0; i < n; ++i) {
        bf16 b(src[i]);
        std::memcpy(&out[i], &b, 2);
      }
    } else {
      dfail("expected BF16/F32 for " + name + ", got " + e.dtype);
    }
    return out;
  }

  std::vector<float> read_f32(const std::string &name) const {
    const auto &e = at(name);
    const auto raw = read_raw(name);
    const size_t n = static_cast<size_t>(e.numel());
    std::vector<float> out(n);
    if (e.dtype == "BF16") {
      if (raw.size() != n * 2) dfail("BF16 byte size mismatch: " + name);
      const auto *src = reinterpret_cast<const uint16_t *>(raw.data());
      for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(src[i]);
    } else if (e.dtype == "F32") {
      if (raw.size() != n * 4) dfail("F32 byte size mismatch: " + name);
      std::memcpy(out.data(), raw.data(), raw.size());
    } else {
      dfail("expected BF16/F32 for " + name + ", got " + e.dtype);
    }
    return out;
  }
};

Dfly21Config load_dfly_config(const fs::path &cfg_path) {
  Dfly21Config c;
  if (!exists_regular(cfg_path)) return c;
  std::ifstream ifs(cfg_path);
  std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  json::Value root;
  std::string jerr;
  if (!json::parse(raw, root, &jerr) || !root.is_object())
    dfail("invalid JSON in " + cfg_path.string() + ": " + jerr);

  auto gi = [&](const char *k, int def) {
    const json::Value *v = root.get(k);
    return (v && v->is_number()) ? static_cast<int>(std::llround(v->num)) : def;
  };
  auto gf = [&](const char *k, float def) {
    const json::Value *v = root.get(k);
    return (v && v->is_number()) ? static_cast<float>(v->num) : def;
  };
  auto gb = [&](const char *k, bool def) {
    const json::Value *v = root.get(k);
    return (v && v->is_bool()) ? v->b : def;
  };

  c.num_layers = gi("dfly_num_hidden_layers", c.num_layers);
  c.intermediate_size = gi("dfly_intermediate_size", c.intermediate_size);
  c.block_size = gi("dfly_block_size", c.block_size);
  c.mask_token_id = gi("dfly_mask_token_id", c.mask_token_id);
  c.rms_norm_eps = gf("dfly_rms_norm_eps", c.rms_norm_eps);
  c.attn_causal = gb("dfly_attn_causal", c.attn_causal);
  c.attn_post_proj_norm = gb("dfly_attn_post_proj_norm", c.attn_post_proj_norm);
  c.use_mtp_fuse012 = gb("dfly_use_mtp_fuse012", c.use_mtp_fuse012);
  c.sample_from_anchor = gb("dfly_sample_from_anchor", c.sample_from_anchor);
  c.enable_logit_correction = gb("dfly_enable_logit_correction", c.enable_logit_correction);
  c.lc_intermediate_size = gi("dfly_logit_correction_intermediate_size", c.lc_intermediate_size);
  c.lc_rank = gi("dfly_logit_correction_rank", c.lc_rank);
  c.lc_num_slots = gi("dfly_logit_correction_num_slots", c.lc_num_slots);
  c.enable_confidence_head = gb("dfly_enable_confidence_head", c.enable_confidence_head);
  c.confidence_head_with_lc = gb("dfly_confidence_head_with_lc", c.confidence_head_with_lc);
  c.has_own_lm_head = gb("dfly_has_own_lm_head", c.has_own_lm_head);
  c.target_index_topk = gi("dfly_target_index_topk", c.target_index_topk);

  if (const json::Value *arr = root.get("dfly_target_kv_layers"); arr && arr->is_array() && !arr->arr.empty()) {
    c.target_kv_layers.clear();
    for (const auto &el : arr->arr) c.target_kv_layers.push_back(static_cast<int>(std::llround(el.num)));
  }
  if (const json::Value *arr = root.get("dfly_target_index_layer"); arr && arr->is_array() && !arr->arr.empty()) {
    c.target_index_layers.clear();
    for (const auto &el : arr->arr) c.target_index_layers.push_back(static_cast<int>(std::llround(el.num)));
  }
  if (c.num_layers != 5 || c.block_size <= 0 || c.block_size > 8 || c.lc_num_slots <= 0 ||
      c.lc_num_slots > c.block_size || c.kv_lora_rank != 512 || c.lc_rank != 128 ||
      (c.lc_intermediate_size % 128) != 0 || (c.hidden_size % 128) != 0)
    dfail("unsupported DFly2.1 config dimensions");
  return c;
}

// ---- CPU Helpers ----------------------------------------------------------------------------------------------------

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

const std::array<float, 256> &fp8_lut() {
  static const std::array<float, 256> tbl = [] {
    std::array<float, 256> a{};
    for (int i = 0; i < 256; ++i) a[static_cast<size_t>(i)] = fp8_e4m3fn_decode_inline(static_cast<uint8_t>(i));
    return a;
  }();
  return tbl;
}

void cpu_rmsnorm(const float *x, const float *w, int rows, int dim, float eps, float *y) {
  for (int r = 0; r < rows; ++r) {
    const float *xr = x + static_cast<size_t>(r) * dim;
    float *yr = y + static_cast<size_t>(r) * dim;
    double s2 = 0.0;
    for (int c = 0; c < dim; ++c) s2 += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(s2 / static_cast<double>(dim)) + eps);
    for (int c = 0; c < dim; ++c) yr[c] = xr[c] * inv * w[c];
  }
}

void cpu_gemm_bf16(int m, int n, int k, const float *a, const uint16_t *w_bf16, float *out, int threads) {
  cpu_parallel_for(n, threads, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const uint16_t *wr = w_bf16 + static_cast<size_t>(r) * k;
      for (int b = 0; b < m; ++b) {
        const float *ab = a + static_cast<size_t>(b) * k;
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) acc += ab[j] * bf16_bits_to_f32(wr[j]);
        out[static_cast<size_t>(b) * n + r] = acc;
      }
    }
  });
}

void cpu_gemm_fp8_block128(int m, int n, int k, const float *a, const uint8_t *q,
                           const uint16_t *sc_bf16, float *out, int threads) {
  const auto &lut = fp8_lut();
  const int n_kb = (k + 127) / 128;
  cpu_parallel_for(n, threads, [&](int r0, int r1) {
    float acc[8];
    for (int r = r0; r < r1; ++r) {
      const uint8_t *qr = q + static_cast<size_t>(r) * k;
      const uint16_t *sr = sc_bf16 + static_cast<size_t>(r / 128) * n_kb;
      for (int b = 0; b < m; ++b) acc[b] = 0.0f;
      for (int bg = 0; bg < n_kb; ++bg) {
        const float sc = bf16_bits_to_f32(sr[bg]);
        const int j0 = bg * 128;
        const int j1 = std::min(k, j0 + 128);
        for (int b = 0; b < m; ++b) {
          const float *ab = a + static_cast<size_t>(b) * k;
          float psum = 0.0f;
          for (int j = j0; j < j1; ++j) psum += ab[j] * lut[qr[j]];
          acc[b] += psum * sc;
        }
      }
      for (int b = 0; b < m; ++b) out[static_cast<size_t>(b) * n + r] = acc[b];
    }
  });
}

void cpu_gemv_int4_g128(int n, int k, const float *a, const int32_t *packed,
                        const uint16_t *sc_bf16, float *out, int threads) {
  const int ng = k / 128;
  const int pk_cols = k / 8;
  cpu_parallel_for(n, threads, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const int32_t *pr = packed + static_cast<size_t>(r) * pk_cols;
      const uint16_t *sr = sc_bf16 + static_cast<size_t>(r) * ng;
      float total = 0.0f;
      for (int g = 0; g < ng; ++g) {
        const float sc = bf16_bits_to_f32(sr[g]);
        const int32_t *pg = pr + g * 16;
        const float *ag = a + g * 128;
        float psum = 0.0f;
        for (int wi = 0; wi < 16; ++wi) {
          const uint32_t word = static_cast<uint32_t>(pg[wi]);
          const float *aw = ag + wi * 8;
          for (int bi = 0; bi < 8; ++bi) {
            const int qv = static_cast<int>((word >> (4 * bi)) & 0xFu) - 8;
            psum += aw[bi] * static_cast<float>(qv);
          }
        }
        total += psum * sc;
      }
      out[r] = total;
    }
  });
}

// ---- GPU Kernels (strict power-of-2 work-groups, 16-lane sub-group reductions!) -------------------------------------

class DflyRmsNormK;
class DflyRmsNormStridedK;
class DflyGemmBf16K;
class DflyGemmFp8K;
class DflyGemmFp8VecK;
class DflyGemvInt4K;
class DflyLcOutAddK;
class DflyRopeDraftK;
class DflyAbsorbQK;
class DflyAbsorbedAttnK;
class DflyProjVGateK;
class DflyResAddK;
class DflySiluMulK;
class DflyArgmaxStage1K;
class DflyArgmaxStage2K;

void gpu_rmsnorm(sycl::queue &q, const float *x, const float *w, int rows, int dim, float eps, float *y) {
  constexpr int L = 16;
  q.parallel_for<DflyRmsNormK>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * L, L),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int r = static_cast<int>(it.get_group(0));
        const int lane = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const float *xr = x + static_cast<size_t>(r) * dim;
        float *yr = y + static_cast<size_t>(r) * dim;
        float s = 0.0f;
        for (int c = lane; c < dim; c += L) s += xr[c] * xr[c];
        const float ss = sycl::reduce_over_group(sg, s, sycl::plus<float>());
        const float inv = sycl::rsqrt(ss / static_cast<float>(dim) + eps);
        for (int c = lane; c < dim; c += L) yr[c] = xr[c] * inv * w[c];
      });
}

void gpu_rmsnorm_strided(sycl::queue &q, const float *x, int x_stride, const float *w, int rows, int dim,
                         float eps, float *y) {
  constexpr int L = 16;
  q.parallel_for<DflyRmsNormStridedK>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * L, L),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int r = static_cast<int>(it.get_group(0));
        const int lane = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const float *xr = x + static_cast<size_t>(r) * x_stride;
        float *yr = y + static_cast<size_t>(r) * dim;
        float s = 0.0f;
        for (int c = lane; c < dim; c += L) s += xr[c] * xr[c];
        const float ss = sycl::reduce_over_group(sg, s, sycl::plus<float>());
        const float inv = sycl::rsqrt(ss / static_cast<float>(dim) + eps);
        for (int c = lane; c < dim; c += L) yr[c] = xr[c] * inv * w[c];
      });
}

void gpu_gemm_bf16(sycl::queue &q, int m, int n, int k, const float *a, const bf16 *w, float *out) {
  constexpr int L = 16;
  constexpr int kRowsPerWg = 8;
  constexpr size_t kWg = L * kRowsPerWg;  // 128
  const size_t n_wgs = (static_cast<size_t>(n) + kRowsPerWg - 1) / kRowsPerWg;
  q.parallel_for<DflyGemmBf16K>(
      sycl::nd_range<1>(n_wgs * kWg, kWg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int sg_id = static_cast<int>(it.get_global_id(0)) / L;
        const int lane = static_cast<int>(it.get_global_id(0)) & (L - 1);
        auto sg = it.get_sub_group();
        if (sg_id >= n) return;
        const bf16 *wr = w + static_cast<size_t>(sg_id) * k;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int j = lane; j < k; j += L) {
          const float wv = static_cast<float>(wr[j]);
          for (int b = 0; b < m; ++b) acc[b] += a[static_cast<size_t>(b) * k + j] * wv;
        }
        for (int b = 0; b < m; ++b) {
          const float sum = sycl::reduce_over_group(sg, acc[b], sycl::plus<float>());
          if (lane == 0) out[static_cast<size_t>(b) * n + sg_id] = sum;
        }
      });
}

void gpu_gemm_fp8_block128(sycl::queue &q, int m, int n, int k, const float *a,
                           const uint8_t *w_q, const bf16 *w_sc, const float *d_fp8_lut, float *out) {
  constexpr int L = 16;
  constexpr int kRowsPerWg = 8;
  constexpr size_t kWg = L * kRowsPerWg;  // 128
  const int n_kb = (k + 127) / 128;
  const size_t n_wgs = (static_cast<size_t>(n) + kRowsPerWg - 1) / kRowsPerWg;
  if ((k & 127) == 0 && (reinterpret_cast<uintptr_t>(w_q) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(a) & 15u) == 0) {
    // Fast coalesced path: 8 FP8 weights/lane via uint64_t (128B/SG = 1 full scale block!) + SLM LUT.
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> lut(256, h);
      h.parallel_for<DflyGemmFp8VecK>(
          sycl::nd_range<1>(n_wgs * kWg, kWg),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int lid = static_cast<int>(it.get_local_id(0));
            lut[lid] = d_fp8_lut[lid];
            lut[lid + 128] = d_fp8_lut[lid + 128];
            sycl::group_barrier(it.get_group());

            const int r = static_cast<int>(it.get_global_id(0)) / L;
            const int lane = lid & (L - 1);
            auto sg = it.get_sub_group();
            if (r >= n) return;
            const uint64_t *qr8 = reinterpret_cast<const uint64_t *>(w_q + static_cast<size_t>(r) * k);
            const bf16 *sr = w_sc + static_cast<size_t>(r / 128) * n_kb;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int bg = 0; bg < n_kb; ++bg) {
              const float sc = static_cast<float>(sr[bg]);
              const uint64_t w8 = qr8[bg * L + lane];
              const float f0 = lut[w8 & 0xFFu];
              const float f1 = lut[(w8 >> 8) & 0xFFu];
              const float f2 = lut[(w8 >> 16) & 0xFFu];
              const float f3 = lut[(w8 >> 24) & 0xFFu];
              const float f4 = lut[(w8 >> 32) & 0xFFu];
              const float f5 = lut[(w8 >> 40) & 0xFFu];
              const float f6 = lut[(w8 >> 48) & 0xFFu];
              const float f7 = lut[(w8 >> 56) & 0xFFu];
              const int col = bg * 128 + lane * 8;
              for (int b = 0; b < m; ++b) {
                const float *ab = a + static_cast<size_t>(b) * k + col;
                const sycl::float4 v0 = *reinterpret_cast<const sycl::float4 *>(ab);
                const sycl::float4 v1 = *reinterpret_cast<const sycl::float4 *>(ab + 4);
                const float p = v0.x() * f0 + v0.y() * f1 + v0.z() * f2 + v0.w() * f3 +
                                v1.x() * f4 + v1.y() * f5 + v1.z() * f6 + v1.w() * f7;
                acc[b] += p * sc;
              }
            }
            for (int b = 0; b < m; ++b) {
              const float sum = sycl::reduce_over_group(sg, acc[b], sycl::plus<float>());
              if (lane == 0) out[static_cast<size_t>(b) * n + r] = sum;
            }
          });
    });
    return;
  }
  q.parallel_for<DflyGemmFp8K>(
      sycl::nd_range<1>(n_wgs * kWg, kWg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int r = static_cast<int>(it.get_global_id(0)) / L;
        const int lane = static_cast<int>(it.get_global_id(0)) & (L - 1);
        auto sg = it.get_sub_group();
        if (r >= n) return;
        const uint8_t *qr = w_q + static_cast<size_t>(r) * k;
        const bf16 *sr = w_sc + static_cast<size_t>(r / 128) * n_kb;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int bg = 0; bg < n_kb; ++bg) {
          const float sc = static_cast<float>(sr[bg]);
          const int base = bg * 128;
          const int lim = (base + 128 < k) ? 128 : (k - base);
          float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          for (int j = lane; j < lim; j += L) {
            const float wv = d_fp8_lut[qr[base + j]];
            for (int b = 0; b < m; ++b) p[b] += a[static_cast<size_t>(b) * k + base + j] * wv;
          }
          for (int b = 0; b < m; ++b) acc[b] += p[b] * sc;
        }
        for (int b = 0; b < m; ++b) {
          const float sum = sycl::reduce_over_group(sg, acc[b], sycl::plus<float>());
          if (lane == 0) out[static_cast<size_t>(b) * n + r] = sum;
        }
      });
}

void gpu_gemv_int4_g128(sycl::queue &q, int n, int k, const float *a,
                        const int32_t *packed, const bf16 *sc, float *out) {
  constexpr int L = 16;
  constexpr int kRowsPerWg = 8;
  constexpr size_t kWg = L * kRowsPerWg;
  const int ng = k / 128;
  const int pk_cols = k / 8;
  const size_t n_wgs = (static_cast<size_t>(n) + kRowsPerWg - 1) / kRowsPerWg;
  q.parallel_for<DflyGemvInt4K>(
      sycl::nd_range<1>(n_wgs * kWg, kWg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int r = static_cast<int>(it.get_global_id(0)) / L;
        const int lane = static_cast<int>(it.get_global_id(0)) & (L - 1);
        auto sg = it.get_sub_group();
        if (r >= n) return;
        const int32_t *pr = packed + static_cast<size_t>(r) * pk_cols;
        const bf16 *sr = sc + static_cast<size_t>(r) * ng;
        float acc = 0.0f;
        for (int g = 0; g < ng; ++g) {
          const float s = static_cast<float>(sr[g]);
          const uint32_t word = static_cast<uint32_t>(pr[g * 16 + lane]);
          const float *aw = a + g * 128 + lane * 8;
          float psum = 0.0f;
          for (int bi = 0; bi < 8; ++bi) {
            const int qv = static_cast<int>((word >> (4 * bi)) & 0xFu) - 8;
            psum += aw[bi] * static_cast<float>(qv);
          }
          acc += psum * s;
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) out[r] = sum;
      });
}

// Fused INT4-g128 out_proj [vocab, 128] + slot_scale * delta + base_logits -> corr_logits[vocab]
void gpu_lc_out_add(sycl::queue &q, int vocab, const float *z_128, const int32_t *packed,
                    const bf16 *sc, const float *base_row, float slot_scale, float *corr_row) {
  constexpr int L = 16;
  constexpr int kRowsPerWg = 8;
  constexpr size_t kWg = L * kRowsPerWg;
  const size_t n_wgs = (static_cast<size_t>(vocab) + kRowsPerWg - 1) / kRowsPerWg;
  q.parallel_for<DflyLcOutAddK>(
      sycl::nd_range<1>(n_wgs * kWg, kWg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int r = static_cast<int>(it.get_global_id(0)) / L;
        const int lane = static_cast<int>(it.get_global_id(0)) & (L - 1);
        auto sg = it.get_sub_group();
        if (r >= vocab) return;
        const uint32_t word = static_cast<uint32_t>(packed[static_cast<size_t>(r) * 16 + lane]);
        const float *zw = z_128 + lane * 8;
        float psum = 0.0f;
        for (int bi = 0; bi < 8; ++bi) {
          const int qv = static_cast<int>((word >> (4 * bi)) & 0xFu) - 8;
          psum += zw[bi] * static_cast<float>(qv);
        }
        const float sum = sycl::reduce_over_group(sg, psum, sycl::plus<float>());
        if (lane == 0) {
          corr_row[r] = base_row[r] + (slot_scale * static_cast<float>(sc[r])) * sum;
        }
      });
}

void gpu_rope_and_pack_draft(sycl::queue &q, int B, int n_heads, int qk_nope, int qk_rope,
                             int kv_lora, int pos0, float theta,
                             float *q_st, const float *c_d, const float *k_pe_in, float *lat_d) {
  const int qk_dim = qk_nope + qk_rope;
  const int lat_dim = kv_lora + qk_rope;
  const size_t total = static_cast<size_t>(B) * (n_heads + 1) * (qk_rope / 2);
  constexpr size_t kWg = 256;
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<DflyRopeDraftK>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t gid = it.get_global_id(0);
    if (gid >= total) return;
    const int half = qk_rope / 2;
    const int pair = static_cast<int>(gid % static_cast<size_t>(half));
    const int bh = static_cast<int>(gid / static_cast<size_t>(half));
    const int b = bh / (n_heads + 1);
    const int h = bh - b * (n_heads + 1);
    const float inv_f = 1.0f / sycl::pow(theta, static_cast<float>(2 * pair) / static_cast<float>(qk_rope));
    const float ang = static_cast<float>(pos0 + b) * inv_f;
    const float cs = sycl::cos(ang);
    const float sn = sycl::sin(ang);
    if (h < n_heads) {
      float *qp = q_st + (static_cast<size_t>(b) * n_heads + h) * qk_dim + qk_nope;
      const float x0 = qp[2 * pair];
      const float x1 = qp[2 * pair + 1];
      qp[2 * pair] = x0 * cs - x1 * sn;
      qp[2 * pair + 1] = x1 * cs + x0 * sn;
    } else {
      const float *kp = k_pe_in + static_cast<size_t>(b) * lat_dim + kv_lora;
      float *dp = lat_d + static_cast<size_t>(b) * lat_dim + kv_lora;
      const float x0 = kp[2 * pair];
      const float x1 = kp[2 * pair + 1];
      dp[2 * pair] = x0 * cs - x1 * sn;
      dp[2 * pair + 1] = x1 * cs + x0 * sn;
      // Also copy c_d[b, pair..kv_lora] into lat_d[b, :kv_lora] (32 pairs cover 512 in stride 32)
      for (int c = pair; c < kv_lora; c += half) {
        lat_d[static_cast<size_t>(b) * lat_dim + c] = c_d[static_cast<size_t>(b) * kv_lora + c];
      }
    }
  });
}

// Absorb q_nope [B, H, 192] * W_kc [H, 192, 512] -> q_abs [B, H, 576] (appending q_pe [B, H, 64])
void gpu_absorb_q(sycl::queue &q, int B, int n_heads, int qk_nope, int qk_rope, int kv_lora,
                  int v_dim, const float *q_st, const bf16 *kv_b, float *q_abs) {
  const int qk_dim = qk_nope + qk_rope;
  const int lat_dim = kv_lora + qk_rope;
  const int kvb_h_stride = (qk_nope + v_dim) * kv_lora;
  constexpr int L = 16;
  constexpr int kItemsPerWg = 8;
  constexpr size_t kWg = L * kItemsPerWg;
  const size_t n_items = static_cast<size_t>(B) * n_heads * lat_dim;
  const size_t n_wgs = (n_items + kItemsPerWg - 1) / kItemsPerWg;
  q.parallel_for<DflyAbsorbQK>(
      sycl::nd_range<1>(n_wgs * kWg, kWg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t item = it.get_global_id(0) / L;
        const int lane = static_cast<int>(it.get_global_id(0)) & (L - 1);
        auto sg = it.get_sub_group();
        if (item >= n_items) return;
        const int col = static_cast<int>(item % static_cast<size_t>(lat_dim));
        const int bh = static_cast<int>(item / static_cast<size_t>(lat_dim));
        const int b = bh / n_heads;
        const int h = bh - b * n_heads;
        const float *qrow = q_st + (static_cast<size_t>(b) * n_heads + h) * qk_dim;
        if (col < kv_lora) {
          const bf16 *wkc_h = kv_b + static_cast<size_t>(h) * kvb_h_stride;
          float acc = 0.0f;
          for (int d = lane; d < qk_nope; d += L) {
            acc += qrow[d] * static_cast<float>(wkc_h[static_cast<size_t>(d) * kv_lora + col]);
          }
          const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
          if (lane == 0) q_abs[item] = sum;
        } else {
          if (lane == 0) q_abs[item] = qrow[qk_nope + (col - kv_lora)];
        }
      });
}

// Single-pass online softmax Absorbed MLA with Learnable Sink + Sparse Index Gather + Causal Draft Mask!
// Each 16-lane sub-group computes one (b, h) latent output [512] across all selected context + draft keys!
void gpu_absorbed_mla_attn(sycl::queue &q, int B, int n_heads, int kv_lora, int qk_rope,
                           int n_sel, bool causal, float scale,
                           const float *q_abs, const float *ctx_lat, const int32_t *sp_idx,
                           const float *draft_lat, const float *sinks, float *lat_out) {
  const int lat_dim = kv_lora + qk_rope;  // 576
  constexpr int L = 16;
  const size_t n_sgs = static_cast<size_t>(B) * n_heads;  // 256
  q.parallel_for<DflyAbsorbedAttnK>(
      sycl::nd_range<1>(n_sgs * L, L),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int bh = static_cast<int>(it.get_group(0));
        const int lane = static_cast<int>(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const int b = bh / n_heads;
        const int h = bh - b * n_heads;
        const float *qrow = q_abs + static_cast<size_t>(bh) * lat_dim;

        // Online softmax initialized with learnable sink (score = sinks[h], value = 0)!
        float m_run = sinks[h];
        float l_run = 1.0f;
        float acc[32];  // 32 * 16 lanes = 512 (exact kv_lora_rank!)
        for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

        const int draft_end = causal ? (b + 1) : B;
        const int total_k = n_sel + draft_end;
        for (int ki = 0; ki < total_k; ++ki) {
          const float *krow = nullptr;
          if (ki < n_sel) {
            const int cidx = sp_idx ? sp_idx[ki] : ki;
            krow = ctx_lat + static_cast<size_t>(cidx) * lat_dim;
          } else {
            krow = draft_lat + static_cast<size_t>(ki - n_sel) * lat_dim;
          }
          float dot = 0.0f;
          for (int d = lane; d < lat_dim; d += L) dot += qrow[d] * krow[d];
          const float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;

          const float m_new = sycl::fmax(m_run, sc);
          const float alpha = sycl::exp(m_run - m_new);
          const float p = sycl::exp(sc - m_new);
          l_run = l_run * alpha + p;
          m_run = m_new;
          for (int i = 0; i < 32; ++i) {
            acc[i] = acc[i] * alpha + p * krow[i * L + lane];
          }
        }
        const float inv_l = 1.0f / (l_run + 1e-30f);
        float *orow = lat_out + static_cast<size_t>(bh) * kv_lora;
        for (int i = 0; i < 32; ++i) orow[i * L + lane] = acc[i] * inv_l;
      });
}

// Project lat_out [B, H, 512] * W_vc^T [H, 256, 512] * sigmoid(gate_s [B, H*256]) -> attn_o [B, H*256]
void gpu_proj_v_gate(sycl::queue &q, int B, int n_heads, int qk_nope, int v_dim, int kv_lora,
                     const float *lat_out, const bf16 *kv_b, const float *gate_s, float *attn_o) {
  const int kvb_h_stride = (qk_nope + v_dim) * kv_lora;
  constexpr int L = 16;
  constexpr int kItemsPerWg = 8;
  constexpr size_t kWg = L * kItemsPerWg;
  const size_t n_items = static_cast<size_t>(B) * n_heads * v_dim;
  const size_t n_wgs = (n_items + kItemsPerWg - 1) / kItemsPerWg;
  q.parallel_for<DflyProjVGateK>(
      sycl::nd_range<1>(n_wgs * kWg, kWg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t item = it.get_global_id(0) / L;
        const int lane = static_cast<int>(it.get_global_id(0)) & (L - 1);
        auto sg = it.get_sub_group();
        if (item >= n_items) return;
        const int vd = static_cast<int>(item % static_cast<size_t>(v_dim));
        const int bh = static_cast<int>(item / static_cast<size_t>(v_dim));
        const int h = bh % n_heads;
        const float *lrow = lat_out + static_cast<size_t>(bh) * kv_lora;
        const bf16 *wvc = kv_b + static_cast<size_t>(h) * kvb_h_stride + static_cast<size_t>(qk_nope + vd) * kv_lora;
        float acc = 0.0f;
        for (int m = lane; m < kv_lora; m += L) acc += lrow[m] * static_cast<float>(wvc[m]);
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) {
          const float g = gate_s[item];
          const float sig = 1.0f / (1.0f + sycl::exp(-g));
          attn_o[item] = sum * sig;
        }
      });
}

void gpu_add_inplace(sycl::queue &q, size_t n, float *dst, const float *src) {
  constexpr size_t kWg = 256;
  const size_t gsz = ((n + kWg - 1) / kWg) * kWg;
  q.parallel_for<DflyResAddK>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_id(0);
    if (i < n) dst[i] += src[i];
  });
}

void gpu_silu_mul(sycl::queue &q, size_t n, const float *g, const float *u, float *out) {
  constexpr size_t kWg = 256;
  const size_t gsz = ((n + kWg - 1) / kWg) * kWg;
  q.parallel_for<DflySiluMulK>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_id(0);
    if (i < n) {
      const float gv = g[i];
      out[i] = (gv / (1.0f + sycl::exp(-gv))) * u[i];
    }
  });
}

void gpu_argmax_f32(sycl::queue &q, const float *vec, int n, float *d_pv, int32_t *d_pi, int32_t *d_out) {
  constexpr int kBlocks = 64;
  constexpr int kWg = 256;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sv(kWg, h);
    sycl::local_accessor<int32_t, 1> si(kWg, h);
    h.parallel_for<DflyArgmaxStage1K>(sycl::nd_range<1>(kBlocks * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int bid = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      float bv = -1e30f;
      int32_t bi = 0;
      for (int i = bid * kWg + tid; i < n; i += kBlocks * kWg) {
        const float v = vec[i];
        if (v > bv) {
          bv = v;
          bi = i;
        }
      }
      sv[tid] = bv;
      si[tid] = bi;
      sycl::group_barrier(it.get_group());
      for (int s = kWg / 2; s > 0; s >>= 1) {
        if (tid < s) {
          if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
          }
        }
        sycl::group_barrier(it.get_group());
      }
      if (tid == 0) {
        d_pv[bid] = sv[0];
        d_pi[bid] = si[0];
      }
    });
  });
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sv(kBlocks, h);
    sycl::local_accessor<int32_t, 1> si(kBlocks, h);
    h.parallel_for<DflyArgmaxStage2K>(sycl::nd_range<1>(kBlocks, kBlocks), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      sv[tid] = d_pv[tid];
      si[tid] = d_pi[tid];
      sycl::group_barrier(it.get_group());
      for (int s = kBlocks / 2; s > 0; s >>= 1) {
        if (tid < s) {
          if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
          }
        }
        sycl::group_barrier(it.get_group());
      }
      if (tid == 0) d_out[0] = si[0];
    });
  });
}

// ---- Weight Structs -------------------------------------------------------------------------------------------------

struct Fp8Linear {
  int n = 0, k = 0;
  uint8_t *d_q = nullptr;
  bf16 *d_sc = nullptr;
  std::vector<uint8_t> h_q;
  std::vector<uint16_t> h_sc;
};

struct Int4Linear {
  int n = 0, k = 0;
  int32_t *d_pk = nullptr;
  bf16 *d_sc = nullptr;
  std::vector<int32_t> h_pk;
  std::vector<uint16_t> h_sc;
};

struct Bf16Linear {
  int n = 0, k = 0;
  bf16 *d_w = nullptr;
  std::vector<uint16_t> h_w;
};

struct DflyLayerWeights {
  float *d_in_norm = nullptr;
  float *d_post_attn_norm = nullptr;
  float *d_q_a_norm = nullptr;
  float *d_kv_a_norm = nullptr;
  float *d_post_proj_norm = nullptr;
  float *d_sinks = nullptr;
  std::vector<float> h_in_norm, h_post_attn_norm, h_q_a_norm, h_kv_a_norm, h_post_proj_norm, h_sinks;

  Bf16Linear q_a_proj, kv_a_proj, kv_b_proj;
  Fp8Linear q_b_proj, linear_gate, o_proj;
  Fp8Linear mlp_gate, mlp_up, mlp_down;
};

}  // namespace

// ---- Public Host-Testable Math Functions ----------------------------------------------------------------------------

#if 0 // defined in engram.cpp
float fp8_e4m3fn_to_f32(uint8_t bits) { return fp8_e4m3fn_decode_inline(bits); }
#endif

void dequant_fp8_block128_to_f32(const uint8_t *q, const uint16_t *sc_bf16, int rows, int cols, float *out) {
  if (!q || !sc_bf16 || !out || rows <= 0 || cols <= 0) dfail("bad args to dequant_fp8_block128_to_f32");
  const auto &lut = fp8_lut();
  const int n_kb = (cols + 127) / 128;
  for (int r = 0; r < rows; ++r) {
    const uint8_t *qr = q + static_cast<size_t>(r) * cols;
    const uint16_t *sr = sc_bf16 + static_cast<size_t>(r / 128) * n_kb;
    float *dr = out + static_cast<size_t>(r) * cols;
    for (int bg = 0; bg < n_kb; ++bg) {
      const float sc = bf16_bits_to_f32(sr[bg]);
      const int j0 = bg * 128;
      const int j1 = std::min(cols, j0 + 128);
      for (int j = j0; j < j1; ++j) dr[j] = lut[qr[j]] * sc;
    }
  }
}

void unpack_int4_g128_to_f32(const int32_t *packed, const uint16_t *sc_bf16, int rows, int cols, float *out) {
  if (!packed || !sc_bf16 || !out || rows <= 0 || cols <= 0 || (cols % 128) != 0)
    dfail("bad args to unpack_int4_g128_to_f32");
  const int ng = cols / 128;
  const int pk_cols = cols / 8;
  for (int r = 0; r < rows; ++r) {
    const int32_t *pr = packed + static_cast<size_t>(r) * pk_cols;
    const uint16_t *sr = sc_bf16 + static_cast<size_t>(r) * ng;
    float *dr = out + static_cast<size_t>(r) * cols;
    for (int g = 0; g < ng; ++g) {
      const float sc = bf16_bits_to_f32(sr[g]);
      for (int wi = 0; wi < 16; ++wi) {
        const uint32_t word = static_cast<uint32_t>(pr[g * 16 + wi]);
        for (int bi = 0; bi < 8; ++bi) {
          const int qv = static_cast<int>((word >> (4 * bi)) & 0xFu) - 8;
          dr[g * 128 + wi * 8 + bi] = static_cast<float>(qv) * sc;
        }
      }
    }
  }
}

void apply_rope_glm_interleaved_f32(float *x, int heads, int seq, int rope_dim, int pos0, float theta) {
  if (!x || heads <= 0 || seq <= 0 || rope_dim <= 0 || (rope_dim % 2) != 0)
    dfail("bad args to apply_rope_glm_interleaved_f32");
  const int half = rope_dim / 2;
  std::vector<double> inv_f(static_cast<size_t>(half));
  for (int i = 0; i < half; ++i) {
    inv_f[static_cast<size_t>(i)] = 1.0 / std::pow(static_cast<double>(theta),
                                                   static_cast<double>(2 * i) / static_cast<double>(rope_dim));
  }
  for (int s = 0; s < seq; ++s) {
    const double pos = static_cast<double>(pos0 + s);
    for (int h = 0; h < heads; ++h) {
      float *p = x + (static_cast<size_t>(h) * seq + s) * rope_dim;
      for (int i = 0; i < half; ++i) {
        const double ang = pos * inv_f[static_cast<size_t>(i)];
        const float cs = static_cast<float>(std::cos(ang));
        const float sn = static_cast<float>(std::sin(ang));
        const float x0 = p[2 * i];
        const float x1 = p[2 * i + 1];
        p[2 * i] = x0 * cs - x1 * sn;
        p[2 * i + 1] = x1 * cs + x0 * sn;
      }
    }
  }
}

// ---- Hy41Dfly21Drafter::Impl ----------------------------------------------------------------------------------------

struct Hy41Dfly21Drafter::Impl {
  Dfly21Config cfg;
  Dfly21Stats stats;
  sycl::queue *gpu_q = nullptr;
  int threads = 16;
  std::mutex mu;

  // MTP fuse012 (kept on host FP32 — tiny 1-row op at block start!)
  std::vector<float> mtp_enorm, mtp_hnorm, mtp_gate, mtp_gate1, mtp_gate2;
  Bf16Linear mtp_eh_proj;

  // 5 Decoder layers
  std::vector<DflyLayerWeights> layers;

  // Final norm + private FP8 lm_head
  float *d_final_norm = nullptr;
  std::vector<float> h_final_norm;
  Fp8Linear lm_head;

  // Logit correction (INT4-g128) + Confidence head (tiny [1, 3200] kept on host FP32!)
  std::vector<float> lc_hnorm, lc_enorm, lc_slot_scale;
  Int4Linear lc_gate, lc_up, lc_down, lc_out;
  std::vector<float> conf_w;
  float conf_b = 0.0f;

  // Owned static GPU buffers & persistent GPU scratch
  std::vector<void *> gpu_ptrs;
  float *d_fp8_lut = nullptr;
  float *d_h = nullptr;
  float *d_hn = nullptr;
  float *d_qa = nullptr;
  float *d_qan = nullptr;
  float *d_q = nullptr;
  float *d_gate = nullptr;
  float *d_kva = nullptr;
  float *d_cd = nullptr;
  float *d_lat_d = nullptr;
  float *d_q_abs = nullptr;
  float *d_lat_out = nullptr;
  float *d_attn_o = nullptr;
  float *d_o = nullptr;
  float *d_on = nullptr;
  float *d_mg = nullptr;
  float *d_mu = nullptr;
  float *d_mo = nullptr;
  float *d_hfinal = nullptr;
  float *d_base_logits = nullptr;
  float *d_corr_logits = nullptr;
  float *d_lc_cat = nullptr;
  float *d_lc_g = nullptr;
  float *d_lc_u = nullptr;
  float *d_lc_z = nullptr;
  float *d_am_v = nullptr;
  int32_t *d_am_i = nullptr;
  int32_t *d_am_out = nullptr;

  // Dynamic context staging on GPU
  size_t sc_ctx_cap = 0;
  size_t sc_idx_cap = 0;
  size_t dyn_bytes = 0;
  float *d_ctx_lat = nullptr;
  int32_t *d_sp_idx = nullptr;

  // reserve_context(): [slots][num_layers][ctx_rows][576], the block's own keys written behind the context
  bf16 *d_ctx_store = nullptr;
  size_t ctx_rows = 0;
  std::vector<bf16> ctx_staging;
  bf16 *d_q_abs_b = nullptr;
  bf16 *d_lat_out_b = nullptr;
  int32_t *d_zero = nullptr;
  int32_t *d_pos = nullptr;

  bf16 *ctx_store(int slot, int layer) const {
    return d_ctx_store + (static_cast<size_t>(slot) * static_cast<size_t>(cfg.num_layers) + static_cast<size_t>(layer)) * ctx_rows *
                             static_cast<size_t>(cfg.latent_dim());
  }

  void sync_context(const Dfly21ContextView &ctx) {
    const int from = std::min(*ctx.on_card, ctx.ctx_len);
    const size_t dim = static_cast<size_t>(cfg.latent_dim()), n = static_cast<size_t>(ctx.ctx_len - from) * dim;
    if (n > 0) {
      ctx_staging.resize(n * static_cast<size_t>(cfg.num_layers));
      for (int l = 0; l < cfg.num_layers; ++l) {
        bf16 *h = ctx_staging.data() + static_cast<size_t>(l) * n;
        std::copy_n(ctx.ctx_latents_f32[l] + static_cast<size_t>(from) * dim, n, h);
        gpu_q->memcpy(ctx_store(ctx.slot, l) + static_cast<size_t>(from) * dim, h, n * sizeof(bf16));
      }
    }
    *ctx.on_card = ctx.ctx_len;
  }

  // The same attention the target runs, over the slot's context on the card and the block's own keys behind it.
  void attend_reserved(const Dfly21ContextView &ctx, int layer, int B, const float *sinks) {
    const size_t dim = static_cast<size_t>(cfg.latent_dim()), nh = static_cast<size_t>(cfg.num_heads);
    bf16 *store = ctx_store(ctx.slot, layer), *own = store + static_cast<size_t>(ctx.ctx_len) * dim, *qb = d_q_abs_b;
    const float *lat = d_lat_d, *qf = d_q_abs;
    gpu_q->parallel_for(sycl::range<1>(static_cast<size_t>(B) * dim), [=](sycl::id<1> i) { own[i] = bf16(lat[i]); });
    gpu_q->parallel_for(sycl::range<1>(static_cast<size_t>(B) * nh * dim), [=](sycl::id<1> i) { qb[i] = bf16(qf[i]); });
    const int cap = static_cast<int>(ctx_rows);
    mla_attend(*gpu_q, B, cfg.num_heads, qb, sinks, d_zero, d_pos,
               MlaCache{true, cap, cap, cap, 0, store, nullptr, nullptr, nullptr, nullptr, nullptr, 0}, d_lat_out_b);
    const bf16 *ob = d_lat_out_b;
    float *of = d_lat_out;
    gpu_q->parallel_for(sycl::range<1>(static_cast<size_t>(B) * nh * static_cast<size_t>(cfg.kv_lora_rank)),
                        [=](sycl::id<1> i) { of[i] = static_cast<float>(ob[i]); });
  }

  template <typename T>
  T *alloc_gpu(size_t count) {
    T *p = sycl::aligned_alloc_device<T>(64, count, *gpu_q);
    if (!p) dfail("sycl::aligned_alloc_device failed (" + std::to_string(count * sizeof(T)) + " bytes)");
    gpu_ptrs.push_back(p);
    stats.gpu_bytes += count * sizeof(T);
    return p;
  }

  void ensure_ctx_scratch(size_t ctx_rows, size_t n_sel) {
    if (ctx_rows <= sc_ctx_cap && n_sel <= sc_idx_cap) return;
    if (d_ctx_lat || d_sp_idx) {
      gpu_q->wait();
    }
    if (d_ctx_lat) { sycl::free(d_ctx_lat, *gpu_q); d_ctx_lat = nullptr; }
    if (d_sp_idx) { sycl::free(d_sp_idx, *gpu_q); d_sp_idx = nullptr; }
    if (stats.gpu_bytes >= dyn_bytes) stats.gpu_bytes -= dyn_bytes;
    dyn_bytes = 0;
    sc_ctx_cap = 0;
    sc_idx_cap = 0;
    const size_t ccap = std::max<size_t>(ctx_rows, 64);
    const size_t icap = std::max<size_t>(n_sel, 64);
    d_ctx_lat = sycl::malloc_device<float>(ccap * static_cast<size_t>(cfg.latent_dim()), *gpu_q);
    d_sp_idx = sycl::malloc_device<int32_t>(icap, *gpu_q);
    if (!d_ctx_lat || !d_sp_idx) dfail("sycl::malloc_device failed for context scratch");
    dyn_bytes = ccap * static_cast<size_t>(cfg.latent_dim()) * sizeof(float) + icap * sizeof(int32_t);
    stats.gpu_bytes += dyn_bytes;
    sc_ctx_cap = ccap;
    sc_idx_cap = icap;
  }

  ~Impl() {
    if (gpu_q) {
      try { gpu_q->wait(); } catch (...) {}
      if (d_ctx_lat) sycl::free(d_ctx_lat, *gpu_q);
      if (d_sp_idx) sycl::free(d_sp_idx, *gpu_q);
      for (void *p : gpu_ptrs) {
        if (p) sycl::free(p, *gpu_q);
      }
    }
  }

  void load_f32_vec(const StFile &sf, const std::string &name, int exp_n,
                    std::vector<float> &h_dst, float *&d_dst, bool also_gpu) {
    h_dst = sf.read_f32(name);
    if (static_cast<int>(h_dst.size()) != exp_n) dfail("vec size mismatch for " + name);
    stats.host_bytes += h_dst.size() * sizeof(float);
    ++stats.bf16_tensors;
    if (also_gpu && !stats.cpu_mode) {
      d_dst = alloc_gpu<float>(h_dst.size());
      gpu_q->memcpy(d_dst, h_dst.data(), h_dst.size() * sizeof(float)).wait();
    }
  }

  void load_bf16_lin(const StFile &sf, const std::string &name, int exp_n, int exp_k,
                     Bf16Linear &dst, bool upload_gpu) {
    const auto &e = sf.at(name);
    if (e.shape.size() != 2 || e.shape[0] != exp_n || e.shape[1] != exp_k)
      dfail("BF16 linear shape mismatch for " + name);
    dst.n = exp_n;
    dst.k = exp_k;
    auto u16 = sf.read_bf16_u16(name);
    ++stats.bf16_tensors;
    if (upload_gpu && !stats.cpu_mode) {
      dst.d_w = alloc_gpu<bf16>(u16.size());
      gpu_q->memcpy(dst.d_w, u16.data(), u16.size() * sizeof(uint16_t)).wait();
    } else {
      dst.h_w = std::move(u16);
      stats.host_bytes += dst.h_w.size() * sizeof(uint16_t);
    }
  }

  void load_fp8_lin(const StFile &sf, const std::string &base, int exp_n, int exp_k, Fp8Linear &dst) {
    const auto &qe = sf.at(base + ".weight");
    const auto &se = sf.at(base + ".weight_scale");
    if (qe.dtype != "F8_E4M3" || qe.shape.size() != 2 || qe.shape[0] != exp_n || qe.shape[1] != exp_k)
      dfail("FP8 weight mismatch for " + base);
    const int n_rb = (exp_n + 127) / 128;
    const int n_kb = (exp_k + 127) / 128;
    if (se.shape.size() != 2 || se.shape[0] != n_rb || se.shape[1] != n_kb)
      dfail("FP8 scale shape mismatch for " + base);
    dst.n = exp_n;
    dst.k = exp_k;
    auto qraw = sf.read_raw(base + ".weight");
    if (qraw.size() != static_cast<size_t>(exp_n) * static_cast<size_t>(exp_k))
      dfail("FP8 byte size mismatch for " + base);
    auto sraw = sf.read_bf16_u16(base + ".weight_scale");
    ++stats.fp8_tensors;
    if (!stats.cpu_mode) {
      dst.d_q = alloc_gpu<uint8_t>(qraw.size());
      dst.d_sc = alloc_gpu<bf16>(sraw.size());
      gpu_q->memcpy(dst.d_q, qraw.data(), qraw.size()).wait();
      gpu_q->memcpy(dst.d_sc, sraw.data(), sraw.size() * sizeof(uint16_t)).wait();
    } else {
      dst.h_q = std::move(qraw);
      dst.h_sc = std::move(sraw);
      stats.host_bytes += dst.h_q.size() + dst.h_sc.size() * sizeof(uint16_t);
    }
  }

  void load_int4_lin(const StFile &sf, const std::string &base, int exp_n, int exp_k, Int4Linear &dst) {
    const auto &pe = sf.at(base + ".weight_packed");
    const auto &se = sf.at(base + ".weight_scale");
    if (pe.dtype != "I32" || pe.shape.size() != 2 || pe.shape[0] != exp_n || pe.shape[1] != exp_k / 8)
      dfail("INT4 packed shape mismatch for " + base);
    if (se.shape.size() != 2 || se.shape[0] != exp_n || se.shape[1] != exp_k / 128)
      dfail("INT4 scale shape mismatch for " + base);
    dst.n = exp_n;
    dst.k = exp_k;
    auto praw = sf.read_raw(base + ".weight_packed");
    if (praw.size() != static_cast<size_t>(exp_n) * static_cast<size_t>(exp_k / 8) * sizeof(int32_t))
      dfail("INT4 packed byte size mismatch for " + base);
    auto sraw = sf.read_bf16_u16(base + ".weight_scale");
    ++stats.int4_tensors;
    if (!stats.cpu_mode) {
      dst.d_pk = alloc_gpu<int32_t>(praw.size() / 4);
      dst.d_sc = alloc_gpu<bf16>(sraw.size());
      gpu_q->memcpy(dst.d_pk, praw.data(), praw.size()).wait();
      gpu_q->memcpy(dst.d_sc, sraw.data(), sraw.size() * sizeof(uint16_t)).wait();
    } else {
      dst.h_pk.resize(praw.size() / 4);
      std::memcpy(dst.h_pk.data(), praw.data(), praw.size());
      dst.h_sc = std::move(sraw);
      stats.host_bytes += dst.h_pk.size() * 4 + dst.h_sc.size() * 2;
    }
  }

  void run_mtp_fuse_host(int32_t anchor_tok, const float *h_tgt, const EmbedLookupFn &embed_lookup,
                         std::vector<float> &x_block) {
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    std::vector<float> anchor_emb(static_cast<size_t>(H));
    std::vector<float> mask_emb(static_cast<size_t>(H));
    embed_lookup(anchor_tok, anchor_emb.data());
    embed_lookup(cfg.mask_token_id, mask_emb.data());

    std::vector<float> cat_eh(static_cast<size_t>(2 * H));
    cpu_rmsnorm(anchor_emb.data(), mtp_enorm.data(), 1, H, cfg.rms_norm_eps, cat_eh.data());
    cpu_rmsnorm(h_tgt, mtp_hnorm.data(), 1, H, cfg.rms_norm_eps, cat_eh.data() + H);
    std::vector<float> f_mtp(static_cast<size_t>(H));
    cpu_gemm_bf16(1, H, 2 * H, cat_eh.data(), mtp_eh_proj.h_w.data(), f_mtp.data(), threads);

    x_block.resize(static_cast<size_t>(B) * H);
    for (int s = 0; s < B; ++s) {
      std::memcpy(x_block.data() + static_cast<size_t>(s) * H, mask_emb.data(), static_cast<size_t>(H) * sizeof(float));
    }
    for (int d = 0; d < H; ++d) x_block[static_cast<size_t>(d)] = anchor_emb[static_cast<size_t>(d)] + mtp_gate[static_cast<size_t>(d)] * f_mtp[static_cast<size_t>(d)];
    if (cfg.use_mtp_fuse012 && B >= 3) {
      for (int d = 0; d < H; ++d) x_block[static_cast<size_t>(1) * H + d] += mtp_gate1[static_cast<size_t>(d)] * f_mtp[static_cast<size_t>(d)];
      for (int d = 0; d < H; ++d) x_block[static_cast<size_t>(2) * H + d] += mtp_gate2[static_cast<size_t>(d)] * f_mtp[static_cast<size_t>(d)];
    }
  }

  void run_cpu(int32_t anchor_tok, int block_pos0, const float *h_tgt, const Dfly21ContextView &ctx,
               const EmbedLookupFn &embed_lookup, Dfly21DraftOutput &out, bool want_full_logits, bool want_taps) {
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int nh = cfg.num_heads;
    const int ql = cfg.q_lora_rank;
    const int kvl = cfg.kv_lora_rank;
    const int qkn = cfg.qk_nope_head_dim;
    const int qkr = cfg.qk_rope_head_dim;
    const int qkd = cfg.qk_head_dim();
    const int vd = cfg.v_head_dim;
    const int ldim = cfg.latent_dim();
    const int V = cfg.vocab_size;

    std::vector<float> h;
    run_mtp_fuse_host(anchor_tok, h_tgt, embed_lookup, h);
    if (want_taps) {
      out.h_after_fuse = h;
      out.h_after_layers.resize(static_cast<size_t>(cfg.num_layers));
    }

    std::vector<float> hn(static_cast<size_t>(B) * H);
    std::vector<float> qa(static_cast<size_t>(B) * ql), qan(static_cast<size_t>(B) * ql);
    std::vector<float> qst(static_cast<size_t>(B) * nh * qkd);
    std::vector<float> gate_s(static_cast<size_t>(B) * nh * vd);
    std::vector<float> kva(static_cast<size_t>(B) * ldim);
    std::vector<float> c_d(static_cast<size_t>(B) * kvl);
    std::vector<float> kpe_d(static_cast<size_t>(B) * qkr);
    std::vector<float> lat_d(static_cast<size_t>(B) * ldim);
    std::vector<float> q_abs(static_cast<size_t>(B) * nh * ldim);
    std::vector<float> lat_out(static_cast<size_t>(B) * nh * kvl);
    std::vector<float> attn_o(static_cast<size_t>(B) * nh * vd);
    std::vector<float> o_proj(static_cast<size_t>(B) * H), o_norm(static_cast<size_t>(B) * H);
    std::vector<float> mg(static_cast<size_t>(B) * I), mu_v(static_cast<size_t>(B) * I), mo(static_cast<size_t>(B) * H);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(qkd));

    for (int l = 0; l < cfg.num_layers; ++l) {
      const auto &L = layers[static_cast<size_t>(l)];
      cpu_rmsnorm(h.data(), L.h_in_norm.data(), B, H, cfg.rms_norm_eps, hn.data());
      cpu_gemm_fp8_block128(B, nh * vd, H, hn.data(), L.linear_gate.h_q.data(), L.linear_gate.h_sc.data(), gate_s.data(), threads);
      cpu_gemm_bf16(B, ql, H, hn.data(), L.q_a_proj.h_w.data(), qa.data(), threads);
      cpu_rmsnorm(qa.data(), L.h_q_a_norm.data(), B, ql, cfg.rms_norm_eps, qan.data());
      cpu_gemm_fp8_block128(B, nh * qkd, ql, qan.data(), L.q_b_proj.h_q.data(), L.q_b_proj.h_sc.data(), qst.data(), threads);

      cpu_gemm_bf16(B, ldim, H, hn.data(), L.kv_a_proj.h_w.data(), kva.data(), threads);
      for (int b = 0; b < B; ++b) {
        std::memcpy(c_d.data() + static_cast<size_t>(b) * kvl, kva.data() + static_cast<size_t>(b) * ldim, static_cast<size_t>(kvl) * sizeof(float));
        std::memcpy(kpe_d.data() + static_cast<size_t>(b) * qkr, kva.data() + static_cast<size_t>(b) * ldim + kvl, static_cast<size_t>(qkr) * sizeof(float));
      }
      cpu_rmsnorm(c_d.data(), L.h_kv_a_norm.data(), B, kvl, cfg.rms_norm_eps, c_d.data());

      // Interleaved GLM RoPE on q_pe & k_pe_d
      std::vector<float> qpe_hs(static_cast<size_t>(nh) * B * qkr);
      for (int b = 0; b < B; ++b) {
        for (int hi = 0; hi < nh; ++hi) {
          std::memcpy(qpe_hs.data() + (static_cast<size_t>(hi) * B + b) * qkr,
                      qst.data() + (static_cast<size_t>(b) * nh + hi) * qkd + qkn,
                      static_cast<size_t>(qkr) * sizeof(float));
        }
      }
      apply_rope_glm_interleaved_f32(qpe_hs.data(), nh, B, qkr, block_pos0, cfg.rope_theta);
      apply_rope_glm_interleaved_f32(kpe_d.data(), 1, B, qkr, block_pos0, cfg.rope_theta);
      for (int b = 0; b < B; ++b) {
        std::memcpy(lat_d.data() + static_cast<size_t>(b) * ldim, c_d.data() + static_cast<size_t>(b) * kvl, static_cast<size_t>(kvl) * sizeof(float));
        std::memcpy(lat_d.data() + static_cast<size_t>(b) * ldim + kvl, kpe_d.data() + static_cast<size_t>(b) * qkr, static_cast<size_t>(qkr) * sizeof(float));
      }

      // Absorb Q: q_abs[b, hi, :512] = q_nope[b, hi, :192] @ W_kc[hi, :192, :512], q_abs[b, hi, 512:] = q_pe
      const int kvb_h_stride = (qkn + vd) * kvl;
      cpu_parallel_for(nh, threads, [&](int h0, int h1) {
        for (int hi = h0; hi < h1; ++hi) {
          const uint16_t *wkc = L.kv_b_proj.h_w.data() + static_cast<size_t>(hi) * kvb_h_stride;
          for (int b = 0; b < B; ++b) {
            const float *qn = qst.data() + (static_cast<size_t>(b) * nh + hi) * qkd;
            float *qa_dst = q_abs.data() + (static_cast<size_t>(b) * nh + hi) * ldim;
            std::memset(qa_dst, 0, static_cast<size_t>(kvl) * sizeof(float));
            for (int d = 0; d < qkn; ++d) {
              const float qv = qn[d];
              const uint16_t *wrow = wkc + static_cast<size_t>(d) * kvl;
              for (int m = 0; m < kvl; ++m) qa_dst[m] += qv * bf16_bits_to_f32(wrow[m]);
            }
            std::memcpy(qa_dst + kvl, qpe_hs.data() + (static_cast<size_t>(hi) * B + b) * qkr, static_cast<size_t>(qkr) * sizeof(float));
          }
        }
      });

      // Absorbed MLA attention with sparse index gather + causal draft mask + learnable sink
      const float *ctx_l = ctx.ctx_latents_f32[l];
      const int32_t *sp_l = ctx.sparse_indices[l];
      const int n_sel = (sp_l && ctx.n_sel[l] > 0) ? ctx.n_sel[l] : ctx.ctx_len;
      cpu_parallel_for(nh, threads, [&](int h0, int h1) {
        for (int hi = h0; hi < h1; ++hi) {
          const float sink_h = L.h_sinks[static_cast<size_t>(hi)];
          for (int b = 0; b < B; ++b) {
            const float *qrow = q_abs.data() + (static_cast<size_t>(b) * nh + hi) * ldim;
            float m_run = sink_h;
            float l_run = 1.0f;
            float *orow = lat_out.data() + (static_cast<size_t>(b) * nh + hi) * kvl;
            std::memset(orow, 0, static_cast<size_t>(kvl) * sizeof(float));
            const int draft_end = cfg.attn_causal ? (b + 1) : B;
            const int total_k = n_sel + draft_end;
            for (int ki = 0; ki < total_k; ++ki) {
              const float *krow = (ki < n_sel)
                                      ? (ctx_l + static_cast<size_t>(sp_l ? sp_l[ki] : ki) * ldim)
                                      : (lat_d.data() + static_cast<size_t>(ki - n_sel) * ldim);
              float dot = 0.0f;
              for (int d = 0; d < ldim; ++d) dot += qrow[d] * krow[d];
              const float sc = dot * attn_scale;
              const float m_new = std::max(m_run, sc);
              const float alpha = std::exp(m_run - m_new);
              const float p = std::exp(sc - m_new);
              l_run = l_run * alpha + p;
              m_run = m_new;
              for (int m = 0; m < kvl; ++m) orow[m] = orow[m] * alpha + p * krow[m];
            }
            const float inv_l = 1.0f / (l_run + 1e-30f);
            for (int m = 0; m < kvl; ++m) orow[m] *= inv_l;
          }
        }
      });

      // Project V & sigmoid gate
      cpu_parallel_for(nh, threads, [&](int h0, int h1) {
        for (int hi = h0; hi < h1; ++hi) {
          const uint16_t *wvc = L.kv_b_proj.h_w.data() + static_cast<size_t>(hi) * kvb_h_stride + static_cast<size_t>(qkn) * kvl;
          for (int b = 0; b < B; ++b) {
            const float *lrow = lat_out.data() + (static_cast<size_t>(b) * nh + hi) * kvl;
            const float *grow = gate_s.data() + (static_cast<size_t>(b) * nh + hi) * vd;
            float *odst = attn_o.data() + (static_cast<size_t>(b) * nh + hi) * vd;
            for (int d = 0; d < vd; ++d) {
              const uint16_t *wrow = wvc + static_cast<size_t>(d) * kvl;
              float acc = 0.0f;
              for (int m = 0; m < kvl; ++m) acc += lrow[m] * bf16_bits_to_f32(wrow[m]);
              odst[d] = acc / (1.0f + std::exp(-grow[d]));
            }
          }
        }
      });

      cpu_gemm_fp8_block128(B, H, nh * vd, attn_o.data(), L.o_proj.h_q.data(), L.o_proj.h_sc.data(), o_proj.data(), threads);
      cpu_rmsnorm(o_proj.data(), L.h_post_proj_norm.data(), B, H, cfg.rms_norm_eps, o_norm.data());
      for (size_t i = 0; i < h.size(); ++i) h[i] += o_norm[i];

      // Dense SwiGLU MLP
      cpu_rmsnorm(h.data(), L.h_post_attn_norm.data(), B, H, cfg.rms_norm_eps, hn.data());
      cpu_gemm_fp8_block128(B, I, H, hn.data(), L.mlp_gate.h_q.data(), L.mlp_gate.h_sc.data(), mg.data(), threads);
      cpu_gemm_fp8_block128(B, I, H, hn.data(), L.mlp_up.h_q.data(), L.mlp_up.h_sc.data(), mu_v.data(), threads);
      for (size_t i = 0; i < mg.size(); ++i) mg[i] = (mg[i] / (1.0f + std::exp(-mg[i]))) * mu_v[i];
      cpu_gemm_fp8_block128(B, H, I, mg.data(), L.mlp_down.h_q.data(), L.mlp_down.h_sc.data(), mo.data(), threads);
      for (size_t i = 0; i < h.size(); ++i) h[i] += mo[i];
      if (want_taps) out.h_after_layers[static_cast<size_t>(l)] = h;
    }

    // Final norm + private FP8 lm_head
    out.h_final.resize(static_cast<size_t>(B) * H);
    cpu_rmsnorm(h.data(), h_final_norm.data(), B, H, cfg.rms_norm_eps, out.h_final.data());
    std::vector<float> base_logits(static_cast<size_t>(B) * V);
    cpu_gemm_fp8_block128(B, V, H, out.h_final.data(), lm_head.h_q.data(), lm_head.h_sc.data(), base_logits.data(), threads);

    // 7-step autoregressive INT4-g128 logit_correction + confidence_head
    const int n_slots = cfg.lc_num_slots;
    out.draft_tokens.resize(static_cast<size_t>(n_slots));
    out.conf_logits.resize(static_cast<size_t>(n_slots));
    out.conf_probs.resize(static_cast<size_t>(n_slots));
    out.lc_latents.resize(static_cast<size_t>(n_slots) * cfg.lc_rank);
    if (want_full_logits) {
      out.base_logits = base_logits;
      out.corr_logits.resize(static_cast<size_t>(n_slots) * V);
    }

    std::vector<float> prev_emb(static_cast<size_t>(H));
    std::vector<float> cat_he(static_cast<size_t>(2 * H));
    std::vector<float> lcg(static_cast<size_t>(cfg.lc_intermediate_size));
    std::vector<float> lcu(static_cast<size_t>(cfg.lc_intermediate_size));
    std::vector<float> lcz(static_cast<size_t>(cfg.lc_rank));
    std::vector<float> dlog(static_cast<size_t>(V));

    int32_t prev = anchor_tok;
    for (int k = 0; k < n_slots; ++k) {
      const float *hf_k = out.h_final.data() + static_cast<size_t>(k) * H;
      embed_lookup(prev, prev_emb.data());
      cpu_rmsnorm(hf_k, lc_hnorm.data(), 1, H, cfg.rms_norm_eps, cat_he.data());
      cpu_rmsnorm(prev_emb.data(), lc_enorm.data(), 1, H, cfg.rms_norm_eps, cat_he.data() + H);
      cpu_gemv_int4_g128(cfg.lc_intermediate_size, 2 * H, cat_he.data(), lc_gate.h_pk.data(), lc_gate.h_sc.data(), lcg.data(), threads);
      cpu_gemv_int4_g128(cfg.lc_intermediate_size, 2 * H, cat_he.data(), lc_up.h_pk.data(), lc_up.h_sc.data(), lcu.data(), threads);
      for (size_t i = 0; i < lcg.size(); ++i) lcg[i] = (lcg[i] / (1.0f + std::exp(-lcg[i]))) * lcu[i];
      cpu_gemv_int4_g128(cfg.lc_rank, cfg.lc_intermediate_size, lcg.data(), lc_down.h_pk.data(), lc_down.h_sc.data(), lcz.data(), threads);
      cpu_gemv_int4_g128(V, cfg.lc_rank, lcz.data(), lc_out.h_pk.data(), lc_out.h_sc.data(), dlog.data(), threads);

      const float sc = lc_slot_scale[static_cast<size_t>(k)];
      const float *brow = base_logits.data() + static_cast<size_t>(k) * V;
      float best_v = -1e30f;
      int32_t best_i = 0;
      float *crow = want_full_logits ? (out.corr_logits.data() + static_cast<size_t>(k) * V) : nullptr;
      for (int vi = 0; vi < V; ++vi) {
        const float lv = brow[vi] + sc * dlog[static_cast<size_t>(vi)];
        if (crow) crow[vi] = lv;
        if (lv > best_v) {
          best_v = lv;
          best_i = vi;
        }
      }
      out.draft_tokens[static_cast<size_t>(k)] = best_i;
      std::memcpy(out.lc_latents.data() + static_cast<size_t>(k) * cfg.lc_rank, lcz.data(),
                  static_cast<size_t>(cfg.lc_rank) * sizeof(float));

      float cdot = conf_b;
      for (int d = 0; d < H; ++d) cdot += conf_w[static_cast<size_t>(d)] * hf_k[d];
      for (int d = 0; d < cfg.lc_rank; ++d) cdot += conf_w[static_cast<size_t>(H + d)] * lcz[static_cast<size_t>(d)];
      out.conf_logits[static_cast<size_t>(k)] = cdot;
      out.conf_probs[static_cast<size_t>(k)] = 1.0f / (1.0f + std::exp(-cdot));
      prev = best_i;
    }
  }

  void run_gpu(int32_t anchor_tok, int block_pos0, const float *h_tgt, const Dfly21ContextView &ctx,
               const EmbedLookupFn &embed_lookup, Dfly21DraftOutput &out, bool want_full_logits, bool want_taps, int max_drafts) {
    // Causal block: draft k reads rows 0..k only, so the rows past the last draft asked for are not computed.
    const int n_slots = std::clamp(max_drafts, 1, cfg.lc_num_slots);
    const int B = (cfg.attn_causal && !want_full_logits && !want_taps) ? n_slots : cfg.block_size;
    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int nh = cfg.num_heads;
    const int ql = cfg.q_lora_rank;
    const int kvl = cfg.kv_lora_rank;
    const int qkn = cfg.qk_nope_head_dim;
    const int qkr = cfg.qk_rope_head_dim;
    const int qkd = cfg.qk_head_dim();
    const int vd = cfg.v_head_dim;
    const int ldim = cfg.latent_dim();
    const int V = cfg.vocab_size;

    // 1. MTP fuse012 on host (tiny 1-row op) -> upload [8, 3072] to d_h
    std::vector<float> x_init;
    run_mtp_fuse_host(anchor_tok, h_tgt, embed_lookup, x_init);
    if (want_taps) {
      out.h_after_fuse = x_init;
      out.h_after_layers.resize(static_cast<size_t>(cfg.num_layers));
    }
    gpu_q->memcpy(d_h, x_init.data(), static_cast<size_t>(B) * H * sizeof(float));

    int max_sel = ctx.ctx_len;
    for (int l = 0; l < cfg.num_layers; ++l) {
      if (ctx.sparse_indices[l] && ctx.n_sel[l] > 0) max_sel = std::max(max_sel, ctx.n_sel[l]);
    }
    const bool reserved = d_ctx_store && ctx.on_card && cfg.attn_causal && max_sel == ctx.ctx_len &&
                          static_cast<size_t>(ctx.ctx_len + B) <= ctx_rows;
    if (reserved) {
      sync_context(ctx);
      int32_t pos[8];
      for (int b = 0; b < B; ++b) pos[b] = ctx.ctx_len + b;
      gpu_q->memcpy(d_pos, pos, static_cast<size_t>(B) * sizeof(int32_t)).wait();
    } else {
      ensure_ctx_scratch(static_cast<size_t>(ctx.ctx_len), static_cast<size_t>(max_sel));
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(qkd));

    // 2. 5 DFly2.1 layers on GPU
    for (int l = 0; l < cfg.num_layers; ++l) {
      const auto &L = layers[static_cast<size_t>(l)];
      const int n_sel = (ctx.sparse_indices[l] && ctx.n_sel[l] > 0) ? ctx.n_sel[l] : ctx.ctx_len;
      if (!reserved) gpu_q->memcpy(d_ctx_lat, ctx.ctx_latents_f32[l], static_cast<size_t>(ctx.ctx_len) * ldim * sizeof(float));
      if (ctx.sparse_indices[l] && ctx.n_sel[l] > 0) {
        gpu_q->memcpy(d_sp_idx, ctx.sparse_indices[l], static_cast<size_t>(n_sel) * sizeof(int32_t));
      }

      gpu_rmsnorm(*gpu_q, d_h, L.d_in_norm, B, H, cfg.rms_norm_eps, d_hn);
      gpu_gemm_fp8_block128(*gpu_q, B, nh * vd, H, d_hn, L.linear_gate.d_q, L.linear_gate.d_sc, d_fp8_lut, d_gate);
      gpu_gemm_bf16(*gpu_q, B, ql, H, d_hn, L.q_a_proj.d_w, d_qa);
      gpu_rmsnorm(*gpu_q, d_qa, L.d_q_a_norm, B, ql, cfg.rms_norm_eps, d_qan);
      gpu_gemm_fp8_block128(*gpu_q, B, nh * qkd, ql, d_qan, L.q_b_proj.d_q, L.q_b_proj.d_sc, d_fp8_lut, d_q);

      gpu_gemm_bf16(*gpu_q, B, ldim, H, d_hn, L.kv_a_proj.d_w, d_kva);
      gpu_rmsnorm_strided(*gpu_q, d_kva, ldim, L.d_kv_a_norm, B, kvl, cfg.rms_norm_eps, d_cd);
      gpu_rope_and_pack_draft(*gpu_q, B, nh, qkn, qkr, kvl, block_pos0, cfg.rope_theta, d_q, d_cd, d_kva, d_lat_d);

      gpu_absorb_q(*gpu_q, B, nh, qkn, qkr, kvl, vd, d_q, L.kv_b_proj.d_w, d_q_abs);
      if (reserved) attend_reserved(ctx, l, B, L.d_sinks);
      else gpu_absorbed_mla_attn(*gpu_q, B, nh, kvl, qkr, n_sel, cfg.attn_causal, attn_scale, d_q_abs,
                            d_ctx_lat, (ctx.sparse_indices[l] && ctx.n_sel[l] > 0) ? d_sp_idx : nullptr,
                            d_lat_d, L.d_sinks, d_lat_out);
      gpu_proj_v_gate(*gpu_q, B, nh, qkn, vd, kvl, d_lat_out, L.kv_b_proj.d_w, d_gate, d_attn_o);
      gpu_gemm_fp8_block128(*gpu_q, B, H, nh * vd, d_attn_o, L.o_proj.d_q, L.o_proj.d_sc, d_fp8_lut, d_o);
      gpu_rmsnorm(*gpu_q, d_o, L.d_post_proj_norm, B, H, cfg.rms_norm_eps, d_on);
      gpu_add_inplace(*gpu_q, static_cast<size_t>(B) * H, d_h, d_on);

      // Dense SwiGLU MLP
      gpu_rmsnorm(*gpu_q, d_h, L.d_post_attn_norm, B, H, cfg.rms_norm_eps, d_hn);
      gpu_gemm_fp8_block128(*gpu_q, B, I, H, d_hn, L.mlp_gate.d_q, L.mlp_gate.d_sc, d_fp8_lut, d_mg);
      gpu_gemm_fp8_block128(*gpu_q, B, I, H, d_hn, L.mlp_up.d_q, L.mlp_up.d_sc, d_fp8_lut, d_mu);
      gpu_silu_mul(*gpu_q, static_cast<size_t>(B) * I, d_mg, d_mu, d_mg);
      gpu_gemm_fp8_block128(*gpu_q, B, H, I, d_mg, L.mlp_down.d_q, L.mlp_down.d_sc, d_fp8_lut, d_mo);
      gpu_add_inplace(*gpu_q, static_cast<size_t>(B) * H, d_h, d_mo);

      if (want_taps) {
        out.h_after_layers[static_cast<size_t>(l)].resize(static_cast<size_t>(B) * H);
        gpu_q->memcpy(out.h_after_layers[static_cast<size_t>(l)].data(), d_h,
                      static_cast<size_t>(B) * H * sizeof(float)).wait();
      }
    }

    // 3. Final norm + private FP8 lm_head
    gpu_rmsnorm(*gpu_q, d_h, d_final_norm, B, H, cfg.rms_norm_eps, d_hfinal);
    const int lm_rows = want_full_logits ? B : n_slots;
    gpu_gemm_fp8_block128(*gpu_q, lm_rows, V, H, d_hfinal, lm_head.d_q, lm_head.d_sc, d_fp8_lut, d_base_logits);

    out.h_final.resize(static_cast<size_t>(B) * H);
    gpu_q->memcpy(out.h_final.data(), d_hfinal, out.h_final.size() * sizeof(float)).wait();
    if (want_full_logits) {
      out.base_logits.resize(static_cast<size_t>(B) * V);
      gpu_q->memcpy(out.base_logits.data(), d_base_logits, out.base_logits.size() * sizeof(float)).wait();
      out.corr_logits.resize(static_cast<size_t>(cfg.lc_num_slots) * V);
    }

    // 4. autoregressive INT4-g128 logit_correction + confidence_head, one step per draft
    out.draft_tokens.resize(static_cast<size_t>(n_slots));
    out.conf_logits.resize(static_cast<size_t>(n_slots));
    out.conf_probs.resize(static_cast<size_t>(n_slots));
    out.lc_latents.resize(static_cast<size_t>(n_slots) * cfg.lc_rank);

    std::vector<float> prev_emb(static_cast<size_t>(H));
    std::vector<float> cat_he(static_cast<size_t>(2 * H));
    std::vector<float> lcz(static_cast<size_t>(cfg.lc_rank));

    int32_t prev = anchor_tok;
    for (int k = 0; k < n_slots; ++k) {
      const float *hf_k = out.h_final.data() + static_cast<size_t>(k) * H;
      embed_lookup(prev, prev_emb.data());
      cpu_rmsnorm(hf_k, lc_hnorm.data(), 1, H, cfg.rms_norm_eps, cat_he.data());
      cpu_rmsnorm(prev_emb.data(), lc_enorm.data(), 1, H, cfg.rms_norm_eps, cat_he.data() + H);
      gpu_q->memcpy(d_lc_cat, cat_he.data(), cat_he.size() * sizeof(float));

      gpu_gemv_int4_g128(*gpu_q, cfg.lc_intermediate_size, 2 * H, d_lc_cat, lc_gate.d_pk, lc_gate.d_sc, d_lc_g);
      gpu_gemv_int4_g128(*gpu_q, cfg.lc_intermediate_size, 2 * H, d_lc_cat, lc_up.d_pk, lc_up.d_sc, d_lc_u);
      gpu_silu_mul(*gpu_q, static_cast<size_t>(cfg.lc_intermediate_size), d_lc_g, d_lc_u, d_lc_g);
      gpu_gemv_int4_g128(*gpu_q, cfg.lc_rank, cfg.lc_intermediate_size, d_lc_g, lc_down.d_pk, lc_down.d_sc, d_lc_z);
      gpu_lc_out_add(*gpu_q, V, d_lc_z, lc_out.d_pk, lc_out.d_sc,
                     d_base_logits + static_cast<size_t>(k) * V, lc_slot_scale[static_cast<size_t>(k)],
                     d_corr_logits);
      gpu_argmax_f32(*gpu_q, d_corr_logits, V, d_am_v, d_am_i, d_am_out);

      int32_t tok_k = 0;
      gpu_q->memcpy(&tok_k, d_am_out, sizeof(int32_t));
      gpu_q->memcpy(lcz.data(), d_lc_z, lcz.size() * sizeof(float));
      if (want_full_logits) {
        gpu_q->memcpy(out.corr_logits.data() + static_cast<size_t>(k) * V, d_corr_logits,
                      static_cast<size_t>(V) * sizeof(float));
      }
      gpu_q->wait();

      out.draft_tokens[static_cast<size_t>(k)] = tok_k;
      std::memcpy(out.lc_latents.data() + static_cast<size_t>(k) * cfg.lc_rank, lcz.data(),
                  lcz.size() * sizeof(float));

      float cdot = conf_b;
      for (int d = 0; d < H; ++d) cdot += conf_w[static_cast<size_t>(d)] * hf_k[d];
      for (int d = 0; d < cfg.lc_rank; ++d) cdot += conf_w[static_cast<size_t>(H + d)] * lcz[static_cast<size_t>(d)];
      out.conf_logits[static_cast<size_t>(k)] = cdot;
      out.conf_probs[static_cast<size_t>(k)] = 1.0f / (1.0f + std::exp(-cdot));
      prev = tok_k;
    }
  }
};

// ---- Public Hy41Dfly21Drafter Methods -------------------------------------------------------------------------------

Hy41Dfly21Drafter::Hy41Dfly21Drafter(sycl::queue *gpu_q, const std::string &pack_dir,
                                     bool cpu_mode, int threads)
    : impl_(std::make_unique<Impl>()) {
  const auto t0 = std::chrono::steady_clock::now();
  if (!cpu_mode) {
    if (!gpu_q) dfail("gpu_q must be non-null when cpu_mode == false");
    if (!gpu_q->has_property<sycl::property::queue::in_order>())
      dfail("gpu_q must be created with sycl::property::queue::in_order");
  }
  impl_->gpu_q = cpu_mode ? nullptr : gpu_q;
  impl_->threads = std::max(1, threads);
  impl_->stats.cpu_mode = cpu_mode;

  fs::path p(pack_dir);
  fs::path st_path = fs::is_directory(p) ? (p / "dfly21.safetensors") : p;
  fs::path dir = st_path.parent_path();
  impl_->cfg = load_dfly_config(dir / "dfly_config.json");
  impl_->stats.layers = impl_->cfg.num_layers;

  const auto sf = StFile::open(st_path);
  const auto &c = impl_->cfg;
  const int H = c.hidden_size;
  const int I = c.intermediate_size;
  const int nh = c.num_heads;
  const int ql = c.q_lora_rank;
  const int kvl = c.kv_lora_rank;
  const int qkn = c.qk_nope_head_dim;
  const int qkd = c.qk_head_dim();
  const int vd = c.v_head_dim;
  const int ldim = c.latent_dim();
  const int V = c.vocab_size;
  const std::string pfx = "model.dfly_layers.";

  // 1. MTP fuse012 (host-resident — 1-row op per block)
  float *dummy = nullptr;
  impl_->load_f32_vec(sf, pfx + "mtp_fusion.enorm.weight", H, impl_->mtp_enorm, dummy, false);
  impl_->load_f32_vec(sf, pfx + "mtp_fusion.hnorm.weight", H, impl_->mtp_hnorm, dummy, false);
  impl_->load_f32_vec(sf, pfx + "mtp_fusion.gate", H, impl_->mtp_gate, dummy, false);
  impl_->load_f32_vec(sf, pfx + "mtp_fusion.gate1", H, impl_->mtp_gate1, dummy, false);
  impl_->load_f32_vec(sf, pfx + "mtp_fusion.gate2", H, impl_->mtp_gate2, dummy, false);
  impl_->load_bf16_lin(sf, pfx + "mtp_fusion.eh_proj.weight", H, 2 * H, impl_->mtp_eh_proj, /*upload_gpu=*/false);

  // 2. 5 Decoder layers
  impl_->layers.resize(static_cast<size_t>(c.num_layers));
  for (int l = 0; l < c.num_layers; ++l) {
    const std::string lp = pfx + std::to_string(l) + ".";
    auto &L = impl_->layers[static_cast<size_t>(l)];
    impl_->load_f32_vec(sf, lp + "input_layernorm.weight", H, L.h_in_norm, L.d_in_norm, true);
    impl_->load_f32_vec(sf, lp + "post_attention_layernorm.weight", H, L.h_post_attn_norm, L.d_post_attn_norm, true);
    impl_->load_f32_vec(sf, lp + "self_attn.q_a_layernorm.weight", ql, L.h_q_a_norm, L.d_q_a_norm, true);
    impl_->load_f32_vec(sf, lp + "self_attn.kv_a_layernorm.weight", kvl, L.h_kv_a_norm, L.d_kv_a_norm, true);
    impl_->load_f32_vec(sf, lp + "self_attn.post_proj_norm.weight", H, L.h_post_proj_norm, L.d_post_proj_norm, true);
    impl_->load_f32_vec(sf, lp + "self_attn.learnable_sink_param", nh, L.h_sinks, L.d_sinks, true);

    impl_->load_bf16_lin(sf, lp + "self_attn.q_a_proj.weight", ql, H, L.q_a_proj, true);
    impl_->load_bf16_lin(sf, lp + "self_attn.kv_a_proj_with_mqa.weight", ldim, H, L.kv_a_proj, true);
    impl_->load_bf16_lin(sf, lp + "self_attn.kv_b_proj.weight", nh * (qkn + vd), kvl, L.kv_b_proj, true);

    impl_->load_fp8_lin(sf, lp + "self_attn.q_b_proj", nh * qkd, ql, L.q_b_proj);
    impl_->load_fp8_lin(sf, lp + "self_attn.linear_gate", nh * vd, H, L.linear_gate);
    impl_->load_fp8_lin(sf, lp + "self_attn.o_proj", H, nh * vd, L.o_proj);
    impl_->load_fp8_lin(sf, lp + "mlp.gate_proj", I, H, L.mlp_gate);
    impl_->load_fp8_lin(sf, lp + "mlp.up_proj", I, H, L.mlp_up);
    impl_->load_fp8_lin(sf, lp + "mlp.down_proj", H, I, L.mlp_down);
  }

  // 3. Final norm + private FP8 lm_head
  impl_->load_f32_vec(sf, pfx + "final_norm.weight", H, impl_->h_final_norm, impl_->d_final_norm, true);
  impl_->load_fp8_lin(sf, pfx + "lm_head", V, H, impl_->lm_head);

  // 4. Logit correction (INT4-g128) + Confidence head
  const std::string lcp = pfx + "logit_correction.";
  impl_->load_f32_vec(sf, lcp + "hidden_norm.weight", H, impl_->lc_hnorm, dummy, false);
  impl_->load_f32_vec(sf, lcp + "embed_norm.weight", H, impl_->lc_enorm, dummy, false);
  impl_->load_f32_vec(sf, lcp + "slot_scale", c.lc_num_slots, impl_->lc_slot_scale, dummy, false);
  impl_->load_int4_lin(sf, lcp + "gate_proj", c.lc_intermediate_size, 2 * H, impl_->lc_gate);
  impl_->load_int4_lin(sf, lcp + "up_proj", c.lc_intermediate_size, 2 * H, impl_->lc_up);
  impl_->load_int4_lin(sf, lcp + "down_proj", c.lc_rank, c.lc_intermediate_size, impl_->lc_down);
  impl_->load_int4_lin(sf, lcp + "out_proj", V, c.lc_rank, impl_->lc_out);

  impl_->load_f32_vec(sf, pfx + "confidence_head.proj.weight", H + c.lc_rank, impl_->conf_w, dummy, false);
  std::vector<float> cb;
  impl_->load_f32_vec(sf, pfx + "confidence_head.proj.bias", 1, cb, dummy, false);
  impl_->conf_b = cb[0];

  // 5. Persistent GPU scratch (only ~6 MB!)
  if (!cpu_mode) {
    std::array<float, 256> h_lut{};
    for (int i = 0; i < 256; ++i) h_lut[static_cast<size_t>(i)] = fp8_e4m3fn_decode_inline(static_cast<uint8_t>(i));
    impl_->d_fp8_lut = impl_->alloc_gpu<float>(256);
    impl_->gpu_q->memcpy(impl_->d_fp8_lut, h_lut.data(), 256 * sizeof(float)).wait();

    const size_t B = static_cast<size_t>(c.block_size);
    impl_->d_h = impl_->alloc_gpu<float>(B * H);
    impl_->d_hn = impl_->alloc_gpu<float>(B * H);
    impl_->d_qa = impl_->alloc_gpu<float>(B * ql);
    impl_->d_qan = impl_->alloc_gpu<float>(B * ql);
    impl_->d_q = impl_->alloc_gpu<float>(B * nh * qkd);
    impl_->d_gate = impl_->alloc_gpu<float>(B * nh * vd);
    impl_->d_kva = impl_->alloc_gpu<float>(B * ldim);
    impl_->d_cd = impl_->alloc_gpu<float>(B * kvl);
    impl_->d_lat_d = impl_->alloc_gpu<float>(B * ldim);
    impl_->d_q_abs = impl_->alloc_gpu<float>(B * nh * ldim);
    impl_->d_lat_out = impl_->alloc_gpu<float>(B * nh * kvl);
    impl_->d_attn_o = impl_->alloc_gpu<float>(B * nh * vd);
    impl_->d_o = impl_->alloc_gpu<float>(B * H);
    impl_->d_on = impl_->alloc_gpu<float>(B * H);
    impl_->d_mg = impl_->alloc_gpu<float>(B * I);
    impl_->d_mu = impl_->alloc_gpu<float>(B * I);
    impl_->d_mo = impl_->alloc_gpu<float>(B * H);
    impl_->d_hfinal = impl_->alloc_gpu<float>(B * H);
    impl_->d_base_logits = impl_->alloc_gpu<float>(B * V);
    impl_->d_corr_logits = impl_->alloc_gpu<float>(static_cast<size_t>(V));
    impl_->d_lc_cat = impl_->alloc_gpu<float>(static_cast<size_t>(2 * H));
    impl_->d_lc_g = impl_->alloc_gpu<float>(static_cast<size_t>(c.lc_intermediate_size));
    impl_->d_lc_u = impl_->alloc_gpu<float>(static_cast<size_t>(c.lc_intermediate_size));
    impl_->d_lc_z = impl_->alloc_gpu<float>(static_cast<size_t>(c.lc_rank));
    impl_->d_am_v = impl_->alloc_gpu<float>(64);
    impl_->d_am_i = impl_->alloc_gpu<int32_t>(64);
    impl_->d_am_out = impl_->alloc_gpu<int32_t>(1);
  }

  impl_->stats.load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Hy41Dfly21Drafter::~Hy41Dfly21Drafter() = default;

const Dfly21Config &Hy41Dfly21Drafter::config() const { return impl_->cfg; }
const Dfly21Stats &Hy41Dfly21Drafter::stats() const { return impl_->stats; }

void Hy41Dfly21Drafter::reserve_context(int slots, int max_ctx) {
  auto &m = *impl_;
  if (m.stats.cpu_mode || !m.cfg.attn_causal || m.cfg.kv_lora_rank != 512 || m.cfg.qk_rope_head_dim != 64) return;
  const size_t B = static_cast<size_t>(m.cfg.block_size), nh = static_cast<size_t>(m.cfg.num_heads);
  m.ctx_rows = static_cast<size_t>(max_ctx) + B;
  m.d_ctx_store = m.alloc_gpu<bf16>(static_cast<size_t>(slots) * static_cast<size_t>(m.cfg.num_layers) * m.ctx_rows * 576u);
  m.d_q_abs_b = m.alloc_gpu<bf16>(B * nh * 576u);
  m.d_lat_out_b = m.alloc_gpu<bf16>(B * nh * 512u);
  m.d_zero = m.alloc_gpu<int32_t>(B);
  m.d_pos = m.alloc_gpu<int32_t>(B);
  m.gpu_q->memset(m.d_zero, 0, B * sizeof(int32_t)).wait();
}

bool Hy41Dfly21Drafter::draft_block(int32_t anchor_tok, int block_pos0, const float *h_target_final_f32,
                                    const Dfly21ContextView &ctx, const EmbedLookupFn &embed_lookup,
                                    Dfly21DraftOutput &out, double &draft_ms, std::string &err,
                                    bool want_full_logits, bool want_taps, int max_drafts) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  try {
    if (!h_target_final_f32 || !embed_lookup || ctx.ctx_len <= 0 || block_pos0 < 0) {
      err = "invalid arguments to draft_block";
      return false;
    }
    for (int l = 0; l < impl_->cfg.num_layers; ++l) {
      if (!ctx.ctx_latents_f32[l]) {
        err = "null ctx_latents_f32 for layer " + std::to_string(l);
        return false;
      }
      if (ctx.sparse_indices[l] && ctx.n_sel[l] > 0) {
        for (int i = 0; i < ctx.n_sel[l]; ++i) {
          const int32_t idx = ctx.sparse_indices[l][i];
          if (idx < 0 || idx >= ctx.ctx_len) {
            err = "sparse_indices out of bounds at layer " + std::to_string(l);
            return false;
          }
        }
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (impl_->stats.cpu_mode) {
      impl_->run_cpu(anchor_tok, block_pos0, h_target_final_f32, ctx, embed_lookup, out, want_full_logits, want_taps);
    } else {
      impl_->run_gpu(anchor_tok, block_pos0, h_target_final_f32, ctx, embed_lookup, out, want_full_logits, want_taps, max_drafts);
    }
    draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
}

}  // namespace xenithium::arch::hy41
