// SPDX-License-Identifier: Apache-2.0
// B-Line native C++20/SYCL Hy4.1-flash DFly2.1 5-Layer KV/Index-Shared Speculative Drafter (1.190 GiB).
// Supports BOTH Intel Arc Battlemage GPU (SYCL) AND pure-C++ 0-VRAM CPU execution.
#include "xenithium/arch/hy41/hy41_dfly21.hpp"
#include "xenithium/arch/hy41/hy41_tail_v4.hpp"
#include "xenithium/util/gumbel.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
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
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using ExecGraph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;

constexpr esimd::properties kDflyPastL2{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>};

// Xe2 BMG-G31 `.st.uc` streaming weight load hint (L1::streaming, L2/L3::uncached):
// Prevents streamed drafter weights & 200-400 MB lm_head from evicting hot activations & KV ring in L1/L2!
constexpr esimd::properties kDflyStreamStUc{
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>};

// Xe2 BMG-G31 .st.ca (L1::streaming, L2::cached): avoids L1D thrashing while keeping <=18 MiB reused LC weights 100% L2-hot across draft steps k=0..4!
constexpr esimd::properties kDflyStreamStCa{
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
    esimd::alignment<16>};

inline bool dfly_env_flag_on(const char *name, bool def_val) {
  const char *v = std::getenv(name);
  if (!v || !*v) return def_val;
  return std::atoi(v) != 0;
}

inline int dfly_cache_mode(bool stream_l2, bool keep_l2 = false) {
  if (!stream_l2) return 0;
  static const bool use_st_uc = dfly_env_flag_on("XEN_HY41_ST_UC", true);
  if (keep_l2) return use_st_uc ? 3 : 0;
  return use_st_uc ? 2 : 1;
}

SYCL_ESIMD_FUNCTION inline float dfly_hsum16(esimd::simd<float, 16> v) {
  esimd::simd<float, 8> a = v.select<8, 1>(0) + v.select<8, 1>(8);
  esimd::simd<float, 4> b = a.select<4, 1>(0) + a.select<4, 1>(4);
  esimd::simd<float, 2> c = b.select<2, 1>(0) + b.select<2, 1>(2);
  return c[0] + c[1];
}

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
class DflyAbsorbQFastK;
class DflyProjVGateFastK;
class DflyRingAppendK;
class DflyRopeMetaK;
class DflyAbsorbedAttnRingK;
class DflyAbsorbedAttnMergeK;
class DflyMtpCatNormK;
class DflyMtpScatterK;
class DflyLcCatNormK;
class DflyLcCatNormTokK;
class DflyConfLogitK;

template <int kM, int KS, int CacheMode, bool AddToOut>
class DflyQ8VnniSmallK;

template <int KS, int CacheMode, bool AddToOut>
class DflyQ8VnniM1FmaK;

template <int kM, int CacheMode>
class DflyAbsorbQQ8XmxK;

template <int kM, int CacheMode>
class DflyProjVGateQ8XmxK;

class DflyPostProjAddPostAttnNormK;
class DflyRmsNormEsimdK;

struct DflyQ8Args {
  const int8_t *wdata;
  const bf16 *wscale;
  const float *x;
  float *y;
  int rows;
  int N;
  int K;
  int ntiles;
  int ng;
};
static_assert(sizeof(DflyQ8Args) <= 64, "compact DFly Q8 ESIMD payload");

template <int CacheMode>
SYCL_ESIMD_FUNCTION inline void dfly_q8_load_blk2(const int8_t *wp,
                                                  esimd::simd<int8_t, 256> &q0,
                                                  esimd::simd<int8_t, 256> &q1) {
  if constexpr (CacheMode == 3) {
    q0 = esimd::block_load<int8_t, 256>(wp, kDflyStreamStCa);
    q1 = esimd::block_load<int8_t, 256>(wp + 256, kDflyStreamStCa);
  } else if constexpr (CacheMode == 2) {
    q0 = esimd::block_load<int8_t, 256>(wp, kDflyStreamStUc);
    q1 = esimd::block_load<int8_t, 256>(wp + 256, kDflyStreamStUc);
  } else if constexpr (CacheMode == 1) {
    q0 = esimd::block_load<int8_t, 256>(wp, kDflyPastL2);
    q1 = esimd::block_load<int8_t, 256>(wp + 256, kDflyPastL2);
  } else {
    q0 = esimd::block_load<int8_t, 256>(wp);
    q1 = esimd::block_load<int8_t, 256>(wp + 256);
  }
}

SYCL_ESIMD_FUNCTION inline void dfly_q8_m1_fma_from_regs(esimd::simd<int8_t, 256> &q0,
                                                         esimd::simd<int8_t, 256> &q1,
                                                         const esimd::simd<float, 32> &xf,
                                                         const esimd::simd<float, 16> &sc,
                                                         esimd::simd<float, 16> &acc) {
  esimd::simd<float, 16> gsum(0.0f);
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
    const float x0 = static_cast<float>(xf[kp * 2 + 0]);
    const float x1 = static_cast<float>(xf[kp * 2 + 1]);
    const esimd::simd<float, 16> w0 = q0.template select<16, 2>(kp * 32 + 0);
    const esimd::simd<float, 16> w1 = q0.template select<16, 2>(kp * 32 + 1);
    gsum += w0 * x0 + w1 * x1;
  }
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
    const float x0 = static_cast<float>(xf[16 + kp * 2 + 0]);
    const float x1 = static_cast<float>(xf[16 + kp * 2 + 1]);
    const esimd::simd<float, 16> w0 = q1.template select<16, 2>(kp * 32 + 0);
    const esimd::simd<float, 16> w1 = q1.template select<16, 2>(kp * 32 + 1);
    gsum += w0 * x0 + w1 * x1;
  }
  acc += gsum * sc;
}

// Direct int8 -> f32 SIMD-16 FMA for M=1 DFly2.1 Q8_G32 (2x K-unrolled, .st.uc, zero in-loop 64-bit mul!)
template <int KS, int CacheMode, bool AddToOut>
void launch_dfly_q8_vnni_m1_fma(sycl::queue &q, const DflyQ8Args &args) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DflyQ8VnniM1FmaK<KS, CacheMode, AddToOut>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * 16 * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          const size_t blk0 = static_cast<size_t>(tile) * static_cast<size_t>(args.ng) + static_cast<size_t>(g_begin);
          const int8_t *wp = args.wdata + blk0 * 512u;
          const bf16 *scp = args.wscale + blk0 * 16u;
          const float *xp = args.x + static_cast<size_t>(g_begin) * 32u;

          esimd::simd<float, 16> acc(0.0f);
          int g = g_begin;
          for (; g + 1 < g_end; g += 2) {
            esimd::simd<int8_t, 256> q0a, q1a, q0b, q1b;
            dfly_q8_load_blk2<CacheMode>(wp, q0a, q1a);
            dfly_q8_load_blk2<CacheMode>(wp + 512u, q0b, q1b);
            const esimd::simd<float, 32> xfa = esimd::block_load<float, 32>(xp);
            const esimd::simd<float, 32> xfb = esimd::block_load<float, 32>(xp + 32);
            const esimd::simd<float, 16> sca = esimd::block_load<bf16, 16>(scp);
            const esimd::simd<float, 16> scb = esimd::block_load<bf16, 16>(scp + 16);
            dfly_q8_m1_fma_from_regs(q0a, q1a, xfa, sca, acc);
            dfly_q8_m1_fma_from_regs(q0b, q1b, xfb, scb, acc);
            wp += 1024u;
            scp += 32u;
            xp += 64;
          }
          if (g < g_end) {
            esimd::simd<int8_t, 256> q0, q1;
            dfly_q8_load_blk2<CacheMode>(wp, q0, q1);
            const esimd::simd<float, 32> xf = esimd::block_load<float, 32>(xp);
            const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(scp);
            dfly_q8_m1_fma_from_regs(q0, q1, xf, sc, acc);
          }

          if constexpr (KS == 1) {
            float *yp = args.y + static_cast<size_t>(tile) * 16u;
            if constexpr (AddToOut) acc += esimd::block_load<float, 16>(yp);
            esimd::block_store<float, 16>(yp, acc);
          } else {
            esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 16 * sizeof(float)), acc);
            esimd::barrier();
            if (part == 0) {
              esimd::simd<float, 16> sum = esimd::slm_block_load<float, 16>(0u);
#pragma unroll
              for (int p = 1; p < KS; ++p) {
                sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 16 * sizeof(float)));
              }
              float *yp = args.y + static_cast<size_t>(tile) * 16u;
              if constexpr (AddToOut) sum += esimd::block_load<float, 16>(yp);
              esimd::block_store<float, 16>(yp, sum);
            }
          }
        });
  });
}

template <int kM, int KS, int CacheMode, bool AddToOut>
void launch_dfly_q8_vnni_small(sycl::queue &q, const DflyQ8Args &args) {
  constexpr int kAcc = kM * 16;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DflyQ8VnniSmallK<kM, KS, CacheMode, AddToOut>>(
        sycl::nd_range<1>(static_cast<size_t>(args.ntiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * kAcc * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = part * args.ng / KS;
          const int g_end = (part + 1) * args.ng / KS;

          const size_t blk0 = static_cast<size_t>(tile) * static_cast<size_t>(args.ng) + static_cast<size_t>(g_begin);
          const int8_t *wp = args.wdata + blk0 * 512u;
          const bf16 *scp = args.wscale + blk0 * 16u;
          const float *x_ptrs[kM];
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            const int rs = (r < args.rows) ? r : (args.rows - 1);
            x_ptrs[r] = args.x + static_cast<size_t>(rs) * static_cast<size_t>(args.K) + static_cast<size_t>(g_begin) * 32u;
          }

          esimd::simd<float, kAcc> acc(0.0f);
          int g = g_begin;
          for (; g + 1 < g_end; g += 2) {
            esimd::simd<int8_t, 256> q0a, q1a;
            dfly_q8_load_blk2<CacheMode>(wp, q0a, q1a);
            const esimd::simd<float, 16> sca = esimd::block_load<bf16, 16>(scp);
            esimd::simd<bf16, kM * 16> a0, a1;
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              esimd::simd<float, 32> xf = esimd::block_load<float, 32>(x_ptrs[r]);
              a0.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(0).read());
              a1.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(16).read());
              x_ptrs[r] += 32;
            }
            esimd::simd<int8_t, 256> q0b, q1b;
            dfly_q8_load_blk2<CacheMode>(wp + 512u, q0b, q1b);
            const esimd::simd<float, 16> scb = esimd::block_load<bf16, 16>(scp + 16u);
            {
              esimd::simd<float, kAcc> gsum(0.0f);
              {
                esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0a);
                gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
              }
              {
                esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1a);
                gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
              }
#pragma unroll
              for (int r = 0; r < kM; ++r) acc.template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * sca;
            }
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              esimd::simd<float, 32> xf = esimd::block_load<float, 32>(x_ptrs[r]);
              a0.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(0).read());
              a1.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(16).read());
              x_ptrs[r] += 32;
            }
            {
              esimd::simd<float, kAcc> gsum(0.0f);
              {
                esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0b);
                gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
              }
              {
                esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1b);
                gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
              }
#pragma unroll
              for (int r = 0; r < kM; ++r) acc.template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * scb;
            }
            wp += 1024u;
            scp += 32u;
          }
          if (g < g_end) {
            esimd::simd<int8_t, 256> q0, q1;
            dfly_q8_load_blk2<CacheMode>(wp, q0, q1);
            esimd::simd<bf16, kM * 16> a0, a1;
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              esimd::simd<float, 32> xf = esimd::block_load<float, 32>(x_ptrs[r]);
              a0.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(0).read());
              a1.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(16).read());
            }
            esimd::simd<float, kAcc> gsum(0.0f);
            {
              esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0);
              gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
            }
            {
              esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1);
              gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
            }
            const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(scp);
#pragma unroll
            for (int r = 0; r < kM; ++r) acc.template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * sc;
          }

          if constexpr (KS == 1) {
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              if (r < args.rows) {
                float *yp = args.y + static_cast<size_t>(r) * static_cast<size_t>(args.N) + static_cast<size_t>(tile) * 16u;
                esimd::simd<float, 16> outv = acc.template select<16, 1>(r * 16);
                if constexpr (AddToOut) outv += esimd::block_load<float, 16>(yp);
                esimd::block_store<float, 16>(yp, outv);
              }
            }
          } else {
            esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(part * kAcc * sizeof(float)), acc);
            esimd::barrier();
            for (int r = part; r < args.rows; r += KS) {
              esimd::simd<float, 16> sum(0.0f);
#pragma unroll
              for (int p = 0; p < KS; ++p) {
                sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>((p * kAcc + r * 16) * sizeof(float)));
              }
              float *yp = args.y + static_cast<size_t>(r) * static_cast<size_t>(args.N) + static_cast<size_t>(tile) * 16u;
              if constexpr (AddToOut) sum += esimd::block_load<float, 16>(yp);
              esimd::block_store<float, 16>(yp, sum);
            }
          }
        });
  });
}

template <int CacheMode, bool AddToOut>
void dispatch_dfly_q8_m1_fma(sycl::queue &q, const DflyQ8Args &a) {
  int ks = 1;
  if (a.ntiles >= 1024) ks = 1;
  else if (a.ntiles >= 512) ks = (a.ng >= 32) ? 4 : ((a.ng >= 16) ? 2 : 1);
  else if (a.ntiles >= 256) ks = (a.ng >= 32) ? 4 : ((a.ng >= 16) ? 2 : 1);
  else ks = (a.ng >= 32) ? 8 : ((a.ng >= 16) ? 4 : ((a.ng >= 8) ? 2 : 1));
  if (ks >= 8) { launch_dfly_q8_vnni_m1_fma<8, CacheMode, AddToOut>(q, a); return; }
  if (ks >= 4) { launch_dfly_q8_vnni_m1_fma<4, CacheMode, AddToOut>(q, a); return; }
  if (ks >= 2) { launch_dfly_q8_vnni_m1_fma<2, CacheMode, AddToOut>(q, a); return; }
  launch_dfly_q8_vnni_m1_fma<1, CacheMode, AddToOut>(q, a);
}

template <int kM, int CacheMode, bool AddToOut>
void dispatch_dfly_q8_ks(sycl::queue &q, const DflyQ8Args &a) {
  int ks = 1;
  if (a.ntiles <= 256 && a.ng >= 32) ks = 8;
  else if (a.ntiles <= 640 && a.ng >= 16) ks = 4;
  else if (a.ntiles <= 1024 && a.ng >= 16) ks = 2;
  else ks = 1;
  if (ks >= 8) { launch_dfly_q8_vnni_small<kM, 8, CacheMode, AddToOut>(q, a); return; }
  if (ks >= 4) { launch_dfly_q8_vnni_small<kM, 4, CacheMode, AddToOut>(q, a); return; }
  if (ks >= 2) { launch_dfly_q8_vnni_small<kM, 2, CacheMode, AddToOut>(q, a); return; }
  launch_dfly_q8_vnni_small<kM, 1, CacheMode, AddToOut>(q, a);
}

template <bool AddToOut>
void gpu_gemm_q8_vnni_xmx_impl(sycl::queue &q, int rows, int N, int K, const float *x,
                               const int8_t *wdata, const bf16 *wscale, float *y, bool stream_l2) {
  if (stream_l2 && q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu)) stream_l2 = false;
  const int cm = dfly_cache_mode(stream_l2);
  const DflyQ8Args a{wdata, wscale, x, y, rows, N, K, N / 16, K / 32};
  if (rows <= 1) {
    static const bool use_m1_fma = dfly_env_flag_on("XEN_HY41_Q8_M1_FMA", true);
    if (use_m1_fma) {
      if (cm == 2) dispatch_dfly_q8_m1_fma<2, AddToOut>(q, a);
      else if (cm == 1) dispatch_dfly_q8_m1_fma<1, AddToOut>(q, a);
      else dispatch_dfly_q8_m1_fma<0, AddToOut>(q, a);
    } else {
      if (cm == 2) dispatch_dfly_q8_ks<1, 2, AddToOut>(q, a);
      else if (cm == 1) dispatch_dfly_q8_ks<1, 1, AddToOut>(q, a);
      else dispatch_dfly_q8_ks<1, 0, AddToOut>(q, a);
    }
  } else if (rows <= 4) {
    if (cm == 2) dispatch_dfly_q8_ks<4, 2, AddToOut>(q, a);
    else if (cm == 1) dispatch_dfly_q8_ks<4, 1, AddToOut>(q, a);
    else dispatch_dfly_q8_ks<4, 0, AddToOut>(q, a);
  } else {
    if (cm == 2) dispatch_dfly_q8_ks<8, 2, AddToOut>(q, a);
    else if (cm == 1) dispatch_dfly_q8_ks<8, 1, AddToOut>(q, a);
    else dispatch_dfly_q8_ks<8, 0, AddToOut>(q, a);
  }
}

void gpu_gemm_q8_vnni_xmx(sycl::queue &q, int rows, int N, int K, const float *x,
                          const int8_t *wdata, const bf16 *wscale, float *y,
                          bool stream_l2 = true, bool add_to_out = false) {
  if (add_to_out) gpu_gemm_q8_vnni_xmx_impl<true>(q, rows, N, K, x, wdata, wscale, y, stream_l2);
  else gpu_gemm_q8_vnni_xmx_impl<false>(q, rows, N, K, x, wdata, wscale, y, stream_l2);
}

// ---- Q8_G32 XMX ESIMD AbsorbQ & ProjVGate (-32.8 MiB VRAM across 5L + 2x less BW + Xe2 DPAS!) -----------------------

struct DflyAbsorbQQ8Args {
  const int8_t *wdata;
  const bf16 *wscale;
  const float *q_st;
  float *q_abs;
  int B;
  int n_heads;
  int qk_nope;
  int qk_rope;
  int kv_lora;
};
static_assert(sizeof(DflyAbsorbQQ8Args) <= 64, "compact ESIMD AbsorbQ Q8 payload");

template <int kM, int CacheMode>
void launch_dfly_absorb_q_q8_xmx(sycl::queue &q, const DflyAbsorbQQ8Args &args) {
  constexpr int kAcc = kM * 16;
  const int ntiles_h = args.kv_lora / 16;
  const int total_tiles = args.n_heads * ntiles_h;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DflyAbsorbQQ8XmxK<kM, CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(total_tiles), 1u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int gtile = static_cast<int>(it.get_group(0));
          const int ntiles_head = args.kv_lora / 16;
          const int head = gtile / ntiles_head;
          const int tile = gtile - head * ntiles_head;
          const int ng = args.qk_nope / 32;
          const int qk_dim = args.qk_nope + args.qk_rope;
          const int lat_dim = args.kv_lora + args.qk_rope;

          const size_t blk0 = static_cast<size_t>(gtile) * static_cast<size_t>(ng);
          const int8_t *wp = args.wdata + blk0 * 512u;
          const bf16 *scp = args.wscale + blk0 * 16u;

          const float *q_ptrs[kM];
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            const int rs = (r < args.B) ? r : (args.B - 1);
            q_ptrs[r] = args.q_st + (static_cast<size_t>(rs) * static_cast<size_t>(args.n_heads) + static_cast<size_t>(head)) * static_cast<size_t>(qk_dim);
          }

          esimd::simd<float, kAcc> acc(0.0f);
          for (int g = 0; g < ng; ++g) {
            esimd::simd<int8_t, 256> q0, q1;
            dfly_q8_load_blk2<CacheMode>(wp, q0, q1);
            esimd::simd<bf16, kM * 16> a0, a1;
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              esimd::simd<float, 32> xf = esimd::block_load<float, 32>(q_ptrs[r]);
              a0.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(0).read());
              a1.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(16).read());
              q_ptrs[r] += 32;
            }
            esimd::simd<float, kAcc> gsum(0.0f);
            {
              esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0);
              gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
            }
            {
              esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1);
              gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
            }
            const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(scp);
#pragma unroll
            for (int r = 0; r < kM; ++r) acc.template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * sc;
            wp += 512u;
            scp += 16u;
          }

#pragma unroll
          for (int r = 0; r < kM; ++r) {
            if (r < args.B) {
              float *dst = args.q_abs + (static_cast<size_t>(r) * static_cast<size_t>(args.n_heads) + static_cast<size_t>(head)) * static_cast<size_t>(lat_dim);
              esimd::block_store<float, 16>(dst + static_cast<size_t>(tile) * 16u, acc.template select<16, 1>(r * 16));
            }
          }
          if (tile < (args.qk_rope >> 4)) {
            const size_t pe_off = static_cast<size_t>(tile) * 16u;
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              if (r < args.B) {
                const float *src_pe = args.q_st + (static_cast<size_t>(r) * static_cast<size_t>(args.n_heads) + static_cast<size_t>(head)) * static_cast<size_t>(qk_dim) + static_cast<size_t>(args.qk_nope) + pe_off;
                float *dst_pe = args.q_abs + (static_cast<size_t>(r) * static_cast<size_t>(args.n_heads) + static_cast<size_t>(head)) * static_cast<size_t>(lat_dim) + static_cast<size_t>(args.kv_lora) + pe_off;
                esimd::block_store<float, 16>(dst_pe, esimd::block_load<float, 16>(src_pe));
              }
            }
          }
        });
  });
}

void gpu_absorb_q_q8_xmx(sycl::queue &q, int B, int n_heads, int qk_nope, int qk_rope, int kv_lora,
                         const float *q_st, const int8_t *wkc_q8_w, const bf16 *wkc_q8_sc, float *q_abs) {
  const bool stream = !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
  const int cm = dfly_cache_mode(stream);
  if ((kv_lora & 31) != 0 || (qk_nope & 31) != 0 || (qk_rope & 15) != 0 || B <= 0 || B > 8) dfail("absorb_q_q8_xmx requires aligned dims and 1<=B<=8");
  const DflyAbsorbQQ8Args args{wkc_q8_w, wkc_q8_sc, q_st, q_abs, B, n_heads, qk_nope, qk_rope, kv_lora};
  if (B <= 1) {
    if (cm == 2) launch_dfly_absorb_q_q8_xmx<1, 2>(q, args);
    else if (cm == 1) launch_dfly_absorb_q_q8_xmx<1, 1>(q, args);
    else launch_dfly_absorb_q_q8_xmx<1, 0>(q, args);
  } else if (B <= 4) {
    if (cm == 2) launch_dfly_absorb_q_q8_xmx<4, 2>(q, args);
    else if (cm == 1) launch_dfly_absorb_q_q8_xmx<4, 1>(q, args);
    else launch_dfly_absorb_q_q8_xmx<4, 0>(q, args);
  } else {
    if (cm == 2) launch_dfly_absorb_q_q8_xmx<8, 2>(q, args);
    else if (cm == 1) launch_dfly_absorb_q_q8_xmx<8, 1>(q, args);
    else launch_dfly_absorb_q_q8_xmx<8, 0>(q, args);
  }
}

struct DflyProjVGateQ8Args {
  const int8_t *wdata;
  const bf16 *wscale;
  const float *lat_out;
  const float *gate_s;
  float *attn_o;
  int B;
  int n_heads;
  int v_dim;
  int kv_lora;
};
static_assert(sizeof(DflyProjVGateQ8Args) <= 64, "compact ESIMD ProjVGate Q8 payload");

template <int kM, int CacheMode>
void launch_dfly_proj_v_gate_q8_xmx(sycl::queue &q, const DflyProjVGateQ8Args &args) {
  constexpr int kAcc = kM * 16;
  constexpr int KS = 2;
  const int ntiles_h = args.v_dim / 16;
  const int total_tiles = args.n_heads * ntiles_h;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DflyProjVGateQ8XmxK<kM, CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(total_tiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<KS * kAcc * sizeof(float)>();
          const int gtile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int ntiles_head = args.v_dim / 16;
          const int head = gtile / ntiles_head;
          const int tile = gtile - head * ntiles_head;
          const int ng = args.kv_lora / 32;
          const int g_begin = (part * ng) / KS;
          const int g_end = ((part + 1) * ng) / KS;

          const size_t blk0 = static_cast<size_t>(gtile) * static_cast<size_t>(ng) + static_cast<size_t>(g_begin);
          const int8_t *wp = args.wdata + blk0 * 512u;
          const bf16 *scp = args.wscale + blk0 * 16u;

          const float *x_ptrs[kM];
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            const int rs = (r < args.B) ? r : (args.B - 1);
            x_ptrs[r] = args.lat_out + (static_cast<size_t>(rs) * static_cast<size_t>(args.n_heads) + static_cast<size_t>(head)) * static_cast<size_t>(args.kv_lora) + static_cast<size_t>(g_begin) * 32u;
          }

          esimd::simd<float, kAcc> acc(0.0f);
          for (int g = g_begin; g < g_end; ++g) {
            esimd::simd<int8_t, 256> q0, q1;
            dfly_q8_load_blk2<CacheMode>(wp, q0, q1);
            esimd::simd<bf16, kM * 16> a0, a1;
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              esimd::simd<float, 32> xf = esimd::block_load<float, 32>(x_ptrs[r]);
              a0.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(0).read());
              a1.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(16).read());
              x_ptrs[r] += 32;
            }
            esimd::simd<float, kAcc> gsum(0.0f);
            {
              esimd::simd<bf16, 256> b0 = esimd::simd<float, 256>(q0);
              gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b0, a0);
            }
            {
              esimd::simd<bf16, 256> b1 = esimd::simd<float, 256>(q1);
              gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b1, a1);
            }
            const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(scp);
#pragma unroll
            for (int r = 0; r < kM; ++r) acc.template select<16, 1>(r * 16) += gsum.template select<16, 1>(r * 16) * sc;
            wp += 512u;
            scp += 16u;
          }

          esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(part * kAcc * sizeof(float)), acc);
          esimd::barrier();
          for (int r = part; r < args.B; r += KS) {
            esimd::simd<float, 16> sum = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(r * 16 * sizeof(float)));
            sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>((kAcc + r * 16) * sizeof(float)));
            const size_t ooff = (static_cast<size_t>(r) * static_cast<size_t>(args.n_heads) + static_cast<size_t>(head)) * static_cast<size_t>(args.v_dim) + static_cast<size_t>(tile) * 16u;
            const esimd::simd<float, 16> gv = esimd::block_load<float, 16>(args.gate_s + ooff);
            const esimd::simd<float, 16> sig = 1.0f / (1.0f + esimd::exp(-gv));
            esimd::block_store<float, 16>(args.attn_o + ooff, sum * sig);
          }
        });
  });
}

void gpu_proj_v_gate_q8_xmx(sycl::queue &q, int B, int n_heads, int v_dim, int kv_lora,
                            const float *lat_out, const int8_t *wvc_q8_w, const bf16 *wvc_q8_sc,
                            const float *gate_s, float *attn_o) {
  const bool stream = !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
  const int cm = dfly_cache_mode(stream);
  if ((v_dim & 15) != 0 || (kv_lora & 31) != 0 || B <= 0 || B > 8) dfail("proj_v_gate_q8_xmx requires aligned dims and 1<=B<=8");
  const DflyProjVGateQ8Args args{wvc_q8_w, wvc_q8_sc, lat_out, gate_s, attn_o, B, n_heads, v_dim, kv_lora};
  if (B <= 1) {
    if (cm == 2) launch_dfly_proj_v_gate_q8_xmx<1, 2>(q, args);
    else if (cm == 1) launch_dfly_proj_v_gate_q8_xmx<1, 1>(q, args);
    else launch_dfly_proj_v_gate_q8_xmx<1, 0>(q, args);
  } else if (B <= 4) {
    if (cm == 2) launch_dfly_proj_v_gate_q8_xmx<4, 2>(q, args);
    else if (cm == 1) launch_dfly_proj_v_gate_q8_xmx<4, 1>(q, args);
    else launch_dfly_proj_v_gate_q8_xmx<4, 0>(q, args);
  } else {
    if (cm == 2) launch_dfly_proj_v_gate_q8_xmx<8, 2>(q, args);
    else if (cm == 1) launch_dfly_proj_v_gate_q8_xmx<8, 1>(q, args);
    else launch_dfly_proj_v_gate_q8_xmx<8, 0>(q, args);
  }
}

// Fused post_proj_norm(d_o) -> d_h += d_on -> post_attn_norm(d_h) -> d_hn (-10 launches across 5L, zero d_on DRAM!)
struct DflyPostProjAddPostAttnNormArgs {
  const float *d_o;
  const float *w_post_proj;
  float *d_h;
  const float *w_post_attn;
  float *d_hn;
  int dim;
  float eps;
};
static_assert(sizeof(DflyPostProjAddPostAttnNormArgs) <= 64, "compact ESIMD fused norm payload");

void gpu_post_proj_add_post_attn_norm(sycl::queue &q, const float *d_o, const float *w_post_proj,
                                      float *d_h, const float *w_post_attn, float *d_hn,
                                      int rows, int dim, float eps) {
  const DflyPostProjAddPostAttnNormArgs args{d_o, w_post_proj, d_h, w_post_attn, d_hn, dim, eps};
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DflyPostProjAddPostAttnNormK>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * 16u, 16u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<16 * sizeof(float)>();
          const int r = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          const int n16 = args.dim >> 4;
          const int i0 = (tid * n16) / 16;
          const int i1 = ((tid + 1) * n16) / 16;
          const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(args.dim);
          const float *orow = args.d_o + row_off;
          float *hrow = args.d_h + row_off;
          float *hnrow = args.d_hn + row_off;

          esimd::simd<float, 16> sso(0.0f);
          for (int i = i0; i < i1; ++i) {
            const esimd::simd<float, 16> ov = esimd::block_load<float, 16>(orow + i * 16);
            sso += ov * ov;
          }
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                       esimd::simd<float, 1>(dfly_hsum16(sso)));
          esimd::barrier();
          const float inv_o = esimd::rsqrt(esimd::simd<float, 1>(dfly_hsum16(esimd::slm_block_load<float, 16>(0u)) / static_cast<float>(args.dim) + args.eps))[0];

          esimd::simd<float, 16> ssh(0.0f);
          for (int i = i0; i < i1; ++i) {
            const int off = i * 16;
            const esimd::simd<float, 16> ov = esimd::block_load<float, 16>(orow + off);
            const esimd::simd<float, 16> wp = esimd::block_load<float, 16>(args.w_post_proj + off);
            const esimd::simd<float, 16> hv = esimd::block_load<float, 16>(hrow + off) + ov * inv_o * wp;
            esimd::block_store<float, 16>(hrow + off, hv);
            ssh += hv * hv;
          }
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                       esimd::simd<float, 1>(dfly_hsum16(ssh)));
          esimd::barrier();
          const float inv_h = esimd::rsqrt(esimd::simd<float, 1>(dfly_hsum16(esimd::slm_block_load<float, 16>(0u)) / static_cast<float>(args.dim) + args.eps))[0];

          for (int i = i0; i < i1; ++i) {
            const int off = i * 16;
            const esimd::simd<float, 16> hv = esimd::block_load<float, 16>(hrow + off);
            const esimd::simd<float, 16> wa = esimd::block_load<float, 16>(args.w_post_attn + off);
            esimd::block_store<float, 16>(hnrow + off, hv * inv_h * wa);
          }
        });
  });
}

// Reads W_kc_t ONCE across all B=8 rows (8x DRAM reduction + 64B coalesced loads)!
void gpu_absorb_q_fast(sycl::queue &q, int B, int n_heads, int qk_nope, int qk_rope, int kv_lora,
                       const float *q_st, const bf16 *wkc_t, float *q_abs) {
  const int qk_dim = qk_nope + qk_rope;
  const int lat_dim = kv_lora + qk_rope;
  constexpr int L = 16;
  constexpr int kItemsPerWg = 8;
  constexpr size_t kWg = L * kItemsPerWg;
  const size_t n_items = static_cast<size_t>(n_heads) * static_cast<size_t>(lat_dim);
  const size_t n_wgs = (n_items + kItemsPerWg - 1) / kItemsPerWg;
  q.parallel_for<DflyAbsorbQFastK>(
      sycl::nd_range<1>(n_wgs * kWg, kWg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t item = it.get_global_id(0) / L;
        const int lane = static_cast<int>(it.get_global_id(0)) & (L - 1);
        auto sg = it.get_sub_group();
        if (item >= n_items) return;
        const int col = static_cast<int>(item % static_cast<size_t>(lat_dim));
        const int h = static_cast<int>(item / static_cast<size_t>(lat_dim));
        if (col < kv_lora) {
          const bf16 *wrow = wkc_t + (static_cast<size_t>(h) * kv_lora + col) * qk_nope;
          float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          for (int d = lane; d < qk_nope; d += L) {
            const float wv = static_cast<float>(wrow[d]);
            for (int b = 0; b < B; ++b) {
              acc[b] += q_st[(static_cast<size_t>(b) * n_heads + h) * qk_dim + d] * wv;
            }
          }
          for (int b = 0; b < B; ++b) {
            const float sum = sycl::reduce_over_group(sg, acc[b], sycl::plus<float>());
            if (lane == 0) {
              q_abs[(static_cast<size_t>(b) * n_heads + h) * lat_dim + col] = sum;
            }
          }
        } else {
          if (lane == 0) {
            const int pe = col - kv_lora;
            for (int b = 0; b < B; ++b) {
              q_abs[(static_cast<size_t>(b) * n_heads + h) * lat_dim + col] =
                  q_st[(static_cast<size_t>(b) * n_heads + h) * qk_dim + qk_nope + pe];
            }
          }
        }
      });
}

// Fast multi-row W_vc projection + sigmoid gate: reads W_vc [H, 256, 512] ONCE for all B=8 rows (8x DRAM reduction!)
void gpu_proj_v_gate_fast(sycl::queue &q, int B, int n_heads, int qk_nope, int v_dim, int kv_lora,
                          const float *lat_out, const bf16 *kv_b, const float *gate_s, float *attn_o) {
  const int kvb_h_stride = (qk_nope + v_dim) * kv_lora;
  constexpr int L = 16;
  constexpr int kItemsPerWg = 8;
  constexpr size_t kWg = L * kItemsPerWg;
  const size_t n_items = static_cast<size_t>(n_heads) * static_cast<size_t>(v_dim);
  const size_t n_wgs = (n_items + kItemsPerWg - 1) / kItemsPerWg;
  q.parallel_for<DflyProjVGateFastK>(
      sycl::nd_range<1>(n_wgs * kWg, kWg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t item = it.get_global_id(0) / L;
        const int lane = static_cast<int>(it.get_global_id(0)) & (L - 1);
        auto sg = it.get_sub_group();
        if (item >= n_items) return;
        const int vd = static_cast<int>(item % static_cast<size_t>(v_dim));
        const int h = static_cast<int>(item / static_cast<size_t>(v_dim));
        const bf16 *wvc = kv_b + static_cast<size_t>(h) * kvb_h_stride + static_cast<size_t>(qk_nope + vd) * kv_lora;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int m = lane; m < kv_lora; m += L) {
          const float wv = static_cast<float>(wvc[m]);
          for (int b = 0; b < B; ++b) {
            acc[b] += lat_out[(static_cast<size_t>(b) * n_heads + h) * kv_lora + m] * wv;
          }
        }
        for (int b = 0; b < B; ++b) {
          const float sum = sycl::reduce_over_group(sg, acc[b], sycl::plus<float>());
          if (lane == 0) {
            const size_t oidx = (static_cast<size_t>(b) * n_heads + h) * v_dim + vd;
            const float g = gate_s[oidx];
            attn_o[oidx] = sum * (1.0f / (1.0f + sycl::native::exp(-g)));
          }
        }
      });
}

// Device-to-device append of target layers [25, 29, 33, 37, 41] FP32 latents into Card-0 BF16 KV ring!
void gpu_ring_append(sycl::queue &q, int rows, int ring_slots, int ring_cap, int lat_dim,
                     const int32_t *d_slots, const int32_t *d_pos,
                     const float *lat0, const float *lat1, const float *lat2, const float *lat3, const float *lat4,
                     bf16 *d_ring_all, const int32_t *d_tree_path = nullptr, int src_rows = 0) {
  const int max_sr = (src_rows > 0) ? src_rows : rows;
  constexpr int kWg = 256;
  const int n_blocks = rows * 5;
  const int sink = Hy41Dfly21Drafter::kRingSink;
  const int win = ring_cap - sink;
  q.parallel_for<DflyRingAppendK>(
      sycl::nd_range<1>(static_cast<size_t>(n_blocks) * kWg, kWg),
      [=](sycl::nd_item<1> it) {
        const int blk = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int r = blk / 5;
        const int dl = blk - r * 5;
        const int sl = d_slots[r];
        const int pos = d_pos[r];
        if (sl < 0 || sl >= ring_slots || pos < 0) return;
        const int ridx = (pos < sink) ? pos : (sink + ((pos - sink) % win));
        const float *src = (dl == 0) ? lat0 : (dl == 1) ? lat1 : (dl == 2) ? lat2 : (dl == 3) ? lat3 : lat4;
        if (!src) return;
        const int src_r = d_tree_path ? d_tree_path[r] : r;
        if (src_r < 0 || src_r >= max_sr) return;
        const float *srow = src + static_cast<size_t>(src_r) * lat_dim;
        bf16 *drow = d_ring_all + ((static_cast<size_t>(sl) * 5u + static_cast<size_t>(dl)) *
                                       static_cast<size_t>(ring_cap) +
                                   static_cast<size_t>(ridx)) *
                                      static_cast<size_t>(lat_dim);
        for (int d = tid; d < lat_dim; d += kWg) {
          drow[d] = bf16(srow[d]);
        }
      });
}

// Graph-capturable RoPE + draft latent pack reading block_pos0 from d_meta[0]!
void gpu_rope_and_pack_draft_meta(sycl::queue &q, int B, int n_heads, int qk_nope, int qk_rope,
                                  int kv_lora, const int32_t *d_meta, float theta,
                                  float *q_st, const float *c_d, const float *k_pe_in, float *lat_d) {
  const int qk_dim = qk_nope + qk_rope;
  const int lat_dim = kv_lora + qk_rope;
  const size_t total = static_cast<size_t>(B) * (n_heads + 1) * (qk_rope / 2);
  constexpr size_t kWg = 256;
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<DflyRopeMetaK>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t gid = it.get_global_id(0);
    if (gid >= total) return;
    const int pos0 = d_meta[0];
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
      for (int c = pair; c < kv_lora; c += half) {
        lat_d[static_cast<size_t>(b) * lat_dim + c] = c_d[static_cast<size_t>(b) * kv_lora + c];
      }
    }
  });
}

// Graph-capturable O(1) resident Card-0 BF16 KV ring absorbed MLA attention (16 sinks + recent <= ring_cap-margin)!
// Split the ring into kRingSplits parts across sub-groups with 16-byte coalesced BF16 loads, then merge [m, l, acc512].
constexpr int kRingSplits = 16;
constexpr size_t kRingPart = 2 + 512;

void gpu_absorbed_mla_attn_ring_bf16(sycl::queue &q, int B, int n_heads, int kv_lora, int qk_rope,
                                     int layer_idx, int ring_cap, bool causal, float scale,
                                     const int32_t *d_meta, const float *q_abs, const bf16 *d_ring_all,
                                     const float *draft_lat, const float *sinks, float *d_part, float *lat_out) {
  if (kv_lora != 512 || qk_rope != 64) dfail("gpu_absorbed_mla_attn_ring_bf16 requires kv_lora == 512, qk_rope == 64");
  constexpr int kLat = 576;
  const int sink = Hy41Dfly21Drafter::kRingSink;
  const int win = ring_cap - sink;
  const int max_active = ring_cap - Hy41Dfly21Drafter::kRingMargin;
  constexpr int L = 16;
  constexpr size_t kWg = L * 4;
  const size_t n_bh = static_cast<size_t>(B) * static_cast<size_t>(n_heads);
  if ((n_bh * kRingSplits) % 4u != 0u) dfail("gpu_absorbed_mla_attn_ring_bf16 requires (B * n_heads * kRingSplits) % 4 == 0");
  q.parallel_for<DflyAbsorbedAttnRingK>(
      sycl::nd_range<1>(n_bh * kRingSplits * L, kWg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t task = it.get_global_id(0) / L;
        const int lane = static_cast<int>(it.get_global_id(0)) & (L - 1);
        const int sp = static_cast<int>(task % kRingSplits);
        const size_t bh = task / kRingSplits;
        auto sg = it.get_sub_group();
        const int ctx_len = d_meta[1];
        const int slot = d_meta[2];
        const int n_ctx = (ctx_len <= max_active) ? ctx_len : max_active;
        const int recent_start = ctx_len - (max_active - sink);
        const bf16 *ring_layer = d_ring_all + (static_cast<size_t>(slot) * 5u + static_cast<size_t>(layer_idx)) *
                                                  static_cast<size_t>(ring_cap) * kLat;
        const int b = static_cast<int>(bh / static_cast<size_t>(n_heads));
        const int h = static_cast<int>(bh - static_cast<size_t>(b) * static_cast<size_t>(n_heads));

        // Lane k holds latent channels c*128 + k*8 + (0..7), c < 4, and rope channels 512 + k*4 + (0..3).
        const float *qrow = q_abs + bh * kLat;
        float ql[32], qr[4], acc[32];
        for (int i = 0; i < 32; ++i) {
          ql[i] = qrow[(i >> 3) * 128 + lane * 8 + (i & 7)];
          acc[i] = 0.0f;
        }
        for (int i = 0; i < 4; ++i) qr[i] = qrow[512 + lane * 4 + i];
        float m_run = (sp == 0) ? sinks[h] : -1e30f;
        float l_run = (sp == 0) ? 1.0f : 0.0f;

        const int total_k = n_ctx + (causal ? (b + 1) : B);
        const int k1 = total_k * (sp + 1) / kRingSplits;
        for (int ki = total_k * sp / kRingSplits; ki < k1; ++ki) {
          float dot = 0.0f;
          if (ki < n_ctx) {
            const int p = (ctx_len <= max_active || ki < sink) ? ki : (recent_start + (ki - sink));
            const int ridx = (p < sink) ? p : (sink + ((p - sink) % win));
            const bf16 *krow = ring_layer + static_cast<size_t>(ridx) * kLat;
            // Pack BF16 pairs in 16 uint32 registers (16 GRFs vs 32 GRFs -> zero BMG register spills, 1 load/token!)
            uint32_t vp[16];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const auto w = *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(krow + c * 128 + lane * 8);
#pragma unroll
              for (int u = 0; u < 4; ++u) {
                const uint32_t wu = w[u];
                vp[c * 4 + u] = wu;
                dot += ql[c * 8 + u * 2] * sycl::bit_cast<float>(wu << 16) +
                       ql[c * 8 + u * 2 + 1] * sycl::bit_cast<float>(wu & 0xFFFF0000u);
              }
            }
            const auto wr = *reinterpret_cast<const sycl::vec<uint32_t, 2> *>(krow + 512 + lane * 4);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              dot += qr[u * 2] * sycl::bit_cast<float>(static_cast<uint32_t>(wr[u]) << 16) +
                     qr[u * 2 + 1] * sycl::bit_cast<float>(static_cast<uint32_t>(wr[u]) & 0xFFFF0000u);
            }
            const float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
            const float m_new = sycl::fmax(m_run, sc);
            const float alpha = sycl::exp(m_run - m_new), pv = sycl::exp(sc - m_new);
            l_run = l_run * alpha + pv;
            m_run = m_new;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const uint32_t wu = vp[i];
              acc[i * 2] = acc[i * 2] * alpha + pv * sycl::bit_cast<float>(wu << 16);
              acc[i * 2 + 1] = acc[i * 2 + 1] * alpha + pv * sycl::bit_cast<float>(wu & 0xFFFF0000u);
            }
          } else {
            const float *krow = draft_lat + static_cast<size_t>(ki - n_ctx) * kLat;
#pragma unroll
            for (int i = 0; i < 32; ++i) dot += ql[i] * krow[(i >> 3) * 128 + lane * 8 + (i & 7)];
#pragma unroll
            for (int i = 0; i < 4; ++i) dot += qr[i] * krow[512 + lane * 4 + i];
            const float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
            const float m_new = sycl::fmax(m_run, sc);
            const float alpha = sycl::exp(m_run - m_new), pv = sycl::exp(sc - m_new);
            l_run = l_run * alpha + pv;
            m_run = m_new;
#pragma unroll
            for (int i = 0; i < 32; ++i) acc[i] = acc[i] * alpha + pv * krow[(i >> 3) * 128 + lane * 8 + (i & 7)];
          }
        }
        float *part = d_part + task * kRingPart;
        if (lane == 0) {
          part[0] = m_run;
          part[1] = l_run;
        }
        for (int i = 0; i < 32; ++i) part[2 + (i >> 3) * 128 + lane * 8 + (i & 7)] = acc[i];
      });
  q.parallel_for<DflyAbsorbedAttnMergeK>(sycl::range<1>(n_bh * 512u), [=](sycl::id<1> id) {
    const size_t bh = id[0] >> 9, d = id[0] & 511u;
    const float *part = d_part + bh * kRingSplits * kRingPart;
    float m = part[0];
    for (int s = 1; s < kRingSplits; ++s) m = sycl::fmax(m, part[s * kRingPart]);
    float l = 0.0f, a = 0.0f;
    for (int s = 0; s < kRingSplits; ++s) {
      const float *ps = part + s * kRingPart;
      const float w = sycl::exp(ps[0] - m);
      l += w * ps[1];
      a += w * ps[2 + d];
    }
    lat_out[id[0]] = a / l;
  });
}

// GPU MTP fuse012 prep: RMSNorm(anchor_emb_bf16, enorm) || RMSNorm(h_tgt_bf16, hnorm) -> cat_eh [2*H]
void gpu_mtp_cat_norm_bf16(sycl::queue &q, int H, float eps,
                           const bf16 *anchor_emb, const float *enorm,
                           const bf16 *h_tgt, const float *hnorm, float *cat_eh) {
  constexpr int kWg = 256;
  constexpr int kSg = 16;
  constexpr int kNSg = kWg / kSg;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kNSg), h);
    h.parallel_for<DflyMtpCatNormK>(
        sycl::nd_range<1>(2 * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
          const int grp = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          const int sg_id = tid >> 4;
          const int lane = tid & 15;
          auto sg = it.get_sub_group();
          const bf16 *src = (grp == 0) ? anchor_emb : h_tgt;
          const float *w = (grp == 0) ? enorm : hnorm;
          float *dst = cat_eh + static_cast<size_t>(grp) * H;
          float ss = 0.0f;
          for (int i = tid; i < H; i += kWg) {
            const float v = static_cast<float>(src[i]);
            ss += v * v;
          }
          ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
          if (lane == 0) smem[sg_id] = ss;
          sycl::group_barrier(it.get_group());
          float tot = (lane < kNSg) ? smem[lane] : 0.0f;
          tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
          const float inv = sycl::rsqrt(tot / static_cast<float>(H) + eps);
          for (int i = tid; i < H; i += kWg) {
            dst[i] = static_cast<float>(src[i]) * inv * w[i];
          }
        });
  });
}

// GPU MTP scatter fuse012: fills d_h [B, H] from anchor_emb, mask_emb, f_mtp, gate/gate1/gate2
void gpu_mtp_scatter_fuse(sycl::queue &q, int B, int H, bool use_fuse012,
                          const bf16 *anchor_emb, const bf16 *mask_emb, const float *f_mtp,
                          const float *gate, const float *gate1, const float *gate2, float *d_h) {
  constexpr size_t kWg = 256;
  const size_t total = static_cast<size_t>(B) * static_cast<size_t>(H);
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<DflyMtpScatterK>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t gid = it.get_global_id(0);
    if (gid >= total) return;
    const int s = static_cast<int>(gid / static_cast<size_t>(H));
    const int d = static_cast<int>(gid - static_cast<size_t>(s) * static_cast<size_t>(H));
    if (s == 0) {
      d_h[gid] = static_cast<float>(anchor_emb[d]) + gate[d] * f_mtp[d];
    } else if (use_fuse012 && s == 1) {
      d_h[gid] = static_cast<float>(mask_emb[d]) + gate1[d] * f_mtp[d];
    } else if (use_fuse012 && s == 2) {
      d_h[gid] = static_cast<float>(mask_emb[d]) + gate2[d] * f_mtp[d];
    } else {
      d_h[gid] = static_cast<float>(mask_emb[d]);
    }
  });
}

// GPU Logit Correction cat-norm: RMSNorm(hf_k f32, lc_hnorm) || RMSNorm(prev_emb bf16, lc_enorm) -> d_lc_cat[2*H]
void gpu_lc_cat_norm(sycl::queue &q, int H, float eps,
                     const float *hf_k, const float *lc_hnorm,
                     const bf16 *prev_emb_bf16, const float *lc_enorm, float *d_lc_cat) {
  constexpr int kWg = 256;
  constexpr int kSg = 16;
  constexpr int kNSg = kWg / kSg;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kNSg), h);
    h.parallel_for<DflyLcCatNormK>(
        sycl::nd_range<1>(2 * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
          const int grp = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          const int sg_id = tid >> 4;
          const int lane = tid & 15;
          auto sg = it.get_sub_group();
          float ss = 0.0f;
          if (grp == 0) {
            for (int i = tid; i < H; i += kWg) ss += hf_k[i] * hf_k[i];
          } else {
            for (int i = tid; i < H; i += kWg) {
              const float v = static_cast<float>(prev_emb_bf16[i]);
              ss += v * v;
            }
          }
          ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
          if (lane == 0) smem[sg_id] = ss;
          sycl::group_barrier(it.get_group());
          float tot = (lane < kNSg) ? smem[lane] : 0.0f;
          tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
          const float inv = sycl::rsqrt(tot / static_cast<float>(H) + eps);
          float *dst = d_lc_cat + static_cast<size_t>(grp) * H;
          if (grp == 0) {
            for (int i = tid; i < H; i += kWg) dst[i] = hf_k[i] * inv * lc_hnorm[i];
          } else {
            for (int i = tid; i < H; i += kWg) dst[i] = static_cast<float>(prev_emb_bf16[i]) * inv * lc_enorm[i];
          }
        });
  });
}

// On-GPU embedding lookup + dual RMSNorm concat for fused single-graph DFly2.1 LC steps (0 host syncs/H2Ds!)
void gpu_lc_cat_norm_from_tok(sycl::queue &q, int H, float eps,
                              const float *hf_k, const float *lc_hnorm,
                              const bf16 *d_embed_table, const int32_t *d_prev_tok, int vocab_size,
                              const float *lc_enorm, float *d_lc_cat) {
  constexpr int kWg = 256;
  constexpr int kSg = 16;
  constexpr int kNSg = kWg / kSg;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kNSg), h);
    h.parallel_for<DflyLcCatNormTokK>(
        sycl::nd_range<1>(2 * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
          const int grp = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          const int sg_id = tid >> 4;
          const int lane = tid & 15;
          auto sg = it.get_sub_group();
          int32_t tok = d_prev_tok[0];
          if (tok < 0) tok = 0;
          if (tok >= vocab_size) tok = vocab_size - 1;
          const bf16 *prev_emb_bf16 = d_embed_table + static_cast<size_t>(tok) * static_cast<size_t>(H);
          float ss = 0.0f;
          if (grp == 0) {
            for (int i = tid; i < H; i += kWg) ss += hf_k[i] * hf_k[i];
          } else {
            for (int i = tid; i < H; i += kWg) {
              const float v = static_cast<float>(prev_emb_bf16[i]);
              ss += v * v;
            }
          }
          ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
          if (lane == 0) smem[sg_id] = ss;
          sycl::group_barrier(it.get_group());
          float tot = (lane < kNSg) ? smem[lane] : 0.0f;
          tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
          const float inv = sycl::rsqrt(tot / static_cast<float>(H) + eps);
          float *dst = d_lc_cat + static_cast<size_t>(grp) * H;
          if (grp == 0) {
            for (int i = tid; i < H; i += kWg) dst[i] = hf_k[i] * inv * lc_hnorm[i];
          } else {
            for (int i = tid; i < H; i += kWg) dst[i] = static_cast<float>(prev_emb_bf16[i]) * inv * lc_enorm[i];
          }
        });
  });
}

// GPU confidence head dot product: conf_b + dot(conf_w[:H], hf_k) + dot(conf_w[H:], lc_z) -> d_conf_out[0]
void gpu_conf_logit(sycl::queue &q, int H, int lc_rank, float conf_b,
                    const float *conf_w, const float *hf_k, const float *lc_z, float *d_conf_out) {
  constexpr int kWg = 256;
  constexpr int kSg = 16;
  constexpr int kNSg = kWg / kSg;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kNSg), h);
    h.parallel_for<DflyConfLogitK>(
        sycl::nd_range<1>(kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
          const int tid = static_cast<int>(it.get_local_id(0));
          const int sg_id = tid >> 4;
          const int lane = tid & 15;
          auto sg = it.get_sub_group();
          float s = 0.0f;
          for (int i = tid; i < H; i += kWg) s += conf_w[i] * hf_k[i];
          for (int i = tid; i < lc_rank; i += kWg) s += conf_w[H + i] * lc_z[i];
          s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
          if (lane == 0) smem[sg_id] = s;
          sycl::group_barrier(it.get_group());
          float tot = (lane < kNSg) ? smem[lane] : 0.0f;
          tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
          if (tid == 0) d_conf_out[0] = conf_b + tot;
        });
  });
}

void gpu_rmsnorm(sycl::queue &q, const float *x, const float *w, int rows, int dim, float eps, float *y) {
  if ((dim & 15) == 0 && dim > 0) {
    q.submit([&](sycl::handler &h) {
      h.parallel_for<DflyRmsNormEsimdK>(
          sycl::nd_range<1>(static_cast<size_t>(rows) * 16u, 16u),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<16 * sizeof(float)>();
            const int r = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const int n16 = dim >> 4;
            const int i0 = (tid * n16) / 16;
            const int i1 = ((tid + 1) * n16) / 16;
            const float *xr = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
            float *yr = y + static_cast<size_t>(r) * static_cast<size_t>(dim);
            esimd::simd<float, 16> ss(0.0f);
            for (int i = i0; i < i1; ++i) {
              const esimd::simd<float, 16> v = esimd::block_load<float, 16>(xr + i * 16);
              ss += v * v;
            }
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                         esimd::simd<float, 1>(dfly_hsum16(ss)));
            esimd::barrier();
            const float inv = esimd::rsqrt(esimd::simd<float, 1>(dfly_hsum16(esimd::slm_block_load<float, 16>(0u)) / static_cast<float>(dim) + eps))[0];
            for (int i = i0; i < i1; ++i) {
              const int off = i * 16;
              const esimd::simd<float, 16> v = esimd::block_load<float, 16>(xr + off);
              const esimd::simd<float, 16> ww = esimd::block_load<float, 16>(w + off);
              esimd::block_store<float, 16>(yr + off, v * inv * ww);
            }
          });
    });
    return;
  }
  constexpr int kWg = 256;
  constexpr int kSg = 16;
  constexpr int kNSg = kWg / kSg;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kNSg), h);
    h.parallel_for<DflyRmsNormK>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
          const int r = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          const int sg_id = tid >> 4;
          const int lane = tid & 15;
          auto sg = it.get_sub_group();
          const float *xr = x + static_cast<size_t>(r) * dim;
          float *yr = y + static_cast<size_t>(r) * dim;
          float s = 0.0f;
          for (int c = tid; c < dim; c += kWg) s += xr[c] * xr[c];
          s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
          if (lane == 0) smem[sg_id] = s;
          sycl::group_barrier(it.get_group());
          float tot = (lane < kNSg) ? smem[lane] : 0.0f;
          tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
          const float inv = sycl::rsqrt(tot / static_cast<float>(dim) + eps);
          for (int c = tid; c < dim; c += kWg) yr[c] = xr[c] * inv * w[c];
        });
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

struct DflyGemvInt4EsimdArgs {
  const float *a;
  const uint32_t *packed;
  const bf16 *sc;
  float *out;
  int n;
  int ng;
  int pk_cols;
};
static_assert(sizeof(DflyGemvInt4EsimdArgs) <= 64, "compact DFly INT4 GEMV ESIMD payload");

template <int KS, int CacheMode>
class DflyGemvInt4EsimdK;

template <int KS, int CacheMode>
class DflyLcGateUpSiluEsimdK;

struct DflyLcGateUpArgs {
  const float *a;
  const uint32_t *g_pk;
  const bf16 *g_sc;
  const uint32_t *u_pk;
  const bf16 *u_sc;
  float *out;
  int n;
  int ng;
  int pk_cols;
};
static_assert(sizeof(DflyLcGateUpArgs) <= 64, "compact DFly LC GateUpSiLU ESIMD payload");

SYCL_ESIMD_FUNCTION inline float dfly_int4_g128_dot_group(const esimd::simd<uint32_t, 16> &pw,
                                                          const float *ap, float s) {
  esimd::simd<float, 64> a_lo = esimd::block_load<float, 64>(ap);
  esimd::simd<float, 64> a_hi = esimd::block_load<float, 64>(ap + 64);
  esimd::simd<float, 16> psum(0.0f);
#pragma unroll
  for (int bi = 0; bi < 8; ++bi) {
    esimd::simd<float, 16> av;
    av.select<8, 1>(0) = a_lo.select<8, 8>(bi).read();
    av.select<8, 1>(8) = a_hi.select<8, 8>(bi).read();
    const esimd::simd<int32_t, 16> qi = esimd::simd<int32_t, 16>((pw >> (4 * bi)) & 0xFu) - 8;
    psum += av * esimd::simd<float, 16>(qi);
  }
  return dfly_hsum16(psum) * s;
}

SYCL_ESIMD_FUNCTION inline void dfly_int4_g128_dot_group_pair(const esimd::simd<uint32_t, 16> &pw_g,
                                                              const esimd::simd<uint32_t, 16> &pw_u,
                                                              const float *ap, float sg, float su,
                                                              float &gacc, float &uacc) {
  esimd::simd<float, 64> a_lo = esimd::block_load<float, 64>(ap);
  esimd::simd<float, 64> a_hi = esimd::block_load<float, 64>(ap + 64);
  esimd::simd<float, 16> pg(0.0f), pu(0.0f);
#pragma unroll
  for (int bi = 0; bi < 8; ++bi) {
    esimd::simd<float, 16> av;
    av.select<8, 1>(0) = a_lo.select<8, 8>(bi).read();
    av.select<8, 1>(8) = a_hi.select<8, 8>(bi).read();
    const esimd::simd<int32_t, 16> qg = esimd::simd<int32_t, 16>((pw_g >> (4 * bi)) & 0xFu) - 8;
    const esimd::simd<int32_t, 16> qu = esimd::simd<int32_t, 16>((pw_u >> (4 * bi)) & 0xFu) - 8;
    pg += av * esimd::simd<float, 16>(qg);
    pu += av * esimd::simd<float, 16>(qu);
  }
  gacc += dfly_hsum16(pg) * sg;
  uacc += dfly_hsum16(pu) * su;
}

// ESIMD .st.ca/.st.uc 2x K-unrolled 128B-burst INT4-g128 GEMV (0 in-loop 64b mul!)
template <int KS, int CacheMode>
void launch_dfly_gemv_int4_esimd(sycl::queue &q, const DflyGemvInt4EsimdArgs &args) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DflyGemvInt4EsimdK<KS, CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(args.n) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * sizeof(float)>();
          const int r = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = (part * args.ng) / KS;
          const int g_end = ((part + 1) * args.ng) / KS;

          const uint32_t *pr = args.packed + static_cast<size_t>(r) * static_cast<size_t>(args.pk_cols) + static_cast<size_t>(g_begin) * 16u;
          const bf16 *sr = args.sc + static_cast<size_t>(r) * static_cast<size_t>(args.ng) + static_cast<size_t>(g_begin);
          const float *ap = args.a + static_cast<size_t>(g_begin) * 128u;

          float acc = 0.0f;
          int g = g_begin;
          for (; g + 1 < g_end; g += 2) {
            esimd::simd<uint32_t, 32> pw32;
            if constexpr (CacheMode == 3) pw32 = esimd::block_load<uint32_t, 32>(pr, kDflyStreamStCa);
            else if constexpr (CacheMode == 2) pw32 = esimd::block_load<uint32_t, 32>(pr, kDflyStreamStUc);
            else if constexpr (CacheMode == 1) pw32 = esimd::block_load<uint32_t, 32>(pr, kDflyPastL2);
            else pw32 = esimd::block_load<uint32_t, 32>(pr);
            const float s0 = static_cast<float>(sr[0]);
            const float s1 = static_cast<float>(sr[1]);
            acc += dfly_int4_g128_dot_group(pw32.select<16, 1>(0).read(), ap, s0);
            acc += dfly_int4_g128_dot_group(pw32.select<16, 1>(16).read(), ap + 128, s1);
            pr += 32u;
            sr += 2u;
            ap += 256u;
          }
          if (g < g_end) {
            esimd::simd<uint32_t, 16> pw16;
            if constexpr (CacheMode == 3) pw16 = esimd::block_load<uint32_t, 16>(pr, kDflyStreamStCa);
            else if constexpr (CacheMode == 2) pw16 = esimd::block_load<uint32_t, 16>(pr, kDflyStreamStUc);
            else if constexpr (CacheMode == 1) pw16 = esimd::block_load<uint32_t, 16>(pr, kDflyPastL2);
            else pw16 = esimd::block_load<uint32_t, 16>(pr);
            acc += dfly_int4_g128_dot_group(pw16, ap, static_cast<float>(sr[0]));
          }

          if constexpr (KS == 1) {
            args.out[r] = acc;
          } else {
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(part * 4)),
                                         esimd::simd<float, 1>(acc));
            esimd::barrier();
            if (part == 0) {
              const esimd::simd<float, KS> sv = esimd::slm_block_load<float, KS>(0u);
              float tot = 0.0f;
#pragma unroll
              for (int p = 0; p < KS; ++p) tot += static_cast<float>(sv[p]);
              args.out[r] = tot;
            }
          }
        });
  });
}

// Fused LC gate_proj + up_proj + SiLU*mul (-10 launches across 5 draft steps, halves d_lc_cat reads, eliminates d_lc_u DRAM!)
template <int KS, int CacheMode>
void launch_dfly_lc_gate_up_silu_esimd(sycl::queue &q, const DflyLcGateUpArgs &args) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DflyLcGateUpSiluEsimdK<KS, CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(args.n) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<2 * KS * sizeof(float)>();
          const int r = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = (part * args.ng) / KS;
          const int g_end = ((part + 1) * args.ng) / KS;

          const size_t row_pk = static_cast<size_t>(r) * static_cast<size_t>(args.pk_cols) + static_cast<size_t>(g_begin) * 16u;
          const size_t row_sc = static_cast<size_t>(r) * static_cast<size_t>(args.ng) + static_cast<size_t>(g_begin);
          const uint32_t *gp = args.g_pk + row_pk;
          const bf16 *gs = args.g_sc + row_sc;
          const uint32_t *up = args.u_pk + row_pk;
          const bf16 *us = args.u_sc + row_sc;
          const float *ap = args.a + static_cast<size_t>(g_begin) * 128u;

          float gacc = 0.0f, uacc = 0.0f;
          int g = g_begin;
          for (; g + 1 < g_end; g += 2) {
            esimd::simd<uint32_t, 32> pwg32, pwu32;
            if constexpr (CacheMode == 3) {
              pwg32 = esimd::block_load<uint32_t, 32>(gp, kDflyStreamStCa);
              pwu32 = esimd::block_load<uint32_t, 32>(up, kDflyStreamStCa);
            } else if constexpr (CacheMode == 2) {
              pwg32 = esimd::block_load<uint32_t, 32>(gp, kDflyStreamStUc);
              pwu32 = esimd::block_load<uint32_t, 32>(up, kDflyStreamStUc);
            } else if constexpr (CacheMode == 1) {
              pwg32 = esimd::block_load<uint32_t, 32>(gp, kDflyPastL2);
              pwu32 = esimd::block_load<uint32_t, 32>(up, kDflyPastL2);
            } else {
              pwg32 = esimd::block_load<uint32_t, 32>(gp);
              pwu32 = esimd::block_load<uint32_t, 32>(up);
            }
            dfly_int4_g128_dot_group_pair(pwg32.select<16, 1>(0).read(), pwu32.select<16, 1>(0).read(),
                                          ap, static_cast<float>(gs[0]), static_cast<float>(us[0]), gacc, uacc);
            dfly_int4_g128_dot_group_pair(pwg32.select<16, 1>(16).read(), pwu32.select<16, 1>(16).read(),
                                          ap + 128u, static_cast<float>(gs[1]), static_cast<float>(us[1]), gacc, uacc);
            gp += 32u; gs += 2u; up += 32u; us += 2u; ap += 256u;
          }
          if (g < g_end) {
            esimd::simd<uint32_t, 16> pwg, pwu;
            if constexpr (CacheMode == 3) {
              pwg = esimd::block_load<uint32_t, 16>(gp, kDflyStreamStCa);
              pwu = esimd::block_load<uint32_t, 16>(up, kDflyStreamStCa);
            } else if constexpr (CacheMode == 2) {
              pwg = esimd::block_load<uint32_t, 16>(gp, kDflyStreamStUc);
              pwu = esimd::block_load<uint32_t, 16>(up, kDflyStreamStUc);
            } else if constexpr (CacheMode == 1) {
              pwg = esimd::block_load<uint32_t, 16>(gp, kDflyPastL2);
              pwu = esimd::block_load<uint32_t, 16>(up, kDflyPastL2);
            } else {
              pwg = esimd::block_load<uint32_t, 16>(gp);
              pwu = esimd::block_load<uint32_t, 16>(up);
            }
            dfly_int4_g128_dot_group_pair(pwg, pwu, ap, static_cast<float>(gs[0]), static_cast<float>(us[0]), gacc, uacc);
          }

          if constexpr (KS == 1) {
            args.out[r] = (gacc / (1.0f + sycl::exp(-gacc))) * uacc;
          } else {
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(part * 4)),
                                         esimd::simd<float, 1>(gacc));
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((KS + part) * 4)),
                                         esimd::simd<float, 1>(uacc));
            esimd::barrier();
            if (part == 0) {
              const esimd::simd<float, KS> sg = esimd::slm_block_load<float, KS>(0u);
              const esimd::simd<float, KS> su = esimd::slm_block_load<float, KS>(static_cast<uint32_t>(KS * sizeof(float)));
              float gv = 0.0f, uv = 0.0f;
#pragma unroll
              for (int p = 0; p < KS; ++p) {
                gv += static_cast<float>(sg[p]);
                uv += static_cast<float>(su[p]);
              }
              args.out[r] = (gv / (1.0f + sycl::exp(-gv))) * uv;
            }
          }
        });
  });
}

void gpu_gemv_int4_g128(sycl::queue &q, int n, int k, const float *a,
                        const int32_t *packed, const bf16 *sc, float *out,
                        bool keep_l2 = false) {
  if (n <= 0 || k <= 0) return;
  const int ng = k / 128;
  const int pk_cols = k / 8;
  if ((k & 127) == 0 && ng > 0) {
    const bool stream = !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
    const int cm = dfly_cache_mode(stream, keep_l2);
    const DflyGemvInt4EsimdArgs args{a, reinterpret_cast<const uint32_t *>(packed), sc, out, n, ng, pk_cols};
    const int ks = (n <= 256 && ng >= 16) ? 16 : ((n <= 4096 && ng >= 8) ? 4 : 1);
    auto dispatch_ks = [&](auto cm_tag) {
      constexpr int CM = decltype(cm_tag)::value;
      if (ks == 16) launch_dfly_gemv_int4_esimd<16, CM>(q, args);
      else if (ks == 4) launch_dfly_gemv_int4_esimd<4, CM>(q, args);
      else launch_dfly_gemv_int4_esimd<1, CM>(q, args);
    };
    if (cm == 3) dispatch_ks(std::integral_constant<int, 3>{});
    else if (cm == 2) dispatch_ks(std::integral_constant<int, 2>{});
    else if (cm == 1) dispatch_ks(std::integral_constant<int, 1>{});
    else dispatch_ks(std::integral_constant<int, 0>{});
    return;
  }
  constexpr int L = 16;
  constexpr int kRowsPerWg = 8;
  constexpr size_t kWg = L * kRowsPerWg;
  const size_t n_wgs = (static_cast<size_t>(n) + kRowsPerWg - 1) / kRowsPerWg;
  q.parallel_for<DflyGemvInt4K>(
      sycl::nd_range<1>(n_wgs * kWg, kWg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t r = it.get_global_id(0) / L;
        const int lane = static_cast<int>(it.get_global_id(0)) & (L - 1);
        auto sg = it.get_sub_group();
        if (r >= static_cast<size_t>(n)) return;
        const int32_t *pr = packed + r * pk_cols;
        const bf16 *sr = sc + r * ng;
        float acc = 0.0f;
        for (int g = 0; g < ng; ++g) {
          const uint32_t word = static_cast<uint32_t>(pr[g * 16 + lane]);
          const int c0 = g * 128 + lane * 8;
          float gsum = 0.0f;
          for (int bi = 0; bi < 8; ++bi) {
            const int qv = static_cast<int>((word >> (4 * bi)) & 0xFu) - 8;
            gsum += a[c0 + bi] * static_cast<float>(qv);
          }
          acc += gsum * static_cast<float>(sr[g]);
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) out[r] = sum;
      });
}

void gpu_silu_mul(sycl::queue &q, size_t n, const float *g, const float *u, float *out);

void gpu_gemv_int4_g128_gate_up_silu(sycl::queue &q, int n, int k, const float *a,
                                     const int32_t *g_pk, const bf16 *g_sc,
                                     const int32_t *u_pk, const bf16 *u_sc,
                                     float *out, float *tmp_u, bool keep_l2) {
  if (n <= 0 || k <= 0) return;
  const int ng = k / 128;
  const int pk_cols = k / 8;
  if ((k & 127) == 0 && ng > 0) {
    const bool stream = !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
    const int cm = dfly_cache_mode(stream, keep_l2);
    const DflyLcGateUpArgs args{a, reinterpret_cast<const uint32_t *>(g_pk), g_sc,
                                reinterpret_cast<const uint32_t *>(u_pk), u_sc, out, n, ng, pk_cols};
    const int ks = (n <= 4096 && ng >= 8) ? 4 : 1;
    auto dispatch_ks = [&](auto cm_tag) {
      constexpr int CM = decltype(cm_tag)::value;
      if (ks == 4) launch_dfly_lc_gate_up_silu_esimd<4, CM>(q, args);
      else launch_dfly_lc_gate_up_silu_esimd<1, CM>(q, args);
    };
    if (cm == 3) dispatch_ks(std::integral_constant<int, 3>{});
    else if (cm == 2) dispatch_ks(std::integral_constant<int, 2>{});
    else if (cm == 1) dispatch_ks(std::integral_constant<int, 1>{});
    else dispatch_ks(std::integral_constant<int, 0>{});
    return;
  }
  gpu_gemv_int4_g128(q, n, k, a, g_pk, g_sc, out, keep_l2);
  gpu_gemv_int4_g128(q, n, k, a, u_pk, u_sc, tmp_u, keep_l2);
  gpu_silu_mul(q, static_cast<size_t>(n), out, tmp_u, out);
}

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
[[maybe_unused]] void gpu_proj_v_gate(sycl::queue &q, int B, int n_heads, int qk_nope, int v_dim, int kv_lora,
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

inline float gpu_gumbel(uint64_t key, uint64_t pos, int32_t token) {
  return xenithium::util::gumbel(key, pos, token);
}

template <int kM, int KS, int CacheMode, bool AddToOut> struct DflyGemmInt4Soa16XmxK;
template <int kM, int KS, int CacheMode> struct DflyGemmInt4GateUpSiluK;
template <int CacheMode> struct DflyLcOutGumbelEsimdStage1K;
struct DflyLcOutGumbelEsimdStage2K;
template <int CacheMode> struct DflyLcOutTopk256EsimdK;

struct DflyGemmInt4Args {
  const float *x;
  const uint32_t *w_pk;
  const bf16 *w_sc;
  float *y;
  int m;
  int n;
  int k;
  int n_grp;
};
static_assert(sizeof(DflyGemmInt4Args) <= 64, "compact ESIMD payload");

struct DflyGemmInt4GateUpArgs {
  const float *x;
  const uint32_t *wg_pk;
  const bf16 *wg_sc;
  const uint32_t *wu_pk;
  const bf16 *wu_sc;
  float *y;
  int m;
  int n;
  int k;
  int n_grp;
};
static_assert(sizeof(DflyGemmInt4GateUpArgs) <= 64, "compact ESIMD GateUpSiLU payload");

template <int kM, int KS, int CacheMode, bool AddToOut>
void launch_dfly_int4_soa16_ks(sycl::queue &q, const DflyGemmInt4Args &args, int n_tiles) {
  constexpr int kAcc = kM * 16;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DflyGemmInt4Soa16XmxK<kM, KS, CacheMode, AddToOut>>(
        sycl::nd_range<1>(static_cast<size_t>(n_tiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<KS * kAcc * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = (part * args.n_grp) / KS;
          const int g_end = ((part + 1) * args.n_grp) / KS;

          const size_t blk0 = static_cast<size_t>(tile) * static_cast<size_t>(args.n_grp) + static_cast<size_t>(g_begin);
          const uint32_t *gp = args.w_pk + blk0 * 256u;
          const bf16 *scp = args.w_sc + blk0 * 16u;
          const float *x_ptrs[kM];
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            const int rs = (r < args.m) ? r : (args.m - 1);
            x_ptrs[r] = args.x + static_cast<size_t>(rs) * static_cast<size_t>(args.k) + static_cast<size_t>(g_begin) * 128u;
          }

          esimd::simd<float, kAcc> acc(0.0f);
          const esimd::simd<float, 16> f8(8.0f);
          for (int g = g_begin; g < g_end; ++g, gp += 256u, scp += 16u) {
            const esimd::simd<float, 16> sc = esimd::block_load<bf16, 16>(scp);
            esimd::simd<float, kAcc> gacc(0.0f);
#pragma unroll
            for (int qb = 0; qb < 4; ++qb) {
              esimd::simd<uint32_t, 64> w64;
              if constexpr (CacheMode == 3) w64 = esimd::block_load<uint32_t, 64>(gp + static_cast<size_t>(qb) * 64u, kDflyStreamStCa);
              else if constexpr (CacheMode == 2) w64 = esimd::block_load<uint32_t, 64>(gp + static_cast<size_t>(qb) * 64u, kDflyStreamStUc);
              else if constexpr (CacheMode == 1) w64 = esimd::block_load<uint32_t, 64>(gp + static_cast<size_t>(qb) * 64u, kDflyPastL2);
              else w64 = esimd::block_load<uint32_t, 64>(gp + static_cast<size_t>(qb) * 64u);

              esimd::simd<bf16, kM * 16> A0, A1;
#pragma unroll
              for (int r = 0; r < kM; ++r) {
                esimd::simd<float, 32> xf = esimd::block_load<float, 32>(x_ptrs[r]);
                A0.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(0).read());
                A1.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(16).read());
                x_ptrs[r] += 32;
              }

#pragma unroll
              for (int sub = 0; sub < 2; ++sub) {
                const esimd::simd<uint32_t, 16> w_lo = w64.select<16, 1>(sub * 32 + 0).read();
                const esimd::simd<uint32_t, 16> w_hi = w64.select<16, 1>(sub * 32 + 16).read();
                esimd::simd<uint32_t, 128> Bu32;
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                  esimd::simd<float, 16> fe = esimd::convert<float>((w_lo >> (8 * qi)) & 0xFu) - f8;
                  esimd::simd<float, 16> fo = esimd::convert<float>((w_lo >> (8 * qi + 4)) & 0xFu) - f8;
                  Bu32.select<16, 1>(qi * 16) = (fe.bit_cast_view<uint32_t>() >> 16) | (fo.bit_cast_view<uint32_t>() & 0xFFFF0000u);
                }
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                  esimd::simd<float, 16> fe = esimd::convert<float>((w_hi >> (8 * qi)) & 0xFu) - f8;
                  esimd::simd<float, 16> fo = esimd::convert<float>((w_hi >> (8 * qi + 4)) & 0xFu) - f8;
                  Bu32.select<16, 1>((4 + qi) * 16) = (fe.bit_cast_view<uint32_t>() >> 16) | (fo.bit_cast_view<uint32_t>() & 0xFFFF0000u);
                }
                const esimd::simd<bf16, 256> B = Bu32.bit_cast_view<bf16>().read();
                gacc = xmx::dpas<8, kM, float, float, bf16, bf16>(gacc, B, (sub == 0) ? A0 : A1);
              }
            }
#pragma unroll
            for (int r = 0; r < kM; ++r) acc.template select<16, 1>(r * 16) += gacc.template select<16, 1>(r * 16) * sc;
          }
          if constexpr (KS == 1) {
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              if (r < args.m) {
                float *yp = args.y + static_cast<size_t>(r) * static_cast<size_t>(args.n) + static_cast<size_t>(tile) * 16u;
                esimd::simd<float, 16> outv = acc.template select<16, 1>(r * 16);
                if constexpr (AddToOut) outv += esimd::block_load<float, 16>(yp);
                esimd::block_store<float, 16>(yp, outv);
              }
            }
          } else {
            esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(part * kAcc * sizeof(float)), acc);
            esimd::barrier();
            for (int r = part; r < args.m; r += KS) {
              esimd::simd<float, 16> sum(0.0f);
#pragma unroll
              for (int p = 0; p < KS; ++p) {
                sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>((p * kAcc + r * 16) * sizeof(float)));
              }
              float *yp = args.y + static_cast<size_t>(r) * static_cast<size_t>(args.n) + static_cast<size_t>(tile) * 16u;
              if constexpr (AddToOut) sum += esimd::block_load<float, 16>(yp);
              esimd::block_store<float, 16>(yp, sum);
            }
          }
        });
  });
}

// Fused MLP gate_proj + up_proj + SiLU*mul in ONE XMX DPAS kernel (-10 launches across 5L, halves d_hn reads, zero d_mu DRAM!)
template <int kM, int KS, int CacheMode>
void launch_dfly_int4_gate_up_silu_ks(sycl::queue &q, const DflyGemmInt4GateUpArgs &args, int n_tiles) {
  constexpr int kAcc = kM * 16;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DflyGemmInt4GateUpSiluK<kM, KS, CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(n_tiles) * KS, KS),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<2 * KS * kAcc * sizeof(float)>();
          const int tile = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int g_begin = (part * args.n_grp) / KS;
          const int g_end = ((part + 1) * args.n_grp) / KS;

          const size_t blk0 = static_cast<size_t>(tile) * static_cast<size_t>(args.n_grp) + static_cast<size_t>(g_begin);
          const uint32_t *gp = args.wg_pk + blk0 * 256u;
          const bf16 *gscp = args.wg_sc + blk0 * 16u;
          const uint32_t *up = args.wu_pk + blk0 * 256u;
          const bf16 *uscp = args.wu_sc + blk0 * 16u;
          const float *x_ptrs[kM];
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            const int rs = (r < args.m) ? r : (args.m - 1);
            x_ptrs[r] = args.x + static_cast<size_t>(rs) * static_cast<size_t>(args.k) + static_cast<size_t>(g_begin) * 128u;
          }

          esimd::simd<float, kAcc> acc_g(0.0f);
          esimd::simd<float, kAcc> acc_u(0.0f);
          const esimd::simd<float, 16> f8(8.0f);

          auto dpas_w64 = [&](esimd::simd<uint32_t, 64> &w64,
                              const esimd::simd<bf16, kM * 16> &A0,
                              const esimd::simd<bf16, kM * 16> &A1,
                              esimd::simd<float, kAcc> &dst) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
              const esimd::simd<uint32_t, 16> w_lo = w64.select<16, 1>(sub * 32 + 0).read();
              const esimd::simd<uint32_t, 16> w_hi = w64.select<16, 1>(sub * 32 + 16).read();
              esimd::simd<uint32_t, 128> Bu32;
#pragma unroll
              for (int qi = 0; qi < 4; ++qi) {
                esimd::simd<float, 16> fe = esimd::convert<float>((w_lo >> (8 * qi)) & 0xFu) - f8;
                esimd::simd<float, 16> fo = esimd::convert<float>((w_lo >> (8 * qi + 4)) & 0xFu) - f8;
                Bu32.select<16, 1>(qi * 16) = (fe.bit_cast_view<uint32_t>() >> 16) | (fo.bit_cast_view<uint32_t>() & 0xFFFF0000u);
              }
#pragma unroll
              for (int qi = 0; qi < 4; ++qi) {
                esimd::simd<float, 16> fe = esimd::convert<float>((w_hi >> (8 * qi)) & 0xFu) - f8;
                esimd::simd<float, 16> fo = esimd::convert<float>((w_hi >> (8 * qi + 4)) & 0xFu) - f8;
                Bu32.select<16, 1>((4 + qi) * 16) = (fe.bit_cast_view<uint32_t>() >> 16) | (fo.bit_cast_view<uint32_t>() & 0xFFFF0000u);
              }
              const esimd::simd<bf16, 256> B = Bu32.bit_cast_view<bf16>().read();
              dst = xmx::dpas<8, kM, float, float, bf16, bf16>(dst, B, (sub == 0) ? A0 : A1);
            }
          };

          for (int g = g_begin; g < g_end; ++g, gp += 256u, gscp += 16u, up += 256u, uscp += 16u) {
            const esimd::simd<float, 16> sc_g = esimd::block_load<bf16, 16>(gscp);
            const esimd::simd<float, 16> sc_u = esimd::block_load<bf16, 16>(uscp);
            esimd::simd<float, kAcc> gacc_g(0.0f);
            esimd::simd<float, kAcc> gacc_u(0.0f);
#pragma unroll
            for (int qb = 0; qb < 4; ++qb) {
              esimd::simd<bf16, kM * 16> A0, A1;
#pragma unroll
              for (int r = 0; r < kM; ++r) {
                esimd::simd<float, 32> xf = esimd::block_load<float, 32>(x_ptrs[r]);
                A0.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(0).read());
                A1.template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(xf.select<16, 1>(16).read());
                x_ptrs[r] += 32;
              }
              esimd::simd<uint32_t, 64> wg64;
              if constexpr (CacheMode == 3) wg64 = esimd::block_load<uint32_t, 64>(gp + static_cast<size_t>(qb) * 64u, kDflyStreamStCa);
              else if constexpr (CacheMode == 2) wg64 = esimd::block_load<uint32_t, 64>(gp + static_cast<size_t>(qb) * 64u, kDflyStreamStUc);
              else if constexpr (CacheMode == 1) wg64 = esimd::block_load<uint32_t, 64>(gp + static_cast<size_t>(qb) * 64u, kDflyPastL2);
              else wg64 = esimd::block_load<uint32_t, 64>(gp + static_cast<size_t>(qb) * 64u);
              dpas_w64(wg64, A0, A1, gacc_g);

              esimd::simd<uint32_t, 64> wu64;
              if constexpr (CacheMode == 3) wu64 = esimd::block_load<uint32_t, 64>(up + static_cast<size_t>(qb) * 64u, kDflyStreamStCa);
              else if constexpr (CacheMode == 2) wu64 = esimd::block_load<uint32_t, 64>(up + static_cast<size_t>(qb) * 64u, kDflyStreamStUc);
              else if constexpr (CacheMode == 1) wu64 = esimd::block_load<uint32_t, 64>(up + static_cast<size_t>(qb) * 64u, kDflyPastL2);
              else wu64 = esimd::block_load<uint32_t, 64>(up + static_cast<size_t>(qb) * 64u);
              dpas_w64(wu64, A0, A1, gacc_u);
            }
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              acc_g.template select<16, 1>(r * 16) += gacc_g.template select<16, 1>(r * 16) * sc_g;
              acc_u.template select<16, 1>(r * 16) += gacc_u.template select<16, 1>(r * 16) * sc_u;
            }
          }

          if constexpr (KS == 1) {
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              if (r < args.m) {
                const esimd::simd<float, 16> gv = acc_g.template select<16, 1>(r * 16);
                const esimd::simd<float, 16> uv = acc_u.template select<16, 1>(r * 16);
                const esimd::simd<float, 16> outv = (gv / (1.0f + esimd::exp(-gv))) * uv;
                esimd::block_store<float, 16>(args.y + static_cast<size_t>(r) * static_cast<size_t>(args.n) + static_cast<size_t>(tile) * 16u, outv);
              }
            }
          } else {
            constexpr uint32_t kHalfBytes = static_cast<uint32_t>(KS * kAcc * sizeof(float));
            esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(part * kAcc * sizeof(float)), acc_g);
            esimd::slm_block_store<float, kAcc>(kHalfBytes + static_cast<uint32_t>(part * kAcc * sizeof(float)), acc_u);
            esimd::barrier();
            for (int r = part; r < args.m; r += KS) {
              esimd::simd<float, 16> gv(0.0f), uv(0.0f);
#pragma unroll
              for (int p = 0; p < KS; ++p) {
                gv += esimd::slm_block_load<float, 16>(static_cast<uint32_t>((p * kAcc + r * 16) * sizeof(float)));
                uv += esimd::slm_block_load<float, 16>(kHalfBytes + static_cast<uint32_t>((p * kAcc + r * 16) * sizeof(float)));
              }
              const esimd::simd<float, 16> outv = (gv / (1.0f + esimd::exp(-gv))) * uv;
              esimd::block_store<float, 16>(args.y + static_cast<size_t>(r) * static_cast<size_t>(args.n) + static_cast<size_t>(tile) * 16u, outv);
            }
          }
        });
  });
}

template <int kM, int CacheMode, bool AddToOut>
void dispatch_dfly_int4_soa16_ks(sycl::queue &q, const DflyGemmInt4Args &args, int n_tiles) {
  if (n_tiles <= 256 && args.n_grp >= 16) launch_dfly_int4_soa16_ks<kM, 8, CacheMode, AddToOut>(q, args, n_tiles);
  else if (n_tiles <= 640 && args.n_grp >= 8) launch_dfly_int4_soa16_ks<kM, 4, CacheMode, AddToOut>(q, args, n_tiles);
  else launch_dfly_int4_soa16_ks<kM, 1, CacheMode, AddToOut>(q, args, n_tiles);
}

template <bool AddToOut>
void gpu_gemm_int4_soa16_xmx_impl(sycl::queue &q, int m, int n, int k,
                                  const float *x, const uint32_t *w_pk, const bf16 *w_sc,
                                  float *y, bool stream_l2) {
  if ((n & 15) != 0 || (k & 127) != 0) dfail("int4_soa16 requires n%16==0 && k%128==0");
  if (m > 8) dfail("int4_soa16 requires m<=8");
  const int n_tiles = n / 16;
  const int n_grp = k / 128;
  if (n_tiles <= 0 || n_grp <= 0 || m <= 0) return;
  if (stream_l2 && q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu)) stream_l2 = false;
  const int cm = dfly_cache_mode(stream_l2);
  const DflyGemmInt4Args args{x, w_pk, w_sc, y, m, n, k, n_grp};
  if (m <= 1) {
    if (cm == 2) dispatch_dfly_int4_soa16_ks<1, 2, AddToOut>(q, args, n_tiles);
    else if (cm == 1) dispatch_dfly_int4_soa16_ks<1, 1, AddToOut>(q, args, n_tiles);
    else dispatch_dfly_int4_soa16_ks<1, 0, AddToOut>(q, args, n_tiles);
  } else if (m <= 4) {
    if (cm == 2) dispatch_dfly_int4_soa16_ks<4, 2, AddToOut>(q, args, n_tiles);
    else if (cm == 1) dispatch_dfly_int4_soa16_ks<4, 1, AddToOut>(q, args, n_tiles);
    else dispatch_dfly_int4_soa16_ks<4, 0, AddToOut>(q, args, n_tiles);
  } else {
    if (cm == 2) dispatch_dfly_int4_soa16_ks<8, 2, AddToOut>(q, args, n_tiles);
    else if (cm == 1) dispatch_dfly_int4_soa16_ks<8, 1, AddToOut>(q, args, n_tiles);
    else dispatch_dfly_int4_soa16_ks<8, 0, AddToOut>(q, args, n_tiles);
  }
}

void gpu_gemm_int4_soa16_xmx(sycl::queue &q, int m, int n, int k,
                             const float *x, const uint32_t *w_pk, const bf16 *w_sc,
                             float *y, bool stream_l2 = true, bool add_to_out = false) {
  if (add_to_out) gpu_gemm_int4_soa16_xmx_impl<true>(q, m, n, k, x, w_pk, w_sc, y, stream_l2);
  else gpu_gemm_int4_soa16_xmx_impl<false>(q, m, n, k, x, w_pk, w_sc, y, stream_l2);
}

void gpu_gemm_int4_soa16_gate_up_silu_xmx(sycl::queue &q, int m, int n, int k,
                                          const float *x,
                                          const uint32_t *wg_pk, const bf16 *wg_sc,
                                          const uint32_t *wu_pk, const bf16 *wu_sc,
                                          float *y, bool stream_l2 = true) {
  if ((n & 15) != 0 || (k & 127) != 0) dfail("int4_soa16 requires n%16==0 && k%128==0");
  if (m > 8) dfail("int4_soa16 requires m<=8");
  const int n_tiles = n / 16;
  const int n_grp = k / 128;
  if (n_tiles <= 0 || n_grp <= 0 || m <= 0) return;
  if (stream_l2 && q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu)) stream_l2 = false;
  const int cm = dfly_cache_mode(stream_l2);
  const DflyGemmInt4GateUpArgs args{x, wg_pk, wg_sc, wu_pk, wu_sc, y, m, n, k, n_grp};
  auto disp = [&](auto km_tag, auto cm_tag) {
    constexpr int kM = decltype(km_tag)::value;
    constexpr int CM = decltype(cm_tag)::value;
    if (n_tiles <= 256 && n_grp >= 16) launch_dfly_int4_gate_up_silu_ks<kM, 8, CM>(q, args, n_tiles);
    else if (n_tiles <= 640 && n_grp >= 8) launch_dfly_int4_gate_up_silu_ks<kM, 4, CM>(q, args, n_tiles);
    else launch_dfly_int4_gate_up_silu_ks<kM, 1, CM>(q, args, n_tiles);
  };
  auto disp_cm = [&](auto km_tag) {
    if (cm == 2) disp(km_tag, std::integral_constant<int, 2>{});
    else if (cm == 1) disp(km_tag, std::integral_constant<int, 1>{});
    else disp(km_tag, std::integral_constant<int, 0>{});
  };
  if (m <= 1) disp_cm(std::integral_constant<int, 1>{});
  else if (m <= 4) disp_cm(std::integral_constant<int, 4>{});
  else disp_cm(std::integral_constant<int, 8>{});
}

// Fused Logit Correction Out-Proj (INT4-g128 [V, 128]) + Base Logits Add + Coupled Gumbel-Max Argmax!
struct alignas(32) LcStepNoise {
  uint64_t key = 0;
  uint64_t pos = 0;
  float inv_t = 0.0f;
  uint32_t _pad[3] = {0, 0, 0};
};

struct alignas(64) LcStepOut {
  int32_t tok[4] = {0, 0, 0, 0};
  float val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float clog = 0.0f;
  float _pad[7] = {0, 0, 0, 0, 0, 0, 0};
};

struct DflyLcOutGumbelArgs {
  const float *z_128;
  const uint32_t *packed;
  const bf16 *sc;
  const float *base_row;
  const LcStepNoise *d_noise;
  float *d_pv;
  int32_t *d_pi;
  int vocab;
  float slot_scale;
};
static_assert(sizeof(DflyLcOutGumbelArgs) <= 64, "compact ESIMD LC out Gumbel payload");

struct DflyLcOutTopk256Args {
  const float *z_128;
  const uint32_t *packed;
  const bf16 *sc;
  const float *base_row;
  float *d_cand_logits_256;
  int32_t *d_cand_ids_256;
  int vocab;
  float slot_scale;
};
static_assert(sizeof(DflyLcOutTopk256Args) <= 64, "compact ESIMD LC out topk256 payload");

SYCL_ESIMD_FUNCTION inline void dfly_insert4(float (&v)[4], int32_t (&id)[4], float cand_v, int32_t cand_i) {
  if (cand_i < 0) return;
  if (id[3] >= 0 && (cand_v < v[3] || (cand_v == v[3] && cand_i >= id[3]))) return;
  int pos_ins = 3;
  while (pos_ins > 0 && (id[pos_ins - 1] < 0 || cand_v > v[pos_ins - 1] || (cand_v == v[pos_ins - 1] && cand_i < id[pos_ins - 1]))) {
    v[pos_ins] = v[pos_ins - 1];
    id[pos_ins] = id[pos_ins - 1];
    --pos_ins;
  }
  v[pos_ins] = cand_v;
  id[pos_ins] = cand_i;
}

SYCL_ESIMD_FUNCTION inline void dfly_preload_z_transposed(const float *z_128, esimd::simd<float, 16> (&z_t)[8]) {
  esimd::simd<float, 64> z_lo = esimd::block_load<float, 64>(z_128);
  esimd::simd<float, 64> z_hi = esimd::block_load<float, 64>(z_128 + 64);
#pragma unroll
  for (int bi = 0; bi < 8; ++bi) {
    z_t[bi].select<8, 1>(0) = z_lo.select<8, 8>(bi).read();
    z_t[bi].select<8, 1>(8) = z_hi.select<8, 8>(bi).read();
  }
}

template <int CacheMode>
SYCL_ESIMD_FUNCTION inline float dfly_lc_out_row_dot(const uint32_t *row_pk, const esimd::simd<float, 16> (&z_t)[8]) {
  esimd::simd<uint32_t, 16> w16;
  if constexpr (CacheMode == 3) w16 = esimd::block_load<uint32_t, 16>(row_pk, kDflyStreamStCa);
  else if constexpr (CacheMode == 2) w16 = esimd::block_load<uint32_t, 16>(row_pk, kDflyStreamStUc);
  else if constexpr (CacheMode == 1) w16 = esimd::block_load<uint32_t, 16>(row_pk, kDflyPastL2);
  else w16 = esimd::block_load<uint32_t, 16>(row_pk);
  esimd::simd<float, 16> psum(0.0f);
#pragma unroll
  for (int bi = 0; bi < 8; ++bi) {
    const esimd::simd<int32_t, 16> qv = esimd::simd<int32_t, 16>((w16 >> (4 * bi)) & 0xFu) - 8;
    psum += z_t[bi] * esimd::simd<float, 16>(qv);
  }
  return dfly_hsum16(psum);
}

// ESIMD 64B .st.ca LC Out + Coupled Gumbel-Max Argmax (0 sub-group reductions, 100% L2 hit on lc_out across steps k=1..4, parallel 1-WG Stage 2!)
template <int CacheMode>
void launch_dfly_lc_out_gumbel_esimd(sycl::queue &q, const DflyLcOutGumbelArgs &args) {
  constexpr int kBlocks = 64;
  constexpr int kWg = 64;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DflyLcOutGumbelEsimdStage1K<CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(kBlocks) * kWg, kWg),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<2048>();
          const int bid = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          const uint64_t key = args.d_noise->key;
          const uint64_t pos = args.d_noise->pos;
          const float inv_t = args.d_noise->inv_t;
          const bool coupled = (inv_t > 0.0f);

          esimd::simd<float, 16> z_t[8];
          dfly_preload_z_transposed(args.z_128, z_t);

          float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
          int32_t bi_tok[4] = {-1, -1, -1, -1};
          const int total_t = kBlocks * kWg;
          for (int r = bid * kWg + tid; r < args.vocab; r += total_t) {
            const float sum = dfly_lc_out_row_dot<CacheMode>(args.packed + static_cast<size_t>(r) * 16u, z_t);
            const float logit = args.base_row[r] + (args.slot_scale * static_cast<float>(args.sc[r])) * sum;
            const float val = coupled ? (logit * inv_t + gpu_gumbel(key, pos, r)) : logit;
            if (bi_tok[3] < 0 || val > bv[3] || (val == bv[3] && r < bi_tok[3])) {
              dfly_insert4(bv, bi_tok, val, r);
            }
          }

          esimd::simd<float, 4> sv(bv);
          esimd::simd<int32_t, 4> si(bi_tok);
          esimd::slm_block_store<float, 4>(static_cast<uint32_t>(tid * 16), sv);
          esimd::slm_block_store<int32_t, 4>(static_cast<uint32_t>(1024 + tid * 16), si);
          esimd::barrier();

          if (tid < 8) {
            float gv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            int32_t gi[4] = {-1, -1, -1, -1};
            for (int k = 0; k < 8; ++k) {
              const int src = tid * 8 + k;
              const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(src * 16));
              const esimd::simd<int32_t, 4> pi = esimd::slm_block_load<int32_t, 4>(static_cast<uint32_t>(1024 + src * 16));
              for (int c = 0; c < 4; ++c) dfly_insert4(gv, gi, pv[c], pi[c]);
            }
            esimd::simd<float, 4> outv(gv);
            esimd::simd<int32_t, 4> outi(gi);
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(tid * 16), outv);
            esimd::slm_block_store<int32_t, 4>(static_cast<uint32_t>(1024 + tid * 16), outi);
          }
          esimd::barrier();
          if (tid == 0) {
            float gv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            int32_t gi[4] = {-1, -1, -1, -1};
            for (int k = 0; k < 8; ++k) {
              const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(k * 16));
              const esimd::simd<int32_t, 4> pi = esimd::slm_block_load<int32_t, 4>(static_cast<uint32_t>(1024 + k * 16));
              for (int c = 0; c < 4; ++c) dfly_insert4(gv, gi, pv[c], pi[c]);
            }
            esimd::simd<float, 4> outv(gv);
            esimd::simd<int32_t, 4> outi(gi);
            esimd::block_store<float, 4>(args.d_pv + bid * 4, outv);
            esimd::block_store<int32_t, 4>(args.d_pi + bid * 4, outi);
          }
        });
  });

}

struct DflyLcOutStage2ConfArgs {
  const float *d_pv;
  const int32_t *d_pi;
  int32_t *d_out;
  float *d_out_v;
  const float *d_conf_w;
  const float *d_hf;
  const float *d_lc_z;
  float *d_conf_out;
  int H;
  int lc_rank;
  float conf_b;
};
static_assert(sizeof(DflyLcOutStage2ConfArgs) <= 96, "compact Stage2+conf ESIMD payload");

void gpu_lc_out_add_gumbel_argmax(sycl::queue &q, int vocab, const float *z_128, const int32_t *packed,
                                  const bf16 *sc, const float *base_row, float slot_scale,
                                  const LcStepNoise *d_noise,
                                  float *d_pv, int32_t *d_pi, int32_t *d_out, float *d_out_v,
                                  int H = 0, int lc_rank = 0, float conf_b = 0.0f,
                                  const float *d_conf_w = nullptr, const float *d_hf = nullptr,
                                  float *d_conf_out = nullptr) {
  const bool stream = !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
  const int cm = dfly_cache_mode(stream, /*keep_l2=*/true);
  const DflyLcOutGumbelArgs args{z_128, reinterpret_cast<const uint32_t *>(packed), sc, base_row, d_noise, d_pv, d_pi, vocab, slot_scale};
  if (cm == 3) launch_dfly_lc_out_gumbel_esimd<3>(q, args);
  else if (cm == 2) launch_dfly_lc_out_gumbel_esimd<2>(q, args);
  else if (cm == 1) launch_dfly_lc_out_gumbel_esimd<1>(q, args);
  else launch_dfly_lc_out_gumbel_esimd<0>(q, args);

  const DflyLcOutStage2ConfArgs s2{d_pv, d_pi, d_out, d_out_v, d_conf_w, d_hf, z_128, d_conf_out, H, lc_rank, conf_b};
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DflyLcOutGumbelEsimdStage2K>(
        sycl::nd_range<1>(16u, 16u),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          // SLM: [0..255] 64 floats top4 val, [256..511] 64 int32 top4 id, [512..575] 16 floats partial conf dot
          esimd::slm_init<576>();
          const int tid = static_cast<int>(it.get_local_id(0));
          float lv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
          int32_t li[4] = {-1, -1, -1, -1};
          const int base = tid * 16;
          const esimd::simd<float, 16> pv = esimd::block_load<float, 16>(s2.d_pv + base);
          const esimd::simd<int32_t, 16> pi = esimd::block_load<int32_t, 16>(s2.d_pi + base);
          for (int c = 0; c < 16; ++c) dfly_insert4(lv, li, pv[c], pi[c]);
          esimd::simd<float, 4> sv(lv);
          esimd::simd<int32_t, 4> si(li);
          esimd::slm_block_store<float, 4>(static_cast<uint32_t>(tid * 16), sv);
          esimd::slm_block_store<int32_t, 4>(static_cast<uint32_t>(256 + tid * 16), si);

          if (s2.d_conf_out != nullptr) {
            float cdot = 0.0f;
            if ((s2.H & 15) == 0 && (s2.lc_rank & 15) == 0) {
              const int n16 = s2.H >> 4;
              const int i0 = (tid * n16) / 16;
              const int i1 = ((tid + 1) * n16) / 16;
              esimd::simd<float, 16> acc(0.0f);
              for (int i = i0; i < i1; ++i) {
                const int off = i * 16;
                acc += esimd::block_load<float, 16>(s2.d_conf_w + off) * esimd::block_load<float, 16>(s2.d_hf + off);
              }
              const int r16 = s2.lc_rank >> 4;
              if (tid < r16) {
                const int roff = tid * 16;
                acc += esimd::block_load<float, 16>(s2.d_conf_w + s2.H + roff) * esimd::block_load<float, 16>(s2.d_lc_z + roff);
              }
              cdot = dfly_hsum16(acc);
            } else {
              for (int i = tid; i < s2.H; i += 16) cdot += s2.d_conf_w[i] * s2.d_hf[i];
              for (int i = tid; i < s2.lc_rank; i += 16) cdot += s2.d_conf_w[s2.H + i] * s2.d_lc_z[i];
            }
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(512 + tid * 4)),
                                         esimd::simd<float, 1>(cdot));
          }

          esimd::barrier();
          if (tid == 0) {
            float gv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            int32_t gi[4] = {-1, -1, -1, -1};
            for (int k = 0; k < 16; ++k) {
              const esimd::simd<float, 4> qv = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(k * 16));
              const esimd::simd<int32_t, 4> qi = esimd::slm_block_load<int32_t, 4>(static_cast<uint32_t>(256 + k * 16));
              for (int c = 0; c < 4; ++c) dfly_insert4(gv, gi, qv[c], qi[c]);
            }
            esimd::simd<float, 4> outv(gv);
            esimd::simd<int32_t, 4> outi(gi);
            esimd::block_store<int32_t, 4>(s2.d_out, outi);
            esimd::block_store<float, 4>(s2.d_out_v, outv);
            if (s2.d_conf_out != nullptr) {
              const esimd::simd<float, 16> cv = esimd::slm_block_load<float, 16>(512u);
              s2.d_conf_out[0] = s2.conf_b + dfly_hsum16(cv);
            }
          }
        });
  });
}

// ESIMD 64B .st.ca V4-V2 helper: emits 64x4 = 256 raw (un-Gumbelled) strided top candidates!
template <int CacheMode>
void launch_dfly_lc_out_topk256_esimd(sycl::queue &q, const DflyLcOutTopk256Args &args) {
  constexpr int kBlocks = 64;
  constexpr int kWg = 64;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DflyLcOutTopk256EsimdK<CacheMode>>(
        sycl::nd_range<1>(static_cast<size_t>(kBlocks) * kWg, kWg),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<2048>();
          const int bid = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));

          esimd::simd<float, 16> z_t[8];
          dfly_preload_z_transposed(args.z_128, z_t);

          float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
          int32_t bi_tok[4] = {-1, -1, -1, -1};
          const int total_t = kBlocks * kWg;
          for (int r = bid * kWg + tid; r < args.vocab; r += total_t) {
            const float sum = dfly_lc_out_row_dot<CacheMode>(args.packed + static_cast<size_t>(r) * 16u, z_t);
            const float logit = args.base_row[r] + (args.slot_scale * static_cast<float>(args.sc[r])) * sum;
            if (bi_tok[3] < 0 || logit > bv[3] || (logit == bv[3] && r < bi_tok[3])) {
              dfly_insert4(bv, bi_tok, logit, r);
            }
          }

          esimd::simd<float, 4> sv(bv);
          esimd::simd<int32_t, 4> si(bi_tok);
          esimd::slm_block_store<float, 4>(static_cast<uint32_t>(tid * 16), sv);
          esimd::slm_block_store<int32_t, 4>(static_cast<uint32_t>(1024 + tid * 16), si);
          esimd::barrier();

          if (tid < 8) {
            float gv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            int32_t gi[4] = {-1, -1, -1, -1};
            for (int k = 0; k < 8; ++k) {
              const int src = tid * 8 + k;
              const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(src * 16));
              const esimd::simd<int32_t, 4> pi = esimd::slm_block_load<int32_t, 4>(static_cast<uint32_t>(1024 + src * 16));
              for (int c = 0; c < 4; ++c) dfly_insert4(gv, gi, pv[c], pi[c]);
            }
            esimd::simd<float, 4> outv(gv);
            esimd::simd<int32_t, 4> outi(gi);
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(tid * 16), outv);
            esimd::slm_block_store<int32_t, 4>(static_cast<uint32_t>(1024 + tid * 16), outi);
          }
          esimd::barrier();
          if (tid == 0) {
            float gv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            int32_t gi[4] = {-1, -1, -1, -1};
            for (int k = 0; k < 8; ++k) {
              const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(k * 16));
              const esimd::simd<int32_t, 4> pi = esimd::slm_block_load<int32_t, 4>(static_cast<uint32_t>(1024 + k * 16));
              for (int c = 0; c < 4; ++c) dfly_insert4(gv, gi, pv[c], pi[c]);
            }
            esimd::simd<float, 4> outv(gv);
            esimd::simd<int32_t, 4> outi(gi);
            esimd::block_store<float, 4>(args.d_cand_logits_256 + bid * 4, outv);
            esimd::block_store<int32_t, 4>(args.d_cand_ids_256 + bid * 4, outi);
          }
        });
  });
}

void gpu_lc_out_add_topk256_raw(sycl::queue &q, int vocab, const float *z_128, const int32_t *packed,
                                const bf16 *sc, const float *base_row, float slot_scale,
                                float *d_cand_logits_256, int32_t *d_cand_ids_256) {
  const bool stream = !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
  const int cm = dfly_cache_mode(stream, /*keep_l2=*/true);
  const DflyLcOutTopk256Args args{z_128, reinterpret_cast<const uint32_t *>(packed), sc, base_row, d_cand_logits_256, d_cand_ids_256, vocab, slot_scale};
  if (cm == 3) launch_dfly_lc_out_topk256_esimd<3>(q, args);
  else if (cm == 2) launch_dfly_lc_out_topk256_esimd<2>(q, args);
  else if (cm == 1) launch_dfly_lc_out_topk256_esimd<1>(q, args);
  else launch_dfly_lc_out_topk256_esimd<0>(q, args);
}

// ---- Weight Structs -------------------------------------------------------------------------------------------------

struct Fp8Linear {
  int n = 0, k = 0;
  uint8_t *d_q = nullptr;
  bf16 *d_sc = nullptr;
  int8_t *d_vnni_w = nullptr;
  bf16 *d_vnni_sc = nullptr;
  uint32_t *d_i4_pk = nullptr;
  bf16 *d_i4_sc = nullptr;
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
  int8_t *d_vnni_w = nullptr;
  bf16 *d_vnni_sc = nullptr;
  uint32_t *d_i4_pk = nullptr;
  bf16 *d_i4_sc = nullptr;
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
  bf16 *d_wkc_t = nullptr;  // fallback pre-transposed [H, kv_lora, qk_nope] BF16 for non-aligned synthetic tests
  bf16 *d_wvc = nullptr;    // fallback compact W_vc [H, v_dim, kv_lora] BF16
  int8_t *d_wkc_q8_w = nullptr;   // Q8_G32 VNNI-2 W_kc_t [H*kv_lora, qk_nope] (-14.1 MiB VRAM + XMX DPAS!)
  bf16 *d_wkc_q8_sc = nullptr;
  int8_t *d_wvc_q8_w = nullptr;   // Q8_G32 VNNI-2 W_vc   [H*v_dim, kv_lora]   (-18.7 MiB VRAM + XMX DPAS!)
  bf16 *d_wvc_q8_sc = nullptr;
  Fp8Linear q_b_proj, linear_gate, o_proj;
  Fp8Linear mlp_gate, mlp_up, mlp_down;
};

inline uint16_t dfly_f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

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
  std::unique_ptr<Hy41CausalTailV4> v4_tail;
  int threads = 16;
  std::mutex mu;

  // MTP fuse012 (GPU-resident when !cpu_mode -> 0 CPU thread spawns/step!)
  std::vector<float> mtp_enorm, mtp_hnorm, mtp_gate, mtp_gate1, mtp_gate2;
  float *d_mtp_enorm = nullptr, *d_mtp_hnorm = nullptr;
  float *d_mtp_gate = nullptr, *d_mtp_gate1 = nullptr, *d_mtp_gate2 = nullptr;
  Bf16Linear mtp_eh_proj;

  // 5 Decoder layers
  std::vector<DflyLayerWeights> layers;

  // Final norm + private FP8/Q8-XMX lm_head
  float *d_final_norm = nullptr;
  std::vector<float> h_final_norm;
  Fp8Linear lm_head;

  // Logit correction (INT4-g128) + Confidence head (GPU-resident when !cpu_mode -> 0 host RMSNorm!)
  std::vector<float> lc_hnorm, lc_enorm, lc_slot_scale;
  float *d_lc_hnorm = nullptr, *d_lc_enorm = nullptr;
  Int4Linear lc_gate, lc_up, lc_down, lc_out;
  std::vector<float> conf_w;
  float *d_conf_w = nullptr;
  float conf_b = 0.0f;

  // Resident Card-0 BF16 KV Ring [ring_slots, 5, ring_cap, 576] + graph metadata + persistent SYCL graphs
  int ring_slots = 0;
  int ring_cap = 0;
  bf16 *d_ring_all = nullptr;
  float *d_ring_part = nullptr;  // [block_size * num_heads * kRingSplits, kRingPart]
  int32_t *d_meta = nullptr;           // [4]: {block_pos0, ctx_len, slot, 0}
  bf16 *d_anchor_emb = nullptr;        // [H]
  bf16 *d_mask_emb = nullptr;          // [H]
  bool mask_emb_uploaded = false;
  bool use_int4_weights = false;
  struct SlotNoise {
    uint64_t key = 0;
    uint64_t pos = 0;
    float inv_t = 0.0f;
    bool coupled = false;
  };
  std::vector<SlotNoise> slot_noise;
  bf16 *d_h_tgt_scratch = nullptr;     // [H]
  float *d_mtp_cat = nullptr;          // [2 * H]
  float *d_mtp_f = nullptr;            // [H]
  bf16 *d_prev_emb = nullptr;          // [H]
  float *d_conf_out = nullptr;         // [1]
  std::map<int, ExecGraph> resident_graphs;       // keyed by lm_rows (1..7)
  std::map<int, ExecGraph> lc_step_graphs;        // keyed by k (0..6) -> fallback when d_embed_bf16 == nullptr
  std::map<int, ExecGraph> resident_full_graphs;  // keyed by n_steps (1..7): trunk + lm_head + ALL LC steps in ONE graph!
  const bf16 *cached_d_embed_bf16 = nullptr;
  bool resident_graph_failed = false;
  bool lc_graph_failed = false;
  bool resident_full_graph_failed = false;
  std::map<int, ExecGraph> v4_full_graphs;        // keyed by n_steps (1..7): trunk + lm_head + top256 + V4 Causal Tail!
  const bf16 *cached_v4_embed_bf16 = nullptr;
  const void *cached_v4_lm_w = nullptr;
  bool v4_graph_failed = false;
  Hy41TailGraphIn *d_v4_in = nullptr;
  Hy41TailGraphIn *h_v4_in = nullptr;
  Hy41TailGraphOut *d_v4_out = nullptr;
  Hy41TailGraphOut *h_v4_out = nullptr;
  int32_t *d_v4_cand_ids = nullptr;
  int32_t *d_v4_tile_ids = nullptr;
  float *d_v4_tile_vals = nullptr;

  Hy41TailLmHeadView make_lm_view() const {
    Hy41TailLmHeadView v{};
    v.vocab_size = cfg.vocab_size;
    if (lm_head.d_i4_pk) {
      v.kind = TailLmKind::kInt4Soa16;
      v.w = lm_head.d_i4_pk;
      v.sc = reinterpret_cast<const uint16_t *>(lm_head.d_i4_sc);
    } else if (lm_head.d_vnni_w) {
      v.kind = TailLmKind::kQ8Vnni;
      v.w = lm_head.d_vnni_w;
      v.sc = reinterpret_cast<const uint16_t *>(lm_head.d_vnni_sc);
    } else {
      v.kind = TailLmKind::kFp8Block128;
      v.w = lm_head.d_q;
      v.sc = reinterpret_cast<const uint16_t *>(lm_head.d_sc);
      v.lut = d_fp8_lut;
    }
    return v;
  }

  // Owned static GPU buffers & pinned host staging (0 pageable DMA bounces!)
  std::vector<void *> gpu_ptrs;
  std::vector<void *> host_ptrs;
  LcStepNoise *d_lc_noise = nullptr;
  LcStepOut *d_lc_out = nullptr;
  LcStepNoise *h_lc_noise = nullptr;
  LcStepOut *h_lc_out = nullptr;
  LcStepNoise *d_lc_noise_all = nullptr;  // [7] per-step coupled noise for fused single-graph LC loop
  LcStepOut *d_lc_all = nullptr;          // [7] per-step outputs for fused single-graph LC loop
  LcStepNoise *h_lc_noise_all = nullptr;  // [7] pinned
  LcStepOut *h_lc_all = nullptr;          // [7] pinned
  bf16 *h_anchor_emb = nullptr;
  bf16 *h_prev_emb = nullptr;
  int32_t *h_meta_4 = nullptr;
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
  float *d_am_out_v = nullptr;

  // Dynamic context staging on GPU
  size_t sc_ctx_cap = 0;
  size_t sc_idx_cap = 0;
  size_t dyn_bytes = 0;
  float *d_ctx_lat = nullptr;
  int32_t *d_sp_idx = nullptr;

  template <typename T>
  T *alloc_gpu(size_t count) {
    T *p = sycl::aligned_alloc_device<T>(64, count, *gpu_q);
    if (!p) dfail("sycl::aligned_alloc_device failed (" + std::to_string(count * sizeof(T)) + " bytes)");
    gpu_ptrs.push_back(p);
    stats.gpu_bytes += count * sizeof(T);
    return p;
  }

  template <typename T>
  T *alloc_host_pinned(size_t count) {
    T *p = sycl::aligned_alloc_host<T>(64, count, *gpu_q);
    if (!p) dfail("sycl::aligned_alloc_host failed (" + std::to_string(count * sizeof(T)) + " bytes)");
    host_ptrs.push_back(p);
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
      for (void *p : host_ptrs) {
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

  void pack_and_upload_q8_vnni_from_bf16(int N, int K, const uint16_t *src_bf16, int8_t *&d_w, bf16 *&d_sc) {
    const int ng = K / 32;
    const int ntiles = N / 16;
    std::vector<int8_t> q8_vnni(static_cast<size_t>(N) * static_cast<size_t>(K));
    std::vector<uint16_t> sc_vnni(static_cast<size_t>(N) * static_cast<size_t>(ng));
    cpu_parallel_for(ng, threads, [&](int g0, int g1) {
      for (int g = g0; g < g1; ++g) {
        for (int t = 0; t < ntiles; ++t) {
          const size_t blk = static_cast<size_t>(t) * static_cast<size_t>(ng) + static_cast<size_t>(g);
          uint16_t *sdst = sc_vnni.data() + blk * 16u;
          int8_t *bdst0 = q8_vnni.data() + blk * 512u;
          int8_t *bdst1 = bdst0 + 256u;
          for (int lane = 0; lane < 16; ++lane) {
            const int r = t * 16 + lane;
            const uint16_t *sg = src_bf16 + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(g) * 32u;
            float vals[32];
            float am = 0.0f;
            for (int i = 0; i < 32; ++i) {
              const float fv = bf16_bits_to_f32(sg[i]);
              vals[i] = fv;
              const float af = std::fabs(fv);
              if (af > am) am = af;
            }
            const float sv = (am > 1e-12f) ? (am / 127.0f) : 1.0f;
            const uint16_t sb = dfly_f32_to_bf16_rne(sv);
            sdst[lane] = sb;
            const float inv = (am > 1e-12f) ? (1.0f / bf16_bits_to_f32(sb)) : 0.0f;
            int8_t qv[32];
            for (int i = 0; i < 32; ++i) {
              int iv = static_cast<int>(std::lrintf(vals[i] * inv));
              if (iv > 127) iv = 127;
              if (iv < -127) iv = -127;
              qv[i] = static_cast<int8_t>(iv);
            }
            for (int kp = 0; kp < 8; ++kp) {
              bdst0[kp * 32 + lane * 2 + 0] = qv[kp * 2 + 0];
              bdst0[kp * 32 + lane * 2 + 1] = qv[kp * 2 + 1];
              bdst1[kp * 32 + lane * 2 + 0] = qv[16 + kp * 2 + 0];
              bdst1[kp * 32 + lane * 2 + 1] = qv[16 + kp * 2 + 1];
            }
          }
        }
      }
    });
    d_w = alloc_gpu<int8_t>(q8_vnni.size());
    d_sc = alloc_gpu<bf16>(sc_vnni.size());
    gpu_q->memcpy(d_w, q8_vnni.data(), q8_vnni.size());
    gpu_q->memcpy(d_sc, sc_vnni.data(), sc_vnni.size() * sizeof(uint16_t));
    gpu_q->wait();
  }

  void pack_and_upload_q8_vnni_from_fp8(int N, int K, const uint8_t *qraw, const uint16_t *sraw,
                                        int8_t *&d_w, bf16 *&d_sc) {
    const auto &lut = fp8_lut();
    const int n_kb = (K + 127) / 128;
    const int ng = K / 32;
    const int ntiles = N / 16;
    std::vector<int8_t> q8_vnni(static_cast<size_t>(N) * static_cast<size_t>(K));
    std::vector<uint16_t> sc_vnni(static_cast<size_t>(N) * static_cast<size_t>(ng));
    cpu_parallel_for(ng, threads, [&](int g0, int g1) {
      for (int g = g0; g < g1; ++g) {
        const int bg = (g * 32) / 128;
        for (int t = 0; t < ntiles; ++t) {
          const size_t blk = static_cast<size_t>(t) * static_cast<size_t>(ng) + static_cast<size_t>(g);
          uint16_t *sdst = sc_vnni.data() + blk * 16u;
          int8_t *bdst0 = q8_vnni.data() + blk * 512u;
          int8_t *bdst1 = bdst0 + 256u;
          for (int lane = 0; lane < 16; ++lane) {
            const int r = t * 16 + lane;
            const float bsc = bf16_bits_to_f32(sraw[static_cast<size_t>(r / 128) * n_kb + bg]);
            const uint8_t *qr = qraw + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(g) * 32u;
            float vals[32];
            float am = 0.0f;
            for (int i = 0; i < 32; ++i) {
              const float fv = lut[qr[i]] * bsc;
              vals[i] = fv;
              const float af = std::fabs(fv);
              if (af > am) am = af;
            }
            const float sv = (am > 1e-12f) ? (am / 127.0f) : 1.0f;
            const uint16_t sb = dfly_f32_to_bf16_rne(sv);
            sdst[lane] = sb;
            const float inv = (am > 1e-12f) ? (1.0f / bf16_bits_to_f32(sb)) : 0.0f;
            int8_t qv[32];
            for (int i = 0; i < 32; ++i) {
              int iv = static_cast<int>(std::lrintf(vals[i] * inv));
              if (iv > 127) iv = 127;
              if (iv < -127) iv = -127;
              qv[i] = static_cast<int8_t>(iv);
            }
            for (int kp = 0; kp < 8; ++kp) {
              bdst0[kp * 32 + lane * 2 + 0] = qv[kp * 2 + 0];
              bdst0[kp * 32 + lane * 2 + 1] = qv[kp * 2 + 1];
              bdst1[kp * 32 + lane * 2 + 0] = qv[16 + kp * 2 + 0];
              bdst1[kp * 32 + lane * 2 + 1] = qv[16 + kp * 2 + 1];
            }
          }
        }
      }
    });
    d_w = alloc_gpu<int8_t>(q8_vnni.size());
    d_sc = alloc_gpu<bf16>(sc_vnni.size());
    gpu_q->memcpy(d_w, q8_vnni.data(), q8_vnni.size());
    gpu_q->memcpy(d_sc, sc_vnni.data(), sc_vnni.size() * sizeof(uint16_t));
    gpu_q->wait();
  }

  void pack_and_upload_int4_soa16_from_bf16(int N, int K, const uint16_t *w_bf16,
                                            uint32_t *&d_pk, bf16 *&d_sc) {
    const int n_tiles = N / 16;
    const int n_grp = K / 128;
    std::vector<uint32_t> pk_soa(static_cast<size_t>(n_tiles) * static_cast<size_t>(n_grp) * 256u, 0u);
    std::vector<uint16_t> sc_soa(static_cast<size_t>(n_tiles) * static_cast<size_t>(n_grp) * 16u, 0u);
    cpu_parallel_for(n_tiles, threads, [&](int t0, int t1) {
      for (int tile = t0; tile < t1; ++tile) {
        for (int g = 0; g < n_grp; ++g) {
          uint32_t *gp = pk_soa.data() + (static_cast<size_t>(tile) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)) * 256u;
          uint16_t *sp = sc_soa.data() + (static_cast<size_t>(tile) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)) * 16u;
          for (int lane = 0; lane < 16; ++lane) {
            const int r = tile * 16 + lane;
            const uint16_t *src = w_bf16 + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(g) * 128u;
            float vals[128];
            float am = 0.0f;
            for (int i = 0; i < 128; ++i) {
              const float fv = bf16_bits_to_f32(src[i]);
              vals[i] = fv;
              const float af = std::fabs(fv);
              if (af > am) am = af;
            }
            const float sv = (am > 1e-12f) ? (am / 7.0f) : 1.0f;
            const uint16_t sb = dfly_f32_to_bf16_rne(sv);
            sp[lane] = sb;
            const float inv = (am > 1e-12f) ? (1.0f / bf16_bits_to_f32(sb)) : 0.0f;
            for (int u = 0; u < 16; ++u) {
              uint32_t packed = 0u;
              for (int b = 0; b < 8; ++b) {
                int iv = static_cast<int>(std::lrintf(vals[u * 8 + b] * inv));
                if (iv > 7) iv = 7;
                if (iv < -8) iv = -8;
                packed |= static_cast<uint32_t>(iv + 8) << (b * 4);
              }
              gp[u * 16 + lane] = packed;
            }
          }
        }
      }
    });
    d_pk = alloc_gpu<uint32_t>(pk_soa.size());
    d_sc = alloc_gpu<bf16>(sc_soa.size());
    gpu_q->memcpy(d_pk, pk_soa.data(), pk_soa.size() * sizeof(uint32_t));
    gpu_q->memcpy(d_sc, sc_soa.data(), sc_soa.size() * sizeof(uint16_t));
    gpu_q->wait();
  }

  void load_bf16_lin(const StFile &sf, const std::string &name, int exp_n, int exp_k,
                     Bf16Linear &dst, bool upload_gpu, bool pack_vnni = false, bool keep_host = false,
                     bool allow_int4 = false) {
    const auto &e = sf.at(name);
    if (e.shape.size() != 2 || e.shape[0] != exp_n || e.shape[1] != exp_k)
      dfail("BF16 linear shape mismatch for " + name);
    dst.n = exp_n;
    dst.k = exp_k;
    auto u16 = sf.read_bf16_u16(name);
    ++stats.bf16_tensors;
    if (upload_gpu && !stats.cpu_mode) {
      if (allow_int4 && use_int4_weights && (exp_n % 16) == 0 && (exp_k % 128) == 0) {
        pack_and_upload_int4_soa16_from_bf16(exp_n, exp_k, u16.data(), dst.d_i4_pk, dst.d_i4_sc);
      } else if (pack_vnni && (exp_n % 16) == 0 && (exp_k % 32) == 0) {
        pack_and_upload_q8_vnni_from_bf16(exp_n, exp_k, u16.data(), dst.d_vnni_w, dst.d_vnni_sc);
      } else {
        dst.d_w = alloc_gpu<bf16>(u16.size());
        gpu_q->memcpy(dst.d_w, u16.data(), u16.size() * sizeof(uint16_t)).wait();
      }
      if (keep_host) {
        dst.h_w = std::move(u16);
        stats.host_bytes += dst.h_w.size() * sizeof(uint16_t);
      }
    } else {
      dst.h_w = std::move(u16);
      stats.host_bytes += dst.h_w.size() * sizeof(uint16_t);
    }
  }

  void pack_and_upload_int4_soa16_from_fp8(int N, int K, const uint8_t *q_fp8, const uint16_t *sc_bf16,
                                           uint32_t *&d_pk, bf16 *&d_sc) {
    const int n_tiles = N / 16;
    const int n_grp = K / 128;
    const int n_kb = (K + 127) / 128;
    std::vector<uint32_t> pk_soa(static_cast<size_t>(n_tiles) * static_cast<size_t>(n_grp) * 256u, 0u);
    std::vector<uint16_t> sc_soa(static_cast<size_t>(n_tiles) * static_cast<size_t>(n_grp) * 16u, 0u);
    cpu_parallel_for(n_tiles, threads, [&](int t0, int t1) {
      for (int tile = t0; tile < t1; ++tile) {
        for (int g = 0; g < n_grp; ++g) {
          uint32_t *gp = pk_soa.data() + (static_cast<size_t>(tile) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)) * 256u;
          uint16_t *sp = sc_soa.data() + (static_cast<size_t>(tile) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)) * 16u;
          for (int lane = 0; lane < 16; ++lane) {
            const int r = tile * 16 + lane;
            const int rb = r / 128;
            const float bs = bf16_bits_to_f32(sc_bf16[static_cast<size_t>(rb) * static_cast<size_t>(n_kb) + static_cast<size_t>(g)]);
            const uint8_t *src = q_fp8 + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(g) * 128u;
            float vals[128];
            float am = 0.0f;
            for (int i = 0; i < 128; ++i) {
              const float fv = fp8_e4m3fn_to_f32(src[i]) * bs;
              vals[i] = fv;
              const float af = std::fabs(fv);
              if (af > am) am = af;
            }
            const float sv = (am > 1e-12f) ? (am / 7.0f) : 1.0f;
            const uint16_t sb = dfly_f32_to_bf16_rne(sv);
            sp[lane] = sb;
            const float inv = (am > 1e-12f) ? (1.0f / bf16_bits_to_f32(sb)) : 0.0f;
            for (int k_blk = 0; k_blk < 8; ++k_blk) {
              uint32_t w_lo = 0u, w_hi = 0u;
              for (int b = 0; b < 8; ++b) {
                int q0 = static_cast<int>(std::lrintf(vals[k_blk * 16 + b] * inv)) + 8;
                int q1 = static_cast<int>(std::lrintf(vals[k_blk * 16 + 8 + b] * inv)) + 8;
                if (q0 < 0) q0 = 0; if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; if (q1 > 15) q1 = 15;
                w_lo |= static_cast<uint32_t>(q0) << (4 * b);
                w_hi |= static_cast<uint32_t>(q1) << (4 * b);
              }
              gp[k_blk * 32 + lane] = w_lo;
              gp[k_blk * 32 + 16 + lane] = w_hi;
            }
          }
        }
      }
    });
    d_pk = alloc_gpu<uint32_t>(pk_soa.size());
    d_sc = alloc_gpu<bf16>(sc_soa.size());
    gpu_q->memcpy(d_pk, pk_soa.data(), pk_soa.size() * sizeof(uint32_t));
    gpu_q->memcpy(d_sc, sc_soa.data(), sc_soa.size() * sizeof(uint16_t));
    gpu_q->wait();
  }

  void load_fp8_lin(const StFile &sf, const std::string &base, int exp_n, int exp_k, Fp8Linear &dst, bool allow_int4 = false) {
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
      if (allow_int4 && use_int4_weights && (exp_n % 16) == 0 && (exp_k % 128) == 0) {
        pack_and_upload_int4_soa16_from_fp8(exp_n, exp_k, qraw.data(), sraw.data(), dst.d_i4_pk, dst.d_i4_sc);
      } else if ((exp_n % 16) == 0 && (exp_k % 32) == 0) {
        pack_and_upload_q8_vnni_from_fp8(exp_n, exp_k, qraw.data(), sraw.data(), dst.d_vnni_w, dst.d_vnni_sc);
      } else {
        dst.d_q = alloc_gpu<uint8_t>(qraw.size());
        dst.d_sc = alloc_gpu<bf16>(sraw.size());
        gpu_q->memcpy(dst.d_q, qraw.data(), qraw.size()).wait();
        gpu_q->memcpy(dst.d_sc, sraw.data(), sraw.size() * sizeof(uint16_t)).wait();
      }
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

    if (v4_tail != nullptr) {
      // Strictly additive V4-V2 CPU path: compute V3 lc_out -> top-K candidates + V3 logits, then apply additive causal tail!
      const int k_cand = v4_tail->config().k_cand;
      std::vector<float> prev_emb_v4(static_cast<size_t>(H));
      std::vector<float> cat_he_v4(static_cast<size_t>(2 * H));
      std::vector<float> lcg_v4(static_cast<size_t>(cfg.lc_intermediate_size));
      std::vector<float> lcu_v4(static_cast<size_t>(cfg.lc_intermediate_size));
      std::vector<float> lcz_v4(static_cast<size_t>(cfg.lc_rank));
      std::vector<float> dlog_v4(static_cast<size_t>(V));
      std::vector<float> corr_v4(static_cast<size_t>(V));
      std::vector<int32_t> cand_ids(static_cast<size_t>(n_slots) * static_cast<size_t>(k_cand));
      std::vector<float> v3_cand_lg(static_cast<size_t>(n_slots) * static_cast<size_t>(k_cand));

      int32_t prev_v3 = anchor_tok;
      for (int s = 0; s < n_slots; ++s) {
        const float *hf_k = out.h_final.data() + static_cast<size_t>(s) * H;
        embed_lookup(prev_v3, prev_emb_v4.data());
        cpu_rmsnorm(hf_k, lc_hnorm.data(), 1, H, cfg.rms_norm_eps, cat_he_v4.data());
        cpu_rmsnorm(prev_emb_v4.data(), lc_enorm.data(), 1, H, cfg.rms_norm_eps, cat_he_v4.data() + H);
        cpu_gemv_int4_g128(cfg.lc_intermediate_size, 2 * H, cat_he_v4.data(), lc_gate.h_pk.data(), lc_gate.h_sc.data(), lcg_v4.data(), threads);
        cpu_gemv_int4_g128(cfg.lc_intermediate_size, 2 * H, cat_he_v4.data(), lc_up.h_pk.data(), lc_up.h_sc.data(), lcu_v4.data(), threads);
        for (size_t i = 0; i < lcg_v4.size(); ++i) lcg_v4[i] = (lcg_v4[i] / (1.0f + std::exp(-lcg_v4[i]))) * lcu_v4[i];
        cpu_gemv_int4_g128(cfg.lc_rank, cfg.lc_intermediate_size, lcg_v4.data(), lc_down.h_pk.data(), lc_down.h_sc.data(), lcz_v4.data(), threads);
        cpu_gemv_int4_g128(V, cfg.lc_rank, lcz_v4.data(), lc_out.h_pk.data(), lc_out.h_sc.data(), dlog_v4.data(), threads);
        const float sc = lc_slot_scale[static_cast<size_t>(s)];
        const float *bl = base_logits.data() + static_cast<size_t>(s) * V;
        for (int v = 0; v < V; ++v) corr_v4[static_cast<size_t>(v)] = bl[v] + sc * dlog_v4[static_cast<size_t>(v)];
        int32_t *c_row = cand_ids.data() + static_cast<size_t>(s) * static_cast<size_t>(k_cand);
        float *l_row = v3_cand_lg.data() + static_cast<size_t>(s) * static_cast<size_t>(k_cand);
        hy41_tail_v4_vocab_topk_ref(corr_v4.data(), V, k_cand, c_row);
        for (int ci = 0; ci < k_cand; ++ci) l_row[ci] = corr_v4[static_cast<size_t>(c_row[ci])];
        prev_v3 = c_row[0];
        float cdot = conf_b;
        for (int d = 0; d < H; ++d) cdot += conf_w[static_cast<size_t>(d)] * hf_k[d];
        for (int d = 0; d < cfg.lc_rank; ++d) cdot += conf_w[static_cast<size_t>(H + d)] * lcz_v4[static_cast<size_t>(d)];
        out.conf_logits[static_cast<size_t>(s)] = cdot;
        out.conf_probs[static_cast<size_t>(s)] = 1.0f / (1.0f + std::exp(-cdot));
      }
      const auto &lut = fp8_lut();
      const int n_kb = (H + 127) / 128;
      auto lm_lookup = [&](int32_t tid, float *row_out) {
        const int sid = std::clamp(tid, 0, V - 1);
        const uint8_t *qr = lm_head.h_q.data() + static_cast<size_t>(sid) * static_cast<size_t>(H);
        const uint16_t *sr = lm_head.h_sc.data() + static_cast<size_t>(sid / 128) * static_cast<size_t>(n_kb);
        for (int i = 0; i < H; ++i) row_out[i] = lut[qr[i]] * bf16_bits_to_f32(sr[i >> 7]);
      };
      Hy41TailV4Output v4out;
      hy41_tail_v4_forward_additive_ref(v4_tail->host_weights(), anchor_tok, n_slots, out.h_final.data(),
                                        cand_ids.data(), v3_cand_lg.data(), embed_lookup, lm_lookup, Hy41TailV4Noise{}, v4out);
      out.draft_tokens = std::move(v4out.draft_tokens);
      out.top4_cands = std::move(v4out.top4_cands);
      return;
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
    ensure_ctx_scratch(static_cast<size_t>(ctx.ctx_len), static_cast<size_t>(max_sel));

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(qkd));

    // 2. 5 DFly2.1 layers on GPU
    for (int l = 0; l < cfg.num_layers; ++l) {
      const auto &L = layers[static_cast<size_t>(l)];
      const int n_sel = (ctx.sparse_indices[l] && ctx.n_sel[l] > 0) ? ctx.n_sel[l] : ctx.ctx_len;
      gpu_q->memcpy(d_ctx_lat, ctx.ctx_latents_f32[l], static_cast<size_t>(ctx.ctx_len) * ldim * sizeof(float));
      if (ctx.sparse_indices[l] && ctx.n_sel[l] > 0) {
        gpu_q->memcpy(d_sp_idx, ctx.sparse_indices[l], static_cast<size_t>(n_sel) * sizeof(int32_t));
      }

      auto lin_fp8 = [&](int m, const Fp8Linear &W, const float *x, float *y, bool stream_l2) {
        if (W.d_i4_pk) gpu_gemm_int4_soa16_xmx(*gpu_q, m, W.n, W.k, x, W.d_i4_pk, W.d_i4_sc, y, stream_l2);
        else if (W.d_vnni_w) gpu_gemm_q8_vnni_xmx(*gpu_q, m, W.n, W.k, x, W.d_vnni_w, W.d_vnni_sc, y, stream_l2);
        else gpu_gemm_fp8_block128(*gpu_q, m, W.n, W.k, x, W.d_q, W.d_sc, d_fp8_lut, y);
      };
      auto lin_bf16 = [&](int m, const Bf16Linear &W, const float *x, float *y, bool stream_l2) {
        if (W.d_i4_pk) gpu_gemm_int4_soa16_xmx(*gpu_q, m, W.n, W.k, x, W.d_i4_pk, W.d_i4_sc, y, stream_l2);
        else if (W.d_vnni_w) gpu_gemm_q8_vnni_xmx(*gpu_q, m, W.n, W.k, x, W.d_vnni_w, W.d_vnni_sc, y, stream_l2);
        else gpu_gemm_bf16(*gpu_q, m, W.n, W.k, x, W.d_w, y);
      };

      gpu_rmsnorm(*gpu_q, d_h, L.d_in_norm, B, H, cfg.rms_norm_eps, d_hn);
      lin_fp8(B, L.linear_gate, d_hn, d_gate, true);
      lin_bf16(B, L.q_a_proj, d_hn, d_qa, true);
      gpu_rmsnorm(*gpu_q, d_qa, L.d_q_a_norm, B, ql, cfg.rms_norm_eps, d_qan);
      lin_fp8(B, L.q_b_proj, d_qan, d_q, true);

      lin_bf16(B, L.kv_a_proj, d_hn, d_kva, true);
      gpu_rmsnorm_strided(*gpu_q, d_kva, ldim, L.d_kv_a_norm, B, kvl, cfg.rms_norm_eps, d_cd);
      gpu_rope_and_pack_draft(*gpu_q, B, nh, qkn, qkr, kvl, block_pos0, cfg.rope_theta, d_q, d_cd, d_kva, d_lat_d);

      if (L.d_wkc_q8_w) gpu_absorb_q_q8_xmx(*gpu_q, B, nh, qkn, qkr, kvl, d_q, L.d_wkc_q8_w, L.d_wkc_q8_sc, d_q_abs);
      else if (L.d_wkc_t) gpu_absorb_q_fast(*gpu_q, B, nh, qkn, qkr, kvl, d_q, L.d_wkc_t, d_q_abs);
      else gpu_absorb_q(*gpu_q, B, nh, qkn, qkr, kvl, vd, d_q, L.kv_b_proj.d_w, d_q_abs);
      gpu_absorbed_mla_attn(*gpu_q, B, nh, kvl, qkr, n_sel, cfg.attn_causal, attn_scale, d_q_abs,
                            d_ctx_lat, (ctx.sparse_indices[l] && ctx.n_sel[l] > 0) ? d_sp_idx : nullptr,
                            d_lat_d, L.d_sinks, d_lat_out);
      if (L.d_wvc_q8_w) gpu_proj_v_gate_q8_xmx(*gpu_q, B, nh, vd, kvl, d_lat_out, L.d_wvc_q8_w, L.d_wvc_q8_sc, d_gate, d_attn_o);
      else gpu_proj_v_gate_fast(*gpu_q, B, nh, L.d_wvc ? 0 : qkn, vd, kvl, d_lat_out, L.d_wvc ? L.d_wvc : L.kv_b_proj.d_w, d_gate, d_attn_o);
      lin_fp8(B, L.o_proj, d_attn_o, d_o, true);
      if ((H & 15) == 0) {
        gpu_post_proj_add_post_attn_norm(*gpu_q, d_o, L.d_post_proj_norm, d_h, L.d_post_attn_norm, d_hn, B, H, cfg.rms_norm_eps);
      } else {
        gpu_rmsnorm(*gpu_q, d_o, L.d_post_proj_norm, B, H, cfg.rms_norm_eps, d_on);
        gpu_add_inplace(*gpu_q, static_cast<size_t>(B) * H, d_h, d_on);
        gpu_rmsnorm(*gpu_q, d_h, L.d_post_attn_norm, B, H, cfg.rms_norm_eps, d_hn);
      }

      // Dense SwiGLU MLP (fused INT4 Gate+Up+SiLU & fused Down+Add!)
      if (L.mlp_gate.d_i4_pk && L.mlp_up.d_i4_pk) {
        gpu_gemm_int4_soa16_gate_up_silu_xmx(*gpu_q, B, I, H, d_hn, L.mlp_gate.d_i4_pk, L.mlp_gate.d_i4_sc,
                                             L.mlp_up.d_i4_pk, L.mlp_up.d_i4_sc, d_mg, true);
      } else {
        lin_fp8(B, L.mlp_gate, d_hn, d_mg, true);
        lin_fp8(B, L.mlp_up, d_hn, d_mu, true);
        gpu_silu_mul(*gpu_q, static_cast<size_t>(B) * I, d_mg, d_mu, d_mg);
      }
      if (L.mlp_down.d_i4_pk) {
        gpu_gemm_int4_soa16_xmx(*gpu_q, B, H, I, d_mg, L.mlp_down.d_i4_pk, L.mlp_down.d_i4_sc, d_h, true, /*add_to_out=*/true);
      } else if (L.mlp_down.d_vnni_w) {
        gpu_gemm_q8_vnni_xmx(*gpu_q, B, H, I, d_mg, L.mlp_down.d_vnni_w, L.mlp_down.d_vnni_sc, d_h, true, /*add_to_out=*/true);
      } else {
        lin_fp8(B, L.mlp_down, d_mg, d_mo, true);
        gpu_add_inplace(*gpu_q, static_cast<size_t>(B) * H, d_h, d_mo);
      }

      if (want_taps) {
        out.h_after_layers[static_cast<size_t>(l)].resize(static_cast<size_t>(B) * H);
        gpu_q->memcpy(out.h_after_layers[static_cast<size_t>(l)].data(), d_h,
                      static_cast<size_t>(B) * H * sizeof(float)).wait();
      }
    }

    // 3. Final norm + private FP8 lm_head
    gpu_rmsnorm(*gpu_q, d_h, d_final_norm, B, H, cfg.rms_norm_eps, d_hfinal);
    const int lm_rows = want_full_logits ? B : cfg.lc_num_slots;
    if (lm_head.d_i4_pk) gpu_gemm_int4_soa16_xmx(*gpu_q, lm_rows, V, H, d_hfinal, lm_head.d_i4_pk, lm_head.d_i4_sc, d_base_logits, true);
    else if (lm_head.d_vnni_w) gpu_gemm_q8_vnni_xmx(*gpu_q, lm_rows, V, H, d_hfinal, lm_head.d_vnni_w, lm_head.d_vnni_sc, d_base_logits, true);
    else gpu_gemm_fp8_block128(*gpu_q, lm_rows, V, H, d_hfinal, lm_head.d_q, lm_head.d_sc, d_fp8_lut, d_base_logits);

    out.h_final.resize(static_cast<size_t>(B) * H);
    gpu_q->memcpy(out.h_final.data(), d_hfinal, out.h_final.size() * sizeof(float)).wait();
    if (want_full_logits) {
      out.base_logits.resize(static_cast<size_t>(B) * V);
      gpu_q->memcpy(out.base_logits.data(), d_base_logits, out.base_logits.size() * sizeof(float)).wait();
      out.corr_logits.resize(static_cast<size_t>(cfg.lc_num_slots) * V);
    }

    // 4. 7-step autoregressive INT4-g128 logit_correction + confidence_head
    const int n_slots = cfg.lc_num_slots;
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

      static const bool lc_gu_ca = dfly_env_flag_on("XEN_HY41_LC_GU_CA", true);
      gpu_gemv_int4_g128_gate_up_silu(*gpu_q, cfg.lc_intermediate_size, 2 * H, d_lc_cat,
                                      lc_gate.d_pk, lc_gate.d_sc, lc_up.d_pk, lc_up.d_sc, d_lc_g, d_lc_u, lc_gu_ca);
      gpu_gemv_int4_g128(*gpu_q, cfg.lc_rank, cfg.lc_intermediate_size, d_lc_g, lc_down.d_pk, lc_down.d_sc, d_lc_z, /*keep_l2=*/true);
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

  void enqueue_resident_trunk_and_lm(int lm_rows) {
    const int B = cfg.attn_causal ? lm_rows : cfg.block_size;  // causal: draft k reads rows 0..k; trailing rows are unread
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
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(qkd));

    auto lin_fp8 = [&](int m, const Fp8Linear &W, const float *x, float *y, bool stream_l2) {
      if (W.d_i4_pk) gpu_gemm_int4_soa16_xmx(*gpu_q, m, W.n, W.k, x, W.d_i4_pk, W.d_i4_sc, y, stream_l2);
      else if (W.d_vnni_w) gpu_gemm_q8_vnni_xmx(*gpu_q, m, W.n, W.k, x, W.d_vnni_w, W.d_vnni_sc, y, stream_l2);
      else gpu_gemm_fp8_block128(*gpu_q, m, W.n, W.k, x, W.d_q, W.d_sc, d_fp8_lut, y);
    };
    auto lin_bf16 = [&](int m, const Bf16Linear &W, const float *x, float *y, bool stream_l2) {
      if (W.d_i4_pk) gpu_gemm_int4_soa16_xmx(*gpu_q, m, W.n, W.k, x, W.d_i4_pk, W.d_i4_sc, y, stream_l2);
      else if (W.d_vnni_w) gpu_gemm_q8_vnni_xmx(*gpu_q, m, W.n, W.k, x, W.d_vnni_w, W.d_vnni_sc, y, stream_l2);
      else gpu_gemm_bf16(*gpu_q, m, W.n, W.k, x, W.d_w, y);
    };

    // 1. GPU MTP fuse012 (0 CPU thread spawns!)
    gpu_mtp_cat_norm_bf16(*gpu_q, H, cfg.rms_norm_eps, d_anchor_emb, d_mtp_enorm, d_h_tgt_scratch, d_mtp_hnorm, d_mtp_cat);
    lin_bf16(1, mtp_eh_proj, d_mtp_cat, d_mtp_f, true);
    gpu_mtp_scatter_fuse(*gpu_q, B, H, cfg.use_mtp_fuse012, d_anchor_emb, d_mask_emb, d_mtp_f,
                         d_mtp_gate, d_mtp_gate1, d_mtp_gate2, d_h);

    // 2. 5 DFly2.1 XMX layers with O(1) resident Card-0 BF16 KV ring!
    for (int l = 0; l < cfg.num_layers; ++l) {
      const auto &L = layers[static_cast<size_t>(l)];
      gpu_rmsnorm(*gpu_q, d_h, L.d_in_norm, B, H, cfg.rms_norm_eps, d_hn);
      lin_fp8(B, L.linear_gate, d_hn, d_gate, true);
      lin_bf16(B, L.q_a_proj, d_hn, d_qa, true);
      gpu_rmsnorm(*gpu_q, d_qa, L.d_q_a_norm, B, ql, cfg.rms_norm_eps, d_qan);
      lin_fp8(B, L.q_b_proj, d_qan, d_q, true);

      lin_bf16(B, L.kv_a_proj, d_hn, d_kva, true);
      gpu_rmsnorm_strided(*gpu_q, d_kva, ldim, L.d_kv_a_norm, B, kvl, cfg.rms_norm_eps, d_cd);
      gpu_rope_and_pack_draft_meta(*gpu_q, B, nh, qkn, qkr, kvl, d_meta, cfg.rope_theta, d_q, d_cd, d_kva, d_lat_d);

      if (L.d_wkc_q8_w) gpu_absorb_q_q8_xmx(*gpu_q, B, nh, qkn, qkr, kvl, d_q, L.d_wkc_q8_w, L.d_wkc_q8_sc, d_q_abs);
      else gpu_absorb_q_fast(*gpu_q, B, nh, qkn, qkr, kvl, d_q, L.d_wkc_t, d_q_abs);
      gpu_absorbed_mla_attn_ring_bf16(*gpu_q, B, nh, kvl, qkr, l, ring_cap, cfg.attn_causal, attn_scale,
                                      d_meta, d_q_abs, d_ring_all, d_lat_d, L.d_sinks, d_ring_part, d_lat_out);
      if (L.d_wvc_q8_w) gpu_proj_v_gate_q8_xmx(*gpu_q, B, nh, vd, kvl, d_lat_out, L.d_wvc_q8_w, L.d_wvc_q8_sc, d_gate, d_attn_o);
      else gpu_proj_v_gate_fast(*gpu_q, B, nh, L.d_wvc ? 0 : qkn, vd, kvl, d_lat_out, L.d_wvc ? L.d_wvc : L.kv_b_proj.d_w, d_gate, d_attn_o);
      lin_fp8(B, L.o_proj, d_attn_o, d_o, true);
      if ((H & 15) == 0) {
        gpu_post_proj_add_post_attn_norm(*gpu_q, d_o, L.d_post_proj_norm, d_h, L.d_post_attn_norm, d_hn, B, H, cfg.rms_norm_eps);
      } else {
        gpu_rmsnorm(*gpu_q, d_o, L.d_post_proj_norm, B, H, cfg.rms_norm_eps, d_on);
        gpu_add_inplace(*gpu_q, static_cast<size_t>(B) * H, d_h, d_on);
        gpu_rmsnorm(*gpu_q, d_h, L.d_post_attn_norm, B, H, cfg.rms_norm_eps, d_hn);
      }

      if (L.mlp_gate.d_i4_pk && L.mlp_up.d_i4_pk) {
        gpu_gemm_int4_soa16_gate_up_silu_xmx(*gpu_q, B, I, H, d_hn, L.mlp_gate.d_i4_pk, L.mlp_gate.d_i4_sc,
                                             L.mlp_up.d_i4_pk, L.mlp_up.d_i4_sc, d_mg, true);
      } else {
        lin_fp8(B, L.mlp_gate, d_hn, d_mg, true);
        lin_fp8(B, L.mlp_up, d_hn, d_mu, true);
        gpu_silu_mul(*gpu_q, static_cast<size_t>(B) * I, d_mg, d_mu, d_mg);
      }
      if (L.mlp_down.d_i4_pk) {
        gpu_gemm_int4_soa16_xmx(*gpu_q, B, H, I, d_mg, L.mlp_down.d_i4_pk, L.mlp_down.d_i4_sc, d_h, true, /*add_to_out=*/true);
      } else if (L.mlp_down.d_vnni_w) {
        gpu_gemm_q8_vnni_xmx(*gpu_q, B, H, I, d_mg, L.mlp_down.d_vnni_w, L.mlp_down.d_vnni_sc, d_h, true, /*add_to_out=*/true);
      } else {
        lin_fp8(B, L.mlp_down, d_mg, d_mo, true);
        gpu_add_inplace(*gpu_q, static_cast<size_t>(B) * H, d_h, d_mo);
      }
    }

    // 3. Final norm + lm_head over ONLY lm_rows (max_steps) instead of all 7!
    gpu_rmsnorm(*gpu_q, d_h, d_final_norm, lm_rows, H, cfg.rms_norm_eps, d_hfinal);
    lin_fp8(lm_rows, lm_head, d_hfinal, d_base_logits, true);
  }

  void run_resident_gpu(int slot, int32_t anchor_tok, int block_pos0, int ctx_len,
                        const uint16_t *d_h_tgt_bf16, const uint16_t *embed_host_bf16, int vocab_size,
                        int max_steps, float conf_cut, bool use_graph, Dfly21DraftOutput &out,
                        const uint16_t *d_embed_bf16 = nullptr) {
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int n_steps = std::clamp(max_steps, 1, std::max(1, std::min(cfg.lc_num_slots, 7)));

    if (!mask_emb_uploaded) {
      const int mid = std::clamp(cfg.mask_token_id, 0, vocab_size - 1);
      gpu_q->memcpy(d_mask_emb, embed_host_bf16 + static_cast<size_t>(mid) * H, static_cast<size_t>(H) * sizeof(uint16_t));
      mask_emb_uploaded = true;
    }

    const int aid = std::clamp(anchor_tok, 0, vocab_size - 1);
    std::memcpy(h_anchor_emb, embed_host_bf16 + static_cast<size_t>(aid) * H, static_cast<size_t>(H) * sizeof(uint16_t));
    h_meta_4[0] = block_pos0; h_meta_4[1] = ctx_len; h_meta_4[2] = slot; h_meta_4[3] = 0;
    gpu_q->memcpy(d_anchor_emb, h_anchor_emb, static_cast<size_t>(H) * sizeof(uint16_t));
    gpu_q->memcpy(d_h_tgt_scratch, d_h_tgt_bf16, static_cast<size_t>(H) * sizeof(uint16_t));
    gpu_q->memcpy(d_meta, h_meta_4, 4u * sizeof(int32_t));

    // DBlaze V4 Causal Tail Corrector: fuse Trunk + LM Head + Top-256 + ALL n_steps Causal Tail steps
    // into ONE persistent SYCL graph (0 extra lm_head VRAM, 0 inter-step host syncs!).
    const bf16 *d_emb_tbl = reinterpret_cast<const bf16 *>(d_embed_bf16);
    const Hy41TailLmHeadView lm_view = (v4_tail != nullptr) ? make_lm_view() : Hy41TailLmHeadView{};
    if (v4_tail != nullptr && d_emb_tbl != nullptr && d_v4_in != nullptr && d_v4_out != nullptr && lm_view.w != nullptr) {
      if (cached_v4_embed_bf16 != d_emb_tbl || cached_v4_lm_w != lm_view.w) {
        v4_full_graphs.clear();
        cached_v4_embed_bf16 = d_emb_tbl;
        cached_v4_lm_w = lm_view.w;
      }
      const SlotNoise nz_v4 = (slot >= 0 && slot < static_cast<int>(slot_noise.size())) ? slot_noise[static_cast<size_t>(slot)] : SlotNoise{};
      h_v4_in->anchor_tok = aid;
      h_v4_in->pad0 = 0;
      h_v4_in->key = nz_v4.key;
      h_v4_in->pos0 = nz_v4.pos;
      h_v4_in->inv_t = nz_v4.coupled ? nz_v4.inv_t : 0.0f;
      h_v4_in->pad1 = 0.0f;
      gpu_q->memcpy(d_v4_in, h_v4_in, sizeof(Hy41TailGraphIn));
      auto enqueue_v4_all = [&]() {
        enqueue_resident_trunk_and_lm(n_steps);
        for (int k = 0; k < n_steps; ++k) {
          const float *hf_k = d_hfinal + static_cast<size_t>(k) * H;
          if (k == 0) {
            gpu_lc_cat_norm(*gpu_q, H, cfg.rms_norm_eps, hf_k, d_lc_hnorm, d_anchor_emb, d_lc_enorm, d_lc_cat);
          } else {
            gpu_lc_cat_norm_from_tok(*gpu_q, H, cfg.rms_norm_eps, hf_k, d_lc_hnorm,
                                     d_emb_tbl, &d_v4_out->tokens[k - 1], vocab_size, d_lc_enorm, d_lc_cat);
          }
          static const bool lc_gu_ca = dfly_env_flag_on("XEN_HY41_LC_GU_CA", true);
          gpu_gemv_int4_g128_gate_up_silu(*gpu_q, cfg.lc_intermediate_size, 2 * H, d_lc_cat,
                                          lc_gate.d_pk, lc_gate.d_sc, lc_up.d_pk, lc_up.d_sc, d_lc_g, d_lc_u, lc_gu_ca);
          gpu_gemv_int4_g128(*gpu_q, cfg.lc_rank, cfg.lc_intermediate_size, d_lc_g, lc_down.d_pk, lc_down.d_sc, d_lc_z, /*keep_l2=*/true);
          gpu_conf_logit(*gpu_q, H, cfg.lc_rank, conf_b, d_conf_w, hf_k, d_lc_z, &d_v4_out->clogs[k]);
          gpu_lc_out_add_topk256_raw(*gpu_q, V, d_lc_z, lc_out.d_pk, lc_out.d_sc,
                                     d_base_logits + static_cast<size_t>(k) * V, lc_slot_scale[static_cast<size_t>(k)],
                                     d_am_v, d_am_i);
          v4_tail->forward_step_additive_gpu(
              *gpu_q, k, d_v4_in, hf_k, d_am_i, d_am_v, d_embed_bf16, lm_view, d_v4_out);
        }
      };

      bool ran_v4_graph = false;
      if (use_graph && !v4_graph_failed) {
        auto it = v4_full_graphs.find(n_steps);
        if (it == v4_full_graphs.end()) {
          namespace sx = sycl::ext::oneapi::experimental;
          sx::command_graph<sx::graph_state::modifiable> g(gpu_q->get_context(), gpu_q->get_device());
          bool recording = false;
          try {
            g.begin_recording(*gpu_q);
            recording = true;
            enqueue_v4_all();
            g.end_recording();
            recording = false;
            auto [ins, _] = v4_full_graphs.emplace(n_steps, g.finalize());
            it = ins;
          } catch (const std::exception &ex) {
            if (recording) { try { g.end_recording(); } catch (...) {} }
            v4_graph_failed = true;
            v4_full_graphs.clear();
            std::fprintf(stderr, "hy41 dfly21: warn: V4 causal-tail graph recording failed (%s); using direct path\n", ex.what());
          }
        }
        if (!v4_graph_failed && it != v4_full_graphs.end()) {
          gpu_q->ext_oneapi_graph(it->second);
          ran_v4_graph = true;
        }
      }
      if (!ran_v4_graph) {
        enqueue_v4_all();
      }
      gpu_q->memcpy(h_v4_out, d_v4_out, sizeof(Hy41TailGraphOut));
      gpu_q->wait();

      out.draft_tokens.clear();
      out.conf_logits.clear();
      out.conf_probs.clear();
      out.top4_cands.clear();
      out.draft_tokens.reserve(static_cast<size_t>(n_steps));
      out.conf_logits.reserve(static_cast<size_t>(n_steps));
      out.conf_probs.reserve(static_cast<size_t>(n_steps));
      out.top4_cands.reserve(static_cast<size_t>(n_steps));
      for (int k = 0; k < n_steps; ++k) {
        const int32_t tok_k = h_v4_out->tokens[k];
        const float clog = h_v4_out->clogs[k];
        const float cprob = 1.0f / (1.0f + std::exp(-clog));
        out.draft_tokens.push_back(tok_k);
        out.conf_logits.push_back(clog);
        out.conf_probs.push_back(cprob);
        std::array<std::pair<int32_t, float>, 4> c4{};
        const int base4 = k * 4;
        for (int ci = 0; ci < 4; ++ci) c4[static_cast<size_t>(ci)] = {h_v4_out->top4_ids[base4 + ci], h_v4_out->top4_vals[base4 + ci]};
        out.top4_cands.push_back(c4);
        if (k > 0 && conf_cut > 0.0f && cprob < conf_cut) break;
      }
      return;
    }

    // Fast Single-Graph Path: fuse Trunk + LM Head + ALL n_steps LC steps into ONE persistent SYCL graph
    // using Card-0 VRAM d_embed_bf16 -> ZERO inter-step q.wait(), ZERO inter-step H2D copies!
    if (d_emb_tbl && d_lc_all && d_lc_noise_all && use_graph && !resident_full_graph_failed) {
      if (cached_d_embed_bf16 != d_emb_tbl) {
        resident_full_graphs.clear();
        cached_d_embed_bf16 = d_emb_tbl;
      }
      const SlotNoise nz_full = (slot >= 0 && slot < static_cast<int>(slot_noise.size())) ? slot_noise[static_cast<size_t>(slot)] : SlotNoise{};
      for (int k = 0; k < n_steps; ++k) {
        h_lc_noise_all[k].key = nz_full.key;
        h_lc_noise_all[k].pos = nz_full.pos + static_cast<uint64_t>(k);
        h_lc_noise_all[k].inv_t = nz_full.coupled ? nz_full.inv_t : 0.0f;
      }
      gpu_q->memcpy(d_lc_noise_all, h_lc_noise_all, static_cast<size_t>(n_steps) * sizeof(LcStepNoise));

      auto it = resident_full_graphs.find(n_steps);
      if (it == resident_full_graphs.end()) {
        namespace sx = sycl::ext::oneapi::experimental;
        sx::command_graph<sx::graph_state::modifiable> g(gpu_q->get_context(), gpu_q->get_device());
        bool recording = false;
        try {
          g.begin_recording(*gpu_q);
          recording = true;
          enqueue_resident_trunk_and_lm(n_steps);
          for (int k = 0; k < n_steps; ++k) {
            const float *hf_k = d_hfinal + static_cast<size_t>(k) * H;
            if (k == 0) {
              gpu_lc_cat_norm(*gpu_q, H, cfg.rms_norm_eps, hf_k, d_lc_hnorm, d_anchor_emb, d_lc_enorm, d_lc_cat);
            } else {
              gpu_lc_cat_norm_from_tok(*gpu_q, H, cfg.rms_norm_eps, hf_k, d_lc_hnorm,
                                       d_emb_tbl, &d_lc_all[k - 1].tok[0], vocab_size, d_lc_enorm, d_lc_cat);
            }
            static const bool lc_gu_ca = dfly_env_flag_on("XEN_HY41_LC_GU_CA", true);
            gpu_gemv_int4_g128_gate_up_silu(*gpu_q, cfg.lc_intermediate_size, 2 * H, d_lc_cat,
                                            lc_gate.d_pk, lc_gate.d_sc, lc_up.d_pk, lc_up.d_sc, d_lc_g, d_lc_u, lc_gu_ca);
            gpu_gemv_int4_g128(*gpu_q, cfg.lc_rank, cfg.lc_intermediate_size, d_lc_g, lc_down.d_pk, lc_down.d_sc, d_lc_z, /*keep_l2=*/true);
            gpu_lc_out_add_gumbel_argmax(*gpu_q, V, d_lc_z, lc_out.d_pk, lc_out.d_sc,
                                         d_base_logits + static_cast<size_t>(k) * V, lc_slot_scale[static_cast<size_t>(k)],
                                         d_lc_noise_all + k, d_am_v, d_am_i, d_lc_all[k].tok, d_lc_all[k].val,
                                         H, cfg.lc_rank, conf_b, d_conf_w, hf_k, &d_lc_all[k].clog);
          }
          g.end_recording();
          recording = false;
          auto [ins, _] = resident_full_graphs.emplace(n_steps, g.finalize());
          it = ins;
        } catch (const std::exception &ex) {
          if (recording) { try { g.end_recording(); } catch (...) {} }
          resident_full_graph_failed = true;
          resident_full_graphs.clear();
          std::fprintf(stderr, "hy41 dfly21: warn: fused full-LC graph recording failed (%s); falling back\n", ex.what());
        }
      }
      if (!resident_full_graph_failed && it != resident_full_graphs.end()) {
        gpu_q->ext_oneapi_graph(it->second);
        gpu_q->memcpy(h_lc_all, d_lc_all, static_cast<size_t>(n_steps) * sizeof(LcStepOut));
        gpu_q->wait();
        out.draft_tokens.clear();
        out.conf_logits.clear();
        out.conf_probs.clear();
        out.top4_cands.clear();
        out.draft_tokens.reserve(static_cast<size_t>(n_steps));
        out.conf_logits.reserve(static_cast<size_t>(n_steps));
        out.conf_probs.reserve(static_cast<size_t>(n_steps));
        out.top4_cands.reserve(static_cast<size_t>(n_steps));
        for (int k = 0; k < n_steps; ++k) {
          const int32_t tok_k = h_lc_all[k].tok[0];
          const float clog = h_lc_all[k].clog;
          const float cprob = 1.0f / (1.0f + std::exp(-clog));
          out.draft_tokens.push_back(tok_k);
          out.conf_logits.push_back(clog);
          out.conf_probs.push_back(cprob);
          std::array<std::pair<int32_t, float>, 4> c4{};
          for (int ci = 0; ci < 4; ++ci) c4[static_cast<size_t>(ci)] = {h_lc_all[k].tok[ci], h_lc_all[k].val[ci]};
          out.top4_cands.push_back(c4);
          if (k > 0 && conf_cut > 0.0f && cprob < conf_cut) break;
        }
        return;
      }
    }

    bool ran_graph = false;
    if (use_graph && !resident_graph_failed) {
      auto it = resident_graphs.find(n_steps);
      if (it == resident_graphs.end()) {
        namespace sx = sycl::ext::oneapi::experimental;
        sx::command_graph<sx::graph_state::modifiable> g(gpu_q->get_context(), gpu_q->get_device());
        try {
          g.begin_recording(*gpu_q);
          enqueue_resident_trunk_and_lm(n_steps);
          g.end_recording();
          auto [ins, _] = resident_graphs.emplace(n_steps, g.finalize());
          it = ins;
        } catch (const std::exception &ex) {
          try { g.end_recording(); } catch (...) {}
          resident_graph_failed = true;
          std::fprintf(stderr, "hy41 dfly21: warn: SYCL graph recording failed (%s); using direct path\n", ex.what());
        }
      }
      if (!resident_graph_failed && it != resident_graphs.end()) {
        gpu_q->ext_oneapi_graph(it->second);
        ran_graph = true;
      }
    }
    if (!ran_graph) {
      enqueue_resident_trunk_and_lm(n_steps);
    }

    // 4. Early-stopped GPU autoregressive logit correction (only <= n_steps, breaks on conf_prob < conf_cut!)
    out.draft_tokens.clear();
    out.conf_logits.clear();
    out.conf_probs.clear();
    out.top4_cands.clear();
    out.draft_tokens.reserve(static_cast<size_t>(n_steps));
    out.conf_logits.reserve(static_cast<size_t>(n_steps));
    out.conf_probs.reserve(static_cast<size_t>(n_steps));
    out.top4_cands.reserve(static_cast<size_t>(n_steps));

    auto enqueue_lc_step = [&](int k) {
      const bf16 *prev_ptr = (k > 0) ? d_prev_emb : d_anchor_emb;
      const float *hf_k = d_hfinal + static_cast<size_t>(k) * H;
      gpu_lc_cat_norm(*gpu_q, H, cfg.rms_norm_eps, hf_k, d_lc_hnorm, prev_ptr, d_lc_enorm, d_lc_cat);
      static const bool lc_gu_ca = dfly_env_flag_on("XEN_HY41_LC_GU_CA", true);
      gpu_gemv_int4_g128_gate_up_silu(*gpu_q, cfg.lc_intermediate_size, 2 * H, d_lc_cat,
                                      lc_gate.d_pk, lc_gate.d_sc, lc_up.d_pk, lc_up.d_sc, d_lc_g, d_lc_u, lc_gu_ca);
      gpu_gemv_int4_g128(*gpu_q, cfg.lc_rank, cfg.lc_intermediate_size, d_lc_g, lc_down.d_pk, lc_down.d_sc, d_lc_z, /*keep_l2=*/true);
      gpu_lc_out_add_gumbel_argmax(*gpu_q, V, d_lc_z, lc_out.d_pk, lc_out.d_sc,
                                   d_base_logits + static_cast<size_t>(k) * V, lc_slot_scale[static_cast<size_t>(k)],
                                   d_lc_noise, d_am_v, d_am_i, d_am_out, d_am_out_v,
                                   H, cfg.lc_rank, conf_b, d_conf_w, hf_k, d_conf_out);
    };

    const SlotNoise nz = (slot >= 0 && slot < static_cast<int>(slot_noise.size())) ? slot_noise[static_cast<size_t>(slot)] : SlotNoise{};
    int32_t prev = anchor_tok;
    for (int k = 0; k < n_steps; ++k) {
      if (k > 0) {
        const int pid = std::clamp(prev, 0, vocab_size - 1);
        std::memcpy(h_prev_emb, embed_host_bf16 + static_cast<size_t>(pid) * H, static_cast<size_t>(H) * sizeof(uint16_t));
        gpu_q->memcpy(d_prev_emb, h_prev_emb, static_cast<size_t>(H) * sizeof(uint16_t));
      }
      h_lc_noise->key = nz.key;
      h_lc_noise->pos = nz.pos + static_cast<uint64_t>(k);
      h_lc_noise->inv_t = nz.coupled ? nz.inv_t : 0.0f;
      gpu_q->memcpy(d_lc_noise, h_lc_noise, sizeof(LcStepNoise));

      bool ran_lc_graph = false;
      if (use_graph && !resident_graph_failed && !lc_graph_failed) {
        auto it = lc_step_graphs.find(k);
        if (it == lc_step_graphs.end()) {
          namespace sx = sycl::ext::oneapi::experimental;
          sx::command_graph<sx::graph_state::modifiable> g(gpu_q->get_context(), gpu_q->get_device());
          bool recording = false;
          try {
            g.begin_recording(*gpu_q);
            recording = true;
            enqueue_lc_step(k);
            g.end_recording();
            recording = false;
            auto [ins, _] = lc_step_graphs.emplace(k, g.finalize());
            it = ins;
          } catch (const std::exception &ex) {
            if (recording) { try { g.end_recording(); } catch (...) {} }
            lc_graph_failed = true;
            lc_step_graphs.clear();
            std::fprintf(stderr, "hy41 dfly21: warn: LC step graph recording failed (%s); using direct path\n", ex.what());
          }
        }
        if (!lc_graph_failed && it != lc_step_graphs.end()) {
          gpu_q->ext_oneapi_graph(it->second);
          ran_lc_graph = true;
        }
      }
      if (!ran_lc_graph) {
        enqueue_lc_step(k);
      }

      // Single 64-byte pinned D2H replacing 3 separate pageable memcpy calls!
      gpu_q->memcpy(h_lc_out, d_lc_out, sizeof(LcStepOut));
      gpu_q->wait();

      const int32_t tok_k = h_lc_out->tok[0];
      const float clog = h_lc_out->clog;
      const float cprob = 1.0f / (1.0f + std::exp(-clog));
      out.draft_tokens.push_back(tok_k);
      out.conf_logits.push_back(clog);
      out.conf_probs.push_back(cprob);
      std::array<std::pair<int32_t, float>, 4> c4{};
      for (int ci = 0; ci < 4; ++ci) c4[static_cast<size_t>(ci)] = {h_lc_out->tok[ci], h_lc_out->val[ci]};
      out.top4_cands.push_back(c4);
      if (k > 0 && conf_cut > 0.0f && cprob < conf_cut) break;
      prev = tok_k;
    }
  }
};

// ---- Public Hy41Dfly21Drafter Methods -------------------------------------------------------------------------------

bool Hy41Dfly21Drafter::probe_can_share_base_lm_head(const std::string &pack_dir,
                                                     const uint16_t *target_ref_rows_bf16,
                                                     int ref_rows, int vocab, int hidden,
                                                     double min_cos) {
  if (!target_ref_rows_bf16 || ref_rows <= 0 || vocab <= 0 || hidden <= 0 || (hidden % 128) != 0) return false;
  if (const char *e = std::getenv("XEN_HY41_DFLY_SHARE_LM_HEAD");
      e && *e && (std::string_view(e) == "0" || std::string_view(e) == "off" || std::string_view(e) == "false")) {
    return false;
  }
  try {
    fs::path p(pack_dir);
    fs::path st_path = fs::is_directory(p) ? (p / "dfly21.safetensors") : p;
    fs::path cfg_path = st_path.parent_path() / "dfly_config.json";
    if (!exists_regular(st_path) || !exists_regular(cfg_path)) return false;

    // 1. Strict provenance guard: dfly_lm_head_provenance.source must equal "base"
    std::ifstream cf(cfg_path, std::ios::binary);
    if (!cf) return false;
    std::string cstr((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    json::Value root;
    std::string jerr;
    if (!json::parse(cstr, root, &jerr) || !root.is_object()) return false;
    const json::Value *prov = root.get_object("dfly_lm_head_provenance");
    if (!prov) return false;
    const std::string *src = prov->get_string("source");
    if (!src || *src != "base") return false;

    // 2. Live numerical guard: dequant first N rows of dfly21.safetensors FP8 lm_head and verify cosine >= min_cos
    const auto sf = StFile::open(st_path);
    const std::string wname = "model.dfly_layers.lm_head.weight";
    const std::string sname = "model.dfly_layers.lm_head.weight_scale";
    auto wit = sf.entries.find(wname);
    auto sit = sf.entries.find(sname);
    if (wit == sf.entries.end() || sit == sf.entries.end()) return false;
    const auto &we = wit->second;
    const auto &se = sit->second;
    if (we.dtype != "F8_E4M3" || we.shape.size() != 2 || we.shape[0] != vocab || we.shape[1] != hidden) return false;
    const int n_rb = (vocab + 127) / 128;
    const int n_kb = (hidden + 127) / 128;
    if (se.shape.size() != 2 || se.shape[0] != n_rb || se.shape[1] != n_kb) return false;

    const int n_chk = std::min({ref_rows, vocab, 128});
    const int sc_rows = (n_chk + 127) / 128;
    std::ifstream in(st_path, std::ios::binary);
    if (!in) return false;
    std::vector<uint8_t> qsub(static_cast<size_t>(n_chk) * static_cast<size_t>(hidden));
    in.seekg(static_cast<std::streamoff>(sf.data_off + we.off0), std::ios::beg);
    in.read(reinterpret_cast<char *>(qsub.data()), static_cast<std::streamsize>(qsub.size()));
    if (!in) return false;

    std::vector<float> ssub(static_cast<size_t>(sc_rows) * static_cast<size_t>(n_kb));
    const size_t sbpe = (se.dtype == "F32") ? 4u : 2u;
    std::vector<uint8_t> sraw(ssub.size() * sbpe);
    in.seekg(static_cast<std::streamoff>(sf.data_off + se.off0), std::ios::beg);
    in.read(reinterpret_cast<char *>(sraw.data()), static_cast<std::streamsize>(sraw.size()));
    if (!in) return false;
    if (se.dtype == "F32") {
      std::memcpy(ssub.data(), sraw.data(), sraw.size());
    } else if (se.dtype == "BF16") {
      const auto *u = reinterpret_cast<const uint16_t *>(sraw.data());
      for (size_t i = 0; i < ssub.size(); ++i) ssub[i] = bf16_bits_to_f32(u[i]);
    } else {
      return false;
    }

    float lut[256];
    for (int i = 0; i < 256; ++i) lut[i] = fp8_e4m3fn_decode_inline(static_cast<uint8_t>(i));

    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int r = 0; r < n_chk; ++r) {
      const int rb = r / 128;
      const uint8_t *qr = qsub.data() + static_cast<size_t>(r) * static_cast<size_t>(hidden);
      const uint16_t *tr = target_ref_rows_bf16 + static_cast<size_t>(r) * static_cast<size_t>(hidden);
      for (int kb = 0; kb < n_kb; ++kb) {
        const float sc = ssub[static_cast<size_t>(rb) * static_cast<size_t>(n_kb) + static_cast<size_t>(kb)];
        const int c0 = kb * 128;
        for (int i = 0; i < 128; ++i) {
          const double dv = static_cast<double>(lut[qr[c0 + i]] * sc);
          const double tv = static_cast<double>(bf16_bits_to_f32(tr[c0 + i]));
          dot += dv * tv;
          n1 += dv * dv;
          n2 += tv * tv;
        }
      }
    }
    if (n1 <= 1e-12 || n2 <= 1e-12) return false;
    const double cos = dot / std::sqrt(n1 * n2);
    return std::isfinite(cos) && cos >= min_cos;
  } catch (...) {
    return false;
  }
}

Hy41Dfly21Drafter::Hy41Dfly21Drafter(sycl::queue *gpu_q, const std::string &pack_dir,
                                     bool cpu_mode, int threads, bool int4_weights,
                                     const Dfly21SharedLmHead *shared_lm_head)
    : impl_(std::make_unique<Impl>()) {
  impl_->use_int4_weights = int4_weights;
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

  // 1. MTP fuse012 (GPU-resident + host fallback for legacy draft_block)
  impl_->load_f32_vec(sf, pfx + "mtp_fusion.enorm.weight", H, impl_->mtp_enorm, impl_->d_mtp_enorm, true);
  impl_->load_f32_vec(sf, pfx + "mtp_fusion.hnorm.weight", H, impl_->mtp_hnorm, impl_->d_mtp_hnorm, true);
  impl_->load_f32_vec(sf, pfx + "mtp_fusion.gate", H, impl_->mtp_gate, impl_->d_mtp_gate, true);
  impl_->load_f32_vec(sf, pfx + "mtp_fusion.gate1", H, impl_->mtp_gate1, impl_->d_mtp_gate1, true);
  impl_->load_f32_vec(sf, pfx + "mtp_fusion.gate2", H, impl_->mtp_gate2, impl_->d_mtp_gate2, true);
  const bool squeeze_attn_i4 = int4_weights && []() {
    const char *e = std::getenv("XEN_HY41_DFLY_SQUEEZE_ATTN_I4");
    return !e || !*e || (std::string_view(e) != "0" && std::string_view(e) != "off" && std::string_view(e) != "false");
  }();
  const bool squeeze_bf16_i4 = int4_weights && []() {
    const char *e = std::getenv("XEN_HY41_DFLY_SQUEEZE_BF16_I4");
    return !e || !*e || (std::string_view(e) != "0" && std::string_view(e) != "off" && std::string_view(e) != "false");
  }();
  impl_->stats.squeeze_int4 = squeeze_attn_i4;

  impl_->load_bf16_lin(sf, pfx + "mtp_fusion.eh_proj.weight", H, 2 * H, impl_->mtp_eh_proj, true,
                       /*pack_vnni=*/true, /*keep_host=*/true, /*allow_int4=*/squeeze_bf16_i4);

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

    impl_->load_bf16_lin(sf, lp + "self_attn.q_a_proj.weight", ql, H, L.q_a_proj, true,
                         /*pack_vnni=*/true, /*keep_host=*/false, /*allow_int4=*/squeeze_bf16_i4);
    impl_->load_bf16_lin(sf, lp + "self_attn.kv_a_proj_with_mqa.weight", ldim, H, L.kv_a_proj, true,
                         /*pack_vnni=*/true, /*keep_host=*/false, /*allow_int4=*/squeeze_bf16_i4);
    if (cpu_mode) {
      impl_->load_bf16_lin(sf, lp + "self_attn.kv_b_proj.weight", nh * (qkn + vd), kvl, L.kv_b_proj, false, /*pack_vnni=*/false);
    } else {
      // Tier A2 (bit-exact, -30 MiB): single read of kv_b_proj -> split into transposed W_kc (30 MiB) + compact W_vc (40 MiB),
      // eliminating the duplicate 30 MiB W_kc copy previously uploaded inside full kv_b_proj!
      const auto &ke = sf.at(lp + "self_attn.kv_b_proj.weight");
      if (ke.shape.size() != 2 || ke.shape[0] != nh * (qkn + vd) || ke.shape[1] != kvl)
        dfail("BF16 linear shape mismatch for " + lp + "self_attn.kv_b_proj.weight");
      auto kvb_u16 = sf.read_bf16_u16(lp + "self_attn.kv_b_proj.weight");
      ++impl_->stats.bf16_tensors;
      std::vector<uint16_t> wkc_t(static_cast<size_t>(nh) * kvl * qkn);
      std::vector<uint16_t> wvc_c(static_cast<size_t>(nh) * vd * kvl);
      const int kvb_h_stride = (qkn + vd) * kvl;
      for (int hi = 0; hi < nh; ++hi) {
        const uint16_t *src_h = kvb_u16.data() + static_cast<size_t>(hi) * kvb_h_stride;
        uint16_t *dst_kc = wkc_t.data() + static_cast<size_t>(hi) * kvl * qkn;
        for (int d = 0; d < qkn; ++d) {
          for (int col = 0; col < kvl; ++col) {
            dst_kc[static_cast<size_t>(col) * qkn + d] = src_h[static_cast<size_t>(d) * kvl + col];
          }
        }
        uint16_t *dst_vc = wvc_c.data() + static_cast<size_t>(hi) * vd * kvl;
        std::memcpy(dst_vc, src_h + static_cast<size_t>(qkn) * kvl, static_cast<size_t>(vd) * kvl * sizeof(uint16_t));
      }
      const bool use_q8_kvb = dfly_env_flag_on("XEN_HY41_DFLY_Q8_KVB", int4_weights);
      if (use_q8_kvb && (kvl % 32) == 0 && (qkn % 32) == 0 && (vd % 16) == 0 && (c.qk_rope_head_dim % 16) == 0) {
        impl_->pack_and_upload_q8_vnni_from_bf16(nh * kvl, qkn, wkc_t.data(), L.d_wkc_q8_w, L.d_wkc_q8_sc);
        impl_->pack_and_upload_q8_vnni_from_bf16(nh * vd, kvl, wvc_c.data(), L.d_wvc_q8_w, L.d_wvc_q8_sc);
      } else {
        L.d_wkc_t = impl_->alloc_gpu<bf16>(wkc_t.size());
        L.d_wvc = impl_->alloc_gpu<bf16>(wvc_c.size());
        impl_->gpu_q->memcpy(L.d_wkc_t, wkc_t.data(), wkc_t.size() * sizeof(uint16_t));
        impl_->gpu_q->memcpy(L.d_wvc, wvc_c.data(), wvc_c.size() * sizeof(uint16_t));
        impl_->gpu_q->wait();
      }
    }

    impl_->load_fp8_lin(sf, lp + "self_attn.q_b_proj", nh * qkd, ql, L.q_b_proj, /*allow_int4=*/squeeze_attn_i4);
    impl_->load_fp8_lin(sf, lp + "self_attn.linear_gate", nh * vd, H, L.linear_gate, /*allow_int4=*/squeeze_attn_i4);
    impl_->load_fp8_lin(sf, lp + "self_attn.o_proj", H, nh * vd, L.o_proj, /*allow_int4=*/squeeze_attn_i4);
    impl_->load_fp8_lin(sf, lp + "mlp.gate_proj", I, H, L.mlp_gate, /*allow_int4=*/true);
    impl_->load_fp8_lin(sf, lp + "mlp.up_proj", I, H, L.mlp_up, /*allow_int4=*/true);
    impl_->load_fp8_lin(sf, lp + "mlp.down_proj", H, I, L.mlp_down, /*allow_int4=*/true);
  }

  // 3. Final norm + lm_head (Tier B: alias target Card-0 Q8_G32 VNNI lm_head on TP=1 if provenance & 64-row cosine verified!)
  impl_->load_f32_vec(sf, pfx + "final_norm.weight", H, impl_->h_final_norm, impl_->d_final_norm, true);
  bool did_share_lm = false;
  if (!cpu_mode && shared_lm_head != nullptr && shared_lm_head->d_vnni_w != nullptr &&
      shared_lm_head->d_vnni_sc_u16 != nullptr && shared_lm_head->vocab == V && shared_lm_head->hidden == H &&
      probe_can_share_base_lm_head(pack_dir, shared_lm_head->h_ref_rows_bf16, shared_lm_head->h_ref_n_rows, V, H)) {
    impl_->lm_head.n = V;
    impl_->lm_head.k = H;
    // Non-owning external pointers (NOT pushed to impl_->gpu_ptrs; target CardWeights outlives Hy41Dfly21Drafter!)
    impl_->lm_head.d_vnni_w = const_cast<int8_t *>(shared_lm_head->d_vnni_w);
    impl_->lm_head.d_vnni_sc = reinterpret_cast<bf16 *>(const_cast<uint16_t *>(shared_lm_head->d_vnni_sc_u16));
    impl_->stats.shared_lm_head = true;
    did_share_lm = true;
  }
  if (!did_share_lm) {
    impl_->load_fp8_lin(sf, pfx + "lm_head", V, H, impl_->lm_head, /*allow_int4=*/true);
  }

  // 4. Logit correction (INT4-g128) + Confidence head (also uploaded to GPU for zero-D2H LC!)
  float *dummy = nullptr;
  const std::string lcp = pfx + "logit_correction.";
  impl_->load_f32_vec(sf, lcp + "hidden_norm.weight", H, impl_->lc_hnorm, impl_->d_lc_hnorm, true);
  impl_->load_f32_vec(sf, lcp + "embed_norm.weight", H, impl_->lc_enorm, impl_->d_lc_enorm, true);
  impl_->load_f32_vec(sf, lcp + "slot_scale", c.lc_num_slots, impl_->lc_slot_scale, dummy, false);
  impl_->load_int4_lin(sf, lcp + "gate_proj", c.lc_intermediate_size, 2 * H, impl_->lc_gate);
  impl_->load_int4_lin(sf, lcp + "up_proj", c.lc_intermediate_size, 2 * H, impl_->lc_up);
  impl_->load_int4_lin(sf, lcp + "down_proj", c.lc_rank, c.lc_intermediate_size, impl_->lc_down);
  impl_->load_int4_lin(sf, lcp + "out_proj", V, c.lc_rank, impl_->lc_out);

  impl_->load_f32_vec(sf, pfx + "confidence_head.proj.weight", H + c.lc_rank, impl_->conf_w, impl_->d_conf_w, true);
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
    impl_->d_am_v = impl_->alloc_gpu<float>(256);
    impl_->d_am_i = impl_->alloc_gpu<int32_t>(256);
    impl_->d_lc_noise = impl_->alloc_gpu<LcStepNoise>(1);
    impl_->d_lc_out = impl_->alloc_gpu<LcStepOut>(1);
    impl_->d_am_out = impl_->d_lc_out->tok;
    impl_->d_am_out_v = impl_->d_lc_out->val;
    impl_->d_conf_out = &impl_->d_lc_out->clog;
    impl_->h_lc_noise = impl_->alloc_host_pinned<LcStepNoise>(1);
    impl_->h_lc_out = impl_->alloc_host_pinned<LcStepOut>(1);
    impl_->d_lc_noise_all = impl_->alloc_gpu<LcStepNoise>(7);
    impl_->d_lc_all = impl_->alloc_gpu<LcStepOut>(7);
    impl_->h_lc_noise_all = impl_->alloc_host_pinned<LcStepNoise>(7);
    impl_->h_lc_all = impl_->alloc_host_pinned<LcStepOut>(7);
    impl_->h_anchor_emb = impl_->alloc_host_pinned<bf16>(static_cast<size_t>(H));
    impl_->h_prev_emb = impl_->alloc_host_pinned<bf16>(static_cast<size_t>(H));
    impl_->h_meta_4 = impl_->alloc_host_pinned<int32_t>(4);
    impl_->d_meta = impl_->alloc_gpu<int32_t>(4);
    impl_->d_anchor_emb = impl_->alloc_gpu<bf16>(static_cast<size_t>(H));
    impl_->d_mask_emb = impl_->alloc_gpu<bf16>(static_cast<size_t>(H));
    impl_->d_h_tgt_scratch = impl_->alloc_gpu<bf16>(static_cast<size_t>(H));
    impl_->d_mtp_cat = impl_->alloc_gpu<float>(static_cast<size_t>(2 * H));
    impl_->d_mtp_f = impl_->alloc_gpu<float>(static_cast<size_t>(H));
    impl_->d_prev_emb = impl_->alloc_gpu<bf16>(static_cast<size_t>(H));
  }

  // Opt-in DBlaze V4 Causal Tail Corrector auto-detection (100% stock/V3 fallback when absent or disabled).
  const char *v4_env = std::getenv("XEN_HY41_DFLY_V4_TAIL");
  const bool v4_allowed = (!v4_env || !*v4_env || std::atoi(v4_env) != 0);
  if (v4_allowed) {
    const std::string v4_path = resolve_hy41_tail_v4_path(pack_dir);
    if (!v4_path.empty()) {
      auto tcfg = dspine2::CausalTailConfig::hy41_v4();
      tcfg.hidden_size = impl_->cfg.hidden_size;
      tcfg.block_proposals = impl_->cfg.lc_num_slots;
      tcfg.rms_norm_eps = impl_->cfg.rms_norm_eps;
      impl_->v4_tail = std::make_unique<Hy41CausalTailV4>(impl_->gpu_q, v4_path, tcfg, cpu_mode);
      impl_->stats.has_v4_tail = true;
      impl_->stats.v4_tail_gpu_bytes = impl_->v4_tail->stats().gpu_bytes;
      impl_->stats.gpu_bytes += impl_->stats.v4_tail_gpu_bytes;
      if (!cpu_mode) {
        const int n_tiles = (V + 1023) / 1024;
        const size_t n_slots_sz = static_cast<size_t>(std::max(c.lc_num_slots, 7));
        const size_t k_cand_sz = static_cast<size_t>(std::max(tcfg.k_cand, 256));
        impl_->d_v4_in = impl_->alloc_gpu<Hy41TailGraphIn>(1);
        impl_->h_v4_in = impl_->alloc_host_pinned<Hy41TailGraphIn>(1);
        impl_->d_v4_out = impl_->alloc_gpu<Hy41TailGraphOut>(1);
        impl_->h_v4_out = impl_->alloc_host_pinned<Hy41TailGraphOut>(1);
        impl_->d_v4_cand_ids = impl_->alloc_gpu<int32_t>(n_slots_sz * k_cand_sz);
        impl_->d_v4_tile_ids = impl_->alloc_gpu<int32_t>(n_slots_sz * static_cast<size_t>(n_tiles) * 8u);
        impl_->d_v4_tile_vals = impl_->alloc_gpu<float>(n_slots_sz * static_cast<size_t>(n_tiles) * 8u);
      }
    }
  }
  impl_->stats.load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Hy41Dfly21Drafter::~Hy41Dfly21Drafter() = default;

const Dfly21Config &Hy41Dfly21Drafter::config() const { return impl_->cfg; }
const Dfly21Stats &Hy41Dfly21Drafter::stats() const { return impl_->stats; }
bool Hy41Dfly21Drafter::has_v4_causal_tail() const { return impl_->v4_tail != nullptr; }

void Hy41Dfly21Drafter::init_gpu_kv_ring(int slots, int ring_cap) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (impl_->stats.cpu_mode || !impl_->gpu_q) return;
  if (slots <= 0 || ring_cap < kRingSink + kRingMargin + 16) dfail("invalid init_gpu_kv_ring dimensions");
  if (impl_->d_ring_all != nullptr) return;
  impl_->ring_slots = slots;
  impl_->ring_cap = ring_cap;
  const size_t total = static_cast<size_t>(slots) * 5u * static_cast<size_t>(ring_cap) *
                       static_cast<size_t>(impl_->cfg.latent_dim());
  impl_->d_ring_all = impl_->alloc_gpu<bf16>(total);
  impl_->d_ring_part = impl_->alloc_gpu<float>(static_cast<size_t>(impl_->cfg.block_size) * static_cast<size_t>(impl_->cfg.num_heads) *
                                               kRingSplits * kRingPart);
  impl_->gpu_q->memset(impl_->d_ring_all, 0, total * sizeof(bf16)).wait();
}

int Hy41Dfly21Drafter::gpu_kv_ring_cap() const { return impl_->ring_cap; }

void Hy41Dfly21Drafter::append_gpu_kv_ring(int rows, const int32_t *d_slots, const int32_t *d_pos,
                                           float *const dfly_lat_dev[5], const int32_t *d_tree_path, int src_rows) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (impl_->stats.cpu_mode || !impl_->gpu_q || !impl_->d_ring_all || rows <= 0) return;
  gpu_ring_append(*impl_->gpu_q, rows, impl_->ring_slots, impl_->ring_cap, impl_->cfg.latent_dim(),
                  d_slots, d_pos, dfly_lat_dev[0], dfly_lat_dev[1], dfly_lat_dev[2], dfly_lat_dev[3],
                  dfly_lat_dev[4], impl_->d_ring_all, d_tree_path, src_rows);
}

void Hy41Dfly21Drafter::save_kv_ring_slot(int slot, std::vector<uint16_t> &out_bf16) const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (impl_->stats.cpu_mode || !impl_->gpu_q || !impl_->d_ring_all || slot < 0 || slot >= impl_->ring_slots) {
    out_bf16.clear();
    return;
  }
  const size_t elems = 5u * static_cast<size_t>(impl_->ring_cap) * static_cast<size_t>(impl_->cfg.latent_dim());
  out_bf16.resize(elems);
  impl_->gpu_q->memcpy(out_bf16.data(), impl_->d_ring_all + static_cast<size_t>(slot) * elems, elems * sizeof(uint16_t)).wait();
}

void Hy41Dfly21Drafter::restore_kv_ring_slot(int slot, const std::vector<uint16_t> &in_bf16) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (impl_->stats.cpu_mode || !impl_->gpu_q || !impl_->d_ring_all || slot < 0 || slot >= impl_->ring_slots) return;
  const size_t elems = 5u * static_cast<size_t>(impl_->ring_cap) * static_cast<size_t>(impl_->cfg.latent_dim());
  if (in_bf16.size() != elems) return;
  impl_->gpu_q->memcpy(impl_->d_ring_all + static_cast<size_t>(slot) * elems, in_bf16.data(), elems * sizeof(uint16_t)).wait();
}

void Hy41Dfly21Drafter::fork_kv_ring_slot(int dst, int src) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (impl_->stats.cpu_mode || !impl_->gpu_q || !impl_->d_ring_all) return;
  if (dst < 0 || dst >= impl_->ring_slots || src < 0 || src >= impl_->ring_slots || dst == src) return;
  const size_t elems = 5u * static_cast<size_t>(impl_->ring_cap) * static_cast<size_t>(impl_->cfg.latent_dim());
  impl_->gpu_q->memcpy(impl_->d_ring_all + static_cast<size_t>(dst) * elems,
                       impl_->d_ring_all + static_cast<size_t>(src) * elems, elems * sizeof(uint16_t)).wait();
}

void Hy41Dfly21Drafter::set_noise(int slot, uint64_t key, uint64_t pos, float inv_t) {
  if (slot < 0) return;
  if (static_cast<size_t>(slot) >= impl_->slot_noise.size()) {
    impl_->slot_noise.resize(static_cast<size_t>(slot) + 1u);
  }
  auto &sn = impl_->slot_noise[static_cast<size_t>(slot)];
  sn.key = key;
  sn.pos = pos;
  sn.inv_t = inv_t;
  sn.coupled = (inv_t > 0.0f);
}

bool Hy41Dfly21Drafter::draft_block_resident_gpu(int slot, int32_t anchor_tok, int block_pos0, int ctx_len,
                                                 const uint16_t *d_h_tgt_bf16, const uint16_t *embed_host_bf16,
                                                 int vocab_size, int max_steps, float conf_cut, bool use_graph,
                                                 Dfly21DraftOutput &out, double &draft_ms, std::string &err,
                                                 const uint16_t *d_embed_bf16) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  try {
    if (impl_->stats.cpu_mode || !impl_->gpu_q || !impl_->d_ring_all) {
      err = "resident GPU KV ring not initialized";
      return false;
    }
    if (slot < 0 || slot >= impl_->ring_slots || !d_h_tgt_bf16 || !embed_host_bf16 || ctx_len <= 0 || block_pos0 < 0) {
      err = "invalid arguments to draft_block_resident_gpu";
      return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    impl_->run_resident_gpu(slot, anchor_tok, block_pos0, ctx_len, d_h_tgt_bf16, embed_host_bf16, vocab_size,
                            max_steps, conf_cut, use_graph, out, d_embed_bf16);
    draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
}

bool Hy41Dfly21Drafter::draft_block(int32_t anchor_tok, int block_pos0, const float *h_target_final_f32,
                                    const Dfly21ContextView &ctx, const EmbedLookupFn &embed_lookup,
                                    Dfly21DraftOutput &out, double &draft_ms, std::string &err,
                                    bool want_full_logits, bool want_taps) {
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
      impl_->run_gpu(anchor_tok, block_pos0, h_target_final_f32, ctx, embed_lookup, out, want_full_logits, want_taps);
    }
    draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
}

}  // namespace xenithium::arch::hy41
