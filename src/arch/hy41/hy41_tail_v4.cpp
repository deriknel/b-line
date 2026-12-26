// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5.7 Hy4.1 DBlaze V4 L2-Resident Causal Tail Corrector (17.5 MiB INT4-g128).
// Implements exact CPU reference, safetensors INT4-g128/BF16 loader, and Battlemage ESIMD kernels
// (GRF=128, 0 spills, iGPU .st.uc guard, compact <= 160 B kernel args).
#include "xenithium/arch/hy41/hy41_tail_v4.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/gumbel.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace xenithium::arch::hy41 {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

inline float bf16_u16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16_u16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(f));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float silu_f32(float x) {
  return x / (1.0f + std::exp(-x));
}

void rmsnorm_f32(const float *x, const float *w, int n, float eps, float *out) {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) {
    const double v = static_cast<double>(x[i]);
    ss += v * v;
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps)));
  for (int i = 0; i < n; ++i) {
    out[i] = x[i] * inv * (w ? w[i] : 1.0f);
  }
}

void matvec_tail_host(const TailLinearHost &m, const float *x, float *y) {
  const int R = m.out_rows;
  const int C = m.in_cols;
  if (!m.f32.empty()) {
    for (int r = 0; r < R; ++r) {
      const float *wr = m.f32.data() + static_cast<size_t>(r) * static_cast<size_t>(C);
      double acc = 0.0;
      for (int c = 0; c < C; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
      y[r] = static_cast<float>(acc);
    }
    return;
  }
  if (!m.is_int4 || m.packed.empty() || m.scales.empty()) {
    std::fill(y, y + R, 0.0f);
    return;
  }
  const int gs = m.group_size > 0 ? m.group_size : 128;
  const int c_u32 = C / 8;
  const int n_grp = C / gs;
  for (int r = 0; r < R; ++r) {
    const int32_t *pr = m.packed.data() + static_cast<size_t>(r) * static_cast<size_t>(c_u32);
    const uint16_t *sr = m.scales.data() + static_cast<size_t>(r) * static_cast<size_t>(n_grp);
    double acc = 0.0;
    for (int g = 0; g < n_grp; ++g) {
      const float sc = bf16_u16_to_f32(sr[g]);
      const int c0 = g * gs;
      const int u0 = c0 / 8;
      const int u1 = (c0 + gs) / 8;
      double gsum = 0.0;
      for (int u = u0; u < u1; ++u) {
        const uint32_t pk = static_cast<uint32_t>(pr[u]);
        const int base = u * 8;
        for (int b = 0; b < 8; ++b) {
          const int q = static_cast<int>((pk >> (b * 4)) & 0xFu) - 8;
          gsum += static_cast<double>(q) * static_cast<double>(x[base + b]);
        }
      }
      acc += gsum * static_cast<double>(sc);
    }
    y[r] = static_cast<float>(acc);
  }
}

inline bool tail_env_flag_on(const char *name, bool def_val) {
  const char *v = std::getenv(name);
  if (!v || !*v) return def_val;
  return std::atoi(v) != 0;
}

inline bool tail_stream_l2(const sycl::queue &q) {
  static const bool env_on = tail_env_flag_on("XEN_HY41_ST_UC", true);
  return env_on && !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
}

template <typename Fn>
decltype(auto) tail_dispatch_stream(const sycl::queue &q, Fn &&fn) {
  if (tail_stream_l2(q)) return fn(std::true_type{});
  return fn(std::false_type{});
}

// Xe2 BMG-G31 `.st.ca` (L1::streaming, L2::cached): avoids L1D thrashing while keeping <=18 MiB V4 tail weights 100% L2-hot across steps k=0..4!
template <typename T, int N, bool StreamL2>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> tail_load(const T *ptr) {
  if constexpr (StreamL2) {
    return esimd::block_load<T, N>(ptr, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                                          esimd::cache_hint_L2<esimd::cache_hint::cached>,
                                                          esimd::alignment<16>});
  } else {
    return esimd::block_load<T, N>(ptr);
  }
}

struct TailTopK1Args {
  const float *logits;
  int32_t *tile_ids;
  float *tile_vals;
  int vocab_size;
  int n_tiles;
};

struct TailTopK2Args {
  const int32_t *tile_ids;
  const float *tile_vals;
  int32_t *cand_ids;
  int n_cands_in;
  int k_cand;
};

struct TailTripleNormArgs {
  const bf16 *h_base;
  const bf16 *embed_tbl;
  const bf16 *lm_tbl;
  const float *h_norm;
  const float *e_norm;
  const float *l_norm;
  const int32_t *cur_tok;
  float *cat_out;
  int H;
  int vocab_size;
  float eps;
};

struct TailGateUpArgs {
  const float *cat_in;
  const uint32_t *g_pk;
  const bf16 *g_sc;
  const uint32_t *u_pk;
  const bf16 *u_sc;
  float *mid_out;
  int I_t;
  int K;
};

struct TailDownNormArgs {
  const float *mid_in;
  const uint32_t *d_pk;
  const bf16 *d_sc;
  const bf16 *h_base;
  const float *pfx_norm;
  float *m_out;
  float *pfx_in_out;
  int H;
  int I_t;
  float eps;
};

struct TailPfxQkvArgs {
  const float *pfx_in;
  const uint32_t *q_pk;
  const bf16 *q_sc;
  const uint32_t *k_pk;
  const bf16 *k_sc;
  const uint32_t *v_pk;
  const bf16 *v_sc;
  float *q_out;
  float *k_ring;
  float *v_ring;
  int D_pfx;
  int H;
  int step;
  int max_steps;
};

struct TailPfxAttnOutArgs {
  const float *q_cur;
  const float *k_ring;
  const float *v_ring;
  const uint32_t *o_pk;
  const bf16 *o_sc;
  const float *m_in;
  float *attn_tmp;
  bf16 *h_final;
  int NH;
  int HD;
  int D_pfx;
  int H;
  int step;
  int max_steps;
};

struct TailGatherSampleArgs {
  const bf16 *h_final;
  const bf16 *lm_tbl;
  const int32_t *cand_ids;
  float *scores_out;
  int32_t *cur_tok;
  int32_t *out_tok;
  int32_t *out_top4_ids;
  float *out_top4_vals;
  uint64_t gumbel_key;
  uint64_t gumbel_pos;
  float inv_t;
  int H;
  int k_cand;
  int vocab_size;
};

static_assert(sizeof(TailTopK1Args) <= 160);
static_assert(sizeof(TailTopK2Args) <= 160);
static_assert(sizeof(TailTripleNormArgs) <= 160);
static_assert(sizeof(TailGateUpArgs) <= 160);
static_assert(sizeof(TailDownNormArgs) <= 160);
static_assert(sizeof(TailPfxQkvArgs) <= 160);
static_assert(sizeof(TailPfxAttnOutArgs) <= 160);
static_assert(sizeof(TailGatherSampleArgs) <= 160);

struct TailTripleNormViewArgs {
  const float *h_base_f32;
  const bf16 *embed_tbl;
  Hy41TailLmHeadView lm;
  const float *h_norm;
  const float *e_norm;
  const float *l_norm;
  const Hy41TailGraphIn *in_ptr;
  const int32_t *cur_tok;
  float *cat_out;
  int H;
  int step;
  float eps;
};

struct TailDownNormF32Args {
  const float *mid_in;
  const uint32_t *d_pk;
  const bf16 *d_sc;
  const float *h_base_f32;
  const float *pfx_norm;
  float *m_out;
  float *pfx_in_out;
  int H;
  int I_t;
  float eps;
};

struct TailGatherViewArgs {
  const bf16 *h_final;
  Hy41TailLmHeadView lm;
  const int32_t *cand_ids;
  float *scores_out;
  int H;
  int k_cand;
};

struct TailPickTop4GraphArgs {
  const int32_t *cand_ids;
  const float *scores_in;
  const Hy41TailGraphIn *in_ptr;
  int32_t *cur_tok;
  Hy41TailGraphOut *out_ptr;
  int k_cand;
  int step;
};

static_assert(sizeof(TailTripleNormViewArgs) <= 160);
static_assert(sizeof(TailDownNormF32Args) <= 160);
static_assert(sizeof(TailGatherViewArgs) <= 160);
static_assert(sizeof(TailPickTop4GraphArgs) <= 160);

struct Hy41TailVocabTopK1K;
struct Hy41TailTripleNormViewK;
template <bool StreamL2> struct Hy41TailInt4DownNormF32K;
template <bool StreamL2> struct Hy41TailGatherDotViewK;
struct Hy41TailPickTop4GraphK;

struct TailDownDeltaL2Args {
  const float *mid_in;
  const uint32_t *d_pk;
  const bf16 *d_sc;
  const float *h_base_f32;
  float *down_delta_out;
  float *m_out;
  int H;
  int ng;
  int pk_cols;
};

struct TailGateUpL2Args {
  const float *cat_in;
  const uint32_t *g_pk;
  const bf16 *g_sc;
  const uint32_t *u_pk;
  const bf16 *u_sc;
  float *mid_out;
  int I_t;
  int ng;
  int pk_cols;
};

struct TailPfxQkvL2Args {
  const float *pfx_in;
  const uint32_t *q_pk;
  const bf16 *q_sc;
  const uint32_t *k_pk;
  const bf16 *k_sc;
  const uint32_t *v_pk;
  const bf16 *v_sc;
  float *q_out;
  float *k_ring;
  float *v_ring;
  int D_pfx;
  int ng;
  int pk_cols;
  int step;
};

struct TailPfxAttn1WgArgs {
  const float *q_cur;
  const float *k_ring;
  const float *v_ring;
  float *attn_out;
  int NH;
  int HD;
  int D_pfx;
  int step;
};

struct TailPfxODeltaL2Args {
  const float *attn_in;
  const uint32_t *o_pk;
  const bf16 *o_sc;
  const float *down_delta_in;
  bf16 *delta_h_out;
  int H;
  int ng;
  int pk_cols;
};

struct TailGatherAddArgs {
  const bf16 *delta_h;
  Hy41TailLmHeadView lm;
  const int32_t *cand_ids;
  const float *v3_logits;
  float *scores_out;
  int H;
  int k_cand;
};

static_assert(sizeof(TailDownDeltaL2Args) <= 160);
static_assert(sizeof(TailGateUpL2Args) <= 160);
static_assert(sizeof(TailPfxQkvL2Args) <= 160);
static_assert(sizeof(TailPfxAttn1WgArgs) <= 160);
static_assert(sizeof(TailPfxODeltaL2Args) <= 160);
static_assert(sizeof(TailGatherAddArgs) <= 160);

struct Hy41TailTripleNorm16K;
template <bool StreamL2> struct Hy41TailGateUpSwiGluL2K;
template <bool StreamL2> struct Hy41TailDownDeltaL2K;
struct Hy41TailPfxNorm16K;
template <bool StreamL2> struct Hy41TailPfxQkvL2K;
struct Hy41TailPfxAttn1WgK;
template <bool StreamL2> struct Hy41TailPfxODeltaL2K;
template <bool StreamL2> struct Hy41TailGatherAdd16K;
struct Hy41TailVocabTopK2K;
struct Hy41TailTripleNormK;
template <bool StreamL2> struct Hy41TailInt4GateUpSwiGluK;
template <bool StreamL2> struct Hy41TailInt4DownNormK;
template <bool StreamL2> struct Hy41TailPfxQkvK;
struct Hy41TailPfxNormK;
template <bool StreamL2> struct Hy41TailPfxOutK;
template <bool StreamL2> struct Hy41TailGatherDotK;
struct Hy41TailPickTop4K;

template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline float tail_int4_g128_dot_row(
    const uint32_t *pk_row, const bf16 *sc_row, const float *x, int K) {
  const int n_grp = K >> 7;
  esimd::simd<float, 8> acc = 0.0f;
  for (int g = 0; g < n_grp; ++g) {
    const float sc = static_cast<float>(sc_row[g]);
    const uint32_t *gp = pk_row + static_cast<size_t>(g) * 16u;
    const float *xp = x + static_cast<size_t>(g) * 128u;
    const esimd::simd<uint32_t, 16> pk = tail_load<uint32_t, 16, StreamL2>(gp);
    esimd::simd<float, 8> gsum = 0.0f;
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
      const uint32_t w = pk[u];
      const esimd::simd<float, 8> xv = esimd::block_load<float, 8>(xp + u * 8);
      esimd::simd<int32_t, 8> qv;
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        qv[b] = static_cast<int32_t>((w >> (b * 4)) & 0xFu) - 8;
      }
      gsum += esimd::convert<float>(qv) * xv;
    }
    acc += gsum * sc;
  }
  return esimd::reduce<float>(acc, std::plus<>{});
}

struct TailStore {
  std::vector<model::ShardInfo> shards_vec;
  std::unordered_map<std::string, model::TensorInfo> by_name;

  static TailStore open(const std::string &path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    TailStore st;
    if (fs::is_regular_file(path, ec)) {
      model::ShardInfo si;
      auto ts = model::read_safetensors_header(path, &si);
      st.shards_vec.push_back(std::move(si));
      for (auto &t : ts) {
        t.shard = 0;
        st.by_name.emplace(t.name, std::move(t));
      }
      return st;
    }
    const auto ck = model::Checkpoint::open(path, false);
    st.shards_vec = ck.shards();
    for (const auto &t : ck.tensors()) st.by_name.emplace(t.name, t);
    return st;
  }

  const std::vector<model::ShardInfo> &shards() const { return shards_vec; }
  const model::TensorInfo *find(const std::string &name) const {
    const auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : &it->second;
  }
};

std::vector<uint8_t> read_ck_tensor_bytes(const TailStore &ck, const model::TensorInfo &ti) {
  std::vector<uint8_t> buf(ti.bytes);
  std::ifstream f(ck.shards().at(ti.shard).path, std::ios::binary);
  if (!f) throw std::runtime_error("hy41_tail_v4: cannot open " + ck.shards().at(ti.shard).path);
  f.seekg(static_cast<std::streamoff>(ti.offset));
  f.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(ti.bytes));
  if (!f) throw std::runtime_error("hy41_tail_v4: short read for " + ti.name);
  return buf;
}

std::vector<float> read_ck_vec_f32(const TailStore &ck, const model::TensorInfo &ti) {
  const auto raw = read_ck_tensor_bytes(ck, ti);
  std::vector<float> out;
  if (ti.dtype == model::DType::bf16) {
    const size_t n = raw.size() / 2u;
    out.resize(n);
    const auto *src = reinterpret_cast<const uint16_t *>(raw.data());
    for (size_t i = 0; i < n; ++i) out[i] = bf16_u16_to_f32(src[i]);
  } else if (ti.dtype == model::DType::f32) {
    const size_t n = raw.size() / 4u;
    out.resize(n);
    std::memcpy(out.data(), raw.data(), raw.size());
  } else {
    throw std::runtime_error("hy41_tail_v4: unsupported norm dtype for " + ti.name);
  }
  return out;
}

void quantize_f32_to_int4_g128(const std::vector<float> &f32, int rows, int cols,
                               int group_size, TailLinearHost &out) {
  out.out_rows = rows;
  out.in_cols = cols;
  out.group_size = group_size;
  out.is_int4 = true;
  const int c_u32 = cols / 8;
  const int n_grp = cols / group_size;
  out.packed.assign(static_cast<size_t>(rows) * static_cast<size_t>(c_u32), 0);
  out.scales.assign(static_cast<size_t>(rows) * static_cast<size_t>(n_grp), 0);
  for (int r = 0; r < rows; ++r) {
    const float *wr = f32.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
    int32_t *pr = out.packed.data() + static_cast<size_t>(r) * static_cast<size_t>(c_u32);
    uint16_t *sr = out.scales.data() + static_cast<size_t>(r) * static_cast<size_t>(n_grp);
    for (int g = 0; g < n_grp; ++g) {
      const int c0 = g * group_size;
      float amax = 0.0f;
      for (int c = c0; c < c0 + group_size; ++c) amax = std::max(amax, std::fabs(wr[c]));
      const float sc = amax > 0.0f ? (amax / 7.0f) : 1.0f;
      const uint16_t sc_bf = f32_to_bf16_u16(sc);
      const float sc_q = bf16_u16_to_f32(sc_bf);
      sr[g] = sc_bf;
      const float inv = sc_q > 0.0f ? (1.0f / sc_q) : 0.0f;
      for (int u = c0 / 8; u < (c0 + group_size) / 8; ++u) {
        uint32_t pk = 0;
        for (int b = 0; b < 8; ++b) {
          int q = static_cast<int>(std::nearbyint(wr[u * 8 + b] * inv));
          q = std::clamp(q, -8, 7);
          pk |= static_cast<uint32_t>(q + 8) << (b * 4);
        }
        pr[u] = static_cast<int32_t>(pk);
      }
    }
  }
}

TailLinearHost load_tail_linear(const TailStore &ck, const std::string &base,
                                int expect_rows, int expect_cols, int gs,
                                int &int4_cnt, int &bf16_cnt) {
  TailLinearHost m;
  m.out_rows = expect_rows;
  m.in_cols = expect_cols;
  m.group_size = gs;
  const std::string pk_name = base + ".weight_packed";
  const std::string sc_name = base + ".weight_scale";
  const std::string wt_name = base + ".weight";
  if (const auto *tpk = ck.find(pk_name); tpk != nullptr) {
    const auto *tsc = ck.find(sc_name);
    if (!tsc) throw std::runtime_error("hy41_tail_v4: missing scale tensor " + sc_name);
    const auto rpk = read_ck_tensor_bytes(ck, *tpk);
    const auto rsc = read_ck_tensor_bytes(ck, *tsc);
    const size_t exp_u32 = static_cast<size_t>(expect_rows) * static_cast<size_t>(expect_cols / 8);
    const size_t exp_sc = static_cast<size_t>(expect_rows) * static_cast<size_t>(expect_cols / gs);
    if (rpk.size() != exp_u32 * 4u || rsc.size() != exp_sc * 2u) {
      throw std::runtime_error("hy41_tail_v4: INT4 shape mismatch for " + base);
    }
    m.is_int4 = true;
    m.packed.resize(exp_u32);
    m.scales.resize(exp_sc);
    std::memcpy(m.packed.data(), rpk.data(), rpk.size());
    std::memcpy(m.scales.data(), rsc.data(), rsc.size());
    int4_cnt += 1;
    return m;
  }
  const auto *twt = ck.find(wt_name);
  if (!twt) throw std::runtime_error("hy41_tail_v4: missing tensor " + wt_name + " (or " + pk_name + ")");
  m.f32 = read_ck_vec_f32(ck, *twt);
  if (m.f32.size() != static_cast<size_t>(expect_rows) * static_cast<size_t>(expect_cols)) {
    throw std::runtime_error("hy41_tail_v4: BF16/F32 shape mismatch for " + wt_name);
  }
  quantize_f32_to_int4_g128(m.f32, expect_rows, expect_cols, gs, m);
  bf16_cnt += 1;
  return m;
}

}  // namespace

void hy41_tail_v4_decode_lm_row_ref(const Hy41TailLmHeadView &lm, int32_t tok_id, int H, float *out_f32) {
  const int32_t safe_id = (tok_id >= 0 && tok_id < lm.vocab_size) ? tok_id : 0;
  if (lm.kind == TailLmKind::kBf16) {
    const uint16_t *row = reinterpret_cast<const uint16_t *>(lm.w) + static_cast<size_t>(safe_id) * static_cast<size_t>(H);
    for (int i = 0; i < H; ++i) out_f32[i] = bf16_u16_to_f32(row[i]);
  } else if (lm.kind == TailLmKind::kInt4Soa16) {
    const int tile = safe_id >> 4;
    const int lane = safe_id & 15;
    const int n_grp = H >> 7;
    const size_t base_blk = static_cast<size_t>(tile) * static_cast<size_t>(n_grp);
    const uint32_t *pk = reinterpret_cast<const uint32_t *>(lm.w);
    const uint16_t *sc = lm.sc;
    for (int g = 0; g < n_grp; ++g) {
      const size_t blk = base_blk + static_cast<size_t>(g);
      const float s = bf16_u16_to_f32(sc[blk * 16u + static_cast<size_t>(lane)]);
      const uint32_t *gp = pk + blk * 256u;
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t w_lo = gp[static_cast<size_t>(kb * 32 + lane)];
        const uint32_t w_hi = gp[static_cast<size_t>(kb * 32 + 16 + lane)];
        float *dst = out_f32 + g * 128 + kb * 16;
        for (int b = 0; b < 8; ++b) {
          dst[b] = static_cast<float>(static_cast<int>((w_lo >> (4 * b)) & 0xFu) - 8) * s;
          dst[8 + b] = static_cast<float>(static_cast<int>((w_hi >> (4 * b)) & 0xFu) - 8) * s;
        }
      }
    }
  } else if (lm.kind == TailLmKind::kQ8Vnni) {
    const int tile = safe_id >> 4;
    const int lane = safe_id & 15;
    const int ng = H >> 5;
    const size_t base_blk = static_cast<size_t>(tile) * static_cast<size_t>(ng);
    const int8_t *qw = reinterpret_cast<const int8_t *>(lm.w);
    const uint16_t *sc = lm.sc;
    for (int g = 0; g < ng; ++g) {
      const size_t blk = base_blk + static_cast<size_t>(g);
      const float s = bf16_u16_to_f32(sc[blk * 16u + static_cast<size_t>(lane)]);
      const int8_t *b0 = qw + blk * 512u + static_cast<size_t>(lane * 2);
      const int8_t *b1 = b0 + 256u;
      float *dst = out_f32 + g * 32;
      for (int kp = 0; kp < 8; ++kp) {
        dst[kp * 2 + 0] = static_cast<float>(b0[kp * 32 + 0]) * s;
        dst[kp * 2 + 1] = static_cast<float>(b0[kp * 32 + 1]) * s;
        dst[16 + kp * 2 + 0] = static_cast<float>(b1[kp * 32 + 0]) * s;
        dst[16 + kp * 2 + 1] = static_cast<float>(b1[kp * 32 + 1]) * s;
      }
    }
  } else {
    const int n_kb = (H + 127) >> 7;
    const uint8_t *qr = reinterpret_cast<const uint8_t *>(lm.w) + static_cast<size_t>(safe_id) * static_cast<size_t>(H);
    const uint16_t *sr = lm.sc + static_cast<size_t>(safe_id >> 7) * static_cast<size_t>(n_kb);
    for (int i = 0; i < H; ++i) {
      out_f32[i] = lm.lut[qr[i]] * bf16_u16_to_f32(sr[i >> 7]);
    }
  }
}

void hy41_tail_v4_vocab_topk_ref(const float *logits, int vocab_size, int k_cand, int32_t *out_ids) {
  if (!logits || !out_ids || vocab_size <= 0 || k_cand <= 0) return;
  const int k = std::min(k_cand, vocab_size);
  std::vector<int32_t> idx(static_cast<size_t>(vocab_size));
  std::iota(idx.begin(), idx.end(), 0);
  auto cmp = [&](int32_t a, int32_t b) {
    if (logits[a] != logits[b]) return logits[a] > logits[b];
    return a < b;
  };
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), cmp);
  for (int i = 0; i < k; ++i) out_ids[i] = idx[static_cast<size_t>(i)];
}

void hy41_tail_v4_forward_ref(
    const Hy41TailV4WeightsHost &w,
    int32_t anchor_tok,
    int steps,
    const float *h_raw_f32,
    const int32_t *cand_ids,
    const std::function<void(int32_t, float *)> &embed_lookup_f32,
    const std::function<void(int32_t, float *)> &lm_head_lookup_f32,
    const Hy41TailV4Noise &noise,
    Hy41TailV4Output &out,
    const float *e_in_last_f32,
    const float *u_spine_f32) {
  const auto &cfg = w.cfg;
  const int H = cfg.hidden_size;
  const int It = cfg.tail_intermediate_size;
  const int Dp = cfg.tail_pfx_dim;
  const int NH = cfg.tail_num_heads;
  const int HD = cfg.tail_head_dim;
  const int K = cfg.k_cand;
  if (steps <= 0 || steps > cfg.block_proposals) {
    throw std::invalid_argument("hy41_tail_v4_forward_ref: invalid steps");
  }
  if (NH * HD != Dp) throw std::invalid_argument("hy41_tail_v4_forward_ref: NH * HD != D_pfx");

  out.draft_tokens.assign(static_cast<size_t>(steps), 0);
  out.top4_cands.assign(static_cast<size_t>(steps), {});
  out.cand_scores.assign(static_cast<size_t>(steps) * static_cast<size_t>(K), 0.0f);

  std::vector<float> h_base(static_cast<size_t>(H));
  std::vector<float> emb_cur(static_cast<size_t>(H));
  std::vector<float> lm_cur(static_cast<size_t>(H));
  std::vector<float> cat(static_cast<size_t>(3 * H));
  std::vector<float> g_buf(static_cast<size_t>(It));
  std::vector<float> u_buf(static_cast<size_t>(It));
  std::vector<float> d_buf(static_cast<size_t>(H));
  std::vector<float> m_s(static_cast<size_t>(H));
  std::vector<float> pfx_in(static_cast<size_t>(H));
  std::vector<float> q_vec(static_cast<size_t>(Dp));
  std::vector<float> k_vec(static_cast<size_t>(Dp));
  std::vector<float> v_vec(static_cast<size_t>(Dp));
  std::vector<float> k_ring(static_cast<size_t>(steps) * static_cast<size_t>(Dp), 0.0f);
  std::vector<float> v_ring(static_cast<size_t>(steps) * static_cast<size_t>(Dp), 0.0f);
  std::vector<float> attn_out(static_cast<size_t>(Dp));
  std::vector<float> pfx_delta(static_cast<size_t>(H));
  std::vector<float> h_fin(static_cast<size_t>(H));
  std::vector<float> lm_cand(static_cast<size_t>(H));

  std::vector<float> innov_in, innov_mid, innov_d;
  if (cfg.use_innov && cfg.spine_dim > 0 && e_in_last_f32 && u_spine_f32) {
    innov_in.resize(static_cast<size_t>(H + cfg.spine_dim));
    innov_mid.resize(static_cast<size_t>(cfg.spine_dim));
    innov_d.resize(static_cast<size_t>(H));
  }

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  int32_t cur_tok = anchor_tok;

  for (int s = 0; s < steps; ++s) {
    const float *h_raw_s = h_raw_f32 + static_cast<size_t>(s) * static_cast<size_t>(H);
    embed_lookup_f32(cur_tok, emb_cur.data());
    lm_head_lookup_f32(cur_tok, lm_cur.data());

    std::memcpy(h_base.data(), h_raw_s, static_cast<size_t>(H) * sizeof(float));
    if (!innov_in.empty()) {
      std::vector<float> diff(static_cast<size_t>(H));
      const float *el = e_in_last_f32 + static_cast<size_t>(s) * static_cast<size_t>(H);
      for (int i = 0; i < H; ++i) diff[i] = emb_cur[i] - el[i];
      rmsnorm_f32(diff.data(), w.innov_norm.empty() ? nullptr : w.innov_norm.data(), H, cfg.rms_norm_eps, innov_in.data());
      rmsnorm_f32(u_spine_f32 + static_cast<size_t>(s) * static_cast<size_t>(cfg.spine_dim),
                  w.spine_norm.empty() ? nullptr : w.spine_norm.data(), cfg.spine_dim, cfg.rms_norm_eps,
                  innov_in.data() + H);
      matvec_tail_host(w.innov_down, innov_in.data(), innov_mid.data());
      for (int i = 0; i < cfg.spine_dim; ++i) innov_mid[i] = silu_f32(innov_mid[i]);
      matvec_tail_host(w.innov_up, innov_mid.data(), innov_d.data());
      for (int i = 0; i < H; ++i) h_base[i] += innov_d[i];
    }

    rmsnorm_f32(h_base.data(), w.h_norm.data(), H, cfg.rms_norm_eps, cat.data());
    rmsnorm_f32(emb_cur.data(), w.embed_norm.data(), H, cfg.rms_norm_eps, cat.data() + H);
    rmsnorm_f32(lm_cur.data(), w.lm_norm.data(), H, cfg.rms_norm_eps, cat.data() + 2 * H);

    matvec_tail_host(w.gate_proj, cat.data(), g_buf.data());
    matvec_tail_host(w.up_proj, cat.data(), u_buf.data());
    for (int i = 0; i < It; ++i) g_buf[i] = silu_f32(g_buf[i]) * u_buf[i];
    matvec_tail_host(w.down_proj, g_buf.data(), d_buf.data());
    for (int i = 0; i < H; ++i) m_s[i] = h_base[i] + d_buf[i];

    rmsnorm_f32(m_s.data(), w.pfx_norm.data(), H, cfg.rms_norm_eps, pfx_in.data());
    matvec_tail_host(w.pfx_q, pfx_in.data(), q_vec.data());
    matvec_tail_host(w.pfx_k, pfx_in.data(), k_vec.data());
    matvec_tail_host(w.pfx_v, pfx_in.data(), v_vec.data());
    std::memcpy(k_ring.data() + static_cast<size_t>(s) * static_cast<size_t>(Dp), k_vec.data(), static_cast<size_t>(Dp) * sizeof(float));
    std::memcpy(v_ring.data() + static_cast<size_t>(s) * static_cast<size_t>(Dp), v_vec.data(), static_cast<size_t>(Dp) * sizeof(float));

    for (int h = 0; h < NH; ++h) {
      const float slope = cfg.alibi_slope(h);
      const float *qh = q_vec.data() + h * HD;
      std::array<float, 16> sc_j{};
      float mx = -std::numeric_limits<float>::infinity();
      for (int j = 0; j <= s; ++j) {
        const float *kh = k_ring.data() + static_cast<size_t>(j) * static_cast<size_t>(Dp) + h * HD;
        double dot = 0.0;
        for (int d = 0; d < HD; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
        const float v = static_cast<float>(dot) * attn_scale + slope * static_cast<float>(s - j);
        sc_j[static_cast<size_t>(j)] = v;
        if (v > mx) mx = v;
      }
      double sum_w = 0.0;
      for (int j = 0; j <= s; ++j) {
        sc_j[static_cast<size_t>(j)] = std::exp(sc_j[static_cast<size_t>(j)] - mx);
        sum_w += sc_j[static_cast<size_t>(j)];
      }
      const float inv_w = static_cast<float>(1.0 / sum_w);
      float *oh = attn_out.data() + h * HD;
      std::fill(oh, oh + HD, 0.0f);
      for (int j = 0; j <= s; ++j) {
        const float wj = sc_j[static_cast<size_t>(j)] * inv_w;
        const float *vh = v_ring.data() + static_cast<size_t>(j) * static_cast<size_t>(Dp) + h * HD;
        for (int d = 0; d < HD; ++d) oh[d] += wj * vh[d];
      }
    }
    matvec_tail_host(w.pfx_o, attn_out.data(), pfx_delta.data());
    for (int i = 0; i < H; ++i) {
      h_fin[i] = bf16_u16_to_f32(f32_to_bf16_u16(m_s[i] + pfx_delta[i]));
    }

    const int32_t *cids_s = cand_ids + static_cast<size_t>(s) * static_cast<size_t>(K);
    float *sc_out_s = out.cand_scores.data() + static_cast<size_t>(s) * static_cast<size_t>(K);
    std::array<std::pair<int32_t, float>, 4> top4 = {
        std::make_pair(-1, -std::numeric_limits<float>::infinity()),
        std::make_pair(-1, -std::numeric_limits<float>::infinity()),
        std::make_pair(-1, -std::numeric_limits<float>::infinity()),
        std::make_pair(-1, -std::numeric_limits<float>::infinity()),
    };
    for (int k = 0; k < K; ++k) {
      const int32_t tid = cids_s[k];
      lm_head_lookup_f32(tid, lm_cand.data());
      double dot = 0.0;
      for (int i = 0; i < H; ++i) dot += static_cast<double>(h_fin[i]) * static_cast<double>(lm_cand[i]);
      const float logit = static_cast<float>(dot);
      sc_out_s[k] = logit;
      const float rank_v = (noise.inv_t > 0.0f)
                               ? (logit * noise.inv_t + util::gumbel(noise.key, noise.pos0 + static_cast<uint64_t>(s), tid))
                               : logit;
      for (int t = 0; t < 4; ++t) {
        if (rank_v > top4[static_cast<size_t>(t)].second ||
            (rank_v == top4[static_cast<size_t>(t)].second && (top4[static_cast<size_t>(t)].first < 0 || tid < top4[static_cast<size_t>(t)].first))) {
          for (int m = 3; m > t; --m) top4[static_cast<size_t>(m)] = top4[static_cast<size_t>(m - 1)];
          top4[static_cast<size_t>(t)] = {tid, rank_v};
          break;
        }
      }
    }
    out.top4_cands[static_cast<size_t>(s)] = top4;
    out.draft_tokens[static_cast<size_t>(s)] = top4[0].first;
    cur_tok = top4[0].first;
  }
}

std::string resolve_hy41_tail_v4_path(const std::string &pack_dir) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path base(pack_dir);
  for (const char *fn : {"dfly21_v4_tail.safetensors", "tail_corrector.safetensors"}) {
    const fs::path p = base / fn;
    if (fs::is_regular_file(p, ec)) return p.string();
  }
  const fs::path df = base / "dfly21.safetensors";
  if (fs::is_regular_file(df, ec)) {
    try {
      const auto ck = TailStore::open(df.string());
      if (ck.find("tail_corrector.h_norm.weight") != nullptr) return df.string();
    } catch (...) {
    }
  }
  return {};
}

struct TailDevMat {
  uint32_t *pk = nullptr;
  bf16 *sc = nullptr;
};

struct Hy41CausalTailV4::Impl {
  dspine2::CausalTailConfig cfg;
  Hy41TailV4Stats stats;
  Hy41TailV4WeightsHost host;
  sycl::queue *gpu_q = nullptr;
  std::vector<void *> dev_allocs;

  float *d_h_norm = nullptr, *d_e_norm = nullptr, *d_l_norm = nullptr, *d_pfx_norm = nullptr;
  TailDevMat d_gate, d_up, d_down, d_pfx_q, d_pfx_k, d_pfx_v, d_pfx_o;

  float *d_cat = nullptr;
  float *d_mid = nullptr;
  float *d_m = nullptr;
  float *d_down_delta = nullptr;
  float *d_pfx_in = nullptr;
  float *d_q = nullptr;
  float *d_k_ring = nullptr;
  float *d_v_ring = nullptr;
  float *d_attn_tmp = nullptr;
  bf16 *d_h_fin = nullptr;
  float *d_scores = nullptr;
  int32_t *d_cur_tok = nullptr;

  ~Impl() {
    if (!gpu_q) return;
    for (void *p : dev_allocs) sycl::free(p, *gpu_q);
    dev_allocs.clear();
  }

  template <typename T>
  T *alloc_dev(size_t n) {
    T *p = static_cast<T *>(sycl::aligned_alloc_device(64, std::max<size_t>(n * sizeof(T), 64u), *gpu_q));
    if (!p) throw std::runtime_error("hy41_tail_v4: sycl::aligned_alloc_device OOM");
    dev_allocs.push_back(p);
    stats.gpu_bytes += n * sizeof(T);
    return p;
  }

  float *upload_f32(const std::vector<float> &v) {
    float *d = alloc_dev<float>(v.size());
    gpu_q->memcpy(d, v.data(), v.size() * sizeof(float)).wait();
    return d;
  }

  TailDevMat upload_int4(const TailLinearHost &m) {
    TailDevMat dm;
    dm.pk = alloc_dev<uint32_t>(m.packed.size());
    dm.sc = alloc_dev<bf16>(m.scales.size());
    gpu_q->memcpy(dm.pk, m.packed.data(), m.packed.size() * sizeof(uint32_t)).wait();
    gpu_q->memcpy(dm.sc, m.scales.data(), m.scales.size() * sizeof(uint16_t)).wait();
    return dm;
  }
};

Hy41CausalTailV4::Hy41CausalTailV4(sycl::queue *gpu_q, const std::string &safetensors_path,
                                   const dspine2::CausalTailConfig &cfg, bool cpu_mode)
    : impl_(std::make_unique<Impl>()) {
  impl_->cfg = cfg;
  impl_->host.cfg = cfg;
  impl_->stats.cpu_mode = cpu_mode;
  impl_->stats.source_path = safetensors_path;

  const auto ck = TailStore::open(safetensors_path);
  const int H = cfg.hidden_size;
  const int It = cfg.tail_intermediate_size;
  const int Dp = cfg.tail_pfx_dim;
  const int gs = cfg.int4_group_size > 0 ? cfg.int4_group_size : 128;

  auto req_norm = [&](const char *name) {
    const auto *ti = ck.find(name);
    if (!ti) throw std::runtime_error(std::string("hy41_tail_v4: missing ") + name);
    auto v = read_ck_vec_f32(ck, *ti);
    if (static_cast<int>(v.size()) != H) throw std::runtime_error(std::string("hy41_tail_v4: norm size mismatch ") + name);
    impl_->stats.bf16_tensors += 1;
    return v;
  };

  impl_->host.h_norm = req_norm("tail_corrector.h_norm.weight");
  impl_->host.embed_norm = req_norm("tail_corrector.embed_norm.weight");
  impl_->host.lm_norm = req_norm("tail_corrector.lm_norm.weight");
  impl_->host.pfx_norm = req_norm("tail_corrector.pfx_norm.weight");

  impl_->host.gate_proj = load_tail_linear(ck, "tail_corrector.gate_proj", It, 3 * H, gs, impl_->stats.int4_tensors, impl_->stats.bf16_tensors);
  impl_->host.up_proj = load_tail_linear(ck, "tail_corrector.up_proj", It, 3 * H, gs, impl_->stats.int4_tensors, impl_->stats.bf16_tensors);
  impl_->host.down_proj = load_tail_linear(ck, "tail_corrector.down_proj", H, It, gs, impl_->stats.int4_tensors, impl_->stats.bf16_tensors);
  impl_->host.pfx_q = load_tail_linear(ck, "tail_corrector.pfx_q", Dp, H, gs, impl_->stats.int4_tensors, impl_->stats.bf16_tensors);
  impl_->host.pfx_k = load_tail_linear(ck, "tail_corrector.pfx_k", Dp, H, gs, impl_->stats.int4_tensors, impl_->stats.bf16_tensors);
  impl_->host.pfx_v = load_tail_linear(ck, "tail_corrector.pfx_v", Dp, H, gs, impl_->stats.int4_tensors, impl_->stats.bf16_tensors);
  impl_->host.pfx_o = load_tail_linear(ck, "tail_corrector.pfx_o", H, Dp, gs, impl_->stats.int4_tensors, impl_->stats.bf16_tensors);

  impl_->stats.is_int4 = (impl_->stats.int4_tensors > 0);
  impl_->stats.host_bytes = cfg.int4_g128_bytes();
  impl_->stats.loaded = true;

  if (!cpu_mode) {
    if (!gpu_q) throw std::invalid_argument("hy41_tail_v4: gpu_q required when cpu_mode == false");
    impl_->gpu_q = gpu_q;
    impl_->d_h_norm = impl_->upload_f32(impl_->host.h_norm);
    impl_->d_e_norm = impl_->upload_f32(impl_->host.embed_norm);
    impl_->d_l_norm = impl_->upload_f32(impl_->host.lm_norm);
    impl_->d_pfx_norm = impl_->upload_f32(impl_->host.pfx_norm);
    impl_->d_gate = impl_->upload_int4(impl_->host.gate_proj);
    impl_->d_up = impl_->upload_int4(impl_->host.up_proj);
    impl_->d_down = impl_->upload_int4(impl_->host.down_proj);
    impl_->d_pfx_q = impl_->upload_int4(impl_->host.pfx_q);
    impl_->d_pfx_k = impl_->upload_int4(impl_->host.pfx_k);
    impl_->d_pfx_v = impl_->upload_int4(impl_->host.pfx_v);
    impl_->d_pfx_o = impl_->upload_int4(impl_->host.pfx_o);

    impl_->d_cat = impl_->alloc_dev<float>(static_cast<size_t>(3 * H));
    impl_->d_mid = impl_->alloc_dev<float>(static_cast<size_t>(It));
    impl_->d_m = impl_->alloc_dev<float>(static_cast<size_t>(H));
    impl_->d_down_delta = impl_->alloc_dev<float>(static_cast<size_t>(H));
    impl_->d_pfx_in = impl_->alloc_dev<float>(static_cast<size_t>(H));
    impl_->d_q = impl_->alloc_dev<float>(static_cast<size_t>(Dp));
    impl_->d_k_ring = impl_->alloc_dev<float>(static_cast<size_t>(cfg.block_proposals) * static_cast<size_t>(Dp));
    impl_->d_v_ring = impl_->alloc_dev<float>(static_cast<size_t>(cfg.block_proposals) * static_cast<size_t>(Dp));
    impl_->d_attn_tmp = impl_->alloc_dev<float>(static_cast<size_t>(Dp));
    impl_->d_h_fin = impl_->alloc_dev<bf16>(static_cast<size_t>(H));
    impl_->d_scores = impl_->alloc_dev<float>(static_cast<size_t>(std::max(cfg.k_cand, 256)));
    impl_->d_cur_tok = impl_->alloc_dev<int32_t>(1);
  }
}

Hy41CausalTailV4::~Hy41CausalTailV4() = default;

const dspine2::CausalTailConfig &Hy41CausalTailV4::config() const { return impl_->cfg; }
const Hy41TailV4Stats &Hy41CausalTailV4::stats() const { return impl_->stats; }
const Hy41TailV4WeightsHost &Hy41CausalTailV4::host_weights() const { return impl_->host; }

void Hy41CausalTailV4::forward_cpu(
    int32_t anchor_tok, int steps, const float *h_raw_f32, const int32_t *cand_ids,
    const std::function<void(int32_t, float *)> &embed_lookup_f32,
    const std::function<void(int32_t, float *)> &lm_head_lookup_f32,
    const Hy41TailV4Noise &noise, Hy41TailV4Output &out,
    const float *e_in_last_f32, const float *u_spine_f32) const {
  hy41_tail_v4_forward_ref(impl_->host, anchor_tok, steps, h_raw_f32, cand_ids,
                           embed_lookup_f32, lm_head_lookup_f32, noise, out,
                           e_in_last_f32, u_spine_f32);
}

void Hy41CausalTailV4::launch_vocab_topk_gpu(
    sycl::queue &q, int steps, int vocab_size, int k_cand,
    const float *d_logits_f32, int32_t *d_cand_ids,
    int32_t *d_tile_ids_scratch, float *d_tile_vals_scratch) {
  if (steps <= 0 || vocab_size <= 0 || k_cand <= 0) return;
  constexpr int kTile = 1024;
  constexpr int kTopT = 8;
  const int n_tiles = (vocab_size + kTile - 1) / kTile;
  const TailTopK1Args a1{d_logits_f32, d_tile_ids_scratch, d_tile_vals_scratch, vocab_size, n_tiles};
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41TailVocabTopK1K>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(steps), static_cast<size_t>(n_tiles)),
                          sycl::range<2>(1, 1)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int s = static_cast<int>(it.get_global_id(0));
          const int t = static_cast<int>(it.get_global_id(1));
          const int v0 = t * kTile;
          const int v1 = (v0 + kTile < a1.vocab_size) ? (v0 + kTile) : a1.vocab_size;
          const float *row = a1.logits + static_cast<size_t>(s) * static_cast<size_t>(a1.vocab_size);
          esimd::simd<float, kTopT> bv = -1e30f;
          esimd::simd<int32_t, kTopT> bi = -1;
          for (int v = v0; v < v1; ++v) {
            const float val = row[v];
            if (val > bv[kTopT - 1]) {
              int pos = kTopT - 1;
              while (pos > 0 && val > bv[pos - 1]) {
                bv[pos] = bv[pos - 1];
                bi[pos] = bi[pos - 1];
                --pos;
              }
              bv[pos] = val;
              bi[pos] = v;
            }
          }
          const size_t out_off = (static_cast<size_t>(s) * static_cast<size_t>(a1.n_tiles) + static_cast<size_t>(t)) * kTopT;
          esimd::block_store<int32_t, kTopT>(a1.tile_ids + out_off, bi);
          esimd::block_store<float, kTopT>(a1.tile_vals + out_off, bv);
        });
  });

  const int n_in = n_tiles * kTopT;
  const TailTopK2Args a2{d_tile_ids_scratch, d_tile_vals_scratch, d_cand_ids, n_in, k_cand};
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41TailVocabTopK2K>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(steps)), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int s = static_cast<int>(it.get_global_id(0));
          const int32_t *in_id = a2.tile_ids + static_cast<size_t>(s) * static_cast<size_t>(a2.n_cands_in);
          const float *in_val = a2.tile_vals + static_cast<size_t>(s) * static_cast<size_t>(a2.n_cands_in);
          int32_t *out_id = a2.cand_ids + static_cast<size_t>(s) * static_cast<size_t>(a2.k_cand);
          float ceil_v = 1e30f;
          int32_t ceil_id = -1;
          for (int k = 0; k < a2.k_cand; ++k) {
            float best_v = -1e30f;
            int32_t best_id = 0;
            for (int i = 0; i < a2.n_cands_in; ++i) {
              const int32_t id = in_id[i];
              if (id < 0) continue;
              const float v = in_val[i];
              const bool below = (v < ceil_v) || (v == ceil_v && id > ceil_id);
              if (below && (v > best_v || (v == best_v && id < best_id))) {
                best_v = v;
                best_id = id;
              }
            }
            out_id[k] = best_id;
            ceil_v = best_v;
            ceil_id = best_id;
          }
        });
  });
}

namespace {

void submit_tail_gate_up(sycl::queue &q, const TailGateUpArgs &a_gu) {
  tail_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41TailInt4GateUpSwiGluK<StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(a_gu.I_t)), sycl::range<1>(32)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int r = static_cast<int>(it.get_global_id(0));
            if (r >= a_gu.I_t) return;
            const size_t pk_s = static_cast<size_t>(a_gu.K >> 3);
            const size_t sc_s = static_cast<size_t>(a_gu.K >> 7);
            const float g = tail_int4_g128_dot_row<StreamL2>(
                a_gu.g_pk + static_cast<size_t>(r) * pk_s, a_gu.g_sc + static_cast<size_t>(r) * sc_s, a_gu.cat_in, a_gu.K);
            const float u = tail_int4_g128_dot_row<StreamL2>(
                a_gu.u_pk + static_cast<size_t>(r) * pk_s, a_gu.u_sc + static_cast<size_t>(r) * sc_s, a_gu.cat_in, a_gu.K);
            const float sg = g / (1.0f + sycl::exp(-g));
            a_gu.mid_out[r] = sg * u;
          });
    });
  });
}

void submit_tail_pfx_norm(sycl::queue &q, const TailDownNormArgs &a_pn) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41TailPfxNormK>(
        sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
        [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
          esimd::simd<float, 16> ss = 0.0f;
          for (int i = 0; i < a_pn.H; i += 16) {
            const esimd::simd<float, 16> v = esimd::block_load<float, 16>(a_pn.m_out + i);
            ss += v * v;
          }
          const float inv = esimd::rsqrt(esimd::simd<float, 1>(
              esimd::reduce<float>(ss, std::plus<>{}) / static_cast<float>(a_pn.H) + a_pn.eps))[0];
          for (int i = 0; i < a_pn.H; i += 16) {
            const esimd::simd<float, 16> v = esimd::block_load<float, 16>(a_pn.m_out + i);
            const esimd::simd<float, 16> w = esimd::block_load<float, 16>(a_pn.pfx_norm + i);
            esimd::block_store<float, 16>(a_pn.pfx_in_out + i, v * inv * w);
          }
        });
  });
}

void submit_tail_pfx_qkv(sycl::queue &q, const TailPfxQkvArgs &a_qkv) {
  tail_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41TailPfxQkvK<StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(a_qkv.D_pfx)), sycl::range<1>(32)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int r = static_cast<int>(it.get_global_id(0));
            if (r >= a_qkv.D_pfx) return;
            const size_t pk_s = static_cast<size_t>(a_qkv.H >> 3);
            const size_t sc_s = static_cast<size_t>(a_qkv.H >> 7);
            const float qv = tail_int4_g128_dot_row<StreamL2>(
                a_qkv.q_pk + static_cast<size_t>(r) * pk_s, a_qkv.q_sc + static_cast<size_t>(r) * sc_s, a_qkv.pfx_in, a_qkv.H);
            const float kv = tail_int4_g128_dot_row<StreamL2>(
                a_qkv.k_pk + static_cast<size_t>(r) * pk_s, a_qkv.k_sc + static_cast<size_t>(r) * sc_s, a_qkv.pfx_in, a_qkv.H);
            const float vv = tail_int4_g128_dot_row<StreamL2>(
                a_qkv.v_pk + static_cast<size_t>(r) * pk_s, a_qkv.v_sc + static_cast<size_t>(r) * sc_s, a_qkv.pfx_in, a_qkv.H);
            a_qkv.q_out[r] = qv;
            const size_t off = static_cast<size_t>(a_qkv.step) * static_cast<size_t>(a_qkv.D_pfx) + static_cast<size_t>(r);
            a_qkv.k_ring[off] = kv;
            a_qkv.v_ring[off] = vv;
          });
    });
  });
}

void submit_tail_pfx_out(sycl::queue &q, const TailPfxAttnOutArgs &a_ao) {
  tail_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41TailPfxOutK<StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(a_ao.H)), sycl::range<1>(32)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int r = static_cast<int>(it.get_global_id(0));
            if (r >= a_ao.H) return;
            const float scale = 1.0f / sycl::sqrt(static_cast<float>(a_ao.HD));
            const size_t pk_s = static_cast<size_t>(a_ao.D_pfx >> 3);
            const size_t sc_s = static_cast<size_t>(a_ao.D_pfx >> 7);
            const uint32_t *opk = a_ao.o_pk + static_cast<size_t>(r) * pk_s;
            const bf16 *osc = a_ao.o_sc + static_cast<size_t>(r) * sc_s;
            float out_acc = 0.0f;
            const float denom = static_cast<float>(a_ao.NH > 1 ? (a_ao.NH - 1) : 1);
            for (int hd_idx = 0; hd_idx < a_ao.NH; ++hd_idx) {
              const float slope = -0.25f * sycl::exp2(static_cast<float>(hd_idx) / denom);
              const float *qh = a_ao.q_cur + hd_idx * a_ao.HD;
              float w_j[8];
              float mx = -1e30f;
              for (int j = 0; j <= a_ao.step; ++j) {
                const float *kh = a_ao.k_ring + static_cast<size_t>(j) * static_cast<size_t>(a_ao.D_pfx) + hd_idx * a_ao.HD;
                esimd::simd<float, 16> d16 = 0.0f;
                for (int d = 0; d < a_ao.HD; d += 16) {
                  d16 += esimd::block_load<float, 16>(qh + d) * esimd::block_load<float, 16>(kh + d);
                }
                const float sc_val = esimd::reduce<float>(d16, std::plus<>{}) * scale + slope * static_cast<float>(a_ao.step - j);
                w_j[j] = sc_val;
                if (sc_val > mx) mx = sc_val;
              }
              float sum_w = 0.0f;
              for (int j = 0; j <= a_ao.step; ++j) {
                w_j[j] = sycl::exp(w_j[j] - mx);
                sum_w += w_j[j];
              }
              const float inv_w = 1.0f / sum_w;
              for (int j = 0; j <= a_ao.step; ++j) w_j[j] *= inv_w;

              const float gsc = static_cast<float>(osc[hd_idx]);
              const esimd::simd<uint32_t, 16> pk = tail_load<uint32_t, 16, StreamL2>(opk + static_cast<size_t>(hd_idx) * 16u);
              esimd::simd<float, 8> gsum = 0.0f;
              for (int u = 0; u < 16; ++u) {
                esimd::simd<float, 8> av = 0.0f;
                for (int j = 0; j <= a_ao.step; ++j) {
                  const float *vh = a_ao.v_ring + static_cast<size_t>(j) * static_cast<size_t>(a_ao.D_pfx) + hd_idx * a_ao.HD + u * 8;
                  av += w_j[j] * esimd::block_load<float, 8>(vh);
                }
                const uint32_t pw = pk[u];
                esimd::simd<int32_t, 8> qv;
                #pragma unroll
                for (int b = 0; b < 8; ++b) qv[b] = static_cast<int32_t>((pw >> (b * 4)) & 0xFu) - 8;
                gsum += esimd::convert<float>(qv) * av;
              }
              out_acc += esimd::reduce<float>(gsum, std::plus<>{}) * gsc;
            }
            a_ao.h_final[r] = static_cast<bf16>(a_ao.m_in[r] + out_acc);
          });
    });
  });
}

}  // namespace

void Hy41CausalTailV4::forward_gpu(
    sycl::queue &q, int32_t anchor_tok, int steps,
    const uint16_t *d_h_raw_bf16, const int32_t *d_cand_ids,
    const uint16_t *d_embed_bf16, const uint16_t *d_lm_head_bf16, int vocab_size,
    const Hy41TailV4Noise &noise,
    int32_t *d_out_tokens, int32_t *d_out_top4_ids, float *d_out_top4_vals) {
  if (!impl_->gpu_q) throw std::logic_error("hy41_tail_v4: forward_gpu called on CPU-mode instance");
  const auto &cfg = impl_->cfg;
  const int H = cfg.hidden_size;
  const int It = cfg.tail_intermediate_size;
  const int Dp = cfg.tail_pfx_dim;
  const int NH = cfg.tail_num_heads;
  const int HD = cfg.tail_head_dim;
  const int K = cfg.k_cand;
  if (steps <= 0 || steps > cfg.block_proposals) throw std::invalid_argument("hy41_tail_v4: invalid steps");

  q.memcpy(impl_->d_cur_tok, &anchor_tok, sizeof(int32_t));

  for (int s = 0; s < steps; ++s) {
    const bf16 *h_base_s = reinterpret_cast<const bf16 *>(d_h_raw_bf16) + static_cast<size_t>(s) * static_cast<size_t>(H);

    const TailTripleNormArgs a_tn{
        h_base_s, reinterpret_cast<const bf16 *>(d_embed_bf16), reinterpret_cast<const bf16 *>(d_lm_head_bf16),
        impl_->d_h_norm, impl_->d_e_norm, impl_->d_l_norm, impl_->d_cur_tok, impl_->d_cat, H, vocab_size, cfg.rms_norm_eps};
    q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41TailTripleNormK>(
          sycl::nd_range<1>(sycl::range<1>(3), sycl::range<1>(1)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int seg = static_cast<int>(it.get_global_id(0));
            const int32_t tid = a_tn.cur_tok[0];
            const int32_t safe_id = (tid >= 0 && tid < a_tn.vocab_size) ? tid : 0;
            const bf16 *src = (seg == 0) ? a_tn.h_base
                            : (seg == 1) ? (a_tn.embed_tbl + static_cast<size_t>(safe_id) * static_cast<size_t>(a_tn.H))
                                         : (a_tn.lm_tbl + static_cast<size_t>(safe_id) * static_cast<size_t>(a_tn.H));
            const float *nw = (seg == 0) ? a_tn.h_norm : (seg == 1 ? a_tn.e_norm : a_tn.l_norm);
            float *dst = a_tn.cat_out + static_cast<size_t>(seg) * static_cast<size_t>(a_tn.H);
            esimd::simd<float, 16> ss = 0.0f;
            for (int i = 0; i < a_tn.H; i += 16) {
              const esimd::simd<float, 16> v = esimd::convert<float>(esimd::block_load<bf16, 16>(src + i));
              ss += v * v;
            }
            const float mean_sq = esimd::reduce<float>(ss, std::plus<>{}) / static_cast<float>(a_tn.H);
            const float inv = esimd::rsqrt(esimd::simd<float, 1>(mean_sq + a_tn.eps))[0];
            for (int i = 0; i < a_tn.H; i += 16) {
              const esimd::simd<float, 16> v = esimd::convert<float>(esimd::block_load<bf16, 16>(src + i));
              const esimd::simd<float, 16> w = esimd::block_load<float, 16>(nw + i);
              esimd::block_store<float, 16>(dst + i, v * inv * w);
            }
          });
    });

    const TailGateUpArgs a_gu{impl_->d_cat, impl_->d_gate.pk, impl_->d_gate.sc,
                              impl_->d_up.pk, impl_->d_up.sc, impl_->d_mid, It, 3 * H};
    submit_tail_gate_up(q, a_gu);

    const TailDownNormArgs a_dn{impl_->d_mid, impl_->d_down.pk, impl_->d_down.sc, h_base_s,
                                impl_->d_pfx_norm, impl_->d_m, impl_->d_pfx_in, H, It, cfg.rms_norm_eps};
    tail_dispatch_stream(q, [&](auto st_tag) {
      constexpr bool StreamL2 = decltype(st_tag)::value;
      return q.submit([&](sycl::handler &h) {
        h.parallel_for<Hy41TailInt4DownNormK<StreamL2>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(H)), sycl::range<1>(32)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
              const int r = static_cast<int>(it.get_global_id(0));
              if (r >= a_dn.H) return;
              const size_t pk_s = static_cast<size_t>(a_dn.I_t >> 3);
              const size_t sc_s = static_cast<size_t>(a_dn.I_t >> 7);
              const float d = tail_int4_g128_dot_row<StreamL2>(
                  a_dn.d_pk + static_cast<size_t>(r) * pk_s, a_dn.d_sc + static_cast<size_t>(r) * sc_s, a_dn.mid_in, a_dn.I_t);
              a_dn.m_out[r] = static_cast<float>(a_dn.h_base[r]) + d;
            });
      });
    });

    submit_tail_pfx_norm(q, a_dn);

    const TailPfxQkvArgs a_qkv{impl_->d_pfx_in, impl_->d_pfx_q.pk, impl_->d_pfx_q.sc,
                               impl_->d_pfx_k.pk, impl_->d_pfx_k.sc, impl_->d_pfx_v.pk, impl_->d_pfx_v.sc,
                               impl_->d_q, impl_->d_k_ring, impl_->d_v_ring, Dp, H, s, cfg.block_proposals};
    submit_tail_pfx_qkv(q, a_qkv);

    const TailPfxAttnOutArgs a_ao{impl_->d_q, impl_->d_k_ring, impl_->d_v_ring,
                                  impl_->d_pfx_o.pk, impl_->d_pfx_o.sc, impl_->d_m,
                                  impl_->d_attn_tmp, impl_->d_h_fin, NH, HD, Dp, H, s, cfg.block_proposals};
    submit_tail_pfx_out(q, a_ao);

    const TailGatherSampleArgs a_gs{
        impl_->d_h_fin, reinterpret_cast<const bf16 *>(d_lm_head_bf16),
        d_cand_ids + static_cast<size_t>(s) * static_cast<size_t>(K),
        impl_->d_scores, impl_->d_cur_tok, d_out_tokens + s,
        d_out_top4_ids + static_cast<size_t>(s) * 4u, d_out_top4_vals + static_cast<size_t>(s) * 4u,
        noise.key, noise.pos0 + static_cast<uint64_t>(s), noise.inv_t, H, K, vocab_size};
    tail_dispatch_stream(q, [&](auto st_tag) {
      constexpr bool StreamL2 = decltype(st_tag)::value;
      return q.submit([&](sycl::handler &h) {
        h.parallel_for<Hy41TailGatherDotK<StreamL2>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(K)), sycl::range<1>(32)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
              const int k = static_cast<int>(it.get_global_id(0));
              if (k >= a_gs.k_cand) return;
              const int32_t tid = a_gs.cand_ids[k];
              const int32_t safe_id = (tid >= 0 && tid < a_gs.vocab_size) ? tid : 0;
              const bf16 *row = a_gs.lm_tbl + static_cast<size_t>(safe_id) * static_cast<size_t>(a_gs.H);
              esimd::simd<float, 32> acc32 = 0.0f;
              int i = 0;
              for (; i + 32 <= a_gs.H; i += 32) {
                const esimd::simd<float, 32> hv = esimd::convert<float>(esimd::block_load<bf16, 32>(a_gs.h_final + i));
                const esimd::simd<float, 32> wv = esimd::convert<float>(tail_load<bf16, 32, StreamL2>(row + i));
                acc32 += hv * wv;
              }
              esimd::simd<float, 16> acc = acc32.select<16, 1>(0) + acc32.select<16, 1>(16);
              if (i < a_gs.H) {
                const esimd::simd<float, 16> hv = esimd::convert<float>(esimd::block_load<bf16, 16>(a_gs.h_final + i));
                const esimd::simd<float, 16> wv = esimd::convert<float>(esimd::block_load<bf16, 16>(row + i));
                acc += hv * wv;
              }
              a_gs.scores_out[k] = esimd::reduce<float>(acc, std::plus<>{});
            });
      });
    });

    q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41TailPickTop4K>(
          sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
          [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
            int32_t t_id[4] = {-1, -1, -1, -1};
            float t_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            for (int k = 0; k < a_gs.k_cand; ++k) {
              const int32_t tid = a_gs.cand_ids[k];
              const float logit = a_gs.scores_out[k];
              const float rv = (a_gs.inv_t > 0.0f)
                                   ? (logit * a_gs.inv_t + util::gumbel(a_gs.gumbel_key, a_gs.gumbel_pos, tid))
                                   : logit;
              for (int t = 0; t < 4; ++t) {
                if (rv > t_val[t] || (rv == t_val[t] && (t_id[t] < 0 || tid < t_id[t]))) {
                  for (int m = 3; m > t; --m) {
                    t_val[m] = t_val[m - 1];
                    t_id[m] = t_id[m - 1];
                  }
                  t_val[t] = rv;
                  t_id[t] = tid;
                  break;
                }
              }
            }
            a_gs.cur_tok[0] = t_id[0];
            a_gs.out_tok[0] = t_id[0];
            for (int t = 0; t < 4; ++t) {
              a_gs.out_top4_ids[t] = t_id[t];
              a_gs.out_top4_vals[t] = t_val[t];
            }
          });
    });
  }
}

namespace {

// Zero-in-loop-64b-mul ESIMD helper: RMSNorm a quantized/BF16 lm_head row directly into cat_out[2H..3H-1].
SYCL_ESIMD_FUNCTION inline void tail_lm_norm_row(const Hy41TailLmHeadView &lm, int32_t safe_id, int H,
                                                 const float *nw, float eps, float *dst) {
  esimd::simd<float, 16> ss = 0.0f;
  if (lm.kind == TailLmKind::kBf16) {
    const bf16 *row = reinterpret_cast<const bf16 *>(lm.w) + static_cast<size_t>(safe_id) * static_cast<size_t>(H);
    for (int i = 0; i < H; i += 16) {
      const esimd::simd<float, 16> v = esimd::convert<float>(esimd::block_load<bf16, 16>(row + i));
      esimd::block_store<float, 16>(dst + i, v);
      ss += v * v;
    }
  } else if (lm.kind == TailLmKind::kInt4Soa16) {
    const int tile = safe_id >> 4;
    const int lane = safe_id & 15;
    const int n_grp = H >> 7;
    const size_t base_blk = static_cast<size_t>(tile) * static_cast<size_t>(n_grp);
    const uint32_t *gp = reinterpret_cast<const uint32_t *>(lm.w) + base_blk * 256u + static_cast<size_t>(lane);
    const bf16 *sp = reinterpret_cast<const bf16 *>(lm.sc) + base_blk * 16u + static_cast<size_t>(lane);
    float *dp = dst;
    for (int g = 0; g < n_grp; ++g) {
      const float sc = static_cast<float>(*sp);
      const uint32_t *kp = gp;
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t w_lo = kp[0];
        const uint32_t w_hi = kp[16];
        esimd::simd<int32_t, 16> qv;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
          qv[b] = static_cast<int32_t>((w_lo >> (b * 4)) & 0xFu) - 8;
          qv[8 + b] = static_cast<int32_t>((w_hi >> (b * 4)) & 0xFu) - 8;
        }
        const esimd::simd<float, 16> v = esimd::convert<float>(qv) * sc;
        esimd::block_store<float, 16>(dp, v);
        ss += v * v;
        kp += 32;
        dp += 16;
      }
      gp += 256;
      sp += 16;
    }
  } else if (lm.kind == TailLmKind::kQ8Vnni) {
    const int tile = safe_id >> 4;
    const int lane = safe_id & 15;
    const int ng = H >> 5;
    const size_t base_blk = static_cast<size_t>(tile) * static_cast<size_t>(ng);
    const int8_t *bp = reinterpret_cast<const int8_t *>(lm.w) + base_blk * 512u + static_cast<size_t>(lane * 2);
    const bf16 *sp = reinterpret_cast<const bf16 *>(lm.sc) + base_blk * 16u + static_cast<size_t>(lane);
    float *dp = dst;
    for (int g = 0; g < ng; ++g) {
      const float sc = static_cast<float>(*sp);
      for (int half = 0; half < 2; ++half) {
        const int8_t *hp = bp + half * 256;
        esimd::simd<int32_t, 16> qv;
        #pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
          qv[kp * 2 + 0] = static_cast<int32_t>(hp[kp * 32 + 0]);
          qv[kp * 2 + 1] = static_cast<int32_t>(hp[kp * 32 + 1]);
        }
        const esimd::simd<float, 16> v = esimd::convert<float>(qv) * sc;
        esimd::block_store<float, 16>(dp, v);
        ss += v * v;
        dp += 16;
      }
      bp += 512;
      sp += 16;
    }
  } else {
    const int n_kb = H >> 7;
    const uint8_t *qr = reinterpret_cast<const uint8_t *>(lm.w) + static_cast<size_t>(safe_id) * static_cast<size_t>(H);
    const bf16 *sr = reinterpret_cast<const bf16 *>(lm.sc) + static_cast<size_t>(safe_id >> 7) * static_cast<size_t>(n_kb);
    float *dp = dst;
    for (int g = 0; g < n_kb; ++g) {
      const float sc = static_cast<float>(sr[g]);
      for (int kb = 0; kb < 8; ++kb) {
        esimd::simd<float, 16> v;
        #pragma unroll
        for (int b = 0; b < 16; ++b) v[b] = lm.lut[qr[b]] * sc;
        esimd::block_store<float, 16>(dp, v);
        ss += v * v;
        qr += 16;
        dp += 16;
      }
    }
  }
  const float mean_sq = esimd::reduce<float>(ss, std::plus<>{}) / static_cast<float>(H);
  const float inv = esimd::rsqrt(esimd::simd<float, 1>(mean_sq + eps))[0];
  for (int i = 0; i < H; i += 16) {
    const esimd::simd<float, 16> v = esimd::block_load<float, 16>(dst + i);
    const esimd::simd<float, 16> w = esimd::block_load<float, 16>(nw + i);
    esimd::block_store<float, 16>(dst + i, v * inv * w);
  }
}

template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline float tail_lm_dot_row(const Hy41TailLmHeadView &lm, int32_t safe_id,
                                                 const bf16 *h_final, int H) {
  esimd::simd<float, 16> acc = 0.0f;
  if (lm.kind == TailLmKind::kBf16) {
    const bf16 *row = reinterpret_cast<const bf16 *>(lm.w) + static_cast<size_t>(safe_id) * static_cast<size_t>(H);
    const bf16 *hp = h_final;
    esimd::simd<float, 32> acc32 = 0.0f;
    int i = 0;
    for (; i + 32 <= H; i += 32) {
      const esimd::simd<float, 32> hv = esimd::convert<float>(esimd::block_load<bf16, 32>(hp));
      const esimd::simd<float, 32> wv = esimd::convert<float>(tail_load<bf16, 32, StreamL2>(row));
      acc32 += hv * wv;
      hp += 32;
      row += 32;
    }
    acc = acc32.select<16, 1>(0) + acc32.select<16, 1>(16);
    if (i < H) {
      const esimd::simd<float, 16> hv = esimd::convert<float>(esimd::block_load<bf16, 16>(hp));
      const esimd::simd<float, 16> wv = esimd::convert<float>(esimd::block_load<bf16, 16>(row));
      acc += hv * wv;
    }
  } else if (lm.kind == TailLmKind::kInt4Soa16) {
    const int tile = safe_id >> 4;
    const int lane = safe_id & 15;
    const int n_grp = H >> 7;
    const size_t base_blk = static_cast<size_t>(tile) * static_cast<size_t>(n_grp);
    const uint32_t *gp = reinterpret_cast<const uint32_t *>(lm.w) + base_blk * 256u + static_cast<size_t>(lane);
    const bf16 *sp = reinterpret_cast<const bf16 *>(lm.sc) + base_blk * 16u + static_cast<size_t>(lane);
    const bf16 *hp = h_final;
    for (int g = 0; g < n_grp; ++g) {
      const float sc = static_cast<float>(*sp);
      const uint32_t *kp = gp;
      esimd::simd<float, 16> gacc = 0.0f;
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t w_lo = kp[0];
        const uint32_t w_hi = kp[16];
        esimd::simd<int32_t, 16> qv;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
          qv[b] = static_cast<int32_t>((w_lo >> (b * 4)) & 0xFu) - 8;
          qv[8 + b] = static_cast<int32_t>((w_hi >> (b * 4)) & 0xFu) - 8;
        }
        const esimd::simd<float, 16> hv = esimd::convert<float>(esimd::block_load<bf16, 16>(hp));
        gacc += hv * esimd::convert<float>(qv);
        kp += 32;
        hp += 16;
      }
      acc += gacc * sc;
      gp += 256;
      sp += 16;
    }
  } else if (lm.kind == TailLmKind::kQ8Vnni) {
    const int tile = safe_id >> 4;
    const int lane = safe_id & 15;
    const int ng = H >> 5;
    const size_t base_blk = static_cast<size_t>(tile) * static_cast<size_t>(ng);
    const int8_t *bp = reinterpret_cast<const int8_t *>(lm.w) + base_blk * 512u + static_cast<size_t>(lane * 2);
    const bf16 *sp = reinterpret_cast<const bf16 *>(lm.sc) + base_blk * 16u + static_cast<size_t>(lane);
    const bf16 *hp = h_final;
    for (int g = 0; g < ng; ++g) {
      const float sc = static_cast<float>(*sp);
      esimd::simd<float, 16> gacc = 0.0f;
      for (int half = 0; half < 2; ++half) {
        const int8_t *hbp = bp + half * 256;
        esimd::simd<int32_t, 16> qv;
        #pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
          qv[kp * 2 + 0] = static_cast<int32_t>(hbp[kp * 32 + 0]);
          qv[kp * 2 + 1] = static_cast<int32_t>(hbp[kp * 32 + 1]);
        }
        const esimd::simd<float, 16> hv = esimd::convert<float>(esimd::block_load<bf16, 16>(hp));
        gacc += hv * esimd::convert<float>(qv);
        hp += 16;
      }
      acc += gacc * sc;
      bp += 512;
      sp += 16;
    }
  } else {
    const int n_kb = H >> 7;
    const uint8_t *qr = reinterpret_cast<const uint8_t *>(lm.w) + static_cast<size_t>(safe_id) * static_cast<size_t>(H);
    const bf16 *sr = reinterpret_cast<const bf16 *>(lm.sc) + static_cast<size_t>(safe_id >> 7) * static_cast<size_t>(n_kb);
    const bf16 *hp = h_final;
    for (int g = 0; g < n_kb; ++g) {
      const float sc = static_cast<float>(sr[g]);
      esimd::simd<float, 16> gacc = 0.0f;
      for (int kb = 0; kb < 8; ++kb) {
        esimd::simd<float, 16> wv;
        #pragma unroll
        for (int b = 0; b < 16; ++b) wv[b] = lm.lut[qr[b]];
        const esimd::simd<float, 16> hv = esimd::convert<float>(esimd::block_load<bf16, 16>(hp));
        gacc += hv * wv;
        qr += 16;
        hp += 16;
      }
      acc += gacc * sc;
    }
  }
  return esimd::reduce<float>(acc, std::plus<>{});
}

}  // namespace

namespace {
void submit_tail_pick_top4_graph(sycl::queue &q, const TailPickTop4GraphArgs &a_pk) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41TailPickTop4GraphK>(
        sycl::nd_range<1>(sycl::range<1>(16u), sycl::range<1>(16u)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          // SLM layout (16 threads):
          // [0..63]:     16 floats max_l (64 B)
          // [64..127]:   16 floats sum_e (64 B)
          // [128..383]:  64 floats top4 val (256 B)
          // [384..639]:  64 int32  top4 id  (256 B)
          // [640..895]:  64 floats top4 raw_logit (256 B)
          esimd::slm_init<1024>();
          const int lane = static_cast<int>(it.get_local_id(0));
          const uint64_t gkey = a_pk.in_ptr->key;
          const uint64_t gpos = a_pk.in_ptr->pos0 + static_cast<uint64_t>(a_pk.step);
          const float inv_t = a_pk.in_ptr->inv_t;
          int32_t t_id[4] = {-1, -1, -1, -1};
          float t_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
          float t_raw[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
          float max_l = -1e30f;
          for (int k = lane; k < a_pk.k_cand; k += 16) {
            const int32_t tid = a_pk.cand_ids[k];
            const float logit = a_pk.scores_in[k];
            if (logit > max_l) max_l = logit;
            const float rv = (inv_t > 0.0f)
                                 ? (logit * inv_t + util::gumbel(gkey, gpos, tid))
                                 : logit;
            for (int t = 0; t < 4; ++t) {
              if (rv > t_val[t] || (rv == t_val[t] && (t_id[t] < 0 || tid < t_id[t]))) {
                for (int m = 3; m > t; --m) {
                  t_val[m] = t_val[m - 1];
                  t_id[m] = t_id[m - 1];
                  t_raw[m] = t_raw[m - 1];
                }
                t_val[t] = rv;
                t_id[t] = tid;
                t_raw[t] = logit;
                break;
              }
            }
          }
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(lane * 4)),
                                       esimd::simd<float, 1>(max_l));
          esimd::simd<float, 4> sv(t_val);
          esimd::simd<int32_t, 4> si(t_id);
          esimd::simd<float, 4> sr(t_raw);
          esimd::slm_block_store<float, 4>(static_cast<uint32_t>(128 + lane * 16), sv);
          esimd::slm_block_store<int32_t, 4>(static_cast<uint32_t>(384 + lane * 16), si);
          esimd::slm_block_store<float, 4>(static_cast<uint32_t>(640 + lane * 16), sr);
          esimd::barrier();

          const esimd::simd<float, 16> all_max = esimd::slm_block_load<float, 16>(0u);
          const float gmax_l = esimd::hmax<float>(all_max);
          float psum_e = 0.0f;
          for (int k = lane; k < a_pk.k_cand; k += 16) {
            psum_e += sycl::exp(a_pk.scores_in[k] - gmax_l);
          }
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(64 + lane * 4)),
                                       esimd::simd<float, 1>(psum_e));
          esimd::barrier();

          if (lane == 0) {
            const float sum_e = esimd::reduce<float>(esimd::slm_block_load<float, 16>(64u), std::plus<>{});
            int32_t g_id[4] = {-1, -1, -1, -1};
            float g_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            float picked_raw_l = -1e30f;
            for (int p = 0; p < 16; ++p) {
              const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(128 + p * 16));
              const esimd::simd<int32_t, 4> pi = esimd::slm_block_load<int32_t, 4>(static_cast<uint32_t>(384 + p * 16));
              const esimd::simd<float, 4> pr = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(640 + p * 16));
              for (int c = 0; c < 4; ++c) {
                const int32_t tid = pi[c];
                if (tid < 0) continue;
                const float rv = pv[c];
                const float rl = pr[c];
                for (int t = 0; t < 4; ++t) {
                  if (rv > g_val[t] || (rv == g_val[t] && (g_id[t] < 0 || tid < g_id[t]))) {
                    for (int m = 3; m > t; --m) {
                      g_val[m] = g_val[m - 1];
                      g_id[m] = g_id[m - 1];
                    }
                    g_val[t] = rv;
                    g_id[t] = tid;
                    if (t == 0) picked_raw_l = rl;
                    break;
                  }
                }
              }
            }
            const float cprob = (sum_e > 0.0f) ? (sycl::exp(picked_raw_l - gmax_l) / sum_e) : 0.0f;
            a_pk.cur_tok[0] = g_id[0];
            a_pk.out_ptr->tokens[a_pk.step] = g_id[0];
            a_pk.out_ptr->cprobs[a_pk.step] = cprob;
            const int base4 = a_pk.step * 4;
            for (int t = 0; t < 4; ++t) {
              a_pk.out_ptr->top4_ids[base4 + t] = g_id[t];
              a_pk.out_ptr->top4_vals[base4 + t] = g_val[t];
            }
          }
        });
  });
}

}  // namespace

void Hy41CausalTailV4::forward_gpu_graphed(
    sycl::queue &q, const Hy41TailGraphIn *d_in, int steps,
    const float *d_h_raw_f32, const int32_t *d_cand_ids,
    const uint16_t *d_embed_bf16, const Hy41TailLmHeadView &lm_view,
    Hy41TailGraphOut *d_out) {
  if (!impl_->gpu_q) throw std::logic_error("hy41_tail_v4: forward_gpu_graphed called on CPU-mode instance");
  const auto &cfg = impl_->cfg;
  const int H = cfg.hidden_size;
  const int It = cfg.tail_intermediate_size;
  const int Dp = cfg.tail_pfx_dim;
  const int NH = cfg.tail_num_heads;
  const int HD = cfg.tail_head_dim;
  const int K = cfg.k_cand;
  if (steps <= 0 || steps > cfg.block_proposals) throw std::invalid_argument("hy41_tail_v4: invalid steps");
  if ((H & 127) != 0) throw std::invalid_argument("hy41_tail_v4: hidden_size must be a multiple of 128");
  if (!lm_view.w || lm_view.vocab_size <= 0 ||
      (lm_view.kind != TailLmKind::kBf16 && !lm_view.sc) ||
      (lm_view.kind == TailLmKind::kFp8Block128 && !lm_view.lut)) {
    throw std::invalid_argument("hy41_tail_v4: invalid lm_view pointers");
  }

  for (int s = 0; s < steps; ++s) {
    const float *h_base_s = d_h_raw_f32 + static_cast<size_t>(s) * static_cast<size_t>(H);

    const TailTripleNormViewArgs a_tn{
        h_base_s, reinterpret_cast<const bf16 *>(d_embed_bf16), lm_view,
        impl_->d_h_norm, impl_->d_e_norm, impl_->d_l_norm,
        d_in, impl_->d_cur_tok, impl_->d_cat, H, s, cfg.rms_norm_eps};
    q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41TailTripleNormViewK>(
          sycl::nd_range<1>(sycl::range<1>(3), sycl::range<1>(1)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int seg = static_cast<int>(it.get_global_id(0));
            const int32_t tid = (a_tn.step == 0) ? a_tn.in_ptr->anchor_tok : a_tn.cur_tok[0];
            const int32_t safe_id = (tid >= 0 && tid < a_tn.lm.vocab_size) ? tid : 0;
            float *dst = a_tn.cat_out + static_cast<size_t>(seg) * static_cast<size_t>(a_tn.H);
            if (seg == 0) {
              esimd::simd<float, 16> ss = 0.0f;
              for (int i = 0; i < a_tn.H; i += 16) {
                const esimd::simd<float, 16> v = esimd::convert<float>(esimd::convert<bf16>(esimd::block_load<float, 16>(a_tn.h_base_f32 + i)));
                ss += v * v;
              }
              const float inv = esimd::rsqrt(esimd::simd<float, 1>(
                  esimd::reduce<float>(ss, std::plus<>{}) / static_cast<float>(a_tn.H) + a_tn.eps))[0];
              for (int i = 0; i < a_tn.H; i += 16) {
                const esimd::simd<float, 16> v = esimd::convert<float>(esimd::convert<bf16>(esimd::block_load<float, 16>(a_tn.h_base_f32 + i)));
                const esimd::simd<float, 16> w = esimd::block_load<float, 16>(a_tn.h_norm + i);
                esimd::block_store<float, 16>(dst + i, v * inv * w);
              }
            } else if (seg == 1) {
              const bf16 *src = a_tn.embed_tbl + static_cast<size_t>(safe_id) * static_cast<size_t>(a_tn.H);
              esimd::simd<float, 16> ss = 0.0f;
              for (int i = 0; i < a_tn.H; i += 16) {
                const esimd::simd<float, 16> v = esimd::convert<float>(esimd::block_load<bf16, 16>(src + i));
                ss += v * v;
              }
              const float inv = esimd::rsqrt(esimd::simd<float, 1>(
                  esimd::reduce<float>(ss, std::plus<>{}) / static_cast<float>(a_tn.H) + a_tn.eps))[0];
              for (int i = 0; i < a_tn.H; i += 16) {
                const esimd::simd<float, 16> v = esimd::convert<float>(esimd::block_load<bf16, 16>(src + i));
                const esimd::simd<float, 16> w = esimd::block_load<float, 16>(a_tn.e_norm + i);
                esimd::block_store<float, 16>(dst + i, v * inv * w);
              }
            } else {
              tail_lm_norm_row(a_tn.lm, safe_id, a_tn.H, a_tn.l_norm, a_tn.eps, dst);
            }
          });
    });

    const TailGateUpArgs a_gu{impl_->d_cat, impl_->d_gate.pk, impl_->d_gate.sc,
                              impl_->d_up.pk, impl_->d_up.sc, impl_->d_mid, It, 3 * H};
    submit_tail_gate_up(q, a_gu);

    const TailDownNormF32Args a_dn{impl_->d_mid, impl_->d_down.pk, impl_->d_down.sc, h_base_s,
                                   impl_->d_pfx_norm, impl_->d_m, impl_->d_pfx_in, H, It, cfg.rms_norm_eps};
    tail_dispatch_stream(q, [&](auto st_tag) {
      constexpr bool StreamL2 = decltype(st_tag)::value;
      return q.submit([&](sycl::handler &h) {
        h.parallel_for<Hy41TailInt4DownNormF32K<StreamL2>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(H)), sycl::range<1>(32)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
              const int r = static_cast<int>(it.get_global_id(0));
              if (r >= a_dn.H) return;
              const size_t pk_s = static_cast<size_t>(a_dn.I_t >> 3);
              const size_t sc_s = static_cast<size_t>(a_dn.I_t >> 7);
              const float d = tail_int4_g128_dot_row<StreamL2>(
                  a_dn.d_pk + static_cast<size_t>(r) * pk_s, a_dn.d_sc + static_cast<size_t>(r) * sc_s, a_dn.mid_in, a_dn.I_t);
              a_dn.m_out[r] = static_cast<float>(static_cast<bf16>(a_dn.h_base_f32[r])) + d;
            });
      });
    });

    const TailDownNormArgs a_pn{impl_->d_mid, impl_->d_down.pk, impl_->d_down.sc, nullptr,
                                impl_->d_pfx_norm, impl_->d_m, impl_->d_pfx_in, H, It, cfg.rms_norm_eps};
    submit_tail_pfx_norm(q, a_pn);

    const TailPfxQkvArgs a_qkv{impl_->d_pfx_in, impl_->d_pfx_q.pk, impl_->d_pfx_q.sc,
                               impl_->d_pfx_k.pk, impl_->d_pfx_k.sc, impl_->d_pfx_v.pk, impl_->d_pfx_v.sc,
                               impl_->d_q, impl_->d_k_ring, impl_->d_v_ring, Dp, H, s, cfg.block_proposals};
    submit_tail_pfx_qkv(q, a_qkv);

    const TailPfxAttnOutArgs a_ao{impl_->d_q, impl_->d_k_ring, impl_->d_v_ring,
                                  impl_->d_pfx_o.pk, impl_->d_pfx_o.sc, impl_->d_m,
                                  impl_->d_attn_tmp, impl_->d_h_fin, NH, HD, Dp, H, s, cfg.block_proposals};
    submit_tail_pfx_out(q, a_ao);

    const TailGatherViewArgs a_gv{
        impl_->d_h_fin, lm_view,
        d_cand_ids + static_cast<size_t>(s) * static_cast<size_t>(K),
        impl_->d_scores, H, K};
    tail_dispatch_stream(q, [&](auto st_tag) {
      constexpr bool StreamL2 = decltype(st_tag)::value;
      return q.submit([&](sycl::handler &h) {
        h.parallel_for<Hy41TailGatherDotViewK<StreamL2>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(K)), sycl::range<1>(32)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
              const int k = static_cast<int>(it.get_global_id(0));
              if (k >= a_gv.k_cand) return;
              const int32_t tid = a_gv.cand_ids[k];
              const int32_t safe_id = (tid >= 0 && tid < a_gv.lm.vocab_size) ? tid : 0;
              a_gv.scores_out[k] = tail_lm_dot_row<StreamL2>(a_gv.lm, safe_id, a_gv.h_final, a_gv.H);
            });
      });
    });

    const TailPickTop4GraphArgs a_pk{
        d_cand_ids + static_cast<size_t>(s) * static_cast<size_t>(K),
        impl_->d_scores, d_in, impl_->d_cur_tok, d_out, K, s};
    submit_tail_pick_top4_graph(q, a_pk);
  }
}


void hy41_tail_v4_forward_additive_ref(
    const Hy41TailV4WeightsHost &w,
    int32_t anchor_tok,
    int steps,
    const float *h_raw_f32,
    const int32_t *cand_ids,
    const float *v3_cand_logits,
    const std::function<void(int32_t, float *)> &embed_lookup_f32,
    const std::function<void(int32_t, float *)> &lm_head_lookup_f32,
    const Hy41TailV4Noise &noise,
    Hy41TailV4Output &out) {
  const auto &cfg = w.cfg;
  const int H = cfg.hidden_size;
  const int It = cfg.tail_intermediate_size;
  const int Dp = cfg.tail_pfx_dim;
  const int NH = cfg.tail_num_heads;
  const int HD = cfg.tail_head_dim;
  const int K = cfg.k_cand;
  if (steps <= 0 || steps > cfg.block_proposals) throw std::invalid_argument("hy41_tail_v4_additive_ref: invalid steps");

  out.draft_tokens.assign(static_cast<size_t>(steps), 0);
  out.top4_cands.assign(static_cast<size_t>(steps), {});
  out.cand_scores.assign(static_cast<size_t>(steps) * static_cast<size_t>(K), 0.0f);

  std::vector<float> k_ring(static_cast<size_t>(steps) * static_cast<size_t>(Dp), 0.0f);
  std::vector<float> v_ring(static_cast<size_t>(steps) * static_cast<size_t>(Dp), 0.0f);
  std::vector<float> h_s(static_cast<size_t>(H));
  std::vector<float> emb_buf(static_cast<size_t>(H)), lm_buf(static_cast<size_t>(H));
  std::vector<float> cat_in(static_cast<size_t>(3 * H));
  std::vector<float> g_buf(static_cast<size_t>(It)), u_buf(static_cast<size_t>(It));
  std::vector<float> d_buf(static_cast<size_t>(H)), m_buf(static_cast<size_t>(H)), pfx_in(static_cast<size_t>(H));
  std::vector<float> q_buf(static_cast<size_t>(Dp)), attn_buf(static_cast<size_t>(Dp)), o_buf(static_cast<size_t>(H));
  std::vector<float> delta_h(static_cast<size_t>(H)), cand_row(static_cast<size_t>(H));
  std::vector<float> slopes(static_cast<size_t>(NH));
  for (int h = 0; h < NH; ++h) slopes[static_cast<size_t>(h)] = -0.25f * std::exp2(static_cast<float>(h) / static_cast<float>(NH > 1 ? (NH - 1) : 1));
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

  int32_t cur_tok = anchor_tok;
  for (int s = 0; s < steps; ++s) {
    const float *hr = h_raw_f32 + static_cast<size_t>(s) * static_cast<size_t>(H);
    for (int i = 0; i < H; ++i) h_s[static_cast<size_t>(i)] = bf16_u16_to_f32(f32_to_bf16_u16(hr[i]));
    embed_lookup_f32(cur_tok, emb_buf.data());
    lm_head_lookup_f32(cur_tok, lm_buf.data());
    rmsnorm_f32(h_s.data(), w.h_norm.data(), H, cfg.rms_norm_eps, cat_in.data());
    rmsnorm_f32(emb_buf.data(), w.embed_norm.data(), H, cfg.rms_norm_eps, cat_in.data() + H);
    rmsnorm_f32(lm_buf.data(), w.lm_norm.data(), H, cfg.rms_norm_eps, cat_in.data() + 2 * H);

    matvec_tail_host(w.gate_proj, cat_in.data(), g_buf.data());
    matvec_tail_host(w.up_proj, cat_in.data(), u_buf.data());
    for (int i = 0; i < It; ++i) g_buf[static_cast<size_t>(i)] = silu_f32(g_buf[static_cast<size_t>(i)]) * u_buf[static_cast<size_t>(i)];
    matvec_tail_host(w.down_proj, g_buf.data(), d_buf.data());
    for (int i = 0; i < H; ++i) m_buf[static_cast<size_t>(i)] = h_s[static_cast<size_t>(i)] + d_buf[static_cast<size_t>(i)];

    rmsnorm_f32(m_buf.data(), w.pfx_norm.data(), H, cfg.rms_norm_eps, pfx_in.data());
    matvec_tail_host(w.pfx_q, pfx_in.data(), q_buf.data());
    float *ks_s = k_ring.data() + static_cast<size_t>(s) * static_cast<size_t>(Dp);
    float *vs_s = v_ring.data() + static_cast<size_t>(s) * static_cast<size_t>(Dp);
    matvec_tail_host(w.pfx_k, pfx_in.data(), ks_s);
    matvec_tail_host(w.pfx_v, pfx_in.data(), vs_s);

    std::fill(attn_buf.begin(), attn_buf.end(), 0.0f);
    for (int hd_idx = 0; hd_idx < NH; ++hd_idx) {
      const float *qh = q_buf.data() + hd_idx * HD;
      float sc_j[8];
      float mx = -1e30f;
      for (int j = 0; j <= s; ++j) {
        const float *kh = k_ring.data() + static_cast<size_t>(j) * static_cast<size_t>(Dp) + hd_idx * HD;
        double dot = 0.0;
        for (int d = 0; d < HD; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
        sc_j[j] = static_cast<float>(dot) * scale + slopes[static_cast<size_t>(hd_idx)] * static_cast<float>(s - j);
        if (sc_j[j] > mx) mx = sc_j[j];
      }
      float sw = 0.0f;
      for (int j = 0; j <= s; ++j) { sc_j[j] = std::exp(sc_j[j] - mx); sw += sc_j[j]; }
      for (int j = 0; j <= s; ++j) sc_j[j] /= sw;
      float *ah = attn_buf.data() + hd_idx * HD;
      for (int j = 0; j <= s; ++j) {
        const float *vh = v_ring.data() + static_cast<size_t>(j) * static_cast<size_t>(Dp) + hd_idx * HD;
        for (int d = 0; d < HD; ++d) ah[d] += sc_j[j] * vh[d];
      }
    }
    matvec_tail_host(w.pfx_o, attn_buf.data(), o_buf.data());
    for (int i = 0; i < H; ++i) {
      delta_h[static_cast<size_t>(i)] = bf16_u16_to_f32(f32_to_bf16_u16(d_buf[static_cast<size_t>(i)] + o_buf[static_cast<size_t>(i)]));
    }

    const int32_t *c_s = cand_ids + static_cast<size_t>(s) * static_cast<size_t>(K);
    const float *v3_s = v3_cand_logits + static_cast<size_t>(s) * static_cast<size_t>(K);
    float *sc_out = out.cand_scores.data() + static_cast<size_t>(s) * static_cast<size_t>(K);
    std::array<std::pair<int32_t, float>, 4> top4 = {{{-1, -1e30f}, {-1, -1e30f}, {-1, -1e30f}, {-1, -1e30f}}};
    for (int k = 0; k < K; ++k) {
      lm_head_lookup_f32(c_s[k], cand_row.data());
      double dot = 0.0;
      for (int i = 0; i < H; ++i) dot += static_cast<double>(delta_h[static_cast<size_t>(i)]) * static_cast<double>(cand_row[static_cast<size_t>(i)]);
      const float logit = v3_s[k] + static_cast<float>(dot);
      sc_out[k] = logit;
      const float rv = (noise.inv_t > 0.0f)
                           ? (logit * noise.inv_t + util::gumbel(noise.key, noise.pos0 + static_cast<uint64_t>(s), c_s[k]))
                           : logit;
      for (int t = 0; t < 4; ++t) {
        if (rv > top4[static_cast<size_t>(t)].second ||
            (rv == top4[static_cast<size_t>(t)].second && (top4[static_cast<size_t>(t)].first < 0 || c_s[k] < top4[static_cast<size_t>(t)].first))) {
          for (int m = 3; m > t; --m) top4[static_cast<size_t>(m)] = top4[static_cast<size_t>(m - 1)];
          top4[static_cast<size_t>(t)] = {c_s[k], rv};
          break;
        }
      }
    }
    out.draft_tokens[static_cast<size_t>(s)] = top4[0].first;
    out.top4_cands[static_cast<size_t>(s)] = top4;
    cur_tok = top4[0].first;
  }
}

namespace {

// Fast 64-float + 16-uint32 vectorized INT4-g128 group dot (mirrors hy41_dfly21.cpp dfly_int4_g128_dot_group, L2-cached!)
SYCL_ESIMD_FUNCTION inline float tail_l2_int4_dot_group(const esimd::simd<uint32_t, 16> &pw, const float *ap, float s) {
  esimd::simd<float, 64> a_lo = esimd::block_load<float, 64>(ap);
  esimd::simd<float, 64> a_hi = esimd::block_load<float, 64>(ap + 64);
  esimd::simd<float, 16> psum = 0.0f;
  #pragma unroll
  for (int bi = 0; bi < 8; ++bi) {
    esimd::simd<float, 16> av;
    av.select<8, 1>(0) = a_lo.select<8, 8>(bi).read();
    av.select<8, 1>(8) = a_hi.select<8, 8>(bi).read();
    const esimd::simd<int32_t, 16> qi = esimd::simd<int32_t, 16>((pw >> (4 * bi)) & 0xFu) - 8;
    psum += av * esimd::convert<float>(qi);
  }
  return esimd::reduce<float>(psum, std::plus<>{}) * s;
}

SYCL_ESIMD_FUNCTION inline void tail_l2_int4_dot_group_pair(const esimd::simd<uint32_t, 16> &pw_g,
                                                            const esimd::simd<uint32_t, 16> &pw_u,
                                                            const float *ap, float sg, float su,
                                                            float &gacc, float &uacc) {
  esimd::simd<float, 64> a_lo = esimd::block_load<float, 64>(ap);
  esimd::simd<float, 64> a_hi = esimd::block_load<float, 64>(ap + 64);
  esimd::simd<float, 16> pg = 0.0f, pu = 0.0f;
  #pragma unroll
  for (int bi = 0; bi < 8; ++bi) {
    esimd::simd<float, 16> av;
    av.select<8, 1>(0) = a_lo.select<8, 8>(bi).read();
    av.select<8, 1>(8) = a_hi.select<8, 8>(bi).read();
    const esimd::simd<int32_t, 16> qg = esimd::simd<int32_t, 16>((pw_g >> (4 * bi)) & 0xFu) - 8;
    const esimd::simd<int32_t, 16> qu = esimd::simd<int32_t, 16>((pw_u >> (4 * bi)) & 0xFu) - 8;
    pg += av * esimd::convert<float>(qg);
    pu += av * esimd::convert<float>(qu);
  }
  gacc += esimd::reduce<float>(pg, std::plus<>{}) * sg;
  uacc += esimd::reduce<float>(pu, std::plus<>{}) * su;
}

// Fast 2-byte uint16_t decode for kQ8Vnni (cuts Q8 scalar loads 2x vs 1-byte loads, zero in-loop 64b mul!)
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> tail_load_q8_half16(const uint16_t *hp16, float sc) {
  esimd::simd<int32_t, 16> qv;
  #pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
    const uint32_t pair = static_cast<uint32_t>(hp16[kp * 16]);
    const int32_t lo = static_cast<int32_t>(static_cast<int8_t>(pair & 0xFFu));
    const int32_t hi = static_cast<int32_t>(static_cast<int8_t>((pair >> 8) & 0xFFu));
    qv[kp * 2 + 0] = lo;
    qv[kp * 2 + 1] = hi;
  }
  return esimd::convert<float>(qv) * sc;
}

// Coalesced partial dot over group slice [g_begin, g_end) of lm_head row safe_id (16 threads/cand!)
template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline float tail_lm_dot_slice(const Hy41TailLmHeadView &lm, int32_t safe_id,
                                                   const bf16 *h_final, int H, int part, int parts) {
  esimd::simd<float, 16> acc = 0.0f;
  if (lm.kind == TailLmKind::kBf16) {
    const int n16 = H >> 4;
    const int i0 = (part * n16) / parts;
    const int i1 = ((part + 1) * n16) / parts;
    const bf16 *row = reinterpret_cast<const bf16 *>(lm.w) + static_cast<size_t>(safe_id) * static_cast<size_t>(H) + static_cast<size_t>(i0) * 16u;
    const bf16 *hp = h_final + static_cast<size_t>(i0) * 16u;
    esimd::simd<float, 32> acc32 = 0.0f;
    int i = i0;
    for (; i + 1 < i1; i += 2) {
      acc32 += esimd::convert<float>(esimd::block_load<bf16, 32>(hp)) * esimd::convert<float>(tail_load<bf16, 32, StreamL2>(row));
      hp += 32;
      row += 32;
    }
    acc = acc32.select<16, 1>(0) + acc32.select<16, 1>(16);
    if (i < i1) {
      acc += esimd::convert<float>(esimd::block_load<bf16, 16>(hp)) * esimd::convert<float>(esimd::block_load<bf16, 16>(row));
    }
  } else if (lm.kind == TailLmKind::kInt4Soa16) {
    const int tile = safe_id >> 4;
    const int lane = safe_id & 15;
    const int n_grp = H >> 7;
    const int g0 = (part * n_grp) / parts;
    const int g1 = ((part + 1) * n_grp) / parts;
    const size_t base_blk = static_cast<size_t>(tile) * static_cast<size_t>(n_grp) + static_cast<size_t>(g0);
    const uint32_t *gp = reinterpret_cast<const uint32_t *>(lm.w) + base_blk * 256u + static_cast<size_t>(lane);
    const bf16 *sp = reinterpret_cast<const bf16 *>(lm.sc) + base_blk * 16u + static_cast<size_t>(lane);
    const bf16 *hp = h_final + static_cast<size_t>(g0) * 128u;
    for (int g = g0; g < g1; ++g) {
      const float sc = static_cast<float>(*sp);
      const uint32_t *kp = gp;
      esimd::simd<float, 16> gacc = 0.0f;
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t w_lo = kp[0];
        const uint32_t w_hi = kp[16];
        esimd::simd<int32_t, 16> qv;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
          qv[b] = static_cast<int32_t>((w_lo >> (b * 4)) & 0xFu) - 8;
          qv[8 + b] = static_cast<int32_t>((w_hi >> (b * 4)) & 0xFu) - 8;
        }
        gacc += esimd::convert<float>(esimd::block_load<bf16, 16>(hp)) * esimd::convert<float>(qv);
        kp += 32;
        hp += 16;
      }
      acc += gacc * sc;
      gp += 256;
      sp += 16;
    }
  } else if (lm.kind == TailLmKind::kQ8Vnni) {
    const int tile = safe_id >> 4;
    const int lane = safe_id & 15;
    const int ng = H >> 5;
    const int g0 = (part * ng) / parts;
    const int g1 = ((part + 1) * ng) / parts;
    const size_t base_blk = static_cast<size_t>(tile) * static_cast<size_t>(ng) + static_cast<size_t>(g0);
    const uint16_t *bp16 = reinterpret_cast<const uint16_t *>(lm.w) + base_blk * 256u + static_cast<size_t>(lane);
    const bf16 *sp = reinterpret_cast<const bf16 *>(lm.sc) + base_blk * 16u + static_cast<size_t>(lane);
    const bf16 *hp = h_final + static_cast<size_t>(g0) * 32u;
    for (int g = g0; g < g1; ++g) {
      const float sc = static_cast<float>(*sp);
      const esimd::simd<float, 16> v0 = tail_load_q8_half16(bp16, sc);
      const esimd::simd<float, 16> v1 = tail_load_q8_half16(bp16 + 128, sc);
      acc += esimd::convert<float>(esimd::block_load<bf16, 16>(hp)) * v0;
      acc += esimd::convert<float>(esimd::block_load<bf16, 16>(hp + 16)) * v1;
      bp16 += 256;
      sp += 16;
      hp += 32;
    }
  } else {
    const int n_kb = H >> 7;
    const int g0 = (part * n_kb) / parts;
    const int g1 = ((part + 1) * n_kb) / parts;
    const uint8_t *qr = reinterpret_cast<const uint8_t *>(lm.w) + static_cast<size_t>(safe_id) * static_cast<size_t>(H) + static_cast<size_t>(g0) * 128u;
    const bf16 *sr = reinterpret_cast<const bf16 *>(lm.sc) + static_cast<size_t>(safe_id >> 7) * static_cast<size_t>(n_kb);
    const bf16 *hp = h_final + static_cast<size_t>(g0) * 128u;
    for (int g = g0; g < g1; ++g) {
      const float sc = static_cast<float>(sr[g]);
      esimd::simd<float, 16> gacc = 0.0f;
      for (int kb = 0; kb < 8; ++kb) {
        esimd::simd<float, 16> wv;
        #pragma unroll
        for (int b = 0; b < 16; ++b) wv[b] = lm.lut[qr[b]];
        gacc += esimd::convert<float>(esimd::block_load<bf16, 16>(hp)) * wv;
        qr += 16;
        hp += 16;
      }
      acc += gacc * sc;
    }
  }
  return esimd::reduce<float>(acc, std::plus<>{});
}

}  // namespace

void Hy41CausalTailV4::forward_step_additive_gpu(
    sycl::queue &q, int step, const Hy41TailGraphIn *d_in,
    const float *d_h_raw_step_f32, const int32_t *d_cand_ids_step,
    const float *d_v3_cand_logits_step, const uint16_t *d_embed_bf16,
    const Hy41TailLmHeadView &lm_view, Hy41TailGraphOut *d_out) {
  if (!impl_->gpu_q) throw std::logic_error("hy41_tail_v4: forward_step_additive_gpu called on CPU-mode instance");
  const auto &cfg = impl_->cfg;
  const int H = cfg.hidden_size;
  const int It = cfg.tail_intermediate_size;
  const int Dp = cfg.tail_pfx_dim;
  const int NH = cfg.tail_num_heads;
  const int HD = cfg.tail_head_dim;
  const int K = cfg.k_cand;
  if (step < 0 || step >= cfg.block_proposals) throw std::invalid_argument("hy41_tail_v4: invalid step");
  if ((H & 127) != 0 || (It & 127) != 0 || (Dp & 127) != 0) throw std::invalid_argument("hy41_tail_v4: dims must be multiple of 128");
  if (!lm_view.w || lm_view.vocab_size <= 0 ||
      (lm_view.kind != TailLmKind::kBf16 && !lm_view.sc) ||
      (lm_view.kind == TailLmKind::kFp8Block128 && !lm_view.lut)) {
    throw std::invalid_argument("hy41_tail_v4: invalid lm_view pointers");
  }

  // 1. Parallel Triple RMSNorm (3 WGs x 16 threads = 48 threads, SLM variance reduce, uint16_t Q8 decode!)
  const TailTripleNormViewArgs a_tn{
      d_h_raw_step_f32, reinterpret_cast<const bf16 *>(d_embed_bf16), lm_view,
      impl_->d_h_norm, impl_->d_e_norm, impl_->d_l_norm,
      d_in, impl_->d_cur_tok, impl_->d_cat, H, step, cfg.rms_norm_eps};
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41TailTripleNorm16K>(
        sycl::nd_range<1>(sycl::range<1>(3u * 16u), sycl::range<1>(16u)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<16 * sizeof(float)>();
          const int seg = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int32_t tid = (a_tn.step == 0) ? a_tn.in_ptr->anchor_tok : a_tn.cur_tok[0];
          const int32_t safe_id = (tid >= 0 && tid < a_tn.lm.vocab_size) ? tid : 0;
          float *dst = a_tn.cat_out + static_cast<size_t>(seg) * static_cast<size_t>(a_tn.H);
          const float *nw = (seg == 0) ? a_tn.h_norm : (seg == 1 ? a_tn.e_norm : a_tn.l_norm);

          const int n16 = a_tn.H >> 4;
          const int i0 = (part * n16) / 16;
          const int i1 = ((part + 1) * n16) / 16;
          esimd::simd<float, 16> ss = 0.0f;

          if (seg == 0) {
            for (int i = i0; i < i1; ++i) {
              const int off = i * 16;
              const esimd::simd<float, 16> v = esimd::convert<float>(esimd::convert<bf16>(esimd::block_load<float, 16>(a_tn.h_base_f32 + off)));
              esimd::block_store<float, 16>(dst + off, v);
              ss += v * v;
            }
          } else if (seg == 1) {
            const bf16 *src = a_tn.embed_tbl + static_cast<size_t>(safe_id) * static_cast<size_t>(a_tn.H);
            for (int i = i0; i < i1; ++i) {
              const int off = i * 16;
              const esimd::simd<float, 16> v = esimd::convert<float>(esimd::block_load<bf16, 16>(src + off));
              esimd::block_store<float, 16>(dst + off, v);
              ss += v * v;
            }
          } else if (a_tn.lm.kind == TailLmKind::kBf16) {
            const bf16 *src = reinterpret_cast<const bf16 *>(a_tn.lm.w) + static_cast<size_t>(safe_id) * static_cast<size_t>(a_tn.H);
            for (int i = i0; i < i1; ++i) {
              const int off = i * 16;
              const esimd::simd<float, 16> v = esimd::convert<float>(esimd::block_load<bf16, 16>(src + off));
              esimd::block_store<float, 16>(dst + off, v);
              ss += v * v;
            }
          } else if (a_tn.lm.kind == TailLmKind::kQ8Vnni) {
            const int tile = safe_id >> 4, lane = safe_id & 15, ng = a_tn.H >> 5;
            const int g0 = (part * ng) / 16, g1 = ((part + 1) * ng) / 16;
            const size_t base_blk = static_cast<size_t>(tile) * static_cast<size_t>(ng) + static_cast<size_t>(g0);
            const uint16_t *bp16 = reinterpret_cast<const uint16_t *>(a_tn.lm.w) + base_blk * 256u + static_cast<size_t>(lane);
            const bf16 *sp = reinterpret_cast<const bf16 *>(a_tn.lm.sc) + base_blk * 16u + static_cast<size_t>(lane);
            float *dp = dst + static_cast<size_t>(g0) * 32u;
            for (int g = g0; g < g1; ++g) {
              const float sc = static_cast<float>(*sp);
              const esimd::simd<float, 16> v0 = tail_load_q8_half16(bp16, sc);
              const esimd::simd<float, 16> v1 = tail_load_q8_half16(bp16 + 128, sc);
              esimd::block_store<float, 16>(dp, v0);
              esimd::block_store<float, 16>(dp + 16, v1);
              ss += v0 * v0 + v1 * v1;
              bp16 += 256; sp += 16; dp += 32;
            }
          } else if (a_tn.lm.kind == TailLmKind::kInt4Soa16) {
            const int tile = safe_id >> 4, lane = safe_id & 15, n_grp = a_tn.H >> 7;
            const int g0 = (part * n_grp) / 16, g1 = ((part + 1) * n_grp) / 16;
            const size_t base_blk = static_cast<size_t>(tile) * static_cast<size_t>(n_grp) + static_cast<size_t>(g0);
            const uint32_t *gp = reinterpret_cast<const uint32_t *>(a_tn.lm.w) + base_blk * 256u + static_cast<size_t>(lane);
            const bf16 *sp = reinterpret_cast<const bf16 *>(a_tn.lm.sc) + base_blk * 16u + static_cast<size_t>(lane);
            float *dp = dst + static_cast<size_t>(g0) * 128u;
            for (int g = g0; g < g1; ++g) {
              const float sc = static_cast<float>(*sp);
              const uint32_t *kp = gp;
              for (int kb = 0; kb < 8; ++kb) {
                const uint32_t w_lo = kp[0], w_hi = kp[16];
                esimd::simd<int32_t, 16> qv;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                  qv[b] = static_cast<int32_t>((w_lo >> (b * 4)) & 0xFu) - 8;
                  qv[8 + b] = static_cast<int32_t>((w_hi >> (b * 4)) & 0xFu) - 8;
                }
                const esimd::simd<float, 16> v = esimd::convert<float>(qv) * sc;
                esimd::block_store<float, 16>(dp, v);
                ss += v * v;
                kp += 32; dp += 16;
              }
              gp += 256; sp += 16;
            }
          } else {
            const int n_kb = a_tn.H >> 7;
            const int g0 = (part * n_kb) / 16, g1 = ((part + 1) * n_kb) / 16;
            const uint8_t *qr = reinterpret_cast<const uint8_t *>(a_tn.lm.w) + static_cast<size_t>(safe_id) * static_cast<size_t>(a_tn.H) + static_cast<size_t>(g0) * 128u;
            const bf16 *sr = reinterpret_cast<const bf16 *>(a_tn.lm.sc) + static_cast<size_t>(safe_id >> 7) * static_cast<size_t>(n_kb);
            float *dp = dst + static_cast<size_t>(g0) * 128u;
            for (int g = g0; g < g1; ++g) {
              const float sc = static_cast<float>(sr[g]);
              for (int kb = 0; kb < 8; ++kb) {
                esimd::simd<float, 16> v;
                #pragma unroll
                for (int b = 0; b < 16; ++b) v[b] = a_tn.lm.lut[qr[b]] * sc;
                esimd::block_store<float, 16>(dp, v);
                ss += v * v;
                qr += 16; dp += 16;
              }
            }
          }

          const float part_ss = esimd::reduce<float>(ss, std::plus<>{});
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(part * 4)),
                                       esimd::simd<float, 1>(part_ss));
          esimd::barrier();
          const esimd::simd<float, 16> all_ss = esimd::slm_block_load<float, 16>(0u);
          const float tot_ss = esimd::reduce<float>(all_ss, std::plus<>{});
          const float inv = esimd::rsqrt(esimd::simd<float, 1>(tot_ss / static_cast<float>(a_tn.H) + a_tn.eps))[0];
          for (int i = i0; i < i1; ++i) {
            const int off = i * 16;
            const esimd::simd<float, 16> v = esimd::block_load<float, 16>(dst + off);
            const esimd::simd<float, 16> w = esimd::block_load<float, 16>(nw + off);
            esimd::block_store<float, 16>(dst + off, v * inv * w);
          }
        });
  });

  // 2. L2-Cached Packed 16-Row x 2-Split-K Gate+Up SwiGLU (64 WGs x 32T = 2048 threads = 100% BMG-G31 occupancy!)
  const TailGateUpL2Args a_gu{impl_->d_cat, impl_->d_gate.pk, impl_->d_gate.sc,
                              impl_->d_up.pk, impl_->d_up.sc, impl_->d_mid, It, (3 * H) >> 7, (3 * H) >> 3};
  tail_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41TailGateUpSwiGluL2K<StreamL2>>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(It) * 2u), sycl::range<1>(32u)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<64 * sizeof(float)>();
          const int tid = static_cast<int>(it.get_local_id(0));
          const int row_in_wg = tid >> 1;  // 0..15
          const int part = tid & 1;        // 0..1
          const int r = static_cast<int>(it.get_group(0)) * 16 + row_in_wg;
          const int g0 = (part * a_gu.ng) >> 1;
          const int g1 = ((part + 1) * a_gu.ng) >> 1;
          const size_t row_pk = static_cast<size_t>(r) * static_cast<size_t>(a_gu.pk_cols) + static_cast<size_t>(g0) * 16u;
          const size_t row_sc = static_cast<size_t>(r) * static_cast<size_t>(a_gu.ng) + static_cast<size_t>(g0);
          const uint32_t *gp = a_gu.g_pk + row_pk;
          const bf16 *gs = a_gu.g_sc + row_sc;
          const uint32_t *up = a_gu.u_pk + row_pk;
          const bf16 *us = a_gu.u_sc + row_sc;
          const float *ap = a_gu.cat_in + static_cast<size_t>(g0) * 128u;
          float gacc = 0.0f, uacc = 0.0f;
          for (int g = g0; g < g1; ++g) {
            const esimd::simd<uint32_t, 16> pw_g = tail_load<uint32_t, 16, StreamL2>(gp);
            const esimd::simd<uint32_t, 16> pw_u = tail_load<uint32_t, 16, StreamL2>(up);
            tail_l2_int4_dot_group_pair(pw_g, pw_u, ap, static_cast<float>(*gs), static_cast<float>(*us), gacc, uacc);
            gp += 16u; gs += 1u; up += 16u; us += 1u; ap += 128u;
          }
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((row_in_wg * 4 + part) * 4)),
                                       esimd::simd<float, 1>(gacc));
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((row_in_wg * 4 + 2 + part) * 4)),
                                       esimd::simd<float, 1>(uacc));
          esimd::barrier();
          if (part == 0) {
            const esimd::simd<float, 4> sv = esimd::slm_block_load<float, 4>(static_cast<uint32_t>(row_in_wg * 16));
            const float gv = static_cast<float>(sv[0]) + static_cast<float>(sv[1]);
            const float uv = static_cast<float>(sv[2]) + static_cast<float>(sv[3]);
            a_gu.mid_out[r] = (gv / (1.0f + sycl::exp(-gv))) * uv;
          }
        });
    });
  });

  // 3. L2-Cached Zero-SLM Zero-Barrier Down Proj (96 WGs x 32T = 3072 threads, 1 row/thread, 100% occupancy!)
  const TailDownDeltaL2Args a_dn{impl_->d_mid, impl_->d_down.pk, impl_->d_down.sc, d_h_raw_step_f32,
                                 impl_->d_down_delta, impl_->d_m, H, It >> 7, It >> 3};
  tail_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41TailDownDeltaL2K<StreamL2>>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(H)), sycl::range<1>(32u)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int r = static_cast<int>(it.get_global_id(0));
          const uint32_t *dp = a_dn.d_pk + static_cast<size_t>(r) * static_cast<size_t>(a_dn.pk_cols);
          const bf16 *ds = a_dn.d_sc + static_cast<size_t>(r) * static_cast<size_t>(a_dn.ng);
          const float *ap = a_dn.mid_in;
          float d = 0.0f;
          for (int g = 0; g < a_dn.ng; ++g) {
            d += tail_l2_int4_dot_group(tail_load<uint32_t, 16, StreamL2>(dp), ap, static_cast<float>(*ds));
            dp += 16u; ds += 1u; ap += 128u;
          }
          a_dn.down_delta_out[r] = d;
          a_dn.m_out[r] = static_cast<float>(static_cast<bf16>(a_dn.h_base_f32[r])) + d;
        });
    });
  });

  // 4. Parallel 16-thread PfxNorm (replaces 1-thread serial norm!)
  const TailDownNormArgs a_pn{impl_->d_mid, impl_->d_down.pk, impl_->d_down.sc, nullptr,
                              impl_->d_pfx_norm, impl_->d_m, impl_->d_pfx_in, H, It, cfg.rms_norm_eps};
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41TailPfxNorm16K>(
        sycl::nd_range<1>(sycl::range<1>(16u), sycl::range<1>(16u)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<16 * sizeof(float)>();
          const int part = static_cast<int>(it.get_local_id(0));
          const int n16 = a_pn.H >> 4;
          const int i0 = (part * n16) / 16, i1 = ((part + 1) * n16) / 16;
          esimd::simd<float, 16> ss = 0.0f;
          for (int i = i0; i < i1; ++i) {
            const esimd::simd<float, 16> v = esimd::block_load<float, 16>(a_pn.m_out + i * 16);
            ss += v * v;
          }
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(part * 4)),
                                       esimd::simd<float, 1>(esimd::reduce<float>(ss, std::plus<>{})));
          esimd::barrier();
          const float tot_ss = esimd::reduce<float>(esimd::slm_block_load<float, 16>(0u), std::plus<>{});
          const float inv = esimd::rsqrt(esimd::simd<float, 1>(tot_ss / static_cast<float>(a_pn.H) + a_pn.eps))[0];
          for (int i = i0; i < i1; ++i) {
            const int off = i * 16;
            const esimd::simd<float, 16> v = esimd::block_load<float, 16>(a_pn.m_out + off);
            const esimd::simd<float, 16> w = esimd::block_load<float, 16>(a_pn.pfx_norm + off);
            esimd::block_store<float, 16>(a_pn.pfx_in_out + off, v * inv * w);
          }
        });
  });

  // 5. L2-Cached Zero-SLM Zero-Barrier Pfx QKV (3*Dp = 3072 threads = 96 WGs x 32T, 1 matrix-row/thread!)
  const TailPfxQkvL2Args a_qkv{impl_->d_pfx_in, impl_->d_pfx_q.pk, impl_->d_pfx_q.sc,
                               impl_->d_pfx_k.pk, impl_->d_pfx_k.sc, impl_->d_pfx_v.pk, impl_->d_pfx_v.sc,
                               impl_->d_q, impl_->d_k_ring, impl_->d_v_ring, Dp, H >> 7, H >> 3, step};
  tail_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41TailPfxQkvL2K<StreamL2>>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(Dp) * 3u), sycl::range<1>(32u)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int idx = static_cast<int>(it.get_global_id(0));
          const int mat = (idx < a_qkv.D_pfx) ? 0 : ((idx < 2 * a_qkv.D_pfx) ? 1 : 2);
          const int r = idx - mat * a_qkv.D_pfx;
          const uint32_t *wp_base = (mat == 0) ? a_qkv.q_pk : (mat == 1 ? a_qkv.k_pk : a_qkv.v_pk);
          const bf16 *ws_base = (mat == 0) ? a_qkv.q_sc : (mat == 1 ? a_qkv.k_sc : a_qkv.v_sc);
          const uint32_t *wp = wp_base + static_cast<size_t>(r) * static_cast<size_t>(a_qkv.pk_cols);
          const bf16 *ws = ws_base + static_cast<size_t>(r) * static_cast<size_t>(a_qkv.ng);
          const float *ap = a_qkv.pfx_in;
          float acc = 0.0f;
          for (int g = 0; g < a_qkv.ng; ++g) {
            acc += tail_l2_int4_dot_group(tail_load<uint32_t, 16, StreamL2>(wp), ap, static_cast<float>(*ws));
            wp += 16u; ws += 1u; ap += 128u;
          }
          if (mat == 0) {
            a_qkv.q_out[r] = acc;
          } else {
            const size_t off = static_cast<size_t>(a_qkv.step) * static_cast<size_t>(a_qkv.D_pfx) + static_cast<size_t>(r);
            if (mat == 1) a_qkv.k_ring[off] = acc;
            else a_qkv.v_ring[off] = acc;
          }
        });
    });
  });

  // 6. Hoisted 1-WG 8-Head ALiBi Attention (computed ONCE instead of 3,072x redundantly!)
  const TailPfxAttn1WgArgs a_at{impl_->d_q, impl_->d_k_ring, impl_->d_v_ring, impl_->d_attn_tmp, NH, HD, Dp, step};
  q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41TailPfxAttn1WgK>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(NH)), sycl::range<1>(static_cast<size_t>(NH))),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int hd_idx = static_cast<int>(it.get_local_id(0));
          const float scale = 1.0f / sycl::sqrt(static_cast<float>(a_at.HD));
          const float denom = static_cast<float>(a_at.NH > 1 ? (a_at.NH - 1) : 1);
          const float slope = -0.25f * sycl::exp2(static_cast<float>(hd_idx) / denom);
          const float *qh = a_at.q_cur + hd_idx * a_at.HD;
          float w_j[8];
          float mx = -1e30f;
          for (int j = 0; j <= a_at.step; ++j) {
            const float *kh = a_at.k_ring + static_cast<size_t>(j) * static_cast<size_t>(a_at.D_pfx) + hd_idx * a_at.HD;
            esimd::simd<float, 16> d16 = 0.0f;
            for (int d = 0; d < a_at.HD; d += 16) {
              d16 += esimd::block_load<float, 16>(qh + d) * esimd::block_load<float, 16>(kh + d);
            }
            const float sc_val = esimd::reduce<float>(d16, std::plus<>{}) * scale + slope * static_cast<float>(a_at.step - j);
            w_j[j] = sc_val;
            if (sc_val > mx) mx = sc_val;
          }
          float sum_w = 0.0f;
          for (int j = 0; j <= a_at.step; ++j) { w_j[j] = sycl::exp(w_j[j] - mx); sum_w += w_j[j]; }
          const float inv_w = 1.0f / sum_w;
          for (int j = 0; j <= a_at.step; ++j) w_j[j] *= inv_w;
          float *ah = a_at.attn_out + hd_idx * a_at.HD;
          for (int d = 0; d < a_at.HD; d += 16) {
            esimd::simd<float, 16> av = 0.0f;
            for (int j = 0; j <= a_at.step; ++j) {
              const float *vh = a_at.v_ring + static_cast<size_t>(j) * static_cast<size_t>(a_at.D_pfx) + hd_idx * a_at.HD + d;
              av += w_j[j] * esimd::block_load<float, 16>(vh);
            }
            esimd::block_store<float, 16>(ah + d, av);
          }
        });
  });

  // 7. L2-Cached Zero-SLM Zero-Barrier Pfx Out (96 WGs x 32T = 3072 threads, 1 row/thread, 100% occupancy!)
  const TailPfxODeltaL2Args a_po{impl_->d_attn_tmp, impl_->d_pfx_o.pk, impl_->d_pfx_o.sc,
                                 impl_->d_down_delta, impl_->d_h_fin, H, Dp >> 7, Dp >> 3};
  tail_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41TailPfxODeltaL2K<StreamL2>>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(H)), sycl::range<1>(32u)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int r = static_cast<int>(it.get_global_id(0));
          const uint32_t *op = a_po.o_pk + static_cast<size_t>(r) * static_cast<size_t>(a_po.pk_cols);
          const bf16 *os = a_po.o_sc + static_cast<size_t>(r) * static_cast<size_t>(a_po.ng);
          const float *ap = a_po.attn_in;
          float acc = 0.0f;
          for (int g = 0; g < a_po.ng; ++g) {
            acc += tail_l2_int4_dot_group(tail_load<uint32_t, 16, StreamL2>(op), ap, static_cast<float>(*os));
            op += 16u; os += 1u; ap += 128u;
          }
          a_po.delta_h_out[r] = static_cast<bf16>(a_po.down_delta_in[r] + acc);
        });
    });
  });

  // 8. 16-Way Parallel Candidate Gather-Dot-Add (256 WGs x 16T = 4096 threads, uint16_t Q8 / uint32_t INT4!)
  const TailGatherAddArgs a_ga{impl_->d_h_fin, lm_view, d_cand_ids_step, d_v3_cand_logits_step, impl_->d_scores, H, K};
  tail_dispatch_stream(q, [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Hy41TailGatherAdd16K<StreamL2>>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(K) * 16u), sycl::range<1>(16u)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<16 * sizeof(float)>();
          const int k = static_cast<int>(it.get_group(0));
          const int part = static_cast<int>(it.get_local_id(0));
          const int32_t tid = a_ga.cand_ids[k];
          const int32_t safe_id = (tid >= 0 && tid < a_ga.lm.vocab_size) ? tid : 0;
          const float ps = tail_lm_dot_slice<StreamL2>(a_ga.lm, safe_id, a_ga.delta_h, a_ga.H, part, 16);
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(part * 4)), esimd::simd<float, 1>(ps));
          esimd::barrier();
          if (part == 0) {
            const float delta = esimd::reduce<float>(esimd::slm_block_load<float, 16>(0u), std::plus<>{});
            a_ga.scores_out[k] = a_ga.v3_logits[k] + delta;
          }
        });
    });
  });

  // 9. Coupled Gumbel-Max / Greedy Top-4 + Top-256 Calibrated Softmax cprob
  const TailPickTop4GraphArgs a_pk{d_cand_ids_step, impl_->d_scores, d_in, impl_->d_cur_tok, d_out, K, step};
  submit_tail_pick_top4_graph(q, a_pk);
}

}  // namespace xenithium::arch::hy41
