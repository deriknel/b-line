// B-Line · Native SYCL/ESIMD Battlemage (Xe2 BMG-G31) kernels for inclusionAI/Ling-3.3-flash.
// Strict Xe2 discipline:
//   - Every kernel argument struct <= 512 B (verified via static_assert).
//   - .st.uc (L1 streaming / L2 uncached) ALWAYS gated by !ext_oneapi_is_integrated_gpu.
//   - lm_head uses stream_l2=false (cached).
//   - Zero FP64 ops on GPU; interleaved RoPE uses host-FP64-exact cos/sin tables (ZERO native/esimd sin/cos!).
//   - Compact SIMD-16 working sets to guarantee 0 BMG register spills.
#include "xenithium/arch/ling33/kernels_esimd.hpp"
#include "xenithium/kernels/hadamard.hpp"
#include "../nemochonk/iq_grids.hpp"
#include "../nemotron_h/iq2xs_grid.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace xenithium::arch::ling33 {

namespace esimd = sycl::ext::intel::esimd;

namespace {

constexpr auto kHintCached = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
};

constexpr auto kHintStUc = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
};

template <typename T, int N, bool StreamL2>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> load_maybe_stream(const T *ptr) {
  if constexpr (StreamL2) {
    return esimd::block_load<T, N>(ptr, kHintStUc);
  } else {
    return esimd::block_load<T, N>(ptr, kHintCached);
  }
}

SYCL_ESIMD_FUNCTION inline float hsum16(esimd::simd<float, 16> v) {
  esimd::simd<float, 8> a = v.select<8, 1>(0) + v.select<8, 1>(8);
  esimd::simd<float, 4> b = a.select<4, 1>(0) + a.select<4, 1>(4);
  esimd::simd<float, 2> c = b.select<2, 1>(0) + b.select<2, 1>(2);
  return c[0] + c[1];
}

SYCL_ESIMD_FUNCTION inline float hsum32(esimd::simd<float, 32> v) {
  return hsum16(v.select<16, 1>(0) + v.select<16, 1>(16));
}

SYCL_ESIMD_FUNCTION inline float fp16_bits_to_f32(uint16_t h) {
  sycl::half hh = sycl::bit_cast<sycl::half>(h);
  return static_cast<float>(hh);
}

SYCL_ESIMD_FUNCTION inline uint16_t f32_to_fp16_bits(float f) {
  sycl::half hh = static_cast<sycl::half>(f);
  return sycl::bit_cast<uint16_t>(hh);
}

SYCL_ESIMD_FUNCTION inline float scalar_sigmoid(float x) {
  const esimd::simd<float, 1> nx(-x);
  return 1.0f / (1.0f + esimd::exp(nx)[0]);
}

SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> vec16_sigmoid(esimd::simd<float, 16> x) {
  return 1.0f / (1.0f + esimd::exp(-x));
}

SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> vec16_silu(esimd::simd<float, 16> x) {
  return x / (1.0f + esimd::exp(-x));
}

SYCL_ESIMD_FUNCTION inline float scalar_swiglu_clamped(float g, float u, float limit) {
  if (limit > 0.0f) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
  }
  return (g * scalar_sigmoid(g)) * u;
}

inline uint16_t host_u8_to_bf16_bits(uint8_t v) {
  float f = static_cast<float>(v);
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<uint16_t>(u >> 16);
}

inline void build_iq3s_table(uint64_t out[512]) {
  for (int i = 0; i < 512; ++i) {
    const uint32_t g = xenithium::nemochonk::iq::kIq3sGrid[i];
    const uint64_t b0 = host_u8_to_bf16_bits(static_cast<uint8_t>((g >> 0) & 0xFFu));
    const uint64_t b1 = host_u8_to_bf16_bits(static_cast<uint8_t>((g >> 8) & 0xFFu));
    const uint64_t b2 = host_u8_to_bf16_bits(static_cast<uint8_t>((g >> 16) & 0xFFu));
    const uint64_t b3 = host_u8_to_bf16_bits(static_cast<uint8_t>((g >> 24) & 0xFFu));
    out[i] = b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);
  }
}

inline void build_iq2_table(const uint64_t *src, int n, uint64_t *out) {
  for (int i = 0; i < n; ++i) {
    const uint64_t g = src[i];
    uint64_t lo = 0, hi = 0;
    for (int j = 0; j < 4; ++j) {
      lo |= static_cast<uint64_t>(host_u8_to_bf16_bits(static_cast<uint8_t>((g >> (8 * j)) & 0xFFu))) << (16 * j);
      hi |= static_cast<uint64_t>(host_u8_to_bf16_bits(static_cast<uint8_t>((g >> (8 * (j + 4))) & 0xFFu))) << (16 * j);
    }
    out[2 * i + 0] = lo;
    out[2 * i + 1] = hi;
  }
}

// Kernel name tags
struct Ling33RmsNormK;
struct Ling33KdaStepK;
struct Ling33KdaPrefillK;
struct Ling33CsaQAbsorbK;
struct Ling33CsaVExpandK;
struct Ling33CsaKvWriteK;
struct Ling33CsaMlaStepK;
struct Ling33CsaKvWritePrefillK;
struct Ling33CsaMlaPrefillK;
struct Ling33CsaSplitKvWriteK;
struct Ling33CsaMlaSplitK;
struct Ling33CsaMlaMergeK;
struct Ling33RouteAndBinSmallK;
template <bool StreamL2> struct Ling33MoeVerifyBinnedInt4GuK;
template <bool StreamL2> struct Ling33MoeVerifyBinnedInt4DnK;
struct Ling33KdaSpecTapeK;
struct Ling33KdaCommitStatesK;
struct Ling33RouteNoauxTcK;
struct Ling33SwigluClampedK;
template <bool StreamL2> struct Ling33DenseQ8GemvK;
template <bool StreamL2> struct Ling33MoeInt4GuK;
template <bool StreamL2> struct Ling33MoeInt4DnK;
template <int IqKind, bool StreamL2> struct Ling33MoeIqGuK;
template <int IqKind, bool StreamL2> struct Ling33MoeIqDnK;
struct Ling33WireI8PackK;
struct Ling33WireI8ReduceAddK;

// Compact POD argument structs (every struct strictly <= 512 bytes)
struct RmsNormArgs {
  bf16 *x_inout;
  const bf16 *res_add;
  const float *weight;
  bf16 *out;
  int rows;
  int hidden;
  float eps;
};
static_assert(sizeof(RmsNormArgs) <= 512, "RmsNormArgs <= 512 B");

struct KdaStepArgs {
  const int32_t *slots_dev;
  const bf16 *q_raw;
  const bf16 *k_raw;
  const bf16 *v_raw;
  const bf16 *f_raw;
  const float *b_raw;
  const bf16 *g_raw;
  const float *q_conv_w;
  const float *k_conv_w;
  const float *v_conv_w;
  const float *a_log;
  const float *dt_bias;
  const float *o_norm_w;
  float *q_conv_state;
  float *k_conv_state;
  float *v_conv_state;
  float *rec_state;
  bf16 *out_bf16;
  int rows;
  int n_heads;
  int head_dim;
  int conv_k;
  int dt_per_head;
  float lower_bound;
  float eps;
};
static_assert(sizeof(KdaStepArgs) <= 512, "KdaStepArgs <= 512 B");

struct CsaQAbsorbArgs {
  const bf16 *q_b_out;
  const bf16 *w_kc;
  bf16 *q_absorbed_out;
  bf16 *q_pe_out;
  int rows;
  int n_heads;
  int qk_nope;
  int qk_rope;
  int kv_lora;
};
static_assert(sizeof(CsaQAbsorbArgs) <= 512, "CsaQAbsorbArgs <= 512 B");

struct CsaVExpandArgs {
  const bf16 *ctx_latent;
  const bf16 *w_vc;
  bf16 *ctx_v_out;
  int rows;
  int n_heads;
  int kv_lora;
  int v_head;
};
static_assert(sizeof(CsaVExpandArgs) <= 512, "CsaVExpandArgs <= 512 B");

struct CsaMlaArgs {
  const int32_t *slots_dev;
  const int32_t *pos_dev;
  const bf16 *q_absorbed;
  const bf16 *q_pe_in;
  const bf16 *kv_latent_in;
  const bf16 *k_pe_in;
  const bf16 *g_gate_in;
  const float *rope_cos;
  const float *rope_sin;
  int8_t *kv_cache_i8;
  uint16_t *kv_scale_f16;
  bf16 *ctx_latent_out;
  int rows;
  int max_ctx;
  int n_heads;
  int kv_lora_rank;
  int qk_rope_dim;
  int kv_int4;
  float attn_scale;
};
static_assert(sizeof(CsaMlaArgs) <= 512, "CsaMlaArgs <= 512 B");

struct RouteArgs {
  const bf16 *router_logits;
  const float *expert_bias;
  int32_t *topk_ids_out;
  float *topk_w_out;
  int rows;
  int n_experts;
  int n_groups;
  int topk_group;
  int topk;
  int norm_topk_prob;
  float routed_scaling_factor;
};
static_assert(sizeof(RouteArgs) <= 512, "RouteArgs <= 512 B");

struct SwigluArgs {
  const bf16 *gate_up;
  bf16 *act_out;
  int rows;
  int inter_dim;
  float limit;
};
static_assert(sizeof(SwigluArgs) <= 512, "SwigluArgs <= 512 B");

struct DenseQ8Args {
  const bf16 *x_in;
  const int8_t *w_q8;
  const float *w_scale;
  bf16 *y_out;
  int rows;
  int out_dim;
  int in_dim;
  int add_to_out;
};
static_assert(sizeof(DenseQ8Args) <= 512, "DenseQ8Args <= 512 B");

struct MoeInt4GuArgs {
  const bf16 *x_in;
  const int32_t *topk_ids;
  const uint32_t *gu_pk;
  const uint16_t *gu_sc;
  const uint32_t *cold_gu_pk;
  const uint16_t *cold_gu_sc;
  bf16 *act_scratch;
  int rows;
  int topk;
  int hidden;
  int moe_inter;
  int expert_begin;
  int hot_count;
  int total_count;
  float swiglu_limit;
};
static_assert(sizeof(MoeInt4GuArgs) <= 512, "MoeInt4GuArgs <= 512 B");

struct MoeInt4DnArgs {
  const bf16 *act_scratch;
  const int32_t *topk_ids;
  const float *topk_w;
  const uint32_t *dn_pk;
  const uint16_t *dn_sc;
  const uint32_t *cold_dn_pk;
  const uint16_t *cold_dn_sc;
  float *out_f32_accum;
  int rows;
  int topk;
  int hidden;
  int moe_inter;
  int expert_begin;
  int hot_count;
  int total_count;
};
static_assert(sizeof(MoeInt4DnArgs) <= 512, "MoeInt4DnArgs <= 512 B");

struct MoeIqGuArgs {
  const bf16 *x_in;
  const int32_t *topk_ids;
  const uint16_t *gu_iq;
  const uint16_t *cold_gu_iq;
  const uint64_t *grid_bf16;
  const uint8_t *ksigns_128;
  bf16 *act_scratch;
  int rows;
  int topk;
  int hidden;
  int moe_inter;
  int expert_begin;
  int hot_count;
  int total_count;
  int block_bytes;
  float swiglu_limit;
};
static_assert(sizeof(MoeIqGuArgs) <= 512, "MoeIqGuArgs <= 512 B");

struct MoeIqDnArgs {
  const bf16 *act_scratch;
  const int32_t *topk_ids;
  const float *topk_w;
  const uint16_t *dn_iq;
  const uint16_t *cold_dn_iq;
  const uint64_t *grid_bf16;
  const uint8_t *ksigns_128;
  float *out_f32_accum;
  int rows;
  int topk;
  int hidden;
  int moe_inter;
  int expert_begin;
  int hot_count;
  int total_count;
  int block_bytes;
};
static_assert(sizeof(MoeIqDnArgs) <= 512, "MoeIqDnArgs <= 512 B");

struct KdaPrefillArgs {
  const bf16 *q_raw;
  const bf16 *k_raw;
  const bf16 *v_raw;
  const bf16 *f_raw;
  const float *b_raw;
  const bf16 *g_raw;
  const float *q_conv_w;
  const float *k_conv_w;
  const float *v_conv_w;
  const float *a_log;
  const float *dt_bias;
  const float *o_norm_w;
  float *q_conv_state;
  float *k_conv_state;
  float *v_conv_state;
  float *rec_state;
  bf16 *out_bf16;
  int slot;
  int n_tok;
  int n_heads;
  int head_dim;
  int conv_k;
  int dt_per_head;
  float lower_bound;
  float eps;
};
static_assert(sizeof(KdaPrefillArgs) <= 512, "KdaPrefillArgs <= 512 B");

struct CsaMlaPrefillArgs {
  const bf16 *q_absorbed;
  const bf16 *q_pe_in;
  const bf16 *kv_latent_in;
  const bf16 *k_pe_in;
  const bf16 *g_gate_in;
  const float *rope_cos;
  const float *rope_sin;
  int8_t *kv_cache_i8;
  uint16_t *kv_scale_f16;
  bf16 *ctx_latent_out;
  int slot;
  int pos0;
  int n_tok;
  int max_ctx;
  int n_heads;
  int kv_lora_rank;
  int qk_rope_dim;
  int kv_int4;
  float attn_scale;
};
static_assert(sizeof(CsaMlaPrefillArgs) <= 512, "CsaMlaPrefillArgs <= 512 B");

struct CsaSplitKArgs {
  const int32_t *slots_dev;
  const int32_t *pos_dev;
  const bf16 *q_absorbed;
  const bf16 *q_pe_in;
  const bf16 *g_gate_in;
  const float *rope_cos;
  const float *rope_sin;
  const int8_t *kv_cache_i8;
  const uint16_t *kv_scale_f16;
  float *d_attn_split;
  float *part_m;
  float *part_l;
  bf16 *ctx_latent_out;
  int rows;
  int max_ctx;
  int n_heads;
  int kv_lora_rank;
  int qk_rope_dim;
  int n_splits;
  int kv_int4;
  float attn_scale;
};
static_assert(sizeof(CsaSplitKArgs) <= 512, "CsaSplitKArgs <= 512 B");

struct RouteBinSmallArgs {
  const bf16 *router_logits;
  const float *expert_bias;
  int32_t *topk_ids_out;
  float *topk_w_out;
  Ling33ExpertBins *bins_out;
  int rows;
  int n_experts;
  int n_groups;
  int topk_group;
  int topk;
  int expert_begin;
  int total_count;
  int norm_topk_prob;
  float routed_scaling_factor;
};
static_assert(sizeof(RouteBinSmallArgs) <= 512, "RouteBinSmallArgs <= 512 B");

struct MoeBinnedInt4GuArgs {
  const bf16 *x_in;
  const Ling33ExpertBins *bins_dev;
  const uint32_t *gu_pk;
  const uint16_t *gu_sc;
  const uint32_t *cold_gu_pk;
  const uint16_t *cold_gu_sc;
  bf16 *act_scratch;
  int topk;
  int hidden;
  int moe_inter;
  int expert_begin;
  int hot_count;
  int total_count;
  float swiglu_limit;
};
static_assert(sizeof(MoeBinnedInt4GuArgs) <= 512, "MoeBinnedInt4GuArgs <= 512 B");

struct KdaSpecTapeArgs {
  const int32_t *parent_dev;
  const bf16 *q_raw;
  const bf16 *k_raw;
  const bf16 *v_raw;
  const bf16 *f_raw;
  const float *b_raw;
  const bf16 *g_raw;
  const float *q_conv_w;
  const float *k_conv_w;
  const float *v_conv_w;
  const float *a_log;
  const float *dt_bias;
  const float *o_norm_w;
  const float *q_conv_committed;
  const float *k_conv_committed;
  const float *v_conv_committed;
  const float *rec_committed;
  float *q_conv_tape;
  float *k_conv_tape;
  float *v_conv_tape;
  float *rec_tape;
  bf16 *out_bf16;
  int slot;
  int n_rows;
  int n_heads;
  int head_dim;
  int conv_k;
  int dt_per_head;
  float lower_bound;
  float eps;
};
static_assert(sizeof(KdaSpecTapeArgs) <= 512, "KdaSpecTapeArgs <= 512 B");

struct KdaCommitArgs {
  const float *q_conv_tape;
  const float *k_conv_tape;
  const float *v_conv_tape;
  const float *rec_tape;
  float *q_conv_committed;
  float *k_conv_committed;
  float *v_conv_committed;
  float *rec_committed;
  int slot;
  int win_row;
  int n_heads;
  int head_dim;
};
static_assert(sizeof(KdaCommitArgs) <= 512, "KdaCommitArgs <= 512 B");

struct WireI8PackArgs {
  const float *src_f32;
  int8_t *dst_q8;
  uint16_t *dst_sc_f16;
  int rows;
  int hidden;
};
static_assert(sizeof(WireI8PackArgs) <= 512, "WireI8PackArgs <= 512 B");

struct WireI8ReduceArgs {
  const int8_t *const *peer_q8_ptrs;
  const uint16_t *const *peer_sc_ptrs;
  bf16 *hidden_inout;
  int rows;
  int hidden;
  int n_ranks;
};
static_assert(sizeof(WireI8ReduceArgs) <= 512, "WireI8ReduceArgs <= 512 B");

// Compact 128-GRF IQ super-block (256 weights) dot product for ONE row lane inside SOA-16 tile.
// SOA-16 layout per block b: word w in [0, bb/2) is at base[w * 16 + lane].
template <int IqKind, bool StreamL2>
SYCL_ESIMD_FUNCTION inline float iq_block_dot_1lane(const uint16_t *blk_soa16, int lane,
                                                    const bf16 *x256,
                                                    const uint64_t *grid_bf16,
                                                    const uint8_t *ksigns_128) {
  auto rd_u16 = [&](int w) -> uint16_t {
    return blk_soa16[static_cast<size_t>(w) * 16u + static_cast<size_t>(lane)];
  };

  const float d = fp16_bits_to_f32(rd_u16(0));
  float sum = 0.0f;

  if constexpr (IqKind == 0) {
    // IQ3_S (110 B = 55 u16): [0]=d(2B), [1..32]=qs(64B), [33..36]=qh(8B), [37..52]=signs(32B), [53..54]=scales(4B)
    for (int ib = 0; ib < 8; ++ib) {
      const uint16_t sc_word = rd_u16(53 + (ib >> 2));
      const uint32_t sc_byte = (sc_word >> ((ib & 3) == 0 || (ib & 3) == 1 ? 0 : 8)) & 0xFFu;
      const float dl = d * static_cast<float>(1 + 2 * static_cast<int>((ib & 1) ? (sc_byte >> 4) : (sc_byte & 0xFu)));
      const uint16_t qh_w = rd_u16(33 + (ib >> 1));
      const uint32_t qh = (ib & 1) ? (qh_w >> 8) : (qh_w & 0xFFu);
      float sub = 0.0f;
      for (int l = 0; l < 4; ++l) {
        const uint16_t qs_w = rd_u16(1 + ib * 4 + l);
        const uint16_t sg_w = rd_u16(37 + ib * 2 + (l >> 1));
        const uint32_t sg = (l & 1) ? (sg_w >> 8) : (sg_w & 0xFFu);
        const uint32_t i0 = (qs_w & 0xFFu) | ((qh << (8 - 2 * l)) & 0x100u);
        const uint32_t i1 = ((qs_w >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u);
        const uint64_t g0 = grid_bf16[i0];
        const uint64_t g1 = grid_bf16[i1];
        const esimd::simd<bf16, 8> xv = esimd::block_load<bf16, 8>(x256 + ib * 32 + l * 8);
        const esimd::simd<float, 8> xf = xv;
        for (int j = 0; j < 4; ++j) {
          const uint16_t b0 = static_cast<uint16_t>((g0 >> (16 * j)) & 0xFFFFu);
          const uint16_t b1 = static_cast<uint16_t>((g1 >> (16 * j)) & 0xFFFFu);
          const float v0 = static_cast<float>(sycl::bit_cast<bf16>(b0)) * ((sg & (1u << j)) ? -1.0f : 1.0f);
          const float v1 = static_cast<float>(sycl::bit_cast<bf16>(b1)) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
          sub += xf[j] * v0 + xf[j + 4] * v1;
        }
      }
      sum += dl * sub;
    }
  } else if constexpr (IqKind == 1) {
    // IQ2_S (82 B = 41 u16): [0]=d(2B), [1..32]=qs(64B: 32B grid_lo + 32B signs), [33..36]=qh(8B), [37..40]=scales(8B)
    for (int ib = 0; ib < 8; ++ib) {
      const uint16_t sc_w = rd_u16(37 + (ib >> 1));
      const uint32_t sc_b = (ib & 1) ? (sc_w >> 8) : (sc_w & 0xFFu);
      const float dl0 = d * (0.5f + static_cast<float>(sc_b & 0xFu)) * 0.25f;
      const float dl1 = d * (0.5f + static_cast<float>(sc_b >> 4)) * 0.25f;
      const uint16_t qh_w = rd_u16(33 + (ib >> 1));
      const uint32_t qh = (ib & 1) ? (qh_w >> 8) : (qh_w & 0xFFu);
      for (int l = 0; l < 4; ++l) {
        const float dl = (l < 2) ? dl0 : dl1;
        const uint16_t qs_w = rd_u16(1 + ib * 2 + (l >> 1));
        const uint32_t qlo = (l & 1) ? (qs_w >> 8) : (qs_w & 0xFFu);
        const uint16_t sg_w = rd_u16(17 + ib * 2 + (l >> 1));
        const uint32_t sg = (l & 1) ? (sg_w >> 8) : (sg_w & 0xFFu);
        const uint32_t gidx = qlo | ((qh << (8 - 2 * l)) & 0x300u);
        const uint64_t glo = grid_bf16[gidx * 2u + 0u];
        const uint64_t ghi = grid_bf16[gidx * 2u + 1u];
        const esimd::simd<float, 8> xf = esimd::block_load<bf16, 8>(x256 + ib * 32 + l * 8);
        float sub = 0.0f;
        for (int j = 0; j < 4; ++j) {
          const float v0 = static_cast<float>(sycl::bit_cast<bf16>(static_cast<uint16_t>((glo >> (16 * j)) & 0xFFFFu)));
          const float v1 = static_cast<float>(sycl::bit_cast<bf16>(static_cast<uint16_t>((ghi >> (16 * j)) & 0xFFFFu)));
          sub += xf[j] * ((sg & (1u << j)) ? -v0 : v0);
          sub += xf[j + 4] * ((sg & (1u << (j + 4))) ? -v1 : v1);
        }
        sum += dl * sub;
      }
    }
  } else if constexpr (IqKind == 2) {
    // IQ2_XS (74 B = 37 u16): [0]=d(2B), [1..32]=qs(64B = 32 u16: 9-bit grid + 7-bit ksigns), [33..36]=scales(8B)
    for (int ib = 0; ib < 8; ++ib) {
      const uint16_t sc_w = rd_u16(33 + (ib >> 1));
      const uint32_t sc_b = (ib & 1) ? (sc_w >> 8) : (sc_w & 0xFFu);
      const float dl0 = d * (0.5f + static_cast<float>(sc_b & 0xFu)) * 0.25f;
      const float dl1 = d * (0.5f + static_cast<float>(sc_b >> 4)) * 0.25f;
      for (int l = 0; l < 4; ++l) {
        const float dl = (l < 2) ? dl0 : dl1;
        const uint16_t qs = rd_u16(1 + ib * 4 + l);
        const uint32_t gidx = qs & 0x1FFu;
        const uint32_t sg = ksigns_128[(qs >> 9) & 0x7Fu];
        const uint64_t glo = grid_bf16[gidx * 2u + 0u];
        const uint64_t ghi = grid_bf16[gidx * 2u + 1u];
        const esimd::simd<float, 8> xf = esimd::block_load<bf16, 8>(x256 + ib * 32 + l * 8);
        float sub = 0.0f;
        for (int j = 0; j < 4; ++j) {
          const float v0 = static_cast<float>(sycl::bit_cast<bf16>(static_cast<uint16_t>((glo >> (16 * j)) & 0xFFFFu)));
          const float v1 = static_cast<float>(sycl::bit_cast<bf16>(static_cast<uint16_t>((ghi >> (16 * j)) & 0xFFFFu)));
          sub += xf[j] * ((sg & (1u << j)) ? -v0 : v0);
          sub += xf[j + 4] * ((sg & (1u << (j + 4))) ? -v1 : v1);
        }
        sum += dl * sub;
      }
    }
  } else {
    // IQ2_XXS (66 B = 33 u16): [0]=d(2B), [1..32]=qs(64B = 8 groups x (2 u16 grid + 2 u16 signs_and_scale))
    for (int ib = 0; ib < 8; ++ib) {
      const uint16_t g01 = rd_u16(1 + ib * 4 + 0);
      const uint16_t g23 = rd_u16(1 + ib * 4 + 1);
      const uint32_t aux = static_cast<uint32_t>(rd_u16(1 + ib * 4 + 2)) |
                           (static_cast<uint32_t>(rd_u16(1 + ib * 4 + 3)) << 16);
      const float dl = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
      const uint32_t g_arr[4] = {static_cast<uint32_t>(g01 & 0xFFu), static_cast<uint32_t>(g01 >> 8),
                                 static_cast<uint32_t>(g23 & 0xFFu), static_cast<uint32_t>(g23 >> 8)};
      float sub = 0.0f;
      for (int l = 0; l < 4; ++l) {
        const uint32_t sg = ksigns_128[(aux >> (7 * l)) & 0x7Fu];
        const uint64_t glo = grid_bf16[g_arr[l] * 2u + 0u];
        const uint64_t ghi = grid_bf16[g_arr[l] * 2u + 1u];
        const esimd::simd<float, 8> xf = esimd::block_load<bf16, 8>(x256 + ib * 32 + l * 8);
        for (int j = 0; j < 4; ++j) {
          const float v0 = static_cast<float>(sycl::bit_cast<bf16>(static_cast<uint16_t>((glo >> (16 * j)) & 0xFFFFu)));
          const float v1 = static_cast<float>(sycl::bit_cast<bf16>(static_cast<uint16_t>((ghi >> (16 * j)) & 0xFFFFu)));
          sub += xf[j] * ((sg & (1u << j)) ? -v0 : v0);
          sub += xf[j + 4] * ((sg & (1u << (j + 4))) ? -v1 : v1);
        }
      }
      sum += dl * sub;
    }
  }
  return sum;
}

}  // namespace

bool ling33_allow_stream_l2(const sycl::queue &q, bool request_stream) {
  if (!request_stream) return false;
  static const bool env_on = []() {
    const char *v = std::getenv("XEN_LING33_ST_UC");
    return (!v || !*v) ? true : (std::atoi(v) != 0);
  }();
  return env_on && !q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
}

Ling33IqTablesDev upload_ling33_iq_tables(sycl::queue &q) {
  uint64_t h3[512];
  uint64_t h2[2048];
  uint64_t h2xs[1024];
  uint64_t h2xxs[512];
  build_iq3s_table(h3);
  build_iq2_table(xenithium::nemochonk::iq::kIq2sGrid, 1024, h2);
  build_iq2_table(xenithium::arch::nemotron_h::kIq2xsGrid, 512, h2xs);
  build_iq2_table(xenithium::nemochonk::iq::kIq2xxsGrid, 256, h2xxs);

  Ling33IqTablesDev t;
  t.iq3s_bf16 = sycl::malloc_device<uint64_t>(512, q);
  t.iq2s_bf16 = sycl::malloc_device<uint64_t>(2048, q);
  t.iq2xs_bf16 = sycl::malloc_device<uint64_t>(1024, q);
  t.iq2xxs_bf16 = sycl::malloc_device<uint64_t>(512, q);
  t.ksigns_128 = sycl::malloc_device<uint8_t>(256, q);
  auto ev_ks = q.memset(t.ksigns_128, 0, 256);
  q.memcpy(t.iq3s_bf16, h3, sizeof(h3));
  q.memcpy(t.iq2s_bf16, h2, sizeof(h2));
  q.memcpy(t.iq2xs_bf16, h2xs, sizeof(h2xs));
  q.memcpy(t.iq2xxs_bf16, h2xxs, sizeof(h2xxs));
  q.memcpy(t.ksigns_128, xenithium::nemochonk::iq::kSignsIq2xs, 128, ev_ks);
  q.wait();
  return t;
}

void free_ling33_iq_tables(sycl::queue &q, Ling33IqTablesDev &t) {
  if (t.iq3s_bf16) sycl::free(t.iq3s_bf16, q);
  if (t.iq2s_bf16) sycl::free(t.iq2s_bf16, q);
  if (t.iq2xs_bf16) sycl::free(t.iq2xs_bf16, q);
  if (t.iq2xxs_bf16) sycl::free(t.iq2xxs_bf16, q);
  if (t.ksigns_128) sycl::free(t.ksigns_128, q);
  t = {};
}

sycl::event k_ling33_rmsnorm_bf16(sycl::queue &q, int rows, int hidden,
                                  bf16 *x_inout, const bf16 *res_add,
                                  const float *weight, bf16 *out, float eps) {
  if (rows <= 0 || hidden <= 0 || (hidden % 32) != 0) {
    throw std::invalid_argument("k_ling33_rmsnorm_bf16: invalid shape");
  }
  const RmsNormArgs a{x_inout, res_add, weight, out, rows, hidden, eps};
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33RmsNormK>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows)), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int r = static_cast<int>(it.get_global_id(0));
          bf16 *xp = a.x_inout + static_cast<size_t>(r) * static_cast<size_t>(a.hidden);
          const bf16 *rp = a.res_add ? (a.res_add + static_cast<size_t>(r) * static_cast<size_t>(a.hidden)) : nullptr;
          bf16 *op = a.out + static_cast<size_t>(r) * static_cast<size_t>(a.hidden);

          esimd::simd<float, 32> ss(0.0f);
          for (int c = 0; c < a.hidden; c += 32) {
            esimd::simd<float, 32> xv = esimd::block_load<bf16, 32>(xp + c);
            if (rp) {
              esimd::simd<float, 32> rv = esimd::block_load<bf16, 32>(rp + c);
              xv += rv;
              esimd::block_store<bf16, 32>(xp + c, esimd::simd<bf16, 32>(xv));
            }
            ss += xv * xv;
          }
          const float inv_rms = 1.0f / esimd::sqrt(esimd::simd<float, 1>(hsum32(ss) / static_cast<float>(a.hidden) + a.eps))[0];
          for (int c = 0; c < a.hidden; c += 32) {
            esimd::simd<float, 32> xv = esimd::block_load<bf16, 32>(xp + c);
            esimd::simd<float, 32> wv = esimd::block_load<float, 32>(a.weight + c);
            esimd::block_store<bf16, 32>(op + c, esimd::simd<bf16, 32>(xv * inv_rms * wv));
          }
        });
  });
}

sycl::event k_ling33_kda_step_esimd(
    sycl::queue &q, int rows, const int32_t *slots_dev,
    int n_heads, int head_dim, int conv_k, bool dt_per_head,
    const bf16 *q_raw, const bf16 *k_raw, const bf16 *v_raw,
    const bf16 *f_raw, const float *b_raw, const bf16 *g_raw,
    const float *q_conv_w, const float *k_conv_w, const float *v_conv_w,
    const float *a_log, const float *dt_bias, const float *o_norm_w,
    float *q_conv_state, float *k_conv_state, float *v_conv_state,
    float *rec_state, bf16 *out_bf16,
    float lower_bound, float eps) {
  if (rows <= 0 || n_heads <= 0 || head_dim != 128 || conv_k != 4) {
    throw std::invalid_argument("k_ling33_kda_step_esimd: expects head_dim=128, conv_k=4");
  }
  const KdaStepArgs a{slots_dev, q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                      q_conv_w, k_conv_w, v_conv_w, a_log, dt_bias, o_norm_w,
                      q_conv_state, k_conv_state, v_conv_state, rec_state, out_bf16,
                      rows, n_heads, head_dim, conv_k, dt_per_head ? 1 : 0, lower_bound, eps};
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(n_heads);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33KdaStepK>(
        sycl::nd_range<1>(sycl::range<1>(total), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int gid = static_cast<int>(it.get_global_id(0));
          const int r = gid / a.n_heads;
          const int hd = gid - r * a.n_heads;
          const int slot = a.slots_dev[r];
          const int D = 128;
          const int H_all = a.n_heads * D;

          const size_t tok_off = static_cast<size_t>(r) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D);
          const size_t cs_base = (static_cast<size_t>(slot) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D)) * 4u;
          float *S = a.rec_state + (static_cast<size_t>(slot) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) *
                                       static_cast<size_t>(D * D);

          // Step 1: conv1d(k=4)+silu on q, k, v + L2 norms of q and k (processed in 16-wide chunks to keep GRFs tiny)
          float q_norm_sq = 0.0f;
          float k_norm_sq = 0.0f;
          // Store intermediate q, k, v, alpha in small stack arrays (only 512 floats = 2 KiB? NO — keep on-chip
          // in compact simd<float, 16> per chunk or stream directly through SLM / small register blocks!)
          // Actually 4 * 128 * 4B = 2048 B = 32 GRFs total (out of 128 GRFs -> well under 128 GRF budget!).
          esimd::simd<float, 128> qv, kv, vv, alphav;
          const float a_exp = esimd::exp(esimd::simd<float, 1>(a.a_log[hd]))[0];

          for (int c = 0; c < D; c += 16) {
            esimd::simd<float, 16> qr = esimd::block_load<bf16, 16>(a.q_raw + tok_off + c);
            esimd::simd<float, 16> kr = esimd::block_load<bf16, 16>(a.k_raw + tok_off + c);
            esimd::simd<float, 16> vr = esimd::block_load<bf16, 16>(a.v_raw + tok_off + c);

            esimd::simd<float, 16> qa(0.0f), ka(0.0f), va(0.0f);
            for (int j = 0; j < 16; ++j) {
              const size_t off = cs_base + static_cast<size_t>(c + j) * 4u;
              const size_t woff = static_cast<size_t>(hd * D + c + j) * 4u;
              float q0 = a.q_conv_state[off + 1], q1 = a.q_conv_state[off + 2], q2 = a.q_conv_state[off + 3], q3 = qr[j];
              a.q_conv_state[off + 0] = q0; a.q_conv_state[off + 1] = q1; a.q_conv_state[off + 2] = q2; a.q_conv_state[off + 3] = q3;
              qa[j] = q0 * a.q_conv_w[woff + 0] + q1 * a.q_conv_w[woff + 1] + q2 * a.q_conv_w[woff + 2] + q3 * a.q_conv_w[woff + 3];

              float k0 = a.k_conv_state[off + 1], k1 = a.k_conv_state[off + 2], k2 = a.k_conv_state[off + 3], k3 = kr[j];
              a.k_conv_state[off + 0] = k0; a.k_conv_state[off + 1] = k1; a.k_conv_state[off + 2] = k2; a.k_conv_state[off + 3] = k3;
              ka[j] = k0 * a.k_conv_w[woff + 0] + k1 * a.k_conv_w[woff + 1] + k2 * a.k_conv_w[woff + 2] + k3 * a.k_conv_w[woff + 3];

              float v0 = a.v_conv_state[off + 1], v1 = a.v_conv_state[off + 2], v2 = a.v_conv_state[off + 3], v3 = vr[j];
              a.v_conv_state[off + 0] = v0; a.v_conv_state[off + 1] = v1; a.v_conv_state[off + 2] = v2; a.v_conv_state[off + 3] = v3;
              va[j] = v0 * a.v_conv_w[woff + 0] + v1 * a.v_conv_w[woff + 1] + v2 * a.v_conv_w[woff + 2] + v3 * a.v_conv_w[woff + 3];
            }
            qa = vec16_silu(qa);
            ka = vec16_silu(ka);
            va = vec16_silu(va);
            q_norm_sq += hsum16(qa * qa);
            k_norm_sq += hsum16(ka * ka);
            qv.select<16, 1>(c) = qa;
            kv.select<16, 1>(c) = ka;
            vv.select<16, 1>(c) = va;

            esimd::simd<float, 16> fv = esimd::block_load<bf16, 16>(a.f_raw + tok_off + c);
            esimd::simd<float, 16> dt = a.dt_per_head ? esimd::simd<float, 16>(a.dt_bias[hd])
                                                      : esimd::block_load<float, 16>(a.dt_bias + hd * D + c);
            esimd::simd<float, 16> g_decay = a.lower_bound * vec16_sigmoid(a_exp * (fv + dt));
            alphav.select<16, 1>(c) = esimd::exp(g_decay);
          }

          const float q_scale = (1.0f / esimd::sqrt(esimd::simd<float, 1>(q_norm_sq + a.eps))[0]) * 0.0883883476f;  // 1/sqrt(128)
          const float k_scale = 1.0f / esimd::sqrt(esimd::simd<float, 1>(k_norm_sq + a.eps))[0];
          const float beta = scalar_sigmoid(a.b_raw[static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)]);

          for (int c = 0; c < D; c += 16) {
            qv.select<16, 1>(c) = qv.select<16, 1>(c) * q_scale;
            kv.select<16, 1>(c) = kv.select<16, 1>(c) * k_scale;
          }

          // Step 2: Update S[128, 128] (stored row-major [i=key_dim, j=val_dim]) in 16-col stripes (low GRF!)
          esimd::simd<float, 128> ov(0.0f);
          for (int j0 = 0; j0 < D; j0 += 16) {
            esimd::simd<float, 16> v_pred(0.0f);
            for (int i = 0; i < D; ++i) {
              const float ai = static_cast<float>(alphav[i]);
              const float ki = static_cast<float>(kv[i]);
              float *srow = S + static_cast<size_t>(i) * 128u + static_cast<size_t>(j0);
              esimd::simd<float, 16> sv = esimd::block_load<float, 16>(srow) * ai;
              esimd::block_store<float, 16>(srow, sv);
              v_pred += sv * ki;
            }
            esimd::simd<float, 16> delta = beta * (vv.select<16, 1>(j0) - v_pred);
            esimd::simd<float, 16> o_acc(0.0f);
            for (int i = 0; i < D; ++i) {
              const float ki = static_cast<float>(kv[i]);
              const float qi = static_cast<float>(qv[i]);
              float *srow = S + static_cast<size_t>(i) * 128u + static_cast<size_t>(j0);
              esimd::simd<float, 16> sv = esimd::block_load<float, 16>(srow) + delta * ki;
              esimd::block_store<float, 16>(srow, sv);
              o_acc += sv * qi;
            }
            ov.select<16, 1>(j0) = o_acc;
          }

          // Step 3: FusedRMSNormGated(128, sigmoid)
          float o_ss = 0.0f;
          for (int c = 0; c < D; c += 16) {
            esimd::simd<float, 16> x = ov.select<16, 1>(c);
            o_ss += hsum16(x * x);
          }
          const float o_inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(o_ss / 128.0f + a.eps))[0];
          for (int c = 0; c < D; c += 16) {
            esimd::simd<float, 16> x = ov.select<16, 1>(c) * o_inv;
            esimd::simd<float, 16> nw = esimd::block_load<float, 16>(a.o_norm_w + c);
            esimd::simd<float, 16> gv = esimd::block_load<bf16, 16>(a.g_raw + tok_off + c);
            esimd::simd<float, 16> y = (x * nw) * vec16_sigmoid(gv);
            esimd::block_store<bf16, 16>(a.out_bf16 + tok_off + c, esimd::simd<bf16, 16>(y));
          }
        });
  });
}

sycl::event k_ling33_csa_q_absorb_esimd(
    sycl::queue &q, int rows, int n_heads, int qk_nope, int qk_rope, int kv_lora,
    const bf16 *q_b_out, const bf16 *w_kc,
    bf16 *q_absorbed_out, bf16 *q_pe_out) {
  if (rows <= 0 || n_heads <= 0 || qk_nope != 128 || qk_rope != 64 || (kv_lora % 32) != 0) {
    throw std::invalid_argument("k_ling33_csa_q_absorb_esimd: expects qk_nope=128, qk_rope=64");
  }
  const CsaQAbsorbArgs a{q_b_out, w_kc, q_absorbed_out, q_pe_out, rows, n_heads, qk_nope, qk_rope, kv_lora};
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(n_heads);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33CsaQAbsorbK>(
        sycl::nd_range<1>(sycl::range<1>(total), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int gid = static_cast<int>(it.get_global_id(0));
          const int r = gid / a.n_heads;
          const int hd = gid - r * a.n_heads;
          const int qk = a.qk_nope + a.qk_rope;
          const bf16 *src = a.q_b_out + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(qk);
          bf16 *dst_pe = a.q_pe_out + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(a.qk_rope);
          for (int c = 0; c < a.qk_rope; c += 32) {
            esimd::block_store<bf16, 32>(dst_pe + c, esimd::block_load<bf16, 32>(src + a.qk_nope + c));
          }
          // q_absorbed[c] = sum_d q_nope[d] * w_kc[hd, d, c] (32-wide output stripes -> tiny GRF!)
          const bf16 *wkc_h = a.w_kc + static_cast<size_t>(hd) * static_cast<size_t>(a.qk_nope) * static_cast<size_t>(a.kv_lora);
          bf16 *dst_qa = a.q_absorbed_out + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(a.kv_lora);
          for (int c = 0; c < a.kv_lora; c += 32) {
            esimd::simd<float, 32> acc(0.0f);
            for (int d = 0; d < a.qk_nope; ++d) {
              const float qd = static_cast<float>(src[d]);
              esimd::simd<float, 32> wv = esimd::block_load<bf16, 32>(wkc_h + static_cast<size_t>(d) * static_cast<size_t>(a.kv_lora) + c);
              acc += wv * qd;
            }
            esimd::block_store<bf16, 32>(dst_qa + c, esimd::simd<bf16, 32>(acc));
          }
        });
  });
}

sycl::event k_ling33_csa_v_expand_esimd(
    sycl::queue &q, int rows, int n_heads, int kv_lora, int v_head,
    const bf16 *ctx_latent, const bf16 *w_vc,
    bf16 *ctx_v_out) {
  if (rows <= 0 || n_heads <= 0 || (kv_lora % 32) != 0 || (v_head % 32) != 0) {
    throw std::invalid_argument("k_ling33_csa_v_expand_esimd: invalid dims");
  }
  const CsaVExpandArgs a{ctx_latent, w_vc, ctx_v_out, rows, n_heads, kv_lora, v_head};
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(n_heads);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33CsaVExpandK>(
        sycl::nd_range<1>(sycl::range<1>(total), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int gid = static_cast<int>(it.get_global_id(0));
          const int r = gid / a.n_heads;
          const int hd = gid - r * a.n_heads;
          const bf16 *src = a.ctx_latent + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(a.kv_lora);
          const bf16 *wvc_h = a.w_vc + static_cast<size_t>(hd) * static_cast<size_t>(a.kv_lora) * static_cast<size_t>(a.v_head);
          bf16 *dst = a.ctx_v_out + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(a.v_head);
          for (int c = 0; c < a.v_head; c += 32) {
            esimd::simd<float, 32> acc(0.0f);
            for (int k = 0; k < a.kv_lora; ++k) {
              const float ck = static_cast<float>(src[k]);
              esimd::simd<float, 32> wv = esimd::block_load<bf16, 32>(wvc_h + static_cast<size_t>(k) * static_cast<size_t>(a.v_head) + c);
              acc += wv * ck;
            }
            esimd::block_store<bf16, 32>(dst + c, esimd::simd<bf16, 32>(acc));
          }
        });
  });
}

sycl::event k_ling33_csa_mla_step_esimd(
    sycl::queue &q, int rows, const int32_t *slots_dev, const int32_t *pos_dev,
    int max_ctx, int n_heads, int kv_lora_rank, int qk_rope_dim,
    const bf16 *q_absorbed, const bf16 *q_pe_in,
    const bf16 *kv_latent_in, const bf16 *k_pe_in, const bf16 *g_gate_in,
    const float *rope_cos, const float *rope_sin,
    int8_t *kv_cache_i8, uint16_t *kv_scale_f16, bool kv_int4,
    float attn_scale, bf16 *ctx_latent_out) {
  if (rows <= 0 || max_ctx <= 0 || n_heads <= 0 || kv_lora_rank != 512 || qk_rope_dim != 64) {
    throw std::invalid_argument("k_ling33_csa_mla_step_esimd: expects kv_lora_rank=512, qk_rope_dim=64");
  }
  const CsaMlaArgs a{slots_dev, pos_dev, q_absorbed, q_pe_in, kv_latent_in, k_pe_in, g_gate_in,
                     rope_cos, rope_sin, kv_cache_i8, kv_scale_f16, ctx_latent_out,
                     rows, max_ctx, n_heads, kv_lora_rank, qk_rope_dim, kv_int4 ? 1 : 0,
                     attn_scale};

  // Phase 1 (race-free): 1 work-item per row writes compressed rotated KV latent into cache at `pos`.
  sycl::event ev_kv = q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33CsaKvWriteK>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows)), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int r = static_cast<int>(it.get_global_id(0));
          const int slot = a.slots_dev[r];
          const int pos = a.pos_dev[r];
          if (pos < 0 || pos >= a.max_ctx) return;

          constexpr int kLat = 512;
          constexpr int kRope = 64;
          constexpr int kTot = kLat + kRope;
          const int row_bytes = a.kv_int4 ? (kTot / 2) : kTot;
          const size_t slot_stride = static_cast<size_t>(a.max_ctx) * static_cast<size_t>(row_bytes);
          int8_t *cache_slot = a.kv_cache_i8 + static_cast<size_t>(slot) * slot_stride;
          uint16_t *sc_slot = a.kv_scale_f16 + static_cast<size_t>(slot) * static_cast<size_t>(a.max_ctx);

          const size_t half_rope = static_cast<size_t>(a.qk_rope_dim / 2);
          esimd::simd<float, 32> cs = esimd::block_load<float, 32>(a.rope_cos + static_cast<size_t>(r) * half_rope);
          esimd::simd<float, 32> sn = esimd::block_load<float, 32>(a.rope_sin + static_cast<size_t>(r) * half_rope);
          esimd::simd<float, 64> k_pe_rot;
          {
            const bf16 *kp = a.k_pe_in + static_cast<size_t>(r) * static_cast<size_t>(a.qk_rope_dim);
            esimd::simd<float, 64> raw = esimd::block_load<bf16, 64>(kp);
            esimd::simd<float, 32> x0 = raw.select<32, 2>(0);
            esimd::simd<float, 32> x1 = raw.select<32, 2>(1);
            k_pe_rot.select<32, 2>(0) = x0 * cs - x1 * sn;
            k_pe_rot.select<32, 2>(1) = x0 * sn + x1 * cs;
          }

          const bf16 *kv_cur = a.kv_latent_in + static_cast<size_t>(r) * static_cast<size_t>(a.kv_lora_rank);
          float amax = 0.0f;
          for (int c = 0; c < kLat; c += 32) {
            esimd::simd<float, 32> v = esimd::abs(esimd::simd<float, 32>(esimd::block_load<bf16, 32>(kv_cur + c)));
            amax = esimd::max<float>(amax, esimd::hmax<float>(v));
          }
          amax = esimd::max<float>(amax, esimd::hmax<float>(esimd::abs(k_pe_rot)));
          const float qmax = a.kv_int4 ? 7.0f : 127.0f;
          const float sc = (amax > 1e-8f) ? (amax / qmax) : 1.0f;
          const float inv = 1.0f / sc;
          sc_slot[pos] = f32_to_fp16_bits(sc);
          int8_t *dst = cache_slot + static_cast<size_t>(pos) * static_cast<size_t>(row_bytes);
          if (!a.kv_int4) {
            for (int c = 0; c < kLat; c += 32) {
              esimd::simd<float, 32> v = esimd::simd<float, 32>(esimd::block_load<bf16, 32>(kv_cur + c)) * inv;
              v = esimd::min<float>(esimd::max<float>(v, -127.0f), 127.0f);
              esimd::simd<int32_t, 32> qi = esimd::rnde<int32_t>(v);
              esimd::block_store<int8_t, 32>(dst + c, esimd::simd<int8_t, 32>(qi));
            }
            for (int c = 0; c < kRope; c += 32) {
              esimd::simd<float, 32> v = k_pe_rot.select<32, 1>(c) * inv;
              v = esimd::min<float>(esimd::max<float>(v, -127.0f), 127.0f);
              esimd::simd<int32_t, 32> qi = esimd::rnde<int32_t>(v);
              esimd::block_store<int8_t, 32>(dst + kLat + c, esimd::simd<int8_t, 32>(qi));
            }
          } else {
            for (int c = 0; c < kLat; c += 32) {
              esimd::simd<float, 32> v = esimd::simd<float, 32>(esimd::block_load<bf16, 32>(kv_cur + c)) * inv;
              v = esimd::min<float>(esimd::max<float>(v, -7.0f), 7.0f);
              esimd::simd<int32_t, 32> qi = esimd::rnde<int32_t>(v) + 8;
              esimd::simd<uint8_t, 16> pk;
              for (int j = 0; j < 16; ++j) {
                pk[j] = static_cast<uint8_t>((qi[2 * j] & 0xFu) | ((qi[2 * j + 1] & 0xFu) << 4));
              }
              esimd::block_store<uint8_t, 16>(reinterpret_cast<uint8_t *>(dst) + (c / 2), pk);
            }
            for (int c = 0; c < kRope; c += 32) {
              esimd::simd<float, 32> v = k_pe_rot.select<32, 1>(c) * inv;
              v = esimd::min<float>(esimd::max<float>(v, -7.0f), 7.0f);
              esimd::simd<int32_t, 32> qi = esimd::rnde<int32_t>(v) + 8;
              esimd::simd<uint8_t, 16> pk;
              for (int j = 0; j < 16; ++j) {
                pk[j] = static_cast<uint8_t>((qi[2 * j] & 0xFu) | ((qi[2 * j + 1] & 0xFu) << 4));
              }
              esimd::block_store<uint8_t, 16>(reinterpret_cast<uint8_t *>(dst) + ((kLat + c) / 2), pk);
            }
          }
        });
  });

  // Phase 2 (depends_on ev_kv): all heads attend cleanly with zero cache write/read race!
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(n_heads);
  return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_kv);
    h.parallel_for<Ling33CsaMlaStepK>(
        sycl::nd_range<1>(sycl::range<1>(total), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int gid = static_cast<int>(it.get_global_id(0));
          const int r = gid / a.n_heads;
          const int hd = gid - r * a.n_heads;
          const int slot = a.slots_dev[r];
          const int pos = a.pos_dev[r];
          if (pos < 0 || pos >= a.max_ctx) return;

          constexpr int kLat = 512;
          constexpr int kRope = 64;
          constexpr int kTot = kLat + kRope;  // 576
          const int row_bytes = a.kv_int4 ? (kTot / 2) : kTot;
          const size_t slot_stride = static_cast<size_t>(a.max_ctx) * static_cast<size_t>(row_bytes);
          const int8_t *cache_slot = a.kv_cache_i8 + static_cast<size_t>(slot) * slot_stride;
          const uint16_t *sc_slot = a.kv_scale_f16 + static_cast<size_t>(slot) * static_cast<size_t>(a.max_ctx);

          const size_t half_rope = static_cast<size_t>(a.qk_rope_dim / 2);
          esimd::simd<float, 32> cs = esimd::block_load<float, 32>(a.rope_cos + static_cast<size_t>(r) * half_rope);
          esimd::simd<float, 32> sn = esimd::block_load<float, 32>(a.rope_sin + static_cast<size_t>(r) * half_rope);

          esimd::simd<float, 64> q_pe_rot;
          {
            const bf16 *qp = a.q_pe_in + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(a.qk_rope_dim);
            esimd::simd<float, 64> raw = esimd::block_load<bf16, 64>(qp);
            esimd::simd<float, 32> x0 = raw.select<32, 2>(0);
            esimd::simd<float, 32> x1 = raw.select<32, 2>(1);
            q_pe_rot.select<32, 2>(0) = x0 * cs - x1 * sn;
            q_pe_rot.select<32, 2>(1) = x0 * sn + x1 * cs;
          }

          esimd::simd<float, 64> k_pe_rot;
          {
            const bf16 *kp = a.k_pe_in + static_cast<size_t>(r) * static_cast<size_t>(a.qk_rope_dim);
            esimd::simd<float, 64> raw = esimd::block_load<bf16, 64>(kp);
            esimd::simd<float, 32> x0 = raw.select<32, 2>(0);
            esimd::simd<float, 32> x1 = raw.select<32, 2>(1);
            k_pe_rot.select<32, 2>(0) = x0 * cs - x1 * sn;
            k_pe_rot.select<32, 2>(1) = x0 * sn + x1 * cs;
          }

          const bf16 *kv_cur = a.kv_latent_in + static_cast<size_t>(r) * static_cast<size_t>(a.kv_lora_rank);

          // Online softmax over t in [0..pos] with 2-pass compact GRF (Pass 1: score + online m,l; Pass 2: weighted sum)
          // Note: keeping ctx_out in output buffer or accumulating 32-dim tiles avoids 512-float GRF pressure!
          const bf16 *qa_ptr = a.q_absorbed + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 512u;
          bf16 *out_ptr = a.ctx_latent_out + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 512u;
          const float g_sig = a.g_gate_in
                                  ? scalar_sigmoid(static_cast<float>(a.g_gate_in[static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)]))
                                  : 1.0f;

          // Pass 1: find exact max score and denom
          float m_max = -1e30f;
          float l_sum = 0.0f;
          for (int t = 0; t <= pos; ++t) {
            float dot = 0.0f;
            if (t == pos) {
              for (int c = 0; c < kLat; c += 32) {
                esimd::simd<float, 32> qv = esimd::block_load<bf16, 32>(qa_ptr + c);
                esimd::simd<float, 32> kv = esimd::block_load<bf16, 32>(kv_cur + c);
                dot += hsum32(qv * kv);
              }
              dot += hsum32(q_pe_rot.select<32, 1>(0) * k_pe_rot.select<32, 1>(0));
              dot += hsum32(q_pe_rot.select<32, 1>(32) * k_pe_rot.select<32, 1>(32));
            } else {
              const float sc = fp16_bits_to_f32(sc_slot[t]);
              const int8_t *src = cache_slot + static_cast<size_t>(t) * static_cast<size_t>(row_bytes);
              if (!a.kv_int4) {
                for (int c = 0; c < kLat; c += 32) {
                  esimd::simd<float, 32> qv = esimd::block_load<bf16, 32>(qa_ptr + c);
                  esimd::simd<float, 32> kv = esimd::simd<float, 32>(esimd::block_load<int8_t, 32>(src + c)) * sc;
                  dot += hsum32(qv * kv);
                }
                for (int c = 0; c < kRope; c += 32) {
                  esimd::simd<float, 32> kv = esimd::simd<float, 32>(esimd::block_load<int8_t, 32>(src + kLat + c)) * sc;
                  dot += hsum32(q_pe_rot.select<32, 1>(c) * kv);
                }
              } else {
                const uint8_t *usrc = reinterpret_cast<const uint8_t *>(src);
                for (int c = 0; c < kLat; c += 32) {
                  esimd::simd<float, 32> qv = esimd::block_load<bf16, 32>(qa_ptr + c);
                  esimd::simd<uint8_t, 16> pk = esimd::block_load<uint8_t, 16>(usrc + (c / 2));
                  esimd::simd<float, 32> kv;
                  kv.select<16, 2>(0) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>(pk & 0xFu) - 8) * sc;
                  kv.select<16, 2>(1) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>((pk >> 4) & 0xFu) - 8) * sc;
                  dot += hsum32(qv * kv);
                }
                for (int c = 0; c < kRope; c += 32) {
                  esimd::simd<uint8_t, 16> pk = esimd::block_load<uint8_t, 16>(usrc + ((kLat + c) / 2));
                  esimd::simd<float, 32> kv;
                  kv.select<16, 2>(0) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>(pk & 0xFu) - 8) * sc;
                  kv.select<16, 2>(1) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>((pk >> 4) & 0xFu) - 8) * sc;
                  dot += hsum32(q_pe_rot.select<32, 1>(c) * kv);
                }
              }
            }
            const float s = dot * a.attn_scale;
            if (s > m_max) {
              l_sum = l_sum * esimd::exp(esimd::simd<float, 1>(m_max - s))[0] + 1.0f;
              m_max = s;
            } else {
              l_sum += esimd::exp(esimd::simd<float, 1>(s - m_max))[0];
            }
          }

          // Pass 2: accumulate 32-dim output stripes (zero 512-float register pressure!)
          const float inv_l = (l_sum > 0.0f ? (1.0f / l_sum) : 0.0f) * g_sig;
          for (int c0 = 0; c0 < kLat; c0 += 32) {
            esimd::simd<float, 32> acc(0.0f);
            for (int t = 0; t <= pos; ++t) {
              float dot = 0.0f;
              esimd::simd<float, 32> v_tile(0.0f);
              if (t == pos) {
                for (int c = 0; c < kLat; c += 32) {
                  esimd::simd<float, 32> qv = esimd::block_load<bf16, 32>(qa_ptr + c);
                  esimd::simd<float, 32> kv = esimd::block_load<bf16, 32>(kv_cur + c);
                  dot += hsum32(qv * kv);
                  if (c == c0) v_tile = kv;
                }
                dot += hsum32(q_pe_rot.select<32, 1>(0) * k_pe_rot.select<32, 1>(0));
                dot += hsum32(q_pe_rot.select<32, 1>(32) * k_pe_rot.select<32, 1>(32));
              } else {
                const float sc = fp16_bits_to_f32(sc_slot[t]);
                const int8_t *src = cache_slot + static_cast<size_t>(t) * static_cast<size_t>(row_bytes);
                if (!a.kv_int4) {
                  for (int c = 0; c < kLat; c += 32) {
                    esimd::simd<float, 32> qv = esimd::block_load<bf16, 32>(qa_ptr + c);
                    esimd::simd<float, 32> kv = esimd::simd<float, 32>(esimd::block_load<int8_t, 32>(src + c)) * sc;
                    dot += hsum32(qv * kv);
                    if (c == c0) v_tile = kv;
                  }
                  for (int c = 0; c < kRope; c += 32) {
                    esimd::simd<float, 32> kv = esimd::simd<float, 32>(esimd::block_load<int8_t, 32>(src + kLat + c)) * sc;
                    dot += hsum32(q_pe_rot.select<32, 1>(c) * kv);
                  }
                } else {
                  const uint8_t *usrc = reinterpret_cast<const uint8_t *>(src);
                  for (int c = 0; c < kLat; c += 32) {
                    esimd::simd<float, 32> qv = esimd::block_load<bf16, 32>(qa_ptr + c);
                    esimd::simd<uint8_t, 16> pk = esimd::block_load<uint8_t, 16>(usrc + (c / 2));
                    esimd::simd<float, 32> kv;
                    kv.select<16, 2>(0) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>(pk & 0xFu) - 8) * sc;
                    kv.select<16, 2>(1) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>((pk >> 4) & 0xFu) - 8) * sc;
                    dot += hsum32(qv * kv);
                    if (c == c0) v_tile = kv;
                  }
                  for (int c = 0; c < kRope; c += 32) {
                    esimd::simd<uint8_t, 16> pk = esimd::block_load<uint8_t, 16>(usrc + ((kLat + c) / 2));
                    esimd::simd<float, 32> kv;
                    kv.select<16, 2>(0) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>(pk & 0xFu) - 8) * sc;
                    kv.select<16, 2>(1) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>((pk >> 4) & 0xFu) - 8) * sc;
                    dot += hsum32(q_pe_rot.select<32, 1>(c) * kv);
                  }
                }
              }
              const float w = esimd::exp(esimd::simd<float, 1>(dot * a.attn_scale - m_max))[0];
              acc += v_tile * w;
            }
            esimd::block_store<bf16, 32>(out_ptr + c0, esimd::simd<bf16, 32>(acc * inv_l));
          }
        });
  });
}

sycl::event k_ling33_route_noaux_tc_esimd(
    sycl::queue &q, int rows, int n_experts, int n_groups, int topk_group, int topk,
    bool norm_topk_prob, float routed_scaling_factor,
    const bf16 *router_logits, const float *expert_bias,
    int32_t *topk_ids_out, float *topk_w_out) {
  if (rows <= 0 || n_experts != 512 || n_groups != 8 || topk_group <= 0 || topk_group > 8 || topk <= 0 || topk > 16) {
    throw std::invalid_argument("k_ling33_route_noaux_tc_esimd: expects 512 experts, 8 groups, topk<=16");
  }
  const RouteArgs a{router_logits, expert_bias, topk_ids_out, topk_w_out,
                    rows, n_experts, n_groups, topk_group, topk,
                    norm_topk_prob ? 1 : 0, routed_scaling_factor};
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33RouteNoauxTcK>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows)), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int r = static_cast<int>(it.get_global_id(0));
          const bf16 *lg = a.router_logits + static_cast<size_t>(r) * 512u;

          // Step 1: compute per-group top-2 sum across 8 groups of 64 experts (tiny GRF!)
          float grp_score[8];
          for (int g = 0; g < 8; ++g) {
            float m1 = -1e30f, m2 = -1e30f;
            for (int c = 0; c < 64; c += 16) {
              esimd::simd<float, 16> raw = esimd::block_load<bf16, 16>(lg + g * 64 + c);
              esimd::simd<float, 16> bias = esimd::block_load<float, 16>(a.expert_bias + g * 64 + c);
              esimd::simd<float, 16> sc = vec16_sigmoid(raw) + bias;
              for (int j = 0; j < 16; ++j) {
                const float v = sc[j];
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
              }
            }
            grp_score[g] = m1 + m2;
          }

          // Step 2: select top `topk_group` groups
          uint32_t grp_mask = 0;
          for (int k = 0; k < a.topk_group; ++k) {
            int best_g = -1;
            float best_v = -1e30f;
            for (int g = 0; g < 8; ++g) {
              if ((grp_mask & (1u << g)) == 0u && grp_score[g] > best_v) {
                best_v = grp_score[g];
                best_g = g;
              }
            }
            if (best_g >= 0) grp_mask |= (1u << best_g);
          }

          // Step 3: select top `topk` experts inside masked groups (insertion-sort into tiny 16-slot array)
          int32_t best_id[16];
          float best_sc[16];
          float best_raw[16];
          for (int k = 0; k < a.topk; ++k) { best_id[k] = 0; best_sc[k] = -1e30f; best_raw[k] = 0.0f; }

          for (int g = 0; g < 8; ++g) {
            if ((grp_mask & (1u << g)) == 0u) continue;
            for (int c = 0; c < 64; c += 16) {
              esimd::simd<float, 16> raw = esimd::block_load<bf16, 16>(lg + g * 64 + c);
              esimd::simd<float, 16> prob = vec16_sigmoid(raw);
              esimd::simd<float, 16> bias = esimd::block_load<float, 16>(a.expert_bias + g * 64 + c);
              esimd::simd<float, 16> sc = prob + bias;
              for (int j = 0; j < 16; ++j) {
                const float v = sc[j];
                if (v > best_sc[a.topk - 1]) {
                  int pos = a.topk - 1;
                  while (pos > 0 && v > best_sc[pos - 1]) {
                    best_sc[pos] = best_sc[pos - 1];
                    best_id[pos] = best_id[pos - 1];
                    best_raw[pos] = best_raw[pos - 1];
                    --pos;
                  }
                  best_sc[pos] = v;
                  best_id[pos] = g * 64 + c + j;
                  best_raw[pos] = prob[j];
                }
              }
            }
          }

          float denom = 0.0f;
          for (int k = 0; k < a.topk; ++k) denom += best_raw[k];
          const float scale = (a.norm_topk_prob && denom > 1e-20f) ? (a.routed_scaling_factor / denom) : a.routed_scaling_factor;

          int32_t *id_out = a.topk_ids_out + static_cast<size_t>(r) * static_cast<size_t>(a.topk);
          float *w_out = a.topk_w_out + static_cast<size_t>(r) * static_cast<size_t>(a.topk);
          for (int k = 0; k < a.topk; ++k) {
            id_out[k] = best_id[k];
            w_out[k] = best_raw[k] * scale;
          }
        });
  });
}

sycl::event k_ling33_swiglu_clamped_bf16(
    sycl::queue &q, int rows, int inter_dim,
    const bf16 *gate_up, bf16 *act_out, float limit) {
  if (rows <= 0 || inter_dim <= 0 || (inter_dim % 16) != 0) {
    throw std::invalid_argument("k_ling33_swiglu_clamped_bf16: invalid shape");
  }
  const SwigluArgs a{gate_up, act_out, rows, inter_dim, limit};
  const size_t n_tiles = static_cast<size_t>(rows) * static_cast<size_t>(inter_dim / 16);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33SwigluClampedK>(
        sycl::nd_range<1>(sycl::range<1>(n_tiles), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int tid = static_cast<int>(it.get_global_id(0));
          const int tiles_per_row = a.inter_dim / 16;
          const int r = tid / tiles_per_row;
          const int c = (tid - r * tiles_per_row) * 16;
          const bf16 *gp = a.gate_up + static_cast<size_t>(r) * static_cast<size_t>(2 * a.inter_dim) + c;
          const bf16 *up = gp + a.inter_dim;
          esimd::simd<float, 16> gv = esimd::block_load<bf16, 16>(gp);
          esimd::simd<float, 16> uv = esimd::block_load<bf16, 16>(up);
          if (a.limit > 0.0f) {
            gv = esimd::min<float>(gv, a.limit);
            uv = esimd::min<float>(esimd::max<float>(uv, -a.limit), a.limit);
          }
          esimd::simd<float, 16> y = vec16_silu(gv) * uv;
          esimd::block_store<bf16, 16>(a.act_out + static_cast<size_t>(r) * static_cast<size_t>(a.inter_dim) + c,
                                       esimd::simd<bf16, 16>(y));
        });
  });
}

sycl::event k_ling33_dense_q8_gemv_esimd(
    sycl::queue &q, int rows, int out_dim, int in_dim,
    const bf16 *x_in, const int8_t *w_q8, const float *w_scale,
    bf16 *y_out, bool add_to_out, bool stream_l2) {
  if (rows <= 0 || out_dim <= 0 || in_dim <= 0 || (in_dim % 32) != 0) {
    throw std::invalid_argument("k_ling33_dense_q8_gemv_esimd: invalid shape");
  }
  const DenseQ8Args a{x_in, w_q8, w_scale, y_out, rows, out_dim, in_dim, add_to_out ? 1 : 0};
  const bool use_stuc = ling33_allow_stream_l2(q, stream_l2);
  auto launch = [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    constexpr int kWg = 32;
    const size_t total_out = static_cast<size_t>(rows) * static_cast<size_t>(out_dim);
    const size_t global_sz = ((total_out + kWg - 1u) / kWg) * kWg;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Ling33DenseQ8GemvK<StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(global_sz), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const size_t lim = static_cast<size_t>(a.rows) * static_cast<size_t>(a.out_dim);
            if (gid >= lim) return;
            const int r = static_cast<int>(gid / static_cast<size_t>(a.out_dim));
            const int o = static_cast<int>(gid - static_cast<size_t>(r) * static_cast<size_t>(a.out_dim));
            const bf16 *xp = a.x_in + static_cast<size_t>(r) * static_cast<size_t>(a.in_dim);
            const int8_t *wp = a.w_q8 + static_cast<size_t>(o) * static_cast<size_t>(a.in_dim);
            esimd::simd<float, 32> acc(0.0f);
            for (int c = 0; c < a.in_dim; c += 32) {
              esimd::simd<float, 32> xv = esimd::block_load<bf16, 32>(xp + c);
              esimd::simd<int8_t, 32> wq = load_maybe_stream<int8_t, 32, StreamL2>(wp + c);
              acc += xv * esimd::simd<float, 32>(wq);
            }
            float val = hsum32(acc) * a.w_scale[o];
            bf16 *yp = a.y_out + static_cast<size_t>(r) * static_cast<size_t>(a.out_dim) + o;
            if (a.add_to_out) val += static_cast<float>(*yp);
            *yp = static_cast<bf16>(val);
          });
    });
  };
  return use_stuc ? launch(std::true_type{}) : launch(std::false_type{});
}

sycl::event k_ling33_moe_int4_g128_esimd(
    sycl::queue &q, int rows, int topk, int hidden, int moe_inter,
    int expert_begin, int hot_count, int total_count,
    const bf16 *x_in, const int32_t *topk_ids, const float *topk_w,
    const uint32_t *gu_pk_soa16, const uint16_t *gu_sc_soa16,
    const uint32_t *dn_pk_soa16, const uint16_t *dn_sc_soa16,
    const uint32_t *cold_gu_pk_host, const uint16_t *cold_gu_sc_host,
    const uint32_t *cold_dn_pk_host, const uint16_t *cold_dn_sc_host,
    bf16 *act_scratch, float *out_f32_accum, float swiglu_limit, int hadamard_block) {
  if (rows <= 0 || topk <= 0 || (hidden % 128) != 0 || (moe_inter % 128) != 0 || total_count <= 0 || hot_count < 0 || hot_count > total_count) {
    throw std::invalid_argument("k_ling33_moe_int4_g128_esimd: invalid dims");
  }
  if (hadamard_block > 0) kernels::validate_hadamard_block(hadamard_block, moe_inter, "ling33 int4 moe_inter");
  const bool use_stuc = ling33_allow_stream_l2(q, true);
  const MoeInt4GuArgs ga{x_in, topk_ids, gu_pk_soa16, gu_sc_soa16, cold_gu_pk_host, cold_gu_sc_host, act_scratch,
                         rows, topk, hidden, moe_inter, expert_begin, hot_count, total_count, swiglu_limit};
  const MoeInt4DnArgs da{act_scratch, topk_ids, topk_w, dn_pk_soa16, dn_sc_soa16, cold_dn_pk_host, cold_dn_sc_host, out_f32_accum,
                         rows, topk, hidden, moe_inter, expert_begin, hot_count, total_count};

  auto launch = [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    constexpr int kWg = 16;
    const size_t gu_work = static_cast<size_t>(rows) * static_cast<size_t>(topk) * static_cast<size_t>(moe_inter);
    auto ev_gu = q.submit([&](sycl::handler &h) {
      h.parallel_for<Ling33MoeInt4GuK<StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(gu_work), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const size_t pair = gid / static_cast<size_t>(ga.moe_inter);
            const int o = static_cast<int>(gid - pair * static_cast<size_t>(ga.moe_inter));
            const int r = static_cast<int>(pair / static_cast<size_t>(ga.topk));
            const int k = static_cast<int>(pair - static_cast<size_t>(r) * static_cast<size_t>(ga.topk));
            const size_t rk = static_cast<size_t>(r) * static_cast<size_t>(ga.topk) + static_cast<size_t>(k);
            const int eid = ga.topk_ids[rk];
            const int le = eid - ga.expert_begin;
            if (le < 0 || le >= ga.total_count) return;
            const bool is_cold = (le >= ga.hot_count);
            if (is_cold ? (!ga.cold_gu_pk || !ga.cold_gu_sc) : (!ga.gu_pk || !ga.gu_sc)) return;
            const int idx_e = is_cold ? (le - ga.hot_count) : le;
            const uint32_t *base_pk = is_cold ? ga.cold_gu_pk : ga.gu_pk;
            const uint16_t *base_sc = is_cold ? ga.cold_gu_sc : ga.gu_sc;

            const int n_grp = ga.hidden / 128;
            const int gu_tiles = (2 * ga.moe_inter) / 16;
            const int g_tile = o / 16;
            const int u_tile = (o + ga.moe_inter) / 16;
            const int lane = o & 15;

            const size_t exp_pk_stride = static_cast<size_t>(gu_tiles) * static_cast<size_t>(n_grp) * 256u;
            const size_t exp_sc_stride = static_cast<size_t>(gu_tiles) * static_cast<size_t>(n_grp) * 16u;
            const uint32_t *g_pk = base_pk + static_cast<size_t>(idx_e) * exp_pk_stride + static_cast<size_t>(g_tile) * static_cast<size_t>(n_grp) * 256u;
            const uint32_t *u_pk = base_pk + static_cast<size_t>(idx_e) * exp_pk_stride + static_cast<size_t>(u_tile) * static_cast<size_t>(n_grp) * 256u;
            const uint16_t *g_sc = base_sc + static_cast<size_t>(idx_e) * exp_sc_stride + static_cast<size_t>(g_tile) * static_cast<size_t>(n_grp) * 16u;
            const uint16_t *u_sc = base_sc + static_cast<size_t>(idx_e) * exp_sc_stride + static_cast<size_t>(u_tile) * static_cast<size_t>(n_grp) * 16u;
            const bf16 *xp = ga.x_in + static_cast<size_t>(r) * static_cast<size_t>(ga.hidden);

            float g_acc = 0.0f, u_acc = 0.0f;
            for (int grp = 0; grp < n_grp; ++grp) {
              esimd::simd<bf16, 128> xb = esimd::block_load<bf16, 128>(xp + grp * 128);
              const float sg = fp16_bits_to_f32(g_sc[grp * 16 + lane]);
              const float su = fp16_bits_to_f32(u_sc[grp * 16 + lane]);
              esimd::simd<uint32_t, 16> gp = load_maybe_stream<uint32_t, 16, StreamL2>(g_pk + grp * 256 + lane * 16);
              esimd::simd<uint32_t, 16> up = load_maybe_stream<uint32_t, 16, StreamL2>(u_pk + grp * 256 + lane * 16);
              esimd::simd<float, 16> gs(0.0f), us(0.0f);
              for (int b = 0; b < 8; ++b) {
                esimd::simd<float, 16> xf = xb.select<16, 8>(b);
                esimd::simd<int32_t, 16> gi = esimd::simd<int32_t, 16>((gp >> (4 * b)) & 0xFu) - 8;
                esimd::simd<int32_t, 16> ui = esimd::simd<int32_t, 16>((up >> (4 * b)) & 0xFu) - 8;
                gs += xf * esimd::simd<float, 16>(gi);
                us += xf * esimd::simd<float, 16>(ui);
              }
              g_acc += hsum16(gs) * sg;
              u_acc += hsum16(us) * su;
            }
            ga.act_scratch[rk * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(o)] =
                static_cast<bf16>(scalar_swiglu_clamped(g_acc, u_acc, ga.swiglu_limit));
          });
    });

    if (hadamard_block > 0) {
      ev_gu = kernels::hadamard_transform_bf16(q, act_scratch, act_scratch, rows * topk, moe_inter, hadamard_block, 0, 0, &ev_gu);
    }
    const size_t dn_work = static_cast<size_t>(rows) * static_cast<size_t>(hidden);
    return q.submit([&](sycl::handler &h) {
      h.depends_on(ev_gu);
      h.parallel_for<Ling33MoeInt4DnK<StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(dn_work), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const int r = static_cast<int>(gid / static_cast<size_t>(da.hidden));
            const int o = static_cast<int>(gid - static_cast<size_t>(r) * static_cast<size_t>(da.hidden));
            const int n_grp = da.moe_inter / 128;
            const int dn_tiles = da.hidden / 16;
            const int tile = o / 16;
            const int lane = o & 15;
            const size_t exp_pk_stride = static_cast<size_t>(dn_tiles) * static_cast<size_t>(n_grp) * 256u;
            const size_t exp_sc_stride = static_cast<size_t>(dn_tiles) * static_cast<size_t>(n_grp) * 16u;

            float total = 0.0f;
            for (int k = 0; k < da.topk; ++k) {
              const size_t rk = static_cast<size_t>(r) * static_cast<size_t>(da.topk) + static_cast<size_t>(k);
              const int le = da.topk_ids[rk] - da.expert_begin;
              if (le < 0 || le >= da.total_count) continue;
              const bool is_cold = (le >= da.hot_count);
              if (is_cold ? (!da.cold_dn_pk || !da.cold_dn_sc) : (!da.dn_pk || !da.dn_sc)) continue;
              const int idx_e = is_cold ? (le - da.hot_count) : le;
              const uint32_t *base_pk = is_cold ? da.cold_dn_pk : da.dn_pk;
              const uint16_t *base_sc = is_cold ? da.cold_dn_sc : da.dn_sc;
              const float rw = da.topk_w[rk];
              const bf16 *ap = da.act_scratch + rk * static_cast<size_t>(da.moe_inter);
              const uint32_t *d_pk = base_pk + static_cast<size_t>(idx_e) * exp_pk_stride + static_cast<size_t>(tile) * static_cast<size_t>(n_grp) * 256u;
              const uint16_t *d_sc = base_sc + static_cast<size_t>(idx_e) * exp_sc_stride + static_cast<size_t>(tile) * static_cast<size_t>(n_grp) * 16u;
              float d_acc = 0.0f;
              for (int grp = 0; grp < n_grp; ++grp) {
                esimd::simd<bf16, 128> ab = esimd::block_load<bf16, 128>(ap + grp * 128);
                const float sd = fp16_bits_to_f32(d_sc[grp * 16 + lane]);
                esimd::simd<uint32_t, 16> dp = load_maybe_stream<uint32_t, 16, StreamL2>(d_pk + grp * 256 + lane * 16);
                esimd::simd<float, 16> ds(0.0f);
                for (int b = 0; b < 8; ++b) {
                  esimd::simd<float, 16> af = ab.select<16, 8>(b);
                  esimd::simd<int32_t, 16> di = esimd::simd<int32_t, 16>((dp >> (4 * b)) & 0xFu) - 8;
                  ds += af * esimd::simd<float, 16>(di);
                }
                d_acc += hsum16(ds) * sd;
              }
              total += rw * d_acc;
            }
            da.out_f32_accum[gid] = total;
          });
    });
  };
  return use_stuc ? launch(std::true_type{}) : launch(std::false_type{});
}

sycl::event k_ling33_moe_iq_esimd(
    sycl::queue &q, Ling33ExpertFmt fmt, int rows, int topk, int hidden, int moe_inter,
    int expert_begin, int hot_count, int total_count,
    const bf16 *x_in, const int32_t *topk_ids, const float *topk_w,
    const uint16_t *gu_iq_soa16, const uint16_t *dn_iq_soa16,
    const uint16_t *cold_gu_iq_host, const uint16_t *cold_dn_iq_host,
    const Ling33IqTablesDev &tables,
    bf16 *act_scratch, float *out_f32_accum, float swiglu_limit, int hadamard_block) {
  if (!ling33_fmt_is_iq(fmt) || rows <= 0 || topk <= 0 || (hidden % 256) != 0 || (moe_inter % 256) != 0 || total_count <= 0 || hot_count < 0 || hot_count > total_count) {
    throw std::invalid_argument("k_ling33_moe_iq_esimd: invalid IQ format or dims");
  }
  if (hadamard_block > 0) kernels::validate_hadamard_block(hadamard_block, moe_inter, "ling33 iq moe_inter");
  const int bb = ling33_iq_block_bytes(fmt);
  const uint64_t *grid = nullptr;
  int kind = 0;
  switch (fmt) {
    case Ling33ExpertFmt::iq3_s:   kind = 0; grid = tables.iq3s_bf16; break;
    case Ling33ExpertFmt::iq2_s:   kind = 1; grid = tables.iq2s_bf16; break;
    case Ling33ExpertFmt::iq2_xs:  kind = 2; grid = tables.iq2xs_bf16; break;
    case Ling33ExpertFmt::iq2_xxs: kind = 3; grid = tables.iq2xxs_bf16; break;
    default: throw std::invalid_argument("k_ling33_moe_iq_esimd: non-IQ format");
  }

  const bool use_stuc = ling33_allow_stream_l2(q, true);
  const MoeIqGuArgs ga{x_in, topk_ids, gu_iq_soa16, cold_gu_iq_host, grid, tables.ksigns_128, act_scratch,
                       rows, topk, hidden, moe_inter, expert_begin, hot_count, total_count, bb, swiglu_limit};
  const MoeIqDnArgs da{act_scratch, topk_ids, topk_w, dn_iq_soa16, cold_dn_iq_host, grid, tables.ksigns_128, out_f32_accum,
                       rows, topk, hidden, moe_inter, expert_begin, hot_count, total_count, bb};

  auto dispatch_kind = [&](auto kind_tag, auto st_tag) {
    constexpr int IqKind = decltype(kind_tag)::value;
    constexpr bool StreamL2 = decltype(st_tag)::value;
    constexpr int kWg = 16;
    const size_t gu_work = static_cast<size_t>(rows) * static_cast<size_t>(topk) * static_cast<size_t>(moe_inter);
    auto ev_gu = q.submit([&](sycl::handler &h) {
      h.parallel_for<Ling33MoeIqGuK<IqKind, StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(gu_work), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const size_t pair = gid / static_cast<size_t>(ga.moe_inter);
            const int o = static_cast<int>(gid - pair * static_cast<size_t>(ga.moe_inter));
            const int r = static_cast<int>(pair / static_cast<size_t>(ga.topk));
            const int k = static_cast<int>(pair - static_cast<size_t>(r) * static_cast<size_t>(ga.topk));
            const size_t rk = static_cast<size_t>(r) * static_cast<size_t>(ga.topk) + static_cast<size_t>(k);
            const int le = ga.topk_ids[rk] - ga.expert_begin;
            if (le < 0 || le >= ga.total_count) return;
            const bool is_cold = (le >= ga.hot_count);
            if (is_cold ? !ga.cold_gu_iq : !ga.gu_iq) return;
            const int idx_e = is_cold ? (le - ga.hot_count) : le;
            const uint16_t *base_gu = is_cold ? ga.cold_gu_iq : ga.gu_iq;

            const int n_blk = ga.hidden / 256;
            const int u16_per_blk = ga.block_bytes / 2;
            const size_t blk_stride = static_cast<size_t>(u16_per_blk) * 16u;
            const size_t tile_stride = static_cast<size_t>(n_blk) * blk_stride;
            const size_t exp_stride = static_cast<size_t>((2 * ga.moe_inter) / 16) * tile_stride;
            const int lane = o & 15;
            const uint16_t *g_tile = base_gu + static_cast<size_t>(idx_e) * exp_stride + static_cast<size_t>(o / 16) * tile_stride;
            const uint16_t *u_tile = base_gu + static_cast<size_t>(idx_e) * exp_stride + static_cast<size_t>((o + ga.moe_inter) / 16) * tile_stride;
            const bf16 *xp = ga.x_in + static_cast<size_t>(r) * static_cast<size_t>(ga.hidden);

            float g_acc = 0.0f, u_acc = 0.0f;
            for (int b = 0; b < n_blk; ++b) {
              const bf16 *xb = xp + b * 256;
              g_acc += iq_block_dot_1lane<IqKind, StreamL2>(g_tile + static_cast<size_t>(b) * blk_stride, lane, xb, ga.grid_bf16, ga.ksigns_128);
              u_acc += iq_block_dot_1lane<IqKind, StreamL2>(u_tile + static_cast<size_t>(b) * blk_stride, lane, xb, ga.grid_bf16, ga.ksigns_128);
            }
            ga.act_scratch[rk * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(o)] =
                static_cast<bf16>(scalar_swiglu_clamped(g_acc, u_acc, ga.swiglu_limit));
          });
    });

    if (hadamard_block > 0) {
      ev_gu = kernels::hadamard_transform_bf16(q, act_scratch, act_scratch, rows * topk, moe_inter, hadamard_block, 0, 0, &ev_gu);
    }
    const size_t dn_work = static_cast<size_t>(rows) * static_cast<size_t>(hidden);
    return q.submit([&](sycl::handler &h) {
      h.depends_on(ev_gu);
      h.parallel_for<Ling33MoeIqDnK<IqKind, StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(dn_work), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const int r = static_cast<int>(gid / static_cast<size_t>(da.hidden));
            const int o = static_cast<int>(gid - static_cast<size_t>(r) * static_cast<size_t>(da.hidden));
            const int n_blk = da.moe_inter / 256;
            const int u16_per_blk = da.block_bytes / 2;
            const size_t blk_stride = static_cast<size_t>(u16_per_blk) * 16u;
            const size_t tile_stride = static_cast<size_t>(n_blk) * blk_stride;
            const size_t exp_stride = static_cast<size_t>(da.hidden / 16) * tile_stride;
            const int lane = o & 15;

            float total = 0.0f;
            for (int k = 0; k < da.topk; ++k) {
              const size_t rk = static_cast<size_t>(r) * static_cast<size_t>(da.topk) + static_cast<size_t>(k);
              const int le = da.topk_ids[rk] - da.expert_begin;
              if (le < 0 || le >= da.total_count) continue;
              const bool is_cold = (le >= da.hot_count);
              if (is_cold ? !da.cold_dn_iq : !da.dn_iq) continue;
              const int idx_e = is_cold ? (le - da.hot_count) : le;
              const uint16_t *base_dn = is_cold ? da.cold_dn_iq : da.dn_iq;
              const uint16_t *d_tile = base_dn + static_cast<size_t>(idx_e) * exp_stride + static_cast<size_t>(o / 16) * tile_stride;
              const bf16 *ap = da.act_scratch + rk * static_cast<size_t>(da.moe_inter);
              float d_acc = 0.0f;
              for (int b = 0; b < n_blk; ++b) {
                d_acc += iq_block_dot_1lane<IqKind, StreamL2>(d_tile + static_cast<size_t>(b) * blk_stride, lane, ap + b * 256, da.grid_bf16, da.ksigns_128);
              }
              total += da.topk_w[rk] * d_acc;
            }
            da.out_f32_accum[gid] = total;
          });
    });
  };

  auto dispatch_st = [&](auto kind_tag) {
    return use_stuc ? dispatch_kind(kind_tag, std::true_type{}) : dispatch_kind(kind_tag, std::false_type{});
  };
  switch (kind) {
    case 0: return dispatch_st(std::integral_constant<int, 0>{});
    case 1: return dispatch_st(std::integral_constant<int, 1>{});
    case 2: return dispatch_st(std::integral_constant<int, 2>{});
    default: return dispatch_st(std::integral_constant<int, 3>{});
  }
}

sycl::event k_ling33_kda_prefill_esimd(
    sycl::queue &q, int slot, int n_tok,
    int n_heads, int head_dim, int conv_k, bool dt_per_head,
    const bf16 *q_raw, const bf16 *k_raw, const bf16 *v_raw,
    const bf16 *f_raw, const float *b_raw, const bf16 *g_raw,
    const float *q_conv_w, const float *k_conv_w, const float *v_conv_w,
    const float *a_log, const float *dt_bias, const float *o_norm_w,
    float *q_conv_state, float *k_conv_state, float *v_conv_state,
    float *rec_state, bf16 *out_bf16,
    float lower_bound, float eps) {
  if (slot < 0 || n_tok <= 0 || n_heads <= 0 || head_dim != 128 || conv_k != 4) {
    throw std::invalid_argument("k_ling33_kda_prefill_esimd: expects slot>=0, n_tok>0, head_dim=128, conv_k=4");
  }
  const KdaPrefillArgs a{q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                         q_conv_w, k_conv_w, v_conv_w, a_log, dt_bias, o_norm_w,
                         q_conv_state, k_conv_state, v_conv_state, rec_state, out_bf16,
                         slot, n_tok, n_heads, head_dim, conv_k, dt_per_head ? 1 : 0, lower_bound, eps};
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33KdaPrefillK>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_heads)), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int hd = static_cast<int>(it.get_global_id(0));
          const int D = 128;
          const int H_all = a.n_heads * D;
          const size_t cs_base = (static_cast<size_t>(a.slot) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D)) * 4u;
          float *S = a.rec_state + (static_cast<size_t>(a.slot) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) *
                                       static_cast<size_t>(D * D);
          const float a_exp = esimd::exp(esimd::simd<float, 1>(a.a_log[hd]))[0];

          for (int t = 0; t < a.n_tok; ++t) {
            const size_t tok_off = static_cast<size_t>(t) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D);
            float q_norm_sq = 0.0f;
            float k_norm_sq = 0.0f;
            esimd::simd<float, 128> qv, kv, vv, alphav;

            for (int c = 0; c < D; c += 16) {
              esimd::simd<float, 16> qr = esimd::block_load<bf16, 16>(a.q_raw + tok_off + c);
              esimd::simd<float, 16> kr = esimd::block_load<bf16, 16>(a.k_raw + tok_off + c);
              esimd::simd<float, 16> vr = esimd::block_load<bf16, 16>(a.v_raw + tok_off + c);
              esimd::simd<float, 16> qa(0.0f), ka(0.0f), va(0.0f);
              for (int j = 0; j < 16; ++j) {
                const size_t off = cs_base + static_cast<size_t>(c + j) * 4u;
                const size_t woff = static_cast<size_t>(hd * D + c + j) * 4u;
                float q0 = a.q_conv_state[off + 1], q1 = a.q_conv_state[off + 2], q2 = a.q_conv_state[off + 3], q3 = qr[j];
                a.q_conv_state[off + 0] = q0; a.q_conv_state[off + 1] = q1; a.q_conv_state[off + 2] = q2; a.q_conv_state[off + 3] = q3;
                qa[j] = q0 * a.q_conv_w[woff + 0] + q1 * a.q_conv_w[woff + 1] + q2 * a.q_conv_w[woff + 2] + q3 * a.q_conv_w[woff + 3];

                float k0 = a.k_conv_state[off + 1], k1 = a.k_conv_state[off + 2], k2 = a.k_conv_state[off + 3], k3 = kr[j];
                a.k_conv_state[off + 0] = k0; a.k_conv_state[off + 1] = k1; a.k_conv_state[off + 2] = k2; a.k_conv_state[off + 3] = k3;
                ka[j] = k0 * a.k_conv_w[woff + 0] + k1 * a.k_conv_w[woff + 1] + k2 * a.k_conv_w[woff + 2] + k3 * a.k_conv_w[woff + 3];

                float v0 = a.v_conv_state[off + 1], v1 = a.v_conv_state[off + 2], v2 = a.v_conv_state[off + 3], v3 = vr[j];
                a.v_conv_state[off + 0] = v0; a.v_conv_state[off + 1] = v1; a.v_conv_state[off + 2] = v2; a.v_conv_state[off + 3] = v3;
                va[j] = v0 * a.v_conv_w[woff + 0] + v1 * a.v_conv_w[woff + 1] + v2 * a.v_conv_w[woff + 2] + v3 * a.v_conv_w[woff + 3];
              }
              qa = vec16_silu(qa);
              ka = vec16_silu(ka);
              va = vec16_silu(va);
              q_norm_sq += hsum16(qa * qa);
              k_norm_sq += hsum16(ka * ka);
              qv.select<16, 1>(c) = qa;
              kv.select<16, 1>(c) = ka;
              vv.select<16, 1>(c) = va;

              esimd::simd<float, 16> fv = esimd::block_load<bf16, 16>(a.f_raw + tok_off + c);
              esimd::simd<float, 16> dt = a.dt_per_head ? esimd::simd<float, 16>(a.dt_bias[hd])
                                                        : esimd::block_load<float, 16>(a.dt_bias + hd * D + c);
              esimd::simd<float, 16> g_decay = a.lower_bound * vec16_sigmoid(a_exp * (fv + dt));
              alphav.select<16, 1>(c) = esimd::exp(g_decay);
            }

            const float q_scale = (1.0f / esimd::sqrt(esimd::simd<float, 1>(q_norm_sq + a.eps))[0]) * 0.0883883476f;
            const float k_scale = 1.0f / esimd::sqrt(esimd::simd<float, 1>(k_norm_sq + a.eps))[0];
            const float beta = scalar_sigmoid(a.b_raw[static_cast<size_t>(t) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)]);

            for (int c = 0; c < D; c += 16) {
              qv.select<16, 1>(c) = qv.select<16, 1>(c) * q_scale;
              kv.select<16, 1>(c) = kv.select<16, 1>(c) * k_scale;
            }

            esimd::simd<float, 128> ov(0.0f);
            for (int j0 = 0; j0 < D; j0 += 16) {
              esimd::simd<float, 16> v_pred(0.0f);
              for (int i = 0; i < D; ++i) {
                const float ai = static_cast<float>(alphav[i]);
                const float ki = static_cast<float>(kv[i]);
                float *srow = S + static_cast<size_t>(i) * 128u + static_cast<size_t>(j0);
                esimd::simd<float, 16> sv = esimd::block_load<float, 16>(srow) * ai;
                esimd::block_store<float, 16>(srow, sv);
                v_pred += sv * ki;
              }
              esimd::simd<float, 16> delta = beta * (vv.select<16, 1>(j0) - v_pred);
              esimd::simd<float, 16> o_acc(0.0f);
              for (int i = 0; i < D; ++i) {
                const float ki = static_cast<float>(kv[i]);
                const float qi = static_cast<float>(qv[i]);
                float *srow = S + static_cast<size_t>(i) * 128u + static_cast<size_t>(j0);
                esimd::simd<float, 16> sv = esimd::block_load<float, 16>(srow) + delta * ki;
                esimd::block_store<float, 16>(srow, sv);
                o_acc += sv * qi;
              }
              ov.select<16, 1>(j0) = o_acc;
            }

            float o_ss = 0.0f;
            for (int c = 0; c < D; c += 16) {
              esimd::simd<float, 16> x = ov.select<16, 1>(c);
              o_ss += hsum16(x * x);
            }
            const float o_inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(o_ss / 128.0f + a.eps))[0];
            for (int c = 0; c < D; c += 16) {
              esimd::simd<float, 16> x = ov.select<16, 1>(c) * o_inv;
              esimd::simd<float, 16> nw = esimd::block_load<float, 16>(a.o_norm_w + c);
              esimd::simd<float, 16> gv = esimd::block_load<bf16, 16>(a.g_raw + tok_off + c);
              esimd::simd<float, 16> y = (x * nw) * vec16_sigmoid(gv);
              esimd::block_store<bf16, 16>(a.out_bf16 + tok_off + c, esimd::simd<bf16, 16>(y));
            }
          }
        });
  });
}

sycl::event k_ling33_csa_mla_prefill_esimd(
    sycl::queue &q, int slot, int pos0, int n_tok,
    int max_ctx, int n_heads, int kv_lora_rank, int qk_rope_dim,
    const bf16 *q_absorbed, const bf16 *q_pe_in,
    const bf16 *kv_latent_in, const bf16 *k_pe_in, const bf16 *g_gate_in,
    const float *rope_cos, const float *rope_sin,
    int8_t *kv_cache_i8, uint16_t *kv_scale_f16, bool kv_int4,
    float attn_scale, bf16 *ctx_latent_out) {
  if (slot < 0 || pos0 < 0 || n_tok <= 0 || pos0 + n_tok > max_ctx || n_heads <= 0 || kv_lora_rank != 512 || qk_rope_dim != 64) {
    throw std::invalid_argument("k_ling33_csa_mla_prefill_esimd: invalid dims or context overflow");
  }
  const CsaMlaPrefillArgs a{q_absorbed, q_pe_in, kv_latent_in, k_pe_in, g_gate_in,
                            rope_cos, rope_sin, kv_cache_i8, kv_scale_f16, ctx_latent_out,
                            slot, pos0, n_tok, max_ctx, n_heads, kv_lora_rank, qk_rope_dim,
                            kv_int4 ? 1 : 0, attn_scale};

  // Phase 1 (race-free): write all `n_tok` quantized rotated KV latent rows [pos0 .. pos0+n_tok-1] in parallel!
  sycl::event ev_kv = q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33CsaKvWritePrefillK>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_tok)), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int t = static_cast<int>(it.get_global_id(0));
          const int pos = a.pos0 + t;
          constexpr int kLat = 512;
          constexpr int kRope = 64;
          constexpr int kTot = kLat + kRope;
          const int row_bytes = a.kv_int4 ? (kTot / 2) : kTot;
          const size_t slot_stride = static_cast<size_t>(a.max_ctx) * static_cast<size_t>(row_bytes);
          int8_t *cache_slot = a.kv_cache_i8 + static_cast<size_t>(a.slot) * slot_stride;
          uint16_t *sc_slot = a.kv_scale_f16 + static_cast<size_t>(a.slot) * static_cast<size_t>(a.max_ctx);

          const size_t half_rope = static_cast<size_t>(a.qk_rope_dim / 2);
          esimd::simd<float, 32> cs = esimd::block_load<float, 32>(a.rope_cos + static_cast<size_t>(t) * half_rope);
          esimd::simd<float, 32> sn = esimd::block_load<float, 32>(a.rope_sin + static_cast<size_t>(t) * half_rope);
          esimd::simd<float, 64> k_pe_rot;
          {
            const bf16 *kp = a.k_pe_in + static_cast<size_t>(t) * static_cast<size_t>(a.qk_rope_dim);
            esimd::simd<float, 64> raw = esimd::block_load<bf16, 64>(kp);
            esimd::simd<float, 32> x0 = raw.select<32, 2>(0);
            esimd::simd<float, 32> x1 = raw.select<32, 2>(1);
            k_pe_rot.select<32, 2>(0) = x0 * cs - x1 * sn;
            k_pe_rot.select<32, 2>(1) = x0 * sn + x1 * cs;
          }

          const bf16 *kv_cur = a.kv_latent_in + static_cast<size_t>(t) * static_cast<size_t>(a.kv_lora_rank);
          float amax = 0.0f;
          for (int c = 0; c < kLat; c += 32) {
            esimd::simd<float, 32> v = esimd::abs(esimd::simd<float, 32>(esimd::block_load<bf16, 32>(kv_cur + c)));
            amax = esimd::max<float>(amax, esimd::hmax<float>(v));
          }
          amax = esimd::max<float>(amax, esimd::hmax<float>(esimd::abs(k_pe_rot)));
          const float qmax = a.kv_int4 ? 7.0f : 127.0f;
          const float sc = (amax > 1e-8f) ? (amax / qmax) : 1.0f;
          const float inv = 1.0f / sc;
          sc_slot[pos] = f32_to_fp16_bits(sc);
          int8_t *dst = cache_slot + static_cast<size_t>(pos) * static_cast<size_t>(row_bytes);
          if (!a.kv_int4) {
            for (int c = 0; c < kLat; c += 32) {
              esimd::simd<float, 32> v = esimd::simd<float, 32>(esimd::block_load<bf16, 32>(kv_cur + c)) * inv;
              v = esimd::min<float>(esimd::max<float>(v, -127.0f), 127.0f);
              esimd::simd<int32_t, 32> qi = esimd::rnde<int32_t>(v);
              esimd::block_store<int8_t, 32>(dst + c, esimd::simd<int8_t, 32>(qi));
            }
            for (int c = 0; c < kRope; c += 32) {
              esimd::simd<float, 32> v = k_pe_rot.select<32, 1>(c) * inv;
              v = esimd::min<float>(esimd::max<float>(v, -127.0f), 127.0f);
              esimd::simd<int32_t, 32> qi = esimd::rnde<int32_t>(v);
              esimd::block_store<int8_t, 32>(dst + kLat + c, esimd::simd<int8_t, 32>(qi));
            }
          } else {
            for (int c = 0; c < kLat; c += 32) {
              esimd::simd<float, 32> v = esimd::simd<float, 32>(esimd::block_load<bf16, 32>(kv_cur + c)) * inv;
              v = esimd::min<float>(esimd::max<float>(v, -7.0f), 7.0f);
              esimd::simd<int32_t, 32> qi = esimd::rnde<int32_t>(v) + 8;
              esimd::simd<uint8_t, 16> pk;
              for (int j = 0; j < 16; ++j) pk[j] = static_cast<uint8_t>((qi[2 * j] & 0xFu) | ((qi[2 * j + 1] & 0xFu) << 4));
              esimd::block_store<uint8_t, 16>(reinterpret_cast<uint8_t *>(dst) + (c / 2), pk);
            }
            for (int c = 0; c < kRope; c += 32) {
              esimd::simd<float, 32> v = k_pe_rot.select<32, 1>(c) * inv;
              v = esimd::min<float>(esimd::max<float>(v, -7.0f), 7.0f);
              esimd::simd<int32_t, 32> qi = esimd::rnde<int32_t>(v) + 8;
              esimd::simd<uint8_t, 16> pk;
              for (int j = 0; j < 16; ++j) pk[j] = static_cast<uint8_t>((qi[2 * j] & 0xFu) | ((qi[2 * j + 1] & 0xFu) << 4));
              esimd::block_store<uint8_t, 16>(reinterpret_cast<uint8_t *>(dst) + ((kLat + c) / 2), pk);
            }
          }
        });
  });

  // Phase 2 (depends_on ev_kv): batched causal attention for all (t_q in [0..n_tok), hd in [0..n_heads)).
  const size_t total = static_cast<size_t>(n_tok) * static_cast<size_t>(n_heads);
  return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_kv);
    h.parallel_for<Ling33CsaMlaPrefillK>(
        sycl::nd_range<1>(sycl::range<1>(total), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int gid = static_cast<int>(it.get_global_id(0));
          const int tq = gid / a.n_heads;
          const int hd = gid - tq * a.n_heads;
          const int pos = a.pos0 + tq;

          constexpr int kLat = 512;
          constexpr int kRope = 64;
          constexpr int kTot = kLat + kRope;
          const int row_bytes = a.kv_int4 ? (kTot / 2) : kTot;
          const size_t slot_stride = static_cast<size_t>(a.max_ctx) * static_cast<size_t>(row_bytes);
          const int8_t *cache_slot = a.kv_cache_i8 + static_cast<size_t>(a.slot) * slot_stride;
          const uint16_t *sc_slot = a.kv_scale_f16 + static_cast<size_t>(a.slot) * static_cast<size_t>(a.max_ctx);

          const size_t half_rope = static_cast<size_t>(a.qk_rope_dim / 2);
          esimd::simd<float, 32> cs = esimd::block_load<float, 32>(a.rope_cos + static_cast<size_t>(tq) * half_rope);
          esimd::simd<float, 32> sn = esimd::block_load<float, 32>(a.rope_sin + static_cast<size_t>(tq) * half_rope);

          esimd::simd<float, 64> q_pe_rot;
          {
            const bf16 *qp = a.q_pe_in + (static_cast<size_t>(tq) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(a.qk_rope_dim);
            esimd::simd<float, 64> raw = esimd::block_load<bf16, 64>(qp);
            esimd::simd<float, 32> x0 = raw.select<32, 2>(0);
            esimd::simd<float, 32> x1 = raw.select<32, 2>(1);
            q_pe_rot.select<32, 2>(0) = x0 * cs - x1 * sn;
            q_pe_rot.select<32, 2>(1) = x0 * sn + x1 * cs;
          }

          const bf16 *qa_ptr = a.q_absorbed + (static_cast<size_t>(tq) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 512u;
          bf16 *out_ptr = a.ctx_latent_out + (static_cast<size_t>(tq) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * 512u;
          const float g_sig = a.g_gate_in
                                  ? scalar_sigmoid(static_cast<float>(a.g_gate_in[static_cast<size_t>(tq) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)]))
                                  : 1.0f;

          float m_max = -1e30f;
          float l_sum = 0.0f;
          for (int k_pos = 0; k_pos <= pos; ++k_pos) {
            float dot = 0.0f;
            const float sc = fp16_bits_to_f32(sc_slot[k_pos]);
            const int8_t *src = cache_slot + static_cast<size_t>(k_pos) * static_cast<size_t>(row_bytes);
            if (!a.kv_int4) {
              for (int c = 0; c < kLat; c += 32) {
                esimd::simd<float, 32> qv = esimd::block_load<bf16, 32>(qa_ptr + c);
                esimd::simd<float, 32> kv = esimd::simd<float, 32>(esimd::block_load<int8_t, 32>(src + c)) * sc;
                dot += hsum32(qv * kv);
              }
              for (int c = 0; c < kRope; c += 32) {
                esimd::simd<float, 32> kv = esimd::simd<float, 32>(esimd::block_load<int8_t, 32>(src + kLat + c)) * sc;
                dot += hsum32(q_pe_rot.select<32, 1>(c) * kv);
              }
            } else {
              const uint8_t *usrc = reinterpret_cast<const uint8_t *>(src);
              for (int c = 0; c < kLat; c += 32) {
                esimd::simd<float, 32> qv = esimd::block_load<bf16, 32>(qa_ptr + c);
                esimd::simd<uint8_t, 16> pk = esimd::block_load<uint8_t, 16>(usrc + (c / 2));
                esimd::simd<float, 32> kv;
                kv.select<16, 2>(0) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>(pk & 0xFu) - 8) * sc;
                kv.select<16, 2>(1) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>((pk >> 4) & 0xFu) - 8) * sc;
                dot += hsum32(qv * kv);
              }
              for (int c = 0; c < kRope; c += 32) {
                esimd::simd<uint8_t, 16> pk = esimd::block_load<uint8_t, 16>(usrc + ((kLat + c) / 2));
                esimd::simd<float, 32> kv;
                kv.select<16, 2>(0) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>(pk & 0xFu) - 8) * sc;
                kv.select<16, 2>(1) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>((pk >> 4) & 0xFu) - 8) * sc;
                dot += hsum32(q_pe_rot.select<32, 1>(c) * kv);
              }
            }
            const float s = dot * a.attn_scale;
            if (s > m_max) {
              l_sum = l_sum * esimd::exp(esimd::simd<float, 1>(m_max - s))[0] + 1.0f;
              m_max = s;
            } else {
              l_sum += esimd::exp(esimd::simd<float, 1>(s - m_max))[0];
            }
          }

          const float inv_l = (l_sum > 0.0f ? (1.0f / l_sum) : 0.0f) * g_sig;
          for (int c0 = 0; c0 < kLat; c0 += 32) {
            esimd::simd<float, 32> acc(0.0f);
            for (int k_pos = 0; k_pos <= pos; ++k_pos) {
              float dot = 0.0f;
              esimd::simd<float, 32> v_tile(0.0f);
              const float sc = fp16_bits_to_f32(sc_slot[k_pos]);
              const int8_t *src = cache_slot + static_cast<size_t>(k_pos) * static_cast<size_t>(row_bytes);
              if (!a.kv_int4) {
                for (int c = 0; c < kLat; c += 32) {
                  esimd::simd<float, 32> qv = esimd::block_load<bf16, 32>(qa_ptr + c);
                  esimd::simd<float, 32> kv = esimd::simd<float, 32>(esimd::block_load<int8_t, 32>(src + c)) * sc;
                  dot += hsum32(qv * kv);
                  if (c == c0) v_tile = kv;
                }
                for (int c = 0; c < kRope; c += 32) {
                  esimd::simd<float, 32> kv = esimd::simd<float, 32>(esimd::block_load<int8_t, 32>(src + kLat + c)) * sc;
                  dot += hsum32(q_pe_rot.select<32, 1>(c) * kv);
                }
              } else {
                const uint8_t *usrc = reinterpret_cast<const uint8_t *>(src);
                for (int c = 0; c < kLat; c += 32) {
                  esimd::simd<float, 32> qv = esimd::block_load<bf16, 32>(qa_ptr + c);
                  esimd::simd<uint8_t, 16> pk = esimd::block_load<uint8_t, 16>(usrc + (c / 2));
                  esimd::simd<float, 32> kv;
                  kv.select<16, 2>(0) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>(pk & 0xFu) - 8) * sc;
                  kv.select<16, 2>(1) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>((pk >> 4) & 0xFu) - 8) * sc;
                  dot += hsum32(qv * kv);
                  if (c == c0) v_tile = kv;
                }
                for (int c = 0; c < kRope; c += 32) {
                  esimd::simd<uint8_t, 16> pk = esimd::block_load<uint8_t, 16>(usrc + ((kLat + c) / 2));
                  esimd::simd<float, 32> kv;
                  kv.select<16, 2>(0) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>(pk & 0xFu) - 8) * sc;
                  kv.select<16, 2>(1) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>((pk >> 4) & 0xFu) - 8) * sc;
                  dot += hsum32(q_pe_rot.select<32, 1>(c) * kv);
                }
              }
              const float w = esimd::exp(esimd::simd<float, 1>(dot * a.attn_scale - m_max))[0];
              acc += v_tile * w;
            }
            esimd::block_store<bf16, 32>(out_ptr + c0, esimd::simd<bf16, 32>(acc * inv_l));
          }
        });
  });
}

sycl::event k_ling33_csa_mla_splitk_esimd(
    sycl::queue &q, int rows, const int32_t *slots_dev, const int32_t *pos_dev,
    int max_ctx, int n_heads, int kv_lora_rank, int qk_rope_dim, int n_splits,
    const bf16 *q_absorbed, const bf16 *q_pe_in,
    const bf16 *kv_latent_in, const bf16 *k_pe_in, const bf16 *g_gate_in,
    const float *rope_cos, const float *rope_sin,
    int8_t *kv_cache_i8, uint16_t *kv_scale_f16, bool kv_int4,
    float attn_scale,
    float *d_attn_split, float *part_m, float *part_l,
    bf16 *ctx_latent_out) {
  if (rows <= 0 || max_ctx <= 0 || n_heads <= 0 || kv_lora_rank != 512 || qk_rope_dim != 64 ||
      n_splits < 1 || n_splits > kFaSplitHi) {
    throw std::invalid_argument("k_ling33_csa_mla_splitk_esimd: invalid dims or n_splits > kFaSplitHi(64)");
  }

  // Phase 1 (race-free): write current token KV rows into cache at pos_dev[r]
  const CsaMlaArgs wa{slots_dev, pos_dev, q_absorbed, q_pe_in, kv_latent_in, k_pe_in, g_gate_in,
                      rope_cos, rope_sin, kv_cache_i8, kv_scale_f16, ctx_latent_out,
                      rows, max_ctx, n_heads, kv_lora_rank, qk_rope_dim, kv_int4 ? 1 : 0, attn_scale};
  sycl::event ev_kv = q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33CsaSplitKvWriteK>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows)), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int r = static_cast<int>(it.get_global_id(0));
          const int slot = wa.slots_dev[r];
          const int pos = wa.pos_dev[r];
          if (pos < 0 || pos >= wa.max_ctx) return;
          constexpr int kLat = 512, kRope = 64, kTot = 576;
          const int row_bytes = wa.kv_int4 ? (kTot / 2) : kTot;
          int8_t *cache_slot = wa.kv_cache_i8 + static_cast<size_t>(slot) * static_cast<size_t>(wa.max_ctx) * static_cast<size_t>(row_bytes);
          uint16_t *sc_slot = wa.kv_scale_f16 + static_cast<size_t>(slot) * static_cast<size_t>(wa.max_ctx);
          const size_t half_rope = static_cast<size_t>(wa.qk_rope_dim / 2);
          esimd::simd<float, 32> cs = esimd::block_load<float, 32>(wa.rope_cos + static_cast<size_t>(r) * half_rope);
          esimd::simd<float, 32> sn = esimd::block_load<float, 32>(wa.rope_sin + static_cast<size_t>(r) * half_rope);
          esimd::simd<float, 64> k_pe_rot;
          {
            const bf16 *kp = wa.k_pe_in + static_cast<size_t>(r) * static_cast<size_t>(wa.qk_rope_dim);
            esimd::simd<float, 64> raw = esimd::block_load<bf16, 64>(kp);
            esimd::simd<float, 32> x0 = raw.select<32, 2>(0);
            esimd::simd<float, 32> x1 = raw.select<32, 2>(1);
            k_pe_rot.select<32, 2>(0) = x0 * cs - x1 * sn;
            k_pe_rot.select<32, 2>(1) = x0 * sn + x1 * cs;
          }
          const bf16 *kv_cur = wa.kv_latent_in + static_cast<size_t>(r) * static_cast<size_t>(wa.kv_lora_rank);
          float amax = 0.0f;
          for (int c = 0; c < kLat; c += 32) {
            esimd::simd<float, 32> v = esimd::abs(esimd::simd<float, 32>(esimd::block_load<bf16, 32>(kv_cur + c)));
            amax = esimd::max<float>(amax, esimd::hmax<float>(v));
          }
          amax = esimd::max<float>(amax, esimd::hmax<float>(esimd::abs(k_pe_rot)));
          const float qmax = wa.kv_int4 ? 7.0f : 127.0f;
          const float sc = (amax > 1e-8f) ? (amax / qmax) : 1.0f;
          const float inv = 1.0f / sc;
          sc_slot[pos] = f32_to_fp16_bits(sc);
          int8_t *dst = cache_slot + static_cast<size_t>(pos) * static_cast<size_t>(row_bytes);
          if (!wa.kv_int4) {
            for (int c = 0; c < kLat; c += 32) {
              esimd::simd<float, 32> v = esimd::min<float>(esimd::max<float>(esimd::simd<float, 32>(esimd::block_load<bf16, 32>(kv_cur + c)) * inv, -127.0f), 127.0f);
              esimd::block_store<int8_t, 32>(dst + c, esimd::simd<int8_t, 32>(esimd::rnde<int32_t>(v)));
            }
            for (int c = 0; c < kRope; c += 32) {
              esimd::simd<float, 32> v = esimd::min<float>(esimd::max<float>(k_pe_rot.select<32, 1>(c) * inv, -127.0f), 127.0f);
              esimd::block_store<int8_t, 32>(dst + kLat + c, esimd::simd<int8_t, 32>(esimd::rnde<int32_t>(v)));
            }
          } else {
            for (int c = 0; c < kLat; c += 32) {
              esimd::simd<float, 32> v = esimd::min<float>(esimd::max<float>(esimd::simd<float, 32>(esimd::block_load<bf16, 32>(kv_cur + c)) * inv, -7.0f), 7.0f);
              esimd::simd<int32_t, 32> qi = esimd::rnde<int32_t>(v) + 8;
              esimd::simd<uint8_t, 16> pk;
              for (int j = 0; j < 16; ++j) pk[j] = static_cast<uint8_t>((qi[2 * j] & 0xFu) | ((qi[2 * j + 1] & 0xFu) << 4));
              esimd::block_store<uint8_t, 16>(reinterpret_cast<uint8_t *>(dst) + (c / 2), pk);
            }
            for (int c = 0; c < kRope; c += 32) {
              esimd::simd<float, 32> v = esimd::min<float>(esimd::max<float>(k_pe_rot.select<32, 1>(c) * inv, -7.0f), 7.0f);
              esimd::simd<int32_t, 32> qi = esimd::rnde<int32_t>(v) + 8;
              esimd::simd<uint8_t, 16> pk;
              for (int j = 0; j < 16; ++j) pk[j] = static_cast<uint8_t>((qi[2 * j] & 0xFu) | ((qi[2 * j + 1] & 0xFu) << 4));
              esimd::block_store<uint8_t, 16>(reinterpret_cast<uint8_t *>(dst) + ((kLat + c) / 2), pk);
            }
          }
        });
  });

  // Phase 2 (Split-K up to kFaSplitHi=64): parallel over (row, head, split)
  const CsaSplitKArgs a{slots_dev, pos_dev, q_absorbed, q_pe_in, g_gate_in, rope_cos, rope_sin,
                        kv_cache_i8, kv_scale_f16, d_attn_split, part_m, part_l, ctx_latent_out,
                        rows, max_ctx, n_heads, kv_lora_rank, qk_rope_dim, n_splits, kv_int4 ? 1 : 0, attn_scale};
  const size_t split_work = static_cast<size_t>(rows) * static_cast<size_t>(n_heads) * static_cast<size_t>(n_splits);
  sycl::event ev_sp = q.submit([&](sycl::handler &h) {
    h.depends_on(ev_kv);
    h.parallel_for<Ling33CsaMlaSplitK>(
        sycl::nd_range<1>(sycl::range<1>(split_work), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t gid = it.get_global_id(0);
          const int sp = static_cast<int>(gid % static_cast<size_t>(a.n_splits));
          const size_t rh = gid / static_cast<size_t>(a.n_splits);
          const int r = static_cast<int>(rh / static_cast<size_t>(a.n_heads));
          const int slot = a.slots_dev[r];
          const int pos = a.pos_dev[r];
          const size_t meta_idx = rh * static_cast<size_t>(kFaSplitHi) + static_cast<size_t>(sp);
          if (pos < 0 || pos >= a.max_ctx) {
            a.part_m[meta_idx] = -1e30f;
            a.part_l[meta_idx] = 0.0f;
            return;
          }
          const int seq_len = pos + 1;
          const int t0 = (seq_len * sp) / a.n_splits;
          const int t1 = (seq_len * (sp + 1)) / a.n_splits;
          if (t0 >= t1) {
            a.part_m[meta_idx] = -1e30f;
            a.part_l[meta_idx] = 0.0f;
            return;
          }

          constexpr int kLat = 512, kRope = 64, kTot = 576;
          const int row_bytes = a.kv_int4 ? (kTot / 2) : kTot;
          const int8_t *cache_slot = a.kv_cache_i8 + static_cast<size_t>(slot) * static_cast<size_t>(a.max_ctx) * static_cast<size_t>(row_bytes);
          const uint16_t *sc_slot = a.kv_scale_f16 + static_cast<size_t>(slot) * static_cast<size_t>(a.max_ctx);
          const size_t half_rope = static_cast<size_t>(a.qk_rope_dim / 2);
          esimd::simd<float, 32> cs = esimd::block_load<float, 32>(a.rope_cos + static_cast<size_t>(r) * half_rope);
          esimd::simd<float, 32> sn = esimd::block_load<float, 32>(a.rope_sin + static_cast<size_t>(r) * half_rope);
          esimd::simd<float, 64> q_pe_rot;
          {
            const bf16 *qp = a.q_pe_in + rh * static_cast<size_t>(a.qk_rope_dim);
            esimd::simd<float, 64> raw = esimd::block_load<bf16, 64>(qp);
            esimd::simd<float, 32> x0 = raw.select<32, 2>(0);
            esimd::simd<float, 32> x1 = raw.select<32, 2>(1);
            q_pe_rot.select<32, 2>(0) = x0 * cs - x1 * sn;
            q_pe_rot.select<32, 2>(1) = x0 * sn + x1 * cs;
          }
          const bf16 *qa_ptr = a.q_absorbed + rh * 512u;

          float *sp_out = a.d_attn_split + meta_idx * 512u;
          for (int c = 0; c < kLat; c += 32) {
            esimd::block_store<float, 32>(sp_out + c, esimd::simd<float, 32>(0.0f));
          }

          // Single online-softmax pass over [t0, t1): computes QK dot ONCE per token (no 16x recomputation!)
          float m_max = -1e30f, l_sum = 0.0f;
          for (int t = t0; t < t1; ++t) {
            float dot = 0.0f;
            const float sc = fp16_bits_to_f32(sc_slot[t]);
            const int8_t *src = cache_slot + static_cast<size_t>(t) * static_cast<size_t>(row_bytes);
            if (!a.kv_int4) {
              for (int c = 0; c < kLat; c += 32) {
                esimd::simd<float, 32> qv = esimd::block_load<bf16, 32>(qa_ptr + c);
                esimd::simd<float, 32> kv = esimd::simd<float, 32>(esimd::block_load<int8_t, 32>(src + c)) * sc;
                dot += hsum32(qv * kv);
              }
              for (int c = 0; c < kRope; c += 32) {
                esimd::simd<float, 32> kv = esimd::simd<float, 32>(esimd::block_load<int8_t, 32>(src + kLat + c)) * sc;
                dot += hsum32(q_pe_rot.select<32, 1>(c) * kv);
              }
            } else {
              const uint8_t *usrc = reinterpret_cast<const uint8_t *>(src);
              for (int c = 0; c < kLat; c += 32) {
                esimd::simd<float, 32> qv = esimd::block_load<bf16, 32>(qa_ptr + c);
                esimd::simd<uint8_t, 16> pk = esimd::block_load<uint8_t, 16>(usrc + (c / 2));
                esimd::simd<float, 32> kv;
                kv.select<16, 2>(0) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>(pk & 0xFu) - 8) * sc;
                kv.select<16, 2>(1) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>((pk >> 4) & 0xFu) - 8) * sc;
                dot += hsum32(qv * kv);
              }
              for (int c = 0; c < kRope; c += 32) {
                esimd::simd<uint8_t, 16> pk = esimd::block_load<uint8_t, 16>(usrc + ((kLat + c) / 2));
                esimd::simd<float, 32> kv;
                kv.select<16, 2>(0) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>(pk & 0xFu) - 8) * sc;
                kv.select<16, 2>(1) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>((pk >> 4) & 0xFu) - 8) * sc;
                dot += hsum32(q_pe_rot.select<32, 1>(c) * kv);
              }
            }

            const float s = dot * a.attn_scale;
            const float m_new = (s > m_max) ? s : m_max;
            const float alpha = (t == t0) ? 0.0f : static_cast<float>(esimd::exp(esimd::simd<float, 1>(m_max - m_new))[0]);
            const float w = static_cast<float>(esimd::exp(esimd::simd<float, 1>(s - m_new))[0]);
            l_sum = l_sum * alpha + w;
            m_max = m_new;

            if (!a.kv_int4) {
              for (int c = 0; c < kLat; c += 32) {
                esimd::simd<float, 32> acc = esimd::block_load<float, 32>(sp_out + c) * alpha;
                esimd::simd<float, 32> kv = esimd::simd<float, 32>(esimd::block_load<int8_t, 32>(src + c)) * sc;
                esimd::block_store<float, 32>(sp_out + c, acc + kv * w);
              }
            } else {
              const uint8_t *usrc = reinterpret_cast<const uint8_t *>(src);
              for (int c = 0; c < kLat; c += 32) {
                esimd::simd<float, 32> acc = esimd::block_load<float, 32>(sp_out + c) * alpha;
                esimd::simd<uint8_t, 16> pk = esimd::block_load<uint8_t, 16>(usrc + (c / 2));
                esimd::simd<float, 32> kv;
                kv.select<16, 2>(0) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>(pk & 0xFu) - 8) * sc;
                kv.select<16, 2>(1) = esimd::simd<float, 16>(esimd::simd<int32_t, 16>((pk >> 4) & 0xFu) - 8) * sc;
                esimd::block_store<float, 32>(sp_out + c, acc + kv * w);
              }
            }
          }
          a.part_m[meta_idx] = m_max;
          a.part_l[meta_idx] = l_sum;
        });
  });

  // Phase 3 (`split_merge`): exact log-sum-exp reduction across all `n_splits` + head-wise sigmoid gate
  const size_t merge_work = static_cast<size_t>(rows) * static_cast<size_t>(n_heads);
  return q.submit([&](sycl::handler &h) {
    h.depends_on(ev_sp);
    h.parallel_for<Ling33CsaMlaMergeK>(
        sycl::nd_range<1>(sycl::range<1>(merge_work), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t rh = it.get_global_id(0);
          float g_m = -1e30f;
          for (int sp = 0; sp < a.n_splits; ++sp) {
            const float ml = a.part_m[rh * static_cast<size_t>(kFaSplitHi) + static_cast<size_t>(sp)];
            if (ml > g_m) g_m = ml;
          }
          float g_l = 0.0f;
          for (int sp = 0; sp < a.n_splits; ++sp) {
            const size_t idx = rh * static_cast<size_t>(kFaSplitHi) + static_cast<size_t>(sp);
            const float ll = a.part_l[idx];
            if (ll > 0.0f) g_l += ll * static_cast<float>(esimd::exp(esimd::simd<float, 1>(a.part_m[idx] - g_m))[0]);
          }
          const float g_sig = a.g_gate_in ? scalar_sigmoid(static_cast<float>(a.g_gate_in[rh])) : 1.0f;
          const float inv_l = (g_l > 0.0f ? (1.0f / g_l) : 0.0f) * g_sig;
          bf16 *dst = a.ctx_latent_out + rh * 512u;
          for (int c0 = 0; c0 < 512; c0 += 32) {
            esimd::simd<float, 32> acc(0.0f);
            for (int sp = 0; sp < a.n_splits; ++sp) {
              const size_t idx = rh * static_cast<size_t>(kFaSplitHi) + static_cast<size_t>(sp);
              if (a.part_l[idx] <= 0.0f) continue;
              const float scale = esimd::exp(esimd::simd<float, 1>(a.part_m[idx] - g_m))[0];
              acc += esimd::block_load<float, 32>(a.d_attn_split + idx * 512u + c0) * scale;
            }
            esimd::block_store<bf16, 32>(dst + c0, esimd::simd<bf16, 32>(acc * inv_l));
          }
        });
  });
}

sycl::event k_ling33_route_and_bin_small(
    sycl::queue &q, int rows, int n_experts, int n_groups, int topk_group, int topk,
    int expert_begin, int total_count,
    bool norm_topk_prob, float routed_scaling_factor,
    const bf16 *router_logits, const float *expert_bias,
    int32_t *topk_ids_out, float *topk_w_out,
    Ling33ExpertBins *bins_out) {
  if (rows <= 0 || rows > 16 || n_experts != 512 || n_groups != 8 || topk_group <= 0 || topk_group > 8 || topk <= 0 || topk > 16 || topk_group * 64 < topk) {
    throw std::invalid_argument("k_ling33_route_and_bin_small: expects rows in 1..16, 512 experts");
  }
  const RouteBinSmallArgs a{router_logits, expert_bias, topk_ids_out, topk_w_out, bins_out,
                            rows, n_experts, n_groups, topk_group, topk, expert_begin, total_count,
                            norm_topk_prob ? 1 : 0, routed_scaling_factor};
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33RouteAndBinSmallK>(
        sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
        [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
          int32_t n_u = 0;
          for (int r = 0; r < a.rows; ++r) {
            const bf16 *lg = a.router_logits + static_cast<size_t>(r) * 512u;
            float grp_score[8];
            for (int g = 0; g < 8; ++g) {
              float m1 = -1e30f, m2 = -1e30f;
              for (int c = 0; c < 64; c += 16) {
                esimd::simd<float, 16> raw = esimd::block_load<bf16, 16>(lg + g * 64 + c);
                esimd::simd<float, 16> bias = esimd::block_load<float, 16>(a.expert_bias + g * 64 + c);
                esimd::simd<float, 16> sc = vec16_sigmoid(raw) + bias;
                for (int j = 0; j < 16; ++j) {
                  const float v = sc[j];
                  if (v > m1) { m2 = m1; m1 = v; }
                  else if (v > m2) { m2 = v; }
                }
              }
              grp_score[g] = m1 + m2;
            }
            uint32_t grp_mask = 0;
            for (int k = 0; k < a.topk_group; ++k) {
              int bg = -1;
              float bv = -1e30f;
              for (int g = 0; g < 8; ++g) {
                if ((grp_mask & (1u << g)) == 0u && grp_score[g] > bv) { bv = grp_score[g]; bg = g; }
              }
              if (bg >= 0) grp_mask |= (1u << bg);
            }
            int32_t best_id[16];
            float best_sc[16], best_raw[16];
            for (int k = 0; k < a.topk; ++k) { best_id[k] = 0; best_sc[k] = -1e30f; best_raw[k] = 0.0f; }
            for (int g = 0; g < 8; ++g) {
              if ((grp_mask & (1u << g)) == 0u) continue;
              for (int c = 0; c < 64; c += 16) {
                esimd::simd<float, 16> raw = esimd::block_load<bf16, 16>(lg + g * 64 + c);
                esimd::simd<float, 16> prob = vec16_sigmoid(raw);
                esimd::simd<float, 16> bias = esimd::block_load<float, 16>(a.expert_bias + g * 64 + c);
                esimd::simd<float, 16> sc = prob + bias;
                for (int j = 0; j < 16; ++j) {
                  const float v = sc[j];
                  if (v > best_sc[a.topk - 1]) {
                    int p = a.topk - 1;
                    while (p > 0 && v > best_sc[p - 1]) {
                      best_sc[p] = best_sc[p - 1]; best_id[p] = best_id[p - 1]; best_raw[p] = best_raw[p - 1];
                      --p;
                    }
                    best_sc[p] = v; best_id[p] = g * 64 + c + j; best_raw[p] = prob[j];
                  }
                }
              }
            }
            float denom = 0.0f;
            for (int k = 0; k < a.topk; ++k) denom += best_raw[k];
            const float scale = (a.norm_topk_prob && denom > 1e-20f) ? (a.routed_scaling_factor / denom) : a.routed_scaling_factor;
            for (int k = 0; k < a.topk; ++k) {
              const int rk = r * a.topk + k;
              const int eid = best_id[k];
              a.topk_ids_out[rk] = eid;
              a.topk_w_out[rk] = best_raw[k] * scale;
              const int le = eid - a.expert_begin;
              if (le < 0 || le >= a.total_count) continue;
              int slot = -1;
              for (int u = 0; u < n_u; ++u) {
                if (a.bins_out->uniq_eid[u] == eid) { slot = u; break; }
              }
              if (slot < 0 && n_u < Ling33ExpertBins::kMaxUnique) {
                slot = n_u++;
                a.bins_out->uniq_eid[slot] = eid;
                a.bins_out->hit_count[slot] = 0;
              }
              if (slot >= 0 && a.bins_out->hit_count[slot] < Ling33ExpertBins::kMaxHitsPerExp) {
                const int hc = a.bins_out->hit_count[slot]++;
                a.bins_out->hit_rk[slot * Ling33ExpertBins::kMaxHitsPerExp + hc] = rk;
              }
            }
          }
          a.bins_out->n_unique = n_u;
        });
  });
}

sycl::event k_ling33_moe_verify_binned_int4_esimd(
    sycl::queue &q, int rows, int topk, int hidden, int moe_inter,
    int expert_begin, int hot_count, int total_count,
    const bf16 *x_in, const Ling33ExpertBins *bins_dev,
    const int32_t *topk_ids, const float *topk_w,
    const uint32_t *gu_pk_soa16, const uint16_t *gu_sc_soa16,
    const uint32_t *dn_pk_soa16, const uint16_t *dn_sc_soa16,
    const uint32_t *cold_gu_pk_host, const uint16_t *cold_gu_sc_host,
    const uint32_t *cold_dn_pk_host, const uint16_t *cold_dn_sc_host,
    bf16 *act_scratch, float *out_f32_accum, float swiglu_limit, int hadamard_block) {
  if (rows <= 0 || rows > 16 || topk <= 0 || (hidden % 128) != 0 || (moe_inter % 128) != 0 || total_count <= 0) {
    throw std::invalid_argument("k_ling33_moe_verify_binned_int4_esimd: invalid dims");
  }
  if (hadamard_block > 0) kernels::validate_hadamard_block(hadamard_block, moe_inter, "ling33 binned moe_inter");
  const bool use_stuc = ling33_allow_stream_l2(q, true);
  const MoeBinnedInt4GuArgs ga{x_in, bins_dev, gu_pk_soa16, gu_sc_soa16, cold_gu_pk_host, cold_gu_sc_host,
                               act_scratch, topk, hidden, moe_inter, expert_begin, hot_count, total_count, swiglu_limit};
  const MoeInt4DnArgs da{act_scratch, topk_ids, topk_w, dn_pk_soa16, dn_sc_soa16, cold_dn_pk_host, cold_dn_sc_host,
                         out_f32_accum, rows, topk, hidden, moe_inter, expert_begin, hot_count, total_count};

  auto launch = [&](auto st_tag) {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    constexpr int kWg = 16;
    const int max_u = std::min(rows * topk, Ling33ExpertBins::kMaxUnique);
    const size_t gu_work = static_cast<size_t>(max_u) * static_cast<size_t>(moe_inter);
    auto ev_gu = q.submit([&](sycl::handler &h) {
      h.parallel_for<Ling33MoeVerifyBinnedInt4GuK<StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(gu_work), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const int u = static_cast<int>(gid / static_cast<size_t>(ga.moe_inter));
            const int o = static_cast<int>(gid - static_cast<size_t>(u) * static_cast<size_t>(ga.moe_inter));
            if (u >= ga.bins_dev->n_unique) return;
            const int hc = ga.bins_dev->hit_count[u];
            if (hc <= 0) return;
            const int le = ga.bins_dev->uniq_eid[u] - ga.expert_begin;
            if (le < 0 || le >= ga.total_count) return;
            const bool is_cold = (le >= ga.hot_count);
            if (is_cold ? (!ga.cold_gu_pk || !ga.cold_gu_sc) : (!ga.gu_pk || !ga.gu_sc)) return;
            const int idx_e = is_cold ? (le - ga.hot_count) : le;
            const uint32_t *base_pk = is_cold ? ga.cold_gu_pk : ga.gu_pk;
            const uint16_t *base_sc = is_cold ? ga.cold_gu_sc : ga.gu_sc;

            const int n_grp = ga.hidden / 128;
            const int gu_tiles = (2 * ga.moe_inter) / 16;
            const int lane = o & 15;
            const size_t exp_pk_stride = static_cast<size_t>(gu_tiles) * static_cast<size_t>(n_grp) * 256u;
            const size_t exp_sc_stride = static_cast<size_t>(gu_tiles) * static_cast<size_t>(n_grp) * 16u;
            const uint32_t *g_pk = base_pk + static_cast<size_t>(idx_e) * exp_pk_stride + static_cast<size_t>(o / 16) * static_cast<size_t>(n_grp) * 256u;
            const uint32_t *u_pk = base_pk + static_cast<size_t>(idx_e) * exp_pk_stride + static_cast<size_t>((o + ga.moe_inter) / 16) * static_cast<size_t>(n_grp) * 256u;
            const uint16_t *g_sc = base_sc + static_cast<size_t>(idx_e) * exp_sc_stride + static_cast<size_t>(o / 16) * static_cast<size_t>(n_grp) * 16u;
            const uint16_t *u_sc = base_sc + static_cast<size_t>(idx_e) * exp_sc_stride + static_cast<size_t>((o + ga.moe_inter) / 16) * static_cast<size_t>(n_grp) * 16u;

            // Load unique expert weights ONCE across all `hc` rows sharing this expert!
            static_assert(Ling33ExpertBins::kMaxHitsPerExp <= 16, "binned MoE SIMD accumulator width");
            esimd::simd<float, 16> g_acc(0.0f), u_acc(0.0f);
            for (int grp = 0; grp < n_grp; ++grp) {
              const float sg = fp16_bits_to_f32(g_sc[grp * 16 + lane]);
              const float su = fp16_bits_to_f32(u_sc[grp * 16 + lane]);
              esimd::simd<uint32_t, 16> gp = load_maybe_stream<uint32_t, 16, StreamL2>(g_pk + grp * 256 + lane * 16);
              esimd::simd<uint32_t, 16> up = load_maybe_stream<uint32_t, 16, StreamL2>(u_pk + grp * 256 + lane * 16);
              for (int h_i = 0; h_i < hc; ++h_i) {
                const int rk = ga.bins_dev->hit_rk[u * Ling33ExpertBins::kMaxHitsPerExp + h_i];
                const int r = rk / ga.topk;
                const bf16 *xp = ga.x_in + static_cast<size_t>(r) * static_cast<size_t>(ga.hidden);
                esimd::simd<bf16, 128> xb = esimd::block_load<bf16, 128>(xp + grp * 128);
                esimd::simd<float, 16> gs(0.0f), us(0.0f);
                for (int b = 0; b < 8; ++b) {
                  esimd::simd<float, 16> xf = xb.select<16, 8>(b);
                  gs += xf * esimd::simd<float, 16>(esimd::simd<int32_t, 16>((gp >> (4 * b)) & 0xFu) - 8);
                  us += xf * esimd::simd<float, 16>(esimd::simd<int32_t, 16>((up >> (4 * b)) & 0xFu) - 8);
                }
                g_acc[h_i] = static_cast<float>(g_acc[h_i]) + hsum16(gs) * sg;
                u_acc[h_i] = static_cast<float>(u_acc[h_i]) + hsum16(us) * su;
              }
            }
            for (int h_i = 0; h_i < hc; ++h_i) {
              const int rk = ga.bins_dev->hit_rk[u * Ling33ExpertBins::kMaxHitsPerExp + h_i];
              ga.act_scratch[static_cast<size_t>(rk) * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(o)] =
                  static_cast<bf16>(scalar_swiglu_clamped(static_cast<float>(g_acc[h_i]), static_cast<float>(u_acc[h_i]), ga.swiglu_limit));
            }
          });
    });

    if (hadamard_block > 0) {
      ev_gu = kernels::hadamard_transform_bf16(q, act_scratch, act_scratch, rows * topk, moe_inter, hadamard_block, 0, 0, &ev_gu);
    }
    const size_t dn_work = static_cast<size_t>(rows) * static_cast<size_t>(hidden);
    return q.submit([&](sycl::handler &h) {
      h.depends_on(ev_gu);
      h.parallel_for<Ling33MoeVerifyBinnedInt4DnK<StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(dn_work), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const int r = static_cast<int>(gid / static_cast<size_t>(da.hidden));
            const int o = static_cast<int>(gid - static_cast<size_t>(r) * static_cast<size_t>(da.hidden));
            const int n_grp = da.moe_inter / 128;
            const int dn_tiles = da.hidden / 16;
            const int tile = o / 16;
            const int lane = o & 15;
            const size_t exp_pk_stride = static_cast<size_t>(dn_tiles) * static_cast<size_t>(n_grp) * 256u;
            const size_t exp_sc_stride = static_cast<size_t>(dn_tiles) * static_cast<size_t>(n_grp) * 16u;
            float total = 0.0f;
            for (int k = 0; k < da.topk; ++k) {
              const size_t rk = static_cast<size_t>(r) * static_cast<size_t>(da.topk) + static_cast<size_t>(k);
              const int le = da.topk_ids[rk] - da.expert_begin;
              if (le < 0 || le >= da.total_count) continue;
              const bool is_cold = (le >= da.hot_count);
              if (is_cold ? (!da.cold_dn_pk || !da.cold_dn_sc) : (!da.dn_pk || !da.dn_sc)) continue;
              const int idx_e = is_cold ? (le - da.hot_count) : le;
              const uint32_t *base_pk = is_cold ? da.cold_dn_pk : da.dn_pk;
              const uint16_t *base_sc = is_cold ? da.cold_dn_sc : da.dn_sc;
              const bf16 *ap = da.act_scratch + rk * static_cast<size_t>(da.moe_inter);
              const uint32_t *d_pk = base_pk + static_cast<size_t>(idx_e) * exp_pk_stride + static_cast<size_t>(tile) * static_cast<size_t>(n_grp) * 256u;
              const uint16_t *d_sc = base_sc + static_cast<size_t>(idx_e) * exp_sc_stride + static_cast<size_t>(tile) * static_cast<size_t>(n_grp) * 16u;
              float d_acc = 0.0f;
              for (int grp = 0; grp < n_grp; ++grp) {
                esimd::simd<bf16, 128> ab = esimd::block_load<bf16, 128>(ap + grp * 128);
                const float sd = fp16_bits_to_f32(d_sc[grp * 16 + lane]);
                esimd::simd<uint32_t, 16> dp = load_maybe_stream<uint32_t, 16, StreamL2>(d_pk + grp * 256 + lane * 16);
                esimd::simd<float, 16> ds(0.0f);
                for (int b = 0; b < 8; ++b) {
                  esimd::simd<float, 16> af = ab.select<16, 8>(b);
                  ds += af * esimd::simd<float, 16>(esimd::simd<int32_t, 16>((dp >> (4 * b)) & 0xFu) - 8);
                }
                d_acc += hsum16(ds) * sd;
              }
              total += da.topk_w[rk] * d_acc;
            }
            da.out_f32_accum[gid] = total;
          });
    });
  };
  return use_stuc ? launch(std::true_type{}) : launch(std::false_type{});
}

sycl::event k_ling33_kda_spec_tape_esimd(
    sycl::queue &q, int slot, int n_rows, const int32_t *parent_dev,
    int n_heads, int head_dim, int conv_k, bool dt_per_head,
    const bf16 *q_raw, const bf16 *k_raw, const bf16 *v_raw,
    const bf16 *f_raw, const float *b_raw, const bf16 *g_raw,
    const float *q_conv_w, const float *k_conv_w, const float *v_conv_w,
    const float *a_log, const float *dt_bias, const float *o_norm_w,
    const float *q_conv_committed, const float *k_conv_committed, const float *v_conv_committed,
    const float *rec_committed,
    float *q_conv_tape, float *k_conv_tape, float *v_conv_tape,
    float *rec_tape, bf16 *out_bf16,
    float lower_bound, float eps) {
  if (slot < 0 || n_rows <= 0 || n_rows > 16 || n_heads <= 0 || head_dim != 128 || conv_k != 4) {
    throw std::invalid_argument("k_ling33_kda_spec_tape_esimd: expects n_rows in 1..16, head_dim=128, conv_k=4");
  }
  const KdaSpecTapeArgs a{parent_dev, q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                          q_conv_w, k_conv_w, v_conv_w, a_log, dt_bias, o_norm_w,
                          q_conv_committed, k_conv_committed, v_conv_committed, rec_committed,
                          q_conv_tape, k_conv_tape, v_conv_tape, rec_tape, out_bf16,
                          slot, n_rows, n_heads, head_dim, conv_k, dt_per_head ? 1 : 0, lower_bound, eps};
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33KdaSpecTapeK>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_heads)), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int hd = static_cast<int>(it.get_global_id(0));
          const int D = 128;
          const int H_all = a.n_heads * D;
          const size_t cs_commit_base = (static_cast<size_t>(a.slot) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D)) * 4u;
          const float *S_commit = a.rec_committed + (static_cast<size_t>(a.slot) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(D * D);
          const float a_exp = esimd::exp(esimd::simd<float, 1>(a.a_log[hd]))[0];

          for (int r = 0; r < a.n_rows; ++r) {
            int par = a.parent_dev ? a.parent_dev[r] : (r - 1);
            if (par >= r) par = -1;
            const float *qc_in = (par < 0) ? (a.q_conv_committed + cs_commit_base)
                                           : (a.q_conv_tape + (static_cast<size_t>(par) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D)) * 4u);
            const float *kc_in = (par < 0) ? (a.k_conv_committed + cs_commit_base)
                                           : (a.k_conv_tape + (static_cast<size_t>(par) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D)) * 4u);
            const float *vc_in = (par < 0) ? (a.v_conv_committed + cs_commit_base)
                                           : (a.v_conv_tape + (static_cast<size_t>(par) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D)) * 4u);
            const float *S_in = (par < 0) ? S_commit
                                          : (a.rec_tape + (static_cast<size_t>(par) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(D * D));

            float *qc_out = a.q_conv_tape + (static_cast<size_t>(r) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D)) * 4u;
            float *kc_out = a.k_conv_tape + (static_cast<size_t>(r) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D)) * 4u;
            float *vc_out = a.v_conv_tape + (static_cast<size_t>(r) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D)) * 4u;
            float *S_out = a.rec_tape + (static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(D * D);

            const size_t tok_off = static_cast<size_t>(r) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D);
            float q_norm_sq = 0.0f, k_norm_sq = 0.0f;
            esimd::simd<float, 128> qv, kv, vv, alphav;

            for (int c = 0; c < D; c += 16) {
              esimd::simd<float, 16> qr = esimd::block_load<bf16, 16>(a.q_raw + tok_off + c);
              esimd::simd<float, 16> kr = esimd::block_load<bf16, 16>(a.k_raw + tok_off + c);
              esimd::simd<float, 16> vr = esimd::block_load<bf16, 16>(a.v_raw + tok_off + c);
              esimd::simd<float, 16> qa(0.0f), ka(0.0f), va(0.0f);
              for (int j = 0; j < 16; ++j) {
                const size_t co = static_cast<size_t>(c + j) * 4u;
                const size_t woff = static_cast<size_t>(hd * D + c + j) * 4u;
                float q0 = qc_in[co + 1], q1 = qc_in[co + 2], q2 = qc_in[co + 3], q3 = qr[j];
                qc_out[co + 0] = q0; qc_out[co + 1] = q1; qc_out[co + 2] = q2; qc_out[co + 3] = q3;
                qa[j] = q0 * a.q_conv_w[woff + 0] + q1 * a.q_conv_w[woff + 1] + q2 * a.q_conv_w[woff + 2] + q3 * a.q_conv_w[woff + 3];

                float k0 = kc_in[co + 1], k1 = kc_in[co + 2], k2 = kc_in[co + 3], k3 = kr[j];
                kc_out[co + 0] = k0; kc_out[co + 1] = k1; kc_out[co + 2] = k2; kc_out[co + 3] = k3;
                ka[j] = k0 * a.k_conv_w[woff + 0] + k1 * a.k_conv_w[woff + 1] + k2 * a.k_conv_w[woff + 2] + k3 * a.k_conv_w[woff + 3];

                float v0 = vc_in[co + 1], v1 = vc_in[co + 2], v2 = vc_in[co + 3], v3 = vr[j];
                vc_out[co + 0] = v0; vc_out[co + 1] = v1; vc_out[co + 2] = v2; vc_out[co + 3] = v3;
                va[j] = v0 * a.v_conv_w[woff + 0] + v1 * a.v_conv_w[woff + 1] + v2 * a.v_conv_w[woff + 2] + v3 * a.v_conv_w[woff + 3];
              }
              qa = vec16_silu(qa); ka = vec16_silu(ka); va = vec16_silu(va);
              q_norm_sq += hsum16(qa * qa); k_norm_sq += hsum16(ka * ka);
              qv.select<16, 1>(c) = qa; kv.select<16, 1>(c) = ka; vv.select<16, 1>(c) = va;

              esimd::simd<float, 16> fv = esimd::block_load<bf16, 16>(a.f_raw + tok_off + c);
              esimd::simd<float, 16> dt = a.dt_per_head ? esimd::simd<float, 16>(a.dt_bias[hd])
                                                        : esimd::block_load<float, 16>(a.dt_bias + hd * D + c);
              alphav.select<16, 1>(c) = esimd::exp(a.lower_bound * vec16_sigmoid(a_exp * (fv + dt)));
            }

            const float q_scale = (1.0f / esimd::sqrt(esimd::simd<float, 1>(q_norm_sq + a.eps))[0]) * 0.0883883476f;
            const float k_scale = 1.0f / esimd::sqrt(esimd::simd<float, 1>(k_norm_sq + a.eps))[0];
            const float beta = scalar_sigmoid(a.b_raw[static_cast<size_t>(r) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)]);
            for (int c = 0; c < D; c += 16) {
              qv.select<16, 1>(c) = qv.select<16, 1>(c) * q_scale;
              kv.select<16, 1>(c) = kv.select<16, 1>(c) * k_scale;
            }

            esimd::simd<float, 128> ov(0.0f);
            for (int j0 = 0; j0 < D; j0 += 16) {
              esimd::simd<float, 16> v_pred(0.0f);
              for (int i = 0; i < D; ++i) {
                const float ai = static_cast<float>(alphav[i]);
                const float ki = static_cast<float>(kv[i]);
                esimd::simd<float, 16> sv = esimd::block_load<float, 16>(S_in + static_cast<size_t>(i) * 128u + static_cast<size_t>(j0)) * ai;
                esimd::block_store<float, 16>(S_out + static_cast<size_t>(i) * 128u + static_cast<size_t>(j0), sv);
                v_pred += sv * ki;
              }
              esimd::simd<float, 16> delta = beta * (vv.select<16, 1>(j0) - v_pred);
              esimd::simd<float, 16> o_acc(0.0f);
              for (int i = 0; i < D; ++i) {
                const float ki = static_cast<float>(kv[i]);
                const float qi = static_cast<float>(qv[i]);
                float *sr = S_out + static_cast<size_t>(i) * 128u + static_cast<size_t>(j0);
                esimd::simd<float, 16> sv = esimd::block_load<float, 16>(sr) + delta * ki;
                esimd::block_store<float, 16>(sr, sv);
                o_acc += sv * qi;
              }
              ov.select<16, 1>(j0) = o_acc;
            }

            float o_ss = 0.0f;
            for (int c = 0; c < D; c += 16) {
              esimd::simd<float, 16> x = ov.select<16, 1>(c);
              o_ss += hsum16(x * x);
            }
            const float o_inv = 1.0f / esimd::sqrt(esimd::simd<float, 1>(o_ss / 128.0f + a.eps))[0];
            for (int c = 0; c < D; c += 16) {
              esimd::simd<float, 16> x = ov.select<16, 1>(c) * o_inv;
              esimd::simd<float, 16> nw = esimd::block_load<float, 16>(a.o_norm_w + c);
              esimd::simd<float, 16> gv = esimd::block_load<bf16, 16>(a.g_raw + tok_off + c);
              esimd::block_store<bf16, 16>(a.out_bf16 + tok_off + c, esimd::simd<bf16, 16>((x * nw) * vec16_sigmoid(gv)));
            }
          }
        });
  });
}

sycl::event k_ling33_kda_commit_states_esimd(
    sycl::queue &q, int slot, int win_row, int n_heads, int head_dim,
    const float *q_conv_tape, const float *k_conv_tape, const float *v_conv_tape,
    const float *rec_tape,
    float *q_conv_committed, float *k_conv_committed, float *v_conv_committed,
    float *rec_committed) {
  if (slot < 0 || win_row < 0 || win_row >= 16 || n_heads <= 0 || head_dim != 128) {
    throw std::invalid_argument("k_ling33_kda_commit_states_esimd: invalid args");
  }
  const KdaCommitArgs a{q_conv_tape, k_conv_tape, v_conv_tape, rec_tape,
                        q_conv_committed, k_conv_committed, v_conv_committed, rec_committed,
                        slot, win_row, n_heads, head_dim};
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33KdaCommitStatesK>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_heads)), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int hd = static_cast<int>(it.get_global_id(0));
          const int D = 128;
          const int H_all = a.n_heads * D;
          const size_t src_cs = (static_cast<size_t>(a.win_row) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D)) * 4u;
          const size_t dst_cs = (static_cast<size_t>(a.slot) * static_cast<size_t>(H_all) + static_cast<size_t>(hd * D)) * 4u;
          for (int c = 0; c < D * 4; c += 32) {
            esimd::block_store<float, 32>(a.q_conv_committed + dst_cs + c, esimd::block_load<float, 32>(a.q_conv_tape + src_cs + c));
            esimd::block_store<float, 32>(a.k_conv_committed + dst_cs + c, esimd::block_load<float, 32>(a.k_conv_tape + src_cs + c));
            esimd::block_store<float, 32>(a.v_conv_committed + dst_cs + c, esimd::block_load<float, 32>(a.v_conv_tape + src_cs + c));
          }
          const size_t src_rec = (static_cast<size_t>(a.win_row) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(D * D);
          const size_t dst_rec = (static_cast<size_t>(a.slot) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(hd)) * static_cast<size_t>(D * D);
          for (int k = 0; k < D * D; k += 32) {
            esimd::block_store<float, 32>(a.rec_committed + dst_rec + k, esimd::block_load<float, 32>(a.rec_tape + src_rec + k));
          }
        });
  });
}

sycl::event k_ling33_wire_i8_pack_esimd(
    sycl::queue &q, int rows, int hidden,
    const float *src_f32, int8_t *dst_q8, uint16_t *dst_sc_f16) {
  if (rows <= 0 || hidden <= 0 || (hidden % 32) != 0) {
    throw std::invalid_argument("k_ling33_wire_i8_pack_esimd: invalid shape");
  }
  const WireI8PackArgs a{src_f32, dst_q8, dst_sc_f16, rows, hidden};
  const size_t n_grp = static_cast<size_t>(rows) * static_cast<size_t>(hidden / 32);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33WireI8PackK>(
        sycl::nd_range<1>(sycl::range<1>(n_grp), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t g = it.get_global_id(0);
          esimd::simd<float, 32> v = esimd::block_load<float, 32>(a.src_f32 + g * 32u);
          const float amax = esimd::hmax<float>(esimd::abs(v));
          const float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
          const float inv = 1.0f / sc;
          esimd::simd<float, 32> qf = esimd::min<float>(esimd::max<float>(v * inv, -127.0f), 127.0f);
          esimd::simd<int32_t, 32> qi = esimd::rnde<int32_t>(qf);
          esimd::block_store<int8_t, 32>(a.dst_q8 + g * 32u, esimd::simd<int8_t, 32>(qi));
          a.dst_sc_f16[g] = f32_to_fp16_bits(sc);
        });
  });
}

sycl::event k_ling33_wire_i8_reduce_add_esimd(
    sycl::queue &q, int rows, int hidden, int n_ranks,
    const int8_t *const *peer_q8_ptrs_dev,
    const uint16_t *const *peer_sc_ptrs_dev,
    bf16 *hidden_inout) {
  if (rows <= 0 || hidden <= 0 || (hidden % 32) != 0 || n_ranks <= 0 || n_ranks > 12) {
    throw std::invalid_argument("k_ling33_wire_i8_reduce_add_esimd: invalid shape");
  }
  const WireI8ReduceArgs a{peer_q8_ptrs_dev, peer_sc_ptrs_dev, hidden_inout, rows, hidden, n_ranks};
  const size_t n_grp = static_cast<size_t>(rows) * static_cast<size_t>(hidden / 32);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Ling33WireI8ReduceAddK>(
        sycl::nd_range<1>(sycl::range<1>(n_grp), sycl::range<1>(1)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t g = it.get_global_id(0);
          esimd::simd<float, 32> acc = esimd::block_load<bf16, 32>(a.hidden_inout + g * 32u);
          for (int rk = 0; rk < a.n_ranks; ++rk) {
            const float sc = fp16_bits_to_f32(a.peer_sc_ptrs[rk][g]);
            esimd::simd<int8_t, 32> qv = esimd::block_load<int8_t, 32>(a.peer_q8_ptrs[rk] + g * 32u);
            acc += esimd::simd<float, 32>(qv) * sc;
          }
          esimd::block_store<bf16, 32>(a.hidden_inout + g * 32u, esimd::simd<bf16, 32>(acc));
        });
  });
}

// ---------------------------------------------------------------------------
// Direct SOA-16 BCS-streamed cold-expert slab MoE kernels (PORTING-COOKBOOK §B.7 #4)
// ---------------------------------------------------------------------------

struct MoeSlabInt4GuArgs {
  const bf16 *x_in;
  const int32_t *rk_slab_slot;
  const uint32_t *slab_gu_pk;
  const uint16_t *slab_gu_sc;
  bf16 *act_scratch;
  int rows;
  int topk;
  int hidden;
  int moe_inter;
  float swiglu_limit;
};
static_assert(sizeof(MoeSlabInt4GuArgs) <= 128, "compact ESIMD payload");

struct MoeSlabInt4DnArgs {
  const bf16 *act_scratch;
  const int32_t *rk_slab_slot;
  const float *topk_w;
  const uint32_t *slab_dn_pk;
  const uint16_t *slab_dn_sc;
  float *out_f32_accum;
  int rows;
  int topk;
  int hidden;
  int moe_inter;
};
static_assert(sizeof(MoeSlabInt4DnArgs) <= 128, "compact ESIMD payload");

struct MoeSlabIqGuArgs {
  const bf16 *x_in;
  const int32_t *rk_slab_slot;
  const uint16_t *slab_gu_iq;
  const uint64_t *grid_bf16;
  const uint8_t *ksigns_128;
  bf16 *act_scratch;
  int rows;
  int topk;
  int hidden;
  int moe_inter;
  int block_bytes;
  float swiglu_limit;
};
static_assert(sizeof(MoeSlabIqGuArgs) <= 128, "compact ESIMD payload");

struct MoeSlabIqDnArgs {
  const bf16 *act_scratch;
  const int32_t *rk_slab_slot;
  const float *topk_w;
  const uint16_t *slab_dn_iq;
  const uint64_t *grid_bf16;
  const uint8_t *ksigns_128;
  float *out_f32_accum;
  int rows;
  int topk;
  int hidden;
  int moe_inter;
  int block_bytes;
};
static_assert(sizeof(MoeSlabIqDnArgs) <= 128, "compact ESIMD payload");

template <bool StreamL2> struct Ling33MoeSlabInt4GuK;
template <bool StreamL2> struct Ling33MoeSlabInt4DnK;
template <int IqKind, bool StreamL2> struct Ling33MoeSlabIqGuK;
template <int IqKind, bool StreamL2> struct Ling33MoeSlabIqDnK;

sycl::event k_ling33_moe_slab_int4_esimd(
    sycl::queue &q, int rows, int topk, int hidden, int moe_inter,
    const bf16 *x_in, const int32_t *rk_slab_slot, const float *topk_w,
    const uint32_t *slab_gu_pk, const uint16_t *slab_gu_sc,
    const uint32_t *slab_dn_pk, const uint16_t *slab_dn_sc,
    bf16 *act_scratch, float *out_f32_accum, float swiglu_limit, int hadamard_block) {
  if (rows <= 0 || topk <= 0 || (hidden % 128) != 0 || (moe_inter % 128) != 0) {
    throw std::invalid_argument("k_ling33_moe_slab_int4_esimd: invalid dims");
  }
  if (hadamard_block > 0) kernels::validate_hadamard_block(hadamard_block, moe_inter, "ling33 slab int4 moe_inter");
  const bool use_stuc = ling33_allow_stream_l2(q, true);
  const MoeSlabInt4GuArgs ga{x_in, rk_slab_slot, slab_gu_pk, slab_gu_sc, act_scratch,
                             rows, topk, hidden, moe_inter, swiglu_limit};
  const MoeSlabInt4DnArgs da{act_scratch, rk_slab_slot, topk_w, slab_dn_pk, slab_dn_sc, out_f32_accum,
                             rows, topk, hidden, moe_inter};
  const size_t kWg = 16;

  auto launch = [&](auto st_tag) -> sycl::event {
    constexpr bool StreamL2 = decltype(st_tag)::value;
    const size_t gu_work = static_cast<size_t>(rows) * static_cast<size_t>(topk) * static_cast<size_t>(moe_inter);
    sycl::event ev_gu = q.submit([&](sycl::handler &h) {
      h.parallel_for<Ling33MoeSlabInt4GuK<StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(gu_work), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const size_t pair = gid / static_cast<size_t>(ga.moe_inter);
            const int o = static_cast<int>(gid - pair * static_cast<size_t>(ga.moe_inter));
            const int r = static_cast<int>(pair / static_cast<size_t>(ga.topk));
            const int k = static_cast<int>(pair - static_cast<size_t>(r) * static_cast<size_t>(ga.topk));
            const size_t rk = static_cast<size_t>(r) * static_cast<size_t>(ga.topk) + static_cast<size_t>(k);
            const int idx_e = ga.rk_slab_slot[rk];
            if (idx_e < 0) return;

            const int n_grp = ga.hidden / 128;
            const int gu_tiles = (2 * ga.moe_inter) / 16;
            const int g_tile = o / 16;
            const int u_tile = (o + ga.moe_inter) / 16;
            const int lane = o & 15;
            const size_t exp_pk_stride = static_cast<size_t>(gu_tiles) * static_cast<size_t>(n_grp) * 256u;
            const size_t exp_sc_stride = static_cast<size_t>(gu_tiles) * static_cast<size_t>(n_grp) * 16u;
            const uint32_t *g_pk = ga.slab_gu_pk + static_cast<size_t>(idx_e) * exp_pk_stride + static_cast<size_t>(g_tile) * static_cast<size_t>(n_grp) * 256u;
            const uint16_t *g_sc = ga.slab_gu_sc + static_cast<size_t>(idx_e) * exp_sc_stride + static_cast<size_t>(g_tile) * static_cast<size_t>(n_grp) * 16u;
            const uint32_t *u_pk = ga.slab_gu_pk + static_cast<size_t>(idx_e) * exp_pk_stride + static_cast<size_t>(u_tile) * static_cast<size_t>(n_grp) * 256u;
            const uint16_t *u_sc = ga.slab_gu_sc + static_cast<size_t>(idx_e) * exp_sc_stride + static_cast<size_t>(u_tile) * static_cast<size_t>(n_grp) * 16u;
            const bf16 *xp = ga.x_in + static_cast<size_t>(r) * static_cast<size_t>(ga.hidden);

            float g_acc = 0.0f, u_acc = 0.0f;
            for (int grp = 0; grp < n_grp; ++grp) {
              esimd::simd<bf16, 128> xb = esimd::block_load<bf16, 128>(xp + grp * 128);
              const float sg = fp16_bits_to_f32(g_sc[grp * 16 + lane]);
              const float su = fp16_bits_to_f32(u_sc[grp * 16 + lane]);
              esimd::simd<uint32_t, 16> gp = load_maybe_stream<uint32_t, 16, StreamL2>(g_pk + grp * 256 + lane * 16);
              esimd::simd<uint32_t, 16> up = load_maybe_stream<uint32_t, 16, StreamL2>(u_pk + grp * 256 + lane * 16);
              esimd::simd<float, 16> gs(0.0f), us(0.0f);
              for (int b = 0; b < 8; ++b) {
                esimd::simd<float, 16> xf = xb.select<16, 8>(b);
                esimd::simd<int32_t, 16> gi = esimd::simd<int32_t, 16>((gp >> (4 * b)) & 0xFu) - 8;
                esimd::simd<int32_t, 16> ui = esimd::simd<int32_t, 16>((up >> (4 * b)) & 0xFu) - 8;
                gs += xf * esimd::simd<float, 16>(gi);
                us += xf * esimd::simd<float, 16>(ui);
              }
              g_acc += hsum16(gs) * sg;
              u_acc += hsum16(us) * su;
            }
            ga.act_scratch[rk * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(o)] =
                static_cast<bf16>(scalar_swiglu_clamped(g_acc, u_acc, ga.swiglu_limit));
          });
    });

    if (hadamard_block > 0) {
      ev_gu = kernels::hadamard_transform_bf16(q, act_scratch, act_scratch, rows * topk, moe_inter, hadamard_block, 0, 0, &ev_gu);
    }
    const size_t dn_work = static_cast<size_t>(rows) * static_cast<size_t>(hidden);
    return q.submit([&](sycl::handler &h) {
      h.depends_on(ev_gu);
      h.parallel_for<Ling33MoeSlabInt4DnK<StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(dn_work), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const int r = static_cast<int>(gid / static_cast<size_t>(da.hidden));
            const int o = static_cast<int>(gid - static_cast<size_t>(r) * static_cast<size_t>(da.hidden));
            const int n_grp = da.moe_inter / 128;
            const int dn_tiles = da.hidden / 16;
            const int tile = o / 16;
            const int lane = o & 15;
            const size_t exp_pk_stride = static_cast<size_t>(dn_tiles) * static_cast<size_t>(n_grp) * 256u;
            const size_t exp_sc_stride = static_cast<size_t>(dn_tiles) * static_cast<size_t>(n_grp) * 16u;
            float total = 0.0f;
            bool touched = false;
            for (int k = 0; k < da.topk; ++k) {
              const size_t rk = static_cast<size_t>(r) * static_cast<size_t>(da.topk) + static_cast<size_t>(k);
              const int idx_e = da.rk_slab_slot[rk];
              if (idx_e < 0) continue;
              touched = true;
              const float rw = da.topk_w[rk];
              const bf16 *ap = da.act_scratch + rk * static_cast<size_t>(da.moe_inter);
              const uint32_t *d_pk = da.slab_dn_pk + static_cast<size_t>(idx_e) * exp_pk_stride + static_cast<size_t>(tile) * static_cast<size_t>(n_grp) * 256u;
              const uint16_t *d_sc = da.slab_dn_sc + static_cast<size_t>(idx_e) * exp_sc_stride + static_cast<size_t>(tile) * static_cast<size_t>(n_grp) * 16u;
              float d_acc = 0.0f;
              for (int grp = 0; grp < n_grp; ++grp) {
                esimd::simd<bf16, 128> ab = esimd::block_load<bf16, 128>(ap + grp * 128);
                const float sd = fp16_bits_to_f32(d_sc[grp * 16 + lane]);
                esimd::simd<uint32_t, 16> dp = load_maybe_stream<uint32_t, 16, StreamL2>(d_pk + grp * 256 + lane * 16);
                esimd::simd<float, 16> ds(0.0f);
                for (int b = 0; b < 8; ++b) {
                  esimd::simd<float, 16> af = ab.select<16, 8>(b);
                  esimd::simd<int32_t, 16> di = esimd::simd<int32_t, 16>((dp >> (4 * b)) & 0xFu) - 8;
                  ds += af * esimd::simd<float, 16>(di);
                }
                d_acc += hsum16(ds) * sd;
              }
              total += rw * d_acc;
            }
            if (touched) da.out_f32_accum[gid] += total;
          });
    });
  };
  return use_stuc ? launch(std::true_type{}) : launch(std::false_type{});
}

sycl::event k_ling33_moe_slab_iq_esimd(
    sycl::queue &q, Ling33ExpertFmt fmt, int rows, int topk, int hidden, int moe_inter,
    const bf16 *x_in, const int32_t *rk_slab_slot, const float *topk_w,
    const uint16_t *slab_gu_iq, const uint16_t *slab_dn_iq,
    const Ling33IqTablesDev &tables,
    bf16 *act_scratch, float *out_f32_accum, float swiglu_limit, int hadamard_block) {
  if (!ling33_fmt_is_iq(fmt) || rows <= 0 || topk <= 0 || (hidden % 256) != 0 || (moe_inter % 256) != 0) {
    throw std::invalid_argument("k_ling33_moe_slab_iq_esimd: invalid IQ format or dims");
  }
  if (hadamard_block > 0) kernels::validate_hadamard_block(hadamard_block, moe_inter, "ling33 slab iq moe_inter");
  const int bb = ling33_iq_block_bytes(fmt);
  const uint64_t *grid = nullptr;
  int kind = 0;
  switch (fmt) {
    case Ling33ExpertFmt::iq3_s:   kind = 0; grid = tables.iq3s_bf16; break;
    case Ling33ExpertFmt::iq2_s:   kind = 1; grid = tables.iq2s_bf16; break;
    case Ling33ExpertFmt::iq2_xs:  kind = 2; grid = tables.iq2xs_bf16; break;
    case Ling33ExpertFmt::iq2_xxs: kind = 3; grid = tables.iq2xxs_bf16; break;
    default: throw std::invalid_argument("k_ling33_moe_slab_iq_esimd: non-IQ format");
  }

  const bool use_stuc = ling33_allow_stream_l2(q, true);
  const MoeSlabIqGuArgs ga{x_in, rk_slab_slot, slab_gu_iq, grid, tables.ksigns_128, act_scratch,
                           rows, topk, hidden, moe_inter, bb, swiglu_limit};
  const MoeSlabIqDnArgs da{act_scratch, rk_slab_slot, topk_w, slab_dn_iq, grid, tables.ksigns_128, out_f32_accum,
                           rows, topk, hidden, moe_inter, bb};
  const size_t kWg = 16;

  auto dispatch_kind = [&](auto kind_tag, auto st_tag) -> sycl::event {
    constexpr int IqKind = decltype(kind_tag)::value;
    constexpr bool StreamL2 = decltype(st_tag)::value;
    const size_t gu_work = static_cast<size_t>(rows) * static_cast<size_t>(topk) * static_cast<size_t>(moe_inter);
    sycl::event ev_gu = q.submit([&](sycl::handler &h) {
      h.parallel_for<Ling33MoeSlabIqGuK<IqKind, StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(gu_work), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const size_t pair = gid / static_cast<size_t>(ga.moe_inter);
            const int o = static_cast<int>(gid - pair * static_cast<size_t>(ga.moe_inter));
            const int r = static_cast<int>(pair / static_cast<size_t>(ga.topk));
            const int k = static_cast<int>(pair - static_cast<size_t>(r) * static_cast<size_t>(ga.topk));
            const size_t rk = static_cast<size_t>(r) * static_cast<size_t>(ga.topk) + static_cast<size_t>(k);
            const int idx_e = ga.rk_slab_slot[rk];
            if (idx_e < 0) return;

            const int n_blk = ga.hidden / 256;
            const int u16_per_blk = ga.block_bytes / 2;
            const size_t blk_stride = static_cast<size_t>(u16_per_blk) * 16u;
            const size_t tile_stride = static_cast<size_t>(n_blk) * blk_stride;
            const size_t exp_stride = static_cast<size_t>((2 * ga.moe_inter) / 16) * tile_stride;
            const int lane = o & 15;
            const uint16_t *g_tile = ga.slab_gu_iq + static_cast<size_t>(idx_e) * exp_stride + static_cast<size_t>(o / 16) * tile_stride;
            const uint16_t *u_tile = ga.slab_gu_iq + static_cast<size_t>(idx_e) * exp_stride + static_cast<size_t>((o + ga.moe_inter) / 16) * tile_stride;
            const bf16 *xp = ga.x_in + static_cast<size_t>(r) * static_cast<size_t>(ga.hidden);

            float g_acc = 0.0f, u_acc = 0.0f;
            for (int b = 0; b < n_blk; ++b) {
              const bf16 *xb = xp + b * 256;
              g_acc += iq_block_dot_1lane<IqKind, StreamL2>(g_tile + static_cast<size_t>(b) * blk_stride, lane, xb, ga.grid_bf16, ga.ksigns_128);
              u_acc += iq_block_dot_1lane<IqKind, StreamL2>(u_tile + static_cast<size_t>(b) * blk_stride, lane, xb, ga.grid_bf16, ga.ksigns_128);
            }
            ga.act_scratch[rk * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(o)] =
                static_cast<bf16>(scalar_swiglu_clamped(g_acc, u_acc, ga.swiglu_limit));
          });
    });

    if (hadamard_block > 0) {
      ev_gu = kernels::hadamard_transform_bf16(q, act_scratch, act_scratch, rows * topk, moe_inter, hadamard_block, 0, 0, &ev_gu);
    }
    const size_t dn_work = static_cast<size_t>(rows) * static_cast<size_t>(hidden);
    return q.submit([&](sycl::handler &h) {
      h.depends_on(ev_gu);
      h.parallel_for<Ling33MoeSlabIqDnK<IqKind, StreamL2>>(
          sycl::nd_range<1>(sycl::range<1>(dn_work), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const int r = static_cast<int>(gid / static_cast<size_t>(da.hidden));
            const int o = static_cast<int>(gid - static_cast<size_t>(r) * static_cast<size_t>(da.hidden));
            const int n_blk = da.moe_inter / 256;
            const int u16_per_blk = da.block_bytes / 2;
            const size_t blk_stride = static_cast<size_t>(u16_per_blk) * 16u;
            const size_t tile_stride = static_cast<size_t>(n_blk) * blk_stride;
            const size_t exp_stride = static_cast<size_t>(da.hidden / 16) * tile_stride;
            const int lane = o & 15;

            float total = 0.0f;
            bool touched = false;
            for (int k = 0; k < da.topk; ++k) {
              const size_t rk = static_cast<size_t>(r) * static_cast<size_t>(da.topk) + static_cast<size_t>(k);
              const int idx_e = da.rk_slab_slot[rk];
              if (idx_e < 0) continue;
              touched = true;
              const uint16_t *d_tile = da.slab_dn_iq + static_cast<size_t>(idx_e) * exp_stride + static_cast<size_t>(o / 16) * tile_stride;
              const bf16 *ap = da.act_scratch + rk * static_cast<size_t>(da.moe_inter);
              float d_acc = 0.0f;
              for (int b = 0; b < n_blk; ++b) {
                d_acc += iq_block_dot_1lane<IqKind, StreamL2>(d_tile + static_cast<size_t>(b) * blk_stride, lane, ap + b * 256, da.grid_bf16, da.ksigns_128);
              }
              total += da.topk_w[rk] * d_acc;
            }
            if (touched) da.out_f32_accum[gid] += total;
          });
    });
  };

  auto dispatch_st = [&](auto kind_tag) {
    return use_stuc ? dispatch_kind(kind_tag, std::true_type{}) : dispatch_kind(kind_tag, std::false_type{});
  };
  if (kind == 0) return dispatch_st(std::integral_constant<int, 0>{});
  if (kind == 1) return dispatch_st(std::integral_constant<int, 1>{});
  if (kind == 2) return dispatch_st(std::integral_constant<int, 2>{});
  return dispatch_st(std::integral_constant<int, 3>{});
}

}  // namespace xenithium::arch::ling33
