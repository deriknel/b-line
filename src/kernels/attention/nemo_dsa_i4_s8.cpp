// B-Line, built on Niluthon's Xenithium (Apache-2.0).
// 128-GRF Zero-Spill kTile=32 Full-s8x8 (BOTH Q@K^T AND P@V!) Direct-Register INT4 DSA Prefill Attention.
// - Q@K^T: 4x s8x8 DPAS per 32 keys (156 TFLOP/s, zero per-element K float dequant!).
// - Softmax: 1 barrier per 32 keys (2x fewer barriers & 2x fewer O *= alpha rescales vs kTile=16!).
// - P@V:   4x s8x8 DPAS per 32 keys (156 TFLOP/s, 2x faster than bf16 DPAS; zero per-element V float dequant!).
#include "xenithium/kernels/attention/nemo_dsa_xmx.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <algorithm>
#include <limits>

#include "attention/topk_wg.hpp"

namespace xenithium::kernels::nemo_dsa {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr int kDsaDim = 256;
constexpr int kDsaTop = 2048;
constexpr int kDsaPartial = kDsaDim + 2;
constexpr float kScaleLog2e = (1.0f / 16.0f) * 1.4426950408889634f;

class NemoAttendI4S8T32K;
class NemoAttendI4S8RedK;
class NemoAttendI4DecBf16K;
class NemoAttendI4DecRedK;
class NemoAttendI4DecS8K;
class NemoAttendI4DecS8RedK;
class NemoIdxFp8Dec128K;

template <class T, int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> sld(uint32_t off) {
  constexpr int P = 256 / static_cast<int>(sizeof(T));
  if constexpr (N <= P) {
    return esimd::slm_block_load<T, N>(off);
  } else {
    esimd::simd<T, N> v;
#pragma unroll
    for (int k = 0; k < N / P; ++k)
      v.template select<P, 1>(k * P) = esimd::slm_block_load<T, P>(off + static_cast<uint32_t>(k * 256));
    return v;
  }
}

template <class T, int N>
SYCL_ESIMD_FUNCTION inline void sst(uint32_t off, esimd::simd<T, N> v) {
  constexpr int P = 256 / static_cast<int>(sizeof(T));
  if constexpr (N <= P) {
    esimd::slm_block_store<T, N>(off, v);
  } else {
#pragma unroll
    for (int k = 0; k < N / P; ++k)
      esimd::slm_block_store<T, P>(off + static_cast<uint32_t>(k * 256), v.template select<P, 1>(k * P));
  }
}

SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 16> unpack_i4_16_bf16(esimd::simd<uint8_t, 8> raw) {
  const esimd::simd<int8_t, 8> lo = esimd::simd<int8_t, 8>((raw & uint8_t(15)) ^ uint8_t(8)) - int8_t(8);
  const esimd::simd<int8_t, 8> hi = esimd::simd<int8_t, 8>(((raw >> 4) & uint8_t(15)) ^ uint8_t(8)) - int8_t(8);
  esimd::simd<bf16, 16> out;
  out.template select<8, 2>(0) = esimd::simd<bf16, 8>(lo);
  out.template select<8, 2>(1) = esimd::simd<bf16, 8>(hi);
  return out;
}

SYCL_ESIMD_FUNCTION inline esimd::simd<int8_t, 64> unpack_i4_64_i8(esimd::simd<uint8_t, 32> raw) {
  const esimd::simd<int8_t, 32> lo = esimd::simd<int8_t, 32>((raw & uint8_t(15)) ^ uint8_t(8)) - int8_t(8);
  const esimd::simd<int8_t, 32> hi = esimd::simd<int8_t, 32>(((raw >> 4) & uint8_t(15)) ^ uint8_t(8)) - int8_t(8);
  esimd::simd<int8_t, 64> out;
  out.template select<32, 2>(0) = lo;
  out.template select<32, 2>(1) = hi;
  return out;
}

}  // namespace

void attend_i4_s8_128(sycl::queue &q, const float *query, KvView kv, const int32_t *selected, int pos_imm,
                      int lh, int rows, int nsplit, float *partials, bf16 *result_bf16) {
  constexpr int kNW = 4;
  constexpr int kDPT = kDsaDim / kNW;  // 64 dims per thread
  constexpr int kDB = kDPT / 16;       // 4 output blocks of 16 dims
  const int h_groups = (lh + 7) / 8;
  const uint8_t *k_base = static_cast<const uint8_t *>(kv.keys);
  const uint8_t *v_base = static_cast<const uint8_t *>(kv.values);
  const bf16 *ks_base = static_cast<const bf16 *>(kv.ks);
  const bf16 *vs_base = static_cast<const bf16 *>(kv.vs);
  const size_t base_off = kv.base_off;
  const size_t n_wg = static_cast<size_t>(rows) * static_cast<size_t>(h_groups) * static_cast<size_t>(nsplit);

  q.parallel_for<NemoAttendI4S8T32K>(
      sycl::nd_range<1>(n_wg * kNW, kNW), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        // Double-buffered 2 x (4 w x 256 float) = 8192 B SLM for 32-key score partials -> 1 barrier per 32 keys!
        esimd::slm_init<8192>();

        const int wg = static_cast<int>(it.get_group(0));
        const int w = static_cast<int>(it.get_local_id(0));
        const int sp = wg % nsplit;
        const int rhg = wg / nsplit;
        const int hg = rhg % h_groups;
        const int row = rhg / h_groups;
        const int h0 = hg * 8;
        const int h_cnt = (lh - h0 < 8) ? (lh - h0) : 8;
        const int d0 = w * kDPT;
        const size_t w_byte = static_cast<size_t>(w) * 32u;

        const int count = selected ? kDsaTop : (pos_imm + row + 1);
        const int tiles_total = (count + 31) / 32;
        const int tile_beg = (sp * tiles_total) / nsplit;
        const int tile_end = ((sp + 1) * tiles_total) / nsplit;

        // Quantize Q[8 heads][64 dims] -> Qs_i8[2 db][8 h][32 d] (8 GRFs) + q_sc[8]
        esimd::simd<int8_t, 512> Qs_i8(0);
        esimd::simd<float, 8> q_sc(0.f);
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
          if (hh < h_cnt) {
            const float *qp = query + (static_cast<size_t>(row) * lh + h0 + hh) * kDsaDim + d0;
            const esimd::simd<float, 64> qf = esimd::block_load<float, 64>(qp);
            const float amax = esimd::hmax<float>(esimd::abs(qf));
            if (amax > 0.f) {
              const float sc = amax * (1.f / 127.f);
              const float inv = esimd::div_ieee(127.f, amax);
              q_sc[hh] = sc;
              esimd::simd<float, 64> qt = esimd::rnde<float, 64>(qf * inv);
              qt = esimd::max(esimd::min(qt, 127.f), -127.f);
              esimd::simd<int8_t, 64> q8(qt);
              Qs_i8.template select<32, 1>(0 * 256 + hh * 32) = q8.template select<32, 1>(0);
              Qs_i8.template select<32, 1>(1 * 256 + hh * 32) = q8.template select<32, 1>(32);
            }
          }
        }

        esimd::simd<float, kDB * 128> O(0.f);  // 32 GRFs
        esimd::simd<float, 8> m_state(-std::numeric_limits<float>::infinity());
        esimd::simd<float, 8> l_state(0.f);
        const esimd::simd<int32_t, 32> lane_i(0, 1);
        const int32_t *sel_row = selected ? (selected + static_cast<size_t>(row) * (kDsaTop + 1)) : nullptr;

        for (int tl = tile_beg; tl < tile_end; ++tl) {
          const int t0 = tl * 32;
          const int n_valid = (count - t0 < 32) ? (count - t0) : 32;

          esimd::simd<int32_t, 32> idx;
          if (sel_row) {
            if (n_valid == 32) {
              idx = esimd::block_load<int32_t, 32>(sel_row + t0);
            } else {
              idx = 0;
              for (int k = 0; k < n_valid; ++k)
                idx[k] = sel_row[t0 + k];
            }
          } else {
            idx = lane_i + t0;
          }

          // 1. Q @ K^T for 32 keys (2 halves of 16 keys -> 4 s8x8 DPAS total, 16 GRFs reused across halves!)
          const uint32_t s_base = static_cast<uint32_t>((tl & 1) * 4096);
          esimd::simd<float, 256> sp_all(0.f);  // [8 h][32 k]
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int h_off = half * 16;
            const int nv_h = (n_valid - h_off > 16) ? 16 : ((n_valid > h_off) ? (n_valid - h_off) : 0);
            esimd::simd<uint32_t, 256> k_vnni_u32(0u);
            esimd::simd<float, 16> sc_k(0.f);
            if (nv_h == 16) {
#pragma unroll
              for (int g4 = 0; g4 < 4; ++g4) {
                const int tk0 = g4 * 4;
                const size_t tp0 = base_off + static_cast<size_t>(idx[h_off + tk0 + 0]);
                const size_t tp1 = base_off + static_cast<size_t>(idx[h_off + tk0 + 1]);
                const size_t tp2 = base_off + static_cast<size_t>(idx[h_off + tk0 + 2]);
                const size_t tp3 = base_off + static_cast<size_t>(idx[h_off + tk0 + 3]);
                const auto r0 = esimd::block_load<uint8_t, 32>(k_base + tp0 * 128u + w_byte);
                const auto r1 = esimd::block_load<uint8_t, 32>(k_base + tp1 * 128u + w_byte);
                const auto r2 = esimd::block_load<uint8_t, 32>(k_base + tp2 * 128u + w_byte);
                const auto r3 = esimd::block_load<uint8_t, 32>(k_base + tp3 * 128u + w_byte);
                sc_k[tk0 + 0] = static_cast<float>(ks_base[tp0 * 4u + static_cast<size_t>(w)]);
                sc_k[tk0 + 1] = static_cast<float>(ks_base[tp1 * 4u + static_cast<size_t>(w)]);
                sc_k[tk0 + 2] = static_cast<float>(ks_base[tp2 * 4u + static_cast<size_t>(w)]);
                sc_k[tk0 + 3] = static_cast<float>(ks_base[tp3 * 4u + static_cast<size_t>(w)]);
                auto pack_one = [&](esimd::simd<uint8_t, 32> raw, int tk) SYCL_ESIMD_FUNCTION {
                  esimd::simd<int8_t, 64> ki8 = unpack_i4_64_i8(raw);
                  auto ku = ki8.template bit_cast_view<uint32_t>().read();
                  k_vnni_u32.template select<8, 16>(0 * 128 + tk) = ku.template select<8, 1>(0);
                  k_vnni_u32.template select<8, 16>(1 * 128 + tk) = ku.template select<8, 1>(8);
                };
                pack_one(r0, tk0 + 0);
                pack_one(r1, tk0 + 1);
                pack_one(r2, tk0 + 2);
                pack_one(r3, tk0 + 3);
              }
            } else if (nv_h > 0) {
#pragma unroll
              for (int tk = 0; tk < 16; ++tk) {
                if (tk < nv_h) {
                  const size_t tp = base_off + static_cast<size_t>(idx[h_off + tk]);
                  const auto raw = esimd::block_load<uint8_t, 32>(k_base + tp * 128u + w_byte);
                  sc_k[tk] = static_cast<float>(ks_base[tp * 4u + static_cast<size_t>(w)]);
                  esimd::simd<int8_t, 64> ki8 = unpack_i4_64_i8(raw);
                  auto ku = ki8.template bit_cast_view<uint32_t>().read();
                  k_vnni_u32.template select<8, 16>(0 * 128 + tk) = ku.template select<8, 1>(0);
                  k_vnni_u32.template select<8, 16>(1 * 128 + tk) = ku.template select<8, 1>(8);
                }
              }
            }
            esimd::simd<int32_t, 128> sp_i32(0);
#pragma unroll
            for (int db = 0; db < 2; ++db) {
              esimd::simd<uint32_t, 128> kv_db = k_vnni_u32.template select<128, 1>(db * 128);
              esimd::simd<int8_t, 512> B = kv_db.template bit_cast_view<int8_t>().read();
              sp_i32 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                  sp_i32, B, Qs_i8.template select<256, 1>(db * 256).read());
            }
#pragma unroll
            for (int hh = 0; hh < 8; ++hh)
              sp_all.template select<16, 1>(hh * 32 + h_off) =
                  esimd::simd<float, 16>(sp_i32.template select<16, 1>(hh * 16)) * (sc_k * float(q_sc[hh]));
          }
          sst<float, 256>(s_base + static_cast<uint32_t>(w * 1024), sp_all);
          esimd::barrier();  // ONLY 1 BARRIER PER 32 KEYS!

          // 2. Load sc_v[32] & online softmax over 32 keys -> quantize P*sc_v to P_i8[8 h][32 k] (4 GRFs) + p_sc[8]!
          esimd::simd<float, 32> sc_v(0.f);
          if (n_valid == 32) {
#pragma unroll
            for (int tk = 0; tk < 32; ++tk)
              sc_v[tk] = static_cast<float>(vs_base[(base_off + static_cast<size_t>(idx[tk])) * 4u + static_cast<size_t>(w)]);
          } else {
#pragma unroll
            for (int tk = 0; tk < 32; ++tk)
              if (tk < n_valid)
                sc_v[tk] = static_cast<float>(vs_base[(base_off + static_cast<size_t>(idx[tk])) * 4u + static_cast<size_t>(w)]);
          }

          esimd::simd<float, 256> S =
              (sld<float, 256>(s_base + 0) + sld<float, 256>(s_base + 1024) +
               sld<float, 256>(s_base + 2048) + sld<float, 256>(s_base + 3072)) * kScaleLog2e;
          const esimd::simd_mask<32> vm = lane_i < n_valid;
          esimd::simd<int8_t, 256> P_i8(0);
          esimd::simd<float, 8> p_sc(0.f);
#pragma unroll
          for (int hh = 0; hh < 8; ++hh) {
            esimd::simd<float, 32> sh = S.template select<32, 1>(hh * 32);
            if (n_valid < 32)
              sh.merge(esimd::simd<float, 32>(-std::numeric_limits<float>::infinity()), !vm);
            const float mt = esimd::hmax<float, float, 32>(sh);
            if (mt > -1e30f) {
              const float m_old = float(m_state[hh]);
              const float m_new = (m_old > mt) ? m_old : mt;
              const float alpha = (m_old > -1e30f) ? esimd::exp2(esimd::simd<float, 1>(m_old - m_new))[0] : 0.f;
              esimd::simd<float, 32> p = esimd::exp2(sh - m_new);
              if (n_valid < 32)
                p.merge(esimd::simd<float, 32>(0.f), !vm);
              const float l_tile = esimd::reduce<float>(p, std::plus<>{});
              m_state[hh] = m_new;
              l_state[hh] = float(l_state[hh]) * alpha + l_tile;
#pragma unroll
              for (int db = 0; db < kDB; ++db)
                O.template select<16, 1>(db * 128 + hh * 16) *= alpha;
              const esimd::simd<float, 32> pv = p * sc_v;
              const float pamax = esimd::hmax<float>(esimd::abs(pv));
              if (pamax > 0.f) {
                p_sc[hh] = pamax * (1.f / 127.f);
                const float invp = esimd::div_ieee(127.f, pamax);
                esimd::simd<float, 32> pq = esimd::rnde<float, 32>(pv * invp);
                pq = esimd::max(esimd::min(pq, 127.f), -127.f);
                P_i8.template select<32, 1>(hh * 32) = esimd::simd<int8_t, 32>(pq);
              }
            }
          }

          // 3. Batched 4-way V load -> VNNI int8 [4 db][8 k4][16 n][4 k_in] (32 GRFs) -> 4 s8x8 DPAS (156 TFLOP/s!!)!
          esimd::simd<int8_t, kDB * 512> Vb_i8(0);
          if (n_valid == 32) {
#pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
              const int tk0 = k4 * 4;
              const size_t tp0 = base_off + static_cast<size_t>(idx[tk0 + 0]);
              const size_t tp1 = base_off + static_cast<size_t>(idx[tk0 + 1]);
              const size_t tp2 = base_off + static_cast<size_t>(idx[tk0 + 2]);
              const size_t tp3 = base_off + static_cast<size_t>(idx[tk0 + 3]);
              const auto r0 = esimd::block_load<uint8_t, 32>(v_base + tp0 * 128u + w_byte);
              const auto r1 = esimd::block_load<uint8_t, 32>(v_base + tp1 * 128u + w_byte);
              const auto r2 = esimd::block_load<uint8_t, 32>(v_base + tp2 * 128u + w_byte);
              const auto r3 = esimd::block_load<uint8_t, 32>(v_base + tp3 * 128u + w_byte);
              esimd::simd<int8_t, 64> v0 = unpack_i4_64_i8(r0);
              esimd::simd<int8_t, 64> v1 = unpack_i4_64_i8(r1);
              esimd::simd<int8_t, 64> v2 = unpack_i4_64_i8(r2);
              esimd::simd<int8_t, 64> v3 = unpack_i4_64_i8(r3);
#pragma unroll
              for (int db = 0; db < kDB; ++db) {
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 0) = v0.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 1) = v1.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 2) = v2.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 3) = v3.template select<16, 1>(db * 16);
              }
            }
          } else {
#pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
              const int tk0 = k4 * 4;
              esimd::simd<int8_t, 64> v0(0), v1(0), v2(0), v3(0);
              if (tk0 + 0 < n_valid) v0 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + (base_off + static_cast<size_t>(idx[tk0 + 0])) * 128u + w_byte));
              if (tk0 + 1 < n_valid) v1 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + (base_off + static_cast<size_t>(idx[tk0 + 1])) * 128u + w_byte));
              if (tk0 + 2 < n_valid) v2 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + (base_off + static_cast<size_t>(idx[tk0 + 2])) * 128u + w_byte));
              if (tk0 + 3 < n_valid) v3 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + (base_off + static_cast<size_t>(idx[tk0 + 3])) * 128u + w_byte));
#pragma unroll
              for (int db = 0; db < kDB; ++db) {
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 0) = v0.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 1) = v1.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 2) = v2.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 3) = v3.template select<16, 1>(db * 16);
              }
            }
          }
#pragma unroll
          for (int db = 0; db < kDB; ++db) {
            esimd::simd<int32_t, 128> oc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                esimd::simd<int32_t, 128>(0), Vb_i8.template select<512, 1>(db * 512).read(), P_i8);
#pragma unroll
            for (int hh = 0; hh < 8; ++hh)
              O.template select<16, 1>(db * 128 + hh * 16) +=
                  esimd::simd<float, 16>(oc.template select<16, 1>(hh * 16)) * float(p_sc[hh]);
          }
        }

#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
          if (hh >= h_cnt)
            break;
          esimd::simd<float, kDPT> oh;
#pragma unroll
          for (int db = 0; db < kDB; ++db)
            oh.template select<16, 1>(db * 16) = O.template select<16, 1>(db * 128 + hh * 16);
          const int head_idx = row * lh + h0 + hh;
          if (nsplit == 1) {
            const float inv_l = (float(l_state[hh]) > 0.f) ? (1.0f / float(l_state[hh])) : 0.f;
            esimd::block_store<bf16, kDPT>(result_bf16 + static_cast<size_t>(head_idx) * kDsaDim + d0,
                                           esimd::simd<bf16, kDPT>(oh * inv_l));
          } else {
            float *part = partials + static_cast<size_t>(head_idx * nsplit + sp) * kDsaPartial;
            esimd::block_store<float, kDPT>(part + d0, oh);
            if (w == 0) {
              part[kDsaDim] = float(m_state[hh]) * 0.6931471805599453f;
              part[kDsaDim + 1] = float(l_state[hh]);
            }
          }
        }
      });

  if (nsplit == 1)
    return;

  q.parallel_for<NemoAttendI4S8RedK>(sycl::range<1>(static_cast<size_t>(rows) * lh * kDsaDim), [=](sycl::id<1> id) {
    const size_t i = id[0];
    const float *p = partials + (i / kDsaDim) * static_cast<size_t>(nsplit) * kDsaPartial;
    float maximum = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < nsplit; ++s)
      if (p[s * kDsaPartial + kDsaDim + 1] > 0.f)
        maximum = sycl::fmax(maximum, p[s * kDsaPartial + kDsaDim]);
    float sum = 0.f, denom = 0.f;
    for (int s = 0; s < nsplit; ++s, p += kDsaPartial) {
      if (p[kDsaDim + 1] > 0.f) {
        const float a = sycl::exp(p[kDsaDim] - maximum);
        sum += a * p[i % kDsaDim];
        denom += a * p[kDsaDim + 1];
      }
    }
    result_bf16[i] = bf16(denom > 0.f ? (sum / denom) : 0.f);
  });
}


namespace {

constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;

class NemoIdxFp8128K;
class NemoSelectBm128K;

// Bit-exact 256/256 pure-uint16_t FP8 E4M3 -> BF16 conversion (zero float/uint32 widening!).
// Normal (e > 0): sign16 | ((e + 120) << 7) | (m << 4). NaN (e==15, m==7) -> 0.
// Subnormal (e == 0): exact BF16 representation of m * 2^-9 with sign bit preserved.
template <int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, N> fp8_e4m3_to_bf16_vec(esimd::simd<uint8_t, N> b) {
  const esimd::simd<uint16_t, N> u(b);
  const esimd::simd<uint16_t, N> sign16 = (u & uint16_t(0x80u)) << 8;
  const esimd::simd<uint16_t, N> exp = (u >> 3) & uint16_t(0x0Fu);
  const esimd::simd<uint16_t, N> mant = u & uint16_t(0x07u);

  esimd::simd<uint16_t, N> res = sign16 | ((exp + uint16_t(120u)) << 7) | (mant << 4);

  // Subnormals (exp == 0): m=0->0, 1->0x3B00, 2..3->0x3B80|((m-2)<<6), 4..7->0x3C00|((m-4)<<5)
  esimd::simd<uint16_t, N> sub = uint16_t(0x3C00u) | ((mant - uint16_t(4u)) << 5);
  sub.merge(uint16_t(0x3B80u) | ((mant - uint16_t(2u)) << 6), mant < uint16_t(4u));
  sub.merge(esimd::simd<uint16_t, N>(0x3B00u), mant == uint16_t(1u));
  sub.merge(esimd::simd<uint16_t, N>(0u), mant == uint16_t(0u));

  res.merge(sign16 | sub, exp == uint16_t(0u));
  res.merge(esimd::simd<uint16_t, N>(0u), (exp == uint16_t(15u)) & (mant == uint16_t(7u)));
  return res.template bit_cast_view<bf16>().read();
}

}  // namespace

// 128-GRF Zero-Spill FP8 Indexer Scoring (2x EU occupancy vs 256-GRF, 16 BF16 DPAS vs 32, pure uint16 FP8->BF16!)
void index_scores_fp8_128(sycl::queue &q, const float *query, const uint8_t *keys, const float *weights,
                          uint32_t *ranks, uint32_t *block_max, int pos_imm, int rows, int stride, int bm_stride) {
  if (rows <= 0)
    return;
  constexpr int kQTile = 32;
  constexpr int kKBlock = 256;
  constexpr int kThreads = 8;
  const int max_tok = pos_imm + rows;
  const int n_qtiles = (rows + kQTile - 1) / kQTile;
  const int n_kblocks = (max_tok + kKBlock - 1) / kKBlock;
  const size_t n_wg = static_cast<size_t>(n_qtiles) * static_cast<size_t>(n_kblocks);

  q.parallel_for<NemoIdxFp8128K>(
      sycl::nd_range<1>(n_wg * kThreads, kThreads), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr uint32_t kSlmRaw = 0;
        constexpr uint32_t kSlmVnni = 4096;
        esimd::slm_init<8192>();

        const int wg = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int kb_id = wg / n_qtiles;
        const int qt_id = wg % n_qtiles;
        const int r_tile0 = qt_id * kQTile;
        const int r_base = r_tile0 + tid * 4;
        const int t_blk = kb_id * kKBlock;
        const int qtile_end_r = (r_tile0 + kQTile < rows) ? (r_tile0 + kQTile) : rows;
        const int qtile_max_tok = pos_imm + qtile_end_r;

        if (t_blk >= qtile_max_tok)
          return;

        // 4 query rows x 4 idx heads x 128 dims -> 64 GRFs (fits 128-GRF with 2x EU occupancy!)
        esimd::simd<bf16, 8 * 128> Q0h, Q1h;
        esimd::simd<float, 16> Wreg;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const int rc = (r_base + rr < rows) ? (r_base + rr) : (rows - 1);
          const float *wp = weights + static_cast<size_t>(rc) * kIdxHeads;
          Wreg.template select<4, 1>(rr * 4) = esimd::block_load<float, 4>(wp);
#pragma unroll
          for (int hh = 0; hh < kIdxHeads; ++hh) {
            const float *qp = query + (static_cast<size_t>(rc) * kIdxHeads + hh) * kIdxDim;
            esimd::simd<bf16, kIdxDim> qbh;
            qbh.template select<64, 1>(0) = esimd::simd<bf16, 64>(esimd::block_load<float, 64>(qp));
            qbh.template select<64, 1>(64) = esimd::simd<bf16, 64>(esimd::block_load<float, 64>(qp + 64));
#pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
              if (rr < 2)
                Q0h.template select<16, 1>(kb * 128 + (rr * kIdxHeads + hh) * 16) = qbh.template select<16, 1>(kb * 16);
              else
                Q1h.template select<16, 1>(kb * 128 + ((rr - 2) * kIdxHeads + hh) * 16) = qbh.template select<16, 1>(kb * 16);
            }
          }
        }

        const esimd::simd<int32_t, 16> lane_i(0, 1);
        const esimd::simd<uint32_t, 16> scatter_off(0u, 4u);

        for (int ks = 0; ks < 16; ++ks) {
          const int t0 = t_blk + ks * 16;
          if (t0 >= qtile_max_tok)
            break;

#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const int tk = t0 + tid * 2 + kk;
            esimd::simd<bf16, kIdxDim> kbv(bf16(0.f));
            if (tk < max_tok) {
              const auto raw = esimd::block_load<uint8_t, kIdxDim>(keys + static_cast<size_t>(tk) * kIdxDim);
              kbv = fp8_e4m3_to_bf16_vec<kIdxDim>(raw);
            }
            sst<bf16, kIdxDim>(kSlmRaw + static_cast<uint32_t>((tid * 2 + kk) * kIdxDim * 2), kbv);
          }
          esimd::barrier();

          {
            esimd::simd<uint32_t, 128> vnni;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
              const auto row_u32 =
                  esimd::slm_block_load<uint32_t, 8>(kSlmRaw + static_cast<uint32_t>(n * 256 + tid * 32));
              vnni.template select<8, 16>(n) = row_u32;
            }
            sst<uint32_t, 128>(kSlmVnni + static_cast<uint32_t>(tid * 512), vnni);
          }
          esimd::barrier();

          esimd::simd<float, 128> acc0(0.f), acc1(0.f);
#pragma unroll
          for (int kb = 0; kb < 8; ++kb) {
            const esimd::simd<bf16, 256> B = sld<bf16, 256>(kSlmVnni + static_cast<uint32_t>(kb * 512));
            acc0 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc0, B, Q0h.template select<128, 1>(kb * 128).read());
            acc1 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc1, B, Q1h.template select<128, 1>(kb * 128).read());
          }

#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            const int r = r_base + rr;
            if (r >= rows)
              continue;
            const int count = pos_imm + r + 1;
            if (t0 >= count)
              continue;
            const int base_off = (rr & 1) * 64;
            auto &A = (rr < 2) ? acc0 : acc1;
            esimd::simd<float, 16> s =
                esimd::max<float, 16>(A.template select<16, 1>(base_off + 0), 0.f) * float(Wreg[rr * 4 + 0]) +
                esimd::max<float, 16>(A.template select<16, 1>(base_off + 16), 0.f) * float(Wreg[rr * 4 + 1]) +
                esimd::max<float, 16>(A.template select<16, 1>(base_off + 32), 0.f) * float(Wreg[rr * 4 + 2]) +
                esimd::max<float, 16>(A.template select<16, 1>(base_off + 48), 0.f) * float(Wreg[rr * 4 + 3]);

            esimd::simd<uint32_t, 16> bits = s.template bit_cast_view<uint32_t>().read();
            bits.merge(esimd::simd<uint32_t, 16>(0u), s == 0.f);
            esimd::simd<uint32_t, 16> rank = bits ^ 0x80000000u;
            rank.merge(~bits, (bits >> 31) != 0u);

            uint32_t *dst = ranks + static_cast<size_t>(r) * stride + t0;
            if (t0 + 16 <= count) {
              esimd::block_store<uint32_t, 16>(dst, rank);
              if (block_max)
                block_max[static_cast<size_t>(r) * bm_stride + (t0 >> 4)] = esimd::hmax<uint32_t, uint32_t, 16>(rank);
            } else {
              const esimd::simd_mask<16> vm = (t0 + lane_i) < count;
              esimd::scatter<uint32_t, 16>(dst, scatter_off, rank, vm);
              if (block_max) {
                rank.merge(esimd::simd<uint32_t, 16>(0u), !vm);
                block_max[static_cast<size_t>(r) * bm_stride + (t0 >> 4)] = esimd::hmax<uint32_t, uint32_t, 16>(rank);
              }
            }
          }
        }
      });
}

// ---- select: the exact top 2,048 of a long row (over 8,192 keys) without atomics. The radix select of topk_wg.hpp
// adds almost every key to the same few SLM bins, and those atomics queue up: one row held a whole Xe core for 100 us.
// Here each thread counts its own keys against 16 thresholds at a time and only the 16 sums meet:
//   1. a floor under the 2,048th largest key, from the 16-key blocks' largest keys (2,048 blocks reach it, so 2,048 keys
//      do) or, with too few blocks for a tight floor, from the keys;
//   2. the keys at or above the floor to SLM, in order (more than kCap, heavy ties: the passes read the row instead);
//   3. the 2,048th largest key itself on those, 4 bits a pass, then every key above it and the first ones equal to it.
// Same output as topk_wg: ascending, ties to the lowest index. Any 32-bit key but 0, which marks a lane past the row (a
// score's key is 0 only for a NaN; the head weights, and so the scores, can be negative).
class NemoSelectCountK;
namespace selc {
constexpr int K = 2048, TH = 32, kCap = 7168;
constexpr uint32_t kBase = 1u, kKeyOff = 4096, kIdxOff = kKeyOff + kCap * 4, kSlm = kIdxOff + kCap * 4;
using V16 = esimd::simd<int32_t, 16>;
using U16 = esimd::simd<uint32_t, 16>;
inline int imin(int a, int b) { return a < b ? a : b; } inline int imax(int a, int b) { return a > b ? a : b; } struct Red {  // the threads' counts: each pass has its own 16 words of SLM, zeroed at the start
  int tid, pass = 0;
  SYCL_ESIMD_FUNCTION inline V16 sum(V16 v) {
    const uint32_t off = uint32_t(pass++) * 64;
    esimd::slm_atomic_update<esimd::atomic_op::add, uint32_t, 16>(U16(off, 4u), U16(v));
    esimd::barrier();
    return esimd::slm_block_load<int32_t, 16>(off);
  }
  // two counts: the sums, and the sums of the threads before this one
  SYCL_ESIMD_FUNCTION inline void scan(int a, int b, int &sa, int &sb, int &pa, int &pb) {
    const uint32_t off = 2048 + uint32_t(pass++ & 7) * 256;
    esimd::simd<int32_t, 2> mine;
    mine[0] = a, mine[1] = b;
    esimd::slm_block_store<int32_t, 2>(off + tid * 8, mine);
    esimd::barrier();
    esimd::simd<int32_t, 64> all = esimd::slm_block_load<int32_t, 64>(off);
    esimd::simd<int32_t, 32> x = all.template select<32, 2>(0), y = all.template select<32, 2>(1);
    esimd::simd<int32_t, 32> l(0, 1);
    sa = esimd::reduce<int>(x, std::plus<>()), sb = esimd::reduce<int>(y, std::plus<>());
    x.merge(esimd::simd<int32_t, 32>(0), l >= tid), y.merge(esimd::simd<int32_t, 32>(0), l >= tid);
    pa = esimd::reduce<int>(x, std::plus<>()), pb = esimd::reduce<int>(y, std::plus<>());
  }
};
template <int N> SYCL_ESIMD_FUNCTION inline void tally(V16 &c, esimd::simd<uint32_t, 32> v, U16 T) {
#pragma unroll
  for (int i = 0; i < N; ++i) { const esimd::simd_mask<32> m = v >= uint32_t(T[i]); c[i] += esimd::cbit(esimd::pack_mask(m)); }
}
// The largest threshold at least K keys reach. coarse: 8 steps below the largest key, doubling, then one a power of two
// of the negative scores: in half the layers nearly every score is negative. fine: 4 bits a pass.
template <class F> SYCL_ESIMD_FUNCTION inline void coarse(Red &red, uint32_t hi, uint32_t &lo, int &bits, F f) {
  constexpr uint32_t kZero = 0x7FFFFFFFu;  // the rank of -0
  U16 T;
#pragma unroll
  for (int j = 0; j < 7; ++j) { const uint32_t d = 1u << (j + 21); T[j] = hi - kBase > d ? hi - d : kBase; }
  T[7] = hi < kZero ? hi : kZero;
#pragma unroll
  for (int j = 8; j < 15; ++j) T[j] = 0x40000000u - (uint32_t(j - 8) << 23);  // -2, -4, ... -128
  T[15] = kBase;
#pragma unroll
  for (int j = 1; j < 16; ++j) if (T[j] > T[j - 1]) T[j] = T[j - 1];
  const V16 s = red.sum(f(T));
  uint32_t top = hi;
  lo = kBase;
  for (int j = 15; j >= 0; --j) if (s[j] >= K) { lo = T[j]; top = j ? uint32_t(T[j - 1]) : hi; }
  for (bits = 1; bits < 32 && ((top - lo) >> bits) != 0u;) ++bits;
}
template <class F> SYCL_ESIMD_FUNCTION inline void fine(Red &red, int passes, uint32_t &lo, int &bits, F f) {
  for (int p = 0; p < passes && bits > 0; ++p) {
    const int w = bits < 4 ? bits : 4, sh = bits - w, n = 1 << w;
    U16 T(lo, 1u << sh);
    T.merge(U16(0xFFFFFFFFu), T < lo);  // a threshold past 32 bits: no key reaches it
    const V16 s = red.sum(f(T));
    int at = 0;
    for (int i = 1; i < n; ++i) if (s[i] >= K) at = i;
    lo += uint32_t(at) << sh, bits = sh;
  }
}

void select_long(sycl::queue &q, const uint32_t *ranks, const uint32_t *block_max, int32_t *selected, int pos_imm, int rows,
                 int stride, int bm_stride) {
  q.parallel_for<NemoSelectCountK>(sycl::nd_range<1>(size_t(rows) * TH, TH), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlm>();
    const int r = int(it.get_group(0)), tid = int(it.get_local_id(0)), count = pos_imm + r + 1, nt = (count + 15) >> 4;
    const uint32_t *key = ranks + size_t(r) * stride, *bm = block_max + size_t(r) * bm_stride;
    int32_t *dst = selected + size_t(r) * (K + 1);
    if (tid < 8) esimd::slm_block_store<uint32_t, 64>(uint32_t(tid) * 256, esimd::simd<uint32_t, 64>(0u));
    esimd::barrier();
    Red red{tid};
    int sa, sb, pa, pb;
    bool tight = false;
    // this thread's blocks of 32 words of an array of n
    auto span = [&](int n, int &w0, int &w1) SYCL_ESIMD_FUNCTION { const int per = ((n + 31) / 32 + TH - 1) / TH * 32; w0 = imin(n, tid * per), w1 = imin(n, w0 + per); };
    esimd::simd<int32_t, 32> lane(0, 1);
    auto load = [&](const uint32_t *p, int i, int n) SYCL_ESIMD_FUNCTION {
      esimd::simd<uint32_t, 32> v = esimd::block_load<uint32_t, 32>(p + i);
      if (i + 32 > n) v.merge(esimd::simd<uint32_t, 32>(0u), lane + i >= n);
      return v;
    };
    int t0, t1;
    span(nt, t0, t1);
    esimd::simd<uint32_t, 32> mx(kBase);
    for (int i = t0; i < t1; i += 32) mx = esimd::max<uint32_t, 32>(mx, load(bm, i, nt));
    esimd::slm_atomic_update<esimd::atomic_op::umax, uint32_t, 1>(esimd::simd<uint32_t, 1>(uint32_t(red.pass) * 64), esimd::simd<uint32_t, 1>(esimd::hmax<uint32_t, uint32_t, 32>(mx)));
    esimd::barrier();
    const uint32_t hi = esimd::slm_block_load<uint32_t, 1>(uint32_t(red.pass++) * 64)[0];
    // the floor: from the blocks' largest keys when there are enough blocks, else from the keys
    const bool by_tile = nt > 2 * K;
    const uint32_t *src = by_tile ? bm : key;
    const int sn = by_tile ? nt : count;
    int s0, s1;
    span(sn, s0, s1);
    auto src_count = [&](U16 T) SYCL_ESIMD_FUNCTION { V16 c = 0; for (int i = s0; i < s1; i += 32) tally<16>(c, load(src, i, sn), T); return c; };
    uint32_t lo;
    int bits;
    coarse(red, hi, lo, bits, src_count);
    fine(red, by_tile ? 2 : 1, lo, bits, src_count);
    uint32_t floor = lo;
    // the keys at or above the floor, 16 at a time, in order
    auto each = [&](auto f) SYCL_ESIMD_FUNCTION {
      for (int i = t0; i < t1; i += 32) {
        const esimd::simd_mask<32> tm = load(bm, i, nt) >= floor;
        for (uint32_t m = esimd::pack_mask(tm); m; m &= m - 1) {
          const int t = (i + int(esimd::fbl(m))) * 16;
          U16 v = esimd::block_load<uint32_t, 16>(key + t);
          if (t + 16 > count) v.merge(U16(0u), lane.template select<16, 1>(0) + t >= count);
          f(v, t);
        }
      }
    };
    auto above = [&]() SYCL_ESIMD_FUNCTION {
    int c = 0;
    each([&](U16 v, int) SYCL_ESIMD_FUNCTION { const esimd::simd_mask<16> m = v >= floor; c += esimd::cbit(uint32_t(esimd::pack_mask(m))); });
    red.scan(c, 0, sa, sb, pa, pb);
    };
    above();
    if (sa > kCap) {  // the picks sit close together: a tighter floor from the keys themselves
      auto key_count = [&](U16 T) SYCL_ESIMD_FUNCTION {
        V16 n = 0;
        each([&](U16 v, int) SYCL_ESIMD_FUNCTION { esimd::simd<uint32_t, 32> w = 0u; w.template select<16, 1>(0) = v; tally<16>(n, w, T); });
        return n;
      };
      uint32_t l2;
      int b2;
      coarse(red, hi, l2, b2, key_count);
      if (l2 >= lo) lo = l2, bits = b2;  // below the floor the blocks were skipped: those counts are short
      else for (bits = 1; bits < 32 && ((hi - lo) >> bits) != 0u;) ++bits;
      fine(red, 2, lo, bits, key_count);
      floor = lo;
      above();
      tight = true;
    }
    const int nc = sa;
    int at = pa;
    const bool slm = nc <= kCap;  // more: heavy ties, the passes read the row itself
    if (slm) {
      each([&](U16 v, int t) SYCL_ESIMD_FUNCTION {
        const esimd::simd_mask<16> km = v >= floor;
        uint32_t m = esimd::pack_mask(km);
        const int n = esimd::cbit(m);
        U16 k = 0, id = 0;
        for (int o = 0; m; m &= m - 1, ++o) { const int l = esimd::fbl(m); k[o] = v[l]; id[o] = t + l; }
        const esimd::simd_mask<16> keep = lane.template select<16, 1>(0) < n;
        const esimd::simd<uint32_t, 16> o4 = (esimd::simd<uint32_t, 16>(0u, 1u) + uint32_t(at)) * 4u;
        esimd::slm_scatter<uint32_t, 16>(o4 + kKeyOff, k, keep);
        esimd::slm_scatter<uint32_t, 16>(o4 + kIdxOff, id, keep);
        at += n;
      });
      esimd::barrier();
    }
    const int per = ((nc + 31) / 32 + TH - 1) / TH * 32, c0 = imin(nc, tid * per), c1 = imin(nc, c0 + per);
    auto cand = [&](int i) SYCL_ESIMD_FUNCTION {
      esimd::simd<uint32_t, 32> v = esimd::slm_block_load<uint32_t, 32>(kKeyOff + i * 4);
      if (i + 32 > nc) v.merge(esimd::simd<uint32_t, 32>(0u), lane + i >= nc);
      return v;
    };
    if (by_tile && !tight) for (bits = 1; bits < 32 && ((hi - lo) >> bits) != 0u;) ++bits;  // the K-th key is in [floor, hi]
    fine(red, 8, lo, bits, [&](U16 T) SYCL_ESIMD_FUNCTION {
      V16 n = 0;
      if (slm) for (int i = c0; i < c1; i += 32) tally<16>(n, cand(i), T);
      else each([&](U16 v, int) SYCL_ESIMD_FUNCTION { esimd::simd<uint32_t, 32> w = 0u; w.template select<16, 1>(0) = v; tally<16>(n, w, T); });
      return n;
    });
    const uint32_t T = lo;
    // every key above T, and the first of those equal to it
    int gt = 0, eq = 0;
    auto two = [&](auto v) SYCL_ESIMD_FUNCTION { constexpr int N = decltype(v)::length; const esimd::simd_mask<N> a = v > T, e = v == T; gt += esimd::cbit(uint32_t(esimd::pack_mask(a))), eq += esimd::cbit(uint32_t(esimd::pack_mask(e))); };
    if (slm) for (int i = c0; i < c1; i += 32) two(cand(i));
    else each([&](U16 v, int) SYCL_ESIMD_FUNCTION { two(v); });
    red.scan(gt, eq, sa, sb, pa, pb);
    const int need = imax(K - sa, 0);  // K - sa >= 0; the bounds here and in put keep a wrong count inside the row
    int e = pb, o = pa + (e < need ? e : need);
    auto put = [&](U16 v, U16 id) SYCL_ESIMD_FUNCTION {
      const esimd::simd_mask<16> ge = v >= T;
      U16 out = 0;
      int n = 0;
      for (uint32_t m = esimd::pack_mask(ge); m; m &= m - 1) { const int l = esimd::fbl(m); if ((uint32_t(v[l]) > T || e++ < need) && o + n < K) out[n++] = id[l]; }
      const esimd::simd_mask<16> keep = lane.template select<16, 1>(0) < n;
      esimd::scatter<uint32_t, 16>(reinterpret_cast<uint32_t *>(dst + o), esimd::simd<uint32_t, 16>(0u, 4u), out, keep);
      o += n;
    };
    if (slm) for (int i = c0; i < c1; i += 32) {
      esimd::simd<uint32_t, 32> v = cand(i), id = esimd::slm_block_load<uint32_t, 32>(kIdxOff + i * 4);
      put(v.template select<16, 1>(0), id.template select<16, 1>(0));
      put(v.template select<16, 1>(16), id.template select<16, 1>(16));
    }
    else each([&](U16 v, int t) SYCL_ESIMD_FUNCTION { put(v, U16(uint32_t(t), 1u)); });
    if (tid == 0) esimd::block_store<int32_t, 1>(dst + K, esimd::simd<int32_t, 1>(K), esimd::properties{esimd::alignment<4>});
  });
}
}  // namespace selc

// The exact top 2,048 of each row's ranks: counting (selc) for long rows, the radix selector below 8K tokens.
void select_tokens_bm_128(sycl::queue &q, const uint32_t *ranks, const uint32_t *block_max, int32_t *selected,
                          int pos_imm, int rows, int stride, int bm_stride) {
  if (rows <= 0)
    return;
  if (block_max && pos_imm >= 8192) {
    selc::select_long(q, ranks, block_max, selected, pos_imm, rows, stride, bm_stride);
    return;
  }
  namespace tk = xenithium::kernels::topk;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t> hist(512, h);
    sycl::local_accessor<int32_t> scratch(8, h);
    h.parallel_for<NemoSelectBm128K>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * tk::kSelItems, tk::kSelItems), [=](sycl::nd_item<1> it) {
          const int r = static_cast<int>(it.get_group_linear_id());
          const uint32_t *row_ranks = ranks + static_cast<size_t>(r) * stride;
          int32_t *dst = selected + static_cast<size_t>(r) * (kDsaTop + 1);
          tk::topk_wg<true>(
              it, {&hist[0], &scratch[0]}, pos_imm + r + 1, [](int) { return true; },
              [=](int i) { return row_ranks[i]; }, [](int i) { return i; }, kDsaTop, dst, dst + kDsaTop);
        });
  });
}


// 128-GRF Zero-Spill Graph-Safe BF16-DPAS Decode Attention for rotated INT4 KV (rows=1..16, dense/sparse/tree).
// Exact [-7..+7] INT4->BF16 unpack, zero Q/P INT8 quantization, immediate empty-split exit, ESIMD partial reduce.
void attend_i4_bf16_decode_128(sycl::queue &q, const float *query, KvView kv, const int32_t *selected,
                               const int32_t *pos_d, int pos_imm, int lh, int rows, int nsplit, float *partials,
                               bf16 *result_bf16, const uint32_t *tree_mask_d, int row_off) {
  constexpr int kNW = 4;
  constexpr int kDPT = kDsaDim / kNW;  // 64 dims per thread
  constexpr int kDB = kDPT / 16;       // 4 output blocks of 16 dims
  const int h_groups = (lh + 7) / 8;
  const uint8_t *k_base = static_cast<const uint8_t *>(kv.keys);
  const uint8_t *v_base = static_cast<const uint8_t *>(kv.values);
  const bf16 *ks_base = static_cast<const bf16 *>(kv.ks);
  const bf16 *vs_base = static_cast<const bf16 *>(kv.vs);
  const size_t base_off = kv.base_off;
  const size_t n_wg = static_cast<size_t>(rows) * static_cast<size_t>(h_groups) * static_cast<size_t>(nsplit);

  q.parallel_for<NemoAttendI4DecBf16K>(
      sycl::nd_range<1>(n_wg * kNW, kNW), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<8192>();

        const int wg = static_cast<int>(it.get_group(0));
        const int w = static_cast<int>(it.get_local_id(0));
        const int sp = wg % nsplit;
        const int rhg = wg / nsplit;
        const int hg = rhg % h_groups;
        const int row = rhg / h_groups;
        const int h0 = hg * 8;
        const int h_cnt = (lh - h0 < 8) ? (lh - h0) : 8;
        const int d0 = w * kDPT;
        const size_t w_byte = static_cast<size_t>(w) * 32u;

        const int tr = row + row_off;
        const int pos = pos_d ? *pos_d : pos_imm;
        const int count = selected ? kDsaTop : (pos + tr + 1);
        const int tiles_total = (count + 31) / 32;
        const int tile_beg = (sp * tiles_total) / nsplit;
        const int tile_end = ((sp + 1) * tiles_total) / nsplit;

        if (tile_beg >= tile_end) {
          if (nsplit > 1 && w == 0) {
#pragma unroll
            for (int hh = 0; hh < 8; ++hh) {
              if (hh >= h_cnt) break;
              const int head_idx = row * lh + h0 + hh;
              float *part = partials + static_cast<size_t>(head_idx * nsplit + sp) * kDsaPartial;
              part[kDsaDim] = -std::numeric_limits<float>::infinity();
              part[kDsaDim + 1] = 0.f;
            }
          }
          return;
        }

        // Load Q[8 heads][64 dims] as exact BF16 (16 GRFs, zero INT8 quant loss)
        esimd::simd<bf16, kDB * 128> Qs(bf16(0.f));
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
          if (hh < h_cnt) {
            const float *qp = query + static_cast<size_t>(row * lh + h0 + hh) * kDsaDim + d0;
            esimd::simd<bf16, 64> qb(esimd::block_load<float, 64>(qp));
#pragma unroll
            for (int db = 0; db < kDB; ++db)
              Qs.template select<16, 1>(db * 128 + hh * 16) = qb.template select<16, 1>(db * 16);
          }
        }

        esimd::simd<float, kDB * 128> O(0.f);
        esimd::simd<float, 8> m_state(-std::numeric_limits<float>::infinity());
        esimd::simd<float, 8> l_state(0.f);
        const esimd::simd<int, 32> lane_i(0, 1);
        const uint32_t tmask = (!selected && tree_mask_d) ? tree_mask_d[tr] : 0xffffffffu;

        for (int tl = tile_beg; tl < tile_end; ++tl) {
          const int k0 = tl * 32;
          const int n_valid = (count - k0 < 32) ? (count - k0) : 32;
          esimd::simd<int32_t, 32> idx;
          esimd::simd<uint32_t, 32> alive(1u);
          if (selected) {
            const int32_t *sel_p = selected + static_cast<size_t>(row) * (kDsaTop + 1) + k0;
            idx = esimd::block_load<int32_t, 32>(sel_p);
            alive.merge(esimd::simd<uint32_t, 32>(0u), lane_i >= n_valid);
          } else {
            idx = lane_i + k0;
            alive.merge(esimd::simd<uint32_t, 32>(0u), lane_i >= n_valid);
            if (tree_mask_d && (k0 + n_valid > pos)) {
#pragma unroll
              for (int tk = 0; tk < 32; ++tk) {
                const int p = k0 + tk;
                if (tk < n_valid && p >= pos && (((tmask >> (p - pos)) & 1u) == 0u))
                  alive[tk] = 0u;
              }
            }
          }
          const esimd::simd_mask<32> vm = (alive != 0u);

          // 1. Q @ K^T over 32 keys (2 halves of 16 keys) via exact BF16 DPAS
          const uint32_t s_base = static_cast<uint32_t>((tl & 1) * 4096);
          esimd::simd<float, 256> sp_all(0.f);
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int h_off = half * 16;
            const int nv_h = (n_valid - h_off > 16) ? 16 : ((n_valid > h_off) ? (n_valid - h_off) : 0);
            if (nv_h <= 0) continue;
            esimd::simd<uint8_t, 512> raw_k(0);
            esimd::simd<float, 16> sc_k(0.f);
            if (nv_h == 16) {
#pragma unroll
              for (int tk = 0; tk < 16; ++tk) {
                const size_t tp = base_off + static_cast<size_t>(idx[h_off + tk]);
                raw_k.template select<32, 1>(tk * 32) = esimd::block_load<uint8_t, 32>(k_base + tp * 128u + w_byte);
                sc_k[tk] = static_cast<float>(ks_base[tp * 4u + static_cast<size_t>(w)]);
              }
            } else {
#pragma unroll
              for (int tk = 0; tk < 16; ++tk) {
                if (tk < nv_h) {
                  const size_t tp = base_off + static_cast<size_t>(idx[h_off + tk]);
                  raw_k.template select<32, 1>(tk * 32) = esimd::block_load<uint8_t, 32>(k_base + tp * 128u + w_byte);
                  sc_k[tk] = static_cast<float>(ks_base[tp * 4u + static_cast<size_t>(w)]);
                }
              }
            }
            esimd::simd<float, 128> sp_f32(0.f);
#pragma unroll
            for (int db = 0; db < kDB; ++db) {
              esimd::simd<uint32_t, 128> k_vnni(0u);
#pragma unroll
              for (int tk = 0; tk < 16; ++tk) {
                esimd::simd<bf16, 16> kb = unpack_i4_16_bf16(raw_k.template select<8, 1>(tk * 32 + db * 8).read());
                k_vnni.template select<8, 16>(tk) = kb.template bit_cast_view<uint32_t>().read();
              }
              esimd::simd<bf16, 256> B = k_vnni.template bit_cast_view<bf16>().read();
              sp_f32 = xmx::dpas<8, 8, float, float, bf16, bf16>(sp_f32, B, Qs.template select<128, 1>(db * 128).read());
            }
#pragma unroll
            for (int hh = 0; hh < 8; ++hh)
              sp_all.template select<16, 1>(hh * 32 + h_off) = sp_f32.template select<16, 1>(hh * 16) * sc_k;
          }
          sst<float, 256>(s_base + static_cast<uint32_t>(w * 1024), sp_all);
          esimd::barrier();

          // 2. Load sc_v[32] & online softmax -> exact BF16 P*sc_v (8 GRFs, zero P INT8 quant!)
          esimd::simd<float, 32> sc_v(0.f);
          if (n_valid == 32) {
#pragma unroll
            for (int tk = 0; tk < 32; ++tk)
              sc_v[tk] = static_cast<float>(vs_base[(base_off + static_cast<size_t>(idx[tk])) * 4u + static_cast<size_t>(w)]);
          } else {
#pragma unroll
            for (int tk = 0; tk < 32; ++tk)
              if (tk < n_valid)
                sc_v[tk] = static_cast<float>(vs_base[(base_off + static_cast<size_t>(idx[tk])) * 4u + static_cast<size_t>(w)]);
          }

          esimd::simd<float, 256> S =
              (sld<float, 256>(s_base + 0) + sld<float, 256>(s_base + 1024) +
               sld<float, 256>(s_base + 2048) + sld<float, 256>(s_base + 3072)) * kScaleLog2e;
          esimd::simd<bf16, 256> P_bf16(bf16(0.f));  // [2 halves][8 heads][16 keys]
#pragma unroll
          for (int hh = 0; hh < 8; ++hh) {
            esimd::simd<float, 32> sh = S.template select<32, 1>(hh * 32);
            sh.merge(esimd::simd<float, 32>(-std::numeric_limits<float>::infinity()), !vm);
            const float mt = esimd::hmax<float, float, 32>(sh);
            if (mt > -1e30f) {
              const float m_old = float(m_state[hh]);
              const float m_new = (m_old > mt) ? m_old : mt;
              const float alpha = (m_old > -1e30f) ? esimd::exp2(esimd::simd<float, 1>(m_old - m_new))[0] : 0.f;
              esimd::simd<float, 32> p = esimd::exp2(sh - m_new);
              p.merge(esimd::simd<float, 32>(0.f), !vm);
              const float l_tile = esimd::reduce<float>(p, std::plus<>{});
              m_state[hh] = m_new;
              l_state[hh] = float(l_state[hh]) * alpha + l_tile;
#pragma unroll
              for (int db = 0; db < kDB; ++db)
                O.template select<16, 1>(db * 128 + hh * 16) *= alpha;
              esimd::simd<bf16, 32> pv(p * sc_v);
              P_bf16.template select<16, 1>(0 * 128 + hh * 16) = pv.template select<16, 1>(0);
              P_bf16.template select<16, 1>(1 * 128 + hh * 16) = pv.template select<16, 1>(16);
            }
          }

          // 3. P @ V over 32 keys (2 halves of 16 keys) via exact BF16 DPAS (8-GRF Vb streaming!)
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int h_off = half * 16;
            const int nv_h = (n_valid - h_off > 16) ? 16 : ((n_valid > h_off) ? (n_valid - h_off) : 0);
            if (nv_h <= 0) continue;
            esimd::simd<uint8_t, 512> raw_v(0);
            if (nv_h == 16) {
#pragma unroll
              for (int tk = 0; tk < 16; ++tk) {
                const size_t tp = base_off + static_cast<size_t>(idx[h_off + tk]);
                raw_v.template select<32, 1>(tk * 32) = esimd::block_load<uint8_t, 32>(v_base + tp * 128u + w_byte);
              }
            } else {
#pragma unroll
              for (int tk = 0; tk < 16; ++tk) {
                if (tk < nv_h) {
                  const size_t tp = base_off + static_cast<size_t>(idx[h_off + tk]);
                  raw_v.template select<32, 1>(tk * 32) = esimd::block_load<uint8_t, 32>(v_base + tp * 128u + w_byte);
                }
              }
            }
            const esimd::simd<bf16, 128> P_h = P_bf16.template select<128, 1>(half * 128).read();
#pragma unroll
            for (int db = 0; db < kDB; ++db) {
              esimd::simd<bf16, 256> Vb(bf16(0.f));
#pragma unroll
              for (int k2 = 0; k2 < 8; ++k2) {
                const auto v0 = unpack_i4_16_bf16(raw_v.template select<8, 1>((2 * k2 + 0) * 32 + db * 8).read());
                const auto v1 = unpack_i4_16_bf16(raw_v.template select<8, 1>((2 * k2 + 1) * 32 + db * 8).read());
                Vb.template select<16, 2>(k2 * 32 + 0) = v0;
                Vb.template select<16, 2>(k2 * 32 + 1) = v1;
              }
              O.template select<128, 1>(db * 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(
                  O.template select<128, 1>(db * 128).read(), Vb, P_h);
            }
          }
        }

#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
          if (hh >= h_cnt) break;
          esimd::simd<float, kDPT> oh;
#pragma unroll
          for (int db = 0; db < kDB; ++db)
            oh.template select<16, 1>(db * 16) = O.template select<16, 1>(db * 128 + hh * 16);
          const int head_idx = row * lh + h0 + hh;
          if (nsplit == 1) {
            const float inv_l = (float(l_state[hh]) > 0.f) ? (1.0f / float(l_state[hh])) : 0.f;
            esimd::block_store<bf16, kDPT>(result_bf16 + static_cast<size_t>(head_idx) * kDsaDim + d0,
                                           esimd::simd<bf16, kDPT>(oh * inv_l));
          } else {
            float *part = partials + static_cast<size_t>(head_idx * nsplit + sp) * kDsaPartial;
            esimd::block_store<float, kDPT>(part + d0, oh);
            if (w == 0) {
              part[kDsaDim] = float(m_state[hh]) * 0.6931471805599453f;
              part[kDsaDim + 1] = float(l_state[hh]);
            }
          }
        }
      });

  if (nsplit == 1) return;

  // Coalesced ESIMD reduction: 4 threads per (row, head), 64 dims/thread -> 64x fewer exp() & 256B block loads!
  q.parallel_for<NemoAttendI4DecRedK>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * static_cast<size_t>(lh) * 4u, 4u),
      [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int head_idx = static_cast<int>(it.get_group(0));
        const int w = static_cast<int>(it.get_local_id(0));
        const int d0 = w * 64;
        const float *pbase = partials + static_cast<size_t>(head_idx) * static_cast<size_t>(nsplit) * kDsaPartial;
        float maximum = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < nsplit; ++s) {
          const float *ps = pbase + static_cast<size_t>(s) * kDsaPartial;
          if (ps[kDsaDim + 1] > 0.f && ps[kDsaDim] > maximum)
            maximum = ps[kDsaDim];
        }
        esimd::simd<float, 64> sum(0.f);
        float denom = 0.f;
        for (int s = 0; s < nsplit; ++s) {
          const float *ps = pbase + static_cast<size_t>(s) * kDsaPartial;
          const float ls = ps[kDsaDim + 1];
          if (ls > 0.f) {
            const float a = esimd::exp(esimd::simd<float, 1>(ps[kDsaDim] - maximum))[0];
            sum += a * esimd::block_load<float, 64>(ps + d0);
            denom += a * ls;
          }
        }
        const float inv = (denom > 0.f) ? (1.0f / denom) : 0.f;
        esimd::block_store<bf16, 64>(result_bf16 + static_cast<size_t>(head_idx) * kDsaDim + d0,
                                     esimd::simd<bf16, 64>(sum * inv));
      });
}


// 128-GRF Zero-Spill Graph-Safe s8x8-DPAS Decode Attention for rotated INT4 KV (rows=1..16, dense/sparse/tree).
// 8x fewer INT4 unpack ops (64-dim vector unpack) + 2x faster s8x8 DPAS + immediate empty-split exit + ESIMD reduce.
void attend_i4_s8_decode_128(sycl::queue &q, const float *query, KvView kv, const int32_t *selected,
                             const int32_t *pos_d, int pos_imm, int lh, int rows, int nsplit, float *partials,
                             bf16 *result_bf16, const uint32_t *tree_mask_d, int row_off) {
  constexpr int kNW = 4;
  constexpr int kDPT = kDsaDim / kNW;
  constexpr int kDB = kDPT / 16;
  const int h_groups = (lh + 7) / 8;
  const uint8_t *k_base = static_cast<const uint8_t *>(kv.keys);
  const uint8_t *v_base = static_cast<const uint8_t *>(kv.values);
  const bf16 *ks_base = static_cast<const bf16 *>(kv.ks);
  const bf16 *vs_base = static_cast<const bf16 *>(kv.vs);
  const size_t base_off = kv.base_off;
  const size_t n_wg = static_cast<size_t>(rows) * static_cast<size_t>(h_groups) * static_cast<size_t>(nsplit);

  q.parallel_for<NemoAttendI4DecS8K>(
      sycl::nd_range<1>(n_wg * kNW, kNW), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<8192>();

        const int wg = static_cast<int>(it.get_group(0));
        const int w = static_cast<int>(it.get_local_id(0));
        const int sp = wg % nsplit;
        const int rhg = wg / nsplit;
        const int hg = rhg % h_groups;
        const int row = rhg / h_groups;
        const int h0 = hg * 8;
        const int h_cnt = (lh - h0 < 8) ? (lh - h0) : 8;
        const int d0 = w * kDPT;
        const size_t w_byte = static_cast<size_t>(w) * 32u;

        const int tr = row + row_off;
        const int pos = pos_d ? *pos_d : pos_imm;
        // The s8 probability scale is shared by 32 consecutive tokens. A sibling must not
        // shift an ancestor into a different tile or change the softmax reduction order.
        const uint32_t path = (!selected && tree_mask_d) ? tree_mask_d[tr] : 0u;
        const int path_len = path ? static_cast<int>(esimd::cbit(path)) : tr + 1;
        const int count = selected ? kDsaTop : (pos + path_len);
        const int tiles_total = (count + 31) / 32;
        const int tile_beg = (sp * tiles_total) / nsplit;
        const int tile_end = ((sp + 1) * tiles_total) / nsplit;

        if (tile_beg >= tile_end) {
          if (nsplit > 1 && w == 0) {
#pragma unroll
            for (int hh = 0; hh < 8; ++hh) {
              if (hh >= h_cnt) break;
              const int head_idx = row * lh + h0 + hh;
              float *part = partials + static_cast<size_t>(head_idx * nsplit + sp) * kDsaPartial;
              part[kDsaDim] = -std::numeric_limits<float>::infinity();
              part[kDsaDim + 1] = 0.f;
            }
          }
          return;
        }

        // Quantize Q[8 heads][64 dims] -> Qs_i8 (8 GRFs) + q_sc[8]
        esimd::simd<int8_t, 512> Qs_i8(0);
        esimd::simd<float, 8> q_sc(0.f);
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
          if (hh < h_cnt) {
            const float *qp = query + static_cast<size_t>(row * lh + h0 + hh) * kDsaDim + d0;
            const esimd::simd<float, 64> qf = esimd::block_load<float, 64>(qp);
            const float amax = esimd::hmax<float>(esimd::abs(qf));
            if (amax > 0.f) {
              const float sc = amax * (1.f / 127.f);
              const float inv = esimd::div_ieee(127.f, amax);
              q_sc[hh] = sc;
              esimd::simd<float, 64> qq = esimd::rnde<float, 64>(qf * inv);
              qq = esimd::max(esimd::min(qq, 127.f), -127.f);
              esimd::simd<int8_t, 64> qi8(qq);
              Qs_i8.template select<32, 1>(0 * 256 + hh * 32) = qi8.template select<32, 1>(0);
              Qs_i8.template select<32, 1>(1 * 256 + hh * 32) = qi8.template select<32, 1>(32);
            }
          }
        }

        esimd::simd<float, kDB * 128> O(0.f);
        esimd::simd<float, 8> m_state(-std::numeric_limits<float>::infinity());
        esimd::simd<float, 8> l_state(0.f);
        const esimd::simd<int, 32> lane_i(0, 1);

        for (int tl = tile_beg; tl < tile_end; ++tl) {
          const int k0 = tl * 32;
          const int n_valid = (count - k0 < 32) ? (count - k0) : 32;
          esimd::simd<int32_t, 32> idx;
          if (selected) {
            const int32_t *sel_p = selected + static_cast<size_t>(row) * (kDsaTop + 1) + k0;
            idx = esimd::block_load<int32_t, 32>(sel_p);
          } else {
            idx = lane_i + k0;
            if (path_len != tr + 1 && k0 + n_valid > pos) {
              uint32_t bits = path;
              for (int p = pos; p < k0 + n_valid; ++p) {
                if (p >= k0) idx[p - k0] = pos + static_cast<int>(esimd::fbl(bits));
                bits &= bits - 1;
              }
            }
          }
          const esimd::simd_mask<32> vm = lane_i < n_valid;

          // 1. Q @ K^T over 32 keys (4x s8x8 DPAS, 64-dim vector unpack!)
          const uint32_t s_base = static_cast<uint32_t>((tl & 1) * 4096);
          esimd::simd<float, 256> sp_all(0.f);
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int h_off = half * 16;
            const int nv_h = (n_valid - h_off > 16) ? 16 : ((n_valid > h_off) ? (n_valid - h_off) : 0);
            if (nv_h <= 0) continue;
            esimd::simd<uint32_t, 256> k_vnni_u32(0u);
            esimd::simd<float, 16> sc_k(0.f);
            if (nv_h == 16) {
#pragma unroll
              for (int g4 = 0; g4 < 4; ++g4) {
                const int tk0 = g4 * 4;
                const size_t tp0 = base_off + static_cast<size_t>(idx[h_off + tk0 + 0]);
                const size_t tp1 = base_off + static_cast<size_t>(idx[h_off + tk0 + 1]);
                const size_t tp2 = base_off + static_cast<size_t>(idx[h_off + tk0 + 2]);
                const size_t tp3 = base_off + static_cast<size_t>(idx[h_off + tk0 + 3]);
                const auto r0 = esimd::block_load<uint8_t, 32>(k_base + tp0 * 128u + w_byte);
                const auto r1 = esimd::block_load<uint8_t, 32>(k_base + tp1 * 128u + w_byte);
                const auto r2 = esimd::block_load<uint8_t, 32>(k_base + tp2 * 128u + w_byte);
                const auto r3 = esimd::block_load<uint8_t, 32>(k_base + tp3 * 128u + w_byte);
                sc_k[tk0 + 0] = static_cast<float>(ks_base[tp0 * 4u + static_cast<size_t>(w)]);
                sc_k[tk0 + 1] = static_cast<float>(ks_base[tp1 * 4u + static_cast<size_t>(w)]);
                sc_k[tk0 + 2] = static_cast<float>(ks_base[tp2 * 4u + static_cast<size_t>(w)]);
                sc_k[tk0 + 3] = static_cast<float>(ks_base[tp3 * 4u + static_cast<size_t>(w)]);
                auto pack_one = [&](esimd::simd<uint8_t, 32> raw, int tk) SYCL_ESIMD_FUNCTION {
                  esimd::simd<int8_t, 64> ki8 = unpack_i4_64_i8(raw);
                  auto ku = ki8.template bit_cast_view<uint32_t>().read();
                  k_vnni_u32.template select<8, 16>(0 * 128 + tk) = ku.template select<8, 1>(0);
                  k_vnni_u32.template select<8, 16>(1 * 128 + tk) = ku.template select<8, 1>(8);
                };
                pack_one(r0, tk0 + 0);
                pack_one(r1, tk0 + 1);
                pack_one(r2, tk0 + 2);
                pack_one(r3, tk0 + 3);
              }
            } else {
#pragma unroll
              for (int tk = 0; tk < 16; ++tk) {
                if (tk < nv_h) {
                  const size_t tp = base_off + static_cast<size_t>(idx[h_off + tk]);
                  const auto raw = esimd::block_load<uint8_t, 32>(k_base + tp * 128u + w_byte);
                  sc_k[tk] = static_cast<float>(ks_base[tp * 4u + static_cast<size_t>(w)]);
                  esimd::simd<int8_t, 64> ki8 = unpack_i4_64_i8(raw);
                  auto ku = ki8.template bit_cast_view<uint32_t>().read();
                  k_vnni_u32.template select<8, 16>(0 * 128 + tk) = ku.template select<8, 1>(0);
                  k_vnni_u32.template select<8, 16>(1 * 128 + tk) = ku.template select<8, 1>(8);
                }
              }
            }
            esimd::simd<int32_t, 128> sp_i32(0);
#pragma unroll
            for (int db = 0; db < 2; ++db) {
              esimd::simd<uint32_t, 128> kv_db = k_vnni_u32.template select<128, 1>(db * 128);
              esimd::simd<int8_t, 512> B = kv_db.template bit_cast_view<int8_t>().read();
              sp_i32 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                  sp_i32, B, Qs_i8.template select<256, 1>(db * 256).read());
            }
#pragma unroll
            for (int hh = 0; hh < 8; ++hh)
              sp_all.template select<16, 1>(hh * 32 + h_off) =
                  esimd::simd<float, 16>(sp_i32.template select<16, 1>(hh * 16)) * (sc_k * float(q_sc[hh]));
          }
          sst<float, 256>(s_base + static_cast<uint32_t>(w * 1024), sp_all);
          esimd::barrier();

          // 2. Online softmax -> P_i8 (4 GRFs) + p_sc[8]
          esimd::simd<float, 32> sc_v(0.f);
          if (n_valid == 32) {
#pragma unroll
            for (int tk = 0; tk < 32; ++tk)
              sc_v[tk] = static_cast<float>(vs_base[(base_off + static_cast<size_t>(idx[tk])) * 4u + static_cast<size_t>(w)]);
          } else {
#pragma unroll
            for (int tk = 0; tk < 32; ++tk)
              if (tk < n_valid)
                sc_v[tk] = static_cast<float>(vs_base[(base_off + static_cast<size_t>(idx[tk])) * 4u + static_cast<size_t>(w)]);
          }

          esimd::simd<float, 256> S =
              (sld<float, 256>(s_base + 0) + sld<float, 256>(s_base + 1024) +
               sld<float, 256>(s_base + 2048) + sld<float, 256>(s_base + 3072)) * kScaleLog2e;
          esimd::simd<int8_t, 256> P_i8(0);
          esimd::simd<float, 8> p_sc(0.f);
#pragma unroll
          for (int hh = 0; hh < 8; ++hh) {
            esimd::simd<float, 32> sh = S.template select<32, 1>(hh * 32);
            sh.merge(esimd::simd<float, 32>(-std::numeric_limits<float>::infinity()), !vm);
            const float mt = esimd::hmax<float, float, 32>(sh);
            if (mt > -1e30f) {
              const float m_old = float(m_state[hh]);
              const float m_new = (m_old > mt) ? m_old : mt;
              const float alpha = (m_old > -1e30f) ? esimd::exp2(esimd::simd<float, 1>(m_old - m_new))[0] : 0.f;
              esimd::simd<float, 32> p = esimd::exp2(sh - m_new);
              p.merge(esimd::simd<float, 32>(0.f), !vm);
              const float l_tile = esimd::reduce<float>(p, std::plus<>{});
              m_state[hh] = m_new;
              l_state[hh] = float(l_state[hh]) * alpha + l_tile;
#pragma unroll
              for (int db = 0; db < kDB; ++db)
                O.template select<16, 1>(db * 128 + hh * 16) *= alpha;
              const esimd::simd<float, 32> pv = p * sc_v;
              const float pamax = esimd::hmax<float>(esimd::abs(pv));
              if (pamax > 0.f) {
                p_sc[hh] = pamax * (1.f / 127.f);
                const float invp = esimd::div_ieee(127.f, pamax);
                esimd::simd<float, 32> pq = esimd::rnde<float, 32>(pv * invp);
                pq = esimd::max(esimd::min(pq, 127.f), -127.f);
                P_i8.template select<32, 1>(hh * 32) = esimd::simd<int8_t, 32>(pq);
              }
            }
          }

          // 3. P @ V via 4x s8x8 DPAS
          esimd::simd<int8_t, kDB * 512> Vb_i8(0);
          if (n_valid == 32) {
#pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
              const int tk0 = k4 * 4;
              const size_t tp0 = base_off + static_cast<size_t>(idx[tk0 + 0]);
              const size_t tp1 = base_off + static_cast<size_t>(idx[tk0 + 1]);
              const size_t tp2 = base_off + static_cast<size_t>(idx[tk0 + 2]);
              const size_t tp3 = base_off + static_cast<size_t>(idx[tk0 + 3]);
              esimd::simd<int8_t, 64> v0 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + tp0 * 128u + w_byte));
              esimd::simd<int8_t, 64> v1 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + tp1 * 128u + w_byte));
              esimd::simd<int8_t, 64> v2 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + tp2 * 128u + w_byte));
              esimd::simd<int8_t, 64> v3 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + tp3 * 128u + w_byte));
#pragma unroll
              for (int db = 0; db < kDB; ++db) {
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 0) = v0.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 1) = v1.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 2) = v2.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 3) = v3.template select<16, 1>(db * 16);
              }
            }
          } else {
#pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
              const int tk0 = k4 * 4;
              esimd::simd<int8_t, 64> v0(0), v1(0), v2(0), v3(0);
              if (tk0 + 0 < n_valid) v0 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + (base_off + static_cast<size_t>(idx[tk0 + 0])) * 128u + w_byte));
              if (tk0 + 1 < n_valid) v1 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + (base_off + static_cast<size_t>(idx[tk0 + 1])) * 128u + w_byte));
              if (tk0 + 2 < n_valid) v2 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + (base_off + static_cast<size_t>(idx[tk0 + 2])) * 128u + w_byte));
              if (tk0 + 3 < n_valid) v3 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + (base_off + static_cast<size_t>(idx[tk0 + 3])) * 128u + w_byte));
#pragma unroll
              for (int db = 0; db < kDB; ++db) {
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 0) = v0.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 1) = v1.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 2) = v2.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 3) = v3.template select<16, 1>(db * 16);
              }
            }
          }
#pragma unroll
          for (int db = 0; db < kDB; ++db) {
            esimd::simd<int32_t, 128> oc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                esimd::simd<int32_t, 128>(0), Vb_i8.template select<512, 1>(db * 512).read(), P_i8);
#pragma unroll
            for (int hh = 0; hh < 8; ++hh)
              O.template select<16, 1>(db * 128 + hh * 16) +=
                  esimd::simd<float, 16>(oc.template select<16, 1>(hh * 16)) * float(p_sc[hh]);
          }
        }

#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
          if (hh >= h_cnt) break;
          esimd::simd<float, kDPT> oh;
#pragma unroll
          for (int db = 0; db < kDB; ++db)
            oh.template select<16, 1>(db * 16) = O.template select<16, 1>(db * 128 + hh * 16);
          const int head_idx = row * lh + h0 + hh;
          if (nsplit == 1) {
            const float inv_l = (float(l_state[hh]) > 0.f) ? (1.0f / float(l_state[hh])) : 0.f;
            esimd::block_store<bf16, kDPT>(result_bf16 + static_cast<size_t>(head_idx) * kDsaDim + d0,
                                           esimd::simd<bf16, kDPT>(oh * inv_l));
          } else {
            float *part = partials + static_cast<size_t>(head_idx * nsplit + sp) * kDsaPartial;
            esimd::block_store<float, kDPT>(part + d0, oh);
            if (w == 0) {
              part[kDsaDim] = float(m_state[hh]) * 0.6931471805599453f;
              part[kDsaDim + 1] = float(l_state[hh]);
            }
          }
        }
      });

  if (nsplit == 1) return;

  q.parallel_for<NemoAttendI4DecS8RedK>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * static_cast<size_t>(lh) * 4u, 4u),
      [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int head_idx = static_cast<int>(it.get_group(0));
        const int w = static_cast<int>(it.get_local_id(0));
        const int d0 = w * 64;
        const float *pbase = partials + static_cast<size_t>(head_idx) * static_cast<size_t>(nsplit) * kDsaPartial;
        float maximum = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < nsplit; ++s) {
          const float *ps = pbase + static_cast<size_t>(s) * kDsaPartial;
          if (ps[kDsaDim + 1] > 0.f && ps[kDsaDim] > maximum)
            maximum = ps[kDsaDim];
        }
        esimd::simd<float, 64> sum(0.f);
        float denom = 0.f;
        for (int s = 0; s < nsplit; ++s) {
          const float *ps = pbase + static_cast<size_t>(s) * kDsaPartial;
          const float ls = ps[kDsaDim + 1];
          if (ls > 0.f) {
            const float a = esimd::exp(esimd::simd<float, 1>(ps[kDsaDim] - maximum))[0];
            sum += a * esimd::block_load<float, 64>(ps + d0);
            denom += a * ls;
          }
        }
        const float inv = (denom > 0.f) ? (1.0f / denom) : 0.f;
        esimd::block_store<bf16, 64>(result_bf16 + static_cast<size_t>(head_idx) * kDsaDim + d0,
                                     esimd::simd<bf16, 64>(sum * inv));
      });
}

// Graph-Safe 128-GRF ESIMD XMX FP8 Indexer for Decode/Verify (rows = 1..16, supports pos_d + tree_mask_d).
// Loads each 16-key FP8 tile ONCE across all rows (8x-16x less DRAM reads than scalar k_index_scores_fp8_d!).
void index_scores_fp8_dec_128(sycl::queue &q, const float *query, const uint8_t *keys, const float *weights,
                              uint32_t *ranks, const int32_t *pos_d, int pos_imm, int bucket_max, int rows,
                              int stride, const uint32_t *tree_mask_d, int row_off) {
  if (rows <= 0 || rows > 16)
    return;
  constexpr int kKBlock = 256;
  constexpr int kThreads = 8;
  const int max_tok_grid = pos_d ? bucket_max : (pos_imm + row_off + rows);
  const int n_kblocks = (max_tok_grid + kKBlock - 1) / kKBlock;
  if (n_kblocks <= 0)
    return;

  q.parallel_for<NemoIdxFp8Dec128K>(
      sycl::nd_range<1>(static_cast<size_t>(n_kblocks) * kThreads, kThreads),
      [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr uint32_t kSlmRaw = 0;
        constexpr uint32_t kSlmVnni = 4096;
        esimd::slm_init<8192>();

        const int kb_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int pos = pos_d ? *pos_d : pos_imm;
        const int max_tok = pos + row_off + rows;
        const int t_blk = kb_id * kKBlock;
        if (t_blk >= max_tok)
          return;

        // 8 threads x 2 rows/thread = up to 16 rows (only Q0h = 32 GRFs, 8 DPAS per 16 keys!)
        const int r0 = tid;
        const int r1 = tid + 8;
        esimd::simd<bf16, 8 * 128> Q0h(bf16(0.f));
        esimd::simd<float, 8> Wreg(0.f);
#pragma unroll
        for (int slot = 0; slot < 2; ++slot) {
          const int rc = (slot == 0) ? r0 : r1;
          if (rc < rows) {
            const float *wp = weights + static_cast<size_t>(rc) * kIdxHeads;
            Wreg.template select<4, 1>(slot * 4) = esimd::block_load<float, 4>(wp);
#pragma unroll
            for (int hh = 0; hh < kIdxHeads; ++hh) {
              const float *qp = query + (static_cast<size_t>(rc) * kIdxHeads + hh) * kIdxDim;
              esimd::simd<bf16, kIdxDim> qbh;
              qbh.template select<64, 1>(0) = esimd::simd<bf16, 64>(esimd::block_load<float, 64>(qp));
              qbh.template select<64, 1>(64) = esimd::simd<bf16, 64>(esimd::block_load<float, 64>(qp + 64));
#pragma unroll
              for (int kb = 0; kb < 8; ++kb)
                Q0h.template select<16, 1>(kb * 128 + (slot * kIdxHeads + hh) * 16) = qbh.template select<16, 1>(kb * 16);
            }
          }
        }

        const esimd::simd<int32_t, 16> lane_i(0, 1);
        const esimd::simd<uint32_t, 16> scatter_off(0u, 4u);

        for (int ks = 0; ks < 16; ++ks) {
          const int t0 = t_blk + ks * 16;
          if (t0 >= max_tok)
            break;

#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const int tk = t0 + tid * 2 + kk;
            esimd::simd<bf16, kIdxDim> kbv(bf16(0.f));
            if (tk < max_tok) {
              const auto raw = esimd::block_load<uint8_t, kIdxDim>(keys + static_cast<size_t>(tk) * kIdxDim);
              kbv = fp8_e4m3_to_bf16_vec<kIdxDim>(raw);
            }
            sst<bf16, kIdxDim>(kSlmRaw + static_cast<uint32_t>((tid * 2 + kk) * kIdxDim * 2), kbv);
          }
          esimd::barrier();

          {
            esimd::simd<uint32_t, 128> vnni;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
              const auto row_u32 =
                  esimd::slm_block_load<uint32_t, 8>(kSlmRaw + static_cast<uint32_t>(n * 256 + tid * 32));
              vnni.template select<8, 16>(n) = row_u32;
            }
            sst<uint32_t, 128>(kSlmVnni + static_cast<uint32_t>(tid * 512), vnni);
          }
          esimd::barrier();

          if (r0 < rows) {
            esimd::simd<float, 128> acc0(0.f);
#pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
              const esimd::simd<bf16, 256> B = sld<bf16, 256>(kSlmVnni + static_cast<uint32_t>(kb * 512));
              acc0 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc0, B, Q0h.template select<128, 1>(kb * 128).read());
            }

#pragma unroll
            for (int slot = 0; slot < 2; ++slot) {
              const int r = (slot == 0) ? r0 : r1;
              if (r >= rows) continue;
              const int tr = r + row_off;
              const int count = pos + tr + 1;
              if (t0 >= count) continue;
              const int bo = slot * 64;
              esimd::simd<float, 16> s =
                  esimd::max<float, 16>(acc0.template select<16, 1>(bo + 0), 0.f) * float(Wreg[slot * 4 + 0]) +
                  esimd::max<float, 16>(acc0.template select<16, 1>(bo + 16), 0.f) * float(Wreg[slot * 4 + 1]) +
                  esimd::max<float, 16>(acc0.template select<16, 1>(bo + 32), 0.f) * float(Wreg[slot * 4 + 2]) +
                  esimd::max<float, 16>(acc0.template select<16, 1>(bo + 48), 0.f) * float(Wreg[slot * 4 + 3]);

              esimd::simd<uint32_t, 16> bits = s.template bit_cast_view<uint32_t>().read();
              bits.merge(esimd::simd<uint32_t, 16>(0u), s == 0.f);
              esimd::simd<uint32_t, 16> rank = bits ^ 0x80000000u;
              rank.merge(~bits, (bits >> 31) != 0u);

              if (tree_mask_d && (t0 + 16 > pos)) {
                const uint32_t tmask = tree_mask_d[tr];
#pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                  const int tk = t0 + kk;
                  if (tk >= pos && tk < count && (((tmask >> (tk - pos)) & 1u) == 0u))
                    rank[kk] = 0u;
                }
              }

              uint32_t *dst = ranks + static_cast<size_t>(r) * stride + t0;
              if (t0 + 16 <= count) {
                esimd::block_store<uint32_t, 16>(dst, rank);
              } else {
                const esimd::simd_mask<16> vm = (t0 + lane_i) < count;
                esimd::scatter<uint32_t, 16>(dst, scatter_off, rank, vm);
              }
            }
          }
          esimd::barrier();
        }
      });
}

}  // namespace xenithium::kernels::nemo_dsa
