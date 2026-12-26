// Xenithium · moe_rows' W4A16 gate_up and down, and the W4A8 block pair at 160 or 320 columns per card. Their own TU because
// they need 256 GRF (gate_up spills at 128): built in xenithium_kernels_xl (-doubleGRF). gate_up is one item for both
// projections, down two tiles per item.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md):
// the W8 blocks (int8-row experts, MoeWFmt::w8r1).
#include <algorithm>
#include <functional>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/tile/w4_tile.hpp"
#include "xenithium/kernels/tile/w4_widen.hpp"
#include "xenithium/kernels/tile/w4a8_tile.hpp"
#include "moe/w8_swiglu.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = moe_bf16;

constexpr int kW = 16;
constexpr int kGroup = 128;
constexpr int kSeg = kMoeSegRows;

class MrGateUpBoth;
template <int PK>
class MrDown2;

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}

// ---- 4: gate_up -> h --------------------------------------------------------------------------------
// One item per (segment, tile) computing both the gate and the up tile, so each x row is loaded
// once per group for both.
sycl::event gate_up_both(sycl::queue &q, const MoeShape &s, int max_segs, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int H = s.hidden, I = s.inter_local(), tiles_i = I / kW, G = H / kGroup;
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n, *row = sc.row;
  bf16 *hbuf = sc.h;
  const size_t items = static_cast<size_t>(max_segs) * tiles_i;
  constexpr int kWg = 4;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrGateUpBoth>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int gid = static_cast<int>(it.get_global_id(0));
      const int sid = gid / tiles_i, j = gid % tiles_i;
      if (sid >= seg_n[0]) return;
      const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
      const int e = sp[0], p0 = sp[1], n = sp[2];
      const uint8_t *blob = blobs[e];
      const uint8_t *codes = blob + lay.gu_codes;
      const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.gu_scales);
      int rr[kSeg];
#pragma unroll
      for (int r = 0; r < kSeg; ++r) rr[r] = row[p0 + (r < n ? r : n - 1)];
      esimd::simd<float, kSeg * kW> ag(0.f), au(0.f);
      const bool two = n > 8;
      for (int g = 0; g < G; ++g) {
        const auto rg = w4::load_block(codes + (static_cast<size_t>(g) * 2 * tiles_i + j) * kW4BlockBytes);
        const auto ru = w4::load_block(codes + (static_cast<size_t>(g) * 2 * tiles_i + tiles_i + j) * kW4BlockBytes);
        const esimd::simd<float, kW> sg = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * I + j * kW);
        const esimd::simd<float, kW> su = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * I + (tiles_i + j) * kW);
        esimd::simd<bf16, 8 * kGroup> ah0, ah1;
#pragma unroll
        for (int r = 0; r < 8; ++r) ah0.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(x + static_cast<size_t>(rr[r]) * H + g * kGroup);
        if (two)
#pragma unroll
          for (int r = 0; r < 8; ++r) ah1.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(x + static_cast<size_t>(rr[8 + r]) * H + g * kGroup);
        esimd::simd<float, 8 * kW> gg0(0.f), gu0(0.f), gg1(0.f), gu1(0.f);
#pragma unroll
        for (int jc = 0; jc < w4::kCalls; ++jc) {
          const esimd::simd<bf16, 2 * w4::kCallBytes> bg = w4::s4_call_codes(rg, jc), bu = w4::s4_call_codes(ru, jc);
          esimd::simd<bf16, 8 * w4::kKPerCall> at;
#pragma unroll
          for (int r = 0; r < 8; ++r) at.template select<w4::kKPerCall, 1>(r * w4::kKPerCall) = ah0.template select<w4::kKPerCall, 1>(r * kGroup + jc * w4::kKPerCall);
          gg0 = xmx::dpas<8, 8, float, float, bf16, bf16>(gg0, bg, at);
          gu0 = xmx::dpas<8, 8, float, float, bf16, bf16>(gu0, bu, at);
          if (two) {
#pragma unroll
            for (int r = 0; r < 8; ++r) at.template select<w4::kKPerCall, 1>(r * w4::kKPerCall) = ah1.template select<w4::kKPerCall, 1>(r * kGroup + jc * w4::kKPerCall);
            gg1 = xmx::dpas<8, 8, float, float, bf16, bf16>(gg1, bg, at);
            gu1 = xmx::dpas<8, 8, float, float, bf16, bf16>(gu1, bu, at);
          }
        }
        esimd::simd<float, 8 * kW> t = ag.template select<8 * kW, 1>(0);
        w4::apply_scale<8>(t, gg0, sg);
        ag.template select<8 * kW, 1>(0) = t;
        t = au.template select<8 * kW, 1>(0);
        w4::apply_scale<8>(t, gu0, su);
        au.template select<8 * kW, 1>(0) = t;
        if (two) {
          t = ag.template select<8 * kW, 1>(8 * kW);
          w4::apply_scale<8>(t, gg1, sg);
          ag.template select<8 * kW, 1>(8 * kW) = t;
          t = au.template select<8 * kW, 1>(8 * kW);
          w4::apply_scale<8>(t, gu1, su);
          au.template select<8 * kW, 1>(8 * kW) = t;
        }
      }
      const esimd::simd<float, kSeg * kW> gb = esimd::simd<bf16, kSeg * kW>(ag);
      const esimd::simd<float, kSeg * kW> ub = esimd::simd<bf16, kSeg * kW>(au);
      esimd::simd<bf16, kSeg * kW> hv = gb * sigmoid_v<kSeg * kW>(gb) * ub;
#pragma unroll
      for (int r = 0; r < kSeg; ++r) {
        if (r >= n) break;
        const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
        v.copy_to(hbuf + static_cast<size_t>(p0 + r) * I + j * kW);
      }
    });
  });
}

// moe_rows' W4A16 down with one item per (segment, two adjacent 16-column tiles): each h row is
// loaded once per 64-k half group for both tiles (the one-tile kernel in moe_rows.cpp loads it per tile), the second 8-row
// half skipped on <= 8-row segments. Each tile's DPAS chain is the one-tile kernel's: the same bits.
// PK: the TP blob's down piece (moe_tp_piece): 64-k halves, or 32-k quarters at TP4's 160 columns per card.
template <int PK>
sycl::event down2(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  constexpr int kPB = PK * kW4BlockBytes / kGroup, PG = kGroup / PK, kCB = w4::kCallBytes, kKC = w4::kKPerCall;
  const int H = s.hidden, I = s.inter_local(), tiles = H / kW, pairs = tiles / 2, NP = I / PK;
  const int pg0 = s.card * NP;
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n;
  const bf16 *hbuf = sc.h;
  bf16 *y = sc.y;
  constexpr int kWg = 8;
  const size_t items = static_cast<size_t>(max_segs) * pairs;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrDown2<PK>>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int gid = static_cast<int>(it.get_global_id(0));
      const int sid = gid / pairs, t0 = (gid % pairs) * 2;
      if (sid >= seg_n[0]) return;
      const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
      const int e = sp[0], p0 = sp[1], n = sp[2];
      const uint8_t *blob = blobs[e];
      const uint8_t *codes = blob + lay.dn_codes;
      const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.dn_scales);
      esimd::simd<float, kSeg * kW> acc0(0.f), acc1(0.f);
      const int halves = n > 8 ? 2 : 1;
      for (int g = 0; g < NP; ++g) {
        esimd::simd<uint8_t, kPB> raw0 = esimd::block_load<uint8_t, kPB>(codes + (static_cast<size_t>(g) * tiles + t0) * kPB);
        esimd::simd<uint8_t, kPB> raw1 = esimd::block_load<uint8_t, kPB>(codes + (static_cast<size_t>(g) * tiles + t0 + 1) * kPB);
        const int srow = (pg0 + g) / PG - pg0 / PG;
        const esimd::simd<float, kW> sc0 = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(srow) * H + t0 * kW);
        const esimd::simd<float, kW> sc1 = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(srow) * H + (t0 + 1) * kW);
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
          if (hb >= halves) break;
          esimd::simd<bf16, 8 * PK> a;
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int rr = hb * 8 + r < n ? hb * 8 + r : n - 1;
            a.template select<PK, 1>(r * PK) = esimd::block_load<bf16, PK>(hbuf + static_cast<size_t>(p0 + rr) * I + g * PK);
          }
          esimd::simd<float, 8 * kW> s0(0.f), s1(0.f);
#pragma unroll
          for (int jc = 0; jc < PK / kKC; ++jc) {
            esimd::simd<bf16, 8 * kKC> at;
#pragma unroll
            for (int r = 0; r < 8; ++r) at.template select<kKC, 1>(r * kKC) = a.template select<kKC, 1>(r * PK + jc * kKC);
#pragma unroll
            for (int tt = 0; tt < 2; ++tt) {
              esimd::simd<uint8_t, kCB> bytes;
              if (tt) bytes = raw1.template select<kCB, 1>(jc * kCB);
              else bytes = raw0.template select<kCB, 1>(jc * kCB);
              const esimd::simd<int16_t, kCB> lo = esimd::simd<int16_t, kCB>(bytes & 15) - kW4Zero;
              const esimd::simd<int16_t, kCB> hi = esimd::simd<int16_t, kCB>(bytes >> 4) - kW4Zero;
              esimd::simd<bf16, 2 * kCB> b;
              b.template select<kCB, 2>(0) = esimd::simd<float, kCB>(lo);
              b.template select<kCB, 2>(1) = esimd::simd<float, kCB>(hi);
              if (tt) s1 = xmx::dpas<8, 8, float, float, bf16, bf16>(s1, b, at);
              else s0 = xmx::dpas<8, 8, float, float, bf16, bf16>(s0, b, at);
            }
          }
          esimd::simd<float, 8 * kW> ac = acc0.template select<8 * kW, 1>(hb * 8 * kW);
          w4::apply_scale<8>(ac, s0, sc0);
          acc0.template select<8 * kW, 1>(hb * 8 * kW) = ac;
          ac = acc1.template select<8 * kW, 1>(hb * 8 * kW);
          w4::apply_scale<8>(ac, s1, sc1);
          acc1.template select<8 * kW, 1>(hb * 8 * kW) = ac;
        }
      }
      constexpr auto hint = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<32>};
#pragma unroll
      for (int r = 0; r < kSeg; ++r) {
        if (r >= n) break;
        esimd::simd<bf16, 2 * kW> v;
        v.template select<kW, 1>(0) = acc0.template select<kW, 1>(r * kW);
        v.template select<kW, 1>(kW) = acc1.template select<kW, 1>(r * kW);
        esimd::block_store<bf16, 2 * kW>(y + static_cast<size_t>(p0 + r) * H + t0 * kW, v, hint);  // y in bf16
      }
    });
  });
}


// ---- a work-group per block of <= kMoeBlkRows list rows of one expert ------------------------------------------------
//
// The int4 codes widen by w4::widen_call (tile/w4_widen.hpp): the gate|up codes from the s4 order, the down codes from
// the nibble order.
inline constexpr float kW4Bias = -(128.f + kW4Zero);  // BIAS: the operand is (q - 8) + 136

// gate_up: TI threads (one per 16-column tile pair of this card's gate and up columns). Per KG 128-k groups the block's
// x rows are staged once in SLM (double-buffered, so one barrier per KG groups) as the DPAS A tiles [call][8-row
// block][8][16]: one call's tiles of every block load in one message. Each thread loads its two int4 tiles per group,
// widens each call's codes once and runs NRB 8-row blocks x (gate, up) independent DPAS chains. NRB (the block's 8-row
// blocks) is a compile-time count, one body per count, so no branch splits a group's DPAS and the compiler overlaps
// loads, widens and DPAS of neighbouring calls. Each (row, column) keeps gate_up_both's chain - per group the eight
// dpas<8, 8> calls in k order, w4:apply_scale with the group's fp16 scale, bf16 g and u, the same swiglu - so h has the
// same bits (BIAS false). BIAS: the stager also writes each row's group sum beside the tiles, the chain start.
inline constexpr int kGuABytes = kMoeBlkRows * kGroup * 2;

template <bool BIAS>
inline constexpr int kGuSlot = kGuABytes + (BIAS ? kMoeBlkRows * 4 : 0);  // one group's A tiles (+ the rows' sums)

template <int TI, int NRB, bool BIAS, int KG>
inline void gate_up_blk_body(int j, int n, int p0, int H, int I, int G, const uint8_t *codes, const sycl::half *scales, const int32_t *row,
                             const bf16 *x, bf16 *hbuf) SYCL_ESIMD_FUNCTION {
  constexpr int R = NRB * 8, kMine = (R + TI - 1) / TI, kTile = 8 * w4::kKPerCall, kSlot = kGuSlot<BIAS>;
  int rr[kMine];  // this thread's staged rows r = j, j + TI... below R (past n: the last row)
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    const int r = j + i * TI;
    rr[i] = r < R ? row[p0 + (r < n ? r : n - 1)] : -1;
  }
  auto stage = [&](int g, int slot) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int i = 0; i < kMine; ++i) {
      const int r = j + i * TI;
      if (rr[i] < 0) break;
      esimd::simd<bf16, kGroup> a = esimd::block_load<bf16, kGroup>(x + static_cast<size_t>(rr[i]) * H + g * kGroup);
      const int rb = r / 8, rl = r % 8;
#pragma unroll
      for (int jc = 0; jc < w4::kCalls; ++jc)
        esimd::slm_block_store<bf16, w4::kKPerCall>(static_cast<uint32_t>(slot * kSlot + (((jc * NRB + rb) * 8 + rl) * w4::kKPerCall) * 2),
                                                     a.template select<w4::kKPerCall, 1>(jc * w4::kKPerCall));
      if constexpr (BIAS)
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(slot * kSlot + kGuABytes + r * 4), esimd::reduce<float>(esimd::simd<float, kGroup>(a), std::plus<>()));
    }
  };
  esimd::simd<float, R * kW> ag(0.f), au(0.f);
#pragma unroll
  for (int gi = 0; gi < KG; ++gi) stage(gi, gi);
  esimd::barrier();
  for (int g = 0; g < G; ++g) {
    if (g % KG == 0 && g + KG < G)  // the next KG groups into the other half of the slots
#pragma unroll
      for (int gi = 0; gi < KG; ++gi) stage(g + KG + gi, ((g / KG + 1) & 1) * KG + gi);
    auto rg = w4::load_block(codes + (static_cast<size_t>(g) * 2 * TI + j) * kW4BlockBytes);
    auto ru = w4::load_block(codes + (static_cast<size_t>(g) * 2 * TI + TI + j) * kW4BlockBytes);
    const esimd::simd<float, kW> sg = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * I + j * kW);
    const esimd::simd<float, kW> su = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * I + (TI + j) * kW);
    const uint32_t base = static_cast<uint32_t>((((g / KG) & 1) * KG + g % KG) * kSlot);
    esimd::simd<float, R * kW> pg(0.f), pu(0.f);
    if constexpr (BIAS) {
#pragma unroll
      for (int rb = 0; rb < NRB; ++rb) {
        const esimd::simd<float, 8> sb = esimd::slm_block_load<float, 8>(base + kGuABytes + rb * 32) * kW4Bias;
#pragma unroll
        for (int r = 0; r < 8; ++r) pg.template select<kW, 1>((rb * 8 + r) * kW) = sb[r];
      }
      pu = pg;
    }
#pragma unroll
    for (int jc = 0; jc < w4::kCalls; ++jc) {
      const esimd::simd<bf16, 2 * w4::kCallBytes> bg = w4::widen_call<BIAS, w4::CodeOrder::s4>(rg.template select<w4::kCallBytes, 1>(jc * w4::kCallBytes));
      const esimd::simd<bf16, 2 * w4::kCallBytes> bu = w4::widen_call<BIAS, w4::CodeOrder::s4>(ru.template select<w4::kCallBytes, 1>(jc * w4::kCallBytes));
      esimd::simd<bf16, NRB * kTile> at = esimd::slm_block_load<bf16, NRB * kTile>(base + static_cast<uint32_t>(jc * NRB * kTile * 2));
#pragma unroll
      for (int rb = 0; rb < NRB; ++rb) {
        esimd::simd<float, 8 * kW> c = pg.template select<8 * kW, 1>(rb * 8 * kW);
        c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, bg, at.template select<kTile, 1>(rb * kTile).read());
        pg.template select<8 * kW, 1>(rb * 8 * kW) = c;
        esimd::simd<float, 8 * kW> d = pu.template select<8 * kW, 1>(rb * 8 * kW);
        d = xmx::dpas<8, 8, float, float, bf16, bf16>(d, bu, at.template select<kTile, 1>(rb * kTile).read());
        pu.template select<8 * kW, 1>(rb * 8 * kW) = d;
      }
    }
#pragma unroll
    for (int rb = 0; rb < NRB; ++rb) {
      esimd::simd<float, 8 * kW> t = ag.template select<8 * kW, 1>(rb * 8 * kW);
      w4::apply_scale<8>(t, pg.template select<8 * kW, 1>(rb * 8 * kW), sg);
      ag.template select<8 * kW, 1>(rb * 8 * kW) = t;
      t = au.template select<8 * kW, 1>(rb * 8 * kW);
      w4::apply_scale<8>(t, pu.template select<8 * kW, 1>(rb * 8 * kW), su);
      au.template select<8 * kW, 1>(rb * 8 * kW) = t;
    }
    if ((g + 1) % KG == 0) esimd::barrier();  // these KG groups' SLM reads are done and the next KG are staged
  }
#pragma unroll
  for (int rb = 0; rb < NRB; ++rb) {
    const esimd::simd<float, 8 * kW> gb = esimd::simd<bf16, 8 * kW>(ag.template select<8 * kW, 1>(rb * 8 * kW));
    const esimd::simd<float, 8 * kW> ub = esimd::simd<bf16, 8 * kW>(au.template select<8 * kW, 1>(rb * 8 * kW));
    esimd::simd<bf16, 8 * kW> hv = gb * sigmoid_v<8 * kW>(gb) * ub;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (rb * 8 + r >= n) break;
      const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
      v.copy_to(hbuf + static_cast<size_t>(p0 + rb * 8 + r) * I + j * kW);
    }
  }
}

template <int TI, bool BIAS, int KG>
class MrGateUpBlkT;
template <int TI, bool BIAS, int KG>
sycl::event gate_up_blk(sycl::queue &q, const MoeShape &s, int max_blks, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int H = s.hidden, I = s.inter_local(), G = H / kGroup;
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n, *row = sc.row;
  bf16 *hbuf = sc.h;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrGateUpBlkT<TI, BIAS, KG>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * TI, TI), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<2 * KG * kGuSlot<BIAS>>();
      const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
      if (b >= blk_n[0]) return;  // the whole work-group
      const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
      const int e = bp[0], p0 = bp[1], n = bp[2];
      const uint8_t *blob = blobs[e];
      const uint8_t *codes = blob + lay.gu_codes;
      const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.gu_scales);
      switch ((n + 7) / 8) {  // uniform over the work-group
        case 1: gate_up_blk_body<TI, 1, BIAS, KG>(j, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
        case 2: gate_up_blk_body<TI, 2, BIAS, KG>(j, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
        case 3: gate_up_blk_body<TI, 3, BIAS, KG>(j, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
        default: gate_up_blk_body<TI, 4, BIAS, KG>(j, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
      }
    });
  });
}

// Two groups per barrier when the groups pair up (four lost: 64 KB of SLM per work-group cost cores' occupancy).
template <bool BIAS>
sycl::event gate_up_blk_ti(sycl::queue &q, const MoeShape &s, int max_blks, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  const bool two = (s.hidden / kGroup) % 2 == 0;
  switch (s.inter_local() / kW) {
    case 8: return two ? gate_up_blk<8, BIAS, 2>(q, s, max_blks, x, w, sc) : gate_up_blk<8, BIAS, 1>(q, s, max_blks, x, w, sc);
    case 10: return two ? gate_up_blk<10, BIAS, 2>(q, s, max_blks, x, w, sc) : gate_up_blk<10, BIAS, 1>(q, s, max_blks, x, w, sc);
    case 16: return two ? gate_up_blk<16, BIAS, 2>(q, s, max_blks, x, w, sc) : gate_up_blk<16, BIAS, 1>(q, s, max_blks, x, w, sc);
    case 20: return two ? gate_up_blk<20, BIAS, 2>(q, s, max_blks, x, w, sc) : gate_up_blk<20, BIAS, 1>(q, s, max_blks, x, w, sc);
    case 32: return two ? gate_up_blk<32, BIAS, 2>(q, s, max_blks, x, w, sc) : gate_up_blk<32, BIAS, 1>(q, s, max_blks, x, w, sc);  // one card, 512 columns (Qwen4-35B-A3B)
    default: throw std::invalid_argument("moe_rows_gate_up_blk: tile pairs per card");
  }
}

// down: 16 threads per block. The block's h rows (NRB x 8 x this card's k, bf16) are staged once in SLM as the DPAS A
// tiles [k piece][call][8-row block][8][16]; each thread walks the output tile pairs p = j, j + 16... and runs, per pair,
// two tiles x NRB 8-row blocks of independent DPAS chains, each call's codes widened once for the blocks and the next
// piece's codes loading meanwhile. Each (row, column) keeps down2's chain (per k piece: its calls from zero,
// w4:apply_scale with the piece's group scale) and its bf16 store: the same bits. NPMAX: the most k pieces per card
// (NP = I / PK at run time).
template <int PK, int NPMAX, int NRB>
inline void down_blk_body(int j, int n, int p0, int H, int I, int NP, int pg0, const uint8_t *codes, const sycl::half *scales, const bf16 *hbuf,
                          bf16 *y) SYCL_ESIMD_FUNCTION {
  constexpr int kPB = PK * kW4BlockBytes / kGroup, PG = kGroup / PK, kCB = w4::kCallBytes, kKC = w4::kKPerCall, kJC = PK / kKC;
  constexpr int R = NRB * 8, T = 16, kTile = 8 * kKC;
  const int tiles = H / kW, pairs = tiles / 2;
  // stage: row r (past n: the last row), piece g, call jc -> [g][jc][rb][rl][16]
  for (int r = j; r < R; r += T) {
    const bf16 *src = hbuf + static_cast<size_t>(p0 + (r < n ? r : n - 1)) * I;
    const int rb = r / 8, rl = r % 8;
    for (int g = 0; g < NP; ++g) {
      esimd::simd<bf16, PK> a = esimd::block_load<bf16, PK>(src + g * PK);
#pragma unroll
      for (int jc = 0; jc < kJC; ++jc)
        esimd::slm_block_store<bf16, kKC>(static_cast<uint32_t>((((g * kJC + jc) * NRB + rb) * 8 + rl) * kKC * 2), a.template select<kKC, 1>(jc * kKC));
    }
  }
  esimd::barrier();
  constexpr auto hint = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<32>};
  for (int pr = j; pr < pairs; pr += T) {
    const int t0 = pr * 2;
    esimd::simd<float, R * kW> acc0(0.f), acc1(0.f);
    esimd::simd<uint8_t, kPB> nx0 = esimd::block_load<uint8_t, kPB>(codes + static_cast<size_t>(t0) * kPB);
    esimd::simd<uint8_t, kPB> nx1 = esimd::block_load<uint8_t, kPB>(codes + static_cast<size_t>(t0 + 1) * kPB);
    for (int g = 0; g < NP; ++g) {
      esimd::simd<uint8_t, kPB> raw0 = nx0, raw1 = nx1;
      if (g + 1 < NP) {  // the next piece's codes
        nx0 = esimd::block_load<uint8_t, kPB>(codes + (static_cast<size_t>(g + 1) * tiles + t0) * kPB);
        nx1 = esimd::block_load<uint8_t, kPB>(codes + (static_cast<size_t>(g + 1) * tiles + t0 + 1) * kPB);
      }
      const int srow = (pg0 + g) / PG - pg0 / PG;
      const esimd::simd<float, kW> sc0 = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(srow) * H + t0 * kW);
      const esimd::simd<float, kW> sc1 = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(srow) * H + (t0 + 1) * kW);
      esimd::simd<float, R * kW> s0(0.f), s1(0.f);
#pragma unroll
      for (int jc = 0; jc < kJC; ++jc) {
        const esimd::simd<bf16, 2 * kCB> bb0 = w4::widen_call<false>(raw0.template select<kCB, 1>(jc * kCB));
        const esimd::simd<bf16, 2 * kCB> bb1 = w4::widen_call<false>(raw1.template select<kCB, 1>(jc * kCB));
        esimd::simd<bf16, NRB * kTile> at = esimd::slm_block_load<bf16, NRB * kTile>(static_cast<uint32_t>(((g * kJC + jc) * NRB) * kTile * 2));
#pragma unroll
        for (int rb = 0; rb < NRB; ++rb) {
          esimd::simd<float, 8 * kW> c = s0.template select<8 * kW, 1>(rb * 8 * kW);
          c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, bb0, at.template select<kTile, 1>(rb * kTile).read());
          s0.template select<8 * kW, 1>(rb * 8 * kW) = c;
          esimd::simd<float, 8 * kW> d = s1.template select<8 * kW, 1>(rb * 8 * kW);
          d = xmx::dpas<8, 8, float, float, bf16, bf16>(d, bb1, at.template select<kTile, 1>(rb * kTile).read());
          s1.template select<8 * kW, 1>(rb * 8 * kW) = d;
        }
      }
#pragma unroll
      for (int rb = 0; rb < NRB; ++rb) {
        esimd::simd<float, 8 * kW> ac = acc0.template select<8 * kW, 1>(rb * 8 * kW);
        w4::apply_scale<8>(ac, s0.template select<8 * kW, 1>(rb * 8 * kW), sc0);
        acc0.template select<8 * kW, 1>(rb * 8 * kW) = ac;
        ac = acc1.template select<8 * kW, 1>(rb * 8 * kW);
        w4::apply_scale<8>(ac, s1.template select<8 * kW, 1>(rb * 8 * kW), sc1);
        acc1.template select<8 * kW, 1>(rb * 8 * kW) = ac;
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r >= n) break;
      esimd::simd<bf16, 2 * kW> v;
      v.template select<kW, 1>(0) = acc0.template select<kW, 1>(r * kW);
      v.template select<kW, 1>(kW) = acc1.template select<kW, 1>(r * kW);
      esimd::block_store<bf16, 2 * kW>(y + static_cast<size_t>(p0 + r) * H + t0 * kW, v, hint);  // y in bf16
    }
  }
}

template <int PK, int NPMAX>
class MrDownBlk;
template <int PK, int NPMAX>
sycl::event down_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc) {
  constexpr int T = 16;
  constexpr int kABytes = kMoeBlkRows * PK * NPMAX * 2;
  const int H = s.hidden, I = s.inter_local(), NP = I / PK;
  const int pg0 = s.card * NP;
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n;
  const bf16 *hbuf = sc.h;
  bf16 *y = sc.y;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrDownBlk<PK, NPMAX>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<kABytes>();
      const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
      if (b >= blk_n[0]) return;
      const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
      const int e = bp[0], p0 = bp[1], n = bp[2];
      const uint8_t *blob = blobs[e];
      const uint8_t *codes = blob + lay.dn_codes;
      const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.dn_scales);
      switch ((n + 7) / 8) {  // uniform over the work-group
        case 1: down_blk_body<PK, NPMAX, 1>(j, n, p0, H, I, NP, pg0, codes, scales, hbuf, y); break;
        case 2: down_blk_body<PK, NPMAX, 2>(j, n, p0, H, I, NP, pg0, codes, scales, hbuf, y); break;
        case 3: down_blk_body<PK, NPMAX, 3>(j, n, p0, H, I, NP, pg0, codes, scales, hbuf, y); break;
        default: down_blk_body<PK, NPMAX, 4>(j, n, p0, H, I, NP, pg0, codes, scales, hbuf, y); break;
      }
    });
  });
}


// ---- W4A8 blocks at 160 (TP4) or 320 (TP2) columns per card -------------------------------------------------------
//
// x: int8 rows with one scale per (row, 128-k group) (row_quant_item). h: int8 list rows with one scale per (row,
// segment), a segment = this card's k range cut at the down scales' 128-k group bounds (160 columns: two segments,
// 4 + 1 or 1 + 4 pieces of 32; 320 columns: three, 4 + 4 + 2 or 2 + 4 + 4), so down sums a segment's 32-k pieces in
// int32 and scales once per segment. The int4 codes are not widened: gate_up loads its stored s4 operands as they are
// (pack.hpp w4_blocks_to_s4), down reorders its nibble-order codes per use by w4a8::to_s4 (hidden under its y stores).
constexpr int kK8 = w4a8::kK8, kOp8 = w4a8::kOp8;
constexpr int kSegPieces8 = kGroup / kK8;  // 32-k pieces in a full segment (one 128-k scale group)

// 32-k pieces per card: 5 (160 columns) or 10 (320)
constexpr bool blk8_pieces_ok(int np) { return np == 5 || np == 10; }
// the first segment's pieces on card `card` (the next ones have kSegPieces8 each, the last the rest)
inline int blk8_first_pieces(int I, int card) {
  const int k0 = card * I, e = std::min(k0 + I, (k0 / kGroup + 1) * kGroup);
  return (e - k0) / kK8;
}
// h scale segments per row on a card whose first segment has p1 of np pieces
constexpr int blk8_segments(int np, int p1) { return 1 + (np - p1 + kSegPieces8 - 1) / kSegPieces8; }
inline int blk8_segments_of(int I, int card) { return blk8_segments(I / kK8, blk8_first_pieces(I, card)); }

// gate_up: TI threads, per KG 128-k groups the block's int8 x rows staged as s8 A tiles [call][8-row block][8][32] with
// the rows' group scales; per group an int32 chain of four s8 x s4 calls per (8-row block, projection), then
// acc += float(sum) x (column scale x row scale). The epilogue quantises bf16 h per (row, segment) with
// row_quant_item's rule: each thread's 16-column amax per row meets its segment's through SLM.
inline constexpr int kGu8ABytes = kMoeBlkRows * kGroup;
inline constexpr int kGu8Slot = kGu8ABytes + kMoeBlkRows * 4;

template <int TI, int NRB, int KG>
inline void gate_up8_blk_body(int j, int n, int p0, int H, int I, int G, int k0, int NS, const uint8_t *codes, const sycl::half *scales,
                              const int32_t *row, const int8_t *xq, const float *xs, int8_t *hq, float *hs) SYCL_ESIMD_FUNCTION {
  constexpr int R = NRB * 8, kMine = (R + TI - 1) / TI, kTile = 8 * kK8, kC8 = kGroup / kK8;
  int rr[kMine];
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    const int r = j + i * TI;
    rr[i] = r < R ? row[p0 + (r < n ? r : n - 1)] : -1;
  }
  auto stage = [&](int g, int slot) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int i = 0; i < kMine; ++i) {
      const int r = j + i * TI;
      if (rr[i] < 0) break;
      esimd::simd<int8_t, kGroup> a = esimd::block_load<int8_t, kGroup>(xq + static_cast<size_t>(rr[i]) * H + g * kGroup);
      const int rb = r / 8, rl = r % 8;
#pragma unroll
      for (int jc = 0; jc < kC8; ++jc)
        esimd::slm_block_store<int8_t, kK8>(static_cast<uint32_t>(slot * kGu8Slot + ((jc * NRB + rb) * 8 + rl) * kK8), a.template select<kK8, 1>(jc * kK8));
      esimd::slm_scalar_store<float>(static_cast<uint32_t>(slot * kGu8Slot + kGu8ABytes + r * 4), xs[static_cast<size_t>(rr[i]) * G + g]);
    }
  };
  esimd::simd<float, R * kW> ag(0.f), au(0.f);
#pragma unroll
  for (int gi = 0; gi < KG; ++gi) stage(gi, gi);
  esimd::barrier();
  for (int g = 0; g < G; ++g) {
    if (g % KG == 0 && g + KG < G)
#pragma unroll
      for (int gi = 0; gi < KG; ++gi) stage(g + KG + gi, ((g / KG + 1) & 1) * KG + gi);
    esimd::simd<uint8_t, kW4BlockBytes> bg = w4::load_block(codes + (static_cast<size_t>(g) * 2 * TI + j) * kW4BlockBytes);
    esimd::simd<uint8_t, kW4BlockBytes> bu = w4::load_block(codes + (static_cast<size_t>(g) * 2 * TI + TI + j) * kW4BlockBytes);
    const esimd::simd<float, kW> sg = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * I + j * kW);
    const esimd::simd<float, kW> su = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * I + (TI + j) * kW);
    const uint32_t base = static_cast<uint32_t>((((g / KG) & 1) * KG + g % KG) * kGu8Slot);
    esimd::simd<int32_t, R * kW> pg(0), pu(0);
#pragma unroll
    for (int jc = 0; jc < kC8; ++jc) {
      esimd::simd<uint8_t, NRB * kTile> at = esimd::slm_block_load<uint8_t, NRB * kTile>(base + static_cast<uint32_t>(jc * NRB * kTile));
      const esimd::simd<uint8_t, kOp8> cg = bg.template select<kOp8, 1>(jc * kOp8), cu = bu.template select<kOp8, 1>(jc * kOp8);
#pragma unroll
      for (int rb = 0; rb < NRB; ++rb) {
        const esimd::simd<uint8_t, kTile> a = at.template select<kTile, 1>(rb * kTile);
        esimd::simd<int32_t, 8 * kW> c = pg.template select<8 * kW, 1>(rb * 8 * kW);
        c = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 8 * kW, kOp8, kTile>(c, cg, a);
        pg.template select<8 * kW, 1>(rb * 8 * kW) = c;
        esimd::simd<int32_t, 8 * kW> d = pu.template select<8 * kW, 1>(rb * 8 * kW);
        d = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 8 * kW, kOp8, kTile>(d, cu, a);
        pu.template select<8 * kW, 1>(rb * 8 * kW) = d;
      }
    }
    const esimd::simd<float, R> sa = esimd::slm_block_load<float, R>(base + kGu8ABytes);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      ag.template select<kW, 1>(r * kW) += esimd::simd<float, kW>(pg.template select<kW, 1>(r * kW)) * (sg * static_cast<float>(sa[r]));
      au.template select<kW, 1>(r * kW) += esimd::simd<float, kW>(pu.template select<kW, 1>(r * kW)) * (su * static_cast<float>(sa[r]));
    }
    if ((g + 1) % KG == 0) esimd::barrier();  // the last group ends on one: the SLM is free for the amaxes below
  }
  // bf16 h in place of ag, the rows' 16-column amax to SLM [thread][row]
  esimd::simd<float, R> am;
#pragma unroll
  for (int rb = 0; rb < NRB; ++rb) {
    const esimd::simd<float, 8 * kW> gb = esimd::simd<bf16, 8 * kW>(ag.template select<8 * kW, 1>(rb * 8 * kW));
    const esimd::simd<float, 8 * kW> ub = esimd::simd<bf16, 8 * kW>(au.template select<8 * kW, 1>(rb * 8 * kW));
    const esimd::simd<bf16, 8 * kW> hv = gb * sigmoid_v<8 * kW>(gb) * ub;
    ag.template select<8 * kW, 1>(rb * 8 * kW) = hv;
#pragma unroll
    for (int r = 0; r < 8; ++r) am[rb * 8 + r] = esimd::hmax<float>(esimd::abs(ag.template select<kW, 1>((rb * 8 + r) * kW).read()));
  }
  esimd::slm_block_store<float, R>(static_cast<uint32_t>(j * R * 4), am);
  esimd::barrier();
  const int seg = (k0 + j * kW) / kGroup - k0 / kGroup;
  esimd::simd<float, R> sm(0.f);
#pragma unroll
  for (int t = 0; t < TI; ++t)
    if ((k0 + t * kW) / kGroup - k0 / kGroup == seg) sm = esimd::max(sm, esimd::slm_block_load<float, R>(static_cast<uint32_t>(t * R * 4)));
  esimd::simd<float, R> inv(0.f), sv(0.f);
  const esimd::simd_mask<R> nz = sm > 0.f;
  inv.merge(esimd::div_ieee(esimd::simd<float, R>(127.f), sm), nz);
  sv.merge(esimd::div_ieee(sm, esimd::simd<float, R>(127.f)), nz);
  const bool first = j == 0 || (k0 + (j - 1) * kW) / kGroup - k0 / kGroup != seg;  // writes the segment's scales
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (r >= n) break;
    const esimd::simd<float, kW> t = esimd::rnde<float, kW>(ag.template select<kW, 1>(r * kW) * static_cast<float>(inv[r]));
    const esimd::simd<int8_t, kW> qv = esimd::max(esimd::min(t, 127.f), -127.f);
    esimd::block_store<int8_t, kW>(hq + static_cast<size_t>(p0 + r) * I + j * kW, qv);
    if (first) hs[static_cast<size_t>(p0 + r) * NS + seg] = sv[r];
  }
}

template <int TI, int KG>
class MrGateUp8Blk;
template <int TI, int KG>
sycl::event gate_up8_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int H = s.hidden, I = s.inter_local(), G = H / kGroup, k0 = s.card * I, NS = blk8_segments_of(I, s.card);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n, *row = sc.row;
  const int8_t *xq = sc.xq;
  const float *xs = sc.xs;
  int8_t *hq = sc.hq;
  float *hs = sc.hs;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrGateUp8Blk<TI, KG>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * TI, TI), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<2 * KG * kGu8Slot>();
      const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
      if (b >= blk_n[0]) return;
      const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
      const int e = bp[0], p0 = bp[1], n = bp[2];
      const uint8_t *blob = blobs[e];
      const uint8_t *codes = blob + lay.gu_codes;
      const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.gu_scales);
      switch ((n + 7) / 8) {  // uniform over the work-group
        case 1: gate_up8_blk_body<TI, 1, KG>(j, n, p0, H, I, G, k0, NS, codes, scales, row, xq, xs, hq, hs); break;
        case 2: gate_up8_blk_body<TI, 2, KG>(j, n, p0, H, I, G, k0, NS, codes, scales, row, xq, xs, hq, hs); break;
        case 3: gate_up8_blk_body<TI, 3, KG>(j, n, p0, H, I, G, k0, NS, codes, scales, row, xq, xs, hq, hs); break;
        default: gate_up8_blk_body<TI, 4, KG>(j, n, p0, H, I, G, k0, NS, codes, scales, row, xq, xs, hq, hs); break;
      }
    });
  });
}

// down: 16 threads per block, the block's int8 h rows staged as s8 A tiles [piece][8-row block][8][32] with their
// segment scales; each thread walks the output tile pairs p = j, j + 16..., and per segment runs an int32 chain over
// its 32-k pieces (one s8 x s4 call each) per (tile, 8-row block), then acc += float(sum) x (column scale x row scale).
// NP: 32-k pieces per card (5 or 10); P1: the first segment's pieces (compile time, one body per card's split); PK: the
// blob's k piece (32 at TP4, 64 at TP2: a 64-k piece holds two 32-k pieces back to back in each tile's bytes). Five
// pieces load every piece's codes of the pair at once; ten load a segment's at a time (registers). Bounded by the bf16
// y stores (y is the rows x topk x hidden partials).
template <int NP, int P1, int PK, int NRB>
inline void down8_blk_body(int j, int n, int p0, int H, int I, const uint8_t *codes, const sycl::half *scales, const int8_t *hq, const float *hs,
                           bf16 *y) SYCL_ESIMD_FUNCTION {
  constexpr int NS = blk8_segments(NP, P1), SUB = PK / kK8;
  constexpr int R = NRB * 8, T = 16, kTile = 8 * kK8, kPB = kOp8;
  constexpr int kAllAtOnce = NP <= 5;
  constexpr uint32_t kSOff = kMoeBlkRows * NP * kK8;
  const int tiles = H / kW, pairs = tiles / 2;
  for (int r = j; r < R; r += T) {
    const size_t lr = static_cast<size_t>(p0 + (r < n ? r : n - 1));
    const int rb = r / 8, rl = r % 8;
#pragma unroll
    for (int g = 0; g < NP; ++g)
      esimd::slm_block_store<int8_t, kK8>(static_cast<uint32_t>(((g * NRB + rb) * 8 + rl) * kK8), esimd::block_load<int8_t, kK8>(hq + lr * I + g * kK8));
#pragma unroll
    for (int sg = 0; sg < NS; ++sg) esimd::slm_scalar_store<float>(kSOff + static_cast<uint32_t>((sg * kMoeBlkRows + r) * 4), hs[lr * NS + sg]);
  }
  esimd::barrier();
  esimd::simd<float, NS * R> sa;
#pragma unroll
  for (int sg = 0; sg < NS; ++sg) sa.template select<R, 1>(sg * R) = esimd::slm_block_load<float, R>(kSOff + static_cast<uint32_t>(sg * kMoeBlkRows * 4));
  constexpr auto hint = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<32>};
  const size_t tstride = static_cast<size_t>(SUB) * kPB, pstride = static_cast<size_t>(tiles) * tstride;  // bytes per tile / blob piece
  // the pair's two tiles of 32-k piece g, side by side
  auto load_pair = [&](int t0, int g) SYCL_ESIMD_FUNCTION {
    const uint8_t *p = codes + static_cast<size_t>(g / SUB) * pstride + static_cast<size_t>(t0) * tstride + static_cast<size_t>(g % SUB) * kPB;
    esimd::simd<uint8_t, 2 * kPB> v;
    if constexpr (SUB == 1) {
      v = esimd::block_load<uint8_t, 2 * kPB>(p);
    } else {
      v.template select<kPB, 1>(0) = esimd::block_load<uint8_t, kPB>(p);
      v.template select<kPB, 1>(kPB) = esimd::block_load<uint8_t, kPB>(p + tstride);
    }
    return v;
  };
  constexpr int kRawPieces = kAllAtOnce ? NP : kSegPieces8;
  for (int pr = j; pr < pairs; pr += T) {
    const int t0 = pr * 2;
    esimd::simd<uint8_t, kRawPieces * 2 * kPB> raw;  // per piece the pair's two tiles, contiguous
    if constexpr (kAllAtOnce) {
#pragma unroll
      for (int g = 0; g < NP; ++g) raw.template select<2 * kPB, 1>(g * 2 * kPB) = load_pair(t0, g);
    }
    esimd::simd<float, R * kW> acc0, acc1;
#pragma unroll
    for (int sg = 0; sg < NS; ++sg) {
      const int g0 = sg == 0 ? 0 : P1 + (sg - 1) * kSegPieces8, g1 = sg == 0 ? P1 : std::min(NP, P1 + sg * kSegPieces8);  // its pieces
      if constexpr (!kAllAtOnce) {
#pragma unroll
        for (int g = g0; g < g1; ++g) raw.template select<2 * kPB, 1>((g - g0) * 2 * kPB) = load_pair(t0, g);
      }
      const esimd::simd<float, kW> sc0 = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(sg) * H + t0 * kW);
      const esimd::simd<float, kW> sc1 = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(sg) * H + (t0 + 1) * kW);
      esimd::simd<int32_t, R * kW> s0, s1;
#pragma unroll
      for (int g = g0; g < g1; ++g) {
        const int at_raw = kAllAtOnce ? g : g - g0;
        esimd::simd<uint8_t, 2 * kPB> b = w4a8::to_s4<2>(raw.template select<2 * kPB, 1>(at_raw * 2 * kPB));
        esimd::simd<uint8_t, NRB * kTile> at = esimd::slm_block_load<uint8_t, NRB * kTile>(static_cast<uint32_t>(g * NRB * kTile));
        const esimd::simd<uint8_t, kPB> b0 = b.template select<kPB, 1>(0), b1 = b.template select<kPB, 1>(kPB);
        const bool first = g == g0;
#pragma unroll
        for (int rb = 0; rb < NRB; ++rb) {
          const esimd::simd<uint8_t, kTile> a = at.template select<kTile, 1>(rb * kTile);
          if (first) {
            s0.template select<8 * kW, 1>(rb * 8 * kW) = xmx::dpas<8, 8, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8>(b0, a);
            s1.template select<8 * kW, 1>(rb * 8 * kW) = xmx::dpas<8, 8, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8>(b1, a);
          } else {
            esimd::simd<int32_t, 8 * kW> c = s0.template select<8 * kW, 1>(rb * 8 * kW);
            c = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 8 * kW, kPB, kTile>(c, b0, a);
            s0.template select<8 * kW, 1>(rb * 8 * kW) = c;
            esimd::simd<int32_t, 8 * kW> d = s1.template select<8 * kW, 1>(rb * 8 * kW);
            d = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 8 * kW, kPB, kTile>(d, b1, a);
            s1.template select<8 * kW, 1>(rb * 8 * kW) = d;
          }
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float ra = sa[sg * R + r];
        const esimd::simd<float, kW> f0 = s0.template select<kW, 1>(r * kW), f1 = s1.template select<kW, 1>(r * kW);
        if (sg == 0) {
          acc0.template select<kW, 1>(r * kW) = f0 * (sc0 * ra);
          acc1.template select<kW, 1>(r * kW) = f1 * (sc1 * ra);
        } else {
          acc0.template select<kW, 1>(r * kW) += f0 * (sc0 * ra);
          acc1.template select<kW, 1>(r * kW) += f1 * (sc1 * ra);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r >= n) break;
      esimd::simd<bf16, 2 * kW> v;
      v.template select<kW, 1>(0) = acc0.template select<kW, 1>(r * kW);
      v.template select<kW, 1>(kW) = acc1.template select<kW, 1>(r * kW);
      esimd::block_store<bf16, 2 * kW>(y + static_cast<size_t>(p0 + r) * H + t0 * kW, v, hint);  // y in bf16
    }
  }
}

template <int NP, int P1, int PK>
class MrDown8Blk;
template <int NP, int P1, int PK>
sycl::event down8_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc) {
  constexpr int T = 16, NS = blk8_segments(NP, P1);
  const int H = s.hidden, I = s.inter_local();
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n;
  const int8_t *hq = sc.hq;
  const float *hs = sc.hs;
  bf16 *y = sc.y;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrDown8Blk<NP, P1, PK>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<kMoeBlkRows * NP * kK8 + NS * kMoeBlkRows * 4>();
      const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
      if (b >= blk_n[0]) return;
      const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
      const int e = bp[0], p0 = bp[1], n = bp[2];
      const uint8_t *blob = blobs[e];
      const uint8_t *codes = blob + lay.dn_codes;
      const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.dn_scales);
      switch ((n + 7) / 8) {  // uniform over the work-group
        case 1: down8_blk_body<NP, P1, PK, 1>(j, n, p0, H, I, codes, scales, hq, hs, y); break;
        case 2: down8_blk_body<NP, P1, PK, 2>(j, n, p0, H, I, codes, scales, hq, hs, y); break;
        case 3: down8_blk_body<NP, P1, PK, 3>(j, n, p0, H, I, codes, scales, hq, hs, y); break;
        default: down8_blk_body<NP, P1, PK, 4>(j, n, p0, H, I, codes, scales, hq, hs, y); break;
      }
    });
  });
}


// ---- W8 blocks (MoeWFmt::w8r1): int8 rows with an fp32 scale per output row, bf16 x and h ------------------------------
//
// A (128-k group, 16-column tile) block is 2,048 codes in pack_dense_i8's order (8 calls x 256, the bf16 VNNI order of a
// DPAS B operand); a call widens to bf16 exactly. Each (row, column) runs one fp32 DPAS chain over the card's k in call
// order, then the row's scale once: the decode W8 body's sums at k split 1, so prefill h == decode h at k split 1 and
// prefill y == bf16(decode y at k split 1), bit for bit (moe.hpp MoeWFmt).
template <int N>
inline esimd::simd<int8_t, N> w8_load(const uint8_t *p) SYCL_ESIMD_FUNCTION {  // N bytes in 512-byte messages
  esimd::simd<int8_t, N> v;
#pragma unroll
  for (int i = 0; i < N / 512; ++i) v.template select<512, 1>(i * 512) = esimd::block_load<int8_t, 512>(reinterpret_cast<const int8_t *>(p) + i * 512);
  return v;
}
inline esimd::simd<bf16, kDenseCallElems> w8_call(esimd::simd<int8_t, kDenseCallElems> c) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, kDenseCallElems> f = c;  // exact: |q| <= 127
  return f;
}

// gate_up: gate_up_blk_body's walk (TI threads, each one 16-column tile pair of this card's gate and up columns; the
// block's x rows staged per KG groups in SLM as the DPAS A tiles [call][8-row block][8][16]) on W8 blocks: per group a
// thread loads its gate and up blocks half by half, widens each call once and runs NRB 8-row blocks x (gate, up) chains
// straight on across the groups (no per-group partial or scale). Then the row scales, bf16 g / u and the swiglu.
template <int TI, int NRB, int KG>
inline void gate_up_w8_blk_body(int j, int n, int p0, int H, int I, int G, const uint8_t *codes, const float *scales, const int32_t *row, const bf16 *x,
                                bf16 *hbuf) SYCL_ESIMD_FUNCTION {
  constexpr int R = NRB * 8, kMine = (R + TI - 1) / TI, kTile = 8 * w4::kKPerCall, kSlot = kGuSlot<false>, kHalfB = kW8BlockBytes / 2;
  int rr[kMine];  // this thread's staged rows r = j, j + TI... below R (past n: the last row)
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    const int r = j + i * TI;
    rr[i] = r < R ? row[p0 + (r < n ? r : n - 1)] : -1;
  }
  auto stage = [&](int g, int slot) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int i = 0; i < kMine; ++i) {
      const int r = j + i * TI;
      if (rr[i] < 0) break;
      esimd::simd<bf16, kGroup> a = esimd::block_load<bf16, kGroup>(x + static_cast<size_t>(rr[i]) * H + g * kGroup);
      const int rb = r / 8, rl = r % 8;
#pragma unroll
      for (int jc = 0; jc < w4::kCalls; ++jc)
        esimd::slm_block_store<bf16, w4::kKPerCall>(static_cast<uint32_t>(slot * kSlot + (((jc * NRB + rb) * 8 + rl) * w4::kKPerCall) * 2),
                                                     a.template select<w4::kKPerCall, 1>(jc * w4::kKPerCall));
    }
  };
  esimd::simd<float, R * kW> ag(0.f), au(0.f);
#pragma unroll
  for (int gi = 0; gi < KG; ++gi) stage(gi, gi);
  esimd::barrier();
  for (int g = 0; g < G; ++g) {
    if (g % KG == 0 && g + KG < G)  // the next KG groups into the other half of the slots
#pragma unroll
      for (int gi = 0; gi < KG; ++gi) stage(g + KG + gi, ((g / KG + 1) & 1) * KG + gi);
    const uint8_t *pg = codes + (static_cast<size_t>(g) * 2 * TI + j) * kW8BlockBytes, *pu = codes + (static_cast<size_t>(g) * 2 * TI + TI + j) * kW8BlockBytes;
    const uint32_t base = static_cast<uint32_t>((((g / KG) & 1) * KG + g % KG) * kSlot);
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {  // four calls at a time (registers)
      esimd::simd<int8_t, kHalfB> rg = w8_load<kHalfB>(pg + hb * kHalfB), ru = w8_load<kHalfB>(pu + hb * kHalfB);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int jc = hb * 4 + c;
        const esimd::simd<bf16, kDenseCallElems> bg = w8_call(rg.template select<kDenseCallElems, 1>(c * kDenseCallElems));
        const esimd::simd<bf16, kDenseCallElems> bu = w8_call(ru.template select<kDenseCallElems, 1>(c * kDenseCallElems));
        esimd::simd<bf16, NRB * kTile> at = esimd::slm_block_load<bf16, NRB * kTile>(base + static_cast<uint32_t>(jc * NRB * kTile * 2));
#pragma unroll
        for (int rb = 0; rb < NRB; ++rb) {
          esimd::simd<float, 8 * kW> cg = ag.template select<8 * kW, 1>(rb * 8 * kW);
          cg = xmx::dpas<8, 8, float, float, bf16, bf16>(cg, bg, at.template select<kTile, 1>(rb * kTile).read());
          ag.template select<8 * kW, 1>(rb * 8 * kW) = cg;
          esimd::simd<float, 8 * kW> cu = au.template select<8 * kW, 1>(rb * 8 * kW);
          cu = xmx::dpas<8, 8, float, float, bf16, bf16>(cu, bu, at.template select<kTile, 1>(rb * kTile).read());
          au.template select<8 * kW, 1>(rb * 8 * kW) = cu;
        }
      }
    }
    if ((g + 1) % KG == 0) esimd::barrier();  // these KG groups' SLM reads are done and the next KG are staged
  }
  const esimd::simd<float, kW> sg = esimd::block_load<float, kW>(scales + j * kW);      // gate rows
  const esimd::simd<float, kW> su = esimd::block_load<float, kW>(scales + I + j * kW);  // up rows
#pragma unroll
  for (int rb = 0; rb < NRB; ++rb) {
    esimd::simd<float, 8 * kW> gs = ag.template select<8 * kW, 1>(rb * 8 * kW), us = au.template select<8 * kW, 1>(rb * 8 * kW);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      gs.template select<kW, 1>(r * kW) *= sg;
      us.template select<kW, 1>(r * kW) *= su;
    }
    const esimd::simd<float, 8 * kW> gb = esimd::simd<bf16, 8 * kW>(gs);
    const esimd::simd<float, 8 * kW> ub = esimd::simd<bf16, 8 * kW>(us);
    esimd::simd<bf16, 8 * kW> hv = w8sw::swiglu<8 * kW>(gb, ub);  // the decode W8 gate_up's product order (w8_swiglu.hpp)
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (rb * 8 + r >= n) break;
      const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
      v.copy_to(hbuf + static_cast<size_t>(p0 + rb * 8 + r) * I + j * kW);
    }
  }
}

template <int TI, int KG>
class MrGateUpW8Blk;
template <int TI, int KG>
sycl::event gate_up_w8_blk(sycl::queue &q, const MoeShape &s, int max_blks, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int H = s.hidden, I = s.inter_local(), G = H / kGroup;
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n, *row = sc.row;
  bf16 *hbuf = sc.h;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrGateUpW8Blk<TI, KG>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * TI, TI), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<2 * KG * kGuSlot<false>>();
      const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
      if (b >= blk_n[0]) return;  // the whole work-group
      const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
      const int e = bp[0], p0 = bp[1], n = bp[2];
      const uint8_t *blob = blobs[e];
      const uint8_t *codes = blob + lay.gu_codes;
      const float *scales = reinterpret_cast<const float *>(blob + lay.gu_scales);
      switch ((n + 7) / 8) {  // uniform over the work-group
        case 1: gate_up_w8_blk_body<TI, 1, KG>(j, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
        case 2: gate_up_w8_blk_body<TI, 2, KG>(j, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
        case 3: gate_up_w8_blk_body<TI, 3, KG>(j, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
        default: gate_up_w8_blk_body<TI, 4, KG>(j, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
      }
    });
  });
}

// down: 16 threads per block. The block's h rows (NRB x 8 x this card's k, bf16) staged once in SLM as the DPAS A tiles
// [128-k group][call][8-row block][8][16]; each thread walks the output tile pairs p = j, j + 16... and runs, per pair, two
// tiles x NRB 8-row blocks of chains over every group's calls, each call's codes widened once for the blocks; then the
// two tiles' row scales and the bf16 store. NGMAX: the most 128-k groups per card (NG = I / 128 at run time).
template <int NGMAX, int NRB>
inline void down_w8_blk_body(int j, int n, int p0, int H, int I, int NG, const uint8_t *codes, const float *scales, const bf16 *hbuf,
                             bf16 *y) SYCL_ESIMD_FUNCTION {
  constexpr int kKC = w4::kKPerCall, kJC = kGroup / kKC, R = NRB * 8, T = 16, kTile = 8 * kKC, kHalfB = kW8BlockBytes / 2;
  const int tiles = H / kW, pairs = tiles / 2;
  // stage: row r (past n: the last row), group g, call jc -> [g][jc][rb][rl][16]
  for (int r = j; r < R; r += T) {
    const bf16 *src = hbuf + static_cast<size_t>(p0 + (r < n ? r : n - 1)) * I;
    const int rb = r / 8, rl = r % 8;
    for (int g = 0; g < NG; ++g) {
      esimd::simd<bf16, kGroup> a = esimd::block_load<bf16, kGroup>(src + g * kGroup);
#pragma unroll
      for (int jc = 0; jc < kJC; ++jc)
        esimd::slm_block_store<bf16, kKC>(static_cast<uint32_t>((((g * kJC + jc) * NRB + rb) * 8 + rl) * kKC * 2), a.template select<kKC, 1>(jc * kKC));
    }
  }
  esimd::barrier();
  constexpr auto hint = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<32>};
  for (int pr = j; pr < pairs; pr += T) {
    const int t0 = pr * 2;
    esimd::simd<float, R * kW> acc0(0.f), acc1(0.f);
    for (int g = 0; g < NG; ++g) {
      const uint8_t *p0b = codes + (static_cast<size_t>(g) * tiles + t0) * kW8BlockBytes;  // tile t0, then t0 + 1 right after it
#pragma unroll
      for (int hb = 0; hb < 2; ++hb) {
        esimd::simd<int8_t, kHalfB> r0 = w8_load<kHalfB>(p0b + hb * kHalfB), r1 = w8_load<kHalfB>(p0b + kW8BlockBytes + hb * kHalfB);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int jc = hb * 4 + c;
          const esimd::simd<bf16, kDenseCallElems> b0 = w8_call(r0.template select<kDenseCallElems, 1>(c * kDenseCallElems));
          const esimd::simd<bf16, kDenseCallElems> b1 = w8_call(r1.template select<kDenseCallElems, 1>(c * kDenseCallElems));
          esimd::simd<bf16, NRB * kTile> at = esimd::slm_block_load<bf16, NRB * kTile>(static_cast<uint32_t>(((g * kJC + jc) * NRB) * kTile * 2));
#pragma unroll
          for (int rb = 0; rb < NRB; ++rb) {
            esimd::simd<float, 8 * kW> c0 = acc0.template select<8 * kW, 1>(rb * 8 * kW);
            c0 = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, b0, at.template select<kTile, 1>(rb * kTile).read());
            acc0.template select<8 * kW, 1>(rb * 8 * kW) = c0;
            esimd::simd<float, 8 * kW> c1 = acc1.template select<8 * kW, 1>(rb * 8 * kW);
            c1 = xmx::dpas<8, 8, float, float, bf16, bf16>(c1, b1, at.template select<kTile, 1>(rb * kTile).read());
            acc1.template select<8 * kW, 1>(rb * 8 * kW) = c1;
          }
        }
      }
    }
    const esimd::simd<float, kW> s0 = esimd::block_load<float, kW>(scales + t0 * kW), s1 = esimd::block_load<float, kW>(scales + (t0 + 1) * kW);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r >= n) break;
      esimd::simd<bf16, 2 * kW> v;
      v.template select<kW, 1>(0) = acc0.template select<kW, 1>(r * kW).read() * s0;
      v.template select<kW, 1>(kW) = acc1.template select<kW, 1>(r * kW).read() * s1;
      esimd::block_store<bf16, 2 * kW>(y + static_cast<size_t>(p0 + r) * H + t0 * kW, v, hint);  // y in bf16
    }
  }
}

template <int NGMAX>
class MrDownW8Blk;
template <int NGMAX>
sycl::event down_w8_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc) {
  constexpr int T = 16;
  constexpr int kABytes = kMoeBlkRows * kGroup * NGMAX * 2;
  const int H = s.hidden, I = s.inter_local(), NG = I / kGroup;
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n;
  const bf16 *hbuf = sc.h;
  bf16 *y = sc.y;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrDownW8Blk<NGMAX>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<kABytes>();
      const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
      if (b >= blk_n[0]) return;
      const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
      const int e = bp[0], p0 = bp[1], n = bp[2];
      const uint8_t *blob = blobs[e];
      const uint8_t *codes = blob + lay.dn_codes;
      const float *scales = reinterpret_cast<const float *>(blob + lay.dn_scales);
      switch ((n + 7) / 8) {  // uniform over the work-group
        case 1: down_w8_blk_body<NGMAX, 1>(j, n, p0, H, I, NG, codes, scales, hbuf, y); break;
        case 2: down_w8_blk_body<NGMAX, 2>(j, n, p0, H, I, NG, codes, scales, hbuf, y); break;
        case 3: down_w8_blk_body<NGMAX, 3>(j, n, p0, H, I, NG, codes, scales, hbuf, y); break;
        default: down_w8_blk_body<NGMAX, 4>(j, n, p0, H, I, NG, codes, scales, hbuf, y); break;
      }
    });
  });
}

}  // namespace

sycl::event moe_rows_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  return gate_up_both(q, s, max_segs, x, w, sc);
}
sycl::event moe_rows_down2(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  return moe_tp_piece(s.inter_local()) == 32 ? down2<32>(q, s, max_segs, w, sc) : down2<64>(q, s, max_segs, w, sc);
}

bool moe_rows_blk_shape(const MoeShape &s) {
  const int I = s.inter_local(), ti = I / kW, PK = moe_tp_piece(I);
  return I % kW == 0 && (ti == 8 || ti == 10 || ti == 16 || ti == 20 || ti == 32) && s.hidden % 32 == 0 && s.hidden % kGroup == 0 && I % PK == 0 && I / PK <= 10;
}
sycl::event moe_rows_gate_up_blk(sycl::queue &q, const MoeShape &s, int max_blks, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  return s.w4_bias ? gate_up_blk_ti<true>(q, s, max_blks, x, w, sc) : gate_up_blk_ti<false>(q, s, max_blks, x, w, sc);
}
sycl::event moe_rows_down_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int I = s.inter_local(), PK = moe_tp_piece(I), NP = I / PK;
  if (PK == 32 && NP <= 5) return down_blk<32, 5>(q, s, max_blks, w, sc);
  if (PK == 64 && NP <= 5) return down_blk<64, 5>(q, s, max_blks, w, sc);
  if (PK == 64 && NP <= 10) return down_blk<64, 10>(q, s, max_blks, w, sc);
  throw std::invalid_argument("moe_rows_down_blk: k pieces per card");
}

bool moe_rows_blk8_shape(const MoeShape &s) {
  const int I = s.inter_local();
  // the blob's k pieces (moe_tp_piece) hold whole 32-k pieces; 160 columns come in 32-k pieces, 320 in 64-k ones
  return moe_rows_blk_shape(s) && I % kK8 == 0 && blk8_pieces_ok(I / kK8) && moe_tp_piece(I) == (I / kK8 == 5 ? kK8 : 2 * kK8) && !s.rot && s.hadamard_block == 0;
}
int moe_rows_blk8_hsegs(const MoeShape &s) { return blk8_segments_of(s.inter_local(), s.card); }
sycl::event moe_rows_gate_up8_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc) {
  if (!moe_rows_blk8_shape(s)) throw std::invalid_argument("moe_rows_gate_up8_blk: 160 or 320 columns per card");
  const bool even = (s.hidden / kGroup) % 2 == 0;
  if (s.inter_local() / kW == 10) return even ? gate_up8_blk<10, 2>(q, s, max_blks, w, sc) : gate_up8_blk<10, 1>(q, s, max_blks, w, sc);
  return even ? gate_up8_blk<20, 2>(q, s, max_blks, w, sc) : gate_up8_blk<20, 1>(q, s, max_blks, w, sc);
}
sycl::event moe_rows_down8_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc) {
  if (!moe_rows_blk8_shape(s)) throw std::invalid_argument("moe_rows_down8_blk: 160 or 320 columns per card");
  const int p1 = blk8_first_pieces(s.inter_local(), s.card);
  if (s.inter_local() / kK8 == 10) {  // two cards: card 0 starts on a group bound (4 + 4 + 2), card 1 halfway in one (2 + 4 + 4)
    if (p1 == 4) return down8_blk<10, 4, 2 * kK8>(q, s, max_blks, w, sc);
    if (p1 == 2) return down8_blk<10, 2, 2 * kK8>(q, s, max_blks, w, sc);
    throw std::invalid_argument("moe_rows_down8_blk: a 320-column card starts on a 64-k bound");
  }
  switch (p1) {
    case 1: return down8_blk<5, 1, kK8>(q, s, max_blks, w, sc);
    case 2: return down8_blk<5, 2, kK8>(q, s, max_blks, w, sc);
    case 3: return down8_blk<5, 3, kK8>(q, s, max_blks, w, sc);
    case 4: return down8_blk<5, 4, kK8>(q, s, max_blks, w, sc);
    default: return down8_blk<5, 5, kK8>(q, s, max_blks, w, sc);
  }
}

bool moe_rows_w8_blk_shape(const MoeShape &s) {
  const int I = s.inter_local(), ti = I / kW;
  return s.wfmt == MoeWFmt::w8r1 && I % kGroup == 0 && (ti == 16 || ti == 32) && I / kGroup <= 4 && s.hidden % kGroup == 0 && s.hidden % 32 == 0;
}
sycl::event moe_rows_gate_up_w8_blk(sycl::queue &q, const MoeShape &s, int max_blks, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  if (!moe_rows_w8_blk_shape(s)) throw std::invalid_argument("moe_rows_gate_up_w8_blk: int8 experts with 256 or 512 columns per card");
  const bool even = (s.hidden / kGroup) % 2 == 0;
  if (s.inter_local() / kW == 16) return even ? gate_up_w8_blk<16, 2>(q, s, max_blks, x, w, sc) : gate_up_w8_blk<16, 1>(q, s, max_blks, x, w, sc);
  return even ? gate_up_w8_blk<32, 2>(q, s, max_blks, x, w, sc) : gate_up_w8_blk<32, 1>(q, s, max_blks, x, w, sc);
}
sycl::event moe_rows_down_w8_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc) {
  if (!moe_rows_w8_blk_shape(s)) throw std::invalid_argument("moe_rows_down_w8_blk: int8 experts with 256 or 512 columns per card");
  return s.inter_local() / kGroup <= 2 ? down_w8_blk<2>(q, s, max_blks, w, sc) : down_w8_blk<4>(q, s, max_blks, w, sc);
}

}  // namespace xenithium:kernels
