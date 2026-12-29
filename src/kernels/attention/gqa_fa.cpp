// Xenithium · the many-row gated GQA attention, one work-item per (q head, 8 rows) with all 256 dims of o (prefill,
// see gqa.hpp, gqa_attn_fa).
//
// The staged body (gqa_staged.cpp) gives each (8 pairs) block two items, one per half of the 256 o dims; both
// compute the full q.k and the online softmax of the same 8 pairs, so a third of its DPAS and half of its softmax are
// duplicated, and a staged K / V tile serves only 16 rows x G heads. Here item i of a work-group of QB / 8 x G items owns
// the pairs (head i % G, rows 8 (i / G) .. + 7) and all 256 dims of their o (128 GRF of fp32 accumulators):
//   - per 64-token tile (one KV page of this kv head) the items stage K and V once into SLM as bf16 DPAS operands
//     (int8 codes widen exactly; K dword-transposed for q.k, V token-paired for P.V; 64 KB);
//   - each item computes the full 256-dim q.k of its 8 pairs (DPAS over 16-dim steps, q in registers), their online
//     softmax, and P.V on all 256 dims;
//   - the o rescale is skipped on a tile where no pair's running max moved (exp(0) = 1: the same bits).
// Every pair's arithmetic is the staged body's in the same order (q.k over dc 0..15 per 16-token block, the softmax per
// pair, P = hi + lo bf16 x the V scale, o accumulated sub by sub, tile by tile), so the output is bit-identical to
// gqa_attn_staged; only the work split differs. p_lo = false drops the lo half of P (P.V on bf16 P alone): a numerics
// switch (half the P.V DPAS), off by default.
// Int8 q.k on the int8 KV (QK > 0, a numerics switch). q is quantised per (row, q
// head) when the item loads it (s = amax / 127, rne, row_quant.hpp's rule), K is staged as its raw codes in s8 DPAS B
// operands (32 dims x 16 tokens = one dword transpose of the 16 x 32-byte block, no widen; 16 KB), and q.k runs as s8 x s8
// DPAS (K = 32 per call: half the calls and half the SLM operand bytes of the bf16 form); S = float(sum) x (s_q / 16) x
// the K scale. QK 1: q as one int8 code per element. QK 2: q as hi + lo codes (q / s = hi + lo / 127, |lo| <= 64; the
// lo codes in SLM, 2 KB per item: in registers the body would spill), two DPAS per B operand into two int32 sums,
// S = float(hi sum) + float(lo sum) / 127: q.k within fp32-ulp noise of the bf16 form.
// Every QK keeps 40 rows per group. QK 2 is built with P hi only (with P as hi + lo it spills). Int8 KV only.
// The page-selected instances (SEL; gqa.hpp, GqaPageSets). A row block walks its selected pages
// in ascending order instead of every tile of its context; a tile's arithmetic is the dense body's (the causal and
// range masks take any tile), so a block that keeps every page computes the dense body's values.
// Its own TU at 256 GRF (xenithium_kernels_xl).
#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <vector>

#include <cmath>
#include <stdexcept>

#include "xenithium/kernels/attention/gqa.hpp"
#include "xenithium/kernels/attention/vrot.hpp"
#include "xenithium/rt/card.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = gqa_bf16;

constexpr int kTile = kQsaTile, kPage = kQsaPage;
static_assert(kTile == 64 && kPage == 64, "a staged tile is one KV page");
constexpr int kOp = 256;                     // bf16 elements of one B operand (16 k x 16 n)
constexpr int kOpBytes = kOp * 2;
constexpr int kSubs = kTile / 16;            // 16-token sub-tiles per tile
constexpr int kKOff = 0;                     // K operands [dc][sub]
constexpr int kOp8 = 512;                    // bytes of one s8 B operand (32 dims x 16 tokens)

// D: head_dim (256: qwen35 with the sigmoid output gate; 128: arch llama, no gate, q.k scale 1 / sqrt(128)); the
// per-D sizes below follow it (SLM 64 KB at D 256, 32 KB at 128; o accumulators D / 2 GRF)
template <QsaKv KV, int G, int QB, bool LO, int QK, int D, bool FL, bool SEL, bool TRAINED = false, bool SKIP = false>
class GqaAttnFaK;

// 16 tokens x 16 dims bf16 (row-major [tok][dim]) -> the q.k B operand (k = dims, n = tokens): dword pairs transposed
inline esimd::simd<bf16, kOp> k_operand(esimd::simd<bf16, kOp> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 128> kd = v.template bit_cast_view<uint32_t>();
  esimd::simd<uint32_t, 128> bd;
#pragma unroll
  for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
  return bd.template bit_cast_view<bf16>();
}
// 16 tokens x 16 dims -> the P.V B operand (k = tokens, n = dims): token pairs interleaved
inline esimd::simd<bf16, kOp> v_operand(esimd::simd<bf16, kOp> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kOp> bv;
#pragma unroll
  for (int qq = 0; qq < 8; ++qq) {
    bv.template select<16, 2>(qq * 32) = v.template select<16, 1>(2 * qq * 16);
    bv.template select<16, 2>(qq * 32 + 1) = v.template select<16, 1>((2 * qq + 1) * 16);
  }
  return bv;
}

// FL (arch flint): the layer's window (GqaShape::window: a row attends to its last `win` tokens; the block walks
// the tiles from its first row's window on, a per-row mask), the KV ring (GqaCache::ring_pages: logical page t % ring) and
// the learned sinks (one logit per q head in the denominator: a = o e / (l e + exp(sink - M)), M = max(m, sink),
// e = exp(m - M): the merge's expression). A tile where a row has no live token leaves its state (the running max stays
// -inf until its first live tile). false = the other archs' instances.
// Tail split (wave quantisation): the call's W = blocks x hkv work-groups run in waves of C (one work-group per
// Xe core at 256 GRF); W = 104 at 2,048 rows on 32 cores is 3.25 waves, and the 4th wave would run 75 % idle.
// Plan tail: the last `tail` work-groups each run as
// `split` units over contiguous ranges of the block's KV tiles (unit groups after the W - tail whole ones), writing the
// unnormalised o, the running max and sum per item to tail_buf; attn_fa_merge combines them (the online-softmax merge)
// and applies the same o / l, bf16 and gate roundings. Whole groups keep their bits. tail = 0: no split.
// a short call's split: up to 16 units per work-group; a tail's remainder keeps 8
inline constexpr int kFaSplitMax = 16;
inline constexpr int kFaSplitHi = 64;  // the most units a caller may ask for (the partials buffer holds 64)
// a decode call (gqa_attn_fa_decode / multi-slot gqa_attn_fa_muse) on this thread: the slot's page row from a device
// word (or per-segment records seg_rec of seg_m rows each), its own tail buffer, and for a DDTree segment its record
// (the parents word: each row reads its ancestors among the block's rows)
struct FaDec {
  const int32_t *slot_word = nullptr;
  int slot_pages = 0;
  bool on = false;
  const int32_t *tree_rec = nullptr;
  const int32_t *seg_rec = nullptr;
  int seg_m = 0;
  const uint32_t *tree_ancm = nullptr;
  const int32_t *tree_depths = nullptr;
};
thread_local FaDec g_fa_dec;
struct FaTail {
  int tail = 0, split = 1;
  float *buf = nullptr;  // [tail][split][NI][8 x D o + 8 m + 8 l] fp32
};

template <QsaKv KV, int G, int QB, bool LO, int QK = 0, int D = 256, bool FL = false, bool SEL = false, bool TRAINED = false, bool SKIP = false>
sycl::event attn_fa(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *pos_word, const float *y, int ldy, const bf16 *qb,
                    bf16 *attn, const bf16 *sinks = nullptr, FaTail tp = {}, const GqaPageSets *sets = nullptr,
                    GqaTrainedPrefill trained = {}) {
  static_assert(!SKIP || (TRAINED && QK==1 && QB==40));
  static_assert(!TRAINED || (!FL && !SEL && ((KV == QsaKv::i8v4 && D == 256 && G == 6) || (!SKIP && D == 128 && (G == 8 || G == 16)))));
  static_assert(D == 256 || D == 128, "head_dim 256 (gated) or 128");
  static_assert(!SEL || (D == 256 && !FL), "page sets: head_dim 256, no window / ring");
  constexpr int kD = D;
  constexpr bool kGate = D == 256;                    // qwen35's sigmoid output gate; llama has none
  constexpr int kDc = kD / 16;                        // 16-dim chunks per head
  constexpr int kVOff = kDc * kSubs * kOpBytes;       // V operands [sub][dc]
  constexpr int kSlm = 2 * kDc * kSubs * kOpBytes;    // 64 KB (D 256), 32 KB (D 128)
  constexpr int kC8 = kD / 32;                        // 32-dim s8 calls per head (QK > 0)
  constexpr float kmul = D == 256 ? 1.f / 16.f : 0.08838834764831845f;  // 1 / sqrt(D)
  constexpr bool I4 = KV == QsaKv::i4;    // K & V int4 packed (64 B/row) + 2 x (bf16 scale, bf16 min) per 128-dim head
  constexpr bool V4 = KV == QsaKv::i8v4;  // K int8, V int4 codes + a bf16 scale per 32 dims (head_dim 256)
  constexpr bool I8 = KV != QsaKv::bf16 && !I4;  // K int8 (V int8 unless V4)
  static_assert(!I4 || (D == 128 && QK == 0 && !SEL && !SKIP), "int4 KV: head_dim 128, bf16 DPAS");
  static_assert(!V4 || (D == 256 && !FL), "int8-v4 KV: head_dim 256, no window");
  static_assert(QK == 0 || I8, "int8 q.k reads the int8 KV codes");
  static_assert(QK >= 0 && QK <= 2, "QK 0 / 1 / 2");
  // SLM: K operands (bf16 [dc][sub], 32 KB; QK > 0: s8 [call][sub], 16 KB), V operands (bf16 [sub][dc], 32 KB), QK 2: the
  // items' lo q codes (2 KB each)
  constexpr int kKOffQ = 0, kVOffQ = QK ? kC8 * kSubs * kOp8 : kVOff;
  constexpr int kQlOff = kVOffQ + kSubs * kDc * kOpBytes;
  static_assert(QB % 8 == 0, "rows per work-group: a multiple of 8");
  constexpr int NI = (QB / 8) * G;  // items: (8-row group, q head)
  static_assert(NI <= 32, "ESIMD work-groups stay at <= 32 items");
  constexpr int kSlmQ = QK == 0 ? kSlm : kQlOff + (QK == 2 ? NI * kC8 * 256 : 0);
  constexpr int kE = I8 ? 1 : 2;           // KV element bytes
  constexpr int kUw = I4 ? 32 : 64 / kE;   // dims per staging unit (I4: 32 dims = 16 B packed, 32 units = NI)
  constexpr int kUdc = kUw / 16;           // 16-dim chunks per unit
  constexpr int kUnits = kSubs * (kD / kUw);  // units per K (and per V) tile
  const int seg_m = g_fa_dec.seg_m;
  const int32_t *seg_rec = g_fa_dec.seg_rec;
  const int hq = s.hq(), hkv = s.hkv(), blocks = seg_m > 0 ? (m / seg_m) : ((m + QB - 1) / QB);
  const uint8_t *kp = c.k, *vp = c.v;
  const bool vrot = V4 && s.v_rot;  // int8-v4h: the finish rotates o back per 32-dim block (vrot.hpp)
  const float *ksp = c.ks, *vsp = c.vs;
  const int32_t *pages0 = c.pages, *slot_w = g_fa_dec.slot_word, *tree_rec = g_fa_dec.tree_rec;
  const uint32_t *tree_ancm = g_fa_dec.tree_ancm;
  const int32_t *tree_depths = g_fa_dec.tree_depths;
  const int slot_pg = g_fa_dec.slot_pages;
  const int win = FL ? s.window : 0, ring = FL ? c.ring_pages : 0;
  const int W = blocks * hkv, tail = tp.tail, split = tail ? tp.split : 1, whole = W - tail;
  float *tbuf = tp.buf;
  const int32_t *sel_pages = SEL ? sets->pages : nullptr, *sel_counts = SEL ? sets->counts : nullptr;  // [block][kv head]..., as g below
  constexpr int kPart = 8 * kD + 16;  // floats per item's partial: o [dc][row][16], m [8], l [8]
  constexpr int kPfTiles = I4 ? 2 : 1;  // tiles prefetched ahead (int4 KV: a tile is half the bytes, its scales come along)
  return q.parallel_for<GqaAttnFaK<KV, G, QB, LO, QK, D, FL, SEL, TRAINED, SKIP>>(
      sycl::nd_range<1>(static_cast<size_t>(whole + tail * split) * NI, NI), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmQ>();
        const int gg = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
        const bool part = gg >= whole;  // a tail unit (uniform per work-group)
        const int tu = part ? (gg - whole) / split : 0, sp = part ? (gg - whole) % split : 0;
        const int g = part ? whole + tu : gg;
        const int blk = g / hkv, kvh = g % hkv;
        const int r0 = seg_m > 0 ? blk * seg_m : blk * QB;
        const int nrows = seg_m > 0 ? seg_m : (m - r0 < QB ? m - r0 : QB);
        const int32_t *srec = seg_rec ? seg_rec + static_cast<size_t>(blk) * kSegRec : nullptr;
        const int tree_p0 = srec ? srec[kSegPos] : pos_word[0];
        const int p0 = srec ? srec[kSegPos] : (pos_word[0] + r0);  // position of the block's first row
        const int32_t *pages = srec ? (pages0 + static_cast<size_t>(srec[kSegSlot]) * slot_pg)
                                    : (slot_w ? pages0 + static_cast<size_t>(slot_w[0]) * slot_pg : pages0);
        const int ntok = p0 + nrows;
        int ntiles = (ntok + kTile - 1) / kTile;
        // FL: the first tile any row of the block attends to (its first row's window, or tree root for wide trees)
        int tlo = 0;
        if constexpr (FL) {
          const int win_p0 = tree_ancm ? tree_p0 : p0;
          tlo = win > 0 && win_p0 + 1 > win ? (win_p0 + 1 - win) / kTile : 0;
          if (tlo > ntiles) tlo = ntiles;
        }
        // The walk: indexes tlo .. ntiles - 1, index w = tile w - or, SEL with a page set for this (block, kv head), the
        // set's w-th page (ascending, so the block's own pages come last, as in the dense walk).
        const int32_t *walk = nullptr;
        if constexpr (SEL) {
          const int count = sel_counts[g];
          if (count > 0) walk = sel_pages + static_cast<size_t>(g) * kGqaSelMax, ntiles = count;
        }
        if constexpr (TRAINED) {
          // Share physical K/V staging, never share a query's selected masks.
          walk = trained.pages + static_cast<size_t>(blk) * trained.pitch;
          ntiles = trained.counts[blk];
        }
        if (part) {  // this unit's contiguous share of the active window [tlo, ntiles)
          const int tlo0 = tlo;
          const int span = ntiles - tlo0;
          tlo = tlo0 + span * sp / split;
          ntiles = tlo0 + span * (sp + 1) / split;
        }
        auto tile_at = [&](int w) SYCL_ESIMD_FUNCTION {
          if constexpr (SEL || TRAINED) {
            if (walk) return static_cast<int>(walk[w]);
          }
          return w;
        };
        auto page_of = [&](int t) SYCL_ESIMD_FUNCTION { return FL && ring > 0 ? pages[t % ring] : pages[t]; };
        const int rg = i / G, h = i % G;
        // q of the item's 8 rows as A operands [dc][row][16 dims] (QK > 0: s8 codes [call][row][32 dims], scales [row]); a
        // dead row repeats the block's first row
        esimd::simd<bf16, QK ? 16 : kDc * 128> qa;
        esimd::simd<int8_t, QK ? kC8 * 256 : 32> qa8;
        esimd::simd<float, 8> sq;
        esimd::simd<int32_t, 8> rpos;
        // A DDTree segment (decode, one block, r0 = 0): row j's K / V sit at slot p0 + j, its rope at p0 + depth(j). It
        // reads every slot below p0 and, among the block's own slots, only its ancestors and itself (bit i of ancm =
        // slot p0 + i): the keys the segment kernel's chain-over-ancestors view reads, in slot order.
        esimd::simd<uint32_t, 8> ancm(0xffffffffu);
        esimd::simd<int32_t, 8> wpos(0);
        bool treeg = false;
        uint64_t tw_val = 0;
        if (tree_ancm && tree_depths) {
          treeg = true;
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int j = rg * 8 + r, jj = j < nrows ? j : 0;
            ancm[r] = tree_ancm[r0 + jj];
          }
        } else {
          const int32_t *tr = srec ? (tree_rec ? srec : nullptr) : tree_rec;
          if (tr) {
            tw_val = rec_word(tr, kSegTree, kSegTreeHi);
            treeg = (tw_val & kTreeFlag) != 0;
            if (treeg) {
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                uint32_t a = 0;
                int u = rg * 8 + r < nrows ? rg * 8 + r : 0;
                for (int d = 0; d < kTreeRows && u >= 0; ++d) a |= 1u << u, u = tree_parent(tw_val, u);
                ancm[r] = a;
              }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int j = rg * 8 + r, jj = j < nrows ? j : 0;
          rpos[r] = p0 + jj;
          wpos[r] = (FL && treeg) ? (tree_depths ? (tree_p0 + tree_depths[r0 + jj]) : (p0 + tree_depth(tw_val, jj))) : (p0 + jj);
          esimd::simd<bf16, kD> row = esimd::block_load<bf16, kD>(qb + (static_cast<size_t>(r0 + jj) * hq + kvh * G + h) * kD);
          if constexpr (QK == 0) {
#pragma unroll
            for (int dc = 0; dc < kDc; ++dc) qa.template select<16, 1>(dc * 128 + r * 16) = row.template select<16, 1>(dc * 16);
          } else {
            esimd::simd<float, kD> f = row;
            const float amax = esimd::hmax<float>(esimd::abs(f));
            float sv = 0.f, inv = 0.f;
            if (amax > 0.f) inv = esimd::div_ieee(127.f, amax), sv = esimd::div_ieee(amax, 127.f);
            const esimd::simd<float, kD> x = f * inv;
            esimd::simd<float, kD> th = esimd::rnde<float, kD>(x);
            th = esimd::max(esimd::min(th, 127.f), -127.f);
            esimd::simd<int8_t, kD> qv = th;
#pragma unroll
            for (int cc = 0; cc < kC8; ++cc) qa8.template select<32, 1>(cc * 256 + r * 32) = qv.template select<32, 1>(cc * 32);
            if constexpr (QK == 2) {  // lo codes: (q / s - hi) x 127, |.| <= 64, into the item's SLM rows
              esimd::simd<float, kD> tl = esimd::rnde<float, kD>((x - th) * 127.f);
              tl = esimd::max(esimd::min(tl, 127.f), -127.f);
              esimd::simd<int8_t, kD> lv = tl;
#pragma unroll
              for (int cc = 0; cc < kC8; ++cc)
                esimd::slm_block_store<int8_t, 32>(static_cast<uint32_t>(kQlOff + (i * kC8 + cc) * 256 + r * 32), lv.template select<32, 1>(cc * 32));
            }
            sq[r] = sv;
          }
        }
        esimd::simd<float, kDc * 128> oa(0.f);  // [dc][row][16 dims]
        esimd::simd<float, 8> m_run(-INFINITY), l_run(0.f);
        const esimd::simd<int32_t, kTile> ti(0, 1);
        const esimd::simd<int32_t, kOp> rowi = esimd::simd<int32_t, kOp>(0, 1) >> 4;
#pragma unroll 1
        for (int w = tlo; w < ntiles; ++w) {
          const uint32_t work=SKIP?trained.subtiles[size_t(blk)*trained.pitch+w]:0xffffffffu;
          const uint32_t active=(work>>(4+4*rg))&15u;
          const int tile = tile_at(w);
          const int t0 = tile * kTile, nt = ntok - t0 < kTile ? ntok - t0 : kTile;
          const size_t slot = (static_cast<size_t>(page_of(tile)) * hkv + kvh) * kPage;  // the tile's first slot
          esimd::barrier();  // the previous tile's readers are done
#pragma unroll 1
          for (int u = i; u < 2 * kUnits; u += NI) {
            const bool isv = u >= kUnits;
            const int uu = isv ? u - kUnits : u, sub = uu / (kD / kUw), gw = uu % (kD / kUw);
            if constexpr(SKIP) if(!(work & (1u<<sub))) continue;
            const int live = nt - sub * 16;  // rows of this 16-token block holding tokens of the block's range
            if constexpr (I4) {
              // 16 tokens x 32 dims (16 packed bytes/row); 2 groups of 64 dims per 128-dim head with packed (bf16 s, bf16 z) in uint32_t.
              const uint8_t *base = (isv ? vp : kp) + slot * (kD / 2);
              esimd::simd<uint8_t, 16 * (kUw / 2)> raw =
                  esimd::load_2d<uint8_t, kUw / 2, 16>(base, kD / 2 - 1, kPage - 1, kD / 2 - 1, gw * (kUw / 2), sub * 16);
              const uint32_t *sbase = reinterpret_cast<const uint32_t *>(isv ? vsp : ksp) + (slot + sub * 16) * 2;
              esimd::simd<uint32_t, 32> sw = esimd::block_load<uint32_t, 32>(sbase);
              const int grp64 = gw >> 1;
              const esimd::simd<uint32_t, 16> dw = sw.template select<16, 2>(grp64);
              esimd::simd<uint32_t, 16> s_bits = dw << 16;
              esimd::simd<uint32_t, 16> z_bits = dw & 0xFFFF0000u;
              esimd::simd<float, 16> sc = s_bits.template bit_cast_view<float>();
              esimd::simd<float, 16> zp = z_bits.template bit_cast_view<float>();
              if (live < 16) {
                const esimd::simd<int32_t, 16> tr(0, 1);
                sc.merge(esimd::simd<float, 16>(0.f), tr >= live);
                zp.merge(esimd::simd<float, 16>(0.f), tr >= live);
              }
              esimd::simd<float, 128> s128, z128;
#pragma unroll
              for (int p = 0; p < 8; ++p) {
                s128.template select<16, 8>(p) = sc;
                z128.template select<16, 8>(p) = zp;
              }
              auto r2 = raw.template bit_cast_view<uint8_t, 16, kUw / 2>();
#pragma unroll
              for (int d4 = 0; d4 < kUdc; ++d4) {
                const esimd::simd<uint16_t, 128> bb = esimd::simd<uint8_t, 128>(r2.template select<16, 1, 8, 1>(0, d4 * 8));
                const esimd::simd<float, 128> lo = esimd::simd<uint16_t, 128>(bb & 15u);
                const esimd::simd<float, 128> hi = esimd::simd<uint16_t, 128>(bb >> 4);
                esimd::simd<bf16, kOp> b;
                b.template select<128, 2>(0) = esimd::simd<bf16, 128>(lo * s128 + z128);
                b.template select<128, 2>(1) = esimd::simd<bf16, 128>(hi * s128 + z128);
                const int dc = gw * kUdc + d4;
                if (isv) {
                  if (live < 16) b.merge(esimd::simd<bf16, kOp>(0.f), rowi >= live);
                  esimd::slm_block_store<bf16, kOp>(static_cast<uint32_t>(kVOff + (sub * kDc + dc) * kOpBytes), v_operand(b));
                } else {
                  esimd::slm_block_store<bf16, kOp>(static_cast<uint32_t>(kKOff + (dc * kSubs + sub) * kOpBytes), k_operand(b));
                }
              }
              continue;
            }
            if constexpr (V4) {
              if (isv) {  // a V unit = this sub's 16 tokens x 64 dims = 32 bytes of each 128-byte row; nibbles widened exactly
                esimd::simd<uint8_t, 16 * kUw / 2> raw = esimd::load_2d<uint8_t, kUw / 2, 16>(vp + slot * (kD / 2), kD / 2 - 1, kPage - 1, kD / 2 - 1, gw * kUw / 2, sub * 16);
                auto r2 = raw.template bit_cast_view<uint8_t, 16, kUw / 2>();
#pragma unroll
                for (int d4 = 0; d4 < kUdc; ++d4) {
                  const esimd::simd<int16_t, 128> bb = esimd::simd<uint8_t, 128>(r2.template select<16, 1, 8, 1>(0, d4 * 8));
                  const esimd::simd<int16_t, 128> lo = (bb & 15) - ((bb & 8) << 1), hi = (bb >> 4) - ((bb & 128) >> 3);
                  esimd::simd<bf16, kOp> b;
                  b.template select<128, 2>(0) = esimd::simd<float, 128>(lo);
                  b.template select<128, 2>(1) = esimd::simd<float, 128>(hi);
                  esimd::slm_block_store<bf16, kOp>(static_cast<uint32_t>(kVOffQ + (sub * kDc + gw * kUdc + d4) * kOpBytes), v_operand(b));
                }
                continue;
              }
            }
            if constexpr (I8) {
              const uint8_t *base = (isv ? vp : kp) + slot * kD;
              esimd::simd<uint8_t, 16 * kUw> raw = esimd::load_2d<uint8_t, kUw, 16>(base, kD - 1, kPage - 1, kD - 1, gw * kUw, sub * 16);
              if (QK && !isv) {  // s8 B operands: dword (d / 4) x 16 + token = 4 dims of one token, the 16 x 8-dword block transposed
                auto r32 = raw.template bit_cast_view<uint32_t, 16, 16>();
#pragma unroll
                for (int c2 = 0; c2 < 2; ++c2) {
                  esimd::simd<uint32_t, 128> kd = r32.template select<16, 1, 8, 1>(0, c2 * 8), bd;
#pragma unroll
                  for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
                  esimd::slm_block_store<uint32_t, 128>(static_cast<uint32_t>(kKOffQ + ((gw * 2 + c2) * kSubs + sub) * kOp8), bd);
                }
                continue;
              }
              auto r2 = raw.template bit_cast_view<int8_t, 16, kUw>();
#pragma unroll
              for (int d4 = 0; d4 < kUdc; ++d4) {
                const esimd::simd<int8_t, kOp> sb = r2.template select<16, 1, 16, 1>(0, d4 * 16);
                const esimd::simd<float, kOp> f = sb;
                esimd::simd<bf16, kOp> b = f;
                const int dc = gw * kUdc + d4;
                if (isv) {
                  b.merge(esimd::simd<bf16, kOp>(0.f), rowi >= live);
                  esimd::slm_block_store<bf16, kOp>(static_cast<uint32_t>(kVOffQ + (sub * kDc + dc) * kOpBytes), v_operand(b));
                } else {
                  esimd::slm_block_store<bf16, kOp>(static_cast<uint32_t>(kKOff + (dc * kSubs + sub) * kOpBytes), k_operand(b));
                }
              }
            } else {
              const uint16_t *base = reinterpret_cast<const uint16_t *>(isv ? vp : kp) + slot * kD;
              esimd::simd<uint16_t, 16 * kUw> raw = esimd::load_2d<uint16_t, kUw, 16>(base, kD * 2 - 1, kPage - 1, kD * 2 - 1, gw * kUw, sub * 16);
              auto r2 = raw.template bit_cast_view<uint16_t, 16, kUw>();
#pragma unroll
              for (int d2 = 0; d2 < kUdc; ++d2) {
                esimd::simd<uint16_t, kOp> sb = r2.template select<16, 1, 16, 1>(0, d2 * 16);
                const int dc = gw * kUdc + d2;
                if (isv) {
                  sb.merge(esimd::simd<uint16_t, kOp>(0), rowi >= live);
                  esimd::slm_block_store<bf16, kOp>(static_cast<uint32_t>(kVOff + (sub * kDc + dc) * kOpBytes), v_operand(sb.template bit_cast_view<bf16>()));
                } else {
                  esimd::slm_block_store<bf16, kOp>(static_cast<uint32_t>(kKOff + (dc * kSubs + sub) * kOpBytes), k_operand(sb.template bit_cast_view<bf16>()));
                }
              }
            }
          }
          esimd::barrier();  // the tile is staged
          if (w + kPfTiles < ntiles) {  // the units of the tile kPfTiles ahead into the caches while this one computes
            const size_t nslot = (static_cast<size_t>(page_of(tile_at(w + kPfTiles))) * hkv + kvh) * kPage;
            constexpr auto pfp = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
#pragma unroll 1
            for (int u = i; u < 2 * kUnits; u += NI) {
              const bool isv = u >= kUnits;
              const int uu = isv ? u - kUnits : u, sub = uu / (kD / kUw), gw = uu % (kD / kUw);
              if constexpr(SKIP) if(!(trained.subtiles[size_t(blk)*trained.pitch+w+1] & (1u<<sub))) continue;
              if constexpr (I4) {
                esimd::prefetch_2d<uint8_t, kUw / 2, 16>((isv ? vp : kp) + nslot * (kD / 2), kD / 2 - 1, kPage - 1, kD / 2 - 1, gw * (kUw / 2), sub * 16, pfp);
                if (gw == 0) {  // and the scales of its 16 tokens (128 bytes, read by every unit of the sub-tile)
                  const uint32_t *sp0 = reinterpret_cast<const uint32_t *>(isv ? vsp : ksp) + (nslot + sub * 16) * 2;
                  esimd::prefetch<uint32_t, 16>(sp0, pfp);
                  esimd::prefetch<uint32_t, 16>(sp0 + 16, pfp);
                }
              } else if constexpr (V4) {
                if (isv) esimd::prefetch_2d<uint8_t, kUw / 2, 16>(vp + nslot * (kD / 2), kD / 2 - 1, kPage - 1, kD / 2 - 1, gw * kUw / 2, sub * 16, pfp);
                else esimd::prefetch_2d<uint8_t, kUw, 16>(kp + nslot * kD, kD - 1, kPage - 1, kD - 1, gw * kUw, sub * 16, pfp);
              } else if constexpr (I8) {
                esimd::prefetch_2d<uint8_t, kUw, 16>((isv ? vp : kp) + nslot * kD, kD - 1, kPage - 1, kD - 1, gw * kUw, sub * 16, pfp);
              } else {
                esimd::prefetch_2d<uint16_t, kUw, 16>(reinterpret_cast<const uint16_t *>(isv ? vp : kp) + nslot * kD, kD * 2 - 1, kPage - 1, kD * 2 - 1, gw * kUw, sub * 16, pfp);
              }
            }
          }
          // Every item still participates in both page barriers and staging.
          // Only this bundle's private score/softmax/PV state can be skipped.
          if constexpr(SKIP) if(!active) continue;
          esimd::simd<float, kTile> ks(1.f), vs(1.f);
          if constexpr (I8) {
            ks = esimd::block_load<float, kTile>(ksp + slot);
            if constexpr (!V4) vs = esimd::block_load<float, kTile>(vsp + slot);  // V4: the scales are folded in P.V
          }
          // ---- q.k: S [sub][row][16 tokens] ----
          esimd::simd<float, kSubs * 128> S(-INFINITY);
#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
            if (sub * 16 < nt && (!SKIP || (active & (1u<<sub)))) {
              if constexpr (QK == 0) {
                esimd::simd<float, 128> cc(0.f);
#pragma unroll
                for (int dc = 0; dc < kDc; ++dc) {
                  const esimd::simd<bf16, kOp> b = esimd::slm_block_load<bf16, kOp>(static_cast<uint32_t>(kKOff + (dc * kSubs + sub) * kOpBytes));
                  const esimd::simd<bf16, 128> aa = qa.template select<128, 1>(dc * 128);
                  cc = xmx::dpas<8, 8, float, float, bf16, bf16>(cc, b, aa);
                }
                S.template select<128, 1>(sub * 128) = cc;
              } else if constexpr (QK == 1) {
                esimd::simd<int32_t, 128> cc(0);
#pragma unroll
                for (int c8 = 0; c8 < kC8; ++c8) {
                  const esimd::simd<int8_t, kOp8> b = esimd::slm_block_load<int8_t, kOp8>(static_cast<uint32_t>(kKOffQ + (c8 * kSubs + sub) * kOp8));
                  cc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, kOp8, 256>(
                      cc, b, qa8.template select<256, 1>(c8 * 256));
                }
                S.template select<128, 1>(sub * 128) = cc;
              } else {
                esimd::simd<int32_t, 128> ch(0), cl(0);
#pragma unroll
                for (int c8 = 0; c8 < kC8; ++c8) {
                  const esimd::simd<int8_t, kOp8> b = esimd::slm_block_load<int8_t, kOp8>(static_cast<uint32_t>(kKOffQ + (c8 * kSubs + sub) * kOp8));
                  const esimd::simd<int8_t, 256> al = esimd::slm_block_load<int8_t, 256>(static_cast<uint32_t>(kQlOff + (i * kC8 + c8) * 256));
                  ch = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, kOp8, 256>(
                      ch, b, qa8.template select<256, 1>(c8 * 256));
                  cl = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, kOp8, 256>(cl, b, al);
                }
                S.template select<128, 1>(sub * 128) = esimd::simd<float, 128>(ch) + esimd::simd<float, 128>(cl) * (1.f / 127.f);
              }
            }
          }
          // ---- online softmax per row; P (x the V scale) back into S ----
          // Every token of the tile is before the block and inside every row's window: no row masks anything (the same bits, no mask work)
          bool open = !TRAINED && t0 + kTile <= (tree_ancm ? tree_p0 : p0);
          if constexpr (FL) open = open && (win <= 0 || t0 > esimd::hmax<int32_t>(wpos) - win);
          esimd::simd<float, 8> alv;
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            esimd::simd<float, kTile> sv;
#pragma unroll
            for (int sub = 0; sub < kSubs; ++sub) sv.template select<16, 1>(sub * 16) = S.template select<16, 1>(sub * 128 + r * 16);
            if constexpr (QK) sv = sv * (static_cast<float>(sq[r]) * kmul);
            else sv = sv * kmul;
            if constexpr (I8) sv *= ks;
            const int rp = rpos[r];
            esimd::simd_mask<kTile> dead(0);
            if (!open) {
              dead = (ti + t0 > rp) | (ti >= nt);
              if (treeg) {  // a block slot that is not this row's ancestor or itself
                const int tp0 = tree_ancm ? tree_p0 : p0;
                const esimd::simd<int32_t, kTile> rel = ti + (t0 - tp0);
                esimd::simd<int32_t, kTile> rc = rel;
                rc.merge(esimd::simd<int32_t, kTile>(0), rel < 0);
                rc.merge(esimd::simd<int32_t, kTile>(31), rel > 31);
                const esimd::simd<uint32_t, kTile> bit = (esimd::simd<uint32_t, kTile>(static_cast<uint32_t>(ancm[r])) >> esimd::simd<uint32_t, kTile>(rc)) & 1u;
                dead |= (rel >= 0) & (bit == 0u);
              }
              if constexpr (TRAINED) {
                const int j = rg * 8 + r;
                const size_t rr = r0 + (j < nrows ? j : 0);
                const uint32_t bits = trained.masks[rr * trained.pitch + tile];
                const esimd::simd<uint32_t, kTile> block = esimd::simd<uint32_t, kTile>(0, 1) >> 2;
                dead |= ((esimd::simd<uint32_t, kTile>(bits) >> block) & 1u) == 0u;
              }
              if constexpr (FL) {
                const int wp = wpos[r];
                if (win > 0) dead |= ti + t0 <= wp - win;  // before the row's window (tree-depth exact)
              }
              sv.merge(esimd::simd<float, kTile>(-INFINITY), dead);
            }
            const float mt = esimd::hmax<float>(sv);
            const float mo = m_run[r];
            float mn = mo > mt ? mo : mt;
            if constexpr (FL || TRAINED) mn = mn == -INFINITY ? 0.f : mn;  // no live token yet: the state stays (exp(-inf) = 0)
            else if (part) mn = mn == -INFINITY ? 0.f : mn;     // a tail unit's range may hold none of a row's tokens
            const esimd::simd<float, 1> al = esimd::exp(esimd::simd<float, 1>(mo - mn));  // 0 on the first tile
            esimd::simd<float, kTile> pe = esimd::exp(sv - mn);
            if (!open) pe.merge(esimd::simd<float, kTile>(0.f), dead);
            l_run[r] = l_run[r] * static_cast<float>(al[0]) + esimd::reduce<float>(pe, std::plus<>());
            if constexpr (FL || TRAINED) m_run[r] = mo > mt ? mo : mt;
            else m_run[r] = part ? (mo > mt ? mo : mt) : mn;
            if constexpr (I8 && !V4) {
              pe *= vs;
              if (!open) pe.merge(esimd::simd<float, kTile>(0.f), dead);  // an unwritten slot's scale may be anything
            }
#pragma unroll
            for (int sub = 0; sub < kSubs; ++sub) S.template select<16, 1>(sub * 128 + r * 16) = pe.template select<16, 1>(sub * 16);
            alv[r] = al[0];
          }
          if ((alv != 1.f).any()) {  // o rescaled only when a running max moved (x 1 changes no bits)
            esimd::simd<float, 128> ar;
#pragma unroll
            for (int r = 0; r < 8; ++r) ar.template select<16, 1>(r * 16) = static_cast<float>(alv[r]);
#pragma unroll
            for (int dc = 0; dc < kDc; ++dc) oa.template select<128, 1>(dc * 128) *= ar;
          }
          // ---- P.V on all 256 dims ----
#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
            if (sub * 16 >= nt || (SKIP && !(active & (1u<<sub)))) continue;
            const esimd::simd<float, 128> pw = S.template select<128, 1>(sub * 128);
            if constexpr (V4) {
              // P x each token's scale of a 32-dim group (fp32, then the hi / lo split: the decode kernel's fold),
              // groups g = chunks 2 g, 2 g + 1; scales of tokens past the block's range masked (unwritten slots: any bits)
              esimd::simd<uint32_t, 64> sw = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(vsp) + (slot + sub * 16) * 4);
              const esimd::simd<int32_t, 16> tk = esimd::simd<int32_t, 16>(0, 1) + sub * 16;
#pragma unroll
              for (int g = 0; g < kD / 32; ++g) {
                esimd::simd<uint32_t, 16> dw = sw.template select<16, 4>(g / 2);
                esimd::simd<uint32_t, 16> sb = (g & 1) ? esimd::simd<uint32_t, 16>(dw & 0xFFFF0000u) : esimd::simd<uint32_t, 16>(dw << 16);
                esimd::simd<float, 16> sc = sb.template bit_cast_view<float>();
                sc.merge(esimd::simd<float, 16>(0.f), tk >= nt);
                esimd::simd<float, 128> pg, pwv = pw;
#pragma unroll
                for (int r = 0; r < 8; ++r) pg.template select<16, 1>(r * 16) = pwv.template select<16, 1>(r * 16) * sc;
                const esimd::simd<bf16, 128> gh = pg;
                const esimd::simd<bf16, 128> gl = pg - esimd::simd<float, 128>(gh);
#pragma unroll
                for (int dc = 2 * g; dc < 2 * g + 2; ++dc) {
                  const esimd::simd<bf16, kOp> b = esimd::slm_block_load<bf16, kOp>(static_cast<uint32_t>(kVOffQ + (sub * kDc + dc) * kOpBytes));
                  esimd::simd<float, 128> o8 = oa.template select<128, 1>(dc * 128);
                  o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, b, gh);
                  if constexpr (LO) o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, b, gl);
                  oa.template select<128, 1>(dc * 128) = o8;
                }
              }
              continue;
            }
            const esimd::simd<bf16, 128> ph = pw;
            const esimd::simd<bf16, 128> pl = pw - esimd::simd<float, 128>(ph);
#pragma unroll
            for (int dc = 0; dc < kDc; ++dc) {
              const esimd::simd<bf16, kOp> b = esimd::slm_block_load<bf16, kOp>(static_cast<uint32_t>(kVOffQ + (sub * kDc + dc) * kOpBytes));
              esimd::simd<float, 128> o8 = oa.template select<128, 1>(dc * 128);
              o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, b, ph);
              if constexpr (LO) o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, b, pl);
              oa.template select<128, 1>(dc * 128) = o8;
            }
          }
        }
        if (part) {  // the unit's partial: o unnormalised, m, l (merged by attn_fa_merge)
          float *pb = tbuf + (static_cast<size_t>(tu * split + sp) * NI + i) * kPart;
#pragma unroll
          for (int dc = 0; dc < kDc; ++dc) esimd::block_store<float, 128>(pb + dc * 128, oa.template select<128, 1>(dc * 128));
          esimd::block_store<float, 8>(pb + 8 * kD, m_run);
          esimd::block_store<float, 8>(pb + 8 * kD + 8, l_run);
          return;
        }
        // ---- finish: o / l, bf16, gate ----
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int j = rg * 8 + r;
          if (j >= nrows) continue;
          const int row = r0 + j, hh = kvh * G + h;
          float L = l_run[r], E = 1.f;
          if constexpr (FL) {
            if (sinks) {  // the sink in the denominator (merge_sp's expression): M = max(m, sink)
              const float sk = static_cast<float>(sinks[hh]), mr = m_run[r], M = mr > sk ? mr : sk;
              esimd::simd<float, 2> ex;
              ex[0] = mr - M;
              ex[1] = sk - M;
              const esimd::simd<float, 2> ee = esimd::exp(ex);
              E = ee[0];
              L = L * E + static_cast<float>(ee[1]);
            }
          }
          bf16 *op = attn + (static_cast<size_t>(row) * hq + hh) * kD;
          if constexpr (V4) {
            if (vrot) {  // o / l per 32-dim block, rotated back, bf16, x the gate (int8-v4: no window, the gate)
              const float *gp = y + static_cast<size_t>(row) * ldy + hh * 2 * kD + kD;
#pragma unroll
              for (int dp = 0; dp < kDc; dp += 2) {
                esimd::simd<float, 32> x;
                x.template select<16, 1>(0) = oa.template select<16, 1>(dp * 128 + r * 16);
                x.template select<16, 1>(16) = oa.template select<16, 1>((dp + 1) * 128 + r * 16);
                vrot_finish_gated(x, L, gp + dp * 16, op + dp * 16);
              }
              continue;
            }
          }
#pragma unroll
          for (int dc = 0; dc < kDc; ++dc) {
            const esimd::simd<float, 16> ov = oa.template select<16, 1>(dc * 128 + r * 16);
            esimd::simd<float, 16> a;
            if constexpr (FL) a = esimd::simd<bf16, 16>(ov * E / L);
            else a = esimd::simd<bf16, 16>(ov / L);
            if constexpr (kGate) {
              const float *gp = y + static_cast<size_t>(row) * ldy + hh * 2 * kD + kD;
              const esimd::simd<float, 16> gt = esimd::simd<bf16, 16>(esimd::block_load<float, 16>(gp + dc * 16));
              const esimd::simd<float, 16> sg = esimd::simd<bf16, 16>(esimd::simd<float, 16>(1.f) / (esimd::simd<float, 16>(1.f) + esimd::exp(-gt)));
              esimd::block_store<bf16, 16>(op + dc * 16, esimd::simd<bf16, 16>(a * sg));
            } else {
              esimd::block_store<bf16, 16>(op + dc * 16, esimd::simd<bf16, 16>(a));
            }
          }
        }
      });
}

// ---- int4 KV at head_dim 128 (arch muse), the codes kept as integers ----
// attn_fa widens every int4 K / V tile to bf16 (code x scale + min, rounded) before its DPAS; on a deep context that unpacking and the
// bf16 q.k are most of the time. Here a tile keeps its codes c (0..15) and the scales s / minima z (per token and 64 dims) move out:
//   q.k   q as 12 bits per (row, head) in three 4-bit planes x the codes on 4 x 4 bit DPAS, 64 dims per call:
//         q.k = sum over the two 64-dim halves of s[t] (q.c) + z[t] sum(q). A transposed dword load of the stored codes is that DPAS's
//         operand as it lies (8 dims per token and dword), so K is staged unconverted.
//   P.V   P x s[t] per half (bf16) x the codes as bf16. 16 + c is exact in bf16 and one integer op away
//         (bits 0x4180 + (c << 3)). The 16 and z fold in per row through the same rounded operand: P s (16 + c) + P s (z / s - 16), so P's
//         rounding error meets the value itself and not the offset. z / s - 16 and 1 / s (its sum is the softmax's sum P) are columns of one
//         more DPAS operand per 16 tokens and half (Z, hi + lo).
// Tiles are staged ahead in batches of TB (SLM holds two batches): the next batch is staged while this one is computed, one barrier
// per batch.
// Rows, masks, the online softmax, the tail split and its merge are attn_fa's.
// PL: the tile in four pipelined blocks of 16 tokens: a block's q.k runs on the matrix engines while the one before it goes through the softmax, and its P.V while
// the next one does. Tile by tile (PL off) all threads of a core are in the same phase, and the matrix and the vector work add up.
template <int G, int QB, bool FL, bool PL>
class GqaMuseI4K;
template <int G, int QB, bool FL, bool PL = false>
sycl::event attn_i4(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *pos_word, const bf16 *qb, bf16 *attn, FaTail tp) {
  constexpr int D = 128, kDc = 8, NI = (QB / 8) * G;
  static_assert(NI <= 32);
  constexpr int kBufBytes = (2 * kSubs + kSubs * kDc + 2 * kSubs) * 512;  // K [half][sub] 4 KB, V [sub][dc] 16 KB, Z [sub][half] 4 KB
  constexpr int kVOffI = 2 * kSubs * 512;
  constexpr int kZOffI = kVOffI + kSubs * kDc * 512;
  constexpr int kKU = 2 * kSubs, kVU = 4 * kSubs, kU = kKU + kVU + kSubs;  // staging units: K (sub, half), V (sub, 32 dims), Z (sub)
  constexpr float kmul = 0.08838834764831845f;  // 1 / sqrt(128)
  constexpr int kPart = 8 * D + 16;
  constexpr float kTinyS = 1.f / 1024;  // a constant group's scale (stored 0, codes 0)
  constexpr int TB = NI == 32 ? 2 : 1;  // one 32-item group per core may take 96 KB of SLM; two of 16 items 48 KB each
  constexpr int kPfTiles = 2 * TB + 1;  // prefetch distance (the next batch is staged already)
  const int seg_m = g_fa_dec.seg_m;
  const int32_t *seg_rec = g_fa_dec.seg_rec;
  const int hq = s.hq(), hkv = s.hkv(), blocks = seg_m > 0 ? (m / seg_m) : ((m + QB - 1) / QB);
  const uint8_t *kp = c.k, *vp = c.v;
  const uint32_t *ksp = reinterpret_cast<const uint32_t *>(c.ks), *vsp = reinterpret_cast<const uint32_t *>(c.vs);
  const int32_t *pages0 = c.pages, *tree_rec = g_fa_dec.tree_rec;
  const uint32_t *tree_ancm = g_fa_dec.tree_ancm;
  const int32_t *tree_depths = g_fa_dec.tree_depths;
  const int slot_pg = g_fa_dec.slot_pages;
  const int win = FL ? s.window : 0, ring = FL ? c.ring_pages : 0;
  const int W = blocks * hkv, tail = tp.tail, split = tail ? tp.split : 1, whole = W - tail;
  float *tbuf = tp.buf;
  return q.parallel_for<GqaMuseI4K<G, QB, FL, PL>>(
      sycl::nd_range<1>(static_cast<size_t>(whole + tail * split) * NI, NI), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<2 * TB * kBufBytes>();
        const int gg = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
        const bool part = gg >= whole;
        const int tu = part ? (gg - whole) / split : 0, sp = part ? (gg - whole) % split : 0;
        const int g = part ? whole + tu : gg;
        const int blk = g / hkv, kvh = g % hkv;
        const int r0 = seg_m > 0 ? blk * seg_m : blk * QB;
        const int nrows = seg_m > 0 ? seg_m : (m - r0 < QB ? m - r0 : QB);
        const int32_t *srec = seg_rec ? seg_rec + static_cast<size_t>(blk) * kSegRec : nullptr;
        const int tree_p0 = srec ? srec[kSegPos] : pos_word[0];
        const int p0 = srec ? srec[kSegPos] : (pos_word[0] + r0);
        const int32_t *pages = srec ? (pages0 + static_cast<size_t>(srec[kSegSlot]) * slot_pg) : pages0;
        const int ntok = p0 + nrows;
        int ntiles = (ntok + kTile - 1) / kTile, tlo = 0;
        if constexpr (FL) {
          const int win_p0 = tree_ancm ? tree_p0 : p0;
          tlo = win > 0 && win_p0 + 1 > win ? (win_p0 + 1 - win) / kTile : 0;
          if (tlo > ntiles) tlo = ntiles;
        }
        if (part) {
          const int t00 = tlo, span = ntiles - t00;
          tlo = t00 + span * sp / split;
          ntiles = t00 + span * (sp + 1) / split;
        }
        auto slot_of = [&](int t) SYCL_ESIMD_FUNCTION {
          return (static_cast<size_t>(FL && ring > 0 ? pages[t % ring] : pages[t]) * hkv + kvh) * kPage;
        };
        const int rg = i / G, h = i % G;
        esimd::simd<uint8_t, 2 * 256> q0, q1, q2;  // the 12-bit codes' planes, low to high [half][row][64 dims]
        esimd::simd<float, 8> sq;             // the row's q scale x 1 / sqrt(D)
        esimd::simd<float, 16> qs;            // [half][row] sum of the row's codes
        esimd::simd<int32_t, 8> rpos, wpos(0);
        esimd::simd<uint32_t, 8> ancm(0xffffffffu);
        bool treeg = false;
        uint64_t tw_val = 0;
        if (tree_ancm && tree_depths) {
          treeg = true;
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int j = rg * 8 + r, jj = j < nrows ? j : 0;
            ancm[r] = tree_ancm[r0 + jj];
          }
        } else {
          const int32_t *tr = srec ? (tree_rec ? srec : nullptr) : tree_rec;
          if (tr) {
            tw_val = rec_word(tr, kSegTree, kSegTreeHi);
            treeg = (tw_val & kTreeFlag) != 0;
            if (treeg) {
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                uint32_t a = 0;
                int u = rg * 8 + r < nrows ? rg * 8 + r : 0;
                for (int d = 0; d < kTreeRows && u >= 0; ++d) a |= 1u << u, u = tree_parent(tw_val, u);
                ancm[r] = a;
              }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int j = rg * 8 + r, jj = j < nrows ? j : 0;
          rpos[r] = p0 + jj;
          wpos[r] = (FL && treeg) ? (tree_depths ? (tree_p0 + tree_depths[r0 + jj]) : (p0 + tree_depth(tw_val, jj))) : (p0 + jj);
          esimd::simd<float, D> f = esimd::block_load<bf16, D>(qb + (static_cast<size_t>(r0 + jj) * hq + kvh * G + h) * D);
          const float amax = esimd::hmax<float>(esimd::abs(f));
          const float inv = amax > 0.f ? 2047.f / amax : 0.f;
          esimd::simd<float, D> x = esimd::rnde<float, D>(f * inv);
          x = esimd::max(esimd::min(x, 2047.f), -2047.f);
          esimd::simd<int16_t, D> v = x;
          esimd::simd<uint16_t, D> u = v.template bit_cast_view<uint16_t>();
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            esimd::simd<uint16_t, 32> a = u.template select<32, 2>(hf * 64), b = u.template select<32, 2>(hf * 64 + 1);
            const int at = hf * 256 + r * 32;
            q0.template select<32, 1>(at) = esimd::simd<uint8_t, 32>((a & 15) | ((b & 15) << 4));
            q1.template select<32, 1>(at) = esimd::simd<uint8_t, 32>(((a >> 4) & 15) | (b & 0xf0));
            q2.template select<32, 1>(at) = esimd::simd<uint8_t, 32>(((a >> 8) & 15) | ((b >> 4) & 0xf0));
            qs[hf * 8 + r] = esimd::reduce<float>(esimd::simd<float, 64>(x.template select<64, 1>(hf * 64)), std::plus<>());
          }
          sq[r] = amax * (kmul / 2047.f);
        }
        constexpr auto pfp = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
        auto stage = [&](int w0) SYCL_ESIMD_FUNCTION {  // the batch w0 .. w0 + TB - 1
#pragma unroll 1
          for (int uu = i; uu < TB * kU; uu += NI) {
            const int w = w0 + uu / kU, u = uu % kU;
            if (w >= ntiles) break;
            const size_t slot = slot_of(w);
            const uint32_t boff = static_cast<uint32_t>(((w - tlo) % (2 * TB)) * kBufBytes);
            if (u < kKU) {  // 16 tokens x 64 dims: a transposed dword load is [8 dims][token]
              const int sub = u >> 1, half = u & 1;
              esimd::simd<uint32_t, 128> raw =
                  esimd::load_2d<uint32_t, 8, 16, 1, true>(reinterpret_cast<const uint32_t *>(kp + slot * (D / 2)), D / 2 - 1, kPage - 1, D / 2 - 1, half * 8, sub * 16);
              esimd::slm_block_store<uint32_t, 128>(boff + static_cast<uint32_t>((half * kSubs + sub) * 512), raw);
            } else if (u >= kKU + kVU) {  // Z: columns z / s - 16 (hi, lo), 1 / s (hi, lo) of 16 tokens (one past the block's rows: 0)
              const int sub = u - kKU - kVU, live = ntok - w * kTile - sub * 16;
              esimd::simd<uint32_t, 32> vw = esimd::block_load<uint32_t, 32>(vsp + (slot + sub * 16) * 2);
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                esimd::simd<uint32_t, 16> d = vw.template select<16, 2>(hf);
                esimd::simd<uint32_t, 16> sb = d << 16, zb = d & 0xffff0000u;
                esimd::simd<float, 16> sc = sb.template bit_cast_view<float>(), z = zb.template bit_cast_view<float>();
                sc.merge(kTinyS, sc == 0.f);
                esimd::simd<float, 16> rs = esimd::inv(sc);
                z = z * rs - 16.f;
                if (live < 16) {
                  esimd::simd_mask<16> off = esimd::simd<int32_t, 16>(0, 1) >= live;
                  z.merge(0.f, off), rs.merge(0.f, off);
                }
                esimd::simd<bf16, 64> rows;  // [column][token]
                esimd::simd<bf16, 16> zh = z, rh = rs;
                rows.template select<16, 1>(0) = zh, rows.template select<16, 1>(16) = esimd::simd<bf16, 16>(z - esimd::simd<float, 16>(zh));
                rows.template select<16, 1>(32) = rh, rows.template select<16, 1>(48) = esimd::simd<bf16, 16>(rs - esimd::simd<float, 16>(rh));
                esimd::simd<bf16, 256> b(0.f);
#pragma unroll
                for (int t2 = 0; t2 < 8; ++t2) {
                  b.template select<4, 2>(t2 * 32) = rows.template select<4, 16>(2 * t2);
                  b.template select<4, 2>(t2 * 32 + 1) = rows.template select<4, 16>(2 * t2 + 1);
                }
                esimd::slm_block_store<bf16, 256>(boff + static_cast<uint32_t>(kZOffI + (sub * 2 + hf) * 512), b);
              }
            } else {  // 16 tokens x 32 dims -> two P.V operands, token pairs interleaved, 16 + code in bf16
              const int v = u - kKU, sub = v >> 2, q32 = v & 3;
              esimd::simd<uint8_t, 256> raw = esimd::load_2d<uint8_t, 16, 16>(vp + slot * (D / 2), D / 2 - 1, kPage - 1, D / 2 - 1, q32 * 16, sub * 16);
#pragma unroll
              for (int d2 = 0; d2 < 2; ++d2) {
                esimd::simd<uint16_t, 256> b;
#pragma unroll
                for (int t2 = 0; t2 < 8; ++t2) {
                  esimd::simd<uint32_t, 8> a0 = raw.template select<8, 1>((2 * t2) * 16 + d2 * 8), a1 = raw.template select<8, 1>((2 * t2 + 1) * 16 + d2 * 8);
                  esimd::simd<uint32_t, 8> pr = a0 | (a1 << 16);  // per byte pair: dims 2j (low nibbles), 2j + 1 (high) of both tokens
                  auto o32 = b.template select<32, 1>(t2 * 32).template bit_cast_view<uint32_t>();
                  o32.template select<8, 2>(0) = ((pr & 0x000f000fu) << 3) + 0x41804180u;
                  o32.template select<8, 2>(1) = ((pr & 0x00f000f0u) >> 1) + 0x41804180u;
                }
                esimd::slm_block_store<uint16_t, 256>(boff + static_cast<uint32_t>(kVOffI + (sub * kDc + q32 * 2 + d2) * 512), b);
              }
            }
          }
        };
        auto prefetch = [&](int w) SYCL_ESIMD_FUNCTION {
          const size_t slot = slot_of(w);
#pragma unroll 1
          for (int u = i; u < 32; u += NI) {  // K and V are 64 lines of 64 bytes each, their scales 8 each
            const int y = (u & 15) * 4;
            esimd::prefetch_2d<uint8_t, 64, 4>((u < 16 ? kp : vp) + slot * (D / 2), D / 2 - 1, kPage - 1, D / 2 - 1, 0, y, pfp);
            if ((u & 15) < 8) esimd::prefetch<uint32_t, 16>((u < 16 ? ksp : vsp) + slot * 2 + (u & 15) * 16, pfp);
          }
        };
        esimd::simd<float, kDc * 128> oa(0.f);  // [dc][row][16 dims]
        esimd::simd<float, 256> zl(0.f);        // [half][row][Z's columns]: the minima's sums, sum P
        esimd::simd<float, 8> m_run(-INFINITY);
        esimd::simd<int32_t, kTile> ti(0, 1);
        if (tlo < ntiles) {
#pragma unroll 1
          for (int w = tlo + 1; w < tlo + kPfTiles && w < ntiles; ++w) prefetch(w);
          stage(tlo);
        }
        esimd::barrier();
#pragma unroll 1
        for (int w = tlo; w < ntiles; ++w) {
          if (w + kPfTiles < ntiles) prefetch(w + kPfTiles);
          if ((w - tlo) % TB == 0 && w + TB < ntiles) stage(w + TB);
          const uint32_t boff = static_cast<uint32_t>(((w - tlo) % (2 * TB)) * kBufBytes);
          const int t0 = w * kTile, nt = ntok - t0 < kTile ? ntok - t0 : kTile;
          const size_t slot = slot_of(w);
          bool open = t0 + kTile <= (tree_ancm ? tree_p0 : p0);
          if constexpr (FL) open = open && (win <= 0 || t0 > esimd::hmax<int32_t>(wpos) - win);
          constexpr auto u4 = xmx::dpas_argument_type::u4, s4 = xmx::dpas_argument_type::s4;
          esimd::simd<uint8_t, 512> kb0, kb1;           // (PL) the next block's K, half 0 and 1
          esimd::simd<int32_t, 128> c0, c1, n0, n1;     // q.k in integers: this block's, the next one's
          auto qk_hi = [&](int sub) SYCL_ESIMD_FUNCTION {
            kb0 = esimd::slm_block_load<uint8_t, 512>(boff + static_cast<uint32_t>(sub * 512));
            kb1 = esimd::slm_block_load<uint8_t, 512>(boff + static_cast<uint32_t>((kSubs + sub) * 512));
            const esimd::simd<int32_t, 128> zero(0);
            n0 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t, u4, s4, 128, 512, 256>(zero, kb0, esimd::simd<int8_t, 256>(q2.template select<256, 1>(0).template bit_cast_view<int8_t>()));
            n1 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t, u4, s4, 128, 512, 256>(zero, kb1, esimd::simd<int8_t, 256>(q2.template select<256, 1>(256).template bit_cast_view<int8_t>()));
          };
          auto qk_next = [&](const esimd::simd<uint8_t, 512> &qp) SYCL_ESIMD_FUNCTION {
            esimd::simd<uint8_t, 512> pl = qp;
            n0 = n0 << 4;
            n0 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, u4, u4, 128, 512, 256>(n0, kb0, esimd::simd<uint8_t, 256>(pl.template select<256, 1>(0)));
            n1 = n1 << 4;
            n1 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, u4, u4, 128, 512, 256>(n1, kb1, esimd::simd<uint8_t, 256>(pl.template select<256, 1>(256)));
          };
          // the tile's scales and minima [half][token]; a slot past the block's rows may hold anything: 0
          esimd::simd<float, 2 * kTile> ks, kz, vs;
          {
            esimd::simd<uint32_t, 128> kw = esimd::block_load<uint32_t, 128>(ksp + slot * 2), vw = esimd::block_load<uint32_t, 128>(vsp + slot * 2);
            if constexpr (PL) qk_hi(0), qk_next(q1), qk_next(q0);  // (issued while the scales are on their way)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              esimd::simd<uint32_t, kTile> a = kw.template select<kTile, 2>(hf), b = vw.template select<kTile, 2>(hf);
              esimd::simd<uint32_t, kTile> as = a << 16, az = a & 0xffff0000u, bs = b << 16;
              bs.merge(sycl::bit_cast<uint32_t>(kTinyS), bs == 0u);
              if (!open) {
                const esimd::simd_mask<kTile> off = ti >= nt;
                as.merge(0u, off), az.merge(0u, off), bs.merge(0u, off);
              }
              ks.template select<kTile, 1>(hf * kTile) = as.template bit_cast_view<float>();
              kz.template select<kTile, 1>(hf * kTile) = az.template bit_cast_view<float>();
              vs.template select<kTile, 1>(hf * kTile) = bs.template bit_cast_view<float>();
            }
          }
          if constexpr (PL) {
#pragma unroll
            for (int sub = 0; sub < kSubs; ++sub) {
              const bool more = sub + 1 < kSubs;
              c0 = n0, c1 = n1;
              if (more) qk_hi(sub + 1);
              esimd::simd<float, 128> sc;
              {
                const esimd::simd<float, 128> f0 = c0, f1 = c1;
                esimd::simd<float, 128> g0 = f0, g1 = f1;
                const esimd::simd<float, 16> s0 = ks.template select<16, 1>(sub * 16), s1 = ks.template select<16, 1>(kTile + sub * 16);
                const esimd::simd<float, 16> z0 = kz.template select<16, 1>(sub * 16), z1 = kz.template select<16, 1>(kTile + sub * 16);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                  esimd::simd<float, 16> a = g0.template select<16, 1>(r * 16) * s0 + z0 * static_cast<float>(qs[r]);
                  a += g1.template select<16, 1>(r * 16) * s1 + z1 * static_cast<float>(qs[8 + r]);
                  sc.template select<16, 1>(r * 16) = a * static_cast<float>(sq[r]);
                }
              }
              if (more) qk_next(q1);
              if (!open) {
                const esimd::simd<int32_t, 16> tk = esimd::simd<int32_t, 16>(0, 1) + sub * 16;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                  esimd::simd_mask<16> dd = (tk + t0 > static_cast<int>(rpos[r])) | (tk >= nt);
                  if (treeg) {
                    const esimd::simd<int32_t, 16> rel = tk + (t0 - (tree_ancm ? tree_p0 : p0));
                    const esimd::simd<int32_t, 16> rc = esimd::min(esimd::max(rel, esimd::simd<int32_t, 16>(0)), esimd::simd<int32_t, 16>(31));
                    const esimd::simd<uint32_t, 16> bit = (esimd::simd<uint32_t, 16>(static_cast<uint32_t>(ancm[r])) >> esimd::simd<uint32_t, 16>(rc)) & 1u;
                    dd |= (rel >= 0) & (bit == 0u);
                  }
                  if constexpr (FL) {
                    if (win > 0) dd |= tk + t0 <= static_cast<int>(wpos[r]) - win;
                  }
                  sc.template select<16, 1>(r * 16).merge(esimd::simd<float, 16>(-INFINITY), dd);
                }
              }
              esimd::simd<float, 8> mt;
              {
                const esimd::simd<float, 64> x1 = esimd::max<float, 64>(sc.template select<64, 2>(0), sc.template select<64, 2>(1));
                esimd::simd<float, 64> y1 = x1;
                esimd::simd<float, 32> x2 = esimd::max<float, 32>(y1.template select<32, 2>(0), y1.template select<32, 2>(1));
                esimd::simd<float, 16> x3 = esimd::max<float, 16>(x2.template select<16, 2>(0), x2.template select<16, 2>(1));
                mt = esimd::max<float, 8>(x3.template select<8, 2>(0), x3.template select<8, 2>(1));
              }
              if ((mt > m_run).any()) {
                const esimd::simd<float, 8> mx = esimd::max<float, 8>(m_run, mt);
                esimd::simd<float, 8> to = mx;
                to.merge(0.f, mx == -INFINITY);  // (a row still without a token: exp(-inf - 0) = 0, where -inf - -inf is a NaN)
                const esimd::simd<float, 8> alv = esimd::exp<float, 8>(m_run - to);
                m_run = mx;
                esimd::simd<float, 128> ar;
#pragma unroll
                for (int r = 0; r < 8; ++r) ar.template select<16, 1>(r * 16) = static_cast<float>(alv[r]);
#pragma unroll
                for (int dc = 0; dc < kDc; ++dc) oa.template select<128, 1>(dc * 128) *= ar;
                zl.template select<128, 1>(0) *= ar, zl.template select<128, 1>(128) *= ar;
              }
              if (more) qk_next(q0);
              esimd::simd<float, 8> mn = m_run;
              mn.merge(0.f, m_run == -INFINITY);
              esimd::simd<bf16, 128> p0b, p1b;
              const esimd::simd<float, 16> v0 = vs.template select<16, 1>(sub * 16), v1 = vs.template select<16, 1>(kTile + sub * 16);
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                const esimd::simd<float, 16> pe = esimd::exp<float, 16>(sc.template select<16, 1>(r * 16) - static_cast<float>(mn[r]));  // exp(-inf) = 0: the masked tokens
                const esimd::simd<bf16, 16> a0 = pe * v0, a1 = pe * v1;
                p0b.template select<16, 1>(r * 16) = a0, p1b.template select<16, 1>(r * 16) = a1;
              }
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {  // five operands at once, then their products
                esimd::simd<bf16, 256> bz = esimd::slm_block_load<bf16, 256>(boff + static_cast<uint32_t>(kZOffI + (sub * 2 + hf) * 512));
                esimd::simd<bf16, 256> b0 = esimd::slm_block_load<bf16, 256>(boff + static_cast<uint32_t>(kVOffI + (sub * kDc + hf * 4) * 512));
                esimd::simd<bf16, 256> b1 = esimd::slm_block_load<bf16, 256>(boff + static_cast<uint32_t>(kVOffI + (sub * kDc + hf * 4 + 1) * 512));
                esimd::simd<bf16, 256> b2 = esimd::slm_block_load<bf16, 256>(boff + static_cast<uint32_t>(kVOffI + (sub * kDc + hf * 4 + 2) * 512));
                esimd::simd<bf16, 256> b3 = esimd::slm_block_load<bf16, 256>(boff + static_cast<uint32_t>(kVOffI + (sub * kDc + hf * 4 + 3) * 512));
                const esimd::simd<bf16, 128> pp = hf ? p1b : p0b;
                auto acc = [&](auto view, esimd::simd<bf16, 256> &op) SYCL_ESIMD_FUNCTION {
                  esimd::simd<float, 128> o8 = view;
                  view = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, op, pp);
                };
                acc(zl.template select<128, 1>(hf * 128), bz);
                acc(oa.template select<128, 1>((hf * 4) * 128), b0), acc(oa.template select<128, 1>((hf * 4 + 1) * 128), b1);
                acc(oa.template select<128, 1>((hf * 4 + 2) * 128), b2), acc(oa.template select<128, 1>((hf * 4 + 3) * 128), b3);
              }
            }
          } else {
          // ---- q.k ----
          esimd::simd<float, kSubs * 128> S;  // [sub][row][16 tokens]
#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
            esimd::simd<float, 128> acc(0.f);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              esimd::simd<int32_t, 128> ch(0);
              esimd::simd<uint8_t, 512> b = esimd::slm_block_load<uint8_t, 512>(boff + static_cast<uint32_t>((hf * kSubs + sub) * 512));
              constexpr auto u4 = xmx::dpas_argument_type::u4, s4 = xmx::dpas_argument_type::s4;
              ch = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t, u4, s4, 128, 512, 256>(
                  ch, b, esimd::simd<int8_t, 256>(q2.template select<256, 1>(hf * 256).template bit_cast_view<int8_t>()));
              ch = ch << 4;
              ch = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, u4, u4, 128, 512, 256>(ch, b, esimd::simd<uint8_t, 256>(q1.template select<256, 1>(hf * 256)));
              ch = ch << 4;
              ch = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, u4, u4, 128, 512, 256>(ch, b, esimd::simd<uint8_t, 256>(q0.template select<256, 1>(hf * 256)));
              esimd::simd<float, 128> cf = ch;
              esimd::simd<float, 16> s16 = ks.template select<16, 1>(hf * kTile + sub * 16), z16 = kz.template select<16, 1>(hf * kTile + sub * 16);
#pragma unroll
              for (int r = 0; r < 8; ++r)
                acc.template select<16, 1>(r * 16) += cf.template select<16, 1>(r * 16) * s16 + z16 * static_cast<float>(qs[hf * 8 + r]);
            }
            S.template select<128, 1>(sub * 128) = acc;
          }
          // ---- online softmax per row, P x the V scales ----
          {
            esimd::simd<float, 128> sr;
#pragma unroll
            for (int r = 0; r < 8; ++r) sr.template select<16, 1>(r * 16) = static_cast<float>(sq[r]);
#pragma unroll
            for (int sub = 0; sub < kSubs; ++sub) S.template select<128, 1>(sub * 128) *= sr;
          }
          esimd::simd<uint16_t, kSubs * 128> dead(0);
          if (!open) {
#pragma unroll
            for (int sub = 0; sub < kSubs; ++sub) {
              esimd::simd<int32_t, 16> tk = esimd::simd<int32_t, 16>(0, 1) + sub * 16;
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                esimd::simd_mask<16> dd = (tk + t0 > static_cast<int>(rpos[r])) | (tk >= nt);
                if (treeg) {
                  esimd::simd<int32_t, 16> rel = tk + (t0 - (tree_ancm ? tree_p0 : p0));
                  esimd::simd<int32_t, 16> rc = esimd::min(esimd::max(rel, esimd::simd<int32_t, 16>(0)), esimd::simd<int32_t, 16>(31));
                  esimd::simd<uint32_t, 16> bit = (esimd::simd<uint32_t, 16>(static_cast<uint32_t>(ancm[r])) >> esimd::simd<uint32_t, 16>(rc)) & 1u;
                  dd |= (rel >= 0) & (bit == 0u);
                }
                if constexpr (FL) {
                  if (win > 0) dd |= tk + t0 <= static_cast<int>(wpos[r]) - win;
                }
                S.template select<16, 1>(sub * 128 + r * 16).merge(esimd::simd<float, 16>(-INFINITY), dd);
                dead.template select<16, 1>(sub * 128 + r * 16) = dd;
              }
            }
          }
          esimd::simd<float, 8> mt;  // the 8 rows' maxima together: over the sub-tiles, then halving the 16 tokens
          {
            esimd::simd<float, 128> x = esimd::max<float, 128>(S.template select<128, 1>(0), S.template select<128, 1>(128));
            esimd::simd<float, 128> y = esimd::max<float, 128>(S.template select<128, 1>(256), S.template select<128, 1>(384));
            x = esimd::max<float, 128>(x, y);
            esimd::simd<float, 64> x1 = esimd::max<float, 64>(x.template select<64, 2>(0), x.template select<64, 2>(1));
            esimd::simd<float, 32> x2 = esimd::max<float, 32>(x1.template select<32, 2>(0), x1.template select<32, 2>(1));
            esimd::simd<float, 16> x3 = esimd::max<float, 16>(x2.template select<16, 2>(0), x2.template select<16, 2>(1));
            mt = esimd::max<float, 8>(x3.template select<8, 2>(0), x3.template select<8, 2>(1));
          }
          esimd::simd<float, 8> mx = esimd::max<float, 8>(m_run, mt), mn = mx;
          mn.merge(esimd::simd<float, 8>(0.f), mx == -INFINITY);
          esimd::simd<float, 8> alv = esimd::exp<float, 8>(m_run - mn);
          m_run = mx;
          esimd::simd<bf16, 2 * kSubs * 128> ph;  // [half][sub][row][16 tokens]
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const float mr = mn[r];
#pragma unroll
            for (int sub = 0; sub < kSubs; ++sub) {
              const int at = sub * 128 + r * 16;
              esimd::simd<float, 16> pe = esimd::exp<float, 16>(S.template select<16, 1>(at) - mr);
              if (!open) pe.merge(esimd::simd<float, 16>(0.f), dead.template select<16, 1>(at) != 0);
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                esimd::simd<float, 16> pf = pe * vs.template select<16, 1>(hf * kTile + sub * 16);
                esimd::simd<bf16, 16> pb = pf;
                ph.template select<16, 1>(hf * kSubs * 128 + at) = pb;
              }
            }
          }
          if ((alv != 1.f).any()) {
            esimd::simd<float, 128> ar;
#pragma unroll
            for (int r = 0; r < 8; ++r) ar.template select<16, 1>(r * 16) = static_cast<float>(alv[r]);
#pragma unroll
            for (int dc = 0; dc < kDc; ++dc) oa.template select<128, 1>(dc * 128) *= ar;
            zl.template select<128, 1>(0) *= ar, zl.template select<128, 1>(128) *= ar;
          }
          // ---- P.V ----
#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              esimd::simd<bf16, 256> b = esimd::slm_block_load<bf16, 256>(boff + static_cast<uint32_t>(kZOffI + (sub * 2 + hf) * 512));
              esimd::simd<float, 128> z8 = zl.template select<128, 1>(hf * 128);
              z8 = xmx::dpas<8, 8, float, float, bf16, bf16>(z8, b, esimd::simd<bf16, 128>(ph.template select<128, 1>((hf * kSubs + sub) * 128)));
              zl.template select<128, 1>(hf * 128) = z8;
            }
#pragma unroll
            for (int dc = 0; dc < kDc; ++dc) {
              const int hf = dc / 4;
              esimd::simd<bf16, 256> b = esimd::slm_block_load<bf16, 256>(boff + static_cast<uint32_t>(kVOffI + (sub * kDc + dc) * 512));
              esimd::simd<float, 128> o8 = oa.template select<128, 1>(dc * 128);
              o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, b, esimd::simd<bf16, 128>(ph.template select<128, 1>((hf * kSubs + sub) * 128)));
              oa.template select<128, 1>(dc * 128) = o8;
            }
          }
          }
          if ((w - tlo) % TB == TB - 1 || w + 1 == ntiles) esimd::barrier();  // the batch's readers are done, the next one is staged
        }
#pragma unroll
        for (int dc = 0; dc < kDc; ++dc) {
#pragma unroll
          for (int r = 0; r < 8; ++r) oa.template select<16, 1>(dc * 128 + r * 16) += static_cast<float>(zl[(dc / 4) * 128 + r * 16]) + static_cast<float>(zl[(dc / 4) * 128 + r * 16 + 1]);
        }
        esimd::simd<float, 8> l_run = esimd::simd<float, 8>(zl.template select<8, 16>(2)) + esimd::simd<float, 8>(zl.template select<8, 16>(3));
        if (part) {
          float *pb = tbuf + (static_cast<size_t>(tu * split + sp) * NI + i) * kPart;
#pragma unroll
          for (int dc = 0; dc < kDc; ++dc) esimd::block_store<float, 128>(pb + dc * 128, oa.template select<128, 1>(dc * 128));
          esimd::block_store<float, 8>(pb + 8 * D, m_run);
          esimd::block_store<float, 8>(pb + 8 * D + 8, l_run);
          return;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int j = rg * 8 + r;
          if (j >= nrows) continue;
          bf16 *op = attn + (static_cast<size_t>(r0 + j) * hq + kvh * G + h) * D;
          const float il = 1.f / static_cast<float>(l_run[r]);
          esimd::simd<float, D> o;
#pragma unroll
          for (int dc = 0; dc < kDc; ++dc) o.template select<16, 1>(dc * 16) = oa.template select<16, 1>(dc * 128 + r * 16);
          esimd::block_store<bf16, D>(op, esimd::simd<bf16, D>(o * il));
        }
      });
}

// The windowed layers' decode form (XEN_MUSE_WIN_FAST=1): a window is at most 2,048 + 16 tokens, so the call is latency, not work. One work-group per
// (block, kv head, q head, 8 rows), its 32 threads each take 1 / 32 of the live 16-token units straight from the cache (no SLM staging), share the rows'
// maxima, and add their partials up in SLM: no online softmax and no merge launch. attn_i4's numbers: 12-bit q x int4 K, P rounded to bf16 x int4 V.
template <int G, int NT>
class GqaMuseI4WinK;
// NT threads per group: 32 (a core each) up to 19 groups, 16 (two per core) up to 39: three and four sequences in one wave.
constexpr int win_units(int nt) { return nt == 32 ? 5 : 9; }  // the most 16-token units one thread takes
template <int G, int NT>
sycl::event attn_i4_win(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *pos_word, const bf16 *qb, bf16 *attn, const L2AheadSet *ahead) {
  constexpr int D = 128, kUnit = 16, kWinUnits = win_units(NT), kRowsOut = 64 / NT;  // kRowsOut: rows of 16 dims a thread adds up and writes
  constexpr float kmul = 0.08838834764831845f, kTinyS = 1.f / 1024;
  constexpr uint32_t kMaxOff = 0, kPartOff = NT * 32, kPartBytes = 1024 * 4 + 64;
  const int seg_m = g_fa_dec.seg_m;
  const int32_t *seg_rec = g_fa_dec.seg_rec, *pages0 = c.pages, *tree_rec = g_fa_dec.tree_rec, *tree_depths = g_fa_dec.tree_depths;
  const uint32_t *tree_ancm = g_fa_dec.tree_ancm;
  const int hq = s.hq(), hkv = s.hkv(), slot_pg = g_fa_dec.slot_pages, win = s.window, ring = c.ring_pages;
  const int rows_b = seg_m > 0 ? seg_m : (m < 16 ? m : 16), blocks = seg_m > 0 ? m / seg_m : (m + 15) / 16, halves = rows_b > 8 ? 2 : 1;
  const uint8_t *kp = c.k, *vp = c.v;
  const uint32_t *ksp = reinterpret_cast<const uint32_t *>(c.ks), *vsp = reinterpret_cast<const uint32_t *>(c.vs);
  // ahead goes to a work-group of its own on a core this kernel leaves idle, at a steady rate: sent at once, or by the working items, the cold requests fill
  // L2's miss queue and the kernel's own reads wait behind them.
  const int work = blocks * hkv * G * halves, groups = work + (ahead ? 1 : 0);
  return q.parallel_for<GqaMuseI4WinK<G, NT>>(sycl::nd_range<1>(static_cast<size_t>(groups) * NT, NT), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kPartOff + (NT / 2) * kPartBytes>();
    const int gg = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
    if (gg == work) {
      l2_ahead(ahead, i, NT);
      return;
    }
    const int rg = gg % halves, h = (gg / halves) % G, kvh = (gg / (halves * G)) % hkv, blk = gg / (halves * G * hkv);
    const int r0 = seg_m > 0 ? blk * seg_m : blk * 16;
    const int nrows = seg_m > 0 ? seg_m : (m - r0 < 16 ? m - r0 : 16);
    const int32_t *srec = seg_rec ? seg_rec + static_cast<size_t>(blk) * kSegRec : nullptr;
    const int tree_p0 = srec ? srec[kSegPos] : pos_word[0], p0 = srec ? srec[kSegPos] : (pos_word[0] + r0), base = tree_ancm ? tree_p0 : p0;
    const int32_t *pages = srec ? (pages0 + static_cast<size_t>(srec[kSegSlot]) * slot_pg) : pages0;
    const int ntok = p0 + nrows, ulo = base + 1 > win ? (base + 1 - win) / kUnit : 0, nu = (ntok + kUnit - 1) / kUnit - ulo;
    const int u0 = ulo + nu * i / NT, u1 = ulo + nu * (i + 1) / NT;
    auto slot_of = [&](int u) SYCL_ESIMD_FUNCTION { return (static_cast<size_t>(pages[(u / (kPage / kUnit)) % ring]) * hkv + kvh) * kPage; };
    constexpr auto pfp = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
#pragma unroll 1
    for (int u = u0; u < u1; ++u) {  // the thread's units on their way while the rows are prepared
      const size_t slot = slot_of(u);
      const int y = (u % (kPage / kUnit)) * kUnit;
      esimd::prefetch_2d<uint8_t, 64, 16>(kp + slot * (D / 2), D / 2 - 1, kPage - 1, D / 2 - 1, 0, y, pfp);
      esimd::prefetch_2d<uint8_t, 64, 16>(vp + slot * (D / 2), D / 2 - 1, kPage - 1, D / 2 - 1, 0, y, pfp);
      esimd::prefetch<uint32_t, 32>(ksp + (slot + y) * 2, pfp);
      esimd::prefetch<uint32_t, 32>(vsp + (slot + y) * 2, pfp);
    }
    // ---- the 8 rows: 12-bit codes in three planes, positions, tree ancestors (attn_i4's) ----
    esimd::simd<uint8_t, 512> q0, q1, q2;
    esimd::simd<float, 8> sq;
    esimd::simd<float, 16> qs;
    esimd::simd<int32_t, 8> rpos, wpos;
    esimd::simd<uint32_t, 8> ancm(0xffffffffu);
    bool treeg = false;
    uint64_t tw_val = 0;
    if (tree_ancm && tree_depths) {
      treeg = true;
#pragma unroll
      for (int r = 0; r < 8; ++r) ancm[r] = tree_ancm[r0 + (rg * 8 + r < nrows ? rg * 8 + r : 0)];
    } else if (const int32_t *tr = srec ? (tree_rec ? srec : nullptr) : tree_rec) {
      tw_val = rec_word(tr, kSegTree, kSegTreeHi);
      treeg = (tw_val & kTreeFlag) != 0;
      if (treeg) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          uint32_t a = 0;
          int u = rg * 8 + r < nrows ? rg * 8 + r : 0;
          for (int d = 0; d < kTreeRows && u >= 0; ++d) a |= 1u << u, u = tree_parent(tw_val, u);
          ancm[r] = a;
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int j = rg * 8 + r, jj = j < nrows ? j : 0;
      rpos[r] = p0 + jj;
      wpos[r] = treeg ? (tree_depths ? (tree_p0 + tree_depths[r0 + jj]) : (p0 + tree_depth(tw_val, jj))) : (p0 + jj);
      esimd::simd<float, D> f = esimd::block_load<bf16, D>(qb + (static_cast<size_t>(r0 + jj) * hq + kvh * G + h) * D);
      const float amax = esimd::hmax<float>(esimd::abs(f));
      const float inv = amax > 0.f ? 2047.f / amax : 0.f;
      esimd::simd<float, D> x = esimd::rnde<float, D>(f * inv);
      x = esimd::max(esimd::min(x, 2047.f), -2047.f);
      esimd::simd<int16_t, D> v = x;
      esimd::simd<uint16_t, D> uq = v.template bit_cast_view<uint16_t>();
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        esimd::simd<uint16_t, 32> a = uq.template select<32, 2>(hf * 64), b = uq.template select<32, 2>(hf * 64 + 1);
        const int at = hf * 256 + r * 32;
        q0.template select<32, 1>(at) = esimd::simd<uint8_t, 32>((a & 15) | ((b & 15) << 4));
        q1.template select<32, 1>(at) = esimd::simd<uint8_t, 32>(((a >> 4) & 15) | (b & 0xf0));
        q2.template select<32, 1>(at) = esimd::simd<uint8_t, 32>(((a >> 8) & 15) | ((b >> 4) & 0xf0));
        qs[hf * 8 + r] = esimd::reduce<float>(esimd::simd<float, 64>(x.template select<64, 1>(hf * 64)), std::plus<>());
      }
      sq[r] = amax * (kmul / 2047.f);
    }
    // ---- q.k of every unit, the thread's row maxima ----
    esimd::simd<float, 128 * kWinUnits> S;  // [unit][row][16 tokens]
    esimd::simd<float, 128> mxt(-INFINITY);
    const esimd::simd<int32_t, 16> ti(0, 1);
#pragma unroll 1
    for (int u = u0; u < u1; ++u) {
      const size_t slot = slot_of(u);
      const int y = (u % (kPage / kUnit)) * kUnit, t0 = u * kUnit;
      esimd::simd<float, 128> acc(0.f);
      esimd::simd<uint32_t, 32> kw = esimd::block_load<uint32_t, 32>(ksp + (slot + y) * 2, pfp);
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        esimd::simd<uint32_t, 128> raw = esimd::load_2d<uint32_t, 8, 16, 1, true, false>(reinterpret_cast<const uint32_t *>(kp + slot * (D / 2)), D / 2 - 1, kPage - 1, D / 2 - 1, hf * 8, y, pfp);
        esimd::simd<uint8_t, 512> b = raw.template bit_cast_view<uint8_t>();
        esimd::simd<int32_t, 128> ch(0);
        constexpr auto u4 = xmx::dpas_argument_type::u4, s4 = xmx::dpas_argument_type::s4;
        ch = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t, u4, s4, 128, 512, 256>(ch, b, esimd::simd<int8_t, 256>(q2.template select<256, 1>(hf * 256).template bit_cast_view<int8_t>()));
        ch = ch << 4;
        ch = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, u4, u4, 128, 512, 256>(ch, b, esimd::simd<uint8_t, 256>(q1.template select<256, 1>(hf * 256)));
        ch = ch << 4;
        ch = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, u4, u4, 128, 512, 256>(ch, b, esimd::simd<uint8_t, 256>(q0.template select<256, 1>(hf * 256)));
        esimd::simd<float, 128> cf = ch;
        esimd::simd<uint32_t, 16> d = kw.template select<16, 2>(hf), sb = d << 16, zb = d & 0xffff0000u;
        esimd::simd<float, 16> s16 = sb.template bit_cast_view<float>(), z16 = zb.template bit_cast_view<float>();
        const esimd::simd_mask<16> off = ti + t0 >= ntok;  // a slot past the block's rows may hold anything
        s16.merge(0.f, off), z16.merge(0.f, off);
#pragma unroll
        for (int r = 0; r < 8; ++r) acc.template select<16, 1>(r * 16) += cf.template select<16, 1>(r * 16) * s16 + z16 * static_cast<float>(qs[hf * 8 + r]);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) acc.template select<16, 1>(r * 16) *= static_cast<float>(sq[r]);
      if (t0 + kUnit > base || t0 <= esimd::hmax<int32_t>(wpos) - win) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const esimd::simd<int32_t, 16> tk = ti + t0;
          esimd::simd_mask<16> dd = (tk > static_cast<int>(rpos[r])) | (tk >= ntok) | (tk <= static_cast<int>(wpos[r]) - win);
          if (treeg) {
            const esimd::simd<int32_t, 16> rel = tk - base;
            const esimd::simd<int32_t, 16> rc = esimd::min(esimd::max(rel, esimd::simd<int32_t, 16>(0)), esimd::simd<int32_t, 16>(31));
            const esimd::simd<uint32_t, 16> bit = (esimd::simd<uint32_t, 16>(static_cast<uint32_t>(ancm[r])) >> esimd::simd<uint32_t, 16>(rc)) & 1u;
            dd |= (rel >= 0) & (bit == 0u);
          }
          acc.template select<16, 1>(r * 16).merge(esimd::simd<float, 16>(-INFINITY), dd);
        }
      }
      mxt = esimd::max<float, 128>(mxt, acc);
      S.template select<128, 1>((u - u0) * 128) = acc;
    }
    {
      esimd::simd<float, 64> x1 = esimd::max<float, 64>(mxt.template select<64, 2>(0), mxt.template select<64, 2>(1));
      esimd::simd<float, 32> x2 = esimd::max<float, 32>(x1.template select<32, 2>(0), x1.template select<32, 2>(1));
      esimd::simd<float, 16> x3 = esimd::max<float, 16>(x2.template select<16, 2>(0), x2.template select<16, 2>(1));
      esimd::simd<float, 8> mt = esimd::max<float, 8>(x3.template select<8, 2>(0), x3.template select<8, 2>(1));
      esimd::slm_block_store<float, 8>(kMaxOff + static_cast<uint32_t>(i) * 32u, mt);
    }
    esimd::barrier();
    esimd::simd<float, 8> M;
    {
      esimd::simd<float, 128> a = esimd::slm_block_load<float, 128>(kMaxOff);
      if constexpr (NT == 32) a = esimd::max<float, 128>(a, esimd::slm_block_load<float, 128>(kMaxOff + 512));
      esimd::simd<float, 64> b = esimd::max<float, 64>(a.template select<64, 1>(0), a.template select<64, 1>(64));
      esimd::simd<float, 32> e = esimd::max<float, 32>(b.template select<32, 1>(0), b.template select<32, 1>(32));
      esimd::simd<float, 16> f = esimd::max<float, 16>(e.template select<16, 1>(0), e.template select<16, 1>(16));
      M = esimd::max<float, 8>(f.template select<8, 1>(0), f.template select<8, 1>(8));
      M.merge(0.f, M == -INFINITY);
    }
    // ---- P x V ----
    esimd::simd<float, 1024> oa(0.f);                  // [32 dims][even, odd dims][row][16]
    esimd::simd<float, 256> za(0.f);                   // [half][row][16 lanes]: the minima's share, summed over the lanes at the end
    esimd::simd<float, 128> la(0.f);                   // [row][16 lanes]: sum P
#pragma unroll 1
    for (int u = u0; u < u1; ++u) {
      const size_t slot = slot_of(u);
      const int y = (u % (kPage / kUnit)) * kUnit, t0 = u * kUnit;
      esimd::simd<uint32_t, 32> vw = esimd::block_load<uint32_t, 32>(vsp + (slot + y) * 2, pfp);
      esimd::simd<float, 128> P = S.template select<128, 1>((u - u0) * 128);
#pragma unroll
      for (int r = 0; r < 8; ++r) P.template select<16, 1>(r * 16) -= static_cast<float>(M[r]);
      P = esimd::exp<float, 128>(P);
      esimd::simd<bf16, 256> pb;  // [half][row][16 tokens]
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        esimd::simd<uint32_t, 16> d = vw.template select<16, 2>(hf), sb = d << 16, zb = d & 0xffff0000u;
        esimd::simd<float, 16> sc = sb.template bit_cast_view<float>(), z = zb.template bit_cast_view<float>();
        const esimd::simd_mask<16> off = ti + t0 >= ntok;
        sc.merge(kTinyS, (sc == 0.f) | off), z.merge(0.f, off);
        const esimd::simd<float, 16> rs = esimd::inv(sc), zr = z * rs - 16.f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const esimd::simd<float, 16> pf = P.template select<16, 1>(r * 16) * sc;
          const esimd::simd<bf16, 16> b = pf;
          pb.template select<16, 1>(hf * 128 + r * 16) = b;
          const esimd::simd<float, 16> f = b;
          za.template select<16, 1>(hf * 128 + r * 16) += f * zr;
          if (hf == 0) la.template select<16, 1>(r * 16) += f * rs;
        }
      }
#pragma unroll
      for (int q32 = 0; q32 < 4; ++q32) {
        esimd::simd<uint8_t, 256> raw = esimd::load_2d<uint8_t, 16, 16>(vp + slot * (D / 2), D / 2 - 1, kPage - 1, D / 2 - 1, q32 * 16, y, pfp);
        // 16 tokens x 16 bytes -> two operands, the bytes' low nibbles (even dims) and high ones (odd): token pairs interleaved, 16 + code in bf16
        esimd::simd<uint32_t, 128> ev, od;
#pragma unroll
        for (int t2 = 0; t2 < 8; ++t2) {
          const esimd::simd<uint32_t, 16> a0 = raw.template select<16, 1>(t2 * 32), a1 = raw.template select<16, 1>(t2 * 32 + 16);
          const esimd::simd<uint32_t, 16> pr = a0 | (a1 << 16);
          ev.template select<16, 1>(t2 * 16) = ((pr & 0x000f000fu) << 3) + 0x41804180u;
          od.template select<16, 1>(t2 * 16) = ((pr & 0x00f000f0u) >> 1) + 0x41804180u;
        }
        const esimd::simd<bf16, 128> ph = pb.template select<128, 1>((q32 / 2) * 128);
        esimd::simd<bf16, 256> be = ev.template bit_cast_view<bf16>(), bo = od.template bit_cast_view<bf16>();
        esimd::simd<float, 128> oe = oa.template select<128, 1>(q32 * 256), oo = oa.template select<128, 1>(q32 * 256 + 128);
        oa.template select<128, 1>(q32 * 256) = xmx::dpas<8, 8, float, float, bf16, bf16>(oe, be, ph);
        oa.template select<128, 1>(q32 * 256 + 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(oo, bo, ph);
      }
    }
    esimd::simd<float, 8> L;
    {
      auto lanes = [](esimd::simd<float, 128> v) SYCL_ESIMD_FUNCTION {  // [8 rows][16 lanes] -> 8 sums
        esimd::simd<float, 64> a = v.template select<64, 2>(0) + v.template select<64, 2>(1);
        esimd::simd<float, 32> b = a.template select<32, 2>(0) + a.template select<32, 2>(1);
        esimd::simd<float, 16> c = b.template select<16, 2>(0) + b.template select<16, 2>(1);
        return esimd::simd<float, 8>(c.template select<8, 2>(0) + c.template select<8, 2>(1));
      };
      L = lanes(la);
      const esimd::simd<float, 8> z0 = lanes(za.template select<128, 1>(0)), z1 = lanes(za.template select<128, 1>(128));
#pragma unroll
      for (int q32 = 0; q32 < 4; ++q32) {  // back to [dc][row][16 dims], the minima's share added
        esimd::simd<float, 256> t = oa.template select<256, 1>(q32 * 256);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const float z = q32 < 2 ? z0[r] : z1[r];
          esimd::simd<float, 32> d;
          d.template select<16, 2>(0) = t.template select<16, 1>(r * 16);
          d.template select<16, 2>(1) = t.template select<16, 1>(128 + r * 16);
          d += z;
          oa.template select<16, 1>(q32 * 256 + r * 16) = d.template select<16, 1>(0);
          oa.template select<16, 1>(q32 * 256 + 128 + r * 16) = d.template select<16, 1>(16);
        }
      }
    }
    // ---- the group's sum: odd threads hand theirs to the even ones, then every thread adds one 32-value slice of the 16 ----
    const uint32_t po = kPartOff + static_cast<uint32_t>(i >> 1) * kPartBytes;
    auto put = [&]() SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int k = 0; k < 8; ++k) esimd::slm_block_store<float, 128>(po + k * 512, oa.template select<128, 1>(k * 128));
      esimd::slm_block_store<float, 8>(po + 4096, L);
    };
    if (i & 1) put();
    esimd::barrier();
    if (!(i & 1)) {
#pragma unroll
      for (int k = 0; k < 8; ++k) oa.template select<128, 1>(k * 128) += esimd::slm_block_load<float, 128>(po + k * 512);
      L += esimd::slm_block_load<float, 8>(po + 4096);
    }
    esimd::barrier();
    if (!(i & 1)) put();
    esimd::barrier();
    const int dc = i * kRowsOut / 8, rr = i * kRowsOut % 8;
    esimd::simd<float, 16 * kRowsOut> o(0.f);
    esimd::simd<float, 8> l(0.f);
#pragma unroll
    for (int j = 0; j < NT / 2; ++j) {
      o += esimd::slm_block_load<float, 16 * kRowsOut>(kPartOff + static_cast<uint32_t>(j) * kPartBytes + static_cast<uint32_t>(dc * 128 + rr * 16) * 4);
      l += esimd::slm_block_load<float, 8>(kPartOff + static_cast<uint32_t>(j) * kPartBytes + 4096);
    }
#pragma unroll
    for (int e = 0; e < kRowsOut; ++e) {
      const int j = rg * 8 + rr + e;
      if (j >= nrows) continue;
      const float lv = static_cast<float>(l[rr + e]);
      const float il = lv > 0.f ? (1.f / lv) : 0.f;
      esimd::block_store<bf16, 16>(attn + (static_cast<size_t>(r0 + j) * hq + kvh * G + h) * D + dc * 16, esimd::simd<bf16, 16>(esimd::simd<float, 16>(o.template select<16, 1>(e * 16) * il)));
    }
  });
}

template <int G, int QB, int D>
class GqaFaMergeK;
template <int G, int QB, int D>
class GqaFaMergeRowsK;
// The tail units' partials -> attn: per (tail group, item, row) M = max m_s, L = sum l_s exp(m_s - M), o = sum o_s exp(m_s - M),
// then attn_fa's finish (o / L to bf16, x the bf16 sigmoid gate, bf16). One item per (tail group, item, row).
template <int G, int QB, int D>
sycl::event attn_fa_merge(sycl::queue &q, const GqaShape &s, int m, const int32_t *pos_word, const float *y, int ldy, bf16 *attn, FaTail tp) {
  constexpr int NI = (QB / 8) * G, kDc = D / 16, kPart = 8 * D + 16;
  constexpr bool kGate = D == 256;
  const int seg_m = g_fa_dec.seg_m;
  const int hq = s.hq(), hkv = s.hkv(), blocks = seg_m > 0 ? (m / seg_m) : ((m + QB - 1) / QB), W = blocks * hkv, whole = W - tp.tail, split = tp.split;
  const float *tbuf = tp.buf;
  const bool vrot = D == 256 && s.v_rot;  // int8-v4h: o rotated back per 32-dim block before the gate (vrot.hpp)
  if constexpr (!kGate) {
    // No gate: one item per (tail group, item, 16-dim chunk), its 8 rows in one load per unit: a fifth of the messages of the
    // per-row form below, which matters at 40+ units. The same sums in the same order (a last bit may differ: fused multiply-adds).
    const size_t its = static_cast<size_t>(tp.tail) * NI * kDc;
    return q.parallel_for<GqaFaMergeRowsK<G, QB, D>>(sycl::nd_range<1>(its, NI < 32 ? NI : 32), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const size_t id = it.get_global_id(0);
      const int dc = static_cast<int>(id % kDc), i = static_cast<int>((id / kDc) % NI), tu = static_cast<int>(id / (kDc * NI));
      const int g = whole + tu, blk = g / hkv, kvh = g % hkv;
      const int r0 = seg_m > 0 ? blk * seg_m : blk * QB;
      const int nrows = seg_m > 0 ? seg_m : (m - r0 < QB ? m - r0 : QB);
      const int rg = i / G, h = i % G;
      if (rg * 8 >= nrows) return;
      const float *pb0 = tbuf + (static_cast<size_t>(tu * split) * NI + i) * kPart;
      const size_t step = static_cast<size_t>(NI) * kPart;  // the item's next unit
      esimd::simd<float, kFaSplitHi * 8> ms(-INFINITY), ls(0.f);
      esimd::simd<float, 8> M(-INFINITY), L(0.f);
#pragma unroll 1
      for (int sp = 0; sp < split; ++sp) {
        esimd::simd<float, 16> ml = esimd::block_load<float, 16>(pb0 + sp * step + 8 * D);
        ms.template select<8, 1>(sp * 8) = ml.template select<8, 1>(0);
        ls.template select<8, 1>(sp * 8) = ml.template select<8, 1>(8);
        M = esimd::max(M, esimd::simd<float, 8>(ml.template select<8, 1>(0)));
      }
      esimd::simd<float, 128> ov(0.f);
#pragma unroll 1
      for (int sp = 0; sp < split; ++sp) {
        const esimd::simd<float, 8> mv = ms.template select<8, 1>(sp * 8);
        esimd::simd<float, 8> e = esimd::exp(mv - M);
        e.merge(esimd::simd<float, 8>(0.f), mv == -INFINITY);
        L += esimd::simd<float, 8>(ls.template select<8, 1>(sp * 8)) * e;
        esimd::simd<float, 128> o = esimd::block_load<float, 128>(pb0 + sp * step + dc * 128);
#pragma unroll
        for (int r = 0; r < 8; ++r) ov.template select<16, 1>(r * 16) += o.template select<16, 1>(r * 16) * static_cast<float>(e[r]);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int j = rg * 8 + r;
        if (j >= nrows) continue;
        const float l = L[r];
        const esimd::simd<bf16, 16> a = l > 0.f ? esimd::simd<bf16, 16>(ov.template select<16, 1>(r * 16) / l) : esimd::simd<bf16, 16>(0.f);
        esimd::block_store<bf16, 16>(attn + (static_cast<size_t>(r0 + j) * hq + kvh * G + h) * D + dc * 16, a);
      }
    });
  }
  const size_t items = static_cast<size_t>(tp.tail) * NI * 8;
  return q.parallel_for<GqaFaMergeK<G, QB, D>>(sycl::nd_range<1>((items + 15) / 16 * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t id = it.get_global_id(0);
    if (id >= items) return;
    const int r = static_cast<int>(id % 8), i = static_cast<int>((id / 8) % NI), tu = static_cast<int>(id / (8 * NI));
    const int g = whole + tu, blk = g / hkv, kvh = g % hkv;
    const int r0 = seg_m > 0 ? blk * seg_m : blk * QB;
    const int nrows = seg_m > 0 ? seg_m : (m - r0 < QB ? m - r0 : QB);
    const int rg = i / G, h = i % G, j = rg * 8 + r;
    if (j >= nrows) return;
    const int row = r0 + j, hh = kvh * G + h;
    esimd::simd<float, kFaSplitHi> ms(-INFINITY), ls(0.f);
    float M = -INFINITY;
    for (int sp = 0; sp < split && sp < kFaSplitHi; ++sp) {
      const float *pb = tbuf + (static_cast<size_t>(tu * split + sp) * NI + i) * kPart;
      ms[sp] = pb[8 * D + r], ls[sp] = pb[8 * D + 8 + r];
      M = ms[sp] > M ? static_cast<float>(ms[sp]) : M;
    }
    esimd::simd<float, kFaSplitHi> e = esimd::exp(ms - M);
    e.merge(esimd::simd<float, kFaSplitHi>(0.f), ms == -INFINITY);
    float L = 0.f;
    for (int sp = 0; sp < split && sp < kFaSplitHi; ++sp) L += static_cast<float>(ls[sp]) * static_cast<float>(e[sp]);
    bf16 *op = attn + (static_cast<size_t>(row) * hq + hh) * D;
    if constexpr (kGate) {
      if (vrot) {
        const float *gp = y + static_cast<size_t>(row) * ldy + hh * 2 * D + D;
#pragma unroll 1
        for (int dp = 0; dp < kDc; dp += 2) {
          esimd::simd<float, 32> x(0.f);
          for (int sp = 0; sp < split && sp < kFaSplitHi; ++sp) {
            const float *pb = tbuf + (static_cast<size_t>(tu * split + sp) * NI + i) * kPart;
            x.template select<16, 1>(0) += esimd::block_load<float, 16>(pb + dp * 128 + r * 16) * static_cast<float>(e[sp]);
            x.template select<16, 1>(16) += esimd::block_load<float, 16>(pb + (dp + 1) * 128 + r * 16) * static_cast<float>(e[sp]);
          }
          vrot_finish_gated(x, L, gp + dp * 16, op + dp * 16);
        }
        return;
      }
    }
#pragma unroll 1
    for (int dc = 0; dc < kDc; ++dc) {
      esimd::simd<float, 16> ov(0.f);
      for (int sp = 0; sp < split && sp < kFaSplitHi; ++sp) {
        const float *pb = tbuf + (static_cast<size_t>(tu * split + sp) * NI + i) * kPart;
        ov += esimd::block_load<float, 16>(pb + dc * 128 + r * 16) * static_cast<float>(e[sp]);
      }
      const esimd::simd<float, 16> a = L > 0.f ? esimd::simd<bf16, 16>(ov / L) : esimd::simd<bf16, 16>(0.f);
      if constexpr (kGate) {
        const float *gp = y + static_cast<size_t>(row) * ldy + hh * 2 * D + D;
        const esimd::simd<float, 16> gt = esimd::simd<bf16, 16>(esimd::block_load<float, 16>(gp + dc * 16));
        const esimd::simd<float, 16> sg = esimd::simd<bf16, 16>(esimd::simd<float, 16>(1.f) / (esimd::simd<float, 16>(1.f) + esimd::exp(-gt)));
        esimd::block_store<bf16, 16>(op + dc * 16, esimd::simd<bf16, 16>(a * sg));
      } else {
        esimd::block_store<bf16, 16>(op + dc * 16, esimd::simd<bf16, 16>(a));
      }
    }
  });
}

// Per device: the partials' buffer (sized for the largest plan: <= 64 units x 32 items)
struct FaTailDev {
  sycl::device dev;
  float *buf = nullptr, *dbuf = nullptr;  // dbuf: decode calls'
};
std::mutex g_tail_mu;
std::vector<FaTailDev> g_tail_devs;
int g_tail_on = [] { const char *v = std::getenv("XEN_ATTN_TAIL"); return v ? std::atoi(v) : 2; }();
constexpr int kThreadsPerCoreAt256Grf = rt::kXvePerCore * rt::kXe2ThreadsPerXve / 2;  // 32: these kernels run at 256 GRF

// The plan: the last W mod C work-groups split so that they fill the last wave (C = cores x work-groups per core: 32
// threads per core at 256 GRF); none when the remainder is over half a wave (the split would not save a wave's time).
// The cores are the launch profile's (rt::launch_profile: the fabric's smallest card, the emulated card's).
template <int NI>
FaTail fa_tail_plan(sycl::queue &q, int W, int split_max = kFaSplitMax) {
  FaTail t;
  if (!g_tail_on) return t;
  const int cores = rt::launch_profile(q.get_device()).xe_cores;
  std::lock_guard<std::mutex> lk(g_tail_mu);
  FaTailDev *d = nullptr;
  for (auto &x : g_tail_devs)
    if (x.dev == q.get_device()) d = &x;
  if (!d) {
    FaTailDev x;
    x.dev = q.get_device();
    x.buf = sycl::aligned_alloc_device<float>(4096, static_cast<size_t>(64) * 32 * (8 * 256 + 16), q);
    g_tail_devs.push_back(x);
    d = &g_tail_devs.back();
  }
  if (g_fa_dec.on && !d->dbuf) d->dbuf = sycl::aligned_alloc_device<float>(4096, static_cast<size_t>(64) * 32 * (8 * 256 + 16), q);
  float *const tbuf = g_fa_dec.on ? d->dbuf : d->buf;
  const int C = cores * std::max(1, kThreadsPerCoreAt256Grf / NI), r = W % C;
  if (W < C && g_tail_on >= 2) {  // a short call (one partial wave): every group split over its tiles
    t.tail = W;
    t.split = std::min({split_max, C / W, 64 / W});
    if (t.split < 2) return FaTail{};
    t.buf = tbuf;
    return t;
  }
  if (W < C) return t;  // mode 1: calls under one wave unsplit (their bits independent of the call's size)
  if (r == 0 || 2 * r > C) return t;
  t.tail = r;
  t.split = std::min(8, C / r);
  if (t.split < 2 || r * t.split > 64) return FaTail{};
  t.buf = tbuf;
  return t;
}

// arch flint (grp 8, D 128, FL): P hi + lo or hi only; on the int8 KV also int8 q.k as hi + lo q codes with P hi only
// (QK 2)
template <int QB>
sycl::event fa_flint(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *pos_word, const float *y, int ldy, const bf16 *qb,
                     bf16 *attn, bool p_lo, int qk, const bf16 *sinks) {
  if (s.kv == QsaKv::i8) {
    if (qk == 2) return attn_fa<QsaKv::i8, 8, QB, false, 2, 128, true>(q, s, m, c, pos_word, y, ldy, qb, attn, sinks);
    return p_lo ? attn_fa<QsaKv::i8, 8, QB, true, 0, 128, true>(q, s, m, c, pos_word, y, ldy, qb, attn, sinks)
                : attn_fa<QsaKv::i8, 8, QB, false, 0, 128, true>(q, s, m, c, pos_word, y, ldy, qb, attn, sinks);
  }
  return p_lo ? attn_fa<QsaKv::bf16, 8, QB, true, 0, 128, true>(q, s, m, c, pos_word, y, ldy, qb, attn, sinks)
              : attn_fa<QsaKv::bf16, 8, QB, false, 0, 128, true>(q, s, m, c, pos_word, y, ldy, qb, attn, sinks);
}

// The page-selected instances, in the numerics page selection is built for: exact (bf16 q.k, P hi + lo) on
// either KV, int8-fast (int8 q.k, P hi only) on the int8 and int8-v4 KV and P hi only on the bf16 KV: XEN_PREFILL_ATTN's
// exact and what its auto resolves to. On int8-v4 the walk over the selected pages is the same; only the V loads differ.
template <int QB>
sycl::event fa_selected(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *pos_word, const float *y, int ldy, const bf16 *qb,
                        bf16 *attn, bool p_lo, int qk, FaTail tp, const GqaPageSets &sets) {
  const bool exact = qk == 0 && p_lo, hi_only = qk == 0 && !p_lo, int8_fast = qk == 1 && !p_lo;
  if (s.kv == QsaKv::i8 && exact) return attn_fa<QsaKv::i8, 6, QB, true, 0, 256, false, true>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp, &sets);
  if (s.kv == QsaKv::i8 && int8_fast) return attn_fa<QsaKv::i8, 6, QB, false, 1, 256, false, true>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp, &sets);
  if (s.kv == QsaKv::i8v4 && exact) return attn_fa<QsaKv::i8v4, 6, QB, true, 0, 256, false, true>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp, &sets);
  if (s.kv == QsaKv::i8v4 && int8_fast) return attn_fa<QsaKv::i8v4, 6, QB, false, 1, 256, false, true>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp, &sets);
  if (s.kv == QsaKv::bf16 && exact) return attn_fa<QsaKv::bf16, 6, QB, true, 0, 256, false, true>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp, &sets);
  if (s.kv == QsaKv::bf16 && hi_only) return attn_fa<QsaKv::bf16, 6, QB, false, 0, 256, false, true>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp, &sets);
  throw std::invalid_argument("gqa_attn_fa: page sets run the exact numerics (qk 0, P hi + lo) on the int8 or bf16 KV, int8 q.k with P hi only (qk 1, "
                              "p_lo false) on the int8 / int8-v4 KV, or P hi only on the bf16 KV");
}

template <int G, int QB, int D = 256>
sycl::event fa_kv(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *pos_word, const float *y, int ldy, const bf16 *qb,
                  bf16 *attn, bool p_lo, int qk, const GqaPageSets *sets = nullptr, int split_max = kFaSplitMax) {
  constexpr int NI = (QB / 8) * G;
  const FaTail tp = fa_tail_plan<NI>(q, (m + QB - 1) / QB * s.hkv(), split_max);
  auto body = [&]() -> sycl::event {
    if constexpr (D == 256 && G == 6) {
      if (sets) return fa_selected<QB>(q, s, m, c, pos_word, y, ldy, qb, attn, p_lo, qk, tp, *sets);
    }
    if constexpr (D == 256) {
      if (s.kv == QsaKv::i8v4) {
        if (qk == 1)
          return p_lo ? attn_fa<QsaKv::i8v4, G, QB, true, 1, D>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp)
                      : attn_fa<QsaKv::i8v4, G, QB, false, 1, D>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp);
        if (qk == 2) return attn_fa<QsaKv::i8v4, G, QB, false, 2, D>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp);
        return p_lo ? attn_fa<QsaKv::i8v4, G, QB, true, 0, D>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp)
                    : attn_fa<QsaKv::i8v4, G, QB, false, 0, D>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp);
      }
    }
    if (s.kv == QsaKv::i8) {
      if (qk == 1)
        return p_lo ? attn_fa<QsaKv::i8, G, QB, true, 1, D>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp)
                    : attn_fa<QsaKv::i8, G, QB, false, 1, D>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp);
      if (qk == 2) return attn_fa<QsaKv::i8, G, QB, false, 2, D>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp);
      return p_lo ? attn_fa<QsaKv::i8, G, QB, true, 0, D>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp)
                  : attn_fa<QsaKv::i8, G, QB, false, 0, D>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp);
    }
    return p_lo ? attn_fa<QsaKv::bf16, G, QB, true, 0, D>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp)
                : attn_fa<QsaKv::bf16, G, QB, false, 0, D>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp);
  };
  sycl::event e = body();
  if (tp.tail) e = attn_fa_merge<G, QB, D>(q, s, m, pos_word, y, ldy, attn, tp);
  return e;
}

}  // namespace

sycl::event gqa_attn_fa_trained(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *pos_word,
                               const float *y, int ldy, const gqa_bf16 *qb, gqa_bf16 *attn, const GqaTrainedPrefill &plan) {
  if (s.kv != QsaKv::i8v4 || s.head_dim != 256 || s.grp() != 6 || !s.gate || s.window || s.rope_rows || c.slot_pages || c.ring_pages ||
      !plan.pages || !plan.counts || !plan.masks || plan.pitch != c.max_tokens / kPage)
    throw std::invalid_argument("gqa_attn_fa_trained: expected one text K8V4 slot and a valid per-row plan");
  auto run = [&]<int QB,bool Skip=false>() {
    const FaTail tp = fa_tail_plan<(QB / 8) * 6>(q, (m + QB - 1) / QB * s.hkv());
    auto e = attn_fa<QsaKv::i8v4, 6, QB, false, 1, 256, false, false, true,Skip>(q, s, m, c, pos_word, y, ldy, qb, attn, nullptr, tp, nullptr, plan);
    if (tp.tail) e = attn_fa_merge<6, QB, 256>(q, s, m, pos_word, y, ldy, attn, tp);
    return e;
  };
  if(plan.subtiles) {
    if(plan.rows_per_group!=40) throw std::invalid_argument("subtile sparse FA needs 40-row dispatch");
    return run.template operator()<40,true>();
  }
  switch (plan.rows_per_group) {
    case 16: return run.template operator()<16>();
    case 32: return run.template operator()<32>();
    case 40: return run.template operator()<40>();
  }
  throw std::invalid_argument("gqa_attn_fa_trained: expected 16, 32 or 40 rows per group");
}

sycl::event gqa_attn_fa_decode(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *rec, int stride, const float *y, int ldy,
                               const gqa_bf16 *qb, gqa_bf16 *attn, bool p_lo, int qk, bool tree) {
  if (s.kv == QsaKv::i4) throw std::invalid_argument("gqa_attn_fa_decode: int4 KV is built for gqa_attn_fa_muse");
  if (tree && stride < kSegRec) throw std::invalid_argument("gqa_attn_fa_decode: a tree segment needs its record");
  if (s.head_dim != 256 || s.grp() != 6 || !s.gate || s.window > 0 || c.ring_pages > 0 || m < 1 || m > 16)
    throw std::invalid_argument("gqa_attn_fa_decode: grp 6 at head_dim 256 with the gate, 1..16 rows of one segment");
  if (qk && !qsa_kv_scaled(s.kv)) throw std::invalid_argument("gqa_attn_fa_decode: int8 q.k needs the int8 KV");
  struct Guard {
    Guard(const int32_t *w, int sp, const int32_t *tr) { g_fa_dec = FaDec{w, sp, true, tr}; }
    ~Guard() { g_fa_dec = FaDec{}; }
  } guard(stride >= kSegRec && c.slot_pages ? rec + kSegSlot : nullptr, c.slot_pages, tree ? rec : nullptr);
  GqaCache c0 = c;
  c0.slot_pages = 0;
  static const int dec_split = [] { const char *e = std::getenv("XEN_ATTN_SPLIT"); return e ? std::clamp(std::atoi(e), 2, kFaSplitHi) : kFaSplitHi; }();
  return fa_kv<6, 16>(q, s, m, c0, rec + kSegPos, y, ldy, qb, attn, p_lo, qk, nullptr, dec_split);
}

void gqa_attn_fa_set_tail(int mode) { g_tail_on = std::clamp(mode, 0, 2); }
int gqa_attn_fa_tail() { return g_tail_on; }

// Arch muse: 16 q heads per kv head (TP1/TP2) or 8 q heads per kv head (TP4 with pair-replicated KV) at head_dim 128,
// no output gate (the caller applies sigmoid(gate_proj) with the merge's rounding), bf16, int8 or int4 KV; windowed
// (window > 0, ring pages) or full NoPE; q / k already normed + roped.
namespace {
// XEN_MUSE_PF_ATTN=i8 (opt-in): a prompt chunk's attention on the int8 KV runs int8 q.k on the stored K codes and P.V on
// bf16 P alone (what qwen35 serves as int8-fast) instead of bf16 q.k with P hi + lo. Only single-segment
// calls above kMusePfRows rows: decode and verify steps (up to 128 rows with copy lookup) keep the exact path.
constexpr int kMusePfRows = 128;
bool muse_pf_i8() {
  static const bool v = [] {
    const char *e = std::getenv("XEN_MUSE_PF_ATTN");
    const std::string_view s = e ? e : "exact";
    if (s != "exact" && s != "i8") throw std::invalid_argument("XEN_MUSE_PF_ATTN: exact or i8");
    return s == "i8";
  }();
  return v;
}

// ---- XEN_MUSE_PF_ATTN=i8 at head_dim 128: 16 rows per item ----
// attn_fa's int8 q.k / bf16 P.V arithmetic in the same order (a last fp32 bit may differ); only the work split and the staging differ.
// attn_fa loads every B operand from SLM for one DPAS of 8 rows: 24 KB per item and tile, more than SLM delivers in the time the DPAS take. Here an
// item owns 16 rows of its head, so an operand feeds two DPAS, a staged tile serves QB = 32 rows, and the next tile is staged into the other half of
// the SLM while this one is computed (one barrier per tile).
// 8 rows of 16 lanes -> 8: lanes 0..7 op 8..15, then 0..3 op 4..7, ...
template <class Op>
inline esimd::simd<float, 8> fold16(Op op, esimd::simd<float, 128> v) SYCL_ESIMD_FUNCTION {
  auto v16 = v.template bit_cast_view<float, 8, 16>();
  esimd::simd<float, 64> a = op(esimd::simd<float, 64>(v16.template select<8, 1, 8, 1>(0, 0)), esimd::simd<float, 64>(v16.template select<8, 1, 8, 1>(0, 8)));
  auto v8 = a.template bit_cast_view<float, 8, 8>();
  esimd::simd<float, 32> b = op(esimd::simd<float, 32>(v8.template select<8, 1, 4, 1>(0, 0)), esimd::simd<float, 32>(v8.template select<8, 1, 4, 1>(0, 4)));
  auto v4 = b.template bit_cast_view<float, 8, 4>();
  esimd::simd<float, 16> d = op(esimd::simd<float, 16>(v4.template select<8, 1, 2, 1>(0, 0)), esimd::simd<float, 16>(v4.template select<8, 1, 2, 1>(0, 2)));
  return op(esimd::simd<float, 8>(d.template select<8, 2>(0)), esimd::simd<float, 8>(d.template select<8, 2>(1)));
}
// DEC: a decode or verify call of one sequence, at most 24 rows (one block): the rows may be a draft tree (attn_fa's masks), dead 8-row halves are skipped,
// and q is its s8 codes plus s4 codes of what they round off. Full layers only.
template <int G, bool FL, bool DEC> class MusePfI8K;
template <int G, bool FL, bool DEC = false>
sycl::event attn_pf_i8(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *pos_word, const bf16 *qb, bf16 *attn, FaTail tp) {
  static_assert(!(DEC && FL), "decode calls: the full layers");
  constexpr int QB = 32, kD = 128, kDc = kD / 16, kC8 = kD / 32, NI = QB / 16 * G;
  static_assert(NI <= 32, "ESIMD work-groups stay at <= 32 items");
  constexpr float kmul = 0.08838834764831845f;  // 1 / sqrt(128)
  constexpr int kVo = kC8 * kSubs * kOp8, kHalf = kVo + kSubs * kDc * kOpBytes;  // K operands, V operands of one tile: 24 KB
  constexpr int kPart = 8 * kD + 16;  // attn_fa's partial of 8 rows (attn_fa_merge reads it)
  constexpr int kUnits = 2 * kSubs * 2;  // (K | V, 16 tokens, 64 dims)
  // SLM behind the two tiles: q's s8 codes [item][32 dims][row]. DEC: 24 rows' s8 codes (the items of rows 16..23 hold 8), then their s4 codes.
  constexpr int kQRows = DEC ? 24 : 32, kQHi = kQRows * G * kD, kSlm = 2 * kHalf + kQHi + (DEC ? kQHi / 2 + 256 : 0);  // (+ 256: an 8-row item's loads take 16)
  static_assert(kSlm <= 128 * 1024);
  const int hq = s.hq(), hkv = s.hkv(), W = (m + QB - 1) / QB * hkv, tail = tp.tail, split = tail ? tp.split : 1, whole = W - tail;
  const int win = FL ? s.window : 0, ring = FL ? c.ring_pages : 0;
  const uint8_t *kp = c.k, *vp = c.v;
  const float *ksp = c.ks, *vsp = c.vs;
  const int32_t *pages = c.pages;
  float *tbuf = tp.buf;
  const int32_t *tree_rec = g_fa_dec.tree_rec;
  const uint32_t *tree_ancm = g_fa_dec.tree_ancm;
  return q.parallel_for<MusePfI8K<G, FL, DEC>>(sycl::nd_range<1>(static_cast<size_t>(whole + tail * split) * NI, NI), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlm>();
    const int gg = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
    const bool part = gg >= whole;
    const int tu = part ? (gg - whole) / split : 0, sp = part ? (gg - whole) % split : 0, g = part ? whole + tu : gg;
    const int blk = g / hkv, kvh = g % hkv, r0 = blk * QB, nrows = m - r0 < QB ? m - r0 : QB, p0 = pos_word[0] + r0, ntok = p0 + nrows;
    int ntiles = (ntok + kTile - 1) / kTile, tlo = 0;
    if constexpr (FL) tlo = win > 0 && p0 + 1 > win ? (p0 + 1 - win) / kTile : 0;
    if (part) {
      const int t0 = tlo, span = ntiles - t0;
      tlo = t0 + span * sp / split, ntiles = t0 + span * (sp + 1) / split;
    }
    auto slot_of = [&](int t) SYCL_ESIMD_FUNCTION { return (static_cast<size_t>(pages[FL && ring > 0 ? t % ring : t]) * hkv + kvh) * kPage; };
    const int rg = i / G, h = i % G;
    const uint32_t q_st = DEC && rg ? 256 : 512;  // bytes of 32 dims
    const uint32_t q_in = static_cast<uint32_t>(DEC && rg ? G * kC8 * 512 + h * kC8 * 256 : i * kC8 * 512), q_at = 2 * kHalf + q_in, q_lo = 2 * kHalf + kQHi + q_in / 2;  // the item's q codes [32 dims][row]: in registers the body would spill
    esimd::simd<float, 16> sq;
    esimd::simd<int32_t, 16> rpos;
    esimd::simd<uint32_t, 16> ancm(0xffffffffu);    // DEC: the block rows it attends to
    const int hlive = DEC ? (nrows - rg * 16 + 7) / 8 : 2;  // the item's 8-row halves with a live row
    bool treeg = false;
    if constexpr (DEC) {
      uint64_t tw = 0;
      if (tree_ancm) treeg = true;
      else if (tree_rec) tw = rec_word(tree_rec, kSegTree, kSegTreeHi), treeg = (tw & kTreeFlag) != 0;
#pragma unroll 1
      for (int r = 0; r < 16; ++r) {
        const int j = rg * 16 + r, jj = j < nrows ? j : 0;
        if (tree_ancm) ancm[r] = tree_ancm[jj];
        else if (treeg) {
          uint32_t a = 0;
          int u = jj;
          for (int dd = 0; dd < kTreeRows && u >= 0; ++dd) a |= 1u << u, u = tree_parent(tw, u);
          ancm[r] = a;
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int j = rg * 16 + r, jj = j < nrows ? j : 0;
      if constexpr (DEC) {
        if (r >= hlive * 8) continue;
      }
      rpos[r] = p0 + jj;
      const esimd::simd<float, kD> f = esimd::block_load<bf16, kD>(qb + (static_cast<size_t>(r0 + jj) * hq + kvh * G + h) * kD);
      const float amax = esimd::hmax<float>(esimd::simd<float, kD>(esimd::abs(f)));
      float sv = 0.f, inv = 0.f;
      if (amax > 0.f) inv = esimd::div_ieee(127.f, amax), sv = esimd::div_ieee(amax, 127.f);
      const esimd::simd<float, kD> x = f * inv;
      esimd::simd<float, kD> th = esimd::rnde<float, kD>(x);
      th = esimd::max(esimd::min(th, 127.f), -127.f);
      esimd::simd<int8_t, kD> qv = th;
#pragma unroll
      for (int cc = 0; cc < kC8; ++cc) esimd::slm_block_store<int8_t, 32>(q_at + static_cast<uint32_t>(cc * q_st + r * 32), qv.template select<32, 1>(cc * 32));
      if constexpr (DEC) {
        const esimd::simd<float, kD> tl = esimd::rnde<float, kD>(esimd::simd<float, kD>((x - th) * 14.f));  // |.| <= 7
        esimd::simd<int8_t, kD> lv = tl;
        esimd::simd<uint8_t, kD> lb = lv.template bit_cast_view<uint8_t>();
        lb &= 15;
        esimd::simd<uint8_t, kD / 2> lp = lb.template select<kD / 2, 2>(0) | (lb.template select<kD / 2, 2>(1) << 4);
#pragma unroll
        for (int cc = 0; cc < kC8; ++cc) esimd::slm_block_store<uint8_t, 16>(q_lo + static_cast<uint32_t>(cc * q_st / 2 + r * 16), lp.template select<16, 1>(cc * 16));
        sv *= 1.f / 14.f;
      }
      sq[r] = sv * kmul;
    }
    constexpr auto pfp = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
    auto prefetch = [&](int t) SYCL_ESIMD_FUNCTION {
      if (t >= ntiles) return;
      const size_t slot = slot_of(t);
      if (i < kUnits) {
        const bool isv = i >= kUnits / 2;
        const int uu = i % (kUnits / 2);
        esimd::prefetch_2d<uint8_t, 64, 16>((isv ? vp : kp) + slot * kD, kD - 1, kPage - 1, kD - 1, (uu % 2) * 64, (uu / 2) * 16, pfp);
      } else if (i < kUnits + 8) {  // the tile's scales, a 64-byte line per item
        const int l = i - kUnits;
        esimd::prefetch<uint32_t, 16>(reinterpret_cast<const uint32_t *>(l < 4 ? ksp : vsp) + slot + (l % 4) * 16, pfp);
      }
    };
    auto stage = [&](int t) SYCL_ESIMD_FUNCTION {
      if (t >= ntiles) return;
      const size_t slot = slot_of(t);
      const uint32_t at = static_cast<uint32_t>(((t - tlo) & 1) * kHalf);
      const int nt = ntok - t * kTile;
#pragma unroll 1
      for (int u = i; u < kUnits; u += NI) {
        const bool isv = u >= kUnits / 2;
        const int uu = u % (kUnits / 2), sub = uu / 2, gw = uu % 2;
        esimd::simd<uint8_t, 1024> raw = esimd::load_2d<uint8_t, 64, 16>((isv ? vp : kp) + slot * kD, kD - 1, kPage - 1, kD - 1, gw * 64, sub * 16);
        if (!isv) {
          auto r32 = raw.template bit_cast_view<uint32_t, 16, 16>();
#pragma unroll
          for (int c2 = 0; c2 < 2; ++c2) {
            esimd::simd<uint32_t, 128> kd = r32.template select<16, 1, 8, 1>(0, c2 * 8), bd;
#pragma unroll
            for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
            esimd::slm_block_store<uint32_t, 128>(at + static_cast<uint32_t>(((gw * 2 + c2) * kSubs + sub) * kOp8), bd);
          }
          continue;
        }
        const int live = nt - sub * 16;
        if (live < 16) {
#pragma unroll 1
          for (int tk = live > 0 ? live : 0; tk < 16; ++tk) raw.template select<64, 1>(tk * 64) = 0;
        }
        auto r2 = raw.template bit_cast_view<int8_t, 16, 64>();
#pragma unroll
        for (int d4 = 0; d4 < 4; ++d4) {
          const esimd::simd<int8_t, kOp> sb = r2.template select<16, 1, 16, 1>(0, d4 * 16);
          const esimd::simd<float, kOp> f = sb;
          const esimd::simd<bf16, kOp> b = f;
          esimd::slm_block_store<bf16, kOp>(at + static_cast<uint32_t>(kVo + (sub * kDc + gw * 4 + d4) * kOpBytes), v_operand(b));
        }
      }
    };
    esimd::simd<float, 2 * kDc * 128> oa(0.f);  // [half][16 dims][row]
    esimd::simd<float, 16> m_run(-INFINITY), l_run(0.f);
    const esimd::simd<int32_t, 16> t16(0, 1);
    prefetch(tlo + 1);
    prefetch(tlo + 2);
    stage(tlo);
#pragma unroll 1
    for (int t = tlo; t < ntiles; ++t) {
      esimd::barrier();  // tile t is staged, tile t - 1 has no reader left
      stage(t + 1);
      prefetch(t + 3);
      if constexpr (DEC) {
        if (hlive <= 0) continue;  // staging only
      }
      const uint32_t at = static_cast<uint32_t>(((t - tlo) & 1) * kHalf);
      const int t0 = t * kTile, nt = ntok - t0 < kTile ? ntok - t0 : kTile;
      const size_t slot = slot_of(t);
      esimd::simd<float, kTile> ks = esimd::block_load<float, kTile>(ksp + slot), vs = esimd::block_load<float, kTile>(vsp + slot);
      esimd::simd<float, 2 * kSubs * 128> S;  // [half][16 tokens][row]; int32 sums until the softmax reads them
      auto Si = S.template bit_cast_view<int32_t>();
      Si = 0;
#pragma unroll
      for (int c8 = 0; c8 < kC8; ++c8) {
        esimd::simd<int8_t, 512> qa = esimd::slm_block_load<int8_t, 512>(q_at + static_cast<uint32_t>(c8 * q_st));
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
          const esimd::simd<int8_t, kOp8> b = esimd::slm_block_load<int8_t, kOp8>(at + static_cast<uint32_t>((c8 * kSubs + sub) * kOp8));
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            if constexpr (DEC) {
              if (hf >= hlive) continue;
            }
            Si.template select<128, 1>((hf * kSubs + sub) * 128) = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, kOp8, 256>(
                esimd::simd<int32_t, 128>(Si.template select<128, 1>((hf * kSubs + sub) * 128)), b, esimd::simd<int8_t, 256>(qa.template select<256, 1>(hf * 256)));
          }
        }
      }
      if constexpr (DEC) {  // sums = 14 x (s8 codes . K) + (s4 codes . K)
        Si *= 14;
#pragma unroll 1
        for (int c8 = 0; c8 < kC8; ++c8) {
          esimd::simd<int8_t, 256> qa = esimd::slm_block_load<int8_t, 256>(q_lo + static_cast<uint32_t>(c8 * q_st / 2));
#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
            const esimd::simd<int8_t, kOp8> b = esimd::slm_block_load<int8_t, kOp8>(at + static_cast<uint32_t>((c8 * kSubs + sub) * kOp8));
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              if (hf >= hlive) continue;
              Si.template select<128, 1>((hf * kSubs + sub) * 128) = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s4, 128, kOp8, 128>(
                  esimd::simd<int32_t, 128>(Si.template select<128, 1>((hf * kSubs + sub) * 128)), b, esimd::simd<int8_t, 128>(qa.template select<128, 1>(hf * 128)));
            }
          }
        }
      }
      bool open = t0 + kTile <= p0;  // no row masks anything in this tile
      if constexpr (FL) open = open && (win <= 0 || t0 > p0 + nrows - 1 - win);
      auto dead = [&](int r, int sub) SYCL_ESIMD_FUNCTION {  // row r's masked tokens among the 16 of `sub`
        const esimd::simd<int32_t, 16> at16 = t16 + (t0 + sub * 16);
        esimd::simd_mask<16> d = (at16 > static_cast<int32_t>(rpos[r])) | (at16 >= ntok);
        if constexpr (FL) {
          if (win > 0) d |= at16 <= static_cast<int32_t>(rpos[r]) - win;
        }
        if constexpr (DEC) {
          if (treeg) {  // a block row that is not this row's ancestor or itself
            const esimd::simd<int32_t, 16> rel = at16 - p0;
            const esimd::simd<int32_t, 16> rc = esimd::max(esimd::min(rel, esimd::simd<int32_t, 16>(31)), esimd::simd<int32_t, 16>(0));
            const esimd::simd<uint32_t, 16> bit = (esimd::simd<uint32_t, 16>(static_cast<uint32_t>(ancm[r])) >> esimd::simd<uint32_t, 16>(rc)) & 1u;
            d |= (rel >= 0) & (bit == 0u);
          }
        }
        return d;
      };
      // The online softmax, 8 rows at a time; max and sum fold the 64 tokens in esimd::hmax / reduce's order (halves, lane by lane)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        if constexpr (DEC) {
          if (hf >= hlive) continue;
        }
        const int hb = hf * kSubs * 128;
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            esimd::simd<float, 16> sv = esimd::simd<int32_t, 16>(Si.template select<16, 1>(hb + sub * 128 + r * 16));
            sv = sv * static_cast<float>(sq[hf * 8 + r]);
            sv *= ks.template select<16, 1>(sub * 16);
            if (!open) sv.merge(esimd::simd<float, 16>(-INFINITY), dead(hf * 8 + r, sub));
            S.template select<16, 1>(hb + sub * 128 + r * 16) = sv;
          }
        }
        auto block = [&](int sub) SYCL_ESIMD_FUNCTION { return esimd::simd<float, 128>(S.template select<128, 1>(hb + sub * 128)); };
        const esimd::simd<float, 8> mt = fold16([](auto x, auto y) SYCL_ESIMD_FUNCTION { return esimd::max(x, y); },
                                               esimd::simd<float, 128>(esimd::max(esimd::simd<float, 128>(esimd::max(block(0), block(2))), esimd::simd<float, 128>(esimd::max(block(1), block(3))))));
        const esimd::simd<float, 8> mo = m_run.template select<8, 1>(hf * 8), mx = esimd::max(mo, mt);
        esimd::simd<float, 8> mn = mx;
        mn.merge(esimd::simd<float, 8>(0.f), mx == -INFINITY);  // no live token yet: the state stays (exp(-inf) = 0)
        const esimd::simd<float, 8> al = esimd::exp(esimd::simd<float, 8>(mo - mn));
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
#pragma unroll
          for (int r = 0; r < 8; ++r) S.template select<16, 1>(hb + sub * 128 + r * 16) -= static_cast<float>(mn[r]);
          S.template select<128, 1>(hb + sub * 128) = esimd::exp(block(sub));
        }
        const esimd::simd<float, 8> sum = fold16([](auto x, auto y) SYCL_ESIMD_FUNCTION { return x + y; },
                                                esimd::simd<float, 128>(esimd::simd<float, 128>(block(0) + block(2)) + esimd::simd<float, 128>(block(1) + block(3))));
        l_run.template select<8, 1>(hf * 8) = esimd::simd<float, 8>(l_run.template select<8, 1>(hf * 8)) * al + sum;
        m_run.template select<8, 1>(hf * 8) = mx;
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            S.template select<16, 1>(hb + sub * 128 + r * 16) *= vs.template select<16, 1>(sub * 16);
            if (!open) S.template select<16, 1>(hb + sub * 128 + r * 16).merge(esimd::simd<float, 16>(0.f), dead(hf * 8 + r, sub));  // an unwritten slot's scale may be anything
          }
        }
        if ((al != 1.f).any()) {
#pragma unroll
          for (int dc = 0; dc < kDc; ++dc) {
#pragma unroll
            for (int r = 0; r < 8; ++r) oa.template select<16, 1>((hf * kDc + dc) * 128 + r * 16) *= static_cast<float>(al[r]);
          }
        }
      }
#pragma unroll
      for (int sub = 0; sub < kSubs; ++sub) {
        if (sub * 16 >= nt) continue;
        const esimd::simd<bf16, 128> h0 = esimd::simd<float, 128>(S.template select<128, 1>(sub * 128)), h1 = esimd::simd<float, 128>(S.template select<128, 1>((kSubs + sub) * 128));
#pragma unroll
        for (int dc = 0; dc < kDc; ++dc) {
          const esimd::simd<bf16, kOp> b = esimd::slm_block_load<bf16, kOp>(at + static_cast<uint32_t>(kVo + (sub * kDc + dc) * kOpBytes));
          oa.template select<128, 1>(dc * 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(oa.template select<128, 1>(dc * 128)), b, h0);
          if constexpr (DEC) {
            if (hlive < 2) continue;
          }
          oa.template select<128, 1>((kDc + dc) * 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(oa.template select<128, 1>((kDc + dc) * 128)), b, h1);
        }
      }
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (part) {  // laid out as attn_fa's items: (8-row group, head)
        float *pb = tbuf + (static_cast<size_t>(tu * split + sp) * (QB / 8 * G) + (rg * 2 + hf) * G + h) * kPart;
#pragma unroll
        for (int dc = 0; dc < kDc; ++dc) esimd::block_store<float, 128>(pb + dc * 128, oa.template select<128, 1>((hf * kDc + dc) * 128));
        esimd::block_store<float, 8>(pb + 8 * kD, m_run.template select<8, 1>(hf * 8));
        esimd::block_store<float, 8>(pb + 8 * kD + 8, l_run.template select<8, 1>(hf * 8));
        continue;
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int j = rg * 16 + hf * 8 + r;
        if (j >= nrows) continue;
        const float L = l_run[hf * 8 + r];
        esimd::simd<bf16, kD> a;
#pragma unroll
        for (int dc = 0; dc < kDc; ++dc) a.template select<16, 1>(dc * 16) = esimd::simd<float, 16>(oa.template select<16, 1>((hf * kDc + dc) * 128 + r * 16) / L);
        esimd::block_store<bf16, kD>(attn + (static_cast<size_t>(r0 + j) * hq + kvh * G + h) * kD, a);
      }
    }
  });
}

template <QsaKv KV, int G>
sycl::event muse_fa(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *pos_word, const gqa_bf16 *qb, gqa_bf16 *attn,
                    bool windowed, const GqaTrainedPrefill *trained = nullptr, const L2AheadSet *ahead = nullptr) {
  // Split-K tail plan across all 32 Xe cores for both full and windowed ring layers (XEN_MUSE_LOC_SPLIT=0 disables windowed split).
  static const bool loc_split = [] { const char *e = std::getenv("XEN_MUSE_LOC_SPLIT"); return !e || std::string(e) != "0"; }();
  // A full layer walks the whole context, so a short call takes every work-group slot of the card (one 16-row block: 40 units on 20 Xe
  // cores, 64 on 32) instead of kFaSplitMax. A windowed layer has at most 34 tiles and gains nothing from more.
  // XEN_MUSE_ATTN_SPLIT caps it (16: as before).
  static const int full_split = [] { const char *e = std::getenv("XEN_MUSE_ATTN_SPLIT"); return e ? std::clamp(std::atoi(e), 2, kFaSplitHi) : kFaSplitHi; }();
  const bool use_trained = !windowed && trained && trained->pages && trained->counts && trained->masks;
  if constexpr (KV == QsaKv::i4 && G == 8) {
    // XEN_MUSE_I4_ATTN=1: the int4 codes stay integers (attn_i4); 32-row blocks for prompt calls, 16 for decode steps and segments.
    static const bool pipe = [] { const char *e = std::getenv("XEN_MUSE_ATTN_PIPE"); return e && std::string(e) == "1"; }();
    static const bool i4_on = [] { const char *e = std::getenv("XEN_MUSE_I4_ATTN"); return e && std::string(e) == "1"; }();
    if (i4_on && !use_trained) {
      const int seg = g_fa_dec.seg_m;
      static const bool win_fast = [] { const char *e = std::getenv("XEN_MUSE_WIN_FAST"); return e && std::string(e) == "1"; }();
      const int row_span = seg > 0 ? seg : (m < 16 ? m : 16), win_groups = (seg > 0 ? m / seg : (m + 15) / 16) * s.hkv() * G * (row_span > 8 ? 2 : 1);
      // one wave only (a core has 32 threads at 256 GRF), one core left over
      if (win_fast && windowed && s.window > 0 && c.ring_pages > 0 && s.window + row_span + 30 <= 16 * (32 * 4 + 4)) {
        const int cores = rt::launch_profile(q.get_device()).xe_cores;
        if (win_groups < cores) return attn_i4_win<G, 32>(q, s, m, c, pos_word, qb, attn, ahead);
        if (win_groups < 2 * cores) return attn_i4_win<G, 16>(q, s, m, c, pos_word, qb, attn, ahead);
      }
      auto run = [&]<int QB2>() {
        const FaTail t = windowed && !loc_split ? FaTail{}
                                                : fa_tail_plan<(QB2 / 8) * G>(q, (seg > 0 ? m / seg : (m + QB2 - 1) / QB2) * s.hkv(), windowed ? kFaSplitMax : full_split);
        sycl::event e;
        if (pipe) e = windowed ? attn_i4<G, QB2, true, true>(q, s, m, c, pos_word, qb, attn, t) : attn_i4<G, QB2, false, true>(q, s, m, c, pos_word, qb, attn, t);
        else e = windowed ? attn_i4<G, QB2, true>(q, s, m, c, pos_word, qb, attn, t) : attn_i4<G, QB2, false>(q, s, m, c, pos_word, qb, attn, t);
        if (t.tail) e = attn_fa_merge<G, QB2, 128>(q, s, m, pos_word, nullptr, 0, attn, t);
        return e;
      };
      return seg <= 0 && m > 32 ? run.template operator()<32>() : run.template operator()<16>();
    }
  }
  if constexpr (KV == QsaKv::i8 && G == 16) {  // one and two cards; 8 q heads per kv head (four cards) keep attn_fa below
    if (!use_trained && g_fa_dec.seg_m == 0 && !g_fa_dec.on && m > kMusePfRows && muse_pf_i8()) {
      const FaTail t = windowed && !loc_split ? FaTail{} : fa_tail_plan<2 * G>(q, (m + 31) / 32 * s.hkv(), windowed ? kFaSplitMax : full_split);
      sycl::event e = windowed ? attn_pf_i8<G, true>(q, s, m, c, pos_word, qb, attn, t) : attn_pf_i8<G, false>(q, s, m, c, pos_word, qb, attn, t);
      return t.tail ? attn_fa_merge<G, 32, 128>(q, s, m, pos_word, nullptr, 0, attn, t) : e;
    }
  }
  if constexpr (KV == QsaKv::i8 && G == 16) {
    if (c.dec_i8 && !windowed && !use_trained && g_fa_dec.seg_m == 0 && m <= 24) {
      const FaTail t = fa_tail_plan<2 * G>(q, s.hkv(), full_split);
      if (t.tail) {
        attn_pf_i8<G, false, true>(q, s, m, c, pos_word, qb, attn, t);
        return attn_fa_merge<G, 32, 128>(q, s, m, pos_word, nullptr, 0, attn, t);
      }
    }
  }
  constexpr int QB = 16;
  if (windowed && !loc_split) return attn_fa<KV, G, QB, true, 0, 128, true>(q, s, m, c, pos_word, nullptr, 0, qb, attn, nullptr, FaTail{});
  const int seg_m = g_fa_dec.seg_m;
  const int blocks = seg_m > 0 ? (m / seg_m) : ((m + QB - 1) / QB);
  const FaTail tp = fa_tail_plan<(QB / 8) * G>(q, blocks * s.hkv(), windowed ? kFaSplitMax : full_split);
  sycl::event e;
  bool pf_i8 = false;
  if constexpr (KV == QsaKv::i8) {
    pf_i8 = !use_trained && seg_m == 0 && m > kMusePfRows && muse_pf_i8();
    if (pf_i8)
      e = windowed ? attn_fa<KV, G, QB, false, 1, 128, true>(q, s, m, c, pos_word, nullptr, 0, qb, attn, nullptr, tp)
                   : attn_fa<KV, G, QB, false, 1, 128, false>(q, s, m, c, pos_word, nullptr, 0, qb, attn, nullptr, tp);
  }
  if (pf_i8) {
    // submitted above
  } else if (windowed) {
    e = attn_fa<KV, G, QB, true, 0, 128, true>(q, s, m, c, pos_word, nullptr, 0, qb, attn, nullptr, tp);
  } else if (trained && trained->pages && trained->counts && trained->masks) {
    e = attn_fa<KV, G, QB, true, 0, 128, false, false, true>(q, s, m, c, pos_word, nullptr, 0, qb, attn, nullptr, tp, nullptr, *trained);
  } else {
    e = attn_fa<KV, G, QB, true, 0, 128, false>(q, s, m, c, pos_word, nullptr, 0, qb, attn, nullptr, tp);
  }
  if (tp.tail) e = attn_fa_merge<G, QB, 128>(q, s, m, pos_word, nullptr, 0, attn, tp);
  return e;
}
}  // namespace

bool gqa_muse_dec_i8(int m, int64_t pos) {
  static const bool on = [] {
    const char *e = std::getenv("XEN_MUSE_DEC_ATTN");
    const std::string_view s = e ? e : "exact";
    if (s != "exact" && s != "i8") throw std::invalid_argument("XEN_MUSE_DEC_ATTN: exact or i8");
    return s == "i8";
  }();
  // attn_fa runs up to 16 rows as one work-group plan and 17+ as two; below these positions it is the faster one (B70)
  return on && m <= 24 && pos >= (m > 8 && m <= 16 ? 65536 : 12288);
}

sycl::event gqa_attn_fa_muse(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *pos_word, const gqa_bf16 *qb,
                             gqa_bf16 *attn, bool windowed, const int32_t *tree_rec, const int32_t *seg_rec, int seg_m,
                             const uint32_t *tree_ancm, const int32_t *tree_depths, const GqaTrainedPrefill *trained, const L2AheadSet *ahead) {
  if ((s.kv != QsaKv::bf16 && s.kv != QsaKv::i8 && s.kv != QsaKv::i4) || s.head_dim != 128 || (s.grp() != 16 && s.grp() != 8) || s.gate)
    throw std::invalid_argument("gqa_attn_fa_muse: bf16, int8 or int4 KV, head_dim 128, 8 or 16 q heads per kv head, no gate");
  if ((seg_rec != nullptr) != (seg_m > 0))
    throw std::invalid_argument("gqa_attn_fa_muse: seg_rec and seg_m > 0 must be provided together");
  if ((tree_ancm != nullptr) != (tree_depths != nullptr))
    throw std::invalid_argument("gqa_attn_fa_muse: tree_ancm and tree_depths must be set together");
  if (tree_ancm && (m < 1 || m > kWideTreeRows || seg_m > 0 || seg_rec != nullptr))
    throw std::invalid_argument("gqa_attn_fa_muse: wide tree requires single-segment 1..32 rows");
  if (seg_m > 0) {
    if (seg_m > 16 || m < seg_m || (m % seg_m) != 0)
      throw std::invalid_argument("gqa_attn_fa_muse: seg_m must be in 1..16 and divide m");
    if (c.slot_pages <= 0)
      throw std::invalid_argument("gqa_attn_fa_muse: multi-segment mode requires c.slot_pages > 0");
  } else if (c.slot_pages) {
    throw std::invalid_argument("gqa_attn_fa_muse: single-segment mode expects c.slot_pages == 0 (offset c.pages per slot)");
  }
  const int row_span = seg_m > 0 ? seg_m : m;
  if (windowed && (s.window <= 0 || c.ring_pages < (s.window + row_span - 2) / kTile + 2))
    throw std::invalid_argument("gqa_attn_fa_muse: a windowed layer needs its window and a ring of window + rows pages");
  struct Guard {
    Guard(int sp, const int32_t *tr, const int32_t *sr, int sm, const uint32_t *ta, const int32_t *td) {
      g_fa_dec = FaDec{nullptr, sp, tr != nullptr || sr != nullptr || ta != nullptr, tr, sr, sm, ta, td};
    }
    ~Guard() { g_fa_dec = FaDec{}; }
  } guard(seg_m > 0 ? c.slot_pages : 0, tree_rec, seg_rec, seg_m, tree_ancm, tree_depths);
  if (s.grp() == 8) {
    if (s.kv == QsaKv::i4) return muse_fa<QsaKv::i4, 8>(q, s, m, c, pos_word, qb, attn, windowed, trained, ahead);
    return s.kv == QsaKv::i8 ? muse_fa<QsaKv::i8, 8>(q, s, m, c, pos_word, qb, attn, windowed, trained, ahead)
                             : muse_fa<QsaKv::bf16, 8>(q, s, m, c, pos_word, qb, attn, windowed, trained, ahead);
  }
  if (s.kv == QsaKv::i4) return muse_fa<QsaKv::i4, 16>(q, s, m, c, pos_word, qb, attn, windowed, trained, ahead);
  return s.kv == QsaKv::i8 ? muse_fa<QsaKv::i8, 16>(q, s, m, c, pos_word, qb, attn, windowed, trained, ahead)
                           : muse_fa<QsaKv::bf16, 16>(q, s, m, c, pos_word, qb, attn, windowed, trained, ahead);
}

int gqa_attn_fa_rows(const GqaShape &s, int rows_per_group) {
  if (rows_per_group > 0) return rows_per_group;
  if (s.head_dim == 128) return 32;  // llama (grp 7) and flint (grp 8)
  return s.grp() == 6 ? 40 : 16;
}

sycl::event gqa_attn_fa(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *pos_word, const float *y, int ldy,
                        const gqa_bf16 *qb, gqa_bf16 *attn, int rows_per_group, bool p_lo, int qk, const gqa_bf16 *sinks, const GqaPageSets *page_sets) {
  if (s.kv == QsaKv::i4) throw std::invalid_argument("gqa_attn_fa: int4 KV is built for gqa_attn_fa_muse");
  if (c.slot_pages) throw std::invalid_argument("gqa_attn_fa: one slot (page table without slot stride)");
  if (page_sets) {
    if (s.head_dim != 256 || s.grp() != 6 || s.window > 0 || sinks || c.ring_pages > 0)
      throw std::invalid_argument("gqa_attn_fa: page sets are built for 6 q heads per kv head at head_dim 256 (no window / ring / sinks)");
    const int blocks = (m + gqa_attn_fa_rows(s, rows_per_group) - 1) / gqa_attn_fa_rows(s, rows_per_group);
    if (!page_sets->valid() || blocks > page_sets->blocks) throw std::invalid_argument("gqa_attn_fa: the page sets hold fewer row blocks than the call has");
  }
  if (s.kv == QsaKv::i8v4 && (s.head_dim != 256 || s.grp() != 6)) throw std::invalid_argument("gqa_attn_fa: int8-v4 KV is built for 6 q heads per kv head at head_dim 256");
  if (s.head_dim == 128 && s.grp() == 8) {  // arch flint: window, ring, sinks; 2 / 3 / 4 x 8 = 16 / 24 / 32 items
    if (s.gate) throw std::invalid_argument("gqa_attn_fa: grp 8 (flint) runs without gate");
    if (qk != 0 && (qk != 2 || p_lo || s.kv != QsaKv::i8)) throw std::invalid_argument("gqa_attn_fa: grp 8 (flint): qk 0, or 2 on the int8 KV with P hi only");
    if (c.ring_pages > 0 && (s.window <= 0 || c.ring_pages < (s.window + m - 2) / kTile + 2))
      throw std::invalid_argument("gqa_attn_fa: the KV ring must hold the window and the call's rows");
    if (rows_per_group == 0 || rows_per_group == 32) return fa_flint<32>(q, s, m, c, pos_word, y, ldy, qb, attn, p_lo, qk, sinks);
    if (rows_per_group == 16) return fa_flint<16>(q, s, m, c, pos_word, y, ldy, qb, attn, p_lo, qk, sinks);
    if (rows_per_group == 24) return fa_flint<24>(q, s, m, c, pos_word, y, ldy, qb, attn, p_lo, qk, sinks);
    throw std::invalid_argument("gqa_attn_fa: grp 8 runs 16 / 24 / 32 rows per group");
  }
  if (s.window > 0 || sinks || c.ring_pages > 0) throw std::invalid_argument("gqa_attn_fa: windows / sinks / rings are built for grp 8 at head_dim 128");
  if (qk < 0 || qk > 2) throw std::invalid_argument("gqa_attn_fa: qk 0 (bf16), 1 (int8 q), 2 (int8 hi + lo q)");
  if (qk && !qsa_kv_scaled(s.kv)) throw std::invalid_argument("gqa_attn_fa: int8 q.k needs the int8 KV");
  if (qk == 2 && p_lo) throw std::invalid_argument("gqa_attn_fa: qk 2 runs with P hi only (p_lo false)");
  if (s.head_dim == 128) {  // arch llama: grp 7 (Nanbeige4.3), no gate; 4 x 7 = 28 items at 32 rows, 2 x 7 at 16
    if (s.grp() != 7 || s.gate || s.qk_norm) throw std::invalid_argument("gqa_attn_fa: head_dim 128 is built for 7 q heads per kv head without gate");
    if (rows_per_group == 0 || rows_per_group == 32) return fa_kv<7, 32, 128>(q, s, m, c, pos_word, y, ldy, qb, attn, p_lo, qk);
    if (rows_per_group == 16) return fa_kv<7, 16, 128>(q, s, m, c, pos_word, y, ldy, qb, attn, p_lo, qk);
    if (rows_per_group == 24) return fa_kv<7, 24, 128>(q, s, m, c, pos_word, y, ldy, qb, attn, p_lo, qk);
    throw std::invalid_argument("gqa_attn_fa: head_dim 128 runs 16 / 24 / 32 rows per group");
  }
  if (s.grp() == 6) {
    if (rows_per_group == 0 || rows_per_group == 40) return fa_kv<6, 40>(q, s, m, c, pos_word, y, ldy, qb, attn, p_lo, qk, page_sets);
    if (rows_per_group == 32) return fa_kv<6, 32>(q, s, m, c, pos_word, y, ldy, qb, attn, p_lo, qk, page_sets);
    if (rows_per_group == 16) return fa_kv<6, 16>(q, s, m, c, pos_word, y, ldy, qb, attn, p_lo, qk, page_sets);
  }
  if (s.grp() == 12) {
    if (rows_per_group == 0 || rows_per_group == 16) return fa_kv<12, 16>(q, s, m, c, pos_word, y, ldy, qb, attn, p_lo, qk);
    if (rows_per_group == 8) return fa_kv<12, 8>(q, s, m, c, pos_word, y, ldy, qb, attn, p_lo, qk);
  }
  throw std::invalid_argument("gqa_attn_fa: built for 6 (16 / 32 / 40 rows per group) or 12 (8 / 16) q heads per kv head");
}

}  // namespace xenithium::kernels
