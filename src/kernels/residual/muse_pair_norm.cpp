// Xenithium · fused Muse sublayer epilogue (ESIMD): see muse_pair_norm.hpp.
#include "xenithium/kernels/residual/muse_pair_norm.hpp"

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "comm/mailbox_esimd.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kGroupCols = 256;
constexpr int kChunk = 64;
constexpr int kChunksPerGroup = kGroupCols / kChunk;  // 4
constexpr int kI8Group = 32;
constexpr int kI8SubGroups = kGroupCols / kI8Group;   // 8
constexpr int kI8CodeWords = kGroupCols / 4;          // 64 uint32 words (256 B)
constexpr int kMaxGroups = 64;                        // up to n = 16384 (Muse D = 6656 => ng = 26)
constexpr uint32_t kSlmBankBytes = static_cast<uint32_t>(kMaxGroups * sizeof(float));  // 256 B per reduction bank
static_assert(kMaxGroups == 64 && kMaxGroups >= 32, "SLM reduction assumes 32..64 group slots");
static_assert(kI8SubGroups == 8 && (kI8SubGroups & 1) == 0, "packed bf16 scales need even subgroup count");
static_assert(kI8CodeWords + kI8SubGroups / 2 <= kGroupCols, "int8-g32 wire payload must fit inside one 256-word group slot");

// WIRE_MODE: 0 = TP1 (no wire), 1 = fp32 wire, 2 = bf16 wire, 3 = int8-g32 wire; QUAD = false (TP2) / true (TP4 WireQuad)
template <int WIRE_MODE, bool DO_QAT, bool WRITE_XN, bool QUAD>
class MusePairNormQatK;

inline esimd::simd<float, kGroupCols> i8_exchange_256(
    esimd::simd<float, kGroupCols> vals,
    uint32_t *peer_slot,
    uint32_t *slot,
    uint64_t wait_cycles,
    uint32_t *error,
    uint32_t spin_backoff) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, kI8CodeWords> mine_codes;
  esimd::simd<bf16, kI8SubGroups> mine_scales_b;
  esimd::simd<float, kGroupCols> own_q;
#pragma unroll
  for (int b = 0; b < kI8SubGroups; ++b) {
    const esimd::simd<float, kI8Group> v = vals.template select<kI8Group, 1>(b * kI8Group);
    const float amax = esimd::hmax<float>(esimd::abs(v));
    const bf16 sb = static_cast<bf16>(amax * (1.0f / 127.0f));
    const float sc_raw = static_cast<float>(sb);
    const bool is_nan = !(sc_raw == sc_raw);
    const bool is_zero = (!is_nan) && (sc_raw <= 1e-30f);
    const float sc = is_zero ? 1.0f : sc_raw;
    const float inv_s = (is_zero || is_nan) ? 0.0f : (1.0f / sc);
    esimd::simd<float, kI8Group> c(0.0f);
    if (!is_nan && !is_zero) {
      c = esimd::rnde<float, kI8Group>(v * inv_s);
      c = esimd::min<float, kI8Group>(esimd::max<float, kI8Group>(c, esimd::simd<float, kI8Group>(-127.0f)),
                                      esimd::simd<float, kI8Group>(127.0f));
    }
    own_q.template select<kI8Group, 1>(b * kI8Group) = c * sc;  // if is_nan: 0 * NaN = NaN propagates symmetrically
    esimd::simd<uint8_t, kI8Group> cb = esimd::convert<uint8_t>(esimd::convert<int32_t>(c) + 127);
    mine_codes.template select<kI8Group / 4, 1>(b * (kI8Group / 4)) = cb.template bit_cast_view<uint32_t>().read();
    mine_scales_b[b] = static_cast<bf16>(sc);
  }
  const esimd::simd<uint32_t, kI8SubGroups / 2> mine_sw = mail::pack_bf16<kI8SubGroups>(mine_scales_b);
  mail::mail_send<kI8CodeWords>(peer_slot, mine_codes, kPairMailEmpty, mail::kNanWord);
  mail::mail_send<kI8SubGroups / 2>(peer_slot + kI8CodeWords, mine_sw, kPairMailEmpty, mail::kNanPairWord);
  esimd::simd<uint32_t, kI8CodeWords> got_codes =
      mail::mail_take<kI8CodeWords>(slot, kPairMailEmpty, wait_cycles, error, mail::kNanWord, spin_backoff);
  const esimd::simd<uint32_t, kI8SubGroups / 2> got_sw =
      mail::mail_take<kI8SubGroups / 2>(slot + kI8CodeWords, kPairMailEmpty, wait_cycles, error, mail::kNanPairWord, spin_backoff);
  const esimd::simd<bf16, kI8SubGroups> peer_scales_b = mail::unpack_bf16<kI8SubGroups>(got_sw);
  esimd::simd<float, kGroupCols> sum_f;
#pragma unroll
  for (int b = 0; b < kI8SubGroups; ++b) {
    esimd::simd<uint32_t, kI8Group / 4> cw = got_codes.template select<kI8Group / 4, 1>(b * (kI8Group / 4));
    const esimd::simd<uint8_t, kI8Group> cb = cw.template bit_cast_view<uint8_t>().read();
    const esimd::simd<float, kI8Group> c = esimd::convert<float>(esimd::convert<int32_t>(cb) - 127);
    const float sc = static_cast<float>(peer_scales_b[b]);
    sum_f.template select<kI8Group, 1>(b * kI8Group) = esimd::simd<float, kI8Group>(own_q.template select<kI8Group, 1>(b * kI8Group)) + c * sc;
  }
  return sum_f;
}


// ---- lane-exchange helpers (quantise / dequantise one 256-column group; same arithmetic as i8_exchange_256) ----
inline void i8_quant_256(esimd::simd<float, kGroupCols> vals, esimd::simd<uint32_t, kI8CodeWords> &codes,
                         esimd::simd<uint32_t, kI8SubGroups / 2> &sw) SYCL_ESIMD_FUNCTION {
  // the largest of every 32 columns, all 8 sub-groups at once
  esimd::simd<float, 256> a = esimd::abs(vals);
  esimd::simd<float, 128> a1 = esimd::max<float, 128>(a.template select<128, 2>(0), a.template select<128, 2>(1));
  esimd::simd<float, 64> a2 = esimd::max<float, 64>(a1.template select<64, 2>(0), a1.template select<64, 2>(1));
  esimd::simd<float, 32> a3 = esimd::max<float, 32>(a2.template select<32, 2>(0), a2.template select<32, 2>(1));
  esimd::simd<float, 16> a4 = esimd::max<float, 16>(a3.template select<16, 2>(0), a3.template select<16, 2>(1));
  const esimd::simd<float, kI8SubGroups> amax = esimd::max<float, 8>(a4.template select<8, 2>(0), a4.template select<8, 2>(1));
  const esimd::simd<bf16, kI8SubGroups> raw_b = amax * (1.0f / 127.0f);
  esimd::simd<float, kI8SubGroups> sc = raw_b;
  const esimd::simd_mask<kI8SubGroups> is_nan = sc != sc, is_zero = sc <= 1e-30f;
  sc.merge(1.0f, is_zero);
  esimd::simd<float, kI8SubGroups> inv = 1.0f / sc;
  inv.merge(0.0f, is_nan | is_zero);
#pragma unroll
  for (int b = 0; b < kI8SubGroups; ++b) {
    // inv is 0 for an all-zero or NaN sub-group; a NaN product takes the zero code, where the clamp would make it a bound
    esimd::simd<float, kI8Group> c = esimd::rnde<float, kI8Group>(esimd::simd<float, kI8Group>(vals.template select<kI8Group, 1>(b * kI8Group)) * static_cast<float>(inv[b]));
    c.merge(0.0f, c != c);
    c = esimd::min<float, kI8Group>(esimd::max<float, kI8Group>(c, esimd::simd<float, kI8Group>(-127.0f)), esimd::simd<float, kI8Group>(127.0f));
    esimd::simd<uint8_t, kI8Group> cb = esimd::convert<uint8_t>(esimd::convert<int32_t>(c) + 127);
    codes.template select<kI8Group / 4, 1>(b * (kI8Group / 4)) = cb.template bit_cast_view<uint32_t>().read();
  }
  const esimd::simd<bf16, kI8SubGroups> scales_b = sc;
  sw = mail::pack_bf16<kI8SubGroups>(scales_b);
}
inline esimd::simd<float, kGroupCols> i8_deq_256(esimd::simd<uint32_t, kI8CodeWords> codes,
                                                esimd::simd<uint32_t, kI8SubGroups / 2> sw) SYCL_ESIMD_FUNCTION {
  const esimd::simd<bf16, kI8SubGroups> scales_b = mail::unpack_bf16<kI8SubGroups>(sw);
  esimd::simd<float, kGroupCols> out;
#pragma unroll
  for (int b = 0; b < kI8SubGroups; ++b) {
    esimd::simd<uint32_t, kI8Group / 4> cw = codes.template select<kI8Group / 4, 1>(b * (kI8Group / 4));
    const esimd::simd<uint8_t, kI8Group> cb = cw.template bit_cast_view<uint8_t>().read();
    const esimd::simd<float, kI8Group> c = esimd::convert<float>(esimd::convert<int32_t>(cb) - 127);
    const float sc = static_cast<float>(scales_b[b]);
    out.template select<kI8Group, 1>(b * kI8Group) = c * sc;
  }
  return out;
}
// ---- reduce-scatter exchange: rows of N = 64 j columns, codes (+127) and bf16 scales per 32 columns, all sub-groups at once ----
template <int N>
inline esimd::simd<float, N> rs_deq(const uint8_t *codes, const uint8_t *scales) SYCL_ESIMD_FUNCTION {
  constexpr int NG = N / kI8Group;
  const esimd::simd<uint32_t, N / 4> cw = esimd::block_load<uint32_t, N / 4>(reinterpret_cast<const uint32_t *>(codes));
  esimd::simd<uint32_t, NG / 2> sw = esimd::block_load<uint32_t, NG / 2>(reinterpret_cast<const uint32_t *>(scales));
  const esimd::simd<float, NG> sc = mail::unpack_bf16<NG>(sw);
  esimd::simd<uint32_t, N / 4> cc = cw;
  esimd::simd<uint8_t, N> cb = cc.template bit_cast_view<uint8_t>().read();
  esimd::simd<float, N> f = esimd::simd<float, N>(cb) - 127.f;
#pragma unroll
  for (int g = 0; g < NG; ++g) f.template select<kI8Group, 1>(g * kI8Group) *= static_cast<float>(sc[g]);
  return f;
}
template <int N>
inline void rs_quant(esimd::simd<float, N> v, uint8_t *codes, uint8_t *scales) SYCL_ESIMD_FUNCTION {
  constexpr int NG = N / kI8Group;
  esimd::simd<float, N> a = esimd::abs(v);
  esimd::simd<float, N / 2> a1 = esimd::max<float, N / 2>(a.template select<N / 2, 2>(0), a.template select<N / 2, 2>(1));
  esimd::simd<float, N / 4> a2 = esimd::max<float, N / 4>(a1.template select<N / 4, 2>(0), a1.template select<N / 4, 2>(1));
  esimd::simd<float, N / 8> a3 = esimd::max<float, N / 8>(a2.template select<N / 8, 2>(0), a2.template select<N / 8, 2>(1));
  esimd::simd<float, N / 16> a4 = esimd::max<float, N / 16>(a3.template select<N / 16, 2>(0), a3.template select<N / 16, 2>(1));
  esimd::simd<float, NG> am = esimd::max<float, NG>(a4.template select<NG, 2>(0), a4.template select<NG, 2>(1));
  esimd::simd<bf16, NG> sb = esimd::simd<float, NG>(am * (1.0f / 127.0f));
  esimd::simd<float, NG> sc = sb;
  sc.merge(1.0f, sc <= 1e-30f);  // (a NaN group keeps its NaN scale: the sum is NaN on every card)
  const esimd::simd<float, NG> inv = esimd::inv(sc);
#pragma unroll
  for (int g = 0; g < NG; ++g) v.template select<kI8Group, 1>(g * kI8Group) *= static_cast<float>(inv[g]);
  v = esimd::max<float, N>(esimd::min<float, N>(esimd::rnde<float, N>(v), 127.0f), -127.0f) + 127.0f;
  const esimd::simd<uint32_t, N> ci = v;
  esimd::simd<uint8_t, N> cb = ci;
  sb = sc;
  esimd::block_store<uint32_t, N / 4>(reinterpret_cast<uint32_t *>(codes), cb.template bit_cast_view<uint32_t>().read());
  esimd::block_store<uint32_t, NG / 2>(reinterpret_cast<uint32_t *>(scales), mail::pack_bf16<NG>(sb));
}
// The mailbox form (decode): a row in 16 blocks of 416 columns, blocks 4 o .. 4 o + 3 summed on card o. A block's message is 416 codes + 13 bf16
// scales + 6 zero bytes = 7 whole lines; a row costs a card 84 lines out per direction (the two full hops: 130, their 16 B scale
// messages a line each), and peer stores go out at a fixed rate per line.
constexpr int kRsCols = 416, kRsGroups = 13, kRsWords = 112, kRsBlocks = 16;
inline constexpr auto kUc64 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                                esimd::alignment<64>};
inline esimd::simd<uint32_t, kRsWords> rs_pack(esimd::simd<float, kRsCols> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, kRsCols> a = esimd::abs(v);
  esimd::simd<float, 208> a1 = esimd::max<float, 208>(a.template select<208, 2>(0), a.template select<208, 2>(1));
  esimd::simd<float, 104> a2 = esimd::max<float, 104>(a1.template select<104, 2>(0), a1.template select<104, 2>(1));
  esimd::simd<float, 52> a3 = esimd::max<float, 52>(a2.template select<52, 2>(0), a2.template select<52, 2>(1));
  esimd::simd<float, 26> a4 = esimd::max<float, 26>(a3.template select<26, 2>(0), a3.template select<26, 2>(1));
  esimd::simd<float, 16> am(0.0f);
  am.template select<kRsGroups, 1>(0) = esimd::max<float, kRsGroups>(a4.template select<kRsGroups, 2>(0), a4.template select<kRsGroups, 2>(1));
  esimd::simd<bf16, 16> sb = esimd::simd<float, 16>(am * (1.0f / 127.0f));
  esimd::simd<float, 16> sc = sb;
  sc.merge(1.0f, sc <= 1e-30f);
  const esimd::simd<float, 16> inv = esimd::inv(sc);
#pragma unroll
  for (int g = 0; g < kRsGroups; ++g) v.template select<kI8Group, 1>(g * kI8Group) *= static_cast<float>(inv[g]);
  v = esimd::max<float, kRsCols>(esimd::min<float, kRsCols>(esimd::rnde<float, kRsCols>(v), 127.0f), -127.0f) + 127.0f;
  const esimd::simd<uint32_t, kRsCols> ci = v;
  esimd::simd<uint8_t, kRsCols> cb = ci;
  sb = sc;
  sb.template select<16 - kRsGroups, 1>(kRsGroups) = bf16(0.0f);
  esimd::simd<uint32_t, kRsWords> w;
  w.template select<104, 1>(0) = cb.template bit_cast_view<uint32_t>().read();
  w.template select<8, 1>(104) = mail::pack_bf16<16>(sb);
  w.merge(esimd::simd<uint32_t, kRsWords>(mail::kNanPairWord), w == kPairMailEmpty);
  return w;
}
inline esimd::simd<float, kRsCols> rs_unpack(esimd::simd<uint32_t, kRsWords> w) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 104> cw = w.template select<104, 1>(0);
  esimd::simd<uint8_t, kRsCols> cb = cw.template bit_cast_view<uint8_t>().read();
  const esimd::simd<float, 16> sc = mail::unpack_bf16<16>(esimd::simd<uint32_t, 8>(w.template select<8, 1>(104)));
  esimd::simd<float, kRsCols> f = esimd::simd<float, kRsCols>(cb) - 127.0f;
#pragma unroll
  for (int g = 0; g < kRsGroups; ++g) f.template select<kI8Group, 1>(g * kI8Group) *= static_cast<float>(sc[g]);
  return f;
}
inline void rs_store(uint32_t *p, esimd::simd<uint32_t, kRsWords> w) SYCL_ESIMD_FUNCTION {
  esimd::block_store<uint32_t, 64>(p, w.template select<64, 1>(0), kUc64);
  esimd::block_store<uint32_t, 32>(p + 64, w.template select<32, 1>(64), kUc64);
  esimd::block_store<uint32_t, 16>(p + 96, w.template select<16, 1>(96), kUc64);
}
inline esimd::simd<uint32_t, kRsWords> rs_load(const uint32_t *p) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, kRsWords> w;
  w.template select<64, 1>(0) = esimd::block_load<uint32_t, 64>(p, kUc64);
  w.template select<32, 1>(64) = esimd::block_load<uint32_t, 32>(p + 64, kUc64);
  w.template select<16, 1>(96) = esimd::block_load<uint32_t, 16>(p + 96, kUc64);
  return w;
}
// mail::mail_take for one block message
inline esimd::simd<uint32_t, kRsWords> rs_take(uint32_t *slot, uint64_t wait_cycles, uint32_t *error, uint32_t spin_backoff) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, kRsWords> got = rs_load(slot);
  if ((got == kPairMailEmpty).any()) {
    const uint64_t t0 = esimd::rdtsc();
    uint32_t delay = 0;
    do {
      if (esimd::rdtsc() - t0 > wait_cycles) {
        error[0] = 1u;
        got = mail::kNanPairWord;
        break;
      }
      mail::spin_pause(delay, spin_backoff);
      mail::poll_fence(spin_backoff);
      got = rs_load(slot);
    } while ((got == kPairMailEmpty).any());
  }
  rs_store(slot, esimd::simd<uint32_t, kRsWords>(kPairMailEmpty));
  return got;
}
template <class T> struct MuseRsQuantK;
template <class T> struct MuseRsSumK;
struct MuseLaneWait3K;
template <class T> struct MuseLaneQuantK;
struct MuseLaneRequantK;
struct MuseLaneWaitK;

inline float slm_sum_groups(uint32_t bank_off, int ng) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 32> s0 = esimd::slm_block_load<float, 32>(bank_off);
  const esimd::simd<int, 32> idx0(0, 1);
  s0.merge(0.0f, idx0 >= ng);
  float total = esimd::reduce<float>(s0, std::plus<>{});
  if (ng > 32) {
    esimd::simd<float, 32> s1 = esimd::slm_block_load<float, 32>(bank_off + 32u * sizeof(float));
    const esimd::simd<int, 32> idx1(32, 1);
    s1.merge(0.0f, idx1 >= ng);
    total += esimd::reduce<float>(s1, std::plus<>{});
  }
  return total;
}

template <int WIRE_MODE, bool DO_QAT, bool WRITE_XN, bool QUAD>
sycl::event launch_fused(
    sycl::queue &q,
    const float *part,
    const PairRowsWire *wire,
    int parity,
    bf16 *res,
    const bf16 *post_gain,
    const bf16 *pre_gain,
    int n,
    float post_eps,
    float pre_eps,
    int rows,
    bool pre_centered,
    bf16 *xn_out,
    int8_t *qat_aq,
    float *qat_sa,
    bf16 *qat_rs,
    int ng_pad,
    const uint8_t *lane_own,
    const uint8_t *lane_peer,
    const QatCorrIn &cin = {},
    const L2AheadSet *ahead = nullptr) {
  const bf16 *const c_rs = cin.rs, *const c_w = cin.corr;
  const int c_ng = cin.ng, c_pad = cin.ng_pad, c_ld = cin.ld;
  constexpr bool kHasWire = (WIRE_MODE != 0 && WIRE_MODE != 4 && WIRE_MODE != 5);
  const int ng = n / kGroupCols;
  uint32_t *const wire_inbox = (kHasWire && !QUAD) ? wire->inbox : nullptr;
  uint32_t *const wire_peer = (kHasWire && !QUAD) ? wire->peer_inbox : nullptr;
  const mail::QuadPeers qp = (kHasWire && QUAD) ? mail::quad_peers(wire->quad) : mail::QuadPeers{};
  uint32_t *rs_box[4] = {nullptr, nullptr, nullptr, nullptr};
  if constexpr (WIRE_MODE == 6)
    for (int k = 0; k < 4; ++k) rs_box[k] = wire->quad.inbox[static_cast<size_t>(k)];
  uint32_t *const rs_box0 = rs_box[0], *const rs_box1 = rs_box[1], *const rs_box2 = rs_box[2], *const rs_box3 = rs_box[3];
  const int rs_card = WIRE_MODE == 6 ? wire->quad.card : 0;
  const size_t hop_words = (kHasWire && QUAD) ? (2ull * static_cast<size_t>(wire->rows_max) * static_cast<size_t>(wire->n_max)) : 0ull;
  uint32_t *const wire_error = kHasWire ? wire->error : nullptr;
  const uint64_t wait_cycles = kHasWire ? wire->wait_cycles : 0ull;
  const uint32_t spin_backoff = kHasWire ? wire->spin_backoff : 0u;
  const size_t at0 = kHasWire ? static_cast<size_t>(parity & 1) * static_cast<size_t>(wire->rows_max) : 0ull;
  const int wire_n_max = kHasWire ? wire->n_max : 0;

  // XEN_MUSE_FAST_HELPERS=1: the QAT scales and row sums of a row go through SLM and one item writes them in blocks (a 4- and a 2-byte store per item into
  // shared lines cost about 1 us per launch). The same values.
  static const bool gather_on = [] { const char *e = std::getenv("XEN_MUSE_FAST_HELPERS"); return e && std::string(e) == "1"; }();
  const bool gather = gather_on && ng >= 16 && ng <= 32 && ng_pad == 32;
  return q.parallel_for<MusePairNormQatK<WIRE_MODE, DO_QAT, WRITE_XN, QUAD>>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * static_cast<size_t>(ng), static_cast<size_t>(ng)),
      [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        // Two disjoint 256-byte SLM banks (bank 0 = ss1, bank 1 = ss2) eliminate any cross-barrier overwrite hazard.
        constexpr uint32_t kSumBank = 2u * kSlmBankBytes + (WIRE_MODE == 6 ? kRsBlocks * kRsCols * 2u : 0u);  // the QAT row sums (gather)
        esimd::slm_init<kSumBank + kSlmBankBytes>();
        const int row = static_cast<int>(it.get_group(0));
        const int g = static_cast<int>(it.get_local_id(0));
        const int c0 = g * kGroupCols;
        const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n);
        const size_t base = row_off + static_cast<size_t>(c0);

        // Stage 1: Load local partial (+ optional TP2/TP4 mailbox exchange), round to bf16, and accumulate ss1.
        esimd::simd<bf16, kGroupCols> o_bf16;
        esimd::simd<float, kChunk> ss1_v(0.0f);

        if constexpr (WIRE_MODE == 6) {
          // reduce-scatter through the mailboxes: the first 16 items exchange a block each, the row passes to the 256-column items in SLM
          if (ahead && g >= kRsBlocks) l2_ahead(ahead, row * (ng - kRsBlocks) + g - kRsBlocks, rows * (ng - kRsBlocks));
          if (g < kRsBlocks) {
            const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max);
            uint32_t *const box[4] = {rs_box0, rs_box1, rs_box2, rs_box3};
            uint32_t *const mine = box[rs_card] + at;
            const int owner = g >> 2, sub = g & 3;
            const float *src = part + row_off + static_cast<size_t>(g) * kRsCols;
            esimd::simd<float, kRsCols> v;
#pragma unroll
            for (int ch = 0; ch < 6; ++ch) v.template select<64, 1>(ch * 64) = esimd::block_load<float, 64>(src + ch * 64);
            v.template select<32, 1>(384) = esimd::block_load<float, 32>(src + 384);
            if (c_rs) {
#pragma unroll 1
              for (int k = 0; k < c_ng; ++k)
#pragma unroll
                for (int b = 0; b < 832; b += 208)
                  esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(c_w + static_cast<size_t>(k) * c_ld + static_cast<size_t>(g) * kRsCols) + b / 4,
                                                esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>});
#pragma unroll 1
              for (int i0 = 0; i0 < c_ng; i0 += 4) {
                const esimd::simd<float, 4> x = esimd::simd<bf16, 4>(esimd::block_load<bf16, 4>(c_rs + static_cast<size_t>(row) * c_pad + i0));
#pragma unroll
                for (int k = 0; k < 4; ++k) {  // (groups past c_ng are zeros in rs and corr)
                  const bf16 *cr = c_w + static_cast<size_t>(i0 + k) * c_ld + static_cast<size_t>(g) * kRsCols;
                  const float xk = x[k];
#pragma unroll
                  for (int ch = 0; ch < 3; ++ch) v.template select<128, 1>(ch * 128) += esimd::simd<float, 128>(esimd::simd<bf16, 128>(esimd::block_load<bf16, 128>(cr + ch * 128))) * xk;
                  v.template select<32, 1>(384) += esimd::simd<float, 32>(esimd::simd<bf16, 32>(esimd::block_load<bf16, 32>(cr + 384))) * xk;
                }
              }
            }
            if (owner != rs_card) {
              rs_store(box[owner] + at + (rs_card * 4 + sub) * kRsWords, rs_pack(v));
              v = rs_unpack(rs_take(mine + hop_words + g * kRsWords, wait_cycles, wire_error, spin_backoff));
            } else {
#pragma unroll
              for (int k = 1; k < 4; ++k) v += rs_unpack(rs_take(mine + ((rs_card ^ k) * 4 + sub) * kRsWords, wait_cycles, wire_error, spin_backoff));
              const esimd::simd<uint32_t, kRsWords> w = rs_pack(v);
#pragma unroll
              for (int k = 1; k < 4; ++k) rs_store(box[rs_card ^ k] + at + hop_words + g * kRsWords, w);
              v = rs_unpack(w);
            }
            esimd::simd<bf16, kRsCols> ob = v;
            const esimd::simd<float, kRsCols> of = ob;
            esimd::simd<float, kRsCols> s2 = of * of;
#pragma unroll
            for (int ch = 0; ch < 6; ++ch) {
              ss1_v += s2.template select<64, 1>(ch * 64);
              esimd::slm_block_store<bf16, 64>(2u * kSlmBankBytes + static_cast<uint32_t>(g * kRsCols + ch * 64) * 2u, ob.template select<64, 1>(ch * 64));
            }
            ss1_v.template select<32, 1>(0) += s2.template select<32, 1>(384);
            esimd::slm_block_store<bf16, 32>(2u * kSlmBankBytes + static_cast<uint32_t>(g * kRsCols + 384) * 2u, ob.template select<32, 1>(384));
          }
        } else if constexpr (WIRE_MODE == 4) {
          // lane exchange: hop-2 blobs already on this card (own = this card's Q(pair), peer = the other pair's)
          const uint8_t *ro = lane_own + static_cast<size_t>(row) * (static_cast<size_t>(n) + static_cast<size_t>(n / 32) * 2);
          const uint8_t *rp = lane_peer + static_cast<size_t>(row) * (static_cast<size_t>(n) + static_cast<size_t>(n / 32) * 2);
          const esimd::simd<uint32_t, kI8CodeWords> co = esimd::block_load<uint32_t, kI8CodeWords>(reinterpret_cast<const uint32_t *>(ro + c0));
          const esimd::simd<uint32_t, kI8SubGroups / 2> so = esimd::block_load<uint32_t, kI8SubGroups / 2>(reinterpret_cast<const uint32_t *>(ro + n + g * 16));
          const esimd::simd<uint32_t, kI8CodeWords> cq = esimd::block_load<uint32_t, kI8CodeWords>(reinterpret_cast<const uint32_t *>(rp + c0));
          const esimd::simd<uint32_t, kI8SubGroups / 2> sq = esimd::block_load<uint32_t, kI8SubGroups / 2>(reinterpret_cast<const uint32_t *>(rp + n + g * 16));
          esimd::simd<float, kGroupCols> sum_f = i8_deq_256(co, so) + i8_deq_256(cq, sq);
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<bf16, kChunk> ob = esimd::simd<float, kChunk>(sum_f.template select<kChunk, 1>(ch * kChunk));
            o_bf16.template select<kChunk, 1>(ch * kChunk) = ob;
            const esimd::simd<float, kChunk> of = ob;
            ss1_v += of * of;
          }
        } else if constexpr (WIRE_MODE == 5) {
          // reduce-scatter exchange: the sum as four quarter blobs, this card's own (parity = card) in lane_own, the others in lane_peer
          const int qc = n / 4;
          const size_t rb = muse_lane_stride(n) / 4;
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int col = c0 + hf * 128, j = col / qc, off = col % qc;
            const uint8_t *b = (j == parity ? lane_own : lane_peer) + (static_cast<size_t>(j) * rows + row) * rb;
            const esimd::simd<float, 128> f = rs_deq<128>(b + off, b + qc + off / 16);
            const esimd::simd<bf16, 128> ob = f;
            o_bf16.template select<128, 1>(hf * 128) = ob;
            const esimd::simd<float, 128> of = ob;
            esimd::simd<float, 128> sqv = of * of;
            ss1_v += sqv.template select<kChunk, 1>(0) + sqv.template select<kChunk, 1>(kChunk);
          }
        } else if constexpr (WIRE_MODE == 3 && QUAD) {
          // TP4 two-hop symmetric int8-g32 wire: 64 code words + 4 packed bf16 scale words = 68 words (272 B) per hop.
          // Hop 1 computes pair_f = Q(p_c) + Q(p_{c^1}); Hop 2 computes sum_f = Q(pair_01) + Q(pair_23).
          // Because fp32 addition commutes and both cards in each pair compute identical pair_f, sum_f is bit-identical across all 4 cards.
          const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max) + static_cast<size_t>(c0);
          esimd::simd<float, kGroupCols> mine_f;
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            mine_f.template select<kChunk, 1>(ch * kChunk) = esimd::block_load<float, kChunk>(part + base + ch * kChunk);
          }
          uint32_t *const h1_own = qp.own_hop1 ? qp.own_hop1 : qp.own;
          const uint32_t h1_backoff = qp.own_hop1 ? 0u : spin_backoff;
          const esimd::simd<float, kGroupCols> pair_f =
              i8_exchange_256(mine_f, qp.partner + at, h1_own + at, wait_cycles, wire_error, h1_backoff);
          esimd::simd<float, kGroupCols> sum_f =
              i8_exchange_256(pair_f, qp.other + at + hop_words, qp.own + at + hop_words, wait_cycles, wire_error, spin_backoff);
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<bf16, kChunk> ob = esimd::simd<float, kChunk>(sum_f.template select<kChunk, 1>(ch * kChunk));
            o_bf16.template select<kChunk, 1>(ch * kChunk) = ob;
            const esimd::simd<float, kChunk> of = ob;
            ss1_v += of * of;
          }
        } else if constexpr (WIRE_MODE == 2 && QUAD) {
          // TP4 BF16 quad wire: matches wire.cpp quad_sum_bf16<128> bit-for-bit across both 128-column halves.
          const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max) + static_cast<size_t>(c0);
          const esimd::simd<float, 128> m0 = esimd::block_load<float, 128>(part + base);
          const esimd::simd<float, 128> m1 = esimd::block_load<float, 128>(part + base + 128);
          const esimd::simd<float, 128> s0 = mail::quad_sum_bf16<128>(m0, qp, at, hop_words, kPairMailEmpty, wait_cycles, wire_error, spin_backoff);
          const esimd::simd<float, 128> s1 = mail::quad_sum_bf16<128>(m1, qp, at + 128, hop_words, kPairMailEmpty, wait_cycles, wire_error, spin_backoff);
          o_bf16.template select<128, 1>(0) = esimd::simd<bf16, 128>(s0);
          o_bf16.template select<128, 1>(128) = esimd::simd<bf16, 128>(s1);
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> of = esimd::simd<bf16, kChunk>(o_bf16.template select<kChunk, 1>(ch * kChunk));
            ss1_v += of * of;
          }
        } else if constexpr (WIRE_MODE == 1 && QUAD) {
          // TP4 FP32 quad wire: matches wire.cpp quad_sum<128> bit-for-bit across both 128-column halves.
          const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max) + static_cast<size_t>(c0);
          const esimd::simd<float, 128> m0 = esimd::block_load<float, 128>(part + base);
          const esimd::simd<float, 128> m1 = esimd::block_load<float, 128>(part + base + 128);
          const esimd::simd<float, 128> s0 = mail::quad_sum<128>(m0, qp, at, hop_words, kPairMailEmpty, wait_cycles, wire_error, spin_backoff);
          const esimd::simd<float, 128> s1 = mail::quad_sum<128>(m1, qp, at + 128, hop_words, kPairMailEmpty, wait_cycles, wire_error, spin_backoff);
          o_bf16.template select<128, 1>(0) = esimd::simd<bf16, 128>(s0);
          o_bf16.template select<128, 1>(128) = esimd::simd<bf16, 128>(s1);
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> of = esimd::simd<bf16, kChunk>(o_bf16.template select<kChunk, 1>(ch * kChunk));
            ss1_v += of * of;
          }
        } else if constexpr (WIRE_MODE == 3) {
          // Per-32-group symmetric int8 wire: 64 code words (256 B) + 4 packed bf16 scale words (16 B) = 272 B (-46.9% vs bf16).
          // Codes are biased by +127 (0..254, never 0xFF); c * bf16(scale) is exact in fp32 so both cards compute identical bits.
          const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max) + static_cast<size_t>(c0);
          esimd::simd<float, kGroupCols> mine_f;
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            mine_f.template select<kChunk, 1>(ch * kChunk) = esimd::block_load<float, kChunk>(part + base + ch * kChunk);
          }
          esimd::simd<float, kGroupCols> sum_f =
              i8_exchange_256(mine_f, wire_peer + at, wire_inbox + at, wait_cycles, wire_error, spin_backoff);
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<bf16, kChunk> ob = esimd::simd<float, kChunk>(sum_f.template select<kChunk, 1>(ch * kChunk));
            o_bf16.template select<kChunk, 1>(ch * kChunk) = ob;
            const esimd::simd<float, kChunk> of = ob;
            ss1_v += of * of;
          }
        } else if constexpr (WIRE_MODE == 2) {
          // BF16 wire: single 128-word LSC block send + take (512 B).
          const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max) + static_cast<size_t>(c0);
          uint32_t *const peer_slot = wire_peer + at;
          uint32_t *const slot = wire_inbox + at;
          esimd::simd<bf16, kGroupCols> mine_b;
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> pf = esimd::block_load<float, kChunk>(part + base + ch * kChunk);
            mine_b.template select<kChunk, 1>(ch * kChunk) = esimd::simd<bf16, kChunk>(pf);
          }
          mail::mail_send<128>(peer_slot, mail::pack_bf16<kGroupCols>(mine_b), kPairMailEmpty, mail::kNanPairWord);
          const esimd::simd<uint32_t, 128> got =
              mail::mail_take<128>(slot, kPairMailEmpty, wait_cycles, wire_error, mail::kNanPairWord, spin_backoff);
          esimd::simd<bf16, kGroupCols> peer_b = mail::unpack_bf16<kGroupCols>(got);
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> mf = esimd::simd<bf16, kChunk>(mine_b.template select<kChunk, 1>(ch * kChunk));
            const esimd::simd<float, kChunk> pf = esimd::simd<bf16, kChunk>(peer_b.template select<kChunk, 1>(ch * kChunk));
            const esimd::simd<bf16, kChunk> ob = mf + pf;
            o_bf16.template select<kChunk, 1>(ch * kChunk) = ob;
            const esimd::simd<float, kChunk> of = ob;
            ss1_v += of * of;
          }
        } else if constexpr (WIRE_MODE == 1) {
          // FP32 wire: two 128-word LSC block sends + two 128-word takes (1024 B).
          const size_t at = (at0 + static_cast<size_t>(row)) * static_cast<size_t>(wire_n_max) + static_cast<size_t>(c0);
          uint32_t *const peer_slot = wire_peer + at;
          uint32_t *const slot = wire_inbox + at;
          esimd::simd<float, 128> m0 = esimd::block_load<float, 128>(part + base);
          esimd::simd<float, 128> m1 = esimd::block_load<float, 128>(part + base + 128);
          mail::mail_send<128>(peer_slot, m0.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
          mail::mail_send<128>(peer_slot + 128, m1.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
          esimd::simd<uint32_t, 128> g0 =
              mail::mail_take<128>(slot, kPairMailEmpty, wait_cycles, wire_error, mail::kNanWord, spin_backoff);
          esimd::simd<uint32_t, 128> g1 =
              mail::mail_take<128>(slot + 128, kPairMailEmpty, wait_cycles, wire_error, mail::kNanWord, spin_backoff);
          const esimd::simd<bf16, 128> b0 = m0 + g0.template bit_cast_view<float>().read();
          const esimd::simd<bf16, 128> b1 = m1 + g1.template bit_cast_view<float>().read();
          o_bf16.template select<128, 1>(0) = b0;
          o_bf16.template select<128, 1>(128) = b1;
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> of = esimd::simd<bf16, kChunk>(o_bf16.template select<kChunk, 1>(ch * kChunk));
            ss1_v += of * of;
          }
        } else {
          // TP1 (no wire): round fp32 partial -> bf16 (matches post_norm_add_rmsnorm bf16_round).
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> pf = esimd::block_load<float, kChunk>(part + base + ch * kChunk);
            const esimd::simd<bf16, kChunk> ob = pf;
            o_bf16.template select<kChunk, 1>(ch * kChunk) = ob;
            const esimd::simd<float, kChunk> of = ob;
            ss1_v += of * of;
          }
        }

        esimd::slm_block_store<float, 1>(static_cast<uint32_t>(g) * sizeof(float),
                                         esimd::simd<float, 1>(esimd::reduce<float>(ss1_v, std::plus<>{})));

        // Hide post_gain + res load latency behind barrier #1.
        esimd::simd<bf16, kGroupCols> post_g;
        esimd::simd<bf16, kGroupCols> res_b;
#pragma unroll
        for (int ch = 0; ch < kChunksPerGroup; ++ch) {
          post_g.template select<kChunk, 1>(ch * kChunk) = esimd::block_load<bf16, kChunk>(post_gain + c0 + ch * kChunk);
          res_b.template select<kChunk, 1>(ch * kChunk) = esimd::block_load<bf16, kChunk>(res + base + ch * kChunk);
        }

        esimd::barrier();
        if constexpr (WIRE_MODE == 6)
          o_bf16 = esimd::slm_block_load<bf16, kGroupCols>(2u * kSlmBankBytes + static_cast<uint32_t>(c0) * 2u);

        const float total_ss1 = slm_sum_groups(0u, ng);
        const float inv1 =
            esimd::div_ieee(esimd::simd<float, 1>(1.0f), esimd::sqrt_ieee(esimd::simd<float, 1>(total_ss1 / static_cast<float>(n) + post_eps)))[0];

        // Stage 2: Centered post-RMSNorm + residual add (in-place bf16 into res), plus partial sum of squares ss2.
        esimd::simd<float, kChunk> ss2_v(0.0f);
#pragma unroll
        for (int ch = 0; ch < kChunksPerGroup; ++ch) {
          const esimd::simd<float, kChunk> ov = esimd::simd<bf16, kChunk>(o_bf16.template select<kChunk, 1>(ch * kChunk));
          const esimd::simd<float, kChunk> g1 = esimd::simd<bf16, kChunk>(post_g.template select<kChunk, 1>(ch * kChunk));
          const esimd::simd<float, kChunk> rv = esimd::simd<bf16, kChunk>(res_b.template select<kChunk, 1>(ch * kChunk));
          const esimd::simd<bf16, kChunk> scaled_b = (ov * inv1) * (1.0f + g1);
          const esimd::simd<bf16, kChunk> rnew_b = rv + esimd::simd<float, kChunk>(scaled_b);
          esimd::block_store<bf16, kChunk>(res + base + ch * kChunk, rnew_b);
          res_b.template select<kChunk, 1>(ch * kChunk) = rnew_b;
          const esimd::simd<float, kChunk> rnew_f = rnew_b;
          ss2_v += rnew_f * rnew_f;
        }

        esimd::slm_block_store<float, 1>(kSlmBankBytes + static_cast<uint32_t>(g) * sizeof(float),
                                         esimd::simd<float, 1>(esimd::reduce<float>(ss2_v, std::plus<>{})));

        // Hide pre_gain load latency behind barrier #2.
        esimd::simd<bf16, kGroupCols> pre_g;
#pragma unroll
        for (int ch = 0; ch < kChunksPerGroup; ++ch) {
          pre_g.template select<kChunk, 1>(ch * kChunk) = esimd::block_load<bf16, kChunk>(pre_gain + c0 + ch * kChunk);
        }

        esimd::barrier();

        const float total_ss2 = slm_sum_groups(kSlmBankBytes, ng);
        const float inv2 =
            esimd::div_ieee(esimd::simd<float, 1>(1.0f), esimd::sqrt_ieee(esimd::simd<float, 1>(total_ss2 / static_cast<float>(n) + pre_eps)))[0];

        // Stage 3 (+ optional Stage 4): Next-sublayer RMSNorm + fused QAT g256 prequant (zero extra barrier!).
        esimd::simd<bf16, kGroupCols> x_buf;
        esimd::simd<float, kChunk> amax_v(0.0f);
        esimd::simd<float, kChunk> rsum_v(0.0f);

#pragma unroll
        for (int ch = 0; ch < kChunksPerGroup; ++ch) {
          const esimd::simd<float, kChunk> rv = esimd::simd<bf16, kChunk>(res_b.template select<kChunk, 1>(ch * kChunk));
          esimd::simd<float, kChunk> g2 = esimd::simd<bf16, kChunk>(pre_g.template select<kChunk, 1>(ch * kChunk));
          if (pre_centered) g2 = 1.0f + g2;
          const esimd::simd<bf16, kChunk> xb = (rv * inv2) * g2;
          if constexpr (WRITE_XN) {
            esimd::block_store<bf16, kChunk>(xn_out + base + ch * kChunk, xb);
          }
          if constexpr (DO_QAT) {
            x_buf.template select<kChunk, 1>(ch * kChunk) = xb;
            const esimd::simd<float, kChunk> xf = xb;
            amax_v = esimd::max<float, kChunk>(amax_v, esimd::abs(xf));
            rsum_v += xf;
          }
        }

        if constexpr (DO_QAT) {
          const float amax = esimd::hmax<float>(amax_v);
          const float rsum = esimd::reduce<float>(rsum_v, std::plus<>{});
          const float s = amax > 1e-30f ? (amax / 127.0f) : 0.0f;
          const float inv_q = amax > 1e-30f ? (127.0f / amax) : 0.0f;
          if (gather) {
            esimd::slm_block_store<float, 1>(static_cast<uint32_t>(g) * 4u, esimd::simd<float, 1>(s));  // bank 0: last read before barrier #2
            esimd::slm_block_store<float, 1>(kSumBank + static_cast<uint32_t>(g) * 4u, esimd::simd<float, 1>(rsum));
          } else {
          qat_sa[static_cast<size_t>(row) * static_cast<size_t>(ng) + static_cast<size_t>(g)] = s;
          const size_t rs_row = static_cast<size_t>(row) * static_cast<size_t>(ng_pad);
          qat_rs[rs_row + static_cast<size_t>(g)] = static_cast<bf16>(rsum);
          if (g == 0) {
            for (int gp = ng; gp < ng_pad; ++gp) qat_rs[rs_row + static_cast<size_t>(gp)] = static_cast<bf16>(0.0f);
          }
          }
#pragma unroll
          for (int ch = 0; ch < kChunksPerGroup; ++ch) {
            const esimd::simd<float, kChunk> xf = esimd::simd<bf16, kChunk>(x_buf.template select<kChunk, 1>(ch * kChunk));
            esimd::simd<float, kChunk> qv = esimd::rnde<float, kChunk>(xf * inv_q);
            qv = esimd::min<float, kChunk>(esimd::max<float, kChunk>(qv, esimd::simd<float, kChunk>(-127.0f)),
                                           esimd::simd<float, kChunk>(127.0f));
            esimd::simd<int8_t, kChunk> qb = esimd::convert<int8_t>(esimd::convert<int32_t>(qv));
            esimd::block_store<uint32_t, kChunk / 4>(reinterpret_cast<uint32_t *>(qat_aq + base + ch * kChunk),
                                                     qb.template bit_cast_view<uint32_t>().read());
          }
          if (gather) {
            esimd::barrier();
            if (g == 0) {
              esimd::simd<float, 32> sv = esimd::slm_block_load<float, 32>(0), rv = esimd::slm_block_load<float, 32>(kSumBank);
              rv.merge(0.0f, esimd::simd<int32_t, 32>(0, 1) >= ng);
              esimd::simd<bf16, 32> rb = rv;
              esimd::block_store<uint32_t, 16>(reinterpret_cast<uint32_t *>(qat_rs + static_cast<size_t>(row) * 32), rb.template bit_cast_view<uint32_t>().read());
              float *so = qat_sa + static_cast<size_t>(row) * static_cast<size_t>(ng);
              esimd::block_store<float, 16>(so, sv.template select<16, 1>(0));
              // the last 16 of the ng >= 16 floats, overlapping the first block with the same values
              esimd::simd<uint32_t, 16> at = (esimd::simd<uint32_t, 16>(0, 1) + static_cast<uint32_t>(ng - 16)) * 4u;
              esimd::block_store<float, 16>(so + ng - 16, esimd::slm_gather<float, 16>(at));
            }
          }
        }
      });
}

template <int WIRE_MODE, bool QUAD = false>
sycl::event dispatch_out(
    sycl::queue &q,
    const float *part,
    const PairRowsWire *wire,
    int parity,
    bf16 *res,
    const bf16 *post_gain,
    const bf16 *pre_gain,
    int n,
    float post_eps,
    float pre_eps,
    int rows,
    bool pre_centered,
    bf16 *xn_out,
    int8_t *qat_aq,
    float *qat_sa,
    bf16 *qat_rs,
    int ng_pad,
    const uint8_t *lane_own = nullptr,
    const uint8_t *lane_peer = nullptr,
    const QatCorrIn &corr = {},
    const L2AheadSet *ahead = nullptr) {
  const bool do_qat = (qat_aq != nullptr);
  const bool write_xn = (xn_out != nullptr);
  if (do_qat && !write_xn)
    return launch_fused<WIRE_MODE, true, false, QUAD>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                                      xn_out, qat_aq, qat_sa, qat_rs, ng_pad, lane_own, lane_peer, corr, ahead);
  if (do_qat && write_xn)
    return launch_fused<WIRE_MODE, true, true, QUAD>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                                     xn_out, qat_aq, qat_sa, qat_rs, ng_pad, lane_own, lane_peer, corr, ahead);
  return launch_fused<WIRE_MODE, false, true, QUAD>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                                    xn_out, qat_aq, qat_sa, qat_rs, ng_pad, lane_own, lane_peer, corr, ahead);
}

}  // namespace

sycl::event muse_pair_post_norm_rmsnorm_qat(
    sycl::queue &q,
    const float *part,
    const PairRowsWire *wire,
    int parity,
    bf16 *res,
    const bf16 *post_gain,
    const bf16 *pre_gain,
    int n,
    float post_eps,
    float pre_eps,
    int rows,
    bool pre_centered,
    bf16 *xn_out,
    int8_t *qat_aq,
    float *qat_sa,
    bf16 *qat_rs,
    int ng_pad,
    const QatCorrIn &corr,
    const L2AheadSet *ahead) {
  if (rows < 1 || n < kGroupCols || (n % kGroupCols) != 0 || (n / kGroupCols) > kMaxGroups)
    throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: invalid rows=" + std::to_string(rows) + " n=" + std::to_string(n));
  if (!part || !res || !post_gain || !pre_gain)
    throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: null required buffer");
  if (!xn_out && !qat_aq)
    throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: need at least one of xn_out or qat_aq");
  if (qat_aq && (!qat_sa || !qat_rs || ng_pad < n / kGroupCols || (reinterpret_cast<uintptr_t>(qat_aq) & 3u) != 0))
    throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: invalid qat scratch, alignment, or ng_pad");
  if (wire) {
    if (wire->split)
      throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: non-split PairRowsWire only");
    if (wire->quad.on()) {
      if (!wire->quad.complete() || !wire->error || rows > wire->rows_max || n > wire->n_max)
        throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: incomplete WireQuad or shape mismatch");
      // one hop to each block's owner card and one back, where the pair hops send every column twice
      if (wire->i8 && wire->rs && n == kRsBlocks * kRsCols && !wire->quad.hop1_inbox[static_cast<size_t>(wire->quad.card)])
        return dispatch_out<6, true>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                     xn_out, qat_aq, qat_sa, qat_rs, ng_pad, nullptr, nullptr, corr, ahead);
      if (corr.rs) throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: a fused correction needs the reduce-scatter wire");
      if (wire->i8)
        return dispatch_out<3, true>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                     xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
      if (wire->bf16)
        return dispatch_out<2, true>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                     xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
      return dispatch_out<1, true>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                   xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
    }
    if (!wire->inbox || !wire->peer_inbox || !wire->error || rows > wire->rows_max || n > wire->n_max)
      throw std::invalid_argument("muse_pair_post_norm_rmsnorm_qat: wire shape/buffer mismatch");
    if (wire->i8)
      return dispatch_out<3, false>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                    xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
    if (wire->bf16)
      return dispatch_out<2, false>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                    xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
    return dispatch_out<1, false>(q, part, wire, parity, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                  xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
  }
  return dispatch_out<0, false>(q, part, nullptr, 0, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered,
                                xn_out, qat_aq, qat_sa, qat_rs, ng_pad);
}


template <class T>
static sycl::event muse_lane_quant_t(sycl::queue &q, const T *part, int rows, int n, uint8_t *blob, const sycl::event *dep) {
  if (rows < 1 || n < kGroupCols || (n % kGroupCols) != 0) throw std::invalid_argument("muse_lane_quant: shape");
  const int ng = n / kGroupCols;
  const size_t stride = muse_lane_stride(n);
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(ng);
  return q.submit([&](sycl::handler &h) {
    if (dep) h.depends_on(*dep);
    // a work-group per row: the row and the column group come without a division (64-bit ones are emulated and were most of this kernel's time)
    h.parallel_for<MuseLaneQuantK<T>>(sycl::nd_range<1>(total, static_cast<size_t>(ng)), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const size_t row = it.get_group(0);
      const int g = static_cast<int>(it.get_local_id(0));
      esimd::simd<float, kGroupCols> v;
#pragma unroll
      for (int ch = 0; ch < kChunksPerGroup; ++ch)
        v.template select<kChunk, 1>(ch * kChunk) = esimd::simd<float, kChunk>(esimd::block_load<T, kChunk>(part + row * static_cast<size_t>(n) + static_cast<size_t>(g) * kGroupCols + static_cast<size_t>(ch) * kChunk));
      esimd::simd<uint32_t, kI8CodeWords> codes;
      esimd::simd<uint32_t, kI8SubGroups / 2> sw;
      i8_quant_256(v, codes, sw);
      uint8_t *rb = blob + row * stride;
      esimd::block_store<uint32_t, kI8CodeWords>(reinterpret_cast<uint32_t *>(rb + static_cast<size_t>(g) * kGroupCols), codes);
      esimd::block_store<uint32_t, kI8SubGroups / 2>(reinterpret_cast<uint32_t *>(rb + static_cast<size_t>(n) + static_cast<size_t>(g) * 16), sw);
    });
  });
}
sycl::event muse_lane_quant(sycl::queue &q, const float *part, int rows, int n, uint8_t *blob, const sycl::event *dep) { return muse_lane_quant_t(q, part, rows, n, blob, dep); }
sycl::event muse_lane_quant(sycl::queue &q, const bf16 *part, int rows, int n, uint8_t *blob, const sycl::event *dep) { return muse_lane_quant_t(q, part, rows, n, blob, dep); }

sycl::event muse_lane_pair_requant(sycl::queue &q, int rows, int n, const uint8_t *own, const uint8_t *peer, uint8_t *out, const sycl::event *dep) {
  if (rows < 1 || n < kGroupCols || (n % kGroupCols) != 0) throw std::invalid_argument("muse_lane_pair_requant: shape");
  const int ng = n / kGroupCols;
  const size_t stride = muse_lane_stride(n);
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(ng);
  return q.submit([&](sycl::handler &h) {
    if (dep) h.depends_on(*dep);
    h.parallel_for<MuseLaneRequantK>(sycl::nd_range<1>(total, static_cast<size_t>(ng)), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const size_t row = it.get_group(0);
      const int g = static_cast<int>(it.get_local_id(0));
      const uint8_t *ro = own + row * stride;
      const uint8_t *rp = peer + row * stride;
      const size_t cb = static_cast<size_t>(g) * kGroupCols, sb = static_cast<size_t>(n) + static_cast<size_t>(g) * 16;
      const esimd::simd<uint32_t, kI8CodeWords> co = esimd::block_load<uint32_t, kI8CodeWords>(reinterpret_cast<const uint32_t *>(ro + cb));
      const esimd::simd<uint32_t, kI8SubGroups / 2> so = esimd::block_load<uint32_t, kI8SubGroups / 2>(reinterpret_cast<const uint32_t *>(ro + sb));
      const esimd::simd<uint32_t, kI8CodeWords> cq = esimd::block_load<uint32_t, kI8CodeWords>(reinterpret_cast<const uint32_t *>(rp + cb));
      const esimd::simd<uint32_t, kI8SubGroups / 2> sq = esimd::block_load<uint32_t, kI8SubGroups / 2>(reinterpret_cast<const uint32_t *>(rp + sb));
      const esimd::simd<float, kGroupCols> pair_f = i8_deq_256(co, so) + i8_deq_256(cq, sq);
      esimd::simd<uint32_t, kI8CodeWords> codes;
      esimd::simd<uint32_t, kI8SubGroups / 2> sw;
      i8_quant_256(pair_f, codes, sw);
      uint8_t *ob = out + row * stride;
      esimd::block_store<uint32_t, kI8CodeWords>(reinterpret_cast<uint32_t *>(ob + cb), codes);
      esimd::block_store<uint32_t, kI8SubGroups / 2>(reinterpret_cast<uint32_t *>(ob + sb), sw);
    });
  });
}

sycl::event muse_lane_wait(sycl::queue &q, uint32_t *flag, uint32_t expect, uint32_t *error) {
  if (!flag || !error) throw std::invalid_argument("muse_lane_wait: null flag / error word");
  return q.single_task<MuseLaneWaitK>([=]() {
    if (*error != 0) return;  // an earlier wait of this card timed out: the call fails anyway, do not spin out every later wait too
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space> a(
        *flag);
    uint64_t spins = 0;
    while (a.load() != expect) {
      if (++spins > (1ull << 26)) {
        *error = 0x7fff0001u;
        return;
      }
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
  });
}

sycl::event muse_lane_post_norm_rmsnorm_qat(
    sycl::queue &q, const uint8_t *own, const uint8_t *peer, bf16 *res, const bf16 *post_gain, const bf16 *pre_gain, int n,
    float post_eps, float pre_eps, int rows, bool pre_centered, bf16 *xn_out, int8_t *qat_aq, float *qat_sa, bf16 *qat_rs,
    int ng_pad) {
  if (rows < 1 || n < kGroupCols || (n % kGroupCols) != 0 || (n / kGroupCols) > kMaxGroups || !own || !peer || !res || !post_gain || !pre_gain)
    throw std::invalid_argument("muse_lane_post_norm_rmsnorm_qat: invalid args");
  if (!xn_out && !qat_aq) throw std::invalid_argument("muse_lane_post_norm_rmsnorm_qat: need xn_out or qat_aq");
  return dispatch_out<4, false>(q, nullptr, nullptr, 0, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered, xn_out, qat_aq,
                                qat_sa, qat_rs, ng_pad, own, peer);
}

// ---- reduce-scatter / all-gather exchange ----
static void rs_check(int rows, int n, int card) {
  if (rows < 1 || n < 1 || n % 512 != 0 || card < 0 || card > 3 || n / 256 > kMaxGroups) throw std::invalid_argument("muse_rs: shape");
}

template <class T>
static sycl::event muse_rs_quant_t(sycl::queue &q, const T *part, int rows, int n, int card, uint8_t *send, const sycl::event *dep) {
  rs_check(rows, n, card);
  const int np = n / 4 / 128;
  const size_t rb = muse_lane_stride(n) / 4;
  return q.submit([&](sycl::handler &h) {
    if (dep) h.depends_on(*dep);
    h.parallel_for<MuseRsQuantK<T>>(sycl::range<1>(static_cast<size_t>(rows) * 3), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
      const int row = static_cast<int>(id[0] / 3), k = static_cast<int>(id[0] % 3), j = k + (k >= card);
      const T *src = part + static_cast<size_t>(row) * n + static_cast<size_t>(j) * np * 128;
      uint8_t *b = send + (static_cast<size_t>(j) * rows + row) * rb;
      for (int p = 0; p < np; ++p) {
        esimd::simd<float, 128> v = esimd::simd<float, 128>(esimd::block_load<T, 128>(src + p * 128));
        rs_quant<128>(v, b + p * 128, b + np * 128 + p * 8);
      }
    });
  });
}
sycl::event muse_rs_quant(sycl::queue &q, const float *part, int rows, int n, int card, uint8_t *send, const sycl::event *dep) { return muse_rs_quant_t(q, part, rows, n, card, send, dep); }
sycl::event muse_rs_quant(sycl::queue &q, const bf16 *part, int rows, int n, int card, uint8_t *send, const sycl::event *dep) { return muse_rs_quant_t(q, part, rows, n, card, send, dep); }

template <class T>
static sycl::event muse_rs_sum_t(sycl::queue &q, const T *part, int rows, int n, int card, const uint8_t *recv, uint8_t *out, const sycl::event *dep) {
  rs_check(rows, n, card);
  const int np = n / 4 / 128;
  const size_t rb = muse_lane_stride(n) / 4;
  return q.submit([&](sycl::handler &h) {
    if (dep) h.depends_on(*dep);
    h.parallel_for<MuseRsSumK<T>>(sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
      const int row = static_cast<int>(id[0]);
      const T *src = part + static_cast<size_t>(row) * n + static_cast<size_t>(card) * np * 128;
      uint8_t *o = out + (static_cast<size_t>(card) * rows + row) * rb;
      for (int p = 0; p < np; ++p) {
        esimd::simd<float, 128> v = esimd::simd<float, 128>(esimd::block_load<T, 128>(src + p * 128));
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const uint8_t *b = recv + (static_cast<size_t>(k + (k >= card)) * rows + row) * rb;
          v += rs_deq<128>(b + p * 128, b + np * 128 + p * 8);
        }
        rs_quant<128>(v, o + p * 128, o + np * 128 + p * 8);
      }
    });
  });
}
sycl::event muse_rs_sum(sycl::queue &q, const float *part, int rows, int n, int card, const uint8_t *recv, uint8_t *out, const sycl::event *dep) { return muse_rs_sum_t(q, part, rows, n, card, recv, out, dep); }
sycl::event muse_rs_sum(sycl::queue &q, const bf16 *part, int rows, int n, int card, const uint8_t *recv, uint8_t *out, const sycl::event *dep) { return muse_rs_sum_t(q, part, rows, n, card, recv, out, dep); }

struct MuseRsOutK;
sycl::event muse_rs_out(sycl::queue &q, const uint8_t *own, const uint8_t *recv, int card, int rows, int n, bf16 *out) {
  rs_check(rows, n, card);
  const int np = n / 4 / 128;
  const size_t rb = muse_lane_stride(n) / 4;
  return q.parallel_for<MuseRsOutK>(sycl::range<1>(static_cast<size_t>(rows) * 4), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(id[0] / 4), j = static_cast<int>(id[0] % 4);
    const uint8_t *b = (j == card ? own : recv) + (static_cast<size_t>(j) * rows + row) * rb;
    bf16 *o = out + static_cast<size_t>(row) * n + static_cast<size_t>(j) * np * 128;
    for (int p = 0; p < np; ++p) {
      const esimd::simd<bf16, 128> v = rs_deq<128>(b + p * 128, b + np * 128 + p * 8);
      esimd::block_store<bf16, 128>(o + p * 128, v);
    }
  });
}

sycl::event muse_lane_wait3(sycl::queue &q, uint32_t *flags, int card, uint32_t expect, uint32_t *error) {
  if (!flags || !error) throw std::invalid_argument("muse_lane_wait3: null flag / error word");
  return q.single_task<MuseLaneWait3K>([=]() {
    if (*error != 0) return;
    uint64_t spins = 0;
    for (int s = 0; s < 4; ++s) {
      if (s == card) continue;
      sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space> a(flags[s * 4]);
      while (a.load() != expect) {
        if (++spins > (1ull << 26)) {
          *error = 0x7fff0001u;
          return;
        }
      }
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
  });
}

sycl::event muse_rs_post_norm_rmsnorm_qat(
    sycl::queue &q, const uint8_t *own, const uint8_t *recv, int card, bf16 *res, const bf16 *post_gain, const bf16 *pre_gain, int n,
    float post_eps, float pre_eps, int rows, bool pre_centered, bf16 *xn_out, int8_t *qat_aq, float *qat_sa, bf16 *qat_rs, int ng_pad) {
  rs_check(rows, n, card);
  if (!own || !recv || !res || !post_gain || !pre_gain || (!xn_out && !qat_aq)) throw std::invalid_argument("muse_rs_post_norm_rmsnorm_qat: invalid args");
  return dispatch_out<5, false>(q, nullptr, nullptr, card, res, post_gain, pre_gain, n, post_eps, pre_eps, rows, pre_centered, xn_out, qat_aq, qat_sa,
                                qat_rs, ng_pad, own, recv);
}

struct MusePairReduceRsK;
sycl::event muse_pair_reduce_rs(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity, bf16 *out, const L2AheadSet *ahead) {
  if (rows < 1 || rows > kPairRows || n != kRsBlocks * kRsCols || !wire.quad.on() || wire.quad.hop1_inbox[static_cast<size_t>(wire.quad.card)] || !wire.error)
    throw std::invalid_argument("muse_pair_reduce_rs: 1..kPairRows rows of 6656 columns on a direct four-card wire");
  const size_t at0 = static_cast<size_t>(parity & 1) * kPairRows * static_cast<size_t>(n), hop = 2ull * kPairRows * static_cast<size_t>(n);
  uint32_t *const b0 = wire.quad.inbox[0], *const b1 = wire.quad.inbox[1], *const b2 = wire.quad.inbox[2], *const b3 = wire.quad.inbox[3];
  const int card = wire.quad.card;
  const uint64_t wait = wire.wait_cycles;
  uint32_t *const error = wire.error;
  const uint32_t backoff = wire.spin_backoff;
  constexpr int kAheadItems = 64;
  const int blocks = rows * kRsBlocks;
  return q.parallel_for<MusePairReduceRsK>(sycl::nd_range<1>(static_cast<size_t>(blocks + (ahead ? kAheadItems : 0)), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int id = static_cast<int>(it.get_global_id(0));
    if (id >= blocks) {
      l2_ahead(ahead, id - blocks, kAheadItems);
      return;
    }
    const int row = id / kRsBlocks, g = id % kRsBlocks, owner = g >> 2, sub = g & 3;
    uint32_t *const box[4] = {b0, b1, b2, b3};
    const size_t at = at0 + static_cast<size_t>(row) * n;
    const size_t cell = static_cast<size_t>(row) * n + static_cast<size_t>(g) * kRsCols;
    esimd::simd<float, kRsCols> v;
#pragma unroll
    for (int ch = 0; ch < 6; ++ch) v.template select<64, 1>(ch * 64) = esimd::block_load<float, 64>(part + cell + ch * 64);
    v.template select<32, 1>(384) = esimd::block_load<float, 32>(part + cell + 384);
    if (owner != card) {
      rs_store(box[owner] + at + (card * 4 + sub) * kRsWords, rs_pack(v));
      v = rs_unpack(rs_take(box[card] + at + hop + g * kRsWords, wait, error, backoff));
    } else {
#pragma unroll
      for (int k = 1; k < 4; ++k) v += rs_unpack(rs_take(box[card] + at + ((card ^ k) * 4 + sub) * kRsWords, wait, error, backoff));
      const esimd::simd<uint32_t, kRsWords> w = rs_pack(v);
#pragma unroll
      for (int k = 1; k < 4; ++k) rs_store(box[card ^ k] + at + hop + g * kRsWords, w);
      v = rs_unpack(w);
    }
    esimd::simd<bf16, kRsCols> o = v;
#pragma unroll
    for (int ch = 0; ch < 6; ++ch) esimd::block_store<bf16, 64>(out + cell + ch * 64, o.template select<64, 1>(ch * 64));
    esimd::block_store<bf16, 32>(out + cell + 384, o.template select<32, 1>(384));
  });
}

}  // namespace xenithium::kernels
