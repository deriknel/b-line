// Host verification for ds41 DSpark fused 3-stage KV commit, shared zero-stride RoPE table,
// scale-before-divide quantized-KV rounding guards, and trailing row padding preservation.
// Pure host C++ (no GPU / no SYCL). Built with -ffp-contract=off to match device arithmetic.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "attn_args.hpp"
#include "attn_core.hpp"
#include "dspark_kv_commit.hpp"
#include "tp4_dense.hpp"

namespace A = xenithium::ds41::attn;
namespace tp4 = xenithium::tp4;

namespace xenithium::ds41::attn {
void kv_prep_cpu(const KvPrepArgs &a);
}  // namespace xenithium::ds41::attn

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char *name) {
  if (cond) {
    ++g_pass;
    std::printf("  [PASS] %s\n", name);
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s\n", name);
  }
}

uint32_t xorshift32(uint32_t &s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

float rand_f(uint32_t &s, float lo = -1.5f, float hi = 1.5f) {
  const float u = static_cast<float>(xorshift32(s) & 0x00ffffffu) / static_cast<float>(0x01000000u);
  return lo + (hi - lo) * u;
}

// Reference bf16 matmul: out[m][N] = bf16(x[m][K] @ w[N][K]^T)
void gemm_bf16_host(const uint16_t *x, const uint16_t *w, int m, int N, int K, uint16_t *out) {
  for (int r = 0; r < m; ++r) {
    const uint16_t *xr = x + static_cast<int64_t>(r) * K;
    uint16_t *orow = out + static_cast<int64_t>(r) * N;
    for (int c = 0; c < N; ++c) {
      const uint16_t *wr = w + static_cast<int64_t>(c) * K;
      float acc = 0.f;
      for (int k = 0; k < K; ++k) acc += A::bf16f(xr[k]) * A::bf16f(wr[k]);
      orow[c] = A::f2bf(acc);
    }
  }
}

// Reference ring_seed matching ops::ring_seed in forward_ops.cpp
void ring_seed_host(const uint16_t *lin, int n, int64_t pos0, uint16_t *ring) {
  const int cnt = n < A::kWindow ? n : A::kWindow;
  const int t0 = n - cnt;
  for (int i = 0; i < cnt; ++i) {
    const int t = t0 + i;
    const int64_t slot = (pos0 + t) % A::kWindow;
    std::memcpy(ring + slot * A::kD, lin + static_cast<int64_t>(t) * A::kD, static_cast<size_t>(A::kD) * sizeof(uint16_t));
  }
}

// Reference activation fake-quant (bf16 -> fp8 block-32 -> bf16)
void fq_fp8_rows_bf16_host(const uint16_t *src, uint16_t *dst, int rows, int D) {
  std::vector<float> buf(static_cast<size_t>(D));
  for (int r = 0; r < rows; ++r) {
    for (int i = 0; i < D; ++i) buf[static_cast<size_t>(i)] = A::bf16f(src[static_cast<int64_t>(r) * D + i]);
    A::fq_fp8_block(buf.data(), D, 32);
    for (int i = 0; i < D; ++i) dst[static_cast<int64_t>(r) * D + i] = A::f2bf(buf[static_cast<size_t>(i)]);
  }
}

// End-to-end parity test: legacy 3-stage loop vs fused 3-stage commit (TP1 or TP4)
void run_fused_commit_case(int m, int64_t pos_first, int tp_ranks, bool fq_fp8, uint32_t seed) {
  constexpr int D = 64;  // multiple of 32 for fq_fp8_block; fast host matmul
  constexpr int S = A::kDsparkStages;
  const int slice = A::kD / tp_ranks;
  const float eps = 1e-6f;
  uint32_t rng = seed;

  std::vector<uint16_t> mx(static_cast<size_t>(m) * D);
  for (auto &v : mx) v = A::f2bf(rand_f(rng, -2.0f, 2.0f));

  // Per-stage weights wkv[b][kD][D] and norm_w[b][kD]
  std::vector<uint16_t> wkv[S];
  std::vector<float> norm_w[S];
  for (int b = 0; b < S; ++b) {
    wkv[b].resize(static_cast<size_t>(A::kD) * D);
    for (auto &v : wkv[b]) v = A::f2bf(rand_f(rng, -0.5f, 0.5f));
    norm_w[b].resize(A::kD);
    for (auto &v : norm_w[b]) v = rand_f(rng, 0.5f, 1.5f);
  }
  const std::vector<float> inv = A::inv_freq_f32(A::kRope, 10000.0, 0, 1.0, 32.0, 1.0);
  std::vector<int64_t> pos(static_cast<size_t>(m));
  for (int t = 0; t < m; ++t) pos[static_cast<size_t>(t)] = pos_first + t;

  // Shared activation quant
  std::vector<uint16_t> xq(static_cast<size_t>(m) * D);
  fq_fp8_rows_bf16_host(mx.data(), xq.data(), m, D);

  // ---- Legacy 3-stage reference ----
  std::vector<uint16_t> ring_ref(static_cast<size_t>(S) * A::kWindow * A::kD, 0x3C00u);
  for (int b = 0; b < S; ++b) {
    std::vector<uint16_t> kv_full(static_cast<size_t>(m) * A::kD);
    if (tp_ranks == 1) {
      gemm_bf16_host(xq.data(), wkv[b].data(), m, A::kD, D, kv_full.data());
    } else {
      std::vector<std::vector<uint16_t>> rank_out(static_cast<size_t>(tp_ranks));
      std::vector<const uint8_t *> ptrs(static_cast<size_t>(tp_ranks));
      for (int rk = 0; rk < tp_ranks; ++rk) {
        rank_out[static_cast<size_t>(rk)].resize(static_cast<size_t>(m) * slice);
        gemm_bf16_host(xq.data(), wkv[b].data() + static_cast<int64_t>(rk * slice) * D, m, slice, D,
                       rank_out[static_cast<size_t>(rk)].data());
        ptrs[static_cast<size_t>(rk)] = reinterpret_cast<const uint8_t *>(rank_out[static_cast<size_t>(rk)].data());
      }
      tp4::host_gather_rows(ptrs.data(), reinterpret_cast<uint8_t *>(kv_full.data()), tp_ranks, m, slice, A::kD, 2);
    }
    std::vector<uint16_t> kv_lin(static_cast<size_t>(m) * A::kD, 0);
    A::KvPrepArgs ka;
    ka.tokens = m;
    ka.x = kv_full.data();
    ka.norm_w = norm_w[b].data();
    ka.eps = eps;
    ka.pos = pos.data();
    ka.inv = inv.data();
    ka.fq_fp8 = fq_fp8;
    ka.lin = kv_lin.data();
    ka.lin0 = pos_first;
    A::kv_prep_cpu(ka);
    ring_seed_host(kv_lin.data(), m, pos_first, ring_ref.data() + static_cast<int64_t>(b) * A::kWindow * A::kD);
  }

  // ---- Fused 3-stage commit (single stacked WKV + single gather + shared zero-stride RoPE + fused prep3) ----
  std::vector<uint16_t> ring_fused(static_cast<size_t>(S) * A::kWindow * A::kD, 0x3C00u);
  int t0 = 0;
  const int n_active = A::dspark_active_window(m, t0);
  const uint16_t *xq_act = xq.data() + static_cast<int64_t>(t0) * D;

  std::vector<uint16_t> kv3_gathered(static_cast<size_t>(n_active) * S * A::kD);
  if (tp_ranks == 1) {
    std::vector<uint16_t> wkv3(static_cast<size_t>(S) * A::kD * D);
    for (int b = 0; b < S; ++b) {
      std::memcpy(wkv3.data() + static_cast<int64_t>(b) * A::kD * D, wkv[b].data(),
                  static_cast<size_t>(A::kD) * D * sizeof(uint16_t));
    }
    gemm_bf16_host(xq_act, wkv3.data(), n_active, S * A::kD, D, kv3_gathered.data());
  } else {
    std::vector<std::vector<uint16_t>> rank_out(static_cast<size_t>(tp_ranks));
    std::vector<const uint8_t *> ptrs(static_cast<size_t>(tp_ranks));
    for (int rk = 0; rk < tp_ranks; ++rk) {
      // Each rank stacks [3 * slice][D] = [stage 0 slice][stage 1 slice][stage 2 slice]
      std::vector<uint16_t> wkv3_rk(static_cast<size_t>(S) * slice * D);
      for (int b = 0; b < S; ++b) {
        std::memcpy(wkv3_rk.data() + static_cast<int64_t>(b) * slice * D,
                    wkv[b].data() + static_cast<int64_t>(rk * slice) * D,
                    static_cast<size_t>(slice) * D * sizeof(uint16_t));
      }
      rank_out[static_cast<size_t>(rk)].resize(static_cast<size_t>(n_active) * S * slice);
      gemm_bf16_host(xq_act, wkv3_rk.data(), n_active, S * slice, D, rank_out[static_cast<size_t>(rk)].data());
      ptrs[static_cast<size_t>(rk)] = reinterpret_cast<const uint8_t *>(rank_out[static_cast<size_t>(rk)].data());
    }
    tp4::host_gather_rows(ptrs.data(), reinterpret_cast<uint8_t *>(kv3_gathered.data()),
                          tp_ranks, n_active, S * slice, S * A::kD, 2);
  }

  // Shared zero-stride [n_active, 64] RoPE table
  std::vector<float> rope_tbl(static_cast<size_t>(n_active) * A::kRope);
  A::build_dspark_rope_table_host(pos.data(), t0, n_active, inv.data(), rope_tbl.data());

  A::DsparkKvPrep3Args da;
  da.tokens = n_active;
  da.stages = S;
  da.tp_ranks = tp_ranks;
  da.x = kv3_gathered.data();
  da.x_row_stride = static_cast<int64_t>(S) * A::kD;
  for (int b = 0; b < S; ++b) da.norm_w[b] = norm_w[b].data();
  da.eps = eps;
  da.pos = pos.data() + t0;
  da.inv = inv.data();
  da.rope = {rope_tbl.data(), 0, A::kRope};  // zero-stride shared table
  da.fq_fp8 = fq_fp8;
  da.ring_base = ring_fused.data();
  da.ring_stage_stride = static_cast<int64_t>(A::kWindow) * A::kD;
  da.ring_row_stride = A::kD;
  A::dspark_kv_prep3_host(da);

  size_t bit_diff = 0;
  float max_abs = 0.f;
  for (size_t i = 0; i < ring_ref.size(); ++i) {
    if (ring_ref[i] != ring_fused[i]) ++bit_diff;
    const float d = std::fabs(A::bf16f(ring_ref[i]) - A::bf16f(ring_fused[i]));
    if (d > max_abs) max_abs = d;
  }
  char label[160];
  std::snprintf(label, sizeof(label),
                "fused 3-stage commit parity (m=%d pos=%lld tp=%d fq_fp8=%d) bit_diff=%zu max_abs=%.3g",
                m, static_cast<long long>(pos_first), tp_ranks, fq_fp8 ? 1 : 0, bit_diff, max_abs);
  check(bit_diff == 0 && max_abs <= 1e-6f, label);
}

// Suite 2: Shared zero-stride [T, 64] vs [3, T, 64] vs inv[32] fallback + distinct per-stage routing
void test_shared_rope_modes() {
  constexpr int T = 7;
  constexpr int S = A::kDsparkStages;
  uint32_t rng = 0x515151u;
  const std::vector<float> inv = A::inv_freq_f32(A::kRope, 10000.0, 0, 1.0, 32.0, 1.0);
  const std::vector<int64_t> pos = {0, 1, 127, 128, 4095, 65537, 131072};

  std::vector<uint16_t> x(static_cast<size_t>(T) * S * A::kD);
  for (auto &v : x) v = A::f2bf(rand_f(rng, -2.0f, 2.0f));
  std::vector<float> norm_w[S];
  for (int b = 0; b < S; ++b) {
    norm_w[b].resize(A::kD);
    for (auto &v : norm_w[b]) v = rand_f(rng, 0.7f, 1.3f);
  }

  std::vector<float> rope_shared(static_cast<size_t>(T) * A::kRope);
  A::build_dspark_rope_table_host(pos.data(), 0, T, inv.data(), rope_shared.data());

  std::vector<float> rope_per_stage(static_cast<size_t>(S) * T * A::kRope);
  for (int b = 0; b < S; ++b) {
    std::memcpy(rope_per_stage.data() + static_cast<int64_t>(b) * T * A::kRope,
                rope_shared.data(), rope_shared.size() * sizeof(float));
  }

  auto make_args = [&](std::vector<uint16_t> &ring) {
    A::DsparkKvPrep3Args da;
    da.tokens = T;
    da.stages = S;
    da.tp_ranks = 1;
    da.x = x.data();
    da.x_row_stride = static_cast<int64_t>(S) * A::kD;
    for (int b = 0; b < S; ++b) da.norm_w[b] = norm_w[b].data();
    da.eps = 1e-6f;
    da.pos = pos.data();
    da.inv = inv.data();
    da.fq_fp8 = true;
    da.ring_base = ring.data();
    da.ring_stage_stride = static_cast<int64_t>(A::kWindow) * A::kD;
    da.ring_row_stride = A::kD;
    return da;
  };

  std::vector<uint16_t> r_zero(static_cast<size_t>(S) * A::kWindow * A::kD, 0);
  std::vector<uint16_t> r_dup3(static_cast<size_t>(S) * A::kWindow * A::kD, 0);
  std::vector<uint16_t> r_inv(static_cast<size_t>(S) * A::kWindow * A::kD, 0);

  auto a0 = make_args(r_zero);
  a0.rope = {rope_shared.data(), 0, A::kRope};
  A::dspark_kv_prep3_host(a0);

  auto a1 = make_args(r_dup3);
  a1.rope = {rope_per_stage.data(), static_cast<int64_t>(T) * A::kRope, A::kRope};
  A::dspark_kv_prep3_host(a1);

  auto a2 = make_args(r_inv);
  a2.rope = {nullptr, 0, A::kRope};
  A::dspark_kv_prep3_host(a2);

  check(r_zero == r_dup3, "shared zero-stride [T, 64] RoPE == per-stage [3, T, 64] bit-exact");
  check(r_zero == r_inv, "shared zero-stride [T, 64] RoPE == on-the-fly inv[32] bit-exact");

  // Also prove distinct per-stage [3, T, 64] routes stage 1 to its own slice without affecting stage 0/2
  std::vector<float> rope_distinct = rope_per_stage;
  std::vector<int64_t> shifted_pos = pos;
  for (auto &p : shifted_pos) p += 37;
  A::build_dspark_rope_table_host(shifted_pos.data(), 0, T, inv.data(),
                                  rope_distinct.data() + static_cast<int64_t>(1) * T * A::kRope);
  std::vector<uint16_t> r_dist(static_cast<size_t>(S) * A::kWindow * A::kD, 0);
  auto a3 = make_args(r_dist);
  a3.rope = {rope_distinct.data(), static_cast<int64_t>(T) * A::kRope, A::kRope};
  A::dspark_kv_prep3_host(a3);
  const size_t st_elems = static_cast<size_t>(A::kWindow) * A::kD;
  const bool s0_eq = std::memcmp(r_dist.data(), r_zero.data(), st_elems * 2) == 0;
  const bool s1_ne = std::memcmp(r_dist.data() + st_elems, r_zero.data() + st_elems, st_elems * 2) != 0;
  const bool s2_eq = std::memcmp(r_dist.data() + 2 * st_elems, r_zero.data() + 2 * st_elems, st_elems * 2) == 0;
  check(s0_eq && s1_ne && s2_eq, "per-stage [3, T, 64] routes stage_stride cleanly with zero bleed");
}

// Suite 3: Mandatory scale-before-divide rounding guard at BF16 and E4M3 tie boundaries
void test_scale_before_divide_guards() {
  // 3A. BF16-scale INT8 KV rows: construct rows where raw fp32 scale rounds noticeably in BF16
  // and elements sit right inside the gap between (k + 0.5) * sc_raw and (k + 0.5) * sc_bf16.
  constexpr int N = 64;
  constexpr int B = 32;
  constexpr int64_t kPayload = N + (N / B) * 2;
  constexpr int64_t kStride = kPayload + 32;

  int naive_drift_rows = 0;
  int guarded_drift_rows = 0;
  for (int row_id = 0; row_id < 64; ++row_id) {
    // Pick amax so sc_raw = amax / 127.0f has non-zero lower mantissa bits (rounds in BF16)
    const float base_sc = 0.01f * (1.0f + 0.07f * static_cast<float>(row_id % 19));
    // Nudge by +0.35 BF16 ULP so f2bf rounds DOWN (sc_bf16 < sc_raw), creating a clear boundary window
    uint32_t u = 0;
    std::memcpy(&u, &base_sc, 4);
    u = (u & 0xffff0000u) | 0x00006800u;  // strictly < 0.5 ULP above BF16 value -> rounds down to upper 16 bits
    float sc_raw = 0.f;
    std::memcpy(&sc_raw, &u, 4);
    const float sc_bf16 = A::bf16f(A::f2bf(sc_raw));
    const float amax = sc_raw * 127.0f;

    std::vector<float> x(N, 0.f);
    for (int blk = 0; blk < N / B; ++blk) {
      x[static_cast<size_t>(blk * B)] = amax;
      for (int j = 1; j < B; ++j) {
        const float k = static_cast<float>((j * 3 + row_id) % 110 + 5);
        // Midpoint between (k + 0.5) * sc_bf16 and (k + 0.5) * sc_raw:
        // dividing by sc_raw gives < k + 0.5 (rounds to k),
        // dividing by sc_bf16 gives > k + 0.5 (rounds to k + 1, which is closer in dequant!).
        const float lo = (k + 0.5f) * sc_bf16;
        const float hi = (k + 0.5f) * sc_raw;
        x[static_cast<size_t>(blk * B + j)] = 0.5f * (lo + hi);
      }
    }

    std::vector<uint8_t> guarded(static_cast<size_t>(kStride), 0xA5u);
    A::quant_kv_row_i8_bf16_scale_first(x.data(), N, B, guarded.data(), kStride);

    // Compare against BOTH exact stored-scale oracle AND buggy naive (divide by unrounded sc_raw)
    bool g_mismatch = false;
    bool n_mismatch = false;
    for (int blk = 0; blk < N / B; ++blk) {
      uint16_t sbits = 0;
      std::memcpy(&sbits, guarded.data() + N + blk * 2, 2);
      const float s_stored = A::bf16f(sbits);
      float row_amax = 0.f;
      for (int j = 0; j < B; ++j) row_amax = std::max(row_amax, std::fabs(x[static_cast<size_t>(blk * B + j)]));
      const float s_unrounded = std::max(row_amax / 127.0f, 1e-6f);
      for (int j = 0; j < B; ++j) {
        const float xv = x[static_cast<size_t>(blk * B + j)];
        const int8_t q_oracle = static_cast<int8_t>(std::clamp(std::nearbyint(xv / s_stored), -127.0f, 127.0f));
        const int8_t q_naive = static_cast<int8_t>(std::clamp(std::nearbyint(xv / s_unrounded), -127.0f, 127.0f));
        const int8_t q_guarded = static_cast<int8_t>(guarded[static_cast<size_t>(blk * B + j)]);
        if (q_guarded != q_oracle) g_mismatch = true;
        if (q_naive != q_oracle) n_mismatch = true;
      }
    }
    if (g_mismatch) ++guarded_drift_rows;
    if (n_mismatch) ++naive_drift_rows;
  }
  char bmsg[160];
  std::snprintf(bmsg, sizeof(bmsg), "BF16 scale-before-divide: guarded_drift=%d/64 (naive_unrounded_drift=%d/64)",
                guarded_drift_rows, naive_drift_rows);
  check(guarded_drift_rows == 0 && naive_drift_rows > 0, bmsg);

  // 3B. E4M3-scale NVFP4 KV rows: verify boundary values where q_e4m3(amax/6) != amax/6
  constexpr int M = 512;
  constexpr int64_t kFp4Payload = A::kv_row_nvfp4_e4m3_payload_bytes(M);
  constexpr int64_t kFp4Stride = kFp4Payload + 40;
  int fp4_naive_drift_blocks = 0;
  int fp4_guarded_drift_blocks = 0;

  std::vector<float> xv(M, 0.f);
  for (int blk = 0; blk < M / 16; ++blk) {
    // Choose s_raw slightly above 1.0 (e.g. 1.045) -> q_e4m3(1.045) = 1.0 (since E4M3 step at [1,2) is 0.125)
    const float s_raw = 1.045f + 0.0005f * static_cast<float>(blk % 8);
    const float s_e4m3 = A::q_e4m3(s_raw);  // 1.0f
    xv[static_cast<size_t>(blk * 16)] = s_raw * 6.0f;
    // Midpoints of E2M1 levels {0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} are {0.75, 1.25, 1.75, 2.5, 3.5, 5.0}.
    const float mids[6] = {0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    for (int j = 1; j < 16; ++j) {
      const float mid = mids[j % 6];
      xv[static_cast<size_t>(blk * 16 + j)] = 0.5f * (mid * s_e4m3 + mid * s_raw);
    }
  }
  std::vector<uint8_t> fp4_row(static_cast<size_t>(kFp4Stride), 0xA5u);
  A::quant_kv_row_nvfp4_e4m3_scale_first(xv.data(), M, fp4_row.data(), kFp4Stride);

  std::vector<float> fp4_dec(M, 0.f);
  A::dequant_kv_row_nvfp4_e4m3_scale(fp4_row.data(), M, fp4_dec.data());
  std::vector<float> fp4_fq = xv;
  A::fq_fp4_block(fp4_fq.data(), M, 16, true);

  for (int blk = 0; blk < M / 16; ++blk) {
    float amax = 0.f;
    for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(xv[static_cast<size_t>(blk * 16 + j)]));
    const float s_unrounded = std::max(amax, 6.0f / 512.0f) / 6.0f;
    const float s_stored = A::e4m3_val(fp4_row[static_cast<size_t>(M / 2 + blk)]);
    bool g_bad = false, n_bad = false;
    for (int j = 0; j < 16; ++j) {
      const int idx = blk * 16 + j;
      if (A::f2bf(fp4_dec[static_cast<size_t>(idx)]) != A::f2bf(fp4_fq[static_cast<size_t>(idx)])) g_bad = true;
      const uint8_t nib_oracle = A::e2m1_nib(A::q_e2m1(std::clamp(xv[static_cast<size_t>(idx)] / s_stored, -6.f, 6.f)));
      const uint8_t nib_naive = A::e2m1_nib(A::q_e2m1(std::clamp(xv[static_cast<size_t>(idx)] / s_unrounded, -6.f, 6.f)));
      if (nib_naive != nib_oracle) n_bad = true;
    }
    if (g_bad) ++fp4_guarded_drift_blocks;
    if (n_bad) ++fp4_naive_drift_blocks;
  }
  char fmsg[160];
  std::snprintf(fmsg, sizeof(fmsg), "E4M3 NVFP4 scale-before-divide: guarded_drift=%d/32 (naive_unrounded_drift=%d/32)",
                fp4_guarded_drift_blocks, fp4_naive_drift_blocks);
  check(fp4_guarded_drift_blocks == 0 && fp4_naive_drift_blocks > 0, fmsg);
}

// Suite 4: Trailing row padding bytes strictly untouched (0xA5 canary) on BF16 ring + INT8-BF16 + NVFP4-E4M3
void test_trailing_padding_preserved() {
  // 4A. Strided BF16 DSpark ring (ring_row_stride = kD + 32)
  constexpr int S = A::kDsparkStages;
  constexpr int T = 5;
  constexpr int64_t kPadElems = 32;
  constexpr int64_t kRowStride = A::kD + kPadElems;
  constexpr int64_t kStageStride = static_cast<int64_t>(A::kWindow) * kRowStride;
  constexpr uint16_t kCanary16 = 0xA5A5u;

  std::vector<uint16_t> ring(static_cast<size_t>(S) * static_cast<size_t>(kStageStride), kCanary16);
  std::vector<uint16_t> x(static_cast<size_t>(T) * S * A::kD, A::f2bf(0.25f));
  std::vector<float> nw(A::kD, 1.0f);
  const std::vector<float> inv = A::inv_freq_f32(A::kRope, 10000.0, 0, 1.0, 32.0, 1.0);
  const std::vector<int64_t> pos = {10, 11, 12, 13, 14};
  std::vector<float> rope(static_cast<size_t>(T) * A::kRope);
  A::build_dspark_rope_table_host(pos.data(), 0, T, inv.data(), rope.data());

  A::DsparkKvPrep3Args da;
  da.tokens = T;
  da.stages = S;
  da.tp_ranks = 1;
  da.x = x.data();
  da.x_row_stride = static_cast<int64_t>(S) * A::kD;
  for (int b = 0; b < S; ++b) da.norm_w[b] = nw.data();
  da.eps = 1e-6f;
  da.pos = pos.data();
  da.inv = inv.data();
  da.rope = {rope.data(), 0, A::kRope};
  da.fq_fp8 = true;
  da.ring_base = ring.data();
  da.ring_stage_stride = kStageStride;
  da.ring_row_stride = kRowStride;
  A::dspark_kv_prep3_host(da);

  bool pad_ok = true;
  bool inactive_ok = true;
  for (int b = 0; b < S; ++b) {
    for (int slot = 0; slot < A::kWindow; ++slot) {
      const uint16_t *row = ring.data() + static_cast<int64_t>(b) * kStageStride + static_cast<int64_t>(slot) * kRowStride;
      for (int64_t j = A::kD; j < kRowStride; ++j)
        if (row[j] != kCanary16) pad_ok = false;
      const bool active = (slot >= 10 && slot <= 14);
      if (!active) {
        for (int j = 0; j < A::kD; ++j)
          if (row[j] != kCanary16) inactive_ok = false;
      }
    }
  }
  check(pad_ok && inactive_ok, "BF16 DSpark ring preserves trailing row padding (0xA5A5) and untouched slots");

  // 4B. Quantized INT8-BF16 KV row padding canary
  constexpr int N = 512;
  constexpr int B = 32;
  const int64_t i8_payload = A::kv_row_i8_bf16_payload_bytes(N, B);
  const int64_t i8_stride = i8_payload + 48;
  std::vector<float> vals(N, 0.75f);
  std::vector<uint8_t> i8_buf(static_cast<size_t>(i8_stride), 0xA5u);
  A::quant_kv_row_i8_bf16_scale_first(vals.data(), N, B, i8_buf.data(), i8_stride);
  bool i8_pad_ok = true;
  for (int64_t j = i8_payload; j < i8_stride; ++j)
    if (i8_buf[static_cast<size_t>(j)] != 0xA5u) i8_pad_ok = false;
  check(i8_pad_ok, "INT8-BF16 KV row encoder preserves all 48 trailing padding bytes (0xA5)");

  // 4C. Quantized NVFP4-E4M3 KV row padding canary
  const int64_t fp4_payload = A::kv_row_nvfp4_e4m3_payload_bytes(N);
  const int64_t fp4_stride = fp4_payload + 64;
  std::vector<uint8_t> fp4_buf(static_cast<size_t>(fp4_stride), 0xA5u);
  A::quant_kv_row_nvfp4_e4m3_scale_first(vals.data(), N, fp4_buf.data(), fp4_stride);
  bool fp4_pad_ok = true;
  for (int64_t j = fp4_payload; j < fp4_stride; ++j)
    if (fp4_buf[static_cast<size_t>(j)] != 0xA5u) fp4_pad_ok = false;
  check(fp4_pad_ok, "NVFP4-E4M3 KV row encoder preserves all 64 trailing padding bytes (0xA5)");
}

// Suite 5: Validation / negative guard tests
void test_validation_guards() {
  auto expects_throw = [](auto fn, const char *name) {
    bool threw = false;
    try { fn(); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, name);
  };

  uint16_t dummy_u16[16] = {};
  float dummy_f32[16] = {};
  int64_t dummy_pos[4] = {0, 1, 2, 3};
  uint8_t dummy_u8[64] = {};

  A::DsparkKvPrep3Args base;
  base.tokens = 1;
  base.stages = 3;
  base.tp_ranks = 1;
  base.x = dummy_u16;
  base.norm_w[0] = base.norm_w[1] = base.norm_w[2] = dummy_f32;
  base.pos = dummy_pos;
  base.inv = dummy_f32;
  base.ring_base = dummy_u16;

  expects_throw([&] { auto a = base; a.tp_ranks = 3; A::dspark_prep3_validate(a); }, "reject tp_ranks=3 (does not divide 512)");
  expects_throw([&] { auto a = base; a.stages = 4; A::dspark_prep3_validate(a); }, "reject stages=4 (> 3)");
  expects_throw([&] { auto a = base; a.ring_row_stride = A::kD - 1; A::dspark_prep3_validate(a); }, "reject ring_row_stride < kD");
  expects_throw([&] { auto a = base; a.inv = nullptr; a.rope.cos_sin = nullptr; A::dspark_prep3_validate(a); }, "reject missing both rope and inv");
  expects_throw([&] { A::quant_kv_row_i8_bf16_scale_first(dummy_f32, 32, 32, dummy_u8, 33); }, "reject INT8-BF16 row_stride < payload");
  expects_throw([&] { A::quant_kv_row_nvfp4_e4m3_scale_first(dummy_f32, 16, dummy_u8, 8); }, "reject NVFP4-E4M3 row_stride < payload");
}

}  // namespace

int main() {
  std::printf("=== ds41-dspark-kv-host ===\n");
  // Suite 1: TP1 & TP4 end-to-end fused commit parity (including m > 128 wraparound & fq_fp8 off/on)
  run_fused_commit_case(1, 0, 1, false, 101u);
  run_fused_commit_case(6, 125, 1, true, 102u);
  run_fused_commit_case(64, 4093, 1, true, 103u);
  run_fused_commit_case(200, 1000, 1, true, 104u);
  run_fused_commit_case(1, 0, 4, false, 201u);
  run_fused_commit_case(6, 125, 4, true, 202u);
  run_fused_commit_case(64, 4093, 4, true, 203u);
  run_fused_commit_case(200, 1000, 4, true, 204u);

  // Suite 2: Shared zero-stride RoPE table modes
  test_shared_rope_modes();

  // Suite 3: Scale-before-divide rounding guards
  test_scale_before_divide_guards();

  // Suite 4: Trailing row padding preservation
  test_trailing_padding_preserved();

  // Suite 5: Validation guards
  test_validation_guards();

  std::printf("SUMMARY: %d/%d passed (%d failed)\n", g_pass, g_pass + g_fail, g_fail);
  return g_fail == 0 ? 0 : 1;
}
