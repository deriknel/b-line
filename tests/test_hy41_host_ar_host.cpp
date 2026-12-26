#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

using namespace xenithium::arch::hy41;

namespace {

static uint16_t f32_to_bf16_bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static uint32_t xorshift32(uint32_t &s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

static bool verify_strict_bit_exact(const char *tag, int tp, const std::vector<std::vector<uint16_t>> &inputs,
                                    Hy41HostAllReducePool *pool) {
  const size_t n = inputs[0].size();
  std::vector<std::vector<uint16_t>> ref_bufs = inputs;
  std::vector<std::vector<uint16_t>> got_bufs = inputs;
  std::vector<uint16_t *> ref_ptrs(static_cast<size_t>(tp));
  std::vector<uint16_t *> got_ptrs(static_cast<size_t>(tp));
  for (int r = 0; r < tp; ++r) {
    ref_ptrs[static_cast<size_t>(r)] = ref_bufs[static_cast<size_t>(r)].data();
    got_ptrs[static_cast<size_t>(r)] = got_bufs[static_cast<size_t>(r)].data();
  }
  hy41_host_allreduce_bf16_scalar_ref(ref_ptrs.data(), tp, n);
  if (pool) {
    pool->reduce_sum_bf16(got_ptrs.data(), tp, n);
  } else {
    hy41_host_allreduce_bf16_range(got_ptrs.data(), tp, 0u, n);
  }
  // Strict bit-for-bit equality on EVERY element — including finite, +-0, subnormals,
  // ties-to-even/odd, overflow-to-Inf, +-Inf, sNaN, and qNaN (zero relaxation!).
  for (size_t i = 0; i < n; ++i) {
    if (got_bufs[0][i] != ref_bufs[0][i]) {
      std::fprintf(stderr,
                   "[FAIL] %s tp=%d n=%zu idx=%zu ref=0x%04x got=0x%04x (in0=0x%04x in1=0x%04x)\n",
                   tag, tp, n, i, ref_bufs[0][i], got_bufs[0][i], inputs[0][i],
                   tp > 1 ? inputs[1][i] : 0u);
      return false;
    }
  }
  for (int r = 1; r < tp; ++r) {
    if (got_bufs[static_cast<size_t>(r)] != inputs[static_cast<size_t>(r)]) {
      std::fprintf(stderr, "[FAIL] %s tp=%d mutated non-zero rank buffer r=%d\n", tag, tp, r);
      return false;
    }
  }
  return true;
}

static bool test_special_values_cartesian() {
  const uint16_t vals[] = {
      0x0000, 0x8000,  // +0, -0
      0x0001, 0x8001,  // +-min subnormal
      0x007F, 0x807F,  // +-max subnormal
      0x0080, 0x8080,  // +-min normal
      0x3F80, 0xBF80,  // +-1.0
      0x3F81, 0x3F82,  // 1.0 + 1 ULP (odd), 1.0 + 2 ULP (even)
      0x3C00, 0x3C01,  // small tie addends
      0x3B80, 0xBB80,  // exact half-ULP tie at 1.0
      0x7F7F, 0xFF7F,  // +-max finite BF16 (overflow-to-Inf triggers)
      0x7F80, 0xFF80,  // +-Inf (+Inf + -Inf -> NaN)
      0x7FC0, 0xFFC0,  // +-canonical qNaN
      0x7FC1, 0xFFC1,  // +-payload qNaN
      0x7F81, 0xFF81,  // +-sNaN
  };
  constexpr size_t K = sizeof(vals) / sizeof(vals[0]);

  for (int tp = 2; tp <= 4; ++tp) {
    std::vector<std::vector<uint16_t>> in(static_cast<size_t>(tp));
    if (tp == 2) {
      for (size_t a = 0; a < K; ++a) {
        for (size_t b = 0; b < K; ++b) {
          in[0].push_back(vals[a]);
          in[1].push_back(vals[b]);
        }
      }
    } else if (tp == 3) {
      for (size_t a = 0; a < K; ++a) {
        for (size_t b = 0; b < K; ++b) {
          for (size_t c = 0; c < K; ++c) {
            in[0].push_back(vals[a]);
            in[1].push_back(vals[b]);
            in[2].push_back(vals[c]);
          }
        }
      }
    } else {
      uint32_t rng = 0x13572468u;
      for (size_t i = 0; i < 4096; ++i) {
        for (int r = 0; r < tp; ++r) {
          in[static_cast<size_t>(r)].push_back(vals[xorshift32(rng) % K]);
        }
      }
    }
    if (!verify_strict_bit_exact("cartesian_special", tp, in, nullptr)) return false;
  }
  return true;
}

static bool test_all_65536_bf16_patterns() {
  uint32_t rng = 0x9E3779B9u;
  for (int tp : {2, 3, 4, 5, 9, 10}) {
    std::vector<std::vector<uint16_t>> in(static_cast<size_t>(tp), std::vector<uint16_t>(65536));
    for (size_t i = 0; i < 65536; ++i) {
      in[0][i] = static_cast<uint16_t>(i);
      for (int r = 1; r < tp; ++r) {
        in[static_cast<size_t>(r)][i] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
      }
    }
    if (!verify_strict_bit_exact("all_65536_range", tp, in, nullptr)) return false;
    Hy41HostAllReducePool pool(4);
    if (!verify_strict_bit_exact("all_65536_pool4", tp, in, &pool)) return false;
  }
  return true;
}

static bool test_split_alignment_and_overflow() {
  // 1. Verify exact physical 64-byte cache-line alignment for all base misalignments 0..31.
  std::vector<uint16_t> storage(131072 + 64, 0u);
  for (size_t off : {size_t{0}, size_t{1}, size_t{2}, size_t{7}, size_t{15}, size_t{31}}) {
    const uint16_t *dst = storage.data() + off;
    for (size_t n : {size_t{0}, size_t{1}, size_t{15}, size_t{31}, size_t{32}, size_t{63}, size_t{64},
                     size_t{100}, size_t{65536}, size_t{65537}, size_t{131071}}) {
      for (int active : {1, 2, 3, 4, 7, 8, 16}) {
        std::vector<size_t> starts(static_cast<size_t>(active) + 1u, 0u);
        hy41_host_allreduce_compute_splits(dst, n, active, starts.data());
        if (starts[0] != 0u || starts[static_cast<size_t>(active)] != n) {
          std::fprintf(stderr, "[FAIL] split endpoints off=%zu n=%zu active=%d\n", off, n, active);
          return false;
        }
        for (int t = 0; t < active; ++t) {
          if (starts[static_cast<size_t>(t)] > starts[static_cast<size_t>(t + 1)]) {
            std::fprintf(stderr, "[FAIL] split non-monotone off=%zu n=%zu active=%d\n", off, n, active);
            return false;
          }
          if (t > 0 && starts[static_cast<size_t>(t)] > 0u && starts[static_cast<size_t>(t)] < n) {
            const uintptr_t boundary_addr =
                reinterpret_cast<uintptr_t>(dst + starts[static_cast<size_t>(t)]);
            if ((boundary_addr & 63u) != 0u) {
              std::fprintf(stderr,
                           "[FAIL] internal split not 64B aligned: off=%zu n=%zu active=%d t=%d addr=0x%zx\n",
                           off, n, active, t, static_cast<size_t>(boundary_addr));
              return false;
            }
          }
        }
      }
    }
  }

  // 2. Verify zero integer overflow near SIZE_MAX.
  const uint16_t *fake_base = storage.data() + 3;
  const size_t max_sz = std::numeric_limits<size_t>::max();
  for (size_t n : {max_sz, max_sz - 1u, max_sz - 31u, max_sz - 64u}) {
    for (int active : {2, 3, 8, 16, 64}) {
      std::vector<size_t> starts(static_cast<size_t>(active) + 1u, 0u);
      hy41_host_allreduce_compute_splits(fake_base, n, active, starts.data());
      if (starts[0] != 0u || starts[static_cast<size_t>(active)] != n) {
        std::fprintf(stderr, "[FAIL] SIZE_MAX split endpoints active=%d\n", active);
        return false;
      }
      for (int t = 0; t < active; ++t) {
        if (starts[static_cast<size_t>(t)] > starts[static_cast<size_t>(t + 1)]) {
          std::fprintf(stderr, "[FAIL] SIZE_MAX split overflow/non-monotone active=%d t=%d\n", active, t);
          return false;
        }
      }
    }
  }

  // 3. Verify misaligned pointers actually reduce bit-identically across 16 threads.
  Hy41HostAllReducePool pool(16);
  uint32_t rng = 0xCAFEBABEu;
  constexpr size_t n = 131073;
  for (size_t off : {size_t{0}, size_t{1}, size_t{7}, size_t{31}}) {
    std::vector<uint16_t> b0(n + 64), b1(n + 64), b2(n + 64);
    for (size_t i = 0; i < n + 64; ++i) {
      b0[i] = f32_to_bf16_bits(static_cast<float>(static_cast<int>(xorshift32(rng) % 2001) - 1000) * 0.01f);
      b1[i] = f32_to_bf16_bits(static_cast<float>(static_cast<int>(xorshift32(rng) % 2001) - 1000) * 0.01f);
      b2[i] = f32_to_bf16_bits(static_cast<float>(static_cast<int>(xorshift32(rng) % 2001) - 1000) * 0.01f);
    }
    std::vector<uint16_t> ref0 = b0;
    uint16_t *ref_ptrs[3] = {ref0.data() + off, b1.data() + off, b2.data() + off};
    uint16_t *got_ptrs[3] = {b0.data() + off, b1.data() + off, b2.data() + off};
    hy41_host_allreduce_bf16_scalar_ref(ref_ptrs, 3, n);
    pool.reduce_sum_bf16(got_ptrs, 3, n);
    if (b0 != ref0) {
      std::fprintf(stderr, "[FAIL] misaligned pool reduction off=%zu (including guard sentinels)\n", off);
      return false;
    }
  }
  return true;
}

static bool test_lengths_and_varying_active_stress() {
  const size_t lengths[] = {0, 1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 3072,
                            65535, 65536, 65537, 131071, 262145};
  uint32_t rng = 0x2468ACE1u;

  for (int nt : {1, 2, 4, 8, 16}) {
    Hy41HostAllReducePool pool(nt);
    if (pool.num_threads() != nt || pool.worker_count() != nt - 1) {
      std::fprintf(stderr, "[FAIL] pool thread/worker count mismatch nt=%d got=%d/%d\n",
                   nt, pool.num_threads(), pool.worker_count());
      return false;
    }
    for (int tp : {1, 2, 3, 4, 5, 9}) {
      for (size_t n : lengths) {
        std::vector<std::vector<uint16_t>> in(static_cast<size_t>(tp), std::vector<uint16_t>(n));
        for (int r = 0; r < tp; ++r) {
          for (size_t i = 0; i < n; ++i) {
            const float v = static_cast<float>(static_cast<int>(xorshift32(rng) % 4096) - 2048) * 0.015625f;
            in[static_cast<size_t>(r)][i] = f32_to_bf16_bits(v);
          }
        }
        if (!verify_strict_bit_exact("lengths_pool", tp, in, &pool)) return false;
      }
    }
  }

  // Aggressive 500-wave back-to-back active-transition stress test on a 16-thread pool:
  // rapidly switches active in {1, 2, 3, 4, 8, 16} with ZERO sleep and distinct per-wave
  // buffers/patterns to prove zero inactive-worker generation race or stale-descriptor UB.
  {
    Hy41HostAllReducePool pool(16);
    const size_t wave_sizes[] = {
        65536,   // active=2 (workers 2..15 inactive!)
        524288,  // active=16 (immediately wakes workers 2..15!)
        65537,   // active=2
        262144,  // active=8
        98304,   // active=3
        524289,  // active=16
        3072,    // active=1 (decode 1T fast path)
        131072,  // active=4
        524288,  // active=16
        65536,   // active=2
    };
    constexpr size_t kNumSizes = sizeof(wave_sizes) / sizeof(wave_sizes[0]);
    std::vector<uint16_t> b0(524289), b1(524289), b2(524289), ref0(524289);
    for (int w = 0; w < 500; ++w) {
      const size_t n = wave_sizes[static_cast<size_t>(w) % kNumSizes];
      const uint16_t base0 = f32_to_bf16_bits(static_cast<float>((w % 17) - 8) * 0.25f);
      const uint16_t base1 = f32_to_bf16_bits(static_cast<float>(((w * 3) % 19) - 9) * 0.125f);
      const uint16_t base2 = f32_to_bf16_bits(static_cast<float>(((w * 7) % 23) - 11) * 0.0625f);
      for (size_t i = 0; i < n; ++i) {
        b0[i] = static_cast<uint16_t>(base0 ^ static_cast<uint16_t>((i + static_cast<size_t>(w)) & 0x007Fu));
        b1[i] = static_cast<uint16_t>(base1 ^ static_cast<uint16_t>(((i * 3u) + static_cast<size_t>(w)) & 0x007Fu));
        b2[i] = static_cast<uint16_t>(base2 ^ static_cast<uint16_t>(((i * 5u) + static_cast<size_t>(w)) & 0x007Fu));
      }
      std::memcpy(ref0.data(), b0.data(), n * sizeof(uint16_t));
      uint16_t *ref_ptrs[3] = {ref0.data(), b1.data(), b2.data()};
      uint16_t *got_ptrs[3] = {b0.data(), b1.data(), b2.data()};
      hy41_host_allreduce_bf16_scalar_ref(ref_ptrs, 3, n);
      pool.reduce_sum_bf16(got_ptrs, 3, n);
      if (std::memcmp(b0.data(), ref0.data(), n * sizeof(uint16_t)) != 0) {
        std::fprintf(stderr, "[FAIL] varying-active stress wave=%d n=%zu\n", w, n);
        return false;
      }
      // Periodically let workers park into CV sleep mid-stress and wake asymmetrically.
      if (w == 100 || w == 250 || w == 400) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    }
  }
  return true;
}

static bool test_env_kill_switch_and_perf() {
  // Check XEN_HY41_HOST_AR_FAST env helper (0 -> false, 1/unset -> true).
  unsetenv("XEN_HY41_HOST_AR_FAST");
  if (!hy41_host_allreduce_fast_enabled()) {
    std::fprintf(stderr, "[FAIL] expected fast enabled when env unset\n");
    return false;
  }
  setenv("XEN_HY41_HOST_AR_FAST", "0", 1);
  if (hy41_host_allreduce_fast_enabled()) {
    std::fprintf(stderr, "[FAIL] expected fast disabled when XEN_HY41_HOST_AR_FAST=0\n");
    return false;
  }
  setenv("XEN_HY41_HOST_AR_FAST", "1", 1);
  if (!hy41_host_allreduce_fast_enabled()) {
    std::fprintf(stderr, "[FAIL] expected fast enabled when XEN_HY41_HOST_AR_FAST=1\n");
    return false;
  }
  unsetenv("XEN_HY41_HOST_AR_FAST");

  // Exact Hy4.1 prefill chunk payload: 4096 rows x 3072 hidden = 12,582,912 bf16 (24 MiB/rank), TP=3.
  constexpr size_t n = 4096u * 3072u;
  std::vector<uint16_t> b0(n), b1(n), b2(n);
  uint32_t rng = 0x55AA55AAu;
  for (size_t i = 0; i < n; ++i) {
    b0[i] = f32_to_bf16_bits(static_cast<float>(static_cast<int>(xorshift32(rng) % 2001) - 1000) * 0.005f);
    b1[i] = f32_to_bf16_bits(static_cast<float>(static_cast<int>(xorshift32(rng) % 2001) - 1000) * 0.005f);
    b2[i] = f32_to_bf16_bits(static_cast<float>(static_cast<int>(xorshift32(rng) % 2001) - 1000) * 0.005f);
  }
  std::vector<uint16_t> ref0 = b0;
  std::vector<uint16_t> fast0 = b0;

  uint16_t *ref_ptrs[3] = {ref0.data(), b1.data(), b2.data()};
  uint16_t *fast_ptrs[3] = {fast0.data(), b1.data(), b2.data()};

  auto t0 = std::chrono::steady_clock::now();
  hy41_host_allreduce_bf16_scalar_ref(ref_ptrs, 3, n);
  auto t1 = std::chrono::steady_clock::now();
  const double scalar_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  Hy41HostAllReducePool pool(16);
  // Warmup once, then sleep > spin window to exercise CV park/wake cleanly.
  std::vector<uint16_t> warm0 = b0;
  uint16_t *warm_ptrs[3] = {warm0.data(), b1.data(), b2.data()};
  pool.reduce_sum_bf16(warm_ptrs, 3, n);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  auto t2 = std::chrono::steady_clock::now();
  pool.reduce_sum_bf16(fast_ptrs, 3, n);
  auto t3 = std::chrono::steady_clock::now();
  const double fast_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

  if (fast0 != ref0 || warm0 != ref0) {
    std::fprintf(stderr, "[FAIL] 4096x3072 TP=3 parity mismatch\n");
    return false;
  }
  std::printf("[hy41-host-ar-host] PASS (avx2=%d, %dT, strict-bit-exact-NaN): 4096x3072 TP=3 scalar=%.2f ms vs fast=%.2f ms (%.1fx)\n",
              pool.using_avx2() ? 1 : 0, pool.num_threads(), scalar_ms, fast_ms,
              scalar_ms / std::max(fast_ms, 1e-6));
  return true;
}

}  // namespace

int main() {
  if (!test_special_values_cartesian()) return 1;
  if (!test_all_65536_bf16_patterns()) return 1;
  if (!test_split_alignment_and_overflow()) return 1;
  if (!test_lengths_and_varying_active_stress()) return 1;
  if (!test_env_kill_switch_and_perf()) return 1;
  return 0;
}
