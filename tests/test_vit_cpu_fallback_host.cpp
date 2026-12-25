// SPDX-License-Identifier: Apache-2.0
// Host unit test verifying AVX2+FMA vit_linear_cpu_fallback matches scalar reference.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "xenithium/kernels/encoder/vit_cpu_fallback.hpp"

namespace {

uint32_t rng_state = 0x12345678u;
float next_f32() {
  uint32_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  rng_state = x;
  return static_cast<float>(static_cast<int32_t>(x >> 8) - (1 << 23)) / static_cast<float>(1 << 24);
}

int g_checks = 0;
int g_failed = 0;

void check_case(int m, int n, int k, int lda_pad, int ldo_pad, bool use_bias, int act, bool use_res,
                bool alias_a_out, bool alias_res_out) {
  const int lda = k + lda_pad;
  const int ldo = n + ldo_pad;
  const size_t a_sz = static_cast<size_t>(m) * static_cast<size_t>(lda);
  const size_t o_sz = static_cast<size_t>(m) * static_cast<size_t>(ldo);
  const size_t buf_sz = std::max(a_sz, o_sz);

  std::vector<float> a_init(buf_sz, -99.0f);
  std::vector<float> w(static_cast<size_t>(n) * static_cast<size_t>(k));
  std::vector<float> bias(static_cast<size_t>(n));
  std::vector<float> res_init(o_sz, 77.0f);

  for (int r = 0; r < m; ++r)
    for (int j = 0; j < k; ++j) a_init[static_cast<size_t>(r) * lda + j] = next_f32();
  for (auto &v : w) v = next_f32();
  for (auto &v : bias) v = next_f32() * 0.5f;
  for (int r = 0; r < m; ++r)
    for (int c = 0; c < n; ++c) res_init[static_cast<size_t>(r) * ldo + c] = next_f32();

  std::vector<float> ref_a = a_init, ref_o(buf_sz, 12.34f), ref_r = res_init;
  std::vector<float> got_a = a_init, got_o(buf_sz, 12.34f), got_r = res_init;
  if (alias_a_out) {
    ref_o = ref_a;
    got_o = got_a;
  }
  const float *ref_a_ptr = alias_a_out ? ref_o.data() : ref_a.data();
  const float *got_a_ptr = alias_a_out ? got_o.data() : got_a.data();
  const float *ref_r_ptr = use_res ? (alias_res_out ? ref_o.data() : ref_r.data()) : nullptr;
  const float *got_r_ptr = use_res ? (alias_res_out ? got_o.data() : got_r.data()) : nullptr;
  const float *b_ptr = use_bias ? bias.data() : nullptr;

  xenithium::kernels::vit_linear_cpu_fallback_scalar(m, n, k, ref_a_ptr, lda, w.data(), b_ptr, act, ref_r_ptr,
                                                     ref_o.data(), ldo);
  xenithium::kernels::vit_linear_cpu_fallback(m, n, k, got_a_ptr, lda, w.data(), b_ptr, act, got_r_ptr,
                                              got_o.data(), ldo);

  float max_err = 0.0f;
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      const size_t idx = static_cast<size_t>(r) * ldo + c;
      const float err = std::fabs(ref_o[idx] - got_o[idx]);
      if (err > max_err) max_err = err;
    }
    // Verify stride padding columns stay untouched.
    for (int c = n; c < ldo; ++c) {
      const size_t idx = static_cast<size_t>(r) * ldo + c;
      if (ref_o[idx] != got_o[idx]) {
        max_err = 1e9f;
      }
    }
  }
  ++g_checks;
  if (!(max_err < 1e-4f)) {
    ++g_failed;
    std::fprintf(stderr, "FAIL m=%d n=%d k=%d lda_pad=%d ldo_pad=%d bias=%d act=%d res=%d aa=%d ar=%d max_err=%g\n",
                 m, n, k, lda_pad, ldo_pad, use_bias, act, use_res, alias_a_out, alias_res_out, max_err);
  }
}

}  // namespace

int main() {
  const int ms[] = {1, 3, 4, 5, 17, 64};
  const int ns[] = {1, 2, 3, 5, 7, 47, 48, 50, 99};
  const int ks[] = {1, 7, 8, 9, 15, 16, 65, 128};

  // Sweep unaligned & aligned shapes across activations / bias / residual.
  int cfg = 0;
  for (int m : ms) {
    for (int n : ns) {
      for (int k : ks) {
        const bool bias = (cfg & 1) != 0;
        const int act = cfg % 3;
        const bool res = (cfg % 4) == 0;
        const int lda_pad = (cfg % 3 == 1) ? 3 : 0;
        const int ldo_pad = (cfg % 5 == 2) ? 5 : 0;
        check_case(m, n, k, lda_pad, ldo_pad, bias, act, res, false, false);
        ++cfg;
      }
    }
  }

  // Explicitly test all 3 activations + alias cases (out == a, res == out).
  for (int act = 0; act < 3; ++act) {
    check_case(17, 50, 65, 0, 0, true, act, false, true, false);
    check_case(17, 50, 65, 3, 5, true, act, true, false, true);
    check_case(4, 3, 9, 0, 0, false, act, true, true, true);
    check_case(5, 49, 16, 2, 4, true, act, true, true, false);
    // Multi-kKB (512) K-blocked cases across non-multiple-of-4 M and non-multiple-of-24 N.
    check_case(67, 53, 513, 3, 5, true, act, true, false, false);
    check_case(67, 53, 1025, 0, 0, true, act, true, false, true);
    check_case(65, 25, 513, 0, 0, false, act, false, true, false);
  }

  std::printf("vit-cpu-fallback-host: %d checks, %d failed\n", g_checks, g_failed);
  return g_failed ? 1 : 0;
}
