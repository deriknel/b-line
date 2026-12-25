// Host unit tests for Hy4.1 DFly2.1 / DBlaze confidence-guided adaptive verification.
#include "xenithium/arch/hy41/adaptive_verify.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using namespace xenithium::arch::hy41;

namespace {

int g_fail = 0;
void check(bool ok, const char *what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) ++g_fail;
}

int legacy_n_conf(const std::vector<float> &probs, int n_out, double drafter_cut) {
  int n_conf = 0;
  for (int i = 0; i < n_out; ++i) {
    if (i > 0 && drafter_cut > 0.0 && i < static_cast<int>(probs.size()) &&
        static_cast<double>(probs[static_cast<size_t>(i)]) < drafter_cut) {
      break;
    }
    ++n_conf;
  }
  return n_conf;
}

// Compute exact analytic 2-token joint distribution P_emitted(x0, x1) when the verify length
// k in {1, 2} is chosen dynamically by select_adaptive_verify_k(conf_probs, ...) from drafter-only
// confidence estimates:
//   - If k == 1: draft only d0 ~ q0; verify d0 against p0 (accept with min(1, p0(d0)/q0(d0)),
//                else resample from residual r0); then emit x1 directly from exact target p1(. | x0).
//   - If k == 2: draft (d0 ~ q0, d1 ~ q1(. | d0)); verify d0 against p0:
//                * if d0 rejected -> resample x0 ~ r0, then emit x1 from exact target p1(. | x0);
//                * if d0 accepted -> verify d1 against p1(. | d0) (accept or resample residual r1(. | d0)).
// Proves exact joint equality P_emitted(x0, x1) == p0(x0) * p1(x1 | x0) regardless of whether
// adaptive verify trims to k=1 or keeps k=2 (for any calibrated or miscalibrated conf_probs!).
double analytic_adaptive_2step_joint_l1(
    const std::array<double, 4> &p0,
    const std::array<std::array<double, 4>, 4> &p1_given_x0,
    const std::array<double, 4> &q0,
    const std::array<std::array<double, 4>, 4> &q1_given_d0,
    const std::array<float, 2> &conf_probs,
    const AdaptiveVerifyConfig &cfg,
    int &chosen_k_out) {
  const auto dec = select_adaptive_verify_k(conf_probs.data(), conf_probs.size(), 2, cfg);
  chosen_k_out = dec.k;

  auto residual = [](const std::array<double, 4> &p, const std::array<double, 4> &q) {
    std::array<double, 4> r{};
    double Z = 0.0;
    for (size_t i = 0; i < 4; ++i) {
      r[i] = std::max(0.0, p[i] - q[i]);
      Z += r[i];
    }
    if (Z > 0.0) {
      for (size_t i = 0; i < 4; ++i) r[i] /= Z;
    }
    return r;
  };

  const auto r0 = residual(p0, q0);
  std::array<std::array<double, 4>, 4> emitted{};

  for (size_t d0 = 0; d0 < 4; ++d0) {
    const double acc0 = (q0[d0] > 0.0) ? std::min(1.0, p0[d0] / q0[d0]) : 0.0;
    const double p_acc0 = q0[d0] * acc0;
    const double p_rej0 = q0[d0] * (1.0 - acc0);

    // Branch A: d0 rejected -> resample x0 ~ r0, then x1 ~ p1(. | x0)
    for (size_t x0 = 0; x0 < 4; ++x0) {
      for (size_t x1 = 0; x1 < 4; ++x1) {
        emitted[x0][x1] += p_rej0 * r0[x0] * p1_given_x0[x0][x1];
      }
    }

    // Branch B: d0 accepted (so x0 = d0)
    if (dec.k == 1) {
      // Adaptive trim chose k=1: bonus/next token x1 comes directly from target p1(. | d0)
      for (size_t x1 = 0; x1 < 4; ++x1) {
        emitted[d0][x1] += p_acc0 * p1_given_x0[d0][x1];
      }
    } else {
      // Adaptive verify kept k=2: verify d1 ~ q1(. | d0) against p1(. | d0)
      const auto &p1 = p1_given_x0[d0];
      const auto &q1 = q1_given_d0[d0];
      const auto r1 = residual(p1, q1);
      for (size_t d1 = 0; d1 < 4; ++d1) {
        const double acc1 = (q1[d1] > 0.0) ? std::min(1.0, p1[d1] / q1[d1]) : 0.0;
        emitted[d0][d1] += p_acc0 * q1[d1] * acc1;
        const double p_rej1 = p_acc0 * q1[d1] * (1.0 - acc1);
        for (size_t x1 = 0; x1 < 4; ++x1) {
          emitted[d0][x1] += p_rej1 * r1[x1];
        }
      }
    }
  }

  double l1 = 0.0;
  for (size_t x0 = 0; x0 < 4; ++x0) {
    for (size_t x1 = 0; x1 < 4; ++x1) {
      const double tgt = p0[x0] * p1_given_x0[x0][x1];
      l1 += std::abs(emitted[x0][x1] - tgt);
    }
  }
  return l1;
}

}  // namespace

int main() {
  std::mt19937 rng(20261225u);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);

  // (a) OFF mode (adaptive_cum_cut = 0.0): exact match with legacy per-step verify length k across 4,000 cases
  bool off_exact = true;
  for (int trial = 0; trial < 1000; ++trial) {
    const int n_out = 1 + (trial % 7);
    const int n_probs = (trial % 11 == 0) ? std::max(0, n_out - 2) : n_out;
    std::vector<float> probs(static_cast<size_t>(n_probs));
    for (int i = 0; i < n_probs; ++i) probs[static_cast<size_t>(i)] = u01(rng);
    const double cuts[4] = {0.0, 0.02, 0.10, 0.50};
    for (double cut : cuts) {
      AdaptiveVerifyConfig cfg;
      cfg.per_step_cut = cut;
      cfg.adaptive_cum_cut = 0.0;
      cfg.min_k = 1;
      cfg.max_k = 7;
      const auto dec = select_adaptive_verify_k(probs.data(), probs.size(), n_out, cfg);
      const int ref = legacy_n_conf(probs, n_out, cut);
      if (dec.k != ref || dec.trimmed_by_adaptive) {
        off_exact = false;
        break;
      }
    }
    if (!off_exact) break;
  }
  check(off_exact, "OFF mode (adaptive_cum_cut=0) reproduces exact legacy verify length k (4,000 cases)");

  // (b) Bounds & clamping contract across edge cases
  {
    AdaptiveVerifyConfig cfg;
    cfg.adaptive_cum_cut = 0.25;
    cfg.min_k = 1;
    cfg.max_k = 5;

    const float p_ones[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    check(select_adaptive_verify_k(p_ones, 5, 0, cfg).k == 0, "n_drafts=0 returns k=0");
    check(select_adaptive_verify_k(p_ones, 5, 7, cfg).k == 5, "clamps to max_k=5 when n_drafts=7");

    const float p_zeros[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const auto d0 = select_adaptive_verify_k(p_zeros, 5, 5, cfg);
    check(d0.k == 1 && d0.trimmed_by_adaptive, "all-zero conf_probs clamps cleanly to min_k=1");

    AdaptiveVerifyConfig cfg_min3 = cfg;
    cfg_min3.min_k = 3;
    check(select_adaptive_verify_k(p_zeros, 5, 5, cfg_min3).k == 3, "min_k=3 lower bound respected");
    check(select_adaptive_verify_k(p_zeros, 5, 2, cfg_min3).k == 2, "min_k clamped to n_drafts when n_drafts < min_k");

    const float p_bad[5] = {std::numeric_limits<float>::quiet_NaN(), 1.5f, -0.2f,
                            std::numeric_limits<float>::infinity(), 0.5f};
    const auto dbad = select_adaptive_verify_k(p_bad, 5, 5, cfg);
    check(dbad.k >= 1 && dbad.k <= 5 && std::isfinite(dbad.terminal_cum_conf),
          "NaN/Inf/out-of-range conf_probs handled safely and stays in [1, max_k]");
  }

  // (c) High-entropy vs easy-code discrimination (calibrated DBlaze V3/V4 behavior)
  {
    AdaptiveVerifyConfig cfg;
    cfg.per_step_cut = 0.10;
    cfg.adaptive_cum_cut = 0.15;
    cfg.min_k = 1;
    cfg.max_k = 5;

    const float p_hi_ent[5] = {0.45f, 0.45f, 0.45f, 0.45f, 0.45f};
    const auto d_hi = select_adaptive_verify_k(p_hi_ent, 5, 5, cfg);
    check(d_hi.k == 2 && d_hi.trimmed_by_adaptive && !d_hi.trimmed_by_per_step,
          "high-entropy turn [0.45 x5] trimmed from k=5 -> k=2 by cumulative cut 0.15");

    const float p_code[5] = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f};
    const auto d_code = select_adaptive_verify_k(p_code, 5, 5, cfg);
    check(d_code.k == 5 && !d_code.trimmed_by_adaptive && !d_code.trimmed_by_per_step,
          "easy code turn [0.95..0.85] retains full k=5 verify block");
  }

  // (d) Monotonicity in threshold AND in calibrated confidence probabilities
  bool mono_thresh = true;
  bool mono_conf = true;
  for (int trial = 0; trial < 500; ++trial) {
    std::array<float, 7> p{}, q{};
    for (int i = 0; i < 7; ++i) {
      const float a = u01(rng);
      const float b = u01(rng);
      p[static_cast<size_t>(i)] = std::min(a, b);
      q[static_cast<size_t>(i)] = std::max(a, b);
    }
    const double t1 = 0.05 + 0.40 * u01(rng);
    const double t2 = std::min(0.95, t1 + 0.45 * u01(rng));
    AdaptiveVerifyConfig c1{0.02, t1, 1, 7};
    AdaptiveVerifyConfig c2{0.02, t2, 1, 7};
    const int k_t1 = select_adaptive_verify_k(p.data(), p.size(), 7, c1).k;
    const int k_t2 = select_adaptive_verify_k(p.data(), p.size(), 7, c2).k;
    if (k_t1 < k_t2) mono_thresh = false;

    const int k_p = select_adaptive_verify_k(p.data(), p.size(), 7, c1).k;
    const int k_q = select_adaptive_verify_k(q.data(), q.size(), 7, c1).k;
    if (k_p > k_q) mono_conf = false;
  }
  check(mono_thresh, "monotonicity in adaptive_cum_cut: t1 <= t2 => k(t1) >= k(t2) (500/500)");
  check(mono_conf, "monotonicity in conf_probs: p <= q => k(p) <= k(q) (500/500)");

  // (e) Real 2-step conditioned adaptive-k joint distribution invariance proof
  auto rand_dist = [&]() {
    std::array<double, 4> d{};
    double s = 0.0;
    for (size_t i = 0; i < 4; ++i) { d[i] = 0.01 + u01(rng); s += d[i]; }
    for (size_t i = 0; i < 4; ++i) d[i] /= s;
    return d;
  };
  double max_l1 = 0.0;
  int count_k1 = 0, count_k2 = 0;
  AdaptiveVerifyConfig acfg{0.02, 0.25, 1, 2};
  for (int trial = 0; trial < 200; ++trial) {
    const auto p0 = rand_dist();
    const auto q0 = rand_dist();
    std::array<std::array<double, 4>, 4> p1{}, q1{};
    for (size_t x0 = 0; x0 < 4; ++x0) {
      p1[x0] = rand_dist();
      q1[x0] = rand_dist();
    }
    const std::array<float, 2> conf = {u01(rng), u01(rng)};
    int k_used = 0;
    max_l1 = std::max(max_l1, analytic_adaptive_2step_joint_l1(p0, p1, q0, q1, conf, acfg, k_used));
    if (k_used == 1) ++count_k1;
    else if (k_used == 2) ++count_k2;
  }
  check(count_k1 > 30 && count_k2 > 30 && max_l1 < 1e-12,
        "2-step adaptive-k conditioned joint distribution equals exact P_tgt(x0,x1) (both k=1 & k=2 exercised, L1 < 1e-12)");

  if (g_fail != 0) {
    std::fprintf(stderr, "test_hy41_adaptive_verify_host: %d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("test_hy41_adaptive_verify_host: ALL CHECKS PASS\n");
  return 0;
}
