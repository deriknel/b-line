// B-Line · Hy4.1 DFly2.1 / DBlaze confidence-guided adaptive verification length selector.
// Uses calibrated conf_head probabilities (p_i = sigmoid(conf_logit_i)) to dynamically trim
// speculative verify block length k in [min_k, max_k] when cumulative survival probability
// prod_{j=0..i} p_j falls below adaptive_cum_cut.
// Strictly preserves exact rejection sampling: k depends solely on drafter conf_probs
// (independent of target logits and target RNG). When adaptive_cum_cut <= 0 (default OFF),
// reproduces the exact legacy per_step_cut verify length k (keeping at least 1 token).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace xenithium::arch::hy41 {

struct AdaptiveVerifyConfig {
  double per_step_cut = 0.0;      // legacy per-position marginal probability cutoff (--drafter-cut)
  double adaptive_cum_cut = 0.0;  // cumulative survival probability cutoff (--drafter-adaptive-cut, 0 = OFF)
  int min_k = 1;                  // minimum draft tokens kept when n_drafts >= 1
  int max_k = 7;                  // maximum draft tokens kept (Hy4.1 DFly2.1 max = 7)
};

struct AdaptiveVerifyDecision {
  int k = 0;
  double terminal_cum_conf = 1.0;
  double expected_accepts = 0.0;
  bool trimmed_by_adaptive = false;
  bool trimmed_by_per_step = false;
};

inline AdaptiveVerifyDecision select_adaptive_verify_k(
    const float *conf_probs,
    size_t n_probs,
    int n_drafts,
    const AdaptiveVerifyConfig &cfg) noexcept {
  AdaptiveVerifyDecision out;
  const int n_cap = std::min(n_drafts, std::max(0, cfg.max_k));
  if (n_cap <= 0) return out;

  const int eff_min = std::clamp(cfg.min_k, 1, n_cap);
  const double per_cut = (std::isfinite(cfg.per_step_cut) && cfg.per_step_cut > 0.0) ? cfg.per_step_cut : 0.0;
  const double cum_cut = (std::isfinite(cfg.adaptive_cum_cut) && cfg.adaptive_cum_cut > 0.0) ? cfg.adaptive_cum_cut : 0.0;

  // OFF mode: reproduces exact legacy per-step cutoff decision k (keeping at least 1 token).
  if (cum_cut <= 0.0) {
    int k = 0;
    double cum_p = 1.0;
    double exp_acc = 0.0;
    for (int i = 0; i < n_cap; ++i) {
      const bool has_p = (conf_probs != nullptr && static_cast<size_t>(i) < n_probs);
      if (i > 0 && per_cut > 0.0 && has_p && static_cast<double>(conf_probs[i]) < per_cut) {
        out.trimmed_by_per_step = true;
        break;
      }
      const double p_i = (has_p && std::isfinite(conf_probs[i]))
                             ? std::clamp(static_cast<double>(conf_probs[i]), 0.0, 1.0)
                             : 1.0;
      cum_p *= p_i;
      exp_acc += cum_p;
      ++k;
    }
    out.k = std::clamp(k, 1, n_cap);
    out.terminal_cum_conf = cum_p;
    out.expected_accepts = exp_acc;
    return out;
  }

  // ON mode: cumulative survival probability prod_{j=0..i} p_j guided adaptive trimming.
  int k = 0;
  double cum_p = 1.0;
  double exp_acc = 0.0;
  for (int i = 0; i < n_cap; ++i) {
    const bool has_p = (conf_probs != nullptr && static_cast<size_t>(i) < n_probs);
    const double p_i = (has_p && std::isfinite(conf_probs[i]))
                           ? std::clamp(static_cast<double>(conf_probs[i]), 0.0, 1.0)
                           : 1.0;
    const double next_cum = cum_p * p_i;
    if (i >= eff_min) {
      if (per_cut > 0.0 && has_p && p_i < per_cut) {
        out.trimmed_by_per_step = true;
        break;
      }
      if (next_cum < cum_cut) {
        out.trimmed_by_adaptive = true;
        break;
      }
    }
    cum_p = next_cum;
    exp_acc += cum_p;
    ++k;
  }
  out.k = std::clamp(k, eff_min, n_cap);
  out.terminal_cum_conf = cum_p;
  out.expected_accepts = exp_acc;
  return out;
}

}  // namespace xenithium::arch::hy41
