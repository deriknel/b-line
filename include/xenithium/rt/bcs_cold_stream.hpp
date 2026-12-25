// B-Line · Shared Level-Zero BCS Double-Buffered Cold-Expert PCIe Streamer (PORTING-COOKBOOK §B.7 #4).
// Used by Hy4.1 (1x/2x B70 hybrid prefill) and Ling-3.3 (2x/4x B70 hybrid prefill) to stream
// pinned-host cold experts over PCIe via dedicated Battlemage BCS hardware copy engines while
// compute queues execute hot VRAM experts + previous cold groups concurrently on CCS/XMX.
// Copyright 2026 nxtlvltech. Apache-2.0 (see LICENSE, NOTICE).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(XEN_BCS_COLD_STREAM_HOST_ONLY)
#include <level_zero/ze_api.h>
#endif

namespace xenithium {
class Fabric;
}  // namespace xenithium

namespace xenithium::rt {

// 64-byte alignment helper with align64_bytes(0) == 0 (never pads empty sub-regions).
inline constexpr size_t align64_bytes(size_t n) noexcept {
  return (n == 0u) ? 0u : ((n + 63u) & ~size_t{63u});
}

// Tensor-Major (SoA-by-expert) layout inside a single device staging/work slab.
// Sub-regions hold [0..n_exp-1] contiguously per tensor: (gu_a, gu_b, dn_a, dn_b).
// For INT4: (gu_pk, gu_sc, dn_pk, dn_sc). For IQ: (gu_iq, 0, dn_iq, 0).
struct SlabLayout {
  int g_cap = 0;
  size_t gu_a_e = 0;
  size_t gu_b_e = 0;
  size_t dn_a_e = 0;
  size_t dn_b_e = 0;
  size_t gu_a_off = 0;
  size_t gu_b_off = 0;
  size_t dn_a_off = 0;
  size_t dn_b_off = 0;
  size_t total_bytes = 0;
};

// Compute the largest group capacity g in [1, max_g] fitting all 4 aligned tensor-major regions
// inside `slab_bytes`. Throws std::invalid_argument if slab_bytes cannot fit even 1 expert.
inline SlabLayout compute_slab_layout(size_t slab_bytes,
                                      size_t gu_a_e, size_t gu_b_e,
                                      size_t dn_a_e, size_t dn_b_e,
                                      int max_g = 16) {
  if (max_g < 1) {
    throw std::invalid_argument("compute_slab_layout: max_g must be >= 1");
  }
  if (gu_a_e == 0u && gu_b_e == 0u && dn_a_e == 0u && dn_b_e == 0u) {
    throw std::invalid_argument("compute_slab_layout: all tensor sizes are zero");
  }
  for (int g = max_g; g >= 1; --g) {
    const size_t ug = static_cast<size_t>(g);
    const size_t o0 = 0u;
    const size_t o1 = o0 + align64_bytes(ug * gu_a_e);
    const size_t o2 = o1 + align64_bytes(ug * gu_b_e);
    const size_t o3 = o2 + align64_bytes(ug * dn_a_e);
    const size_t tot = o3 + align64_bytes(ug * dn_b_e);
    if (tot <= slab_bytes) {
      SlabLayout out{};
      out.g_cap = g;
      out.gu_a_e = gu_a_e;
      out.gu_b_e = gu_b_e;
      out.dn_a_e = dn_a_e;
      out.dn_b_e = dn_b_e;
      out.gu_a_off = o0;
      out.gu_b_off = o1;
      out.dn_a_off = o2;
      out.dn_b_off = o3;
      out.total_bytes = tot;
      return out;
    }
  }
  throw std::invalid_argument("compute_slab_layout: slab_bytes=" + std::to_string(slab_bytes) +
                              " too small for 1 cold expert");
}

// Single host-to-device copy span submitted to the hardware BCS copy engine.
struct BcsCopySpan {
  void *dst_dev = nullptr;
  const void *src_host = nullptr;
  size_t bytes = 0;
};

// Host base pointers for a layer's cold-expert arrays (indexed [0..cold_e-1]).
struct ColdExpertHostBases {
  const uint8_t *gu_a = nullptr;
  const uint8_t *gu_b = nullptr;
  const uint8_t *dn_a = nullptr;
  const uint8_t *dn_b = nullptr;
};

// Deterministic descriptor for one streamed cold-expert group.
struct ColdExpertGroup {
  int exp_begin = 0;   // offset into flat `group_ces` (ascending cold index `ce`)
  int n_exp = 0;       // number of active cold experts in this group (1..layout.g_cap)
  int n_jobs = 0;      // exact job count sum ceil(nt / job_m_cap)
  int span_begin = 0;  // offset into flat `group_spans`
  int n_spans = 0;     // number of coalesced BcsCopySpan entries for this group
};

// Pure-host deterministic planner (0 heap allocs when output vectors are pre-reserved):
// - Scans cold experts `ce = 0..cold_e-1` in ascending order, skipping `cold_cnt[ce] <= 0`.
// - Packs active cold experts into groups respecting BOTH:
//     (a) n_exp <= layout.g_cap
//     (b) n_jobs <= max_jobs_per_group (unless a single expert alone exceeds it, in which case
//         that expert is isolated into its own 1-expert group so the caller wave-chunks it
//         without merging spans across waves).
// - For each group `k`, coalesces consecutive active `ce` runs into minimal contiguous BcsCopySpans
//   writing into Tensor-Major `dst_slab_buf = (k & 1) ? dst_slab1 : dst_slab0`
//   (pass `nullptr, nullptr` in pure-host tests to inspect exact relative byte offsets).
inline void plan_cold_expert_groups(const int32_t *cold_cnt,
                                    int cold_e,
                                    const SlabLayout &layout,
                                    const ColdExpertHostBases &host,
                                    uint8_t *dst_slab0,
                                    uint8_t *dst_slab1,
                                    int job_m_cap,
                                    int max_jobs_per_group,
                                    std::vector<ColdExpertGroup> &out_groups,
                                    std::vector<int32_t> &out_ces,
                                    std::vector<BcsCopySpan> &out_spans) {
  out_groups.clear();
  out_ces.clear();
  out_spans.clear();
  if (cold_e <= 0 || !cold_cnt) return;
  if (layout.g_cap < 1 || job_m_cap < 1 || max_jobs_per_group < 1) {
    throw std::invalid_argument("plan_cold_expert_groups: invalid layout/cap parameters");
  }

  auto emit_tensor_runs = [&](uint8_t *dst_slab_base, const uint8_t *src_base, size_t per_e, size_t dst_off,
                              int exp_begin, int n_exp) {
    if (per_e == 0u || !src_base || n_exp <= 0) return;
    int i = 0;
    while (i < n_exp) {
      const int ce_start = out_ces[static_cast<size_t>(exp_begin + i)];
      int run = 1;
      while (i + run < n_exp &&
             out_ces[static_cast<size_t>(exp_begin + i + run)] == ce_start + run) {
        ++run;
      }
      BcsCopySpan sp{};
      sp.dst_dev = dst_slab_base + dst_off + static_cast<size_t>(i) * per_e;
      sp.src_host = src_base + static_cast<size_t>(ce_start) * per_e;
      sp.bytes = static_cast<size_t>(run) * per_e;
      out_spans.push_back(sp);
      i += run;
    }
  };

  auto flush_group = [&](int exp_begin, int n_exp, int n_jobs) {
    if (n_exp <= 0) return;
    const int k = static_cast<int>(out_groups.size());
    uint8_t *dst_base = ((k & 1) != 0) ? dst_slab1 : dst_slab0;
    ColdExpertGroup grp{};
    grp.exp_begin = exp_begin;
    grp.n_exp = n_exp;
    grp.n_jobs = n_jobs;
    grp.span_begin = static_cast<int>(out_spans.size());
    emit_tensor_runs(dst_base, host.gu_a, layout.gu_a_e, layout.gu_a_off, exp_begin, n_exp);
    emit_tensor_runs(dst_base, host.gu_b, layout.gu_b_e, layout.gu_b_off, exp_begin, n_exp);
    emit_tensor_runs(dst_base, host.dn_a, layout.dn_a_e, layout.dn_a_off, exp_begin, n_exp);
    emit_tensor_runs(dst_base, host.dn_b, layout.dn_b_e, layout.dn_b_off, exp_begin, n_exp);
    grp.n_spans = static_cast<int>(out_spans.size()) - grp.span_begin;
    out_groups.push_back(grp);
  };

  int cur_begin = 0;
  int cur_n = 0;
  int cur_jobs = 0;
  for (int ce = 0; ce < cold_e; ++ce) {
    const int nt = cold_cnt[ce];
    if (nt <= 0) continue;
    const int est_jobs = (nt + job_m_cap - 1) / job_m_cap;
    if (cur_n > 0 && (cur_n >= layout.g_cap || cur_jobs + est_jobs > max_jobs_per_group)) {
      flush_group(cur_begin, cur_n, cur_jobs);
      cur_begin = static_cast<int>(out_ces.size());
      cur_n = 0;
      cur_jobs = 0;
    }
    out_ces.push_back(ce);
    ++cur_n;
    cur_jobs += est_jobs;
    // Isolate an oversized single-expert group immediately so spans never merge across waves.
    if (cur_jobs >= max_jobs_per_group) {
      flush_group(cur_begin, cur_n, cur_jobs);
      cur_begin = static_cast<int>(out_ces.size());
      cur_n = 0;
      cur_jobs = 0;
    }
  }
  if (cur_n > 0) {
    flush_group(cur_begin, cur_n, cur_jobs);
  }
}

// C03 iGPU guard + C04 VRAM budget helper (shared by Hy4.1 and Ling-3.3).
struct BcsStreamBudget {
  bool enabled = false;
  size_t slab_bytes = 0;
  size_t total_vram_bytes = 0;  // 0 when disabled or cold_experts == 0
};

inline BcsStreamBudget compute_bcs_stream_budget(bool opt_enabled,
                                                 bool is_integrated_gpu,
                                                 int cold_experts,
                                                 size_t slab_mb,
                                                 size_t min_slab_mb,
                                                 size_t max_slab_mb,
                                                 bool need_third_work_slab,
                                                 size_t job_meta_bytes = 512u * 1024u) noexcept {
  BcsStreamBudget out{};
  if (!opt_enabled || is_integrated_gpu || cold_experts <= 0) {
    return out;  // C03 iGPU auto-off + cold_ram == 0 zero-byte guarantee
  }
  const size_t clamped_mb = std::clamp(slab_mb, min_slab_mb, max_slab_mb);
  out.enabled = true;
  out.slab_bytes = clamped_mb * 1024u * 1024u;
  const size_t n_slabs = need_third_work_slab ? 3u : 2u;
  out.total_vram_bytes = n_slabs * out.slab_bytes + job_meta_bytes;
  return out;
}

#if !defined(XEN_BCS_COLD_STREAM_HOST_ONLY)

// Per-card asynchronous Level-Zero BCS ping-pong streamer.
// Enforces Invariant I1: at most one BCS group is ever in flight on `list_`; submit_group()
// drains both slots before resetting ev_[buf] and appending zeCommandListAppendBarrier,
// guaranteeing zero WAW hazard across iterations or layers while CCS computes concurrently.
class BcsColdExpertStreamer {
 public:
  BcsColdExpertStreamer() = default;
  BcsColdExpertStreamer(const BcsColdExpertStreamer &) = delete;
  BcsColdExpertStreamer &operator=(const BcsColdExpertStreamer &) = delete;
  BcsColdExpertStreamer(BcsColdExpertStreamer &&other) noexcept;
  BcsColdExpertStreamer &operator=(BcsColdExpertStreamer &&other) noexcept;
  ~BcsColdExpertStreamer();

  // Returns false cleanly (leaving active()==false, 0 VRAM held) on integrated GPUs or any init error.
  bool init(Fabric &fab, size_t rank, size_t slab_bytes, bool need_third_work_slab);

  // Deterministic teardown order: drain_all + zeCommandListHostSynchronize -> destroy events ->
  // destroy event pool -> destroy immediate command list -> release USM slabs (while ze_context alive).
  void shutdown(Fabric &fab);

  bool active() const noexcept { return list_ != nullptr; }
  size_t slab_bytes() const noexcept { return slab_bytes_; }
  uint8_t *stage_slab(int buf) const noexcept { return stage_[buf & 1]; }
  uint8_t *work_slab() const noexcept { return work_; }

  // Enforces Invariant I1 (drains in_flight_[0..1]), resets ev_[buf], appends spans[0..n_spans-1]
  // with zero heap allocations, and appends zeCommandListAppendBarrier(list_, ev_[buf], 0, nullptr).
  void submit_group(int buf, const BcsCopySpan *spans, size_t n_spans);

  // Host-synchronizes ev_[buf] if in_flight_[buf] is true.
  void wait_group(int buf);

  // Drains any in-flight BCS transfer on either slot.
  void drain_all();

 private:
  Fabric *fab_ = nullptr;
  ze_command_list_handle_t list_ = nullptr;
  ze_event_pool_handle_t epool_ = nullptr;
  ze_event_handle_t ev_[2] = {nullptr, nullptr};
  bool in_flight_[2] = {false, false};
  uint8_t *stage_[2] = {nullptr, nullptr};
  uint8_t *work_ = nullptr;
  size_t slab_bytes_ = 0;
  size_t rank_ = 0;
};

#endif  // !defined(XEN_BCS_COLD_STREAM_HOST_ONLY)

}  // namespace xenithium::rt
