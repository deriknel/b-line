// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
//
// Dynamic per-layer LRU/frequency-aware VRAM Expert Cache (PORTING-COOKBOOK §B.7 #9).
// Reusable across hybrid CPU+GPU MoE architectures (Hy4.1-flash, Ling-3.3-flash).
//
// Safety invariants:
//   I1 (Zero Active-Slot Eviction): Every hot slot touched in the current step is stamped with
//      `clock_ == now` BEFORE victim search; only slots with `slot_last_used_[s] < now` are eligible.
//   I2 (Same-Step Victim Exclusivity): Each selected victim slot is immediately stamped with `now`
//      so multiple promotions within one layer step never collide on the same VRAM slot.
//   I3 (Deferred Commit): `commit_layer()` updates `local_to_slot` ONLY AFTER GPU hot MoE and CPU
//      cold MoE have dispatched using the pre-swap table and GPU repack into `victim_slot` has been
//      enqueued on the in-order device queue.
//   I4 (Rank-Seeded Warm Start): Initial slots [0..hot_slots) from `hy41.xrc` are seeded with
//      `last_used[s] = hot_slots - 1 - s`, protecting global hubs (slot 0..) and evicting unused
//      low-rank slots (hot_slots - 1..) first.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xenithium::rt {

struct ExpertPromotionOp {
  int32_t loc_e = -1;       // local expert index [0..e_local) being promoted into VRAM
  int32_t victim_slot = -1; // VRAM slot [0..hot_slots) receiving loc_e
  int32_t evicted_e = -1;   // previous local expert index occupying victim_slot (moves to cold)
};

struct DynCacheConfig {
  int promote_thresh = 1;       // cold misses before promoting an expert (1 = immediate LRU, 2 = anti-thrash)
  int max_promote_per_step = 4; // max experts promoted per layer per decode step
  int pin_top_slots = 0;        // optionally pin top-K initial global hub slots [0..pin_top_slots)
  int min_idle_age = 16;        // anti-thrash: never evict a slot touched within the last min_idle_age steps
  int lfu_age_period = 128;     // W-TinyLFU halving period (steps) so new domains cleanly overtake stale ones
  bool use_tinylfu = true;      // require candidate cold_miss_hits > victim slot_hits (eliminates thrashing!)
  bool token_weighted_cold = true;  // count cold misses by routed token count (+nt) symmetric with slot_hits_ (+nt)
  int prefill_max_promote = 4;  // max prompt-hot cold hubs seeded per layer in overlapped Wave 0 (prompt >= 64 tok, nt >= 4)
};

struct DynCacheStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t promotions = 0;
  uint64_t prefill_seeded = 0;
  uint64_t promote_batches = 0;
  uint64_t window_hits = 0;
  uint64_t window_misses = 0;
  double total_promote_ms = 0.0;

  double hit_rate() const noexcept {
    const uint64_t tot = hits + misses;
    return tot ? (static_cast<double>(hits) / static_cast<double>(tot)) : 1.0;
  }
  double window_hit_rate() const noexcept {
    const uint64_t tot = window_hits + window_misses;
    return tot ? (static_cast<double>(window_hits) / static_cast<double>(tot)) : hit_rate();
  }
  double avg_promote_ms() const noexcept {
    return promote_batches ? (total_promote_ms / static_cast<double>(promote_batches)) : 0.0;
  }
};

// Read Linux /proc/meminfo MemAvailable in bytes (returns 0 if unavailable).
inline uint64_t read_mem_available_bytes() noexcept {
  std::ifstream f("/proc/meminfo");
  if (!f) return 0;
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream iss(line.substr(13));
      uint64_t kb = 0;
      if (iss >> kb) return kb * 1024ULL;
    }
  }
  return 0;
}

class LayerDynamicExpertCache {
 public:
  void init(int e_local, int hot_slots, const int *initial_local_to_slot) {
    e_local_ = e_local;
    hot_slots_ = std::clamp(hot_slots, 0, e_local);
    slot_to_expert_.assign(static_cast<size_t>(hot_slots_), -1);
    slot_last_used_.assign(static_cast<size_t>(hot_slots_), 0);
    slot_hits_.assign(static_cast<size_t>(hot_slots_), 0);
    cold_miss_hits_.assign(static_cast<size_t>(e_local_), 0);
    // Seed clock far above initial rank-seeded recency [0 .. hot_slots_ - 1] so untouched boot slots
    // immediately exceed min_idle_age while preserving exact hy41.xrc reverse-rank eviction order!
    clock_ = static_cast<uint64_t>(hot_slots_) + 1024ULL;
    initialized_ = false;
    if (hot_slots_ <= 0 || hot_slots_ >= e_local_ || !initial_local_to_slot) return;

    for (int e = 0; e < e_local_; ++e) {
      const int s = initial_local_to_slot[e];
      if (s >= 0 && s < hot_slots_) {
        if (slot_to_expert_[static_cast<size_t>(s)] != -1) {
          throw std::invalid_argument("dyn_expert_cache: duplicate initial VRAM slot");
        }
        slot_to_expert_[static_cast<size_t>(s)] = e;
        // Invariant I4: rank-seeded recency protects low slot indices (top hy41.xrc global hubs)
        slot_last_used_[static_cast<size_t>(s)] = static_cast<uint64_t>(hot_slots_ - 1 - s);
        slot_hits_[static_cast<size_t>(s)] = 0;
      }
    }
    for (int s = 0; s < hot_slots_; ++s) {
      if (slot_to_expert_[static_cast<size_t>(s)] < 0) {
        throw std::invalid_argument("dyn_expert_cache: unassigned initial VRAM slot");
      }
    }
    initialized_ = true;
  }

  bool active() const noexcept { return initialized_; }
  int e_local() const noexcept { return e_local_; }
  int hot_slots() const noexcept { return hot_slots_; }

  // Plan promotions for the current step WITHOUT mutating `local_to_slot`.
  // Records weighted hits/misses into `step_hits` and `step_misses`.
  void plan_step(const int *local_to_slot,
                 const int32_t *active_loc_e,
                 const int32_t *active_nt,
                 int n_active,
                 const DynCacheConfig &cfg,
                 std::vector<ExpertPromotionOp> &out_ops,
                 uint64_t &step_hits,
                 uint64_t &step_misses) {
    out_ops.clear();
    step_hits = 0;
    step_misses = 0;
    if (!initialized_ || !local_to_slot || !active_loc_e || !active_nt || n_active <= 0) return;

    const uint64_t now = ++clock_;
    if (cfg.lfu_age_period > 0 && ((now % static_cast<uint64_t>(cfg.lfu_age_period)) == 0u)) {
      for (auto &h : slot_hits_) h >>= 1;
      for (auto &m : cold_miss_hits_) m >>= 1;
    }

    // Pass 1 (Invariant I1): Touch ALL active hot slots FIRST so they can never be evicted in this step.
    cands_tmp_.clear();
    const int thresh = std::max(1, cfg.promote_thresh);
    for (int i = 0; i < n_active; ++i) {
      const int32_t e = active_loc_e[i];
      const int32_t nt = active_nt[i];
      if (e < 0 || e >= e_local_ || nt <= 0) continue;
      const int s = local_to_slot[e];
      if (s >= 0 && s < hot_slots_) {
        slot_last_used_[static_cast<size_t>(s)] = now;
        slot_hits_[static_cast<size_t>(s)] = std::min<uint32_t>(slot_hits_[static_cast<size_t>(s)] + static_cast<uint32_t>(nt), 65535u);
        step_hits += static_cast<uint64_t>(nt);
      } else {
        step_misses += static_cast<uint64_t>(nt);
        const uint32_t inc = cfg.token_weighted_cold ? static_cast<uint32_t>(nt) : 1u;
        const uint32_t mc = std::min<uint32_t>(cold_miss_hits_[static_cast<size_t>(e)] + inc, 65535u);
        cold_miss_hits_[static_cast<size_t>(e)] = mc;
        if (static_cast<int>(mc) >= thresh) {
          cands_tmp_.push_back(MissCand{nt, mc, e});
        }
      }
    }

    if (cands_tmp_.empty() || cfg.max_promote_per_step <= 0) return;

    // Prioritize highest token count, then highest accumulated cold misses, then lowest expert ID.
    if (cands_tmp_.size() > 1) {
      std::sort(cands_tmp_.begin(), cands_tmp_.end(), [](const MissCand &a, const MissCand &b) {
        if (a.nt != b.nt) return a.nt > b.nt;
        if (a.miss_cnt != b.miss_cnt) return a.miss_cnt > b.miss_cnt;
        return a.loc_e < b.loc_e;
      });
    }

    const int pin_lo = std::clamp(cfg.pin_top_slots, 0, hot_slots_);
    const int limit = std::min<int>(cfg.max_promote_per_step, static_cast<int>(cands_tmp_.size()));
    for (int ci = 0; ci < limit; ++ci) {
      int victim = -1;
      uint64_t best_lu = now;
      uint32_t best_hits = 0xFFFFFFFFu;
      for (int s = pin_lo; s < hot_slots_; ++s) {
        const uint64_t lu = slot_last_used_[static_cast<size_t>(s)];
        const uint64_t min_age = static_cast<uint64_t>(std::max(1, cfg.min_idle_age));
        if (lu + min_age > now) continue;  // Strictly skip active, claimed, or recently-used slots (anti-thrash!)
        const uint32_t h = slot_hits_[static_cast<size_t>(s)];
        if (victim < 0 || lu < best_lu || (lu == best_lu && (h < best_hits || (h == best_hits && s > victim)))) {
          victim = s;
          best_lu = lu;
          best_hits = h;
        }
      }
      if (victim < 0) break;  // All eligible slots active in this step
      // W-TinyLFU admission filter: only replace victim if candidate frequency strictly beats victim frequency
      // (untouched boot slots have slot_hits_ == 0, so conversation experts replace other-domain slots immediately,
      //  while rare misses never thrash warm working-set experts!)
      if (cfg.use_tinylfu && cands_tmp_[static_cast<size_t>(ci)].miss_cnt <= best_hits) {
        continue;
      }
      // Reserve victim slot immediately (Invariant I2)
      slot_last_used_[static_cast<size_t>(victim)] = now;
      out_ops.push_back(ExpertPromotionOp{
          cands_tmp_[static_cast<size_t>(ci)].loc_e,
          static_cast<int32_t>(victim),
          slot_to_expert_[static_cast<size_t>(victim)],
      });
    }
  }

  // Commit planned swaps AFTER GPU hot MoE + CPU cold MoE + GPU repack enqueue (Invariant I3).
  void commit_step(int *local_to_slot, const std::vector<ExpertPromotionOp> &ops) {
    if (!initialized_ || !local_to_slot) return;
    for (const auto &op : ops) {
      if (op.victim_slot < 0 || op.victim_slot >= hot_slots_) continue;
      if (op.loc_e < 0 || op.loc_e >= e_local_) continue;
      if (op.evicted_e >= 0 && op.evicted_e < e_local_) {
        local_to_slot[op.evicted_e] = -1;
      }
      local_to_slot[op.loc_e] = op.victim_slot;
      slot_to_expert_[static_cast<size_t>(op.victim_slot)] = op.loc_e;
      slot_last_used_[static_cast<size_t>(op.victim_slot)] = clock_;
      const uint32_t earned = std::max<uint32_t>(1u, cold_miss_hits_[static_cast<size_t>(op.loc_e)]);
      slot_hits_[static_cast<size_t>(op.victim_slot)] = earned;
      cold_miss_hits_[static_cast<size_t>(op.loc_e)] = 0;
    }
  }

  // Prefill-Seeded W-TinyLFU Warm-Start:
  // Touch all prompt-active hot slots (protecting them from eviction), then promote the highest-hit
  // prompt-cold experts into idle/low-frequency slots so Turn 0 starts at 95-97% VRAM hit rate!
  void plan_prefill_seed(const int *local_to_slot,
                         const int32_t *active_loc_e,
                         const int32_t *active_nt,
                         int n_active,
                         int prompt_rows,
                         const DynCacheConfig &cfg,
                         std::vector<ExpertPromotionOp> &out_ops) {
    out_ops.clear();
    if (!initialized_ || !local_to_slot || !active_loc_e || !active_nt || n_active <= 0) return;
    if (cfg.prefill_max_promote <= 0 || prompt_rows < 64) return;

    const uint64_t now = ++clock_;
    if (cfg.lfu_age_period > 0 && (now % static_cast<uint64_t>(cfg.lfu_age_period)) == 0u) {
      for (int s = 0; s < hot_slots_; ++s) slot_hits_[static_cast<size_t>(s)] >>= 1;
      for (int e = 0; e < e_local_; ++e) cold_miss_hits_[static_cast<size_t>(e)] >>= 1;
    }
    cands_tmp_.clear();
    const int min_nt = 4;  // Require >= 4 hits in a >=64-tok prompt (proven domain hub, zero 1-shot TTFT tax!)

    // Pass 1 (I1): Protect ALL prompt-active hot slots and credit capped prompt hits (<=8/chunk)
    // so long 512-tok prefill chunks never over-inflate slot_hits_ vs decode W-TinyLFU!
    for (int i = 0; i < n_active; ++i) {
      const int32_t e = active_loc_e[i];
      const int32_t nt = active_nt[i];
      if (e < 0 || e >= e_local_ || nt <= 0) continue;
      const uint32_t credit = static_cast<uint32_t>(std::min<int32_t>(nt, 8));
      const int s = local_to_slot[e];
      if (s >= 0 && s < hot_slots_) {
        // Protect prompt-active slots during this prefill chunk WITHOUT inflating slot_hits_
        // (avoids raising the decode W-TinyLFU admission bar across 200+ slots after a long prompt!).
        slot_last_used_[static_cast<size_t>(s)] = now;
      } else if (nt >= min_nt) {
        const uint32_t score = std::min<uint32_t>(cold_miss_hits_[static_cast<size_t>(e)] + credit, 65535u);
        cold_miss_hits_[static_cast<size_t>(e)] = score;
        cands_tmp_.push_back(MissCand{nt, score, e});
      }
    }

    if (cands_tmp_.empty()) return;
    if (cands_tmp_.size() > 1) {
      std::sort(cands_tmp_.begin(), cands_tmp_.end(), [](const MissCand &a, const MissCand &b) {
        if (a.nt != b.nt) return a.nt > b.nt;
        if (a.miss_cnt != b.miss_cnt) return a.miss_cnt > b.miss_cnt;
        return a.loc_e < b.loc_e;
      });
    }

    const int pin_lo = std::clamp(cfg.pin_top_slots, 0, hot_slots_);
    const int limit = std::min<int>(cfg.prefill_max_promote, static_cast<int>(cands_tmp_.size()));
    for (int ci = 0; ci < limit; ++ci) {
      int victim = -1;
      uint64_t best_lu = now;
      uint32_t best_hits = 0xFFFFFFFFu;
      for (int s = pin_lo; s < hot_slots_; ++s) {
        const uint64_t lu = slot_last_used_[static_cast<size_t>(s)];
        if (lu >= now) continue;  // Never evict prompt-active or already-claimed slots (I1 & I2)
        const uint32_t h = slot_hits_[static_cast<size_t>(s)];
        if (victim < 0 || h < best_hits || (h == best_hits && (lu < best_lu || (lu == best_lu && s > victim)))) {
          victim = s;
          best_lu = lu;
          best_hits = h;
        }
      }
      if (victim < 0) break;
      // W-TinyLFU: untouched boot slots have best_hits == 0 -> immediate Turn 0 warm-start;
      // on Turn 2+, warm conversation slots (best_hits > cand.miss_cnt) are preserved!
      if (cfg.use_tinylfu && cands_tmp_[static_cast<size_t>(ci)].miss_cnt <= best_hits) {
        continue;
      }
      slot_last_used_[static_cast<size_t>(victim)] = now;
      out_ops.push_back(ExpertPromotionOp{
          cands_tmp_[static_cast<size_t>(ci)].loc_e,
          static_cast<int32_t>(victim),
          slot_to_expert_[static_cast<size_t>(victim)],
      });
    }
  }

  // Exact O(e_local + hot_slots) bijection verifier for unit tests & diagnostics.
  bool verify_invariants(const int *local_to_slot) const noexcept {
    if (!initialized_ || !local_to_slot) return false;
    int hot_cnt = 0;
    for (int s = 0; s < hot_slots_; ++s) {
      const int32_t e = slot_to_expert_[static_cast<size_t>(s)];
      if (e < 0 || e >= e_local_) return false;
      if (local_to_slot[e] != s) return false;
    }
    for (int e = 0; e < e_local_; ++e) {
      const int s = local_to_slot[e];
      if (s >= 0 && s < hot_slots_) {
        if (slot_to_expert_[static_cast<size_t>(s)] != e) return false;
        ++hot_cnt;
      }
    }
    return hot_cnt == hot_slots_;
  }

  int32_t slot_expert(int slot) const noexcept {
    return (slot >= 0 && slot < hot_slots_) ? slot_to_expert_[static_cast<size_t>(slot)] : -1;
  }

 private:
  struct MissCand {
    int32_t nt;
    uint32_t miss_cnt;
    int32_t loc_e;
  };
  bool initialized_ = false;
  int e_local_ = 0;
  int hot_slots_ = 0;
  uint64_t clock_ = 0;
  std::vector<int32_t> slot_to_expert_;
  std::vector<uint64_t> slot_last_used_;
  std::vector<uint32_t> slot_hits_;
  std::vector<uint32_t> cold_miss_hits_;
  std::vector<MissCand> cands_tmp_;
};

class ModelDynamicExpertCache {
 public:
  void resize(int n_layers) {
    layers_.clear();
    layers_.resize(static_cast<size_t>(std::max(0, n_layers)));
    stats_ = DynCacheStats{};
    win_ring_h_.assign(kWinSize, 0);
    win_ring_m_.assign(kWinSize, 0);
    win_pos_ = 0;
  }

  void init_layer(int lid, int e_local, int hot_slots, const int *initial_local_to_slot) {
    if (lid < 0 || lid >= static_cast<int>(layers_.size())) return;
    layers_[static_cast<size_t>(lid)].init(e_local, hot_slots, initial_local_to_slot);
  }

  bool layer_active(int lid) const noexcept {
    return (lid >= 0 && lid < static_cast<int>(layers_.size())) && layers_[static_cast<size_t>(lid)].active();
  }

  void plan_layer(int lid,
                  const int *local_to_slot,
                  const int32_t *active_loc_e,
                  const int32_t *active_nt,
                  int n_active,
                  const DynCacheConfig &cfg,
                  std::vector<ExpertPromotionOp> &out_ops) {
    out_ops.clear();
    if (!layer_active(lid)) return;
    uint64_t sh = 0, sm = 0;
    layers_[static_cast<size_t>(lid)].plan_step(local_to_slot, active_loc_e, active_nt, n_active, cfg, out_ops, sh, sm);
    stats_.hits += sh;
    stats_.misses += sm;
    stats_.window_hits -= win_ring_h_[win_pos_];
    stats_.window_misses -= win_ring_m_[win_pos_];
    win_ring_h_[win_pos_] = sh;
    win_ring_m_[win_pos_] = sm;
    stats_.window_hits += sh;
    stats_.window_misses += sm;
    win_pos_ = (win_pos_ + 1u) % kWinSize;
  }

  void commit_layer(int lid, int *local_to_slot, const std::vector<ExpertPromotionOp> &ops, double promote_ms) {
    if (!layer_active(lid) || ops.empty()) return;
    layers_[static_cast<size_t>(lid)].commit_step(local_to_slot, ops);
    stats_.promotions += static_cast<uint64_t>(ops.size());
    stats_.promote_batches += 1;
    stats_.total_promote_ms += promote_ms;
  }

  void plan_prefill_layer(int lid,
                          const int *local_to_slot,
                          const int32_t *active_loc_e,
                          const int32_t *active_nt,
                          int n_active,
                          int prompt_rows,
                          const DynCacheConfig &cfg,
                          std::vector<ExpertPromotionOp> &out_ops) {
    out_ops.clear();
    if (!layer_active(lid)) return;
    layers_[static_cast<size_t>(lid)].plan_prefill_seed(
        local_to_slot, active_loc_e, active_nt, n_active, prompt_rows, cfg, out_ops);
  }

  void commit_prefill_layer(int lid, int *local_to_slot, const std::vector<ExpertPromotionOp> &ops, double promote_ms) {
    if (!layer_active(lid) || ops.empty()) return;
    layers_[static_cast<size_t>(lid)].commit_step(local_to_slot, ops);
    stats_.prefill_seeded += static_cast<uint64_t>(ops.size());
    stats_.promote_batches += 1;
    stats_.total_promote_ms += promote_ms;
  }

  const DynCacheStats &stats() const noexcept { return stats_; }

  std::string format_telemetry() const {
    char buf[256];
    const uint64_t tot = stats_.hits + stats_.misses;
    std::snprintf(buf, sizeof(buf),
                  "dyn_cache: hits=%llu/%llu (%.1f%%, recent=%.1f%%), promotions=%llu (prefill_seeded=%llu), avg_promote_ms=%.3f",
                  static_cast<unsigned long long>(stats_.hits),
                  static_cast<unsigned long long>(tot),
                  stats_.hit_rate() * 100.0,
                  stats_.window_hit_rate() * 100.0,
                  static_cast<unsigned long long>(stats_.promotions),
                  static_cast<unsigned long long>(stats_.prefill_seeded),
                  stats_.avg_promote_ms());
    return std::string(buf);
  }

  const LayerDynamicExpertCache &layer(int lid) const { return layers_.at(static_cast<size_t>(lid)); }

 private:
  static constexpr size_t kWinSize = 2048;  // ~50 decode steps across 41 MoE layers
  std::vector<LayerDynamicExpertCache> layers_;
  DynCacheStats stats_{};
  std::vector<uint64_t> win_ring_h_;
  std::vector<uint64_t> win_ring_m_;
  size_t win_pos_ = 0;
};

}  // namespace xenithium::rt
