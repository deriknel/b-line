// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
//
// Deliverable A:
//   1. Hy41CpuMoePool — EPYC multi-threaded AVX2+FMA cold-expert INT4-g128 LatentMoE engine
//      (1536 -> 1536 gate_up + Hy4.1 SwiGLU(limit) + 1536 -> 1536 down) with multi-row (k=1..8)
//      single-pass weight reuse and async GPU-overlapped execution.
//   2. Hy41HotRanker — Empirical route-count persistence (HY41XRC1 / hy41.xrc / XEN_HOT_RANK)
//      for deterministic hot/cold expert placement on 1x/2x/3x Intel Arc cards.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>


namespace xenithium::arch::hy41 {

// Exact per-expert descriptor for a cold expert stored in Host RAM (compressed-tensors INT4-g128 offset-8).
// Layout matches Team 4 hy41::LayerWeights host pointers verbatim:
//   gu_packed: [2 * moe_inter, moe_hidden / 8]  uint32_t  (8 unsigned nibbles per u32, subtract 8)
//   gu_scale : [2 * moe_inter, moe_hidden / 128] uint16_t (raw BF16 bits)
//   dn_packed: [moe_hidden, moe_inter / 8]      uint32_t
//   dn_scale : [moe_hidden, moe_inter / 128]    uint16_t (raw BF16 bits)
struct Hy41CpuExpertJob {
  const uint32_t *gu_packed = nullptr;
  const uint16_t *gu_scale_bf16 = nullptr;
  const uint32_t *dn_packed = nullptr;
  const uint16_t *dn_scale_bf16 = nullptr;
  const int32_t *tok_pos = nullptr;  // [n_tok] indices into [0..total_rows-1]
  const float *tok_w = nullptr;      // [n_tok] routing weights
  int n_tok = 0;                     // 1..8 (chunks > 8 split automatically)
  // Optional Wave 2 raw GGML IQ pointers (active when gu_fmt/dn_fmt != 0/int4; matches Hy41MatrixFmt uint8_t values!)
  const uint8_t *gu_iq_raw = nullptr;
  const uint8_t *dn_iq_raw = nullptr;
  uint8_t gu_fmt = 0;  // 0=int4, 1=iq2xxs, 2=iq1s, 3=iq2s, 4=iq3s, 5=iq1m
  uint8_t dn_fmt = 0;
};

// Exact FP32 scalar reference (golden oracle for parity tests; handles any moe_hidden % 128 == 0).
void hy41_cpu_moe_int4_scalar_ref(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                                  const uint16_t *lat_in_bf16,
                                  const Hy41CpuExpertJob *jobs, int n_jobs,
                                  float *lat_out_f32, bool zero_out = true);

// Persistent low-latency multi-threaded AVX2+FMA CPU cold-expert executor.
// Supports both synchronous execute() and async submit_async()/wait() to overlap 100% with GPU hot experts.
class Hy41CpuMoePool {
 public:
  // threads <= 0 reads XEN_HY41_CPU_THREADS or defaults to min(32, physical_cores).
  explicit Hy41CpuMoePool(int threads = 0);
  ~Hy41CpuMoePool();

  Hy41CpuMoePool(const Hy41CpuMoePool &) = delete;
  Hy41CpuMoePool &operator=(const Hy41CpuMoePool &) = delete;

  int num_threads() const { return n_threads_; }
  bool using_avx2() const;

  // Run all cold expert jobs synchronously and accumulate into lat_out_f32 [total_rows, moe_hidden].
  // If zero_out == true, lat_out_f32 is zero-initialized before accumulating.
  void execute(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
               const uint16_t *lat_in_bf16,
               const Hy41CpuExpertJob *jobs, int n_jobs,
               float *lat_out_f32, bool zero_out = true, int hadamard_block = 0);

  // Launch cold expert jobs asynchronously on the pool so the caller can dispatch GPU hot experts
  // concurrently, then call wait_async() before adding lat_out_f32 onto the GPU result.
  // Note: Caller must keep lat_in_bf16, jobs' weight/token pointers, and lat_out_f32 alive until wait_async().
  void submit_async(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                    const uint16_t *lat_in_bf16,
                    const Hy41CpuExpertJob *jobs, int n_jobs,
                    float *lat_out_f32, bool zero_out = true);
  void wait_async();

 private:
  struct Impl;
  int n_threads_ = 1;
  std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// Hot-Expert Route-Count Ranking (HY41XRC1 / hy41.xrc / XEN_HOT_RANK)
// ---------------------------------------------------------------------------
struct Hy41HotPlacement {
  // Ordered list of global expert IDs assigned to this rank (size == e_local):
  //   indices [0 .. hot_experts - 1]     -> VRAM-resident (dev_*)
  //   indices [hot_experts .. e_local-1] -> Host-RAM cold (host_*)
  std::vector<int32_t> slot_to_global;
  // O(1) lookup: global_to_slot[g_e - e_begin] = local slot in [0..e_local-1], or -1 if out of range.
  std::vector<int32_t> local_global_to_slot;
  int e_begin = 0;
  int e_local = 0;
  int hot_experts = 0;
};

class Hy41HotRanker {
 public:
  static constexpr uint32_t kMagic = 0x31435258u;  // "XRC1" (HY41XRC1 header includes arch tag)
  static constexpr uint32_t kArchTag = 0x31345948u;  // "HY41"

  Hy41HotRanker(int n_moe_layers = 41, int n_experts = 512);

  int n_layers() const { return n_layers_; }
  int n_experts() const { return n_experts_; }

  // Record top-k routed expert IDs for a MoE layer index `moe_layer` in [0..n_layers-1].
  void record(int moe_layer, const int32_t *topk_ids, int count);

  uint64_t count(int moe_layer, int expert_id) const;
  uint64_t layer_total(int moe_layer) const;

  // Deterministic hot-expert permutation for a rank owning global experts [e_begin .. e_begin + e_local).
  // Sorts by descending route count (ties broken deterministically by ascending global expert ID).
  Hy41HotPlacement build_placement(int moe_layer, int e_begin, int e_local, int hot_experts) const;

  // Estimate fraction of recorded routes captured in VRAM by `placement`.
  double hot_hit_rate(int moe_layer, const Hy41HotPlacement &placement) const;

  // Save/load validated binary profile (`hy41.xrc`) with FNV-1a 64-bit checksum.
  bool save(const std::string &path, std::string *err = nullptr) const;
  bool load(const std::string &path, std::string *err = nullptr);

  // Resolve profile path from XEN_HOT_RANK env var or `<model_dir>/hy41.xrc`.
  static std::string resolve_path(const std::string &model_dir);

 private:
  int n_layers_ = 41;
  int n_experts_ = 512;
  std::vector<uint64_t> counts_;  // [n_layers * n_experts]
};

// ---------------------------------------------------------------------------
// Host-Staged BF16 AllReduce (AVX2+FMA + Multi-Threaded Persistent Pool)
// ---------------------------------------------------------------------------
// Portable scalar golden oracle: sums bufs[0..tp-1][0..n) in strict rank order
// r = 0..tp-1 in FP32 with IEEE-754 RNE BF16 rounding, writing result into bufs[0].
void hy41_host_allreduce_bf16_scalar_ref(uint16_t *const *bufs, int tp, size_t n);

// Vectorized (AVX2+FMA, with portable scalar fallback) range reduction over [begin, end).
// Bit-identical to hy41_host_allreduce_bf16_scalar_ref for all finite, +-0, subnormal,
// tie, overflow, +-Inf, and NaN bit patterns.
void hy41_host_allreduce_bf16_range(uint16_t *const *bufs, int tp, size_t begin, size_t end);

// Compute `active + 1` monotonically non-decreasing partition offsets in `starts_out[0..active]`
// with starts_out[0] = 0 and starts_out[active] = n. Every non-trivial internal split
// (0 < starts_out[t] < n) is aligned to an exact 64-byte physical cache line of `dst`
// (for 2-byte aligned `dst`), preventing false sharing even when `dst` is not 64B-aligned.
// Completely integer-overflow-free for all size_t n up to SIZE_MAX.
void hy41_host_allreduce_compute_splits(const uint16_t *dst, size_t n, int active, size_t *starts_out);

// Returns whether the fast AVX2+MT host AllReduce path is enabled (XEN_HY41_HOST_AR_FAST != "0").
bool hy41_host_allreduce_fast_enabled();

// Persistent low-latency worker pool for cross-RC / non-P2P host-staged AllReduce.
// Uses per-worker cache-line-padded generation slots so varying `active` worker counts
// across consecutive waves never race or wake inactive workers. Stays single-threaded
// for small decode payloads (< 65,536 elems) and fans out across physical 64-byte
// cache-line-aligned partitions for large prefill chunks.
// Thread-safety: single-caller synchronous reduce_sum_bf16() (not re-entrant).
class Hy41HostAllReducePool {
 public:
  // threads <= 0 reads XEN_HY41_HOST_AR_THREADS or defaults to clamp(hw_threads/2, 1, 16).
  explicit Hy41HostAllReducePool(int threads = 0);
  ~Hy41HostAllReducePool();

  Hy41HostAllReducePool(const Hy41HostAllReducePool &) = delete;
  Hy41HostAllReducePool &operator=(const Hy41HostAllReducePool &) = delete;

  int num_threads() const { return n_threads_; }
  int worker_count() const;
  bool using_avx2() const;

  // Sum bufs[0..tp-1][0..n) in-place into bufs[0][0..n). Not re-entrant.
  void reduce_sum_bf16(uint16_t *const *bufs, int tp, size_t n);

 private:
  struct Impl;
  int n_threads_ = 1;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::arch::hy41
