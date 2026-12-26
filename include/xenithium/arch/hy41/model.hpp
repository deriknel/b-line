// B-Line · Hy4.1-flash (tencent/Hy4.1-flash-INT4) Wave 1B native C++/SYCL/ESIMD multi-card runtime.
// Supports:
//   - TP=1, 2, 3, 4 (including EP=3 {171,171,170} experts & {11,11,10}/{22,21,21} heads)
//   - Direct Level-Zero P2P ESIMD Mailbox AllReduce/Broadcast (zero CPU waits inside 42L!)
//   - oneDNN XMX BF16 Prefill GEMM + Multi-Row (1..8) BMG ESIMD Dense Decode
//   - Team 0 2-launch batched multi-row ESIMD LatentMoE + overlapped EPYC AVX2+FMA Hy41CpuMoePool + Hy41HotRanker
//   - Team 1 Hy41Dfly21Drafter (5-layer KV/Index-shared speculative drafter)
//   - Team 1 Hy41VisionEncoder (SigLIP2-So400m AnyRes 2048x2048, GPU Q8 or 0-VRAM CPU)
//   - Zero-VRAM 61.47 GiB HY41ENG1 FP8-E4M3 Engram (RAM mmap + NVMe pread) & 1M context MLA KV!
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/arch/hy41/config.hpp"
#include "xenithium/arch/hy41/engram.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/server/server.hpp"

namespace xenithium::arch::hy41 {

// Extension hook points for Vision virtual-token embedding lookup.
struct VisionHook {
  virtual ~VisionHook() = default;
  virtual bool lookup_embedding(int32_t token_id, uint16_t *out_bf16_3072) const = 0;
  virtual void on_slot_reset(int slot) const { (void)slot; }
};

struct ModelOptions {
  std::string model_dir;
  std::string engram_dir;                     // auto-discovered if empty
  EngramBackend engram_backend = EngramBackend::mmap;
  std::vector<size_t> cards = {0};            // 1, 2, 3, or 4 Intel Arc cards
  int max_ctx = 32768;                        // up to 1,048,576
  int slots = 8;                              // 1..16 concurrent slots
  int batch = 512;                            // max prefill chunk (oneDNN XMX!)
  int kv_mode = 1;                            // 0 = int8, 1 = int4-g32, 2 = int4-swa8 (30 SWA=bf16 >=int8, 12 Global=int4-g32)
  int hot_experts_override = -1;              // -1 = auto-fit per card VRAM; >=0 = explicit per-layer VRAM experts
  double reserve_vram_gib = 0.0;              // extra headroom reserved on every card
  double vision_vram_gib = 0.0;               // vision tower headroom on the last card (drafter is on card 0)

  // DFly2.1 5-layer KV/Index-shared speculative drafter
  std::string drafter_dir;                    // empty = auto-discover ../DFly2.1 if drafter_enabled
  bool drafter_enabled = false;
  bool drafter_cpu = false;
  bool drafter_int4 = false;                  // on-load INT4-g128 SOA-16 XMX for DFly2.1 MLP + lm_head (--drafter-int4 1)
  bool drafter_depth_explicit = false;
  int drafter_depth = 5;                      // 1..7 drafted tokens per verify pass
  double drafter_cut = 0.02;                  // confidence probability cutoff (0 = disabled)
  double drafter_adaptive_cut = 0.0;          // cumulative confidence verify trim (0 = off, default)
  bool drafter_sparse_reuse = false;          // reuse sparse indexer top-K across single-slot M=2..16 verify block (0 = off)
  int dyn_cache = -1;                         // W-TinyLFU dynamic VRAM expert cache (-1 = auto ON for TP=1 cold, 0 = off, 1 = on)
  bool release_weight_page_cache = false;     // release OS page cache for weight shards right after VRAM upload
  bool graphs = true;                         // persistent multi-card SYCL command_graph capture/replay (L0 v2)
  bool copy_lookup = false;                   // lossless context copy-lookup (--copy-lookup 1, 0.00 GiB VRAM)
  bool ze_tree = true;                        // exact T=1.0 16-node adaptive ZE tree (--spec-mode ze|exact)
};

class Model final : public core::StepModel {
 public:
  explicit Model(const ModelOptions &opt);
  ~Model() override;

  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  const Config &config() const;
  std::vector<server::Device> devices() const;
  sycl::queue &vision_queue();  // last card (card 0 holds the drafter)
  std::string drafter_name() const;
  void set_vision_hook(VisionHook *hook);

  // core::StepModel interface
  int64_t capacity() const override;
  int64_t vocab() const override;
  int slots() const override;
  int max_rows() const override;
  int lookup_seg_rows_max() const override;
  int prefill_chunk() const override;

  void begin(int slot) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  bool prompt_logprobs() const override { return true; }
  void prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;
  void step(const std::vector<int> &slots, const int32_t *tokens) override;

  // Speculative decoding (DFly2.1 5-layer KV/Index-shared drafter)
  int draft_depth(int sequences) const override;
  bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const override;
  std::vector<int> draft_parents(int slot) const override;
  void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) override;
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override;
  void verify(const std::vector<SpecSeg> &segs) override;
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override;

  void picks(int n, int32_t *out) override;
  void logits(int n, std::vector<float> &out) override;
  bool device_sample() const override;
  bool sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) override;

  // StepModel KV prefix-cache snapshot support (SWA rings + Engram prev1/2 + DFly2.1 shadow + GPU DSA KV fork)
  int snap_capacity() const override;
  int snap_save(int slot) override;
  void snap_restore(int slot, int id) override;
  void snap_fork(int dst, int src, int id) override;
  void snap_free(int id) override;
  bool snap_live(int slot) const override;
  void resume(int slot) override;
  void kv_trim(int slot, int64_t tokens) override;
  int64_t kv_held_tokens(int slot) const override;
  int64_t kv_fill_tokens() const override;
  size_t snapshot_bytes() const;

  // Tier-2 KV spill (PR #82: --kv-spill-dir ram | /nvme/path)
  bool spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err = nullptr);
  bool spill_on() const override;
  bool spill_ephemeral() const override;
  uint64_t spill_model_tag() const override;
  uint64_t spill_cap_bytes() const;
  size_t spill_record_bytes(int64_t tokens) const;
  void spill_clear() override;
  bool spill_kv_record() const override { return true; }  // fixed per-slot KV, not part of the snapshot record
  uint64_t snap_spill(int slot, int id) override;
  uint64_t kv_spill(int slot, int64_t tokens) override;
  bool kv_restore(int slot, uint64_t key, int64_t tokens) override;
  bool snap_restore_disk(int slot, uint64_t key) override;
  void spill_drop(uint64_t kv_key, uint64_t snap_key) override;
  bool spill_has(uint64_t key) const override;
  uint64_t spill_disk_bytes() const override;
  uint64_t spill_evictions() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> m_;
};

}  // namespace xenithium::arch::hy41
