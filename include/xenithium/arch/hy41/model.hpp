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
  int kv_mode = 1;                            // 0 = int8, 1 = int4-g32 (3.80 GiB @ 1M!)
  int hot_experts_override = -1;              // -1 = auto-fit per card VRAM; >=0 = explicit per-layer VRAM experts
  double reserve_vram_gib = 0.0;              // extra headroom reserved on card 0 (e.g. for Vision / DFly2.1)

  // DFly2.1 5-layer KV/Index-shared speculative drafter
  std::string drafter_dir;                    // empty = auto-discover ../DFly2.1 if drafter_enabled
  bool drafter_enabled = false;
  bool drafter_cpu = false;
  bool drafter_depth_explicit = false;
  int drafter_depth = 5;                      // 1..7 drafted tokens per verify pass
  double drafter_cut = 0.02;                  // confidence probability cutoff (0 = disabled)
  double prefix_cache_gib = 0.0;              // host RAM for prefix-cache snapshots (0 GPU VRAM), 0 = off
  bool graphs = true;                         // persistent multi-card SYCL command_graph capture/replay (L0 v2)
};

class Model final : public core::StepModel {
 public:
  explicit Model(const ModelOptions &opt);
  ~Model() override;

  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  const Config &config() const;
  std::vector<server::Device> devices() const;
  sycl::queue &rank0_queue();
  std::string drafter_name() const;
  void set_vision_hook(VisionHook *hook);

  // core::StepModel interface
  int64_t capacity() const override;
  int64_t vocab() const override;
  int slots() const override;
  int max_rows() const override;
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
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override;
  void verify(const std::vector<SpecSeg> &segs) override;
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override;

  void picks(int n, int32_t *out) override;
  void logits(int n, std::vector<float> &out) override;
  bool device_sample() const override;
  bool sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) override;

  // Prefix cache. The 12 full-attention layers' KV (and the drafter's host copy of its 5 layers) stays in place below the
  // position; a snapshot holds what is overwritten as the sequence grows: the 30 sliding-window layers' last 512 rows,
  // the Engram n-gram tail and the last hidden state the drafter starts from.
  int snap_capacity() const override;
  int snap_save(int slot) override;
  void snap_restore(int slot, int id) override;
  void snap_fork(int dst, int src, int id) override;
  void snap_free(int id) override;
  bool snap_live(int slot) const override;
  void resume(int slot) override;
  int snap_align() const override { return 64; }
  size_t snapshot_card_bytes() const;      // the same on every card
  int64_t kv_fill_tokens() const override;  // the slots' positions: the context they hold

 private:
  struct Impl;
  std::unique_ptr<Impl> m_;
};

}  // namespace xenithium::arch::hy41
