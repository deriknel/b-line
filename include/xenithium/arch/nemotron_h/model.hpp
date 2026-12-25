#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "xenithium/arch/nemotron_h/config.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/server/server.hpp"

#include <sycl/sycl.hpp>

namespace xenithium::engram_graft {
class GraftLayer;
}

namespace xenithium::arch::nemotron_h {

struct ModelOptions {
  std::string model_dir;
  int context = 32768;
  int slots = 1;
  int prefill_chunk = 512;
  int kv_mode = 1;           // 0 = int8, 1 = int4 (asym-g32)
  int tp = 1;                // 1 or 2
  bool graphs = true;        // --graphs 1
  bool cpu_embed = false;    // host-pinned Q8_0 embed (-0.35 GiB VRAM for 12 GB B580)
  int card = 0;
  double reserve_gib = 0.5;
  // Native DBlaze-Cascade-3 (DFlash2DraftModel) speculative decoding
  std::string drafter_dir;
  bool drafter_int4 = false;
  int drafter_depth = 0;     // 0 = auto (default 7, clamped 1..15)
  double drafter_cut = 0.05;
  double prefix_cache_gib = 0;  // host RAM for prefix-cache snapshots (Mamba-2 states + drafter rings; 0 GPU VRAM), 0 = off
  // Wave-2 performance toggles (overridable via XEN_CASCADE3_* env vars)
  bool wire_i8 = true;
  bool bcs_prefill = true;
  bool fa_xmx = true;
  bool copy_lookup = false;  // --copy-lookup 1 / --burst-edit 1 zero-VRAM lossless context copy drafter (C13)
};

class Cascade3VisionStore;

class Model final : public core::StepModel {
 public:
  explicit Model(const ModelOptions &opt);
  ~Model() override;

  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  const Config &config() const;
  server::Device device() const;
  std::vector<server::Device> devices() const;
  std::vector<sycl::queue *> queues() const;
  std::string drafter_name() const;
  void set_engram_graft(engram_graft::GraftLayer *graft);
  void set_vision_store(const Cascade3VisionStore *store);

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

  // Speculative decoding (DBlaze-Cascade-3 / DFlash2DraftModel)
  int draft_depth(int sequences) const override;
  bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const override;
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override;
  void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) override;
  void verify(const std::vector<SpecSeg> &segs) override;
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override;

  void picks(int n, int32_t *out) override;
  void logits(int n, std::vector<float> &out) override;
  bool device_sample() const override;
  bool sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) override;
  bool prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) override { return sample_gpu(1, &req, &out); }

  // Prefix cache. The 6 attention layers' KV stays in place below pos; a snapshot holds what is overwritten as the
  // sequence grows: the 23 Mamba-2 layers' conv + SSM states and the drafter's context rings. Off with vision (the
  // post-decoder graft's per-slot image state is not in a snapshot).
  int snap_capacity() const override;
  int snap_save(int slot) override;
  void snap_restore(int slot, int id) override;
  void snap_fork(int dst, int src, int id) override;
  void snap_free(int id) override;
  bool snap_live(int slot) const override;
  void resume(int slot) override;
  int snap_align() const override { return 64; }
  size_t snapshot_card_bytes(int c) const;
  int64_t kv_fill_tokens() const override;  // the slots' positions: the context they hold

  // Tier-2 spill (--kv-spill-dir): one record per conversation, its snapshot's bytes and then its KV rows, so a
  // conversation pushed off its slot (or kept over a restart) is read back instead of prefilled again. Off with an
  // Engram graft (its slot history is not in a record).
  bool spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err);
  size_t spill_record_bytes(int64_t tokens) const;
  bool spill_on() const override;
  uint64_t spill_model_tag() const override;
  uint64_t snap_spill(int slot, int id) override;
  bool snap_restore_disk(int slot, uint64_t key) override;
  void spill_drop(uint64_t kv_key, uint64_t snap_key) override;
  bool spill_has(uint64_t key) const override;
  uint64_t spill_disk_bytes() const override;
  uint64_t spill_evictions() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> m_;
};

}  // namespace xenithium::arch::nemotron_h
