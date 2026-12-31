#pragma once
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/core/batch_engine.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sycl {
inline namespace _V1 {
class queue;
}
}  // namespace sycl

namespace xenithium::arch::nemochonk {
class PixtralVisionStore;
}

namespace xenithium::engram_graft {
class GraftLayer;
}

namespace xenithium::nemochonk {
class TpStepModel;
struct DFlashParams {
  std::string dir;
  int depth = 0;
  int dense_bytes = 1;
  double cut = 0.02;
  bool cut_explicit = false;
  int defer = 64;
  int tree = 0;
  int tree_wide = 0;
  std::string tree_noise = "auto";
};
class Model final : public core::StepModel {
  struct Impl;
  std::unique_ptr<Impl> impl;
  std::unique_ptr<TpStepModel> tp_impl;

public:
  Model(const std::string &dir, int context, int snapshots = 0, bool graphs = false, const std::string &mtp = {},
        int depth = 0, arch::nemochonk::KvMode kv = arch::nemochonk::KvMode::fp16, int chunk = 0, int slots = 1,
        bool copy_lookup = false, int tp = 2, const DFlashParams &dflash = {}, double vram_reserve_gib = 0.5,
        double card0_later_gib = 0.0, int64_t kv_pool_tokens = 0);
  // Backward-compatible overload for existing tests / tools passing bool v4 (+ optional tp).
  Model(const std::string &dir, int context, int snapshots, bool graphs, const std::string &mtp, int depth, bool v4,
        int chunk = 0, int tp = 2)
      : Model(dir, context, snapshots, graphs, mtp, depth,
              v4 ? arch::nemochonk::KvMode::int8_v4 : arch::nemochonk::KvMode::fp16, chunk, 1, false, tp) {}

  // Draft::prime consumes only committed pairs. The next token can differ
  // immediately after a cached prefix, even with MTP enabled.
  bool prefix_strict() const override { return false; }
  int snap_capacity() const override;
  int snap_save(int slot) override;
  void snap_restore(int slot, int id) override;
  void snap_fork(int dst, int src, int id) override;
  void snap_free(int id) override;
  bool snap_live(int slot) const override;
  void resume(int slot) override;

  // PR #65 non-pooled KV fill metrics and explicit slot release.
  int64_t kv_fill_tokens() const override;
  void kv_release(int slot) override;
  // --kv-pool-tokens N: the slots share N tokens of KV (the pack engine only; 0 = context tokens each).
  int64_t kv_pool_tokens() const override;
  int64_t kv_free_tokens() const override;
  bool kv_reserve(int slot, int64_t tokens) override;
  void kv_trim(int slot, int64_t tokens) override;
  int64_t kv_held_tokens(int slot) const override;
  int kv_page_tokens() const override;
  int64_t kv_ahead(int depth) const override;
  bool spill_kv_record() const override { return false; }  // the snapshot record holds the KV rows as well

  // Tier-2 KV+GDP spill/restore: pass "ram" (or "memory"/"host") for in-process Host-RAM swap,
  // or a filesystem path for persistent CRC32-checked NVMe spillover (model::KvSpill).
  void set_engram_graft_spill_key(const std::string &adapter_sha256, float alpha, float tau);
  bool spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err = nullptr);
  bool spill_on() const override;
  bool spill_ephemeral() const override;
  uint64_t spill_model_tag() const override;
  void spill_clear() override;
  uint64_t snap_spill(int slot, int id) override;
  bool snap_restore_disk(int slot, uint64_t key) override;
  void spill_drop(uint64_t kv_key, uint64_t snap_key) override;
  bool spill_has(uint64_t key) const override;
  uint64_t spill_disk_bytes() const override;
  uint64_t spill_evictions() const override;
  uint64_t spill_cap_bytes() const;
  size_t spill_record_bytes(int64_t tokens) const;

  ~Model() override;
  int slots() const override;
  int64_t capacity() const override;
  int64_t vocab() const override { return 262144; }
  int max_rows() const override;
  int lookup_seg_rows_max() const override;
  int draft_depth(int sequences) const override;
  void set_depth(int depth);
  void set_vision_store(const arch::nemochonk::PixtralVisionStore *store);
  void set_engram_graft(engram_graft::GraftLayer *graft);
  sycl::queue *card0_queue();
  std::vector<sycl::queue *> card_queues();
  bool is_tp() const { return tp_impl != nullptr; }
  double draft_seconds() const;
  bool has_dflash() const;
  double dflash_draft_ms() const;
  int dflash_passes() const;
  void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) override;
  void capture_enable(bool on);
  bool capture_enabled() const;
  int capture_chunk() const;
  void capture_take(int rows, std::vector<uint16_t> &taps, std::vector<uint16_t> &head_input,
                    std::vector<int32_t> *picks = nullptr, std::vector<float> *top1_logp = nullptr);
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override;
  bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const override;
  std::vector<int> draft_parents(int slot) const override;
  bool own_rows(int sequences) const override;
  void verify(const std::vector<SpecSeg> &segments) override;
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &accepted) override;
  int prefill_chunk() const override;
  void begin(int slot) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;
  void step(const std::vector<int> &slots, const int32_t *tokens) override;
  void picks(int n, int32_t *out) override;
  void logits(int n, std::vector<float> &out) override;
  bool device_sample() const override;
  bool sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) override;
  bool prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) override;
  int cand_tiles() const override;
  int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) override;
};

} // namespace xenithium::nemochonk
