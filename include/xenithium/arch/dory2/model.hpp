#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "xenithium/arch/dory2/config.hpp"
#include "xenithium/core/batch_engine.hpp"
#include <sycl/sycl.hpp>
#include "xenithium/server/server.hpp"

namespace xenithium::engram_graft { class GraftLayer; }

namespace xenithium::arch::dory2 {

// Optional post-backbone visual cross-attention readout hook (runs strictly between
// model.norm_f and lm_head when an image is active; zero overhead on text-only turns).
struct PostVisionHook {
  virtual ~PostVisionHook() = default;
  virtual bool slot_has_image(int slot) const = 0;
  virtual void apply_post_norm_f(sycl::queue &q, int slot, void *h_norm_bf16, int rows, int hidden) const = 0;
  virtual void on_slot_reset(int slot) const { (void)slot; }
  // Inspect prefill tokens for virtual image handle tokens (>= vocab); when draft_only==false,
  // clears slot state on pos0==0 and binds image KVs. Returns count of substituted tokens (>0 fills clean_out).
  virtual int on_prefill_tokens(int slot, int pos0, const int32_t *tokens, int rows, bool draft_only,
                                std::vector<int32_t> &clean_out) const {
    (void)slot; (void)pos0; (void)tokens; (void)rows; (void)draft_only; (void)clean_out;
    return 0;
  }
  virtual void on_verify_begin(int slot) const { (void)slot; }
  virtual void on_verify_accept(int slot, int keep) const { (void)slot; (void)keep; }
};

struct ModelOptions {
  std::string model_dir;
  int card = 0;
  int max_ctx = 32768;
  int slots = 8;
  int batch = 512;
  int kv_bytes = 1;  // 1 = int4 asym-g32 (1.65 GiB @ 256K last_loop), 0 = int8
  int num_loops = 4;  // elastic 1..4 (default 4)
  KvMode kv_mode = KvMode::last_loop;  // last_loop (2.5x smaller KV) or per_loop
  bool loop_draft = false;  // zero-extra-weight K=1 -> K=num_loops self-speculation
  int draft_depth = 4;      // 1..7 (clamped)
  bool graphs = true;
  bool stream_l2 = true;
  bool copy_lookup = false;       // --copy-lookup 1 / --burst-edit 1 zero-VRAM context copy drafter (C13)
  double reserve_vram_gib = 1.5;  // PR #90 runtime free-VRAM safety headroom (C04)
};

class Model final : public core::StepModel {
 public:
  explicit Model(const ModelOptions &opt);
  ~Model() override;

  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  const Config &config() const;
  server::Device device() const;
  std::vector<server::Device> devices() const;
  sycl::queue *queue() const;
  std::string drafter_name() const;

  void set_engram_graft(engram_graft::GraftLayer *graft, int insertion_layer = 1,
                        std::string_view adapter_sha256 = {}, float alpha = 0.0f, float tau = 0.0f);
  void set_post_vision_hook(const PostVisionHook *hook);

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

  // Zero-extra-weight self-speculative loop_draft (K=1 draft -> K=num_loops verify)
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

  // Prefix cache (C12)
  int snap_capacity() const override;
  int snap_save(int slot) override;
  void snap_restore(int slot, int id) override;
  void snap_fork(int dst, int src, int id) override;
  void snap_free(int id) override;
  bool snap_live(int slot) const override;
  void resume(int slot) override;
  void kv_trim(int slot, int64_t tokens) override;
  int64_t kv_held_tokens(int slot) const override;

  // PR #82 Tier-2 KV spill (--kv-spill-dir ram | /nvme/path, C12)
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

}  // namespace xenithium::arch::dory2
