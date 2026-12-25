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

 private:
  struct Impl;
  std::unique_ptr<Impl> m_;
};

}  // namespace xenithium::arch::nemotron_h
