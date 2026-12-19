#pragma once
#include "xenithium/core/batch_engine.hpp"
#include <memory>
#include <string>

namespace xenithium::nemochonk {
// What a prompt id at or above the vocabulary stands for (image input, src/arch/nemochonk/vision.hpp).
struct ImageRows {
  virtual ~ImageRows() = default;
  // An image position: its BF16 row of the model's width. A break or end position: nullptr and `token` set to
  // the real token. An id no held image owns: nullptr and token = -1.
  virtual const uint16_t *row(int32_t id, int32_t &token) const = 0;
};

class Model final : public core::StepModel {
  struct Impl;
  std::unique_ptr<Impl> impl;

public:
  Model(const std::string &dir, int context, int snapshots = 0, bool graphs = false, const std::string &mtp = {},
        int depth = 0, bool v4 = false, int chunk = 0, int slots = 1);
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
  ~Model() override;
  int slots() const override;
  int seg_rows_max() const override;
  int64_t capacity() const override;
  int64_t vocab() const override { return 262144; }
  // Prompt ids >= vocab() are looked up here (nullptr: such ids are refused). Not owned; set before serving.
  void set_images(const ImageRows *images);
  int max_rows() const override;
  int draft_depth(int sequences) const override;
  void set_depth(int depth);
  double draft_seconds() const;
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override;
  void verify(const std::vector<SpecSeg> &segments) override;
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &accepted) override;
  int prefill_chunk() const override;
  void begin(int slot) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;
  void step(const std::vector<int> &slots, const int32_t *tokens) override;
  void picks(int rows, int32_t *out) override;
  void logits(int rows, std::vector<float> &out) override;
};
} // namespace xenithium::nemochonk
