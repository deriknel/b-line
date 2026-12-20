// Xenithium · muse arch: the engine's B70 runtime for Muse-Glimmer-1.5-30B (text only, one card).
// Changed in 2026 by nxtlvltech: new file for the GPU/engine path (not upstream; see NOTICE, CHANGES.md).
//
// A core::StepModel for the server: the dense W4 ct_zp g32 pack loaded through the engine's DenseStore, every
// projection and the head on the engine's W4 XMX GEMMs (kernels::w4a16_gemm_rows / w4a16_gemm_pf), the gated GQA
// attention / norms / SwiGLU / softcap in src/arch/muse/engine_kernels.cpp. One card, one sequence, bf16 KV.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "xenithium/arch/muse/config.hpp"
#include "xenithium/core/batch_engine.hpp"

namespace xenithium {
class Fabric;
}

namespace xenithium::arch {
class VisionStore;
}

namespace xenithium::arch::muse {

struct EngineOptions {
  int64_t context = 8192;    // KV rows per slot: the 13 global layers hold context rows, the 39 sliding layers a 2048 ring
  // Sequences served at once (1..8), each with its own KV. A step's seg_rows rows are shared between the sequences
  // decoding (the weights are read once for them all): 7 drafts for one, 3 each for two, 1 each for four, none past.
  int slots = 1;
  // Rows of the largest step (0 = seg_rows per slot, up to 64). One or two sequences share one seg_rows-row step on the
  // decode GEMMs (the weights read once). From wide_from sequences on every sequence gets seg_rows rows of its own and
  // the step's projections run on the many-row GEMMs (the prompt path: a fixed cost a step, then little per row).
  int step_rows = 0;
  int wide_from = 4;
  int prefill_chunk = 256;   // prompt rows per prefill call
  int threads = 16;          // loader threads
  // The DFlash 2 drafter (Muse-Glimmer-1.5-30B-assistant, a `DFlash2DraftModel` checkpoint); empty = none.
  std::string drafter_dir;
  int drafter_dense_bytes = 4;  // arch::DFlashOptions::dense_bytes: 1 int8, 2 bf16, 4 int4 by round-to-nearest at load
  int seg_rows = 8;             // rows of one verify (the fed token + its drafts): 8 or 16
  double drafter_cut = 0.02;    // DFlashOptions::conf_cut
  // > 0: the drafter drafts a best-first tree of up to this many nodes (1..seg_rows - 1) instead of a chain, and a
  // verify's rows are that tree (DFlashOptions::tree). A tree row reads its ancestors only; the kept path's K / V rows
  // move to their slots after the accept.
  int drafter_tree = 0;
  int snapshots = 0;         // prefix-cache snapshots (each a copy of the sliding layers' KV rings, on the card)
  // A second card (a one-card fabric of its own): the layers from `split` on run there, with the head and the drafter;
  // a call's rows cross once through host memory and a prompt call is read by both cards at once, one call apart.
  // The same bits as one card. split 0 = half the layers.
  Fabric *fab2 = nullptr;
  int split = 0;
  // Two cards, a verify or a step: each layer's MLP runs on both cards at once, the layer's own card on the first
  // columns of the hidden width and the other on the last tp_far x 128 (it starts later: its input crosses first),
  // their two partial sums added. Costs VRAM (the MLP once more over the two cards). The sum's order differs from one
  // card's, so the bits can. 0 = off.
  int tp_far = 0;
  bool tp_wire16 = false;  // the other card's partial sum crosses as bf16 (half the bytes; one more rounding)
  bool quiet = false;
};

struct EngineStats {
  double load_seconds = 0.0;
  int64_t kv_bytes = 0;
  int64_t parameters = 0;
  int rows_max = 1;
  int layers = 0, local_layers = 0, global_layers = 0;
};

class EngineModel final : public core::StepModel {
 public:
  EngineModel(Fabric &fab, const std::string &model_dir, const EngineOptions &opts = {});
  ~EngineModel() override;

  const Config &config() const;
  const EngineStats &stats() const;

  // core::StepModel
  int slots() const override;
  int64_t capacity() const override;
  int64_t vocab() const override;
  int max_rows() const override;
  int step_rows_at(int sequences) const override;
  int seg_rows_max() const override;
  int prefill_chunk() const override;
  void begin(int slot) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;
  void step(const std::vector<int> &slots, const int32_t *tokens) override;
  void picks(int rows, int32_t *out) override;
  void logits(int rows, std::vector<float> &out) override;
  // Speculative decoding with the drafter: one sequence, chains or (EngineOptions::drafter_tree) trees.
  int draft_depth(int sequences) const override;
  int64_t kv_ahead(int depth) const override { return 1 + depth; }
  int64_t kv_fill_tokens() const override;  // the slot's position: the context it holds
  bool verifies_trees(std::span<const int>, std::span<const int>) const override;
  std::vector<int> draft_parents(int slot) const override;
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override;
  void verify(const std::vector<SpecSeg> &segs) override;
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override;
  // Image input: prompt ids from the vocabulary's end on name rows of the store (the server's image ids). Without a
  // store such an id is refused.
  void set_vision(arch::VisionStore *store);
  // Tier-2 spill (--kv-spill-dir). A record is a snapshot's whole sequence state: the sliding layers' rings and the
  // drafter's as the snapshot holds them, and the full-context layers' pages below its position, which the slot still
  // holds when the engine asks (a slot owns its KV, so there is no separate page image: kv_spill stays the default).
  bool spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err);
  bool spill_on() const override;
  uint64_t spill_model_tag() const override;
  void spill_clear() override;
  uint64_t snap_spill(int slot, int id) override;
  bool snap_restore_disk(int slot, uint64_t key) override;
  void spill_drop(uint64_t kv_key, uint64_t snap_key) override;
  bool spill_has(uint64_t key) const override;
  uint64_t spill_disk_bytes() const override;
  uint64_t spill_evictions() const override;
  size_t spill_record_bytes(int64_t pos) const;  // a record of a sequence at pos
  // The prefix cache. A sequence's state outside the global layers' KV pages is the sliding layers' rings, which
  // later tokens overwrite; a snapshot is a copy of them at a position.
  int snap_capacity() const override;
  int snap_save(int slot) override;
  void snap_restore(int slot, int id) override;
  void snap_free(int id) override;
  bool snap_live(int slot) const override;
  void resume(int slot) override;
  int snap_align() const override { return 64; }
  // Bytes of one snapshot at this prefill chunk (the rings of every sliding layer, K and V).
  static int64_t snapshot_bytes(const Config &c, int prefill_chunk);
  static int64_t slot_kv_bytes(const Config &c, int64_t context, int prefill_chunk);  // one slot's KV on the cards
  int64_t drafter_snapshot_bytes() const;  // a snapshot's drafter rings (0 without a drafter)
  size_t drafter_bytes() const;            // the drafter's weights, rings and scratch on the card

  int64_t position() const;
  int cards() const;        // 1, or 2 with EngineOptions::fab2
  int split_layer() const;  // the first layer of the second card (the layer count on one card)

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::arch::muse
