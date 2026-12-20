// Xenithium · muse arch: the engine's B70 runtime for Muse-Glimmer-1.5-30B (text only, one card).
// Changed in 2026 by nxtlvltech: new file for the GPU/engine path (not upstream; see NOTICE, CHANGES.md).
//
// A core::StepModel for the server: the dense W4 ct_zp g32 pack loaded through the engine's DenseStore, every
// projection and the head on the engine's W4 XMX GEMMs (kernels::w4a16_gemm_rows / w4a16_gemm_pf), the gated GQA
// attention / norms / SwiGLU / softcap in src/arch/muse/engine_kernels.cpp. One card, one sequence, bf16 KV.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "xenithium/arch/muse/config.hpp"
#include "xenithium/core/batch_engine.hpp"

namespace xenithium {
class Fabric;
}

namespace xenithium::arch::muse {

class MuseVisionStore;

struct EngineOptions {
  int slots = 1;             // concurrent sequences (1..8; >1 requires TP1 or TP2 weight split XEN_MUSE_TP2_ROW=0)
  int64_t context = 8192;    // KV rows per slot: the 13 global layers hold context rows, the 39 sliding layers a 2048 ring
  int prefill_chunk = 1024;  // prompt rows per prefill call
  int threads = 16;          // loader threads
  bool quiet = false;
  std::string kv = "bf16";   // "bf16" or "int8": all 52 layers int8 K/V + one fp32 scale per token-head (TP1)
  // DFlash-2 drafter (Meta's `-assistant` checkpoint, a DFlash2DraftModel: 5 layers, block 16, taps [1,13,25,37,49]).
  std::string drafter_dir;   // checkpoint dir; empty = no drafter
  int drafter_depth = 15;    // most drafts per pass (1..15 for block 16)
  int drafter_tree = 0;      // > 0: a best-first tree of up to this many nodes instead of the chain (1..15)
  int drafter_tree_wide = 15;  // tree node budget for wide (16-row) blocks (1..31; >15 = wide 17..32 row verify)
  int draft_vocab = 0;       // trimmed drafter lm_head vocab K (0 = full target vocab; e.g. 32768 / 65536)
  double drafter_cut = 0.0;  // chain confidence cut (DFlashOptions::conf_cut; 0 = every draft)
  int drafter_dense_bytes = 1;  // drafter matrices: 1 = int8 per row, 2 = bf16, 4 = int4 RTN at load
  bool copy_lookup = false;
  // Prefix-cache snapshots (each a copy of one slot's sliding-layer KV rings and its drafter rings, on the cards).
  // Not with the TP2 row split.
  int snapshots = 0;     // lossless context copy lookup: enables long-span (up to 64-row) linear verify (zero extra VRAM)
};

struct EngineStats {
  double load_seconds = 0.0;
  int64_t kv_bytes = 0;       // the target's KV (global layers + the sliding ring), excludes the drafter
  int64_t drafter_bytes = 0;  // the DFlash-2 drafter's weights + rings + scratch on the card (0 = none)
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
  int max_rows() const override;       // 16..32 with the DFlash drafter, else slots()
  int step_rows_at(int sequences) const override;
  int seg_rows_max() const override;
  int lookup_seg_rows_max() const override;
  int prefill_chunk() const override;
  void begin(int slot) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;
  void step(const std::vector<int> &slots, const int32_t *tokens) override;
  void picks(int rows, int32_t *out) override;
  void logits(int rows, std::vector<float> &out) override;
  int cand_tiles() const override;
  void fetch_after_verify(int T) override;
  int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) override;
  // DFlash-2 speculative decoding (single sequence): the engine verifies 1..16 rows through verify(), reads their
  // picks/logits, then accept() commits the kept rows and drafts the next block.
  bool has_drafter() const;
  int draft_depth(int sequences) const override;
  int64_t kv_ahead(int depth) const override;
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override;
  void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) override;
  void verify(const std::vector<SpecSeg> &segs) override;
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override;
  std::vector<int> draft_parents(int slot) const override;
  bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const override;

  int64_t position() const;

  // The prefix cache. A sequence's state outside the full-context layers' KV pages is the sliding layers' rings, which
  // later tokens overwrite; a snapshot is a copy of a slot's rings (and its drafter rings) at a position. The pages
  // below a position are the slot's own, so a snapshot restores onto the slot that made it.
  int snap_capacity() const override;
  int snap_save(int slot) override;
  void snap_restore(int slot, int id) override;
  // A request that shares a cached prefix with a busy slot continues a copy of it on another slot: the snapshot's
  // rings and drafter rings, and the source slot's full-context pages below the snapshot's position.
  void snap_fork(int dst, int src, int id) override;
  void snap_free(int id) override;
  bool snap_live(int slot) const override;
  void resume(int slot) override;
  int snap_align() const override { return 64; }
  int64_t kv_fill_tokens() const override;  // the slots' positions: the context they hold
  // One snapshot's bytes over all cards for this KV kind ("bf16" / "int8" / "int4") and prefill chunk.
  static int64_t snapshot_bytes(const Config &c, int prefill_chunk, const std::string &kv, int slots, bool drafter);
  // Tier-2 spill (--kv-spill-dir). A record is a snapshot's whole sequence state: the rings, the drafter's rings and
  // the full-context layers' pages below its position (which the slot still holds when the engine asks).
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
  size_t spill_record_bytes(int64_t pos) const;

  // Multimodal vision embedding store (host RAM, 0 GPU VRAM; nullptr = text-only mode).
  void set_vision_store(MuseVisionStore *store);

  // Capture (`tools/muse-engine --capture-dir`): after prefill() / step() / verify() the last run's per-row
  // 5-tap features [rows][5*hidden] (the exact bf16 buffer the drafter reads) and the target's head input
  // (the post-final-norm xn the frozen lm_head consumes) [rows][hidden] can be read back to the host. The
  // drafter must be loaded (its feature buffers hold the taps); capture_enable(false) turns it off.
  void capture_enable(bool on);
  bool capture_enabled() const;
  void capture_take(int rows, std::vector<uint16_t> &taps, std::vector<uint16_t> &head_input);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::arch::muse
