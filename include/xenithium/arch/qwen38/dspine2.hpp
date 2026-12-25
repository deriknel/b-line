// B-Line v1.5.7 · Qwen4 (qwen38) opt-in DSpine2 zero-KV drafter adapter.
//
// Activated ONLY when `ModelOptions::dflash_dir` points to a checkpoint whose
// config.json declares `"Qwen4DSpine2DraftModel"` (or `"BLineDBlazeV4DraftModel"`).
// Existing DFlash2 / DBlaze / MTP checkpoints remain 100% untouched on `dflash_`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/arch/common/dspine2/config.hpp"
#include "xenithium/arch/common/dspine2/engine.hpp"
#include "xenithium/arch/common/dspine2/target_adapter.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::qwen38 {

class Qwen38DSpine2 {
 public:
  static constexpr int kMaxTrackedTargetLayers = 64;
  using EagerGdnCommitFn = std::function<bool(int slot, int target_layer, int accept_rows, int gdn_par)>;

  Qwen38DSpine2(xenithium::Fabric &fab, const std::string &dir, int slots, int num_target_layers);
  ~Qwen38DSpine2();

  Qwen38DSpine2(const Qwen38DSpine2 &) = delete;
  Qwen38DSpine2 &operator=(const Qwen38DSpine2 &) = delete;

  const arch::dspine2::DSpine2Config &config() const { return cfg_; }
  const arch::dspine2::DSpine2VramAccounting &vram() const { return vram_; }
  const std::string &dir() const { return dir_; }

  // Returns true iff target layer `l` is one of DSpine2's eager-committed GDN layers (e.g. L34, L38).
  bool is_eager_gdn_layer(int target_layer) const;
  const std::vector<int> &eager_gdn_layers() const { return eager_gdn_layers_; }

  // Reset per-slot persistent state (~58 KiB/slot) on begin_sequence / prefix miss.
  void reset_slot(int slot);

  // Prefix-cache integration: exposes the slot's ~58 KiB persistent state buffer on card `c`.
  std::vector<std::pair<void *, size_t>> snap_pieces(int c, int slot) const;

  // Prepare the per-step zero-accept segment record buffer for eager-committed GDN layers
  // so `gdn_decode` skips double-replaying layers whose committed state S was already
  // advanced during `commit_batch`.
  void prepare_precommitted_seg_records(const int32_t *base_seg_words,
                                        int num_segs,
                                        const bool *seg_precommitted_flags);
  void upload_precommitted_seg_records(int c);
  const int32_t *seg_pre_dev(int c) const { return seg_pre_dev_[static_cast<size_t>(c)]; }

  // Bind/invoke the eager 2-layer GDN commit executor (called from Model::commit_batch).
  // `mark_precommitted(layer)` is invoked ONLY for layers whose committed S state was eagerly advanced.
  void set_eager_gdn_commit_fn(EagerGdnCommitFn fn) { eager_commit_fn_ = std::move(fn); }
  bool has_eager_gdn_commit_fn() const { return static_cast<bool>(eager_commit_fn_); }
  void on_target_commit(int slot, int accept_rows, int gdn_par, const std::function<void(int)> &mark_precommitted);

  // Host-side state mirror for boundary shift-ring & snapshot verification.
  arch::dspine2::DSpine2SlotSnapshot &slot_state(int slot) { return slot_states_[static_cast<size_t>(slot)]; }
  const arch::dspine2::DSpine2SlotSnapshot &slot_state(int slot) const { return slot_states_[static_cast<size_t>(slot)]; }

 private:
  xenithium::Fabric &fab_;
  std::string dir_;
  int nc_ = 1;
  int slots_ = 1;
  arch::dspine2::DSpine2Config cfg_;
  arch::dspine2::DSpine2VramAccounting vram_;
  std::vector<int> eager_gdn_layers_;
  std::vector<bool> eager_gdn_mask_;

  // Per-card persistent slot state slab [slots * slot_state_bytes] (~58 KiB/slot, zero draft KV!).
  size_t slot_state_bytes_ = 0;
  std::vector<void *> card_slot_slab_;

  // Tiny precommitted segment record copy (kMaxSegs * kSegRec * 4 B) so gdn_core.hpp stays untouched.
  static constexpr size_t kSegWordsCount = static_cast<size_t>(kernels::kMaxSegs) * static_cast<size_t>(kernels::kSegRec);
  int32_t *seg_pre_pin_ = nullptr;
  std::vector<int32_t *> seg_pre_dev_;

  EagerGdnCommitFn eager_commit_fn_;
  std::vector<arch::dspine2::DSpine2SlotSnapshot> slot_states_;
};

const void *const *dspine2_kernel_table(size_t *count);

}  // namespace xenithium::arch::qwen38
