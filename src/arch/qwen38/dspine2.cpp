// B-Line v1.5.7 · Qwen4 (qwen38) opt-in DSpine2 zero-KV drafter adapter implementation.
#include "xenithium/arch/qwen38/dspine2.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "xenithium/kernels/drafter/dspine2.hpp"

namespace xenithium::arch::qwen38 {

Qwen38DSpine2::Qwen38DSpine2(xenithium::Fabric &fab, const std::string &dir, int slots, int num_target_layers)
    : fab_(fab), dir_(dir), nc_(static_cast<int>(fab.size())), slots_(std::max(1, slots)) {
  const auto info = arch::dspine2::detect_dspine2_dir(dir);
  if (!info.is_dspine2) {
    throw std::invalid_argument("qwen38 dspine2: directory does not declare a DSpine2 architecture: " + dir);
  }
  cfg_ = info.cfg;
  vram_ = arch::dspine2::compute_vram_accounting(cfg_, slots_);

  if (num_target_layers > kMaxTrackedTargetLayers) {
    throw std::invalid_argument("qwen38 dspine2: target layer count exceeds kMaxTrackedTargetLayers (64)");
  }
  eager_gdn_mask_.assign(static_cast<size_t>(std::max(1, num_target_layers)), false);
  for (int l : cfg_.gdn_layer_map) {
    if (l < 0) continue;
    if (l >= num_target_layers || l >= kMaxTrackedTargetLayers) {
      throw std::invalid_argument("qwen38 dspine2: gdn_layer_map entry out of target range: " + std::to_string(l));
    }
    if (!eager_gdn_mask_[static_cast<size_t>(l)]) {
      eager_gdn_mask_[static_cast<size_t>(l)] = true;
      eager_gdn_layers_.push_back(l);
    }
  }
  std::sort(eager_gdn_layers_.begin(), eager_gdn_layers_.end());

  slot_states_.resize(static_cast<size_t>(slots_));
  for (auto &st : slot_states_) st.init(cfg_);

  // Align each slot's persistent state slab to 256 bytes (~58 KiB/slot; 0 draft KV ring).
  const size_t raw_b = std::max<size_t>(cfg_.persistent_slot_bytes(), slot_states_[0].byte_size());
  slot_state_bytes_ = (raw_b + 255u) & ~size_t{255u};

  seg_pre_pin_ = static_cast<int32_t *>(fab_.alloc_host(std::max<size_t>(kSegWordsCount * sizeof(int32_t), 4096u)));
  std::memset(seg_pre_pin_, 0, kSegWordsCount * sizeof(int32_t));

  card_slot_slab_.assign(static_cast<size_t>(nc_), nullptr);
  seg_pre_dev_.assign(static_cast<size_t>(nc_), nullptr);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    card_slot_slab_[static_cast<size_t>(c)] = fab_.alloc(static_cast<size_t>(c), slot_state_bytes_ * static_cast<size_t>(slots_));
    q.memset(card_slot_slab_[static_cast<size_t>(c)], 0, slot_state_bytes_ * static_cast<size_t>(slots_));
    seg_pre_dev_[static_cast<size_t>(c)] = static_cast<int32_t *>(fab_.alloc(static_cast<size_t>(c), kSegWordsCount * sizeof(int32_t)));
    q.memset(seg_pre_dev_[static_cast<size_t>(c)], 0, kSegWordsCount * sizeof(int32_t));
    q.wait();
  }

  std::fprintf(stderr,
               "qwen38: DSpine2 zero-KV drafter attached (%s, %zu B/slot, %.2f MiB @ %d slots, %.1f MiB VRAM saved vs DFlash2, %zu eager GDN layers)\n",
               cfg_.architecture.c_str(),
               slot_state_bytes_,
               static_cast<double>(slot_state_bytes_ * static_cast<size_t>(slots_)) / (1024.0 * 1024.0),
               slots_,
               static_cast<double>(-vram_.net_delta_bytes) / (1024.0 * 1024.0),
               eager_gdn_layers_.size());
}

Qwen38DSpine2::~Qwen38DSpine2() {
  for (void *p : card_slot_slab_) {
    if (p) fab_.release(p);
  }
  for (int32_t *p : seg_pre_dev_) {
    if (p) fab_.release(p);
  }
  if (seg_pre_pin_) fab_.release(seg_pre_pin_);
}

bool Qwen38DSpine2::is_eager_gdn_layer(int target_layer) const {
  return target_layer >= 0 && static_cast<size_t>(target_layer) < eager_gdn_mask_.size() &&
         eager_gdn_mask_[static_cast<size_t>(target_layer)];
}

void Qwen38DSpine2::reset_slot(int slot) {
  if (slot < 0 || slot >= slots_) return;
  slot_states_[static_cast<size_t>(slot)].reset();
  const size_t off = static_cast<size_t>(slot) * slot_state_bytes_;
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    q.memset(static_cast<uint8_t *>(card_slot_slab_[static_cast<size_t>(c)]) + off, 0, slot_state_bytes_);
    q.wait();
  }
}

std::vector<std::pair<void *, size_t>> Qwen38DSpine2::snap_pieces(int c, int slot) const {
  if (c < 0 || c >= nc_ || slot < 0 || slot >= slots_) return {};
  uint8_t *base = static_cast<uint8_t *>(card_slot_slab_[static_cast<size_t>(c)]);
  return {{base + static_cast<size_t>(slot) * slot_state_bytes_, slot_state_bytes_}};
}

void Qwen38DSpine2::prepare_precommitted_seg_records(const int32_t *base_seg_words,
                                                     int num_segs,
                                                     const bool *seg_precommitted_flags) {
  std::memcpy(seg_pre_pin_, base_seg_words, kSegWordsCount * sizeof(int32_t));
  for (int i = 0; i < num_segs; ++i) {
    if (seg_precommitted_flags && seg_precommitted_flags[i]) {
      int32_t *w = seg_pre_pin_ + i * kernels::kSegRec;
      w[kernels::kSegAccept] = 0;
      kernels::rec_word_set(w, kernels::kSegPath, kernels::kSegPathHi, 0ull);
    }
  }
}

void Qwen38DSpine2::upload_precommitted_seg_records(int c) {
  fab_.compute(c).memcpy(seg_pre_dev_[static_cast<size_t>(c)], seg_pre_pin_, kSegWordsCount * sizeof(int32_t));
}

void Qwen38DSpine2::on_target_commit(int slot, int accept_rows, int gdn_par,
                                     const std::function<void(int)> &mark_precommitted) {
  if (!eager_commit_fn_ || eager_gdn_layers_.empty() || accept_rows <= 0 || slot < 0 || slot >= slots_) return;
  bool all_ok = true;
  for (int l : eager_gdn_layers_) {
    if (!eager_commit_fn_(slot, l, accept_rows, gdn_par)) all_ok = false;
  }
  if (all_ok && mark_precommitted) {
    for (int l : eager_gdn_layers_) mark_precommitted(l);
  }
}

// Retain all DSpine2 BMG ESIMD kernel wrappers in device AOT link for payload & spill verification.
const void *const *dspine2_kernel_table(size_t *count) {
  static const void *const kDSpine2KernelAnchors[] = {
    reinterpret_cast<const void *>(&kernels::dspine2::entry_aux_dual_norm),
    reinterpret_cast<const void *>(&kernels::dspine2::slot_init_ctx0),
    reinterpret_cast<const void *>(&kernels::dspine2::conv2_prep_steer),
    reinterpret_cast<const void *>(&kernels::dspine2::conv2_finish_norm),
    reinterpret_cast<const void *>(&kernels::dspine2::clsm_qsa_qkv_prep),
    reinterpret_cast<const void *>(&kernels::dspine2::clsm_qsa_splitk_indirect),
    reinterpret_cast<const void *>(&kernels::dspine2::clsm_qsa_combine_blk7_sink_gate),
    reinterpret_cast<const void *>(&kernels::dspine2::clsm_gdn_conv4_prep),
    reinterpret_cast<const void *>(&kernels::dspine2::clsm_gdn_state_wy7_norm),
    reinterpret_cast<const void *>(&kernels::dspine2::clsm_gdn_gate_add),
    reinterpret_cast<const void *>(&kernels::dspine2::gdn_replay_commit_only),
    reinterpret_cast<const void *>(&kernels::dspine2::sdcb_gather_dot_2d),
    reinterpret_cast<const void *>(&kernels::dspine2::sdcb_core_dyn_softmax),
    reinterpret_cast<const void *>(&kernels::dspine2::sdcb_weighted_gather_acc),
    reinterpret_cast<const void *>(&kernels::dspine2::sdcb_qsp_spine7_fused),
    reinterpret_cast<const void *>(&kernels::dspine2::sdcb_writeback_ctx_norm),
    reinterpret_cast<const void *>(&kernels::dspine2::tail_triple_norm),
    reinterpret_cast<const void *>(&kernels::dspine2::tail_pfx_attn),
    reinterpret_cast<const void *>(&kernels::dspine2::tail_cand_coupled_sample),
  };
  if (count) *count = sizeof(kDSpine2KernelAnchors) / sizeof(kDSpine2KernelAnchors[0]);
  return kDSpine2KernelAnchors;
}

}  // namespace xenithium::arch::qwen38
