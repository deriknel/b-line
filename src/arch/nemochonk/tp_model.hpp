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
} // namespace sycl

namespace xenithium::arch::nemochonk {
class PixtralVisionStore;
}

namespace xenithium::engram_graft {
class GraftLayer;
}

namespace xenithium::nemochonk {

struct TpConfig {
  std::string dir;
  int tp = 2;
  int context = 16384;
  int snapshots = 0;
  bool graphs = false;
  std::string mtp;
  int mtp_depth = 0;
  arch::nemochonk::KvMode kv = arch::nemochonk::KvMode::int8_v4;
  int chunk = 0;
  int slots = 1;
  int64_t kv_pool_tokens = 0;     // > 0: the slots share this many KV tokens; 0: context tokens each
  bool copy_lookup = false;
  double vram_reserve_gib = 0.5;  // kept free per card when the prompt batch is sized
  double card0_later_gib = 0.0;   // loads on card 0 after the model (the vision tower and its scratch)
  // Optional 5-layer dense DBlaze-2 / DFlash-2 drafter
  std::string dflash_dir;
  int dflash_depth = 0;          // 0 = checkpoint block_size - 1, or 1..15
  int dflash_dense_bytes = 1;    // 1 = int8, 2 = bf16, 4 = int4
  double dflash_cut = 0.02;      // confidence cut (0 = disabled)
  bool dflash_cut_explicit = false; // true when caller explicitly set --drafter-cut / XEN_DRAFTER_CUT
  int dflash_defer = 64;         // deferred context rows
  int dflash_tree = 0;           // > 0: DFlash-2 tree budget (0 = chain)
  int dflash_tree_wide = 0;      // single-stream wide tree node budget (1..15)
  std::string dflash_tree_noise = "auto";
};

class TpStepModel : public core::StepModel {
public:
  virtual void set_vision_store(const arch::nemochonk::PixtralVisionStore *store) = 0;
  virtual void set_engram_graft(engram_graft::GraftLayer *graft) = 0;
  virtual sycl::queue *card0_queue() = 0;
  virtual std::vector<sycl::queue *> card_queues() = 0;
  virtual void set_engram_graft_spill_key(const std::string &adapter_sha256, float alpha, float tau) = 0;
  virtual bool spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) = 0;
  virtual uint64_t spill_cap_bytes() const = 0;
  virtual size_t spill_record_bytes(int64_t tokens) const = 0;
  virtual void set_depth(int depth) = 0;
  virtual double draft_seconds() const = 0;
  virtual bool has_dflash() const = 0;
  virtual double dflash_draft_ms() const = 0;
  virtual int dflash_passes() const = 0;
  // Teacher-forcing hidden-state capture for DBlaze-2 training (5 post-block stream-mean taps + final head input xn)
  virtual void capture_enable(bool on) = 0;
  virtual bool capture_enabled() const = 0;
  virtual int capture_chunk() const = 0;
  virtual void capture_take(int rows, std::vector<uint16_t> &taps, std::vector<uint16_t> &head_input,
                            std::vector<int32_t> *picks, std::vector<float> *top1_logp) = 0;
};

std::unique_ptr<TpStepModel> make_tp_model(const TpConfig &cfg);

} // namespace xenithium::nemochonk
