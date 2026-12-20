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

struct EngineOptions {
  int64_t context = 8192;    // KV rows: the 13 global layers hold context rows, the 39 sliding layers a 2048 ring
  int prefill_chunk = 256;   // prompt rows per prefill call
  int threads = 16;          // loader threads
  int snapshots = 0;         // prefix-cache snapshots (each a copy of the sliding layers' KV rings, on the card)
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
  int slots() const override { return 1; }
  int64_t capacity() const override;
  int64_t vocab() const override;
  int max_rows() const override { return 1; }
  int prefill_chunk() const override;
  void begin(int slot) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;
  void step(const std::vector<int> &slots, const int32_t *tokens) override;
  void picks(int rows, int32_t *out) override;
  void logits(int rows, std::vector<float> &out) override;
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

  int64_t position() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::arch::muse
