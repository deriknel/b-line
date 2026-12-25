// B-Line · Native multi-card Battlemage SYCL/ESIMD GPU Engine for inclusionAI/Ling-3.3-flash.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/common/gpu_sample.hpp"
#include "xenithium/arch/ling33/config.hpp"
#include "xenithium/arch/ling33/kernels_esimd.hpp"
#include "xenithium/arch/ling33/pack_loader.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::ling33 {

struct Ling33GpuOptions {
  int slots = 8;
  int64_t max_ctx = 32768;
  int max_rows = 16;
  int prefill_chunk = 512;
  bool kv_int4 = false;        // false = int8 latent KV (576 B/tok), true = int4 latent KV (288 B/tok)
  bool cpu_embed = true;       // pinned host embedding table (0 GiB VRAM)
  bool wire_i8 = true;         // WIRE_I8 per-32 INT8 P2P mailbox all-reduce (-46.9% PCIe bytes)
  bool kv_token_split = false;
  double vram_gib = 31.85;
  double reserve_gib = 1.50;
};

class Ling33GpuEngine final : public core::StepModel {
 public:
  Ling33GpuEngine(Fabric &fab, const model::Checkpoint &ck, const Config &cfg, const Ling33GpuOptions &opt);
  ~Ling33GpuEngine() noexcept override;

  Ling33GpuEngine(const Ling33GpuEngine &) = delete;
  Ling33GpuEngine &operator=(const Ling33GpuEngine &) = delete;

  // core::StepModel overrides
  int slots() const override { return opt_.slots; }
  int64_t capacity() const override { return opt_.max_ctx; }
  int64_t vocab() const override { return cfg_.vocab; }
  int max_rows() const override { return opt_.max_rows; }
  int prefill_chunk() const override { return opt_.prefill_chunk; }

  void begin(int slot) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;

  void step(const std::vector<int> &slots, const int32_t *tokens) override;
  void picks(int rows, int32_t *out) override;
  void logits(int rows, std::vector<float> &out) override;

  // On-device GPU sampling (TpGpuSampler: 256-bin/1-DMA + coupled Gumbel-max, zero full-vocab D2H copy!)
  bool device_sample() const override { return true; }
  bool sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) override;
  bool prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) override;

  // Explicit tree-verify declaration (Cookbook audit gate)
  bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const override {
    (void)slots, (void)rows;
    return true;
  }

  int64_t kv_pool_tokens() const override { return opt_.max_ctx * static_cast<int64_t>(opt_.slots); }
  int64_t kv_free_tokens() const override;
  int64_t kv_used_tokens() const;

  const Ling33PlacementPlan &placement_plan() const { return plan_; }
  const Ling33PackSummary &pack_summary() const { return summary_; }
  const Config &config() const { return cfg_; }
  const Ling33GpuOptions &options() const { return opt_; }

 private:
  struct Q8MatDev {
    int rows = 0;
    int cols = 0;
    int8_t *q8 = nullptr;
    float *sc = nullptr;
  };

  struct LayerDev {
    bool is_kda = true;
    bool is_moe = false;
    bool kda_dt_per_head = false;
    Ling33LayerFormat fmt{};

    float *input_norm = nullptr;
    float *post_norm = nullptr;

    // KDA weights (63 layers: no_kda_lora=true, proj_dim = 64 * 128 = 8192)
    Q8MatDev kda_q, kda_k, kda_v, kda_f, kda_g, kda_b, kda_o;
    float *kda_q_conv_w = nullptr;
    float *kda_k_conv_w = nullptr;
    float *kda_v_conv_w = nullptr;
    float *kda_a_log = nullptr;
    float *kda_dt_bias = nullptr;
    float *kda_o_norm = nullptr;

    // CSA MLA weights (9 layers: L7, 15, ..., 71)
    Q8MatDev csa_q_a, csa_q_b, csa_kv_a, csa_g, csa_dense;
    float *csa_q_a_norm = nullptr;
    float *csa_kv_a_norm = nullptr;
    bf16 *csa_w_kc = nullptr;  // [nh, qk_nope, kv_lora]
    bf16 *csa_w_vc = nullptr;  // [nh, kv_lora, v_head]

    // Dense MLP (L0..L3) or Shared Expert (L4..L71): gate+up fused [2*I, H] + down [H, I]
    Q8MatDev dense_gu, dense_dn;

    // Routed MoE (L4..L71): hot slice in VRAM, optional cold slice in pinned host RAM (4x B70)
    Q8MatDev router_w;
    float *router_bias = nullptr;
    int exp_begin = 0;
    int exp_hot_count = 0;
    int exp_cold_count = 0;

    uint32_t *gu_int4_pk = nullptr;
    uint16_t *gu_int4_sc = nullptr;
    uint32_t *dn_int4_pk = nullptr;
    uint16_t *dn_int4_sc = nullptr;

    uint16_t *gu_iq_soa16 = nullptr;
    uint16_t *dn_iq_soa16 = nullptr;

    // Optional Cold-Pinned-Host-RAM buffers (allocated via Fabric::alloc_host when 4x B70 spills cold experts)
    uint32_t *cold_gu_int4_pk_host = nullptr;
    uint16_t *cold_gu_int4_sc_host = nullptr;
    uint32_t *cold_dn_int4_pk_host = nullptr;
    uint16_t *cold_dn_int4_sc_host = nullptr;
    uint16_t *cold_gu_iq_host = nullptr;
    uint16_t *cold_dn_iq_host = nullptr;
  };

  struct RankState {
    int rank = 0;
    Ling33IqTablesDev iq_tables{};
    std::vector<LayerDev> layers;

    float *final_norm = nullptr;
    Q8MatDev lm_head_shard;  // [vocab_shard, hidden] — ALWAYS runs with stream_l2=false!
    int vocab_begin = 0;
    int vocab_shard = 0;

    // Device embedding table (only if !opt_.cpu_embed)
    bf16 *embed_dev = nullptr;

    // Per-layer KDA states (63 layers) and CSA MLA compressed KV pools (9 layers)
    std::vector<float *> kda_q_conv;
    std::vector<float *> kda_k_conv;
    std::vector<float *> kda_v_conv;
    std::vector<float *> kda_rec;
    std::vector<int8_t *> csa_kv_i8;
    std::vector<uint16_t *> csa_kv_sc;

    // Step activations & scratch
    bf16 *h_cur = nullptr;          // [max_rows, hidden]
    bf16 *h_norm = nullptr;         // [max_rows, hidden]
    bf16 *kda_out = nullptr;        // [max_rows, proj_dim]
    bf16 *q_buf = nullptr;          // [max_rows, proj_dim]
    bf16 *k_buf = nullptr;          // [max_rows, proj_dim]
    bf16 *v_buf = nullptr;          // [max_rows, proj_dim]
    bf16 *f_buf = nullptr;          // [max_rows, proj_dim]
    bf16 *g_buf = nullptr;          // [max_rows, proj_dim]
    bf16 *b_bf16 = nullptr;         // [max_rows, nh]
    float *b_f32 = nullptr;         // [max_rows, nh]
    bf16 *csa_q_lat = nullptr;      // [max_rows, q_lora_rank]
    bf16 *csa_q_b = nullptr;        // [max_rows, nh * (qk_nope + qk_rope)]
    bf16 *csa_q_abs = nullptr;      // [max_rows, nh * kv_lora_rank]
    bf16 *csa_q_pe = nullptr;       // [max_rows, nh * qk_rope]
    bf16 *csa_kv_all = nullptr;     // [max_rows, kv_lora_rank + qk_rope]
    bf16 *csa_kv_lat = nullptr;     // [max_rows, kv_lora_rank]
    bf16 *csa_k_pe = nullptr;       // [max_rows, qk_rope] (contiguous stride for multi-row!)
    bf16 *csa_ctx_lat = nullptr;    // [max_rows, nh * kv_lora_rank]
    bf16 *csa_ctx_v = nullptr;      // [max_rows, nh * v_head_dim]
    bf16 *csa_g = nullptr;          // [max_rows, nh]
    bf16 *mlp_gu = nullptr;         // [max_rows, 2 * max(dense_inter, shared_inter)]
    bf16 *mlp_act = nullptr;        // [max_rows, max(dense_inter, shared_inter)]
    bf16 *router_logits = nullptr;  // [max_rows, n_routed_experts]
    int32_t *topk_ids = nullptr;    // [max_rows, topk]
    float *topk_w = nullptr;        // [max_rows, topk]
    bf16 *moe_act = nullptr;        // [max_rows * topk, moe_inter]
    float *moe_part = nullptr;      // [max_rows, hidden]
    bf16 *logits_bf16 = nullptr;    // [max_rows, vocab_shard]
    float *logits_f32 = nullptr;    // [max_rows, vocab_shard]
    int32_t *slots_dev = nullptr;   // [max_rows]
    int32_t *pos_dev = nullptr;     // [max_rows]
    float *rope_cos_dev = nullptr;  // [max_rows, qk_rope_head_dim / 2]
    float *rope_sin_dev = nullptr;  // [max_rows, qk_rope_head_dim / 2]

    // WIRE_I8 P2P mailboxes (allocated via Fabric::alloc_mailbox for direct P2P or Fabric::alloc_host when host_staged)
    int8_t *wire_q8 = nullptr;      // [max_rows, hidden]
    uint16_t *wire_sc = nullptr;    // [max_rows, hidden / 32]
    const int8_t **peer_q8_dev = nullptr;
    const uint16_t **peer_sc_dev = nullptr;
  };

  void load_weights(const model::Checkpoint &ck);
  void upload_q8_from_f32(size_t r, const std::vector<float> &w_f32, int rows, int cols,
                          Q8MatDev &dst, int row_begin = 0, int row_count = -1);
  void upload_q8_linear(size_t r, const model::Checkpoint &ck, const std::string &prefix,
                        int rows, int cols, Q8MatDev &dst, bool raw_tensor = false,
                        int row_begin = 0, int row_count = -1);
  void upload_q8_gate_up(size_t r, const model::Checkpoint &ck,
                         const std::string &gate_prefix, const std::string &up_prefix,
                         int inter, int hidden, Q8MatDev &dst);
  void upload_f32_vec(size_t r, const model::Checkpoint &ck, const std::string &name,
                      size_t expected_n, float *&dst);
  void upload_bf16_vec(size_t r, const model::Checkpoint &ck, const std::string &name,
                       size_t expected_n, bf16 *&dst);
  void allreduce_moe_wire_i8(int rows);
  void run_forward_rows(const std::vector<int> &slots, const int32_t *tokens, int rows);
  void compute_logits_and_picks(int rows);

  Fabric &fab_;
  Config cfg_;
  Ling33GpuOptions opt_;
  Ling33PackSummary summary_;
  Ling33PlacementPlan plan_;

  int tp_ = 1;
  std::vector<RankState> ranks_;

  // Pinned host embedding table (CPU_EMBED=1 -> 0 GiB VRAM!)
  uint16_t *embed_host_bf16_ = nullptr;
  uint16_t *embed_stage_host_ = nullptr;  // [max_rows, hidden] pinned staging

  // Slot sequence positions & last-step outputs
  std::vector<int32_t> slot_pos_;
  int last_rows_ = 0;
  std::vector<int32_t> last_picks_;
  int32_t last_prefill_pick_ = 0;

  // Shared on-device GPU sampler (256-bin / 1-DMA + coupled Gumbel-max)
  TpGpuSampler sampler_;
};

}  // namespace xenithium::arch::ling33
