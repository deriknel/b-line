// B-Line · Native multi-card Battlemage SYCL/ESIMD GPU Engine for inclusionAI/Ling-3.3-flash.
#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "xenithium/arch/common/gpu_sample.hpp"
#include "xenithium/arch/ling33/config.hpp"
#include "xenithium/arch/ling33/kernels_esimd.hpp"
#include "xenithium/arch/ling33/pack_loader.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/kv_spill.hpp"
#include "xenithium/rt/bcs_cold_stream.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::ling33 {

// Optional virtual-token vision embedding lookup hook (for --vision 1 / --vision-cpu 1).
class Ling33VisionHook {
 public:
  virtual ~Ling33VisionHook() = default;
  virtual bool lookup_embedding(int32_t token_id, uint16_t *out_bf16_hidden) const = 0;
};

struct Ling33GpuOptions {
  int slots = 8;
  int64_t max_ctx = 32768;
  int max_rows = 16;
  int prefill_chunk = 64;      // batched prefill chunk size (1..64 rows per chunk)
  bool kv_int4 = false;        // false = int8 latent KV (576 B/tok), true = int4 latent KV (288 B/tok)
  bool cpu_embed = true;       // pinned host embedding table (0 GiB VRAM)
  bool wire_i8 = true;         // WIRE_I8 per-32 INT8 P2P mailbox all-reduce (-46.9% PCIe bytes)
  bool bcs_pf_on = true;       // C09: dedicated BCS DMA copy_batch peer-exchange during chunked prefill
  bool graphs = true;          // persistent SYCL decode command-graph capture (--graphs 1 / XEN_LING33_GRAPHS)
  bool copy_lookup = false;    // C13: zero-VRAM lossless context copy lookup (--copy-lookup 1 / XEN_LING33_COPY_LOOKUP)
  int copy_lookup_rows = 8;    // bounded KDA verify tape rows (1..16, lazily allocated ONLY when verify() runs)
  bool prefix_cache = true;    // C12: host-RAM prefix cache snapshots (KDA recurrent + conv1d states)
  double prefix_cache_gib = 8.0;
  bool kv_token_split = false;
  double vram_gib = 31.85;
  double reserve_gib = 1.50;
  bool release_weight_page_cache = false;  // --release-weight-page-cache 1 (evicts GPU-loaded shards; skips mmap/open fds)
};

class Ling33GpuEngine final : public core::StepModel {
 public:
  Ling33GpuEngine(Fabric &fab, const model::Checkpoint &ck, const Config &cfg, const Ling33GpuOptions &opt);
  ~Ling33GpuEngine() noexcept override;

  Ling33GpuEngine(const Ling33GpuEngine &) = delete;
  Ling33GpuEngine &operator=(const Ling33GpuEngine &) = delete;

  void set_vision_hook(const Ling33VisionHook *hook) { vision_hook_ = hook; }

  // core::StepModel overrides
  int slots() const override { return opt_.slots; }
  int64_t capacity() const override { return opt_.max_ctx; }
  int64_t vocab() const override { return cfg_.vocab; }
  int max_rows() const override { return opt_.max_rows; }
  int seg_rows_max() const override { return spec_tape_rows_; }
  int lookup_seg_rows_max() const override { return opt_.copy_lookup ? spec_tape_rows_ : 0; }
  int prefill_chunk() const override { return max_pf_rows_; }

  void begin(int slot) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;

  void step(const std::vector<int> &slots, const int32_t *tokens) override;
  void picks(int rows, int32_t *out) override;
  void logits(int rows, std::vector<float> &out) override;

  // C08 / C13: Speculative / Copy-Lookup Verify (KDA verify tape + binned MoE + Split-K CSA) & Accept Commit
  void verify(const std::vector<SpecSeg> &segs) override;
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override;

  // On-device GPU sampling (TpGpuSampler: 256-bin/1-DMA + coupled Gumbel-max, zero full-vocab D2H copy!)
  bool device_sample() const override { return true; }
  bool sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) override;
  bool prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) override;

  bool step_recorded() const override { return last_step_recorded_; }

  // C01: Explicit tree-verify guard (linear chains verified via KDA tape + causal CSA; non-chain trees wait for Phase 4 DBlaze-Ling33).
  bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const override {
    (void)slots, (void)rows;
    return false;
  }

  int64_t kv_pool_tokens() const override { return opt_.max_ctx * static_cast<int64_t>(opt_.slots); }
  int64_t kv_free_tokens() const override;
  int64_t kv_used_tokens() const;

  // C12: Prefix Cache (Host-RAM KDA state snapshots + CSA KV page fork/trim)
  int snap_capacity() const override { return snap_cap_; }
  int snap_save(int slot) override;
  void snap_restore(int slot, int id) override;
  void snap_fork(int dst, int src, int id) override;
  void snap_free(int id) override;
  bool snap_live(int slot) const override;
  void resume(int slot) override;
  void kv_trim(int slot, int64_t tokens) override;
  int64_t kv_held_tokens(int slot) const override;

  // C12: Tier-2 Persistent NVMe / Host-RAM KV Spillover (PR #82 model::KvSpill)
  bool spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err);
  uint64_t spill_cap_bytes() const { return spill_.cap_bytes(); }
  uint64_t spill_record_bytes(int64_t tokens) const;

  bool spill_on() const override { return spill_.is_open(); }
  bool spill_ephemeral() const override { return false; }
  uint64_t spill_model_tag() const override;
  void spill_clear() override;
  uint64_t snap_spill(int slot, int id) override;
  uint64_t kv_spill(int slot, int64_t tokens) override;
  uint64_t kv_spill_for(int slot, int64_t tokens, uint64_t snap_key) override;
  bool kv_restore(int slot, uint64_t key, int64_t tokens) override;
  bool snap_restore_disk(int slot, uint64_t key) override;
  void spill_drop(uint64_t kv_key, uint64_t snap_key) override;
  bool spill_has(uint64_t key) const override { return spill_.is_open() && spill_.has(key); }
  uint64_t spill_disk_bytes() const override { return spill_.is_open() ? spill_.stats().bytes : 0; }
  uint64_t spill_evictions() const override { return spill_.is_open() ? spill_.stats().evictions : 0; }

  const Ling33PlacementPlan &placement_plan() const { return plan_; }
  const Ling33PackSummary &pack_summary() const { return summary_; }
  const Config &config() const { return cfg_; }
  const Ling33GpuOptions &options() const { return opt_; }

 private:
  using ExecGraph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;

  struct DecodeGraphSet {
    std::unique_ptr<ExecGraph> full_graph;
    std::unique_ptr<ExecGraph> dense_prefix;
    std::vector<std::unique_ptr<ExecGraph>> moe_local;   // [layers]
    std::vector<std::unique_ptr<ExecGraph>> wire_reduce; // [layers]
    std::unique_ptr<ExecGraph> head_graph;
  };

  struct SnapRec {
    bool used = false;
    int32_t pos = 0;
    std::vector<uint8_t> kda_blob;  // packed KDA q_conv + k_conv + v_conv + rec for all 63 KDA layers
  };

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
    std::unordered_map<int, DecodeGraphSet> decode_graphs;

    float *final_norm = nullptr;
    Q8MatDev lm_head_shard;  // [vocab_shard, hidden] — ALWAYS runs with stream_l2=false!
    int vocab_begin = 0;
    int vocab_shard = 0;

    bf16 *embed_dev = nullptr;

    // Per-layer KDA states (63 layers) and CSA MLA compressed KV pools (9 layers)
    std::vector<float *> kda_q_conv;
    std::vector<float *> kda_k_conv;
    std::vector<float *> kda_v_conv;
    std::vector<float *> kda_rec;
    std::vector<int8_t *> csa_kv_i8;
    std::vector<uint16_t *> csa_kv_sc;

    // C08: Lazily allocated KDA verify tape buffers (`spec_ssm_log`, allocated ONLY when verify() runs)
    std::vector<float *> kda_q_conv_tape;
    std::vector<float *> kda_k_conv_tape;
    std::vector<float *> kda_v_conv_tape;
    std::vector<float *> kda_rec_tape;
    int32_t *parent_dev = nullptr;

    // C06: PR #89 Split-K CSA MLA decode scratch (`kFaSplitHi = 64`)
    float *d_attn_split = nullptr;  // [max_rows, nh, kFaSplitHi, 512]
    float *part_m = nullptr;        // [max_rows, nh, kFaSplitHi]
    float *part_l = nullptr;        // [max_rows, nh, kFaSplitHi]

    // C07: Cross-row expert-dedup binning scratch
    Ling33ExpertBins *bins_dev = nullptr;

    // Batched step/prefill activations & scratch
    bf16 *h_cur = nullptr;
    bf16 *h_norm = nullptr;
    bf16 *h_norm_rot = nullptr;  // allocated ONLY when cfg_.hadamard_block > 0
    bf16 *kda_out = nullptr;
    bf16 *q_buf = nullptr;
    bf16 *k_buf = nullptr;
    bf16 *v_buf = nullptr;
    bf16 *f_buf = nullptr;
    bf16 *g_buf = nullptr;
    bf16 *b_bf16 = nullptr;
    float *b_f32 = nullptr;
    bf16 *csa_q_lat = nullptr;
    bf16 *csa_q_b = nullptr;
    bf16 *csa_q_abs = nullptr;
    bf16 *csa_q_pe = nullptr;
    bf16 *csa_kv_all = nullptr;
    bf16 *csa_kv_lat = nullptr;
    bf16 *csa_k_pe = nullptr;
    bf16 *csa_ctx_lat = nullptr;
    bf16 *csa_ctx_v = nullptr;
    bf16 *csa_g = nullptr;
    bf16 *mlp_gu = nullptr;
    bf16 *mlp_act = nullptr;
    bf16 *router_logits = nullptr;
    int32_t *topk_ids = nullptr;
    float *topk_w = nullptr;
    bf16 *moe_act = nullptr;
    float *moe_part = nullptr;
    bf16 *logits_bf16 = nullptr;
    float *logits_f32 = nullptr;
    int32_t *slots_dev = nullptr;
    int32_t *pos_dev = nullptr;
    float *rope_cos_dev = nullptr;
    float *rope_sin_dev = nullptr;

    // WIRE_I8 P2P mailboxes + C09 BCS prefill local receive staging
    int8_t *wire_q8 = nullptr;
    uint16_t *wire_sc = nullptr;
    const int8_t **peer_q8_dev = nullptr;
    const uint16_t **peer_sc_dev = nullptr;
    int8_t *wire_rx_q8 = nullptr;
    uint16_t *wire_rx_sc = nullptr;
    const int8_t **peer_rx_q8_dev = nullptr;
    const uint16_t **peer_rx_sc_dev = nullptr;

    // Double-buffered Level-Zero BCS PCIe cold-expert prefill streamer (PORTING-COOKBOOK §B.7 #4, direct SOA-16!)
    rt::BcsColdExpertStreamer pf_streamer;
    sycl::event pf_moe_ev[2];
    bool pf_moe_valid[2] = {false, false};
    int32_t *pf_topk_ids_host = nullptr;
    int32_t *pf_rk_slot_host[2] = {nullptr, nullptr};
    int32_t *pf_rk_slot_dev[2] = {nullptr, nullptr};
    std::vector<rt::ColdExpertGroup> pf_groups;
    std::vector<int32_t> pf_group_ces;
    std::vector<rt::BcsCopySpan> pf_group_spans;
    std::vector<int32_t> pf_cold_cnt_tmp;
    std::vector<int32_t> pf_ce_to_slot_tmp;
  };

  void load_weights(const model::Checkpoint &ck);
  void ensure_spec_tape_allocated();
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
  void stage_embeddings_to_ranks(const int32_t *tokens, int rows);
  int choose_splitk_bucket(int max_pos) const;
  void enqueue_decode_layer_local(int r, int l, int rows, int split_k, bool spec_tape_mode, int spec_slot);
  void enqueue_head_rows(int r, int rows, int row_offset);
  void allreduce_moe_wire_i8(int rows, bool use_bcs_pf);
  void run_decode_eager(int rows, int split_k);
  bool run_decode_graphed(int rows, int split_k);
  void run_prefill_chunk(int slot, const int32_t *tokens, int chunk);
  void finalize_picks(int rows);
  size_t kda_slot_state_bytes() const;
  void pack_kda_slot_to_host(int slot, std::vector<uint8_t> &blob);
  void unpack_kda_slot_from_host(int slot, const uint8_t *blob, size_t bytes);

  Fabric &fab_;
  Config cfg_;
  Ling33GpuOptions opt_;
  Ling33PackSummary summary_;
  Ling33PlacementPlan plan_;

  int tp_ = 1;
  int max_pf_rows_ = 64;
  int max_buf_rows_ = 64;
  int spec_tape_rows_ = 8;
  bool spec_tape_allocated_ = false;
  bool graphs_enabled_ = true;
  bool pf_pcie_stream_opt_ = false;
  bool pf_pcie_stream_active_ = false;
  int pf_stream_min_rows_ = 16;
  size_t pf_stream_slab_mb_ = 24;
  bool last_step_recorded_ = false;
  const Ling33VisionHook *vision_hook_ = nullptr;
  std::vector<RankState> ranks_;

  // Pinned host embedding table (CPU_EMBED=1 -> 0 GiB VRAM!)
  uint16_t *embed_host_bf16_ = nullptr;
  uint16_t *embed_stage_host_ = nullptr;

  std::vector<int32_t> slot_pos_;
  int last_rows_ = 0;
  std::vector<int32_t> last_picks_;
  int32_t last_prefill_pick_ = 0;

  // Last verify() tracking for accept()
  bool last_verify_pending_ = false;
  bool last_verify_tape_active_ = false;
  int last_verify_slot_ = -1;
  int last_verify_rows_ = 0;

  // C12: Prefix Cache + Tier-2 KvSpill
  int snap_cap_ = 0;
  std::vector<SnapRec> snaps_;
  model::KvSpill spill_;

  TpGpuSampler sampler_;
};

}  // namespace xenithium::arch::ling33
