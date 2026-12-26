#include "xenithium/arch/hy41/model.hpp"
#include "xenithium/core/ze_tree_builder.hpp"
#include "xenithium/model/kv_spill.hpp"
#include <deque>
#include <unordered_map>
#include <sys/sysinfo.h>
#include "xenithium/serve/backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>

#include <sycl/ext/oneapi/experimental/graph.hpp>

#include "kernels.hpp"
#include "xenithium/arch/common/gpu_sample.hpp"
#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"
#include "xenithium/arch/hy41/cold_fastpath.hpp"
#include "xenithium/arch/hy41/hy41_dfly21.hpp"
#include "xenithium/arch/hy41/adaptive_verify.hpp"
#include "xenithium/arch/hy41/sparse_verify_reuse.hpp"
#include "xenithium/arch/hy41/scratch_arena.hpp"
#include "xenithium/util/page_cache.hpp"
#include "xenithium/arch/hy41/hy41_moe_esimd.hpp"
#include "xenithium/kernels/hadamard.hpp"
#include "xenithium/arch/hy41/weights.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/hybrid_kv.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/bcs_cold_stream.hpp"
#include "xenithium/rt/dyn_expert_cache.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace xenithium::arch::hy41 {

namespace {

constexpr int kMaxP2pRows = 512;         // P2P ESIMD mailbox covers decode, verify AND full 512-row prefill chunks (~24 MiB/card)!
constexpr int kMaxBatchedJobs = 512;
constexpr int kHy41PfColdMaxJobs = 256;  // 256 x M=32 == 8192 <= pf_slot_rows (exact scratch bound)     // wave size for batched ESIMD XMX MoE (~36 MiB scratch/card, single-wave 512-tok prefill!)
constexpr int kSwaSafetySlots = 32;      // extra SWA ring slots so ZE-16 & BurstEdit M=32 rollback never clobbers live window
constexpr int kDflyLayers[5] = {25, 29, 33, 37, 41};

int dfly_layer_slot(int lid) {
  for (int i = 0; i < 5; ++i) {
    if (kDflyLayers[i] == lid) return i;
  }
  return -1;
}

bool env_flag_on(const char *name, bool def_val) {
  const char *v = std::getenv(name);
  if (!v || !*v) return def_val;
  return std::atoi(v) != 0;
}

size_t matrix_expert_bytes(Hy41MatrixFmt fmt, int rows, int cols, int int4_group) {
  if (!hy41_fmt_is_iq(fmt)) {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols / 2 + (cols / int4_group) * 2);
  }
  return static_cast<size_t>(rows) * static_cast<size_t>(cols / 256) * hy41_iq_block_bytes(hy41_to_iq_fmt(fmt));
}

// Lightweight first-N-row reader for target lm_head.weight (64 rows = 384 KiB, <1 ms) used to verify
// DFly2.1 Tier-B lm_head aliasing via live cosine >= 0.995 before aliasing Card-0 Q8_G32 VNNI lm_head.
std::vector<uint16_t> read_lm_head_ref_rows_bf16(const model::Checkpoint &ck, int vocab, int hidden, int max_rows = 64) {
  std::vector<uint16_t> out;
  const auto *ti = ck.find("lm_head.weight");
  if (!ti || ti->dtype_str != "BF16" || ti->shape.size() != 2 || ti->dim(0) != vocab || ti->dim(1) != hidden) return out;
  const int n_rows = std::min(max_rows, vocab);
  const size_t nbytes = static_cast<size_t>(n_rows) * static_cast<size_t>(hidden) * 2u;
  if (n_rows <= 0 || nbytes > ti->bytes) return out;
  const auto &sh = ck.shards().at(ti->shard);
  std::ifstream in(sh.path, std::ios::binary);
  if (!in) return out;
  out.resize(static_cast<size_t>(n_rows) * static_cast<size_t>(hidden));
  in.seekg(static_cast<std::streamoff>(ti->offset), std::ios::beg);
  in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(nbytes));
  if (!in) out.clear();
  return out;
}

int auto_hot_experts_per_layer(const Config &cfg, int tp, int slots, int max_ctx, int kv_mode,
                               size_t card_vram_bytes, double extra_reserve_gib, bool use_dense_i8,
                               const Hy41PackSummary &pack_fmts, int swa_ring_cap, int mr_batch = 512,
                               bool has_dfly = false, bool has_cpu_moe = true,
                               bool has_indexer = true, bool has_bulk_bcs = false) {
  // Single source of truth: compute exact CardScratch arena + persistent bytes from plan_hy41_scratch_arena!
  const int mr_plan = std::max({mr_batch, slots, kMaxP2pRows});
  const bool alias_enabled = env_flag_on("XEN_HY41_SCRATCH_ALIAS", true);
  const int tile_plan = resolve_hy41_scratch_tile(mr_plan, alias_enabled, "XEN_HY41_ATTN_TILE", 1024);
  const int logits_rows_est = std::min(mr_plan, std::max({32, slots * 8, kMaxP2pRows}));
  const int max_h = std::max(cfg.dsa_head_range(0, tp).count, cfg.swa_head_range(0, tp).count);
  const int max_groups_est = std::max(1, (max_ctx + 3) / 4);
  const int idx_q_tile_est = (max_groups_est <= 32768) ? 128 : 16;
  const bool shard_lm_est = (tp > 1) && (cfg.vocab % tp == 0);
  Hy41ScratchLayoutSpec sspec{};
  sspec.mr = mr_plan;
  sspec.attn_mr = tile_plan;
  sspec.dense_mr = tile_plan;
  sspec.logits_rows = logits_rows_est;
  sspec.tp = tp;
  sspec.max_h = max_h;
  sspec.hidden = cfg.hidden;
  sspec.q_lora_rank = cfg.q_lora_rank;
  sspec.qk_head_dim = cfg.qk_head_dim();
  sspec.v_head_dim = cfg.v_head_dim;
  sspec.kv_lora_rank = cfg.kv_lora_rank;
  sspec.dense_inter_local = cfg.dense_intermediate / tp;
  sspec.moe_hidden = cfg.moe_hidden;
  sspec.moe_inter = cfg.moe_intermediate;
  sspec.shared_inter_local = cfg.moe_intermediate / tp;
  sspec.n_routed_experts = cfg.n_routed_experts;
  sspec.topk = cfg.topk;
  sspec.lm_head_vpc = shard_lm_est ? (cfg.vocab / tp) : cfg.vocab;
  sspec.pf_slot_rows = std::max<size_t>(static_cast<size_t>(kMaxBatchedJobs) * 8u, 256u * 32u);
  sspec.max_groups = max_groups_est;
  sspec.idx_q_tile = idx_q_tile_est;
  sspec.p2p_max_rows = std::max(kMaxP2pRows, mr_batch);
  sspec.slots = slots;
  sspec.has_hadamard = (cfg.hadamard_block > 0);
  sspec.has_cpu_moe = has_cpu_moe;
  sspec.has_indexer = has_indexer;
  sspec.has_dfly = has_dfly;
  sspec.has_bulk_bcs = has_bulk_bcs;
  sspec.need_legacy_onednn_scratch = !use_dense_i8 || env_flag_on("XEN_HY41_MOE_PF_ONEDNN", false);
  sspec.alias_enabled = alias_enabled;
  const Hy41ScratchArenaPlan splan = plan_hy41_scratch_arena(sspec);
  const size_t logits_save_512 =
      (logits_rows_est < 512)
          ? static_cast<size_t>(512 - logits_rows_est) * static_cast<size_t>(sspec.lm_head_vpc) * 4u
          : 0u;
  const int e_local = cfg.expert_range(0, tp).count;
  const double kv_bpe = (model::hy41_dsa_kernel_kv_mode(kv_mode) == 1) ? 0.5625 : 1.0625;
  const size_t dsa_kv = static_cast<size_t>(cfg.n_dsa_layers()) * static_cast<size_t>(slots) *
                        static_cast<size_t>(max_ctx) *
                        static_cast<size_t>(static_cast<double>(cfg.kv_lora_rank + cfg.qk_rope_head_dim) * kv_bpe);
  const size_t idx_kv = static_cast<size_t>(cfg.n_dsa_layers()) * static_cast<size_t>(slots) *
                        static_cast<size_t>((max_ctx + 3) / 4) * 128u * 2u + size_t{48} * 1024 * 1024;
  const size_t swa_kv = static_cast<size_t>(cfg.n_swa_layers()) * static_cast<size_t>(slots) *
                        static_cast<size_t>(swa_ring_cap) * 576u * 2u + idx_kv;
  const size_t extra_res = static_cast<size_t>(std::max(0.0, extra_reserve_gib) * 1073741824.0);
  const Hy41DenseQuantMode dq_mode = use_dense_i8 ? parse_hy41_dense_quant_mode() : Hy41DenseQuantMode::q8;
  // Conservative (90%) LinearW dense VRAM savings so 1x/2x/3x auto-pack extra hot MoE experts safely!
  size_t dq_save_est = 0;
  if (dq_mode == Hy41DenseQuantMode::q6) {
    dq_save_est = static_cast<size_t>(0.90 * (0.21e9 + 0.90e9 / tp));
  } else if (dq_mode == Hy41DenseQuantMode::a) {
    dq_save_est = static_cast<size_t>(0.90 * (0.33e9 + 1.15e9 / tp));
  } else if (dq_mode == Hy41DenseQuantMode::b1) {
    dq_save_est = static_cast<size_t>(0.90 * (0.33e9 + 1.39e9 / tp));
  } else if (dq_mode == Hy41DenseQuantMode::c) {
    dq_save_est = static_cast<size_t>(0.90 * (0.35e9 + 1.92e9 / tp));
  } else if (dq_mode == Hy41DenseQuantMode::d_fq) {
    dq_save_est = static_cast<size_t>(0.90 * (0.31e9 + 0.30e9 / tp));
  }
  if (!pack_fmts.has_any_iq) {
    // Exact Wave 1E INT4-Main formula using exact planned CardScratch bytes above 550 MiB baseline!
    const size_t base_dense = use_dense_i8 ? static_cast<size_t>(1.55e9 + 6.30e9 / tp)
                                           : static_cast<size_t>(2.85e9 + 7.10e9 / tp);
    const size_t dense_est = (base_dense > dq_save_est) ? (base_dense - dq_save_est) : base_dense;
    const size_t base_res_i4 = (size_t{1792} * 1024 * 1024 > logits_save_512) ? (size_t{1792} * 1024 * 1024 - logits_save_512) : size_t{1280} * 1024 * 1024;
    const size_t extra_mr_scratch =
        (splan.total_scratch_bytes > size_t{550} * 1024 * 1024)
            ? (splan.total_scratch_bytes - size_t{550} * 1024 * 1024)
            : 0u;
    const size_t non_exp_est = dense_est + dsa_kv + swa_kv + extra_res + extra_mr_scratch + base_res_i4;
    const size_t usable =
        (card_vram_bytes > size_t{2} * 1024 * 1024 * 1024) ? (card_vram_bytes - size_t{1280} * 1024 * 1024) : card_vram_bytes;
    if (usable <= non_exp_est) return 0;
    const size_t avail_for_exp = usable - non_exp_est;
    const size_t bytes_per_e_all_layers =
        static_cast<size_t>(cfg.layers - cfg.first_k_dense_replace) *
        static_cast<size_t>(3 * cfg.moe_intermediate) *
        static_cast<size_t>(cfg.moe_hidden / 2 + (cfg.moe_hidden / cfg.moe_int4_group) * 2);
    const int fit = static_cast<int>(avail_for_exp / bytes_per_e_all_layers);
    return std::clamp(fit, 0, e_local);
  }
  size_t bytes_per_e_all_layers = 0;
  for (int lid = cfg.first_k_dense_replace; lid < cfg.layers; ++lid) {
    const auto &lf = pack_fmts.layers[static_cast<size_t>(lid - cfg.first_k_dense_replace)];
    bytes_per_e_all_layers += matrix_expert_bytes(lf.gu_fmt, 2 * cfg.moe_intermediate, cfg.moe_hidden, cfg.moe_int4_group);
    bytes_per_e_all_layers += matrix_expert_bytes(lf.dn_fmt, cfg.moe_hidden, cfg.moe_intermediate, cfg.moe_int4_group);
  }
  const size_t base_dense_iq = use_dense_i8 ? static_cast<size_t>(1.30e9 + 6.00e9 / tp)
                                            : static_cast<size_t>(2.85e9 + 7.10e9 / tp);
  const size_t dense_est = (base_dense_iq > dq_save_est) ? (base_dense_iq - dq_save_est) : base_dense_iq;
  // Exact CardScratch arena + persistent footprint + 64 MiB safety cushion (covers ~3.4 MiB job/ptr tables & alignment),
  // plus 896 MiB TP=1 NEO L0 residency headroom (prevents CSR::makeResident OOM) / 384 MiB TP>1.
  const size_t scratch_res = splan.total_scratch_bytes + size_t{64} * 1024 * 1024;
  const size_t non_exp_est = dense_est + dsa_kv + swa_kv + extra_res + scratch_res;
  const size_t neo_headroom = (tp == 1) ? (size_t{896} * 1024 * 1024) : (size_t{384} * 1024 * 1024);
  const size_t usable =
      (card_vram_bytes > size_t{2} * 1024 * 1024 * 1024) ? (card_vram_bytes - neo_headroom) : card_vram_bytes;
  if (usable <= non_exp_est || bytes_per_e_all_layers == 0) return 0;
  const size_t avail_for_exp = usable - non_exp_est;
  const int fit = static_cast<int>(avail_for_exp / bytes_per_e_all_layers);
  return std::clamp(fit, 0, e_local);
}

std::string resolve_dfly_dir(const std::string &model_dir, const std::string &explicit_dir) {
  namespace fs = std::filesystem;
  auto valid = [](const fs::path &p) -> bool {
    return fs::is_regular_file(p / "dfly21.safetensors") || fs::is_regular_file(p);
  };
  if (!explicit_dir.empty()) {
    if (valid(explicit_dir)) return explicit_dir;
    throw std::runtime_error("hy41: --drafter-model not found: " + explicit_dir);
  }
  const fs::path md(model_dir);
  const std::vector<fs::path> cands = {
      md / "DFly2.1",
      md.parent_path() / "DFly2.1",
      md.parent_path() / "dfly21",
  };
  for (const auto &c : cands) {
    if (fs::is_regular_file(c / "dfly21.safetensors")) return fs::canonical(c).string();
  }
  return {};
}

}  // namespace

struct CardScratch {
  sycl::queue *q = nullptr;
  std::vector<void *> dev_allocs;
  std::vector<void *> host_allocs;
  size_t kv_bytes = 0;

  // Single non-overlapping 256B-aligned phase-aliased scratch arena (freed once via dev_allocs)
  uint8_t *scratch_arena = nullptr;
  size_t scratch_arena_bytes = 0;
  size_t scratch_persistent_bytes = 0;
  size_t scratch_saved_bytes = 0;

  // Activation buffers [max_rows, ...] (persistent or sliced from scratch_arena)
  bf16 *streams = nullptr;          // [max_rows, 4, H] (persistent)
  bf16 *h_norm = nullptr;           // [max_rows, H] (persistent)
  float *hc_post = nullptr;         // [max_rows, 4] (persistent)
  bf16 *qkvg_m1 = nullptr;          // [1, max_local_heads * 256 + q_lora + 576 + 128] (persistent M=1 fused qkvg!)
  bf16 *qkvg_out = nullptr;         // [attn_mr, max_local_heads * 256 + q_lora + 576 + 128] (arena Phase B1)
  bf16 *moe_in_out = nullptr;       // [max_rows, 1536 + 2 * si] (arena Phase D)
  bf16 *q_a = nullptr;              // [attn_mr, q_lora_rank] (arena Phase B)
  bf16 *q_full = nullptr;           // [attn_mr, max_local_heads * 256] (arena Phase B2..B3)
  bf16 *q_abs = nullptr;            // [attn_mr, max_local_heads * 576] (arena Phase B3..B5)
  bf16 *kv_a = nullptr;             // [attn_mr, 576] (arena Phase B1..B2)
  bf16 *gate_raw = nullptr;         // [attn_mr, max_local_heads * 256] (arena Phase B1..B6)
  bf16 *o_lat = nullptr;            // [attn_mr, max_local_heads * 512] (arena Phase B5..B6)
  float *mla_split_acc = nullptr;   // [max_local_heads, 256, 512] FlashDecoding Split-KV scratch (arena Phase B5..B6)
  float *mla_split_ml = nullptr;    // [max_local_heads, 256, 2] (arena Phase B5..B6)
  bf16 *o_gated = nullptr;          // [attn_mr, max_local_heads * 256] (arena Phase B6..B7)
  bf16 *attn_out = nullptr;         // [max_rows, H] (arena Phase B offset 0)
  bf16 *mlp_gate = nullptr;         // [dense_mr, dense_inter_local] (arena Phase C)
  bf16 *mlp_up = nullptr;           // [dense_mr, dense_inter_local] (arena Phase C)
  bf16 *legacy_scratch_a = nullptr; // optional legacy !use_dense_i8 / XEN_HY41_MOE_PF_ONEDNN=1 scratch
  bf16 *legacy_scratch_b = nullptr; // optional legacy !use_dense_i8 / XEN_HY41_MOE_PF_ONEDNN=1 scratch
  bf16 *moe_post_in = nullptr;      // [max_rows, 1536 + si] fused [lat_out_bf16 | shared_act] for 1-GEMV moe_out_proj!
  Hy41Int4PrefillJob *pf_i4_jobs_dev = nullptr;      // [256] M=16 prefill jobs (kill-switch fallback)
  Hy41Int4PrefillJob *pf_i4_jobs_host = nullptr;     // [256] pinned host staging
  Hy41Int4Prefill32Job *pf_i4_jobs32_dev = nullptr;  // [2048] M=32 cooperative-SLM prefill jobs
  Hy41Int4Prefill32Job *pf_i4_jobs32_host = nullptr; // [2048] pinned host staging
  Hy41IqPrefill32Job *pf_iq_jobs32_dev = nullptr;    // [2048] M=32 cooperative-SLM IQ prefill jobs
  Hy41IqPrefill32Job *pf_iq_jobs32_host = nullptr;   // [2048] pinned host staging
  Hy41Int4Prefill64Job *pf_i4_jobs64_dev = nullptr;  // [1024] M=64 32-thread weight-reuse INT4 prefill jobs
  Hy41Int4Prefill64Job *pf_i4_jobs64_host = nullptr; // [1024] pinned host staging
  Hy41IqPrefill64Job *pf_iq_jobs64_dev = nullptr;    // [1024] M=64 32-thread weight-reuse IQ prefill jobs
  Hy41IqPrefill64Job *pf_iq_jobs64_host = nullptr;   // [1024] pinned host staging
  bf16 *mlp_out = nullptr;          // [max_rows, H] (arena Phase C/D offset 0)
  float *router_lg = nullptr;       // [max_rows, 512]
  int32_t *topk_idx = nullptr;      // [max_rows, 16]
  float *topk_w = nullptr;          // [max_rows, 16]
  bf16 *lat_in = nullptr;           // [max_rows, 1536]
  bf16 *lat_in_rot = nullptr;       // [max_rows, 1536], allocated ONLY when cfg.hadamard_block > 0
  float *lat_out_f32 = nullptr;     // [max_rows, 1536]
  int32_t *d_slots = nullptr;       // [max_rows]
  int32_t *d_pos = nullptr;         // [max_rows]
  int32_t *d_rope_pos = nullptr;    // [16] true sequence RoPE positions for ZE-16 tree verify
  uint16_t *d_tree_mask = nullptr;  // [16] 16-bit ancestor bitmask for ZE-16 tree verify
  int32_t *d_idx_hist_pos = nullptr;// [16] base_pos - 1 for sparse indexer historical selection
  int32_t *d_tree_path = nullptr;   // [16] accepted path[0..n-1] for KV compaction
  float *ihc_part = nullptr;        // [8 * 9 * 32] 32-WG ESIMD iHC pre_rmsnorm partials (9 KiB)

  // Batched ESIMD LatentMoE scratch (Team 0 k_hy41_moe_int4_batched_esimd)
  Hy41Int4BatchedJob *jobs_dev = nullptr;   // [kMaxBatchedJobs]
  Hy41Int4BatchedJob *jobs_host = nullptr;  // [kMaxBatchedJobs] pinned
  Hy41IqBatchedJob *iq_jobs_dev = nullptr;  // [kMaxBatchedJobs]
  Hy41IqBatchedJob *iq_jobs_host = nullptr; // [kMaxBatchedJobs] pinned
  int32_t *n_jobs_dev = nullptr;            // [1] active job count for early-exit in static graphs!
  bf16 *moe_act_batch = nullptr;            // [kMaxBatchedJobs * 8, 1536]
  float *moe_part_batch = nullptr;          // [kMaxBatchedJobs * 8, 1536]

  // CPU cold-expert overlap buffers (rank 0)
  static constexpr int kCpuDirectMaxRows = 16;
  uint16_t *cpu_lat_in_host = nullptr;   // [max_rows, 1536] pinned BF16
  float *cpu_lat_out_host = nullptr;     // [max_rows, 1536] pinned F32
  float *cpu_lat_out_dev = nullptr;      // [max_rows, 1536] device F32
  float *cpu_lat_out_direct[2] = {nullptr, nullptr};  // [16, 1536] ping-pong USM host for zero-memcpy GPU add
  sycl::event cpu_out_direct_ev[2];
  bool cpu_out_direct_valid[2] = {false, false};
  int cpu_out_direct_parity = 0;
  bool cpu_out_direct_ready = false;

  // Legacy single-expert bounce fallback & XMX prefill flat index scratch
  int32_t *e_tok_pos = nullptr;     // [max_rows]
  float *e_tok_w = nullptr;         // [max_rows]
  bf16 *moe_act_single = nullptr;   // [max_rows, 1536]
  int32_t *pf_tok_pos = nullptr;    // [max_rows * 16] device flat token indices for XMX prefill MoE
  float *pf_tok_w = nullptr;        // [max_rows * 16] device flat token weights for XMX prefill MoE
  int32_t *pf_tok_pos_h = nullptr;  // [max_rows * 16] pinned host staging
  float *pf_tok_w_h = nullptr;      // [max_rows * 16] pinned host staging

  // Engram scratch (all 4 slots pre-uploaded before L0 -> 0 host stalls mid-graph!)
  bf16 *eng_embs_all[4] = {nullptr, nullptr, nullptr, nullptr};  // each [max_rows, 16 * 96]
  bf16 *eng_flat = nullptr;         // [max_rows, 1536]
  bf16 *eng_kv_out = nullptr;       // [max_rows, 5, H] (fused 4 keys + 1 val!)
  uint8_t *eng_mask = nullptr;      // [max_rows]
  // Double-buffered pinned H2D staging on rank 0 (eliminates pageable bounce & 4x pre-graph wait()!)
  uint16_t *streams_host[2] = {nullptr, nullptr};
  int32_t *slots_host[2] = {nullptr, nullptr};
  int32_t *pos_host[2] = {nullptr, nullptr};
  uint8_t *mask_host[2] = {nullptr, nullptr};
  uint16_t *eng_host_pinned[2][4] = {};

  // Rank 0 logits, picks, h_norm & DFly2.1 5-layer latent staging
  float *logits_f32 = nullptr;       // [max_rows, lm_head_vpc]
  int32_t *picks_dev = nullptr;      // [max_rows]
  float *picks_val_dev = nullptr;    // [max_rows]
  // Device pointer tables for single-launch 42-layer tree KV compaction
  bf16 **swa_kv_ptrs_dev = nullptr;
  int8_t **dsa_i8_ptrs_dev = nullptr;
  float **dsa_s_ptrs_dev = nullptr;
  uint8_t **dsa_i4_ptrs_dev = nullptr;
  uint16_t **dsa_i4s_ptrs_dev = nullptr;
  float *h_norm_f32_dev = nullptr;   // [max_rows, H] (used only in CPU DFly2.1 fallback)
  bf16 *slot_h_norm_bf16 = nullptr;
  uint16_t *embed_usm_host = nullptr;  // [slots, H] Card-0 resident final norm hidden state for GPU DFly2.1
  float *dfly_lat_dev[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};  // each [max_rows, 576]

  // Pinned host staging for host-fallback AllReduce & routing
  bf16 *ar_host = nullptr;          // [max_rows, H]
  float *lat_host = nullptr;        // [max_rows, 1536]
  int32_t *idx_host = nullptr;      // [max_rows, 16]
  float *w_host = nullptr;          // [max_rows, 16]

  // P2P error flag on device + Level-Zero BCS DMA prefill AllReduce state (C09)
  uint32_t *p2p_err_dev = nullptr;
  bf16 *bcs_recv[2] = {nullptr, nullptr};  // [kMaxP2pRows * H] peer receive staging for BCS DMA
  ze_command_list_handle_t bcs_list = nullptr;
  ze_event_pool_handle_t bcs_epool = nullptr;
  ze_event_handle_t bcs_ev[2] = {nullptr, nullptr};

  // Dynamic LRU VRAM Expert Cache + double-buffered BCS promoter (PORTING-COOKBOOK §B.7 #9)
  rt::BcsColdExpertStreamer dyn_streamer;
  uint8_t *dyn_stage_fallback = nullptr;
  size_t dyn_stage_bytes = 0;
  sycl::event dyn_repack_ev[2];
  bool dyn_repack_valid[2] = {false, false};
  int dyn_buf_parity = 0;
  rt::ModelDynamicExpertCache dyn_cache;
  std::vector<int32_t> dyn_act_e_tmp;
  std::vector<int32_t> dyn_act_nt_tmp;
  std::vector<rt::ExpertPromotionOp> dyn_ops_tmp;
  std::vector<rt::BcsCopySpan> dyn_spans_tmp;
  struct DynSlotOffs {
    size_t gu_a = 0, gu_b = 0, dn_a = 0, dn_b = 0;
  };
  std::vector<DynSlotOffs> dyn_offs_tmp;

  // Double-buffered Level-Zero BCS PCIe cold-expert prefill streamer (PORTING-COOKBOOK §B.7 #4)
  rt::BcsColdExpertStreamer pf_streamer;
  sycl::event pf_repack_ev[2];
  bool pf_repack_valid[2] = {false, false};
  sycl::event pf_grp_done_ev[2];
  bool pf_grp_done_valid[2] = {false, false};
  Hy41Int4Prefill32Job *pf_cold_jobs32_host[2] = {nullptr, nullptr};
  Hy41Int4Prefill32Job *pf_cold_jobs32_dev[2] = {nullptr, nullptr};
  Hy41Int4PrefillJob *pf_cold_jobs16_host[2] = {nullptr, nullptr};
  Hy41Int4PrefillJob *pf_cold_jobs16_dev[2] = {nullptr, nullptr};
  Hy41IqBatchedJob *pf_cold_iq_host[2] = {nullptr, nullptr};
  Hy41IqBatchedJob *pf_cold_iq_dev[2] = {nullptr, nullptr};
  Hy41IqPrefill32Job *pf_cold_iq32_host[2] = {nullptr, nullptr};
  Hy41IqPrefill32Job *pf_cold_iq32_dev[2] = {nullptr, nullptr};
  Hy41Int4Prefill64Job *pf_cold_jobs64_host[2] = {nullptr, nullptr};
  Hy41Int4Prefill64Job *pf_cold_jobs64_dev[2] = {nullptr, nullptr};
  Hy41IqPrefill64Job *pf_cold_iq64_host[2] = {nullptr, nullptr};
  Hy41IqPrefill64Job *pf_cold_iq64_dev[2] = {nullptr, nullptr};
  int pf_hot_interleave_total = 0;
  int pf_hot_interleave_next = 0;
  int pf_hot_interleave_slice = 0;
  bool pf_hot_interleave_active = false;
  bool pf_hot_interleave_is_iq = false;
  bool pf_hot_interleave_need_int4 = false;
  Hy41Int4BatchedJob *pf_cold_i4_host[2] = {nullptr, nullptr};
  Hy41Int4BatchedJob *pf_cold_i4_dev[2] = {nullptr, nullptr};
  std::vector<rt::ColdExpertGroup> pf_groups;
  std::vector<int32_t> pf_group_ces;
  std::vector<rt::BcsCopySpan> pf_group_spans;
  std::vector<int32_t> pf_cold_cnt_tmp;
  std::vector<int32_t> pf_cold_ge_tmp;
  rt::SlabLayout pf_layer_layout{};

  // KV caches: 30 SWA layers (BF16 ring buffer [slots, swa_ring_cap, 576]) + 12 DSA layers
  std::vector<bf16 *> swa_kv_bf16;
  std::vector<int8_t *> dsa_kv_i8;
  std::vector<float *> dsa_kv_s_f32;
  std::vector<uint8_t *> dsa_kv_i4;
  std::vector<uint16_t *> dsa_kv_i4_s;

  // Compressed Sparse Indexer (12 DSA layers: 16-slot rollback-safe tail ring + BF16 group keys + scratch)
  std::vector<bf16 *> idx_tail_keys;     // [12] each [slots, 16, 128] BF16
  std::vector<bf16 *> idx_group_keys;    // [12] each [slots, max_groups, 128] BF16
  bf16 *idx_q = nullptr;                 // [max_rows, 2048]
  bf16 *idx_k_tok = nullptr;             // [max_rows, 128]
  std::vector<bf16 *> idx_k_tok_tree;    // [12] each [16, 128] saved idx_k_tok for ZE-16 accept()
  Hy41IdxTreeLayerDesc *idx_tree_descs_dev = nullptr;  // [n_idx_tree_descs] batched single-launch accept() indexer update
  int n_idx_tree_descs = 0;
  bf16 *idx_k_norm = nullptr;            // [max_rows, 128]
  float *idx_hw = nullptr;               // [max_rows, 16]
  int idx_q_tile = 8;
  float *idx_scores = nullptr;           // [idx_q_tile, max_groups] (<= 8 MiB @ 128K..1M!)
  int32_t *idx_topk_out = nullptr;       // [max_rows, 2048] (4 MiB)
  int32_t *idx_anchor_2048 = nullptr;    // [2048] read-only anchor scratch for --drafter-sparse-reuse (8 KiB)

  ~CardScratch() { free_all(); }
  void free_all() {
    if (!q) return;
    q->wait();
    pf_repack_valid[0] = pf_repack_valid[1] = false;
    pf_grp_done_valid[0] = pf_grp_done_valid[1] = false;
    cpu_out_direct_valid[0] = cpu_out_direct_valid[1] = false;
    for (void *p : dev_allocs) sycl::free(p, *q);
    for (void *p : host_allocs) sycl::free(p, *q);
    dev_allocs.clear();
    host_allocs.clear();
    q = nullptr;
  }

  template <typename T>
  T *alloc_dev(size_t count, bool is_kv = false) {
    const size_t bytes = std::max<size_t>(count * sizeof(T), 64);
    void *p = sycl::aligned_alloc_device(64, bytes, *q);
    if (!p) throw std::runtime_error("hy41: sycl::aligned_alloc_device failed (" + std::to_string(bytes) + " B)");
    dev_allocs.push_back(p);
    if (is_kv) kv_bytes += bytes;
    return static_cast<T *>(p);
  }

  void alloc_arena(size_t bytes) {
    const size_t sz = std::max<size_t>(hy41_align_up(bytes), kHy41ScratchAlign);
    void *p = sycl::aligned_alloc_device(kHy41ScratchAlign, sz, *q);
    if (!p) throw std::runtime_error("hy41: sycl::aligned_alloc_device(arena) failed (" + std::to_string(sz) + " B)");
    dev_allocs.push_back(p);
    scratch_arena = static_cast<uint8_t *>(p);
    scratch_arena_bytes = sz;
  }

  template <typename T>
  T *slice_arena(const Hy41ScratchSpan &sp) const {
    if (!sp.active()) return nullptr;
    return reinterpret_cast<T *>(scratch_arena + sp.offset);
  }

  template <typename T>
  T *alloc_host(size_t count) {
    const size_t bytes = std::max<size_t>(count * sizeof(T), 64);
    void *p = sycl::malloc_host(bytes, *q);
    if (!p) throw std::runtime_error("hy41: sycl::malloc_host failed (" + std::to_string(bytes) + " B)");
    host_allocs.push_back(p);
    return static_cast<T *>(p);
  }
};

struct VerifySegState {
  int slot = 0;
  int base_pos = 0;
  int32_t base_prev1 = 120002;
  int32_t base_prev2 = 120002;
  int row_offset = 0;
  int rows = 1;
  bool is_tree = false;
  std::vector<int32_t> tokens;
};

struct StageProfile {
  bool enabled = false;
  int steps = 0;
  double engram_ms = 0;
  double attn_ms = 0;
  double attn_ar_ms = 0;
  double moe_route_ms = 0;
  double moe_exec_ms = 0;
  double moe_ar_ms = 0;
  double lm_head_ms = 0;
  double dfly_ms = 0;
  double accept_ms = 0;
  void maybe_report() {
    if (!enabled || steps <= 0 || (steps % 16) != 0) return;
    const double inv = 1.0 / static_cast<double>(steps);
    const double tot = (engram_ms + attn_ms + attn_ar_ms + moe_route_ms + moe_exec_ms + moe_ar_ms + lm_head_ms + dfly_ms + accept_ms) * inv;
    std::fprintf(stderr,
                 "hy41-prof (%d steps avg): total=%.2f ms | engram=%.2f attn=%.2f attn_ar=%.2f "
                 "route=%.2f moe=%.2f moe_ar=%.2f lm_head=%.2f dfly=%.2f accept=%.2f\n",
                 steps, tot, engram_ms * inv, attn_ms * inv, attn_ar_ms * inv,
                 moe_route_ms * inv, moe_exec_ms * inv, moe_ar_ms * inv, lm_head_ms * inv, dfly_ms * inv, accept_ms * inv);
  }
};

struct Model::Impl {
  using ExecGraph =
      sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;

  // 3-stage persistent pure-VRAM SYCL graphs (L0 | L1..L10 | L11..L41+head) so async Engram
  // L1 prefetch hides behind L0 and L11/L21/L31 prefetch hides behind L1..L10 with 0 GPU waits!
  struct FullStepGraphs {
    std::vector<ExecGraph> stage0;       // [tp] L0 (dense)
    std::vector<ExecGraph> stage1;       // [tp] L1..L10 (uses L1 Engram)
    std::vector<ExecGraph> stage2_last;  // [tp] L11..L41 + final head (last row)
    std::vector<ExecGraph> stage2_all;   // [tp] L11..L41 + final head (all rows)
  };

  // Per-layer persistent graphs for hybrid TP=1/2 tiers (graphs 95% of every layer around CPU cold MoE!)
  struct HybridRowGraphs {
    bool fused = false;
    bool fuse_last = false;
    std::vector<ExecGraph> l0;                  // [tp]
    std::vector<ExecGraph> pre1;                // [tp] L1 Engram+attn+moe_pre+D2H
    std::vector<ExecGraph> post10;              // [tp] L10 moe_post (stops before flush_rest)
    std::vector<ExecGraph> pre11;               // [tp] L11 Engram+attn+moe_pre+D2H
    std::vector<std::vector<ExecGraph>> step;   // [layers][tp] moe_post(lid) + NextIhcSpec + pre(lid+1) + D2H
    std::vector<ExecGraph> last_last;           // [tp] moe_post(L_last) + head_last
    std::vector<ExecGraph> last_all;            // [tp] moe_post(L_last) + head_all
    std::vector<std::vector<ExecGraph>> pre;    // [layers][tp] unfused fallback
    std::vector<std::vector<ExecGraph>> post;   // [layers][tp] unfused fallback & L_last when !fuse_last
    std::vector<ExecGraph> head_last;           // [1 or tp]
    std::vector<ExecGraph> head_all;            // [1 or tp]
  };

  ModelOptions opt;
  Config cfg;
  int tp = 1;
  int swa_ring_cap = 528;
  int max_groups = 0;
  bool use_sparse_indexer = true;
  bool use_scratch_alias = true;
  int attn_mr = kMaxP2pRows;
  int dense_mr = kMaxP2pRows;
  bool use_p2p_ar = false;
  bool use_wire_i8 = true;
  bool use_dense_i8 = true;
  bool use_gpu_route = true;
  bool use_route_moe_v2 = true;
  bool use_graphs = false;
  bool any_cold = false;
  bool graphs_logged = false;
  bool use_cpu_moe = true;
  bool use_cold_fastpath = true;
  bool use_cold_direct_add = true;
  bool use_ar_fuse_next = true;
  bool use_tp1_fuse_next = true;
  bool use_fuse_mla_merge = true;
  bool use_dec_attn_xmx = true;
  bool use_fuse_qb_kv_idx = true;
  bool use_fuse_engram_ihc = true;
  int ze_max_nodes = 8;
  float ze_tau = 0.50f;
  uint32_t step_h2d_seq = 0;
  sycl::event h2d_ev[2][4];
  bool h2d_ev_valid[2][4] = {};
  uint32_t p2p_seq = 0;
  uint32_t p2p_slot_words = 0;
  int p2p_max_rows = kMaxP2pRows;
  uint32_t *p2p_mb[4] = {nullptr, nullptr, nullptr, nullptr};
  bool bulk_bcs_on_ = false;
  bool pf_pcie_stream_opt = false;
  bool pf_pcie_stream_active = false;
  int pf_stream_min_rows = 1024;
  size_t pf_stream_slab_mb = 32;
  bool dyn_cache_opt = false;
  bool dyn_cache_active = false;
  bool dyn_prefill_seed_on = false;
  rt::DynCacheConfig dyn_cfg{};
  uint64_t dyn_log_steps = 0;
  struct PfProf {
    bool enabled = false;
    double ihc_ms = 0, qkv_qb_ms = 0, absorb_kv_ms = 0, idx_ms = 0, mla_ms = 0, projv_o_ms = 0;
    double attn_ar_ms = 0, moe_route_ms = 0, moe_exec_ms = 0, moe_post_ms = 0, engram_ms = 0;
    double sub_qkvg_ms = 0, sub_qa_kv_ms = 0, sub_abs_q_ms = 0, sub_idx_only_ms = 0;
    double sub_projv_only_ms = 0, sub_oproj_ms = 0;
    double sub_moe_plan_ms = 0, sub_moe_hot_ms = 0, sub_moe_bcs_wait_ms = 0;
    double sub_moe_repack_ms = 0, sub_moe_cold_comp_ms = 0;
    int sub_hot_jobs = 0, sub_cold_jobs = 0, sub_cold_groups = 0;
    void reset() {
      ihc_ms = qkv_qb_ms = absorb_kv_ms = idx_ms = mla_ms = projv_o_ms = 0;
      attn_ar_ms = moe_route_ms = moe_exec_ms = moe_post_ms = engram_ms = 0;
      sub_qkvg_ms = sub_qa_kv_ms = sub_abs_q_ms = sub_idx_only_ms = 0;
      sub_projv_only_ms = sub_oproj_ms = 0;
      sub_moe_plan_ms = sub_moe_hot_ms = sub_moe_bcs_wait_ms = 0;
      sub_moe_repack_ms = sub_moe_cold_comp_ms = 0;
      sub_hot_jobs = sub_cold_jobs = sub_cold_groups = 0;
    }
  } pf_prof;

  // Tier-2 KV spill state (RAM swap or NVMe KvSpill, C12)
  struct RamSpillRec {
    model::KvSpill::Meta meta;
    std::vector<uint8_t> bytes;
  };
  model::KvSpill spill_;
  bool spill_enabled = false;
  bool spill_ram_mode = false;
  uint64_t spill_tag = 0;
  uint64_t ram_cap = 0;
  uint64_t ram_bytes = 0;
  uint64_t ram_evictions = 0;
  uint64_t ram_next_key = 0;
  std::unordered_map<uint64_t, RamSpillRec> ram_recs;
  std::deque<uint64_t> ram_order;

  static bool is_ram_spill_dir(const std::string &dir) {
    return dir == "ram" || dir == "RAM" || dir == "mem" || dir == "memory" || dir == ":ram:";
  }
  static uint64_t auto_ram_cap_bytes() {
    struct sysinfo si{};
    if (sysinfo(&si) == 0 && si.totalram > 0) {
      const uint64_t total = static_cast<uint64_t>(si.totalram) * static_cast<uint64_t>(si.mem_unit);
      return std::max<uint64_t>(1ULL << 30, total / 4ULL);
    }
    return 16ULL << 30;
  }

  std::unique_ptr<l0::Loader> loader;
  std::unique_ptr<Fabric> fab;
  std::vector<sycl::queue *> qs;
  std::vector<server::Device> devs;
  std::deque<CardWeights> cw;
  std::deque<CardScratch> cs;
  EngramStore engram;
  Hy41HotRanker hot_ranker;
  std::unique_ptr<TpGpuSampler> gpu_sampler;
  std::unique_ptr<Hy41CpuMoePool> cpu_moe;
  bool use_host_ar_fast = true;
  std::unique_ptr<Hy41HostAllReducePool> host_ar_pool;
  std::unique_ptr<Hy41Dfly21Drafter> dfly21;
  VisionHook *vision_hook = nullptr;
  StageProfile prof;
  std::map<int, FullStepGraphs> full_graphs;
  std::map<int, HybridRowGraphs> hybrid_graphs;

  // Per-slot sequence position & Engram n-gram history
  std::vector<int32_t> slot_pos;
  std::vector<int32_t> slot_prev1;
  std::vector<int32_t> slot_prev2;
  std::vector<std::vector<int>> slot_tree_parents;

  struct SlotSnap {
    bool used = false;
    int32_t pos = 0;
    int32_t prev1 = 0;
    int32_t prev2 = 0;
    std::vector<bf16> swa_rings;                    // [n_swa * swa_ring_cap * 576]
    std::vector<bf16> idx_tails;                    // [n_dsa * 16 * 128]
    std::vector<float> h_final;                     // [3072] (CPU DFly2.1)
    std::vector<uint16_t> h_norm_bf16;              // [3072] (GPU DFly2.1)
    std::vector<uint16_t> dfly_ring_bf16;           // [5 * ring_cap * 576] (GPU DFly2.1)
    std::array<std::vector<float>, 5> dfly_kv;      // [5][pos * 576] (CPU DFly2.1)
  };
  static constexpr int kSnapCapacity = 16;
  std::vector<SlotSnap> snaps = std::vector<SlotSnap>(kSnapCapacity);

  // Per-slot DFly2.1 shared state (only populated when dfly21 != nullptr)
  std::vector<std::vector<float>> slot_h_final;             // [slots][3072]
  std::vector<std::array<std::vector<float>, 5>> slot_dfly_kv;  // [slots][5][pos * 576]
  std::vector<VerifySegState> last_verify_segs;
  std::vector<float> last_h_norm_f32;                       // [last_rows * 3072]

  // Pre-allocated zero-malloc flat expert binning buffers for prefill
  std::vector<int32_t> pf_e_cnt;
  std::vector<int32_t> pf_e_off;
  std::vector<int32_t> pf_e_cur;
  std::vector<int32_t> pf_e_toks;
  std::vector<float> pf_e_wts;
  std::vector<Hy41Int4PrefillJob> pf16_jobs_buf;
  std::vector<Hy41Int4Prefill32Job> pf32_jobs_buf;
  std::vector<Hy41Int4Prefill64Job> pf64_jobs_buf;
  std::vector<Hy41IqPrefill64Job> pf_iq64_jobs_buf;
  std::vector<Hy41IqPrefill32Job> pf_iq32_jobs_buf;
  std::vector<int32_t> sp_active_exps;
  std::vector<Hy41CpuExpertJob> pf_cpu_jobs_buf;
  std::vector<Hy41IqBatchedJob> pf_iq_jobs_buf;
  std::vector<Hy41Int4BatchedJob> pf_i4_jobs_buf;

  int logits_rows = 32;
  int last_rows = 0;
  std::vector<int32_t> last_picks_host;
  std::vector<float> last_pick_vals_host;
  std::array<std::vector<int32_t>, 4> shard_pick_ids;
  std::array<std::vector<float>, 4> shard_pick_vals;
  std::string dump_taps_path;

  explicit Impl(const ModelOptions &o) : opt(o) {
    const auto t0 = std::chrono::steady_clock::now();
    auto mc = model::ModelConfig::load(opt.model_dir);
    cfg = Config::parse(mc);
    // SWA ring must hold sliding_window-1 prior tokens PLUS full prefill chunk simultaneously
    // without wrap-around aliasing (k_mla_kv_prepare_and_store writes the full chunk before attend!).
    swa_ring_cap = ((cfg.sliding_window + std::max(opt.batch, 16) + kSwaSafetySlots + 15) / 16) * 16;
    tp = static_cast<int>(opt.cards.size());
    if (tp < 1 || tp > 4) {
      throw std::invalid_argument("hy41: --tp must be 1, 2, 3, or 4 (got " + std::to_string(tp) + ")");
    }
    if (opt.slots < 1 || opt.slots > 16) {
      throw std::invalid_argument("hy41: --slots must be 1..16");
    }
    if (opt.max_ctx < 2 || opt.max_ctx > cfg.max_position_embeddings) {
      throw std::invalid_argument("hy41: --context must be 2.." + std::to_string(cfg.max_position_embeddings));
    }
    prof.enabled = env_flag_on("XEN_HY41_PROF", false);
    use_cpu_moe = env_flag_on("XEN_HY41_CPU_MOE", true);
    use_cold_fastpath = hy41_cold_fastpath_enabled();
    use_cold_direct_add = hy41_cold_direct_add_enabled();
    if (opt.dyn_cache >= 0) {
      dyn_cache_opt = (opt.dyn_cache != 0);
    } else if (const char *v = std::getenv("XEN_HY41_DYN_CACHE"); v && *v) {
      // Fallback for direct ModelOptions callers (tests/benches) bypassing options.cpp
      dyn_cache_opt = env_flag_on("XEN_HY41_DYN_CACHE", false);
    } else {
      dyn_cache_opt = (tp == 1);  // Auto-ON for 1x B70 hybrid (cold_e > 0 & sufficient MemAvailable), OFF otherwise
    }
    dyn_cfg.promote_thresh = 2;
    dyn_cfg.max_promote_per_step = 4;  // 0 B extra VRAM: dyn_slab already reserves max(4, max_promote)*4 MiB
    dyn_cfg.min_idle_age = 16;
    dyn_cfg.prefill_max_promote = 4;
    if (const char *v = std::getenv("XEN_HY41_DYN_THRESH"); v && *v) dyn_cfg.promote_thresh = std::clamp(std::atoi(v), 1, 64);
    if (const char *v = std::getenv("XEN_HY41_DYN_MAX_PROMOTE"); v && *v) dyn_cfg.max_promote_per_step = std::clamp(std::atoi(v), 1, 8);
    if (const char *v = std::getenv("XEN_HY41_DYN_PIN_TOP"); v && *v) dyn_cfg.pin_top_slots = std::clamp(std::atoi(v), 0, 256);
    if (const char *v = std::getenv("XEN_HY41_DYN_MIN_IDLE"); v && *v) dyn_cfg.min_idle_age = std::clamp(std::atoi(v), 1, 1024);
    if (const char *v = std::getenv("XEN_HY41_DYN_PREFILL_MAX"); v && *v) dyn_cfg.prefill_max_promote = std::clamp(std::atoi(v), 0, 64);
    dyn_cfg.use_tinylfu = env_flag_on("XEN_HY41_DYN_TINYLFU", true);
    dyn_cfg.token_weighted_cold = env_flag_on("XEN_HY41_DYN_TOK_WEIGHTED", true);
    dyn_prefill_seed_on = env_flag_on("XEN_HY41_DYN_PREFILL_SEED", false);
    pf_pcie_stream_opt = env_flag_on("XEN_HY41_PF_PCIE_STREAM", tp == 1);
    if (const char *em = std::getenv("XEN_HY41_PF_STREAM_MIN_ROWS"); em && *em) {
      pf_stream_min_rows = std::max(1, std::atoi(em));
    }
    if (const char *es = std::getenv("XEN_HY41_PF_STREAM_SLAB_MB"); es && *es) {
      pf_stream_slab_mb = static_cast<size_t>(std::clamp(std::atoi(es), 8, 64));
    }
    use_wire_i8 = env_flag_on("XEN_HY41_WIRE_I8", true);
    use_dense_i8 = env_flag_on("XEN_HY41_DENSE_I8", true);
    use_gpu_route = env_flag_on("XEN_HY41_GPU_ROUTE", true);
    use_route_moe_v2 = env_flag_on("XEN_HY41_ROUTE_MOE_V2", true);

    // Load optional Hy41HotRanker (hy41.xrc) for optimal VRAM hot-expert placement on 1x/2x/3x!
    bool has_hot_ranker = false;
    if (env_flag_on("XEN_HY41_HOT_RANKER", true)) {
      const std::string xrc_path = Hy41HotRanker::resolve_path(opt.model_dir);
      if (!xrc_path.empty()) {
        std::string xerr;
        if (hot_ranker.load(xrc_path, &xerr)) {
          has_hot_ranker = true;
        } else {
          std::fprintf(stderr, "hy41: warn: failed loading hot ranker %s: %s\n", xrc_path.c_str(), xerr.c_str());
        }
      }
    }

    // Open HY41ENG1 zero-VRAM Engram store (RAM mmap or NVMe pread)
    const std::string ed = EngramStore::resolve_dir(opt.model_dir, opt.engram_dir);
    if (ed.empty()) {
      throw std::runtime_error(
          "hy41: Engram-FP8 directory not found; pass --ple-dir <dir> or place Engram-FP8/ beside model");
    }
    engram.open(ed, opt.engram_backend);

    // Open Level Zero / SYCL Fabric across requested cards (1, 2, 3, or 4)
    loader = std::make_unique<l0::Loader>(l0::Loader::open());
    fab = std::make_unique<Fabric>(*loader, opt.cards, /*profiling=*/false);
    qs.resize(static_cast<size_t>(tp));
    devs.resize(static_cast<size_t>(tp));
    size_t min_global_mem = std::numeric_limits<size_t>::max();
    for (int r = 0; r < tp; ++r) {
      qs[static_cast<size_t>(r)] = &fab->compute(static_cast<size_t>(r));
      const auto &dev = fab->device(static_cast<size_t>(r));
      const size_t gm = dev.get_info<sycl::info::device::global_mem_size>();
      min_global_mem = std::min(min_global_mem, gm);
      devs[static_cast<size_t>(r)] = server::Device{
          dev.get_info<sycl::info::device::name>(),
          static_cast<uint64_t>(gm),
          static_cast<int>(std::lround(static_cast<double>(gm) / 1073741824.0 * 32.0 / 30.30)),
          {},
          {},
      };
    }
    // PR #90 real-free-VRAM guard: capture runtime Sysman free memory (no hardcoded 32 GiB ceiling!)
    size_t sysman_free_bytes = 0;
    if (const double free_gib = serve::vram_free_gib(*loader, *fab); free_gib > 1.0) {
      sysman_free_bytes = static_cast<size_t>(free_gib * 1073741824.0);
    }

    // Optional DFly2.1 5-layer KV/Index-shared drafter (reserve ~1.25 GiB on card 0 if GPU mode)
    std::string dfly_path;
    if (opt.drafter_enabled) {
      dfly_path = resolve_dfly_dir(opt.model_dir, opt.drafter_dir);
    }
    // Open checkpoint index first so we know whether this is Wave 1 INT4-Main or Wave 2 pure-VRAM IQ
    // AND can verify Tier-B shared target lm_head eligibility before hot-expert VRAM planning!
    const auto ck = model::Checkpoint::open(opt.model_dir);

    const bool dfly_gpu = !dfly_path.empty() && !opt.drafter_cpu && !env_flag_on("XEN_HY41_DFLY_CPU", false);
    std::vector<uint16_t> lm_head_ref_rows;
    bool can_share_dfly_lm = false;
    if (dfly_gpu && tp == 1 && use_dense_i8 && (cfg.vocab % 16) == 0 && (cfg.hidden % 128) == 0) {
      lm_head_ref_rows = read_lm_head_ref_rows_bf16(ck, cfg.vocab, cfg.hidden, 64);
      if (!lm_head_ref_rows.empty()) {
        can_share_dfly_lm = Hy41Dfly21Drafter::probe_can_share_base_lm_head(
            dfly_path, lm_head_ref_rows.data(), static_cast<int>(lm_head_ref_rows.size() / static_cast<size_t>(cfg.hidden)),
            cfg.vocab, cfg.hidden);
      }
    }
    const double dfly_gib =
        !dfly_gpu ? 0.0
                  : (opt.drafter_int4 ? (can_share_dfly_lm ? 0.56 : 0.76) : (can_share_dfly_lm ? 0.96 : 1.35));
    const char *v2_env_plan = std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2");
    const bool is_l0_v1_plan = (v2_env_plan != nullptr && std::string_view(v2_env_plan) == "0");
    const bool plan_tp1_graphs = (tp == 1) && opt.graphs && !is_l0_v1_plan && env_flag_on("XEN_HY41_GRAPHS", true);
    const double graphs_gib = hy41_tp1_graphs_reserve_gib(tp, plan_tp1_graphs, dfly_gpu);
    const double total_reserve_gib =
        opt.reserve_vram_gib + graphs_gib +
        (tp > 1 ? std::max(dfly_gib, opt.vision_vram_gib) : dfly_gib + opt.vision_vram_gib);
    const auto pack_fmts = detect_hy41_pack_summary(ck, cfg.layers, cfg.first_k_dense_replace, cfg.n_routed_experts, cfg.moe_hidden, cfg.moe_intermediate);

    bool any_integrated = false;
    for (int r = 0; r < tp; ++r) {
      if (fab->device(static_cast<size_t>(r)).has(sycl::aspect::ext_oneapi_is_integrated_gpu)) {
        any_integrated = true;
      }
    }
    const uint64_t host_avail_ram = rt::read_mem_available_bytes();
    const uint64_t dyn_min_free_gib =
        parse_hy41_gib_env(std::getenv("XEN_HY41_DYN_HOST_MIN_FREE_GIB"), 16ULL, 0ULL, 1024ULL);
    const uint64_t igpu_os_headroom_gib =
        parse_hy41_gib_env(std::getenv("XEN_HY41_IGPU_OS_HEADROOM_GIB"), 8ULL, 1ULL, 1024ULL);
    const char *pin_env = std::getenv("XEN_HY41_PIN_COLD_RAM");
    const bool pin_explicit = (pin_env != nullptr && pin_env[0] != '\0');
    Hy41MemoryBudgetInput mb_in{};
    mb_in.device_global_mem_bytes = (min_global_mem == std::numeric_limits<size_t>::max()) ? 0u : min_global_mem;
    mb_in.sysman_free_vram_bytes = sysman_free_bytes;
    mb_in.host_mem_avail_bytes = host_avail_ram;
    mb_in.igpu_os_headroom_bytes = igpu_os_headroom_gib << 30;
    mb_in.any_integrated = any_integrated;
    mb_in.requested_dyn_cache = dyn_cache_opt;
    // Base env/WSL pin policy; integrated-GPU override applied uniformly by plan_hy41_memory_budget
    // (and mirrored in CardWeights::want_pinned_cold_ram(q) for standalone callers).
    mb_in.requested_pin_cold_ram = CardWeights::want_pinned_cold_ram(nullptr);
    mb_in.pin_cold_ram_explicit = pin_explicit;
    mb_in.routed_bytes_all_experts = static_cast<uint64_t>(pack_fmts.routed_bytes_all_experts);
    mb_in.dyn_min_free_bytes = dyn_min_free_gib << 30;
    const Hy41MemoryBudgetPlan mb_plan = plan_hy41_memory_budget(mb_in);
    const size_t min_avail_vram = mb_plan.effective_vram_bytes;
    if (any_integrated && dyn_cache_opt && !mb_plan.dyn_cache_enabled) {
      std::fprintf(stderr,
                   "hy41: iGPU unified memory detected (budget=%.1f GiB, MemAvailable=%.1f GiB); "
                   "disabling W-TinyLFU host duplication & cold_ram DMA pinning\n",
                   static_cast<double>(min_avail_vram) / 1073741824.0,
                   static_cast<double>(host_avail_ram) / 1073741824.0);
    }
    dyn_cache_opt = mb_plan.dyn_cache_enabled;
    const int mr_plan = std::max({opt.batch, opt.slots, kMaxP2pRows});
    const bool plan_has_dfly = !dfly_path.empty();
    const bool plan_has_idx = env_flag_on("XEN_HY41_SPARSE_INDEXER", true);
    const char *plan_p2p_env = std::getenv("XEN_P2P_MODE");
    const bool plan_p2p_forced_host = (plan_p2p_env != nullptr && std::string_view(plan_p2p_env) == "host");
    const bool plan_use_p2p = (tp > 1) && !plan_p2p_forced_host && fab->all_direct_peer() && env_flag_on("XEN_HY41_P2P_AR", true);
    const bool plan_has_bulk_bcs = plan_use_p2p && (tp >= 2) && (tp <= 4) && env_flag_on("XEN_HY41_BULK_BCS", false);
    int hot_e = opt.hot_experts_override;
    if (hot_e < 0) {
      if (const char *eh = std::getenv("XEN_HY41_HOT_EXPERTS"); eh && *eh) {
        hot_e = std::atoi(eh);
      } else {
        hot_e = auto_hot_experts_per_layer(cfg, tp, opt.slots, opt.max_ctx, opt.kv_mode, min_avail_vram,
                                           total_reserve_gib, use_dense_i8, pack_fmts, swa_ring_cap, mr_plan,
                                           plan_has_dfly, use_cpu_moe, plan_has_idx, plan_has_bulk_bcs);
        const int e_local0 = cfg.expert_range(0, tp).count;
        const auto pf_budget = rt::compute_bcs_stream_budget(
            pf_pcie_stream_opt, any_integrated, e_local0 - hot_e, pf_stream_slab_mb, 8u, 64u,
            /*need_third_work_slab=*/true);
        double extra_res_gib = pf_budget.enabled ? (static_cast<double>(pf_budget.total_vram_bytes) / 1073741824.0) : 0.0;
        if (dyn_cache_opt && hot_e > 0 && hot_e < e_local0) {
          const double dyn_slab_gib =
              (2.0 * static_cast<double>(std::max(4, dyn_cfg.max_promote_per_step)) * 4.0) / 1024.0;
          extra_res_gib += std::max(0.04, dyn_slab_gib + 0.01);  // 2 x (max(4, max_promote) * 4 MiB) BCS staging slabs
        }
        if (extra_res_gib > 0.0) {
          hot_e = auto_hot_experts_per_layer(cfg, tp, opt.slots, opt.max_ctx, opt.kv_mode, min_avail_vram,
                                             total_reserve_gib + extra_res_gib, use_dense_i8, pack_fmts, swa_ring_cap, mr_plan,
                                             plan_has_dfly, use_cpu_moe, plan_has_idx, plan_has_bulk_bcs);
        }
      }
    }
    bool keep_all_host_for_dyn = false;
    {
      const int e_local0 = cfg.expert_range(0, tp).count;
      if (dyn_cache_opt && hot_e > 0 && hot_e < e_local0) {
        if (mb_plan.keep_all_host_for_dyn) {
          keep_all_host_for_dyn = true;
        } else {
          std::fprintf(stderr,
                       "hy41: warn: XEN_HY41_DYN_CACHE=1 disabled (MemAvailable=%.1f GiB < needed %.1f + %llu GiB headroom)\n",
                       static_cast<double>(host_avail_ram) / 1073741824.0,
                       static_cast<double>(pack_fmts.routed_bytes_all_experts) / 1073741824.0,
                       static_cast<unsigned long long>(dyn_min_free_gib));
        }
      }
    }
    cw.resize(static_cast<size_t>(tp));
    for (int r = 0; r < tp; ++r) cw[static_cast<size_t>(r)].cold_ram_pinned = mb_plan.pin_cold_ram;
    {
      std::vector<std::thread> ths;
      std::exception_ptr err;
      std::mutex err_mu;
      for (int r = 0; r < tp; ++r) {
        ths.emplace_back([&, r]() {
          try {
            load_card_weights(cfg, ck, r, tp, hot_e, *qs[static_cast<size_t>(r)], cw[static_cast<size_t>(r)],
                              has_hot_ranker ? &hot_ranker : nullptr, use_dense_i8, keep_all_host_for_dyn);
          } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!err) err = std::current_exception();
          }
        });
      }
      for (auto &t : ths) t.join();
      if (err) std::rethrow_exception(err);
    }
    if (opt.release_weight_page_cache) {
      std::vector<std::string> shard_paths;
      shard_paths.reserve(ck.shards().size());
      for (const auto &sh : ck.shards()) {
        if (sh.path.size() >= 12 && sh.path.compare(sh.path.size() - 12, 12, ".safetensors") == 0)
          shard_paths.push_back(sh.path);
      }
      util::PageCacheReleaseOptions pco;
      if (!ed.empty()) pco.exclude_paths.push_back(ed);
      pco.skip_mmap_backed = true;
      pco.skip_open_fds = true;
      const auto pst = util::release_weight_files_page_cache(shard_paths, pco);
      std::fprintf(stderr,
                   "hy41: released OS weight page cache (%zu/%zu shards, %.2f GiB; skipped mmap=%zu open=%zu excl=%zu)\n",
                   pst.files_released, shard_paths.size(),
                   static_cast<double>(pst.bytes_released) / 1073741824.0,
                   pst.files_skipped_mmap, pst.files_skipped_open_fd, pst.files_skipped_excluded);
    }

    // Start EPYC AVX2+FMA CPU cold-expert pool whenever ANY cold experts live in host RAM!
    any_cold = false;
    for (int r = 0; r < tp; ++r) {
      if (cw[static_cast<size_t>(r)].host_cold_expert_bytes > 0) any_cold = true;
    }
    if (any_cold && use_cpu_moe) {
      cpu_moe = std::make_unique<Hy41CpuMoePool>(0);
    }
    // With batched C07-deduped lock-free AVX2 cpu_moe, hybrid 1x/2x tiers benefit hugely from depth=5 + ZE-8!
    // Only cap depth at 3 when cpu_moe is disabled (PCIe bounce fallback).
    if (!opt.drafter_depth_explicit && any_cold) {
      if (!cpu_moe && opt.drafter_depth > 3) opt.drafter_depth = 3;
      if (opt.drafter_cut < 0.08) opt.drafter_cut = 0.08;
    }

    // Allocate P2P peer-resident 3-parity mailboxes for TP=2/3/4 (parity 2=L0, 0=attn, 1=mlp -> graph-safe!)
    const char *p2p_mode_env = std::getenv("XEN_P2P_MODE");
    const bool p2p_forced_host = (p2p_mode_env != nullptr && std::string_view(p2p_mode_env) == "host");
    use_p2p_ar = (tp > 1) && !p2p_forced_host && fab->all_direct_peer() && env_flag_on("XEN_HY41_P2P_AR", true);
    use_host_ar_fast = hy41_host_allreduce_fast_enabled();
    if (tp > 1 && !use_p2p_ar && use_host_ar_fast) {
      host_ar_pool = std::make_unique<Hy41HostAllReducePool>(0);
      std::fprintf(stderr, "hy41: host AllReduce pool enabled (%s, %d threads)\n",
                   host_ar_pool->using_avx2() ? "AVX2+FMA" : "scalar", host_ar_pool->num_threads());
    }
    p2p_max_rows = std::max(kMaxP2pRows, opt.batch);
    if (use_p2p_ar) {
      p2p_slot_words = static_cast<uint32_t>((p2p_max_rows * cfg.hidden) / 2);
      p2p_slot_words = (p2p_slot_words + 31u) & ~31u;
      const size_t mb_words = 3u * static_cast<size_t>(tp) * static_cast<size_t>(p2p_slot_words);
      const size_t mb_bytes = mb_words * sizeof(uint32_t);
      std::vector<uint32_t> init_empty(mb_words, kP2pEmptyWord);
      for (int r = 0; r < tp; ++r) {
        p2p_mb[r] = static_cast<uint32_t *>(fab->alloc_mailbox(static_cast<size_t>(r), mb_bytes));
        qs[static_cast<size_t>(r)]->memcpy(p2p_mb[r], init_empty.data(), mb_bytes).wait();
      }
    }
    cs.resize(static_cast<size_t>(tp));
    // Level-Zero BCS hardware copy-engine immediate command lists for prefill AllReduce (rows > 16, C09)
    bulk_bcs_on_ = use_p2p_ar && (tp >= 2) && (tp <= 4) && env_flag_on("XEN_HY41_BULK_BCS", false);
    pf_prof.enabled = env_flag_on("XEN_HY41_PF_PROF", false);
    if (bulk_bcs_on_) {
      for (int r = 0; r < tp && bulk_bcs_on_; ++r) {
        auto &s = cs[static_cast<size_t>(r)];
        ze_device_handle_t dev = fab->ze_device(static_cast<size_t>(r));
        ze_command_queue_desc_t qd{};
        qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qd.ordinal = fab->copy(static_cast<size_t>(r)).ordinal();
        qd.index = 0;
        qd.flags = 0;
        qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        if (zeCommandListCreateImmediate(fab->ze_context(), dev, &qd, &s.bcs_list) != ZE_RESULT_SUCCESS) {
          s.bcs_list = nullptr;
          bulk_bcs_on_ = false;
          break;
        }
        ze_event_pool_desc_t epd{};
        epd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
        epd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
        epd.count = 2u;
        if (zeEventPoolCreate(fab->ze_context(), &epd, 1, &dev, &s.bcs_epool) != ZE_RESULT_SUCCESS) {
          s.bcs_epool = nullptr;
          bulk_bcs_on_ = false;
          break;
        }
        for (int b = 0; b < 2; ++b) {
          ze_event_desc_t ed{};
          ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
          ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
          ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
          ed.index = static_cast<uint32_t>(b);
          if (zeEventCreate(s.bcs_epool, &ed, &s.bcs_ev[b]) != ZE_RESULT_SUCCESS) {
            s.bcs_ev[b] = nullptr;
            bulk_bcs_on_ = false;
            break;
          }
        }
      }
      if (!bulk_bcs_on_) {
        for (int r = 0; r < tp; ++r) {
          auto &s = cs[static_cast<size_t>(r)];
          for (int b = 0; b < 2; ++b) {
            if (s.bcs_ev[b]) { zeEventDestroy(s.bcs_ev[b]); s.bcs_ev[b] = nullptr; }
          }
          if (s.bcs_epool) { zeEventPoolDestroy(s.bcs_epool); s.bcs_epool = nullptr; }
          if (s.bcs_list) { zeCommandListDestroy(s.bcs_list); s.bcs_list = nullptr; }
        }
      }
    }

    // Enable Level-Zero v2 persistent SYCL graphs when requested & supported (disabled on L0 v1)
    const char *v2_env = std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2");
    const bool is_l0_v1 = (v2_env != nullptr && std::string_view(v2_env) == "0");
    use_graphs = opt.graphs && !is_l0_v1 && env_flag_on("XEN_HY41_GRAPHS", true) && (tp == 1 || use_p2p_ar);

    // Allocate per-card scratch (single phase-aliased arena + persistent buffers) & KV caches
    const int mr = std::max({opt.batch, opt.slots, kMaxP2pRows});
    logits_rows = std::min(mr, std::max({32, opt.slots * 8, kMaxP2pRows}));
    use_scratch_alias = env_flag_on("XEN_HY41_SCRATCH_ALIAS", true);
    attn_mr = resolve_hy41_scratch_tile(mr, use_scratch_alias, "XEN_HY41_ATTN_TILE", 1024);
    dense_mr = attn_mr;
    use_sparse_indexer = env_flag_on("XEN_HY41_SPARSE_INDEXER", true);
    max_groups = std::max(1, (opt.max_ctx + 3) / 4);
    const size_t pf_slot_rows = std::max<size_t>(static_cast<size_t>(kMaxBatchedJobs) * 8u, 256u * 32u);
    const bool need_legacy_onednn = !use_dense_i8 || env_flag_on("XEN_HY41_MOE_PF_ONEDNN", false);

    for (int r = 0; r < tp; ++r) {
      CardScratch &s = cs[static_cast<size_t>(r)];
      s.q = qs[static_cast<size_t>(r)];
      const int max_h = std::max(cfg.dsa_head_range(r, tp).count, cfg.swa_head_range(r, tp).count);
      const bool rank_has_idx = cw[static_cast<size_t>(r)].layers[0].has_indexer && use_sparse_indexer;
      const int rank_idx_q_tile = (max_groups <= 32768) ? 128 : 16;

      Hy41ScratchLayoutSpec sspec{};
      sspec.mr = mr;
      sspec.attn_mr = attn_mr;
      sspec.dense_mr = dense_mr;
      sspec.logits_rows = logits_rows;
      sspec.tp = tp;
      sspec.max_h = max_h;
      sspec.hidden = cfg.hidden;
      sspec.q_lora_rank = cfg.q_lora_rank;
      sspec.qk_head_dim = cfg.qk_head_dim();
      sspec.v_head_dim = cfg.v_head_dim;
      sspec.kv_lora_rank = cfg.kv_lora_rank;
      sspec.dense_inter_local = cw[static_cast<size_t>(r)].layers[0].dense_inter_local;
      sspec.moe_hidden = cfg.moe_hidden;
      sspec.moe_inter = cfg.moe_intermediate;
      sspec.shared_inter_local = (cfg.layers > 1) ? cw[static_cast<size_t>(r)].layers[1].shared_inter_local : (cfg.moe_intermediate / tp);
      sspec.n_routed_experts = cfg.n_routed_experts;
      sspec.topk = cfg.topk;
      sspec.lm_head_vpc = cw[static_cast<size_t>(r)].lm_head_vpc;
      sspec.pf_slot_rows = pf_slot_rows;
      sspec.max_groups = max_groups;
      sspec.idx_q_tile = rank_idx_q_tile;
      sspec.p2p_max_rows = p2p_max_rows;
      sspec.slots = opt.slots;
      sspec.has_hadamard = (cfg.hadamard_block > 0);
      sspec.has_cpu_moe = (r == 0 && cpu_moe != nullptr);
      sspec.has_indexer = rank_has_idx;
      sspec.has_dfly = (r == 0 && !dfly_path.empty());
      bool rank_needs_legacy = need_legacy_onednn;
      if (!rank_needs_legacy) {
        for (const auto &lw : cw[static_cast<size_t>(r)].layers) {
          if (!lw.kv_b_uk_i8 || !lw.kv_b_uv_i8) {
            rank_needs_legacy = true;
            break;
          }
        }
      }
      sspec.has_bulk_bcs = bulk_bcs_on_;
      sspec.need_legacy_onednn_scratch = rank_needs_legacy;
      sspec.alias_enabled = use_scratch_alias;

      const Hy41ScratchArenaPlan plan = plan_hy41_scratch_arena(sspec);
      std::string plan_err;
      if (!verify_hy41_scratch_arena_plan(plan, &plan_err)) {
        throw std::runtime_error("hy41: CardScratch arena verification failed: " + plan_err);
      }

      // Single 256B-aligned phase-aliased scratch arena (graph-capture-safe static pointers!)
      s.alloc_arena(plan.arena_bytes);
      s.scratch_persistent_bytes = plan.persistent_bytes;
      s.scratch_saved_bytes = plan.saved_bytes;

      // Persistent per-step device buffers (live across layers / sub-tiles / accept / DFly2.1)
      s.streams = s.alloc_dev<bf16>(static_cast<size_t>(mr) * 4u * static_cast<size_t>(cfg.hidden));
      s.h_norm = s.alloc_dev<bf16>(static_cast<size_t>(mr) * static_cast<size_t>(cfg.hidden));
      s.hc_post = s.alloc_dev<float>(static_cast<size_t>(mr) * 4u);
      s.qkvg_m1 = s.alloc_dev<bf16>(8u * static_cast<size_t>(max_h * cfg.v_head_dim + cfg.q_lora_rank + 576 + 128));
      s.d_slots = s.alloc_dev<int32_t>(static_cast<size_t>(mr));
      s.d_pos = s.alloc_dev<int32_t>(static_cast<size_t>(mr));
      s.d_rope_pos = s.alloc_dev<int32_t>(16u);
      s.d_tree_mask = s.alloc_dev<uint16_t>(16u);
      s.d_idx_hist_pos = s.alloc_dev<int32_t>(16u);
      s.d_tree_path = s.alloc_dev<int32_t>(16u);
      s.ihc_part = s.alloc_dev<float>(8u * 9u * 32u);
      for (int es = 0; es < 4; ++es) {
        s.eng_embs_all[es] = s.alloc_dev<bf16>(static_cast<size_t>(mr) * 16u * 96u);
      }
      s.eng_mask = s.alloc_dev<uint8_t>(static_cast<size_t>(mr));

      // Slice Phase A..E non-overlapping views from s.scratch_arena
      s.eng_flat = s.slice_arena<bf16>(plan.eng_flat);
      s.eng_kv_out = s.slice_arena<bf16>(plan.eng_kv_out);

      s.attn_out = s.slice_arena<bf16>(plan.attn_out);
      s.gate_raw = s.slice_arena<bf16>(plan.gate_raw);
      s.q_a = s.slice_arena<bf16>(plan.q_a);
      s.kv_a = s.slice_arena<bf16>(plan.kv_a);
      s.qkvg_out = s.slice_arena<bf16>(plan.qkvg_out);
      s.q_full = s.slice_arena<bf16>(plan.q_full);
      s.q_abs = s.slice_arena<bf16>(plan.q_abs);
      s.o_lat = s.slice_arena<bf16>(plan.o_lat);
      s.mla_split_acc = s.slice_arena<float>(plan.mla_split_acc);
      s.mla_split_ml = s.slice_arena<float>(plan.mla_split_ml);
      s.o_gated = s.slice_arena<bf16>(plan.o_gated);
      if (bulk_bcs_on_) {
        s.bcs_recv[0] = s.slice_arena<bf16>(plan.bcs_recv[0]);
        s.bcs_recv[1] = s.slice_arena<bf16>(plan.bcs_recv[1]);
      }

      s.mlp_out = s.slice_arena<bf16>(plan.mlp_out);
      s.mlp_gate = s.slice_arena<bf16>(plan.mlp_gate);
      s.mlp_up = s.slice_arena<bf16>(plan.mlp_up);
      s.legacy_scratch_a = s.slice_arena<bf16>(plan.legacy_scratch_a);
      s.legacy_scratch_b = s.slice_arena<bf16>(plan.legacy_scratch_b);

      s.moe_in_out = s.slice_arena<bf16>(plan.moe_in_out);
      s.moe_post_in = s.slice_arena<bf16>(plan.moe_post_in);
      s.router_lg = s.slice_arena<float>(plan.router_lg);
      s.topk_idx = s.slice_arena<int32_t>(plan.topk_idx);
      s.topk_w = s.slice_arena<float>(plan.topk_w);
      s.lat_in = s.slice_arena<bf16>(plan.lat_in);
      s.lat_in_rot = s.slice_arena<bf16>(plan.lat_in_rot);
      s.lat_out_f32 = s.slice_arena<float>(plan.lat_out_f32);
      s.moe_act_batch = s.slice_arena<bf16>(plan.moe_act_batch);
      s.moe_part_batch = s.slice_arena<float>(plan.moe_part_batch);
      s.moe_act_single = s.slice_arena<bf16>(plan.moe_act_single);
      s.pf_tok_pos = s.slice_arena<int32_t>(plan.pf_tok_pos);
      s.pf_tok_w = s.slice_arena<float>(plan.pf_tok_w);
      s.e_tok_pos = s.slice_arena<int32_t>(plan.e_tok_pos);
      s.e_tok_w = s.slice_arena<float>(plan.e_tok_w);

      // Small fixed job descriptor buffers & host staging
      s.pf_i4_jobs_dev = s.alloc_dev<Hy41Int4PrefillJob>(256u);
      s.pf_i4_jobs_host = s.alloc_host<Hy41Int4PrefillJob>(256u);
      // 2048-entry staging (~1.1 MiB) uploads all chunk<=4096 hot jobs in ONE DMA with ZERO inter-wave q.wait() stalls!
      s.pf_i4_jobs32_dev = s.alloc_dev<Hy41Int4Prefill32Job>(2048u);
      s.pf_i4_jobs32_host = s.alloc_host<Hy41Int4Prefill32Job>(2048u);
      s.pf_iq_jobs32_dev = s.alloc_dev<Hy41IqPrefill32Job>(2048u);
      s.pf_iq_jobs32_host = s.alloc_host<Hy41IqPrefill32Job>(2048u);
      s.pf_i4_jobs64_dev = s.alloc_dev<Hy41Int4Prefill64Job>(1024u);
      s.pf_i4_jobs64_host = s.alloc_host<Hy41Int4Prefill64Job>(1024u);
      s.pf_iq_jobs64_dev = s.alloc_dev<Hy41IqPrefill64Job>(1024u);
      s.pf_iq_jobs64_host = s.alloc_host<Hy41IqPrefill64Job>(1024u);
      s.jobs_dev = s.alloc_dev<Hy41Int4BatchedJob>(kMaxBatchedJobs);
      s.jobs_host = s.alloc_host<Hy41Int4BatchedJob>(kMaxBatchedJobs);
      s.iq_jobs_dev = s.alloc_dev<Hy41IqBatchedJob>(kMaxBatchedJobs);
      s.iq_jobs_host = s.alloc_host<Hy41IqBatchedJob>(kMaxBatchedJobs);
      s.n_jobs_dev = s.alloc_dev<int32_t>(1);
      s.pf_tok_pos_h = s.alloc_host<int32_t>(static_cast<size_t>(mr) * static_cast<size_t>(cfg.topk));
      s.pf_tok_w_h = s.alloc_host<float>(static_cast<size_t>(mr) * static_cast<size_t>(cfg.topk));

      if (r == 0) {
        for (int b = 0; b < 2; ++b) {
          s.streams_host[b] = s.alloc_host<uint16_t>(static_cast<size_t>(mr) * 4u * static_cast<size_t>(cfg.hidden));
          s.slots_host[b] = s.alloc_host<int32_t>(static_cast<size_t>(mr));
          s.pos_host[b] = s.alloc_host<int32_t>(static_cast<size_t>(mr));
          s.mask_host[b] = s.alloc_host<uint8_t>(static_cast<size_t>(mr));
          for (int es = 0; es < 4; ++es) {
            s.eng_host_pinned[b][es] = s.alloc_host<uint16_t>(static_cast<size_t>(mr) * 16u * 96u);
          }
        }
      }

      s.ar_host = s.alloc_host<bf16>(static_cast<size_t>(mr) * static_cast<size_t>(cfg.hidden));
      s.lat_host = s.alloc_host<float>(static_cast<size_t>(mr) * static_cast<size_t>(cfg.moe_hidden));
      s.idx_host = s.alloc_host<int32_t>(static_cast<size_t>(mr) * static_cast<size_t>(cfg.topk));
      s.w_host = s.alloc_host<float>(static_cast<size_t>(mr) * static_cast<size_t>(cfg.topk));
      s.p2p_err_dev = s.alloc_dev<uint32_t>(1);
      if (keep_all_host_for_dyn && any_cold) {
        const size_t dyn_slab = static_cast<size_t>(std::max(4, dyn_cfg.max_promote_per_step)) * (4u << 20);
        s.dyn_stage_bytes = dyn_slab;
        if (!any_integrated && cw[static_cast<size_t>(r)].cold_ram_pinned) {
          s.dyn_streamer.init(*fab, static_cast<size_t>(r), dyn_slab, /*need_third_work_slab=*/false);
        }
        if (!s.dyn_streamer.active()) {
          s.dyn_stage_fallback = s.alloc_dev<uint8_t>(dyn_slab);
        }
        s.dyn_cache.resize(cfg.layers);
        for (int lid = cfg.first_k_dense_replace; lid < cfg.layers; ++lid) {
          const auto &lw = cw[static_cast<size_t>(r)].layers[static_cast<size_t>(lid)];
          if (lw.host_all_experts && lw.hot_experts > 0 && lw.hot_experts < lw.e_local) {
            s.dyn_cache.init_layer(lid, lw.e_local, lw.hot_experts, lw.local_to_slot.data());
          }
        }
      }
      if (any_cold && pf_pcie_stream_opt && !any_integrated) {
        const size_t slab_bytes = pf_stream_slab_mb * 1024u * 1024u;
        if (s.pf_streamer.init(*fab, static_cast<size_t>(r), slab_bytes, /*need_third_work_slab=*/true)) {
          for (int b = 0; b < 2; ++b) {
            s.pf_cold_jobs32_host[b] = s.alloc_host<Hy41Int4Prefill32Job>(static_cast<size_t>(kHy41PfColdMaxJobs));
            s.pf_cold_jobs32_dev[b] = s.alloc_dev<Hy41Int4Prefill32Job>(static_cast<size_t>(kHy41PfColdMaxJobs));
            s.pf_cold_jobs16_host[b] = s.alloc_host<Hy41Int4PrefillJob>(static_cast<size_t>(kHy41PfColdMaxJobs));
            s.pf_cold_jobs16_dev[b] = s.alloc_dev<Hy41Int4PrefillJob>(static_cast<size_t>(kHy41PfColdMaxJobs));
            s.pf_cold_iq_host[b] = s.alloc_host<Hy41IqBatchedJob>(static_cast<size_t>(kHy41PfColdMaxJobs));
            s.pf_cold_iq_dev[b] = s.alloc_dev<Hy41IqBatchedJob>(static_cast<size_t>(kHy41PfColdMaxJobs));
            s.pf_cold_iq32_host[b] = s.alloc_host<Hy41IqPrefill32Job>(static_cast<size_t>(kHy41PfColdMaxJobs));
            s.pf_cold_iq32_dev[b] = s.alloc_dev<Hy41IqPrefill32Job>(static_cast<size_t>(kHy41PfColdMaxJobs));
            s.pf_cold_jobs64_host[b] = s.alloc_host<Hy41Int4Prefill64Job>(128u);
            s.pf_cold_jobs64_dev[b] = s.alloc_dev<Hy41Int4Prefill64Job>(128u);
            s.pf_cold_iq64_host[b] = s.alloc_host<Hy41IqPrefill64Job>(128u);
            s.pf_cold_iq64_dev[b] = s.alloc_dev<Hy41IqPrefill64Job>(128u);
            s.pf_cold_i4_host[b] = s.alloc_host<Hy41Int4BatchedJob>(static_cast<size_t>(kHy41PfColdMaxJobs));
            s.pf_cold_i4_dev[b] = s.alloc_dev<Hy41Int4BatchedJob>(static_cast<size_t>(kHy41PfColdMaxJobs));
          }
          s.pf_groups.reserve(128);
          s.pf_group_ces.reserve(512);
          s.pf_group_spans.reserve(512);
        }
      }
      s.q->memset(s.p2p_err_dev, 0, sizeof(uint32_t)).wait();

      if (cw[static_cast<size_t>(r)].lm_head_vpc > 0) {
        s.logits_f32 = s.slice_arena<float>(plan.logits_f32);
        s.picks_dev = s.alloc_dev<int32_t>(static_cast<size_t>(logits_rows));
        s.picks_val_dev = s.alloc_dev<float>(static_cast<size_t>(logits_rows));
      }
      if (r == 0) {
        s.h_norm_f32_dev = s.slice_arena<float>(plan.h_norm_f32_dev);
        if (cpu_moe) {
          s.cpu_lat_in_host = s.alloc_host<uint16_t>(static_cast<size_t>(mr) * static_cast<size_t>(cfg.moe_hidden));
          s.cpu_lat_out_host = s.alloc_host<float>(static_cast<size_t>(mr) * static_cast<size_t>(cfg.moe_hidden));
          if (use_cold_fastpath && use_cold_direct_add &&
              qs[0]->is_in_order() && qs[0]->get_device().has(sycl::aspect::usm_host_allocations)) {
            const size_t direct_elems =
                static_cast<size_t>(CardScratch::kCpuDirectMaxRows) * static_cast<size_t>(cfg.moe_hidden);
            s.cpu_lat_out_direct[0] = s.alloc_host<float>(direct_elems);
            s.cpu_lat_out_direct[1] = s.alloc_host<float>(direct_elems);
            s.cpu_out_direct_ready = true;
          }
          s.cpu_lat_out_dev = s.slice_arena<float>(plan.cpu_lat_out_dev);
        }
        if (!dfly_path.empty()) {
          s.slot_h_norm_bf16 = s.alloc_dev<bf16>(static_cast<size_t>(opt.slots) * static_cast<size_t>(cfg.hidden));
          for (int dl = 0; dl < 5; ++dl) {
            s.dfly_lat_dev[dl] = s.alloc_dev<float>(static_cast<size_t>(mr) * 576u);
          }
          if (dfly_gpu && env_flag_on("XEN_HY41_DFLY_FULL_GRAPH", false) && !cw[0].embed_host_bf16.empty() &&
              qs[0]->get_device().has(sycl::aspect::usm_host_allocations)) {
            s.embed_usm_host = s.alloc_host<uint16_t>(cw[0].embed_host_bf16.size());
            std::memcpy(s.embed_usm_host, cw[0].embed_host_bf16.data(), cw[0].embed_host_bf16.size() * sizeof(uint16_t));
            qs[0]->wait();
          }
        }
      }

      // Allocate 30 SWA rollback-safe ring-buffer KV caches (BF16, tiny ~17 MiB total!)
      const int n_swa = cfg.n_swa_layers();
      s.swa_kv_bf16.resize(static_cast<size_t>(n_swa));
      for (int i = 0; i < n_swa; ++i) {
        s.swa_kv_bf16[static_cast<size_t>(i)] =
            s.alloc_dev<bf16>(static_cast<size_t>(opt.slots) * static_cast<size_t>(swa_ring_cap) * 576u, /*is_kv=*/true);
      }

      // Allocate 12 global DSA MLA KV caches (INT8 or INT4-g32!)
      const int n_dsa = cfg.n_dsa_layers();
      if (opt.kv_mode == 0) {
        s.dsa_kv_i8.resize(static_cast<size_t>(n_dsa));
        s.dsa_kv_s_f32.resize(static_cast<size_t>(n_dsa));
        for (int i = 0; i < n_dsa; ++i) {
          s.dsa_kv_i8[static_cast<size_t>(i)] =
              s.alloc_dev<int8_t>(static_cast<size_t>(opt.slots) * static_cast<size_t>(opt.max_ctx) * 576u, /*is_kv=*/true);
          s.dsa_kv_s_f32[static_cast<size_t>(i)] =
              s.alloc_dev<float>(static_cast<size_t>(opt.slots) * static_cast<size_t>(opt.max_ctx), /*is_kv=*/true);
        }
      } else {
        s.dsa_kv_i4.resize(static_cast<size_t>(n_dsa));
        s.dsa_kv_i4_s.resize(static_cast<size_t>(n_dsa));
        for (int i = 0; i < n_dsa; ++i) {
          s.dsa_kv_i4[static_cast<size_t>(i)] =
              s.alloc_dev<uint8_t>(static_cast<size_t>(opt.slots) * static_cast<size_t>(opt.max_ctx) * 288u, /*is_kv=*/true);
          s.dsa_kv_i4_s[static_cast<size_t>(i)] =
              s.alloc_dev<uint16_t>(static_cast<size_t>(opt.slots) * static_cast<size_t>(opt.max_ctx) * 18u, /*is_kv=*/true);
        }
      }

      // Allocate 12 DSA Compressed Sparse Indexer caches & scratch (only if checkpoint has indexer tensors!)
      if (n_swa > 0) {
        s.swa_kv_ptrs_dev = s.alloc_dev<bf16 *>(static_cast<size_t>(n_swa));
        s.q->memcpy(s.swa_kv_ptrs_dev, s.swa_kv_bf16.data(), static_cast<size_t>(n_swa) * sizeof(bf16 *)).wait();
      }
      if (n_dsa > 0) {
        if (opt.kv_mode == 0) {
          s.dsa_i8_ptrs_dev = s.alloc_dev<int8_t *>(static_cast<size_t>(n_dsa));
          s.dsa_s_ptrs_dev = s.alloc_dev<float *>(static_cast<size_t>(n_dsa));
          s.q->memcpy(s.dsa_i8_ptrs_dev, s.dsa_kv_i8.data(), static_cast<size_t>(n_dsa) * sizeof(int8_t *)).wait();
          s.q->memcpy(s.dsa_s_ptrs_dev, s.dsa_kv_s_f32.data(), static_cast<size_t>(n_dsa) * sizeof(float *)).wait();
        } else {
          s.dsa_i4_ptrs_dev = s.alloc_dev<uint8_t *>(static_cast<size_t>(n_dsa));
          s.dsa_i4s_ptrs_dev = s.alloc_dev<uint16_t *>(static_cast<size_t>(n_dsa));
          s.q->memcpy(s.dsa_i4_ptrs_dev, s.dsa_kv_i4.data(), static_cast<size_t>(n_dsa) * sizeof(uint8_t *)).wait();
          s.q->memcpy(s.dsa_i4s_ptrs_dev, s.dsa_kv_i4_s.data(), static_cast<size_t>(n_dsa) * sizeof(uint16_t *)).wait();
        }
      }
      if (rank_has_idx) {
        s.idx_tail_keys.resize(static_cast<size_t>(n_dsa));
        s.idx_group_keys.resize(static_cast<size_t>(n_dsa));
        for (int i = 0; i < n_dsa; ++i) {
          s.idx_tail_keys[static_cast<size_t>(i)] =
              s.alloc_dev<bf16>(static_cast<size_t>(opt.slots) * 16u * 128u, /*is_kv=*/true);
          s.idx_group_keys[static_cast<size_t>(i)] =
              s.alloc_dev<bf16>(static_cast<size_t>(opt.slots) * static_cast<size_t>(max_groups) * 128u, /*is_kv=*/true);
        }
        s.idx_q = s.slice_arena<bf16>(plan.idx_q);
        // Keep idx_k_tok & idx_k_norm persistent (0.5 MiB total @ tile=1024) so Model::accept() fallback never touches arena!
        s.idx_k_tok = s.alloc_dev<bf16>(static_cast<size_t>(attn_mr) * 128u);
        s.idx_k_tok_tree.resize(static_cast<size_t>(n_dsa), nullptr);
        for (int i = 0; i < n_dsa; ++i) s.idx_k_tok_tree[static_cast<size_t>(i)] = s.alloc_dev<bf16>(16u * 128u);
        {
          std::vector<Hy41IdxTreeLayerDesc> h_descs;
          h_descs.reserve(static_cast<size_t>(n_dsa));
          for (int lid = 0; lid < cfg.layers; ++lid) {
            if (cfg.is_swa_layer(lid)) continue;
            const auto &lw = cw[static_cast<size_t>(r)].layers[static_cast<size_t>(lid)];
            if (!lw.has_indexer) continue;
            const int cslot = cfg.dsa_slot(lid);
            Hy41IdxTreeLayerDesc d{};
            d.saved_k_tok = s.idx_k_tok_tree[static_cast<size_t>(cslot)];
            d.k_norm_w = lw.idx_k_norm;
            d.comp_val_w = lw.idx_comp_val_w;
            d.comp_gate_w = lw.idx_comp_gate_w;
            d.comp_pos_bias = lw.idx_comp_pos_bias;
            d.comp_norm_w = lw.idx_comp_norm_w;
            d.tail_keys_ring16 = s.idx_tail_keys[static_cast<size_t>(cslot)];
            d.group_keys_cache = s.idx_group_keys[static_cast<size_t>(cslot)];
            h_descs.push_back(d);
          }
          if (!h_descs.empty()) {
            s.n_idx_tree_descs = static_cast<int>(h_descs.size());
            s.idx_tree_descs_dev = s.alloc_dev<Hy41IdxTreeLayerDesc>(h_descs.size());
            s.q->memcpy(s.idx_tree_descs_dev, h_descs.data(), h_descs.size() * sizeof(Hy41IdxTreeLayerDesc)).wait();
          }
        }
        s.idx_k_norm = s.alloc_dev<bf16>(static_cast<size_t>(attn_mr) * 128u);
        s.idx_hw = s.slice_arena<float>(plan.idx_hw);
        s.idx_q_tile = rank_idx_q_tile;
        s.idx_scores = s.slice_arena<float>(plan.idx_scores);
        s.idx_topk_out = s.slice_arena<int32_t>(plan.idx_topk_out);
        s.idx_anchor_2048 = s.alloc_dev<int32_t>(2048u);
      }
      if (r == 0) {
        std::fprintf(stderr,
                     "hy41: CardScratch arena=%.1f MiB + persistent=%.1f MiB = %.1f MiB/card "
                     "(saved %.1f MiB vs unaliased, mr=%d attn_tile=%d dense_tile=%d alias=%s)\n",
                     static_cast<double>(plan.arena_bytes) / 1048576.0,
                     static_cast<double>(plan.persistent_bytes) / 1048576.0,
                     static_cast<double>(plan.total_scratch_bytes) / 1048576.0,
                     static_cast<double>(plan.saved_bytes) / 1048576.0,
                     mr, attn_mr, dense_mr, use_scratch_alias ? "on" : "off");
      }
    }

    // Load DFly2.1 5-layer KV/Index-shared speculative drafter if enabled & present
    if (!dfly_path.empty()) {
      Dfly21SharedLmHead shared_lm{};
      const Dfly21SharedLmHead *shared_lm_ptr = nullptr;
      if (dfly_gpu && tp == 1 && !cw[0].lm_head_sharded && cw[0].lm_head_vpc == cfg.vocab &&
          cw[0].lm_head_w.fmt == DenseFmt::q8_g32 && cw[0].lm_head_w.vnni &&
          cw[0].lm_head_w.i8_w != nullptr && cw[0].lm_head_w.i8_sc != nullptr && !lm_head_ref_rows.empty()) {
        shared_lm.d_vnni_w = cw[0].lm_head_w.i8_w;
        shared_lm.d_vnni_sc_u16 = reinterpret_cast<const uint16_t *>(cw[0].lm_head_w.i8_sc);
        shared_lm.vocab = cfg.vocab;
        shared_lm.hidden = cfg.hidden;
        shared_lm.h_ref_rows_bf16 = lm_head_ref_rows.data();
        shared_lm.h_ref_n_rows = static_cast<int>(lm_head_ref_rows.size() / static_cast<size_t>(cfg.hidden));
        shared_lm_ptr = &shared_lm;
      }
      dfly21 = std::make_unique<Hy41Dfly21Drafter>(dfly_gpu ? qs[0] : nullptr, dfly_path, !dfly_gpu, 16,
                                                   opt.drafter_int4, shared_lm_ptr);
      if (!dfly21->stats().cpu_mode) {
        const int rcap = (opt.slots > 8) ? 1024 : Hy41Dfly21Drafter::kDefaultRingCap;
        dfly21->init_gpu_kv_ring(opt.slots, rcap);
        // V4 Causal Tail single-graph path uses pinned USM host embed table (0.000 GiB GPU VRAM!).
        if (dfly21->has_v4_causal_tail() && cs[0].embed_usm_host == nullptr && !cw[0].embed_host_bf16.empty() &&
            qs[0]->get_device().has(sycl::aspect::usm_host_allocations)) {
          cs[0].embed_usm_host = cs[0].alloc_host<uint16_t>(cw[0].embed_host_bf16.size());
          std::memcpy(cs[0].embed_usm_host, cw[0].embed_host_bf16.data(), cw[0].embed_host_bf16.size() * sizeof(uint16_t));
          qs[0]->wait();
        }
      } else {
        slot_h_final.assign(static_cast<size_t>(opt.slots), std::vector<float>(static_cast<size_t>(cfg.hidden), 0.0f));
        slot_dfly_kv.resize(static_cast<size_t>(opt.slots));
      }
      const auto &dst = dfly21->stats();
      std::fprintf(stderr,
                   "hy41: DFly2.1 drafter loaded (%s, mode=%s%s, v4_tail=%s, ring=%d, depth=%d, cut=%.3f, adaptive_cut=%.3f, GPU=%.2f GiB, host=%.2f GiB, %.2fs)\n",
                   dfly_path.c_str(), dst.cpu_mode ? "CPU (0 VRAM)" : "GPU XMX-Q8+INT4+Ring",
                   dst.shared_lm_head ? "+SharedLM" : "",
                   dst.has_v4_tail ? "ON" : "off",
                   dfly21->gpu_kv_ring_cap(),
                   opt.drafter_depth, opt.drafter_cut, opt.drafter_adaptive_cut,
                   static_cast<double>(dst.gpu_bytes) / 1073741824.0,
                   static_cast<double>(dst.host_bytes) / 1073741824.0, dst.load_seconds);
    }

    slot_pos.assign(static_cast<size_t>(opt.slots), 0);
    slot_prev1.assign(static_cast<size_t>(opt.slots), cfg.engram_pad_id);
    slot_prev2.assign(static_cast<size_t>(opt.slots), cfg.engram_pad_id);
    slot_tree_parents.resize(static_cast<size_t>(opt.slots));
    {
      uint64_t h = 0x517cc1b727220a95ull ^ static_cast<uint64_t>(model::KvSpill::kLayoutVersion);
      auto mix = [&](uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      };
      mix(static_cast<uint64_t>(cfg.vocab));
      mix(static_cast<uint64_t>(cfg.layers));
      mix(static_cast<uint64_t>(opt.kv_mode));
      mix(static_cast<uint64_t>(opt.max_ctx));
      mix(static_cast<uint64_t>(swa_ring_cap));
      mix(static_cast<uint64_t>(dfly21 ? 1 : 0));
      for (unsigned char ch : opt.model_dir) mix(ch);
      spill_tag = h;
    }
    use_ar_fuse_next = env_flag_on("XEN_HY41_AR_FUSE_NEXT", true);
    use_tp1_fuse_next = env_flag_on("XEN_HY41_TP1_FUSE_NEXT", true);
    use_fuse_mla_merge = env_flag_on("XEN_HY41_FUSE_MLA_MERGE", true);
    use_dec_attn_xmx = env_flag_on("XEN_HY41_DEC_ATTN_XMX", true);
    use_fuse_qb_kv_idx = env_flag_on("XEN_HY41_FUSE_QB_KV_IDX", true);
    use_fuse_engram_ihc = env_flag_on("XEN_HY41_FUSE_ENGRAM_IHC", true);
    if (const char *ez = std::getenv("XEN_HY41_ZE_MAX_NODES"); ez && *ez) {
      ze_max_nodes = std::clamp(std::atoi(ez), 5, 16);
    }
    if (const char *et = std::getenv("XEN_HY41_ZE_TAU"); et && *et) {
      ze_tau = std::clamp(static_cast<float>(std::atof(et)), 0.05f, 0.99f);
    }
    gpu_sampler = std::make_unique<TpGpuSampler>();
    if (cw[0].lm_head_sharded) {
      gpu_sampler->init(qs, std::min(mr, TpGpuSampler::kMaxRows));
    } else {
      gpu_sampler->init({qs[0]}, std::min(mr, TpGpuSampler::kMaxRows));
    }

    if (const char *dt = std::getenv("XEN_HY41_DUMP_TAPS"); dt && *dt) dump_taps_path = dt;

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (any_cold && pf_pcie_stream_opt && !any_integrated) {
      bool all_ok = true;
      for (int r = 0; r < tp; ++r) {
        if (!cs[static_cast<size_t>(r)].pf_streamer.active()) all_ok = false;
      }
      if (all_ok) {
        pf_pcie_stream_active = true;
      } else {
        for (int r = 0; r < tp; ++r) cs[static_cast<size_t>(r)].pf_streamer.shutdown(*fab);
        pf_pcie_stream_active = false;
      }
    }
    if (keep_all_host_for_dyn && any_cold) {
      dyn_cache_active = true;
      std::fprintf(stderr,
                   "hy41: dyn_cache ON (W-TinyLFU=%d, tok_w=%d, thresh=%d, max_promote=%d/layer, min_idle=%d, prefill_seed=%d, dma=%s)\n",
                   dyn_cfg.use_tinylfu ? 1 : 0, dyn_cfg.token_weighted_cold ? 1 : 0, dyn_cfg.promote_thresh,
                   dyn_cfg.max_promote_per_step, dyn_cfg.min_idle_age,
                   dyn_prefill_seed_on ? dyn_cfg.prefill_max_promote : 0,
                   cs[0].dyn_streamer.active() ? "L0-BCS-async" : "SYCL-queue");
    }
    std::fprintf(stderr,
                 "hy41: loaded TP=%d (EP experts/card=%d, hot_vram=%d, cold_ram=%d, hot_ranker=%s[%.1f%%], "
                 "dense=%s, experts=%s, cpu_moe=%s, pf_bcs_stream=%s, p2p_ar=%s, graphs=%s) in %.2fs | "
                 "card0 weights=%.2f GiB, kv=%.2f GiB, cold_ram=%.2f GiB | engram=%s (%s)\n",
                 tp, cw[0].layers[1].e_local, cw[0].layers[1].hot_experts,
                 cw[0].layers[1].e_local - cw[0].layers[1].hot_experts,
                 cw[0].used_hot_ranker ? "hy41.xrc" : "seq", cw[0].avg_hot_hit_rate * 100.0,
                 cw[0].dense_quant_label.c_str(),
                 cw[0].has_any_iq_experts ? "Wave2-IQ-XMX" : "INT4-g128",
                 cpu_moe ? (cpu_moe->using_avx2() ? "EPYC-AVX2" : "CPU-scalar") : "off",
                 pf_pcie_stream_active ? "on" : "off",
                 use_p2p_ar ? (use_wire_i8 ? "L0-P2P-WIRE_I8" : "L0-P2P-BF16") : "host-pinned",
                 use_graphs ? ((!any_cold && use_gpu_route) ? "L0-42L-single" : "L0-per-layer") : "off",
                 secs,
                 static_cast<double>(cw[0].vram_weights_bytes) / 1073741824.0,
                 static_cast<double>(cs[0].kv_bytes) / 1073741824.0,
                 static_cast<double>(cw[0].host_cold_expert_bytes) / 1073741824.0,
                 engram.dir().c_str(), engram.backend() == EngramBackend::mmap ? "mmap" : "pread");
  }

  ~Impl() {
    full_graphs.clear();
    hybrid_graphs.clear();
    spill_.close();
    if (fab) {
      fab->drain();
      for (int r = 0; r < tp; ++r) {
        auto &s = cs[static_cast<size_t>(r)];
        for (int b = 0; b < 2; ++b) {
          if (s.bcs_ev[b]) { zeEventDestroy(s.bcs_ev[b]); s.bcs_ev[b] = nullptr; }
        }
        if (s.bcs_epool) { zeEventPoolDestroy(s.bcs_epool); s.bcs_epool = nullptr; }
        if (s.bcs_list) { zeCommandListDestroy(s.bcs_list); s.bcs_list = nullptr; }
        if (dyn_cache_active && r == 0) {
          std::fprintf(stderr, "hy41: %s\n", s.dyn_cache.format_telemetry().c_str());
        }
        s.dyn_repack_valid[0] = s.dyn_repack_valid[1] = false;
        s.dyn_streamer.shutdown(*fab);
        s.pf_repack_valid[0] = s.pf_repack_valid[1] = false;
        s.pf_grp_done_valid[0] = s.pf_grp_done_valid[1] = false;
        s.pf_streamer.shutdown(*fab);
      }
      for (int r = 0; r < 4; ++r) {
        if (p2p_mb[r]) {
          fab->release(p2p_mb[r]);
          p2p_mb[r] = nullptr;
        }
      }
    }
  }

  P2pMailboxPtrs make_p2p(int rank, int parity) const {
    P2pMailboxPtrs p;
    for (int i = 0; i < 4; ++i) p.mb[i] = p2p_mb[i];
    p.err_flag = cs[static_cast<size_t>(rank)].p2p_err_dev;
    p.rank = rank;
    p.tp = tp;
    p.parity = parity;
    p.slot_words = p2p_slot_words;
    return p;
  }

  void lin(sycl::queue &q, CardScratch & /*s*/, int rows, int N, int K,
           const bf16 *X, const LinearW &W, const bf16 *bias,
           bf16 *out_bf16, float *out_f32 = nullptr, bool add_to_out = false) const {
    k_linear(q, rows, N, K, X, W, bias, out_bf16, out_f32, add_to_out);
  }

  // AllReduce [rows, dim] BF16 across all `tp` ranks:
  //   - rows <= 16 && WIRE_I8 && direct P2P -> INT8-g32 2-hop P2P ESIMD mailbox (2.83x less PCIe bytes!)
  //   - rows <= kMaxP2pRows && direct P2P   -> BF16 2-hop P2P ESIMD mailbox!
  //   - cross-RC / huge rows                -> host-pinned fallback!
  void allreduce_bf16(int rows, int dim, bf16 *(CardScratch::*field), int fixed_parity = -1) {
    if (tp == 1) return;
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    // Hardware Level-Zero BCS DMA AllReduce for prefill chunks (rows > 16): full PCIe DMA burst, zero Xe-core spin!
    if (bulk_bcs_on_ && rows > 16 && rows <= p2p_max_rows && dim == cfg.hidden && cs[0].bcs_list != nullptr) {
      const size_t bytes = n * sizeof(bf16);
      for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();
      if (tp == 2) {
        for (int r = 0; r < 2; ++r) {
          auto &s = cs[static_cast<size_t>(r)];
          auto &p = cs[static_cast<size_t>(r ^ 1)];
          zeEventHostReset(s.bcs_ev[0]);
          zeCommandListAppendMemoryCopy(s.bcs_list, p.bcs_recv[0], s.*field, bytes, s.bcs_ev[0], 0, nullptr);
        }
        for (int r = 0; r < 2; ++r) zeEventHostSynchronize(cs[static_cast<size_t>(r)].bcs_ev[0], UINT64_MAX);
        for (int r = 0; r < 2; ++r) {
          auto &s = cs[static_cast<size_t>(r)];
          k_add_bf16(*qs[static_cast<size_t>(r)], static_cast<int>(n), s.*field, s.bcs_recv[0], s.*field);
        }
        return;
      } else if (tp == 4) {
        // 2-hop recursive halving/doubling over BCS: Hop 0 (r <-> r^1), Hop 1 (r <-> r^2)
        for (int r = 0; r < 4; ++r) {
          auto &s = cs[static_cast<size_t>(r)];
          auto &p = cs[static_cast<size_t>(r ^ 1)];
          zeEventHostReset(s.bcs_ev[0]);
          zeCommandListAppendMemoryCopy(s.bcs_list, p.bcs_recv[0], s.*field, bytes, s.bcs_ev[0], 0, nullptr);
        }
        for (int r = 0; r < 4; ++r) zeEventHostSynchronize(cs[static_cast<size_t>(r)].bcs_ev[0], UINT64_MAX);
        for (int r = 0; r < 4; ++r) {
          auto &s = cs[static_cast<size_t>(r)];
          k_add_bf16(*qs[static_cast<size_t>(r)], static_cast<int>(n), s.*field, s.bcs_recv[0], s.*field);
        }
        for (int r = 0; r < 4; ++r) qs[static_cast<size_t>(r)]->wait();
        for (int r = 0; r < 4; ++r) {
          auto &s = cs[static_cast<size_t>(r)];
          auto &p = cs[static_cast<size_t>(r ^ 2)];
          zeEventHostReset(s.bcs_ev[1]);
          zeCommandListAppendMemoryCopy(s.bcs_list, p.bcs_recv[1], s.*field, bytes, s.bcs_ev[1], 0, nullptr);
        }
        for (int r = 0; r < 4; ++r) zeEventHostSynchronize(cs[static_cast<size_t>(r)].bcs_ev[1], UINT64_MAX);
        for (int r = 0; r < 4; ++r) {
          auto &s = cs[static_cast<size_t>(r)];
          k_add_bf16(*qs[static_cast<size_t>(r)], static_cast<int>(n), s.*field, s.bcs_recv[1], s.*field);
        }
        return;
      } else if (tp == 3) {
        for (int r = 0; r < 3; ++r) {
          auto &s = cs[static_cast<size_t>(r)];
          auto &p1 = cs[static_cast<size_t>((r + 1) % 3)];
          auto &p2 = cs[static_cast<size_t>((r + 2) % 3)];
          zeEventHostReset(s.bcs_ev[0]);
          zeEventHostReset(s.bcs_ev[1]);
          zeCommandListAppendMemoryCopy(s.bcs_list, p1.bcs_recv[0], s.*field, bytes, s.bcs_ev[0], 0, nullptr);
          zeCommandListAppendMemoryCopy(s.bcs_list, p2.bcs_recv[1], s.*field, bytes, s.bcs_ev[1], 0, nullptr);
        }
        for (int r = 0; r < 3; ++r) {
          zeEventHostSynchronize(cs[static_cast<size_t>(r)].bcs_ev[0], UINT64_MAX);
          zeEventHostSynchronize(cs[static_cast<size_t>(r)].bcs_ev[1], UINT64_MAX);
        }
        for (int r = 0; r < 3; ++r) {
          auto &s = cs[static_cast<size_t>(r)];
          k_add_bf16(*qs[static_cast<size_t>(r)], static_cast<int>(n), s.*field, s.bcs_recv[0], s.*field);
          k_add_bf16(*qs[static_cast<size_t>(r)], static_cast<int>(n), s.*field, s.bcs_recv[1], s.*field);
        }
        return;
      }
    }
    if (use_p2p_ar && rows <= p2p_max_rows && (n % 64u) == 0u &&
        static_cast<uint32_t>(n / 2u) <= p2p_slot_words) {
      const int par = (fixed_parity >= 0) ? fixed_parity : static_cast<int>(p2p_seq++ % 3u);
      const bool i8 = use_wire_i8 && (rows <= p2p_max_rows) && ((n % 128u) == 0u);
      for (int r = 0; r < tp; ++r) {
        auto &s = cs[static_cast<size_t>(r)];
        if (i8) {
          k_p2p_allreduce_i8(*qs[static_cast<size_t>(r)], make_p2p(r, par), static_cast<int>(n), s.*field, s.*field);
        } else {
          k_p2p_allreduce_bf16(*qs[static_cast<size_t>(r)], make_p2p(r, par), static_cast<int>(n), s.*field, s.*field);
        }
      }
      return;
    }
    for (int r = 0; r < tp; ++r) {
      qs[static_cast<size_t>(r)]->memcpy(cs[static_cast<size_t>(r)].ar_host, cs[static_cast<size_t>(r)].*field, n * 2);
    }
    for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();
    bf16 *dst = cs[0].ar_host;
    if (use_host_ar_fast) {
      static_assert(sizeof(bf16) == sizeof(uint16_t), "hy41: bf16 must be 16 bits");
      if (tp <= 8) {
        uint16_t *ptrs[8] = {};
        for (int r = 0; r < tp; ++r) {
          ptrs[r] = reinterpret_cast<uint16_t *>(cs[static_cast<size_t>(r)].ar_host);
        }
        if (host_ar_pool) {
          host_ar_pool->reduce_sum_bf16(ptrs, tp, n);
        } else {
          hy41_host_allreduce_bf16_range(ptrs, tp, 0u, n);
        }
      } else {
        std::vector<uint16_t *> vptrs(static_cast<size_t>(tp));
        for (int r = 0; r < tp; ++r) {
          vptrs[static_cast<size_t>(r)] = reinterpret_cast<uint16_t *>(cs[static_cast<size_t>(r)].ar_host);
        }
        if (host_ar_pool) {
          host_ar_pool->reduce_sum_bf16(vptrs.data(), tp, n);
        } else {
          hy41_host_allreduce_bf16_range(vptrs.data(), tp, 0u, n);
        }
      }
    } else {
      for (size_t i = 0; i < n; ++i) {
        float acc = static_cast<float>(dst[i]);
        for (int r = 1; r < tp; ++r) acc += static_cast<float>(cs[static_cast<size_t>(r)].ar_host[i]);
        dst[i] = bf16(acc);
      }
    }
    for (int r = 0; r < tp; ++r) {
      qs[static_cast<size_t>(r)]->memcpy(cs[static_cast<size_t>(r)].*field, dst, n * 2);
    }
    for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();
  }

  // Dispatch batched ESIMD hot VRAM experts + overlapped EPYC AVX2+FMA cold RAM experts!
  // Respects Hy41HotRanker's lw.local_to_slot mapping seamlessly (slot < hot_experts -> VRAM, else host RAM!).
  bool run_moe_experts(int lid, int rows,
                       const int32_t *e_off, const int32_t *e_cnt,
                       const int32_t *e_tok_flat, const float *e_wt_flat,
                       bool lat_in_pre_copied = false,
                       const std::vector<int32_t> *active_exps = nullptr,
                       bool is_prefill = false) {
    const size_t gu_pk_e = static_cast<size_t>(2 * cfg.moe_intermediate) * static_cast<size_t>(cfg.moe_hidden / 8);
    const size_t gu_sc_e = static_cast<size_t>(2 * cfg.moe_intermediate) * static_cast<size_t>(cfg.moe_hidden / 128);
    const size_t dn_pk_e = static_cast<size_t>(cfg.moe_hidden) * static_cast<size_t>(cfg.moe_intermediate / 8);
    const size_t dn_sc_e = static_cast<size_t>(cfg.moe_hidden) * static_cast<size_t>(cfg.moe_intermediate / 128);

    const bool use_pf_pcie_stream = pf_pcie_stream_active && (rows >= pf_stream_min_rows);
    // 1) Collect ALL cold-expert CPU jobs across all ranks (zero per-layer heap allocs, O(rows*8) sparse when active_exps != nullptr!)
    auto &cpu_jobs = pf_cpu_jobs_buf;
    cpu_jobs.clear();
    if (cpu_moe && !use_pf_pcie_stream) {
      if (cpu_jobs.capacity() < 64u) cpu_jobs.reserve(64u);
      auto push_cold = [&](const LayerWeights &lw, int loc_e, int g_e) {
        const int slot = lw.local_to_slot[static_cast<size_t>(loc_e)];
        if (slot >= 0 && slot < lw.hot_experts) return;
        const int nt = e_cnt[g_e];
        if (nt <= 0) return;
        const int32_t *toks = e_tok_flat + e_off[g_e];
        const float *wts = e_wt_flat + e_off[g_e];
        const int ce = lw.host_all_experts ? loc_e : (slot - lw.hot_experts);
        Hy41CpuExpertJob job;
        job.gu_fmt = static_cast<uint8_t>(lw.gu_fmt);
        job.dn_fmt = static_cast<uint8_t>(lw.dn_fmt);
        if (hy41_fmt_is_iq(lw.gu_fmt)) {
          job.gu_iq_raw = lw.gu_iq_raw_host + static_cast<size_t>(ce) * lw.gu_iq_expert_bytes;
        } else {
          job.gu_packed = lw.gu_packed_host + static_cast<size_t>(ce) * gu_pk_e;
          job.gu_scale_bf16 = reinterpret_cast<const uint16_t *>(lw.gu_scale_host + static_cast<size_t>(ce) * gu_sc_e);
        }
        if (hy41_fmt_is_iq(lw.dn_fmt)) {
          job.dn_iq_raw = lw.dn_iq_raw_host + static_cast<size_t>(ce) * lw.dn_iq_expert_bytes;
        } else {
          job.dn_packed = lw.dn_packed_host + static_cast<size_t>(ce) * dn_pk_e;
          job.dn_scale_bf16 = reinterpret_cast<const uint16_t *>(lw.dn_scale_host + static_cast<size_t>(ce) * dn_sc_e);
        }
        job.tok_pos = toks;
        job.tok_w = wts;
        job.n_tok = nt;
        cpu_jobs.push_back(job);
      };
      for (int rank = 0; rank < tp; ++rank) {
        const auto &lw = cw[static_cast<size_t>(rank)].layers[static_cast<size_t>(lid)];
        if (active_exps != nullptr) {
          for (int g_e : *active_exps) {
            if (g_e >= lw.e_begin && g_e < lw.e_begin + lw.e_local) {
              push_cold(lw, g_e - lw.e_begin, g_e);
            }
          }
        } else {
          for (int loc_e = 0; loc_e < lw.e_local; ++loc_e) {
            push_cold(lw, loc_e, lw.e_begin + loc_e);
          }
        }
      }
      if (!cpu_jobs.empty() && !lat_in_pre_copied) {
        qs[0]->memcpy(cs[0].cpu_lat_in_host, cs[0].lat_in,
                      static_cast<size_t>(rows) * static_cast<size_t>(cfg.moe_hidden) * 2).wait();
      }
    }

    // 2) Concurrently dispatch ALL hot VRAM experts on ALL `tp` GPUs:
    // Prefer batched INT4-SOA16-XMX ESIMD (0 oneDNN, 0 BF16 weight dequant, 3 launches/layer!) over serial oneDNN loop;
    // keep XEN_HY41_MOE_PF_ONEDNN=1 opt-in fallback for legacy non-SOA16 weights.
    static const bool use_moe_pf_onednn_env = env_flag_on("XEN_HY41_MOE_PF_ONEDNN", false);
    const bool use_moe_pf_onednn = use_moe_pf_onednn_env && (cfg.hadamard_block == 0);
    static const bool use_moe_pf_m32 = env_flag_on("XEN_HY41_MOE_PF_M32", true);
    static const bool use_moe_pf_m64 = env_flag_on("XEN_HY41_MOE_PF_M64", true);
    static const bool use_moe_pf_s8 = env_flag_on("XEN_HY41_MOE_PF_S8", true);
    static const bool use_interleave_hc = env_flag_on("XEN_HY41_PF_INTERLEAVE_HC", true);
    const bool allow_xmx = use_moe_pf_onednn && (rows >= 32) && (rows <= 512);
    static const bool use_moe_iq_pf32 = env_flag_on("XEN_HY41_MOE_IQ_PF32", true);
    const bool do_pf_m32 = (!allow_xmx && rows > 16 && use_moe_pf_m32 && use_moe_pf_s8 &&
                            ((cfg.moe_intermediate / 16) % 8 == 0) && ((cfg.moe_hidden / 16) % 8 == 0));
    const bool do_pf_m64 = (do_pf_m32 && use_moe_pf_m64 && rows >= 512);
    const bool do_pf_iq32 = (rows > 8 && use_moe_iq_pf32 &&
                             ((cfg.moe_intermediate / 16) % 8 == 0) && ((cfg.moe_hidden / 16) % 8 == 0) &&
                             (cfg.moe_hidden % 256 == 0) && (cfg.moe_intermediate % 256 == 0));
    const bool do_pf_iq64 = (do_pf_iq32 && use_moe_pf_m64 && rows >= 512);
    const int job_m_cap = do_pf_m64 ? 64 : (do_pf_m32 ? 32 : 16);
    // Check if ALL ranks can write directly into s.moe_post_in (100% pure-VRAM single-wave INT4 or IQ Pf32 prefill)
    bool all_direct_bf16 = (!allow_xmx && rows > 8 && cpu_jobs.empty());
    if (all_direct_bf16) {
      for (int r = 0; r < tp; ++r) {
        const auto &lw = cw[static_cast<size_t>(r)].layers[static_cast<size_t>(lid)];
        const bool l_iq = hy41_fmt_is_iq(lw.gu_fmt) || hy41_fmt_is_iq(lw.dn_fmt);
        const bool l_i4 = (lw.gu_fmt == Hy41MatrixFmt::int4) || (lw.dn_fmt == Hy41MatrixFmt::int4);
        if (lw.hot_experts < lw.e_local || (l_i4 && !lw.int4_is_soa16) || (l_iq && !do_pf_iq32)) {
          all_direct_bf16 = false;
          break;
        }
        const bool l_iq1 = (lw.gu_fmt == Hy41MatrixFmt::iq1s || lw.gu_fmt == Hy41MatrixFmt::iq1m ||
                            lw.dn_fmt == Hy41MatrixFmt::iq1s || lw.dn_fmt == Hy41MatrixFmt::iq1m);
        const int cap_r = l_iq ? ((do_pf_iq64 && !l_iq1) ? 64 : 32) : job_m_cap;
        const int max_direct_j = (cap_r == 64) ? 128 : 256;
        int nj_est = 0;
        for (int loc_e = 0; loc_e < lw.e_local; ++loc_e) {
          const int nt = e_cnt[lw.e_begin + loc_e];
          if (nt > 0) nj_est += (nt + cap_r - 1) / cap_r;
        }
        if (nj_est > max_direct_j) {
          all_direct_bf16 = false;
          break;
        }
      }
    }
    auto await_repack = [](CardScratch &sc, int b) {
      const int idx = b & 1;
      if (sc.pf_repack_valid[idx]) {
        sc.pf_repack_ev[idx].wait();
        sc.pf_repack_valid[idx] = false;
      }
    };
    auto await_grp_done = [](CardScratch &sc, int b) {
      const int idx = b & 1;
      if (sc.pf_grp_done_valid[idx]) {
        sc.pf_grp_done_ev[idx].wait();
        sc.pf_grp_done_valid[idx] = false;
      }
    };
    auto kick_bcs_group = [&](CardScratch &sc, int b, const rt::ColdExpertGroup &grp) {
      // stage[b] is ONLY read by Repack (never by MoE, which reads `work`!), so wait ONLY on await_repack(b)!
      // This lets BCS Group k+1 DMA overlap 100% with CCS MoE Group k-1/k; pf_cold_*[b] is guarded by await_grp_done(b) in step (c).
      await_repack(sc, b);
      sc.pf_streamer.submit_group(b, sc.pf_group_spans.data() + grp.span_begin, static_cast<size_t>(grp.n_spans));
    };

    const bool moe_pfp = pf_prof.enabled && (rows > 16);
    auto moe_now = []() {
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double t_moe0 = moe_pfp ? moe_now() : 0.0;
    // 2a) When BCS cold streaming is active, deterministically plan cold groups and kick Group 0 DMA
    //     BEFORE launching hot VRAM experts so Group 0 streams over PCIe concurrently with hot MoE compute!
    if (use_pf_pcie_stream) {
      for (int rank = 0; rank < tp; ++rank) {
        auto &q = *qs[static_cast<size_t>(rank)];
        auto &s = cs[static_cast<size_t>(rank)];
        const auto &lw = cw[static_cast<size_t>(rank)].layers[static_cast<size_t>(lid)];
        s.pf_groups.clear();
        const int cold_e = lw.host_all_experts ? lw.e_local : (lw.e_local - lw.hot_experts);
        if (lw.e_local <= lw.hot_experts || !s.pf_streamer.active()) continue;
        if (!q.is_in_order()) {
          throw std::invalid_argument("hy41: BCS cold streaming requires an in-order SYCL queue");
        }
        s.pf_cold_cnt_tmp.assign(static_cast<size_t>(cold_e), 0);
        s.pf_cold_ge_tmp.assign(static_cast<size_t>(cold_e), -1);
        for (int loc_e = 0; loc_e < lw.e_local; ++loc_e) {
          const int slot = lw.local_to_slot[static_cast<size_t>(loc_e)];
          if (slot >= 0 && slot < lw.hot_experts) continue;
          const int ce = lw.host_all_experts ? loc_e : (slot - lw.hot_experts);
          const int g_e = lw.e_begin + loc_e;
          s.pf_cold_cnt_tmp[static_cast<size_t>(ce)] = e_cnt[g_e];
          s.pf_cold_ge_tmp[static_cast<size_t>(ce)] = g_e;
        }
        const bool gu_iq = hy41_fmt_is_iq(lw.gu_fmt);
        const bool dn_iq = hy41_fmt_is_iq(lw.dn_fmt);
        const size_t gu_a_e = gu_iq ? lw.gu_iq_expert_bytes : (gu_pk_e * sizeof(uint32_t));
        const size_t gu_b_e = gu_iq ? 0u : (gu_sc_e * sizeof(bf16));
        const size_t dn_a_e = dn_iq ? lw.dn_iq_expert_bytes : (dn_pk_e * sizeof(uint32_t));
        const size_t dn_b_e = dn_iq ? 0u : (dn_sc_e * sizeof(bf16));
        s.pf_layer_layout = rt::compute_slab_layout(s.pf_streamer.slab_bytes(), gu_a_e, gu_b_e, dn_a_e, dn_b_e, 32);
        rt::ColdExpertHostBases hb{};
        hb.gu_a = gu_iq ? lw.gu_iq_raw_host : reinterpret_cast<const uint8_t *>(lw.gu_packed_host);
        hb.gu_b = gu_iq ? nullptr : reinterpret_cast<const uint8_t *>(lw.gu_scale_host);
        hb.dn_a = dn_iq ? lw.dn_iq_raw_host : reinterpret_cast<const uint8_t *>(lw.dn_packed_host);
        hb.dn_b = dn_iq ? nullptr : reinterpret_cast<const uint8_t *>(lw.dn_scale_host);
        const bool l_iq1 = (lw.gu_fmt == Hy41MatrixFmt::iq1s || lw.gu_fmt == Hy41MatrixFmt::iq1m ||
                            lw.dn_fmt == Hy41MatrixFmt::iq1s || lw.dn_fmt == Hy41MatrixFmt::iq1m);
        const int cold_job_m_cap = (gu_iq || dn_iq) ? ((do_pf_iq64 && !l_iq1) ? 64 : (do_pf_iq32 ? 32 : 8))
                                                    : (do_pf_m64 ? 64 : (do_pf_m32 ? 32 : 16));
        const int cold_max_jobs = (cold_job_m_cap == 64) ? 128 : kHy41PfColdMaxJobs;
        rt::plan_cold_expert_groups(
            s.pf_cold_cnt_tmp.data(), cold_e, s.pf_layer_layout, hb,
            s.pf_streamer.stage_slab(0), s.pf_streamer.stage_slab(1),
            cold_job_m_cap, cold_max_jobs,
            s.pf_groups, s.pf_group_ces, s.pf_group_spans);
        if (!s.pf_groups.empty()) {
          kick_bcs_group(s, 0, s.pf_groups[0]);
        }
      }
    }
    if (moe_pfp) {
      double t1 = moe_now();
      pf_prof.sub_moe_plan_ms += t1 - t_moe0;
      t_moe0 = t1;
    }

    for (int rank = 0; rank < tp; ++rank) {
      auto &q = *qs[static_cast<size_t>(rank)];
      auto &s = cs[static_cast<size_t>(rank)];
      auto &wcard = cw[static_cast<size_t>(rank)];
      const auto &lw = wcard.layers[static_cast<size_t>(lid)];
      const bf16 *lat_in_moe = s.lat_in;
      if (cfg.hadamard_block > 0) {
        if (!q.is_in_order()) throw std::invalid_argument("hy41: hadamard_block requires an in-order SYCL queue");
        kernels::hadamard_transform_bf16(q, s.lat_in, s.lat_in_rot, rows, cfg.moe_hidden, cfg.hadamard_block);
        lat_in_moe = s.lat_in_rot;
      }

      struct XmxExpertSpan {
        int slot;
        int off;
        int nt;
      };
      std::vector<XmxExpertSpan> xmx_spans;
      int pf_flat_n = 0;
      const bool layer_has_iq = hy41_fmt_is_iq(lw.gu_fmt) || hy41_fmt_is_iq(lw.dn_fmt);
      s.pf_hot_interleave_active = false;
      s.pf_hot_interleave_total = 0;
      s.pf_hot_interleave_next = 0;
      s.pf_hot_interleave_slice = 0;
      if (layer_has_iq) {
        const bool need_int4 = (lw.gu_fmt == Hy41MatrixFmt::int4) || (lw.dn_fmt == Hy41MatrixFmt::int4);
        const bool layer_has_iq1 = (lw.gu_fmt == Hy41MatrixFmt::iq1s || lw.gu_fmt == Hy41MatrixFmt::iq1m ||
                                    lw.dn_fmt == Hy41MatrixFmt::iq1s || lw.dn_fmt == Hy41MatrixFmt::iq1m);
        if (do_pf_iq64 && !layer_has_iq1 && (!need_int4 || lw.int4_is_soa16)) {
          pf_iq64_jobs_buf.clear();
          if (need_int4) pf64_jobs_buf.clear();
          for (int loc_e = 0; loc_e < lw.e_local; ++loc_e) {
            const int slot = lw.local_to_slot[static_cast<size_t>(loc_e)];
            if (slot < 0 || slot >= lw.hot_experts) continue;
            const int g_e = lw.e_begin + loc_e;
            const int nt = e_cnt[g_e];
            if (nt <= 0) continue;
            const int32_t *toks = e_tok_flat + e_off[g_e];
            const float *wts = e_wt_flat + e_off[g_e];
            for (int off = 0; off < nt; off += 64) {
              const int cnt = std::min(64, nt - off);
              Hy41IqPrefill64Job qjb{};
              qjb.gu_soa16 = lw.gu_iq_soa16_dev ? (lw.gu_iq_soa16_dev + static_cast<size_t>(slot) * lw.gu_iq_expert_u16) : nullptr;
              qjb.dn_soa16 = lw.dn_iq_soa16_dev ? (lw.dn_iq_soa16_dev + static_cast<size_t>(slot) * lw.dn_iq_expert_u16) : nullptr;
              qjb.n_tok = cnt;
              for (int j = 0; j < cnt; ++j) {
                qjb.tok_pos[j] = toks[off + j];
                qjb.tok_w[j] = wts[off + j];
              }
              pf_iq64_jobs_buf.push_back(qjb);
              if (need_int4) {
                Hy41Int4Prefill64Job ijb{};
                ijb.gu_packed = lw.gu_packed_dev ? (lw.gu_packed_dev + static_cast<size_t>(slot) * gu_pk_e) : nullptr;
                ijb.gu_scale = lw.gu_scale_dev ? (lw.gu_scale_dev + static_cast<size_t>(slot) * gu_sc_e) : nullptr;
                ijb.dn_packed = lw.dn_packed_dev ? (lw.dn_packed_dev + static_cast<size_t>(slot) * dn_pk_e) : nullptr;
                ijb.dn_scale = lw.dn_scale_dev ? (lw.dn_scale_dev + static_cast<size_t>(slot) * dn_sc_e) : nullptr;
                ijb.n_tok = cnt;
                for (int j = 0; j < cnt; ++j) {
                  ijb.tok_pos[j] = toks[off + j];
                  ijb.tok_w[j] = wts[off + j];
                }
                pf64_jobs_buf.push_back(ijb);
              }
            }
          }
          if (moe_pfp && rank == 0) pf_prof.sub_hot_jobs += static_cast<int>(pf_iq64_jobs_buf.size());
          const int post_stride = cfg.moe_hidden + lw.shared_inter_local;
          if (all_direct_bf16) {
            const int nj = static_cast<int>(pf_iq64_jobs_buf.size());
            if (nj > 0) {
              std::memcpy(s.pf_iq_jobs64_host, pf_iq64_jobs_buf.data(), static_cast<size_t>(nj) * sizeof(Hy41IqPrefill64Job));
              q.memcpy(s.pf_iq_jobs64_dev, s.pf_iq_jobs64_host, static_cast<size_t>(nj) * sizeof(Hy41IqPrefill64Job));
              if (need_int4) {
                std::memcpy(s.pf_i4_jobs64_host, pf64_jobs_buf.data(), static_cast<size_t>(nj) * sizeof(Hy41Int4Prefill64Job));
                q.memcpy(s.pf_i4_jobs64_dev, s.pf_i4_jobs64_host, static_cast<size_t>(nj) * sizeof(Hy41Int4Prefill64Job));
              }
            }
            k_hy41_moe_mixed_prefill64_xmx(
                q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                lw.gu_fmt, lw.dn_fmt, &wcard.iq_tables, lat_in_moe,
                need_int4 ? s.pf_i4_jobs64_dev : nullptr, s.pf_iq_jobs64_dev,
                cfg.swiglu_limit, s.moe_act_batch, s.moe_part_batch, s.lat_out_f32, /*zero_out=*/false,
                s.moe_post_in, post_stride, cfg.hadamard_block);
          } else if (pf_iq64_jobs_buf.empty()) {
            q.memset(s.lat_out_f32, 0, static_cast<size_t>(rows) * static_cast<size_t>(cfg.moe_hidden) * 4);
          } else if (use_pf_pcie_stream && use_interleave_hc && !s.pf_groups.empty() && pf_iq64_jobs_buf.size() <= 1024u) {
            const int H = static_cast<int>(pf_iq64_jobs_buf.size());
            const int K = static_cast<int>(s.pf_groups.size());
            std::memcpy(s.pf_iq_jobs64_host, pf_iq64_jobs_buf.data(), static_cast<size_t>(H) * sizeof(Hy41IqPrefill64Job));
            q.memcpy(s.pf_iq_jobs64_dev, s.pf_iq_jobs64_host, static_cast<size_t>(H) * sizeof(Hy41IqPrefill64Job));
            if (need_int4) {
              std::memcpy(s.pf_i4_jobs64_host, pf64_jobs_buf.data(), static_cast<size_t>(H) * sizeof(Hy41Int4Prefill64Job));
              q.memcpy(s.pf_i4_jobs64_dev, s.pf_i4_jobs64_host, static_cast<size_t>(H) * sizeof(Hy41Int4Prefill64Job));
            }
            const int slice = std::clamp((H + K) / (K + 1), 1, 128);
            const int cnt0 = std::min(slice, H);
            k_hy41_moe_mixed_prefill64_xmx(
                q, rows, cnt0, cfg.moe_hidden, cfg.moe_intermediate,
                lw.gu_fmt, lw.dn_fmt, &wcard.iq_tables, lat_in_moe,
                need_int4 ? s.pf_i4_jobs64_dev : nullptr, s.pf_iq_jobs64_dev,
                cfg.swiglu_limit, s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
                /*zero_out=*/true, nullptr, 0, cfg.hadamard_block);
            s.pf_hot_interleave_total = H;
            s.pf_hot_interleave_next = cnt0;
            s.pf_hot_interleave_slice = slice;
            s.pf_hot_interleave_active = true;
            s.pf_hot_interleave_is_iq = true;
            s.pf_hot_interleave_need_int4 = need_int4;
          } else {
            for (size_t b0 = 0; b0 < pf_iq64_jobs_buf.size(); b0 += 1024u) {
              const size_t bn = std::min<size_t>(1024u, pf_iq64_jobs_buf.size() - b0);
              std::memcpy(s.pf_iq_jobs64_host, pf_iq64_jobs_buf.data() + b0, bn * sizeof(Hy41IqPrefill64Job));
              q.memcpy(s.pf_iq_jobs64_dev, s.pf_iq_jobs64_host, bn * sizeof(Hy41IqPrefill64Job));
              if (need_int4) {
                std::memcpy(s.pf_i4_jobs64_host, pf64_jobs_buf.data() + b0, bn * sizeof(Hy41Int4Prefill64Job));
                q.memcpy(s.pf_i4_jobs64_dev, s.pf_i4_jobs64_host, bn * sizeof(Hy41Int4Prefill64Job));
              }
              for (size_t w0 = 0; w0 < bn; w0 += 128u) {
                const int nj = static_cast<int>(std::min<size_t>(128u, bn - w0));
                k_hy41_moe_mixed_prefill64_xmx(
                    q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                    lw.gu_fmt, lw.dn_fmt, &wcard.iq_tables, lat_in_moe,
                    need_int4 ? (s.pf_i4_jobs64_dev + w0) : nullptr, s.pf_iq_jobs64_dev + w0,
                    cfg.swiglu_limit, s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
                    /*zero_out=*/(b0 == 0 && w0 == 0), nullptr, 0, cfg.hadamard_block);
              }
              if (b0 + bn < pf_iq64_jobs_buf.size()) q.wait();
            }
          }
          continue;
        }
        if (do_pf_iq32 && (!need_int4 || lw.int4_is_soa16)) {
          pf_iq32_jobs_buf.clear();
          if (need_int4) pf32_jobs_buf.clear();
          for (int loc_e = 0; loc_e < lw.e_local; ++loc_e) {
            const int slot = lw.local_to_slot[static_cast<size_t>(loc_e)];
            if (slot < 0 || slot >= lw.hot_experts) continue;
            const int g_e = lw.e_begin + loc_e;
            const int nt = e_cnt[g_e];
            if (nt <= 0) continue;
            const int32_t *toks = e_tok_flat + e_off[g_e];
            const float *wts = e_wt_flat + e_off[g_e];
            for (int off = 0; off < nt; off += 32) {
              const int cnt = std::min(32, nt - off);
              Hy41IqPrefill32Job qjb{};
              qjb.gu_soa16 = lw.gu_iq_soa16_dev ? (lw.gu_iq_soa16_dev + static_cast<size_t>(slot) * lw.gu_iq_expert_u16) : nullptr;
              qjb.dn_soa16 = lw.dn_iq_soa16_dev ? (lw.dn_iq_soa16_dev + static_cast<size_t>(slot) * lw.dn_iq_expert_u16) : nullptr;
              qjb.n_tok = cnt;
              for (int j = 0; j < cnt; ++j) {
                qjb.tok_pos[j] = toks[off + j];
                qjb.tok_w[j] = wts[off + j];
              }
              pf_iq32_jobs_buf.push_back(qjb);
              if (need_int4) {
                Hy41Int4Prefill32Job ijb{};
                ijb.gu_packed = lw.gu_packed_dev ? (lw.gu_packed_dev + static_cast<size_t>(slot) * gu_pk_e) : nullptr;
                ijb.gu_scale = lw.gu_scale_dev ? (lw.gu_scale_dev + static_cast<size_t>(slot) * gu_sc_e) : nullptr;
                ijb.dn_packed = lw.dn_packed_dev ? (lw.dn_packed_dev + static_cast<size_t>(slot) * dn_pk_e) : nullptr;
                ijb.dn_scale = lw.dn_scale_dev ? (lw.dn_scale_dev + static_cast<size_t>(slot) * dn_sc_e) : nullptr;
                ijb.n_tok = cnt;
                for (int j = 0; j < cnt; ++j) {
                  ijb.tok_pos[j] = toks[off + j];
                  ijb.tok_w[j] = wts[off + j];
                }
                pf32_jobs_buf.push_back(ijb);
              }
            }
          }
          const int post_stride = cfg.moe_hidden + lw.shared_inter_local;
          if (all_direct_bf16) {
            const int nj = static_cast<int>(pf_iq32_jobs_buf.size());
            if (nj > 0) {
              std::memcpy(s.pf_iq_jobs32_host, pf_iq32_jobs_buf.data(), static_cast<size_t>(nj) * sizeof(Hy41IqPrefill32Job));
              q.memcpy(s.pf_iq_jobs32_dev, s.pf_iq_jobs32_host, static_cast<size_t>(nj) * sizeof(Hy41IqPrefill32Job));
              if (need_int4) {
                std::memcpy(s.pf_i4_jobs32_host, pf32_jobs_buf.data(), static_cast<size_t>(nj) * sizeof(Hy41Int4Prefill32Job));
                q.memcpy(s.pf_i4_jobs32_dev, s.pf_i4_jobs32_host, static_cast<size_t>(nj) * sizeof(Hy41Int4Prefill32Job));
              }
            }
            k_hy41_moe_mixed_prefill32_xmx(
                q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                lw.gu_fmt, lw.dn_fmt, &wcard.iq_tables, lat_in_moe,
                need_int4 ? s.pf_i4_jobs32_dev : nullptr, s.pf_iq_jobs32_dev,
                cfg.swiglu_limit, s.moe_act_batch, s.moe_part_batch, s.lat_out_f32, /*zero_out=*/false,
                s.moe_post_in, post_stride, cfg.hadamard_block);
          } else if (pf_iq32_jobs_buf.empty()) {
            q.memset(s.lat_out_f32, 0, static_cast<size_t>(rows) * static_cast<size_t>(cfg.moe_hidden) * 4);
          } else {
            for (size_t b0 = 0; b0 < pf_iq32_jobs_buf.size(); b0 += 2048u) {
              const size_t bn = std::min<size_t>(2048u, pf_iq32_jobs_buf.size() - b0);
              std::memcpy(s.pf_iq_jobs32_host, pf_iq32_jobs_buf.data() + b0, bn * sizeof(Hy41IqPrefill32Job));
              q.memcpy(s.pf_iq_jobs32_dev, s.pf_iq_jobs32_host, bn * sizeof(Hy41IqPrefill32Job));
              if (need_int4) {
                std::memcpy(s.pf_i4_jobs32_host, pf32_jobs_buf.data() + b0, bn * sizeof(Hy41Int4Prefill32Job));
                q.memcpy(s.pf_i4_jobs32_dev, s.pf_i4_jobs32_host, bn * sizeof(Hy41Int4Prefill32Job));
              }
              for (size_t w0 = 0; w0 < bn; w0 += 256u) {
                const int nj = static_cast<int>(std::min<size_t>(256u, bn - w0));
                k_hy41_moe_mixed_prefill32_xmx(
                    q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                    lw.gu_fmt, lw.dn_fmt, &wcard.iq_tables, lat_in_moe,
                    need_int4 ? (s.pf_i4_jobs32_dev + w0) : nullptr, s.pf_iq_jobs32_dev + w0,
                    cfg.swiglu_limit, s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
                    /*zero_out=*/(b0 == 0 && w0 == 0), nullptr, 0, cfg.hadamard_block);
              }
              if (b0 + bn < pf_iq32_jobs_buf.size()) q.wait();
            }
          }
          continue;
        }
        auto &iq_jobs = pf_iq_jobs_buf;
        auto &i4_jobs = pf_i4_jobs_buf;
        iq_jobs.clear();
        i4_jobs.clear();
        if (iq_jobs.capacity() < 64u) iq_jobs.reserve(64u);
        if (need_int4 && i4_jobs.capacity() < 64u) i4_jobs.reserve(64u);
        auto push_iq_hot = [&](int loc_e, int g_e) {
          const int slot = lw.local_to_slot[static_cast<size_t>(loc_e)];
          if (slot < 0 || slot >= lw.hot_experts) return;
          const int nt = e_cnt[g_e];
          if (nt <= 0) return;
          const int32_t *toks = e_tok_flat + e_off[g_e];
          const float *wts = e_wt_flat + e_off[g_e];
          for (int off = 0; off < nt; off += 8) {
            const int cnt = std::min(8, nt - off);
            Hy41IqBatchedJob qjb{};
            qjb.gu_soa16 = lw.gu_iq_soa16_dev ? (lw.gu_iq_soa16_dev + static_cast<size_t>(slot) * lw.gu_iq_expert_u16) : nullptr;
            qjb.dn_soa16 = lw.dn_iq_soa16_dev ? (lw.dn_iq_soa16_dev + static_cast<size_t>(slot) * lw.dn_iq_expert_u16) : nullptr;
            qjb.n_tok = cnt;
            for (int j = 0; j < cnt; ++j) {
              qjb.tok_pos[j] = toks[off + j];
              qjb.tok_w[j] = wts[off + j];
            }
            iq_jobs.push_back(qjb);
            if (need_int4) {
              Hy41Int4BatchedJob ijb{};
              ijb.gu_packed = lw.gu_packed_dev ? (lw.gu_packed_dev + static_cast<size_t>(slot) * gu_pk_e) : nullptr;
              ijb.gu_scale = lw.gu_scale_dev ? (lw.gu_scale_dev + static_cast<size_t>(slot) * gu_sc_e) : nullptr;
              ijb.dn_packed = lw.dn_packed_dev ? (lw.dn_packed_dev + static_cast<size_t>(slot) * dn_pk_e) : nullptr;
              ijb.dn_scale = lw.dn_scale_dev ? (lw.dn_scale_dev + static_cast<size_t>(slot) * dn_sc_e) : nullptr;
              ijb.n_tok = cnt;
              for (int j = 0; j < cnt; ++j) {
                ijb.tok_pos[j] = toks[off + j];
                ijb.tok_w[j] = wts[off + j];
              }
              i4_jobs.push_back(ijb);
            }
          }
        };
        if (active_exps != nullptr) {
          for (int g_e : *active_exps) {
            if (g_e >= lw.e_begin && g_e < lw.e_begin + lw.e_local) {
              push_iq_hot(g_e - lw.e_begin, g_e);
            }
          }
        } else {
          for (int loc_e = 0; loc_e < lw.e_local; ++loc_e) {
            push_iq_hot(loc_e, lw.e_begin + loc_e);
          }
        }
        if (iq_jobs.empty()) {
          q.memset(s.lat_out_f32, 0, static_cast<size_t>(rows) * static_cast<size_t>(cfg.moe_hidden) * 4);
        } else {
          for (size_t w0 = 0; w0 < iq_jobs.size(); w0 += kMaxBatchedJobs) {
            const int nj = static_cast<int>(std::min<size_t>(kMaxBatchedJobs, iq_jobs.size() - w0));
            int wave_max_nt = 1;
            for (int j = 0; j < nj; ++j) {
              const int nt = iq_jobs[w0 + static_cast<size_t>(j)].n_tok;
              if (nt > wave_max_nt) wave_max_nt = nt;
            }
            wave_max_nt = std::clamp(wave_max_nt, 1, 8);
            std::memcpy(s.iq_jobs_host, iq_jobs.data() + w0, static_cast<size_t>(nj) * sizeof(Hy41IqBatchedJob));
            q.memcpy(s.iq_jobs_dev, s.iq_jobs_host, static_cast<size_t>(nj) * sizeof(Hy41IqBatchedJob));
            if (need_int4) {
              std::memcpy(s.jobs_host, i4_jobs.data() + w0, static_cast<size_t>(nj) * sizeof(Hy41Int4BatchedJob));
              q.memcpy(s.jobs_dev, s.jobs_host, static_cast<size_t>(nj) * sizeof(Hy41Int4BatchedJob));
            }
            k_hy41_moe_mixed_batched_esimd(
                q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                lw.gu_fmt, lw.dn_fmt, &wcard.iq_tables, lat_in_moe,
                need_int4 ? s.jobs_dev : nullptr, s.iq_jobs_dev,
                cfg.swiglu_limit, s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
                /*zero_out=*/(w0 == 0), /*max_nt_hint=*/wave_max_nt, lw.int4_is_soa16, cfg.hadamard_block);
            if (w0 + static_cast<size_t>(nj) < iq_jobs.size()) q.wait();
          }
        }
        continue;
      }

      // Fast M=32 Cooperative-SLM s4x8 Single-Read-Per-Expert Prefill (reads each expert ONCE per 32 tokens!)
      if (do_pf_m64 && lw.int4_is_soa16 && (cpu_moe || use_pf_pcie_stream || lw.hot_experts == lw.e_local)) {
        pf64_jobs_buf.clear();
        for (int loc_e = 0; loc_e < lw.e_local; ++loc_e) {
          const int slot = lw.local_to_slot[static_cast<size_t>(loc_e)];
          if (slot < 0 || slot >= lw.hot_experts) continue;
          const int g_e = lw.e_begin + loc_e;
          const int nt = e_cnt[g_e];
          if (nt <= 0) continue;
          const int32_t *toks = e_tok_flat + e_off[g_e];
          const float *wts = e_wt_flat + e_off[g_e];
          for (int off = 0; off < nt; off += 64) {
            const int cnt = std::min(64, nt - off);
            Hy41Int4Prefill64Job jb{};
            jb.gu_packed = lw.gu_packed_dev + static_cast<size_t>(slot) * gu_pk_e;
            jb.gu_scale = lw.gu_scale_dev + static_cast<size_t>(slot) * gu_sc_e;
            jb.dn_packed = lw.dn_packed_dev + static_cast<size_t>(slot) * dn_pk_e;
            jb.dn_scale = lw.dn_scale_dev + static_cast<size_t>(slot) * dn_sc_e;
            jb.n_tok = cnt;
            for (int j = 0; j < cnt; ++j) {
              jb.tok_pos[j] = toks[off + j];
              jb.tok_w[j] = wts[off + j];
            }
            pf64_jobs_buf.push_back(jb);
          }
        }
        if (moe_pfp && rank == 0) pf_prof.sub_hot_jobs += static_cast<int>(pf64_jobs_buf.size());
        const int post_stride = cfg.moe_hidden + lw.shared_inter_local;
        if (all_direct_bf16) {
          const int nj = static_cast<int>(pf64_jobs_buf.size());
          if (nj > 0) {
            std::memcpy(s.pf_i4_jobs64_host, pf64_jobs_buf.data(), static_cast<size_t>(nj) * sizeof(Hy41Int4Prefill64Job));
            q.memcpy(s.pf_i4_jobs64_dev, s.pf_i4_jobs64_host, static_cast<size_t>(nj) * sizeof(Hy41Int4Prefill64Job));
          }
          k_hy41_moe_int4_soa16_prefill64_xmx(
              q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
              lat_in_moe, s.pf_i4_jobs64_dev, cfg.swiglu_limit,
              s.moe_act_batch, s.moe_part_batch, s.lat_out_f32, /*zero_out=*/false,
              s.moe_post_in, post_stride, cfg.hadamard_block);
        } else if (pf64_jobs_buf.empty()) {
          q.memset(s.lat_out_f32, 0, static_cast<size_t>(rows) * static_cast<size_t>(cfg.moe_hidden) * 4);
        } else if (use_pf_pcie_stream && use_interleave_hc && !s.pf_groups.empty() && pf64_jobs_buf.size() <= 1024u) {
          const int H = static_cast<int>(pf64_jobs_buf.size());
          const int K = static_cast<int>(s.pf_groups.size());
          std::memcpy(s.pf_i4_jobs64_host, pf64_jobs_buf.data(), static_cast<size_t>(H) * sizeof(Hy41Int4Prefill64Job));
          q.memcpy(s.pf_i4_jobs64_dev, s.pf_i4_jobs64_host, static_cast<size_t>(H) * sizeof(Hy41Int4Prefill64Job));
          const int slice = std::clamp((H + K) / (K + 1), 1, 128);
          const int cnt0 = std::min(slice, H);
          k_hy41_moe_int4_soa16_prefill64_xmx(
              q, rows, cnt0, cfg.moe_hidden, cfg.moe_intermediate,
              lat_in_moe, s.pf_i4_jobs64_dev, cfg.swiglu_limit,
              s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
              /*zero_out=*/true, nullptr, 0, cfg.hadamard_block);
          s.pf_hot_interleave_total = H;
          s.pf_hot_interleave_next = cnt0;
          s.pf_hot_interleave_slice = slice;
          s.pf_hot_interleave_active = true;
          s.pf_hot_interleave_is_iq = false;
          s.pf_hot_interleave_need_int4 = true;
        } else {
          for (size_t b0 = 0; b0 < pf64_jobs_buf.size(); b0 += 1024u) {
            const size_t bn = std::min<size_t>(1024u, pf64_jobs_buf.size() - b0);
            std::memcpy(s.pf_i4_jobs64_host, pf64_jobs_buf.data() + b0, bn * sizeof(Hy41Int4Prefill64Job));
            q.memcpy(s.pf_i4_jobs64_dev, s.pf_i4_jobs64_host, bn * sizeof(Hy41Int4Prefill64Job));
            for (size_t w0 = 0; w0 < bn; w0 += 128u) {
              const int nj = static_cast<int>(std::min<size_t>(128u, bn - w0));
              k_hy41_moe_int4_soa16_prefill64_xmx(
                  q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                  lat_in_moe, s.pf_i4_jobs64_dev + w0, cfg.swiglu_limit,
                  s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
                  /*zero_out=*/(b0 == 0 && w0 == 0), nullptr, 0, cfg.hadamard_block);
            }
            if (b0 + bn < pf64_jobs_buf.size()) q.wait();
          }
        }
        continue;
      }

      if (do_pf_m32 && lw.int4_is_soa16 && (cpu_moe || use_pf_pcie_stream || lw.hot_experts == lw.e_local)) {
        pf32_jobs_buf.clear();
        for (int loc_e = 0; loc_e < lw.e_local; ++loc_e) {
          const int slot = lw.local_to_slot[static_cast<size_t>(loc_e)];
          if (slot < 0 || slot >= lw.hot_experts) continue;
          const int g_e = lw.e_begin + loc_e;
          const int nt = e_cnt[g_e];
          if (nt <= 0) continue;
          const int32_t *toks = e_tok_flat + e_off[g_e];
          const float *wts = e_wt_flat + e_off[g_e];
          for (int off = 0; off < nt; off += 32) {
            const int cnt = std::min(32, nt - off);
            Hy41Int4Prefill32Job jb{};
            jb.gu_packed = lw.gu_packed_dev + static_cast<size_t>(slot) * gu_pk_e;
            jb.gu_scale = lw.gu_scale_dev + static_cast<size_t>(slot) * gu_sc_e;
            jb.dn_packed = lw.dn_packed_dev + static_cast<size_t>(slot) * dn_pk_e;
            jb.dn_scale = lw.dn_scale_dev + static_cast<size_t>(slot) * dn_sc_e;
            jb.n_tok = cnt;
            for (int j = 0; j < cnt; ++j) {
              jb.tok_pos[j] = toks[off + j];
              jb.tok_w[j] = wts[off + j];
            }
            pf32_jobs_buf.push_back(jb);
          }
        }
        const int post_stride = cfg.moe_hidden + lw.shared_inter_local;
        if (all_direct_bf16) {
          const int nj = static_cast<int>(pf32_jobs_buf.size());
          if (nj > 0) {
            std::memcpy(s.pf_i4_jobs32_host, pf32_jobs_buf.data(), static_cast<size_t>(nj) * sizeof(Hy41Int4Prefill32Job));
            q.memcpy(s.pf_i4_jobs32_dev, s.pf_i4_jobs32_host, static_cast<size_t>(nj) * sizeof(Hy41Int4Prefill32Job));
          }
          k_hy41_moe_int4_soa16_prefill32_xmx(
              q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
              lat_in_moe, s.pf_i4_jobs32_dev, cfg.swiglu_limit,
              s.moe_act_batch, s.moe_part_batch, s.lat_out_f32, /*zero_out=*/false,
              s.moe_post_in, post_stride, cfg.hadamard_block);
        } else if (pf32_jobs_buf.empty()) {
          q.memset(s.lat_out_f32, 0, static_cast<size_t>(rows) * static_cast<size_t>(cfg.moe_hidden) * 4);
        } else {
          for (size_t b0 = 0; b0 < pf32_jobs_buf.size(); b0 += 2048u) {
            const size_t bn = std::min<size_t>(2048u, pf32_jobs_buf.size() - b0);
            std::memcpy(s.pf_i4_jobs32_host, pf32_jobs_buf.data() + b0, bn * sizeof(Hy41Int4Prefill32Job));
            q.memcpy(s.pf_i4_jobs32_dev, s.pf_i4_jobs32_host, bn * sizeof(Hy41Int4Prefill32Job));
            for (size_t w0 = 0; w0 < bn; w0 += 256u) {
              const int nj = static_cast<int>(std::min<size_t>(256u, bn - w0));
              k_hy41_moe_int4_soa16_prefill32_xmx(
                  q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                  lat_in_moe, s.pf_i4_jobs32_dev + w0, cfg.swiglu_limit,
                  s.moe_act_batch, s.moe_part_batch, s.lat_out_f32, /*zero_out=*/(b0 == 0 && w0 == 0),
                  nullptr, 0, cfg.hadamard_block);
            }
            if (b0 + bn < pf32_jobs_buf.size()) q.wait();
          }
        }
        continue;
      }

      // Fast M=16 Single-Read-Per-Expert Grouped XMX Prefill for Wave 1 INT4-SOA16 (s4x8 400 TOPS + direct BF16 reduce!)
      if (!allow_xmx && rows > 8 && lw.int4_is_soa16 && (cpu_moe || use_pf_pcie_stream || lw.hot_experts == lw.e_local)) {
        pf16_jobs_buf.clear();
        for (int loc_e = 0; loc_e < lw.e_local; ++loc_e) {
          const int slot = lw.local_to_slot[static_cast<size_t>(loc_e)];
          if (slot < 0 || slot >= lw.hot_experts) continue;
          const int g_e = lw.e_begin + loc_e;
          const int nt = e_cnt[g_e];
          if (nt <= 0) continue;
          const int32_t *toks = e_tok_flat + e_off[g_e];
          const float *wts = e_wt_flat + e_off[g_e];
          for (int off = 0; off < nt; off += 16) {
            const int cnt = std::min(16, nt - off);
            Hy41Int4PrefillJob jb{};
            jb.gu_packed = lw.gu_packed_dev + static_cast<size_t>(slot) * gu_pk_e;
            jb.gu_scale = lw.gu_scale_dev + static_cast<size_t>(slot) * gu_sc_e;
            jb.dn_packed = lw.dn_packed_dev + static_cast<size_t>(slot) * dn_pk_e;
            jb.dn_scale = lw.dn_scale_dev + static_cast<size_t>(slot) * dn_sc_e;
            jb.n_tok = cnt;
            for (int j = 0; j < cnt; ++j) {
              jb.tok_pos[j] = toks[off + j];
              jb.tok_w[j] = wts[off + j];
            }
            pf16_jobs_buf.push_back(jb);
          }
        }
        const int post_stride = cfg.moe_hidden + lw.shared_inter_local;
        if (all_direct_bf16) {
          const int nj = static_cast<int>(pf16_jobs_buf.size());
          if (nj > 0) {
            std::memcpy(s.pf_i4_jobs_host, pf16_jobs_buf.data(), static_cast<size_t>(nj) * sizeof(Hy41Int4PrefillJob));
            q.memcpy(s.pf_i4_jobs_dev, s.pf_i4_jobs_host, static_cast<size_t>(nj) * sizeof(Hy41Int4PrefillJob));
          }
          k_hy41_moe_int4_soa16_prefill_xmx(
              q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
              lat_in_moe, s.pf_i4_jobs_dev, cfg.swiglu_limit,
              s.moe_act_batch, s.moe_part_batch, s.lat_out_f32, /*zero_out=*/false,
              s.moe_post_in, post_stride, cfg.hadamard_block);
        } else if (pf16_jobs_buf.empty()) {
          q.memset(s.lat_out_f32, 0, static_cast<size_t>(rows) * static_cast<size_t>(cfg.moe_hidden) * 4);
        } else {
          for (size_t w0 = 0; w0 < pf16_jobs_buf.size(); w0 += 256u) {
            const int nj = static_cast<int>(std::min<size_t>(256u, pf16_jobs_buf.size() - w0));
            std::memcpy(s.pf_i4_jobs_host, pf16_jobs_buf.data() + w0, static_cast<size_t>(nj) * sizeof(Hy41Int4PrefillJob));
            q.memcpy(s.pf_i4_jobs_dev, s.pf_i4_jobs_host, static_cast<size_t>(nj) * sizeof(Hy41Int4PrefillJob));
            k_hy41_moe_int4_soa16_prefill_xmx(
                q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                lat_in_moe, s.pf_i4_jobs_dev, cfg.swiglu_limit,
                s.moe_act_batch, s.moe_part_batch, s.lat_out_f32, /*zero_out=*/(w0 == 0),
                nullptr, 0, cfg.hadamard_block);
            if (w0 + static_cast<size_t>(nj) < pf16_jobs_buf.size()) q.wait();
          }
        }
        continue;
      }

      auto &gpu_jobs = pf_i4_jobs_buf;
      gpu_jobs.clear();
      if (gpu_jobs.capacity() < 64u) gpu_jobs.reserve(64u);
      auto push_i4_hot = [&](int loc_e, int g_e) {
        const int slot = lw.local_to_slot[static_cast<size_t>(loc_e)];
        if (slot < 0 || slot >= lw.hot_experts) return;
        const int nt = e_cnt[g_e];
        if (nt <= 0) return;
        const int32_t *toks = e_tok_flat + e_off[g_e];
        const float *wts = e_wt_flat + e_off[g_e];
        if (allow_xmx && nt >= 8 && nt <= 512 && pf_flat_n + nt <= rows * cfg.topk) {
          std::memcpy(s.pf_tok_pos_h + pf_flat_n, toks, static_cast<size_t>(nt) * 4);
          std::memcpy(s.pf_tok_w_h + pf_flat_n, wts, static_cast<size_t>(nt) * 4);
          xmx_spans.push_back({slot, pf_flat_n, nt});
          pf_flat_n += nt;
          return;
        }
        for (int off = 0; off < nt; off += 8) {
          const int cnt = std::min(8, nt - off);
          Hy41Int4BatchedJob jb{};
          jb.gu_packed = lw.gu_packed_dev + static_cast<size_t>(slot) * gu_pk_e;
          jb.gu_scale = lw.gu_scale_dev + static_cast<size_t>(slot) * gu_sc_e;
          jb.dn_packed = lw.dn_packed_dev + static_cast<size_t>(slot) * dn_pk_e;
          jb.dn_scale = lw.dn_scale_dev + static_cast<size_t>(slot) * dn_sc_e;
          jb.n_tok = cnt;
          for (int j = 0; j < cnt; ++j) {
            jb.tok_pos[j] = toks[off + j];
            jb.tok_w[j] = wts[off + j];
          }
          gpu_jobs.push_back(jb);
        }
      };
      if (active_exps != nullptr) {
        for (int g_e : *active_exps) {
          if (g_e >= lw.e_begin && g_e < lw.e_begin + lw.e_local) {
            push_i4_hot(g_e - lw.e_begin, g_e);
          }
        }
      } else {
        for (int loc_e = 0; loc_e < lw.e_local; ++loc_e) {
          push_i4_hot(loc_e, lw.e_begin + loc_e);
        }
      }

      bool zeroed_out = false;
      if (!xmx_spans.empty()) {
        q.memset(s.lat_out_f32, 0, static_cast<size_t>(rows) * static_cast<size_t>(cfg.moe_hidden) * 4);
        zeroed_out = true;
        q.memcpy(s.pf_tok_pos, s.pf_tok_pos_h, static_cast<size_t>(pf_flat_n) * 4);
        q.memcpy(s.pf_tok_w, s.pf_tok_w_h, static_cast<size_t>(pf_flat_n) * 4);
        for (const auto &sp : xmx_spans) {
          k_hy41_moe_int4_prefill_xmx(
              q, sp.nt, cfg.moe_hidden, cfg.moe_intermediate,
              s.lat_in, s.pf_tok_pos + sp.off, s.pf_tok_w + sp.off,
              lw.gu_packed_dev + static_cast<size_t>(sp.slot) * gu_pk_e,
              lw.gu_scale_dev + static_cast<size_t>(sp.slot) * gu_sc_e,
              lw.dn_packed_dev + static_cast<size_t>(sp.slot) * dn_pk_e,
              lw.dn_scale_dev + static_cast<size_t>(sp.slot) * dn_sc_e,
              cfg.swiglu_limit, s.legacy_scratch_a, s.legacy_scratch_b, s.lat_out_f32, lw.int4_is_soa16);
        }
      }

      if (gpu_jobs.empty()) {
        if (!zeroed_out) {
          q.memset(s.lat_out_f32, 0, static_cast<size_t>(rows) * static_cast<size_t>(cfg.moe_hidden) * 4);
        }
      } else {
        for (size_t w0 = 0; w0 < gpu_jobs.size(); w0 += kMaxBatchedJobs) {
          const int nj = static_cast<int>(std::min<size_t>(kMaxBatchedJobs, gpu_jobs.size() - w0));
          int wave_max_nt = 1;
          for (int j = 0; j < nj; ++j) {
            const int nt = gpu_jobs[w0 + static_cast<size_t>(j)].n_tok;
            if (nt > wave_max_nt) wave_max_nt = nt;
          }
          wave_max_nt = std::clamp(wave_max_nt, 1, 8);
          std::memcpy(s.jobs_host, gpu_jobs.data() + w0, static_cast<size_t>(nj) * sizeof(Hy41Int4BatchedJob));
          q.memcpy(s.jobs_dev, s.jobs_host, static_cast<size_t>(nj) * sizeof(Hy41Int4BatchedJob));
          if (lw.int4_is_soa16) {
            k_hy41_moe_int4_soa16_xmx_batched_esimd(
                q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                lat_in_moe, s.jobs_dev, cfg.swiglu_limit,
                s.moe_act_batch, s.moe_part_batch, s.lat_out_f32, /*zero_out=*/(!zeroed_out && w0 == 0),
                /*max_nt_hint=*/wave_max_nt, cfg.hadamard_block);
          } else {
            k_hy41_moe_int4_batched_esimd(
                q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                lat_in_moe, s.jobs_dev, cfg.swiglu_limit,
                s.moe_act_batch, s.moe_part_batch, s.lat_out_f32, /*zero_out=*/(!zeroed_out && w0 == 0),
                cfg.hadamard_block);
          }
          if (w0 + static_cast<size_t>(nj) < gpu_jobs.size()) q.wait();
        }
      }

      // Legacy PCIe-bounce fallback ONLY if XEN_HY41_CPU_MOE=0 and cold experts exist
      if (!cpu_moe && !use_pf_pcie_stream && lw.hot_experts < lw.e_local) {
        if (cfg.hadamard_block > 0) {
          throw std::runtime_error("hy41: hadamard_block > 0 cold experts require CPU MoE pool (do not set XEN_HY41_CPU_MOE=0)");
        }
        for (int loc_e = 0; loc_e < lw.e_local; ++loc_e) {
          const int slot = lw.local_to_slot[static_cast<size_t>(loc_e)];
          if (slot >= 0 && slot < lw.hot_experts) continue;
          const int g_e = lw.e_begin + loc_e;
          const int nt = e_cnt[g_e];
          if (nt <= 0) continue;
          const int32_t *toks = e_tok_flat + e_off[g_e];
          const float *wts = e_wt_flat + e_off[g_e];
          const int ce = lw.host_all_experts ? loc_e : (slot - lw.hot_experts);
          q.memcpy(s.e_tok_pos, toks, static_cast<size_t>(nt) * 4);
          q.memcpy(s.e_tok_w, wts, static_cast<size_t>(nt) * 4);
          q.memcpy(wcard.bounce_gu_packed, lw.gu_packed_host + static_cast<size_t>(ce) * gu_pk_e, gu_pk_e * 4);
          q.memcpy(wcard.bounce_gu_scale, lw.gu_scale_host + static_cast<size_t>(ce) * gu_sc_e, gu_sc_e * 2);
          q.memcpy(wcard.bounce_dn_packed, lw.dn_packed_host + static_cast<size_t>(ce) * dn_pk_e, dn_pk_e * 4);
          q.memcpy(wcard.bounce_dn_scale, lw.dn_scale_host + static_cast<size_t>(ce) * dn_sc_e, dn_sc_e * 2);
          k_latent_moe_expert_int4_esimd(q, nt, cfg.moe_hidden, cfg.moe_intermediate,
                                         s.lat_in, s.e_tok_pos, s.e_tok_w,
                                         wcard.bounce_gu_packed, wcard.bounce_gu_scale,
                                         wcard.bounce_dn_packed, wcard.bounce_dn_scale,
                                         cfg.swiglu_limit, s.moe_act_single, s.lat_out_f32);
        }
        q.wait();
      }
    }

    if (moe_pfp) {
      qs[0]->wait();
      double t1 = moe_now();
      pf_prof.sub_moe_hot_ms += t1 - t_moe0;
      t_moe0 = t1;
      if (!do_pf_iq64 && !do_pf_m64) {
        pf_prof.sub_hot_jobs += static_cast<int>(pf_iq32_jobs_buf.size());
      }
    }

    // 2b) Double-buffered BCS PCIe-streamed GPU cold-expert execution (PORTING-COOKBOOK §B.7 #4):
    //     overlaps BCS Group k+1 DMA with CCS GPU raw->SOA16 repack + MoE compute of Group k!
    if (use_pf_pcie_stream) {
      auto run_cold_stream_rank = [&](int rank) {
        auto &q = *qs[static_cast<size_t>(rank)];
        auto &s = cs[static_cast<size_t>(rank)];
        auto &wcard = cw[static_cast<size_t>(rank)];
        const auto &lw = wcard.layers[static_cast<size_t>(lid)];
        const int K = static_cast<int>(s.pf_groups.size());
        if (K <= 0) return;
        const bf16 *lat_in_moe = (cfg.hadamard_block > 0) ? s.lat_in_rot : s.lat_in;
        const bool gu_iq = hy41_fmt_is_iq(lw.gu_fmt);
        const bool dn_iq = hy41_fmt_is_iq(lw.dn_fmt);
        const bool layer_has_iq = gu_iq || dn_iq;
        const bool need_int4 = (!gu_iq) || (!dn_iq);
        const rt::SlabLayout &lay = s.pf_layer_layout;
        uint8_t *work = s.pf_streamer.work_slab();

        if (moe_pfp && rank == 0) pf_prof.sub_cold_groups += K;
        for (int k = 0; k < K; ++k) {
          const int buf = k & 1;
          const int next = (k + 1) & 1;
          const auto &grp = s.pf_groups[static_cast<size_t>(k)];
          uint8_t *stage = s.pf_streamer.stage_slab(buf);
          double tc0 = (moe_pfp && rank == 0) ? moe_now() : 0.0;

          // (a) RAW guard on stage[buf]: wait until Group k DMA has landed in VRAM
          s.pf_streamer.wait_group(buf);

          // (b) Kick Group k+1 DMA into stage[next] BEFORE enqueuing Group k GPU compute
          //     so BCS (Group k+1) and CCS (Repack k + MoE k) run 100% concurrently!
          if (k + 1 < K) {
            kick_bcs_group(s, next, s.pf_groups[static_cast<size_t>(k + 1)]);
          }

          // (c) Belt-and-suspenders WAR guard on pf_cold_jobs_*[buf] & repack_ev[buf]
          await_grp_done(s, buf);
          await_repack(s, buf);
          if (moe_pfp && rank == 0) {
            double tc1 = moe_now();
            pf_prof.sub_moe_bcs_wait_ms += tc1 - tc0;
            tc0 = tc1;
          }

          // (d) Enqueue zero-spill GPU raw->SOA16 repack (stage[buf] -> work) on in-order `q`
          if (gu_iq) {
            k_hy41_repack_iq_raw_to_soa16_esimd(
                q, grp.n_exp, 2 * cfg.moe_intermediate, cfg.moe_hidden, hy41_to_iq_fmt(lw.gu_fmt),
                reinterpret_cast<const uint16_t *>(stage + lay.gu_a_off),
                reinterpret_cast<uint16_t *>(work + lay.gu_a_off));
          } else {
            k_hy41_repack_int4_raw_to_soa16_esimd(
                q, grp.n_exp, 2 * cfg.moe_intermediate, cfg.moe_hidden,
                reinterpret_cast<const uint32_t *>(stage + lay.gu_a_off),
                reinterpret_cast<const uint16_t *>(stage + lay.gu_b_off),
                reinterpret_cast<uint32_t *>(work + lay.gu_a_off),
                reinterpret_cast<uint16_t *>(work + lay.gu_b_off));
          }
          if (dn_iq) {
            s.pf_repack_ev[buf] = k_hy41_repack_iq_raw_to_soa16_esimd(
                q, grp.n_exp, cfg.moe_hidden, cfg.moe_intermediate, hy41_to_iq_fmt(lw.dn_fmt),
                reinterpret_cast<const uint16_t *>(stage + lay.dn_a_off),
                reinterpret_cast<uint16_t *>(work + lay.dn_a_off));
          } else {
            s.pf_repack_ev[buf] = k_hy41_repack_int4_raw_to_soa16_esimd(
                q, grp.n_exp, cfg.moe_hidden, cfg.moe_intermediate,
                reinterpret_cast<const uint32_t *>(stage + lay.dn_a_off),
                reinterpret_cast<const uint16_t *>(stage + lay.dn_b_off),
                reinterpret_cast<uint32_t *>(work + lay.dn_a_off),
                reinterpret_cast<uint16_t *>(work + lay.dn_b_off));
          }
          s.pf_repack_valid[buf] = true;
          if (moe_pfp && rank == 0) {
            q.wait();
            double tc1 = moe_now();
            pf_prof.sub_moe_repack_ms += tc1 - tc0;
            tc0 = tc1;
          }

          // (e) Build Group k job descriptors pointing into `work` (wave-chunking if an isolated
          //     single expert ever exceeds max_jobs) & launch zero-spill MoE!
          const bool layer_has_iq1 = (lw.gu_fmt == Hy41MatrixFmt::iq1s || lw.gu_fmt == Hy41MatrixFmt::iq1m ||
                                      lw.dn_fmt == Hy41MatrixFmt::iq1s || lw.dn_fmt == Hy41MatrixFmt::iq1m);
          if (layer_has_iq && do_pf_iq64 && !layer_has_iq1) {
            int nj = 0;
            auto flush_iq64_wave = [&]() {
              if (nj <= 0) return;
              if (nj > 128) throw std::runtime_error("hy41: cold IQ64 job wave overflow");
              q.memcpy(s.pf_cold_iq64_dev[buf], s.pf_cold_iq64_host[buf], static_cast<size_t>(nj) * sizeof(Hy41IqPrefill64Job));
              if (need_int4) {
                q.memcpy(s.pf_cold_jobs64_dev[buf], s.pf_cold_jobs64_host[buf], static_cast<size_t>(nj) * sizeof(Hy41Int4Prefill64Job));
              }
              k_hy41_moe_mixed_prefill64_xmx(
                  q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                  lw.gu_fmt, lw.dn_fmt, &wcard.iq_tables, lat_in_moe,
                  need_int4 ? s.pf_cold_jobs64_dev[buf] : nullptr, s.pf_cold_iq64_dev[buf],
                  cfg.swiglu_limit, s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
                  /*zero_out=*/false, nullptr, 0, cfg.hadamard_block);
              nj = 0;
            };
            for (int ls = 0; ls < grp.n_exp; ++ls) {
              const int ce = s.pf_group_ces[static_cast<size_t>(grp.exp_begin + ls)];
              const int g_e = s.pf_cold_ge_tmp[static_cast<size_t>(ce)];
              const int nt = e_cnt[g_e];
              const int32_t *toks = e_tok_flat + e_off[g_e];
              const float *wts = e_wt_flat + e_off[g_e];
              for (int off = 0; off < nt; off += 64) {
                if (nj == 128) {
                  flush_iq64_wave();
                  q.wait();
                }
                const int cnt = std::min(64, nt - off);
                Hy41IqPrefill64Job qjb{};
                qjb.gu_soa16 = gu_iq ? reinterpret_cast<const uint16_t *>(work + lay.gu_a_off + static_cast<size_t>(ls) * lay.gu_a_e) : nullptr;
                qjb.dn_soa16 = dn_iq ? reinterpret_cast<const uint16_t *>(work + lay.dn_a_off + static_cast<size_t>(ls) * lay.dn_a_e) : nullptr;
                qjb.n_tok = cnt;
                for (int j = 0; j < cnt; ++j) {
                  qjb.tok_pos[j] = toks[off + j];
                  qjb.tok_w[j] = wts[off + j];
                }
                s.pf_cold_iq64_host[buf][nj] = qjb;
                if (moe_pfp && rank == 0) pf_prof.sub_cold_jobs += 1;
                if (need_int4) {
                  Hy41Int4Prefill64Job ijb{};
                  ijb.gu_packed = !gu_iq ? reinterpret_cast<const uint32_t *>(work + lay.gu_a_off + static_cast<size_t>(ls) * lay.gu_a_e) : nullptr;
                  ijb.gu_scale = !gu_iq ? reinterpret_cast<const bf16 *>(work + lay.gu_b_off + static_cast<size_t>(ls) * lay.gu_b_e) : nullptr;
                  ijb.dn_packed = !dn_iq ? reinterpret_cast<const uint32_t *>(work + lay.dn_a_off + static_cast<size_t>(ls) * lay.dn_a_e) : nullptr;
                  ijb.dn_scale = !dn_iq ? reinterpret_cast<const bf16 *>(work + lay.dn_b_off + static_cast<size_t>(ls) * lay.dn_b_e) : nullptr;
                  ijb.n_tok = cnt;
                  for (int j = 0; j < cnt; ++j) {
                    ijb.tok_pos[j] = toks[off + j];
                    ijb.tok_w[j] = wts[off + j];
                  }
                  s.pf_cold_jobs64_host[buf][nj] = ijb;
                }
                ++nj;
              }
            }
            flush_iq64_wave();
            if (moe_pfp && rank == 0) {
              q.wait();
              pf_prof.sub_moe_cold_comp_ms += moe_now() - tc0;
            }
          } else if (!layer_has_iq && do_pf_m64) {
            int nj = 0;
            auto flush_m64_wave = [&]() {
              if (nj <= 0) return;
              if (nj > 128) throw std::runtime_error("hy41: cold M64 job wave overflow");
              q.memcpy(s.pf_cold_jobs64_dev[buf], s.pf_cold_jobs64_host[buf], static_cast<size_t>(nj) * sizeof(Hy41Int4Prefill64Job));
              k_hy41_moe_int4_soa16_prefill64_xmx(
                  q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                  lat_in_moe, s.pf_cold_jobs64_dev[buf], cfg.swiglu_limit,
                  s.moe_act_batch, s.moe_part_batch, s.lat_out_f32, /*zero_out=*/false,
                  nullptr, 0, cfg.hadamard_block);
              nj = 0;
            };
            for (int ls = 0; ls < grp.n_exp; ++ls) {
              const int ce = s.pf_group_ces[static_cast<size_t>(grp.exp_begin + ls)];
              const int g_e = s.pf_cold_ge_tmp[static_cast<size_t>(ce)];
              const int nt = e_cnt[g_e];
              const int32_t *toks = e_tok_flat + e_off[g_e];
              const float *wts = e_wt_flat + e_off[g_e];
              for (int off = 0; off < nt; off += 64) {
                if (nj == 128) {
                  flush_m64_wave();
                  q.wait();
                }
                const int cnt = std::min(64, nt - off);
                Hy41Int4Prefill64Job jb{};
                jb.gu_packed = reinterpret_cast<const uint32_t *>(work + lay.gu_a_off + static_cast<size_t>(ls) * lay.gu_a_e);
                jb.gu_scale = reinterpret_cast<const bf16 *>(work + lay.gu_b_off + static_cast<size_t>(ls) * lay.gu_b_e);
                jb.dn_packed = reinterpret_cast<const uint32_t *>(work + lay.dn_a_off + static_cast<size_t>(ls) * lay.dn_a_e);
                jb.dn_scale = reinterpret_cast<const bf16 *>(work + lay.dn_b_off + static_cast<size_t>(ls) * lay.dn_b_e);
                jb.n_tok = cnt;
                for (int j = 0; j < cnt; ++j) {
                  jb.tok_pos[j] = toks[off + j];
                  jb.tok_w[j] = wts[off + j];
                }
                s.pf_cold_jobs64_host[buf][nj++] = jb;
                if (moe_pfp && rank == 0) pf_prof.sub_cold_jobs += 1;
              }
            }
            flush_m64_wave();
            if (moe_pfp && rank == 0) {
              q.wait();
              pf_prof.sub_moe_cold_comp_ms += moe_now() - tc0;
            }
          } else if (layer_has_iq && do_pf_iq32) {
            int nj = 0;
            auto flush_iq32_wave = [&]() {
              if (nj <= 0) return;
              if (nj > kHy41PfColdMaxJobs) throw std::runtime_error("hy41: cold IQ32 job wave overflow");
              q.memcpy(s.pf_cold_iq32_dev[buf], s.pf_cold_iq32_host[buf], static_cast<size_t>(nj) * sizeof(Hy41IqPrefill32Job));
              if (need_int4) {
                q.memcpy(s.pf_cold_jobs32_dev[buf], s.pf_cold_jobs32_host[buf], static_cast<size_t>(nj) * sizeof(Hy41Int4Prefill32Job));
              }
              k_hy41_moe_mixed_prefill32_xmx(
                  q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                  lw.gu_fmt, lw.dn_fmt, &wcard.iq_tables, lat_in_moe,
                  need_int4 ? s.pf_cold_jobs32_dev[buf] : nullptr, s.pf_cold_iq32_dev[buf],
                  cfg.swiglu_limit, s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
                  /*zero_out=*/false, nullptr, 0, cfg.hadamard_block);
              nj = 0;
            };
            for (int ls = 0; ls < grp.n_exp; ++ls) {
              const int ce = s.pf_group_ces[static_cast<size_t>(grp.exp_begin + ls)];
              const int g_e = s.pf_cold_ge_tmp[static_cast<size_t>(ce)];
              const int nt = e_cnt[g_e];
              const int32_t *toks = e_tok_flat + e_off[g_e];
              const float *wts = e_wt_flat + e_off[g_e];
              for (int off = 0; off < nt; off += 32) {
                if (nj == kHy41PfColdMaxJobs) {
                  flush_iq32_wave();
                  q.wait();
                }
                const int cnt = std::min(32, nt - off);
                Hy41IqPrefill32Job qjb{};
                qjb.gu_soa16 = gu_iq ? reinterpret_cast<const uint16_t *>(work + lay.gu_a_off + static_cast<size_t>(ls) * lay.gu_a_e) : nullptr;
                qjb.dn_soa16 = dn_iq ? reinterpret_cast<const uint16_t *>(work + lay.dn_a_off + static_cast<size_t>(ls) * lay.dn_a_e) : nullptr;
                qjb.n_tok = cnt;
                for (int j = 0; j < cnt; ++j) {
                  qjb.tok_pos[j] = toks[off + j];
                  qjb.tok_w[j] = wts[off + j];
                }
                s.pf_cold_iq32_host[buf][nj] = qjb;
                if (moe_pfp && rank == 0) pf_prof.sub_cold_jobs += 1;
                if (need_int4) {
                  Hy41Int4Prefill32Job ijb{};
                  ijb.gu_packed = !gu_iq ? reinterpret_cast<const uint32_t *>(work + lay.gu_a_off + static_cast<size_t>(ls) * lay.gu_a_e) : nullptr;
                  ijb.gu_scale = !gu_iq ? reinterpret_cast<const bf16 *>(work + lay.gu_b_off + static_cast<size_t>(ls) * lay.gu_b_e) : nullptr;
                  ijb.dn_packed = !dn_iq ? reinterpret_cast<const uint32_t *>(work + lay.dn_a_off + static_cast<size_t>(ls) * lay.dn_a_e) : nullptr;
                  ijb.dn_scale = !dn_iq ? reinterpret_cast<const bf16 *>(work + lay.dn_b_off + static_cast<size_t>(ls) * lay.dn_b_e) : nullptr;
                  ijb.n_tok = cnt;
                  for (int j = 0; j < cnt; ++j) {
                    ijb.tok_pos[j] = toks[off + j];
                    ijb.tok_w[j] = wts[off + j];
                  }
                  s.pf_cold_jobs32_host[buf][nj] = ijb;
                }
                ++nj;
              }
            }
            flush_iq32_wave();
            if (moe_pfp && rank == 0) {
              q.wait();
              pf_prof.sub_moe_cold_comp_ms += moe_now() - tc0;
            }
          } else if (layer_has_iq) {
            int nj = 0;
            auto flush_iq_wave = [&]() {
              if (nj <= 0) return;
              if (nj > kHy41PfColdMaxJobs) throw std::runtime_error("hy41: cold IQ job wave overflow");
              q.memcpy(s.pf_cold_iq_dev[buf], s.pf_cold_iq_host[buf], static_cast<size_t>(nj) * sizeof(Hy41IqBatchedJob));
              if (need_int4) {
                q.memcpy(s.pf_cold_i4_dev[buf], s.pf_cold_i4_host[buf], static_cast<size_t>(nj) * sizeof(Hy41Int4BatchedJob));
              }
              k_hy41_moe_mixed_batched_esimd(
                  q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                  lw.gu_fmt, lw.dn_fmt, &wcard.iq_tables, lat_in_moe,
                  need_int4 ? s.pf_cold_i4_dev[buf] : nullptr, s.pf_cold_iq_dev[buf],
                  cfg.swiglu_limit, s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
                  /*zero_out=*/false, /*max_nt_hint=*/8, /*int4_soa16=*/true, cfg.hadamard_block);
              nj = 0;
            };
            for (int ls = 0; ls < grp.n_exp; ++ls) {
              const int ce = s.pf_group_ces[static_cast<size_t>(grp.exp_begin + ls)];
              const int g_e = s.pf_cold_ge_tmp[static_cast<size_t>(ce)];
              const int nt = e_cnt[g_e];
              const int32_t *toks = e_tok_flat + e_off[g_e];
              const float *wts = e_wt_flat + e_off[g_e];
              for (int off = 0; off < nt; off += 8) {
                if (nj == kHy41PfColdMaxJobs) {
                  flush_iq_wave();
                  q.wait();
                }
                const int cnt = std::min(8, nt - off);
                Hy41IqBatchedJob qjb{};
                qjb.gu_soa16 = gu_iq ? reinterpret_cast<const uint16_t *>(work + lay.gu_a_off + static_cast<size_t>(ls) * lay.gu_a_e) : nullptr;
                qjb.dn_soa16 = dn_iq ? reinterpret_cast<const uint16_t *>(work + lay.dn_a_off + static_cast<size_t>(ls) * lay.dn_a_e) : nullptr;
                qjb.n_tok = cnt;
                for (int j = 0; j < cnt; ++j) {
                  qjb.tok_pos[j] = toks[off + j];
                  qjb.tok_w[j] = wts[off + j];
                }
                s.pf_cold_iq_host[buf][nj] = qjb;
                if (need_int4) {
                  Hy41Int4BatchedJob ijb{};
                  ijb.gu_packed = !gu_iq ? reinterpret_cast<const uint32_t *>(work + lay.gu_a_off + static_cast<size_t>(ls) * lay.gu_a_e) : nullptr;
                  ijb.gu_scale = !gu_iq ? reinterpret_cast<const bf16 *>(work + lay.gu_b_off + static_cast<size_t>(ls) * lay.gu_b_e) : nullptr;
                  ijb.dn_packed = !dn_iq ? reinterpret_cast<const uint32_t *>(work + lay.dn_a_off + static_cast<size_t>(ls) * lay.dn_a_e) : nullptr;
                  ijb.dn_scale = !dn_iq ? reinterpret_cast<const bf16 *>(work + lay.dn_b_off + static_cast<size_t>(ls) * lay.dn_b_e) : nullptr;
                  ijb.n_tok = cnt;
                  for (int j = 0; j < cnt; ++j) {
                    ijb.tok_pos[j] = toks[off + j];
                    ijb.tok_w[j] = wts[off + j];
                  }
                  s.pf_cold_i4_host[buf][nj] = ijb;
                }
                ++nj;
              }
            }
            flush_iq_wave();
          } else if (do_pf_m32) {
            int nj = 0;
            auto flush_m32_wave = [&]() {
              if (nj <= 0) return;
              if (nj > kHy41PfColdMaxJobs) throw std::runtime_error("hy41: cold M32 job wave overflow");
              q.memcpy(s.pf_cold_jobs32_dev[buf], s.pf_cold_jobs32_host[buf], static_cast<size_t>(nj) * sizeof(Hy41Int4Prefill32Job));
              k_hy41_moe_int4_soa16_prefill32_xmx(
                  q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                  lat_in_moe, s.pf_cold_jobs32_dev[buf], cfg.swiglu_limit,
                  s.moe_act_batch, s.moe_part_batch, s.lat_out_f32, /*zero_out=*/false,
                  nullptr, 0, cfg.hadamard_block);
              nj = 0;
            };
            for (int ls = 0; ls < grp.n_exp; ++ls) {
              const int ce = s.pf_group_ces[static_cast<size_t>(grp.exp_begin + ls)];
              const int g_e = s.pf_cold_ge_tmp[static_cast<size_t>(ce)];
              const int nt = e_cnt[g_e];
              const int32_t *toks = e_tok_flat + e_off[g_e];
              const float *wts = e_wt_flat + e_off[g_e];
              for (int off = 0; off < nt; off += 32) {
                if (nj == kHy41PfColdMaxJobs) {
                  flush_m32_wave();
                  q.wait();
                }
                const int cnt = std::min(32, nt - off);
                Hy41Int4Prefill32Job jb{};
                jb.gu_packed = reinterpret_cast<const uint32_t *>(work + lay.gu_a_off + static_cast<size_t>(ls) * lay.gu_a_e);
                jb.gu_scale = reinterpret_cast<const bf16 *>(work + lay.gu_b_off + static_cast<size_t>(ls) * lay.gu_b_e);
                jb.dn_packed = reinterpret_cast<const uint32_t *>(work + lay.dn_a_off + static_cast<size_t>(ls) * lay.dn_a_e);
                jb.dn_scale = reinterpret_cast<const bf16 *>(work + lay.dn_b_off + static_cast<size_t>(ls) * lay.dn_b_e);
                jb.n_tok = cnt;
                for (int j = 0; j < cnt; ++j) {
                  jb.tok_pos[j] = toks[off + j];
                  jb.tok_w[j] = wts[off + j];
                }
                s.pf_cold_jobs32_host[buf][nj++] = jb;
              }
            }
            flush_m32_wave();
          } else {
            int nj = 0;
            auto flush_m16_wave = [&]() {
              if (nj <= 0) return;
              if (nj > kHy41PfColdMaxJobs) throw std::runtime_error("hy41: cold M16 job wave overflow");
              q.memcpy(s.pf_cold_jobs16_dev[buf], s.pf_cold_jobs16_host[buf], static_cast<size_t>(nj) * sizeof(Hy41Int4PrefillJob));
              k_hy41_moe_int4_soa16_prefill_xmx(
                  q, rows, nj, cfg.moe_hidden, cfg.moe_intermediate,
                  lat_in_moe, s.pf_cold_jobs16_dev[buf], cfg.swiglu_limit,
                  s.moe_act_batch, s.moe_part_batch, s.lat_out_f32, /*zero_out=*/false,
                  nullptr, 0, cfg.hadamard_block);
              nj = 0;
            };
            for (int ls = 0; ls < grp.n_exp; ++ls) {
              const int ce = s.pf_group_ces[static_cast<size_t>(grp.exp_begin + ls)];
              const int g_e = s.pf_cold_ge_tmp[static_cast<size_t>(ce)];
              const int nt = e_cnt[g_e];
              const int32_t *toks = e_tok_flat + e_off[g_e];
              const float *wts = e_wt_flat + e_off[g_e];
              for (int off = 0; off < nt; off += 16) {
                if (nj == kHy41PfColdMaxJobs) {
                  flush_m16_wave();
                  q.wait();
                }
                const int cnt = std::min(16, nt - off);
                Hy41Int4PrefillJob jb{};
                jb.gu_packed = reinterpret_cast<const uint32_t *>(work + lay.gu_a_off + static_cast<size_t>(ls) * lay.gu_a_e);
                jb.gu_scale = reinterpret_cast<const bf16 *>(work + lay.gu_b_off + static_cast<size_t>(ls) * lay.gu_b_e);
                jb.dn_packed = reinterpret_cast<const uint32_t *>(work + lay.dn_a_off + static_cast<size_t>(ls) * lay.dn_a_e);
                jb.dn_scale = reinterpret_cast<const bf16 *>(work + lay.dn_b_off + static_cast<size_t>(ls) * lay.dn_b_e);
                jb.n_tok = cnt;
                for (int j = 0; j < cnt; ++j) {
                  jb.tok_pos[j] = toks[off + j];
                  jb.tok_w[j] = wts[off + j];
                }
                s.pf_cold_jobs16_host[buf][nj++] = jb;
              }
            }
            flush_m16_wave();
          }

          s.pf_grp_done_ev[buf] = q.ext_oneapi_submit_barrier();
          s.pf_grp_done_valid[buf] = true;

          // (f) Interleave Hot Slice k+1 on CCS CONCURRENTLY with Cold Group k+1 BCS DMA!
          if (s.pf_hot_interleave_active && s.pf_hot_interleave_next < s.pf_hot_interleave_total) {
            double th0 = (moe_pfp && rank == 0) ? moe_now() : 0.0;
            const int h_off = s.pf_hot_interleave_next;
            const int h_cnt = std::min(s.pf_hot_interleave_slice, s.pf_hot_interleave_total - h_off);
            if (s.pf_hot_interleave_is_iq) {
              k_hy41_moe_mixed_prefill64_xmx(
                  q, rows, h_cnt, cfg.moe_hidden, cfg.moe_intermediate,
                  lw.gu_fmt, lw.dn_fmt, &wcard.iq_tables, lat_in_moe,
                  s.pf_hot_interleave_need_int4 ? (s.pf_i4_jobs64_dev + h_off) : nullptr,
                  s.pf_iq_jobs64_dev + h_off,
                  cfg.swiglu_limit, s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
                  /*zero_out=*/false, nullptr, 0, cfg.hadamard_block);
            } else {
              k_hy41_moe_int4_soa16_prefill64_xmx(
                  q, rows, h_cnt, cfg.moe_hidden, cfg.moe_intermediate,
                  lat_in_moe, s.pf_i4_jobs64_dev + h_off, cfg.swiglu_limit,
                  s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
                  /*zero_out=*/false, nullptr, 0, cfg.hadamard_block);
            }
            s.pf_hot_interleave_next += h_cnt;
            if (moe_pfp && rank == 0) {
              q.wait();
              pf_prof.sub_moe_hot_ms += moe_now() - th0;
            }
          }
        }
        while (s.pf_hot_interleave_active && s.pf_hot_interleave_next < s.pf_hot_interleave_total) {
          double th0 = (moe_pfp && rank == 0) ? moe_now() : 0.0;
          const int h_off = s.pf_hot_interleave_next;
          const int h_cnt = std::min(128, s.pf_hot_interleave_total - h_off);
          if (s.pf_hot_interleave_is_iq) {
            k_hy41_moe_mixed_prefill64_xmx(
                q, rows, h_cnt, cfg.moe_hidden, cfg.moe_intermediate,
                lw.gu_fmt, lw.dn_fmt, &wcard.iq_tables, lat_in_moe,
                s.pf_hot_interleave_need_int4 ? (s.pf_i4_jobs64_dev + h_off) : nullptr,
                s.pf_iq_jobs64_dev + h_off,
                cfg.swiglu_limit, s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
                /*zero_out=*/false, nullptr, 0, cfg.hadamard_block);
          } else {
            k_hy41_moe_int4_soa16_prefill64_xmx(
                q, rows, h_cnt, cfg.moe_hidden, cfg.moe_intermediate,
                lat_in_moe, s.pf_i4_jobs64_dev + h_off, cfg.swiglu_limit,
                s.moe_act_batch, s.moe_part_batch, s.lat_out_f32,
                /*zero_out=*/false, nullptr, 0, cfg.hadamard_block);
          }
          s.pf_hot_interleave_next += h_cnt;
          if (moe_pfp && rank == 0) {
            q.wait();
            pf_prof.sub_moe_hot_ms += moe_now() - th0;
          }
        }
      };

      if (tp == 1) {
        run_cold_stream_rank(0);
      } else {
        std::vector<std::thread> ths;
        std::exception_ptr err;
        std::mutex err_mu;
        for (int rank = 0; rank < tp; ++rank) {
          if (cs[static_cast<size_t>(rank)].pf_groups.empty()) continue;
          ths.emplace_back([&, rank]() {
            try {
              run_cold_stream_rank(rank);
            } catch (...) {
              std::lock_guard<std::mutex> lk(err_mu);
              if (!err) err = std::current_exception();
            }
          });
        }
        for (auto &t : ths) t.join();
        if (err) std::rethrow_exception(err);
      }
    }

    // 2c) Dynamic VRAM Expert Cache (PORTING-COOKBOOK §B.7 #9):
    //     - Decode/Verify (!is_prefill && rows <= 16): W-TinyLFU promotion + 3-way hardware overlap (CCS + BCS + CPU).
    //     - Prefill (is_prefill && dyn_prefill_seed_on): opt-in Prefill-Seeded W-TinyLFU warm-start.
    const bool do_dyn_decode = dyn_cache_active && !use_pf_pcie_stream && !is_prefill && (rows <= 16);
    const bool do_dyn_prefill = dyn_cache_active && !use_pf_pcie_stream && is_prefill && dyn_prefill_seed_on;
    const bool do_dyn_step = do_dyn_decode || do_dyn_prefill;
    size_t dyn_wave0_count[4] = {0, 0, 0, 0};

    auto pack_dyn_wave = [&](CardScratch &s, const LayerWeights &lw, size_t op_begin, uint8_t *stage_base) -> size_t {
      const bool gu_iq = hy41_fmt_is_iq(lw.gu_fmt);
      const bool dn_iq = hy41_fmt_is_iq(lw.dn_fmt);
      const size_t gu_a_b = gu_iq ? lw.gu_iq_expert_bytes : (gu_pk_e * sizeof(uint32_t));
      const size_t gu_b_b = gu_iq ? 0u : (gu_sc_e * sizeof(bf16));
      const size_t dn_a_b = dn_iq ? lw.dn_iq_expert_bytes : (dn_pk_e * sizeof(uint32_t));
      const size_t dn_b_b = dn_iq ? 0u : (dn_sc_e * sizeof(bf16));
      auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t{63}; };
      s.dyn_offs_tmp.clear();
      s.dyn_spans_tmp.clear();
      size_t off = 0;
      size_t cnt = 0;
      for (size_t i = op_begin; i < s.dyn_ops_tmp.size(); ++i) {
        const auto &op = s.dyn_ops_tmp[i];
        const size_t need = align64(gu_a_b) + align64(gu_b_b) + align64(dn_a_b) + align64(dn_b_b);
        if (off + need > s.dyn_stage_bytes) break;
        CardScratch::DynSlotOffs o{};
        o.gu_a = off; off += align64(gu_a_b);
        o.gu_b = off; off += align64(gu_b_b);
        o.dn_a = off; off += align64(dn_a_b);
        o.dn_b = off; off += align64(dn_b_b);
        s.dyn_offs_tmp.push_back(o);
        const size_t ce = static_cast<size_t>(op.loc_e);
        const uint8_t *src_gu_a = gu_iq ? (lw.gu_iq_raw_host + ce * gu_a_b)
                                        : (reinterpret_cast<const uint8_t *>(lw.gu_packed_host) + ce * gu_a_b);
        const uint8_t *src_gu_b = gu_iq ? nullptr
                                        : (reinterpret_cast<const uint8_t *>(lw.gu_scale_host) + ce * gu_b_b);
        const uint8_t *src_dn_a = dn_iq ? (lw.dn_iq_raw_host + ce * dn_a_b)
                                        : (reinterpret_cast<const uint8_t *>(lw.dn_packed_host) + ce * dn_a_b);
        const uint8_t *src_dn_b = dn_iq ? nullptr
                                        : (reinterpret_cast<const uint8_t *>(lw.dn_scale_host) + ce * dn_b_b);
        s.dyn_spans_tmp.push_back({stage_base + o.gu_a, src_gu_a, gu_a_b});
        if (gu_b_b > 0) s.dyn_spans_tmp.push_back({stage_base + o.gu_b, src_gu_b, gu_b_b});
        s.dyn_spans_tmp.push_back({stage_base + o.dn_a, src_dn_a, dn_a_b});
        if (dn_b_b > 0) s.dyn_spans_tmp.push_back({stage_base + o.dn_b, src_dn_b, dn_b_b});
        ++cnt;
      }
      return cnt;
    };

    auto repack_dyn_wave = [&](sycl::queue &q, CardScratch &s, LayerWeights &lw,
                               size_t op_begin, size_t cnt, uint8_t *stage_base) {
      const bool gu_iq = hy41_fmt_is_iq(lw.gu_fmt);
      const bool dn_iq = hy41_fmt_is_iq(lw.dn_fmt);
      for (size_t i = 0; i < cnt; ++i) {
        const auto &op = s.dyn_ops_tmp[op_begin + i];
        const auto &o = s.dyn_offs_tmp[i];
        const size_t vslot = static_cast<size_t>(op.victim_slot);
        if (gu_iq) {
          k_hy41_repack_iq_raw_to_soa16_esimd(
              q, 1, 2 * cfg.moe_intermediate, cfg.moe_hidden, hy41_to_iq_fmt(lw.gu_fmt),
              reinterpret_cast<const uint16_t *>(stage_base + o.gu_a),
              lw.gu_iq_soa16_dev + vslot * lw.gu_iq_expert_u16);
        } else if (lw.int4_is_soa16) {
          k_hy41_repack_int4_raw_to_soa16_esimd(
              q, 1, 2 * cfg.moe_intermediate, cfg.moe_hidden,
              reinterpret_cast<const uint32_t *>(stage_base + o.gu_a),
              reinterpret_cast<const uint16_t *>(stage_base + o.gu_b),
              lw.gu_packed_dev + vslot * gu_pk_e,
              reinterpret_cast<uint16_t *>(lw.gu_scale_dev + vslot * gu_sc_e));
        } else {
          q.memcpy(lw.gu_packed_dev + vslot * gu_pk_e, stage_base + o.gu_a, gu_pk_e * sizeof(uint32_t));
          q.memcpy(lw.gu_scale_dev + vslot * gu_sc_e, stage_base + o.gu_b, gu_sc_e * sizeof(bf16));
        }
        if (dn_iq) {
          k_hy41_repack_iq_raw_to_soa16_esimd(
              q, 1, cfg.moe_hidden, cfg.moe_intermediate, hy41_to_iq_fmt(lw.dn_fmt),
              reinterpret_cast<const uint16_t *>(stage_base + o.dn_a),
              lw.dn_iq_soa16_dev + vslot * lw.dn_iq_expert_u16);
        } else if (lw.int4_is_soa16) {
          k_hy41_repack_int4_raw_to_soa16_esimd(
              q, 1, cfg.moe_hidden, cfg.moe_intermediate,
              reinterpret_cast<const uint32_t *>(stage_base + o.dn_a),
              reinterpret_cast<const uint16_t *>(stage_base + o.dn_b),
              lw.dn_packed_dev + vslot * dn_pk_e,
              reinterpret_cast<uint16_t *>(lw.dn_scale_dev + vslot * dn_sc_e));
        } else {
          q.memcpy(lw.dn_packed_dev + vslot * dn_pk_e, stage_base + o.dn_a, dn_pk_e * sizeof(uint32_t));
          q.memcpy(lw.dn_scale_dev + vslot * dn_sc_e, stage_base + o.dn_b, dn_sc_e * sizeof(bf16));
        }
      }
    };

    if (do_dyn_step) {
      for (int rank = 0; rank < tp; ++rank) {
        auto &s = cs[static_cast<size_t>(rank)];
        const auto &lw = cw[static_cast<size_t>(rank)].layers[static_cast<size_t>(lid)];
        s.dyn_ops_tmp.clear();
        if (!s.dyn_cache.layer_active(lid)) continue;
        s.dyn_act_e_tmp.clear();
        s.dyn_act_nt_tmp.clear();
        if (active_exps != nullptr) {
          for (int g_e : *active_exps) {
            if (g_e >= lw.e_begin && g_e < lw.e_begin + lw.e_local) {
              const int nt = e_cnt[g_e];
              if (nt > 0) {
                s.dyn_act_e_tmp.push_back(g_e - lw.e_begin);
                s.dyn_act_nt_tmp.push_back(nt);
              }
            }
          }
        } else {
          for (int loc_e = 0; loc_e < lw.e_local; ++loc_e) {
            const int nt = e_cnt[lw.e_begin + loc_e];
            if (nt > 0) {
              s.dyn_act_e_tmp.push_back(loc_e);
              s.dyn_act_nt_tmp.push_back(nt);
            }
          }
        }
        if (do_dyn_prefill) {
          s.dyn_cache.plan_prefill_layer(lid, lw.local_to_slot.data(),
                                         s.dyn_act_e_tmp.data(), s.dyn_act_nt_tmp.data(),
                                         static_cast<int>(s.dyn_act_e_tmp.size()), rows, dyn_cfg, s.dyn_ops_tmp);
        } else {
          s.dyn_cache.plan_layer(lid, lw.local_to_slot.data(),
                                 s.dyn_act_e_tmp.data(), s.dyn_act_nt_tmp.data(),
                                 static_cast<int>(s.dyn_act_e_tmp.size()), dyn_cfg, s.dyn_ops_tmp);
        }
        if (s.dyn_ops_tmp.empty()) continue;

        const int buf = s.dyn_buf_parity & 1;
        uint8_t *stage_base = s.dyn_streamer.active() ? s.dyn_streamer.stage_slab(buf) : s.dyn_stage_fallback;
        const size_t w0_n = pack_dyn_wave(s, lw, 0u, stage_base);
        dyn_wave0_count[static_cast<size_t>(rank)] = w0_n;
        if (w0_n == 0) {
          s.dyn_ops_tmp.clear();
          continue;
        }
        if (s.dyn_streamer.active()) {
          // WAR guard on stage_slab[buf] (previous repack on this ping-pong slab finished 2 layers ago -> 0.0 ms!)
          if (s.dyn_repack_valid[buf]) {
            s.dyn_repack_ev[buf].wait();
            s.dyn_repack_valid[buf] = false;
          }
          s.dyn_streamer.submit_group(buf, s.dyn_spans_tmp.data(), s.dyn_spans_tmp.size());
        }
      }
    }

    // 3) Execute EPYC AVX2 cold-expert pool DIRECTLY on calling thread + lock-free spin pool
    //    while GPU hot experts + async BCS Wave 0 promotions run concurrently (3-way overlap!),
    //    then upload & accumulate [rows, 1536] F32 onto rank 0!
    if (cpu_moe && !cpu_jobs.empty()) {
      auto &s0 = cs[0];
      const Hy41RowSpan span = use_cold_fastpath
          ? compute_hy41_cold_row_span(rows, cpu_jobs.data(), static_cast<int>(cpu_jobs.size()))
          : Hy41RowSpan{0, rows - 1, rows};
      if (!span.empty()) {
        const size_t row_off = static_cast<size_t>(span.min_row) * static_cast<size_t>(cfg.moe_hidden);
        const size_t span_elems = static_cast<size_t>(span.span_rows()) * static_cast<size_t>(cfg.moe_hidden);
        const bool do_direct = use_cold_fastpath && use_cold_direct_add &&
                               s0.cpu_out_direct_ready && (rows <= CardScratch::kCpuDirectMaxRows);
        if (do_direct) {
          const int p = s0.cpu_out_direct_parity & 1;
          if (s0.cpu_out_direct_valid[p]) {
            s0.cpu_out_direct_ev[p].wait();
            s0.cpu_out_direct_valid[p] = false;
          }
          cpu_moe->execute(rows, cfg.moe_hidden, cfg.moe_intermediate, cfg.swiglu_limit,
                           s0.cpu_lat_in_host, cpu_jobs.data(), static_cast<int>(cpu_jobs.size()),
                           s0.cpu_lat_out_direct[p], /*zero_out=*/true, cfg.hadamard_block);
          s0.cpu_out_direct_ev[p] = k_add_f32_into_f32(
              *qs[0], static_cast<int>(span_elems),
              s0.cpu_lat_out_direct[p] + row_off, s0.lat_out_f32 + row_off);
          s0.cpu_out_direct_valid[p] = true;
          s0.cpu_out_direct_parity ^= 1;
        } else {
          cpu_moe->execute(rows, cfg.moe_hidden, cfg.moe_intermediate, cfg.swiglu_limit,
                           s0.cpu_lat_in_host, cpu_jobs.data(), static_cast<int>(cpu_jobs.size()),
                           s0.cpu_lat_out_host, /*zero_out=*/true, cfg.hadamard_block);
          qs[0]->memcpy(s0.cpu_lat_out_dev + row_off, s0.cpu_lat_out_host + row_off, span_elems * sizeof(float));
          k_add_f32_into_f32(*qs[0], static_cast<int>(span_elems),
                             s0.cpu_lat_out_dev + row_off, s0.lat_out_f32 + row_off);
        }
      }
    }

    // 3b) Finalize Dynamic VRAM Expert Cache promotions (Wave 0 overlapped + any Wave 1..N for prefill seed -> commit!)
    if (do_dyn_step) {
      for (int rank = 0; rank < tp; ++rank) {
        auto &q = *qs[static_cast<size_t>(rank)];
        auto &s = cs[static_cast<size_t>(rank)];
        auto &lw = cw[static_cast<size_t>(rank)].layers[static_cast<size_t>(lid)];
        const size_t w0_n = dyn_wave0_count[static_cast<size_t>(rank)];
        if (s.dyn_ops_tmp.empty() || w0_n == 0) continue;
        if (!q.is_in_order()) {
          throw std::invalid_argument("hy41: dynamic expert cache requires an in-order SYCL queue");
        }

        const auto pt0 = std::chrono::steady_clock::now();
        // Finish Wave 0 (already DMAd during cpu_moe if BCS active!)
        {
          const int buf = s.dyn_buf_parity & 1;
          uint8_t *stage_base = s.dyn_streamer.active() ? s.dyn_streamer.stage_slab(buf) : s.dyn_stage_fallback;
          if (s.dyn_streamer.active()) {
            s.dyn_streamer.wait_group(buf);
          } else {
            for (const auto &sp : s.dyn_spans_tmp) q.memcpy(sp.dst_dev, sp.src_host, sp.bytes);
          }
          repack_dyn_wave(q, s, lw, 0u, w0_n, stage_base);
          if (s.dyn_streamer.active()) {
            s.dyn_repack_ev[buf] = q.ext_oneapi_submit_barrier();
            s.dyn_repack_valid[buf] = true;
            s.dyn_buf_parity ^= 1;
          }
        }
        // Any remaining waves (only possible during opt-in prefill seeding when > stage_slab capacity)
        size_t done = w0_n;
        while (done < s.dyn_ops_tmp.size()) {
          const int buf = s.dyn_buf_parity & 1;
          uint8_t *stage_base = s.dyn_streamer.active() ? s.dyn_streamer.stage_slab(buf) : s.dyn_stage_fallback;
          const size_t wn = pack_dyn_wave(s, lw, done, stage_base);
          if (wn == 0) break;
          if (s.dyn_streamer.active()) {
            if (s.dyn_repack_valid[buf]) {
              s.dyn_repack_ev[buf].wait();
              s.dyn_repack_valid[buf] = false;
            }
            s.dyn_streamer.submit_group(buf, s.dyn_spans_tmp.data(), s.dyn_spans_tmp.size());
            s.dyn_streamer.wait_group(buf);
          } else {
            for (const auto &sp : s.dyn_spans_tmp) q.memcpy(sp.dst_dev, sp.src_host, sp.bytes);
          }
          repack_dyn_wave(q, s, lw, done, wn, stage_base);
          if (s.dyn_streamer.active()) {
            s.dyn_repack_ev[buf] = q.ext_oneapi_submit_barrier();
            s.dyn_repack_valid[buf] = true;
            s.dyn_buf_parity ^= 1;
          }
          done += wn;
        }
        s.dyn_ops_tmp.resize(done);
        const double p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pt0).count();
        if (do_dyn_prefill) {
          s.dyn_cache.commit_prefill_layer(lid, lw.local_to_slot.data(), s.dyn_ops_tmp, p_ms);
        } else {
          s.dyn_cache.commit_layer(lid, lw.local_to_slot.data(), s.dyn_ops_tmp, p_ms);
        }
      }
      if (!do_dyn_prefill && lid == cfg.layers - 1) {
        ++dyn_log_steps;
        if ((dyn_log_steps % 64u) == 0u) {
          std::fprintf(stderr, "hy41: %s (step=%llu)\n",
                       cs[0].dyn_cache.format_telemetry().c_str(),
                       static_cast<unsigned long long>(dyn_log_steps));
        }
      }
    }
    return all_direct_bf16;
  }


  // Modular GPU enqueue blocks (shared identically by direct execution AND SYCL command_graph recording!)
  struct NextIhcSpec {
    int lid = -1;
    bool is_mlp = false;
  };

  // Fused WIRE_I8 P2P AllReduce + RMSNorm + iHC Residual Add (+ optional NEXT iHC pre + RMSNorm epilogue!)
  // Returns true iff `next_spec` was fused and already populated s.hc_post + s.h_norm for the next sublayer.
  bool allreduce_rmsnorm_ihc(int rows, int dim, bf16 *(CardScratch::*field), int lid, int norm_kind,
                             int fixed_parity = -1, const NextIhcSpec *next_spec = nullptr) {
    // norm_kind: 0 = post_proj_norm (attn), 1 = post_fc2_norm (L0 dense), 2 = combine_out_norm (MoE)
    auto get_norm = [&](const LayerWeights &lw) -> const bf16 * {
      return (norm_kind == 0) ? lw.post_proj_norm : ((norm_kind == 1) ? lw.post_fc2_norm : lw.combine_out_norm);
    };
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    if (tp > 1 && use_p2p_ar && use_wire_i8 && rows <= 16 && dim == 3072 &&
        static_cast<uint32_t>(rows * 24) * 64u <= p2p_slot_words &&
        static_cast<uint32_t>(n / 2u) <= p2p_slot_words) {
      const int par = (fixed_parity >= 0) ? fixed_parity : static_cast<int>(p2p_seq++ % 3u);
      const bool do_next = use_ar_fuse_next && (next_spec != nullptr) &&
                           (next_spec->lid >= 0) && (next_spec->lid < cfg.layers);
      for (int r = 0; r < tp; ++r) {
        auto &s = cs[static_cast<size_t>(r)];
        const auto &lw = cw[static_cast<size_t>(r)].layers[static_cast<size_t>(lid)];
        NextIhcPreArgs na;
        if (do_next) {
          const auto &nlw = cw[static_cast<size_t>(r)].layers[static_cast<size_t>(next_spec->lid)];
          na.fn = next_spec->is_mlp ? nlw.hc_mlp_fn : nlw.hc_attn_fn;
          na.base = next_spec->is_mlp ? nlw.hc_mlp_base : nlw.hc_attn_base;
          na.scale = next_spec->is_mlp ? nlw.hc_mlp_scale : nlw.hc_attn_scale;
          na.norm_w = next_spec->is_mlp ? nlw.post_attn_ln : nlw.input_ln;
          na.out_post = s.hc_post;
          na.out_norm = s.h_norm;
          na.hc_magnitude = cfg.hc_magnitude;
          na.hc_eps = cfg.hc_eps;
        }
        k_p2p_allreduce_i8_rmsnorm_ihc(*qs[static_cast<size_t>(r)], make_p2p(r, par), rows, dim,
                                       s.*field, get_norm(lw), cfg.rms_eps, s.streams, s.hc_post,
                                       do_next ? &na : nullptr);
      }
      return do_next;
    }
    if (tp == 1 && use_ar_fuse_next && use_tp1_fuse_next && next_spec != nullptr &&
        next_spec->lid >= 0 && next_spec->lid < cfg.layers && rows <= 16 && dim == 3072) {
      auto &q = *qs[0];
      auto &s = cs[0];
      const auto &lw = cw[0].layers[static_cast<size_t>(lid)];
      const auto &nlw = cw[0].layers[static_cast<size_t>(next_spec->lid)];
      NextIhcPreArgs na;
      na.fn = next_spec->is_mlp ? nlw.hc_mlp_fn : nlw.hc_attn_fn;
      na.base = next_spec->is_mlp ? nlw.hc_mlp_base : nlw.hc_attn_base;
      na.scale = next_spec->is_mlp ? nlw.hc_mlp_scale : nlw.hc_attn_scale;
      na.norm_w = next_spec->is_mlp ? nlw.post_attn_ln : nlw.input_ln;
      na.out_post = s.hc_post;
      na.out_norm = s.h_norm;
      na.hc_magnitude = cfg.hc_magnitude;
      na.hc_eps = cfg.hc_eps;
      k_tp1_rmsnorm_ihc_res_next_pre(q, rows, dim, s.*field, get_norm(lw), cfg.rms_eps, s.streams, s.hc_post, na);
      return true;
    }
    allreduce_bf16(rows, dim, field, fixed_parity);
    for (int rank = 0; rank < tp; ++rank) {
      auto &q = *qs[static_cast<size_t>(rank)];
      auto &s = cs[static_cast<size_t>(rank)];
      const auto &lw = cw[static_cast<size_t>(rank)].layers[static_cast<size_t>(lid)];
      k_rmsnorm_ihc_residual_add(q, rows, dim, s.*field, get_norm(lw), cfg.rms_eps, s.streams, s.hc_post);
    }
    return false;
  }

  bool enqueue_engram_gpu(int lid, int eslot, int rows) {
    const int H = cfg.hidden;
    const bool fuse_ihc = use_fuse_engram_ihc && (rows <= 8) && (H == 3072);
    for (int rank = 0; rank < tp; ++rank) {
      auto &q = *qs[static_cast<size_t>(rank)];
      auto &s = cs[static_cast<size_t>(rank)];
      const auto &lw = cw[static_cast<size_t>(rank)].layers[static_cast<size_t>(lid)];
      k_engram_head_norm(q, rows, s.eng_embs_all[eslot], lw.eng_head_norms, s.eng_flat);
      // Fused 5-projection [key[0..3] ; val] in ONE XMX launch (-16 launches/tok!)
      lin(q, s, rows, 5 * H, 1536, s.eng_flat, lw.eng_kv_proj, lw.eng_kv_bias, s.eng_kv_out);
      if (fuse_ihc) {
        k_engram_gate_add_ihc(q, rows, H, s.streams, s.eng_kv_out, lw.eng_norm_key, lw.eng_norm_query,
                              lw.eng_pre_gamma, lw.eng_hc_scales, s.eng_mask,
                              lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale,
                              cfg.hc_magnitude, cfg.hc_eps, cfg.rms_eps, lw.input_ln, s.hc_post, s.h_norm);
      } else {
        k_engram_gate_add(q, rows, H, s.streams, s.eng_kv_out, lw.eng_norm_key, lw.eng_norm_query,
                          lw.eng_pre_gamma, lw.eng_hc_scales, s.eng_mask);
      }
    }
    return fuse_ihc;
  }

  void enqueue_attn_compute(int lid, int rows, bool skip_idx_select = false, bool is_tree = false,
                            bool ihc_pre_done = false, bool reuse_idx = false) {
    const int H = cfg.hidden;
    const bool is_swa = cfg.is_swa_layer(lid);
    const float rope_theta = is_swa ? cfg.swa_rope_theta : cfg.dsa_rope_theta;
    const int cache_slot = is_swa ? cfg.swa_slot(lid) : cfg.dsa_slot(lid);
    const int dslot = dfly21 ? dfly_layer_slot(lid) : -1;
    const bool pfp = pf_prof.enabled && (rows > 16);
    auto pf_now = []() {
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto pf_sync = [&]() {
      if (pfp) for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();
    };
    double t_p0 = pfp ? (pf_sync(), pf_now()) : 0.0;
    for (int rank = 0; rank < tp; ++rank) {
      auto &q = *qs[static_cast<size_t>(rank)];
      auto &s = cs[static_cast<size_t>(rank)];
      const auto &lw = cw[static_cast<size_t>(rank)].layers[static_cast<size_t>(lid)];
      const int nh = lw.local_heads;
      const int lg_dim = nh * cfg.v_head_dim;
      const int32_t *rope_pos_ptr = is_tree ? s.d_rope_pos : s.d_pos;
      const uint16_t *tmask_ptr = is_tree ? s.d_tree_mask : nullptr;

      // Fused 32-WG ESIMD iHC pre_post + input_ln (skipped when fused into prior AR epilogue!)
      if (!ihc_pre_done) {
        k_ihc_pre_rmsnorm(q, rows, H, s.streams, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale,
                          cfg.hc_magnitude, cfg.hc_eps, cfg.rms_eps, lw.input_ln, s.hc_post, s.h_norm, s.ihc_part);
      }
      if (pfp && rank == 0) { q.wait(); double t1 = pf_now(); pf_prof.ihc_ms += t1 - t_p0; t_p0 = t1; }

      const bool has_idx = !is_swa && lw.has_indexer && use_sparse_indexer && !s.idx_group_keys.empty();
      const int n_qkvg = lg_dim + cfg.q_lora_rank + 576 + (lw.qkvg_has_idx_wk ? 128 : 0);
      const int qb_n = nh * cfg.qk_head_dim();
      const int tile_step = std::max(1, attn_mr);
      if (rows > tile_step && (is_tree || reuse_idx)) {
        throw std::invalid_argument("hy41: tree/reuse_idx rows exceed attn_mr");
      }

      // Causal sub-tile loop over attn_mr (1 iteration for decode/graphs rows<=attn_mr; 4x smaller MLA arena at c4096!)
      // Balance penultimate tile by 16 rows (4-aligned) if tail would be 1..16 so prefill tails stay on fast XMX prefill MLA!
      for (int r0 = 0; r0 < rows; ) {
        int tr = std::min(tile_step, rows - r0);
        const int rem_after = rows - (r0 + tr);
        if (rem_after > 0 && rem_after <= 16 && tr > 32) tr -= 16;
        const bf16 *h_norm_tile = s.h_norm + static_cast<size_t>(r0) * static_cast<size_t>(H);
        const int32_t *slots_tile = s.d_slots + r0;
        const int32_t *pos_tile = s.d_pos + r0;
        const int32_t *rope_pos_tile = is_tree ? rope_pos_ptr : pos_tile;
        bf16 *attn_out_tile = s.attn_out + static_cast<size_t>(r0) * static_cast<size_t>(H);
        float *dfly_tap = (rank == 0 && dslot >= 0) ? (s.dfly_lat_dev[dslot] + static_cast<size_t>(r0) * 576u) : nullptr;

        // Fused [linear_gate ; q_a_proj ; kv_a_proj (; idx_wk on DSA)] -> 1 launch instead of 4!
        // tr<=8 uses persistent 8-row qkvg_m1 (~284 KiB) so gate_ptr stays valid without colliding with arena q_abs/o_gated,
        // eliminating 42 k_split3/4 launches + 21 MiB scalar DRAM copies per verify step!
        static const bool use_zero_split_dec = env_flag_on("XEN_HY41_ZERO_SPLIT_DEC", true);
        const bool zero_split_dec = use_zero_split_dec && (tr >= 2) && (tr <= 8) && (lw.kv_b_uv_i8 != nullptr) &&
                                    (cfg.q_lora_rank == 1024) && (cfg.kv_lora_rank == 512) && (cfg.qk_rope_head_dim == 64);
        bf16 *qkvg_buf = (tr == 1 || zero_split_dec) ? s.qkvg_m1 : s.qkvg_out;
        lin(q, s, tr, n_qkvg, H, h_norm_tile, lw.qkvg_proj, nullptr, qkvg_buf);
        bf16 *gate_ptr = s.gate_raw;
        int gate_stride = lg_dim;
        bf16 *qa_ptr = s.q_a;
        bf16 *kva_ptr = s.kv_a;
        const bf16 *qa_in_strided = nullptr;
        const bf16 *idx_in_strided = nullptr;
        int qkvg_in_stride = 0;
        bf16 *idx_ktok_ptr = has_idx ? (is_tree ? s.idx_k_tok_tree[static_cast<size_t>(cache_slot)] : s.idx_k_tok) : nullptr;
        if (tr == 1) {
          gate_ptr = qkvg_buf;
          qa_ptr = qkvg_buf + lg_dim;
          kva_ptr = qkvg_buf + lg_dim + cfg.q_lora_rank;
          if (lw.qkvg_has_idx_wk && has_idx) {
            bf16 *fused_ktok = qkvg_buf + lg_dim + cfg.q_lora_rank + 576;
            if (is_tree) {
              q.memcpy(idx_ktok_ptr, fused_ktok, 128u * sizeof(bf16));
            } else {
              idx_ktok_ptr = fused_ktok;
            }
          }
        } else if (zero_split_dec) {
          gate_ptr = qkvg_buf;
          gate_stride = n_qkvg;
          qa_in_strided = qkvg_buf + lg_dim;
          kva_ptr = qkvg_buf + lg_dim + cfg.q_lora_rank;
          qkvg_in_stride = n_qkvg;
          if (lw.qkvg_has_idx_wk && has_idx) {
            idx_in_strided = qkvg_buf + lg_dim + cfg.q_lora_rank + 576;
          }
        } else if (lw.qkvg_has_idx_wk) {
          k_split4_rows_bf16(q, tr, lg_dim, cfg.q_lora_rank, 576, 128,
                             qkvg_buf, s.gate_raw, s.q_a, s.kv_a, idx_ktok_ptr);
        } else {
          k_split3_rows_bf16(q, tr, lg_dim, cfg.q_lora_rank, 576, qkvg_buf, s.gate_raw, s.q_a, s.kv_a);
        }

        if (pfp && rank == 0) { q.wait(); double t1 = pf_now(); pf_prof.sub_qkvg_ms += t1 - t_p0; pf_prof.absorb_kv_ms += t1 - t_p0; t_p0 = t1; }

        // Fused M=1 q_a RMSNorm + q_b_proj Q8_G32 + kv_a store (+ DSA idx_update_groups): -54 launches/tok!
        const bool can_fuse_qb_kv = use_fuse_qb_kv_idx && (tr == 1) && (cfg.q_lora_rank == 1536) &&
                                    (cfg.kv_lora_rank == 512) && (cfg.qk_rope_head_dim == 64) &&
                                    lw.q_b_proj.vnni && (lw.q_b_proj.i8_w != nullptr) && ((qb_n & 15) == 0) &&
                                    (qa_ptr != s.q_a);
        const bool fuse_idx_in_qb = can_fuse_qb_kv && has_idx && !is_tree && lw.qkvg_has_idx_wk && (idx_ktok_ptr != nullptr);
        if (can_fuse_qb_kv) {
          k_hy41_qb_qa_kv_idx_m1(
              q, qb_n, qa_ptr, s.q_a, lw.q_a_ln, lw.q_b_proj.i8_w, lw.q_b_proj.i8_sc, lw.q_b_proj.stream_l2, s.q_full,
              kva_ptr, lw.kv_a_ln, cfg.rms_eps, rope_theta, slots_tile, pos_tile,
              is_swa, swa_ring_cap, opt.max_ctx, model::hy41_dsa_kernel_kv_mode(opt.kv_mode),
              is_swa ? s.swa_kv_bf16[static_cast<size_t>(cache_slot)] : nullptr,
              (!is_swa && opt.kv_mode == 0) ? s.dsa_kv_i8[static_cast<size_t>(cache_slot)] : nullptr,
              (!is_swa && opt.kv_mode == 0) ? s.dsa_kv_s_f32[static_cast<size_t>(cache_slot)] : nullptr,
              (!is_swa && opt.kv_mode != 0) ? s.dsa_kv_i4[static_cast<size_t>(cache_slot)] : nullptr,
              (!is_swa && opt.kv_mode != 0) ? s.dsa_kv_i4_s[static_cast<size_t>(cache_slot)] : nullptr,
              dfly_tap, is_tree ? s.d_rope_pos : nullptr,
              fuse_idx_in_qb ? max_groups : 0,
              fuse_idx_in_qb ? idx_ktok_ptr : nullptr,
              fuse_idx_in_qb ? lw.idx_k_norm : nullptr,
              fuse_idx_in_qb ? lw.idx_comp_val_w : nullptr,
              fuse_idx_in_qb ? lw.idx_comp_gate_w : nullptr,
              fuse_idx_in_qb ? lw.idx_comp_pos_bias : nullptr,
              fuse_idx_in_qb ? lw.idx_comp_norm_w : nullptr,
              fuse_idx_in_qb ? s.idx_tail_keys[static_cast<size_t>(cache_slot)] : nullptr,
              fuse_idx_in_qb ? s.idx_group_keys[static_cast<size_t>(cache_slot)] : nullptr);
          qa_ptr = s.q_a;
          if (pfp && rank == 0) { q.wait(); double t1 = pf_now(); pf_prof.qkv_qb_ms += t1 - t_p0; t_p0 = t1; }
        } else {
          // Fused q_a RMSNorm + kv_a RMSNorm/GLM-RoPE/KV-store in ONE launch (-42 launches/step!)
          k_mla_qa_norm_and_kv_store(
              q, tr, cfg.q_lora_rank, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
              qa_ptr, lw.q_a_ln, kva_ptr, lw.kv_a_ln, cfg.rms_eps, rope_theta,
              slots_tile, pos_tile, is_swa, swa_ring_cap, opt.max_ctx, model::hy41_dsa_kernel_kv_mode(opt.kv_mode),
              is_swa ? s.swa_kv_bf16[static_cast<size_t>(cache_slot)] : nullptr,
              (!is_swa && opt.kv_mode == 0) ? s.dsa_kv_i8[static_cast<size_t>(cache_slot)] : nullptr,
              (!is_swa && opt.kv_mode == 0) ? s.dsa_kv_s_f32[static_cast<size_t>(cache_slot)] : nullptr,
              (!is_swa && opt.kv_mode != 0) ? s.dsa_kv_i4[static_cast<size_t>(cache_slot)] : nullptr,
              (!is_swa && opt.kv_mode != 0) ? s.dsa_kv_i4_s[static_cast<size_t>(cache_slot)] : nullptr,
              dfly_tap, is_tree ? s.d_rope_pos : nullptr,
              qa_in_strided, qkvg_in_stride, idx_in_strided, idx_in_strided ? idx_ktok_ptr : nullptr);
          if (pfp && rank == 0) { q.wait(); double t1 = pf_now(); pf_prof.sub_qa_kv_ms += t1 - t_p0; pf_prof.absorb_kv_ms += t1 - t_p0; t_p0 = t1; }

          lin(q, s, tr, qb_n, cfg.q_lora_rank, qa_ptr, lw.q_b_proj, nullptr, s.q_full);
          if (pfp && rank == 0) { q.wait(); double t1 = pf_now(); pf_prof.qkv_qb_ms += t1 - t_p0; t_p0 = t1; }
        }
        // Fused GLM RoPE + Q8_G32 VNNI-2 XMX MLA Q-absorption (uses true depth rope_pos for ZE tree!)
        if (lw.kv_b_uk_i8) {
          k_mla_absorb_q_q8(q, tr, nh, s.q_full, lw.kv_b_uk_i8, lw.kv_b_uk_sc, s.q_abs, rope_pos_tile, rope_theta);
        } else {
          k_mla_absorb_q(q, tr, nh, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.kv_lora_rank, cfg.v_head_dim,
                         s.q_full, lw.kv_b_proj, s.q_abs, s.legacy_scratch_a, s.legacy_scratch_b, rope_pos_tile, rope_theta);
        }

        if (pfp && rank == 0) { q.wait(); double t1 = pf_now(); pf_prof.sub_abs_q_ms += t1 - t_p0; pf_prof.idx_ms += t1 - t_p0; t_p0 = t1; }

        const int32_t *sparse_ptr = nullptr;
        int sparse_k = 0;
        if (has_idx) {
          if (!lw.qkvg_has_idx_wk) {
            lin(q, s, tr, 128, H, h_norm_tile, lw.idx_wk, nullptr, idx_ktok_ptr);
          }
          if (!is_tree && !fuse_idx_in_qb) {
            k_idx_update_groups(
                q, tr, max_groups, idx_ktok_ptr, lw.idx_k_norm,
                lw.idx_comp_val_w, lw.idx_comp_gate_w, lw.idx_comp_pos_bias, lw.idx_comp_norm_w,
                cfg.rms_eps, rope_theta, slots_tile, pos_tile,
                s.idx_k_norm, s.idx_tail_keys[static_cast<size_t>(cache_slot)],
                s.idx_group_keys[static_cast<size_t>(cache_slot)]);
          }
          if (!skip_idx_select) {
            if (reuse_idx && tr > 1 && s.idx_anchor_2048 != nullptr) {
              lin(q, s, 1, 2048, cfg.q_lora_rank, qa_ptr, lw.idx_wq_b, nullptr, s.idx_q);
              k_idx_rope_q_tail64(q, 1, s.idx_q, rope_pos_tile, rope_theta);
              lin(q, s, 1, 16, H, h_norm_tile, lw.idx_head_w_proj, nullptr, nullptr, s.idx_hw);
              k_idx_score_and_select(
                  q, 1, opt.max_ctx, max_groups, s.idx_q, s.idx_hw,
                  s.idx_group_keys[static_cast<size_t>(cache_slot)],
                  slots_tile, is_tree ? s.d_idx_hist_pos : pos_tile, s.idx_scores, s.idx_anchor_2048, s.idx_q_tile);
              k_idx_broadcast_verify_reuse(
                  q, tr, opt.max_ctx, is_tree, pos_tile, is_tree ? s.d_idx_hist_pos : nullptr,
                  s.idx_anchor_2048, s.idx_topk_out, kSparseReuseLocalTail);
            } else {
              lin(q, s, tr, 2048, cfg.q_lora_rank, qa_ptr, lw.idx_wq_b, nullptr, s.idx_q);
              k_idx_rope_q_tail64(q, tr, s.idx_q, rope_pos_tile, rope_theta);
              lin(q, s, tr, 16, H, h_norm_tile, lw.idx_head_w_proj, nullptr, nullptr, s.idx_hw);
              k_idx_score_and_select(
                  q, tr, opt.max_ctx, max_groups, s.idx_q, s.idx_hw,
                  s.idx_group_keys[static_cast<size_t>(cache_slot)],
                  slots_tile, is_tree ? s.d_idx_hist_pos : pos_tile, s.idx_scores, s.idx_topk_out, s.idx_q_tile);
            }
            sparse_ptr = s.idx_topk_out;
            sparse_k = 2048;
          }
        }

        if (pfp && rank == 0) { q.wait(); double t1 = pf_now(); pf_prof.sub_idx_only_ms += t1 - t_p0; pf_prof.idx_ms += t1 - t_p0; t_p0 = t1; }
        const bool fuse_merge_projv =
            use_fuse_mla_merge && (tr <= 8) && (cfg.kv_lora_rank == 512) && (cfg.qk_rope_head_dim == 64) &&
            (lw.kv_b_uv_i8 != nullptr) && (use_dec_attn_xmx || is_tree) &&
            (s.mla_split_acc != nullptr) && (s.mla_split_ml != nullptr);
        const int mla_n_splits = (tr == 1) ? 16 : ((tr <= 4) ? 8 : 4);
        k_mla_attend_latent_sinks(
            q, tr, nh, cfg.kv_lora_rank, cfg.qk_rope_head_dim, s.q_abs, lw.sinks,
            slots_tile, pos_tile, is_swa, cfg.sliding_window, swa_ring_cap, opt.max_ctx, model::hy41_dsa_kernel_kv_mode(opt.kv_mode),
            is_swa ? s.swa_kv_bf16[static_cast<size_t>(cache_slot)] : nullptr,
            (!is_swa && opt.kv_mode == 0) ? s.dsa_kv_i8[static_cast<size_t>(cache_slot)] : nullptr,
            (!is_swa && opt.kv_mode == 0) ? s.dsa_kv_s_f32[static_cast<size_t>(cache_slot)] : nullptr,
            (!is_swa && opt.kv_mode != 0) ? s.dsa_kv_i4[static_cast<size_t>(cache_slot)] : nullptr,
            (!is_swa && opt.kv_mode != 0) ? s.dsa_kv_i4_s[static_cast<size_t>(cache_slot)] : nullptr,
            sparse_ptr, sparse_k, s.o_lat,
            (tr <= 8) ? s.mla_split_acc : nullptr,
            (tr <= 8) ? s.mla_split_ml : nullptr,
            is_tree ? s.d_rope_pos : nullptr,
            tmask_ptr,
            /*skip_merge=*/fuse_merge_projv);
        if (pfp && rank == 0) { q.wait(); double t1 = pf_now(); pf_prof.mla_ms += t1 - t_p0; t_p0 = t1; }
        if (lw.kv_b_uv_i8) {
          if (fuse_merge_projv) {
            k_mla_project_v_and_gate_q8(q, tr, nh, s.o_lat, lw.kv_b_uv_i8, lw.kv_b_uv_sc, gate_ptr, s.o_gated,
                                        s.mla_split_acc, s.mla_split_ml, lw.sinks, mla_n_splits, 16, gate_stride);
          } else {
            k_mla_project_v_and_gate_q8(q, tr, nh, s.o_lat, lw.kv_b_uv_i8, lw.kv_b_uv_sc, gate_ptr, s.o_gated,
                                        nullptr, nullptr, nullptr, 0, 16, gate_stride);
          }
        } else {
          k_mla_project_v_and_gate(q, tr, nh, cfg.qk_nope_head_dim, cfg.kv_lora_rank, cfg.v_head_dim,
                                   s.o_lat, lw.kv_b_proj, gate_ptr, s.o_gated, s.legacy_scratch_a, s.legacy_scratch_b);
        }
        if (pfp && rank == 0) { q.wait(); double t1 = pf_now(); pf_prof.sub_projv_only_ms += t1 - t_p0; pf_prof.projv_o_ms += t1 - t_p0; t_p0 = t1; }
        lin(q, s, tr, H, nh * cfg.v_head_dim, s.o_gated, lw.o_proj, nullptr, attn_out_tile);
        if (pfp && rank == 0) { q.wait(); double t1 = pf_now(); pf_prof.sub_oproj_ms += t1 - t_p0; pf_prof.projv_o_ms += t1 - t_p0; t_p0 = t1; }
        r0 += tr;
      }
    }
    if (pfp) pf_sync();
  }

  bool enqueue_attn_ar_res(int lid, int rows, const NextIhcSpec *next_spec = nullptr) {
    return allreduce_rmsnorm_ihc(rows, cfg.hidden, &CardScratch::attn_out, lid, /*norm_kind=*/0,
                                 (lid == 0) ? 2 : 0, next_spec);
  }

  bool enqueue_l0_dense(int rows, bool ihc_pre_done = false, const NextIhcSpec *next_spec = nullptr) {
    const int H = cfg.hidden;
    for (int rank = 0; rank < tp; ++rank) {
      auto &q = *qs[static_cast<size_t>(rank)];
      auto &s = cs[static_cast<size_t>(rank)];
      const auto &lw = cw[static_cast<size_t>(rank)].layers[0];
      const int di = lw.dense_inter_local;
      if (!ihc_pre_done) {
        k_ihc_pre_rmsnorm(q, rows, H, s.streams, lw.hc_mlp_fn, lw.hc_mlp_base, lw.hc_mlp_scale,
                          cfg.hc_magnitude, cfg.hc_eps, cfg.rms_eps, lw.post_attn_ln, s.hc_post, s.h_norm, s.ihc_part);
      }
      const int dstep = std::max(1, dense_mr);
      for (int r0 = 0; r0 < rows; r0 += dstep) {
        const int tr = std::min(dstep, rows - r0);
        const bf16 *h_norm_tile = s.h_norm + static_cast<size_t>(r0) * static_cast<size_t>(H);
        bf16 *mlp_out_tile = s.mlp_out + static_cast<size_t>(r0) * static_cast<size_t>(H);
        lin(q, s, tr, di, H, h_norm_tile, lw.dense_gate, nullptr, s.mlp_gate);
        lin(q, s, tr, di, H, h_norm_tile, lw.dense_up, nullptr, s.mlp_up);
        k_silu_mul_bf16(q, tr * di, s.mlp_gate, s.mlp_up, s.mlp_gate);
        lin(q, s, tr, H, di, s.mlp_gate, lw.dense_down, nullptr, mlp_out_tile);
      }
    }
    return allreduce_rmsnorm_ihc(rows, H, &CardScratch::mlp_out, 0, /*norm_kind=*/1, 1, next_spec);
  }

  sycl::event enqueue_moe_pre(int lid, int rows, bool route_all_ranks, bool copy_route_d2h = false, bool ihc_pre_done = false) {
    const int H = cfg.hidden;
    sycl::event ev_route_d2h;
    for (int rank = 0; rank < tp; ++rank) {
      auto &q = *qs[static_cast<size_t>(rank)];
      auto &s = cs[static_cast<size_t>(rank)];
      const auto &lw = cw[static_cast<size_t>(rank)].layers[static_cast<size_t>(lid)];
      const int si = lw.shared_inter_local;
      const int post_stride = cfg.moe_hidden + si;
      if (!ihc_pre_done) {
        k_ihc_pre_rmsnorm(q, rows, H, s.streams, lw.hc_mlp_fn, lw.hc_mlp_base, lw.hc_mlp_scale,
                          cfg.hc_magnitude, cfg.hc_eps, cfg.rms_eps, lw.post_attn_ln, s.hc_post, s.h_norm, s.ihc_part);
      }
      const bool do_route = (route_all_ranks || rank == 0);
      const bool route_fused_q8 = (lw.route_moe_in_proj.vnni && lw.route_moe_in_proj.i8_w != nullptr);
      const bool route_fused_mix = (lw.route_moe_in_proj.fmt == DenseFmt::row_banded && lw.route_moe_in_proj.n_bands >= 2);
      const bool can_fuse_rmi = do_route && use_route_moe_v2 && rows <= 16 && (route_fused_q8 || route_fused_mix) &&
                                (cfg.n_routed_experts % 16) == 0 && (cfg.moe_hidden % 16) == 0 &&
                                (si % 16) == 0 && (H % 32) == 0;
      bool lat_written_direct = false;
      if (can_fuse_rmi) {
        bf16 *direct_lat = (any_cold || !use_gpu_route) ? s.lat_in : nullptr;
        if (route_fused_mix) {
          k_hy41_route_moe_in_mixed(q, rows, cfg.n_routed_experts, cfg.moe_hidden, si, H,
                                    s.h_norm, lw.route_moe_in_proj,
                                    s.router_lg, direct_lat, s.moe_in_out);
        } else {
          k_hy41_route_moe_in_q8(q, rows, cfg.n_routed_experts, cfg.moe_hidden, si, H,
                                 s.h_norm, lw.route_moe_in_proj, lw.router_w, lw.moe_in_proj,
                                 s.router_lg, direct_lat, s.moe_in_out);
        }
        lat_written_direct = (direct_lat != nullptr);
        k_moe_route_sigmoid(q, rows, cfg.n_routed_experts, cfg.topk, s.router_lg, lw.router_bias,
                            cfg.norm_topk_prob, cfg.routed_scaling_factor, s.topk_idx, s.topk_w);
        if (copy_route_d2h && rank == 0) {
          q.memcpy(s.idx_host, s.topk_idx, static_cast<size_t>(rows * cfg.topk) * 4);
          ev_route_d2h = q.memcpy(s.w_host, s.topk_w, static_cast<size_t>(rows * cfg.topk) * 4);
        }
      } else {
        if (do_route) {
          lin(q, s, rows, cfg.n_routed_experts, H, s.h_norm, lw.router_w, nullptr, nullptr, s.router_lg);
          k_moe_route_sigmoid(q, rows, cfg.n_routed_experts, cfg.topk, s.router_lg, lw.router_bias,
                              cfg.norm_topk_prob, cfg.routed_scaling_factor, s.topk_idx, s.topk_w);
          if (copy_route_d2h && rank == 0) {
            q.memcpy(s.idx_host, s.topk_idx, static_cast<size_t>(rows * cfg.topk) * 4);
            ev_route_d2h = q.memcpy(s.w_host, s.topk_w, static_cast<size_t>(rows * cfg.topk) * 4);
          }
        }
        lin(q, s, rows, cfg.moe_hidden + 2 * si, H, s.h_norm, lw.moe_in_proj, nullptr, s.moe_in_out);
      }
      if (rows == 1) {
        if ((any_cold || !use_gpu_route) && !lat_written_direct) {
          q.memcpy(s.lat_in, s.moe_in_out, static_cast<size_t>(cfg.moe_hidden) * 2);
        }
        k_silu_mul_bf16(q, si, s.moe_in_out + cfg.moe_hidden, s.moe_in_out + cfg.moe_hidden + si,
                        s.moe_post_in + cfg.moe_hidden);
      } else {
        k_split_moe_in_silu_bf16(q, rows, cfg.moe_hidden, si, s.moe_in_out,
                                 lat_written_direct ? nullptr : s.lat_in, s.moe_post_in,
                                 post_stride, cfg.moe_hidden);
      }
    }
    return ev_route_d2h;
  }

  // Single-GEMV fused [routed_up_proj | shared_down] + fused WIRE_I8 AR+RMSNorm+iHC (+ optional NEXT iHC pre!)
  bool enqueue_moe_post(int lid, int rows, bool lat_already_in_post = false, const NextIhcSpec *next_spec = nullptr) {
    const int H = cfg.hidden;
    for (int rank = 0; rank < tp; ++rank) {
      auto &q = *qs[static_cast<size_t>(rank)];
      auto &s = cs[static_cast<size_t>(rank)];
      const auto &lw = cw[static_cast<size_t>(rank)].layers[static_cast<size_t>(lid)];
      const int si = lw.shared_inter_local;
      const int post_stride = cfg.moe_hidden + si;
      if (!lat_already_in_post) {
        k_f32_to_bf16_strided(q, rows, cfg.moe_hidden, s.lat_out_f32, s.moe_post_in, post_stride);
      }
      lin(q, s, rows, H, post_stride, s.moe_post_in, lw.moe_out_proj, nullptr, s.mlp_out);
    }
    return allreduce_rmsnorm_ihc(rows, H, &CardScratch::mlp_out, lid, /*norm_kind=*/2, 1, next_spec);
  }

  void enqueue_final_head_slice(int row_start, int log_rows, bool run_argmax = true, bool run_h_norm_f32 = true) {
    const int H = cfg.hidden;
    const int n_head_ranks = cw[0].lm_head_sharded ? tp : 1;
    for (int r = 0; r < n_head_ranks; ++r) {
      auto &qr = *qs[static_cast<size_t>(r)];
      auto &sr = cs[static_cast<size_t>(r)];
      const auto &wr = cw[static_cast<size_t>(r)];
      const bf16 *streams_tail = sr.streams + static_cast<size_t>(row_start) * 4u * static_cast<size_t>(H);
      k_ihc_head_collapse_rmsnorm(qr, log_rows, H, streams_tail, wr.hc_head_fn, wr.hc_head_base, wr.hc_head_scale,
                                  cfg.hc_eps, cfg.rms_eps, wr.final_norm, sr.h_norm);
      if (run_h_norm_f32 && r == 0 && dfly21 && dfly21->stats().cpu_mode) {
        k_bf16_to_f32(qr, log_rows * H, sr.h_norm, sr.h_norm_f32_dev);
      }
      lin(qr, sr, log_rows, wr.lm_head_vpc, H, sr.h_norm, wr.lm_head_w, nullptr, nullptr, sr.logits_f32);
      if (run_argmax) {
        k_argmax_f32(qr, log_rows, wr.lm_head_vpc, sr.logits_f32, sr.picks_dev, sr.picks_val_dev, wr.lm_head_v0);
      }
    }
  }

  void enqueue_final_head(int rows, bool compute_logits_all) {
    const int row_start = compute_logits_all ? 0 : (rows - 1);
    const int log_rows = compute_logits_all ? rows : 1;
    enqueue_final_head_slice(row_start, log_rows, /*run_argmax=*/true, /*run_h_norm_f32=*/true);
  }

  // Split cleanly into pre+route+bin (prof.moe_route_ms) and batched MoE compute (prof.moe_exec_ms)
  void enqueue_moe_fused_route(int lid, int rows, int max_jobs, bool ihc_pre_done = false) {
    const int H = cfg.hidden;
    for (int rank = 0; rank < tp; ++rank) {
      auto &q = *qs[static_cast<size_t>(rank)];
      auto &s = cs[static_cast<size_t>(rank)];
      const auto &lw = cw[static_cast<size_t>(rank)].layers[static_cast<size_t>(lid)];
      const int si = lw.shared_inter_local;
      const bool layer_has_iq = hy41_fmt_is_iq(lw.gu_fmt) || hy41_fmt_is_iq(lw.dn_fmt);
      const bool need_int4 = (lw.gu_fmt == Hy41MatrixFmt::int4) || (lw.dn_fmt == Hy41MatrixFmt::int4);

      if (!ihc_pre_done) {
        k_ihc_pre_rmsnorm(q, rows, H, s.streams, lw.hc_mlp_fn, lw.hc_mlp_base, lw.hc_mlp_scale,
                          cfg.hc_magnitude, cfg.hc_eps, cfg.rms_eps, lw.post_attn_ln, s.hc_post, s.h_norm, s.ihc_part);
      }
      const bool route_fused_q8 = (lw.route_moe_in_proj.vnni && lw.route_moe_in_proj.i8_w != nullptr);
      const bool route_fused_mix = (lw.route_moe_in_proj.fmt == DenseFmt::row_banded && lw.route_moe_in_proj.n_bands >= 2);
      if (use_route_moe_v2 && rows <= 16 && (route_fused_q8 || route_fused_mix) &&
          (cfg.n_routed_experts % 16) == 0 && (cfg.moe_hidden % 16) == 0 && (si % 16) == 0 && (H % 32) == 0) {
        if (route_fused_mix) {
          k_hy41_route_moe_in_mixed(q, rows, cfg.n_routed_experts, cfg.moe_hidden, si, H,
                                    s.h_norm, lw.route_moe_in_proj,
                                    s.router_lg, (rows > 1) ? s.lat_in : nullptr, s.moe_in_out);
        } else {
          k_hy41_route_moe_in_q8(q, rows, cfg.n_routed_experts, cfg.moe_hidden, si, H,
                                 s.h_norm, lw.route_moe_in_proj, lw.router_w, lw.moe_in_proj,
                                 s.router_lg, (rows > 1) ? s.lat_in : nullptr, s.moe_in_out);
        }
        k_hy41_route_bin_silu_fused(
            q, rows, cfg.topk, lw.e_begin, lw.hot_experts, max_jobs,
            s.router_lg, lw.router_bias, cfg.norm_topk_prob, cfg.routed_scaling_factor,
            s.moe_in_out, cfg.moe_hidden, si,
            /*lat_in_out=*/nullptr, s.moe_post_in,
            s.topk_idx, s.topk_w, layer_has_iq, need_int4,
            lw.gu_iq_soa16_dev, lw.gu_iq_expert_u16, lw.dn_iq_soa16_dev, lw.dn_iq_expert_u16,
            lw.gu_packed_dev, lw.gu_scale_dev, lw.dn_packed_dev, lw.dn_scale_dev,
            cfg.moe_intermediate, s.jobs_dev, s.iq_jobs_dev, s.n_jobs_dev);
      } else {
        lin(q, s, rows, cfg.n_routed_experts, H, s.h_norm, lw.router_w, nullptr, nullptr, s.router_lg);
        lin(q, s, rows, cfg.moe_hidden + 2 * si, H, s.h_norm, lw.moe_in_proj, nullptr, s.moe_in_out);
        k_hy41_route_bin_silu_fused(
            q, rows, cfg.topk, lw.e_begin, lw.hot_experts, max_jobs,
            s.router_lg, lw.router_bias, cfg.norm_topk_prob, cfg.routed_scaling_factor,
            s.moe_in_out, cfg.moe_hidden, si,
            (rows > 1) ? s.lat_in : nullptr, s.moe_post_in,
            s.topk_idx, s.topk_w, layer_has_iq, need_int4,
            lw.gu_iq_soa16_dev, lw.gu_iq_expert_u16, lw.dn_iq_soa16_dev, lw.dn_iq_expert_u16,
            lw.gu_packed_dev, lw.gu_scale_dev, lw.dn_packed_dev, lw.dn_scale_dev,
            cfg.moe_intermediate, s.jobs_dev, s.iq_jobs_dev, s.n_jobs_dev);
      }
    }
  }

  void enqueue_moe_gpu_fast(int lid, int rows, int max_jobs) {
    for (int rank = 0; rank < tp; ++rank) {
      auto &q = *qs[static_cast<size_t>(rank)];
      auto &s = cs[static_cast<size_t>(rank)];
      const auto &wcard = cw[static_cast<size_t>(rank)];
      const auto &lw = wcard.layers[static_cast<size_t>(lid)];
      const int si = lw.shared_inter_local;
      const int post_stride = cfg.moe_hidden + si;
      const bf16 *lat_ptr = (rows == 1) ? s.moe_in_out : s.lat_in;
      if (cfg.hadamard_block > 0) {
        if (!q.is_in_order()) throw std::invalid_argument("hy41: hadamard_block requires an in-order SYCL queue");
        kernels::hadamard_transform_bf16(q, lat_ptr, s.lat_in_rot, rows, cfg.moe_hidden, cfg.hadamard_block);
        lat_ptr = s.lat_in_rot;
      }
      const bool layer_has_iq = hy41_fmt_is_iq(lw.gu_fmt) || hy41_fmt_is_iq(lw.dn_fmt);
      const bool need_int4 = (lw.gu_fmt == Hy41MatrixFmt::int4) || (lw.dn_fmt == Hy41MatrixFmt::int4);
      if (!layer_has_iq) {
        if (lw.int4_is_soa16) {
          k_hy41_moe_int4_soa16_xmx_batched_esimd_bf16(q, rows, max_jobs, s.n_jobs_dev, cfg.moe_hidden, cfg.moe_intermediate,
                                                       lat_ptr, s.jobs_dev, cfg.swiglu_limit,
                                                       s.moe_act_batch, s.moe_part_batch, s.moe_post_in,
                                                       /*max_nt_hint=*/std::min(rows, 8), /*out_row_stride=*/post_stride,
                                                       cfg.hadamard_block);
        } else {
          k_hy41_moe_int4_batched_esimd_bf16(q, rows, max_jobs, s.n_jobs_dev, cfg.moe_hidden, cfg.moe_intermediate,
                                             lat_ptr, s.jobs_dev, cfg.swiglu_limit,
                                             s.moe_act_batch, s.moe_part_batch, s.moe_post_in,
                                             /*out_row_stride=*/post_stride, cfg.hadamard_block);
        }
      } else {
        k_hy41_moe_mixed_batched_esimd_bf16(q, rows, max_jobs, s.n_jobs_dev, cfg.moe_hidden, cfg.moe_intermediate,
                                            lw.gu_fmt, lw.dn_fmt, &wcard.iq_tables, lat_ptr,
                                            need_int4 ? s.jobs_dev : nullptr, s.iq_jobs_dev,
                                            cfg.swiglu_limit, s.moe_act_batch, s.moe_part_batch, s.moe_post_in,
                                            /*max_nt_hint=*/std::min(rows, 8), lw.int4_is_soa16, /*out_row_stride=*/post_stride,
                                            cfg.hadamard_block);
      }
    }
  }

  void enqueue_full_layer_range(int l_begin, int l_end, int rows, int max_jobs,
                                bool skip_idx_select = false, bool is_tree = false, bool reuse_idx = false) {
    bool next_attn_pre_done = false;
    for (int lid = l_begin; lid < l_end; ++lid) {
      const bool can_fuse_next_attn = (lid + 1 < l_end) && (cfg.engram_slot(lid + 1) < 0);
      const NextIhcSpec mlp_next{lid, /*is_mlp=*/true};
      const NextIhcSpec attn_next{lid + 1, /*is_mlp=*/false};
      if (!cfg.is_moe_layer(lid)) {
        enqueue_attn_compute(lid, rows, skip_idx_select, is_tree, next_attn_pre_done, reuse_idx);
        const bool mlp_pre_done = enqueue_attn_ar_res(lid, rows, &mlp_next);
        next_attn_pre_done = enqueue_l0_dense(rows, mlp_pre_done, can_fuse_next_attn ? &attn_next : nullptr);
      } else {
        const int eslot = cfg.engram_slot(lid);
        if (eslot >= 0) {
          next_attn_pre_done = enqueue_engram_gpu(lid, eslot, rows);
        }
        enqueue_attn_compute(lid, rows, skip_idx_select, is_tree, next_attn_pre_done, reuse_idx);
        const bool mlp_pre_done = enqueue_attn_ar_res(lid, rows, &mlp_next);
        enqueue_moe_fused_route(lid, rows, max_jobs, mlp_pre_done);
        enqueue_moe_gpu_fast(lid, rows, max_jobs);
        next_attn_pre_done = enqueue_moe_post(lid, rows, /*lat_already_in_post=*/true,
                                              can_fuse_next_attn ? &attn_next : nullptr);
      }
    }
  }

  FullStepGraphs *ensure_full_stage_graphs(int rows, bool compute_logits_all,
                                           bool skip_idx_select = false, bool is_tree = false, bool reuse_idx = false) {
    const int gkey = rows + (is_tree ? 1000 : 0) + (skip_idx_select ? 2000 : 0) + (reuse_idx ? 4000 : 0);
    auto &entry = full_graphs[gkey];
    auto &s2 = compute_logits_all ? entry.stage2_all : entry.stage2_last;
    if (!entry.stage0.empty() && !entry.stage1.empty() && !s2.empty()) return &entry;

    namespace sx = sycl::ext::oneapi::experimental;
    const int max_jobs = (rows == 1) ? cfg.topk : std::min(kMaxBatchedJobs, rows * cfg.topk);
    const int split1 = std::min(1, cfg.layers);
    const int split2 = std::min(11, cfg.layers);

    auto rec_stage = [&](auto &&fn) -> std::vector<ExecGraph> {
      std::vector<sx::command_graph<sx::graph_state::modifiable>> gs;
      gs.reserve(static_cast<size_t>(tp));
      for (int r = 0; r < tp; ++r) {
        gs.emplace_back(qs[static_cast<size_t>(r)]->get_context(), qs[static_cast<size_t>(r)]->get_device());
      }
      try {
        for (int r = 0; r < tp; ++r) gs[static_cast<size_t>(r)].begin_recording(*qs[static_cast<size_t>(r)]);
        fn();
        for (int r = 0; r < tp; ++r) gs[static_cast<size_t>(r)].end_recording();
        std::vector<ExecGraph> out;
        out.reserve(static_cast<size_t>(tp));
        for (int r = 0; r < tp; ++r) out.push_back(gs[static_cast<size_t>(r)].finalize());
        return out;
      } catch (...) {
        for (auto &g : gs) { try { g.end_recording(); } catch (...) {} }
        throw;
      }
    };

    try {
      if (entry.stage0.empty()) {
        entry.stage0 = rec_stage([&]() { enqueue_full_layer_range(0, split1, rows, max_jobs, skip_idx_select, is_tree, reuse_idx); });
      }
      if (entry.stage1.empty()) {
        entry.stage1 = rec_stage([&]() { enqueue_full_layer_range(split1, split2, rows, max_jobs, skip_idx_select, is_tree, reuse_idx); });
      }
      if (s2.empty()) {
        s2 = rec_stage([&]() {
          enqueue_full_layer_range(split2, cfg.layers, rows, max_jobs, skip_idx_select, is_tree, reuse_idx);
          enqueue_final_head(rows, compute_logits_all);
        });
      }
      if (!graphs_logged) {
        graphs_logged = true;
        std::fprintf(stderr,
                     "hy41: recorded persistent L0 3-stage 42-layer SYCL graphs (TP=%d, rows=%d, wire=%s, async_engram=1)\n",
                     tp, rows, use_wire_i8 ? "WIRE_I8" : "BF16");
      }
      return &entry;
    } catch (const std::exception &ex) {
      entry.stage0.clear();
      entry.stage1.clear();
      entry.stage2_last.clear();
      entry.stage2_all.clear();
      use_graphs = false;
      std::fprintf(stderr, "hy41: warn: SYCL 3-stage graph recording failed (%s); falling back to direct execution\n",
                   ex.what());
      return nullptr;
    }
  }

  // Ensure per-layer persistent graphs exist for hybrid tiers (1x/2x B70 with CPU cold experts, incl. ZE-8 tree!)
  HybridRowGraphs *ensure_hybrid_graphs(int rows, bool skip_idx_select = false, bool is_tree = false, bool reuse_idx = false) {
    const int gkey = rows + (is_tree ? 1000 : 0) + (skip_idx_select ? 2000 : 0) + (reuse_idx ? 4000 : 0);
    auto it = hybrid_graphs.find(gkey);
    if (it != hybrid_graphs.end()) return &it->second;
    namespace sx = sycl::ext::oneapi::experimental;
    HybridRowGraphs hg;
    hg.pre.resize(static_cast<size_t>(cfg.layers));
    hg.post.resize(static_cast<size_t>(cfg.layers));

    auto rec_all = [&](auto &&fn) -> std::vector<ExecGraph> {
      std::vector<sx::command_graph<sx::graph_state::modifiable>> gs;
      gs.reserve(static_cast<size_t>(tp));
      for (int r = 0; r < tp; ++r) gs.emplace_back(qs[static_cast<size_t>(r)]->get_context(), qs[static_cast<size_t>(r)]->get_device());
      try {
        for (int r = 0; r < tp; ++r) gs[static_cast<size_t>(r)].begin_recording(*qs[static_cast<size_t>(r)]);
        fn();
        for (int r = 0; r < tp; ++r) gs[static_cast<size_t>(r)].end_recording();
        std::vector<ExecGraph> out;
        out.reserve(static_cast<size_t>(tp));
        for (int r = 0; r < tp; ++r) out.push_back(gs[static_cast<size_t>(r)].finalize());
        return out;
      } catch (...) {
        for (auto &g : gs) { try { g.end_recording(); } catch (...) {} }
        throw;
      }
    };
    auto rec_r0 = [&](auto &&fn) -> std::vector<ExecGraph> {
      sx::command_graph<sx::graph_state::modifiable> g(qs[0]->get_context(), qs[0]->get_device());
      try {
        g.begin_recording(*qs[0]);
        fn();
        g.end_recording();
        std::vector<ExecGraph> out;
        out.push_back(g.finalize());
        return out;
      } catch (...) {
        try { g.end_recording(); } catch (...) {}
        throw;
      }
    };

    static const bool use_fused_hg = env_flag_on("XEN_HY41_HYBRID_FUSED_GRAPH", true);
    const bool copy_lat_d2h = (cpu_moe != nullptr && cs[0].cpu_lat_in_host != nullptr);
    auto rec_d2h_r0 = [&]() {
      auto &q0 = *qs[0];
      auto &s0 = cs[0];
      q0.memcpy(s0.idx_host, s0.topk_idx, static_cast<size_t>(rows * cfg.topk) * 4u);
      q0.memcpy(s0.w_host, s0.topk_w, static_cast<size_t>(rows * cfg.topk) * 4u);
      if (copy_lat_d2h) {
        q0.memcpy(s0.cpu_lat_in_host, s0.lat_in, static_cast<size_t>(rows) * static_cast<size_t>(cfg.moe_hidden) * 2u);
      }
    };
    try {
      hg.l0 = rec_all([&]() {
        enqueue_attn_compute(0, rows, skip_idx_select, is_tree, false, reuse_idx);
        const NextIhcSpec mlp_next{0, /*is_mlp=*/true};
        const bool mlp_done = enqueue_attn_ar_res(0, rows, &mlp_next);
        enqueue_l0_dense(rows, mlp_done, nullptr);
      });
      if (use_fused_hg && cfg.layers >= 12) {
        hg.fused = true;
        hg.fuse_last = (tp == 1 || cw[0].lm_head_sharded);
        hg.step.resize(static_cast<size_t>(cfg.layers));
        // L1 pre + in-graph D2H (runs right after flush_l1_and_prefetch_rest)
        hg.pre1 = rec_all([&]() {
          const int eslot = cfg.engram_slot(1);
          bool eng_ihc_done = false;
          if (eslot >= 0) eng_ihc_done = enqueue_engram_gpu(1, eslot, rows);
          enqueue_attn_compute(1, rows, skip_idx_select, is_tree, eng_ihc_done, reuse_idx);
          const NextIhcSpec mlp_next{1, /*is_mlp=*/true};
          const bool mlp_done = enqueue_attn_ar_res(1, rows, &mlp_next);
          enqueue_moe_pre(1, rows, /*route_all_ranks=*/false, /*copy_route_d2h=*/false, mlp_done);
          rec_d2h_r0();
        });
        // L1..L40 fused step[lid]: moe_post(lid) + NextIhcSpec + pre(lid+1) + in-graph D2H (split at L10->L11 for flush_rest)
        for (int lid = 1; lid + 1 < cfg.layers; ++lid) {
          if (lid == 10) {
            hg.post10 = rec_all([&]() { enqueue_moe_post(10, rows); });
            hg.pre11 = rec_all([&]() {
              const int eslot = cfg.engram_slot(11);
              bool eng_ihc_done = false;
              if (eslot >= 0) eng_ihc_done = enqueue_engram_gpu(11, eslot, rows);
              enqueue_attn_compute(11, rows, skip_idx_select, is_tree, eng_ihc_done, reuse_idx);
              const NextIhcSpec mlp_next{11, /*is_mlp=*/true};
              const bool mlp_done = enqueue_attn_ar_res(11, rows, &mlp_next);
              enqueue_moe_pre(11, rows, /*route_all_ranks=*/false, /*copy_route_d2h=*/false, mlp_done);
              rec_d2h_r0();
            });
          } else {
            const int next_l = lid + 1;
            const int next_eslot = cfg.engram_slot(next_l);
            const bool can_fuse_next_attn = (next_eslot < 0);
            const NextIhcSpec attn_next{next_l, /*is_mlp=*/false};
            hg.step[static_cast<size_t>(lid)] = rec_all([&]() {
              bool next_pre_done = enqueue_moe_post(lid, rows, /*lat_already_in_post=*/false,
                                                    can_fuse_next_attn ? &attn_next : nullptr);
              if (next_eslot >= 0) next_pre_done = enqueue_engram_gpu(next_l, next_eslot, rows);
              enqueue_attn_compute(next_l, rows, skip_idx_select, is_tree, next_pre_done, reuse_idx);
              const NextIhcSpec mlp_next{next_l, /*is_mlp=*/true};
              const bool mlp_done = enqueue_attn_ar_res(next_l, rows, &mlp_next);
              enqueue_moe_pre(next_l, rows, /*route_all_ranks=*/false, /*copy_route_d2h=*/false, mlp_done);
              rec_d2h_r0();
            });
          }
        }
        const int last_l = cfg.layers - 1;
        if (hg.fuse_last) {
          hg.last_last = rec_all([&]() {
            enqueue_moe_post(last_l, rows);
            enqueue_final_head(rows, false);
          });
          hg.last_all = rec_all([&]() {
            enqueue_moe_post(last_l, rows);
            enqueue_final_head(rows, true);
          });
        } else {
          hg.post[static_cast<size_t>(last_l)] = rec_all([&]() { enqueue_moe_post(last_l, rows); });
          hg.head_last = rec_r0([&]() { enqueue_final_head(rows, false); });
          hg.head_all = rec_r0([&]() { enqueue_final_head(rows, true); });
        }
      } else {
        for (int lid = 1; lid < cfg.layers; ++lid) {
          const int eslot = cfg.engram_slot(lid);
          hg.pre[static_cast<size_t>(lid)] = rec_all([&]() {
            bool eng_ihc_done = false;
            if (eslot >= 0) eng_ihc_done = enqueue_engram_gpu(lid, eslot, rows);
            enqueue_attn_compute(lid, rows, skip_idx_select, is_tree, eng_ihc_done, reuse_idx);
            const NextIhcSpec mlp_next{lid, /*is_mlp=*/true};
            const bool mlp_done = enqueue_attn_ar_res(lid, rows, &mlp_next);
            enqueue_moe_pre(lid, rows, /*route_all_ranks=*/false, /*copy_route_d2h=*/false, mlp_done);
          });
          hg.post[static_cast<size_t>(lid)] = rec_all([&]() {
            enqueue_moe_post(lid, rows);
          });
        }
        hg.head_last = cw[0].lm_head_sharded ? rec_all([&]() { enqueue_final_head(rows, false); })
                                             : rec_r0([&]() { enqueue_final_head(rows, false); });
        hg.head_all = cw[0].lm_head_sharded ? rec_all([&]() { enqueue_final_head(rows, true); })
                                            : rec_r0([&]() { enqueue_final_head(rows, true); });
      }
      if (!graphs_logged) {
        graphs_logged = true;
        std::fprintf(stderr, "hy41: recorded persistent L0 %s hybrid SYCL graphs (TP=%d, rows=%d, tree=%d, wire=%s)\n",
                     hg.fused ? "fused-step" : "per-layer", tp, rows, is_tree ? 1 : 0, use_wire_i8 ? "WIRE_I8" : "BF16");
      }
      auto [ins_it, _] = hybrid_graphs.emplace(gkey, std::move(hg));
      return &ins_it->second;
    } catch (const std::exception &ex) {
      use_graphs = false;
      std::fprintf(stderr, "hy41: warn: hybrid SYCL graph recording failed (%s); falling back to direct execution\n", ex.what());
      return nullptr;
    }
  }

  // Core forward pass over `rows` tokens (prefill chunk, batched decode, or DFly2.1 verify!)
  void forward_batch(int rows, const int32_t *slots_h, const int32_t *tokens_h, bool compute_logits_all, const int *tree_parents = nullptr, bool is_prefill = false) {
    const int mr_limit = std::max({opt.batch, opt.slots, kMaxP2pRows});
    if (rows <= 0) return;
    if (rows > mr_limit) {
      throw std::invalid_argument("hy41::forward_batch: rows (" + std::to_string(rows) +
                                  ") exceeds allocated scratch capacity (" + std::to_string(mr_limit) + ")");
    }
    if (compute_logits_all && rows > logits_rows) {
      throw std::invalid_argument("hy41::forward_batch: compute_logits_all rows (" + std::to_string(rows) +
                                  ") exceeds logits_rows (" + std::to_string(logits_rows) + ")");
    }
    const bool do_prof = prof.enabled && (rows <= kMaxP2pRows);
    const bool do_pfp = pf_prof.enabled && (rows > 16);
    if (do_pfp) pf_prof.reset();
    const double pfp_t0 = do_pfp ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0.0;
    auto now_ms = []() {
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto sync_if_prof = [&]() {
      if (do_prof) {
        for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();
      }
    };

    const int H = cfg.hidden;
    std::vector<int32_t> pos_h(static_cast<size_t>(rows));
    std::vector<int32_t> tok_tm1(static_cast<size_t>(rows));
    std::vector<int32_t> tok_tm2(static_cast<size_t>(rows));
    std::vector<uint8_t> ple_mask_h(static_cast<size_t>(rows));

    const bool is_tree = (tree_parents != nullptr && rows <= 16);
    std::array<int32_t, 16> rope_pos_h{};
    std::array<uint16_t, 16> tree_mask_h{};
    std::array<int32_t, 16> idx_hist_h{};
    if (is_tree) {
      const int sl = slots_h[0];
      if (sl < 0 || sl >= opt.slots) throw std::out_of_range("hy41: slot index OOB");
      const int base_pos = slot_pos[static_cast<size_t>(sl)];
      if (base_pos + rows > opt.max_ctx) {
        throw std::runtime_error("hy41: sequence exceeded --context capacity (" + std::to_string(opt.max_ctx) + ")");
      }
      const int32_t bp1 = slot_prev1[static_cast<size_t>(sl)];
      const int32_t bp2 = slot_prev2[static_cast<size_t>(sl)];
      auto norm_t = [&](int32_t t) -> int32_t { return (t >= cfg.vocab) ? cfg.engram_pad_id : t; };
      std::array<int, 16> depth_h{};
      for (int r = 0; r < rows; ++r) {
        const int par = tree_parents[r];
        if (r == 0) {
          depth_h[0] = 0;
          tree_mask_h[0] = 1u;
          tok_tm1[0] = bp1;
          tok_tm2[0] = bp2;
        } else {
          const int p = (par >= 0 && par < r) ? par : (r - 1);
          depth_h[static_cast<size_t>(r)] = depth_h[static_cast<size_t>(p)] + 1;
          tree_mask_h[static_cast<size_t>(r)] = static_cast<uint16_t>(tree_mask_h[static_cast<size_t>(p)] | (1u << r));
          tok_tm1[static_cast<size_t>(r)] = norm_t(tokens_h[p]);
          if (p == 0) {
            tok_tm2[static_cast<size_t>(r)] = bp1;
          } else {
            const int gp = tree_parents[p];
            tok_tm2[static_cast<size_t>(r)] = (gp >= 0 && gp < p) ? norm_t(tokens_h[gp]) : bp1;
          }
        }
        pos_h[static_cast<size_t>(r)] = base_pos + r;
        rope_pos_h[static_cast<size_t>(r)] = base_pos + depth_h[static_cast<size_t>(r)];
        idx_hist_h[static_cast<size_t>(r)] = (base_pos > 0) ? (base_pos - 1) : 0;
        const bool is_vis = (tokens_h[r] >= cfg.vocab);
        ple_mask_h[static_cast<size_t>(r)] = (!is_vis && tokens_h[r] != cfg.engram_pad_id) ? 1u : 0u;
      }
      slot_pos[static_cast<size_t>(sl)] = base_pos + rows;
    } else {
      for (int r = 0; r < rows; ++r) {
        const int sl = slots_h[r];
        if (sl < 0 || sl >= opt.slots) {
          throw std::out_of_range("hy41: slot index OOB");
        }
        if (slot_pos[static_cast<size_t>(sl)] >= opt.max_ctx) {
          throw std::runtime_error("hy41: sequence exceeded --context capacity (" + std::to_string(opt.max_ctx) + ")");
        }
        pos_h[static_cast<size_t>(r)] = slot_pos[static_cast<size_t>(sl)];
        tok_tm1[static_cast<size_t>(r)] = slot_prev1[static_cast<size_t>(sl)];
        tok_tm2[static_cast<size_t>(r)] = slot_prev2[static_cast<size_t>(sl)];
        const bool is_vis = (tokens_h[r] >= cfg.vocab);
        ple_mask_h[static_cast<size_t>(r)] = (!is_vis && tokens_h[r] != cfg.engram_pad_id) ? 1u : 0u;
        slot_prev2[static_cast<size_t>(sl)] = slot_prev1[static_cast<size_t>(sl)];
        slot_prev1[static_cast<size_t>(sl)] = is_vis ? cfg.engram_pad_id : tokens_h[r];
        slot_pos[static_cast<size_t>(sl)] += 1;
      }
    }

    // Double-buffered pinned H2D staging (eliminates pageable bounce & 4x pre-graph wait()!)
    const int sb = static_cast<int>(step_h2d_seq++ & 1u);
    for (int rank = 0; rank < tp; ++rank) {
      if (h2d_ev_valid[sb][rank]) {
        h2d_ev[sb][rank].wait();
        h2d_ev_valid[sb][rank] = false;
      }
    }
    uint16_t *streams_p = cs[0].streams_host[sb];
    int32_t *slots_p = cs[0].slots_host[sb];
    int32_t *pos_p = cs[0].pos_host[sb];
    uint8_t *mask_p = cs[0].mask_host[sb];
    std::memcpy(slots_p, slots_h, static_cast<size_t>(rows) * 4);
    std::memcpy(pos_p, pos_h.data(), static_cast<size_t>(rows) * 4);
    std::memcpy(mask_p, ple_mask_h.data(), static_cast<size_t>(rows));

    std::vector<uint16_t> vis_tmp(static_cast<size_t>(H));
    for (int r = 0; r < rows; ++r) {
      const uint16_t *emb_row = nullptr;
      if (tokens_h[r] >= cfg.vocab && vision_hook && vision_hook->lookup_embedding(tokens_h[r], vis_tmp.data())) {
        emb_row = vis_tmp.data();
      } else {
        const int tid = std::clamp(tokens_h[r], 0, cfg.vocab - 1);
        emb_row = cw[0].embed_host_bf16.data() + static_cast<size_t>(tid) * static_cast<size_t>(H);
      }
      for (int s = 0; s < 4; ++s) {
        std::memcpy(streams_p + (static_cast<size_t>(r) * 4u + static_cast<size_t>(s)) * static_cast<size_t>(H),
                    emb_row, static_cast<size_t>(H) * 2);
      }
    }

    std::unordered_map<std::string, std::vector<float>> taps;
    auto capture_tap = [&](const std::string &name) {
      if (dump_taps_path.empty()) return;
      qs[0]->wait();
      uint16_t buf[16];
      const size_t off = static_cast<size_t>(rows - 1) * 4u * static_cast<size_t>(H);
      qs[0]->memcpy(buf, cs[0].streams + off, 16 * 2).wait();
      std::vector<float> v(16);
      for (int i = 0; i < 16; ++i) v[static_cast<size_t>(i)] = bf16_to_f32(buf[i]);
      taps[name] = std::move(v);
    };

    std::vector<int32_t> eng_tok_t(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      eng_tok_t[static_cast<size_t>(r)] = (tokens_h[r] >= cfg.vocab) ? cfg.engram_pad_id : tokens_h[r];
    }

    // Async Background Engram Prefetch Pipeline:
    //   1) Immediately H2D input streams/slots/pos/mask + launch L0 on GPU (t = 0.0 ms!)
    //   2) In parallel on persistent 16-thread EngramWorkerPool, prefetch L1 (slot 0) behind GPU L0
    //   3) Flush L1 H2D + start async prefetch of L11/L21/L31 (slots 1..3) behind GPU L1..L10 (~6-8 ms!)
    //   4) Flush L11/L21/L31 H2D (0.00 ms stall!) before L11..L41 + head
    struct EngramAsyncGuard {
      EngramStore &store;
      ~EngramAsyncGuard() {
        try { store.wait_async(); } catch (...) {}
      }
    } engram_guard{engram};

    const size_t streams_bytes = static_cast<size_t>(rows) * 4u * static_cast<size_t>(H) * 2u;
    const size_t eng_bytes = static_cast<size_t>(rows) * 16u * 96u * 2u;
    for (int rank = 0; rank < tp; ++rank) {
      auto &q = *qs[static_cast<size_t>(rank)];
      auto &s = cs[static_cast<size_t>(rank)];
      q.memcpy(s.streams, streams_p, streams_bytes);
      q.memcpy(s.d_slots, slots_p, static_cast<size_t>(rows) * 4);
      q.memcpy(s.d_pos, pos_p, static_cast<size_t>(rows) * 4);
      h2d_ev[sb][rank] = q.memcpy(s.eng_mask, mask_p, static_cast<size_t>(rows));
      h2d_ev_valid[sb][rank] = true;
    }
    engram.start_async_slots(0, 1, rows, eng_tok_t.data(), tok_tm1.data(), tok_tm2.data(), cs[0].eng_host_pinned[sb]);

    bool eng_l1_flushed = false;
    bool eng_rest_flushed = false;
    auto flush_l1_and_prefetch_rest = [&]() {
      if (eng_l1_flushed) return;
      const double te0 = do_prof ? now_ms() : 0.0;
      engram.wait_async();
      for (int rank = 0; rank < tp; ++rank) {
        auto &q = *qs[static_cast<size_t>(rank)];
        auto &s = cs[static_cast<size_t>(rank)];
        h2d_ev[sb][rank] = q.memcpy(s.eng_embs_all[0], cs[0].eng_host_pinned[sb][0], eng_bytes);
        h2d_ev_valid[sb][rank] = true;
      }
      eng_l1_flushed = true;
      if (do_prof) prof.engram_ms += now_ms() - te0;
      engram.start_async_slots(1, 4, rows, eng_tok_t.data(), tok_tm1.data(), tok_tm2.data(), cs[0].eng_host_pinned[sb]);
    };
    auto flush_rest = [&]() {
      if (eng_rest_flushed) return;
      if (!eng_l1_flushed) flush_l1_and_prefetch_rest();
      const double te0 = do_prof ? now_ms() : 0.0;
      engram.wait_async();
      for (int rank = 0; rank < tp; ++rank) {
        auto &q = *qs[static_cast<size_t>(rank)];
        auto &s = cs[static_cast<size_t>(rank)];
        for (int es = 1; es < 4; ++es) {
          h2d_ev[sb][rank] = q.memcpy(s.eng_embs_all[es], cs[0].eng_host_pinned[sb][es], eng_bytes);
        }
        h2d_ev_valid[sb][rank] = true;
      }
      eng_rest_flushed = true;
      if (do_prof) prof.engram_ms += now_ms() - te0;
    };

    const int log_rows = compute_logits_all ? rows : 1;
    auto &q0 = *qs[0];
    auto &s0 = cs[0];

    if (is_tree) {
      for (int rank = 0; rank < tp; ++rank) {
        auto &q = *qs[static_cast<size_t>(rank)];
        auto &s = cs[static_cast<size_t>(rank)];
        q.memcpy(s.d_rope_pos, rope_pos_h.data(), static_cast<size_t>(rows) * sizeof(int32_t));
        q.memcpy(s.d_tree_mask, tree_mask_h.data(), static_cast<size_t>(rows) * sizeof(uint16_t));
        q.memcpy(s.d_idx_hist_pos, idx_hist_h.data(), static_cast<size_t>(rows) * sizeof(int32_t));
      }
    }

    int max_pos_batch = 0;
    for (int i = 0; i < rows; ++i) {
      const int p_chk = is_tree ? rope_pos_h[static_cast<size_t>(i)] : pos_h[static_cast<size_t>(i)];
      if (p_chk > max_pos_batch) max_pos_batch = p_chk;
    }
    const bool skip_idx_sel = (max_pos_batch < 2048);
    const bool reuse_idx = !skip_idx_sel && can_reuse_verify_sparse_indices(opt.drafter_sparse_reuse, rows, is_tree, slots_h, pos_h.data());

    // Fast Path A: Pure-VRAM (TP=3/4) 3-STAGE PERSISTENT SYCL GRAPHS (0 GPU waits + overlapped Engram + ZE-16!)
    bool ran_full_graph = false;
    if (use_graphs && !do_prof && dump_taps_path.empty() && !any_cold && use_gpu_route && rows <= 16) {
      if (FullStepGraphs *fg = ensure_full_stage_graphs(rows, compute_logits_all, skip_idx_sel, is_tree, reuse_idx)) {
        for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->ext_oneapi_graph(fg->stage0[static_cast<size_t>(r)]);
        flush_l1_and_prefetch_rest();
        for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->ext_oneapi_graph(fg->stage1[static_cast<size_t>(r)]);
        flush_rest();
        auto &s2 = compute_logits_all ? fg->stage2_all : fg->stage2_last;
        for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->ext_oneapi_graph(s2[static_cast<size_t>(r)]);
        ran_full_graph = true;
      }
    }

    // Fast Path B: Hybrid (TP=1/2 with CPU cold experts) FUSED PERSISTENT SYCL GRAPHS + O(rows*8) sparse binning!
    // Note: run_moe_experts (incl. W-TinyLFU dynamic slot swaps & 1-slot repacks) runs STRICTLY OUTSIDE all recorded graphs.
    if (!ran_full_graph && use_graphs && !do_prof && dump_taps_path.empty() && rows <= 16) {
      if (HybridRowGraphs *hg = ensure_hybrid_graphs(rows, skip_idx_sel, is_tree, reuse_idx)) {
        const int n_exp = cfg.n_routed_experts;
        const int total_pairs = rows * cfg.topk;
        const bool copy_lat_d2h = (cpu_moe != nullptr && s0.cpu_lat_in_host != nullptr);
        pf_e_cnt.assign(static_cast<size_t>(n_exp), 0);
        if (static_cast<int>(pf_e_off.size()) < n_exp + 1) pf_e_off.resize(static_cast<size_t>(n_exp + 1));
        if (static_cast<int>(pf_e_cur.size()) < n_exp) pf_e_cur.resize(static_cast<size_t>(n_exp));
        if (static_cast<int>(pf_e_toks.size()) < total_pairs) {
          pf_e_toks.resize(static_cast<size_t>(total_pairs));
          pf_e_wts.resize(static_cast<size_t>(total_pairs));
        }
        if (sp_active_exps.capacity() < 128u) sp_active_exps.reserve(128u);

        auto bin_and_run_moe = [&](int lid) {
          q0.wait();
          sp_active_exps.clear();
          for (int i = 0; i < total_pairs; ++i) {
            const int e = s0.idx_host[i];
            if (e >= 0 && e < n_exp) {
              if (pf_e_cnt[static_cast<size_t>(e)] == 0) sp_active_exps.push_back(e);
              ++pf_e_cnt[static_cast<size_t>(e)];
            }
          }
          std::sort(sp_active_exps.begin(), sp_active_exps.end());
          int acc_off = 0;
          for (int e : sp_active_exps) {
            pf_e_off[static_cast<size_t>(e)] = acc_off;
            pf_e_cur[static_cast<size_t>(e)] = acc_off;
            acc_off += pf_e_cnt[static_cast<size_t>(e)];
          }
          for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < cfg.topk; ++k) {
              const int idx_p = r * cfg.topk + k;
              const int e = s0.idx_host[idx_p];
              if (e >= 0 && e < n_exp) {
                const int dst_p = pf_e_cur[static_cast<size_t>(e)]++;
                pf_e_toks[static_cast<size_t>(dst_p)] = r;
                pf_e_wts[static_cast<size_t>(dst_p)] = s0.w_host[idx_p];
              }
            }
          }
          struct CntResetGuard {
            std::vector<int32_t> &cnt;
            const std::vector<int32_t> &act;
            ~CntResetGuard() { for (int e : act) cnt[static_cast<size_t>(e)] = 0; }
          } reset_guard{pf_e_cnt, sp_active_exps};
          run_moe_experts(lid, rows, pf_e_off.data(), pf_e_cnt.data(), pf_e_toks.data(), pf_e_wts.data(),
                          copy_lat_d2h, &sp_active_exps, is_prefill);
        };

        for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->ext_oneapi_graph(hg->l0[static_cast<size_t>(r)]);
        flush_l1_and_prefetch_rest();
        if (hg->fused) {
          for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->ext_oneapi_graph(hg->pre1[static_cast<size_t>(r)]);
          for (int lid = 1; lid < cfg.layers; ++lid) {
            bin_and_run_moe(lid);
            if (lid == 10) {
              for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->ext_oneapi_graph(hg->post10[static_cast<size_t>(r)]);
              flush_rest();
              for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->ext_oneapi_graph(hg->pre11[static_cast<size_t>(r)]);
            } else if (lid + 1 < cfg.layers) {
              for (int r = 0; r < tp; ++r) {
                qs[static_cast<size_t>(r)]->ext_oneapi_graph(hg->step[static_cast<size_t>(lid)][static_cast<size_t>(r)]);
              }
            } else if (hg->fuse_last) {
              const auto &hg_last = compute_logits_all ? hg->last_all : hg->last_last;
              for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->ext_oneapi_graph(hg_last[static_cast<size_t>(r)]);
            } else {
              for (int r = 0; r < tp; ++r) {
                qs[static_cast<size_t>(r)]->ext_oneapi_graph(hg->post[static_cast<size_t>(lid)][static_cast<size_t>(r)]);
              }
              const auto &hg_head = compute_logits_all ? hg->head_all : hg->head_last;
              for (size_t r = 0; r < hg_head.size(); ++r) qs[r]->ext_oneapi_graph(hg_head[r]);
            }
          }
          flush_rest();
        } else {
          for (int lid = 1; lid < cfg.layers; ++lid) {
            if (lid == 11) flush_rest();
            for (int r = 0; r < tp; ++r) {
              qs[static_cast<size_t>(r)]->ext_oneapi_graph(hg->pre[static_cast<size_t>(lid)][static_cast<size_t>(r)]);
            }
            q0.memcpy(s0.idx_host, s0.topk_idx, static_cast<size_t>(rows * cfg.topk) * 4);
            q0.memcpy(s0.w_host, s0.topk_w, static_cast<size_t>(rows * cfg.topk) * 4);
            if (copy_lat_d2h) {
              q0.memcpy(s0.cpu_lat_in_host, s0.lat_in, static_cast<size_t>(rows) * static_cast<size_t>(cfg.moe_hidden) * 2u);
            }
            bin_and_run_moe(lid);
            for (int r = 0; r < tp; ++r) {
              qs[static_cast<size_t>(r)]->ext_oneapi_graph(hg->post[static_cast<size_t>(lid)][static_cast<size_t>(r)]);
            }
          }
          flush_rest();
          const auto &hg_head = compute_logits_all ? hg->head_all : hg->head_last;
          for (size_t r = 0; r < hg_head.size(); ++r) qs[r]->ext_oneapi_graph(hg_head[r]);
        }
        ran_full_graph = true;
      }
    }

    // Direct Execution Path (prefill rows > 16, profiling, tap dumps, or --graphs 0)
    if (!ran_full_graph) {
      bool next_attn_pre_done = false;
      for (int lid = 0; lid < cfg.layers; ++lid) {
        if (lid == 1) flush_l1_and_prefetch_rest();
        if (lid == 11) flush_rest();
        const int eslot = cfg.engram_slot(lid);
        if (eslot >= 0) {
          const double ts0 = do_prof ? now_ms() : 0.0;
          next_attn_pre_done = enqueue_engram_gpu(lid, eslot, rows);
          sync_if_prof();
          if (do_prof) prof.engram_ms += now_ms() - ts0;
          if (lid == 1) capture_tap("L1_after_engram");
        }

        const bool can_fuse_next_attn = (lid + 1 < cfg.layers) && (cfg.engram_slot(lid + 1) < 0);
        const NextIhcSpec mlp_next{lid, /*is_mlp=*/true};
        const NextIhcSpec attn_next{lid + 1, /*is_mlp=*/false};

        const double ta0 = do_prof ? now_ms() : 0.0;
        enqueue_attn_compute(lid, rows, /*skip_idx_select=*/skip_idx_sel, /*is_tree=*/is_tree, next_attn_pre_done, reuse_idx);
        sync_if_prof();
        const double ta1 = do_prof ? now_ms() : 0.0;
        if (do_prof) prof.attn_ms += ta1 - ta0;

        const double pfar0 = do_pfp ? now_ms() : 0.0;
        const bool mlp_pre_done = enqueue_attn_ar_res(lid, rows, &mlp_next);
        if (do_prof || do_pfp) for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();
        if (do_prof) prof.attn_ar_ms += now_ms() - ta1;
        if (do_pfp) pf_prof.attn_ar_ms += now_ms() - pfar0;

        const double tm0 = do_prof ? now_ms() : 0.0;
        if (!cfg.is_moe_layer(lid)) {
          next_attn_pre_done = enqueue_l0_dense(rows, mlp_pre_done, can_fuse_next_attn ? &attn_next : nullptr);
          sync_if_prof();
          if (do_prof) prof.moe_exec_ms += now_ms() - tm0;
        } else if (!any_cold && use_gpu_route && rows <= 16) {
          const int max_jobs = (rows == 1) ? cfg.topk : std::min(kMaxBatchedJobs, rows * cfg.topk);
          enqueue_moe_fused_route(lid, rows, max_jobs, mlp_pre_done);
          sync_if_prof();
          const double tm1 = do_prof ? now_ms() : 0.0;
          if (do_prof) prof.moe_route_ms += tm1 - tm0;
          enqueue_moe_gpu_fast(lid, rows, max_jobs);
          sync_if_prof();
          const double tm2 = do_prof ? now_ms() : 0.0;
          if (do_prof) prof.moe_exec_ms += tm2 - tm1;
          next_attn_pre_done = enqueue_moe_post(lid, rows, /*lat_already_in_post=*/true,
                                                can_fuse_next_attn ? &attn_next : nullptr);
          sync_if_prof();
          if (do_prof) prof.moe_ar_ms += now_ms() - tm2;
        } else {
          const double pm0 = do_pfp ? now_ms() : 0.0;
          sycl::event ev_rt = enqueue_moe_pre(lid, rows, /*route_all_ranks=*/false, /*copy_route_d2h=*/true, mlp_pre_done);
          // Wait ONLY on router D2H event while moe_in_proj + shared_experts execute asynchronously on ALL GPUs!
          ev_rt.wait();
          const double tm1 = (do_prof || do_pfp) ? now_ms() : 0.0;
          if (do_prof) prof.moe_route_ms += tm1 - tm0;

          const int n_exp = cfg.n_routed_experts;
          const int total_pairs = rows * cfg.topk;
          pf_e_cnt.assign(static_cast<size_t>(n_exp), 0);
          for (int i = 0; i < total_pairs; ++i) {
            const int e = s0.idx_host[i];
            if (e >= 0 && e < n_exp) ++pf_e_cnt[static_cast<size_t>(e)];
          }
          pf_e_off.resize(static_cast<size_t>(n_exp + 1));
          pf_e_cur.resize(static_cast<size_t>(n_exp));
          int acc_off = 0;
          for (int e = 0; e < n_exp; ++e) {
            pf_e_off[static_cast<size_t>(e)] = acc_off;
            pf_e_cur[static_cast<size_t>(e)] = acc_off;
            acc_off += pf_e_cnt[static_cast<size_t>(e)];
          }
          pf_e_off[static_cast<size_t>(n_exp)] = acc_off;
          if (static_cast<int>(pf_e_toks.size()) < acc_off) {
            pf_e_toks.resize(static_cast<size_t>(acc_off));
            pf_e_wts.resize(static_cast<size_t>(acc_off));
          }
          for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < cfg.topk; ++k) {
              const int idx_p = r * cfg.topk + k;
              const int e = s0.idx_host[idx_p];
              if (e >= 0 && e < n_exp) {
                const int dst_p = pf_e_cur[static_cast<size_t>(e)]++;
                pf_e_toks[static_cast<size_t>(dst_p)] = r;
                pf_e_wts[static_cast<size_t>(dst_p)] = s0.w_host[idx_p];
              }
            }
          }
          if (do_pfp) pf_prof.moe_route_ms += now_ms() - pm0;
          const double pm1 = do_pfp ? now_ms() : 0.0;
          const bool direct_bf16 = run_moe_experts(lid, rows, pf_e_off.data(), pf_e_cnt.data(),
                                                   pf_e_toks.data(), pf_e_wts.data(), false, nullptr, is_prefill);
          if (do_prof || do_pfp) for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();
          const double tm2 = (do_prof || do_pfp) ? now_ms() : 0.0;
          if (do_prof) prof.moe_exec_ms += tm2 - tm1;
          if (do_pfp) pf_prof.moe_exec_ms += tm2 - pm1;

          next_attn_pre_done = enqueue_moe_post(lid, rows, /*lat_already_in_post=*/direct_bf16,
                                                can_fuse_next_attn ? &attn_next : nullptr);
          if (do_prof || do_pfp) for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();
          if (do_prof) prof.moe_ar_ms += now_ms() - tm2;
          if (do_pfp) pf_prof.moe_post_ms += now_ms() - tm2;
        }

        if (lid == 0 || lid == 1 || lid == 2 || lid == 5 || lid == 11 || lid == 21 || lid == 31 || lid == cfg.layers - 1) {
          char buf[32];
          std::snprintf(buf, sizeof(buf), "L%02d_last_s0", lid);
          capture_tap(buf);
        }
      }

      const double tl0 = do_prof ? now_ms() : 0.0;
      enqueue_final_head(rows, compute_logits_all);
      if (do_prof) {
        const int nr = cw[0].lm_head_sharded ? tp : 1;
        for (int r = 0; r < nr; ++r) qs[static_cast<size_t>(r)]->wait();
        prof.lm_head_ms += now_ms() - tl0;
      }
    }

    last_rows = log_rows;
    last_picks_host.resize(static_cast<size_t>(log_rows));
    last_pick_vals_host.resize(static_cast<size_t>(log_rows));
    if (!cw[0].lm_head_sharded) {
      q0.memcpy(last_picks_host.data(), s0.picks_dev, static_cast<size_t>(log_rows) * 4);
      q0.memcpy(last_pick_vals_host.data(), s0.picks_val_dev, static_cast<size_t>(log_rows) * 4);
    } else {
      for (int r = 0; r < tp; ++r) {
        shard_pick_ids[static_cast<size_t>(r)].resize(static_cast<size_t>(log_rows));
        shard_pick_vals[static_cast<size_t>(r)].resize(static_cast<size_t>(log_rows));
        qs[static_cast<size_t>(r)]->memcpy(shard_pick_ids[static_cast<size_t>(r)].data(),
                                           cs[static_cast<size_t>(r)].picks_dev, static_cast<size_t>(log_rows) * 4);
        qs[static_cast<size_t>(r)]->memcpy(shard_pick_vals[static_cast<size_t>(r)].data(),
                                           cs[static_cast<size_t>(r)].picks_val_dev, static_cast<size_t>(log_rows) * 4);
      }
    }

    // DFly2.1 KV update:
    //   - GPU mode: ZERO host copies! Device-to-device append into Card-0 BF16 KV ring + D2D slot_h_norm_bf16!
    //   - CPU fallback mode: pull h_norm_f32 + 5-layer latents into host slot_dfly_kv.
    std::array<std::vector<float>, 5> dfly_lat_tmp;
    if (dfly21) {
      if (!dfly21->stats().cpu_mode) {
        if (!is_tree) dfly21->append_gpu_kv_ring(rows, s0.d_slots, s0.d_pos, s0.dfly_lat_dev);
        if (!compute_logits_all) {
          const int sl = slots_h[rows - 1];
          q0.memcpy(s0.slot_h_norm_bf16 + static_cast<size_t>(sl) * static_cast<size_t>(H),
                    s0.h_norm, static_cast<size_t>(H) * sizeof(bf16));
        }
      } else {
        last_h_norm_f32.resize(static_cast<size_t>(log_rows) * static_cast<size_t>(H));
        q0.memcpy(last_h_norm_f32.data(), s0.h_norm_f32_dev, last_h_norm_f32.size() * 4);
        for (int dl = 0; dl < 5; ++dl) {
          dfly_lat_tmp[dl].resize(static_cast<size_t>(rows) * 576u);
          q0.memcpy(dfly_lat_tmp[dl].data(), s0.dfly_lat_dev[dl], dfly_lat_tmp[dl].size() * 4);
        }
      }
    }
    if (cw[0].lm_head_sharded) {
      for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();
      for (int i = 0; i < log_rows; ++i) {
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = 0;
        for (int r = 0; r < tp; ++r) {
          const float v = shard_pick_vals[static_cast<size_t>(r)][static_cast<size_t>(i)];
          const int32_t id = shard_pick_ids[static_cast<size_t>(r)][static_cast<size_t>(i)];
          if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        last_picks_host[static_cast<size_t>(i)] = bi;
        last_pick_vals_host[static_cast<size_t>(i)] = bv;
      }
    } else {
      q0.wait();
    }
    if (do_pfp) {
      const double tot_ms = now_ms() - pfp_t0;
      std::fprintf(stderr,
                   "hy41-pf-prof (rows=%d pos=%d bcs=%d): total=%.1f ms (%.0f tok/s) | ihc=%.1f qkv_qb=%.1f abs_kv=%.1f idx=%.1f mla=%.1f projv_o=%.1f attn_ar=%.1f moe_rt=%.1f moe_ex=%.1f moe_post_ar=%.1f\n",
                   rows, max_pos_batch, bulk_bcs_on_ ? 1 : 0, tot_ms, rows / std::max(tot_ms * 1e-3, 1e-6),
                   pf_prof.ihc_ms, pf_prof.qkv_qb_ms, pf_prof.absorb_kv_ms, pf_prof.idx_ms,
                   pf_prof.mla_ms, pf_prof.projv_o_ms, pf_prof.attn_ar_ms,
                   pf_prof.moe_route_ms, pf_prof.moe_exec_ms, pf_prof.moe_post_ms);
      std::fprintf(stderr,
                   "hy41-pf-sub  (rows=%d): qkvg=%.1f qa_kv=%.1f qb=%.1f abs_q=%.1f idx_only=%.1f mla=%.1f projv=%.1f oproj=%.1f | moe_plan=%.1f moe_hot=%.1f bcs_wait=%.1f repack=%.1f cold_comp=%.1f (hot_j=%d cold_j=%d grps=%d)\n",
                   rows, pf_prof.sub_qkvg_ms, pf_prof.sub_qa_kv_ms, pf_prof.qkv_qb_ms,
                   pf_prof.sub_abs_q_ms, pf_prof.sub_idx_only_ms, pf_prof.mla_ms,
                   pf_prof.sub_projv_only_ms, pf_prof.sub_oproj_ms,
                   pf_prof.sub_moe_plan_ms, pf_prof.sub_moe_hot_ms,
                   pf_prof.sub_moe_bcs_wait_ms, pf_prof.sub_moe_repack_ms,
                   pf_prof.sub_moe_cold_comp_ms,
                   pf_prof.sub_hot_jobs, pf_prof.sub_cold_jobs, pf_prof.sub_cold_groups);
    }

    if (dfly21 && dfly21->stats().cpu_mode) {
      for (int r = 0; r < rows; ++r) {
        const int sl = slots_h[r];
        const size_t need = static_cast<size_t>(pos_h[static_cast<size_t>(r)] + 1) * 576u;
        for (int dl = 0; dl < 5; ++dl) {
          auto &vec = slot_dfly_kv[static_cast<size_t>(sl)][dl];
          if (vec.size() < need) vec.resize(need, 0.0f);
          std::memcpy(vec.data() + static_cast<size_t>(pos_h[static_cast<size_t>(r)]) * 576u,
                      dfly_lat_tmp[dl].data() + static_cast<size_t>(r) * 576u, 576u * 4u);
        }
      }
      if (!compute_logits_all) {
        const int sl = slots_h[rows - 1];
        std::memcpy(slot_h_final[static_cast<size_t>(sl)].data(), last_h_norm_f32.data(), static_cast<size_t>(H) * 4u);
      }
    }

    if (do_prof) {
      prof.steps += 1;
      prof.maybe_report();
    }

    if (!dump_taps_path.empty()) {
      std::vector<float> lg(static_cast<size_t>(cfg.vocab));
      copy_logits_rows(log_rows - 1, 1, lg.data());
      std::vector<int> idx(static_cast<size_t>(cfg.vocab));
      for (int i = 0; i < cfg.vocab; ++i) idx[static_cast<size_t>(i)] = i;
      std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(),
                        [&](int a, int b) { return lg[static_cast<size_t>(a)] > lg[static_cast<size_t>(b)]; });
      std::ofstream out(dump_taps_path);
      out << std::fixed << std::setprecision(6) << "{\n  \"top16_ids\": [";
      for (int i = 0; i < 16; ++i) out << (i ? ", " : "") << idx[static_cast<size_t>(i)];
      out << "],\n  \"top16_logits\": [";
      for (int i = 0; i < 16; ++i) out << (i ? ", " : "") << lg[static_cast<size_t>(idx[static_cast<size_t>(i)])];
      out << "],\n  \"taps\": {\n";
      size_t ti = 0;
      for (const auto &[k, v] : taps) {
        out << "    \"" << k << "\": [";
        for (size_t j = 0; j < v.size(); ++j) out << (j ? ", " : "") << v[j];
        out << "]" << (++ti < taps.size() ? ",\n" : "\n");
      }
      out << "  }\n}\n";
      dump_taps_path.clear();
    }
  }

  void copy_logits_rows(int row_start, int n_rows, float *dst) {
    if (n_rows <= 0) return;
    if (!cw[0].lm_head_sharded) {
      const size_t off = static_cast<size_t>(row_start) * static_cast<size_t>(cfg.vocab);
      qs[0]->memcpy(dst, cs[0].logits_f32 + off, static_cast<size_t>(n_rows) * static_cast<size_t>(cfg.vocab) * 4u).wait();
      return;
    }
    const int vpc = cw[0].lm_head_vpc;
    std::array<std::vector<float>, 4> tmp;
    for (int r = 0; r < tp; ++r) {
      tmp[static_cast<size_t>(r)].resize(static_cast<size_t>(n_rows) * static_cast<size_t>(vpc));
      const size_t off = static_cast<size_t>(row_start) * static_cast<size_t>(vpc);
      qs[static_cast<size_t>(r)]->memcpy(tmp[static_cast<size_t>(r)].data(),
                                         cs[static_cast<size_t>(r)].logits_f32 + off,
                                         tmp[static_cast<size_t>(r)].size() * 4u);
    }
    for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();
    for (int i = 0; i < n_rows; ++i) {
      float *row_dst = dst + static_cast<size_t>(i) * static_cast<size_t>(cfg.vocab);
      for (int r = 0; r < tp; ++r) {
        const int v0 = cw[static_cast<size_t>(r)].lm_head_v0;
        std::memcpy(row_dst + v0,
                    tmp[static_cast<size_t>(r)].data() + static_cast<size_t>(i) * static_cast<size_t>(vpc),
                    static_cast<size_t>(vpc) * 4u);
      }
    }
  }

  std::vector<int32_t> draft_for_slot(int slot, int32_t anchor_tok, int depth) {
    if (!dfly21 || depth <= 0 || slot < 0 || slot >= opt.slots) return {};
    slot_tree_parents[static_cast<size_t>(slot)].clear();
    const int ctx_len = slot_pos[static_cast<size_t>(slot)];
    const int avail = opt.max_ctx - ctx_len - 1;
    const bool want_ze_tree = opt.ze_tree && !dfly21->stats().cpu_mode && (depth == ze_max_nodes - 1);
    const int dfly_steps = want_ze_tree ? std::min({std::clamp(opt.drafter_depth, 1, 7), avail})
                                        : std::min({depth, 7, avail});
    if (dfly_steps <= 0 || ctx_len <= 0) return {};

    const int H = cfg.hidden;
    Dfly21DraftOutput dout;
    double dms = 0.0;
    std::string err;
    bool ok = false;
    if (!dfly21->stats().cpu_mode) {
      const uint16_t *d_h_tgt = reinterpret_cast<const uint16_t *>(
          cs[0].slot_h_norm_bf16 + static_cast<size_t>(slot) * static_cast<size_t>(H));
      ok = dfly21->draft_block_resident_gpu(
          slot, anchor_tok, ctx_len, ctx_len, d_h_tgt,
          cw[0].embed_host_bf16.data(), std::min<int>(cfg.vocab, static_cast<int>(cw[0].embed_host_bf16.size() / static_cast<size_t>(H))), dfly_steps, static_cast<float>(opt.drafter_cut),
          use_graphs, dout, dms, err, cs[0].embed_usm_host);
    } else {
      Dfly21ContextView ctx;
      ctx.ctx_len = ctx_len;
      for (int dl = 0; dl < 5; ++dl) {
        const auto &v = slot_dfly_kv[static_cast<size_t>(slot)][dl];
        if (static_cast<int>(v.size()) < ctx_len * 576) return {};
        ctx.ctx_latents_f32[dl] = v.data();
        ctx.sparse_indices[dl] = nullptr;
        ctx.n_sel[dl] = 0;
      }
      auto embed_lookup = [&](int32_t tok_id, float *out_h) {
        const int tid = std::clamp(tok_id, 0, cfg.vocab - 1);
        const uint16_t *row = cw[0].embed_host_bf16.data() + static_cast<size_t>(tid) * static_cast<size_t>(H);
        for (int i = 0; i < H; ++i) out_h[i] = bf16_to_f32(row[i]);
      };
      ok = dfly21->draft_block(
          anchor_tok, ctx_len, slot_h_final[static_cast<size_t>(slot)].data(),
          ctx, embed_lookup, dout, dms, err, /*want_full_logits=*/false, /*want_taps=*/false);
    }
    if (prof.enabled) prof.dfly_ms += dms;
    if (!ok || dout.draft_tokens.empty()) return {};

    const int n_out = std::min<int>(dfly_steps, static_cast<int>(dout.draft_tokens.size()));
    AdaptiveVerifyConfig av_cfg;
    av_cfg.per_step_cut = opt.drafter_cut;
    av_cfg.adaptive_cum_cut = opt.drafter_adaptive_cut;
    av_cfg.min_k = 1;
    av_cfg.max_k = dfly_steps;
    const auto av = select_adaptive_verify_k(dout.conf_probs.data(), dout.conf_probs.size(), n_out, av_cfg);
    const int n_conf = av.k;
    if (n_conf <= 0) return {};

    if (want_ze_tree && static_cast<int>(dout.top4_cands.size()) >= n_conf) {
      std::vector<std::vector<core::ZeCand>> cands(static_cast<size_t>(n_conf));
      for (int d = 0; d < n_conf; ++d) {
        cands[static_cast<size_t>(d)].reserve(4);
        for (const auto &kv : dout.top4_cands[static_cast<size_t>(d)]) {
          cands[static_cast<size_t>(d)].push_back({kv.first, kv.second});
        }
      }
      const int max_nodes = std::min({ze_max_nodes, std::min(depth, avail) + 1});
      const auto tree = core::build_ze_tree(cands, max_nodes, ze_tau);
      if (tree.n_nodes > 1 && !tree.drafts.empty()) {
        // Check if tree actually branches; if pure chain, leave parents empty for fast chain path!
        bool is_chain = true;
        for (int j = 1; j < tree.n_nodes; ++j) {
          if (tree.parents[static_cast<size_t>(j)] != j - 1) { is_chain = false; break; }
        }
        if (!is_chain) {
          slot_tree_parents[static_cast<size_t>(slot)].assign(tree.parents.begin(), tree.parents.end());
        }
        return tree.drafts;
      }
    }

    std::vector<int32_t> res(dout.draft_tokens.begin(), dout.draft_tokens.begin() + n_conf);
    return res;
  }
};

Model::Model(const ModelOptions &opt) : m_(std::make_unique<Impl>(opt)) {}
Model::~Model() = default;

const Config &Model::config() const { return m_->cfg; }
std::vector<server::Device> Model::devices() const { return m_->devs; }
sycl::queue &Model::vision_queue() { return *m_->qs.back(); }
std::string Model::drafter_name() const { return m_->dfly21 ? std::string("dfly2.1") : std::string("none"); }
void Model::set_vision_hook(VisionHook *hook) { m_->vision_hook = hook; }

int64_t Model::capacity() const { return m_->opt.max_ctx; }
int64_t Model::vocab() const { return m_->cfg.vocab; }
int Model::slots() const { return m_->opt.slots; }
int Model::max_rows() const { return std::max(m_->opt.slots, kMaxP2pRows); }
int Model::lookup_seg_rows_max() const { return m_->opt.copy_lookup ? 16 : 0; }
int Model::prefill_chunk() const { return m_->opt.batch; }

void Model::begin(int slot) {
  if (slot < 0 || slot >= m_->opt.slots) return;
  m_->slot_pos[static_cast<size_t>(slot)] = 0;
  m_->slot_prev1[static_cast<size_t>(slot)] = m_->cfg.engram_pad_id;
  m_->slot_prev2[static_cast<size_t>(slot)] = m_->cfg.engram_pad_id;
  m_->slot_tree_parents[static_cast<size_t>(slot)].clear();
  if (m_->dfly21 && m_->dfly21->stats().cpu_mode) {
    for (int dl = 0; dl < 5; ++dl) m_->slot_dfly_kv[static_cast<size_t>(slot)][dl].clear();
  }
  if (m_->vision_hook) m_->vision_hook->on_slot_reset(slot);
}

void Model::prefill(int slot, const int32_t *tokens, int n, int32_t /*next*/) {
  if (n <= 0) return;
  std::vector<int32_t> sls(static_cast<size_t>(n), slot);
  m_->forward_batch(n, sls.data(), tokens, /*compute_logits_all=*/false, nullptr, /*is_prefill=*/true);
}

void Model::prefill_rows(int slot, const int32_t *tokens, int n, int32_t /*next*/, const RowsFn &on_rows) {
  if (n <= 0) return;
  std::vector<int32_t> sls(static_cast<size_t>(n), slot);
  if (n <= m_->logits_rows) {
    m_->forward_batch(n, sls.data(), tokens, /*compute_logits_all=*/true, nullptr, /*is_prefill=*/true);
    if (m_->dfly21) {
      const int H = m_->cfg.hidden;
      if (!m_->dfly21->stats().cpu_mode) {
        m_->qs[0]->memcpy(m_->cs[0].slot_h_norm_bf16 + static_cast<size_t>(slot) * static_cast<size_t>(H),
                          m_->cs[0].h_norm + static_cast<size_t>(n - 1) * static_cast<size_t>(H),
                          static_cast<size_t>(H) * sizeof(bf16)).wait();
      } else if (!m_->last_h_norm_f32.empty()) {
        std::memcpy(m_->slot_h_final[static_cast<size_t>(slot)].data(),
                    m_->last_h_norm_f32.data() + static_cast<size_t>(n - 1) * static_cast<size_t>(H),
                    static_cast<size_t>(H) * 4u);
      }
    }
    if (on_rows) {
      std::vector<float> all_lg(static_cast<size_t>(n) * static_cast<size_t>(m_->cfg.vocab));
      m_->copy_logits_rows(0, n, all_lg.data());
      on_rows(0, n, all_lg.data());
    }
    return;
  }
  // Streaming head-slice path: avoids O(batch * vocab) logits_f32 VRAM & host RAM allocation!
  // forward_batch(..., false) populates sr.streams[0..n-1] and updates last_picks_host & DFly2.1 state for row n-1.
  m_->forward_batch(n, sls.data(), tokens, /*compute_logits_all=*/false, nullptr, /*is_prefill=*/true);
  if (on_rows) {
    const int slice = m_->logits_rows;
    std::vector<float> chunk_lg(static_cast<size_t>(slice) * static_cast<size_t>(m_->cfg.vocab));
    int last_cnt = 1;
    for (int r0 = 0; r0 < n; r0 += slice) {
      const int cnt = std::min(slice, n - r0);
      m_->enqueue_final_head_slice(r0, cnt, /*run_argmax=*/false, /*run_h_norm_f32=*/false);
      m_->copy_logits_rows(0, cnt, chunk_lg.data());
      on_rows(r0, cnt, chunk_lg.data());
      last_cnt = cnt;
    }
    // The final slice ended at row n-1 -> logits_f32[last_cnt - 1] holds exact last-row logits for prefill_logits().
    m_->last_rows = last_cnt;
  }
}

int32_t Model::prefill_pick() {
  return m_->last_picks_host.empty() ? 0 : m_->last_picks_host.back();
}

void Model::prefill_logits(std::vector<float> &row) {
  row.resize(static_cast<size_t>(m_->cfg.vocab));
  m_->copy_logits_rows(std::max(0, m_->last_rows - 1), 1, row.data());
}

void Model::step(const std::vector<int> &slots, const int32_t *tokens) {
  const int n = static_cast<int>(slots.size());
  if (n <= 0) return;
  std::vector<int32_t> sls(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) sls[static_cast<size_t>(i)] = static_cast<int32_t>(slots[static_cast<size_t>(i)]);
  m_->forward_batch(n, sls.data(), tokens, /*compute_logits_all=*/true);
}

int Model::draft_depth(int sequences) const {
  if (!m_->dfly21 || sequences <= 0) return 0;
  const int d = std::clamp(m_->opt.drafter_depth, 1, 7);
  if (sequences == 1) {
    if (m_->opt.ze_tree && !m_->dfly21->stats().cpu_mode) return m_->ze_max_nodes - 1;
    return d;
  }
  if (sequences == 2) return std::min(d, 3);
  return 0;
}

bool Model::verifies_trees(std::span<const int> slots, std::span<const int> rows) const {
  return slots.size() == 1 && rows.size() == 1 && rows[0] >= 1 && rows[0] <= 16;
}

std::vector<int> Model::draft_parents(int slot) const {
  if (slot < 0 || slot >= m_->opt.slots) return {};
  return m_->slot_tree_parents[static_cast<size_t>(slot)];
}

void Model::draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) {
  if (m_->dfly21 && slot >= 0 && slot < m_->opt.slots) {
    m_->dfly21->set_noise(slot, key, pos, inv_t);
  }
}

std::vector<int32_t> Model::first_drafts(int slot, int32_t first, int depth, int /*sequences*/) {
  return m_->draft_for_slot(slot, first, depth);
}

void Model::verify(const std::vector<SpecSeg> &segs) {
  m_->last_verify_segs.clear();
  std::vector<int32_t> sls;
  std::vector<int32_t> toks;
  const bool single_tree = (segs.size() == 1 && segs[0].parent != nullptr && segs[0].rows <= 16);
  for (const auto &seg : segs) {
    if (seg.slot < 0 || seg.slot >= m_->opt.slots)
      throw std::invalid_argument("hy41::verify: invalid slot " + std::to_string(seg.slot));
    const int row_lim = m_->opt.copy_lookup ? 16 : kSwaSafetySlots;
    if (seg.rows < 0 || seg.rows > row_lim)
      throw std::invalid_argument("hy41::verify: segment rows exceed rollback safety margin");
    VerifySegState st;
    st.slot = seg.slot;
    st.base_pos = m_->slot_pos[static_cast<size_t>(seg.slot)];
    st.base_prev1 = m_->slot_prev1[static_cast<size_t>(seg.slot)];
    st.base_prev2 = m_->slot_prev2[static_cast<size_t>(seg.slot)];
    st.row_offset = static_cast<int>(toks.size());
    st.rows = seg.rows;
    st.is_tree = single_tree;
    st.tokens.assign(seg.tokens, seg.tokens + seg.rows);
    m_->last_verify_segs.push_back(std::move(st));
    for (int i = 0; i < seg.rows; ++i) {
      sls.push_back(seg.slot);
      toks.push_back(seg.tokens[i]);
    }
  }
  if (!toks.empty()) {
    m_->forward_batch(static_cast<int>(toks.size()), sls.data(), toks.data(), /*compute_logits_all=*/true,
                      single_tree ? segs[0].parent : nullptr);
  }
}

std::vector<std::vector<int32_t>> Model::accept(const std::vector<SpecAccept> &a) {
  const double acc_t0 = m_->prof.enabled
      ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count()
      : 0.0;
  std::vector<std::vector<int32_t>> out(a.size());
  const int H = m_->cfg.hidden;
  for (size_t s = 0; s < a.size() && s < m_->last_verify_segs.size(); ++s) {
    const auto &seg = m_->last_verify_segs[s];
    const int sl = seg.slot;
    const int n = std::clamp(a[s].n, 1, seg.rows);
    const int new_pos = seg.base_pos + n;
    m_->slot_pos[static_cast<size_t>(sl)] = new_pos;

    std::array<int32_t, 16> path{};
    bool any_shift = false;
    for (int i = 0; i < n && i < 16; ++i) {
      const int pi = (a[s].path != nullptr) ? std::clamp(a[s].path[i], 0, seg.rows - 1) : i;
      path[static_cast<size_t>(i)] = pi;
      if (pi != i) any_shift = true;
    }
    const int last_row_rel = (n <= 16) ? path[static_cast<size_t>(n - 1)] : (n - 1);

    // Rewind Engram prev1/prev2 cleanly to exact accepted token tail!
    auto norm_tok = [&](int32_t t) { return (t >= m_->cfg.vocab) ? m_->cfg.engram_pad_id : t; };
    if (n >= 2) {
      const int prev_row_rel = (n <= 16) ? path[static_cast<size_t>(n - 2)] : (n - 2);
      m_->slot_prev1[static_cast<size_t>(sl)] = norm_tok(seg.tokens[static_cast<size_t>(last_row_rel)]);
      m_->slot_prev2[static_cast<size_t>(sl)] = norm_tok(seg.tokens[static_cast<size_t>(prev_row_rel)]);
    } else {
      m_->slot_prev1[static_cast<size_t>(sl)] = norm_tok(seg.tokens[0]);
      m_->slot_prev2[static_cast<size_t>(sl)] = seg.base_prev1;
    }

    // Tree verify post-accept: compact shifted KV rows + replay exact accepted idx_group_keys + append DFly2.1 ring!
    if (seg.is_tree && n <= 16) {
      std::array<int32_t, 16> lin_slots{};
      std::array<int32_t, 16> lin_pos{};
      for (int i = 0; i < n; ++i) {
        lin_slots[static_cast<size_t>(i)] = sl;
        lin_pos[static_cast<size_t>(i)] = seg.base_pos + i;
      }
      const int n_swa = m_->cfg.n_swa_layers();
      const int n_dsa = m_->cfg.n_dsa_layers();
      for (int rank = 0; rank < m_->tp; ++rank) {
        auto &q = *m_->qs[static_cast<size_t>(rank)];
        auto &cs_r = m_->cs[static_cast<size_t>(rank)];
        const bool need_idx_upd = m_->use_sparse_indexer && !cs_r.idx_group_keys.empty();
        if (any_shift || need_idx_upd) {
          q.memcpy(cs_r.d_tree_path, path.data(), static_cast<size_t>(n) * sizeof(int32_t));
        }
        if (any_shift) {
          // Single-launch 42-layer tree KV compaction (1 launch vs 42!)
          k_hy41_compact_tree_kv_all(
              q, sl, seg.base_pos, n, cs_r.d_tree_path,
              n_swa, m_->swa_ring_cap, cs_r.swa_kv_ptrs_dev,
              n_dsa, m_->opt.max_ctx, model::hy41_dsa_kernel_kv_mode(m_->opt.kv_mode),
              cs_r.dsa_i8_ptrs_dev, cs_r.dsa_s_ptrs_dev,
              cs_r.dsa_i4_ptrs_dev, cs_r.dsa_i4s_ptrs_dev);
        }
        if (need_idx_upd) {
          if (cs_r.idx_tree_descs_dev != nullptr && cs_r.n_idx_tree_descs > 0) {
            // Single-launch 12-layer tree-accept indexer update (replaces 24 ungraphed launches/card!)
            k_hy41_idx_update_groups_tree_all(
                q, cs_r.n_idx_tree_descs, n, sl, seg.base_pos, m_->max_groups,
                m_->cfg.rms_eps, m_->cfg.dsa_rope_theta,
                any_shift ? cs_r.d_tree_path : nullptr, cs_r.idx_tree_descs_dev);
          } else {
            if (n > m_->attn_mr) {
              throw std::invalid_argument("hy41::accept: tree rows exceed attn_mr");
            }
            q.memcpy(cs_r.d_slots, lin_slots.data(), static_cast<size_t>(n) * sizeof(int32_t));
            q.memcpy(cs_r.d_pos, lin_pos.data(), static_cast<size_t>(n) * sizeof(int32_t));
            for (int lid = 0; lid < m_->cfg.layers; ++lid) {
              if (m_->cfg.is_swa_layer(lid)) continue;
              const auto &lw = m_->cw[static_cast<size_t>(rank)].layers[static_cast<size_t>(lid)];
              if (!lw.has_indexer) continue;
              const int cslot = m_->cfg.dsa_slot(lid);
              const bf16 *saved = cs_r.idx_k_tok_tree[static_cast<size_t>(cslot)];
              k_hy41_gather_rows_bf16(q, n, 128, cs_r.d_tree_path, saved, cs_r.idx_k_tok);
              k_idx_update_groups(
                  q, n, m_->max_groups, cs_r.idx_k_tok, lw.idx_k_norm,
                  lw.idx_comp_val_w, lw.idx_comp_gate_w, lw.idx_comp_pos_bias, lw.idx_comp_norm_w,
                  m_->cfg.rms_eps, m_->cfg.dsa_rope_theta, cs_r.d_slots, cs_r.d_pos,
                  cs_r.idx_k_norm, cs_r.idx_tail_keys[static_cast<size_t>(cslot)],
                  cs_r.idx_group_keys[static_cast<size_t>(cslot)]);
            }
          }
        }
      }
      if (m_->dfly21 && !m_->dfly21->stats().cpu_mode) {
        auto &q0 = *m_->qs[0];
        auto &s0 = m_->cs[0];
        q0.memcpy(s0.d_slots, lin_slots.data(), static_cast<size_t>(n) * sizeof(int32_t));
        q0.memcpy(s0.d_pos, lin_pos.data(), static_cast<size_t>(n) * sizeof(int32_t));
        m_->dfly21->append_gpu_kv_ring(n, s0.d_slots, s0.d_pos, s0.dfly_lat_dev,
                                       any_shift ? s0.d_tree_path : nullptr, seg.rows);
      }
    }

    if (m_->dfly21) {
      const size_t h_off = static_cast<size_t>(seg.row_offset + last_row_rel) * static_cast<size_t>(H);
      if (!m_->dfly21->stats().cpu_mode) {
        // Device-to-device copy of last accepted row h_norm on Card 0 (ring handles rollback automatically!)
        m_->qs[0]->memcpy(m_->cs[0].slot_h_norm_bf16 + static_cast<size_t>(sl) * static_cast<size_t>(H),
                          m_->cs[0].h_norm + h_off, static_cast<size_t>(H) * sizeof(bf16));
      } else {
        for (int dl = 0; dl < 5; ++dl) {
          m_->slot_dfly_kv[static_cast<size_t>(sl)][dl].resize(static_cast<size_t>(new_pos) * 576u);
        }
        if (h_off + static_cast<size_t>(H) <= m_->last_h_norm_f32.size()) {
          std::memcpy(m_->slot_h_final[static_cast<size_t>(sl)].data(),
                      m_->last_h_norm_f32.data() + h_off, static_cast<size_t>(H) * 4u);
        }
      }
      if (a[s].depth > 0 && a[s].next != nullptr) {
        if (m_->prof.enabled) {
          for (int r = 0; r < m_->tp; ++r) m_->qs[static_cast<size_t>(r)]->wait();
          const double acc_t1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
          m_->prof.accept_ms += (acc_t1 - acc_t0);
        }
        const int32_t bonus_tok = a[s].next[n - 1];
        out[s] = m_->draft_for_slot(sl, bonus_tok, a[s].depth);
      }
    }
  }
  return out;
}

void Model::picks(int n, int32_t *out) {
  const int k = std::min(n, static_cast<int>(m_->last_picks_host.size()));
  for (int i = 0; i < k; ++i) out[i] = m_->last_picks_host[static_cast<size_t>(i)];
}

void Model::logits(int n, std::vector<float> &out) {
  const int k = std::min(n, m_->last_rows);
  out.resize(static_cast<size_t>(k) * static_cast<size_t>(m_->cfg.vocab));
  if (k > 0) m_->copy_logits_rows(0, k, out.data());
}

bool Model::device_sample() const { return m_->gpu_sampler != nullptr; }

bool Model::sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) {
  if (!m_->gpu_sampler || rows <= 0 || rows > m_->last_rows) return false;
  std::vector<const float *> ptrs;
  int vpc = m_->cfg.vocab;
  if (m_->cw[0].lm_head_sharded) {
    vpc = m_->cw[0].lm_head_vpc;
    ptrs.reserve(static_cast<size_t>(m_->tp));
    for (int r = 0; r < m_->tp; ++r) ptrs.push_back(m_->cs[static_cast<size_t>(r)].logits_f32);
  } else {
    ptrs.push_back(m_->cs[0].logits_f32);
  }
  const float *rm = (static_cast<int>(m_->last_pick_vals_host.size()) >= rows) ? m_->last_pick_vals_host.data() : nullptr;
  const int32_t *gp = (static_cast<int>(m_->last_picks_host.size()) >= rows) ? m_->last_picks_host.data() : nullptr;
  return m_->gpu_sampler->sample(ptrs, vpc, rows, reqs, rm, gp, out, /*round_bf16=*/false);
}

int Model::snap_capacity() const { return Impl::kSnapCapacity; }

int Model::snap_save(int slot) {
  if (slot < 0 || slot >= m_->opt.slots) return -1;
  int id = -1;
  for (int i = 0; i < Impl::kSnapCapacity; ++i) {
    if (!m_->snaps[static_cast<size_t>(i)].used) {
      id = i;
      break;
    }
  }
  if (id < 0) return -1;
  auto &sn = m_->snaps[static_cast<size_t>(id)];
  sn.pos = m_->slot_pos[static_cast<size_t>(slot)];
  sn.prev1 = m_->slot_prev1[static_cast<size_t>(slot)];
  sn.prev2 = m_->slot_prev2[static_cast<size_t>(slot)];
  const int n_swa = m_->cfg.n_swa_layers();
  const size_t ring_elems = static_cast<size_t>(m_->swa_ring_cap) * 576u;
  sn.swa_rings.resize(static_cast<size_t>(n_swa) * ring_elems);
  auto &q0 = *m_->qs[0];
  auto &s0 = m_->cs[0];
  for (int i = 0; i < n_swa; ++i) {
    const bf16 *src = s0.swa_kv_bf16[static_cast<size_t>(i)] + static_cast<size_t>(slot) * ring_elems;
    q0.memcpy(sn.swa_rings.data() + static_cast<size_t>(i) * ring_elems, src, ring_elems * sizeof(bf16));
  }
  if (!s0.idx_tail_keys.empty()) {
    const int n_dsa = m_->cfg.n_dsa_layers();
    constexpr size_t kTailElems = 16u * 128u;
    sn.idx_tails.resize(static_cast<size_t>(n_dsa) * kTailElems);
    for (int i = 0; i < n_dsa; ++i) {
      q0.memcpy(sn.idx_tails.data() + static_cast<size_t>(i) * kTailElems,
                s0.idx_tail_keys[static_cast<size_t>(i)] + static_cast<size_t>(slot) * kTailElems,
                kTailElems * sizeof(bf16));
    }
  }
  q0.wait();
  if (m_->dfly21) {
    if (!m_->dfly21->stats().cpu_mode) {
      const int H = m_->cfg.hidden;
      sn.h_norm_bf16.resize(static_cast<size_t>(H));
      q0.memcpy(sn.h_norm_bf16.data(),
                s0.slot_h_norm_bf16 + static_cast<size_t>(slot) * static_cast<size_t>(H),
                static_cast<size_t>(H) * sizeof(uint16_t)).wait();
      m_->dfly21->save_kv_ring_slot(slot, sn.dfly_ring_bf16);
    } else {
      sn.h_final = m_->slot_h_final[static_cast<size_t>(slot)];
      sn.dfly_kv = m_->slot_dfly_kv[static_cast<size_t>(slot)];
    }
  }
  sn.used = true;
  return id;
}

void Model::snap_restore(int slot, int id) {
  if (slot < 0 || slot >= m_->opt.slots || id < 0 || id >= Impl::kSnapCapacity) return;
  const auto &sn = m_->snaps[static_cast<size_t>(id)];
  if (!sn.used) return;
  m_->slot_pos[static_cast<size_t>(slot)] = sn.pos;
  m_->slot_prev1[static_cast<size_t>(slot)] = sn.prev1;
  m_->slot_prev2[static_cast<size_t>(slot)] = sn.prev2;
  const int n_swa = m_->cfg.n_swa_layers();
  const size_t ring_elems = static_cast<size_t>(m_->swa_ring_cap) * 576u;
  for (int r = 0; r < m_->tp; ++r) {
    auto &q = *m_->qs[static_cast<size_t>(r)];
    auto &s = m_->cs[static_cast<size_t>(r)];
    for (int i = 0; i < n_swa; ++i) {
      bf16 *dst = s.swa_kv_bf16[static_cast<size_t>(i)] + static_cast<size_t>(slot) * ring_elems;
      q.memcpy(dst, sn.swa_rings.data() + static_cast<size_t>(i) * ring_elems, ring_elems * sizeof(bf16));
    }
    if (!s.idx_tail_keys.empty() && !sn.idx_tails.empty()) {
      const int n_dsa = m_->cfg.n_dsa_layers();
      constexpr size_t kTailElems = 16u * 128u;
      for (int i = 0; i < n_dsa; ++i) {
        q.memcpy(s.idx_tail_keys[static_cast<size_t>(i)] + static_cast<size_t>(slot) * kTailElems,
                 sn.idx_tails.data() + static_cast<size_t>(i) * kTailElems,
                 kTailElems * sizeof(bf16));
      }
    }
  }
  for (int r = 0; r < m_->tp; ++r) m_->qs[static_cast<size_t>(r)]->wait();
  if (m_->dfly21) {
    if (!m_->dfly21->stats().cpu_mode) {
      const int H = m_->cfg.hidden;
      if (sn.h_norm_bf16.size() == static_cast<size_t>(H)) {
        m_->qs[0]->memcpy(m_->cs[0].slot_h_norm_bf16 + static_cast<size_t>(slot) * static_cast<size_t>(H),
                          sn.h_norm_bf16.data(), static_cast<size_t>(H) * sizeof(uint16_t)).wait();
      }
      m_->dfly21->restore_kv_ring_slot(slot, sn.dfly_ring_bf16);
    } else {
      m_->slot_h_final[static_cast<size_t>(slot)] = sn.h_final;
      m_->slot_dfly_kv[static_cast<size_t>(slot)] = sn.dfly_kv;
    }
  }
}

void Model::snap_fork(int dst, int src, int id) {
  if (dst < 0 || dst >= m_->opt.slots || src < 0 || src >= m_->opt.slots || id < 0 || id >= Impl::kSnapCapacity) return;
  const auto &sn = m_->snaps[static_cast<size_t>(id)];
  if (!sn.used) return;
  const int pos = std::clamp(sn.pos, 0, m_->opt.max_ctx);
  if (dst != src && pos > 0) {
    const int n_dsa = m_->cfg.n_dsa_layers();
    const size_t max_c = static_cast<size_t>(m_->opt.max_ctx);
    for (int r = 0; r < m_->tp; ++r) {
      auto &q = *m_->qs[static_cast<size_t>(r)];
      auto &s = m_->cs[static_cast<size_t>(r)];
      for (int i = 0; i < n_dsa; ++i) {
        if (m_->opt.kv_mode == 0) {
          q.memcpy(s.dsa_kv_i8[static_cast<size_t>(i)] + static_cast<size_t>(dst) * max_c * 576u,
                   s.dsa_kv_i8[static_cast<size_t>(i)] + static_cast<size_t>(src) * max_c * 576u,
                   static_cast<size_t>(pos) * 576u);
          q.memcpy(s.dsa_kv_s_f32[static_cast<size_t>(i)] + static_cast<size_t>(dst) * max_c,
                   s.dsa_kv_s_f32[static_cast<size_t>(i)] + static_cast<size_t>(src) * max_c,
                   static_cast<size_t>(pos) * sizeof(float));
        } else {
          q.memcpy(s.dsa_kv_i4[static_cast<size_t>(i)] + static_cast<size_t>(dst) * max_c * 288u,
                   s.dsa_kv_i4[static_cast<size_t>(i)] + static_cast<size_t>(src) * max_c * 288u,
                   static_cast<size_t>(pos) * 288u);
          q.memcpy(s.dsa_kv_i4_s[static_cast<size_t>(i)] + static_cast<size_t>(dst) * max_c * 18u,
                   s.dsa_kv_i4_s[static_cast<size_t>(i)] + static_cast<size_t>(src) * max_c * 18u,
                   static_cast<size_t>(pos) * 18u * sizeof(uint16_t));
        }
        if (!s.idx_group_keys.empty() && (pos >> 2) > 0) {
          const size_t n_g = static_cast<size_t>(pos >> 2);
          const size_t mg = static_cast<size_t>(m_->max_groups);
          q.memcpy(s.idx_group_keys[static_cast<size_t>(i)] + static_cast<size_t>(dst) * mg * 128u,
                   s.idx_group_keys[static_cast<size_t>(i)] + static_cast<size_t>(src) * mg * 128u,
                   n_g * 128u * sizeof(uint16_t));
        }
      }
    }
  }
  snap_restore(dst, id);
}

void Model::snap_free(int id) {
  if (id < 0 || id >= Impl::kSnapCapacity) return;
  auto &sn = m_->snaps[static_cast<size_t>(id)];
  sn.used = false;
  sn.swa_rings.clear();
  sn.swa_rings.shrink_to_fit();
  sn.idx_tails.clear();
  sn.idx_tails.shrink_to_fit();
  sn.h_final.clear();
  sn.h_norm_bf16.clear();
  sn.h_norm_bf16.shrink_to_fit();
  sn.dfly_ring_bf16.clear();
  sn.dfly_ring_bf16.shrink_to_fit();
  for (auto &v : sn.dfly_kv) {
    v.clear();
    v.shrink_to_fit();
  }
}

bool Model::snap_live(int slot) const {
  return slot >= 0 && slot < m_->opt.slots && m_->slot_pos[static_cast<size_t>(slot)] > 0;
}

void Model::resume(int slot) {
  if (slot < 0 || slot >= m_->opt.slots) return;
  // Preserve slot_pos, SWA rings, DSA KV, prev1/prev2, and DFly2.1 context cleanly!
}

void Model::kv_trim(int slot, int64_t tokens) {
  if (slot < 0 || slot >= m_->opt.slots) return;
  const int32_t t = static_cast<int32_t>(std::clamp<int64_t>(tokens, 0, m_->opt.max_ctx));
  if (m_->slot_pos[static_cast<size_t>(slot)] > t) {
    m_->slot_pos[static_cast<size_t>(slot)] = t;
    if (m_->dfly21 && m_->dfly21->stats().cpu_mode) {
      for (int dl = 0; dl < 5; ++dl) {
        auto &v = m_->slot_dfly_kv[static_cast<size_t>(slot)][dl];
        const size_t want = static_cast<size_t>(t) * 576u;
        if (v.size() > want) v.resize(want);
      }
    }
  }
}

int64_t Model::kv_held_tokens(int slot) const {
  if (slot < 0 || slot >= m_->opt.slots) return 0;
  return static_cast<int64_t>(m_->slot_pos[static_cast<size_t>(slot)]);
}

int64_t Model::kv_fill_tokens() const {
  return std::accumulate(m_->slot_pos.begin(), m_->slot_pos.end(), int64_t{0});
}

size_t Model::snapshot_bytes() const {
  return static_cast<size_t>(m_->cfg.n_swa_layers()) * static_cast<size_t>(m_->swa_ring_cap) * 576u * sizeof(bf16) +
         static_cast<size_t>(m_->cfg.n_dsa_layers()) * 16u * 128u * sizeof(bf16);
}

// ---- Tier-2 KV Spill (PR #82: --kv-spill-dir ram | /nvme/path, C12) -------------------------------------------------

bool Model::spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) {
  if (dir.empty()) {
    if (err) *err = "empty spill directory";
    return false;
  }
  spill_clear();
  m_->spill_.close();
  m_->spill_enabled = false;
  m_->spill_ram_mode = false;
  m_->ram_evictions = 0;
  if (Impl::is_ram_spill_dir(dir)) {
    m_->ram_cap = (cap_bytes > 0) ? cap_bytes : Impl::auto_ram_cap_bytes();
    m_->spill_ram_mode = true;
    m_->spill_enabled = true;
    return true;
  }
  if (!m_->spill_.open(dir, cap_bytes, err)) return false;
  m_->spill_ram_mode = false;
  m_->spill_enabled = true;
  return true;
}

bool Model::spill_on() const { return m_->spill_enabled; }
bool Model::spill_ephemeral() const { return m_->spill_enabled && m_->spill_ram_mode; }
uint64_t Model::spill_model_tag() const { return m_->spill_tag; }

uint64_t Model::spill_cap_bytes() const {
  if (!m_->spill_enabled) return 0;
  return m_->spill_ram_mode ? m_->ram_cap : m_->spill_.cap_bytes();
}

size_t Model::spill_record_bytes(int64_t tokens) const {
  const size_t t = static_cast<size_t>(std::max<int64_t>(0, std::min<int64_t>(tokens, m_->opt.max_ctx)));
  const size_t n_dsa = static_cast<size_t>(m_->cfg.n_dsa_layers());
  const size_t dsa_per_tok = (m_->opt.kv_mode == 0) ? (576u + 4u) : (288u + 36u);
  const size_t n_g = (t + 3u) / 4u;
  const size_t idx_bytes = m_->cs[0].idx_group_keys.empty() ? 0u : (n_dsa * n_g * 128u * sizeof(uint16_t));
  return n_dsa * t * dsa_per_tok + idx_bytes;
}

void Model::spill_clear() {
  if (m_->spill_ram_mode) {
    m_->ram_recs.clear();
    m_->ram_order.clear();
    m_->ram_bytes = 0;
    return;
  }
  if (m_->spill_.is_open()) {
    for (uint64_t k : m_->spill_.keys()) m_->spill_.erase(k);
  }
}

uint64_t Model::snap_spill(int slot, int id) {
  if (!m_->spill_enabled || slot < 0 || slot >= m_->opt.slots || id < 0 || id >= Impl::kSnapCapacity) return 0;
  const auto &sn = m_->snaps[static_cast<size_t>(id)];
  if (!sn.used) return 0;

  const uint64_t hdr[7] = {
      static_cast<uint64_t>(static_cast<int64_t>(sn.pos)),
      static_cast<uint64_t>(static_cast<int64_t>(sn.prev1)),
      static_cast<uint64_t>(static_cast<int64_t>(sn.prev2)),
      static_cast<uint64_t>(sn.swa_rings.size()),
      static_cast<uint64_t>(sn.idx_tails.size()),
      static_cast<uint64_t>(sn.h_norm_bf16.size()),
      static_cast<uint64_t>(sn.dfly_ring_bf16.size())};
  const size_t total = sizeof(hdr) +
                       sn.swa_rings.size() * sizeof(bf16) +
                       sn.idx_tails.size() * sizeof(bf16) +
                       sn.h_norm_bf16.size() * sizeof(uint16_t) +
                       sn.dfly_ring_bf16.size() * sizeof(uint16_t);
  std::vector<uint8_t> buf(total);
  size_t off = 0;
  auto put = [&](const void *p, size_t b) {
    if (b > 0) { std::memcpy(buf.data() + off, p, b); off += b; }
  };
  put(hdr, sizeof(hdr));
  put(sn.swa_rings.data(), sn.swa_rings.size() * sizeof(bf16));
  put(sn.idx_tails.data(), sn.idx_tails.size() * sizeof(bf16));
  put(sn.h_norm_bf16.data(), sn.h_norm_bf16.size() * sizeof(uint16_t));
  put(sn.dfly_ring_bf16.data(), sn.dfly_ring_bf16.size() * sizeof(uint16_t));

  model::KvSpill::Meta meta;
  meta.kind = model::KvSpill::kSnapshot;
  meta.slot = slot;
  meta.pos = sn.pos;
  meta.aux[0] = static_cast<int64_t>(m_->opt.kv_mode);
  meta.aux[1] = static_cast<int64_t>(m_->swa_ring_cap);
  meta.aux[2] = static_cast<int64_t>(model::KvSpill::kLayoutVersion);
  meta.aux[3] = static_cast<int64_t>(m_->spill_tag);
  meta.bytes = total;

  if (m_->spill_ram_mode) {
    if (m_->ram_cap > 0 && total > m_->ram_cap) return 0;
    while (m_->ram_cap > 0 && m_->ram_bytes + total > m_->ram_cap && !m_->ram_order.empty()) {
      const uint64_t evk = m_->ram_order.front();
      m_->ram_order.pop_front();
      auto it = m_->ram_recs.find(evk);
      if (it != m_->ram_recs.end()) {
        m_->ram_bytes -= it->second.bytes.size();
        m_->ram_recs.erase(it);
        ++m_->ram_evictions;
      }
    }
    meta.key = ++m_->ram_next_key;
    m_->ram_bytes += total;
    m_->ram_order.push_back(meta.key);
    m_->ram_recs.emplace(meta.key, Impl::RamSpillRec{meta, std::move(buf)});
    return meta.key;
  }

  meta.key = m_->spill_.next_key();
  std::string err;
  if (!m_->spill_.save(meta, buf.data(), buf.size(), &err)) return 0;
  return meta.key;
}

uint64_t Model::kv_spill(int slot, int64_t tokens) {
  if (!m_->spill_enabled || slot < 0 || slot >= m_->opt.slots) return 0;
  const int pos = static_cast<int>(std::clamp<int64_t>(tokens, 0, m_->opt.max_ctx));
  if (pos <= 0) return 0;
  const int n_dsa = m_->cfg.n_dsa_layers();
  const size_t max_c = static_cast<size_t>(m_->opt.max_ctx);
  const size_t n_g = static_cast<size_t>((pos + 3) / 4);
  const bool has_idx = !m_->cs[0].idx_group_keys.empty();
  const size_t total = spill_record_bytes(pos);

  std::vector<uint8_t> buf(total);
  size_t off = 0;
  auto &q0 = *m_->qs[0];
  auto &s0 = m_->cs[0];
  if (m_->opt.kv_mode == 0) {
    const size_t d_bytes = static_cast<size_t>(pos) * 576u;
    const size_t s_bytes = static_cast<size_t>(pos) * sizeof(float);
    for (int i = 0; i < n_dsa; ++i) {
      q0.memcpy(buf.data() + off, s0.dsa_kv_i8[static_cast<size_t>(i)] + static_cast<size_t>(slot) * max_c * 576u, d_bytes);
      off += d_bytes;
      q0.memcpy(buf.data() + off, s0.dsa_kv_s_f32[static_cast<size_t>(i)] + static_cast<size_t>(slot) * max_c, s_bytes);
      off += s_bytes;
    }
  } else {
    const size_t d_bytes = static_cast<size_t>(pos) * 288u;
    const size_t s_bytes = static_cast<size_t>(pos) * 18u * sizeof(uint16_t);
    for (int i = 0; i < n_dsa; ++i) {
      q0.memcpy(buf.data() + off, s0.dsa_kv_i4[static_cast<size_t>(i)] + static_cast<size_t>(slot) * max_c * 288u, d_bytes);
      off += d_bytes;
      q0.memcpy(buf.data() + off, s0.dsa_kv_i4_s[static_cast<size_t>(i)] + static_cast<size_t>(slot) * max_c * 18u, s_bytes);
      off += s_bytes;
    }
  }
  if (has_idx && n_g > 0) {
    const size_t g_bytes = n_g * 128u * sizeof(uint16_t);
    for (int i = 0; i < n_dsa; ++i) {
      q0.memcpy(buf.data() + off,
                s0.idx_group_keys[static_cast<size_t>(i)] +
                    static_cast<size_t>(slot) * static_cast<size_t>(m_->max_groups) * 128u,
                g_bytes);
      off += g_bytes;
    }
  }
  q0.wait();

  model::KvSpill::Meta meta;
  meta.kind = model::KvSpill::kSlotKv;
  meta.slot = slot;
  meta.pos = pos;
  meta.aux[0] = static_cast<int64_t>(m_->opt.kv_mode);
  meta.aux[1] = static_cast<int64_t>(has_idx ? n_g : 0u);
  meta.aux[2] = static_cast<int64_t>(model::KvSpill::kLayoutVersion);
  meta.aux[3] = static_cast<int64_t>(m_->spill_tag);
  meta.bytes = total;

  if (m_->spill_ram_mode) {
    if (m_->ram_cap > 0 && total > m_->ram_cap) return 0;
    while (m_->ram_cap > 0 && m_->ram_bytes + total > m_->ram_cap && !m_->ram_order.empty()) {
      const uint64_t evk = m_->ram_order.front();
      m_->ram_order.pop_front();
      auto it = m_->ram_recs.find(evk);
      if (it != m_->ram_recs.end()) {
        m_->ram_bytes -= it->second.bytes.size();
        m_->ram_recs.erase(it);
        ++m_->ram_evictions;
      }
    }
    meta.key = ++m_->ram_next_key;
    m_->ram_bytes += total;
    m_->ram_order.push_back(meta.key);
    m_->ram_recs.emplace(meta.key, Impl::RamSpillRec{meta, std::move(buf)});
    return meta.key;
  }

  meta.key = m_->spill_.next_key();
  std::string err;
  if (!m_->spill_.save(meta, buf.data(), buf.size(), &err)) return 0;
  return meta.key;
}

bool Model::kv_restore(int slot, uint64_t key, int64_t tokens) {
  if (!m_->spill_enabled || slot < 0 || slot >= m_->opt.slots || key == 0) return false;
  model::KvSpill::Meta meta;
  std::vector<uint8_t> buf;
  if (m_->spill_ram_mode) {
    auto it = m_->ram_recs.find(key);
    if (it == m_->ram_recs.end()) return false;
    meta = it->second.meta;
    buf = it->second.bytes;
  } else {
    std::string err;
    model::KvSpill::In in;
    if (!in.open(m_->spill_, key, &meta, &err)) return false;
    buf.resize(static_cast<size_t>(meta.bytes));
    size_t got = 0;
    while (got < buf.size()) {
      const size_t n = in.read(buf.data() + got, buf.size() - got);
      if (n == 0) break;
      got += n;
    }
    if (got != buf.size() || !in.finish(&err)) return false;
  }
  if (meta.kind != model::KvSpill::kSlotKv ||
      meta.aux[0] != static_cast<int64_t>(m_->opt.kv_mode) ||
      meta.aux[2] != static_cast<int64_t>(model::KvSpill::kLayoutVersion) ||
      meta.aux[3] != static_cast<int64_t>(m_->spill_tag)) {
    return false;
  }
  const int pos = static_cast<int>(meta.pos);
  if (pos <= 0 || pos > m_->opt.max_ctx || (tokens > 0 && tokens > pos)) return false;
  const int n_dsa = m_->cfg.n_dsa_layers();
  const size_t max_c = static_cast<size_t>(m_->opt.max_ctx);
  const size_t n_g = static_cast<size_t>(meta.aux[1]);
  const bool has_idx = !m_->cs[0].idx_group_keys.empty() && n_g > 0;
  if (buf.size() != spill_record_bytes(pos)) return false;

  for (int r = 0; r < m_->tp; ++r) {
    auto &q = *m_->qs[static_cast<size_t>(r)];
    auto &s = m_->cs[static_cast<size_t>(r)];
    size_t off = 0;
    if (m_->opt.kv_mode == 0) {
      const size_t d_bytes = static_cast<size_t>(pos) * 576u;
      const size_t s_bytes = static_cast<size_t>(pos) * sizeof(float);
      for (int i = 0; i < n_dsa; ++i) {
        q.memcpy(s.dsa_kv_i8[static_cast<size_t>(i)] + static_cast<size_t>(slot) * max_c * 576u, buf.data() + off, d_bytes);
        off += d_bytes;
        q.memcpy(s.dsa_kv_s_f32[static_cast<size_t>(i)] + static_cast<size_t>(slot) * max_c, buf.data() + off, s_bytes);
        off += s_bytes;
      }
    } else {
      const size_t d_bytes = static_cast<size_t>(pos) * 288u;
      const size_t s_bytes = static_cast<size_t>(pos) * 18u * sizeof(uint16_t);
      for (int i = 0; i < n_dsa; ++i) {
        q.memcpy(s.dsa_kv_i4[static_cast<size_t>(i)] + static_cast<size_t>(slot) * max_c * 288u, buf.data() + off, d_bytes);
        off += d_bytes;
        q.memcpy(s.dsa_kv_i4_s[static_cast<size_t>(i)] + static_cast<size_t>(slot) * max_c * 18u, buf.data() + off, s_bytes);
        off += s_bytes;
      }
    }
    if (has_idx) {
      const size_t g_bytes = n_g * 128u * sizeof(uint16_t);
      for (int i = 0; i < n_dsa; ++i) {
        q.memcpy(s.idx_group_keys[static_cast<size_t>(i)] +
                     static_cast<size_t>(slot) * static_cast<size_t>(m_->max_groups) * 128u,
                 buf.data() + off, g_bytes);
        off += g_bytes;
      }
    }
  }
  for (int r = 0; r < m_->tp; ++r) m_->qs[static_cast<size_t>(r)]->wait();
  return true;
}

bool Model::snap_restore_disk(int slot, uint64_t key) {
  if (!m_->spill_enabled || slot < 0 || slot >= m_->opt.slots || key == 0) return false;
  model::KvSpill::Meta meta;
  std::vector<uint8_t> buf;
  if (m_->spill_ram_mode) {
    auto it = m_->ram_recs.find(key);
    if (it == m_->ram_recs.end()) return false;
    meta = it->second.meta;
    buf = it->second.bytes;
  } else {
    std::string err;
    model::KvSpill::In in;
    if (!in.open(m_->spill_, key, &meta, &err)) return false;
    buf.resize(static_cast<size_t>(meta.bytes));
    size_t got = 0;
    while (got < buf.size()) {
      const size_t n = in.read(buf.data() + got, buf.size() - got);
      if (n == 0) break;
      got += n;
    }
    if (got != buf.size() || !in.finish(&err)) return false;
  }
  if (meta.kind != model::KvSpill::kSnapshot ||
      meta.aux[1] != static_cast<int64_t>(m_->swa_ring_cap) ||
      meta.aux[2] != static_cast<int64_t>(model::KvSpill::kLayoutVersion) ||
      meta.aux[3] != static_cast<int64_t>(m_->spill_tag) ||
      buf.size() < 7u * sizeof(uint64_t)) {
    return false;
  }
  uint64_t hdr[7];
  std::memcpy(hdr, buf.data(), sizeof(hdr));
  const int pos = static_cast<int>(static_cast<int64_t>(hdr[0]));
  const int32_t prev1 = static_cast<int32_t>(static_cast<int64_t>(hdr[1]));
  const int32_t prev2 = static_cast<int32_t>(static_cast<int64_t>(hdr[2]));
  const size_t n_swa_elems = static_cast<size_t>(hdr[3]);
  const size_t n_tail_elems = static_cast<size_t>(hdr[4]);
  const size_t n_hn = static_cast<size_t>(hdr[5]);
  const size_t n_dr = static_cast<size_t>(hdr[6]);
  const size_t expect = sizeof(hdr) + (n_swa_elems + n_tail_elems + n_hn + n_dr) * sizeof(uint16_t);
  if (buf.size() != expect) return false;

  const size_t n_swa = static_cast<size_t>(m_->cfg.n_swa_layers());
  const size_t ring_elems = static_cast<size_t>(m_->swa_ring_cap) * 576u;
  if (n_swa_elems != n_swa * ring_elems) return false;

  const uint8_t *p = buf.data() + sizeof(hdr);
  const bf16 *swa_ptr = reinterpret_cast<const bf16 *>(p);
  p += n_swa_elems * sizeof(bf16);
  const bf16 *tail_ptr = reinterpret_cast<const bf16 *>(p);
  p += n_tail_elems * sizeof(bf16);
  const uint16_t *hn_ptr = reinterpret_cast<const uint16_t *>(p);
  p += n_hn * sizeof(uint16_t);
  const uint16_t *dr_ptr = reinterpret_cast<const uint16_t *>(p);

  m_->slot_pos[static_cast<size_t>(slot)] = pos;
  m_->slot_prev1[static_cast<size_t>(slot)] = prev1;
  m_->slot_prev2[static_cast<size_t>(slot)] = prev2;
  for (int r = 0; r < m_->tp; ++r) {
    auto &q = *m_->qs[static_cast<size_t>(r)];
    auto &s = m_->cs[static_cast<size_t>(r)];
    for (size_t i = 0; i < n_swa; ++i) {
      q.memcpy(s.swa_kv_bf16[i] + static_cast<size_t>(slot) * ring_elems,
               swa_ptr + i * ring_elems, ring_elems * sizeof(bf16));
    }
    if (!s.idx_tail_keys.empty() && n_tail_elems > 0) {
      const size_t n_dsa = static_cast<size_t>(m_->cfg.n_dsa_layers());
      constexpr size_t kTailElems = 16u * 128u;
      if (n_tail_elems == n_dsa * kTailElems) {
        for (size_t i = 0; i < n_dsa; ++i) {
          q.memcpy(s.idx_tail_keys[i] + static_cast<size_t>(slot) * kTailElems,
                   tail_ptr + i * kTailElems, kTailElems * sizeof(bf16));
        }
      }
    }
  }
  for (int r = 0; r < m_->tp; ++r) m_->qs[static_cast<size_t>(r)]->wait();
  if (m_->dfly21 && !m_->dfly21->stats().cpu_mode) {
    if (n_hn == static_cast<size_t>(m_->cfg.hidden)) {
      m_->qs[0]->memcpy(m_->cs[0].slot_h_norm_bf16 + static_cast<size_t>(slot) * n_hn,
                        hn_ptr, n_hn * sizeof(uint16_t)).wait();
    }
    if (n_dr > 0) {
      std::vector<uint16_t> dr_vec(dr_ptr, dr_ptr + n_dr);
      m_->dfly21->restore_kv_ring_slot(slot, dr_vec);
    }
  }
  return true;
}

void Model::spill_drop(uint64_t kv_key, uint64_t snap_key) {
  auto drop_one = [&](uint64_t k) {
    if (k == 0) return;
    if (m_->spill_ram_mode) {
      auto it = m_->ram_recs.find(k);
      if (it != m_->ram_recs.end()) {
        m_->ram_bytes -= it->second.bytes.size();
        m_->ram_recs.erase(it);
      }
    } else if (m_->spill_.is_open()) {
      m_->spill_.erase(k);
    }
  };
  drop_one(kv_key);
  drop_one(snap_key);
}

bool Model::spill_has(uint64_t key) const {
  if (!m_->spill_enabled || key == 0) return false;
  if (m_->spill_ram_mode) return m_->ram_recs.find(key) != m_->ram_recs.end();
  return m_->spill_.has(key);
}

uint64_t Model::spill_disk_bytes() const {
  if (!m_->spill_enabled) return 0;
  return m_->spill_ram_mode ? m_->ram_bytes : m_->spill_.stats().bytes;
}

uint64_t Model::spill_evictions() const {
  if (!m_->spill_enabled) return 0;
  return m_->spill_ram_mode ? m_->ram_evictions : m_->spill_.stats().evictions;
}

}  // namespace xenithium::arch::hy41
