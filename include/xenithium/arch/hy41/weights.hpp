// B-Line · Hy4.1-flash per-card weight store with automatic Hot/Cold Pinned-Host-RAM MoE Expert Pool.
#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <cstdlib>
#include <string_view>
#include <vector>

#include "xenithium/util/wsl.hpp"

#include <sycl/sycl.hpp>

#include "xenithium/arch/hy41/config.hpp"
#include "xenithium/arch/hy41/dense_quant.hpp"
#include "xenithium/arch/hy41/hy41_iq_loader.hpp"
#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::hy41 {

using bf16 = sycl::ext::oneapi::bfloat16;

struct DenseBand {
  DenseFmt fmt = DenseFmt::q8_g32;
  int start = 0;  // tile_start (row_banded) or g_start (k_banded)
  int end = 0;    // tile_end   (row_banded) or g_end   (k_banded)
  const void *w_lo = nullptr;
  const void *w_hi = nullptr;
  const bf16 *w_sc = nullptr;
  float gscale = 1.0f;  // NVFP4-g16 per-tensor amax/2688 scale (1.0f for other formats)
};

// Runtime dense linear weight: Q8_G32 VNNI-2 (default), SOA-16 I4_G32 / Q6_G32, NVFP4-g16 VNNI-2, or tile-homogeneous row/K banded!
struct LinearW {
  bf16 *bf16_w = nullptr;   // [N, K] when XEN_HY41_DENSE_I8=0
  int8_t *i8_w = nullptr;   // [N/16, K/32] * 512B int8 VNNI-2 when fmt == q8_g32
  bf16 *i8_sc = nullptr;    // [N/16, K/32] * 16 BF16 scales when fmt == q8_g32
  uint32_t *w_lo = nullptr; // [N/16, K/32] * 64 u32 (256B) for i4_g32 / q6_g32 / nvfp4_g16
  uint32_t *w_hi = nullptr; // [N/16, K/32] * 32 u32 (128B) for q6_g32, or [N/16, K/16, 16] FP8 E4M3 scales for nvfp4_g16
  bf16 *w_sc = nullptr;     // [N/16, K/32] * 16 BF16 scales for i4_g32 / q6_g32 (nullptr for nvfp4_g16)
  float gscale = 1.0f;      // NVFP4-g16 per-tensor amax/2688 scale
  DenseFmt fmt = DenseFmt::bf16;
  int n_bands = 0;
  DenseBand bands[4];
  bool vnni = false;
  bool stream_l2 = true;
};

struct LayerWeights {
  // Norms & iHC (replicated on every rank)
  bf16 *input_ln = nullptr;            // [H]
  bf16 *post_attn_ln = nullptr;        // [H]
  float *hc_attn_fn = nullptr;         // [8, 4*H] F32
  float *hc_attn_base = nullptr;       // [8] F32
  float *hc_attn_scale = nullptr;      // [2] F32
  float *hc_mlp_fn = nullptr;          // [8, 4*H] F32
  float *hc_mlp_base = nullptr;        // [8] F32
  float *hc_mlp_scale = nullptr;       // [2] F32

  // MLA Attention (head-sharded across TP ranks: local_heads = head_range(lid, rank, tp).count)
  int local_heads = 0;
  int head_begin = 0;
  // Fused [linear_gate (local_heads*256) ; q_a_proj (1536) ; kv_a_proj (576)] -> 1 launch instead of 3!
  LinearW qkvg_proj;                   // [local_heads * 256 + q_lora_rank + 576 (+ 128 idx_wk on DSA), H]
  bool qkvg_has_idx_wk = false;
  bf16 *q_a_ln = nullptr;              // [q_lora_rank]
  LinearW q_b_proj;                    // [local_heads * 256, q_lora_rank] (sharded rows)
  bf16 *kv_a_ln = nullptr;             // [512]
  bf16 *kv_b_proj = nullptr;           // [local_heads * 448, 512] (BF16 fallback when XEN_HY41_KVB_Q8=0)
  int8_t *kv_b_uk_i8 = nullptr;        // [local_heads, 6, 32, 512] Q8_G32 VNNI-2 pre-transposed W_uk^T [512, 192]
  bf16 *kv_b_uk_sc = nullptr;          // [local_heads, 6, 32, 16] BF16 per-32 scales
  int8_t *kv_b_uv_i8 = nullptr;        // [local_heads, 16, 16, 512] Q8_G32 VNNI-2 W_uv [256, 512]
  bf16 *kv_b_uv_sc = nullptr;          // [local_heads, 16, 16, 16] BF16 per-32 scales
  LinearW o_proj;                      // [H, local_heads * 256] (sharded cols -> AllReduce!)
  bf16 *post_proj_norm = nullptr;      // [H] (replicated, applied AFTER AllReduce)
  float *sinks = nullptr;              // [local_heads] F32

  // Compressed Sparse Indexer (12 DSA layers: 96 tensors total, ~36 MiB/card, exact HYV4FlashIndexer top-2048!)
  bool has_indexer = false;
  LinearW idx_wq_b;                    // [2048, 1024] Q8_G32 VNNI-2 (16 heads x 128)
  LinearW idx_wk;                      // [128, 3072] Q8_G32 VNNI-2
  LinearW idx_head_w_proj;             // [16, 3072] Q8_G32 VNNI-2 (FP32 logits)
  bf16 *idx_k_norm = nullptr;          // [128] BF16 token_key_norm
  float *idx_comp_val_w = nullptr;     // [128, 128] F32 key_value_projection
  float *idx_comp_gate_w = nullptr;    // [128, 128] F32 key_gate_projection
  float *idx_comp_pos_bias = nullptr;  // [4, 128] F32 intra_group_ape
  float *idx_comp_norm_w = nullptr;    // [128] F32 key_norm

  // Dense MLP (L0 only, TP-sharded across ranks: dense_inter_local = 13824 / tp!)
  int dense_inter_local = 0;
  LinearW dense_gate;                  // [dense_inter_local, H]
  LinearW dense_up;                    // [dense_inter_local, H]
  LinearW dense_down;                  // [H, dense_inter_local]
  bf16 *post_fc2_norm = nullptr;       // [H]

  // LatentMoE (L1..L41)
  // Fused [router_w (512) ; routed_down_proj (1536) ; shared_gate (si) ; shared_up (si)] -> 1 launch (-41 GEMVs, 0 extra VRAM!)
  LinearW route_moe_in_proj;           // [512 + 1536 + 2 * shared_inter_local, H] (owns GPU buffers)
  LinearW router_w;                    // [512, H] zero-copy view into route_moe_in_proj (rows 0..511)
  float *router_bias = nullptr;        // [512] F32
  int shared_inter_local = 0;          // 1536 / tp (exact multiple of 128 for TP=1,2,3,4!)
  LinearW moe_in_proj;                 // [1536 + 2 * shared_inter_local, H] zero-copy view into route_moe_in_proj
  LinearW moe_out_proj;                // [H, 1536 + shared_inter_local] fused [routed_up_proj | shared_down] (-41 GEMVs!)
  bf16 *combine_out_norm = nullptr;    // [H]

  // Routed INT4-g128 experts assigned to this rank: [e_begin .. e_begin + e_local)
  // Ordered by Hy41HotRanker (if hy41.xrc present): slots [0..hot_experts) in VRAM, [hot_experts..e_local) in host RAM!
  int e_begin = 0;
  int e_local = 0;
  int hot_experts = 0;
  bool host_all_experts = false;       // true when *_host arrays hold all [0..e_local) indexed by loc_e (for dynamic VRAM cache!)
  std::vector<int> local_to_slot;      // [e_local]: maps (g_e - e_begin) -> slot in [0..e_local)
  uint32_t *gu_packed_dev = nullptr;   // [hot_experts, 3072, 192]
  bf16 *gu_scale_dev = nullptr;        // [hot_experts, 3072, 12]
  uint32_t *dn_packed_dev = nullptr;   // [hot_experts, 1536, 192]
  bf16 *dn_scale_dev = nullptr;        // [hot_experts, 1536, 12]
  // Wave 2 IQ3_S / IQ2_S / IQ2_XXS pure-VRAM SOA-16 buffers (when gu_fmt or dn_fmt is IQ)
  Hy41MatrixFmt gu_fmt = Hy41MatrixFmt::int4;
  Hy41MatrixFmt dn_fmt = Hy41MatrixFmt::int4;
  bool int4_is_soa16 = false;
  uint16_t *gu_iq_soa16_dev = nullptr;
  uint16_t *dn_iq_soa16_dev = nullptr;
  size_t gu_iq_expert_u16 = 0;
  size_t dn_iq_expert_u16 = 0;
  uint32_t *gu_packed_host = nullptr;  // [cold_experts, 3072, 192] pinned USM host
  bf16 *gu_scale_host = nullptr;       // [cold_experts, 3072, 12]
  uint32_t *dn_packed_host = nullptr;  // [cold_experts, 1536, 192]
  bf16 *dn_scale_host = nullptr;       // [cold_experts, 1536, 12]
  uint8_t *gu_iq_raw_host = nullptr;   // [cold_experts, gu_iq_expert_bytes] pinned host raw GGML IQ
  uint8_t *dn_iq_raw_host = nullptr;   // [cold_experts, dn_iq_expert_bytes] pinned host raw GGML IQ
  size_t gu_iq_expert_bytes = 0;
  size_t dn_iq_expert_bytes = 0;

  // Optional Engram projections (only on L1, L11, L21, L31)
  // Fused [key_projs[0..3] ; value_proj] -> 1 launch instead of 5!
  bool has_engram = false;
  bf16 *eng_head_norms = nullptr;      // [16, 96]
  LinearW eng_kv_proj;                 // [5 * H, 1536]
  bf16 *eng_kv_bias = nullptr;         // [5 * H]
  bf16 *eng_norm_key = nullptr;        // [4, H]
  bf16 *eng_norm_query = nullptr;      // [4, H]
  bf16 *eng_pre_gamma = nullptr;       // [H]
  bf16 *eng_hc_scales = nullptr;       // [4, H]
};

struct CardWeights {
  int rank = 0;
  int tp = 1;
  sycl::queue *q = nullptr;
  std::mutex upload_mu;  // Serialized per-card upload (guards against Level-Zero BCS concurrency faults)
  void *stage_buf = nullptr;
  size_t stage_cap = 0;

  std::vector<void *> dev_allocs;
  std::vector<void *> host_allocs;
  std::vector<void *> raw_host_allocs;
  bool cold_ram_pinned = true;
  size_t vram_weights_bytes = 0;
  size_t host_cold_expert_bytes = 0;
  bool used_hot_ranker = false;
  bool used_ep_balance = false;
  double ep_skew_before = 1.0;
  double ep_skew_after = 1.0;
  bool used_dense_i8 = false;
  double avg_hot_hit_rate = 1.0;
  bool has_any_iq_experts = false;
  Hy41IqTablesDev iq_tables;

  // Trunk (rank 0 holds embed/head or replicated; embed kept on host for 0 VRAM!)
  std::vector<uint16_t> embed_host_bf16;  // [vocab, H] on host (0.74 GiB host RAM, 0 VRAM!)
  bf16 *final_norm = nullptr;             // [H]
  float *hc_head_fn = nullptr;            // [4, 4*H] F32
  float *hc_head_base = nullptr;          // [4] F32
  float *hc_head_scale = nullptr;         // [1] F32
  LinearW lm_head_w;                      // [lm_head_vpc, H] Q8_G32 (TP-sharded when vocab%(tp*16)==0!)
  int lm_head_v0 = 0;                     // starting vocab offset for this rank
  int lm_head_vpc = 0;                    // local vocab rows on this rank (0 if unused)
  bool lm_head_sharded = false;           // true when sharded across all TP ranks

  // Cold-expert reusable GPU bounce buffer (1 expert = 3.50 MiB, only allocated when cold_experts > 0!)
  uint32_t *bounce_gu_packed = nullptr;   // [3072, 192]
  bf16 *bounce_gu_scale = nullptr;        // [3072, 12]
  uint32_t *bounce_dn_packed = nullptr;   // [1536, 192]
  bf16 *bounce_dn_scale = nullptr;        // [1536, 12]

  std::string dense_quant_label = "Q8_G32-VNNI-XMX";
  std::vector<LayerWeights> layers;

  ~CardWeights();
  void free_all();

  template <typename T>
  T *alloc_dev(size_t n) {
    // Layers load on several threads: an allocation never overlaps another one or an upload on this card.
    std::lock_guard<std::mutex> lk(upload_mu);
    T *p = static_cast<T *>(sycl::aligned_alloc_device(64, std::max<size_t>(n * sizeof(T), 64), *q));
    if (!p) throw std::runtime_error("hy41: sycl::aligned_alloc_device OOM");
    dev_allocs.push_back(p);
    vram_weights_bytes += n * sizeof(T);
    return p;
  }

  static bool want_pinned_cold_ram(const sycl::queue *q_ptr = nullptr) {
    if (const char *v = std::getenv("XEN_HY41_PIN_COLD_RAM"); v && v[0] != '\0') {
      return std::string_view(v) != "0";
    }
    // Unified-memory iGPUs (e.g. Panther Lake Arc B390) share system RAM; avoid unnecessary DMA pinning.
    if (q_ptr && q_ptr->get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu)) {
      return false;
    }
    const char *lp = std::getenv("XEN_LOW_PIN");
    const bool low_pin = (lp && lp[0] != '\0') ? (std::string_view(lp) != "0") : util::wsl_mode();
    return !low_pin;
  }

  template <typename T>
  T *alloc_host(size_t n) {
    const size_t bytes = std::max<size_t>(n * sizeof(T), 64u);
    const size_t aligned_bytes = (bytes + 63u) & ~size_t{63u};
    if (cold_ram_pinned && want_pinned_cold_ram(q)) {
      T *p = sycl::malloc_host<T>(std::max<size_t>(n, 1u), *q);
      if (p) {
        host_allocs.push_back(p);
        host_cold_expert_bytes += n * sizeof(T);
        return p;
      }
      // Graceful fallback to 64B-aligned pageable RAM if OS/driver pin limit is reached
      cold_ram_pinned = false;
    } else {
      cold_ram_pinned = false;
    }
    void *raw = std::aligned_alloc(64u, aligned_bytes);
    if (!raw) throw std::runtime_error("hy41: aligned_alloc host cold_ram OOM");
    raw_host_allocs.push_back(raw);
    host_cold_expert_bytes += n * sizeof(T);
    return static_cast<T *>(raw);
  }

  void upload_pinned(void *dst_dev, const void *src_host, size_t nbytes);
};

// Load all weights for `rank` of `tp` from checkpoint `ck` (supports both INT4-Main/ and raw src-int4/).
// `hot_experts_per_layer`: number of local experts per layer to pin in VRAM (rest go to pinned host RAM!).
void load_card_weights(const Config &cfg, const model::Checkpoint &ck,
                       int rank, int tp, int hot_experts_per_layer,
                       sycl::queue &q, CardWeights &out,
                       const Hy41HotRanker *hot_ranker = nullptr,
                       bool use_dense_i8 = true,
                       bool keep_all_host_experts = false,
                       Hy41ShardFdCache *fd_cache = nullptr);

}  // namespace xenithium::arch::hy41
