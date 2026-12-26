// B-Line · Hy4.1-flash Battlemage SYCL/ESIMD GPU kernels.
// All work-group sizes are strict powers of 2; all ESIMD kernel payloads are compact (<= 256 B).
#pragma once

#include <cstdint>
#include <stdexcept>
#include <sycl/sycl.hpp>

#include "xenithium/arch/hy41/hy41_moe_esimd.hpp"
#include "xenithium/arch/hy41/weights.hpp"

namespace xenithium::arch::hy41 {

using bf16 = sycl::ext::oneapi::bfloat16;

// 1) Dense BF16 linear projection: Y[rows, N] = X[rows, K] @ W[N, K]^T (+ optional bias[N]).
//    Accumulates in FP32, outputs BF16 (or FP32 when out_f32 != nullptr).
void k_bf16_linear(sycl::queue &q, int rows, int N, int K,
                   const bf16 *X, const bf16 *W, const bf16 *bias,
                   bf16 *out_bf16, float *out_f32 = nullptr);

// 1b) Dense Q8_G32 VNNI-2 hardware XMX DPAS linear projection (544 GB/s decode/verify + native XMX prefill!):
void k_q8_vnni_linear(sycl::queue &q, int rows, int N, int K,
                      const bf16 *X, const int8_t *W_i8_vnni, const bf16 *W_sc_vnni, const bf16 *bias,
                      bf16 *out_bf16, float *out_f32, bool stream_l2, bool add_to_out = false);

// 1c) SOA-16 I4_G32 / Q6_G32 / tile-banded dense linear projection (zero-mul K-loop, uc|stuc cache A/B):
void k_hy41_dense_mixed_linear(sycl::queue &q, int rows, int N, int K,
                               const bf16 *X, const LinearW &W, const bf16 *bias,
                               bf16 *out_bf16, float *out_f32 = nullptr, bool add_to_out = false);

// 1d) Fused single-launch tile-banded [router_w (Q8) ; routed_down (I4) ; shared_gu (Q6/I4)]:
void k_hy41_route_moe_in_mixed(sycl::queue &q, int rows, int n_router, int moe_hidden, int si, int K,
                               const bf16 *X, const LinearW &W_fused,
                               float *router_lg_f32, bf16 *lat_in_bf16, bf16 *moe_in_out_bf16);

// Unified dispatch for runtime Q8_G32 / I4_G32 / Q6_G32 / row-banded / K-banded / BF16 LinearW!
inline void k_linear(sycl::queue &q, int rows, int N, int K,
                     const bf16 *X, const LinearW &W, const bf16 *bias,
                     bf16 *out_bf16, float *out_f32 = nullptr, bool add_to_out = false) {
  if (W.fmt == DenseFmt::i4_g32 || W.fmt == DenseFmt::q6_g32 ||
      W.fmt == DenseFmt::row_banded || W.fmt == DenseFmt::k_banded) {
    k_hy41_dense_mixed_linear(q, rows, N, K, X, W, bias, out_bf16, out_f32, add_to_out);
  } else if (W.vnni && W.i8_w) {
    k_q8_vnni_linear(q, rows, N, K, X, W.i8_w, W.i8_sc, bias, out_bf16, out_f32, W.stream_l2, add_to_out);
  } else if (W.bf16_w != nullptr) {
    // Note: fmt is intentionally checked before vnni/bf16_w (zero-copy row_banded views leave bf16_w == nullptr).
    k_bf16_linear(q, rows, N, K, X, W.bf16_w, bias, out_bf16, out_f32);
  } else {
    throw std::invalid_argument("hy41::k_linear: null weight pointer for non-mixed LinearW");
  }
}

// 2) RMSNorm: Y[rows, H] = (X / sqrt(mean(X^2) + eps)) * (weight ? weight : 1).
//    For Engram nn.RMSNorm (PyTorch eps=None on BF16), pass eps = 7.8125e-3f (torch.finfo(bf16).eps).
void k_rmsnorm_bf16(sycl::queue &q, int rows, int H, const bf16 *X, const bf16 *weight, float eps, bf16 *Y);

// 3) Forced-FP32 4-stream identity Hyper-Connection (HYV4FlashHyperConnection):
//    streams [rows, 4, H] BF16, fn [8, 4*H] F32, base [8] F32, scale [2] F32
//    -> out_post [rows, 4] F32, out_h [rows, H] BF16
void k_ihc_pre_post(sycl::queue &q, int rows, int H,
                    const bf16 *streams, const float *fn, const float *base, const float *scale,
                    float hc_magnitude, float hc_eps, float rms_eps,
                    float *out_post, bf16 *out_h);

// Fused iHC pre_post + RMSNorm (100% bit-identical to k_ihc_pre_post + k_rmsnorm_bf16, -84 launches/tok!)
void k_ihc_pre_rmsnorm(sycl::queue &q, int rows, int H,
                       const bf16 *streams, const float *fn, const float *base, const float *scale,
                       float hc_magnitude, float hc_eps, float rms_eps,
                       const bf16 *norm_w, float *out_post, bf16 *out_norm,
                       float *part_scratch = nullptr);

// 4) iHC residual add: streams[r, s, h] = bf16(post[r, s] * float(y[r, h]) + float(streams[r, s, h]))
void k_ihc_residual_add(sycl::queue &q, int rows, int H, bf16 *streams, const bf16 *y, const float *post);

// Fused RMSNorm(x, weight, eps) + 4-stream iHC residual add into streams (1-barrier SG16 -> cuts 332 launches/step!)
void k_rmsnorm_ihc_residual_add(sycl::queue &q, int rows, int H,
                                const bf16 *x, const bf16 *weight, float eps,
                                bf16 *streams, const float *post);

// 5) Forced-FP32 HYV4FlashHyperHead collapse:
//    streams [rows, 4, H] BF16, fn [4, 4*H] F32, base [4] F32, scale [1] F32 -> out_h [rows, H] BF16
void k_ihc_head_collapse(sycl::queue &q, int rows, int H,
                         const bf16 *streams, const float *fn, const float *base, const float *scale,
                         float hc_eps, float rms_eps, bf16 *out_h);

// Fused head_collapse + final RMSNorm in ONE launch (-1 launch/step)
void k_ihc_head_collapse_rmsnorm(sycl::queue &q, int rows, int H,
                                 const bf16 *streams, const float *fn, const float *base, const float *scale,
                                 float hc_eps, float rms_eps, const bf16 *final_norm, bf16 *out_h_norm);

// 6) Engram per-head RMSNorm (16 heads x 96 dims, BF16 finfo.eps = 7.8125e-3f):
//    embs [rows, 16, 96] BF16, weights [16, 96] BF16 -> out [rows, 1536] BF16
void k_engram_head_norm(sycl::queue &q, int rows, const bf16 *embs, const bf16 *head_norms, bf16 *out_flat);

// 7) Engram 4-stream gated residual add (reads fused eng_kv_out [rows, 5, H]: 4 keys + 1 val directly!)
void k_engram_gate_add(sycl::queue &q, int rows, int H,
                       bf16 *streams, const bf16 *eng_kv_out,
                       const bf16 *norm_key, const bf16 *norm_query,
                       const bf16 *unified_pre_gamma,
                       const bf16 *per_hc_scales, const uint8_t *ple_mask);

// 7b) Fused Engram 4-stream gated residual add + next-attn iHC pre+RMSNorm (48-thread ESIMD, -8 launches/tok!)
void k_engram_gate_add_ihc(sycl::queue &q, int rows, int H,
                           bf16 *streams, const bf16 *eng_kv_out,
                           const bf16 *norm_key, const bf16 *norm_query,
                           const bf16 *unified_pre_gamma,
                           const bf16 *per_hc_scales, const uint8_t *ple_mask,
                           const float *hc_fn, const float *hc_base, const float *hc_scale,
                           float hc_magnitude, float hc_eps, float rms_eps,
                           const bf16 *norm_w, float *out_post, bf16 *out_norm);

// 8) Interleaved GLM-style M-RoPE on trailing 64 channels of Q [rows, n_heads, 256] and K_rot [rows, 64] in FP32.
void k_rope_glm_q(sycl::queue &q, int rows, int n_heads, int qk_nope, int qk_rope,
                  bf16 *q_states, const int32_t *positions, float theta);
void k_rope_glm_vec(sycl::queue &q, int rows, int rope_dim, int stride, int offset,
                    bf16 *buf, const int32_t *positions, float theta);

// 9) Split kv_a [rows, 576] -> kv_pass_norm [rows, 512] (RMSNorm) + k_rot_rope [rows, 64] (GLM RoPE)
//    and store compact 576-elem MLA KV entry into:
//      - SWA ring buffer (BF16, [slots, 512, 576]) when is_swa == true, OR
//      - Global DSA KV cache (int8 per-row or int4 g32, [slots, max_ctx, ...]) when is_swa == false.
void k_mla_kv_prepare_and_store(sycl::queue &q, int rows, int kv_rank, int qk_rope,
                                const bf16 *kv_a_raw, const bf16 *kv_a_norm_w, float rms_eps, float rope_theta,
                                const int32_t *slot_ids, const int32_t *positions,
                                bool is_swa, int swa_ring_cap, int max_ctx, int kv_mode,
                                bf16 *swa_kv_bf16,
                                int8_t *dsa_kv_i8, float *dsa_kv_s_f32,
                                uint8_t *dsa_kv_i4, uint16_t *dsa_kv_i4_s,
                                float *dfly_latent_out = nullptr,
                                const int32_t *rope_positions = nullptr);

// Fused q_a RMSNorm + kv_a RMSNorm/GLM-RoPE/KV-store in ONE single kernel launch (-42 launches/step!)
void k_mla_qa_norm_and_kv_store(sycl::queue &q, int rows, int q_lora_rank, int kv_rank, int qk_rope,
                                bf16 *qa_inplace, const bf16 *q_a_norm_w,
                                const bf16 *kv_a_raw, const bf16 *kv_a_norm_w, float rms_eps, float rope_theta,
                                const int32_t *slot_ids, const int32_t *positions,
                                bool is_swa, int swa_ring_cap, int max_ctx, int kv_mode,
                                bf16 *swa_kv_bf16,
                                int8_t *dsa_kv_i8, float *dsa_kv_s_f32,
                                uint8_t *dsa_kv_i4, uint16_t *dsa_kv_i4_s,
                                float *dfly_latent_out = nullptr,
                                const int32_t *rope_positions = nullptr,
                                const bf16 *qa_in_strided = nullptr,
                                int in_row_stride = 0,
                                const bf16 *idx_k_in_strided = nullptr,
                                bf16 *idx_k_out = nullptr);

// 9b) Fused M=1 q_a RMSNorm (register-resident, separate qa_in/qa_norm_out -> zero race!) + q_b_proj Q8_G32 + kv_a store (+ optional DSA idx_update_groups)!
//     Eliminates 54 sequential launches/tok (42 qa_norm+kv_store + 12 DSA idx_update_groups)!
void k_hy41_qb_qa_kv_idx_m1(
    sycl::queue &q, int N,
    const bf16 *qa_in, bf16 *qa_norm_out, const bf16 *q_a_norm_w,
    const int8_t *qb_i8, const bf16 *qb_sc, bool qb_stream_l2, bf16 *q_full_out,
    const bf16 *kv_a_raw, const bf16 *kv_a_norm_w, float rms_eps, float rope_theta,
    const int32_t *slot_ids, const int32_t *positions,
    bool is_swa, int swa_ring_cap, int max_ctx, int kv_mode,
    bf16 *swa_kv_bf16,
    int8_t *dsa_kv_i8, float *dsa_kv_s_f32,
    uint8_t *dsa_kv_i4, uint16_t *dsa_kv_i4_s,
    float *dfly_latent_out, const int32_t *rope_positions,
    int max_groups, const bf16 *idx_k_raw, const bf16 *idx_k_norm_w,
    const float *idx_comp_val_w, const float *idx_comp_gate_w,
    const float *idx_comp_pos_bias, const float *idx_comp_norm_w,
    bf16 *idx_tail_ring16, bf16 *idx_group_keys);

// 10) Exact MLA Attention with FP32 learnable per-head sinks (`s_aux`) and sigmoid `linear_gate`!
//     Computes for each row r (slot_ids[r], pos = positions[r]):
//       - Expands cached compressed KV latent [512] via kv_b_local [n_heads*(192+256), 512] on the fly
//         (or uses pre-absorbed Q_nope @ W_k_nope^T + Q_rot @ K_rot^T -> softmax w/ sink -> attn @ W_v^T!)
//       WAIT: Matrix-absorbed MLA is mathematically 100% IDENTICAL to expanded MLA AND avoids materializing
//       [S, n_heads, 448] KV at 1M context!!
//       Specifically:
//         q_nope_abs[r, h, 512] = q_nope[r, h, 192] @ W_uk[h, 192, 512]  (absorbed once per query token!)
//         score[r, h, t] = (q_nope_abs[r, h, :] . c_kv[t, :] + q_rot[r, h, :] . k_rot[t, :]) * (256^-0.5)
//         probs = softmax([scores, sink[h]])[..., :-1]
//         o_lat[r, h, 512] = sum_t probs[t] * c_kv[t, :]
//         o_head[r, h, 256] = o_lat[r, h, 512] @ W_uv[h, 512, 256]
//         o_gated[r, h, 256] = o_head[r, h, 256] * sigmoid(gate[r, h, 256])
//     That works identically for BOTH SWA (window=512) AND DSA (up to 1M context!) with ZERO KV expansion!
void k_mla_absorb_q(sycl::queue &q, int rows, int n_heads, int qk_nope, int qk_rope, int kv_rank, int v_dim,
                    const bf16 *q_full, const bf16 *kv_b_local, bf16 *q_abs_576,
                    bf16 *scratch_a = nullptr, bf16 *scratch_b = nullptr,
                    const int32_t *positions = nullptr, float rope_theta = 0.0f);

// Q8_G32 VNNI-2 Battlemage XMX DPAS multi-row MLA Q-absorption (+ fused GLM RoPE, rows=1..512, 0 oneDNN!)
void k_mla_absorb_q_q8(sycl::queue &q, int rows, int n_heads,
                       const bf16 *q_full, const int8_t *kv_b_uk_i8, const bf16 *kv_b_uk_sc,
                       bf16 *q_abs_576, const int32_t *positions = nullptr, float rope_theta = 0.0f);

void k_mla_attend_latent_sinks(sycl::queue &q, int rows, int n_heads, int kv_rank, int qk_rope,
                               const bf16 *q_abs_576, const float *sinks_local,
                               const int32_t *slot_ids, const int32_t *positions,
                               bool is_swa, int swa_window, int swa_ring_cap, int max_ctx, int kv_mode,
                               const bf16 *swa_kv_bf16,
                               const int8_t *dsa_kv_i8, const float *dsa_kv_s_f32,
                               const uint8_t *dsa_kv_i4, const uint16_t *dsa_kv_i4_s,
                               const int32_t *sparse_indices, int sparse_k,
                               bf16 *o_latent_512,
                               float *split_acc = nullptr, float *split_ml = nullptr,
                               const int32_t *rope_positions = nullptr,
                               const uint16_t *tree_mask = nullptr,
                               bool skip_merge = false);

// In-place ascending tree KV compaction for accepted path[0..n-1] (path[i] >= i guaranteed!)
void k_hy41_compact_tree_kv(sycl::queue &q, int slot, int base_pos, int n_accept,
                            const int32_t *path_dev,
                            bool is_swa, int swa_ring_cap, int max_ctx, int kv_mode,
                            bf16 *swa_kv_bf16,
                            int8_t *dsa_kv_i8, float *dsa_kv_s_f32,
                            uint8_t *dsa_kv_i4, uint16_t *dsa_kv_i4_s,
                            bf16 *dfly_ring_bf16 = nullptr, int dfly_ring_cap = 0);

// Single-launch batched tree KV compaction across ALL 30 SWA + 12 DSA layers (1 launch vs 42!)
void k_hy41_compact_tree_kv_all(sycl::queue &q, int slot, int base_pos, int n_accept,
                                const int32_t *path_dev,
                                int n_swa, int swa_ring_cap, bf16 *const *swa_ptrs_dev,
                                int n_dsa, int max_ctx, int kv_mode,
                                int8_t *const *dsa_i8_ptrs_dev, float *const *dsa_s_ptrs_dev,
                                uint8_t *const *dsa_i4_ptrs_dev, uint16_t *const *dsa_i4s_ptrs_dev);

// Single-launch gather of accepted rows from saved [16, 128] tree idx_k_tok into [n_accept, 128]
void k_hy41_gather_rows_bf16(sycl::queue &q, int n_accept, int cols,
                             const int32_t *path_dev, const bf16 *src, bf16 *dst);

// Single-launch batched tree-accept sparse-indexer group update across all 12 DSA layers (replaces 24 launches/card!)
struct Hy41IdxTreeLayerDesc {
  const bf16 *saved_k_tok;      // [16, 128]
  const bf16 *k_norm_w;         // [128]
  const float *comp_val_w;      // [128, 128]
  const float *comp_gate_w;     // [128, 128]
  const float *comp_pos_bias;   // [4, 128]
  const float *comp_norm_w;     // [128]
  bf16 *tail_keys_ring16;       // [slots, 16, 128]
  bf16 *group_keys_cache;       // [slots, max_groups, 128]
};
void k_hy41_idx_update_groups_tree_all(sycl::queue &q, int n_layers, int n_accept, int slot, int base_pos,
                                       int max_groups, float rms_eps, float rope_theta,
                                       const int32_t *path_dev, const Hy41IdxTreeLayerDesc *descs_dev);

// Split 4-way fused [gate ; q_a ; kv_a ; idx_k_tok] for rows > 1
void k_split4_rows_bf16(sycl::queue &q, int rows, int d0, int d1, int d2, int d3,
                        const bf16 *src, bf16 *out0, bf16 *out1, bf16 *out2, bf16 *out3);

void k_mla_project_v_and_gate(sycl::queue &q, int rows, int n_heads, int qk_nope, int kv_rank, int v_dim,
                              const bf16 *o_latent_512, const bf16 *kv_b_local, const bf16 *gate_raw,
                              bf16 *o_gated, bf16 *scratch_a = nullptr, bf16 *scratch_b = nullptr);

// Q8_G32 VNNI-2 Battlemage XMX DPAS multi-row MLA V-projection + fused sigmoid gate (rows=1..512, 0 oneDNN!)
void k_mla_project_v_and_gate_q8(sycl::queue &q, int rows, int n_heads,
                                 const bf16 *o_latent_512, const int8_t *kv_b_uv_i8, const bf16 *kv_b_uv_sc,
                                 const bf16 *gate_raw, bf16 *o_gated,
                                 const float *split_acc = nullptr, const float *split_ml = nullptr,
                                 const float *sinks_local = nullptr, int n_splits = 0, int split_stride = 16,
                                 int gate_stride = 0);

// 11) Compressed Indexer (DSA layers when pos >= index_topk = 2048):
//     Updates token_key tail & pooled FP32 group keys (every 4 tokens) and selects top-512 groups -> 2048 token indices!
// Exact HYV4FlashIndexer (96 shipped compressed_indexer.* weights across 12 DSA layers):
// 11a) Normalize token keys, compress completed 4-token groups in FP32 + trailing-64 GLM RoPE at 4*g,
//      and update 16-slot rollback-safe tail_keys ring [slots, 16, 128].
void k_idx_update_groups(
    sycl::queue &q, int rows, int max_groups,
    const bf16 *k_tok_raw, const bf16 *k_norm_w,
    const float *comp_val_w, const float *comp_gate_w, const float *comp_pos_bias, const float *comp_norm_w,
    float rms_eps, float rope_theta,
    const int32_t *slot_ids, const int32_t *positions,
    bf16 *k_tok_norm_scratch, bf16 *tail_keys_ring16, bf16 *group_keys_cache);

// 11b) Apply C14-clean trailing-64 GLM interleaved RoPE to indexer queries [rows, 16, 128].
void k_idx_rope_q_tail64(sycl::queue &q, int rows, bf16 *q_idx, const int32_t *positions, float rope_theta);

// 11c) Score all prior groups g in [0, pos>>2) across 16 heads (ReLU + weighted sum),
//      exact O(G) 2-stage radix top-511 group selection -> 2044 tokens + own causal group (2048 total).
void k_idx_score_and_select(
    sycl::queue &q, int rows, int max_ctx, int max_groups,
    const bf16 *q_idx, const float *head_w, const bf16 *group_keys_cache,
    const int32_t *slot_ids, const int32_t *positions,
    float *scores_tile_scratch, int32_t *out_indices_2048,
    int q_tile = 8);

// 11d) Opt-in verify-block sparse index reuse (--drafter-sparse-reuse 1):
//      Broadcasts anchor row-0 sorted historical top-K indices to rows 0..rows-1, unioning each
//      row with its exact local causal tail [max(0, limit_r - local_tail + 1) .. limit_r].
//      Strictly read-only on anchor_2048 (0 race), handles the 2047->2048 seam safely in-kernel.
void k_idx_broadcast_verify_reuse(
    sycl::queue &q, int rows, int max_ctx, bool is_tree,
    const int32_t *positions, const int32_t *idx_hist_pos,
    const int32_t *anchor_2048, int32_t *out_indices_2048,
    int local_tail = 32);

// 12) Sigmoid Top-K Router (512 experts, top-16, bias + norm_topk_prob * 3.998)
void k_moe_route_sigmoid(sycl::queue &q, int rows, int n_experts, int topk,
                         const float *router_logits, const float *e_bias,
                         bool norm_topk, float scaling_factor,
                         int32_t *out_idx, float *out_w);

// 12b) Zero-Host-Sync GPU MoE Worklist Builder (pure-VRAM TP=3/4 full-42L SYCL graph path!):
//      Builds up to `max_jobs` Hy41Int4BatchedJob descriptors from topk_idx/topk_w directly on GPU,
//      zero-terminating unused slots (n_tok = 0) so static SYCL graphs run all 42 layers with ZERO host sync!
void k_build_moe_jobs_gpu(sycl::queue &q, int rows, int topk, int e_begin, int hot_experts,
                          int max_jobs, const int32_t *topk_idx, const float *topk_w,
                          const uint32_t *gu_packed_dev, const bf16 *gu_scale_dev,
                          const uint32_t *dn_packed_dev, const bf16 *dn_scale_dev,
                          int moe_hidden, int moe_inter, Hy41Int4BatchedJob *jobs_dev,
                          int32_t *n_jobs_dev = nullptr);

// Wave 2 pure-VRAM IQ / mixed-(gu_fmt, dn_fmt) zero-sync GPU worklist builder (canonical ascending job_exp sort!).
void k_build_moe_mixed_jobs_gpu(sycl::queue &q, int rows, int topk, int e_begin, int hot_experts,
                                int max_jobs, const int32_t *topk_idx, const float *topk_w,
                                const uint16_t *gu_iq_soa16_dev, size_t gu_iq_expert_u16,
                                const uint16_t *dn_iq_soa16_dev, size_t dn_iq_expert_u16,
                                const uint32_t *gu_packed_dev, const bf16 *gu_scale_dev,
                                const uint32_t *dn_packed_dev, const bf16 *dn_scale_dev,
                                int moe_hidden, int moe_inter,
                                Hy41IqBatchedJob *iq_jobs_dev,
                                Hy41Int4BatchedJob *int4_jobs_dev,
                                int32_t *n_jobs_dev = nullptr);

// Fused row-split helpers for rows > 1 on concatenated W_qkvg & W_moe_in (rows == 1 uses zero-copy offsets!)
void k_split3_rows_bf16(sycl::queue &q, int rows, int d0, int d1, int d2,
                        const bf16 *src, bf16 *out0, bf16 *out1, bf16 *out2);
void k_split_moe_in_silu_bf16(sycl::queue &q, int rows, int moe_hidden, int si,
                              const bf16 *src, bf16 *lat_out, bf16 *shared_act_out,
                              int shared_out_stride = 0, int shared_out_offset = 0);

// Fused [router_w (512) ; moe_in_proj (1536 + 2*si)] single-launch Q8_G32 VNNI XMX GEMV (-41 launches/step!).
// Writes FP32 router_lg [rows, n_router], BF16 lat_in [rows, moe_hidden] (if non-null), and BF16 moe_in_out.
void k_hy41_route_moe_in_q8(sycl::queue &q, int rows, int n_router, int moe_hidden, int si, int K,
                            const bf16 *X, const LinearW &W_fused,
                            const LinearW &W_router, const LinearW &W_moe_in,
                            float *router_lg_f32, bf16 *lat_in_bf16, bf16 *moe_in_out_bf16);

// Fused 1-WG ESIMD top-16 router + canonical ascending-loc_e cross-row expert-dedup job builder
// (build_expert_bins) + shared_act SiLU*Up + optional lat_in extract! Replaces 3 kernels & kills serial single_task!
void k_hy41_route_bin_silu_fused(
    sycl::queue &q, int rows, int topk, int e_begin, int hot_experts, int max_jobs,
    const float *router_logits, const float *e_bias, bool norm_topk, float scaling_factor,
    const bf16 *moe_in_out, int moe_hidden, int si,
    bf16 *lat_in_out, bf16 *moe_post_in,
    int32_t *out_idx, float *out_w,
    bool layer_has_iq, bool need_int4,
    const uint16_t *gu_iq_soa16_dev, size_t gu_iq_expert_u16,
    const uint16_t *dn_iq_soa16_dev, size_t dn_iq_expert_u16,
    const uint32_t *gu_packed_dev, const bf16 *gu_scale_dev,
    const uint32_t *dn_packed_dev, const bf16 *dn_scale_dev,
    int moe_inter, Hy41Int4BatchedJob *jobs_dev, Hy41IqBatchedJob *iq_jobs_dev,
    int32_t *n_jobs_dev);

// 13) ESIMD Vectorized Symmetric Offset-8 INT4-g128 LatentMoE Expert Kernel:
//     Computes for one active expert `e` over `n_tok` routed tokens:
//       gu[t, 0..3071] = lat_in[tok_pos[t]] @ gate_up_int4^T
//       act[t, 0..1535] = silu(min(g, swiglu_limit)) * clamp(u, -swiglu_limit, swiglu_limit)
//       lat_out[tok_pos[t]] += (act[t] @ down_int4^T) * topk_w[t]
//     Compact ESIMD payload (<= 160 B)! Works on both VRAM-resident and bounce-buffered cold experts!
void k_latent_moe_expert_int4_esimd(sycl::queue &q, int n_tok, int moe_hidden, int moe_inter,
                                    const bf16 *lat_in, const int32_t *tok_pos, const float *tok_w,
                                    const uint32_t *gu_packed, const bf16 *gu_scale,
                                    const uint32_t *dn_packed, const bf16 *dn_scale,
                                    float swiglu_limit, bf16 *act_scratch, float *lat_out_f32);

// XMX oneDNN prefill path for a single hot INT4-g128 LatentMoE expert (nt >= 8 during prefill rows >= 32).
// Reuses caller's mlp_gate / mlp_up scratch (each >= mr * 12288 bf16 -> ZERO extra VRAM!).
void k_hy41_moe_int4_prefill_xmx(sycl::queue &q, int n_tok, int moe_hidden, int moe_inter,
                                 const bf16 *lat_in, const int32_t *tok_pos, const float *tok_w,
                                 const uint32_t *gu_packed, const bf16 *gu_scale,
                                 const uint32_t *dn_packed, const bf16 *dn_scale,
                                 float swiglu_limit, bf16 *scratch_a, bf16 *scratch_b,
                                 float *lat_out_f32, bool soa16 = false);

// 14) Shared / Dense MLP helpers & Combine Norm:
void k_silu_mul_bf16(sycl::queue &q, int n, const bf16 *gate, const bf16 *up, bf16 *out);
void k_add_bf16(sycl::queue &q, int n, const bf16 *a, const bf16 *b, bf16 *out);
sycl::event k_add_f32_into_f32(sycl::queue &q, int n, const float *src, float *dst);
void k_f32_to_bf16(sycl::queue &q, int n, const float *in, bf16 *out);
void k_f32_to_bf16_strided(sycl::queue &q, int rows, int cols, const float *in, bf16 *out, int out_stride);
void k_bf16_to_f32(sycl::queue &q, int n, const bf16 *in, float *out);
void k_argmax_f32(sycl::queue &q, int rows, int vocab, const float *logits, int32_t *out_ids, float *out_vals = nullptr, int id_offset = 0);

// 15) Zero-Host-Sync Level-Zero P2P ESIMD Mailbox Collectives (TP = 2, 3, 4; <= 128 B payload, 0 spills):
//     Each rank owns a double-buffered peer-resident mailbox (allocated via Fabric::alloc_mailbox):
//       mailbox[rank] layout: [2 parity slots][tp sender slots][stride_words uint32_t]
//     where stride_words = max_elems / 2 (multiple of 32 words = 128 B aligned).
//     Must be initialized to kP2pEmptyWord (0x7f800001u) before first use.
inline constexpr uint32_t kP2pEmptyWord = 0x7f800001u;

struct P2pMailboxPtrs {
  uint32_t *mb[4] = {nullptr, nullptr, nullptr, nullptr};
  uint32_t *err_flag = nullptr;
  int rank = 0;
  int tp = 1;
  int parity = 0;         // 0 or 1 (double-buffered)
  uint32_t slot_words = 0;  // uint32 words per sender slot (>= n_elems / 2, multiple of 32)
};

// Direct P2P AllReduce of `n_elems` BF16 elements (2-hop recursive doubling on TP=4, 3-parity graph-safe!)
void k_p2p_allreduce_bf16(sycl::queue &q, const P2pMailboxPtrs &p2p, int n_elems,
                          const bf16 *local_in, bf16 *local_out);
// Quantized INT8-g32 P2P ESIMD Mailbox AllReduce (136 B / 128 elems, 2-hop recursive doubling on TP=4 -> 2.83x less PCIe bytes!)
void k_p2p_allreduce_i8(sycl::queue &q, const P2pMailboxPtrs &p2p, int n_elems,
                        const bf16 *local_in, bf16 *local_out);
// Fused WIRE_I8 2-hop P2P AllReduce + RMSNorm + iHC Residual Add (-84 launches + -84 DRAM roundtrips/step!)
struct NextIhcPreArgs {
  const float *fn = nullptr;         // [8, 4*H] F32 (nullptr = disabled)
  const float *base = nullptr;       // [8] F32
  const float *scale = nullptr;      // [2] F32
  const bf16 *norm_w = nullptr;      // [H] BF16
  float *out_post = nullptr;         // [rows, 4] F32
  bf16 *out_norm = nullptr;          // [rows, H] BF16
  float hc_magnitude = 2.0f;
  float hc_eps = 1e-6f;
};
void k_p2p_allreduce_i8_rmsnorm_ihc(sycl::queue &q, const P2pMailboxPtrs &p2p, int rows, int H,
                                    const bf16 *local_in, const bf16 *out_norm, float rms_eps,
                                    bf16 *streams, const float *hc_post,
                                    const NextIhcPreArgs *next_ihc = nullptr);
// TP=1 single-launch 48-thread/row ESIMD fused RMSNorm + 4-stream iHC residual add + next-stage iHC pre+RMSNorm
// (eliminates 158 launches/step + 30.3 MiB/step streams re-reads; uses L2-cached .st.ca hc_fn for rows > 1!)
void k_tp1_rmsnorm_ihc_res_next_pre(sycl::queue &q, int rows, int H,
                                    const bf16 *x, const bf16 *out_norm, float rms_eps,
                                    bf16 *streams, const float *hc_post,
                                    const NextIhcPreArgs &next_ihc);
void k_p2p_allreduce_f32_to_bf16(sycl::queue &q, const P2pMailboxPtrs &p2p, int n_elems,
                                 const float *local_in_f32, bf16 *local_out_bf16);
void k_p2p_broadcast_bf16(sycl::queue &q, const P2pMailboxPtrs &p2p, int n_elems,
                          const bf16 *root_in, bf16 *local_out);

}  // namespace xenithium::arch::hy41
