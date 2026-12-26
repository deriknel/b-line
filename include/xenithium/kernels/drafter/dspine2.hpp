// B-Line v1.5.7 · DSpine2 Battlemage SYCL/ESIMD kernel family declarations.
//
// All kernels compile at 128 GRF (0 spills, every payload <= 512 B) with explicit
// ext_oneapi_is_integrated_gpu guards on every .st.uc cache-hint load and ZERO
// native::sin / native::cos calls.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::kernels::dspine2 {

using bf16 = sycl::ext::oneapi::bfloat16;

// --- Entry & Sub-layer Conv (entry_conv_esimd.cpp) ---
sycl::event entry_aux_dual_norm(sycl::queue &q,
                                const bf16 *h_in,
                                const bf16 *aux_in,
                                const float *h_norm_w,
                                const float *aux_norm_w,
                                float *h_out,
                                float *aux_out,
                                int rows,
                                int hidden,
                                int d_sp,
                                float eps);

sycl::event slot_init_ctx0(sycl::queue &q,
                           bf16 *h_prev,
                           bf16 *aux_prev,
                           bf16 *gdn_bnd,
                           int32_t *gdn_bnd_valid,
                           int hidden,
                           int d_sp,
                           int num_gdn);

sycl::event conv2_prep_steer(sycl::queue &q,
                             const float *h_in,
                             const float *q_steer,
                             const bf16 *h_prev,
                             const float *conv2_w,
                             float *out,
                             int rows,
                             int hidden,
                             int prev_valid);

sycl::event conv2_finish_norm(sycl::queue &q,
                              const float *x_in,
                              const float *norm_w,
                              float *out,
                              int rows,
                              int hidden,
                              float eps);

// --- CLSM QSA Shared-KV Reader (clsm_qsa_esimd.cpp) ---
// Precomputed full-precision FP64-derived NeoX RoPE table: rope_cos_sin[pos * head_dim + {0..half-1: cos, half..head_dim-1: sin}].
sycl::event clsm_qsa_qkv_prep(sycl::queue &q,
                              const float *q_in,
                              const float *k_in,
                              const float *q_norm_w,
                              const float *k_norm_w,
                              const float *rope_cos_sin,
                              float *q_out,
                              float *k_out,
                              int rows,
                              int num_q_heads,
                              int num_kv_heads,
                              int head_dim,
                              int32_t base_pos,
                              float eps);

sycl::event clsm_qsa_splitk_indirect(sycl::queue &q,
                                     const float *q_rot,
                                     const bf16 *k_tgt_cache,
                                     const bf16 *v_tgt_cache,
                                     const int32_t *pos_list,
                                     float *part_out,
                                     float *part_lse,
                                     int rows,
                                     int num_pos,
                                     int num_q_heads,
                                     int num_kv_heads,
                                     int head_dim,
                                     int num_splits);

sycl::event clsm_qsa_combine_blk7_sink_gate(sycl::queue &q,
                                            const float *q_rot,
                                            const float *k_blk,
                                            const float *v_blk,
                                            const float *part_out,
                                            const float *part_lse,
                                            const float *sink_logits,
                                            const float *gate_w,
                                            float *out,
                                            int rows,
                                            int num_q_heads,
                                            int num_kv_heads,
                                            int head_dim,
                                            int num_splits);

// --- CLSM GDN Reader + Eager 2L Commit (clsm_gdn_esimd.cpp) ---
// Layouts (matching Qwen4 GDN GQA in kernels/linear_attention/gdn.hpp):
//   - conv_w: [4, channels] tap-major (oldest-first: tap 0=t-3 .. tap 3=t).
//   - q_blk, k_blk: [rows, num_k_heads, head_dim] (head_dim == 128, rows in 1..7).
//   - v_blk, z_blk, out: [rows, num_v_heads, head_dim] (num_v_heads % num_k_heads == 0).
//   - S_readonly / S_inout: [num_v_heads, head_dim, head_dim] FP32.
sycl::event clsm_gdn_conv4_prep(sycl::queue &q,
                                const bf16 *bnd_x,
                                int bnd_valid,
                                const float *x_blk,
                                const float *conv_w,
                                float *y_out,
                                int rows,
                                int channels);

sycl::event clsm_gdn_state_wy7_norm(sycl::queue &q,
                                    const float *S_readonly,
                                    const float *q_blk,
                                    const float *k_blk,
                                    const float *v_blk,
                                    const float *g_blk,
                                    const float *beta_blk,
                                    const float *norm_w,
                                    const float *z_blk,
                                    float *out,
                                    int rows,
                                    int num_v_heads,
                                    int num_k_heads,
                                    int head_dim,
                                    float eps);

sycl::event clsm_gdn_gate_add(sycl::queue &q,
                              float *h_inout,
                              const float *clsm_out,
                              const float *gate_alpha,
                              int rows,
                              int hidden);

// Eager 2-layer commit kernel: replays `accept_rows` committed rows from target
// GDN pending logs into committed `S_inout` [vh, 128, 128] without touching
// speculative rows (eliminates stale-state mismatch for CLSM GDN reader).
sycl::event gdn_replay_commit_only(sycl::queue &q,
                                   float *S_inout,
                                   const float *k_log,
                                   const float *v_log,
                                   const float *g_log,
                                   const float *beta_log,
                                   int accept_rows,
                                   int num_v_heads,
                                   int num_k_heads,
                                   int head_dim);

// --- SDCB QSP-Bridge (sdcb_esimd.cpp) ---
sycl::event sdcb_gather_dot_2d(sycl::queue &q,
                               const float *query,
                               const bf16 *lm_weight,
                               const int32_t *token_ids,
                               float *logits_out,
                               int rows,
                               int num_cands,
                               int hidden,
                               float inv_temp);

sycl::event sdcb_core_dyn_softmax(sycl::queue &q,
                                  const float *logits_in,
                                  const uint8_t *dup_mask,
                                  float *probs_out,
                                  int rows,
                                  int num_cands);

sycl::event sdcb_weighted_gather_acc(sycl::queue &q,
                                     const float *probs,
                                     const int32_t *token_ids,
                                     const bf16 *embed_weight,
                                     float *e_out,
                                     int rows,
                                     int num_cands,
                                     int hidden);

sycl::event sdcb_qsp_spine7_fused(sycl::queue &q,
                                  const float *q_sp,
                                  const float *k_sp,
                                  const float *v_sp,
                                  const float *alibi_slopes,
                                  const float *aux_prev,
                                  const float *rec_gate_b,
                                  float *aux_out,
                                  int rows,
                                  int num_heads,
                                  int head_dim,
                                  int prev_valid);

sycl::event sdcb_writeback_ctx_norm(sycl::queue &q,
                                    float *h_inout,
                                    const float *wb_raw,
                                    const float *wb_norm_w,
                                    float wb_scale,
                                    int rows,
                                    int hidden,
                                    float eps);

// --- Shared Causal Tail Corrector (tail_esimd.cpp) ---
sycl::event tail_triple_norm(sycl::queue &q,
                             const float *h_in,
                             const float *e_in,
                             const float *innov_in,
                             const float *h_norm_w,
                             const float *e_norm_w,
                             const float *innov_norm_w,
                             float *cat_out,
                             int rows,
                             int hidden,
                             int use_innov,
                             float eps);

sycl::event tail_pfx_attn(sycl::queue &q,
                          const float *q_in,
                          const float *k_in,
                          const float *v_in,
                          float *out,
                          int rows,
                          int num_heads,
                          int head_dim);

sycl::event tail_cand_coupled_sample(sycl::queue &q,
                                     const float *logits_in,
                                     const int32_t *cand_ids,
                                     int32_t *top4_ids_out,
                                     float *top4_scores_out,
                                     int rows,
                                     int k_cand,
                                     uint64_t gumbel_key,
                                     uint64_t base_pos,
                                     float inv_temp,
                                     int greedy);

}  // namespace xenithium::kernels::dspine2
