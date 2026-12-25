// B-Line · Native SYCL/ESIMD Battlemage (Xe2 BMG-G31) kernels for inclusionAI/Ling-3.3-flash.
#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>

#include "xenithium/arch/ling33/pack_loader.hpp"

namespace xenithium::arch::ling33 {

using bf16 = sycl::ext::oneapi::bfloat16;

// Pre-expanded BF16 GGML IQ lookup tables resident on device USM (tiny: ~30 KiB total).
struct Ling33IqTablesDev {
  uint64_t *iq3s_bf16 = nullptr;    // [512]   x 4 bf16
  uint64_t *iq2s_bf16 = nullptr;    // [2048]  x 4 bf16 (1024 entries x 8 bf16)
  uint64_t *iq2xs_bf16 = nullptr;   // [1024]  x 4 bf16 (512 entries x 8 bf16)
  uint64_t *iq2xxs_bf16 = nullptr;  // [512]   x 4 bf16 (256 entries x 8 bf16)
  uint8_t *ksigns_128 = nullptr;    // [256]   (first 128 valid)
};

Ling33IqTablesDev upload_ling33_iq_tables(sycl::queue &q);
void free_ling33_iq_tables(sycl::queue &q, Ling33IqTablesDev &t);

// Device check: enables L1-streaming / L2-uncached (.st.uc) ONLY on discrete GPUs (never iGPUs!).
bool ling33_allow_stream_l2(const sycl::queue &q, bool request_stream);

// Fused optional residual add (res != nullptr: x_inout += res) + FP32 RMSNorm -> bf16 out.
sycl::event k_ling33_rmsnorm_bf16(sycl::queue &q, int rows, int hidden,
                                  bf16 *x_inout, const bf16 *res_add,
                                  const float *weight, bf16 *out, float eps);

// Fused KDA decode step for [rows, n_heads=64, head_dim=128]:
//   conv1d(k=4)+silu -> L2-norm q/k -> kda_safe_gate(-5.0*sigmoid(exp(A_log)*(f+dt_bias)))
//   -> O(1) FP32 recurrent state S[slots, 64, 128, 128] -> FusedRMSNormGated(128, sigmoid).
sycl::event k_ling33_kda_step_esimd(
    sycl::queue &q, int rows, const int32_t *slots_dev,
    int n_heads, int head_dim, int conv_k, bool dt_per_head,
    const bf16 *q_raw, const bf16 *k_raw, const bf16 *v_raw,
    const bf16 *f_raw, const float *b_raw, const bf16 *g_raw,
    const float *q_conv_w, const float *k_conv_w, const float *v_conv_w,
    const float *a_log, const float *dt_bias, const float *o_norm_w,
    float *q_conv_state, float *k_conv_state, float *v_conv_state,
    float *rec_state, bf16 *out_bf16,
    float lower_bound, float eps);

// CSA MLA absorbed query prep: splits q_b_out [rows, nh, 128+64] -> q_absorbed = q_nope @ w_kc [rows, nh, 512] + q_pe [rows, nh, 64].
sycl::event k_ling33_csa_q_absorb_esimd(
    sycl::queue &q, int rows, int n_heads, int qk_nope, int qk_rope, int kv_lora,
    const bf16 *q_b_out, const bf16 *w_kc,
    bf16 *q_absorbed_out, bf16 *q_pe_out);

// CSA MLA value expand: ctx_v [rows, nh, 128] = ctx_latent [rows, nh, 512] @ w_vc [nh, 512, 128].
sycl::event k_ling33_csa_v_expand_esimd(
    sycl::queue &q, int rows, int n_heads, int kv_lora, int v_head,
    const bf16 *ctx_latent, const bf16 *w_vc,
    bf16 *ctx_v_out);

// Fused CSA MLA decode step (exact host-FP64 interleaved RoPE cos/sin tables, int8/int4 latent KV cache [slots, max_ctx, 576],
// online FlashAttention decode across [0..pos], and head-wise g_proj sigmoid gate).
sycl::event k_ling33_csa_mla_step_esimd(
    sycl::queue &q, int rows, const int32_t *slots_dev, const int32_t *pos_dev,
    int max_ctx, int n_heads, int kv_lora_rank, int qk_rope_dim,
    const bf16 *q_absorbed,   // [rows, n_heads, kv_lora_rank]
    const bf16 *q_pe_in,      // [rows, n_heads, qk_rope_dim]
    const bf16 *kv_latent_in, // [rows, kv_lora_rank]
    const bf16 *k_pe_in,      // [rows, qk_rope_dim]
    const bf16 *g_gate_in,    // [rows, n_heads] (per-head scalar gate before sigmoid; nullptr = no gate)
    const float *rope_cos,    // [rows, qk_rope_dim / 2] (IEEE FP64-exact precomputed cos)
    const float *rope_sin,    // [rows, qk_rope_dim / 2] (IEEE FP64-exact precomputed sin)
    int8_t *kv_cache_i8,      // [slots, max_ctx, kv_lora_rank + qk_rope_dim] (int8; int4 packs 2 nibbles/byte)
    uint16_t *kv_scale_f16,   // [slots, max_ctx] fp16 per-token latent scale
    bool kv_int4,
    float attn_scale,
    bf16 *ctx_latent_out);    // [rows, n_heads, kv_lora_rank]

// On-device FP32 noaux_tc MoE router (512 experts, 8 groups, top-2 group score, top-4 groups, top-8 experts).
sycl::event k_ling33_route_noaux_tc_esimd(
    sycl::queue &q, int rows, int n_experts, int n_groups, int topk_group, int topk,
    bool norm_topk_prob, float routed_scaling_factor,
    const bf16 *router_logits, const float *expert_bias,
    int32_t *topk_ids_out, float *topk_w_out);

// Clamped SwiGLU: silu(min(g, limit)) * clamp(u, -limit, limit).
sycl::event k_ling33_swiglu_clamped_bf16(
    sycl::queue &q, int rows, int inter_dim,
    const bf16 *gate_up, bf16 *act_out, float limit);

// Symmetric per-row INT8 dense GEMV / small-M matmul.
// stream_l2=true dispatches .st.uc on discrete BMG (guarded off on iGPU); pass stream_l2=false for lm_head!
sycl::event k_ling33_dense_q8_gemv_esimd(
    sycl::queue &q, int rows, int out_dim, int in_dim,
    const bf16 *x_in, const int8_t *w_q8, const float *w_scale,
    bf16 *y_out, bool add_to_out, bool stream_l2);

// SOA-16 INT4-g128 routed MoE expert matmul (gate_up + fused swiglu_clamped, then down + weighted accumulate).
// Supports optional pinned-host cold experts (`cold_*`, indexed [hot_count .. expert_count)) over USM PCIe!
sycl::event k_ling33_moe_int4_g128_esimd(
    sycl::queue &q, int rows, int topk, int hidden, int moe_inter,
    int expert_begin, int hot_count, int total_count,
    const bf16 *x_in, const int32_t *topk_ids, const float *topk_w,
    const uint32_t *gu_pk_soa16, const uint16_t *gu_sc_soa16,
    const uint32_t *dn_pk_soa16, const uint16_t *dn_sc_soa16,
    const uint32_t *cold_gu_pk_host, const uint16_t *cold_gu_sc_host,
    const uint32_t *cold_dn_pk_host, const uint16_t *cold_dn_sc_host,
    bf16 *act_scratch, float *out_f32_accum, float swiglu_limit, int hadamard_block = 0);

// SOA-16 IQ3_S / IQ2_S / IQ2_XS / IQ2_XXS routed MoE expert matmul (128-GRF zero-spill ESIMD).
// Supports optional pinned-host cold experts (`cold_*`, indexed [hot_count .. total_count)) over USM PCIe!
sycl::event k_ling33_moe_iq_esimd(
    sycl::queue &q, Ling33ExpertFmt fmt, int rows, int topk, int hidden, int moe_inter,
    int expert_begin, int hot_count, int total_count,
    const bf16 *x_in, const int32_t *topk_ids, const float *topk_w,
    const uint16_t *gu_iq_soa16, const uint16_t *dn_iq_soa16,
    const uint16_t *cold_gu_iq_host, const uint16_t *cold_dn_iq_host,
    const Ling33IqTablesDev &tables,
    bf16 *act_scratch, float *out_f32_accum, float swiglu_limit, int hadamard_block = 0);

// Multi-token Chunked KDA Prefill for one slot (`n_tok` consecutive tokens in ONE kernel launch per layer!).
sycl::event k_ling33_kda_prefill_esimd(
    sycl::queue &q, int slot, int n_tok,
    int n_heads, int head_dim, int conv_k, bool dt_per_head,
    const bf16 *q_raw, const bf16 *k_raw, const bf16 *v_raw,
    const bf16 *f_raw, const float *b_raw, const bf16 *g_raw,
    const float *q_conv_w, const float *k_conv_w, const float *v_conv_w,
    const float *a_log, const float *dt_bias, const float *o_norm_w,
    float *q_conv_state, float *k_conv_state, float *v_conv_state,
    float *rec_state, bf16 *out_bf16,
    float lower_bound, float eps);

// Multi-token Batched CSA MLA Prefill for one slot (`n_tok` consecutive tokens starting at `pos0`):
//   Phase 1 (`Ling33CsaKvWritePrefillK`) writes all `n_tok` rotated latent KV rows in parallel;
//   Phase 2 (`Ling33CsaMlaPrefillK`, depends_on Phase 1) runs causal attention over [0 .. pos0 + t] for every (t, hd).
sycl::event k_ling33_csa_mla_prefill_esimd(
    sycl::queue &q, int slot, int pos0, int n_tok,
    int max_ctx, int n_heads, int kv_lora_rank, int qk_rope_dim,
    const bf16 *q_absorbed,   // [n_tok, n_heads, kv_lora_rank]
    const bf16 *q_pe_in,      // [n_tok, n_heads, qk_rope_dim]
    const bf16 *kv_latent_in, // [n_tok, kv_lora_rank]
    const bf16 *k_pe_in,      // [n_tok, qk_rope_dim]
    const bf16 *g_gate_in,    // [n_tok, n_heads]
    const float *rope_cos,    // [n_tok, qk_rope_dim / 2] (IEEE FP64-exact)
    const float *rope_sin,    // [n_tok, qk_rope_dim / 2] (IEEE FP64-exact)
    int8_t *kv_cache_i8,
    uint16_t *kv_scale_f16,
    bool kv_int4,
    float attn_scale,
    bf16 *ctx_latent_out);    // [n_tok, n_heads, kv_lora_rank]

// PR #89 Deep-Context Split-K CSA MLA Decode (kFaSplitHi = 64 splits across Xe cores + exact log-sum-exp split_merge!).
inline constexpr int kFaSplitHi = 64;

sycl::event k_ling33_csa_mla_splitk_esimd(
    sycl::queue &q, int rows, const int32_t *slots_dev, const int32_t *pos_dev,
    int max_ctx, int n_heads, int kv_lora_rank, int qk_rope_dim, int n_splits,
    const bf16 *q_absorbed, const bf16 *q_pe_in,
    const bf16 *kv_latent_in, const bf16 *k_pe_in, const bf16 *g_gate_in,
    const float *rope_cos, const float *rope_sin,
    int8_t *kv_cache_i8, uint16_t *kv_scale_f16, bool kv_int4,
    float attn_scale,
    float *d_attn_split,      // [rows, n_heads, kFaSplitHi, kv_lora_rank]
    float *part_m,            // [rows, n_heads, kFaSplitHi]
    float *part_l,            // [rows, n_heads, kFaSplitHi]
    bf16 *ctx_latent_out);    // [rows, n_heads, kv_lora_rank]

// C07: Cross-row expert-deduplicated MoE routing + bin builder (`Ling33ExpertBins` + `build_expert_bins_host` in pack_loader.hpp).
// On-device fused noaux_tc router + cross-row expert deduplication bin builder (`rows = 1..16`).
sycl::event k_ling33_route_and_bin_small(
    sycl::queue &q, int rows, int n_experts, int n_groups, int topk_group, int topk,
    int expert_begin, int total_count,
    bool norm_topk_prob, float routed_scaling_factor,
    const bf16 *router_logits, const float *expert_bias,
    int32_t *topk_ids_out, float *topk_w_out,
    Ling33ExpertBins *bins_out);

// C07: Cross-row expert-deduplicated binned INT4-g128 verify (loads each unique expert weight ONCE across all rows!).
sycl::event k_ling33_moe_verify_binned_int4_esimd(
    sycl::queue &q, int rows, int topk, int hidden, int moe_inter,
    int expert_begin, int hot_count, int total_count,
    const bf16 *x_in, const Ling33ExpertBins *bins_dev,
    const int32_t *topk_ids, const float *topk_w,
    const uint32_t *gu_pk_soa16, const uint16_t *gu_sc_soa16,
    const uint32_t *dn_pk_soa16, const uint16_t *dn_sc_soa16,
    const uint32_t *cold_gu_pk_host, const uint16_t *cold_gu_sc_host,
    const uint32_t *cold_dn_pk_host, const uint16_t *cold_dn_sc_host,
    bf16 *act_scratch, float *out_f32_accum, float swiglu_limit, int hadamard_block = 0);

// C08: KDA Speculative Verify Tape (`spec_ssm_log`, read-only on committed state!) + Single-Launch State Commit!
sycl::event k_ling33_kda_spec_tape_esimd(
    sycl::queue &q, int slot, int n_rows, const int32_t *parent_dev,
    int n_heads, int head_dim, int conv_k, bool dt_per_head,
    const bf16 *q_raw, const bf16 *k_raw, const bf16 *v_raw,
    const bf16 *f_raw, const float *b_raw, const bf16 *g_raw,
    const float *q_conv_w, const float *k_conv_w, const float *v_conv_w,
    const float *a_log, const float *dt_bias, const float *o_norm_w,
    const float *q_conv_committed, const float *k_conv_committed, const float *v_conv_committed,
    const float *rec_committed,
    float *q_conv_tape, float *k_conv_tape, float *v_conv_tape,
    float *rec_tape, bf16 *out_bf16,
    float lower_bound, float eps);

sycl::event k_ling33_kda_commit_states_esimd(
    sycl::queue &q, int slot, int win_row, int n_heads, int head_dim,
    const float *q_conv_tape, const float *k_conv_tape, const float *v_conv_tape,
    const float *rec_tape,
    float *q_conv_committed, float *k_conv_committed, float *v_conv_committed,
    float *rec_committed);

// WIRE_I8 per-32-element symmetric INT8 compression for P2P mailbox all-reduce (-46.9% PCIe bytes vs BF16).
sycl::event k_ling33_wire_i8_pack_esimd(
    sycl::queue &q, int rows, int hidden,
    const float *src_f32, int8_t *dst_q8, uint16_t *dst_sc_f16);

// Fused N-rank WIRE_I8 dequant + sum + residual add into bf16 hidden state.
sycl::event k_ling33_wire_i8_reduce_add_esimd(
    sycl::queue &q, int rows, int hidden, int n_ranks,
    const int8_t *const *peer_q8_ptrs_dev,
    const uint16_t *const *peer_sc_ptrs_dev,
    bf16 *hidden_inout);

// Direct SOA-16 BCS-streamed cold-expert slab MoE kernels (PORTING-COOKBOOK §B.7 #4, zero repack!).
// Reads active cold experts directly from VRAM `stage[buf]` via `rk_slab_slot[r * topk + k]` (-1 = skip)
// and accumulates into `out_f32_accum` (+=), preserving hot-pass output and full hadamard_block support.
sycl::event k_ling33_moe_slab_int4_esimd(
    sycl::queue &q, int rows, int topk, int hidden, int moe_inter,
    const bf16 *x_in, const int32_t *rk_slab_slot, const float *topk_w,
    const uint32_t *slab_gu_pk, const uint16_t *slab_gu_sc,
    const uint32_t *slab_dn_pk, const uint16_t *slab_dn_sc,
    bf16 *act_scratch, float *out_f32_accum, float swiglu_limit, int hadamard_block = 0);

sycl::event k_ling33_moe_slab_iq_esimd(
    sycl::queue &q, Ling33ExpertFmt fmt, int rows, int topk, int hidden, int moe_inter,
    const bf16 *x_in, const int32_t *rk_slab_slot, const float *topk_w,
    const uint16_t *slab_gu_iq, const uint16_t *slab_dn_iq,
    const Ling33IqTablesDev &tables,
    bf16 *act_scratch, float *out_f32_accum, float swiglu_limit, int hadamard_block = 0);

}  // namespace xenithium::arch::ling33
