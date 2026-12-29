// Xenithium · muse arch: the B70 (SYCL) small kernels of the engine path (embedding, norms, Q/K prep, gated GQA,
// SwiGLU, softcap). The dense projections and the head are the engine's W4 ct_zp g32 XMX GEMMs (w4a16_gemm_rows /
// w4a16_gemm_pf); see engine_model.cpp.
// Changed in 2026 by nxtlvltech: new file for the GPU path (not upstream; see NOTICE, CHANGES.md).
//
// Numerics: bf16 residual stream / activations, bf16 KV, fp32 attention softmax and norms. Weights in the engine's
// W4 block layout: w = (q - z) x s per (row, 32-k group): the W4 u16? no: the W4 GEMM does (q - z) in bf16, fp32 group
// sums, one fp16 scale per group. The embedding dequant rounds each weight to bf16 once, this file's own convention
// (the embedding has no W4 GEMM).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::arch::muse::gpu {

using bf16 = sycl::ext::oneapi::bfloat16;

// One W4 ct_zp g32 matrix in the engine's block layout (load::W4Weights).
struct W4E {
  const uint8_t *w = nullptr;          // [k/128][n/16][1024]: block (g, t), byte (kp * 16 + lane) = codes k = 2kp, 2kp+1 of row t*16+lane
  const sycl::half *scales = nullptr;  // fp16 [k/32][n]
  const uint8_t *zeros = nullptr;      // uint8 [k/64][n]: low nibble = group 2h, high nibble = group 2h + 1
  int n = 0, k = 0;
};

// res[row] = weight-less RMSNorm(embed row ids[row] dequantised from W4), bf16 [rows][k].
void embed_norm(sycl::queue &q, const W4E &embed, const int32_t *ids, int rows, float eps, bf16 *res);

// out[row] = the W4 ct_zp g32 row ids[row], bf16 [rows][k], **without** the weight-less norm: the DFlash-2 drafter's
// block embedding (Meta's MuseGlimmerTextNormedEmbedding: "Dflash implem needs to embed without the norm").
// ids is pinned host memory read by the kernel (the DFlash pass's pinned block-id words).
void embed_rows(sycl::queue &q, const W4E &embed, const int32_t *ids, int rows, bf16 *out);

// out[row] = bf16(y * gain + y) (centered, 1 + w) or bf16(y * gain) (plain), y = x * rsqrt(mean(x^2) + eps).
void rmsnorm_rows(sycl::queue &q, const bf16 *x, const bf16 *gain, int n, float eps, int rows, bf16 *out, bool centered);

// res[row] = bf16(res[row] + bf16(y * gain + y)), y = bf16(o[row]) * rsqrt(mean(bf16(o)^2) + eps): the post-attention
// and post-FFN centered norms (eps 1e-8) and the residual add, in place on the bf16 residual.
void post_norm_add(sycl::queue &q, const float *o, bf16 *res, const bf16 *gain, int n, float eps, int rows);
void post_norm_add_bf16(sycl::queue &q, const bf16 *o, bf16 *res, const bf16 *gain, int n, float eps, int rows);

// Fused post_norm_add + next rmsnorm_rows:
// updates res[row] in place (centered post_gain, post_eps) and writes xn_out[row] (pre_gain, pre_eps, pre_centered).
void post_norm_add_rmsnorm(sycl::queue &q, const float *o, bf16 *res, const bf16 *post_gain, const bf16 *pre_gain,
                           int n, float post_eps, float pre_eps, int rows, bf16 *xn_out, bool pre_centered);
void post_norm_add_rmsnorm_bf16(sycl::queue &q, const bf16 *o, bf16 *res, const bf16 *post_gain, const bf16 *pre_gain,
                                int n, float post_eps, float pre_eps, int rows, bf16 *xn_out, bool pre_centered);

// Per-head scaleless RMSNorm on Q (times qk_scale) and K, RoPE on the local layers only (half-split / NEOX), bf16
// KV cache write into the engine's GQA page layout ([pages][kv_heads][64][head_dim]): token p of slot s lives in
// physical page s * slot_pages + ((p / 64) % ring_pages) for a sliding layer (ring_pages > 0) or s * slot_pages + p / 64
// for a global layer (ring_pages = 0). When row_pos != nullptr, per-row slot/pos/rope_pos are read from device arrays
// row_slots[row] (or slot_id if null), row_pos[row], row_rope_pos[row] (or row_pos[row] if null).
// q_in/k_in/v_in are the fp32 projection outputs (with optional row strides ld_q/ld_k/ld_v); q_out bf16 [rows][heads*hd].
// TP2 row-split: a peer's KV cache (peer-accessible) may be given too; the row's K and V are written into both.
void qk_prep(sycl::queue &q, const float *q_in, const float *k_in, const float *v_in, bf16 *q_out, bf16 *kcache, bf16 *vcache, int rows, int64_t pos0,
             const float *inv_freq, int heads, int kv_heads, int head_dim, float qk_scale, float eps, bool rope, int ring_pages,
             bf16 *kcache_peer = nullptr, bf16 *vcache_peer = nullptr,
             const int32_t *pos_word = nullptr, const int32_t *tree_depths = nullptr,
             int ld_q = 0, int ld_k = 0, int ld_v = 0,
             int slot_id = 0, int slot_pages = 0,
             const int32_t *row_slots = nullptr, const int32_t *row_pos = nullptr, const int32_t *row_rope_pos = nullptr,
             const int32_t *page_table = nullptr);

// The same prep with an int8 KV cache (QsaKv::i8 of gqa_fa): K / V codes int8 [pages][kv_heads][64][head_dim] with one
// fp32 scale per (page, kv head, token) in kscale / vscale [pages][kv_heads][64] (s = amax / 127, rne, clamped to
// +-127, over the bf16-rounded 128-dim head vector). The q / k arithmetic is qk_prep's; only the cache write differs.
void qk_prep_i8(sycl::queue &q, const float *q_in, const float *k_in, const float *v_in, bf16 *q_out, int8_t *kcache, int8_t *vcache,
                float *kscale, float *vscale, int rows, int64_t pos0, const float *inv_freq, int heads, int kv_heads, int head_dim,
                float qk_scale, float eps, bool rope, int ring_pages,
                const int32_t *pos_word = nullptr, const int32_t *tree_depths = nullptr,
                int ld_q = 0, int ld_k = 0, int ld_v = 0,
                int slot_id = 0, int slot_pages = 0,
                const int32_t *row_slots = nullptr, const int32_t *row_pos = nullptr, const int32_t *row_rope_pos = nullptr,
                const int32_t *page_table = nullptr);
void qk_prep_i8(sycl::queue &q, const bf16 *q_in, const bf16 *k_in, const bf16 *v_in, bf16 *q_out, int8_t *kcache, int8_t *vcache,
                float *kscale, float *vscale, int rows, int64_t pos0, const float *inv_freq, int heads, int kv_heads, int head_dim,
                float qk_scale, float eps, bool rope, int ring_pages,
                const int32_t *pos_word = nullptr, const int32_t *tree_depths = nullptr,
                int ld_q = 0, int ld_k = 0, int ld_v = 0,
                int slot_id = 0, int slot_pages = 0,
                const int32_t *row_slots = nullptr, const int32_t *row_pos = nullptr, const int32_t *row_rope_pos = nullptr,
                const int32_t *page_table = nullptr);

// Same prep with an int4 KV cache (QsaKv::i4 of gqa_fa): randomized Hadamard rotation (1/sqrt(128)) * H_128 * diag(s)
// on Q, K, and V, then per-64-dim asymmetric int4 [0..15] packed uint8 [pages][kv_heads][64][64] + packed (bf16 s, bf16 z)
// uint32 [pages][kv_heads][64][2]. 72 B / token-head (4.5 bits/elem). head_dim must be 128.
void qk_prep_i4(sycl::queue &q, const float *q_in, const float *k_in, const float *v_in, bf16 *q_out, uint8_t *kcache, uint8_t *vcache,
                uint32_t *kscale, uint32_t *vscale, int rows, int64_t pos0, const float *inv_freq, int heads, int kv_heads, int head_dim,
                float qk_scale, float eps, bool rope, int ring_pages,
                const int32_t *pos_word = nullptr, const int32_t *tree_depths = nullptr,
                int ld_q = 0, int ld_k = 0, int ld_v = 0,
                int slot_id = 0, int slot_pages = 0,
                const int32_t *row_slots = nullptr, const int32_t *row_pos = nullptr, const int32_t *row_rope_pos = nullptr,
                const int32_t *page_table = nullptr);
void qk_prep_i4(sycl::queue &q, const bf16 *q_in, const bf16 *k_in, const bf16 *v_in, bf16 *q_out, uint8_t *kcache, uint8_t *vcache,
                uint32_t *kscale, uint32_t *vscale, int rows, int64_t pos0, const float *inv_freq, int heads, int kv_heads, int head_dim,
                float qk_scale, float eps, bool rope, int ring_pages,
                const int32_t *pos_word = nullptr, const int32_t *tree_depths = nullptr,
                int ld_q = 0, int ld_k = 0, int ld_v = 0,
                int slot_id = 0, int slot_pages = 0,
                const int32_t *row_slots = nullptr, const int32_t *row_pos = nullptr, const int32_t *row_rope_pos = nullptr,
                const int32_t *page_table = nullptr);

// Compact accepted draft-tree KV rows from physical slots pos0 + path_d[r] into contiguous pos0 + r (r = 0..keep-1).
// path_d must be strictly increasing (r <= path_d[r]), so sequential forward copy per kv_head is race-free.
void kv_compact_bf16(sycl::queue &q, bf16 *kcache, bf16 *vcache, int kv_heads, int head_dim, int ring_pages,
                     int64_t pos0, const int32_t *path_d, int keep, int slot_id = 0, int slot_pages = 0,
                     const int32_t *page_table = nullptr);
void kv_compact_i8(sycl::queue &q, int8_t *kcache, int8_t *vcache, float *kscale, float *vscale,
                   int kv_heads, int head_dim, int ring_pages, int64_t pos0, const int32_t *path_d, int keep,
                   int slot_id = 0, int slot_pages = 0, const int32_t *page_table = nullptr);
void kv_compact_i4(sycl::queue &q, uint8_t *kcache, uint8_t *vcache, uint32_t *kscale, uint32_t *vscale,
                   int kv_heads, int head_dim, int ring_pages, int64_t pos0, const int32_t *path_d, int keep,
                   int slot_id = 0, int slot_pages = 0, const int32_t *page_table = nullptr);
// kv_compact_i4 / kv_compact_i8 (head_dim 128) for every layer in one launch (tab: device-readable, one entry per layer).
struct KvCompactLayer {
  uint8_t *k, *v;
  uint32_t *ks, *vs;
  int32_t ring_pages, slot_pages;
  const int32_t *page_table = nullptr;
};
void kv_compact_i4_layers(sycl::queue &q, const KvCompactLayer *tab, int layers, int kv_heads, int64_t pos0, const int32_t *path_d, int keep, int slot_id);
void kv_compact_i8_layers(sycl::queue &q, const KvCompactLayer *tab, int layers, int kv_heads, int64_t pos0, const int32_t *path_d, int keep, int slot_id);

// XEN_MUSE_FAST_HELPERS=1: the ESIMD forms of qk_prep_i4, the unrotating gate and swiglu (off by default)
bool fast_helpers();
// The fast gate into row sums of its own (rs_bf16 may be a buffer the matmul before it still needs).
void gate_unrot_fast_f32(sycl::queue &q, const bf16 *attn, const float *gate, int rows, int cols, int ld_gate, int8_t *aq, float *sa, bf16 *rs_bf16);

// The gated output: attn[i] = bf16(bf16(attn[i]) * bf16(sigmoid(bf16(gate[i])))) (the gqa merge's rounding points, the
// gate from the separate gate_proj fp32 output).
void gate_apply(sycl::queue &q, bf16 *attn, const float *gate, int n);
void gate_apply_strided(sycl::queue &q, bf16 *attn, const float *gate, int rows, int cols, int ld_gate);
void gate_apply_strided_qat_prequant(sycl::queue &q, const bf16 *attn, const float *gate, int rows, int cols, int ld_gate,
                                     int8_t *aq, float *sa, bf16 *rs_bf16);
void gate_apply_strided_qat_prequant(sycl::queue &q, const bf16 *attn, const bf16 *gate, int rows, int cols, int ld_gate,
                                     int8_t *aq, float *sa, bf16 *rs_bf16);

// Unrotate Hadamard-rotated V attention output ((1/sqrt(128)) * D * H_128 * attn) per 128-dim head and apply sigmoid gate.
void gate_apply_unrot128_strided(sycl::queue &q, bf16 *attn, const float *gate, int rows, int cols, int ld_gate);
// Fused unrotate + sigmoid gate + QAT g256 int8 activation prequantization (2 x 128-dim heads per 256-elem QAT group).
void gate_apply_unrot128_strided_qat_prequant(sycl::queue &q, const bf16 *attn, const float *gate, int rows, int cols, int ld_gate,
                                              int8_t *aq, float *sa, bf16 *rs_bf16);
void gate_apply_unrot128_strided_qat_prequant(sycl::queue &q, const bf16 *attn, const bf16 *gate, int rows, int cols, int ld_gate,
                                              int8_t *aq, float *sa, bf16 *rs_bf16);

// out[r] = argmax_j logits[r][j], the lowest index on ties (std::max_element's pick); logits fp32 [rows][n].
void argmax_rows(sycl::queue &q, const float *logits, int rows, int n, int32_t *out);

// Same argmax per row, also writing the winning value to out_val[r] (for TP2 split-vocab merge).
void argmax_val_rows(sycl::queue &q, const float *logits, int rows, int n, int32_t *out_idx, float *out_val);

// h = bf16(silu(bf16(g)) * bf16(u)) from the fp32 [rows][2 inter] gate | up projection.
void swiglu(sycl::queue &q, const float *gu, int inter, int rows, bf16 *h);
void swiglu_qat_prequant(sycl::queue &q, const float *gu, int inter, int rows, int8_t *aq, float *sa, bf16 *rs_bf16);
void swiglu_qat_prequant(sycl::queue &q, const bf16 *gu, int inter, int rows, int8_t *aq, float *sa, bf16 *rs_bf16);
// The same with the QAT g256 correction of the gate | up matmul added first (XEN_MUSE_QAT_CORR_FUSE): gu holds the main
// s8 x s4 product only; g, u += sum_i rs_in[r][i] corr[i][col] (fp32, i ascending over ng_in_pad), rs_in [rows][ng_in_pad],
// corr [ng_in_pad][2 inter] (onednn_qat_g256_repack's). rs_in must not alias rs_bf16.
void swiglu_qat_prequant_corr(sycl::queue &q, const float *gu, int inter, int rows, const bf16 *rs_in, int ng_in_pad, const bf16 *corr,
                              int8_t *aq, float *sa, bf16 *rs_bf16);

// dst[i] = float(src[i]): the two-card sum's bf16 output back to fp32 for post_norm_add (TP2).
void bf16_to_f32(sycl::queue &q, const bf16 *src, float *dst, size_t n);

// logits = cap * tanh(logits * mult / cap), in place.
void softcap(sycl::queue &q, float *logits, int n, float mult, float cap);
// Fused vectorized softcap + per-row argmax (writes softcapped logits in-place, out_idx[r], and optional out_val[r]).
void softcap_argmax_rows(sycl::queue &q, float *logits, int rows, int n, float mult, float cap, int32_t *out_idx, float *out_val = nullptr);

}  // namespace xenithium::arch::muse::gpu
