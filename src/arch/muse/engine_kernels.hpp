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
// out[row] = embed row ids[row] dequantised from W4, no norm (the drafter's block rows read the raw table). Submits only.
sycl::event embed_rows(sycl::queue &q, const W4E &embed, const int32_t *ids, int rows, bf16 *out);
// Image rows: where vid[row] >= 0, res's row becomes row vid[row] of pool ([.][D] bf16, the image encoder's output,
// already normed as an embedding is).
sycl::event embed_overlay(sycl::queue &q, const int32_t *vid, int rows, int D, const void *pool, bf16 *res);

// out[row] = bf16(y * gain + y) (centered, 1 + w) or bf16(y * gain) (plain), y = x * rsqrt(mean(x^2) + eps).
void rmsnorm_rows(sycl::queue &q, const bf16 *x, const bf16 *gain, int n, float eps, int rows, bf16 *out, bool centered);

// res[row] = bf16(res[row] + bf16(y * gain + y)), y = bf16(o[row]) * rsqrt(mean(bf16(o)^2) + eps): the post-attention
// and post-FFN centered norms (eps 1e-8) and the residual add, in place on the bf16 residual.
void post_norm_add(sycl::queue &q, const float *o, bf16 *res, const bf16 *gain, int n, float eps, int rows);
// post_norm_add(o, res, gain, eps) then rmsnorm_rows(res, gain2, eps2, out, centered) in one launch: the same bits as the two.
void post_norm_add_norm(sycl::queue &q, const float *o, bf16 *res, const bf16 *gain, int n, float eps, int rows, const bf16 *gain2, float eps2, bf16 *out,
                        bool centered);
// keys [rows][argmax_chunks(n)]: per row and 4096-column chunk the largest fp32 logit as an order-preserving key,
// ordered(logit) << 32 | (0xFFFFFFFF - column), so the max of a row's keys is its argmax with ties to the lowest column
// (-0 == +0; a NaN is never picked). Submits only.
inline constexpr int kArgmaxChunk = 4096;
inline int argmax_chunks(int n) { return (n + kArgmaxChunk - 1) / kArgmaxChunk; }
sycl::event row_argmax(sycl::queue &q, const float *logits, int n, int rows, uint64_t *keys);
inline int32_t argmax_column(uint64_t key) { return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key)); }

// Per-head scaleless RMSNorm on Q (times qk_scale) and K, RoPE on the local layers only (half-split / NEOX), bf16
// KV cache write into the engine's GQA page layout ([pages][kv_heads][64][head_dim]): token p lives in physical page
// (p / 64) % ring_pages for a sliding layer (ring_pages > 0) or logical page p / 64 for a global layer (ring_pages = 0).
// q_in/k_in/v_in are the fp32 projection outputs; q_out bf16 [rows][heads*hd].
void qk_prep(sycl::queue &q, const float *q_in, const float *k_in, const float *v_in, bf16 *q_out, bf16 *kcache, bf16 *vcache, int rows, int64_t pos0,
             const float *inv_freq, int heads, int kv_heads, int head_dim, float qk_scale, float eps, bool rope, int ring_pages, uint64_t tree = 0);
// (tree: kernels::tree_word of a draft tree's rows, 0 = a chain: row j's K / V still go to slot pos0 + j, its rope turns
// by its position pos0 + depth(j).)
// After a tree's verify: the kept path's K / V rows to their final slots, slot pos0 + from[i] -> pos0 + i for i in
// [1, n) in order (from[i] >= i). One layer's caches in the page layout above. Submits only.
sycl::event kv_move(sycl::queue &q, bf16 *kcache, bf16 *vcache, int kv_heads, int head_dim, int ring_pages, int64_t pos0, int n, uint64_t path);

// The gated output: attn[i] = bf16(bf16(attn[i]) * bf16(sigmoid(bf16(gate[i])))) (the gqa merge's rounding points, the
// gate from the separate gate_proj fp32 output).
void gate_apply(sycl::queue &q, bf16 *attn, const float *gate, int n);

// h = bf16(silu(bf16(g)) * bf16(u)) from the fp32 [rows][2 inter] gate | up projection.
void swiglu(sycl::queue &q, const float *gu, int inter, int rows, bf16 *h);

// swiglu with the gate and the up rows in two buffers ([rows][inter] each): the same bits per element.
void swiglu2(sycl::queue &q, const float *g, const float *u, int inter, int rows, bf16 *h);
// o[i] += part[i] (fp32), n elements: the other card's share of a column-split product. Submits only.
sycl::event add_part(sycl::queue &q, float *o, const float *part, int n);
// The same with the share on a bf16 wire (it was rounded once on its card: to_bf16).
sycl::event add_part16(sycl::queue &q, float *o, const bf16 *part, int n);
// out[i] = bf16(x[i]) (round to nearest even, as every bf16 rounding here). Submits only.
sycl::event to_bf16(sycl::queue &q, const float *x, bf16 *out, int n);

// logits = cap * tanh(logits * mult / cap), in place.
void softcap(sycl::queue &q, float *logits, int n, float mult, float cap);

}  // namespace xenithium::arch::muse::gpu
