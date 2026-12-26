// Xenithium · ds41 attention kernels (SYCL, Intel Arc Pro B70 / Xe2). Compile-only so far: nothing here has run on a card.
// Each launcher takes the same argument struct as its CPU twin in src/arch/ds41/attn_args.hpp and runs the same phase code
// (src/arch/ds41/attn_core.hpp, attn_comp.hpp) as a work-group per row / group / (token, head group, split).
// Pointers are device (or shared USM) pointers. Our port on Xenithium (Niluthon, Apache-2.0).
#pragma once

#include <sycl/sycl.hpp>

#include "arch/ds41/attn_args.hpp"
#include "arch/ds41/attn_comp.hpp"
#include "arch/ds41/attn_core_fast.hpp"
#include "arch/ds41/dspark_kv_commit.hpp"

namespace xenithium::kernels::ds41 {

namespace A = xenithium::ds41::attn;

// q prep / kv prep / compressor (attn_prep.cpp)
sycl::event attn_q_rope(sycl::queue &q, const A::QRopeArgs &a);
sycl::event attn_kv_prep(sycl::queue &q, const A::KvPrepArgs &a);
sycl::event dspark_rope_table_fill(sycl::queue &q, const int64_t *pos, int t0, int n_active, const float *inv, float *cos_sin_out, int64_t row_stride = A::kRope);
sycl::event attn_kv_prep_dspark3(sycl::queue &q, const A::DsparkKvPrep3Args &a);
sycl::event attn_compress(sycl::queue &q, const A::CompressArgs &a);       // groups completing in the batch
sycl::event attn_comp_state_save(sycl::queue &q, const A::CompressArgs &a);  // after attn_compress, same args

// indexer (attn_index.cpp)
sycl::event attn_idx_key(sycl::queue &q, const A::IdxKeyArgs &a);
sycl::event attn_idx_q(sycl::queue &q, const A::IdxQArgs &a);
sycl::event attn_idx_score(sycl::queue &q, const A::IdxScoreArgs &a);       // full row, or candidate blocks when a.cblk is set
sycl::event attn_idx_block_select(sycl::queue &q, const A::BlockSelectArgs &a);
sycl::event attn_idx_select(sycl::queue &q, const A::SelectArgs &a);

// c715 (kv_fp4.cpp): bf16 compressed rows -> nvfp4 rows, fq_fp4_block's arithmetic (kv = 512-wide e4m3/16 rows, else 128-wide e8m0/32 index rows)
sycl::event attn_kv_fp4_encode(sycl::queue &q, const uint16_t *rows, int64_t n, bool kv, uint8_t *codes, uint8_t *scales);

// core attention (attn_core.cpp): part kernel (token x head group x split), then the merge
sycl::event attn_core(sycl::queue &q, const A::CoreArgs &a);
// SLM the core needs per work-group; the launcher throws when the device has less
constexpr size_t kCoreSlmBytes = sizeof(A::CoreSlm);
// c715 token split (kv_split.cpp): merge `nparts` partials per (token, head group) = the splits of every card, the same merge_item as the ccores
// (log-sum-exp over the parts, the sink once); and the global top-k of per-card indexer picks
sycl::event attn_core_merge_parts(sycl::queue &q, const A::MergePartsArgs &a);
sycl::event attn_idx_topk_merge(sycl::queue &q, const A::TopkMergeArgs &a);
// fast core (attn_core_fast.cpp, ds-22 port of the c501b harness kernel): the same CoreArgs, the same partials layout
// and the same merge; XEN_DS41_CORE_FAST default ON - the forward launches this, "0" keeps attn_core for A/B
sycl::event attn_core_fast(sycl::queue &q, const A::CoreArgs &a);
constexpr size_t kCoreFastSlmBytes = sizeof(A::FastCoreSlm);
// c733 decode core (attn_core_dec.cpp): attn_core_fast with exact fma phases and bit-exact restructurings, same CoreArgs, same output bits; var bits 1 vector scores, 2 fused max + exp,
// 4 merge with the rotation table; lb = K tile load batch (0 = old loop); default var 7 lb 4 = all. Switch XEN_DS41_ATTN_DEC
// (default OFF), see arch/ds41/attn_core_dec.hpp
sycl::event attn_core_dec(sycl::queue &q, const A::CoreArgs &a, int var = 7, int lb = 4);
// c754 DPAS split-K MLA decode attention (attn_core_mla.cpp, XEN_DS41_EXT_ATTN, default off): one 16-head TP4 slice, the same CoreArgs (ring / verify copies via win + win_tok_stride, drafter win_n, pool rows by cid / ncid),
// 16-key tiles on bf16 DPAS, partials into part_o / part_m / part_l, then a coalesced merge in merge_dec's order. attn_mla_supported(): the callers fall back to the core kernels when it is false (never throws mid-decode)
bool attn_mla_supported(const A::CoreArgs &a);
// stages: bit 1 partial, bit 2 merge (default both; the bench times them apart)
sycl::event attn_core_mla(sycl::queue &q, const A::CoreArgs &a, unsigned stages = 3);
// c733 decode-step small kernels (attn_small_dec.cpp): same arithmetic and bits as attn_idx_q / attn_idx_key / attn_compress, rope on 32 items, fma key projection
sycl::event attn_idx_q_dec(sycl::queue &q, const A::IdxQArgs &a);
sycl::event attn_idx_key_dec(sycl::queue &q, const A::IdxKeyArgs &a);
sycl::event attn_compress_dec(sycl::queue &q, const A::CompressArgs &a);
// c738: var is one of 0, 1, 3, 7 (bit 1 vector scores, bit 2 fused max + exp, bit 4 merge rotation table); lb 0 or 4; anything else throws

}  // namespace xenithium::kernels::ds41
