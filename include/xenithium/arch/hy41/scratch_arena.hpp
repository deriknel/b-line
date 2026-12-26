// B-Line · Hy4.1-flash non-overlapping CardScratch arena planner & verifier.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace xenithium::arch::hy41 {

constexpr size_t kHy41ScratchAlign = 256u;

inline constexpr size_t hy41_align_up(size_t n, size_t align = kHy41ScratchAlign) {
  return (n + align - 1u) & ~(align - 1u);
}

inline int resolve_hy41_scratch_tile(int mr, bool alias_enabled, const char *env_name = "XEN_HY41_ATTN_TILE",
                                     int default_tile = 1024) {
  if (mr <= 0) return 0;
  if (!alias_enabled) return mr;
  int tile = default_tile;
  if (env_name) {
    if (const char *e = std::getenv(env_name); e && *e) {
      const int v = std::atoi(e);
      if (v > 0) tile = v;
    }
  }
  const int lo = std::min(mr, 512);
  tile = std::clamp(tile, lo, mr);
  if (tile >= 4) tile &= ~3;  // keep 4-token DSA indexer group boundaries clean
  return std::max(1, std::min(tile, mr));
}

struct Hy41ScratchSpan {
  size_t offset = 0;
  size_t bytes = 0;
  bool active() const { return bytes > 0; }
};

struct Hy41ScratchLayoutSpec {
  int mr = 512;
  int attn_mr = 512;
  int dense_mr = 512;
  int logits_rows = 512;
  int tp = 1;
  int max_h = 64;
  int hidden = 3072;
  int q_lora_rank = 1024;
  int qk_head_dim = 256;
  int v_head_dim = 256;
  int kv_lora_rank = 512;
  int dense_inter_local = 13824;
  int moe_hidden = 1536;
  int moe_inter = 1536;
  int shared_inter_local = 1536;
  int n_routed_experts = 512;
  int topk = 16;
  int lm_head_vpc = 120832;
  size_t pf_slot_rows = 8192;
  int max_groups = 20480;
  int idx_q_tile = 128;
  int p2p_max_rows = 512;
  int slots = 1;
  bool has_hadamard = false;
  bool has_cpu_moe = false;
  bool has_indexer = true;
  bool has_dfly = false;
  bool has_bulk_bcs = false;
  bool need_legacy_onednn_scratch = false;
  bool alias_enabled = true;
};

struct Hy41ScratchArenaPlan {
  // Phase A: Engram (L1, L11, L21, L31 before Attention)
  Hy41ScratchSpan eng_flat{};
  Hy41ScratchSpan eng_kv_out{};

  // Phase B: Attention / MLA + DSA Indexer (sub-tiled by attn_mr; attn_out spans full mr)
  Hy41ScratchSpan attn_out{};
  Hy41ScratchSpan gate_raw{};
  Hy41ScratchSpan q_a{};
  Hy41ScratchSpan kv_a{};
  Hy41ScratchSpan qkvg_out{};
  Hy41ScratchSpan q_full{};
  Hy41ScratchSpan q_abs{};
  Hy41ScratchSpan o_lat{};
  Hy41ScratchSpan mla_split_acc{};
  Hy41ScratchSpan mla_split_ml{};
  Hy41ScratchSpan o_gated{};
  Hy41ScratchSpan idx_topk_out{};
  Hy41ScratchSpan idx_q{};
  Hy41ScratchSpan idx_scores{};
  Hy41ScratchSpan idx_hw{};

  // AllReduce Bulk BCS peer staging (active only after o_proj or moe_out_proj/dense_down)
  Hy41ScratchSpan bcs_recv[2]{};

  // Phase C: Layer-0 Dense MLP (sub-tiled by dense_mr; mlp_out spans full mr)
  Hy41ScratchSpan mlp_out{};
  Hy41ScratchSpan mlp_gate{};
  Hy41ScratchSpan mlp_up{};

  // Phase D: Layer 1..41 MoE (full mr)
  Hy41ScratchSpan moe_in_out{};
  Hy41ScratchSpan moe_post_in{};
  Hy41ScratchSpan router_lg{};
  Hy41ScratchSpan topk_idx{};
  Hy41ScratchSpan topk_w{};
  Hy41ScratchSpan lat_in{};
  Hy41ScratchSpan lat_in_rot{};
  Hy41ScratchSpan lat_out_f32{};
  Hy41ScratchSpan moe_act_batch{};
  Hy41ScratchSpan moe_part_batch{};
  Hy41ScratchSpan moe_act_single{};
  Hy41ScratchSpan cpu_lat_out_dev{};
  Hy41ScratchSpan pf_tok_pos{};
  Hy41ScratchSpan pf_tok_w{};
  Hy41ScratchSpan e_tok_pos{};
  Hy41ScratchSpan e_tok_w{};

  // Phase E: Final LM Head & Sampling (runs after L41 until next forward_batch)
  Hy41ScratchSpan logits_f32{};
  Hy41ScratchSpan h_norm_f32_dev{};

  // Rare legacy opt-out scratch (only when !use_dense_i8 or XEN_HY41_MOE_PF_ONEDNN=1)
  Hy41ScratchSpan legacy_scratch_a{};
  Hy41ScratchSpan legacy_scratch_b{};

  // Phase high-water marks (bytes inside arena)
  size_t phase_engram_bytes = 0;
  size_t phase_attn_bytes = 0;
  size_t phase_bcs_bytes = 0;
  size_t phase_l0_dense_bytes = 0;
  size_t phase_moe_bytes = 0;
  size_t phase_logits_bytes = 0;

  size_t arena_bytes = 0;
  size_t persistent_bytes = 0;
  size_t total_scratch_bytes = 0;
  size_t unaliased_arena_bytes = 0;
  size_t saved_bytes = 0;
};

inline Hy41ScratchArenaPlan plan_hy41_scratch_arena(const Hy41ScratchLayoutSpec &s) {
  Hy41ScratchArenaPlan p{};
  const size_t mr = static_cast<size_t>(std::max(1, s.mr));
  const size_t am = static_cast<size_t>(std::clamp(s.attn_mr, 1, std::max(1, s.mr)));
  const size_t dm = static_cast<size_t>(std::clamp(s.dense_mr, 1, std::max(1, s.mr)));
  const size_t lgr = static_cast<size_t>(std::max(1, s.logits_rows));
  const size_t H = static_cast<size_t>(std::max(1, s.hidden));
  const size_t mh = static_cast<size_t>(std::max(1, s.max_h));
  const size_t ql = static_cast<size_t>(std::max(1, s.q_lora_rank));
  const size_t qkh = static_cast<size_t>(std::max(1, s.qk_head_dim));
  const size_t vh = static_cast<size_t>(std::max(1, s.v_head_dim));
  const size_t kvl = static_cast<size_t>(std::max(1, s.kv_lora_rank));
  const size_t di = static_cast<size_t>(std::max(1, s.dense_inter_local));
  const size_t moe_h = static_cast<size_t>(std::max(1, s.moe_hidden));
  const size_t moe_i = static_cast<size_t>(std::max(1, s.moe_inter));
  const size_t si = static_cast<size_t>(std::max(1, s.shared_inter_local));
  const size_t n_exp = static_cast<size_t>(std::max(1, s.n_routed_experts));
  const size_t topk = static_cast<size_t>(std::max(1, s.topk));
  const size_t vpc = static_cast<size_t>(std::max(0, s.lm_head_vpc));
  const size_t p2p_r = static_cast<size_t>(std::max(1, s.p2p_max_rows));
  const size_t slots = static_cast<size_t>(std::max(1, s.slots));

  auto sz = [](size_t bytes) -> size_t { return bytes == 0u ? 0u : hy41_align_up(bytes); };

  // Persistent per-step device buffers (outside arena; live across phases/layers/accept/dfly):
  //   streams, h_norm, hc_post, d_slots, d_pos, eng_embs_all[4], eng_mask, qkvg_m1,
  //   idx_k_tok + idx_k_norm (if has_indexer), dfly_lat_dev[5] + slot_h_norm_bf16 (if has_dfly),
  //   picks_dev + picks_val_dev (if vpc > 0)
  const size_t qkvg_dim = mh * vh + ql + 576u + 128u;
  size_t pers = 0;
  pers += sz(mr * 4u * H * 2u);                      // streams
  pers += sz(mr * H * 2u);                           // h_norm
  pers += sz(mr * 4u * 4u);                          // hc_post
  pers += sz(mr * 4u) + sz(mr * 4u);                 // d_slots, d_pos
  pers += 4u * sz(mr * 16u * 96u * 2u);              // eng_embs_all[0..3]
  pers += sz(mr);                                    // eng_mask
  pers += sz(qkvg_dim * 2u);                         // qkvg_m1 (dedicated 1-row fused qkvg!)
  if (s.has_indexer) {
    pers += sz(am * 128u * 2u) + sz(am * 128u * 2u); // idx_k_tok, idx_k_norm (safe for accept() fallback)
  }
  if (s.has_dfly) {
    pers += 5u * sz(mr * 576u * 4u);                 // dfly_lat_dev[0..4]
    pers += sz(slots * H * 2u);                      // slot_h_norm_bf16
  }
  if (vpc > 0u) {
    pers += sz(lgr * 4u) + sz(lgr * 4u);             // picks_dev, picks_val_dev
  }
  p.persistent_bytes = pers;

  // Compute exact byte sizes for every arena-backed buffer
  const size_t b_eng_flat = sz(mr * 1536u * 2u);
  const size_t b_eng_kv_out = sz(5u * mr * H * 2u);

  const size_t b_attn_out = sz(mr * H * 2u);
  const size_t b_gate_raw = sz(am * mh * vh * 2u);
  const size_t b_q_a = sz(am * ql * 2u);
  const size_t b_kv_a = sz(am * 576u * 2u);
  const size_t b_qkvg_out = sz(am * qkvg_dim * 2u);
  const size_t b_q_full = sz(am * mh * qkh * 2u);
  const size_t b_q_abs = sz(am * mh * 576u * 2u);
  const size_t b_o_lat = sz(am * mh * kvl * 2u);
  const size_t b_mla_split_acc = sz(mh * 256u * 512u * 4u);
  const size_t b_mla_split_ml = sz(mh * 256u * 2u * 4u);
  const size_t b_o_gated = sz(am * mh * vh * 2u);
  const size_t b_idx_topk_out = s.has_indexer ? sz(am * 2048u * 4u) : 0u;
  const size_t b_idx_q = s.has_indexer ? sz(am * 2048u * 2u) : 0u;
  const size_t b_idx_scores =
      s.has_indexer ? sz(static_cast<size_t>(std::max(1, s.idx_q_tile)) * static_cast<size_t>(std::max(1, s.max_groups)) * 4u)
                    : 0u;
  const size_t b_idx_hw = s.has_indexer ? sz(am * 16u * 4u) : 0u;

  const size_t b_bcs_recv = s.has_bulk_bcs ? sz(p2p_r * H * 2u) : 0u;

  const size_t b_mlp_out = sz(mr * H * 2u);
  const size_t b_mlp_gate = sz(dm * di * 2u);
  const size_t b_mlp_up = sz(dm * di * 2u);

  const size_t b_moe_in_out = sz(mr * (moe_h + 2u * si) * 2u);
  const size_t b_moe_post_in = sz(mr * (moe_h + si) * 2u);
  const size_t b_router_lg = sz(mr * n_exp * 4u);
  const size_t b_topk_idx = sz(mr * topk * 4u);
  const size_t b_topk_w = sz(mr * topk * 4u);
  const size_t b_lat_in = sz(mr * moe_h * 2u);
  const size_t b_lat_in_rot = s.has_hadamard ? sz(mr * moe_h * 2u) : 0u;
  const size_t b_lat_out_f32 = sz(mr * moe_h * 4u);
  const size_t b_moe_act_batch = sz(s.pf_slot_rows * moe_i * 2u);
  const size_t b_moe_part_batch = sz(s.pf_slot_rows * moe_h * 4u);
  const size_t b_moe_act_single = sz(mr * moe_i * 2u);
  const size_t b_cpu_lat_out = s.has_cpu_moe ? sz(mr * moe_h * 4u) : 0u;
  const size_t b_pf_tok_pos = sz(mr * topk * 4u);
  const size_t b_pf_tok_w = sz(mr * topk * 4u);
  const size_t b_e_tok_pos = sz(mr * 4u);
  const size_t b_e_tok_w = sz(mr * 4u);

  const size_t b_logits_f32 = (vpc > 0u) ? sz(lgr * vpc * 4u) : 0u;
  const size_t b_h_norm_f32 = sz(lgr * H * 4u);

  // Legacy oneDNN fallback scratch (only when !use_dense_i8 or XEN_HY41_MOE_PF_ONEDNN=1)
  const size_t b_legacy_each =
      s.need_legacy_onednn_scratch ? sz(std::max(mr * di, std::min<size_t>(mr, 512u) * 12288u) * 2u) : 0u;

  // Baseline unaliased sum (with mr full-row sizes for apples-to-apples savings accounting)
  const size_t unaliased_mr =
      b_eng_flat + b_eng_kv_out + b_attn_out +
      sz(mr * mh * vh * 2u) + sz(mr * ql * 2u) + sz(mr * 576u * 2u) + sz(mr * qkvg_dim * 2u) +
      sz(mr * mh * qkh * 2u) + sz(mr * mh * 576u * 2u) + sz(mr * mh * kvl * 2u) +
      b_mla_split_acc + b_mla_split_ml + sz(mr * mh * vh * 2u) +
      (s.has_indexer ? (sz(mr * 2048u * 4u) + sz(mr * 2048u * 2u) + b_idx_scores + sz(mr * 16u * 4u)) : 0u) +
      2u * b_bcs_recv + b_mlp_out + 2u * sz(mr * di * 2u) +
      b_moe_in_out + b_moe_post_in + b_router_lg + b_topk_idx + b_topk_w + b_lat_in + b_lat_in_rot +
      b_lat_out_f32 + b_moe_act_batch + b_moe_part_batch + b_moe_act_single + b_cpu_lat_out +
      b_pf_tok_pos + b_pf_tok_w + b_e_tok_pos + b_e_tok_w + b_logits_f32 + b_h_norm_f32;
  p.unaliased_arena_bytes = unaliased_mr;

  auto place = [](size_t &cur, size_t bytes) -> Hy41ScratchSpan {
    if (bytes == 0u) return Hy41ScratchSpan{0u, 0u};
    const size_t off = hy41_align_up(cur);
    cur = off + bytes;
    return Hy41ScratchSpan{off, bytes};
  };

  if (!s.alias_enabled) {
    // Unaliased mode (kill-switch XEN_HY41_SCRATCH_ALIAS=0): strictly disjoint sequential offsets
    size_t cur = 0;
    p.eng_flat = place(cur, b_eng_flat);
    p.eng_kv_out = place(cur, b_eng_kv_out);
    p.attn_out = place(cur, b_attn_out);
    p.gate_raw = place(cur, b_gate_raw);
    p.q_a = place(cur, b_q_a);
    p.kv_a = place(cur, b_kv_a);
    p.qkvg_out = place(cur, b_qkvg_out);
    p.q_full = place(cur, b_q_full);
    p.q_abs = place(cur, b_q_abs);
    p.o_lat = place(cur, b_o_lat);
    p.mla_split_acc = place(cur, b_mla_split_acc);
    p.mla_split_ml = place(cur, b_mla_split_ml);
    p.o_gated = place(cur, b_o_gated);
    p.idx_topk_out = place(cur, b_idx_topk_out);
    p.idx_q = place(cur, b_idx_q);
    p.idx_scores = place(cur, b_idx_scores);
    p.idx_hw = place(cur, b_idx_hw);
    p.bcs_recv[0] = place(cur, b_bcs_recv);
    p.bcs_recv[1] = place(cur, b_bcs_recv);
    p.mlp_out = place(cur, b_mlp_out);
    p.mlp_gate = place(cur, b_mlp_gate);
    p.mlp_up = place(cur, b_mlp_up);
    p.moe_in_out = place(cur, b_moe_in_out);
    p.moe_post_in = place(cur, b_moe_post_in);
    p.router_lg = place(cur, b_router_lg);
    p.topk_idx = place(cur, b_topk_idx);
    p.topk_w = place(cur, b_topk_w);
    p.lat_in = place(cur, b_lat_in);
    p.lat_in_rot = place(cur, b_lat_in_rot);
    p.lat_out_f32 = place(cur, b_lat_out_f32);
    p.moe_act_batch = place(cur, b_moe_act_batch);
    p.moe_part_batch = place(cur, b_moe_part_batch);
    p.moe_act_single = place(cur, b_moe_act_single);
    p.cpu_lat_out_dev = place(cur, b_cpu_lat_out);
    p.pf_tok_pos = place(cur, b_pf_tok_pos);
    p.pf_tok_w = place(cur, b_pf_tok_w);
    p.e_tok_pos = place(cur, b_e_tok_pos);
    p.e_tok_w = place(cur, b_e_tok_w);
    p.logits_f32 = place(cur, b_logits_f32);
    p.h_norm_f32_dev = place(cur, b_h_norm_f32);
    p.legacy_scratch_a = place(cur, b_legacy_each);
    p.legacy_scratch_b = place(cur, b_legacy_each);
    p.phase_engram_bytes = cur;
    p.phase_attn_bytes = cur;
    p.phase_bcs_bytes = cur;
    p.phase_l0_dense_bytes = cur;
    p.phase_moe_bytes = cur;
    p.phase_logits_bytes = cur;
    p.arena_bytes = cur;
    p.total_scratch_bytes = p.arena_bytes + p.persistent_bytes;
    p.saved_bytes = 0u;
    return p;
  }

  // ---- Aliased 5-phase arena layout (strictly non-overlapping in every live phase!) ----

  // Phase A: Engram (L1, L11, L21, L31 before Attention)
  {
    size_t cur = 0;
    p.eng_flat = place(cur, b_eng_flat);
    p.eng_kv_out = place(cur, b_eng_kv_out);
    p.phase_engram_bytes = cur;
  }

  // Phase B: Attention / MLA + DSA Indexer
  //   [0 .. b_attn_out): attn_out (spans all sub-tiles and survives into AR)
  //   [b_attn_out .. b_s1): gate_raw, q_a, kv_a (persist B1..B6)
  //   [b_s1 .. b_s2): union { qkvg_out (B1), q_abs (B3..B5), o_gated (B6..B7) }
  //   [b_s2 .. b_end): union { q_full (B2..B3),
  //                            idx_topk_out (B4..B5) + union { idx_q+idx_scores+idx_hw (B4),
  //                                                            o_lat+mla_split_acc+mla_split_ml (B5..B6) } }
  {
    size_t cur = 0;
    p.attn_out = place(cur, b_attn_out);
    const size_t b_base = cur;

    // Bulk BCS receive staging lives at b_base.. (active only during AR after MLA/L0/MoE finish)
    {
      size_t cb = b_base;
      p.bcs_recv[0] = place(cb, b_bcs_recv);
      p.bcs_recv[1] = place(cb, b_bcs_recv);
      p.phase_bcs_bytes = cb;
    }

    p.gate_raw = place(cur, b_gate_raw);
    p.q_a = place(cur, b_q_a);
    p.kv_a = place(cur, b_kv_a);
    const size_t b_s1 = cur;

    size_t c_qkvg = b_s1;
    p.qkvg_out = place(c_qkvg, b_qkvg_out);
    size_t c_qabs = b_s1;
    p.q_abs = place(c_qabs, b_q_abs);
    size_t c_ogated = b_s1;
    p.o_gated = place(c_ogated, b_o_gated);
    const size_t b_s2 = std::max({c_qkvg, c_qabs, c_ogated});

    size_t c_qfull = b_s2;
    p.q_full = place(c_qfull, b_q_full);

    size_t c_b45 = b_s2;
    p.idx_topk_out = place(c_b45, b_idx_topk_out);
    const size_t b_after_topk = c_b45;

    size_t c_idx = b_after_topk;
    p.idx_q = place(c_idx, b_idx_q);
    p.idx_scores = place(c_idx, b_idx_scores);
    p.idx_hw = place(c_idx, b_idx_hw);

    size_t c_olat = b_after_topk;
    p.o_lat = place(c_olat, b_o_lat);
    p.mla_split_acc = place(c_olat, b_mla_split_acc);
    p.mla_split_ml = place(c_olat, b_mla_split_ml);

    p.phase_attn_bytes = std::max({c_qfull, c_idx, c_olat});
  }

  // Phase C: Layer-0 Dense MLP (mlp_out shares offset 0 with attn_out; bcs_recv lives at b_base after mlp_out)
  {
    size_t cur = 0;
    p.mlp_out = place(cur, b_mlp_out);
    p.mlp_gate = place(cur, b_mlp_gate);
    p.mlp_up = place(cur, b_mlp_up);
    p.phase_l0_dense_bytes = cur;
  }

  // Phase D: Layer 1..41 MoE (mlp_out at offset 0; all MoE temporaries strictly disjoint after mlp_out)
  {
    size_t cur = p.mlp_out.offset + p.mlp_out.bytes;
    p.moe_in_out = place(cur, b_moe_in_out);
    p.moe_post_in = place(cur, b_moe_post_in);
    p.router_lg = place(cur, b_router_lg);
    p.topk_idx = place(cur, b_topk_idx);
    p.topk_w = place(cur, b_topk_w);
    p.lat_in = place(cur, b_lat_in);
    p.lat_in_rot = place(cur, b_lat_in_rot);
    p.lat_out_f32 = place(cur, b_lat_out_f32);
    p.moe_act_batch = place(cur, b_moe_act_batch);
    p.moe_part_batch = place(cur, b_moe_part_batch);
    p.moe_act_single = place(cur, b_moe_act_single);
    p.cpu_lat_out_dev = place(cur, b_cpu_lat_out);
    p.pf_tok_pos = place(cur, b_pf_tok_pos);
    p.pf_tok_w = place(cur, b_pf_tok_w);
    p.e_tok_pos = place(cur, b_e_tok_pos);
    p.e_tok_w = place(cur, b_e_tok_w);
    p.phase_moe_bytes = cur;
  }

  // Phase E: Final LM Head & Sampling (runs after L41; valid until next forward_batch)
  {
    size_t cur = 0;
    p.logits_f32 = place(cur, b_logits_f32);
    p.h_norm_f32_dev = place(cur, b_h_norm_f32);
    p.phase_logits_bytes = cur;
  }

  size_t peak = std::max({p.phase_engram_bytes, p.phase_attn_bytes, p.phase_bcs_bytes,
                          p.phase_l0_dense_bytes, p.phase_moe_bytes, p.phase_logits_bytes});

  // Rare legacy opt-out scratch placed strictly after peak so it NEVER overlaps any Attn or MoE tensor
  if (b_legacy_each > 0u) {
    p.legacy_scratch_a = place(peak, b_legacy_each);
    p.legacy_scratch_b = place(peak, b_legacy_each);
  }

  p.arena_bytes = peak;
  p.total_scratch_bytes = p.arena_bytes + p.persistent_bytes;
  p.saved_bytes = (p.unaliased_arena_bytes > p.arena_bytes) ? (p.unaliased_arena_bytes - p.arena_bytes) : 0u;
  return p;
}

inline bool verify_hy41_scratch_arena_plan(const Hy41ScratchArenaPlan &p, std::string *err = nullptr) {
  struct NamedSpan {
    const char *name;
    Hy41ScratchSpan span;
  };
  auto fail = [&](const std::string &msg) {
    if (err) *err = msg;
    return false;
  };
  auto check_group = [&](const char *phase, const std::vector<NamedSpan> &spans) -> bool {
    for (size_t i = 0; i < spans.size(); ++i) {
      const auto &a = spans[i].span;
      if (!a.active()) continue;
      if ((a.offset % kHy41ScratchAlign) != 0u) {
        return fail(std::string(phase) + ": unaligned span " + spans[i].name);
      }
      if (a.offset > p.arena_bytes || a.bytes > p.arena_bytes - a.offset) {
        return fail(std::string(phase) + ": out-of-bounds span " + spans[i].name);
      }
      for (size_t j = i + 1; j < spans.size(); ++j) {
        const auto &b = spans[j].span;
        if (!b.active()) continue;
        const size_t a_end = a.offset + a.bytes;
        const size_t b_end = b.offset + b.bytes;
        if (!(a_end <= b.offset || b_end <= a.offset)) {
          return fail(std::string(phase) + ": overlap between " + spans[i].name + " [" + std::to_string(a.offset) +
                      "," + std::to_string(a_end) + ") and " + spans[j].name + " [" + std::to_string(b.offset) + "," +
                      std::to_string(b_end) + ")");
        }
      }
    }
    return true;
  };

  if (!check_group("Engram", {{"eng_flat", p.eng_flat}, {"eng_kv_out", p.eng_kv_out}})) return false;
  if (!check_group("Attn-B1", {{"attn_out", p.attn_out}, {"gate_raw", p.gate_raw}, {"q_a", p.q_a}, {"kv_a", p.kv_a},
                               {"qkvg_out", p.qkvg_out}})) return false;
  if (!check_group("Attn-B2", {{"attn_out", p.attn_out}, {"gate_raw", p.gate_raw}, {"q_a", p.q_a}, {"kv_a", p.kv_a},
                               {"q_full", p.q_full}})) return false;
  if (!check_group("Attn-B3", {{"attn_out", p.attn_out}, {"gate_raw", p.gate_raw}, {"q_a", p.q_a}, {"q_full", p.q_full},
                               {"q_abs", p.q_abs}, {"legacy_a", p.legacy_scratch_a}, {"legacy_b", p.legacy_scratch_b}}))
    return false;
  if (!check_group("Attn-B4", {{"attn_out", p.attn_out}, {"gate_raw", p.gate_raw}, {"q_a", p.q_a}, {"q_abs", p.q_abs},
                               {"idx_topk_out", p.idx_topk_out}, {"idx_q", p.idx_q}, {"idx_scores", p.idx_scores},
                               {"idx_hw", p.idx_hw}})) return false;
  if (!check_group("Attn-B5", {{"attn_out", p.attn_out}, {"gate_raw", p.gate_raw}, {"q_abs", p.q_abs},
                               {"idx_topk_out", p.idx_topk_out}, {"o_lat", p.o_lat}, {"mla_split_acc", p.mla_split_acc},
                               {"mla_split_ml", p.mla_split_ml}})) return false;
  if (!check_group("Attn-B6", {{"attn_out", p.attn_out}, {"gate_raw", p.gate_raw}, {"o_lat", p.o_lat},
                               {"mla_split_acc", p.mla_split_acc}, {"mla_split_ml", p.mla_split_ml},
                               {"o_gated", p.o_gated}, {"legacy_a", p.legacy_scratch_a},
                               {"legacy_b", p.legacy_scratch_b}})) return false;
  if (!check_group("Attn-B7", {{"attn_out", p.attn_out}, {"o_gated", p.o_gated}})) return false;
  if (!check_group("BulkBCS-Attn", {{"attn_out", p.attn_out}, {"bcs_recv0", p.bcs_recv[0]}, {"bcs_recv1", p.bcs_recv[1]}}))
    return false;
  if (!check_group("BulkBCS-Mlp", {{"mlp_out", p.mlp_out}, {"bcs_recv0", p.bcs_recv[0]}, {"bcs_recv1", p.bcs_recv[1]}}))
    return false;
  if (!check_group("L0-Dense", {{"mlp_out", p.mlp_out}, {"mlp_gate", p.mlp_gate}, {"mlp_up", p.mlp_up}})) return false;
  if (!check_group("MoE", {{"mlp_out", p.mlp_out}, {"moe_in_out", p.moe_in_out}, {"moe_post_in", p.moe_post_in},
                           {"router_lg", p.router_lg}, {"topk_idx", p.topk_idx}, {"topk_w", p.topk_w},
                           {"lat_in", p.lat_in}, {"lat_in_rot", p.lat_in_rot}, {"lat_out_f32", p.lat_out_f32},
                           {"moe_act_batch", p.moe_act_batch}, {"moe_part_batch", p.moe_part_batch},
                           {"moe_act_single", p.moe_act_single}, {"cpu_lat_out_dev", p.cpu_lat_out_dev},
                           {"pf_tok_pos", p.pf_tok_pos}, {"pf_tok_w", p.pf_tok_w}, {"e_tok_pos", p.e_tok_pos},
                           {"e_tok_w", p.e_tok_w}, {"legacy_a", p.legacy_scratch_a},
                           {"legacy_b", p.legacy_scratch_b}})) return false;
  if (!check_group("Logits", {{"logits_f32", p.logits_f32}, {"h_norm_f32_dev", p.h_norm_f32_dev}})) return false;
  return true;
}


// Unified-memory iGPU (e.g. 64 GB Panther Lake Arc B390) vs discrete GPU memory & cache budget planner.
// Eliminates the 32 GiB hard cap on >32 GiB devices, caps iGPU GPU allocation by MemAvailable - OS headroom,
// disables W-TinyLFU host duplication on unified-memory iGPUs (prevents 70.7 GiB OOM on 64 GB laptops),
// and skips unnecessary DMA pinning for cold experts on iGPUs unless explicitly requested.

inline uint64_t parse_hy41_gib_env(const char *val, uint64_t default_gib,
                                   uint64_t min_gib = 1u, uint64_t max_gib = 1024u) noexcept {
  if (!val || !val[0]) return default_gib;
  const char *s = val;
  while (*s == ' ' || *s == '\t') ++s;
  if (*s < '0' || *s > '9') return default_gib;
  char *end = nullptr;
  unsigned long long parsed = std::strtoull(s, &end, 10);
  if (end == s) return default_gib;
  while (*end == ' ' || *end == '\t') ++end;
  if (*end != '\0') return default_gib;
  if (parsed < min_gib) return default_gib;
  uint64_t v = static_cast<uint64_t>(parsed);
  if (v > max_gib) v = max_gib;
  return v;
}

struct Hy41MemoryBudgetInput {
  size_t device_global_mem_bytes = 0;   // min global_mem_size across TP ranks (NO 32 GiB hard cap)
  size_t sysman_free_vram_bytes = 0;    // runtime Sysman free VRAM (0 if unavailable)
  uint64_t host_mem_avail_bytes = 0;    // /proc/meminfo MemAvailable (0 if unavailable)
  uint64_t igpu_os_headroom_bytes = uint64_t{8} << 30;  // 8 GiB OS + page-cache + engram cushion on iGPU
  bool any_integrated = false;          // true if any rank has ext_oneapi_is_integrated_gpu
  bool requested_dyn_cache = false;     // W-TinyLFU dynamic cache request
  bool requested_pin_cold_ram = true;   // cold_ram DMA pinning request (discrete Linux default true)
  bool pin_cold_ram_explicit = false;   // true if XEN_HY41_PIN_COLD_RAM was explicitly set by user
  uint64_t routed_bytes_all_experts = 0;
  uint64_t dyn_min_free_bytes = uint64_t{16} << 30;
};

struct Hy41MemoryBudgetPlan {
  size_t effective_vram_bytes = 0;
  bool dyn_cache_enabled = false;
  bool keep_all_host_for_dyn = false;
  bool pin_cold_ram = false;
};

inline Hy41MemoryBudgetPlan plan_hy41_memory_budget(const Hy41MemoryBudgetInput &in) {
  Hy41MemoryBudgetPlan out{};
  size_t eff = in.device_global_mem_bytes;
  if (in.sysman_free_vram_bytes > (size_t{1} << 30) && (eff == 0 || in.sysman_free_vram_bytes < eff)) {
    eff = in.sysman_free_vram_bytes;
  }
  if (in.any_integrated && in.host_mem_avail_bytes > 0) {
    const uint64_t igpu_cap = (in.host_mem_avail_bytes > in.igpu_os_headroom_bytes)
                                  ? (in.host_mem_avail_bytes - in.igpu_os_headroom_bytes)
                                  : (in.host_mem_avail_bytes / 2u);
    const size_t igpu_cap_sz = static_cast<size_t>(igpu_cap);
    eff = (eff == 0) ? igpu_cap_sz : std::min(eff, igpu_cap_sz);
  }
  out.effective_vram_bytes = eff;

  if (in.any_integrated) {
    // Unified LPDDR5X/DDR: duplicating all experts in host RAM for W-TinyLFU causes 2x memory usage (OOM on 64 GB!).
    out.dyn_cache_enabled = false;
    out.keep_all_host_for_dyn = false;
    out.pin_cold_ram = in.pin_cold_ram_explicit ? in.requested_pin_cold_ram : false;
  } else {
    out.dyn_cache_enabled = in.requested_dyn_cache;
    out.keep_all_host_for_dyn =
        out.dyn_cache_enabled &&
        (in.host_mem_avail_bytes == 0 ||
         in.host_mem_avail_bytes >= in.routed_bytes_all_experts + in.dyn_min_free_bytes);
    out.pin_cold_ram = in.requested_pin_cold_ram;
  }
  return out;
}

}  // namespace xenithium::arch::hy41
