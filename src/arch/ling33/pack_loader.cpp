#include "xenithium/arch/ling33/pack_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace xenithium::arch::ling33 {

namespace {

void read_slice_exact(const std::string &path, uint64_t offset, uint64_t nbytes, void *dst) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("ling33 pack_loader: cannot open shard " + path);
  f.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  f.read(static_cast<char *>(dst), static_cast<std::streamsize>(nbytes));
  if (!f || static_cast<uint64_t>(f.gcount()) != nbytes) {
    throw std::runtime_error("ling33 pack_loader: short read on " + path);
  }
}

Ling33ExpertFmt iq_fmt_from_row_bytes(int64_t row_bytes, int in_dim) {
  if (in_dim <= 0 || (in_dim % 256) != 0) {
    throw std::runtime_error("ling33 pack_loader: IQ in_dim must be a positive multiple of 256");
  }
  const int64_t nb = in_dim / 256;
  if (row_bytes == nb * 110) return Ling33ExpertFmt::iq3_s;
  if (row_bytes == nb * 82) return Ling33ExpertFmt::iq2_s;
  if (row_bytes == nb * 74) return Ling33ExpertFmt::iq2_xs;
  if (row_bytes == nb * 66) return Ling33ExpertFmt::iq2_xxs;
  throw std::runtime_error("ling33 pack_loader: unrecognized IQ row byte width " + std::to_string(row_bytes));
}

}  // namespace

const char *ling33_fmt_name(Ling33ExpertFmt f) noexcept {
  switch (f) {
    case Ling33ExpertFmt::fp8_e4m3: return "fp8_e4m3";
    case Ling33ExpertFmt::int4_g128: return "int4_g128";
    case Ling33ExpertFmt::iq3_s: return "iq3_s";
    case Ling33ExpertFmt::iq2_s: return "iq2_s";
    case Ling33ExpertFmt::iq2_xs: return "iq2_xs";
    case Ling33ExpertFmt::iq2_xxs: return "iq2_xxs";
    default: return "unknown";
  }
}

size_t ling33_matrix_expert_bytes(int out_dim, int in_dim, Ling33ExpertFmt f) {
  if (out_dim <= 0 || in_dim <= 0) throw std::runtime_error("ling33 pack_loader: non-positive matrix dims");
  const size_t r = static_cast<size_t>(out_dim);
  const size_t c = static_cast<size_t>(in_dim);
  switch (f) {
    case Ling33ExpertFmt::fp8_e4m3: {
      const size_t sr = (r + 127u) / 128u;
      const size_t sc = (c + 127u) / 128u;
      return r * c + sr * sc * 4u;
    }
    case Ling33ExpertFmt::int4_g128: {
      if ((c % 128u) != 0u) throw std::runtime_error("ling33: int4_g128 requires cols % 128 == 0");
      return r * (c / 2u + (c / 128u) * 2u);
    }
    case Ling33ExpertFmt::iq3_s:
    case Ling33ExpertFmt::iq2_s:
    case Ling33ExpertFmt::iq2_xs:
    case Ling33ExpertFmt::iq2_xxs: {
      if ((c % 256u) != 0u) throw std::runtime_error("ling33: IQ format requires cols % 256 == 0");
      return r * (c / 256u) * static_cast<size_t>(ling33_iq_block_bytes(f));
    }
    default:
      throw std::runtime_error("ling33: unsupported expert format");
  }
}

Ling33LayerFormat detect_ling33_layer_format(const model::Checkpoint &ck, const Config &cfg, int lid) {
  Ling33LayerFormat lf;
  lf.layer_id = lid;
  const std::string ep = "model.layers." + std::to_string(lid) + ".mlp.experts.";
  if (ck.find(ep + "gate_up_proj.qweight") && ck.find(ep + "down_proj.qweight")) {
    lf.gu_fmt = Ling33ExpertFmt::int4_g128;
    lf.dn_fmt = Ling33ExpertFmt::int4_g128;
    lf.stacked = true;
    return lf;
  }
  const auto *gu_qd = ck.find(ep + "gate_up_proj.qdata");
  const auto *dn_qd = ck.find(ep + "down_proj.qdata");
  if (gu_qd && dn_qd) {
    if (gu_qd->shape.size() != 3 || dn_qd->shape.size() != 3) {
      throw std::runtime_error("ling33 pack_loader: expected 3D qdata tensors at layer " + std::to_string(lid));
    }
    lf.gu_fmt = iq_fmt_from_row_bytes(gu_qd->shape[2], cfg.hidden);
    lf.dn_fmt = iq_fmt_from_row_bytes(dn_qd->shape[2], cfg.moe_intermediate);
    lf.stacked = true;
    return lf;
  }
  // Mixed per-layer INT4 / IQ combinations
  if (gu_qd && ck.find(ep + "down_proj.qweight")) {
    if (gu_qd->shape.size() != 3) throw std::runtime_error("ling33 pack_loader: expected 3D gu qdata");
    lf.gu_fmt = iq_fmt_from_row_bytes(gu_qd->shape[2], cfg.hidden);
    lf.dn_fmt = Ling33ExpertFmt::int4_g128;
    lf.stacked = true;
    return lf;
  }
  if (ck.find(ep + "gate_up_proj.qweight") && dn_qd) {
    if (dn_qd->shape.size() != 3) throw std::runtime_error("ling33 pack_loader: expected 3D dn qdata");
    lf.gu_fmt = Ling33ExpertFmt::int4_g128;
    lf.dn_fmt = iq_fmt_from_row_bytes(dn_qd->shape[2], cfg.moe_intermediate);
    lf.stacked = true;
    return lf;
  }
  lf.gu_fmt = Ling33ExpertFmt::fp8_e4m3;
  lf.dn_fmt = Ling33ExpertFmt::fp8_e4m3;
  lf.stacked = false;
  return lf;
}

Ling33PackSummary detect_ling33_pack_summary(const model::Checkpoint &ck, const Config &cfg) {
  Ling33PackSummary sum;
  sum.n_moe_layers = std::max(0, cfg.layers - cfg.first_k_dense_replace);
  sum.layers.reserve(static_cast<size_t>(sum.n_moe_layers));
  for (int l = cfg.first_k_dense_replace; l < cfg.layers; ++l) {
    Ling33LayerFormat lf = detect_ling33_layer_format(ck, cfg, l);
    sum.gu_counts[static_cast<size_t>(lf.gu_fmt)] += 1;
    sum.dn_counts[static_cast<size_t>(lf.dn_fmt)] += 1;
    const uint64_t gu_b = static_cast<uint64_t>(ling33_matrix_expert_bytes(2 * cfg.moe_intermediate, cfg.hidden, lf.gu_fmt));
    const uint64_t dn_b = static_cast<uint64_t>(ling33_matrix_expert_bytes(cfg.hidden, cfg.moe_intermediate, lf.dn_fmt));
    sum.routed_bytes_total += static_cast<uint64_t>(cfg.n_routed_experts) * (gu_b + dn_b);
    sum.layers.push_back(lf);
  }
  return sum;
}

Ling33PlacementPlan plan_ling33_placement(const Config &cfg, const Ling33PackSummary &summary,
                                          int tp, double vram_gib, double reserve_gib,
                                          int64_t max_ctx, int slots, int kv_bytes,
                                          bool cpu_embed, bool kv_token_split) {
  if (tp < 1 || max_ctx <= 0 || slots <= 0) {
    throw std::runtime_error("ling33 placement: invalid tp/max_ctx/slots");
  }
  constexpr double kGiB = 1073741824.0;
  Ling33PlacementPlan plan;
  plan.tp = tp;
  plan.cpu_embed = cpu_embed;
  plan.kv_token_split = kv_token_split;
  plan.kv_bytes = kv_bytes;
  plan.max_ctx = max_ctx;
  plan.slots = slots;

  // Non-routed text trunk (exact verified Phase 0 ledger):
  //   TP-sharded (KDA 11.860 + CSA MLA 0.657 + Dense 0.469 + Shared 0.996 + lm_head 1.199) = 15.181 GiB
  //   Replicated (Routers 0.266 + CSA Indexer 0.125 + Norms 0.001) = 0.392 GiB
  //   word_embeddings = 1.199 GiB (0 GiB VRAM when cpu_embed=true)
  const double tp_sharded_gib = 15.181;
  const double repl_gib = 0.392;
  const double emb_gib = cpu_embed ? 0.0 : 1.199;
  plan.trunk_vram_gib_per_card = tp_sharded_gib / static_cast<double>(tp) + repl_gib + emb_gib;

  // KDA O(1) recurrent + conv1d state (head-sharded across TP cards):
  //   63 * (64/tp) * 128 * 128 * 4B + conv1d 12 MiB / tp per slot
  const double kda_per_slot_bytes =
      static_cast<double>(cfg.n_kda_layers()) *
      (static_cast<double>(cfg.num_attention_heads) * static_cast<double>(cfg.head_dim) * static_cast<double>(cfg.head_dim) * 4.0 +
       3.0 * static_cast<double>(cfg.num_attention_heads * cfg.head_dim) * static_cast<double>(cfg.short_conv_kernel_size) * 2.0);
  plan.kda_state_gib_per_card = (kda_per_slot_bytes * static_cast<double>(slots) / static_cast<double>(tp)) / kGiB;

  // CSA MLA latent KV (9 layers * 576 elems/tok): replicated under head-TP, divided by TP under token/CP split
  const double kv_dim = static_cast<double>(cfg.kv_lora_rank + cfg.qk_rope_head_dim);
  const double bpt = (kv_bytes == 0) ? (kv_dim * 0.5625) : ((kv_bytes == 1) ? (kv_dim * 1.0625) : (kv_dim * 2.0));
  const double kv_total_gib = (static_cast<double>(cfg.n_csa_layers()) * static_cast<double>(slots) *
                               static_cast<double>(max_ctx) * bpt) / kGiB;
  plan.csa_kv_gib_per_card = kv_token_split ? (kv_total_gib / static_cast<double>(tp)) : kv_total_gib;

  const double fixed_gib = plan.trunk_vram_gib_per_card + plan.kda_state_gib_per_card + plan.csa_kv_gib_per_card;
  const double avail_for_routed_gib = std::max(0.0, vram_gib - reserve_gib - fixed_gib);

  // Max experts per layer owned by rank 0 (largest shard when 512 % tp != 0)
  const int e_card = cfg.expert_range(0, tp).count;
  plan.experts_per_layer_per_card = e_card;

  const double routed_gib_all = static_cast<double>(summary.routed_bytes_total) / kGiB;
  const double routed_gib_per_card_full = routed_gib_all * (static_cast<double>(e_card) / static_cast<double>(cfg.n_routed_experts));
  if (routed_gib_per_card_full <= avail_for_routed_gib) {
    plan.fits_pure_vram = true;
    plan.hot_experts_per_layer_per_card = e_card;
    plan.cold_experts_per_layer_per_card = 0;
    plan.hot_routed_vram_gib_per_card = routed_gib_per_card_full;
    plan.cold_routed_host_gib_total = 0.0;
  } else {
    plan.fits_pure_vram = false;
    const double per_exp_all_layers_gib = routed_gib_all / static_cast<double>(cfg.n_routed_experts);
    const int hot_e = (per_exp_all_layers_gib > 0.0)
                          ? std::clamp(static_cast<int>(std::floor(avail_for_routed_gib / per_exp_all_layers_gib)), 0, e_card)
                          : 0;
    plan.hot_experts_per_layer_per_card = hot_e;
    plan.cold_experts_per_layer_per_card = e_card - hot_e;
    plan.hot_routed_vram_gib_per_card = static_cast<double>(hot_e) * per_exp_all_layers_gib;
    // Exact cold bytes summed over all ranks
    int total_hot = 0;
    for (int r = 0; r < tp; ++r) total_hot += std::min(hot_e, cfg.expert_range(r, tp).count);
    const int total_cold = std::max(0, cfg.n_routed_experts - total_hot);
    plan.cold_routed_host_gib_total = static_cast<double>(total_cold) * per_exp_all_layers_gib;
  }

  plan.total_vram_gib_per_card = fixed_gib + plan.hot_routed_vram_gib_per_card;
  plan.free_vram_gib_per_card = vram_gib - plan.total_vram_gib_per_card;
  return plan;
}

void repack_ling33_int4_soa16(const uint32_t *pk_in, const uint16_t *sc_in,
                              int n_exp, int out_dim, int cols,
                              uint32_t *pk_out, uint16_t *sc_out) {
  if (n_exp <= 0 || out_dim <= 0 || cols <= 0 || (out_dim % 16) != 0 || (cols % 128) != 0) {
    throw std::runtime_error("ling33 repack_int4_soa16: requires out_dim%16==0 && cols%128==0");
  }
  const int nt = out_dim / 16;
  const int ng = cols / 128;
  const int w_per_row = cols / 8;  // 16 uint32 per 128-col group
  for (int e = 0; e < n_exp; ++e) {
    const uint32_t *pe = pk_in + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * static_cast<size_t>(w_per_row);
    const uint16_t *se = sc_in + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * static_cast<size_t>(ng);
    uint32_t *po = pk_out + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * static_cast<size_t>(w_per_row);
    uint16_t *so = sc_out + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * static_cast<size_t>(ng);
    for (int t = 0; t < nt; ++t) {
      for (int g = 0; g < ng; ++g) {
        uint16_t *sg_dst = so + (static_cast<size_t>(t) * static_cast<size_t>(ng) + static_cast<size_t>(g)) * 16u;
        uint32_t *pg_dst = po + (static_cast<size_t>(t) * static_cast<size_t>(ng) + static_cast<size_t>(g)) * 256u;
        for (int r = 0; r < 16; ++r) {
          const int row = t * 16 + r;
          sg_dst[r] = se[static_cast<size_t>(row) * static_cast<size_t>(ng) + static_cast<size_t>(g)];
          const uint32_t *src_w = pe + static_cast<size_t>(row) * static_cast<size_t>(w_per_row) + static_cast<size_t>(g) * 16u;
          for (int w = 0; w < 16; ++w) {
            pg_dst[static_cast<size_t>(w) * 16u + static_cast<size_t>(r)] = src_w[w];
          }
        }
      }
    }
  }
}

void unpack_ling33_int4_soa16(const uint32_t *pk_soa, const uint16_t *sc_soa,
                              int n_exp, int out_dim, int cols,
                              uint32_t *pk_out, uint16_t *sc_out) {
  if (n_exp <= 0 || out_dim <= 0 || cols <= 0 || (out_dim % 16) != 0 || (cols % 128) != 0) {
    throw std::runtime_error("ling33 unpack_int4_soa16: requires out_dim%16==0 && cols%128==0");
  }
  const int nt = out_dim / 16;
  const int ng = cols / 128;
  const int w_per_row = cols / 8;
  for (int e = 0; e < n_exp; ++e) {
    const uint32_t *pi = pk_soa + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * static_cast<size_t>(w_per_row);
    const uint16_t *si = sc_soa + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * static_cast<size_t>(ng);
    uint32_t *po = pk_out + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * static_cast<size_t>(w_per_row);
    uint16_t *so = sc_out + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * static_cast<size_t>(ng);
    for (int t = 0; t < nt; ++t) {
      for (int g = 0; g < ng; ++g) {
        const uint16_t *sg_src = si + (static_cast<size_t>(t) * static_cast<size_t>(ng) + static_cast<size_t>(g)) * 16u;
        const uint32_t *pg_src = pi + (static_cast<size_t>(t) * static_cast<size_t>(ng) + static_cast<size_t>(g)) * 256u;
        for (int r = 0; r < 16; ++r) {
          const int row = t * 16 + r;
          so[static_cast<size_t>(row) * static_cast<size_t>(ng) + static_cast<size_t>(g)] = sg_src[r];
          uint32_t *dst_w = po + static_cast<size_t>(row) * static_cast<size_t>(w_per_row) + static_cast<size_t>(g) * 16u;
          for (int w = 0; w < 16; ++w) {
            dst_w[w] = pg_src[static_cast<size_t>(w) * 16u + static_cast<size_t>(r)];
          }
        }
      }
    }
  }
}

void repack_ling33_iq_soa16(const uint8_t *raw_in, int n_exp, int out_dim, int cols,
                            int block_bytes, uint16_t *soa_out) {
  if (n_exp <= 0 || out_dim <= 0 || cols <= 0 || block_bytes <= 0 ||
      (out_dim % 16) != 0 || (cols % 256) != 0 || (block_bytes % 2) != 0) {
    throw std::runtime_error("ling33 repack_iq_soa16: invalid dimensions or odd block_bytes");
  }
  const int nt = out_dim / 16;
  const int nb = cols / 256;
  const int hw = block_bytes / 2;
  const size_t row_bytes = static_cast<size_t>(nb) * static_cast<size_t>(block_bytes);
  const size_t exp_u16 = static_cast<size_t>(out_dim) * static_cast<size_t>(nb) * static_cast<size_t>(hw);
  for (int e = 0; e < n_exp; ++e) {
    const uint8_t *re = raw_in + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * row_bytes;
    uint16_t *oe = soa_out + static_cast<size_t>(e) * exp_u16;
    for (int t = 0; t < nt; ++t) {
      for (int b = 0; b < nb; ++b) {
        uint16_t *dst_blk = oe + (static_cast<size_t>(t) * static_cast<size_t>(nb) + static_cast<size_t>(b)) *
                                     static_cast<size_t>(hw) * 16u;
        for (int r = 0; r < 16; ++r) {
          const uint8_t *src = re + static_cast<size_t>(t * 16 + r) * row_bytes +
                               static_cast<size_t>(b) * static_cast<size_t>(block_bytes);
          for (int w = 0; w < hw; ++w) {
            uint16_t v = 0;
            std::memcpy(&v, src + static_cast<size_t>(w) * 2u, 2u);
            dst_blk[static_cast<size_t>(w) * 16u + static_cast<size_t>(r)] = v;
          }
        }
      }
    }
  }
}

void unpack_ling33_iq_soa16(const uint16_t *soa_in, int n_exp, int out_dim, int cols,
                            int block_bytes, uint8_t *raw_out) {
  if (n_exp <= 0 || out_dim <= 0 || cols <= 0 || block_bytes <= 0 ||
      (out_dim % 16) != 0 || (cols % 256) != 0 || (block_bytes % 2) != 0) {
    throw std::runtime_error("ling33 unpack_iq_soa16: invalid dimensions or odd block_bytes");
  }
  const int nt = out_dim / 16;
  const int nb = cols / 256;
  const int hw = block_bytes / 2;
  const size_t row_bytes = static_cast<size_t>(nb) * static_cast<size_t>(block_bytes);
  const size_t exp_u16 = static_cast<size_t>(out_dim) * static_cast<size_t>(nb) * static_cast<size_t>(hw);
  for (int e = 0; e < n_exp; ++e) {
    const uint16_t *ie = soa_in + static_cast<size_t>(e) * exp_u16;
    uint8_t *oe = raw_out + static_cast<size_t>(e) * static_cast<size_t>(out_dim) * row_bytes;
    for (int t = 0; t < nt; ++t) {
      for (int b = 0; b < nb; ++b) {
        const uint16_t *src_blk = ie + (static_cast<size_t>(t) * static_cast<size_t>(nb) + static_cast<size_t>(b)) *
                                           static_cast<size_t>(hw) * 16u;
        for (int r = 0; r < 16; ++r) {
          uint8_t *dst = oe + static_cast<size_t>(t * 16 + r) * row_bytes +
                         static_cast<size_t>(b) * static_cast<size_t>(block_bytes);
          for (int w = 0; w < hw; ++w) {
            const uint16_t v = src_blk[static_cast<size_t>(w) * 16u + static_cast<size_t>(r)];
            std::memcpy(dst + static_cast<size_t>(w) * 2u, &v, 2u);
          }
        }
      }
    }
  }
}

void quantize_trunk_q8_row(const float *w_f32, int rows, int cols,
                           int8_t *q_out, float *scale_out) {
  if (rows <= 0 || cols <= 0) throw std::runtime_error("ling33 quantize_trunk_q8_row: non-positive dims");
  for (int r = 0; r < rows; ++r) {
    const float *wr = w_f32 + static_cast<size_t>(r) * static_cast<size_t>(cols);
    int8_t *qr = q_out + static_cast<size_t>(r) * static_cast<size_t>(cols);
    float amax = 0.0f;
    for (int c = 0; c < cols; ++c) {
      const float a = std::fabs(wr[c]);
      if (a > amax) amax = a;
    }
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    scale_out[r] = sc;
    for (int c = 0; c < cols; ++c) {
      const int q = static_cast<int>(std::lrintf(wr[c] * inv));
      qr[c] = static_cast<int8_t>(std::clamp(q, -127, 127));
    }
  }
}

void dequantize_trunk_q8_row(const int8_t *q_in, const float *scale_in, int rows, int cols,
                             float *w_out) {
  if (rows <= 0 || cols <= 0) throw std::runtime_error("ling33 dequantize_trunk_q8_row: non-positive dims");
  for (int r = 0; r < rows; ++r) {
    const int8_t *qr = q_in + static_cast<size_t>(r) * static_cast<size_t>(cols);
    float *wr = w_out + static_cast<size_t>(r) * static_cast<size_t>(cols);
    const float sc = scale_in[r];
    for (int c = 0; c < cols; ++c) wr[c] = static_cast<float>(qr[c]) * sc;
  }
}

Ling33LayerExpertsHost load_ling33_layer_experts_rank(const model::Checkpoint &ck, const Config &cfg,
                                                      int lid, int rank, int tp, bool repack_soa16) {
  Ling33LayerExpertsHost out;
  out.fmt = detect_ling33_layer_format(ck, cfg, lid);
  if (!out.fmt.stacked) {
    throw std::runtime_error("ling33 pack_loader: layer " + std::to_string(lid) +
                             " is raw upstream FP8; bake with 01_bake_ling33_rco_cuda.py for GPU serving");
  }
  const ShardRange er = cfg.expert_range(rank, tp);
  out.rank = rank;
  out.tp = tp;
  out.expert_begin = er.begin;
  out.expert_count = er.count;
  out.soa16 = repack_soa16;

  const std::string ep = "model.layers." + std::to_string(lid) + ".mlp.experts.";
  auto load_int4 = [&](const std::string &proj, int out_dim, int in_dim,
                       std::vector<uint32_t> &qw_dst, std::vector<uint16_t> &sc_dst) {
    const auto &ti_q = ck.at(ep + proj + ".qweight");
    const auto &ti_s = ck.at(ep + proj + ".scales");
    if (ti_q.shape.size() != 3 || ti_s.shape.size() != 3 ||
        ti_q.shape[0] != cfg.n_routed_experts || ti_q.shape[1] != out_dim || ti_q.shape[2] != in_dim / 8 ||
        ti_s.shape[0] != cfg.n_routed_experts || ti_s.shape[1] != out_dim || ti_s.shape[2] != in_dim / 128) {
      throw std::runtime_error("ling33 pack_loader: INT4 shape mismatch for " + ep + proj);
    }
    const uint64_t q_exp_bytes = static_cast<uint64_t>(out_dim) * static_cast<uint64_t>(in_dim / 8) * 4ULL;
    const uint64_t s_exp_bytes = static_cast<uint64_t>(out_dim) * static_cast<uint64_t>(in_dim / 128) * 2ULL;
    if (ti_q.bytes != static_cast<uint64_t>(cfg.n_routed_experts) * q_exp_bytes ||
        ti_s.bytes != static_cast<uint64_t>(cfg.n_routed_experts) * s_exp_bytes) {
      throw std::runtime_error("ling33 pack_loader: INT4 byte size mismatch for " + ep + proj);
    }
    std::vector<uint32_t> q_raw(static_cast<size_t>(er.count) * static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 8));
    std::vector<uint16_t> s_raw(static_cast<size_t>(er.count) * static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 128));
    read_slice_exact(ck.shards()[ti_q.shard].path, ti_q.offset + static_cast<uint64_t>(er.begin) * q_exp_bytes,
                     static_cast<uint64_t>(er.count) * q_exp_bytes, q_raw.data());
    read_slice_exact(ck.shards()[ti_s.shard].path, ti_s.offset + static_cast<uint64_t>(er.begin) * s_exp_bytes,
                     static_cast<uint64_t>(er.count) * s_exp_bytes, s_raw.data());
    if (repack_soa16) {
      qw_dst.resize(q_raw.size());
      sc_dst.resize(s_raw.size());
      repack_ling33_int4_soa16(q_raw.data(), s_raw.data(), er.count, out_dim, in_dim, qw_dst.data(), sc_dst.data());
    } else {
      qw_dst = std::move(q_raw);
      sc_dst = std::move(s_raw);
    }
  };

  auto load_iq = [&](const std::string &proj, int out_dim, int in_dim, Ling33ExpertFmt fmt,
                     std::vector<uint16_t> &soa_dst, std::vector<uint8_t> &raw_dst) {
    const auto &ti = ck.at(ep + proj + ".qdata");
    const int bb = ling33_iq_block_bytes(fmt);
    const int row_b = (in_dim / 256) * bb;
    if (ti.shape.size() != 3 || ti.shape[0] != cfg.n_routed_experts ||
        ti.shape[1] != out_dim || ti.shape[2] != row_b) {
      throw std::runtime_error("ling33 pack_loader: IQ shape mismatch for " + ep + proj);
    }
    const uint64_t exp_bytes = static_cast<uint64_t>(out_dim) * static_cast<uint64_t>(row_b);
    if (ti.bytes != static_cast<uint64_t>(cfg.n_routed_experts) * exp_bytes) {
      throw std::runtime_error("ling33 pack_loader: IQ byte size mismatch for " + ep + proj);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(er.count) * static_cast<size_t>(exp_bytes));
    read_slice_exact(ck.shards()[ti.shard].path, ti.offset + static_cast<uint64_t>(er.begin) * exp_bytes,
                     static_cast<uint64_t>(er.count) * exp_bytes, buf.data());
    if (repack_soa16) {
      soa_dst.resize(buf.size() / 2u);
      repack_ling33_iq_soa16(buf.data(), er.count, out_dim, in_dim, bb, soa_dst.data());
    } else {
      raw_dst = std::move(buf);
    }
  };

  if (out.fmt.gu_fmt == Ling33ExpertFmt::int4_g128) {
    load_int4("gate_up_proj", 2 * cfg.moe_intermediate, cfg.hidden, out.gu_int4_qw, out.gu_int4_sc);
  } else {
    load_iq("gate_up_proj", 2 * cfg.moe_intermediate, cfg.hidden, out.fmt.gu_fmt, out.gu_iq_soa16, out.gu_iq_raw);
  }
  if (out.fmt.dn_fmt == Ling33ExpertFmt::int4_g128) {
    load_int4("down_proj", cfg.hidden, cfg.moe_intermediate, out.dn_int4_qw, out.dn_int4_sc);
  } else {
    load_iq("down_proj", cfg.hidden, cfg.moe_intermediate, out.fmt.dn_fmt, out.dn_iq_soa16, out.dn_iq_raw);
  }
  return out;
}

void build_expert_bins_host(const int32_t *topk_ids, int rows, int topk,
                            int expert_begin, int total_count, Ling33ExpertBins &out) {
  out.n_unique = 0;
  for (int r = 0; r < rows; ++r) {
    for (int k = 0; k < topk; ++k) {
      const int rk = r * topk + k;
      const int eid = topk_ids[rk];
      const int le = eid - expert_begin;
      if (le < 0 || le >= total_count) continue;
      int slot = -1;
      for (int u = 0; u < out.n_unique; ++u) {
        if (out.uniq_eid[u] == eid) { slot = u; break; }
      }
      if (slot < 0) {
        if (out.n_unique >= Ling33ExpertBins::kMaxUnique) continue;
        slot = out.n_unique++;
        out.uniq_eid[slot] = eid;
        out.hit_count[slot] = 0;
      }
      if (out.hit_count[slot] < Ling33ExpertBins::kMaxHitsPerExp) {
        out.hit_rk[slot * Ling33ExpertBins::kMaxHitsPerExp + out.hit_count[slot]++] = rk;
      }
    }
  }
}

}  // namespace xenithium::arch::ling33
