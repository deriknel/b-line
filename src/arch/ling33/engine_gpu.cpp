// B-Line · Native multi-card Battlemage SYCL/ESIMD GPU Engine for inclusionAI/Ling-3.3-flash.
#include "xenithium/arch/ling33/engine_gpu.hpp"
#include "xenithium/util/page_cache.hpp"
#include "xenithium/kernels/hadamard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "xenithium/arch/ling33/host_ops.hpp"

namespace xenithium::arch::ling33 {

namespace {

inline bool env_bool(const char *name, bool def_val) {
  const char *v = std::getenv(name);
  if (!v || !*v) return def_val;
  return std::atoi(v) != 0;
}

struct CastBf16ToF32K;
struct CastBf16ToF32Args {
  const bf16 *src;
  float *dst;
  int64_t n;
};
static_assert(sizeof(CastBf16ToF32Args) <= 512, "CastBf16ToF32Args <= 512 B");

void launch_bf16_to_f32(sycl::queue &q, const bf16 *src, float *dst, int64_t n) {
  if (n <= 0) return;
  const CastBf16ToF32Args a{src, dst, n};
  constexpr size_t kWg = 256;
  const size_t gs = ((static_cast<size_t>(n) + kWg - 1u) / kWg) * kWg;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<CastBf16ToF32K>(sycl::nd_range<1>(sycl::range<1>(gs), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
      const int64_t i = static_cast<int64_t>(it.get_global_id(0));
      if (i < a.n) a.dst[i] = static_cast<float>(a.src[i]);
    });
  });
}

inline uint16_t host_f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline uint64_t fnv1a_u64(uint64_t h, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    h ^= (v >> (i * 8)) & 0xFFu;
    h *= 1099511628211ULL;
  }
  return h;
}

template <typename Fn>
std::unique_ptr<sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>>
record_exec_graph(sycl::queue &q, Fn &&body) {
  namespace sx = sycl::ext::oneapi::experimental;
  sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
  bool recording = false;
  try {
    g.begin_recording(q);
    recording = true;
    body();
    g.end_recording(q);
    recording = false;
    return std::make_unique<sx::command_graph<sx::graph_state::executable>>(g.finalize());
  } catch (...) {
    if (recording) {
      try { g.end_recording(q); } catch (...) {}
    }
    throw;
  }
}

}  // namespace

Ling33GpuEngine::Ling33GpuEngine(Fabric &fab, const model::Checkpoint &ck, const Config &cfg, const Ling33GpuOptions &opt)
    : fab_(fab), cfg_(cfg), opt_(opt), tp_(static_cast<int>(fab.size())) {
  if (tp_ <= 0 || tp_ > 12) {
    throw std::invalid_argument("Ling33GpuEngine: fabric rank count must be in 1..12");
  }
  if (opt_.slots < 1 || opt_.slots > 16 || opt_.max_ctx <= 0 || opt_.max_rows < 1 || opt_.max_rows > 16) {
    throw std::invalid_argument("Ling33GpuEngine: invalid slots/max_ctx/max_rows");
  }
  opt_.cpu_embed = env_bool("XEN_LING33_CPU_EMBED", opt_.cpu_embed);
  opt_.wire_i8 = env_bool("XEN_LING33_WIRE_I8", opt_.wire_i8);
  opt_.bcs_pf_on = env_bool("XEN_LING33_BCS_PREFILL", opt_.bcs_pf_on);
  opt_.copy_lookup = env_bool("XEN_LING33_COPY_LOOKUP", opt_.copy_lookup);
  graphs_enabled_ = env_bool("XEN_LING33_GRAPHS", opt_.graphs);
  pf_pcie_stream_opt_ = env_bool("XEN_LING33_PF_PCIE_STREAM", false);
  if (const char *em = std::getenv("XEN_LING33_PF_STREAM_MIN_ROWS"); em && *em) {
    pf_stream_min_rows_ = std::max(1, std::atoi(em));
  }
  if (const char *es = std::getenv("XEN_LING33_PF_STREAM_SLAB_MB"); es && *es) {
    pf_stream_slab_mb_ = static_cast<size_t>(std::clamp(std::atoi(es), 16, 64));
  }
  max_pf_rows_ = std::clamp(opt_.prefill_chunk > 0 ? opt_.prefill_chunk : 64, 1, 64);
  max_buf_rows_ = std::max(opt_.max_rows, max_pf_rows_);
  spec_tape_rows_ = std::clamp(opt_.copy_lookup_rows, 1, std::min(opt_.max_rows, 16));

  bool any_integrated = false;
  for (int r = 0; r < tp_; ++r) {
    if (fab_.device(static_cast<size_t>(r)).has(sycl::aspect::ext_oneapi_is_integrated_gpu)) {
      any_integrated = true;
    }
  }
  summary_ = detect_ling33_pack_summary(ck, cfg_);
  plan_ = plan_ling33_placement(cfg_, summary_, tp_, opt_.vram_gib, opt_.reserve_gib,
                                opt_.max_ctx, opt_.slots, opt_.kv_int4 ? 0 : 1,
                                opt_.cpu_embed, opt_.kv_token_split);
  const int e_local0 = cfg_.expert_range(0, tp_).count;
  const auto pf_budget = rt::compute_bcs_stream_budget(
      pf_pcie_stream_opt_, any_integrated, e_local0 - plan_.hot_experts_per_layer_per_card,
      pf_stream_slab_mb_, 16u, 64u, /*need_third_work_slab=*/false);
  if (pf_budget.enabled) {
    const double pf_gib = static_cast<double>(pf_budget.total_vram_bytes) / 1073741824.0;
    plan_ = plan_ling33_placement(cfg_, summary_, tp_, opt_.vram_gib, opt_.reserve_gib + pf_gib,
                                  opt_.max_ctx, opt_.slots, opt_.kv_int4 ? 0 : 1,
                                  opt_.cpu_embed, opt_.kv_token_split);
  }

  // Size host-RAM prefix cache snapshots strictly within prefix_cache_gib!
  if (opt_.prefix_cache && opt_.prefix_cache_gib > 0.0) {
    const size_t sb = kda_slot_state_bytes();
    const double cap_bytes = opt_.prefix_cache_gib * 1073741824.0;
    snap_cap_ = (sb > 0) ? std::clamp(static_cast<int>(cap_bytes / static_cast<double>(sb)), 1, 32) : 0;
    snaps_.resize(static_cast<size_t>(snap_cap_));
  }

  slot_pos_.assign(static_cast<size_t>(opt_.slots), 0);
  last_picks_.assign(static_cast<size_t>(opt_.max_rows), 0);
  ranks_.resize(static_cast<size_t>(tp_));

  try {
    load_weights(ck);

    bool any_cold = false;
    for (int r = 0; r < tp_; ++r) {
      for (const auto &ld : ranks_[static_cast<size_t>(r)].layers) {
        if (ld.exp_cold_count > 0) any_cold = true;
      }
    }
    if (any_cold && pf_pcie_stream_opt_ && !any_integrated) {
      const size_t slab_bytes = pf_stream_slab_mb_ * 1024u * 1024u;
      const size_t rk_bytes = static_cast<size_t>(max_buf_rows_) * static_cast<size_t>(cfg_.topk) * sizeof(int32_t);
      bool all_ok = true;
      for (int r = 0; r < tp_; ++r) {
        auto &rs = ranks_[static_cast<size_t>(r)];
        if (!rs.pf_streamer.init(fab_, static_cast<size_t>(r), slab_bytes, /*need_third_work_slab=*/false)) {
          all_ok = false;
          break;
        }
        rs.pf_topk_ids_host = static_cast<int32_t *>(fab_.alloc_host(rk_bytes));
        for (int b = 0; b < 2; ++b) {
          rs.pf_rk_slot_host[b] = static_cast<int32_t *>(fab_.alloc_host(rk_bytes));
          rs.pf_rk_slot_dev[b] = static_cast<int32_t *>(fab_.alloc(static_cast<size_t>(r), rk_bytes));
        }
        rs.pf_groups.reserve(128);
        rs.pf_group_ces.reserve(512);
        rs.pf_group_spans.reserve(512);
      }
      if (all_ok) {
        pf_pcie_stream_active_ = true;
      } else {
        for (int r = 0; r < tp_; ++r) {
          auto &rs = ranks_[static_cast<size_t>(r)];
          rs.pf_streamer.shutdown(fab_);
          if (rs.pf_topk_ids_host) { fab_.release(rs.pf_topk_ids_host); rs.pf_topk_ids_host = nullptr; }
          for (int b = 0; b < 2; ++b) {
            if (rs.pf_rk_slot_host[b]) { fab_.release(rs.pf_rk_slot_host[b]); rs.pf_rk_slot_host[b] = nullptr; }
            if (rs.pf_rk_slot_dev[b]) { fab_.release(rs.pf_rk_slot_dev[b]); rs.pf_rk_slot_dev[b] = nullptr; }
          }
        }
        pf_pcie_stream_active_ = false;
      }
    }

    std::vector<sycl::queue *> qs;
    qs.reserve(static_cast<size_t>(tp_));
    for (int r = 0; r < tp_; ++r) qs.push_back(&fab_.compute(static_cast<size_t>(r)));
    sampler_.init(qs, opt_.max_rows);
  } catch (...) {
    for (auto &rs : ranks_) rs.decode_graphs.clear();
    fab_.drain();
    sampler_.free_all();
    throw;
  }
}

Ling33GpuEngine::~Ling33GpuEngine() noexcept {
  try {
    // Strictly destroy executable SYCL graphs BEFORE draining and releasing USM buffers!
    for (auto &rs : ranks_) rs.decode_graphs.clear();
    fab_.drain();
    sampler_.free_all();
    spill_.close();
    if (embed_host_bf16_) { fab_.release(embed_host_bf16_); embed_host_bf16_ = nullptr; }
    if (embed_stage_host_) { fab_.release(embed_stage_host_); embed_stage_host_ = nullptr; }

    for (int r = 0; r < tp_; ++r) {
      auto &rs = ranks_[static_cast<size_t>(r)];
      auto &q = fab_.compute(static_cast<size_t>(r));
      q.wait();  // drain all in-flight CCS kernels before releasing BCS staging slabs/slot buffers
      rs.pf_moe_valid[0] = rs.pf_moe_valid[1] = false;
      rs.pf_streamer.shutdown(fab_);
      if (rs.pf_topk_ids_host) { fab_.release(rs.pf_topk_ids_host); rs.pf_topk_ids_host = nullptr; }
      for (int b = 0; b < 2; ++b) {
        if (rs.pf_rk_slot_host[b]) { fab_.release(rs.pf_rk_slot_host[b]); rs.pf_rk_slot_host[b] = nullptr; }
        if (rs.pf_rk_slot_dev[b]) { fab_.release(rs.pf_rk_slot_dev[b]); rs.pf_rk_slot_dev[b] = nullptr; }
      }
      free_ling33_iq_tables(q, rs.iq_tables);

      auto rel = [&](void *p) { if (p) fab_.release(p); };
      auto rel_q8 = [&](Q8MatDev &m) { rel(m.q8); rel(m.sc); m = {}; };

      for (auto &ld : rs.layers) {
        rel(ld.input_norm); rel(ld.post_norm);
        rel_q8(ld.kda_q); rel_q8(ld.kda_k); rel_q8(ld.kda_v);
        rel_q8(ld.kda_f); rel_q8(ld.kda_g); rel_q8(ld.kda_b); rel_q8(ld.kda_o);
        rel(ld.kda_q_conv_w); rel(ld.kda_k_conv_w); rel(ld.kda_v_conv_w);
        rel(ld.kda_a_log); rel(ld.kda_dt_bias); rel(ld.kda_o_norm);
        rel_q8(ld.csa_q_a); rel_q8(ld.csa_q_b); rel_q8(ld.csa_kv_a); rel_q8(ld.csa_g); rel_q8(ld.csa_dense);
        rel(ld.csa_q_a_norm); rel(ld.csa_kv_a_norm); rel(ld.csa_w_kc); rel(ld.csa_w_vc);
        rel_q8(ld.dense_gu); rel_q8(ld.dense_dn);
        rel_q8(ld.router_w); rel(ld.router_bias);
        rel(ld.gu_int4_pk); rel(ld.gu_int4_sc); rel(ld.dn_int4_pk); rel(ld.dn_int4_sc);
        rel(ld.gu_iq_soa16); rel(ld.dn_iq_soa16);
        rel(ld.cold_gu_int4_pk_host); rel(ld.cold_gu_int4_sc_host);
        rel(ld.cold_dn_int4_pk_host); rel(ld.cold_dn_int4_sc_host);
        rel(ld.cold_gu_iq_host); rel(ld.cold_dn_iq_host);
      }
      rel(rs.final_norm);
      rel_q8(rs.lm_head_shard);
      rel(rs.embed_dev);
      for (auto *p : rs.kda_q_conv) rel(p);
      for (auto *p : rs.kda_k_conv) rel(p);
      for (auto *p : rs.kda_v_conv) rel(p);
      for (auto *p : rs.kda_rec) rel(p);
      for (auto *p : rs.csa_kv_i8) rel(p);
      for (auto *p : rs.csa_kv_sc) rel(p);
      for (auto *p : rs.kda_q_conv_tape) rel(p);
      for (auto *p : rs.kda_k_conv_tape) rel(p);
      for (auto *p : rs.kda_v_conv_tape) rel(p);
      for (auto *p : rs.kda_rec_tape) rel(p);
      rel(rs.parent_dev);
      rel(rs.d_attn_split); rel(rs.part_m); rel(rs.part_l);
      rel(rs.bins_dev);
      rel(rs.h_cur); rel(rs.h_norm); rel(rs.h_norm_rot); rel(rs.kda_out);
      rel(rs.q_buf); rel(rs.k_buf); rel(rs.v_buf); rel(rs.f_buf); rel(rs.g_buf);
      rel(rs.b_bf16); rel(rs.b_f32);
      rel(rs.csa_q_lat); rel(rs.csa_q_b); rel(rs.csa_q_abs); rel(rs.csa_q_pe);
      rel(rs.csa_kv_all); rel(rs.csa_kv_lat); rel(rs.csa_k_pe); rel(rs.csa_ctx_lat); rel(rs.csa_ctx_v); rel(rs.csa_g);
      rel(rs.mlp_gu); rel(rs.mlp_act);
      rel(rs.router_logits); rel(rs.topk_ids); rel(rs.topk_w);
      rel(rs.moe_act); rel(rs.moe_part);
      rel(rs.logits_bf16); rel(rs.logits_f32);
      rel(rs.slots_dev); rel(rs.pos_dev);
      rel(rs.rope_cos_dev); rel(rs.rope_sin_dev);
      rel(rs.wire_q8); rel(rs.wire_sc);
      rel(rs.peer_q8_dev); rel(rs.peer_sc_dev);
      rel(rs.wire_rx_q8); rel(rs.wire_rx_sc);
      rel(rs.peer_rx_q8_dev); rel(rs.peer_rx_sc_dev);
    }
  } catch (...) {
  }
}

size_t Ling33GpuEngine::kda_slot_state_bytes() const {
  const size_t P = static_cast<size_t>(cfg_.num_attention_heads) * static_cast<size_t>(cfg_.head_dim);
  const size_t per_kda_layer =
      (3u * P * 4u + static_cast<size_t>(cfg_.num_attention_heads) * 128u * 128u) * sizeof(float);
  return static_cast<size_t>(cfg_.n_kda_layers()) * per_kda_layer;
}

void Ling33GpuEngine::ensure_spec_tape_allocated() {
  if (spec_tape_allocated_) return;
  const size_t P = static_cast<size_t>(cfg_.num_attention_heads) * static_cast<size_t>(cfg_.head_dim);
  const size_t cs_tape_bytes = static_cast<size_t>(spec_tape_rows_) * P * 4u * sizeof(float);
  const size_t rec_tape_bytes = static_cast<size_t>(spec_tape_rows_) * static_cast<size_t>(cfg_.num_attention_heads) * 128u * 128u * sizeof(float);
  for (int r = 0; r < tp_; ++r) {
    const size_t ur = static_cast<size_t>(r);
    auto &rs = ranks_[ur];
    rs.kda_q_conv_tape.assign(static_cast<size_t>(cfg_.layers), nullptr);
    rs.kda_k_conv_tape.assign(static_cast<size_t>(cfg_.layers), nullptr);
    rs.kda_v_conv_tape.assign(static_cast<size_t>(cfg_.layers), nullptr);
    rs.kda_rec_tape.assign(static_cast<size_t>(cfg_.layers), nullptr);
    rs.parent_dev = static_cast<int32_t *>(fab_.alloc(ur, static_cast<size_t>(spec_tape_rows_) * sizeof(int32_t)));
    for (int l = 0; l < cfg_.layers; ++l) {
      if (cfg_.is_kda_layer(l)) {
        rs.kda_q_conv_tape[static_cast<size_t>(l)] = static_cast<float *>(fab_.alloc(ur, cs_tape_bytes));
        rs.kda_k_conv_tape[static_cast<size_t>(l)] = static_cast<float *>(fab_.alloc(ur, cs_tape_bytes));
        rs.kda_v_conv_tape[static_cast<size_t>(l)] = static_cast<float *>(fab_.alloc(ur, cs_tape_bytes));
        rs.kda_rec_tape[static_cast<size_t>(l)] = static_cast<float *>(fab_.alloc(ur, rec_tape_bytes));
      }
    }
  }
  spec_tape_allocated_ = true;
}

void Ling33GpuEngine::upload_f32_vec(size_t r, const model::Checkpoint &ck, const std::string &name,
                                     size_t expected_n, float *&dst) {
  std::vector<float> tmp = load_tensor_f32(ck, name);
  if (tmp.size() != expected_n) {
    throw std::runtime_error("Ling33GpuEngine: tensor size mismatch for " + name);
  }
  dst = static_cast<float *>(fab_.alloc(r, expected_n * sizeof(float)));
  fab_.compute(r).memcpy(dst, tmp.data(), expected_n * sizeof(float)).wait();
}

void Ling33GpuEngine::upload_bf16_vec(size_t r, const model::Checkpoint &ck, const std::string &name,
                                      size_t expected_n, bf16 *&dst) {
  std::vector<float> tmp = load_tensor_f32(ck, name);
  if (tmp.size() != expected_n) {
    throw std::runtime_error("Ling33GpuEngine: bf16 tensor size mismatch for " + name);
  }
  std::vector<uint16_t> b16(expected_n);
  for (size_t i = 0; i < expected_n; ++i) b16[i] = host_f32_to_bf16(tmp[i]);
  dst = static_cast<bf16 *>(fab_.alloc(r, expected_n * sizeof(bf16)));
  fab_.compute(r).memcpy(dst, b16.data(), expected_n * sizeof(bf16)).wait();
}

void Ling33GpuEngine::upload_q8_from_f32(size_t r, const std::vector<float> &w_f32, int rows, int cols,
                                         Q8MatDev &dst, int row_begin, int row_count) {
  if (w_f32.size() != static_cast<size_t>(rows) * static_cast<size_t>(cols)) {
    throw std::runtime_error("Ling33GpuEngine: matrix size mismatch in upload_q8_from_f32");
  }
  const int take = (row_count > 0) ? row_count : rows;
  if (row_begin < 0 || row_begin + take > rows) {
    throw std::out_of_range("Ling33GpuEngine: row slice OOB");
  }
  std::vector<int8_t> q8(static_cast<size_t>(take) * static_cast<size_t>(cols));
  std::vector<float> sc(static_cast<size_t>(take));
  quantize_trunk_q8_row(w_f32.data() + static_cast<size_t>(row_begin) * static_cast<size_t>(cols),
                        take, cols, q8.data(), sc.data());
  dst.rows = take;
  dst.cols = cols;
  dst.q8 = static_cast<int8_t *>(fab_.alloc(r, q8.size() * sizeof(int8_t)));
  dst.sc = static_cast<float *>(fab_.alloc(r, sc.size() * sizeof(float)));
  auto &q = fab_.compute(r);
  q.memcpy(dst.q8, q8.data(), q8.size() * sizeof(int8_t));
  q.memcpy(dst.sc, sc.data(), sc.size() * sizeof(float));
  q.wait();
}

void Ling33GpuEngine::upload_q8_linear(size_t r, const model::Checkpoint &ck, const std::string &prefix,
                                       int rows, int cols, Q8MatDev &dst, bool raw_tensor,
                                       int row_begin, int row_count) {
  std::vector<float> w_f32 = raw_tensor ? load_tensor_f32(ck, prefix) : load_linear_f32(ck, prefix);
  upload_q8_from_f32(r, w_f32, rows, cols, dst, row_begin, row_count);
}

void Ling33GpuEngine::upload_q8_gate_up(size_t r, const model::Checkpoint &ck,
                                        const std::string &gate_prefix, const std::string &up_prefix,
                                        int inter, int hidden, Q8MatDev &dst) {
  std::vector<float> wg = load_linear_f32(ck, gate_prefix);
  std::vector<float> wu = load_linear_f32(ck, up_prefix);
  const size_t half = static_cast<size_t>(inter) * static_cast<size_t>(hidden);
  if (wg.size() != half || wu.size() != half) {
    throw std::runtime_error("Ling33GpuEngine: gate/up shape mismatch for " + gate_prefix);
  }
  std::vector<float> gu(2u * half);
  std::memcpy(gu.data(), wg.data(), half * sizeof(float));
  std::memcpy(gu.data() + half, wu.data(), half * sizeof(float));
  upload_q8_from_f32(r, gu, 2 * inter, hidden, dst);
}

void Ling33GpuEngine::load_weights(const model::Checkpoint &ck) {
  const size_t emb_elems = static_cast<size_t>(cfg_.vocab) * static_cast<size_t>(cfg_.hidden);
  embed_stage_host_ = static_cast<uint16_t *>(fab_.alloc_host(static_cast<size_t>(max_buf_rows_) * static_cast<size_t>(cfg_.hidden) * sizeof(uint16_t)));
  {
    std::vector<float> emb_f32 = load_tensor_f32(ck, "model.word_embeddings.weight");
    if (emb_f32.size() != emb_elems) {
      throw std::runtime_error("Ling33GpuEngine: word_embeddings size mismatch");
    }
    if (opt_.cpu_embed) {
      embed_host_bf16_ = static_cast<uint16_t *>(fab_.alloc_host(emb_elems * sizeof(uint16_t)));
      for (size_t i = 0; i < emb_elems; ++i) embed_host_bf16_[i] = host_f32_to_bf16(emb_f32[i]);
    } else {
      std::vector<uint16_t> tmp(emb_elems);
      for (size_t i = 0; i < emb_elems; ++i) tmp[i] = host_f32_to_bf16(emb_f32[i]);
      for (int r = 0; r < tp_; ++r) {
        ranks_[static_cast<size_t>(r)].embed_dev = static_cast<bf16 *>(fab_.alloc(static_cast<size_t>(r), emb_elems * sizeof(bf16)));
        fab_.compute(static_cast<size_t>(r)).memcpy(ranks_[static_cast<size_t>(r)].embed_dev, tmp.data(), emb_elems * sizeof(bf16)).wait();
      }
    }
  }

  const int nh = cfg_.num_attention_heads;
  const int hd = cfg_.head_dim;
  const int proj_dim = nh * hd;
  const int shared_inter = cfg_.moe_shared_intermediate * cfg_.n_shared_experts;
  const int max_inter = std::max(cfg_.dense_intermediate, shared_inter);
  const int vpc = (cfg_.vocab + tp_ - 1) / tp_;
  const int kv_row_bytes = opt_.kv_int4 ? ((cfg_.kv_lora_rank + cfg_.qk_rope_head_dim) / 2)
                                        : (cfg_.kv_lora_rank + cfg_.qk_rope_head_dim);

  for (int r = 0; r < tp_; ++r) {
    const size_t ur = static_cast<size_t>(r);
    auto &rs = ranks_[ur];
    auto &q = fab_.compute(ur);
    rs.rank = r;
    rs.iq_tables = upload_ling33_iq_tables(q);
    rs.vocab_begin = r * vpc;
    rs.vocab_shard = std::max(0, std::min(vpc, cfg_.vocab - rs.vocab_begin));

    const size_t R = static_cast<size_t>(max_buf_rows_);
    const size_t Rd = static_cast<size_t>(opt_.max_rows);
    const size_t H = static_cast<size_t>(cfg_.hidden);
    const size_t P = static_cast<size_t>(proj_dim);

    // C06: Split-K scratch (`kFaSplitHi = 64`) & C07: Expert binning scratch
    rs.d_attn_split = static_cast<float *>(fab_.alloc(ur, Rd * static_cast<size_t>(nh) * static_cast<size_t>(kFaSplitHi) * 512u * sizeof(float)));
    rs.part_m = static_cast<float *>(fab_.alloc(ur, Rd * static_cast<size_t>(nh) * static_cast<size_t>(kFaSplitHi) * sizeof(float)));
    rs.part_l = static_cast<float *>(fab_.alloc(ur, Rd * static_cast<size_t>(nh) * static_cast<size_t>(kFaSplitHi) * sizeof(float)));
    rs.bins_dev = static_cast<Ling33ExpertBins *>(fab_.alloc(ur, sizeof(Ling33ExpertBins)));

    rs.h_cur = static_cast<bf16 *>(fab_.alloc(ur, R * H * sizeof(bf16)));
    rs.h_norm = static_cast<bf16 *>(fab_.alloc(ur, R * H * sizeof(bf16)));
    if (cfg_.hadamard_block > 0) {
      rs.h_norm_rot = static_cast<bf16 *>(fab_.alloc(ur, R * H * sizeof(bf16)));
    }
    rs.kda_out = static_cast<bf16 *>(fab_.alloc(ur, R * P * sizeof(bf16)));
    rs.q_buf = static_cast<bf16 *>(fab_.alloc(ur, R * P * sizeof(bf16)));
    rs.k_buf = static_cast<bf16 *>(fab_.alloc(ur, R * P * sizeof(bf16)));
    rs.v_buf = static_cast<bf16 *>(fab_.alloc(ur, R * P * sizeof(bf16)));
    rs.f_buf = static_cast<bf16 *>(fab_.alloc(ur, R * P * sizeof(bf16)));
    rs.g_buf = static_cast<bf16 *>(fab_.alloc(ur, R * P * sizeof(bf16)));
    rs.b_bf16 = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(nh) * sizeof(bf16)));
    rs.b_f32 = static_cast<float *>(fab_.alloc(ur, R * static_cast<size_t>(nh) * sizeof(float)));
    rs.csa_q_lat = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(cfg_.q_lora_rank) * sizeof(bf16)));
    rs.csa_q_b = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(nh * cfg_.qk_head_dim()) * sizeof(bf16)));
    rs.csa_q_abs = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(nh * cfg_.kv_lora_rank) * sizeof(bf16)));
    rs.csa_q_pe = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(nh * cfg_.qk_rope_head_dim) * sizeof(bf16)));
    rs.csa_kv_all = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(cfg_.kv_lora_rank + cfg_.qk_rope_head_dim) * sizeof(bf16)));
    rs.csa_kv_lat = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(cfg_.kv_lora_rank) * sizeof(bf16)));
    rs.csa_k_pe = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(cfg_.qk_rope_head_dim) * sizeof(bf16)));
    rs.csa_ctx_lat = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(nh * cfg_.kv_lora_rank) * sizeof(bf16)));
    rs.csa_ctx_v = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(nh * cfg_.v_head_dim) * sizeof(bf16)));
    rs.csa_g = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(nh) * sizeof(bf16)));
    rs.mlp_gu = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(2 * max_inter) * sizeof(bf16)));
    rs.mlp_act = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(max_inter) * sizeof(bf16)));
    rs.router_logits = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(cfg_.n_routed_experts) * sizeof(bf16)));
    rs.topk_ids = static_cast<int32_t *>(fab_.alloc(ur, R * static_cast<size_t>(cfg_.topk) * sizeof(int32_t)));
    rs.topk_w = static_cast<float *>(fab_.alloc(ur, R * static_cast<size_t>(cfg_.topk) * sizeof(float)));
    rs.moe_act = static_cast<bf16 *>(fab_.alloc(ur, R * static_cast<size_t>(cfg_.topk) * static_cast<size_t>(cfg_.moe_intermediate) * sizeof(bf16)));
    rs.moe_part = static_cast<float *>(fab_.alloc(ur, R * H * sizeof(float)));
    rs.logits_bf16 = static_cast<bf16 *>(fab_.alloc(ur, Rd * static_cast<size_t>(std::max(1, rs.vocab_shard)) * sizeof(bf16)));
    rs.logits_f32 = static_cast<float *>(fab_.alloc(ur, Rd * static_cast<size_t>(std::max(1, rs.vocab_shard)) * sizeof(float)));
    rs.slots_dev = static_cast<int32_t *>(fab_.alloc(ur, R * sizeof(int32_t)));
    rs.pos_dev = static_cast<int32_t *>(fab_.alloc(ur, R * sizeof(int32_t)));
    rs.rope_cos_dev = static_cast<float *>(fab_.alloc(ur, R * static_cast<size_t>(cfg_.qk_rope_head_dim / 2) * sizeof(float)));
    rs.rope_sin_dev = static_cast<float *>(fab_.alloc(ur, R * static_cast<size_t>(cfg_.qk_rope_head_dim / 2) * sizeof(float)));

    const size_t wire_q8_bytes = R * H * sizeof(int8_t);
    const size_t wire_sc_bytes = R * (H / 32u) * sizeof(uint16_t);
    if (fab_.all_direct_peer() && tp_ > 1) {
      rs.wire_q8 = static_cast<int8_t *>(fab_.alloc_mailbox(ur, wire_q8_bytes));
      rs.wire_sc = static_cast<uint16_t *>(fab_.alloc_mailbox(ur, wire_sc_bytes));
    } else {
      rs.wire_q8 = static_cast<int8_t *>(fab_.alloc_host(wire_q8_bytes));
      rs.wire_sc = static_cast<uint16_t *>(fab_.alloc_host(wire_sc_bytes));
    }
    if (tp_ > 1) {
      rs.wire_rx_q8 = static_cast<int8_t *>(fab_.alloc(ur, static_cast<size_t>(tp_) * wire_q8_bytes));
      rs.wire_rx_sc = static_cast<uint16_t *>(fab_.alloc(ur, static_cast<size_t>(tp_) * wire_sc_bytes));
    }

    upload_f32_vec(ur, ck, "model.norm.weight", H, rs.final_norm);
    if (rs.vocab_shard > 0) {
      upload_q8_linear(ur, ck, "lm_head.weight", cfg_.vocab, cfg_.hidden, rs.lm_head_shard,
                       /*raw_tensor=*/true, rs.vocab_begin, rs.vocab_shard);
    }

    rs.layers.resize(static_cast<size_t>(cfg_.layers));
    rs.kda_q_conv.assign(static_cast<size_t>(cfg_.layers), nullptr);
    rs.kda_k_conv.assign(static_cast<size_t>(cfg_.layers), nullptr);
    rs.kda_v_conv.assign(static_cast<size_t>(cfg_.layers), nullptr);
    rs.kda_rec.assign(static_cast<size_t>(cfg_.layers), nullptr);
    rs.csa_kv_i8.assign(static_cast<size_t>(cfg_.layers), nullptr);
    rs.csa_kv_sc.assign(static_cast<size_t>(cfg_.layers), nullptr);

    for (int l = 0; l < cfg_.layers; ++l) {
      auto &ld = rs.layers[static_cast<size_t>(l)];
      const std::string lp = "model.layers." + std::to_string(l);
      const std::string ap = lp + ".attention";
      ld.is_kda = cfg_.is_kda_layer(l);
      ld.is_moe = cfg_.is_moe_layer(l);

      upload_f32_vec(ur, ck, lp + ".input_layernorm.weight", H, ld.input_norm);
      upload_f32_vec(ur, ck, lp + ".post_attention_layernorm.weight", H, ld.post_norm);

      if (ld.is_kda) {
        upload_q8_linear(ur, ck, ap + ".q_proj", proj_dim, cfg_.hidden, ld.kda_q);
        upload_q8_linear(ur, ck, ap + ".k_proj", proj_dim, cfg_.hidden, ld.kda_k);
        upload_q8_linear(ur, ck, ap + ".v_proj", proj_dim, cfg_.hidden, ld.kda_v);
        upload_q8_linear(ur, ck, ap + ".f_proj", proj_dim, cfg_.hidden, ld.kda_f);
        upload_q8_linear(ur, ck, ap + ".g_proj", proj_dim, cfg_.hidden, ld.kda_g);
        upload_q8_linear(ur, ck, ap + ".o_proj", cfg_.hidden, proj_dim, ld.kda_o);
        upload_q8_linear(ur, ck, ap + ".b_proj.weight", nh, cfg_.hidden, ld.kda_b, /*raw_tensor=*/true);

        upload_f32_vec(ur, ck, ap + ".q_conv1d.weight", P * static_cast<size_t>(cfg_.short_conv_kernel_size), ld.kda_q_conv_w);
        upload_f32_vec(ur, ck, ap + ".k_conv1d.weight", P * static_cast<size_t>(cfg_.short_conv_kernel_size), ld.kda_k_conv_w);
        upload_f32_vec(ur, ck, ap + ".v_conv1d.weight", P * static_cast<size_t>(cfg_.short_conv_kernel_size), ld.kda_v_conv_w);
        upload_f32_vec(ur, ck, ap + ".A_log", static_cast<size_t>(nh), ld.kda_a_log);
        {
          std::vector<float> dt = load_tensor_f32(ck, ap + ".dt_bias");
          if (static_cast<int>(dt.size()) == nh) ld.kda_dt_per_head = true;
          else if (static_cast<int>(dt.size()) == proj_dim) ld.kda_dt_per_head = false;
          else throw std::runtime_error("Ling33GpuEngine: unexpected dt_bias size at layer " + std::to_string(l));
          ld.kda_dt_bias = static_cast<float *>(fab_.alloc(ur, dt.size() * sizeof(float)));
          q.memcpy(ld.kda_dt_bias, dt.data(), dt.size() * sizeof(float)).wait();
        }
        upload_f32_vec(ur, ck, ap + ".o_norm.weight", static_cast<size_t>(hd), ld.kda_o_norm);

        const size_t cs_bytes = static_cast<size_t>(opt_.slots) * P * 4u * sizeof(float);
        const size_t rec_bytes = static_cast<size_t>(opt_.slots) * static_cast<size_t>(nh) * 128u * 128u * sizeof(float);
        rs.kda_q_conv[static_cast<size_t>(l)] = static_cast<float *>(fab_.alloc(ur, cs_bytes));
        rs.kda_k_conv[static_cast<size_t>(l)] = static_cast<float *>(fab_.alloc(ur, cs_bytes));
        rs.kda_v_conv[static_cast<size_t>(l)] = static_cast<float *>(fab_.alloc(ur, cs_bytes));
        rs.kda_rec[static_cast<size_t>(l)] = static_cast<float *>(fab_.alloc(ur, rec_bytes));
        q.memset(rs.kda_q_conv[static_cast<size_t>(l)], 0, cs_bytes);
        q.memset(rs.kda_k_conv[static_cast<size_t>(l)], 0, cs_bytes);
        q.memset(rs.kda_v_conv[static_cast<size_t>(l)], 0, cs_bytes);
        q.memset(rs.kda_rec[static_cast<size_t>(l)], 0, rec_bytes);
      } else {
        upload_q8_linear(ur, ck, ap + ".q_a_proj", cfg_.q_lora_rank, cfg_.hidden, ld.csa_q_a);
        upload_f32_vec(ur, ck, ap + ".q_a_layernorm.weight", static_cast<size_t>(cfg_.q_lora_rank), ld.csa_q_a_norm);
        upload_q8_linear(ur, ck, ap + ".q_b_proj", nh * cfg_.qk_head_dim(), cfg_.q_lora_rank, ld.csa_q_b);
        upload_q8_linear(ur, ck, ap + ".kv_a_proj_with_mqa", cfg_.kv_lora_rank + cfg_.qk_rope_head_dim, cfg_.hidden, ld.csa_kv_a);
        upload_f32_vec(ur, ck, ap + ".kv_a_layernorm.weight", static_cast<size_t>(cfg_.kv_lora_rank), ld.csa_kv_a_norm);
        upload_bf16_vec(ur, ck, ap + ".w_kc", static_cast<size_t>(nh) * static_cast<size_t>(cfg_.qk_nope_head_dim) * static_cast<size_t>(cfg_.kv_lora_rank), ld.csa_w_kc);
        upload_bf16_vec(ur, ck, ap + ".w_vc", static_cast<size_t>(nh) * static_cast<size_t>(cfg_.kv_lora_rank) * static_cast<size_t>(cfg_.v_head_dim), ld.csa_w_vc);
        upload_q8_linear(ur, ck, ap + ".g_proj.weight", nh, cfg_.hidden, ld.csa_g, /*raw_tensor=*/true);
        upload_q8_linear(ur, ck, ap + ".dense", cfg_.hidden, nh * cfg_.v_head_dim, ld.csa_dense);

        const size_t kv_bytes = static_cast<size_t>(opt_.slots) * static_cast<size_t>(opt_.max_ctx) * static_cast<size_t>(kv_row_bytes);
        const size_t sc_bytes = static_cast<size_t>(opt_.slots) * static_cast<size_t>(opt_.max_ctx) * sizeof(uint16_t);
        rs.csa_kv_i8[static_cast<size_t>(l)] = static_cast<int8_t *>(fab_.alloc(ur, kv_bytes));
        rs.csa_kv_sc[static_cast<size_t>(l)] = static_cast<uint16_t *>(fab_.alloc(ur, sc_bytes));
        q.memset(rs.csa_kv_i8[static_cast<size_t>(l)], 0, kv_bytes);
        q.memset(rs.csa_kv_sc[static_cast<size_t>(l)], 0, sc_bytes);
      }

      if (!ld.is_moe) {
        upload_q8_gate_up(ur, ck, lp + ".mlp.gate_proj", lp + ".mlp.up_proj", cfg_.dense_intermediate, cfg_.hidden, ld.dense_gu);
        upload_q8_linear(ur, ck, lp + ".mlp.down_proj", cfg_.hidden, cfg_.dense_intermediate, ld.dense_dn);
      } else {
        const std::string sp = lp + ".mlp.shared_experts";
        upload_q8_gate_up(ur, ck, sp + ".gate_proj", sp + ".up_proj", shared_inter, cfg_.hidden, ld.dense_gu);
        upload_q8_linear(ur, ck, sp + ".down_proj", cfg_.hidden, shared_inter, ld.dense_dn);
        upload_q8_linear(ur, ck, lp + ".mlp.gate.weight", cfg_.n_routed_experts, cfg_.hidden, ld.router_w, /*raw_tensor=*/true);
        upload_f32_vec(ur, ck, lp + ".mlp.gate.expert_bias", static_cast<size_t>(cfg_.n_routed_experts), ld.router_bias);

        auto host_exp = load_ling33_layer_experts_rank(ck, cfg_, l, r, tp_, true);
        ld.fmt = host_exp.fmt;
        ld.exp_begin = host_exp.expert_begin;
        const int hot_n = std::min(host_exp.expert_count, std::max(0, plan_.hot_experts_per_layer_per_card));
        const int cold_n = host_exp.expert_count - hot_n;
        ld.exp_hot_count = hot_n;
        ld.exp_cold_count = cold_n;

        if (ld.fmt.gu_fmt == Ling33ExpertFmt::int4_g128) {
          const size_t gu_pk_per_exp = host_exp.gu_int4_qw.size() / static_cast<size_t>(host_exp.expert_count);
          const size_t gu_sc_per_exp = host_exp.gu_int4_sc.size() / static_cast<size_t>(host_exp.expert_count);
          const size_t dn_pk_per_exp = host_exp.dn_int4_qw.size() / static_cast<size_t>(host_exp.expert_count);
          const size_t dn_sc_per_exp = host_exp.dn_int4_sc.size() / static_cast<size_t>(host_exp.expert_count);
          if (hot_n > 0) {
            ld.gu_int4_pk = static_cast<uint32_t *>(fab_.alloc(ur, static_cast<size_t>(hot_n) * gu_pk_per_exp * sizeof(uint32_t)));
            ld.gu_int4_sc = static_cast<uint16_t *>(fab_.alloc(ur, static_cast<size_t>(hot_n) * gu_sc_per_exp * sizeof(uint16_t)));
            ld.dn_int4_pk = static_cast<uint32_t *>(fab_.alloc(ur, static_cast<size_t>(hot_n) * dn_pk_per_exp * sizeof(uint32_t)));
            ld.dn_int4_sc = static_cast<uint16_t *>(fab_.alloc(ur, static_cast<size_t>(hot_n) * dn_sc_per_exp * sizeof(uint16_t)));
            q.memcpy(ld.gu_int4_pk, host_exp.gu_int4_qw.data(), static_cast<size_t>(hot_n) * gu_pk_per_exp * sizeof(uint32_t));
            q.memcpy(ld.gu_int4_sc, host_exp.gu_int4_sc.data(), static_cast<size_t>(hot_n) * gu_sc_per_exp * sizeof(uint16_t));
            q.memcpy(ld.dn_int4_pk, host_exp.dn_int4_qw.data(), static_cast<size_t>(hot_n) * dn_pk_per_exp * sizeof(uint32_t));
            q.memcpy(ld.dn_int4_sc, host_exp.dn_int4_sc.data(), static_cast<size_t>(hot_n) * dn_sc_per_exp * sizeof(uint16_t));
          }
          if (cold_n > 0) {
            ld.cold_gu_int4_pk_host = static_cast<uint32_t *>(fab_.alloc_host(static_cast<size_t>(cold_n) * gu_pk_per_exp * sizeof(uint32_t)));
            ld.cold_gu_int4_sc_host = static_cast<uint16_t *>(fab_.alloc_host(static_cast<size_t>(cold_n) * gu_sc_per_exp * sizeof(uint16_t)));
            ld.cold_dn_int4_pk_host = static_cast<uint32_t *>(fab_.alloc_host(static_cast<size_t>(cold_n) * dn_pk_per_exp * sizeof(uint32_t)));
            ld.cold_dn_int4_sc_host = static_cast<uint16_t *>(fab_.alloc_host(static_cast<size_t>(cold_n) * dn_sc_per_exp * sizeof(uint16_t)));
            std::memcpy(ld.cold_gu_int4_pk_host, host_exp.gu_int4_qw.data() + static_cast<size_t>(hot_n) * gu_pk_per_exp, static_cast<size_t>(cold_n) * gu_pk_per_exp * sizeof(uint32_t));
            std::memcpy(ld.cold_gu_int4_sc_host, host_exp.gu_int4_sc.data() + static_cast<size_t>(hot_n) * gu_sc_per_exp, static_cast<size_t>(cold_n) * gu_sc_per_exp * sizeof(uint16_t));
            std::memcpy(ld.cold_dn_int4_pk_host, host_exp.dn_int4_qw.data() + static_cast<size_t>(hot_n) * dn_pk_per_exp, static_cast<size_t>(cold_n) * dn_pk_per_exp * sizeof(uint32_t));
            std::memcpy(ld.cold_dn_int4_sc_host, host_exp.dn_int4_sc.data() + static_cast<size_t>(hot_n) * dn_sc_per_exp, static_cast<size_t>(cold_n) * dn_sc_per_exp * sizeof(uint16_t));
          }
        } else if (ling33_fmt_is_iq(ld.fmt.gu_fmt)) {
          const size_t gu_u16_per_exp = host_exp.gu_iq_soa16.size() / static_cast<size_t>(host_exp.expert_count);
          const size_t dn_u16_per_exp = host_exp.dn_iq_soa16.size() / static_cast<size_t>(host_exp.expert_count);
          if (hot_n > 0) {
            ld.gu_iq_soa16 = static_cast<uint16_t *>(fab_.alloc(ur, static_cast<size_t>(hot_n) * gu_u16_per_exp * sizeof(uint16_t)));
            ld.dn_iq_soa16 = static_cast<uint16_t *>(fab_.alloc(ur, static_cast<size_t>(hot_n) * dn_u16_per_exp * sizeof(uint16_t)));
            q.memcpy(ld.gu_iq_soa16, host_exp.gu_iq_soa16.data(), static_cast<size_t>(hot_n) * gu_u16_per_exp * sizeof(uint16_t));
            q.memcpy(ld.dn_iq_soa16, host_exp.dn_iq_soa16.data(), static_cast<size_t>(hot_n) * dn_u16_per_exp * sizeof(uint16_t));
          }
          if (cold_n > 0) {
            ld.cold_gu_iq_host = static_cast<uint16_t *>(fab_.alloc_host(static_cast<size_t>(cold_n) * gu_u16_per_exp * sizeof(uint16_t)));
            ld.cold_dn_iq_host = static_cast<uint16_t *>(fab_.alloc_host(static_cast<size_t>(cold_n) * dn_u16_per_exp * sizeof(uint16_t)));
            std::memcpy(ld.cold_gu_iq_host, host_exp.gu_iq_soa16.data() + static_cast<size_t>(hot_n) * gu_u16_per_exp,
                        static_cast<size_t>(cold_n) * gu_u16_per_exp * sizeof(uint16_t));
            std::memcpy(ld.cold_dn_iq_host, host_exp.dn_iq_soa16.data() + static_cast<size_t>(hot_n) * dn_u16_per_exp,
                        static_cast<size_t>(cold_n) * dn_u16_per_exp * sizeof(uint16_t));
          }
        }
      }
      q.wait();
    }
  }

  const size_t R = static_cast<size_t>(max_buf_rows_);
  const size_t H = static_cast<size_t>(cfg_.hidden);
  std::vector<const int8_t *> q8_ptrs(static_cast<size_t>(tp_));
  std::vector<const uint16_t *> sc_ptrs(static_cast<size_t>(tp_));
  for (int r = 0; r < tp_; ++r) {
    q8_ptrs[static_cast<size_t>(r)] = ranks_[static_cast<size_t>(r)].wire_q8;
    sc_ptrs[static_cast<size_t>(r)] = ranks_[static_cast<size_t>(r)].wire_sc;
  }
  for (int r = 0; r < tp_; ++r) {
    const size_t ur = static_cast<size_t>(r);
    auto &rs = ranks_[ur];
    rs.peer_q8_dev = static_cast<const int8_t **>(fab_.alloc(ur, static_cast<size_t>(tp_) * sizeof(int8_t *)));
    rs.peer_sc_dev = static_cast<const uint16_t **>(fab_.alloc(ur, static_cast<size_t>(tp_) * sizeof(uint16_t *)));
    fab_.compute(ur).memcpy(rs.peer_q8_dev, q8_ptrs.data(), static_cast<size_t>(tp_) * sizeof(int8_t *));
    fab_.compute(ur).memcpy(rs.peer_sc_dev, sc_ptrs.data(), static_cast<size_t>(tp_) * sizeof(uint16_t *));
    if (tp_ > 1) {
      std::vector<const int8_t *> rx_q8_ptrs(static_cast<size_t>(tp_));
      std::vector<const uint16_t *> rx_sc_ptrs(static_cast<size_t>(tp_));
      for (int p = 0; p < tp_; ++p) {
        rx_q8_ptrs[static_cast<size_t>(p)] = rs.wire_rx_q8 + static_cast<size_t>(p) * R * H;
        rx_sc_ptrs[static_cast<size_t>(p)] = rs.wire_rx_sc + static_cast<size_t>(p) * R * (H / 32u);
      }
      rs.peer_rx_q8_dev = static_cast<const int8_t **>(fab_.alloc(ur, static_cast<size_t>(tp_) * sizeof(int8_t *)));
      rs.peer_rx_sc_dev = static_cast<const uint16_t **>(fab_.alloc(ur, static_cast<size_t>(tp_) * sizeof(uint16_t *)));
      fab_.compute(ur).memcpy(rs.peer_rx_q8_dev, rx_q8_ptrs.data(), static_cast<size_t>(tp_) * sizeof(int8_t *));
      fab_.compute(ur).memcpy(rs.peer_rx_sc_dev, rx_sc_ptrs.data(), static_cast<size_t>(tp_) * sizeof(uint16_t *));
    }
    fab_.compute(ur).wait();
  }
  if (opt_.release_weight_page_cache) {
    std::vector<std::string> shard_paths;
    shard_paths.reserve(ck.shards().size());
    for (const auto &sh : ck.shards()) {
      if (sh.path.size() >= 12 && sh.path.compare(sh.path.size() - 12, 12, ".safetensors") == 0)
        shard_paths.push_back(sh.path);
    }
    util::PageCacheReleaseOptions pco;
    pco.skip_mmap_backed = true;
    pco.skip_open_fds = true;
    const auto pst = util::release_weight_files_page_cache(shard_paths, pco);
    std::fprintf(stderr,
                 "ling33: released OS weight page cache (%zu/%zu shards, %.2f GiB; skipped mmap=%zu open=%zu excl=%zu)\n",
                 pst.files_released, shard_paths.size(),
                 static_cast<double>(pst.bytes_released) / 1073741824.0,
                 pst.files_skipped_mmap, pst.files_skipped_open_fd, pst.files_skipped_excluded);
  }
}

void Ling33GpuEngine::begin(int slot) {
  if (slot < 0 || slot >= opt_.slots) throw std::out_of_range("Ling33GpuEngine::begin: slot OOB");
  slot_pos_[static_cast<size_t>(slot)] = 0;
  const size_t P = static_cast<size_t>(cfg_.num_attention_heads) * static_cast<size_t>(cfg_.head_dim);
  const size_t cs_slot_bytes = P * 4u * sizeof(float);
  const size_t rec_slot_bytes = static_cast<size_t>(cfg_.num_attention_heads) * 128u * 128u * sizeof(float);

  for (int r = 0; r < tp_; ++r) {
    auto &rs = ranks_[static_cast<size_t>(r)];
    auto &q = fab_.compute(static_cast<size_t>(r));
    for (int l = 0; l < cfg_.layers; ++l) {
      if (rs.kda_q_conv[static_cast<size_t>(l)]) {
        q.memset(rs.kda_q_conv[static_cast<size_t>(l)] + static_cast<size_t>(slot) * P * 4u, 0, cs_slot_bytes);
        q.memset(rs.kda_k_conv[static_cast<size_t>(l)] + static_cast<size_t>(slot) * P * 4u, 0, cs_slot_bytes);
        q.memset(rs.kda_v_conv[static_cast<size_t>(l)] + static_cast<size_t>(slot) * P * 4u, 0, cs_slot_bytes);
        q.memset(rs.kda_rec[static_cast<size_t>(l)] + static_cast<size_t>(slot) * static_cast<size_t>(cfg_.num_attention_heads) * 128u * 128u, 0, rec_slot_bytes);
      }
    }
    q.wait();
  }
}

void Ling33GpuEngine::stage_embeddings_to_ranks(const int32_t *tokens, int rows) {
  const size_t H = static_cast<size_t>(cfg_.hidden);
  bool any_host_staged = opt_.cpu_embed && embed_host_bf16_;
  for (int i = 0; i < rows; ++i) {
    const int32_t tok = tokens[i];
    if (tok >= cfg_.vocab) {
      if (!vision_hook_ || !vision_hook_->lookup_embedding(tok, embed_stage_host_ + static_cast<size_t>(i) * H)) {
        throw std::out_of_range("Ling33GpuEngine: virtual vision token lookup failed");
      }
      any_host_staged = true;
    } else if (tok < 0) {
      throw std::out_of_range("Ling33GpuEngine: negative token id");
    } else if (opt_.cpu_embed && embed_host_bf16_) {
      std::memcpy(embed_stage_host_ + static_cast<size_t>(i) * H,
                  embed_host_bf16_ + static_cast<size_t>(tok) * H, H * sizeof(uint16_t));
    }
  }

  for (int r = 0; r < tp_; ++r) {
    auto &rs = ranks_[static_cast<size_t>(r)];
    auto &q = fab_.compute(static_cast<size_t>(r));
    if (opt_.cpu_embed && embed_host_bf16_) {
      q.memcpy(rs.h_cur, embed_stage_host_, static_cast<size_t>(rows) * H * sizeof(bf16));
    } else {
      for (int i = 0; i < rows; ++i) {
        const int32_t tok = tokens[i];
        if (tok >= cfg_.vocab && any_host_staged) {
          q.memcpy(rs.h_cur + static_cast<size_t>(i) * H, embed_stage_host_ + static_cast<size_t>(i) * H, H * sizeof(bf16));
        } else {
          q.memcpy(rs.h_cur + static_cast<size_t>(i) * H, rs.embed_dev + static_cast<size_t>(tok) * H, H * sizeof(bf16));
        }
      }
    }
  }
}

int Ling33GpuEngine::choose_splitk_bucket(int max_pos) const {
  if (max_pos < 512) return 0;  // single-pass CSA MLA below 512 tokens
  int ns = 2;
  const int want = (max_pos + 255) / 256;
  while (ns < kFaSplitHi && ns < want) ns <<= 1;
  return std::min(ns, kFaSplitHi);
}

void Ling33GpuEngine::enqueue_decode_layer_local(int r, int l, int rows, int split_k, bool spec_tape_mode, int spec_slot) {
  auto &rs = ranks_[static_cast<size_t>(r)];
  auto &ld = rs.layers[static_cast<size_t>(l)];
  auto &q = fab_.compute(static_cast<size_t>(r));
  const int nh = cfg_.num_attention_heads;
  const int proj_dim = nh * cfg_.head_dim;
  const int shared_inter = cfg_.moe_shared_intermediate * cfg_.n_shared_experts;
  const float csa_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.qk_head_dim()));

  k_ling33_rmsnorm_bf16(q, rows, cfg_.hidden, rs.h_cur, nullptr, ld.input_norm, rs.h_norm, cfg_.rms_eps);

  if (ld.is_kda) {
    k_ling33_dense_q8_gemv_esimd(q, rows, proj_dim, cfg_.hidden, rs.h_norm, ld.kda_q.q8, ld.kda_q.sc, rs.q_buf, false, true);
    k_ling33_dense_q8_gemv_esimd(q, rows, proj_dim, cfg_.hidden, rs.h_norm, ld.kda_k.q8, ld.kda_k.sc, rs.k_buf, false, true);
    k_ling33_dense_q8_gemv_esimd(q, rows, proj_dim, cfg_.hidden, rs.h_norm, ld.kda_v.q8, ld.kda_v.sc, rs.v_buf, false, true);
    k_ling33_dense_q8_gemv_esimd(q, rows, proj_dim, cfg_.hidden, rs.h_norm, ld.kda_f.q8, ld.kda_f.sc, rs.f_buf, false, true);
    k_ling33_dense_q8_gemv_esimd(q, rows, proj_dim, cfg_.hidden, rs.h_norm, ld.kda_g.q8, ld.kda_g.sc, rs.g_buf, false, true);
    k_ling33_dense_q8_gemv_esimd(q, rows, nh, cfg_.hidden, rs.h_norm, ld.kda_b.q8, ld.kda_b.sc, rs.b_bf16, false, true);
    launch_bf16_to_f32(q, rs.b_bf16, rs.b_f32, static_cast<int64_t>(rows) * nh);

    if (spec_tape_mode) {
      // C08: Speculative Verify Tape (`spec_ssm_log`): read-only on committed KDA state!
      k_ling33_kda_spec_tape_esimd(q, spec_slot, rows, rs.parent_dev, nh, cfg_.head_dim, cfg_.short_conv_kernel_size, ld.kda_dt_per_head,
                                   rs.q_buf, rs.k_buf, rs.v_buf, rs.f_buf, rs.b_f32, rs.g_buf,
                                   ld.kda_q_conv_w, ld.kda_k_conv_w, ld.kda_v_conv_w,
                                   ld.kda_a_log, ld.kda_dt_bias, ld.kda_o_norm,
                                   rs.kda_q_conv[static_cast<size_t>(l)], rs.kda_k_conv[static_cast<size_t>(l)],
                                   rs.kda_v_conv[static_cast<size_t>(l)], rs.kda_rec[static_cast<size_t>(l)],
                                   rs.kda_q_conv_tape[static_cast<size_t>(l)], rs.kda_k_conv_tape[static_cast<size_t>(l)],
                                   rs.kda_v_conv_tape[static_cast<size_t>(l)], rs.kda_rec_tape[static_cast<size_t>(l)],
                                   rs.kda_out, cfg_.kda_lower_bound, cfg_.rms_eps);
    } else {
      k_ling33_kda_step_esimd(q, rows, rs.slots_dev, nh, cfg_.head_dim, cfg_.short_conv_kernel_size, ld.kda_dt_per_head,
                              rs.q_buf, rs.k_buf, rs.v_buf, rs.f_buf, rs.b_f32, rs.g_buf,
                              ld.kda_q_conv_w, ld.kda_k_conv_w, ld.kda_v_conv_w,
                              ld.kda_a_log, ld.kda_dt_bias, ld.kda_o_norm,
                              rs.kda_q_conv[static_cast<size_t>(l)], rs.kda_k_conv[static_cast<size_t>(l)],
                              rs.kda_v_conv[static_cast<size_t>(l)], rs.kda_rec[static_cast<size_t>(l)],
                              rs.kda_out, cfg_.kda_lower_bound, cfg_.rms_eps);
    }
    k_ling33_dense_q8_gemv_esimd(q, rows, cfg_.hidden, proj_dim, rs.kda_out, ld.kda_o.q8, ld.kda_o.sc, rs.h_cur, true, true);
  } else {
    k_ling33_dense_q8_gemv_esimd(q, rows, cfg_.q_lora_rank, cfg_.hidden, rs.h_norm, ld.csa_q_a.q8, ld.csa_q_a.sc, rs.csa_q_lat, false, true);
    k_ling33_rmsnorm_bf16(q, rows, cfg_.q_lora_rank, rs.csa_q_lat, nullptr, ld.csa_q_a_norm, rs.csa_q_lat, cfg_.rms_eps);
    k_ling33_dense_q8_gemv_esimd(q, rows, nh * cfg_.qk_head_dim(), cfg_.q_lora_rank, rs.csa_q_lat, ld.csa_q_b.q8, ld.csa_q_b.sc, rs.csa_q_b, false, true);
    k_ling33_csa_q_absorb_esimd(q, rows, nh, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, cfg_.kv_lora_rank,
                                rs.csa_q_b, ld.csa_w_kc, rs.csa_q_abs, rs.csa_q_pe);

    k_ling33_dense_q8_gemv_esimd(q, rows, cfg_.kv_lora_rank + cfg_.qk_rope_head_dim, cfg_.hidden, rs.h_norm, ld.csa_kv_a.q8, ld.csa_kv_a.sc, rs.csa_kv_all, false, true);
    for (int i = 0; i < rows; ++i) {
      const size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(cfg_.kv_lora_rank + cfg_.qk_rope_head_dim);
      q.memcpy(rs.csa_kv_lat + static_cast<size_t>(i) * static_cast<size_t>(cfg_.kv_lora_rank),
               rs.csa_kv_all + row_off, static_cast<size_t>(cfg_.kv_lora_rank) * sizeof(bf16));
      q.memcpy(rs.csa_k_pe + static_cast<size_t>(i) * static_cast<size_t>(cfg_.qk_rope_head_dim),
               rs.csa_kv_all + row_off + static_cast<size_t>(cfg_.kv_lora_rank),
               static_cast<size_t>(cfg_.qk_rope_head_dim) * sizeof(bf16));
    }
    k_ling33_rmsnorm_bf16(q, rows, cfg_.kv_lora_rank, rs.csa_kv_lat, nullptr, ld.csa_kv_a_norm, rs.csa_kv_lat, cfg_.rms_eps);
    k_ling33_dense_q8_gemv_esimd(q, rows, nh, cfg_.hidden, rs.h_norm, ld.csa_g.q8, ld.csa_g.sc, rs.csa_g, false, true);

    if (split_k >= 2) {
      // C06: PR #89 Deep-Context Split-K CSA MLA (`kFaSplitHi = 64`)
      k_ling33_csa_mla_splitk_esimd(q, rows, rs.slots_dev, rs.pos_dev, static_cast<int>(opt_.max_ctx),
                                    nh, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim, split_k,
                                    rs.csa_q_abs, rs.csa_q_pe, rs.csa_kv_lat, rs.csa_k_pe, rs.csa_g,
                                    rs.rope_cos_dev, rs.rope_sin_dev,
                                    rs.csa_kv_i8[static_cast<size_t>(l)], rs.csa_kv_sc[static_cast<size_t>(l)],
                                    opt_.kv_int4, csa_scale,
                                    rs.d_attn_split, rs.part_m, rs.part_l, rs.csa_ctx_lat);
    } else {
      k_ling33_csa_mla_step_esimd(q, rows, rs.slots_dev, rs.pos_dev, static_cast<int>(opt_.max_ctx),
                                  nh, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                                  rs.csa_q_abs, rs.csa_q_pe, rs.csa_kv_lat, rs.csa_k_pe, rs.csa_g,
                                  rs.rope_cos_dev, rs.rope_sin_dev,
                                  rs.csa_kv_i8[static_cast<size_t>(l)], rs.csa_kv_sc[static_cast<size_t>(l)],
                                  opt_.kv_int4, csa_scale, rs.csa_ctx_lat);
    }
    k_ling33_csa_v_expand_esimd(q, rows, nh, cfg_.kv_lora_rank, cfg_.v_head_dim,
                                rs.csa_ctx_lat, ld.csa_w_vc, rs.csa_ctx_v);
    k_ling33_dense_q8_gemv_esimd(q, rows, cfg_.hidden, nh * cfg_.v_head_dim, rs.csa_ctx_v, ld.csa_dense.q8, ld.csa_dense.sc, rs.h_cur, true, true);
  }

  k_ling33_rmsnorm_bf16(q, rows, cfg_.hidden, rs.h_cur, nullptr, ld.post_norm, rs.h_norm, cfg_.rms_eps);

  if (!ld.is_moe) {
    k_ling33_dense_q8_gemv_esimd(q, rows, 2 * cfg_.dense_intermediate, cfg_.hidden, rs.h_norm, ld.dense_gu.q8, ld.dense_gu.sc, rs.mlp_gu, false, true);
    k_ling33_swiglu_clamped_bf16(q, rows, cfg_.dense_intermediate, rs.mlp_gu, rs.mlp_act, 0.0f);
    k_ling33_dense_q8_gemv_esimd(q, rows, cfg_.hidden, cfg_.dense_intermediate, rs.mlp_act, ld.dense_dn.q8, ld.dense_dn.sc, rs.h_cur, true, true);
  } else {
    k_ling33_dense_q8_gemv_esimd(q, rows, 2 * shared_inter, cfg_.hidden, rs.h_norm, ld.dense_gu.q8, ld.dense_gu.sc, rs.mlp_gu, false, true);
    k_ling33_swiglu_clamped_bf16(q, rows, shared_inter, rs.mlp_gu, rs.mlp_act, cfg_.shared_limit(l));
    k_ling33_dense_q8_gemv_esimd(q, rows, cfg_.hidden, shared_inter, rs.mlp_act, ld.dense_dn.q8, ld.dense_dn.sc, rs.h_cur, true, true);

    k_ling33_dense_q8_gemv_esimd(q, rows, cfg_.n_routed_experts, cfg_.hidden, rs.h_norm, ld.router_w.q8, ld.router_w.sc, rs.router_logits, false, true);

    const bf16 *moe_x = rs.h_norm;
    if (cfg_.hadamard_block > 0) {
      if (!q.is_in_order()) throw std::invalid_argument("ling33: hadamard_block requires an in-order SYCL queue");
      kernels::hadamard_transform_bf16(q, rs.h_norm, rs.h_norm_rot, rows, cfg_.hidden, cfg_.hadamard_block);
      moe_x = rs.h_norm_rot;
    }
    const float exp_lim = cfg_.expert_limit(l);
    const int exp_tot = ld.exp_hot_count + ld.exp_cold_count;
    if (ld.fmt.gu_fmt == Ling33ExpertFmt::int4_g128 && rows >= 2 && rows <= 16) {
      // C07: Cross-row expert-deduplicated binned MoE verify (loads each unique expert ONCE across all rows!)
      k_ling33_route_and_bin_small(q, rows, cfg_.n_routed_experts, cfg_.n_group, cfg_.topk_group, cfg_.topk,
                                   ld.exp_begin, exp_tot, cfg_.norm_topk_prob, cfg_.routed_scaling_factor,
                                   rs.router_logits, ld.router_bias, rs.topk_ids, rs.topk_w, rs.bins_dev);
      k_ling33_moe_verify_binned_int4_esimd(q, rows, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                                            ld.exp_begin, ld.exp_hot_count, exp_tot, moe_x, rs.bins_dev,
                                            rs.topk_ids, rs.topk_w,
                                            ld.gu_int4_pk, ld.gu_int4_sc, ld.dn_int4_pk, ld.dn_int4_sc,
                                            ld.cold_gu_int4_pk_host, ld.cold_gu_int4_sc_host,
                                            ld.cold_dn_int4_pk_host, ld.cold_dn_int4_sc_host,
                                            rs.moe_act, rs.moe_part, exp_lim, cfg_.hadamard_block);
    } else {
      k_ling33_route_noaux_tc_esimd(q, rows, cfg_.n_routed_experts, cfg_.n_group, cfg_.topk_group, cfg_.topk,
                                    cfg_.norm_topk_prob, cfg_.routed_scaling_factor,
                                    rs.router_logits, ld.router_bias, rs.topk_ids, rs.topk_w);
      if (ld.fmt.gu_fmt == Ling33ExpertFmt::int4_g128) {
        k_ling33_moe_int4_g128_esimd(q, rows, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                                     ld.exp_begin, ld.exp_hot_count, exp_tot, moe_x, rs.topk_ids, rs.topk_w,
                                     ld.gu_int4_pk, ld.gu_int4_sc, ld.dn_int4_pk, ld.dn_int4_sc,
                                     ld.cold_gu_int4_pk_host, ld.cold_gu_int4_sc_host,
                                     ld.cold_dn_int4_pk_host, ld.cold_dn_int4_sc_host,
                                     rs.moe_act, rs.moe_part, exp_lim, cfg_.hadamard_block);
      } else if (ling33_fmt_is_iq(ld.fmt.gu_fmt)) {
        k_ling33_moe_iq_esimd(q, ld.fmt.gu_fmt, rows, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                              ld.exp_begin, ld.exp_hot_count, exp_tot, moe_x, rs.topk_ids, rs.topk_w,
                              ld.gu_iq_soa16, ld.dn_iq_soa16, ld.cold_gu_iq_host, ld.cold_dn_iq_host,
                              rs.iq_tables, rs.moe_act, rs.moe_part, exp_lim, cfg_.hadamard_block);
      }
    }
  }
}

void Ling33GpuEngine::enqueue_head_rows(int r, int rows, int row_offset) {
  auto &rs = ranks_[static_cast<size_t>(r)];
  auto &q = fab_.compute(static_cast<size_t>(r));
  bf16 *h_src = rs.h_cur + static_cast<size_t>(row_offset) * static_cast<size_t>(cfg_.hidden);
  k_ling33_rmsnorm_bf16(q, rows, cfg_.hidden, h_src, nullptr, rs.final_norm, rs.h_norm, cfg_.rms_eps);
  if (rs.vocab_shard > 0) {
    // lm_head ALWAYS passes stream_l2=false (cached in L2!)
    k_ling33_dense_q8_gemv_esimd(q, rows, rs.vocab_shard, cfg_.hidden, rs.h_norm,
                                 rs.lm_head_shard.q8, rs.lm_head_shard.sc,
                                 rs.logits_bf16, false, /*stream_l2=*/false);
    launch_bf16_to_f32(q, rs.logits_bf16, rs.logits_f32, static_cast<int64_t>(rows) * rs.vocab_shard);
  }
}

void Ling33GpuEngine::allreduce_moe_wire_i8(int rows, bool use_bcs_pf) {
  const size_t q8_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cfg_.hidden) * sizeof(int8_t);
  const size_t sc_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cfg_.hidden / 32) * sizeof(uint16_t);
  const size_t R = static_cast<size_t>(max_buf_rows_);
  const size_t H = static_cast<size_t>(cfg_.hidden);

  for (int r = 0; r < tp_; ++r) {
    auto &rs = ranks_[static_cast<size_t>(r)];
    k_ling33_wire_i8_pack_esimd(fab_.compute(static_cast<size_t>(r)), rows, cfg_.hidden,
                                rs.moe_part, rs.wire_q8, rs.wire_sc);
  }
  for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();

  if (use_bcs_pf && opt_.bcs_pf_on && tp_ > 1) {
    // C09: Offload inter-rank WIRE_I8 mailbox gather onto dedicated Battlemage BCS copy queues!
    for (int r = 0; r < tp_; ++r) {
      auto &rs = ranks_[static_cast<size_t>(r)];
      std::vector<l0::Queue::CopyOp> ops;
      ops.reserve(static_cast<size_t>(tp_) * 2u);
      for (int p = 0; p < tp_; ++p) {
        ops.push_back({rs.wire_rx_q8 + static_cast<size_t>(p) * R * H, ranks_[static_cast<size_t>(p)].wire_q8, q8_bytes});
        ops.push_back({rs.wire_rx_sc + static_cast<size_t>(p) * R * (H / 32u), ranks_[static_cast<size_t>(p)].wire_sc, sc_bytes});
      }
      fab_.copy(static_cast<size_t>(r)).copy_batch(ops, /*blocking=*/false);
    }
    for (int r = 0; r < tp_; ++r) fab_.copy(static_cast<size_t>(r)).wait();
    for (int r = 0; r < tp_; ++r) {
      auto &rs = ranks_[static_cast<size_t>(r)];
      k_ling33_wire_i8_reduce_add_esimd(fab_.compute(static_cast<size_t>(r)), rows, cfg_.hidden, tp_,
                                        rs.peer_rx_q8_dev, rs.peer_rx_sc_dev, rs.h_cur);
    }
  } else {
    for (int r = 0; r < tp_; ++r) {
      auto &rs = ranks_[static_cast<size_t>(r)];
      k_ling33_wire_i8_reduce_add_esimd(fab_.compute(static_cast<size_t>(r)), rows, cfg_.hidden, tp_,
                                        rs.peer_q8_dev, rs.peer_sc_dev, rs.h_cur);
    }
  }
  for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
}

void Ling33GpuEngine::run_decode_eager(int rows, int split_k) {
  for (int l = 0; l < cfg_.layers; ++l) {
    for (int r = 0; r < tp_; ++r) enqueue_decode_layer_local(r, l, rows, split_k, false, 0);
    if (cfg_.is_moe_layer(l)) allreduce_moe_wire_i8(rows, /*use_bcs_pf=*/false);
  }
  for (int r = 0; r < tp_; ++r) enqueue_head_rows(r, rows, 0);
  for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
}

bool Ling33GpuEngine::run_decode_graphed(int rows, int split_k) {
  if (!graphs_enabled_) return false;
  last_step_recorded_ = false;
  const int gkey = (rows << 8) | split_k;
  try {
    const bool need_record = (ranks_[0].decode_graphs.find(gkey) == ranks_[0].decode_graphs.end());
    if (need_record) {
      for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
      for (int r = 0; r < tp_; ++r) {
        auto &rs = ranks_[static_cast<size_t>(r)];
        auto &q = fab_.compute(static_cast<size_t>(r));
        DecodeGraphSet gs;
        if (tp_ == 1) {
          gs.full_graph = record_exec_graph(q, [&]() {
            for (int l = 0; l < cfg_.layers; ++l) {
              enqueue_decode_layer_local(0, l, rows, split_k, false, 0);
              if (cfg_.is_moe_layer(l)) {
                k_ling33_wire_i8_pack_esimd(q, rows, cfg_.hidden, rs.moe_part, rs.wire_q8, rs.wire_sc);
                k_ling33_wire_i8_reduce_add_esimd(q, rows, cfg_.hidden, 1, rs.peer_q8_dev, rs.peer_sc_dev, rs.h_cur);
              }
            }
            enqueue_head_rows(0, rows, 0);
          });
        } else {
          gs.dense_prefix = record_exec_graph(q, [&]() {
            for (int l = 0; l < cfg_.first_k_dense_replace && l < cfg_.layers; ++l) {
              enqueue_decode_layer_local(r, l, rows, split_k, false, 0);
            }
          });
          gs.moe_local.resize(static_cast<size_t>(cfg_.layers));
          gs.wire_reduce.resize(static_cast<size_t>(cfg_.layers));
          for (int l = cfg_.first_k_dense_replace; l < cfg_.layers; ++l) {
            gs.moe_local[static_cast<size_t>(l)] = record_exec_graph(q, [&]() {
              enqueue_decode_layer_local(r, l, rows, split_k, false, 0);
              k_ling33_wire_i8_pack_esimd(q, rows, cfg_.hidden, rs.moe_part, rs.wire_q8, rs.wire_sc);
            });
            gs.wire_reduce[static_cast<size_t>(l)] = record_exec_graph(q, [&]() {
              k_ling33_wire_i8_reduce_add_esimd(q, rows, cfg_.hidden, tp_, rs.peer_q8_dev, rs.peer_sc_dev, rs.h_cur);
            });
          }
          gs.head_graph = record_exec_graph(q, [&]() { enqueue_head_rows(r, rows, 0); });
        }
        rs.decode_graphs.emplace(gkey, std::move(gs));
      }
      last_step_recorded_ = true;
    }

    if (tp_ == 1) {
      fab_.compute(0).ext_oneapi_graph(*ranks_[0].decode_graphs.at(gkey).full_graph).wait();
    } else {
      for (int r = 0; r < tp_; ++r) {
        fab_.compute(static_cast<size_t>(r)).ext_oneapi_graph(*ranks_[static_cast<size_t>(r)].decode_graphs.at(gkey).dense_prefix);
      }
      for (int l = cfg_.first_k_dense_replace; l < cfg_.layers; ++l) {
        for (int r = 0; r < tp_; ++r) {
          fab_.compute(static_cast<size_t>(r)).ext_oneapi_graph(*ranks_[static_cast<size_t>(r)].decode_graphs.at(gkey).moe_local[static_cast<size_t>(l)]);
        }
        for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
        for (int r = 0; r < tp_; ++r) {
          fab_.compute(static_cast<size_t>(r)).ext_oneapi_graph(*ranks_[static_cast<size_t>(r)].decode_graphs.at(gkey).wire_reduce[static_cast<size_t>(l)]);
        }
        for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
      }
      for (int r = 0; r < tp_; ++r) {
        fab_.compute(static_cast<size_t>(r)).ext_oneapi_graph(*ranks_[static_cast<size_t>(r)].decode_graphs.at(gkey).head_graph);
      }
      for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
    }
    return true;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "ling33: SYCL graph capture unavailable (%s); falling back to eager decode\n", e.what());
    for (auto &rs : ranks_) rs.decode_graphs.clear();
    graphs_enabled_ = false;
    return false;
  }
}

void Ling33GpuEngine::run_prefill_chunk(int slot, const int32_t *tokens, int chunk) {
  if (slot < 0 || slot >= opt_.slots) throw std::out_of_range("Ling33GpuEngine::prefill: slot OOB");
  if (chunk <= 0 || chunk > max_pf_rows_) throw std::invalid_argument("Ling33GpuEngine::prefill: chunk OOB");
  const int32_t pos0 = slot_pos_[static_cast<size_t>(slot)];
  if (pos0 + chunk > opt_.max_ctx) throw std::runtime_error("Ling33GpuEngine::prefill: context capacity exceeded");

  const int half_rope = cfg_.qk_rope_head_dim / 2;
  std::vector<float> rope_cos_host(static_cast<size_t>(chunk) * static_cast<size_t>(half_rope));
  std::vector<float> rope_sin_host(static_cast<size_t>(chunk) * static_cast<size_t>(half_rope));
  for (int t = 0; t < chunk; ++t) {
    const double p = static_cast<double>(pos0 + t);
    for (int d = 0; d < half_rope; ++d) {
      const double inv_f = std::pow(cfg_.rope_theta, -static_cast<double>(2 * d) / static_cast<double>(cfg_.qk_rope_head_dim));
      const double ang = p * inv_f;
      rope_cos_host[static_cast<size_t>(t) * static_cast<size_t>(half_rope) + static_cast<size_t>(d)] = static_cast<float>(std::cos(ang));
      rope_sin_host[static_cast<size_t>(t) * static_cast<size_t>(half_rope) + static_cast<size_t>(d)] = static_cast<float>(std::sin(ang));
    }
  }

  stage_embeddings_to_ranks(tokens, chunk);
  for (int r = 0; r < tp_; ++r) {
    auto &rs = ranks_[static_cast<size_t>(r)];
    auto &q = fab_.compute(static_cast<size_t>(r));
    q.memcpy(rs.rope_cos_dev, rope_cos_host.data(), rope_cos_host.size() * sizeof(float));
    q.memcpy(rs.rope_sin_dev, rope_sin_host.data(), rope_sin_host.size() * sizeof(float));
  }

  const int nh = cfg_.num_attention_heads;
  const int proj_dim = nh * cfg_.head_dim;
  const int shared_inter = cfg_.moe_shared_intermediate * cfg_.n_shared_experts;
  const float csa_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.qk_head_dim()));

  for (int l = 0; l < cfg_.layers; ++l) {
    for (int r = 0; r < tp_; ++r) {
      auto &rs = ranks_[static_cast<size_t>(r)];
      auto &ld = rs.layers[static_cast<size_t>(l)];
      auto &q = fab_.compute(static_cast<size_t>(r));

      k_ling33_rmsnorm_bf16(q, chunk, cfg_.hidden, rs.h_cur, nullptr, ld.input_norm, rs.h_norm, cfg_.rms_eps);

      if (ld.is_kda) {
        k_ling33_dense_q8_gemv_esimd(q, chunk, proj_dim, cfg_.hidden, rs.h_norm, ld.kda_q.q8, ld.kda_q.sc, rs.q_buf, false, true);
        k_ling33_dense_q8_gemv_esimd(q, chunk, proj_dim, cfg_.hidden, rs.h_norm, ld.kda_k.q8, ld.kda_k.sc, rs.k_buf, false, true);
        k_ling33_dense_q8_gemv_esimd(q, chunk, proj_dim, cfg_.hidden, rs.h_norm, ld.kda_v.q8, ld.kda_v.sc, rs.v_buf, false, true);
        k_ling33_dense_q8_gemv_esimd(q, chunk, proj_dim, cfg_.hidden, rs.h_norm, ld.kda_f.q8, ld.kda_f.sc, rs.f_buf, false, true);
        k_ling33_dense_q8_gemv_esimd(q, chunk, proj_dim, cfg_.hidden, rs.h_norm, ld.kda_g.q8, ld.kda_g.sc, rs.g_buf, false, true);
        k_ling33_dense_q8_gemv_esimd(q, chunk, nh, cfg_.hidden, rs.h_norm, ld.kda_b.q8, ld.kda_b.sc, rs.b_bf16, false, true);
        launch_bf16_to_f32(q, rs.b_bf16, rs.b_f32, static_cast<int64_t>(chunk) * nh);

        k_ling33_kda_prefill_esimd(q, slot, chunk, nh, cfg_.head_dim, cfg_.short_conv_kernel_size, ld.kda_dt_per_head,
                                   rs.q_buf, rs.k_buf, rs.v_buf, rs.f_buf, rs.b_f32, rs.g_buf,
                                   ld.kda_q_conv_w, ld.kda_k_conv_w, ld.kda_v_conv_w,
                                   ld.kda_a_log, ld.kda_dt_bias, ld.kda_o_norm,
                                   rs.kda_q_conv[static_cast<size_t>(l)], rs.kda_k_conv[static_cast<size_t>(l)],
                                   rs.kda_v_conv[static_cast<size_t>(l)], rs.kda_rec[static_cast<size_t>(l)],
                                   rs.kda_out, cfg_.kda_lower_bound, cfg_.rms_eps);
        k_ling33_dense_q8_gemv_esimd(q, chunk, cfg_.hidden, proj_dim, rs.kda_out, ld.kda_o.q8, ld.kda_o.sc, rs.h_cur, true, true);
      } else {
        k_ling33_dense_q8_gemv_esimd(q, chunk, cfg_.q_lora_rank, cfg_.hidden, rs.h_norm, ld.csa_q_a.q8, ld.csa_q_a.sc, rs.csa_q_lat, false, true);
        k_ling33_rmsnorm_bf16(q, chunk, cfg_.q_lora_rank, rs.csa_q_lat, nullptr, ld.csa_q_a_norm, rs.csa_q_lat, cfg_.rms_eps);
        k_ling33_dense_q8_gemv_esimd(q, chunk, nh * cfg_.qk_head_dim(), cfg_.q_lora_rank, rs.csa_q_lat, ld.csa_q_b.q8, ld.csa_q_b.sc, rs.csa_q_b, false, true);
        k_ling33_csa_q_absorb_esimd(q, chunk, nh, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, cfg_.kv_lora_rank,
                                    rs.csa_q_b, ld.csa_w_kc, rs.csa_q_abs, rs.csa_q_pe);

        k_ling33_dense_q8_gemv_esimd(q, chunk, cfg_.kv_lora_rank + cfg_.qk_rope_head_dim, cfg_.hidden, rs.h_norm, ld.csa_kv_a.q8, ld.csa_kv_a.sc, rs.csa_kv_all, false, true);
        for (int i = 0; i < chunk; ++i) {
          const size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(cfg_.kv_lora_rank + cfg_.qk_rope_head_dim);
          q.memcpy(rs.csa_kv_lat + static_cast<size_t>(i) * static_cast<size_t>(cfg_.kv_lora_rank),
                   rs.csa_kv_all + row_off, static_cast<size_t>(cfg_.kv_lora_rank) * sizeof(bf16));
          q.memcpy(rs.csa_k_pe + static_cast<size_t>(i) * static_cast<size_t>(cfg_.qk_rope_head_dim),
                   rs.csa_kv_all + row_off + static_cast<size_t>(cfg_.kv_lora_rank),
                   static_cast<size_t>(cfg_.qk_rope_head_dim) * sizeof(bf16));
        }
        k_ling33_rmsnorm_bf16(q, chunk, cfg_.kv_lora_rank, rs.csa_kv_lat, nullptr, ld.csa_kv_a_norm, rs.csa_kv_lat, cfg_.rms_eps);
        k_ling33_dense_q8_gemv_esimd(q, chunk, nh, cfg_.hidden, rs.h_norm, ld.csa_g.q8, ld.csa_g.sc, rs.csa_g, false, true);

        k_ling33_csa_mla_prefill_esimd(q, slot, pos0, chunk, static_cast<int>(opt_.max_ctx),
                                       nh, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                                       rs.csa_q_abs, rs.csa_q_pe, rs.csa_kv_lat, rs.csa_k_pe, rs.csa_g,
                                       rs.rope_cos_dev, rs.rope_sin_dev,
                                       rs.csa_kv_i8[static_cast<size_t>(l)], rs.csa_kv_sc[static_cast<size_t>(l)],
                                       opt_.kv_int4, csa_scale, rs.csa_ctx_lat);
        k_ling33_csa_v_expand_esimd(q, chunk, nh, cfg_.kv_lora_rank, cfg_.v_head_dim,
                                    rs.csa_ctx_lat, ld.csa_w_vc, rs.csa_ctx_v);
        k_ling33_dense_q8_gemv_esimd(q, chunk, cfg_.hidden, nh * cfg_.v_head_dim, rs.csa_ctx_v, ld.csa_dense.q8, ld.csa_dense.sc, rs.h_cur, true, true);
      }

      k_ling33_rmsnorm_bf16(q, chunk, cfg_.hidden, rs.h_cur, nullptr, ld.post_norm, rs.h_norm, cfg_.rms_eps);

      if (!ld.is_moe) {
        k_ling33_dense_q8_gemv_esimd(q, chunk, 2 * cfg_.dense_intermediate, cfg_.hidden, rs.h_norm, ld.dense_gu.q8, ld.dense_gu.sc, rs.mlp_gu, false, true);
        k_ling33_swiglu_clamped_bf16(q, chunk, cfg_.dense_intermediate, rs.mlp_gu, rs.mlp_act, 0.0f);
        k_ling33_dense_q8_gemv_esimd(q, chunk, cfg_.hidden, cfg_.dense_intermediate, rs.mlp_act, ld.dense_dn.q8, ld.dense_dn.sc, rs.h_cur, true, true);
      } else {
        k_ling33_dense_q8_gemv_esimd(q, chunk, 2 * shared_inter, cfg_.hidden, rs.h_norm, ld.dense_gu.q8, ld.dense_gu.sc, rs.mlp_gu, false, true);
        k_ling33_swiglu_clamped_bf16(q, chunk, shared_inter, rs.mlp_gu, rs.mlp_act, cfg_.shared_limit(l));
        k_ling33_dense_q8_gemv_esimd(q, chunk, cfg_.hidden, shared_inter, rs.mlp_act, ld.dense_dn.q8, ld.dense_dn.sc, rs.h_cur, true, true);

        k_ling33_dense_q8_gemv_esimd(q, chunk, cfg_.n_routed_experts, cfg_.hidden, rs.h_norm, ld.router_w.q8, ld.router_w.sc, rs.router_logits, false, true);
        k_ling33_route_noaux_tc_esimd(q, chunk, cfg_.n_routed_experts, cfg_.n_group, cfg_.topk_group, cfg_.topk,
                                      cfg_.norm_topk_prob, cfg_.routed_scaling_factor,
                                      rs.router_logits, ld.router_bias, rs.topk_ids, rs.topk_w);

        const bf16 *moe_x = rs.h_norm;
        if (cfg_.hadamard_block > 0) {
          if (!q.is_in_order()) throw std::invalid_argument("ling33: hadamard_block requires an in-order SYCL queue");
          kernels::hadamard_transform_bf16(q, rs.h_norm, rs.h_norm_rot, chunk, cfg_.hidden, cfg_.hadamard_block);
          moe_x = rs.h_norm_rot;
        }
        const float exp_lim = cfg_.expert_limit(l);
        const int exp_tot = ld.exp_hot_count + ld.exp_cold_count;
        const bool use_bcs_stream =
            pf_pcie_stream_active_ && (chunk >= pf_stream_min_rows_) && (ld.exp_cold_count > 0) && rs.pf_streamer.active();
        if (use_bcs_stream) {
          if (!q.is_in_order()) {
            throw std::invalid_argument("ling33: BCS cold streaming requires an in-order SYCL queue");
          }
          const int total_rk = chunk * cfg_.topk;
          q.memcpy(rs.pf_topk_ids_host, rs.topk_ids, static_cast<size_t>(total_rk) * sizeof(int32_t)).wait();
          rs.pf_cold_cnt_tmp.assign(static_cast<size_t>(ld.exp_cold_count), 0);
          for (int i = 0; i < total_rk; ++i) {
            const int le = rs.pf_topk_ids_host[i] - ld.exp_begin;
            if (le >= ld.exp_hot_count && le < exp_tot) {
              rs.pf_cold_cnt_tmp[static_cast<size_t>(le - ld.exp_hot_count)]++;
            }
          }
          const bool is_int4 = (ld.fmt.gu_fmt == Ling33ExpertFmt::int4_g128);
          size_t gu_a_e = 0, gu_b_e = 0, dn_a_e = 0, dn_b_e = 0;
          rt::ColdExpertHostBases hb{};
          if (is_int4) {
            gu_a_e = static_cast<size_t>(2 * cfg_.moe_intermediate) * static_cast<size_t>(cfg_.hidden / 8) * sizeof(uint32_t);
            gu_b_e = static_cast<size_t>(2 * cfg_.moe_intermediate) * static_cast<size_t>(cfg_.hidden / 128) * sizeof(uint16_t);
            dn_a_e = static_cast<size_t>(cfg_.hidden) * static_cast<size_t>(cfg_.moe_intermediate / 8) * sizeof(uint32_t);
            dn_b_e = static_cast<size_t>(cfg_.hidden) * static_cast<size_t>(cfg_.moe_intermediate / 128) * sizeof(uint16_t);
            hb.gu_a = reinterpret_cast<const uint8_t *>(ld.cold_gu_int4_pk_host);
            hb.gu_b = reinterpret_cast<const uint8_t *>(ld.cold_gu_int4_sc_host);
            hb.dn_a = reinterpret_cast<const uint8_t *>(ld.cold_dn_int4_pk_host);
            hb.dn_b = reinterpret_cast<const uint8_t *>(ld.cold_dn_int4_sc_host);
          } else {
            const size_t bb = static_cast<size_t>(ling33_iq_block_bytes(ld.fmt.gu_fmt));
            gu_a_e = static_cast<size_t>(2 * cfg_.moe_intermediate) * static_cast<size_t>(cfg_.hidden / 256) * bb;
            dn_a_e = static_cast<size_t>(cfg_.hidden) * static_cast<size_t>(cfg_.moe_intermediate / 256) * bb;
            hb.gu_a = reinterpret_cast<const uint8_t *>(ld.cold_gu_iq_host);
            hb.dn_a = reinterpret_cast<const uint8_t *>(ld.cold_dn_iq_host);
          }
          const rt::SlabLayout lay = rt::compute_slab_layout(rs.pf_streamer.slab_bytes(), gu_a_e, gu_b_e, dn_a_e, dn_b_e, 16);
          rt::plan_cold_expert_groups(
              rs.pf_cold_cnt_tmp.data(), ld.exp_cold_count, lay, hb,
              rs.pf_streamer.stage_slab(0), rs.pf_streamer.stage_slab(1),
              /*job_m_cap=*/1, /*max_jobs_per_group=*/65536,
              rs.pf_groups, rs.pf_group_ces, rs.pf_group_spans);

          auto await_moe = [&](int b) {
            const int idx = b & 1;
            if (rs.pf_moe_valid[idx]) {
              rs.pf_moe_ev[idx].wait();
              rs.pf_moe_valid[idx] = false;
            }
          };

          // Overlap BCS Group 0 DMA (direct SOA-16, zero repack!) with hot-only MoE pass on `q`
          const int K = static_cast<int>(rs.pf_groups.size());
          if (K > 0) {
            await_moe(0);  // symmetric cross-layer CCS drain on both staging slots before kicking Group 0
            await_moe(1);
            rs.pf_streamer.submit_group(0, rs.pf_group_spans.data() + rs.pf_groups[0].span_begin,
                                        static_cast<size_t>(rs.pf_groups[0].n_spans));
          }

          if (ld.exp_hot_count == 0) {
            q.memset(rs.moe_part, 0, static_cast<size_t>(chunk) * static_cast<size_t>(cfg_.hidden) * sizeof(float));
          } else if (is_int4) {
            k_ling33_moe_int4_g128_esimd(q, chunk, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                                         ld.exp_begin, ld.exp_hot_count, ld.exp_hot_count, moe_x, rs.topk_ids, rs.topk_w,
                                         ld.gu_int4_pk, ld.gu_int4_sc, ld.dn_int4_pk, ld.dn_int4_sc,
                                         nullptr, nullptr, nullptr, nullptr,
                                         rs.moe_act, rs.moe_part, exp_lim, cfg_.hadamard_block);
          } else if (ling33_fmt_is_iq(ld.fmt.gu_fmt)) {
            k_ling33_moe_iq_esimd(q, ld.fmt.gu_fmt, chunk, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                                  ld.exp_begin, ld.exp_hot_count, ld.exp_hot_count, moe_x, rs.topk_ids, rs.topk_w,
                                  ld.gu_iq_soa16, ld.dn_iq_soa16, nullptr, nullptr,
                                  rs.iq_tables, rs.moe_act, rs.moe_part, exp_lim, cfg_.hadamard_block);
          }

          rs.pf_ce_to_slot_tmp.assign(static_cast<size_t>(ld.exp_cold_count), -1);
          for (int k = 0; k < K; ++k) {
            const int buf = k & 1;
            const int next = (k + 1) & 1;
            const auto &grp = rs.pf_groups[static_cast<size_t>(k)];
            uint8_t *stage = rs.pf_streamer.stage_slab(buf);

            // (a) RAW guard on stage[buf]
            rs.pf_streamer.wait_group(buf);
            // (b) Kick Group k+1 DMA into stage[next] BEFORE enqueuing Group k MoE compute
            if (k + 1 < K) {
              await_moe(next);  // WAR guard on stage[next]
              rs.pf_streamer.submit_group(next, rs.pf_group_spans.data() + rs.pf_groups[static_cast<size_t>(k + 1)].span_begin,
                                          static_cast<size_t>(rs.pf_groups[static_cast<size_t>(k + 1)].n_spans));
            }
            // (c) WAR guard on pf_rk_slot_host[buf] & pf_rk_slot_dev[buf]
            await_moe(buf);

            for (int ls = 0; ls < grp.n_exp; ++ls) {
              rs.pf_ce_to_slot_tmp[static_cast<size_t>(rs.pf_group_ces[static_cast<size_t>(grp.exp_begin + ls)])] = ls;
            }
            for (int i = 0; i < total_rk; ++i) {
              const int le = rs.pf_topk_ids_host[i] - ld.exp_begin;
              const int ce = (le >= ld.exp_hot_count && le < exp_tot) ? (le - ld.exp_hot_count) : -1;
              rs.pf_rk_slot_host[buf][i] = (ce >= 0) ? rs.pf_ce_to_slot_tmp[static_cast<size_t>(ce)] : -1;
            }
            for (int ls = 0; ls < grp.n_exp; ++ls) {
              rs.pf_ce_to_slot_tmp[static_cast<size_t>(rs.pf_group_ces[static_cast<size_t>(grp.exp_begin + ls)])] = -1;
            }
            q.memcpy(rs.pf_rk_slot_dev[buf], rs.pf_rk_slot_host[buf], static_cast<size_t>(total_rk) * sizeof(int32_t));
            if (is_int4) {
              rs.pf_moe_ev[buf] = k_ling33_moe_slab_int4_esimd(
                  q, chunk, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                  moe_x, rs.pf_rk_slot_dev[buf], rs.topk_w,
                  reinterpret_cast<const uint32_t *>(stage + lay.gu_a_off),
                  reinterpret_cast<const uint16_t *>(stage + lay.gu_b_off),
                  reinterpret_cast<const uint32_t *>(stage + lay.dn_a_off),
                  reinterpret_cast<const uint16_t *>(stage + lay.dn_b_off),
                  rs.moe_act, rs.moe_part, exp_lim, cfg_.hadamard_block);
            } else {
              rs.pf_moe_ev[buf] = k_ling33_moe_slab_iq_esimd(
                  q, ld.fmt.gu_fmt, chunk, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                  moe_x, rs.pf_rk_slot_dev[buf], rs.topk_w,
                  reinterpret_cast<const uint16_t *>(stage + lay.gu_a_off),
                  reinterpret_cast<const uint16_t *>(stage + lay.dn_a_off),
                  rs.iq_tables, rs.moe_act, rs.moe_part, exp_lim, cfg_.hadamard_block);
            }
            rs.pf_moe_valid[buf] = true;
          }
        } else if (ld.fmt.gu_fmt == Ling33ExpertFmt::int4_g128) {
          k_ling33_moe_int4_g128_esimd(q, chunk, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                                       ld.exp_begin, ld.exp_hot_count, exp_tot, moe_x, rs.topk_ids, rs.topk_w,
                                       ld.gu_int4_pk, ld.gu_int4_sc, ld.dn_int4_pk, ld.dn_int4_sc,
                                       ld.cold_gu_int4_pk_host, ld.cold_gu_int4_sc_host,
                                       ld.cold_dn_int4_pk_host, ld.cold_dn_int4_sc_host,
                                       rs.moe_act, rs.moe_part, exp_lim, cfg_.hadamard_block);
        } else if (ling33_fmt_is_iq(ld.fmt.gu_fmt)) {
          k_ling33_moe_iq_esimd(q, ld.fmt.gu_fmt, chunk, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                                ld.exp_begin, ld.exp_hot_count, exp_tot, moe_x, rs.topk_ids, rs.topk_w,
                                ld.gu_iq_soa16, ld.dn_iq_soa16, ld.cold_gu_iq_host, ld.cold_dn_iq_host,
                                rs.iq_tables, rs.moe_act, rs.moe_part, exp_lim, cfg_.hadamard_block);
        }
      }
    }

    if (cfg_.is_moe_layer(l)) allreduce_moe_wire_i8(chunk, /*use_bcs_pf=*/true);
  }
  slot_pos_[static_cast<size_t>(slot)] += chunk;
}

void Ling33GpuEngine::finalize_picks(int rows) {
  last_rows_ = rows;
  std::vector<GpuSampleReq> greqs(static_cast<size_t>(rows));
  for (int i = 0; i < rows; ++i) greqs[static_cast<size_t>(i)].temperature = 0.0f;
  const int vpc = (cfg_.vocab + tp_ - 1) / tp_;
  std::vector<const float *> shards(static_cast<size_t>(tp_));
  for (int r = 0; r < tp_; ++r) shards[static_cast<size_t>(r)] = ranks_[static_cast<size_t>(r)].logits_f32;
  if (!sampler_.sample(shards, vpc, rows, greqs.data(), nullptr, nullptr, last_picks_.data(), /*round_bf16=*/true)) {
    std::vector<float> lg;
    logits(rows, lg);
    for (int i = 0; i < rows; ++i) {
      const float *rowp = lg.data() + static_cast<size_t>(i) * static_cast<size_t>(cfg_.vocab);
      int32_t best = 0;
      float bv = -std::numeric_limits<float>::infinity();
      for (int32_t v = 0; v < cfg_.vocab; ++v) {
        if (rowp[v] > bv) { bv = rowp[v]; best = v; }
      }
      last_picks_[static_cast<size_t>(i)] = best;
    }
  }
}

void Ling33GpuEngine::prefill(int slot, const int32_t *tokens, int n, int32_t next) {
  (void)next;
  if (n <= 0) return;
  int last_chunk = 0;
  for (int off = 0; off < n; off += max_pf_rows_) {
    const int chunk = std::min(max_pf_rows_, n - off);
    run_prefill_chunk(slot, tokens + off, chunk);
    last_chunk = chunk;
  }
  for (int r = 0; r < tp_; ++r) enqueue_head_rows(r, 1, last_chunk - 1);
  for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
  finalize_picks(1);
  last_prefill_pick_ = last_picks_[0];
}

int32_t Ling33GpuEngine::prefill_pick() { return last_prefill_pick_; }

void Ling33GpuEngine::prefill_logits(std::vector<float> &row) {
  logits(1, row);
}

void Ling33GpuEngine::step(const std::vector<int> &slots, const int32_t *tokens) {
  const int rows = static_cast<int>(slots.size());
  if (rows <= 0 || rows > opt_.max_rows) throw std::invalid_argument("Ling33GpuEngine::step: rows OOB");

  const int half_rope = cfg_.qk_rope_head_dim / 2;
  std::vector<int32_t> pos_host(static_cast<size_t>(rows));
  std::vector<float> rope_cos_host(static_cast<size_t>(rows) * static_cast<size_t>(half_rope));
  std::vector<float> rope_sin_host(static_cast<size_t>(rows) * static_cast<size_t>(half_rope));
  int max_pos = 0;
  for (int i = 0; i < rows; ++i) {
    const int s = slots[static_cast<size_t>(i)];
    if (s < 0 || s >= opt_.slots) throw std::out_of_range("Ling33GpuEngine::step: slot OOB");
    const int32_t p = slot_pos_[static_cast<size_t>(s)];
    if (p >= opt_.max_ctx) throw std::runtime_error("Ling33GpuEngine::step: context capacity exceeded");
    pos_host[static_cast<size_t>(i)] = p;
    if (p > max_pos) max_pos = p;
    for (int d = 0; d < half_rope; ++d) {
      const double inv_f = std::pow(cfg_.rope_theta, -static_cast<double>(2 * d) / static_cast<double>(cfg_.qk_rope_head_dim));
      const double ang = static_cast<double>(p) * inv_f;
      rope_cos_host[static_cast<size_t>(i) * static_cast<size_t>(half_rope) + static_cast<size_t>(d)] = static_cast<float>(std::cos(ang));
      rope_sin_host[static_cast<size_t>(i) * static_cast<size_t>(half_rope) + static_cast<size_t>(d)] = static_cast<float>(std::sin(ang));
    }
  }

  stage_embeddings_to_ranks(tokens, rows);
  for (int r = 0; r < tp_; ++r) {
    auto &rs = ranks_[static_cast<size_t>(r)];
    auto &q = fab_.compute(static_cast<size_t>(r));
    q.memcpy(rs.slots_dev, slots.data(), static_cast<size_t>(rows) * sizeof(int32_t));
    q.memcpy(rs.pos_dev, pos_host.data(), static_cast<size_t>(rows) * sizeof(int32_t));
    q.memcpy(rs.rope_cos_dev, rope_cos_host.data(), rope_cos_host.size() * sizeof(float));
    q.memcpy(rs.rope_sin_dev, rope_sin_host.data(), rope_sin_host.size() * sizeof(float));
  }

  const int split_k = choose_splitk_bucket(max_pos);
  if (!run_decode_graphed(rows, split_k)) {
    last_step_recorded_ = false;
    run_decode_eager(rows, split_k);
  }

  for (int i = 0; i < rows; ++i) {
    slot_pos_[static_cast<size_t>(slots[static_cast<size_t>(i)])] += 1;
  }
  finalize_picks(rows);
}

void Ling33GpuEngine::verify(const std::vector<SpecSeg> &segs) {
  last_verify_pending_ = false;
  last_verify_tape_active_ = false;
  last_verify_slot_ = -1;
  last_verify_rows_ = 0;
  if (segs.empty()) return;

  bool all_single_row = true;
  for (const auto &sg : segs) {
    if (sg.rows != 1) { all_single_row = false; break; }
  }
  if (all_single_row) {
    std::vector<int> slots(segs.size());
    std::vector<int32_t> toks(segs.size());
    for (size_t i = 0; i < segs.size(); ++i) {
      slots[i] = segs[i].slot;
      toks[i] = segs[i].tokens[0];
    }
    step(slots, toks.data());
    last_verify_pending_ = true;
    return;
  }

  if (segs.size() != 1) {
    throw std::invalid_argument("Ling33GpuEngine::verify: multi-row speculative verify currently supports single-segment batches (copy-lookup)");
  }
  const auto &sg = segs[0];
  if (sg.slot < 0 || sg.slot >= opt_.slots || sg.rows < 1 || sg.rows > spec_tape_rows_) {
    throw std::invalid_argument("Ling33GpuEngine::verify: segment slot or rows OOB");
  }
  const int32_t pos0 = slot_pos_[static_cast<size_t>(sg.slot)];
  if (pos0 + sg.rows > opt_.max_ctx) {
    throw std::runtime_error("Ling33GpuEngine::verify: context capacity exceeded");
  }

  ensure_spec_tape_allocated();

  const int rows = sg.rows;
  const int half_rope = cfg_.qk_rope_head_dim / 2;
  std::vector<int32_t> slots_host(static_cast<size_t>(rows), sg.slot);
  std::vector<int32_t> pos_host(static_cast<size_t>(rows));
  std::vector<int32_t> par_host(static_cast<size_t>(rows));
  std::vector<float> rope_cos_host(static_cast<size_t>(rows) * static_cast<size_t>(half_rope));
  std::vector<float> rope_sin_host(static_cast<size_t>(rows) * static_cast<size_t>(half_rope));

  for (int i = 0; i < rows; ++i) {
    par_host[static_cast<size_t>(i)] = sg.parent ? sg.parent[i] : (i - 1);
    if (par_host[static_cast<size_t>(i)] != i - 1) {
      throw std::invalid_argument("Ling33GpuEngine::verify: non-chain tree parent unsupported (verifies_trees() == false)");
    }
    const int32_t p = pos0 + i;
    pos_host[static_cast<size_t>(i)] = p;
    for (int d = 0; d < half_rope; ++d) {
      const double inv_f = std::pow(cfg_.rope_theta, -static_cast<double>(2 * d) / static_cast<double>(cfg_.qk_rope_head_dim));
      const double ang = static_cast<double>(p) * inv_f;
      rope_cos_host[static_cast<size_t>(i) * static_cast<size_t>(half_rope) + static_cast<size_t>(d)] = static_cast<float>(std::cos(ang));
      rope_sin_host[static_cast<size_t>(i) * static_cast<size_t>(half_rope) + static_cast<size_t>(d)] = static_cast<float>(std::sin(ang));
    }
  }

  stage_embeddings_to_ranks(sg.tokens, rows);
  for (int r = 0; r < tp_; ++r) {
    auto &rs = ranks_[static_cast<size_t>(r)];
    auto &q = fab_.compute(static_cast<size_t>(r));
    q.memcpy(rs.slots_dev, slots_host.data(), static_cast<size_t>(rows) * sizeof(int32_t));
    q.memcpy(rs.pos_dev, pos_host.data(), static_cast<size_t>(rows) * sizeof(int32_t));
    q.memcpy(rs.parent_dev, par_host.data(), static_cast<size_t>(rows) * sizeof(int32_t));
    q.memcpy(rs.rope_cos_dev, rope_cos_host.data(), rope_cos_host.size() * sizeof(float));
    q.memcpy(rs.rope_sin_dev, rope_sin_host.data(), rope_sin_host.size() * sizeof(float));
  }

  const int split_k = choose_splitk_bucket(pos0 + rows - 1);
  for (int l = 0; l < cfg_.layers; ++l) {
    for (int r = 0; r < tp_; ++r) {
      enqueue_decode_layer_local(r, l, rows, split_k, /*spec_tape_mode=*/true, sg.slot);
    }
    if (cfg_.is_moe_layer(l)) allreduce_moe_wire_i8(rows, /*use_bcs_pf=*/false);
  }
  for (int r = 0; r < tp_; ++r) enqueue_head_rows(r, rows, 0);
  for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();

  last_verify_pending_ = true;
  last_verify_tape_active_ = true;
  last_verify_slot_ = sg.slot;
  last_verify_rows_ = rows;
  finalize_picks(rows);
}

std::vector<std::vector<int32_t>> Ling33GpuEngine::accept(const std::vector<SpecAccept> &a) {
  std::vector<std::vector<int32_t>> drafts(a.size());
  if (!last_verify_pending_) {
    if (!a.empty()) {
      throw std::logic_error("Ling33GpuEngine::accept: called without a pending verify()");
    }
    return drafts;
  }
  if (!last_verify_tape_active_) {
    last_verify_pending_ = false;
    return drafts;
  }
  if (a.size() != 1 || last_verify_slot_ < 0 || a[0].n <= 0 || a[0].n > last_verify_rows_) {
    throw std::invalid_argument("Ling33GpuEngine::accept: invalid accept count for KDA verify tape");
  }
  const int win_row = a[0].n - 1;
  if (a[0].path) {
    for (int i = 0; i < a[0].n; ++i) {
      if (a[0].path[i] != i) {
        throw std::invalid_argument("Ling33GpuEngine::accept: non-chain accept path unsupported (verifies_trees() == false)");
      }
    }
  }
  if (win_row < 0 || win_row >= last_verify_rows_) {
    throw std::out_of_range("Ling33GpuEngine::accept: winning tape row OOB");
  }
  last_verify_pending_ = false;
  last_verify_tape_active_ = false;

  // C08: Single-launch state commit per KDA layer from winning tape row into committed slot state!
  for (int r = 0; r < tp_; ++r) {
    auto &rs = ranks_[static_cast<size_t>(r)];
    auto &q = fab_.compute(static_cast<size_t>(r));
    for (int l = 0; l < cfg_.layers; ++l) {
      if (!cfg_.is_kda_layer(l)) continue;
      k_ling33_kda_commit_states_esimd(q, last_verify_slot_, win_row, cfg_.num_attention_heads, cfg_.head_dim,
                                       rs.kda_q_conv_tape[static_cast<size_t>(l)], rs.kda_k_conv_tape[static_cast<size_t>(l)],
                                       rs.kda_v_conv_tape[static_cast<size_t>(l)], rs.kda_rec_tape[static_cast<size_t>(l)],
                                       rs.kda_q_conv[static_cast<size_t>(l)], rs.kda_k_conv[static_cast<size_t>(l)],
                                       rs.kda_v_conv[static_cast<size_t>(l)], rs.kda_rec[static_cast<size_t>(l)]);
    }
  }
  for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
  slot_pos_[static_cast<size_t>(last_verify_slot_)] += a[0].n;
  return drafts;
}

void Ling33GpuEngine::picks(int rows, int32_t *out) {
  if (rows < 0 || rows > last_rows_) throw std::invalid_argument("Ling33GpuEngine::picks: rows OOB");
  std::memcpy(out, last_picks_.data(), static_cast<size_t>(rows) * sizeof(int32_t));
}

void Ling33GpuEngine::logits(int rows, std::vector<float> &out) {
  if (rows < 0 || rows > last_rows_) throw std::invalid_argument("Ling33GpuEngine::logits: rows OOB");
  out.assign(static_cast<size_t>(rows) * static_cast<size_t>(cfg_.vocab), -std::numeric_limits<float>::infinity());
  for (int r = 0; r < tp_; ++r) {
    auto &rs = ranks_[static_cast<size_t>(r)];
    if (rs.vocab_shard <= 0) continue;
    std::vector<float> shard(static_cast<size_t>(rows) * static_cast<size_t>(rs.vocab_shard));
    fab_.compute(static_cast<size_t>(r)).memcpy(shard.data(), rs.logits_f32, shard.size() * sizeof(float)).wait();
    for (int i = 0; i < rows; ++i) {
      std::memcpy(out.data() + static_cast<size_t>(i) * static_cast<size_t>(cfg_.vocab) + static_cast<size_t>(rs.vocab_begin),
                  shard.data() + static_cast<size_t>(i) * static_cast<size_t>(rs.vocab_shard),
                  static_cast<size_t>(rs.vocab_shard) * sizeof(float));
    }
  }
}

bool Ling33GpuEngine::sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) {
  if (rows <= 0 || rows > last_rows_) return false;
  const int vpc = (cfg_.vocab + tp_ - 1) / tp_;
  std::vector<const float *> shards(static_cast<size_t>(tp_));
  for (int r = 0; r < tp_; ++r) shards[static_cast<size_t>(r)] = ranks_[static_cast<size_t>(r)].logits_f32;
  return sampler_.sample(shards, vpc, rows, reqs, nullptr, last_picks_.data(), out, /*round_bf16=*/true);
}

bool Ling33GpuEngine::prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) {
  return sample_gpu(1, &req, &out);
}

int64_t Ling33GpuEngine::kv_used_tokens() const {
  int64_t u = 0;
  for (int32_t p : slot_pos_) u += p;
  return u;
}

int64_t Ling33GpuEngine::kv_free_tokens() const {
  return std::max<int64_t>(0, kv_pool_tokens() - kv_used_tokens());
}

// ---- C12: Prefix Cache (Host-RAM KDA State Snapshots + CSA MLA KV Fork) ----

void Ling33GpuEngine::pack_kda_slot_to_host(int slot, std::vector<uint8_t> &blob) {
  const size_t P = static_cast<size_t>(cfg_.num_attention_heads) * static_cast<size_t>(cfg_.head_dim);
  const size_t cs_bytes = P * 4u * sizeof(float);
  const size_t rec_bytes = static_cast<size_t>(cfg_.num_attention_heads) * 128u * 128u * sizeof(float);
  blob.resize(kda_slot_state_bytes());
  uint8_t *dst = blob.data();
  const auto &rs0 = ranks_[0];
  auto &q0 = fab_.compute(0);
  for (int l = 0; l < cfg_.layers; ++l) {
    if (!cfg_.is_kda_layer(l)) continue;
    q0.memcpy(dst, rs0.kda_q_conv[static_cast<size_t>(l)] + static_cast<size_t>(slot) * P * 4u, cs_bytes);
    dst += cs_bytes;
    q0.memcpy(dst, rs0.kda_k_conv[static_cast<size_t>(l)] + static_cast<size_t>(slot) * P * 4u, cs_bytes);
    dst += cs_bytes;
    q0.memcpy(dst, rs0.kda_v_conv[static_cast<size_t>(l)] + static_cast<size_t>(slot) * P * 4u, cs_bytes);
    dst += cs_bytes;
    q0.memcpy(dst, rs0.kda_rec[static_cast<size_t>(l)] + static_cast<size_t>(slot) * static_cast<size_t>(cfg_.num_attention_heads) * 128u * 128u, rec_bytes);
    dst += rec_bytes;
  }
  q0.wait();
}

void Ling33GpuEngine::unpack_kda_slot_from_host(int slot, const uint8_t *blob, size_t bytes) {
  if (bytes != kda_slot_state_bytes()) {
    throw std::runtime_error("Ling33GpuEngine: KDA snapshot blob byte length mismatch");
  }
  const size_t P = static_cast<size_t>(cfg_.num_attention_heads) * static_cast<size_t>(cfg_.head_dim);
  const size_t cs_bytes = P * 4u * sizeof(float);
  const size_t rec_bytes = static_cast<size_t>(cfg_.num_attention_heads) * 128u * 128u * sizeof(float);
  for (int r = 0; r < tp_; ++r) {
    auto &rs = ranks_[static_cast<size_t>(r)];
    auto &q = fab_.compute(static_cast<size_t>(r));
    const uint8_t *src = blob;
    for (int l = 0; l < cfg_.layers; ++l) {
      if (!cfg_.is_kda_layer(l)) continue;
      q.memcpy(rs.kda_q_conv[static_cast<size_t>(l)] + static_cast<size_t>(slot) * P * 4u, src, cs_bytes);
      src += cs_bytes;
      q.memcpy(rs.kda_k_conv[static_cast<size_t>(l)] + static_cast<size_t>(slot) * P * 4u, src, cs_bytes);
      src += cs_bytes;
      q.memcpy(rs.kda_v_conv[static_cast<size_t>(l)] + static_cast<size_t>(slot) * P * 4u, src, cs_bytes);
      src += cs_bytes;
      q.memcpy(rs.kda_rec[static_cast<size_t>(l)] + static_cast<size_t>(slot) * static_cast<size_t>(cfg_.num_attention_heads) * 128u * 128u, src, rec_bytes);
      src += rec_bytes;
    }
    q.wait();
  }
}

int Ling33GpuEngine::snap_save(int slot) {
  if (slot < 0 || slot >= opt_.slots || snap_cap_ <= 0) return -1;
  int id = -1;
  for (int i = 0; i < snap_cap_; ++i) {
    if (!snaps_[static_cast<size_t>(i)].used) { id = i; break; }
  }
  if (id < 0) return -1;
  auto &rec = snaps_[static_cast<size_t>(id)];
  rec.pos = slot_pos_[static_cast<size_t>(slot)];
  pack_kda_slot_to_host(slot, rec.kda_blob);
  rec.used = true;
  return id;
}

void Ling33GpuEngine::snap_restore(int slot, int id) {
  if (slot < 0 || slot >= opt_.slots || id < 0 || id >= snap_cap_ || !snaps_[static_cast<size_t>(id)].used) {
    throw std::out_of_range("Ling33GpuEngine::snap_restore: invalid slot or snapshot id");
  }
  const auto &rec = snaps_[static_cast<size_t>(id)];
  unpack_kda_slot_from_host(slot, rec.kda_blob.data(), rec.kda_blob.size());
  slot_pos_[static_cast<size_t>(slot)] = rec.pos;
}

void Ling33GpuEngine::snap_fork(int dst, int src, int id) {
  if (dst < 0 || dst >= opt_.slots || src < 0 || src >= opt_.slots ||
      id < 0 || id >= snap_cap_ || !snaps_[static_cast<size_t>(id)].used) {
    throw std::out_of_range("Ling33GpuEngine::snap_fork: invalid slot or snapshot id");
  }
  const auto &rec = snaps_[static_cast<size_t>(id)];
  const int32_t ntok = rec.pos;
  if (slot_pos_[static_cast<size_t>(src)] < ntok) {
    throw std::runtime_error("Ling33GpuEngine::snap_fork: source slot position is shorter than snapshot position");
  }
  const int kv_row_bytes = opt_.kv_int4 ? ((cfg_.kv_lora_rank + cfg_.qk_rope_head_dim) / 2)
                                        : (cfg_.kv_lora_rank + cfg_.qk_rope_head_dim);
  if (dst != src && ntok > 0) {
    const size_t kv_bytes = static_cast<size_t>(ntok) * static_cast<size_t>(kv_row_bytes);
    const size_t sc_bytes = static_cast<size_t>(ntok) * sizeof(uint16_t);
    for (int r = 0; r < tp_; ++r) {
      auto &rs = ranks_[static_cast<size_t>(r)];
      auto &q = fab_.compute(static_cast<size_t>(r));
      for (int l = 0; l < cfg_.layers; ++l) {
        if (!rs.csa_kv_i8[static_cast<size_t>(l)]) continue;
        const size_t slot_kv_stride = static_cast<size_t>(opt_.max_ctx) * static_cast<size_t>(kv_row_bytes);
        const size_t slot_sc_stride = static_cast<size_t>(opt_.max_ctx);
        q.memcpy(rs.csa_kv_i8[static_cast<size_t>(l)] + static_cast<size_t>(dst) * slot_kv_stride,
                 rs.csa_kv_i8[static_cast<size_t>(l)] + static_cast<size_t>(src) * slot_kv_stride, kv_bytes);
        q.memcpy(rs.csa_kv_sc[static_cast<size_t>(l)] + static_cast<size_t>(dst) * slot_sc_stride,
                 rs.csa_kv_sc[static_cast<size_t>(l)] + static_cast<size_t>(src) * slot_sc_stride, sc_bytes);
      }
      q.wait();
    }
  }
  unpack_kda_slot_from_host(dst, rec.kda_blob.data(), rec.kda_blob.size());
  slot_pos_[static_cast<size_t>(dst)] = ntok;
}

void Ling33GpuEngine::snap_free(int id) {
  if (id < 0 || id >= snap_cap_) return;
  snaps_[static_cast<size_t>(id)].used = false;
  snaps_[static_cast<size_t>(id)].pos = 0;
  snaps_[static_cast<size_t>(id)].kda_blob.clear();
}

bool Ling33GpuEngine::snap_live(int slot) const {
  return slot >= 0 && slot < opt_.slots && slot_pos_[static_cast<size_t>(slot)] > 0;
}

void Ling33GpuEngine::resume(int slot) {
  if (slot < 0 || slot >= opt_.slots) throw std::out_of_range("Ling33GpuEngine::resume: slot OOB");
}

void Ling33GpuEngine::kv_trim(int slot, int64_t tokens) {
  if (slot < 0 || slot >= opt_.slots) return;
  const int32_t clamped = static_cast<int32_t>(std::clamp<int64_t>(tokens, 0, opt_.max_ctx));
  if (clamped < slot_pos_[static_cast<size_t>(slot)]) {
    slot_pos_[static_cast<size_t>(slot)] = clamped;
  }
}

int64_t Ling33GpuEngine::kv_held_tokens(int slot) const {
  if (slot < 0 || slot >= opt_.slots) return 0;
  return slot_pos_[static_cast<size_t>(slot)];
}

// ---- C12: PR #82 Tier-2 Persistent NVMe KV Spillover (model::KvSpill) ----

bool Ling33GpuEngine::spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) {
  return spill_.open(dir, cap_bytes, err);
}

uint64_t Ling33GpuEngine::spill_record_bytes(int64_t tokens) const {
  const int kv_row_bytes = opt_.kv_int4 ? ((cfg_.kv_lora_rank + cfg_.qk_rope_head_dim) / 2)
                                        : (cfg_.kv_lora_rank + cfg_.qk_rope_head_dim);
  const uint64_t csa_bytes = static_cast<uint64_t>(cfg_.n_csa_layers()) * static_cast<uint64_t>(tokens) *
                             (static_cast<uint64_t>(kv_row_bytes) + sizeof(uint16_t));
  return csa_bytes + static_cast<uint64_t>(kda_slot_state_bytes());
}

uint64_t Ling33GpuEngine::spill_model_tag() const {
  uint64_t h = 14695981039346656037ULL;
  h = fnv1a_u64(h, 0x4C494E473333ULL);  // "LING33"
  h = fnv1a_u64(h, static_cast<uint64_t>(model::KvSpill::kLayoutVersion));
  h = fnv1a_u64(h, static_cast<uint64_t>(cfg_.layers));
  h = fnv1a_u64(h, static_cast<uint64_t>(cfg_.hidden));
  h = fnv1a_u64(h, static_cast<uint64_t>(cfg_.vocab));
  h = fnv1a_u64(h, static_cast<uint64_t>(cfg_.num_attention_heads));
  h = fnv1a_u64(h, static_cast<uint64_t>(opt_.kv_int4 ? 1 : 0));
  return h;
}

void Ling33GpuEngine::spill_clear() {
  if (!spill_.is_open()) return;
  const auto ks = spill_.keys();
  for (uint64_t k : ks) spill_.erase(k);
}

uint64_t Ling33GpuEngine::snap_spill(int slot, int id) {
  if (!spill_.is_open() || id < 0 || id >= snap_cap_ || !snaps_[static_cast<size_t>(id)].used) return 0;
  const auto &rec = snaps_[static_cast<size_t>(id)];
  model::KvSpill::Meta m;
  m.key = spill_.next_key();
  m.kind = model::KvSpill::kSnapshot;
  m.slot = slot;
  m.pos = rec.pos;
  m.aux[0] = static_cast<int64_t>(model::KvSpill::kLayoutVersion);
  m.aux[1] = static_cast<int64_t>(cfg_.n_kda_layers());
  m.aux[2] = static_cast<int64_t>(opt_.kv_int4 ? 1 : 0);
  m.aux[3] = static_cast<int64_t>(spill_model_tag() & 0x7FFFFFFFFFFFFFFFULL);
  std::string err;
  if (!spill_.save(m, rec.kda_blob.data(), rec.kda_blob.size(), &err)) return 0;
  return m.key;
}

uint64_t Ling33GpuEngine::kv_spill(int slot, int64_t tokens) {
  return kv_spill_for(slot, tokens, 0);
}

uint64_t Ling33GpuEngine::kv_spill_for(int slot, int64_t tokens, uint64_t snap_key) {
  if (!spill_.is_open() || slot < 0 || slot >= opt_.slots || tokens <= 0 || tokens > opt_.max_ctx) return 0;
  const int kv_row_bytes = opt_.kv_int4 ? ((cfg_.kv_lora_rank + cfg_.qk_rope_head_dim) / 2)
                                        : (cfg_.kv_lora_rank + cfg_.qk_rope_head_dim);
  model::KvSpill::Meta m;
  m.key = spill_.next_key();
  m.kind = model::KvSpill::kSlotKv;
  m.slot = slot;
  m.pos = tokens;
  m.companion = snap_key;
  m.aux[0] = static_cast<int64_t>(model::KvSpill::kLayoutVersion);
  m.aux[1] = static_cast<int64_t>(cfg_.n_csa_layers());
  m.aux[2] = static_cast<int64_t>(kv_row_bytes);
  m.aux[3] = static_cast<int64_t>(spill_model_tag() & 0x7FFFFFFFFFFFFFFFULL);

  model::KvSpill::Out out;
  std::string err;
  if (!out.open(spill_, m, &err)) return 0;

  const auto &rs0 = ranks_[0];
  auto &q0 = fab_.compute(0);
  const size_t kv_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(kv_row_bytes);
  const size_t sc_bytes = static_cast<size_t>(tokens) * sizeof(uint16_t);
  std::vector<uint8_t> bounce(std::max(kv_bytes, sc_bytes));
  for (int l = 0; l < cfg_.layers; ++l) {
    if (!rs0.csa_kv_i8[static_cast<size_t>(l)]) continue;
    const size_t slot_kv_stride = static_cast<size_t>(opt_.max_ctx) * static_cast<size_t>(kv_row_bytes);
    const size_t slot_sc_stride = static_cast<size_t>(opt_.max_ctx);
    q0.memcpy(bounce.data(), rs0.csa_kv_i8[static_cast<size_t>(l)] + static_cast<size_t>(slot) * slot_kv_stride, kv_bytes).wait();
    if (!out.write(bounce.data(), kv_bytes)) return 0;
    q0.memcpy(bounce.data(), rs0.csa_kv_sc[static_cast<size_t>(l)] + static_cast<size_t>(slot) * slot_sc_stride, sc_bytes).wait();
    if (!out.write(bounce.data(), sc_bytes)) return 0;
  }
  if (!out.finish(&err)) return 0;
  return m.key;
}

bool Ling33GpuEngine::kv_restore(int slot, uint64_t key, int64_t tokens) {
  if (!spill_.is_open() || slot < 0 || slot >= opt_.slots || key == 0 || tokens <= 0 || tokens > opt_.max_ctx) return false;
  model::KvSpill::In in;
  model::KvSpill::Meta m;
  std::string err;
  if (!in.open(spill_, key, &m, &err)) return false;
  const int kv_row_bytes = opt_.kv_int4 ? ((cfg_.kv_lora_rank + cfg_.qk_rope_head_dim) / 2)
                                        : (cfg_.kv_lora_rank + cfg_.qk_rope_head_dim);
  if (m.kind != model::KvSpill::kSlotKv || m.pos != tokens ||
      m.aux[0] != static_cast<int64_t>(model::KvSpill::kLayoutVersion) ||
      m.aux[1] != static_cast<int64_t>(cfg_.n_csa_layers()) ||
      m.aux[2] != static_cast<int64_t>(kv_row_bytes) ||
      m.aux[3] != static_cast<int64_t>(spill_model_tag() & 0x7FFFFFFFFFFFFFFFULL) ||
      (m.companion != 0 && !spill_.has(m.companion))) {
    return false;
  }

  const size_t kv_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(kv_row_bytes);
  const size_t sc_bytes = static_cast<size_t>(tokens) * sizeof(uint16_t);
  const int n_csa = cfg_.n_csa_layers();
  std::vector<uint8_t> all_kv(static_cast<size_t>(n_csa) * kv_bytes);
  std::vector<uint8_t> all_sc(static_cast<size_t>(n_csa) * sc_bytes);

  int ci = 0;
  for (int l = 0; l < cfg_.layers; ++l) {
    if (!ranks_[0].csa_kv_i8[static_cast<size_t>(l)]) continue;
    if (in.read(all_kv.data() + static_cast<size_t>(ci) * kv_bytes, kv_bytes) != kv_bytes) return false;
    if (in.read(all_sc.data() + static_cast<size_t>(ci) * sc_bytes, sc_bytes) != sc_bytes) return false;
    ++ci;
  }
  // Verify whole-record CRC32 BEFORE mutating GPU KV cache or slot_pos_!
  if (!in.finish(&err)) return false;

  const size_t slot_kv_stride = static_cast<size_t>(opt_.max_ctx) * static_cast<size_t>(kv_row_bytes);
  const size_t slot_sc_stride = static_cast<size_t>(opt_.max_ctx);
  ci = 0;
  for (int l = 0; l < cfg_.layers; ++l) {
    if (!ranks_[0].csa_kv_i8[static_cast<size_t>(l)]) continue;
    for (int r = 0; r < tp_; ++r) {
      auto &rs = ranks_[static_cast<size_t>(r)];
      auto &q = fab_.compute(static_cast<size_t>(r));
      q.memcpy(rs.csa_kv_i8[static_cast<size_t>(l)] + static_cast<size_t>(slot) * slot_kv_stride,
               all_kv.data() + static_cast<size_t>(ci) * kv_bytes, kv_bytes);
      q.memcpy(rs.csa_kv_sc[static_cast<size_t>(l)] + static_cast<size_t>(slot) * slot_sc_stride,
               all_sc.data() + static_cast<size_t>(ci) * sc_bytes, sc_bytes);
    }
    for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
    ++ci;
  }
  slot_pos_[static_cast<size_t>(slot)] = static_cast<int32_t>(tokens);
  return true;
}

bool Ling33GpuEngine::snap_restore_disk(int slot, uint64_t key) {
  if (!spill_.is_open() || slot < 0 || slot >= opt_.slots || key == 0) return false;
  model::KvSpill::In in;
  model::KvSpill::Meta m;
  std::string err;
  if (!in.open(spill_, key, &m, &err)) return false;
  const size_t want_bytes = kda_slot_state_bytes();
  if (m.kind != model::KvSpill::kSnapshot || m.bytes != want_bytes ||
      m.aux[0] != static_cast<int64_t>(model::KvSpill::kLayoutVersion) ||
      m.aux[1] != static_cast<int64_t>(cfg_.n_kda_layers()) ||
      m.aux[3] != static_cast<int64_t>(spill_model_tag() & 0x7FFFFFFFFFFFFFFFULL)) {
    return false;
  }
  std::vector<uint8_t> blob(want_bytes);
  if (in.read(blob.data(), want_bytes) != want_bytes) return false;
  if (!in.finish(&err)) return false;
  unpack_kda_slot_from_host(slot, blob.data(), blob.size());
  slot_pos_[static_cast<size_t>(slot)] = static_cast<int32_t>(m.pos);
  return true;
}

void Ling33GpuEngine::spill_drop(uint64_t kv_key, uint64_t snap_key) {
  if (!spill_.is_open()) return;
  if (kv_key) spill_.erase(kv_key);
  if (snap_key) spill_.erase(snap_key);
}

}  // namespace xenithium::arch::ling33
