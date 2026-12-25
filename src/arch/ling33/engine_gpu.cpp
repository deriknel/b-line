// B-Line · Native multi-card Battlemage SYCL/ESIMD GPU Engine for inclusionAI/Ling-3.3-flash.
#include "xenithium/arch/ling33/engine_gpu.hpp"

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
  graphs_enabled_ = env_bool("XEN_LING33_GRAPHS", opt_.graphs);
  max_pf_rows_ = std::clamp(opt_.prefill_chunk > 0 ? opt_.prefill_chunk : 64, 1, 64);
  max_buf_rows_ = std::max(opt_.max_rows, max_pf_rows_);

  summary_ = detect_ling33_pack_summary(ck, cfg_);
  plan_ = plan_ling33_placement(cfg_, summary_, tp_, opt_.vram_gib, opt_.reserve_gib,
                                opt_.max_ctx, opt_.slots, opt_.kv_int4 ? 0 : 1,
                                opt_.cpu_embed, opt_.kv_token_split);

  slot_pos_.assign(static_cast<size_t>(opt_.slots), 0);
  last_picks_.assign(static_cast<size_t>(opt_.max_rows), 0);
  ranks_.resize(static_cast<size_t>(tp_));

  try {
    load_weights(ck);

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
    if (embed_host_bf16_) { fab_.release(embed_host_bf16_); embed_host_bf16_ = nullptr; }
    if (embed_stage_host_) { fab_.release(embed_stage_host_); embed_stage_host_ = nullptr; }

    for (int r = 0; r < tp_; ++r) {
      auto &rs = ranks_[static_cast<size_t>(r)];
      auto &q = fab_.compute(static_cast<size_t>(r));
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
      rel(rs.h_cur); rel(rs.h_norm); rel(rs.kda_out);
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
    }
  } catch (...) {
  }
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
    rs.h_cur = static_cast<bf16 *>(fab_.alloc(ur, R * H * sizeof(bf16)));
    rs.h_norm = static_cast<bf16 *>(fab_.alloc(ur, R * H * sizeof(bf16)));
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
    fab_.compute(ur).wait();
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

void Ling33GpuEngine::enqueue_decode_layer_local(int r, int l, int rows) {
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

    k_ling33_kda_step_esimd(q, rows, rs.slots_dev, nh, cfg_.head_dim, cfg_.short_conv_kernel_size, ld.kda_dt_per_head,
                            rs.q_buf, rs.k_buf, rs.v_buf, rs.f_buf, rs.b_f32, rs.g_buf,
                            ld.kda_q_conv_w, ld.kda_k_conv_w, ld.kda_v_conv_w,
                            ld.kda_a_log, ld.kda_dt_bias, ld.kda_o_norm,
                            rs.kda_q_conv[static_cast<size_t>(l)], rs.kda_k_conv[static_cast<size_t>(l)],
                            rs.kda_v_conv[static_cast<size_t>(l)], rs.kda_rec[static_cast<size_t>(l)],
                            rs.kda_out, cfg_.kda_lower_bound, cfg_.rms_eps);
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

    k_ling33_csa_mla_step_esimd(q, rows, rs.slots_dev, rs.pos_dev, static_cast<int>(opt_.max_ctx),
                                nh, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                                rs.csa_q_abs, rs.csa_q_pe, rs.csa_kv_lat, rs.csa_k_pe, rs.csa_g,
                                rs.rope_cos_dev, rs.rope_sin_dev,
                                rs.csa_kv_i8[static_cast<size_t>(l)], rs.csa_kv_sc[static_cast<size_t>(l)],
                                opt_.kv_int4, csa_scale, rs.csa_ctx_lat);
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
    k_ling33_route_noaux_tc_esimd(q, rows, cfg_.n_routed_experts, cfg_.n_group, cfg_.topk_group, cfg_.topk,
                                  cfg_.norm_topk_prob, cfg_.routed_scaling_factor,
                                  rs.router_logits, ld.router_bias, rs.topk_ids, rs.topk_w);

    const float exp_lim = cfg_.expert_limit(l);
    const int exp_tot = ld.exp_hot_count + ld.exp_cold_count;
    if (ld.fmt.gu_fmt == Ling33ExpertFmt::int4_g128) {
      k_ling33_moe_int4_g128_esimd(q, rows, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                                   ld.exp_begin, ld.exp_hot_count, exp_tot, rs.h_norm, rs.topk_ids, rs.topk_w,
                                   ld.gu_int4_pk, ld.gu_int4_sc, ld.dn_int4_pk, ld.dn_int4_sc,
                                   ld.cold_gu_int4_pk_host, ld.cold_gu_int4_sc_host,
                                   ld.cold_dn_int4_pk_host, ld.cold_dn_int4_sc_host,
                                   rs.moe_act, rs.moe_part, exp_lim);
    } else if (ling33_fmt_is_iq(ld.fmt.gu_fmt)) {
      k_ling33_moe_iq_esimd(q, ld.fmt.gu_fmt, rows, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                            ld.exp_begin, ld.exp_hot_count, exp_tot, rs.h_norm, rs.topk_ids, rs.topk_w,
                            ld.gu_iq_soa16, ld.dn_iq_soa16, ld.cold_gu_iq_host, ld.cold_dn_iq_host,
                            rs.iq_tables, rs.moe_act, rs.moe_part, exp_lim);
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

void Ling33GpuEngine::allreduce_moe_wire_i8(int rows) {
  for (int r = 0; r < tp_; ++r) {
    auto &rs = ranks_[static_cast<size_t>(r)];
    k_ling33_wire_i8_pack_esimd(fab_.compute(static_cast<size_t>(r)), rows, cfg_.hidden,
                                rs.moe_part, rs.wire_q8, rs.wire_sc);
  }
  for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
  for (int r = 0; r < tp_; ++r) {
    auto &rs = ranks_[static_cast<size_t>(r)];
    k_ling33_wire_i8_reduce_add_esimd(fab_.compute(static_cast<size_t>(r)), rows, cfg_.hidden, tp_,
                                      rs.peer_q8_dev, rs.peer_sc_dev, rs.h_cur);
  }
  for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
}

void Ling33GpuEngine::run_decode_eager(int rows) {
  for (int l = 0; l < cfg_.layers; ++l) {
    for (int r = 0; r < tp_; ++r) enqueue_decode_layer_local(r, l, rows);
    if (cfg_.is_moe_layer(l)) allreduce_moe_wire_i8(rows);
  }
  for (int r = 0; r < tp_; ++r) enqueue_head_rows(r, rows, 0);
  for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
}

bool Ling33GpuEngine::run_decode_graphed(int rows) {
  if (!graphs_enabled_) return false;
  last_step_recorded_ = false;
  try {
    const bool need_record = (ranks_[0].decode_graphs.find(rows) == ranks_[0].decode_graphs.end());
    if (need_record) {
      for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
      for (int r = 0; r < tp_; ++r) {
        auto &rs = ranks_[static_cast<size_t>(r)];
        auto &q = fab_.compute(static_cast<size_t>(r));
        DecodeGraphSet gs;
        if (tp_ == 1) {
          gs.full_graph = record_exec_graph(q, [&]() {
            for (int l = 0; l < cfg_.layers; ++l) {
              enqueue_decode_layer_local(0, l, rows);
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
              enqueue_decode_layer_local(r, l, rows);
            }
          });
          gs.moe_local.resize(static_cast<size_t>(cfg_.layers));
          gs.wire_pack.resize(static_cast<size_t>(cfg_.layers));
          gs.wire_reduce.resize(static_cast<size_t>(cfg_.layers));
          for (int l = cfg_.first_k_dense_replace; l < cfg_.layers; ++l) {
            gs.moe_local[static_cast<size_t>(l)] = record_exec_graph(q, [&]() {
              enqueue_decode_layer_local(r, l, rows);
              k_ling33_wire_i8_pack_esimd(q, rows, cfg_.hidden, rs.moe_part, rs.wire_q8, rs.wire_sc);
            });
            gs.wire_reduce[static_cast<size_t>(l)] = record_exec_graph(q, [&]() {
              k_ling33_wire_i8_reduce_add_esimd(q, rows, cfg_.hidden, tp_, rs.peer_q8_dev, rs.peer_sc_dev, rs.h_cur);
            });
          }
          gs.head_graph = record_exec_graph(q, [&]() { enqueue_head_rows(r, rows, 0); });
        }
        rs.decode_graphs.emplace(rows, std::move(gs));
      }
      last_step_recorded_ = true;
    }

    // Replay captured SYCL graphs!
    if (tp_ == 1) {
      fab_.compute(0).ext_oneapi_graph(*ranks_[0].decode_graphs.at(rows).full_graph).wait();
    } else {
      for (int r = 0; r < tp_; ++r) {
        fab_.compute(static_cast<size_t>(r)).ext_oneapi_graph(*ranks_[static_cast<size_t>(r)].decode_graphs.at(rows).dense_prefix);
      }
      for (int l = cfg_.first_k_dense_replace; l < cfg_.layers; ++l) {
        for (int r = 0; r < tp_; ++r) {
          fab_.compute(static_cast<size_t>(r)).ext_oneapi_graph(*ranks_[static_cast<size_t>(r)].decode_graphs.at(rows).moe_local[static_cast<size_t>(l)]);
        }
        for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
        for (int r = 0; r < tp_; ++r) {
          fab_.compute(static_cast<size_t>(r)).ext_oneapi_graph(*ranks_[static_cast<size_t>(r)].decode_graphs.at(rows).wire_reduce[static_cast<size_t>(l)]);
        }
        for (int r = 0; r < tp_; ++r) fab_.compute(static_cast<size_t>(r)).wait();
      }
      for (int r = 0; r < tp_; ++r) {
        fab_.compute(static_cast<size_t>(r)).ext_oneapi_graph(*ranks_[static_cast<size_t>(r)].decode_graphs.at(rows).head_graph);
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

  // Precompute host-FP64 exact RoPE cos/sin for all `chunk` positions [pos0 .. pos0+chunk-1]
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

        // Single-launch chunked KDA recurrence over all `chunk` tokens!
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

        // Batched 2-phase causal CSA MLA prefill over all `chunk` tokens!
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

        const float exp_lim = cfg_.expert_limit(l);
        const int exp_tot = ld.exp_hot_count + ld.exp_cold_count;
        if (ld.fmt.gu_fmt == Ling33ExpertFmt::int4_g128) {
          k_ling33_moe_int4_g128_esimd(q, chunk, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                                       ld.exp_begin, ld.exp_hot_count, exp_tot, rs.h_norm, rs.topk_ids, rs.topk_w,
                                       ld.gu_int4_pk, ld.gu_int4_sc, ld.dn_int4_pk, ld.dn_int4_sc,
                                       ld.cold_gu_int4_pk_host, ld.cold_gu_int4_sc_host,
                                       ld.cold_dn_int4_pk_host, ld.cold_dn_int4_sc_host,
                                       rs.moe_act, rs.moe_part, exp_lim);
        } else if (ling33_fmt_is_iq(ld.fmt.gu_fmt)) {
          k_ling33_moe_iq_esimd(q, ld.fmt.gu_fmt, chunk, cfg_.topk, cfg_.hidden, cfg_.moe_intermediate,
                                ld.exp_begin, ld.exp_hot_count, exp_tot, rs.h_norm, rs.topk_ids, rs.topk_w,
                                ld.gu_iq_soa16, ld.dn_iq_soa16, ld.cold_gu_iq_host, ld.cold_dn_iq_host,
                                rs.iq_tables, rs.moe_act, rs.moe_part, exp_lim);
        }
      }
    }

    if (cfg_.is_moe_layer(l)) allreduce_moe_wire_i8(chunk);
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
  // Run final norm + lm_head ONLY on the last prompt token!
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
  for (int i = 0; i < rows; ++i) {
    const int s = slots[static_cast<size_t>(i)];
    if (s < 0 || s >= opt_.slots) throw std::out_of_range("Ling33GpuEngine::step: slot OOB");
    const int32_t p = slot_pos_[static_cast<size_t>(s)];
    if (p >= opt_.max_ctx) throw std::runtime_error("Ling33GpuEngine::step: context capacity exceeded");
    pos_host[static_cast<size_t>(i)] = p;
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

  if (!run_decode_graphed(rows)) {
    last_step_recorded_ = false;
    run_decode_eager(rows);
  }

  for (int i = 0; i < rows; ++i) {
    slot_pos_[static_cast<size_t>(slots[static_cast<size_t>(i)])] += 1;
  }
  finalize_picks(rows);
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

}  // namespace xenithium::arch::ling33
