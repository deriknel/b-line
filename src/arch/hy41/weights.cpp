#include "xenithium/arch/hy41/weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

#include "xenithium/arch/hy41/engram.hpp"
#include "xenithium/arch/hy41/host_ops.hpp"

namespace xenithium::arch::hy41 {

namespace {

std::vector<uint8_t> read_raw_slice(const model::Checkpoint &ck, const model::TensorInfo &ti,
                                    uint64_t rel_byte_off, uint64_t nbytes) {
  if (rel_byte_off > ti.bytes || nbytes > ti.bytes - rel_byte_off) {
    throw std::runtime_error("hy41: slice OOB on tensor " + ti.name);
  }
  const auto &sh = ck.shards().at(ti.shard);
  std::vector<uint8_t> buf(static_cast<size_t>(nbytes));
  if (nbytes == 0) return buf;
  int fd = ::open(sh.path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("hy41: cannot open shard " + sh.path);
  uint64_t done = 0;
  const uint64_t base_off = ti.offset + rel_byte_off;
  while (done < nbytes) {
    const ssize_t got = ::pread(fd, buf.data() + done, static_cast<size_t>(nbytes - done),
                                static_cast<off_t>(base_off + done));
    if (got > 0) {
      done += static_cast<uint64_t>(got);
    } else if (got < 0 && errno == EINTR) {
      continue;
    } else {
      const int e = (got < 0) ? errno : 0;
      ::close(fd);
      throw std::runtime_error("hy41: short read on " + ti.name + " (got=" + std::to_string(done) +
                               "/" + std::to_string(nbytes) + ", errno=" + std::to_string(e) + ")");
    }
  }
  ::close(fd);
  return buf;
}

std::vector<uint8_t> read_raw(const model::Checkpoint &ck, const model::TensorInfo &ti) {
  return read_raw_slice(ck, ti, 0, ti.bytes);
}

std::vector<float> read_f32_tensor(const model::Checkpoint &ck, const std::string &name) {
  const auto &ti = ck.at(name);
  const auto raw = read_raw(ck, ti);
  const size_t n = static_cast<size_t>(ti.numel());
  std::vector<float> out(n);
  if (ti.dtype_str == "F32") {
    std::memcpy(out.data(), raw.data(), n * 4);
  } else if (ti.dtype_str == "BF16") {
    const auto *p = reinterpret_cast<const uint16_t *>(raw.data());
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
  } else if (ti.dtype_str == "F16") {
    const auto *p = reinterpret_cast<const sycl::half *>(raw.data());
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
  } else {
    throw std::runtime_error("hy41: unsupported float tensor dtype " + ti.dtype_str + " on " + name);
  }
  return out;
}

std::vector<uint16_t> read_bf16_linear(const model::Checkpoint &ck, const std::string &prefix) {
  const std::string wk = prefix + ".weight";
  const std::string sk = prefix + ".weight_scale";
  const auto &ti = ck.at(wk);
  const int64_t n = ti.numel();
  if (ck.find(sk) != nullptr && ti.dtype_str == "F8_E4M3") {
    const auto raw_w = read_raw(ck, ti);
    const auto sc_f32 = read_f32_tensor(ck, sk);
    const int N = static_cast<int>(ti.dim(0));
    const int K = static_cast<int>(ti.dim(1));
    const int64_t exp_sc = static_cast<int64_t>((N + 127) / 128) * static_cast<int64_t>((K + 127) / 128);
    if (static_cast<int64_t>(sc_f32.size()) != exp_sc) {
      throw std::runtime_error("hy41: weight_scale numel mismatch on " + wk);
    }
    std::vector<uint16_t> out(static_cast<size_t>(N) * static_cast<size_t>(K));
    dequant_fp8_block128_to_bf16(raw_w.data(), sc_f32.data(), N, K, out.data());
    return out;
  }
  const auto raw = read_raw(ck, ti);
  std::vector<uint16_t> out(static_cast<size_t>(n));
  if (ti.dtype_str == "BF16") {
    std::memcpy(out.data(), raw.data(), static_cast<size_t>(n) * 2);
  } else if (ti.dtype_str == "F32") {
    const auto *p = reinterpret_cast<const float *>(raw.data());
    for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = f32_to_bf16_rne(p[i]);
  } else {
    throw std::runtime_error("hy41: unsupported linear dtype " + ti.dtype_str + " on " + wk);
  }
  return out;
}

std::vector<uint16_t> read_bf16_vec(const model::Checkpoint &ck, const std::string &name) {
  const auto &ti = ck.at(name);
  const auto raw = read_raw(ck, ti);
  const size_t n = static_cast<size_t>(ti.numel());
  std::vector<uint16_t> out(n);
  if (ti.dtype_str == "BF16") {
    std::memcpy(out.data(), raw.data(), n * 2);
  } else if (ti.dtype_str == "F32") {
    const auto *p = reinterpret_cast<const float *>(raw.data());
    for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_rne(p[i]);
  } else {
    throw std::runtime_error("hy41: unsupported bf16 vec dtype " + ti.dtype_str + " on " + name);
  }
  return out;
}

// Slice rows [row_begin .. row_begin + row_count) of a [N, K] BF16 matrix
std::vector<uint16_t> slice_rows_bf16(const std::vector<uint16_t> &mat, int K, int row_begin, int row_count) {
  if (K <= 0 || row_begin < 0 || row_count < 0 ||
      static_cast<size_t>(row_begin + row_count) * static_cast<size_t>(K) > mat.size()) {
    throw std::runtime_error("hy41: slice_rows_bf16 OOB");
  }
  std::vector<uint16_t> out(static_cast<size_t>(row_count) * static_cast<size_t>(K));
  const size_t off = static_cast<size_t>(row_begin) * static_cast<size_t>(K);
  std::memcpy(out.data(), mat.data() + off, out.size() * 2);
  return out;
}

// Slice cols [col_begin .. col_begin + col_count) of a [N, K] BF16 matrix -> [N, col_count]
std::vector<uint16_t> slice_cols_bf16(const std::vector<uint16_t> &mat, int N, int K, int col_begin, int col_count) {
  if (N < 0 || K <= 0 || col_begin < 0 || col_count < 0 || col_begin + col_count > K ||
      static_cast<size_t>(N) * static_cast<size_t>(K) != mat.size()) {
    throw std::runtime_error("hy41: slice_cols_bf16 OOB");
  }
  std::vector<uint16_t> out(static_cast<size_t>(N) * static_cast<size_t>(col_count));
  for (int r = 0; r < N; ++r) {
    std::memcpy(out.data() + static_cast<size_t>(r) * static_cast<size_t>(col_count),
                mat.data() + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(col_begin),
                static_cast<size_t>(col_count) * 2);
  }
  return out;
}

}  // namespace

CardWeights::~CardWeights() { free_all(); }

void CardWeights::free_all() {
  for (void *p : raw_host_allocs) std::free(p);
  raw_host_allocs.clear();
  if (!q) return;
  if (has_any_iq_experts) {
    free_hy41_iq_tables(*q, iq_tables);
    has_any_iq_experts = false;
  }
  for (void *p : dev_allocs) sycl::free(p, *q);
  for (void *p : host_allocs) sycl::free(p, *q);
  if (stage_buf) sycl::free(stage_buf, *q);
  dev_allocs.clear();
  host_allocs.clear();
  stage_buf = nullptr;
  stage_cap = 0;
  q = nullptr;
}

void CardWeights::upload_pinned(void *dst_dev, const void *src_host, size_t nbytes) {
  if (nbytes == 0) return;
  std::lock_guard<std::mutex> lk(upload_mu);
  if (nbytes > stage_cap) {
    if (stage_buf) sycl::free(stage_buf, *q);
    const size_t cap = std::max(nbytes, size_t{64} * 1024 * 1024);
    stage_buf = sycl::malloc_host(cap, *q);
    if (!stage_buf) throw std::runtime_error("hy41: sycl::malloc_host staging failed");
    stage_cap = cap;
  }
  std::memcpy(stage_buf, src_host, nbytes);
  q->memcpy(dst_dev, stage_buf, nbytes).wait();
}

void load_card_weights(const Config &cfg, const model::Checkpoint &ck,
                       int rank, int tp, int hot_experts_per_layer,
                       sycl::queue &q, CardWeights &out,
                       const Hy41HotRanker *hot_ranker,
                       bool use_dense_i8,
                       bool keep_all_host_experts) {
  out.rank = rank;
  out.tp = tp;
  out.q = &q;
  out.used_dense_i8 = use_dense_i8;
  const auto pack_fmts = detect_hy41_pack_summary(ck, cfg.layers, cfg.first_k_dense_replace, cfg.n_routed_experts, cfg.moe_hidden, cfg.moe_intermediate);
  if (pack_fmts.has_any_iq) {
    out.iq_tables = upload_hy41_iq_tables(q);
    out.has_any_iq_experts = true;
  }
  double hit_rate_sum = 0.0;
  int hit_rate_cnt = 0;

  auto up_bf16 = [&](const std::vector<uint16_t> &v) -> bf16 * {
    bf16 *p = out.alloc_dev<bf16>(v.size());
    out.upload_pinned(p, v.data(), v.size() * 2);
    return p;
  };
  const Hy41DenseQuantMode dq_mode = use_dense_i8 ? parse_hy41_dense_quant_mode() : Hy41DenseQuantMode::q8;
  out.dense_quant_label = hy41_dense_quant_mode_label(dq_mode, use_dense_i8);

  auto up_linear_fmt = [&](const std::vector<uint16_t> &v, int N, int K, DenseFmt req_fmt, bool stream_l2 = true) -> LinearW {
    LinearW lw;
    if (!use_dense_i8 || req_fmt == DenseFmt::bf16 || (N % 16) != 0 || (K % 32) != 0) {
      lw.bf16_w = up_bf16(v);
      lw.fmt = DenseFmt::bf16;
      return lw;
    }
    lw.stream_l2 = stream_l2;
    if (req_fmt == DenseFmt::i4_g32) {
      std::vector<uint32_t> w_lo;
      std::vector<uint16_t> w_sc;
      pack_dense_i4_g32_soa16(v.data(), N, K, w_lo, w_sc);
      lw.w_lo = out.alloc_dev<uint32_t>(w_lo.size());
      lw.w_sc = out.alloc_dev<bf16>(w_sc.size());
      lw.fmt = DenseFmt::i4_g32;
      out.upload_pinned(lw.w_lo, w_lo.data(), w_lo.size() * sizeof(uint32_t));
      out.upload_pinned(lw.w_sc, w_sc.data(), w_sc.size() * sizeof(uint16_t));
      return lw;
    }
    if (req_fmt == DenseFmt::q6_g32) {
      std::vector<uint32_t> w_lo, w_hi;
      std::vector<uint16_t> w_sc;
      pack_dense_q6_g32_soa16(v.data(), N, K, w_lo, w_hi, w_sc);
      lw.w_lo = out.alloc_dev<uint32_t>(w_lo.size());
      lw.w_hi = out.alloc_dev<uint32_t>(w_hi.size());
      lw.w_sc = out.alloc_dev<bf16>(w_sc.size());
      lw.fmt = DenseFmt::q6_g32;
      out.upload_pinned(lw.w_lo, w_lo.data(), w_lo.size() * sizeof(uint32_t));
      out.upload_pinned(lw.w_hi, w_hi.data(), w_hi.size() * sizeof(uint32_t));
      out.upload_pinned(lw.w_sc, w_sc.data(), w_sc.size() * sizeof(uint16_t));
      return lw;
    }
    std::vector<int8_t> q8_vnni;
    std::vector<uint16_t> sc_vnni;
    pack_dense_q8_g32_vnni(v.data(), N, K, q8_vnni, sc_vnni);
    lw.i8_w = out.alloc_dev<int8_t>(q8_vnni.size());
    lw.i8_sc = out.alloc_dev<bf16>(sc_vnni.size());
    lw.fmt = DenseFmt::q8_g32;
    lw.vnni = true;
    out.upload_pinned(lw.i8_w, q8_vnni.data(), q8_vnni.size());
    out.upload_pinned(lw.i8_sc, sc_vnni.data(), sc_vnni.size() * 2);
    return lw;
  };
  auto up_linear = [&](const std::vector<uint16_t> &v, int N, int K, bool stream_l2 = true) -> LinearW {
    return up_linear_fmt(v, N, K, DenseFmt::q8_g32, stream_l2);
  };
  struct RowBandSpec {
    const std::vector<uint16_t> *mat;
    int rows;
    DenseFmt fmt;
  };
  auto make_band_from_lw = [](const LinearW &sub, int start, int end) -> DenseBand {
    if (sub.fmt != DenseFmt::q8_g32 && sub.fmt != DenseFmt::i4_g32 && sub.fmt != DenseFmt::q6_g32) {
      throw std::invalid_argument("hy41: make_band_from_lw requires quantized band format (q8/i4/q6)");
    }
    DenseBand b;
    b.fmt = sub.fmt;
    b.start = start;
    b.end = end;
    if (sub.fmt == DenseFmt::q8_g32) {
      b.w_lo = sub.i8_w;
      b.w_hi = nullptr;
      b.w_sc = sub.i8_sc;
    } else {
      b.w_lo = sub.w_lo;
      b.w_hi = sub.w_hi;
      b.w_sc = sub.w_sc;
    }
    return b;
  };
  auto up_linear_row_banded = [&](const std::vector<RowBandSpec> &specs, int K, bool stream_l2 = true) -> LinearW {
    if (specs.empty() || specs.size() > 4 || (K % 32) != 0) {
      throw std::invalid_argument("hy41: up_linear_row_banded requires 1..4 bands and K%32==0");
    }
    LinearW lw;
    lw.fmt = DenseFmt::row_banded;
    lw.stream_l2 = stream_l2;
    lw.n_bands = static_cast<int>(specs.size());
    int t_cur = 0;
    for (int i = 0; i < lw.n_bands; ++i) {
      if ((specs[static_cast<size_t>(i)].rows % 16) != 0) {
        throw std::invalid_argument("hy41: up_linear_row_banded requires band rows%16==0");
      }
      const int rt = specs[static_cast<size_t>(i)].rows / 16;
      LinearW sub = up_linear_fmt(*specs[static_cast<size_t>(i)].mat, specs[static_cast<size_t>(i)].rows, K,
                                  specs[static_cast<size_t>(i)].fmt, stream_l2);
      lw.bands[i] = make_band_from_lw(sub, t_cur, t_cur + rt);
      t_cur += rt;
    }
    return lw;
  };
  auto up_linear_k_banded = [&](const std::vector<uint16_t> &m0, int k0, DenseFmt fmt0,
                                const std::vector<uint16_t> &m1, int k1, DenseFmt fmt1,
                                int N, bool stream_l2 = true) -> LinearW {
    if ((N % 16) != 0 || (k0 % 32) != 0 || (k1 % 32) != 0) {
      throw std::invalid_argument("hy41: up_linear_k_banded requires N%16==0 && k0%32==0 && k1%32==0");
    }
    LinearW lw;
    lw.fmt = DenseFmt::k_banded;
    lw.stream_l2 = stream_l2;
    lw.n_bands = 2;
    const int ng0 = k0 / 32;
    const int ng1 = k1 / 32;
    LinearW s0 = up_linear_fmt(m0, N, k0, fmt0, stream_l2);
    LinearW s1 = up_linear_fmt(m1, N, k1, fmt1, stream_l2);
    lw.bands[0] = make_band_from_lw(s0, 0, ng0);
    lw.bands[1] = make_band_from_lw(s1, ng0, ng0 + ng1);
    return lw;
  };
  // Decide target format for an L1..41 matrix (with optional NVFP4-g16 fake-quant in d_fq mode).
  // clean_tier: 0 = spiky (o_proj/linear_gate/kv_a/shared_*), 1 = attn-clean (q_a/q_b), 2 = moe-clean (routed_dn/up, eng_kv)
  auto pick_spiky_fmt = [&](int lid, std::vector<uint16_t> &full_mat, int full_n, int full_k, int clean_tier) -> DenseFmt {
    if (lid == 0 || dq_mode == Hy41DenseQuantMode::q8) return DenseFmt::q8_g32;
    if (dq_mode == Hy41DenseQuantMode::q6) return DenseFmt::q6_g32;
    if (dq_mode == Hy41DenseQuantMode::a) {
      return (clean_tier >= 2) ? DenseFmt::i4_g32 : DenseFmt::q6_g32;
    }
    if (dq_mode == Hy41DenseQuantMode::b1) {
      return (clean_tier >= 1) ? DenseFmt::i4_g32 : DenseFmt::q6_g32;
    }
    if (dq_mode == Hy41DenseQuantMode::c) {
      const float w_out = compute_bf16_w_outlier(full_mat.data(), full_mat.size());
      return (w_out <= 25.0f) ? DenseFmt::i4_g32 : DenseFmt::q6_g32;
    }
    // d_fq: clean families run real I4_G32; spiky families run exact NVFP4-g16 fake-quant into Q8_G32!
    if (clean_tier >= 1) return DenseFmt::i4_g32;
    fake_quant_nvfp4_g16_bf16(full_mat, full_n, full_k);
    return DenseFmt::q8_g32;
  };
  auto up_f32 = [&](const std::vector<float> &v) -> float * {
    float *p = out.alloc_dev<float>(v.size());
    out.upload_pinned(p, v.data(), v.size() * sizeof(float));
    return p;
  };

  // Trunk (embed kept on host RAM for rank 0 -> 0 VRAM; lm_head TP-sharded when vocab%(tp*16)==0!)
  const bool shard_lm = (tp > 1) && ((cfg.vocab % (tp * 16)) == 0);
  if (rank == 0) {
    out.embed_host_bf16 = read_bf16_vec(ck, "model.embed_tokens.weight");
  }
  if (shard_lm || rank == 0) {
    const int vpc = shard_lm ? (cfg.vocab / tp) : cfg.vocab;
    const int v0 = shard_lm ? (rank * vpc) : 0;
    out.lm_head_sharded = shard_lm;
    out.lm_head_v0 = v0;
    out.lm_head_vpc = vpc;
    auto full_lm = read_bf16_vec(ck, "lm_head.weight");
    // LM_STREAM=0 per B-Line cookbook: keep lm_head cached cleanly without L2 streaming penalty!
    if (shard_lm) {
      out.lm_head_w = up_linear(slice_rows_bf16(full_lm, cfg.hidden, v0, vpc), vpc, cfg.hidden, /*stream_l2=*/false);
    } else {
      out.lm_head_w = up_linear(full_lm, cfg.vocab, cfg.hidden, /*stream_l2=*/false);
    }
    out.final_norm = up_bf16(read_bf16_vec(ck, "model.norm.weight"));
    out.hc_head_fn = up_f32(read_f32_tensor(ck, "model.hc_head.hc_head_fn"));
    out.hc_head_base = up_f32(read_f32_tensor(ck, "model.hc_head.hc_head_base"));
    out.hc_head_scale = up_f32(read_f32_tensor(ck, "model.hc_head.hc_head_scale"));
  }

  const bool int4_xmx = []() {
    const char *e = std::getenv("XEN_HY41_INT4_XMX");
    if (!e || !*e) return true;
    return std::string_view(e) != "0" && std::string_view(e) != "off" && std::string_view(e) != "false";
  }();
  const bool kvb_q8 = use_dense_i8 && []() {
    const char *e = std::getenv("XEN_HY41_KVB_Q8");
    if (!e || !*e) return true;
    return std::string_view(e) != "0" && std::string_view(e) != "off" && std::string_view(e) != "false";
  }();
  auto pack_q8_vnni_host = [](const uint16_t *src, int N, int K,
                              std::vector<int8_t> &q8_out, std::vector<uint16_t> &sc_out) {
    const int ntiles = N / 16;
    const int ng = K / 32;
    q8_out.resize(static_cast<size_t>(ng) * static_cast<size_t>(ntiles) * 512u);
    sc_out.resize(static_cast<size_t>(ng) * static_cast<size_t>(ntiles) * 16u);
    for (int g = 0; g < ng; ++g) {
      for (int t = 0; t < ntiles; ++t) {
        const size_t blk = static_cast<size_t>(t) * static_cast<size_t>(ng) + static_cast<size_t>(g);
        uint16_t *sdst = sc_out.data() + blk * 16u;
        int8_t *bdst0 = q8_out.data() + blk * 512u;
        int8_t *bdst1 = bdst0 + 256u;
        for (int lane = 0; lane < 16; ++lane) {
          const int r = t * 16 + lane;
          const uint16_t *sg = src + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(g) * 32u;
          float vals[32];
          float am = 0.0f;
          for (int i = 0; i < 32; ++i) {
            const float fv = bf16_to_f32(sg[i]);
            vals[i] = fv;
            const float af = std::fabs(fv);
            if (af > am) am = af;
          }
          const float sv = (am > 1e-12f) ? (am / 127.0f) : 1.0f;
          const uint16_t sb = f32_to_bf16_rne(sv);
          sdst[lane] = sb;
          const float inv = (am > 1e-12f) ? (1.0f / bf16_to_f32(sb)) : 0.0f;
          int8_t q[32];
          for (int i = 0; i < 32; ++i) {
            int iv = static_cast<int>(std::lrintf(vals[i] * inv));
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            q[i] = static_cast<int8_t>(iv);
          }
          for (int kp = 0; kp < 8; ++kp) {
            bdst0[kp * 32 + lane * 2 + 0] = q[kp * 2 + 0];
            bdst0[kp * 32 + lane * 2 + 1] = q[kp * 2 + 1];
            bdst1[kp * 32 + lane * 2 + 0] = q[16 + kp * 2 + 0];
            bdst1[kp * 32 + lane * 2 + 1] = q[16 + kp * 2 + 1];
          }
        }
      }
    }
  };
  const ShardRange er = cfg.expert_range(rank, tp);
  const int e_local = er.count;
  const int hot_e = std::clamp(hot_experts_per_layer, 0, e_local);
  const int cold_e = e_local - hot_e;

  // Allocate reusable cold-expert bounce buffer if any expert lives in host RAM!
  if (cold_e > 0) {
    const size_t gu_pk_elems = static_cast<size_t>(2 * cfg.moe_intermediate) * static_cast<size_t>(cfg.moe_hidden / 8);
    const size_t gu_sc_elems = static_cast<size_t>(2 * cfg.moe_intermediate) * static_cast<size_t>(cfg.moe_hidden / 128);
    const size_t dn_pk_elems = static_cast<size_t>(cfg.moe_hidden) * static_cast<size_t>(cfg.moe_intermediate / 8);
    const size_t dn_sc_elems = static_cast<size_t>(cfg.moe_hidden) * static_cast<size_t>(cfg.moe_intermediate / 128);
    out.bounce_gu_packed = out.alloc_dev<uint32_t>(gu_pk_elems);
    out.bounce_gu_scale = out.alloc_dev<bf16>(gu_sc_elems);
    out.bounce_dn_packed = out.alloc_dev<uint32_t>(dn_pk_elems);
    out.bounce_dn_scale = out.alloc_dev<bf16>(dn_sc_elems);
  }

  out.layers.resize(static_cast<size_t>(cfg.layers));
  for (int lid = 0; lid < cfg.layers; ++lid) {
    LayerWeights &lw = out.layers[static_cast<size_t>(lid)];
    const std::string p = "model.layers." + std::to_string(lid);

    // Norms & iHC
    lw.input_ln = up_bf16(read_bf16_vec(ck, p + ".input_layernorm.weight"));
    lw.post_attn_ln = up_bf16(read_bf16_vec(ck, p + ".post_attention_layernorm.weight"));
    lw.hc_attn_fn = up_f32(read_f32_tensor(ck, p + ".hc_attn_layer.hc_pre.hc_fn"));
    lw.hc_attn_base = up_f32(read_f32_tensor(ck, p + ".hc_attn_layer.hc_pre.hc_base"));
    lw.hc_attn_scale = up_f32(read_f32_tensor(ck, p + ".hc_attn_layer.hc_pre.hc_scale"));
    lw.hc_mlp_fn = up_f32(read_f32_tensor(ck, p + ".hc_mlp_layer.hc_pre.hc_fn"));
    lw.hc_mlp_base = up_f32(read_f32_tensor(ck, p + ".hc_mlp_layer.hc_pre.hc_base"));
    lw.hc_mlp_scale = up_f32(read_f32_tensor(ck, p + ".hc_mlp_layer.hc_pre.hc_scale"));

    // MLA Attention (head-sharded cleanly for TP=1, 2, 3, 4!)
    const ShardRange hr = cfg.head_range(lid, rank, tp);
    lw.head_begin = hr.begin;
    lw.local_heads = hr.count;
    const int tot_heads = cfg.is_swa_layer(lid) ? cfg.swa_heads : cfg.dsa_heads;
    const std::string ap = p + ".self_attn";

    // Fused [linear_gate ; q_a_proj ; kv_a_proj (; idx_wk)] -> 1 launch (zero-divergence row-banded in b1/c/d_fq!)
    {
      auto full_lg = read_bf16_linear(ck, ap + ".linear_gate");
      auto qa_mat = read_bf16_linear(ck, ap + ".q_a_proj");
      auto kva_mat = read_bf16_linear(ck, ap + ".kv_a_proj_with_mqa");
      const bool fuse_idx_wk = !cfg.is_swa_layer(lid) &&
                               (ck.find(ap + ".compressed_indexer.token_key_projection.weight") != nullptr);
      std::vector<uint16_t> idx_wk_mat;
      if (fuse_idx_wk) {
        idx_wk_mat = read_bf16_linear(ck, ap + ".compressed_indexer.token_key_projection");
        lw.qkvg_has_idx_wk = true;
      }
      const DenseFmt fmt_lg = pick_spiky_fmt(lid, full_lg, tot_heads * cfg.v_head_dim, cfg.hidden, /*clean_tier=*/0);
      const DenseFmt fmt_qa = pick_spiky_fmt(lid, qa_mat, cfg.q_lora_rank, cfg.hidden, /*clean_tier=*/1);
      const DenseFmt fmt_kva = pick_spiky_fmt(lid, kva_mat, 576, cfg.hidden, /*clean_tier=*/0);
      const auto lg_slice = slice_rows_bf16(full_lg, cfg.hidden, hr.begin * cfg.v_head_dim, hr.count * cfg.v_head_dim);
      if (lid == 0 || dq_mode == Hy41DenseQuantMode::q8 || !use_dense_i8 || (cfg.hidden % 32) != 0) {
        std::vector<uint16_t> qkvg;
        qkvg.reserve(lg_slice.size() + qa_mat.size() + kva_mat.size() + idx_wk_mat.size());
        qkvg.insert(qkvg.end(), lg_slice.begin(), lg_slice.end());
        qkvg.insert(qkvg.end(), qa_mat.begin(), qa_mat.end());
        qkvg.insert(qkvg.end(), kva_mat.begin(), kva_mat.end());
        if (fuse_idx_wk) qkvg.insert(qkvg.end(), idx_wk_mat.begin(), idx_wk_mat.end());
        const int n_qkvg = hr.count * cfg.v_head_dim + cfg.q_lora_rank + 576 + (fuse_idx_wk ? 128 : 0);
        lw.qkvg_proj = up_linear(qkvg, n_qkvg, cfg.hidden);
      } else {
        std::vector<RowBandSpec> specs;
        specs.push_back({&lg_slice, hr.count * cfg.v_head_dim, fmt_lg});
        specs.push_back({&qa_mat, cfg.q_lora_rank, fmt_qa});
        specs.push_back({&kva_mat, 576, fmt_kva});
        if (fuse_idx_wk) specs.push_back({&idx_wk_mat, 128, DenseFmt::q8_g32});
        lw.qkvg_proj = up_linear_row_banded(specs, cfg.hidden);
      }
    }
    lw.q_a_ln = up_bf16(read_bf16_vec(ck, ap + ".q_a_layernorm.weight"));
    {
      auto full_qb = read_bf16_linear(ck, ap + ".q_b_proj");
      const DenseFmt fmt_qb = pick_spiky_fmt(lid, full_qb, tot_heads * cfg.qk_head_dim(), cfg.q_lora_rank, /*clean_tier=*/1);
      lw.q_b_proj = up_linear_fmt(
          slice_rows_bf16(full_qb, cfg.q_lora_rank, hr.begin * cfg.qk_head_dim(), hr.count * cfg.qk_head_dim()),
          hr.count * cfg.qk_head_dim(), cfg.q_lora_rank, fmt_qb);
    }
    lw.kv_a_ln = up_bf16(read_bf16_vec(ck, ap + ".kv_a_layernorm.weight"));
    {
      const auto full_kvb = read_bf16_linear(ck, ap + ".kv_b_proj");
      const int per_h = cfg.qk_nope_head_dim + cfg.v_head_dim;  // 448
      const auto loc_kvb = slice_rows_bf16(full_kvb, cfg.kv_lora_rank, hr.begin * per_h, hr.count * per_h);
      if (kvb_q8 && cfg.kv_lora_rank == 512 && cfg.qk_nope_head_dim == 192 && cfg.v_head_dim == 256) {
        const size_t uk_w_h = 6u * 32u * 512u;
        const size_t uk_s_h = 6u * 32u * 16u;
        const size_t uv_w_h = 16u * 16u * 512u;
        const size_t uv_s_h = 16u * 16u * 16u;
        std::vector<int8_t> all_uk_w(static_cast<size_t>(hr.count) * uk_w_h);
        std::vector<uint16_t> all_uk_s(static_cast<size_t>(hr.count) * uk_s_h);
        std::vector<int8_t> all_uv_w(static_cast<size_t>(hr.count) * uv_w_h);
        std::vector<uint16_t> all_uv_s(static_cast<size_t>(hr.count) * uv_s_h);
        std::vector<uint16_t> uk_t(512u * 192u);
        std::vector<int8_t> tmp_w;
        std::vector<uint16_t> tmp_s;
        for (int hi = 0; hi < hr.count; ++hi) {
          const uint16_t *h_base = loc_kvb.data() + static_cast<size_t>(hi) * static_cast<size_t>(per_h) * 512u;
          for (int d = 0; d < 192; ++d) {
            const uint16_t *row_d = h_base + static_cast<size_t>(d) * 512u;
            for (int j = 0; j < 512; ++j) {
              uk_t[static_cast<size_t>(j) * 192u + static_cast<size_t>(d)] = row_d[j];
            }
          }
          pack_q8_vnni_host(uk_t.data(), 512, 192, tmp_w, tmp_s);
          std::memcpy(all_uk_w.data() + static_cast<size_t>(hi) * uk_w_h, tmp_w.data(), uk_w_h);
          std::memcpy(all_uk_s.data() + static_cast<size_t>(hi) * uk_s_h, tmp_s.data(), uk_s_h * 2);

          const uint16_t *uv_src = h_base + 192u * 512u;
          pack_q8_vnni_host(uv_src, 256, 512, tmp_w, tmp_s);
          std::memcpy(all_uv_w.data() + static_cast<size_t>(hi) * uv_w_h, tmp_w.data(), uv_w_h);
          std::memcpy(all_uv_s.data() + static_cast<size_t>(hi) * uv_s_h, tmp_s.data(), uv_s_h * 2);
        }
        lw.kv_b_uk_i8 = out.alloc_dev<int8_t>(all_uk_w.size());
        lw.kv_b_uk_sc = out.alloc_dev<bf16>(all_uk_s.size());
        lw.kv_b_uv_i8 = out.alloc_dev<int8_t>(all_uv_w.size());
        lw.kv_b_uv_sc = out.alloc_dev<bf16>(all_uv_s.size());
        out.upload_pinned(lw.kv_b_uk_i8, all_uk_w.data(), all_uk_w.size());
        out.upload_pinned(lw.kv_b_uk_sc, all_uk_s.data(), all_uk_s.size() * 2);
        out.upload_pinned(lw.kv_b_uv_i8, all_uv_w.data(), all_uv_w.size());
        out.upload_pinned(lw.kv_b_uv_sc, all_uv_s.data(), all_uv_s.size() * 2);
      } else {
        lw.kv_b_proj = up_bf16(loc_kvb);
      }
    }
    {
      auto full_o = read_bf16_linear(ck, ap + ".o_proj");
      const DenseFmt fmt_o = pick_spiky_fmt(lid, full_o, cfg.hidden, tot_heads * cfg.v_head_dim, /*clean_tier=*/0);
      lw.o_proj = up_linear_fmt(
          slice_cols_bf16(full_o, cfg.hidden, tot_heads * cfg.v_head_dim, hr.begin * cfg.v_head_dim, hr.count * cfg.v_head_dim),
          cfg.hidden, hr.count * cfg.v_head_dim, fmt_o);
    }
    lw.post_proj_norm = up_bf16(read_bf16_vec(ck, ap + ".post_proj_norm.weight"));
    {
      const auto full_sinks = read_f32_tensor(ck, ap + ".learnable_sink_param");
      std::vector<float> loc_sinks(full_sinks.begin() + hr.begin, full_sinks.begin() + hr.begin + hr.count);
      lw.sinks = up_f32(loc_sinks);
    }
    if (!cfg.is_swa_layer(lid) && ck.find(ap + ".compressed_indexer.query_projection.weight") != nullptr) {
      lw.has_indexer = true;
      const std::string ip = ap + ".compressed_indexer";
      lw.idx_wq_b = up_linear(read_bf16_linear(ck, ip + ".query_projection"), 2048, cfg.q_lora_rank);
      if (!lw.qkvg_has_idx_wk) lw.idx_wk = up_linear(read_bf16_linear(ck, ip + ".token_key_projection"), 128, cfg.hidden);
      lw.idx_head_w_proj = up_linear(read_bf16_linear(ck, ip + ".head_weight_projection"), 16, cfg.hidden);
      lw.idx_k_norm = up_bf16(read_bf16_vec(ck, ip + ".token_key_norm.weight"));
      lw.idx_comp_val_w = up_f32(read_f32_tensor(ck, ip + ".key_value_projection.weight"));
      lw.idx_comp_gate_w = up_f32(read_f32_tensor(ck, ip + ".key_gate_projection.weight"));
      lw.idx_comp_pos_bias = up_f32(read_f32_tensor(ck, ip + ".intra_group_ape"));
      lw.idx_comp_norm_w = up_f32(read_f32_tensor(ck, ip + ".key_norm.weight"));
    }

    // Engram projections (rank 0 executes before attn iHC; broadcast streams cleanly on TP>1 or run on all ranks)
    if (cfg.engram_slot(lid) >= 0) {
      lw.has_engram = true;
      const std::string ep = p + ".engram_layer";
      std::vector<uint16_t> hnorms(16 * 96);
      for (int hi = 0; hi < 16; ++hi) {
        const auto v = read_bf16_vec(ck, ep + ".lookup_per_head_norms." + std::to_string(hi) + ".weight");
        std::memcpy(hnorms.data() + hi * 96, v.data(), 96 * 2);
      }
      lw.eng_head_norms = up_bf16(hnorms);
      std::vector<uint16_t> nk(4 * cfg.hidden), nq(4 * cfg.hidden), hcs(4 * cfg.hidden);
      std::vector<uint16_t> eng_w_cat;
      std::vector<uint16_t> eng_b_cat;
      eng_w_cat.reserve(5u * static_cast<size_t>(cfg.hidden) * 1536u);
      eng_b_cat.reserve(5u * static_cast<size_t>(cfg.hidden));
      for (int hc = 0; hc < 4; ++hc) {
        const auto kw = read_bf16_linear(ck, ep + ".key_projs." + std::to_string(hc));
        const auto kb = read_bf16_vec(ck, ep + ".key_projs." + std::to_string(hc) + ".bias");
        eng_w_cat.insert(eng_w_cat.end(), kw.begin(), kw.end());
        eng_b_cat.insert(eng_b_cat.end(), kb.begin(), kb.end());
        const auto vnk = read_bf16_vec(ck, ep + ".norm_key." + std::to_string(hc) + ".weight");
        const auto vnq = read_bf16_vec(ck, ep + ".norm_query." + std::to_string(hc) + ".weight");
        const auto vhs = read_bf16_vec(ck, ep + ".unified_per_hc_scales." + std::to_string(hc));
        std::memcpy(nk.data() + hc * cfg.hidden, vnk.data(), static_cast<size_t>(cfg.hidden) * 2);
        std::memcpy(nq.data() + hc * cfg.hidden, vnq.data(), static_cast<size_t>(cfg.hidden) * 2);
        std::memcpy(hcs.data() + hc * cfg.hidden, vhs.data(), static_cast<size_t>(cfg.hidden) * 2);
      }
      {
        const auto vw = read_bf16_linear(ck, ep + ".value_proj");
        const auto vb = read_bf16_vec(ck, ep + ".value_proj.bias");
        eng_w_cat.insert(eng_w_cat.end(), vw.begin(), vw.end());
        eng_b_cat.insert(eng_b_cat.end(), vb.begin(), vb.end());
      }
      const DenseFmt fmt_eng = pick_spiky_fmt(lid, eng_w_cat, 5 * cfg.hidden, 1536, /*clean_tier=*/2);
      lw.eng_kv_proj = up_linear_fmt(eng_w_cat, 5 * cfg.hidden, 1536, fmt_eng);
      lw.eng_kv_bias = up_bf16(eng_b_cat);
      lw.eng_norm_key = up_bf16(nk);
      lw.eng_norm_query = up_bf16(nq);
      lw.eng_hc_scales = up_bf16(hcs);
      lw.eng_pre_gamma = up_bf16(read_bf16_vec(ck, ep + ".unified_pre_gamma"));
    }

    // MLP / LatentMoE
    const std::string mp = p + ".mlp";
    if (!cfg.is_moe_layer(lid)) {
      const int di = cfg.dense_intermediate / tp;
      const int d0 = rank * di;
      lw.dense_inter_local = di;
      lw.dense_gate = up_linear(slice_rows_bf16(read_bf16_linear(ck, mp + ".gate_proj"), cfg.hidden, d0, di), di, cfg.hidden);
      lw.dense_up = up_linear(slice_rows_bf16(read_bf16_linear(ck, mp + ".up_proj"), cfg.hidden, d0, di), di, cfg.hidden);
      lw.dense_down = up_linear(slice_cols_bf16(read_bf16_linear(ck, mp + ".down_proj"), cfg.hidden, cfg.dense_intermediate, d0, di),
                                cfg.hidden, di);
      lw.post_fc2_norm = up_bf16(read_bf16_vec(ck, mp + ".post_fc2_norm.weight"));
    } else {
      lw.router_bias = up_f32(read_f32_tensor(ck, mp + ".gate.e_score_correction_bias"));
      // Fused [router_w (512) ; routed_down_proj (1536) ; TP-sharded shared_gate (si) ; TP-sharded shared_up (si)]
      // -> 1 single Q8_G32 VNNI launch (-41 launches/step, 0 extra VRAM via zero-copy views)!
      // Fused [routed_up_proj (1536) | TP-sharded shared_down (si)] -> 1 launch instead of 2 + AddTo! (0 extra VRAM!)
      {
        const int si = cfg.moe_intermediate / tp;
        const int s0 = rank * si;
        lw.shared_inter_local = si;
        const auto router_mat = read_bf16_vec(ck, mp + ".gate.weight");
        auto rd_mat = read_bf16_linear(ck, mp + ".routed_expert_down_proj");
        auto full_sg = read_bf16_linear(ck, mp + ".shared_experts.gate_proj");
        auto full_su = read_bf16_linear(ck, mp + ".shared_experts.up_proj");
        const DenseFmt fmt_rd = pick_spiky_fmt(lid, rd_mat, cfg.moe_hidden, cfg.hidden, /*clean_tier=*/2);
        const DenseFmt fmt_sg = pick_spiky_fmt(lid, full_sg, cfg.moe_intermediate, cfg.hidden, /*clean_tier=*/0);
        const DenseFmt fmt_su = pick_spiky_fmt(lid, full_su, cfg.moe_intermediate, cfg.hidden, /*clean_tier=*/0);
        const auto sg_slice = slice_rows_bf16(full_sg, cfg.hidden, s0, si);
        const auto su_slice = slice_rows_bf16(full_su, cfg.hidden, s0, si);
        if ((cfg.n_routed_experts % 16) == 0 && (cfg.hidden % 32) == 0) {
          if (dq_mode == Hy41DenseQuantMode::q8 || !use_dense_i8) {
            std::vector<uint16_t> rmi;
            rmi.reserve(router_mat.size() + rd_mat.size() + sg_slice.size() + su_slice.size());
            rmi.insert(rmi.end(), router_mat.begin(), router_mat.end());
            rmi.insert(rmi.end(), rd_mat.begin(), rd_mat.end());
            rmi.insert(rmi.end(), sg_slice.begin(), sg_slice.end());
            rmi.insert(rmi.end(), su_slice.begin(), su_slice.end());
            lw.route_moe_in_proj = up_linear(rmi, cfg.n_routed_experts + cfg.moe_hidden + 2 * si, cfg.hidden);
            lw.router_w = lw.route_moe_in_proj;
            lw.moe_in_proj = lw.route_moe_in_proj;
            if (lw.route_moe_in_proj.vnni && lw.route_moe_in_proj.i8_w) {
              const size_t r_tiles = static_cast<size_t>(cfg.n_routed_experts / 16);
              const size_t ng = static_cast<size_t>(cfg.hidden / 32);
              lw.moe_in_proj.i8_w = lw.route_moe_in_proj.i8_w + r_tiles * ng * 512u;
              lw.moe_in_proj.i8_sc = lw.route_moe_in_proj.i8_sc + r_tiles * ng * 16u;
            } else if (lw.route_moe_in_proj.bf16_w) {
              lw.moe_in_proj.bf16_w =
                  lw.route_moe_in_proj.bf16_w + static_cast<size_t>(cfg.n_routed_experts) * static_cast<size_t>(cfg.hidden);
            }
          } else {
            // Zero-divergence tile-homogeneous row-banded [router(Q8) | routed_down(I4) | shared_gate | shared_up]
            std::vector<RowBandSpec> specs = {
                {&router_mat, cfg.n_routed_experts, DenseFmt::q8_g32},
                {&rd_mat, cfg.moe_hidden, fmt_rd},
                {&sg_slice, si, fmt_sg},
                {&su_slice, si, fmt_su},
            };
            lw.route_moe_in_proj = up_linear_row_banded(specs, cfg.hidden);
            // Zero-copy router_w view (band 0: Q8_G32)
            lw.router_w = LinearW{};
            lw.router_w.fmt = DenseFmt::q8_g32;
            lw.router_w.vnni = true;
            lw.router_w.stream_l2 = lw.route_moe_in_proj.stream_l2;
            lw.router_w.i8_w = const_cast<int8_t *>(static_cast<const int8_t *>(lw.route_moe_in_proj.bands[0].w_lo));
            lw.router_w.i8_sc = const_cast<bf16 *>(lw.route_moe_in_proj.bands[0].w_sc);
            // Zero-copy moe_in_proj view (bands 1..3 shifted by -r_tiles!)
            const int r_tiles = cfg.n_routed_experts / 16;
            lw.moe_in_proj = LinearW{};
            lw.moe_in_proj.fmt = DenseFmt::row_banded;
            lw.moe_in_proj.stream_l2 = lw.route_moe_in_proj.stream_l2;
            lw.moe_in_proj.n_bands = 3;
            for (int bi = 0; bi < 3; ++bi) {
              lw.moe_in_proj.bands[bi] = lw.route_moe_in_proj.bands[bi + 1];
              lw.moe_in_proj.bands[bi].start -= r_tiles;
              lw.moe_in_proj.bands[bi].end -= r_tiles;
            }
          }
        } else {
          lw.router_w = up_linear(router_mat, cfg.n_routed_experts, cfg.hidden);
          std::vector<uint16_t> moe_in;
          moe_in.reserve(rd_mat.size() + sg_slice.size() + su_slice.size());
          moe_in.insert(moe_in.end(), rd_mat.begin(), rd_mat.end());
          moe_in.insert(moe_in.end(), sg_slice.begin(), sg_slice.end());
          moe_in.insert(moe_in.end(), su_slice.begin(), su_slice.end());
          lw.moe_in_proj = up_linear(moe_in, cfg.moe_hidden + 2 * si, cfg.hidden);
        }

        auto ru_mat = read_bf16_linear(ck, mp + ".routed_expert_up_proj");
        auto full_sd = read_bf16_linear(ck, mp + ".shared_experts.down_proj");
        const DenseFmt fmt_ru = pick_spiky_fmt(lid, ru_mat, cfg.hidden, cfg.moe_hidden, /*clean_tier=*/2);
        const DenseFmt fmt_sd = pick_spiky_fmt(lid, full_sd, cfg.hidden, cfg.moe_intermediate, /*clean_tier=*/0);
        const auto sd_slice = slice_cols_bf16(full_sd, cfg.hidden, cfg.moe_intermediate, s0, si);
        const int k_tot = cfg.moe_hidden + si;
        if (dq_mode == Hy41DenseQuantMode::q8 || !use_dense_i8 || (cfg.moe_hidden % 32) != 0 || (si % 32) != 0) {
          std::vector<uint16_t> moe_out(static_cast<size_t>(cfg.hidden) * static_cast<size_t>(k_tot));
          for (int row = 0; row < cfg.hidden; ++row) {
            uint16_t *dst = moe_out.data() + static_cast<size_t>(row) * static_cast<size_t>(k_tot);
            std::memcpy(dst, ru_mat.data() + static_cast<size_t>(row) * static_cast<size_t>(cfg.moe_hidden),
                        static_cast<size_t>(cfg.moe_hidden) * 2u);
            std::memcpy(dst + cfg.moe_hidden, sd_slice.data() + static_cast<size_t>(row) * static_cast<size_t>(si),
                        static_cast<size_t>(si) * 2u);
          }
          lw.moe_out_proj = up_linear(moe_out, cfg.hidden, k_tot);
        } else {
          lw.moe_out_proj = up_linear_k_banded(ru_mat, cfg.moe_hidden, fmt_ru, sd_slice, si, fmt_sd, cfg.hidden);
        }
      }
      lw.combine_out_norm = up_bf16(read_bf16_vec(ck, mp + ".combine_output_norm.weight"));

      lw.e_begin = er.begin;
      lw.e_local = e_local;
      lw.hot_experts = hot_e;

      // Determine hot/cold expert placement (via Hy41HotRanker if available and cold_e > 0!)
      const int moe_lid = lid - 1;
      Hy41HotPlacement place;
      const bool use_ranker = (hot_ranker != nullptr) && (cold_e > 0) && (moe_lid >= 0) && (moe_lid < hot_ranker->n_layers());
      if (use_ranker) {
        place = hot_ranker->build_placement(moe_lid, er.begin, e_local, hot_e);
        if (static_cast<int>(place.local_global_to_slot.size()) != e_local ||
            static_cast<int>(place.slot_to_global.size()) != e_local) {
          throw std::runtime_error("hy41: hot_ranker placement size mismatch");
        }
        lw.local_to_slot = place.local_global_to_slot;
        out.used_hot_ranker = true;
        hit_rate_sum += hot_ranker->hot_hit_rate(moe_lid, place);
        hit_rate_cnt += 1;
      } else {
        lw.local_to_slot.resize(static_cast<size_t>(e_local));
        place.slot_to_global.resize(static_cast<size_t>(e_local));
        for (int i = 0; i < e_local; ++i) {
          lw.local_to_slot[static_cast<size_t>(i)] = i;
          place.slot_to_global[static_cast<size_t>(i)] = er.begin + i;
        }
      }

      lw.gu_fmt = pack_fmts.layers[static_cast<size_t>(lid - cfg.first_k_dense_replace)].gu_fmt;
      lw.dn_fmt = pack_fmts.layers[static_cast<size_t>(lid - cfg.first_k_dense_replace)].dn_fmt;
      const bool layer_has_iq = hy41_fmt_is_iq(lw.gu_fmt) || hy41_fmt_is_iq(lw.dn_fmt);

      if (layer_has_iq) {
        if (hy41_fmt_is_iq(lw.gu_fmt)) {
          lw.gu_iq_expert_bytes = hy41_matrix_expert_bytes(2 * cfg.moe_intermediate, cfg.moe_hidden, lw.gu_fmt);
        }
        if (hy41_fmt_is_iq(lw.dn_fmt)) {
          lw.dn_iq_expert_bytes = hy41_matrix_expert_bytes(cfg.moe_hidden, cfg.moe_intermediate, lw.dn_fmt);
        }
        if (keep_all_host_experts && cold_e > 0) {
          std::vector<int32_t> all_ids(static_cast<size_t>(e_local));
          for (int i = 0; i < e_local; ++i) all_ids[static_cast<size_t>(i)] = er.begin + i;
          const auto all_exp = load_hy41_layer_experts_host(
              ck, lid, all_ids, cfg.moe_hidden, cfg.moe_intermediate, /*keep_raw_iq=*/true);
          lw.host_all_experts = true;
          const size_t gu_pk_e = static_cast<size_t>(2 * cfg.moe_intermediate) * static_cast<size_t>(cfg.moe_hidden / 8);
          const size_t gu_sc_e = static_cast<size_t>(2 * cfg.moe_intermediate) * static_cast<size_t>(cfg.moe_hidden / 128);
          const size_t dn_pk_e = static_cast<size_t>(cfg.moe_hidden) * static_cast<size_t>(cfg.moe_intermediate / 8);
          const size_t dn_sc_e = static_cast<size_t>(cfg.moe_hidden) * static_cast<size_t>(cfg.moe_intermediate / 128);
          if (hy41_fmt_is_iq(lw.gu_fmt)) {
            lw.gu_iq_raw_host = out.alloc_host<uint8_t>(all_exp.gu_iq_raw.size());
            std::memcpy(lw.gu_iq_raw_host, all_exp.gu_iq_raw.data(), all_exp.gu_iq_raw.size());
          } else {
            lw.gu_packed_host = out.alloc_host<uint32_t>(all_exp.gu_int4_packed.size());
            lw.gu_scale_host = out.alloc_host<bf16>(all_exp.gu_int4_scale.size());
            std::memcpy(lw.gu_packed_host, all_exp.gu_int4_packed.data(), all_exp.gu_int4_packed.size() * 4);
            std::memcpy(lw.gu_scale_host, all_exp.gu_int4_scale.data(), all_exp.gu_int4_scale.size() * 2);
          }
          if (hy41_fmt_is_iq(lw.dn_fmt)) {
            lw.dn_iq_raw_host = out.alloc_host<uint8_t>(all_exp.dn_iq_raw.size());
            std::memcpy(lw.dn_iq_raw_host, all_exp.dn_iq_raw.data(), all_exp.dn_iq_raw.size());
          } else {
            lw.dn_packed_host = out.alloc_host<uint32_t>(all_exp.dn_int4_packed.size());
            lw.dn_scale_host = out.alloc_host<bf16>(all_exp.dn_int4_scale.size());
            std::memcpy(lw.dn_packed_host, all_exp.dn_int4_packed.data(), all_exp.dn_int4_packed.size() * 4);
            std::memcpy(lw.dn_scale_host, all_exp.dn_int4_scale.data(), all_exp.dn_int4_scale.size() * 2);
          }
          if (hot_e > 0) {
            if (hy41_fmt_is_iq(lw.gu_fmt)) {
              const size_t exp_b = lw.gu_iq_expert_bytes;
              std::vector<uint8_t> h_raw(static_cast<size_t>(hot_e) * exp_b);
              for (int s = 0; s < hot_e; ++s) {
                const int loc = place.slot_to_global[static_cast<size_t>(s)] - er.begin;
                std::memcpy(h_raw.data() + static_cast<size_t>(s) * exp_b, lw.gu_iq_raw_host + static_cast<size_t>(loc) * exp_b, exp_b);
              }
              std::vector<uint16_t> h_soa(h_raw.size() / 2u);
              repack_hy41_iq_soa16(h_raw.data(), reinterpret_cast<uint8_t *>(h_soa.data()),
                                   hot_e, 2 * cfg.moe_intermediate, cfg.moe_hidden, hy41_to_iq_fmt(lw.gu_fmt));
              lw.gu_iq_expert_u16 = h_soa.size() / static_cast<size_t>(hot_e);
              lw.gu_iq_soa16_dev = out.alloc_dev<uint16_t>(h_soa.size());
              out.upload_pinned(lw.gu_iq_soa16_dev, h_soa.data(), h_soa.size() * 2);
            } else {
              std::vector<uint32_t> h_pk(static_cast<size_t>(hot_e) * gu_pk_e);
              std::vector<uint16_t> h_sc(static_cast<size_t>(hot_e) * gu_sc_e);
              for (int s = 0; s < hot_e; ++s) {
                const int loc = place.slot_to_global[static_cast<size_t>(s)] - er.begin;
                std::memcpy(h_pk.data() + static_cast<size_t>(s) * gu_pk_e, lw.gu_packed_host + static_cast<size_t>(loc) * gu_pk_e, gu_pk_e * 4);
                std::memcpy(h_sc.data() + static_cast<size_t>(s) * gu_sc_e, lw.gu_scale_host + static_cast<size_t>(loc) * gu_sc_e, gu_sc_e * 2);
              }
              lw.gu_packed_dev = out.alloc_dev<uint32_t>(h_pk.size());
              lw.gu_scale_dev = out.alloc_dev<bf16>(h_sc.size());
              if (int4_xmx) {
                std::vector<uint32_t> pk_s(h_pk.size());
                std::vector<uint16_t> sc_s(h_sc.size());
                repack_hy41_int4_soa16(h_pk.data(), h_sc.data(), hot_e, 2 * cfg.moe_intermediate, cfg.moe_hidden, pk_s.data(), sc_s.data());
                out.upload_pinned(lw.gu_packed_dev, pk_s.data(), pk_s.size() * 4);
                out.upload_pinned(lw.gu_scale_dev, sc_s.data(), sc_s.size() * 2);
                lw.int4_is_soa16 = true;
              } else {
                out.upload_pinned(lw.gu_packed_dev, h_pk.data(), h_pk.size() * 4);
                out.upload_pinned(lw.gu_scale_dev, h_sc.data(), h_sc.size() * 2);
              }
            }
            if (hy41_fmt_is_iq(lw.dn_fmt)) {
              const size_t exp_b = lw.dn_iq_expert_bytes;
              std::vector<uint8_t> h_raw(static_cast<size_t>(hot_e) * exp_b);
              for (int s = 0; s < hot_e; ++s) {
                const int loc = place.slot_to_global[static_cast<size_t>(s)] - er.begin;
                std::memcpy(h_raw.data() + static_cast<size_t>(s) * exp_b, lw.dn_iq_raw_host + static_cast<size_t>(loc) * exp_b, exp_b);
              }
              std::vector<uint16_t> h_soa(h_raw.size() / 2u);
              repack_hy41_iq_soa16(h_raw.data(), reinterpret_cast<uint8_t *>(h_soa.data()),
                                   hot_e, cfg.moe_hidden, cfg.moe_intermediate, hy41_to_iq_fmt(lw.dn_fmt));
              lw.dn_iq_expert_u16 = h_soa.size() / static_cast<size_t>(hot_e);
              lw.dn_iq_soa16_dev = out.alloc_dev<uint16_t>(h_soa.size());
              out.upload_pinned(lw.dn_iq_soa16_dev, h_soa.data(), h_soa.size() * 2);
            } else {
              std::vector<uint32_t> h_pk(static_cast<size_t>(hot_e) * dn_pk_e);
              std::vector<uint16_t> h_sc(static_cast<size_t>(hot_e) * dn_sc_e);
              for (int s = 0; s < hot_e; ++s) {
                const int loc = place.slot_to_global[static_cast<size_t>(s)] - er.begin;
                std::memcpy(h_pk.data() + static_cast<size_t>(s) * dn_pk_e, lw.dn_packed_host + static_cast<size_t>(loc) * dn_pk_e, dn_pk_e * 4);
                std::memcpy(h_sc.data() + static_cast<size_t>(s) * dn_sc_e, lw.dn_scale_host + static_cast<size_t>(loc) * dn_sc_e, dn_sc_e * 2);
              }
              lw.dn_packed_dev = out.alloc_dev<uint32_t>(h_pk.size());
              lw.dn_scale_dev = out.alloc_dev<bf16>(h_sc.size());
              if (int4_xmx) {
                std::vector<uint32_t> pk_s(h_pk.size());
                std::vector<uint16_t> sc_s(h_sc.size());
                repack_hy41_int4_soa16(h_pk.data(), h_sc.data(), hot_e, cfg.moe_hidden, cfg.moe_intermediate, pk_s.data(), sc_s.data());
                out.upload_pinned(lw.dn_packed_dev, pk_s.data(), pk_s.size() * 4);
                out.upload_pinned(lw.dn_scale_dev, sc_s.data(), sc_s.size() * 2);
                lw.int4_is_soa16 = true;
              } else {
                out.upload_pinned(lw.dn_packed_dev, h_pk.data(), h_pk.size() * 4);
                out.upload_pinned(lw.dn_scale_dev, h_sc.data(), h_sc.size() * 2);
              }
            }
          }
          continue;
        }
        if (hot_e > 0) {
          std::vector<int32_t> hot_ids(place.slot_to_global.begin(), place.slot_to_global.begin() + hot_e);
          const auto host_exp = load_hy41_layer_experts_host(
              ck, lid, hot_ids, cfg.moe_hidden, cfg.moe_intermediate);
          if (hy41_fmt_is_iq(lw.gu_fmt)) {
            lw.gu_iq_expert_u16 = host_exp.gu_iq_soa16.size() / static_cast<size_t>(hot_e);
            lw.gu_iq_soa16_dev = out.alloc_dev<uint16_t>(host_exp.gu_iq_soa16.size());
            out.upload_pinned(lw.gu_iq_soa16_dev, host_exp.gu_iq_soa16.data(), host_exp.gu_iq_soa16.size() * 2);
          } else {
            lw.gu_packed_dev = out.alloc_dev<uint32_t>(host_exp.gu_int4_packed.size());
            lw.gu_scale_dev = out.alloc_dev<bf16>(host_exp.gu_int4_scale.size());
            if (int4_xmx) {
              std::vector<uint32_t> pk_s(host_exp.gu_int4_packed.size());
              std::vector<uint16_t> sc_s(host_exp.gu_int4_scale.size());
              repack_hy41_int4_soa16(host_exp.gu_int4_packed.data(), host_exp.gu_int4_scale.data(),
                                     hot_e, 2 * cfg.moe_intermediate, cfg.moe_hidden, pk_s.data(), sc_s.data());
              out.upload_pinned(lw.gu_packed_dev, pk_s.data(), pk_s.size() * 4);
              out.upload_pinned(lw.gu_scale_dev, sc_s.data(), sc_s.size() * 2);
              lw.int4_is_soa16 = true;
            } else {
              out.upload_pinned(lw.gu_packed_dev, host_exp.gu_int4_packed.data(), host_exp.gu_int4_packed.size() * 4);
              out.upload_pinned(lw.gu_scale_dev, host_exp.gu_int4_scale.data(), host_exp.gu_int4_scale.size() * 2);
            }
          }
          if (hy41_fmt_is_iq(lw.dn_fmt)) {
            lw.dn_iq_expert_u16 = host_exp.dn_iq_soa16.size() / static_cast<size_t>(hot_e);
            lw.dn_iq_soa16_dev = out.alloc_dev<uint16_t>(host_exp.dn_iq_soa16.size());
            out.upload_pinned(lw.dn_iq_soa16_dev, host_exp.dn_iq_soa16.data(), host_exp.dn_iq_soa16.size() * 2);
          } else {
            lw.dn_packed_dev = out.alloc_dev<uint32_t>(host_exp.dn_int4_packed.size());
            lw.dn_scale_dev = out.alloc_dev<bf16>(host_exp.dn_int4_scale.size());
            if (int4_xmx) {
              std::vector<uint32_t> pk_s(host_exp.dn_int4_packed.size());
              std::vector<uint16_t> sc_s(host_exp.dn_int4_scale.size());
              repack_hy41_int4_soa16(host_exp.dn_int4_packed.data(), host_exp.dn_int4_scale.data(),
                                     hot_e, cfg.moe_hidden, cfg.moe_intermediate, pk_s.data(), sc_s.data());
              out.upload_pinned(lw.dn_packed_dev, pk_s.data(), pk_s.size() * 4);
              out.upload_pinned(lw.dn_scale_dev, sc_s.data(), sc_s.size() * 2);
              lw.int4_is_soa16 = true;
            } else {
              out.upload_pinned(lw.dn_packed_dev, host_exp.dn_int4_packed.data(), host_exp.dn_int4_packed.size() * 4);
              out.upload_pinned(lw.dn_scale_dev, host_exp.dn_int4_scale.data(), host_exp.dn_int4_scale.size() * 2);
            }
          }
        }
        if (cold_e > 0) {
          std::vector<int32_t> cold_ids(place.slot_to_global.begin() + hot_e, place.slot_to_global.end());
          const auto cold_exp = load_hy41_layer_experts_host(
              ck, lid, cold_ids, cfg.moe_hidden, cfg.moe_intermediate, /*keep_raw_iq=*/true);
          if (hy41_fmt_is_iq(lw.gu_fmt)) {
            lw.gu_iq_raw_host = out.alloc_host<uint8_t>(cold_exp.gu_iq_raw.size());
            std::memcpy(lw.gu_iq_raw_host, cold_exp.gu_iq_raw.data(), cold_exp.gu_iq_raw.size());
          } else {
            lw.gu_packed_host = out.alloc_host<uint32_t>(cold_exp.gu_int4_packed.size());
            lw.gu_scale_host = out.alloc_host<bf16>(cold_exp.gu_int4_scale.size());
            std::memcpy(lw.gu_packed_host, cold_exp.gu_int4_packed.data(), cold_exp.gu_int4_packed.size() * 4);
            std::memcpy(lw.gu_scale_host, cold_exp.gu_int4_scale.data(), cold_exp.gu_int4_scale.size() * 2);
          }
          if (hy41_fmt_is_iq(lw.dn_fmt)) {
            lw.dn_iq_raw_host = out.alloc_host<uint8_t>(cold_exp.dn_iq_raw.size());
            std::memcpy(lw.dn_iq_raw_host, cold_exp.dn_iq_raw.data(), cold_exp.dn_iq_raw.size());
          } else {
            lw.dn_packed_host = out.alloc_host<uint32_t>(cold_exp.dn_int4_packed.size());
            lw.dn_scale_host = out.alloc_host<bf16>(cold_exp.dn_int4_scale.size());
            std::memcpy(lw.dn_packed_host, cold_exp.dn_int4_packed.data(), cold_exp.dn_int4_packed.size() * 4);
            std::memcpy(lw.dn_scale_host, cold_exp.dn_int4_scale.data(), cold_exp.dn_int4_scale.size() * 2);
          }
        }
        continue;
      }

      // Load this rank's contiguous expert slice [er.begin .. er.begin + e_local) sequentially,
      // then scatter into hot VRAM slots [0..hot_e) and cold host slots [hot_e..e_local)!
      const auto &ti_gup = ck.at(mp + ".experts.gate_up_proj_packed");
      const auto &ti_gus = ck.at(mp + ".experts.gate_up_proj_scale");
      const auto &ti_dnp = ck.at(mp + ".experts.down_proj_packed");
      const auto &ti_dns = ck.at(mp + ".experts.down_proj_scale");

      const uint64_t gu_pk_per_e = ti_gup.bytes / static_cast<uint64_t>(cfg.n_routed_experts);
      const uint64_t gu_sc_per_e = ti_gus.bytes / static_cast<uint64_t>(cfg.n_routed_experts);
      const uint64_t dn_pk_per_e = ti_dnp.bytes / static_cast<uint64_t>(cfg.n_routed_experts);
      const uint64_t dn_sc_per_e = ti_dns.bytes / static_cast<uint64_t>(cfg.n_routed_experts);

      if (!use_ranker && !(keep_all_host_experts && cold_e > 0)) {
        if (hot_e > 0) {
          const auto gup = read_raw_slice(ck, ti_gup, static_cast<uint64_t>(er.begin) * gu_pk_per_e, static_cast<uint64_t>(hot_e) * gu_pk_per_e);
          const auto gus = read_raw_slice(ck, ti_gus, static_cast<uint64_t>(er.begin) * gu_sc_per_e, static_cast<uint64_t>(hot_e) * gu_sc_per_e);
          const auto dnp = read_raw_slice(ck, ti_dnp, static_cast<uint64_t>(er.begin) * dn_pk_per_e, static_cast<uint64_t>(hot_e) * dn_pk_per_e);
          const auto dns = read_raw_slice(ck, ti_dns, static_cast<uint64_t>(er.begin) * dn_sc_per_e, static_cast<uint64_t>(hot_e) * dn_sc_per_e);
          lw.gu_packed_dev = out.alloc_dev<uint32_t>(gup.size() / 4);
          lw.gu_scale_dev = out.alloc_dev<bf16>(gus.size() / 2);
          lw.dn_packed_dev = out.alloc_dev<uint32_t>(dnp.size() / 4);
          lw.dn_scale_dev = out.alloc_dev<bf16>(dns.size() / 2);
          if (int4_xmx) {
            std::vector<uint32_t> gu_pk_s(gup.size() / 4), dn_pk_s(dnp.size() / 4);
            std::vector<uint16_t> gu_sc_s(gus.size() / 2), dn_sc_s(dns.size() / 2);
            repack_hy41_int4_soa16(reinterpret_cast<const uint32_t *>(gup.data()),
                                   reinterpret_cast<const uint16_t *>(gus.data()),
                                   hot_e, 2 * cfg.moe_intermediate, cfg.moe_hidden, gu_pk_s.data(), gu_sc_s.data());
            repack_hy41_int4_soa16(reinterpret_cast<const uint32_t *>(dnp.data()),
                                   reinterpret_cast<const uint16_t *>(dns.data()),
                                   hot_e, cfg.moe_hidden, cfg.moe_intermediate, dn_pk_s.data(), dn_sc_s.data());
            out.upload_pinned(lw.gu_packed_dev, gu_pk_s.data(), gup.size());
            out.upload_pinned(lw.gu_scale_dev, gu_sc_s.data(), gus.size());
            out.upload_pinned(lw.dn_packed_dev, dn_pk_s.data(), dnp.size());
            out.upload_pinned(lw.dn_scale_dev, dn_sc_s.data(), dns.size());
            lw.int4_is_soa16 = true;
          } else {
            out.upload_pinned(lw.gu_packed_dev, gup.data(), gup.size());
            out.upload_pinned(lw.gu_scale_dev, gus.data(), gus.size());
            out.upload_pinned(lw.dn_packed_dev, dnp.data(), dnp.size());
            out.upload_pinned(lw.dn_scale_dev, dns.data(), dns.size());
          }
        }
        if (cold_e > 0) {
          const uint64_t c0 = static_cast<uint64_t>(er.begin + hot_e);
          const auto gup = read_raw_slice(ck, ti_gup, c0 * gu_pk_per_e, static_cast<uint64_t>(cold_e) * gu_pk_per_e);
          const auto gus = read_raw_slice(ck, ti_gus, c0 * gu_sc_per_e, static_cast<uint64_t>(cold_e) * gu_sc_per_e);
          const auto dnp = read_raw_slice(ck, ti_dnp, c0 * dn_pk_per_e, static_cast<uint64_t>(cold_e) * dn_pk_per_e);
          const auto dns = read_raw_slice(ck, ti_dns, c0 * dn_sc_per_e, static_cast<uint64_t>(cold_e) * dn_sc_per_e);
          lw.gu_packed_host = out.alloc_host<uint32_t>(gup.size() / 4);
          lw.gu_scale_host = out.alloc_host<bf16>(gus.size() / 2);
          lw.dn_packed_host = out.alloc_host<uint32_t>(dnp.size() / 4);
          lw.dn_scale_host = out.alloc_host<bf16>(dns.size() / 2);
          std::memcpy(lw.gu_packed_host, gup.data(), gup.size());
          std::memcpy(lw.gu_scale_host, gus.data(), gus.size());
          std::memcpy(lw.dn_packed_host, dnp.data(), dnp.size());
          std::memcpy(lw.dn_scale_host, dns.data(), dns.size());
        }
      } else {
        const auto all_gup = read_raw_slice(ck, ti_gup, static_cast<uint64_t>(er.begin) * gu_pk_per_e, static_cast<uint64_t>(e_local) * gu_pk_per_e);
        const auto all_gus = read_raw_slice(ck, ti_gus, static_cast<uint64_t>(er.begin) * gu_sc_per_e, static_cast<uint64_t>(e_local) * gu_sc_per_e);
        const auto all_dnp = read_raw_slice(ck, ti_dnp, static_cast<uint64_t>(er.begin) * dn_pk_per_e, static_cast<uint64_t>(e_local) * dn_pk_per_e);
        const auto all_dns = read_raw_slice(ck, ti_dns, static_cast<uint64_t>(er.begin) * dn_sc_per_e, static_cast<uint64_t>(e_local) * dn_sc_per_e);
        if (hot_e > 0) {
          std::vector<uint8_t> h_gup(static_cast<size_t>(hot_e) * gu_pk_per_e);
          std::vector<uint8_t> h_gus(static_cast<size_t>(hot_e) * gu_sc_per_e);
          std::vector<uint8_t> h_dnp(static_cast<size_t>(hot_e) * dn_pk_per_e);
          std::vector<uint8_t> h_dns(static_cast<size_t>(hot_e) * dn_sc_per_e);
          for (int s = 0; s < hot_e; ++s) {
            const int loc = place.slot_to_global[static_cast<size_t>(s)] - er.begin;
            if (loc < 0 || loc >= e_local) {
              throw std::runtime_error("hy41: hot_ranker hot placement OOB");
            }
            std::memcpy(h_gup.data() + static_cast<size_t>(s) * gu_pk_per_e, all_gup.data() + static_cast<size_t>(loc) * gu_pk_per_e, gu_pk_per_e);
            std::memcpy(h_gus.data() + static_cast<size_t>(s) * gu_sc_per_e, all_gus.data() + static_cast<size_t>(loc) * gu_sc_per_e, gu_sc_per_e);
            std::memcpy(h_dnp.data() + static_cast<size_t>(s) * dn_pk_per_e, all_dnp.data() + static_cast<size_t>(loc) * dn_pk_per_e, dn_pk_per_e);
            std::memcpy(h_dns.data() + static_cast<size_t>(s) * dn_sc_per_e, all_dns.data() + static_cast<size_t>(loc) * dn_sc_per_e, dn_sc_per_e);
          }
          lw.gu_packed_dev = out.alloc_dev<uint32_t>(h_gup.size() / 4);
          lw.gu_scale_dev = out.alloc_dev<bf16>(h_gus.size() / 2);
          lw.dn_packed_dev = out.alloc_dev<uint32_t>(h_dnp.size() / 4);
          lw.dn_scale_dev = out.alloc_dev<bf16>(h_dns.size() / 2);
          if (int4_xmx) {
            std::vector<uint32_t> gu_pk_s(h_gup.size() / 4), dn_pk_s(h_dnp.size() / 4);
            std::vector<uint16_t> gu_sc_s(h_gus.size() / 2), dn_sc_s(h_dns.size() / 2);
            repack_hy41_int4_soa16(reinterpret_cast<const uint32_t *>(h_gup.data()),
                                   reinterpret_cast<const uint16_t *>(h_gus.data()),
                                   hot_e, 2 * cfg.moe_intermediate, cfg.moe_hidden, gu_pk_s.data(), gu_sc_s.data());
            repack_hy41_int4_soa16(reinterpret_cast<const uint32_t *>(h_dnp.data()),
                                   reinterpret_cast<const uint16_t *>(h_dns.data()),
                                   hot_e, cfg.moe_hidden, cfg.moe_intermediate, dn_pk_s.data(), dn_sc_s.data());
            out.upload_pinned(lw.gu_packed_dev, gu_pk_s.data(), h_gup.size());
            out.upload_pinned(lw.gu_scale_dev, gu_sc_s.data(), h_gus.size());
            out.upload_pinned(lw.dn_packed_dev, dn_pk_s.data(), h_dnp.size());
            out.upload_pinned(lw.dn_scale_dev, dn_sc_s.data(), h_dns.size());
            lw.int4_is_soa16 = true;
          } else {
            out.upload_pinned(lw.gu_packed_dev, h_gup.data(), h_gup.size());
            out.upload_pinned(lw.gu_scale_dev, h_gus.data(), h_gus.size());
            out.upload_pinned(lw.dn_packed_dev, h_dnp.data(), h_dnp.size());
            out.upload_pinned(lw.dn_scale_dev, h_dns.data(), h_dns.size());
          }
        }
        if (cold_e > 0) {
          if (keep_all_host_experts) {
            lw.host_all_experts = true;
            lw.gu_packed_host = out.alloc_host<uint32_t>(all_gup.size() / 4);
            lw.gu_scale_host = out.alloc_host<bf16>(all_gus.size() / 2);
            lw.dn_packed_host = out.alloc_host<uint32_t>(all_dnp.size() / 4);
            lw.dn_scale_host = out.alloc_host<bf16>(all_dns.size() / 2);
            std::memcpy(lw.gu_packed_host, all_gup.data(), all_gup.size());
            std::memcpy(lw.gu_scale_host, all_gus.data(), all_gus.size());
            std::memcpy(lw.dn_packed_host, all_dnp.data(), all_dnp.size());
            std::memcpy(lw.dn_scale_host, all_dns.data(), all_dns.size());
          } else {
            lw.gu_packed_host = out.alloc_host<uint32_t>(static_cast<size_t>(cold_e) * gu_pk_per_e / 4);
            lw.gu_scale_host = out.alloc_host<bf16>(static_cast<size_t>(cold_e) * gu_sc_per_e / 2);
            lw.dn_packed_host = out.alloc_host<uint32_t>(static_cast<size_t>(cold_e) * dn_pk_per_e / 4);
            lw.dn_scale_host = out.alloc_host<bf16>(static_cast<size_t>(cold_e) * dn_sc_per_e / 2);
            for (int c = 0; c < cold_e; ++c) {
              const int loc = place.slot_to_global[static_cast<size_t>(hot_e + c)] - er.begin;
              std::memcpy(reinterpret_cast<uint8_t *>(lw.gu_packed_host) + static_cast<size_t>(c) * gu_pk_per_e, all_gup.data() + static_cast<size_t>(loc) * gu_pk_per_e, gu_pk_per_e);
              std::memcpy(reinterpret_cast<uint8_t *>(lw.gu_scale_host) + static_cast<size_t>(c) * gu_sc_per_e, all_gus.data() + static_cast<size_t>(loc) * gu_sc_per_e, gu_sc_per_e);
              std::memcpy(reinterpret_cast<uint8_t *>(lw.dn_packed_host) + static_cast<size_t>(c) * dn_pk_per_e, all_dnp.data() + static_cast<size_t>(loc) * dn_pk_per_e, dn_pk_per_e);
              std::memcpy(reinterpret_cast<uint8_t *>(lw.dn_scale_host) + static_cast<size_t>(c) * dn_sc_per_e, all_dns.data() + static_cast<size_t>(loc) * dn_sc_per_e, dn_sc_per_e);
            }
          }
        }
      }
    }
  }
  if (hit_rate_cnt > 0) out.avg_hot_hit_rate = hit_rate_sum / static_cast<double>(hit_rate_cnt);
}

}  // namespace xenithium::arch::hy41
