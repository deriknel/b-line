// Native Battlemage SYCL/ESIMD XMX GPU runtime for B-Line Dory 2.0 (4B).
// Features:
//   - Load-time VNNI-2 Group-32 packing (0 extra VRAM) + ESIMD XMX DPAS GEMV/GEMM with fused epilogues
//   - Seamless Q8_0 (g32), W4_G32-Q8 (g32), and BF16 pack loading via pinned staging
//   - Elastic K=1..4 loops (--dory-loops) + last_loop (2.5x smaller KV) & per_loop KV cache modes
//   - Asymmetric group-32 INT4 KV (1.65 GiB @ 256K last_loop) & INT8 KV + ESIMD XMX FlashAttention-2 prefill
//   - 256B-coalesced zero-barrier ESIMD Householder-3 GDP + batched single-kernel speculative state commit
//   - Multi-slot continuous batching (--slots 1..32) + SYCL step/draft/verify graphs + TpGpuSampler
//   - Zero-extra-weight graphed loop_draft (K=1 draft -> K=num_loops verify) with coupled Gumbel-Max & zero-recompute accept()
//   - Native DeepSeek-V4.1 Engram Graft hooks (Prelude L1 AND Post-Loop Coda L38)
//   - Native PostBackboneVisionGraft hook between model.norm_f and lm_head (0 overhead text-only)

#include "xenithium/arch/dory2/model.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <sys/sysinfo.h>
#include <tuple>
#include <unordered_map>

#include "kernels.hpp"
#include "xenithium/arch/common/gpu_sample.hpp"
#include "xenithium/arch/dory2/host_model.hpp"
#include "arch/dory2/spill_tag.hpp"
#include "xenithium/engram_graft/graft_layer.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/kv_spill.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace xenithium::arch::dory2 {

namespace {

inline float h_silu(float x) { return x / (1.0f + std::exp(-x)); }

inline bool env_flag(const char *name, bool def_val) {
  const char *v = std::getenv(name);
  if (!v || !*v) return def_val;
  return std::atoi(v) != 0;
}

std::vector<uint8_t> read_raw(const model::Checkpoint &ck, const model::TensorInfo &ti) {
  const auto &sh = ck.shards().at(ti.shard);
  std::ifstream in(sh.path, std::ios::binary);
  if (!in) throw std::runtime_error("dory2-gpu: cannot open shard " + sh.path);
  in.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
  std::vector<uint8_t> buf(ti.bytes);
  if (!in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(ti.bytes))) {
    throw std::runtime_error("dory2-gpu: short read on " + ti.name);
  }
  return buf;
}

std::vector<float> read_f32_vec(const model::Checkpoint &ck, const std::string &name) {
  const auto &ti = ck.at(name);
  const auto raw = read_raw(ck, ti);
  const size_t n = static_cast<size_t>(ti.numel());
  std::vector<float> out(n);
  if (ti.dtype == model::DType::bf16) {
    const auto *src = reinterpret_cast<const uint16_t *>(raw.data());
    for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(src[i]);
  } else if (ti.dtype == model::DType::f32) {
    std::memcpy(out.data(), raw.data(), n * sizeof(float));
  } else {
    throw std::runtime_error("dory2-gpu: unsupported vec dtype for " + name);
  }
  return out;
}

HostMatrix read_host_mat(const model::Checkpoint &ck, const std::string &name) {
  HostMatrix m;
  if (const auto *q8 = ck.find(name + ".q8")) {
    const auto &sc = ck.at(name + ".s");
    m.fmt = WeightFormat::q8_0;
    m.rows = static_cast<int>(q8->shape[0]);
    m.cols = static_cast<int>(q8->shape[1]);
    const auto qr = read_raw(ck, *q8);
    const auto sr = read_raw(ck, sc);
    const size_t eq = static_cast<size_t>(m.rows) * m.cols;
    const size_t es = static_cast<size_t>(m.rows) * (m.cols / 32) * 2;
    if (m.cols % 32 != 0 || qr.size() != eq || sr.size() != es) {
      throw std::runtime_error("dory2-gpu: q8_0 size mismatch for " + name);
    }
    m.q8.resize(eq);
    std::memcpy(m.q8.data(), qr.data(), eq);
    m.scale.resize(es / 2);
    std::memcpy(m.scale.data(), sr.data(), es);
    return m;
  }
  if (const auto *w4 = ck.find(name + ".w4")) {
    const auto &sc = ck.at(name + ".s");
    m.fmt = WeightFormat::w4_g32;
    m.rows = static_cast<int>(w4->shape[0]);
    m.cols = static_cast<int>(w4->shape[1]) * 2;
    const auto wr = read_raw(ck, *w4);
    const auto sr = read_raw(ck, sc);
    const size_t ew = static_cast<size_t>(m.rows) * (m.cols / 2);
    const size_t es = static_cast<size_t>(m.rows) * (m.cols / 32) * 2;
    if (m.cols % 32 != 0 || wr.size() != ew || sr.size() != es) {
      throw std::runtime_error("dory2-gpu: w4_g32 size mismatch for " + name);
    }
    m.w4 = std::move(wr);
    m.scale.resize(es / 2);
    std::memcpy(m.scale.data(), sr.data(), es);
    return m;
  }
  const auto &ti = ck.at(name);
  if (ti.shape.size() != 2 || ti.dtype != model::DType::bf16) {
    throw std::runtime_error("dory2-gpu: expected 2D BF16 for " + name);
  }
  m.fmt = WeightFormat::bf16;
  m.rows = static_cast<int>(ti.shape[0]);
  m.cols = static_cast<int>(ti.shape[1]);
  const auto raw = read_raw(ck, ti);
  const size_t eb = static_cast<size_t>(m.rows) * m.cols * 2;
  if (raw.size() != eb) throw std::runtime_error("dory2-gpu: bf16 size mismatch for " + name);
  m.bf16.resize(eb / 2);
  std::memcpy(m.bf16.data(), raw.data(), eb);
  return m;
}

int split_bucket(int max_seq) {
  if (max_seq < 64) return 0;
  if (max_seq < 256) return 1;
  if (max_seq < 1024) return 2;
  if (max_seq < 4096) return 3;
  return 4;
}

struct StageProfile {
  double embed = 0, norm_seam = 0, lc = 0, mlp = 0, gdp_proj = 0, gdp_conv = 0, gdp_rec = 0, gdp_norm = 0;
  double attn_proj = 0, attn_kv = 0, attn_fa = 0, lm_head = 0;
  int calls = 0;
  void reset() { *this = StageProfile{}; }
  void reset_timers() {
    embed = norm_seam = lc = mlp = gdp_proj = gdp_conv = gdp_rec = gdp_norm = 0;
    attn_proj = attn_kv = attn_fa = lm_head = 0;
  }
  double total() const {
    return embed + norm_seam + lc + mlp + gdp_proj + gdp_conv + gdp_rec + gdp_norm + attn_proj + attn_kv + attn_fa + lm_head;
  }
  void dump(const char *tag, int rows) const {
    const double tot = total();
    std::fprintf(stderr,
                 "[dory2-prof %s rows=%d] tot=%.2fms | mlp=%.2f gdp_proj=%.2f gdp_conv=%.2f gdp_rec=%.2f gdp_norm=%.2f "
                 "attn_proj=%.2f attn_kv=%.2f attn_fa=%.2f lc=%.2f norm_seam=%.2f lm=%.2f emb=%.2f\n",
                 tag, rows, tot, mlp, gdp_proj, gdp_conv, gdp_rec, gdp_norm, attn_proj, attn_kv, attn_fa, lc, norm_seam, lm_head, embed);
  }
};

}  // namespace

struct Model::Impl {
  static constexpr int kMaxSpecDepth = 7;

  ModelOptions opt;
  Config cfg;
  bool fast_linear = true;
  bool profile_stages = false;
  StageProfile prof;

  std::unique_ptr<l0::Loader> loader;
  std::unique_ptr<Fabric> fab;
  sycl::queue *q = nullptr;
  server::Device dev_info;
  std::mutex upload_mu;  // Serialized card upload (guards against Level-Zero BCS concurrency faults)

  std::vector<void *> dev_mem;
  std::vector<void *> host_mem;
  void *stage_host = nullptr;
  size_t stage_bytes = 0;

  // Model weights on device
  GpuMat embed_w;
  GpuMat lm_head_w;
  bf16 *norm_f = nullptr;
  bf16 *seam_entry_norm = nullptr;
  GpuMat state_update_proj;
  float *state_update_bias = nullptr;
  bf16 *state_update_base_alpha = nullptr;

  // Precomputed 14-row seam tables on device: [rows, hidden]
  bf16 *seam_entry_scale = nullptr;
  bf16 *seam_entry_shift = nullptr;
  bf16 *seam_exit_gate = nullptr;
  bf16 *seam_input_mix = nullptr;

  struct DevLayer {
    bf16 *norm = nullptr;
    GpuMat lc_down;
    GpuMat lc_up;
    bf16 *lc_scale = nullptr;
    bf16 *lc_shift = nullptr;
    bf16 *lc_gate = nullptr;
    bf16 *lc_adapter_gate = nullptr;
    GpuMat mlp_up;
    GpuMat mlp_down;
    GpuMat attn_qkv;
    GpuMat attn_o;
    GpuMat gdp_vkqz;
    GpuMat gdp_ba;
    GpuMat gdp_out;
    bf16 *gdp_conv_w = nullptr;
    float *gdp_A_log = nullptr;
    float *gdp_dt_bias = nullptr;
    bf16 *gdp_norm_w = nullptr;
  };
  std::vector<DevLayer> layers;

  // Main cache state
  std::vector<std::vector<int>> gdp_slot_map;
  std::vector<std::vector<int>> kv_slot_map;
  int n_gdp_states = 0;
  int n_kv_states = 0;
  std::vector<bf16 *> gdp_conv_states;
  std::vector<float *> gdp_ssm_states;
  std::vector<GpuKvLayer> kv_layers;

  // Batched GPU pointer tables for 1-kernel state copy/commit
  bf16 **d_main_conv_ptrs = nullptr;
  float **d_main_ssm_ptrs = nullptr;
  bf16 **d_main_spec_conv_ptrs = nullptr;
  float **d_main_spec_ssm_ptrs = nullptr;

  // Optional lightweight K=1 draft cache + spec GDP logs (allocated ONLY when opt.loop_draft && opt.num_loops > 1)
  bool draft_enabled = false;
  bool spec_verify_enabled = false;
  std::vector<int> draft_gdp_map;
  std::vector<int> draft_kv_map;
  std::vector<bf16 *> draft_conv_states;
  std::vector<float *> draft_ssm_states;
  std::vector<GpuKvLayer> draft_kv_layers;
  std::vector<bf16 *> draft_snap_conv;
  std::vector<float *> draft_snap_ssm;
  std::vector<bf16 *> draft_spec_conv_logs;  // [n_gdp], each [kMaxSpecDepth * conv_slot_elems]
  std::vector<float *> draft_spec_ssm_logs;  // [n_gdp], each [kMaxSpecDepth * ssm_slot_elems]
  std::vector<bf16 *> spec_conv_logs;        // [n_gdp_states], each [(kMaxSpecDepth+1) * conv_slot_elems]
  std::vector<float *> spec_ssm_logs;        // [n_gdp_states], each [(kMaxSpecDepth+1) * ssm_slot_elems]

  bf16 **d_draft_conv_ptrs = nullptr;
  float **d_draft_ssm_ptrs = nullptr;
  bf16 **d_draft_snap_conv_ptrs = nullptr;
  float **d_draft_snap_ssm_ptrs = nullptr;
  bf16 **d_draft_spec_conv_ptrs = nullptr;
  float **d_draft_spec_ssm_ptrs = nullptr;

  std::vector<int> draft_slot_pos;
  std::vector<bool> draft_dirty;
  std::vector<int> draft_saved_pos;
  std::vector<std::vector<int32_t>> draft_last_tokens;  // tokens fed into K=1 draft cache at last first_drafts()

  struct DraftNoise {
    uint64_t key = 0;
    uint64_t pos = 0;
    float inv_t = 0.0f;
  };
  std::vector<DraftNoise> draft_noise;
  float *d_gumbel_part_v = nullptr;
  int32_t *d_gumbel_part_i = nullptr;
  int32_t *d_pick_tok = nullptr;
  int32_t *h_pick_tok = nullptr;

  int last_verify_slot = -1;
  int last_verify_pos0 = 0;
  int last_verify_rows = 0;
  std::vector<int32_t> last_verify_tokens;

  // Device metadata buffers + 16-entry host staging ring (eliminates host-overwrite race without q->wait!)
  static constexpr int kMetaRing = 16;
  int32_t *d_single_meta = nullptr;  // [0]=slot, [1]=pos0, [2]=log_idx
  int32_t *h_meta_ring = nullptr;    // [kMetaRing * (3 + kMaxSpecDepth + 1)]: {slot, pos0, log_idx, tokens[0..7]}
  int meta_ring_cursor = 0;

  // Scratch buffers
  int max_rows_cap = 0;
  int32_t *d_tokens = nullptr;
  int32_t *d_slot_ids = nullptr;
  int32_t *d_slot_pos = nullptr;
  int32_t *h_tokens = nullptr;
  int32_t *h_slot_ids = nullptr;
  int32_t *h_slot_pos = nullptr;

  bf16 *d_h = nullptr;
  bf16 *d_state = nullptr;
  bf16 *d_loop_input = nullptr;
  bf16 *d_x = nullptr;
  bf16 *d_norm = nullptr;
  bf16 *d_m = nullptr;
  bf16 *d_adapter_tmp = nullptr;
  bf16 *d_su_logits = nullptr;
  bf16 *d_mlp_up = nullptr;
  bf16 *d_vkqz = nullptr;
  bf16 *d_ba = nullptr;
  float *d_conv_out = nullptr;
  bf16 *d_ssm_out = nullptr;
  bf16 *d_attn_out = nullptr;
  float *d_logits = nullptr;
  GpuAttnScratch attn_sc;
  GpuPrefillScratch pf_sc;
  bool pf_sc_ready = false;

  std::vector<int> slot_pos;
  TpGpuSampler sampler;
  engram_graft::GraftLayer *graft = nullptr;
  int graft_layer_idx = 1;
  const PostVisionHook *post_vision = nullptr;

  // Prefix cache snapshots (C12)
  static constexpr int kSnapCapacity = 16;
  struct SlotSnap {
    bool used = false;
    int pos = 0;
    std::vector<bf16> main_conv;
    std::vector<float> main_ssm;
    bool has_draft = false;
    int draft_pos = 0;
    std::vector<bf16> draft_conv;
    std::vector<float> draft_ssm;
  };
  std::array<SlotSnap, kSnapCapacity> snaps{};

  // PR #82 Tier-2 KV spill (Host-RAM swap or NVMe KvSpill, C12)
  struct RamSpillRec {
    model::KvSpill::Meta meta;
    std::vector<uint8_t> bytes;
  };
  model::KvSpill spill_;
  bool spill_enabled = false;
  bool spill_ram_mode = false;
  uint64_t base_spill_tag = 0;
  uint64_t spill_tag = 0;
  uint64_t ram_cap = 0;
  uint64_t ram_bytes = 0;
  uint64_t ram_evictions = 0;
  uint64_t ram_next_key = 0;
  std::unordered_map<uint64_t, RamSpillRec> ram_recs;
  std::deque<uint64_t> ram_order;

  static bool is_ram_spill_dir(const std::string &dir) {
    return dir == "ram" || dir == "RAM" || dir == "mem" || dir == "memory" || dir == ":ram:";
  }
  static uint64_t auto_ram_cap_bytes() {
    struct sysinfo si{};
    if (sysinfo(&si) != 0) return uint64_t(4) << 30;
    const uint64_t free_b = static_cast<uint64_t>(si.freeram) * static_cast<uint64_t>(si.mem_unit);
    const uint64_t tot_b = static_cast<uint64_t>(si.totalram) * static_cast<uint64_t>(si.mem_unit);
    const uint64_t cap = std::min(free_b / 2u, tot_b / 4u);
    return std::max<uint64_t>(cap, uint64_t(256) << 20);
  }

  using ExecGraph =
      sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  std::map<std::tuple<int, int, int>, std::unique_ptr<ExecGraph>> step_graphs;
  // verify_graphs: (rows, split_bucket, graft_on) -> K=num_loops verify + spec_log + all-row logits
  std::map<std::tuple<int, int, int>, std::unique_ptr<ExecGraph>> verify_graphs;
  // draft_step_graphs: (split_bucket, compute_logits, record_log) -> K=1 single-token graph
  std::map<std::tuple<int, int, int>, std::unique_ptr<ExecGraph>> draft_graphs;

  template <typename T>
  T *alloc_dev(size_t count) {
    T *p = sycl::malloc_device<T>(count, *q);
    if (!p) throw std::runtime_error("dory2-gpu: sycl::malloc_device failed");
    dev_mem.push_back(p);
    return p;
  }

  template <typename T>
  T *alloc_host(size_t count) {
    T *p = sycl::malloc_host<T>(count, *q);
    if (!p) throw std::runtime_error("dory2-gpu: sycl::malloc_host failed");
    host_mem.push_back(p);
    return p;
  }

  void upload_pinned(void *dst_dev, const void *src_host, size_t nbytes) {
    if (nbytes == 0) return;
    std::lock_guard<std::mutex> lk(upload_mu);
    if (nbytes > stage_bytes) {
      if (stage_host) {
        sycl::free(stage_host, *q);
        stage_host = nullptr;
        stage_bytes = 0;
      }
      const size_t new_bytes = std::max(nbytes, size_t(64) << 20);
      void *p = sycl::malloc_host(new_bytes, *q);
      if (!p) throw std::runtime_error("dory2-gpu: pinned stage alloc failed");
      stage_host = p;
      stage_bytes = new_bytes;
    }
    std::memcpy(stage_host, src_host, nbytes);
    q->memcpy(dst_dev, stage_host, nbytes).wait();
  }

  template <typename T>
  T **upload_ptr_table(const std::vector<T *> &ptrs) {
    T **dp = alloc_dev<T *>(ptrs.size());
    upload_pinned(dp, ptrs.data(), ptrs.size() * sizeof(T *));
    return dp;
  }

  bf16 *upload_f32_as_bf16(const std::vector<float> &v) {
    std::vector<uint16_t> tmp(v.size());
    for (size_t i = 0; i < v.size(); ++i) tmp[i] = f32_to_bf16_bits(v[i]);
    bf16 *p = alloc_dev<bf16>(v.size());
    upload_pinned(p, tmp.data(), tmp.size() * 2);
    return p;
  }

  float *upload_f32(const std::vector<float> &v) {
    float *p = alloc_dev<float>(v.size());
    upload_pinned(p, v.data(), v.size() * sizeof(float));
    return p;
  }

  GpuMat upload_host_mat_impl(const HostMatrix &hm, bool stream_l2, bool pack_vnni) {
    GpuMat gm;
    gm.fmt = hm.fmt;
    gm.rows = hm.rows;
    gm.cols = hm.cols;
    gm.stream_l2 = stream_l2;
    const bool do_vnni = pack_vnni && fast_linear && (hm.rows % 16 == 0) && (hm.cols % 32 == 0);
    gm.vnni = do_vnni;

    if (hm.fmt == WeightFormat::q8_0) {
      auto *qd = alloc_dev<int8_t>(hm.q8.size());
      auto *sd = alloc_dev<bf16>(hm.scale.size());
      if (do_vnni) {
        std::vector<int8_t> qp;
        std::vector<uint16_t> sp;
        pack_dory2_q8_vnni(hm.q8.data(), hm.scale.data(), hm.rows, hm.cols, qp, sp);
        upload_pinned(qd, qp.data(), qp.size());
        upload_pinned(sd, sp.data(), sp.size() * 2);
      } else {
        upload_pinned(qd, hm.q8.data(), hm.q8.size());
        upload_pinned(sd, hm.scale.data(), hm.scale.size() * 2);
      }
      gm.data = qd;
      gm.scale = sd;
    } else if (hm.fmt == WeightFormat::w4_g32) {
      auto *wd = alloc_dev<uint8_t>(hm.w4.size());
      auto *sd = alloc_dev<bf16>(hm.scale.size());
      if (do_vnni) {
        std::vector<uint8_t> wp;
        std::vector<uint16_t> sp;
        pack_dory2_w4_vnni(hm.w4.data(), hm.scale.data(), hm.rows, hm.cols, wp, sp);
        upload_pinned(wd, wp.data(), wp.size());
        upload_pinned(sd, sp.data(), sp.size() * 2);
      } else {
        upload_pinned(wd, hm.w4.data(), hm.w4.size());
        upload_pinned(sd, hm.scale.data(), hm.scale.size() * 2);
      }
      gm.data = wd;
      gm.scale = sd;
    } else {
      auto *bd = alloc_dev<bf16>(hm.bf16.size());
      if (do_vnni) {
        std::vector<uint16_t> bp;
        pack_dory2_bf16_vnni(hm.bf16.data(), hm.rows, hm.cols, bp);
        upload_pinned(bd, bp.data(), bp.size() * 2);
      } else {
        upload_pinned(bd, hm.bf16.data(), hm.bf16.size() * 2);
      }
      gm.data = bd;
    }
    return gm;
  }

  GpuMat upload_mat(const model::Checkpoint &ck, const std::string &name, bool stream_l2, bool pack_vnni = true) {
    const auto hm = read_host_mat(ck, name);
    return upload_host_mat_impl(hm, stream_l2, pack_vnni);
  }

  GpuMat upload_concat_mats(const model::Checkpoint &ck, const std::vector<std::string> &names, bool stream_l2) {
    std::vector<HostMatrix> hms;
    hms.reserve(names.size());
    int tot_rows = 0, cols = 0;
    WeightFormat fmt = WeightFormat::bf16;
    for (size_t i = 0; i < names.size(); ++i) {
      hms.push_back(read_host_mat(ck, names[i]));
      if (i == 0) { fmt = hms[0].fmt; cols = hms[0].cols; }
      else if (hms[i].fmt != fmt || hms[i].cols != cols) {
        throw std::runtime_error("dory2-gpu: mismatched formats/cols in upload_concat_mats for " + names[i]);
      }
      tot_rows += hms[i].rows;
    }
    HostMatrix cat;
    cat.fmt = fmt;
    cat.rows = tot_rows;
    cat.cols = cols;
    const size_t ng = static_cast<size_t>(cols / 32);
    if (fmt == WeightFormat::q8_0) {
      cat.q8.reserve(static_cast<size_t>(tot_rows) * cols);
      cat.scale.reserve(static_cast<size_t>(tot_rows) * ng);
      for (const auto &hm : hms) {
        cat.q8.insert(cat.q8.end(), hm.q8.begin(), hm.q8.end());
        cat.scale.insert(cat.scale.end(), hm.scale.begin(), hm.scale.end());
      }
    } else if (fmt == WeightFormat::w4_g32) {
      cat.w4.reserve(static_cast<size_t>(tot_rows) * (cols / 2));
      cat.scale.reserve(static_cast<size_t>(tot_rows) * ng);
      for (const auto &hm : hms) {
        cat.w4.insert(cat.w4.end(), hm.w4.begin(), hm.w4.end());
        cat.scale.insert(cat.scale.end(), hm.scale.begin(), hm.scale.end());
      }
    } else {
      cat.bf16.reserve(static_cast<size_t>(tot_rows) * cols);
      for (const auto &hm : hms) cat.bf16.insert(cat.bf16.end(), hm.bf16.begin(), hm.bf16.end());
    }
    return upload_host_mat_impl(cat, stream_l2, /*pack_vnni=*/true);
  }

  GpuKvLayer alloc_kv_layer() {
    GpuKvLayer kv;
    const size_t total_vecs = static_cast<size_t>(opt.slots) * opt.max_ctx * cfg.num_key_value_heads;
    const size_t code_b = (opt.kv_bytes == 1) ? 64u : 128u;
    const size_t scale_e = (opt.kv_bytes == 1) ? 8u : 1u;
    kv.k_codes = alloc_dev<uint8_t>(total_vecs * code_b);
    kv.k_scales = alloc_dev<sycl::half>(total_vecs * scale_e);
    kv.v_codes = alloc_dev<uint8_t>(total_vecs * code_b);
    kv.v_scales = alloc_dev<sycl::half>(total_vecs * scale_e);
    return kv;
  }

  template <typename Fn>
  void timed(double &acc_ms, Fn &&fn) {
    if (!profile_stages) {
      fn();
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    q->wait();
    const auto t1 = std::chrono::steady_clock::now();
    acc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  explicit Impl(const ModelOptions &o) : opt(o) {
    fast_linear = env_flag("XEN_DORY2_FAST_LINEAR", true);
    profile_stages = env_flag("XEN_DORY2_PROFILE", false);
    if (profile_stages) opt.graphs = false;

    const auto mc = model::ModelConfig::load(opt.model_dir);
    cfg = Config::parse(mc);
    if (opt.num_loops < 1 || opt.num_loops > cfg.loop_conditioning_max_loops) {
      throw std::runtime_error("dory2-gpu: --dory-loops must be in 1.." +
                               std::to_string(cfg.loop_conditioning_max_loops));
    }
    opt.draft_depth = std::clamp(opt.draft_depth, 1, kMaxSpecDepth);
    draft_enabled = opt.loop_draft && (opt.num_loops > 1);

    loader = std::make_unique<l0::Loader>(l0::Loader::open());
    std::vector<size_t> ranks = {static_cast<size_t>(opt.card)};
    fab = std::make_unique<Fabric>(*loader, ranks, /*profiling=*/false);
    q = &fab->compute(0);
    const auto &dev0 = fab->device(0);
    const bool card_integrated = dev0.has(sycl::aspect::ext_oneapi_is_integrated_gpu);
    if (card_integrated && !env_flag("XEN_DORY2_FORCE_L2_STREAM", false)) {
      opt.stream_l2 = false;
    }
    dev_info.name = dev0.get_info<sycl::info::device::name>();
    dev_info.memory_bytes = dev0.get_info<sycl::info::device::global_mem_size>();

    const auto ck = model::Checkpoint::open(opt.model_dir, false);
    const int H = cfg.hidden;
    const int cdim = cfg.loop_conditioning_hidden_size;
    const int kmax = cfg.loop_conditioning_max_loops;
    const int total_rows = cfg.loop_table_rows();

    // 1. Load global weights (embed stays row-major; lm_head VNNI-packed & L2 cached per Cookbook Rule #4!)
    embed_w = upload_mat(ck, "model.embed_tokens.weight", /*stream_l2=*/false, /*pack_vnni=*/false);
    lm_head_w = upload_mat(ck, "lm_head.weight", /*stream_l2=*/false, /*pack_vnni=*/true);
    norm_f = upload_f32_as_bf16(read_f32_vec(ck, "model.norm_f.weight"));
    seam_entry_norm = upload_f32_as_bf16(read_f32_vec(ck, "model.loop_seam.entry_norm.weight"));
    state_update_proj = upload_mat(ck, "model.state_update.proj.weight", opt.stream_l2, /*pack_vnni=*/true);
    state_update_bias = upload_f32(read_f32_vec(ck, "model.state_update.proj.bias"));
    state_update_base_alpha = upload_f32_as_bf16(read_f32_vec(ck, "model.state_update.base_alpha_raw"));

    // 2. Precompute exact 14-row conditioning & seam tables on CPU once and upload to VRAM
    const auto lc_w0 = read_host_mat(ck, "model.loop_conditioner.mlp.0.weight");
    const auto lc_b0 = read_f32_vec(ck, "model.loop_conditioner.mlp.0.bias");
    const auto lc_w2 = read_host_mat(ck, "model.loop_conditioner.mlp.2.weight");
    const auto lc_b2 = read_f32_vec(ck, "model.loop_conditioner.mlp.2.bias");
    const auto seg_w = read_host_mat(ck, "model.loop_seam.entry_gamma.weight");
    const auto seg_b = read_f32_vec(ck, "model.loop_seam.entry_gamma.bias");
    const auto seb_w = read_host_mat(ck, "model.loop_seam.entry_beta.weight");
    const auto seb_b = read_f32_vec(ck, "model.loop_seam.entry_beta.bias");
    const auto sxg_w = read_host_mat(ck, "model.loop_seam.exit_gate.weight");
    const auto sxg_b = read_f32_vec(ck, "model.loop_seam.exit_gate.bias");
    HostMatrix sim_w;
    std::vector<float> sim_b;
    if (cfg.loop_input_mixing) {
      sim_w = read_host_mat(ck, "model.loop_seam.input_mix.weight");
      sim_b = read_f32_vec(ck, "model.loop_seam.input_mix.bias");
    }

    std::vector<std::vector<float>> cond_vecs(total_rows, std::vector<float>(cdim));
    std::vector<float> h_es(total_rows * H), h_eb(total_rows * H), h_xg(total_rows * H), h_im(total_rows * H, 0.0f);
    for (int k = 1; k <= kmax; ++k) {
      const float budget = static_cast<float>(std::min(k, kmax)) / static_cast<float>(kmax);
      for (int step = 0; step <= k; ++step) {
        const int row = Config::loop_table_row(k, step);
        const float progress = (step < k) ? (static_cast<float>(step + 1) / static_cast<float>(k)) : 1.0f;
        std::vector<float> ep, eb;
        sinusoidal_embedding(progress, cdim, ep);
        sinusoidal_embedding(budget, cdim, eb);
        std::vector<float> inp(2 * cdim);
        std::memcpy(inp.data(), ep.data(), cdim * sizeof(float));
        std::memcpy(inp.data() + cdim, eb.data(), cdim * sizeof(float));
        std::vector<float> tmp(cdim);
        linear_host(lc_w0, lc_b0.data(), inp.data(), tmp.data(), 1);
        for (int i = 0; i < cdim; ++i) tmp[i] = round_bf16(h_silu(tmp[i]));
        linear_host(lc_w2, lc_b2.data(), tmp.data(), cond_vecs[row].data(), 1);

        linear_host(seg_w, seg_b.data(), cond_vecs[row].data(), h_es.data() + row * H, 1);
        linear_host(seb_w, seb_b.data(), cond_vecs[row].data(), h_eb.data() + row * H, 1);
        linear_host(sxg_w, sxg_b.data(), cond_vecs[row].data(), h_xg.data() + row * H, 1);
        const float prior = (step == 0) ? 1.0f : 0.0f;
        for (int i = 0; i < H; ++i) {
          h_es[row * H + i] = round_bf16(1.0f + h_es[row * H + i]);
          h_xg[row * H + i] = round_bf16(prior + h_xg[row * H + i]);
        }
        if (cfg.loop_input_mixing) {
          linear_host(sim_w, sim_b.data(), cond_vecs[row].data(), h_im.data() + row * H, 1);
        }
      }
    }
    seam_entry_scale = upload_f32_as_bf16(h_es);
    seam_entry_shift = upload_f32_as_bf16(h_eb);
    seam_exit_gate = upload_f32_as_bf16(h_xg);
    if (cfg.loop_input_mixing) seam_input_mix = upload_f32_as_bf16(h_im);

    // 3. Load all 52 layers + precomputed sublayer conditioning tables
    layers.resize(cfg.layers);
    for (int li = 0; li < cfg.layers; ++li) {
      auto &dl = layers[li];
      const std::string p = "model.layers." + std::to_string(li);
      dl.norm = upload_f32_as_bf16(read_f32_vec(ck, p + ".norm.weight"));
      if (cfg.is_conditioned(li)) {
        const std::string lc = p + ".loop_conditioning";
        const auto gw = read_host_mat(ck, lc + ".gamma_head.weight");
        const auto gb = read_f32_vec(ck, lc + ".gamma_head.bias");
        const auto bw = read_host_mat(ck, lc + ".beta_head.weight");
        const auto bb = read_f32_vec(ck, lc + ".beta_head.bias");
        const auto xw = read_host_mat(ck, lc + ".gate_head.weight");
        const auto xb = read_f32_vec(ck, lc + ".gate_head.bias");
        HostMatrix agw;
        std::vector<float> agb;
        if (cfg.loop_adapter_rank > 0) {
          dl.lc_down = upload_mat(ck, lc + ".down_proj.weight", opt.stream_l2, /*pack_vnni=*/true);
          dl.lc_up = upload_mat(ck, lc + ".up_proj.weight", opt.stream_l2, /*pack_vnni=*/true);
          agw = read_host_mat(ck, lc + ".adapter_gate.weight");
          agb = read_f32_vec(ck, lc + ".adapter_gate.bias");
        }
        std::vector<float> ts(total_rows * H), tb(total_rows * H), tg(total_rows * H);
        std::vector<float> ta(total_rows * std::max(1, cfg.loop_adapter_rank));
        for (int row = 0; row < total_rows; ++row) {
          linear_host(gw, gb.data(), cond_vecs[row].data(), ts.data() + row * H, 1);
          linear_host(bw, bb.data(), cond_vecs[row].data(), tb.data() + row * H, 1);
          linear_host(xw, xb.data(), cond_vecs[row].data(), tg.data() + row * H, 1);
          for (int i = 0; i < H; ++i) {
            ts[row * H + i] = round_bf16(1.0f + ts[row * H + i]);
            tg[row * H + i] = round_bf16(1.0f + tg[row * H + i]);
          }
          if (cfg.loop_adapter_rank > 0) {
            linear_host(agw, agb.data(), cond_vecs[row].data(), ta.data() + row * cfg.loop_adapter_rank, 1);
          }
        }
        dl.lc_scale = upload_f32_as_bf16(ts);
        dl.lc_shift = upload_f32_as_bf16(tb);
        dl.lc_gate = upload_f32_as_bf16(tg);
        if (cfg.loop_adapter_rank > 0) dl.lc_adapter_gate = upload_f32_as_bf16(ta);
      }

      const std::string mx = p + ".mixer";
      if (cfg.layer_kinds[li] == LayerKind::mlp) {
        dl.mlp_up = upload_mat(ck, mx + ".up_proj.weight", opt.stream_l2, /*pack_vnni=*/true);
        dl.mlp_down = upload_mat(ck, mx + ".down_proj.weight", opt.stream_l2, /*pack_vnni=*/true);
      } else if (cfg.layer_kinds[li] == LayerKind::full_attention) {
        dl.attn_qkv = upload_concat_mats(ck, {mx + ".q_proj.weight", mx + ".k_proj.weight", mx + ".v_proj.weight"}, opt.stream_l2);
        dl.attn_o = upload_mat(ck, mx + ".o_proj.weight", opt.stream_l2, /*pack_vnni=*/true);
      } else {
        dl.gdp_vkqz = upload_concat_mats(ck, {mx + ".v_proj.weight", mx + ".k_proj.weight", mx + ".q_proj.weight", mx + ".z_proj.weight"}, opt.stream_l2);
        dl.gdp_ba = upload_concat_mats(ck, {mx + ".b_proj.weight", mx + ".a_proj.weight"}, opt.stream_l2);
        dl.gdp_out = upload_mat(ck, mx + ".out_proj.weight", opt.stream_l2, /*pack_vnni=*/true);
        dl.gdp_conv_w = upload_f32_as_bf16(read_f32_vec(ck, mx + ".conv1d.weight"));
        dl.gdp_A_log = upload_f32(read_f32_vec(ck, mx + ".A_log"));
        dl.gdp_dt_bias = upload_f32(read_f32_vec(ck, mx + ".dt_bias"));
        dl.gdp_norm_w = upload_f32_as_bf16(read_f32_vec(ck, mx + ".norm.weight"));
      }
    }

    // 4. Allocate GDP + KV caches
    gdp_slot_map.assign(cfg.layers, std::vector<int>(opt.num_loops, -1));
    kv_slot_map.assign(cfg.layers, std::vector<int>(opt.num_loops, -1));
    for (int li = 0; li < cfg.layers; ++li) {
      if (cfg.layer_kinds[li] == LayerKind::linear_attention) {
        if (cfg.is_recurrent_layer(li)) {
          for (int lp = 0; lp < opt.num_loops; ++lp) gdp_slot_map[li][lp] = n_gdp_states++;
        } else {
          gdp_slot_map[li][0] = n_gdp_states++;
        }
      } else if (cfg.layer_kinds[li] == LayerKind::full_attention) {
        if (cfg.is_recurrent_layer(li) && opt.kv_mode == KvMode::per_loop) {
          for (int lp = 0; lp < opt.num_loops; ++lp) kv_slot_map[li][lp] = n_kv_states++;
        } else {
          const int idx = n_kv_states++;
          for (int lp = 0; lp < opt.num_loops; ++lp) kv_slot_map[li][lp] = idx;
        }
      }
    }

    const size_t conv_slot_elems = static_cast<size_t>(cfg.gdp_conv_dim()) * (cfg.linear_conv_kernel_dim - 1);
    const size_t ssm_slot_elems = static_cast<size_t>(cfg.linear_num_value_heads) *
                                  cfg.linear_value_head_dim * cfg.linear_key_head_dim;

    // 4b. PR #90 Real-Free-VRAM Guard (C04): inspect runtime Sysman free VRAM after weight upload and
    //     clamp slots / context cleanly so B580 / B50 / B60 / B390 iGPUs never OOM during KV allocation.
    {
      int n_dg = 0, n_dk = 0;
      for (int li = 0; li < cfg.layers; ++li) {
        if (cfg.layer_kinds[li] == LayerKind::linear_attention) ++n_dg;
        else if (cfg.layer_kinds[li] == LayerKind::full_attention) ++n_dk;
      }
      const auto vs = l0::vram_state(loader->info(fab->rank_index(0)));
      const double vram_free_gib = vs.ok ? (static_cast<double>(vs.free) / 1073741824.0) : -1.0;
      const double reserve_gib = std::max(opt.reserve_vram_gib, card_integrated ? 2.0 : 1.0);
      auto try_fit = [&](bool with_draft) {
        const int tot_kv_layers = n_kv_states + (with_draft ? n_dk : 0);
        const int tot_gdp_layers = n_gdp_states + (with_draft ? n_dg : 0);
        const size_t kv_per_tok = cfg.kv_bytes_per_tok_slot(tot_kv_layers, opt.kv_bytes);
        const size_t gdp_per_slot = static_cast<size_t>(tot_gdp_layers) *
                                    (conv_slot_elems * sizeof(bf16) + ssm_slot_elems * sizeof(float));
        return fit_batch(vram_free_gib, reserve_gib, kv_per_tok, gdp_per_slot, opt.slots, opt.max_ctx);
      };
      auto fit = try_fit(draft_enabled);
      if (!fit.fits && draft_enabled) {
        std::fprintf(stderr,
                     "dory2: PR #90 VRAM guard disabling loop_draft to fit KV cache (free=%.2f GiB, reserve=%.2f GiB)\n",
                     vram_free_gib, reserve_gib);
        draft_enabled = false;
        fit = try_fit(false);
      }
      if (!fit.fits) {
        throw std::runtime_error("dory2-gpu: insufficient free VRAM for KV cache (free=" +
                                 std::to_string(vram_free_gib) + " GiB, reserve=" + std::to_string(reserve_gib) +
                                 " GiB, req slots=" + std::to_string(opt.slots) +
                                 ", ctx=" + std::to_string(opt.max_ctx) + ")");
      }
      if (fit.clamped) {
        std::fprintf(stderr,
                     "dory2: PR #90 VRAM guard clamped slots %d->%d, ctx %d->%d (free=%.2f GiB, reserve=%.2f GiB)\n",
                     opt.slots, fit.slots, opt.max_ctx, fit.max_ctx, vram_free_gib, reserve_gib);
        opt.slots = fit.slots;
        opt.max_ctx = fit.max_ctx;
      }
    }

    spec_verify_enabled = draft_enabled || opt.copy_lookup;

    gdp_conv_states.resize(n_gdp_states);
    gdp_ssm_states.resize(n_gdp_states);
    for (int i = 0; i < n_gdp_states; ++i) {
      gdp_conv_states[i] = alloc_dev<bf16>(static_cast<size_t>(opt.slots) * conv_slot_elems);
      gdp_ssm_states[i] = alloc_dev<float>(static_cast<size_t>(opt.slots) * ssm_slot_elems);
    }
    kv_layers.resize(n_kv_states);
    for (int i = 0; i < n_kv_states; ++i) kv_layers[i] = alloc_kv_layer();

    // 5a. Main speculative verify GDP logs (shared by loop_draft AND --copy-lookup 1, C13)
    if (spec_verify_enabled) {
      spec_conv_logs.resize(n_gdp_states);
      spec_ssm_logs.resize(n_gdp_states);
      for (int i = 0; i < n_gdp_states; ++i) {
        spec_conv_logs[i] = alloc_dev<bf16>(static_cast<size_t>(kMaxSpecDepth + 1) * conv_slot_elems);
        spec_ssm_logs[i] = alloc_dev<float>(static_cast<size_t>(kMaxSpecDepth + 1) * ssm_slot_elems);
      }
      d_main_conv_ptrs = upload_ptr_table(gdp_conv_states);
      d_main_ssm_ptrs = upload_ptr_table(gdp_ssm_states);
      d_main_spec_conv_ptrs = upload_ptr_table(spec_conv_logs);
      d_main_spec_ssm_ptrs = upload_ptr_table(spec_ssm_logs);
    }

    // 5b. Optional lightweight K=1 draft cache for zero-extra-weight graphed loop_draft
    if (draft_enabled) {
      draft_gdp_map.assign(cfg.layers, -1);
      draft_kv_map.assign(cfg.layers, -1);
      int dg = 0, dk = 0;
      for (int li = 0; li < cfg.layers; ++li) {
        if (cfg.layer_kinds[li] == LayerKind::linear_attention) draft_gdp_map[li] = dg++;
        else if (cfg.layer_kinds[li] == LayerKind::full_attention) draft_kv_map[li] = dk++;
      }
      draft_conv_states.resize(dg);
      draft_ssm_states.resize(dg);
      draft_snap_conv.resize(dg);
      draft_snap_ssm.resize(dg);
      draft_spec_conv_logs.resize(dg);
      draft_spec_ssm_logs.resize(dg);
      for (int i = 0; i < dg; ++i) {
        draft_conv_states[i] = alloc_dev<bf16>(static_cast<size_t>(opt.slots) * conv_slot_elems);
        draft_ssm_states[i] = alloc_dev<float>(static_cast<size_t>(opt.slots) * ssm_slot_elems);
        draft_snap_conv[i] = alloc_dev<bf16>(conv_slot_elems);
        draft_snap_ssm[i] = alloc_dev<float>(ssm_slot_elems);
        draft_spec_conv_logs[i] = alloc_dev<bf16>(static_cast<size_t>(kMaxSpecDepth) * conv_slot_elems);
        draft_spec_ssm_logs[i] = alloc_dev<float>(static_cast<size_t>(kMaxSpecDepth) * ssm_slot_elems);
      }
      draft_kv_layers.resize(dk);
      for (int i = 0; i < dk; ++i) draft_kv_layers[i] = alloc_kv_layer();

      d_draft_conv_ptrs = upload_ptr_table(draft_conv_states);
      d_draft_ssm_ptrs = upload_ptr_table(draft_ssm_states);
      d_draft_snap_conv_ptrs = upload_ptr_table(draft_snap_conv);
      d_draft_snap_ssm_ptrs = upload_ptr_table(draft_snap_ssm);
      d_draft_spec_conv_ptrs = upload_ptr_table(draft_spec_conv_logs);
      d_draft_spec_ssm_ptrs = upload_ptr_table(draft_spec_ssm_logs);

      draft_slot_pos.assign(opt.slots, 0);
      draft_dirty.assign(opt.slots, false);
      draft_saved_pos.assign(opt.slots, 0);
      draft_last_tokens.resize(opt.slots);
      draft_noise.resize(opt.slots);

      d_gumbel_part_v = alloc_dev<float>(64);
      d_gumbel_part_i = alloc_dev<int32_t>(64);
      d_pick_tok = alloc_dev<int32_t>(1);
      h_pick_tok = alloc_host<int32_t>(1);
    }

    // 6. Scratch buffers & TpGpuSampler
    max_rows_cap = std::max({opt.batch, opt.slots, kMaxSpecDepth + 1});
    const int MR = max_rows_cap;
    d_single_meta = alloc_dev<int32_t>(3);
    h_meta_ring = alloc_host<int32_t>(kMetaRing * (3 + kMaxSpecDepth + 1));
    d_tokens = alloc_dev<int32_t>(MR);
    d_slot_ids = alloc_dev<int32_t>(MR);
    d_slot_pos = alloc_dev<int32_t>(MR);
    h_tokens = alloc_host<int32_t>(MR);
    h_slot_ids = alloc_host<int32_t>(MR);
    h_slot_pos = alloc_host<int32_t>(MR);

    d_h = alloc_dev<bf16>(static_cast<size_t>(MR) * H);
    d_state = alloc_dev<bf16>(static_cast<size_t>(MR) * H);
    d_loop_input = alloc_dev<bf16>(static_cast<size_t>(MR) * H);
    d_x = alloc_dev<bf16>(static_cast<size_t>(MR) * H);
    d_norm = alloc_dev<bf16>(static_cast<size_t>(MR) * H);
    d_m = alloc_dev<bf16>(static_cast<size_t>(MR) * H);
    d_adapter_tmp = alloc_dev<bf16>(static_cast<size_t>(MR) * std::max(1, cfg.loop_adapter_rank));
    d_su_logits = alloc_dev<bf16>(static_cast<size_t>(MR) * H);
    d_mlp_up = alloc_dev<bf16>(static_cast<size_t>(MR) * cfg.intermediate_size);

    const int vkqz_dim = std::max(cfg.gdp_conv_dim() + cfg.gdp_value_dim(),
                                  (cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim);
    const int ba_dim = (cfg.linear_num_householder + 1) * cfg.linear_num_value_heads;
    d_vkqz = alloc_dev<bf16>(static_cast<size_t>(MR) * vkqz_dim);
    d_ba = alloc_dev<bf16>(static_cast<size_t>(MR) * ba_dim);
    d_conv_out = alloc_dev<float>(static_cast<size_t>(MR) * cfg.gdp_conv_dim());
    d_ssm_out = alloc_dev<bf16>(static_cast<size_t>(MR) * cfg.gdp_value_dim());
    d_attn_out = alloc_dev<bf16>(static_cast<size_t>(MR) * cfg.num_attention_heads * cfg.head_dim);
    d_logits = alloc_dev<float>(static_cast<size_t>(std::max(opt.slots, kMaxSpecDepth + 1)) * cfg.vocab);

    attn_sc.max_rows = std::max(opt.slots, kMaxSpecDepth + 1);
    attn_sc.max_splits = 64;
    attn_sc.part_o = alloc_dev<float>(static_cast<size_t>(attn_sc.max_rows) * cfg.num_attention_heads * attn_sc.max_splits * cfg.head_dim);
    attn_sc.part_m = alloc_dev<float>(static_cast<size_t>(attn_sc.max_rows) * cfg.num_attention_heads * attn_sc.max_splits);
    attn_sc.part_l = alloc_dev<float>(static_cast<size_t>(attn_sc.max_rows) * cfg.num_attention_heads * attn_sc.max_splits);

    slot_pos.assign(opt.slots, 0);
    {
      uint64_t h = 0x517cc1b727220a95ull ^ static_cast<uint64_t>(model::KvSpill::kLayoutVersion);
      auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
      mix(static_cast<uint64_t>(cfg.vocab));
      mix(static_cast<uint64_t>(cfg.layers));
      mix(static_cast<uint64_t>(opt.kv_bytes));
      mix(static_cast<uint64_t>(opt.num_loops));
      mix(static_cast<uint64_t>(opt.kv_mode));
      mix(static_cast<uint64_t>(opt.max_ctx));
      mix(static_cast<uint64_t>(draft_enabled ? 1 : 0));
      for (unsigned char ch : opt.model_dir) mix(ch);
      base_spill_tag = h ? h : 1ULL;
      spill_tag = base_spill_tag;
    }
    std::vector<sycl::queue *> qs = {q};
    sampler.init(qs, std::max(opt.slots, kMaxSpecDepth + 1));

    if (stage_host) { sycl::free(stage_host, *q); stage_host = nullptr; stage_bytes = 0; }
    std::fprintf(stderr,
                 "dory2: loaded on %s (K=%d loops, kv=%s/%s, ctx=%d, slots=%d, gdp_states=%d, kv_layers=%d, loop_draft=%d, vnni_xmx=%d)\n",
                 dev_info.name.c_str(), opt.num_loops,
                 opt.kv_bytes == 1 ? "int4" : "int8",
                 opt.kv_mode == KvMode::last_loop ? "last_loop" : "per_loop",
                 opt.max_ctx, opt.slots, n_gdp_states, n_kv_states, draft_enabled ? 1 : 0, fast_linear ? 1 : 0);
  }

  ~Impl() {
    spill_.close();
    if (q) q->wait();
    step_graphs.clear();
    verify_graphs.clear();
    draft_graphs.clear();
    if (stage_host && q) sycl::free(stage_host, *q);
    for (void *p : dev_mem) sycl::free(p, *q);
    for (void *p : host_mem) sycl::free(p, *q);
  }

  void flush_dirty_draft(int slot) {
    if (!draft_enabled || !draft_dirty[slot]) return;
    const size_t conv_slot_elems = static_cast<size_t>(cfg.gdp_conv_dim()) * (cfg.linear_conv_kernel_dim - 1);
    const size_t ssm_slot_elems = static_cast<size_t>(cfg.linear_num_value_heads) *
                                  cfg.linear_value_head_dim * cfg.linear_key_head_dim;
    k_dory2_copy_gdp_states_batched(*q, d_draft_conv_ptrs, d_draft_snap_conv_ptrs,
                                    d_draft_ssm_ptrs, d_draft_snap_ssm_ptrs,
                                    static_cast<int>(draft_conv_states.size()),
                                    conv_slot_elems, ssm_slot_elems, slot, 0);
    draft_slot_pos[slot] = draft_saved_pos[slot];
    draft_dirty[slot] = false;
    draft_last_tokens[slot].clear();
  }

  void ensure_prefill_scratch() {
    if (pf_sc_ready) return;
    const int max_ch = max_rows_cap / 8;
    const int HV = cfg.linear_num_value_heads;
    if (max_ch > 0 && cfg.linear_num_householder == 3 &&
        cfg.linear_key_head_dim == 64 && cfg.linear_value_head_dim == 32) {
      const size_t n_blk = static_cast<size_t>(max_ch) * static_cast<size_t>(HV);
      pf_sc.wy_W = alloc_dev<bf16>(n_blk * 2 * 4 * 256);
      pf_sc.wy_U = alloc_dev<float>(n_blk * 32 * 32);
      pf_sc.wy_Kdec = alloc_dev<bf16>(n_blk * 4 * 2 * 256);
      pf_sc.wy_Qdec = alloc_dev<bf16>(n_blk * 4 * 256);
      pf_sc.wy_Mintra = alloc_dev<bf16>(n_blk * 2 * 256);
      pf_sc.wy_gend = alloc_dev<float>(n_blk);
      pf_sc.max_chunks = max_ch;
      pf_sc.wy_hv = HV;
    }
    pf_sc_ready = true;
  }

  // Shared fused loop conditioning + RMSNorm prologue (fused MulVec + AddTo!)
  void run_layer_prologue(bf16 *x_buf, int rows, int li, int cond_row, const GpuPrefillScratch *pf = nullptr) {
    const auto &dl = layers[li];
    const int H = cfg.hidden;
    const bf16 *sc_p = (cond_row >= 0) ? (dl.lc_scale + static_cast<size_t>(cond_row) * H) : nullptr;
    const bf16 *sh_p = (cond_row >= 0) ? (dl.lc_shift + static_cast<size_t>(cond_row) * H) : nullptr;
    timed(prof.norm_seam, [&] {
      k_dory2_rms_cond_norm(*q, x_buf, dl.norm, sc_p, sh_p, d_norm, rows, H, cfg.rms_eps);
    });
    if (cond_row >= 0 && cfg.loop_adapter_rank > 0) {
      timed(prof.lc, [&] {
        k_dory2_linear_bf16(*q, dl.lc_down, nullptr, d_norm, d_adapter_tmp, rows,
                            LinearEpilogue::MulVec,
                            dl.lc_adapter_gate + static_cast<size_t>(cond_row) * cfg.loop_adapter_rank, pf);
        k_dory2_linear_bf16(*q, dl.lc_up, nullptr, d_adapter_tmp, d_norm, rows,
                            LinearEpilogue::AddTo, nullptr, pf);
      });
    }
  }

  // Prefill single-slot layer (direct host slot & pos0, not graph-captured)
  void run_layer_single(bf16 *x_buf, int rows, int li, int loop_slot, int slot, int pos0,
                        int cond_row, bool use_draft_cache, bool record_spec_log) {
    const auto &dl = layers[li];
    const int H = cfg.hidden;
    const bf16 *gt_p = (cond_row >= 0) ? (dl.lc_gate + static_cast<size_t>(cond_row) * H) : nullptr;
    const GpuPrefillScratch *pf = (rows >= 16 && pf_sc_ready) ? &pf_sc : nullptr;

    run_layer_prologue(x_buf, rows, li, cond_row, pf);

    if (cfg.layer_kinds[li] == LayerKind::mlp) {
      timed(prof.mlp, [&] {
        k_dory2_linear_bf16(*q, dl.mlp_up, nullptr, d_norm, d_mlp_up, rows, LinearEpilogue::Relu2, nullptr, pf);
        k_dory2_linear_bf16(*q, dl.mlp_down, nullptr, d_mlp_up, x_buf, rows, LinearEpilogue::GatedResid, gt_p, pf);
      });
    } else if (cfg.layer_kinds[li] == LayerKind::full_attention) {
      const int q_dim = cfg.num_attention_heads * cfg.head_dim;
      const int qkv_stride = q_dim + 2 * cfg.num_key_value_heads * cfg.head_dim;
      timed(prof.attn_proj, [&] {
        k_dory2_linear_bf16(*q, dl.attn_qkv, nullptr, d_norm, d_vkqz, rows, LinearEpilogue::None, nullptr, pf);
      });
      const GpuKvLayer &kv = use_draft_cache ? draft_kv_layers[draft_kv_map[li]]
                                             : kv_layers[kv_slot_map[li][loop_slot]];
      timed(prof.attn_kv, [&] {
        k_dory2_kv_write_prefill(*q, d_vkqz, q_dim, kv, slot, pos0, rows, opt.max_ctx,
                                 cfg.num_key_value_heads, cfg.head_dim, opt.kv_bytes);
      });
      timed(prof.attn_fa, [&] {
        k_dory2_nope_gqa_prefill(*q, d_vkqz, qkv_stride, kv, attn_sc, d_attn_out, slot, pos0, rows, opt.max_ctx,
                                 cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, opt.kv_bytes);
      });
      timed(prof.attn_proj, [&] {
        k_dory2_linear_bf16(*q, dl.attn_o, nullptr, d_attn_out, x_buf, rows, LinearEpilogue::GatedResid, gt_p, pf);
      });
    } else {
      const int conv_dim = cfg.gdp_conv_dim();
      const int vkqz_stride = conv_dim + cfg.gdp_value_dim();
      const int ba_stride = (cfg.linear_num_householder + 1) * cfg.linear_num_value_heads;
      const int a_off = cfg.linear_num_householder * cfg.linear_num_value_heads;
      timed(prof.gdp_proj, [&] {
        if (rows <= 8) {
          k_dory2_gdp_vkqz_ba_fused(*q, dl.gdp_vkqz, dl.gdp_ba, d_norm, d_vkqz, d_ba, rows);
        } else {
          k_dory2_linear_bf16(*q, dl.gdp_vkqz, nullptr, d_norm, d_vkqz, rows, LinearEpilogue::None, nullptr, pf);
          k_dory2_linear_bf16(*q, dl.gdp_ba, nullptr, d_norm, d_ba, rows, LinearEpilogue::None, nullptr, pf);
        }
      });
      const int gi = use_draft_cache ? draft_gdp_map[li] : gdp_slot_map[li][loop_slot];
      const size_t conv_slot_elems = static_cast<size_t>(conv_dim) * (cfg.linear_conv_kernel_dim - 1);
      const size_t ssm_slot_elems = static_cast<size_t>(cfg.linear_num_value_heads) *
                                    cfg.linear_value_head_dim * cfg.linear_key_head_dim;
      bf16 *c_st = (use_draft_cache ? draft_conv_states[gi] : gdp_conv_states[gi]) + static_cast<size_t>(slot) * conv_slot_elems;
      float *s_st = (use_draft_cache ? draft_ssm_states[gi] : gdp_ssm_states[gi]) + static_cast<size_t>(slot) * ssm_slot_elems;
      bf16 *c_log = (record_spec_log && !use_draft_cache) ? spec_conv_logs[gi] : nullptr;
      float *s_log = (record_spec_log && !use_draft_cache) ? spec_ssm_logs[gi] : nullptr;

      timed(prof.gdp_conv, [&] {
        k_dory2_conv1d_silu_prefill(*q, d_vkqz, vkqz_stride, dl.gdp_conv_w, c_st, d_conv_out, c_log,
                                    rows, conv_dim, cfg.linear_conv_kernel_dim);
      });
      timed(prof.gdp_rec, [&] {
        k_dory2_gdp_recurrence_prefill(*q, d_conv_out, d_ba, ba_stride, 0, a_off, dl.gdp_A_log, dl.gdp_dt_bias,
                                       s_st, d_ssm_out, s_log, rows,
                                       cfg.linear_num_householder, cfg.linear_num_key_heads,
                                       cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim,
                                       pf);
      });
      timed(prof.gdp_norm, [&] {
        k_dory2_gated_group_rms_norm(*q, d_ssm_out, d_vkqz, vkqz_stride, conv_dim, dl.gdp_norm_w, d_norm, rows,
                                     cfg.gdp_value_dim(), cfg.gdp_norm_group_size(), cfg.rms_eps);
      });
      timed(prof.gdp_proj, [&] {
        k_dory2_linear_bf16(*q, dl.gdp_out, nullptr, d_norm, x_buf, rows, LinearEpilogue::GatedResid, gt_p, pf);
      });
    }
  }

  // Graph-capturable single-slot layer (reads slot/pos0/log_idx from d_single_meta[0..2])
  void run_layer_single_dev(bf16 *x_buf, int rows, int li, int loop_slot, int max_seq_hint,
                            int cond_row, bool use_draft_cache, bool record_log) {
    const auto &dl = layers[li];
    const int H = cfg.hidden;
    const bf16 *gt_p = (cond_row >= 0) ? (dl.lc_gate + static_cast<size_t>(cond_row) * H) : nullptr;

    run_layer_prologue(x_buf, rows, li, cond_row);

    if (cfg.layer_kinds[li] == LayerKind::mlp) {
      k_dory2_linear_bf16(*q, dl.mlp_up, nullptr, d_norm, d_mlp_up, rows, LinearEpilogue::Relu2);
      k_dory2_linear_bf16(*q, dl.mlp_down, nullptr, d_mlp_up, x_buf, rows, LinearEpilogue::GatedResid, gt_p);
    } else if (cfg.layer_kinds[li] == LayerKind::full_attention) {
      const int q_dim = cfg.num_attention_heads * cfg.head_dim;
      const int qkv_stride = q_dim + 2 * cfg.num_key_value_heads * cfg.head_dim;
      k_dory2_linear_bf16(*q, dl.attn_qkv, nullptr, d_norm, d_vkqz, rows);
      const GpuKvLayer &kv = use_draft_cache ? draft_kv_layers[draft_kv_map[li]]
                                             : kv_layers[kv_slot_map[li][loop_slot]];
      k_dory2_kv_write_single_dev(*q, d_vkqz, q_dim, kv, d_single_meta + 0, d_single_meta + 1, rows,
                                  opt.max_ctx, cfg.num_key_value_heads, cfg.head_dim, opt.kv_bytes);
      k_dory2_nope_gqa_single_dev(*q, d_vkqz, qkv_stride, kv, attn_sc, d_attn_out, d_single_meta + 0, d_single_meta + 1,
                                  rows, max_seq_hint, opt.max_ctx, cfg.num_attention_heads, cfg.num_key_value_heads,
                                  cfg.head_dim, opt.kv_bytes);
      k_dory2_linear_bf16(*q, dl.attn_o, nullptr, d_attn_out, x_buf, rows, LinearEpilogue::GatedResid, gt_p);
    } else {
      const int conv_dim = cfg.gdp_conv_dim();
      const int vkqz_stride = conv_dim + cfg.gdp_value_dim();
      const int ba_stride = (cfg.linear_num_householder + 1) * cfg.linear_num_value_heads;
      const int a_off = cfg.linear_num_householder * cfg.linear_num_value_heads;
      k_dory2_gdp_vkqz_ba_fused(*q, dl.gdp_vkqz, dl.gdp_ba, d_norm, d_vkqz, d_ba, rows);
      const int gi = use_draft_cache ? draft_gdp_map[li] : gdp_slot_map[li][loop_slot];
      bf16 *c_all = use_draft_cache ? draft_conv_states[gi] : gdp_conv_states[gi];
      float *s_all = use_draft_cache ? draft_ssm_states[gi] : gdp_ssm_states[gi];
      bf16 *c_log = record_log ? (use_draft_cache ? draft_spec_conv_logs[gi] : spec_conv_logs[gi]) : nullptr;
      float *s_log = record_log ? (use_draft_cache ? draft_spec_ssm_logs[gi] : spec_ssm_logs[gi]) : nullptr;
      const int32_t *d_lidx = (record_log && use_draft_cache) ? (d_single_meta + 2) : nullptr;

      k_dory2_conv1d_silu_single_dev(*q, d_vkqz, vkqz_stride, dl.gdp_conv_w, c_all, d_single_meta + 0,
                                     d_conv_out, c_log, d_lidx, rows, conv_dim, cfg.linear_conv_kernel_dim);
      k_dory2_gdp_recurrence_single_dev(*q, d_conv_out, d_ba, ba_stride, 0, a_off, dl.gdp_A_log, dl.gdp_dt_bias,
                                        s_all, d_single_meta + 0, d_ssm_out, s_log, d_lidx, rows,
                                        cfg.linear_num_householder, cfg.linear_num_key_heads,
                                        cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim);
      k_dory2_gated_group_rms_norm(*q, d_ssm_out, d_vkqz, vkqz_stride, conv_dim, dl.gdp_norm_w, d_norm, rows,
                                   cfg.gdp_value_dim(), cfg.gdp_norm_group_size(), cfg.rms_eps);
      k_dory2_linear_bf16(*q, dl.gdp_out, nullptr, d_norm, x_buf, rows, LinearEpilogue::GatedResid, gt_p);
    }
  }

  void run_layer_batch(bf16 *x_buf, int n_slots, int li, int loop_slot, int max_seq_hint, int cond_row) {
    const auto &dl = layers[li];
    const int H = cfg.hidden;
    const bf16 *gt_p = (cond_row >= 0) ? (dl.lc_gate + static_cast<size_t>(cond_row) * H) : nullptr;

    run_layer_prologue(x_buf, n_slots, li, cond_row);

    if (cfg.layer_kinds[li] == LayerKind::mlp) {
      timed(prof.mlp, [&] {
        k_dory2_linear_bf16(*q, dl.mlp_up, nullptr, d_norm, d_mlp_up, n_slots, LinearEpilogue::Relu2);
        k_dory2_linear_bf16(*q, dl.mlp_down, nullptr, d_mlp_up, x_buf, n_slots, LinearEpilogue::GatedResid, gt_p);
      });
    } else if (cfg.layer_kinds[li] == LayerKind::full_attention) {
      const int q_dim = cfg.num_attention_heads * cfg.head_dim;
      const int qkv_stride = q_dim + 2 * cfg.num_key_value_heads * cfg.head_dim;
      timed(prof.attn_proj, [&] {
        k_dory2_linear_bf16(*q, dl.attn_qkv, nullptr, d_norm, d_vkqz, n_slots);
      });
      const GpuKvLayer &kv = kv_layers[kv_slot_map[li][loop_slot]];
      timed(prof.attn_kv, [&] {
        k_dory2_kv_write_batch(*q, d_vkqz, q_dim, kv, d_slot_ids, d_slot_pos, n_slots, opt.max_ctx,
                               cfg.num_key_value_heads, cfg.head_dim, opt.kv_bytes);
      });
      timed(prof.attn_fa, [&] {
        k_dory2_nope_gqa_batch(*q, d_vkqz, qkv_stride, kv, attn_sc, d_attn_out, d_slot_ids, d_slot_pos, n_slots,
                               max_seq_hint, opt.max_ctx, cfg.num_attention_heads, cfg.num_key_value_heads,
                               cfg.head_dim, opt.kv_bytes);
      });
      timed(prof.attn_proj, [&] {
        k_dory2_linear_bf16(*q, dl.attn_o, nullptr, d_attn_out, x_buf, n_slots, LinearEpilogue::GatedResid, gt_p);
      });
    } else {
      const int conv_dim = cfg.gdp_conv_dim();
      const int vkqz_stride = conv_dim + cfg.gdp_value_dim();
      const int ba_stride = (cfg.linear_num_householder + 1) * cfg.linear_num_value_heads;
      const int a_off = cfg.linear_num_householder * cfg.linear_num_value_heads;
      timed(prof.gdp_proj, [&] {
        if (n_slots <= 8) {
          k_dory2_gdp_vkqz_ba_fused(*q, dl.gdp_vkqz, dl.gdp_ba, d_norm, d_vkqz, d_ba, n_slots);
        } else {
          k_dory2_linear_bf16(*q, dl.gdp_vkqz, nullptr, d_norm, d_vkqz, n_slots);
          k_dory2_linear_bf16(*q, dl.gdp_ba, nullptr, d_norm, d_ba, n_slots);
        }
      });
      const int gi = gdp_slot_map[li][loop_slot];
      timed(prof.gdp_conv, [&] {
        k_dory2_conv1d_silu_batch(*q, d_vkqz, vkqz_stride, dl.gdp_conv_w, gdp_conv_states[gi], d_slot_ids, d_conv_out,
                                  n_slots, conv_dim, cfg.linear_conv_kernel_dim);
      });
      timed(prof.gdp_rec, [&] {
        k_dory2_gdp_recurrence_batch(*q, d_conv_out, d_ba, ba_stride, 0, a_off, dl.gdp_A_log, dl.gdp_dt_bias,
                                     gdp_ssm_states[gi], d_slot_ids, d_ssm_out, n_slots,
                                     cfg.linear_num_householder, cfg.linear_num_key_heads,
                                     cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim);
      });
      timed(prof.gdp_norm, [&] {
        k_dory2_gated_group_rms_norm(*q, d_ssm_out, d_vkqz, vkqz_stride, conv_dim, dl.gdp_norm_w, d_norm, n_slots,
                                     cfg.gdp_value_dim(), cfg.gdp_norm_group_size(), cfg.rms_eps);
      });
      timed(prof.gdp_proj, [&] {
        k_dory2_linear_bf16(*q, dl.gdp_out, nullptr, d_norm, x_buf, n_slots, LinearEpilogue::GatedResid, gt_p);
      });
    }
  }

  // Single-slot forward (prefill)
  void forward_single(int slot, const int32_t *tokens_host, int rows, int pos0, int num_loops,
                      bool compute_logits, bool all_row_logits, bool use_draft_cache, bool record_spec_log) {
    const int H = cfg.hidden;
    const bool graft_on = (!use_draft_cache && graft != nullptr && graft->alpha() != 0.0f);
    const int graft_layer = graft_on ? graft_layer_idx : -1;

    if (rows >= 16) ensure_prefill_scratch();
    if (profile_stages) prof.reset_timers();

    // Wait for prior chunk to finish reading h_tokens before overwriting shared pinned staging!
    q->wait();
    std::vector<int32_t> clean_toks;
    const int32_t *tok_src = tokens_host;
    if (post_vision != nullptr) {
      if (post_vision->on_prefill_tokens(slot, pos0, tokens_host, rows, use_draft_cache, clean_toks) > 0) {
        tok_src = clean_toks.data();
      }
    }
    std::memcpy(h_tokens, tok_src, static_cast<size_t>(rows) * sizeof(int32_t));
    q->memcpy(d_tokens, h_tokens, static_cast<size_t>(rows) * sizeof(int32_t));
    timed(prof.embed, [&] {
      k_dory2_embed_lookup(*q, embed_w, d_tokens, d_h, rows);
    });

    if (graft_on && !record_spec_log) {
      graft->begin_prefill_chunk(slot, tok_src, rows);
    }

    // 1. Prelude (0 .. n_input_layers - 1) on d_h
    for (int li = 0; li < cfg.n_input_layers; ++li) {
      if (graft_on && graft_layer == li) {
        if (record_spec_log) {
          graft->apply_layer1_device(0, *q, d_h, rows);
        } else {
          std::vector<bf16 *> hd = {d_h};
          graft->apply_prefill_tiled(hd, rows);
        }
      }
      run_layer_single(d_h, rows, li, 0, slot, pos0, -1, use_draft_cache, record_spec_log);
    }

    // 2. Recurrent core x num_loops (d_h stays unchanged as input_h; step==0 initializes d_state=d_h!)
    for (int step = 0; step < num_loops; ++step) {
      const int row = Config::loop_table_row(num_loops, step);
      timed(prof.norm_seam, [&] {
        k_dory2_loop_entry(*q, d_state, d_h, seam_entry_norm,
                           seam_entry_scale + static_cast<size_t>(row) * H,
                           seam_entry_shift + static_cast<size_t>(row) * H,
                           seam_input_mix ? (seam_input_mix + static_cast<size_t>(row) * H) : nullptr,
                           d_loop_input, d_x, rows, H, step, cfg.loop_input_mixing, cfg.rms_eps);
      });
      for (int li = cfg.n_input_layers; li < cfg.n_input_layers + cfg.n_recurrent_layers; ++li) {
        run_layer_single(d_x, rows, li, step, slot, pos0, row, use_draft_cache, record_spec_log);
      }
      timed(prof.norm_seam, [&] {
        const GpuPrefillScratch *pf = (rows >= 64 && pf_sc_ready) ? &pf_sc : nullptr;
        k_dory2_linear_bf16(*q, state_update_proj, state_update_bias, d_loop_input, d_su_logits, rows,
                            LinearEpilogue::None, nullptr, pf);
        k_dory2_state_exit(*q, d_state, d_x, d_su_logits, state_update_base_alpha,
                           seam_exit_gate + static_cast<size_t>(row) * H, rows, H);
      });
    }

    // 3. Coda (layers 38..51) directly on d_state (0 memcpy!)
    const int coda_row = Config::loop_table_row(num_loops, num_loops);
    for (int li = cfg.n_input_layers + cfg.n_recurrent_layers; li < cfg.layers; ++li) {
      if (graft_on && graft_layer == li) {
        if (record_spec_log) {
          graft->apply_layer1_device(0, *q, d_state, rows);
        } else {
          std::vector<bf16 *> hd = {d_state};
          graft->apply_prefill_tiled(hd, rows);
        }
      }
      run_layer_single(d_state, rows, li, 0, slot, pos0, coda_row, use_draft_cache, record_spec_log);
    }

    if (compute_logits) {
      const int n_log = all_row_logits ? rows : 1;
      const bf16 *h_src = all_row_logits ? d_state : (d_state + static_cast<size_t>(rows - 1) * H);
      timed(prof.norm_seam, [&] {
        k_dory2_rms_cond_norm(*q, h_src, norm_f, nullptr, nullptr, d_norm, n_log, H, cfg.rms_eps);
      });
      if (!use_draft_cache && post_vision != nullptr && post_vision->slot_has_image(slot)) {
        post_vision->apply_post_norm_f(*q, slot, d_norm, n_log, H);
      }
      timed(prof.lm_head, [&] {
        k_dory2_linear_f32(*q, lm_head_w, nullptr, d_norm, d_logits, n_log);
      });
    }

    if (profile_stages && rows >= 32) {
      prof.dump(use_draft_cache ? "prefill_draft" : "prefill", rows);
    }
  }

  // Graph-capturable single-slot body (used for K=1 draft step & K=num_loops verify!)
  void forward_single_dev_body(int rows, int num_loops, int max_seq_hint,
                               bool compute_logits, bool all_row_logits,
                               bool use_draft_cache, bool record_log, bool graft_on) {
    const int H = cfg.hidden;
    const int graft_layer = graft_on ? graft_layer_idx : -1;

    k_dory2_embed_lookup(*q, embed_w, d_tokens, d_h, rows);

    for (int li = 0; li < cfg.n_input_layers; ++li) {
      if (graft_on && graft_layer == li) graft->apply_layer1_device(0, *q, d_h, rows);
      run_layer_single_dev(d_h, rows, li, 0, max_seq_hint, -1, use_draft_cache, record_log);
    }

    for (int step = 0; step < num_loops; ++step) {
      const int row = Config::loop_table_row(num_loops, step);
      k_dory2_loop_entry(*q, d_state, d_h, seam_entry_norm,
                         seam_entry_scale + static_cast<size_t>(row) * H,
                         seam_entry_shift + static_cast<size_t>(row) * H,
                         seam_input_mix ? (seam_input_mix + static_cast<size_t>(row) * H) : nullptr,
                         d_loop_input, d_x, rows, H, step, cfg.loop_input_mixing, cfg.rms_eps);
      for (int li = cfg.n_input_layers; li < cfg.n_input_layers + cfg.n_recurrent_layers; ++li) {
        run_layer_single_dev(d_x, rows, li, step, max_seq_hint, row, use_draft_cache, record_log);
      }
      k_dory2_linear_bf16(*q, state_update_proj, state_update_bias, d_loop_input, d_su_logits, rows);
      k_dory2_state_exit(*q, d_state, d_x, d_su_logits, state_update_base_alpha,
                         seam_exit_gate + static_cast<size_t>(row) * H, rows, H);
    }

    const int coda_row = Config::loop_table_row(num_loops, num_loops);
    for (int li = cfg.n_input_layers + cfg.n_recurrent_layers; li < cfg.layers; ++li) {
      if (graft_on && graft_layer == li) graft->apply_layer1_device(0, *q, d_state, rows);
      run_layer_single_dev(d_state, rows, li, 0, max_seq_hint, coda_row, use_draft_cache, record_log);
    }

    if (compute_logits) {
      const int n_log = all_row_logits ? rows : 1;
      const bf16 *h_src = all_row_logits ? d_state : (d_state + static_cast<size_t>(rows - 1) * H);
      k_dory2_rms_cond_norm(*q, h_src, norm_f, nullptr, nullptr, d_norm, n_log, H, cfg.rms_eps);
      k_dory2_linear_f32(*q, lm_head_w, nullptr, d_norm, d_logits, n_log);
    }
  }

  void run_draft_token_graphed(int slot, int32_t tok, int pos, int log_idx, bool compute_logits) {
    constexpr int kStride = 3 + kMaxSpecDepth + 1;
    int32_t *hm = h_meta_ring + static_cast<size_t>((meta_ring_cursor++) & (kMetaRing - 1)) * kStride;
    hm[0] = slot;
    hm[1] = pos;
    hm[2] = log_idx;
    hm[3] = tok;
    q->memcpy(d_single_meta, hm, 3 * sizeof(int32_t));
    q->memcpy(d_tokens, hm + 3, sizeof(int32_t));
    const int max_seq = pos + 1;
    const bool rec_log = (log_idx >= 0);

    if (opt.graphs) {
      const auto key = std::make_tuple(split_bucket(max_seq), compute_logits ? 1 : 0, rec_log ? 1 : 0);
      auto it = draft_graphs.find(key);
      if (it == draft_graphs.end()) {
        sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable> g(
            q->get_context(), q->get_device());
        g.begin_recording(*q);
        forward_single_dev_body(1, 1, max_seq, compute_logits, false, /*use_draft_cache=*/true, rec_log, /*graft_on=*/false);
        g.end_recording(*q);
        auto exec = std::make_unique<ExecGraph>(g.finalize());
        it = draft_graphs.emplace(key, std::move(exec)).first;
      }
      q->ext_oneapi_graph(*it->second);
    } else {
      forward_single_dev_body(1, 1, max_seq, compute_logits, false, /*use_draft_cache=*/true, rec_log, /*graft_on=*/false);
    }
  }

  // Batched 1-token-per-slot decode body (capturable into SYCL command_graph!)
  void forward_batch_body(int n_slots, int max_seq_hint, bool graft_on, bool run_lm_head = true) {
    const int H = cfg.hidden;
    const int graft_layer = graft_on ? graft_layer_idx : -1;

    timed(prof.embed, [&] {
      k_dory2_embed_lookup(*q, embed_w, d_tokens, d_h, n_slots);
    });

    for (int li = 0; li < cfg.n_input_layers; ++li) {
      if (graft_on && graft_layer == li) graft->apply_layer1_device(0, *q, d_h, n_slots);
      run_layer_batch(d_h, n_slots, li, 0, max_seq_hint, -1);
    }

    for (int step = 0; step < opt.num_loops; ++step) {
      const int row = Config::loop_table_row(opt.num_loops, step);
      timed(prof.norm_seam, [&] {
        k_dory2_loop_entry(*q, d_state, d_h, seam_entry_norm,
                           seam_entry_scale + static_cast<size_t>(row) * H,
                           seam_entry_shift + static_cast<size_t>(row) * H,
                           seam_input_mix ? (seam_input_mix + static_cast<size_t>(row) * H) : nullptr,
                           d_loop_input, d_x, n_slots, H, step, cfg.loop_input_mixing, cfg.rms_eps);
      });
      for (int li = cfg.n_input_layers; li < cfg.n_input_layers + cfg.n_recurrent_layers; ++li) {
        run_layer_batch(d_x, n_slots, li, step, max_seq_hint, row);
      }
      timed(prof.norm_seam, [&] {
        k_dory2_linear_bf16(*q, state_update_proj, state_update_bias, d_loop_input, d_su_logits, n_slots);
        k_dory2_state_exit(*q, d_state, d_x, d_su_logits, state_update_base_alpha,
                           seam_exit_gate + static_cast<size_t>(row) * H, n_slots, H);
      });
    }

    const int coda_row = Config::loop_table_row(opt.num_loops, opt.num_loops);
    for (int li = cfg.n_input_layers + cfg.n_recurrent_layers; li < cfg.layers; ++li) {
      if (graft_on && graft_layer == li) graft->apply_layer1_device(0, *q, d_state, n_slots);
      run_layer_batch(d_state, n_slots, li, 0, max_seq_hint, coda_row);
    }

    timed(prof.norm_seam, [&] {
      k_dory2_rms_cond_norm(*q, d_state, norm_f, nullptr, nullptr, d_norm, n_slots, H, cfg.rms_eps);
    });
    if (run_lm_head) {
      timed(prof.lm_head, [&] {
        k_dory2_linear_f32(*q, lm_head_w, nullptr, d_norm, d_logits, n_slots);
      });
    }
  }
};

Model::Model(const ModelOptions &opt) : m_(std::make_unique<Impl>(opt)) {}
Model::~Model() = default;

const Config &Model::config() const { return m_->cfg; }
server::Device Model::device() const { return m_->dev_info; }
std::vector<server::Device> Model::devices() const { return {m_->dev_info}; }
sycl::queue *Model::queue() const { return m_->q; }
std::string Model::drafter_name() const { return m_->draft_enabled ? "loop_draft" : "none"; }

void Model::set_engram_graft(engram_graft::GraftLayer *graft, int insertion_layer,
                             std::string_view adapter_sha256, float alpha, float tau) {
  m_->graft = graft;
  m_->graft_layer_idx = insertion_layer;
  if (graft && !adapter_sha256.empty() && alpha != 0.0f) {
    m_->spill_tag = compute_dory2_spill_tag(m_->base_spill_tag, adapter_sha256, alpha, tau, insertion_layer);
  } else {
    m_->spill_tag = m_->base_spill_tag;
  }
  m_->step_graphs.clear();
  m_->verify_graphs.clear();
}

void Model::set_post_vision_hook(const PostVisionHook *hook) {
  m_->post_vision = hook;
  m_->step_graphs.clear();
  m_->verify_graphs.clear();
}

int64_t Model::capacity() const { return m_->opt.max_ctx; }
int64_t Model::vocab() const { return m_->cfg.vocab; }
int Model::slots() const { return m_->opt.slots; }
int Model::max_rows() const { return std::max(m_->opt.slots, Impl::kMaxSpecDepth + 1); }
int Model::lookup_seg_rows_max() const { return m_->opt.copy_lookup ? (Impl::kMaxSpecDepth + 1) : 0; }
int Model::prefill_chunk() const { return m_->opt.batch; }

void Model::begin(int slot) {
  if (slot < 0 || slot >= m_->opt.slots) throw std::runtime_error("dory2: slot out of range");
  m_->slot_pos[slot] = 0;
  const size_t conv_slot_elems = static_cast<size_t>(m_->cfg.gdp_conv_dim()) * (m_->cfg.linear_conv_kernel_dim - 1);
  const size_t ssm_slot_elems = static_cast<size_t>(m_->cfg.linear_num_value_heads) *
                                m_->cfg.linear_value_head_dim * m_->cfg.linear_key_head_dim;
  for (int i = 0; i < m_->n_gdp_states; ++i) {
    m_->q->memset(m_->gdp_conv_states[i] + static_cast<size_t>(slot) * conv_slot_elems, 0, conv_slot_elems * sizeof(bf16));
    m_->q->memset(m_->gdp_ssm_states[i] + static_cast<size_t>(slot) * ssm_slot_elems, 0, ssm_slot_elems * sizeof(float));
  }
  if (m_->draft_enabled) {
    m_->draft_slot_pos[slot] = 0;
    m_->draft_dirty[slot] = false;
    m_->draft_last_tokens[slot].clear();
    m_->draft_noise[slot] = {};
    for (size_t i = 0; i < m_->draft_conv_states.size(); ++i) {
      m_->q->memset(m_->draft_conv_states[i] + static_cast<size_t>(slot) * conv_slot_elems, 0, conv_slot_elems * sizeof(bf16));
      m_->q->memset(m_->draft_ssm_states[i] + static_cast<size_t>(slot) * ssm_slot_elems, 0, ssm_slot_elems * sizeof(float));
    }
  }
  if (m_->graft) m_->graft->reset_slot(slot);
  if (m_->post_vision) m_->post_vision->on_slot_reset(slot);
}

void Model::prefill(int slot, const int32_t *tokens, int n, int32_t next) {
  if (m_->draft_enabled) m_->flush_dirty_draft(slot);
  int off = 0;
  while (off < n) {
    const int chunk = std::min(m_->opt.batch, n - off);
    const bool last = (off + chunk == n) && (next < 0);
    m_->forward_single(slot, tokens + off, chunk, m_->slot_pos[slot], m_->opt.num_loops, last, false, false, false);
    if (m_->draft_enabled) {
      m_->forward_single(slot, tokens + off, chunk, m_->draft_slot_pos[slot], 1, false, false, true, false);
      m_->draft_slot_pos[slot] += chunk;
    }
    m_->slot_pos[slot] += chunk;
    off += chunk;
  }
  if (next >= 0) {
    m_->forward_single(slot, &next, 1, m_->slot_pos[slot], m_->opt.num_loops, true, false, false, false);
    if (m_->draft_enabled) {
      m_->forward_single(slot, &next, 1, m_->draft_slot_pos[slot], 1, false, false, true, false);
      m_->draft_slot_pos[slot] += 1;
    }
    m_->slot_pos[slot] += 1;
  }
}

void Model::prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) {
  if (m_->draft_enabled) m_->flush_dirty_draft(slot);
  std::vector<int32_t> all(tokens, tokens + n);
  if (next >= 0) all.push_back(next);
  std::vector<float> row_logits(static_cast<size_t>(m_->cfg.vocab));
  for (size_t i = 0; i < all.size(); ++i) {
    const int32_t tok = all[i];
    m_->forward_single(slot, &tok, 1, m_->slot_pos[slot], m_->opt.num_loops, true, false, false, false);
    if (m_->draft_enabled) {
      m_->forward_single(slot, &tok, 1, m_->draft_slot_pos[slot], 1, false, false, true, false);
      m_->draft_slot_pos[slot] += 1;
    }
    m_->slot_pos[slot] += 1;
    m_->q->memcpy(row_logits.data(), m_->d_logits, row_logits.size() * sizeof(float)).wait();
    on_rows(static_cast<int>(i), 1, row_logits.data());
  }
}

int32_t Model::prefill_pick() {
  int32_t out = 0;
  picks(1, &out);
  return out;
}

void Model::prefill_logits(std::vector<float> &row) {
  row.resize(static_cast<size_t>(m_->cfg.vocab));
  m_->q->memcpy(row.data(), m_->d_logits, row.size() * sizeof(float)).wait();
}

void Model::step(const std::vector<int> &slots, const int32_t *tokens) {
  const int n = static_cast<int>(slots.size());
  if (n <= 0 || n > m_->opt.slots) throw std::runtime_error("dory2::step: invalid slot count");

  bool any_vis = false;
  int max_seq = 0;
  for (int i = 0; i < n; ++i) {
    if (m_->draft_enabled) m_->flush_dirty_draft(slots[i]);
    m_->h_slot_ids[i] = slots[i];
    m_->h_slot_pos[i] = m_->slot_pos[slots[i]];
    m_->h_tokens[i] = tokens[i];
    max_seq = std::max(max_seq, m_->h_slot_pos[i] + 1);
    if (m_->post_vision && m_->post_vision->slot_has_image(slots[i])) any_vis = true;
  }

  const bool graft_on = (m_->graft != nullptr && m_->graft->alpha() != 0.0f && n <= m_->graft->max_rows());
  if (graft_on) {
    m_->graft->begin_step_batch(slots, tokens);
    m_->graft->upload_staged_all(n);
  }

  m_->q->memcpy(m_->d_slot_ids, m_->h_slot_ids, static_cast<size_t>(n) * sizeof(int32_t));
  m_->q->memcpy(m_->d_slot_pos, m_->h_slot_pos, static_cast<size_t>(n) * sizeof(int32_t));
  m_->q->memcpy(m_->d_tokens, m_->h_tokens, static_cast<size_t>(n) * sizeof(int32_t));

  if (m_->profile_stages) m_->prof.reset_timers();

  if (m_->opt.graphs && !any_vis) {
    const auto key = std::make_tuple(n, split_bucket(max_seq), graft_on ? 1 : 0);
    auto it = m_->step_graphs.find(key);
    if (it == m_->step_graphs.end()) {
      sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable> g(
          m_->q->get_context(), m_->q->get_device());
      g.begin_recording(*m_->q);
      m_->forward_batch_body(n, max_seq, graft_on);
      g.end_recording(*m_->q);
      auto exec = std::make_unique<Impl::ExecGraph>(g.finalize());
      it = m_->step_graphs.emplace(key, std::move(exec)).first;
    }
    m_->q->ext_oneapi_graph(*it->second);
  } else {
    m_->forward_batch_body(n, max_seq, graft_on, /*run_lm_head=*/!any_vis);
    if (any_vis) {
      for (int i = 0; i < n; ++i) {
        if (m_->post_vision->slot_has_image(slots[i])) {
          m_->post_vision->apply_post_norm_f(*m_->q, slots[i],
                                             m_->d_norm + static_cast<size_t>(i) * m_->cfg.hidden, 1, m_->cfg.hidden);
        }
      }
      k_dory2_linear_f32(*m_->q, m_->lm_head_w, nullptr, m_->d_norm, m_->d_logits, n);
    }
  }

  if (m_->profile_stages) {
    m_->prof.calls++;
    if (m_->prof.calls == 5 || (m_->prof.calls % 50 == 0)) {
      m_->prof.dump("step", n);
    }
  }

  for (int i = 0; i < n; ++i) {
    m_->slot_pos[slots[i]] += 1;
    if (m_->draft_enabled) {
      m_->run_draft_token_graphed(slots[i], tokens[i], m_->draft_slot_pos[slots[i]], /*log_idx=*/-1, /*compute_logits=*/false);
      m_->draft_slot_pos[slots[i]] += 1;
    }
  }
}

int Model::draft_depth(int sequences) const {
  if (!m_->draft_enabled || sequences != 1) return 0;
  return m_->opt.draft_depth;
}

bool Model::verifies_trees(std::span<const int>, std::span<const int>) const { return false; }

std::vector<int32_t> Model::first_drafts(int slot, int32_t first, int depth, int sequences) {
  std::vector<int32_t> out;
  if (!m_->draft_enabled || sequences != 1 || depth <= 0) return out;
  m_->flush_dirty_draft(slot);

  const int d = std::min(depth, Impl::kMaxSpecDepth);
  const size_t conv_slot_elems = static_cast<size_t>(m_->cfg.gdp_conv_dim()) * (m_->cfg.linear_conv_kernel_dim - 1);
  const size_t ssm_slot_elems = static_cast<size_t>(m_->cfg.linear_num_value_heads) *
                                m_->cfg.linear_value_head_dim * m_->cfg.linear_key_head_dim;

  // Snapshot draft K=1 GDP state in ONE single batched kernel (in case of abort or Copy-Lookup override!)
  k_dory2_copy_gdp_states_batched(*m_->q, m_->d_draft_snap_conv_ptrs, m_->d_draft_conv_ptrs,
                                  m_->d_draft_snap_ssm_ptrs, m_->d_draft_ssm_ptrs,
                                  static_cast<int>(m_->draft_conv_states.size()),
                                  conv_slot_elems, ssm_slot_elems, 0, slot);

  m_->draft_saved_pos[slot] = m_->draft_slot_pos[slot];
  m_->draft_dirty[slot] = true;
  m_->draft_last_tokens[slot].clear();
  m_->draft_last_tokens[slot].reserve(static_cast<size_t>(d));

  const auto dn = m_->draft_noise[slot];
  int32_t cur = first;
  out.reserve(static_cast<size_t>(d));
  for (int i = 0; i < d; ++i) {
    m_->draft_last_tokens[slot].push_back(cur);
    m_->run_draft_token_graphed(slot, cur, m_->draft_slot_pos[slot], /*log_idx=*/i, /*compute_logits=*/true);
    m_->draft_slot_pos[slot] += 1;

    // Coupled Gumbel-Max / greedy argmax on GPU (exact match to BatchEngine sampler!)
    k_dory2_gumbel_argmax(*m_->q, m_->d_logits, m_->cfg.vocab,
                          dn.key, dn.pos + static_cast<uint64_t>(i), dn.inv_t,
                          m_->d_gumbel_part_v, m_->d_gumbel_part_i, m_->d_pick_tok);
    m_->q->memcpy(m_->h_pick_tok, m_->d_pick_tok, sizeof(int32_t)).wait();
    const int32_t nxt = m_->h_pick_tok[0];
    out.push_back(nxt);
    cur = nxt;
  }
  return out;
}

void Model::draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) {
  if (!m_->draft_enabled || slot < 0 || slot >= m_->opt.slots) return;
  m_->draft_noise[slot] = Impl::DraftNoise{key, pos, inv_t};
}

void Model::verify(const std::vector<SpecSeg> &segs) {
  if (!m_->spec_verify_enabled)
    throw std::runtime_error("dory2::verify: requires loop_draft or --copy-lookup 1");
  if (segs.size() != 1) throw std::runtime_error("dory2::verify: single-sequence verify only");
  const auto &seg = segs[0];
  const int rows = seg.rows;
  if (rows <= 0 || rows > Impl::kMaxSpecDepth + 1 || seg.tokens == nullptr) {
    throw std::runtime_error("dory2::verify: bad segment length");
  }
  const bool graft_on = (m_->graft != nullptr && m_->graft->alpha() != 0.0f && rows <= m_->graft->max_rows());
  const bool has_vis = (m_->post_vision != nullptr && m_->post_vision->slot_has_image(seg.slot));
  if (graft_on) {
    std::vector<int> sls = {seg.slot};
    std::vector<int> rws = {rows};
    std::vector<int32_t> htoks(seg.tokens, seg.tokens + rows);
    std::vector<int> parents(static_cast<size_t>(rows));
    for (int i = 0; i < rows; ++i) parents[i] = seg.parent ? seg.parent[i] : (i - 1);
    const int *pptr = parents.data();
    std::vector<const int *> seg_parents = {pptr};
    m_->graft->begin_verify_segments(sls, rws, htoks.data(), seg_parents);
    m_->graft->upload_staged_all(rows);
  }
  m_->last_verify_slot = seg.slot;
  m_->last_verify_pos0 = m_->slot_pos[seg.slot];
  m_->last_verify_rows = rows;
  m_->last_verify_tokens.assign(seg.tokens, seg.tokens + rows);

  const int max_seq = m_->last_verify_pos0 + rows;
  constexpr int kStride = 3 + Impl::kMaxSpecDepth + 1;
  int32_t *hm = m_->h_meta_ring + static_cast<size_t>((m_->meta_ring_cursor++) & (Impl::kMetaRing - 1)) * kStride;
  hm[0] = seg.slot;
  hm[1] = m_->last_verify_pos0;
  hm[2] = 0;
  std::memcpy(hm + 3, seg.tokens, static_cast<size_t>(rows) * sizeof(int32_t));
  m_->q->memcpy(m_->d_single_meta, hm, 3 * sizeof(int32_t));
  m_->q->memcpy(m_->d_tokens, hm + 3, static_cast<size_t>(rows) * sizeof(int32_t));

  if (m_->opt.graphs && !has_vis) {
    const auto key = std::make_tuple(rows, split_bucket(max_seq), graft_on ? 1 : 0);
    auto it = m_->verify_graphs.find(key);
    if (it == m_->verify_graphs.end()) {
      sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable> g(
          m_->q->get_context(), m_->q->get_device());
      g.begin_recording(*m_->q);
      m_->forward_single_dev_body(rows, m_->opt.num_loops, max_seq,
                                  /*compute_logits=*/true, /*all_row_logits=*/true,
                                  /*use_draft_cache=*/false, /*record_log=*/true, graft_on);
      g.end_recording(*m_->q);
      auto exec = std::make_unique<Impl::ExecGraph>(g.finalize());
      it = m_->verify_graphs.emplace(key, std::move(exec)).first;
    }
    m_->q->ext_oneapi_graph(*it->second);
  } else {
    m_->forward_single_dev_body(rows, m_->opt.num_loops, max_seq,
                                /*compute_logits=*/!has_vis, /*all_row_logits=*/true,
                                /*use_draft_cache=*/false, /*record_log=*/true, graft_on);
    if (has_vis) {
      k_dory2_rms_cond_norm(*m_->q, m_->d_state, m_->norm_f, nullptr, nullptr, m_->d_norm, rows, m_->cfg.hidden, m_->cfg.rms_eps);
      m_->post_vision->on_verify_begin(seg.slot);
      m_->post_vision->apply_post_norm_f(*m_->q, seg.slot, m_->d_norm, rows, m_->cfg.hidden);
      k_dory2_linear_f32(*m_->q, m_->lm_head_w, nullptr, m_->d_norm, m_->d_logits, rows);
    }
  }
}

std::vector<std::vector<int32_t>> Model::accept(const std::vector<SpecAccept> &a) {
  std::vector<std::vector<int32_t>> next_drafts(a.size());
  if (!m_->spec_verify_enabled || a.size() != 1 || m_->last_verify_slot < 0) return next_drafts;
  const size_t conv_slot_elems = static_cast<size_t>(m_->cfg.gdp_conv_dim()) * (m_->cfg.linear_conv_kernel_dim - 1);
  const size_t ssm_slot_elems = static_cast<size_t>(m_->cfg.linear_num_value_heads) *
                                m_->cfg.linear_value_head_dim * m_->cfg.linear_key_head_dim;

  const int slot = m_->last_verify_slot;
  const int keep = std::clamp(a[0].n, 0, m_->last_verify_rows);
  if (m_->post_vision && m_->post_vision->slot_has_image(slot)) m_->post_vision->on_verify_accept(slot, keep);
  if (keep <= 0) return next_drafts;

  // 1. Commit exact [keep - 1] post-token main GDP states in ONE batched kernel launch!
  k_dory2_copy_gdp_states_batched(*m_->q, m_->d_main_conv_ptrs, m_->d_main_spec_conv_ptrs,
                                  m_->d_main_ssm_ptrs, m_->d_main_spec_ssm_ptrs,
                                  m_->n_gdp_states, conv_slot_elems, ssm_slot_elems, slot, keep - 1);
  m_->slot_pos[slot] = m_->last_verify_pos0 + keep;
  if (m_->graft && m_->graft->alpha() != 0.0f) m_->graft->commit_verify(slot, keep - 1);

  // 2. Zero-recompute K=1 draft cache commit:
  //    Reuse exact draft_spec_logs[matched - 1] for all tokens already processed by first_drafts()!
  if (m_->draft_enabled) {
    int matched = 0;
    if (m_->draft_dirty[slot] && m_->draft_saved_pos[slot] == m_->last_verify_pos0) {
      const auto &dlast = m_->draft_last_tokens[slot];
      const int max_m = std::min(keep, static_cast<int>(dlast.size()));
      while (matched < max_m && dlast[static_cast<size_t>(matched)] == m_->last_verify_tokens[static_cast<size_t>(matched)]) {
        ++matched;
      }
    }
    if (matched > 0) {
      // Commit draft_spec_logs[matched - 1] in ONE single batched kernel!
      // (If matched == dlast.size(), draft_conv/ssm_states[slot] already holds step matched-1, skip copy!)
      if (matched < static_cast<int>(m_->draft_last_tokens[slot].size())) {
        k_dory2_copy_gdp_states_batched(*m_->q, m_->d_draft_conv_ptrs, m_->d_draft_spec_conv_ptrs,
                                        m_->d_draft_ssm_ptrs, m_->d_draft_spec_ssm_ptrs,
                                        static_cast<int>(m_->draft_conv_states.size()),
                                        conv_slot_elems, ssm_slot_elems, slot, matched - 1);
      }
      m_->draft_slot_pos[slot] = m_->last_verify_pos0 + matched;
      m_->draft_dirty[slot] = false;
      m_->draft_last_tokens[slot].clear();
    } else {
      m_->flush_dirty_draft(slot);
    }
    // Advance only the remaining (keep - matched) tokens (0 tokens normally, 1 graphed token if all d drafts accepted!)
    for (int i = matched; i < keep; ++i) {
      m_->run_draft_token_graphed(slot, m_->last_verify_tokens[static_cast<size_t>(i)],
                                  m_->draft_slot_pos[slot], /*log_idx=*/-1, /*compute_logits=*/false);
      m_->draft_slot_pos[slot] += 1;
    }
    // Note: core::BatchEngine always invokes draft_sampling(slot, key, pos, inv_t) right before accept().
    if (a[0].depth > 0 && a[0].next != nullptr) {
      next_drafts[0] = first_drafts(slot, a[0].next[keep - 1], a[0].depth, 1);
    }
  }
  return next_drafts;
}

void Model::picks(int n, int32_t *out) {
  std::vector<GpuSampleReq> reqs(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) reqs[i].temperature = 0.0f;
  if (!sample_gpu(n, reqs.data(), out)) {
    std::vector<float> buf;
    logits(n, buf);
    const int V = m_->cfg.vocab;
    for (int r = 0; r < n; ++r) {
      const float *row = buf.data() + static_cast<size_t>(r) * V;
      int best = 0;
      for (int j = 1; j < V; ++j) if (row[j] > row[best]) best = j;
      out[r] = best;
    }
  }
}

void Model::logits(int n, std::vector<float> &out) {
  out.resize(static_cast<size_t>(n) * m_->cfg.vocab);
  m_->q->memcpy(out.data(), m_->d_logits, out.size() * sizeof(float)).wait();
}

bool Model::device_sample() const { return true; }

bool Model::sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) {
  std::vector<const float *> shards = {m_->d_logits};
  return m_->sampler.sample(shards, m_->cfg.vocab, rows, reqs, nullptr, nullptr, out);
}

// ---- Prefix Cache (C12) ---------------------------------------------------------------------------------------------

int Model::snap_capacity() const { return Impl::kSnapCapacity; }

int Model::snap_save(int slot) {
  if (slot < 0 || slot >= m_->opt.slots) return -1;
  int id = -1;
  for (int i = 0; i < Impl::kSnapCapacity; ++i) {
    if (!m_->snaps[static_cast<size_t>(i)].used) {
      id = i;
      break;
    }
  }
  if (id < 0) return -1;
  if (m_->draft_enabled) m_->flush_dirty_draft(slot);

  auto &sn = m_->snaps[static_cast<size_t>(id)];
  sn.pos = m_->slot_pos[static_cast<size_t>(slot)];
  const size_t conv_slot_elems = static_cast<size_t>(m_->cfg.gdp_conv_dim()) * (m_->cfg.linear_conv_kernel_dim - 1);
  const size_t ssm_slot_elems = static_cast<size_t>(m_->cfg.linear_num_value_heads) *
                                m_->cfg.linear_value_head_dim * m_->cfg.linear_key_head_dim;
  sn.main_conv.resize(static_cast<size_t>(m_->n_gdp_states) * conv_slot_elems);
  sn.main_ssm.resize(static_cast<size_t>(m_->n_gdp_states) * ssm_slot_elems);
  for (int i = 0; i < m_->n_gdp_states; ++i) {
    m_->q->memcpy(sn.main_conv.data() + static_cast<size_t>(i) * conv_slot_elems,
                  m_->gdp_conv_states[i] + static_cast<size_t>(slot) * conv_slot_elems,
                  conv_slot_elems * sizeof(bf16));
    m_->q->memcpy(sn.main_ssm.data() + static_cast<size_t>(i) * ssm_slot_elems,
                  m_->gdp_ssm_states[i] + static_cast<size_t>(slot) * ssm_slot_elems,
                  ssm_slot_elems * sizeof(float));
  }
  sn.has_draft = m_->draft_enabled;
  if (m_->draft_enabled) {
    sn.draft_pos = m_->draft_slot_pos[static_cast<size_t>(slot)];
    const size_t dg = m_->draft_conv_states.size();
    sn.draft_conv.resize(dg * conv_slot_elems);
    sn.draft_ssm.resize(dg * ssm_slot_elems);
    for (size_t i = 0; i < dg; ++i) {
      m_->q->memcpy(sn.draft_conv.data() + i * conv_slot_elems,
                    m_->draft_conv_states[i] + static_cast<size_t>(slot) * conv_slot_elems,
                    conv_slot_elems * sizeof(bf16));
      m_->q->memcpy(sn.draft_ssm.data() + i * ssm_slot_elems,
                    m_->draft_ssm_states[i] + static_cast<size_t>(slot) * ssm_slot_elems,
                    ssm_slot_elems * sizeof(float));
    }
  } else {
    sn.draft_pos = 0;
    sn.draft_conv.clear();
    sn.draft_ssm.clear();
  }
  m_->q->wait();
  if (m_->graft) m_->graft->snap_save(slot, id);
  sn.used = true;
  return id;
}

void Model::snap_restore(int slot, int id) {
  if (slot < 0 || slot >= m_->opt.slots || id < 0 || id >= Impl::kSnapCapacity) return;
  const auto &sn = m_->snaps[static_cast<size_t>(id)];
  if (!sn.used) return;
  const size_t conv_slot_elems = static_cast<size_t>(m_->cfg.gdp_conv_dim()) * (m_->cfg.linear_conv_kernel_dim - 1);
  const size_t ssm_slot_elems = static_cast<size_t>(m_->cfg.linear_num_value_heads) *
                                m_->cfg.linear_value_head_dim * m_->cfg.linear_key_head_dim;
  m_->slot_pos[static_cast<size_t>(slot)] = sn.pos;
  for (int i = 0; i < m_->n_gdp_states; ++i) {
    m_->q->memcpy(m_->gdp_conv_states[i] + static_cast<size_t>(slot) * conv_slot_elems,
                  sn.main_conv.data() + static_cast<size_t>(i) * conv_slot_elems,
                  conv_slot_elems * sizeof(bf16));
    m_->q->memcpy(m_->gdp_ssm_states[i] + static_cast<size_t>(slot) * ssm_slot_elems,
                  sn.main_ssm.data() + static_cast<size_t>(i) * ssm_slot_elems,
                  ssm_slot_elems * sizeof(float));
  }
  if (m_->draft_enabled && sn.has_draft) {
    m_->draft_slot_pos[static_cast<size_t>(slot)] = sn.draft_pos;
    m_->draft_dirty[static_cast<size_t>(slot)] = false;
    m_->draft_last_tokens[static_cast<size_t>(slot)].clear();
    const size_t dg = m_->draft_conv_states.size();
    for (size_t i = 0; i < dg; ++i) {
      m_->q->memcpy(m_->draft_conv_states[i] + static_cast<size_t>(slot) * conv_slot_elems,
                    sn.draft_conv.data() + i * conv_slot_elems,
                    conv_slot_elems * sizeof(bf16));
      m_->q->memcpy(m_->draft_ssm_states[i] + static_cast<size_t>(slot) * ssm_slot_elems,
                    sn.draft_ssm.data() + i * ssm_slot_elems,
                    ssm_slot_elems * sizeof(float));
    }
  }
  m_->q->wait();
  if (m_->graft) m_->graft->snap_restore(slot, id);
  if (m_->post_vision) m_->post_vision->on_slot_reset(slot);
}

void Model::snap_fork(int dst, int src, int id) {
  if (dst < 0 || dst >= m_->opt.slots || src < 0 || src >= m_->opt.slots ||
      id < 0 || id >= Impl::kSnapCapacity) return;
  const auto &sn = m_->snaps[static_cast<size_t>(id)];
  if (!sn.used) return;
  const int pos = std::clamp(sn.pos, 0, m_->opt.max_ctx);
  if (dst != src && pos > 0) {
    const size_t code_b = (m_->opt.kv_bytes == 1) ? 64u : 128u;
    const size_t scale_e = (m_->opt.kv_bytes == 1) ? 8u : 1u;
    const size_t max_vecs = static_cast<size_t>(m_->opt.max_ctx) * static_cast<size_t>(m_->cfg.num_key_value_heads);
    const size_t copy_vecs = static_cast<size_t>(pos) * static_cast<size_t>(m_->cfg.num_key_value_heads);
    const size_t dst_v = static_cast<size_t>(dst) * max_vecs;
    const size_t src_v = static_cast<size_t>(src) * max_vecs;
    auto copy_kv_list = [&](const std::vector<GpuKvLayer> &layers_v, size_t nvecs) {
      for (const auto &kv : layers_v) {
        m_->q->memcpy(kv.k_codes + dst_v * code_b, kv.k_codes + src_v * code_b, nvecs * code_b);
        m_->q->memcpy(kv.k_scales + dst_v * scale_e, kv.k_scales + src_v * scale_e, nvecs * scale_e * sizeof(sycl::half));
        m_->q->memcpy(kv.v_codes + dst_v * code_b, kv.v_codes + src_v * code_b, nvecs * code_b);
        m_->q->memcpy(kv.v_scales + dst_v * scale_e, kv.v_scales + src_v * scale_e, nvecs * scale_e * sizeof(sycl::half));
      }
    };
    copy_kv_list(m_->kv_layers, copy_vecs);
    if (m_->draft_enabled && sn.has_draft && sn.draft_pos > 0) {
      const int dpos = std::clamp(sn.draft_pos, 0, m_->opt.max_ctx);
      copy_kv_list(m_->draft_kv_layers, static_cast<size_t>(dpos) * static_cast<size_t>(m_->cfg.num_key_value_heads));
    }
  }
  snap_restore(dst, id);
  if (m_->graft && dst != src) m_->graft->snap_fork(dst, id);
}

void Model::snap_free(int id) {
  if (id < 0 || id >= Impl::kSnapCapacity) return;
  auto &sn = m_->snaps[static_cast<size_t>(id)];
  sn.used = false;
  sn.main_conv.clear();
  sn.main_conv.shrink_to_fit();
  sn.main_ssm.clear();
  sn.main_ssm.shrink_to_fit();
  sn.draft_conv.clear();
  sn.draft_conv.shrink_to_fit();
  sn.draft_ssm.clear();
  sn.draft_ssm.shrink_to_fit();
  if (m_->graft) m_->graft->snap_free(id);
}

bool Model::snap_live(int slot) const {
  return slot >= 0 && slot < m_->opt.slots && m_->slot_pos[static_cast<size_t>(slot)] > 0;
}

void Model::resume(int slot) {
  if (slot < 0 || slot >= m_->opt.slots) return;
  if (m_->draft_enabled) m_->flush_dirty_draft(slot);
}

void Model::kv_trim(int slot, int64_t tokens) {
  if (slot < 0 || slot >= m_->opt.slots) return;
  const int t = static_cast<int>(std::clamp<int64_t>(tokens, 0, m_->opt.max_ctx));
  if (m_->slot_pos[static_cast<size_t>(slot)] > t) m_->slot_pos[static_cast<size_t>(slot)] = t;
  if (m_->draft_enabled && m_->draft_slot_pos[static_cast<size_t>(slot)] > t) {
    m_->draft_slot_pos[static_cast<size_t>(slot)] = t;
    m_->draft_dirty[static_cast<size_t>(slot)] = false;
    m_->draft_last_tokens[static_cast<size_t>(slot)].clear();
  }
}

int64_t Model::kv_held_tokens(int slot) const {
  if (slot < 0 || slot >= m_->opt.slots) return 0;
  return static_cast<int64_t>(m_->slot_pos[static_cast<size_t>(slot)]);
}

// ---- PR #82 Tier-2 KV Spill (--kv-spill-dir ram | /nvme/path, C12) --------------------------------------------------

bool Model::spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) {
  if (dir.empty()) {
    if (err) *err = "empty spill directory";
    return false;
  }
  spill_clear();
  m_->spill_.close();
  m_->spill_enabled = false;
  m_->spill_ram_mode = false;
  m_->ram_evictions = 0;
  if (Impl::is_ram_spill_dir(dir)) {
    m_->ram_cap = (cap_bytes > 0) ? cap_bytes : Impl::auto_ram_cap_bytes();
    m_->spill_ram_mode = true;
    m_->spill_enabled = true;
    return true;
  }
  if (!m_->spill_.open(dir, cap_bytes, err)) return false;
  m_->spill_ram_mode = false;
  m_->spill_enabled = true;
  return true;
}

bool Model::spill_on() const { return m_->spill_enabled; }
bool Model::spill_ephemeral() const { return m_->spill_enabled && m_->spill_ram_mode; }
uint64_t Model::spill_model_tag() const { return m_->spill_tag; }

uint64_t Model::spill_cap_bytes() const {
  if (!m_->spill_enabled) return 0;
  return m_->spill_ram_mode ? m_->ram_cap : m_->spill_.cap_bytes();
}

size_t Model::spill_record_bytes(int64_t tokens) const {
  const size_t t = static_cast<size_t>(std::max<int64_t>(0, std::min<int64_t>(tokens, m_->opt.max_ctx)));
  const int tot_layers = static_cast<int>(m_->kv_layers.size()) +
                         (m_->draft_enabled ? static_cast<int>(m_->draft_kv_layers.size()) : 0);
  return t * m_->cfg.kv_bytes_per_tok_slot(tot_layers, m_->opt.kv_bytes);
}

void Model::spill_clear() {
  if (m_->spill_ram_mode) {
    m_->ram_recs.clear();
    m_->ram_order.clear();
    m_->ram_bytes = 0;
    return;
  }
  if (m_->spill_.is_open()) {
    for (uint64_t k : m_->spill_.keys()) m_->spill_.erase(k);
  }
}

uint64_t Model::snap_spill(int slot, int id) {
  if (!m_->spill_enabled || slot < 0 || slot >= m_->opt.slots || id < 0 || id >= Impl::kSnapCapacity) return 0;
  const auto &sn = m_->snaps[static_cast<size_t>(id)];
  if (!sn.used) return 0;

  const uint64_t hdr[7] = {
      static_cast<uint64_t>(static_cast<int64_t>(sn.pos)),
      static_cast<uint64_t>(sn.main_conv.size()),
      static_cast<uint64_t>(sn.main_ssm.size()),
      static_cast<uint64_t>(sn.has_draft ? 1 : 0),
      static_cast<uint64_t>(static_cast<int64_t>(sn.draft_pos)),
      static_cast<uint64_t>(sn.draft_conv.size()),
      static_cast<uint64_t>(sn.draft_ssm.size())};
  const size_t total = sizeof(hdr) +
                       sn.main_conv.size() * sizeof(bf16) + sn.main_ssm.size() * sizeof(float) +
                       sn.draft_conv.size() * sizeof(bf16) + sn.draft_ssm.size() * sizeof(float);
  std::vector<uint8_t> buf(total);
  size_t off = 0;
  auto put = [&](const void *src, size_t n) {
    if (n > 0) { std::memcpy(buf.data() + off, src, n); off += n; }
  };
  put(hdr, sizeof(hdr));
  put(sn.main_conv.data(), sn.main_conv.size() * sizeof(bf16));
  put(sn.main_ssm.data(), sn.main_ssm.size() * sizeof(float));
  put(sn.draft_conv.data(), sn.draft_conv.size() * sizeof(bf16));
  put(sn.draft_ssm.data(), sn.draft_ssm.size() * sizeof(float));

  model::KvSpill::Meta meta;
  meta.kind = model::KvSpill::kSnapshot;
  meta.slot = slot;
  meta.pos = sn.pos;
  meta.aux[0] = static_cast<int64_t>(m_->opt.kv_bytes);
  meta.aux[1] = static_cast<int64_t>(m_->opt.num_loops);
  meta.aux[2] = static_cast<int64_t>(model::KvSpill::kLayoutVersion);
  meta.aux[3] = static_cast<int64_t>(m_->spill_tag);
  meta.bytes = total;

  if (m_->spill_ram_mode) {
    if (m_->ram_cap > 0 && total > m_->ram_cap) return 0;
    while (m_->ram_cap > 0 && m_->ram_bytes + total > m_->ram_cap && !m_->ram_order.empty()) {
      const uint64_t evk = m_->ram_order.front();
      m_->ram_order.pop_front();
      auto it = m_->ram_recs.find(evk);
      if (it != m_->ram_recs.end()) {
        m_->ram_bytes -= it->second.bytes.size();
        m_->ram_recs.erase(it);
        ++m_->ram_evictions;
      }
    }
    meta.key = ++m_->ram_next_key;
    m_->ram_bytes += total;
    m_->ram_order.push_back(meta.key);
    m_->ram_recs.emplace(meta.key, Impl::RamSpillRec{meta, std::move(buf)});
    return meta.key;
  }

  meta.key = m_->spill_.next_key();
  std::string err;
  if (!m_->spill_.save(meta, buf.data(), buf.size(), &err)) return 0;
  return meta.key;
}

uint64_t Model::kv_spill(int slot, int64_t tokens) {
  if (!m_->spill_enabled || slot < 0 || slot >= m_->opt.slots) return 0;
  const int pos = static_cast<int>(std::clamp<int64_t>(tokens, 0, m_->opt.max_ctx));
  if (pos <= 0) return 0;
  const size_t total = spill_record_bytes(pos);
  std::vector<uint8_t> buf(total);
  size_t off = 0;

  const size_t code_b = (m_->opt.kv_bytes == 1) ? 64u : 128u;
  const size_t scale_e = (m_->opt.kv_bytes == 1) ? 8u : 1u;
  const size_t max_vecs = static_cast<size_t>(m_->opt.max_ctx) * static_cast<size_t>(m_->cfg.num_key_value_heads);
  const size_t copy_vecs = static_cast<size_t>(pos) * static_cast<size_t>(m_->cfg.num_key_value_heads);
  const size_t slot_v = static_cast<size_t>(slot) * max_vecs;
  auto dump_kv = [&](const std::vector<GpuKvLayer> &layers_v) {
    for (const auto &kv : layers_v) {
      const size_t cb = copy_vecs * code_b;
      const size_t sb = copy_vecs * scale_e * sizeof(sycl::half);
      m_->q->memcpy(buf.data() + off, kv.k_codes + slot_v * code_b, cb); off += cb;
      m_->q->memcpy(buf.data() + off, kv.k_scales + slot_v * scale_e, sb); off += sb;
      m_->q->memcpy(buf.data() + off, kv.v_codes + slot_v * code_b, cb); off += cb;
      m_->q->memcpy(buf.data() + off, kv.v_scales + slot_v * scale_e, sb); off += sb;
    }
  };
  dump_kv(m_->kv_layers);
  if (m_->draft_enabled) dump_kv(m_->draft_kv_layers);
  m_->q->wait();

  model::KvSpill::Meta meta;
  meta.kind = model::KvSpill::kSlotKv;
  meta.slot = slot;
  meta.pos = pos;
  meta.aux[0] = static_cast<int64_t>(m_->opt.kv_bytes);
  meta.aux[1] = static_cast<int64_t>(m_->opt.num_loops);
  meta.aux[2] = static_cast<int64_t>(model::KvSpill::kLayoutVersion);
  meta.aux[3] = static_cast<int64_t>(m_->spill_tag);
  meta.bytes = total;

  if (m_->spill_ram_mode) {
    if (m_->ram_cap > 0 && total > m_->ram_cap) return 0;
    while (m_->ram_cap > 0 && m_->ram_bytes + total > m_->ram_cap && !m_->ram_order.empty()) {
      const uint64_t evk = m_->ram_order.front();
      m_->ram_order.pop_front();
      auto it = m_->ram_recs.find(evk);
      if (it != m_->ram_recs.end()) {
        m_->ram_bytes -= it->second.bytes.size();
        m_->ram_recs.erase(it);
        ++m_->ram_evictions;
      }
    }
    meta.key = ++m_->ram_next_key;
    m_->ram_bytes += total;
    m_->ram_order.push_back(meta.key);
    m_->ram_recs.emplace(meta.key, Impl::RamSpillRec{meta, std::move(buf)});
    return meta.key;
  }

  meta.key = m_->spill_.next_key();
  std::string err;
  if (!m_->spill_.save(meta, buf.data(), buf.size(), &err)) return 0;
  return meta.key;
}

bool Model::kv_restore(int slot, uint64_t key, int64_t tokens) {
  if (!m_->spill_enabled || slot < 0 || slot >= m_->opt.slots || key == 0) return false;
  model::KvSpill::Meta meta;
  std::vector<uint8_t> buf;
  if (m_->spill_ram_mode) {
    auto it = m_->ram_recs.find(key);
    if (it == m_->ram_recs.end()) return false;
    meta = it->second.meta;
    buf = it->second.bytes;
  } else {
    std::string err;
    model::KvSpill::In in;
    if (!in.open(m_->spill_, key, &meta, &err)) return false;
    buf.resize(static_cast<size_t>(meta.bytes));
    size_t got = 0;
    while (got < buf.size()) {
      const size_t n = in.read(buf.data() + got, buf.size() - got);
      if (n == 0) break;
      got += n;
    }
    if (got != buf.size() || !in.finish(&err)) return false;
  }
  if (meta.kind != model::KvSpill::kSlotKv ||
      meta.aux[0] != static_cast<int64_t>(m_->opt.kv_bytes) ||
      meta.aux[1] != static_cast<int64_t>(m_->opt.num_loops) ||
      meta.aux[2] != static_cast<int64_t>(model::KvSpill::kLayoutVersion) ||
      meta.aux[3] != static_cast<int64_t>(m_->spill_tag)) {
    return false;
  }
  const int pos = static_cast<int>(meta.pos);
  if (pos <= 0 || pos > m_->opt.max_ctx || (tokens > 0 && tokens > pos)) return false;
  if (buf.size() != spill_record_bytes(pos)) return false;

  const size_t code_b = (m_->opt.kv_bytes == 1) ? 64u : 128u;
  const size_t scale_e = (m_->opt.kv_bytes == 1) ? 8u : 1u;
  const size_t max_vecs = static_cast<size_t>(m_->opt.max_ctx) * static_cast<size_t>(m_->cfg.num_key_value_heads);
  const size_t copy_vecs = static_cast<size_t>(pos) * static_cast<size_t>(m_->cfg.num_key_value_heads);
  const size_t slot_v = static_cast<size_t>(slot) * max_vecs;
  size_t off = 0;
  auto load_kv = [&](const std::vector<GpuKvLayer> &layers_v) {
    for (const auto &kv : layers_v) {
      const size_t cb = copy_vecs * code_b;
      const size_t sb = copy_vecs * scale_e * sizeof(sycl::half);
      m_->q->memcpy(kv.k_codes + slot_v * code_b, buf.data() + off, cb); off += cb;
      m_->q->memcpy(kv.k_scales + slot_v * scale_e, buf.data() + off, sb); off += sb;
      m_->q->memcpy(kv.v_codes + slot_v * code_b, buf.data() + off, cb); off += cb;
      m_->q->memcpy(kv.v_scales + slot_v * scale_e, buf.data() + off, sb); off += sb;
    }
  };
  load_kv(m_->kv_layers);
  if (m_->draft_enabled) load_kv(m_->draft_kv_layers);
  m_->q->wait();
  return true;
}

bool Model::snap_restore_disk(int slot, uint64_t key) {
  if (!m_->spill_enabled || slot < 0 || slot >= m_->opt.slots || key == 0) return false;
  model::KvSpill::Meta meta;
  std::vector<uint8_t> buf;
  if (m_->spill_ram_mode) {
    auto it = m_->ram_recs.find(key);
    if (it == m_->ram_recs.end()) return false;
    meta = it->second.meta;
    buf = it->second.bytes;
  } else {
    std::string err;
    model::KvSpill::In in;
    if (!in.open(m_->spill_, key, &meta, &err)) return false;
    buf.resize(static_cast<size_t>(meta.bytes));
    size_t got = 0;
    while (got < buf.size()) {
      const size_t n = in.read(buf.data() + got, buf.size() - got);
      if (n == 0) break;
      got += n;
    }
    if (got != buf.size() || !in.finish(&err)) return false;
  }
  if (meta.kind != model::KvSpill::kSnapshot ||
      meta.aux[0] != static_cast<int64_t>(m_->opt.kv_bytes) ||
      meta.aux[1] != static_cast<int64_t>(m_->opt.num_loops) ||
      meta.aux[2] != static_cast<int64_t>(model::KvSpill::kLayoutVersion) ||
      meta.aux[3] != static_cast<int64_t>(m_->spill_tag) ||
      buf.size() < 7u * sizeof(uint64_t)) {
    return false;
  }
  uint64_t hdr[7];
  std::memcpy(hdr, buf.data(), sizeof(hdr));
  const int pos = static_cast<int>(static_cast<int64_t>(hdr[0]));
  const size_t n_mc = static_cast<size_t>(hdr[1]);
  const size_t n_ms = static_cast<size_t>(hdr[2]);
  const bool has_dr = (hdr[3] != 0);
  const int dpos = static_cast<int>(static_cast<int64_t>(hdr[4]));
  const size_t n_dc = static_cast<size_t>(hdr[5]);
  const size_t n_ds = static_cast<size_t>(hdr[6]);
  if (pos < 0 || pos > m_->opt.max_ctx) return false;

  const size_t conv_slot_elems = static_cast<size_t>(m_->cfg.gdp_conv_dim()) * (m_->cfg.linear_conv_kernel_dim - 1);
  const size_t ssm_slot_elems = static_cast<size_t>(m_->cfg.linear_num_value_heads) *
                                m_->cfg.linear_value_head_dim * m_->cfg.linear_key_head_dim;
  if (n_mc != static_cast<size_t>(m_->n_gdp_states) * conv_slot_elems ||
      n_ms != static_cast<size_t>(m_->n_gdp_states) * ssm_slot_elems) {
    return false;
  }
  if (m_->draft_enabled && (!has_dr || dpos < 0 || dpos > m_->opt.max_ctx ||
                            n_dc != m_->draft_conv_states.size() * conv_slot_elems ||
                            n_ds != m_->draft_ssm_states.size() * ssm_slot_elems)) {
    return false;
  }
  const size_t expect = sizeof(hdr) + n_mc * sizeof(bf16) + n_ms * sizeof(float) +
                        n_dc * sizeof(bf16) + n_ds * sizeof(float);
  if (buf.size() != expect) return false;

  const size_t conv_slot_bytes = conv_slot_elems * sizeof(bf16);
  const size_t ssm_slot_bytes = ssm_slot_elems * sizeof(float);
  const uint8_t *ptr = buf.data() + sizeof(hdr);
  const uint8_t *mc_ptr = ptr; ptr += n_mc * sizeof(bf16);
  const uint8_t *ms_ptr = ptr; ptr += n_ms * sizeof(float);
  const uint8_t *dc_ptr = ptr; ptr += n_dc * sizeof(bf16);
  const uint8_t *ds_ptr = ptr;

  m_->slot_pos[static_cast<size_t>(slot)] = pos;
  for (int i = 0; i < m_->n_gdp_states; ++i) {
    m_->q->memcpy(m_->gdp_conv_states[i] + static_cast<size_t>(slot) * conv_slot_elems,
                  mc_ptr + static_cast<size_t>(i) * conv_slot_bytes, conv_slot_bytes);
    m_->q->memcpy(m_->gdp_ssm_states[i] + static_cast<size_t>(slot) * ssm_slot_elems,
                  ms_ptr + static_cast<size_t>(i) * ssm_slot_bytes, ssm_slot_bytes);
  }
  if (m_->draft_enabled) {
    m_->draft_slot_pos[static_cast<size_t>(slot)] = dpos;
    m_->draft_dirty[static_cast<size_t>(slot)] = false;
    m_->draft_last_tokens[static_cast<size_t>(slot)].clear();
    for (size_t i = 0; i < m_->draft_conv_states.size(); ++i) {
      m_->q->memcpy(m_->draft_conv_states[i] + static_cast<size_t>(slot) * conv_slot_elems,
                    dc_ptr + i * conv_slot_bytes, conv_slot_bytes);
      m_->q->memcpy(m_->draft_ssm_states[i] + static_cast<size_t>(slot) * ssm_slot_elems,
                    ds_ptr + i * ssm_slot_bytes, ssm_slot_bytes);
    }
  }
  m_->q->wait();
  if (m_->graft) m_->graft->reset_slot(slot);
  if (m_->post_vision) m_->post_vision->on_slot_reset(slot);
  return true;
}

void Model::spill_drop(uint64_t kv_key, uint64_t snap_key) {
  auto drop_one = [&](uint64_t k) {
    if (k == 0) return;
    if (m_->spill_ram_mode) {
      auto it = m_->ram_recs.find(k);
      if (it != m_->ram_recs.end()) {
        m_->ram_bytes -= it->second.bytes.size();
        m_->ram_recs.erase(it);
      }
    } else if (m_->spill_.is_open()) {
      m_->spill_.erase(k);
    }
  };
  drop_one(kv_key);
  drop_one(snap_key);
}

bool Model::spill_has(uint64_t key) const {
  if (!m_->spill_enabled || key == 0) return false;
  if (m_->spill_ram_mode) return m_->ram_recs.find(key) != m_->ram_recs.end();
  return m_->spill_.has(key);
}

uint64_t Model::spill_disk_bytes() const {
  if (!m_->spill_enabled) return 0;
  return m_->spill_ram_mode ? m_->ram_bytes : m_->spill_.stats().bytes;
}

uint64_t Model::spill_evictions() const {
  if (!m_->spill_enabled) return 0;
  return m_->spill_ram_mode ? m_->ram_evictions : m_->spill_.stats().evictions;
}

}  // namespace xenithium::arch::dory2
