// Native SYCL/ESIMD runtime for B-Line Cascade 3 (nvidia/Nemotron-Labs-Cascade-3-30B-A3B).
// Wave-2 production engine:
//   - TP1 & TP2 via Level-Zero Fabric (sharded Mamba-2/GQA/shared/lm_head + EP2 MoE)
//   - NVFP4 VNNI-2 + SOA-16 BF16-XOR IQ3_S / IQ2_S / IQ2_XXS mixed per-layer MoE
//   - ESIMD XMX dpas<8,8> Pure-NoPE GQA-16 Tiled FlashAttention (XEN_CASCADE3_FA_XMX)
//   - Shared TpGpuSampler (256-bin 1-DMA fast path + exact CPU fallback + coupled Gumbel-max)
//   - TP2 INT8-g32 decode/rows mailbox (XEN_CASCADE3_WIRE_I8) + PairSplit DMA prefill AllReduce
//   - Native DBlaze-Cascade-3 (DFlash2DraftModel) speculative decoding + bit-exact Mamba-2 rollback
//   - Native Layer-1 DeepSeek Engram Graft (d_model=2688, insertion_layer=1, graph-capturable)

#include "xenithium/arch/nemotron_h/model.hpp"
#include "xenithium/arch/nemotron_h/vision_bridge.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "attn_kernels.hpp"
#include "mamba2_kernels.hpp"
#include "moe_kernels.hpp"
#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/common/gpu_sample.hpp"
#include "xenithium/arch/common/lm_mat.hpp"
#include "xenithium/engram_graft/graft_layer.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/kv_spill.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::nemotron_h {

namespace {

struct SafeFile {
  int fd = -1;
  uint8_t *base = nullptr;
  size_t size = 0;
  struct Ten {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t *ptr = nullptr;
    size_t nbytes = 0;
  };
  std::unordered_map<std::string, Ten> map;

  explicit SafeFile(const std::string &path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("nemotron_h: cannot open " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
      ::close(fd);
      throw std::runtime_error("nemotron_h: bad file " + path);
    }
    size = static_cast<size_t>(st.st_size);
    void *m = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
      ::close(fd);
      throw std::runtime_error("nemotron_h: mmap failed " + path);
    }
    base = static_cast<uint8_t *>(m);
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    if (hlen == 0 || 8 + hlen > size) {
      ::munmap(base, size);
      ::close(fd);
      throw std::runtime_error("nemotron_h: bad header in " + path);
    }
    const std::string hstr(reinterpret_cast<const char *>(base + 8), static_cast<size_t>(hlen));
    json::Value root;
    std::string err;
    if (!json::parse(hstr, root, &err) || !root.is_object()) {
      ::munmap(base, size);
      ::close(fd);
      throw std::runtime_error("nemotron_h: json parse " + path + ": " + err);
    }
    const size_t data_off = static_cast<size_t>(8 + hlen);
    for (const auto &kv : root.obj) {
      if (kv.first == "__metadata__" || !kv.second.is_object()) continue;
      const std::string *dt = kv.second.get_string("dtype");
      const json::Value *sh = kv.second.get_array("shape");
      const json::Value *offs = kv.second.get_array("data_offsets");
      if (!dt || !sh || !offs || offs->arr.size() != 2) continue;
      if (offs->arr[0].num < 0.0 || offs->arr[1].num < 0.0 || data_off > size) {
        ::munmap(base, size);
        ::close(fd);
        throw std::runtime_error("nemotron_h: negative tensor offset: " + kv.first);
      }
      const uint64_t s = static_cast<uint64_t>(offs->arr[0].num);
      const uint64_t e = static_cast<uint64_t>(offs->arr[1].num);
      if (e < s || e > static_cast<uint64_t>(size - data_off)) {
        ::munmap(base, size);
        ::close(fd);
        throw std::runtime_error("nemotron_h: tensor offset out of bounds: " + kv.first);
      }
      Ten t;
      t.dtype = *dt;
      for (const auto &d : sh->arr) t.shape.push_back(static_cast<int64_t>(d.num));
      t.ptr = base + data_off + s;
      t.nbytes = static_cast<size_t>(e - s);
      map.emplace(kv.first, std::move(t));
    }
  }
  ~SafeFile() {
    if (base) ::munmap(base, size);
    if (fd >= 0) ::close(fd);
  }
  bool has(const std::string &k) const { return map.find(k) != map.end(); }
  const Ten &at(const std::string &k) const {
    auto it = map.find(k);
    if (it == map.end()) throw std::runtime_error("nemotron_h: missing tensor " + k);
    return it->second;
  }
};

inline float fp16_host(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (uint32_t(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, 4);
  return f;
}

void decode_q8_0_to_bf16(const uint8_t *raw, int rows, int cols, std::vector<uint16_t> &out) {
  const int nb = cols / 32;
  const size_t rb = static_cast<size_t>(nb) * 34;
  out.resize(static_cast<size_t>(rows) * cols);
  #pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    const uint8_t *rp = raw + static_cast<size_t>(r) * rb;
    uint16_t *dp = out.data() + static_cast<size_t>(r) * cols;
    for (int b = 0; b < nb; ++b) {
      const uint8_t *bp = rp + b * 34;
      const uint16_t db = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
      const float d = fp16_host(db);
      const int8_t *qs = reinterpret_cast<const int8_t *>(bp + 2);
      for (int j = 0; j < 32; ++j) dp[b * 32 + j] = kernels::bf16_bits(d * static_cast<float>(qs[j]));
    }
  }
}

std::vector<uint16_t> slice_rows_bf16(const uint16_t *src, int cols, int r0, int r_cnt) {
  std::vector<uint16_t> out(static_cast<size_t>(r_cnt) * cols);
  std::memcpy(out.data(), src + static_cast<size_t>(r0) * cols, out.size() * sizeof(uint16_t));
  return out;
}

std::vector<uint16_t> slice_cols_bf16(const uint16_t *src, int rows, int full_cols, int c0, int c_cnt) {
  std::vector<uint16_t> out(static_cast<size_t>(rows) * c_cnt);
  for (int r = 0; r < rows; ++r) {
    std::memcpy(out.data() + static_cast<size_t>(r) * c_cnt,
                src + static_cast<size_t>(r) * full_cols + c0,
                static_cast<size_t>(c_cnt) * sizeof(uint16_t));
  }
  return out;
}

bool env_flag(const char *name, bool def) {
  const char *e = std::getenv(name);
  if (!e || !*e) return def;
  return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0;
}

int split_bucket_hint(int max_seq) {
  if (max_seq <= 256) return 256;
  if (max_seq <= 4096) return 4096;
  return 16384;
}

}  // namespace

struct Model::Impl {
  static constexpr int kMaxSpecRows = 16;

  ModelOptions opt;
  Config cfg;
  int nc = 1;
  std::unique_ptr<l0::Loader> loader;
  std::unique_ptr<Fabric> fab;
  server::Device dev_info;

  bool stream_l2 = true;
  bool dense_bf16 = false;
  bool graphs_on = true;
  bool wire_i8_on = true;
  bool bcs_pf_on = true;
  bool fa_xmx_on = true;
  bool fast_verify = true;
  bool moe_stream_binned = false;
  bool prof_on = false;
  bool dump_taps = false;
  bool dumped_taps = false;
  int prof_printed_pf = 0;
  int prof_printed_dec = 0;
  int prof_printed_ver = 0;
  int prof_printed_acc = 0;
  int n_mamba_layers = 0;

  int max_b = 512;
  int max_rows_cap = 16;

  // Per-card local sharded dimensions
  int mh_c = 64;
  int ng_c = 8;
  int d_in_c = 4096;
  int bc_c = 1024;
  int c_dim_c = 6144;
  int in_dim_c = 10304;
  int qh_c = 32;
  int kvh_c = 2;
  int qd_c = 4096;
  int kvd_c = 256;
  int sh_inter_c = 3712;
  int exp_per_card = 128;
  int vpc = 131072;

  struct LayerW {
    LayerKind kind = LayerKind::mamba;
    int sub_idx = -1;
    bf16 *norm_w = nullptr;

    // Mamba-2 (sharded along heads/groups)
    kernels::DenseWeights w_in_proj;
    kernels::DenseWeights w_out_proj;
    bf16 *conv_w = nullptr;
    bf16 *conv_b = nullptr;
    float *A_neg = nullptr;
    float *D_vec = nullptr;
    float *dt_bias = nullptr;
    bf16 *mamba_norm_w = nullptr;

    // Attention (sharded along Q/KV heads)
    kernels::DenseWeights w_qkv;
    kernels::DenseWeights w_o_proj;

    // MoE (router replicated; routed experts EP2; shared expert TP2)
    bf16 *router_w = nullptr;
    float *router_bias = nullptr;
    kernels::DenseWeights w_sh_up;
    kernels::DenseWeights w_sh_dn;
    MoeFmt moe_fmt = MoeFmt::nvfp4;
    // NVFP4 VNNI-2 (local experts [e_beg, e_end))
    uint8_t *up_w = nullptr;
    uint8_t *up_s = nullptr;
    float *up_amax = nullptr;
    uint8_t *dn_w = nullptr;
    uint8_t *dn_s = nullptr;
    float *dn_amax = nullptr;
    // IQ3_S / IQ2_S / IQ2_XXS SOA-16 (local experts [e_beg, e_end))
    uint8_t *up_iq = nullptr;
    uint8_t *dn_iq = nullptr;
  };

  struct Card {
    int rank = 0;
    sycl::queue *q = nullptr;
    std::unique_ptr<sycl::queue> side_q;
    std::vector<void *> mem;
    size_t bytes_allocated = 0;
    int e_beg = 0;
    int e_end = 128;

    // Global weights
    uint8_t *emb_q8 = nullptr;           // GPU device or shared host-pinned USM
    bf16 *final_norm = nullptr;          // [H]
    kernels::DenseWeights lm_head;       // [vpc, H] DenseL2::keep
    uint64_t *iq3s_grid_d = nullptr;
    uint64_t *iq2s_grid_d = nullptr;
    uint64_t *iq2xs_grid_d = nullptr;
    uint64_t *iq2xxs_grid_d = nullptr;
    uint8_t *iq2xs_signs_d = nullptr;

    std::vector<LayerW> layers;

    // Per-slot Mamba-2 states + optional speculative logs (when drafter active)
    std::vector<bf16 *> mamba_conv_states;   // [23], [slots, 3, c_dim_c]
    std::vector<float *> mamba_ssm_states;   // [23], [slots, mh_c, head_dim, d_state]
    std::vector<bf16 *> mamba_conv_ver;      // [23], [slots, kMaxSpecRows, c_dim_c]
    std::vector<float *> mamba_dt_ver;       // [23], [slots, kMaxSpecRows, mh_c]
    std::vector<float *> mamba_xbc_ver;      // [23], [slots, kMaxSpecRows, c_dim_c]
    // Device pointer tables for single-launch 23-layer commit
    bf16 **d_mamba_conv_st_ptrs = nullptr;
    float **d_mamba_ssm_st_ptrs = nullptr;
    bf16 **d_mamba_conv_ver_ptrs = nullptr;
    float **d_mamba_dt_ver_ptrs = nullptr;
    float **d_mamba_xbc_ver_ptrs = nullptr;
    float **d_mamba_A_neg_ptrs = nullptr;

    // 6-layer KV cache
    std::vector<KvLayerBuf> kv_layers;

    // Activations & scratch
    int32_t *d_tok_ids = nullptr;
    int32_t *d_df_ids = nullptr;
    int32_t *d_slot_ids = nullptr;
    int32_t *d_slot_pos = nullptr;
    bf16 *d_h = nullptr;
    bf16 *d_norm = nullptr;
    float *d_in_proj = nullptr;
    float *d_xbc_act = nullptr;
    float *d_mamba_y = nullptr;
    bf16 *d_proj_in = nullptr;
    float *d_out_f32 = nullptr;
    bf16 *d_ar_bf16 = nullptr;
    float *d_router_f = nullptr;
    int32_t *d_topk_ids = nullptr;
    float *d_topk_w = nullptr;
    bf16 *d_moe_act = nullptr;
    bf16 *d_moe_out = nullptr;
    float *d_logits = nullptr;

    // Optional DFlash prefill lend scratch
    float *df_part = nullptr;
    float *df_ykv = nullptr;

    AttnSplitScratch attn_sc;
    MoeScratch moe_sc;

    // TP2 collectives
    kernels::PairWire pw{};
    kernels::PairRowsWire pf_pw{};
    kernels::PairSplit pf_split{};
  };

  std::vector<std::unique_ptr<Card>> cards;
  std::vector<void *> host_mem;
  std::unique_ptr<kernels::SplitHost> split_host;
  uint32_t *split_host_flags = nullptr;
  uint32_t split_seq = 0;
  int pf_parity = 0;

  std::vector<int> slot_pos;
  std::vector<std::vector<std::shared_ptr<const CachedVisualKV>>> slot_vis;
  std::vector<int> slot_vis_first_pos;
  std::vector<PostVisionSaCache> slot_vis_sa;
  std::vector<int> slot_vis_sa_pre_verify_len;
  std::vector<uint16_t> vis_h_in;
  std::vector<uint16_t> vis_h_out;
  TpGpuSampler sampler;
  engram_graft::GraftLayer *graft = nullptr;
  const Cascade3VisionStore *vision_store = nullptr;
  std::unique_ptr<DFlash> dflash;
  std::vector<int> df_feat_at;
  int opt_draft_depth = 0;

  // One prefix-cache snapshot: each card's state bytes in pinned host memory (host_mem owns it), allocated on first use.
  struct Snap {
    int pos = 0;    // 0 = free
    int slot = -1;  // whose KV rows [0, pos) it continues
    std::array<uint8_t *, 4> host{};
  };
  std::vector<Snap> snaps;
  std::unique_ptr<Snap> spill_state;  // the buffers a spilled conversation's state is read into

  using ExecGraph =
      sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  // Keyed by (n_slots, split_bucket_hint, graft_active, run_lm_head)
  using DecGKey = std::tuple<int, int, int, int>;
  std::map<DecGKey, std::vector<ExecGraph>> decode_graphs;
  // Single-slot speculative verify graphs keyed by (slot, rows, split_bucket_hint, graft_active, run_lm_head)
  using VerGKey = std::tuple<int, int, int, int, int>;
  std::map<VerGKey, std::vector<ExecGraph>> verify_graphs;

  // Last step / verify metadata
  int last_rows = 0;
  std::vector<int> last_seg_slots;
  std::vector<int> last_seg_rows;
  std::vector<int> last_seg_pos0;
  std::vector<int> last_seg_row0;
  int32_t h_sids[16] = {};
  int32_t h_spos[16] = {};
  int32_t h_toks[16] = {};

  template <typename T>
  T *dev_alloc(int c, size_t n) {
    const size_t bytes = std::max<size_t>(n * sizeof(T), 64u);
    void *p = fab->alloc(static_cast<size_t>(c), bytes);
    if (!p) {
      throw std::runtime_error("nemotron_h: device malloc failed (" + std::to_string(bytes) + " B)");
    }
    cards[static_cast<size_t>(c)]->mem.push_back(p);
    cards[static_cast<size_t>(c)]->bytes_allocated += bytes;
    return static_cast<T *>(p);
  }

  void *host_alloc(size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 64u);
    void *p = fab->alloc_host(sz);
    if (!p) throw std::runtime_error("nemotron_h: host pinned alloc failed");
    host_mem.push_back(p);
    return p;
  }

  kernels::DenseWeights pack_dense(int c, const uint16_t *bf16_w, int n, int k, bool force_bf16, bool l2_stream) {
    auto &q = *cards[static_cast<size_t>(c)]->q;
    kernels::DenseWeights w;
    w.n = n;
    w.k = k;
    w.l2 = l2_stream ? kernels::DenseL2::stream : kernels::DenseL2::keep;
    if (force_bf16 || dense_bf16) {
      std::vector<uint16_t> packed(kernels::dense_packed_elems(n, k));
      kernels::pack_dense_bf16(bf16_w, n, k, packed.data());
      uint16_t *dw = dev_alloc<uint16_t>(c, packed.size());
      q.memcpy(dw, packed.data(), packed.size() * sizeof(uint16_t)).wait();
      w.w = dw;
      w.kind = kernels::DenseKind::bf16;
    } else {
      std::vector<int8_t> codes(static_cast<size_t>(n) * k);
      std::vector<float> scale(static_cast<size_t>(n));
      kernels::quantize_i8_rows(bf16_w, n, k, codes.data(), scale.data(), 1);
      std::vector<int8_t> packed(kernels::dense_packed_elems(n, k));
      kernels::pack_dense_i8(codes.data(), n, k, packed.data());
      int8_t *dw = dev_alloc<int8_t>(c, packed.size());
      float *ds = dev_alloc<float>(c, scale.size());
      q.memcpy(dw, packed.data(), packed.size()).wait();
      q.memcpy(ds, scale.data(), scale.size() * sizeof(float)).wait();
      w.w = dw;
      w.scale = ds;
      w.kind = kernels::DenseKind::i8;
    }
    return w;
  }

  void run_dense(int c, const bf16 *x, const kernels::DenseWeights &w, float *y, int rows) {
    auto &q = *cards[static_cast<size_t>(c)]->q;
    if (rows <= 64) {
      kernels::dense_gemm(q, rows, x, w, y);
    } else {
      kernels::dense_prompt_gemm(q, rows, x, w, y);
    }
  }

  void ensure_iq_grids(int c, MoeFmt fmt) {
    Card &K = *cards[static_cast<size_t>(c)];
    auto &q = *K.q;
    if (fmt == MoeFmt::iq3s && !K.iq3s_grid_d) {
      std::vector<uint64_t> g(512 * 2);
      build_iq3s_grid_bf16(g.data());
      K.iq3s_grid_d = dev_alloc<uint64_t>(c, g.size());
      q.memcpy(K.iq3s_grid_d, g.data(), g.size() * sizeof(uint64_t)).wait();
    } else if (fmt == MoeFmt::iq2s && !K.iq2s_grid_d) {
      std::vector<uint64_t> g(1024 * 2);
      build_iq2s_grid_bf16(g.data());
      K.iq2s_grid_d = dev_alloc<uint64_t>(c, g.size());
      q.memcpy(K.iq2s_grid_d, g.data(), g.size() * sizeof(uint64_t)).wait();
    } else if (fmt == MoeFmt::iq2xs && !K.iq2xs_grid_d) {
      std::vector<uint64_t> g(512 * 2);
      build_iq2xs_grid_bf16(g.data());
      K.iq2xs_grid_d = dev_alloc<uint64_t>(c, g.size());
      q.memcpy(K.iq2xs_grid_d, g.data(), g.size() * sizeof(uint64_t)).wait();
      if (!K.iq2xs_signs_d) {
        std::vector<uint8_t> sg(128);
        build_iq2xs_signs_u8(sg.data());
        K.iq2xs_signs_d = dev_alloc<uint8_t>(c, sg.size());
        q.memcpy(K.iq2xs_signs_d, sg.data(), sg.size()).wait();
      }
    } else if (fmt == MoeFmt::iq2xxs && !K.iq2xxs_grid_d) {
      std::vector<uint64_t> g(256 * 2);
      build_iq2xxs_grid_bf16(g.data());
      K.iq2xxs_grid_d = dev_alloc<uint64_t>(c, g.size());
      q.memcpy(K.iq2xxs_grid_d, g.data(), g.size() * sizeof(uint64_t)).wait();
      if (!K.iq2xs_signs_d) {
        std::vector<uint8_t> sg(128);
        build_iq2xs_signs_u8(sg.data());
        K.iq2xs_signs_d = dev_alloc<uint8_t>(c, sg.size());
        q.memcpy(K.iq2xs_signs_d, sg.data(), sg.size()).wait();
      }
    }
  }

  void wait_all() {
    for (int c = 0; c < nc; ++c) cards[static_cast<size_t>(c)]->q->wait();
  }

  explicit Impl(const ModelOptions &o) : opt(o) {
    const auto mc = model::ModelConfig::load(opt.model_dir);
    cfg = Config::parse(mc);
    nc = (opt.tp == 2) ? 2 : 1;
    if (opt.tp != 1 && opt.tp != 2) throw std::invalid_argument("nemotron_h: tp must be 1 or 2");
    if (cfg.mamba_heads % nc != 0 || cfg.n_groups % nc != 0 || cfg.attn_heads % nc != 0 ||
        cfg.kv_heads % nc != 0 || cfg.shared_inter % nc != 0 || cfg.n_experts % nc != 0 || cfg.vocab % nc != 0) {
      throw std::runtime_error("nemotron_h: model dimensions not divisible by tp=" + std::to_string(nc));
    }

    stream_l2 = env_flag("XEN_CASCADE3_L2_STREAM", true);
    dense_bf16 = env_flag("XEN_CASCADE3_DENSE_BF16", false);
    graphs_on = opt.graphs && env_flag("XEN_CASCADE3_GRAPHS", true);
    wire_i8_on = env_flag("XEN_CASCADE3_WIRE_I8", opt.wire_i8);
    bcs_pf_on = env_flag("XEN_CASCADE3_BCS_PREFILL", opt.bcs_prefill);
    fa_xmx_on = env_flag("XEN_CASCADE3_FA_XMX", opt.fa_xmx);
    fast_verify = env_flag("XEN_C3_FAST_VERIFY", true);
    moe_stream_binned = env_flag("XEN_C3_MOE_STREAM", false);
    prof_on = env_flag("XEN_CASCADE3_PROF", false);
    if (prof_on) graphs_on = false;
    dump_taps = env_flag("XEN_CASCADE3_DUMP_TAPS", false);
    if (const char *dtm = std::getenv("XEN_CASCADE3_DT_MIN")) cfg.time_step_min = std::strtof(dtm, nullptr);

    // Local per-card sharded dimensions
    mh_c = cfg.mamba_heads / nc;
    ng_c = cfg.n_groups / nc;
    d_in_c = cfg.mamba_d_inner() / nc;
    bc_c = ng_c * cfg.ssm_state_size;
    c_dim_c = d_in_c + 2 * bc_c;
    in_dim_c = 2 * d_in_c + 2 * bc_c + mh_c;
    qh_c = cfg.attn_heads / nc;
    kvh_c = cfg.kv_heads / nc;
    qd_c = qh_c * cfg.head_dim;
    kvd_c = kvh_c * cfg.head_dim;
    sh_inter_c = cfg.shared_inter / nc;
    exp_per_card = cfg.n_experts / nc;
    vpc = cfg.vocab / nc;

    loader = std::make_unique<l0::Loader>(l0::Loader::open());
    std::vector<size_t> ranks(static_cast<size_t>(nc));
    for (int c = 0; c < nc; ++c) ranks[static_cast<size_t>(c)] = static_cast<size_t>(opt.card + c);
    fab = std::make_unique<Fabric>(*loader, ranks, /*profiling=*/false);

    const auto &dev0 = fab->device(0);
    bool card_integrated = false;
    for (int c = 0; c < nc; ++c) {
      if (fab->device(static_cast<size_t>(c)).has(sycl::aspect::ext_oneapi_is_integrated_gpu))
        card_integrated = true;
    }
    if (card_integrated && !std::getenv("XEN_CASCADE3_L2_STREAM")) {
      stream_l2 = false;
    }
    const std::string dname = dev0.get_info<sycl::info::device::name>();
    const uint64_t gmem = dev0.get_info<sycl::info::device::global_mem_size>();
    dev_info.name = dname;
    dev_info.memory_bytes = gmem;
    dev_info.memory_gb = static_cast<int>(std::lround(static_cast<double>(gmem) / 1073741824.0));

    const int req_chunk = (opt.prefill_chunk > 0) ? opt.prefill_chunk : 512;
    max_b = std::clamp(((req_chunk + 63) / 64) * 64, 64, 1024);
    max_rows_cap = std::max(16, opt.slots);

    // Auto-enable host-pinned Q8_0 embed on <= 14 GB cards (e.g. 12 GB Arc B580)
    if (!opt.cpu_embed && nc == 1 && gmem <= 14ull * 1073741824ull) opt.cpu_embed = true;
    if (env_flag("XEN_CASCADE3_CPU_EMBED", false)) opt.cpu_embed = true;

    cards.resize(static_cast<size_t>(nc));
    for (int c = 0; c < nc; ++c) {
      auto cd = std::make_unique<Card>();
      cd->rank = c;
      cd->q = &fab->compute(static_cast<size_t>(c));
      cd->e_beg = c * exp_per_card;
      cd->e_end = (c + 1) * exp_per_card;
      cd->layers.resize(static_cast<size_t>(cfg.layers));
      if (nc == 2) {
        cd->side_q = std::make_unique<sycl::queue>(fab->card_context(static_cast<size_t>(c)),
                                                   fab->device(static_cast<size_t>(c)),
                                                   Fabric::queue_props(false));
      }
      cards[static_cast<size_t>(c)] = std::move(cd);
    }

    std::fprintf(stderr,
                 "nemotron_h: opening %s on %dx %s (%d GiB/card, tp=%d, ctx=%d, slots=%d, kv=%s, chunk=%d, "
                 "fa_xmx=%d, wire_i8=%d, bcs_pf=%d, graphs=%d, cpu_embed=%d, dt_min=%.4g)\n",
                 opt.model_dir.c_str(), nc, dname.c_str(), dev_info.memory_gb, nc, opt.context, opt.slots,
                 opt.kv_mode == 1 ? "int4" : "int8", max_b, fa_xmx_on ? 1 : 0, wire_i8_on ? 1 : 0,
                 bcs_pf_on ? 1 : 0, graphs_on ? 1 : 0, opt.cpu_embed ? 1 : 0, cfg.time_step_min);

    const int H = cfg.hidden;
    const int V = cfg.vocab;
    const int D_in_full = cfg.mamba_d_inner();
    const int BC_full = cfg.n_groups * cfg.ssm_state_size;
    const int In_dim_full = cfg.mamba_in_proj_dim();
    const int QD_full = cfg.attn_heads * cfg.head_dim;
    const int KVD_full = cfg.kv_heads * cfg.head_dim;

    // 1. Load trunk-q8.safetensors (handles both .weight.q8_0 and BF16/F32 tensors cleanly)
    const std::string trunk_path = opt.model_dir + "/trunk-q8.safetensors";
    SafeFile tf(trunk_path);

    auto load_mat_bf16 = [&](const std::string &k, int rows, int cols, std::vector<uint16_t> &out) {
      const std::string qk = k + ".q8_0";
      if (tf.has(qk)) {
        decode_q8_0_to_bf16(tf.at(qk).ptr, rows, cols, out);
      } else {
        const auto &t = tf.at(k);
        out.resize(static_cast<size_t>(rows) * cols);
        if (t.dtype == "BF16") {
          std::memcpy(out.data(), t.ptr, out.size() * 2);
        } else if (t.dtype == "F32") {
          const float *fp = reinterpret_cast<const float *>(t.ptr);
          for (size_t idx = 0; idx < out.size(); ++idx) out[idx] = kernels::bf16_bits(fp[idx]);
        } else {
          throw std::runtime_error("nemotron_h: unsupported dense dtype " + t.dtype + " for " + k);
        }
      }
    };

    auto to_bf16_vec = [&](const std::string &k) -> std::vector<uint16_t> {
      const auto &t = tf.at(k);
      std::vector<uint16_t> out;
      if (t.dtype == "BF16") {
        out.resize(t.nbytes / 2);
        std::memcpy(out.data(), t.ptr, t.nbytes);
      } else if (t.dtype == "F32") {
        const size_t n = t.nbytes / 4;
        const float *fp = reinterpret_cast<const float *>(t.ptr);
        out.resize(n);
        for (size_t idx = 0; idx < n; ++idx) out[idx] = kernels::bf16_bits(fp[idx]);
      } else {
        throw std::runtime_error("nemotron_h: unexpected bf16/f32 dtype " + t.dtype + " for " + k);
      }
      return out;
    };

    auto to_f32_vec = [&](const std::string &k, bool neg_exp = false) -> std::vector<float> {
      const auto &t = tf.at(k);
      std::vector<float> out;
      if (t.dtype == "F32") {
        out.resize(t.nbytes / 4);
        std::memcpy(out.data(), t.ptr, t.nbytes);
      } else if (t.dtype == "BF16") {
        const size_t n = t.nbytes / 2;
        const uint16_t *bp = reinterpret_cast<const uint16_t *>(t.ptr);
        out.resize(n);
        for (size_t idx = 0; idx < n; ++idx) out[idx] = kernels::bf16_value(bp[idx]);
      } else {
        throw std::runtime_error("nemotron_h: unexpected f32/bf16 dtype " + t.dtype + " for " + k);
      }
      if (neg_exp) {
        for (float &v : out) v = -std::exp(v);
      }
      return out;
    };

    // Embeddings (Q8_0 [V, 2856]) — GPU device OR zero-VRAM host-pinned USM (graph-capturable!)
    {
      const auto &et = tf.at("backbone.embeddings.weight.q8_0");
      if (opt.cpu_embed) {
        uint8_t *pinned = static_cast<uint8_t *>(host_alloc(et.nbytes));
        std::memcpy(pinned, et.ptr, et.nbytes);
        for (int c = 0; c < nc; ++c) cards[static_cast<size_t>(c)]->emb_q8 = pinned;
      } else {
        for (int c = 0; c < nc; ++c) {
          cards[static_cast<size_t>(c)]->emb_q8 = dev_alloc<uint8_t>(c, et.nbytes);
          cards[static_cast<size_t>(c)]->q->memcpy(cards[static_cast<size_t>(c)]->emb_q8, et.ptr, et.nbytes).wait();
        }
      }
    }

    // Final norm (replicated)
    {
      const auto fn = to_bf16_vec("backbone.norm_f.weight");
      for (int c = 0; c < nc; ++c) {
        cards[static_cast<size_t>(c)]->final_norm = dev_alloc<bf16>(c, fn.size());
        cards[static_cast<size_t>(c)]->q->memcpy(cards[static_cast<size_t>(c)]->final_norm, fn.data(), fn.size() * 2).wait();
      }
    }

    // LM head (vocab-parallel rows [c*vpc, (c+1)*vpc), DenseL2::keep!)
    {
      std::vector<uint16_t> lm_bf16;
      load_mat_bf16("lm_head.weight", V, H, lm_bf16);
      for (int c = 0; c < nc; ++c) {
        auto sl = (nc == 1) ? lm_bf16 : slice_rows_bf16(lm_bf16.data(), H, c * vpc, vpc);
        cards[static_cast<size_t>(c)]->lm_head = pack_dense(c, sl.data(), vpc, H, false, false);
      }
    }

    // 2. Per-layer weights
    int n_mamba = 0, n_attn = 0, n_moe = 0;
    int n_nvfp4 = 0, n_iq3s = 0, n_iq2s = 0, n_iq2xs = 0, n_iq2xxs = 0;
    std::vector<uint16_t> tmp_bf16;

    for (int i = 0; i < cfg.layers; ++i) {
      const LayerKind kind = cfg.layer_kinds[static_cast<size_t>(i)];
      const std::string pfx = "backbone.layers." + std::to_string(i) + ".";
      const int sub = (kind == LayerKind::mamba) ? n_mamba++
                    : (kind == LayerKind::attention) ? n_attn++
                    : n_moe++;

      const auto nw = to_bf16_vec(pfx + "norm.weight");
      for (int c = 0; c < nc; ++c) {
        auto &lw = cards[static_cast<size_t>(c)]->layers[static_cast<size_t>(i)];
        lw.kind = kind;
        lw.sub_idx = sub;
        lw.norm_w = dev_alloc<bf16>(c, nw.size());
        cards[static_cast<size_t>(c)]->q->memcpy(lw.norm_w, nw.data(), nw.size() * 2).wait();
      }

      if (kind == LayerKind::mamba) {
        // in_proj [10304, 2688] = [gate(4096) | x(4096) | B(1024) | C(1024) | dt(64)]
        load_mat_bf16(pfx + "mixer.in_proj.weight", In_dim_full, H, tmp_bf16);
        for (int c = 0; c < nc; ++c) {
          auto &lw = cards[static_cast<size_t>(c)]->layers[static_cast<size_t>(i)];
          if (nc == 1) {
            lw.w_in_proj = pack_dense(c, tmp_bf16.data(), in_dim_c, H, false, stream_l2);
          } else {
            std::vector<uint16_t> sh(static_cast<size_t>(in_dim_c) * H);
            uint16_t *dst = sh.data();
            auto cp = [&](int r0, int cnt) {
              std::memcpy(dst, tmp_bf16.data() + static_cast<size_t>(r0) * H,
                          static_cast<size_t>(cnt) * H * sizeof(uint16_t));
              dst += static_cast<size_t>(cnt) * H;
            };
            cp(c * d_in_c, d_in_c);
            cp(D_in_full + c * d_in_c, d_in_c);
            cp(2 * D_in_full + c * bc_c, bc_c);
            cp(2 * D_in_full + BC_full + c * bc_c, bc_c);
            cp(2 * D_in_full + 2 * BC_full + c * mh_c, mh_c);
            lw.w_in_proj = pack_dense(c, sh.data(), in_dim_c, H, false, stream_l2);
          }
        }

        // out_proj [2688, 4096] -> K-sharded [2688, d_in_c]
        load_mat_bf16(pfx + "mixer.out_proj.weight", H, D_in_full, tmp_bf16);
        for (int c = 0; c < nc; ++c) {
          auto &lw = cards[static_cast<size_t>(c)]->layers[static_cast<size_t>(i)];
          auto sh = (nc == 1) ? tmp_bf16 : slice_cols_bf16(tmp_bf16.data(), H, D_in_full, c * d_in_c, d_in_c);
          lw.w_out_proj = pack_dense(c, sh.data(), H, d_in_c, false, stream_l2);
        }

        // conv1d.weight [6144, 4] & conv1d.bias [6144] -> slice [x(d_in_c) | B(bc_c) | C(bc_c)]
        const auto cw_v = to_bf16_vec(pfx + "mixer.conv1d.weight");
        const auto cb_v = to_bf16_vec(pfx + "mixer.conv1d.bias");
        const auto aneg_full = to_f32_vec(pfx + "mixer.A_log", true);
        const auto dv_full = to_f32_vec(pfx + "mixer.D", false);
        const auto dtb_full = to_f32_vec(pfx + "mixer.dt_bias", false);
        const auto mnw_full = to_bf16_vec(pfx + "mixer.norm.weight");

        for (int c = 0; c < nc; ++c) {
          auto &lw = cards[static_cast<size_t>(c)]->layers[static_cast<size_t>(i)];
          auto &q = *cards[static_cast<size_t>(c)]->q;
          lw.conv_w = dev_alloc<bf16>(c, static_cast<size_t>(c_dim_c) * 4);
          lw.conv_b = dev_alloc<bf16>(c, static_cast<size_t>(c_dim_c));
          if (nc == 1) {
            q.memcpy(lw.conv_w, cw_v.data(), cw_v.size() * 2).wait();
            q.memcpy(lw.conv_b, cb_v.data(), cb_v.size() * 2).wait();
          } else {
            std::vector<uint16_t> cws(static_cast<size_t>(c_dim_c) * 4), cbs(static_cast<size_t>(c_dim_c));
            auto cp_c = [&](int src_ch, int dst_ch, int cnt) {
              std::memcpy(cws.data() + static_cast<size_t>(dst_ch) * 4,
                          cw_v.data() + static_cast<size_t>(src_ch) * 4,
                          static_cast<size_t>(cnt) * 4 * sizeof(uint16_t));
              std::memcpy(cbs.data() + dst_ch, cb_v.data() + src_ch, static_cast<size_t>(cnt) * sizeof(uint16_t));
            };
            cp_c(c * d_in_c, 0, d_in_c);
            cp_c(D_in_full + c * bc_c, d_in_c, bc_c);
            cp_c(D_in_full + BC_full + c * bc_c, d_in_c + bc_c, bc_c);
            q.memcpy(lw.conv_w, cws.data(), cws.size() * 2).wait();
            q.memcpy(lw.conv_b, cbs.data(), cbs.size() * 2).wait();
          }

          lw.A_neg = dev_alloc<float>(c, static_cast<size_t>(mh_c));
          q.memcpy(lw.A_neg, aneg_full.data() + c * mh_c, static_cast<size_t>(mh_c) * sizeof(float)).wait();
          lw.D_vec = dev_alloc<float>(c, static_cast<size_t>(mh_c));
          q.memcpy(lw.D_vec, dv_full.data() + c * mh_c, static_cast<size_t>(mh_c) * sizeof(float)).wait();
          lw.dt_bias = dev_alloc<float>(c, static_cast<size_t>(mh_c));
          q.memcpy(lw.dt_bias, dtb_full.data() + c * mh_c, static_cast<size_t>(mh_c) * sizeof(float)).wait();
          lw.mamba_norm_w = dev_alloc<bf16>(c, static_cast<size_t>(d_in_c));
          q.memcpy(lw.mamba_norm_w, mnw_full.data() + c * d_in_c, static_cast<size_t>(d_in_c) * 2).wait();
        }
      } else if (kind == LayerKind::attention) {
        std::vector<uint16_t> qb, kb, vb;
        load_mat_bf16(pfx + "mixer.q_proj.weight", QD_full, H, qb);
        load_mat_bf16(pfx + "mixer.k_proj.weight", KVD_full, H, kb);
        load_mat_bf16(pfx + "mixer.v_proj.weight", KVD_full, H, vb);
        for (int c = 0; c < nc; ++c) {
          auto &lw = cards[static_cast<size_t>(c)]->layers[static_cast<size_t>(i)];
          std::vector<uint16_t> qkv(static_cast<size_t>(qd_c + 2 * kvd_c) * H);
          std::memcpy(qkv.data(), qb.data() + static_cast<size_t>(c * qd_c) * H,
                      static_cast<size_t>(qd_c) * H * sizeof(uint16_t));
          std::memcpy(qkv.data() + static_cast<size_t>(qd_c) * H,
                      kb.data() + static_cast<size_t>(c * kvd_c) * H,
                      static_cast<size_t>(kvd_c) * H * sizeof(uint16_t));
          std::memcpy(qkv.data() + static_cast<size_t>(qd_c + kvd_c) * H,
                      vb.data() + static_cast<size_t>(c * kvd_c) * H,
                      static_cast<size_t>(kvd_c) * H * sizeof(uint16_t));
          lw.w_qkv = pack_dense(c, qkv.data(), qd_c + 2 * kvd_c, H, false, stream_l2);
        }
        load_mat_bf16(pfx + "mixer.o_proj.weight", H, QD_full, tmp_bf16);
        for (int c = 0; c < nc; ++c) {
          auto &lw = cards[static_cast<size_t>(c)]->layers[static_cast<size_t>(i)];
          auto sh = (nc == 1) ? tmp_bf16 : slice_cols_bf16(tmp_bf16.data(), H, QD_full, c * qd_c, qd_c);
          lw.w_o_proj = pack_dense(c, sh.data(), H, qd_c, false, stream_l2);
        }
      } else {
        // MoE layer: router replicated, shared expert TP2, routed experts EP2
        const auto rw = to_bf16_vec(pfx + "mixer.gate.weight");
        const auto rb = to_f32_vec(pfx + "mixer.gate.e_score_correction_bias", false);
        for (int c = 0; c < nc; ++c) {
          auto &lw = cards[static_cast<size_t>(c)]->layers[static_cast<size_t>(i)];
          auto &q = *cards[static_cast<size_t>(c)]->q;
          lw.router_w = dev_alloc<bf16>(c, rw.size());
          q.memcpy(lw.router_w, rw.data(), rw.size() * 2).wait();
          lw.router_bias = dev_alloc<float>(c, rb.size());
          q.memcpy(lw.router_bias, rb.data(), rb.size() * sizeof(float)).wait();
        }

        load_mat_bf16(pfx + "mixer.shared_experts.up_proj.weight", cfg.shared_inter, H, tmp_bf16);
        for (int c = 0; c < nc; ++c) {
          auto &lw = cards[static_cast<size_t>(c)]->layers[static_cast<size_t>(i)];
          auto sh = (nc == 1) ? tmp_bf16 : slice_rows_bf16(tmp_bf16.data(), H, c * sh_inter_c, sh_inter_c);
          lw.w_sh_up = pack_dense(c, sh.data(), sh_inter_c, H, false, stream_l2);
        }
        load_mat_bf16(pfx + "mixer.shared_experts.down_proj.weight", H, cfg.shared_inter, tmp_bf16);
        for (int c = 0; c < nc; ++c) {
          auto &lw = cards[static_cast<size_t>(c)]->layers[static_cast<size_t>(i)];
          auto sh = (nc == 1) ? tmp_bf16 : slice_cols_bf16(tmp_bf16.data(), H, cfg.shared_inter, c * sh_inter_c, sh_inter_c);
          lw.w_sh_dn = pack_dense(c, sh.data(), H, sh_inter_c, false, stream_l2);
        }

        MoeFmt detected_fmt = MoeFmt::nvfp4;
        std::string spath;
        if (!detect_layer_moe_fmt(opt.model_dir, i, detected_fmt, spath)) {
          throw std::runtime_error("nemotron_h: missing experts shard for layer " + std::to_string(i));
        }
        SafeFile sf(spath);
        char ltag[32];
        std::snprintf(ltag, sizeof(ltag), "L%02d.", i);
        const std::string lt(ltag);

        if (detected_fmt == MoeFmt::nvfp4) {
          ++n_nvfp4;
          const auto &uw = sf.at(lt + "up_w");
          const auto &us = sf.at(lt + "up_s");
          const auto &ua = sf.at(lt + "up_amax");
          const auto &dw = sf.at(lt + "down_w");
          const auto &ds = sf.at(lt + "down_s");
          const auto &da = sf.at(lt + "down_amax");
          const size_t uw_per_e = uw.nbytes / static_cast<size_t>(cfg.n_experts);
          const size_t us_per_e = us.nbytes / static_cast<size_t>(cfg.n_experts);
          const size_t dw_per_e = dw.nbytes / static_cast<size_t>(cfg.n_experts);
          const size_t ds_per_e = ds.nbytes / static_cast<size_t>(cfg.n_experts);
          for (int c = 0; c < nc; ++c) {
            auto &lw = cards[static_cast<size_t>(c)]->layers[static_cast<size_t>(i)];
            auto &q = *cards[static_cast<size_t>(c)]->q;
            lw.moe_fmt = MoeFmt::nvfp4;
            const int e0 = cards[static_cast<size_t>(c)]->e_beg;
            std::vector<uint8_t> uw_p(static_cast<size_t>(exp_per_card) * uw_per_e);
            std::vector<uint8_t> us_p(static_cast<size_t>(exp_per_card) * us_per_e);
            std::vector<uint8_t> dw_p(static_cast<size_t>(exp_per_card) * dw_per_e);
            std::vector<uint8_t> ds_p(static_cast<size_t>(exp_per_card) * ds_per_e);
            pack_nvfp4_vnni2(uw.ptr + static_cast<size_t>(e0) * uw_per_e,
                             us.ptr + static_cast<size_t>(e0) * us_per_e,
                             uw_p.data(), us_p.data(), exp_per_card, cfg.moe_inter, H);
            pack_nvfp4_vnni2(dw.ptr + static_cast<size_t>(e0) * dw_per_e,
                             ds.ptr + static_cast<size_t>(e0) * ds_per_e,
                             dw_p.data(), ds_p.data(), exp_per_card, H, cfg.moe_inter);
            lw.up_w = dev_alloc<uint8_t>(c, uw_p.size());
            lw.up_s = dev_alloc<uint8_t>(c, us_p.size());
            lw.up_amax = dev_alloc<float>(c, static_cast<size_t>(exp_per_card));
            lw.dn_w = dev_alloc<uint8_t>(c, dw_p.size());
            lw.dn_s = dev_alloc<uint8_t>(c, ds_p.size());
            lw.dn_amax = dev_alloc<float>(c, static_cast<size_t>(exp_per_card));
            q.memcpy(lw.up_w, uw_p.data(), uw_p.size()).wait();
            q.memcpy(lw.up_s, us_p.data(), us_p.size()).wait();
            q.memcpy(lw.up_amax, reinterpret_cast<const float *>(ua.ptr) + e0,
                     static_cast<size_t>(exp_per_card) * sizeof(float)).wait();
            q.memcpy(lw.dn_w, dw_p.data(), dw_p.size()).wait();
            q.memcpy(lw.dn_s, ds_p.data(), ds_p.size()).wait();
            q.memcpy(lw.dn_amax, reinterpret_cast<const float *>(da.ptr) + e0,
                     static_cast<size_t>(exp_per_card) * sizeof(float)).wait();
          }
        } else {
          if (detected_fmt == MoeFmt::iq3s) ++n_iq3s;
          else if (detected_fmt == MoeFmt::iq2s) ++n_iq2s;
          else if (detected_fmt == MoeFmt::iq2xs) ++n_iq2xs;
          else ++n_iq2xxs;
          const int blk_bytes = (detected_fmt == MoeFmt::iq3s) ? 110
                              : (detected_fmt == MoeFmt::iq2s ? 82
                              : (detected_fmt == MoeFmt::iq2xs ? 74 : 66));
          const int nb_up = (H + 255) / 256;
          const int nb_dn = (cfg.moe_inter + 255) / 256;
          const std::string tag = (detected_fmt == MoeFmt::iq3s) ? "iq3s"
                                : (detected_fmt == MoeFmt::iq2s ? "iq2s"
                                : (detected_fmt == MoeFmt::iq2xs ? "iq2xs" : "iq2xxs"));
          const auto &uiq = sf.has(lt + "up_" + tag) ? sf.at(lt + "up_" + tag) : sf.at(lt + "up_iq");
          const auto &diq = sf.has(lt + "down_" + tag) ? sf.at(lt + "down_" + tag) : sf.at(lt + "down_iq");
          const size_t u_per_e = uiq.nbytes / static_cast<size_t>(cfg.n_experts);
          const size_t d_per_e = diq.nbytes / static_cast<size_t>(cfg.n_experts);
          for (int c = 0; c < nc; ++c) {
            auto &lw = cards[static_cast<size_t>(c)]->layers[static_cast<size_t>(i)];
            auto &q = *cards[static_cast<size_t>(c)]->q;
            lw.moe_fmt = detected_fmt;
            ensure_iq_grids(c, detected_fmt);
            const int e0 = cards[static_cast<size_t>(c)]->e_beg;
            std::vector<uint8_t> up_p(static_cast<size_t>(exp_per_card) * u_per_e);
            std::vector<uint8_t> dn_p(static_cast<size_t>(exp_per_card) * d_per_e);
            repack_iq_soa16(uiq.ptr + static_cast<size_t>(e0) * u_per_e, up_p.data(),
                            exp_per_card, cfg.moe_inter, nb_up, blk_bytes);
            repack_iq_soa16(diq.ptr + static_cast<size_t>(e0) * d_per_e, dn_p.data(),
                            exp_per_card, H, nb_dn, blk_bytes);
            lw.up_iq = dev_alloc<uint8_t>(c, up_p.size());
            lw.dn_iq = dev_alloc<uint8_t>(c, dn_p.size());
            q.memcpy(lw.up_iq, up_p.data(), up_p.size()).wait();
            q.memcpy(lw.dn_iq, dn_p.data(), dn_p.size()).wait();
          }
        }
      }
    }
    const size_t weights_bytes_c0 = cards[0]->bytes_allocated;

    // 3. Per-slot Mamba-2 states + optional speculative logs + 6-layer KV cache
    slot_pos.assign(static_cast<size_t>(opt.slots), 0);
    slot_vis.resize(static_cast<size_t>(opt.slots));
    slot_vis_first_pos.assign(static_cast<size_t>(opt.slots), std::numeric_limits<int>::max());
    slot_vis_sa.resize(static_cast<size_t>(opt.slots));
    slot_vis_sa_pre_verify_len.assign(static_cast<size_t>(opt.slots), -1);
    const size_t conv_slot_elems = static_cast<size_t>(3) * c_dim_c;
    const size_t ssm_slot_elems = static_cast<size_t>(mh_c) * cfg.mamba_head_dim * cfg.ssm_state_size;
    const bool has_drafter = !opt.drafter_dir.empty();
    const bool has_spec_verify = has_drafter || opt.copy_lookup;
    for (int c = 0; c < nc; ++c) {
      Card &K = *cards[static_cast<size_t>(c)];
      auto &q = *K.q;
      K.mamba_conv_states.resize(static_cast<size_t>(n_mamba), nullptr);
      K.mamba_ssm_states.resize(static_cast<size_t>(n_mamba), nullptr);
      if (has_spec_verify) {
        K.mamba_conv_ver.resize(static_cast<size_t>(n_mamba), nullptr);
        K.mamba_dt_ver.resize(static_cast<size_t>(n_mamba), nullptr);
        K.mamba_xbc_ver.resize(static_cast<size_t>(n_mamba), nullptr);
      }
      for (int m = 0; m < n_mamba; ++m) {
        K.mamba_conv_states[static_cast<size_t>(m)] = dev_alloc<bf16>(c, static_cast<size_t>(opt.slots) * conv_slot_elems);
        K.mamba_ssm_states[static_cast<size_t>(m)] = dev_alloc<float>(c, static_cast<size_t>(opt.slots) * ssm_slot_elems);
        q.memset(K.mamba_conv_states[static_cast<size_t>(m)], 0, static_cast<size_t>(opt.slots) * conv_slot_elems * sizeof(bf16));
        q.memset(K.mamba_ssm_states[static_cast<size_t>(m)], 0, static_cast<size_t>(opt.slots) * ssm_slot_elems * sizeof(float));
        if (has_spec_verify) {
          K.mamba_conv_ver[static_cast<size_t>(m)] = dev_alloc<bf16>(c, static_cast<size_t>(opt.slots) * kMaxSpecRows * c_dim_c);
          K.mamba_dt_ver[static_cast<size_t>(m)] = dev_alloc<float>(c, static_cast<size_t>(opt.slots) * kMaxSpecRows * mh_c);
          K.mamba_xbc_ver[static_cast<size_t>(m)] = dev_alloc<float>(c, static_cast<size_t>(opt.slots) * kMaxSpecRows * c_dim_c);
        }
      }
      n_mamba_layers = n_mamba;
      if (has_spec_verify && n_mamba > 0) {
        std::vector<float *> h_A(static_cast<size_t>(n_mamba), nullptr);
        for (int l = 0; l < cfg.layers; ++l) {
          const auto &lw = K.layers[static_cast<size_t>(l)];
          if (lw.kind == LayerKind::mamba && lw.sub_idx >= 0 && lw.sub_idx < n_mamba) {
            h_A[static_cast<size_t>(lw.sub_idx)] = lw.A_neg;
          }
        }
        auto up_ptrs = [&]<typename T>(const std::vector<T *> &v) -> T ** {
          T **dp = dev_alloc<T *>(c, v.size());
          q.memcpy(dp, v.data(), v.size() * sizeof(T *)).wait();
          return dp;
        };
        K.d_mamba_conv_st_ptrs = up_ptrs(K.mamba_conv_states);
        K.d_mamba_ssm_st_ptrs = up_ptrs(K.mamba_ssm_states);
        K.d_mamba_conv_ver_ptrs = up_ptrs(K.mamba_conv_ver);
        K.d_mamba_dt_ver_ptrs = up_ptrs(K.mamba_dt_ver);
        K.d_mamba_xbc_ver_ptrs = up_ptrs(K.mamba_xbc_ver);
        K.d_mamba_A_neg_ptrs = up_ptrs(h_A);
      }
    }
    const size_t mamba_bytes_c0 = cards[0]->bytes_allocated - weights_bytes_c0;

    const size_t code_stride = (opt.kv_mode == 1) ? 64u : 128u;
    const size_t scale_stride = (opt.kv_mode == 1) ? 8u : 1u;
    const size_t kv_slots_ctx_h = static_cast<size_t>(opt.slots) * static_cast<size_t>(opt.context) * static_cast<size_t>(kvh_c);
    for (int c = 0; c < nc; ++c) {
      Card &K = *cards[static_cast<size_t>(c)];
      K.kv_layers.resize(static_cast<size_t>(n_attn));
      for (int a = 0; a < n_attn; ++a) {
        K.kv_layers[static_cast<size_t>(a)].k_codes = dev_alloc<uint8_t>(c, kv_slots_ctx_h * code_stride);
        K.kv_layers[static_cast<size_t>(a)].k_scales = dev_alloc<sycl::half>(c, kv_slots_ctx_h * scale_stride);
        K.kv_layers[static_cast<size_t>(a)].v_codes = dev_alloc<uint8_t>(c, kv_slots_ctx_h * code_stride);
        K.kv_layers[static_cast<size_t>(a)].v_scales = dev_alloc<sycl::half>(c, kv_slots_ctx_h * scale_stride);
      }
    }
    const size_t kv_bytes_c0 = cards[0]->bytes_allocated - weights_bytes_c0 - mamba_bytes_c0;

    // 4. Activations & scratch per card
    const int proj_in_cols = std::max({d_in_c, qd_c, sh_inter_c});
    const int in_proj_cols = std::max({in_dim_c, qd_c + 2 * kvd_c, sh_inter_c});
    for (int c = 0; c < nc; ++c) {
      Card &K = *cards[static_cast<size_t>(c)];
      K.d_tok_ids = dev_alloc<int32_t>(c, static_cast<size_t>(max_b));
      K.d_df_ids = dev_alloc<int32_t>(c, 64u);
      K.d_slot_ids = dev_alloc<int32_t>(c, static_cast<size_t>(max_rows_cap));
      K.d_slot_pos = dev_alloc<int32_t>(c, static_cast<size_t>(max_rows_cap));
      K.d_h = dev_alloc<bf16>(c, static_cast<size_t>(max_b) * H);
      K.d_norm = dev_alloc<bf16>(c, static_cast<size_t>(max_b) * H);
      K.d_in_proj = dev_alloc<float>(c, static_cast<size_t>(max_b) * in_proj_cols);
      K.d_xbc_act = dev_alloc<float>(c, static_cast<size_t>(max_b) * c_dim_c);
      K.d_mamba_y = dev_alloc<float>(c, static_cast<size_t>(max_b) * d_in_c);
      K.d_proj_in = dev_alloc<bf16>(c, static_cast<size_t>(max_b) * proj_in_cols);
      K.d_out_f32 = dev_alloc<float>(c, static_cast<size_t>(max_b) * H);
      K.d_ar_bf16 = dev_alloc<bf16>(c, static_cast<size_t>(max_b) * H);
      K.d_router_f = dev_alloc<float>(c, static_cast<size_t>(max_b) * cfg.n_experts);
      K.d_topk_ids = dev_alloc<int32_t>(c, static_cast<size_t>(max_b) * cfg.topk);
      K.d_topk_w = dev_alloc<float>(c, static_cast<size_t>(max_b) * cfg.topk);
      K.d_moe_act = dev_alloc<bf16>(c, static_cast<size_t>(max_b) * cfg.topk * cfg.moe_inter);
      K.d_moe_out = dev_alloc<bf16>(c, static_cast<size_t>(max_b) * H);
      K.d_logits = dev_alloc<float>(c, static_cast<size_t>(max_rows_cap) * vpc);

      K.attn_sc.max_rows = max_rows_cap;
      K.attn_sc.max_splits = 64;
      K.attn_sc.part_o = dev_alloc<float>(c, static_cast<size_t>(K.attn_sc.max_rows) * qh_c * K.attn_sc.max_splits * cfg.head_dim);
      K.attn_sc.part_m = dev_alloc<float>(c, static_cast<size_t>(K.attn_sc.max_rows) * qh_c * K.attn_sc.max_splits);
      K.attn_sc.part_l = dev_alloc<float>(c, static_cast<size_t>(K.attn_sc.max_rows) * qh_c * K.attn_sc.max_splits);

      K.moe_sc.cap_rows = max_b;
      const size_t rt = static_cast<size_t>(max_b) * cfg.topk;
      K.moe_sc.exp_cnt = dev_alloc<int32_t>(c, static_cast<size_t>(cfg.n_experts));
      K.moe_sc.exp_off = dev_alloc<int32_t>(c, static_cast<size_t>(cfg.n_experts));
      K.moe_sc.exp_cur = dev_alloc<int32_t>(c, static_cast<size_t>(cfg.n_experts));
      K.moe_sc.bin_rk = dev_alloc<int32_t>(c, rt);
      K.moe_sc.task_e = dev_alloc<int32_t>(c, rt + cfg.n_experts);
      K.moe_sc.task_beg = dev_alloc<int32_t>(c, rt + cfg.n_experts);
      K.moe_sc.task_cnt = dev_alloc<int32_t>(c, rt + cfg.n_experts);
      K.moe_sc.n_tasks = dev_alloc<int32_t>(c, 1u);
      K.moe_sc.w2_part = dev_alloc<bf16>(c, rt * H);
    }

    // 5. TP2 collectives (PairWire + PairRowsWire + PairSplit DMA/host-staged)
    if (nc == 2) {
      if (fab->host_staged()) {
        split_host = std::make_unique<kernels::SplitHost>();
        const size_t part_bytes = kernels::pair_split_host_part_elems(max_b, H, 2) * sizeof(float);
        for (int sl = 0; sl < kernels::SplitHost::kSlots; ++sl) {
          for (int s = 0; s < 2; ++s) {
            split_host->part[sl][s] = static_cast<float *>(host_alloc(part_bytes));
            std::memset(split_host->part[sl][s], 0, part_bytes);
          }
          split_host->share_bytes = static_cast<size_t>(max_b) * H * sizeof(bf16) + 512;
          split_host->share[sl] = host_alloc(split_host->share_bytes);
          std::memset(split_host->share[sl], 0, split_host->share_bytes);
        }
        split_host_flags = static_cast<uint32_t *>(host_alloc(std::max<size_t>(kernels::kPairSplitHostFlagBytes, 4096u)));
        std::memset(split_host_flags, 0, std::max<size_t>(kernels::kPairSplitHostFlagBytes, 4096u));
      }
      for (int c = 0; c < 2; ++c) {
        Card &K = *cards[static_cast<size_t>(c)];
        auto &q = *K.q;
        auto alloc_mb = [&](size_t bytes) -> uint32_t * {
          void *p = fab->alloc_mailbox(static_cast<size_t>(c), bytes);
          K.mem.push_back(p);
          K.bytes_allocated += bytes;
          return static_cast<uint32_t *>(p);
        };
        const size_t pw_bytes = kernels::pair_wire_words(H, 2) * sizeof(uint32_t);
        K.pw.inbox = alloc_mb(pw_bytes);
        K.pw.error = dev_alloc<uint32_t>(c, 1u);
        q.memset(K.pw.error, 0, sizeof(uint32_t));
        K.pw.i8 = wire_i8_on;
        K.pw.bf16 = !wire_i8_on;
        K.pw.spin_backoff = fab->spin_backoff();

        const size_t pfw_bytes = kernels::pair_rows_wire_words(max_b, H, 2) * sizeof(uint32_t);
        K.pf_pw.inbox = alloc_mb(pfw_bytes);
        K.pf_pw.error = K.pw.error;
        K.pf_pw.rows_max = max_b;
        K.pf_pw.n_max = H;
        K.pf_pw.i8 = wire_i8_on;
        K.pf_pw.bf16 = !wire_i8_on;
        K.pf_pw.spin_backoff = fab->spin_backoff();

        K.pf_split.rows_max = max_b;
        K.pf_split.n_max = H;
        K.pf_split.cards = 2;
        K.pf_split.card = c;
        K.pf_split.error = K.pw.error;
        K.pf_split.spin_backoff = fab->spin_backoff();
        K.pf_split.bf16 = (H % 256 == 0);
        K.pf_split.stage = K.pf_split.bf16 ? dev_alloc<bf16>(c, kernels::pair_split_stage_elems(max_b, H, 2)) : nullptr;
        auto *seq_tab = dev_alloc<uint32_t>(c, kernels::kPairSplitSeqTabBytes / sizeof(uint32_t));
        kernels::pair_split_seq_tab_init(q, seq_tab);
        K.pf_split.seq_tab = seq_tab;
        if (fab->host_staged()) {
          K.pf_split.recv = nullptr;
          K.pf_split.flags = split_host_flags;
          K.pf_split.host = split_host.get();
        } else {
          const size_t recv_bytes = kernels::pair_split_recv_elems(max_b, H, 2) * sizeof(float);
          void *rv = fab->alloc_stage(static_cast<size_t>(c), recv_bytes);
          K.mem.push_back(rv);
          K.bytes_allocated += recv_bytes;
          K.pf_split.recv = static_cast<float *>(rv);
          K.pf_split.flags = alloc_mb(kernels::kPairSplitFlagBytes);
          q.memset(K.pf_split.flags, 0, kernels::kPairSplitFlagBytes);
          fab->ready_for_peer_copies(static_cast<size_t>(c), K.d_ar_bf16);
        }
      }
      for (int c = 0; c < 2; ++c) {
        Card &K = *cards[static_cast<size_t>(c)];
        Card &P = *cards[static_cast<size_t>(1 - c)];
        K.pw.peer_inbox = P.pw.inbox;
        K.pf_pw.peer_inbox = P.pf_pw.inbox;
        K.pf_split.peer_recv = P.pf_split.recv;
        K.pf_split.peer_flags = P.pf_split.flags;
        kernels::pair_wire_init(*K.q, H, K.pw.inbox).wait();
        kernels::pair_rows_wire_init(*K.q, max_b, H, K.pf_pw.inbox).wait();
      }
    }

    // 6. Shared TpGpuSampler (256-bin 1-DMA fast path + exact CPU fallback!)
    std::vector<sycl::queue *> qs;
    qs.reserve(static_cast<size_t>(nc));
    for (int c = 0; c < nc; ++c) qs.push_back(cards[static_cast<size_t>(c)]->q);
    sampler.init(qs, max_rows_cap);

    // 7. Optional native DBlaze-Cascade-3 (DFlash2DraftModel) drafter
    if (has_drafter) {
      DFlashTarget tg;
      tg.hidden = H;
      tg.layers = cfg.layers;
      tg.vocab = V;
      tg.eos = {11, 2};
      for (int c = 0; c < nc; ++c) {
        LmMat lm;
        lm.d = cards[static_cast<size_t>(c)]->lm_head;
        lm.n = lm.d.n;
        lm.k = lm.d.k;
        tg.lm.push_back(lm);
      }
      tg.gather = [this, H](sycl::queue &q, int c, const int32_t *ids, int rows, bf16 *out) -> sycl::event {
        Card &K = *cards[static_cast<size_t>(c)];
        q.memcpy(K.d_df_ids, ids, static_cast<size_t>(rows) * sizeof(int32_t));
        return k_embed_q8_0(q, K.emb_q8, K.d_df_ids, out, rows, H);
      };
      DFlashOptions dop;
      dop.slots = opt.slots;
      dop.prefill_rows = max_b;
      dop.dense_bytes = opt.drafter_int4 ? 4 : 1;
      dop.conf_cut = opt.drafter_cut;
      dop.wide = (opt.drafter_depth > 7) ? 1 : 0;
      dop.rows = kMaxSpecRows;
      dflash = std::make_unique<DFlash>(*fab, opt.drafter_dir, opt.model_dir, tg, opt.context, dop);
      if (nc == 2 && wire_i8_on) dflash->set_wire_i8(true);
      opt_draft_depth = std::clamp(opt.drafter_depth > 0 ? opt.drafter_depth : 7, 1, dflash->max_depth());
      df_feat_at.assign(static_cast<size_t>(cfg.layers), -1);
      for (int l = 0; l < cfg.layers; ++l) df_feat_at[static_cast<size_t>(l)] = dflash->feature_of(l);
      const auto &dc = dflash->config();
      const size_t kvn = static_cast<size_t>(2 * (dc.kv_heads / nc) * dc.head_dim);
      for (int c = 0; c < nc; ++c) {
        Card &K = *cards[static_cast<size_t>(c)];
        K.df_part = dev_alloc<float>(c, std::max<size_t>(static_cast<size_t>(max_b) * H, 1024u));
        K.df_ykv = dev_alloc<float>(c, std::max<size_t>(static_cast<size_t>(max_b) * kvn, 1024u));
      }
      std::fprintf(stderr,
                   "nemotron_h: DBlaze-Cascade-3 active (%s, depth=%d, int4=%d, cut=%.3f, taps=%zu, %.3f GiB/card)\n",
                   opt.drafter_dir.c_str(), opt_draft_depth, opt.drafter_int4 ? 1 : 0, opt.drafter_cut,
                   dc.target_layers.size(), static_cast<double>(dflash->card_bytes(0)) / 1073741824.0);
    }

    if (nc > static_cast<int>(Snap{}.host.size())) {
      throw std::invalid_argument("nemotron_h: prefix cache supports at most 4 cards");
    }
    size_t snap_total = 0;
    for (int c = 0; c < nc; ++c) snap_total += snap_bytes(c);
    snaps.resize(static_cast<size_t>(std::clamp(opt.prefix_cache_gib * 1073741824.0 / static_cast<double>(snap_total), 0.0, 128.0)));

    wait_all();
    const size_t scratch_bytes_c0 = cards[0]->bytes_allocated - weights_bytes_c0 - mamba_bytes_c0 - kv_bytes_c0;
    std::fprintf(stderr,
                 "nemotron_h: ready (52L: %dM+%dE+%d*; MoE=%d nvfp4/%d iq3s/%d iq2s/%d iq2xs/%d iq2xxs; tp=%d) "
                 "VRAM/card: weights=%.3f + mamba=%.3f + kv=%.3f + scratch=%.3f = %.3f GiB\n",
                 n_mamba, n_moe, n_attn, n_nvfp4, n_iq3s, n_iq2s, n_iq2xs, n_iq2xxs, nc,
                 static_cast<double>(weights_bytes_c0) / 1073741824.0,
                 static_cast<double>(mamba_bytes_c0) / 1073741824.0,
                 static_cast<double>(kv_bytes_c0) / 1073741824.0,
                 static_cast<double>(scratch_bytes_c0) / 1073741824.0,
                 static_cast<double>(cards[0]->bytes_allocated) / 1073741824.0);
  }

  ~Impl() {
    wait_all();
    decode_graphs.clear();
    verify_graphs.clear();
    dflash.reset();
    sampler.free_all();
    for (auto &cd : cards) {
      if (!cd) continue;
      cd->side_q.reset();
      for (void *p : cd->mem) fab->release(p);
      cd->mem.clear();
    }
    for (void *p : host_mem) fab->release(p);
    host_mem.clear();
    split_host.reset();
    cards.clear();
    fab.reset();
    loader.reset();
  }

  bool has_active_vision_slot(int slot) const {
    return vision_store != nullptr && slot >= 0 && slot < opt.slots &&
           !slot_vis[static_cast<size_t>(slot)].empty();
  }

  void apply_post_vision_to_dnorm(const int *row_slots, int rows, const int *row_positions) {
    if (!vision_store || rows <= 0 || !row_slots || !row_positions) return;
    bool any = false;
    for (int r = 0; r < rows; ++r) {
      const int sl = row_slots[r];
      if (has_active_vision_slot(sl) && row_positions[r] >= slot_vis_first_pos[static_cast<size_t>(sl)]) {
        any = true;
        break;
      }
    }
    if (!any) return;

    // Ensure all cards (including TP2 graph launches) have completed writing d_norm before D2H/H2D.
    wait_all();

    const int H = cfg.hidden;
    const size_t total_elems = static_cast<size_t>(rows) * static_cast<size_t>(H);
    vis_h_in.resize(total_elems);
    vis_h_out.resize(total_elems);
    cards[0]->q->memcpy(vis_h_in.data(), cards[0]->d_norm, total_elems * sizeof(uint16_t)).wait();
    std::memcpy(vis_h_out.data(), vis_h_in.data(), total_elems * sizeof(uint16_t));

    int r = 0;
    while (r < rows) {
      const int sl = row_slots[r];
      const bool active = has_active_vision_slot(sl) &&
                          row_positions[r] >= slot_vis_first_pos[static_cast<size_t>(sl)];
      if (!active) { ++r; continue; }
      const int r0 = r;
      ++r;
      while (r < rows && row_slots[r] == sl &&
             row_positions[r] >= slot_vis_first_pos[static_cast<size_t>(sl)]) {
        ++r;
      }
      const auto &sv = slot_vis[static_cast<size_t>(sl)];
      std::vector<const CachedVisualKV *> kv_ptrs;
      kv_ptrs.reserve(sv.size());
      for (const auto &sp : sv) kv_ptrs.push_back(sp.get());
      vision_store->graft().forward_from_kv(
          vis_h_in.data() + static_cast<size_t>(r0) * static_cast<size_t>(H),
          r - r0, kv_ptrs,
          vis_h_out.data() + static_cast<size_t>(r0) * static_cast<size_t>(H),
          &slot_vis_sa[static_cast<size_t>(sl)]);
    }

    for (int c = 0; c < nc; ++c) {
      cards[static_cast<size_t>(c)]->q->memcpy(cards[static_cast<size_t>(c)]->d_norm,
                                               vis_h_out.data(), total_elems * sizeof(uint16_t));
    }
    wait_all();
  }

  size_t conv_slot_bytes() const { return static_cast<size_t>(3) * c_dim_c * sizeof(bf16); }
  size_t ssm_slot_bytes() const { return static_cast<size_t>(mh_c) * cfg.mamba_head_dim * cfg.ssm_state_size * sizeof(float); }
  size_t snap_bytes(int c) const {
    return cards[static_cast<size_t>(c)]->mamba_ssm_states.size() * (conv_slot_bytes() + ssm_slot_bytes()) +
           (dflash ? dflash->ring_slot_bytes(c) : 0);
  }

  // A slot's Mamba-2 states and drafter rings into a snapshot (save) or back from it.
  void copy_state(int slot, Snap &s, bool save) {
    if (dflash) dflash->settle(slot, save ? std::numeric_limits<int64_t>::max() : 0);
    wait_all();
    for (int c = 0; c < nc; ++c) {
      Card &K = *cards[static_cast<size_t>(c)];
      uint8_t *h = s.host[static_cast<size_t>(c)];
      auto cp = [&](void *base, size_t bytes) {
        uint8_t *dev = static_cast<uint8_t *>(base) + static_cast<size_t>(slot) * bytes;
        if (save) K.q->memcpy(h, dev, bytes);
        else K.q->memcpy(dev, h, bytes);
        h += bytes;
      };
      for (size_t m = 0; m < K.mamba_ssm_states.size(); ++m) {
        cp(K.mamba_conv_states[m], conv_slot_bytes());
        cp(K.mamba_ssm_states[m], ssm_slot_bytes());
      }
      if (dflash) dflash->ring_copy(c, *K.q, slot, h, save);
    }
    wait_all();
  }

  // Slot's KV rows [0, n) on card c: every attention layer's K codes, K scales, V codes and V scales.
  std::vector<std::pair<uint8_t *, size_t>> kv_pieces(int c, int slot, int n) const {
    const size_t rows = static_cast<size_t>(n) * static_cast<size_t>(kvh_c);
    const size_t at = static_cast<size_t>(slot) * static_cast<size_t>(opt.context) * static_cast<size_t>(kvh_c);
    const size_t cs = (opt.kv_mode == 1) ? 64u : 128u, ss = ((opt.kv_mode == 1) ? 8u : 1u) * sizeof(sycl::half);
    std::vector<std::pair<uint8_t *, size_t>> v;
    for (const auto &kv : cards[static_cast<size_t>(c)]->kv_layers) {
      v.emplace_back(kv.k_codes + at * cs, rows * cs);
      v.emplace_back(reinterpret_cast<uint8_t *>(kv.k_scales) + at * ss, rows * ss);
      v.emplace_back(kv.v_codes + at * cs, rows * cs);
      v.emplace_back(reinterpret_cast<uint8_t *>(kv.v_scales) + at * ss, rows * ss);
    }
    return v;
  }

  // KV rows [0, n), slot src to slot dst.
  void copy_kv(int dst, int src, int n) {
    for (int c = 0; c < nc; ++c) {
      const auto d = kv_pieces(c, dst, n), s = kv_pieces(c, src, n);
      for (size_t i = 0; i < d.size(); ++i) cards[static_cast<size_t>(c)]->q->memcpy(d[i].first, s[i].first, d[i].second);
    }
    wait_all();
  }

  // The disk tier. A record: every card's snapshot bytes, then every card's KV rows, through one pinned bounce buffer.
  static constexpr size_t kSpillBounce = size_t{32} << 20;
  model::KvSpill spill;
  uint8_t *spill_bounce = nullptr;
  uint64_t spill_tag = 0;
  size_t spill_bytes(int pos) const {
    size_t b = 0;
    for (int c = 0; c < nc; ++c) {
      b += snap_bytes(c);
      for (const auto &[p, n] : kv_pieces(c, 0, pos)) b += n;
    }
    return b;
  }
  // f(bounce, bytes) between the card and the file, bounce by bounce: after the copy off the card (save) or before the
  // copy onto it. false = f failed.
  template <class F>
  bool spill_kv(int slot, int pos, bool save, F &&f) {
    for (int c = 0; c < nc; ++c) {
      sycl::queue &q = *cards[static_cast<size_t>(c)]->q;
      for (const auto &[p, n] : kv_pieces(c, slot, pos))
        for (size_t at = 0; at < n; at += kSpillBounce) {
          const size_t k = std::min(kSpillBounce, n - at);
          if (save) q.memcpy(spill_bounce, p + at, k).wait_and_throw();
          if (!f(spill_bounce, k)) return false;
          if (!save) q.memcpy(p + at, spill_bounce, k).wait_and_throw();
        }
    }
    return true;
  }

  void reset_slot(int slot) {
    slot_pos[static_cast<size_t>(slot)] = 0;
    slot_vis[static_cast<size_t>(slot)].clear();
    slot_vis_first_pos[static_cast<size_t>(slot)] = std::numeric_limits<int>::max();
    slot_vis_sa[static_cast<size_t>(slot)].clear();
    slot_vis_sa_pre_verify_len[static_cast<size_t>(slot)] = -1;
    const size_t conv_slot_elems = static_cast<size_t>(3) * c_dim_c;
    const size_t ssm_slot_elems = static_cast<size_t>(mh_c) * cfg.mamba_head_dim * cfg.ssm_state_size;
    for (int c = 0; c < nc; ++c) {
      Card &K = *cards[static_cast<size_t>(c)];
      auto &q = *K.q;
      for (size_t m = 0; m < K.mamba_conv_states.size(); ++m) {
        q.memset(K.mamba_conv_states[m] + static_cast<size_t>(slot) * conv_slot_elems, 0, conv_slot_elems * sizeof(bf16));
        q.memset(K.mamba_ssm_states[m] + static_cast<size_t>(slot) * ssm_slot_elems, 0, ssm_slot_elems * sizeof(float));
      }
    }
    if (dflash) dflash->settle(slot, 0);
    if (graft) graft->reset_slot(slot);
  }

  void allreduce_add_decode(int rows, int &parity) {
    const int H = cfg.hidden;
    const int64_t rH = static_cast<int64_t>(rows) * H;
    if (nc == 1) {
      k_add_residual_f32(*cards[0]->q, cards[0]->d_h, cards[0]->d_out_f32, rH);
      return;
    }
    const int p = parity;
    parity ^= 1;
    for (int c = 0; c < 2; ++c) {
      Card &K = *cards[static_cast<size_t>(c)];
      kernels::pair_reduce(*K.q, rows, H, K.d_out_f32, &K.pw, p, K.d_ar_bf16);
      k_add_residual_bf16(*K.q, K.d_h, K.d_ar_bf16, rH);
    }
  }

  void allreduce_add_prefill(int rows) {
    const int H = cfg.hidden;
    const int64_t rH = static_cast<int64_t>(rows) * H;
    if (nc == 1) {
      k_add_residual_f32(*cards[0]->q, cards[0]->d_h, cards[0]->d_out_f32, rH);
      return;
    }
    if (bcs_pf_on && rows >= kernels::kPairSplitMinRows) {
      sycl::queue *qs[2] = {cards[0]->q, cards[1]->q};
      sycl::queue *sides[2] = {cards[0]->side_q.get(), cards[1]->side_q.get()};
      const float *parts[2] = {cards[0]->d_out_f32, cards[1]->d_out_f32};
      bf16 *outs[2] = {cards[0]->d_ar_bf16, cards[1]->d_ar_bf16};
      const kernels::PairSplit sps[2] = {cards[0]->pf_split, cards[1]->pf_split};
      split_seq = kernels::pair_split_next_seq(split_seq);
      kernels::pair_split_rows(qs, rows, H, parts, outs, sps, split_seq, nullptr, sides);
      for (int c = 0; c < 2; ++c) {
        Card &K = *cards[static_cast<size_t>(c)];
        k_add_residual_bf16(*K.q, K.d_h, K.d_ar_bf16, rH);
      }
      return;
    }
    const int p = pf_parity;
    pf_parity ^= 1;
    for (int c = 0; c < 2; ++c) {
      Card &K = *cards[static_cast<size_t>(c)];
      kernels::pair_reduce_rows(*K.q, rows, H, K.d_out_f32, &K.pf_pw, p, K.d_ar_bf16);
      k_add_residual_bf16(*K.q, K.d_h, K.d_ar_bf16, rH);
    }
  }

  void maybe_dump_tap(const char *tag, int rows) {
    if (!dump_taps || dumped_taps) return;
    wait_all();
    const int H = cfg.hidden;
    std::vector<bf16> h(static_cast<size_t>(H));
    cards[0]->q->memcpy(h.data(), cards[0]->d_h + static_cast<size_t>(rows - 1) * H,
                        static_cast<size_t>(H) * sizeof(bf16)).wait();
    double l2 = 0.0;
    for (int i = 0; i < H; ++i) {
      const double v = static_cast<float>(h[static_cast<size_t>(i)]);
      l2 += v * v;
    }
    std::fprintf(stderr, "[TAP] %-8s l2=%.4f first4=[%.4f, %.4f, %.4f, %.4f]\n",
                 tag, std::sqrt(l2), static_cast<float>(h[0]), static_cast<float>(h[1]),
                 static_cast<float>(h[2]), static_cast<float>(h[3]));
  }

  // Single-slot prefill forward body (rows = 1..max_b).
  void forward_prefill_chunk(int slot, const int32_t *tokens_host, int rows, int pos0, bool compute_last_logits) {
    const int H = cfg.hidden;
    const size_t conv_slot_elems = static_cast<size_t>(3) * c_dim_c;
    const size_t ssm_slot_elems = static_cast<size_t>(mh_c) * cfg.mamba_head_dim * cfg.ssm_state_size;
    const int64_t rH = static_cast<int64_t>(rows) * H;
    const bool graft_on = (graft != nullptr && graft->alpha() != 0.0f);
    const bool do_prof = prof_on && (rows >= 128) && (prof_printed_pf < 4);
    double t_emb = 0, t_mamba_p = 0, t_mamba_k = 0, t_attn_p = 0, t_attn_fa = 0, t_moe_r = 0, t_moe_s = 0, t_ar = 0, t_lm = 0;
    auto mark = [&](double &acc, auto &&fn) {
      if (!do_prof) { fn(); return; }
      wait_all();
      const auto t0 = std::chrono::steady_clock::now();
      fn();
      wait_all();
      acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    if (pos0 == 0) {
      slot_vis[static_cast<size_t>(slot)].clear();
      slot_vis_first_pos[static_cast<size_t>(slot)] = std::numeric_limits<int>::max();
      slot_vis_sa[static_cast<size_t>(slot)].clear();
      slot_vis_sa_pre_verify_len[static_cast<size_t>(slot)] = -1;
    }
    bool has_vis = false;
    std::vector<int32_t> clean_toks;
    if (vision_store) {
      const int32_t V = cfg.vocab;
      for (int r = 0; r < rows; ++r) {
        if (tokens_host[r] >= V) { has_vis = true; break; }
      }
      if (has_vis) {
        clean_toks.resize(static_cast<size_t>(rows));
        const int32_t sub_tok = vision_store->substitute_token_id();
        auto &sv = slot_vis[static_cast<size_t>(slot)];
        for (int r = 0; r < rows; ++r) {
          if (tokens_host[r] >= V) {
            const int64_t img_slot = static_cast<int64_t>(tokens_host[r]) - V;
            auto kv = vision_store->get_visual_kv(img_slot);
            if (std::find(sv.begin(), sv.end(), kv) == sv.end()) sv.push_back(std::move(kv));
            slot_vis_first_pos[static_cast<size_t>(slot)] =
                std::min(slot_vis_first_pos[static_cast<size_t>(slot)], pos0 + r);
            clean_toks[static_cast<size_t>(r)] = sub_tok;
          } else {
            clean_toks[static_cast<size_t>(r)] = tokens_host[r];
          }
        }
      }
    }

    const int32_t *eff_toks = has_vis ? clean_toks.data() : tokens_host;
    if (graft_on) {
      graft->begin_prefill_chunk(slot, eff_toks, rows);
    }

    mark(t_emb, [&] {
      for (int c = 0; c < nc; ++c) {
        Card &K = *cards[static_cast<size_t>(c)];
        K.q->memcpy(K.d_tok_ids, eff_toks, static_cast<size_t>(rows) * sizeof(int32_t));
        k_embed_q8_0(*K.q, K.emb_q8, K.d_tok_ids, K.d_h, rows, H);
      }
    });

    for (int i = 0; i < cfg.layers; ++i) {
      const LayerKind kind = cfg.layer_kinds[static_cast<size_t>(i)];
      for (int c = 0; c < nc; ++c) {
        Card &K = *cards[static_cast<size_t>(c)];
        k_rmsnorm_bf16(*K.q, K.d_h, K.layers[static_cast<size_t>(i)].norm_w, K.d_norm, rows, H, cfg.rms_eps);
      }

      if (kind == LayerKind::mamba) {
        mark(t_mamba_p, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            run_dense(c, K.d_norm, K.layers[static_cast<size_t>(i)].w_in_proj, K.d_in_proj, rows);
          }
        });
        mark(t_mamba_k, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            const int m = lw.sub_idx;
            k_mamba2_conv1d_silu_prefill(*K.q, K.d_in_proj, lw.conv_w, lw.conv_b,
                                         K.mamba_conv_states[static_cast<size_t>(m)] + static_cast<size_t>(slot) * conv_slot_elems,
                                         K.d_xbc_act, rows, d_in_c, c_dim_c, in_dim_c);
            k_mamba2_ssm_esimd_prefill(*K.q, K.d_in_proj, K.d_xbc_act, lw.A_neg, lw.D_vec, lw.dt_bias,
                                       K.mamba_ssm_states[static_cast<size_t>(m)] + static_cast<size_t>(slot) * ssm_slot_elems,
                                       K.d_mamba_y, rows, mh_c, cfg.mamba_head_dim, cfg.ssm_state_size,
                                       ng_c, in_dim_c, cfg.time_step_min);
            k_mamba2_gated_rmsnorm(*K.q, K.d_mamba_y, K.d_in_proj, lw.mamba_norm_w, K.d_proj_in,
                                   rows, d_in_c, ng_c, in_dim_c, cfg.rms_eps);
          }
        });
        mark(t_mamba_p, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            run_dense(c, K.d_proj_in, K.layers[static_cast<size_t>(i)].w_out_proj, K.d_out_f32, rows);
          }
        });
        mark(t_ar, [&] { allreduce_add_prefill(rows); });
      } else if (kind == LayerKind::attention) {
        mark(t_attn_p, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            run_dense(c, K.d_norm, lw.w_qkv, K.d_in_proj, rows);
            k_kv_write_prefill(*K.q, K.d_in_proj, K.kv_layers[static_cast<size_t>(lw.sub_idx)],
                               slot, pos0, rows, opt.context, qh_c, kvh_c, cfg.head_dim, opt.kv_mode);
          }
        });
        mark(t_attn_fa, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            k_nope_gqa_prefill(*K.q, K.d_in_proj, K.kv_layers[static_cast<size_t>(lw.sub_idx)],
                               K.attn_sc, K.d_proj_in, slot, pos0, rows, opt.context,
                               qh_c, kvh_c, cfg.head_dim, opt.kv_mode, nullptr, fa_xmx_on);
          }
        });
        mark(t_attn_p, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            run_dense(c, K.d_proj_in, K.layers[static_cast<size_t>(i)].w_o_proj, K.d_out_f32, rows);
          }
        });
        mark(t_ar, [&] { allreduce_add_prefill(rows); });
      } else {
        mark(t_moe_r, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            k_bf16_gemm_f32(*K.q, K.d_norm, lw.router_w, K.d_router_f, rows, cfg.n_experts, H);
            k_nemotron_router_topk(*K.q, K.d_router_f, lw.router_bias, K.d_topk_ids, K.d_topk_w,
                                   rows, cfg.n_experts, cfg.topk, cfg.norm_topk_prob, cfg.routed_scaling_factor);
            if (lw.moe_fmt == MoeFmt::nvfp4) {
              k_moe_nvfp4_forward(*K.q, K.d_norm, K.d_topk_ids, K.d_topk_w,
                                  lw.up_w, lw.up_s, lw.up_amax, lw.dn_w, lw.dn_s, lw.dn_amax,
                                  K.d_moe_act, K.d_moe_out, &K.moe_sc, rows, H, cfg.moe_inter, cfg.topk,
                                  stream_l2, K.e_beg, K.e_end);
            } else {
              k_moe_iq_forward(*K.q, lw.moe_fmt, K.d_norm, K.d_topk_ids, K.d_topk_w,
                               lw.up_iq, lw.dn_iq,
                               (lw.moe_fmt == MoeFmt::iq3s ? K.iq3s_grid_d : (lw.moe_fmt == MoeFmt::iq2s ? K.iq2s_grid_d : (lw.moe_fmt == MoeFmt::iq2xs ? K.iq2xs_grid_d : K.iq2xxs_grid_d))),
                               K.iq2xs_signs_d, K.d_moe_act, K.d_moe_out, &K.moe_sc,
                               rows, H, cfg.moe_inter, cfg.topk, stream_l2, K.e_beg, K.e_end);
            }
          }
        });
        mark(t_moe_s, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            run_dense(c, K.d_norm, lw.w_sh_up, K.d_in_proj, rows);
            k_relu2_f32_to_bf16(*K.q, K.d_in_proj, K.d_proj_in, static_cast<int64_t>(rows) * sh_inter_c);
            run_dense(c, K.d_proj_in, lw.w_sh_dn, K.d_out_f32, rows);
          }
        });
        mark(t_ar, [&] {
          if (nc == 1) {
            k_add_moe_residual(*cards[0]->q, cards[0]->d_h, cards[0]->d_moe_out, cards[0]->d_out_f32, rH);
          } else {
            for (int c = 0; c < 2; ++c) {
              Card &K = *cards[static_cast<size_t>(c)];
              k_sum_routed_shared_f32(*K.q, K.d_moe_out, K.d_out_f32, K.d_out_f32, rH);
            }
            allreduce_add_prefill(rows);
          }
        });
      }

      // Layer-1 DeepSeek Engram Graft: right after L0 Mamba-2 (before L1 MoE)
      if (i == 0 && graft_on) {
        std::vector<bf16 *> h_devs(static_cast<size_t>(nc));
        for (int c = 0; c < nc; ++c) h_devs[static_cast<size_t>(c)] = cards[static_cast<size_t>(c)]->d_h;
        graft->apply_prefill_tiled(h_devs, rows);
      }

      // DBlaze-Cascade-3 feature capture
      if (dflash && df_feat_at[static_cast<size_t>(i)] >= 0) {
        const int fj = df_feat_at[static_cast<size_t>(i)];
        for (int c = 0; c < nc; ++c) {
          Card &K = *cards[static_cast<size_t>(c)];
          dflash->capture(c, *K.q, fj, K.d_h, rows, dflash->prefill_features(c));
        }
      }

      if (dump_taps && !dumped_taps) {
        if (i == 0) maybe_dump_tap("L0_mamba", rows);
        else if (i == 1) maybe_dump_tap("L1_moe", rows);
        else if (i == 5) maybe_dump_tap("L5_attn", rows);
        else if (i == 51) maybe_dump_tap("L51_moe", rows);
      }
    }

    if (compute_last_logits) {
      mark(t_lm, [&] {
        for (int c = 0; c < nc; ++c) {
          Card &K = *cards[static_cast<size_t>(c)];
          k_rmsnorm_bf16(*K.q, K.d_h + static_cast<size_t>(rows - 1) * H, K.final_norm, K.d_norm, 1, H, cfg.rms_eps);
        }
        if (has_active_vision_slot(slot)) {
          const int last_pos = pos0 + rows - 1;
          apply_post_vision_to_dnorm(&slot, 1, &last_pos);
        }
        for (int c = 0; c < nc; ++c) {
          Card &K = *cards[static_cast<size_t>(c)];
          kernels::dense_gemm(*K.q, 1, K.d_norm, K.lm_head, K.d_logits);
        }
      });
      if (dump_taps && !dumped_taps) {
        wait_all();
        std::vector<bf16> nf(static_cast<size_t>(H));
        cards[0]->q->memcpy(nf.data(), cards[0]->d_norm, static_cast<size_t>(H) * sizeof(bf16)).wait();
        double l2 = 0.0;
        for (int j = 0; j < H; ++j) {
          const double v = static_cast<float>(nf[static_cast<size_t>(j)]);
          l2 += v * v;
        }
        std::fprintf(stderr, "[TAP] norm_f   l2=%.4f first4=[%.4f, %.4f, %.4f, %.4f]\n",
                     std::sqrt(l2), static_cast<float>(nf[0]), static_cast<float>(nf[1]),
                     static_cast<float>(nf[2]), static_cast<float>(nf[3]));
        dumped_taps = true;
      }
    }

    // Feed DBlaze-Cascade-3 context ring for this prefill chunk
    if (dflash) {
      std::vector<DFlash::Lend> lend(static_cast<size_t>(nc));
      for (int c = 0; c < nc; ++c) {
        Card &K = *cards[static_cast<size_t>(c)];
        lend[static_cast<size_t>(c)].t = K.d_norm;
        lend[static_cast<size_t>(c)].tn = K.d_moe_out;
        lend[static_cast<size_t>(c)].part = K.df_part;
        lend[static_cast<size_t>(c)].ykv = K.df_ykv;
        lend[static_cast<size_t>(c)].wire = (nc == 2) ? &K.pf_pw : nullptr;
      }
      const int p = pf_parity;
      if (nc == 2) pf_parity ^= 1;
      dflash->prefill_ctx(rows, pos0, slot, lend, p);
    }

    if (do_prof) {
      ++prof_printed_pf;
      const double tot = t_emb + t_mamba_p + t_mamba_k + t_attn_p + t_attn_fa + t_moe_r + t_moe_s + t_ar + t_lm;
      std::fprintf(stderr,
                   "[PROF prefill rows=%d pos0=%d] tot=%.1fms (emb=%.1f mamba_p=%.1f mamba_k=%.1f "
                   "attn_p=%.1f attn_fa=%.1f moe_r=%.1f moe_s=%.1f ar=%.1f lm=%.1f)\n",
                   rows, pos0, tot, t_emb, t_mamba_p, t_mamba_k, t_attn_p, t_attn_fa,
                   t_moe_r, t_moe_s, t_ar, t_lm);
    }
  }

  // Multi-slot batched 1-token decode body (100% graph-capturable for TP1 & TP2!).
  void forward_decode_body(int n_slots, int seq_hint, bool graft_on, bool run_lm_head = true) {
    const int H = cfg.hidden;
    const int64_t rH = static_cast<int64_t>(n_slots) * H;
    int parity = 0;  // 52 layers = even number of AllReduces -> starts 0, ends 0!
    const bool do_prof = prof_on && (prof_printed_dec < 6);
    double t_emb = 0, t_norm = 0, t_m_proj = 0, t_m_conv = 0, t_m_ssm = 0, t_m_gn = 0;
    double t_a_proj = 0, t_a_kvfa = 0, t_rtr = 0, t_moe_r = 0, t_moe_s = 0, t_ar = 0, t_lm = 0;
    auto mark = [&](double &acc, auto &&fn) {
      if (!do_prof) { fn(); return; }
      wait_all();
      const auto t0 = std::chrono::steady_clock::now();
      fn();
      wait_all();
      acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    mark(t_emb, [&] {
      for (int c = 0; c < nc; ++c) {
        Card &K = *cards[static_cast<size_t>(c)];
        k_embed_q8_0(*K.q, K.emb_q8, K.d_tok_ids, K.d_h, n_slots, H);
      }
    });

    bool norm_ready = false;
    for (int i = 0; i < cfg.layers; ++i) {
      const LayerKind kind = cfg.layer_kinds[static_cast<size_t>(i)];
      if (!norm_ready) {
        mark(t_norm, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            k_rmsnorm_bf16(*K.q, K.d_h, K.layers[static_cast<size_t>(i)].norm_w, K.d_norm, n_slots, H, cfg.rms_eps);
          }
        });
      }
      norm_ready = false;

      if (kind == LayerKind::mamba) {
        mark(t_m_proj, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            kernels::dense_gemm(*K.q, n_slots, K.d_norm, K.layers[static_cast<size_t>(i)].w_in_proj, K.d_in_proj);
          }
        });
        mark(t_m_conv, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            k_mamba2_conv1d_silu_batch(*K.q, K.d_in_proj, lw.conv_w, lw.conv_b,
                                       K.mamba_conv_states[static_cast<size_t>(lw.sub_idx)], K.d_slot_ids,
                                       K.d_xbc_act, n_slots, d_in_c, c_dim_c, in_dim_c);
          }
        });
        mark(t_m_ssm, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            k_mamba2_ssm_esimd_batch(*K.q, K.d_in_proj, K.d_xbc_act, lw.A_neg, lw.D_vec, lw.dt_bias,
                                     K.mamba_ssm_states[static_cast<size_t>(lw.sub_idx)], K.d_slot_ids, K.d_mamba_y,
                                     n_slots, mh_c, cfg.mamba_head_dim, cfg.ssm_state_size,
                                     ng_c, in_dim_c, cfg.time_step_min);
          }
        });
        mark(t_m_gn, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            k_mamba2_gated_rmsnorm(*K.q, K.d_mamba_y, K.d_in_proj, lw.mamba_norm_w, K.d_proj_in,
                                   n_slots, d_in_c, ng_c, in_dim_c, cfg.rms_eps);
          }
        });
        mark(t_m_proj, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            kernels::dense_gemm(*K.q, n_slots, K.d_proj_in, K.layers[static_cast<size_t>(i)].w_out_proj, K.d_out_f32);
          }
        });
        if (fast_verify && nc == 1 && !(i == 0 && graft_on) && H == 2688 && n_slots <= 32) {
          const bf16 *next_nw = (i + 1 < cfg.layers) ? cards[0]->layers[static_cast<size_t>(i + 1)].norm_w : cards[0]->final_norm;
          mark(t_ar, [&] {
            k_add_rmsnorm_bf16(*cards[0]->q, cards[0]->d_h, cards[0]->d_out_f32, next_nw, cards[0]->d_norm, n_slots, H, cfg.rms_eps);
          });
          norm_ready = true;
        } else {
          mark(t_ar, [&] { allreduce_add_decode(n_slots, parity); });
        }
      } else if (kind == LayerKind::attention) {
        mark(t_a_proj, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            kernels::dense_gemm(*K.q, n_slots, K.d_norm, K.layers[static_cast<size_t>(i)].w_qkv, K.d_in_proj);
          }
        });
        mark(t_a_kvfa, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const int a = K.layers[static_cast<size_t>(i)].sub_idx;
            k_kv_write_batch(*K.q, K.d_in_proj, K.kv_layers[static_cast<size_t>(a)],
                             K.d_slot_ids, K.d_slot_pos, n_slots, opt.context,
                             qh_c, kvh_c, cfg.head_dim, opt.kv_mode);
            k_nope_gqa_batch(*K.q, K.d_in_proj, K.kv_layers[static_cast<size_t>(a)],
                             K.attn_sc, K.d_proj_in, K.d_slot_ids, K.d_slot_pos,
                             n_slots, seq_hint, opt.context, qh_c, kvh_c, cfg.head_dim, opt.kv_mode);
          }
        });
        mark(t_a_proj, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            kernels::dense_gemm(*K.q, n_slots, K.d_proj_in, K.layers[static_cast<size_t>(i)].w_o_proj, K.d_out_f32);
          }
        });
        if (fast_verify && nc == 1 && !(i == 0 && graft_on) && H == 2688 && n_slots <= 32) {
          const bf16 *next_nw = (i + 1 < cfg.layers) ? cards[0]->layers[static_cast<size_t>(i + 1)].norm_w : cards[0]->final_norm;
          mark(t_ar, [&] {
            k_add_rmsnorm_bf16(*cards[0]->q, cards[0]->d_h, cards[0]->d_out_f32, next_nw, cards[0]->d_norm, n_slots, H, cfg.rms_eps);
          });
          norm_ready = true;
        } else {
          mark(t_ar, [&] { allreduce_add_decode(n_slots, parity); });
        }
      } else {
        bool all_nvfp4 = fast_verify && (n_slots >= 2) && (n_slots <= 32) &&
                         (cfg.topk == 6) && ((H % 16) == 0) && ((cfg.moe_inter % 16) == 0);
        for (int ci = 0; ci < nc && all_nvfp4; ++ci)
          all_nvfp4 = (cards[static_cast<size_t>(ci)]->layers[static_cast<size_t>(i)].moe_fmt == MoeFmt::nvfp4);
        const bool use_fast_nvfp4 = all_nvfp4;
        mark(t_rtr, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            k_bf16_gemm_f32(*K.q, K.d_norm, lw.router_w, K.d_router_f, n_slots, cfg.n_experts, H);
            if (use_fast_nvfp4) {
              k_nemotron_route_and_bin_small(*K.q, K.d_router_f, lw.router_bias, K.d_topk_ids, K.d_topk_w,
                                             K.moe_sc, n_slots, cfg.n_experts, cfg.topk,
                                             cfg.norm_topk_prob, cfg.routed_scaling_factor, K.e_beg, K.e_end);
            } else {
              k_nemotron_router_topk(*K.q, K.d_router_f, lw.router_bias, K.d_topk_ids, K.d_topk_w,
                                     n_slots, cfg.n_experts, cfg.topk, cfg.norm_topk_prob, cfg.routed_scaling_factor);
            }
          }
        });
        mark(t_moe_r, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            if (use_fast_nvfp4) {
              k_moe_nvfp4_verify_binned(*K.q, K.d_norm, K.d_topk_w,
                                        lw.up_w, lw.up_s, lw.up_amax, lw.dn_w, lw.dn_s, lw.dn_amax,
                                        K.d_moe_act, &K.moe_sc, n_slots, H, cfg.moe_inter, cfg.topk, K.e_end - K.e_beg, moe_stream_binned);
            } else if (lw.moe_fmt == MoeFmt::nvfp4) {
              k_moe_nvfp4_forward(*K.q, K.d_norm, K.d_topk_ids, K.d_topk_w,
                                  lw.up_w, lw.up_s, lw.up_amax, lw.dn_w, lw.dn_s, lw.dn_amax,
                                  K.d_moe_act, K.d_moe_out, &K.moe_sc, n_slots, H, cfg.moe_inter, cfg.topk,
                                  stream_l2, K.e_beg, K.e_end);
            } else {
              k_moe_iq_forward(*K.q, lw.moe_fmt, K.d_norm, K.d_topk_ids, K.d_topk_w,
                               lw.up_iq, lw.dn_iq,
                               (lw.moe_fmt == MoeFmt::iq3s ? K.iq3s_grid_d : (lw.moe_fmt == MoeFmt::iq2s ? K.iq2s_grid_d : (lw.moe_fmt == MoeFmt::iq2xs ? K.iq2xs_grid_d : K.iq2xxs_grid_d))),
                               K.iq2xs_signs_d, K.d_moe_act, K.d_moe_out, &K.moe_sc,
                               n_slots, H, cfg.moe_inter, cfg.topk, stream_l2, K.e_beg, K.e_end);
            }
          }
        });
        mark(t_moe_s, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            kernels::dense_gemm(*K.q, n_slots, K.d_norm, lw.w_sh_up, K.d_in_proj);
            k_relu2_f32_to_bf16(*K.q, K.d_in_proj, K.d_proj_in, static_cast<int64_t>(n_slots) * sh_inter_c);
            kernels::dense_gemm(*K.q, n_slots, K.d_proj_in, lw.w_sh_dn, K.d_out_f32);
          }
        });
        mark(t_ar, [&] {
          if (use_fast_nvfp4) {
            if (nc == 1) {
              Card &K = *cards[0];
              k_moe_reduce_add_resid_f32(*K.q, reinterpret_cast<const float *>(K.moe_sc.w2_part),
                                         K.d_topk_ids, K.d_out_f32, K.d_h, nullptr,
                                         n_slots, H, cfg.topk, K.e_beg, K.e_end, /*add_to_h=*/true);
            } else {
              for (int c = 0; c < 2; ++c) {
                Card &K = *cards[static_cast<size_t>(c)];
                k_moe_reduce_add_resid_f32(*K.q, reinterpret_cast<const float *>(K.moe_sc.w2_part),
                                           K.d_topk_ids, K.d_out_f32, nullptr, K.d_out_f32,
                                           n_slots, H, cfg.topk, K.e_beg, K.e_end, /*add_to_h=*/false);
              }
              allreduce_add_decode(n_slots, parity);
            }
          } else {
            if (nc == 1) {
              k_add_moe_residual(*cards[0]->q, cards[0]->d_h, cards[0]->d_moe_out, cards[0]->d_out_f32, rH);
            } else {
              for (int c = 0; c < 2; ++c) {
                Card &K = *cards[static_cast<size_t>(c)];
                k_sum_routed_shared_f32(*K.q, K.d_moe_out, K.d_out_f32, K.d_out_f32, rH);
              }
              allreduce_add_decode(n_slots, parity);
            }
          }
        });
      }

      if (i == 0 && graft_on) {
        for (int c = 0; c < nc; ++c) {
          Card &K = *cards[static_cast<size_t>(c)];
          graft->apply_layer1_device(c, *K.q, K.d_h, n_slots);
        }
      }
    }

    mark(t_lm, [&] {
      for (int c = 0; c < nc; ++c) {
        Card &K = *cards[static_cast<size_t>(c)];
        if (!norm_ready) k_rmsnorm_bf16(*K.q, K.d_h, K.final_norm, K.d_norm, n_slots, H, cfg.rms_eps);
        if (run_lm_head) kernels::dense_gemm(*K.q, n_slots, K.d_norm, K.lm_head, K.d_logits);
      }
    });

    if (do_prof) {
      ++prof_printed_dec;
      const double tot = t_emb + t_norm + t_m_proj + t_m_conv + t_m_ssm + t_m_gn + t_a_proj + t_a_kvfa + t_rtr + t_moe_r + t_moe_s + t_ar + t_lm;
      std::fprintf(stderr,
                   "[PROF dec rows=%d fast=%d] tot=%.2fms | norm=%.2f m_proj=%.2f m_conv=%.2f m_ssm=%.2f m_gn=%.2f "
                   "a_proj=%.2f a_kvfa=%.2f rtr=%.2f moe_r=%.2f moe_s=%.2f resid=%.2f lm=%.2f emb=%.2f\n",
                   n_slots, fast_verify ? 1 : 0, tot, t_norm, t_m_proj, t_m_conv, t_m_ssm, t_m_gn,
                   t_a_proj, t_a_kvfa, t_rtr, t_moe_r, t_moe_s, t_ar, t_lm, t_emb);
    }
  }

  // Speculative verify forward pass (read-only Mamba-2 state + speculative logs + DFlash feature capture).
  void forward_verify_body(const std::vector<int> &seg_slots, const std::vector<int> &seg_rows,
                           const std::vector<int> &seg_row0, int total_rows, int seq_hint, bool graft_on,
                           bool run_lm_head = true) {
    const int H = cfg.hidden;
    const int64_t rH = static_cast<int64_t>(total_rows) * H;
    const size_t conv_slot_elems = static_cast<size_t>(3) * c_dim_c;
    const size_t ssm_slot_elems = static_cast<size_t>(mh_c) * cfg.mamba_head_dim * cfg.ssm_state_size;
    const size_t conv_ver_slot = static_cast<size_t>(kMaxSpecRows) * c_dim_c;
    const size_t dt_ver_slot = static_cast<size_t>(kMaxSpecRows) * mh_c;

    const bool do_prof = prof_on && (prof_printed_ver < 10);
    double t_emb = 0, t_norm = 0, t_m_proj = 0, t_m_conv = 0, t_m_ssm = 0, t_m_gn = 0;
    double t_a_proj = 0, t_a_kvfa = 0, t_rtr = 0, t_moe_r = 0, t_moe_s = 0, t_ar = 0, t_lm = 0, t_df = 0;
    auto mark = [&](double &acc, auto &&fn) {
      if (!do_prof) { fn(); return; }
      wait_all();
      const auto t0 = std::chrono::steady_clock::now();
      fn();
      wait_all();
      acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    int parity = 0;
    mark(t_emb, [&] {
      for (int c = 0; c < nc; ++c) {
        Card &K = *cards[static_cast<size_t>(c)];
        k_embed_q8_0(*K.q, K.emb_q8, K.d_tok_ids, K.d_h, total_rows, H);
      }
    });

    bool norm_ready = false;
    for (int i = 0; i < cfg.layers; ++i) {
      const LayerKind kind = cfg.layer_kinds[static_cast<size_t>(i)];
      if (!norm_ready) {
        mark(t_norm, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            k_rmsnorm_bf16(*K.q, K.d_h, K.layers[static_cast<size_t>(i)].norm_w, K.d_norm, total_rows, H, cfg.rms_eps);
          }
        });
      }
      norm_ready = false;

      if (kind == LayerKind::mamba) {
        mark(t_m_proj, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            kernels::dense_gemm(*K.q, total_rows, K.d_norm, K.layers[static_cast<size_t>(i)].w_in_proj, K.d_in_proj);
          }
        });
        mark(t_m_conv, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            const int m = lw.sub_idx;
            for (size_t s = 0; s < seg_slots.size(); ++s) {
              const int sl = seg_slots[s];
              const int sr = seg_rows[s];
              const int r0 = seg_row0[s];
              const bool use_direct_xbc = fast_verify && !K.mamba_xbc_ver.empty() &&
                                          sl >= 0 && sl < opt.slots && sr <= kMaxSpecRows;
              float *xbc_dst = use_direct_xbc
                                   ? (K.mamba_xbc_ver[static_cast<size_t>(m)] + static_cast<size_t>(sl) * conv_ver_slot)
                                   : (K.d_xbc_act + static_cast<size_t>(r0) * c_dim_c);
              k_mamba2_conv1d_silu_spec(*K.q, K.d_in_proj + static_cast<size_t>(r0) * in_dim_c,
                                        lw.conv_w, lw.conv_b,
                                        K.mamba_conv_states[static_cast<size_t>(m)] + static_cast<size_t>(sl) * conv_slot_elems,
                                        K.mamba_conv_ver[static_cast<size_t>(m)] + static_cast<size_t>(sl) * conv_ver_slot,
                                        xbc_dst,
                                        sr, d_in_c, c_dim_c, in_dim_c);
            }
          }
        });
        mark(t_m_ssm, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            const int m = lw.sub_idx;
            for (size_t s = 0; s < seg_slots.size(); ++s) {
              const int sl = seg_slots[s];
              const int sr = seg_rows[s];
              const int r0 = seg_row0[s];
              const bool use_direct_xbc = fast_verify && !K.mamba_xbc_ver.empty() &&
                                          sl >= 0 && sl < opt.slots && sr <= kMaxSpecRows;
              float *xbc_ver = (!K.mamba_xbc_ver.empty() && sl >= 0 && sl < opt.slots && sr <= kMaxSpecRows)
                                   ? (K.mamba_xbc_ver[static_cast<size_t>(m)] + static_cast<size_t>(sl) * conv_ver_slot)
                                   : nullptr;
              const float *xbc_src = use_direct_xbc ? xbc_ver : (K.d_xbc_act + static_cast<size_t>(r0) * c_dim_c);
              k_mamba2_ssm_esimd_spec(*K.q, K.d_in_proj + static_cast<size_t>(r0) * in_dim_c,
                                      xbc_src,
                                      lw.A_neg, lw.D_vec, lw.dt_bias,
                                      K.mamba_ssm_states[static_cast<size_t>(m)] + static_cast<size_t>(sl) * ssm_slot_elems,
                                      K.mamba_dt_ver[static_cast<size_t>(m)] + static_cast<size_t>(sl) * dt_ver_slot,
                                      use_direct_xbc ? nullptr : xbc_ver,
                                      K.d_mamba_y + static_cast<size_t>(r0) * d_in_c,
                                      sr, mh_c, cfg.mamba_head_dim, cfg.ssm_state_size,
                                      ng_c, in_dim_c, cfg.time_step_min);
            }
          }
        });
        mark(t_m_gn, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            k_mamba2_gated_rmsnorm(*K.q, K.d_mamba_y, K.d_in_proj, lw.mamba_norm_w, K.d_proj_in,
                                   total_rows, d_in_c, ng_c, in_dim_c, cfg.rms_eps);
          }
        });
        mark(t_m_proj, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            kernels::dense_gemm(*K.q, total_rows, K.d_proj_in, K.layers[static_cast<size_t>(i)].w_out_proj, K.d_out_f32);
          }
        });
        if (fast_verify && nc == 1 && !(i == 0 && graft_on) && H == 2688 && total_rows <= 32) {
          const bf16 *next_nw = (i + 1 < cfg.layers) ? cards[0]->layers[static_cast<size_t>(i + 1)].norm_w : cards[0]->final_norm;
          mark(t_ar, [&] {
            k_add_rmsnorm_bf16(*cards[0]->q, cards[0]->d_h, cards[0]->d_out_f32, next_nw, cards[0]->d_norm, total_rows, H, cfg.rms_eps);
          });
          norm_ready = true;
        } else {
          mark(t_ar, [&] { allreduce_add_decode(total_rows, parity); });
        }
      } else if (kind == LayerKind::attention) {
        mark(t_a_proj, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            kernels::dense_gemm(*K.q, total_rows, K.d_norm, K.layers[static_cast<size_t>(i)].w_qkv, K.d_in_proj);
          }
        });
        mark(t_a_kvfa, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const int a = K.layers[static_cast<size_t>(i)].sub_idx;
            k_kv_write_batch(*K.q, K.d_in_proj, K.kv_layers[static_cast<size_t>(a)],
                             K.d_slot_ids, K.d_slot_pos, total_rows, opt.context,
                             qh_c, kvh_c, cfg.head_dim, opt.kv_mode);
            k_nope_gqa_batch(*K.q, K.d_in_proj, K.kv_layers[static_cast<size_t>(a)], K.attn_sc,
                             K.d_proj_in, K.d_slot_ids, K.d_slot_pos, total_rows, seq_hint, opt.context,
                             qh_c, kvh_c, cfg.head_dim, opt.kv_mode);
          }
        });
        mark(t_a_proj, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            kernels::dense_gemm(*K.q, total_rows, K.d_proj_in, K.layers[static_cast<size_t>(i)].w_o_proj, K.d_out_f32);
          }
        });
        if (fast_verify && nc == 1 && !(i == 0 && graft_on) && H == 2688 && total_rows <= 32) {
          const bf16 *next_nw = (i + 1 < cfg.layers) ? cards[0]->layers[static_cast<size_t>(i + 1)].norm_w : cards[0]->final_norm;
          mark(t_ar, [&] {
            k_add_rmsnorm_bf16(*cards[0]->q, cards[0]->d_h, cards[0]->d_out_f32, next_nw, cards[0]->d_norm, total_rows, H, cfg.rms_eps);
          });
          norm_ready = true;
        } else {
          mark(t_ar, [&] { allreduce_add_decode(total_rows, parity); });
        }
      } else {
        bool all_nvfp4 = fast_verify && (total_rows >= 2) && (total_rows <= 32) &&
                         (cfg.topk == 6) && ((H % 16) == 0) && ((cfg.moe_inter % 16) == 0);
        for (int ci = 0; ci < nc && all_nvfp4; ++ci)
          all_nvfp4 = (cards[static_cast<size_t>(ci)]->layers[static_cast<size_t>(i)].moe_fmt == MoeFmt::nvfp4);
        const bool use_fast_nvfp4 = all_nvfp4;
        mark(t_rtr, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            k_bf16_gemm_f32(*K.q, K.d_norm, lw.router_w, K.d_router_f, total_rows, cfg.n_experts, H);
            if (use_fast_nvfp4) {
              k_nemotron_route_and_bin_small(*K.q, K.d_router_f, lw.router_bias, K.d_topk_ids, K.d_topk_w,
                                             K.moe_sc, total_rows, cfg.n_experts, cfg.topk,
                                             cfg.norm_topk_prob, cfg.routed_scaling_factor, K.e_beg, K.e_end);
            } else {
              k_nemotron_router_topk(*K.q, K.d_router_f, lw.router_bias, K.d_topk_ids, K.d_topk_w,
                                     total_rows, cfg.n_experts, cfg.topk, cfg.norm_topk_prob, cfg.routed_scaling_factor);
            }
          }
        });
        mark(t_moe_r, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            if (use_fast_nvfp4) {
              k_moe_nvfp4_verify_binned(*K.q, K.d_norm, K.d_topk_w,
                                        lw.up_w, lw.up_s, lw.up_amax, lw.dn_w, lw.dn_s, lw.dn_amax,
                                        K.d_moe_act, &K.moe_sc, total_rows, H, cfg.moe_inter, cfg.topk, K.e_end - K.e_beg, moe_stream_binned);
            } else if (lw.moe_fmt == MoeFmt::nvfp4) {
              k_moe_nvfp4_forward(*K.q, K.d_norm, K.d_topk_ids, K.d_topk_w,
                                  lw.up_w, lw.up_s, lw.up_amax, lw.dn_w, lw.dn_s, lw.dn_amax,
                                  K.d_moe_act, K.d_moe_out, &K.moe_sc, total_rows, H, cfg.moe_inter, cfg.topk,
                                  stream_l2, K.e_beg, K.e_end);
            } else {
              k_moe_iq_forward(*K.q, lw.moe_fmt, K.d_norm, K.d_topk_ids, K.d_topk_w,
                               lw.up_iq, lw.dn_iq,
                               (lw.moe_fmt == MoeFmt::iq3s ? K.iq3s_grid_d : (lw.moe_fmt == MoeFmt::iq2s ? K.iq2s_grid_d : (lw.moe_fmt == MoeFmt::iq2xs ? K.iq2xs_grid_d : K.iq2xxs_grid_d))),
                               K.iq2xs_signs_d, K.d_moe_act, K.d_moe_out, &K.moe_sc,
                               total_rows, H, cfg.moe_inter, cfg.topk, stream_l2, K.e_beg, K.e_end);
            }
          }
        });
        mark(t_moe_s, [&] {
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            const auto &lw = K.layers[static_cast<size_t>(i)];
            kernels::dense_gemm(*K.q, total_rows, K.d_norm, lw.w_sh_up, K.d_in_proj);
            k_relu2_f32_to_bf16(*K.q, K.d_in_proj, K.d_proj_in, static_cast<int64_t>(total_rows) * sh_inter_c);
            kernels::dense_gemm(*K.q, total_rows, K.d_proj_in, lw.w_sh_dn, K.d_out_f32);
          }
        });
        mark(t_ar, [&] {
          if (use_fast_nvfp4) {
            if (nc == 1) {
              Card &K = *cards[0];
              k_moe_reduce_add_resid_f32(*K.q, reinterpret_cast<const float *>(K.moe_sc.w2_part),
                                         K.d_topk_ids, K.d_out_f32, K.d_h, nullptr,
                                         total_rows, H, cfg.topk, K.e_beg, K.e_end, /*add_to_h=*/true);
            } else {
              for (int c = 0; c < 2; ++c) {
                Card &K = *cards[static_cast<size_t>(c)];
                k_moe_reduce_add_resid_f32(*K.q, reinterpret_cast<const float *>(K.moe_sc.w2_part),
                                           K.d_topk_ids, K.d_out_f32, nullptr, K.d_out_f32,
                                           total_rows, H, cfg.topk, K.e_beg, K.e_end, /*add_to_h=*/false);
              }
              allreduce_add_decode(total_rows, parity);
            }
          } else {
            if (nc == 1) {
              k_add_moe_residual(*cards[0]->q, cards[0]->d_h, cards[0]->d_moe_out, cards[0]->d_out_f32, rH);
            } else {
              for (int c = 0; c < 2; ++c) {
                Card &K = *cards[static_cast<size_t>(c)];
                k_sum_routed_shared_f32(*K.q, K.d_moe_out, K.d_out_f32, K.d_out_f32, rH);
              }
              allreduce_add_decode(total_rows, parity);
            }
          }
        });
      }

      if (i == 0 && graft_on) {
        for (int c = 0; c < nc; ++c) {
          Card &K = *cards[static_cast<size_t>(c)];
          graft->apply_layer1_device(c, *K.q, K.d_h, total_rows);
        }
      }

      if (dflash && df_feat_at[static_cast<size_t>(i)] >= 0) {
        mark(t_df, [&] {
          const int fj = df_feat_at[static_cast<size_t>(i)];
          for (int c = 0; c < nc; ++c) {
            Card &K = *cards[static_cast<size_t>(c)];
            dflash->capture(c, *K.q, fj, K.d_h, total_rows, dflash->step_features(c));
          }
        });
      }
    }

    mark(t_lm, [&] {
      for (int c = 0; c < nc; ++c) {
        Card &K = *cards[static_cast<size_t>(c)];
        if (!norm_ready) k_rmsnorm_bf16(*K.q, K.d_h, K.final_norm, K.d_norm, total_rows, H, cfg.rms_eps);
        if (run_lm_head) kernels::dense_gemm(*K.q, total_rows, K.d_norm, K.lm_head, K.d_logits);
      }
    });

    if (do_prof) {
      ++prof_printed_ver;
      const double tot = t_emb + t_norm + t_m_proj + t_m_conv + t_m_ssm + t_m_gn + t_a_proj + t_a_kvfa + t_rtr + t_moe_r + t_moe_s + t_ar + t_lm + t_df;
      std::fprintf(stderr,
                   "[PROF verify rows=%d fast=%d] tot=%.2fms | norm=%.2f m_proj=%.2f m_conv=%.2f m_ssm=%.2f m_gn=%.2f "
                   "a_proj=%.2f a_kvfa=%.2f rtr=%.2f moe_r=%.2f moe_s=%.2f resid=%.2f lm=%.2f df_cap=%.2f emb=%.2f\n",
                   total_rows, fast_verify ? 1 : 0, tot, t_norm, t_m_proj, t_m_conv, t_m_ssm, t_m_gn,
                   t_a_proj, t_a_kvfa, t_rtr, t_moe_r, t_moe_s, t_ar, t_lm, t_df, t_emb);
    }
  }

  void forward_verify(const std::vector<core::StepModel::SpecSeg> &segs) {
    last_seg_slots.clear();
    last_seg_rows.clear();
    last_seg_pos0.clear();
    last_seg_row0.clear();

    std::vector<const int *> seg_parents;
    int total_rows = 0;
    int max_seq = 0;
    for (const auto &sg : segs) {
      if (sg.slot < 0 || sg.slot >= opt.slots || sg.rows < 1 || sg.rows > kMaxSpecRows)
        throw std::invalid_argument("nemotron_h: invalid verify SpecSeg");
      if (total_rows + sg.rows > max_rows_cap)
        throw std::runtime_error("nemotron_h: verify total_rows exceeds max_rows_cap");
      const int p0 = slot_pos[static_cast<size_t>(sg.slot)];
      if (p0 + sg.rows > opt.context)
        throw std::runtime_error("nemotron_h: context overflow in verify");
      last_seg_slots.push_back(sg.slot);
      last_seg_rows.push_back(sg.rows);
      last_seg_pos0.push_back(p0);
      last_seg_row0.push_back(total_rows);
      seg_parents.push_back(sg.parent);
      for (int r = 0; r < sg.rows; ++r) {
        h_toks[total_rows + r] = sg.tokens[r];
        h_sids[total_rows + r] = sg.slot;
        h_spos[total_rows + r] = p0 + r;
      }
      max_seq = std::max(max_seq, p0 + sg.rows);
      total_rows += sg.rows;
    }
    last_rows = total_rows;
    const int seq_hint = split_bucket_hint(max_seq);
    const bool graft_on = (graft != nullptr && graft->alpha() != 0.0f);
    if (graft_on && total_rows > graft->max_rows())
      throw std::runtime_error("nemotron_h: verify total_rows exceeds engram graft max_rows");
    if (graft_on) {
      graft->begin_verify_segments(last_seg_slots, last_seg_rows, h_toks, seg_parents);
      graft->upload_staged_all(total_rows);
    }

    for (int c = 0; c < nc; ++c) {
      Card &K = *cards[static_cast<size_t>(c)];
      K.q->memcpy(K.d_tok_ids, h_toks, static_cast<size_t>(total_rows) * sizeof(int32_t));
      K.q->memcpy(K.d_slot_ids, h_sids, static_cast<size_t>(total_rows) * sizeof(int32_t));
      K.q->memcpy(K.d_slot_pos, h_spos, static_cast<size_t>(total_rows) * sizeof(int32_t));
    }

    bool vis_active = false;
    if (vision_store) {
      for (int sl : last_seg_slots) {
        if (has_active_vision_slot(sl)) { vis_active = true; break; }
      }
    }
    const bool run_lm_in_body = !vis_active;

    if (graphs_on && segs.size() == 1) {
      const VerGKey gkey{last_seg_slots[0], total_rows, seq_hint, graft_on ? 1 : 0, run_lm_in_body ? 1 : 0};
      auto it = verify_graphs.find(gkey);
      if (it == verify_graphs.end()) {
        wait_all();
        std::vector<sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable>> mods;
        mods.reserve(static_cast<size_t>(nc));
        for (int c = 0; c < nc; ++c) {
          auto &K = *cards[static_cast<size_t>(c)];
          mods.emplace_back(K.q->get_context(), K.q->get_device());
          mods.back().begin_recording(*K.q);
        }
        try {
          forward_verify_body(last_seg_slots, last_seg_rows, last_seg_row0, total_rows, seq_hint, graft_on, run_lm_in_body);
        } catch (...) {
          for (int c = 0; c < nc; ++c) {
            try { mods[static_cast<size_t>(c)].end_recording(*cards[static_cast<size_t>(c)]->q); } catch (...) {}
          }
          throw;
        }
        std::vector<ExecGraph> execs;
        execs.reserve(static_cast<size_t>(nc));
        for (int c = 0; c < nc; ++c) {
          mods[static_cast<size_t>(c)].end_recording(*cards[static_cast<size_t>(c)]->q);
          execs.push_back(mods[static_cast<size_t>(c)].finalize());
        }
        it = verify_graphs.emplace(gkey, std::move(execs)).first;
      }
      for (int c = 0; c < nc; ++c) {
        cards[static_cast<size_t>(c)]->q->ext_oneapi_graph(it->second[static_cast<size_t>(c)]);
      }
    } else {
      forward_verify_body(last_seg_slots, last_seg_rows, last_seg_row0, total_rows, seq_hint, graft_on, run_lm_in_body);
    }

    if (vis_active) {
      for (int sl : last_seg_slots) {
        if (has_active_vision_slot(sl)) {
          slot_vis_sa_pre_verify_len[static_cast<size_t>(sl)] = slot_vis_sa[static_cast<size_t>(sl)].len;
        }
      }
      std::vector<int> row_slots(static_cast<size_t>(total_rows));
      for (size_t s = 0; s < last_seg_slots.size(); ++s) {
        const int r0 = last_seg_row0[s];
        const int nr = last_seg_rows[s];
        for (int r = 0; r < nr; ++r) row_slots[static_cast<size_t>(r0 + r)] = last_seg_slots[s];
      }
      apply_post_vision_to_dnorm(row_slots.data(), total_rows, h_spos);
      for (int c = 0; c < nc; ++c) {
        Card &K = *cards[static_cast<size_t>(c)];
        kernels::dense_gemm(*K.q, total_rows, K.d_norm, K.lm_head, K.d_logits);
      }
    }
    wait_all();
  }
};

Model::Model(const ModelOptions &opt) : m_(std::make_unique<Impl>(opt)) {}
Model::~Model() = default;

const Config &Model::config() const { return m_->cfg; }
server::Device Model::device() const { return m_->dev_info; }

std::vector<server::Device> Model::devices() const {
  std::vector<server::Device> out;
  out.reserve(static_cast<size_t>(m_->nc));
  for (int c = 0; c < m_->nc; ++c) {
    server::Device d = m_->dev_info;
    const auto &sd = m_->fab->device(static_cast<size_t>(c));
    d.name = sd.get_info<sycl::info::device::name>();
    d.memory_bytes = sd.get_info<sycl::info::device::global_mem_size>();
    d.memory_gb = static_cast<int>(std::lround(static_cast<double>(d.memory_bytes) / 1073741824.0));
    out.push_back(std::move(d));
  }
  return out;
}

std::vector<sycl::queue *> Model::queues() const {
  std::vector<sycl::queue *> qs;
  qs.reserve(static_cast<size_t>(m_->nc));
  for (int c = 0; c < m_->nc; ++c) qs.push_back(m_->cards[static_cast<size_t>(c)]->q);
  return qs;
}

std::string Model::drafter_name() const {
  return m_->dflash ? "DBlaze-Cascade-3" : std::string();
}

void Model::set_engram_graft(engram_graft::GraftLayer *graft) {
  if (m_->graft != graft) {
    m_->wait_all();
    m_->decode_graphs.clear();
    m_->verify_graphs.clear();
    m_->graft = graft;
  }
}

void Model::set_vision_store(const Cascade3VisionStore *store) {
  if (m_->vision_store != store) {
    m_->wait_all();
    for (auto &sv : m_->slot_vis) sv.clear();
    std::fill(m_->slot_vis_first_pos.begin(), m_->slot_vis_first_pos.end(), std::numeric_limits<int>::max());
    for (auto &sc : m_->slot_vis_sa) sc.clear();
    std::fill(m_->slot_vis_sa_pre_verify_len.begin(), m_->slot_vis_sa_pre_verify_len.end(), -1);
    m_->vision_store = store;
  }
}

int64_t Model::capacity() const { return m_->opt.context; }
int64_t Model::vocab() const { return m_->cfg.vocab; }
int Model::slots() const { return m_->opt.slots; }
int Model::max_rows() const { return m_->max_rows_cap; }
int Model::lookup_seg_rows_max() const { return m_->opt.copy_lookup ? Impl::kMaxSpecRows : 0; }
int Model::prefill_chunk() const { return m_->max_b; }

void Model::begin(int slot) {
  if (slot < 0 || slot >= m_->opt.slots) throw std::invalid_argument("nemotron_h: bad slot");
  m_->reset_slot(slot);
  m_->wait_all();
}

void Model::prefill(int slot, const int32_t *tokens, int n, int32_t next) {
  (void)next;
  if (slot < 0 || slot >= m_->opt.slots) throw std::invalid_argument("nemotron_h: bad slot");
  if (n <= 0) return;
  const int pos0 = m_->slot_pos[static_cast<size_t>(slot)];
  if (pos0 + n > m_->opt.context) {
    throw std::runtime_error("nemotron_h: context overflow in prefill");
  }
  int off = 0;
  while (off < n) {
    const int chunk = std::min(m_->max_b, n - off);
    const bool is_last = (off + chunk == n);
    m_->forward_prefill_chunk(slot, tokens + off, chunk, pos0 + off, is_last);
    m_->wait_all();
    off += chunk;
  }
  m_->slot_pos[static_cast<size_t>(slot)] = pos0 + n;
  m_->last_rows = 1;
}

void Model::prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) {
  (void)next;
  if (slot < 0 || slot >= m_->opt.slots) throw std::invalid_argument("nemotron_h: bad slot");
  if (n <= 0) return;
  const int pos0 = m_->slot_pos[static_cast<size_t>(slot)];
  if (pos0 + n > m_->opt.context) {
    throw std::runtime_error("nemotron_h: context overflow in prefill_rows");
  }
  const int H = m_->cfg.hidden;
  const int lm_batch = m_->max_rows_cap;
  std::vector<float> host_lg;
  int off = 0;
  while (off < n) {
    const int chunk = std::min(m_->max_b, n - off);
    m_->forward_prefill_chunk(slot, tokens + off, chunk, pos0 + off, false);
    const bool slot_has_vis = m_->has_active_vision_slot(slot);
    for (int r0 = 0; r0 < chunk; r0 += lm_batch) {
      const int nr = std::min(lm_batch, chunk - r0);
      for (int c = 0; c < m_->nc; ++c) {
        auto &K = *m_->cards[static_cast<size_t>(c)];
        k_rmsnorm_bf16(*K.q, K.d_h + static_cast<size_t>(r0) * H, K.final_norm, K.d_norm, nr, H, m_->cfg.rms_eps);
      }
      if (slot_has_vis) {
        std::vector<int> rslots(static_cast<size_t>(nr), slot);
        std::vector<int> rpos(static_cast<size_t>(nr));
        for (int k = 0; k < nr; ++k) rpos[static_cast<size_t>(k)] = pos0 + off + r0 + k;
        m_->apply_post_vision_to_dnorm(rslots.data(), nr, rpos.data());
      }
      for (int c = 0; c < m_->nc; ++c) {
        auto &K = *m_->cards[static_cast<size_t>(c)];
        kernels::dense_gemm(*K.q, nr, K.d_norm, K.lm_head, K.d_logits);
      }
      logits(nr, host_lg);
      on_rows(off + r0, nr, host_lg.data());
    }
    if (off + chunk == n) {
      for (int c = 0; c < m_->nc; ++c) {
        auto &K = *m_->cards[static_cast<size_t>(c)];
        k_rmsnorm_bf16(*K.q, K.d_h + static_cast<size_t>(chunk - 1) * H, K.final_norm, K.d_norm, 1, H, m_->cfg.rms_eps);
      }
      if (slot_has_vis) {
        const int last_pos = pos0 + off + chunk - 1;
        if (last_pos >= m_->slot_vis_first_pos[static_cast<size_t>(slot)] &&
            m_->slot_vis_sa[static_cast<size_t>(slot)].len > 0) {
          m_->slot_vis_sa[static_cast<size_t>(slot)].truncate(
              m_->slot_vis_sa[static_cast<size_t>(slot)].len - 1);
        }
        m_->apply_post_vision_to_dnorm(&slot, 1, &last_pos);
      }
      for (int c = 0; c < m_->nc; ++c) {
        auto &K = *m_->cards[static_cast<size_t>(c)];
        kernels::dense_gemm(*K.q, 1, K.d_norm, K.lm_head, K.d_logits);
      }
      m_->wait_all();
    }
    off += chunk;
  }
  m_->slot_pos[static_cast<size_t>(slot)] = pos0 + n;
  m_->last_rows = 1;
}

int Model::snap_capacity() const { return m_->vision_store ? 0 : static_cast<int>(m_->snaps.size()); }
size_t Model::snapshot_card_bytes(int c) const { return c < m_->nc ? m_->snap_bytes(c) : 0; }

int64_t Model::kv_fill_tokens() const { return std::accumulate(m_->slot_pos.begin(), m_->slot_pos.end(), int64_t{0}); }

bool Model::snap_live(int slot) const {
  return slot >= 0 && slot < m_->opt.slots && snap_capacity() > 0 && m_->slot_pos[static_cast<size_t>(slot)] > 0;
}

void Model::resume(int slot) {
  if (!snap_live(slot)) throw std::runtime_error("nemotron_h: resume without a live sequence on slot " + std::to_string(slot));
}

int Model::snap_save(int slot) {
  if (!snap_live(slot)) throw std::runtime_error("nemotron_h: snap_save without a sequence on slot " + std::to_string(slot));
  for (size_t id = 0; id < m_->snaps.size(); ++id) {
    auto &s = m_->snaps[id];
    if (s.pos) continue;
    try {
      for (int c = 0; c < m_->nc; ++c)
        if (!s.host[static_cast<size_t>(c)]) s.host[static_cast<size_t>(c)] = static_cast<uint8_t *>(m_->host_alloc(m_->snap_bytes(c)));
    } catch (const std::exception &) {  // no pinned memory left: the engine frees a snapshot and asks again
      return -1;
    }
    m_->copy_state(slot, s, true);
    s.pos = m_->slot_pos[static_cast<size_t>(slot)];
    s.slot = slot;
    if (m_->graft) m_->graft->snap_save(slot, static_cast<int>(id));
    return static_cast<int>(id);
  }
  return -1;
}

void Model::snap_restore(int slot, int id) {
  if (slot < 0 || slot >= m_->opt.slots || id < 0 || id >= snap_capacity()) throw std::invalid_argument("nemotron_h: snap_restore: bad slot or id");
  auto &s = m_->snaps[static_cast<size_t>(id)];
  if (s.pos <= 0 || s.slot != slot || s.pos > m_->slot_pos[static_cast<size_t>(slot)])
    throw std::runtime_error("nemotron_h: snap_restore: snapshot " + std::to_string(id) + " is not of slot " + std::to_string(slot));
  m_->copy_state(slot, s, false);
  m_->slot_pos[static_cast<size_t>(slot)] = s.pos;
  if (m_->graft) m_->graft->snap_restore(slot, id);
}

void Model::snap_fork(int dst, int src, int id) {
  if (dst < 0 || dst >= m_->opt.slots || src < 0 || src >= m_->opt.slots || dst == src || id < 0 || id >= snap_capacity())
    throw std::invalid_argument("nemotron_h: snap_fork: bad slot or id");
  auto &s = m_->snaps[static_cast<size_t>(id)];
  if (s.pos <= 0 || s.slot != src || s.pos > m_->slot_pos[static_cast<size_t>(src)])
    throw std::runtime_error("nemotron_h: snap_fork: snapshot " + std::to_string(id) + " is not of slot " + std::to_string(src));
  m_->wait_all();
  m_->copy_kv(dst, src, s.pos);
  m_->copy_state(dst, s, false);
  m_->slot_pos[static_cast<size_t>(dst)] = s.pos;
  if (m_->graft) m_->graft->snap_fork(dst, id);
}

void Model::snap_free(int id) {
  if (id < 0 || id >= static_cast<int>(m_->snaps.size())) throw std::invalid_argument("nemotron_h: snap_free: bad id");
  m_->snaps[static_cast<size_t>(id)].pos = 0;
  m_->snaps[static_cast<size_t>(id)].slot = -1;
  if (m_->graft) m_->graft->snap_free(id);
}

bool Model::spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) {
  if (!m_->spill.open(dir, cap_bytes, err)) return false;
  m_->spill_bounce = static_cast<uint8_t *>(m_->host_alloc(Impl::kSpillBounce));
  // what a record's bytes depend on; the engine's index of another model or layout is dropped at the start (FNV-1a)
  const std::string id = m_->opt.model_dir + "|" + m_->opt.drafter_dir + "|" + std::to_string(m_->opt.drafter_int4) + "|" +
                         std::to_string(m_->opt.kv_mode) + "|" + std::to_string(m_->nc);
  m_->spill_tag = 0xcbf29ce484222325ull;
  for (const unsigned char ch : id) m_->spill_tag = (m_->spill_tag ^ ch) * 0x100000001b3ull;
  return true;
}

size_t Model::spill_record_bytes(int64_t tokens) const { return m_->spill_bytes(static_cast<int>(tokens)); }
bool Model::spill_on() const { return m_->spill.is_open() && !m_->graft && snap_capacity() > 0; }
uint64_t Model::spill_model_tag() const { return m_->spill_tag; }
bool Model::spill_has(uint64_t key) const { return key != 0 && m_->spill.has(key); }
uint64_t Model::spill_disk_bytes() const { return m_->spill.stats().bytes; }
uint64_t Model::spill_evictions() const { return m_->spill.stats().evictions; }

void Model::spill_drop(uint64_t kv_key, uint64_t snap_key) {
  if (kv_key != 0) m_->spill.erase(kv_key);
  if (snap_key != 0 && snap_key != kv_key) m_->spill.erase(snap_key);
}

uint64_t Model::snap_spill(int slot, int id) {
  if (!spill_on() || slot < 0 || slot >= m_->opt.slots || id < 0 || id >= snap_capacity()) return 0;
  const auto &s = m_->snaps[static_cast<size_t>(id)];
  if (s.pos <= 0 || s.slot != slot || s.pos > m_->slot_pos[static_cast<size_t>(slot)]) return 0;
  try {
    m_->wait_all();
    model::KvSpill::Meta meta;
    meta.key = m_->spill.next_key();
    meta.kind = model::KvSpill::kSnapshot;
    meta.slot = slot;
    meta.pos = s.pos;
    meta.aux[0] = static_cast<int64_t>(m_->spill_tag);
    meta.bytes = m_->spill_bytes(s.pos);
    model::KvSpill::Out out;
    std::string err;
    if (!out.open(m_->spill, meta, &err)) return 0;
    for (int c = 0; c < m_->nc; ++c)
      if (!out.write(s.host[static_cast<size_t>(c)], m_->snap_bytes(c))) return 0;
    if (!m_->spill_kv(slot, s.pos, true, [&](uint8_t *p, size_t n) { return out.write(p, n); })) return 0;
    return out.finish(&err) ? meta.key : 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "nemotron_h: spill of slot %d failed: %s\n", slot, e.what());
    return 0;
  }
}

bool Model::snap_restore_disk(int slot, uint64_t key) {
  if (!spill_on() || slot < 0 || slot >= m_->opt.slots || key == 0) return false;
  model::KvSpill::In in;
  model::KvSpill::Meta meta;
  std::string err;
  if (!in.open(m_->spill, key, &meta, &err)) return false;
  if (meta.aux[0] != static_cast<int64_t>(m_->spill_tag) || meta.pos <= 0 || meta.pos > m_->opt.context ||
      meta.bytes != m_->spill_bytes(static_cast<int>(meta.pos)))
    return false;
  const int pos = static_cast<int>(meta.pos);
  bool ok = false;
  try {
    m_->reset_slot(slot);
    m_->wait_all();
    if (!m_->spill_state) m_->spill_state = std::make_unique<Impl::Snap>();
    auto &s = *m_->spill_state;
    ok = true;
    for (int c = 0; ok && c < m_->nc; ++c) {
      const size_t n = m_->snap_bytes(c);
      if (!s.host[static_cast<size_t>(c)]) s.host[static_cast<size_t>(c)] = static_cast<uint8_t *>(m_->host_alloc(n));
      ok = in.read(s.host[static_cast<size_t>(c)], n) == n;
    }
    ok = ok && m_->spill_kv(slot, pos, false, [&](uint8_t *p, size_t n) { return in.read(p, n) == n; });
    ok = ok && in.finish(&err);  // the CRC: a bad record leaves an empty slot, and the engine reads the prompt cold
    if (ok) m_->copy_state(slot, s, false);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "nemotron_h: reading a spilled conversation failed: %s\n", e.what());
    ok = false;
  }
  if (ok) m_->slot_pos[static_cast<size_t>(slot)] = pos;
  else m_->reset_slot(slot), m_->wait_all();
  return ok;
}

int32_t Model::prefill_pick() {
  int32_t p = 0;
  picks(1, &p);
  return p;
}

void Model::prefill_logits(std::vector<float> &row) {
  logits(1, row);
}

void Model::step(const std::vector<int> &slots, const int32_t *tokens) {
  const int n = static_cast<int>(slots.size());
  if (n <= 0) return;
  if (n > m_->max_rows_cap) throw std::runtime_error("nemotron_h: step_batch n > max_rows_cap");

  int max_seq = 0;
  for (int i = 0; i < n; ++i) {
    const int sl = slots[static_cast<size_t>(i)];
    if (sl < 0 || sl >= m_->opt.slots) throw std::invalid_argument("nemotron_h: bad slot in step_batch");
    const int p = m_->slot_pos[static_cast<size_t>(sl)];
    if (p >= m_->opt.context) throw std::runtime_error("nemotron_h: context overflow in step_batch");
    m_->h_sids[i] = sl;
    m_->h_spos[i] = p;
    m_->h_toks[i] = tokens[i];
    max_seq = std::max(max_seq, p + 1);
  }
  const int seq_hint = split_bucket_hint(max_seq);
  const bool graft_on = (m_->graft != nullptr && m_->graft->alpha() != 0.0f && n <= m_->graft->max_rows());
  if (graft_on) {
    m_->graft->begin_step_batch(slots, tokens);
    m_->graft->upload_staged_all(n);
  }

  for (int c = 0; c < m_->nc; ++c) {
    auto &K = *m_->cards[static_cast<size_t>(c)];
    K.q->memcpy(K.d_tok_ids, m_->h_toks, static_cast<size_t>(n) * sizeof(int32_t));
    K.q->memcpy(K.d_slot_ids, m_->h_sids, static_cast<size_t>(n) * sizeof(int32_t));
    K.q->memcpy(K.d_slot_pos, m_->h_spos, static_cast<size_t>(n) * sizeof(int32_t));
  }

  bool vis_active = false;
  if (m_->vision_store) {
    for (int i = 0; i < n; ++i) {
      if (m_->has_active_vision_slot(slots[static_cast<size_t>(i)])) { vis_active = true; break; }
    }
  }
  const bool run_lm_in_body = !vis_active;

  if (m_->graphs_on) {
    const Impl::DecGKey gkey{n, seq_hint, graft_on ? 1 : 0, run_lm_in_body ? 1 : 0};
    auto it = m_->decode_graphs.find(gkey);
    if (it == m_->decode_graphs.end()) {
      m_->wait_all();
      std::vector<sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable>> mods;
      mods.reserve(static_cast<size_t>(m_->nc));
      for (int c = 0; c < m_->nc; ++c) {
        auto &K = *m_->cards[static_cast<size_t>(c)];
        mods.emplace_back(K.q->get_context(), K.q->get_device());
        mods.back().begin_recording(*K.q);
      }
      try {
        m_->forward_decode_body(n, seq_hint, graft_on, run_lm_in_body);
      } catch (...) {
        for (int c = 0; c < m_->nc; ++c) {
          try { mods[static_cast<size_t>(c)].end_recording(*m_->cards[static_cast<size_t>(c)]->q); } catch (...) {}
        }
        throw;
      }
      std::vector<Impl::ExecGraph> execs;
      execs.reserve(static_cast<size_t>(m_->nc));
      for (int c = 0; c < m_->nc; ++c) {
        mods[static_cast<size_t>(c)].end_recording(*m_->cards[static_cast<size_t>(c)]->q);
        execs.push_back(mods[static_cast<size_t>(c)].finalize());
      }
      it = m_->decode_graphs.emplace(gkey, std::move(execs)).first;
    }
    for (int c = 0; c < m_->nc; ++c) {
      m_->cards[static_cast<size_t>(c)]->q->ext_oneapi_graph(it->second[static_cast<size_t>(c)]);
    }
  } else {
    m_->forward_decode_body(n, seq_hint, graft_on, run_lm_in_body);
  }

  if (vis_active) {
    m_->apply_post_vision_to_dnorm(slots.data(), n, m_->h_spos);
    for (int c = 0; c < m_->nc; ++c) {
      auto &K = *m_->cards[static_cast<size_t>(c)];
      kernels::dense_gemm(*K.q, n, K.d_norm, K.lm_head, K.d_logits);
    }
  }

  for (int i = 0; i < n; ++i) m_->slot_pos[static_cast<size_t>(slots[static_cast<size_t>(i)])] += 1;
  m_->last_rows = n;
  m_->wait_all();
}

int Model::draft_depth(int sequences) const {
  if (!m_->dflash || sequences < 1) return 0;
  if (sequences == 1) return m_->opt_draft_depth;
  if (sequences == 2) return std::min(m_->opt_draft_depth, 7);
  const int max_d = (m_->max_rows_cap / sequences) - 1;
  return (max_d >= 1) ? std::min(m_->opt_draft_depth, max_d) : 0;
}

bool Model::verifies_trees(std::span<const int>, std::span<const int>) const {
  return false;
}

std::vector<int32_t> Model::first_drafts(int slot, int32_t first, int depth, int) {
  if (!m_->dflash || depth < 1 || slot < 0 || slot >= m_->opt.slots) return {};
  const int64_t pos = m_->slot_pos[static_cast<size_t>(slot)];
  const int block = static_cast<int>(std::min<int64_t>(
      std::min(depth, m_->dflash->max_depth()) + 1,
      m_->opt.context - pos));
  if (block < 2) return {};
  auto out = m_->dflash->pass({{slot, 0, pos, first}}, /*ctx_rows=*/0, block, /*ctx_row0=*/0, DFlash::kChainsOnly);
  if (out.empty()) return {};
  if (static_cast<int>(out[0].size()) > depth) out[0].resize(static_cast<size_t>(depth));
  return out[0];
}

void Model::draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) {
  if (m_->dflash) m_->dflash->set_noise(slot, key, pos, inv_t);
}

void Model::verify(const std::vector<SpecSeg> &segs) {
  if (segs.empty()) return;
  if (!m_->dflash && !m_->opt.copy_lookup)
    throw std::runtime_error("nemotron_h: verify() called without active drafter or copy_lookup");
  m_->forward_verify(segs);
}

std::vector<std::vector<int32_t>> Model::accept(const std::vector<SpecAccept> &a) {
  std::vector<std::vector<int32_t>> out(a.size());
  const size_t n_acc = std::min(a.size(), m_->last_seg_slots.size());
  const size_t conv_slot_elems = static_cast<size_t>(3) * m_->c_dim_c;
  const size_t ssm_slot_elems = static_cast<size_t>(m_->mh_c) * m_->cfg.mamba_head_dim * m_->cfg.ssm_state_size;
  const size_t conv_ver_slot = static_cast<size_t>(Impl::kMaxSpecRows) * m_->c_dim_c;
  const size_t dt_ver_slot = static_cast<size_t>(Impl::kMaxSpecRows) * m_->mh_c;

  const bool do_prof = m_->prof_on && (m_->prof_printed_acc < 10);
  double t_commit = 0.0, t_dflash = 0.0;
  int prof_keep = 0;
  if (do_prof) m_->wait_all();
  const auto tc0 = std::chrono::steady_clock::now();

  // 1. Bit-exact Mamba-2 commit on all 23 Mamba layers across all cards
  // Also truncate V3 PostDecoderLayer per-slot Causal SA cache to exact accepted length (including keep==0).
  for (size_t i = 0; i < m_->last_seg_slots.size(); ++i) {
    const int sl = m_->last_seg_slots[i];
    const int keep = (i < n_acc) ? std::clamp(a[i].n, 0, m_->last_seg_rows[i]) : 0;
    const int pre_sa = m_->slot_vis_sa_pre_verify_len[static_cast<size_t>(sl)];
    if (pre_sa >= 0) {
      m_->slot_vis_sa[static_cast<size_t>(sl)].truncate(pre_sa + keep);
      m_->slot_vis_sa_pre_verify_len[static_cast<size_t>(sl)] = -1;
    }
  }
  for (size_t i = 0; i < n_acc; ++i) {
    const int sl = m_->last_seg_slots[i];
    const int keep = std::clamp(a[i].n, 0, m_->last_seg_rows[i]);
    if (keep <= 0) continue;
    prof_keep = keep;
    for (int c = 0; c < m_->nc; ++c) {
      auto &K = *m_->cards[static_cast<size_t>(c)];
      if (m_->fast_verify && K.d_mamba_ssm_st_ptrs != nullptr && m_->n_mamba_layers > 0) {
        k_mamba2_commit_all_layers(*K.q,
                                   K.d_mamba_conv_ver_ptrs, K.d_mamba_dt_ver_ptrs,
                                   K.d_mamba_xbc_ver_ptrs, K.d_mamba_A_neg_ptrs,
                                   K.d_mamba_conv_st_ptrs, K.d_mamba_ssm_st_ptrs,
                                   m_->n_mamba_layers, sl, keep,
                                   conv_slot_elems, ssm_slot_elems, conv_ver_slot, dt_ver_slot, conv_ver_slot,
                                   m_->mh_c, m_->cfg.mamba_head_dim, m_->cfg.ssm_state_size, m_->ng_c);
      } else {
        for (int l = 0; l < m_->cfg.layers; ++l) {
          const auto &lw = K.layers[static_cast<size_t>(l)];
          if (lw.kind != LayerKind::mamba) continue;
          const int m = lw.sub_idx;
          k_mamba2_commit_spec(*K.q,
                               K.mamba_conv_ver[static_cast<size_t>(m)] + static_cast<size_t>(sl) * conv_ver_slot,
                               K.mamba_dt_ver[static_cast<size_t>(m)] + static_cast<size_t>(sl) * dt_ver_slot,
                               K.mamba_xbc_ver[static_cast<size_t>(m)] + static_cast<size_t>(sl) * conv_ver_slot,
                               lw.A_neg,
                               K.mamba_conv_states[static_cast<size_t>(m)] + static_cast<size_t>(sl) * conv_slot_elems,
                               K.mamba_ssm_states[static_cast<size_t>(m)] + static_cast<size_t>(sl) * ssm_slot_elems,
                               keep, m_->mh_c, m_->cfg.mamba_head_dim, m_->cfg.ssm_state_size, m_->ng_c);
        }
      }
    }
    if (m_->graft) {
      const int accepted_node = a[i].path ? a[i].path[keep - 1] : (keep - 1);
      m_->graft->commit_verify(sl, accepted_node);
    }
    m_->slot_pos[static_cast<size_t>(sl)] = m_->last_seg_pos0[i] + keep;
  }
  // On single-card (nc == 1), DFlash runs on the exact same in-order cards[0]->q
  // and never reads Mamba states, so skipping wait_all() overlaps commit with DFlash launch.
  if (do_prof || !m_->dflash || !m_->fast_verify || m_->nc > 1) m_->wait_all();
  if (do_prof) t_commit = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
  const auto td0 = std::chrono::steady_clock::now();

  // 2. Feed verified context rows to DFlash and draft next chain per segment
  if (m_->dflash) {
    for (size_t i = 0; i < n_acc; ++i) {
      const int sl = m_->last_seg_slots[i];
      const int keep = std::clamp(a[i].n, 0, m_->last_seg_rows[i]);
      if (keep <= 0) continue;
      const int64_t p0 = m_->last_seg_pos0[i];
      const int64_t next_pos = p0 + keep;
      const int r0 = m_->last_seg_row0[i];
      const int req_d = (a[i].depth > 0 && a[i].next != nullptr) ? a[i].depth : 0;
      const int32_t anchor = (req_d > 0) ? a[i].next[keep - 1] : 0;
      const int block = (req_d > 0)
                            ? static_cast<int>(std::min<int64_t>(
                                  std::min(req_d, m_->dflash->max_depth()) + 1,
                                  m_->opt.context - next_pos))
                            : 0;
      const int eff_block = (block >= 2) ? block : 0;
      // DFlash::pass accepts <= 8 ctx_rows per segment: feed context-only chunks (block_rows=0)
      // until the final chunk, which feeds remaining context and drafts eff_block tokens at next_pos.
      int done = 0;
      while (keep - done > 8) {
        (void)m_->dflash->pass({{sl, p0 + done, 0, 0}}, 8, /*block_rows=*/0, r0 + done, DFlash::kChainsOnly);
        done += 8;
      }
      auto res = m_->dflash->pass({{sl, p0 + done, next_pos, anchor}}, keep - done, eff_block, r0 + done, DFlash::kChainsOnly);
      if (!res.empty()) out[i] = std::move(res[0]);
      if (static_cast<int>(out[i].size()) > req_d) out[i].resize(static_cast<size_t>(std::max(0, req_d)));
    }
  }
  if (do_prof) {
    m_->wait_all();
    t_dflash = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    ++m_->prof_printed_acc;
    std::fprintf(stderr, "[PROF accept keep=%d fast=%d] tot=%.2fms | mamba_commit=%.2f dflash_pass=%.2f\n",
                 prof_keep, m_->fast_verify ? 1 : 0, t_commit + t_dflash, t_commit, t_dflash);
  }
  m_->last_seg_slots.clear();
  m_->last_seg_rows.clear();
  m_->last_seg_pos0.clear();
  m_->last_seg_row0.clear();
  m_->last_rows = 0;
  return out;
}

void Model::picks(int n, int32_t *out) {
  std::vector<GpuSampleReq> rqs(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) rqs[static_cast<size_t>(i)].temperature = 0.0f;
  if (!sample_gpu(n, rqs.data(), out)) {
    std::vector<float> lg;
    logits(n, lg);
    const int V = m_->cfg.vocab;
    for (int r = 0; r < n; ++r) {
      const float *row = lg.data() + static_cast<size_t>(r) * V;
      int best = 0;
      float bv = row[0];
      for (int j = 1; j < V; ++j) {
        if (row[j] > bv) { bv = row[j]; best = j; }
      }
      out[r] = best;
    }
  }
}

void Model::logits(int n, std::vector<float> &out) {
  const int V = m_->cfg.vocab;
  const int vpc = m_->vpc;
  out.resize(static_cast<size_t>(n) * V);
  if (m_->nc == 1) {
    m_->cards[0]->q->memcpy(out.data(), m_->cards[0]->d_logits, out.size() * sizeof(float)).wait();
    return;
  }
  std::vector<std::vector<float>> shards(static_cast<size_t>(m_->nc));
  for (int c = 0; c < m_->nc; ++c) {
    shards[static_cast<size_t>(c)].resize(static_cast<size_t>(n) * vpc);
    m_->cards[static_cast<size_t>(c)]->q->memcpy(shards[static_cast<size_t>(c)].data(),
                                                 m_->cards[static_cast<size_t>(c)]->d_logits,
                                                 shards[static_cast<size_t>(c)].size() * sizeof(float));
  }
  m_->wait_all();
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < m_->nc; ++c) {
      std::memcpy(out.data() + static_cast<size_t>(r) * V + static_cast<size_t>(c) * vpc,
                  shards[static_cast<size_t>(c)].data() + static_cast<size_t>(r) * vpc,
                  static_cast<size_t>(vpc) * sizeof(float));
    }
  }
}

bool Model::device_sample() const { return true; }

bool Model::sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) {
  std::vector<const float *> shard_logits(static_cast<size_t>(m_->nc));
  for (int c = 0; c < m_->nc; ++c) shard_logits[static_cast<size_t>(c)] = m_->cards[static_cast<size_t>(c)]->d_logits;
  return m_->sampler.sample(shard_logits, m_->vpc, rows, reqs, nullptr, nullptr, out);
}

}  // namespace xenithium::arch::nemotron_h
