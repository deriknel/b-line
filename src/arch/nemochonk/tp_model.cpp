// B-Line, built on Niluthon's Xenithium (Apache-2.0).
// True all-cards-in-parallel Peer-Mailbox TP2/EP2 and TP4/EP4 engine for
// NemoChonk-Nano-95B-A7B-Preview (V2: Fused QKVG + Fused SSM-AB + Fused GDP/MoE/Cast
// + Full-Model SYCL Step Graphs + HeadCands T=64 + Dual INT4-g128 / Native MXFP4).

#include "kv_pool.hpp"
#include "tp_model.hpp"
#include "serve_options.hpp"
#include "xenithium/arch/nemochonk/upload_serializer.hpp"
#include "engram_graft/graft_adapter.hpp"
#include "xenithium/engram_graft/graft_layer.hpp"
#include "gpu_sample.hpp"
#include "multislot_draft.hpp"
#include "tree_ref.hpp"
#include "iq_grids.hpp"
#include "prefill.hpp"
#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/util/json.hpp" 
#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/common/head_cands.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/kernels/attention/nemo_dsa_xmx.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/linear_attention/nemo_gdp_xmx.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/tile/w4_tile.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "../../kernels/attention/topk_wg.hpp"

#include <fcntl.h>
#include <openssl/evp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include <sycl/ext/intel/math.hpp>
#include <sycl/sycl.hpp>
#include <list>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace xenithium::nemochonk {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kDim = 3072;
constexpr int kVocab = 262144;
constexpr int kLatent = 768;
constexpr int kExpHidden = 4096;
constexpr int kDenseHidden = 12288;
constexpr int kExperts = 512;
constexpr int kRoutes = 10;
constexpr float kEps = 1e-6f;
constexpr int kMoeArN = 4096; // 4*1024 >= kDim+kLatent(3840) -> hits reduce_i8<1024> on prefill!

constexpr int kGdpHeadsTotal = 24;
constexpr int kGdpKey = 128;
constexpr int kGdpVal = 64;
constexpr int kGdpUpdates = 3;

constexpr int kDsaHeadsTotal = 16;
constexpr int kDsaDim = 256;
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kDsaTop = 2048;
constexpr int kDsaSeg = 128;
constexpr int kDsaPartial = kDsaDim + 2;
constexpr int kDsaSG = 16;
constexpr int kDsaWG = 256;

constexpr int kW4Group = kernels::kW4Group; // 128
constexpr int kW4Width = kernels::kW4Width; // 16
constexpr size_t kW4Scales = size_t(kLatent) * kExpHidden / kW4Group;
constexpr size_t kW4Codes = size_t(kLatent) * kExpHidden / 2;
constexpr size_t kW4Record = 2 + kW4Group / 2;
constexpr size_t kW4ExpertBytes = kW4Scales * kW4Record;
constexpr size_t kXf4Scales = size_t(kLatent) * kExpHidden / 32;
constexpr size_t kXf4GgufExpertBytes = size_t(kLatent) * kExpHidden / 32 * 17;

void ensure(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error("NemoChonk TP: " + msg);
}

bool env_flag(const char *name, bool def) {
  const char *v = std::getenv(name);
  if (!v || !*v)
    return def;
  return std::string_view(v) == "1";
}

int env_int(const char *name, int def, int lo, int hi) {
  const char *v = std::getenv(name);
  if (!v || !*v)
    return def;
  char *end = nullptr;
  long n = std::strtol(v, &end, 10);
  ensure(end != v && !*end && n >= lo && n <= hi, std::string(name) + " out of range");
  return static_cast<int>(n);
}

struct MappedFile {
  const uint8_t *data = nullptr;
  size_t size = 0;
  explicit MappedFile(const std::string &path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    ensure(fd >= 0, "cannot open " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      ::close(fd);
      throw std::runtime_error("NemoChonk TP: cannot stat " + path);
    }
    size = static_cast<size_t>(st.st_size);
    void *p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    ensure(p != MAP_FAILED, "mmap failed: " + path);
    data = static_cast<const uint8_t *>(p);
  }
  ~MappedFile() {
    if (data)
      ::munmap(const_cast<uint8_t *>(data), size);
  }
  MappedFile(const MappedFile &) = delete;
  MappedFile &operator=(const MappedFile &) = delete;
};


struct SafetensorsFile {
  struct Tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t *ptr = nullptr;
    size_t nbytes = 0;
  };
  MappedFile mf;
  std::unordered_map<std::string, Tensor> map;

  explicit SafetensorsFile(const std::string &path) : mf(path) {
    ensure(mf.size >= 8, "safetensors truncated: " + path);
    uint64_t hlen = 0;
    std::memcpy(&hlen, mf.data, 8);
    ensure(hlen > 0 && hlen <= (1ull << 28) && 8 + hlen <= mf.size, "bad safetensors header: " + path);
    const std::string hstr(reinterpret_cast<const char *>(mf.data + 8), static_cast<size_t>(hlen));
    json::Value root;
    std::string err;
    ensure(json::parse(hstr, root, &err) && root.is_object(), "safetensors json: " + path + ": " + err);
    const size_t data_off = static_cast<size_t>(8 + hlen);
    for (const auto &kv : root.obj) {
      if (kv.first == "__metadata__" || !kv.second.is_object())
        continue;
      const std::string *dt = kv.second.get_string("dtype");
      const json::Value *sh = kv.second.get_array("shape");
      const json::Value *offs = kv.second.get_array("data_offsets");
      ensure(dt && sh && offs && offs->arr.size() == 2, "bad tensor entry: " + kv.first);
      const uint64_t s = static_cast<uint64_t>(offs->arr[0].num);
      const uint64_t e = static_cast<uint64_t>(offs->arr[1].num);
      ensure(e >= s && data_off + e <= mf.size, "tensor bounds: " + kv.first);
      Tensor t;
      t.dtype = *dt;
      for (const auto &d : sh->arr)
        t.shape.push_back(static_cast<int64_t>(d.num));
      t.ptr = mf.data + data_off + s;
      t.nbytes = static_cast<size_t>(e - s);
      map.emplace(kv.first, std::move(t));
    }
  }
  bool has(const std::string &k) const { return map.find(k) != map.end(); }
  const Tensor &at(const std::string &k) const {
    auto it = map.find(k);
    ensure(it != map.end(), "missing safetensors key: " + k);
    return it->second;
  }
};

inline float fp16_to_f32_host(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      float f = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -f : f;
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.f;
  std::memcpy(&f, &out, 4);
  return f;
}

void decode_q8_0_to_bf16(const uint8_t *raw, int rows, int cols, std::vector<uint16_t> &out) {
  ensure(cols % 32 == 0, "q8_0 cols must be multiple of 32");
  const int nb = cols / 32;
  const size_t rb = size_t(nb) * 34;
  out.resize(size_t(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    const uint8_t *rp = raw + size_t(r) * rb;
    uint16_t *dp = out.data() + size_t(r) * cols;
    for (int b = 0; b < nb; ++b) {
      const uint8_t *bp = rp + size_t(b) * 34;
      uint16_t d16 = 0;
      std::memcpy(&d16, bp, 2);
      const float d = fp16_to_f32_host(d16);
      const int8_t *qs = reinterpret_cast<const int8_t *>(bp + 2);
      uint16_t *dst = dp + size_t(b) * 32;
      for (int j = 0; j < 32; ++j)
        dst[j] = kernels::bf16_bits(d * static_cast<float>(qs[j]));
    }
  }
}

void decode_q8_0_rows_to_bf16(const uint8_t *raw, int row0, int nrows, int cols, uint16_t *dst_all) {
  const int nb = cols / 32;
  const size_t rb = size_t(nb) * 34;
  for (int r = 0; r < nrows; ++r) {
    const uint8_t *rp = raw + size_t(row0 + r) * rb;
    uint16_t *dp = dst_all + size_t(r) * cols;
    for (int b = 0; b < nb; ++b) {
      const uint8_t *bp = rp + size_t(b) * 34;
      uint16_t d16 = 0;
      std::memcpy(&d16, bp, 2);
      const float d = fp16_to_f32_host(d16);
      const int8_t *qs = reinterpret_cast<const int8_t *>(bp + 2);
      uint16_t *dst = dp + size_t(b) * 32;
      for (int j = 0; j < 32; ++j)
        dst[j] = kernels::bf16_bits(d * static_cast<float>(qs[j]));
    }
  }
}

void decode_f16_to_f32(const uint16_t *src, size_t n, std::vector<float> &out) {
  out.resize(n);
  for (size_t i = 0; i < n; ++i)
    out[i] = fp16_to_f32_host(src[i]);
}

uint32_t tp_crc32(const uint8_t *data, size_t len, uint32_t crc = 0u) {
  static const std::array<uint32_t, 256> tbl = []() {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k)
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      t[i] = c;
    }
    return t;
  }();
  uint32_t c = ~crc;
  for (size_t i = 0; i < len; ++i)
    c = tbl[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
  return ~c;
}

struct TpSlotMap {
  int slot[arch::nemochonk::kMaxMultiVerifyRows];
  int pos[arch::nemochonk::kMaxMultiVerifyRows];
  int count;
  int seg_slot[arch::nemochonk::kMaxSlots];
  int seg_row0[arch::nemochonk::kMaxSlots];
  int seg_rows[arch::nemochonk::kMaxSlots];
  int n_segs;
};

// OCP FP8 E4M3fn device helpers (strictly FP32 + integer ops, zero FP64)
inline uint8_t f32_to_fp8_e4m3_dev(float x) {
  const uint32_t bits = sycl::bit_cast<uint32_t>(x);
  const uint32_t sign = (bits >> 24) & 0x80u;
  float ax = sycl::fabs(x);
  if (!(ax == ax)) return static_cast<uint8_t>(sign | 0x7Fu);
  if (ax > 448.0f) ax = 448.0f;
  if (ax < (1.0f / 512.0f)) return static_cast<uint8_t>(sign);
  const uint32_t ab = sycl::bit_cast<uint32_t>(ax);
  const int exp = int((ab >> 23) & 0xFFu) - 127;
  const uint32_t mant = ab & 0x7FFFFFu;
  if (exp < -6) {
    // Subnormal: value = m * 2^-9
    const float sc = ax * 512.0f;
    const int m = static_cast<int>(sycl::clamp(sycl::rint(sc), 0.0f, 7.0f));
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(m));
  }
  const int e4 = exp + 7;
  // Round-to-nearest-even on 3 mantissa bits
  const uint32_t m3 = mant >> 20;
  const uint32_t rem = mant & 0xFFFFFu;
  uint32_t rounded = m3 + ((rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) ? 1u : 0u);
  int ef = e4;
  if (rounded == 8u) {
    rounded = 0u;
    ++ef;
  }
  if (ef >= 15) {
    if (ef > 15 || rounded > 6u) {
      ef = 15;
      rounded = 6u; // 448.0 max finite E4M3fn
    }
  }
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(ef) << 3) | (rounded & 7u));
}

inline float fp8_e4m3_to_f32_dev(uint8_t b) {
  const uint32_t sign = (uint32_t(b) & 0x80u) << 24;
  const int exp = (b >> 3) & 0x0Fu;
  const int mant = b & 0x07u;
  if (exp == 0) {
    const float v = static_cast<float>(mant) * (1.0f / 512.0f);
    return sign ? -v : v;
  }
  if (exp == 15 && mant == 7)
    return 0.0f;
  const uint32_t fbits = sign | (static_cast<uint32_t>(exp - 7 + 127) << 23) | (static_cast<uint32_t>(mant) << 20);
  return sycl::bit_cast<float>(fbits);
}

// In-place orthogonal Walsh-Hadamard Transform of length 64 (scaled by 1/8 = 1/sqrt(64), self-inverse!)
inline void wht64_inplace_dev(float *v) {
  for (int len = 1; len < 64; len <<= 1) {
    for (int i = 0; i < 64; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const float a = v[i + j];
        const float b = v[i + j + len];
        v[i + j] = a + b;
        v[i + j + len] = a - b;
      }
    }
  }
  for (int i = 0; i < 64; ++i)
    v[i] *= 0.125f;
}

struct Spec {
  std::string key, type, digest;
  int k = 0, n = 0, e = 1;
  size_t offset = 0, bytes = 0;
};

std::array<std::vector<Spec>, 41> read_index(const std::string &dir) {
  std::ifstream f(std::filesystem::path(dir) / "tensors.tsv", std::ios::binary);
  ensure(bool(f), "missing tensors.tsv");
  std::string text((std::istreambuf_iterator<char>(f)), {});
  (void)arch::nemochonk::gpu_blocks_per_card(text);
  std::array<std::vector<Spec>, 41> out;
  std::istringstream in(text);
  Spec s;
  while (in >> s.key >> s.type >> s.k >> s.n >> s.e >> s.offset >> s.bytes >> s.digest) {
    if (s.key.starts_with("blk.")) {
      auto dot = s.key.find('.', 4);
      ensure(dot != std::string::npos, "bad tensor key " + s.key);
      int b = std::stoi(s.key.substr(4, dot - 4));
      ensure(b >= 0 && b < 40, "bad block index " + s.key);
      s.key = s.key.substr(dot + 1);
      out[static_cast<size_t>(b)].push_back(s);
    } else {
      out[40].push_back(s);
    }
  }
  return out;
}

inline int idx_bucket_for(int pos, int ctx) {
  if (pos < kDsaTop)
    return 0;
  int b = 4096;
  while (b < pos + 8 && b < ctx)
    b *= 2;
  return std::min(b, ctx);
}

struct MatW {
  void *data = nullptr;
  float *scale = nullptr; // non-null => INT8
  int n = 0;
  int np = 0;
  int k = 0;
  bool i8 = false;
  bool bf16_t = false;
};

struct ExpertW {
  uint8_t *codes = nullptr;
  sycl::half *scales_f16 = nullptr;
  uint8_t *scales_u8 = nullptr;
  uint8_t *iq_blocks = nullptr; // raw GGML IQ2_XXS (66 B), IQ2_S (82 B), or IQ3_S (110 B) per 256
  bool mxfp4 = false;
  uint8_t iq_fmt = 0;           // 0 = W4/MXFP4, 1 = IQ2_XXS, 3 = IQ2_S, 4 = IQ3_S
};

inline uint16_t read_u16_ua(const uint8_t *p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_ua(const uint8_t *p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

sycl::event k_cast_f32_to_bf16(sycl::queue &q, const float *in, bf16 *out, size_t count) {
  return q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) { out[i] = bf16(in[i]); });
}

struct Winner {
  float score;
  float second;
  int32_t id;
};

struct CardTop1 {
  float max_val;
  float sumexp;
  int32_t argmax;
  int32_t pad;
};

// Exact post-block 3-stream mean feature tap: bf16((s0 + s1 + s2) * (1/3)).
// Shared bit-for-bit between Capture Mode (all 5*3072 cols on card 0) and live DBlaze-2 serving (per-card slice).
void k_capture_stream_mean(sycl::queue &q, const float *streams, bf16 *dst, int rows, int dst_stride, int dst_col0,
                           int src_col0, int cols) {
  q.parallel_for(sycl::range<1>(size_t(rows) * size_t(cols)), [=](sycl::id<1> idx) {
    const size_t id = idx[0];
    const int r = static_cast<int>(id / static_cast<size_t>(cols));
    const int k = static_cast<int>(id % static_cast<size_t>(cols));
    const size_t sb = static_cast<size_t>(r) * 3 * kDim + static_cast<size_t>(src_col0 + k);
    const float m = (streams[sb] + streams[sb + kDim] + streams[sb + 2 * kDim]) * (1.f / 3.f);
    dst[static_cast<size_t>(r) * static_cast<size_t>(dst_stride) + static_cast<size_t>(dst_col0 + k)] = bf16(m);
  });
}

// Per-card row-wise (max, argmax, sum_j exp(logit[j] - max)) for exact full-262K-vocab teacher top1 + logp without D2H logits.
void k_row_max_sumexp(sycl::queue &q, const float *logits, int rows, int cols, CardTop1 *out) {
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * 256, 256), [=](sycl::nd_item<1> it) {
    const int row = static_cast<int>(it.get_group_linear_id());
    const int tid = static_cast<int>(it.get_local_linear_id());
    const auto grp = it.get_group();
    const float *lp = logits + size_t(row) * size_t(cols);
    float best = -1e30f;
    int best_i = cols;
    for (int j = tid; j < cols; j += 256) {
      const float v = lp[j];
      if (v > best || (v == best && j < best_i)) {
        best = v;
        best_i = j;
      }
    }
    const float gmax = sycl::reduce_over_group(grp, best, sycl::maximum<float>());
    const int cand_i = (best == gmax) ? best_i : cols;
    const int gidx = sycl::reduce_over_group(grp, cand_i, sycl::minimum<int>());
    float se = 0.f;
    for (int j = tid; j < cols; j += 256)
      se += sycl::exp(lp[j] - gmax);
    const float gse = sycl::reduce_over_group(grp, se, sycl::plus<float>());
    if (tid == 0)
      out[row] = CardTop1{gmax, gse, gidx < cols ? gidx : 0, 0};
  });
}

// ---------- Fused stream / norm / activation kernels ----------
inline float dev_sigmoid(float x) { return 1.f / (1.f + sycl::exp(-x)); }

sycl::event k_unpack_emb(sycl::queue &q, const bf16 *emb, float *streams, int rows) {
  return q.parallel_for(sycl::range<1>(size_t(rows) * kDim), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    const size_t r = i / kDim, c = i % kDim;
    const size_t sb = r * 3 * kDim + c;
    const float v = float(emb[i]);
    streams[sb] = v;
    streams[sb + kDim] = v;
    streams[sb + 2 * kDim] = v;
  });
}

class NemoReadStreamsEsimdK;
class NemoReadStreamsDualEsimdK;

// Reads streams -> RMSNorm -> writes both f32 (optional) and bf16 (always)
sycl::event k_read_streams_rms_bf16(sycl::queue &q, const float *streams, const float *hc_read, const float *norm_w,
                                    float *out_f32, bf16 *out_bf16, int rows) {
  static const bool read_esimd = []() {
    const char *e = std::getenv("XEN_NEMO_READ_STREAMS_ESIMD");
    return !e || std::atoi(e) != 0;
  }();
  if (read_esimd) {
    constexpr int kWg = 24;
    return q.parallel_for<NemoReadStreamsEsimdK>(
        sycl::nd_range<1>(size_t(rows) * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<128>();
          const int tid = static_cast<int>(it.get_local_id(0));
          const int row = static_cast<int>(it.get_group(0));
          const int j0 = tid * 128;
          const size_t sbase = static_cast<size_t>(row) * 3u * kDim + static_cast<size_t>(j0);
          const size_t off = static_cast<size_t>(row) * kDim + static_cast<size_t>(j0);
          const float w0 = hc_read[0], w1 = hc_read[1], w2 = hc_read[2];
          const esimd::simd<float, 64> v0 = esimd::block_load<float, 64>(streams + sbase) * w0 +
                                            esimd::block_load<float, 64>(streams + sbase + kDim) * w1 +
                                            esimd::block_load<float, 64>(streams + sbase + 2 * kDim) * w2;
          const esimd::simd<float, 64> v1 = esimd::block_load<float, 64>(streams + sbase + 64) * w0 +
                                            esimd::block_load<float, 64>(streams + sbase + kDim + 64) * w1 +
                                            esimd::block_load<float, 64>(streams + sbase + 2 * kDim + 64) * w2;
          const float ss = esimd::reduce<float>(v0 * v0 + v1 * v1, std::plus<>{});
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)), esimd::simd<float, 1>(ss));
          if (tid < 8)
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((kWg + tid) * 4)), esimd::simd<float, 1>(0.f));
          esimd::barrier();
          const float tot = esimd::reduce<float>(esimd::slm_block_load<float, 32>(0), std::plus<>{});
          const float inv = esimd::rsqrt(esimd::simd<float, 1>(tot / float(kDim) + kEps))[0];
          const esimd::simd<float, 64> y0 = v0 * inv * esimd::block_load<float, 64>(norm_w + j0);
          const esimd::simd<float, 64> y1 = v1 * inv * esimd::block_load<float, 64>(norm_w + j0 + 64);
          if (out_f32) {
            esimd::block_store<float, 64>(out_f32 + off, y0);
            esimd::block_store<float, 64>(out_f32 + off + 64, y1);
          }
          if (out_bf16) {
            esimd::simd<bf16, 128> ob;
            ob.template select<64, 1>(0) = esimd::simd<bf16, 64>(y0);
            ob.template select<64, 1>(64) = esimd::simd<bf16, 64>(y1);
            esimd::block_store<bf16, 128>(out_bf16 + off, ob);
          }
        });
  }
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * 256, 256), [=](sycl::nd_item<1> it) {
    const int i = static_cast<int>(it.get_local_linear_id());
    const int row = static_cast<int>(it.get_group_linear_id());
    const float w0 = hc_read[0], w1 = hc_read[1], w2 = hc_read[2];
    const int off = row * kDim;
    float vals[kDim / 256];
    float ss = 0.f;
    const size_t sbase = static_cast<size_t>(row) * 3 * kDim;
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = i + t * 256;
      const size_t sb = sbase + static_cast<size_t>(j);
      const float v = streams[sb] * w0 + streams[sb + kDim] * w1 + streams[sb + 2 * kDim] * w2;
      vals[t] = v;
      ss += v * v;
    }
    const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / float(kDim) + kEps);
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = i + t * 256;
      const float y = vals[t] * inv * norm_w[j];
      if (out_f32)
        out_f32[off + j] = y;
      if (out_bf16)
        out_bf16[off + j] = bf16(y);
    }
  });
}

// Fused MoE top-of-block read: reads streams ONCE and outputs BOTH (skip_f32, skip_bf16) AND (x_f32, x_bf16)!
sycl::event k_read_streams_dual(sycl::queue &q, const float *streams, const float *hc_moe_r, const float *moe_norm,
                                const float *hc_attn_r, const float *attn_norm, float *skip_f32, bf16 *skip_bf16,
                                float *x_f32, bf16 *x_bf16, int rows) {
  static const bool read_esimd = []() {
    const char *e = std::getenv("XEN_NEMO_READ_STREAMS_ESIMD");
    return !e || std::atoi(e) != 0;
  }();
  if (read_esimd) {
    constexpr int kWg = 24;
    return q.parallel_for<NemoReadStreamsDualEsimdK>(
        sycl::nd_range<1>(size_t(rows) * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<256>();
          const int tid = static_cast<int>(it.get_local_id(0));
          const int row = static_cast<int>(it.get_group(0));
          const int j0 = tid * 128;
          const size_t sbase = static_cast<size_t>(row) * 3u * kDim + static_cast<size_t>(j0);
          const size_t off = static_cast<size_t>(row) * kDim + static_cast<size_t>(j0);
          const float m0 = hc_moe_r[0], m1 = hc_moe_r[1], m2 = hc_moe_r[2];
          const float a0 = hc_attn_r[0], a1 = hc_attn_r[1], a2 = hc_attn_r[2];
          const esimd::simd<float, 64> s00 = esimd::block_load<float, 64>(streams + sbase);
          const esimd::simd<float, 64> s01 = esimd::block_load<float, 64>(streams + sbase + 64);
          const esimd::simd<float, 64> s10 = esimd::block_load<float, 64>(streams + sbase + kDim);
          const esimd::simd<float, 64> s11 = esimd::block_load<float, 64>(streams + sbase + kDim + 64);
          const esimd::simd<float, 64> s20 = esimd::block_load<float, 64>(streams + sbase + 2 * kDim);
          const esimd::simd<float, 64> s21 = esimd::block_load<float, 64>(streams + sbase + 2 * kDim + 64);
          const esimd::simd<float, 64> vm0 = s00 * m0 + s10 * m1 + s20 * m2;
          const esimd::simd<float, 64> vm1 = s01 * m0 + s11 * m1 + s21 * m2;
          const esimd::simd<float, 64> va0 = s00 * a0 + s10 * a1 + s20 * a2;
          const esimd::simd<float, 64> va1 = s01 * a0 + s11 * a1 + s21 * a2;
          const float ssm = esimd::reduce<float>(vm0 * vm0 + vm1 * vm1, std::plus<>{});
          const float ssa = esimd::reduce<float>(va0 * va0 + va1 * va1, std::plus<>{});
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)), esimd::simd<float, 1>(ssm));
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(128u + static_cast<uint32_t>(tid * 4)), esimd::simd<float, 1>(ssa));
          if (tid < 8) {
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((kWg + tid) * 4)), esimd::simd<float, 1>(0.f));
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(128u + static_cast<uint32_t>((kWg + tid) * 4)), esimd::simd<float, 1>(0.f));
          }
          esimd::barrier();
          const float inv_m = esimd::rsqrt(esimd::simd<float, 1>(
              esimd::reduce<float>(esimd::slm_block_load<float, 32>(0), std::plus<>{}) / float(kDim) + kEps))[0];
          const float inv_a = esimd::rsqrt(esimd::simd<float, 1>(
              esimd::reduce<float>(esimd::slm_block_load<float, 32>(128u), std::plus<>{}) / float(kDim) + kEps))[0];
          const esimd::simd<float, 64> ym0 = vm0 * inv_m * esimd::block_load<float, 64>(moe_norm + j0);
          const esimd::simd<float, 64> ym1 = vm1 * inv_m * esimd::block_load<float, 64>(moe_norm + j0 + 64);
          const esimd::simd<float, 64> ya0 = va0 * inv_a * esimd::block_load<float, 64>(attn_norm + j0);
          const esimd::simd<float, 64> ya1 = va1 * inv_a * esimd::block_load<float, 64>(attn_norm + j0 + 64);
          esimd::block_store<float, 64>(skip_f32 + off, ym0);
          esimd::block_store<float, 64>(skip_f32 + off + 64, ym1);
          esimd::simd<bf16, 128> mb, ab;
          mb.template select<64, 1>(0) = esimd::simd<bf16, 64>(ym0);
          mb.template select<64, 1>(64) = esimd::simd<bf16, 64>(ym1);
          esimd::block_store<bf16, 128>(skip_bf16 + off, mb);
          esimd::block_store<float, 64>(x_f32 + off, ya0);
          esimd::block_store<float, 64>(x_f32 + off + 64, ya1);
          ab.template select<64, 1>(0) = esimd::simd<bf16, 64>(ya0);
          ab.template select<64, 1>(64) = esimd::simd<bf16, 64>(ya1);
          esimd::block_store<bf16, 128>(x_bf16 + off, ab);
        });
  }
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * 256, 256), [=](sycl::nd_item<1> it) {
    const int i = static_cast<int>(it.get_local_linear_id());
    const int row = static_cast<int>(it.get_group_linear_id());
    const float m0 = hc_moe_r[0], m1 = hc_moe_r[1], m2 = hc_moe_r[2];
    const float a0 = hc_attn_r[0], a1 = hc_attn_r[1], a2 = hc_attn_r[2];
    const int off = row * kDim;
    float mv[kDim / 256], av[kDim / 256];
    float ssm = 0.f, ssa = 0.f;
    const size_t sbase = static_cast<size_t>(row) * 3 * kDim;
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = i + t * 256;
      const size_t sb = sbase + static_cast<size_t>(j);
      const float s0 = streams[sb], s1 = streams[sb + kDim], s2 = streams[sb + 2 * kDim];
      const float vm = s0 * m0 + s1 * m1 + s2 * m2;
      const float va = s0 * a0 + s1 * a1 + s2 * a2;
      mv[t] = vm;
      av[t] = va;
      ssm += vm * vm;
      ssa += va * va;
    }
    const float inv_m =
        sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ssm, sycl::plus<float>()) / float(kDim) + kEps);
    const float inv_a =
        sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ssa, sycl::plus<float>()) / float(kDim) + kEps);
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = i + t * 256;
      const float ym = mv[t] * inv_m * moe_norm[j];
      const float ya = av[t] * inv_a * attn_norm[j];
      skip_f32[off + j] = ym;
      skip_bf16[off + j] = bf16(ym);
      x_f32[off + j] = ya;
      x_bf16[off + j] = bf16(ya);
    }
  });
}

sycl::event k_write_streams_bf16(sycl::queue &q, float *streams, const float *mix, const float *wr, const bf16 *y,
                                 int rows) {
  return q.parallel_for(sycl::range<1>(size_t(rows) * kDim), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    const size_t r = i / kDim, c = i % kDim;
    const size_t sb = r * 3 * kDim + c;
    const float a = streams[sb], b = streams[sb + kDim], s2 = streams[sb + 2 * kDim];
    const float yv = float(y[i]);
    streams[sb] = mix[0] * a + mix[1] * b + mix[2] * s2 + wr[0] * yv;
    streams[sb + kDim] = mix[3] * a + mix[4] * b + mix[5] * s2 + wr[1] * yv;
    streams[sb + 2 * kDim] = mix[6] * a + mix[7] * b + mix[8] * s2 + wr[2] * yv;
  });
}

// Fused post-attention write_streams + read_streams + RMSNorm -> writes bf16 directly for FFN!
sycl::event k_write_streams_bf16_and_read_bf16(sycl::queue &q, float *streams, const float *mix, const float *wr,
                                               const bf16 *y, const float *next_read, const float *next_norm,
                                               bf16 *next_bf16, int rows) {
  static const bool esimd_st = []() {
    const char *e = std::getenv("XEN_NEMO_STREAMS_ESIMD");
    return !e || std::atoi(e) != 0;
  }();
  static const int esimd_min_rows = []() {
    const char *e = std::getenv("XEN_NEMO_STREAMS_ESIMD_MIN_ROWS");
    return e ? std::max(1, std::atoi(e)) : 1;
  }();
  if (esimd_st && rows >= esimd_min_rows) {
    constexpr int kWg = 24;  // 24 x 128 = 3072 (kDim) -> 256-byte coalesced LSC block loads & stores!
    return q.parallel_for(sycl::nd_range<1>(size_t(rows) * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<128>();
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const int j0 = tid * 128;
      const size_t sbase = static_cast<size_t>(row) * 3u * kDim + static_cast<size_t>(j0);
      const size_t off = static_cast<size_t>(row) * kDim + static_cast<size_t>(j0);
      const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
      const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
      const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
      const float w0 = wr[0], w1 = wr[1], w2 = wr[2];
      const float r0 = next_read[0], r1 = next_read[1], r2 = next_read[2];

      const esimd::simd<float, 64> a0 = esimd::block_load<float, 64>(streams + sbase);
      const esimd::simd<float, 64> a1 = esimd::block_load<float, 64>(streams + sbase + 64);
      const esimd::simd<float, 64> b0 = esimd::block_load<float, 64>(streams + sbase + kDim);
      const esimd::simd<float, 64> b1 = esimd::block_load<float, 64>(streams + sbase + kDim + 64);
      const esimd::simd<float, 64> c0 = esimd::block_load<float, 64>(streams + sbase + 2 * kDim);
      const esimd::simd<float, 64> c1 = esimd::block_load<float, 64>(streams + sbase + 2 * kDim + 64);
      const esimd::simd<float, 64> y0(esimd::block_load<bf16, 64>(y + off));
      const esimd::simd<float, 64> y1(esimd::block_load<bf16, 64>(y + off + 64));

      const esimd::simd<float, 64> u00 = m0 * a0 + m1 * b0 + m2 * c0 + w0 * y0;
      const esimd::simd<float, 64> u01 = m0 * a1 + m1 * b1 + m2 * c1 + w0 * y1;
      const esimd::simd<float, 64> u10 = m3 * a0 + m4 * b0 + m5 * c0 + w1 * y0;
      const esimd::simd<float, 64> u11 = m3 * a1 + m4 * b1 + m5 * c1 + w1 * y1;
      const esimd::simd<float, 64> u20 = m6 * a0 + m7 * b0 + m8 * c0 + w2 * y0;
      const esimd::simd<float, 64> u21 = m6 * a1 + m7 * b1 + m8 * c1 + w2 * y1;

      esimd::block_store<float, 64>(streams + sbase, u00);
      esimd::block_store<float, 64>(streams + sbase + 64, u01);
      esimd::block_store<float, 64>(streams + sbase + kDim, u10);
      esimd::block_store<float, 64>(streams + sbase + kDim + 64, u11);
      esimd::block_store<float, 64>(streams + sbase + 2 * kDim, u20);
      esimd::block_store<float, 64>(streams + sbase + 2 * kDim + 64, u21);

      const esimd::simd<float, 64> nv0 = u00 * r0 + u10 * r1 + u20 * r2;
      const esimd::simd<float, 64> nv1 = u01 * r0 + u11 * r1 + u21 * r2;
      const float ss = esimd::reduce<float>(nv0 * nv0 + nv1 * nv1, std::plus<>{});
      esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)), esimd::simd<float, 1>(ss));
      if (tid < 8)
        esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((kWg + tid) * 4)), esimd::simd<float, 1>(0.f));
      esimd::barrier();
      const float total_ss = esimd::reduce<float>(esimd::slm_block_load<float, 32>(0), std::plus<>{});
      const float inv = esimd::rsqrt(esimd::simd<float, 1>(total_ss / float(kDim) + kEps))[0];

      const esimd::simd<float, 64> nw0 = esimd::block_load<float, 64>(next_norm + j0);
      const esimd::simd<float, 64> nw1 = esimd::block_load<float, 64>(next_norm + j0 + 64);
      esimd::simd<bf16, 128> out_b;
      out_b.template select<64, 1>(0) = esimd::simd<bf16, 64>(nv0 * inv * nw0);
      out_b.template select<64, 1>(64) = esimd::simd<bf16, 64>(nv1 * inv * nw1);
      esimd::block_store<bf16, 128>(next_bf16 + off, out_b);
    });
  }
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * 256, 256), [=](sycl::nd_item<1> it) {
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int row = static_cast<int>(it.get_group_linear_id());
    const int off = row * kDim;
    const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
    const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
    const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
    const float w0 = wr[0], w1 = wr[1], w2 = wr[2];
    const float r0 = next_read[0], r1 = next_read[1], r2 = next_read[2];
    float vals[kDim / 256];
    float ss = 0.f;
    const size_t sbase = static_cast<size_t>(row) * 3 * kDim;
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = tid + t * 256;
      const size_t i = static_cast<size_t>(off + j);
      const size_t sb = sbase + static_cast<size_t>(j);
      const float a = streams[sb], b = streams[sb + kDim], c = streams[sb + 2 * kDim];
      const float yv = float(y[i]);
      const float u0 = m0 * a + m1 * b + m2 * c + w0 * yv;
      const float u1 = m3 * a + m4 * b + m5 * c + w1 * yv;
      const float u2 = m6 * a + m7 * b + m8 * c + w2 * yv;
      streams[sb] = u0;
      streams[sb + kDim] = u1;
      streams[sb + 2 * kDim] = u2;
      const float nv = u0 * r0 + u1 * r1 + u2 * r2;
      vals[t] = nv;
      ss += nv * nv;
    }
    const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / float(kDim) + kEps);
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = tid + t * 256;
      next_bf16[off + j] = bf16(vals[t] * inv * next_norm[j]);
    }
  });
}

// Fused end-of-block write_streams (+ optional MoE routed add) + NEXT block's top-of-block read_streams + RMSNorm!
// Eliminates 40 separate k_read_streams_* launches & 40 full-DRAM sweeps of streams per decode step!
template <bool AddRouted, bool NextDual>
sycl::event k_write_streams_and_next(sycl::queue &q, float *streams, const float *mix, const float *wr, const bf16 *y,
                                     const float *routed, const float *next_attn_r, const float *next_attn_norm,
                                     float *next_x_f32, bf16 *next_x_bf16, const float *next_moe_r,
                                     const float *next_moe_norm, float *next_skip_f32, bf16 *next_skip_bf16, int rows) {
  static const bool esimd_st = []() {
    const char *e = std::getenv("XEN_NEMO_STREAMS_ESIMD");
    return !e || std::atoi(e) != 0;
  }();
  static const int esimd_min_rows = []() {
    const char *e = std::getenv("XEN_NEMO_STREAMS_ESIMD_MIN_ROWS");
    return e ? std::max(1, std::atoi(e)) : 1;
  }();
  if (esimd_st && rows >= esimd_min_rows) {
    constexpr int kWg = 24;  // 24 x 128 = 3072 (kDim)
    return q.parallel_for(sycl::nd_range<1>(size_t(rows) * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<256>();
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const int j0 = tid * 128;
      const size_t sbase = static_cast<size_t>(row) * 3u * kDim + static_cast<size_t>(j0);
      const size_t off = static_cast<size_t>(row) * kDim + static_cast<size_t>(j0);
      const size_t yoff = AddRouted ? (static_cast<size_t>(row) * kMoeArN + static_cast<size_t>(j0)) : off;
      const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
      const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
      const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
      const float w0 = wr[0], w1 = wr[1], w2 = wr[2];
      const float a0 = next_attn_r[0], a1 = next_attn_r[1], a2 = next_attn_r[2];
      const float r0 = NextDual ? next_moe_r[0] : 0.f;
      const float r1 = NextDual ? next_moe_r[1] : 0.f;
      const float r2 = NextDual ? next_moe_r[2] : 0.f;

      const esimd::simd<float, 64> s00 = esimd::block_load<float, 64>(streams + sbase);
      const esimd::simd<float, 64> s01 = esimd::block_load<float, 64>(streams + sbase + 64);
      const esimd::simd<float, 64> s10 = esimd::block_load<float, 64>(streams + sbase + kDim);
      const esimd::simd<float, 64> s11 = esimd::block_load<float, 64>(streams + sbase + kDim + 64);
      const esimd::simd<float, 64> s20 = esimd::block_load<float, 64>(streams + sbase + 2 * kDim);
      const esimd::simd<float, 64> s21 = esimd::block_load<float, 64>(streams + sbase + 2 * kDim + 64);
      esimd::simd<float, 64> y0(esimd::block_load<bf16, 64>(y + yoff));
      esimd::simd<float, 64> y1(esimd::block_load<bf16, 64>(y + yoff + 64));
      if constexpr (AddRouted) {
        y0 += esimd::block_load<float, 64>(routed + off);
        y1 += esimd::block_load<float, 64>(routed + off + 64);
      }

      const esimd::simd<float, 64> u00 = m0 * s00 + m1 * s10 + m2 * s20 + w0 * y0;
      const esimd::simd<float, 64> u01 = m0 * s01 + m1 * s11 + m2 * s21 + w0 * y1;
      const esimd::simd<float, 64> u10 = m3 * s00 + m4 * s10 + m5 * s20 + w1 * y0;
      const esimd::simd<float, 64> u11 = m3 * s01 + m4 * s11 + m5 * s21 + w1 * y1;
      const esimd::simd<float, 64> u20 = m6 * s00 + m7 * s10 + m8 * s20 + w2 * y0;
      const esimd::simd<float, 64> u21 = m6 * s01 + m7 * s11 + m8 * s21 + w2 * y1;

      esimd::block_store<float, 64>(streams + sbase, u00);
      esimd::block_store<float, 64>(streams + sbase + 64, u01);
      esimd::block_store<float, 64>(streams + sbase + kDim, u10);
      esimd::block_store<float, 64>(streams + sbase + kDim + 64, u11);
      esimd::block_store<float, 64>(streams + sbase + 2 * kDim, u20);
      esimd::block_store<float, 64>(streams + sbase + 2 * kDim + 64, u21);

      const esimd::simd<float, 64> va0 = u00 * a0 + u10 * a1 + u20 * a2;
      const esimd::simd<float, 64> va1 = u01 * a0 + u11 * a1 + u21 * a2;
      const float ssa = esimd::reduce<float>(va0 * va0 + va1 * va1, std::plus<>{});
      esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)), esimd::simd<float, 1>(ssa));
      if (tid < 8)
        esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((kWg + tid) * 4)), esimd::simd<float, 1>(0.f));

      esimd::simd<float, 64> vm0, vm1;
      if constexpr (NextDual) {
        vm0 = u00 * r0 + u10 * r1 + u20 * r2;
        vm1 = u01 * r0 + u11 * r1 + u21 * r2;
        const float ssm = esimd::reduce<float>(vm0 * vm0 + vm1 * vm1, std::plus<>{});
        esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(128u + static_cast<uint32_t>(tid * 4)), esimd::simd<float, 1>(ssm));
        if (tid < 8)
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(128u + static_cast<uint32_t>((kWg + tid) * 4)), esimd::simd<float, 1>(0.f));
      }
      esimd::barrier();

      const float inv_a = esimd::rsqrt(esimd::simd<float, 1>(
          esimd::reduce<float>(esimd::slm_block_load<float, 32>(0), std::plus<>{}) / float(kDim) + kEps))[0];
      const esimd::simd<float, 64> na0 = esimd::block_load<float, 64>(next_attn_norm + j0);
      const esimd::simd<float, 64> na1 = esimd::block_load<float, 64>(next_attn_norm + j0 + 64);
      const esimd::simd<float, 64> ya0 = va0 * inv_a * na0;
      const esimd::simd<float, 64> ya1 = va1 * inv_a * na1;
      if (next_x_f32) {
        esimd::block_store<float, 64>(next_x_f32 + off, ya0);
        esimd::block_store<float, 64>(next_x_f32 + off + 64, ya1);
      }
      esimd::simd<bf16, 128> xa_b;
      xa_b.template select<64, 1>(0) = esimd::simd<bf16, 64>(ya0);
      xa_b.template select<64, 1>(64) = esimd::simd<bf16, 64>(ya1);
      esimd::block_store<bf16, 128>(next_x_bf16 + off, xa_b);

      if constexpr (NextDual) {
        const float inv_m = esimd::rsqrt(esimd::simd<float, 1>(
            esimd::reduce<float>(esimd::slm_block_load<float, 32>(128), std::plus<>{}) / float(kDim) + kEps))[0];
        const esimd::simd<float, 64> nm0 = esimd::block_load<float, 64>(next_moe_norm + j0);
        const esimd::simd<float, 64> nm1 = esimd::block_load<float, 64>(next_moe_norm + j0 + 64);
        const esimd::simd<float, 64> ym0 = vm0 * inv_m * nm0;
        const esimd::simd<float, 64> ym1 = vm1 * inv_m * nm1;
        if (next_skip_f32) {
          esimd::block_store<float, 64>(next_skip_f32 + off, ym0);
          esimd::block_store<float, 64>(next_skip_f32 + off + 64, ym1);
        }
        esimd::simd<bf16, 128> xm_b;
        xm_b.template select<64, 1>(0) = esimd::simd<bf16, 64>(ym0);
        xm_b.template select<64, 1>(64) = esimd::simd<bf16, 64>(ym1);
        esimd::block_store<bf16, 128>(next_skip_bf16 + off, xm_b);
      }
    });
  }
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * 256, 256), [=](sycl::nd_item<1> it) {
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int row = static_cast<int>(it.get_group_linear_id());
    const int off = row * kDim;
    const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
    const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
    const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
    const float w0 = wr[0], w1 = wr[1], w2 = wr[2];
    const float a0 = next_attn_r[0], a1 = next_attn_r[1], a2 = next_attn_r[2];
    const float r0 = NextDual ? next_moe_r[0] : 0.f;
    const float r1 = NextDual ? next_moe_r[1] : 0.f;
    const float r2 = NextDual ? next_moe_r[2] : 0.f;
    float av[kDim / 256], mv[kDim / 256];
    float ssa = 0.f, ssm = 0.f;
    const size_t sbase = static_cast<size_t>(row) * 3 * kDim;
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = tid + t * 256;
      const size_t i = static_cast<size_t>(off + j);
      const size_t sb = sbase + static_cast<size_t>(j);
      const float s0 = streams[sb], s1 = streams[sb + kDim], s2 = streams[sb + 2 * kDim];
      const float yv = AddRouted ? (float(y[static_cast<size_t>(row) * kMoeArN + j]) + routed[i]) : float(y[i]);
      const float u0 = m0 * s0 + m1 * s1 + m2 * s2 + w0 * yv;
      const float u1 = m3 * s0 + m4 * s1 + m5 * s2 + w1 * yv;
      const float u2 = m6 * s0 + m7 * s1 + m8 * s2 + w2 * yv;
      streams[sb] = u0;
      streams[sb + kDim] = u1;
      streams[sb + 2 * kDim] = u2;
      const float va = u0 * a0 + u1 * a1 + u2 * a2;
      av[t] = va;
      ssa += va * va;
      if constexpr (NextDual) {
        const float vm = u0 * r0 + u1 * r1 + u2 * r2;
        mv[t] = vm;
        ssm += vm * vm;
      }
    }
    const float inv_a =
        sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ssa, sycl::plus<float>()) / float(kDim) + kEps);
    const float inv_m = NextDual
                            ? sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ssm, sycl::plus<float>()) /
                                              float(kDim) +
                                          kEps)
                            : 0.f;
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = tid + t * 256;
      const float ya = av[t] * inv_a * next_attn_norm[j];
      if (next_x_f32)
        next_x_f32[off + j] = ya;
      next_x_bf16[off + j] = bf16(ya);
      if constexpr (NextDual) {
        const float ym = mv[t] * inv_m * next_moe_norm[j];
        if (next_skip_f32)
          next_skip_f32[off + j] = ym;
        next_skip_bf16[off + j] = bf16(ym);
      }
    }
  });
}

sycl::event k_add_moe_and_write_streams(sycl::queue &q, float *streams, const float *mix, const float *wr,
                                        const bf16 *moe_sum, const float *routed, int rows) {
  return q.parallel_for(sycl::range<1>(size_t(rows) * kDim), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    const size_t r = i / kDim, c = i % kDim;
    const size_t sb = r * 3 * kDim + c;
    const float a = streams[sb], b = streams[sb + kDim], s2 = streams[sb + 2 * kDim];
    const float yv = float(moe_sum[r * kMoeArN + c]) + routed[i];
    streams[sb] = mix[0] * a + mix[1] * b + mix[2] * s2 + wr[0] * yv;
    streams[sb + kDim] = mix[3] * a + mix[4] * b + mix[5] * s2 + wr[1] * yv;
    streams[sb + 2 * kDim] = mix[6] * a + mix[7] * b + mix[8] * s2 + wr[2] * yv;
  });
}

// Fused RMSNorm of MoE reduced slice (bf16[row*3840 + 3072..3840)) -> bf16 directly for ffn_latent_up!
sycl::event k_rms_moe_reduced_bf16(sycl::queue &q, const bf16 *moe_sum, const float *norm_w, bf16 *out_bf16, int rows) {
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * 256, 256), [=](sycl::nd_item<1> it) {
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int row = static_cast<int>(it.get_group_linear_id());
    const bf16 *src = moe_sum + static_cast<size_t>(row) * kMoeArN + kDim;
    bf16 *dst = out_bf16 + static_cast<size_t>(row) * kLatent;
    float v[kLatent / 256];
    float ss = 0.f;
#pragma unroll
    for (int t = 0; t < kLatent / 256; ++t) {
      const int j = tid + t * 256;
      v[t] = float(src[j]);
      ss += v[t] * v[t];
    }
    const float inv =
        sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / float(kLatent) + kEps);
#pragma unroll
    for (int t = 0; t < kLatent / 256; ++t) {
      const int j = tid + t * 256;
      dst[j] = bf16(v[t] * inv * norm_w[j]);
    }
  });
}

// Vectorized ESIMD fused clamped squared_relu + bf16 cast (32 floats/item, Wg=64 -> full DRAM BW!)
sycl::event k_squared_relu_to_bf16(sycl::queue &q, const float *h, bf16 *out, size_t count) {
  if (count >= 32 && (count % 32) == 0) {
    constexpr size_t kWg = 64;
    const size_t nblk = count / 32;
    const size_t global = ((nblk + kWg - 1) / kWg) * kWg;
    return q.parallel_for(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
      const size_t b = it.get_global_id(0);
      if (b >= nblk)
        return;
      const esimd::simd<float, 32> v = esimd::block_load<float, 32>(h + b * 32);
      const esimd::simd<float, 32> pos = esimd::max<float>(v, esimd::simd<float, 32>(0.f)) * (1.f / 16.f);
      const esimd::simd<float, 32> em2 = esimd::exp(-2.f * pos);
      const esimd::simd<float, 32> u = 16.f * ((1.f - em2) / (1.f + em2));
      const esimd::simd<bf16, 32> ho = u * u;
      esimd::block_store<bf16, 32>(out + b * 32, ho);
    });
  }
  return q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> j) {
    const float u = 16.f * sycl::tanh(sycl::fmax(0.f, h[j]) * (1.f / 16.f));
    out[j] = bf16(u * u);
  });
}

// Vectorized float4 FP32 router GEMV (exact match to model.cpp, 100% coalesced 256B loads!)
sycl::event k_router_f32(sycl::queue &q, const float *x, const float *w, float *logits, int rows) {
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * kExperts * 16, 16),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                          const int g = static_cast<int>(it.get_group_linear_id());
                          const int r = g / kExperts, c = g % kExperts;
                          const int lane = static_cast<int>(it.get_local_linear_id());
                          const auto *xr = reinterpret_cast<const sycl::float4 *>(x + static_cast<size_t>(r) * kDim);
                          const auto *wr = reinterpret_cast<const sycl::float4 *>(w + static_cast<size_t>(c) * kDim);
                          float acc = 0.f;
                          for (int j = lane; j < kDim / 4; j += 16) {
                            const sycl::float4 xv = xr[j], wv = wr[j];
                            acc += xv.x() * wv.x() + xv.y() * wv.y() + xv.z() * wv.z() + xv.w() * wv.w();
                          }
                          const float sum = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
                          if (lane == 0)
                            logits[static_cast<size_t>(r) * kExperts + c] = sum;
                        });
}

// High-occupancy 16-lane sub-group top-10 router (16 rows/WG, zero SLM, zero workgroup barriers, bit-exact tie-break!)
sycl::event k_route_top10(sycl::queue &q, const float *all_logits, const float *bias, int *all_ids, float *all_weights,
                          int rows) {
  constexpr int kSg = 16;
  constexpr int kPer = kExperts / kSg; // 32 experts per lane
  constexpr int kWgRows = 16;          // 256 threads/WG
  static_assert(kExperts == kSg * kPer, "kExperts must be divisible by 16");
  const size_t nwg = (static_cast<size_t>(rows) + kWgRows - 1) / kWgRows;
  return q.parallel_for(
      sycl::nd_range<1>(nwg * (kWgRows * kSg), kWgRows * kSg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
        const auto sg = it.get_sub_group();
        const int row = static_cast<int>(it.get_group_linear_id()) * kWgRows +
                        static_cast<int>(sg.get_group_linear_id());
        if (row >= rows)
          return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const float *logits = all_logits + static_cast<size_t>(row) * kExperts;
        int *ids = all_ids + static_cast<size_t>(row) * kRoutes;
        float *weights = all_weights + static_cast<size_t>(row) * kRoutes;

        float probs[kPer];
        float sc[kPer];
#pragma unroll
        for (int x = 0; x < kPer; ++x) {
          const int e = x * kSg + lane;
          const float p = 1.f / (1.f + sycl::exp(-logits[e]));
          probs[x] = p;
          sc[x] = p + bias[e];
        }

        int my_id = -1;
        float my_w = 0.f;
        float sum = 0.f;
        for (int r = 0; r < kRoutes; ++r) {
          float lm = -std::numeric_limits<float>::infinity();
          int lx = -1;
#pragma unroll
          for (int x = 0; x < kPer; ++x) {
            if (sc[x] > lm) {
              lm = sc[x];
              lx = x;
            }
          }
          const float gmx = sycl::reduce_over_group(sg, lm, sycl::maximum<float>());
          const int cand = (lx >= 0 && lm == gmx) ? (lx * kSg + lane) : kExperts;
          const int best = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
          if (best == kExperts) {
            const float nanv = std::numeric_limits<float>::quiet_NaN();
            if (lane == r) {
              my_id = -1;
              my_w = nanv;
            }
            sum += nanv;
          } else {
            const int owner = best & (kSg - 1);
            const int bx = best >> 4;
            float my_p = 0.f;
            if (lane == owner) {
              my_p = probs[bx];
              sc[bx] = -std::numeric_limits<float>::infinity();
            }
            const float wp = sycl::select_from_group(sg, my_p, static_cast<uint32_t>(owner));
            if (lane == r) {
              my_id = best;
              my_w = wp;
            }
            sum += wp;
          }
        }
        if (lane < kRoutes) {
          const float denom = sycl::fmax(sum, 6.103515625e-5f);
          ids[lane] = my_id;
          weights[lane] = my_w / denom * 3.16f;
        }
      });
}

sycl::event k_pick_rows(sycl::queue &q, const float *logits, int rows, int vpc, int *scratch, Winner *winners) {
  const int groups = vpc / 256;
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * groups * 256, 256), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group_linear_id());
    const int row = g / groups, tile = g % groups;
    const int i = tile * 256 + static_cast<int>(it.get_local_linear_id());
    const float *p = logits + static_cast<size_t>(row) * vpc;
    const float v = p[i];
    const float mx = sycl::reduce_over_group(it.get_group(), v, sycl::maximum<float>());
    const int best = sycl::reduce_over_group(it.get_group(), v == mx ? i : vpc, sycl::minimum<int>());
    if (it.get_local_linear_id() == 0)
      scratch[g] = best;
  });
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * 256, 256), [=](sycl::nd_item<1> it) {
    const int row = static_cast<int>(it.get_group_linear_id());
    const int lid = static_cast<int>(it.get_local_linear_id());
    const float *p = logits + static_cast<size_t>(row) * vpc;
    const int *tile_best = scratch + static_cast<size_t>(row) * groups;
    float best_v = -std::numeric_limits<float>::infinity();
    int best_i = vpc;
    for (int t = lid; t < groups; t += 256) {
      const int idx = tile_best[t];
      const float v = idx < vpc ? p[idx] : std::numeric_limits<float>::quiet_NaN();
      if (v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
      }
    }
    const float mx = sycl::reduce_over_group(it.get_group(), best_v, sycl::maximum<float>());
    const int win = sycl::reduce_over_group(it.get_group(), best_v == mx ? best_i : vpc, sycl::minimum<int>());
    if (lid == 0)
      winners[row] = {mx, -std::numeric_limits<float>::infinity(), win < vpc ? win : -1};
  });
}

// ---------- Fused Row-Major Head-Sharded GDP kernels (LH = 12 TP2, 6 TP4) ----------
// qkvg layout per row r: [Q (q_w) | K (3*q_w) | V (3*v_w) | Gate (v_w)], stride = ch + v_w!
// ab_in layout per row r: [alpha (LH) | beta (3*LH) | pad], stride = ab_stride (48 TP2, 32 TP4)!
static int nemo_gdp_state_esimd_mode() {
  static const int mode = []() {
    const char *e = std::getenv("XEN_NEMO_GDP_STATE_ESIMD");
    return e ? std::atoi(e) : 2;  // 2=96-WG bit-exact 16-lane ESIMD unified Plain==Verify (default), 0=scalar, 1=2-col
  }();
  return mode;
}

// Bit-exact 16-lane strided dot product of two 128-float vectors stored as (lo[64], hi[64]).
// Accumulates lane j = sum_{k=0..7} a[j+16k]*b[j+16k] in simd<float,16>, then tree-reduces 16 lanes:
// matches 16-lane SYCL subgroup reduction bit-for-bit with half the register pressure!
static inline float esimd_dot128_sg16(esimd::simd<float, 64> a0, esimd::simd<float, 64> a1,
                                      esimd::simd<float, 64> b0, esimd::simd<float, 64> b1) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 16> p = a0.template select<16, 1>(0) * b0.template select<16, 1>(0);
  p += a0.template select<16, 1>(16) * b0.template select<16, 1>(16);
  p += a0.template select<16, 1>(32) * b0.template select<16, 1>(32);
  p += a0.template select<16, 1>(48) * b0.template select<16, 1>(48);
  p += a1.template select<16, 1>(0) * b1.template select<16, 1>(0);
  p += a1.template select<16, 1>(16) * b1.template select<16, 1>(16);
  p += a1.template select<16, 1>(32) * b1.template select<16, 1>(32);
  p += a1.template select<16, 1>(48) * b1.template select<16, 1>(48);
  return esimd::reduce<float>(p, std::plus<>{});
}

// High-occupancy 96-WG (kWg=8, 3 WGs/XeCore on 32 XeCores!) 1-col ESIMD GDP state + 1-thread/head ESIMD RMSNorm.
// Used identically for BOTH rows==1 (Plain, state_tape==nullptr) and rows>=1 (Verify, state_tape!=nullptr)!
template <int LH>
void k_gdp_state_1col_esimd(sycl::queue &q, const float *qkvg, const float *cout, const float *decay,
                            const float *beta, const float *norm, float *state, float *state_tape,
                            float *result, bf16 *result_bf16, int rows, const int32_t *tree_parent = nullptr) {
  constexpr int q_w = LH * kGdpKey;
  constexpr int v_w = LH * kGdpVal;
  constexpr int v_off = (1 + kGdpUpdates) * q_w;
  constexpr int ch = v_off + kGdpUpdates * v_w;
  constexpr int stride_qkvg = ch + v_w;
  const size_t state_sz = size_t(v_w) * kGdpKey;
  constexpr int kWg = 8;  // 768 / 8 = 96 WGs across 32 XeCores!
  q.parallel_for(sycl::nd_range<1>(size_t(v_w), kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int col = static_cast<int>(it.get_global_id(0));
    const int h = col / kGdpVal;
    float *sp = state + size_t(col) * kGdpKey;
    esimd::simd<float, 64> acc0 = esimd::block_load<float, 64>(sp);
    esimd::simd<float, 64> acc1 = esimd::block_load<float, 64>(sp + 64);
    for (int r = 0; r < rows; ++r) {
      if (state_tape && tree_parent && r > 0) {
        const int pr = tree_parent[r];
        if (pr >= 0 && pr < r && pr != r - 1) {
          const float *ps = state_tape + size_t(pr) * state_sz + size_t(col) * kGdpKey;
          acc0 = esimd::block_load<float, 64>(ps);
          acc1 = esimd::block_load<float, 64>(ps + 64);
        }
      }
      const float dec = decay[size_t(r) * LH + h];
      acc0 *= dec;
      acc1 *= dec;
      const float *row_c = cout + size_t(r) * ch;
#pragma unroll
      for (int u = 0; u < kGdpUpdates; ++u) {
        const float *kp = row_c + q_w + u * q_w + h * kGdpKey;
        const esimd::simd<float, 64> k0 = esimd::block_load<float, 64>(kp);
        const esimd::simd<float, 64> k1 = esimd::block_load<float, 64>(kp + 64);
        const float dot = esimd_dot128_sg16(acc0, acc1, k0, k1);
        const float delta = (row_c[v_off + u * v_w + col] - dot) * beta[(size_t(r) * kGdpUpdates + u) * LH + h];
        acc0 += delta * k0;
        acc1 += delta * k1;
      }
      const float *qp = row_c + h * kGdpKey;
      const esimd::simd<float, 64> q0 = esimd::block_load<float, 64>(qp);
      const esimd::simd<float, 64> q1 = esimd::block_load<float, 64>(qp + 64);
      const float out = esimd_dot128_sg16(acc0, acc1, q0, q1);
      const float gv = qkvg[size_t(r) * stride_qkvg + ch + col];
      const float sig = 1.f / (1.f + esimd::exp(esimd::simd<float, 1>(-gv))[0]);
      result[size_t(r) * v_w + col] = (out * 0.08838834764831845f) * (gv * sig);
      if (state_tape) {
        float *st = state_tape + size_t(r) * state_sz + size_t(col) * kGdpKey;
        esimd::block_store<float, 64>(st, acc0);
        esimd::block_store<float, 64>(st + 64, acc1);
      }
    }
    esimd::block_store<float, 64>(sp, acc0);
    esimd::block_store<float, 64>(sp + 64, acc1);
  });
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * LH, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int idx = static_cast<int>(it.get_global_id(0));
    const int r = idx / LH;
    const int h = idx % LH;
    const size_t off = size_t(r) * v_w + size_t(h) * kGdpVal;
    const esimd::simd<float, 64> v = esimd::block_load<float, 64>(result + off);
    const float ss = esimd::reduce<float>(v * v, std::plus<>{});
    const float inv = esimd::rsqrt(esimd::simd<float, 1>(ss / float(kGdpVal) + 1e-5f))[0];
    const esimd::simd<float, 64> nw = esimd::block_load<float, 64>(norm + size_t(h) * kGdpVal);
    const esimd::simd<bf16, 64> out = v * inv * nw;
    esimd::block_store<bf16, 64>(result_bf16 + off, out);
  });
}

template <int LH>
void run_gdp_kernels(sycl::queue &q, int rows, const float *qkvg, const float *ab_in, int ab_stride, float *cout,
                     float *history, float *state, float *decay, float *beta, const float *conv, const float *a,
                     const float *dt, const float *norm, float *gram, const kernels::nemo_gdp::GdpXmxScratch *gdp_xmx,
                     float *result, bf16 *result_bf16) {
  constexpr int q_w = LH * kGdpKey;
  constexpr int v_w = LH * kGdpVal;
  constexpr int v_off = (1 + kGdpUpdates) * q_w;
  constexpr int ch = v_off + kGdpUpdates * v_w;
  constexpr int stride_qkvg = ch + v_w;
  constexpr int nwg = ch / kGdpKey;
  static_assert(kGdpKey == 128 && ch % kGdpKey == 0 && stride_qkvg % kGdpKey == 0);

  if (rows == 1) {
    // 1. FUSED decode conv + history shift + Q/K norm + beta/decay activation (1 kernel instead of 2!)
    q.parallel_for(sycl::nd_range<1>(size_t(ch), kGdpKey), [=](sycl::nd_item<1> it) {
      const int i = static_cast<int>(it.get_global_linear_id());
      const float *w = conv + 4 * i;
      const float h0 = history[i];
      const float h1 = history[ch + i];
      const float h2 = history[2 * ch + i];
      const float raw = qkvg[i];
      history[i] = h1;
      history[ch + i] = h2;
      history[2 * ch + i] = raw;
      const float z = h0 * w[0] + h1 * w[1] + h2 * w[2] + raw * w[3];
      float y = z * dev_sigmoid(z);
      if (i < v_off) {
        const float ss = sycl::reduce_over_group(it.get_group(), y * y, sycl::plus<float>());
        y *= sycl::rsqrt(ss + kEps);
      }
      cout[i] = y;
      if (i < LH * kGdpUpdates)
        beta[i] = dev_sigmoid(ab_in[LH + i]);
      if (i < LH) {
        const float u = ab_in[i] + dt[i];
        const float sp = sycl::fmax(u, 0.f) + sycl::log1p(sycl::exp(-sycl::fabs(u)));
        decay[i] = sycl::exp(a[i] * sp);
      }
    });

    // 2. FUSED decode state recurrence + gate + per-head RMSNorm (eps=1e-5f) -> writes bf16 directly!
    if (nemo_gdp_state_esimd_mode() == 2) {
      k_gdp_state_1col_esimd<LH>(q, qkvg, cout, decay, beta, norm, state, nullptr, result, result_bf16, 1, nullptr);
      return;
    }
    constexpr int lanes = 16, span = kGdpKey / lanes;
    q.submit([&](sycl::handler &h_cg) {
      sycl::local_accessor<float> vals(kGdpVal, h_cg);
      h_cg.parallel_for(sycl::nd_range<1>(size_t(LH) * 512, 512),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(lanes)]] {
                          const auto sg = it.get_sub_group();
                          const int h = static_cast<int>(it.get_group_linear_id());
                          const int lid = static_cast<int>(it.get_local_linear_id());
                          const int sg_id = static_cast<int>(sg.get_group_linear_id());
                          const int lane = static_cast<int>(sg.get_local_linear_id());
                          const int v0 = sg_id * 2, v1 = v0 + 1;
                          const int col0 = h * kGdpVal + v0, col1 = col0 + 1;
                          float *sp0 = state + size_t(col0) * kGdpKey + lane;
                          float *sp1 = state + size_t(col1) * kGdpKey + lane;
                          float acc0[span], acc1[span];
                          const float dec = decay[h];
#pragma unroll
                          for (int k = 0; k < span; ++k) {
                            acc0[k] = sp0[k * lanes] * dec;
                            acc1[k] = sp1[k * lanes] * dec;
                          }
#pragma unroll
                          for (int u = 0; u < kGdpUpdates; ++u) {
                            const float *kp = cout + q_w + u * q_w + h * kGdpKey + lane;
                            float kv[span];
                            float dot0 = 0.f, dot1 = 0.f;
#pragma unroll
                            for (int k = 0; k < span; ++k) {
                              kv[k] = kp[k * lanes];
                              dot0 += acc0[k] * kv[k];
                              dot1 += acc1[k] * kv[k];
                            }
                            dot0 = sycl::reduce_over_group(sg, dot0, sycl::plus<float>());
                            dot1 = sycl::reduce_over_group(sg, dot1, sycl::plus<float>());
                            const float bu = beta[u * LH + h];
                            const float d0 = (cout[v_off + u * v_w + col0] - dot0) * bu;
                            const float d1 = (cout[v_off + u * v_w + col1] - dot1) * bu;
#pragma unroll
                            for (int k = 0; k < span; ++k) {
                              acc0[k] += d0 * kv[k];
                              acc1[k] += d1 * kv[k];
                            }
                          }
                          const float *qp = cout + h * kGdpKey + lane;
                          float out0 = 0.f, out1 = 0.f;
#pragma unroll
                          for (int k = 0; k < span; ++k) {
                            const float qv = qp[k * lanes];
                            out0 += acc0[k] * qv;
                            out1 += acc1[k] * qv;
                            sp0[k * lanes] = acc0[k];
                            sp1[k * lanes] = acc1[k];
                          }
                          out0 = sycl::reduce_over_group(sg, out0, sycl::plus<float>());
                          out1 = sycl::reduce_over_group(sg, out1, sycl::plus<float>());
                          if (lane == 0) {
                            const float g0 = qkvg[ch + col0], g1 = qkvg[ch + col1];
                            vals[v0] = (out0 * 0.08838834764831845f) * (g0 * dev_sigmoid(g0));
                            vals[v1] = (out1 * 0.08838834764831845f) * (g1 * dev_sigmoid(g1));
                          }
                          sycl::group_barrier(it.get_group());
                          const float v = (lid < kGdpVal) ? vals[lid] : 0.f;
                          const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
                          if (lid < kGdpVal) {
                            const int idx = h * kGdpVal + lid;
                            result_bf16[idx] = bf16(v * sycl::rsqrt(ss / float(kGdpVal) + 1e-5f) * norm[idx]);
                          }
                        });
    });
    return;
  }

  // Multi-row path (prefill / warm): Zero-barrier ESIMD 128-wide sliding-window conv (512B block_load/store,
  // pure register L2-norm with 0 WG barriers & 0 SLM!) + tiny beta/decay kernel + history carry + L2-hot WY XMX.
  constexpr int kConvTile = 16;
  const int r_tiles = (rows + kConvTile - 1) / kConvTile;
  const size_t total_conv = static_cast<size_t>(r_tiles) * nwg;
  constexpr size_t kConvWg = 32;
  const size_t conv_global = ((total_conv + kConvWg - 1) / kConvWg) * kConvWg;
  q.parallel_for(sycl::nd_range<1>(conv_global, kConvWg), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
    const size_t idx = it.get_global_id(0);
    if (idx >= total_conv)
      return;
    const int rt = static_cast<int>(idx / nwg);
    const int g = static_cast<int>(idx % nwg);
    const int i0 = g * kGdpKey;
    const int r0 = rt * kConvTile;
    const int r1 = (rows < r0 + kConvTile) ? rows : (r0 + kConvTile);
    const bool do_norm = (g < (1 + kGdpUpdates) * LH);

    esimd::simd<float, kGdpKey> w0, w1, w2, w3;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      esimd::simd<float, 128> c = esimd::block_load<float, 128>(conv + static_cast<size_t>(i0 + p * 32) * 4);
      w0.template select<32, 1>(p * 32) = c.template select<32, 4>(0);
      w1.template select<32, 1>(p * 32) = c.template select<32, 4>(1);
      w2.template select<32, 1>(p * 32) = c.template select<32, 4>(2);
      w3.template select<32, 1>(p * 32) = c.template select<32, 4>(3);
    }

    esimd::simd<float, kGdpKey> x0 =
        (r0 >= 3) ? esimd::block_load<float, kGdpKey>(qkvg + static_cast<size_t>(r0 - 3) * stride_qkvg + i0)
                  : esimd::block_load<float, kGdpKey>(history + static_cast<size_t>(r0) * ch + i0);
    esimd::simd<float, kGdpKey> x1 =
        (r0 >= 2) ? esimd::block_load<float, kGdpKey>(qkvg + static_cast<size_t>(r0 - 2) * stride_qkvg + i0)
                  : esimd::block_load<float, kGdpKey>(history + static_cast<size_t>(r0 + 1) * ch + i0);
    esimd::simd<float, kGdpKey> x2 =
        (r0 >= 1) ? esimd::block_load<float, kGdpKey>(qkvg + static_cast<size_t>(r0 - 1) * stride_qkvg + i0)
                  : esimd::block_load<float, kGdpKey>(history + static_cast<size_t>(r0 + 2) * ch + i0);

    for (int r = r0; r < r1; ++r) {
      const esimd::simd<float, kGdpKey> x3 =
          esimd::block_load<float, kGdpKey>(qkvg + static_cast<size_t>(r) * stride_qkvg + i0);
      const esimd::simd<float, kGdpKey> z = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
      x0 = x1;
      x1 = x2;
      x2 = x3;
      const esimd::simd<float, kGdpKey> zc = esimd::max(z, esimd::simd<float, kGdpKey>(-80.f));
      esimd::simd<float, kGdpKey> y = z / (esimd::simd<float, kGdpKey>(1.f) + esimd::exp(-zc));
      if (do_norm) {
        const float ss = esimd::reduce<float>(y * y, std::plus<>{});
        const float inv = esimd::rsqrt(esimd::simd<float, 1>(ss + kEps))[0];
        y *= inv;
      }
      esimd::block_store<float, kGdpKey>(cout + static_cast<size_t>(r) * ch + i0, y);
    }
  });

  // Tiny beta/decay activation kernel (rows * LH * 3 elements, < 0.05 ms across 32L!)
  const size_t total_ab = static_cast<size_t>(rows) * LH * kGdpUpdates;
  const size_t ab_global = ((total_ab + 63) / 64) * 64;
  q.parallel_for(sycl::nd_range<1>(ab_global, 64), [=](sycl::nd_item<1> it) {
    const size_t idx = it.get_global_linear_id();
    if (idx >= total_ab)
      return;
    const int r = static_cast<int>(idx / (LH * kGdpUpdates));
    const int i = static_cast<int>(idx % (LH * kGdpUpdates));
    beta[idx] = dev_sigmoid(ab_in[static_cast<size_t>(r) * ab_stride + LH + i]);
    if (i < LH) {
      const float u = ab_in[static_cast<size_t>(r) * ab_stride + i] + dt[i];
      const float sp = sycl::fmax(u, 0.f) + sycl::log1p(sycl::exp(-sycl::fabs(u)));
      decay[static_cast<size_t>(r) * LH + i] = sycl::exp(a[i] * sp);
    }
  });

  // Separate history carry (race-free against tile 0 reading old history when rows < 3 or concurrent r_tiles!)
  q.parallel_for(sycl::range<1>(ch), [=](sycl::id<1> id) {
    const int i = static_cast<int>(id[0]);
    float carried[3];
    for (int j = 0; j < 3; ++j) {
      const int s = rows - 3 + j;
      carried[j] = s >= 0 ? qkvg[size_t(s) * stride_qkvg + i] : history[(rows + j) * ch + i];
    }
    for (int j = 0; j < 3; ++j)
      history[j * ch + i] = carried[j];
  });

  if (rows > 4 && gdp_xmx && gdp_xmx->wk) {
    constexpr int kGdpSub = 512; // Keeps S.gdp_xmx <= 20 MB -> 100% L2-resident between PreK & ScanK!
    for (int r0 = 0; r0 < rows; r0 += kGdpSub) {
      const int sub = std::min(kGdpSub, rows - r0);
      kernels::nemo_gdp::gdp_chunk16_xmx(q, LH, sub, qkvg + size_t(r0) * stride_qkvg, cout + size_t(r0) * ch,
                                         decay + size_t(r0) * LH, beta + size_t(r0) * LH * kGdpUpdates, norm, state,
                                         *gdp_xmx, result_bf16 + size_t(r0) * v_w, result ? (result + size_t(r0) * v_w) : nullptr);
    }
    return;
  }
  if (rows <= 4 || !gram) {
    constexpr int lanes = 16, span = kGdpKey / lanes;
    q.parallel_for(sycl::nd_range<1>(size_t(v_w) * lanes, 128),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(lanes)]] {
                     const auto sg = it.get_sub_group();
                     const int col = static_cast<int>(it.get_group_linear_id()) * (128 / lanes) +
                                     static_cast<int>(sg.get_group_linear_id());
                     const int h = col / kGdpVal;
                     const int lane = static_cast<int>(sg.get_local_linear_id());
                     float *sp = state + size_t(col) * kGdpKey + lane;
                     float acc[span];
#pragma unroll
                     for (int k = 0; k < span; ++k)
                       acc[k] = sp[k * lanes];
                     for (int r = 0; r < rows; ++r) {
                       const float dec = decay[r * LH + h];
#pragma unroll
                       for (int k = 0; k < span; ++k)
                         acc[k] *= dec;
                       const float *row_c = cout + size_t(r) * ch;
                       for (int u = 0; u < kGdpUpdates; ++u) {
                         const float *kp = row_c + q_w + u * q_w + h * kGdpKey + lane;
                         float dot = 0.f;
#pragma unroll
                         for (int k = 0; k < span; ++k)
                           dot += acc[k] * kp[k * lanes];
                         dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                         const float delta = (row_c[v_off + u * v_w + col] - dot) * beta[(r * kGdpUpdates + u) * LH + h];
#pragma unroll
                         for (int k = 0; k < span; ++k)
                           acc[k] += delta * kp[k * lanes];
                       }
                       const float *qp = row_c + h * kGdpKey + lane;
                       float out = 0.f;
#pragma unroll
                       for (int k = 0; k < span; ++k)
                         out += acc[k] * qp[k * lanes];
                       out = sycl::reduce_over_group(sg, out, sycl::plus<float>());
                       if (lane == 0) {
                         const float gv = qkvg[size_t(r) * stride_qkvg + ch + col];
                         result[size_t(r) * v_w + col] = (out * 0.08838834764831845f) * (gv * dev_sigmoid(gv));
                       }
                     }
#pragma unroll
                     for (int k = 0; k < span; ++k)
                       sp[k * lanes] = acc[k];
                   });
  } else {
    constexpr int chunk = 4, steps = chunk * kGdpUpdates, stride = (steps + chunk) * steps, lanes = 16;
    constexpr int span = kGdpKey / lanes;
    const int blocks = (rows + chunk - 1) / chunk;
    q.parallel_for(sycl::nd_range<1>(size_t(blocks) * LH * (steps + chunk) * lanes, 128),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(lanes)]] {
                     const auto sg = it.get_sub_group();
                     const int lane = static_cast<int>(sg.get_local_linear_id());
                     const int index = static_cast<int>(it.get_group_linear_id()) * (128 / lanes) +
                                       static_cast<int>(sg.get_group_linear_id());
                     const int i = index % (steps + chunk);
                     const int bh = index / (steps + chunk);
                     const int h = bh % LH, base = (bh / LH) * chunk;
                     const int n = sycl::min(chunk, rows - base);
                     const int t = i < steps ? i / kGdpUpdates : i - steps;
                     if (t >= n)
                       return;
                     const int ui = i < steps ? (i % kGdpUpdates) : 0;
                     const float *ap = i < steps
                                           ? cout + size_t(base + t) * ch + q_w + ui * q_w + h * kGdpKey
                                           : cout + size_t(base + t) * ch + h * kGdpKey;
                     float av[span];
#pragma unroll
                     for (int k = 0; k < span; ++k)
                       av[k] = ap[lane + k * lanes];
                     const int jmax = i < steps ? i : (t + 1) * kGdpUpdates;
                     float *g = gram + (size_t(base / chunk) * LH + h) * stride + i * steps;
                     for (int j = 0; j < jmax; ++j) {
                       const int tj = j / kGdpUpdates, uj = j % kGdpUpdates;
                       const float *bp = cout + size_t(base + tj) * ch + q_w + uj * q_w + h * kGdpKey;
                       float dot = 0.f;
#pragma unroll
                       for (int k = 0; k < span; ++k)
                         dot += av[k] * bp[lane + k * lanes];
                       dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                       if (lane == 0) {
                         float w = 1.f;
                         for (int r = tj + 1; r <= t; ++r)
                           w *= decay[(base + r) * LH + h];
                         g[j] = dot * w;
                       }
                     }
                   });
    q.parallel_for(sycl::nd_range<1>(size_t(v_w) * lanes, 128),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(lanes)]] {
                     const auto sg = it.get_sub_group();
                     const int col = static_cast<int>(it.get_group_linear_id()) * (128 / lanes) +
                                     static_cast<int>(sg.get_group_linear_id());
                     const int h = col / kGdpVal;
                     const int lane = static_cast<int>(sg.get_local_linear_id());
                     float s[span];
#pragma unroll
                     for (int k = 0; k < span; ++k)
                       s[k] = state[size_t(col) * kGdpKey + k * lanes + lane];
                     for (int base = 0; base < rows; base += chunk) {
                       const int n = sycl::min(chunk, rows - base);
                       const float *g = gram + (size_t(base / chunk) * LH + h) * stride;
                       float p[steps + chunk]{};
#pragma unroll
                       for (int k = 0; k < span; ++k) {
                         const float a0 = s[k];
#pragma unroll
                         for (int t = 0; t < chunk; ++t) {
                           if (t < n) {
                             const float *rc = cout + size_t(base + t) * ch + h * kGdpKey + k * lanes + lane;
                             p[steps + t] += a0 * rc[0];
#pragma unroll
                             for (int u = 0; u < kGdpUpdates; ++u)
                               p[t * kGdpUpdates + u] += a0 * rc[(1 + u) * q_w];
                           }
                         }
                       }
#pragma unroll
                       for (int v = 0; v < steps + chunk; ++v)
                         p[v] = sycl::reduce_over_group(sg, p[v], sycl::plus<float>());
                       float delta[steps]{}, prefix = 1.f;
                       for (int t = 0; t < n; ++t) {
                         prefix *= decay[(base + t) * LH + h];
                         const float *rc = cout + size_t(base + t) * ch;
                         for (int u = 0; u < kGdpUpdates; ++u) {
                           const int ui = t * kGdpUpdates + u;
                           float pred = prefix * p[ui];
                           for (int j = 0; j < ui; ++j)
                             pred += g[ui * steps + j] * delta[j];
                           const float vval = rc[v_off + u * v_w + col];
                           delta[ui] = (vval - pred) * beta[((base + t) * kGdpUpdates + u) * LH + h];
                         }
                         float out = prefix * p[steps + t];
                         for (int j = 0; j < (t + 1) * kGdpUpdates; ++j)
                           out += g[(steps + t) * steps + j] * delta[j];
                         if (lane == 0) {
                           const float gv = qkvg[size_t(base + t) * stride_qkvg + ch + col];
                           result[size_t(base + t) * v_w + col] = (out * 0.08838834764831845f) * (gv * dev_sigmoid(gv));
                         }
                       }
                       float suffix = 1.f;
#pragma unroll
                       for (int k = 0; k < span; ++k)
                         s[k] *= prefix;
                       for (int t = chunk - 1; t >= 0; --t) {
                         if (t < n) {
                           const float *rc = cout + size_t(base + t) * ch + h * kGdpKey + lane;
                           for (int u = 0; u < kGdpUpdates; ++u) {
                             const float w = suffix * delta[t * kGdpUpdates + u];
#pragma unroll
                             for (int k = 0; k < span; ++k)
                               s[k] += w * rc[(1 + u) * q_w + k * lanes];
                           }
                           suffix *= decay[(base + t) * LH + h];
                         }
                       }
                     }
#pragma unroll
                     for (int k = 0; k < span; ++k)
                       state[size_t(col) * kGdpKey + k * lanes + lane] = s[k];
                   });
  }

  // Per-head RMSNorm (eps=1e-5f) -> writes bf16 directly for attn_output!
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * v_w, kGdpVal), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_linear_id();
    const float v = result[i];
    const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
    result_bf16[i] = bf16(v * sycl::rsqrt(ss / float(kGdpVal) + 1e-5f) * norm[i % v_w]);
  });
}


// Batched multi-slot GDP decode (1 token per active slot across smap.count distinct slots)
template <int LH>
void k_gdp_step_multi(sycl::queue &q, const float *qkvg, const float *ab_in, const float *conv_w, const float *a,
                      const float *dt, const float *norm, float *history_base, float *state_base, float *cout,
                      float *decay, float *beta, float *result, bf16 *result_bf16, TpSlotMap smap) {
  constexpr int q_w = LH * kGdpKey;
  constexpr int v_w = LH * kGdpVal;
  constexpr int ch = (1 + kGdpUpdates) * q_w + kGdpUpdates * v_w;
  constexpr int stride_qkvg = ch + v_w;
  constexpr int ab_stride = ((4 * LH + 15) / 16) * 16;
  constexpr int v_off = (1 + kGdpUpdates) * q_w;
  const int rows = smap.count;
  const size_t hist_stride = 3 * size_t(ch);
  const size_t state_stride = size_t(v_w) * kGdpKey;

  q.parallel_for(sycl::range<1>(size_t(rows) * ch), [=](sycl::id<1> id) {
    const int idx = static_cast<int>(id[0]);
    const int r = idx / ch, i = idx % ch;
    float *h = history_base + size_t(smap.slot[r]) * hist_stride;
    const float h0 = h[i], h1 = h[ch + i], h2 = h[2 * ch + i];
    const float cur = qkvg[size_t(r) * stride_qkvg + i];
    const float *cw = conv_w + size_t(i) * 4;
    const float s = h0 * cw[0] + h1 * cw[1] + h2 * cw[2] + cur * cw[3];
    cout[size_t(r) * ch + i] = s * dev_sigmoid(s);
    h[i] = h1;
    h[ch + i] = h2;
    h[2 * ch + i] = cur;
  });

  // L2 norm on Q and K
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * (1 + kGdpUpdates) * LH * kGdpKey, kGdpKey),
                 [=](sycl::nd_item<1> it) {
                   const int g = static_cast<int>(it.get_group_linear_id());
                   const int r = g / ((1 + kGdpUpdates) * LH);
                   const int rem = g % ((1 + kGdpUpdates) * LH);
                   const int seg = rem / LH, hh = rem % LH;
                   const int lane = static_cast<int>(it.get_local_linear_id());
                   float *p = cout + size_t(r) * ch + size_t(seg) * q_w + size_t(hh) * kGdpKey;
                   const float x = p[lane];
                   const float ss = sycl::reduce_over_group(it.get_group(), x * x, sycl::plus<float>());
                   p[lane] = x * sycl::rsqrt(ss + kEps);
                 });

  q.parallel_for(sycl::range<1>(size_t(rows) * LH), [=](sycl::id<1> id) {
    const int idx = static_cast<int>(id[0]);
    const int r = idx / LH, hh = idx % LH;
    const float u = ab_in[size_t(r) * ab_stride + hh] + dt[hh];
    const float sp = sycl::fmax(u, 0.f) + sycl::log1p(sycl::exp(-sycl::fabs(u)));
    decay[size_t(r) * LH + hh] = sycl::exp(a[hh] * sp);
    for (int upd = 0; upd < kGdpUpdates; ++upd)
      beta[(size_t(r) * kGdpUpdates + upd) * LH + hh] = dev_sigmoid(ab_in[size_t(r) * ab_stride + LH + upd * LH + hh]);
  });

  constexpr int lanes = 16, span = kGdpKey / lanes;
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * v_w * lanes, 128),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(lanes)]] {
                   const auto sg = it.get_sub_group();
                   const int flat = static_cast<int>(it.get_group_linear_id()) * (128 / lanes) +
                                    static_cast<int>(sg.get_group_linear_id());
                   const int r = flat / v_w;
                   const int col = flat % v_w;
                   const int h = col / kGdpVal;
                   const int lane = static_cast<int>(sg.get_local_linear_id());
                   float *sp = state_base + size_t(smap.slot[r]) * state_stride + size_t(col) * kGdpKey + lane;
                   float acc[span];
#pragma unroll
                   for (int k = 0; k < span; ++k)
                     acc[k] = sp[k * lanes];
                   const float dec = decay[size_t(r) * LH + h];
#pragma unroll
                   for (int k = 0; k < span; ++k)
                     acc[k] *= dec;
                   const float *row_c = cout + size_t(r) * ch;
                   for (int u = 0; u < kGdpUpdates; ++u) {
                     const float *kp = row_c + q_w + u * q_w + h * kGdpKey + lane;
                     float dot = 0.f;
#pragma unroll
                     for (int k = 0; k < span; ++k)
                       dot += acc[k] * kp[k * lanes];
                     dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                     const float delta = (row_c[v_off + u * v_w + col] - dot) * beta[(size_t(r) * kGdpUpdates + u) * LH + h];
#pragma unroll
                     for (int k = 0; k < span; ++k)
                       acc[k] += delta * kp[k * lanes];
                   }
                   const float *qp = row_c + h * kGdpKey + lane;
                   float out = 0.f;
#pragma unroll
                   for (int k = 0; k < span; ++k)
                     out += acc[k] * qp[k * lanes];
                   out = sycl::reduce_over_group(sg, out, sycl::plus<float>());
                   if (lane == 0) {
                     const float gv = qkvg[size_t(r) * stride_qkvg + ch + col];
                     result[size_t(r) * v_w + col] = (out * 0.08838834764831845f) * (gv * dev_sigmoid(gv));
                   }
#pragma unroll
                   for (int k = 0; k < span; ++k)
                     sp[k * lanes] = acc[k];
                 });

  q.parallel_for(sycl::nd_range<1>(size_t(rows) * v_w, kGdpVal), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_linear_id();
    const float v = result[i];
    const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
    result_bf16[i] = bf16(v * sycl::rsqrt(ss / float(kGdpVal) + 1e-5f) * norm[i % v_w]);
  });
}

// Verify-tape GDP step for rows <= 4: saves post-row-r history & state into (hist_tape, state_tape) so accept(kept) is a 0.04ms D2D copy!
template <int LH>
void k_gdp_verify_tape(sycl::queue &q, const float *qkvg, const float *ab_in, const float *conv_w, const float *a,
                       const float *dt, const float *norm, float *history, float *state, float *hist_tape,
                       float *state_tape, float *cout, float *decay, float *beta, float *result, bf16 *result_bf16,
                       int rows, const int32_t *tree_parent = nullptr) {
  constexpr int q_w = LH * kGdpKey;
  constexpr int v_w = LH * kGdpVal;
  constexpr int ch = (1 + kGdpUpdates) * q_w + kGdpUpdates * v_w;
  constexpr int stride_qkvg = ch + v_w;
  constexpr int ab_stride = ((4 * LH + 15) / 16) * 16;
  constexpr int v_off = (1 + kGdpUpdates) * q_w;
  const size_t hist_sz = 3 * size_t(ch);
  const size_t state_sz = size_t(v_w) * kGdpKey;

  static const bool gdp_v_fuse = []() {
    const char *e = std::getenv("XEN_NEMO_GDP_VERIFY_FUSE");
    return !e || std::atoi(e) != 0;
  }();
  const int gdp_st_mode = nemo_gdp_state_esimd_mode();

  if (gdp_v_fuse) {
    // Fused Kernels 1+2+3 (conv1d+hist_tape + in-register Q/K L2 norm + decay/beta) -> -64 launches/barriers per step!
    static_assert(kGdpKey == 128 && (ch % 128 == 0), "fused GDP verify prep assumes kGdpKey==128 and ch%128==0");
    constexpr int kQkGroups = (1 + kGdpUpdates) * LH;
    constexpr int kChGroups = ch / 128;
    q.parallel_for(sycl::nd_range<1>(size_t(kChGroups + 1) * 128u, 128u), [=](sycl::nd_item<1> it) {
      const int g = static_cast<int>(it.get_group_linear_id());
      const int lane = static_cast<int>(it.get_local_linear_id());
      if (g == kChGroups) {
        const int tot = rows * LH;
        for (int idx = lane; idx < tot; idx += 128) {
          const int r = idx / LH, hh = idx % LH;
          const float u = ab_in[size_t(r) * ab_stride + hh] + dt[hh];
          const float sp = sycl::fmax(u, 0.f) + sycl::log1p(sycl::exp(-sycl::fabs(u)));
          decay[size_t(r) * LH + hh] = sycl::exp(a[hh] * sp);
          for (int upd = 0; upd < kGdpUpdates; ++upd)
            beta[(size_t(r) * kGdpUpdates + upd) * LH + hh] = dev_sigmoid(ab_in[size_t(r) * ab_stride + LH + upd * LH + hh]);
        }
        return;
      }
      const int i = g * 128 + lane;
      float h0 = history[i], h1 = history[ch + i], h2 = history[2 * ch + i];
      const float *cw = conv_w + size_t(i) * 4;
      const auto grp = it.get_group();
      const bool do_l2 = (g < kQkGroups);
      for (int r = 0; r < rows; ++r) {
        if (tree_parent && r > 0) {
          const int pr = tree_parent[r];
          if (pr != r - 1) {
            const float *ph = hist_tape + size_t(pr) * hist_sz;
            h0 = ph[i];
            h1 = ph[ch + i];
            h2 = ph[2 * ch + i];
          }
        }
        const float cur = qkvg[size_t(r) * stride_qkvg + i];
        const float sv = h0 * cw[0] + h1 * cw[1] + h2 * cw[2] + cur * cw[3];
        float out_v = sv * dev_sigmoid(sv);
        if (do_l2) {
          const float ss = sycl::reduce_over_group(grp, out_v * out_v, sycl::plus<float>());
          out_v *= sycl::rsqrt(ss + kEps);
        }
        cout[size_t(r) * ch + i] = out_v;
        h0 = h1;
        h1 = h2;
        h2 = cur;
        if (r + 1 < rows) {
          float *ht = hist_tape + size_t(r) * hist_sz;
          ht[i] = h0;
          ht[ch + i] = h1;
          ht[2 * ch + i] = h2;
        }
      }
      history[i] = h0;
      history[ch + i] = h1;
      history[2 * ch + i] = h2;
    });
  } else {
  // Conv + save each post-row history into hist_tape[r]
  q.parallel_for(sycl::range<1>(ch), [=](sycl::id<1> id) {
    const int i = static_cast<int>(id[0]);
    float h0 = history[i], h1 = history[ch + i], h2 = history[2 * ch + i];
    const float *cw = conv_w + size_t(i) * 4;
    for (int r = 0; r < rows; ++r) {
      if (tree_parent && r > 0) {
        const int pr = tree_parent[r];
        if (pr != r - 1) {
          const float *ph = hist_tape + size_t(pr) * hist_sz;
          h0 = ph[i];
          h1 = ph[ch + i];
          h2 = ph[2 * ch + i];
        }
      }
      const float cur = qkvg[size_t(r) * stride_qkvg + i];
      const float s = h0 * cw[0] + h1 * cw[1] + h2 * cw[2] + cur * cw[3];
      cout[size_t(r) * ch + i] = s * dev_sigmoid(s);
      h0 = h1;
      h1 = h2;
      h2 = cur;
      float *ht = hist_tape + size_t(r) * hist_sz;
      ht[i] = h0;
      ht[ch + i] = h1;
      ht[2 * ch + i] = h2;
    }
    history[i] = h0;
    history[ch + i] = h1;
    history[2 * ch + i] = h2;
  });

  // L2 norm on Q and K
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * (1 + kGdpUpdates) * LH * kGdpKey, kGdpKey),
                 [=](sycl::nd_item<1> it) {
                   const int g = static_cast<int>(it.get_group_linear_id());
                   const int r = g / ((1 + kGdpUpdates) * LH);
                   const int rem = g % ((1 + kGdpUpdates) * LH);
                   const int seg = rem / LH, hh = rem % LH;
                   const int lane = static_cast<int>(it.get_local_linear_id());
                   float *p = cout + size_t(r) * ch + size_t(seg) * q_w + size_t(hh) * kGdpKey;
                   const float x = p[lane];
                   const float ss = sycl::reduce_over_group(it.get_group(), x * x, sycl::plus<float>());
                   p[lane] = x * sycl::rsqrt(ss + kEps);
                 });

  q.parallel_for(sycl::range<1>(size_t(rows) * LH), [=](sycl::id<1> id) {
    const int idx = static_cast<int>(id[0]);
    const int r = idx / LH, hh = idx % LH;
    const float u = ab_in[size_t(r) * ab_stride + hh] + dt[hh];
    const float sp = sycl::fmax(u, 0.f) + sycl::log1p(sycl::exp(-sycl::fabs(u)));
    decay[size_t(r) * LH + hh] = sycl::exp(a[hh] * sp);
    for (int upd = 0; upd < kGdpUpdates; ++upd)
      beta[(size_t(r) * kGdpUpdates + upd) * LH + hh] = dev_sigmoid(ab_in[size_t(r) * ab_stride + LH + upd * LH + hh]);
  });
  }

  if (gdp_st_mode == 1) {
    // Fused 2-col-per-thread ESIMD state recurrence + state_tape + in-SLM per-head RMSNorm -> result_bf16!
    // 1 WG = 1 head (32 ESIMD threads x 2 cols = 64 value cols): halves kp/qp loads & eliminates all 32 Kernel-5 launches!
    static_assert(kGdpVal == 64 && kGdpKey == 128, "fused GDP state+norm assumes kGdpVal==64, kGdpKey==128");
    constexpr int kWg = 32;
    q.parallel_for(sycl::nd_range<1>(size_t(LH) * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<256>();  // 64 floats = 256B for per-head v^2 reduction (double-free: barrier before & after)
      const int h = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      const int col0 = h * kGdpVal + lid * 2;
      const int col1 = col0 + 1;
      float *sp0 = state + size_t(col0) * kGdpKey;
      float *sp1 = state + size_t(col1) * kGdpKey;
      esimd::simd<float, 64> a0_lo = esimd::block_load<float, 64>(sp0);
      esimd::simd<float, 64> a0_hi = esimd::block_load<float, 64>(sp0 + 64);
      esimd::simd<float, 64> a1_lo = esimd::block_load<float, 64>(sp1);
      esimd::simd<float, 64> a1_hi = esimd::block_load<float, 64>(sp1 + 64);
      const float nw0 = norm[col0];
      const float nw1 = norm[col1];
      for (int r = 0; r < rows; ++r) {
        if (tree_parent && r > 0) {
          const int pr = tree_parent[r];
          if (pr != r - 1) {
            const float *ps0 = state_tape + size_t(pr) * state_sz + size_t(col0) * kGdpKey;
            const float *ps1 = state_tape + size_t(pr) * state_sz + size_t(col1) * kGdpKey;
            a0_lo = esimd::block_load<float, 64>(ps0);
            a0_hi = esimd::block_load<float, 64>(ps0 + 64);
            a1_lo = esimd::block_load<float, 64>(ps1);
            a1_hi = esimd::block_load<float, 64>(ps1 + 64);
          }
        }
        const float dec = decay[size_t(r) * LH + h];
        a0_lo *= dec; a0_hi *= dec;
        a1_lo *= dec; a1_hi *= dec;
        const float *row_c = cout + size_t(r) * ch;
#pragma unroll
        for (int u = 0; u < kGdpUpdates; ++u) {
          const float *kp = row_c + q_w + u * q_w + h * kGdpKey;
          const esimd::simd<float, 64> k0 = esimd::block_load<float, 64>(kp);
          const esimd::simd<float, 64> k1 = esimd::block_load<float, 64>(kp + 64);
          const float bu = beta[(size_t(r) * kGdpUpdates + u) * LH + h];
          const float dot0 = esimd::reduce<float>(a0_lo * k0 + a0_hi * k1, std::plus<>{});
          const float dot1 = esimd::reduce<float>(a1_lo * k0 + a1_hi * k1, std::plus<>{});
          const float d0 = (row_c[v_off + u * v_w + col0] - dot0) * bu;
          const float d1 = (row_c[v_off + u * v_w + col1] - dot1) * bu;
          a0_lo += d0 * k0; a0_hi += d0 * k1;
          a1_lo += d1 * k0; a1_hi += d1 * k1;
        }
        const float *qp = row_c + h * kGdpKey;
        const esimd::simd<float, 64> q0 = esimd::block_load<float, 64>(qp);
        const esimd::simd<float, 64> q1 = esimd::block_load<float, 64>(qp + 64);
        const float out0 = esimd::reduce<float>(a0_lo * q0 + a0_hi * q1, std::plus<>{});
        const float out1 = esimd::reduce<float>(a1_lo * q0 + a1_hi * q1, std::plus<>{});
        const float g0 = qkvg[size_t(r) * stride_qkvg + ch + col0];
        const float g1 = qkvg[size_t(r) * stride_qkvg + ch + col1];
        const float s0 = 1.f / (1.f + esimd::exp(esimd::simd<float, 1>(-g0))[0]);
        const float s1 = 1.f / (1.f + esimd::exp(esimd::simd<float, 1>(-g1))[0]);
        const float v0 = (out0 * 0.08838834764831845f) * (g0 * s0);
        const float v1 = (out1 * 0.08838834764831845f) * (g1 * s1);
        esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(lid * 8)), esimd::simd<float, 1>(v0 * v0));
        esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(lid * 8 + 4)), esimd::simd<float, 1>(v1 * v1));
        esimd::barrier();
        const float ss = esimd::reduce<float>(esimd::slm_block_load<float, 64>(0), std::plus<>{});
        const float inv = esimd::rsqrt(esimd::simd<float, 1>(ss / float(kGdpVal) + 1e-5f))[0];
        result_bf16[size_t(r) * v_w + col0] = bf16(v0 * inv * nw0);
        result_bf16[size_t(r) * v_w + col1] = bf16(v1 * inv * nw1);
        if (r + 1 < rows) {
          float *st0 = state_tape + size_t(r) * state_sz + size_t(col0) * kGdpKey;
          float *st1 = state_tape + size_t(r) * state_sz + size_t(col1) * kGdpKey;
          esimd::block_store<float, 64>(st0, a0_lo);
          esimd::block_store<float, 64>(st0 + 64, a0_hi);
          esimd::block_store<float, 64>(st1, a1_lo);
          esimd::block_store<float, 64>(st1 + 64, a1_hi);
          esimd::barrier();
        }
      }
      esimd::block_store<float, 64>(sp0, a0_lo);
      esimd::block_store<float, 64>(sp0 + 64, a0_hi);
      esimd::block_store<float, 64>(sp1, a1_lo);
      esimd::block_store<float, 64>(sp1 + 64, a1_hi);
    });
    return;
  } else if (gdp_st_mode == 2) {
    k_gdp_state_1col_esimd<LH>(q, qkvg, cout, decay, beta, norm, state, state_tape, result, result_bf16, rows, tree_parent);
    return;
  } else {
    // Default (10/10 bit-exact LL10): FUSED 2-row/SG state recurrence + state_tape + gate + per-head RMSNorm -> bf16.
    // Halves kp/qp loads, eliminates intermediate result DRAM traffic & Kernel-5 launches, and skips state_tape[rows-1].
    constexpr int lanes = 16, span = kGdpKey / lanes;
    q.submit([&](sycl::handler &h_cg) {
      sycl::local_accessor<float> vals(kGdpVal, h_cg);
      h_cg.parallel_for(
          sycl::nd_range<1>(size_t(LH) * 512, 512), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(lanes)]] {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int h = static_cast<int>(it.get_group_linear_id());
            const int lid = static_cast<int>(it.get_local_linear_id());
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int v0 = sg_id * 2, v1 = v0 + 1;
            const int col0 = h * kGdpVal + v0, col1 = col0 + 1;
            float *sp0 = state + size_t(col0) * kGdpKey + lane;
            float *sp1 = state + size_t(col1) * kGdpKey + lane;
            float acc0[span], acc1[span];
#pragma unroll
            for (int k = 0; k < span; ++k) {
              acc0[k] = sp0[k * lanes];
              acc1[k] = sp1[k * lanes];
            }
            const float norm_val = (lid < kGdpVal) ? norm[h * kGdpVal + lid] : 0.f;
            for (int r = 0; r < rows; ++r) {
              if (tree_parent && r > 0) {
                const int pr = tree_parent[r];
                if (pr != r - 1) {
                  const float *ps0 = state_tape + size_t(pr) * state_sz + size_t(col0) * kGdpKey + lane;
                  const float *ps1 = state_tape + size_t(pr) * state_sz + size_t(col1) * kGdpKey + lane;
#pragma unroll
                  for (int k = 0; k < span; ++k) {
                    acc0[k] = ps0[k * lanes];
                    acc1[k] = ps1[k * lanes];
                  }
                }
              }
              const float dec = decay[size_t(r) * LH + h];
#pragma unroll
              for (int k = 0; k < span; ++k) {
                acc0[k] *= dec;
                acc1[k] *= dec;
              }
              const float *row_c = cout + size_t(r) * ch;
#pragma unroll
              for (int u = 0; u < kGdpUpdates; ++u) {
                const float *kp = row_c + q_w + u * q_w + h * kGdpKey + lane;
                float kv[span];
                float dot0 = 0.f, dot1 = 0.f;
#pragma unroll
                for (int k = 0; k < span; ++k) {
                  kv[k] = kp[k * lanes];
                  dot0 += acc0[k] * kv[k];
                  dot1 += acc1[k] * kv[k];
                }
                dot0 = sycl::reduce_over_group(sg, dot0, sycl::plus<float>());
                dot1 = sycl::reduce_over_group(sg, dot1, sycl::plus<float>());
                const float bu = beta[(size_t(r) * kGdpUpdates + u) * LH + h];
                const float d0 = (row_c[v_off + u * v_w + col0] - dot0) * bu;
                const float d1 = (row_c[v_off + u * v_w + col1] - dot1) * bu;
#pragma unroll
                for (int k = 0; k < span; ++k) {
                  acc0[k] += d0 * kv[k];
                  acc1[k] += d1 * kv[k];
                }
              }
              const float *qp = row_c + h * kGdpKey + lane;
              float out0 = 0.f, out1 = 0.f;
#pragma unroll
              for (int k = 0; k < span; ++k) {
                const float qv = qp[k * lanes];
                out0 += acc0[k] * qv;
                out1 += acc1[k] * qv;
              }
              out0 = sycl::reduce_over_group(sg, out0, sycl::plus<float>());
              out1 = sycl::reduce_over_group(sg, out1, sycl::plus<float>());
              if (r + 1 < rows) {
                float *st0 = state_tape + size_t(r) * state_sz + size_t(col0) * kGdpKey + lane;
                float *st1 = state_tape + size_t(r) * state_sz + size_t(col1) * kGdpKey + lane;
#pragma unroll
                for (int k = 0; k < span; ++k) {
                  st0[k * lanes] = acc0[k];
                  st1[k * lanes] = acc1[k];
                }
              }
              if (r > 0)
                sycl::group_barrier(grp);
              if (lane == 0) {
                const float g0 = qkvg[size_t(r) * stride_qkvg + ch + col0];
                const float g1 = qkvg[size_t(r) * stride_qkvg + ch + col1];
                vals[v0] = (out0 * 0.08838834764831845f) * (g0 * dev_sigmoid(g0));
                vals[v1] = (out1 * 0.08838834764831845f) * (g1 * dev_sigmoid(g1));
              }
              sycl::group_barrier(grp);
              const float v = (lid < kGdpVal) ? vals[lid] : 0.f;
              const float ss = sycl::reduce_over_group(grp, v * v, sycl::plus<float>());
              if (lid < kGdpVal) {
                result_bf16[size_t(r) * v_w + h * kGdpVal + lid] =
                    bf16(v * sycl::rsqrt(ss / float(kGdpVal) + 1e-5f) * norm_val);
              }
            }
#pragma unroll
            for (int k = 0; k < span; ++k) {
              sp0[k * lanes] = acc0[k];
              sp1[k * lanes] = acc1[k];
            }
          });
    });
    return;
  }

  q.parallel_for(sycl::nd_range<1>(size_t(rows) * v_w, kGdpVal), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_linear_id();
    const float v = result[i];
    const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
    result_bf16[i] = bf16(v * sycl::rsqrt(ss / float(kGdpVal) + 1e-5f) * norm[i % v_w]);
  });
}

// Batched multi-slot GDP verify with per-row device rollback tape (v1.4.3 #72).
// Distinct slots run in parallel across work-groups; each segment steps sequentially across its rows
// [seg_row0[seg], seg_row0[seg] + seg_rows[seg]) and snapshots post-row history/state into tape[r].
template <int LH>
void k_gdp_verify_tape_multi(sycl::queue &q, const float *qkvg, const float *ab_in, const float *conv_w,
                             const float *a, const float *dt, const float *norm, float *history_base,
                             float *state_base, float *hist_tape, float *state_tape, float *cout, float *decay,
                             float *beta, float *result, bf16 *result_bf16, TpSlotMap smap) {
  constexpr int q_w = LH * kGdpKey;
  constexpr int v_w = LH * kGdpVal;
  constexpr int ch = (1 + kGdpUpdates) * q_w + kGdpUpdates * v_w;
  constexpr int stride_qkvg = ch + v_w;
  constexpr int ab_stride = ((4 * LH + 15) / 16) * 16;
  constexpr int v_off = (1 + kGdpUpdates) * q_w;
  const int rows = smap.count;
  const int n_segs = smap.n_segs;
  const size_t hist_sz = 3 * size_t(ch);
  const size_t state_sz = size_t(v_w) * kGdpKey;

  // Conv + save each post-row history into hist_tape[r]
  q.parallel_for(sycl::range<1>(size_t(n_segs) * ch), [=](sycl::id<1> id) {
    const int idx = static_cast<int>(id[0]);
    const int seg = idx / ch, i = idx % ch;
    const int sl = smap.seg_slot[seg];
    const int r0 = smap.seg_row0[seg];
    const int sr = smap.seg_rows[seg];
    if (sr <= 0) return;
    float *h = history_base + size_t(sl) * hist_sz;
    float h0 = h[i], h1 = h[ch + i], h2 = h[2 * ch + i];
    const float *cw = conv_w + size_t(i) * 4;
    for (int j = 0; j < sr; ++j) {
      const int r = r0 + j;
      const float cur = qkvg[size_t(r) * stride_qkvg + i];
      const float s = h0 * cw[0] + h1 * cw[1] + h2 * cw[2] + cur * cw[3];
      cout[size_t(r) * ch + i] = s * dev_sigmoid(s);
      h0 = h1;
      h1 = h2;
      h2 = cur;
      float *ht = hist_tape + size_t(r) * hist_sz;
      ht[i] = h0;
      ht[ch + i] = h1;
      ht[2 * ch + i] = h2;
    }
    h[i] = h0;
    h[ch + i] = h1;
    h[2 * ch + i] = h2;
  });

  // L2 norm on Q and K (row-independent)
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * (1 + kGdpUpdates) * LH * kGdpKey, kGdpKey),
                 [=](sycl::nd_item<1> it) {
                   const int g = static_cast<int>(it.get_group_linear_id());
                   const int r = g / ((1 + kGdpUpdates) * LH);
                   const int rem = g % ((1 + kGdpUpdates) * LH);
                   const int seg = rem / LH, hh = rem % LH;
                   const int lane = static_cast<int>(it.get_local_linear_id());
                   float *p = cout + size_t(r) * ch + size_t(seg) * q_w + size_t(hh) * kGdpKey;
                   const float x = p[lane];
                   const float ss = sycl::reduce_over_group(it.get_group(), x * x, sycl::plus<float>());
                   p[lane] = x * sycl::rsqrt(ss + kEps);
                 });

  // Decay & beta (row-independent)
  q.parallel_for(sycl::range<1>(size_t(rows) * LH), [=](sycl::id<1> id) {
    const int idx = static_cast<int>(id[0]);
    const int r = idx / LH, hh = idx % LH;
    const float u = ab_in[size_t(r) * ab_stride + hh] + dt[hh];
    const float sp = sycl::fmax(u, 0.f) + sycl::log1p(sycl::exp(-sycl::fabs(u)));
    decay[size_t(r) * LH + hh] = sycl::exp(a[hh] * sp);
    for (int upd = 0; upd < kGdpUpdates; ++upd)
      beta[(size_t(r) * kGdpUpdates + upd) * LH + hh] = dev_sigmoid(ab_in[size_t(r) * ab_stride + LH + upd * LH + hh]);
  });

  // Recurrence per distinct slot + per-row state_tape[r] snapshot
  constexpr int lanes = 16, span = kGdpKey / lanes;
  q.parallel_for(sycl::nd_range<1>(size_t(n_segs) * v_w * lanes, 128),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(lanes)]] {
                   const auto sg = it.get_sub_group();
                   const int flat = static_cast<int>(it.get_group_linear_id()) * (128 / lanes) +
                                    static_cast<int>(sg.get_group_linear_id());
                   const int seg = flat / v_w;
                   const int col = flat % v_w;
                   const int h = col / kGdpVal;
                   const int lane = static_cast<int>(sg.get_local_linear_id());
                   const int sl = smap.seg_slot[seg];
                   const int r0 = smap.seg_row0[seg];
                   const int sr = smap.seg_rows[seg];
                   if (sr <= 0) return;
                   float *sp = state_base + size_t(sl) * state_sz + size_t(col) * kGdpKey + lane;
                   float acc[span];
#pragma unroll
                   for (int k = 0; k < span; ++k)
                     acc[k] = sp[k * lanes];
                   for (int j = 0; j < sr; ++j) {
                     const int r = r0 + j;
                     const float dec = decay[size_t(r) * LH + h];
#pragma unroll
                     for (int k = 0; k < span; ++k)
                       acc[k] *= dec;
                     const float *row_c = cout + size_t(r) * ch;
                     for (int u = 0; u < kGdpUpdates; ++u) {
                       const float *kp = row_c + q_w + u * q_w + h * kGdpKey + lane;
                       float dot = 0.f;
#pragma unroll
                       for (int k = 0; k < span; ++k)
                         dot += acc[k] * kp[k * lanes];
                       dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                       const float delta =
                           (row_c[v_off + u * v_w + col] - dot) * beta[(size_t(r) * kGdpUpdates + u) * LH + h];
#pragma unroll
                       for (int k = 0; k < span; ++k)
                         acc[k] += delta * kp[k * lanes];
                     }
                     const float *qp = row_c + h * kGdpKey + lane;
                     float out = 0.f;
#pragma unroll
                     for (int k = 0; k < span; ++k)
                       out += acc[k] * qp[k * lanes];
                     out = sycl::reduce_over_group(sg, out, sycl::plus<float>());
                     if (lane == 0) {
                       const float gv = qkvg[size_t(r) * stride_qkvg + ch + col];
                       result[size_t(r) * v_w + col] = (out * 0.08838834764831845f) * (gv * dev_sigmoid(gv));
                     }
                     float *st = state_tape + size_t(r) * state_sz + size_t(col) * kGdpKey + lane;
#pragma unroll
                     for (int k = 0; k < span; ++k)
                       st[k * lanes] = acc[k];
                   }
#pragma unroll
                   for (int k = 0; k < span; ++k)
                     sp[k * lanes] = acc[k];
                 });

  q.parallel_for(sycl::nd_range<1>(size_t(rows) * v_w, kGdpVal), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_linear_id();
    const float v = result[i];
    const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
    result_bf16[i] = bf16(v * sycl::rsqrt(ss / float(kGdpVal) + 1e-5f) * norm[i % v_w]);
  });
}

struct TpSegPos8 {
  int32_t p[arch::nemochonk::kMaxSlots];
};

// By-value device upload of per-segment starting positions S.pos_d[0..n-1].
// Eliminates async stack-pointer memcpy use-after-return hazards when verify() returns before queue drain.
struct TpTreeMeta16 {
  int32_t parent[kMaxTreeVerifyRows];
  uint32_t mask[kMaxTreeVerifyRows];
};

void k_set_tree_meta(sycl::queue &q, int32_t *parent_d, uint32_t *mask_d, TpTreeMeta16 meta, int rows) {
  q.single_task([=]() {
    for (int r = 0; r < rows; ++r) {
      parent_d[r] = meta.parent[r];
      mask_d[r] = meta.mask[r];
    }
  });
}

inline void k_set_seg_pos(sycl::queue &q, int32_t *pos_d, TpSegPos8 vals, int n) {
  if (n <= 0) return;
  q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> i) {
    pos_d[i[0]] = vals.p[i[0]];
  });
}

struct TpRollbackMap {
  int slot[arch::nemochonk::kMaxSlots];
  int tape_row[arch::nemochonk::kMaxSlots];
  int count;
};

// Fused 1-kernel vectorized rollback across ALL GDP layers and ALL rejecting slots (replaces up to 512 q.memcpy calls).
// Precondition: hsz % 4 == 0, ssz % 4 == 0, all buffers >= 16-byte aligned (allocated with 256/4096B alignment).
inline void k_gdp_rollback_all_layers(sycl::queue &q, float *const *hist_ptrs, float *const *state_ptrs,
                                      float *const *hist_tape_ptrs, float *const *state_tape_ptrs, int n_layers,
                                      size_t hsz, size_t ssz, TpRollbackMap rmap) {
  if (rmap.count <= 0 || n_layers <= 0)
    return;
  ensure((hsz % 4) == 0 && (ssz % 4) == 0, "k_gdp_rollback_all_layers requires float4-aligned strides");
  const size_t h4 = hsz / 4;
  const size_t s4 = ssz / 4;
  const size_t tot4 = h4 + s4;
  ensure(tot4 > 0, "k_gdp_rollback_all_layers requires non-zero stride");
  const size_t per_slot = size_t(n_layers) * tot4;
  const size_t total = size_t(rmap.count) * per_slot;
  constexpr size_t kWg = 256;
  const size_t grid = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for(sycl::nd_range<1>(grid, kWg), [=](sycl::nd_item<1> it) {
    const size_t g = it.get_global_linear_id();
    if (g >= total) return;
    const int k = static_cast<int>(g / per_slot);
    const size_t rem = g % per_slot;
    const int l = static_cast<int>(rem / tot4);
    const size_t off4 = rem % tot4;
    const int sl = rmap.slot[k];
    const int tr = rmap.tape_row[k];
    if (off4 < h4) {
      auto *dst = reinterpret_cast<sycl::float4 *>(hist_ptrs[l] + size_t(sl) * hsz);
      const auto *src = reinterpret_cast<const sycl::float4 *>(hist_tape_ptrs[l] + size_t(tr) * hsz);
      dst[off4] = src[off4];
    } else {
      const size_t so4 = off4 - h4;
      auto *dst = reinterpret_cast<sycl::float4 *>(state_ptrs[l] + size_t(sl) * ssz);
      const auto *src = reinterpret_cast<const sycl::float4 *>(state_tape_ptrs[l] + size_t(tr) * ssz);
      dst[so4] = src[so4];
    }
  });
}

// ---------- Graph-capturable DSA-MQA kernels (outputs bf16 directly!) ----------
struct TpHalfKV {
  sycl::half *keys = nullptr, *values = nullptr;
  size_t base_off = 0;
  TpHalfKV slice(size_t off) const { return {keys, values, off}; }
  float key(int p, int i) const { return float(keys[(base_off + size_t(p)) * kDsaDim + i]); }
  float value(int p, int i) const { return float(values[(base_off + size_t(p)) * kDsaDim + i]); }
};

struct TpPackedKV {
  int8_t *keys = nullptr;
  uint8_t *values = nullptr;
  float *ks = nullptr;
  bf16 *vs = nullptr;
  size_t base_off = 0;
  TpPackedKV slice(size_t off) const { return {keys, values, ks, vs, off}; }
  float key(int p, int i) const { return float(keys[(base_off + size_t(p)) * kDsaDim + i]) * ks[base_off + size_t(p)]; }
  float value(int p, int i) const {
    const size_t tp = base_off + size_t(p);
    const int code = (values[tp * 128 + i / 2] >> (4 * (i & 1))) & 15;
    return float((code ^ 8) - 8) * float(vs[tp * 8 + i / 32]);
  }
};

// Rotated G64 4-bit KV cache (256-dim = 4 groups of 64, WHT-64 applied to K & Q!)
struct TpInt4KV {
  uint8_t *keys = nullptr;   // [slots * ctx * 128]
  uint8_t *values = nullptr; // [slots * ctx * 128]
  bf16 *ks = nullptr;        // [slots * ctx * 4]
  bf16 *vs = nullptr;        // [slots * ctx * 4]
  size_t base_off = 0;
  TpInt4KV slice(size_t off) const { return {keys, values, ks, vs, off}; }
  float key(int p, int i) const {
    const size_t tp = base_off + size_t(p);
    const int code = (keys[tp * 128 + i / 2] >> (4 * (i & 1))) & 15;
    return float((code ^ 8) - 8) * float(ks[tp * 4 + i / 64]);
  }
  float value(int p, int i) const {
    const size_t tp = base_off + size_t(p);
    const int code = (values[tp * 128 + i / 2] >> (4 * (i & 1))) & 15;
    return float((code ^ 8) - 8) * float(vs[tp * 4 + i / 64]);
  }
};

SYCL_ESIMD_FUNCTION inline esimd::simd<float, 64> wht64_esimd(esimd::simd<float, 64> v) {
  {
    const auto a = v.template select<32, 2>(0).read();
    const auto b = v.template select<32, 2>(1).read();
    v.template select<32, 2>(0) = a + b;
    v.template select<32, 2>(1) = a - b;
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const auto a = v.template select<16, 4>(j).read();
    const auto b = v.template select<16, 4>(j + 2).read();
    v.template select<16, 4>(j) = a + b;
    v.template select<16, 4>(j + 2) = a - b;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const auto a = v.template select<8, 8>(j).read();
    const auto b = v.template select<8, 8>(j + 4).read();
    v.template select<8, 8>(j) = a + b;
    v.template select<8, 8>(j + 4) = a - b;
  }
#pragma unroll
  for (int i = 0; i < 64; i += 16) {
    const auto a = v.template select<8, 1>(i).read();
    const auto b = v.template select<8, 1>(i + 8).read();
    v.template select<8, 1>(i) = a + b;
    v.template select<8, 1>(i + 8) = a - b;
  }
#pragma unroll
  for (int i = 0; i < 64; i += 32) {
    const auto a = v.template select<16, 1>(i).read();
    const auto b = v.template select<16, 1>(i + 16).read();
    v.template select<16, 1>(i) = a + b;
    v.template select<16, 1>(i + 16) = a - b;
  }
  {
    const auto a = v.template select<32, 1>(0).read();
    const auto b = v.template select<32, 1>(32).read();
    v.template select<32, 1>(0) = a + b;
    v.template select<32, 1>(32) = a - b;
  }
  return v * 0.125f;
}

class NemoWht64EsimdK;
class NemoInt4KvAppendEsimdK;

// In-place WHT-64 rotation on [n_vecs, 256] float buffer (4 independent 64-dim blocks per vector)
void k_wht64_vecs(sycl::queue &q, float *vecs, int n_vecs) {
  static const bool wht_esimd = []() {
    const char *e = std::getenv("XEN_NEMO_DSA_WHT_ESIMD");
    return !e || std::atoi(e) != 0;
  }();
  if (wht_esimd) {
    q.parallel_for<NemoWht64EsimdK>(sycl::nd_range<1>(size_t(n_vecs) * 4u, 4u),
                                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                                      float *p = vecs + static_cast<size_t>(it.get_global_id(0)) * 64u;
                                      const esimd::simd<float, 64> v = wht64_esimd(esimd::block_load<float, 64>(p));
                                      esimd::block_store<float, 64>(p, v);
                                    });
    return;
  }
  q.parallel_for(sycl::range<1>(size_t(n_vecs) * 4), [=](sycl::id<1> idx) {
    float *p = vecs + idx[0] * 64;
    float tmp[64];
    for (int i = 0; i < 64; ++i) tmp[i] = p[i];
    wht64_inplace_dev(tmp);
    for (int i = 0; i < 64; ++i) p[i] = tmp[i];
  });
}

void k_int4_kv_append_d(sycl::queue &q, TpInt4KV out, const float *key, const float *value, const int32_t *pos_d,
                        int pos_imm, int rows, int kv_stride = kDsaDim) {
  static const bool wht_esimd = []() {
    const char *e = std::getenv("XEN_NEMO_DSA_WHT_ESIMD");
    return !e || std::atoi(e) != 0;
  }();
  if (wht_esimd) {
    q.parallel_for<NemoInt4KvAppendEsimdK>(
        sycl::nd_range<1>(size_t(rows) * 4u, 4u), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int row = static_cast<int>(it.get_group(0));
          const int grp = static_cast<int>(it.get_local_id(0));
          const size_t p = out.base_off + size_t((pos_d ? *pos_d : pos_imm) + row);
          const esimd::simd<float, 64> kv =
              wht64_esimd(esimd::block_load<float, 64>(key + size_t(row) * kv_stride + grp * 64));
          const esimd::simd<float, 64> vp = esimd::block_load<float, 64>(value + size_t(row) * kv_stride + grp * 64);
          const float km = esimd::hmax<float>(esimd::abs(kv));
          const float vm = esimd::hmax<float>(esimd::abs(vp));
          const bf16 ksc(km > 0.f ? esimd::div_ieee(km, 7.f) : 0.f);
          const bf16 vsc(vm > 0.f ? esimd::div_ieee(vm, 7.f) : 0.f);
          out.ks[p * 4 + grp] = ksc;
          out.vs[p * 4 + grp] = vsc;
          const float ki = float(ksc) > 0.f ? esimd::div_ieee(1.f, float(ksc)) : 0.f;
          const float vi = float(vsc) > 0.f ? esimd::div_ieee(1.f, float(vsc)) : 0.f;
          esimd::simd<float, 64> kq = esimd::max(esimd::min(esimd::rnde<float, 64>(kv * ki), 7.f), -7.f);
          esimd::simd<float, 64> vq = esimd::max(esimd::min(esimd::rnde<float, 64>(vp * vi), 7.f), -7.f);
          esimd::simd<int, 64> ki32 = esimd::convert<int>(kq);
          esimd::simd<int, 64> vi32 = esimd::convert<int>(vq);
          const esimd::simd<uint8_t, 32> klo = esimd::convert<uint8_t>(ki32.template select<32, 2>(0).read() & 15);
          const esimd::simd<uint8_t, 32> khi = esimd::convert<uint8_t>(ki32.template select<32, 2>(1).read() & 15);
          const esimd::simd<uint8_t, 32> vlo = esimd::convert<uint8_t>(vi32.template select<32, 2>(0).read() & 15);
          const esimd::simd<uint8_t, 32> vhi = esimd::convert<uint8_t>(vi32.template select<32, 2>(1).read() & 15);
          esimd::block_store<uint8_t, 32>(out.keys + p * 128 + grp * 32, klo | (khi << uint8_t(4)));
          esimd::block_store<uint8_t, 32>(out.values + p * 128 + grp * 32, vlo | (vhi << uint8_t(4)));
        });
    return;
  }
  // 4 work-items per row, each handles one 64-element group (WHT-64 on K + signed 4-bit [-7..7] quant on K & V)
  q.parallel_for(sycl::range<1>(size_t(rows) * 4), [=](sycl::id<1> idx) {
    namespace math = sycl::ext::intel::math;
    const int row = static_cast<int>(idx[0] / 4);
    const int grp = static_cast<int>(idx[0] % 4);
    const size_t p = out.base_off + size_t((pos_d ? *pos_d : pos_imm) + row);
    const float *kp = key + size_t(row) * kv_stride + grp * 64;
    const float *vp = value + size_t(row) * kv_stride + grp * 64;
    float kv[64];
    for (int i = 0; i < 64; ++i) kv[i] = kp[i];
    wht64_inplace_dev(kv);
    float km = 0.f, vm = 0.f;
    for (int i = 0; i < 64; ++i) {
      km = sycl::fmax(km, sycl::fabs(kv[i]));
      vm = sycl::fmax(vm, sycl::fabs(vp[i]));
    }
    const bf16 ksc(km > 0.f ? math::fdiv_rn(km, 7.f) : 0.f);
    const bf16 vsc(vm > 0.f ? math::fdiv_rn(vm, 7.f) : 0.f);
    out.ks[p * 4 + grp] = ksc;
    out.vs[p * 4 + grp] = vsc;
    const float ki = float(ksc) > 0.f ? math::fdiv_rn(1.f, float(ksc)) : 0.f;
    const float vi = float(vsc) > 0.f ? math::fdiv_rn(1.f, float(vsc)) : 0.f;
    uint8_t *kd = out.keys + p * 128 + grp * 32;
    uint8_t *vd = out.values + p * 128 + grp * 32;
    for (int i = 0; i < 32; ++i) {
      const int klo = int(sycl::clamp(sycl::rint(kv[2 * i] * ki), -7.f, 7.f));
      const int khi = int(sycl::clamp(sycl::rint(kv[2 * i + 1] * ki), -7.f, 7.f));
      kd[i] = uint8_t((klo & 15) | ((khi & 15) << 4));
      const int vlo = int(sycl::clamp(sycl::rint(vp[2 * i] * vi), -7.f, 7.f));
      const int vhi = int(sycl::clamp(sycl::rint(vp[2 * i + 1] * vi), -7.f, 7.f));
      vd[i] = uint8_t((vlo & 15) | ((vhi & 15) << 4));
    }
  });
}

void k_layer_norm_fp8_d(sycl::queue &q, const float *x, const float *scale, const float *bias, uint8_t *dst_base,
                        const int32_t *pos_d, size_t base_off, int rows) {
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * kDsaWG, kDsaWG), [=](sycl::nd_item<1> it) {
    const int i = static_cast<int>(it.get_local_linear_id());
    const int r = static_cast<int>(it.get_group_linear_id());
    const size_t src_off = static_cast<size_t>(r) * kIdxDim;
    const size_t dst_off = (base_off + (pos_d ? static_cast<size_t>(*pos_d + r) : static_cast<size_t>(r))) * kIdxDim;
    const auto group = it.get_group();
    float s = 0.f;
    for (int j = i; j < kIdxDim; j += kDsaWG)
      s += x[src_off + j];
    const float mean = sycl::reduce_over_group(group, s, sycl::plus<float>()) / float(kIdxDim);
    float ss = 0.f;
    for (int j = i; j < kIdxDim; j += kDsaWG) {
      const float d = x[src_off + j] - mean;
      ss += d * d;
    }
    const float inv = sycl::rsqrt(sycl::reduce_over_group(group, ss, sycl::plus<float>()) / float(kIdxDim) + kEps);
    for (int j = i; j < kIdxDim; j += kDsaWG)
      dst_base[dst_off + j] = f32_to_fp8_e4m3_dev((x[src_off + j] - mean) * inv * scale[j] + bias[j]);
  });
}

void k_index_scores_fp8_d(sycl::queue &q, const float *query, const uint8_t *keys, const float *weights,
                          uint32_t *ranks, const int32_t *pos_d, int pos_imm, int bucket_max, int rows, int stride,
                          const uint32_t *tree_mask_d = nullptr, int row_off = 0) {
  constexpr int rpg = kDsaWG / kDsaSG;
  const int max_tok = pos_d ? bucket_max : (pos_imm + row_off + rows);
  const size_t groups = static_cast<size_t>((max_tok + rpg - 1) / rpg);
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * groups * kDsaWG, kDsaWG),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kDsaSG)]] {
                   const auto sg = it.get_sub_group();
                   const int r = static_cast<int>(it.get_group_linear_id() / groups);
                   const int tr = r + row_off;
                   const int pos = pos_d ? *pos_d : pos_imm;
                   const int count = pos + tr + 1;
                   const int token = static_cast<int>(it.get_group_linear_id() % groups) * rpg +
                                     static_cast<int>(sg.get_group_linear_id());
                   if (token >= count)
                     return;
                   const int lane = static_cast<int>(sg.get_local_linear_id());
                   if (tree_mask_d && token >= pos && (((tree_mask_d[tr] >> (token - pos)) & 1u) == 0u)) {
                     if (lane == 0)
                       ranks[size_t(r) * stride + token] = 0u;
                     return;
                   }
                   // Each key is decoded once for all heads: the decode costs more than the multiply-adds (PR #83).
                   float dots[kIdxHeads] = {};
                   for (int j = lane; j < kIdxDim; j += kDsaSG) {
                     const float key = fp8_e4m3_to_f32_dev(keys[size_t(token) * kIdxDim + j]);
                     for (int ih = 0; ih < kIdxHeads; ++ih)
                       dots[ih] += query[(r * kIdxHeads + ih) * kIdxDim + j] * key;
                   }
                   float score = 0.f;
                   for (int ih = 0; ih < kIdxHeads; ++ih) {
                     const float sum = sycl::reduce_over_group(sg, dots[ih], sycl::plus<float>());
                     score += sycl::fmax(0.f, sum) * weights[r * kIdxHeads + ih];
                   }
                   if (lane == 0) {
                     const auto bits = score == 0.f ? 0u : sycl::bit_cast<uint32_t>(score);
                     ranks[size_t(r) * stride + token] = (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
                   }
                 });
}

template <int N, class Output>
void k_layer_norm_d(sycl::queue &q, const float *x, const float *scale, const float *bias, Output *dst_base,
                    const int32_t *pos_d, int rows) {
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * kDsaWG, kDsaWG), [=](sycl::nd_item<1> it) {
    const int i = static_cast<int>(it.get_local_linear_id());
    const int r = static_cast<int>(it.get_group_linear_id());
    const size_t src_off = static_cast<size_t>(r) * N;
    const size_t dst_off = (pos_d ? static_cast<size_t>(*pos_d + r) : static_cast<size_t>(r)) * N;
    const auto group = it.get_group();
    float s = 0.f;
    for (int j = i; j < N; j += kDsaWG)
      s += x[src_off + j];
    const float mean = sycl::reduce_over_group(group, s, sycl::plus<float>()) / float(N);
    float ss = 0.f;
    for (int j = i; j < N; j += kDsaWG) {
      const float d = x[src_off + j] - mean;
      ss += d * d;
    }
    const float inv = sycl::rsqrt(sycl::reduce_over_group(group, ss, sycl::plus<float>()) / float(N) + kEps);
    for (int j = i; j < N; j += kDsaWG)
      dst_base[dst_off + j] = Output((x[src_off + j] - mean) * inv * scale[j] + bias[j]);
  });
}

void k_packed_kv_append_d(sycl::queue &q, TpPackedKV out, const float *key, const float *value, const int32_t *pos_d,
                          int pos_imm, int rows, int kv_stride = kDsaDim) {
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> inv(9, h);
    h.parallel_for(sycl::nd_range<1>(size_t(rows) * 128, 128),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                     namespace math = sycl::ext::intel::math;
                     const int row = static_cast<int>(it.get_group_linear_id());
                     const size_t p = out.base_off + size_t((pos_d ? *pos_d : pos_imm) + row);
                     const int i = static_cast<int>(it.get_local_linear_id());
                     const int j = row * kv_stride + 2 * i;
                     const float a = key[j], b = key[j + 1], c = value[j], d = value[j + 1];
                     const float ka = sycl::reduce_over_group(it.get_group(), sycl::fmax(sycl::fabs(a), sycl::fabs(b)),
                                                              sycl::maximum<float>());
                     const float va = sycl::reduce_over_group(
                         it.get_sub_group(), sycl::fmax(sycl::fabs(c), sycl::fabs(d)), sycl::maximum<float>());
                     if (i == 0)
                       inv[8] = ka > 0 ? math::fdiv_rn(127.f, ka) : 0.f;
                     if (i == 64)
                       out.ks[p] = ka > 0 ? math::fdiv_rn(ka, 127.f) : 0.f;
                     if (i % 16 == 0) {
                       const bf16 sc(va > 0 ? math::fdiv_rn(va, 7.f) : 0.f);
                       out.vs[size_t(p) * 8 + i / 16] = sc;
                       inv[i / 16] = float(sc) > 0 ? math::fdiv_rn(1.f, float(sc)) : 0.f;
                     }
                     sycl::group_barrier(it.get_group());
                     const float ki = inv[8], vi = inv[i / 16];
                     out.keys[size_t(p) * kDsaDim + 2 * i] = int8_t(sycl::clamp(sycl::rint(a * ki), -127.f, 127.f));
                     out.keys[size_t(p) * kDsaDim + 2 * i + 1] = int8_t(sycl::clamp(sycl::rint(b * ki), -127.f, 127.f));
                     const int lo = int(sycl::clamp(sycl::rint(c * vi), -7.f, 7.f));
                     const int hi = int(sycl::clamp(sycl::rint(d * vi), -7.f, 7.f));
                     out.values[size_t(p) * 128 + i] = uint8_t((lo & 15) | ((hi & 15) << 4));
                   });
  });
}

void k_half_kv_append_d(sycl::queue &q, TpHalfKV out, const float *key, const float *value, const int32_t *pos_d,
                        int pos_imm, int rows, int kv_stride = kDsaDim) {
  q.parallel_for(sycl::range<1>(size_t(rows) * kDsaDim), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    const size_t r = i / kDsaDim, c = i % kDsaDim;
    const int p0 = pos_d ? *pos_d : pos_imm;
    const size_t dst = (out.base_off + size_t(p0)) * kDsaDim + i;
    const size_t src = r * static_cast<size_t>(kv_stride) + c;
    out.keys[dst] = sycl::half(key[src]);
    out.values[dst] = sycl::half(value[src]);
  });
}

void k_index_scores_d(sycl::queue &q, const float *query, const sycl::half *keys, const float *weights,
                      uint32_t *ranks, const int32_t *pos_d, int pos_imm, int bucket_max, int rows, int stride,
                      const uint32_t *tree_mask_d = nullptr, int row_off = 0) {
  constexpr int rpg = kDsaWG / kDsaSG;
  const int max_tok = pos_d ? bucket_max : (pos_imm + row_off + rows);
  const size_t groups = static_cast<size_t>((max_tok + rpg - 1) / rpg);
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * groups * kDsaWG, kDsaWG),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kDsaSG)]] {
                   const auto sg = it.get_sub_group();
                   const int r = static_cast<int>(it.get_group_linear_id() / groups);
                   const int tr = r + row_off;
                   const int pos = pos_d ? *pos_d : pos_imm;
                   const int count = pos + tr + 1;
                   const int token = static_cast<int>(it.get_group_linear_id() % groups) * rpg +
                                     static_cast<int>(sg.get_group_linear_id());
                   if (token >= count)
                     return;
                   const int lane = static_cast<int>(sg.get_local_linear_id());
                   if (tree_mask_d && token >= pos && (((tree_mask_d[tr] >> (token - pos)) & 1u) == 0u)) {
                     if (lane == 0)
                       ranks[size_t(r) * stride + token] = 0u;
                     return;
                   }
                   float score = 0.f;
                   for (int ih = 0; ih < kIdxHeads; ++ih) {
                     float dot = 0.f;
                     for (int j = lane; j < kIdxDim; j += kDsaSG)
                       dot += query[(r * kIdxHeads + ih) * kIdxDim + j] * float(keys[size_t(token) * kIdxDim + j]);
                     const float sum = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                     score += sycl::fmax(0.f, sum) * weights[r * kIdxHeads + ih];
                   }
                   if (lane == 0) {
                     const auto bits = score == 0.f ? 0u : sycl::bit_cast<uint32_t>(score);
                     ranks[size_t(r) * stride + token] = (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
                   }
                 });
}

void k_select_tokens_d(sycl::queue &q, const uint32_t *ranks, int32_t *selected, const int32_t *pos_d, int pos_imm,
                       int rows, int stride, const uint32_t *tree_mask_d = nullptr, int row_off = 0) {
  namespace tk = xenithium::kernels::topk;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t> hist(512, h);
    sycl::local_accessor<int32_t> scratch(8, h);
    h.parallel_for(sycl::nd_range<1>(size_t(rows) * tk::kSelItems, tk::kSelItems), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group_linear_id());
      const int tr = r + row_off;
      const int pos = pos_d ? *pos_d : pos_imm;
      const int count = pos + tr + 1;
      auto *dst = selected + size_t(r) * (kDsaTop + 1);
      tk::topk_wg<true>(
          it, {&hist[0], &scratch[0]}, count,
          [=](int i) { return !tree_mask_d || i < pos || (((tree_mask_d[tr] >> (i - pos)) & 1u) != 0u); },
          [=](int i) { return ranks[size_t(r) * stride + i]; }, [](int i) { return i; }, kDsaTop, dst, dst + kDsaTop);
    });
  });
}

template <int LH, int Heads, class Cache>
void k_attend_heads_bf16_d(sycl::queue &q, const float *query, Cache cache, const int32_t *selected,
                           const int32_t *pos_d, int pos_imm, int segments, int rows, float *partials, bf16 *result_bf16,
                           const uint32_t *tree_mask_d = nullptr, int row_off = 0) {
  static_assert(LH % Heads == 0);
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> scores(Heads * kDsaSeg, h);
    sycl::local_accessor<int32_t> positions(kDsaSeg, h);
    h.parallel_for(sycl::nd_range<1>(size_t(rows) * (LH / Heads) * segments * kDsaWG, kDsaWG),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kDsaSG)]] {
                     const int g = static_cast<int>(it.get_group_linear_id());
                     const int head = (g / segments) * Heads;
                     const int start = (g % segments) * kDsaSeg;
                     const int row = head / LH;
                     const int tr = row + row_off;
                     const int pos = pos_d ? *pos_d : pos_imm;
                     const int count = selected ? kDsaTop : (pos + tr + 1);
                     const int n = sycl::max(0, sycl::min(count - start, kDsaSeg));
                     const int i = static_cast<int>(it.get_local_linear_id());
                     if (n == 0) {
                       if (segments > 1 && i == 0) {
#pragma unroll
                         for (int hh = 0; hh < Heads; ++hh) {
                           const int slot = (head + hh) * segments + (g % segments);
                           float *partial = partials + size_t(slot) * kDsaPartial;
                           partial[kDsaDim] = -std::numeric_limits<float>::infinity();
                           partial[kDsaDim + 1] = 0.f;
                         }
                       }
                       return;
                     }
                     const auto group = it.get_group();
                     const auto sg = it.get_sub_group();
                     const int lane = static_cast<int>(sg.get_local_linear_id());
                     const uint32_t tmask = (!selected && tree_mask_d) ? tree_mask_d[tr] : 0xffffffffu;
                     for (int r = static_cast<int>(sg.get_group_linear_id()); r < n; r += kDsaWG / kDsaSG) {
                       const int p = selected ? selected[size_t(row) * (kDsaTop + 1) + start + r] : (start + r);
                       if (!selected && tree_mask_d && p >= pos && (((tmask >> (p - pos)) & 1u) == 0u)) {
                         if (lane == 0) {
#pragma unroll
                           for (int hh = 0; hh < Heads; ++hh)
                             scores[hh * kDsaSeg + r] = -std::numeric_limits<float>::infinity();
                           positions[r] = p;
                         }
                         continue;
                       }
                       float dot[Heads]{};
                       for (int j = lane; j < kDsaDim; j += kDsaSG) {
                         const float key = cache.key(p, j);
#pragma unroll
                         for (int hh = 0; hh < Heads; ++hh)
                           dot[hh] += query[size_t(head + hh) * kDsaDim + j] * key;
                       }
#pragma unroll
                       for (int hh = 0; hh < Heads; ++hh) {
                         const float sum = sycl::reduce_over_group(sg, dot[hh], sycl::plus<float>());
                         if (lane == 0)
                           scores[hh * kDsaSeg + r] = sum * (1.f / 16.f);
                       }
                       if (lane == 0)
                         positions[r] = p;
                     }
                     sycl::group_barrier(group);
                     float maximum[Heads], denom[Heads], y[Heads]{};
#pragma unroll
                     for (int hh = 0; hh < Heads; ++hh) {
                       const float s = i < n ? scores[hh * kDsaSeg + i] : -std::numeric_limits<float>::infinity();
                       maximum[hh] = sycl::reduce_over_group(group, s, sycl::maximum<float>());
                       const float a = (i < n && s > -1e30f) ? sycl::exp(s - maximum[hh]) : 0.f;
                       denom[hh] = sycl::reduce_over_group(group, a, sycl::plus<float>());
                       if (i < n)
                         scores[hh * kDsaSeg + i] = a;
                     }
                     sycl::group_barrier(group);
                     for (int r = 0; r < n; ++r) {
                       const float val = cache.value(positions[r], i);
#pragma unroll
                       for (int hh = 0; hh < Heads; ++hh)
                         y[hh] += scores[hh * kDsaSeg + r] * val;
                     }
#pragma unroll
                     for (int hh = 0; hh < Heads; ++hh) {
                       if (segments == 1) {
                         result_bf16[size_t(head + hh) * kDsaDim + i] = bf16(y[hh] / denom[hh]);
                       } else {
                         const int slot = (head + hh) * segments + (g % segments);
                         float *partial = partials + size_t(slot) * kDsaPartial;
                         partial[i] = y[hh];
                         if (i == 0) {
                           partial[kDsaDim] = maximum[hh];
                           partial[kDsaDim + 1] = denom[hh];
                         }
                       }
                     }
                   });
  });
  if (segments == 1)
    return;
  q.parallel_for(sycl::range<1>(size_t(rows) * LH * kDsaDim), [=](sycl::id<1> id) {
    const size_t i = id[0];
    const float *p = partials + (i / kDsaDim) * segments * kDsaPartial;
    float maximum = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < segments; ++s)
      if (p[s * kDsaPartial + kDsaDim + 1] > 0.f)
        maximum = sycl::fmax(maximum, p[s * kDsaPartial + kDsaDim]);
    float sum = 0.f, denom = 0.f;
    for (int s = 0; s < segments; ++s, p += kDsaPartial) {
      if (p[kDsaDim + 1] > 0.f) {
        const float a = sycl::exp(p[kDsaDim] - maximum);
        sum += a * p[i % kDsaDim];
        denom += a * p[kDsaDim + 1];
      }
    }
    result_bf16[i] = bf16(sum / denom);
  });
}

// In-place DSA KV + indexer compaction for accepted tree paths (0 = src[0] < src[1] < ... < src[n-1] < 16).
// Each work-item processes one element across i = 0..n-1 sequentially; since i <= src[i] strictly, in-place copy is race-free.
void k_compact_int4_kv(sycl::queue &q, TpInt4KV kv, uint8_t *idx_fp8, size_t base_off, int p0,
                       const TreeCompactMap &cm) {
  static_assert(kIdxDim == 128, "k_compact_int4_kv assumes kIdxDim == 128");
  q.parallel_for(sycl::range<1>(128), [=](sycl::id<1> id) {
    const int j = static_cast<int>(id[0]);
    for (int i = 0; i < cm.n; ++i) {
      if (cm.src[i] == i) continue;
      const size_t src_p = base_off + static_cast<size_t>(p0 + cm.src[i]);
      const size_t dst_p = base_off + static_cast<size_t>(p0 + i);
      kv.keys[dst_p * 128 + j] = kv.keys[src_p * 128 + j];
      kv.values[dst_p * 128 + j] = kv.values[src_p * 128 + j];
      idx_fp8[dst_p * kIdxDim + j] = idx_fp8[src_p * kIdxDim + j];
      if (j < 4) {
        kv.ks[dst_p * 4 + j] = kv.ks[src_p * 4 + j];
        kv.vs[dst_p * 4 + j] = kv.vs[src_p * 4 + j];
      }
    }
  });
}

void k_compact_packed_kv(sycl::queue &q, TpPackedKV kv, sycl::half *idx_f16, size_t base_off, int p0,
                         const TreeCompactMap &cm) {
  q.parallel_for(sycl::range<1>(kDsaDim), [=](sycl::id<1> id) {
    const int j = static_cast<int>(id[0]);
    for (int i = 0; i < cm.n; ++i) {
      if (cm.src[i] == i) continue;
      const size_t src_p = base_off + static_cast<size_t>(p0 + cm.src[i]);
      const size_t dst_p = base_off + static_cast<size_t>(p0 + i);
      kv.keys[dst_p * kDsaDim + j] = kv.keys[src_p * kDsaDim + j];
      if (j < 128) {
        kv.values[dst_p * 128 + j] = kv.values[src_p * 128 + j];
        idx_f16[dst_p * kIdxDim + j] = idx_f16[src_p * kIdxDim + j];
      }
      if (j < 8)
        kv.vs[dst_p * 8 + j] = kv.vs[src_p * 8 + j];
      if (j == 0)
        kv.ks[dst_p] = kv.ks[src_p];
    }
  });
}

void k_compact_half_kv(sycl::queue &q, TpHalfKV kv, sycl::half *idx_f16, size_t base_off, int p0,
                       const TreeCompactMap &cm) {
  q.parallel_for(sycl::range<1>(kDsaDim), [=](sycl::id<1> id) {
    const int j = static_cast<int>(id[0]);
    for (int i = 0; i < cm.n; ++i) {
      if (cm.src[i] == i) continue;
      const size_t src_p = base_off + static_cast<size_t>(p0 + cm.src[i]);
      const size_t dst_p = base_off + static_cast<size_t>(p0 + i);
      kv.keys[dst_p * kDsaDim + j] = kv.keys[src_p * kDsaDim + j];
      kv.values[dst_p * kDsaDim + j] = kv.values[src_p * kDsaDim + j];
      if (j < kIdxDim)
        idx_f16[dst_p * kIdxDim + j] = idx_f16[src_p * kIdxDim + j];
    }
  });
}

// ---------- EP-sharded Routed Expert kernels (Fused Epilogue + Proven E2M1 + Parallel Binning) ----------
// Proven 128-lane E2M1 -> FP32 -> BF16 widener (exact match to idx_xmx.cpp:36!)
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline esimd::simd<float, 128> e2m1_f32_128(esimd::simd<uint32_t, 128> nib) {
  const esimd::simd<uint32_t, 128> m = nib & 7u;
  esimd::simd<uint32_t, 128> bits = ((esimd::simd<uint32_t, 128>(126u) + (m >> 1)) << 23) | ((m & 1u) << 22);
  bits.merge(esimd::simd<uint32_t, 128>(0u), m == 0u);
  bits.merge(esimd::simd<uint32_t, 128>(0x3f000000u), m == 1u);
  bits |= (nib & 8u) << 28;
  return bits.template bit_cast_view<float>().read();
}

// E2M1 -> bf16 bit pattern built directly in 16-bit lanes (PR #79, exact across all 16 codes):
// |x| = m in 0..7 -> 0x3F00 + (m << 6) for m >= 2, 0 for m == 0, 0.5 (0x3F00) for m == 1.
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 256> widen_e2m1_call(esimd::simd<uint8_t, 128> bytes) {
  esimd::simd<uint16_t, 256> n;
  n.template select<128, 2>(0) = esimd::simd<uint16_t, 128>(bytes & uint8_t(15));
  n.template select<128, 2>(1) = esimd::simd<uint16_t, 128>(bytes >> 4);
  const esimd::simd<uint16_t, 256> m = n & uint16_t(7);
  esimd::simd<uint16_t, 256> bits = (m << 6) + uint16_t(0x3F00);
  bits.merge(esimd::simd<uint16_t, 256>(uint16_t(0)), m == uint16_t(0));
  bits.merge(esimd::simd<uint16_t, 256>(uint16_t(0x3F00)), m == uint16_t(1));
  bits |= (n & uint16_t(8)) << 12;
  return bits.template bit_cast_view<bf16>().read();
}

SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> decode_e8m0_16(esimd::simd<uint8_t, 16> b) {
  esimd::simd<uint32_t, 16> u = esimd::simd<uint32_t, 16>(b) << 23;
  u.merge(esimd::simd<uint32_t, 16>(0x00400000u), b == uint8_t(0));
  u.merge(esimd::simd<uint32_t, 16>(0x7FC00000u), b == uint8_t(255));
  return u.template bit_cast_view<float>().read();
}

// Decode (rows <= 4): EP-sharded INT4-g128 OR MXFP4 with FUSED squared_relu -> bf16 epilogue when Up=true!
// Routed expert weights are read once per step: stream past L2 (L1 streaming + L2 uncached, 64B aligned)
// so 1.2+ GiB/card of MXFP4 experts never evict hot GDP states/activations from B70's L2 cache (matches moe.cpp).
inline esimd::simd<uint8_t, kernels::kW4BlockBytes> wload_block_stream(const uint8_t *p) SYCL_ESIMD_FUNCTION {
  constexpr auto kStream = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                             esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                             esimd::alignment<64>};
  esimd::simd<uint8_t, kernels::kW4BlockBytes> raw;
  raw.template select<512, 1>(0) = esimd::block_load<uint8_t, 512>(p, kStream);
  raw.template select<512, 1>(512) = esimd::block_load<uint8_t, 512>(p + 512, kStream);
  return raw;
}
// Streaming L1 prefetch (past L2) for next 1024-byte MXFP4 weight block (hides DRAM latency behind DPAS).
inline void wprefetch_block_stream(const uint8_t *p) SYCL_ESIMD_FUNCTION {
  constexpr auto kStreamPref = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                                 esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                                 esimd::alignment<64>};
#pragma unroll
  for (int j = 0; j < kernels::kW4BlockBytes / 256; ++j)
    esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(p + j * 256), kStreamPref);
}


template <bool Up, bool Mxfp4>
void k_ep_decode(sycl::queue &q, ExpertW w, const int *ids, const float *latent, const bf16 *hidden_in,
                 bf16 *hidden_out, float *val_out, int rows, int e0, int ne) {
  constexpr int n = Up ? kExpHidden : kLatent;
  constexpr int k = Up ? kLatent : kExpHidden;
  constexpr int tiles = n / kW4Width, groups = k / kW4Group;
  constexpr int split = Up ? 3 : 8; // Exact divisor of groups (6/3=2, 32/8=4) -> zero barrier imbalance!
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * kRoutes * tiles * split, split),
                 [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                   esimd::slm_init<split * kW4Width * sizeof(float)>();
                   const int index = static_cast<int>(it.get_group(0));
                   const int route = index / tiles, tile = index % tiles;
                   const int part = static_cast<int>(it.get_local_id(0));
                   const int expert = ids[route];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   const size_t e = static_cast<size_t>(expert - e0);
                   esimd::simd<float, kW4Width> acc(0.f);
                   const int g0 = part * groups / split, g1 = (part + 1) * groups / split;
                   for (int g = g0; g < g1; ++g) {
                     if (g + 1 < g1)
                       wprefetch_block_stream(w.codes + e * kW4Codes + ((g + 1) * tiles + tile) * kernels::kW4BlockBytes);
                     auto raw_blk =
                         wload_block_stream(w.codes + e * kW4Codes + (g * tiles + tile) * kernels::kW4BlockBytes);
                     esimd::simd<bf16, kW4Group> x;
                     if constexpr (Up)
                       x = esimd::simd<bf16, kW4Group>(
                           esimd::block_load<float, kW4Group>(latent + (route / kRoutes) * k + g * kW4Group));
                     else
                       x = esimd::block_load<bf16, kW4Group>(hidden_in + route * k + g * kW4Group);
                     if constexpr (!Mxfp4) {
                       const esimd::simd<float, kW4Width> sc = esimd::block_load<sycl::half, kW4Width>(
                           w.scales_f16 + e * kW4Scales + g * n + tile * kW4Width);
                       kernels::w4::apply_scale<1>(acc, kernels::w4::group_dot<1>(raw_blk, x), sc);
                     } else {
#pragma unroll
                       for (int sb = 0; sb < 4; ++sb) {
                         esimd::simd<float, kW4Width> sub(0.f);
                         const auto raw0 = raw_blk.template select<128, 1>((sb * 2) * 128).read();
                         const auto raw1 = raw_blk.template select<128, 1>((sb * 2 + 1) * 128).read();
                         sub = esimd::xmx::dpas<8, 1, float, float, bf16, bf16>(
                             sub, widen_e2m1_call(raw0), x.template select<16, 1>(sb * 32).read());
                         sub = esimd::xmx::dpas<8, 1, float, float, bf16, bf16>(
                             sub, widen_e2m1_call(raw1), x.template select<16, 1>(sb * 32 + 16).read());
                         auto s32 = esimd::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t *>(
                             w.scales_u8 + e * kXf4Scales + (g * 4 + sb) * n + tile * kW4Width));
                         const auto s8 = s32.template bit_cast_view<uint8_t>().read();
                         acc += sub * decode_e8m0_16(s8);
                       }
                     }
                   }
                   esimd::slm_block_store<float, kW4Width>(part * kW4Width * sizeof(float), acc);
                   esimd::barrier();
                   if (part == 0) {
                     esimd::simd<float, kW4Width> total(0.f);
#pragma unroll
                     for (int j = 0; j < split; ++j)
                       total += esimd::slm_block_load<float, kW4Width>(j * kW4Width * sizeof(float));
                     if constexpr (Up) {
                       // Fused squared_relu -> bf16 directly into exp_hid!
                       esimd::simd<float, kW4Width> pos =
                           esimd::max<float>(total, esimd::simd<float, kW4Width>(0.f)) * (1.f / 16.f);
                       esimd::simd<float, kW4Width> em2 = esimd::exp(-2.f * pos);
                       esimd::simd<float, kW4Width> u = 16.f * ((1.f - em2) / (1.f + em2));
                       esimd::simd<bf16, kW4Width> ho = u * u;
                       ho.copy_to(hidden_out + size_t(index) * kW4Width);
                     } else {
                       total.copy_to(val_out + size_t(index) * kW4Width);
                     }
                   }
                 });
}

// Parallel 256-thread local expert binning for prefill (50x faster than single-thread scan!)
void k_ep_bin_local(sycl::queue &q, const int *ids, int *bins, int rows, int e0, int ne) {
  ensure(ne >= 1 && ne <= 512, "k_ep_bin_local: ne out of range [1, 512]");
  constexpr int Bin = 16;
  const int routes = rows * kRoutes;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int> counts(512, h);
    sycl::local_accessor<int> base(512, h);
    sycl::local_accessor<int> tot(1, h);
    h.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
      const int lid = static_cast<int>(it.get_local_linear_id());
      const auto grp = it.get_group();
      for (int e = lid; e < ne; e += 256)
        counts[e] = 0;
      sycl::group_barrier(grp);
      for (int r = lid; r < routes; r += 256) {
        const int e = ids[r];
        if (e >= e0 && e < e0 + ne) {
          sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                           sycl::access::address_space::local_space>
              ref(counts[e - e0]);
          ref.fetch_add(1);
        }
      }
      sycl::group_barrier(grp);
      // Strictly monotonic parallel work-group exclusive scan over e = 0..ne-1 (replaces serial lid==0 loop!)
      const int nb0 = (lid < ne) ? ((counts[lid] + Bin - 1) / Bin) : 0;
      const int b0 = sycl::exclusive_scan_over_group(grp, nb0, sycl::plus<int>());
      const int tot0 = sycl::group_broadcast(grp, b0 + nb0, 255);
      if (lid < ne)
        base[lid] = b0;
      int total_bins = tot0;
      if (ne > 256) {
        const int nb1 = (lid + 256 < ne) ? ((counts[lid + 256] + Bin - 1) / Bin) : 0;
        const int b1 = sycl::exclusive_scan_over_group(grp, nb1, sycl::plus<int>());
        if (lid + 256 < ne)
          base[lid + 256] = tot0 + b1;
        total_bins = tot0 + sycl::group_broadcast(grp, b1 + nb1, 255);
      }
      if (lid == 0) {
        tot[0] = total_bins;
        bins[0] = total_bins;
      }
      sycl::group_barrier(grp);
      const int total_slots = tot[0] * Bin;
      for (int i = lid; i < total_slots; i += 256)
        bins[1 + i] = -1;
      for (int e = lid; e < ne; e += 256)
        counts[e] = 0;
      sycl::group_barrier(grp);
      for (int r = lid; r < routes; r += 256) {
        const int e = ids[r];
        if (e >= e0 && e < e0 + ne) {
          const int le = e - e0;
          sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                           sycl::access::address_space::local_space>
              ref(counts[le]);
          const int pos = ref.fetch_add(1);
          bins[1 + (base[le] + pos / Bin) * Bin + (pos % Bin)] = r;
        }
      }
    });
  });
}

// Ultra-fast small-M (rows = 2..8, routes <= 80) local expert binner for speculative verify.
// Each token's top-10 routes are distinct experts -> count[le] <= rows <= 8, so every active local
// expert fits in exactly 1 bin! Layout: bins[0] = total_bins; bin b at bins[1 + b*10]:
// [0]=live, [1]=local_expert, [2..9]=route_indices[0..live-1]. Zero serial loops, zero -1 clears!
constexpr int kSmallBinStride = 10;
// Fused top-10 MoE router + local small-M expert binning in ONE 256-thread WG (rows 1..8, ne <= 512).
// Eliminates 28 k_ep_bin_small launches and 28 r_ids DRAM round-trips per step; bit-exact to k_route_top10 + k_ep_bin_small.
inline void k_route_top10_and_bin_small(sycl::queue &q, const float *all_logits, const float *bias, int *all_ids,
                                        float *all_weights, int *bins, int rows, int e0, int ne) {
  ensure(rows >= 1 && rows <= 8 && ne >= 1 && ne <= 512, "k_route_top10_and_bin_small: rows/ne out of range");
  constexpr int kSg = 16;
  constexpr int kPer = kExperts / kSg; // 32 experts per lane
  static_assert(kExperts == kSg * kPer, "kExperts must be divisible by 16");
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int> counts(512, h);
    sycl::local_accessor<int> base(512, h);
    h.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
      const auto grp = it.get_group();
      const auto sg = it.get_sub_group();
      const int lid = static_cast<int>(it.get_local_linear_id());
      const int row = static_cast<int>(sg.get_group_linear_id());
      const int lane = static_cast<int>(sg.get_local_linear_id());

      if (lid < ne) counts[lid] = 0;
      if (lid + 256 < ne) counts[lid + 256] = 0;
      sycl::group_barrier(grp);

      int my_id = -1;
      if (row < rows) {
        const float *logits = all_logits + static_cast<size_t>(row) * kExperts;
        int *ids = all_ids + static_cast<size_t>(row) * kRoutes;
        float *weights = all_weights + static_cast<size_t>(row) * kRoutes;

        float probs[kPer];
        float sc[kPer];
#pragma unroll
        for (int x = 0; x < kPer; ++x) {
          const int e = x * kSg + lane;
          const float p = 1.f / (1.f + sycl::exp(-logits[e]));
          probs[x] = p;
          sc[x] = p + bias[e];
        }

        float my_w = 0.f;
        float sum = 0.f;
        for (int r = 0; r < kRoutes; ++r) {
          float lm = -std::numeric_limits<float>::infinity();
          int lx = -1;
#pragma unroll
          for (int x = 0; x < kPer; ++x) {
            if (sc[x] > lm) {
              lm = sc[x];
              lx = x;
            }
          }
          const float gmx = sycl::reduce_over_group(sg, lm, sycl::maximum<float>());
          const int cand = (lx >= 0 && lm == gmx) ? (lx * kSg + lane) : kExperts;
          const int best = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
          if (best == kExperts) {
            const float nanv = std::numeric_limits<float>::quiet_NaN();
            if (lane == r) {
              my_id = -1;
              my_w = nanv;
            }
            sum += nanv;
          } else {
            const int owner = best & (kSg - 1);
            const int bx = best >> 4;
            float my_p = 0.f;
            if (lane == owner) {
              my_p = probs[bx];
              sc[bx] = -std::numeric_limits<float>::infinity();
            }
            const float wp = sycl::select_from_group(sg, my_p, static_cast<uint32_t>(owner));
            if (lane == r) {
              my_id = best;
              my_w = wp;
            }
            sum += wp;
          }
        }
        if (lane < kRoutes) {
          const float denom = sycl::fmax(sum, 6.103515625e-5f);
          ids[lane] = my_id;
          weights[lane] = my_w / denom * 3.16f;
          if (my_id >= e0 && my_id < e0 + ne) {
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>
                ref(counts[my_id - e0]);
            ref.fetch_add(1);
          }
        }
      }
      sycl::group_barrier(grp);

      const int c0 = (lid < ne) ? counts[lid] : 0;
      const int h0 = c0 > 0 ? 1 : 0;
      const int b0 = sycl::exclusive_scan_over_group(grp, h0, sycl::plus<int>());
      const int tot0 = sycl::group_broadcast(grp, b0 + h0, 255);
      if (h0) {
        base[lid] = b0;
        bins[1 + b0 * kSmallBinStride + 0] = c0 < 8 ? c0 : 8;
        bins[1 + b0 * kSmallBinStride + 1] = lid;
        counts[lid] = 0;
      }
      int total_bins = tot0;
      if (ne > 256) {
        const int c1 = (lid + 256 < ne) ? counts[lid + 256] : 0;
        const int h1 = c1 > 0 ? 1 : 0;
        const int b1 = sycl::exclusive_scan_over_group(grp, h1, sycl::plus<int>());
        if (h1) {
          const int dst_b = tot0 + b1;
          base[lid + 256] = dst_b;
          bins[1 + dst_b * kSmallBinStride + 0] = c1 < 8 ? c1 : 8;
          bins[1 + dst_b * kSmallBinStride + 1] = lid + 256;
          counts[lid + 256] = 0;
        }
        total_bins = tot0 + sycl::group_broadcast(grp, b1 + h1, 255);
      }
      if (lid == 0)
        bins[0] = total_bins;
      sycl::group_barrier(grp);

      if (row < rows && lane < kRoutes && my_id >= e0 && my_id < e0 + ne) {
        const int le = my_id - e0;
        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                         sycl::access::address_space::local_space>
            ref(counts[le]);
        const int pos = ref.fetch_add(1);
        if (pos < 8)
          bins[1 + base[le] * kSmallBinStride + 2 + pos] = row * kRoutes + lane;
      }
    });
  });
}

// Lean 128-GRF small-M (MaxR = 4 or 8) expert-deduplicated MXFP4 verify kernel.
// Eliminates k_ep_call16's R=10/12/16 256-GRF register spill & 16KB SLM occupancy collapse:
// uses exact split = Up ? 3 : 8 (matching k_ep_decode), preloads route indices once, and uses
// 32-element coalesced sub-block loads (halving activation load instructions).
template <bool Up, int MaxR>
void k_ep_verify_small_mxfp4(sycl::queue &q, ExpertW w, const int *bins, int rows, int ne, const float *latent,
                             const bf16 *hidden_in, bf16 *hidden_out, float *val_out) {
  static_assert(MaxR == 4 || MaxR == 8);
  constexpr int n = Up ? kExpHidden : kLatent;
  constexpr int k = Up ? kLatent : kExpHidden;
  constexpr int tiles = n / kW4Width, groups = k / kW4Group;
  constexpr int split = Up ? 3 : 8;
  const int limit = std::min(rows * kRoutes, ne);
  q.parallel_for(
      sycl::nd_range<1>(size_t(limit) * tiles * split, split),
      [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        esimd::slm_init<split * MaxR * kW4Width * sizeof(float)>();
        const int idx = static_cast<int>(it.get_group(0));
        const int tile = idx % tiles;
        const int bin = idx / tiles;
        if (bin >= bins[0])
          return;
        const int part = static_cast<int>(it.get_local_id(0));
        const int *bptr = bins + 1 + bin * kSmallBinStride;
        const int live = bptr[0];
        if (live <= 0 || live > MaxR)
          return;
        const size_t e = static_cast<size_t>(bptr[1]);
        const int *slots = bptr + 2;

        auto run = [&]<int R>() SYCL_ESIMD_FUNCTION {
          esimd::simd<int, R> act_row;
#pragma unroll
          for (int r = 0; r < R; ++r) {
            const int s_id = (r < live) ? slots[r] : slots[0];
            act_row[r] = Up ? (s_id / kRoutes) : s_id;
          }
          esimd::simd<float, R * kW4Width> acc(0.f);
          const int g0 = part * groups / split, g1 = (part + 1) * groups / split;
          for (int g = g0; g < g1; ++g) {
            auto raw_blk =
                wload_block_stream(w.codes + e * kW4Codes + (g * tiles + tile) * kernels::kW4BlockBytes);
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
              const int kk = g * kW4Group + sb * 32;
              esimd::simd<bf16, R * 16> a0;
              esimd::simd<bf16, R * 16> a1;
#pragma unroll
              for (int r = 0; r < R; ++r) {
                esimd::simd<bf16, 32> x32;
                const int ar = act_row[r];
                if constexpr (Up)
                  x32 = esimd::simd<bf16, 32>(esimd::block_load<float, 32>(latent + size_t(ar) * k + kk));
                else
                  x32 = esimd::block_load<bf16, 32>(hidden_in + size_t(ar) * k + kk);
                a0.template select<16, 1>(r * 16) = x32.template select<16, 1>(0);
                a1.template select<16, 1>(r * 16) = x32.template select<16, 1>(16);
              }
              esimd::simd<float, R * kW4Width> sub(0.f);
              sub = esimd::xmx::dpas<8, R, float, float, bf16, bf16>(
                  sub, widen_e2m1_call(raw_blk.template select<128, 1>((sb * 2) * 128).read()), a0);
              sub = esimd::xmx::dpas<8, R, float, float, bf16, bf16>(
                  sub, widen_e2m1_call(raw_blk.template select<128, 1>((sb * 2 + 1) * 128).read()), a1);
              auto s32 = esimd::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t *>(
                  w.scales_u8 + e * kXf4Scales + (g * 4 + sb) * n + tile * kW4Width));
              const auto sc = decode_e8m0_16(s32.template bit_cast_view<uint8_t>().read());
#pragma unroll
              for (int r = 0; r < R; ++r)
                acc.template select<kW4Width, 1>(r * kW4Width) +=
                    sub.template select<kW4Width, 1>(r * kW4Width) * sc;
            }
          }
#pragma unroll
          for (int r = 0; r < R; ++r)
            esimd::slm_block_store<float, kW4Width>(
                static_cast<uint32_t>((part * R + r) * kW4Width * sizeof(float)),
                acc.template select<kW4Width, 1>(r * kW4Width).read());
          esimd::barrier();
          for (int r = part; r < R; r += split) {
            if (r >= live)
              continue;
            esimd::simd<float, kW4Width> sum(0.f);
#pragma unroll
            for (int p = 0; p < split; ++p)
              sum += esimd::slm_block_load<float, kW4Width>(
                  static_cast<uint32_t>((p * R * kW4Width + r * kW4Width) * sizeof(float)));
            if constexpr (Up) {
              esimd::simd<float, kW4Width> pos =
                  esimd::max<float>(sum, esimd::simd<float, kW4Width>(0.f)) * (1.f / 16.f);
              esimd::simd<float, kW4Width> em2 = esimd::exp(-2.f * pos);
              esimd::simd<float, kW4Width> u = 16.f * ((1.f - em2) / (1.f + em2));
              esimd::simd<bf16, kW4Width> ho = u * u;
              ho.copy_to(hidden_out + size_t(slots[r]) * n + tile * kW4Width);
            } else {
              sum.copy_to(val_out + size_t(slots[r]) * n + tile * kW4Width);
            }
          }
        };

        if constexpr (MaxR == 4) {
          if (live == 1)
            run.template operator()<1>();
          else if (live == 2)
            run.template operator()<2>();
          else
            run.template operator()<4>();
        } else {
          if (live == 1)
            run.template operator()<1>();
          else if (live == 2)
            run.template operator()<2>();
          else if (live <= 4)
            run.template operator()<4>();
          else
            run.template operator()<8>();
        }
      });
}

// Prefill call16 grouped kernel with FUSED squared_relu -> bf16 epilogue when Up=true!
template <bool Up, bool Mxfp4>
void k_ep_call16(sycl::queue &q, ExpertW w, const int *ids, const int *bins, int rows, int e0, int ne,
                 const float *latent, const bf16 *hidden_in, bf16 *hidden_out, float *val_out) {
  constexpr int n = Up ? kExpHidden : kLatent;
  constexpr int k = Up ? kLatent : kExpHidden;
  constexpr int tiles = n / kW4Width, groups = k / kW4Group, Bin = 16;
  constexpr int ks0 = kernels::w4a16_ksplit_for(n, k, kernels::kW4MinWorkItems);
  constexpr int split = (ks0 > 0 && groups % ks0 == 0) ? ks0 : ((ks0 > 1 && groups % (ks0 / 2) == 0) ? ks0 / 2 : 1);
  const int routes = rows * kRoutes;
  const int limit = std::min(routes, routes / Bin + ne);
  q.parallel_for(
      sycl::nd_range<1>(size_t(limit) * tiles * split, split),
      [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        esimd::slm_init<split * Bin * kW4Width * sizeof(float)>();
        const int idx = static_cast<int>(it.get_group(0)), tile = idx % tiles, bin = idx / tiles;
        if (bin >= bins[0])
          return;
        const int part = static_cast<int>(it.get_local_id(0));
        const int *slots = bins + 1 + bin * Bin;
        if (slots[0] < 0)
          return;
        const int expert = ids[slots[0]];
        if (expert < e0 || expert >= e0 + ne)
          return;
        const size_t e = static_cast<size_t>(expert - e0);
        int live = 0;
        while (live < Bin && slots[live] >= 0)
          ++live;
        auto run = [&]<int R>() SYCL_ESIMD_FUNCTION {
          constexpr int R1 = R < 8 ? R : 8;
          constexpr int R2 = R > 8 ? (R - 8) : 0;
          esimd::simd<float, R * kW4Width> acc(0.f);
          for (int g = part * groups / split; g < (part + 1) * groups / split; ++g) {
            if constexpr (!Mxfp4) {
              const auto raw =
                  kernels::w4::load_block(w.codes + e * kW4Codes + (g * tiles + tile) * kernels::kW4BlockBytes);
              const esimd::simd<float, kW4Width> sc =
                  esimd::block_load<sycl::half, kW4Width>(w.scales_f16 + e * kW4Scales + g * n + tile * kW4Width);
              esimd::simd<float, R1 * kW4Width> s0(0.f);
              esimd::simd<float, (R2 > 0 ? R2 : 1) * kW4Width> s1(0.f);
              for (int j = 0; j < kernels::w4::kCalls; ++j) {
                const auto b = kernels::w4::call_codes(raw, j);
                const int kk = g * kW4Group + j * kernels::w4::kKPerCall;
                esimd::simd<bf16, R1 * kernels::w4::kKPerCall> a0;
#pragma unroll
                for (int r = 0; r < R1; ++r) {
                  const int route = slots[r] < 0 ? slots[0] : slots[r];
                  if constexpr (Up)
                    a0.template select<16, 1>(r * 16) =
                        esimd::simd<bf16, 16>(esimd::block_load<float, 16>(latent + (route / kRoutes) * k + kk));
                  else
                    a0.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(hidden_in + route * k + kk);
                }
                s0 = kernels::w4::xmx::dpas<8, R1, float, float, bf16, bf16>(s0, b, a0);
                if constexpr (R2 > 0) {
                  esimd::simd<bf16, R2 * 16> a1;
#pragma unroll
                  for (int r = 0; r < R2; ++r) {
                    const int route = slots[8 + r] < 0 ? slots[0] : slots[8 + r];
                    if constexpr (Up)
                      a1.template select<16, 1>(r * 16) =
                          esimd::simd<bf16, 16>(esimd::block_load<float, 16>(latent + (route / kRoutes) * k + kk));
                    else
                      a1.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(hidden_in + route * k + kk);
                  }
                  s1 = kernels::w4::xmx::dpas<8, R2, float, float, bf16, bf16>(s1, b, a1);
                }
              }
#pragma unroll
              for (int row = 0; row < R1; ++row)
                acc.template select<kW4Width, 1>(row * kW4Width) += s0.template select<kW4Width, 1>(row * kW4Width) * sc;
              if constexpr (R2 > 0) {
#pragma unroll
                for (int row = 0; row < R2; ++row)
                  acc.template select<kW4Width, 1>((8 + row) * kW4Width) +=
                      s1.template select<kW4Width, 1>(row * kW4Width) * sc;
              }
            } else {
              auto raw_blk =
                  kernels::w4::load_block(w.codes + e * kW4Codes + (g * tiles + tile) * kernels::kW4BlockBytes);
#pragma unroll
              for (int sb = 0; sb < 4; ++sb) {
                esimd::simd<float, R1 * kW4Width> s0(0.f);
                esimd::simd<float, (R2 > 0 ? R2 : 1) * kW4Width> s1(0.f);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                  const auto b = widen_e2m1_call(raw_blk.template select<128, 1>((sb * 2 + j) * 128).read());
                  const int kk = g * kW4Group + sb * 32 + j * 16;
                  esimd::simd<bf16, R1 * 16> a0;
#pragma unroll
                  for (int r = 0; r < R1; ++r) {
                    const int route = slots[r] < 0 ? slots[0] : slots[r];
                    if constexpr (Up)
                      a0.template select<16, 1>(r * 16) =
                          esimd::simd<bf16, 16>(esimd::block_load<float, 16>(latent + (route / kRoutes) * k + kk));
                    else
                      a0.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(hidden_in + route * k + kk);
                  }
                  s0 = esimd::xmx::dpas<8, R1, float, float, bf16, bf16>(s0, b, a0);
                  if constexpr (R2 > 0) {
                    esimd::simd<bf16, R2 * 16> a1;
#pragma unroll
                    for (int r = 0; r < R2; ++r) {
                      const int route = slots[8 + r] < 0 ? slots[0] : slots[8 + r];
                      if constexpr (Up)
                        a1.template select<16, 1>(r * 16) =
                            esimd::simd<bf16, 16>(esimd::block_load<float, 16>(latent + (route / kRoutes) * k + kk));
                      else
                        a1.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(hidden_in + route * k + kk);
                    }
                    s1 = esimd::xmx::dpas<8, R2, float, float, bf16, bf16>(s1, b, a1);
                  }
                }
                auto s32 = esimd::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t *>(
                    w.scales_u8 + e * kXf4Scales + (g * 4 + sb) * n + tile * kW4Width));
                const auto sc = decode_e8m0_16(s32.template bit_cast_view<uint8_t>().read());
#pragma unroll
                for (int row = 0; row < R1; ++row)
                  acc.template select<kW4Width, 1>(row * kW4Width) +=
                      s0.template select<kW4Width, 1>(row * kW4Width) * sc;
                if constexpr (R2 > 0) {
#pragma unroll
                  for (int row = 0; row < R2; ++row)
                    acc.template select<kW4Width, 1>((8 + row) * kW4Width) +=
                        s1.template select<kW4Width, 1>(row * kW4Width) * sc;
                }
              }
            }
          }
          auto store_row = [&](int slot, esimd::simd<float, kW4Width> v) SYCL_ESIMD_FUNCTION {
            if constexpr (Up) {
              esimd::simd<float, kW4Width> pos =
                  esimd::max<float>(v, esimd::simd<float, kW4Width>(0.f)) * (1.f / 16.f);
              esimd::simd<float, kW4Width> em2 = esimd::exp(-2.f * pos);
              esimd::simd<float, kW4Width> u = 16.f * ((1.f - em2) / (1.f + em2));
              esimd::simd<bf16, kW4Width> ho = u * u;
              ho.copy_to(hidden_out + size_t(slot) * n + tile * kW4Width);
            } else {
              v.copy_to(val_out + size_t(slot) * n + tile * kW4Width);
            }
          };
          if constexpr (split == 1) {
            for (int row = 0; row < R; ++row) {
              const int slot = slots[row];
              if (slot >= 0)
                store_row(slot, acc.template select<kW4Width, 1>(row * kW4Width).read());
            }
          } else {
            esimd::slm_block_store<float, R * kW4Width>(static_cast<uint32_t>(part * R * kW4Width * sizeof(float)), acc);
            esimd::barrier();
            for (int row = part; row < R; row += split) {
              const int slot = slots[row];
              if (slot < 0)
                continue;
              esimd::simd<float, kW4Width> sum(0.f);
#pragma unroll
              for (int p = 0; p < split; ++p)
                sum += esimd::slm_block_load<float, kW4Width>(
                    static_cast<uint32_t>((p * R * kW4Width + row * kW4Width) * sizeof(float)));
              store_row(slot, sum);
            }
          }
        };
        if (live == 1)
          run.template operator()<1>();
        else if (live == 2)
          run.template operator()<2>();
        else if (live <= 4)
          run.template operator()<4>();
        else if (live <= 8)
          run.template operator()<8>();
        else if (live <= 10)
          run.template operator()<10>();
        else if (live <= 12)
          run.template operator()<12>();
        else
          run.template operator()<16>();
      });
}

// ---------- Lane A (v1.4.3): 128-GRF High-Occupancy Bin=64 N=16 XMX s8 x s8 MXFP4 MoE Prefill ----------
// Exact E2M1 x 2 in int8 ([-12, +12], zero weight rounding error, zero variable shifts).
// Paired with decode_e8m0_16(...) * 0.5f so (2 * E2M1) * (0.5 * E8M0) = E2M1 * E8M0 exactly.
SYCL_ESIMD_FUNCTION inline esimd::simd<int8_t, 512> unpack_mxfp4_sb_vnni(esimd::simd<uint8_t, 256> raw) {
  esimd::simd<uint32_t, 128> packed;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const esimd::simd<uint32_t, 16> lo = raw.template select<16, 1>(i * 32);
    const esimd::simd<uint32_t, 16> hi = raw.template select<16, 1>(i * 32 + 16);
    // One dword holds four successive k values of a column, in DPAS order.
    const auto pair = lo | (hi << 16);
    const auto nib = (pair | (pair << 4)) & 0x0f0f0f0fu;
    const auto m = nib & 0x07070707u;
    // Magnitudes 0..7 map to 0,1,2,3,4,6,8,12 independently in each byte.
    const auto h = (m >> 2) & 0x01010101u;
    const auto mag = m + ((h * 3u) & m) + (((m + 0x01010101u) >> 2) & 0x02020202u);
    const auto sign = (nib >> 3) & 0x01010101u;
    // Flip seven bits before adding the sign, so negative zero cannot carry into the next byte.
    packed.template select<16, 1>(i * 16) = ((mag ^ (sign * 127u)) + sign) ^ (sign << 7);
  }
  return packed.template bit_cast_view<int8_t>().read();
}

// High-occupancy Wg=64 symmetric per-32-group latent quantizer.
void k_quant_latent_g32(sycl::queue &q, const float *latent, int8_t *q8_out, float *sc_out, int rows) {
  ensure(q.is_in_order(), "k_quant_latent_g32 requires an in-order SYCL queue");
  constexpr int nsb = kLatent / 32; // 24
  constexpr int Wg = 64;
  const size_t total = static_cast<size_t>(rows) * nsb;
  const size_t global = ((total + Wg - 1) / Wg) * Wg;
  q.parallel_for(sycl::nd_range<1>(global, Wg), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
    const size_t idx = it.get_global_id(0);
    if (idx >= total)
      return;
    const esimd::simd<float, 32> x = esimd::block_load<float, 32>(latent + idx * 32);
    const float amax = esimd::hmax<float>(esimd::abs(x));
    float sv = 0.f;
    esimd::simd<int8_t, 32> cd(0);
    if (amax > 0.f && amax < 1e30f) {
      const float inv = esimd::div_ieee(127.f, amax);
      sv = amax * (1.f / 127.f);
      esimd::simd<float, 32> t = esimd::rnde<float, 32>(x * inv);
      t = esimd::max(esimd::min(t, 127.f), -127.f);
      cd = t;
    }
    esimd::block_store<int8_t, 32>(q8_out + idx * 32, cd);
    sc_out[idx] = sv;
  });
}

// Fast 256-thread binned CSR sorter (Bin=64):
// bin_meta[0] = total_bins; bin_meta[1] = total_local_routes;
// bin_meta[4 + bin*4 + {0,1,2,3}] = {local_e, p0, live, 0} (16B aligned).
template <int Bin = 64>
void k_ep_bin_a8(sycl::queue &q, const int *ids, int *bin_meta, int *sorted_routes, int rows, int e0, int ne) {
  ensure(q.is_in_order(), "k_ep_bin_a8 requires an in-order SYCL queue");
  ensure(ne >= 1 && ne <= 512, "k_ep_bin_a8: ne out of range [1, 512]");
  const int routes = rows * kRoutes;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int> counts(512, h);
    sycl::local_accessor<int> route_base(512, h);
    sycl::local_accessor<int> bin_base(512, h);
    h.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
      const int lid = static_cast<int>(it.get_local_linear_id());
      const auto grp = it.get_group();
      for (int e = lid; e < ne; e += 256)
        counts[e] = 0;
      sycl::group_barrier(grp);
      for (int r = lid; r < routes; r += 256) {
        const int e = ids[r];
        if (e >= e0 && e < e0 + ne) {
          sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                           sycl::access::address_space::local_space>
              ref(counts[e - e0]);
          ref.fetch_add(1);
        }
      }
      sycl::group_barrier(grp);
      if (lid == 0) {
        int r_acc = 0;
        int b_acc = 0;
        for (int e = 0; e < ne; ++e) {
          const int c = counts[e];
          route_base[e] = r_acc;
          bin_base[e] = b_acc;
          r_acc += c;
          b_acc += (c + Bin - 1) / Bin;
        }
        bin_meta[0] = b_acc;
        bin_meta[1] = r_acc;
      }
      sycl::group_barrier(grp);
      for (int e = lid; e < ne; e += 256) {
        const int c = counts[e];
        const int nb = (c + Bin - 1) / Bin;
        const int rb = route_base[e];
        const int bb = bin_base[e];
        for (int b = 0; b < nb; ++b) {
          const int off = b * Bin;
          const int live = (c - off) < Bin ? (c - off) : Bin;
          const int idx = 4 + (bb + b) * 4;
          bin_meta[idx + 0] = e;
          bin_meta[idx + 1] = rb + off;
          bin_meta[idx + 2] = live;
          bin_meta[idx + 3] = 0;
        }
        counts[e] = 0;
      }
      sycl::group_barrier(grp);
      for (int r = lid; r < routes; r += 256) {
        const int e = ids[r];
        if (e >= e0 && e < e0 + ne) {
          const int le = e - e0;
          sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                           sycl::access::address_space::local_space>
              ref(counts[le]);
          const int pos = ref.fetch_add(1);
          sorted_routes[route_base[le] + pos] = r;
        }
      }
    });
  });
}

// High-occupancy 1-thread-per-route-pos (Wg=64) transposed latent gather:
// Reads 6 x 128B contiguous chunks ONCE per pos -> writes sorted_q8[sba, pos, 32] + sorted_sc[sba, pos].
void k_gather_latent_a8(sycl::queue &q, const int *bin_meta, const int *sorted_routes, const int8_t *lat_q8,
                        const float *lat_sc, int8_t *sorted_q8, float *sorted_sc, int rows) {
  ensure(q.is_in_order(), "k_gather_latent_a8 requires an in-order SYCL queue");
  constexpr int nsb = kLatent / 32; // 24
  constexpr int Wg = 64;
  const int routes_stride = rows * kRoutes;
  const size_t global = (static_cast<size_t>(routes_stride + Wg - 1) / Wg) * Wg;
  q.parallel_for(sycl::nd_range<1>(global, Wg), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
    const int pos = static_cast<int>(it.get_global_id(0));
    if (pos >= bin_meta[1])
      return;
    const int tok = sorted_routes[pos] / kRoutes;
    const int8_t *src_q = lat_q8 + static_cast<size_t>(tok) * kLatent;
    const float *src_s = lat_sc + static_cast<size_t>(tok) * nsb;
    const esimd::simd<float, 16> sc0 = esimd::block_load<float, 16>(src_s);
    const esimd::simd<float, 8> sc1 = esimd::block_load<float, 8>(src_s + 16);
#pragma unroll
    for (int g = 0; g < 6; ++g) {
      esimd::simd<int8_t, 128> blk = esimd::block_load<int8_t, 128>(src_q + g * 128);
#pragma unroll
      for (int sb = 0; sb < 4; ++sb) {
        const int sba = g * 4 + sb;
        const size_t dst_idx = static_cast<size_t>(sba) * routes_stride + static_cast<size_t>(pos);
        esimd::block_store<int8_t, 32>(sorted_q8 + dst_idx * 32, blk.template select<32, 1>(sb * 32).read());
        sorted_sc[dst_idx] = (sba < 16) ? sc0[sba] : sc1[sba - 16];
      }
    }
  });
}

// 128-GRF High-Occupancy Bin=64, N=16 MXFP4 Up (Wg=8 = 4 adjacent tile pairs; 2KB SLM only for epilogue max exchange).
void k_ep_mxfp4_prefill_a8_up(sycl::queue &q, ExpertW w, const int *bin_meta, int rows, int ne,
                              const int8_t *lat_sorted_q8, const float *lat_sorted_sc, int8_t *hid_q8_out,
                              float *hid_sc_out) {
  ensure(q.is_in_order(), "k_ep_mxfp4_prefill_a8_up requires an in-order SYCL queue");
  constexpr int n = kExpHidden;
  constexpr int k = kLatent;
  constexpr int tiles = n / kW4Width;   // 256
  constexpr int groups = k / kW4Group;  // 6
  constexpr int Bin = 64;
  constexpr int Wg = 8;
  const int routes_stride = rows * kRoutes;
  const int limit = std::min(routes_stride, routes_stride / Bin + ne);
  q.parallel_for(
      sycl::nd_range<1>(size_t(limit) * tiles, Wg), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        esimd::slm_init<Wg * Bin * sizeof(float)>();  // 2048 B
        const int gid = static_cast<int>(it.get_group(0));
        const int bin = gid / (tiles / Wg);
        if (bin >= bin_meta[0])
          return;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int tile = (gid % (tiles / Wg)) * Wg + lid;
        const int pair = lid >> 1;
        const int half = lid & 1;
        const int tp = tile >> 1;

        const esimd::simd<int, 4> desc = esimd::block_load<int, 4>(bin_meta + 4 + bin * 4);
        const int e = desc[0];
        const int p0 = desc[1];
        const int live = desc[2];

        const uint8_t *ecodes = w.codes + size_t(e) * kW4Codes;
        const uint8_t *escales = w.scales_u8 + size_t(e) * kXf4Scales;

        esimd::simd<float, 128> acc0(0.f), acc1(0.f), acc2(0.f), acc3(0.f), acc4(0.f), acc5(0.f), acc6(0.f), acc7(0.f);

        if (live == Bin) {
          for (int g = 0; g < groups; ++g) {
            const uint8_t *cbase = ecodes + size_t(g * tiles + tile) * kernels::kW4BlockBytes;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
              const int sba = g * 4 + sb;
              const int8_t *q8_base = lat_sorted_q8 + (size_t(sba) * routes_stride + size_t(p0)) * 32;
              const float *sc_base = lat_sorted_sc + size_t(sba) * routes_stride + size_t(p0);
              const auto raw = esimd::block_load<uint8_t, 256>(cbase + sb * 256);
              auto s32 = esimd::block_load<uint32_t, 4>(
                  reinterpret_cast<const uint32_t *>(escales + size_t(sba) * n + tile * 16));
              const esimd::simd<int8_t, 256> A0 = esimd::block_load<int8_t, 256>(q8_base + 0);
              const esimd::simd<int8_t, 256> A1 = esimd::block_load<int8_t, 256>(q8_base + 256);
              const esimd::simd<float, 32> asc0 = esimd::block_load<float, 32>(sc_base);
              const esimd::simd<float, 32> asc1 = esimd::block_load<float, 32>(sc_base + 32);
              const auto Bb = unpack_mxfp4_sb_vnni(raw);
              const auto wsc = decode_e8m0_16(s32.template bit_cast_view<uint8_t>().read()) * 0.5f;

              esimd::simd<int32_t, 128> c0 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A0);
              esimd::simd<int32_t, 128> c1 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A1);
              const esimd::simd<int8_t, 256> A2 = esimd::block_load<int8_t, 256>(q8_base + 512);
              const esimd::simd<int8_t, 256> A3 = esimd::block_load<int8_t, 256>(q8_base + 768);
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                acc0.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c0.template select<16, 1>(r * 16)) * (wsc * float(asc0[r]));
                acc1.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c1.template select<16, 1>(r * 16)) * (wsc * float(asc0[8 + r]));
              }
              esimd::simd<int32_t, 128> c2 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A2);
              esimd::simd<int32_t, 128> c3 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A3);
              const esimd::simd<int8_t, 256> A4 = esimd::block_load<int8_t, 256>(q8_base + 1024);
              const esimd::simd<int8_t, 256> A5 = esimd::block_load<int8_t, 256>(q8_base + 1280);
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                acc2.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c2.template select<16, 1>(r * 16)) * (wsc * float(asc0[16 + r]));
                acc3.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c3.template select<16, 1>(r * 16)) * (wsc * float(asc0[24 + r]));
              }
              esimd::simd<int32_t, 128> c4 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A4);
              esimd::simd<int32_t, 128> c5 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A5);
              const esimd::simd<int8_t, 256> A6 = esimd::block_load<int8_t, 256>(q8_base + 1536);
              const esimd::simd<int8_t, 256> A7 = esimd::block_load<int8_t, 256>(q8_base + 1792);
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                acc4.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c4.template select<16, 1>(r * 16)) * (wsc * float(asc1[r]));
                acc5.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c5.template select<16, 1>(r * 16)) * (wsc * float(asc1[8 + r]));
              }
              esimd::simd<int32_t, 128> c6 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A6);
              esimd::simd<int32_t, 128> c7 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A7);
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                acc6.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c6.template select<16, 1>(r * 16)) * (wsc * float(asc1[16 + r]));
                acc7.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c7.template select<16, 1>(r * 16)) * (wsc * float(asc1[24 + r]));
              }
            }
          }
        } else {
          for (int g = 0; g < groups; ++g) {
            const uint8_t *cbase = ecodes + size_t(g * tiles + tile) * kernels::kW4BlockBytes;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
              const int sba = g * 4 + sb;
              const auto raw = esimd::block_load<uint8_t, 256>(cbase + sb * 256);
              const auto Bb = unpack_mxfp4_sb_vnni(raw);
              auto s32 = esimd::block_load<uint32_t, 4>(
                  reinterpret_cast<const uint32_t *>(escales + size_t(sba) * n + tile * 16));
              const auto wsc = decode_e8m0_16(s32.template bit_cast_view<uint8_t>().read()) * 0.5f;
              const int8_t *q8_base = lat_sorted_q8 + (size_t(sba) * routes_stride + size_t(p0)) * 32;
              const float *sc_base = lat_sorted_sc + size_t(sba) * routes_stride + size_t(p0);
              auto do_ch = [&]<int BaseR>(esimd::simd<float, 128> &acc) SYCL_ESIMD_FUNCTION {
                // always eight rows: those past live belong to the next bin (or the padding) and are not written out
                const esimd::simd<int8_t, 256> A8 = esimd::block_load<int8_t, 256>(q8_base + size_t(BaseR) * 32);
                const esimd::simd<float, 8> asc = esimd::block_load<float, 8>(sc_base + BaseR);
                esimd::simd<int32_t, 128> c = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A8);
#pragma unroll
                for (int r = 0; r < 8; ++r)
                  acc.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c.template select<16, 1>(r * 16)) * (wsc * float(asc[r]));
              };
              do_ch.template operator()<0>(acc0);
              if (live > 8) do_ch.template operator()<8>(acc1);
              if (live > 16) do_ch.template operator()<16>(acc2);
              if (live > 24) do_ch.template operator()<24>(acc3);
              if (live > 32) do_ch.template operator()<32>(acc4);
              if (live > 40) do_ch.template operator()<40>(acc5);
              if (live > 48) do_ch.template operator()<48>(acc6);
              if (live > 56) do_ch.template operator()<56>(acc7);
            }
          }
        }

        esimd::simd<float, Bin> hmax_v(0.f);
        auto relu2_ch = [&]<int BaseR>(esimd::simd<float, 128> &acc) SYCL_ESIMD_FUNCTION {
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int rr = BaseR + r;
            if (rr < live) {
              const esimd::simd<float, 16> v = acc.template select<16, 1>(r * 16);
              const esimd::simd<float, 16> pos = esimd::max<float>(v, esimd::simd<float, 16>(0.f));
              const esimd::simd<float, 16> em2 = esimd::exp2((-0.125f * 1.4426950408889634f) * pos);
              const esimd::simd<float, 16> u = 16.f * ((1.f - em2) * esimd::inv(1.f + em2));
              const esimd::simd<float, 16> h = u * u;
              acc.template select<16, 1>(r * 16) = h;
              hmax_v[rr] = esimd::hmax<float>(h);
            }
          }
        };
        relu2_ch.template operator()<0>(acc0);
        if (live > 8) relu2_ch.template operator()<8>(acc1);
        if (live > 16) relu2_ch.template operator()<16>(acc2);
        if (live > 24) relu2_ch.template operator()<24>(acc3);
        if (live > 32) relu2_ch.template operator()<32>(acc4);
        if (live > 40) relu2_ch.template operator()<40>(acc5);
        if (live > 48) relu2_ch.template operator()<48>(acc6);
        if (live > 56) relu2_ch.template operator()<56>(acc7);

        esimd::slm_block_store<float, Bin>(uint32_t(lid * Bin * sizeof(float)), hmax_v);
        esimd::barrier();
        const esimd::simd<float, Bin> peer_max =
            esimd::slm_block_load<float, Bin>(uint32_t(((pair * 2 + (half ^ 1)) * Bin) * sizeof(float)));
        const esimd::simd<float, Bin> amax_v = esimd::max<float>(hmax_v, peer_max);

        int8_t *hid_tp_base = hid_q8_out + (size_t(tp) * routes_stride + size_t(p0)) * 32 + half * 16;
        float *sc_tp_base = hid_sc_out + size_t(tp) * routes_stride + size_t(p0);
        auto quant_ch = [&]<int BaseR>(esimd::simd<float, 128> &acc) SYCL_ESIMD_FUNCTION {
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int rr = BaseR + r;
            if (rr < live) {
              const float amax = amax_v[rr];
              float sv = 0.f;
              esimd::simd<int8_t, 16> q8(0);
              if (amax > 0.f && amax < 1e30f) {
                const float inv = esimd::div_ieee(127.f, amax);
                sv = amax * (1.f / 127.f);
                esimd::simd<float, 16> qf = esimd::rnde<float, 16>(acc.template select<16, 1>(r * 16) * inv);
                qf = esimd::max(esimd::min(qf, 127.f), -127.f);
                q8 = qf;
              }
              esimd::block_store<int8_t, 16>(hid_tp_base + size_t(rr) * 32, q8);
              if (half == 0) sc_tp_base[rr] = sv;
            }
          }
        };
        quant_ch.template operator()<0>(acc0);
        if (live > 8) quant_ch.template operator()<8>(acc1);
        if (live > 16) quant_ch.template operator()<16>(acc2);
        if (live > 24) quant_ch.template operator()<24>(acc3);
        if (live > 32) quant_ch.template operator()<32>(acc4);
        if (live > 40) quant_ch.template operator()<40>(acc5);
        if (live > 48) quant_ch.template operator()<48>(acc6);
        if (live > 56) quant_ch.template operator()<56>(acc7);
      });
}

void k_ep_mxfp4_prefill_a8_down(sycl::queue &q, ExpertW w, const int *bin_meta, const int *sorted_routes, int rows,
                                int ne, const int8_t *hid_q8_in, const float *hid_sc_in, float *val_out) {
  ensure(q.is_in_order(), "k_ep_mxfp4_prefill_a8_down requires an in-order SYCL queue");
  constexpr int n = kLatent;
  constexpr int k = kExpHidden;
  constexpr int tiles = n / kW4Width;   // 48
  constexpr int groups = k / kW4Group;  // 32
  constexpr int Bin = 64;
  constexpr int Wg = 8;
  const int routes_stride = rows * kRoutes;
  const int limit = std::min(routes_stride, routes_stride / Bin + ne);
  q.parallel_for(
      sycl::nd_range<1>(size_t(limit) * tiles, Wg), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        const int gid = static_cast<int>(it.get_group(0));
        const int bin = gid / (tiles / Wg);
        if (bin >= bin_meta[0])
          return;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int tile = (gid % (tiles / Wg)) * Wg + lid;

        const esimd::simd<int, 4> desc = esimd::block_load<int, 4>(bin_meta + 4 + bin * 4);
        const int e = desc[0];
        const int p0 = desc[1];
        const int live = desc[2];

        const uint8_t *ecodes = w.codes + size_t(e) * kW4Codes;
        const uint8_t *escales = w.scales_u8 + size_t(e) * kXf4Scales;

        esimd::simd<float, 128> acc0(0.f), acc1(0.f), acc2(0.f), acc3(0.f), acc4(0.f), acc5(0.f), acc6(0.f), acc7(0.f);

        if (live == Bin) {
          for (int g = 0; g < groups; ++g) {
            const uint8_t *cbase = ecodes + size_t(g * tiles + tile) * kernels::kW4BlockBytes;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
              const int sba = g * 4 + sb;
              const int8_t *q8_base = hid_q8_in + (size_t(sba) * routes_stride + size_t(p0)) * 32;
              const float *sc_base = hid_sc_in + size_t(sba) * routes_stride + size_t(p0);
              const auto raw = esimd::block_load<uint8_t, 256>(cbase + sb * 256);
              auto s32 = esimd::block_load<uint32_t, 4>(
                  reinterpret_cast<const uint32_t *>(escales + size_t(sba) * n + tile * 16));
              const esimd::simd<int8_t, 256> A0 = esimd::block_load<int8_t, 256>(q8_base + 0);
              const esimd::simd<int8_t, 256> A1 = esimd::block_load<int8_t, 256>(q8_base + 256);
              const esimd::simd<float, 32> asc0 = esimd::block_load<float, 32>(sc_base);
              const esimd::simd<float, 32> asc1 = esimd::block_load<float, 32>(sc_base + 32);
              const auto Bb = unpack_mxfp4_sb_vnni(raw);
              const auto wsc = decode_e8m0_16(s32.template bit_cast_view<uint8_t>().read()) * 0.5f;

              esimd::simd<int32_t, 128> c0 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A0);
              esimd::simd<int32_t, 128> c1 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A1);
              const esimd::simd<int8_t, 256> A2 = esimd::block_load<int8_t, 256>(q8_base + 512);
              const esimd::simd<int8_t, 256> A3 = esimd::block_load<int8_t, 256>(q8_base + 768);
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                acc0.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c0.template select<16, 1>(r * 16)) * (wsc * float(asc0[r]));
                acc1.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c1.template select<16, 1>(r * 16)) * (wsc * float(asc0[8 + r]));
              }
              esimd::simd<int32_t, 128> c2 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A2);
              esimd::simd<int32_t, 128> c3 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A3);
              const esimd::simd<int8_t, 256> A4 = esimd::block_load<int8_t, 256>(q8_base + 1024);
              const esimd::simd<int8_t, 256> A5 = esimd::block_load<int8_t, 256>(q8_base + 1280);
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                acc2.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c2.template select<16, 1>(r * 16)) * (wsc * float(asc0[16 + r]));
                acc3.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c3.template select<16, 1>(r * 16)) * (wsc * float(asc0[24 + r]));
              }
              esimd::simd<int32_t, 128> c4 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A4);
              esimd::simd<int32_t, 128> c5 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A5);
              const esimd::simd<int8_t, 256> A6 = esimd::block_load<int8_t, 256>(q8_base + 1536);
              const esimd::simd<int8_t, 256> A7 = esimd::block_load<int8_t, 256>(q8_base + 1792);
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                acc4.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c4.template select<16, 1>(r * 16)) * (wsc * float(asc1[r]));
                acc5.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c5.template select<16, 1>(r * 16)) * (wsc * float(asc1[8 + r]));
              }
              esimd::simd<int32_t, 128> c6 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A6);
              esimd::simd<int32_t, 128> c7 = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A7);
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                acc6.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c6.template select<16, 1>(r * 16)) * (wsc * float(asc1[16 + r]));
                acc7.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c7.template select<16, 1>(r * 16)) * (wsc * float(asc1[24 + r]));
              }
            }
          }
        } else {
          for (int g = 0; g < groups; ++g) {
            const uint8_t *cbase = ecodes + size_t(g * tiles + tile) * kernels::kW4BlockBytes;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
              const int sba = g * 4 + sb;
              const auto raw = esimd::block_load<uint8_t, 256>(cbase + sb * 256);
              const auto Bb = unpack_mxfp4_sb_vnni(raw);
              auto s32 = esimd::block_load<uint32_t, 4>(
                  reinterpret_cast<const uint32_t *>(escales + size_t(sba) * n + tile * 16));
              const auto wsc = decode_e8m0_16(s32.template bit_cast_view<uint8_t>().read()) * 0.5f;
              const int8_t *q8_base = hid_q8_in + (size_t(sba) * routes_stride + size_t(p0)) * 32;
              const float *sc_base = hid_sc_in + size_t(sba) * routes_stride + size_t(p0);
              auto do_ch = [&]<int BaseR>(esimd::simd<float, 128> &acc) SYCL_ESIMD_FUNCTION {
                // always eight rows: those past live belong to the next bin (or the padding) and are not written out
                const esimd::simd<int8_t, 256> A8 = esimd::block_load<int8_t, 256>(q8_base + size_t(BaseR) * 32);
                const esimd::simd<float, 8> asc = esimd::block_load<float, 8>(sc_base + BaseR);
                esimd::simd<int32_t, 128> c = esimd::xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(esimd::simd<int32_t, 128>(0), Bb, A8);
#pragma unroll
                for (int r = 0; r < 8; ++r)
                  acc.template select<16, 1>(r * 16) += esimd::simd<float, 16>(c.template select<16, 1>(r * 16)) * (wsc * float(asc[r]));
              };
              do_ch.template operator()<0>(acc0);
              if (live > 8) do_ch.template operator()<8>(acc1);
              if (live > 16) do_ch.template operator()<16>(acc2);
              if (live > 24) do_ch.template operator()<24>(acc3);
              if (live > 32) do_ch.template operator()<32>(acc4);
              if (live > 40) do_ch.template operator()<40>(acc5);
              if (live > 48) do_ch.template operator()<48>(acc6);
              if (live > 56) do_ch.template operator()<56>(acc7);
            }
          }
        }

        auto store_ch = [&]<int BaseR>(esimd::simd<float, 128> &acc) SYCL_ESIMD_FUNCTION {
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int rr = BaseR + r;
            if (rr < live) {
              const int route = sorted_routes[p0 + rr];
              esimd::block_store<float, 16>(val_out + size_t(route) * n + tile * 16,
                                            acc.template select<16, 1>(r * 16).read());
            }
          }
        };
        store_ch.template operator()<0>(acc0);
        if (live > 8) store_ch.template operator()<8>(acc1);
        if (live > 16) store_ch.template operator()<16>(acc2);
        if (live > 24) store_ch.template operator()<24>(acc3);
        if (live > 32) store_ch.template operator()<32>(acc4);
        if (live > 40) store_ch.template operator()<40>(acc5);
        if (live > 48) store_ch.template operator()<48>(acc6);
        if (live > 56) store_ch.template operator()<56>(acc7);
      });
}



// 1 thread owns 2 adjacent N=16 tiles (32 cols!) x 16 rows = 32 GRFs -> halves A8 loads, zero SLM/barriers in Up!


// ---------- GPU IQ2_XXS (Up: 66 B/256) & IQ2_S (Down: 82 B/256) Routed Expert Kernels ----------
// Exact GGML dequant-dot on GPU (16-lane subgroup per (route, output_row), coalesced reads, zero SLM).
void k_ep_decode_iq_up(sycl::queue &q, const uint8_t *iq_blocks, const uint64_t *grid, const uint8_t *ksigns,
                       const int *ids, const float *latent, bf16 *hidden_out, int rows, int e0, int ne) {
  constexpr size_t kRowBytes = (kLatent / 256) * 66; // 3 * 66 = 198 B
  constexpr size_t kExpBytes = size_t(kExpHidden) * kRowBytes;
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * kRoutes * kExpHidden * 16, 256),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const auto sg = it.get_sub_group();
                   const size_t idx = size_t(it.get_group_linear_id()) * 16 + sg.get_group_linear_id();
                   const int route = static_cast<int>(idx / kExpHidden);
                   const int row = static_cast<int>(idx % kExpHidden);
                   const int expert = ids[route];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   const int lane = static_cast<int>(sg.get_local_linear_id());
                   const uint8_t *rptr = iq_blocks + size_t(expert - e0) * kExpBytes + size_t(row) * kRowBytes;
                   const float *xptr = latent + size_t(route / kRoutes) * kLatent;
                   float acc = 0.f;
                   for (int sb = lane; sb < 24; sb += 16) {
                     const int b = sb >> 3, ib = sb & 7;
                     const uint8_t *blk = rptr + size_t(b) * 66;
                     const float d = float(sycl::bit_cast<sycl::half>(read_u16_ua(blk)));
                     const uint32_t a0 = read_u32_ua(blk + 2 + ib * 8);
                     const uint32_t a1 = read_u32_ua(blk + 2 + ib * 8 + 4);
                     const float dl = d * (0.5f + float(a1 >> 28)) * 0.25f;
                     const float *xs = xptr + sb * 32;
                     float sub = 0.f;
#pragma unroll
                     for (int l = 0; l < 4; ++l) {
                       const uint64_t g = grid[(a0 >> (8 * l)) & 0xffu];
                       const uint8_t sg_m = ksigns[(a1 >> (7 * l)) & 127u];
#pragma unroll
                       for (int j = 0; j < 8; ++j) {
                         const float wv = float((g >> (8 * j)) & 0xffu);
                         sub += ((sg_m & (1u << j)) ? -wv : wv) * xs[l * 8 + j];
                       }
                     }
                     acc += dl * sub;
                   }
                   const float total = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                   if (lane == 0) {
                     const float u = 16.f * sycl::tanh(sycl::fmax(0.f, total) * (1.f / 16.f));
                     hidden_out[size_t(route) * kExpHidden + row] = bf16(u * u);
                   }
                 });
}

void k_ep_decode_iq_down(sycl::queue &q, const uint8_t *iq_blocks, const uint64_t *grid, const int *ids,
                         const bf16 *hidden_in, float *val_out, int rows, int e0, int ne) {
  constexpr size_t kRowBytes = (kExpHidden / 256) * 82; // 16 * 82 = 1312 B
  constexpr size_t kExpBytes = size_t(kLatent) * kRowBytes;
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * kRoutes * kLatent * 16, 256),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const auto sg = it.get_sub_group();
                   const size_t idx = size_t(it.get_group_linear_id()) * 16 + sg.get_group_linear_id();
                   const int route = static_cast<int>(idx / kLatent);
                   const int row = static_cast<int>(idx % kLatent);
                   const int expert = ids[route];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   const int b = static_cast<int>(sg.get_local_linear_id()); // 16 lanes = 16 super-blocks!
                   const uint8_t *blk = iq_blocks + size_t(expert - e0) * kExpBytes + size_t(row) * kRowBytes + size_t(b) * 82;
                   const bf16 *xb = hidden_in + size_t(route) * kExpHidden + size_t(b) * 256;
                   const float d = float(sycl::bit_cast<sycl::half>(read_u16_ua(blk)));
                   const uint8_t *qs = blk + 2;
                   const uint8_t *signs = blk + 34;
                   const uint8_t *qh = blk + 66;
                   const uint8_t *scales = blk + 74;
                   float acc = 0.f;
                   for (int ib = 0; ib < 8; ++ib) {
                     const float db0 = d * (0.5f + float(scales[ib] & 0xfu)) * 0.25f;
                     const float db1 = d * (0.5f + float(scales[ib] >> 4)) * 0.25f;
                     const uint8_t qhb = qh[ib];
                     const bf16 *xs = xb + ib * 32;
#pragma unroll
                     for (int l = 0; l < 4; ++l) {
                       const float dl = (l < 2) ? db0 : db1;
                       const int gidx = static_cast<int>(qs[ib * 4 + l]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 0x300);
                       const uint64_t g = grid[gidx];
                       const uint8_t sg_m = signs[ib * 4 + l];
                       float sub = 0.f;
#pragma unroll
                       for (int j = 0; j < 8; ++j) {
                         const float wv = float((g >> (8 * j)) & 0xffu);
                         sub += ((sg_m & (1u << j)) ? -wv : wv) * float(xs[l * 8 + j]);
                       }
                       acc += dl * sub;
                     }
                   }
                   const float total = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                   if (b == 0)
                     val_out[size_t(route) * kLatent + row] = total;
                 });
}

// Grouped prefill IQ2_XXS (Up) & IQ2_S (Down): dequantize each 8-weight group ONCE across up to 16 routes in a bin!
void k_ep_call16_iq_up(sycl::queue &q, const uint8_t *iq_blocks, const uint64_t *grid, const uint8_t *ksigns,
                       const int *ids, const int *bins, int rows, int e0, int ne, const float *latent, bf16 *hidden_out) {
  constexpr int Bin = 16;
  constexpr size_t kRowBytes = (kLatent / 256) * 66;
  constexpr size_t kExpBytes = size_t(kExpHidden) * kRowBytes;
  const int routes = rows * kRoutes;
  const int limit = std::min(routes, routes / Bin + ne);
  q.parallel_for(sycl::nd_range<1>(size_t(limit) * kExpHidden * 16, 256),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const auto sg = it.get_sub_group();
                   const size_t idx = size_t(it.get_group_linear_id()) * 16 + sg.get_group_linear_id();
                   const int bin = static_cast<int>(idx / kExpHidden);
                   const int row = static_cast<int>(idx % kExpHidden);
                   if (bin >= bins[0])
                     return;
                   const int *slots = bins + 1 + bin * Bin;
                   if (slots[0] < 0)
                     return;
                   const int expert = ids[slots[0]];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   int live = 0;
                   int r_tok[Bin];
                   while (live < Bin && slots[live] >= 0) {
                     r_tok[live] = slots[live] / kRoutes;
                     ++live;
                   }
                   const int lane = static_cast<int>(sg.get_local_linear_id());
                   const uint8_t *rptr = iq_blocks + size_t(expert - e0) * kExpBytes + size_t(row) * kRowBytes;
                   float acc[Bin]{};
                   for (int sb = lane; sb < 24; sb += 16) {
                     const int b = sb >> 3, ib = sb & 7;
                     const uint8_t *blk = rptr + size_t(b) * 66;
                     const float d = float(sycl::bit_cast<sycl::half>(read_u16_ua(blk)));
                     const uint32_t a0 = read_u32_ua(blk + 2 + ib * 8);
                     const uint32_t a1 = read_u32_ua(blk + 2 + ib * 8 + 4);
                     const float dl = d * (0.5f + float(a1 >> 28)) * 0.25f;
#pragma unroll
                     for (int l = 0; l < 4; ++l) {
                       const uint64_t g = grid[(a0 >> (8 * l)) & 0xffu];
                       const uint8_t sg_m = ksigns[(a1 >> (7 * l)) & 127u];
                       float wv[8];
#pragma unroll
                       for (int j = 0; j < 8; ++j) {
                         const float v = dl * float((g >> (8 * j)) & 0xffu);
                         wv[j] = (sg_m & (1u << j)) ? -v : v;
                       }
                       const int k_off = sb * 32 + l * 8;
                       for (int m = 0; m < live; ++m) {
                         const float *xs = latent + size_t(r_tok[m]) * kLatent + k_off;
                         float s = 0.f;
#pragma unroll
                         for (int j = 0; j < 8; ++j)
                           s += wv[j] * xs[j];
                         acc[m] += s;
                       }
                     }
                   }
                   for (int m = 0; m < live; ++m) {
                     const float total = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                     if (lane == 0) {
                       const float u = 16.f * sycl::tanh(sycl::fmax(0.f, total) * (1.f / 16.f));
                       hidden_out[size_t(slots[m]) * kExpHidden + row] = bf16(u * u);
                     }
                   }
                 });
}

void k_ep_call16_iq_down(sycl::queue &q, const uint8_t *iq_blocks, const uint64_t *grid, const int *ids,
                         const int *bins, int rows, int e0, int ne, const bf16 *hidden_in, float *val_out) {
  constexpr int Bin = 16;
  constexpr size_t kRowBytes = (kExpHidden / 256) * 82;
  constexpr size_t kExpBytes = size_t(kLatent) * kRowBytes;
  const int routes = rows * kRoutes;
  const int limit = std::min(routes, routes / Bin + ne);
  q.parallel_for(sycl::nd_range<1>(size_t(limit) * kLatent * 16, 256),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const auto sg = it.get_sub_group();
                   const size_t idx = size_t(it.get_group_linear_id()) * 16 + sg.get_group_linear_id();
                   const int bin = static_cast<int>(idx / kLatent);
                   const int row = static_cast<int>(idx % kLatent);
                   if (bin >= bins[0])
                     return;
                   const int *slots = bins + 1 + bin * Bin;
                   if (slots[0] < 0)
                     return;
                   const int expert = ids[slots[0]];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   int live = 0;
                   while (live < Bin && slots[live] >= 0)
                     ++live;
                   const int b = static_cast<int>(sg.get_local_linear_id());
                   const uint8_t *blk =
                       iq_blocks + size_t(expert - e0) * kExpBytes + size_t(row) * kRowBytes + size_t(b) * 82;
                   const float d = float(sycl::bit_cast<sycl::half>(read_u16_ua(blk)));
                   const uint8_t *qs = blk + 2;
                   const uint8_t *signs = blk + 34;
                   const uint8_t *qh = blk + 66;
                   const uint8_t *scales = blk + 74;
                   float acc[Bin]{};
                   for (int ib = 0; ib < 8; ++ib) {
                     const float db0 = d * (0.5f + float(scales[ib] & 0xfu)) * 0.25f;
                     const float db1 = d * (0.5f + float(scales[ib] >> 4)) * 0.25f;
                     const uint8_t qhb = qh[ib];
#pragma unroll
                     for (int l = 0; l < 4; ++l) {
                       const float dl = (l < 2) ? db0 : db1;
                       const int gidx = static_cast<int>(qs[ib * 4 + l]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 0x300);
                       const uint64_t g = grid[gidx];
                       const uint8_t sg_m = signs[ib * 4 + l];
                       float wv[8];
#pragma unroll
                       for (int j = 0; j < 8; ++j) {
                         const float v = dl * float((g >> (8 * j)) & 0xffu);
                         wv[j] = (sg_m & (1u << j)) ? -v : v;
                       }
                       const int k_off = b * 256 + ib * 32 + l * 8;
                       for (int m = 0; m < live; ++m) {
                         const bf16 *xs = hidden_in + size_t(slots[m]) * kExpHidden + k_off;
                         float s = 0.f;
#pragma unroll
                         for (int j = 0; j < 8; ++j)
                           s += wv[j] * float(xs[j]);
                         acc[m] += s;
                       }
                     }
                   }
                   for (int m = 0; m < live; ++m) {
                     const float total = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                     if (b == 0)
                       val_out[size_t(slots[m]) * kLatent + row] = total;
                   }
                 });
}

void k_ep_decode_iq2s_up(sycl::queue &q, const uint8_t *iq_blocks, const uint64_t *grid, const int *ids,
                         const float *latent, bf16 *hidden_out, int rows, int e0, int ne) {
  constexpr size_t kRowBytes = (kLatent / 256) * 82; // 3 * 82 = 246 B
  constexpr size_t kExpBytes = size_t(kExpHidden) * kRowBytes;
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * kRoutes * kExpHidden * 16, 256),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const auto sg = it.get_sub_group();
                   const size_t idx = size_t(it.get_group_linear_id()) * 16 + sg.get_group_linear_id();
                   const int route = static_cast<int>(idx / kExpHidden);
                   const int row = static_cast<int>(idx % kExpHidden);
                   const int expert = ids[route];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   const int lane = static_cast<int>(sg.get_local_linear_id());
                   const uint8_t *rptr = iq_blocks + size_t(expert - e0) * kExpBytes + size_t(row) * kRowBytes;
                   const float *xptr = latent + size_t(route / kRoutes) * kLatent;
                   float acc = 0.f;
                   for (int sb = lane; sb < 24; sb += 16) {
                     const int b = sb >> 3, ib = sb & 7;
                     const uint8_t *blk = rptr + size_t(b) * 82;
                     const float d = float(sycl::bit_cast<sycl::half>(read_u16_ua(blk)));
                     const uint8_t sc = blk[74 + ib];
                     const float db0 = d * (0.5f + float(sc & 0xfu)) * 0.25f;
                     const float db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
                     const uint8_t qhb = blk[66 + ib];
                     const uint8_t *qs = blk + 2 + ib * 4;
                     const uint8_t *signs = blk + 34 + ib * 4;
                     const float *xs = xptr + sb * 32;
#pragma unroll
                     for (int l = 0; l < 4; ++l) {
                       const float dl = (l < 2) ? db0 : db1;
                       const int gidx = static_cast<int>(qs[l]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 0x300);
                       const uint64_t g = grid[gidx];
                       const uint8_t sg_m = signs[l];
                       float sub = 0.f;
#pragma unroll
                       for (int j = 0; j < 8; ++j) {
                         const float wv = float((g >> (8 * j)) & 0xffu);
                         sub += ((sg_m & (1u << j)) ? -wv : wv) * xs[l * 8 + j];
                       }
                       acc += dl * sub;
                     }
                   }
                   const float total = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                   if (lane == 0) {
                     const float u = 16.f * sycl::tanh(sycl::fmax(0.f, total) * (1.f / 16.f));
                     hidden_out[size_t(route) * kExpHidden + row] = bf16(u * u);
                   }
                 });
}

void k_ep_decode_iq3s_up(sycl::queue &q, const uint8_t *iq_blocks, const uint32_t *grid, const int *ids,
                         const float *latent, bf16 *hidden_out, int rows, int e0, int ne) {
  constexpr size_t kRowBytes = (kLatent / 256) * 110; // 3 * 110 = 330 B
  constexpr size_t kExpBytes = size_t(kExpHidden) * kRowBytes;
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * kRoutes * kExpHidden * 16, 256),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const auto sg = it.get_sub_group();
                   const size_t idx = size_t(it.get_group_linear_id()) * 16 + sg.get_group_linear_id();
                   const int route = static_cast<int>(idx / kExpHidden);
                   const int row = static_cast<int>(idx % kExpHidden);
                   const int expert = ids[route];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   const int lane = static_cast<int>(sg.get_local_linear_id());
                   const uint8_t *rptr = iq_blocks + size_t(expert - e0) * kExpBytes + size_t(row) * kRowBytes;
                   const float *xptr = latent + size_t(route / kRoutes) * kLatent;
                   float acc = 0.f;
                   for (int sb = lane; sb < 24; sb += 16) {
                     const int b = sb >> 3, ib = sb & 7;
                     const uint8_t *blk = rptr + size_t(b) * 110;
                     const float d = float(sycl::bit_cast<sycl::half>(read_u16_ua(blk)));
                     const uint8_t sc_byte = blk[106 + (ib >> 1)];
                     const uint8_t sc_nib = (ib & 1) ? static_cast<uint8_t>(sc_byte >> 4)
                                                     : static_cast<uint8_t>(sc_byte & 0xfu);
                     const float db = d * float(1u + 2u * sc_nib);
                     const uint8_t qhb = blk[66 + ib];
                     const uint8_t *qs = blk + 2 + ib * 8;
                     const uint8_t *signs = blk + 74 + ib * 4;
                     const float *xs = xptr + sb * 32;
                     float sub = 0.f;
#pragma unroll
                     for (int l = 0; l < 4; ++l) {
                       const int i1 = static_cast<int>(qs[2 * l + 0]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 256);
                       const int i2 = static_cast<int>(qs[2 * l + 1]) | ((static_cast<int>(qhb) << (7 - 2 * l)) & 256);
                       const uint32_t g1 = grid[i1];
                       const uint32_t g2 = grid[i2];
                       const uint8_t sg_m = signs[l];
#pragma unroll
                       for (int j = 0; j < 4; ++j) {
                         const float w0 = float((g1 >> (8 * j)) & 0xffu);
                         const float w4 = float((g2 >> (8 * j)) & 0xffu);
                         sub += ((sg_m & (1u << j)) ? -w0 : w0) * xs[l * 8 + j];
                         sub += ((sg_m & (1u << (j + 4))) ? -w4 : w4) * xs[l * 8 + j + 4];
                       }
                     }
                     acc += db * sub;
                   }
                   const float total = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                   if (lane == 0) {
                     const float u = 16.f * sycl::tanh(sycl::fmax(0.f, total) * (1.f / 16.f));
                     hidden_out[size_t(route) * kExpHidden + row] = bf16(u * u);
                   }
                 });
}

void k_ep_decode_iq2xxs_down(sycl::queue &q, const uint8_t *iq_blocks, const uint64_t *grid, const uint8_t *ksigns,
                             const int *ids, const bf16 *hidden_in, float *val_out, int rows, int e0, int ne) {
  constexpr size_t kRowBytes = (kExpHidden / 256) * 66; // 16 * 66 = 1056 B
  constexpr size_t kExpBytes = size_t(kLatent) * kRowBytes;
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * kRoutes * kLatent * 16, 256),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const auto sg = it.get_sub_group();
                   const size_t idx = size_t(it.get_group_linear_id()) * 16 + sg.get_group_linear_id();
                   const int route = static_cast<int>(idx / kLatent);
                   const int row = static_cast<int>(idx % kLatent);
                   const int expert = ids[route];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   const int b = static_cast<int>(sg.get_local_linear_id());
                   const uint8_t *blk = iq_blocks + size_t(expert - e0) * kExpBytes + size_t(row) * kRowBytes + size_t(b) * 66;
                   const bf16 *xb = hidden_in + size_t(route) * kExpHidden + size_t(b) * 256;
                   const float d = float(sycl::bit_cast<sycl::half>(read_u16_ua(blk)));
                   float acc = 0.f;
                   for (int ib = 0; ib < 8; ++ib) {
                     const uint32_t a0 = read_u32_ua(blk + 2 + ib * 8);
                     const uint32_t a1 = read_u32_ua(blk + 2 + ib * 8 + 4);
                     const float dl = d * (0.5f + float(a1 >> 28)) * 0.25f;
                     const bf16 *xs = xb + ib * 32;
                     float sub = 0.f;
#pragma unroll
                     for (int l = 0; l < 4; ++l) {
                       const uint64_t g = grid[(a0 >> (8 * l)) & 0xffu];
                       const uint8_t sg_m = ksigns[(a1 >> (7 * l)) & 127u];
#pragma unroll
                       for (int j = 0; j < 8; ++j) {
                         const float wv = float((g >> (8 * j)) & 0xffu);
                         sub += ((sg_m & (1u << j)) ? -wv : wv) * float(xs[l * 8 + j]);
                       }
                     }
                     acc += dl * sub;
                   }
                   const float total = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                   if (b == 0)
                     val_out[size_t(route) * kLatent + row] = total;
                 });
}

void k_ep_decode_iq3s_down(sycl::queue &q, const uint8_t *iq_blocks, const uint32_t *grid, const int *ids,
                           const bf16 *hidden_in, float *val_out, int rows, int e0, int ne) {
  constexpr size_t kRowBytes = (kExpHidden / 256) * 110; // 16 * 110 = 1760 B
  constexpr size_t kExpBytes = size_t(kLatent) * kRowBytes;
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * kRoutes * kLatent * 16, 256),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const auto sg = it.get_sub_group();
                   const size_t idx = size_t(it.get_group_linear_id()) * 16 + sg.get_group_linear_id();
                   const int route = static_cast<int>(idx / kLatent);
                   const int row = static_cast<int>(idx % kLatent);
                   const int expert = ids[route];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   const int b = static_cast<int>(sg.get_local_linear_id()); // 16 lanes = 16 super-blocks!
                   const uint8_t *blk = iq_blocks + size_t(expert - e0) * kExpBytes + size_t(row) * kRowBytes + size_t(b) * 110;
                   const bf16 *xb = hidden_in + size_t(route) * kExpHidden + size_t(b) * 256;
                   const float d = float(sycl::bit_cast<sycl::half>(read_u16_ua(blk)));
                   const uint8_t *qs_base = blk + 2;
                   const uint8_t *qh_base = blk + 66;
                   const uint8_t *sg_base = blk + 74;
                   const uint8_t *sc_base = blk + 106;
                   float acc = 0.f;
                   for (int ib = 0; ib < 8; ++ib) {
                     const uint8_t sc_byte = sc_base[ib >> 1];
                     const uint8_t sc_nib = (ib & 1) ? static_cast<uint8_t>(sc_byte >> 4)
                                                     : static_cast<uint8_t>(sc_byte & 0xfu);
                     const float db = d * float(1u + 2u * sc_nib);
                     const uint8_t qhb = qh_base[ib];
                     const uint8_t *qs = qs_base + ib * 8;
                     const uint8_t *signs = sg_base + ib * 4;
                     const bf16 *xs = xb + ib * 32;
                     float sub = 0.f;
#pragma unroll
                     for (int l = 0; l < 4; ++l) {
                       const int i1 = static_cast<int>(qs[2 * l + 0]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 256);
                       const int i2 = static_cast<int>(qs[2 * l + 1]) | ((static_cast<int>(qhb) << (7 - 2 * l)) & 256);
                       const uint32_t g1 = grid[i1];
                       const uint32_t g2 = grid[i2];
                       const uint8_t sg_m = signs[l];
#pragma unroll
                       for (int j = 0; j < 4; ++j) {
                         const float w0 = float((g1 >> (8 * j)) & 0xffu);
                         const float w4 = float((g2 >> (8 * j)) & 0xffu);
                         sub += ((sg_m & (1u << j)) ? -w0 : w0) * float(xs[l * 8 + j]);
                         sub += ((sg_m & (1u << (j + 4))) ? -w4 : w4) * float(xs[l * 8 + j + 4]);
                       }
                     }
                     acc += db * sub;
                   }
                   const float total = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                   if (b == 0)
                     val_out[size_t(route) * kLatent + row] = total;
                 });
}

void k_ep_call16_iq2s_up(sycl::queue &q, const uint8_t *iq_blocks, const uint64_t *grid, const int *ids,
                         const int *bins, int rows, int e0, int ne, const float *latent, bf16 *hidden_out) {
  constexpr int Bin = 16;
  constexpr size_t kRowBytes = (kLatent / 256) * 82;
  constexpr size_t kExpBytes = size_t(kExpHidden) * kRowBytes;
  const int routes = rows * kRoutes;
  const int limit = std::min(routes, routes / Bin + ne);
  q.parallel_for(sycl::nd_range<1>(size_t(limit) * kExpHidden * 16, 256),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const auto sg = it.get_sub_group();
                   const size_t idx = size_t(it.get_group_linear_id()) * 16 + sg.get_group_linear_id();
                   const int bin = static_cast<int>(idx / kExpHidden);
                   const int row = static_cast<int>(idx % kExpHidden);
                   if (bin >= bins[0])
                     return;
                   const int *slots = bins + 1 + bin * Bin;
                   if (slots[0] < 0)
                     return;
                   const int expert = ids[slots[0]];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   int live = 0;
                   int r_tok[Bin];
                   while (live < Bin && slots[live] >= 0) {
                     r_tok[live] = slots[live] / kRoutes;
                     ++live;
                   }
                   const int lane = static_cast<int>(sg.get_local_linear_id());
                   const uint8_t *rptr = iq_blocks + size_t(expert - e0) * kExpBytes + size_t(row) * kRowBytes;
                   float acc[Bin]{};
                   for (int sb = lane; sb < 24; sb += 16) {
                     const int b = sb >> 3, ib = sb & 7;
                     const uint8_t *blk = rptr + size_t(b) * 82;
                     const float d = float(sycl::bit_cast<sycl::half>(read_u16_ua(blk)));
                     const uint8_t sc = blk[74 + ib];
                     const float db0 = d * (0.5f + float(sc & 0xfu)) * 0.25f;
                     const float db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
                     const uint8_t qhb = blk[66 + ib];
                     const uint8_t *qs = blk + 2 + ib * 4;
                     const uint8_t *signs = blk + 34 + ib * 4;
#pragma unroll
                     for (int l = 0; l < 4; ++l) {
                       const float dl = (l < 2) ? db0 : db1;
                       const int gidx = static_cast<int>(qs[l]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 0x300);
                       const uint64_t g = grid[gidx];
                       const uint8_t sg_m = signs[l];
                       float wv[8];
#pragma unroll
                       for (int j = 0; j < 8; ++j) {
                         const float v = dl * float((g >> (8 * j)) & 0xffu);
                         wv[j] = (sg_m & (1u << j)) ? -v : v;
                       }
                       const int k_off = sb * 32 + l * 8;
                       for (int m = 0; m < live; ++m) {
                         const float *xs = latent + size_t(r_tok[m]) * kLatent + k_off;
                         float s = 0.f;
#pragma unroll
                         for (int j = 0; j < 8; ++j)
                           s += wv[j] * xs[j];
                         acc[m] += s;
                       }
                     }
                   }
                   for (int m = 0; m < live; ++m) {
                     const float total = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                     if (lane == 0) {
                       const float u = 16.f * sycl::tanh(sycl::fmax(0.f, total) * (1.f / 16.f));
                       hidden_out[size_t(slots[m]) * kExpHidden + row] = bf16(u * u);
                     }
                   }
                 });
}

void k_ep_call16_iq3s_up(sycl::queue &q, const uint8_t *iq_blocks, const uint32_t *grid, const int *ids,
                         const int *bins, int rows, int e0, int ne, const float *latent, bf16 *hidden_out) {
  constexpr int Bin = 16;
  constexpr size_t kRowBytes = (kLatent / 256) * 110;
  constexpr size_t kExpBytes = size_t(kExpHidden) * kRowBytes;
  const int routes = rows * kRoutes;
  const int limit = std::min(routes, routes / Bin + ne);
  q.parallel_for(sycl::nd_range<1>(size_t(limit) * kExpHidden * 16, 256),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const auto sg = it.get_sub_group();
                   const size_t idx = size_t(it.get_group_linear_id()) * 16 + sg.get_group_linear_id();
                   const int bin = static_cast<int>(idx / kExpHidden);
                   const int row = static_cast<int>(idx % kExpHidden);
                   if (bin >= bins[0])
                     return;
                   const int *slots = bins + 1 + bin * Bin;
                   if (slots[0] < 0)
                     return;
                   const int expert = ids[slots[0]];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   int live = 0;
                   int r_tok[Bin];
                   while (live < Bin && slots[live] >= 0) {
                     r_tok[live] = slots[live] / kRoutes;
                     ++live;
                   }
                   const int lane = static_cast<int>(sg.get_local_linear_id());
                   const uint8_t *rptr = iq_blocks + size_t(expert - e0) * kExpBytes + size_t(row) * kRowBytes;
                   float acc[Bin]{};
                   for (int sb = lane; sb < 24; sb += 16) {
                     const int b = sb >> 3, ib = sb & 7;
                     const uint8_t *blk = rptr + size_t(b) * 110;
                     const float d = float(sycl::bit_cast<sycl::half>(read_u16_ua(blk)));
                     const uint8_t sc_byte = blk[106 + (ib >> 1)];
                     const uint8_t sc_nib = (ib & 1) ? static_cast<uint8_t>(sc_byte >> 4)
                                                     : static_cast<uint8_t>(sc_byte & 0xfu);
                     const float db = d * float(1u + 2u * sc_nib);
                     const uint8_t qhb = blk[66 + ib];
                     const uint8_t *qs = blk + 2 + ib * 8;
                     const uint8_t *signs = blk + 74 + ib * 4;
#pragma unroll
                     for (int l = 0; l < 4; ++l) {
                       const int i1 = static_cast<int>(qs[2 * l + 0]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 256);
                       const int i2 = static_cast<int>(qs[2 * l + 1]) | ((static_cast<int>(qhb) << (7 - 2 * l)) & 256);
                       const uint32_t g1 = grid[i1];
                       const uint32_t g2 = grid[i2];
                       const uint8_t sg_m = signs[l];
                       float wv[8];
#pragma unroll
                       for (int j = 0; j < 4; ++j) {
                         const float v0 = db * float((g1 >> (8 * j)) & 0xffu);
                         const float v4 = db * float((g2 >> (8 * j)) & 0xffu);
                         wv[j] = (sg_m & (1u << j)) ? -v0 : v0;
                         wv[j + 4] = (sg_m & (1u << (j + 4))) ? -v4 : v4;
                       }
                       const int k_off = sb * 32 + l * 8;
                       for (int m = 0; m < live; ++m) {
                         const float *xs = latent + size_t(r_tok[m]) * kLatent + k_off;
                         float s = 0.f;
#pragma unroll
                         for (int j = 0; j < 8; ++j)
                           s += wv[j] * xs[j];
                         acc[m] += s;
                       }
                     }
                   }
                   for (int m = 0; m < live; ++m) {
                     const float total = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                     if (lane == 0) {
                       const float u = 16.f * sycl::tanh(sycl::fmax(0.f, total) * (1.f / 16.f));
                       hidden_out[size_t(slots[m]) * kExpHidden + row] = bf16(u * u);
                     }
                   }
                 });
}

void k_ep_call16_iq2xxs_down(sycl::queue &q, const uint8_t *iq_blocks, const uint64_t *grid, const uint8_t *ksigns,
                             const int *ids, const int *bins, int rows, int e0, int ne, const bf16 *hidden_in,
                             float *val_out) {
  constexpr int Bin = 16;
  constexpr size_t kRowBytes = (kExpHidden / 256) * 66;
  constexpr size_t kExpBytes = size_t(kLatent) * kRowBytes;
  const int routes = rows * kRoutes;
  const int limit = std::min(routes, routes / Bin + ne);
  q.parallel_for(sycl::nd_range<1>(size_t(limit) * kLatent * 16, 256),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const auto sg = it.get_sub_group();
                   const size_t idx = size_t(it.get_group_linear_id()) * 16 + sg.get_group_linear_id();
                   const int bin = static_cast<int>(idx / kLatent);
                   const int row = static_cast<int>(idx % kLatent);
                   if (bin >= bins[0])
                     return;
                   const int *slots = bins + 1 + bin * Bin;
                   if (slots[0] < 0)
                     return;
                   const int expert = ids[slots[0]];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   int live = 0;
                   while (live < Bin && slots[live] >= 0)
                     ++live;
                   const int b = static_cast<int>(sg.get_local_linear_id());
                   const uint8_t *blk =
                       iq_blocks + size_t(expert - e0) * kExpBytes + size_t(row) * kRowBytes + size_t(b) * 66;
                   const float d = float(sycl::bit_cast<sycl::half>(read_u16_ua(blk)));
                   float acc[Bin]{};
                   for (int ib = 0; ib < 8; ++ib) {
                     const uint32_t a0 = read_u32_ua(blk + 2 + ib * 8);
                     const uint32_t a1 = read_u32_ua(blk + 2 + ib * 8 + 4);
                     const float dl = d * (0.5f + float(a1 >> 28)) * 0.25f;
#pragma unroll
                     for (int l = 0; l < 4; ++l) {
                       const uint64_t g = grid[(a0 >> (8 * l)) & 0xffu];
                       const uint8_t sg_m = ksigns[(a1 >> (7 * l)) & 127u];
                       float wv[8];
#pragma unroll
                       for (int j = 0; j < 8; ++j) {
                         const float v = dl * float((g >> (8 * j)) & 0xffu);
                         wv[j] = (sg_m & (1u << j)) ? -v : v;
                       }
                       const int k_off = b * 256 + ib * 32 + l * 8;
                       for (int m = 0; m < live; ++m) {
                         const bf16 *xs = hidden_in + size_t(slots[m]) * kExpHidden + k_off;
                         float s = 0.f;
#pragma unroll
                         for (int j = 0; j < 8; ++j)
                           s += wv[j] * float(xs[j]);
                         acc[m] += s;
                       }
                     }
                   }
                   for (int m = 0; m < live; ++m) {
                     const float total = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                     if (b == 0)
                       val_out[size_t(slots[m]) * kLatent + row] = total;
                   }
                 });
}

void k_ep_call16_iq3s_down(sycl::queue &q, const uint8_t *iq_blocks, const uint32_t *grid, const int *ids,
                           const int *bins, int rows, int e0, int ne, const bf16 *hidden_in, float *val_out) {
  constexpr int Bin = 16;
  constexpr size_t kRowBytes = (kExpHidden / 256) * 110;
  constexpr size_t kExpBytes = size_t(kLatent) * kRowBytes;
  const int routes = rows * kRoutes;
  const int limit = std::min(routes, routes / Bin + ne);
  q.parallel_for(sycl::nd_range<1>(size_t(limit) * kLatent * 16, 256),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                   const auto sg = it.get_sub_group();
                   const size_t idx = size_t(it.get_group_linear_id()) * 16 + sg.get_group_linear_id();
                   const int bin = static_cast<int>(idx / kLatent);
                   const int row = static_cast<int>(idx % kLatent);
                   if (bin >= bins[0])
                     return;
                   const int *slots = bins + 1 + bin * Bin;
                   if (slots[0] < 0)
                     return;
                   const int expert = ids[slots[0]];
                   if (expert < e0 || expert >= e0 + ne)
                     return;
                   int live = 0;
                   while (live < Bin && slots[live] >= 0)
                     ++live;
                   const int b = static_cast<int>(sg.get_local_linear_id());
                   const uint8_t *blk =
                       iq_blocks + size_t(expert - e0) * kExpBytes + size_t(row) * kRowBytes + size_t(b) * 110;
                   const float d = float(sycl::bit_cast<sycl::half>(read_u16_ua(blk)));
                   const uint8_t *qs_base = blk + 2;
                   const uint8_t *qh_base = blk + 66;
                   const uint8_t *sg_base = blk + 74;
                   const uint8_t *sc_base = blk + 106;
                   float acc[Bin]{};
                   for (int ib = 0; ib < 8; ++ib) {
                     const uint8_t sc_byte = sc_base[ib >> 1];
                     const uint8_t sc_nib = (ib & 1) ? static_cast<uint8_t>(sc_byte >> 4)
                                                     : static_cast<uint8_t>(sc_byte & 0xfu);
                     const float db = d * float(1u + 2u * sc_nib);
                     const uint8_t qhb = qh_base[ib];
                     const uint8_t *qs = qs_base + ib * 8;
                     const uint8_t *signs = sg_base + ib * 4;
#pragma unroll
                     for (int l = 0; l < 4; ++l) {
                       const int i1 = static_cast<int>(qs[2 * l + 0]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 256);
                       const int i2 = static_cast<int>(qs[2 * l + 1]) | ((static_cast<int>(qhb) << (7 - 2 * l)) & 256);
                       const uint32_t g1 = grid[i1];
                       const uint32_t g2 = grid[i2];
                       const uint8_t sg_m = signs[l];
                       float wv[8];
#pragma unroll
                       for (int j = 0; j < 4; ++j) {
                         const float v0 = db * float((g1 >> (8 * j)) & 0xffu);
                         const float v4 = db * float((g2 >> (8 * j)) & 0xffu);
                         wv[j] = (sg_m & (1u << j)) ? -v0 : v0;
                         wv[j + 4] = (sg_m & (1u << (j + 4))) ? -v4 : v4;
                       }
                       const int k_off = b * 256 + ib * 32 + l * 8;
                       for (int m = 0; m < live; ++m) {
                         const bf16 *xs = hidden_in + size_t(slots[m]) * kExpHidden + k_off;
                         float s = 0.f;
#pragma unroll
                         for (int j = 0; j < 8; ++j)
                           s += wv[j] * float(xs[j]);
                         acc[m] += s;
                       }
                     }
                   }
                   for (int m = 0; m < live; ++m) {
                     const float total = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                     if (b == 0)
                       val_out[size_t(slots[m]) * kLatent + row] = total;
                   }
                 });
}

// ---------- High-Occupancy 128-GRF ESIMD XMX Prefill Kernels for IQ3_S & IQ2_S (rows >= 32) ----------
constexpr int kIqXmxBin = 32;

// Zero-extra-VRAM Bin=32 CSR binner reusing S.exp_bins (capacity: 1 + batch * kRoutes * 16 ints).
// Layout: bins[0] = total_bins; bins[1 + bin*3 + {0,1,2}] = {local_expert, start_idx, live};
//         bins[1 + limit*3 + 0..local_routes-1] = sorted route indices.
// Max ints used: 1 + limit*3 + routes <= 1 + 4*routes <= 1 + 16*routes.
void k_ep_bin_iq_csr(sycl::queue &q, const int *ids, int *bins, int rows, int e0, int ne) {
  const int routes = rows * kRoutes;
  const int limit = std::min(routes, routes / kIqXmxBin + ne);
  int *meta = bins + 1;
  int *sorted_routes = bins + 1 + limit * 3;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int> counts(512, h);
    sycl::local_accessor<int> base_route(512, h);
    sycl::local_accessor<int> base_bin(512, h);
    h.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
      const int lid = static_cast<int>(it.get_local_linear_id());
      const auto grp = it.get_group();
      for (int e = lid; e < ne; e += 256)
        counts[e] = 0;
      sycl::group_barrier(grp);
      for (int r = lid; r < routes; r += 256) {
        const int e = ids[r];
        if (e >= e0 && e < e0 + ne) {
          sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                           sycl::access::address_space::local_space>
              ref(counts[e - e0]);
          ref.fetch_add(1);
        }
      }
      sycl::group_barrier(grp);
      if (lid == 0) {
        int r_off = 0;
        int b_off = 0;
        for (int e = 0; e < ne; ++e) {
          const int c = counts[e];
          base_route[e] = r_off;
          base_bin[e] = b_off;
          r_off += c;
          b_off += (c + kIqXmxBin - 1) / kIqXmxBin;
        }
        bins[0] = b_off;
      }
      sycl::group_barrier(grp);
      for (int e = lid; e < ne; e += 256) {
        const int c = counts[e];
        const int nb_e = (c + kIqXmxBin - 1) / kIqXmxBin;
        const int r0 = base_route[e];
        const int b0 = base_bin[e];
        for (int j = 0; j < nb_e; ++j) {
          const int off = j * kIqXmxBin;
          const int live = (c - off) < kIqXmxBin ? (c - off) : kIqXmxBin;
          const int bidx = (b0 + j) * 3;
          meta[bidx + 0] = e;
          meta[bidx + 1] = r0 + off;
          meta[bidx + 2] = live;
        }
        counts[e] = 0;
      }
      sycl::group_barrier(grp);
      for (int r = lid; r < routes; r += 256) {
        const int e = ids[r];
        if (e >= e0 && e < e0 + ne) {
          const int le = e - e0;
          sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                           sycl::access::address_space::local_space>
              ref(counts[le]);
          const int pos = ref.fetch_add(1);
          sorted_routes[base_route[le] + pos] = r;
        }
      }
    });
  });
}

// Pack 4 exact integer grid bytes (0..43) x 16 rows + 4 sign bits directly into Battlemage VNNI BF16 B32.
// Every integer in [0, 127] has exact zero low-16 bits in IEEE-754 FP32, so (f_even >> 16) | f_odd packs
// (bf16(k_even), bf16(k_odd)) with zero rounding error and zero transpose.
SYCL_ESIMD_FUNCTION inline void iq_pack4_vnni(esimd::simd<uint32_t, 128> &B32, int d0,
                                              esimd::simd<uint32_t, 16> g32,
                                              esimd::simd<uint32_t, 16> sg_m, int sbit) {
  const esimd::simd<uint32_t, 16> u0 = g32 & 0xffu;
  const esimd::simd<uint32_t, 16> u1 = (g32 >> 8) & 0xffu;
  const esimd::simd<uint32_t, 16> u2 = (g32 >> 16) & 0xffu;
  const esimd::simd<uint32_t, 16> u3 = g32 >> 24;
  const esimd::simd<uint32_t, 16> s0 = (sg_m << (31 - (sbit + 0))) & 0x80000000u;
  const esimd::simd<uint32_t, 16> s1 = (sg_m << (31 - (sbit + 1))) & 0x80000000u;
  const esimd::simd<uint32_t, 16> s2 = (sg_m << (31 - (sbit + 2))) & 0x80000000u;
  const esimd::simd<uint32_t, 16> s3 = (sg_m << (31 - (sbit + 3))) & 0x80000000u;
  esimd::simd<float, 16> vf0 = u0;
  esimd::simd<float, 16> vf1 = u1;
  esimd::simd<float, 16> vf2 = u2;
  esimd::simd<float, 16> vf3 = u3;
  const esimd::simd<uint32_t, 16> f0 = vf0.template bit_cast_view<uint32_t>().read() | s0;
  const esimd::simd<uint32_t, 16> f1 = vf1.template bit_cast_view<uint32_t>().read() | s1;
  const esimd::simd<uint32_t, 16> f2 = vf2.template bit_cast_view<uint32_t>().read() | s2;
  const esimd::simd<uint32_t, 16> f3 = vf3.template bit_cast_view<uint32_t>().read() | s3;
  B32.template select<16, 1>((d0 + 0) * 16) = (f0 >> 16) | (f1 & 0xFFFF0000u);
  B32.template select<16, 1>((d0 + 1) * 16) = (f2 >> 16) | (f3 & 0xFFFF0000u);
}

template <bool Up, int IqFmt>
void k_ep_prefill_iq_xmx(sycl::queue &q, const uint8_t *iq_blocks, const uint32_t *grid32, const uint64_t *grid64,
                         const uint8_t *ksigns, const int *bins, int rows, int ne, const float *latent,
                         const bf16 *hidden_in, bf16 *hidden_out, float *val_out) {
  static_assert(IqFmt == 1 || IqFmt == 3 || IqFmt == 4, "IqFmt must be 1 (IQ2_XXS), 3 (IQ2_S), or 4 (IQ3_S)");
  constexpr int n = Up ? kExpHidden : kLatent;
  constexpr int k = Up ? kLatent : kExpHidden;
  constexpr int nb = k / 256;
  constexpr int kBlkBytes = (IqFmt == 4) ? 110 : ((IqFmt == 3) ? 82 : 66);
  constexpr size_t kRowBytes = size_t(nb) * kBlkBytes;
  constexpr size_t kExpBytes = size_t(n) * kRowBytes;
  constexpr int tiles = n / 16; // 256 for Up, 48 for Down (both divisible by Wg=8)
  constexpr int Wg = 8;
  const int routes = rows * kRoutes;
  const int limit = std::min(routes, routes / kIqXmxBin + ne);
  const int *meta = bins + 1;
  const int *sorted_routes = bins + 1 + limit * 3;

  q.parallel_for(
      sycl::nd_range<1>(size_t(limit) * tiles, Wg),
      [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        const size_t gid = it.get_global_linear_id();
        const int bin = static_cast<int>(gid / tiles);
        const int tile = static_cast<int>(gid % tiles);
        if (bin >= bins[0])
          return;
        const int bidx = bin * 3;
        const int le = meta[bidx + 0];
        const int start = meta[bidx + 1];
        const int live = meta[bidx + 2];
        if (live <= 0 || le < 0 || le >= ne)
          return;

        const uint8_t *exp_ptr = iq_blocks + size_t(le) * kExpBytes;
        const esimd::simd<uint32_t, 16> lane_n(0, 1);
        const esimd::simd<uint32_t, 16> row_base =
            (lane_n + static_cast<uint32_t>(tile * 16)) * static_cast<uint32_t>(kRowBytes);

        auto run = [&]<int Chunks>() SYCL_ESIMD_FUNCTION {
          constexpr int R = Chunks * 8;
          int r_slots[R];
          int r_tok[R];
          const int r_fallback = sorted_routes[start];
#pragma unroll
          for (int m = 0; m < R; ++m) {
            const int sr = (m < live) ? sorted_routes[start + m] : r_fallback;
            r_slots[m] = sr;
            if constexpr (Up)
              r_tok[m] = sr / kRoutes;
          }

          esimd::simd<float, R * 16> acc(0.f);
          for (int b = 0; b < nb; ++b) {
            const esimd::simd<uint32_t, 16> blk_off = row_base + static_cast<uint32_t>(b * kBlkBytes);
            auto g16 = [&](int off) SYCL_ESIMD_FUNCTION {
              const esimd::simd<uint32_t, 16> o = blk_off + static_cast<uint32_t>(off);
              return esimd::simd<uint32_t, 16>(
                  esimd::gather<uint16_t, 16>(reinterpret_cast<const uint16_t *>(exp_ptr), o));
            };
            auto g8 = [&](int off) SYCL_ESIMD_FUNCTION {
              const esimd::simd<uint32_t, 16> o = blk_off + static_cast<uint32_t>(off);
              return esimd::simd<uint32_t, 16>(esimd::gather<uint8_t, 16>(exp_ptr, o));
            };

            const esimd::simd<float, 16> d_vec = esimd::simd<float, 16>(
                esimd::gather<sycl::half, 16>(reinterpret_cast<const sycl::half *>(exp_ptr), blk_off));
            esimd::simd<uint32_t, 16> sc_lo(0u), sc_hi(0u);
            if constexpr (IqFmt == 4) {
              sc_lo = g16(106);
              sc_hi = g16(108);
            }

            for (int ib = 0; ib < 8; ++ib) {
              esimd::simd<uint32_t, 16> qhb(0u), a0_xxs(0u), a1_xxs(0u);
              esimd::simd<float, 16> db0, db1;
              if constexpr (IqFmt == 1) {
                a0_xxs = g16(2 + ib * 8 + 0) | (g16(2 + ib * 8 + 2) << 16);
                a1_xxs = g16(2 + ib * 8 + 4) | (g16(2 + ib * 8 + 6) << 16);
                db0 = (d_vec * (esimd::simd<float, 16>(a1_xxs >> 28) + 0.5f)) * 0.25f;
                db1 = db0;
              } else if constexpr (IqFmt == 4) {
                qhb = g8(66 + ib);
                const esimd::simd<uint32_t, 16> sc_word = (ib < 4) ? sc_lo : sc_hi;
                const esimd::simd<uint32_t, 16> sc_nib = (sc_word >> (4 * (ib & 3))) & 0xfu;
                db0 = d_vec * (esimd::simd<float, 16>(sc_nib) * 2.f + 1.f);
                db1 = db0;
              } else {
                qhb = g8(66 + ib);
                const esimd::simd<uint32_t, 16> sc = g8(74 + ib);
                db0 = (d_vec * (esimd::simd<float, 16>(sc & 0xfu) + 0.5f)) * 0.25f;
                db1 = (d_vec * (esimd::simd<float, 16>(sc >> 4) + 0.5f)) * 0.25f;
              }

#pragma unroll
              for (int h = 0; h < 2; ++h) {
                esimd::simd<uint32_t, 128> B32;
                if constexpr (IqFmt == 1) {
                  const int l0 = 2 * h;
                  const int l1 = 2 * h + 1;
                  const esimd::simd<uint32_t, 16> idx0 = (a0_xxs >> (8 * l0)) & 0xffu;
                  const esimd::simd<uint32_t, 16> idx1 = (a0_xxs >> (8 * l1)) & 0xffu;
                  const esimd::simd<uint32_t, 16> s0_idx = (a1_xxs >> (7 * l0)) & 127u;
                  const esimd::simd<uint32_t, 16> s1_idx = (a1_xxs >> (7 * l1)) & 127u;
                  const esimd::simd<uint32_t, 16> sg0 =
                      esimd::simd<uint32_t, 16>(esimd::gather<uint8_t, 16>(ksigns, s0_idx));
                  const esimd::simd<uint32_t, 16> sg1 =
                      esimd::simd<uint32_t, 16>(esimd::gather<uint8_t, 16>(ksigns, s1_idx));

                  esimd::simd<uint64_t, 16> g0 = esimd::gather<uint64_t, 16>(grid64, idx0 * 8u);
                  auto gv0 = g0.template bit_cast_view<uint32_t>();
                  iq_pack4_vnni(B32, 0, gv0.template select<16, 2>(0).read(), sg0, 0);
                  iq_pack4_vnni(B32, 2, gv0.template select<16, 2>(1).read(), sg0, 4);

                  esimd::simd<uint64_t, 16> g1 = esimd::gather<uint64_t, 16>(grid64, idx1 * 8u);
                  auto gv1 = g1.template bit_cast_view<uint32_t>();
                  iq_pack4_vnni(B32, 4, gv1.template select<16, 2>(0).read(), sg1, 0);
                  iq_pack4_vnni(B32, 6, gv1.template select<16, 2>(1).read(), sg1, 4);
                } else if constexpr (IqFmt == 4) {
                  const int l0 = 2 * h;
                  const int l1 = 2 * h + 1;
                  const esimd::simd<uint32_t, 16> sg16 = g16(74 + ib * 4 + 2 * h);
                  const esimd::simd<uint32_t, 16> sg0 = sg16 & 0xffu;
                  const esimd::simd<uint32_t, 16> sg1 = sg16 >> 8;

                  const esimd::simd<uint32_t, 16> qs0 = g16(2 + ib * 8 + 2 * l0);
                  const esimd::simd<uint32_t, 16> i0a = (qs0 & 0xffu) | ((qhb << (8 - 2 * l0)) & 256u);
                  const esimd::simd<uint32_t, 16> i0b = (qs0 >> 8) | ((qhb << (7 - 2 * l0)) & 256u);
                  const esimd::simd<uint32_t, 16> g0a = esimd::gather<uint32_t, 16>(grid32, i0a * 4u);
                  const esimd::simd<uint32_t, 16> g0b = esimd::gather<uint32_t, 16>(grid32, i0b * 4u);
                  iq_pack4_vnni(B32, 0, g0a, sg0, 0);
                  iq_pack4_vnni(B32, 2, g0b, sg0, 4);

                  const esimd::simd<uint32_t, 16> qs1 = g16(2 + ib * 8 + 2 * l1);
                  const esimd::simd<uint32_t, 16> i1a = (qs1 & 0xffu) | ((qhb << (8 - 2 * l1)) & 256u);
                  const esimd::simd<uint32_t, 16> i1b = (qs1 >> 8) | ((qhb << (7 - 2 * l1)) & 256u);
                  const esimd::simd<uint32_t, 16> g1a = esimd::gather<uint32_t, 16>(grid32, i1a * 4u);
                  const esimd::simd<uint32_t, 16> g1b = esimd::gather<uint32_t, 16>(grid32, i1b * 4u);
                  iq_pack4_vnni(B32, 4, g1a, sg1, 0);
                  iq_pack4_vnni(B32, 6, g1b, sg1, 4);
                } else {
                  const esimd::simd<uint32_t, 16> qs16 = g16(2 + ib * 4 + 2 * h);
                  const esimd::simd<uint32_t, 16> sg16 = g16(34 + ib * 4 + 2 * h);
                  const esimd::simd<uint32_t, 16> sg0 = sg16 & 0xffu;
                  const esimd::simd<uint32_t, 16> sg1 = sg16 >> 8;
                  const esimd::simd<uint32_t, 16> idx0 = (qs16 & 0xffu) | ((qhb << (8 - 4 * h)) & 0x300u);
                  const esimd::simd<uint32_t, 16> idx1 = (qs16 >> 8) | ((qhb << (6 - 4 * h)) & 0x300u);

                  esimd::simd<uint64_t, 16> g0 = esimd::gather<uint64_t, 16>(grid64, idx0 * 8u);
                  auto gv0 = g0.template bit_cast_view<uint32_t>();
                  iq_pack4_vnni(B32, 0, gv0.template select<16, 2>(0).read(), sg0, 0);
                  iq_pack4_vnni(B32, 2, gv0.template select<16, 2>(1).read(), sg0, 4);

                  esimd::simd<uint64_t, 16> g1 = esimd::gather<uint64_t, 16>(grid64, idx1 * 8u);
                  auto gv1 = g1.template bit_cast_view<uint32_t>();
                  iq_pack4_vnni(B32, 4, gv1.template select<16, 2>(0).read(), sg1, 0);
                  iq_pack4_vnni(B32, 6, gv1.template select<16, 2>(1).read(), sg1, 4);
                }

                const esimd::simd<bf16, 256> B = B32.template bit_cast_view<bf16>().read();
                const esimd::simd<float, 16> dl = (h == 0) ? db0 : db1;
                const int kk = b * 256 + ib * 32 + h * 16;

#pragma unroll
                for (int c = 0; c < Chunks; ++c) {
                  esimd::simd<float, 128> s(0.f);
                  if constexpr (Up) {
                    // 2-term BF16 split (a_hi + a_lo) preserves ~15 bits of FP32 latent mantissa!
                    esimd::simd<bf16, 128> a_hi, a_lo;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                      const esimd::simd<float, 16> xf =
                          esimd::block_load<float, 16>(latent + size_t(r_tok[c * 8 + r]) * k + kk);
                      const esimd::simd<bf16, 16> hi = esimd::simd<bf16, 16>(xf);
                      const esimd::simd<bf16, 16> lo = esimd::simd<bf16, 16>(xf - esimd::simd<float, 16>(hi));
                      a_hi.template select<16, 1>(r * 16) = hi;
                      a_lo.template select<16, 1>(r * 16) = lo;
                    }
                    s = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(s, B, a_hi);
                    s = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(s, B, a_lo);
                  } else {
                    esimd::simd<bf16, 128> a;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                      a.template select<16, 1>(r * 16) =
                          esimd::block_load<bf16, 16>(hidden_in + size_t(r_slots[c * 8 + r]) * k + kk);
                    s = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(s, B, a);
                  }
#pragma unroll
                  for (int r = 0; r < 8; ++r)
                    acc.template select<16, 1>((c * 8 + r) * 16) += s.template select<16, 1>(r * 16) * dl;
                }
              }
            }
          }

#pragma unroll
          for (int m = 0; m < R; ++m) {
            if (m >= live)
              break;
            const esimd::simd<float, 16> v = acc.template select<16, 1>(m * 16).read();
            if constexpr (Up) {
              const esimd::simd<float, 16> pos = esimd::max<float>(v, esimd::simd<float, 16>(0.f));
              const esimd::simd<float, 16> em2 = esimd::exp2((-0.125f * 1.4426950408889634f) * pos);
              const esimd::simd<float, 16> u = 16.f * ((1.f - em2) * esimd::inv(1.f + em2));
              const esimd::simd<bf16, 16> ho = u * u;
              ho.copy_to(hidden_out + size_t(r_slots[m]) * n + tile * 16);
            } else {
              v.copy_to(val_out + size_t(r_slots[m]) * n + tile * 16);
            }
          }
        };

        if (live <= 8)
          run.template operator()<1>();
        else if (live <= 16)
          run.template operator()<2>();
        else if (live <= 24)
          run.template operator()<3>();
        else
          run.template operator()<4>();
      });
}


void k_ep_reduce_local(sycl::queue &q, const int *ids, const float *weights, const float *values, float *out,
                       int out_stride, int out_off, int rows, int e0, int ne) {
  static_assert(kLatent % 4 == 0);
  ensure((out_stride % 4) == 0 && (out_off % 4) == 0, "k_ep_reduce_local requires float4-aligned stride/offset");
  constexpr int kLat4 = kLatent / 4;
  const size_t total = size_t(rows) * kLat4;
  constexpr size_t kWg = 192;
  const size_t grid = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for(sycl::nd_range<1>(grid, kWg), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_linear_id();
    if (i >= total) return;
    const int r = static_cast<int>(i / kLat4), j4 = static_cast<int>(i % kLat4);
    sycl::float4 sum(0.f);
    for (int k = 0; k < kRoutes; ++k) {
      const int e = ids[r * kRoutes + k];
      if (e >= e0 && e < e0 + ne) {
        const float w = weights[r * kRoutes + k];
        const auto *vp = reinterpret_cast<const sycl::float4 *>(values + (size_t(r) * kRoutes + k) * kLatent);
        sum += w * vp[j4];
      }
    }
    auto *op = reinterpret_cast<sycl::float4 *>(out + size_t(r) * out_stride + out_off);
    op[j4] = sum;
  });
}

// Fused MoE reduce + pack into S.part[rows, kMoeArN] (eliminates 28 k_pack_moe_part launches & S.reduced DRAM traffic!)
inline void k_ep_reduce_and_pack(sycl::queue &q, const int *ids, const float *weights, const float *values,
                                 const float *y_shexp, float *moe_part, int rows, int e0, int ne) {
  static_assert(kDim % 4 == 0 && kLatent % 4 == 0 && kMoeArN % 4 == 0 && kMoeArN >= kDim + kLatent);
  constexpr int kDim4 = kDim / 4;
  constexpr int kEnd4 = (kDim + kLatent) / 4;
  constexpr int kAr4 = kMoeArN / 4;
  const size_t total = size_t(rows) * kAr4;
  constexpr size_t kWg = 256;
  const size_t grid = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for(sycl::nd_range<1>(grid, kWg), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_linear_id();
    if (i >= total) return;
    const int r = static_cast<int>(i / kAr4), c4 = static_cast<int>(i % kAr4);
    auto *dst = reinterpret_cast<sycl::float4 *>(moe_part + size_t(r) * kMoeArN);
    if (c4 < kDim4) {
      const auto *sh = reinterpret_cast<const sycl::float4 *>(y_shexp + size_t(r) * kDim);
      dst[c4] = sh[c4];
    } else if (c4 < kEnd4) {
      const int j4 = c4 - kDim4;
      sycl::float4 sum(0.f);
      for (int k = 0; k < kRoutes; ++k) {
        const int e = ids[r * kRoutes + k];
        if (e >= e0 && e < e0 + ne) {
          const float w = weights[r * kRoutes + k];
          const auto *vp = reinterpret_cast<const sycl::float4 *>(values + (size_t(r) * kRoutes + k) * kLatent);
          sum += w * vp[j4];
        }
      }
      dst[c4] = sum;
    } else {
      dst[c4] = sycl::float4(0.f);
    }
  });
}

// ---------- Per-block & per-card runtime state ----------
struct TpBlock {
  int id = 0;
  bool is_dsa = false;
  bool has_ffn = false;
  bool is_moe = false;
  bool has_router_gemm = false;

  float *hc_attn_read = nullptr, *hc_attn_mix = nullptr, *hc_attn_write = nullptr;
  float *attn_norm = nullptr;
  float *hc_ffn_read = nullptr, *hc_ffn_mix = nullptr, *hc_ffn_write = nullptr;
  float *ffn_norm = nullptr;
  float *hc_moe_read = nullptr, *ffn_pre_exp_norm = nullptr, *ffn_routed_norm = nullptr;

  // Fused GDP weights & state (LH = 24 / C)
  MatW gdp_qkvg{};         // [4*LH*128 + 4*LH*64, 3072] INT8 (Q | K | V | Gate!)
  MatW attn_output{};      // [3072, LH*64] (GDP) or [3072, LH*256] (DSA) INT8
  MatW ssm_ab{};           // [4*LH (padded to 16), 3072] BF16 XMX (alpha | beta!)
  float *ssm_a = nullptr, *ssm_dt = nullptr, *ssm_norm = nullptr, *ssm_conv = nullptr;
  float *gdp_history = nullptr, *gdp_state = nullptr;
  float *gdp_hist_tape = nullptr, *gdp_state_tape = nullptr;

  // DSA weights & KV cache (LH = 16 / C)
  MatW attn_q{}, attn_kv{};
  MatW idx_q_b{}, idx_k{};
  float *idx_proj = nullptr;
  float *idx_q_norm_w = nullptr, *idx_q_norm_b = nullptr;
  float *idx_k_norm_w = nullptr, *idx_k_norm_b = nullptr;
  TpHalfKV half_kv{};
  TpPackedKV packed_kv{};
  TpInt4KV int4_kv{};
  sycl::half *index_keys = nullptr;
  uint8_t *index_keys_fp8 = nullptr;

  // Dense FFN or MoE
  MatW ffn_up{}, ffn_down{};
  MatW ffn_latent_down{}, ffn_latent_up{};
  float *router_f32 = nullptr, *exp_bias = nullptr;
  MatW router_hi{}, router_lo{};
  ExpertW exp_up{}, exp_down{};
};

constexpr int kBulkMaxLanes = 8;

struct CardState {
  int rank = 0;
  int C = 2;
  int ctx = 0;
  int batch = 512;
  int vpc = 0;
  int num_slots = 1;
  int dsa_tile = kDsaSeg;
  int max_head_rows = 16;
  arch::nemochonk::KvMode kv_mode = arch::nemochonk::KvMode::int8_v4;
  bool dense_a8 = true;
  bool dense_stream = true;
  int dense_min_items = 2048;
  sycl::queue *q = nullptr;
  arch::nemochonk::CardUploadSerializer uploader;
  uint8_t *upload_stage = nullptr;
  size_t upload_stage_bytes = 0;
  bool upload_stage_failed = false;
  std::vector<void *> owned;

  uint32_t *inbox = nullptr;
  uint32_t *hop1_inbox = nullptr;
  uint32_t *wire_err = nullptr;
  kernels::PairWire wire{};

  int32_t *pos_d = nullptr;
  int32_t *tree_parent_d = nullptr; // [16] parent row per verify node (-1 for root)
  uint32_t *tree_mask_d = nullptr;  // [16] ancestor bitmask per verify node
  bf16 *emb_d = nullptr;
  float *streams = nullptr;
  float *x = nullptr;
  bf16 *x_bf16 = nullptr;
  float *skip = nullptr;
  bf16 *skip_bf16 = nullptr;
  float *part = nullptr;
  bf16 *ar_out = nullptr;
  float *y_shexp = nullptr;
  float *reduced = nullptr;
  bf16 *red_bf16 = nullptr;
  float *routed = nullptr;
  float *ff_hid = nullptr;
  bf16 *ff_hid_bf16 = nullptr;
  int8_t *a8_codes = nullptr;
  float *a8_scales = nullptr;

  // Router & Expert scratch (exp_pre eliminated by fused epilogue!)
  float *r_logits = nullptr;
  bf16 *r_lo_a = nullptr;
  float *r_tmp1 = nullptr;
  float *r_tmp2 = nullptr;
  int *r_ids = nullptr;
  float *r_weights = nullptr;
  float *z = nullptr;
  int8_t *z_q8 = nullptr;
  float *z_sc = nullptr;
  int8_t *z_sorted_q8 = nullptr;
  float *z_sorted_sc = nullptr;
  int *exp_bins = nullptr;
  int *exp_routes = nullptr;
  bf16 *exp_hid = nullptr;
  float *exp_hid_sc = nullptr;
  float *exp_val = nullptr;

  // GDP scratch (row-major fused qkvg + packed XMX ssm_ab!)
  float *gdp_qkvg = nullptr;
  float *gdp_ab = nullptr;
  float *gdp_cout = nullptr;
  float *gdp_decay = nullptr;
  float *gdp_beta = nullptr;
  float *gdp_gram = nullptr;
  float *gdp_res = nullptr;
  bf16 *gdp_res_bf16 = nullptr;
  kernels::nemo_gdp::GdpXmxScratch gdp_xmx{};

  // DSA scratch
  float *dsa_q = nullptr;
  float *dsa_kv = nullptr;
  bf16 *dsa_res_bf16 = nullptr;
  float *dsa_partials = nullptr;
  float *dsa_idx_k = nullptr;
  bf16 *dsa_norm_bf16 = nullptr;
  float *dsa_idx_q = nullptr;
  float *dsa_hw = nullptr;
  uint32_t *dsa_ranks = nullptr;
  uint32_t *dsa_bm = nullptr;
  int32_t *dsa_sel = nullptr;

  // Head & output scratch
  float *hc_head_read = nullptr;
  float *output_norm = nullptr;
  MatW lm_head{};
  uint8_t *df_head_w4_codes = nullptr;
  sycl::half *df_head_w4_scales = nullptr;
  float *head_x_f32 = nullptr;
  bf16 *head_x_bf16 = nullptr;
  float *logits_d = nullptr;
  int *pick_scratch = nullptr;
  Winner *winners_d = nullptr;
  Winner *winners_host = nullptr; // Fabric host-pinned [max_head_rows]

  // Device LUTs for IQ2_XXS / IQ2_S / IQ3_S packs (~12.6 KB total)
  uint64_t *iq2xxs_grid_d = nullptr;
  uint64_t *iq2s_grid_d = nullptr;
  uint32_t *iq3s_grid_d = nullptr;
  uint8_t *iq_ksigns_d = nullptr;

  // Lazy-allocated capture buffers (0 bytes during normal serving)
  bf16 *cap_taps_d = nullptr;     // Card 0 only: [batch][5 * kDim]
  bf16 *cap_head_d = nullptr;     // All cards:   [batch][kDim]
  bf16 *df_read_d = nullptr;      // All cards:   [batch][kDim], a readout tap of the drafter
  CardTop1 *cap_top1_d = nullptr; // All cards:   [max_head_rows]

  // Separate ownership list for resizable verify tapes (freed cleanly on resize and in free_all)
  std::vector<void *> tape_owned;
  float **gdp_hist_ptrs_d = nullptr;
  float **gdp_state_ptrs_d = nullptr;
  float **gdp_hist_tape_ptrs_d = nullptr;
  float **gdp_state_tape_ptrs_d = nullptr;
  int gdp_layer_count = 0;

  // Optional DBlaze-2 / DFlash-2 prefill context wire + scratch (0 bytes when no drafter)
  static constexpr int kBulkMaxLanes = 8;
  // Bulk Copy-Engine INT8-g32 DMA AllReduce (v1.4.4: Hardware BCS immediate list, zero CCS contention!)
  uint8_t *bulk_send[2] = {nullptr, nullptr};
  uint8_t *bulk_recv[2] = {nullptr, nullptr};
  uint32_t *bulk_flags = nullptr;
  uint32_t *bulk_tab = nullptr;
  std::unique_ptr<sycl::queue> bulk_side;
  ze_command_list_handle_t bcs_list = nullptr;
  ze_event_pool_handle_t bcs_epool = nullptr;
  ze_event_handle_t bcs_mid_ev[2][kBulkMaxLanes]{};
  ze_event_handle_t bcs_done_ev[2][kBulkMaxLanes]{};
  sycl::event bulk_q_ev[2][kBulkMaxLanes]{};
  sycl::event bulk_ev_last{};
  bool bulk_have_last = false;

  uint32_t *df_pf_inbox = nullptr;
  uint32_t *df_pf_hop1_inbox = nullptr;
  kernels::PairRowsWire df_pf_wire{};
  float *df_ykv = nullptr;

  // Optional native MTP drafter block (EP-sharded across all C cards!)
  bool has_mtp = false;
  TpBlock mtp_blk{};
  float *mtp_enorm = nullptr;
  float *mtp_hnorm = nullptr;
  float *mtp_head_norm = nullptr;
  MatW mtp_eh_proj{};
  bf16 *mtp_concat_bf16 = nullptr;
  float *mtp_res = nullptr;
  float *mtp_rec = nullptr;
  float *mtp_hist = nullptr; // [num_slots + 1 + batch] * kDim

  std::array<TpBlock, 40> blocks;

  // Counting mode: alloc() adds up what it would take (in the driver's 64 KiB pages) and allocates nothing.
  bool count_only = false;
  size_t counted = 0;

  template <class T> T *alloc(size_t n) {
    if (n == 0)
      return nullptr;
    if (count_only) {
      counted += (n * sizeof(T) + 65535) / 65536 * 65536;
      return nullptr;
    }
    // Issue #108: serialize zeMemAllocDevice (VM_BIND) with copy-engine (bcs) uploads on the same card.
    return uploader.run_locked([&]() -> T * {
      auto *p = sycl::aligned_alloc_device<T>(4096, n, *q);
      if (!p)
        throw std::bad_alloc();
      owned.push_back(p);
      return p;
    });
  }

  uint8_t *ensure_upload_stage_locked(size_t want_bytes, size_t &out_bytes) {
    if (upload_stage) {
      out_bytes = upload_stage_bytes;
      return upload_stage;
    }
    out_bytes = 0;
    if (upload_stage_failed || !q || want_bytes == 0) return nullptr;
    for (size_t sz : {want_bytes, size_t{4ULL << 20}}) {
      try {
        upload_stage = sycl::malloc_host<uint8_t>(sz, *q);
      } catch (...) {
        upload_stage = nullptr;
      }
      if (upload_stage) {
        upload_stage_bytes = sz;
        out_bytes = sz;
        return upload_stage;
      }
    }
    upload_stage_failed = true;
    return nullptr;
  }

  void upload_bytes(void *dev_dst, const void *host_src, size_t nbytes) {
    if (nbytes == 0) return;
    uploader.upload_staged(
        dev_dst, host_src, nbytes, arch::nemochonk::CardUploadSerializer::kDefaultStageBytes,
        [this](size_t want, size_t &got) { return ensure_upload_stage_locked(want, got); },
        [this](void *d, const void *s, size_t len) { q->memcpy(d, s, len).wait_and_throw(); });
  }

  void upload_bytes_2(void *d1, const void *s1, size_t n1, void *d2, const void *s2, size_t n2) {
    uploader.run_locked([&]() {
      constexpr size_t kCap = arch::nemochonk::CardUploadSerializer::kDefaultStageBytes;
      auto ens = [this](size_t want, size_t &got) { return ensure_upload_stage_locked(want, got); };
      auto cp = [this](void *d, const void *s, size_t len) { q->memcpy(d, s, len).wait_and_throw(); };
      uploader.upload_staged_locked(d1, s1, n1, kCap, ens, cp);
      uploader.upload_staged_locked(d2, s2, n2, kCap, ens, cp);
    });
  }

  void release_upload_stage() {
    if (!q) return;
    uploader.run_locked([&]() {
      if (upload_stage) {
        sycl::free(upload_stage, *q);
        upload_stage = nullptr;
        upload_stage_bytes = 0;
      }
    });
  }

  void free_tapes() {
    if (!q) return;
    try { q->wait(); } catch (...) {}
    for (void *p : tape_owned)
      sycl::free(p, *q);
    tape_owned.clear();
    gdp_hist_ptrs_d = nullptr;
    gdp_state_ptrs_d = nullptr;
    gdp_hist_tape_ptrs_d = nullptr;
    gdp_state_tape_ptrs_d = nullptr;
    gdp_layer_count = 0;
    for (auto &b : blocks) {
      b.gdp_hist_tape = nullptr;
      b.gdp_state_tape = nullptr;
    }
  }

  void free_all() {
    if (!q)
      return;
    q->wait();
    release_upload_stage();
    free_tapes();
    for (void *p : owned)
      sycl::free(p, *q);
    owned.clear();
  }
};

// ---------- Host weight slicing & packing helpers ----------
void pack_and_upload_mat(CardState &cs, const uint16_t *src_bf16, int n, int k, bool quant_i8, MatW &out) {
  out.n = n;
  out.k = k;
  out.np = (n % 16 == 0) ? n : ((n + 15) / 16) * 16;
  out.bf16_t = true;
  const bool use_i8 = quant_i8 && (n % 16 == 0) && (k % 128 == 0);
  out.i8 = use_i8;
  if (use_i8) {
    std::vector<int8_t> raw(static_cast<size_t>(n) * k);
    std::vector<float> scales(static_cast<size_t>(n));
    for (int r = 0; r < n; ++r) {
      const uint16_t *row = src_bf16 + size_t(r) * k;
      float mx = 0.f;
      for (int j = 0; j < k; ++j)
        mx = std::max(mx, std::fabs(kernels::bf16_value(row[j])));
      const float sc = mx > 0.f ? mx / 127.f : 0.f;
      const float inv = sc > 0.f ? 127.f / mx : 0.f;
      scales[static_cast<size_t>(r)] = sc;
      int8_t *dst = raw.data() + size_t(r) * k;
      for (int j = 0; j < k; ++j) {
        const float qv = std::nearbyint(kernels::bf16_value(row[j]) * inv);
        dst[j] = static_cast<int8_t>(std::clamp(qv, -127.f, 127.f));
      }
    }
    std::vector<int8_t> packed(static_cast<size_t>(n) * k);
    kernels::pack_dense_i8(raw.data(), n, k, packed.data());
    out.data = cs.alloc<int8_t>(packed.size());
    out.scale = cs.alloc<float>(scales.size());
    cs.upload_bytes_2(out.data, packed.data(), packed.size(), out.scale, scales.data(), scales.size() * sizeof(float));
  } else {
    std::vector<uint16_t> padded(static_cast<size_t>(out.np) * k, 0);
    std::memcpy(padded.data(), src_bf16, size_t(n) * k * sizeof(uint16_t));
    std::vector<uint16_t> packed(padded.size());
    kernels::pack_dense_bf16(padded.data(), out.np, k, packed.data());
    out.data = cs.alloc<uint16_t>(packed.size());
    cs.upload_bytes(out.data, packed.data(), packed.size() * sizeof(uint16_t));
  }
}

void slice_col_bf16(const uint16_t *src, int n, int full_k, int k0, int lk, std::vector<uint16_t> &dst) {
  dst.resize(static_cast<size_t>(n) * lk);
  for (int r = 0; r < n; ++r)
    std::memcpy(dst.data() + size_t(r) * lk, src + size_t(r) * full_k + k0, size_t(lk) * sizeof(uint16_t));
}

void slice_update_major_bf16(const uint16_t *src, int updates, int full_heads, int head_dim, int k, int h0, int lh,
                             uint16_t *dst) {
  const size_t full_u_rows = size_t(full_heads) * head_dim;
  const size_t loc_u_rows = size_t(lh) * head_dim;
  for (int u = 0; u < updates; ++u) {
    const uint16_t *s = src + (size_t(u) * full_u_rows + size_t(h0) * head_dim) * k;
    uint16_t *d = dst + size_t(u) * loc_u_rows * k;
    std::memcpy(d, s, loc_u_rows * k * sizeof(uint16_t));
  }
}

void load_ep_experts_i4(std::deque<CardState> &cards, int block_id, bool is_up, const std::string &file,
                        const std::string &hash) {
  const int C = static_cast<int>(cards.size());
  const int ne = kExperts / C;
  const int n = is_up ? kExpHidden : kLatent;
  const int k = is_up ? kLatent : kExpHidden;
  constexpr int batch = 8;
  static_assert((kExperts / 4) % batch == 0);

  std::ifstream f(file, std::ios::binary);
  ensure(bool(f), "cannot open " + file);
  ensure(hash.size() == 64, "bad sha256 for " + file);
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> md(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  ensure(md && EVP_DigestInit_ex(md.get(), EVP_sha256(), nullptr) == 1, "sha256 init failed");

  for (int c = 0; c < C; ++c) {
    auto &ew = is_up ? cards[static_cast<size_t>(c)].blocks[static_cast<size_t>(block_id)].exp_up
                     : cards[static_cast<size_t>(c)].blocks[static_cast<size_t>(block_id)].exp_down;
    ew.mxfp4 = false;
    ew.codes = cards[static_cast<size_t>(c)].alloc<uint8_t>(size_t(ne) * kW4Codes);
    ew.scales_f16 = cards[static_cast<size_t>(c)].alloc<sycl::half>(size_t(ne) * kW4Scales);
  }

  std::vector<uint8_t> raw(batch * kW4ExpertBytes), codes(batch * kW4Codes);
  std::vector<uint16_t> scales(batch * kW4Scales);
  std::vector<uint32_t> words(kW4Codes / 4);

  for (int base = 0; base < kExperts; base += batch) {
    ensure(bool(f.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(raw.size()))),
           "truncated " + file);
    ensure(EVP_DigestUpdate(md.get(), raw.data(), raw.size()) == 1, "sha256 update failed");
    const int owner = base / ne;
    const int local_base = base % ne;
    for (int i = 0; i < batch; ++i) {
      for (int row = 0; row < n; ++row) {
        for (int g = 0; g < k / kW4Group; ++g) {
          const uint8_t *p = raw.data() + i * kW4ExpertBytes + (size_t(row) * (k / kW4Group) + g) * kW4Record;
          std::memcpy(&scales[size_t(i) * kW4Scales + size_t(g) * n + row], p, 2);
          for (int j = 0; j < kW4Group / 8; ++j) {
            uint32_t v;
            std::memcpy(&v, p + 2 + 4 * j, 4);
            words[size_t(row) * (k / 8) + size_t(g) * (kW4Group / 8) + j] = v ^ 0x88888888u;
          }
        }
      }
      kernels::pack_w4_ct_rows(words.data(), n, k, 0, n, codes.data() + size_t(i) * kW4Codes);
    }
    auto &cs = cards[static_cast<size_t>(owner)];
    auto &ew = is_up ? cs.blocks[static_cast<size_t>(block_id)].exp_up : cs.blocks[static_cast<size_t>(block_id)].exp_down;
    cs.upload_bytes_2(ew.codes + size_t(local_base) * kW4Codes, codes.data(), codes.size(),
                      ew.scales_f16 + size_t(local_base) * kW4Scales, scales.data(), scales.size() * 2);
  }
  std::array<uint8_t, 32> digest{};
  unsigned dlen = 0;
  ensure(f.peek() == EOF && !f.bad(), "trailing bytes in " + file);
  ensure(EVP_DigestFinal_ex(md.get(), digest.data(), &dlen) == 1 && dlen == 32, "sha256 final failed");
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned i = 0; i < 32; ++i)
    ensure(hex[digest[i] >> 4] == hash[2 * i] && hex[digest[i] & 15] == hash[2 * i + 1], "sha256 mismatch: " + file);
}

void load_ep_experts_mxfp4(std::deque<CardState> &cards, int block_id, bool is_up, const uint8_t *gguf_stack) {
  const int C = static_cast<int>(cards.size());
  const int ne = kExperts / C;
  const int n = is_up ? kExpHidden : kLatent;
  const int k = is_up ? kLatent : kExpHidden;
  constexpr int batch = 8;

  for (int c = 0; c < C; ++c) {
    auto &ew = is_up ? cards[static_cast<size_t>(c)].blocks[static_cast<size_t>(block_id)].exp_up
                     : cards[static_cast<size_t>(c)].blocks[static_cast<size_t>(block_id)].exp_down;
    ew.mxfp4 = true;
    ew.codes = cards[static_cast<size_t>(c)].alloc<uint8_t>(size_t(ne) * kW4Codes);
    ew.scales_u8 = cards[static_cast<size_t>(c)].alloc<uint8_t>(size_t(ne) * kXf4Scales);
  }

  std::vector<uint8_t> codes(batch * kW4Codes), scales(batch * kXf4Scales);
  std::vector<uint32_t> words(kW4Codes / 4);

  for (int base = 0; base < kExperts; base += batch) {
    const int owner = base / ne;
    const int local_base = base % ne;
    for (int i = 0; i < batch; ++i) {
      const uint8_t *ebase = gguf_stack + size_t(base + i) * kXf4GgufExpertBytes;
      for (int row = 0; row < n; ++row) {
        const uint8_t *rptr = ebase + size_t(row) * (k / 32) * 17;
        for (int blk = 0; blk < k / 32; ++blk) {
          const uint8_t *p = rptr + blk * 17;
          scales[size_t(i) * kXf4Scales + size_t(blk) * n + row] = p[0];
          uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
          for (int j = 0; j < 8; ++j) {
            w0 |= uint32_t(p[1 + j] & 15u) << (4 * j);
            w1 |= uint32_t(p[1 + 8 + j] & 15u) << (4 * j);
            w2 |= uint32_t(p[1 + j] >> 4) << (4 * j);
            w3 |= uint32_t(p[1 + 8 + j] >> 4) << (4 * j);
          }
          uint32_t *dst = words.data() + size_t(row) * (k / 8) + size_t(blk) * 4;
          dst[0] = w0;
          dst[1] = w1;
          dst[2] = w2;
          dst[3] = w3;
        }
      }
      kernels::pack_w4_ct_rows(words.data(), n, k, 0, n, codes.data() + size_t(i) * kW4Codes);
    }
    auto &cs = cards[static_cast<size_t>(owner)];
    auto &ew = is_up ? cs.blocks[static_cast<size_t>(block_id)].exp_up : cs.blocks[static_cast<size_t>(block_id)].exp_down;
    cs.upload_bytes_2(ew.codes + size_t(local_base) * kW4Codes, codes.data(), codes.size(),
                      ew.scales_u8 + size_t(local_base) * kXf4Scales, scales.data(), scales.size());
  }
}


void k_mtp_project_concat_bf16(sycl::queue &q, const bf16 *emb, const float *h_in, const float *enorm,
                               const float *hnorm, bf16 *concat_bf16, int rows) {
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * 256, 256), [=](sycl::nd_item<1> it) {
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int r = static_cast<int>(it.get_group_linear_id());
    const auto g = it.get_group();
    float sse = 0.f, ssh = 0.f;
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = tid + t * 256;
      const float ev = float(emb[size_t(r) * kDim + j]);
      const float hv = h_in[size_t(r) * kDim + j];
      sse += ev * ev;
      ssh += hv * hv;
    }
    const float inve = sycl::rsqrt(sycl::reduce_over_group(g, sse, sycl::plus<float>()) / float(kDim) + kEps);
    const float invh = sycl::rsqrt(sycl::reduce_over_group(g, ssh, sycl::plus<float>()) / float(kDim) + kEps);
    bf16 *dst = concat_bf16 + size_t(r) * (2 * kDim);
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = tid + t * 256;
      dst[j] = bf16(float(emb[size_t(r) * kDim + j]) * inve * enorm[j]);
      dst[kDim + j] = bf16(h_in[size_t(r) * kDim + j] * invh * hnorm[j]);
    }
  });
}

void k_rms_f32_to_f32_bf16(sycl::queue &q, const float *x, const float *w, float *out_f32, bf16 *out_bf16, int rows) {
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * 256, 256), [=](sycl::nd_item<1> it) {
    const int tid = static_cast<int>(it.get_local_linear_id());
    const int r = static_cast<int>(it.get_group_linear_id());
    const size_t off = size_t(r) * kDim;
    float ss = 0.f;
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = tid + t * 256;
      const float v = x[off + j];
      ss += v * v;
    }
    const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / float(kDim) + kEps);
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = tid + t * 256;
      const float v = x[off + j] * inv * w[j];
      if (out_f32) out_f32[off + j] = v;
      if (out_bf16) out_bf16[off + j] = bf16(v);
    }
  });
}

void k_add_bf16_inplace(sycl::queue &q, float *dst, const bf16 *add, size_t n) {
  q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { dst[i] += float(add[i]); });
}

void k_add_bf16_and_f32_inplace(sycl::queue &q, float *dst, const bf16 *a, const float *b, int rows) {
  q.parallel_for(sycl::range<1>(size_t(rows) * kDim), [=](sycl::id<1> idx) {
    const int i = static_cast<int>(idx[0]);
    const int r = i / kDim, c = i % kDim;
    dst[i] += float(a[size_t(r) * kMoeArN + c]) + b[i];
  });
}

// ---------- Lever 1 (v1.4.4): Bulk Copy-Engine INT8-g32 DMA AllReduce (TP2 prefill, bit-exact to wire_i8) ----------
constexpr int kBulkMaxRows = 4096;
// kBulkMaxLanes defined above CardState
constexpr int kBulkActiveMoeN = kDim + kLatent; // 3840 (multiple of 256, skips 256 dead pad cols in kMoeArN=4096!)
inline constexpr size_t bulk_i8_row_bytes(int n_act) { return static_cast<size_t>(n_act) + static_cast<size_t>(n_act / 32) * 2u; }

struct NemoBulkArQuantK;
struct NemoBulkArWaitK;
struct NemoBulkArDeqSumK;

sycl::event k_bulk_ar_quant(sycl::queue &q, const float *part, int rows, int stride, int n_act, uint8_t *blob,
                            const sycl::event *dep) {
  const int ng = n_act / 256;
  const size_t row_b = bulk_i8_row_bytes(n_act);
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(ng);
  constexpr size_t kWg = 64;
  const size_t global = ((total + kWg - 1) / kWg) * kWg;
  return q.submit([&](sycl::handler &h) {
    if (dep)
      h.depends_on(*dep);
    h.parallel_for<NemoBulkArQuantK>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const size_t idx = it.get_global_id(0);
      if (idx >= total)
        return;
      const size_t row = idx / static_cast<size_t>(ng);
      const int g = static_cast<int>(idx % static_cast<size_t>(ng));
      const float *src = part + row * static_cast<size_t>(stride) + static_cast<size_t>(g) * 256u;
      uint8_t *rb = blob + row * row_b;
      esimd::simd<uint8_t, 256> codes256;
      esimd::simd<bf16, 8> scales_b;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        esimd::simd<float, 64> v64 = esimd::block_load<float, 64>(src + p * 64);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int b = p * 2 + sub;
          const esimd::simd<float, 32> v = v64.template select<32, 1>(sub * 32);
          const esimd::simd<float, 8> s8(esimd::hmax<float>(esimd::abs(v)) * (1.f / 127.f));
          const esimd::simd<bf16, 8> sb = s8;
          const esimd::simd<float, 8> sf = sb;
          const float sc = sf[0] > 0.f ? static_cast<float>(sf[0]) : 1.f;
          esimd::simd<float, 32> c = esimd::rnde<float, 32>(v * (1.f / sc));
          c = esimd::min<float, 32>(esimd::max<float, 32>(c, esimd::simd<float, 32>(-127.f)),
                                    esimd::simd<float, 32>(127.f));
          codes256.template select<32, 1>(b * 32) = esimd::convert<uint8_t>(esimd::convert<int>(c) + 127);
          scales_b[b] = static_cast<bf16>(sc);
        }
      }
      esimd::block_store<uint8_t, 256>(rb + static_cast<size_t>(g) * 256u, codes256);
      esimd::block_store<bf16, 8>(reinterpret_cast<bf16 *>(rb + static_cast<size_t>(n_act) + static_cast<size_t>(g) * 16u),
                                  scales_b);
    });
  });
}

sycl::event k_bulk_ar_wait(sycl::queue &q, uint32_t *flag, uint32_t expect, uint32_t *error) {
  return q.single_task<NemoBulkArWaitK>([=]() {
    if (*error != 0)
      return;
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        a(*flag);
    uint64_t spins = 0;
    while (a.load() != expect) {
      if (++spins > (1ull << 26)) {
        *error = 0x7fff0002u;
        return;
      }
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
  });
}

sycl::event k_bulk_ar_deq_sum(sycl::queue &q, const uint8_t *own, const uint8_t *peer, int rows, int stride, int n_act,
                              bf16 *out, int dst_col_off = 0) {
  const int ng = n_act / 256;
  const size_t row_b = bulk_i8_row_bytes(n_act);
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(ng);
  constexpr size_t kWg = 64;
  const size_t global = ((total + kWg - 1) / kWg) * kWg;
  return q.parallel_for<NemoBulkArDeqSumK>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t idx = it.get_global_id(0);
    if (idx >= total)
      return;
    const size_t row = idx / static_cast<size_t>(ng);
    const int g = static_cast<int>(idx % static_cast<size_t>(ng));
    const uint8_t *ro = own + row * row_b;
    const uint8_t *rp = peer + row * row_b;
    const esimd::simd<bf16, 8> so_b =
        esimd::block_load<bf16, 8>(reinterpret_cast<const bf16 *>(ro + static_cast<size_t>(n_act) + static_cast<size_t>(g) * 16u));
    const esimd::simd<bf16, 8> sp_b =
        esimd::block_load<bf16, 8>(reinterpret_cast<const bf16 *>(rp + static_cast<size_t>(n_act) + static_cast<size_t>(g) * 16u));
    esimd::simd<uint8_t, 256> co256 = esimd::block_load<uint8_t, 256>(ro + static_cast<size_t>(g) * 256u);
    esimd::simd<uint8_t, 256> cp256 = esimd::block_load<uint8_t, 256>(rp + static_cast<size_t>(g) * 256u);
    bf16 *dst = out + row * static_cast<size_t>(stride) + static_cast<size_t>(dst_col_off) + static_cast<size_t>(g) * 256u;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      esimd::simd<bf16, 128> ob128;
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int b = half * 4 + sub;
        const esimd::simd<uint8_t, 32> co = co256.template select<32, 1>(b * 32);
        const esimd::simd<uint8_t, 32> cp = cp256.template select<32, 1>(b * 32);
        const esimd::simd<float, 32> fo = esimd::convert<float>(esimd::convert<int>(co) - 127) * static_cast<float>(so_b[b]);
        const esimd::simd<float, 32> fp = esimd::convert<float>(esimd::convert<int>(cp) - 127) * static_cast<float>(sp_b[b]);
        ob128.template select<32, 1>(sub * 32) = esimd::simd<bf16, 32>(fo + fp);
      }
      esimd::block_store<bf16, 128>(dst + static_cast<size_t>(half) * 128u, ob128);
    }
  });
}

// Zero-cast dense matmul dispatch (all callers supply bf16 input directly!)
void run_mat_bf16(CardState &cs, const MatW &w, const bf16 *a, float *y, int rows, bool prefill,
                  bool allow_stream = true) {
  auto &q = *cs.q;
  kernels::DenseWeights dw{w.data, w.scale, w.i8 ? kernels::DenseKind::i8 : kernels::DenseKind::bf16, w.np, w.k};
  static const bool pf_bf16 = env_flag("XEN_NEMO_PF_BF16", true);
  if (prefill && rows > 4 && w.k % 32 == 0 && w.np % 16 == 0 && (w.i8 || pf_bf16)) {
    if (cs.dense_a8 && w.i8) {
      const kernels::PfA8 a8{cs.a8_codes, cs.a8_scales};
      kernels::pf_dense(q, rows, dw, a, w.k, {y, nullptr, w.np}, &a8);
    } else {
      kernels::pf_dense(q, rows, dw, a, w.k, {y, nullptr, w.np}, nullptr);
    }
  } else if (rows > kernels::kMaxShape) {
    for (int r0 = 0; r0 < rows; r0 += 1024) {
      const int chunk = std::min(1024, rows - r0);
      kernels::dense_prompt_gemm(q, chunk, a + size_t(r0) * w.k, dw, y + size_t(r0) * w.np);
    }
  } else {
    int ks = 0;
    if (!prefill && rows <= 8) {
      if (allow_stream && cs.dense_stream)
        dw.l2 = kernels::DenseL2::stream;
      if (cs.dense_min_items > 0) {
        const int tiles = w.np / 16;
        const int groups = std::max(1, w.k / 128);
        const int max_ks = std::min(16, cs.dense_min_items >= 4096 ? groups : std::max(1, groups / 2));
        ks = 1;
        while (ks * 2 <= max_ks && tiles * ks < cs.dense_min_items)
          ks *= 2;
      }
    }
    kernels::dense_gemm(q, rows, a, dw, y, ks);
  }
}

void run_mat_bf16_sqrelu(CardState &cs, const MatW &w, const bf16 *a, bf16 *y_bf16, int rows) {
  auto &q = *cs.q;
  kernels::DenseWeights dw{w.data, w.scale, w.i8 ? kernels::DenseKind::i8 : kernels::DenseKind::bf16, w.np, w.k};
  int ks = 0;
  if (cs.dense_stream)
    dw.l2 = kernels::DenseL2::stream;
  if (cs.dense_min_items > 0) {
    const int tiles = w.np / 16;
    const int groups = std::max(1, w.k / 128);
    const int max_ks = std::min(16, cs.dense_min_items >= 4096 ? groups : std::max(1, groups / 2));
    ks = 1;
    while (ks * 2 <= max_ks && tiles * ks < cs.dense_min_items)
      ks *= 2;
  }
  kernels::dense_gemm_sqrelu_bf16(q, rows, a, dw, y_bf16, ks);
}

// ---------- Main Unified TP2/EP2 & TP4/EP4 Master v1.4.3 StepModel ----------
class TpModel final : public TpStepModel {
  using StepExec =
      sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  struct GraphEntry {
    std::vector<StepExec> exec_l0;
    std::vector<StepExec> exec;
    uint32_t par_delta = 0;
  };
  using GraphKey = std::tuple<int, int, int, int, uint32_t, size_t>;  // the last: the slot's KV base, recorded into the graph
  // Multi-slot verify SYCL graph key: (slot_rows_sig, sparse_mask, idx_bucket, (graft_on<<2)|(need_tape<<1)|(parity&1))
  using MultiGraphKey = std::tuple<uint64_t, uint8_t, int, uint8_t, std::array<size_t, arch::nemochonk::kMaxSlots>>;  // + the KV bases

  // The recurrent state at a position. The KV rows below it stay in the slot: the engine frees a snapshot before anything
  // writes or releases them (core/batch_engine.hpp, snap_restore / snap_fork), so a copy would only cost host RAM and time.
  struct Snapshot {
    bool live = false;
    int pos = 0;
    std::vector<std::vector<float>> card_gdp; // [C][32 * (3*ch + v_w*kGdpKey)]
    std::vector<float> mtp_hist;              // [kDim] if has_mtp_
    std::vector<std::vector<uint8_t>> dflash_ring; // [C] optional DFlash context ring
  };

  struct SpillEntry {
    uint64_t key = 0;
    size_t bytes = 0;
    int pos = 0;
    std::vector<uint8_t> ram; // populated in RAM mode
    std::string path;         // populated in NVMe mode
  };

  int C_ = 2;
  int ctx_ = 0;
  int num_slots_ = 1;
  int dsa_tile_ = kDsaSeg;
  int batch_ = 512;
  int chunk_ = 4096;
  int vpc_ = 0;
  int max_head_rows_ = 16;
  arch::nemochonk::KvMode kv_mode_ = arch::nemochonk::KvMode::int8_v4;
  bool is_pack_ = false;
  bool graphs_on_ = false;
  bool graphs_logged_ = false;
  bool use_mxfp4_ = false;
  bool mxfp4_fallback_ = true;
  bool router_bf16_ = false;
  int ram_tape_mode_ = 0;
  bool prof_ = false;
  bool dec_prof_ = false;
  bool in_graph_ = false;
  bool wire_i8_ = true;
  bool wire_bf16_ = true;
  bool bulk_ar_on_ = false;
  bool bulk_bcs_on_ = false;
  bool overlap_ar_on_ = false;
  int bulk_max_rows_ = 0;
  int bulk_lanes_ = 4;
  uint32_t bulk_use_ = 0;
  bool expert_a8_ = true;
  bool copy_lookup_ = false;
  int copy_max_rows_ = 16;
  bool gpu_sample_on_ = true;
  bool dsa_xmx_ = true;
  bool gdp_xmx_ = true;
  bool iq_xmx_on_ = true;
  bool dflash_head_w4_ = false;
  int ep_decode_max_rows_ = 4;
  bool ep_verify_small_ = true;
  int ep_verify_min_rows_ = 2;
  bool has_mtp_ = false;
  int depth_ = 0;
  double draft_time_ = 0.0;
  std::atomic<int> mxfp4_tensors_{0};
  std::atomic<int> i4_tensors_{0};
  std::atomic<int> iq_tensors_{0};
  std::atomic<int> iq2xxs_tensors_{0};
  std::atomic<int> iq2s_tensors_{0};
  std::atomic<int> iq3s_tensors_{0};
  bool is_iq_pack_ = false;
  bool is_mixed_pack_ = false;

  struct ProfAccum {
    int steps = 0;
    int tokens = 0;
    double emb = 0;
    double dsa_proj = 0, dsa_kv = 0, dsa_idx_q = 0, dsa_idx_scores = 0, dsa_sdpa = 0, dsa_out = 0;
    double gdp_proj = 0, gdp_kern = 0, gdp_out = 0;
    double ar_attn = 0, streams = 0;
    double dense_ffn = 0;
    double moe_router = 0, moe_lat_dn = 0, moe_bin = 0, moe_exp_up = 0, moe_exp_dn = 0, moe_shared = 0, moe_red_pack = 0;
    double ar_ffn = 0, lat_up = 0, head = 0;
  } prof_acc_{};

  void prof_sync_all() {
    for (int c = 0; c < C_; ++c)
      cs_[static_cast<size_t>(c)].q->wait_and_throw();
  }
  static double prof_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  void prof_reset() { prof_acc_ = ProfAccum{}; }
  void prof_print(const char *tag, int total_tokens) {
    const auto &p = prof_acc_;
    const double dsa_tot = p.dsa_proj + p.dsa_kv + p.dsa_idx_q + p.dsa_idx_scores + p.dsa_sdpa + p.dsa_out;
    const double gdp_tot = p.gdp_proj + p.gdp_kern + p.gdp_out;
    const double moe_tot = p.moe_router + p.moe_lat_dn + p.moe_bin + p.moe_exp_up + p.moe_exp_dn + p.moe_shared + p.moe_red_pack + p.lat_up;
    const double ar_tot = p.ar_attn + p.ar_ffn;
    const double sum = p.emb + dsa_tot + gdp_tot + ar_tot + p.streams + p.dense_ffn + moe_tot + p.head;
    auto pct = [&](double v) { return sum > 0.0 ? 100.0 * v / sum : 0.0; };
    fprintf(stderr,
            "[NEMO_PROF %s] tokens=%d chunks=%d batch=%d total=%.2fms (%.1f tok/s)\n"
            "  emb=%.2fms (%.1f%%) streams=%.2fms (%.1f%%) dense_ffn(4L)=%.2fms (%.1f%%)\n"
            "  GDP(32L)=%.2fms (%.1f%%) [proj=%.2f kern=%.2f out=%.2f]\n"
            "  DSA(8L)=%.2fms (%.1f%%) [qkv=%.2f kv_idxk=%.2f idx_q=%.2f idx_score_sel=%.2f sdpa=%.2f out=%.2f]\n"
            "  MoE(28L)=%.2fms (%.1f%%) [router=%.2f lat_dn=%.2f bin=%.2f exp_up=%.2f exp_dn=%.2f shared=%.2f red_pack=%.2f lat_up=%.2f]\n"
            "  AllReduce(72)=%.2fms (%.1f%%) [ar_attn(40)=%.2f ar_ffn(32)=%.2f]\n",
            tag, total_tokens, p.steps, batch_, sum, sum > 0.0 ? total_tokens * 1000.0 / sum : 0.0,
            p.emb, pct(p.emb), p.streams, pct(p.streams), p.dense_ffn, pct(p.dense_ffn),
            gdp_tot, pct(gdp_tot), p.gdp_proj, p.gdp_kern, p.gdp_out,
            dsa_tot, pct(dsa_tot), p.dsa_proj, p.dsa_kv, p.dsa_idx_q, p.dsa_idx_scores, p.dsa_sdpa, p.dsa_out,
            moe_tot, pct(moe_tot), p.moe_router, p.moe_lat_dn, p.moe_bin, p.moe_exp_up, p.moe_exp_dn, p.moe_shared, p.moe_red_pack, p.lat_up,
            ar_tot, pct(ar_tot), p.ar_attn, p.ar_ffn);
    fflush(stderr);
  }

  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<MappedFile> base_;
  std::vector<uint16_t> emb_table_owned_;
  const uint16_t *emb_table_ = nullptr;
  const arch::nemochonk::PixtralVisionStore *vision_store_ = nullptr;
  engram_graft::GraftLayer *engram_graft_ = nullptr;
  uint16_t *emb_host_pinned_ = nullptr; // Fabric host-pinned [batch_][kDim]
  int32_t *pos_host_pinned_ = nullptr;  // Fabric host-pinned [4]
  std::deque<CardState> cs_;
  std::unique_ptr<arch::HeadCands> cands_;
  std::unique_ptr<sycl::queue> vision_q_;
  TpGpuSampler gpu_sampler_;

  // Multi-slot + verify state
  std::vector<int> slot_pos_;
  KvPool pool_;  // off: every slot owns ctx_ tokens
  int pending_slot_ = -1;
  int pending_row_ = -1;
  int last_rows_ = 0;
  bool logits_ready_ = false;
  int winners_ready_rows_ = 0;
  int cached_picks_rows_ = 0;
  std::array<int32_t, GpuSampler::kMaxRows> cached_picks_{};
  std::array<float, GpuSampler::kMaxRows> cached_rmax_{};
  int verifying_ = 0;
  int verify_slot_ = 0;
  bool verify_multi_ = false;
  std::vector<int> verify_slots_;
  std::vector<int> verify_seg_row0_;
  std::vector<int> verify_seg_rows_;
  int verify_tape_rows_ = 0;
  int multi_draft_cap_ = arch::nemochonk::kMaxMultiVerifyRows;
  bool verify_used_host_tape_ = false;
  std::vector<int32_t> verify_inputs_;
  std::vector<std::vector<float>> copy_snap_gdp_; // [C] host backup for rows > verify_tape_rows_ verify
  std::vector<std::vector<float>> copy_snap_mtp_hist_;

  // Teacher-forcing hidden-state capture (target_layer_ids = [4, 12, 20, 28, 36])
  static constexpr std::array<int, 5> kDefaultTapLayers = {4, 12, 20, 28, 36};
  std::array<int, 40> cap_tap_of_{};
  bool cap_on_ = false;
  int cap_rows_ = 0;

  // Optional 5-layer dense DBlaze-2 / DFlash-2 drafter
  std::unique_ptr<arch::DFlash> dflash_;
  bf16 *emb_pinned_ = nullptr; // Fabric host-pinned [kVocab][kDim] shared across all cards (0 GiB VRAM)
  std::array<int, 40> dflash_feat_of_{};
  std::array<int, 40> dflash_read_of_{};  // readout taps: the feature taken after block i (= the input of block i + 1)
  std::vector<arch::DFlash::Lend> df_lend_;
  int dflash_depth_ = 0;
  bool dflash_tree_on_ = false;
  std::vector<std::vector<int>> tree_parents_;
  bool verify_is_tree_ = false;
  std::array<int32_t, kMaxTreeVerifyRows> tree_parent_h_{};
  std::array<uint32_t, kMaxTreeVerifyRows> tree_mask_h_{};
  std::array<int, kMaxTreeVerifyRows> tree_depth_h_{};
  uint32_t dflash_pf_par_ = 0;
  double dflash_ms_total_ = 0.0;
  int dflash_passes_ = 0;
  uint32_t parity_ = 0;
  std::map<GraphKey, GraphEntry> graphs_;
  std::map<MultiGraphKey, GraphEntry> multi_graphs_;
  bool multi_graphs_on_ = true;
  std::vector<Snapshot> snaps_;

  // Tier-2 RAM / NVMe spill state
  bool spill_on_ = false;
  bool spill_ram_on_ = false;
  std::string spill_dir_;
  std::string model_dir_; // names the pack in spill_tag_ (PR #82)
  std::string engram_graft_sha256_;
  float engram_graft_alpha_ = 1.0f;
  float engram_graft_tau_ = 0.0f;
  uint64_t spill_cap_ = 0;
  uint64_t spill_used_ = 0;
  uint64_t spill_evict_ = 0;
  uint64_t spill_next_key_ = 1;
  uint64_t spill_tag_ = 0x4E454D4F54503031ull;
  std::list<uint64_t> spill_lru_;
  std::unordered_map<uint64_t, std::pair<SpillEntry, std::list<uint64_t>::iterator>> spill_map_;

  // ---------- Sizing helpers ----------
  size_t gdp_ch_per_card() const {
    const int lh = kGdpHeadsTotal / C_;
    return size_t(lh) * (4 * kGdpKey + 3 * kGdpVal);
  }
  size_t gdp_hist_floats_per_card() const { return 3 * gdp_ch_per_card(); }
  size_t gdp_state_floats_per_card() const { return size_t(kGdpHeadsTotal / C_) * kGdpVal * kGdpKey; }
  size_t gdp_snap_floats_per_card() const { return 32 * (gdp_hist_floats_per_card() + gdp_state_floats_per_card()); }

  size_t kv_bytes_per_layer_per_tok() const {
    if (kv_mode_ == arch::nemochonk::KvMode::int4)
      return 128 + 128 + 4 * sizeof(bf16) + 4 * sizeof(bf16) + kIdxDim; // 400 B (K4+V4+ks+vs+FP8 idx)
    if (kv_mode_ == arch::nemochonk::KvMode::int8_v4)
      return kDsaDim + 128 + sizeof(float) + 8 * sizeof(bf16) + kIdxDim * sizeof(sycl::half); // 660 B
    return kDsaDim * sizeof(sycl::half) * 2 + kIdxDim * sizeof(sycl::half); // 1280 B
  }

  float *mtp_slot_hist(CardState &S, int slot) const { return S.mtp_hist + size_t(slot) * kDim; }
  float *mtp_work_prev(CardState &S) const { return S.mtp_hist + size_t(num_slots_) * kDim; }
  float *mtp_work_cur(CardState &S) const { return S.mtp_hist + size_t(num_slots_ + 1) * kDim; }

  void stage_tokens_host(const int32_t *tokens, int rows) {
    ensure(rows >= 0 && rows <= batch_, "stage_tokens_host rows exceed batch_");
    for (int i = 0; i < rows; ++i) {
      const int32_t tok = tokens[i];
      if (tok >= kVocab && vision_store_) {
        std::memcpy(emb_host_pinned_ + size_t(i) * kDim, vision_store_->row_ptr(tok - kVocab), kDim * sizeof(uint16_t));
      } else {
        ensure(unsigned(tok) < unsigned(kVocab), "token outside vocab");
        std::memcpy(emb_host_pinned_ + size_t(i) * kDim, emb_table_ + size_t(tok) * kDim, kDim * sizeof(uint16_t));
      }
    }
  }

  void ensure_verify_tapes(int max_rows = 4) {
    for (int c = 0; c < C_; ++c)
      cs_[static_cast<size_t>(c)].q->wait_and_throw();
    multi_graphs_.clear();
    if (verify_tape_rows_ >= max_rows) return;
    const size_t hsz = gdp_hist_floats_per_card();
    const size_t ssz = gdp_state_floats_per_card();
    graphs_.clear();
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.free_tapes();
      std::vector<float *> h_ptrs, s_ptrs, ht_ptrs, st_ptrs;
      h_ptrs.reserve(32);
      s_ptrs.reserve(32);
      ht_ptrs.reserve(32);
      st_ptrs.reserve(32);
      const bool use_host_tape = arch::nemochonk::nemo_rank_uses_host_tape(ram_tape_mode_, c);
      for (size_t i = 0; i < S.blocks.size(); ++i) {
        auto &b = S.blocks[i];
        if (!b.is_dsa) {
          b.gdp_hist_tape = use_host_tape
                                ? sycl::aligned_alloc_host<float>(256, size_t(max_rows) * hsz, *S.q)
                                : sycl::aligned_alloc_device<float>(256, size_t(max_rows) * hsz, *S.q);
          b.gdp_state_tape = use_host_tape
                                 ? sycl::aligned_alloc_host<float>(256, size_t(max_rows) * ssz, *S.q)
                                 : sycl::aligned_alloc_device<float>(256, size_t(max_rows) * ssz, *S.q);
          ensure(b.gdp_hist_tape && b.gdp_state_tape, "verify tape allocation failed");
          ensure((reinterpret_cast<uintptr_t>(b.gdp_history) % 16) == 0 &&
                     (reinterpret_cast<uintptr_t>(b.gdp_state) % 16) == 0 &&
                     (reinterpret_cast<uintptr_t>(b.gdp_hist_tape) % 16) == 0 &&
                     (reinterpret_cast<uintptr_t>(b.gdp_state_tape) % 16) == 0,
                 "GDP buffers must be 16-byte aligned for float4 rollback");
          S.tape_owned.push_back(b.gdp_hist_tape);
          S.tape_owned.push_back(b.gdp_state_tape);
          h_ptrs.push_back(b.gdp_history);
          s_ptrs.push_back(b.gdp_state);
          ht_ptrs.push_back(b.gdp_hist_tape);
          st_ptrs.push_back(b.gdp_state_tape);
        }
      }
      const size_t nl = h_ptrs.size();
      if (use_host_tape && nl > 0) {
        const double mib = double(nl) * double(max_rows) * double(hsz + ssz) * sizeof(float) / 1048576.0;
        std::fprintf(stderr, "NemoChonk rank %d: XEN_NEMO_RAM_TAPE active — GDP verify tape in host USM (rows=%d, %.1f MiB VRAM saved)\n",
                     c, max_rows, mib);
      }
      if (nl > 0) {
        S.gdp_hist_ptrs_d = sycl::malloc_device<float *>(nl, *S.q);
        S.gdp_state_ptrs_d = sycl::malloc_device<float *>(nl, *S.q);
        S.gdp_hist_tape_ptrs_d = sycl::malloc_device<float *>(nl, *S.q);
        S.gdp_state_tape_ptrs_d = sycl::malloc_device<float *>(nl, *S.q);
        ensure(S.gdp_hist_ptrs_d && S.gdp_state_ptrs_d && S.gdp_hist_tape_ptrs_d && S.gdp_state_tape_ptrs_d,
               "rollback ptr table alloc failed");
        S.tape_owned.push_back(S.gdp_hist_ptrs_d);
        S.tape_owned.push_back(S.gdp_state_ptrs_d);
        S.tape_owned.push_back(S.gdp_hist_tape_ptrs_d);
        S.tape_owned.push_back(S.gdp_state_tape_ptrs_d);
        S.q->memcpy(S.gdp_hist_ptrs_d, h_ptrs.data(), nl * sizeof(float *));
        S.q->memcpy(S.gdp_state_ptrs_d, s_ptrs.data(), nl * sizeof(float *));
        S.q->memcpy(S.gdp_hist_tape_ptrs_d, ht_ptrs.data(), nl * sizeof(float *));
        S.q->memcpy(S.gdp_state_tape_ptrs_d, st_ptrs.data(), nl * sizeof(float *));
        S.q->wait_and_throw();
        S.gdp_layer_count = static_cast<int>(nl);
      }
    }
    verify_tape_rows_ = max_rows;
  }

  int active_draft_depth() const {
    if (dflash_) return dflash_depth_;
    return has_mtp_ ? depth_ : 0;
  }

  void capture_block_taps(int blk_id, int rows, bool prefill) {
    if (cap_on_) {
      ensure(rows <= batch_, "capture rows exceed batch_");
      const int tj = cap_tap_of_[static_cast<size_t>(blk_id)];
      if (tj >= 0) {
        auto &S0 = cs_[0];
        k_capture_stream_mean(*S0.q, S0.streams, S0.cap_taps_d, rows, 5 * kDim, tj * kDim, 0, kDim);
      }
    }
    if (dflash_) {
      const int fj = dflash_feat_of_[static_cast<size_t>(blk_id)];
      if (fj >= 0) {
        const int fcols = dflash_->feat_cols();
        for (int c = 0; c < C_; ++c) {
          const int lo = std::max(fj * kDim, c * fcols);
          const int hi = std::min((fj + 1) * kDim, (c + 1) * fcols);
          if (hi > lo) {
            auto &S = cs_[static_cast<size_t>(c)];
            bf16 *fd = prefill ? dflash_->prefill_features(c) : dflash_->step_features(c);
            k_capture_stream_mean(*S.q, S.streams, fd, rows, fcols, lo - c * fcols, lo - fj * kDim, hi - lo);
          }
        }
      }
      if (const int rj = dflash_read_of_[static_cast<size_t>(blk_id)]; rj >= 0) {
        const int fcols = dflash_->feat_cols();
        for (int c = 0; c < C_; ++c) {
          const int lo = std::max(rj * kDim, c * fcols), hi = std::min((rj + 1) * kDim, (c + 1) * fcols);
          if (hi <= lo) continue;
          auto &S = cs_[static_cast<size_t>(c)];
          const bool head = blk_id == 39;
          const float *rd = head ? S.hc_head_read : S.blocks[static_cast<size_t>(blk_id + 1)].hc_attn_read;
          const float *nw = head ? S.output_norm : S.blocks[static_cast<size_t>(blk_id + 1)].attn_norm;
          k_read_streams_rms_bf16(*S.q, S.streams, rd, nw, nullptr, S.df_read_d, rows);
          bf16 *fd = (prefill ? dflash_->prefill_features(c) : dflash_->step_features(c)) + (lo - c * fcols);
          const bf16 *src = S.df_read_d + (lo - rj * kDim);
          const size_t w = static_cast<size_t>(hi - lo);
          S.q->parallel_for(sycl::range<1>(static_cast<size_t>(rows) * w), [=](sycl::id<1> id) {
            const size_t r = id[0] / w, k = id[0] % w;
            fd[r * static_cast<size_t>(fcols) + k] = src[r * kDim + k];
          });
        }
      }
    }
  }

  // ---------- KV serialization (read from Card 0, broadcast write to all C cards) ----------
  void dsa_kv_read_block(const TpBlock &b, sycl::queue &q0, int slot, int ntok, std::vector<uint8_t> &dst,
                         size_t &off) const {
    const size_t base = kv_base(slot);
    auto pull = [&](const void *src, size_t bytes) {
      if (bytes == 0) return;
      q0.memcpy(dst.data() + off, src, bytes);
      off += bytes;
    };
    if (kv_mode_ == arch::nemochonk::KvMode::int4) {
      pull(b.int4_kv.keys + base * 128, size_t(ntok) * 128);
      pull(b.int4_kv.values + base * 128, size_t(ntok) * 128);
      pull(b.int4_kv.ks + base * 4, size_t(ntok) * 4 * sizeof(bf16));
      pull(b.int4_kv.vs + base * 4, size_t(ntok) * 4 * sizeof(bf16));
      pull(b.index_keys_fp8 + base * kIdxDim, size_t(ntok) * kIdxDim);
    } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
      pull(b.packed_kv.keys + base * kDsaDim, size_t(ntok) * kDsaDim);
      pull(b.packed_kv.values + base * 128, size_t(ntok) * 128);
      pull(b.packed_kv.ks + base, size_t(ntok) * sizeof(float));
      pull(b.packed_kv.vs + base * 8, size_t(ntok) * 8 * sizeof(bf16));
      pull(b.index_keys + base * kIdxDim, size_t(ntok) * kIdxDim * sizeof(sycl::half));
    } else {
      pull(b.half_kv.keys + base * kDsaDim, size_t(ntok) * kDsaDim * sizeof(sycl::half));
      pull(b.half_kv.values + base * kDsaDim, size_t(ntok) * kDsaDim * sizeof(sycl::half));
      pull(b.index_keys + base * kIdxDim, size_t(ntok) * kIdxDim * sizeof(sycl::half));
    }
  }

  void dsa_kv_write_block(TpBlock &b, sycl::queue &q, int slot, int ntok, const uint8_t *src, size_t &off) const {
    const size_t base = kv_base(slot);
    auto push = [&](void *dst, size_t bytes) {
      if (bytes == 0) return;
      q.memcpy(dst, src + off, bytes);
      off += bytes;
    };
    if (kv_mode_ == arch::nemochonk::KvMode::int4) {
      push(b.int4_kv.keys + base * 128, size_t(ntok) * 128);
      push(b.int4_kv.values + base * 128, size_t(ntok) * 128);
      push(b.int4_kv.ks + base * 4, size_t(ntok) * 4 * sizeof(bf16));
      push(b.int4_kv.vs + base * 4, size_t(ntok) * 4 * sizeof(bf16));
      push(b.index_keys_fp8 + base * kIdxDim, size_t(ntok) * kIdxDim);
    } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
      push(b.packed_kv.keys + base * kDsaDim, size_t(ntok) * kDsaDim);
      push(b.packed_kv.values + base * 128, size_t(ntok) * 128);
      push(b.packed_kv.ks + base, size_t(ntok) * sizeof(float));
      push(b.packed_kv.vs + base * 8, size_t(ntok) * 8 * sizeof(bf16));
      push(b.index_keys + base * kIdxDim, size_t(ntok) * kIdxDim * sizeof(sycl::half));
    } else {
      push(b.half_kv.keys + base * kDsaDim, size_t(ntok) * kDsaDim * sizeof(sycl::half));
      push(b.half_kv.values + base * kDsaDim, size_t(ntok) * kDsaDim * sizeof(sycl::half));
      push(b.index_keys + base * kIdxDim, size_t(ntok) * kIdxDim * sizeof(sycl::half));
    }
  }

  void dsa_kv_copy_d2d(TpBlock &b, sycl::queue &q, int dst_slot, int src_slot, int ntok) const {
    if (ntok <= 0 || dst_slot == src_slot) return;
    const size_t db = kv_base(dst_slot), sb = kv_base(src_slot);
    if (kv_mode_ == arch::nemochonk::KvMode::int4) {
      q.memcpy(b.int4_kv.keys + db * 128, b.int4_kv.keys + sb * 128, size_t(ntok) * 128);
      q.memcpy(b.int4_kv.values + db * 128, b.int4_kv.values + sb * 128, size_t(ntok) * 128);
      q.memcpy(b.int4_kv.ks + db * 4, b.int4_kv.ks + sb * 4, size_t(ntok) * 4 * sizeof(bf16));
      q.memcpy(b.int4_kv.vs + db * 4, b.int4_kv.vs + sb * 4, size_t(ntok) * 4 * sizeof(bf16));
      q.memcpy(b.index_keys_fp8 + db * kIdxDim, b.index_keys_fp8 + sb * kIdxDim, size_t(ntok) * kIdxDim);
    } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
      q.memcpy(b.packed_kv.keys + db * kDsaDim, b.packed_kv.keys + sb * kDsaDim, size_t(ntok) * kDsaDim);
      q.memcpy(b.packed_kv.values + db * 128, b.packed_kv.values + sb * 128, size_t(ntok) * 128);
      q.memcpy(b.packed_kv.ks + db, b.packed_kv.ks + sb, size_t(ntok) * sizeof(float));
      q.memcpy(b.packed_kv.vs + db * 8, b.packed_kv.vs + sb * 8, size_t(ntok) * 8 * sizeof(bf16));
      q.memcpy(b.index_keys + db * kIdxDim, b.index_keys + sb * kIdxDim, size_t(ntok) * kIdxDim * sizeof(sycl::half));
    } else {
      q.memcpy(b.half_kv.keys + db * kDsaDim, b.half_kv.keys + sb * kDsaDim, size_t(ntok) * kDsaDim * sizeof(sycl::half));
      q.memcpy(b.half_kv.values + db * kDsaDim, b.half_kv.values + sb * kDsaDim, size_t(ntok) * kDsaDim * sizeof(sycl::half));
      q.memcpy(b.index_keys + db * kIdxDim, b.index_keys + sb * kIdxDim, size_t(ntok) * kIdxDim * sizeof(sycl::half));
    }
  }

  struct BulkArHandle {
    int par = 0;
    uint32_t val = 0;
    int rows = 0;
    int n_act = 0;
    int lanes = 1;
  };

  BulkArHandle bulk_ar_start_tp2(const float *src0, const float *src1, int rows, int src_stride, int n_act,
                                 int max_lanes = 1) {
    const float *srcs[2] = {src0, src1};
    const size_t row_b = bulk_i8_row_bytes(n_act);
    const int L = (rows >= 512) ? std::min(max_lanes, kBulkMaxLanes) : 1;
    const uint32_t use = bulk_use_++;
    const int par = static_cast<int>(use & 1u);
    const uint32_t val = (use % 4094u) + 1u;
    for (int t = 0; t < L; ++t) {
      const int sr0 = (rows * t) / L;
      const int sm = (rows * (t + 1)) / L - sr0;
      if (sm <= 0)
        continue;
      for (int c = 0; c < 2; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &P = cs_[static_cast<size_t>(c ^ 1)];
        const size_t off = size_t(sr0) * row_b;
        const size_t bytes = size_t(sm) * row_b;
        if (bulk_bcs_on_ && S.bcs_list) {
          sycl::event eq = k_bulk_ar_quant(*S.q, srcs[c] + size_t(sr0) * src_stride, sm, src_stride, n_act,
                                           S.bulk_send[par] + off, nullptr);
          S.bulk_q_ev[par][t] = eq;
          ze_event_handle_t ev_q = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(eq);
          ze_event_handle_t mid = S.bcs_mid_ev[par][t];
          ze_event_handle_t done = S.bcs_done_ev[par][t];
          zeCommandListAppendMemoryCopy(S.bcs_list, P.bulk_recv[par] + off, S.bulk_send[par] + off, bytes, mid, 1, &ev_q);
          zeCommandListAppendMemoryCopy(S.bcs_list, P.bulk_flags + size_t(par * kBulkMaxLanes + t) * 4u,
                                        S.bulk_tab + size_t(val) * 4u, 16, done, 1, &mid);
          zeCommandListAppendBarrier(S.bcs_list, nullptr, 1, &done);
          zeCommandListAppendEventReset(S.bcs_list, mid);
          zeCommandListAppendEventReset(S.bcs_list, done);
          zeCommandListAppendBarrier(S.bcs_list, nullptr, 0, nullptr);
        } else {
          const sycl::event *dep = (t == 0 && S.bulk_have_last) ? &S.bulk_ev_last : nullptr;
          sycl::event eq = k_bulk_ar_quant(*S.q, srcs[c] + size_t(sr0) * src_stride, sm, src_stride, n_act,
                                           S.bulk_send[par] + off, dep);
          S.bulk_ev_last = S.bulk_side->memcpy(P.bulk_recv[par] + off, S.bulk_send[par] + off, bytes, eq);
          S.bulk_side->memcpy(P.bulk_flags + size_t(par * kBulkMaxLanes + t) * 4u, S.bulk_tab + size_t(val) * 4u, 16);
          S.bulk_have_last = true;
        }
      }
    }
    return BulkArHandle{par, val, rows, n_act, L};
  }

  void bulk_ar_finish_tp2(const BulkArHandle &h, bf16 *dst0, bf16 *dst1, int dst_stride, int dst_col_off = 0) {
    bf16 *dsts[2] = {dst0, dst1};
    const size_t row_b = bulk_i8_row_bytes(h.n_act);
    for (int t = 0; t < h.lanes; ++t) {
      const int sr0 = (h.rows * t) / h.lanes;
      const int sm = (h.rows * (t + 1)) / h.lanes - sr0;
      if (sm <= 0)
        continue;
      for (int c = 0; c < 2; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        k_bulk_ar_wait(*S.q, S.bulk_flags + size_t(h.par * kBulkMaxLanes + t) * 4u, h.val, S.wire_err);
        k_bulk_ar_deq_sum(*S.q, S.bulk_send[h.par] + size_t(sr0) * row_b, S.bulk_recv[h.par] + size_t(sr0) * row_b, sm,
                          dst_stride, h.n_act, dsts[c] + size_t(sr0) * dst_stride, dst_col_off);
      }
    }
  }

  // ---------- Collective AllReduce ----------
  void allreduce(int rows, int n) {
    if (C_ == 1) {
      k_cast_f32_to_bf16(*cs_[0].q, cs_[0].part, cs_[0].ar_out, size_t(rows) * n);
      return;
    }
    if (bulk_ar_on_ && C_ == 2 && wire_i8_ && rows >= 256 && (n % 256 == 0)) {
      const int n_act = (n == kMoeArN) ? kBulkActiveMoeN : n;
      for (int r0 = 0; r0 < rows; r0 += bulk_max_rows_) {
        const int m = std::min(bulk_max_rows_, rows - r0);
        const BulkArHandle h =
            bulk_ar_start_tp2(cs_[0].part + size_t(r0) * n, cs_[1].part + size_t(r0) * n, m, n, n_act, bulk_lanes_);
        bulk_ar_finish_tp2(h, cs_[0].ar_out + size_t(r0) * n, cs_[1].ar_out + size_t(r0) * n, n, 0);
      }
      return;
    }
    const int kChunk = kernels::kPairRows;
    for (int r0 = 0; r0 < rows; r0 += kChunk) {
      const int m = std::min(kChunk, rows - r0);
      const int par = static_cast<int>(parity_++ & 1u);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        kernels::pair_reduce(*S.q, m, n, S.part + size_t(r0) * n, &S.wire, par, S.ar_out + size_t(r0) * n);
      }
    }
  }

  // ---------- DSA Attention Helper (supports fp16 / int8-v4 / rotated-int4+fp8idx, any slot, graph or eager) ----------
  void submit_dsa_branch(CardState &S, TpBlock &b, int slot, int pos, int rows, bool prefill, bool graph_mode,
                         int idx_bucket, bool tree_mode = false) {
    auto &q = *S.q;
    const int lh = kDsaHeadsTotal / C_;
    const size_t base_off = kv_base(slot);
    idx_bucket = kv_bucket(idx_bucket, base_off);
    const bool tp_prof = prof_ && (prefill || dec_prof_) && !in_graph_ && (S.rank == 0);
    double pt0 = tp_prof ? (q.wait_and_throw(), prof_now_ms()) : 0.0;
    run_mat_bf16(S, b.attn_q, S.x_bf16, S.dsa_q, rows, prefill);
    run_mat_bf16(S, b.attn_kv, S.x_bf16, S.dsa_kv, rows, prefill);
    if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.dsa_proj += t1 - pt0; pt0 = t1; }

    const int32_t *pd = graph_mode ? S.pos_d : nullptr;
    if (kv_mode_ == arch::nemochonk::KvMode::int4) {
      k_int4_kv_append_d(q, b.int4_kv.slice(base_off), S.dsa_kv, S.dsa_kv + kDsaDim, pd, pos, rows, 2 * kDsaDim);
      k_wht64_vecs(q, S.dsa_q, rows * lh); // orthogonal WHT-64 on Q matches rotated K!
    } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
      k_packed_kv_append_d(q, b.packed_kv.slice(base_off), S.dsa_kv, S.dsa_kv + kDsaDim, pd, pos, rows, 2 * kDsaDim);
    } else {
      k_half_kv_append_d(q, b.half_kv.slice(base_off), S.dsa_kv, S.dsa_kv + kDsaDim, pd, pos, rows, 2 * kDsaDim);
    }

    run_mat_bf16(S, b.idx_k, S.x_bf16, S.dsa_idx_k, rows, prefill);
    if (kv_mode_ == arch::nemochonk::KvMode::int4) {
      k_layer_norm_fp8_d(q, S.dsa_idx_k, b.idx_k_norm_w, b.idx_k_norm_b, b.index_keys_fp8, pd,
                         base_off + (graph_mode ? 0 : size_t(pos)), rows);
    } else {
      k_layer_norm_d<kIdxDim>(q, S.dsa_idx_k, b.idx_k_norm_w, b.idx_k_norm_b,
                              b.index_keys + (base_off + (graph_mode ? 0 : size_t(pos))) * kIdxDim, pd, rows);
    }
    if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.dsa_kv += t1 - pt0; pt0 = t1; }

    const uint32_t *tmask_d = tree_mode ? S.tree_mask_d : nullptr;
    auto dispatch_attend = [&](const float *qptr, const int32_t *sel, const int32_t *pos_ptr, int pos_val, int segs,
                               int n_rows, bf16 *res_ptr, const uint32_t *tm, int row_off) {
      if (kv_mode_ == arch::nemochonk::KvMode::int4) {
        static const bool use_dsa_dec_esimd = env_flag("XEN_NEMO_DSA_DEC_ESIMD", true);
        static const bool use_dsa_dec_bf16 = env_flag("XEN_NEMO_DSA_DEC_BF16", false);
        static const int dsa_dec_nsplit_env = env_int("XEN_NEMO_DSA_DEC_NSPLIT", 0, 0, kDsaTop / kDsaSeg);
        if (use_dsa_dec_esimd && !prefill) {
          kernels::nemo_dsa::KvView kv_view{};
          kv_view.base_off = base_off;
          kv_view.kind = kernels::nemo_dsa::KvKind::int4;
          kv_view.keys = b.int4_kv.keys;
          kv_view.values = b.int4_kv.values;
          kv_view.ks = b.int4_kv.ks;
          kv_view.vs = b.int4_kv.vs;
          const int def_ns = sel ? 16 : 8;
          const int ns = (segs > 1) ? (dsa_dec_nsplit_env > 0 ? dsa_dec_nsplit_env : def_ns) : 1;
          if (use_dsa_dec_bf16)
            kernels::nemo_dsa::attend_i4_bf16_decode_128(q, qptr, kv_view, sel, pos_ptr, pos_val, lh, n_rows, ns,
                                                         S.dsa_partials, res_ptr, tm, row_off);
          else
            kernels::nemo_dsa::attend_i4_s8_decode_128(q, qptr, kv_view, sel, pos_ptr, pos_val, lh, n_rows, ns,
                                                       S.dsa_partials, res_ptr, tm, row_off);
          return;
        }
        auto kv = b.int4_kv.slice(base_off);
        if (C_ == 1) {
          k_attend_heads_bf16_d<16, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr, tm, row_off);
        } else if (C_ == 2) {
          if (n_rows == 1) k_attend_heads_bf16_d<8, 8>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr, tm, row_off);
          else k_attend_heads_bf16_d<8, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr, tm, row_off);
        } else {
          k_attend_heads_bf16_d<4, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr, tm, row_off);
        }
      } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
        auto kv = b.packed_kv.slice(base_off);
        if (C_ == 1) {
          k_attend_heads_bf16_d<16, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr, tm, row_off);
        } else if (C_ == 2) {
          if (n_rows == 1) k_attend_heads_bf16_d<8, 8>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr, tm, row_off);
          else k_attend_heads_bf16_d<8, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr, tm, row_off);
        } else {
          k_attend_heads_bf16_d<4, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr, tm, row_off);
        }
      } else {
        auto kv = b.half_kv.slice(base_off);
        if (C_ == 1) k_attend_heads_bf16_d<16, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr, tm, row_off);
        else if (C_ == 2) k_attend_heads_bf16_d<8, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr, tm, row_off);
        else k_attend_heads_bf16_d<4, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr, tm, row_off);
      }
    };

    auto run_idx_q = [&]() {
      k_layer_norm_d<kDim>(q, S.x, b.idx_q_norm_w, b.idx_q_norm_b, S.dsa_norm_bf16, nullptr, rows);
      run_mat_bf16(S, b.idx_q_b, S.dsa_norm_bf16, S.dsa_idx_q, rows, prefill);
      const float *xf = S.x;
      const float *pw = b.idx_proj;
      float *hw = S.dsa_hw;
      q.parallel_for(sycl::nd_range<1>(size_t(rows) * kIdxHeads * 16, 16),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       const int g = static_cast<int>(it.get_group_linear_id());
                       const int r = g / kIdxHeads, c = g % kIdxHeads;
                       const int lane = static_cast<int>(it.get_local_linear_id());
                       const auto *xr = reinterpret_cast<const sycl::float4 *>(xf + size_t(r) * kDim);
                       const auto *wr = reinterpret_cast<const sycl::float4 *>(pw + size_t(c) * kDim);
                       float acc = 0.f;
                       for (int j = lane; j < kDim / 4; j += 16) {
                         const sycl::float4 xv = xr[j], wv = wr[j];
                         acc += xv.x() * wv.x() + xv.y() * wv.y() + xv.z() * wv.z() + xv.w() * wv.w();
                       }
                       const float s = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
                       if (lane == 0)
                         hw[r * kIdxHeads + c] = s;
                     });
    };

    auto run_scores = [&](const float *iq, const float *hw, const int32_t *pos_ptr, int pos_val, int bmax, int n_rows,
                          const uint32_t *tm, int row_off) {
      if (kv_mode_ == arch::nemochonk::KvMode::int4) {
        static const bool use_idx_dec_128 = env_flag("XEN_NEMO_DSA_IDX_DEC_128", true);
        if (use_idx_dec_128 && !prefill && n_rows <= 16) {
          kernels::nemo_dsa::index_scores_fp8_dec_128(q, iq, b.index_keys_fp8 + base_off * kIdxDim, hw, S.dsa_ranks,
                                                      pos_ptr, pos_val, bmax, n_rows, ctx_, tm, row_off);
        } else {
          k_index_scores_fp8_d(q, iq, b.index_keys_fp8 + base_off * kIdxDim, hw, S.dsa_ranks, pos_ptr, pos_val, bmax,
                               n_rows, ctx_, tm, row_off);
        }
      } else {
        k_index_scores_d(q, iq, b.index_keys + base_off * kIdxDim, hw, S.dsa_ranks, pos_ptr, pos_val, bmax, n_rows,
                         ctx_, tm, row_off);
      }
    };

    if (graph_mode) {
      if (idx_bucket > 0) {
        run_idx_q();
        run_scores(S.dsa_idx_q, S.dsa_hw, S.pos_d, 0, idx_bucket, rows, tmask_d, 0);
        k_select_tokens_d(q, S.dsa_ranks, S.dsa_sel, S.pos_d, 0, rows, ctx_, tmask_d, 0);
        dispatch_attend(S.dsa_q, S.dsa_sel, S.pos_d, 0, kDsaTop / kDsaSeg, rows, S.dsa_res_bf16, nullptr, 0);
      } else {
        dispatch_attend(S.dsa_q, nullptr, S.pos_d, 0, kDsaTop / kDsaSeg, rows, S.dsa_res_bf16, tmask_d, 0);
      }
    } else if (tree_mode) {
      // Exact per-node eager tree DSA (handles the 2048 dense->sparse boundary or --graphs 0 cleanly)
      bool any_sparse = false;
      for (int r = 0; r < rows; ++r)
        if (pos + tree_depth_h_[static_cast<size_t>(r)] >= kDsaTop) any_sparse = true;
      if (any_sparse)
        run_idx_q();
      for (int r = 0; r < rows; ++r) {
        const bool sparse = (pos + tree_depth_h_[static_cast<size_t>(r)] >= kDsaTop);
        if (sparse) {
          run_scores(S.dsa_idx_q + size_t(r) * kIdxHeads * kIdxDim, S.dsa_hw + size_t(r) * kIdxHeads, nullptr, pos, 0,
                     1, tmask_d, r);
          k_select_tokens_d(q, S.dsa_ranks, S.dsa_sel, nullptr, pos, 1, ctx_, tmask_d, r);
        }
        const int segs = sparse ? (kDsaTop / kDsaSeg) : ((pos + r) / kDsaSeg + 1);
        dispatch_attend(S.dsa_q + size_t(r) * lh * kDsaDim, sparse ? S.dsa_sel : nullptr, nullptr, pos, segs, 1,
                        S.dsa_res_bf16 + size_t(r) * lh * kDsaDim, sparse ? nullptr : tmask_d, r);
      }
      if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.dsa_sdpa += t1 - pt0; pt0 = t1; }
    } else if (prefill && dsa_xmx_) {
      if (pos + rows > kDsaTop) {
        run_idx_q();
        if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.dsa_idx_q += t1 - pt0; pt0 = t1; }
      }
      const int bm_stride = (ctx_ + 15) / 16;
      kernels::nemo_dsa::KvView kv_view{};
      kv_view.base_off = base_off;
      if (kv_mode_ == arch::nemochonk::KvMode::int4) {
        kv_view.kind = kernels::nemo_dsa::KvKind::int4;
        kv_view.keys = b.int4_kv.keys;
        kv_view.values = b.int4_kv.values;
        kv_view.ks = b.int4_kv.ks;
        kv_view.vs = b.int4_kv.vs;
      } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
        kv_view.kind = kernels::nemo_dsa::KvKind::int8_v4;
        kv_view.keys = b.packed_kv.keys;
        kv_view.values = b.packed_kv.values;
        kv_view.ks = b.packed_kv.ks;
        kv_view.vs = b.packed_kv.vs;
      } else {
        kv_view.kind = kernels::nemo_dsa::KvKind::fp16;
        kv_view.keys = b.half_kv.keys;
        kv_view.values = b.half_kv.values;
      }
      for (int r = 0; r < rows;) {
        const int start = pos + r;
        const bool sparse = start >= kDsaTop;
        const int n = sparse ? std::min(dsa_tile_, rows - r)
                             : std::min({dsa_tile_, rows - r, kDsaTop - start});
        static const bool use_idx_128 = env_flag("XEN_NEMO_IDX_128", true);
        static const bool use_sel_128 = env_flag("XEN_NEMO_SEL_128", true);
        static const int dsa_s8_nsplit = env_int("XEN_NEMO_DSA_NSPLIT", 2, 1, kDsaTop / kDsaSeg);
        if (sparse) {
          if (kv_mode_ == arch::nemochonk::KvMode::int4) {
            if (use_idx_128)
              kernels::nemo_dsa::index_scores_fp8_128(q, S.dsa_idx_q + size_t(r) * kIdxHeads * kIdxDim,
                                                      b.index_keys_fp8 + base_off * kIdxDim,
                                                      S.dsa_hw + size_t(r) * kIdxHeads, S.dsa_ranks, S.dsa_bm, start, n,
                                                      ctx_, bm_stride);
            else
              kernels::nemo_dsa::index_scores_fp8_xmx(q, S.dsa_idx_q + size_t(r) * kIdxHeads * kIdxDim,
                                                      b.index_keys_fp8 + base_off * kIdxDim,
                                                      S.dsa_hw + size_t(r) * kIdxHeads, S.dsa_ranks, S.dsa_bm, start, n,
                                                      ctx_, bm_stride);
          } else {
            kernels::nemo_dsa::index_scores_f16_xmx(q, S.dsa_idx_q + size_t(r) * kIdxHeads * kIdxDim,
                                                    b.index_keys + base_off * kIdxDim,
                                                    S.dsa_hw + size_t(r) * kIdxHeads, S.dsa_ranks, S.dsa_bm, start, n,
                                                    ctx_, bm_stride);
          }
          if (use_sel_128)
            kernels::nemo_dsa::select_tokens_bm_128(q, S.dsa_ranks, S.dsa_bm, S.dsa_sel, start, n, ctx_, bm_stride);
          else
            kernels::nemo_dsa::select_tokens_bm(q, S.dsa_ranks, S.dsa_bm, S.dsa_sel, start, n, ctx_, bm_stride);
          if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.dsa_idx_scores += t1 - pt0; pt0 = t1; }
        }
        const int max_cnt = sparse ? kDsaTop : (start + n);
        const int nsplit = (max_cnt >= 512) ? ((n >= 256) ? 1 : (n >= 32) ? 4 : 8) : 1;
        static const bool use_dsa_s8 = env_flag("XEN_NEMO_DSA_S8", true);
        if (use_dsa_s8 && kv_mode_ == arch::nemochonk::KvMode::int4) {
          const int s8_sp = (max_cnt >= 512) ? ((n >= 128) ? dsa_s8_nsplit : (n >= 32) ? 4 : 8) : 1;
          kernels::nemo_dsa::attend_i4_s8_128(q, S.dsa_q + size_t(r) * lh * kDsaDim, kv_view,
                                              sparse ? S.dsa_sel : nullptr, start, lh, n, s8_sp, S.dsa_partials,
                                              S.dsa_res_bf16 + size_t(r) * lh * kDsaDim);
        } else {
          kernels::nemo_dsa::attend_xmx_prefill(q, S.dsa_q + size_t(r) * lh * kDsaDim, kv_view,
                                                sparse ? S.dsa_sel : nullptr, start, lh, n, nsplit, S.dsa_partials,
                                                S.dsa_res_bf16 + size_t(r) * lh * kDsaDim);
        }
        if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.dsa_sdpa += t1 - pt0; pt0 = t1; }
        r += n;
      }
    } else {
      if (pos + rows > kDsaTop) {
        run_idx_q();
        if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.dsa_idx_q += t1 - pt0; pt0 = t1; }
      }
      for (int r = 0; r < rows;) {
        const int start = pos + r;
        const bool sparse = start >= kDsaTop;
        const int n = sparse ? std::min(dsa_tile_, rows - r)
                             : std::min({dsa_tile_, rows - r, kDsaSeg - start % kDsaSeg});
        if (sparse) {
          run_scores(S.dsa_idx_q + size_t(r) * kIdxHeads * kIdxDim, S.dsa_hw + size_t(r) * kIdxHeads, nullptr, start, 0,
                     n, nullptr, 0);
          k_select_tokens_d(q, S.dsa_ranks, S.dsa_sel, nullptr, start, n, ctx_, nullptr, 0);
          if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.dsa_idx_scores += t1 - pt0; pt0 = t1; }
        }
        const int segs = sparse ? (kDsaTop / kDsaSeg) : (start / kDsaSeg + 1);
        dispatch_attend(S.dsa_q + size_t(r) * lh * kDsaDim, sparse ? S.dsa_sel : nullptr, nullptr, start, segs, n,
                        S.dsa_res_bf16 + size_t(r) * lh * kDsaDim, nullptr, 0);
        if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.dsa_sdpa += t1 - pt0; pt0 = t1; }
        r += n;
      }
    }
    run_mat_bf16(S, b.attn_output, S.dsa_res_bf16, S.part, rows, prefill);
    if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.dsa_out += t1 - pt0; }
  }

  // Multi-slot batched DSA branch (supports both SYCL graph capture via S.pos_d[sg] and eager fallback)
  void submit_dsa_branch_multi(CardState &S, TpBlock &b, const TpSlotMap &smap, bool graph_mode, int idx_bucket,
                               uint8_t sparse_mask) {
    auto &q = *S.q;
    const int lh = kDsaHeadsTotal / C_;
    const int rows = smap.count;
    run_mat_bf16(S, b.attn_q, S.x_bf16, S.dsa_q, rows, false);
    run_mat_bf16(S, b.attn_kv, S.x_bf16, S.dsa_kv, rows, false);
    run_mat_bf16(S, b.idx_k, S.x_bf16, S.dsa_idx_k, rows, false);

    if (kv_mode_ == arch::nemochonk::KvMode::int4)
      k_wht64_vecs(q, S.dsa_q, rows * lh);

    bool any_sparse = graph_mode ? (sparse_mask != 0) : false;
    if (!graph_mode) {
      for (int r = 0; r < rows; ++r)
        if (smap.pos[r] >= kDsaTop) any_sparse = true;
    }
    if (any_sparse) {
      k_layer_norm_d<kDim>(q, S.x, b.idx_q_norm_w, b.idx_q_norm_b, S.dsa_norm_bf16, nullptr, rows);
      run_mat_bf16(S, b.idx_q_b, S.dsa_norm_bf16, S.dsa_idx_q, rows, false);
      const float *xf = S.x;
      const float *pw = b.idx_proj;
      float *hw = S.dsa_hw;
      q.parallel_for(sycl::nd_range<1>(size_t(rows) * kIdxHeads * 16, 16),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       const int g = static_cast<int>(it.get_group_linear_id());
                       const int r = g / kIdxHeads, c = g % kIdxHeads;
                       const int lane = static_cast<int>(it.get_local_linear_id());
                       const auto *xr = reinterpret_cast<const sycl::float4 *>(xf + size_t(r) * kDim);
                       const auto *wr = reinterpret_cast<const sycl::float4 *>(pw + size_t(c) * kDim);
                       float acc = 0.f;
                       for (int j = lane; j < kDim / 4; j += 16) {
                         const sycl::float4 xv = xr[j], wv = wr[j];
                         acc += xv.x() * wv.x() + xv.y() * wv.y() + xv.z() * wv.z() + xv.w() * wv.w();
                       }
                       const float s = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
                       if (lane == 0)
                         hw[r * kIdxHeads + c] = s;
                     });
    }

    auto dispatch_attend_seg = [&](size_t base_off, const float *qptr, const int32_t *sel, const int32_t *pos_ptr,
                                   int pos_val, int segs, int n_rows, bf16 *res_ptr) {
      if (kv_mode_ == arch::nemochonk::KvMode::int4) {
        auto kv = b.int4_kv.slice(base_off);
        if (C_ == 1) k_attend_heads_bf16_d<16, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        else if (C_ == 2) {
          if (n_rows == 1) k_attend_heads_bf16_d<8, 8>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
          else k_attend_heads_bf16_d<8, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        } else k_attend_heads_bf16_d<4, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
      } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
        auto kv = b.packed_kv.slice(base_off);
        if (C_ == 1) k_attend_heads_bf16_d<16, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        else if (C_ == 2) {
          if (n_rows == 1) k_attend_heads_bf16_d<8, 8>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
          else k_attend_heads_bf16_d<8, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        } else k_attend_heads_bf16_d<4, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
      } else {
        auto kv = b.half_kv.slice(base_off);
        if (C_ == 1) k_attend_heads_bf16_d<16, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        else if (C_ == 2) k_attend_heads_bf16_d<8, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        else k_attend_heads_bf16_d<4, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
      }
    };

    for (int sg = 0; sg < smap.n_segs; ++sg) {
      const int sl = smap.seg_slot[sg];
      const int r0 = smap.seg_row0[sg];
      const int sr = smap.seg_rows[sg];
      const int p0 = smap.pos[r0];
      const size_t base_off = kv_base(sl);
      const int32_t *pd = graph_mode ? (S.pos_d + sg) : nullptr;
      if (kv_mode_ == arch::nemochonk::KvMode::int4) {
        k_int4_kv_append_d(q, b.int4_kv.slice(base_off), S.dsa_kv + size_t(r0) * 2 * kDsaDim,
                           S.dsa_kv + size_t(r0) * 2 * kDsaDim + kDsaDim, pd, p0, sr, 2 * kDsaDim);
        k_layer_norm_fp8_d(q, S.dsa_idx_k + size_t(r0) * kIdxDim, b.idx_k_norm_w, b.idx_k_norm_b, b.index_keys_fp8,
                           pd, base_off + (graph_mode ? 0 : size_t(p0)), sr);
      } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
        k_packed_kv_append_d(q, b.packed_kv.slice(base_off), S.dsa_kv + size_t(r0) * 2 * kDsaDim,
                             S.dsa_kv + size_t(r0) * 2 * kDsaDim + kDsaDim, pd, p0, sr, 2 * kDsaDim);
        k_layer_norm_d<kIdxDim>(q, S.dsa_idx_k + size_t(r0) * kIdxDim, b.idx_k_norm_w, b.idx_k_norm_b,
                                b.index_keys + (base_off + (graph_mode ? 0 : size_t(p0))) * kIdxDim, pd, sr);
      } else {
        k_half_kv_append_d(q, b.half_kv.slice(base_off), S.dsa_kv + size_t(r0) * 2 * kDsaDim,
                           S.dsa_kv + size_t(r0) * 2 * kDsaDim + kDsaDim, pd, p0, sr, 2 * kDsaDim);
        k_layer_norm_d<kIdxDim>(q, S.dsa_idx_k + size_t(r0) * kIdxDim, b.idx_k_norm_w, b.idx_k_norm_b,
                                b.index_keys + (base_off + (graph_mode ? 0 : size_t(p0))) * kIdxDim, pd, sr);
      }

      if (graph_mode) {
        const bool seg_sparse = ((sparse_mask >> sg) & 1u) != 0;
        const float *qptr = S.dsa_q + size_t(r0) * lh * kDsaDim;
        bf16 *res_ptr = S.dsa_res_bf16 + size_t(r0) * lh * kDsaDim;
        if (seg_sparse) {
          if (kv_mode_ == arch::nemochonk::KvMode::int4) {
            k_index_scores_fp8_d(q, S.dsa_idx_q + size_t(r0) * kIdxHeads * kIdxDim,
                                 b.index_keys_fp8 + base_off * kIdxDim, S.dsa_hw + size_t(r0) * kIdxHeads,
                                 S.dsa_ranks, pd, 0, kv_bucket(idx_bucket, base_off), sr, ctx_);
          } else {
            k_index_scores_d(q, S.dsa_idx_q + size_t(r0) * kIdxHeads * kIdxDim,
                             b.index_keys + base_off * kIdxDim, S.dsa_hw + size_t(r0) * kIdxHeads, S.dsa_ranks,
                             pd, 0, kv_bucket(idx_bucket, base_off), sr, ctx_);
          }
          k_select_tokens_d(q, S.dsa_ranks, S.dsa_sel, pd, 0, sr, ctx_);
          dispatch_attend_seg(base_off, qptr, S.dsa_sel, pd, 0, kDsaTop / kDsaSeg, sr, res_ptr);
        } else {
          dispatch_attend_seg(base_off, qptr, nullptr, pd, 0, kDsaTop / kDsaSeg, sr, res_ptr);
        }
      } else {
        for (int j = 0; j < sr;) {
          const int start = p0 + j;
          const bool sparse = (start >= kDsaTop);
          const int n = sparse ? std::min(dsa_tile_, sr - j)
                               : std::min({dsa_tile_, sr - j, kDsaSeg - start % kDsaSeg});
          const int row_base = r0 + j;
          if (sparse) {
            if (kv_mode_ == arch::nemochonk::KvMode::int4) {
              k_index_scores_fp8_d(q, S.dsa_idx_q + size_t(row_base) * kIdxHeads * kIdxDim,
                                   b.index_keys_fp8 + base_off * kIdxDim, S.dsa_hw + size_t(row_base) * kIdxHeads,
                                   S.dsa_ranks, nullptr, start, 0, n, ctx_);
            } else {
              k_index_scores_d(q, S.dsa_idx_q + size_t(row_base) * kIdxHeads * kIdxDim,
                               b.index_keys + base_off * kIdxDim, S.dsa_hw + size_t(row_base) * kIdxHeads, S.dsa_ranks,
                               nullptr, start, 0, n, ctx_);
            }
            k_select_tokens_d(q, S.dsa_ranks, S.dsa_sel, nullptr, start, n, ctx_);
          }
          const int segs = sparse ? (kDsaTop / kDsaSeg) : (start / kDsaSeg + 1);
          const float *qptr = S.dsa_q + size_t(row_base) * lh * kDsaDim;
          bf16 *res_ptr = S.dsa_res_bf16 + size_t(row_base) * lh * kDsaDim;
          dispatch_attend_seg(base_off, qptr, sparse ? S.dsa_sel : nullptr, nullptr, start, segs, n, res_ptr);
          j += n;
        }
      }
    }
    run_mat_bf16(S, b.attn_output, S.dsa_res_bf16, S.part, rows, false);
  }

  void submit_card_block(CardState &S, TpBlock &b, int slot, int pos, int rows, bool prefill, bool graph_mode,
                         int idx_bucket, bool pre_read_done, bool gdp_verify_tape) {
    auto &q = *S.q;
    if (!pre_read_done) {
      if (b.is_moe) {
        k_read_streams_dual(q, S.streams, b.hc_moe_read, b.ffn_pre_exp_norm, b.hc_attn_read, b.attn_norm, S.skip,
                            S.skip_bf16, S.x, S.x_bf16, rows);
      } else {
        k_read_streams_rms_bf16(q, S.streams, b.hc_attn_read, b.attn_norm, S.x, S.x_bf16, rows);
      }
    }

    if (!b.is_dsa) {
      const bool tp_prof = prof_ && (prefill || dec_prof_) && !in_graph_ && (S.rank == 0);
      double pt0 = tp_prof ? (q.wait_and_throw(), prof_now_ms()) : 0.0;
      run_mat_bf16(S, b.gdp_qkvg, S.x_bf16, S.gdp_qkvg, rows, prefill);
      run_mat_bf16(S, b.ssm_ab, S.x_bf16, S.gdp_ab, rows, prefill);
      if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.gdp_proj += t1 - pt0; pt0 = t1; }
      float *hist_s = b.gdp_history + size_t(slot) * gdp_hist_floats_per_card();
      float *state_s = b.gdp_state + size_t(slot) * gdp_state_floats_per_card();
      if (gdp_verify_tape) {
        if (C_ == 1)
          k_gdp_verify_tape<24>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, hist_s, state_s,
                                b.gdp_hist_tape, b.gdp_state_tape, S.gdp_cout, S.gdp_decay, S.gdp_beta, S.gdp_res,
                                S.gdp_res_bf16, rows, S.tree_parent_d);
        else if (C_ == 2)
          k_gdp_verify_tape<12>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, hist_s, state_s,
                                b.gdp_hist_tape, b.gdp_state_tape, S.gdp_cout, S.gdp_decay, S.gdp_beta, S.gdp_res,
                                S.gdp_res_bf16, rows, S.tree_parent_d);
        else
          k_gdp_verify_tape<6>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, hist_s, state_s,
                               b.gdp_hist_tape, b.gdp_state_tape, S.gdp_cout, S.gdp_decay, S.gdp_beta, S.gdp_res,
                               S.gdp_res_bf16, rows, S.tree_parent_d);
      } else {
        const auto *gx = (prefill && gdp_xmx_) ? &S.gdp_xmx : nullptr;
        if (C_ == 1)
          run_gdp_kernels<24>(q, rows, S.gdp_qkvg, S.gdp_ab, b.ssm_ab.np, S.gdp_cout, hist_s, state_s,
                              S.gdp_decay, S.gdp_beta, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm,
                              prefill ? S.gdp_gram : nullptr, gx, S.gdp_res, S.gdp_res_bf16);
        else if (C_ == 2)
          run_gdp_kernels<12>(q, rows, S.gdp_qkvg, S.gdp_ab, b.ssm_ab.np, S.gdp_cout, hist_s, state_s,
                              S.gdp_decay, S.gdp_beta, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm,
                              prefill ? S.gdp_gram : nullptr, gx, S.gdp_res, S.gdp_res_bf16);
        else
          run_gdp_kernels<6>(q, rows, S.gdp_qkvg, S.gdp_ab, b.ssm_ab.np, S.gdp_cout, hist_s, state_s,
                             S.gdp_decay, S.gdp_beta, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm,
                             prefill ? S.gdp_gram : nullptr, gx, S.gdp_res, S.gdp_res_bf16);
      }
      if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.gdp_kern += t1 - pt0; pt0 = t1; }
      run_mat_bf16(S, b.attn_output, S.gdp_res_bf16, S.part, rows, prefill);
      if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.gdp_out += t1 - pt0; }
    } else {
      submit_dsa_branch(S, b, slot, pos, rows, prefill, graph_mode, idx_bucket, gdp_verify_tape);
    }
  }

  void submit_card_block_multi(CardState &S, TpBlock &b, const TpSlotMap &smap, bool pre_read_done,
                               bool gdp_verify_tape, bool graph_mode, int idx_bucket, uint8_t sparse_mask) {
    auto &q = *S.q;
    const int rows = smap.count;
    if (!pre_read_done) {
      if (b.is_moe) {
        k_read_streams_dual(q, S.streams, b.hc_moe_read, b.ffn_pre_exp_norm, b.hc_attn_read, b.attn_norm, S.skip,
                            S.skip_bf16, S.x, S.x_bf16, rows);
      } else {
        k_read_streams_rms_bf16(q, S.streams, b.hc_attn_read, b.attn_norm, S.x, S.x_bf16, rows);
      }
    }
    if (!b.is_dsa) {
      run_mat_bf16(S, b.gdp_qkvg, S.x_bf16, S.gdp_qkvg, rows, false);
      run_mat_bf16(S, b.ssm_ab, S.x_bf16, S.gdp_ab, rows, false);
      if (gdp_verify_tape) {
        if (C_ == 1)
          k_gdp_verify_tape_multi<24>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, b.gdp_history,
                                      b.gdp_state, b.gdp_hist_tape, b.gdp_state_tape, S.gdp_cout, S.gdp_decay,
                                      S.gdp_beta, S.gdp_res, S.gdp_res_bf16, smap);
        else if (C_ == 2)
          k_gdp_verify_tape_multi<12>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, b.gdp_history,
                                      b.gdp_state, b.gdp_hist_tape, b.gdp_state_tape, S.gdp_cout, S.gdp_decay,
                                      S.gdp_beta, S.gdp_res, S.gdp_res_bf16, smap);
        else
          k_gdp_verify_tape_multi<6>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, b.gdp_history,
                                     b.gdp_state, b.gdp_hist_tape, b.gdp_state_tape, S.gdp_cout, S.gdp_decay,
                                     S.gdp_beta, S.gdp_res, S.gdp_res_bf16, smap);
      } else {
        if (C_ == 1)
          k_gdp_step_multi<24>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, b.gdp_history,
                               b.gdp_state, S.gdp_cout, S.gdp_decay, S.gdp_beta, S.gdp_res, S.gdp_res_bf16, smap);
        else if (C_ == 2)
          k_gdp_step_multi<12>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, b.gdp_history,
                               b.gdp_state, S.gdp_cout, S.gdp_decay, S.gdp_beta, S.gdp_res, S.gdp_res_bf16, smap);
        else
          k_gdp_step_multi<6>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, b.gdp_history,
                              b.gdp_state, S.gdp_cout, S.gdp_decay, S.gdp_beta, S.gdp_res, S.gdp_res_bf16, smap);
      }
      run_mat_bf16(S, b.attn_output, S.gdp_res_bf16, S.part, rows, false);
    } else {
      submit_dsa_branch_multi(S, b, smap, graph_mode, idx_bucket, sparse_mask);
    }
  }

  void submit_card_ffn_pre(CardState &S, TpBlock &b, int rows, bool prefill) {
    auto &q = *S.q;
    if (!b.has_ffn)
      return;
    const int ne = kExperts / C_;
    const int e0 = S.rank * ne;

    const bool tp_prof = prof_ && (prefill || dec_prof_) && !in_graph_ && (S.rank == 0);
    if (!b.is_moe) {
      double pt0 = tp_prof ? (q.wait_and_throw(), prof_now_ms()) : 0.0;
      const int hid_n = kDenseHidden / C_;
      static const bool fuse_sqrelu = env_flag("XEN_NEMO_FUSE_SQRELU", true);
      if (fuse_sqrelu && !prefill && rows <= 8 && (b.ffn_up.np % 16) == 0 && (b.ffn_up.k % 128) == 0) {
        run_mat_bf16_sqrelu(S, b.ffn_up, S.x_bf16, S.ff_hid_bf16, rows);
      } else {
        run_mat_bf16(S, b.ffn_up, S.x_bf16, S.ff_hid, rows, prefill);
        k_squared_relu_to_bf16(q, S.ff_hid, S.ff_hid_bf16, size_t(rows) * hid_n);
      }
      run_mat_bf16(S, b.ffn_down, S.ff_hid_bf16, S.part, rows, prefill);
      if (tp_prof) { q.wait_and_throw(); prof_acc_.dense_ffn += prof_now_ms() - pt0; }
      return;
    }
    double pt0 = tp_prof ? (q.wait_and_throw(), prof_now_ms()) : 0.0;

    if (router_bf16_) {
      run_mat_bf16(S, b.router_hi, S.skip_bf16, S.r_logits, rows, prefill);
    } else if (prefill && rows >= 128 && b.has_router_gemm) {
      const bf16 *ah = S.skip_bf16;
      bf16 *lo_a = S.r_lo_a;
      const float *sk = S.skip;
      q.parallel_for(sycl::range<1>(size_t(rows) * kDim), [=](sycl::id<1> i) { lo_a[i] = bf16(sk[i] - float(ah[i])); });
      const kernels::DenseWeights wh{b.router_hi.data, nullptr, kernels::DenseKind::bf16, kExperts, kDim};
      const kernels::DenseWeights wl{b.router_lo.data, nullptr, kernels::DenseKind::bf16, kExperts, kDim};
      kernels::dense_prompt_gemm(q, rows, ah, wh, S.r_logits);
      kernels::dense_prompt_gemm(q, rows, ah, wl, S.r_tmp1);
      kernels::dense_prompt_gemm(q, rows, lo_a, wh, S.r_tmp2);
      float *lg = S.r_logits, *t1 = S.r_tmp1, *t2 = S.r_tmp2;
      q.parallel_for(sycl::range<1>(size_t(rows) * kExperts), [=](sycl::id<1> i) { lg[i] += t1[i] + t2[i]; });
    } else {
      ensure(b.router_f32 != nullptr, "router_f32 required when router_bf16 is disabled");
      k_router_f32(q, S.skip, b.router_f32, S.r_logits, rows);
    }
    const bool use_small_verify = ep_verify_small_ && rows >= ep_verify_min_rows_ && rows <= 8 &&
                                  b.exp_up.iq_fmt == 0 && b.exp_down.iq_fmt == 0 && b.exp_up.mxfp4 && b.exp_down.mxfp4;
    if (use_small_verify)
      k_route_top10_and_bin_small(q, S.r_logits, b.exp_bias, S.r_ids, S.r_weights, S.exp_bins, rows, e0, ne);
    else
      k_route_top10(q, S.r_logits, b.exp_bias, S.r_ids, S.r_weights, rows);
    if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_router += t1 - pt0; pt0 = t1; }
    run_mat_bf16(S, b.ffn_latent_down, S.skip_bf16, S.z, rows, prefill);
    if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_lat_dn += t1 - pt0; pt0 = t1; }

    if (use_small_verify) {
      if (rows <= 4) {
        k_ep_verify_small_mxfp4<true, 4>(q, b.exp_up, S.exp_bins, rows, ne, S.z, nullptr, S.exp_hid, nullptr);
        if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_exp_up += t1 - pt0; pt0 = t1; }
        k_ep_verify_small_mxfp4<false, 4>(q, b.exp_down, S.exp_bins, rows, ne, nullptr, S.exp_hid, nullptr, S.exp_val);
      } else {
        k_ep_verify_small_mxfp4<true, 8>(q, b.exp_up, S.exp_bins, rows, ne, S.z, nullptr, S.exp_hid, nullptr);
        if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_exp_up += t1 - pt0; pt0 = t1; }
        k_ep_verify_small_mxfp4<false, 8>(q, b.exp_down, S.exp_bins, rows, ne, nullptr, S.exp_hid, nullptr, S.exp_val);
      }
    } else if (rows <= ep_decode_max_rows_) {
      if (b.exp_up.iq_fmt == 1) {
        k_ep_decode_iq_up(q, b.exp_up.iq_blocks, S.iq2xxs_grid_d, S.iq_ksigns_d, S.r_ids, S.z, S.exp_hid, rows, e0, ne);
      } else if (b.exp_up.iq_fmt == 3) {
        k_ep_decode_iq2s_up(q, b.exp_up.iq_blocks, S.iq2s_grid_d, S.r_ids, S.z, S.exp_hid, rows, e0, ne);
      } else if (b.exp_up.iq_fmt == 4) {
        k_ep_decode_iq3s_up(q, b.exp_up.iq_blocks, S.iq3s_grid_d, S.r_ids, S.z, S.exp_hid, rows, e0, ne);
      } else if (b.exp_up.mxfp4) {
        k_ep_decode<true, true>(q, b.exp_up, S.r_ids, S.z, nullptr, S.exp_hid, nullptr, rows, e0, ne);
      } else {
        k_ep_decode<true, false>(q, b.exp_up, S.r_ids, S.z, nullptr, S.exp_hid, nullptr, rows, e0, ne);
      }

      if (b.exp_down.iq_fmt == 1) {
        k_ep_decode_iq2xxs_down(q, b.exp_down.iq_blocks, S.iq2xxs_grid_d, S.iq_ksigns_d, S.r_ids, S.exp_hid, S.exp_val,
                                rows, e0, ne);
      } else if (b.exp_down.iq_fmt == 3) {
        k_ep_decode_iq_down(q, b.exp_down.iq_blocks, S.iq2s_grid_d, S.r_ids, S.exp_hid, S.exp_val, rows, e0, ne);
      } else if (b.exp_down.iq_fmt == 4) {
        k_ep_decode_iq3s_down(q, b.exp_down.iq_blocks, S.iq3s_grid_d, S.r_ids, S.exp_hid, S.exp_val, rows, e0, ne);
      } else if (b.exp_down.mxfp4) {
        k_ep_decode<false, true>(q, b.exp_down, S.r_ids, nullptr, S.exp_hid, nullptr, S.exp_val, rows, e0, ne);
      } else {
        k_ep_decode<false, false>(q, b.exp_down, S.r_ids, nullptr, S.exp_hid, nullptr, S.exp_val, rows, e0, ne);
      }
    } else if (prefill && expert_a8_ && rows >= 32 && b.exp_up.iq_fmt == 0 && b.exp_down.iq_fmt == 0 &&
               b.exp_up.mxfp4 && b.exp_down.mxfp4) {
      k_quant_latent_g32(q, S.z, S.z_q8, S.z_sc, rows);
      k_ep_bin_a8<64>(q, S.r_ids, S.exp_bins, S.exp_routes, rows, e0, ne);
      k_gather_latent_a8(q, S.exp_bins, S.exp_routes, S.z_q8, S.z_sc, S.z_sorted_q8, S.z_sorted_sc, rows);
      if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_bin += t1 - pt0; pt0 = t1; }
      auto *hid_q8 = reinterpret_cast<int8_t *>(S.exp_hid);
      k_ep_mxfp4_prefill_a8_up(q, b.exp_up, S.exp_bins, rows, ne, S.z_sorted_q8, S.z_sorted_sc, hid_q8, S.exp_hid_sc);
      if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_exp_up += t1 - pt0; pt0 = t1; }
      k_ep_mxfp4_prefill_a8_down(q, b.exp_down, S.exp_bins, S.exp_routes, rows, ne, hid_q8, S.exp_hid_sc, S.exp_val);
    } else {
      const bool up_iq_xmx = iq_xmx_on_ && rows >= 32 &&
                             (b.exp_up.iq_fmt == 1 || b.exp_up.iq_fmt == 3 || b.exp_up.iq_fmt == 4);
      const bool dn_iq_xmx = iq_xmx_on_ && rows >= 32 &&
                             (b.exp_down.iq_fmt == 1 || b.exp_down.iq_fmt == 3 || b.exp_down.iq_fmt == 4);
      if (up_iq_xmx) {
        k_ep_bin_iq_csr(q, S.r_ids, S.exp_bins, rows, e0, ne);
        if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_bin += t1 - pt0; pt0 = t1; }
        if (b.exp_up.iq_fmt == 1) {
          k_ep_prefill_iq_xmx<true, 1>(q, b.exp_up.iq_blocks, nullptr, S.iq2xxs_grid_d, S.iq_ksigns_d, S.exp_bins, rows,
                                       ne, S.z, nullptr, S.exp_hid, nullptr);
        } else if (b.exp_up.iq_fmt == 3) {
          k_ep_prefill_iq_xmx<true, 3>(q, b.exp_up.iq_blocks, nullptr, S.iq2s_grid_d, nullptr, S.exp_bins, rows, ne,
                                       S.z, nullptr, S.exp_hid, nullptr);
        } else {
          k_ep_prefill_iq_xmx<true, 4>(q, b.exp_up.iq_blocks, S.iq3s_grid_d, nullptr, nullptr, S.exp_bins, rows, ne,
                                       S.z, nullptr, S.exp_hid, nullptr);
        }
      } else {
        k_ep_bin_local(q, S.r_ids, S.exp_bins, rows, e0, ne);
        if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_bin += t1 - pt0; pt0 = t1; }
        if (b.exp_up.iq_fmt == 1) {
          k_ep_call16_iq_up(q, b.exp_up.iq_blocks, S.iq2xxs_grid_d, S.iq_ksigns_d, S.r_ids, S.exp_bins, rows, e0, ne,
                            S.z, S.exp_hid);
        } else if (b.exp_up.iq_fmt == 3) {
          k_ep_call16_iq2s_up(q, b.exp_up.iq_blocks, S.iq2s_grid_d, S.r_ids, S.exp_bins, rows, e0, ne, S.z, S.exp_hid);
        } else if (b.exp_up.iq_fmt == 4) {
          k_ep_call16_iq3s_up(q, b.exp_up.iq_blocks, S.iq3s_grid_d, S.r_ids, S.exp_bins, rows, e0, ne, S.z, S.exp_hid);
        } else if (b.exp_up.mxfp4) {
          k_ep_call16<true, true>(q, b.exp_up, S.r_ids, S.exp_bins, rows, e0, ne, S.z, nullptr, S.exp_hid, nullptr);
        } else {
          k_ep_call16<true, false>(q, b.exp_up, S.r_ids, S.exp_bins, rows, e0, ne, S.z, nullptr, S.exp_hid, nullptr);
        }
      }
      if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_exp_up += t1 - pt0; pt0 = t1; }

      if (dn_iq_xmx) {
        if (!up_iq_xmx)
          k_ep_bin_iq_csr(q, S.r_ids, S.exp_bins, rows, e0, ne);
        if (b.exp_down.iq_fmt == 1) {
          k_ep_prefill_iq_xmx<false, 1>(q, b.exp_down.iq_blocks, nullptr, S.iq2xxs_grid_d, S.iq_ksigns_d, S.exp_bins,
                                        rows, ne, nullptr, S.exp_hid, nullptr, S.exp_val);
        } else if (b.exp_down.iq_fmt == 3) {
          k_ep_prefill_iq_xmx<false, 3>(q, b.exp_down.iq_blocks, nullptr, S.iq2s_grid_d, nullptr, S.exp_bins, rows, ne,
                                        nullptr, S.exp_hid, nullptr, S.exp_val);
        } else {
          k_ep_prefill_iq_xmx<false, 4>(q, b.exp_down.iq_blocks, S.iq3s_grid_d, nullptr, nullptr, S.exp_bins, rows, ne,
                                        nullptr, S.exp_hid, nullptr, S.exp_val);
        }
      } else {
        if (up_iq_xmx)
          k_ep_bin_local(q, S.r_ids, S.exp_bins, rows, e0, ne);
        if (b.exp_down.iq_fmt == 1) {
          k_ep_call16_iq2xxs_down(q, b.exp_down.iq_blocks, S.iq2xxs_grid_d, S.iq_ksigns_d, S.r_ids, S.exp_bins, rows,
                                  e0, ne, S.exp_hid, S.exp_val);
        } else if (b.exp_down.iq_fmt == 3) {
          k_ep_call16_iq_down(q, b.exp_down.iq_blocks, S.iq2s_grid_d, S.r_ids, S.exp_bins, rows, e0, ne, S.exp_hid,
                              S.exp_val);
        } else if (b.exp_down.iq_fmt == 4) {
          k_ep_call16_iq3s_down(q, b.exp_down.iq_blocks, S.iq3s_grid_d, S.r_ids, S.exp_bins, rows, e0, ne, S.exp_hid,
                                S.exp_val);
        } else if (b.exp_down.mxfp4) {
          k_ep_call16<false, true>(q, b.exp_down, S.r_ids, S.exp_bins, rows, e0, ne, nullptr, S.exp_hid, nullptr,
                                   S.exp_val);
        } else {
          k_ep_call16<false, false>(q, b.exp_down, S.r_ids, S.exp_bins, rows, e0, ne, nullptr, S.exp_hid, nullptr,
                                    S.exp_val);
        }
      }
    }

    if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_exp_dn += t1 - pt0; pt0 = t1; }
    const int sh_n = kExpHidden / C_;
    static const bool fuse_sqrelu_sh = env_flag("XEN_NEMO_FUSE_SQRELU", true);
    if (fuse_sqrelu_sh && !prefill && rows <= 8 && (b.ffn_up.np % 16) == 0 && (b.ffn_up.k % 128) == 0) {
      run_mat_bf16_sqrelu(S, b.ffn_up, S.x_bf16, S.ff_hid_bf16, rows);
    } else {
      run_mat_bf16(S, b.ffn_up, S.x_bf16, S.ff_hid, rows, prefill);
      k_squared_relu_to_bf16(q, S.ff_hid, S.ff_hid_bf16, size_t(rows) * sh_n);
    }

    if (rows == 1) {
      run_mat_bf16(S, b.ffn_down, S.ff_hid_bf16, S.part, 1, false);
      k_ep_reduce_local(q, S.r_ids, S.r_weights, S.exp_val, S.part, kMoeArN, kDim, 1, e0, ne);
    } else {
      run_mat_bf16(S, b.ffn_down, S.ff_hid_bf16, S.y_shexp, rows, prefill);
      if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_shared += t1 - pt0; pt0 = t1; }
      k_ep_reduce_and_pack(q, S.r_ids, S.r_weights, S.exp_val, S.y_shexp, S.part, rows, e0, ne);
      if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_red_pack += t1 - pt0; }
    }
  }

  // Split MoE prefill helpers for 3-stage Async Compute-DMA Overlap (v1.4.4):
  // Stage A: Routed experts read ONLY S.skip_bf16 (ready before ar_attn!) -> outputs S.reduced[rows, kLatent].
  void submit_card_moe_routed(CardState &S, TpBlock &b, int rows, bool prefill) {
    auto &q = *S.q;
    const int ne = kExperts / C_;
    const int e0 = S.rank * ne;
    const bool tp_prof = prof_ && (prefill || dec_prof_) && !in_graph_ && (S.rank == 0);
    double pt0 = tp_prof ? (q.wait_and_throw(), prof_now_ms()) : 0.0;

    if (router_bf16_) {
      run_mat_bf16(S, b.router_hi, S.skip_bf16, S.r_logits, rows, prefill);
    } else if (prefill && rows >= 128 && b.has_router_gemm) {
      const bf16 *ah = S.skip_bf16;
      bf16 *lo_a = S.r_lo_a;
      const float *sk = S.skip;
      q.parallel_for(sycl::range<1>(size_t(rows) * kDim), [=](sycl::id<1> i) { lo_a[i] = bf16(sk[i] - float(ah[i])); });
      const kernels::DenseWeights wh{b.router_hi.data, nullptr, kernels::DenseKind::bf16, kExperts, kDim};
      const kernels::DenseWeights wl{b.router_lo.data, nullptr, kernels::DenseKind::bf16, kExperts, kDim};
      kernels::dense_prompt_gemm(q, rows, ah, wh, S.r_logits);
      kernels::dense_prompt_gemm(q, rows, ah, wl, S.r_tmp1);
      kernels::dense_prompt_gemm(q, rows, lo_a, wh, S.r_tmp2);
      float *lg = S.r_logits, *t1 = S.r_tmp1, *t2 = S.r_tmp2;
      q.parallel_for(sycl::range<1>(size_t(rows) * kExperts), [=](sycl::id<1> i) { lg[i] += t1[i] + t2[i]; });
    } else {
      ensure(b.router_f32 != nullptr, "router_f32 required when router_bf16 is disabled");
      k_router_f32(q, S.skip, b.router_f32, S.r_logits, rows);
    }
    k_route_top10(q, S.r_logits, b.exp_bias, S.r_ids, S.r_weights, rows);
    if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_router += t1 - pt0; pt0 = t1; }
    run_mat_bf16(S, b.ffn_latent_down, S.skip_bf16, S.z, rows, prefill);
    if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_lat_dn += t1 - pt0; pt0 = t1; }

    if (prefill && expert_a8_ && rows >= 32 && b.exp_up.iq_fmt == 0 && b.exp_down.iq_fmt == 0 &&
        b.exp_up.mxfp4 && b.exp_down.mxfp4) {
      k_quant_latent_g32(q, S.z, S.z_q8, S.z_sc, rows);
      k_ep_bin_a8<64>(q, S.r_ids, S.exp_bins, S.exp_routes, rows, e0, ne);
      k_gather_latent_a8(q, S.exp_bins, S.exp_routes, S.z_q8, S.z_sc, S.z_sorted_q8, S.z_sorted_sc, rows);
      if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_bin += t1 - pt0; pt0 = t1; }
      auto *hid_q8 = reinterpret_cast<int8_t *>(S.exp_hid);
      k_ep_mxfp4_prefill_a8_up(q, b.exp_up, S.exp_bins, rows, ne, S.z_sorted_q8, S.z_sorted_sc, hid_q8, S.exp_hid_sc);
      if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_exp_up += t1 - pt0; pt0 = t1; }
      k_ep_mxfp4_prefill_a8_down(q, b.exp_down, S.exp_bins, S.exp_routes, rows, ne, hid_q8, S.exp_hid_sc, S.exp_val);
    } else {
      const bool up_iq_xmx = iq_xmx_on_ && rows >= 32 && (b.exp_up.iq_fmt == 1 || b.exp_up.iq_fmt == 3 || b.exp_up.iq_fmt == 4);
      const bool dn_iq_xmx = iq_xmx_on_ && rows >= 32 && (b.exp_down.iq_fmt == 1 || b.exp_down.iq_fmt == 3 || b.exp_down.iq_fmt == 4);
      if (up_iq_xmx) {
        k_ep_bin_iq_csr(q, S.r_ids, S.exp_bins, rows, e0, ne);
        if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_bin += t1 - pt0; pt0 = t1; }
        if (b.exp_up.iq_fmt == 1)
          k_ep_prefill_iq_xmx<true, 1>(q, b.exp_up.iq_blocks, nullptr, S.iq2xxs_grid_d, S.iq_ksigns_d, S.exp_bins, rows,
                                       ne, S.z, nullptr, S.exp_hid, nullptr);
        else if (b.exp_up.iq_fmt == 3)
          k_ep_prefill_iq_xmx<true, 3>(q, b.exp_up.iq_blocks, nullptr, S.iq2s_grid_d, nullptr, S.exp_bins, rows, ne,
                                       S.z, nullptr, S.exp_hid, nullptr);
        else
          k_ep_prefill_iq_xmx<true, 4>(q, b.exp_up.iq_blocks, S.iq3s_grid_d, nullptr, nullptr, S.exp_bins, rows, ne,
                                       S.z, nullptr, S.exp_hid, nullptr);
      } else {
        k_ep_bin_local(q, S.r_ids, S.exp_bins, rows, e0, ne);
        if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_bin += t1 - pt0; pt0 = t1; }
        if (b.exp_up.iq_fmt == 1)
          k_ep_call16_iq_up(q, b.exp_up.iq_blocks, S.iq2xxs_grid_d, S.iq_ksigns_d, S.r_ids, S.exp_bins, rows, e0, ne,
                            S.z, S.exp_hid);
        else if (b.exp_up.iq_fmt == 3)
          k_ep_call16_iq2s_up(q, b.exp_up.iq_blocks, S.iq2s_grid_d, S.r_ids, S.exp_bins, rows, e0, ne, S.z, S.exp_hid);
        else if (b.exp_up.iq_fmt == 4)
          k_ep_call16_iq3s_up(q, b.exp_up.iq_blocks, S.iq3s_grid_d, S.r_ids, S.exp_bins, rows, e0, ne, S.z, S.exp_hid);
        else if (b.exp_up.mxfp4)
          k_ep_call16<true, true>(q, b.exp_up, S.r_ids, S.exp_bins, rows, e0, ne, S.z, nullptr, S.exp_hid, nullptr);
        else
          k_ep_call16<true, false>(q, b.exp_up, S.r_ids, S.exp_bins, rows, e0, ne, S.z, nullptr, S.exp_hid, nullptr);
      }
      if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_exp_up += t1 - pt0; pt0 = t1; }
      if (dn_iq_xmx) {
        if (!up_iq_xmx)
          k_ep_bin_iq_csr(q, S.r_ids, S.exp_bins, rows, e0, ne);
        if (b.exp_down.iq_fmt == 1)
          k_ep_prefill_iq_xmx<false, 1>(q, b.exp_down.iq_blocks, nullptr, S.iq2xxs_grid_d, S.iq_ksigns_d, S.exp_bins,
                                        rows, ne, nullptr, S.exp_hid, nullptr, S.exp_val);
        else if (b.exp_down.iq_fmt == 3)
          k_ep_prefill_iq_xmx<false, 3>(q, b.exp_down.iq_blocks, nullptr, S.iq2s_grid_d, nullptr, S.exp_bins, rows, ne,
                                        nullptr, S.exp_hid, nullptr, S.exp_val);
        else
          k_ep_prefill_iq_xmx<false, 4>(q, b.exp_down.iq_blocks, S.iq3s_grid_d, nullptr, nullptr, S.exp_bins, rows, ne,
                                        nullptr, S.exp_hid, nullptr, S.exp_val);
      } else {
        if (up_iq_xmx)
          k_ep_bin_local(q, S.r_ids, S.exp_bins, rows, e0, ne);
        if (b.exp_down.iq_fmt == 1)
          k_ep_call16_iq2xxs_down(q, b.exp_down.iq_blocks, S.iq2xxs_grid_d, S.iq_ksigns_d, S.r_ids, S.exp_bins, rows,
                                  e0, ne, S.exp_hid, S.exp_val);
        else if (b.exp_down.iq_fmt == 3)
          k_ep_call16_iq_down(q, b.exp_down.iq_blocks, S.iq2s_grid_d, S.r_ids, S.exp_bins, rows, e0, ne, S.exp_hid,
                              S.exp_val);
        else if (b.exp_down.iq_fmt == 4)
          k_ep_call16_iq3s_down(q, b.exp_down.iq_blocks, S.iq3s_grid_d, S.r_ids, S.exp_bins, rows, e0, ne, S.exp_hid,
                                S.exp_val);
        else if (b.exp_down.mxfp4)
          k_ep_call16<false, true>(q, b.exp_down, S.r_ids, S.exp_bins, rows, e0, ne, nullptr, S.exp_hid, nullptr,
                                   S.exp_val);
        else
          k_ep_call16<false, false>(q, b.exp_down, S.r_ids, S.exp_bins, rows, e0, ne, nullptr, S.exp_hid, nullptr,
                                    S.exp_val);
      }
    }
    if (tp_prof) { q.wait_and_throw(); double t1 = prof_now_ms(); prof_acc_.moe_exp_dn += t1 - pt0; pt0 = t1; }
    k_ep_reduce_local(q, S.r_ids, S.r_weights, S.exp_val, S.reduced, kLatent, 0, rows, e0, ne);
    if (tp_prof) { q.wait_and_throw(); prof_acc_.moe_red_pack += prof_now_ms() - pt0; }
  }

  // Stage B: Shared expert reads ONLY S.x_bf16 (updated after ar_attn!) -> outputs S.y_shexp[rows, kDim].
  void submit_card_moe_shared(CardState &S, TpBlock &b, int rows, bool prefill) {
    auto &q = *S.q;
    const bool tp_prof = prof_ && (prefill || dec_prof_) && !in_graph_ && (S.rank == 0);
    double pt0 = tp_prof ? (q.wait_and_throw(), prof_now_ms()) : 0.0;
    const int sh_n = kExpHidden / C_;
    run_mat_bf16(S, b.ffn_up, S.x_bf16, S.ff_hid, rows, prefill);
    k_squared_relu_to_bf16(q, S.ff_hid, S.ff_hid_bf16, size_t(rows) * sh_n);
    run_mat_bf16(S, b.ffn_down, S.ff_hid_bf16, S.y_shexp, rows, prefill);
    if (tp_prof) { q.wait_and_throw(); prof_acc_.moe_shared += prof_now_ms() - pt0; }
  }

  void run_all_blocks_core(int slot, int pos, int rows, bool prefill, bool graph_mode, int idx_bucket, bool run_head,
                           int head_row_off, bool gdp_verify_tape, const TpSlotMap *smap, uint8_t sparse_mask = 0,
                           int layer_lo = 0, int layer_hi = 40) {
    in_graph_ = graph_mode;
    if (graph_mode && layer_lo == 0) {
      for (int c = 0; c < C_; ++c)
        k_unpack_emb(*cs_[static_cast<size_t>(c)].q, cs_[static_cast<size_t>(c)].emb_d,
                     cs_[static_cast<size_t>(c)].streams, rows);
    }
    bool head_pre_read = false;
    const bool capture_mtp_h = has_mtp_ && (depth_ > 0) && (rows <= batch_);
    const bool graft_on = (engram_graft_ != nullptr && engram_graft_->alpha() != 0.0f);
    for (int i = layer_lo; i < layer_hi; ++i) {
      if (graft_on && i == 1) {
        if (graph_mode) {
          for (int c = 0; c < C_; ++c)
            engram_graft_->apply_layer1_device(c, *cs_[static_cast<size_t>(c)].q, cs_[static_cast<size_t>(c)].streams,
                                               rows);
        } else if (rows <= engram_graft_->max_rows()) {
          engram_graft_->upload_staged_all(rows);
          for (int c = 0; c < C_; ++c)
            engram_graft_->apply_layer1_device(c, *cs_[static_cast<size_t>(c)].q, cs_[static_cast<size_t>(c)].streams,
                                               rows);
        } else {
          std::vector<float *> h_devs(static_cast<size_t>(C_));
          for (int c = 0; c < C_; ++c) h_devs[static_cast<size_t>(c)] = cs_[static_cast<size_t>(c)].streams;
          engram_graft_->apply_prefill_tiled(h_devs, rows);
        }
      }
      const bool pre_read_done = (i > layer_lo) && !(graft_on && i == 1);
      for (int c = 0; c < C_; ++c) {
        if (smap)
          submit_card_block_multi(cs_[static_cast<size_t>(c)], cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(i)],
                                  *smap, pre_read_done, gdp_verify_tape, graph_mode, idx_bucket, sparse_mask);
        else
          submit_card_block(cs_[static_cast<size_t>(c)], cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(i)],
                            slot, pos, rows, prefill, graph_mode, idx_bucket, pre_read_done, gdp_verify_tape);
      }
      const bool has_ffn = cs_[0].blocks[static_cast<size_t>(i)].has_ffn;
      const bool is_moe = cs_[0].blocks[static_cast<size_t>(i)].is_moe;
      const bool has_next = (i + 1 < 40);
      const bool fuse_next = has_next && (i + 1 < layer_hi) && !(graft_on && i == 0);
      const bool next_is_moe = fuse_next && cs_[0].blocks[static_cast<size_t>(i + 1)].is_moe;
      const bool fuse_head_here = (!has_next && i + 1 == layer_hi && run_head && head_row_off < 0 && rows <= max_head_rows_);
      const bool do_overlap_moe =
          (has_ffn && is_moe && prefill && !graph_mode && bulk_ar_on_ && overlap_ar_on_ && C_ == 2 && wire_i8_ &&
           rows >= 256 && rows <= bulk_max_rows_ && cs_[0].blocks[static_cast<size_t>(i)].exp_up.iq_fmt != 1 &&
           cs_[0].blocks[static_cast<size_t>(i)].exp_down.iq_fmt != 1);

      if (do_overlap_moe) {
        // Stage A: Launch async PCIe DMA of ar_attn (3072 cols) || Routed MoE experts (reads ONLY S.skip_bf16!)
        double t_ar = prof_ ? (prof_sync_all(), prof_now_ms()) : 0.0;
        const BulkArHandle h_attn = bulk_ar_start_tp2(cs_[0].part, cs_[1].part, rows, kDim, kDim);
        if (prof_) { prof_sync_all(); prof_acc_.ar_attn += prof_now_ms() - t_ar; }
        for (int c = 0; c < 2; ++c)
          submit_card_moe_routed(cs_[static_cast<size_t>(c)], cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(i)],
                                 rows, prefill);
        t_ar = prof_ ? (prof_sync_all(), prof_now_ms()) : 0.0;
        bulk_ar_finish_tp2(h_attn, cs_[0].ar_out, cs_[1].ar_out, kDim, 0);
        if (prof_) { prof_sync_all(); double t1 = prof_now_ms(); prof_acc_.ar_attn += t1 - t_ar; t_ar = t1; }
        for (int c = 0; c < 2; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          auto &b = S.blocks[static_cast<size_t>(i)];
          k_write_streams_bf16_and_read_bf16(*S.q, S.streams, b.hc_attn_mix, b.hc_attn_write, S.ar_out, b.hc_ffn_read,
                                             b.ffn_norm, S.x_bf16, rows);

        }
        if (prof_) { prof_sync_all(); double t1 = prof_now_ms(); prof_acc_.streams += t1 - t_ar; t_ar = t1; }

        // Stage B: Launch async PCIe DMA of S.reduced (768 cols) || Shared Expert (reads ONLY S.x_bf16!)
        const BulkArHandle h_red = bulk_ar_start_tp2(cs_[0].reduced, cs_[1].reduced, rows, kLatent, kLatent);
        if (prof_) { prof_sync_all(); prof_acc_.ar_ffn += prof_now_ms() - t_ar; }
        for (int c = 0; c < 2; ++c)
          submit_card_moe_shared(cs_[static_cast<size_t>(c)], cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(i)],
                                 rows, prefill);
        t_ar = prof_ ? (prof_sync_all(), prof_now_ms()) : 0.0;
        bulk_ar_finish_tp2(h_red, cs_[0].ar_out, cs_[1].ar_out, kMoeArN, kDim);
        if (prof_) { prof_sync_all(); prof_acc_.ar_ffn += prof_now_ms() - t_ar; }

        // Stage C: Launch async PCIe DMA of S.y_shexp (3072 cols) || k_rms_moe_reduced_bf16 + ffn_latent_up!
        t_ar = prof_ ? (prof_sync_all(), prof_now_ms()) : 0.0;
        const BulkArHandle h_sh = bulk_ar_start_tp2(cs_[0].y_shexp, cs_[1].y_shexp, rows, kDim, kDim, bulk_lanes_);
        if (prof_) { prof_sync_all(); double t1 = prof_now_ms(); prof_acc_.ar_ffn += t1 - t_ar; t_ar = t1; }
        for (int c = 0; c < 2; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          auto &b = S.blocks[static_cast<size_t>(i)];
          k_rms_moe_reduced_bf16(*S.q, S.ar_out, b.ffn_routed_norm, S.red_bf16, rows);
          run_mat_bf16(S, b.ffn_latent_up, S.red_bf16, S.routed, rows, prefill);
        }
        if (prof_) { prof_sync_all(); double t1 = prof_now_ms(); prof_acc_.lat_up += t1 - t_ar; t_ar = t1; }
        bulk_ar_finish_tp2(h_sh, cs_[0].ar_out, cs_[1].ar_out, kMoeArN, 0);
        if (prof_) { prof_sync_all(); prof_acc_.ar_ffn += prof_now_ms() - t_ar; }
      } else {
        double ar_t0 = (prof_ && (prefill || dec_prof_) && !graph_mode) ? (prof_sync_all(), prof_now_ms()) : 0.0;
        allreduce(rows, kDim);
        if (prof_ && (prefill || dec_prof_) && !graph_mode) { prof_sync_all(); double t1 = prof_now_ms(); prof_acc_.ar_attn += t1 - ar_t0; ar_t0 = t1; }
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          auto &b = S.blocks[static_cast<size_t>(i)];
          float *hf32 = capture_mtp_h ? mtp_work_cur(S) : nullptr;
          if (has_ffn) {
            k_write_streams_bf16_and_read_bf16(*S.q, S.streams, b.hc_attn_mix, b.hc_attn_write, S.ar_out, b.hc_ffn_read,
                                               b.ffn_norm, S.x_bf16, rows);
          } else if (fuse_next) {
            auto &nb = S.blocks[static_cast<size_t>(i + 1)];
            float *nx_f32 = nb.is_dsa ? S.x : nullptr;
            float *ns_f32 = router_bf16_ ? nullptr : S.skip;
            if (next_is_moe)
              k_write_streams_and_next<false, true>(*S.q, S.streams, b.hc_attn_mix, b.hc_attn_write, S.ar_out, nullptr,
                                                    nb.hc_attn_read, nb.attn_norm, nx_f32, S.x_bf16, nb.hc_moe_read,
                                                    nb.ffn_pre_exp_norm, ns_f32, S.skip_bf16, rows);
            else
              k_write_streams_and_next<false, false>(*S.q, S.streams, b.hc_attn_mix, b.hc_attn_write, S.ar_out, nullptr,
                                                     nb.hc_attn_read, nb.attn_norm, nx_f32, S.x_bf16, nullptr, nullptr,
                                                     nullptr, nullptr, rows);
          } else if (fuse_head_here) {
            k_write_streams_and_next<false, false>(*S.q, S.streams, b.hc_attn_mix, b.hc_attn_write, S.ar_out, nullptr,
                                                   S.hc_head_read, S.output_norm, hf32, S.head_x_bf16, nullptr,
                                                   nullptr, nullptr, nullptr, rows);
          } else {
            k_write_streams_bf16(*S.q, S.streams, b.hc_attn_mix, b.hc_attn_write, S.ar_out, rows);
            if (capture_mtp_h)
              k_read_streams_rms_bf16(*S.q, S.streams, S.hc_head_read, S.output_norm, hf32, nullptr, rows);
          }
        }
        if (prof_ && (prefill || dec_prof_) && !graph_mode) { prof_sync_all(); prof_acc_.streams += prof_now_ms() - ar_t0; }
        if (!has_ffn && fuse_head_here)
          head_pre_read = true;
        if (!has_ffn) {
          capture_block_taps(i, rows, prefill);
          continue;
        }
        for (int c = 0; c < C_; ++c)
          submit_card_ffn_pre(cs_[static_cast<size_t>(c)], cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(i)], rows,
                              prefill);
        double ar2_t0 = (prof_ && (prefill || dec_prof_) && !graph_mode) ? (prof_sync_all(), prof_now_ms()) : 0.0;
        allreduce(rows, is_moe ? (rows == 1 ? (kDim + kLatent) : kMoeArN) : kDim);
        if (prof_ && (prefill || dec_prof_) && !graph_mode) { prof_sync_all(); double t1 = prof_now_ms(); prof_acc_.ar_ffn += t1 - ar2_t0; ar2_t0 = t1; }
        if (is_moe) {
          for (int c = 0; c < C_; ++c) {
            auto &S = cs_[static_cast<size_t>(c)];
            auto &b = S.blocks[static_cast<size_t>(i)];
            k_rms_moe_reduced_bf16(*S.q, S.ar_out, b.ffn_routed_norm, S.red_bf16, rows);
            run_mat_bf16(S, b.ffn_latent_up, S.red_bf16, S.routed, rows, prefill);
          }
          if (prof_ && (prefill || dec_prof_) && !graph_mode) { prof_sync_all(); double t1 = prof_now_ms(); prof_acc_.lat_up += t1 - ar2_t0; ar2_t0 = t1; }
        }
      }
      double ar2_t0 = (prof_ && (prefill || dec_prof_) && !graph_mode) ? (prof_sync_all(), prof_now_ms()) : 0.0;
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &b = S.blocks[static_cast<size_t>(i)];
        float *hf32 = capture_mtp_h ? mtp_work_cur(S) : nullptr;
        if (fuse_next) {
          auto &nb = S.blocks[static_cast<size_t>(i + 1)];
          float *nx_f32 = nb.is_dsa ? S.x : nullptr;
          float *ns_f32 = router_bf16_ ? nullptr : S.skip;
          if (!is_moe && !next_is_moe)
            k_write_streams_and_next<false, false>(*S.q, S.streams, b.hc_ffn_mix, b.hc_ffn_write, S.ar_out, nullptr,
                                                   nb.hc_attn_read, nb.attn_norm, nx_f32, S.x_bf16, nullptr, nullptr,
                                                   nullptr, nullptr, rows);
          else if (!is_moe && next_is_moe)
            k_write_streams_and_next<false, true>(*S.q, S.streams, b.hc_ffn_mix, b.hc_ffn_write, S.ar_out, nullptr,
                                                  nb.hc_attn_read, nb.attn_norm, nx_f32, S.x_bf16, nb.hc_moe_read,
                                                  nb.ffn_pre_exp_norm, ns_f32, S.skip_bf16, rows);
          else if (is_moe && !next_is_moe)
            k_write_streams_and_next<true, false>(*S.q, S.streams, b.hc_ffn_mix, b.hc_ffn_write, S.ar_out, S.routed,
                                                  nb.hc_attn_read, nb.attn_norm, nx_f32, S.x_bf16, nullptr, nullptr,
                                                  nullptr, nullptr, rows);
          else
            k_write_streams_and_next<true, true>(*S.q, S.streams, b.hc_ffn_mix, b.hc_ffn_write, S.ar_out, S.routed,
                                                 nb.hc_attn_read, nb.attn_norm, nx_f32, S.x_bf16, nb.hc_moe_read,
                                                 nb.ffn_pre_exp_norm, ns_f32, S.skip_bf16, rows);
        } else if (fuse_head_here) {
          if (is_moe)
            k_write_streams_and_next<true, false>(*S.q, S.streams, b.hc_ffn_mix, b.hc_ffn_write, S.ar_out, S.routed,
                                                  S.hc_head_read, S.output_norm, hf32, S.head_x_bf16, nullptr,
                                                  nullptr, nullptr, nullptr, rows);
          else
            k_write_streams_and_next<false, false>(*S.q, S.streams, b.hc_ffn_mix, b.hc_ffn_write, S.ar_out, nullptr,
                                                   S.hc_head_read, S.output_norm, hf32, S.head_x_bf16, nullptr,
                                                   nullptr, nullptr, nullptr, rows);
          head_pre_read = true;
        } else {
          if (is_moe)
            k_add_moe_and_write_streams(*S.q, S.streams, b.hc_ffn_mix, b.hc_ffn_write, S.ar_out, S.routed, rows);
          else
            k_write_streams_bf16(*S.q, S.streams, b.hc_ffn_mix, b.hc_ffn_write, S.ar_out, rows);
          if (capture_mtp_h && !has_next && i + 1 == layer_hi)
            k_read_streams_rms_bf16(*S.q, S.streams, S.hc_head_read, S.output_norm, hf32, nullptr, rows);
        }
      }
      if (prof_ && (prefill || dec_prof_) && !graph_mode) { prof_sync_all(); prof_acc_.streams += prof_now_ms() - ar2_t0; }
      capture_block_taps(i, rows, prefill);
    }

    // Mandatory Cookbook Phase 7.4 Guard: preserve post-final-norm xn for ALL rows whenever cap_on_ == true.
    if (cap_on_ && layer_hi == 40) {
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        k_read_streams_rms_bf16(*S.q, S.streams, S.hc_head_read, S.output_norm, nullptr, S.cap_head_d, rows);
      }
      cap_rows_ = rows;
    }

    if (run_head && layer_hi == 40) {
      const int hrows = (head_row_off >= 0) ? 1 : rows;
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        if (!head_pre_read) {
          const float *st = (head_row_off >= 0) ? (S.streams + size_t(head_row_off) * kDim * 3) : S.streams;
          k_read_streams_rms_bf16(*S.q, st, S.hc_head_read, S.output_norm, nullptr, S.head_x_bf16, hrows);
        }
        static const bool lm_stream = env_flag("XEN_NEMO_LM_STREAM", false);
        run_mat_bf16(S, S.lm_head, S.head_x_bf16, S.logits_d, hrows, false, /*allow_stream=*/lm_stream);
        k_pick_rows(*S.q, S.logits_d, hrows, vpc_, S.pick_scratch, S.winners_d);
      }
    }
  }

  // ---------- Native 3-Step MTP Drafter (EP-sharded across all C cards!) ----------
  void mtp_project_all(int h_arg, int h_mode, const int32_t *tokens, int rows, bool prefill) {
    // h_mode: 0 = mtp_work_prev(S) + size_t(h_arg)*kDim, 1 = mtp_slot_hist(S, h_arg), 2 = S.mtp_rec
    stage_tokens_host(tokens, rows);
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.q->memcpy(S.emb_d, emb_host_pinned_, size_t(rows) * kDim * sizeof(uint16_t)).wait_and_throw();
    }
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      const float *hptr = (h_mode == 2) ? S.mtp_rec
                        : (h_mode == 1) ? mtp_slot_hist(S, h_arg)
                                        : (mtp_work_prev(S) + size_t(h_arg) * kDim);
      k_mtp_project_concat_bf16(*S.q, S.emb_d, hptr, S.mtp_enorm, S.mtp_hnorm, S.mtp_concat_bf16, rows);
      run_mat_bf16(S, S.mtp_eh_proj, S.mtp_concat_bf16, S.mtp_res, rows, prefill);
      k_rms_f32_to_f32_bf16(*S.q, S.mtp_res, S.mtp_blk.attn_norm, S.x, S.x_bf16, rows);
    }
  }

  // Contiguous staging layout: mtp_work_prev[0] = h[pos-1], mtp_work_prev[1..rows] == mtp_work_cur[0..rows-1] = h[pos..pos+rows-1].
  // Chunk pos=0 writes MTP KV[0..rows-2]; subsequent chunk pos=m writes MTP KV[m-1..m+rows-2] with zero overlap.
  void mtp_prime(int slot, int pos, const int32_t *tokens, int rows) {
    const int skip = (pos == 0) ? 1 : 0;
    const int start = pos - 1 + skip;
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      if (!skip)
        S.q->memcpy(mtp_work_prev(S), mtp_slot_hist(S, slot), kDim * sizeof(float));
    }
    if (rows > skip) {
      const int nr = rows - skip;
      mtp_project_all(skip, 0, tokens + skip, nr, nr > 4);
      const size_t base_off = kv_base(slot);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &b = S.mtp_blk;
        run_mat_bf16(S, b.attn_kv, S.x_bf16, S.dsa_kv, nr, nr > 4);
        if (kv_mode_ == arch::nemochonk::KvMode::int4)
          k_int4_kv_append_d(*S.q, b.int4_kv.slice(base_off), S.dsa_kv, S.dsa_kv + kDsaDim, nullptr, start, nr, 2 * kDsaDim);
        else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4)
          k_packed_kv_append_d(*S.q, b.packed_kv.slice(base_off), S.dsa_kv, S.dsa_kv + kDsaDim, nullptr, start, nr, 2 * kDsaDim);
        else
          k_half_kv_append_d(*S.q, b.half_kv.slice(base_off), S.dsa_kv, S.dsa_kv + kDsaDim, nullptr, start, nr, 2 * kDsaDim);
        run_mat_bf16(S, b.idx_k, S.x_bf16, S.dsa_idx_k, nr, nr > 4);
        if (kv_mode_ == arch::nemochonk::KvMode::int4)
          k_layer_norm_fp8_d(*S.q, S.dsa_idx_k, b.idx_k_norm_w, b.idx_k_norm_b, b.index_keys_fp8, nullptr,
                             base_off + size_t(start), nr);
        else
          k_layer_norm_d<kIdxDim>(*S.q, S.dsa_idx_k, b.idx_k_norm_w, b.idx_k_norm_b,
                                  b.index_keys + (base_off + size_t(start)) * kIdxDim, nullptr, nr);
      }
    }
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.q->memcpy(mtp_slot_hist(S, slot), mtp_work_prev(S) + size_t(rows) * kDim, kDim * sizeof(float));
    }
  }

  // Prime one slot from row `row_idx` of mtp_work_cur(S) produced by a batched multi-slot pass.
  // Never writes to mtp_work_cur(S), so sequential calls for row_idx = 0..n_seqs-1 are non-aliasing.
  void mtp_prime_row(int slot, int pos, int32_t token, int row_idx) {
    if (pos > 0) {
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        S.q->memcpy(mtp_work_prev(S), mtp_slot_hist(S, slot), kDim * sizeof(float));
      }
      mtp_project_all(0, 0, &token, 1, false);
      const size_t base_off = kv_base(slot);
      const int start = pos - 1;
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &b = S.mtp_blk;
        run_mat_bf16(S, b.attn_kv, S.x_bf16, S.dsa_kv, 1, false);
        if (kv_mode_ == arch::nemochonk::KvMode::int4)
          k_int4_kv_append_d(*S.q, b.int4_kv.slice(base_off), S.dsa_kv, S.dsa_kv + kDsaDim, nullptr, start, 1, 2 * kDsaDim);
        else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4)
          k_packed_kv_append_d(*S.q, b.packed_kv.slice(base_off), S.dsa_kv, S.dsa_kv + kDsaDim, nullptr, start, 1, 2 * kDsaDim);
        else
          k_half_kv_append_d(*S.q, b.half_kv.slice(base_off), S.dsa_kv, S.dsa_kv + kDsaDim, nullptr, start, 1, 2 * kDsaDim);
        run_mat_bf16(S, b.idx_k, S.x_bf16, S.dsa_idx_k, 1, false);
        if (kv_mode_ == arch::nemochonk::KvMode::int4)
          k_layer_norm_fp8_d(*S.q, S.dsa_idx_k, b.idx_k_norm_w, b.idx_k_norm_b, b.index_keys_fp8, nullptr,
                             base_off + size_t(start), 1);
        else
          k_layer_norm_d<kIdxDim>(*S.q, S.dsa_idx_k, b.idx_k_norm_w, b.idx_k_norm_b,
                                  b.index_keys + (base_off + size_t(start)) * kIdxDim, nullptr, 1);
      }
    }
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.q->memcpy(mtp_slot_hist(S, slot), mtp_work_cur(S) + size_t(row_idx) * kDim, kDim * sizeof(float));
    }
  }

  std::vector<int32_t> mtp_propose(int slot, int32_t token, int count) {
    ensure(has_mtp_ && depth_ > 0 && slot >= 0 && slot < num_slots_, "invalid mtp_propose");
    const int p = slot_pos_[static_cast<size_t>(slot)];
    ensure(p > 0 && count >= 0 && count <= depth_, "invalid mtp count");
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> res;
    for (int step_i = 0; step_i < count && p + step_i + 1 < ctx_; ++step_i) {
      const int mpos = p - 1 + step_i;
      if (step_i == 0)
        mtp_project_all(slot, 1, &token, 1, false);
      else
        mtp_project_all(0, 2, &token, 1, false);

      // 1. MTP DSA + AllReduce + residual add
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        submit_dsa_branch(S, S.mtp_blk, slot, mpos, 1, false, false, 0);
      }
      allreduce(1, kDim);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &b = S.mtp_blk;
        k_add_bf16_inplace(*S.q, S.mtp_res, S.ar_out, kDim);
        k_rms_f32_to_f32_bf16(*S.q, S.mtp_res, b.ffn_pre_exp_norm, S.skip, S.skip_bf16, 1);
        k_rms_f32_to_f32_bf16(*S.q, S.mtp_res, b.ffn_norm, S.x, S.x_bf16, 1);
        submit_card_ffn_pre(S, b, 1, false);
      }
      // 2. MTP MoE AllReduce + latent_up + residual add + shared_head_norm + lm_head
      allreduce(1, kDim + kLatent);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &b = S.mtp_blk;
        k_rms_moe_reduced_bf16(*S.q, S.ar_out, b.ffn_routed_norm, S.red_bf16, 1);
        run_mat_bf16(S, b.ffn_latent_up, S.red_bf16, S.routed, 1, false);
        k_add_bf16_and_f32_inplace(*S.q, S.mtp_res, S.ar_out, S.routed, 1);
        k_rms_f32_to_f32_bf16(*S.q, S.mtp_res, S.mtp_head_norm, S.mtp_rec, S.head_x_bf16, 1);
        run_mat_bf16(S, S.lm_head, S.head_x_bf16, S.logits_d, 1, false);
      }
      winners_ready_rows_ = 0;
      cached_picks_rows_ = 0;
      merge_picks(1, &token);
      res.push_back(token);
    }
    if (!res.empty())
      draft_time_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    logits_ready_ = false;
    winners_ready_rows_ = 0;
    cached_picks_rows_ = 0;
    return res;
  }

  void ensure_logits_ready() {
    if (logits_ready_)
      return;
    ensure(pending_row_ >= 0 && pending_slot_ >= 0, "prefill_pick/logits without prefill");
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      k_read_streams_rms_bf16(*S.q, S.streams + size_t(pending_row_) * kDim * 3, S.hc_head_read, S.output_norm,
                              nullptr, S.head_x_bf16, 1);
      run_mat_bf16(S, S.lm_head, S.head_x_bf16, S.logits_d, 1, false);
      k_pick_rows(*S.q, S.logits_d, 1, vpc_, S.pick_scratch, S.winners_d);
    }
    last_rows_ = 1;
    logits_ready_ = true;
    winners_ready_rows_ = 1;
    cached_picks_rows_ = 0;
  }

  void merge_picks_with_max(int rows, int32_t *out, float *max_out) {
    if (winners_ready_rows_ < rows) {
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        k_pick_rows(*S.q, S.logits_d, rows, vpc_, S.pick_scratch, S.winners_d);
      }
      winners_ready_rows_ = rows;
    }
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.q->memcpy(S.winners_host, S.winners_d, size_t(rows) * sizeof(Winner));
    }
    for (int c = 0; c < C_; ++c)
      cs_[static_cast<size_t>(c)].q->wait_and_throw();
    for (int r = 0; r < rows; ++r) {
      float best_v = -std::numeric_limits<float>::infinity();
      int32_t best_id = -1;
      for (int c = 0; c < C_; ++c) {
        const Winner &w = cs_[static_cast<size_t>(c)].winners_host[r];
        ensure(w.id >= 0, "non-finite logit");
        const int32_t gid = c * vpc_ + w.id;
        if (w.score > best_v || (w.score == best_v && (best_id < 0 || gid < best_id))) {
          best_v = w.score;
          best_id = gid;
        }
      }
      out[r] = best_id;
      if (max_out) max_out[r] = best_v;
    }
  }

  void merge_picks(int rows, int32_t *out) { merge_picks_with_max(rows, out, nullptr); }

  void alloc_dsa_block_kv(CardState &S, TpBlock &B) {
    const size_t total_tok = kv_total();
    if (kv_mode_ == arch::nemochonk::KvMode::int4) {
      B.int4_kv.keys = S.alloc<uint8_t>(total_tok * 128);
      B.int4_kv.values = S.alloc<uint8_t>(total_tok * 128);
      B.int4_kv.ks = S.alloc<bf16>(total_tok * 4);
      B.int4_kv.vs = S.alloc<bf16>(total_tok * 4);
      B.index_keys_fp8 = S.alloc<uint8_t>(total_tok * kIdxDim);
    } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
      B.packed_kv.keys = S.alloc<int8_t>(total_tok * kDsaDim);
      B.packed_kv.values = S.alloc<uint8_t>(total_tok * 128);
      B.packed_kv.ks = S.alloc<float>(total_tok);
      B.packed_kv.vs = S.alloc<bf16>(total_tok * 8);
      B.index_keys = S.alloc<sycl::half>(total_tok * kIdxDim);
    } else {
      B.half_kv.keys = S.alloc<sycl::half>(total_tok * kDsaDim);
      B.half_kv.values = S.alloc<sycl::half>(total_tok * kDsaDim);
      B.index_keys = S.alloc<sycl::half>(total_tok * kIdxDim);
    }
  }

  // ---------- Load MTP Sidecar (nemochonk-mxfp4-v1 OR legacy mtp.bin/mtp.tsv) ----------
  void load_mtp_sidecar(const std::string &mtp_dir, bool use_int8, bool use_int8_full) {
    const int lh_dsa = kDsaHeadsTotal / C_;
    auto upload_f32 = [](CardState &S, const void *src, size_t count) -> float * {
      float *dst = S.alloc<float>(count);
      S.upload_bytes(dst, src, count * sizeof(float));
      return dst;
    };

    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.has_mtp = true;
      S.mtp_blk.id = 41;
      S.mtp_blk.is_dsa = true;
      S.mtp_blk.has_ffn = true;
      S.mtp_blk.is_moe = true;
      alloc_dsa_block_kv(S, S.mtp_blk);
      S.mtp_concat_bf16 = S.alloc<bf16>(size_t(batch_) * 2 * kDim);
      S.mtp_res = S.alloc<float>(size_t(batch_) * kDim);
      S.mtp_rec = S.alloc<float>(kDim);
      S.mtp_hist = S.alloc<float>((size_t(num_slots_) + 1 + size_t(batch_)) * kDim);
      S.q->memset(S.mtp_hist, 0, (size_t(num_slots_) + 1 + size_t(batch_)) * kDim * sizeof(float)).wait_and_throw();
    }

    const std::filesystem::path mp(mtp_dir);
    if (std::filesystem::exists(mp / "mtp-dense.safetensors")) {
      SafetensorsFile df((mp / "mtp-dense.safetensors").string());
      SafetensorsFile ef((mp / "mtp-experts-mxfp4.safetensors").string());
      auto get_f32 = [&](const std::string &k) -> const float * {
        const auto &t = df.at(k);
        ensure(t.dtype == "F32", "MTP expected F32: " + k);
        return reinterpret_cast<const float *>(t.ptr);
      };
      auto get_mat_bf16 = [&](const std::string &k, int rows, int cols, std::vector<uint16_t> &out) {
        if (df.has(k + ".q8_0")) {
          const auto &t = df.at(k + ".q8_0");
          decode_q8_0_to_bf16(t.ptr, rows, cols, out);
        } else {
          const auto &t = df.at(k);
          ensure(t.dtype == "BF16" && t.nbytes == size_t(rows) * cols * 2, "MTP BF16 mismatch: " + k);
          out.resize(size_t(rows) * cols);
          std::memcpy(out.data(), t.ptr, t.nbytes);
        }
      };

      std::vector<uint16_t> m_eh, m_q, m_k, m_v, m_o, m_iqb, m_ik, m_ip, m_ld, m_lu, m_su, m_sd, m_rg;
      get_mat_bf16("mtp_linear.weight", kDim, 2 * kDim, m_eh);
      get_mat_bf16("mtp_layers.0.attention.wq.weight", kDsaHeadsTotal * kDsaDim, kDim, m_q);
      get_mat_bf16("mtp_layers.0.attention.wk.weight", kDsaDim, kDim, m_k);
      get_mat_bf16("mtp_layers.0.attention.wv.weight", kDsaDim, kDim, m_v);
      get_mat_bf16("mtp_layers.0.attention.wo.weight", kDim, kDsaHeadsTotal * kDsaDim, m_o);
      get_mat_bf16("mtp_layers.0.attention.indexer.wq_b.weight", kIdxHeads * kIdxDim, kDim, m_iqb);
      get_mat_bf16("mtp_layers.0.attention.indexer.wk.weight", kIdxDim, kDim, m_ik);
      get_mat_bf16("mtp_layers.0.attention.indexer.weights_proj.weight", kIdxHeads, kDim, m_ip);
      get_mat_bf16("mtp_layers.0.routed_expert_down_proj.weight", kLatent, kDim, m_ld);
      get_mat_bf16("mtp_layers.0.routed_expert_up_proj.weight", kDim, kLatent, m_lu);
      get_mat_bf16("mtp_layers.0.shared_experts.w1.weight", kExpHidden, kDim, m_su);
      get_mat_bf16("mtp_layers.0.shared_experts.w2.weight", kDim, kExpHidden, m_sd);
      get_mat_bf16("mtp_layers.0.gate.weight", kExperts, kDim, m_rg);

      std::vector<float> rg_f32;
      if (!router_bf16_) {
        rg_f32.resize(size_t(kExperts) * kDim);
        for (size_t i = 0; i < rg_f32.size(); ++i)
          rg_f32[i] = kernels::bf16_value(m_rg[i]);
      }

      std::vector<uint16_t> tmp;
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &B = S.mtp_blk;
        S.mtp_enorm = upload_f32(S, get_f32("mtp_norm_e.weight"), kDim);
        S.mtp_hnorm = upload_f32(S, get_f32("mtp_norm_h.weight"), kDim);
        S.mtp_head_norm = upload_f32(S, get_f32("mtp_norm.weight"), kDim);
        pack_and_upload_mat(S, m_eh.data(), kDim, 2 * kDim, use_int8, S.mtp_eh_proj);

        B.attn_norm = upload_f32(S, get_f32("mtp_layers.0.attention_norm.weight"), kDim);
        B.ffn_norm = upload_f32(S, get_f32("mtp_layers.0.ffn_norm.weight"), kDim);
        B.ffn_pre_exp_norm = upload_f32(S, get_f32("mtp_layers.0.shortcut_moe_pre_norm.weight"), kDim);
        B.ffn_routed_norm = upload_f32(S, get_f32("mtp_layers.0.routed_expert_norm.weight"), kLatent);
        B.exp_bias = upload_f32(S, get_f32("mtp_layers.0.router_biases"), kExperts);
        B.idx_k_norm_w = upload_f32(S, get_f32("mtp_layers.0.attention.indexer.k_norm.weight"), kIdxDim);
        B.idx_k_norm_b = upload_f32(S, get_f32("mtp_layers.0.attention.indexer.k_norm.bias"), kIdxDim);
        B.idx_q_norm_w = upload_f32(S, get_f32("mtp_layers.0.attention.indexer.q_input_norm.weight"), kDim);
        B.idx_q_norm_b = upload_f32(S, get_f32("mtp_layers.0.attention.indexer.q_input_norm.bias"), kDim);

        pack_and_upload_mat(S, m_q.data() + size_t(c) * lh_dsa * kDsaDim * kDim, lh_dsa * kDsaDim, kDim, use_int8, B.attn_q);
        {
          std::vector<uint16_t> kv_cat(size_t(2 * kDsaDim) * kDim);
          std::memcpy(kv_cat.data(), m_k.data(), size_t(kDsaDim) * kDim * 2);
          std::memcpy(kv_cat.data() + size_t(kDsaDim) * kDim, m_v.data(), size_t(kDsaDim) * kDim * 2);
          pack_and_upload_mat(S, kv_cat.data(), 2 * kDsaDim, kDim, use_int8, B.attn_kv);
        }
        slice_col_bf16(m_o.data(), kDim, kDsaHeadsTotal * kDsaDim, c * lh_dsa * kDsaDim, lh_dsa * kDsaDim, tmp);
        pack_and_upload_mat(S, tmp.data(), kDim, lh_dsa * kDsaDim, use_int8, B.attn_output);

        pack_and_upload_mat(S, m_iqb.data(), kIdxHeads * kIdxDim, kDim, false, B.idx_q_b);
        pack_and_upload_mat(S, m_ik.data(), kIdxDim, kDim, false, B.idx_k);
        std::vector<float> ip_f32(size_t(kIdxHeads) * kDim);
        for (size_t z = 0; z < ip_f32.size(); ++z) ip_f32[z] = kernels::bf16_value(m_ip[z]);
        B.idx_proj = upload_f32(S, ip_f32.data(), ip_f32.size());

        pack_and_upload_mat(S, m_ld.data(), kLatent, kDim, use_int8, B.ffn_latent_down);
        pack_and_upload_mat(S, m_lu.data(), kDim, kLatent, use_int8, B.ffn_latent_up);
        const int ln = kExpHidden / C_;
        pack_and_upload_mat(S, m_su.data() + size_t(c) * ln * kDim, ln, kDim, use_int8_full, B.ffn_up);
        slice_col_bf16(m_sd.data(), kDim, kExpHidden, c * ln, ln, tmp);
        pack_and_upload_mat(S, tmp.data(), kDim, ln, use_int8_full, B.ffn_down);

        if (!router_bf16_) B.router_f32 = upload_f32(S, rg_f32.data(), rg_f32.size());
        pack_and_upload_mat(S, m_rg.data(), kExperts, kDim, false, B.router_hi);
      }

      auto load_mtp_exp = [&](bool is_up) {
        const int ne = kExperts / C_;
        const int n = is_up ? kExpHidden : kLatent;
        const int k = is_up ? kLatent : kExpHidden;
        constexpr int batch = 8;
        for (int c = 0; c < C_; ++c) {
          auto &ew = is_up ? cs_[static_cast<size_t>(c)].mtp_blk.exp_up : cs_[static_cast<size_t>(c)].mtp_blk.exp_down;
          ew.mxfp4 = true;
          ew.codes = cs_[static_cast<size_t>(c)].alloc<uint8_t>(size_t(ne) * kW4Codes);
          ew.scales_u8 = cs_[static_cast<size_t>(c)].alloc<uint8_t>(size_t(ne) * kXf4Scales);
        }
        std::vector<uint8_t> codes(batch * kW4Codes), scales(batch * kXf4Scales);
        std::vector<uint32_t> words(kW4Codes / 4);
        const std::string sfx = is_up ? ".w1" : ".w2";
        for (int base = 0; base < kExperts; base += batch) {
          const int owner = base / ne;
          const int local_base = base % ne;
          for (int i = 0; i < batch; ++i) {
            const std::string stem = "mtp_layers.0.experts." + std::to_string(base + i) + sfx;
            const auto &tw = ef.at(stem + ".weight");
            const auto &ts = ef.at(stem + ".weight_scale");
            ensure(tw.nbytes == kW4Codes && ts.nbytes == kXf4Scales, "bad MTP MXFP4: " + stem);
            std::memcpy(words.data(), tw.ptr, kW4Codes);
            for (int row = 0; row < n; ++row) {
              const uint8_t *srow = ts.ptr + size_t(row) * (k / 32);
              for (int blk = 0; blk < k / 32; ++blk)
                scales[size_t(i) * kXf4Scales + size_t(blk) * n + row] = srow[blk];
            }
            kernels::pack_w4_ct_rows(words.data(), n, k, 0, n, codes.data() + size_t(i) * kW4Codes);
          }
          auto &cs = cs_[static_cast<size_t>(owner)];
          auto &ew = is_up ? cs.mtp_blk.exp_up : cs.mtp_blk.exp_down;
          cs.upload_bytes_2(ew.codes + size_t(local_base) * kW4Codes, codes.data(), codes.size(),
                            ew.scales_u8 + size_t(local_base) * kXf4Scales, scales.data(), scales.size());
        }
      };
      load_mtp_exp(true);
      load_mtp_exp(false);
    } else {
      // Legacy mtp.bin + mtp.tsv
      MappedFile mbin((mp / "mtp.bin").string());
      std::ifstream tf((mp / "mtp.tsv").string());
      ensure(tf.is_open(), "cannot open " + (mp / "mtp.tsv").string());
      std::unordered_map<std::string, Spec> ms;
      Spec s;
      while (tf >> s.key >> s.type >> s.k >> s.n >> s.e >> s.offset >> s.bytes)
        ms[s.key] = s;
      auto rptr = [&](const std::string &k) -> const uint8_t * {
        auto it = ms.find(k);
        ensure(it != ms.end(), "missing mtp.tsv key: " + k);
        return mbin.data + it->second.offset;
      };
      std::vector<uint16_t> tmp;
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &B = S.mtp_blk;
        S.mtp_enorm = upload_f32(S, rptr("nextn.enorm.weight"), kDim);
        S.mtp_hnorm = upload_f32(S, rptr("nextn.hnorm.weight"), kDim);
        S.mtp_head_norm = upload_f32(S, rptr("nextn.shared_head_norm.weight"), kDim);
        pack_and_upload_mat(S, reinterpret_cast<const uint16_t *>(rptr("nextn.eh_proj.weight")), kDim, 2 * kDim,
                            use_int8, S.mtp_eh_proj);
        B.attn_norm = upload_f32(S, rptr("attn_norm.weight"), kDim);
        B.ffn_norm = upload_f32(S, rptr("ffn_norm.weight"), kDim);
        B.ffn_pre_exp_norm = upload_f32(S, rptr("ffn_pre_exp_norm.weight"), kDim);
        B.ffn_routed_norm = upload_f32(S, rptr("ffn_routed_norm.weight"), kLatent);
        B.exp_bias = upload_f32(S, rptr("exp_probs_b.bias"), kExperts);
        B.idx_k_norm_w = upload_f32(S, rptr("indexer.k_norm.weight"), kIdxDim);
        B.idx_k_norm_b = upload_f32(S, rptr("indexer.k_norm.bias"), kIdxDim);
        B.idx_q_norm_w = upload_f32(S, rptr("indexer.q_norm.weight"), kDim);
        B.idx_q_norm_b = upload_f32(S, rptr("indexer.q_norm.bias"), kDim);

        pack_and_upload_mat(S, reinterpret_cast<const uint16_t *>(rptr("attn_q.weight")) + size_t(c) * lh_dsa * kDsaDim * kDim,
                            lh_dsa * kDsaDim, kDim, use_int8, B.attn_q);
        {
          std::vector<uint16_t> kv_cat(size_t(2 * kDsaDim) * kDim);
          std::memcpy(kv_cat.data(), rptr("attn_k.weight"), size_t(kDsaDim) * kDim * 2);
          std::memcpy(kv_cat.data() + size_t(kDsaDim) * kDim, rptr("attn_v.weight"), size_t(kDsaDim) * kDim * 2);
          pack_and_upload_mat(S, kv_cat.data(), 2 * kDsaDim, kDim, use_int8, B.attn_kv);
        }
        slice_col_bf16(reinterpret_cast<const uint16_t *>(rptr("attn_output.weight")), kDim, kDsaHeadsTotal * kDsaDim,
                       c * lh_dsa * kDsaDim, lh_dsa * kDsaDim, tmp);
        pack_and_upload_mat(S, tmp.data(), kDim, lh_dsa * kDsaDim, use_int8, B.attn_output);

        pack_and_upload_mat(S, reinterpret_cast<const uint16_t *>(rptr("indexer.attn_q_b.weight")), kIdxHeads * kIdxDim, kDim,
                            false, B.idx_q_b);
        pack_and_upload_mat(S, reinterpret_cast<const uint16_t *>(rptr("indexer.attn_k.weight")), kIdxDim, kDim, false, B.idx_k);
        B.idx_proj = upload_f32(S, rptr("indexer.proj.weight"), size_t(kIdxHeads) * kDim);

        pack_and_upload_mat(S, reinterpret_cast<const uint16_t *>(rptr("ffn_latent_down.weight")), kLatent, kDim, use_int8,
                            B.ffn_latent_down);
        pack_and_upload_mat(S, reinterpret_cast<const uint16_t *>(rptr("ffn_latent_up.weight")), kDim, kLatent, use_int8,
                            B.ffn_latent_up);
        const int ln = kExpHidden / C_;
        pack_and_upload_mat(S, reinterpret_cast<const uint16_t *>(rptr("ffn_up_shexp.weight")) + size_t(c) * ln * kDim,
                            ln, kDim, use_int8_full, B.ffn_up);
        slice_col_bf16(reinterpret_cast<const uint16_t *>(rptr("ffn_down_shexp.weight")), kDim, kExpHidden, c * ln, ln, tmp);
        pack_and_upload_mat(S, tmp.data(), kDim, ln, use_int8_full, B.ffn_down);

        const float *rf = reinterpret_cast<const float *>(rptr("ffn_gate_inp.weight"));
        if (!router_bf16_) B.router_f32 = upload_f32(S, rf, size_t(kExperts) * kDim);
        std::vector<uint16_t> rhi(size_t(kExperts) * kDim);
        for (size_t i = 0; i < rhi.size(); ++i) rhi[i] = kernels::bf16_bits(rf[i]);
        pack_and_upload_mat(S, rhi.data(), kExperts, kDim, false, B.router_hi);
      }
      // Load legacy GGUF-layout MXFP4 experts for MTP
      auto load_mtp_gguf_exp = [&](bool is_up, const uint8_t *gguf_stack) {
        const int ne = kExperts / C_;
        const int n = is_up ? kExpHidden : kLatent;
        const int k = is_up ? kLatent : kExpHidden;
        constexpr int batch = 8;
        for (int c = 0; c < C_; ++c) {
          auto &ew = is_up ? cs_[static_cast<size_t>(c)].mtp_blk.exp_up : cs_[static_cast<size_t>(c)].mtp_blk.exp_down;
          ew.mxfp4 = true;
          ew.codes = cs_[static_cast<size_t>(c)].alloc<uint8_t>(size_t(ne) * kW4Codes);
          ew.scales_u8 = cs_[static_cast<size_t>(c)].alloc<uint8_t>(size_t(ne) * kXf4Scales);
        }
        std::vector<uint8_t> codes(batch * kW4Codes), scales(batch * kXf4Scales);
        std::vector<uint32_t> words(kW4Codes / 4);
        for (int base = 0; base < kExperts; base += batch) {
          const int owner = base / ne;
          const int local_base = base % ne;
          for (int i = 0; i < batch; ++i) {
            const uint8_t *ebase = gguf_stack + size_t(base + i) * kXf4GgufExpertBytes;
            for (int row = 0; row < n; ++row) {
              const uint8_t *rp = ebase + size_t(row) * (k / 32) * 17;
              for (int blk = 0; blk < k / 32; ++blk) {
                const uint8_t *p = rp + blk * 17;
                scales[size_t(i) * kXf4Scales + size_t(blk) * n + row] = p[0];
                uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                for (int j = 0; j < 8; ++j) {
                  w0 |= uint32_t(p[1 + j] & 15u) << (4 * j);
                  w1 |= uint32_t(p[1 + 8 + j] & 15u) << (4 * j);
                  w2 |= uint32_t(p[1 + j] >> 4) << (4 * j);
                  w3 |= uint32_t(p[1 + 8 + j] >> 4) << (4 * j);
                }
                uint32_t *dst = words.data() + size_t(row) * (k / 8) + size_t(blk) * 4;
                dst[0] = w0; dst[1] = w1; dst[2] = w2; dst[3] = w3;
              }
            }
            kernels::pack_w4_ct_rows(words.data(), n, k, 0, n, codes.data() + size_t(i) * kW4Codes);
          }
          auto &cs = cs_[static_cast<size_t>(owner)];
          auto &ew = is_up ? cs.mtp_blk.exp_up : cs.mtp_blk.exp_down;
          cs.upload_bytes_2(ew.codes + size_t(local_base) * kW4Codes, codes.data(), codes.size(),
                            ew.scales_u8 + size_t(local_base) * kXf4Scales, scales.data(), scales.size());
        }
      };
      load_mtp_gguf_exp(true, rptr("ffn_up_exps.weight"));
      load_mtp_gguf_exp(false, rptr("ffn_down_exps.weight"));
    }
    has_mtp_ = true;
    ensure_verify_tapes((num_slots_ > 1 && multi_draft_cap_ > 0) ? arch::nemochonk::kMaxMultiVerifyRows : 4);
  }

  // ---------- Pack loader (nemochonk-{mxfp4,iq}-v1: trunk.safetensors + 28x experts-{mxfp4,iq}-L*.safetensors) ----------
  // On-load INT4 g128 RTN lm_head for DBlaze-2 drafter only (target verify lm_head stays exact INT8!)
  void pack_and_upload_w4_head(CardState &S, const uint16_t *bf16_rows, int n, int k) {
    ensure((n % 16) == 0 && (k % kernels::kW4Group) == 0, "w4 draft lm_head shape must align to 16 x 128");
    const size_t words_per_row = static_cast<size_t>(k / 8);
    const size_t groups_per_row = static_cast<size_t>(k / kernels::kW4Group);
    std::vector<uint32_t> ctw(static_cast<size_t>(n) * words_per_row);
    std::vector<uint16_t> cts(static_cast<size_t>(n) * groups_per_row);
    const int nthr = std::min<int>(8, std::max<int>(1, env_int("XEN_NEMO_LOAD_THREADS", 12, 1, 40) / std::max(1, C_)));
    std::vector<std::future<void>> futs;
    const int chunk_rows = ((n / nthr) + 15) / 16 * 16;
    for (int r0 = 0; r0 < n; r0 += chunk_rows) {
      const int r1 = std::min(n, r0 + chunk_rows);
      futs.push_back(std::async(std::launch::async, [&, r0, r1]() {
        for (int r = r0; r < r1; ++r) {
          kernels::quantize_w4_row(bf16_rows + static_cast<size_t>(r) * k, k,
                                   ctw.data() + static_cast<size_t>(r) * words_per_row,
                                   cts.data() + static_cast<size_t>(r) * groups_per_row, /*mse=*/false);
        }
      }));
    }
    for (auto &f : futs) f.get();
    const size_t code_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) / 2;
    const size_t scale_elems = static_cast<size_t>(k / kernels::kW4Group) * static_cast<size_t>(n);
    std::vector<uint8_t> packed(code_bytes);
    std::vector<uint16_t> scales(scale_elems);
    futs.clear();
    futs.push_back(std::async(std::launch::async, [&]() {
      kernels::ct_to_gptq_scales(cts.data(), n, k, scales.data());
    }));
    for (int r0 = 0; r0 < n; r0 += chunk_rows) {
      const int r1 = std::min(n, r0 + chunk_rows);
      futs.push_back(std::async(std::launch::async, [&, r0, r1]() {
        kernels::pack_w4_ct_rows(ctw.data(), n, k, r0, r1, packed.data());
      }));
    }
    for (auto &f : futs) f.get();
    S.df_head_w4_codes = S.alloc<uint8_t>(code_bytes);
    S.df_head_w4_scales = S.alloc<sycl::half>(scale_elems);
    S.upload_bytes_2(S.df_head_w4_codes, packed.data(), code_bytes,
                     S.df_head_w4_scales, scales.data(), scale_elems * sizeof(uint16_t));
  }

  void load_pack_weights(const std::string &dir, bool use_int8, bool use_int8_full) {
    SafetensorsFile trunk((std::filesystem::path(dir) / "trunk.safetensors").string());
    is_mixed_pack_ = false;
    is_iq_pack_ = false;
    for (int b_id = 0; b_id < 40; ++b_id) {
      char fn_m[64], fn_i[64];
      std::snprintf(fn_m, sizeof(fn_m), "experts-mixed-L%02d.safetensors", b_id);
      std::snprintf(fn_i, sizeof(fn_i), "experts-iq-L%02d.safetensors", b_id);
      if (std::filesystem::exists(std::filesystem::path(dir) / fn_m))
        is_mixed_pack_ = true;
      if (std::filesystem::exists(std::filesystem::path(dir) / fn_i))
        is_iq_pack_ = true;
    }
    if (is_iq_pack_ || is_mixed_pack_) {
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        S.iq2xxs_grid_d = S.alloc<uint64_t>(256);
        S.iq2s_grid_d = S.alloc<uint64_t>(1024);
        S.iq3s_grid_d = S.alloc<uint32_t>(512);
        S.iq_ksigns_d = S.alloc<uint8_t>(128);
        S.upload_bytes(S.iq2xxs_grid_d, iq::kIq2xxsGrid, sizeof(iq::kIq2xxsGrid));
        S.upload_bytes(S.iq2s_grid_d, iq::kIq2sGrid, sizeof(iq::kIq2sGrid));
        S.upload_bytes(S.iq3s_grid_d, iq::kIq3sGrid, sizeof(iq::kIq3sGrid));
        S.upload_bytes(S.iq_ksigns_d, iq::kSignsIq2xs, sizeof(iq::kSignsIq2xs));
      }
    }
    const int lh_gdp = kGdpHeadsTotal / C_;
    const int lh_dsa = kDsaHeadsTotal / C_;
    const size_t gdp_ch = size_t(lh_gdp) * (4 * kGdpKey + 3 * kGdpVal);
    const size_t gdp_qkvg_n = gdp_ch + size_t(lh_gdp) * kGdpVal;

    auto upload_f32 = [](CardState &S, const void *src, size_t count) -> float * {
      float *dst = S.alloc<float>(count);
      S.upload_bytes(dst, src, count * sizeof(float));
      return dst;
    };

    auto read_dense_bf16 = [&](const std::string &key, int rows, int cols, std::vector<uint16_t> &out) {
      if (trunk.has(key + ".q8_0")) {
        const auto &t = trunk.at(key + ".q8_0");
        decode_q8_0_to_bf16(t.ptr, rows, cols, out);
      } else if (trunk.has(key + ".q6_k")) {
        const auto &tq6 = trunk.at(key + ".q6_k");
        ensure(cols % 256 == 0, "Q6_K cols must be multiple of 256: " + key);
        const size_t rb = size_t(cols / 256) * 210;
        ensure(tq6.nbytes == size_t(rows) * rb, "Q6_K byte size mismatch: " + key);
        out.resize(size_t(rows) * cols);
        std::vector<float> tmp(static_cast<size_t>(cols));
        for (int r = 0; r < rows; ++r) {
          iq::dequant_q6_k_row(tq6.ptr + size_t(r) * rb, tmp.data(), cols);
          uint16_t *dst_r = out.data() + size_t(r) * cols;
          for (int j = 0; j < cols; ++j)
            dst_r[j] = kernels::bf16_bits(tmp[static_cast<size_t>(j)]);
        }
      } else {
        const auto &t = trunk.at(key);
        ensure(t.dtype == "BF16" && t.nbytes == size_t(rows) * cols * 2, "pack dense mismatch: " + key);
        out.resize(size_t(rows) * cols);
        std::memcpy(out.data(), t.ptr, t.nbytes);
      }
    };

    const int threads = env_int("XEN_NEMO_LOAD_THREADS", 12, 1, 40);
    std::atomic<int> next_blk{0};
    std::atomic<bool> failed{false};
    std::string fail_msg;
    std::mutex fail_mtx;

    auto load_block = [&](int b_id) {
      const std::string pfx = "blk." + std::to_string(b_id) + ".";
      const bool is_dsa = trunk.has(pfx + "indexer.attn_k.weight");
      const bool is_moe = trunk.has(pfx + "ffn_gate_inp.weight");
      const bool has_ffn = trunk.has(pfx + "ffn_up.weight.q8_0") || trunk.has(pfx + "ffn_up_shexp.weight.q8_0") ||
                           trunk.has(pfx + "ffn_up.weight.q6_k") || trunk.has(pfx + "ffn_up_shexp.weight.q6_k") ||
                           trunk.has(pfx + "ffn_up.weight") || trunk.has(pfx + "ffn_up_shexp.weight");

      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &B = S.blocks[static_cast<size_t>(b_id)];
        B.id = b_id;
        B.is_dsa = is_dsa;
        B.has_ffn = has_ffn;
        B.is_moe = is_moe;
        if (!is_dsa) {
          B.gdp_history = S.alloc<float>(size_t(num_slots_) * 3 * gdp_ch);
          B.gdp_state = S.alloc<float>(size_t(num_slots_) * lh_gdp * kGdpVal * kGdpKey);
          S.uploader.run_locked([&]() {
            S.q->memset(B.gdp_history, 0, size_t(num_slots_) * 3 * gdp_ch * sizeof(float));
            S.q->memset(B.gdp_state, 0, size_t(num_slots_) * lh_gdp * kGdpVal * kGdpKey * sizeof(float)).wait_and_throw();
          });
        } else {
          alloc_dsa_block_kv(S, B);
        }
      }

      // 1D / small params
      auto upload_param_all = [&](const std::string &name, auto assign_fn) {
        if (!trunk.has(pfx + name)) return;
        const auto &t = trunk.at(pfx + name);
        if (t.dtype == "F16") {
          std::vector<float> vf;
          decode_f16_to_f32(reinterpret_cast<const uint16_t *>(t.ptr), t.nbytes / 2, vf);
          for (int c = 0; c < C_; ++c)
            assign_fn(cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(b_id)],
                      upload_f32(cs_[static_cast<size_t>(c)], vf.data(), vf.size()));
        } else {
          ensure(t.dtype == "F32", "expected F32/F16: " + pfx + name);
          for (int c = 0; c < C_; ++c)
            assign_fn(cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(b_id)],
                      upload_f32(cs_[static_cast<size_t>(c)], t.ptr, t.nbytes / 4));
        }
      };
      upload_param_all("attn_norm.weight", [](TpBlock &b, float *p) { b.attn_norm = p; });
      upload_param_all("ffn_norm.weight", [](TpBlock &b, float *p) { b.ffn_norm = p; });
      upload_param_all("ffn_pre_exp_norm.weight", [](TpBlock &b, float *p) { b.ffn_pre_exp_norm = p; });
      upload_param_all("ffn_routed_norm.weight", [](TpBlock &b, float *p) { b.ffn_routed_norm = p; });
      upload_param_all("hc_attn_read.weight", [](TpBlock &b, float *p) { b.hc_attn_read = p; });
      upload_param_all("hc_attn_write.weight", [](TpBlock &b, float *p) { b.hc_attn_write = p; });
      upload_param_all("hc_attn_mix.weight", [](TpBlock &b, float *p) { b.hc_attn_mix = p; });
      upload_param_all("hc_ffn_read.weight", [](TpBlock &b, float *p) { b.hc_ffn_read = p; });
      upload_param_all("hc_ffn_write.weight", [](TpBlock &b, float *p) { b.hc_ffn_write = p; });
      upload_param_all("hc_ffn_mix.weight", [](TpBlock &b, float *p) { b.hc_ffn_mix = p; });
      upload_param_all("hc_moe_read.weight", [](TpBlock &b, float *p) { b.hc_moe_read = p; });
      upload_param_all("exp_probs_b.bias", [](TpBlock &b, float *p) { b.exp_bias = p; });

      std::vector<uint16_t> tmp;
      if (!is_dsa) {
        std::vector<uint16_t> mq, mk, mv, mg, ma, mb, mo;
        read_dense_bf16(pfx + "attn_q.weight", kGdpHeadsTotal * kGdpKey, kDim, mq);
        read_dense_bf16(pfx + "attn_k.weight", kGdpUpdates * kGdpHeadsTotal * kGdpKey, kDim, mk);
        read_dense_bf16(pfx + "attn_v.weight", kGdpUpdates * kGdpHeadsTotal * kGdpVal, kDim, mv);
        read_dense_bf16(pfx + "attn_gate.weight", kGdpHeadsTotal * kGdpVal, kDim, mg);
        read_dense_bf16(pfx + "ssm_alpha.weight", kGdpHeadsTotal, kDim, ma);
        read_dense_bf16(pfx + "ssm_beta.weight", kGdpUpdates * kGdpHeadsTotal, kDim, mb);
        read_dense_bf16(pfx + "attn_output.weight", kDim, kGdpHeadsTotal * kGdpVal, mo);

        const float *pa = reinterpret_cast<const float *>(trunk.at(pfx + "ssm_a.weight").ptr);
        const float *pdt = reinterpret_cast<const float *>(trunk.at(pfx + "ssm_dt.bias").ptr);
        const float *pnorm = reinterpret_cast<const float *>(trunk.at(pfx + "ssm_norm.weight").ptr);
        const float *pconv = reinterpret_cast<const float *>(trunk.at(pfx + "ssm_conv1d.weight").ptr);

        std::vector<uint16_t> qkvg_buf(gdp_qkvg_n * kDim);
        std::vector<uint16_t> ab_buf(size_t(4 * lh_gdp) * kDim);
        const size_t lq_rows = size_t(lh_gdp) * kGdpKey;
        const size_t lv_rows = size_t(lh_gdp) * kGdpVal;
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          auto &B = S.blocks[static_cast<size_t>(b_id)];
          const int h0 = c * lh_gdp;
          uint16_t *dst = qkvg_buf.data();
          std::memcpy(dst, mq.data() + size_t(c) * lq_rows * kDim, lq_rows * kDim * 2);
          dst += lq_rows * kDim;
          slice_update_major_bf16(mk.data(), kGdpUpdates, kGdpHeadsTotal, kGdpKey, kDim, h0, lh_gdp, dst);
          dst += size_t(kGdpUpdates) * lq_rows * kDim;
          slice_update_major_bf16(mv.data(), kGdpUpdates, kGdpHeadsTotal, kGdpVal, kDim, h0, lh_gdp, dst);
          dst += size_t(kGdpUpdates) * lv_rows * kDim;
          std::memcpy(dst, mg.data() + size_t(c) * lv_rows * kDim, lv_rows * kDim * 2);
          pack_and_upload_mat(S, qkvg_buf.data(), static_cast<int>(gdp_qkvg_n), kDim, use_int8, B.gdp_qkvg);

          std::memcpy(ab_buf.data(), ma.data() + size_t(h0) * kDim, size_t(lh_gdp) * kDim * 2);
          slice_update_major_bf16(mb.data(), kGdpUpdates, kGdpHeadsTotal, 1, kDim, h0, lh_gdp,
                                  ab_buf.data() + size_t(lh_gdp) * kDim);
          pack_and_upload_mat(S, ab_buf.data(), 4 * lh_gdp, kDim, false, B.ssm_ab);

          slice_col_bf16(mo.data(), kDim, kGdpHeadsTotal * kGdpVal, c * lh_gdp * kGdpVal, lh_gdp * kGdpVal, tmp);
          pack_and_upload_mat(S, tmp.data(), kDim, lh_gdp * kGdpVal, use_int8, B.attn_output);

          B.ssm_a = upload_f32(S, pa + h0, lh_gdp);
          B.ssm_dt = upload_f32(S, pdt + h0, lh_gdp);
          B.ssm_norm = upload_f32(S, pnorm + h0 * kGdpVal, size_t(lh_gdp) * kGdpVal);
          std::vector<float> lc(gdp_ch * 4);
          size_t d_off = 0;
          std::memcpy(lc.data() + d_off, pconv + size_t(h0 * kGdpKey) * 4, size_t(lh_gdp * kGdpKey) * 4 * sizeof(float));
          d_off += size_t(lh_gdp * kGdpKey) * 4;
          const size_t full_q = size_t(kGdpHeadsTotal * kGdpKey) * 4;
          for (int u = 0; u < kGdpUpdates; ++u) {
            std::memcpy(lc.data() + d_off, pconv + full_q + size_t(u) * full_q + size_t(h0 * kGdpKey) * 4,
                        size_t(lh_gdp * kGdpKey) * 4 * sizeof(float));
            d_off += size_t(lh_gdp * kGdpKey) * 4;
          }
          const size_t full_k_end = full_q * (1 + kGdpUpdates);
          const size_t full_v = size_t(kGdpHeadsTotal * kGdpVal) * 4;
          for (int u = 0; u < kGdpUpdates; ++u) {
            std::memcpy(lc.data() + d_off, pconv + full_k_end + size_t(u) * full_v + size_t(h0 * kGdpVal) * 4,
                        size_t(lh_gdp * kGdpVal) * 4 * sizeof(float));
            d_off += size_t(lh_gdp * kGdpVal) * 4;
          }
          B.ssm_conv = upload_f32(S, lc.data(), lc.size());
        }
      } else {
        std::vector<uint16_t> mq, mk, mv, mo, miqb, mik, mip;
        read_dense_bf16(pfx + "attn_q.weight", kDsaHeadsTotal * kDsaDim, kDim, mq);
        read_dense_bf16(pfx + "attn_k.weight", kDsaDim, kDim, mk);
        read_dense_bf16(pfx + "attn_v.weight", kDsaDim, kDim, mv);
        read_dense_bf16(pfx + "attn_output.weight", kDim, kDsaHeadsTotal * kDsaDim, mo);
        read_dense_bf16(pfx + "indexer.attn_q_b.weight", kIdxHeads * kIdxDim, kDim, miqb);
        read_dense_bf16(pfx + "indexer.attn_k.weight", kIdxDim, kDim, mik);
        read_dense_bf16(pfx + "indexer.proj.weight", kIdxHeads, kDim, mip);
        std::vector<float> ip_f32(size_t(kIdxHeads) * kDim);
        for (size_t z = 0; z < ip_f32.size(); ++z) ip_f32[z] = kernels::bf16_value(mip[z]);
        upload_param_all("indexer.k_norm.weight", [](TpBlock &b, float *p) { b.idx_k_norm_w = p; });
        upload_param_all("indexer.k_norm.bias", [](TpBlock &b, float *p) { b.idx_k_norm_b = p; });
        upload_param_all("indexer.q_norm.weight", [](TpBlock &b, float *p) { b.idx_q_norm_w = p; });
        upload_param_all("indexer.q_norm.bias", [](TpBlock &b, float *p) { b.idx_q_norm_b = p; });
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          auto &B = S.blocks[static_cast<size_t>(b_id)];
          pack_and_upload_mat(S, mq.data() + size_t(c) * lh_dsa * kDsaDim * kDim, lh_dsa * kDsaDim, kDim, use_int8, B.attn_q);
          {
            std::vector<uint16_t> kv_cat(size_t(2 * kDsaDim) * kDim);
            std::memcpy(kv_cat.data(), mk.data(), size_t(kDsaDim) * kDim * 2);
            std::memcpy(kv_cat.data() + size_t(kDsaDim) * kDim, mv.data(), size_t(kDsaDim) * kDim * 2);
            pack_and_upload_mat(S, kv_cat.data(), 2 * kDsaDim, kDim, use_int8, B.attn_kv);
          }
          slice_col_bf16(mo.data(), kDim, kDsaHeadsTotal * kDsaDim, c * lh_dsa * kDsaDim, lh_dsa * kDsaDim, tmp);
          pack_and_upload_mat(S, tmp.data(), kDim, lh_dsa * kDsaDim, use_int8, B.attn_output);
          pack_and_upload_mat(S, miqb.data(), kIdxHeads * kIdxDim, kDim, false, B.idx_q_b);
          pack_and_upload_mat(S, mik.data(), kIdxDim, kDim, false, B.idx_k);
          B.idx_proj = upload_f32(S, ip_f32.data(), ip_f32.size());
        }
      }

      if (has_ffn && !is_moe) {
        std::vector<uint16_t> mup, mdn;
        read_dense_bf16(pfx + "ffn_up.weight", kDenseHidden, kDim, mup);
        read_dense_bf16(pfx + "ffn_down.weight", kDim, kDenseHidden, mdn);
        const int ln = kDenseHidden / C_;
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          auto &B = S.blocks[static_cast<size_t>(b_id)];
          pack_and_upload_mat(S, mup.data() + size_t(c) * ln * kDim, ln, kDim, use_int8, B.ffn_up);
          slice_col_bf16(mdn.data(), kDim, kDenseHidden, c * ln, ln, tmp);
          pack_and_upload_mat(S, tmp.data(), kDim, ln, use_int8, B.ffn_down);
        }
      } else if (is_moe) {
        std::vector<uint16_t> msu, msd, mld, mlu, mrg;
        read_dense_bf16(pfx + "ffn_up_shexp.weight", kExpHidden, kDim, msu);
        read_dense_bf16(pfx + "ffn_down_shexp.weight", kDim, kExpHidden, msd);
        read_dense_bf16(pfx + "ffn_latent_down.weight", kLatent, kDim, mld);
        read_dense_bf16(pfx + "ffn_latent_up.weight", kDim, kLatent, mlu);
        read_dense_bf16(pfx + "ffn_gate_inp.weight", kExperts, kDim, mrg);
        std::vector<float> rg_f32;
        if (!router_bf16_) {
          rg_f32.resize(size_t(kExperts) * kDim);
          for (size_t i = 0; i < rg_f32.size(); ++i)
            rg_f32[i] = kernels::bf16_value(mrg[i]);
        }
        const int ln = kExpHidden / C_;
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          auto &B = S.blocks[static_cast<size_t>(b_id)];
          pack_and_upload_mat(S, msu.data() + size_t(c) * ln * kDim, ln, kDim, use_int8_full, B.ffn_up);
          slice_col_bf16(msd.data(), kDim, kExpHidden, c * ln, ln, tmp);
          pack_and_upload_mat(S, tmp.data(), kDim, ln, use_int8_full, B.ffn_down);
          pack_and_upload_mat(S, mld.data(), kLatent, kDim, use_int8, B.ffn_latent_down);
          pack_and_upload_mat(S, mlu.data(), kDim, kLatent, use_int8, B.ffn_latent_up);
          if (!router_bf16_) B.router_f32 = upload_f32(S, rg_f32.data(), rg_f32.size());
          pack_and_upload_mat(S, mrg.data(), kExperts, kDim, false, B.router_hi);
        }

        std::filesystem::path epath;
        for (const char *pat : {"experts-mixed-L%02d.safetensors", "experts-iq-L%02d.safetensors",
                                "experts-mxfp4-L%02d.safetensors"}) {
          char efn[64];
          std::snprintf(efn, sizeof(efn), pat, b_id);
          auto cand = std::filesystem::path(dir) / efn;
          if (std::filesystem::exists(cand)) {
            epath = std::move(cand);
            break;
          }
        }
        ensure(!epath.empty(), "missing expert pack file for block " + std::to_string(b_id));
        SafetensorsFile ef(epath.string());
        auto load_exp = [&](bool is_up) {
          const int ne = kExperts / C_;
          const int n = is_up ? kExpHidden : kLatent;
          const int k = is_up ? kLatent : kExpHidden;
          constexpr int batch = 8;
          const std::string kind = is_up ? "ffn_up_exps." : "ffn_down_exps.";
          const std::string probe_iq = pfx + kind + "0.iq_blocks";
          if (ef.has(probe_iq)) {
            const auto &ti0 = ef.at(probe_iq);
            ensure(ti0.nbytes > 0 && (ti0.nbytes % size_t(n)) == 0, "bad IQ row bytes: " + probe_iq);
            const size_t row_bytes = ti0.nbytes / size_t(n);
            const uint8_t fmt = iq::iq_fmt_from_row_bytes(row_bytes, k);
            ensure(fmt == 1 || fmt == 3 || fmt == 4, "unsupported IQ block width for " + probe_iq);
            const size_t exp_bytes = size_t(n) * row_bytes;
            for (int c = 0; c < C_; ++c) {
              auto &ew = is_up ? cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(b_id)].exp_up
                               : cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(b_id)].exp_down;
              ew.mxfp4 = false;
              ew.iq_fmt = fmt;
              ew.iq_blocks = cs_[static_cast<size_t>(c)].alloc<uint8_t>(size_t(ne) * exp_bytes);
            }
            std::vector<uint8_t> staging(batch * exp_bytes);
            for (int base = 0; base < kExperts; base += batch) {
              const int owner = base / ne;
              const int local_base = base % ne;
              for (int i = 0; i < batch; ++i) {
                const std::string stem = pfx + kind + std::to_string(base + i);
                const auto &ti = ef.at(stem + ".iq_blocks");
                ensure(ti.nbytes == exp_bytes, "bad IQ pack expert: " + stem);
                std::memcpy(staging.data() + size_t(i) * exp_bytes, ti.ptr, exp_bytes);
              }
              auto &cs = cs_[static_cast<size_t>(owner)];
              auto &ew = is_up ? cs.blocks[static_cast<size_t>(b_id)].exp_up
                               : cs.blocks[static_cast<size_t>(b_id)].exp_down;
              cs.upload_bytes(ew.iq_blocks + size_t(local_base) * exp_bytes, staging.data(), staging.size());
            }
            ++iq_tensors_;
            if (fmt == 1)
              ++iq2xxs_tensors_;
            else if (fmt == 3)
              ++iq2s_tensors_;
            else if (fmt == 4)
              ++iq3s_tensors_;
            return;
          }
          for (int c = 0; c < C_; ++c) {
            auto &ew = is_up ? cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(b_id)].exp_up
                             : cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(b_id)].exp_down;
            ew.iq_fmt = 0;
            ew.mxfp4 = true;
            ew.codes = cs_[static_cast<size_t>(c)].alloc<uint8_t>(size_t(ne) * kW4Codes);
            ew.scales_u8 = cs_[static_cast<size_t>(c)].alloc<uint8_t>(size_t(ne) * kXf4Scales);
          }
          std::vector<uint8_t> codes(batch * kW4Codes), scales(batch * kXf4Scales);
          std::vector<uint32_t> words(kW4Codes / 4);
          for (int base = 0; base < kExperts; base += batch) {
            const int owner = base / ne;
            const int local_base = base % ne;
            for (int i = 0; i < batch; ++i) {
              const std::string stem = pfx + kind + std::to_string(base + i);
              const auto &tw = ef.at(stem + ".weight");
              const auto &ts = ef.at(stem + ".weight_scale");
              ensure(tw.nbytes == kW4Codes && ts.nbytes == kXf4Scales, "bad pack expert: " + stem);
              std::memcpy(words.data(), tw.ptr, kW4Codes);
              for (int row = 0; row < n; ++row) {
                const uint8_t *srow = ts.ptr + size_t(row) * (k / 32);
                for (int blk = 0; blk < k / 32; ++blk)
                  scales[size_t(i) * kXf4Scales + size_t(blk) * n + row] = srow[blk];
              }
              kernels::pack_w4_ct_rows(words.data(), n, k, 0, n, codes.data() + size_t(i) * kW4Codes);
            }
            auto &cs = cs_[static_cast<size_t>(owner)];
            auto &ew = is_up ? cs.blocks[static_cast<size_t>(b_id)].exp_up
                             : cs.blocks[static_cast<size_t>(b_id)].exp_down;
            cs.upload_bytes_2(ew.codes + size_t(local_base) * kW4Codes, codes.data(), codes.size(),
                              ew.scales_u8 + size_t(local_base) * kXf4Scales, scales.data(), scales.size());
          }
          ++mxfp4_tensors_;
        };
        load_exp(true);
        load_exp(false);
      }
    };

    std::vector<std::future<void>> futs;
    for (int t = 0; t < threads; ++t) {
      futs.push_back(std::async(std::launch::async, [&]() {
        try {
          while (!failed.load()) {
            const int b_id = next_blk.fetch_add(1);
            if (b_id >= 40) break;
            load_block(b_id);
          }
        } catch (const std::exception &ex) {
          failed.store(true);
          std::lock_guard<std::mutex> lk(fail_mtx);
          if (fail_msg.empty()) fail_msg = ex.what();
        } catch (...) {
          failed.store(true);
          std::lock_guard<std::mutex> lk(fail_mtx);
          if (fail_msg.empty()) fail_msg = "unknown exception during pack block load";
        }
      }));
    }
    for (auto &f : futs) f.get();
    ensure(!failed.load(), "pack block load failed: " + fail_msg);

    // Embeddings (dequantized in parallel into host RAM) + LM head + output_norm + hc_head_read
    {
      const auto &et = trunk.at("token_embd.weight.q8_0");
      emb_table_owned_.resize(size_t(kVocab) * kDim);
      std::vector<std::future<void>> efuts;
      const int chunk_r = (kVocab + threads - 1) / threads;
      for (int t = 0; t < threads; ++t) {
        const int r0 = t * chunk_r;
        const int nr = std::min(chunk_r, kVocab - r0);
        if (nr <= 0) break;
        efuts.push_back(std::async(std::launch::async, [&, r0, nr]() {
          decode_q8_0_rows_to_bf16(et.ptr, r0, nr, kDim, emb_table_owned_.data() + size_t(r0) * kDim);
        }));
      }
      for (auto &f : efuts) f.get();
      emb_table_ = emb_table_owned_.data();
    }
    {
      const auto &on = trunk.at("output_norm.weight");
      const auto &hr = trunk.at("hc_head_read.weight");
      const auto &ow = trunk.at("output.weight.q8_0");
      std::vector<std::future<void>> hfuts;
      for (int c = 0; c < C_; ++c) {
        hfuts.push_back(std::async(std::launch::async, [&, c]() {
          auto &S = cs_[static_cast<size_t>(c)];
          S.output_norm = upload_f32(S, on.ptr, kDim);
          S.hc_head_read = upload_f32(S, hr.ptr, 3);
          std::vector<uint16_t> shard(size_t(vpc_) * kDim);
          decode_q8_0_rows_to_bf16(ow.ptr, c * vpc_, vpc_, kDim, shard.data());
          pack_and_upload_mat(S, shard.data(), vpc_, kDim, use_int8, S.lm_head);
          if (dflash_head_w4_) {
            pack_and_upload_w4_head(S, shard.data(), vpc_, kDim);
          }
        }));
      }
      for (auto &f : hfuts) f.get();
    }
  }

  // ---------- Legacy GGUF + .i4 loader ----------
  void load_gguf_weights(const std::string &dir, bool use_int8, bool use_int8_full, bool router_gemm) {
    base_ = std::make_unique<MappedFile>((std::filesystem::path(dir) / "base.gguf").string());
    const auto idx = read_index(dir);
    const int lh_gdp = kGdpHeadsTotal / C_;
    const int lh_dsa = kDsaHeadsTotal / C_;
    const size_t gdp_ch = size_t(lh_gdp) * (4 * kGdpKey + 3 * kGdpVal);
    const size_t gdp_qkvg_n = gdp_ch + size_t(lh_gdp) * kGdpVal;

    auto upload_f32 = [](CardState &S, const void *src, size_t count) -> float * {
      float *dst = S.alloc<float>(count);
      S.upload_bytes(dst, src, count * sizeof(float));
      return dst;
    };

    const int threads = env_int("XEN_NEMO_LOAD_THREADS", 12, 1, 40);
    std::atomic<int> next_blk{0};
    std::atomic<bool> failed{false};

    auto load_block = [&](int b_id) {
      const auto &specs = idx[static_cast<size_t>(b_id)];
      bool is_dsa = false, has_ffn = false, is_moe = false;
      const Spec *s_q = nullptr, *s_k = nullptr, *s_v = nullptr, *s_g = nullptr;
      const Spec *s_alpha = nullptr, *s_beta = nullptr;
      for (const auto &s : specs) {
        if (s.key == "indexer.attn_k.weight") is_dsa = true;
        if (s.key == "ffn_up.weight" || s.key == "ffn_up_shexp.weight") has_ffn = true;
        if (s.key == "ffn_gate_inp.weight") is_moe = true;
        if (s.key == "attn_q.weight") s_q = &s;
        if (s.key == "attn_k.weight") s_k = &s;
        if (s.key == "attn_v.weight") s_v = &s;
        if (s.key == "attn_gate.weight") s_g = &s;
        if (s.key == "ssm_alpha.weight") s_alpha = &s;
        if (s.key == "ssm_beta.weight") s_beta = &s;
      }

      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &B = S.blocks[static_cast<size_t>(b_id)];
        B.id = b_id;
        B.is_dsa = is_dsa;
        B.has_ffn = has_ffn;
        B.is_moe = is_moe;
        if (!is_dsa) {
          B.gdp_history = S.alloc<float>(size_t(num_slots_) * 3 * gdp_ch);
          B.gdp_state = S.alloc<float>(size_t(num_slots_) * lh_gdp * kGdpVal * kGdpKey);
          S.uploader.run_locked([&]() {
            S.q->memset(B.gdp_history, 0, size_t(num_slots_) * 3 * gdp_ch * sizeof(float));
            S.q->memset(B.gdp_state, 0, size_t(num_slots_) * lh_gdp * kGdpVal * kGdpKey * sizeof(float)).wait_and_throw();
          });
        } else {
          alloc_dsa_block_kv(S, B);
        }
      }

      if (!is_dsa) {
        ensure(s_q && s_k && s_v && s_g && s_alpha && s_beta, "missing GDP weights");
        const auto *pq = reinterpret_cast<const uint16_t *>(base_->data + s_q->offset);
        const auto *pk = reinterpret_cast<const uint16_t *>(base_->data + s_k->offset);
        const auto *pv = reinterpret_cast<const uint16_t *>(base_->data + s_v->offset);
        const auto *pg = reinterpret_cast<const uint16_t *>(base_->data + s_g->offset);
        const auto *pa = reinterpret_cast<const uint16_t *>(base_->data + s_alpha->offset);
        const auto *pb = reinterpret_cast<const uint16_t *>(base_->data + s_beta->offset);
        std::vector<uint16_t> qkvg_buf(gdp_qkvg_n * kDim);
        std::vector<uint16_t> ab_buf(size_t(4 * lh_gdp) * kDim);
        const size_t lq_rows = size_t(lh_gdp) * kGdpKey;
        const size_t lv_rows = size_t(lh_gdp) * kGdpVal;
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          auto &B = S.blocks[static_cast<size_t>(b_id)];
          const int h0 = c * lh_gdp;
          uint16_t *dst = qkvg_buf.data();
          std::memcpy(dst, pq + size_t(c) * lq_rows * kDim, lq_rows * kDim * 2);
          dst += lq_rows * kDim;
          slice_update_major_bf16(pk, kGdpUpdates, kGdpHeadsTotal, kGdpKey, kDim, h0, lh_gdp, dst);
          dst += size_t(kGdpUpdates) * lq_rows * kDim;
          slice_update_major_bf16(pv, kGdpUpdates, kGdpHeadsTotal, kGdpVal, kDim, h0, lh_gdp, dst);
          dst += size_t(kGdpUpdates) * lv_rows * kDim;
          std::memcpy(dst, pg + size_t(c) * lv_rows * kDim, lv_rows * kDim * 2);
          pack_and_upload_mat(S, qkvg_buf.data(), static_cast<int>(gdp_qkvg_n), kDim, use_int8, B.gdp_qkvg);

          std::memcpy(ab_buf.data(), pa + size_t(h0) * kDim, size_t(lh_gdp) * kDim * 2);
          slice_update_major_bf16(pb, kGdpUpdates, kGdpHeadsTotal, 1, kDim, h0, lh_gdp,
                                  ab_buf.data() + size_t(lh_gdp) * kDim);
          pack_and_upload_mat(S, ab_buf.data(), 4 * lh_gdp, kDim, false, B.ssm_ab);
        }
      }

      std::vector<uint16_t> tmp_bf16;
      for (const auto &s : specs) {
        const uint8_t *raw = base_->data + s.offset;
        const auto *bf_ptr = reinterpret_cast<const uint16_t *>(raw);
        if (s.key == "ffn_up_exps.weight" || s.key == "ffn_down_exps.weight") {
          const bool is_up = (s.key == "ffn_up_exps.weight");
          const std::string i4_path =
              (std::filesystem::path(dir) / "int4" / ("blk." + std::to_string(b_id) + "." + s.key + ".i4")).string();
          const bool i4_exists = (s.digest != "-") && std::filesystem::exists(i4_path);
          bool gguf_punched = false;
          if (base_->data && s.bytes >= 4096 && s.offset + 4096 <= base_->size) {
            gguf_punched = true;
            for (int z = 0; z < 4096; ++z) {
              if (raw[z] != 0) { gguf_punched = false; break; }
            }
          }
          if ((use_mxfp4_ && !(gguf_punched && mxfp4_fallback_ && i4_exists)) || !i4_exists) {
            load_ep_experts_mxfp4(cs_, b_id, is_up, raw);
            ++mxfp4_tensors_;
          } else {
            load_ep_experts_i4(cs_, b_id, is_up, i4_path, s.digest);
            ++i4_tensors_;
          }
          continue;
        }
        if (!is_dsa && (s.key == "attn_q.weight" || s.key == "attn_k.weight" || s.key == "attn_v.weight" ||
                        s.key == "attn_gate.weight" || s.key == "ssm_alpha.weight" || s.key == "ssm_beta.weight"))
          continue;

        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          auto &B = S.blocks[static_cast<size_t>(b_id)];
          if (s.key == "attn_norm.weight") B.attn_norm = upload_f32(S, raw, s.bytes / 4);
          else if (s.key == "ffn_norm.weight") B.ffn_norm = upload_f32(S, raw, s.bytes / 4);
          else if (s.key == "ffn_pre_exp_norm.weight") B.ffn_pre_exp_norm = upload_f32(S, raw, s.bytes / 4);
          else if (s.key == "ffn_routed_norm.weight") B.ffn_routed_norm = upload_f32(S, raw, s.bytes / 4);
          else if (s.key == "hc_attn_read.weight") B.hc_attn_read = upload_f32(S, raw, 3);
          else if (s.key == "hc_attn_write.weight") B.hc_attn_write = upload_f32(S, raw, 3);
          else if (s.key == "hc_attn_mix.weight") B.hc_attn_mix = upload_f32(S, raw, 9);
          else if (s.key == "hc_ffn_read.weight") B.hc_ffn_read = upload_f32(S, raw, 3);
          else if (s.key == "hc_ffn_write.weight") B.hc_ffn_write = upload_f32(S, raw, 3);
          else if (s.key == "hc_ffn_mix.weight") B.hc_ffn_mix = upload_f32(S, raw, 9);
          else if (s.key == "hc_moe_read.weight") B.hc_moe_read = upload_f32(S, raw, 3);
          else if (s.key == "exp_probs_b.bias") B.exp_bias = upload_f32(S, raw, kExperts);
          else if (s.key == "ffn_gate_inp.weight") {
            const float *srcf = reinterpret_cast<const float *>(raw);
            if (!router_bf16_) B.router_f32 = upload_f32(S, srcf, size_t(kExperts) * kDim);
            if (router_bf16_ || router_gemm) {
              std::vector<uint16_t> hi(size_t(kExperts) * kDim);
              for (size_t i = 0; i < hi.size(); ++i) hi[i] = kernels::bf16_bits(srcf[i]);
              pack_and_upload_mat(S, hi.data(), kExperts, kDim, false, B.router_hi);
              if (!router_bf16_ && router_gemm) {
                std::vector<uint16_t> lo(size_t(kExperts) * kDim);
                for (size_t i = 0; i < lo.size(); ++i)
                  lo[i] = kernels::bf16_bits(srcf[i] - kernels::bf16_value(hi[i]));
                pack_and_upload_mat(S, lo.data(), kExperts, kDim, false, B.router_lo);
                B.has_router_gemm = true;
              }
            }
          } else if (s.key == "ffn_latent_down.weight") {
            pack_and_upload_mat(S, bf_ptr, kLatent, kDim, use_int8, B.ffn_latent_down);
          } else if (s.key == "ffn_latent_up.weight") {
            pack_and_upload_mat(S, bf_ptr, kDim, kLatent, use_int8, B.ffn_latent_up);
          } else if (s.key == "ffn_up.weight" || s.key == "ffn_up_shexp.weight") {
            const int ln = s.n / C_;
            const bool q8 = (s.key == "ffn_up_shexp.weight") ? use_int8_full : use_int8;
            pack_and_upload_mat(S, bf_ptr + size_t(c) * ln * s.k, ln, s.k, q8, B.ffn_up);
          } else if (s.key == "ffn_down.weight" || s.key == "ffn_down_shexp.weight") {
            const int lk = s.k / C_;
            const bool q8 = (s.key == "ffn_down_shexp.weight") ? use_int8_full : use_int8;
            slice_col_bf16(bf_ptr, s.n, s.k, c * lk, lk, tmp_bf16);
            pack_and_upload_mat(S, tmp_bf16.data(), s.n, lk, q8, B.ffn_down);
          } else if (!is_dsa) {
            const int h0 = c * lh_gdp;
            if (s.key == "attn_output.weight") {
              slice_col_bf16(bf_ptr, kDim, kGdpHeadsTotal * kGdpVal, c * lh_gdp * kGdpVal, lh_gdp * kGdpVal, tmp_bf16);
              pack_and_upload_mat(S, tmp_bf16.data(), kDim, lh_gdp * kGdpVal, use_int8, B.attn_output);
            } else if (s.key == "ssm_a.weight") {
              B.ssm_a = upload_f32(S, reinterpret_cast<const float *>(raw) + h0, lh_gdp);
            } else if (s.key == "ssm_dt.bias") {
              B.ssm_dt = upload_f32(S, reinterpret_cast<const float *>(raw) + h0, lh_gdp);
            } else if (s.key == "ssm_norm.weight") {
              B.ssm_norm = upload_f32(S, reinterpret_cast<const float *>(raw) + h0 * kGdpVal, size_t(lh_gdp) * kGdpVal);
            } else if (s.key == "ssm_conv1d.weight") {
              const float *fc = reinterpret_cast<const float *>(raw);
              std::vector<float> lc(gdp_ch * 4);
              size_t d_off = 0;
              std::memcpy(lc.data() + d_off, fc + size_t(h0 * kGdpKey) * 4, size_t(lh_gdp * kGdpKey) * 4 * sizeof(float));
              d_off += size_t(lh_gdp * kGdpKey) * 4;
              const size_t full_q = size_t(kGdpHeadsTotal * kGdpKey) * 4;
              for (int u = 0; u < kGdpUpdates; ++u) {
                std::memcpy(lc.data() + d_off, fc + full_q + size_t(u) * full_q + size_t(h0 * kGdpKey) * 4,
                            size_t(lh_gdp * kGdpKey) * 4 * sizeof(float));
                d_off += size_t(lh_gdp * kGdpKey) * 4;
              }
              const size_t full_k_end = full_q * (1 + kGdpUpdates);
              const size_t full_v = size_t(kGdpHeadsTotal * kGdpVal) * 4;
              for (int u = 0; u < kGdpUpdates; ++u) {
                std::memcpy(lc.data() + d_off, fc + full_k_end + size_t(u) * full_v + size_t(h0 * kGdpVal) * 4,
                            size_t(lh_gdp * kGdpVal) * 4 * sizeof(float));
                d_off += size_t(lh_gdp * kGdpVal) * 4;
              }
              B.ssm_conv = upload_f32(S, lc.data(), lc.size());
            }
          } else {
            if (s.key == "attn_q.weight") {
              pack_and_upload_mat(S, bf_ptr + size_t(c) * lh_dsa * kDsaDim * kDim, lh_dsa * kDsaDim, kDim, use_int8, B.attn_q);
            } else if (s.key == "attn_k.weight") {
              ensure(s_v != nullptr, "DSA block missing attn_v.weight");
              {
                std::vector<uint16_t> kv_cat(size_t(2 * kDsaDim) * kDim);
                std::memcpy(kv_cat.data(), bf_ptr, size_t(kDsaDim) * kDim * 2);
                std::memcpy(kv_cat.data() + size_t(kDsaDim) * kDim, base_->data + s_v->offset, size_t(kDsaDim) * kDim * 2);
                pack_and_upload_mat(S, kv_cat.data(), 2 * kDsaDim, kDim, use_int8, B.attn_kv);
              }
            } else if (s.key == "attn_v.weight") {
              // Packed jointly with attn_k.weight into B.attn_kv (512 x 3072)!
            } else if (s.key == "attn_output.weight") {
              slice_col_bf16(bf_ptr, kDim, kDsaHeadsTotal * kDsaDim, c * lh_dsa * kDsaDim, lh_dsa * kDsaDim, tmp_bf16);
              pack_and_upload_mat(S, tmp_bf16.data(), kDim, lh_dsa * kDsaDim, use_int8, B.attn_output);
            } else if (s.key == "indexer.attn_q_b.weight") {
              pack_and_upload_mat(S, bf_ptr, kIdxHeads * kIdxDim, kDim, false, B.idx_q_b);
            } else if (s.key == "indexer.attn_k.weight") {
              pack_and_upload_mat(S, bf_ptr, kIdxDim, kDim, false, B.idx_k);
            } else if (s.key == "indexer.proj.weight") {
              B.idx_proj = upload_f32(S, raw, size_t(kIdxHeads) * kDim);
            } else if (s.key == "indexer.k_norm.weight") B.idx_k_norm_w = upload_f32(S, raw, kIdxDim);
            else if (s.key == "indexer.k_norm.bias") B.idx_k_norm_b = upload_f32(S, raw, kIdxDim);
            else if (s.key == "indexer.q_norm.weight") B.idx_q_norm_w = upload_f32(S, raw, kDim);
            else if (s.key == "indexer.q_norm.bias") B.idx_q_norm_b = upload_f32(S, raw, kDim);
          }
        }
      }
    };

    std::vector<std::future<void>> futs;
    for (int t = 0; t < threads; ++t) {
      futs.push_back(std::async(std::launch::async, [&]() {
        try {
          while (!failed.load()) {
            const int b_id = next_blk.fetch_add(1);
            if (b_id >= 40) break;
            load_block(b_id);
          }
        } catch (...) {
          failed.store(true);
          throw;
        }
      }));
    }
    for (auto &f : futs) f.get();

    for (const auto &s : idx[40]) {
      const uint8_t *raw = base_->data + s.offset;
      if (s.key == "token_embd.weight") {
        emb_table_ = reinterpret_cast<const uint16_t *>(raw);
      } else if (s.key == "output_norm.weight") {
        for (int c = 0; c < C_; ++c) cs_[static_cast<size_t>(c)].output_norm = upload_f32(cs_[static_cast<size_t>(c)], raw, kDim);
      } else if (s.key == "hc_head_read.weight") {
        for (int c = 0; c < C_; ++c) cs_[static_cast<size_t>(c)].hc_head_read = upload_f32(cs_[static_cast<size_t>(c)], raw, 3);
      } else if (s.key == "output.weight") {
        const auto *bf_ptr = reinterpret_cast<const uint16_t *>(raw);
        std::vector<std::future<void>> hfuts;
        for (int c = 0; c < C_; ++c) {
          hfuts.push_back(std::async(std::launch::async, [&, c]() {
            auto &S = cs_[static_cast<size_t>(c)];
            const uint16_t *wptr = bf_ptr + size_t(c) * vpc_ * kDim;
            pack_and_upload_mat(S, wptr, vpc_, kDim, use_int8, S.lm_head);
            if (dflash_head_w4_) {
              pack_and_upload_w4_head(S, wptr, vpc_, kDim);
            }
          }));
        }
        for (auto &f : hfuts) f.get();
      }
    }
  }

public:
  explicit TpModel(const TpConfig &cfg)
      : C_(cfg.tp),
        ctx_(cfg.context),
        num_slots_(std::clamp(cfg.slots, 1, arch::nemochonk::kMaxSlots)),
        kv_mode_(cfg.kv),
        graphs_on_(cfg.graphs),
        copy_lookup_(cfg.copy_lookup),
        slot_pos_(static_cast<size_t>(std::clamp(cfg.slots, 1, arch::nemochonk::kMaxSlots)), 0),
        tree_parents_(static_cast<size_t>(std::clamp(cfg.slots, 1, arch::nemochonk::kMaxSlots))) {
    ensure(C_ == 1 || C_ == 2 || C_ == 4, "TP width must be 1, 2, or 4");
    ensure(arch::nemochonk::context_supported(ctx_, 128), "unsupported context");
    if (cfg.kv_pool_tokens > 0) {
      ensure(ctx_ % KvPool::kPage == 0 && cfg.kv_pool_tokens >= ctx_, "the KV pool must hold one full context, a multiple of 1024 tokens");
      pool_ = KvPool(num_slots_, ctx_, cfg.kv_pool_tokens);
    }
    is_pack_ = std::filesystem::exists(std::filesystem::path(cfg.dir) / "trunk.safetensors");
    model_dir_ = cfg.dir;
    vpc_ = kVocab / C_;
    chunk_ = cfg.chunk > 0 ? cfg.chunk : env_int("XEN_NEMO_CHUNK", 4096, 128, 16384);
    max_head_rows_ = std::max({num_slots_, 16});

    const bool use_int8 = env_flag("XEN_NEMO_INT8", true);
    const bool use_int8_full = env_flag("XEN_NEMO_INT8_FULL", true);
    const bool dense_a8 = env_flag("XEN_NEMO_DENSE_A8", true);
    const bool router_gemm = env_flag("XEN_NEMO_ROUTER_GEMM", true);
    router_bf16_ = env_flag("XEN_NEMO_ROUTER_BF16", is_pack_); // BF16 router is exact on pack!
    ram_tape_mode_ = arch::nemochonk::parse_nemo_ram_tape_mode(std::getenv("XEN_NEMO_RAM_TAPE"));
    prof_ = env_flag("XEN_NEMO_TP_PROF", false);
    dec_prof_ = env_flag("XEN_NEMO_DEC_PROF", false);
    if (dec_prof_) prof_ = true;
    const char *exp_env = std::getenv("XEN_NEMO_EXPERTS");
    use_mxfp4_ = is_pack_ || (exp_env && std::string_view(exp_env) == "mxfp4");
    mxfp4_fallback_ = env_flag("XEN_NEMO_MXFP4_FALLBACK", true);
    wire_i8_ = (C_ == 2 || C_ == 4) && env_flag("XEN_NEMO_WIRE_I8", true);
    wire_bf16_ = (C_ > 1) && (wire_i8_ || env_flag("XEN_NEMO_WIRE_BF16", true));
    expert_a8_ = env_flag("XEN_NEMO_EXPERT_A8", true);
    gpu_sample_on_ = env_flag("XEN_NEMO_GPU_SAMPLE", true);
    dsa_xmx_ = env_flag("XEN_NEMO_DSA_XMX", true);
    gdp_xmx_ = env_flag("XEN_NEMO_GDP_XMX", true);
    iq_xmx_on_ = env_flag("XEN_NEMO_IQ_XMX", true);
    dflash_head_w4_ = !cfg.dflash_dir.empty() && (cfg.dflash_dense_bytes == 4) &&
                      env_flag("XEN_NEMO_DRAFTER_HEAD_W4", true);
    ep_decode_max_rows_ = env_int("XEN_NEMO_EP_DECODE_MAX", 4, 1, 16);
    ep_verify_small_ = env_flag("XEN_NEMO_EP_VERIFY_SMALL", true);
    ep_verify_min_rows_ = env_int("XEN_NEMO_EP_VERIFY_MIN", 2, 2, 9);

    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    std::vector<size_t> ranks(static_cast<size_t>(C_));
    std::iota(ranks.begin(), ranks.end(), 0);
    fab_ = std::make_unique<Fabric>(*loader_, ranks, /*profiling=*/false);

    const uint64_t card0_vram = fab_->device(0).get_info<sycl::info::device::global_mem_size>();
    const bool b70_b4096_ok = (card0_vram >= (28ull << 30)) &&
                              (C_ >= 4 || (num_slots_ == 1 && ctx_ <= 262144 && kv_mode_ != arch::nemochonk::KvMode::fp16));
    const int def_batch = (C_ == 1) ? 128 : (b70_b4096_ok ? 4096 : (card0_vram >= (28ull << 30) ? 2048 : (card0_vram >= (20ull << 30) ? 1024 : 512)));
    // The most rows this card class runs; fit_batch below lowers it to the memory that is really free.
    batch_ = env_int("XEN_NEMO_BATCH", def_batch, 1, 4096);
    const bool batch_pinned = std::getenv("XEN_NEMO_BATCH") != nullptr;
    auto dsa_tile_for = [&](int rows) {
      const int cap = (ctx_ > 262144) ? 16 : ((card0_vram >= (28ull << 30) && rows > 1024 && dsa_xmx_) ? 256 : kDsaSeg);
      return std::min(rows, cap);
    };

    cs_.clear();
    for (int c = 0; c < C_; ++c)
      cs_.emplace_back();

    const int lh_gdp = kGdpHeadsTotal / C_;
    const int lh_dsa = kDsaHeadsTotal / C_;
    const size_t gdp_ch = size_t(lh_gdp) * (4 * kGdpKey + 3 * kGdpVal);
    const size_t gdp_qkvg_n = gdp_ch + size_t(lh_gdp) * kGdpVal;
    const size_t gdp_ab_np = ((4 * lh_gdp + 15) / 16) * 16;

    const bool pair_dir = (C_ == 4 && fab_->pair_direct_peer());
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.rank = c;
      S.C = C_;
      S.ctx = ctx_;
      S.num_slots = num_slots_;
      S.vpc = vpc_;
      S.max_head_rows = max_head_rows_;
      S.kv_mode = kv_mode_;
      S.dense_a8 = dense_a8;
      S.dense_stream = env_flag("XEN_NEMO_DENSE_STREAM", true);
      S.dense_min_items = env_int("XEN_NEMO_DENSE_ITEMS", 0, 0, 8192);
      S.q = &fab_->compute(static_cast<size_t>(c));

      if (C_ > 1) {
        S.inbox = static_cast<uint32_t *>(
            fab_->alloc_mailbox(static_cast<size_t>(c), kernels::pair_wire_words(kMoeArN, C_) * sizeof(uint32_t)));
        if (pair_dir) {
          S.hop1_inbox = static_cast<uint32_t *>(fab_->alloc_pair_mailbox(
              static_cast<size_t>(c), static_cast<size_t>(c ^ 1),
              kernels::pair_wire_words(kMoeArN, 2) * sizeof(uint32_t)));
        }
        S.wire_err = S.alloc<uint32_t>(64);
        S.q->memset(S.wire_err, 0, 64 * sizeof(uint32_t));
      }

      S.pos_d = S.alloc<int32_t>(arch::nemochonk::kMaxSlots);
      S.tree_parent_d = S.alloc<int32_t>(kMaxTreeVerifyRows);
      S.tree_mask_d = S.alloc<uint32_t>(kMaxTreeVerifyRows);
      build_tree_masks(nullptr, kMaxTreeVerifyRows, tree_parent_h_.data(), tree_mask_h_.data(), tree_depth_h_.data());
      S.q->memcpy(S.tree_parent_d, tree_parent_h_.data(), kMaxTreeVerifyRows * sizeof(int32_t));
      S.q->memcpy(S.tree_mask_d, tree_mask_h_.data(), kMaxTreeVerifyRows * sizeof(uint32_t));
      S.head_x_f32 = S.alloc<float>(size_t(max_head_rows_) * kDim);
      S.head_x_bf16 = S.alloc<bf16>(size_t(max_head_rows_) * kDim);
      S.logits_d = S.alloc<float>(size_t(max_head_rows_) * vpc_);
      S.pick_scratch = S.alloc<int>(size_t(max_head_rows_) * (vpc_ / 256));
      S.winners_d = S.alloc<Winner>(static_cast<size_t>(max_head_rows_));
      S.winners_host = static_cast<Winner *>(fab_->alloc_host(size_t(max_head_rows_) * sizeof(Winner)));
      ensure(S.winners_host != nullptr, "winners_host alloc_host failed");
    }

    bulk_ar_on_ = (C_ == 2 && wire_i8_ && fab_->all_direct_peer() && env_flag("XEN_NEMO_BULK_AR", true));
    bulk_bcs_on_ = bulk_ar_on_ && env_flag("XEN_NEMO_BULK_BCS", true);
    overlap_ar_on_ = bulk_ar_on_ && env_flag("XEN_NEMO_OVERLAP_AR", true);
    bulk_lanes_ = 4;
    if (const char *bl = std::getenv("XEN_NEMO_BULK_LANES")) {
      const int v = std::atoi(bl);
      if (v >= 1 && v <= kBulkMaxLanes)
        bulk_lanes_ = v;
    }
    const int bulk_vram_cap_rows = (card0_vram >= (26ull << 30)) ? kBulkMaxRows : 2048;

    // Everything on a card that grows with batch_. Runs twice: counting (fit_batch), then for real.
    auto alloc_batch_scratch = [&](CardState &S) {
      const size_t gdp_gram_n = size_t((batch_ + 3) / 4) * lh_gdp * (12 + 4) * 12;
      S.dsa_tile = dsa_tile_;
      S.batch = batch_;
      S.emb_d = S.alloc<bf16>(size_t(batch_) * kDim);
      S.streams = S.alloc<float>(size_t(batch_) * kDim * 3);
      S.x = S.alloc<float>(size_t(batch_) * kDim);
      S.x_bf16 = S.alloc<bf16>(size_t(batch_) * kDim);
      S.skip = S.alloc<float>(size_t(batch_) * kDim);
      S.skip_bf16 = S.alloc<bf16>(size_t(batch_) * kDim);
      S.part = S.alloc<float>(size_t(batch_) * kMoeArN);
      S.ar_out = S.alloc<bf16>(size_t(batch_) * kMoeArN);
      S.y_shexp = S.alloc<float>(size_t(batch_) * kDim);
      S.reduced = S.alloc<float>(size_t(batch_) * kLatent);
      S.red_bf16 = S.alloc<bf16>(size_t(batch_) * kLatent);
      S.routed = S.alloc<float>(size_t(batch_) * kDim);
      S.ff_hid = S.alloc<float>(size_t(batch_) * (kDenseHidden / C_));
      S.ff_hid_bf16 = S.alloc<bf16>(size_t(batch_) * (kDenseHidden / C_));
      if (dense_a8) {
        const int max_k = std::max(kDenseHidden / C_, 2 * kDim);
        S.a8_codes = S.alloc<int8_t>(size_t(batch_) * max_k);
        S.a8_scales = S.alloc<float>(kernels::pf_a8_scales(batch_, max_k));
      }

      S.r_logits = S.alloc<float>(size_t(batch_) * kExperts);
      if (!router_bf16_ && router_gemm && !is_pack_) {
        S.r_lo_a = S.alloc<bf16>(size_t(batch_) * kDim);
        S.r_tmp1 = S.alloc<float>(size_t(batch_) * kExperts);
        S.r_tmp2 = S.alloc<float>(size_t(batch_) * kExperts);
      }
      S.r_ids = S.alloc<int>(size_t(batch_) * kRoutes);
      S.r_weights = S.alloc<float>(size_t(batch_) * kRoutes);
      S.z = S.alloc<float>(size_t(batch_) * kLatent);
      S.z_q8 = S.alloc<int8_t>(size_t(batch_) * kLatent);
      S.z_sc = S.alloc<float>(size_t(batch_) * (kLatent / 32));
      S.z_sorted_q8 = S.alloc<int8_t>(size_t(batch_) * kRoutes * kLatent + 256);
      S.z_sorted_sc = S.alloc<float>(size_t(batch_) * kRoutes * (kLatent / 32) + 32);
      S.exp_bins = S.alloc<int>(std::max<size_t>(8192, 4 + size_t(batch_) * kRoutes * 16));
      S.exp_routes = S.alloc<int>(size_t(batch_) * kRoutes);
      S.exp_hid = S.alloc<bf16>(size_t(batch_) * kRoutes * kExpHidden);
      S.exp_hid_sc = S.alloc<float>(size_t(batch_) * kRoutes * (kExpHidden / 32) + 32);
      S.exp_val = S.alloc<float>(size_t(batch_) * kRoutes * kLatent);

      S.gdp_qkvg = S.alloc<float>(size_t(batch_) * gdp_qkvg_n);
      S.gdp_ab = S.alloc<float>(size_t(batch_) * gdp_ab_np);
      S.gdp_cout = S.alloc<float>(size_t(batch_) * gdp_ch);
      S.gdp_decay = S.alloc<float>(size_t(batch_) * lh_gdp);
      S.gdp_beta = S.alloc<float>(size_t(batch_) * lh_gdp * kGdpUpdates);
      S.gdp_gram = S.alloc<float>(gdp_gram_n);
      S.gdp_res = S.alloc<float>(size_t(batch_) * lh_gdp * kGdpVal);
      S.gdp_res_bf16 = S.alloc<bf16>(size_t(batch_) * lh_gdp * kGdpVal);
      if (gdp_xmx_) {
        const size_t g_units = kernels::nemo_gdp::max_units(std::min(batch_, 512), lh_gdp);
        S.gdp_xmx.wk = S.alloc<bf16>(g_units * kernels::nemo_gdp::kSteps * kernels::nemo_gdp::kKeyDim);
        S.gdp_xmx.qg = S.alloc<bf16>(g_units * kernels::nemo_gdp::kChunk * kernels::nemo_gdp::kKeyDim);
        S.gdp_xmx.kt = S.alloc<bf16>(g_units * kernels::nemo_gdp::kSteps * kernels::nemo_gdp::kKeyDim);
        S.gdp_xmx.kt_lo = S.alloc<bf16>(g_units * kernels::nemo_gdp::kSteps * kernels::nemo_gdp::kKeyDim);
        S.gdp_xmx.mt = S.alloc<bf16>(g_units * kernels::nemo_gdp::kChunk * kernels::nemo_gdp::kSteps);
        S.gdp_xmx.uv = S.alloc<float>(g_units * kernels::nemo_gdp::kValDim * kernels::nemo_gdp::kSteps);
        S.gdp_xmx.gcv = S.alloc<float>(g_units);
      }

      S.dsa_q = S.alloc<float>(size_t(batch_) * lh_dsa * kDsaDim);
      S.dsa_kv = S.alloc<float>(size_t(batch_) * 2 * kDsaDim);
      S.dsa_res_bf16 = S.alloc<bf16>(size_t(batch_) * lh_dsa * kDsaDim);
      S.dsa_partials = S.alloc<float>(size_t(dsa_tile_) * lh_dsa * (kDsaTop / kDsaSeg) * kDsaPartial);
      S.dsa_idx_k = S.alloc<float>(size_t(batch_) * kIdxDim);
      S.dsa_norm_bf16 = S.alloc<bf16>(size_t(batch_) * kDim);
      S.dsa_idx_q = S.alloc<float>(size_t(batch_) * kIdxHeads * kIdxDim);
      S.dsa_hw = S.alloc<float>(size_t(batch_) * kIdxHeads);
      S.dsa_ranks = S.alloc<uint32_t>(size_t(dsa_tile_) * ctx_);
      if (dsa_xmx_)
        S.dsa_bm = S.alloc<uint32_t>(size_t(dsa_tile_) * static_cast<size_t>((ctx_ + 15) / 16));
      S.dsa_sel = S.alloc<int32_t>(size_t(dsa_tile_) * (kDsaTop + 1));
      if (dflash_)
        S.df_ykv = S.alloc<float>(size_t(batch_) * 2 * size_t(dflash_->config().kv_heads / C_) * 128);
      if (bulk_ar_on_) {
        const int bmax = std::min(batch_, bulk_vram_cap_rows);
        const size_t max_bytes = static_cast<size_t>(bmax) * bulk_i8_row_bytes(kBulkActiveMoeN);
        S.bulk_send[0] = S.alloc<uint8_t>(max_bytes);
        S.bulk_send[1] = S.alloc<uint8_t>(max_bytes);
        if (S.count_only) {
          S.counted += 2u * ((max_bytes + 65535u) / 65536u * 65536u);
        } else {
          bulk_max_rows_ = bmax;
          S.bulk_recv[0] = static_cast<uint8_t *>(fab_->alloc_stage(static_cast<size_t>(S.rank), max_bytes));
          S.bulk_recv[1] = static_cast<uint8_t *>(fab_->alloc_stage(static_cast<size_t>(S.rank), max_bytes));
          ensure(S.bulk_recv[0] != nullptr && S.bulk_recv[1] != nullptr, "bulk_recv alloc_stage failed");
        }
      }
    };

    // Largest batch whose scratch fits what the weights, the KV cache and the drafter left free on every card, less
    // vram_reserve_gib and what still loads after it. Slots and context decide that as much as the card's size does.
    auto fit_batch = [&] {
      auto set_batch = [&](int rows) {
        batch_ = rows;
        dsa_tile_ = dsa_tile_for(rows);
        copy_max_rows_ = std::min(16, rows);
      };
      set_batch(batch_);
      constexpr double kMiB = 1048576.0;
      std::vector<double> room(static_cast<size_t>(C_));
      bool known = !batch_pinned;
      for (int c = 0; c < C_ && known; ++c) {
        const auto vs = l0::vram_state(loader_->info(fab_->rank_index(static_cast<size_t>(c))));
        known = vs.ok;
        double later = cfg.vram_reserve_gib * 1024.0 + (c == 0 ? cfg.card0_later_gib * 1024.0 : 0.0);
        if (cfg.dflash_dir.empty() && !cfg.mtp.empty())  // the MTP sidecar: weights over the cards, its KV on each
          later += 1.72 * 1024.0 / C_ +
                   double(kv_total()) * double(arch::nemochonk::cache_bytes(kv_mode_)) / kMiB;
        room[static_cast<size_t>(c)] = double(vs.free) / kMiB - later;
      }
      for (const int most = batch_; known;) {
        bool fits = true;
        double need = 0.0;
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          S.count_only = true;
          S.counted = 0;
          alloc_batch_scratch(S);
          S.count_only = false;
          need = double(S.counted) / kMiB;
          if (dflash_ && C_ > 1)
            need += double(kernels::pair_rows_wire_words(batch_, kDim, C_)) * 4.0 / kMiB;
          fits = fits && need <= room[static_cast<size_t>(c)];
        }
        if (fits) {
          if (batch_ < most)
            std::fprintf(stderr, "NemoChonk: prompt batch %d instead of %d (%.0f MiB of buffers a card) to fit the free VRAM\n",
                         batch_, most, need);
          break;
        }
        // Starting anyway means an engine reset at the first large request, not an allocation error.
        if (batch_ <= 128) {
          char msg[256];
          std::snprintf(msg, sizeof msg,
                        "%d slots of %d tokens leave too little VRAM: the smallest prompt batch needs %.0f MiB a card, the "
                        "tightest card has %.0f. Lower --slots or --context, or use --vision-cpu 1 (XEN_NEMO_BATCH=N skips "
                        "this check)",
                        num_slots_, ctx_, need, std::max(0.0, *std::min_element(room.begin(), room.end())));
          ensure(false, msg);
        }
        set_batch(std::max(128, batch_ / 2));
      }
      for (auto &S : cs_)
        alloc_batch_scratch(S);
      if (bulk_ar_on_) {
        for (int c = 0; c < 2; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          void *ps[2] = {S.bulk_recv[0], S.bulk_recv[1]};
          fab_->ready_for_peer_copies(static_cast<size_t>(c), ps);
        }
      }
      emb_host_pinned_ = static_cast<uint16_t *>(fab_->alloc_host(size_t(batch_) * kDim * sizeof(uint16_t)));
      ensure(emb_host_pinned_ != nullptr, "pinned host staging alloc_host failed");
    };

    if (C_ > 1) {
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        S.wire.inbox = S.inbox;
        S.wire.peer_inbox = (C_ == 2) ? cs_[static_cast<size_t>(1 - c)].inbox : nullptr;
        if (C_ == 4) {
          S.wire.quad.card = c;
          for (int k = 0; k < 4; ++k) {
            S.wire.quad.inbox[static_cast<size_t>(k)] = cs_[static_cast<size_t>(k)].inbox;
            S.wire.quad.hop1_inbox[static_cast<size_t>(k)] = cs_[static_cast<size_t>(k)].hop1_inbox;
          }
        }
        S.wire.error = S.wire_err;
        S.wire.i8 = wire_i8_;
        S.wire.bf16 = wire_bf16_;
        S.wire.spin_backoff = fab_->spin_backoff();
        kernels::pair_wire_init(*S.q, kMoeArN, S.inbox, C_).wait_and_throw();
        if (S.hop1_inbox)
          kernels::pair_wire_init(*S.q, kMoeArN, S.hop1_inbox, 2).wait_and_throw();
      }
    }
    if (bulk_ar_on_) {
      std::vector<uint32_t> tab(4096u * 4u);
      for (uint32_t v = 0; v < 4096u; ++v)
        for (int k = 0; k < 4; ++k)
          tab[v * 4u + static_cast<uint32_t>(k)] = v;
      for (int c = 0; c < 2; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        S.bulk_flags = static_cast<uint32_t *>(fab_->alloc_mailbox(static_cast<size_t>(c), 2u * kBulkMaxLanes * 16u));
        S.bulk_tab = S.alloc<uint32_t>(tab.size());
        S.q->memcpy(S.bulk_tab, tab.data(), tab.size() * sizeof(uint32_t)).wait_and_throw();
        S.q->memset(S.bulk_flags, 0, 2u * kBulkMaxLanes * 16u).wait_and_throw();
        S.bulk_side = std::make_unique<sycl::queue>(fab_->card_context(static_cast<size_t>(c)),
                                                    fab_->device(static_cast<size_t>(c)), Fabric::queue_props(false));
        if (bulk_bcs_on_) {
          ze_device_handle_t dev = fab_->ze_device(static_cast<size_t>(c));
          ze_command_queue_desc_t qd{};
          qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
          qd.ordinal = fab_->copy(static_cast<size_t>(c)).ordinal();
          qd.index = 0;
          qd.flags = 0;
          qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
          qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
          if (zeCommandListCreateImmediate(fab_->ze_context(), dev, &qd, &S.bcs_list) == ZE_RESULT_SUCCESS) {
            ze_event_pool_desc_t epd{};
            epd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
            epd.flags = 0;
            epd.count = 4u * kBulkMaxLanes;
            if (zeEventPoolCreate(fab_->ze_context(), &epd, 1, &dev, &S.bcs_epool) == ZE_RESULT_SUCCESS) {
              bool ev_ok = true;
              for (int p = 0; p < 2 && ev_ok; ++p) {
                for (int t = 0; t < kBulkMaxLanes && ev_ok; ++t) {
                  ze_event_desc_t ed{};
                  ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
                  ed.signal = ZE_EVENT_SCOPE_FLAG_DEVICE;
                  ed.wait = ZE_EVENT_SCOPE_FLAG_DEVICE;
                  ed.index = static_cast<uint32_t>((p * kBulkMaxLanes + t) * 2);
                  if (zeEventCreate(S.bcs_epool, &ed, &S.bcs_mid_ev[p][t]) != ZE_RESULT_SUCCESS) ev_ok = false;
                  ed.index = static_cast<uint32_t>((p * kBulkMaxLanes + t) * 2 + 1);
                  if (ev_ok && zeEventCreate(S.bcs_epool, &ed, &S.bcs_done_ev[p][t]) != ZE_RESULT_SUCCESS) ev_ok = false;
                }
              }
              if (!ev_ok) {
                for (int p = 0; p < 2; ++p) {
                  for (int t = 0; t < kBulkMaxLanes; ++t) {
                    if (S.bcs_mid_ev[p][t]) { zeEventDestroy(S.bcs_mid_ev[p][t]); S.bcs_mid_ev[p][t] = nullptr; }
                    if (S.bcs_done_ev[p][t]) { zeEventDestroy(S.bcs_done_ev[p][t]); S.bcs_done_ev[p][t] = nullptr; }
                  }
                }
                zeEventPoolDestroy(S.bcs_epool); S.bcs_epool = nullptr;
                zeCommandListDestroy(S.bcs_list); S.bcs_list = nullptr;
                bulk_bcs_on_ = false;
              }
            } else {
              zeCommandListDestroy(S.bcs_list);
              S.bcs_list = nullptr;
              bulk_bcs_on_ = false;
            }
          } else {
            S.bcs_list = nullptr;
            bulk_bcs_on_ = false;
          }
        }
      }
    }

    if (is_pack_)
      load_pack_weights(cfg.dir, use_int8, use_int8_full);
    else
      load_gguf_weights(cfg.dir, use_int8, use_int8_full, router_gemm);

    // Issue #108: verify every card copy engine survived parallel load (catch silent bcs resets) and free stage RAM.
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      constexpr size_t kProbe = arch::nemochonk::kLoadHealthProbeBytes;
      std::array<uint8_t, kProbe> tx{}, rx{};
      arch::nemochonk::fill_upload_health_pattern(tx.data(), kProbe, c);
      uint8_t *probe_d = nullptr;
      S.uploader.run_locked([&]() {
        probe_d = sycl::aligned_alloc_device<uint8_t>(64, kProbe, *S.q);
        ensure(probe_d != nullptr, "post-load health probe alloc failed on card " + std::to_string(c));
        try {
          S.q->memcpy(probe_d, tx.data(), kProbe).wait_and_throw();
          S.q->memcpy(rx.data(), probe_d, kProbe).wait_and_throw();
        } catch (...) {
          sycl::free(probe_d, *S.q);
          throw;
        }
        sycl::free(probe_d, *S.q);
      });
      ensure(arch::nemochonk::verify_upload_health_pattern(rx.data(), kProbe, c),
             "post-load copy-engine health check failed on card " + std::to_string(c));
      S.release_upload_stage();
    }

    int n_dsa = 0, n_gdp = 0;
    for (int i = 0; i < 40; ++i) { if (cs_[0].blocks[static_cast<size_t>(i)].is_dsa) ++n_dsa; else ++n_gdp; }
    ensure(n_dsa == 8 && n_gdp == 32, "expected exactly 8 DSA and 32 GDP blocks");
    ensure(emb_table_ != nullptr, "missing token_embd.weight");
    pos_host_pinned_ = static_cast<int32_t *>(fab_->alloc_host(4 * sizeof(int32_t)));
    ensure(pos_host_pinned_ != nullptr, "pinned host staging alloc_host failed");

    cap_tap_of_.fill(-1);
    for (int j = 0; j < 5; ++j)
      cap_tap_of_[static_cast<size_t>(kDefaultTapLayers[static_cast<size_t>(j)])] = j;
    dflash_feat_of_.fill(-1);
    dflash_read_of_.fill(-1);
    {
      const char *md = std::getenv("XEN_NEMO_MULTI_DRAFT");
      if (md && md[0] == '0' && md[1] == '\0') {
        multi_draft_cap_ = 0;
      } else {
        multi_draft_cap_ =
            env_int("XEN_NEMO_MULTI_DRAFT_CAP", arch::nemochonk::kMaxMultiVerifyRows, 0,
                    arch::nemochonk::kMaxMultiVerifyRows);
      }
      multi_graphs_on_ = graphs_on_ && (env_int("XEN_NEMO_MULTI_GRAPHS", 1, 0, 1) != 0);
    }

    if (!cfg.dflash_dir.empty()) {
      ensure_verify_tapes(16);
      // Host-pinned [kVocab][kDim] BF16 embedding table owned by Fabric::ctx_ (freed in ~Fabric(), 0 GiB VRAM!)
      emb_pinned_ = static_cast<bf16 *>(fab_->alloc_host(size_t(kVocab) * kDim * sizeof(bf16)));
      std::memcpy(emb_pinned_, emb_table_, size_t(kVocab) * kDim * sizeof(bf16));
      emb_table_ = reinterpret_cast<const uint16_t *>(emb_pinned_);
      emb_table_owned_.clear();
      emb_table_owned_.shrink_to_fit();

      arch::DFlashOptions dop;
      dop.dense_bytes = cfg.dflash_dense_bytes > 0 ? cfg.dflash_dense_bytes : 1;
      dop.threads = env_int("XEN_NEMO_LOAD_THREADS", 12, 1, 40);
      dop.vocab = 0; // share full 262,144 target lm_head (0 GiB duplicate VRAM)
      dop.slots = num_slots_;
      dop.rows = 16;
      dop.prefill_rows = batch_; // the ceiling: fit_batch runs once the drafter is on the cards
      dop.ctx_defer = cfg.dflash_defer;
      const bool has_iq_experts =
          (iq3s_tensors_.load() + iq2s_tensors_.load() + iq2xxs_tensors_.load()) > 0;
      dflash_tree_on_ = (cfg.dflash_tree > 0);
      const double eff_cut =
          (!cfg.dflash_cut_explicit && has_iq_experts && dflash_tree_on_ && C_ <= 2)
              ? 0.25
              : cfg.dflash_cut;
      dop.conf_cut = eff_cut;
      dop.tree = dflash_tree_on_ ? std::clamp(cfg.dflash_tree, 1, kMaxTreeVerifyRows - 1) : 0;
      dop.tree_cut = dflash_tree_on_ ? eff_cut : 0.0;
      dop.tree_seqs = 1;
      if (dflash_tree_on_ && C_ <= 2 && !has_iq_experts)
        dop.tree_temp = 1.5; // v1.4.4 TP2/TP1 MXFP4 wide-tree optimum (T=1.0 +6..9 tok/s; override via XEN_DFLASH_TREE_TEMP)
      if (const char *te = std::getenv("XEN_DFLASH_TREE_TEMP"); te && *te) {
        const double tv = std::atof(te);
        if (tv > 0.0 && tv <= 10.0) dop.tree_temp = tv;
      }
      dop.wide = 1; // enables block_size up to 16 (draft depth 1..15)
      dop.tree_wide = dflash_tree_on_
                          ? std::clamp(cfg.dflash_tree_wide > 0 ? cfg.dflash_tree_wide : dop.tree, 1,
                                       kMaxTreeVerifyRows - 1)
                          : 15;
      // On NemoChonk DFlash-2, unnoised wide trees outperform DICE-noised trees at T=1.0 (+4.1 tok/s);
      // map "auto" -> off while honoring explicit "on" / "off".
      dop.tree_noise = (cfg.dflash_tree_noise == "auto") ? arch::DFlashOptions::TreeNoise::off
                                                         : arch::tree_noise_of(cfg.dflash_tree_noise);
      dop.profile = (std::getenv("XEN_DFLASH_PROF") != nullptr);

      arch::DFlashTarget tg;
      tg.hidden = kDim;
      // a readout drafter counts mixers and feed-forwards as layers of their own (72), a block drafter our 40 blocks
      const bool readout = arch::DFlashConfig::load(cfg.dflash_dir, 16).readout;
      int units = 0;
      for (const auto &b : cs_[0].blocks) units += b.has_ffn ? 2 : 1;
      tg.layers = readout ? units : 40;
      tg.readouts = true;
      tg.vocab = kVocab;
      tg.eos = {2};
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        tg.embed.push_back(emb_pinned_);
        arch::LmMat lm;
        if (S.df_head_w4_codes && S.df_head_w4_scales) {
          lm.w4 = kernels::W4Mat{S.df_head_w4_codes, S.df_head_w4_scales, S.lm_head.np, S.lm_head.k};
        } else {
          lm.d = kernels::DenseWeights{S.lm_head.data, S.lm_head.scale,
                                       S.lm_head.i8 ? kernels::DenseKind::i8 : kernels::DenseKind::bf16,
                                       S.lm_head.np, S.lm_head.k};
        }
        lm.n = S.lm_head.np;
        lm.k = S.lm_head.k;
        tg.lm.push_back(std::move(lm));
      }

      dflash_ = std::make_unique<arch::DFlash>(*fab_, cfg.dflash_dir, cfg.dir, tg, ctx_, dop);
      fit_batch();
      if (C_ == 2) {
        if (wire_i8_) dflash_->set_wire_i8(true);
        else if (wire_bf16_) dflash_->set_wire_bf16(true);
      } else if (C_ == 4 && wire_bf16_) {
        dflash_->set_wire_bf16(true);
      }
      int nf = 0;
      if (readout) {
        for (int i = 0, u = 0; i < 40; ++i) {
          u += cs_[0].blocks[static_cast<size_t>(i)].has_ffn ? 2 : 1;  // the next block's mixer, or the head after the last
          if ((dflash_read_of_[static_cast<size_t>(i)] = dflash_->feature_of(u)) >= 0) ++nf;
        }
        for (auto &S : cs_) S.df_read_d = S.alloc<bf16>(size_t(batch_) * kDim);
      } else {
        for (int l = 0; l < 40; ++l) {
          dflash_feat_of_[static_cast<size_t>(l)] = dflash_->feature_of(l);
          if (dflash_feat_of_[static_cast<size_t>(l)] >= 0) ++nf;
        }
      }
      ensure(nf == static_cast<int>(dflash_->config().target_layers.size()) && nf > 0,
             "DBlaze-2 drafter target_layer_ids failed to map onto NemoChonk blocks 0..39");
      const int max_d = std::min(dflash_->max_depth(), kMaxTreeVerifyRows - 1);
      if (dflash_tree_on_) {
        dflash_depth_ = std::min(dop.tree_wide, max_d);
      } else {
        dflash_depth_ = (cfg.dflash_depth > 0) ? std::min(cfg.dflash_depth, max_d) : max_d;
      }

      // Allocate DFlash prefill_ctx scratch & PairRowsWire mailboxes
      const bool pair_dir_df = (C_ == 4 && fab_->pair_direct_peer());
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        if (C_ > 1) {
          S.df_pf_inbox = static_cast<uint32_t *>(
              fab_->alloc_mailbox(static_cast<size_t>(c), kernels::pair_rows_wire_words(batch_, kDim, C_) * 4));
          if (pair_dir_df) {
            S.df_pf_hop1_inbox = static_cast<uint32_t *>(fab_->alloc_pair_mailbox(
                static_cast<size_t>(c), static_cast<size_t>(c ^ 1),
                kernels::pair_rows_wire_words(batch_, kDim, 2) * 4));
          }
        }
      }
      df_lend_.resize(static_cast<size_t>(C_));
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        if (C_ > 1) {
          S.df_pf_wire.inbox = S.df_pf_inbox;
          S.df_pf_wire.peer_inbox = (C_ == 2) ? cs_[static_cast<size_t>(1 - c)].df_pf_inbox : nullptr;
          if (C_ == 4) {
            S.df_pf_wire.quad.card = c;
            for (int k = 0; k < 4; ++k) {
              S.df_pf_wire.quad.inbox[static_cast<size_t>(k)] = cs_[static_cast<size_t>(k)].df_pf_inbox;
              S.df_pf_wire.quad.hop1_inbox[static_cast<size_t>(k)] = cs_[static_cast<size_t>(k)].df_pf_hop1_inbox;
            }
          }
          S.df_pf_wire.error = S.wire_err;
          S.df_pf_wire.rows_max = batch_;
          S.df_pf_wire.n_max = kDim;
          S.df_pf_wire.spin_backoff = fab_->spin_backoff();
          S.df_pf_wire.i8 = (C_ == 2) && wire_i8_;
          S.df_pf_wire.bf16 = wire_bf16_;
          kernels::pair_rows_wire_init(*S.q, batch_, kDim, S.df_pf_inbox, C_).wait_and_throw();
          if (S.df_pf_hop1_inbox)
            kernels::pair_rows_wire_init(*S.q, batch_, kDim, S.df_pf_hop1_inbox, 2).wait_and_throw();
        }
        df_lend_[static_cast<size_t>(c)] =
            arch::DFlash::Lend{S.x_bf16, S.skip_bf16, S.part, S.df_ykv, C_ > 1 ? &S.df_pf_wire : nullptr, nullptr, 0};
      }
      std::fprintf(stderr,
                   "NemoChonk TP%d DBlaze-2 drafter ready: dir=%s layers=%d block=%d depth=%d tree=%d(wide=%d,temp=%.2f) "
                   "taps=%d dense_bytes=%d head_w4=%d cut=%.3f card0_mib=%.1f\n",
                   C_, cfg.dflash_dir.c_str(), dflash_->config().layers, dflash_->config().block, dflash_depth_,
                   dop.tree, dop.tree_wide, dop.tree_temp > 0 ? dop.tree_temp : 1.0, nf, dop.dense_bytes,
                   dflash_head_w4_ ? 1 : 0, dflash_tree_on_ ? dop.tree_cut : dop.conf_cut,
                   double(dflash_->card_bytes(0)) / (1024.0 * 1024.0));
    } else if (!cfg.mtp.empty()) {
      fit_batch();
      load_mtp_sidecar(cfg.mtp, use_int8, use_int8_full);
      set_depth(cfg.mtp_depth > 0 ? cfg.mtp_depth : 3);
    } else {
      if (copy_lookup_)
        ensure_verify_tapes(4);
      fit_batch();
    }

    snaps_.resize(static_cast<size_t>(std::max(0, cfg.snapshots)));

    std::vector<sycl::queue *> cqs(static_cast<size_t>(C_));
    for (int c = 0; c < C_; ++c)
      cqs[static_cast<size_t>(c)] = cs_[static_cast<size_t>(c)].q;
    cands_ = std::make_unique<arch::HeadCands>(*fab_, vpc_, max_head_rows_);
    if (gpu_sample_on_)
      gpu_sampler_.init(cqs, std::min(max_head_rows_, GpuSampler::kMaxRows));

    const char *kv_str = (kv_mode_ == arch::nemochonk::KvMode::int4)    ? "int4(WHT64+FP8idx)"
                         : (kv_mode_ == arch::nemochonk::KvMode::int8_v4) ? "int8-v4"
                                                                          : "fp16";
    const char *fmt_str = is_mixed_pack_ ? "nemochonk-mixed-v1"
                                         : (is_iq_pack_ ? "nemochonk-iq-v1"
                                                        : (is_pack_ ? "nemochonk-mxfp4-v1" : "gguf"));
    std::string exp_str;
    auto add_exp_tag = [&](const char *tag, int cnt) {
      if (cnt > 0) {
        if (!exp_str.empty())
          exp_str += '+';
        exp_str += tag;
      }
    };
    add_exp_tag("mxfp4", mxfp4_tensors_.load());
    add_exp_tag("iq3s", iq3s_tensors_.load());
    add_exp_tag("iq2s", iq2s_tensors_.load());
    add_exp_tag("iq2xxs", iq2xxs_tensors_.load());
    add_exp_tag("int4", i4_tensors_.load());
    if (exp_str.empty())
      exp_str = "int4";
    const char *wire_str = C_ == 1 ? "none" : (wire_i8_ ? "i8" : (wire_bf16_ ? "bf16" : "fp32"));
    const char *ram_tape_str = ram_tape_mode_ == 2 ? "all" : (ram_tape_mode_ == 1 ? "rank0" : "off");
    std::fprintf(stderr,
                 "NemoChonk TP%d/EP%d ready: format=%s experts=%s(proj:mxfp4=%d,iq3s=%d,iq2s=%d,iq2xxs=%d,i4=%d) "
                 "kv=%s ctx=%d slots=%d batch=%d exp_a8=%d iq_xmx=%d mtp=%d(depth=%d) copy=%d gpusample=%d graphs=%d router_bf16=%d ram_tape=%s wire=%s\n",
                 C_, C_, fmt_str, exp_str.c_str(), mxfp4_tensors_.load(), iq3s_tensors_.load(), iq2s_tensors_.load(),
                 iq2xxs_tensors_.load(), i4_tensors_.load(),
                 kv_str, ctx_, num_slots_, batch_, expert_a8_ ? 1 : 0, iq_xmx_on_ ? 1 : 0, has_mtp_ ? 1 : 0, depth_,
                 copy_lookup_ ? 1 : 0, gpu_sample_on_ ? 1 : 0, graphs_on_ ? 1 : 0, router_bf16_ ? 1 : 0, ram_tape_str, wire_str);
  }

  ~TpModel() override {
    if (dflash_ && dflash_->stage_passes() > 0) {
      const int np = dflash_->stage_passes();
      const double *ms = dflash_->stage_ms();
      const char *const *nm = arch::DFlash::stage_names();
      double tot = 0.0;
      for (int i = 0; i < arch::DFlash::kStages; ++i) tot += ms[i];
      std::fprintf(stderr, "DBlaze-2 XEN_DFLASH_PROF (%d passes, total %.3f ms/pass):\n", np, tot / np);
      for (int i = 0; i < arch::DFlash::kStages; ++i)
        std::fprintf(stderr, "  [%d] %-28s %.3f ms/pass (%.1f%%)\n", i, nm[i], ms[i] / np, tot > 0 ? 100.0 * ms[i] / tot : 0.0);
    }
    if (vision_q_) { vision_q_->wait(); vision_q_.reset(); }
    graphs_.clear();
    multi_graphs_.clear();
    dflash_.reset();
    cands_.reset();
    gpu_sampler_.free_all();
    for (auto &s : cs_) {
      if (s.q)
        s.q->wait();
      if (s.bcs_list) {
        zeCommandListHostSynchronize(s.bcs_list, UINT64_MAX);
        zeCommandListDestroy(s.bcs_list);
        s.bcs_list = nullptr;
      }
      for (int p = 0; p < 2; ++p)
        for (int t = 0; t < kBulkMaxLanes; ++t) {
          if (s.bcs_mid_ev[p][t]) { zeEventDestroy(s.bcs_mid_ev[p][t]); s.bcs_mid_ev[p][t] = nullptr; }
          if (s.bcs_done_ev[p][t]) { zeEventDestroy(s.bcs_done_ev[p][t]); s.bcs_done_ev[p][t] = nullptr; }
        }
      if (s.bcs_epool) {
        zeEventPoolDestroy(s.bcs_epool);
        s.bcs_epool = nullptr;
      }
      if (s.bulk_side) {
        s.bulk_side->wait();
        s.bulk_side.reset();
      }
      s.free_all();
      if (fab_) {
        if (s.winners_host) { fab_->release(s.winners_host); s.winners_host = nullptr; }
        for (int p = 0; p < 2; ++p)
          if (s.bulk_recv[p]) { fab_->release(s.bulk_recv[p]); s.bulk_recv[p] = nullptr; }
        if (s.bulk_flags) { fab_->release(s.bulk_flags); s.bulk_flags = nullptr; }
      }
    }
    if (fab_) {
      if (emb_host_pinned_) { fab_->release(emb_host_pinned_); emb_host_pinned_ = nullptr; }
      if (pos_host_pinned_) { fab_->release(pos_host_pinned_); pos_host_pinned_ = nullptr; }
    }
  }

  // ---------- TpStepModel extensions ----------
  void set_vision_store(const arch::nemochonk::PixtralVisionStore *store) override { vision_store_ = store; }
  void set_engram_graft(engram_graft::GraftLayer *graft) override {
    if (engram_graft_ != graft) {
      for (int c = 0; c < C_; ++c) cs_[static_cast<size_t>(c)].q->wait();
      graphs_.clear();
      multi_graphs_.clear();
    }
    engram_graft_ = graft;
    if (graft) graft->init_slots(num_slots_, static_cast<int>(snaps_.size()));
  }
  sycl::queue *card0_queue() override {
    if (!vision_q_) {
      const auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
      ensure(!devs.empty(), "no GPU device for vision");
      vision_q_ = std::make_unique<sycl::queue>(devs[0], sycl::property::queue::in_order{});
    }
    return vision_q_.get();
  }
  std::vector<sycl::queue *> card_queues() override {
    std::vector<sycl::queue *> qs;
    qs.reserve(static_cast<size_t>(C_));
    for (int c = 0; c < C_; ++c) qs.push_back(cs_[static_cast<size_t>(c)].q);
    return qs;
  }
  double draft_seconds() const override { return draft_time_; }
  bool has_dflash() const override { return dflash_ != nullptr; }
  double dflash_draft_ms() const override { return dflash_ms_total_; }
  int dflash_passes() const override { return dflash_passes_; }
  void set_depth(int depth) override {
    if (dflash_) {
      ensure(depth >= 0 && depth <= dflash_->max_depth(), "invalid DBlaze-2 depth");
      dflash_depth_ = depth;
      return;
    }
    ensure(depth >= 0 && depth <= 3 && (!depth || has_mtp_), "invalid MTP depth");
    depth_ = depth;
  }
  void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) override {
    if (dflash_ && slot >= 0 && slot < num_slots_)
      dflash_->set_noise(slot, key, pos, inv_t);
  }
  void capture_enable(bool on) override {
    if (cap_on_ != on) {
      for (int c = 0; c < C_; ++c)
        cs_[static_cast<size_t>(c)].q->wait_and_throw();
      graphs_.clear();
      multi_graphs_.clear();
    }
    cap_on_ = on;
    cap_rows_ = 0;
    if (on) {
      ensure_verify_tapes(16);
      if (!cs_[0].cap_taps_d)
        cs_[0].cap_taps_d = cs_[0].alloc<bf16>(size_t(batch_) * 5 * kDim);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        if (!S.cap_head_d) S.cap_head_d = S.alloc<bf16>(size_t(batch_) * kDim);
        if (!S.cap_top1_d) S.cap_top1_d = S.alloc<CardTop1>(static_cast<size_t>(max_head_rows_));
      }
    }
  }
  bool capture_enabled() const override { return cap_on_; }
  int capture_chunk() const override { return batch_; }
  void capture_take(int rows, std::vector<uint16_t> &taps, std::vector<uint16_t> &head_input,
                    std::vector<int32_t> *picks_out, std::vector<float> *top1_logp_out) override {
    ensure(cap_on_, "capture_take called when capture is disabled");
    ensure(rows > 0 && rows == cap_rows_ && rows <= batch_, "capture_take: rows mismatch");
    taps.resize(size_t(rows) * 5 * kDim);
    head_input.resize(size_t(rows) * kDim);
    // S.streams, S.hc_head_read, and S.output_norm are replicated across all C_ cards, so Card 0 cap_head_d holds full [rows][kDim].
    auto ev_taps = cs_[0].q->memcpy(taps.data(), cs_[0].cap_taps_d, taps.size() * sizeof(uint16_t));
    auto ev_head = cs_[0].q->memcpy(head_input.data(), cs_[0].cap_head_d, head_input.size() * sizeof(uint16_t));
    ev_taps.wait_and_throw();
    ev_head.wait_and_throw();
    if (picks_out || top1_logp_out) {
      if (picks_out) picks_out->resize(static_cast<size_t>(rows));
      if (top1_logp_out) top1_logp_out->resize(static_cast<size_t>(rows));
      std::vector<std::vector<CardTop1>> h_top1(static_cast<size_t>(C_));
      for (int r0 = 0; r0 < rows; r0 += max_head_rows_) {
        const int m = std::min(max_head_rows_, rows - r0);
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          h_top1[static_cast<size_t>(c)].resize(static_cast<size_t>(m));
          run_mat_bf16(S, S.lm_head, S.cap_head_d + size_t(r0) * kDim, S.logits_d, m, false);
          k_row_max_sumexp(*S.q, S.logits_d, m, vpc_, S.cap_top1_d);
          S.q->memcpy(h_top1[static_cast<size_t>(c)].data(), S.cap_top1_d, size_t(m) * sizeof(CardTop1));
        }
        for (int c = 0; c < C_; ++c)
          cs_[static_cast<size_t>(c)].q->wait_and_throw();
        for (int r = 0; r < m; ++r) {
          float gmax = -1e30f;
          int32_t gidx = 0;
          for (int c = 0; c < C_; ++c) {
            const auto &ct = h_top1[static_cast<size_t>(c)][static_cast<size_t>(r)];
            if (ct.max_val > gmax) {
              gmax = ct.max_val;
              gidx = c * vpc_ + ct.argmax;
            }
          }
          double gse = 0.0;
          for (int c = 0; c < C_; ++c) {
            const auto &ct = h_top1[static_cast<size_t>(c)][static_cast<size_t>(r)];
            gse += std::exp(double(ct.max_val) - double(gmax)) * double(ct.sumexp);
          }
          if (picks_out) (*picks_out)[static_cast<size_t>(r0 + r)] = gidx;
          if (top1_logp_out)
            (*top1_logp_out)[static_cast<size_t>(r0 + r)] = static_cast<float>(-std::log(std::max(gse, 1e-30)));
        }
      }
    }
  }

  // ---------- Core StepModel metadata ----------
  int slots() const override { return num_slots_; }
  int64_t capacity() const override { return ctx_; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override {
    const int multi_r = (num_slots_ > 1 && multi_draft_cap_ > 0 && (dflash_ || (has_mtp_ && depth_ > 0)))
                            ? multi_draft_cap_
                            : 1;
    return std::max({num_slots_, has_mtp_ && depth_ ? 4 : 1, dflash_ ? (1 + dflash_depth_) : 1,
                     multi_r, cap_on_ ? 16 : 1, copy_lookup_ ? copy_max_rows_ : 1});
  }
  int step_rows_at(int sequences) const override {
    if (sequences <= 1)
      return std::max({1, has_mtp_ && depth_ ? 4 : 1, dflash_ ? (1 + dflash_depth_) : 1,
                       cap_on_ ? 16 : 1, copy_lookup_ ? copy_max_rows_ : 1});
    if (multi_draft_cap_ > 0 && (dflash_ || (has_mtp_ && depth_ > 0)))
      return std::min(max_rows(), multi_draft_cap_);
    return std::max(sequences, num_slots_);
  }
  int lookup_seg_rows_max() const override { return copy_lookup_ ? copy_max_rows_ : 0; }
  int draft_depth(int sequences) const override {
    const int base_d = dflash_ ? dflash_depth_ : (has_mtp_ ? depth_ : 0);
    return arch::nemochonk::multi_slot_draft_depth(base_d, sequences, num_slots_, multi_draft_cap_);
  }
  int prefill_chunk() const override { return chunk_; }
  int cand_tiles() const override { return cands_ ? arch::HeadCands::max_tiles() : 0; }
  bool device_sample() const override { return gpu_sample_on_; }

  // ---------- PR #65 KV Metrics ----------
  int64_t kv_fill_tokens() const override {
    int64_t total = 0;
    for (int p : slot_pos_) total += p;
    return total;
  }
  // The KV rows of slot s start here; a graph records it, so it is part of every graph's key.
  size_t kv_base(int s) const { return pool_.on() ? static_cast<size_t>(pool_.base(s)) : size_t(s) * ctx_; }
  size_t kv_total() const { return pool_.on() ? static_cast<size_t>(pool_.tokens()) : size_t(num_slots_) * ctx_; }
  // A graph scans the index up to a bucket past the position, and that must not run off the end of the pool.
  int kv_bucket(int bucket, size_t base) const { return static_cast<int>(std::min(size_t(bucket), kv_total() - base)); }
  void kv_guard(int slot, int64_t end) const {
    ensure(!pool_.on() || end <= pool_.held(slot), "KV write past the rows the slot reserved");
  }
  int64_t kv_pool_tokens() const override { return pool_.tokens(); }
  int64_t kv_free_tokens() const override { return pool_.on() ? pool_.free() : 0; }
  int64_t kv_held_tokens(int slot) const override { return pool_.on() ? pool_.held(slot) : 0; }
  int kv_page_tokens() const override { return static_cast<int>(KvPool::kPage); }
  void kv_trim(int slot, int64_t tokens) override {
    if (pool_.on()) pool_.trim(slot, tokens);
  }
  // Copied lookup rows and the drafter's trees write further ahead than the drafter's own depth.
  int64_t kv_ahead(int depth) const override {
    return std::max<int64_t>(core::StepModel::kv_ahead(depth), 2 + 2 * arch::nemochonk::kMaxMultiVerifyRows);
  }
  // The snapshot record holds the KV rows as well.
  bool spill_kv_record() const override { return false; }
  bool kv_reserve(int slot, int64_t tokens) override {
    if (!pool_.on()) return true;
    std::vector<KvMove> moves;
    if (!pool_.reserve(slot, tokens, moves)) return false;
    if (!moves.empty()) kv_move(moves);
    return true;
  }
  void kv_move(const std::vector<KvMove> &moves) {
    const double t0 = prof_now_ms();
    int64_t rows = 0;
    for (auto &S : cs_) S.q->wait_and_throw();
    for (const KvMove &m : moves) {
      rows += m.tokens;
      const int64_t d = std::abs(m.to - m.from);  // no copy longer than the distance: source and target never overlap
      for (auto &S : cs_) {
        auto shift = [&](auto *p, size_t per) {
          for (int64_t done = 0; done < m.tokens; done += d) {
            const int64_t n = std::min(d, m.tokens - done), at = m.to < m.from ? done : m.tokens - done - n;
            S.q->memcpy(p + size_t(m.to + at) * per, p + size_t(m.from + at) * per, size_t(n) * per * sizeof(*p));
          }
        };
        auto block = [&](TpBlock &b) {
          if (kv_mode_ == arch::nemochonk::KvMode::int4) {
            shift(b.int4_kv.keys, 128), shift(b.int4_kv.values, 128), shift(b.int4_kv.ks, 4), shift(b.int4_kv.vs, 4);
            shift(b.index_keys_fp8, kIdxDim);
          } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
            shift(b.packed_kv.keys, kDsaDim), shift(b.packed_kv.values, 128), shift(b.packed_kv.ks, 1), shift(b.packed_kv.vs, 8);
            shift(b.index_keys, kIdxDim);
          } else {
            shift(b.half_kv.keys, kDsaDim), shift(b.half_kv.values, kDsaDim), shift(b.index_keys, kIdxDim);
          }
        };
        for (auto &b : S.blocks)
          if (b.is_dsa) block(b);
        if (has_mtp_) block(S.mtp_blk);
      }
    }
    for (auto &S : cs_) S.q->wait_and_throw();
    std::fprintf(stderr, "NemoChonk: KV pool: %zu range(s), %lld tokens moved in %.1f ms\n", moves.size(),
                 static_cast<long long>(rows), prof_now_ms() - t0);
  }
  void kv_release(int slot) override {
    if (slot >= 0 && slot < num_slots_) {
      kv_trim(slot, 0);
      slot_pos_[static_cast<size_t>(slot)] = 0;
      tree_parents_[static_cast<size_t>(slot)].clear();
      if (engram_graft_) engram_graft_->reset_slot(slot);
    }
  }

  // ---------- Slot lifecycle & prefill ----------
  void begin(int slot) override {
    ensure(slot >= 0 && slot < num_slots_, "invalid slot");
    kv_trim(slot, 0);
    tree_parents_[static_cast<size_t>(slot)].clear();
    if (engram_graft_) engram_graft_->reset_slot(slot);
    const size_t hsz = gdp_hist_floats_per_card(), ssz = gdp_state_floats_per_card();
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      for (int i = 0; i < 40; ++i) {
        auto &b = S.blocks[static_cast<size_t>(i)];
        if (!b.is_dsa) {
          S.q->memset(b.gdp_history + size_t(slot) * hsz, 0, hsz * sizeof(float));
          S.q->memset(b.gdp_state + size_t(slot) * ssz, 0, ssz * sizeof(float));
        }
      }
      if (has_mtp_)
        S.q->memset(mtp_slot_hist(S, slot), 0, kDim * sizeof(float));
    }
    slot_pos_[static_cast<size_t>(slot)] = 0;
    if (dflash_)
      dflash_->settle(slot, 0);
    if (verifying_ && (verify_multi_ || verify_slot_ == slot)) {
      verifying_ = 0;
      verify_multi_ = false;
      verify_slots_.clear();
      verify_seg_row0_.clear();
      verify_seg_rows_.clear();
      verify_used_host_tape_ = false;
    }
    if (pending_slot_ == slot) {
      pending_slot_ = -1;
      pending_row_ = -1;
    }
    logits_ready_ = false;
    winners_ready_rows_ = 0;
    cached_picks_rows_ = 0;
  }

  void prefill(int slot, const int32_t *tokens, int n, int32_t) override {
    ensure(slot >= 0 && slot < num_slots_ && n > 0 && n <= ctx_ - slot_pos_[static_cast<size_t>(slot)],
           "invalid prefill range");
    kv_guard(slot, slot_pos_[static_cast<size_t>(slot)] + n);
    ensure(!cap_on_ || n <= batch_, "prefill under capture_enable requires n <= capture_chunk()");
    logits_ready_ = false;
    winners_ready_rows_ = 0;
    cached_picks_rows_ = 0;
    const int p_start = slot_pos_[static_cast<size_t>(slot)];
    if (prof_) prof_reset();
    for (int off = 0; off < n; off += batch_) {
      const int m = std::min(batch_, n - off);
      double emb_t0 = prof_ ? prof_now_ms() : 0.0;
      if (engram_graft_) engram_graft_->begin_prefill_chunk(slot, tokens + off, m);
      stage_tokens_host(tokens + off, m);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        S.q->memcpy(S.emb_d, emb_host_pinned_, size_t(m) * kDim * sizeof(uint16_t));
        k_unpack_emb(*S.q, S.emb_d, S.streams, m);
      }
      if (prof_) { prof_sync_all(); prof_acc_.emb += prof_now_ms() - emb_t0; prof_acc_.steps++; prof_acc_.tokens += m; }
      run_all_blocks_core(slot, p_start + off, m, /*prefill=*/true, /*graph_mode=*/false, 0, /*run_head=*/false, -1,
                          false, nullptr);
      if (dflash_)
        dflash_->prefill_ctx(m, p_start + off, slot, df_lend_, static_cast<int>(dflash_pf_par_++ & 1u), 0);
      if (has_mtp_ && depth_ > 0)
        mtp_prime(slot, p_start + off, tokens + off, m);
      for (int c = 0; c < C_; ++c)
        cs_[static_cast<size_t>(c)].q->wait_and_throw();
      pending_slot_ = slot;
      pending_row_ = m - 1;
    }
    slot_pos_[static_cast<size_t>(slot)] = p_start + n;
    if (prof_) prof_print("prefill", n);
  }

  int32_t prefill_pick() override {
    ensure_logits_ready();
    int32_t tok = -1;
    merge_picks(1, &tok);
    return tok;
  }

  void prefill_logits(std::vector<float> &row) override {
    ensure_logits_ready();
    logits(1, row);
  }

  // ---------- Decode step (untouched SYCL graph fast path for slots==1, batched TpSlotMap for multi-slot!) ----------
  void step(const std::vector<int> &slots, const int32_t *tokens) override {
    const int n_seqs = static_cast<int>(slots.size());
    ensure(n_seqs >= 1 && n_seqs <= num_slots_ && n_seqs <= 8, "invalid decode batch");
    uint32_t seen_slots = 0;
    for (int r = 0; r < n_seqs; ++r) {
      const int sr = slots[static_cast<size_t>(r)];
      ensure(sr >= 0 && sr < num_slots_, "invalid decode slot");
      ensure(!(seen_slots & (1u << sr)), "duplicate slot in decode batch");
      seen_slots |= (1u << sr);
      ensure(slot_pos_[static_cast<size_t>(sr)] < ctx_, "slot ctx overflow");
      kv_guard(sr, slot_pos_[static_cast<size_t>(sr)] + 1);
    }

    // Fast path: single active slot, no MTP/DBlaze/capture -> per-slot keyed full-model SYCL step graph!
    if (n_seqs == 1 && !has_mtp_ && !dflash_ && !cap_on_) {
      const int s0 = slots[0];
      if (engram_graft_) engram_graft_->begin_step_batch(slots, tokens);
      stage_tokens_host(tokens, 1);
      const int32_t cur_pos = slot_pos_[static_cast<size_t>(s0)];
      const int sparse = cur_pos >= kDsaTop ? 1 : 0;
      const int bucket = idx_bucket_for(cur_pos, ctx_);
      pos_host_pinned_[0] = cur_pos;
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        S.q->memcpy(S.emb_d, emb_host_pinned_, kDim * sizeof(uint16_t));
        S.q->memcpy(S.pos_d, pos_host_pinned_, sizeof(int32_t));
      }
      bool replayed = false;
      if (graphs_on_) {
        const bool graft_on = (engram_graft_ != nullptr && engram_graft_->alpha() != 0.0f);
        const GraphKey gkey{s0, 1, sparse, bucket, (graft_on ? 2u : 0u) | (parity_ & 1u), kv_base(s0)};
        auto git = graphs_.find(gkey);
        if (git == graphs_.end()) {
          namespace sx = sycl::ext::oneapi::experimental;
          const uint32_t par0 = parity_;
          std::vector<sx::command_graph<sx::graph_state::modifiable>> gs0;
          std::vector<sx::command_graph<sx::graph_state::modifiable>> gs;
          if (graft_on) {
            for (int c = 0; c < C_; ++c)
              gs0.emplace_back(cs_[static_cast<size_t>(c)].q->get_context(), cs_[static_cast<size_t>(c)].q->get_device());
          }
          for (int c = 0; c < C_; ++c)
            gs.emplace_back(cs_[static_cast<size_t>(c)].q->get_context(), cs_[static_cast<size_t>(c)].q->get_device());
          bool ok = false;
          try {
            if (graft_on) {
              for (int c = 0; c < C_; ++c)
                gs0[static_cast<size_t>(c)].begin_recording(*cs_[static_cast<size_t>(c)].q);
              run_all_blocks_core(s0, cur_pos, 1, false, true, bucket, false, -1, false, nullptr, 0, 0, 1);
              for (int c = 0; c < C_; ++c)
                gs0[static_cast<size_t>(c)].end_recording();
              for (int c = 0; c < C_; ++c)
                gs[static_cast<size_t>(c)].begin_recording(*cs_[static_cast<size_t>(c)].q);
              run_all_blocks_core(s0, cur_pos, 1, false, true, bucket, true, -1, false, nullptr, 0, 1, 40);
              for (int c = 0; c < C_; ++c)
                gs[static_cast<size_t>(c)].end_recording();
            } else {
              for (int c = 0; c < C_; ++c)
                gs[static_cast<size_t>(c)].begin_recording(*cs_[static_cast<size_t>(c)].q);
              run_all_blocks_core(s0, cur_pos, 1, false, true, bucket, true, -1, false, nullptr);
              for (int c = 0; c < C_; ++c)
                gs[static_cast<size_t>(c)].end_recording();
            }
            GraphEntry ent;
            ent.par_delta = parity_ - par0;
            if (graft_on) {
              for (int c = 0; c < C_; ++c)
                ent.exec_l0.push_back(gs0[static_cast<size_t>(c)].finalize());
            }
            for (int c = 0; c < C_; ++c)
              ent.exec.push_back(gs[static_cast<size_t>(c)].finalize());
            parity_ = par0;
            if (graphs_.size() >= 128) {
              for (int c = 0; c < C_; ++c) cs_[static_cast<size_t>(c)].q->wait();
              graphs_.clear();
            }
            git = graphs_.emplace(gkey, std::move(ent)).first;
            ok = true;
            if (!graphs_logged_) {
              graphs_logged_ = true;
              std::fprintf(stderr, "NemoChonk TP%d: SYCL step graph recorded (slot=%d sparse=%d bucket=%d graft=%d)\n",
                           C_, s0, sparse, bucket, static_cast<int>(graft_on));
            }
          } catch (const std::exception &ex) {
            for (auto &g : gs0) { try { g.end_recording(); } catch (...) {} }
            for (auto &g : gs) { try { g.end_recording(); } catch (...) {} }
            parity_ = par0;
            graphs_on_ = false;
            std::fprintf(stderr, "NemoChonk TP%d: SYCL step graph unavailable (%s), running eager\n", C_, ex.what());
          }
          if (ok) {
            if (graft_on) {
              for (int c = 0; c < C_; ++c)
                cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec_l0[static_cast<size_t>(c)]);
              engram_graft_->upload_staged_all(1);
            }
            for (int c = 0; c < C_; ++c)
              cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec[static_cast<size_t>(c)]);
            parity_ += git->second.par_delta;
            replayed = true;
          }
        } else {
          if (graft_on) {
            for (int c = 0; c < C_; ++c)
              cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec_l0[static_cast<size_t>(c)]);
            engram_graft_->upload_staged_all(1);
          }
          for (int c = 0; c < C_; ++c)
            cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec[static_cast<size_t>(c)]);
          parity_ += git->second.par_delta;
          replayed = true;
        }
      }
      if (!replayed) {
        for (int c = 0; c < C_; ++c)
          k_unpack_emb(*cs_[static_cast<size_t>(c)].q, cs_[static_cast<size_t>(c)].emb_d,
                       cs_[static_cast<size_t>(c)].streams, 1);
        run_all_blocks_core(s0, cur_pos, 1, false, false, 0, true, -1, false, nullptr);
      }
      slot_pos_[static_cast<size_t>(s0)] = cur_pos + 1;
      pending_slot_ = s0;
      pending_row_ = 0;
      last_rows_ = 1;
      logits_ready_ = true;
      winners_ready_rows_ = 1;
      cached_picks_rows_ = 0;
      return;
    }

    // Batched multi-slot (or MTP-enabled single-slot) decode
    if (engram_graft_) engram_graft_->begin_step_batch(slots, tokens);
    stage_tokens_host(tokens, n_seqs);
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.q->memcpy(S.emb_d, emb_host_pinned_, size_t(n_seqs) * kDim * sizeof(uint16_t));
      k_unpack_emb(*S.q, S.emb_d, S.streams, n_seqs);
    }
    if (n_seqs == 1) {
      const int s0 = slots[0];
      const int p0 = slot_pos_[static_cast<size_t>(s0)];
      run_all_blocks_core(s0, p0, 1, false, false, 0, true, -1, false, nullptr);
      if (dflash_)
        dflash_->pass({arch::DFlash::Seg{s0, p0, p0 + 1, tokens[0]}}, 1, 0, 0, 1);
      if (has_mtp_ && depth_ > 0)
        mtp_prime(s0, p0, tokens, 1);
      slot_pos_[static_cast<size_t>(s0)] = p0 + 1;
    } else {
      TpSlotMap smap{};
      smap.count = n_seqs;
      smap.n_segs = n_seqs;
      std::vector<arch::DFlash::Seg> dsegs;
      if (dflash_) dsegs.reserve(static_cast<size_t>(n_seqs));
      for (int r = 0; r < n_seqs; ++r) {
        smap.slot[r] = slots[static_cast<size_t>(r)];
        smap.pos[r] = slot_pos_[static_cast<size_t>(smap.slot[r])];
        smap.seg_slot[r] = smap.slot[r];
        smap.seg_row0[r] = r;
        smap.seg_rows[r] = 1;
        if (dflash_) dsegs.push_back(arch::DFlash::Seg{smap.slot[r], smap.pos[r], smap.pos[r] + 1, tokens[r]});
      }
      run_all_blocks_core(0, 0, n_seqs, false, false, 0, true, -1, false, &smap);
      if (dflash_)
        dflash_->pass(dsegs, 1, 0, 0, n_seqs);
      if (has_mtp_ && depth_ > 0) {
        for (int r = 0; r < n_seqs; ++r)
          mtp_prime_row(smap.slot[r], smap.pos[r], tokens[r], r);
      }
      for (int r = 0; r < n_seqs; ++r)
        slot_pos_[static_cast<size_t>(smap.slot[r])] += 1;
    }
    pending_slot_ = -1;
    pending_row_ = -1;
    last_rows_ = n_seqs;
    logits_ready_ = true;
    winners_ready_rows_ = n_seqs;
    cached_picks_rows_ = 0;
  }

  // ---------- Speculative Decoding (DBlaze-2 Chain/Tree + Native MTP + Copy Lookup) ----------
  void store_dflash_tree_parents(int slot, size_t n_drafts) {
    auto &dst = tree_parents_[static_cast<size_t>(slot)];
    dst.clear();
    if (!dflash_ || n_drafts == 0) return;
    const auto &tp = dflash_->tree_parents(0);
    if (tp.size() < n_drafts + 1) return;
    bool is_chain = true;
    for (size_t i = 1; i <= n_drafts; ++i)
      is_chain &= (tp[i] == static_cast<int>(i) - 1);
    if (!is_chain)
      dst.assign(tp.begin(), tp.begin() + static_cast<std::ptrdiff_t>(n_drafts + 1));
  }

  bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const override {
    return slots.size() == 1 && rows.size() == 1 && rows[0] <= kMaxTreeVerifyRows;
  }

  std::vector<int> draft_parents(int slot) const override {
    if (slot < 0 || slot >= num_slots_) return {};
    return tree_parents_[static_cast<size_t>(slot)];
  }

  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override {
    ensure(slot >= 0 && slot < num_slots_ && sequences >= 1, "invalid first_drafts");
    tree_parents_[static_cast<size_t>(slot)].clear();
    const int cap_d = draft_depth(sequences);
    if (cap_d <= 0 || depth <= 0)
      return {};
    if (dflash_) {
      const int avail = std::max(0, ctx_ - slot_pos_[static_cast<size_t>(slot)] - 1);
      const int d = std::min({depth, cap_d, avail});
      if (d <= 0) return {};
      auto res = dflash_->pass({arch::DFlash::Seg{slot, 0, slot_pos_[static_cast<size_t>(slot)], first}}, 0, 1 + d, 0,
                               sequences);
      dflash_ms_total_ += dflash_->draft_ms();
      ++dflash_passes_;
      draft_time_ += dflash_->draft_ms() * 1e-3;
      if (res.empty()) return {};
      if (static_cast<int>(res[0].size()) > d) res[0].resize(static_cast<size_t>(d));
      if (sequences == 1) store_dflash_tree_parents(slot, res[0].size());
      else tree_parents_[static_cast<size_t>(slot)].clear();
      return std::move(res[0]);
    }
    if (!has_mtp_ || !depth_)
      return {};
    return mtp_propose(slot, first, std::min(depth, cap_d));
  }

  void verify(const std::vector<SpecSeg> &segments) override {
    ensure(!segments.empty() && (depth_ > 0 || dflash_ || copy_lookup_ || cap_on_) && !verifying_,
           "invalid verify state");
    if (segments.size() > 1) {
      const int n_seqs = static_cast<int>(segments.size());
      ensure(n_seqs <= num_slots_ && n_seqs <= arch::nemochonk::kMaxSlots, "too many verify segments");
      uint32_t seen_slots = 0;
      std::vector<int> slots_v(static_cast<size_t>(n_seqs));
      std::vector<int> row0_v(static_cast<size_t>(n_seqs));
      std::vector<int> rows_v(static_cast<size_t>(n_seqs));
      std::vector<int32_t> toks_v;
      toks_v.reserve(arch::nemochonk::kMaxMultiVerifyRows);
      TpSlotMap smap{};
      smap.n_segs = n_seqs;
      int total_rows = 0;
      for (int k = 0; k < n_seqs; ++k) {
        const auto &s = segments[static_cast<size_t>(k)];
        ensure(s.slot >= 0 && s.slot < num_slots_ && !s.parent && s.tokens && s.rows >= 1,
               "invalid multi-slot verify segment");
        ensure(!(seen_slots & (1u << s.slot)), "duplicate slot in multi-slot verify");
        seen_slots |= (1u << s.slot);
        const int p0 = slot_pos_[static_cast<size_t>(s.slot)];
        ensure(p0 >= (cap_on_ ? 0 : 1) && s.rows <= ctx_ - p0, "invalid multi-slot verify range");
        ensure(total_rows + s.rows <= arch::nemochonk::kMaxMultiVerifyRows &&
                   total_rows + s.rows <= max_head_rows_ &&
                   total_rows + s.rows <= batch_,
               "multi-slot verify row budget exceeded");
        slots_v[static_cast<size_t>(k)] = s.slot;
        row0_v[static_cast<size_t>(k)] = total_rows;
        rows_v[static_cast<size_t>(k)] = s.rows;
        smap.seg_slot[k] = s.slot;
        smap.seg_row0[k] = total_rows;
        smap.seg_rows[k] = s.rows;
        for (int j = 0; j < s.rows; ++j) {
          const int r = total_rows + j;
          smap.slot[r] = s.slot;
          smap.pos[r] = p0 + j;
          toks_v.push_back(s.tokens[j]);
        }
        total_rows += s.rows;
      }
      smap.count = total_rows;
      const bool need_tape = (total_rows > n_seqs);
      if (need_tape)
        ensure(total_rows <= verify_tape_rows_, "multi-slot verify requires 16-row verify tape");

      bool boundary_any = false;
      uint8_t sparse_mask = 0;
      int bucket = 0;
      TpSegPos8 seg_p0{};
      for (int k = 0; k < n_seqs; ++k) {
        const int p0 = smap.pos[smap.seg_row0[k]];
        const int sr = smap.seg_rows[k];
        ensure(p0 >= 0 && sr >= 1 && p0 + sr <= ctx_, "multi-slot seg_p0 out of bounds");
        kv_guard(smap.seg_slot[k], p0 + sr);
        seg_p0.p[k] = static_cast<int32_t>(p0);
        if (p0 < kDsaTop && p0 + sr > kDsaTop) boundary_any = true;
        if (p0 >= kDsaTop) {
          sparse_mask |= static_cast<uint8_t>(1u << k);
          bucket = std::max(bucket, idx_bucket_for(p0 + sr - 1, ctx_));
        }
      }
      const bool graft_fits = (!engram_graft_ || engram_graft_->alpha() == 0.0f || total_rows <= engram_graft_->max_rows());
      const bool try_graph = multi_graphs_on_ && !boundary_any && !cap_on_ && graft_fits;

      if (engram_graft_) {
        std::vector<const int *> seg_parents(static_cast<size_t>(n_seqs), nullptr);
        engram_graft_->begin_verify_segments(slots_v, rows_v, toks_v.data(), seg_parents);
      }
      stage_tokens_host(toks_v.data(), total_rows);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        S.q->memcpy(S.emb_d, emb_host_pinned_, size_t(total_rows) * kDim * sizeof(uint16_t));
        if (try_graph) {
          // Upload live per-segment starting positions BY VALUE on EVERY call (capture & replay) before graph launch.
          // Zero host stack pointer lifetime hazard (unlike async memcpy from stack array).
          k_set_seg_pos(*S.q, S.pos_d, seg_p0, n_seqs);
        }
      }

      bool replayed = false;
      if (try_graph) {
        const bool graft_on = (engram_graft_ != nullptr && engram_graft_->alpha() != 0.0f);
        const uint64_t sig = arch::nemochonk::pack_slot_rows_sig(smap.seg_slot, smap.seg_rows, n_seqs);
        const uint8_t flags = static_cast<uint8_t>((graft_on ? 4u : 0u) | (need_tape ? 2u : 0u) | (parity_ & 1u));
        std::array<size_t, arch::nemochonk::kMaxSlots> bases{};
        for (int k = 0; k < n_seqs; ++k) bases[static_cast<size_t>(k)] = kv_base(smap.seg_slot[k]);
        const MultiGraphKey mkey{sig, sparse_mask, bucket, flags, bases};
        auto git = multi_graphs_.find(mkey);
        if (git == multi_graphs_.end()) {
          namespace sx = sycl::ext::oneapi::experimental;
          const uint32_t par0 = parity_;
          std::vector<sx::command_graph<sx::graph_state::modifiable>> gs0;
          std::vector<sx::command_graph<sx::graph_state::modifiable>> gs;
          if (graft_on) {
            for (int c = 0; c < C_; ++c)
              gs0.emplace_back(cs_[static_cast<size_t>(c)].q->get_context(),
                               cs_[static_cast<size_t>(c)].q->get_device());
          }
          for (int c = 0; c < C_; ++c)
            gs.emplace_back(cs_[static_cast<size_t>(c)].q->get_context(),
                            cs_[static_cast<size_t>(c)].q->get_device());
          bool ok = false;
          try {
            if (graft_on) {
              for (int c = 0; c < C_; ++c)
                gs0[static_cast<size_t>(c)].begin_recording(*cs_[static_cast<size_t>(c)].q);
              run_all_blocks_core(0, 0, total_rows, /*prefill=*/false, /*graph_mode=*/true, bucket, /*run_head=*/false,
                                  -1, need_tape, &smap, sparse_mask, 0, 1);
              for (int c = 0; c < C_; ++c)
                gs0[static_cast<size_t>(c)].end_recording();
              for (int c = 0; c < C_; ++c)
                gs[static_cast<size_t>(c)].begin_recording(*cs_[static_cast<size_t>(c)].q);
              run_all_blocks_core(0, 0, total_rows, /*prefill=*/false, /*graph_mode=*/true, bucket, /*run_head=*/true,
                                  -1, need_tape, &smap, sparse_mask, 1, 40);
              for (int c = 0; c < C_; ++c)
                gs[static_cast<size_t>(c)].end_recording();
            } else {
              for (int c = 0; c < C_; ++c)
                gs[static_cast<size_t>(c)].begin_recording(*cs_[static_cast<size_t>(c)].q);
              run_all_blocks_core(0, 0, total_rows, /*prefill=*/false, /*graph_mode=*/true, bucket, /*run_head=*/true,
                                  -1, need_tape, &smap, sparse_mask);
              for (int c = 0; c < C_; ++c)
                gs[static_cast<size_t>(c)].end_recording();
            }
            GraphEntry ent;
            ent.par_delta = parity_ - par0;
            if (graft_on) {
              for (int c = 0; c < C_; ++c)
                ent.exec_l0.push_back(gs0[static_cast<size_t>(c)].finalize());
            }
            for (int c = 0; c < C_; ++c)
              ent.exec.push_back(gs[static_cast<size_t>(c)].finalize());
            parity_ = par0;
            if (multi_graphs_.size() >= 64) {
              for (int c = 0; c < C_; ++c) cs_[static_cast<size_t>(c)].q->wait();
              multi_graphs_.clear();
            }
            git = multi_graphs_.emplace(mkey, std::move(ent)).first;
            ok = true;
          } catch (const std::exception &ex) {
            for (auto &g : gs0) { try { g.end_recording(); } catch (...) {} }
            for (auto &g : gs) { try { g.end_recording(); } catch (...) {} }
            parity_ = par0;
            multi_graphs_on_ = false;
            std::fprintf(stderr, "NemoChonk TP%d: multi-slot verify graph unavailable (%s), running eager\n",
                         C_, ex.what());
          }
          if (ok) {
            if (graft_on) {
              for (int c = 0; c < C_; ++c)
                cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec_l0[static_cast<size_t>(c)]);
              engram_graft_->upload_staged_all(total_rows);
            }
            for (int c = 0; c < C_; ++c)
              cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec[static_cast<size_t>(c)]);
            parity_ += git->second.par_delta;
            replayed = true;
          }
        } else {
          if (graft_on) {
            for (int c = 0; c < C_; ++c)
              cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec_l0[static_cast<size_t>(c)]);
            engram_graft_->upload_staged_all(total_rows);
          }
          for (int c = 0; c < C_; ++c)
            cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec[static_cast<size_t>(c)]);
          parity_ += git->second.par_delta;
          replayed = true;
        }
      }
      if (!replayed) {
        for (int c = 0; c < C_; ++c)
          k_unpack_emb(*cs_[static_cast<size_t>(c)].q, cs_[static_cast<size_t>(c)].emb_d,
                       cs_[static_cast<size_t>(c)].streams, total_rows);
        run_all_blocks_core(0, 0, total_rows, false, false, 0, true, -1, need_tape, &smap, 0);
      }
      if (cap_on_) cap_rows_ = total_rows;
      verify_slots_ = std::move(slots_v);
      verify_seg_row0_ = std::move(row0_v);
      verify_seg_rows_ = std::move(rows_v);
      verify_inputs_ = std::move(toks_v);
      verify_multi_ = true;
      verifying_ = total_rows;
      verify_used_host_tape_ = false;
      last_rows_ = total_rows;
      logits_ready_ = true;
      winners_ready_rows_ = total_rows;
      cached_picks_rows_ = 0;
      return;
    }
    const auto &s = segments.front();
    ensure(s.slot >= 0 && s.slot < num_slots_ && s.tokens && s.rows >= 1, "invalid verify segment");
    const int p0 = slot_pos_[static_cast<size_t>(s.slot)];
    ensure(p0 >= (cap_on_ ? 0 : 1) && s.rows <= ctx_ - p0 && s.rows <= max_head_rows_, "invalid verify range");
    kv_guard(s.slot, p0 + s.rows);

    verify_multi_ = false;
    verify_slots_.clear();
    verify_seg_row0_.clear();
    verify_seg_rows_.clear();
    verify_slot_ = s.slot;
    verifying_ = s.rows;
    verify_inputs_.assign(s.tokens, s.tokens + s.rows);
    verify_used_host_tape_ = (s.rows > verify_tape_rows_);
    verify_is_tree_ = (s.parent != nullptr);
    ensure(!verify_is_tree_ || (!verify_used_host_tape_ && s.rows <= kMaxTreeVerifyRows),
           "tree verify requires rows <= 16 and on-device verify tape");
    if (!verify_used_host_tape_) {
      build_tree_masks(s.parent, s.rows, tree_parent_h_.data(), tree_mask_h_.data(), tree_depth_h_.data());
    }

    if (verify_used_host_tape_) {
      // Save GDP state to host for rollback if needed
      const size_t hsz = gdp_hist_floats_per_card(), ssz = gdp_state_floats_per_card();
      copy_snap_gdp_.resize(static_cast<size_t>(C_));
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        copy_snap_gdp_[static_cast<size_t>(c)].resize(gdp_snap_floats_per_card());
        float *dst = copy_snap_gdp_[static_cast<size_t>(c)].data();
        for (int i = 0; i < 40; ++i) {
          auto &b = S.blocks[static_cast<size_t>(i)];
          if (b.is_dsa) continue;
          S.q->memcpy(dst, b.gdp_history + size_t(s.slot) * hsz, hsz * sizeof(float));
          S.q->memcpy(dst + hsz, b.gdp_state + size_t(s.slot) * ssz, ssz * sizeof(float));
          dst += hsz + ssz;
        }
        S.q->wait_and_throw();
      }
      if (has_mtp_) {
        copy_snap_mtp_hist_.resize(static_cast<size_t>(C_));
        for (int c = 0; c < C_; ++c) {
          copy_snap_mtp_hist_[static_cast<size_t>(c)].resize(kDim);
          cs_[static_cast<size_t>(c)].q->memcpy(copy_snap_mtp_hist_[static_cast<size_t>(c)].data(),
                                               mtp_slot_hist(cs_[static_cast<size_t>(c)], s.slot),
                                               kDim * sizeof(float)).wait_and_throw();
        }
      }
    }

    if (engram_graft_) {
      const int seg_slot_arr[1] = {s.slot};
      const int seg_len_arr[1] = {s.rows};
      const int *seg_parent_arr[1] = {s.parent};
      engram_graft_->begin_verify_segments(seg_slot_arr, seg_len_arr, s.tokens, seg_parent_arr);
    }
    stage_tokens_host(s.tokens, s.rows);
    const bool boundary = (p0 < kDsaTop && p0 + s.rows > kDsaTop);
    const bool graft_fits = (!engram_graft_ || engram_graft_->alpha() == 0.0f || s.rows <= engram_graft_->max_rows());
    const bool try_graph = graphs_on_ && !verify_used_host_tape_ && !boundary && graft_fits;
    const int32_t cur_pos = static_cast<int32_t>(p0);
    const int sparse = (p0 >= kDsaTop) ? 1 : 0;
    const int bucket = sparse ? idx_bucket_for(p0 + s.rows - 1, ctx_) : 0;
    TpTreeMeta16 tree_meta_val{};
    if (!verify_used_host_tape_) {
      for (int r = 0; r < s.rows; ++r) {
        tree_meta_val.parent[r] = tree_parent_h_[static_cast<size_t>(r)];
        tree_meta_val.mask[r] = tree_mask_h_[static_cast<size_t>(r)];
      }
    }
    if (try_graph) pos_host_pinned_[0] = cur_pos;
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.q->memcpy(S.emb_d, emb_host_pinned_, size_t(s.rows) * kDim * sizeof(uint16_t));
      if (!verify_used_host_tape_) {
        k_set_tree_meta(*S.q, S.tree_parent_d, S.tree_mask_d, tree_meta_val, s.rows);
      }
      if (try_graph)
        S.q->memcpy(S.pos_d, pos_host_pinned_, sizeof(int32_t));
    }
    bool replayed = false;
    if (try_graph) {
      const bool graft_on = (engram_graft_ != nullptr && engram_graft_->alpha() != 0.0f);
      // Negative rows key distinguishes verify-tape graphs from plain decode graphs
      const GraphKey gkey{s.slot, -s.rows, sparse, bucket, (graft_on ? 2u : 0u) | (parity_ & 1u), kv_base(s.slot)};
      auto git = graphs_.find(gkey);
      if (git == graphs_.end()) {
        namespace sx = sycl::ext::oneapi::experimental;
        const uint32_t par0 = parity_;
        std::vector<sx::command_graph<sx::graph_state::modifiable>> gs0;
        std::vector<sx::command_graph<sx::graph_state::modifiable>> gs;
        if (graft_on) {
          for (int c = 0; c < C_; ++c)
            gs0.emplace_back(cs_[static_cast<size_t>(c)].q->get_context(), cs_[static_cast<size_t>(c)].q->get_device());
        }
        for (int c = 0; c < C_; ++c)
          gs.emplace_back(cs_[static_cast<size_t>(c)].q->get_context(), cs_[static_cast<size_t>(c)].q->get_device());
        bool ok = false;
        try {
          if (graft_on) {
            for (int c = 0; c < C_; ++c)
              gs0[static_cast<size_t>(c)].begin_recording(*cs_[static_cast<size_t>(c)].q);
            run_all_blocks_core(s.slot, p0, s.rows, /*prefill=*/false, /*graph_mode=*/true, bucket, /*run_head=*/false,
                                -1, /*gdp_verify_tape=*/(s.rows > 1), nullptr, 0, 0, 1);
            for (int c = 0; c < C_; ++c)
              gs0[static_cast<size_t>(c)].end_recording();
            for (int c = 0; c < C_; ++c)
              gs[static_cast<size_t>(c)].begin_recording(*cs_[static_cast<size_t>(c)].q);
            run_all_blocks_core(s.slot, p0, s.rows, /*prefill=*/false, /*graph_mode=*/true, bucket, /*run_head=*/true,
                                -1, /*gdp_verify_tape=*/(s.rows > 1), nullptr, 0, 1, 40);
            for (int c = 0; c < C_; ++c)
              gs[static_cast<size_t>(c)].end_recording();
          } else {
            for (int c = 0; c < C_; ++c)
              gs[static_cast<size_t>(c)].begin_recording(*cs_[static_cast<size_t>(c)].q);
            run_all_blocks_core(s.slot, p0, s.rows, /*prefill=*/false, /*graph_mode=*/true, bucket, /*run_head=*/true,
                                -1, /*gdp_verify_tape=*/(s.rows > 1), nullptr);
            for (int c = 0; c < C_; ++c)
              gs[static_cast<size_t>(c)].end_recording();
          }
          GraphEntry ent;
          ent.par_delta = parity_ - par0;
          if (graft_on) {
            for (int c = 0; c < C_; ++c)
              ent.exec_l0.push_back(gs0[static_cast<size_t>(c)].finalize());
          }
          for (int c = 0; c < C_; ++c)
            ent.exec.push_back(gs[static_cast<size_t>(c)].finalize());
          parity_ = par0;
          if (graphs_.size() >= 128) {
            for (int c = 0; c < C_; ++c) cs_[static_cast<size_t>(c)].q->wait();
            graphs_.clear();
          }
          git = graphs_.emplace(gkey, std::move(ent)).first;
          ok = true;
          std::fprintf(stderr, "NemoChonk TP%d: verify SYCL graph recorded (slot=%d rows=%d sparse=%d bucket=%d graft=%d)\n",
                       C_, s.slot, s.rows, sparse, bucket, static_cast<int>(graft_on));
        } catch (const std::exception &ex) {
          for (auto &g : gs0) { try { g.end_recording(); } catch (...) {} }
          for (auto &g : gs) { try { g.end_recording(); } catch (...) {} }
          parity_ = par0;
          graphs_on_ = false;
          std::fprintf(stderr, "NemoChonk TP%d: MTP verify graph unavailable (%s), running eager\n", C_, ex.what());
        }
        if (ok) {
          if (graft_on) {
            for (int c = 0; c < C_; ++c)
              cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec_l0[static_cast<size_t>(c)]);
            engram_graft_->upload_staged_all(s.rows);
          }
          for (int c = 0; c < C_; ++c)
            cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec[static_cast<size_t>(c)]);
          parity_ += git->second.par_delta;
          replayed = true;
        }
      } else {
        if (graft_on) {
          for (int c = 0; c < C_; ++c)
            cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec_l0[static_cast<size_t>(c)]);
          engram_graft_->upload_staged_all(s.rows);
        }
        for (int c = 0; c < C_; ++c)
          cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec[static_cast<size_t>(c)]);
        parity_ += git->second.par_delta;
        replayed = true;
      }
    }
    if (!replayed) {
      for (int c = 0; c < C_; ++c)
        k_unpack_emb(*cs_[static_cast<size_t>(c)].q, cs_[static_cast<size_t>(c)].emb_d,
                     cs_[static_cast<size_t>(c)].streams, s.rows);
      if (dec_prof_) prof_reset();
      run_all_blocks_core(s.slot, p0, s.rows, /*prefill=*/false, /*graph_mode=*/false, 0, /*run_head=*/true, -1,
                          /*gdp_verify_tape=*/(s.rows > 1) && !verify_used_host_tape_, nullptr);
      if (dec_prof_) { ++prof_acc_.steps; prof_print("verify", s.rows); }
    }
    if (cap_on_) cap_rows_ = s.rows;
    last_rows_ = s.rows;
    logits_ready_ = true;
    winners_ready_rows_ = s.rows;
    cached_picks_rows_ = 0;
  }

  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &accepted) override {
    if (verify_multi_) {
      for (int sl : verify_slots_) tree_parents_[static_cast<size_t>(sl)].clear();
      const int n_seqs = static_cast<int>(verify_slots_.size());
      ensure(static_cast<int>(accepted.size()) == n_seqs && verifying_ > 0 &&
                 static_cast<int>(verify_seg_row0_.size()) == n_seqs &&
                 static_cast<int>(verify_seg_rows_.size()) == n_seqs,
             "invalid multi-slot accept");
      const int max_d = active_draft_depth();
      for (int k = 0; k < n_seqs; ++k) {
        const auto &a = accepted[static_cast<size_t>(k)];
        const int r0 = verify_seg_row0_[static_cast<size_t>(k)];
        const int sr = verify_seg_rows_[static_cast<size_t>(k)];
        ensure(!a.path && a.next && a.n >= 1 && a.n <= sr && a.depth >= 0 && a.depth <= max_d,
               "invalid multi-slot accept item");
        ensure(std::equal(a.next, a.next + a.n - 1, verify_inputs_.begin() + r0 + 1),
               "non-prefix multi-slot acceptance");
      }

      // Build fused multi-slot GDP rollback map (submitted asynchronously AFTER dflash_->pass() so
      // rollback never blocks DBlaze-2 drafting; same in-order queue guarantees strict ordering).
      TpRollbackMap rmap{};
      rmap.count = 0;
      for (int k = 0; k < n_seqs; ++k) {
        const int sr = verify_seg_rows_[static_cast<size_t>(k)];
        const int an = accepted[static_cast<size_t>(k)].n;
        if (an >= sr) continue;
        rmap.slot[rmap.count] = verify_slots_[static_cast<size_t>(k)];
        rmap.tape_row[rmap.count] = verify_seg_row0_[static_cast<size_t>(k)] + (an - 1);
        ++rmap.count;
      }
      auto submit_multi_rollback = [&]() {
        if (rmap.count <= 0) return;
        const size_t hsz = gdp_hist_floats_per_card(), ssz = gdp_state_floats_per_card();
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          k_gdp_rollback_all_layers(*S.q, S.gdp_hist_ptrs_d, S.gdp_state_ptrs_d, S.gdp_hist_tape_ptrs_d,
                                    S.gdp_state_tape_ptrs_d, S.gdp_layer_count, hsz, ssz, rmap);
        }
      };

      if (has_mtp_ && depth_ > 0) {
        for (int k = 0; k < n_seqs; ++k) {
          const int sl = verify_slots_[static_cast<size_t>(k)];
          const int p0 = slot_pos_[static_cast<size_t>(sl)];
          const int r0 = verify_seg_row0_[static_cast<size_t>(k)];
          const int an = accepted[static_cast<size_t>(k)].n;
          for (int j = 0; j < an; ++j)
            mtp_prime_row(sl, p0 + j, verify_inputs_[static_cast<size_t>(r0 + j)], r0 + j);
        }
      }

      const std::vector<int> slots_done = verify_slots_;
      const std::vector<int> row0_done = verify_seg_row0_;
      const int total_done = verifying_;
      std::vector<int> p0_done(static_cast<size_t>(n_seqs));
      std::vector<int> keep_done(static_cast<size_t>(n_seqs));
      for (int k = 0; k < n_seqs; ++k) {
        const int sl = slots_done[static_cast<size_t>(k)];
        p0_done[static_cast<size_t>(k)] = slot_pos_[static_cast<size_t>(sl)];
        keep_done[static_cast<size_t>(k)] = accepted[static_cast<size_t>(k)].n;
        slot_pos_[static_cast<size_t>(sl)] = p0_done[static_cast<size_t>(k)] + keep_done[static_cast<size_t>(k)];
        if (engram_graft_) engram_graft_->commit_verify(sl, keep_done[static_cast<size_t>(k)] - 1);
      }
      verifying_ = 0;
      verify_multi_ = false;
      verify_slots_.clear();
      verify_seg_row0_.clear();
      verify_seg_rows_.clear();
      verify_used_host_tape_ = false;
      logits_ready_ = false;
      winners_ready_rows_ = 0;
      cached_picks_rows_ = 0;

      std::vector<std::vector<int32_t>> out(static_cast<size_t>(n_seqs));
      if (dflash_) {
        std::vector<int> want_d(static_cast<size_t>(n_seqs), 0);
        std::map<int, std::vector<int>> groups; // block_rows -> segment indices (0 = context-only)
        for (int k = 0; k < n_seqs; ++k) {
          const auto &a = accepted[static_cast<size_t>(k)];
          const int sl = slots_done[static_cast<size_t>(k)];
          const int avail = std::max(0, ctx_ - slot_pos_[static_cast<size_t>(sl)] - 1);
          const int d = (a.depth > 0) ? std::min({a.depth, dflash_depth_, avail}) : 0;
          want_d[static_cast<size_t>(k)] = d;
          const int blk = (d >= 1) ? (1 + d) : 0;
          groups[blk].push_back(k);
        }
        dflash_->save_step_features(total_done);
        for (const auto &[blk, grp] : groups) {
          const auto chunks = arch::nemochonk::plan_dflash_chunks(
              grp, p0_done, keep_done, blk, ctx_, arch::nemochonk::kMaxMultiVerifyRows, kernels::kMaxSegs);
          for (const auto &ch : chunks) {
            const int cn = static_cast<int>(ch.seg_idx.size());
            int map[arch::DFlash::kRows] = {};
            std::vector<arch::DFlash::Seg> dsegs;
            dsegs.reserve(static_cast<size_t>(cn));
            for (int idx = 0; idx < cn; ++idx) {
              const int s = ch.seg_idx[static_cast<size_t>(idx)];
              const int sl = slots_done[static_cast<size_t>(s)];
              const int p0 = p0_done[static_cast<size_t>(s)];
              const int an = keep_done[static_cast<size_t>(s)];
              dsegs.push_back(arch::DFlash::Seg{sl, p0, p0 + an, accepted[static_cast<size_t>(s)].next[an - 1]});
              for (int r = 0; r < ch.ctx_rows; ++r)
                map[idx * ch.ctx_rows + r] = row0_done[static_cast<size_t>(s)] + std::min(r, an - 1);
            }
            dflash_->stage_step_features(map, cn * ch.ctx_rows);
            // step_seqs = n_seqs (total sequences in this engine step, matching qwen38/model.cpp)
            auto res = dflash_->pass(dsegs, ch.ctx_rows, blk, 0, n_seqs);
            dflash_ms_total_ += dflash_->draft_ms();
            if (blk > 0) ++dflash_passes_;
            draft_time_ += dflash_->draft_ms() * 1e-3;
            if (blk > 0) {
              for (int idx = 0; idx < cn && idx < static_cast<int>(res.size()); ++idx) {
                const int s = ch.seg_idx[static_cast<size_t>(idx)];
                const int d = want_d[static_cast<size_t>(s)];
                if (static_cast<int>(res[static_cast<size_t>(idx)].size()) > d)
                  res[static_cast<size_t>(idx)].resize(static_cast<size_t>(d));
                tree_parents_[static_cast<size_t>(slots_done[static_cast<size_t>(s)])].clear();
                out[static_cast<size_t>(s)] = std::move(res[static_cast<size_t>(idx)]);
              }
            }
          }
        }
        submit_multi_rollback();
      } else if (has_mtp_ && depth_ > 0) {
        submit_multi_rollback();
        for (int k = 0; k < n_seqs; ++k) {
          const auto &a = accepted[static_cast<size_t>(k)];
          if (a.depth <= 0) continue;
          const int sl = slots_done[static_cast<size_t>(k)];
          out[static_cast<size_t>(k)] = mtp_propose(sl, a.next[a.n - 1], std::min(a.depth, depth_));
        }
      } else {
        submit_multi_rollback();
      }
      return out;
    }
    ensure(accepted.size() == 1 && verifying_ > 0, "no verify pending");
    const auto &a = accepted.front();
    const int slot = verify_slot_;
    const int p0 = slot_pos_[static_cast<size_t>(slot)];
    const int max_d = active_draft_depth();
    ensure(a.next && a.n >= 1 && a.n <= verifying_ && a.depth >= 0 && a.depth <= max_d, "invalid accept");
    ensure(!a.path || verify_is_tree_, "accept path without tree verify");
    ensure(!verify_is_tree_ || a.path || a.n == 1, "tree verify accept >1 requires path");
    bool need_compact = false;
    TreeCompactMap cmap{};
    cmap.n = a.n;
    if (a.path) {
      ensure(a.path[0] == 0, "accept path must start at root 0");
      cmap.src[0] = 0;
      for (int i = 1; i < a.n; ++i) {
        const int r = a.path[i];
        ensure(r > a.path[i - 1] && r < verifying_, "accept path must strictly ascend within verify rows");
        ensure(tree_parent_h_[static_cast<size_t>(r)] == a.path[i - 1], "accept path does not follow tree parent");
        ensure(a.next[i - 1] == verify_inputs_[static_cast<size_t>(r)], "accept path token mismatch");
        cmap.src[i] = r;
        if (r != i) need_compact = true;
      }
    } else {
      ensure(std::equal(a.next, a.next + a.n - 1, verify_inputs_.begin() + 1), "non-prefix acceptance");
      for (int i = 0; i < a.n; ++i) cmap.src[i] = i;
    }

    const int leaf = a.path ? a.path[a.n - 1] : (a.n - 1);
    const size_t hsz = gdp_hist_floats_per_card(), ssz = gdp_state_floats_per_card();
    const bool need_dev_rollback = (leaf != verifying_ - 1) && !verify_used_host_tape_;
    if (leaf != verifying_ - 1 && verify_used_host_tape_) {
      ensure(!a.path, "tree verify cannot use host-tape fallback");
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        const float *src = copy_snap_gdp_[static_cast<size_t>(c)].data();
        for (int i = 0; i < 40; ++i) {
          auto &b = S.blocks[static_cast<size_t>(i)];
          if (b.is_dsa) continue;
          S.q->memcpy(b.gdp_history + size_t(slot) * hsz, src, hsz * sizeof(float));
          S.q->memcpy(b.gdp_state + size_t(slot) * ssz, src + hsz, ssz * sizeof(float));
          src += hsz + ssz;
        }
        if (has_mtp_)
          S.q->memcpy(mtp_slot_hist(S, slot), copy_snap_mtp_hist_[static_cast<size_t>(c)].data(), kDim * sizeof(float)).wait_and_throw();
      }
      if (engram_graft_) engram_graft_->begin_prefill_chunk(slot, verify_inputs_.data(), a.n);
      stage_tokens_host(verify_inputs_.data(), a.n);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        S.q->memcpy(S.emb_d, emb_host_pinned_, size_t(a.n) * kDim * sizeof(uint16_t));
        k_unpack_emb(*S.q, S.emb_d, S.streams, a.n);
      }
      run_all_blocks_core(slot, p0, a.n, false, false, 0, false, -1, false, nullptr);
    } else if (engram_graft_) {
      engram_graft_->commit_verify(slot, leaf);
    }
    auto submit_single_rollback = [&]() {
      if (need_dev_rollback) {
        TpRollbackMap rmap{};
        rmap.slot[0] = slot;
        rmap.tape_row[0] = leaf;
        rmap.count = 1;
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          k_gdp_rollback_all_layers(*S.q, S.gdp_hist_ptrs_d, S.gdp_state_ptrs_d, S.gdp_hist_tape_ptrs_d,
                                    S.gdp_state_tape_ptrs_d, S.gdp_layer_count, hsz, ssz, rmap);
        }
      }
      if (need_compact) {
        // Compact accepted tree path rows into contiguous DSA KV + index slots [p0 .. p0 + a.n - 1]
        const size_t base_off = kv_base(slot);
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          for (int i = 0; i < 40; ++i) {
            auto &b = S.blocks[static_cast<size_t>(i)];
            if (!b.is_dsa) continue;
            if (kv_mode_ == arch::nemochonk::KvMode::int4)
              k_compact_int4_kv(*S.q, b.int4_kv, b.index_keys_fp8, base_off, p0, cmap);
            else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4)
              k_compact_packed_kv(*S.q, b.packed_kv, b.index_keys, base_off, p0, cmap);
            else
              k_compact_half_kv(*S.q, b.half_kv, b.index_keys, base_off, p0, cmap);
          }
        }
      }
    };
    if (has_mtp_ && depth_ > 0)
      mtp_prime(slot, p0, verify_inputs_.data(), a.n);
    const int prev_verifying = verifying_;
    slot_pos_[static_cast<size_t>(slot)] = p0 + a.n;
    verifying_ = 0;
    verify_is_tree_ = false;
    verify_used_host_tape_ = false;
    logits_ready_ = false;
    winners_ready_rows_ = 0;
    cached_picks_rows_ = 0;
    tree_parents_[static_cast<size_t>(slot)].clear();
    if (dflash_) {
      if (need_compact) {
        dflash_->save_step_features(prev_verifying);
        int fmap[arch::DFlash::kRows]{};
        for (int i = 0; i < a.n; ++i) fmap[i] = cmap.src[i];
        dflash_->stage_step_features(fmap, a.n);
      }
      const int avail = std::max(0, ctx_ - (p0 + a.n) - 1);
      const int d = (a.depth > 0) ? std::min({a.depth, dflash_depth_, avail}) : 0;
      const int block_rows = (d >= 1) ? (1 + d) : 0;
      ensure(a.n <= 16 && block_rows <= 16, "dflash pass row budget exceeded");
      auto res = dflash_->pass({arch::DFlash::Seg{slot, p0, p0 + a.n, a.next[a.n - 1]}}, a.n, block_rows, 0, 1);
      dflash_ms_total_ += dflash_->draft_ms();
      ++dflash_passes_;
      draft_time_ += dflash_->draft_ms() * 1e-3;
      // Submit 1-kernel batched GDP rollback asynchronously AFTER dflash_->pass() returns!
      // Same in-order SYCL queue guarantees strict ordering before any next verify/step/snap/spill.
      submit_single_rollback();
      if (block_rows == 0 || res.empty()) return {{}};
      if (static_cast<int>(res[0].size()) > d) res[0].resize(static_cast<size_t>(d));
      store_dflash_tree_parents(slot, res[0].size());
      return {std::move(res[0])};
    }
    submit_single_rollback();
    if (has_mtp_ && depth_ > 0 && a.depth > 0)
      return {mtp_propose(slot, a.next[a.n - 1], std::min(a.depth, depth_))};
    return {{}};
  }

  // ---------- Picks, Logits, HeadCands, On-Device GPU Sampling ----------
  void picks(int rows, int32_t *out) override {
    ensure(logits_ready_ && rows >= 1 && rows <= last_rows_, "picks without logits");
    if (rows <= GpuSampler::kMaxRows) {
      merge_picks_with_max(rows, out, cached_rmax_.data());
      for (int r = 0; r < rows; ++r) cached_picks_[static_cast<size_t>(r)] = out[r];
      cached_picks_rows_ = rows;
    } else {
      merge_picks(rows, out);
      cached_picks_rows_ = 0;
    }
  }

  void logits(int rows, std::vector<float> &out) override {
    ensure(logits_ready_ && rows >= 1 && rows <= last_rows_, "logits without step");
    out.resize(size_t(rows) * kVocab);
    std::vector<float> shard(size_t(rows) * vpc_);
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.q->memcpy(shard.data(), S.logits_d, shard.size() * sizeof(float)).wait_and_throw();
      for (int r = 0; r < rows; ++r)
        std::memcpy(out.data() + size_t(r) * kVocab + size_t(c) * vpc_, shard.data() + size_t(r) * vpc_,
                    size_t(vpc_) * sizeof(float));
    }
  }

  int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) override {
    if (!cands_ || !logits_ready_ || rows < 1 || rows > last_rows_ || T < 1 || T > arch::HeadCands::max_tiles())
      return 0;
    std::vector<const float *> lptrs(static_cast<size_t>(C_));
    for (int c = 0; c < C_; ++c)
      lptrs[static_cast<size_t>(c)] = cs_[static_cast<size_t>(c)].logits_d;
    return cands_->run(lptrs, rows, T, ids, vals);
  }

  bool sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) override {
    if (!gpu_sample_on_ || !logits_ready_ || rows < 1 || rows > last_rows_ || rows > GpuSampler::kMaxRows)
      return false;
    if (cached_picks_rows_ != rows) {
      merge_picks_with_max(rows, cached_picks_.data(), cached_rmax_.data());
      cached_picks_rows_ = rows;
    }
    std::vector<const float *> lptrs(static_cast<size_t>(C_));
    for (int c = 0; c < C_; ++c)
      lptrs[static_cast<size_t>(c)] = cs_[static_cast<size_t>(c)].logits_d;
    return gpu_sampler_.sample(lptrs, vpc_, rows, reqs, cached_rmax_.data(), cached_picks_.data(), out);
  }

  bool prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) override {
    if (!gpu_sample_on_)
      return false;
    ensure_logits_ready();
    return sample_gpu(1, &req, &out);
  }

  // ---------- Full KV + GDP Prefix Cache + snap_fork ----------
  int snap_capacity() const override { return static_cast<int>(snaps_.size()); }
  bool snap_live(int slot) const override {
    return slot >= 0 && slot < num_slots_ && !snaps_.empty() && slot_pos_[static_cast<size_t>(slot)] > 0 && !verifying_;
  }
  void resume(int slot) override {
    ensure(snap_live(slot), "no live prefix");
    tree_parents_[static_cast<size_t>(slot)].clear();
    draft_time_ = 0.0;
    pending_slot_ = -1;
    pending_row_ = -1;
    logits_ready_ = false;
    winners_ready_rows_ = 0;
    cached_picks_rows_ = 0;
  }

  int snap_save(int slot) override {
    ensure(slot >= 0 && slot < num_slots_ && slot_pos_[static_cast<size_t>(slot)] > 0 && !verifying_, "invalid snap_save");
    for (int id = 0; id < snap_capacity(); ++id) {
      auto &sn = snaps_[static_cast<size_t>(id)];
      if (sn.live) continue;
      const int pos = slot_pos_[static_cast<size_t>(slot)];
      sn.live = true;
      sn.pos = pos;
      sn.card_gdp.resize(static_cast<size_t>(C_));
      const size_t hsz = gdp_hist_floats_per_card(), ssz = gdp_state_floats_per_card();
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        sn.card_gdp[static_cast<size_t>(c)].resize(gdp_snap_floats_per_card());
        float *dst = sn.card_gdp[static_cast<size_t>(c)].data();
        for (int i = 0; i < 40; ++i) {
          auto &b = S.blocks[static_cast<size_t>(i)];
          if (b.is_dsa) continue;
          S.q->memcpy(dst, b.gdp_history + size_t(slot) * hsz, hsz * sizeof(float));
          S.q->memcpy(dst + hsz, b.gdp_state + size_t(slot) * ssz, ssz * sizeof(float));
          dst += hsz + ssz;
        }
        S.q->wait_and_throw();
      }
      if (has_mtp_) {
        sn.mtp_hist.resize(kDim);
        cs_[0].q->memcpy(sn.mtp_hist.data(), mtp_slot_hist(cs_[0], slot), kDim * sizeof(float));
      }
      if (dflash_) {
        dflash_->settle(slot, std::numeric_limits<int64_t>::max());
        sn.dflash_ring.resize(static_cast<size_t>(C_));
        for (int c = 0; c < C_; ++c) {
          sn.dflash_ring[static_cast<size_t>(c)].resize(dflash_->ring_slot_bytes(c));
          dflash_->ring_copy(c, *cs_[static_cast<size_t>(c)].q, slot, sn.dflash_ring[static_cast<size_t>(c)].data(), true);
        }
        for (int c = 0; c < C_; ++c) cs_[static_cast<size_t>(c)].q->wait_and_throw();
      } else {
        cs_[0].q->wait_and_throw();
      }
      if (engram_graft_) engram_graft_->snap_save(slot, id);
      return id;
    }
    return -1;
  }

  void snap_restore(int slot, int id) override {
    ensure(slot >= 0 && slot < num_slots_ && id >= 0 && id < snap_capacity() && snaps_[static_cast<size_t>(id)].live,
           "invalid snap_restore");
    tree_parents_[static_cast<size_t>(slot)].clear();
    const auto &sn = snaps_[static_cast<size_t>(id)];
    if (dflash_ && static_cast<int>(sn.dflash_ring.size()) == C_)
      dflash_->settle(slot, 0);
    const size_t hsz = gdp_hist_floats_per_card(), ssz = gdp_state_floats_per_card();
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      const float *src = sn.card_gdp[static_cast<size_t>(c)].data();
      for (int i = 0; i < 40; ++i) {
        auto &b = S.blocks[static_cast<size_t>(i)];
        if (!b.is_dsa) {
          S.q->memcpy(b.gdp_history + size_t(slot) * hsz, src, hsz * sizeof(float));
          S.q->memcpy(b.gdp_state + size_t(slot) * ssz, src + hsz, ssz * sizeof(float));
          src += hsz + ssz;
        }
      }
      if (has_mtp_) {
        S.q->memcpy(mtp_slot_hist(S, slot), sn.mtp_hist.data(), kDim * sizeof(float));
      }
      if (dflash_ && static_cast<int>(sn.dflash_ring.size()) == C_) {
        dflash_->ring_copy(c, *S.q, slot, const_cast<uint8_t *>(sn.dflash_ring[static_cast<size_t>(c)].data()), false);
      }
      S.q->wait_and_throw();
    }
    slot_pos_[static_cast<size_t>(slot)] = sn.pos;
    if (engram_graft_) engram_graft_->snap_restore(slot, id);
    verifying_ = 0;
    verify_multi_ = false;
    verify_slots_.clear();
    verify_seg_row0_.clear();
    verify_seg_rows_.clear();
    verify_used_host_tape_ = false;
    pending_slot_ = -1;
    pending_row_ = -1;
    logits_ready_ = false;
    winners_ready_rows_ = 0;
    cached_picks_rows_ = 0;
  }

  void snap_fork(int dst, int src, int id) override {
    ensure(dst >= 0 && dst < num_slots_, "invalid snap_fork dst");
    tree_parents_[static_cast<size_t>(dst)].clear();
    if (id >= 0) {
      ensure(src >= 0 && src < num_slots_ && id < snap_capacity() && snaps_[static_cast<size_t>(id)].live, "invalid snap_fork");
      const int rows = snaps_[static_cast<size_t>(id)].pos;
      for (auto &S : cs_) {
        for (auto &b : S.blocks)
          if (b.is_dsa) dsa_kv_copy_d2d(b, *S.q, dst, src, rows);
        if (has_mtp_) dsa_kv_copy_d2d(S.mtp_blk, *S.q, dst, src, std::max(0, rows - 1));
        S.q->wait_and_throw();
      }
      snap_restore(dst, id);
      return;
    }
    ensure(src >= 0 && src < num_slots_ && slot_pos_[static_cast<size_t>(src)] > 0, "invalid snap_fork src");
    if (dst == src) return;
    const int pos = slot_pos_[static_cast<size_t>(src)];
    const size_t hsz = gdp_hist_floats_per_card(), ssz = gdp_state_floats_per_card();
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      for (int i = 0; i < 40; ++i) {
        auto &b = S.blocks[static_cast<size_t>(i)];
        if (!b.is_dsa) {
          S.q->memcpy(b.gdp_history + size_t(dst) * hsz, b.gdp_history + size_t(src) * hsz, hsz * sizeof(float));
          S.q->memcpy(b.gdp_state + size_t(dst) * ssz, b.gdp_state + size_t(src) * ssz, ssz * sizeof(float));
        } else {
          dsa_kv_copy_d2d(b, *S.q, dst, src, pos);
        }
      }
      if (has_mtp_) {
        S.q->memcpy(mtp_slot_hist(S, dst), mtp_slot_hist(S, src), kDim * sizeof(float));
        dsa_kv_copy_d2d(S.mtp_blk, *S.q, dst, src, std::max(0, pos - 1));
      }
      S.q->wait_and_throw();
    }
    slot_pos_[static_cast<size_t>(dst)] = pos;
    if (engram_graft_) engram_graft_->copy_slot(dst, src);
    verifying_ = 0;
    verify_multi_ = false;
    verify_slots_.clear();
    verify_seg_row0_.clear();
    verify_seg_rows_.clear();
    verify_used_host_tape_ = false;
    pending_slot_ = -1;
    pending_row_ = -1;
    logits_ready_ = false;
    winners_ready_rows_ = 0;
    cached_picks_rows_ = 0;
  }

  void snap_free(int id) override {
    if (id >= 0 && id < snap_capacity()) {
      auto &sn = snaps_[static_cast<size_t>(id)];
      sn.live = false;
      sn.pos = 0;
      sn.card_gdp.clear();
      sn.mtp_hist.clear();
      if (engram_graft_) engram_graft_->snap_free(id);
    }
  }

  // ---------- Tier-2 Host-RAM & NVMe CRC32 Spill / Restore ----------
  size_t spill_record_bytes(int64_t tokens) const override {
    const int64_t t = std::max<int64_t>(0, tokens);
    const size_t hdr = 64;
    const size_t gdp = size_t(C_) * gdp_snap_floats_per_card() * sizeof(float);
    const size_t kv = 8 * size_t(t) * kv_bytes_per_layer_per_tok();
    const size_t mtp = has_mtp_ ? (size_t(kDim) * sizeof(float) + size_t(std::max<int64_t>(0, t - 1)) * kv_bytes_per_layer_per_tok()) : 0;
    return hdr + gdp + kv + mtp;
  }

  void set_engram_graft_spill_key(const std::string &adapter_sha256, float alpha, float tau) override {
    engram_graft_sha256_ = adapter_sha256;
    engram_graft_alpha_ = alpha;
    engram_graft_tau_ = tau;
  }

  bool spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) override {
    spill_clear();
    spill_dir_ = dir;
    spill_cap_ = cap_bytes > 0 ? cap_bytes : (32ull << 30);
    spill_ram_on_ = (dir == "ram" || dir == "memory" || dir == "host");
    if (!spill_ram_on_) {
      std::error_code ec;
      std::filesystem::create_directories(dir, ec);
      if (ec) {
        if (err) *err = ec.message();
        return false;
      }
    }
    // Records outlive the process, so the tag also names the pack: another pack's record must not match (PR #82).
    // By its canonical path: ./pack and /abs/pack are the same one.
    std::error_code path_ec;
    const auto canonical = std::filesystem::weakly_canonical(model_dir_, path_ec);
    uint64_t h = 0xCBF29CE484222325ull; // FNV-1a
    for (const unsigned char ch : path_ec ? model_dir_ : canonical.string())
      h = (h ^ ch) * 0x100000001B3ull;
    const uint64_t base_tag = h ^ (uint64_t(C_) << 12) ^ (uint64_t(kv_mode_) << 8) ^ (has_mtp_ ? 1ull : 0ull);
    spill_tag_ = engram_graft::combine_spill_tag(
        base_tag, engram_graft_sha256_, engram_graft_alpha_, engram_graft_tau_);
    if (!spill_tag_) spill_tag_ = 1ULL;
    if (!spill_ram_on_)
      spill_scan();
    spill_on_ = true;
    return true;
  }

  // Takes over the records an earlier run left in spill_dir_, oldest first so the newest is evicted last. A file of
  // another pack or layout, or one cut short, is left alone and never restored. The CRC is checked on restore.
  void spill_scan() {
    ensure(spill_map_.empty(), "spill_scan needs an empty store");
    namespace fs = std::filesystem;
    std::vector<std::pair<fs::file_time_type, SpillEntry>> found;
    int skipped = 0;
    std::error_code ec;
    for (fs::directory_iterator it(spill_dir_, ec), end; !ec && it != end; it.increment(ec)) {
      const std::string name = it->path().filename().string();
      unsigned long long key = 0;
      if (std::sscanf(name.c_str(), "tp_spill_%llu.bin", &key) != 1 || key == 0 || key == UINT64_MAX ||
          name != "tp_spill_" + std::to_string(key) + ".bin")
        continue;
      spill_next_key_ = std::max<uint64_t>(spill_next_key_, key + 1);
      std::array<char, 64> hdr{};
      std::ifstream f(it->path(), std::ios::binary);
      const bool read = bool(f.read(hdr.data(), hdr.size()));
      uint64_t magic = 0, tag = 0;
      uint32_t pos = 0;
      std::memcpy(&magic, hdr.data() + 0, 8);
      std::memcpy(&tag, hdr.data() + 8, 8);
      std::memcpy(&pos, hdr.data() + 16, 4);
      std::error_code size_ec, time_ec;
      const uint64_t bytes = fs::file_size(it->path(), size_ec);
      const auto time = fs::last_write_time(it->path(), time_ec);
      if (!read || size_ec || time_ec || magic != 0x505350544F4D454Eull || tag != spill_tag_ || pos == 0 ||
          pos > static_cast<uint32_t>(ctx_) || bytes != spill_record_bytes(pos)) {
        ++skipped;
        continue;
      }
      SpillEntry ent;
      ent.key = key;
      ent.bytes = bytes;
      ent.pos = static_cast<int>(pos);
      ent.path = it->path().string();
      found.emplace_back(time, std::move(ent));
    }
    std::sort(found.begin(), found.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    for (auto &record : found) {
      SpillEntry &ent = record.second;
      const uint64_t key = ent.key;
      spill_used_ += ent.bytes;
      spill_lru_.push_front(key);
      spill_map_.emplace(key, std::make_pair(std::move(ent), spill_lru_.begin()));
    }
    while (spill_used_ > spill_cap_ && !spill_lru_.empty())
      spill_erase_entry(spill_lru_.back());
    if (!found.empty() || skipped > 0)
      std::fprintf(stderr, "NemoChonk Tier-2 spill: %zu record(s) of an earlier run found in %s, %d unusable file(s) skipped\n",
                   spill_map_.size(), spill_dir_.c_str(), skipped);
  }

  bool spill_on() const override { return spill_on_; }
  bool spill_ephemeral() const override { return spill_ram_on_; }
  uint64_t spill_model_tag() const override { return spill_tag_; }
  uint64_t spill_cap_bytes() const override { return spill_cap_; }
  uint64_t spill_disk_bytes() const override { return spill_used_; }
  uint64_t spill_evictions() const override { return spill_evict_; }

  void spill_erase_entry(uint64_t key) {
    auto it = spill_map_.find(key);
    if (it == spill_map_.end()) return;
    const auto &ent = it->second.first;
    if (!ent.path.empty()) {
      std::error_code ec;
      std::filesystem::remove(ent.path, ec);
    }
    spill_used_ = (spill_used_ >= ent.bytes) ? (spill_used_ - ent.bytes) : 0;
    spill_lru_.erase(it->second.second);
    spill_map_.erase(it);
  }

  void spill_clear() override {
    for (auto &kv : spill_map_) {
      if (!kv.second.first.path.empty()) {
        std::error_code ec;
        std::filesystem::remove(kv.second.first.path, ec);
      }
    }
    spill_map_.clear();
    spill_lru_.clear();
    spill_used_ = 0;
  }

  bool spill_has(uint64_t key) const override { return spill_map_.find(key) != spill_map_.end(); }
  void spill_drop(uint64_t kv_key, uint64_t snap_key) override {
    if (kv_key) spill_erase_entry(kv_key);
    if (snap_key && snap_key != kv_key) spill_erase_entry(snap_key);
  }

  uint64_t spill_write_slot(int slot, int pos) {
    if (!spill_on_ || slot < 0 || slot >= num_slots_ || pos <= 0)
      return 0;
    const size_t total_bytes = spill_record_bytes(pos);
    if (total_bytes > spill_cap_)
      return 0;
    while (spill_used_ + total_bytes > spill_cap_ && !spill_lru_.empty()) {
      spill_erase_entry(spill_lru_.back());
      ++spill_evict_;
    }

    std::vector<uint8_t> buf(total_bytes, 0);
    // 64-byte header: [0..7] magic, [8..15] tag, [16..19] pos, [20..23] C, [24..27] kv_mode, [28..31] has_mtp, [32..35] crc32
    const uint64_t magic = 0x505350544F4D454Eull; // "NEMOTPSP"
    const uint32_t u_pos = static_cast<uint32_t>(pos);
    const uint32_t u_c = static_cast<uint32_t>(C_);
    const uint32_t u_kv = static_cast<uint32_t>(kv_mode_);
    const uint32_t u_mtp = has_mtp_ ? 1u : 0u;
    std::memcpy(buf.data() + 0, &magic, 8);
    std::memcpy(buf.data() + 8, &spill_tag_, 8);
    std::memcpy(buf.data() + 16, &u_pos, 4);
    std::memcpy(buf.data() + 20, &u_c, 4);
    std::memcpy(buf.data() + 24, &u_kv, 4);
    std::memcpy(buf.data() + 28, &u_mtp, 4);

    size_t off = 64;
    const size_t hsz = gdp_hist_floats_per_card(), ssz = gdp_state_floats_per_card();
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      for (int i = 0; i < 40; ++i) {
        auto &b = S.blocks[static_cast<size_t>(i)];
        if (b.is_dsa) continue;
        S.q->memcpy(buf.data() + off, b.gdp_history + size_t(slot) * hsz, hsz * sizeof(float));
        off += hsz * sizeof(float);
        S.q->memcpy(buf.data() + off, b.gdp_state + size_t(slot) * ssz, ssz * sizeof(float));
        off += ssz * sizeof(float);
      }
      S.q->wait_and_throw();
    }
    for (int i = 0; i < 40; ++i) {
      const auto &b = cs_[0].blocks[static_cast<size_t>(i)];
      if (b.is_dsa)
        dsa_kv_read_block(b, *cs_[0].q, slot, pos, buf, off);
    }
    if (has_mtp_) {
      cs_[0].q->memcpy(buf.data() + off, mtp_slot_hist(cs_[0], slot), kDim * sizeof(float));
      off += kDim * sizeof(float);
      if (pos > 1)
        dsa_kv_read_block(cs_[0].mtp_blk, *cs_[0].q, slot, pos - 1, buf, off);
    }
    cs_[0].q->wait_and_throw();
    ensure(off == total_bytes, "spill write size mismatch");

    const uint64_t key = spill_next_key_++;
    SpillEntry ent;
    ent.key = key;
    ent.bytes = total_bytes;
    ent.pos = pos;
    if (spill_ram_on_) {
      ent.ram = std::move(buf);
    } else {
      const uint32_t crc = tp_crc32(buf.data() + 64, total_bytes - 64);
      std::memcpy(buf.data() + 32, &crc, 4);
      const std::string final_p = (std::filesystem::path(spill_dir_) / ("tp_spill_" + std::to_string(key) + ".bin")).string();
      const std::string tmp_p = final_p + ".tmp";
      std::ofstream f(tmp_p, std::ios::binary | std::ios::trunc);
      if (!f || !f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(total_bytes)))
        return 0;
      f.close();
      std::error_code ec;
      std::filesystem::rename(tmp_p, final_p, ec);
      if (ec) {
        std::filesystem::remove(tmp_p, ec);
        return 0;
      }
      ent.path = final_p;
    }
    spill_lru_.push_front(key);
    spill_map_.emplace(key, std::make_pair(std::move(ent), spill_lru_.begin()));
    spill_used_ += total_bytes;
    return key;
  }

  bool spill_read_slot(int slot, uint64_t key, int64_t expected_tokens) {
    if (!spill_on_ || slot < 0 || slot >= num_slots_) return false;
    auto it = spill_map_.find(key);
    if (it == spill_map_.end()) return false;
    spill_lru_.splice(spill_lru_.begin(), spill_lru_, it->second.second);
    const auto &ent = it->second.first;
    std::vector<uint8_t> disk_buf;
    const uint8_t *raw = nullptr;
    size_t len = 0;
    if (spill_ram_on_) {
      raw = ent.ram.data();
      len = ent.ram.size();
    } else {
      std::ifstream f(ent.path, std::ios::binary | std::ios::ate);
      if (!f) return false;
      len = static_cast<size_t>(f.tellg());
      if (len < 64) return false;
      disk_buf.resize(len);
      f.seekg(0);
      if (!f.read(reinterpret_cast<char *>(disk_buf.data()), static_cast<std::streamsize>(len)))
        return false;
      raw = disk_buf.data();
    }
    uint64_t magic = 0, tag = 0;
    uint32_t u_pos = 0, u_c = 0, u_kv = 0, u_mtp = 0, u_crc = 0;
    std::memcpy(&magic, raw + 0, 8);
    std::memcpy(&tag, raw + 8, 8);
    std::memcpy(&u_pos, raw + 16, 4);
    std::memcpy(&u_c, raw + 20, 4);
    std::memcpy(&u_kv, raw + 24, 4);
    std::memcpy(&u_mtp, raw + 28, 4);
    std::memcpy(&u_crc, raw + 32, 4);
    if (magic != 0x505350544F4D454Eull || tag != spill_tag_ || int(u_c) != C_ ||
        u_kv != static_cast<uint32_t>(kv_mode_) || u_mtp != (has_mtp_ ? 1u : 0u))
      return false;
    if (expected_tokens > 0 && static_cast<int64_t>(u_pos) != expected_tokens)
      return false;
    if (len != spill_record_bytes(u_pos))
      return false;
    if (!spill_ram_on_ && tp_crc32(raw + 64, len - 64) != u_crc)
      return false;

    const int pos = static_cast<int>(u_pos);
    const size_t hsz = gdp_hist_floats_per_card(), ssz = gdp_state_floats_per_card();
    const size_t gdp_card_bytes = gdp_snap_floats_per_card() * sizeof(float);
    const size_t kv_base_off = 64 + size_t(C_) * gdp_card_bytes;
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      size_t goff = 64 + size_t(c) * gdp_card_bytes;
      size_t koff = kv_base_off;
      for (int i = 0; i < 40; ++i) {
        auto &b = S.blocks[static_cast<size_t>(i)];
        if (!b.is_dsa) {
          S.q->memcpy(b.gdp_history + size_t(slot) * hsz, raw + goff, hsz * sizeof(float));
          goff += hsz * sizeof(float);
          S.q->memcpy(b.gdp_state + size_t(slot) * ssz, raw + goff, ssz * sizeof(float));
          goff += ssz * sizeof(float);
        } else {
          dsa_kv_write_block(b, *S.q, slot, pos, raw, koff);
        }
      }
      if (has_mtp_) {
        S.q->memcpy(mtp_slot_hist(S, slot), raw + koff, kDim * sizeof(float));
        koff += kDim * sizeof(float);
        if (pos > 1)
          dsa_kv_write_block(S.mtp_blk, *S.q, slot, pos - 1, raw, koff);
      }
      ensure(koff == len, "spill_read_slot size mismatch");
      S.q->wait_and_throw();
    }
    slot_pos_[static_cast<size_t>(slot)] = pos;
    verifying_ = 0;
    verify_multi_ = false;
    verify_slots_.clear();
    verify_seg_row0_.clear();
    verify_seg_rows_.clear();
    verify_used_host_tape_ = false;
    pending_slot_ = -1;
    pending_row_ = -1;
    logits_ready_ = false;
    winners_ready_rows_ = 0;
    cached_picks_rows_ = 0;
    return true;
  }

  uint64_t snap_spill(int slot, int id) override {
    if (id >= 0) {
      if (id >= snap_capacity() || !snaps_[static_cast<size_t>(id)].live) return 0;
      // Spill from an existing RAM snapshot into Tier-2
      if (!spill_on_) return 0;
      const auto &sn = snaps_[static_cast<size_t>(id)];
      const size_t total_bytes = spill_record_bytes(sn.pos);
      if (total_bytes > spill_cap_) return 0;
      while (spill_used_ + total_bytes > spill_cap_ && !spill_lru_.empty()) {
        spill_erase_entry(spill_lru_.back());
        ++spill_evict_;
      }
      std::vector<uint8_t> buf(total_bytes, 0);
      const uint64_t magic = 0x505350544F4D454Eull;
      const uint32_t u_pos = static_cast<uint32_t>(sn.pos);
      const uint32_t u_c = static_cast<uint32_t>(C_);
      const uint32_t u_kv = static_cast<uint32_t>(kv_mode_);
      const uint32_t u_mtp = has_mtp_ ? 1u : 0u;
      std::memcpy(buf.data() + 0, &magic, 8);
      std::memcpy(buf.data() + 8, &spill_tag_, 8);
      std::memcpy(buf.data() + 16, &u_pos, 4);
      std::memcpy(buf.data() + 20, &u_c, 4);
      std::memcpy(buf.data() + 24, &u_kv, 4);
      std::memcpy(buf.data() + 28, &u_mtp, 4);
      size_t off = 64;
      for (int c = 0; c < C_; ++c) {
        const size_t nb = sn.card_gdp[static_cast<size_t>(c)].size() * sizeof(float);
        std::memcpy(buf.data() + off, sn.card_gdp[static_cast<size_t>(c)].data(), nb);
        off += nb;
      }
      for (const auto &b : cs_[0].blocks)
        if (b.is_dsa) dsa_kv_read_block(b, *cs_[0].q, slot, sn.pos, buf, off);
      if (has_mtp_) {
        std::memcpy(buf.data() + off, sn.mtp_hist.data(), sn.mtp_hist.size() * sizeof(float));
        off += sn.mtp_hist.size() * sizeof(float);
        if (sn.pos > 1) dsa_kv_read_block(cs_[0].mtp_blk, *cs_[0].q, slot, sn.pos - 1, buf, off);
      }
      cs_[0].q->wait_and_throw();
      ensure(off == total_bytes, "snap_spill size mismatch");
      const uint64_t key = spill_next_key_++;
      SpillEntry ent;
      ent.key = key; ent.bytes = total_bytes; ent.pos = sn.pos;
      if (spill_ram_on_) {
        ent.ram = std::move(buf);
      } else {
        const uint32_t crc = tp_crc32(buf.data() + 64, total_bytes - 64);
        std::memcpy(buf.data() + 32, &crc, 4);
        const std::string final_p = (std::filesystem::path(spill_dir_) / ("tp_spill_" + std::to_string(key) + ".bin")).string();
        const std::string tmp_p = final_p + ".tmp";
        std::ofstream f(tmp_p, std::ios::binary | std::ios::trunc);
        if (!f || !f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(total_bytes)))
          return 0;
        f.close();
        std::error_code ec;
        std::filesystem::rename(tmp_p, final_p, ec);
        if (ec) { std::filesystem::remove(tmp_p, ec); return 0; }
        ent.path = final_p;
      }
      spill_lru_.push_front(key);
      spill_map_.emplace(key, std::make_pair(std::move(ent), spill_lru_.begin()));
      spill_used_ += total_bytes;
      return key;
    }
    return spill_write_slot(slot, slot >= 0 && slot < num_slots_ ? slot_pos_[static_cast<size_t>(slot)] : 0);
  }

  uint64_t kv_spill(int slot, int64_t tokens) override {
    const int p = (slot >= 0 && slot < num_slots_) ? slot_pos_[static_cast<size_t>(slot)] : 0;
    return spill_write_slot(slot, tokens > 0 ? static_cast<int>(tokens) : p);
  }
  bool kv_restore(int slot, uint64_t key, int64_t tokens) override {
    if (slot >= 0 && slot < num_slots_) {
      tree_parents_[static_cast<size_t>(slot)].clear();
      if (engram_graft_) engram_graft_->reset_slot(slot);
    }
    return spill_read_slot(slot, key, tokens);
  }
  bool snap_restore_disk(int slot, uint64_t key) override {
    if (slot >= 0 && slot < num_slots_) {
      tree_parents_[static_cast<size_t>(slot)].clear();
      if (engram_graft_) engram_graft_->reset_slot(slot);
    }
    return spill_read_slot(slot, key, 0);
  }
};

} // namespace

std::unique_ptr<TpStepModel> make_tp_model(const TpConfig &cfg) {
  return std::make_unique<TpModel>(cfg);
}

} // namespace xenithium::nemochonk
