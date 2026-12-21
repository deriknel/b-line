// B-Line, built on Niluthon's Xenithium (Apache-2.0).
// True all-cards-in-parallel Peer-Mailbox TP2/EP2 and TP4/EP4 engine for
// NemoChonk-Nano-95B-A7B-Preview (V2: Fused QKVG + Fused SSM-AB + Fused GDP/MoE/Cast
// + Full-Model SYCL Step Graphs + HeadCands T=64 + Dual INT4-g128 / Native MXFP4).

#include "tp_model.hpp"
#include "gpu_sample.hpp"
#include "iq_grids.hpp"
#include "prefill.hpp"
#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/util/json.hpp" 
#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/common/head_cands.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/kernels/comm/wire.hpp"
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
constexpr int kMoeArN = kDim + kLatent; // 3840 (multiple of 64)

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
  int slot[8];
  int pos[8];
  int count;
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
    const size_t si = static_cast<size_t>(r) * kDim + static_cast<size_t>(src_col0 + k);
    const float m = (streams[3 * si] + streams[3 * si + 1] + streams[3 * si + 2]) * (1.f / 3.f);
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
    const float v = float(emb[i]);
    streams[3 * i] = v;
    streams[3 * i + 1] = v;
    streams[3 * i + 2] = v;
  });
}

// Reads streams -> RMSNorm -> writes both f32 (optional) and bf16 (always)
sycl::event k_read_streams_rms_bf16(sycl::queue &q, const float *streams, const float *hc_read, const float *norm_w,
                                    float *out_f32, bf16 *out_bf16, int rows) {
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * 256, 256), [=](sycl::nd_item<1> it) {
    const int i = static_cast<int>(it.get_local_linear_id());
    const int row = static_cast<int>(it.get_group_linear_id());
    const float w0 = hc_read[0], w1 = hc_read[1], w2 = hc_read[2];
    const int off = row * kDim;
    float vals[kDim / 256];
    float ss = 0.f;
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = i + t * 256;
      const size_t p = static_cast<size_t>(off + j) * 3;
      const float v = streams[p] * w0 + streams[p + 1] * w1 + streams[p + 2] * w2;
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
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * 256, 256), [=](sycl::nd_item<1> it) {
    const int i = static_cast<int>(it.get_local_linear_id());
    const int row = static_cast<int>(it.get_group_linear_id());
    const float m0 = hc_moe_r[0], m1 = hc_moe_r[1], m2 = hc_moe_r[2];
    const float a0 = hc_attn_r[0], a1 = hc_attn_r[1], a2 = hc_attn_r[2];
    const int off = row * kDim;
    float mv[kDim / 256], av[kDim / 256];
    float ssm = 0.f, ssa = 0.f;
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = i + t * 256;
      const size_t p = static_cast<size_t>(off + j) * 3;
      const float s0 = streams[p], s1 = streams[p + 1], s2 = streams[p + 2];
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
    const float a = streams[3 * i], b = streams[3 * i + 1], c = streams[3 * i + 2];
    const float yv = float(y[i]);
    streams[3 * i] = mix[0] * a + mix[1] * b + mix[2] * c + wr[0] * yv;
    streams[3 * i + 1] = mix[3] * a + mix[4] * b + mix[5] * c + wr[1] * yv;
    streams[3 * i + 2] = mix[6] * a + mix[7] * b + mix[8] * c + wr[2] * yv;
  });
}

// Fused post-attention write_streams + read_streams + RMSNorm -> writes bf16 directly for FFN!
sycl::event k_write_streams_bf16_and_read_bf16(sycl::queue &q, float *streams, const float *mix, const float *wr,
                                               const bf16 *y, const float *next_read, const float *next_norm,
                                               bf16 *next_bf16, int rows) {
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
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = tid + t * 256;
      const size_t i = static_cast<size_t>(off + j);
      const float a = streams[3 * i], b = streams[3 * i + 1], c = streams[3 * i + 2];
      const float yv = float(y[i]);
      const float u0 = m0 * a + m1 * b + m2 * c + w0 * yv;
      const float u1 = m3 * a + m4 * b + m5 * c + w1 * yv;
      const float u2 = m6 * a + m7 * b + m8 * c + w2 * yv;
      streams[3 * i] = u0;
      streams[3 * i + 1] = u1;
      streams[3 * i + 2] = u2;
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
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
      const int j = tid + t * 256;
      const size_t i = static_cast<size_t>(off + j);
      const float s0 = streams[3 * i], s1 = streams[3 * i + 1], s2 = streams[3 * i + 2];
      const float yv = AddRouted ? (float(y[static_cast<size_t>(row) * kMoeArN + j]) + routed[i]) : float(y[i]);
      const float u0 = m0 * s0 + m1 * s1 + m2 * s2 + w0 * yv;
      const float u1 = m3 * s0 + m4 * s1 + m5 * s2 + w1 * yv;
      const float u2 = m6 * s0 + m7 * s1 + m8 * s2 + w2 * yv;
      streams[3 * i] = u0;
      streams[3 * i + 1] = u1;
      streams[3 * i + 2] = u2;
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
    const float a = streams[3 * i], b = streams[3 * i + 1], s2 = streams[3 * i + 2];
    const float yv = float(moe_sum[r * kMoeArN + c]) + routed[i];
    streams[3 * i] = mix[0] * a + mix[1] * b + mix[2] * s2 + wr[0] * yv;
    streams[3 * i + 1] = mix[3] * a + mix[4] * b + mix[5] * s2 + wr[1] * yv;
    streams[3 * i + 2] = mix[6] * a + mix[7] * b + mix[8] * s2 + wr[2] * yv;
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

// Fused squared_relu + bf16 cast (eliminates separate cast before ffn_down / ffn_down_shexp!)
sycl::event k_squared_relu_to_bf16(sycl::queue &q, const float *h, bf16 *out, size_t count) {
  return q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> j) {
    const float u = 16.f * sycl::tanh(sycl::fmax(0.f, h[j]) * (1.f / 16.f));
    out[j] = bf16(u * u);
  });
}

sycl::event k_pack_moe_part(sycl::queue &q, const float *y_shexp, const float *reduced, float *moe_part, int rows) {
  return q.parallel_for(sycl::range<1>(size_t(rows) * kMoeArN), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    const size_t r = i / kMoeArN, c = i % kMoeArN;
    moe_part[i] = (c < kDim) ? y_shexp[r * kDim + c] : reduced[r * kLatent + (c - kDim)];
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

sycl::event k_route_top10(sycl::queue &q, const float *all_logits, const float *bias, int *all_ids, float *all_weights,
                          int rows) {
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> scores(kExperts, h);
    h.parallel_for(sycl::nd_range<1>(size_t(rows) * 256, 256), [=](sycl::nd_item<1> it) {
      const int row = static_cast<int>(it.get_group_linear_id());
      const int j = static_cast<int>(it.get_local_linear_id());
      const float *logits = all_logits + static_cast<size_t>(row) * kExperts;
      int *ids = all_ids + static_cast<size_t>(row) * kRoutes;
      float *weights = all_weights + static_cast<size_t>(row) * kRoutes;
      const float pa = 1.f / (1.f + sycl::exp(-logits[j]));
      const float pb = 1.f / (1.f + sycl::exp(-logits[j + 256]));
      scores[j] = pa + bias[j];
      scores[j + 256] = pb + bias[j + 256];
      auto group = it.get_group();
      for (int r = 0; r < kRoutes; ++r) {
        sycl::group_barrier(group);
        const float val = sycl::fmax(scores[j], scores[j + 256]);
        const float mx = sycl::reduce_over_group(group, val, sycl::maximum<float>());
        const int best = sycl::reduce_over_group(
            group, scores[j] == mx ? j : (scores[j + 256] == mx ? j + 256 : kExperts), sycl::minimum<int>());
        if (best == kExperts && j == 0) {
          ids[r] = -1;
          weights[r] = std::numeric_limits<float>::quiet_NaN();
        }
        if (best < kExperts && j == best % 256) {
          ids[r] = best;
          weights[r] = best < 256 ? pa : pb;
          scores[best] = -std::numeric_limits<float>::infinity();
        }
      }
      sycl::group_barrier(group);
      if (j == 0) {
        float sum = 0.f;
        for (int r = 0; r < kRoutes; ++r)
          sum += weights[r];
        for (int r = 0; r < kRoutes; ++r)
          weights[r] = weights[r] / sycl::fmax(sum, 6.103515625e-5f) * 3.16f;
      }
    });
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
template <int LH>
void run_gdp_kernels(sycl::queue &q, int rows, const float *qkvg, const float *ab_in, int ab_stride, float *cout,
                     float *history, float *state, float *decay, float *beta, const float *conv, const float *a,
                     const float *dt, const float *norm, float *gram, float *result, bf16 *result_bf16) {
  constexpr int q_w = LH * kGdpKey;
  constexpr int v_w = LH * kGdpVal;
  constexpr int v_off = (1 + kGdpUpdates) * q_w;
  constexpr int ch = v_off + kGdpUpdates * v_w;
  constexpr int stride_qkvg = ch + v_w;
  constexpr int nwg = ch / kGdpKey;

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
    // 1 WG of 512 threads = 1 head (32 subgroups of 16 lanes x 2 value rows/sg = 64 value rows).
    // Halves kp/qp loads AND eliminates all 32 separate k_gdp_norm_bf16 launches per step!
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

  // Multi-row path (prefill / warm): row-major conv + carry + chunked WY + norm_to_bf16
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * ch, kGdpKey), [=](sycl::nd_item<1> it) {
    const int wg = static_cast<int>(it.get_group(0));
    const int r = wg / nwg, g = wg % nwg;
    const int i = g * kGdpKey + static_cast<int>(it.get_local_id(0));
    const float *w = conv + 4 * i;
    auto sample = [&](int s) {
      return s >= 0 ? qkvg[size_t(s) * stride_qkvg + i] : history[(s + 3) * ch + i];
    };
    const float z = sample(r - 3) * w[0] + sample(r - 2) * w[1] + sample(r - 1) * w[2] + sample(r) * w[3];
    float y = z * dev_sigmoid(z);
    if (i < v_off) {
      const float ss = sycl::reduce_over_group(it.get_group(), y * y, sycl::plus<float>());
      y *= sycl::rsqrt(ss + kEps);
    }
    cout[size_t(r) * ch + i] = y;
    if (i < LH * kGdpUpdates)
      beta[r * LH * kGdpUpdates + i] = dev_sigmoid(ab_in[size_t(r) * ab_stride + LH + i]);
    if (i < LH) {
      const float u = ab_in[size_t(r) * ab_stride + i] + dt[i];
      const float sp = sycl::fmax(u, 0.f) + sycl::log1p(sycl::exp(-sycl::fabs(u)));
      decay[r * LH + i] = sycl::exp(a[i] * sp);
    }
  });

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
                       int rows) {
  constexpr int q_w = LH * kGdpKey;
  constexpr int v_w = LH * kGdpVal;
  constexpr int ch = (1 + kGdpUpdates) * q_w + kGdpUpdates * v_w;
  constexpr int stride_qkvg = ch + v_w;
  constexpr int ab_stride = ((4 * LH + 15) / 16) * 16;
  constexpr int v_off = (1 + kGdpUpdates) * q_w;
  const size_t hist_sz = 3 * size_t(ch);
  const size_t state_sz = size_t(v_w) * kGdpKey;

  // Conv + save each post-row history into hist_tape[r]
  q.parallel_for(sycl::range<1>(ch), [=](sycl::id<1> id) {
    const int i = static_cast<int>(id[0]);
    float h0 = history[i], h1 = history[ch + i], h2 = history[2 * ch + i];
    const float *cw = conv_w + size_t(i) * 4;
    for (int r = 0; r < rows; ++r) {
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

// In-place WHT-64 rotation on [n_vecs, 256] float buffer (4 independent 64-dim blocks per vector)
void k_wht64_vecs(sycl::queue &q, float *vecs, int n_vecs) {
  q.parallel_for(sycl::range<1>(size_t(n_vecs) * 4), [=](sycl::id<1> idx) {
    float *p = vecs + idx[0] * 64;
    float tmp[64];
    for (int i = 0; i < 64; ++i) tmp[i] = p[i];
    wht64_inplace_dev(tmp);
    for (int i = 0; i < 64; ++i) p[i] = tmp[i];
  });
}

void k_int4_kv_append_d(sycl::queue &q, TpInt4KV out, const float *key, const float *value, const int32_t *pos_d,
                        int pos_imm, int rows) {
  // 4 work-items per row, each handles one 64-element group (WHT-64 on K + signed 4-bit [-7..7] quant on K & V)
  q.parallel_for(sycl::range<1>(size_t(rows) * 4), [=](sycl::id<1> idx) {
    namespace math = sycl::ext::intel::math;
    const int row = static_cast<int>(idx[0] / 4);
    const int grp = static_cast<int>(idx[0] % 4);
    const size_t p = out.base_off + size_t((pos_d ? *pos_d : pos_imm) + row);
    const float *kp = key + size_t(row) * kDsaDim + grp * 64;
    const float *vp = value + size_t(row) * kDsaDim + grp * 64;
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
                          uint32_t *ranks, const int32_t *pos_d, int pos_imm, int bucket_max, int rows, int stride) {
  constexpr int rpg = kDsaWG / kDsaSG;
  const int max_tok = pos_d ? bucket_max : (pos_imm + rows);
  const size_t groups = static_cast<size_t>((max_tok + rpg - 1) / rpg);
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * groups * kDsaWG, kDsaWG),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kDsaSG)]] {
                   const auto sg = it.get_sub_group();
                   const int r = static_cast<int>(it.get_group_linear_id() / groups);
                   const int pos = pos_d ? *pos_d : pos_imm;
                   const int count = pos + r + 1;
                   const int token = static_cast<int>(it.get_group_linear_id() % groups) * rpg +
                                     static_cast<int>(sg.get_group_linear_id());
                   if (token >= count)
                     return;
                   const int lane = static_cast<int>(sg.get_local_linear_id());
                   // Each key is decoded once for all heads: the decode costs more than the multiply-adds.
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
                          int pos_imm, int rows) {
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> inv(9, h);
    h.parallel_for(sycl::nd_range<1>(size_t(rows) * 128, 128),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                     namespace math = sycl::ext::intel::math;
                     const int row = static_cast<int>(it.get_group_linear_id());
                     const size_t p = out.base_off + size_t((pos_d ? *pos_d : pos_imm) + row);
                     const int i = static_cast<int>(it.get_local_linear_id());
                     const int j = row * kDsaDim + 2 * i;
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
                        int pos_imm, int rows) {
  q.parallel_for(sycl::range<1>(size_t(rows) * kDsaDim), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    const int p0 = pos_d ? *pos_d : pos_imm;
    const size_t dst = (out.base_off + size_t(p0)) * kDsaDim + i;
    out.keys[dst] = sycl::half(key[i]);
    out.values[dst] = sycl::half(value[i]);
  });
}

void k_index_scores_d(sycl::queue &q, const float *query, const sycl::half *keys, const float *weights,
                      uint32_t *ranks, const int32_t *pos_d, int pos_imm, int bucket_max, int rows, int stride) {
  constexpr int rpg = kDsaWG / kDsaSG;
  const int max_tok = pos_d ? bucket_max : (pos_imm + rows);
  const size_t groups = static_cast<size_t>((max_tok + rpg - 1) / rpg);
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * groups * kDsaWG, kDsaWG),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kDsaSG)]] {
                   const auto sg = it.get_sub_group();
                   const int r = static_cast<int>(it.get_group_linear_id() / groups);
                   const int pos = pos_d ? *pos_d : pos_imm;
                   const int count = pos + r + 1;
                   const int token = static_cast<int>(it.get_group_linear_id() % groups) * rpg +
                                     static_cast<int>(sg.get_group_linear_id());
                   if (token >= count)
                     return;
                   const int lane = static_cast<int>(sg.get_local_linear_id());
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
                       int rows, int stride) {
  namespace tk = xenithium::kernels::topk;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t> hist(512, h);
    sycl::local_accessor<int32_t> scratch(8, h);
    h.parallel_for(sycl::nd_range<1>(size_t(rows) * tk::kSelItems, tk::kSelItems), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group_linear_id());
      const int pos = pos_d ? *pos_d : pos_imm;
      const int count = pos + r + 1;
      auto *dst = selected + size_t(r) * (kDsaTop + 1);
      tk::topk_wg<true>(
          it, {&hist[0], &scratch[0]}, count, [](int) { return true; },
          [=](int i) { return ranks[size_t(r) * stride + i]; }, [](int i) { return i; }, kDsaTop, dst, dst + kDsaTop);
    });
  });
}

template <int LH, int Heads, class Cache>
void k_attend_heads_bf16_d(sycl::queue &q, const float *query, Cache cache, const int32_t *selected,
                           const int32_t *pos_d, int pos_imm, int segments, int rows, float *partials, bf16 *result_bf16) {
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
                     const int pos = pos_d ? *pos_d : pos_imm;
                     const int count = selected ? kDsaTop : (pos + row + 1);
                     const int n = sycl::max(0, sycl::min(count - start, kDsaSeg));
                     const int i = static_cast<int>(it.get_local_linear_id());
                     const auto group = it.get_group();
                     const auto sg = it.get_sub_group();
                     const int lane = static_cast<int>(sg.get_local_linear_id());
                     for (int r = static_cast<int>(sg.get_group_linear_id()); r < n; r += kDsaWG / kDsaSG) {
                       const int p = selected ? selected[size_t(row) * (kDsaTop + 1) + start + r] : (start + r);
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
                       const float a = i < n ? sycl::exp(s - maximum[hh]) : 0.f;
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

// ---------- EP-sharded Routed Expert kernels (Fused Epilogue + Proven E2M1 + Parallel Binning) ----------
// Proven 128-lane E2M1 -> FP32 -> BF16 widener (exact match to idx_xmx.cpp:36!)
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 128> e2m1_f32_128(esimd::simd<uint32_t, 128> nib) {
  const esimd::simd<uint32_t, 128> m = nib & 7u;
  esimd::simd<uint32_t, 128> bits = ((esimd::simd<uint32_t, 128>(126u) + (m >> 1)) << 23) | ((m & 1u) << 22);
  bits.merge(esimd::simd<uint32_t, 128>(0u), m == 0u);
  bits.merge(esimd::simd<uint32_t, 128>(0x3f000000u), m == 1u);
  bits |= (nib & 8u) << 28;
  return bits.template bit_cast_view<float>().read();
}

// E2M1 -> bf16 bit pattern built directly in 16-bit lanes (exact: every E2M1 value is a bf16), half the lane work of
// the fp32 route: |x| = m in 0..7 -> 0x3F00 + (m << 6) for m >= 2, 0 for m == 0, 0.5 (0x3F00) for m == 1.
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
                   for (int g = part * groups / split; g < (part + 1) * groups / split; ++g) {
                     auto raw_blk =
                         kernels::w4::load_block(w.codes + e * kW4Codes + (g * tiles + tile) * kernels::kW4BlockBytes);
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
      if (lid == 0) {
        int total_bins = 0;
        for (int e = 0; e < ne; ++e) {
          base[e] = total_bins;
          total_bins += (counts[e] + Bin - 1) / Bin;
        }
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
          constexpr int R2 = R - 8;
          esimd::simd<float, R * kW4Width> acc(0.f);
          for (int g = part * groups / split; g < (part + 1) * groups / split; ++g) {
            if constexpr (!Mxfp4) {
              const auto raw =
                  kernels::w4::load_block(w.codes + e * kW4Codes + (g * tiles + tile) * kernels::kW4BlockBytes);
              const esimd::simd<float, kW4Width> sc =
                  esimd::block_load<sycl::half, kW4Width>(w.scales_f16 + e * kW4Scales + g * n + tile * kW4Width);
              esimd::simd<float, 8 * kW4Width> s0(0.f);
              esimd::simd<float, (R2 > 0 ? R2 : 1) * kW4Width> s1(0.f);
              for (int j = 0; j < kernels::w4::kCalls; ++j) {
                const auto b = kernels::w4::call_codes(raw, j);
                const int kk = g * kW4Group + j * kernels::w4::kKPerCall;
                esimd::simd<bf16, 8 * kernels::w4::kKPerCall> a0;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                  const int route = slots[r] < 0 ? slots[0] : slots[r];
                  if constexpr (Up)
                    a0.template select<16, 1>(r * 16) =
                        esimd::simd<bf16, 16>(esimd::block_load<float, 16>(latent + (route / kRoutes) * k + kk));
                  else
                    a0.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(hidden_in + route * k + kk);
                }
                s0 = kernels::w4::xmx::dpas<8, 8, float, float, bf16, bf16>(s0, b, a0);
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
              for (int row = 0; row < 8; ++row)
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
                esimd::simd<float, 8 * kW4Width> s0(0.f);
                esimd::simd<float, (R2 > 0 ? R2 : 1) * kW4Width> s1(0.f);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                  const auto b = widen_e2m1_call(raw_blk.template select<128, 1>((sb * 2 + j) * 128).read());
                  const int kk = g * kW4Group + sb * 32 + j * 16;
                  esimd::simd<bf16, 8 * 16> a0;
#pragma unroll
                  for (int r = 0; r < 8; ++r) {
                    const int route = slots[r] < 0 ? slots[0] : slots[r];
                    if constexpr (Up)
                      a0.template select<16, 1>(r * 16) =
                          esimd::simd<bf16, 16>(esimd::block_load<float, 16>(latent + (route / kRoutes) * k + kk));
                    else
                      a0.template select<16, 1>(r * 16) = esimd::block_load<bf16, 16>(hidden_in + route * k + kk);
                  }
                  s0 = esimd::xmx::dpas<8, 8, float, float, bf16, bf16>(s0, b, a0);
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
                for (int row = 0; row < 8; ++row)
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
        if (live <= 8)
          run.template operator()<8>();
        else if (live <= 10)
          run.template operator()<10>();
        else if (live <= 12)
          run.template operator()<12>();
        else
          run.template operator()<16>();
      });
}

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

void k_ep_reduce_local(sycl::queue &q, const int *ids, const float *weights, const float *values, float *out,
                       int out_stride, int out_off, int rows, int e0, int ne) {
  q.parallel_for(sycl::range<1>(size_t(rows) * kLatent), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    const int r = static_cast<int>(i / kLatent), j = static_cast<int>(i % kLatent);
    float sum = 0.f;
    for (int k = 0; k < kRoutes; ++k) {
      const int e = ids[r * kRoutes + k];
      if (e >= e0 && e < e0 + ne)
        sum += weights[r * kRoutes + k] * values[(size_t(r) * kRoutes + k) * kLatent + j];
    }
    out[size_t(r) * out_stride + out_off + j] = sum;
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
  MatW attn_q{}, attn_k{}, attn_v{};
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
  sycl::queue *q = nullptr;
  std::mutex upload_mtx;
  std::vector<void *> owned;

  uint32_t *inbox = nullptr;
  uint32_t *hop1_inbox = nullptr;
  uint32_t *wire_err = nullptr;
  kernels::PairWire wire{};

  int32_t *pos_d = nullptr;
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
  int *exp_bins = nullptr;
  bf16 *exp_hid = nullptr;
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

  // DSA scratch
  float *dsa_q = nullptr;
  float *dsa_k = nullptr;
  float *dsa_v = nullptr;
  bf16 *dsa_res_bf16 = nullptr;
  float *dsa_partials = nullptr;
  float *dsa_idx_k = nullptr;
  bf16 *dsa_norm_bf16 = nullptr;
  float *dsa_idx_q = nullptr;
  float *dsa_hw = nullptr;
  uint32_t *dsa_ranks = nullptr;
  int32_t *dsa_sel = nullptr;

  // Head & output scratch
  float *hc_head_read = nullptr;
  float *output_norm = nullptr;
  MatW lm_head{};
  float *head_x_f32 = nullptr;
  bf16 *head_x_bf16 = nullptr;
  float *logits_d = nullptr;
  int *pick_scratch = nullptr;
  Winner *winners_d = nullptr;

  // Device LUTs for IQ2_XXS / IQ2_S / IQ3_S packs (~12.6 KB total)
  uint64_t *iq2xxs_grid_d = nullptr;
  uint64_t *iq2s_grid_d = nullptr;
  uint32_t *iq3s_grid_d = nullptr;
  uint8_t *iq_ksigns_d = nullptr;

  // Lazy-allocated capture buffers (0 bytes during normal serving)
  bf16 *cap_taps_d = nullptr;     // Card 0 only: [batch][5 * kDim]
  bf16 *cap_head_d = nullptr;     // All cards:   [batch][kDim]
  CardTop1 *cap_top1_d = nullptr; // All cards:   [max_head_rows]

  // Separate ownership list for resizable verify tapes (freed cleanly on resize and in free_all)
  std::vector<void *> tape_owned;

  // Optional DBlaze-2 / DFlash-2 prefill context wire + scratch (0 bytes when no drafter)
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

  template <class T> T *alloc(size_t n) {
    if (n == 0)
      return nullptr;
    auto *p = sycl::aligned_alloc_device<T>(4096, n, *q);
    if (!p)
      throw std::bad_alloc();
    std::lock_guard<std::mutex> lk(upload_mtx);
    owned.push_back(p);
    return p;
  }

  void free_tapes() {
    if (!q) return;
    for (void *p : tape_owned)
      sycl::free(p, *q);
    tape_owned.clear();
    for (auto &b : blocks) {
      b.gdp_hist_tape = nullptr;
      b.gdp_state_tape = nullptr;
    }
  }

  void free_all() {
    if (!q)
      return;
    q->wait();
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
    std::lock_guard<std::mutex> lk(cs.upload_mtx);
    cs.q->memcpy(out.data, packed.data(), packed.size());
    cs.q->memcpy(out.scale, scales.data(), scales.size() * sizeof(float)).wait_and_throw();
  } else {
    std::vector<uint16_t> padded(static_cast<size_t>(out.np) * k, 0);
    std::memcpy(padded.data(), src_bf16, size_t(n) * k * sizeof(uint16_t));
    std::vector<uint16_t> packed(padded.size());
    kernels::pack_dense_bf16(padded.data(), out.np, k, packed.data());
    out.data = cs.alloc<uint16_t>(packed.size());
    std::lock_guard<std::mutex> lk(cs.upload_mtx);
    cs.q->memcpy(out.data, packed.data(), packed.size() * sizeof(uint16_t)).wait_and_throw();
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
    std::lock_guard<std::mutex> lk(cs.upload_mtx);
    cs.q->memcpy(ew.codes + size_t(local_base) * kW4Codes, codes.data(), codes.size());
    cs.q->memcpy(ew.scales_f16 + size_t(local_base) * kW4Scales, scales.data(), scales.size() * 2).wait_and_throw();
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
    std::lock_guard<std::mutex> lk(cs.upload_mtx);
    cs.q->memcpy(ew.codes + size_t(local_base) * kW4Codes, codes.data(), codes.size());
    cs.q->memcpy(ew.scales_u8 + size_t(local_base) * kXf4Scales, scales.data(), scales.size()).wait_and_throw();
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

// Zero-cast dense matmul dispatch (all callers supply bf16 input directly!)
void run_mat_bf16(CardState &cs, const MatW &w, const bf16 *a, float *y, int rows, bool prefill) {
  auto &q = *cs.q;
  const kernels::DenseWeights dw{w.data, w.scale, w.i8 ? kernels::DenseKind::i8 : kernels::DenseKind::bf16, w.np, w.k};
  if (prefill && cs.dense_a8 && rows > 4 && w.i8 && w.k % 32 == 0) {
    const kernels::PfA8 a8{cs.a8_codes, cs.a8_scales};
    kernels::pf_dense(q, rows, dw, a, w.k, {y, nullptr, w.np}, &a8);
  } else if (rows > kernels::kMaxShape) {
    kernels::dense_prompt_gemm(q, rows, a, dw, y);
  } else {
    kernels::dense_gemm(q, rows, a, dw, y);
  }
}

// ---------- Main Unified TP2/EP2 & TP4/EP4 Master v1.4.2-rc1 StepModel ----------
class TpModel final : public TpStepModel {
  using StepExec =
      sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  struct GraphEntry {
    std::vector<StepExec> exec;
    uint32_t par_delta = 0;
  };
  using GraphKey = std::tuple<int, int, int, int, uint32_t>;

  struct Snapshot {
    bool live = false;
    int pos = 0;
    std::vector<std::vector<float>> card_gdp; // [C][32 * (3*ch + v_w*kGdpKey)]
    std::vector<uint8_t> dsa_kv;              // 8 DSA blocks * pos tokens (replicated KV read from Card 0)
    std::vector<float> mtp_hist;              // [kDim] if has_mtp_
    std::vector<uint8_t> mtp_kv;              // 1 MTP DSA block * (pos - 1) tokens if has_mtp_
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
  bool prof_ = false;
  bool wire_i8_ = true;
  bool wire_bf16_ = true;
  bool copy_lookup_ = false;
  int copy_max_rows_ = 16;
  bool gpu_sample_on_ = true;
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
    double attn_gdp = 0, attn_dsa = 0, ar_attn = 0, streams = 0;
    double moe_pre = 0, dense_ffn = 0, ar_ffn = 0, lat_up = 0, head = 0;
  } prof_acc_{};

  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<MappedFile> base_;
  std::vector<uint16_t> emb_table_owned_;
  const uint16_t *emb_table_ = nullptr;
  const arch::nemochonk::PixtralVisionStore *vision_store_ = nullptr;
  std::vector<uint16_t> emb_host_;
  std::deque<CardState> cs_;
  std::unique_ptr<arch::HeadCands> cands_;
  std::unique_ptr<sycl::queue> vision_q_;
  TpGpuSampler gpu_sampler_;

  // Multi-slot + verify state
  std::vector<int> slot_pos_;
  int pending_slot_ = -1;
  int pending_row_ = -1;
  int last_rows_ = 0;
  bool logits_ready_ = false;
  int verifying_ = 0;
  int verify_slot_ = 0;
  bool verify_multi_ = false;
  std::vector<int> verify_slots_;
  int verify_tape_rows_ = 0;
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
  std::vector<arch::DFlash::Lend> df_lend_;
  int dflash_depth_ = 0;
  uint32_t dflash_pf_par_ = 0;
  double dflash_ms_total_ = 0.0;
  int dflash_passes_ = 0;
  uint32_t parity_ = 0;
  std::map<GraphKey, GraphEntry> graphs_;
  std::vector<Snapshot> snaps_;

  // Tier-2 RAM / NVMe spill state
  bool spill_on_ = false;
  bool spill_ram_on_ = false;
  std::string spill_dir_;
  std::string model_dir_; // names the pack in spill_tag_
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
    for (int i = 0; i < rows; ++i) {
      const int32_t tok = tokens[i];
      if (tok >= kVocab && vision_store_) {
        std::memcpy(emb_host_.data() + size_t(i) * kDim, vision_store_->row_ptr(tok - kVocab), kDim * sizeof(uint16_t));
      } else {
        ensure(unsigned(tok) < unsigned(kVocab), "token outside vocab");
        std::memcpy(emb_host_.data() + size_t(i) * kDim, emb_table_ + size_t(tok) * kDim, kDim * sizeof(uint16_t));
      }
    }
  }

  void ensure_verify_tapes(int max_rows = 4) {
    if (verify_tape_rows_ >= max_rows) return;
    const size_t hsz = gdp_hist_floats_per_card();
    const size_t ssz = gdp_state_floats_per_card();
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.q->wait_and_throw();
      S.free_tapes();
      for (int i = 0; i < 40; ++i) {
        auto &b = S.blocks[static_cast<size_t>(i)];
        if (!b.is_dsa) {
          b.gdp_hist_tape = sycl::malloc_device<float>(size_t(max_rows) * hsz, *S.q);
          b.gdp_state_tape = sycl::malloc_device<float>(size_t(max_rows) * ssz, *S.q);
          ensure(b.gdp_hist_tape && b.gdp_state_tape, "verify tape allocation failed");
          S.tape_owned.push_back(b.gdp_hist_tape);
          S.tape_owned.push_back(b.gdp_state_tape);
        }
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
    }
  }

  // ---------- KV serialization (read from Card 0, broadcast write to all C cards) ----------
  void dsa_kv_read_block(const TpBlock &b, sycl::queue &q0, int slot, int ntok, std::vector<uint8_t> &dst,
                         size_t &off) const {
    const size_t base = size_t(slot) * ctx_;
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
    const size_t base = size_t(slot) * ctx_;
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
    const size_t db = size_t(dst_slot) * ctx_, sb = size_t(src_slot) * ctx_;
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

  // ---------- Collective AllReduce ----------
  void allreduce(int rows, int n) {
    if (C_ == 1) {
      k_cast_f32_to_bf16(*cs_[0].q, cs_[0].part, cs_[0].ar_out, size_t(rows) * n);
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
                         int idx_bucket) {
    auto &q = *S.q;
    const int lh = kDsaHeadsTotal / C_;
    const size_t base_off = size_t(slot) * ctx_;
    run_mat_bf16(S, b.attn_q, S.x_bf16, S.dsa_q, rows, prefill);
    run_mat_bf16(S, b.attn_k, S.x_bf16, S.dsa_k, rows, prefill);
    run_mat_bf16(S, b.attn_v, S.x_bf16, S.dsa_v, rows, prefill);

    const int32_t *pd = graph_mode ? S.pos_d : nullptr;
    if (kv_mode_ == arch::nemochonk::KvMode::int4) {
      k_int4_kv_append_d(q, b.int4_kv.slice(base_off), S.dsa_k, S.dsa_v, pd, pos, rows);
      k_wht64_vecs(q, S.dsa_q, rows * lh); // orthogonal WHT-64 on Q matches rotated K!
    } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
      k_packed_kv_append_d(q, b.packed_kv.slice(base_off), S.dsa_k, S.dsa_v, pd, pos, rows);
    } else {
      k_half_kv_append_d(q, b.half_kv.slice(base_off), S.dsa_k, S.dsa_v, pd, pos, rows);
    }

    run_mat_bf16(S, b.idx_k, S.x_bf16, S.dsa_idx_k, rows, prefill);
    if (kv_mode_ == arch::nemochonk::KvMode::int4) {
      k_layer_norm_fp8_d(q, S.dsa_idx_k, b.idx_k_norm_w, b.idx_k_norm_b, b.index_keys_fp8, pd,
                         base_off + (graph_mode ? 0 : size_t(pos)), rows);
    } else {
      k_layer_norm_d<kIdxDim>(q, S.dsa_idx_k, b.idx_k_norm_w, b.idx_k_norm_b,
                              b.index_keys + (base_off + (graph_mode ? 0 : size_t(pos))) * kIdxDim, pd, rows);
    }

    auto dispatch_attend = [&](const float *qptr, const int32_t *sel, const int32_t *pos_ptr, int pos_val, int segs,
                               int n_rows, bf16 *res_ptr) {
      if (kv_mode_ == arch::nemochonk::KvMode::int4) {
        auto kv = b.int4_kv.slice(base_off);
        if (C_ == 1) {
          k_attend_heads_bf16_d<16, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        } else if (C_ == 2) {
          if (n_rows == 1) k_attend_heads_bf16_d<8, 8>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
          else k_attend_heads_bf16_d<8, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        } else {
          k_attend_heads_bf16_d<4, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        }
      } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
        auto kv = b.packed_kv.slice(base_off);
        if (C_ == 1) {
          k_attend_heads_bf16_d<16, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        } else if (C_ == 2) {
          if (n_rows == 1) k_attend_heads_bf16_d<8, 8>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
          else k_attend_heads_bf16_d<8, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        } else {
          k_attend_heads_bf16_d<4, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        }
      } else {
        auto kv = b.half_kv.slice(base_off);
        if (C_ == 1) k_attend_heads_bf16_d<16, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        else if (C_ == 2) k_attend_heads_bf16_d<8, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
        else k_attend_heads_bf16_d<4, 4>(q, qptr, kv, sel, pos_ptr, pos_val, segs, n_rows, S.dsa_partials, res_ptr);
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

    auto run_scores = [&](const float *iq, const float *hw, const int32_t *pos_ptr, int pos_val, int bmax, int n_rows) {
      if (kv_mode_ == arch::nemochonk::KvMode::int4) {
        k_index_scores_fp8_d(q, iq, b.index_keys_fp8 + base_off * kIdxDim, hw, S.dsa_ranks, pos_ptr, pos_val, bmax,
                             n_rows, ctx_);
      } else {
        k_index_scores_d(q, iq, b.index_keys + base_off * kIdxDim, hw, S.dsa_ranks, pos_ptr, pos_val, bmax, n_rows,
                         ctx_);
      }
    };

    if (graph_mode) {
      if (idx_bucket > 0) {
        run_idx_q();
        run_scores(S.dsa_idx_q, S.dsa_hw, S.pos_d, 0, idx_bucket, rows);
        k_select_tokens_d(q, S.dsa_ranks, S.dsa_sel, S.pos_d, 0, rows, ctx_);
        dispatch_attend(S.dsa_q, S.dsa_sel, S.pos_d, 0, kDsaTop / kDsaSeg, rows, S.dsa_res_bf16);
      } else {
        dispatch_attend(S.dsa_q, nullptr, S.pos_d, 0, kDsaTop / kDsaSeg, rows, S.dsa_res_bf16);
      }
    } else {
      if (pos + rows > kDsaTop)
        run_idx_q();
      for (int r = 0; r < rows;) {
        const int start = pos + r;
        const bool sparse = start >= kDsaTop;
        const int n = sparse ? std::min(dsa_tile_, rows - r)
                             : std::min({dsa_tile_, rows - r, kDsaSeg - start % kDsaSeg});
        if (sparse) {
          run_scores(S.dsa_idx_q + size_t(r) * kIdxHeads * kIdxDim, S.dsa_hw + size_t(r) * kIdxHeads, nullptr, start, 0,
                     n);
          k_select_tokens_d(q, S.dsa_ranks, S.dsa_sel, nullptr, start, n, ctx_);
        }
        const int segs = sparse ? (kDsaTop / kDsaSeg) : (start / kDsaSeg + 1);
        dispatch_attend(S.dsa_q + size_t(r) * lh * kDsaDim, sparse ? S.dsa_sel : nullptr, nullptr, start, segs, n,
                        S.dsa_res_bf16 + size_t(r) * lh * kDsaDim);
        r += n;
      }
    }
    run_mat_bf16(S, b.attn_output, S.dsa_res_bf16, S.part, rows, prefill);
  }

  // Multi-slot batched DSA branch (each row r belongs to smap.slot[r] at smap.pos[r])
  void submit_dsa_branch_multi(CardState &S, TpBlock &b, const TpSlotMap &smap) {
    auto &q = *S.q;
    const int lh = kDsaHeadsTotal / C_;
    const int rows = smap.count;
    run_mat_bf16(S, b.attn_q, S.x_bf16, S.dsa_q, rows, false);
    run_mat_bf16(S, b.attn_k, S.x_bf16, S.dsa_k, rows, false);
    run_mat_bf16(S, b.attn_v, S.x_bf16, S.dsa_v, rows, false);
    run_mat_bf16(S, b.idx_k, S.x_bf16, S.dsa_idx_k, rows, false);

    if (kv_mode_ == arch::nemochonk::KvMode::int4)
      k_wht64_vecs(q, S.dsa_q, rows * lh);

    bool any_sparse = false;
    for (int r = 0; r < rows; ++r)
      if (smap.pos[r] >= kDsaTop) any_sparse = true;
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

    for (int r = 0; r < rows; ++r) {
      const size_t base_off = size_t(smap.slot[r]) * ctx_;
      const int p = smap.pos[r];
      if (kv_mode_ == arch::nemochonk::KvMode::int4) {
        k_int4_kv_append_d(q, b.int4_kv.slice(base_off), S.dsa_k + size_t(r) * kDsaDim, S.dsa_v + size_t(r) * kDsaDim,
                           nullptr, p, 1);
        k_layer_norm_fp8_d(q, S.dsa_idx_k + size_t(r) * kIdxDim, b.idx_k_norm_w, b.idx_k_norm_b, b.index_keys_fp8, nullptr,
                           base_off + size_t(p), 1);
      } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
        k_packed_kv_append_d(q, b.packed_kv.slice(base_off), S.dsa_k + size_t(r) * kDsaDim,
                             S.dsa_v + size_t(r) * kDsaDim, nullptr, p, 1);
        k_layer_norm_d<kIdxDim>(q, S.dsa_idx_k + size_t(r) * kIdxDim, b.idx_k_norm_w, b.idx_k_norm_b,
                                b.index_keys + (base_off + size_t(p)) * kIdxDim, nullptr, 1);
      } else {
        k_half_kv_append_d(q, b.half_kv.slice(base_off), S.dsa_k + size_t(r) * kDsaDim, S.dsa_v + size_t(r) * kDsaDim,
                           nullptr, p, 1);
        k_layer_norm_d<kIdxDim>(q, S.dsa_idx_k + size_t(r) * kIdxDim, b.idx_k_norm_w, b.idx_k_norm_b,
                                b.index_keys + (base_off + size_t(p)) * kIdxDim, nullptr, 1);
      }

      const bool sparse = (p >= kDsaTop);
      if (sparse) {
        if (kv_mode_ == arch::nemochonk::KvMode::int4) {
          k_index_scores_fp8_d(q, S.dsa_idx_q + size_t(r) * kIdxHeads * kIdxDim, b.index_keys_fp8 + base_off * kIdxDim,
                               S.dsa_hw + size_t(r) * kIdxHeads, S.dsa_ranks, nullptr, p, 0, 1, ctx_);
        } else {
          k_index_scores_d(q, S.dsa_idx_q + size_t(r) * kIdxHeads * kIdxDim, b.index_keys + base_off * kIdxDim,
                           S.dsa_hw + size_t(r) * kIdxHeads, S.dsa_ranks, nullptr, p, 0, 1, ctx_);
        }
        k_select_tokens_d(q, S.dsa_ranks, S.dsa_sel, nullptr, p, 1, ctx_);
      }
      const int segs = sparse ? (kDsaTop / kDsaSeg) : (p / kDsaSeg + 1);
      const float *qptr = S.dsa_q + size_t(r) * lh * kDsaDim;
      bf16 *res_ptr = S.dsa_res_bf16 + size_t(r) * lh * kDsaDim;
      const int32_t *sel = sparse ? S.dsa_sel : nullptr;
      if (kv_mode_ == arch::nemochonk::KvMode::int4) {
        auto kv = b.int4_kv.slice(base_off);
        if (C_ == 1) k_attend_heads_bf16_d<16, 4>(q, qptr, kv, sel, nullptr, p, segs, 1, S.dsa_partials, res_ptr);
        else if (C_ == 2) k_attend_heads_bf16_d<8, 8>(q, qptr, kv, sel, nullptr, p, segs, 1, S.dsa_partials, res_ptr);
        else k_attend_heads_bf16_d<4, 4>(q, qptr, kv, sel, nullptr, p, segs, 1, S.dsa_partials, res_ptr);
      } else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4) {
        auto kv = b.packed_kv.slice(base_off);
        if (C_ == 1) k_attend_heads_bf16_d<16, 4>(q, qptr, kv, sel, nullptr, p, segs, 1, S.dsa_partials, res_ptr);
        else if (C_ == 2) k_attend_heads_bf16_d<8, 8>(q, qptr, kv, sel, nullptr, p, segs, 1, S.dsa_partials, res_ptr);
        else k_attend_heads_bf16_d<4, 4>(q, qptr, kv, sel, nullptr, p, segs, 1, S.dsa_partials, res_ptr);
      } else {
        auto kv = b.half_kv.slice(base_off);
        if (C_ == 1) k_attend_heads_bf16_d<16, 4>(q, qptr, kv, sel, nullptr, p, segs, 1, S.dsa_partials, res_ptr);
        else if (C_ == 2) k_attend_heads_bf16_d<8, 4>(q, qptr, kv, sel, nullptr, p, segs, 1, S.dsa_partials, res_ptr);
        else k_attend_heads_bf16_d<4, 4>(q, qptr, kv, sel, nullptr, p, segs, 1, S.dsa_partials, res_ptr);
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
      run_mat_bf16(S, b.gdp_qkvg, S.x_bf16, S.gdp_qkvg, rows, prefill);
      run_mat_bf16(S, b.ssm_ab, S.x_bf16, S.gdp_ab, rows, prefill);
      float *hist_s = b.gdp_history + size_t(slot) * gdp_hist_floats_per_card();
      float *state_s = b.gdp_state + size_t(slot) * gdp_state_floats_per_card();
      if (gdp_verify_tape) {
        if (C_ == 1)
          k_gdp_verify_tape<24>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, hist_s, state_s,
                                b.gdp_hist_tape, b.gdp_state_tape, S.gdp_cout, S.gdp_decay, S.gdp_beta, S.gdp_res,
                                S.gdp_res_bf16, rows);
        else if (C_ == 2)
          k_gdp_verify_tape<12>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, hist_s, state_s,
                                b.gdp_hist_tape, b.gdp_state_tape, S.gdp_cout, S.gdp_decay, S.gdp_beta, S.gdp_res,
                                S.gdp_res_bf16, rows);
        else
          k_gdp_verify_tape<6>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, hist_s, state_s,
                               b.gdp_hist_tape, b.gdp_state_tape, S.gdp_cout, S.gdp_decay, S.gdp_beta, S.gdp_res,
                               S.gdp_res_bf16, rows);
      } else {
        if (C_ == 1)
          run_gdp_kernels<24>(q, rows, S.gdp_qkvg, S.gdp_ab, b.ssm_ab.np, S.gdp_cout, hist_s, state_s,
                              S.gdp_decay, S.gdp_beta, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm,
                              prefill ? S.gdp_gram : nullptr, S.gdp_res, S.gdp_res_bf16);
        else if (C_ == 2)
          run_gdp_kernels<12>(q, rows, S.gdp_qkvg, S.gdp_ab, b.ssm_ab.np, S.gdp_cout, hist_s, state_s,
                              S.gdp_decay, S.gdp_beta, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm,
                              prefill ? S.gdp_gram : nullptr, S.gdp_res, S.gdp_res_bf16);
        else
          run_gdp_kernels<6>(q, rows, S.gdp_qkvg, S.gdp_ab, b.ssm_ab.np, S.gdp_cout, hist_s, state_s,
                             S.gdp_decay, S.gdp_beta, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm,
                             prefill ? S.gdp_gram : nullptr, S.gdp_res, S.gdp_res_bf16);
      }
      run_mat_bf16(S, b.attn_output, S.gdp_res_bf16, S.part, rows, prefill);
    } else {
      submit_dsa_branch(S, b, slot, pos, rows, prefill, graph_mode, idx_bucket);
    }
  }

  void submit_card_block_multi(CardState &S, TpBlock &b, const TpSlotMap &smap, bool pre_read_done) {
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
      if (C_ == 1)
        k_gdp_step_multi<24>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, b.gdp_history,
                             b.gdp_state, S.gdp_cout, S.gdp_decay, S.gdp_beta, S.gdp_res, S.gdp_res_bf16, smap);
      else if (C_ == 2)
        k_gdp_step_multi<12>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, b.gdp_history,
                             b.gdp_state, S.gdp_cout, S.gdp_decay, S.gdp_beta, S.gdp_res, S.gdp_res_bf16, smap);
      else
        k_gdp_step_multi<6>(q, S.gdp_qkvg, S.gdp_ab, b.ssm_conv, b.ssm_a, b.ssm_dt, b.ssm_norm, b.gdp_history,
                            b.gdp_state, S.gdp_cout, S.gdp_decay, S.gdp_beta, S.gdp_res, S.gdp_res_bf16, smap);
      run_mat_bf16(S, b.attn_output, S.gdp_res_bf16, S.part, rows, false);
    } else {
      submit_dsa_branch_multi(S, b, smap);
    }
  }

  void submit_card_ffn_pre(CardState &S, TpBlock &b, int rows, bool prefill) {
    auto &q = *S.q;
    if (!b.has_ffn)
      return;
    const int ne = kExperts / C_;
    const int e0 = S.rank * ne;

    if (!b.is_moe) {
      const int hid_n = kDenseHidden / C_;
      run_mat_bf16(S, b.ffn_up, S.x_bf16, S.ff_hid, rows, prefill);
      k_squared_relu_to_bf16(q, S.ff_hid, S.ff_hid_bf16, size_t(rows) * hid_n);
      run_mat_bf16(S, b.ffn_down, S.ff_hid_bf16, S.part, rows, prefill);
      return;
    }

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
      k_router_f32(q, S.skip, b.router_f32, S.r_logits, rows);
    }
    k_route_top10(q, S.r_logits, b.exp_bias, S.r_ids, S.r_weights, rows);
    run_mat_bf16(S, b.ffn_latent_down, S.skip_bf16, S.z, rows, prefill);

    if (rows <= 4) {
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
    } else {
      k_ep_bin_local(q, S.r_ids, S.exp_bins, rows, e0, ne);
      if (b.exp_up.iq_fmt == 1) {
        k_ep_call16_iq_up(q, b.exp_up.iq_blocks, S.iq2xxs_grid_d, S.iq_ksigns_d, S.r_ids, S.exp_bins, rows, e0, ne, S.z,
                          S.exp_hid);
      } else if (b.exp_up.iq_fmt == 3) {
        k_ep_call16_iq2s_up(q, b.exp_up.iq_blocks, S.iq2s_grid_d, S.r_ids, S.exp_bins, rows, e0, ne, S.z, S.exp_hid);
      } else if (b.exp_up.iq_fmt == 4) {
        k_ep_call16_iq3s_up(q, b.exp_up.iq_blocks, S.iq3s_grid_d, S.r_ids, S.exp_bins, rows, e0, ne, S.z, S.exp_hid);
      } else if (b.exp_up.mxfp4) {
        k_ep_call16<true, true>(q, b.exp_up, S.r_ids, S.exp_bins, rows, e0, ne, S.z, nullptr, S.exp_hid, nullptr);
      } else {
        k_ep_call16<true, false>(q, b.exp_up, S.r_ids, S.exp_bins, rows, e0, ne, S.z, nullptr, S.exp_hid, nullptr);
      }

      if (b.exp_down.iq_fmt == 1) {
        k_ep_call16_iq2xxs_down(q, b.exp_down.iq_blocks, S.iq2xxs_grid_d, S.iq_ksigns_d, S.r_ids, S.exp_bins, rows, e0,
                                ne, S.exp_hid, S.exp_val);
      } else if (b.exp_down.iq_fmt == 3) {
        k_ep_call16_iq_down(q, b.exp_down.iq_blocks, S.iq2s_grid_d, S.r_ids, S.exp_bins, rows, e0, ne, S.exp_hid,
                            S.exp_val);
      } else if (b.exp_down.iq_fmt == 4) {
        k_ep_call16_iq3s_down(q, b.exp_down.iq_blocks, S.iq3s_grid_d, S.r_ids, S.exp_bins, rows, e0, ne, S.exp_hid,
                              S.exp_val);
      } else if (b.exp_down.mxfp4) {
        k_ep_call16<false, true>(q, b.exp_down, S.r_ids, S.exp_bins, rows, e0, ne, nullptr, S.exp_hid, nullptr, S.exp_val);
      } else {
        k_ep_call16<false, false>(q, b.exp_down, S.r_ids, S.exp_bins, rows, e0, ne, nullptr, S.exp_hid, nullptr, S.exp_val);
      }
    }

    const int sh_n = kExpHidden / C_;
    run_mat_bf16(S, b.ffn_up, S.x_bf16, S.ff_hid, rows, prefill);
    k_squared_relu_to_bf16(q, S.ff_hid, S.ff_hid_bf16, size_t(rows) * sh_n);

    if (rows == 1) {
      run_mat_bf16(S, b.ffn_down, S.ff_hid_bf16, S.part, 1, false);
      k_ep_reduce_local(q, S.r_ids, S.r_weights, S.exp_val, S.part, kMoeArN, kDim, 1, e0, ne);
    } else {
      run_mat_bf16(S, b.ffn_down, S.ff_hid_bf16, S.y_shexp, rows, prefill);
      k_ep_reduce_local(q, S.r_ids, S.r_weights, S.exp_val, S.reduced, kLatent, 0, rows, e0, ne);
      k_pack_moe_part(q, S.y_shexp, S.reduced, S.part, rows);
    }
  }

  void run_all_blocks_core(int slot, int pos, int rows, bool prefill, bool graph_mode, int idx_bucket, bool run_head,
                           int head_row_off, bool gdp_verify_tape, const TpSlotMap *smap) {
    if (graph_mode) {
      for (int c = 0; c < C_; ++c)
        k_unpack_emb(*cs_[static_cast<size_t>(c)].q, cs_[static_cast<size_t>(c)].emb_d,
                     cs_[static_cast<size_t>(c)].streams, rows);
    }
    bool head_pre_read = false;
    const bool capture_mtp_h = has_mtp_ && (depth_ > 0) && (rows <= batch_);
    for (int i = 0; i < 40; ++i) {
      const bool pre_read_done = (i > 0);
      for (int c = 0; c < C_; ++c) {
        if (smap)
          submit_card_block_multi(cs_[static_cast<size_t>(c)], cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(i)],
                                  *smap, pre_read_done);
        else
          submit_card_block(cs_[static_cast<size_t>(c)], cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(i)],
                            slot, pos, rows, prefill, graph_mode, idx_bucket, pre_read_done, gdp_verify_tape);
      }
      allreduce(rows, kDim);
      const bool has_ffn = cs_[0].blocks[static_cast<size_t>(i)].has_ffn;
      const bool is_moe = cs_[0].blocks[static_cast<size_t>(i)].is_moe;
      const bool has_next = (i + 1 < 40);
      const bool next_is_moe = has_next && cs_[0].blocks[static_cast<size_t>(i + 1)].is_moe;
      const bool fuse_head_here = (!has_next && run_head && head_row_off < 0 && rows <= max_head_rows_);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &b = S.blocks[static_cast<size_t>(i)];
        float *hf32 = capture_mtp_h ? mtp_work_cur(S) : nullptr;
        if (has_ffn) {
          k_write_streams_bf16_and_read_bf16(*S.q, S.streams, b.hc_attn_mix, b.hc_attn_write, S.ar_out, b.hc_ffn_read,
                                             b.ffn_norm, S.x_bf16, rows);
        } else if (has_next) {
          auto &nb = S.blocks[static_cast<size_t>(i + 1)];
          if (next_is_moe)
            k_write_streams_and_next<false, true>(*S.q, S.streams, b.hc_attn_mix, b.hc_attn_write, S.ar_out, nullptr,
                                                  nb.hc_attn_read, nb.attn_norm, S.x, S.x_bf16, nb.hc_moe_read,
                                                  nb.ffn_pre_exp_norm, S.skip, S.skip_bf16, rows);
          else
            k_write_streams_and_next<false, false>(*S.q, S.streams, b.hc_attn_mix, b.hc_attn_write, S.ar_out, nullptr,
                                                   nb.hc_attn_read, nb.attn_norm, S.x, S.x_bf16, nullptr, nullptr,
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
      if (!has_ffn && fuse_head_here)
        head_pre_read = true;
      if (!has_ffn) {
        capture_block_taps(i, rows, prefill);
        continue;
      }
      for (int c = 0; c < C_; ++c)
        submit_card_ffn_pre(cs_[static_cast<size_t>(c)], cs_[static_cast<size_t>(c)].blocks[static_cast<size_t>(i)], rows,
                            prefill);
      allreduce(rows, is_moe ? kMoeArN : kDim);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &b = S.blocks[static_cast<size_t>(i)];
        if (is_moe) {
          k_rms_moe_reduced_bf16(*S.q, S.ar_out, b.ffn_routed_norm, S.red_bf16, rows);
          run_mat_bf16(S, b.ffn_latent_up, S.red_bf16, S.routed, rows, prefill);
        }
        float *hf32 = capture_mtp_h ? mtp_work_cur(S) : nullptr;
        if (has_next) {
          auto &nb = S.blocks[static_cast<size_t>(i + 1)];
          if (!is_moe && !next_is_moe)
            k_write_streams_and_next<false, false>(*S.q, S.streams, b.hc_ffn_mix, b.hc_ffn_write, S.ar_out, nullptr,
                                                   nb.hc_attn_read, nb.attn_norm, S.x, S.x_bf16, nullptr, nullptr,
                                                   nullptr, nullptr, rows);
          else if (!is_moe && next_is_moe)
            k_write_streams_and_next<false, true>(*S.q, S.streams, b.hc_ffn_mix, b.hc_ffn_write, S.ar_out, nullptr,
                                                  nb.hc_attn_read, nb.attn_norm, S.x, S.x_bf16, nb.hc_moe_read,
                                                  nb.ffn_pre_exp_norm, S.skip, S.skip_bf16, rows);
          else if (is_moe && !next_is_moe)
            k_write_streams_and_next<true, false>(*S.q, S.streams, b.hc_ffn_mix, b.hc_ffn_write, S.ar_out, S.routed,
                                                  nb.hc_attn_read, nb.attn_norm, S.x, S.x_bf16, nullptr, nullptr,
                                                  nullptr, nullptr, rows);
          else
            k_write_streams_and_next<true, true>(*S.q, S.streams, b.hc_ffn_mix, b.hc_ffn_write, S.ar_out, S.routed,
                                                 nb.hc_attn_read, nb.attn_norm, S.x, S.x_bf16, nb.hc_moe_read,
                                                 nb.ffn_pre_exp_norm, S.skip, S.skip_bf16, rows);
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
          if (capture_mtp_h)
            k_read_streams_rms_bf16(*S.q, S.streams, S.hc_head_read, S.output_norm, hf32, nullptr, rows);
        }
      }
      capture_block_taps(i, rows, prefill);
    }

    // Mandatory Cookbook Phase 7.4 Guard: preserve post-final-norm xn for ALL rows whenever cap_on_ == true.
    if (cap_on_) {
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        k_read_streams_rms_bf16(*S.q, S.streams, S.hc_head_read, S.output_norm, nullptr, S.cap_head_d, rows);
      }
      cap_rows_ = rows;
    }

    if (run_head) {
      const int hrows = (head_row_off >= 0) ? 1 : rows;
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        if (!head_pre_read) {
          const float *st = (head_row_off >= 0) ? (S.streams + size_t(head_row_off) * kDim * 3) : S.streams;
          k_read_streams_rms_bf16(*S.q, st, S.hc_head_read, S.output_norm, nullptr, S.head_x_bf16, hrows);
        }
        run_mat_bf16(S, S.lm_head, S.head_x_bf16, S.logits_d, hrows, false);
      }
    }
  }

  // ---------- Native 3-Step MTP Drafter (EP-sharded across all C cards!) ----------
  void mtp_project_all(int h_arg, int h_mode, const int32_t *tokens, int rows, bool prefill) {
    // h_mode: 0 = mtp_work_prev(S) + size_t(h_arg)*kDim, 1 = mtp_slot_hist(S, h_arg), 2 = S.mtp_rec
    stage_tokens_host(tokens, rows);
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.q->memcpy(S.emb_d, emb_host_.data(), size_t(rows) * kDim * sizeof(uint16_t)).wait_and_throw();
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
      const size_t base_off = size_t(slot) * ctx_;
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &b = S.mtp_blk;
        run_mat_bf16(S, b.attn_k, S.x_bf16, S.dsa_k, nr, nr > 4);
        run_mat_bf16(S, b.attn_v, S.x_bf16, S.dsa_v, nr, nr > 4);
        if (kv_mode_ == arch::nemochonk::KvMode::int4)
          k_int4_kv_append_d(*S.q, b.int4_kv.slice(base_off), S.dsa_k, S.dsa_v, nullptr, start, nr);
        else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4)
          k_packed_kv_append_d(*S.q, b.packed_kv.slice(base_off), S.dsa_k, S.dsa_v, nullptr, start, nr);
        else
          k_half_kv_append_d(*S.q, b.half_kv.slice(base_off), S.dsa_k, S.dsa_v, nullptr, start, nr);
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
      const size_t base_off = size_t(slot) * ctx_;
      const int start = pos - 1;
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &b = S.mtp_blk;
        run_mat_bf16(S, b.attn_k, S.x_bf16, S.dsa_k, 1, false);
        run_mat_bf16(S, b.attn_v, S.x_bf16, S.dsa_v, 1, false);
        if (kv_mode_ == arch::nemochonk::KvMode::int4)
          k_int4_kv_append_d(*S.q, b.int4_kv.slice(base_off), S.dsa_k, S.dsa_v, nullptr, start, 1);
        else if (kv_mode_ == arch::nemochonk::KvMode::int8_v4)
          k_packed_kv_append_d(*S.q, b.packed_kv.slice(base_off), S.dsa_k, S.dsa_v, nullptr, start, 1);
        else
          k_half_kv_append_d(*S.q, b.half_kv.slice(base_off), S.dsa_k, S.dsa_v, nullptr, start, 1);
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
      allreduce(1, kMoeArN);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        auto &b = S.mtp_blk;
        k_rms_moe_reduced_bf16(*S.q, S.ar_out, b.ffn_routed_norm, S.red_bf16, 1);
        run_mat_bf16(S, b.ffn_latent_up, S.red_bf16, S.routed, 1, false);
        k_add_bf16_and_f32_inplace(*S.q, S.mtp_res, S.ar_out, S.routed, 1);
        k_rms_f32_to_f32_bf16(*S.q, S.mtp_res, S.mtp_head_norm, S.mtp_rec, S.head_x_bf16, 1);
        run_mat_bf16(S, S.lm_head, S.head_x_bf16, S.logits_d, 1, false);
      }
      merge_picks(1, &token);
      res.push_back(token);
    }
    if (!res.empty())
      draft_time_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    logits_ready_ = false;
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
    }
    last_rows_ = 1;
    logits_ready_ = true;
  }

  void merge_picks_with_max(int rows, int32_t *out, float *max_out) {
    std::vector<std::vector<Winner>> host_w(static_cast<size_t>(C_), std::vector<Winner>(static_cast<size_t>(rows)));
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      k_pick_rows(*S.q, S.logits_d, rows, vpc_, S.pick_scratch, S.winners_d);
    }
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.q->memcpy(host_w[static_cast<size_t>(c)].data(), S.winners_d, size_t(rows) * sizeof(Winner)).wait_and_throw();
    }
    for (int r = 0; r < rows; ++r) {
      float best_v = -std::numeric_limits<float>::infinity();
      int32_t best_id = -1;
      for (int c = 0; c < C_; ++c) {
        const Winner &w = host_w[static_cast<size_t>(c)][static_cast<size_t>(r)];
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
    const size_t total_tok = size_t(num_slots_) * ctx_;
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
      std::lock_guard<std::mutex> lk(S.upload_mtx);
      S.q->memcpy(dst, src, count * sizeof(float)).wait_and_throw();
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

      std::vector<float> rg_f32(size_t(kExperts) * kDim);
      for (size_t i = 0; i < rg_f32.size(); ++i)
        rg_f32[i] = kernels::bf16_value(m_rg[i]);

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
        pack_and_upload_mat(S, m_k.data(), kDsaDim, kDim, use_int8, B.attn_k);
        pack_and_upload_mat(S, m_v.data(), kDsaDim, kDim, use_int8, B.attn_v);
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

        B.router_f32 = upload_f32(S, rg_f32.data(), rg_f32.size());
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
          std::lock_guard<std::mutex> lk(cs.upload_mtx);
          cs.q->memcpy(ew.codes + size_t(local_base) * kW4Codes, codes.data(), codes.size());
          cs.q->memcpy(ew.scales_u8 + size_t(local_base) * kXf4Scales, scales.data(), scales.size()).wait_and_throw();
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
        pack_and_upload_mat(S, reinterpret_cast<const uint16_t *>(rptr("attn_k.weight")), kDsaDim, kDim, use_int8, B.attn_k);
        pack_and_upload_mat(S, reinterpret_cast<const uint16_t *>(rptr("attn_v.weight")), kDsaDim, kDim, use_int8, B.attn_v);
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
        B.router_f32 = upload_f32(S, rf, size_t(kExperts) * kDim);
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
          std::lock_guard<std::mutex> lk(cs.upload_mtx);
          cs.q->memcpy(ew.codes + size_t(local_base) * kW4Codes, codes.data(), codes.size());
          cs.q->memcpy(ew.scales_u8 + size_t(local_base) * kXf4Scales, scales.data(), scales.size()).wait_and_throw();
        }
      };
      load_mtp_gguf_exp(true, rptr("ffn_up_exps.weight"));
      load_mtp_gguf_exp(false, rptr("ffn_down_exps.weight"));
    }
    has_mtp_ = true;
    ensure_verify_tapes();
  }

  // ---------- Pack loader (nemochonk-{mxfp4,iq}-v1: trunk.safetensors + 28x experts-{mxfp4,iq}-L*.safetensors) ----------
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
        S.q->memcpy(S.iq2xxs_grid_d, iq::kIq2xxsGrid, sizeof(iq::kIq2xxsGrid));
        S.q->memcpy(S.iq2s_grid_d, iq::kIq2sGrid, sizeof(iq::kIq2sGrid));
        S.q->memcpy(S.iq3s_grid_d, iq::kIq3sGrid, sizeof(iq::kIq3sGrid));
        S.q->memcpy(S.iq_ksigns_d, iq::kSignsIq2xs, sizeof(iq::kSignsIq2xs)).wait_and_throw();
      }
    }
    const int lh_gdp = kGdpHeadsTotal / C_;
    const int lh_dsa = kDsaHeadsTotal / C_;
    const size_t gdp_ch = size_t(lh_gdp) * (4 * kGdpKey + 3 * kGdpVal);
    const size_t gdp_qkvg_n = gdp_ch + size_t(lh_gdp) * kGdpVal;

    auto upload_f32 = [](CardState &S, const void *src, size_t count) -> float * {
      float *dst = S.alloc<float>(count);
      std::lock_guard<std::mutex> lk(S.upload_mtx);
      S.q->memcpy(dst, src, count * sizeof(float)).wait_and_throw();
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
          std::lock_guard<std::mutex> lk(S.upload_mtx);
          S.q->memset(B.gdp_history, 0, size_t(num_slots_) * 3 * gdp_ch * sizeof(float));
          S.q->memset(B.gdp_state, 0, size_t(num_slots_) * lh_gdp * kGdpVal * kGdpKey * sizeof(float)).wait_and_throw();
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
          pack_and_upload_mat(S, mk.data(), kDsaDim, kDim, use_int8, B.attn_k);
          pack_and_upload_mat(S, mv.data(), kDsaDim, kDim, use_int8, B.attn_v);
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
        std::vector<float> rg_f32(size_t(kExperts) * kDim);
        for (size_t i = 0; i < rg_f32.size(); ++i)
          rg_f32[i] = kernels::bf16_value(mrg[i]);
        const int ln = kExpHidden / C_;
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          auto &B = S.blocks[static_cast<size_t>(b_id)];
          pack_and_upload_mat(S, msu.data() + size_t(c) * ln * kDim, ln, kDim, use_int8_full, B.ffn_up);
          slice_col_bf16(msd.data(), kDim, kExpHidden, c * ln, ln, tmp);
          pack_and_upload_mat(S, tmp.data(), kDim, ln, use_int8_full, B.ffn_down);
          pack_and_upload_mat(S, mld.data(), kLatent, kDim, use_int8, B.ffn_latent_down);
          pack_and_upload_mat(S, mlu.data(), kDim, kLatent, use_int8, B.ffn_latent_up);
          B.router_f32 = upload_f32(S, rg_f32.data(), rg_f32.size());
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
              std::lock_guard<std::mutex> lk(cs.upload_mtx);
              cs.q->memcpy(ew.iq_blocks + size_t(local_base) * exp_bytes, staging.data(), staging.size())
                  .wait_and_throw();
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
            std::lock_guard<std::mutex> lk(cs.upload_mtx);
            cs.q->memcpy(ew.codes + size_t(local_base) * kW4Codes, codes.data(), codes.size());
            cs.q->memcpy(ew.scales_u8 + size_t(local_base) * kXf4Scales, scales.data(), scales.size()).wait_and_throw();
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
      std::lock_guard<std::mutex> lk(S.upload_mtx);
      S.q->memcpy(dst, src, count * sizeof(float)).wait_and_throw();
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
          std::lock_guard<std::mutex> lk(S.upload_mtx);
          S.q->memset(B.gdp_history, 0, size_t(num_slots_) * 3 * gdp_ch * sizeof(float));
          S.q->memset(B.gdp_state, 0, size_t(num_slots_) * lh_gdp * kGdpVal * kGdpKey * sizeof(float)).wait_and_throw();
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
            B.router_f32 = upload_f32(S, srcf, size_t(kExperts) * kDim);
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
              pack_and_upload_mat(S, bf_ptr, kDsaDim, kDim, use_int8, B.attn_k);
            } else if (s.key == "attn_v.weight") {
              pack_and_upload_mat(S, bf_ptr, kDsaDim, kDim, use_int8, B.attn_v);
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
            pack_and_upload_mat(cs_[static_cast<size_t>(c)], bf_ptr + size_t(c) * vpc_ * kDim, vpc_, kDim, use_int8,
                                cs_[static_cast<size_t>(c)].lm_head);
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
        slot_pos_(static_cast<size_t>(std::clamp(cfg.slots, 1, arch::nemochonk::kMaxSlots)), 0) {
    ensure(C_ == 1 || C_ == 2 || C_ == 4, "TP width must be 1, 2, or 4");
    ensure(arch::nemochonk::context_supported(ctx_, 128), "unsupported context");
    is_pack_ = std::filesystem::exists(std::filesystem::path(cfg.dir) / "trunk.safetensors");
    model_dir_ = cfg.dir;
    vpc_ = kVocab / C_;
    batch_ = env_int("XEN_NEMO_BATCH", C_ == 1 ? 128 : 512, 1, 1024);
    chunk_ = cfg.chunk > 0 ? cfg.chunk : env_int("XEN_NEMO_CHUNK", 4096, 128, 16384);
    dsa_tile_ = (ctx_ > 262144) ? 16 : std::min(batch_, kDsaSeg);
    copy_max_rows_ = std::min(16, batch_);
    max_head_rows_ = std::max({num_slots_, 16});

    const bool use_int8 = env_flag("XEN_NEMO_INT8", true);
    const bool use_int8_full = env_flag("XEN_NEMO_INT8_FULL", true);
    const bool dense_a8 = env_flag("XEN_NEMO_DENSE_A8", true);
    const bool router_gemm = env_flag("XEN_NEMO_ROUTER_GEMM", true);
    router_bf16_ = env_flag("XEN_NEMO_ROUTER_BF16", is_pack_); // BF16 router is exact on pack!
    prof_ = env_flag("XEN_NEMO_TP_PROF", false);
    const char *exp_env = std::getenv("XEN_NEMO_EXPERTS");
    use_mxfp4_ = is_pack_ || (exp_env && std::string_view(exp_env) == "mxfp4");
    mxfp4_fallback_ = env_flag("XEN_NEMO_MXFP4_FALLBACK", true);
    wire_i8_ = (C_ == 2 || C_ == 4) && env_flag("XEN_NEMO_WIRE_I8", true);
    wire_bf16_ = (C_ > 1) && (wire_i8_ || env_flag("XEN_NEMO_WIRE_BF16", true));
    gpu_sample_on_ = env_flag("XEN_NEMO_GPU_SAMPLE", true);

    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    std::vector<size_t> ranks(static_cast<size_t>(C_));
    std::iota(ranks.begin(), ranks.end(), 0);
    fab_ = std::make_unique<Fabric>(*loader_, ranks, /*profiling=*/false);

    cs_.clear();
    for (int c = 0; c < C_; ++c)
      cs_.emplace_back();

    const int lh_gdp = kGdpHeadsTotal / C_;
    const int lh_dsa = kDsaHeadsTotal / C_;
    const size_t gdp_ch = size_t(lh_gdp) * (4 * kGdpKey + 3 * kGdpVal);
    const size_t gdp_qkvg_n = gdp_ch + size_t(lh_gdp) * kGdpVal;
    const size_t gdp_ab_np = ((4 * lh_gdp + 15) / 16) * 16;
    const size_t gdp_gram_n = size_t((batch_ + 3) / 4) * lh_gdp * (12 + 4) * 12;

    const bool pair_dir = (C_ == 4 && fab_->pair_direct_peer());
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.rank = c;
      S.C = C_;
      S.ctx = ctx_;
      S.num_slots = num_slots_;
      S.dsa_tile = dsa_tile_;
      S.batch = batch_;
      S.vpc = vpc_;
      S.max_head_rows = max_head_rows_;
      S.kv_mode = kv_mode_;
      S.dense_a8 = dense_a8;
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

      S.pos_d = S.alloc<int32_t>(4);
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
      S.exp_bins = S.alloc<int>(1 + size_t(batch_) * kRoutes * 16);
      S.exp_hid = S.alloc<bf16>(size_t(batch_) * kRoutes * kExpHidden);
      S.exp_val = S.alloc<float>(size_t(batch_) * kRoutes * kLatent);

      S.gdp_qkvg = S.alloc<float>(size_t(batch_) * gdp_qkvg_n);
      S.gdp_ab = S.alloc<float>(size_t(batch_) * gdp_ab_np);
      S.gdp_cout = S.alloc<float>(size_t(batch_) * gdp_ch);
      S.gdp_decay = S.alloc<float>(size_t(batch_) * lh_gdp);
      S.gdp_beta = S.alloc<float>(size_t(batch_) * lh_gdp * kGdpUpdates);
      S.gdp_gram = S.alloc<float>(gdp_gram_n);
      S.gdp_res = S.alloc<float>(size_t(batch_) * lh_gdp * kGdpVal);
      S.gdp_res_bf16 = S.alloc<bf16>(size_t(batch_) * lh_gdp * kGdpVal);

      S.dsa_q = S.alloc<float>(size_t(batch_) * lh_dsa * kDsaDim);
      S.dsa_k = S.alloc<float>(size_t(batch_) * kDsaDim);
      S.dsa_v = S.alloc<float>(size_t(batch_) * kDsaDim);
      S.dsa_res_bf16 = S.alloc<bf16>(size_t(batch_) * lh_dsa * kDsaDim);
      S.dsa_partials = S.alloc<float>(size_t(dsa_tile_) * lh_dsa * (kDsaTop / kDsaSeg) * kDsaPartial);
      S.dsa_idx_k = S.alloc<float>(size_t(batch_) * kIdxDim);
      S.dsa_norm_bf16 = S.alloc<bf16>(size_t(batch_) * kDim);
      S.dsa_idx_q = S.alloc<float>(size_t(batch_) * kIdxHeads * kIdxDim);
      S.dsa_hw = S.alloc<float>(size_t(batch_) * kIdxHeads);
      S.dsa_ranks = S.alloc<uint32_t>(size_t(dsa_tile_) * ctx_);
      S.dsa_sel = S.alloc<int32_t>(size_t(dsa_tile_) * (kDsaTop + 1));

      S.head_x_f32 = S.alloc<float>(size_t(max_head_rows_) * kDim);
      S.head_x_bf16 = S.alloc<bf16>(size_t(max_head_rows_) * kDim);
      S.logits_d = S.alloc<float>(size_t(max_head_rows_) * vpc_);
      S.pick_scratch = S.alloc<int>(size_t(max_head_rows_) * (vpc_ / 256));
      S.winners_d = S.alloc<Winner>(static_cast<size_t>(max_head_rows_));
    }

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

    if (is_pack_)
      load_pack_weights(cfg.dir, use_int8, use_int8_full);
    else
      load_gguf_weights(cfg.dir, use_int8, use_int8_full, router_gemm);

    int n_dsa = 0, n_gdp = 0;
    for (int i = 0; i < 40; ++i) { if (cs_[0].blocks[static_cast<size_t>(i)].is_dsa) ++n_dsa; else ++n_gdp; }
    ensure(n_dsa == 8 && n_gdp == 32, "expected exactly 8 DSA and 32 GDP blocks");
    ensure(emb_table_ != nullptr, "missing token_embd.weight");
    emb_host_.resize(size_t(batch_) * kDim);

    cap_tap_of_.fill(-1);
    for (int j = 0; j < 5; ++j)
      cap_tap_of_[static_cast<size_t>(kDefaultTapLayers[static_cast<size_t>(j)])] = j;
    dflash_feat_of_.fill(-1);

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
      dop.prefill_rows = batch_;
      dop.ctx_defer = cfg.dflash_defer;
      dop.conf_cut = cfg.dflash_cut;
      dop.tree = 0; // clean chain drafting across 32 GDP recurrent layers
      dop.wide = 1; // enables block_size up to 16 (draft depth 1..15)
      dop.tree_noise = arch::tree_noise_of(cfg.dflash_tree_noise);
      dop.profile = (std::getenv("XEN_DFLASH_PROF") != nullptr);

      arch::DFlashTarget tg;
      tg.hidden = kDim;
      tg.layers = 40;
      tg.vocab = kVocab;
      tg.eos = {2};
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        tg.embed.push_back(emb_pinned_);
        arch::LmMat lm;
        lm.d = kernels::DenseWeights{S.lm_head.data, S.lm_head.scale,
                                     S.lm_head.i8 ? kernels::DenseKind::i8 : kernels::DenseKind::bf16,
                                     S.lm_head.np, S.lm_head.k};
        lm.n = S.lm_head.np;
        lm.k = S.lm_head.k;
        tg.lm.push_back(std::move(lm));
      }

      dflash_ = std::make_unique<arch::DFlash>(*fab_, cfg.dflash_dir, cfg.dir, tg, ctx_, dop);
      if (C_ == 2) {
        if (wire_i8_) dflash_->set_wire_i8(true);
        else if (wire_bf16_) dflash_->set_wire_bf16(true);
      } else if (C_ == 4 && wire_bf16_) {
        dflash_->set_wire_bf16(true);
      }
      int nf = 0;
      for (int l = 0; l < 40; ++l) {
        dflash_feat_of_[static_cast<size_t>(l)] = dflash_->feature_of(l);
        if (dflash_feat_of_[static_cast<size_t>(l)] >= 0) ++nf;
      }
      ensure(nf == static_cast<int>(dflash_->config().target_layers.size()) && nf > 0,
             "DBlaze-2 drafter target_layer_ids failed to map onto NemoChonk blocks 0..39");
      const int max_d = dflash_->max_depth();
      dflash_depth_ = (cfg.dflash_depth > 0) ? std::min(cfg.dflash_depth, max_d) : max_d;

      // Allocate DFlash prefill_ctx scratch & PairRowsWire mailboxes
      const int df_hkv_local = dflash_->config().kv_heads / C_;
      const bool pair_dir_df = (C_ == 4 && fab_->pair_direct_peer());
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        S.df_ykv = S.alloc<float>(size_t(batch_) * 2 * size_t(df_hkv_local) * 128);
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
                   "NemoChonk TP%d DBlaze-2 drafter ready: dir=%s layers=%d block=%d depth=%d taps=%d dense_bytes=%d "
                   "cut=%.3f card0_mib=%.1f\n",
                   C_, cfg.dflash_dir.c_str(), dflash_->config().layers, dflash_->config().block, dflash_depth_, nf,
                   dop.dense_bytes, dop.conf_cut, double(dflash_->card_bytes(0)) / (1024.0 * 1024.0));
    } else if (!cfg.mtp.empty()) {
      load_mtp_sidecar(cfg.mtp, use_int8, use_int8_full);
      set_depth(cfg.mtp_depth > 0 ? cfg.mtp_depth : 3);
    } else if (copy_lookup_) {
      ensure_verify_tapes(4);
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
    std::fprintf(stderr,
                 "NemoChonk TP%d/EP%d v1.4.2-rc2 ready: format=%s experts=%s(proj:mxfp4=%d,iq3s=%d,iq2s=%d,iq2xxs=%d,i4=%d) "
                 "kv=%s ctx=%d slots=%d mtp=%d(depth=%d) copy=%d gpusample=%d graphs=%d router_bf16=%d wire=%s\n",
                 C_, C_, fmt_str, exp_str.c_str(), mxfp4_tensors_.load(), iq3s_tensors_.load(), iq2s_tensors_.load(),
                 iq2xxs_tensors_.load(), i4_tensors_.load(),
                 kv_str, ctx_, num_slots_, has_mtp_ ? 1 : 0, depth_, copy_lookup_ ? 1 : 0, gpu_sample_on_ ? 1 : 0,
                 graphs_on_ ? 1 : 0, router_bf16_ ? 1 : 0, wire_str);
  }

  ~TpModel() override {
    if (vision_q_) { vision_q_->wait(); vision_q_.reset(); }
    graphs_.clear();
    dflash_.reset();
    cands_.reset();
    gpu_sampler_.free_all();
    for (auto &S : cs_)
      S.free_all();
  }

  // ---------- TpStepModel extensions ----------
  void set_vision_store(const arch::nemochonk::PixtralVisionStore *store) override { vision_store_ = store; }
  sycl::queue *card0_queue() override {
    if (!vision_q_) {
      const auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
      ensure(!devs.empty(), "no GPU device for vision");
      vision_q_ = std::make_unique<sycl::queue>(devs[0], sycl::property::queue::in_order{});
    }
    return vision_q_.get();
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
    return std::max({num_slots_, has_mtp_ && depth_ ? 4 : 1, dflash_ ? (1 + dflash_depth_) : 1,
                     cap_on_ ? 16 : 1, copy_lookup_ ? copy_max_rows_ : 1});
  }
  int lookup_seg_rows_max() const override { return copy_lookup_ ? copy_max_rows_ : 0; }
  int draft_depth(int sequences) const override {
    if (sequences != 1) return 0;
    if (dflash_) return dflash_depth_;
    return has_mtp_ ? depth_ : 0;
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
  void kv_release(int slot) override {
    if (slot >= 0 && slot < num_slots_)
      slot_pos_[static_cast<size_t>(slot)] = 0;
  }

  // ---------- Slot lifecycle & prefill ----------
  void begin(int slot) override {
    ensure(slot >= 0 && slot < num_slots_, "invalid slot");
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
      verify_used_host_tape_ = false;
    }
    if (pending_slot_ == slot) {
      pending_slot_ = -1;
      pending_row_ = -1;
    }
    logits_ready_ = false;
  }

  void prefill(int slot, const int32_t *tokens, int n, int32_t) override {
    ensure(slot >= 0 && slot < num_slots_ && n > 0 && n <= ctx_ - slot_pos_[static_cast<size_t>(slot)],
           "invalid prefill range");
    ensure(!cap_on_ || n <= batch_, "prefill under capture_enable requires n <= capture_chunk()");
    logits_ready_ = false;
    const int p_start = slot_pos_[static_cast<size_t>(slot)];
    for (int off = 0; off < n; off += batch_) {
      const int m = std::min(batch_, n - off);
      stage_tokens_host(tokens + off, m);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        S.q->memcpy(S.emb_d, emb_host_.data(), size_t(m) * kDim * sizeof(uint16_t));
        k_unpack_emb(*S.q, S.emb_d, S.streams, m);
      }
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
    }

    // Fast path: single active slot, no MTP/DBlaze/capture -> per-slot keyed full-model SYCL step graph!
    if (n_seqs == 1 && !has_mtp_ && !dflash_ && !cap_on_) {
      const int s0 = slots[0];
      stage_tokens_host(tokens, 1);
      const int32_t cur_pos = slot_pos_[static_cast<size_t>(s0)];
      const int sparse = cur_pos >= kDsaTop ? 1 : 0;
      const int bucket = idx_bucket_for(cur_pos, ctx_);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        S.q->memcpy(S.emb_d, emb_host_.data(), kDim * sizeof(uint16_t));
        S.q->fill(S.pos_d, cur_pos, 1);
      }
      bool replayed = false;
      if (graphs_on_) {
        const GraphKey gkey{s0, 1, sparse, bucket, parity_ & 1u};
        auto git = graphs_.find(gkey);
        if (git == graphs_.end()) {
          namespace sx = sycl::ext::oneapi::experimental;
          const uint32_t par0 = parity_;
          std::vector<sx::command_graph<sx::graph_state::modifiable>> gs;
          for (int c = 0; c < C_; ++c)
            gs.emplace_back(cs_[static_cast<size_t>(c)].q->get_context(), cs_[static_cast<size_t>(c)].q->get_device());
          bool ok = false;
          try {
            for (int c = 0; c < C_; ++c)
              gs[static_cast<size_t>(c)].begin_recording(*cs_[static_cast<size_t>(c)].q);
            run_all_blocks_core(s0, cur_pos, 1, false, true, bucket, true, -1, false, nullptr);
            for (int c = 0; c < C_; ++c)
              gs[static_cast<size_t>(c)].end_recording();
            GraphEntry ent;
            ent.par_delta = parity_ - par0;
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
              std::fprintf(stderr, "NemoChonk TP%d v1.4.2-rc2: SYCL step graph recorded (slot=%d sparse=%d bucket=%d)\n",
                           C_, s0, sparse, bucket);
            }
          } catch (const std::exception &ex) {
            for (int c = 0; c < C_; ++c) {
              try { gs[static_cast<size_t>(c)].end_recording(); } catch (...) {}
            }
            parity_ = par0;
            graphs_on_ = false;
            std::fprintf(stderr, "NemoChonk TP%d: SYCL step graph unavailable (%s), running eager\n", C_, ex.what());
          }
          if (ok) {
            for (int c = 0; c < C_; ++c)
              cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec[static_cast<size_t>(c)]);
            parity_ += git->second.par_delta;
            replayed = true;
          }
        } else {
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
      return;
    }

    // Batched multi-slot (or MTP-enabled single-slot) decode
    stage_tokens_host(tokens, n_seqs);
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.q->memcpy(S.emb_d, emb_host_.data(), size_t(n_seqs) * kDim * sizeof(uint16_t));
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
      std::vector<arch::DFlash::Seg> dsegs;
      if (dflash_) dsegs.reserve(static_cast<size_t>(n_seqs));
      for (int r = 0; r < n_seqs; ++r) {
        smap.slot[r] = slots[static_cast<size_t>(r)];
        smap.pos[r] = slot_pos_[static_cast<size_t>(smap.slot[r])];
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
  }

  // ---------- Speculative Decoding (Native 3-Step MTP + Lossless Copy Lookup) ----------
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override {
    ensure(slot >= 0 && slot < num_slots_ && sequences >= 1, "invalid first_drafts");
    if (sequences != 1 || depth <= 0)
      return {};
    if (dflash_) {
      const int avail = std::max(0, ctx_ - slot_pos_[static_cast<size_t>(slot)] - 1);
      const int d = std::min({depth, dflash_depth_, avail});
      if (d <= 0) return {};
      auto res = dflash_->pass({arch::DFlash::Seg{slot, 0, slot_pos_[static_cast<size_t>(slot)], first}}, 0, 1 + d, 0, 1);
      dflash_ms_total_ += dflash_->draft_ms();
      ++dflash_passes_;
      draft_time_ += dflash_->draft_ms() * 1e-3;
      if (res.empty()) return {};
      if (static_cast<int>(res[0].size()) > d) res[0].resize(static_cast<size_t>(d));
      return std::move(res[0]);
    }
    if (!has_mtp_ || !depth_)
      return {};
    return mtp_propose(slot, first, std::min(depth, depth_));
  }

  void verify(const std::vector<SpecSeg> &segments) override {
    ensure(!segments.empty() && (depth_ > 0 || dflash_ || copy_lookup_ || cap_on_) && !verifying_,
           "invalid verify state");
    if (segments.size() > 1) {
      const int n_seqs = static_cast<int>(segments.size());
      ensure(n_seqs <= num_slots_ && n_seqs <= 8, "too many verify segments");
      uint32_t seen_slots = 0;
      std::vector<int> slots_v(static_cast<size_t>(n_seqs));
      std::vector<int32_t> toks_v(static_cast<size_t>(n_seqs));
      TpSlotMap smap{};
      smap.count = n_seqs;
      for (int r = 0; r < n_seqs; ++r) {
        const auto &s = segments[static_cast<size_t>(r)];
        ensure(s.slot >= 0 && s.slot < num_slots_ && !s.parent && s.tokens && s.rows == 1,
               "multi-slot verify requires 1-row segments");
        ensure(!(seen_slots & (1u << s.slot)), "duplicate slot in multi-slot verify");
        seen_slots |= (1u << s.slot);
        const int p0 = slot_pos_[static_cast<size_t>(s.slot)];
        ensure(p0 > 0 && p0 < ctx_, "invalid multi-slot verify range");
        slots_v[static_cast<size_t>(r)] = s.slot;
        toks_v[static_cast<size_t>(r)] = s.tokens[0];
        smap.slot[r] = s.slot;
        smap.pos[r] = p0;
      }
      stage_tokens_host(toks_v.data(), n_seqs);
      for (int c = 0; c < C_; ++c) {
        auto &S = cs_[static_cast<size_t>(c)];
        S.q->memcpy(S.emb_d, emb_host_.data(), size_t(n_seqs) * kDim * sizeof(uint16_t));
        k_unpack_emb(*S.q, S.emb_d, S.streams, n_seqs);
      }
      run_all_blocks_core(0, 0, n_seqs, false, false, 0, true, -1, false, &smap);
      if (cap_on_) cap_rows_ = n_seqs;
      verify_slots_ = std::move(slots_v);
      verify_inputs_ = std::move(toks_v);
      verify_multi_ = true;
      verifying_ = n_seqs;
      verify_used_host_tape_ = false;
      last_rows_ = n_seqs;
      logits_ready_ = true;
      return;
    }
    const auto &s = segments.front();
    ensure(s.slot >= 0 && s.slot < num_slots_ && !s.parent && s.tokens && s.rows >= 1, "invalid verify segment");
    const int p0 = slot_pos_[static_cast<size_t>(s.slot)];
    ensure(p0 >= (cap_on_ ? 0 : 1) && s.rows <= ctx_ - p0 && s.rows <= max_head_rows_, "invalid verify range");

    verify_multi_ = false;
    verify_slots_.clear();
    verify_slot_ = s.slot;
    verifying_ = s.rows;
    verify_inputs_.assign(s.tokens, s.tokens + s.rows);
    verify_used_host_tape_ = (s.rows > verify_tape_rows_);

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

    stage_tokens_host(s.tokens, s.rows);
    const bool boundary = (p0 < kDsaTop && p0 + s.rows > kDsaTop);
    const bool try_graph = graphs_on_ && !verify_used_host_tape_ && !boundary;
    const int32_t cur_pos = static_cast<int32_t>(p0);
    const int sparse = (p0 >= kDsaTop) ? 1 : 0;
    const int bucket = sparse ? idx_bucket_for(p0 + s.rows - 1, ctx_) : 0;
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      S.q->memcpy(S.emb_d, emb_host_.data(), size_t(s.rows) * kDim * sizeof(uint16_t));
      if (try_graph)
        S.q->fill(S.pos_d, cur_pos, 1);
    }
    bool replayed = false;
    if (try_graph) {
      // Negative rows key distinguishes verify-tape graphs from plain decode graphs
      const GraphKey gkey{s.slot, -s.rows, sparse, bucket, parity_ & 1u};
      auto git = graphs_.find(gkey);
      if (git == graphs_.end()) {
        namespace sx = sycl::ext::oneapi::experimental;
        const uint32_t par0 = parity_;
        std::vector<sx::command_graph<sx::graph_state::modifiable>> gs;
        for (int c = 0; c < C_; ++c)
          gs.emplace_back(cs_[static_cast<size_t>(c)].q->get_context(), cs_[static_cast<size_t>(c)].q->get_device());
        bool ok = false;
        try {
          for (int c = 0; c < C_; ++c)
            gs[static_cast<size_t>(c)].begin_recording(*cs_[static_cast<size_t>(c)].q);
          run_all_blocks_core(s.slot, p0, s.rows, /*prefill=*/false, /*graph_mode=*/true, bucket, /*run_head=*/true, -1,
                              /*gdp_verify_tape=*/true, nullptr);
          for (int c = 0; c < C_; ++c)
            gs[static_cast<size_t>(c)].end_recording();
          GraphEntry ent;
          ent.par_delta = parity_ - par0;
          for (int c = 0; c < C_; ++c)
            ent.exec.push_back(gs[static_cast<size_t>(c)].finalize());
          parity_ = par0;
          if (graphs_.size() >= 128) {
            for (int c = 0; c < C_; ++c) cs_[static_cast<size_t>(c)].q->wait();
            graphs_.clear();
          }
          git = graphs_.emplace(gkey, std::move(ent)).first;
          ok = true;
          std::fprintf(stderr, "NemoChonk TP%d v1.4.2-rc2: verify SYCL graph recorded (slot=%d rows=%d sparse=%d bucket=%d)\n",
                       C_, s.slot, s.rows, sparse, bucket);
        } catch (const std::exception &ex) {
          for (int c = 0; c < C_; ++c) {
            try { gs[static_cast<size_t>(c)].end_recording(); } catch (...) {}
          }
          parity_ = par0;
          graphs_on_ = false;
          std::fprintf(stderr, "NemoChonk TP%d: MTP verify graph unavailable (%s), running eager\n", C_, ex.what());
        }
        if (ok) {
          for (int c = 0; c < C_; ++c)
            cs_[static_cast<size_t>(c)].q->ext_oneapi_graph(git->second.exec[static_cast<size_t>(c)]);
          parity_ += git->second.par_delta;
          replayed = true;
        }
      } else {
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
      run_all_blocks_core(s.slot, p0, s.rows, /*prefill=*/false, /*graph_mode=*/false, 0, /*run_head=*/true, -1,
                          /*gdp_verify_tape=*/!verify_used_host_tape_, nullptr);
    }
    if (cap_on_) cap_rows_ = s.rows;
    last_rows_ = s.rows;
    logits_ready_ = true;
  }

  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &accepted) override {
    if (verify_multi_) {
      const int n_seqs = static_cast<int>(verify_slots_.size());
      ensure(static_cast<int>(accepted.size()) == n_seqs && verifying_ == n_seqs, "invalid multi-slot accept");
      const int max_d = active_draft_depth();
      for (int k = 0; k < n_seqs; ++k) {
        const auto &a = accepted[static_cast<size_t>(k)];
        ensure(!a.path && a.next && a.n == 1 && a.depth >= 0 && a.depth <= max_d, "invalid multi-slot accept item");
      }
      if (dflash_) {
        std::vector<arch::DFlash::Seg> dsegs;
        dsegs.reserve(static_cast<size_t>(n_seqs));
        for (int k = 0; k < n_seqs; ++k) {
          const int sl = verify_slots_[static_cast<size_t>(k)];
          const int p0 = slot_pos_[static_cast<size_t>(sl)];
          dsegs.push_back(arch::DFlash::Seg{sl, p0, p0 + 1, accepted[static_cast<size_t>(k)].next[0]});
        }
        dflash_->pass(dsegs, 1, 0, 0, n_seqs);
      }
      if (has_mtp_ && depth_ > 0) {
        for (int k = 0; k < n_seqs; ++k) {
          const int sl = verify_slots_[static_cast<size_t>(k)];
          mtp_prime_row(sl, slot_pos_[static_cast<size_t>(sl)], verify_inputs_[static_cast<size_t>(k)], k);
        }
      }
      const std::vector<int> slots_done = verify_slots_;
      for (int k = 0; k < n_seqs; ++k)
        slot_pos_[static_cast<size_t>(slots_done[static_cast<size_t>(k)])] += 1;
      verifying_ = 0;
      verify_multi_ = false;
      verify_slots_.clear();
      verify_used_host_tape_ = false;
      logits_ready_ = false;
      std::vector<std::vector<int32_t>> out(static_cast<size_t>(n_seqs));
      for (int k = 0; k < n_seqs; ++k) {
        const auto &a = accepted[static_cast<size_t>(k)];
        if (a.depth <= 0) continue;
        const int sl = slots_done[static_cast<size_t>(k)];
        if (dflash_) {
          const int avail = std::max(0, ctx_ - slot_pos_[static_cast<size_t>(sl)] - 1);
          const int d = std::min({a.depth, dflash_depth_, avail});
          if (d > 0) {
            auto res = dflash_->pass({arch::DFlash::Seg{sl, 0, slot_pos_[static_cast<size_t>(sl)], a.next[0]}},
                                     0, 1 + d, 0, 1);
            dflash_ms_total_ += dflash_->draft_ms();
            ++dflash_passes_;
            draft_time_ += dflash_->draft_ms() * 1e-3;
            if (!res.empty()) {
              if (static_cast<int>(res[0].size()) > d) res[0].resize(static_cast<size_t>(d));
              out[static_cast<size_t>(k)] = std::move(res[0]);
            }
          }
        } else if (has_mtp_ && depth_ > 0) {
          out[static_cast<size_t>(k)] = mtp_propose(sl, a.next[0], std::min(a.depth, depth_));
        }
      }
      return out;
    }
    ensure(accepted.size() == 1 && verifying_ > 0, "no verify pending");
    const auto &a = accepted.front();
    const int slot = verify_slot_;
    const int p0 = slot_pos_[static_cast<size_t>(slot)];
    const int max_d = active_draft_depth();
    ensure(!a.path && a.next && a.n >= 1 && a.n <= verifying_ && a.depth >= 0 && a.depth <= max_d, "invalid accept");
    ensure(std::equal(a.next, a.next + a.n - 1, verify_inputs_.begin() + 1), "non-prefix acceptance");

    if (a.n < verifying_) {
      const size_t hsz = gdp_hist_floats_per_card(), ssz = gdp_state_floats_per_card();
      if (verify_used_host_tape_) {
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
        stage_tokens_host(verify_inputs_.data(), a.n);
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          S.q->memcpy(S.emb_d, emb_host_.data(), size_t(a.n) * kDim * sizeof(uint16_t));
          k_unpack_emb(*S.q, S.emb_d, S.streams, a.n);
        }
        run_all_blocks_core(slot, p0, a.n, false, false, 0, false, -1, false, nullptr);
      } else {
        // O(1) device-to-device copy from verify tape[a.n - 1] (zero recompute, bit-exact!)
        for (int c = 0; c < C_; ++c) {
          auto &S = cs_[static_cast<size_t>(c)];
          for (int i = 0; i < 40; ++i) {
            auto &b = S.blocks[static_cast<size_t>(i)];
            if (b.is_dsa) continue;
            S.q->memcpy(b.gdp_history + size_t(slot) * hsz, b.gdp_hist_tape + size_t(a.n - 1) * hsz, hsz * sizeof(float));
            S.q->memcpy(b.gdp_state + size_t(slot) * ssz, b.gdp_state_tape + size_t(a.n - 1) * ssz, ssz * sizeof(float));
          }
        }
      }
    }
    if (has_mtp_ && depth_ > 0)
      mtp_prime(slot, p0, verify_inputs_.data(), a.n);
    slot_pos_[static_cast<size_t>(slot)] = p0 + a.n;
    verifying_ = 0;
    verify_used_host_tape_ = false;
    logits_ready_ = false;
    if (dflash_) {
      const int avail = std::max(0, ctx_ - (p0 + a.n) - 1);
      const int d = (a.depth > 0) ? std::min({a.depth, dflash_depth_, avail}) : 0;
      const int block_rows = (d >= 1) ? (1 + d) : 0;
      ensure(a.n <= 16 && block_rows <= 16, "dflash pass row budget exceeded");
      auto res = dflash_->pass({arch::DFlash::Seg{slot, p0, p0 + a.n, a.next[a.n - 1]}}, a.n, block_rows, 0, 1);
      dflash_ms_total_ += dflash_->draft_ms();
      ++dflash_passes_;
      draft_time_ += dflash_->draft_ms() * 1e-3;
      if (block_rows == 0 || res.empty()) return {{}};
      if (static_cast<int>(res[0].size()) > d) res[0].resize(static_cast<size_t>(d));
      return {std::move(res[0])};
    }
    if (has_mtp_ && depth_ > 0 && a.depth > 0)
      return {mtp_propose(slot, a.next[a.n - 1], std::min(a.depth, depth_))};
    return {{}};
  }

  // ---------- Picks, Logits, HeadCands, On-Device GPU Sampling ----------
  void picks(int rows, int32_t *out) override {
    ensure(logits_ready_ && rows >= 1 && rows <= last_rows_, "picks without logits");
    merge_picks(rows, out);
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
    std::array<int32_t, GpuSampler::kMaxRows> gpicks{};
    std::array<float, GpuSampler::kMaxRows> rmax{};
    merge_picks_with_max(rows, gpicks.data(), rmax.data());
    std::vector<const float *> lptrs(static_cast<size_t>(C_));
    for (int c = 0; c < C_; ++c)
      lptrs[static_cast<size_t>(c)] = cs_[static_cast<size_t>(c)].logits_d;
    return gpu_sampler_.sample(lptrs, vpc_, rows, reqs, rmax.data(), gpicks.data(), out);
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
    draft_time_ = 0.0;
    pending_slot_ = -1;
    pending_row_ = -1;
    logits_ready_ = false;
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
      // Save 8 DSA KV layers from Card 0 (KV is replicated across cards)
      const size_t kv_tot = 8 * size_t(pos) * kv_bytes_per_layer_per_tok();
      sn.dsa_kv.resize(kv_tot);
      size_t off = 0;
      for (int i = 0; i < 40; ++i) {
        const auto &b = cs_[0].blocks[static_cast<size_t>(i)];
        if (b.is_dsa)
          dsa_kv_read_block(b, *cs_[0].q, slot, pos, sn.dsa_kv, off);
      }
      ensure(off == kv_tot, "snap_save kv size mismatch");
      if (has_mtp_) {
        sn.mtp_hist.resize(kDim);
        cs_[0].q->memcpy(sn.mtp_hist.data(), mtp_slot_hist(cs_[0], slot), kDim * sizeof(float));
        const int mtok = std::max(0, pos - 1);
        sn.mtp_kv.resize(size_t(mtok) * kv_bytes_per_layer_per_tok());
        size_t moff = 0;
        if (mtok > 0)
          dsa_kv_read_block(cs_[0].mtp_blk, *cs_[0].q, slot, mtok, sn.mtp_kv, moff);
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
      return id;
    }
    return -1;
  }

  void snap_restore(int slot, int id) override {
    ensure(slot >= 0 && slot < num_slots_ && id >= 0 && id < snap_capacity() && snaps_[static_cast<size_t>(id)].live,
           "invalid snap_restore");
    const auto &sn = snaps_[static_cast<size_t>(id)];
    if (dflash_ && static_cast<int>(sn.dflash_ring.size()) == C_)
      dflash_->settle(slot, 0);
    const size_t hsz = gdp_hist_floats_per_card(), ssz = gdp_state_floats_per_card();
    for (int c = 0; c < C_; ++c) {
      auto &S = cs_[static_cast<size_t>(c)];
      const float *src = sn.card_gdp[static_cast<size_t>(c)].data();
      size_t koff = 0;
      for (int i = 0; i < 40; ++i) {
        auto &b = S.blocks[static_cast<size_t>(i)];
        if (!b.is_dsa) {
          S.q->memcpy(b.gdp_history + size_t(slot) * hsz, src, hsz * sizeof(float));
          S.q->memcpy(b.gdp_state + size_t(slot) * ssz, src + hsz, ssz * sizeof(float));
          src += hsz + ssz;
        } else {
          dsa_kv_write_block(b, *S.q, slot, sn.pos, sn.dsa_kv.data(), koff);
        }
      }
      if (has_mtp_) {
        S.q->memcpy(mtp_slot_hist(S, slot), sn.mtp_hist.data(), kDim * sizeof(float));
        const int mtok = std::max(0, sn.pos - 1);
        size_t moff = 0;
        if (mtok > 0)
          dsa_kv_write_block(S.mtp_blk, *S.q, slot, mtok, sn.mtp_kv.data(), moff);
      }
      if (dflash_ && static_cast<int>(sn.dflash_ring.size()) == C_) {
        dflash_->ring_copy(c, *S.q, slot, const_cast<uint8_t *>(sn.dflash_ring[static_cast<size_t>(c)].data()), false);
      }
      S.q->wait_and_throw();
    }
    slot_pos_[static_cast<size_t>(slot)] = sn.pos;
    verifying_ = 0;
    verify_multi_ = false;
    verify_slots_.clear();
    verify_used_host_tape_ = false;
    pending_slot_ = -1;
    pending_row_ = -1;
    logits_ready_ = false;
  }

  void snap_fork(int dst, int src, int id) override {
    ensure(dst >= 0 && dst < num_slots_, "invalid snap_fork dst");
    if (id >= 0) {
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
    verifying_ = 0;
    verify_multi_ = false;
    verify_slots_.clear();
    verify_used_host_tape_ = false;
    pending_slot_ = -1;
    pending_row_ = -1;
    logits_ready_ = false;
  }

  void snap_free(int id) override {
    if (id >= 0 && id < snap_capacity()) {
      auto &sn = snaps_[static_cast<size_t>(id)];
      sn.live = false;
      sn.pos = 0;
      sn.card_gdp.clear();
      sn.dsa_kv.clear();
      sn.mtp_hist.clear();
      sn.mtp_kv.clear();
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
    // Records outlive the process, so the tag also names the pack: another pack's record must not match.
    uint64_t h = 0xCBF29CE484222325ull; // FNV-1a
    for (const unsigned char ch : model_dir_)
      h = (h ^ ch) * 0x100000001B3ull;
    spill_tag_ = h ^ (uint64_t(C_) << 12) ^ (uint64_t(kv_mode_) << 8) ^ (has_mtp_ ? 1ull : 0ull);
    if (!spill_ram_on_)
      spill_scan();
    spill_on_ = true;
    return true;
  }

  // Takes over the records an earlier run left in spill_dir_, oldest first so the newest is evicted last. A file of
  // another pack or layout, or one cut short, is left alone and never restored. The CRC is checked on restore.
  void spill_scan() {
    namespace fs = std::filesystem;
    std::vector<std::pair<fs::file_time_type, SpillEntry>> found;
    int skipped = 0;
    std::error_code ec;
    for (fs::directory_iterator it(spill_dir_, ec), end; !ec && it != end; it.increment(ec)) {
      const std::string name = it->path().filename().string();
      unsigned long long key = 0;
      if (std::sscanf(name.c_str(), "tp_spill_%llu.bin", &key) != 1 || key == 0 ||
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
    for (auto &[time, ent] : found) {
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
    verify_used_host_tape_ = false;
    pending_slot_ = -1;
    pending_row_ = -1;
    logits_ready_ = false;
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
      std::memcpy(buf.data() + off, sn.dsa_kv.data(), sn.dsa_kv.size());
      off += sn.dsa_kv.size();
      if (has_mtp_) {
        std::memcpy(buf.data() + off, sn.mtp_hist.data(), sn.mtp_hist.size() * sizeof(float));
        off += sn.mtp_hist.size() * sizeof(float);
        if (!sn.mtp_kv.empty()) {
          std::memcpy(buf.data() + off, sn.mtp_kv.data(), sn.mtp_kv.size());
          off += sn.mtp_kv.size();
        }
      }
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
  bool kv_restore(int slot, uint64_t key, int64_t tokens) override { return spill_read_slot(slot, key, tokens); }
  bool snap_restore_disk(int slot, uint64_t key) override { return spill_read_slot(slot, key, 0); }
};

} // namespace

std::unique_ptr<TpStepModel> make_tp_model(const TpConfig &cfg) {
  return std::make_unique<TpModel>(cfg);
}

} // namespace xenithium::nemochonk
