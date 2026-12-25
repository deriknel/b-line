// B-Line · Hy4.1-flash on-load dense-trunk quantization helpers (Q8_G32 / Q6_G32 / I4_G32 / NVFP4_G16 fake-quant).
// Pure C++ host header shared by weights.cpp and tests/hy41_host.cpp (bit-exact oracle verified!).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::arch::hy41 {

enum class DenseFmt : uint8_t {
  bf16 = 0,
  q8_g32 = 1,      // [N/16, K/32] * 512B int8 VNNI-2 + 32B BF16 scale (1.0625 B/param)
  i4_g32 = 2,      // [N/16, K/32] * 256B u4 SOA-16 + 32B BF16 scale (0.5625 B/param)
  q6_g32 = 3,      // [N/16, K/32] * (256B lo4 + 128B hi2) SOA-16 + 32B BF16 scale (0.8125 B/param)
  row_banded = 4,  // Zero-divergence tile-homogeneous row bands (up to 4 bands, each q8/i4/q6)
  k_banded = 5,    // Zero-divergence K-group bands (2 bands: [0..k_split_g) + [k_split_g..ng))
};

enum class Hy41DenseQuantMode : uint8_t {
  q8 = 0,    // All Q8_G32 (default baseline)
  q6 = 1,    // Pure Q6_G32 on all L1..41 non-locked dense trunk (zero 4-bit anywhere; L0/router/idx/lm_head Q8)
  a = 2,     // Plan A (Ultra-Safe): I4_G32 ONLY on routed_down/routed_up/eng_kv + Q6_G32 on attn & shared_* + Q8 locked
  b1 = 3,    // Plan B1 (Safe-First): I4_G32 clean (routed_dn/up, eng_kv, q_a, q_b) + Q6_G32 spiky + Q8 locked
  c = 4,     // Plan C (Outlier-Gated): I4_G32 if w_out <= 25.0 else Q6_G32 + Q8 locked
  d_fq = 5,  // Plan D KL-test: I4_G32 clean + NVFP4-g16 fake-quantized spiky (uploaded Q8) + Q8 locked
};

inline float dq_bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t dq_f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(f));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline Hy41DenseQuantMode parse_hy41_dense_quant_mode() {
  const char *e = std::getenv("XEN_HY41_DENSE_QUANT");
  if (!e || !*e) return Hy41DenseQuantMode::q8;
  const std::string_view sv(e);
  if (sv == "q6" || sv == "Q6") return Hy41DenseQuantMode::q6;
  if (sv == "a" || sv == "A") return Hy41DenseQuantMode::a;
  if (sv == "b1" || sv == "B1") return Hy41DenseQuantMode::b1;
  if (sv == "c" || sv == "C") return Hy41DenseQuantMode::c;
  if (sv == "d_fq" || sv == "D_FQ" || sv == "dfq") return Hy41DenseQuantMode::d_fq;
  return Hy41DenseQuantMode::q8;
}

// 0 = cached (L1C_L2C), 1 = uc (L1UC_L3UC), 2 = stuc (L1S_L3UC .st.uc, default!), 3 = cuc (L1C_L2UC / kPastL2)
inline int parse_hy41_dense_cache_mode() {
  const char *e = std::getenv("XEN_HY41_DENSE_CACHE");
  if (!e || !*e) return 2;  // default stuc (L1S_L3UC .st.uc, proven fastest in 3-way A/B), A/B via uc|stuc|cuc
  const std::string_view sv(e);
  if (sv == "uc" || sv == "UC" || sv == "1") return 1;
  if (sv == "stuc" || sv == "STUC" || sv == "2") return 2;
  if (sv == "cuc" || sv == "CUC" || sv == "3" || sv == "pastl2") return 3;
  if (sv == "cached" || sv == "0") return 0;
  return 2;
}

inline bool parse_hy41_dense_m1_fma() {
  const char *e = std::getenv("XEN_HY41_DENSE_M1_FMA");
  if (!e || !*e) return true;
  const std::string_view sv(e);
  return sv != "0" && sv != "off" && sv != "false";
}

inline const char *hy41_dense_quant_mode_label(Hy41DenseQuantMode m, bool use_dense_i8) {
  if (!use_dense_i8) return "BF16";
  switch (m) {
    case Hy41DenseQuantMode::q6:   return "Q6_G32+Q8";
    case Hy41DenseQuantMode::a:    return "MIX-A(I4moe+Q6+Q8)";
    case Hy41DenseQuantMode::b1:   return "MIX-B1(I4+Q6+Q8)";
    case Hy41DenseQuantMode::c:    return "MIX-C(I4+Q6-w25+Q8)";
    case Hy41DenseQuantMode::d_fq: return "MIX-D_FQ(I4+NVFP4fq+Q8)";
    case Hy41DenseQuantMode::q8:
    default:                       return "Q8_G32-VNNI-XMX";
  }
}

// Compute exact weight outlier ratio max(|W|) / rms(W) on a BF16 matrix.
inline float compute_bf16_w_outlier(const uint16_t *w, size_t n) {
  if (!w || n == 0) return 0.0f;
  double sum2 = 0.0;
  float amax = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    const float v = dq_bf16_to_f32(w[i]);
    const float av = std::fabs(v);
    if (av > amax) amax = av;
    sum2 += static_cast<double>(v) * static_cast<double>(v);
  }
  const double rms = std::sqrt(sum2 / static_cast<double>(n));
  return (rms > 1e-12) ? static_cast<float>(static_cast<double>(amax) / rms) : 0.0f;
}

// In-place exact NVFP4-g16 (E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6}, per-16-K BF16 scale amax/6.0) fake-quant.
inline void fake_quant_nvfp4_g16_bf16(std::vector<uint16_t> &w, int N, int K) {
  static constexpr float kFp4Lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  if (N <= 0 || K <= 0 || (K % 16) != 0) {
    throw std::invalid_argument("fake_quant_nvfp4_g16_bf16: requires N>0 && K>0 && K%16==0");
  }
  const int ng = K / 16;
  for (int r = 0; r < N; ++r) {
    uint16_t *row = w.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
    for (int g = 0; g < ng; ++g) {
      uint16_t *grp = row + static_cast<size_t>(g) * 16u;
      float vals[16];
      float am = 0.0f;
      for (int i = 0; i < 16; ++i) {
        vals[i] = dq_bf16_to_f32(grp[i]);
        const float a = std::fabs(vals[i]);
        if (a > am) am = a;
      }
      if (am <= 1e-12f) continue;
      const uint16_t sb = dq_f32_to_bf16_rne(am / 6.0f);
      const float sc = dq_bf16_to_f32(sb);
      if (sc <= 1e-12f) continue;
      const float inv = 1.0f / sc;
      for (int i = 0; i < 16; ++i) {
        const float u = vals[i] * inv;
        const float au = std::fabs(u);
        int idx = 0;
        if (au >= 0.25f) ++idx;
        if (au >= 0.75f) ++idx;
        if (au >= 1.25f) ++idx;
        if (au >= 1.75f) ++idx;
        if (au >= 2.50f) ++idx;
        if (au >= 3.50f) ++idx;
        if (au >= 5.00f) ++idx;
        const float qv = (u < 0.0f ? -kFp4Lut[idx] : kFp4Lut[idx]) * sc;
        grp[i] = dq_f32_to_bf16_rne(qv);
      }
    }
  }
}

// Pack BF16 [N, K] into Q8_G32 VNNI-2: [N/16, K/32] * 512B int8 + 16 BF16 scales.
inline void pack_dense_q8_g32_vnni(const uint16_t *src, int N, int K,
                                   std::vector<int8_t> &q8_out, std::vector<uint16_t> &sc_out) {
  if (!src || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 32) != 0) {
    throw std::invalid_argument("pack_dense_q8_g32_vnni: requires non-null src, N%16==0, K%32==0");
  }
  const int ntiles = N / 16;
  const int ng = K / 32;
  q8_out.resize(static_cast<size_t>(ntiles) * static_cast<size_t>(ng) * 512u);
  sc_out.resize(static_cast<size_t>(ntiles) * static_cast<size_t>(ng) * 16u);
  for (int t = 0; t < ntiles; ++t) {
    for (int g = 0; g < ng; ++g) {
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
          const float fv = dq_bf16_to_f32(sg[i]);
          vals[i] = fv;
          const float af = std::fabs(fv);
          if (af > am) am = af;
        }
        const float sv = (am > 1e-12f) ? (am / 127.0f) : 1.0f;
        const uint16_t sb = dq_f32_to_bf16_rne(sv);
        sdst[lane] = sb;
        const float inv = (am > 1e-12f) ? (1.0f / dq_bf16_to_f32(sb)) : 0.0f;
        int8_t q[32];
        for (int i = 0; i < 32; ++i) {
          int iv = static_cast<int>(std::lrintf(vals[i] * inv));
          iv = std::clamp(iv, -127, 127);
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
}

// Pack BF16 [N, K] into I4_G32 SOA-16: [N/16, K/32] * 64 u32 (256B, 4x16 u32) + 16 BF16 scales (32B) = 288 B/blk.
inline void pack_dense_i4_g32_soa16(const uint16_t *src, int N, int K,
                                    std::vector<uint32_t> &w_lo, std::vector<uint16_t> &w_sc) {
  if (!src || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 32) != 0) {
    throw std::invalid_argument("pack_dense_i4_g32_soa16: requires non-null src, N%16==0, K%32==0");
  }
  const int ntiles = N / 16;
  const int ng = K / 32;
  w_lo.assign(static_cast<size_t>(ntiles) * static_cast<size_t>(ng) * 64u, 0u);
  w_sc.assign(static_cast<size_t>(ntiles) * static_cast<size_t>(ng) * 16u, 0u);
  for (int t = 0; t < ntiles; ++t) {
    for (int g = 0; g < ng; ++g) {
      const size_t blk = static_cast<size_t>(t) * static_cast<size_t>(ng) + static_cast<size_t>(g);
      uint32_t *bdst = w_lo.data() + blk * 64u;
      uint16_t *sdst = w_sc.data() + blk * 16u;
      for (int lane = 0; lane < 16; ++lane) {
        const int r = t * 16 + lane;
        const uint16_t *sg = src + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(g) * 32u;
        float vals[32];
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) {
          const float fv = dq_bf16_to_f32(sg[i]);
          vals[i] = fv;
          const float af = std::fabs(fv);
          if (af > am) am = af;
        }
        const float sv = (am > 1e-12f) ? (am / 7.0f) : 1.0f;
        const uint16_t sb = dq_f32_to_bf16_rne(sv);
        sdst[lane] = sb;
        const float inv = (am > 1e-12f) ? (1.0f / dq_bf16_to_f32(sb)) : 0.0f;
        uint32_t pk[4] = {0u, 0u, 0u, 0u};
        for (int i = 0; i < 32; ++i) {
          int iv = static_cast<int>(std::lrintf(vals[i] * inv));
          iv = std::clamp(iv, -8, 7);
          const uint32_t u4 = static_cast<uint32_t>(iv + 8) & 0xFu;
          pk[i >> 3] |= (u4 << ((i & 7) * 4));
        }
        bdst[0 * 16 + lane] = pk[0];
        bdst[1 * 16 + lane] = pk[1];
        bdst[2 * 16 + lane] = pk[2];
        bdst[3 * 16 + lane] = pk[3];
      }
    }
  }
}

inline void dequant_dense_i4_g32_soa16(const uint32_t *w_lo, const uint16_t *w_sc, int N, int K,
                                       std::vector<float> &out) {
  if (!w_lo || !w_sc || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 32) != 0) {
    throw std::invalid_argument("dequant_dense_i4_g32_soa16: requires non-null buffers, N%16==0, K%32==0");
  }
  const int ntiles = N / 16;
  const int ng = K / 32;
  out.assign(static_cast<size_t>(N) * static_cast<size_t>(K), 0.0f);
  for (int t = 0; t < ntiles; ++t) {
    for (int g = 0; g < ng; ++g) {
      const size_t blk = static_cast<size_t>(t) * static_cast<size_t>(ng) + static_cast<size_t>(g);
      const uint32_t *bsrc = w_lo + blk * 64u;
      const uint16_t *ssrc = w_sc + blk * 16u;
      for (int lane = 0; lane < 16; ++lane) {
        const int r = t * 16 + lane;
        const float sc = dq_bf16_to_f32(ssrc[lane]);
        float *dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(g) * 32u;
        for (int q = 0; q < 4; ++q) {
          const uint32_t word = bsrc[q * 16 + lane];
          for (int j = 0; j < 8; ++j) {
            const int iv = static_cast<int>((word >> (j * 4)) & 0xFu) - 8;
            dst[q * 8 + j] = static_cast<float>(iv) * sc;
          }
        }
      }
    }
  }
}

// Pack BF16 [N, K] into Q6_G32 split-plane SOA-16:
//   w_lo: [N/16, K/32] * 64 u32 (256B, low 4 bits of u6 = q + 32, q in [-32, 31])
//   w_hi: [N/16, K/32] * 32 u32 (128B: [0..15] = k=0..15 2-bit hi, [16..31] = k=16..31 2-bit hi)
//   w_sc: [N/16, K/32] * 16 BF16 (32B)
// Total = 416 B / 512 weights = 0.8125 B/param (100% 32B/64B-aligned!).
inline void pack_dense_q6_g32_soa16(const uint16_t *src, int N, int K,
                                    std::vector<uint32_t> &w_lo, std::vector<uint32_t> &w_hi,
                                    std::vector<uint16_t> &w_sc) {
  if (!src || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 32) != 0) {
    throw std::invalid_argument("pack_dense_q6_g32_soa16: requires non-null src, N%16==0, K%32==0");
  }
  const int ntiles = N / 16;
  const int ng = K / 32;
  w_lo.assign(static_cast<size_t>(ntiles) * static_cast<size_t>(ng) * 64u, 0u);
  w_hi.assign(static_cast<size_t>(ntiles) * static_cast<size_t>(ng) * 32u, 0u);
  w_sc.assign(static_cast<size_t>(ntiles) * static_cast<size_t>(ng) * 16u, 0u);
  for (int t = 0; t < ntiles; ++t) {
    for (int g = 0; g < ng; ++g) {
      const size_t blk = static_cast<size_t>(t) * static_cast<size_t>(ng) + static_cast<size_t>(g);
      uint32_t *ldst = w_lo.data() + blk * 64u;
      uint32_t *hdst = w_hi.data() + blk * 32u;
      uint16_t *sdst = w_sc.data() + blk * 16u;
      for (int lane = 0; lane < 16; ++lane) {
        const int r = t * 16 + lane;
        const uint16_t *sg = src + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(g) * 32u;
        float vals[32];
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) {
          const float fv = dq_bf16_to_f32(sg[i]);
          vals[i] = fv;
          const float af = std::fabs(fv);
          if (af > am) am = af;
        }
        const float sv = (am > 1e-12f) ? (am / 31.0f) : 1.0f;
        const uint16_t sb = dq_f32_to_bf16_rne(sv);
        sdst[lane] = sb;
        const float inv = (am > 1e-12f) ? (1.0f / dq_bf16_to_f32(sb)) : 0.0f;
        uint32_t pk_lo[4] = {0u, 0u, 0u, 0u};
        uint32_t pk_hi[2] = {0u, 0u};
        for (int i = 0; i < 32; ++i) {
          int iv = static_cast<int>(std::lrintf(vals[i] * inv));
          iv = std::clamp(iv, -32, 31);
          const uint32_t u6 = static_cast<uint32_t>(iv + 32) & 0x3Fu;
          const uint32_t lo4 = u6 & 0xFu;
          const uint32_t hi2 = (u6 >> 4) & 0x3u;
          pk_lo[i >> 3] |= (lo4 << ((i & 7) * 4));
          pk_hi[i >> 4] |= (hi2 << ((i & 15) * 2));
        }
        ldst[0 * 16 + lane] = pk_lo[0];
        ldst[1 * 16 + lane] = pk_lo[1];
        ldst[2 * 16 + lane] = pk_lo[2];
        ldst[3 * 16 + lane] = pk_lo[3];
        hdst[0 * 16 + lane] = pk_hi[0];
        hdst[1 * 16 + lane] = pk_hi[1];
      }
    }
  }
}

inline void dequant_dense_q6_g32_soa16(const uint32_t *w_lo, const uint32_t *w_hi, const uint16_t *w_sc,
                                       int N, int K, std::vector<float> &out) {
  if (!w_lo || !w_hi || !w_sc || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 32) != 0) {
    throw std::invalid_argument("dequant_dense_q6_g32_soa16: requires non-null buffers, N%16==0, K%32==0");
  }
  const int ntiles = N / 16;
  const int ng = K / 32;
  out.assign(static_cast<size_t>(N) * static_cast<size_t>(K), 0.0f);
  for (int t = 0; t < ntiles; ++t) {
    for (int g = 0; g < ng; ++g) {
      const size_t blk = static_cast<size_t>(t) * static_cast<size_t>(ng) + static_cast<size_t>(g);
      const uint32_t *lsrc = w_lo + blk * 64u;
      const uint32_t *hsrc = w_hi + blk * 32u;
      const uint16_t *ssrc = w_sc + blk * 16u;
      for (int lane = 0; lane < 16; ++lane) {
        const int r = t * 16 + lane;
        const float sc = dq_bf16_to_f32(ssrc[lane]);
        float *dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(g) * 32u;
        for (int h = 0; h < 2; ++h) {
          const uint32_t hw = hsrc[h * 16 + lane];
          for (int q = 0; q < 2; ++q) {
            const uint32_t lw = lsrc[(h * 2 + q) * 16 + lane];
            for (int j = 0; j < 8; ++j) {
              const int k_loc = q * 8 + j;
              const uint32_t lo4 = (lw >> (j * 4)) & 0xFu;
              const uint32_t hi2 = (hw >> (k_loc * 2)) & 0x3u;
              const int iv = static_cast<int>(lo4 | (hi2 << 4)) - 32;
              dst[h * 16 + k_loc] = static_cast<float>(iv) * sc;
            }
          }
        }
      }
    }
  }
}

}  // namespace xenithium::arch::hy41
