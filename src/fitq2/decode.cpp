#include "xenithium/fitq2/decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::fitq2 {

namespace {

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("fitq2 decode: " + what); }

float f16_value(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu;
  uint32_t u;
  if (exp == 0) {
    const float v = static_cast<float>(mant) * 5.9604645e-8f;
    std::memcpy(&u, &v, 4);
    u |= sign;
  } else if (exp == 31) {
    u = sign | 0x7f800000u | (mant << 13);
  } else {
    u = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

float load_f32(const uint8_t *p) {
  float f;
  std::memcpy(&f, p, 4);
  return f;
}

uint32_t load_u32(const uint8_t *p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

constexpr uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

std::pair<int, int> ring_words(int ns, const CodeInfo &c) {
  const int wc = (ns * c.kS_c + 31) / 32;
  int wf = 0;
  if (c.f_bits == 1) wf = (ns + 7) / 8;
  else if (c.f_bits == 2) wf = ns / 4;
  else if (c.f_bits == 3) wf = (3 * ns + 7) / 8;
  else if (c.f_bits == 4) wf = ns / 2;
  return {wc, wf};
}

uint32_t extract_window(const uint32_t *words, int ns, int kS, int L, int t) {
  const long B = static_cast<long>(ns) * kS;
  uint32_t state = 0;
  for (int i = 0; i < L; ++i) {
    long bit = (static_cast<long>(t + 1) * kS - L + i) % B;
    if (bit < 0) bit += B;
    state = (state << 1) | ((words[bit >> 5] >> (31 - (bit & 31))) & 1u);
  }
  return state;
}

uint32_t fine_word(const uint32_t *wf, int t, int f_bits) {
  if (f_bits == 1) return (wf[t >> 3] >> (t & 7)) & 0x01010101u;
  if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  if (f_bits == 3) {
    const int g = t >> 3, s = t & 7;
    switch (s) {
      case 0: return wf[3 * g] & 0x07070707u;
      case 1: return (wf[3 * g] >> 3) & 0x07070707u;
      case 2: return wf[3 * g + 1] & 0x07070707u;
      case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
      case 4: return wf[3 * g + 2] & 0x07070707u;
      case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
      case 6: return ((wf[3 * g] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
      default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
    }
  }
  if (f_bits == 4) {
    const uint32_t u = wf[t >> 1];
    return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
  }
  return 0;
}

std::vector<uint8_t> decode_ring(const uint32_t *words, int nvals, const CodeInfo &c) {
  if (nvals <= 0 || nvals % c.V) fail("ring nvals " + std::to_string(nvals) + " not divisible by V");
  const int ns = nvals / c.V;
  const auto [wc, wf] = ring_words(ns, c);
  const uint32_t *coarse = words;
  const uint32_t *fine = words + wc;
  std::vector<uint8_t> q(static_cast<size_t>(nvals));
  const int nq = c.V / 4;
  for (int t = 0; t < ns; ++t) {
    const uint32_t state = extract_window(coarse, ns, c.kS_c, c.L, t);
    const uint32_t A = state * kK0[t & 3];
    const uint32_t B = state * kK1[t & 3];
    const uint32_t fv = c.split() ? fine_word(fine, t, c.f_bits) : 0;
    for (int qi = 0; qi < nq; ++qi) {
      uint32_t cw = 0;
      switch (c.family) {
        case Family::V16_LIN:
          cw = (A >> (2 * qi)) & 0x03030303u;
          break;
        case Family::V16_TERN: {
          const uint32_t S = A - ((A >> 1) & 0x55555555u);
          cw = (S >> (2 * qi)) & 0x03030303u;
          break;
        }
        case Family::U4_V8:
          cw = qi == 0 ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
          break;
        case Family::Q2: {
          const uint32_t X = qi == 0 ? A : B;
          cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
          break;
        }
        case Family::Q3:
          cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
          break;
        case Family::Q4:
          cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
          break;
      }
      for (int e = 0; e < 4; ++e) {
        const int v = 4 * qi + e;
        const uint32_t cv = (cw >> (8 * e)) & 0xffu;
        const uint32_t value = c.split() ? static_cast<uint32_t>(c.sc) * cv + static_cast<uint32_t>(c.delta) * ((fv >> (8 * e)) & 0xffu) : cv;
        q[static_cast<size_t>(t * c.V + v)] = static_cast<uint8_t>(value);
      }
    }
  }
  return q;
}

}  // namespace

CodeInfo code_info(std::string_view name) {
  if (name == "fq0p5") return {name, 16, 32, 8, 8, 0, 4, 1, 0, 384, Family::V16_LIN};
  if (name == "fq0p75") return {name, 16, 32, 12, 12, 0, 6, 1, 0, 256, Family::V16_TERN};
  if (name == "fq1") return {name, 8, 32, 8, 8, 0, 8, 1, 0, 1920, Family::U4_V8};
  if (name == "fq1p25") return {name, 8, 32, 10, 10, 0, 10, 1, 0, 3840, Family::Q2};
  if (name == "fq1p5") return {name, 8, 32, 12, 12, 0, 12, 1, 0, 3840, Family::Q2};
  if (name == "fq1p75") return {name, 4, 32, 7, 7, 0, 14, 1, 0, 3840, Family::Q2};
  if (name == "fq2") return {name, 4, 32, 8, 8, 0, 16, 1, 0, 5760, Family::Q3};
  if (name == "fq2p5") return {name, 4, 32, 10, 10, 0, 20, 1, 0, 5760, Family::Q3};
  if (name == "fq3") return {name, 4, 32, 12, 8, 1, 24, 1, 8, 4864, Family::Q2};
  if (name == "fq3p5") return {name, 4, 24, 14, 6, 2, 28, 1, 4, 5376, Family::Q2};
  if (name == "fq4") return {name, 4, 32, 16, 8, 2, 32, 1, 4, 7296, Family::Q3};
  if (name == "fq4p5") return {name, 4, 32, 18, 10, 2, 36, 1, 4, 7296, Family::Q3};
  if (name == "fq5") return {name, 4, 32, 20, 8, 3, 40, 4, 7, 29312, Family::Q3};
  if (name == "fq5p5") return {name, 4, 24, 22, 6, 4, 44, 3, 4, 24960, Family::Q3};
  if (name == "fq6") return {name, 4, 32, 24, 8, 4, 48, 3, 4, 30720, Family::Q4};
  fail("unknown FITQ 2.0 code " + std::string(name));
}

std::vector<uint8_t> read_part(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t,
                               std::string_view part) {
  (void)m;
  const auto it = t.parts.find(std::string(part));
  if (it == t.parts.end()) fail(t.name + ": no part " + std::string(part));
  const auto &ti = ck.at(it->second);
  const auto &sh = ck.shards()[ti.shard];
  std::ifstream f(sh.path, std::ios::binary);
  if (!f) fail(sh.path + ": cannot open");
  f.seekg(static_cast<std::streamoff>(ti.offset));
  std::vector<uint8_t> out(static_cast<size_t>(ti.bytes));
  f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(out.size()));
  if (!f) fail(sh.path + ": short read of " + it->second);
  return out;
}

std::vector<int8_t> decode_signs(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t) {
  const auto raw = read_part(m, ck, t, "bits");
  const int64_t n = t.n;
  if (raw.size() < static_cast<size_t>((n + 31) / 32 * 4)) fail(t.name + ": bits too short");
  std::vector<int8_t> out(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    const uint32_t w = load_u32(raw.data() + static_cast<size_t>((i / 32) * 4));
    out[static_cast<size_t>(i)] = ((w >> (i & 31)) & 1u) ? -1 : 1;
  }
  return out;
}

struct Codes {
  int64_t n = 0, k = 0;
  double centre = 128.0;
  double unit = 1.0;
  std::vector<uint8_t> q;  // [n, k]
  std::vector<float> s_row;
};

Codes decode_codes(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t) {
  if (t.shape.size() != 2) fail(t.name + ": matrix shape is not 2-D");
  const int64_t N = t.shape[0], K = t.shape[1];
  if (N <= 0 || K <= 0 || N % 16 || K % 16) fail(t.name + ": N/K not positive multiples of 16");
  const auto sraw = read_part(m, ck, t, "s_row");
  if (sraw.size() != static_cast<size_t>(N) * 4) fail(t.name + ".s_row is not FP32 [N]");
  Codes out;
  out.n = N;
  out.k = K;
  out.s_row.resize(static_cast<size_t>(N));
  for (int64_t r = 0; r < N; ++r) out.s_row[static_cast<size_t>(r)] = load_f32(sraw.data() + 4 * r);
  out.q.resize(static_cast<size_t>(N * K));
  if (t.kind == "plain8") {
    const auto u8 = read_part(m, ck, t, "u8");
    if (u8.size() != static_cast<size_t>(N * K)) fail(t.name + ".u8 size mismatch");
    out.q = u8;
    out.centre = 128.0;
    out.unit = 1.0;
    return out;
  }
  if (t.kind != "packed") fail(t.name + ": decode_codes needs packed/plain8");
  const auto ci = code_info(t.code);
  const auto raw = read_part(m, ck, t, "streams");
  const int tiles_n = static_cast<int>(N / 16), tiles_k = static_cast<int>(K / 16);
  const size_t need = static_cast<size_t>(tiles_n) * tiles_k * ci.W * 4;
  if (raw.size() != need) fail(t.name + ".streams size mismatch");
  for (int kt = 0; kt < tiles_k; ++kt) {
    for (int nt = 0; nt < tiles_n; ++nt) {
      const size_t tile = static_cast<size_t>(kt) * tiles_n + nt;
      std::vector<uint32_t> words(static_cast<size_t>(ci.W));
      for (int i = 0; i < ci.W; ++i) words[static_cast<size_t>(i)] = load_u32(raw.data() + (tile * ci.W + i) * 4);
      const auto qt = decode_ring(words.data(), 256, ci);
      for (int idx = 0; idx < 256; ++idx) {
        const int row = nt * 16 + idx / 16;
        const int col = kt * 16 + idx % 16;
        out.q[static_cast<size_t>(row * K + col)] = qt[static_cast<size_t>(idx)];
      }
    }
  }
  out.centre = ci.centre();
  out.unit = t.unit;
  return out;
}

std::vector<float> decode_matrix_rotated(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t) {
  const Codes c = decode_codes(m, ck, t);
  std::vector<float> out(static_cast<size_t>(c.n * c.k));
  const float centre = static_cast<float>(c.centre);
  const float unit = static_cast<float>(c.unit);
  for (int64_t r = 0; r < c.n; ++r) {
    const float sr = c.s_row[static_cast<size_t>(r)];
    for (int64_t col = 0; col < c.k; ++col)
      out[static_cast<size_t>(r * c.k + col)] =
          (static_cast<float>(c.q[static_cast<size_t>(r * c.k + col)]) - centre) * unit * sr;
  }
  return out;
}

std::vector<float> decode_rows(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t) {
  if (t.shape.size() != 2) fail(t.name + ": table shape is not 2-D");
  const int64_t R = t.shape[0], D = t.shape[1];
  std::vector<float> out(static_cast<size_t>(R * D));
  const auto sraw = read_part(m, ck, t, "scale");
  if (sraw.size() != static_cast<size_t>(R) * 2) fail(t.name + ".scale is not FP16 [R]");
  std::vector<float> scale(static_cast<size_t>(R));
  for (int64_t r = 0; r < R; ++r) {
    uint16_t h;
    std::memcpy(&h, sraw.data() + 2 * r, 2);
    scale[static_cast<size_t>(r)] = f16_value(h);
  }
  if (t.kind == "int8row") {
    const auto u8 = read_part(m, ck, t, "u8");
    if (u8.size() != static_cast<size_t>(R * D)) fail(t.name + ".u8 size mismatch");
    for (int64_t r = 0; r < R; ++r)
      for (int64_t c = 0; c < D; ++c)
        out[static_cast<size_t>(r * D + c)] = (static_cast<float>(u8[static_cast<size_t>(r * D + c)]) - 128.0f) * scale[static_cast<size_t>(r)];
    return out;
  }
  if (t.kind != "packedrow") fail(t.name + ": decode_rows needs int8row/packedrow");
  const auto ci = code_info(t.code);
  const int nfull = static_cast<int>(D / 256), tail = static_cast<int>(D % 256);
  const int tail_words = tail ? ring_words(tail / ci.V, ci).first + ring_words(tail / ci.V, ci).second : 0;
  const int row_words = nfull * ci.W + tail_words;
  const auto raw = read_part(m, ck, t, "streams");
  if (raw.size() != static_cast<size_t>(R) * row_words * 4) fail(t.name + ".streams size mismatch");
  const float centre = static_cast<float>(ci.centre());
  for (int64_t r = 0; r < R; ++r) {
    std::vector<uint8_t> q(static_cast<size_t>(D));
    int col = 0;
    for (int piece = 0; piece < nfull; ++piece) {
      std::vector<uint32_t> words(static_cast<size_t>(ci.W));
      const size_t base = (static_cast<size_t>(r) * row_words + static_cast<size_t>(piece) * ci.W) * 4;
      for (int i = 0; i < ci.W; ++i) words[static_cast<size_t>(i)] = load_u32(raw.data() + base + 4 * i);
      const auto qt = decode_ring(words.data(), 256, ci);
      for (int i = 0; i < 256; ++i) q[static_cast<size_t>(col++)] = qt[static_cast<size_t>(i)];
    }
    if (tail) {
      std::vector<uint32_t> words(static_cast<size_t>(tail_words));
      const size_t base = (static_cast<size_t>(r) * row_words + static_cast<size_t>(nfull) * ci.W) * 4;
      for (int i = 0; i < tail_words; ++i) words[static_cast<size_t>(i)] = load_u32(raw.data() + base + 4 * i);
      const auto qt = decode_ring(words.data(), tail, ci);
      for (int i = 0; i < tail; ++i) q[static_cast<size_t>(col++)] = qt[static_cast<size_t>(i)];
    }
    for (int64_t c = 0; c < D; ++c)
      out[static_cast<size_t>(r * D + c)] =
          (static_cast<float>(q[static_cast<size_t>(c)]) - centre) * static_cast<float>(t.unit) * scale[static_cast<size_t>(r)];
  }
  return out;
}

Int8Matrix decode_matrix_i8(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t) {
  const Codes c = decode_codes(m, ck, t);
  Int8Matrix mat;
  mat.n = c.n;
  mat.k = c.k;
  mat.centre = c.centre;
  mat.w.resize(c.q.size());
  mat.scale.resize(static_cast<size_t>(c.n));
  for (int64_t r = 0; r < c.n; ++r)
    mat.scale[static_cast<size_t>(r)] = static_cast<float>(c.unit) * c.s_row[static_cast<size_t>(r)];
  for (size_t i = 0; i < c.q.size(); ++i)
    mat.w[i] = static_cast<int8_t>(static_cast<int>(c.q[i]) - 128);
  return mat;
}

std::vector<int8_t> pack_matrix_vnni(const Int8Matrix &mat) {
  if (!mat.dp_ready())
    fail("pack_matrix_vnni needs n % 16 == 0 and k % 32 == 0, got " + std::to_string(mat.n) + "x" +
         std::to_string(mat.k));
  std::vector<int8_t> out(static_cast<size_t>(mat.k / 32) * static_cast<size_t>(mat.n / 16) * 512);
  kernels::pack_weights_vnni(mat.w.data(), static_cast<int>(mat.n), static_cast<int>(mat.k), out.data());
  return out;
}

void gemm_i8_epilogue(const int8_t *a, int m, const Int8Matrix &mat, float *y) {
  if (m < 0) fail("gemm_i8_epilogue: negative m");
  const int n = static_cast<int>(mat.n), k = static_cast<int>(mat.k);
  std::vector<int32_t> c(static_cast<size_t>(m) * static_cast<size_t>(n));
  if (m > 0 && n > 0 && k > 0) kernels::gemm_int8_ref(a, mat.w.data(), m, n, k, c.data());
  const float shift = static_cast<float>(mat.centre) - 128.f;
  std::vector<int32_t> sum(static_cast<size_t>(std::max(m, 0)));
  for (int r = 0; r < m; ++r) {
    int32_t s = 0;
    const int8_t *ar = a + static_cast<size_t>(r) * mat.k;
    for (int64_t col = 0; col < mat.k; ++col) s += ar[col];
    sum[static_cast<size_t>(r)] = s;
  }
  for (int r = 0; r < m; ++r) {
    const float rs = static_cast<float>(sum[static_cast<size_t>(r)]);
    for (int col = 0; col < n; ++col) {
      const float acc = static_cast<float>(c[static_cast<size_t>(r) * n + col]);
      y[static_cast<size_t>(r) * n + col] = mat.scale[static_cast<size_t>(col)] * (acc - shift * rs);
    }
  }
}

}  // namespace xenithium::fitq2
