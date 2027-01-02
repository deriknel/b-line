#include "../src/arch/nemochonk/attention.hpp"
#include "xenithium/kernels/attention/nemo_dsa_xmx.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"
#include <cstring>
#include <iostream>
#include <random>
#include <type_traits>
#include <utility>

using namespace xenithium::nemochonk;

// Compare every FP32 head output, including the last partial segment and
// noncontiguous causal selections that differ between the verifier rows.
static void check_attention(sycl::queue &q) {
  constexpr int ctx = 2112, top = 2048, width = 16 * 256;
  Layer l(q, 0, ctx);
  PackedKV kv;
  kv.allocate(l);
  std::mt19937 rng(17);
  auto input = [&](int n) {
    std::vector<float> values(n);
    for (float &v : values)
      v = (int(rng() % 1024) - 512) / 256.f;
    auto *dst = l.alloc<float>(n);
    q.memcpy(dst, values.data(), n * sizeof(float)).wait_and_throw();
    return dst;
  };
  auto *query = input(kRows * width);
  auto *keys = input(ctx * 256);
  auto *values = input(ctx * 256);
  for (int pos = 0; pos < ctx; pos += kRows)
    kv.append(q, keys + pos * 256, values + pos * 256, pos, kRows);
  std::vector<int32_t> indices(kRows * (top + 1));
  for (int r = 0; r < kRows; ++r)
    for (int i = 0; i < top; ++i)
      indices[r * (top + 1) + i] = i + r + (i >= 513);
  auto *selected = l.alloc<int32_t>(indices.size());
  q.memcpy(selected, indices.data(), indices.size() * sizeof(int32_t));
  auto *partial = l.alloc<float>(kRows * 16 * 16 * 258);
  auto *out = l.alloc<float>(kRows * width);
  auto compare = [&](int pos, int rows, const int32_t *selection) {
    using Mode = PackedKV::HeadMode;
    std::vector<float> ref(rows * width), actual(rows * width);
    for (Mode mode : {Mode::single, Mode::pair, Mode::adaptive}) {
      const bool baseline = mode == Mode::single;
      q.memset(out, baseline ? 0 : 0xff, ref.size() * sizeof(float));
      kv.attend(q, query, selection, pos, rows, partial, out, nullptr, mode);
      q.memcpy(baseline ? ref.data() : actual.data(), out, ref.size() * sizeof(float)).wait_and_throw();
      if (!baseline && actual != ref)
        throw std::runtime_error("grouped packed attention mismatch");
    }
  };
  compare(0, 1, nullptr);
  compare(99, 29, nullptr);
  compare(2044, 4, nullptr);
  for (int rows = 1; rows <= 4; ++rows)
    compare(2048, rows, selected);
  compare(2048, kRows, selected);
}

// With a 29-token prefix, path 0 -> 2 -> 5 ends at token 31, even though the
// last key is stored in slot 34. An extra probability scale changes P @ V.
static void check_int4_tree(sycl::queue &q) {
  namespace dsa = xenithium::kernels::nemo_dsa;
  using bf16 = sycl::ext::oneapi::bfloat16;
  constexpr int ctx = 35, heads = 8, width = heads * 256;
  Layer l(q, 0, ctx);
  std::mt19937 rng(102);
  auto input = [&]<class T>(std::vector<T> values) {
    for (auto &v : values) {
      if constexpr (std::is_same_v<T, uint8_t>) v = uint8_t(rng());
      else v = float(10 + rng() % 80) / 256.f;
    }
    auto *p = l.alloc<T>(values.size());
    q.memcpy(p, values.data(), values.size() * sizeof(T)).wait_and_throw();
    return p;
  };
  auto *k = input(std::vector<uint8_t>(ctx * 128));
  auto *v = input(std::vector<uint8_t>(ctx * 128));
  auto *ks = input(std::vector<bf16>(ctx * 4));
  auto *vs = input(std::vector<bf16>(ctx * 4));
  auto *query = input(std::vector<float>(width));
  auto *mask = l.alloc<uint32_t>(6);
  q.fill(mask, 0x25u, 6);
  auto *partial = l.alloc<float>(heads * 8 * 258);
  auto *out = l.alloc<bf16>(width);
  dsa::KvView kv{k, v, ks, vs};
  std::vector<bf16> tree(width), chain(width);
  dsa::attend_i4_s8_decode_128(q, query, kv, nullptr, nullptr, 29, heads, 1, 8, partial, out, mask, 5);
  q.memcpy(tree.data(), out, width * sizeof(bf16));
  for (auto [src, dst] : {std::pair{31, 30}, std::pair{34, 31}}) {
    for (auto *p : {k, v}) q.memcpy(p + dst * 128, p + src * 128, 128);
    for (auto *p : {ks, vs}) q.memcpy(p + dst * 4, p + src * 4, 4 * sizeof(bf16));
  }
  dsa::attend_i4_s8_decode_128(q, query, kv, nullptr, nullptr, 31, heads, 1, 8, partial, out);
  q.memcpy(chain.data(), out, width * sizeof(bf16)).wait_and_throw();
  if (tree != chain) throw std::runtime_error("INT4 tree path differs from contiguous attention");
}

int main() try {
  static_assert(xenithium::arch::nemochonk::cache_bytes(true) == 660);
  static_assert(xenithium::arch::nemochonk::cache_bytes(false) == 1280);
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  Layer l(q, 0, kRows);
  PackedKV kv;
  kv.allocate(l);
  constexpr int n = kRows * 256;
  float k[n]{}, v[n]{}, actual[2 * n], ks[kRows];
  int8_t keys[n];
  uint8_t values[n / 2];
  uint16_t vs[n / 32];
  std::mt19937 rng(42);
  for (int i = 256; i < n; ++i) {
    k[i] = (int(rng() % 2048) - 1024) * .013f;
    v[i] = (int(rng() % 2048) - 1024) * .017f * (i / 32 % 9);
  }
  // Exact ties, mixed signs, distinct scales and both nibble positions.
  k[256] = 127.f;
  v[256] = 7.f;
  for (int i = 1; i < 32; ++i)
    k[256 + i] = v[256 + i] = float(i % 14) - 6.5f;
  auto *dk = l.alloc<float>(n), *dv = l.alloc<float>(n), *decoded = l.alloc<float>(2 * n);
  q.memcpy(dk, k, sizeof k);
  q.memcpy(dv, v, sizeof v);
  kv.append(q, dk, dv, 0, kRows);
  kv.append(q, dk, dv, 5, 2);
  std::memcpy(k + 5 * 256, k, 512 * sizeof(float));
  std::memcpy(v + 5 * 256, v, 512 * sizeof(float));
  q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
    const int i = id[0];
    decoded[i] = kv.key(i / 256, i % 256);
    decoded[i + n] = kv.value(i / 256, i % 256);
  });
  q.memcpy(actual, decoded, sizeof actual);
  q.memcpy(keys, kv.keys, sizeof keys);
  q.memcpy(values, kv.values, sizeof values);
  q.memcpy(ks, kv.ks, sizeof ks);
  q.memcpy(vs, kv.vs, sizeof vs);
  q.wait_and_throw();
  for (int r = 0; r < kRows; ++r) {
    int8_t kc[256], vc[256];
    float scale;
    uint16_t scales[8];
    xenithium::kernels::qsa_ref_i8(k + r * 256, 256, kc, &scale);
    xenithium::kernels::qsa_ref_v4(v + r * 256, vc, scales);
    if (ks[r] != scale || std::memcmp(vs + r * 8, scales, sizeof scales))
      throw std::runtime_error("KV scale mismatch");
    for (int i = 0; i < 256; ++i) {
      const int j = r * 256 + i;
      uint32_t bits = uint32_t(scales[i / 32]) << 16;
      float s;
      std::memcpy(&s, &bits, sizeof s);
      if (keys[j] != kc[i] || ((values[j / 2] >> (4 * (i & 1))) & 15) != (vc[i] & 15) || actual[j] != kc[i] * scale ||
          actual[n + j] != vc[i] * s)
        throw std::runtime_error("KV code or decode mismatch");
    }
  }
  check_attention(q);
  check_int4_tree(q);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
