#pragma once

#include "layer.hpp"
#include <cstdint>

namespace xenithium::nemochonk {

// Device views owned by Layer. Exactly one representation is allocated.
struct HalfKV {
  sycl::half *keys{}, *values{};
  float key(int p, int i) const { return float(keys[p * 256 + i]); }
  float value(int p, int i) const { return float(values[p * 256 + i]); }
};

struct PackedKV {
  using bf16 = sycl::ext::oneapi::bfloat16;
  int8_t *keys{};
  uint8_t *values{};
  float *ks{};
  bf16 *vs{};
  void allocate(Layer &l);
  sycl::event append(sycl::queue &q, const float *key, const float *value, int pos, int rows) const;
  float key(int p, int i) const { return float(keys[p * 256 + i]) * ks[p]; }
  float value(int p, int i) const {
    const int code = (values[p * 128 + i / 2] >> (4 * (i & 1))) & 15;
    return float((code ^ 8) - 8) * float(vs[p * 8 + i / 32]);
  }
};

// NemoChonk Nano Preview, one causal sequence. The owning Layer supplies the
// in-order queue and owns all allocations. No KV is shared between layers.
struct Attention {
  explicit Attention(Layer &l, bool v4 = false);
  void reset(Layer &l);
  // The engine invalidates snapshots on writes below their prefix.
  void rewind(int pos) {
    if (pos < 0 || pos > next_)
      throw std::logic_error("attention rewind outside live prefix");
    next_ = pos;
  }
  // Take another sequence's committed rows [0, pos) of the same layer (a prefix fork). Queued on the layer's
  // in-order queue. The source keeps its rows.
  void copy_prefix(const Attention &src, int pos);
  // Prime the draft cache from known target pairs without computing queries.
  void append(Layer &l, const float *x, int pos, int rows);
  void step(Layer &l, const float *x, float *out, int pos, int rows = 1);

private:
  Layer *owner_;
  int next_ = 0;
  HalfKV half_;
  PackedKV packed_;
  sycl::half *index_keys_;
  float *query_, *key_, *value_, *result_, *partials_;
  float *index_key_, *normal_, *index_query_, *head_weights_;
  uint32_t *ranks_;
  int32_t *selected_;
};

} // namespace xenithium::nemochonk
