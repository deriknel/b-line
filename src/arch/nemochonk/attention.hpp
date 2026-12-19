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
  enum class HeadMode { single, pair, adaptive };
  using bf16 = sycl::ext::oneapi::bfloat16;
  int8_t *keys{};
  uint8_t *values{};
  float *ks{};
  bf16 *vs{};
  void allocate(Layer &l);
  sycl::event append(sycl::queue &q, const float *key, const float *value, int pos, int rows) const;
  // One causal segment batch, or a separate ordered sparse selection per query.
  void attend(sycl::queue &q, const float *query, const int32_t *selected, int pos, int rows,
              float *partials, float *result, KernelTimes *events, HeadMode mode) const;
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
  // The step in three parts, so one pass can carry the rows of several sequences: project() and finish() are
  // the matrix products over all `rows` (in this object's workspace; `sparse` when any of them reads past
  // kTop), advance() stores and attends one sequence's rows [first, first + rows) of `work`'s workspace in
  // its own cache. step() is project, advance(*this), finish.
  void project(Layer &l, const float *x, int rows, bool sparse);
  void advance(Layer &l, const Attention &work, int first, int rows, int pos);
  void finish(Layer &l, float *out, int rows);
  static bool reads_index(int pos, int rows);

  // append() in two parts, as step() is: the key projections over all rows, then one sequence's rows of them.
  void project_keys(Layer &l, const float *x, int rows);
  void store(Layer &l, const Attention &work, int first, int rows, int pos);

private:
  Layer *owner_;
  int next_ = 0;
  HalfKV half_;
  PackedKV packed_;
  PackedKV::HeadMode head_mode_ = PackedKV::HeadMode::single;
  sycl::half *index_keys_;
  float *query_, *key_, *value_, *result_, *partials_;
  float *index_key_, *normal_, *index_query_, *head_weights_;
  uint32_t *ranks_;
  int32_t *selected_;
};

} // namespace xenithium::nemochonk
