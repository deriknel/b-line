#pragma once

namespace xenithium::nemochonk {
struct Layer;

inline constexpr int gram_floats(int rows) {
  return ((rows + 3) / 4) * 24 * 16 * 12;
}
// Inputs follow the normalized Q / K / V planes in Gdp::step. Result is
// gated, before RMS. Exposed internally for independent recurrence tests.
void chunk_gdp(Layer &l, int rows, const float *qkv, const float *decay, const float *beta, const float *gate,
               float *state, float *result, float *gram);

// One stream of Gated Delta Product state for one recurrent layer.
// Layer owns all allocations. Calls enqueue work on its in-order queue.
struct Gdp {
  explicit Gdp(Layer &l);
  void reset(Layer &l);
  void replay(int pos);
  void cancel_recording(int pos);
  static constexpr int snapshot_floats = 3 * 16896 + 24 * 128 * 64;
  void save(float *dst) const;
  void restore(const float *src, int pos);
  void step(Layer &l, const float *x, float *out, int pos, int rows = 1, bool verify = false);
  // The step in three parts, so one pass can carry the rows of several sequences: project() and finish() are
  // the matrix products over all `rows` (in this object's workspace), advance() moves one sequence's state
  // over its rows [first, first + count) of `work`'s workspace. step() is project, advance(*this), finish.
  void project(Layer &l, const float *x, int rows);
  void advance(Layer &l, const Gdp &work, int first, int count, int total, int pos, bool verify);
  void finish(Layer &l, float *out, int rows);
  void commit_prefix(int count, int end);

private:
  const Layer *owner_;
  float *gram_ = nullptr;
  float *tape_ = nullptr;
  int next_ = 0;
  bool fuse_ = false;
  float *history_, *state_, *qkv_, *decay_, *beta_, *gate_, *result_;
  const float *conv_, *a_, *dt_, *norm_;
};
} // namespace xenithium::nemochonk
