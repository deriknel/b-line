#include "gdp.hpp"
#include "layer.hpp"

#include <stdexcept>
#include <cstdlib>
#include <string_view>
#include <sycl/ext/intel/esimd.hpp>
#include "xenithium/kernels/gemm/dense.hpp"

namespace xenithium::nemochonk {
namespace {
// NemoChonk Nano 95B A7B Preview. The GGUF converter stores the K, V,
// beta and corresponding convolution weights in update-major order.
constexpr int heads = 24, key = 128, value = 64, updates = 3;
constexpr int q_width = heads * key, v_width = heads * value;
constexpr int v_offset = (1 + updates) * q_width;
constexpr int channels = v_offset + updates * v_width;
constexpr int history_size = 3 * channels;
constexpr int state_size = v_width * key;

void check_dims(const Layer &l, const char *name, int k, int n) {
  const auto &t = l.tensors.at(name);
  if (t.k != k || t.n != n || t.experts != 1)
    throw std::runtime_error(std::string("NemoChonk GDP matrix dimensions: ") + name);
}

const float *vector_param(const Layer &l, const char *name, size_t count) {
  const float *p = l.param(name);
  if (l.tensors.at(name).bytes != count * sizeof(float))
    throw std::runtime_error(std::string("NemoChonk GDP parameter length: ") + name);
  return p;
}

// These projections have the same input but different K-splits. Concatenating
// the weights into one ordinary GEMM changes the FP32 reduction tree. Schedule
// a fixed eight work-items per group, dividing them between tiles according to
// the original projection's split. No extra weight allocation or repacking.
struct Plane {
  const int8_t *w;
  const float *scale;
  float *out;
};
namespace esimd = sycl::ext::intel::esimd;
template <int M>
sycl::event project_gdp(sycl::queue &q, const Layer::bf *x, Plane query, Plane keys, Plane values, Plane gate) {
  using bf = Layer::bf;
  constexpr int wg = 8, width = 16, group = 128, groups = q_width / group, span = M * width;
  constexpr int end_q = q_width / width * 4 / wg;
  constexpr int end_k = end_q + updates * q_width / width / wg;
  constexpr int end_v = end_k + updates * v_width / width * 2 / wg;
  constexpr int end_gate = end_v + v_width / width * 8 / wg;
  return q.parallel_for(sycl::nd_range<1>(end_gate * wg, wg), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
    esimd::slm_init<wg * span * sizeof(float)>();
    const int block = it.get_group(0), lid = it.get_local_id(0);
    auto plane = [&]<int N, int KS>(Plane p, int base) SYCL_ESIMD_FUNCTION {
      const int tile = ((block - base) * wg + lid) / KS;
      const int part = lid % KS;
      esimd::simd<float, span> acc(0.f);
      for (int g = part * groups / KS; g < (part + 1) * groups / KS; ++g) {
        esimd::simd<bf, M * group> a;
#pragma unroll
        for (int r = 0; r < M; ++r)
          a.template select<group, 1>(r * group) = esimd::block_load<bf, group>(x + r * q_width + g * group);
#pragma unroll
        for (int j = 0; j < group / width; ++j) {
          esimd::simd<bf, span> at;
#pragma unroll
          for (int r = 0; r < M; ++r)
            at.template select<width, 1>(r * width) = a.template select<width, 1>(r * group + j * width);
          const auto *src = p.w + (g * N + tile * width) * group + j * width * width;
          esimd::simd<float, 256> codes = esimd::block_load<int8_t, 256>(src);
          acc = esimd::xmx::dpas<8, M, float, float, bf, bf>(acc, esimd::simd<bf, 256>(codes), at);
        }
      }
      if constexpr (KS > 1) {
        esimd::slm_block_store<float, span>(lid * span * sizeof(float), acc);
        esimd::barrier();
      }
      for (int r = part; r < M; r += KS) {
        esimd::simd<float, width> sum(0.f);
        if constexpr (KS == 1)
          sum = acc.template select<width, 1>(r * width);
        else {
#pragma unroll
          for (int j = 0; j < KS; ++j)
            sum += esimd::slm_block_load<float, width>(((lid - part + j) * span + r * width) * sizeof(float));
        }
        sum *= esimd::block_load<float, width>(p.scale + tile * width);
        sum.copy_to(p.out + r * N + tile * width);
      }
    };
    if (block < end_q)
      plane.template operator()<q_width, 4>(query, 0);
    else if (block < end_k)
      plane.template operator()<updates * q_width, 1>(keys, end_q);
    else if (block < end_v)
      plane.template operator()<updates * v_width, 2>(values, end_k);
    else
      plane.template operator()<v_width, 8>(gate, end_v);
  });
}

inline float sigmoid(float x) {
  return 1.0f / (1.0f + sycl::exp(-x));
}
} // namespace

Gdp::Gdp(Layer &l) : owner_(&l) {
  if (!l.q.is_in_order())
    throw std::invalid_argument("GDP requires an in-order queue");
  check_dims(l, "attn_q.weight", 3072, q_width);
  check_dims(l, "attn_k.weight", 3072, updates * q_width);
  check_dims(l, "attn_v.weight", 3072, updates * v_width);
  check_dims(l, "attn_gate.weight", 3072, v_width);
  check_dims(l, "ssm_alpha.weight", 3072, heads);
  check_dims(l, "ssm_beta.weight", 3072, heads * updates);
  check_dims(l, "attn_output.weight", v_width, 3072);
  const char *flag = std::getenv("XEN_NEMO_FUSE_GDP");
  auto matches = [&](const char *name, int split) {
    const auto &t = l.tensors.at(name);
    return t.row_scale && kernels::dense_auto_ksplit(t.n, t.k) == split;
  };
  fuse_ = !l.peer && flag && std::string_view(flag) == "1" && matches("attn_q.weight", 4) && matches("attn_k.weight", 1) &&
          matches("attn_v.weight", 2) && matches("attn_gate.weight", 8);
  conv_ = vector_param(l, "ssm_conv1d.weight", 4 * channels);
  a_ = vector_param(l, "ssm_a.weight", heads);
  dt_ = vector_param(l, "ssm_dt.bias", heads);
  norm_ = vector_param(l, "ssm_norm.weight", v_width);

  history_ = l.alloc<float>(history_size);
  state_ = l.alloc<float>(state_size);
  qkv_ = l.alloc<float>(kRows * channels);
  decay_ = l.alloc<float>(kRows * heads);
  beta_ = l.alloc<float>(kRows * heads * updates);
  gate_ = l.alloc<float>(kRows * v_width);
  result_ = l.alloc<float>(kRows * v_width);
  reset(l);
}

void Gdp::reset(Layer &l) {
  if (&l != owner_)
    throw std::logic_error("GDP state belongs to another layer");
  l.q.memset(history_, 0, history_size * sizeof(float));
  l.q.memset(state_, 0, state_size * sizeof(float));
  next_ = 0;
}

static_assert(Gdp::snapshot_floats == state_size + history_size);
void Gdp::save(float *dst) const {
  owner_->q.memcpy(dst, history_, history_size * sizeof(float));
  owner_->q.memcpy(dst + history_size, state_, state_size * sizeof(float));
}
void Gdp::restore(const float *src, int pos) {
  owner_->q.memcpy(history_, src, history_size * sizeof(float));
  owner_->q.memcpy(state_, src + history_size, state_size * sizeof(float));
  next_ = pos;
}

void Gdp::cancel_recording(int pos) {
  if (next_ != pos && next_ != pos + 1)
    throw std::logic_error("GDP recording position");
  next_ = pos;
}

void Gdp::replay(int pos) {
  if (pos != next_ || pos >= owner_->ctx)
    throw std::logic_error("invalid GDP graph position");
  ++next_;
}

// The last row is already live. Keep only the three possible earlier
// prefixes, including the rolling convolution, on the owning card.
void Gdp::commit_prefix(int count, int end) {
  if (!tape_ || count < 1 || count > 3 || end >= next_ || next_ - end + count > 4)
    throw std::logic_error("invalid GDP partial commit");
  restore(tape_ + (count - 1) * snapshot_floats, end);
}
void Gdp::step(Layer &l, const float *x, float *out, int pos, int rows, bool verify) {
  project(l, x, rows);
  advance(l, *this, 0, rows, rows, pos, verify);
  finish(l, out, rows);
}
void Gdp::project(Layer &l, const float *x, int rows) {
  if (&l != owner_ || rows < 1 || rows > kRows)
    throw std::logic_error("GDP projection rows");
  float *qkv = qkv_, *decay = decay_, *beta = beta_, *gate = gate_;
  if (fuse_) {
    const auto *input = l.cast_input(x, rows, q_width);
    if (rows <= 4) {
      auto plane = [&](const char *key, float *dst) {
        const auto &t = l.tensors.at(key);
        return Plane{static_cast<const int8_t *>(t.data), t.row_scale, dst};
      };
      const auto q = plane("attn_q.weight", qkv), k = plane("attn_k.weight", qkv + rows * q_width);
      const auto v = plane("attn_v.weight", qkv + rows * v_offset), z = plane("attn_gate.weight", gate);
      auto launch = [&]<int M>() { return project_gdp<M>(l.q, input, q, k, v, z); };
      auto ev = rows == 1 ? launch.template operator()<1>()
                : rows == 2 ? launch.template operator()<2>()
                : rows == 3 ? launch.template operator()<3>()
                            : launch.template operator()<4>();
      l.record(ev, "attn_qkv_gate");
    } else {
      // Keep the wide prompt GEMMs, but share their input conversion.
      l.project("attn_q.weight", input, qkv, rows);
      l.project("attn_k.weight", input, qkv + rows * q_width, rows);
      l.project("attn_v.weight", input, qkv + rows * v_offset, rows);
      l.project("attn_gate.weight", input, gate, rows);
    }
  } else {
    l.mv("attn_q.weight", x, qkv, rows);
    l.mv("attn_k.weight", x, qkv + rows * q_width, rows);
    l.mv("attn_v.weight", x, qkv + rows * v_offset, rows);
    l.mv("attn_gate.weight", x, gate, rows);
  }
  l.mv("ssm_alpha.weight", x, decay, rows);
  l.mv("ssm_beta.weight", x, beta, rows);

}
void Gdp::advance(Layer &l, const Gdp &work, int first, int count, int total, int pos, bool verify) {
  if (verify && count > 4)
    throw std::logic_error("verify width");
  if (verify && count > 1 && !tape_)
    tape_ = l.alloc<float>(3 * snapshot_floats);
  auto *tape = verify ? tape_ : nullptr;
  if (&l != owner_ || work.owner_ != owner_ || pos != next_ || count < 1 || first < 0 || first + count > total ||
      total > kRows || pos > l.ctx - count)
    throw std::logic_error("GDP expects consecutive positions after reset");
  const int end = first + count;
  float *qkv = work.qkv_, *history = history_, *state = state_, *decay = work.decay_;
  float *beta = work.beta_, *gate = work.gate_, *result = work.result_;
  const float *conv = conv_, *a = a_, *dt = dt_;

  // Three raw samples per channel. The newest sample uses tap 3. Each
  // Q/K group spans one head, so the normalization is entirely local.
  auto conv_event = l.q.parallel_for(sycl::nd_range<1>(channels, key), [=](sycl::nd_item<1> it) {
    const int i = it.get_global_linear_id();
    const float *w = conv + 4 * i;
    // Three projection planes, each row-major. Keep this channel's rolling
    // history local until the last position, with no inter-position races.
    float x0 = history[i], x1 = history[channels + i], x2 = history[2 * channels + i];
    const int start = i < q_width ? 0 : i < v_offset ? q_width : v_offset;
    const int stride = i < q_width ? q_width : i < v_offset ? updates * q_width : updates * v_width;
    for (int r = first; r < end; ++r) {
      const int off = start * total + r * stride + i - start;
      const float x3 = qkv[off];
      const float z = x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3];
      float y = z * sigmoid(z);
      if (i < v_offset) {
        const float ss = sycl::reduce_over_group(it.get_group(), y * y, sycl::plus<float>());
        y *= sycl::rsqrt(ss + 1e-6f);
      }
      qkv[off] = y;
      x0 = x1;
      x1 = x2;
      x2 = x3;
      if (tape && r + 1 < end) {
        auto *p = tape + (r - first) * snapshot_floats + i;
        p[0] = x0;
        p[channels] = x1;
        p[2 * channels] = x2;
      }
      if (i < heads * updates)
        beta[r * heads * updates + i] = sigmoid(beta[r * heads * updates + i]);
      if (i < heads) {
        // The source GGUF has already converted A_log to -exp(A_log).
        const float u = decay[r * heads + i] + dt[i];
        const float softplus = sycl::fmax(u, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(u)));
        decay[r * heads + i] = sycl::exp(a[i] * softplus);
      }
    }
    history[i] = x0;
    history[channels + i] = x1;
    history[2 * channels + i] = x2;
  });
  l.record(conv_event, "gdp_conv");

  // Each subgroup owns one [head, value] row. Keep the 128 coefficients
  // in registers across all three updates. Padding V to a square state
  // would add 64 independent, permanently zero rows per head.
  constexpr int lanes = 16, span = key / lanes;
  auto state_event = l.q.parallel_for(sycl::nd_range<1>(v_width * lanes, 128),
                                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const auto sg = it.get_sub_group();
    const int lane = sg.get_local_linear_id();
    const int row = it.get_group_linear_id() * (128 / lanes) + sg.get_group_linear_id();
    const int h = row / value;
    float *s = state + row * key + lane;
    float acc[span];
    for (int i = 0; i < span; ++i)
      acc[i] = s[i * lanes];
    for (int r = first; r < end; ++r) {
      for (int i = 0; i < span; ++i)
        acc[i] *= decay[r * heads + h];
      for (int t = 0; t < updates; ++t) {
        const float *k = qkv + (total + r * updates + t) * q_width + h * key + lane;
        float dot = 0;
        for (int i = 0; i < span; ++i)
          dot += acc[i] * k[i * lanes];
        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
        const float delta =
            beta[(r * updates + t) * heads + h] * (qkv[total * v_offset + (r * updates + t) * v_width + row] - dot);
        for (int i = 0; i < span; ++i)
          acc[i] += delta * k[i * lanes];
      }
      float dot = 0;
      for (int i = 0; i < span; ++i) {
        dot += acc[i] * qkv[r * q_width + h * key + i * lanes + lane];
      }
      dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
      if (tape && r + 1 < end)
        for (int i = 0; i < span; ++i)
          tape[(r - first) * snapshot_floats + history_size + row * key + lane + i * lanes] = acc[i];
      if (lane == 0)
        result[r * v_width + row] =
            (dot * 0.08838834764831845f) * (gate[r * v_width + row] * sigmoid(gate[r * v_width + row]));
    }
    for (int i = 0; i < span; ++i)
      s[i * lanes] = acc[i];
  });
  l.record(state_event, "gdp_state");

  next_ += count;
}
void Gdp::finish(Layer &l, float *out, int rows) {
  float *result = result_;
  const float *norm = norm_;
  // Apply the output gate before per-head RMS normalization.
  auto norm_event = l.q.parallel_for(sycl::nd_range<1>(rows * v_width, value), [=](sycl::nd_item<1> it) {
    const int i = it.get_global_linear_id();
    const float y = result[i];
    const float ss = sycl::reduce_over_group(it.get_group(), y * y, sycl::plus<float>());
    result[i] = y * sycl::rsqrt(ss / value + 1e-5f) * norm[i % v_width];
  });
  l.record(norm_event, "gdp_norm");
  l.mv("attn_output.weight", result, out, rows);
}
} // namespace xenithium::nemochonk
