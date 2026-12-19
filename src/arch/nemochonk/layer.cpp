#include "prefill_trace.hpp"
#include "layer.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"

namespace xenithium::nemochonk {
using bf = sycl::ext::oneapi::bfloat16;
bf *Layer::cast_input(const float *x, int rows, int k) {
  if (!converted)
    converted = id == 40 ? alloc<bf>(kRows * 12288) : work<bf>(Slot::converted, capacity * 12288);
  auto a = converted;
  record(q.parallel_for(sycl::range<1>(rows * k), [=](sycl::id<1> i) { a[i] = bf(x[i]); }), "cast");
  return a;
}
sycl::event Layer::gemm(int rows, const bf *a, const void *w, const float *scale, int n, int k, float *out, int split) {
  const kernels::DenseWeights weights{w, scale, scale ? kernels::DenseKind::i8 : kernels::DenseKind::bf16, n, k};
  if (!prefill || !dense_a8 || rows <= 4 || !scale || k % 32)
    return rows > kernels::kMaxShape ? kernels::dense_prompt_gemm(q, rows, a, weights, out, split)
                                     : kernels::dense_gemm(q, rows, a, weights, out, split);
  if (k > 12288 || rows > capacity)
    throw std::logic_error("NemoChonk dense A8 capacity");
  if (!quantized) {
    scales = work<float>(Slot::dense_scales, kernels::pf_a8_scales(capacity, 12288));
    quantized = work<int8_t>(Slot::dense_a8, capacity * 12288);
  }
  // Packed W8 is shared with decode. One FP32 activation scale per 128
  // inputs, including a partial final group. Scratch is private to q.
  const kernels::PfA8 a8{quantized, scales};
  return kernels::pf_dense(q, rows, weights, a, k, {out, nullptr, n}, &a8);
}
void Layer::project(const std::string &key, const bf *a, float *y, int rows) {
  const auto &t = tensors.at(key);
  if (peer && peer->tensors.contains(key)) {
    const auto &other = peer->tensors.at(key);
    const int half = t.n / 2;
    if (t.n > 12288 || t.k > 12288 || other.n != half || other.k != t.k)
      throw std::logic_error("invalid TP2 plane");
    const int split = kernels::dense_auto_ksplit(t.n, t.k);
    const bool here = local_prompt();
    if (here && !t.upper)
      throw std::logic_error("missing local prompt plane");
    if (here && rows > kernels::kMaxShape && !(dense_a8 && t.row_scale) && split <= 16 &&
        reinterpret_cast<uintptr_t>(a) % 64 == 0) {
      const auto kind = t.row_scale ? kernels::DenseKind::i8 : kernels::DenseKind::bf16;
      const kernels::DenseWeights lo{t.data, t.row_scale, kind, half, t.k};
      const kernels::DenseWeights hi{t.upper, t.upper_scale, kind, half, t.k};
      record(kernels::dense_prompt_pair(q, rows, a, lo, hi, y, split), key.c_str());
      return;
    }
    if (!local_plane) {
      local_plane = work<float>(Slot::plane, capacity * 12288);
      remote_plane = peer->work<float>(Slot::plane, remote_rows() * 6144);
      peer->converted = peer->work<bf>(Slot::converted, remote_rows() * 12288);
    }
    auto *left = local_plane;
    auto *right = remote_plane;
    auto *joined = left + rows * half;
    if (!here) {
      if (rows > remote_rows())
        throw std::logic_error("TP2 decode width");
      if (events)
        profile_transfer(q, a, peer->q, peer->converted, size_t(rows) * t.k * sizeof(bf));
      else
        peer_copy(PrefillTrace::dense, peer->q, peer->converted, a, size_t(rows) * t.k * sizeof(bf),
                  q.ext_oneapi_submit_barrier());
    }
    auto local = gemm(rows, a, t.data, t.row_scale, half, t.k, left, split);
    auto remote = here ? gemm(rows, a, t.upper, t.upper_scale, half, t.k, joined, split)
                       : peer->gemm(rows, peer->converted, other.data, other.row_scale, half, t.k, right, split);
    if (!here) {
      if (events)
        profile_transfer(peer->q, right, q, joined, size_t(rows) * half * sizeof(float));
      else
        peer_copy(PrefillTrace::dense, q, joined, right, size_t(rows) * half * sizeof(float), remote);
    }
    auto stitch = q.parallel_for(sycl::range<1>(size_t(rows) * half), [=](sycl::id<1> i) {
      const int offset = (i[0] / half) * 2 * half + i[0] % half;
      y[offset] = left[i];
      y[offset + half] = joined[i];
    });
    if (events) {
      events->add(local, key);
      events->add(stitch, "tp_join");
      if (here)
        events->add(remote, key);
      else if (peer->events)
        peer->events->add(remote, key);
    }
    return;
  }
  auto ev = gemm(rows, a, t.data, t.row_scale, t.n, t.k, y);
  if (events)
    events->add(ev, key);
}
void Layer::mv(const std::string &key, const float *x, float *y, int rows) {
  const auto &t = tensors.at(key);
  const int n = t.n, k = t.k;
  if (t.bf16 && n % 16 == 0) {
    project(key, cast_input(x, rows, k), y, rows);
    return;
  }
  // Route scores and the small projections with <16 or unaligned outputs.
  const float *w = static_cast<const float *>(t.data);
  const bf *h = static_cast<const bf *>(t.data);
  const bool half = t.bf16;
  if (rows >= router_min_rows && !half && key == "ffn_gate_inp.weight") {
    // Keep the scalar kernel's 128 lanes and FMA order for each score.
    // Only the weight load is shared across input rows. Zero padding
    // belongs in registers, never past the last input row.
    auto project = [&]<int M>() {
      const size_t groups = size_t(n) * ((rows + M - 1) / M);
      return q.parallel_for(sycl::nd_range<1>(groups * 128, 128), [=](sycl::nd_item<1> it) {
        const int index = it.get_group(0), row = index % n, base = index / n * M;
        float sum[M] = {};
        for (int j = it.get_local_id(0); j < k; j += 128) {
          const float wij = w[row * k + j];
#pragma unroll
          for (int r = 0; r < M; ++r)
            if (base + r < rows)
              sum[r] = sycl::fma(x[(base + r) * k + j], wij, sum[r]);
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
          float v = sycl::reduce_over_group(it.get_group(), sum[r], sycl::plus<float>());
          if (it.get_local_id(0) == 0 && base + r < rows)
            y[(base + r) * n + row] = v;
        }
      });
    };
    auto ev = rows == 2 ? project.template operator()<2>()
              : rows == 3 ? project.template operator()<3>()
              : rows <= 4 ? project.template operator()<4>()
                          : project.template operator()<8>();
    if (events)
      events->add(ev, key);
    return;
  }
  auto gemm = q.parallel_for(sycl::nd_range<1>(size_t(n) * rows * 128, 128), [=](sycl::nd_item<1> it) {
    const int index = it.get_group(0), row = index % n, input = index / n;
    float v = 0;
    for (int j = it.get_local_id(0); j < k; j += 128) {
      const float wij = half ? float(h[row * k + j]) : w[row * k + j];
      v = sycl::fma(x[input * k + j], wij, v);
    }
    v = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
    if (it.get_local_id(0) == 0)
      y[index] = v;
  });
  if (events)
    events->add(gemm, key);
}
void Layer::rms(const float *x, const float *scale, float *out, int n, float eps, int rows) {
  auto rms_event = q.parallel_for(sycl::nd_range<1>(rows * 256, 256), [=](sycl::nd_item<1> it) {
    const int base = it.get_group(0) * n;
    float v = 0;
    for (int i = it.get_local_id(0); i < n; i += 256)
      v += x[base + i] * x[base + i];
    float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / n + eps);
    for (int i = it.get_local_id(0); i < n; i += 256)
      out[base + i] = (x[base + i] * inv) * scale[i];
  });
  record(rms_event, "rms");
}
} // namespace xenithium::nemochonk
