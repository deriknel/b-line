// B-Line · Zero-spill BMG 128-GRF ESIMD block Walsh-Hadamard transform (B = 128 | 256).
// Cooperative in-SLM butterfly: each work-item owns 64 floats (4 GRF), peak ~16 GRF, 0 B spill.
// Exact Sylvester natural order: bit-identical to xenithium::kernels::hadamard_transform_bf16_host / _f32.
#include "xenithium/kernels/hadamard.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

template <typename T>
struct HadamardArgs {
  const T *src;
  T *dst;
  int rows;
  int dim;
  int ld_src;
  int ld_dst;
  int nb;
};
static_assert(sizeof(HadamardArgs<bf16>) <= 64, "compact ESIMD payload");
static_assert(sizeof(HadamardArgs<float>) <= 64, "compact ESIMD payload");

template <int Hh>
inline void wht_stage_64(esimd::simd<float, 64> &v) SYCL_ESIMD_FUNCTION {
  auto mv = v.template bit_cast_view<float, 64 / (2 * Hh), 2 * Hh>();
  const esimd::simd<float, 32> a = mv.template select<64 / (2 * Hh), 1, Hh, 1>(0, 0);
  const esimd::simd<float, 32> c = mv.template select<64 / (2 * Hh), 1, Hh, 1>(0, Hh);
  mv.template select<64 / (2 * Hh), 1, Hh, 1>(0, 0) = a + c;
  mv.template select<64 / (2 * Hh), 1, Hh, 1>(0, Hh) = a - c;
  if constexpr (2 * Hh < 64) wht_stage_64<2 * Hh>(v);
}

template <typename T, int B>
struct HadamardWhtK;

template <typename T, int B>
sycl::event launch_wht_esimd(sycl::queue &q, const T *src, T *dst, int rows, int dim,
                             int ld_src, int ld_dst, const sycl::event *dep) {
  static_assert(B == 128 || B == 256, "B must be 128 or 256");
  const int nb = dim / B;
  const size_t total_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nb);
  const HadamardArgs<T> a{src, dst, rows, dim, ld_src, ld_dst, nb};

  if constexpr (B == 128) {
    // 1-thread pure-register H128: ZERO SLM, ZERO barriers, ~16 GRF on BMG 128-GRF, race-free in-place!
    constexpr size_t kWg = 16u;
    const size_t g_sz = ((total_blocks + kWg - 1u) / kWg) * kWg;
    return q.submit([&](sycl::handler &h) {
      if (dep && !q.is_in_order()) h.depends_on(*dep);
      h.parallel_for<HadamardWhtK<T, 128>>(
          sycl::nd_range<1>(sycl::range<1>(g_sz), sycl::range<1>(kWg)),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t blk_id = it.get_global_id(0);
            const size_t total = static_cast<size_t>(a.rows) * static_cast<size_t>(a.nb);
            if (blk_id >= total) return;
            const size_t r = blk_id / static_cast<size_t>(a.nb);
            const size_t b = blk_id - r * static_cast<size_t>(a.nb);
            const T *sp = a.src + r * static_cast<size_t>(a.ld_src) + b * 128u;
            esimd::simd<float, 64> v0 = esimd::block_load<T, 64>(sp);
            esimd::simd<float, 64> v1 = esimd::block_load<T, 64>(sp + 64u);
            wht_stage_64<1>(v0);
            wht_stage_64<1>(v1);
            T *dp = a.dst + r * static_cast<size_t>(a.ld_dst) + b * 128u;
            esimd::block_store<T, 64>(dp, esimd::simd<T, 64>((v0 + v1) * 0.08838834764831845f));
            esimd::block_store<T, 64>(dp + 64u, esimd::simd<T, 64>((v0 - v1) * 0.08838834764831845f));
          });
    });
  } else {
    constexpr int kItems = 4;
    constexpr uint32_t kSlmBytes = 2048u;
    return q.submit([&](sycl::handler &h) {
      if (dep && !q.is_in_order()) h.depends_on(*dep);
      h.parallel_for<HadamardWhtK<T, 256>>(
          sycl::nd_range<1>(sycl::range<1>(total_blocks * static_cast<size_t>(kItems)),
                            sycl::range<1>(static_cast<size_t>(kItems))),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init(kSlmBytes);
            const size_t blk_id = it.get_group(0);
            const uint32_t t = static_cast<uint32_t>(it.get_local_id(0));
            const size_t r = blk_id / static_cast<size_t>(a.nb);
            const size_t b = blk_id - r * static_cast<size_t>(a.nb);
            const T *sp = a.src + r * static_cast<size_t>(a.ld_src) + b * 256u + static_cast<size_t>(t) * 64u;
            esimd::simd<float, 64> v = esimd::block_load<T, 64>(sp);
            wht_stage_64<1>(v);
            esimd::slm_block_store<float, 64>(t * 256u, v);
            esimd::barrier();
            const esimd::simd<float, 64> p1 = esimd::slm_block_load<float, 64>((t ^ 1u) * 256u);
            v = ((t & 1u) == 0u) ? (v + p1) : (p1 - v);
            esimd::slm_block_store<float, 64>(1024u + t * 256u, v);
            esimd::barrier();
            const esimd::simd<float, 64> p2 = esimd::slm_block_load<float, 64>(1024u + (t ^ 2u) * 256u);
            v = ((t & 2u) == 0u) ? (v + p2) : (p2 - v);
            v *= 0.0625f;
            T *dp = a.dst + r * static_cast<size_t>(a.ld_dst) + b * 256u + static_cast<size_t>(t) * 64u;
            esimd::block_store<T, 64>(dp, esimd::simd<T, 64>(v));
          });
    });
  }
}

template <typename T>
sycl::event dispatch_wht(sycl::queue &q, const T *src, T *dst, int rows, int dim, int block_size,
                         int ld_src, int ld_dst, const sycl::event *dep) {
  if (rows < 0) throw std::invalid_argument("hadamard_transform: negative rows");
  if (block_size != 128 && block_size != 256) {
    throw std::invalid_argument("hadamard_transform: block_size must be 128 or 256");
  }
  if (dim <= 0 || (dim % block_size) != 0) {
    throw std::invalid_argument("hadamard_transform: dim must be a positive multiple of block_size");
  }
  const int s_ld = (ld_src > 0) ? ld_src : dim;
  const int d_ld = (ld_dst > 0) ? ld_dst : dim;
  if (s_ld < dim || d_ld < dim) throw std::invalid_argument("hadamard_transform: ld < dim");
  if (src == dst && s_ld != d_ld) throw std::invalid_argument("hadamard_transform: in-place requires ld_src == ld_dst");
  if (rows == 0) return dep ? *dep : sycl::event{};
  if (!src || !dst) throw std::invalid_argument("hadamard_transform: null pointer");
  if (block_size == 128) return launch_wht_esimd<T, 128>(q, src, dst, rows, dim, s_ld, d_ld, dep);
  return launch_wht_esimd<T, 256>(q, src, dst, rows, dim, s_ld, d_ld, dep);
}

}  // namespace

sycl::event hadamard_transform_bf16(sycl::queue &q, const bf16 *src, bf16 *dst, int rows, int dim, int block_size,
                                    int ld_src, int ld_dst, const sycl::event *dep) {
  return dispatch_wht<bf16>(q, src, dst, rows, dim, block_size, ld_src, ld_dst, dep);
}

sycl::event hadamard_transform_f32_gpu(sycl::queue &q, const float *src, float *dst, int rows, int dim, int block_size,
                                       int ld_src, int ld_dst, const sycl::event *dep) {
  return dispatch_wht<float>(q, src, dst, rows, dim, block_size, ld_src, ld_dst, dep);
}

}  // namespace xenithium::kernels
