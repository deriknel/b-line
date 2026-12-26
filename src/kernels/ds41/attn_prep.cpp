// Xenithium · ds41 attention prep kernels: q rope, kv prep (norm, rope, fp8 round trip, ring / linear store), compressor.
// Compile-only: not run on a card. Our port on Xenithium (Niluthon, Apache-2.0).
#include <stdexcept>
#include "arch/ds41/launch_stats.hpp"

#include "attn.hpp"
#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace {
class AttnQRopeK;
class AttnKvPrepK;
class DsparkRopeTableK;
class AttnKvPrepDspark3K;
class AttnCompressK;
class AttnCompStateK;
class AttnNopK;

sycl::event nop(sycl::queue &q) {
  return q.submit([](sycl::handler &h) { h.single_task<AttnNopK>([] {}); });
}
}  // namespace

sycl::event attn_q_rope(sycl::queue &q, const A::QRopeArgs &args) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (args.f64) throw std::invalid_argument("attn_q_rope: the double-precision angle is host only (no fp64 on the B70)");
  const QRopeArgs a = args;
  return q.parallel_for<AttnQRopeK>(sycl::range<1>(static_cast<size_t>(a.tokens) * a.heads), [=](sycl::id<1> id) {
    const int t = static_cast<int>(id[0]) / a.heads;
    uint16_t *row = a.q + static_cast<int64_t>(id[0]) * kD + kD - kRope;
    float tail[kRope];
    for (int i = 0; i < kRope; ++i) tail[i] = bf16f(row[i]);
    rope_tail<false>(tail, a.inv, a.pos[t]);
    for (int i = 0; i < kRope; ++i) row[i] = f2bf(tail[i]);
  });
}

sycl::event attn_kv_prep(sycl::queue &q, const A::KvPrepArgs &args) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (args.f64) throw std::invalid_argument("attn_kv_prep: f64 is host only");
  const KvPrepArgs a = args;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<PrepSlm, 0> slm(h);
    sycl::local_accessor<float, 1> tmp(sycl::range<1>(kD), h);
    h.parallel_for<AttnKvPrepK>(sycl::nd_range<1>(static_cast<size_t>(a.tokens) * kPrepWG, kPrepWG), [=](sycl::nd_item<1> it) {
      PrepSlm &S = *slm.get_multi_ptr<sycl::access::decorated::no>().get();
      float *tp = &tmp[0];
      const auto grp = it.get_group();
      const int li = static_cast<int>(it.get_local_id(0)), t = static_cast<int>(it.get_group(0));
      prep_load_bf16(li, a.x + static_cast<int64_t>(t) * kD, tp);
      rmsnorm_a(S, li, tp, kD);
      sycl::group_barrier(grp);
      rmsnorm_b(S, li, a.norm_w, kD, a.eps);
      sycl::group_barrier(grp);
      if (li == 0) {
        rope_tail<false>(S.row + kD - kRope, a.inv, a.pos[t]);
        for (int i = kD - kRope; i < kD; ++i) S.row[i] = bfround(S.row[i]);
      }
      sycl::group_barrier(grp);
      if (a.fq_fp8 && li < kD / 32) fq_fp8_block(S.row + li * 32, 32, 32);
      sycl::group_barrier(grp);
      if (a.ring) {
        uint16_t *dst = a.ring + static_cast<int64_t>(t) * a.ring_tok_stride + static_cast<int64_t>(a.pos[t] % kWindow) * kD;
        for (int i = 0; i < 4; ++i) dst[li * 4 + i] = f2bf(S.row[li * 4 + i]);
      }
      if (a.lin) {
        uint16_t *dst = a.lin + ((a.lin_rel || a.lin_by_token) ? static_cast<int64_t>(t) : (a.pos[t] - a.lin0)) * kD;  // c785 lin_rel, c774 lin_by_token
        for (int i = 0; i < 4; ++i) dst[li * 4 + i] = f2bf(S.row[li * 4 + i]);
      }
    });
  });
}

sycl::event dspark_rope_table_fill(sycl::queue &q, const int64_t *pos, int t0, int n_active, const float *inv, float *cos_sin_out, int64_t row_stride) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (n_active < 0 || t0 < 0 || row_stride < kRope) throw std::invalid_argument("dspark_rope_table_fill: invalid range or row_stride");
  if (n_active == 0) return nop(q);
  if (!pos || !inv || !cos_sin_out) throw std::invalid_argument("dspark_rope_table_fill: null pointer");
  const size_t total = static_cast<size_t>(n_active) * static_cast<size_t>(kRope / 2);
  return q.parallel_for<DsparkRopeTableK>(sycl::range<1>(total), [=](sycl::id<1> id) {
    const int idx = static_cast<int>(id[0]);
    const int r = idx / (kRope / 2);
    const int p = idx - r * (kRope / 2);
    dspark_rope_pair_fill(pos[t0 + r], inv, p, cos_sin_out + static_cast<int64_t>(r) * row_stride);
  });
}

sycl::event attn_kv_prep_dspark3(sycl::queue &q, const A::DsparkKvPrep3Args &args) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (args.f64) throw std::invalid_argument("attn_kv_prep_dspark3: f64 is host only");
  dspark_prep3_validate(args);
  if (args.tokens == 0) return nop(q);
  const DsparkKvPrep3Args a = args;
  const size_t ng = static_cast<size_t>(a.stages) * static_cast<size_t>(a.tokens);
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<PrepSlm, 0> slm(h);
    sycl::local_accessor<float, 1> tmp(sycl::range<1>(kD), h);
    h.parallel_for<AttnKvPrepDspark3K>(sycl::nd_range<1>(ng * kPrepWG, kPrepWG), [=](sycl::nd_item<1> it) {
      PrepSlm &S = *slm.get_multi_ptr<sycl::access::decorated::no>().get();
      float *tp = &tmp[0];
      const auto grp = it.get_group();
      const int li = static_cast<int>(it.get_local_id(0));
      const int g = static_cast<int>(it.get_group(0));
      const int stage = g / a.tokens;
      const int r = g - stage * a.tokens;
      const int64_t pos_r = a.pos[r];
      if (pos_r < 0) return;  // uniform across WG; prevents OOB negative modulo on ring_base
      dspark_prep3_load_bf16(li, a.x + static_cast<int64_t>(r) * a.x_row_stride, stage, a.stages, a.tp_ranks, tp);
      rmsnorm_a(S, li, tp, kD);
      sycl::group_barrier(grp);
      rmsnorm_b(S, li, a.norm_w[stage], kD, a.eps);
      sycl::group_barrier(grp);
      dspark_prep3_rope(S, li, stage, r, a);
      sycl::group_barrier(grp);
      if (a.fq_fp8 && li < kD / 32) fq_fp8_block(S.row + li * 32, 32, 32);
      sycl::group_barrier(grp);
      uint16_t *dst = a.ring_base + static_cast<int64_t>(stage) * a.ring_stage_stride +
                      static_cast<int64_t>(pos_r % kWindow) * a.ring_row_stride;
      dspark_prep3_store_ring(S, li, dst);
    });
  });
}

sycl::event attn_compress(sycl::queue &q, const A::CompressArgs &args) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (args.ratio != 1 && args.ratio != 2) throw std::invalid_argument("attn_compress: ratio must be 1 or 2");
  if (args.f64) throw std::invalid_argument("attn_compress: f64 is host only");
  const CompressArgs a = args;
  // c694 step graph: dynamic decode variant (fixed 1-group grid for n == 1, reads pos0 from device; an even ratio-2
  // position makes the group return early, matching the eager nop path's no-op).
  const bool dyn = a.pos0_dev != nullptr;
  const int ng = dyn ? (a.n + a.ratio - 1) / a.ratio : comp_groups(a);  // c785: a window of n rows completes at most ceil(n / ratio) groups (n == 1: one, as before)
  if (ng <= 0) return nop(q);  // nothing completes in this batch
  const int64_t j0 = comp_first_group(a);
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<CompSlm, 0> slm(h);
    h.parallel_for<AttnCompressK>(sycl::nd_range<1>(static_cast<size_t>(ng) * kPrepWG, kPrepWG), [=](sycl::nd_item<1> it) {
      CompSlm &S = *slm.get_multi_ptr<sycl::access::decorated::no>().get();
      const auto grp = it.get_group();
      const int li = static_cast<int>(it.get_local_id(0)), g = static_cast<int>(it.get_group(0));
      int64_t pos0 = a.pos0, j = j0 + g;
      if (a.pos0_dev) {
        pos0 = *a.pos0_dev;
        const int64_t jb = pos0 / a.ratio;
        const int64_t jfirst = ((jb + 1) * a.ratio - 1 >= pos0) ? jb : jb + 1;
        const int64_t last_end = (pos0 + a.n) / a.ratio;
        const int ngd = last_end > jfirst ? static_cast<int>(last_end - jfirst) : 0;
        if (g >= ngd) return;
        j = jfirst + g;
      }
      const int64_t gstart = j * a.ratio;
      const float *kvp[2], *scp[2];
      for (int m = 0; m < a.ratio; ++m) {
        const int64_t p = gstart + m;
        if (p >= pos0) {
          kvp[m] = a.kv + (p - pos0) * kD;
          scp[m] = a.score ? a.score + (p - pos0) * kD : nullptr;
        } else {
          kvp[m] = a.st_kv + (p % a.ratio) * kD;
          scp[m] = a.st_score + (p % a.ratio) * kD;
        }
      }
      comp_pool(S, li, a.ratio, kvp, scp);
      sycl::group_barrier(grp);
      comp_norm(S, li, a.norm_w, a.eps);
      comp_emit_latent(S, li, a.latent ? a.latent + static_cast<int64_t>(g) * kD : nullptr);
      sycl::group_barrier(grp);
      comp_rope(S, li, a.inv, gstart, false);
      sycl::group_barrier(grp);
      comp_quant(S, li, a.fq_fp4);
      sycl::group_barrier(grp);
      comp_store(S, li, a.pool + j * kD);
    });
  });
}

// the unfinished tail group of the batch goes to the state (run after attn_compress: it reads the old state)
sycl::event attn_comp_state_save(sycl::queue &q, const A::CompressArgs &args) {
  ::xenithium::arch::ds41::note_launch();
  using namespace A;
  if (args.ratio < 2) return nop(q);
  const CompressArgs a = args;
  const bool dyn = a.pos0_dev != nullptr;  // c694 step graph: fixed n-row decode launch, pos0 on device; rows with no tail return
  int64_t end = a.pos0 + a.n, tail = end / a.ratio * a.ratio, p0 = tail > a.pos0 ? tail : a.pos0;
  if (!dyn && p0 >= end) return nop(q);
  const size_t rows = static_cast<size_t>(dyn ? a.n : (end - p0));
  return q.parallel_for<AttnCompStateK>(sycl::range<2>(rows, kD), [=](sycl::id<2> id) {
    int64_t pos0 = a.pos0, pp0 = p0;
    if (a.pos0_dev) {
      pos0 = *a.pos0_dev;
      const int64_t e = pos0 + a.n, t = e / a.ratio * a.ratio;
      pp0 = t > pos0 ? t : pos0;
      if (pp0 >= e) return;
    }
    const int64_t p = pp0 + static_cast<int64_t>(id[0]);
    if (p >= pos0 + a.n) return;
    const int c = static_cast<int>(id[1]), slot = static_cast<int>(p % a.ratio);
    a.st_kv[slot * kD + c] = a.kv[(p - pos0) * kD + c];
    a.st_score[slot * kD + c] = a.score[(p - pos0) * kD + c];
  });
}

}  // namespace xenithium::kernels::ds41
