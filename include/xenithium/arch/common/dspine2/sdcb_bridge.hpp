// B-Line v1.5.7 · DSpine2 SDCB (Soft-Token Dynamic Cluster Bridge / QSP-Bridge) host reference.
//
// Each of the 4 hops runs:
//   1. SwiGLU translator (bottleneck R=384) projecting h -> translated query u [M, H].
//   2. Hybrid vocabulary scoring:
//        - K_core static core tokens
//        - Top-2 dynamic clusters (from C clusters, cluster_size tokens each)
//        - Novelty deduplication mask (-1e9f) on any dynamic token already in K_core
//   3. Joint temperature-scaled softmax -> expected embedding e_in [M, H].
//   4. 8-head causal ALiBi spine (D_sp=512, NH=8, HD=64) across M proposals
//      + recurrent gating with aux_prev + RMS-scaled writeback + q_steer emission.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <vector>

namespace xenithium::arch::dspine2 {

struct SdcbConfig {
  int hidden = 2048;
  int trans_rank = 384;
  int d_sp = 512;
  int sp_heads = 8;
  int sp_head_dim = 64;
  int num_hops = 4;
  int k_core = 8192;
  int num_clusters = 1024;
  int cluster_size = 256;
  int top_clusters = 2;
  float temperature = 1.0f;
  float rms_eps = 1e-6f;
};

struct SdcbSlotState {
  int hidden = 0;
  int d_sp = 0;
  bool valid = false;
  std::vector<float> h_prev;    // [hidden]
  std::vector<float> aux_prev;  // [d_sp]

  void init(int h, int ds) {
    hidden = h;
    d_sp = ds;
    valid = false;
    h_prev.assign(static_cast<size_t>(h), 0.0f);
    aux_prev.assign(static_cast<size_t>(ds), 0.0f);
  }

  void reset() {
    valid = false;
    std::fill(h_prev.begin(), h_prev.end(), 0.0f);
    std::fill(aux_prev.begin(), aux_prev.end(), 0.0f);
  }

  void commit(const float *last_h, const float *last_aux) {
    if (last_h && static_cast<int>(h_prev.size()) == hidden) {
      std::copy(last_h, last_h + hidden, h_prev.begin());
    }
    if (last_aux && static_cast<int>(aux_prev.size()) == d_sp) {
      std::copy(last_aux, last_aux + d_sp, aux_prev.begin());
    }
    valid = true;
  }
};

struct SdcbHopWeightsHost {
  std::vector<float> norm_w;       // [H]
  std::vector<float> trans_gate;   // [R, H]
  std::vector<float> trans_up;     // [R, H]
  std::vector<float> trans_down;   // [H, R]
  std::vector<float> sp_in;        // [D_sp, H]
  std::vector<float> sp_q;         // [D_sp, D_sp]
  std::vector<float> sp_k;         // [D_sp, D_sp]
  std::vector<float> sp_v;         // [D_sp, D_sp]
  std::vector<float> sp_o;         // [D_sp, D_sp]
  std::vector<float> alibi_slopes; // [sp_heads]
  std::vector<float> rec_gate;     // [D_sp, 2*D_sp]
  std::vector<float> wb_proj;      // [H, D_sp]
  std::vector<float> wb_norm;      // [H]
  std::vector<float> steer_proj;   // [H, D_sp]
  float wb_scale = 0.25f;
};

struct SdcbSharedVocabHost {
  int vocab_size = 0;
  std::vector<float> lm_weight;        // [vocab_size, H]
  std::vector<float> embed_weight;     // [vocab_size, H]
  std::vector<int32_t> core_ids;       // [k_core]
  std::vector<float> cluster_centers;  // [num_clusters, H]
  std::vector<int32_t> cluster_ids;    // [num_clusters, cluster_size]
};

struct SdcbHopResult {
  std::vector<float> h_out;        // [M, H]
  std::vector<float> aux_out;      // [M, D_sp]
  std::vector<float> q_steer;      // [M, H]
  std::vector<float> e_in;         // [M, H]
  std::vector<float> last_probs;   // [M, k_core + top_clusters * cluster_size]
  std::vector<int32_t> dyn_masked_count;  // [M] count of duplicate dynamic tokens masked by -1e9
};

inline void sdcb_matvec(const float *W, const float *x, int rows, int cols, float *y) {
  for (int r = 0; r < rows; ++r) {
    const float *wr = W + static_cast<size_t>(r) * static_cast<size_t>(cols);
    float s = 0.0f;
    for (int c = 0; c < cols; ++c) s += wr[c] * x[c];
    y[r] = s;
  }
}

inline void sdcb_rmsnorm(const float *x, const float *w, int n, float eps, float *y) {
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

inline SdcbHopResult sdcb_hop_ref(const SdcbConfig &cfg,
                                  const SdcbHopWeightsHost &hw,
                                  const SdcbSharedVocabHost &voc,
                                  const SdcbSlotState &slot_state,
                                  const float *h_in,
                                  int M) {
  const int H = cfg.hidden;
  const int R = cfg.trans_rank;
  const int D = cfg.d_sp;
  const int NH = cfg.sp_heads;
  const int HD = cfg.sp_head_dim;
  const int Kc = static_cast<int>(voc.core_ids.size());
  const int topC = std::min(cfg.top_clusters, cfg.num_clusters);
  const int Kdyn = topC * cfg.cluster_size;
  const int Ktot = Kc + Kdyn;
  const float inv_temp = 1.0f / std::max(cfg.temperature, 1e-4f);

  std::unordered_set<int32_t> core_set(voc.core_ids.begin(), voc.core_ids.end());

  SdcbHopResult out;
  out.h_out.assign(static_cast<size_t>(M) * static_cast<size_t>(H), 0.0f);
  out.aux_out.assign(static_cast<size_t>(M) * static_cast<size_t>(D), 0.0f);
  out.q_steer.assign(static_cast<size_t>(M) * static_cast<size_t>(H), 0.0f);
  out.e_in.assign(static_cast<size_t>(M) * static_cast<size_t>(H), 0.0f);
  out.last_probs.assign(static_cast<size_t>(M) * static_cast<size_t>(Ktot), 0.0f);
  out.dyn_masked_count.assign(static_cast<size_t>(M), 0);

  std::vector<float> hn(static_cast<size_t>(H), 0.0f);
  std::vector<float> gbuf(static_cast<size_t>(R), 0.0f);
  std::vector<float> ubuf(static_cast<size_t>(R), 0.0f);
  std::vector<float> mid(static_cast<size_t>(R), 0.0f);
  std::vector<float> q_tr(static_cast<size_t>(H), 0.0f);
  std::vector<float> sp_x(static_cast<size_t>(M) * static_cast<size_t>(D), 0.0f);
  std::vector<float> sp_q_all(static_cast<size_t>(M) * static_cast<size_t>(D), 0.0f);
  std::vector<float> sp_k_all(static_cast<size_t>(M) * static_cast<size_t>(D), 0.0f);
  std::vector<float> sp_v_all(static_cast<size_t>(M) * static_cast<size_t>(D), 0.0f);

  // Step 1-3: Per-token SwiGLU translator + hybrid vocab scoring + expected embedding
  for (int m = 0; m < M; ++m) {
    const float *hm = h_in + static_cast<size_t>(m) * static_cast<size_t>(H);
    sdcb_rmsnorm(hm, hw.norm_w.data(), H, cfg.rms_eps, hn.data());
    sdcb_matvec(hw.trans_gate.data(), hn.data(), R, H, gbuf.data());
    sdcb_matvec(hw.trans_up.data(), hn.data(), R, H, ubuf.data());
    for (int r = 0; r < R; ++r) {
      const float sg = gbuf[static_cast<size_t>(r)] / (1.0f + std::exp(-gbuf[static_cast<size_t>(r)]));
      mid[static_cast<size_t>(r)] = sg * ubuf[static_cast<size_t>(r)];
    }
    sdcb_matvec(hw.trans_down.data(), mid.data(), H, R, q_tr.data());
    for (int d = 0; d < H; ++d) q_tr[static_cast<size_t>(d)] += hn[static_cast<size_t>(d)];

    // Route top-2 clusters by dot product against cluster_centers
    std::vector<std::pair<float, int>> cscores;
    cscores.reserve(static_cast<size_t>(cfg.num_clusters));
    for (int c = 0; c < cfg.num_clusters; ++c) {
      const float *cc = voc.cluster_centers.data() + static_cast<size_t>(c) * static_cast<size_t>(H);
      float dot = 0.0f;
      for (int d = 0; d < H; ++d) dot += q_tr[static_cast<size_t>(d)] * cc[d];
      cscores.push_back({dot, c});
    }
    std::partial_sort(cscores.begin(), cscores.begin() + topC, cscores.end(),
                      [](const auto &a, const auto &b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                      });

    // Score K_core + top-2 dynamic clusters with novelty mask -1e9
    std::vector<int32_t> cand_ids(static_cast<size_t>(Ktot), 0);
    std::vector<float> logits(static_cast<size_t>(Ktot), -1e9f);
    std::unordered_set<int32_t> seen_dyn;
    float max_l = -1e30f;

    for (int i = 0; i < Kc; ++i) {
      const int32_t tid = voc.core_ids[static_cast<size_t>(i)];
      cand_ids[static_cast<size_t>(i)] = tid;
      const float *wrow = voc.lm_weight.data() + static_cast<size_t>(tid) * static_cast<size_t>(H);
      float dot = 0.0f;
      for (int d = 0; d < H; ++d) dot += q_tr[static_cast<size_t>(d)] * wrow[d];
      const float lv = dot * inv_temp;
      logits[static_cast<size_t>(i)] = lv;
      if (lv > max_l) max_l = lv;
    }

    int masked = 0;
    for (int tc = 0; tc < topC; ++tc) {
      const int cid = cscores[static_cast<size_t>(tc)].second;
      for (int j = 0; j < cfg.cluster_size; ++j) {
        const int idx = Kc + tc * cfg.cluster_size + j;
        const int32_t tid = voc.cluster_ids[static_cast<size_t>(cid) * static_cast<size_t>(cfg.cluster_size) + static_cast<size_t>(j)];
        cand_ids[static_cast<size_t>(idx)] = tid;
        if (core_set.count(tid) > 0 || seen_dyn.count(tid) > 0) {
          logits[static_cast<size_t>(idx)] = -1e9f;
          ++masked;
        } else {
          seen_dyn.insert(tid);
          const float *wrow = voc.lm_weight.data() + static_cast<size_t>(tid) * static_cast<size_t>(H);
          float dot = 0.0f;
          for (int d = 0; d < H; ++d) dot += q_tr[static_cast<size_t>(d)] * wrow[d];
          const float lv = dot * inv_temp;
          logits[static_cast<size_t>(idx)] = lv;
          if (lv > max_l) max_l = lv;
        }
      }
    }
    out.dyn_masked_count[static_cast<size_t>(m)] = masked;

    // Joint temperature softmax & expected embedding assembly
    float denom = 0.0f;
    float *pm = out.last_probs.data() + static_cast<size_t>(m) * static_cast<size_t>(Ktot);
    for (int i = 0; i < Ktot; ++i) {
      const float e = (logits[static_cast<size_t>(i)] <= -1e8f) ? 0.0f : std::exp(logits[static_cast<size_t>(i)] - max_l);
      pm[i] = e;
      denom += e;
    }
    const float inv_d = 1.0f / std::max(denom, 1e-30f);
    float *em = out.e_in.data() + static_cast<size_t>(m) * static_cast<size_t>(H);
    for (int i = 0; i < Ktot; ++i) {
      pm[i] *= inv_d;
      if (pm[i] == 0.0f) continue;
      const float *erow = voc.embed_weight.data() + static_cast<size_t>(cand_ids[static_cast<size_t>(i)]) * static_cast<size_t>(H);
      for (int d = 0; d < H; ++d) em[d] += pm[i] * erow[d];
    }

    // Project expected embedding into D_sp spine space
    float *sxm = sp_x.data() + static_cast<size_t>(m) * static_cast<size_t>(D);
    sdcb_matvec(hw.sp_in.data(), em, D, H, sxm);
    sdcb_matvec(hw.sp_q.data(), sxm, D, D, sp_q_all.data() + static_cast<size_t>(m) * static_cast<size_t>(D));
    sdcb_matvec(hw.sp_k.data(), sxm, D, D, sp_k_all.data() + static_cast<size_t>(m) * static_cast<size_t>(D));
    sdcb_matvec(hw.sp_v.data(), sxm, D, D, sp_v_all.data() + static_cast<size_t>(m) * static_cast<size_t>(D));
  }

  // Step 4: 8-head causal ALiBi spine across M proposals + recurrent gating + RMS writeback
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  std::vector<float> att_buf(static_cast<size_t>(D), 0.0f);
  std::vector<float> sp_o_buf(static_cast<size_t>(D), 0.0f);
  std::vector<float> gate_in(static_cast<size_t>(2 * D), 0.0f);
  std::vector<float> gate_v(static_cast<size_t>(D), 0.0f);
  std::vector<float> wb_raw(static_cast<size_t>(H), 0.0f);
  std::vector<float> wb_normed(static_cast<size_t>(H), 0.0f);

  for (int m = 0; m < M; ++m) {
    std::fill(att_buf.begin(), att_buf.end(), 0.0f);
    for (int h = 0; h < NH; ++h) {
      const float slope = hw.alibi_slopes[static_cast<size_t>(h)];
      const float *qm = sp_q_all.data() + static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(h * HD);
      float sc[16] = {};
      float max_s = -1e30f;
      for (int j = 0; j <= m; ++j) {
        const float *kj = sp_k_all.data() + static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(h * HD);
        float dot = 0.0f;
        for (int d = 0; d < HD; ++d) dot += qm[d] * kj[d];
        const float s = dot * scale - slope * static_cast<float>(m - j);
        sc[j] = s;
        if (s > max_s) max_s = s;
      }
      float den = 0.0f;
      for (int j = 0; j <= m; ++j) {
        sc[j] = std::exp(sc[j] - max_s);
        den += sc[j];
      }
      const float inv_d = 1.0f / std::max(den, 1e-30f);
      float *oh = att_buf.data() + static_cast<size_t>(h * HD);
      for (int j = 0; j <= m; ++j) {
        const float p = sc[j] * inv_d;
        const float *vj = sp_v_all.data() + static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(h * HD);
        for (int d = 0; d < HD; ++d) oh[d] += p * vj[d];
      }
    }
    sdcb_matvec(hw.sp_o.data(), att_buf.data(), D, D, sp_o_buf.data());
    const float *sxm = sp_x.data() + static_cast<size_t>(m) * static_cast<size_t>(D);
    for (int d = 0; d < D; ++d) sp_o_buf[static_cast<size_t>(d)] += sxm[d];

    // Recurrent gate combining sp_o_buf with aux_prev (from slot_state if valid, else zero)
    for (int d = 0; d < D; ++d) {
      gate_in[static_cast<size_t>(d)] = sp_o_buf[static_cast<size_t>(d)];
      gate_in[static_cast<size_t>(D + d)] = slot_state.valid ? slot_state.aux_prev[static_cast<size_t>(d)] : 0.0f;
    }
    sdcb_matvec(hw.rec_gate.data(), gate_in.data(), D, 2 * D, gate_v.data());
    float *auxm = out.aux_out.data() + static_cast<size_t>(m) * static_cast<size_t>(D);
    for (int d = 0; d < D; ++d) {
      const float g = 1.0f / (1.0f + std::exp(-gate_v[static_cast<size_t>(d)]));
      const float prev = slot_state.valid ? slot_state.aux_prev[static_cast<size_t>(d)] : 0.0f;
      auxm[d] = g * sp_o_buf[static_cast<size_t>(d)] + (1.0f - g) * prev;
    }

    // RMS-scaled writeback + q_steer emission
    sdcb_matvec(hw.wb_proj.data(), auxm, H, D, wb_raw.data());
    sdcb_rmsnorm(wb_raw.data(), hw.wb_norm.data(), H, cfg.rms_eps, wb_normed.data());
    const float *hm = h_in + static_cast<size_t>(m) * static_cast<size_t>(H);
    float *ho = out.h_out.data() + static_cast<size_t>(m) * static_cast<size_t>(H);
    for (int d = 0; d < H; ++d) ho[d] = hm[d] + hw.wb_scale * wb_normed[static_cast<size_t>(d)];
    sdcb_matvec(hw.steer_proj.data(), auxm, H, D, out.q_steer.data() + static_cast<size_t>(m) * static_cast<size_t>(H));
  }
  return out;
}

}  // namespace xenithium::arch::dspine2
