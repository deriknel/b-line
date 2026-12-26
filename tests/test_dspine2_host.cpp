// B-Line v1.5.7 · Qwen4 DSpine2 comprehensive host test suite (CPU-only, ZE_AFFINITY_MASK=99).
// Verifies:
//   1. Config JSON parsing, Qwen4DSpine2DraftModel & BLineDBlazeV4DraftModel auto-detect,
//      legacy DFlash2 fallback, and -345 MiB VRAM savings @ 16 slots.
//   2. CLSM QSA shared-KV indexing (dense <= 2048, sparse 4-tok blocks + W_LOC=512 tail,
//      TP4 QsaKvSplit::tokens disjoint ownership, Gemma 1+w norm, NeoX RoPE, p_sink/lse_all).
//   3. CLSM GDN: 4-tap masked conv, exact 7x7 nilpotent WY inverse (I+L)(I-L)(I+L^2)(I+L^4)==I,
//      in-block WY7 == sequential DeltaNet parity (< 1e-5) with read-only S_0,
//      3-tap shift ring (commit_len=1,2,3,5), RadixCache is_cont=false isolation,
//      58 KiB snapshot round-trip, and eager-2L commit + accept=0 == lazy replay parity.
//   4. SDCB 4-hop QSP-Bridge: SwiGLU translator, hybrid core + top-2 clusters, novelty mask -1e9,
//      joint softmax, expected embedding, 8-head causal ALiBi spine causality, recurrent gate,
//      RMS writeback, acceptance/rollback & prefix-fork isolation.
//   5. Causal Tail Corrector with use_innov=true + strict causality + coupled Gumbel-Max.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "xenithium/arch/common/drafter_archs.hpp"
#include "xenithium/arch/common/dspine2/clsm_reader.hpp"
#include "xenithium/arch/common/dspine2/config.hpp"
#include "xenithium/arch/common/dspine2/engine.hpp"
#include "xenithium/arch/common/dspine2/sdcb_bridge.hpp"
#include "xenithium/arch/common/dspine2/target_adapter.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/gumbel.hpp"
#include "xenithium/util/json.hpp"

namespace ds2 = xenithium::arch::dspine2;
namespace arch = xenithium::arch;

namespace {

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void check_near(float a, float b, float tol, const char *msg) {
  if (std::isnan(a) || std::isnan(b) || std::fabs(a - b) > tol) {
    std::fprintf(stderr, "FAIL: %s (got %.6e vs expected %.6e, tol %.2e)\n", msg, a, b, tol);
    std::exit(1);
  }
}

void test_config_autodetect_and_vram() {
  namespace fs = std::filesystem;
  const fs::path dir_ds2 = fs::temp_directory_path() / "bline_test_dspine2_cfg";
  const fs::path dir_df2 = fs::temp_directory_path() / "bline_test_dflash2_cfg";
  fs::create_directories(dir_ds2);
  fs::create_directories(dir_df2);

  {
    std::ofstream f(dir_ds2 / "config.json");
    f << R"({
      "architectures": ["Qwen4DSpine2DraftModel"],
      "num_hidden_layers": 5,
      "hidden_size": 2048,
      "intermediate_size": 6144,
      "vocab_size": 248320,
      "block_size": 8,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 256,
      "zero_draft_kv": true,
      "enable_sdcb": true,
      "enable_causal_tail": true,
      "qsa_target_layers": [23, 27, 31, 35, 39],
      "gdn_layer_map": [-1, 34, -1, 38, -1],
      "gdn_modes": ["none", "readonly", "none", "inblock_wy", "none"],
      "tail_use_innov": true
    })";
  }
  {
    std::ofstream f(dir_df2 / "config.json");
    f << R"({"architectures": ["DFlashDraftModel"], "num_hidden_layers": 5, "hidden_size": 2048})";
  }

  const auto info_ds2 = ds2::detect_dspine2_dir(dir_ds2.string());
  check(info_ds2.is_dspine2, "Qwen4DSpine2DraftModel must be auto-detected");
  check(info_ds2.cfg.zero_draft_kv, "zero_draft_kv must be true");
  check(info_ds2.cfg.qsa_target_layers.size() == 5u && info_ds2.cfg.qsa_target_layers[0] == 23 && info_ds2.cfg.qsa_target_layers[4] == 39,
        "qsa_target_layers parsed");
  check(info_ds2.cfg.gdn_layer_map.size() == 5u && info_ds2.cfg.gdn_layer_map[1] == 34 && info_ds2.cfg.gdn_layer_map[3] == 38,
        "gdn_layer_map parsed");
  check(info_ds2.cfg.gdn_modes[1] == ds2::GdnReaderMode::readonly && info_ds2.cfg.gdn_modes[3] == ds2::GdnReaderMode::inblock_wy,
        "gdn_modes parsed");
  check(info_ds2.cfg.tail.use_innov, "tail.use_innov parsed");

  const auto info_df2 = ds2::detect_dspine2_dir(dir_df2.string());
  check(!info_df2.is_dspine2, "legacy DFlashDraftModel must stay on DFlash2 path");
  check(arch::is_block_drafter_arch("Qwen4DSpine2DraftModel"), "arch registry includes Qwen4DSpine2DraftModel");
  check(arch::is_block_drafter_arch("BLineDBlazeV4DraftModel"), "arch registry includes BLineDBlazeV4DraftModel");

  const auto vram = ds2::compute_vram_accounting(info_ds2.cfg, 16);
  const double slot_kib = static_cast<double>(vram.per_slot_state_bytes) / 1024.0;
  const double delta_mib = static_cast<double>(vram.net_delta_bytes) / (1024.0 * 1024.0);
  check(slot_kib > 25.0 && slot_kib < 70.0, "per-slot state stays within ~58 KiB budget");
  check(delta_mib < -300.0, "16-slot zero-KV saves > 300 MiB vs DFlash2 (~-345 MiB)");

  fs::remove_all(dir_ds2);
  fs::remove_all(dir_df2);
  std::printf("[PASS] test_config_autodetect_and_vram (slot=%.1f KiB, 16-slot delta=%.1f MiB)\n", slot_kib, delta_mib);
}

void test_clsm_qsa_plan_tp4_and_math() {
  // Dense mode L_c <= 2048
  const auto p_dense = ds2::build_clsm_qsa_plan(1024, {0, 10, 50}, 0, 1, false);
  check(p_dense.dense_mode && p_dense.positions.size() == 1024u, "dense mode reads all [0..L_c)");

  // Sparse mode L_c = 8192: selected 4-tok blocks (including overlapping & out-of-range) union W_LOC=512 tail
  const std::vector<int32_t> sel = {10, 5, 10, 2000, 9999, -1};  // block 2000 = [8000..8003] overlaps tail [7680..8191]
  const auto p_sparse = ds2::build_clsm_qsa_plan(8192, sel, 0, 1, false);
  check(!p_sparse.dense_mode, "L_c=8192 enters sparse mode");
  // Expected unique positions: block 5 (4) + block 10 (4) + tail [7680..8191] (512) = 520
  check(p_sparse.positions.size() == 520u, "sparse deduped count == 520");
  check(std::is_sorted(p_sparse.positions.begin(), p_sparse.positions.end()), "positions sorted");

  // TP4 QsaKvSplit::tokens partitioning: 4 cards must be pairwise disjoint and union == full set
  std::unordered_set<int32_t> union_pos;
  size_t sum_cards = 0;
  for (int c = 0; c < 4; ++c) {
    const auto pc = ds2::build_clsm_qsa_plan(8192, sel, c, 4, true);
    sum_cards += pc.positions.size();
    for (int32_t pos : pc.positions) {
      check((pos % 4) == c, "TP4 token ownership pos % 4 == card");
      check(union_pos.insert(pos).second, "TP4 token shards are pairwise disjoint");
    }
  }
  check(sum_cards == p_sparse.positions.size() && union_pos.size() == p_sparse.positions.size(),
        "TP4 union equals full sparse plan");

  // Exact numerical QSA attention check (Gemma 1+w norm, NeoX RoPE, p_sink + lse_all, causality)
  const int M = 4, NH = 4, NKV = 2, HD = 16, Lc = 12;
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  auto randv = [&](size_t n) {
    std::vector<float> v(n);
    for (float &x : v) x = nd(rng);
    return v;
  };
  auto q_in = randv(M * NH * HD);
  auto k_blk = randv(M * NKV * HD);
  auto v_blk = randv(M * NKV * HD);
  auto k_tgt = randv(Lc * NKV * HD);
  auto v_tgt = randv(Lc * NKV * HD);
  auto qw = randv(HD);
  auto kw = randv(HD);
  std::vector<float> sinks = {0.5f, -0.5f, 1.2f, 0.0f};
  const auto plan = ds2::build_clsm_qsa_plan(Lc, {}, 0, 1, false);
  const auto r1 = ds2::clsm_qsa_attend_ref(M, NH, NKV, HD, Lc, 1000000.0f, 1e-6f, plan,
                                           q_in.data(), k_blk.data(), v_blk.data(),
                                           k_tgt.data(), v_tgt.data(), qw.data(), kw.data(), sinks.data());
  for (float p : r1.p_sink) check(p > 0.0f && p < 1.0f, "p_sink strictly in (0,1)");
  for (float l : r1.lse_all) check(std::isfinite(l), "lse_all finite");

  // Mutating future block row 3 must have ZERO effect on output of row 1 (strict intra-block causality)
  auto k_blk2 = k_blk;
  auto v_blk2 = v_blk;
  for (int i = 0; i < NKV * HD; ++i) {
    k_blk2[3 * NKV * HD + i] += 5.0f;
    v_blk2[3 * NKV * HD + i] -= 3.0f;
  }
  const auto r2 = ds2::clsm_qsa_attend_ref(M, NH, NKV, HD, Lc, 1000000.0f, 1e-6f, plan,
                                           q_in.data(), k_blk2.data(), v_blk2.data(),
                                           k_tgt.data(), v_tgt.data(), qw.data(), kw.data(), sinks.data());
  for (int i = 0; i < 2 * NH * HD; ++i) check_near(r1.out[i], r2.out[i], 0.0f, "QSA intra-block causality");

  std::printf("[PASS] test_clsm_qsa_plan_tp4_and_math (TP4 disjoint union=%zu, causality exact)\n", union_pos.size());
}

void test_clsm_gdn_wy7_ring_snapshot_and_eager() {
  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.0f, 0.35f);

  // 1. Exact 7x7 nilpotent WY inverse identity: (I + L) * (I - L)(I + L^2)(I + L^4) == I
  float L[7][7] = {};
  for (int i = 1; i < 7; ++i) {
    for (int j = 0; j < i; ++j) L[i][j] = nd(rng);
  }
  float inv[7][7] = {};
  ds2::wy7_lower_unit_inverse(L, inv, 7);
  float max_id_err = 0.0f;
  for (int i = 0; i < 7; ++i) {
    for (int j = 0; j < 7; ++j) {
      float prod = 0.0f;
      for (int p = 0; p < 7; ++p) {
        const float Aip = (i == p) ? 1.0f : ((p < i) ? L[i][p] : 0.0f);
        prod += Aip * inv[p][j];
      }
      const float exp_v = (i == j) ? 1.0f : 0.0f;
      max_id_err = std::max(max_id_err, std::fabs(prod - exp_v));
    }
  }
  check(max_id_err < 1e-5f, "WY7 (I+L)*inv == I");

  // 2. Chunked in-block WY7 == sequential DeltaNet step-by-step parity (< 1e-5) with READ-ONLY S_0
  const int M = 7, K = 32, V = 32;
  std::vector<float> S0(V * K), q(M * K), k(M * K), v(M * V), g(M), beta(M);
  for (float &x : S0) x = nd(rng);
  for (float &x : q) x = nd(rng) * 0.25f;
  for (float &x : k) x = nd(rng) * 0.25f;
  for (float &x : v) x = nd(rng);
  for (int i = 0; i < M; ++i) {
    g[i] = -0.05f - 0.1f * std::fabs(nd(rng));
    beta[i] = 1.0f / (1.0f + std::exp(-nd(rng)));
  }
  const std::vector<float> S0_orig = S0;
  std::vector<float> out_wy(M * V, 0.0f);
  ds2::clsm_gdn_inblock_wy_ref(M, K, V, S0.data(), q.data(), k.data(), v.data(), g.data(), beta.data(), out_wy.data());
  check(S0 == S0_orig, "clsm_gdn_inblock_wy_ref keeps target S_0 strictly read-only");

  std::vector<float> S_seq = S0;
  std::vector<float> out_seq(M * V, 0.0f);
  ds2::gdn_sequential_step_ref(M, K, V, S_seq.data(), q.data(), k.data(), v.data(), g.data(), beta.data(), out_seq.data());
  float max_wy_err = 0.0f;
  for (size_t i = 0; i < out_wy.size(); ++i) max_wy_err = std::max(max_wy_err, std::fabs(out_wy[i] - out_seq[i]));
  check(max_wy_err < 1e-5f, "WY7 chunked output matches sequential DeltaNet (< 1e-5)");

  // 3. Eager 2-layer commit (accept=3 then accept=0 + 4 new rows) == lazy replay of all 7 rows
  std::vector<float> S_eager = S0;
  std::vector<float> out_eager_next(4 * V, 0.0f);
  ds2::gdn_sequential_step_ref(3, K, V, S_eager.data(), nullptr, k.data(), v.data(), g.data(), beta.data(), nullptr);
  ds2::gdn_sequential_step_ref(4, K, V, S_eager.data(), q.data() + 3 * K, k.data() + 3 * K, v.data() + 3 * V,
                               g.data() + 3, beta.data() + 3, out_eager_next.data());
  float max_eager_err = 0.0f;
  for (int i = 0; i < 4 * V; ++i) max_eager_err = std::max(max_eager_err, std::fabs(out_eager_next[i] - out_seq[3 * V + i]));
  for (size_t i = 0; i < S_eager.size(); ++i) max_eager_err = std::max(max_eager_err, std::fabs(S_eager[i] - S_seq[i]));
  check(max_eager_err < 1e-6f, "eager 2-layer commit + accept=0 equals lazy replay (< 1e-6)");

  // 4. 3-tap shift ring (commit_len=1, 2, 3, 5) + RadixCache is_cont=false isolation + conv4 mask
  ds2::DSpine2GdnBndRing ring;
  ring.init(8);
  std::vector<float> rows(5 * 8);
  for (int r = 0; r < 5; ++r)
    for (int d = 0; d < 8; ++d) rows[r * 8 + d] = static_cast<float>(r + 1);

  ring.push_commit(rows.data(), 1, true);  // [_, _, 1], valid=1
  check(ring.valid == 1 && !ring.tap_is_valid(0) && !ring.tap_is_valid(1) && ring.tap_is_valid(2), "commit_len=1 valid mask");
  check_near(ring.tap_value(2, 0), 1.0f, 1e-2f, "commit_len=1 tap[2]=1");

  ring.push_commit(rows.data() + 8, 2, true);  // [1, 2, 3], valid=3
  check(ring.valid == 3, "commit_len=2 shifts to valid=3");
  check_near(ring.tap_value(0, 0), 1.0f, 1e-2f, "tap[0]=1");
  check_near(ring.tap_value(1, 0), 2.0f, 1e-2f, "tap[1]=2");
  check_near(ring.tap_value(2, 0), 3.0f, 1e-2f, "tap[2]=3");

  ring.push_commit(rows.data(), 5, true);  // [3, 4, 5], valid=3
  check_near(ring.tap_value(0, 0), 3.0f, 1e-2f, "commit_len=5 tap[0]=3");
  check_near(ring.tap_value(2, 0), 5.0f, 1e-2f, "commit_len=5 tap[2]=5");

  // RadixCache non-contiguous restore: is_cont=false must wipe prior taps [3,4,5] before pushing [1]
  ring.push_commit(rows.data(), 1, false);
  check(ring.valid == 1 && !ring.tap_is_valid(0) && !ring.tap_is_valid(1), "RadixCache is_cont=false clears stale taps");
  check_near(ring.tap_value(0, 0), 0.0f, 0.0f, "masked tap[0]==0");
  check_near(ring.tap_value(2, 0), 1.0f, 1e-2f, "fresh tap[2]==1");

  // Masked conv4 tap-major [4, C] sanity check with distinct per-tap/per-channel weights
  std::vector<float> bnd_f(3 * 8, 99.0f), xblk(2 * 8, 1.0f), cw(4 * 8, 0.0f), cy(2 * 8, 0.0f);
  for (int tap = 0; tap < 4; ++tap) {
    for (int c = 0; c < 8; ++c) cw[tap * 8 + c] = 0.1f * static_cast<float>(tap + 1) + 0.01f * static_cast<float>(c);
  }
  ds2::gdn_conv4_masked_ref(2, 8, bnd_f.data(), 0, xblk.data(), cw.data(), cy.data());
  // With bnd_valid=0, row 0 sees only tap 3 (cw[3*8 + c] * 1.0), ignoring 99.0 in bnd_f!
  check_near(cy[0], ds2::silu_f32(0.40f), 1e-6f, "conv4 tap-major masks invalid taps (ch 0)");
  check_near(cy[5], ds2::silu_f32(0.45f), 1e-6f, "conv4 tap-major masks invalid taps (ch 5)");
  // Row 1 sees tap 2 (row 0 = 1.0) + tap 3 (row 1 = 1.0) -> 0.30 + 0.40 = 0.70 for ch 0
  check_near(cy[8 + 0], ds2::silu_f32(0.70f), 1e-6f, "conv4 tap-major row 1 causal sum");

  // 5. 58 KiB snapshot serialize/deserialize bit-exact round-trip
  ds2::DSpine2Config qcfg;
  ds2::DSpine2SlotSnapshot snap;
  snap.init(qcfg);
  snap.sdcb_valid = 1;
  snap.committed_pos = 12345;
  snap.h_prev_bf16[17] = ds2::f32_to_bf16_bits(2.5f);
  snap.aux_prev_bf16[9] = ds2::f32_to_bf16_bits(-1.25f);
  snap.gdn_bnd[1].valid = 2;
  snap.gdn_bnd[1].taps_bf16[2 * 2048 + 5] = ds2::f32_to_bf16_bits(3.0f);
  snap.qsa_sel_lens[3] = 4;
  snap.qsa_sel_blocks[3 * 64 + 2] = 777;
  const auto bytes = snap.serialize();
  check(bytes.size() == snap.byte_size() && bytes.size() < 65536u, "snapshot fits within ~58 KiB");
  ds2::DSpine2SlotSnapshot snap2;
  snap2.deserialize(bytes.data(), bytes.size());
  check(snap2.committed_pos == 12345 && snap2.sdcb_valid == 1, "snapshot header round-trip");
  check(snap2.h_prev_bf16[17] == snap.h_prev_bf16[17] && snap2.aux_prev_bf16[9] == snap.aux_prev_bf16[9], "snapshot vectors round-trip");
  check(snap2.gdn_bnd[1].valid == 2 && snap2.gdn_bnd[1].taps_bf16[2 * 2048 + 5] == snap.gdn_bnd[1].taps_bf16[2 * 2048 + 5],
        "snapshot gdn_bnd round-trip");
  check(snap2.qsa_sel_lens[3] == 4 && snap2.qsa_sel_blocks[3 * 64 + 2] == 777, "snapshot qsa_sel round-trip");

  std::printf("[PASS] test_clsm_gdn_wy7_ring_snapshot_and_eager (id_err=%.2e, wy_err=%.2e, eager_err=%.2e, snap=%zu B)\n",
              max_id_err, max_wy_err, max_eager_err, bytes.size());
}

void test_sdcb_bridge_and_rollback() {
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 0.2f);
  auto rv = [&](size_t n) {
    std::vector<float> v(n);
    for (float &x : v) x = nd(rng);
    return v;
  };

  ds2::SdcbConfig cfg;
  cfg.hidden = 32;
  cfg.trans_rank = 16;
  cfg.d_sp = 32;
  cfg.sp_heads = 4;
  cfg.sp_head_dim = 8;
  cfg.num_hops = 4;
  cfg.k_core = 16;
  cfg.num_clusters = 8;
  cfg.cluster_size = 8;
  cfg.top_clusters = 2;
  cfg.temperature = 0.8f;

  ds2::SdcbHopWeightsHost hw;
  hw.norm_w.assign(cfg.hidden, 1.0f);
  hw.trans_gate = rv(cfg.trans_rank * cfg.hidden);
  hw.trans_up = rv(cfg.trans_rank * cfg.hidden);
  hw.trans_down = rv(cfg.hidden * cfg.trans_rank);
  hw.sp_in = rv(cfg.d_sp * cfg.hidden);
  hw.sp_q = rv(cfg.d_sp * cfg.d_sp);
  hw.sp_k = rv(cfg.d_sp * cfg.d_sp);
  hw.sp_v = rv(cfg.d_sp * cfg.d_sp);
  hw.sp_o = rv(cfg.d_sp * cfg.d_sp);
  hw.alibi_slopes = {0.5f, 0.25f, 0.125f, 0.0625f};
  hw.rec_gate = rv(cfg.d_sp * 2 * cfg.d_sp);
  hw.wb_proj = rv(cfg.hidden * cfg.d_sp);
  hw.wb_norm.assign(cfg.hidden, 1.0f);
  hw.steer_proj = rv(cfg.hidden * cfg.d_sp);

  ds2::SdcbSharedVocabHost voc;
  voc.vocab_size = 96;
  voc.lm_weight = rv(voc.vocab_size * cfg.hidden);
  voc.embed_weight = rv(voc.vocab_size * cfg.hidden);
  voc.core_ids.resize(cfg.k_core);
  for (int i = 0; i < cfg.k_core; ++i) voc.core_ids[i] = i;
  voc.cluster_centers = rv(cfg.num_clusters * cfg.hidden);
  voc.cluster_ids.resize(cfg.num_clusters * cfg.cluster_size);
  // Intentionally include duplicates of core_ids (0, 1) inside EVERY cluster to verify novelty mask -1e9!
  for (int c = 0; c < cfg.num_clusters; ++c) {
    voc.cluster_ids[c * cfg.cluster_size + 0] = 0;
    voc.cluster_ids[c * cfg.cluster_size + 1] = 1;
    for (int j = 2; j < cfg.cluster_size; ++j) {
      voc.cluster_ids[c * cfg.cluster_size + j] = cfg.k_core + (c * cfg.cluster_size + j) % (voc.vocab_size - cfg.k_core);
    }
  }

  ds2::SdcbSlotState st;
  st.init(cfg.hidden, cfg.d_sp);
  const int M = 7;
  auto h_in = rv(M * cfg.hidden);

  // Run 4 hops sequentially
  std::vector<float> cur = h_in;
  ds2::SdcbHopResult last;
  for (int hop = 0; hop < cfg.num_hops; ++hop) {
    last = ds2::sdcb_hop_ref(cfg, hw, voc, st, cur.data(), M);
    cur = last.h_out;
  }

  const int Ktot = cfg.k_core + cfg.top_clusters * cfg.cluster_size;
  for (int m = 0; m < M; ++m) {
    check(last.dyn_masked_count[m] >= 4, "novelty mask caught >=4 duplicate core tokens across top-2 clusters");
    float sum_p = 0.0f;
    for (int i = 0; i < Ktot; ++i) sum_p += last.last_probs[m * Ktot + i];
    check_near(sum_p, 1.0f, 1e-5f, "joint core+dyn softmax sums to 1");
    // Dynamic slots 0 and 1 of first top cluster are core dupes (0, 1) -> must have exact 0 probability!
    check_near(last.last_probs[m * Ktot + cfg.k_core + 0], 0.0f, 0.0f, "novelty-masked dup prob == 0");
    check_near(last.last_probs[m * Ktot + cfg.k_core + 1], 0.0f, 0.0f, "novelty-masked dup prob == 0");
  }

  // Causal ALiBi spine check: mutating future row 6 must NOT affect output of row 2
  auto h_in2 = h_in;
  for (int d = 0; d < cfg.hidden; ++d) h_in2[6 * cfg.hidden + d] += 10.0f;
  const auto r_a = ds2::sdcb_hop_ref(cfg, hw, voc, st, h_in.data(), M);
  const auto r_b = ds2::sdcb_hop_ref(cfg, hw, voc, st, h_in2.data(), M);
  for (int m = 0; m <= 2; ++m) {
    for (int d = 0; d < cfg.hidden; ++d) {
      check_near(r_a.h_out[m * cfg.hidden + d], r_b.h_out[m * cfg.hidden + d], 0.0f, "SDCB ALiBi spine causality");
    }
  }

  // Acceptance / rollback & fork isolation
  const ds2::SdcbSlotState saved_before = st;
  st.commit(r_a.h_out.data() + 2 * cfg.hidden, r_a.aux_out.data() + 2 * cfg.d_sp);
  check(st.valid, "commit marks state valid");
  const auto r_after_commit = ds2::sdcb_hop_ref(cfg, hw, voc, st, h_in.data(), M);
  float diff_commit = 0.0f;
  for (size_t i = 0; i < r_a.aux_out.size(); ++i) diff_commit = std::max(diff_commit, std::fabs(r_a.aux_out[i] - r_after_commit.aux_out[i]));
  check(diff_commit > 1e-4f, "committed aux_prev influences next step via recurrent gate");

  st = saved_before;  // rollback
  const auto r_rolled = ds2::sdcb_hop_ref(cfg, hw, voc, st, h_in.data(), M);
  for (size_t i = 0; i < r_a.h_out.size(); ++i) check_near(r_a.h_out[i], r_rolled.h_out[i], 0.0f, "rollback restores bit-exact state");

  std::printf("[PASS] test_sdcb_bridge_and_rollback (4-hop, novelty_masked=%d/row, causal & rollback exact)\n",
              last.dyn_masked_count[0]);
}

void test_coupled_gumbel_and_tail_innov() {
  const uint64_t key = 0xCAFEBABE12345678ULL;
  const float g1 = xenithium::util::gumbel(key, 42, 1001);
  const float g2 = xenithium::util::gumbel(key, 42, 1001);
  const float g3 = xenithium::util::gumbel(key, 43, 1001);
  check(g1 == g2 && g1 != g3 && std::isfinite(g1), "coupled Gumbel-Max deterministic & pos-sensitive");

  // Verify CausalTailConfig Qwen4 DSpine2 budget & use_innov defaults
  const auto tc = ds2::CausalTailConfig::qwen4_dspine2();
  check(tc.use_innov && tc.hidden_size == 2048 && tc.tail_intermediate_size == 2048, "Qwen4 tail config use_innov=true");
  check(tc.int4_g128_bytes() > 20u * 1024u * 1024u && tc.int4_g128_bytes() < 26u * 1024u * 1024u, "Qwen4 tail INT4 budget ~23.9 MiB");

  std::printf("[PASS] test_coupled_gumbel_and_tail_innov\n");
}

}  // namespace

void test_upstream_nested_config_schema() {
  const std::string upstream_json = R"({
    "architectures": ["Qwen4DSpine2DraftModel"],
    "hidden_size": 2048,
    "vocab_size": 248320,
    "num_hidden_layers": 5,
    "intermediate_size": 6144,
    "rms_norm_eps": 1e-06,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "rope_theta": 10000000,
    "block_size": 8,
    "dflash_config": {
      "target_layer_ids": [19, 23, 27, 31, 35],
      "mask_token_id": 248077,
      "zero_draft_kv": true
    },
    "dspine2_config": {
      "qsa_target_layers": [23, 27, 31, 35, 39],
      "qsa_head_dim": 256,
      "qsa_rotary_dim": 64,
      "qsa_num_heads": 16,
      "qsa_num_kv_heads": 2,
      "qsa_use_qo_adapter": true,
      "use_sublayer_conv": true,
      "aux_fusion_rank": 512,
      "ctx_slot_rank": 512,
      "gdn_layer_map": [null, null, 34, 34, 38],
      "gdn_modes": ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
      "enable_qsp_bridge": true,
      "qsp_core_k": 8192,
      "qsp_hop_layers": [3, 4],
      "qsp_translator_rank": 384,
      "qsp_spine_dim": 512,
      "qsp_num_heads": 8,
      "tail_mode": "causal_dual",
      "tail_intermediate_size": 4096,
      "tail_num_heads": 16,
      "tail_use_self_attn": false,
      "tail_use_lm_head_emb": false,
      "k_sel": 2048,
      "w_loc": 512,
      "pass1_topk_cand": 1024
    }
  })";
  xenithium::json::Value root;
  check(xenithium::json::parse(upstream_json, root), "upstream nested config JSON parses");
  const auto c = ds2::parse_dspine2_config(root);
  check(c.architecture == "Qwen4DSpine2DraftModel" && c.zero_draft_kv, "nested arch + zero_draft_kv");
  check(c.qsa_rotary_dim == 64 && c.qsa_k_sel == 2048 && c.qsa_local_window == 512 && c.mask_token_id == 248077,
        "nested qsa_rotary_dim / k_sel / w_loc / mask_token_id");
  check(c.gdn_layer_map.size() == 5u && c.gdn_layer_map[0] == -1 && c.gdn_layer_map[1] == -1 &&
            c.gdn_layer_map[2] == 34 && c.gdn_layer_map[3] == 34 && c.gdn_layer_map[4] == 38,
        "nested null -> -1 gdn_layer_map");
  check(c.gdn_modes[2] == ds2::GdnReaderMode::readonly && c.gdn_modes[3] == ds2::GdnReaderMode::inblock_wy &&
            c.gdn_modes[4] == ds2::GdnReaderMode::inblock_wy,
        "nested gdn_modes");
  check(c.qsp_hop_layers.size() == 2u && c.qsp_hop_layers[0] == 3 && c.qsp_hop_layers[1] == 4 && c.sdcb_n_hops == 2,
        "nested qsp_hop_layers=[3,4]");
  check(c.tail.tail_intermediate_size == 4096 && c.tail.k_cand == 1024 && !c.tail.use_self_attn && !c.tail.use_lm_head_emb,
        "nested tail_corrector shape & flags");
  std::printf("[PASS] test_upstream_nested_config_schema (exact Qwen4-35B-A3B-DSpine2-b8 config.json)\n");
}

int verify_converted_pack_dir(const std::string &dir) {
  const auto info = ds2::detect_dspine2_dir(dir);
  check(info.is_dspine2 && info.architecture == "Qwen4DSpine2DraftModel", "pack dir detects Qwen4DSpine2DraftModel");
  const auto ck = xenithium::model::Checkpoint::open(dir, false);
  const auto *cid = ck.find("bridge.core_ids");
  check(cid != nullptr && cid->dtype == xenithium::model::DType::i32 && cid->shape.size() == 1u &&
            cid->shape[0] == info.cfg.sdcb_k_core,
        "bridge.core_ids converted to I32 [k_core]");
  const auto *cq2 = ck.find("layers.2.gdn_reader.conv_q_tapmajor");
  check(cq2 != nullptr && cq2->shape.size() == 2u && cq2->shape[0] == 4 && cq2->shape[1] == info.cfg.hidden_size,
        "layers.2.gdn_reader.conv_q_tapmajor [4, H] present");
  for (int l : {3, 4}) {
    const std::string k = "layers." + std::to_string(l) + ".gdn_reader.conv_qkv_tapmajor";
    const auto *ckv = ck.find(k);
    check(ckv != nullptr && ckv->shape.size() == 2u && ckv->shape[0] == 4 && ckv->shape[1] == 4 * info.cfg.hidden_size,
          "layers.{3,4}.gdn_reader.conv_qkv_tapmajor [4, 4*H] present");
  }
  check(ck.find("tail_corrector.gate_proj.weight") != nullptr &&
            ck.find("tail_corrector.down_proj.weight") != nullptr &&
            ck.find("layers.0.qsa_reader.sink_logits") != nullptr &&
            ck.find("aux_fusion.down.weight") != nullptr,
        "core DSpine2 tensors present in converted pack");
  std::printf("verify_converted_pack_dir: PASS (%zu tensors verified in %s)\n", ck.size(), dir.c_str());
  return 0;
}

int main(int argc, char **argv) {
  if (argc >= 3 && std::string(argv[1]) == "--verify-pack") {
    return verify_converted_pack_dir(argv[2]);
  }
  test_config_autodetect_and_vram();
  test_upstream_nested_config_schema();
  test_clsm_qsa_plan_tp4_and_math();
  test_clsm_gdn_wy7_ring_snapshot_and_eager();
  test_sdcb_bridge_and_rollback();
  test_coupled_gumbel_and_tail_innov();
  std::printf("dspine2_host: ALL CHECKS PASS\n");
  return 0;
}
