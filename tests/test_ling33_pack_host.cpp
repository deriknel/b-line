// B-Line host gate: Ling-3.3-flash binary pack contract, SOA-16 repack round-trips, Q8 trunk, & TP4/6/8/12 placement.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "xenithium/arch/ling33/config.hpp"
#include "xenithium/arch/ling33/pack_loader.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/kv_spill.hpp"

using namespace xenithium;
using namespace xenithium::arch::ling33;

namespace {

int g_pass = 0, g_fail = 0;

void check(bool ok, const std::string &what) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

void test_soa16_roundtrips() {
  std::mt19937 rng(20261225);
  // 1. INT4-g128 SOA-16 exact bit round-trip
  const int n_exp = 3, out_dim = 64, cols = 256;
  std::vector<uint32_t> pk_in(static_cast<size_t>(n_exp * out_dim * (cols / 8)));
  std::vector<uint16_t> sc_in(static_cast<size_t>(n_exp * out_dim * (cols / 128)));
  for (auto &v : pk_in) v = rng();
  for (auto &v : sc_in) v = static_cast<uint16_t>(rng() & 0xFFFFu);

  std::vector<uint32_t> pk_soa(pk_in.size()), pk_rt(pk_in.size());
  std::vector<uint16_t> sc_soa(sc_in.size()), sc_rt(sc_in.size());
  repack_ling33_int4_soa16(pk_in.data(), sc_in.data(), n_exp, out_dim, cols, pk_soa.data(), sc_soa.data());
  unpack_ling33_int4_soa16(pk_soa.data(), sc_soa.data(), n_exp, out_dim, cols, pk_rt.data(), sc_rt.data());
  check(pk_rt == pk_in && sc_rt == sc_in, "INT4-g128 SOA-16 bit-exact round-trip");

  // 2. IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS SOA-16 exact bit round-trip
  for (Ling33ExpertFmt f : {Ling33ExpertFmt::iq3_s, Ling33ExpertFmt::iq2_s, Ling33ExpertFmt::iq2_xs, Ling33ExpertFmt::iq2_xxs}) {
    const int bb = ling33_iq_block_bytes(f);
    std::vector<uint8_t> raw(static_cast<size_t>(n_exp * out_dim * (cols / 256) * bb));
    for (auto &b : raw) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<uint16_t> soa(raw.size() / 2u);
    std::vector<uint8_t> rt(raw.size());
    repack_ling33_iq_soa16(raw.data(), n_exp, out_dim, cols, bb, soa.data());
    unpack_ling33_iq_soa16(soa.data(), n_exp, out_dim, cols, bb, rt.data());
    check(rt == raw, std::string(ling33_fmt_name(f)) + " SOA-16 bit-exact round-trip");
  }
}

void test_q8_trunk_roundtrip() {
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 0.03f);
  const int R = 32, C = 128;
  std::vector<float> w(R * C), dq(R * C), sc(R);
  std::vector<int8_t> q(R * C);
  for (float &v : w) v = nd(rng);
  w[0] = 2.67f;  // high-outlier shared_experts.down_proj test (128x RMS!)
  quantize_trunk_q8_row(w.data(), R, C, q.data(), sc.data());
  dequantize_trunk_q8_row(q.data(), sc.data(), R, C, dq.data());
  float max_err = 0.0f;
  for (int i = 0; i < R * C; ++i) max_err = std::max(max_err, std::fabs(w[i] - dq[i]));
  check(std::fabs(dq[0] - 2.67f) < 1e-4f, "Q8 row preserves 128x outlier");
  check(max_err < 0.02f, "Q8 row bounded quant error");
}

void test_placement_tp4_6_8_12() {
  Config cfg;
  cfg.is_kda.assign(72, true);
  for (int l = 7; l < 72; l += 8) cfg.is_kda[static_cast<size_t>(l)] = false;

  auto make_summary = [&](Ling33ExpertFmt f) {
    Ling33PackSummary s;
    s.n_moe_layers = 68;
    const uint64_t gu_b = ling33_matrix_expert_bytes(2 * cfg.moe_intermediate, cfg.hidden, f);
    const uint64_t dn_b = ling33_matrix_expert_bytes(cfg.hidden, cfg.moe_intermediate, f);
    s.routed_bytes_total = static_cast<uint64_t>(68) * 512ULL * (gu_b + dn_b);
    return s;
  };

  // 12x B70 INT4-g128: must fit pure VRAM even at 1M ctx with replicated KV!
  auto p12 = plan_ling33_placement(cfg, make_summary(Ling33ExpertFmt::int4_g128), 12, 31.85, 1.50, 1048576, 1, 1, true, false);
  check(p12.fits_pure_vram && p12.cold_experts_per_layer_per_card == 0 && p12.free_vram_gib_per_card > 2.0,
        "12x B70 INT4-g128 fits pure VRAM @ 1M ctx");

  // 8x B70 IQ3_S: fits pure VRAM @ 128K ctx
  auto p8 = plan_ling33_placement(cfg, make_summary(Ling33ExpertFmt::iq3_s), 8, 31.85, 1.00, 131072, 1, 1, true, false);
  check(p8.fits_pure_vram && p8.cold_experts_per_layer_per_card == 0, "8x B70 IQ3_S fits pure VRAM @ 128K ctx");

  // 6x B70 mixed 48L IQ2_S + 20L IQ2_XS: fits pure VRAM @ 128K ctx (Phase 0 blueprint!)
  auto make_summary_6x_mix = [&]() {
    Ling33PackSummary s;
    s.n_moe_layers = 68;
    const uint64_t gu_2s = ling33_matrix_expert_bytes(2 * cfg.moe_intermediate, cfg.hidden, Ling33ExpertFmt::iq2_s);
    const uint64_t dn_2s = ling33_matrix_expert_bytes(cfg.hidden, cfg.moe_intermediate, Ling33ExpertFmt::iq2_s);
    const uint64_t gu_2xs = ling33_matrix_expert_bytes(2 * cfg.moe_intermediate, cfg.hidden, Ling33ExpertFmt::iq2_xs);
    const uint64_t dn_2xs = ling33_matrix_expert_bytes(cfg.hidden, cfg.moe_intermediate, Ling33ExpertFmt::iq2_xs);
    s.routed_bytes_total = 48ULL * 512ULL * (gu_2s + dn_2s) + 20ULL * 512ULL * (gu_2xs + dn_2xs);
    return s;
  };
  auto p6 = plan_ling33_placement(cfg, make_summary_6x_mix(), 6, 31.85, 0.80, 131072, 1, 1, true, false);
  check(p6.fits_pure_vram && p6.cold_experts_per_layer_per_card == 0, "6x B70 48L IQ2_S + 20L IQ2_XS fits pure VRAM @ 128K ctx");

  // 4x B70 IQ2_XXS: physics wall triggers automatic Hot-VRAM + Cold-Pinned-Host-RAM split!
  auto p4 = plan_ling33_placement(cfg, make_summary(Ling33ExpertFmt::iq2_xxs), 4, 31.85, 1.50, 131072, 1, 1, true, false);
  check(!p4.fits_pure_vram && p4.hot_experts_per_layer_per_card > 80 && p4.cold_experts_per_layer_per_card > 0 &&
            p4.total_vram_gib_per_card <= 30.35 && p4.cold_routed_host_gib_total > 20.0,
        "4x B70 IQ2_XXS automatically enables Hot-VRAM + Cold-Host-RAM offload within 31.85 GiB");
}

void test_synthetic_safetensors_pack_load() {
  // Write a tiny valid safetensors shard matching 01_bake_ling33_rco_cuda.py IQ2_S schema (with mini cfg)
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / "ling33_pack_host_test";
  fs::create_directories(tmp_dir);

  Config cfg;
  cfg.layers = 5;
  cfg.first_k_dense_replace = 4;
  cfg.n_routed_experts = 4;
  cfg.hidden = 256;
  cfg.moe_intermediate = 256;
  cfg.is_kda.assign(5, true);

  // Layer 4: gate_up_proj.qdata [4, 512, 82] U8 (IQ2_S), down_proj.qdata [4, 256, 82] U8 (IQ2_S)
  const size_t gu_bytes = 4u * 512u * 82u;
  const size_t dn_bytes = 4u * 256u * 82u;
  const std::string hdr =
      "{\"model.layers.4.mlp.experts.gate_up_proj.qdata\":{\"dtype\":\"U8\",\"shape\":[4,512,82],\"data_offsets\":[0," +
      std::to_string(gu_bytes) +
      "]},\"model.layers.4.mlp.experts.down_proj.qdata\":{\"dtype\":\"U8\",\"shape\":[4,256,82],\"data_offsets\":[" +
      std::to_string(gu_bytes) + "," + std::to_string(gu_bytes + dn_bytes) + "]}}";
  const uint64_t hlen = hdr.size();
  std::vector<uint8_t> payload(gu_bytes + dn_bytes);
  for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);

  const fs::path sp = tmp_dir / "layer_L04.safetensors";
  {
    std::ofstream f(sp, std::ios::binary);
    f.write(reinterpret_cast<const char *>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hlen));
    f.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
  }

  auto ck = model::Checkpoint::open(tmp_dir.string(), false);
  auto sum = detect_ling33_pack_summary(ck, cfg);
  check(sum.n_moe_layers == 1 && sum.layers[0].gu_fmt == Ling33ExpertFmt::iq2_s &&
            sum.layers[0].dn_fmt == Ling33ExpertFmt::iq2_s && sum.layers[0].stacked,
        "auto-detect IQ2_S stacked pack");

  // Load rank 1 of TP=2 (experts 2..3) with SOA-16 repack and verify exact byte-for-byte unpack match!
  auto host_r1 = load_ling33_layer_experts_rank(ck, cfg, 4, 1, 2, true);
  check(host_r1.expert_begin == 2 && host_r1.expert_count == 2 && host_r1.soa16, "TP=2 rank 1 expert slice [2,4)");
  std::vector<uint8_t> rt_gu(2u * 512u * 82u);
  unpack_ling33_iq_soa16(host_r1.gu_iq_soa16.data(), 2, 512, 256, 82, rt_gu.data());
  bool match = true;
  const size_t exp_off = 2u * 512u * 82u;
  for (size_t i = 0; i < rt_gu.size(); ++i) {
    if (rt_gu[i] != payload[exp_off + i]) { match = false; break; }
  }
  check(match, "loaded TP=2 rank 1 SOA-16 IQ2_S payload matches safetensors bytes bit-for-bit");

  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
}

void test_expert_bins_dedup() {
  constexpr int R = 8, K = 8;
  std::vector<int32_t> ids(R * K);
  for (int r = 0; r < R; ++r) {
    ids[r * K + 0] = 130;
    ids[r * K + 1] = 140 + (r % 2);
    ids[r * K + 2] = 200 + r;
    ids[r * K + 3] = 10;
    ids[r * K + 4] = 300;
    ids[r * K + 5] = 130;
    ids[r * K + 6] = 255;
    ids[r * K + 7] = 128;
  }
  Ling33ExpertBins bins;
  build_expert_bins_host(ids.data(), R, K, 128, 128, bins);
  check(bins.n_unique == 13, "C07 expert dedup finds exact 13 unique local experts across 8 rows");
  int total_hits = 0;
  for (int u = 0; u < bins.n_unique; ++u) {
    total_hits += bins.hit_count[u];
    check(bins.uniq_eid[u] >= 128 && bins.uniq_eid[u] < 256, "C07 binned expert in local rank range");
  }
  check(total_hits == 48, "C07 expert dedup preserves all 48 local (row, k) hits");
}

void test_splitk_lse_identity() {
  std::mt19937 rng(4242);
  std::normal_distribution<float> nd(0.0f, 1.5f);
  constexpr int T = 1024, D = 32, NS = 16;
  std::vector<float> scores(T);
  std::vector<float> vals(T * D);
  for (float &s : scores) s = nd(rng);
  for (float &v : vals) v = nd(rng);

  float ref_m = -1e30f;
  for (int t = 0; t < T; ++t) ref_m = std::max(ref_m, scores[t]);
  float ref_l = 0.0f;
  std::vector<float> ref_out(D, 0.0f);
  for (int t = 0; t < T; ++t) {
    const float w = std::exp(scores[t] - ref_m);
    ref_l += w;
    for (int d = 0; d < D; ++d) ref_out[d] += w * vals[t * D + d];
  }
  for (int d = 0; d < D; ++d) ref_out[d] /= ref_l;

  std::vector<float> pm(NS, -1e30f), pl(NS, 0.0f), pout(NS * D, 0.0f);
  for (int sp = 0; sp < NS; ++sp) {
    const int t0 = (T * sp) / NS, t1 = (T * (sp + 1)) / NS;
    float mm = -1e30f, ll = 0.0f;
    for (int t = t0; t < t1; ++t) {
      if (scores[t] > mm) { ll = ll * std::exp(mm - scores[t]) + 1.0f; mm = scores[t]; }
      else { ll += std::exp(scores[t] - mm); }
    }
    pm[sp] = mm; pl[sp] = ll;
    for (int t = t0; t < t1; ++t) {
      const float w = std::exp(scores[t] - mm);
      for (int d = 0; d < D; ++d) pout[sp * D + d] += w * vals[t * D + d];
    }
  }
  float gm = -1e30f;
  for (int sp = 0; sp < NS; ++sp) gm = std::max(gm, pm[sp]);
  float gl = 0.0f;
  for (int sp = 0; sp < NS; ++sp) gl += pl[sp] * std::exp(pm[sp] - gm);
  float max_diff = 0.0f;
  for (int d = 0; d < D; ++d) {
    float acc = 0.0f;
    for (int sp = 0; sp < NS; ++sp) acc += pout[sp * D + d] * std::exp(pm[sp] - gm);
    max_diff = std::max(max_diff, std::fabs(acc / gl - ref_out[d]));
  }
  check(max_diff < 1e-5f, "C06 Split-K LSE split_merge matches single-pass within 1e-5");
}

void test_kv_spill_roundtrip() {
  namespace fs = std::filesystem;
  const fs::path spill_dir = fs::temp_directory_path() / "ling33_kv_spill_host_test";
  std::error_code ec;
  fs::remove_all(spill_dir, ec);

  model::KvSpill sp;
  std::string err;
  check(sp.open(spill_dir.string(), 64ULL * 1024ULL * 1024ULL, &err), "C12 KvSpill::open succeeds");

  std::vector<uint8_t> snap_payload(4096);
  for (size_t i = 0; i < snap_payload.size(); ++i) snap_payload[i] = static_cast<uint8_t>((i * 53u + 7u) & 0xFFu);

  model::KvSpill::Meta sm;
  sm.key = sp.next_key();
  sm.kind = model::KvSpill::kSnapshot;
  sm.slot = 0;
  sm.pos = 2048;
  sm.aux[0] = static_cast<int64_t>(model::KvSpill::kLayoutVersion);
  sm.aux[1] = 63;
  check(sp.save(sm, snap_payload.data(), snap_payload.size(), &err), "C12 KvSpill snapshot save succeeds");
  check(sp.has(sm.key), "C12 KvSpill tracks saved snapshot key");

  sp.close();
  model::KvSpill sp2;
  check(sp2.open(spill_dir.string(), 64ULL * 1024ULL * 1024ULL, &err), "C12 KvSpill reopen after restart");
  check(sp2.has(sm.key), "C12 KvSpill survives restart");
  model::KvSpill::In in;
  model::KvSpill::Meta got;
  check(in.open(sp2, sm.key, &got, &err), "C12 KvSpill::In open succeeds");
  std::vector<uint8_t> rt(snap_payload.size());
  check(in.read(rt.data(), rt.size()) == rt.size() && in.finish(&err), "C12 KvSpill CRC32 verified read");
  check(rt == snap_payload && got.pos == 2048 && got.aux[0] == static_cast<int64_t>(model::KvSpill::kLayoutVersion),
        "C12 KvSpill payload & kLayoutVersion match bit-for-bit");
  sp2.close();
  fs::remove_all(spill_dir, ec);
}

}  // namespace

int main() {
  test_soa16_roundtrips();
  test_q8_trunk_roundtrip();
  test_placement_tp4_6_8_12();
  test_synthetic_safetensors_pack_load();
  test_expert_bins_dedup();
  test_splitk_lse_identity();
  test_kv_spill_roundtrip();
  std::printf("ling33-pack-host: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
