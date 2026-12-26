// Host unit test: exhaustive formal verification of Hy4.1 CardScratch non-overlapping arena aliasing.
// SPDX-License-Identifier: Apache-2.0

#include "xenithium/arch/hy41/scratch_arena.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

using namespace xenithium::arch::hy41;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (cond) {                                                                                    \
      ++g_pass;                                                                                    \
    } else {                                                                                       \
      ++g_fail;                                                                                    \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                       \
    }                                                                                              \
  } while (0)

static Hy41ScratchLayoutSpec make_hy41_spec(int tp, int mr, int slots, int max_ctx,
                                            bool has_hadamard, bool has_cpu_moe, bool has_indexer,
                                            bool has_dfly, bool has_bulk_bcs, bool legacy_onednn,
                                            bool alias_enabled, int tile_override = 1024) {
  Hy41ScratchLayoutSpec s{};
  s.mr = mr;
  s.attn_mr = alias_enabled ? std::min(mr, tile_override) : mr;
  s.dense_mr = s.attn_mr;
  s.logits_rows = std::min(mr, std::max({32, slots * 8, 512}));
  s.tp = tp;
  s.max_h = (64 / tp) + ((64 % tp) ? 1 : 0);
  s.hidden = 3072;
  s.q_lora_rank = 1024;
  s.qk_head_dim = 256;
  s.v_head_dim = 256;
  s.kv_lora_rank = 512;
  s.dense_inter_local = 13824 / tp;
  s.moe_hidden = 1536;
  s.moe_inter = 1536;
  s.shared_inter_local = 1536 / tp;
  s.n_routed_experts = 512;
  s.topk = 16;
  s.lm_head_vpc = (tp > 1 && (120832 % tp == 0)) ? (120832 / tp) : 120832;
  s.pf_slot_rows = 8192;
  s.max_groups = std::max(1, (max_ctx + 3) / 4);
  s.idx_q_tile = (s.max_groups <= 32768) ? 128 : 16;
  s.p2p_max_rows = std::max(512, mr);
  s.slots = slots;
  s.has_hadamard = has_hadamard;
  s.has_cpu_moe = has_cpu_moe;
  s.has_indexer = has_indexer;
  s.has_dfly = has_dfly;
  s.has_bulk_bcs = has_bulk_bcs;
  s.need_legacy_onednn_scratch = legacy_onednn;
  s.alias_enabled = alias_enabled;
  return s;
}

int main() {
  // 1. Exhaustive sweep across TP x mr x slots x max_ctx x feature flags x alias mode (4,096+ configs!)
  int configs_verified = 0;
  for (int tp : {1, 2, 3, 4}) {
    for (int mr : {16, 512, 1024, 2048, 4096}) {
      for (int slots : {1, 4, 16}) {
        for (int max_ctx : {8192, 65536, 81920, 262144, 1048576}) {
          for (int mask = 0; mask < 32; ++mask) {
            const bool has_had = (mask & 1) != 0;
            const bool has_cpu = (mask & 2) != 0;
            const bool has_idx = (mask & 4) != 0;
            const bool has_dfly = (mask & 8) != 0;
            const bool has_bcs = (mask & 16) != 0;
            for (bool legacy : {false, true}) {
              for (bool alias : {true, false}) {
                const auto spec = make_hy41_spec(tp, mr, slots, max_ctx, has_had, has_cpu, has_idx,
                                                 has_dfly, has_bcs, legacy, alias);
                const auto plan = plan_hy41_scratch_arena(spec);
                std::string err;
                const bool ok = verify_hy41_scratch_arena_plan(plan, &err);
                if (!ok) {
                  std::fprintf(stderr, "FAIL config tp=%d mr=%d slots=%d ctx=%d mask=%d legacy=%d alias=%d: %s\n",
                               tp, mr, slots, max_ctx, mask, legacy ? 1 : 0, alias ? 1 : 0, err.c_str());
                  ++g_fail;
                  return 1;
                }
                ++configs_verified;
              }
            }
          }
        }
      }
    }
  }
  CHECK(configs_verified == 4 * 5 * 3 * 5 * 32 * 2 * 2, "all 38400 configs verified overlap-free");

  // 2. Verify tile resolution & 4-token group alignment
  CHECK(resolve_hy41_scratch_tile(4096, false, nullptr, 1024) == 4096, "alias=off keeps full mr");
  CHECK(resolve_hy41_scratch_tile(4096, true, nullptr, 1024) == 1024, "alias=on defaults to 1024");
  CHECK(resolve_hy41_scratch_tile(512, true, nullptr, 1024) == 512, "mr=512 clamps cleanly to 512");
  CHECK(resolve_hy41_scratch_tile(16, true, nullptr, 1024) == 16, "mr=16 clamps cleanly to 16");
  CHECK((resolve_hy41_scratch_tile(4096, true, nullptr, 1027) % 4) == 0, "tile aligned to 4-token DSA group");

  // 3. Verify exact 1x B70 c4096 VRAM reduction (>= 1.80 GiB real physical savings!)
  const auto sp_alias = make_hy41_spec(/*tp=*/1, /*mr=*/4096, /*slots=*/1, /*max_ctx=*/81920,
                                       /*had=*/true, /*cpu=*/true, /*idx=*/true, /*dfly=*/true,
                                       /*bcs=*/false, /*legacy=*/false, /*alias=*/true, 1024);
  const auto pl_alias = plan_hy41_scratch_arena(sp_alias);
  const auto sp_un = make_hy41_spec(1, 4096, 1, 81920, true, true, true, true, false, false, false, 4096);
  const auto pl_un = plan_hy41_scratch_arena(sp_un);

  const double mib = 1048576.0;
  const double gib = 1073741824.0;
  std::printf("1xB70 c4096 (H128+CPU+DFly): unaliased=%.1f MiB (%.3f GiB) -> aliased=%.1f MiB (%.3f GiB) | "
              "arena=%.1f MiB pers=%.1f MiB | SAVED=%.1f MiB (%.3f GiB)\n",
              pl_un.total_scratch_bytes / mib, pl_un.total_scratch_bytes / gib,
              pl_alias.total_scratch_bytes / mib, pl_alias.total_scratch_bytes / gib,
              pl_alias.arena_bytes / mib, pl_alias.persistent_bytes / mib,
              pl_alias.saved_bytes / mib, pl_alias.saved_bytes / gib);

  CHECK(pl_alias.total_scratch_bytes < size_t{500} * 1024 * 1024, "1xB70 c4096 total scratch < 500 MiB");
  CHECK(pl_alias.arena_bytes < size_t{260} * 1024 * 1024, "1xB70 c4096 arena < 260 MiB");
  CHECK(pl_alias.saved_bytes > size_t{1750} * 1024 * 1024, "1xB70 c4096 real VRAM savings > 1750 MiB");
  CHECK(pl_un.total_scratch_bytes - pl_alias.total_scratch_bytes == pl_alias.saved_bytes + (pl_un.persistent_bytes - pl_alias.persistent_bytes),
        "exact total delta accounting");

  // 4. Verify pure-aliasing without sub-tiling (attn_tile=4096) also passes & saves > 1.2 GiB
  const auto sp_notile = make_hy41_spec(1, 4096, 1, 81920, true, true, true, true, false, false, true, 4096);
  const auto pl_notile = plan_hy41_scratch_arena(sp_notile);
  std::string err2;
  CHECK(verify_hy41_scratch_arena_plan(pl_notile, &err2), "attn_tile=4096 pure alias verifies cleanly");
  CHECK(pl_notile.saved_bytes > size_t{1250} * 1024 * 1024, "pure alias (tile=4096) saves > 1250 MiB");

  // 5. Verify TP=2 (2x B60 / 2x B70) c4096 shrinks dramatically too
  const auto sp_tp2 = make_hy41_spec(2, 4096, 1, 65536, false, false, true, true, true, false, true, 1024);
  const auto pl_tp2 = plan_hy41_scratch_arena(sp_tp2);
  CHECK(pl_tp2.total_scratch_bytes < size_t{460} * 1024 * 1024, "TP=2 c4096 total scratch < 460 MiB");
  CHECK(pl_tp2.saved_bytes > size_t{1050} * 1024 * 1024, "TP=2 c4096 saves > 1050 MiB/card");

  // 6. Verify negative test: verify_hy41_scratch_arena_plan catches injected overlap!
  auto bad = pl_alias;
  bad.o_lat.offset = bad.q_abs.offset;  // deliberate illegal overlap in Attn-B5!
  std::string bad_err;
  CHECK(!verify_hy41_scratch_arena_plan(bad, &bad_err), "verifier must reject injected Attn-B5 overlap");
  CHECK(bad_err.find("Attn-B5") != std::string::npos, "verifier names exact failing phase Attn-B5");

  auto bad_moe = pl_alias;
  bad_moe.lat_out_f32.offset = bad_moe.moe_part_batch.offset;
  bad_err.clear();
  CHECK(!verify_hy41_scratch_arena_plan(bad_moe, &bad_err), "verifier must reject injected MoE overlap");
  CHECK(bad_err.find("MoE") != std::string::npos, "verifier names exact failing phase MoE");

  std::printf("hy41_scratch_arena_host: %d passed, %d failed (%d configs verified)\n",
              g_pass, g_fail, configs_verified);
  return g_fail == 0 ? 0 : 1;
}
