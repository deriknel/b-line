#pragma once
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/serve/backend.hpp"
#include <cctype>
#include <filesystem>
#include <string>

namespace xenithium::arch::nemochonk {

// Resolve the MTP directory for NemoChonk.
// Whenever --drafter 0 is requested, MTP is completely disabled regardless of --mtp or <model_dir>/mtp.
inline std::string resolve_mtp_dir(const serve::Options &o, bool allow_dflash = false) {
  if (o.drafter == 0)
    return {};
  if (allow_dflash && !o.drafter_model.empty())
    return {};
  if (!o.mtp.empty())
    return o.mtp;
  const auto cand = std::filesystem::path(o.model_dir) / "mtp";
  if (std::filesystem::exists(cand / "mtp-dense.safetensors") &&
      std::filesystem::exists(cand / "mtp-experts-mxfp4.safetensors"))
    return cand.string();
  return {};
}

// Validate NemoChonk serve options (pure-host, zero GPU dependencies).
inline void validate_serve_options(const serve::Options &o, bool allow_dflash = false) {
  if ((o.tp != 1 && o.tp != 2 && o.tp != 4) || o.card != 0)
    throw serve::OptionError("NemoChonk requires --tp 1, --tp 2, or --tp 4 with --card 0");
  if (o.kv != "fp16" && o.kv != "int8-v4" && o.kv != "int4")
    throw serve::OptionError("NemoChonk supports --kv fp16, int8-v4 or int4");
  if (o.slots < 1 || o.slots > kMaxSlots || !context_supported(o.context, 128))
    throw serve::OptionError("NemoChonk needs --slots 1..8 and --context 128..1048576");
  if (o.drafter != 0 && o.drafter != 1)
    throw serve::OptionError("NemoChonk supports --drafter 0|1");
  const bool has_dflash = allow_dflash && o.drafter != 0 && !o.drafter_model.empty();
  if (o.drafter != 0 && !has_dflash) {
    if (!resolve_mtp_dir(o, allow_dflash).empty() && (o.mtp_depth < 1 || o.mtp_depth > 3 || o.lookup))
      throw serve::OptionError("NemoChonk MTP needs --mtp-depth 1..3 --lookup 0");
  }
  if (!allow_dflash) {
    if (!o.drafter_model.empty() || o.prefill_graphs ||
        (o.prefill_chunk && o.prefill_chunk != 128 && o.prefill_chunk != 1024 && o.prefill_chunk != 4096))
      throw serve::OptionError("NemoChonk supports --drafter 0|1 --prefill-chunk 128, 1024 or 4096, plus optional --vision / "
                               "--vision-cpu, --kv-spill-dir, --copy-lookup. No external drafter.");
  } else {
    if (o.prefill_graphs ||
        (o.prefill_chunk && o.prefill_chunk != 128 && o.prefill_chunk != 1024 && o.prefill_chunk != 4096))
      throw serve::OptionError("NemoChonk supports --drafter 0|1 [--drafter-model DIR] --prefill-chunk 128, 1024 or 4096, "
                               "plus optional --vision / --vision-cpu, --kv-spill-dir, --copy-lookup.");
  }
  if (o.kv_pool_tokens > 0 && (o.kv_pool_tokens < o.context || o.kv_pool_tokens > o.context * o.slots || o.context % 1024))
    throw serve::OptionError("NemoChonk --kv-pool-tokens needs a --context of a multiple of 1024 and a pool of one context up to "
                             "--context * --slots tokens (auto = that many, each slot its own)");
}

// NemoChonk-only MoE-optimal DBlaze-2 defaults (TP<=2: tree=7, wide=5, cut=0.08; TP4: tree=7, wide=7, cut=0.25)
// when the user omits --drafter-tree-wide / --drafter-cut, avoiding the 512-expert wide=15/cut=0.02
// verify cliff while keeping Muse/Qwen35 global options untouched and honoring every explicit CLI/env override.
inline int resolve_dflash_tree(const serve::Options &o) {
  constexpr int kMaxDraftDepth = kGpuSampleMaxRows - 1;
  if (o.drafter_depth > 0 && !o.drafter_tree_explicit)
    return 0;
  return std::clamp(o.drafter_tree, 0, kMaxDraftDepth);
}

inline int resolve_dflash_tree_wide(const serve::Options &o) {
  constexpr int kMaxDraftDepth = kGpuSampleMaxRows - 1;
  const int tree = resolve_dflash_tree(o);
  if (!o.drafter_tree_wide_explicit && o.drafter_depth <= 0 && tree > 0)
    return o.tp >= 4 ? 7 : 5;
  return std::clamp(o.drafter_tree_wide, 1, kMaxDraftDepth);
}

inline double resolve_dflash_cut(const serve::Options &o) {
  if (!o.drafter_cut_explicit && o.drafter_depth <= 0 && resolve_dflash_tree(o) > 0)
    return o.tp >= 4 ? 0.25 : 0.08;
  return std::clamp(o.drafter_cut, 0.0, 1.0);
}

// Resolve DBlaze-2 draft depth from --drafter-depth / --drafter-tree-wide, clamped to [1, kGpuSampleMaxRows - 1]
// so 1 + depth <= 16 fits both the 16-row on-device GDP verify tape and 16-row GPU sampler with zero CPU fallback.
inline int resolve_dflash_depth(const serve::Options &o) {
  constexpr int kMaxDraftDepth = kGpuSampleMaxRows - 1; // 15 drafts -> 16 verify rows
  if (o.drafter_depth > 0)
    return std::min(o.drafter_depth, kMaxDraftDepth);
  if (resolve_dflash_tree(o) > 0)
    return resolve_dflash_tree_wide(o);
  if (o.drafter_tree_wide > 0)
    return std::min(o.drafter_tree_wide, kMaxDraftDepth);
  return kMaxDraftDepth;
}

// Resolve DBlaze-2 / DFlash-2 drafter dense_bytes from --drafter-int4 (matching Muse & Qwen35):
// 4 = on-load INT4 g128 RTN for q/o/gate|up/down; 1 = INT8 per-row.
inline int resolve_dflash_dense_bytes(const serve::Options &o) {
  return o.drafter_int4 != 0 ? 4 : 1;
}

// Issue #115: Opt-in host-USM verify tape placement (`XEN_NEMO_RAM_TAPE`).
// Returns: 0 = device VRAM on all ranks (default),
//          1 = host USM on rank 0 only ("1"|"true"|"on"|"yes"|"rank0"),
//          2 = host USM on all ranks ("all").
inline int parse_nemo_ram_tape_mode(const char *env_val) {
  if (!env_val || env_val[0] == 0) return 0;
  std::string s(env_val);
  for (char &ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (s == "all") return 2;
  if (s == "1" || s == "true" || s == "on" || s == "yes" || s == "rank0") return 1;
  return 0;
}

inline bool nemo_rank_uses_host_tape(int mode, int rank) {
  return mode == 2 || (mode == 1 && rank == 0);
}

} // namespace xenithium::arch::nemochonk
