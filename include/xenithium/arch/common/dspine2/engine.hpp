// B-Line v1.5.7 · DSpine2 checkpoint auto-detection, VRAM delta accounting,
// and end-to-end host reference orchestrator.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/arch/common/drafter_archs.hpp"
#include "xenithium/arch/common/dspine2/clsm_reader.hpp"
#include "xenithium/arch/common/dspine2/config.hpp"
#include "xenithium/arch/common/dspine2/sdcb_bridge.hpp"
#include "xenithium/arch/common/dspine2/target_adapter.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::dspine2 {

struct DSpine2CheckpointInfo {
  bool is_dspine2 = false;
  std::string architecture;
  DSpine2Config cfg;
};

// Inspect `dir/config.json` to auto-detect DSpine2 / DBlaze V4 checkpoints while
// keeping all legacy DFlash2 / DSpine v1 / MTP checkpoints 100% untouched.
inline DSpine2CheckpointInfo detect_dspine2_dir(const std::string &dir) {
  DSpine2CheckpointInfo info;
  if (dir.empty()) return info;
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path cfg_path = fs::path(dir) / "config.json";
  if (!fs::is_regular_file(cfg_path, ec)) return info;
  std::ifstream in(cfg_path);
  if (!in) return info;
  std::ostringstream ss;
  ss << in.rdbuf();
  try {
    json::Value root;
    if (!json::parse(ss.str(), root)) return info;
    info.cfg = parse_dspine2_config(root);
    info.architecture = info.cfg.architecture;
    info.is_dspine2 = is_dspine2_arch(info.architecture);
  } catch (...) {
    info.is_dspine2 = false;
  }
  return info;
}

struct DSpine2VramAccounting {
  size_t per_slot_state_bytes = 0;
  size_t total_state_bytes = 0;
  int64_t dflash2_kv_ring_bytes = 0;
  int64_t net_delta_bytes = 0;  // negative = VRAM saved vs DFlash2
};

inline DSpine2VramAccounting compute_vram_accounting(const DSpine2Config &cfg, int max_slots) {
  DSpine2VramAccounting a;
  a.per_slot_state_bytes = cfg.persistent_slot_bytes();
  a.total_state_bytes = a.per_slot_state_bytes * static_cast<size_t>(std::max(1, max_slots));
  a.dflash2_kv_ring_bytes =
      static_cast<int64_t>(cfg.num_layers) * max_slots * 2048LL * 2LL * cfg.num_kv_heads * cfg.head_dim * 2LL;
  a.net_delta_bytes = cfg.draft_kv_delta_vs_dflash2_bytes(max_slots);
  return a;
}

}  // namespace xenithium::arch::dspine2
