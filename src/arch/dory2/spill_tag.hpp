#pragma once

#include <cstdint>
#include <string_view>

#include "engram_graft/graft_adapter.hpp"

namespace xenithium::arch::dory2 {

// Mix Engram graft adapter identity + insertion layer (1 Prelude vs 38 Coda) into a Dory 2.0
// Tier-2 KV spill tag so --kv-spill-dir never reloads KV+GDP across mismatched graft modes.
// Returns base_tag unchanged when adapter_sha256 is empty or alpha == 0.0f.
inline uint64_t compute_dory2_spill_tag(uint64_t base_tag,
                                        std::string_view adapter_sha256,
                                        float alpha,
                                        float tau,
                                        int insertion_layer) {
  if (adapter_sha256.empty() || alpha == 0.0f) return base_tag;
  uint64_t h = engram_graft::combine_spill_tag(base_tag, adapter_sha256, alpha, tau);
  h ^= static_cast<uint64_t>(insertion_layer) * 0x9e3779b97f4a7c15ull + 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2);
  return h ? h : 1ULL;
}

}  // namespace xenithium::arch::dory2
