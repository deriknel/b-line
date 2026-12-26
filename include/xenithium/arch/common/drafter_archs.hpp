// Xenithium · the block drafters' `architectures` names (config.json): the server's check, the drafter's loader and
// the launcher's model scan read this one list.
#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

namespace xenithium::arch {

// DFlash 2 (`DFlash2DraftModel`).
inline constexpr std::string_view kDFlash2Arch = "DFlash2DraftModel";
// DSpine v1 (`DFlashDraftModel` + the DSpine code bridge, kernels/drafter/dspine.hpp). Its public b16 checkpoint was
// renamed `DSpineDraftModel` later with nothing else changed: both names load as DSpine.
inline constexpr std::string_view kDSpineArchs[] = {"DFlashDraftModel", "DSpineDraftModel"};
// DSpine2 / Gen-2 DBlaze V4 (`Qwen4DSpine2DraftModel` CLSM+SDCB+CausalTail, `BLineDBlazeV4DraftModel`).
inline constexpr std::string_view kDSpine2Archs[] = {"Qwen4DSpine2DraftModel", "BLineDBlazeV4DraftModel"};

inline bool is_dspine_arch(std::string_view a) {
  for (const auto n : kDSpineArchs)
    if (a == n) return true;
  return false;
}

inline bool is_dspine2_arch(std::string_view a) {
  for (const auto n : kDSpine2Archs)
    if (a == n) return true;
  return false;
}

inline bool is_block_drafter_arch(std::string_view a) {
  return a == kDFlash2Arch || is_dspine_arch(a) || is_dspine2_arch(a);
}

// "DFlash2DraftModel, DFlashDraftModel, DSpineDraftModel, Qwen4DSpine2DraftModel or BLineDBlazeV4DraftModel"
inline std::string block_drafter_arch_names() {
  std::string s(kDFlash2Arch);
  for (const auto n : kDSpineArchs) s += ", " + std::string(n);
  constexpr size_t n2 = std::size(kDSpine2Archs);
  for (size_t i = 0; i < n2; ++i) s += (i + 1 < n2 ? ", " : " or ") + std::string(kDSpine2Archs[i]);
  return s;
}

// What is wrong with DIR as a --drafter-model, for the start-up error: a missing folder or config.json (often a path
// that is not mounted into the container) is told apart from a config.json that names another architecture.
inline std::string block_drafter_dir_problem(const std::string &dir) {
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) return "no such folder";
  if (!std::filesystem::exists(std::filesystem::path(dir) / "config.json", ec)) return "no config.json in this folder";
  return "config.json names no block drafter (" + block_drafter_arch_names() + ")";
}

}  // namespace xenithium::arch
