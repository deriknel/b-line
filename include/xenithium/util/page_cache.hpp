// B-Line · OS weight page-cache release helper (Linux posix_fadvise POSIX_FADV_DONTNEED).
// Evicts clean OS page-cache pages for GPU-resident checkpoint shards after upload to VRAM,
// while strictly excluding any file currently mmap()-ed by this process (/proc/self/maps),
// any file currently held open by this process (/proc/self/fd — e.g. Engram/PLE/cold tables),
// and any caller-specified exclude paths or directories.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xenithium::util {

struct PageCacheReleaseStats {
  size_t files_attempted = 0;
  size_t files_released = 0;
  size_t files_skipped_mmap = 0;
  size_t files_skipped_open_fd = 0;
  size_t files_skipped_excluded = 0;
  size_t files_skipped_other = 0;
  uint64_t bytes_released = 0;
};

struct PageCacheReleaseOptions {
  // Files or directories to exclude (e.g. Engram, PLE, KV spill, cold-offload dirs).
  std::vector<std::string> exclude_paths;
  // Never evict files currently mapped in /proc/self/maps (protects mmap Engram / cold shards).
  bool skip_mmap_backed = true;
  // Never evict files currently held open in /proc/self/fd (protects RowReader / pread Engram / PLE).
  bool skip_open_fds = true;
};

// Cross-platform-safe low-level posix_fadvise(fd, offset, len, POSIX_FADV_DONTNEED) wrapper.
// Returns false safely (never throws) on non-Linux, invalid fd, or off_t range overflow.
bool release_fd_page_cache(int fd, uint64_t offset = 0, uint64_t len = 0) noexcept;

// Release clean OS page-cache pages for an explicit list of weight shard paths.
// Deduplicates by (st_dev, st_ino) and skips non-regular files, excluded paths, active mmaps,
// and currently-open fds.
PageCacheReleaseStats release_weight_files_page_cache(
    const std::vector<std::string> &paths,
    const PageCacheReleaseOptions &opt = {}) noexcept;

// Enumerate top-level *.safetensors shards in `model_dir` (sorted) and release their clean OS
// page-cache pages subject to `opt`. Safe no-op on missing/unreadable directories.
PageCacheReleaseStats release_model_dir_weight_page_cache(
    const std::string &model_dir,
    const PageCacheReleaseOptions &opt = {}) noexcept;

}  // namespace xenithium::util
