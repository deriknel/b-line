// Host unit tests for OS weight page-cache release (xenithium/util/page_cache.hpp).
#include "xenithium/util/page_cache.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace xenithium::util;

namespace {

int g_fail = 0;
void check(bool ok, const char *what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) ++g_fail;
}

void write_bytes(const fs::path &p, size_t n, uint8_t fill) {
  std::vector<uint8_t> buf(n, fill);
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
  out.flush();
}

}  // namespace

int main() {
  // 1. Low-level fd & overflow safety
  check(!release_fd_page_cache(-1, 0, 0), "release_fd_page_cache rejects fd=-1");
  check(!release_fd_page_cache(-42, 0, 4096), "release_fd_page_cache rejects negative fd");
  check(!release_fd_page_cache(0, std::numeric_limits<uint64_t>::max(), 4096),
        "release_fd_page_cache rejects uint64_max offset overflow");
  check(!release_fd_page_cache(0, static_cast<uint64_t>(std::numeric_limits<off_t>::max()), 1),
        "release_fd_page_cache rejects offset+len off_t overflow");

  // 2. Temp workspace with regular GPU shards, mmap-backed Engram file, spaced-path mmap, symlink-to-mmap,
  //    open-fd cold shard, and excluded dir
  const fs::path root = fs::temp_directory_path() / ("bline_page_cache_test_" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "excl_dir", ec);
  fs::create_directories(root / "dir with spaces", ec);

  const fs::path shard1 = root / "model-00001-of-00002.safetensors";
  const fs::path shard2 = root / "model-00002-of-00002.safetensors";
  const fs::path mmap_shard = root / "mmap_cold.safetensors";
  const fs::path mmap_symlink = root / "symlink_to_mmap.safetensors";
  const fs::path spaced_mmap = root / "dir with spaces" / "spaced mmap.safetensors";
  const fs::path open_shard = root / "open_cold.safetensors";
  const fs::path excl_shard = root / "excl_dir" / "engram.safetensors";
  const fs::path non_st = root / "engram_layer0.bin";

  constexpr size_t kSz = 16384;
  write_bytes(shard1, kSz, 0x11);
  write_bytes(shard2, kSz, 0x22);
  write_bytes(mmap_shard, kSz, 0x33);
  write_bytes(spaced_mmap, kSz, 0x77);
  write_bytes(open_shard, kSz, 0x44);
  write_bytes(excl_shard, kSz, 0x55);
  write_bytes(non_st, kSz, 0x66);
  fs::create_symlink(mmap_shard, mmap_symlink, ec);
  check(!ec, "create symlink to mmap_shard succeeds");

  // Map mmap_shard and spaced_mmap and close their fds so ONLY /proc/self/maps protects them!
  int mmap_fd = ::open(mmap_shard.c_str(), O_RDONLY | O_CLOEXEC);
  check(mmap_fd >= 0, "open mmap_shard succeeds");
  void *mapped = ::mmap(nullptr, kSz, PROT_READ, MAP_PRIVATE, mmap_fd, 0);
  ::close(mmap_fd);
  check(mapped != MAP_FAILED, "mmap of simulated Engram/cold shard succeeds");

  int spaced_fd = ::open(spaced_mmap.c_str(), O_RDONLY | O_CLOEXEC);
  check(spaced_fd >= 0, "open spaced_mmap succeeds");
  void *mapped_spaced = ::mmap(nullptr, kSz, PROT_READ, MAP_PRIVATE, spaced_fd, 0);
  ::close(spaced_fd);
  check(mapped_spaced != MAP_FAILED, "mmap of path containing spaces succeeds");

  // Hold open_shard via an open fd (simulating RowReader / pread Engram / PLE table)
  int open_fd = ::open(open_shard.c_str(), O_RDONLY | O_CLOEXEC);
  check(open_fd >= 0, "open open_shard succeeds");

  // 3. Explicit list test: regular shards released; mmap, spaced mmap, symlink-to-mmap, open-fd, excluded-dir skipped
  PageCacheReleaseOptions opt;
  opt.exclude_paths.push_back((root / "excl_dir").string());
  opt.skip_mmap_backed = true;
  opt.skip_open_fds = true;

  const std::vector<std::string> files = {
      shard1.string(),
      shard1.string(),        // duplicate -> deduplicated
      shard2.string(),
      mmap_shard.string(),    // skipped via /proc/self/maps
      mmap_symlink.string(),  // same (dev,ino) as mmap_shard -> deduplicated
      spaced_mmap.string(),   // path with spaces -> skipped via /proc/self/maps
      open_shard.string(),    // skipped via /proc/self/fd
      excl_shard.string(),    // skipped via exclude_paths dir
      (root / "nonexistent.safetensors").string(),
  };
  const auto st = release_weight_files_page_cache(files, opt);
#ifdef __linux__
  check(st.files_released == 2, "releases exactly 2 closed non-mmap GPU weight shards");
  check(st.bytes_released == 2 * kSz, "bytes_released matches exact shard byte total");
  check(st.files_skipped_mmap == 2, "skips both mmap_shard and spaced_mmap via /proc/self/maps even after fd closed");
  check(st.files_skipped_open_fd == 1, "skips open-fd file via /proc/self/fd");
  check(st.files_skipped_excluded == 1, "skips file inside excluded directory");
  check(st.files_skipped_other == 3, "skips duplicate, symlink alias, and nonexistent paths cleanly");

  // Also test symlink-only list (without mmap_shard first) so symlink resolves directly to mmap (dev,ino)!
  const auto st_sym = release_weight_files_page_cache({mmap_symlink.string()}, opt);
  check(st_sym.files_released == 0 && st_sym.files_skipped_mmap == 1,
        "symlink pointing to mmap-backed file is skipped via (st_dev, st_ino)");
#endif

  // Verify mmap bytes remained untouched and readable
  const auto *mp = static_cast<const uint8_t *>(mapped);
  const auto *sp = static_cast<const uint8_t *>(mapped_spaced);
  check(mp[0] == 0x33 && mp[kSz - 1] == 0x33 && sp[0] == 0x77 && sp[kSz - 1] == 0x77,
        "mmap-backed file contents remain intact and readable");

  // 4. Model directory enumeration releases only top-level *.safetensors (ignores *.bin)
  const auto dst = release_model_dir_weight_page_cache(root.string(), opt);
#ifdef __linux__
  check(dst.files_released == 2, "model_dir scan releases 2 closed *.safetensors shards and ignores *.bin");
  check(dst.files_skipped_mmap == 1, "model_dir scan skips mmap-backed shard");
  check(dst.files_skipped_open_fd == 1, "model_dir scan skips open-fd shard");
#endif

  // 4b. Rename mmap_shard while still mapped -> direct kernel (major:minor, inode) from /proc/self/maps still protects it!
  const fs::path renamed_mmap = root / "mmap_cold_renamed.safetensors";
  fs::rename(mmap_shard, renamed_mmap, ec);
  check(!ec, "rename mmap_shard while mapped succeeds");
#ifdef __linux__
  const auto st_ren = release_weight_files_page_cache({renamed_mmap.string()}, opt);
  check(st_ren.files_released == 0 && st_ren.files_skipped_mmap == 1,
        "renamed mmap-backed file is still skipped via kernel (major:minor, inode) in /proc/self/maps");
#endif
  fs::rename(renamed_mmap, mmap_shard, ec);

  // 5. After unmapping & closing, all previously protected shards become eligible for release
  ::munmap(mapped, kSz);
  ::munmap(mapped_spaced, kSz);
  ::close(open_fd);
  const auto st2 = release_weight_files_page_cache(
      {mmap_shard.string(), spaced_mmap.string(), open_shard.string()}, opt);
#ifdef __linux__
  check(st2.files_released == 3 && st2.files_skipped_mmap == 0 && st2.files_skipped_open_fd == 0,
        "after munmap + close, previously protected shards release cleanly");
#endif

  // 6. Empty / missing directory is a safe no-op
  const auto st_empty = release_model_dir_weight_page_cache((root / "does_not_exist").string(), opt);
  check(st_empty.files_released == 0 && st_empty.files_attempted == 0, "missing directory is safe no-op");

  fs::remove_all(root, ec);
  if (g_fail != 0) {
    std::fprintf(stderr, "test_page_cache_host: %d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("test_page_cache_host: ALL CHECKS PASS\n");
  return 0;
}
