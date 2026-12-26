// B-Line · OS weight page-cache release helper.
#include "xenithium/util/page_cache.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unordered_set>

#ifdef __linux__
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#endif

namespace xenithium::util {

bool release_fd_page_cache(int fd, uint64_t offset, uint64_t len) noexcept {
#ifdef __linux__
  if (fd < 0) return false;
  constexpr uint64_t kMaxOff = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  if (offset > kMaxOff || len > kMaxOff) return false;
  if (len > 0 && offset > kMaxOff - len) return false;
  return ::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len), POSIX_FADV_DONTNEED) == 0;
#else
  (void)fd;
  (void)offset;
  (void)len;
  return false;
#endif
}

#ifdef __linux__
namespace {

struct FileId {
  uint64_t dev = 0;
  uint64_t ino = 0;
  bool operator==(const FileId &o) const noexcept { return dev == o.dev && ino == o.ino; }
};

struct FileIdHash {
  size_t operator()(const FileId &id) const noexcept {
    const uint64_t h1 = std::hash<uint64_t>{}(id.dev);
    const uint64_t h2 = std::hash<uint64_t>{}(id.ino);
    return static_cast<size_t>(h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2)));
  }
};

using FileIdSet = std::unordered_set<FileId, FileIdHash>;

bool stat_file_id(const std::string &path, FileId &out, bool *is_reg = nullptr, bool *is_dir = nullptr,
                  uint64_t *size_out = nullptr) noexcept {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return false;
  out.dev = static_cast<uint64_t>(st.st_dev);
  out.ino = static_cast<uint64_t>(st.st_ino);
  if (is_reg) *is_reg = S_ISREG(st.st_mode);
  if (is_dir) *is_dir = S_ISDIR(st.st_mode);
  if (size_out) *size_out = st.st_size > 0 ? static_cast<uint64_t>(st.st_size) : 0ULL;
  return true;
}

FileIdSet collect_proc_self_mmap_files() noexcept {
  FileIdSet ids;
  try {
    std::ifstream in("/proc/self/maps");
    std::string line;
    while (std::getline(in, line)) {
      // /proc/self/maps columns: start-end perms offset major:minor inode [pathname]
      // Parse kernel (major:minor, inode) directly (zero TOCTOU: protects renamed/replaced/spaced files!).
      unsigned int maj = 0, min_dev = 0;
      unsigned long long ino = 0;
      int consumed = 0;
      if (std::sscanf(line.c_str(), "%*x-%*x %*s %*x %x:%x %llu%n", &maj, &min_dev, &ino, &consumed) == 3 &&
          ino != 0ULL) {
        ids.insert({static_cast<uint64_t>(makedev(maj, min_dev)), static_cast<uint64_t>(ino)});
        // Also record stat(pathname) when present & non-deleted for overlayfs/btrfs subvolume dev aliasing.
        size_t pos = static_cast<size_t>(consumed);
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (pos < line.size() && line[pos] == '/') {
          std::string path = line.substr(pos);
          constexpr size_t kDelLen = 10;
          constexpr const char *kDeleted = " (deleted)";
          if (!(path.size() >= kDelLen && path.compare(path.size() - kDelLen, kDelLen, kDeleted) == 0)) {
            FileId fid;
            bool is_reg = false;
            if (stat_file_id(path, fid, &is_reg) && is_reg) ids.insert(fid);
          }
        }
      }
    }
  } catch (...) {
  }
  return ids;
}

FileIdSet collect_proc_self_open_fds() noexcept {
  FileIdSet ids;
  DIR *d = ::opendir("/proc/self/fd");
  if (!d) return ids;
  const int self_dir_fd = ::dirfd(d);
  while (const struct dirent *ent = ::readdir(d)) {
    const char *name = ent->d_name;
    if (!name || !std::isdigit(static_cast<unsigned char>(name[0]))) continue;
    char *end = nullptr;
    errno = 0;
    const long v = std::strtol(name, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < 0 || v > std::numeric_limits<int>::max()) continue;
    const int fd = static_cast<int>(v);
    if (fd == self_dir_fd) continue;
    struct stat st {};
    if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
      ids.insert({static_cast<uint64_t>(st.st_dev), static_cast<uint64_t>(st.st_ino)});
    }
  }
  ::closedir(d);
  return ids;
}

bool is_under_dir(const std::filesystem::path &file_canon, const std::filesystem::path &dir_canon) noexcept {
  try {
    auto dit = dir_canon.begin();
    auto fit = file_canon.begin();
    for (; dit != dir_canon.end(); ++dit, ++fit) {
      if (fit == file_canon.end() || *fit != *dit) return false;
    }
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace
#endif

PageCacheReleaseStats release_weight_files_page_cache(
    const std::vector<std::string> &paths,
    const PageCacheReleaseOptions &opt) noexcept {
  PageCacheReleaseStats st;
#ifdef __linux__
  try {
    FileIdSet excl_files;
    std::vector<std::filesystem::path> excl_dirs;
    for (const std::string &ep : opt.exclude_paths) {
      if (ep.empty()) continue;
      FileId fid;
      bool is_reg = false, is_dir = false;
      if (stat_file_id(ep, fid, &is_reg, &is_dir)) {
        if (is_reg) excl_files.insert(fid);
        if (is_dir) {
          std::error_code ec;
          auto c = std::filesystem::weakly_canonical(std::filesystem::path(ep), ec);
          if (!ec && !c.empty()) excl_dirs.push_back(std::move(c));
        }
      }
    }

    const FileIdSet mmap_ids = opt.skip_mmap_backed ? collect_proc_self_mmap_files() : FileIdSet{};
    const FileIdSet open_ids = opt.skip_open_fds ? collect_proc_self_open_fds() : FileIdSet{};
    FileIdSet seen;

    for (const std::string &p : paths) {
      if (p.empty()) continue;
      ++st.files_attempted;

      FileId fid;
      bool is_reg = false;
      uint64_t fsz = 0;
      if (!stat_file_id(p, fid, &is_reg, nullptr, &fsz) || !is_reg) {
        ++st.files_skipped_other;
        continue;
      }
      if (!seen.insert(fid).second) {
        ++st.files_skipped_other;
        continue;
      }

      bool excluded = (excl_files.count(fid) != 0);
      if (!excluded && !excl_dirs.empty()) {
        std::error_code ec;
        const auto fc = std::filesystem::weakly_canonical(std::filesystem::path(p), ec);
        if (!ec && !fc.empty()) {
          for (const auto &d : excl_dirs) {
            if (is_under_dir(fc, d)) {
              excluded = true;
              break;
            }
          }
        }
      }
      if (excluded) {
        ++st.files_skipped_excluded;
        continue;
      }
      if (opt.skip_mmap_backed && mmap_ids.count(fid) != 0) {
        ++st.files_skipped_mmap;
        continue;
      }
      if (opt.skip_open_fds && open_ids.count(fid) != 0) {
        ++st.files_skipped_open_fd;
        continue;
      }

      const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) {
        ++st.files_skipped_other;
        continue;
      }
      struct stat fst {};
      bool ok = false;
      if (::fstat(fd, &fst) == 0 && S_ISREG(fst.st_mode) &&
          static_cast<uint64_t>(fst.st_dev) == fid.dev &&
          static_cast<uint64_t>(fst.st_ino) == fid.ino) {
        ok = release_fd_page_cache(fd, 0, 0);
      }
      ::close(fd);
      if (ok) {
        ++st.files_released;
        st.bytes_released += fsz;
      } else {
        ++st.files_skipped_other;
      }
    }
  } catch (...) {
  }
#else
  (void)paths;
  (void)opt;
#endif
  return st;
}

PageCacheReleaseStats release_model_dir_weight_page_cache(
    const std::string &model_dir,
    const PageCacheReleaseOptions &opt) noexcept {
  if (model_dir.empty()) return {};
  std::vector<std::string> shards;
  try {
    std::error_code ec;
    const std::filesystem::path dir(model_dir);
    if (std::filesystem::is_regular_file(dir, ec)) {
      if (dir.extension() == ".safetensors") shards.push_back(dir.string());
    } else if (std::filesystem::is_directory(dir, ec)) {
      for (const auto &ent : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        std::error_code fec;
        if (!ent.is_regular_file(fec) || fec) continue;
        if (ent.path().extension() == ".safetensors") shards.push_back(ent.path().string());
      }
      std::sort(shards.begin(), shards.end());
    }
  } catch (...) {
    return {};
  }
  return release_weight_files_page_cache(shards, opt);
}

}  // namespace xenithium::util
