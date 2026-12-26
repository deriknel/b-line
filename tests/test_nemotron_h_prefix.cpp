// Optional device test of the Cascade 3 prefix cache with a prepared model: a prompt continued from a snapshot, on its
// own slot, forked to another or read back from disk, gives the logits and drafts of the same prompt read cold, bit for bit.
//   XEN_C3_TEST_MODEL=DIR [XEN_C3_TEST_DRAFTER=DIR] [XEN_C3_KV=int8|int4] [XEN_C3_TP=1|2] test_nemotron_h_prefix
#include "xenithium/arch/nemotron_h/model.hpp"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using xenithium::arch::nemotron_h::Model;
using xenithium::arch::nemotron_h::ModelOptions;

static void check(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error(what);
}

struct Result {
  std::vector<float> logits;
  std::vector<int32_t> draft;
  bool operator==(const Result &) const = default;
};

static void read(Model &m, int slot, const std::vector<int32_t> &t, int from) {
  const int n = static_cast<int>(t.size());
  for (int i = from; i < n; i += m.prefill_chunk()) m.prefill(slot, t.data() + i, std::min(n - i, m.prefill_chunk()), -1);
}

static Result finish(Model &m, int slot, const std::vector<int32_t> &suffix) {
  read(m, slot, suffix, 0);
  Result r;
  m.prefill_logits(r.logits);
  if (m.draft_depth(1) > 0) r.draft = m.first_drafts(slot, m.prefill_pick(), m.draft_depth(1), 1);
  return r;
}

static void exercise(Model &m, int n) {
  std::vector<int32_t> prompt(static_cast<size_t>(n)), suffix(77), other(300);
  for (int i = 0; i < n; ++i) prompt[static_cast<size_t>(i)] = 1000 + (i * 37) % 6101;
  for (int i = 0; i < 77; ++i) suffix[static_cast<size_t>(i)] = 2000 + (i * 53) % 4001;
  for (int i = 0; i < 300; ++i) other[static_cast<size_t>(i)] = 3000 + (i * 71) % 3001;
  const std::string at = " at " + std::to_string(n);
  m.begin(0);
  read(m, 0, prompt, 0);
  const Result cold = finish(m, 0, suffix);

  m.begin(0);
  read(m, 0, prompt, 0);
  const int id = m.snap_save(0);
  check(id >= 0, "snapshot not saved" + at);
  check(finish(m, 0, suffix) == cold, "saving a snapshot changed the sequence" + at);
  (void)finish(m, 0, other);  // move the slot well past it
  m.begin(1);
  (void)finish(m, 1, other);  // the fork's target holds another sequence
  m.snap_fork(1, 0, id);
  check(finish(m, 1, suffix) == cold, "forked snapshot differs from a cold read" + at);
  m.snap_restore(0, id);
  check(finish(m, 0, suffix) == cold, "restored snapshot differs from a cold read" + at);
  m.snap_restore(0, id);
  check(finish(m, 0, suffix) == cold, "second restore differs from a cold read" + at);
  const uint64_t key = m.snap_spill(0, id);
  check(key != 0 && m.spill_has(key), "conversation not spilled" + at);
  (void)finish(m, 1, other);
  check(m.snap_restore_disk(1, key), "spilled conversation not read back" + at);
  check(finish(m, 1, suffix) == cold, "conversation read back from disk differs from a cold read" + at);
  m.spill_drop(0, key);
  check(!m.snap_restore_disk(1, key), "dropped record still resumes" + at);
  m.snap_free(id);
  std::cout << "prefix " << n << " OK" << std::endl;
}

int main() try {
  const char *dir = std::getenv("XEN_C3_TEST_MODEL"), *drafter = std::getenv("XEN_C3_TEST_DRAFTER");
  const char *kv = std::getenv("XEN_C3_KV"), *tp = std::getenv("XEN_C3_TP");
  if (!dir) {
    std::cout << "Set XEN_C3_TEST_MODEL for this device test.\n";
    return 77;
  }
  ModelOptions o;
  o.model_dir = dir;
  o.context = 8192;
  o.slots = 2;
  o.kv_mode = kv && std::string(kv) == "int4" ? 1 : 0;
  o.tp = tp ? std::atoi(tp) : 1;
  o.prefix_cache_gib = 0.5;
  if (drafter) o.drafter_dir = drafter, o.drafter_int4 = true;
  Model m(o);
  check(m.snap_capacity() > 0, "no snapshots");
  const auto dir_spill = std::filesystem::temp_directory_path() / ("xen-c3-spill-" + std::to_string(getpid()));
  std::string err;
  check(m.spill_init(dir_spill.string(), 0, &err) && m.spill_on(), "spill store: " + err);
  for (int n : {64, 512, 1536, 4096}) exercise(m, n);
  std::filesystem::remove_all(dir_spill);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
