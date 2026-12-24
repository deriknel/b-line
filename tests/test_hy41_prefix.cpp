// Optional device test of Hy4.1-flash's cache with a prepared pack:
//  * a prompt read in full chunks has the loss of the same prompt read 8 rows at a time (the sliding-window ring);
//  * a prompt continued from a snapshot, on its own slot or forked to another, gives the logits and drafts of a cold read.
//   XEN_HY41_TEST_MODEL=DIR XEN_HY41_TEST_ENGRAM=DIR [XEN_HY41_TEST_DRAFTER=DIR] [XEN_HY41_TP=2] test_hy41_prefix
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/hy41/model.hpp"

using xenithium::arch::hy41::Model;
using xenithium::arch::hy41::ModelOptions;

static void check(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error(what);
}

struct Result {
  std::vector<float> logits;
  std::vector<int32_t> draft;
  bool operator==(const Result &) const = default;
};

static void read(Model &m, int slot, const std::vector<int32_t> &t, int chunk) {
  const int n = static_cast<int>(t.size());
  for (int i = 0; i < n; i += chunk) m.prefill(slot, t.data() + i, std::min(n - i, chunk), -1);
}

static Result finish(Model &m, int slot, const std::vector<int32_t> &suffix) {
  read(m, slot, suffix, m.prefill_chunk());
  Result r;
  m.prefill_logits(r.logits);
  if (m.draft_depth(1) > 0) r.draft = m.first_drafts(slot, m.prefill_pick(), m.draft_depth(1), 1);
  return r;
}

// Mean loss of the tokens after the first 512 of t, read chunk rows at a time.
static double loss(Model &m, const std::vector<int32_t> &t, int chunk) {
  const int n = static_cast<int>(t.size()), vocab = m.config().vocab;
  double sum = 0;
  int count = 0;
  m.begin(0);
  for (int i = 0; i < n; i += chunk)
    m.prefill_rows(0, t.data() + i, std::min(chunk, n - i), -1, [&](int from, int to, const float *rows) {
      for (int r = from; r < to; ++r) {
        if (i + r < 512 || i + r + 1 >= n) continue;
        const float *x = rows + static_cast<size_t>(r - from) * static_cast<size_t>(vocab);
        const double top = *std::max_element(x, x + vocab);
        double z = 0;
        for (int v = 0; v < vocab; ++v) z += std::exp(x[v] - top);
        sum -= x[t[static_cast<size_t>(i + r + 1)]] - top - std::log(z);
        ++count;
      }
    });
  return sum / count;
}

static std::vector<int32_t> tokens(int n, int base, int step, int mod) {
  std::vector<int32_t> v(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = base + (i * step) % mod;
  return v;
}

int main() try {
  const char *dir = std::getenv("XEN_HY41_TEST_MODEL"), *engram = std::getenv("XEN_HY41_TEST_ENGRAM");
  const char *drafter = std::getenv("XEN_HY41_TEST_DRAFTER"), *tp = std::getenv("XEN_HY41_TP");
  const char *backend = std::getenv("XEN_HY41_ENGRAM_BACKEND");
  if (!dir || !engram) {
    std::cout << "Set XEN_HY41_TEST_MODEL and XEN_HY41_TEST_ENGRAM for this device test.\n";
    return 77;
  }
  ModelOptions o;
  o.model_dir = dir;
  o.engram_dir = engram;
  if (backend && std::string(backend) == "pread") o.engram_backend = xenithium::arch::hy41::EngramBackend::pread;
  o.cards.clear();
  for (int c = 0; c < (tp ? std::atoi(tp) : 2); ++c) o.cards.push_back(static_cast<size_t>(c));
  o.max_ctx = 8192;
  o.slots = 2;
  o.prefix_cache_gib = 0.5;
  if (drafter) o.drafter_dir = drafter, o.drafter_enabled = true;
  Model m(o);
  check(m.snap_capacity() > 0, "no snapshots");

  const auto suffix = tokens(77, 2000, 53, 4001), other = tokens(700, 3000, 71, 3001);
  {
    const auto block = tokens(300, 1000, 37, 6101);  // repeated: the model copies it, if the window holds the right rows
    std::vector<int32_t> t;
    for (int i = 0; i < 6; ++i) t.insert(t.end(), block.begin(), block.end());
    const double small = loss(m, t, 8), full = loss(m, t, m.prefill_chunk());
    std::cout << "loss read 8 rows at a time " << small << ", in full chunks " << full << std::endl;
    check(std::abs(full - small) < 0.1, "a prompt read in full chunks is not the prompt read 8 rows at a time");
  }

  for (int n : {64, 512, 1536, 4096}) {
    const std::string at = " at " + std::to_string(n);
    const auto prompt = tokens(n, 1000, 37, 6101);
    m.begin(0);
    read(m, 0, prompt, m.prefill_chunk());
    const Result cold = finish(m, 0, suffix);
    m.begin(0);
    read(m, 0, prompt, m.prefill_chunk());
    const int id = m.snap_save(0);
    check(id >= 0, "snapshot not saved" + at);
    check(finish(m, 0, suffix) == cold, "saving a snapshot changed the sequence" + at);
    (void)finish(m, 0, other);  // move the slot well past it: the ring no longer holds the snapshot's window
    m.begin(1);
    (void)finish(m, 1, other);  // the fork's target holds another sequence
    m.snap_fork(1, 0, id);
    check(finish(m, 1, suffix) == cold, "forked snapshot differs from a cold read" + at);
    m.snap_restore(0, id);
    check(finish(m, 0, suffix) == cold, "restored snapshot differs from a cold read" + at);
    m.snap_free(id);
    std::cout << "prefix " << n << " OK" << std::endl;
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
