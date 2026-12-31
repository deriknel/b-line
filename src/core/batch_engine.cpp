// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/model/kv_spill.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/kv_capacity_error.hpp"
#include "xenithium/util/media_rows_error.hpp"
#include "xenithium/util/memory_governor.hpp"
#include "xenithium/util/host_mem.hpp"

#include <algorithm>
#include <numeric>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>

namespace xenithium::core {

namespace {
using dsec = std::chrono::duration<double>;
constexpr int kTreePathMax = 64;  // a tree row's path tokens (a segment holds <= max_rows rows)

// The leading rows of a draft tree that are a chain: row r's parent is row r - 1 (parents[0] = -1 is the fed token's
// row). At most `rows`, at least 1.
int first_path_rows(const std::vector<int> &parents, int rows) {
  int n = 1;
  while (n < rows && static_cast<size_t>(n) < parents.size() && parents[static_cast<size_t>(n)] == n - 1) ++n;
  return n;
}

template <class H>
void merge(H &to, const H &from) {
  merge_histogram(to, from);
}

// Prefill cost per call before the engine has its own samples: a fixed part and a part per row (ms).
constexpr double kPfFixedMs = 29.0, kPfRowMs = 0.32;
constexpr int kPfSamples = 32;
constexpr int kPfQuantum = 64;  // budget rows are a multiple of this

// XEN_ADAPTIVE_PREFILL constants (see BatchConfig::adaptive_prefill).
// While others decode, the prefill call's target duration is the fixed part of a call (the cheapest measured call
// since warm-up) plus a share of one measured decode step: T* = a + max(kApfFloorMs, kApfStepShare * step). The
// budget (rows) moves one quantum per measured call: it shrinks proportionally at once when a call overshoots T* by
// more than 2x (the decoders are waiting on it), otherwise one quantum down or up outside a dead band, and holds
// inside it.
constexpr double kApfStepShare = 1.0;   // the call may add one decode step on top of its fixed part
constexpr double kApfFloorMs = 8.0;      // ... but never less than this
constexpr int kApfColdRows = 256;        // first budget before any call has been measured (<= prefill_chunk)
// The smallest budget: a call below this many rows misses the TP2 BCS AllReduce path (the model turns it on at 256
// rows), which is both slower (192 rows measured slower than 256) and uses another reduction order. On models whose
// chunk is smaller the chunk is the floor.
constexpr int kApfMinRows = 256;
constexpr int kApfCallRing = 8;          // ring of recent budget-limited call times (feedback median)
}  // namespace

// Sampling workers: run fn(i) for i < n on the engine thread plus the workers; returns when all ran.
// An index is claimed together with the job's generation (one atomic word), so a worker that wakes
// late can never run a finished job's function on the next job's indices.
struct BatchEngine::Pool {
  std::vector<std::thread> th;
  std::mutex mu;
  std::condition_variable cv, done_cv;
  const std::function<void(size_t)> *fn = nullptr;
  size_t n = 0;
  std::atomic<uint64_t> ticket{0};  // generation << 32 | next index
  size_t done = 0;
  uint64_t gen = 0;
  bool quit = false;

  explicit Pool(int workers) {
    for (int w = 0; w < workers; ++w)
      th.emplace_back([this] {
        uint64_t seen = 0;
        while (true) {
          const std::function<void(size_t)> *f;
          size_t cnt;
          uint64_t g;
          {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit || gen != seen; });
            if (quit) return;
            seen = g = gen;
            f = fn;
            cnt = n;
          }
          if (f) run(f, cnt, g);
        }
      });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      quit = true;
    }
    cv.notify_all();
    for (auto &t : th) t.join();
  }
  void run(const std::function<void(size_t)> *f, size_t cnt, uint64_t g) {
    size_t mine = 0;
    while (true) {
      uint64_t cur = ticket.load();
      if ((cur >> 32) != (g & 0xffffffffu) || (cur & 0xffffffffu) >= cnt) break;
      if (!ticket.compare_exchange_weak(cur, cur + 1)) continue;
      (*f)(static_cast<size_t>(cur & 0xffffffffu));
      ++mine;
    }
    if (mine) {
      std::lock_guard<std::mutex> lk(mu);
      done += mine;
      if (done == n) done_cv.notify_all();
    }
  }
  void operator()(size_t cnt, const std::function<void(size_t)> &f) {
    uint64_t g;
    {
      std::lock_guard<std::mutex> lk(mu);
      fn = &f;
      n = cnt;
      done = 0;
      g = ++gen;
      ticket = (g & 0xffffffffu) << 32;
    }
    cv.notify_all();
    run(&f, cnt, g);
    std::unique_lock<std::mutex> lk(mu);
    done_cv.wait(lk, [&] { return done == n; });
    fn = nullptr;
  }
};

BatchEngine::BatchEngine(StepModel &m, BatchConfig cfg) : m_(m), cfg_(std::move(cfg)) {
  if (cfg_.model.max_model_len <= 0 || cfg_.model.max_model_len > m_.capacity())
    cfg_.model.max_model_len = static_cast<int32_t>(m_.capacity());
  cfg_.model.prompt_logprobs = m_.prompt_logprobs();
  for (auto &row : step_n_)  // each shape's first steps record its graphs, untimed
    for (int &n : row) n = -kWarmSteps;
  for (auto &a : ver_n_)
    for (int &n : a) n = -kWarmSteps;
  for (auto &a : pass_n_)
    for (int &n : a) n = -kWarmSteps;
  for (auto &a : deep_n_)
    for (int &n : a) n = -kWarmSteps;
  for (int &k : cur_k_) k = -1;  // no held layout / depth yet at any sequence count
  for (auto &row : conf_p_)
    for (float &p : row) p = -1.f;
  for (int &d : cur_depth_) d = -1;
  const int slots = std::min(m_.slots(), m_.max_rows());
  stats_.slots = static_cast<uint32_t>(slots);
  for (int s = slots - 1; s >= 0; --s) free_slots_.push_back(s);
  kv_shared_ = m_.kv_pool_tokens() > 0;
  kv_stats();
  pc_.assign(static_cast<size_t>(m_.slots()), SlotCache{});
  pc_on_ = cfg_.prefix_cache && m_.snap_capacity() > 0;  // 
  // the snapshot policy switches (BatchConfig::prefix_mark_last ...)
  if (pc_on_ && (cfg_.prefix_mark_last || cfg_.prefix_slot_reserve || cfg_.prefix_fork_unshared) && util::env_flag("XEN_PF_LOG"))
    std::fprintf(stderr, "engine: prefix cache policy: mark at the last call start %d, slot reserve %d, forks reserve unshared pages %d\n",
                 int(cfg_.prefix_mark_last), int(cfg_.prefix_slot_reserve), int(cfg_.prefix_fork_unshared));
  ready_bits_.store((pc_on_ && !m_.snap_prepin_done()) ? kNeedPrepin : 0u, std::memory_order_relaxed);
  tiers_ = std::max(1, m_.rope_tiers());
  // Tier-2 spill: only with a directory named and a model that has the store open. Off, nothing below runs.
  spill_on_ = pc_on_ && !cfg_.kv_spill_dir.empty() && m_.spill_on();
  spill_idx_.set_max(cfg_.kv_spill_records > 0 ? static_cast<size_t>(cfg_.kv_spill_records) : 0);
  if (spill_on_) {
    const char *tier = m_.spill_ephemeral() ? "RAM" : "NVMe";
    std::fprintf(stderr, "engine: Tier-2 KV spill on (%s): %s (cap %.2f GiB, %d records, sequences of %lld tokens or more)\n",
                 tier, cfg_.kv_spill_dir.c_str(), cfg_.kv_spill_gib, cfg_.kv_spill_records,
                 static_cast<long long>(cfg_.kv_spill_min_tokens));
    if (!m_.spill_ephemeral()) {
      const std::string idx_path = cfg_.kv_spill_dir + "/index.bin";
      idx_flush_.start(idx_path);
      const auto lres = spill_idx_.load_index_status(idx_path, m_.spill_model_tag());
      if (lres == model::KvSpillIndex::LoadResult::kTagMismatch) {
        std::fprintf(stderr,
                     "engine: Tier-2 KV spill index %s belongs to another model or configuration; dropping index and sweeping old records\n",
                     idx_path.c_str());
        ::unlink(idx_path.c_str());
        m_.spill_clear();
        stats_.spill_bytes = m_.spill_disk_bytes();
      } else if (lres == model::KvSpillIndex::LoadResult::kOk) {
        spill_idx_.prune([&](const model::KvSpillIndex::Entry &e) {
          // no KV record where the model needs one: an index written before spill_kv_record() existed
          return m_.spill_has(e.snap_key) && (e.kv_key == 0 ? !m_.spill_kv_record() : m_.spill_has(e.kv_key));
        });
        spill_idx_.set_max(cfg_.kv_spill_records > 0 ? static_cast<size_t>(cfg_.kv_spill_records) : 0);
        for (const auto &[kv, sn] : spill_idx_.take_trimmed()) m_.spill_drop(kv, sn);
        if (spill_idx_.size() > 0) {
          std::fprintf(stderr, "engine: Tier-2 KV spill restored %zu persistent sequence(s) from %s\n", spill_idx_.size(),
                       idx_path.c_str());
          stats_.spill_bytes = m_.spill_disk_bytes();
        }
      }
    }
  }
  if (cfg_.sample_threads > 1) pool_ = std::make_unique<Pool>(std::min(cfg_.sample_threads, m_.max_rows()) - 1);
}

BatchEngine::~BatchEngine() {
  stop();
  // Flush parked slots to Tier-2 NVMe before freeing their snapshots so active sessions survive restarts.
  // Runs before Model's destructor closes the spill writer, bounded by a 20 s cap so service shutdown stays within SIGKILL timeouts.
  if (spill_on_ && !m_.spill_ephemeral()) {
    constexpr double kFlushLimitS = 20.0;
    const auto t0 = clock::now();
    int flushed = 0;
    bool timed_out = false;
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
      if (dsec(clock::now() - t0).count() >= kFlushLimitS) {
        timed_out = true;
        break;
      }
      const SlotCache &sc = pc_[static_cast<size_t>(s)];
      if (!sc.hist.empty() && !sc.snaps.empty()) {
        const size_t n0 = spill_idx_.size();
        pc_tier2_write(s, sc.hist, sc.media_spans, /*save_idx=*/false);
        if (spill_idx_.size() > n0) ++flushed;
      }
    }
    // the final index (with the slots just flushed): written here, the scheduler has stopped so nobody waits for it,
    // with no time cap, as rc9 did. Abandoning it after a few seconds of a busy disk left the older index: the slots
    // flushed above were then not found after a restart. A write the flusher thread still has in flight is older and
    // is never renamed over this one.
    const auto ti = clock::now();
    std::string idx_err;
    const bool idx_ok = idx_flush_.finish(spill_idx_.serialize_index(m_.spill_model_tag()), &idx_err);
    const double idx_s = dsec(clock::now() - ti).count();
    if (!idx_ok)
      std::fprintf(stderr, "engine: Tier-2 KV spill index at shutdown: write failed (%s); index.bin keeps the last index written\n",
                   idx_err.c_str());
    else if (idx_s >= 1.0)
      std::fprintf(stderr, "engine: Tier-2 KV spill index written at shutdown in %.1f s\n", idx_s);
    if (flushed > 0 || timed_out)
      std::fprintf(stderr, "engine: Tier-2 KV spill shutdown flush wrote %d slot(s) in %.1f s%s\n", flushed,
                   dsec(clock::now() - t0).count(), timed_out ? " (20 s cap reached)" : "");
  }
  // the prefix cache's snapshots go back to the model (a later engine over the same model would
  // otherwise find its snapshot pool held by this one's)
  if (pc_on_)
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) pc_free_snaps(s);
}

void BatchEngine::start(EventSink *sink) {
  sink_ = sink;
  kv_shared_ = m_.kv_pool_tokens() > 0;  // the pool may have been re-sized since the constructor (kv_fit)
  kv_stats();
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = false;
  }
  thread_ = std::thread([this] { loop(); });
}

void BatchEngine::stop() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  drop_cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void BatchEngine::submit(uint64_t id, std::vector<int32_t> prompt, const SamplingParams &params) {
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.waiting++;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    submits_.push_back({id, std::move(prompt), params, clock::now()});
  }
  cv_.notify_one();
}

void BatchEngine::drop_slot_cache(int slot) {
  if (!pc_on_ || slot < 0 || slot >= static_cast<int>(pc_.size())) return;
  std::unique_lock<std::mutex> lk(mu_);
  if (stop_ || !thread_.joinable()) return;
  drops_.push_back(slot);
  const uint64_t my = ++drop_req_;
  cv_.notify_all();
  drop_cv_.wait(lk, [&] { return stop_ || drop_done_ >= my; });
}

void BatchEngine::cancel(uint64_t id) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    cancels_.push_back(id);
  }
  cv_.notify_one();
}

Stats BatchEngine::stats() const {
  Stats s;
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    s = stats_;
  }
  s.spill_index_write_failures = idx_flush_.failures();  // counted on the flusher thread
  return s;
}

double BatchEngine::warm_up(const std::vector<std::vector<WarmRequest>> &waves) {
  struct Sink final : EventSink {
    std::mutex mu;
    std::condition_variable cv;
    size_t done = 0;
    std::string error;
    void on_events(const Event *e, size_t n) override {
      std::lock_guard<std::mutex> lk(mu);
      for (size_t i = 0; i < n; ++i)
        if (e[i].finish != Finish::none) {
          ++done;
          if (e[i].finish != Finish::length && e[i].finish != Finish::stop && error.empty())
            error = std::string("request ended with ") + finish_name(e[i].finish) + (e[i].error.empty() ? "" : ": " + e[i].error);
        }
      cv.notify_all();
    }
  } sink;
  const auto t0 = clock::now();
  ready_bits_.fetch_or(kWarming, std::memory_order_acq_rel);
  start(&sink);
  uint64_t id = 0;
  size_t want = 0;
  for (const auto &wave : waves) {
    for (const auto &r : wave) submit(++id, r.prompt, r.params);
    want += wave.size();
    std::unique_lock<std::mutex> lk(sink.mu);
    sink.cv.wait(lk, [&] { return sink.done >= want; });
  }
  stop();
  sink_ = nullptr;
  pc_clear();  // the scratch requests' sequences are not kept (the pool may be re-sized next: kv_fit)
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    const uint32_t slots = stats_.slots;
    stats_ = Stats{};
    stats_.slots = slots;
    if (spill_on_) stats_.spill_bytes = m_.spill_disk_bytes();  // the disk keeps what the warm-up's reset does not see
  }
  kv_stats();
  pf_samples_.clear();
  pf_skipped_ = false;
  apf_samples_.clear();
  apf_skipped_ = false;
  apf_budget_ = 0;
  apf_floor_ms_ = 0.0;
  adaptive_last_ms_ = 0.0;
  apf_call_n_ = 0;
  apf_call_i_ = 0;
  step_ring_n_ = 0;
  step_ring_i_ = 0;
  step_ms_.clear();
  log_prefill_tokens_ = 0;
  log_prefill_s_ = 0;
  log_prefill_calls_ = 0;
  // Fail closed on warm-up error: keep kWarming set so /health never turns 200 after a failed start.
  if (!sink.error.empty()) throw std::runtime_error("warm-up: " + sink.error);
  ready_bits_.fetch_and(~kWarming, std::memory_order_acq_rel);
  return dsec(clock::now() - t0).count() * 1e3;
}

void BatchEngine::parallel(size_t n, const std::function<void(size_t)> &fn) {
  if (n == 0) return;
  if (!pool_ || n == 1) {
    for (size_t i = 0; i < n; ++i) fn(i);
    return;
  }
  (*pool_)(n, fn);
}

void BatchEngine::record_prefill(int rows, double ms) {
  // A call over 3x its prediction is a first use (a shape's first launch, a page fault), not the cost: one such sample
  // stays out of the fit (as spec_step's step times). The next one is taken whatever it is, so a cost that did change
  // is learnt from its second call.
  if (!pf_samples_.empty() && !pf_skipped_) {
    const auto [a, b] = pf_fit();
    if (ms > 3 * (a + b * rows)) {
      pf_skipped_ = true;
      return;
    }
  }
  pf_skipped_ = false;
  pf_samples_.push_back({rows, ms});
  if (pf_samples_.size() > kPfSamples) pf_samples_.pop_front();
}

int BatchEngine::budget_rows() const {
  const int chunk = m_.prefill_chunk();
  if (cfg_.prefill_stall_ms <= 0) return chunk;
  const auto [a, b] = pf_fit();
  const double rows = (cfg_.prefill_stall_ms - a) / b;
  int r = static_cast<int>(rows) / kPfQuantum * kPfQuantum;
  return std::clamp(r, std::min(kPfQuantum, chunk), chunk);
}

std::pair<double, double> BatchEngine::pf_fit() const {
  // fit ms = a + b rows to the recent calls (least squares); one distinct size scales the defaults
  double a = kPfFixedMs, b = kPfRowMs;
  if (!pf_samples_.empty()) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    int lo = std::numeric_limits<int>::max(), hi = 0;
    for (const auto &[r, t] : pf_samples_) {
      sx += r, sy += t, sxx += static_cast<double>(r) * r, sxy += r * t;
      lo = std::min(lo, r), hi = std::max(hi, r);
    }
    const double n = static_cast<double>(pf_samples_.size());
    const double var = sxx - sx * sx / n;
    if (hi - lo >= kPfQuantum && var > 0) {
      b = (sxy - sx * sy / n) / var;
      a = (sy - b * sx) / n;
    }
    if (!(hi - lo >= kPfQuantum && var > 0) || b <= 0.01 || a < 0) {
      // one size seen: the default per-row cost, scaled to the observed calls when they are large
      // enough to say something about it; the fixed part is what is left of the mean call
      const double mr = sx / n, mt = sy / n;
      b = kPfRowMs * (mr >= 2 * kPfQuantum ? mt / (kPfFixedMs + kPfRowMs * mr) : 1.0);
      a = std::max(0.0, mt - b * mr);
    }
  }
  return {a, b};
}

// ---- XEN_ADAPTIVE_PREFILL (BatchConfig::adaptive_prefill) ---------------------------------------------
// While any request decodes, the prefill call's row budget is closed-loop: its target duration follows the
// measured decode step time (a call may add one decode step to the decoding streams' gap, at least 8 ms), and
// the budget follows the measured time of the calls it made. A context-aware cost fit over the completed calls
// (rows, start position, ms) only supplies the per-row slope for the dead band and the diagnostic log; the
// decision itself is a local feedback on the call's own measurement, so kernel thresholds and the context cost
// need no invertible model. The one managed quantity is the effective prefill row budget; all other scheduling
// inputs stay authoritative.

void BatchEngine::record_step_ms(double ms) {
  if (!(ms > 0.0) || !std::isfinite(ms)) return;
  step_ring_[static_cast<size_t>(step_ring_i_)] = ms;
  step_ring_i_ = (step_ring_i_ + 1) % kStepRing;
  if (step_ring_n_ < kStepRing) ++step_ring_n_;
}

double BatchEngine::decode_step_median_ms() const {
  if (step_ring_n_ <= 0) return 0.0;
  const int n = std::min(step_ring_n_, kStepRing);
  std::array<double, kStepRing> tmp{};
  // the newest n entries of the ring, in time order ending at step_ring_i_
  for (int k = 0; k < n; ++k) {
    const int idx = (step_ring_i_ - n + k + kStepRing) % kStepRing;
    tmp[static_cast<size_t>(k)] = step_ring_[static_cast<size_t>(idx)];
  }
  std::array<double, kStepRing> v{};
  std::copy(tmp.begin(), tmp.begin() + n, v.begin());
  std::sort(v.begin(), v.begin() + n);
  return n % 2 ? v[static_cast<size_t>(n / 2)] : 0.5 * (v[static_cast<size_t>(n / 2 - 1)] + v[static_cast<size_t>(n / 2)]);
}

void BatchEngine::record_prefill_adaptive(int rows, double ms, int64_t start_pos) {
  if (!cfg_.adaptive_prefill || rows <= 0 || !(ms > 0.0) || !std::isfinite(ms)) return;
  // Only a call that used the budget is a sample of the cost at that size: a prompt's last partial call, or one cut
  // at a snapshot mark, is smaller because the prompt ended there, not because the budget is that size. Recording it
  // as feedback would read "cheap call" and grow the budget on a prompt tail.
  if (rows >= kPfQuantum && (apf_floor_ms_ <= 0.0 || ms < apf_floor_ms_)) apf_floor_ms_ = ms;
  const bool budget_limited = apf_budget_ > 0 ? rows >= apf_budget_ : true;
  if (budget_limited) {
    adaptive_last_ms_ = ms;
    apf_call_ms_[apf_call_i_] = ms;
    apf_call_i_ = (apf_call_i_ + 1) % kApfCallRing;
    if (apf_call_n_ < kApfCallRing) ++apf_call_n_;
  }
  // The same first-use rule as record_prefill, on the adaptive samples: one call far over its prediction stays
  // out of the fit; the next one is taken whatever it is, so a cost that did change is learnt from its second call.
  if (!apf_samples_.empty() && !apf_skipped_) {
    const auto [a, b] = adaptive_fit(start_pos);
    if (ms > 3.0 * (a + b * rows)) {
      apf_skipped_ = true;
      return;
    }
  }
  apf_skipped_ = false;
  apf_samples_.push_back(PfSamplePos{rows, ms, start_pos});
  if (apf_samples_.size() > static_cast<size_t>(kPfSamples)) apf_samples_.pop_front();
}

std::pair<double, double> BatchEngine::adaptive_fit(int64_t start_pos) const {
  // ms = a + rows * (b + c * start_pos), least squares over the adaptive samples; falls back to a row-only fit
  // when the context term is not determined (too few samples or positions, or a degenerate normal matrix), and
  // with no adaptive samples at all to the row-only pf_fit().
  if (apf_samples_.empty()) {
    auto [a, b] = pf_fit();
    return {a, b};
  }
  // Row-only fallback over the adaptive samples: least squares when two sizes were seen; otherwise the default
  // fixed/per-row ratio scaled to the observed mean call (unlike pf_fit's, the scale applies at any call size:
  // an adaptive budget can stay at small calls for a long time and still has to learn their cost).
  const auto row_fallback = [&] {
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    int lo = std::numeric_limits<int>::max(), hi = 0;
    for (const PfSamplePos &sp : apf_samples_) {
      sx += sp.rows, sy += sp.ms, sxx += static_cast<double>(sp.rows) * sp.rows, sxy += sp.rows * sp.ms;
      lo = std::min(lo, sp.rows), hi = std::max(hi, sp.rows);
    }
    const double n = static_cast<double>(apf_samples_.size());
    const double var = sxx - sx * sx / n;
    if (hi - lo >= kPfQuantum && var > 0) {
      double b = (sxy - sx * sy / n) / var, a = (sy - b * sx) / n;
      if (b > 0.01 && a >= 0.0 && std::isfinite(a) && std::isfinite(b)) return std::pair<double, double>{a, b};
    }
    // One call size so far (or a degenerate fit): the per-row cost is the default's scaled to the mean call when
    // the calls are large enough to say something about it (as pf_fit does); small calls alone do not determine a
    // slope, so the default per-row cost stays and the fixed part comes from the observations.
    const double mr = sx / n, mt = sy / n;
    if (!(mr > 0.0) || !(mt > 0.0)) {
      auto [a, b] = pf_fit();
      return std::pair<double, double>{a, b};
    }
    const double b = kPfRowMs * (mr >= 2 * kPfQuantum ? mt / (kPfFixedMs + kPfRowMs * mr) : 1.0);
    return std::pair<double, double>{std::max(0.0, mt - b * mr), b};
  };
  if (apf_samples_.size() < 4) return row_fallback();
  double m[3][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  for (const PfSamplePos &sp : apf_samples_) {
    const double r = static_cast<double>(sp.rows), x2 = r * static_cast<double>(sp.pos);
    const double f[3] = {1.0, r, x2};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) m[i][j] += f[i] * f[j];
      m[i][3] += f[i] * sp.ms;
    }
  }
  // Gaussian elimination with partial pivoting on the 3x3 normal equations.
  for (int c = 0; c < 3; ++c) {
    int p = c;
    for (int i = c + 1; i < 3; ++i)
      if (std::fabs(m[i][c]) > std::fabs(m[p][c])) p = i;
    if (std::fabs(m[p][c]) < 1e-12) return row_fallback();
    if (p != c)
      for (int j = c; j < 4; ++j) std::swap(m[c][j], m[p][j]);
    for (int i = c + 1; i < 3; ++i) {
      const double k = m[i][c] / m[c][c];
      for (int j = c; j < 4; ++j) m[i][j] -= k * m[c][j];
    }
  }
  double sol[3] = {0, 0, 0};
  for (int i = 2; i >= 0; --i) {
    double v = m[i][3];
    for (int j = i + 1; j < 3; ++j) v -= m[i][j] * sol[j];
    sol[i] = v / m[i][i];
  }
  const double a = sol[0], b = sol[1], c = sol[2];
  if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) || a < 0.0 || b <= 0.01 || c < 0.0) return row_fallback();
  const double bb = b + c * static_cast<double>(std::max<int64_t>(0, start_pos));
  if (!std::isfinite(bb) || bb <= 0.01) return row_fallback();
  return {a, bb};
}

double BatchEngine::adaptive_call_median_ms() const {
  // The observations are reset by adaptive_rows() whenever the budget changes, so every entry is a call at the budget
  // in force: the median is apples-to-apples and one call that hit a graph record or another one-off stall cannot
  // walk the budget down.
  if (apf_call_n_ <= 0) return 0.0;
  std::array<double, kApfCallRing> v{};
  const int n = std::min(apf_call_n_, 3);
  for (int k = 0; k < n; ++k)
    v[static_cast<size_t>(k)] = apf_call_ms_[static_cast<size_t>((apf_call_i_ - 1 - k + kApfCallRing) % kApfCallRing)];
  std::sort(v.begin(), v.begin() + n);
  return n % 2 ? v[static_cast<size_t>(n / 2)] : 0.5 * (v[static_cast<size_t>(n / 2 - 1)] + v[static_cast<size_t>(n / 2)]);
}

double BatchEngine::adaptive_fixed_ms() const {
  // The fixed part of a call: the cheapest adaptive call measured since warm-up, a quantity that does not move
  // with the budget. It has to persist: with the (fixed-size) sample window, a run of large calls ages the small
  // ones out, and a floor taken from the window would then rise to a large call's time and let the budget grow
  // without bound. Only calls of at least one quantum are recorded (a prompt's tail call of a few rows can run
  // another kernel path and would understate it). Before any sample, the upstream default.
  return apf_floor_ms_ > 0.0 ? apf_floor_ms_ : kPfFixedMs;
}

int BatchEngine::adaptive_rows_at(int64_t start_pos) const {
  const int chunk = m_.prefill_chunk();
  if (!cfg_.adaptive_prefill) return budget_rows();
  const int q = std::min(kPfQuantum, chunk);
  const int lo = std::min(kApfMinRows, chunk);  // never below the model's fast two-card sum path (or the chunk)
  // XEN_ADAPTIVE_PREFILL: with the switch on the controller owns the budget while others decode.
  // prefill_stall_ms > 0 caps the call's duration; <= 0 means no explicit cap (the chunk is the only limit).
  const double cap = cfg_.prefill_stall_ms > 0.0 ? cfg_.prefill_stall_ms : 0.0;
  const double t_step = decode_step_median_ms();
  // Cold start: no decode step measured yet. The static stall budget when the caller set one, else a moderate
  // first budget (a whole-chunk first call while others decode is the tail this controller exists to avoid).
  if (t_step <= 0.0) return std::clamp(cap > 0.0 ? std::max(budget_rows(), lo) : std::min(chunk, kApfColdRows), lo, chunk);
  const double a_est = adaptive_fixed_ms();
  const double share = std::max(kApfFloorMs, kApfStepShare * t_step);
  double target = a_est + share;
  if (cap > 0.0) target = std::min(target, a_est + cap);  // the explicit cap bounds the call above its fixed part
  // Feedback on the median of recent budget-limited calls taken at the budget in force:
  //   a call far over target (> 2x): cut proportionally at once (the decoders are waiting on this call);
  //   over target + band: step down one quantum;
  //   under target - band: step up one quantum;
  //   inside: hold.
  // A measured call is a local observation of the real cost curve, so hardware kernel thresholds (a cheaper path
  // above some row count, a jump at a lanes threshold) and the context-dependent attention cost need no invertible
  // model. The band is at least the cost of one quantum (from the fitted slope at this position) and at least
  // +-15% of target: a one-step move must not by itself carry the call across the band and back, and a median
  // keeps a one-off stall (a graph record, a page fault) from walking the budget down.
  double budget = apf_budget_ > 0 ? apf_budget_ : static_cast<double>(std::min(chunk, kApfColdRows));
  if (adaptive_last_ms_ > 0.0 && budget > 0.0) {
    const double obs = adaptive_call_median_ms();
    if (obs > 0.0) {
      const double q_ms = adaptive_fit(start_pos).second * static_cast<double>(q);
      const double band = std::clamp(q_ms, 0.15 * target, 0.25 * target);
      if (obs > 2.0 * target) budget *= std::clamp(target / obs, 0.25, 0.75);
      else if (obs > target + band) budget -= q;
      else if (obs < target - band) budget += q;
    }
  }
  const int r = static_cast<int>(budget) / q * q;
  return std::clamp(r, lo, chunk);
}

int BatchEngine::adaptive_rows(int64_t start_pos) {
  const int chunk = m_.prefill_chunk();
  const int r = adaptive_rows_at(start_pos);
  if (!cfg_.adaptive_prefill) return r;
  const int lo = std::min(kApfMinRows, chunk);
  // A change of budget starts a fresh observation window: the feedback median must only mix calls of one size.
  const int prev = apf_budget_;
  apf_budget_ = r <= 0 ? apf_budget_ : r;
  apf_budget_ = std::clamp(apf_budget_, lo, chunk);
  if (apf_budget_ != prev) {
    apf_call_n_ = 0;
    apf_call_i_ = 0;
  }
  return apf_budget_;
}

bool BatchEngine::is_stop(const Req &r, int32_t tok) const {
  const auto &st = r.params.stop_token_ids;
  if (std::find(st.begin(), st.end(), tok) != st.end()) return true;
  if (r.params.ignore_eos) return false;
  return std::find(cfg_.eos_ids.begin(), cfg_.eos_ids.end(), tok) != cfg_.eos_ids.end();
}

Finish BatchEngine::emit(Req &r, int32_t tok, TokenLogprob *lp, Event &ev, bool forced, double *itl_out) {
  // A forced token (the thinking close) is not the model's pick: its logprob would be another token's, so an empty one
  // goes out in its place to keep `logprobs` aligned with `tokens`.
  if (lp) ev.logprobs.push_back(forced ? TokenLogprob{} : std::move(*lp));
  if (r.sampler) r.sampler->accept(tok);
  if (r.constraint) r.constraint->accept(tok);
  if (ev.n >= Event::kMaxTokens) throw std::logic_error("batch engine: a step kept more tokens than Event::kMaxTokens");
  ev.tokens[ev.n++] = tok;
  r.think_forced_tail = forced;
  if (cfg_.lookup > 0 || cfg_.copy_lookup) r.lk_hist.push_back(tok);
  if (cfg_.burst_edit && r.burst_drafter) r.burst_drafter->append(tok);
  if (kv_shared_ || pc_on_ || tiers_ > 1) r.out.push_back(tok);  // a preempted request re-prefills them; the parked history
  if (r.generated == 0) r.t_first = clock::now();
  if (ev.n == 1) {  // this step's first token for the request (ev.n was bumped above): the gap since its previous step's is one inter-token sample
    const auto t = clock::now();
    // a sampling worker stores the gap in its own slot (itl_out) rather than on the shared itl_add_: only the engine
    // thread touches that histogram. The engine thread's own callers pass nullptr and observe here.
    if (r.generated > 0 && r.t_last != clock::time_point{}) {
      const double dt = dsec(t - r.t_last).count();
      if (itl_out) *itl_out = dt;
      else itl_add_.observe(dt);
    }
    r.t_last = t;
  }
  ++r.generated;
  r.next = tok;
  // The reasoning block's own accounting (BatchConfig::thinking_budget): the model's tokens spend the budget, and the
  // block ends when the model says so itself - then the engine never touches this request again.
  if (r.think_left >= 0) {
    if (!forced) {
      const size_t at = static_cast<size_t>(r.generated) - 1;
      if (r.think_left > 0) --r.think_left;  // (a budget of 0: closed at once, not unlimited)
      if (at < cfg_.thinking_open.size() ? tok != cfg_.thinking_open[at] : false) r.think_left = -1;  // the reply does not start with reasoning
      if (tok == cfg_.thinking_end) r.think_left = -1;  // the model closed its reasoning: no cut
    } else if (r.think_force.empty())
      r.think_left = -1;  // the engine's close is out: the block is closed, the rest is the answer
  }
  if (!forced && is_stop(r, tok)) {  // the close is the engine's token: a stop id inside it must not end the request
    ev.stop_token = true;
    return Finish::stop;
  }
  if (r.generated >= r.params.max_tokens) return Finish::length;
  if (r.pos >= m_.capacity()) return Finish::length;  // no position left to feed it
  return Finish::none;
}

bool BatchEngine::think_due(const Req &r) const {
  if (!think_open(r)) return false;
  if (r.generated < static_cast<int>(cfg_.thinking_open.size())) return false;  // still in the opening
  if (r.think_left <= 0) return true;  // the budget's reasoning tokens are out
  // The other half of the failure this feature fixes: a request that reasons until `max_tokens` runs dry answers with
  // nothing. When what is left cannot hold the close and a real answer, close now.
  // the close is thinking_close plus the block's own end token when the string lacks it (think_cut appends it)
  int close = static_cast<int>(cfg_.thinking_close.size());
  if (cfg_.thinking_end >= 0 &&
      std::find(cfg_.thinking_close.begin(), cfg_.thinking_close.end(), cfg_.thinking_end) == cfg_.thinking_close.end())
    ++close;
  return r.params.max_tokens - r.generated <= close + BatchConfig::kThinkingHeadroom;
}

void BatchEngine::think_cut(Req &r) {
  r.think_left = -1;
  r.think_force = cfg_.thinking_close;
  // Whatever the user's --thinking-end-str holds, the block has to end with its own end token or the server's parser
  // would read the whole reply as reasoning.
  if (cfg_.thinking_end >= 0 &&
      std::find(r.think_force.begin(), r.think_force.end(), cfg_.thinking_end) == r.think_force.end())
    r.think_force.push_back(cfg_.thinking_end);
  // The drafts waiting for the next step continue the reasoning this cut abandons: they go, and the request runs one row
  // until its close is out (spec_step sizes its segment from r.drafts).
  r.drafts.clear();
  r.tree.clear();
  r.conf.clear();  // (--conf-rows: the dropped drafts' probabilities)
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.thinking_cuts;
  }
  static const bool th_log = util::env_flag("XEN_THINK_LOG");
  if (th_log)
    std::fprintf(stderr, "think: request %llu closed at %d tokens (%zu close tokens, %d of max_tokens left)\n",
                 static_cast<unsigned long long>(r.id), r.generated, r.think_force.size(),
                 r.params.max_tokens - r.generated);
}

void BatchEngine::publish_early(std::vector<Event> &evs) {
  if (evs.empty()) return;
  if (sink_) sink_->on_events(evs.data(), evs.size());
}

// Handed over at once and not through events_: a request with an event there sits out the decode step of the iteration.
void BatchEngine::report_prompt(const Req &r) {
  if (!r.params.report_progress || r.resumed || !sink_) return;  // resumed: its output has started
  Event e;
  e.id = r.id;
  e.prompt_done = static_cast<int32_t>(r.prefilled);
  e.prompt_cached = static_cast<int32_t>(r.cached);
  sink_->on_events(&e, 1);
}

void BatchEngine::device_lps(const std::vector<const Req *> &reqs, const int32_t *toks, std::vector<TokenLogprob> &lps) {
  std::vector<int32_t> t(reqs.size(), -1);
  int top = -1;
  for (size_t i = 0; i < reqs.size(); ++i)
    if (reqs[i]) {
      t[i] = toks[i];
      top = std::max(top, reqs[i]->params.logprobs);
    }
  lps.assign(reqs.size(), TokenLogprob{});
  if (top < 0) return;
  m_.row_logprobs(static_cast<int>(reqs.size()), t.data(), top, lps.data());
  for (size_t i = 0; i < reqs.size(); ++i)  // each request its own count (a prefix of the best first list)
    if (reqs[i] && lps[i].top.size() > static_cast<size_t>(reqs[i]->params.logprobs)) lps[i].top.resize(static_cast<size_t>(reqs[i]->params.logprobs));
}

void BatchEngine::sample_rows(std::vector<Pick> &picks) {
  parallel(picks.size(), [&](size_t i) {
    Pick &p = picks[i];
    Req &r = *p.r;
    if (p.cn > 0) {  // candidates (no mask, no logprobs); -1 = nothing finite kept: the full row decides below
      p.tok = r.sampler->sample_cands(p.cid, p.cval, p.cn);
      return;
    }
    const uint64_t *allowed = r.constraint ? r.constraint->allowed() : nullptr;
    if (r.sampler) p.tok = r.sampler->sample(p.row, m_.vocab(), nullptr, 0, allowed);
    if (r.params.logprobs >= 0) {
      Sampler::raw_logprobs(p.row, m_.vocab(), p.tok, r.params.logprobs, p.lp);
      p.has_lp = true;
    }
  });
}

int BatchEngine::cands_for(const std::vector<const Req *> &reqs) const {
  const int tmax = m_.cand_tiles();
  if (tmax <= 0) return 0;
  int T = 0;
  for (const Req *r : reqs) {
    if (!r->host) continue;
    // logprobs of a candidate row come from the model's records (device_logprobs)
    const bool lp_ok = r->params.logprobs < 0 || (m_.device_logprobs() && r->params.logprobs <= kDevLpTop);
    if (!r->sampler || r->constraint || !lp_ok || !r->sampler->cands_ok(tmax)) return 0;
    T = std::max(T, r->params.top_k);
  }
  return T;
}

void BatchEngine::spec_step(const std::vector<size_t> &dec_in, std::vector<std::pair<size_t, Finish>> &done, uint64_t &gen_add) {
  const int N = static_cast<int>(dec_in.size());
  const auto t_step = clock::now();  // the step's time per (sequences, rows per sequence)
  for (size_t i : dec_in) ++active_[i]->dec_steps, active_[i]->dec_peers += static_cast<uint64_t>(N - 1);
  std::vector<size_t> dec = dec_in;
  std::vector<int> rr(static_cast<size_t>(N)), off(static_cast<size_t>(N));  // rows and first row of each segment
  int sr = 1;
  const bool uneq = unequal_on();
  if (!uneq && m_.own_rows(N)) {
    const int R = m_.step_rows_at(N);
    int total = 0;
    for (int k = 0; k < N; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      total += rr[static_cast<size_t>(k)] =
          static_cast<int>(std::min<int64_t>(1 + static_cast<int64_t>(r.drafts.size()), std::max<int64_t>(1, m_.capacity() - r.pos)));
    }
    for (; total > R && total > N; --total) --*std::max_element(rr.begin(), rr.end());
    sr = *std::max_element(rr.begin(), rr.end());
  } else if (!uneq) {
    // rows per segment: the fed token + the drafts the step's shape allows, as many as every request
    // has (segments are the same size) and as fit in each one's capacity
    const bool copy_long = (cfg_.copy_lookup || cfg_.burst_edit) && N == 1 && active_[dec[0]]->lk_used && m_.lookup_seg_rows_max() > 1;
    int max_d = N == 1 ? std::max(m_.draft_depth(1), m_.wide_depth()) : m_.draft_depth(N);  // a held wide block
    if (copy_long) max_d = std::max(max_d, m_.lookup_seg_rows_max() - 1);
    sr = 1 + max_d;
    for (size_t i : dec) {
      const Req &r = *active_[i];
      sr = std::min<int>(sr, 1 + static_cast<int>(r.drafts.size()));
      sr = static_cast<int>(std::min<int64_t>(sr, std::max<int64_t>(1, m_.capacity() - r.pos)));
    }
    const int step_cap = copy_long ? std::max(m_.step_rows_at(N), m_.lookup_seg_rows_max()) : m_.step_rows_at(N);
    sr = std::max(1, std::min(sr, step_cap / N));
    std::fill(rr.begin(), rr.end(), sr);
  } else {
    // Unequal segments. A request carries its drafts (the layout pick_layout chose at the last accept: B - 1 drafts
    // or none); the drafting ones first with B rows each, the rest one row (StepModel::unequal_segments); a request
    // with fewer drafts than B - 1 (its capacity, a fresh prompt's first drafts) runs one row, and the lowest-yield
    // drafting requests drop theirs while the rows exceed step_rows_at(N).
    // Two classes (StepModel::unequal_classes; pick_deep's layouts): the rest B2 rows each, 1 <= B2 < B.
    std::vector<int> d(static_cast<size_t>(N)), room(static_cast<size_t>(N));
    const int R = m_.step_rows_at(N);
    int B = 1;
    for (int k = 0; k < N; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      room[static_cast<size_t>(k)] = static_cast<int>(std::min<int64_t>(R, std::max<int64_t>(1, m_.capacity() - r.pos)));  // rows its capacity takes
      d[static_cast<size_t>(k)] = static_cast<int>(std::min<int64_t>(static_cast<int64_t>(r.drafts.size()), std::max<int64_t>(0, m_.capacity() - r.pos - 1)));
      B = std::max(B, 1 + d[static_cast<size_t>(k)]);
    }
    B = std::min(B, R);
    // rows per request at segment sizes (b, b2): b for those holding b - 1 drafts or more (a request's drafts are a chain:
    // it may run fewer of them), b2 for the rest (one row; two classes: a request holding fewer than b2 - 1 drafts pads
    // its rows with its fed token, drafts like any other that are right by chance only); while the rows exceed
    // R, the b-row request with the fewest expected tokens runs b2 rows. -1: b2 rows do not fit (the step's rows
    // or a request's capacity).
    auto lay = [&](int b, int b2, std::vector<int> &out) {
      int total = 0;
      for (int k = 0; k < N; ++k) {
        total += out[static_cast<size_t>(k)] = d[static_cast<size_t>(k)] >= b - 1 && b > 1 ? b : b2;
        if (out[static_cast<size_t>(k)] > room[static_cast<size_t>(k)]) return -1;
      }
      while (total > R) {
        int w = -1;
        double wv = 0;
        for (int k = 0; k < N; ++k)
          if (out[static_cast<size_t>(k)] > b2) {
            const double v = expected_tokens(*active_[dec[static_cast<size_t>(k)]], b - 1);
            if (w < 0 || v < wv) w = k, wv = v;
          }
        if (w < 0) return b2 > 1 ? -1 : total;
        total -= out[static_cast<size_t>(w)] - b2;
        out[static_cast<size_t>(w)] = b2;
      }
      return total;
    };
    lay(B, 1, rr);
    // rows by the drafts' confidence (BatchConfig::conf_rows): the model's layout of the most expected tokens per ms;
    // else the cost search below
    const bool by_conf = cfg_.conf_rows && conf_layout(dec, d, rr);
    // B = the most drafts any request holds demotes the requests holding fewer to one row (a request that
    // joined at another sequence count, 1 x 8 + 1 x 1 at 2 streams). With the model's cost, (B, B2) are the segment
    // sizes among the held draft counts with the most expected tokens per ms of the verify (the drafter pass follows
    // either way).
    if (!by_conf && B > 2 && m_.spec_cost_rows(N, N, true) > 0) {
      auto value = [&](const std::vector<int> &x, int total) {
        double tok = 0;
        for (int k = 0; k < N; ++k) tok += expected_tokens(*active_[dec[static_cast<size_t>(k)]], std::min(d[static_cast<size_t>(k)], x[static_cast<size_t>(k)] - 1));
        const double ms = m_.spec_cost_rows(N, total, true);
        return ms > 0 ? tok / ms : 0.0;
      };
      int tb = 0;
      for (int k = 0; k < N; ++k) tb += rr[static_cast<size_t>(k)];
      double best = value(rr, tb);
      std::vector<int> x(static_cast<size_t>(N));
      const bool classes = m_.unequal_classes();
      for (int k = -1; k < N; ++k) {  // b: B, then each held count below it
        const int b = k < 0 ? B : 1 + d[static_cast<size_t>(k)];
        if (b < 2 || (k >= 0 && b >= B)) continue;
        for (int b2 = 1; b2 < (classes ? b : 2); ++b2) {  // b2: one row, then (two classes) every size below b
          if (k < 0 && b2 == 1) continue;  // (B, 1): rr
          const int t = lay(b, b2, x);
          if (t < 0) continue;
          const double v = value(x, t);
          if (v > best * (1 + 1e-9)) best = v, rr = x;
        }
      }
    }
    // the widest segments first (stable: the others keep their order)
    const int rmax = *std::max_element(rr.begin(), rr.end());
    std::vector<int> ord(static_cast<size_t>(N));
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_partition(ord.begin(), ord.end(), [&](int k) { return rr[static_cast<size_t>(k)] == rmax && rmax > 1; });
    std::vector<size_t> dec2;
    std::vector<int> rr2;
    for (int k : ord) dec2.push_back(dec[static_cast<size_t>(k)]), rr2.push_back(rr[static_cast<size_t>(k)]);
    dec = std::move(dec2), rr = std::move(rr2);
    sr = rr[0];
  }
  int rows = 0;
  for (int k = 0; k < N; ++k) off[static_cast<size_t>(k)] = rows, rows += rr[static_cast<size_t>(k)];
  // a segment's rows that carry its request's drafts (a padded segment of the second class has fewer than its rows)
  std::vector<int> rv(static_cast<size_t>(N));
  for (int k = 0; k < N; ++k) rv[static_cast<size_t>(k)] = std::min(rr[static_cast<size_t>(k)], 1 + static_cast<int>(active_[dec[static_cast<size_t>(k)]]->drafts.size()));
  // where the model cannot verify trees in this step (StepModel::verifies_trees), a request's tree
  // goes as its first path: the rows past it are padding, as a padded segment's
  bool held_tree = false;
  for (int k = 0; k < N; ++k) held_tree |= !active_[dec[static_cast<size_t>(k)]]->tree.empty();
  bool step_trees = true;
  if (held_tree) {
    std::vector<int> step_slots(static_cast<size_t>(N));
    for (int k = 0; k < N; ++k) step_slots[static_cast<size_t>(k)] = active_[dec[static_cast<size_t>(k)]]->slot;
    step_trees = m_.verifies_trees(step_slots, rr);
  }
  if (!step_trees)
    for (int k = 0; k < N; ++k) {
      const std::vector<int> &parents = active_[dec[static_cast<size_t>(k)]]->tree;
      if (!parents.empty()) rv[static_cast<size_t>(k)] = first_path_rows(parents, rv[static_cast<size_t>(k)]);
    }
  std::vector<int32_t> toks(static_cast<size_t>(rows));
  std::vector<StepModel::SpecSeg> segs;
  bool host = false;
  // a request whose drafts are a tree verifies it as one, in a step of any number of sequences (the model drafts
  // trees only where it verifies them): a greedy request, and a sampled one too (the walk takes the sampler's draw
  // at each row: the draws a chain would make along the same tokens); constrained requests and the lookup's drafts
  // verify as a chain (exact either way, the rows of a chain follow the tokens before them)
  std::vector<uint8_t> is_tree(static_cast<size_t>(N), 0);
  std::vector<int> paths(static_cast<size_t>(rows), 0);
  for (int k = 0; k < N; ++k) {
    const Req &r = *active_[dec[static_cast<size_t>(k)]];
    int32_t *t = toks.data() + off[static_cast<size_t>(k)];
    t[0] = r.next;
    for (int j = 1; j < rr[static_cast<size_t>(k)]; ++j) t[j] = j < rv[static_cast<size_t>(k)] ? r.drafts[static_cast<size_t>(j - 1)] : t[0];
    const bool tree = step_trees && rr[static_cast<size_t>(k)] > 1 && !r.constraint && (!r.lk_used || r.burst_tree) &&
                      r.tree.size() >= static_cast<size_t>(rr[static_cast<size_t>(k)]);  // (a prefix of the tree's rows)
    is_tree[static_cast<size_t>(k)] = tree;
    segs.push_back({r.slot, t, rr[static_cast<size_t>(k)], tree ? r.tree.data() : nullptr});
    host |= r.host;
  }
  // XEN_STEP_TIMERS: the step's host timeline (ms), summed per class and printed per kStepTimerSteps steps
  const bool timers = cfg_.step_timers;
  // XEN_VERIFY_FETCH: the verify queues its picks and candidates (the T the code below asks for) behind the
  // step graph, one host wait instead of three
  bool gpu_sample_ok = false;
  if (host && m_.device_sample()) {
    gpu_sample_ok = true;
    for (int k = 0; k < N && gpu_sample_ok; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      if (!r.host) continue;
      if (!r.sampler || r.constraint || r.params.logprobs >= 0 || !r.sampler->gpu_sample_ok())
        gpu_sample_ok = false;
    }
  }
  if (cfg_.verify_fetch) {
    int T = 0;
    if (host && !gpu_sample_ok) {
      std::vector<const Req *> hr;
      for (int k = 0; k < N; ++k) hr.push_back(active_[dec[static_cast<size_t>(k)]].get());
      T = cands_for(hr);
    }
    m_.fetch_after_verify(T);
  }
  const auto t_v0 = timers ? clock::now() : t_step;
  m_.verify(segs);
  const auto t_v1 = timers ? clock::now() : t_step;
  std::vector<int32_t> dev(static_cast<size_t>(rows));
  m_.picks(rows, dev.data());
  const auto t_pk = timers ? clock::now() : t_step;
  // Direct GPU sampling fast path for spec_step (no constraints/logprobs/penalties).
  bool gpu_sampled = false;
  if (gpu_sample_ok) {
    if (true) {
      std::vector<StepModel::GpuSampleReq> greqs(static_cast<size_t>(rows));
      for (auto &g : greqs) g.temperature = 0.0f;
      for (int k = 0; k < N; ++k) {
        const Req &r = *active_[dec[static_cast<size_t>(k)]];
        const int rk = rr[static_cast<size_t>(k)];
        for (int j = 0; j < rk; ++j) {
          const size_t idx = static_cast<size_t>(off[static_cast<size_t>(k)] + j);
          if (idx >= static_cast<size_t>(rows)) continue;
          auto &g = greqs[idx];
          if (!r.host || !r.sampler) {
            g.temperature = 0.0f;
          } else {
            const auto &sp = r.sampler->params();
            g.temperature = sp.temperature;
            g.top_p = sp.top_p;
            g.top_k = sp.top_k;
            g.min_p = sp.min_p;
            uint64_t depth_j = static_cast<uint64_t>(j);
            if (is_tree[static_cast<size_t>(k)]) {
              uint64_t d = 0;
              for (int x = j; x > 0 && d < static_cast<uint64_t>(rk); x = r.tree[static_cast<size_t>(x)]) ++d;
              depth_j = d;
            }
            g.rng_key = r.sampler->key();
            g.rng_pos = r.sampler->n_out() + depth_j;
            g.coupled = r.sampler->coupled();
          }
        }
      }
      gpu_sampled = m_.sample_gpu(rows, greqs.data(), dev.data());
    }
  }
  // when every host request reads only its top_k, each row's candidates (both cards' top T tiles) instead of the
  // whole rows; cn = candidates per row, 0 = full rows in logits_
  int cn = 0;
  if (host && !gpu_sampled) {
    std::vector<const Req *> hr;
    for (int k = 0; k < N; ++k) hr.push_back(active_[dec[static_cast<size_t>(k)]].get());
    if (const int T = cands_for(hr); T > 0) cn = m_.logits_cands(rows, T, cand_ids_, cand_vals_);
    else m_.logits(rows, logits_);
  }
  // device logprobs: every row of a greedy request that wants them (its token there is the pick)
  std::vector<TokenLogprob> dlp;
  bool any_dlp = false;
  {
    std::vector<const Req *> lr(static_cast<size_t>(rows), nullptr);
    for (int k = 0; k < N; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      if (!r.host && r.params.logprobs >= 0)
        for (int j = 0; j < rr[static_cast<size_t>(k)]; ++j) lr[static_cast<size_t>(off[static_cast<size_t>(k)] + j)] = &r, any_dlp = true;
    }
    if (any_dlp) device_lps(lr, dev.data(), dlp);
  }
  const auto t_cd = timers ? clock::now() : t_step;
  const auto V = static_cast<size_t>(m_.vocab());
  // every verify row of a sampled request is prepared at once (its kept set, as if the drafts before it were
  // accepted: the only case in which the chain below reads it) instead of one row after the other; the draws stay
  // in order on its RNG (the same tokens). Constrained requests keep the row-by-row path (their mask follows the
  // grammar state). The token-independent half of a host row's logprobs too.
  std::vector<uint8_t> prepared(static_cast<size_t>(N), 0), lp_ready(static_cast<size_t>(N), 0);
  auto prepare_all = [&] {
    std::vector<std::pair<int, int>> jobs;
    for (int k = 0; k < N; ++k) {
      Req &r = *active_[dec[static_cast<size_t>(k)]];
      prepared[static_cast<size_t>(k)] = lp_ready[static_cast<size_t>(k)] = 0;
      if (!r.host) continue;
      prepared[static_cast<size_t>(k)] = r.sampler && !r.constraint;
      lp_ready[static_cast<size_t>(k)] = r.params.logprobs >= 0;
      if (!prepared[static_cast<size_t>(k)] && !lp_ready[static_cast<size_t>(k)]) continue;
      const int rk = rr[static_cast<size_t>(k)];
      if (r.prep.size() < static_cast<size_t>(rk)) r.prep.resize(static_cast<size_t>(rk));
      if (r.prep_lp.size() < static_cast<size_t>(rk)) r.prep_lp.resize(static_cast<size_t>(rk));
      for (int j = 0; j < rk; ++j) jobs.push_back({k, j});
    }
    parallel(jobs.size(), [&](size_t q) {
      const auto [k, j] = jobs[q];
      Req &r = *active_[dec[static_cast<size_t>(k)]];
      const size_t row_i = static_cast<size_t>(off[static_cast<size_t>(k)]) + static_cast<size_t>(j);
      if (cn > 0) {  // every host request here is a plain top_k sampler (cands_for)
        r.sampler->prepare_cands(cand_ids_.data() + row_i * cn, cand_vals_.data() + row_i * cn, cn, r.prep[static_cast<size_t>(j)]);
        return;
      }
      const float *row = logits_.data() + row_i * V;
      const int32_t *t = toks.data() + off[static_cast<size_t>(k)];
      if (prepared[static_cast<size_t>(k)] && is_tree[static_cast<size_t>(k)]) {  // a tree row follows its path's tokens
        int32_t path[kTreePathMax];
        int d = 0;
        for (int x = j; x > 0 && d < kTreePathMax; x = r.tree[static_cast<size_t>(x)]) path[d++] = t[x];
        std::reverse(path, path + d);
        r.sampler->prepare_row(row, m_.vocab(), path, d, r.prep[static_cast<size_t>(j)]);
      } else if (prepared[static_cast<size_t>(k)]) {
        r.sampler->prepare_row(row, m_.vocab(), t + 1, j, r.prep[static_cast<size_t>(j)]);
      }
      if (lp_ready[static_cast<size_t>(k)]) Sampler::raw_logprob_stats(row, m_.vocab(), r.params.logprobs, r.prep_lp[static_cast<size_t>(j)]);
    });
  };
  if (host && !gpu_sampled && (rows > N || cn > 0)) prepare_all();
  if (cn > 0) {  // a kept set left empty (every candidate -inf) is decided on the full row: fetch it and prepare again
    bool empty = false;
    for (int k = 0; k < N && !empty; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      for (int j = 0; r.host && j < rr[static_cast<size_t>(k)]; ++j) empty |= r.prep[static_cast<size_t>(j)].idx.empty() && r.prep[static_cast<size_t>(j)].pick < 0;
    }
    if (empty) {
      cn = 0;
      m_.logits(rows, logits_);
      if (rows > N) prepare_all();
      else std::fill(prepared.begin(), prepared.end(), 0);
    }
  }
  std::vector<int32_t> next(static_cast<size_t>(rows));
  std::vector<StepModel::SpecAccept> acc(static_cast<size_t>(N));
  std::vector<Finish> fin(static_cast<size_t>(N), Finish::none);
  std::vector<bool> cut(static_cast<size_t>(N), false);  // this segment's walk ended on a thinking close, not on a stop
  std::vector<Event> evs(static_cast<size_t>(N));
  // this step's per-request inter-token gaps: each sampling worker writes only its own slot (emit(..., &itl_s[k])),
  // and the engine thread merges them into itl_add_ once parallel(...) is back. Allocated here, so the loop itself
  // allocates nothing and takes no lock. -1.0 = this request had no gap this step.
  std::vector<double> itl_s(static_cast<size_t>(N), -1.0);
  // a candidate row's logprobs, scored once its token is drawn: (event index, row, token)
  struct LpLater {
    size_t at;
    size_t row;
    int32_t tok;
  };
  std::vector<std::vector<LpLater>> lp_later(static_cast<size_t>(N));
  // the requests' rows: independent of each other (own sampler / constraint), so in parallel
  parallel(static_cast<size_t>(N), [&](size_t k) {
    Req &r = *active_[dec[k]];
    const int rk = rr[k];
    const int32_t *t = toks.data() + off[k];
    int32_t *nx = next.data() + off[k];
    Event &e = evs[k];
    e.id = r.id;
    int keep = 0;
    Finish f = Finish::none;
    if (is_tree[k]) {  // from the root, the child whose token is the row's pick (greedy: the device picks)
      const int *par = r.tree.data();
      int *path = paths.data() + off[k];
      for (int j = 0;;) {
        const size_t row_i = static_cast<size_t>(off[k]) + static_cast<size_t>(j);
        int32_t tok = dev[row_i];
        if (r.sampler && !gpu_sampled) {  // the sampler's draw at this row (prepared along the row's path)
          const float *srow = r.host && cn == 0 ? logits_.data() + row_i * V : nullptr;
          tok = prepared[k] ? r.sampler->speculate_row(r.prep[static_cast<size_t>(j)], srow, m_.vocab(), -1) : r.sampler->speculate(srow, m_.vocab(), -1);
        }
        const bool forced = think_pending(r);  // an armed thinking close takes this row
        tok = think_take(r, tok);
        TokenLogprob lp;
        if (!forced && r.params.logprobs >= 0) {  // a greedy request's logprobs: the device's, or the host's from the row (as a chain's)
          const float *row = r.host && cn == 0 ? logits_.data() + row_i * V : nullptr;
          if (r.host && cn > 0) lp_later[k].push_back({e.logprobs.size(), row_i, tok});
          else if (r.host && lp_ready[k]) Sampler::raw_logprobs_from(row, m_.vocab(), tok, r.prep_lp[static_cast<size_t>(j)], lp);
          else if (r.host) Sampler::raw_logprobs(row, m_.vocab(), tok, r.params.logprobs, lp);
          else lp = dlp[row_i];
        }
        path[keep] = j;
        nx[keep++] = tok;
        r.pos += 1;
        f = emit(r, tok, r.params.logprobs >= 0 ? &lp : nullptr, e, forced, &itl_s[k]);
        if (f == Finish::none && think_due(r)) {  // the reasoning budget is out: close the block and stop walking
          think_cut(r);
          cut[static_cast<size_t>(k)] = true;
          break;
        }
        int c = -1;
        for (int x = j + 1; x < rk && c < 0; ++x)
          if (par[x] == j && t[x] == tok) c = x;
        if (f != Finish::none || c < 0) break;
        j = c;
      }
      fin[k] = f;
      acc[k].n = keep;
      acc[k].next = nx;
      acc[k].path = path;
      return;
    }
    for (int j = 0; j < rk; ++j) {
      // row j's distribution gives the token after t[j]; the draft there is t[j + 1]
      const size_t row_i = static_cast<size_t>(off[k]) + static_cast<size_t>(j);
      const float *row = r.host && cn == 0 ? logits_.data() + row_i * V : nullptr;  // candidates = prepared rows
      const int32_t draft = j + 1 < rk ? t[j + 1] : -1;
      int32_t tok = dev[row_i];
      if (r.sampler && !gpu_sampled)
        tok = prepared[k] ? r.sampler->speculate_row(r.prep[static_cast<size_t>(j)], row, m_.vocab(), draft)
                          : r.sampler->speculate(row, m_.vocab(), draft, r.constraint ? r.constraint->allowed() : nullptr);
      const bool forced = think_pending(r);  // an armed thinking close takes this row
      tok = think_take(r, tok);
      TokenLogprob lp;
      if (!forced && r.params.logprobs >= 0 && r.host && cn > 0) {
        lp_later[k].push_back({e.logprobs.size(), row_i, tok});  // from the model's records after the walk
      } else if (!forced && r.params.logprobs >= 0) {
        if (r.host && lp_ready[k]) Sampler::raw_logprobs_from(row, m_.vocab(), tok, r.prep_lp[static_cast<size_t>(j)], lp);
        else if (r.host) Sampler::raw_logprobs(row, m_.vocab(), tok, r.params.logprobs, lp);
        else lp = dlp[row_i];
      }
      nx[keep++] = tok;
      r.pos += 1;
      f = emit(r, tok, r.params.logprobs >= 0 ? &lp : nullptr, e, forced, &itl_s[k]);
      if (f == Finish::none && think_due(r)) {  // the reasoning budget is out: close the block and stop walking
        think_cut(r);
        cut[static_cast<size_t>(k)] = true;
        break;
      }
      if (f != Finish::none || tok != draft) break;  // finished, or the draft was not this token
    }
    fin[k] = f;
    acc[k].n = keep;
    acc[k].next = nx;
  });
  // engine thread: merge the workers' gaps now that every one of them has returned
  for (double dt : itl_s)
    if (dt >= 0.0) itl_add_.observe(dt);
  if (std::any_of(lp_later.begin(), lp_later.end(), [](const auto &v) { return !v.empty(); })) {
    std::vector<const Req *> lr(static_cast<size_t>(rows), nullptr);
    std::vector<int32_t> lt(static_cast<size_t>(rows), -1);
    for (int k = 0; k < N; ++k)
      for (const LpLater &x : lp_later[static_cast<size_t>(k)]) lr[x.row] = active_[dec[static_cast<size_t>(k)]].get(), lt[x.row] = x.tok;
    std::vector<TokenLogprob> lps;
    device_lps(lr, lt.data(), lps);
    for (int k = 0; k < N; ++k)
      for (const LpLater &x : lp_later[static_cast<size_t>(k)]) evs[static_cast<size_t>(k)].logprobs[x.at] = std::move(lps[x.row]);
  }
  const auto t_smp = timers ? clock::now() : t_step;
  // the drafts a segment's rows confirmed (a chain: the leading drafts equal to the tokens emitted at their rows;
  // a tree: the walked rows past the root)
  auto confirmed = [&](int k) {
    const auto &a = acc[static_cast<size_t>(k)];
    if (is_tree[static_cast<size_t>(k)]) return a.n - 1;
    const int rk = rr[static_cast<size_t>(k)];
    const int32_t *t = toks.data() + off[static_cast<size_t>(k)];
    int accepted = 0;
    while (accepted < a.n && accepted + 1 < rk && a.next[accepted] == t[accepted + 1]) ++accepted;
    return accepted;
  };
  std::vector<size_t> going_i;
  for (int k = 0; k < N; ++k)
    if (fin[static_cast<size_t>(k)] == Finish::none) going_i.push_back(dec[static_cast<size_t>(k)]);
  const int going = static_cast<int>(going_i.size());
  // the acceptance of this step first (it informs the depth of the next)
  int wide_acc = -1;  // the lone going request's accepted drafts this step
  for (int k = 0; k < N; ++k) {
    const int rk = rv[static_cast<size_t>(k)];  // the rows of its drafts (padded rows are not the drafter's)
    if (rk < 2) continue;
    auto &a = acc[static_cast<size_t>(k)];
    if (fin[static_cast<size_t>(k)] != Finish::none) continue;  // a stop cuts the row walk short: not an acceptance
    if (cut[static_cast<size_t>(k)]) continue;  // neither is a thinking close: its walk ends on the engine's token
    (void)a;
    const int accepted = confirmed(k);
    if (!active_[dec[static_cast<size_t>(k)]]->lk_used) wide_acc = std::min(accepted, rk - 1);
    Req &r = *active_[dec[static_cast<size_t>(k)]];
    if (r.lk_used) continue;  // the lookup's drafts: the drafter's acceptance is not observed
    depth_observe(r, rk - 1, std::min(accepted, rk - 1));
    if (cfg_.conf_rows) conf_observe(r, rk - 1, std::min(accepted, rk - 1));
    if (!cfg_.copy_lookup && cfg_.lookup > 0) r.df_yield += (static_cast<float>(std::min(accepted, rk - 1) + 1) - r.df_yield) * kLkAlpha;
  }
  // one depth for all (pick_depth); where that is no drafts and the model takes unequal segments, each going
  // request its own depth (pick_layout: some draft, the rest run one row)
  std::vector<int> req_depth;
  int depth = going > 0 ? pick_depth(going_i, m_.draft_depth(going)) : 0;
  // wide confidence layouts (StepModel::conf_draft_depth, XEN_CONF_ROWS_WIDE): every going request drafts the model's
  // conf depth, whatever pick_depth chose, and the next step gives its rows to the likeliest drafts (conf_layout)
  const int conf_d = uneq && cfg_.conf_rows && going > 0 ? m_.conf_draft_depth(going) : 0;
  if (conf_d > 0) depth = conf_d;
  // one going request that accepted wide_from() or more drafts drafts the wide block next
  if (going == 1 && depth > 0 && m_.wide_from() > 0 && m_.wide_depth() > depth && wide_acc >= m_.wide_from()) depth = m_.wide_depth();
  explore_now_ = false;
  lay_steady_ = true;  // every request drafting after this step drafted after the last one too
  if (uneq && going > 0 && depth == 0) {
    req_depth = pick_layout(going_i);
    for (size_t j = 0; j < going_i.size(); ++j) {
      Req &r = *active_[going_i[j]];
      lay_steady_ &= req_depth[j] == 0 || r.lay_draft;
      if (!explore_now_) r.lay_draft = req_depth[j] > 0;
    }
  } else if (uneq) {
    req_depth.assign(static_cast<size_t>(going), depth);
    // where that depth leaves rows free, some requests draft deeper (two classes)
    if (depth > 0 && going > 1 && m_.unequal_classes() && conf_d == 0) pick_deep(going_i, depth, req_depth);
  }
  if (uneq) depth = 0;  // the per-request depths rule (req_depth)
  // lookup drafting (BatchConfig::lookup): this step's proposals scored, the next ones made; the lookup drafts the next
  // step when it leads for every going request (one drafter per step: a verify's segments have the same rows; with
  // unequal segments at the largest picked depth, for all)
  int lk_depth = std::min(depth, kDepthMax);
  for (int d : req_depth) lk_depth = std::max(lk_depth, std::min(d, kDepthMax));
  // Deep lookup (XEN_LOOKUP_DEEP=1; B-Line: default OFF, upstream's is on): a copying request's lookup proposes as many tokens as
  // one sequence's segment can carry (up to kDepthMax and the model's segment rows), not only the drafter's depth for this many
  // sequences: a copy is right far more often than a draft, so at 2-4 streams it can fill segments the drafter's depth table
  // keeps short. The proposals are still scored against the tokens that came (lk_yield) and the step's layout still fits the rows.
  static const bool lk_deep = [] { const char *e = std::getenv("XEN_LOOKUP_DEEP"); return e && e[0] == '1'; }();
  bool lk_step = false;
  std::vector<std::vector<int32_t>> lk_props(static_cast<size_t>(N));
  std::vector<int32_t> cp_srcs(static_cast<size_t>(N), -1);
  std::vector<uint8_t> lk_slot_hit(static_cast<size_t>(N), 0);
  std::vector<std::vector<int>> lk_trees(static_cast<size_t>(N));
  if (cfg_.burst_edit) {
    // Per-slot heterogeneous BurstEdit M=32 + Edit-Bridge + 16-node suffix tree dispatch:
    // each slot independently fires suffix drafting if it hits, while non-hitting slots keep neural drafting!
    for (int k = 0; k < N; ++k) {
      Req &r = *active_[dec[static_cast<size_t>(k)]];
      if (!r.burst_drafter) continue;
      if (fin[static_cast<size_t>(k)] != Finish::none || cut[static_cast<size_t>(k)]) continue;
      const int rk = rv[static_cast<size_t>(k)];
      if (r.lk_used && rk >= 2) {
        const int acc_got = std::min(confirmed(k), rk - 1);
        r.burst_drafter->on_step_result(/*was_burst=*/true, acc_got, acc[static_cast<size_t>(k)].n, r.burst_src);
      } else {
        r.burst_drafter->on_step_result(/*was_burst=*/false, 0, acc[static_cast<size_t>(k)].n, -1);
      }
    }
    for (int k = 0; k < N; ++k) {
      Req &r = *active_[dec[static_cast<size_t>(k)]];
      if (!r.burst_drafter || fin[static_cast<size_t>(k)] != Finish::none) continue;
      if (think_pending(r) || r.think_forced_tail) continue;
      int target_k = 0;
      if (going == 1) {
        const int lmax = m_.lookup_seg_rows_max();
        const int model_cap = lmax > 1 ? lmax - 1 : std::max({lk_depth, m_.seg_rows_max() - 1});
        target_k = std::min(model_cap, 31);  // M=32 exact Xe2 XMX tile alignment!
      } else {
        target_k = std::max(0, std::min({m_.step_rows_at(going) / going - 1, m_.seg_rows_max() - 1, 15}));
      }
      const int64_t rem_cap = std::max<int64_t>(0, m_.capacity() - r.pos - 1);
      const int64_t rem_tok = r.params.max_tokens > 0
                                  ? std::max<int64_t>(0, static_cast<int64_t>(r.params.max_tokens) - r.generated - 1)
                                  : rem_cap;
      target_k = static_cast<int>(std::min<int64_t>(target_k, std::min(rem_cap, rem_tok)));
      if (target_k < 1) continue;
      const int tree_rows = std::min(target_k + 1, 16);
      const bool allow_tree = (going == 1) && !r.constraint && m_.verifies_trees(std::span<const int>(&r.slot, 1), std::span<const int>(&tree_rows, 1));
      auto prop = r.burst_drafter->propose(target_k, allow_tree);
      if (prop.kind != SuffixDrafterV5::Kind::none && !prop.drafts.empty()) {
        lk_slot_hit[static_cast<size_t>(k)] = 1;
        lk_props[static_cast<size_t>(k)] = std::move(prop.drafts);
        cp_srcs[static_cast<size_t>(k)] = prop.src_pos;
        if (prop.kind == SuffixDrafterV5::Kind::suffix_tree && !prop.parents.empty()) {
          lk_trees[static_cast<size_t>(k)].assign(prop.parents.begin(), prop.parents.end());
        }
      }
    }
  } else if (cfg_.copy_lookup) {
    static const int cp_min_cold = [] {
      const char *e = std::getenv("XEN_MUSE_COPY_MIN_MATCH");
      if (!e || !*e) return 8;
      return std::clamp(std::atoi(e), 4, 16);
    }();
    for (int k = 0; k < N; ++k) {
      Req &r = *active_[dec[static_cast<size_t>(k)]];
      if (fin[static_cast<size_t>(k)] != Finish::none || cut[static_cast<size_t>(k)]) continue;
      const int rk = rv[static_cast<size_t>(k)];
      if (r.lk_used && rk >= 2) {
        const int acc_got = std::min(confirmed(k), rk - 1);
        r.cp_last_acc = acc_got;
        if (acc_got >= 5) {
          r.cp_streak = std::min(r.cp_streak + 1, 16);
          r.cp_cool = 0;
          // acc[k].n is the exact count of newly emitted tokens pushed to r.lk_hist this step (each emit() increments keep)
          const int64_t nxt_src = static_cast<int64_t>(r.cp_src) + acc[static_cast<size_t>(k)].n;
          if (r.cp_src >= 4 && nxt_src < static_cast<int64_t>(r.lk_hist.size())) r.cp_src = static_cast<int32_t>(nxt_src);
          else r.cp_src = -1;
        } else {
          r.cp_streak = 0;
          r.cp_src = -1;
          r.cp_cool = 2;
        }
      } else {
        if (r.cp_cool > 0) --r.cp_cool;
        r.cp_streak = 0;
        r.cp_src = -1;
      }
    }
    lk_step = (going > 0);
    for (int k = 0; k < N; ++k) {
      Req &r = *active_[dec[static_cast<size_t>(k)]];
      if (fin[static_cast<size_t>(k)] != Finish::none) continue;
      if (think_pending(r) || r.think_forced_tail) {
        lk_step = false;
        continue;
      }
      int target_k = 0;
      if (going == 1) {
        const int lmax = m_.lookup_seg_rows_max();
        const int model_cap = lmax > 1 ? lmax - 1 : std::max({lk_depth, m_.seg_rows_max() - 1});
        // Smooth 4-tier ramp: cold hit stays on recorded 16-row SYCL graph (zero GSM8K/chat penalty),
        // then ramps 15 -> 31 -> 63 -> model_cap (95) only as sustained copy acceptance proves the span length.
        if (r.cp_streak >= 3 && r.cp_last_acc >= 54) target_k = model_cap;
        else if (r.cp_streak >= 2 && r.cp_last_acc >= 26) target_k = std::min(model_cap, 63);
        else if (r.cp_streak >= 1 && r.cp_last_acc >= 12) target_k = std::min(model_cap, 31);
        else target_k = std::min(model_cap, 15);
      } else {
        target_k = std::max(0, std::min({lk_depth, m_.step_rows_at(going) / going - 1, m_.seg_rows_max() - 1}));
      }
      const int64_t rem_cap = std::max<int64_t>(0, m_.capacity() - r.pos - 1);
      const int64_t rem_tok = r.params.max_tokens > 0
                                  ? std::max<int64_t>(0, static_cast<int64_t>(r.params.max_tokens) - r.generated - 1)
                                  : rem_cap;
      const int64_t rem = std::min(rem_cap, rem_tok);
      target_k = static_cast<int>(std::min<int64_t>(target_k, rem));
      if (target_k < 1) {
        lk_step = false;
        continue;
      }
      int ml = 0;
      int32_t src_pos = -1;
      lk_props[static_cast<size_t>(k)] = cp_propose(r, target_k, ml, src_pos);
      const int min_span = static_cast<int>(std::min<int64_t>(6, rem));
      const int need_ml = r.cp_streak > 0 ? 4 : (r.cp_cool > 0 ? 10 : cp_min_cold);
      const bool ok = !lk_props[static_cast<size_t>(k)].empty() &&
                      static_cast<int>(lk_props[static_cast<size_t>(k)].size()) >= min_span && ml >= need_ml;
      if (ok) cp_srcs[static_cast<size_t>(k)] = src_pos;
      lk_step = lk_step && ok;
    }
  } else {
    if (lk_deep && cfg_.lookup > 0 && going > 0)
      lk_depth = std::max(lk_depth, std::min({kDepthMax, m_.step_rows_at(going) - 1, m_.seg_rows_max() - 1}));
    lk_step = cfg_.lookup > 0 && lk_depth > 0 && going > 0;
    if (cfg_.lookup > 0)
      for (int k = 0; k < N; ++k) {
        Req &r = *active_[dec[static_cast<size_t>(k)]];
        if (fin[static_cast<size_t>(k)] != Finish::none) continue;
        lk_score(r);
        if (lk_depth > 0) lk_props[static_cast<size_t>(k)] = lk_propose(r, lk_depth);
        lk_step = lk_step && !lk_props[static_cast<size_t>(k)].empty() && r.lk_yield > r.df_yield;
      }
  }
  size_t gi = 0;  // the going requests in order (req_depth)
  for (int k = 0; k < N; ++k) {
    auto &a = acc[static_cast<size_t>(k)];
    const bool goes = fin[static_cast<size_t>(k)] == Finish::none;
    // a request with a thinking close queued drafts nothing: its next rows carry the engine's tokens
    // (also none when the step's last token was the close's own: the drafts were made from the model's pick, which the close replaced)
    const bool slot_lk = cfg_.burst_edit ? (lk_slot_hit[static_cast<size_t>(k)] != 0) : lk_step;
    a.depth = goes && !slot_lk && !think_pending(*active_[dec[static_cast<size_t>(k)]]) && !active_[dec[static_cast<size_t>(k)]]->think_forced_tail
                  ? (uneq ? req_depth[gi] : depth)
                  : 0;
    gi += goes;
    gen_add += static_cast<uint64_t>(a.n);
    const int rk = rv[static_cast<size_t>(k)];
    if (rk > 1) {
      const int accepted = confirmed(k);  // drafts equal to the token emitted at their row
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.spec_drafts++;
      stats_.spec_draft_tokens += static_cast<uint64_t>(rk - 1);
      const int got = std::min(accepted, rk - 1);
      stats_.spec_accepted_tokens += static_cast<uint64_t>(got);
      for (int j = 0; j < got && j < Stats::kSpecPositions; ++j) stats_.spec_accepted_at[j]++;
    }
  }
  for (int k = 0; k < N; ++k) {  // coupled drafts for sampled requests (argmax for the rest)
    const Req &r = *active_[dec[static_cast<size_t>(k)]];
    const auto dn = r.sampler ? r.sampler->draft_noise() : Sampler::DraftNoise{};
    m_.draft_sampling(r.slot, dn.key, dn.pos, dn.inv_t);
  }
  {  // the going requests' tokens go to the client here, before the drafter pass below
    std::vector<Event> now;
    for (int k = 0; k < N; ++k)
      if (fin[static_cast<size_t>(k)] == Finish::none) now.push_back(std::move(evs[static_cast<size_t>(k)]));
    publish_early(now);
  }
  const auto t_acc0 = clock::now();
  auto drafts = m_.accept(acc);
  const auto t_acc1 = clock::now();
  bool drafts_after = false;  // the accept ran a drafting pass
  for (const auto &a : acc) drafts_after |= a.depth > 0;
  for (int k = 0; k < N; ++k) {
    const size_t i = dec[static_cast<size_t>(k)];
    Req &r = *active_[i];
    const int rk = rv[static_cast<size_t>(k)];
    if (rk > 1 && r.lk_used) {  // the step's drafts were the lookup's: its accepted tokens
      const int accepted = confirmed(k);
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.lookup_steps++;
      stats_.lookup_accepted_tokens += static_cast<uint64_t>(std::min(accepted, rk - 1));
    }
    const bool slot_lk_hit = cfg_.burst_edit ? (lk_slot_hit[static_cast<size_t>(k)] != 0) : lk_step;
    r.lk_used = slot_lk_hit && fin[static_cast<size_t>(k)] == Finish::none;
    r.burst_tree = false;
    if (r.lk_used) {
      r.drafts = std::move(lk_props[static_cast<size_t>(k)]);
      if (cfg_.burst_edit) {
        r.burst_src = cp_srcs[static_cast<size_t>(k)];
        r.burst_tree = !lk_trees[static_cast<size_t>(k)].empty();
      } else if (cfg_.copy_lookup) {
        r.cp_src = cp_srcs[static_cast<size_t>(k)];
      }
    } else {
      r.drafts = k < static_cast<int>(drafts.size()) ? std::move(drafts[static_cast<size_t>(k)]) : std::vector<int32_t>{};
      if (cfg_.burst_edit) r.burst_src = -1;
      if (cfg_.copy_lookup) r.cp_src = -1;
    }
    r.tree = r.lk_used ? (r.burst_tree ? std::move(lk_trees[static_cast<size_t>(k)]) : std::vector<int>{}) : m_.draft_parents(r.slot);
    if (think_pending(r)) {  // the close is queued: nothing drafts until it is out (think_cut already dropped them)
      r.drafts.clear();
      r.tree.clear();
      r.lk_used = false;
      r.cp_src = -1;
    }
    r.conf = cfg_.conf_rows && !r.lk_used && r.tree.empty() && !r.drafts.empty() ? m_.draft_probs(r.slot) : std::vector<float>{};
    if (fin[static_cast<size_t>(k)] != Finish::none) {  // a finishing event at the iteration's end (the going ones went above)
      Event &e = evs[static_cast<size_t>(k)];
      e.finish = fin[static_cast<size_t>(k)];
      events_.push_back(std::move(e));
      done.push_back({i, fin[static_cast<size_t>(k)]});
    }
  }
  const bool recorded = m_.step_recorded();  // a step that recorded a graph is not timed
  if (uneq && N <= kSeqMax && rows <= kHetRows && !recorded) {  // the verify per (sequences, rows), the accept per drafts after
    const double pass = std::chrono::duration<double, std::milli>(t_acc1 - t_acc0).count();
    const double ver = std::chrono::duration<double, std::milli>(clock::now() - t_step).count() - pass;
    auto ema = [](double ms, double &e, int &n) {
      if (n < 0) {
        ++n;
      } else if (n == 0 || ms < 3 * e) {
        e = n == 0 ? ms : e + (ms - e) * (n < 8 ? 1.0 / (n + 1) : 0.125);
        ++n;
      }
    };
    ema(ver, ver_ms_[N][rows], ver_n_[N][rows]);
    // a drafting pass is timed only when its requests drafted the last step too: one that starts drafting also reads
    // the context rows deferred while it ran plain, once per stint.
    // The accept per deepest draft after it (pick_deep's cost) is timed on steps whose requests all drafted before
    // and after (no deferred rows to catch up in the pass); a step of two classes stays out of pick_layout's average
    int dmax = 0, dmin = kDepthMax + 1;
    bool all = true;
    for (int k = 0; k < N; ++k) {
      const int dk = acc[static_cast<size_t>(k)].depth;
      dmax = std::max(dmax, dk), all &= dk > 0 && rv[static_cast<size_t>(k)] > 1;
      if (dk > 0) dmin = std::min(dmin, dk);
    }
    if (!explore_now_ && (!drafts_after || lay_steady_) && dmax <= dmin) ema(pass, pass_ms_[N][drafts_after], pass_n_[N][drafts_after]);
    if (all && dmax <= kDepthMax) ema(pass, deep_ms_[N][dmax], deep_n_[N][dmax]);
  }
  if (rows == N * sr && N <= kSeqMax && sr <= kDepthMax + 1 && !recorded) {  // this shape's step time (verify, rows, pass 1, chains)
    // The first steps of a shape record its graphs: kWarmSteps are not timed, and a step over 3x the
    // average (a recording on a new segment layout, a page fault) is dropped.
    const double ms = std::chrono::duration<double, std::milli>(clock::now() - t_step).count();
    double &e = spec_ms_[N][sr];
    int &n = step_n_[N][sr];
    if (n < 0) {
      ++n;
    } else if (n == 0 || ms < 3 * e) {
      e = n == 0 ? ms : e + (ms - e) * (n < 8 ? 1.0 / (n + 1) : 0.125);
      ++n;
    }
  }
  ++spec_steps_;
  if (timers) {
    const auto t_end = clock::now();
    auto ms = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    StepTimerSums one;
    one.steps = 1;
    // the loop's own work between two speculative steps (a prefill call in between counts too: steps after a gap over
    // 50 ms are left out of the gap)
    const double g = st_prev_end_ == clock::time_point{} ? -1.0 : ms(st_prev_end_, t_step);
    one.gap = g >= 0 && g < 50.0 ? g : 0.0;
    one.layout = ms(t_step, t_v0);
    one.verify = ms(t_v0, t_v1);
    one.picks = ms(t_v1, t_pk);
    one.cands = ms(t_pk, t_cd);
    one.sample = ms(t_cd, t_smp);
    one.publish = ms(t_smp, t_acc0);
    one.accept = ms(t_acc0, t_acc1);
    one.tail = ms(t_acc1, t_end);
    one.total = ms(t_step, t_end) + one.gap;
    one.rows = rows;
    const StepModel::HostTimes h = m_.host_times();
    if (h.ok) {
      one.v_prep = h.verify_prep, one.v_submit = h.verify_submit, one.v_ple = h.verify_ple, one.v_wait = h.verify_wait;
      one.pass = h.pass, one.pass_wait = h.pass_wait;
    }
    if (!recorded) step_timers_add(N == 1 ? 0 : 1, one);  // a step that recorded a graph is not timed
    st_prev_end_ = t_end;
  }
}

void BatchEngine::step_timers_add(int cls, const StepTimerSums &one) {
  StepTimerSums &a = st_sum_[cls];
  a.steps += one.steps;
  a.gap += one.gap, a.layout += one.layout, a.verify += one.verify, a.picks += one.picks, a.cands += one.cands, a.sample += one.sample;
  a.publish += one.publish, a.accept += one.accept, a.tail += one.tail, a.total += one.total, a.rows += one.rows;
  a.v_prep += one.v_prep, a.v_submit += one.v_submit, a.v_ple += one.v_ple, a.v_wait += one.v_wait, a.pass += one.pass, a.pass_wait += one.pass_wait;
  if (a.steps < kStepTimerSteps) return;
  const double n = a.steps;
  // host = the step's wall time minus the two waits for the cards (the verify's after its PLE rows, the pass's)
  const double host = (a.total - a.v_wait - a.pass_wait) / n;
  std::fprintf(stderr,
               "step timers (XEN_STEP_TIMERS, %s, %d steps, %.1f rows, ms per step): total %.3f = between steps %.3f + layout %.3f + verify %.3f (prep %.3f, "
               "submit %.3f, PLE %.3f, wait %.3f) + picks %.3f + cands %.3f + sample %.3f + publish %.3f + accept %.3f (pass %.3f, of it waiting %.3f) + "
               "tail %.3f; host (total - the two waits) %.3f\n",
               cls == 0 ? "1 sequence" : "2+ sequences", a.steps, a.rows / n, a.total / n, a.gap / n, a.layout / n, a.verify / n, a.v_prep / n, a.v_submit / n,
               a.v_ple / n, a.v_wait / n, a.picks / n, a.cands / n, a.sample / n, a.publish / n, a.accept / n, a.pass / n, a.pass_wait / n, a.tail / n, host);
  a = StepTimerSums{};
}

// Position j's acceptance given j - 1 accepted, per request (recent steps) and over every request
// (the prior of a request's unseen positions).
void BatchEngine::depth_observe(Req &r, int drafted, int accepted) {
  // Running means that start from a prior worth kPriorN observations (the engine's mean for a request, 0.6 for the
  // engine), then follow the last ~20 (requests) / ~50 (engine) observations: one early rejection must not zero a
  // position (a request at depth 0 sees its positions only on the exploring steps).
  constexpr float kPriorN = 4.f;
  for (int j = 0; j < drafted && j <= accepted && j < kDepthMax; ++j) {
    const float x = j < accepted ? 1.f : 0.f;
    float &g = glob_p_[j], &p = r.acc_p[j];
    if (g < 0) g = 0.6f;
    if (p < 0) p = g, r.acc_n[j] = 0;
    const float a = std::max(0.05f, 1.f / (kPriorN + static_cast<float>(++r.acc_n[j])));
    p += (x - p) * a;
    g += (x - g) * 0.02f;
  }
}

// Lookup drafting (BatchConfig::lookup). A window = the `lookup` tokens ending at a position; lk_idx maps its hash to the
// position after its latest occurrence whose next token is known (windows ending at the last token wait for it), so the
// last window's entry is always an earlier occurrence. Hash collisions only cost a wrong proposal (drafts are verified).
namespace {
uint64_t lk_hash(const int32_t *t, int n) {
  uint64_t h = 0x9e3779b97f4a7c15ull;
  for (int i = 0; i < n; ++i) h = (h ^ static_cast<uint32_t>(t[i])) * 0x100000001b3ull + (h >> 29);
  return h;
}
}  // namespace

void BatchEngine::lk_index(Req &r) {
  const size_t n = static_cast<size_t>(cfg_.lookup), L = r.lk_hist.size();
  if (r.lk_indexed < n) r.lk_indexed = n;
  for (; r.lk_indexed < L; ++r.lk_indexed)  // the window ending at lk_indexed - 1, followed by lk_hist[lk_indexed]
    r.lk_idx[lk_hash(r.lk_hist.data() + r.lk_indexed - n, static_cast<int>(n))] = static_cast<int32_t>(r.lk_indexed);
}

// A proposal made at position p yields 1 + its tokens equal to the ones that came at p, p + 1, ... (what a step it drafted
// keeps); scored once the tokens decide it, also when the drafter drafted that step.
void BatchEngine::lk_score(Req &r) {
  const size_t L = r.lk_hist.size();
  while (!r.lk_pend.empty()) {
    const auto &[p, prop] = r.lk_pend.front();
    size_t a = 0;
    while (a < prop.size() && p + a < L && prop[a] == r.lk_hist[p + a]) ++a;
    if (a < prop.size() && p + a >= L) break;  // undecided: the tokens after p are not all there yet
    r.lk_yield += (static_cast<float>(a + 1) - r.lk_yield) * kLkAlpha;
    r.lk_pend.pop_front();
  }
}

std::vector<int32_t> BatchEngine::lk_propose(Req &r, int k) {
  const size_t n = static_cast<size_t>(cfg_.lookup), L = r.lk_hist.size();
  std::vector<int32_t> prop;
  if (L <= n || k <= 0) return prop;
  lk_index(r);
  const auto it = r.lk_idx.find(lk_hash(r.lk_hist.data() + L - n, static_cast<int>(n)));
  if (it == r.lk_idx.end()) return prop;
  const size_t j = static_cast<size_t>(it->second);
  if (j < n || !std::equal(r.lk_hist.begin() + static_cast<std::ptrdiff_t>(j - n), r.lk_hist.begin() + static_cast<std::ptrdiff_t>(j),
                           r.lk_hist.begin() + static_cast<std::ptrdiff_t>(L - n)))
    return prop;  // a hash collision
  const int64_t V = m_.vocab();
  for (size_t q = j; q < L && prop.size() < static_cast<size_t>(k); ++q) {
    if (r.lk_hist[q] < 0 || r.lk_hist[q] >= V) break;
    prop.push_back(r.lk_hist[q]);
  }
  if (r.lk_pend.size() < 64) r.lk_pend.emplace_back(L, prop);
  return prop;
}

namespace {
uint64_t cp_hash4(const int32_t *t) {
  uint64_t h = 0x9e3779b97f4a7c15ull;
  for (int i = 0; i < 4; ++i) h = (h ^ static_cast<uint32_t>(t[i])) * 0x100000001b3ull + (h >> 29);
  h ^= h >> 33;
  return h;
}
}  // namespace

void BatchEngine::cp_index(Req &r) {
  const size_t L = r.lk_hist.size();
  if (L <= 4) return;
  if (r.cp_tab.empty()) {
    size_t sz = 4096;
    while (sz < 65536 && sz < L * 2) sz <<= 1;
    r.cp_tab.assign(sz, Req::CopySlot{});
    r.cp_indexed = 4;
  }
  const size_t mask = r.cp_tab.size() - 1;
  const int32_t *h = r.lk_hist.data();
  for (; r.cp_indexed < L; ++r.cp_indexed) {
    const uint64_t hv = cp_hash4(h + r.cp_indexed - 4);
    const uint32_t tag = static_cast<uint32_t>(hv >> 32) | 1u;
    auto &b = r.cp_tab[static_cast<size_t>(hv) & mask];
    if (b.tag != tag) {
      b.tag = tag;
      b.pos[0] = static_cast<int32_t>(r.cp_indexed);
      b.n = 1;
      b.next = 1;
    } else {
      b.pos[b.next & 3u] = static_cast<int32_t>(r.cp_indexed);
      b.next = static_cast<uint8_t>((b.next + 1u) & 3u);
      if (b.n < 4) ++b.n;
    }
  }
}

std::vector<int32_t> BatchEngine::cp_propose(Req &r, int max_k, int &match_len, int32_t &src_pos) {
  match_len = 0;
  src_pos = -1;
  std::vector<int32_t> prop;
  const size_t L = r.lk_hist.size();
  if (L <= 4 || max_k <= 0) return prop;
  cp_index(r);
  if (r.cp_tab.empty()) return prop;
  const int32_t *h = r.lk_hist.data();
  const size_t mask = r.cp_tab.size() - 1;
  const uint64_t hv = cp_hash4(h + L - 4);
  const uint32_t tag = static_cast<uint32_t>(hv >> 32) | 1u;
  int32_t cands[5];
  int nc = 0;
  if (r.cp_src >= 4 && static_cast<size_t>(r.cp_src) < L) cands[nc++] = r.cp_src;
  const auto &b = r.cp_tab[static_cast<size_t>(hv) & mask];
  if (b.tag == tag) {
    for (uint8_t i = 0; i < b.n; ++i) cands[nc++] = b.pos[i];
  }
  int32_t best_j = -1;
  int best_ml = 0;
  bool best_cur = false;
  for (int ci = 0; ci < nc; ++ci) {
    const int32_t j = cands[ci];
    if (j < 4 || static_cast<size_t>(j) >= L) continue;
    if (h[j - 1] != h[L - 1] || h[j - 2] != h[L - 2] || h[j - 3] != h[L - 3] || h[j - 4] != h[L - 4]) continue;
    int ml = 4;
    const int ml_cap = static_cast<int>(std::min<size_t>(32, std::min<size_t>(static_cast<size_t>(j), L)));
    while (ml < ml_cap && h[j - 1 - ml] == h[L - 1 - ml]) ++ml;
    const bool is_cur = (r.cp_src >= 4 && j == r.cp_src);
    if (ml > best_ml || (ml == best_ml && is_cur && !best_cur) || (ml == best_ml && is_cur == best_cur && j > best_j)) {
      best_j = j;
      best_ml = ml;
      best_cur = is_cur;
    }
  }
  if (best_j < 0) return prop;
  match_len = best_ml;
  src_pos = best_j;
  const size_t lim = std::min(L, static_cast<size_t>(best_j) + static_cast<size_t>(max_k));
  prop.reserve(lim - static_cast<size_t>(best_j));
  const int64_t V = m_.vocab();
  for (size_t q = static_cast<size_t>(best_j); q < lim; ++q) {
    if (h[q] < 0 || h[q] >= V) break;
    prop.push_back(h[q]);
  }
  return prop;
}

// The step's depth: the one in [0, depth_max] with the most expected tokens per ms over the going requests. Expected tokens
// of a request at depth d: 1 + p1 + p1 p2 + ... (its own averages, the engine's for positions it has not seen, 0.6 before
// any); ms per step: this engine's measured time of the shape, else a measured neighbour scaled by the model's relative
// cost (StepModel::spec_cost), else no change. Held unless another depth wins by depth_margin; every depth_explore-th step
// drafts depth_max.
int BatchEngine::pick_depth(const std::vector<size_t> &going, int depth_max) {
  const int N = static_cast<int>(going.size());
  if (!cfg_.adaptive_depth || depth_max <= 0 || depth_max > kDepthMax || N > kSeqMax) return depth_max;
  depth_max = std::min(depth_max, kDepthMax);
  int &cur = cur_depth_[N];
  if (cur < 0 || cur > depth_max) cur = depth_max;
  if (cfg_.depth_explore > 0 && spec_steps_ % static_cast<uint64_t>(cfg_.depth_explore) == 0) return depth_max;
  auto ms_of = [&](int d) -> double {
    const int rows = 1 + d;
    if (step_n_[N][rows] >= 3) return spec_ms_[N][rows];
    // a measured neighbour at this N, scaled by the model's relative cost
    for (int dd = 0; dd <= kDepthMax; ++dd) {
      const int r2 = 1 + dd;
      if (step_n_[N][r2] < 3) continue;
      const double a = m_.spec_cost(N, rows), b = m_.spec_cost(N, r2);
      if (a > 0 && b > 0) return spec_ms_[N][r2] * a / b;
    }
    return 0;
  };
  double best_v = 0, cur_v = 0;
  int best = cur;
  for (int d = 0; d <= depth_max; ++d) {
    const double ms = ms_of(d);
    if (ms <= 0) continue;
    double tok = 0;
    for (size_t i : going) {
      const Req &r = *active_[i];
      double e = 1, run = 1;
      for (int j = 0; j < d; ++j) {
        const float p = r.acc_p[j] >= 0 ? r.acc_p[j] : glob_p_[j] >= 0 ? glob_p_[j] : 0.6f;
        run *= p;
        e += run;
      }
      tok += e;
    }
    const double v = tok / ms;
    if (d == cur) cur_v = v;
    if (v > best_v) best_v = v, best = d;
  }
  if (best != cur && spec_steps_ - depth_since_[N] >= static_cast<uint64_t>(cfg_.depth_hold) &&
      (cur_v <= 0 || best_v > cur_v * (1 + cfg_.depth_margin))) {
    depth_since_[N] = spec_steps_;
    static const bool trace = [] { const char *e = std::getenv("XEN_DEPTH_TRACE"); return e && *e == '1'; }();
    if (trace) std::fprintf(stderr, "engine: draft depth at %d sequences %d -> %d (%.4f -> %.4f tokens per ms)\n", N, cur, best, cur_v, best_v);
    cur = best;
  }
  return cur;
}

double BatchEngine::expected_tokens(const Req &r, int d) const {
  double e = 1, run = 1;
  for (int j = 0; j < d && j < kDepthMax; ++j) {
    const float p = r.acc_p[j] >= 0 ? r.acc_p[j] : glob_p_[j] >= 0 ? glob_p_[j] : 0.6f;
    run *= p;
    e += run;
  }
  return e;
}

// Rows by the drafts' confidence (BatchConfig::conf_rows). A draft's chance is the acceptance learned for its position
// and the bin of its probability under the drafter (the position's engine-wide mean until that bin is seen). The bins:
// q in 10 linear bins, or with BatchConfig::conf_logit_bins logit(q) in 16 (conf_rows.hpp).
double BatchEngine::conf_tokens(const Req &r, int d) const {
  double e = 1, run = 1;
  for (int j = 0; j < d && j < kDepthMax && j < static_cast<int>(r.conf.size()); ++j) {
    const float c = conf_p_[j][conf::bin_of(r.conf[static_cast<size_t>(j)], cfg_.conf_logit_bins)];
    run *= c >= 0 ? c : glob_p_[j] >= 0 ? glob_p_[j] : 0.6f;
    e += run;
  }
  return e;
}

// Running means per (position, bin), each starting from the position's engine-wide mean and following the last ~100
// outcomes (kConfAlpha): at 16 streams a bin sees many a second, so a slower drift than a request's own acc_p.
void BatchEngine::conf_observe(const Req &r, int drafted, int accepted) {
  constexpr float kConfAlpha = 0.01f;
  for (int j = 0; j < drafted && j <= accepted && j < kDepthMax && j < static_cast<int>(r.conf.size()); ++j) {
    float &p = conf_p_[j][conf::bin_of(r.conf[static_cast<size_t>(j)], cfg_.conf_logit_bins)];
    if (p < 0) p = glob_p_[j] >= 0 ? glob_p_[j] : 0.6f;
    p += ((j < accepted ? 1.f : 0.f) - p) * kConfAlpha;
  }
}

// The step's rows per request (dec's order) from the model's layout set at N requests: for each layout (k requests b
// rows, the rest b2), the k requests whose expected tokens gain most from b rows over b2 take b; among the layouts
// that fit every request's capacity and replay a recorded step graph (StepModel::conf_replays, checked in the order
// the verify lays them out: the widest first), the one of the most expected tokens per ms of its update (conf::pick).
// A request's expected tokens come from its drafts' probabilities (conf_tokens), or from its acceptance history when it
// has none (a fresh prompt's drafts). drafts_held[k]: the drafts request k may verify. false: no request holds
// probabilities (a lookup step) or no layout qualifies; rr stays.
bool BatchEngine::conf_layout(const std::vector<size_t> &dec, const std::vector<int> &drafts_held, std::vector<int> &rr) const {
  const int N = static_cast<int>(dec.size());
  const std::vector<StepModel::RowClasses> set = m_.conf_layouts(N);
  if (set.empty()) return false;
  bool any_probs = false;
  for (size_t i : dec) {
    if (!active_[i]->tree.empty()) return false;  // a tree verifies on its own key (the set's graphs are chains)
    any_probs |= !active_[i]->conf.empty();
  }
  if (!any_probs) return false;
  auto value = [&](int k, int rows) {
    const Req &r = *active_[dec[static_cast<size_t>(k)]];
    const int d = std::min(drafts_held[static_cast<size_t>(k)], rows - 1);
    return r.conf.empty() ? expected_tokens(r, d) : conf_tokens(r, d);
  };
  std::vector<int> slots, rows;
  return conf::pick(
      set, N, value, [&](const StepModel::RowClasses &L) { return m_.conf_update_ms(N, L.rows(N)); },
      [&](int k, int r) { return r <= m_.capacity() - active_[dec[static_cast<size_t>(k)]]->pos; },
      [&](const std::vector<int> &cand, const StepModel::RowClasses &L) {
        slots.clear(), rows.clear();
        for (const bool wide : {true, false})  // spec_step's verify order: the widest segments first, stable
          for (int k = 0; k < N; ++k)
            if ((cand[static_cast<size_t>(k)] == L.b) == wide) slots.push_back(active_[dec[static_cast<size_t>(k)]]->slot), rows.push_back(cand[static_cast<size_t>(k)]);
        return m_.conf_replays(slots, rows);
      },
      rr);
}

double BatchEngine::ver_est(int N, int rows) const {
  if (N < 1 || N > kSeqMax) return 0;
  const int R = std::min(m_.step_rows_at(N), kHetRows);
  if (rows < N || rows > R) return 0;
  if (ver_n_[N][rows] >= 3) return ver_ms_[N][rows];
  double best = 0;
  int bd = 1 << 30;
  for (int r2 = N; r2 <= R; ++r2) {
    const double a = m_.spec_cost_rows(N, rows, false), b = m_.spec_cost_rows(N, r2, false);
    if (ver_n_[N][r2] < 3 || a <= 0 || b <= 0) continue;
    if (std::abs(r2 - rows) < bd) bd = std::abs(r2 - rows), best = ver_ms_[N][r2] * a / b;
  }
  return best;
}

// Two classes. The one depth for all (pick_depth, d > 0) leaves max_rows - N (1 + d) rows free; k of the N going
// requests draft dhi > d, the k with the most expected tokens gained (the product of their acceptance through
// position dhi). Every (k, dhi) with N (1 + d) + k (dhi - d) <= max_rows and dhi <= StepModel::deep_depth is valued
// by expected tokens per ms: the verify of its rows (ver_est) + the accept at its deepest draft (measured per
// (sequences, depth), else a measured depth plus the model's difference, else the model's). Held unless another
// wins by kLayMargin, one change per depth_hold steps; pick_depth's exploring step keeps the one depth (its times
// stay measured), and midway between two of those the deeper class goes to the requests in turn (every request's
// position dhi keeps being observed).
void BatchEngine::pick_deep(const std::vector<size_t> &going, int d, std::vector<int> &depth) {
  const int N = static_cast<int>(going.size()), R = std::min(m_.step_rows_at(N), kHetRows);
  auto none = [&] {
    for (size_t i : going) active_[i]->lay_deep = false;
  };
  if (N < 2 || N > kSeqMax || d < 1) return none();
  const int dcap = std::min(kDepthMax, m_.deep_depth(N)), base = N * (1 + d);
  if (dcap <= d || base >= R || m_.draft_pass_ms(N, d) <= 0) return none();
  if (cfg_.depth_explore > 0 && spec_steps_ % static_cast<uint64_t>(cfg_.depth_explore) == 0) return;  // (the classes keep their requests)
  auto pass_of = [&](int x) -> double {
    if (deep_n_[N][x] >= 3) return deep_ms_[N][x];
    for (int off = 1; off <= kDepthMax; ++off)
      for (int y : {x - off, x + off})
        if (y >= 1 && y <= kDepthMax && deep_n_[N][y] >= 3) return std::max(0.0, deep_ms_[N][y] + m_.draft_pass_ms(N, x) - m_.draft_pass_ms(N, y));
    return m_.draft_pass_ms(N, x);
  };
  auto ms_of = [&](int rows, int x) -> double {
    double v = ver_est(N, rows);
    if (v <= 0) v = m_.spec_cost_rows(N, rows, false);
    return v > 0 ? v + pass_of(x) : 0.0;
  };
  // the requests by the tokens depth dhi adds to the one depth (best first)
  std::vector<int> ord(static_cast<size_t>(N));
  auto gain = [&](int i, int dhi) {
    const Req &r = *active_[going[static_cast<size_t>(i)]];
    return expected_tokens(r, dhi) - expected_tokens(r, d);
  };
  auto rank = [&](int dhi) {
    std::iota(ord.begin(), ord.end(), 0);
    auto key = [&](int i) { return gain(i, dhi) * (active_[going[static_cast<size_t>(i)]]->lay_deep ? kLayStick : 1.0); };
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return key(a) > key(b); });
  };
  double tok0 = 0;
  for (size_t i : going) tok0 += expected_tokens(*active_[i], d);
  auto value = [&](int k, int dhi) -> double {
    if (k < 0 || k > N || (k > 0 && (dhi <= d || dhi > dcap)) || base + k * (dhi - d) > R) return -1;
    const double ms = ms_of(k > 0 ? base + k * (dhi - d) : base, k > 0 ? dhi : d);
    if (ms <= 0) return -1;
    double tok = tok0;
    if (k > 0) {
      rank(dhi);
      for (int i = 0; i < k; ++i) tok += gain(ord[static_cast<size_t>(i)], dhi);
    }
    return tok / ms;
  };
  int &ck = cur_k2_[N], &cd = cur_d2_[N];
  if (ck > 0 && value(ck, cd) < 0) ck = cd = 0;  // the held class does not fit this depth
  double best_v = value(0, 0), cur_v = value(ck, cd);
  int bk = 0, bdp = 0;
  for (int dhi = d + 1; dhi <= dcap; ++dhi)
    for (int k = 1; k <= N && base + k * (dhi - d) <= R; ++k) {
      const double v = value(k, dhi);
      if (v > best_v) best_v = v, bk = k, bdp = dhi;
    }
  if ((bk != ck || (bk > 0 && bdp != cd)) && spec_steps_ - deep_since_[N] >= static_cast<uint64_t>(cfg_.depth_hold) &&
      (cur_v <= 0 || best_v > cur_v * (1 + kLayMargin))) {
    deep_since_[N] = spec_steps_;
    static const bool trace = [] { const char *e = std::getenv("XEN_DEPTH_TRACE"); return e && *e == '1'; }();
    if (trace)
      std::fprintf(stderr, "engine: deeper class at %d sequences (depth %d) %d x depth %d -> %d x depth %d (%.4f -> %.4f tokens per ms)\n", N, d, ck, cd, bk, bdp, cur_v,
                   best_v);
    ck = bk, cd = bdp;
  }
  // in turn (the class's requests are not changed by it); without a held class every 4th of those steps runs the widest
  // one at d + 1, so its accept's time and position d + 1 stay measured
  const uint64_t ex = static_cast<uint64_t>(cfg_.depth_explore);
  if (ex >= 2 && spec_steps_ % ex == ex / 2 && (ck > 0 ? ck < N : (spec_steps_ / ex) % 4 == 0)) {
    const int tk = ck > 0 ? ck : std::min(N - 1, R - base), td = ck > 0 ? cd : d + 1;
    const int first = static_cast<int>((spec_steps_ / ex) % static_cast<uint64_t>(N));
    for (int i = 0; i < tk; ++i) depth[static_cast<size_t>((first + i) % N)] = td;
    return;
  }
  if (ck <= 0) return none();
  rank(cd);
  for (int i = 0; i < N; ++i) {
    const int j = ord[static_cast<size_t>(i)];
    active_[going[static_cast<size_t>(j)]]->lay_deep = i < ck;
    if (i < ck) depth[static_cast<size_t>(j)] = cd;
  }
}

// The next step's layout with unequal segments. k of the N going requests draft d tokens each
// (the k with the most expected tokens at d), the rest none; the (k, d), N + k d <= max_rows, with the most expected
// tokens per ms. ms = the verify of N + k d rows + the accept (a drafting pass or the context-only one), each this
// engine's measured time at N (the step's time split at the accept), else scaled from a measured neighbour by
// StepModel::spec_cost_rows, else the model's cost. The layout is held unless another wins by depth_margin, at most one
// change per depth_hold steps at a sequence count; every depth_explore-th step drafts for the requests in turn (each
// request's positions keep being observed), or under a drafting layout runs plain. The drafting requests themselves
// follow the expected tokens every step (the same cost). Called where pick_depth's one depth is 0.
std::vector<int> BatchEngine::pick_layout(const std::vector<size_t> &going) {
  const int N = static_cast<int>(going.size()), R = std::min(m_.step_rows_at(N), kHetRows);
  std::vector<int> out(static_cast<size_t>(N), 0);
  const int dcap = std::min({kDepthMax, m_.layout_depth(N), R - N});  // the model's cap at N
  if (N < 1 || N > kSeqMax || dcap <= 0) return out;
  explore_now_ = false;
  // under a drafting layout every depth_explore-th step runs plain: the plain verify's and the context accept's times
  // come from steady steps, not only from those around an admission. Under a plain layout every 4th of those drafts
  // for some requests in turn: such a pass also reads every context row deferred since the request last drafted,
  // so it is not timed and runs a quarter as often.
  const uint64_t ex = static_cast<uint64_t>(cfg_.depth_explore) * (cur_k_[N] > 0 ? 1 : 4);
  if (cfg_.depth_explore > 0 && spec_steps_ % ex == 0) {
    if (cur_k_[N] > 0) return out;
    explore_now_ = true;
    const int d = std::min(dcap, std::max(1, R / N - 1)), k = std::min(N, (R - N) / d);
    const int first = static_cast<int>((spec_steps_ / ex) % static_cast<uint64_t>(N));
    for (int i = 0; i < k; ++i) out[static_cast<size_t>((first + i) % N)] = d;
    return out;
  }
  // ms of a layout = its verify (rows) + its accept (drafts after it or not): measured, else a measured neighbour scaled
  // by the model's relative verify cost / the other accept plus the model's difference, else the model's whole cost
  auto ver_of = [&](int rows) -> double { return ver_est(N, rows); };
  auto pass_of = [&](bool dr) -> double {
    if (pass_n_[N][dr] >= 3) return pass_ms_[N][dr];
    const double md = m_.spec_cost_rows(N, N, dr) - m_.spec_cost_rows(N, N, !dr);
    return pass_n_[N][!dr] >= 3 ? std::max(0.0, pass_ms_[N][!dr] + md) : -1;
  };
  auto ms_of = [&](int rows, bool dr) -> double {
    const double v = ver_of(rows), p = pass_of(dr);
    if (v > 0 && p >= 0) return v + p;
    return m_.spec_cost_rows(N, rows, dr);
  };
  // the requests by expected tokens at depth d (best first)
  std::vector<int> ord(static_cast<size_t>(N));
  auto rank = [&](int d) {
    std::iota(ord.begin(), ord.end(), 0);
    auto key = [&](int i) {
      const Req &r = *active_[going[static_cast<size_t>(i)]];
      return expected_tokens(r, d) * (r.lay_draft ? kLayStick : 1.0);
    };
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return key(a) > key(b); });
  };
  auto value = [&](int k, int d) -> double {
    if (k < 0 || k > N || (k > 0 && (d < 1 || d > dcap)) || N + k * d > R) return -1;
    const double ms = ms_of(N + k * d, k > 0);
    if (ms <= 0) return -1;
    double tok = N - k;
    if (k > 0) {
      rank(d);
      for (int i = 0; i < k; ++i) tok += expected_tokens(*active_[going[static_cast<size_t>(ord[static_cast<size_t>(i)])]], d);
    }
    return tok / ms;
  };
  int &ck = cur_k_[N], &cd = cur_d_[N];
  if (ck < 0 || value(ck, cd) < 0) {  // start from one depth for all (as without unequal segments), else no drafts
    const int d0 = std::min(dcap, R / N - 1);
    ck = d0 > 0 ? N : 0, cd = d0 > 0 ? d0 : 0;
  }
  double best_v = value(0, 0), cur_v = value(ck, cd);
  int bk = 0, bdp = 0;
  for (int d = 1; d <= dcap; ++d)
    for (int k = 1; k <= N && N + k * d <= R; ++k) {
      const double v = value(k, d);
      if (v > best_v) best_v = v, bk = k, bdp = d;
    }
  if ((bk != ck || (bk > 0 && bdp != cd)) && spec_steps_ - lay_since_[N] >= static_cast<uint64_t>(cfg_.depth_hold) &&
      (cur_v <= 0 || best_v > cur_v * (1 + kLayMargin))) {
    lay_since_[N] = spec_steps_;
    static const bool trace = [] { const char *e = std::getenv("XEN_DEPTH_TRACE"); return e && *e == '1'; }();
    if (trace) std::fprintf(stderr, "engine: layout at %d sequences %d x depth %d -> %d x depth %d (%.4f -> %.4f tokens per ms)\n", N, ck, cd, bk, bdp, cur_v, best_v);
    ck = bk, cd = bdp;
  }
  if (ck > 0) {
    rank(cd);
    for (int i = 0; i < ck; ++i) out[static_cast<size_t>(ord[static_cast<size_t>(i)])] = cd;
  }
  return out;
}

void BatchEngine::retire(size_t i, Finish f) {
  Req &r = *active_[i];
  static const bool req_log = util::env_flag("XEN_REQ_LOG");
  if (req_log) {
    const auto now = clock::now();
    const bool any = r.generated > 0 && r.t_first != clock::time_point{};
    const double ttft = any ? dsec(r.t_first - r.t_submit).count() : -1.0, dec_s = any ? dsec(now - r.t_first).count() : 0.0;
    std::fprintf(stderr, "REQ_DONE id=%llu slot=%d prompt=%zu cached=%zu gen=%d ttft_s=%.2f decode_s=%.2f tok_s=%.1f steps=%u tok_per_step=%.2f peers=%.2f finish=%d\n",
                 static_cast<unsigned long long>(r.id), r.slot, r.prompt_len, r.cached, r.generated, ttft, dec_s,
                 dec_s > 0 && r.generated > 1 ? (r.generated - 1) / dec_s : 0.0, r.dec_steps,
                 r.dec_steps ? static_cast<double>(r.generated) / r.dec_steps : 0.0,
                 r.dec_steps ? static_cast<double>(r.dec_peers) / r.dec_steps : 0.0, static_cast<int>(f));
  }
  if (r.slot >= 0) {
    if (pc_on_) pc_park(r, f);           // the slot keeps its sequence (pages, live state, snapshots)
    else if (kv_shared_) m_.kv_release(r.slot);  // the pages back to the pool
    free_slots_.push_back(r.slot);
  }
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.finished_by[static_cast<int>(f)]++;
    stats_.e2e.observe(dsec(clock::now() - r.t_submit).count());
    if (f != Finish::cancelled) {
      stats_.prompt_len.observe(static_cast<double>(r.prompt_len));
      stats_.generation_len.observe(static_cast<double>(r.generated));
      if (r.generated > 1 && r.t_first != clock::time_point{} && r.t_last > r.t_first)
        stats_.tpot.observe(dsec(r.t_last - r.t_first).count() / (r.generated - 1));
    }
    if (f != Finish::cancelled) stats_.requests_finished++;
    stats_.running = static_cast<uint32_t>(active_.size() - 1);
  }
  active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(i));
}

void BatchEngine::kv_stats() {
  const int64_t pool = m_.kv_pool_tokens();
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.kv_pool_tokens = pool;
  stats_.kv_used_tokens = pool > 0 ? pool - m_.kv_free_tokens() : 0;
  stats_.kv_fill_tokens = pool > 0 ? -1 : m_.kv_fill_tokens();
  stats_.kv_slot_tokens = static_cast<int64_t>(m_.slots()) * m_.capacity();
}

// Every member's first token of a finished call for several requests, read before anything reuses the head
// (the first member's first drafts, a decode step): the logits row of a sampled request, the device's pick, the
// logprobs of a greedy one.
void BatchEngine::pf_group_read() {
  for (auto &mb : pf_pend_.group) {
    if (mb.read) continue;
    const auto it = std::find_if(active_.begin(), active_.end(), [&](const auto &q) { return q->id == mb.id; });
    if (it == active_.end()) throw std::logic_error("batch engine: a merged prefill call lost a request");
    Req &r = **it;
    m_.prefill_result(r.slot);
    if (r.host) m_.prefill_logits(mb.row);
    mb.tok = m_.prefill_pick();
    if (!r.host && r.params.logprobs >= 0) {
      m_.prefill_logprobs(mb.tok, r.params.logprobs, mb.lp);
      mb.has_lp = true;
    }
    mb.read = true;
  }
}

// A request leaves (cancelled, preempted) while the call it shares is in parts: the call runs to its end now (an abort
// would break every member's slot), the others' first tokens are read and they complete in the loop's prefill stage.
// True when id was a member.
bool BatchEngine::pf_group_leave(uint64_t id) {
  if (!pf_pend_.active || pf_pend_.group.empty()) return false;
  const auto it = std::find_if(pf_pend_.group.begin(), pf_pend_.group.end(), [&](const auto &mb) { return mb.id == id; });
  if (it == pf_pend_.group.end()) return false;
  if (!pf_pend_.finished) {
    const auto ta = clock::now();
    while (!m_.prefill_advance(std::max(1, m_.prefill_layers()))) {
    }
    pf_pend_.ms += std::chrono::duration<double, std::milli>(clock::now() - ta).count();
    ++pf_pend_.parts;
    pf_pend_.finished = true;
  }
  pf_pend_.group.erase(it);
  pf_group_read();
  if (pf_pend_.group.empty()) pf_pend_.active = false;
  return true;
}

void BatchEngine::preempt_now(size_t i) {
  Req &r = *active_[i];
  if (pf_group_leave(r.id)) {
  } else if (pf_pend_.active && pf_pend_.id == r.id) {  // its split prefill call ends here
    m_.prefill_abort();
    pf_pend_.active = false;
  }
  if (spill_on_) {  // the tokens its next turn will ask for: its prompt and every token it emitted so far
    std::vector<int32_t> hist;
    hist.reserve(static_cast<size_t>(r.prompt_len) + r.out.size());
    hist.insert(hist.end(), r.prompt.begin(), r.prompt.begin() + static_cast<std::ptrdiff_t>(r.prompt_len));
    hist.insert(hist.end(), r.out.begin(), r.out.end());
    pc_tier2_write(r.slot, hist, r.params.media_spans);  // its KV pages and its newest snapshot go to NVMe before the pages go back
  }
  m_.kv_release(r.slot);
  if (pc_on_) pc_free_snaps(r.slot);  // its pages are gone, and every snapshot over them
  r.preempt = true;
}

std::vector<size_t> BatchEngine::kv_ensure(const std::vector<size_t> &cand0, std::vector<std::pair<size_t, Finish>> &done) {
  std::vector<size_t> cand = cand0;
  auto in_done = [&](size_t i) { return std::any_of(done.begin(), done.end(), [&](const auto &d) { return d.first == i; }); };
  if (tiers_ > 1) {  // a step past its YaRN tier's positions: it resumes (re-prefills) in the tier that holds it
    const int64_t ahead = m_.kv_ahead(std::max(m_.draft_depth(1), m_.wide_depth()));  // + the wide step
    bool any = false;
    for (size_t i : cand) {
      Req &r = *active_[i];
      if (r.preempt || in_done(i) || r.tier + 1 >= tiers_ || r.pos + ahead <= m_.rope_tier_limit(r.tier)) continue;
      preempt_now(i);
      any = true;
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.yarn_retiers++;
    }
    if (any) {
      std::vector<size_t> keep;
      for (size_t i : cand)
        if (!active_[i]->preempt) keep.push_back(i);
      cand.swap(keep);
    }
  }
  if (!kv_shared_) return cand;
  // requests that ended in this loop's prefill: their pages are free now (the prefix cache: they keep them until
  // retire parks them, unless a reservation below needs them)
  if (!pc_on_)
    for (const auto &d : done)
      if (active_[d.first]->slot >= 0) m_.kv_release(active_[d.first]->slot);
  // pages for a step come from parked sequences first, then from the requests that just ended
  auto free_cached = [&]() -> bool {
    if (!pc_on_) return false;
    if (pc_evict_lru(-1, -1)) return true;
    for (const auto &d : done) {
      Req &q = *active_[d.first];
      if (q.slot >= 0 && !q.pc_dropped && m_.kv_held_tokens(q.slot) > 0) {
        m_.kv_release(q.slot);
        pc_free_snaps(q.slot);
        q.pc_dropped = true;
        return true;
      }
    }
    return false;
  };
  // the positions a step writes: its rows (1 + drafts) and the drafter passes after it (up to the next drafts)
  const int depth = std::max(m_.draft_depth(1), m_.wide_depth());  // the wide step's rows too
  const int64_t ahead = m_.kv_ahead(depth);
  std::vector<size_t> order = cand;  // oldest admitted first: the youngest are the ones preempted
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return active_[a]->t_admit < active_[b]->t_admit; });
  for (size_t i : order) {
    Req &r = *active_[i];
    if (r.preempt) continue;
    const int64_t need = std::min<int64_t>(m_.capacity(), r.pos + ahead);
    lend_pressure(r.slot, need, -1, -1);
    while (!m_.kv_reserve(r.slot, need)) {
      if (free_cached()) continue;  // 
      // the youngest request still holding pages, this one included (an older request never yields to a younger)
      size_t victim = active_.size();
      int holders = 0;
      for (size_t k = 0; k < active_.size(); ++k) {
        const Req &v = *active_[k];
        if (v.preempt || in_done(k)) continue;
        ++holders;
        if (victim == active_.size() || v.t_admit > active_[victim]->t_admit) victim = k;
      }
      if (holders <= 1) {  // alone and still short: a pool smaller than this request's need (the model forbids it)
        Event e;
        e.id = r.id;
        e.finish = Finish::length;
        events_.push_back(std::move(e));
        done.push_back({i, Finish::length});
        break;
      }
      preempt_now(victim);
      if (victim == i) break;
    }
  }
  std::vector<size_t> dec;
  for (size_t i : cand)
    if (!active_[i]->preempt && !in_done(i)) dec.push_back(i);
  return dec;
}

// ----: the prefix cache ----
//
// Every slot's cache entry (pc_[slot]) describes what a new request may continue from it:
//   - while a request runs on the slot: its snapshots (taken after its prefill calls, positions <= what it prefilled);
//     the tokens behind them are the request's own (prompt, then output);
//   - once it finished (parked): hist = the tokens behind the slot's state plus the one after them (the drafter's KV row
//     before a position was written from the token at that position), live = the position its live state stands at,
//     and the snapshots. The slot keeps its KV pages until it is evicted (a request needs them) or taken.
// A state at position R serves a prompt T when T[0, R) == hist[0, R), R < |T| (one token is left to prefill: its row
// gives the first output) and, for a model with a drafter (prefix_strict), T[R] == hist[R] too.

namespace {
// the length of the common prefix of a and the concatenation b1 ++ b2 (matching past content-hashed media spans)
int64_t lcp2(const std::vector<int32_t> &a, const std::vector<MediaSpan> &a_spans,
             const int32_t *b1, size_t n1, const std::vector<int32_t> &b2,
             const std::vector<MediaSpan> &b_spans, int64_t vocab) {
  return media_lcp2(a, a_spans, b1, n1, b2, b_spans, vocab);
}
}  // namespace

const BatchEngine::Req *BatchEngine::busy(int slot) const {
  for (const auto &r : active_)
    if (r->slot == slot) return r.get();
  return nullptr;
}

bool BatchEngine::is_free(int slot) const { return std::find(free_slots_.begin(), free_slots_.end(), slot) != free_slots_.end(); }

// Where a request's prefill call is cut so a snapshot exists for the conversation's next turn: its prefix_mark rounded
// down to snap_align, and at least snap_align rows before the prompt's end (on the dense 27B the rows of a call under 64
// rows differ in the last bits from the same rows inside a longer call; 64+ rows at multiples of 64 are bit-identical),
// so both sides of the cut keep a cold prefill's numerics. -1: no cut.
int64_t BatchEngine::pc_cut(const Req &r) const {
  if (!pc_on_ || r.params.prefix_mark < 0 || r.params.prefix_mark < cfg_.prefix_mark_min) return -1;
  const int64_t al = std::max(1, m_.snap_align()), TN = static_cast<int64_t>(r.prompt.size());
  const int64_t mk = std::min<int64_t>(r.params.prefix_mark, TN - 1);
  int64_t a = std::min<int64_t>(r.params.prefix_mark / al * al, (TN - al) / al * al);
  if (pos_inside_media_span(r.params.media_spans, a)) a = clamp_before_media_span(r.params.media_spans, a) / al * al;
  // prefix_mark_last: the mark's aligned position when it is the cold run's last call start (a call ends there anyway)
  if (cfg_.prefix_mark_last) {
    const int64_t ch = std::max(1, m_.prefill_chunk());
    int64_t a2 = mk / al * al;
    if (pos_inside_media_span(r.params.media_spans, a2)) a2 = clamp_before_media_span(r.params.media_spans, a2) / al * al;
    if (a2 > a && a2 > 0 && a2 == (TN - 1) / ch * ch) return a2;
  }
  return a > 0 && TN - al >= 0 ? a : -1;
}

// The rows of r's next prefill call when nothing decodes. Up to prefill_chunk rows, ending at the request's cut (pc_cut)
// and never leaving fewer than snap_align rows to a later call, except the one a cold prefill has too: from position 0
// that is the schedule (calls at multiples of the chunk, the last one possibly short); from a cached prefix R (a
// multiple of snap_align) every boundary is a multiple of snap_align and every call has snap_align+ rows or is the cold
// run's own short last call, so the rows keep a cold prefill's numerics.
bool BatchEngine::pc_inside(const Req &r) const {
  return cfg_.prefix_inside && m_.snap_inside() && !(r.params.prompt_logprobs >= 0 && !r.resumed);
}

int BatchEngine::pf_call_rows(const Req &r) const {
  const int64_t p = static_cast<int64_t>(r.prefilled), TN = static_cast<int64_t>(r.prompt.size());
  const int64_t ch = std::max(1, m_.prefill_chunk()), al = std::max(1, m_.snap_align());
  int64_t t = TN;  // the next boundary every run has
  // a cut the model snapshots inside a call ends no call
  if (const int64_t a = pc_cut(r); a > p && !pc_inside(r)) t = std::min(t, a);
  if (const int64_t h = r.share_cut; h > p && !pc_inside(r)) t = std::min(t, h);  // a waiting request continues from there (pc_leader)
  if (const int64_t c_last = (TN - 1) / ch * ch; TN - c_last < al && c_last > p) t = std::min(t, c_last);
  int64_t n = std::min(ch, t - p);
  if (const int64_t rest = t - p - n; rest > 0 && rest < al) n = (t - p - al) / al * al;
  return static_cast<int>(std::max<int64_t>(n, 1));
}

int64_t BatchEngine::pc_tip(int slot) const {
  const SlotCache &c = pc_[static_cast<size_t>(slot)];
  int64_t t = c.live;
  if (!c.snaps.empty()) t = std::max(t, c.snaps.back().pos);
  return t;
}

void BatchEngine::pc_stats() {
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.prefix_snapshots = static_cast<uint32_t>(pc_count_);
}

void BatchEngine::pc_free_snaps(int slot) {
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  for (const Snap &s : c.snaps) m_.snap_free(s.id);
  pc_count_ -= static_cast<int>(c.snaps.size());
  c.snaps.clear();
}

void BatchEngine::pc_drop(int slot, int64_t above) {
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  while (!c.snaps.empty() && c.snaps.back().pos > above) {
    m_.snap_free(c.snaps.back().id);
    c.snaps.pop_back();
    --pc_count_;
  }
}

void BatchEngine::pc_evict(int slot) {
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  pc_tier2_write(slot, c.hist, c.media_spans);  // what the RAM tier gives up goes to NVMe first
  pc_free_snaps(slot);
  c.hist.clear();
  c.hist.shrink_to_fit();
  c.media_spans.clear();
  c.media_spans.shrink_to_fit();
  c.live = -1;
  c.pend = -1;
  if (kv_shared_) m_.kv_release(slot);
}

// ---- Tier-2 spill (BatchConfig::kv_spill_dir, model/kv_spill.hpp) -------------------------------------------------
//
// The prefix cache's RAM tier throws state away in three places: a parked sequence's KV pages are needed for another
// request's step (kv_ensure -> pc_evict_lru -> pc_evict), a parked slot is taken by a new request (place -> pc_evict),
// and a running request is preempted (preempt_now). After that, the next turn of the same conversation prefills its
// whole prompt again from token 0. With --kv-spill-dir, what is about to go is written to NVMe first: the newest
// snapshot's bytes (the state outside the KV pages: the GDN states and conv windows, the QSA rings, the PLE context)
// and the slot's KV page image below that position. The engine keeps the tokens behind the state in spill_idx_, so the
// next request whose prompt starts with them continues from that position instead of from 0.
//
// Only a snapshot's worth of state can go: what a sequence holds mid-decode outside a snapshot is not something the
// model can write, and the KV pages alone would resume nothing. A slot with no snapshot is dropped exactly as before.
//
// Nothing here runs unless spill_on_: a directory in the config and the model's store open.

void BatchEngine::pc_tier2_write(int slot, const std::vector<int32_t> &hist, const std::vector<MediaSpan> &media_spans,
                                 bool save_idx) {
  if (!spill_on_ || hist.empty()) return;
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  if (c.snaps.empty()) return;  // the newest snapshot is the resume point; without one there is nothing to write
  const int64_t pos = c.snaps.back().pos;
  if (pos < std::max<int64_t>(cfg_.kv_spill_min_tokens, cfg_.prefix_min_tokens)) return;
  if (pos >= static_cast<int64_t>(hist.size())) return;  // the tokens behind it are not the whole state's history
  if (pos_inside_media_span(media_spans, pos)) return;  // never spill a state positioned mid-image
  const std::vector<MediaSpan> spans = clip_media_spans(media_spans, pos);
  if (!media_spans_cover_virtual(hist, pos, spans, m_.vocab())) return;  // never spill un-hashed virtual tokens
  if (spill_idx_.holds(hist, pos, spans, m_.vocab())) return;  // the same state is already on disk
  // what this costs the scheduler (every running request waits for it: a soak test's 30-35 s pauses were
  // three of these, 258K tokens each). One stderr line when it held the loop over 1 s, every save with XEN_SPILL_LOG.
  const auto t_spill = clock::now();
  const uint64_t snap_key = m_.snap_spill(slot, c.snaps.back().id);
  if (snap_key == 0) return;  // nothing written (the store is closed): the cold path, as without the tier
  const bool kv_rec = m_.spill_kv_record();
  const uint64_t kv_key = kv_rec ? m_.kv_spill_for(slot, pos, snap_key) : 0;  // paired with its snapshot record
  if (kv_rec && kv_key == 0) {  // the KV image did not commit: the slot's KV is about to go, so an entry would resume nothing
    m_.spill_drop(0, snap_key);
    return;
  }
  model::KvSpillIndex::Entry e;
  e.hist = hist;
  e.media_spans = spans;
  e.pos = pos;
  e.tier = c.tier;
  e.snap_key = snap_key;
  e.kv_key = kv_key;
  e.kv_tokens = kv_key != 0 ? pos : 0;
  spill_idx_.add(std::move(e));
  for (const auto &[kv, sn] : spill_idx_.take_trimmed()) m_.spill_drop(kv, sn);  // the record bound's victims leave the store too
  if (save_idx && !m_.spill_ephemeral()) idx_flush_.save(spill_idx_.serialize_index(m_.spill_model_tag()));  // written by the flusher thread, not here
  {
    const double ms = dsec(clock::now() - t_spill).count() * 1e3;
    static const bool sp_log = util::env_flag("XEN_SPILL_LOG");
    if (sp_log || ms > 1000.0)
      std::fprintf(stderr, "engine: Tier-2 %s save of slot %d (%lld tokens) held the scheduler %.1f ms (%zu requests running)\n",
                   m_.spill_ephemeral() ? "RAM" : "NVMe", slot, static_cast<long long>(pos), ms, active_.size());
  }
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.spill_saves++;
  stats_.spill_bytes = m_.spill_disk_bytes();
  stats_.spill_evictions = m_.spill_evictions();  // what the store's cap removed (engine.hpp: Stats)
}

bool BatchEngine::pc_tier2_in(const PcCand &c, int dst, const std::vector<int32_t> &T,
                              const std::vector<MediaSpan> &T_spans, int tier, int64_t &start) {
  start = 0;
  // The record by its id, not by the place pc_find saw it at: place() evicted parked sequences for this request since then
  // (pc_evict -> pc_tier2_write), and once the index holds kv_spill_records records every write drops the least recently
  // used one, which moves every record behind it down by one. The place then named the NEXT record: another conversation's
  // state came onto the slot, and when that record's position was past the end of T the request's prefill read past its
  // prompt every loop (r.prompt.data() + r.prefilled) until the slot reached its KV capacity or the read left mapped memory.
  int entry = spill_idx_.find(c.rec);
  if (entry != c.snap) {
    const model::KvSpillIndex::Entry *o = spill_idx_.get(c.snap);  // what the place alone names now
    const char *was = !o ? "no record"
                      : model::KvSpillIndex::continues(*o, T, tier, cfg_.prefix_min_tokens, m_.vocab(), T_spans) ? "a record that also continues this prompt"
                      : o->pos >= static_cast<int64_t>(T.size())                                                  ? "another sequence's record that ends past this prompt"
                                                                                                                  : "another sequence's record";
    std::fprintf(stderr, "engine: Tier-2 record %llu (%lld tokens) for a %zu-token prompt moved in the index from place %d to %d before its reload "
                         "(the place alone now names %s)\n",
                 static_cast<unsigned long long>(c.rec), static_cast<long long>(c.R), T.size(), c.snap, entry, was);
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.spill_index_moved++;
  }
  if (entry < 0) entry = spill_idx_.match(T, tier, cfg_.prefix_min_tokens, m_.vocab(), T_spans);  // it left the index: another record may still continue T
  model::KvSpillIndex::Entry *e = spill_idx_.get(entry);
  if (!e) return false;
  // what the request relies on from here: a state at a position inside T (one token left) over T's own first tokens
  if (!model::KvSpillIndex::continues(*e, T, tier, cfg_.prefix_min_tokens, m_.vocab(), T_spans)) {
    std::fprintf(stderr, "engine: Tier-2 record %llu at position %lld does not continue a %zu-token prompt: not reloaded (a cold prefill)\n",
                 static_cast<unsigned long long>(e->id), static_cast<long long>(e->pos), T.size());
    return false;
  }
  const int64_t r = e->pos;
  const uint64_t kv_key = e->kv_key, snap_key = e->snap_key;
  const int64_t kv_tokens = e->kv_tokens;
  const auto t_in = clock::now();  // the scheduler's time in the reload (a line over 1 s, as for a save)
  // the snapshot first. Without it the KV image resumes nothing, and an earlier version read the whole image (GiBs from NVMe,
  // a CRC, four cards' copies, all on the scheduler) before it found the snapshot record gone.
  if (kv_key != 0 && snap_key != 0 && !m_.spill_has(snap_key)) {
    spill_idx_.erase(entry);
    m_.spill_drop(kv_key, snap_key);
    return false;
  }
  if (kv_key != 0 && !m_.kv_restore(dst, kv_key, kv_tokens)) {
    spill_idx_.erase(entry);  // the bytes are gone (the cap took the record): cold prefill
    m_.spill_drop(kv_key, snap_key);  // the dead record's files no longer leak against the cap
    return false;
  }
  if (!m_.snap_restore_disk(dst, snap_key)) {
    spill_idx_.erase(entry);
    m_.spill_drop(kv_key, snap_key);
    return false;
  }
  m_.spill_drop(kv_key, snap_key);  // the bytes live on the slot now: the room they took comes back to the cap
  start = r;  // the restored state stands at position r, the prompt continues from there (was left at 0: a cold prefill over restored state)
  // The RAM tier keeps its own resume point: the state that stands on the slot is snapshotted, so a second eviction of
  // this sequence spills again instead of finding nothing to write.
  const int nid = m_.snap_save(dst);
  if (nid >= 0) {
    pc_[static_cast<size_t>(dst)].snaps.push_back({r, nid, true});
    ++pc_count_;
  }
  spill_idx_.erase(entry);  // its bytes live on the slot now; a later eviction writes it again if it is worth it
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.prefix_snapshots = static_cast<uint32_t>(pc_count_);
  stats_.spill_restores++;
  stats_.spill_skipped_tokens += static_cast<uint64_t>(r);
  stats_.spill_bytes = m_.spill_disk_bytes();
  stats_.spill_evictions = m_.spill_evictions();  // what the store's cap removed (engine.hpp: Stats)
  static const bool sp_log = util::env_flag("XEN_SPILL_LOG");
  const double ms = dsec(clock::now() - t_in).count() * 1e3;
  if (sp_log || ms > 1000.0)
    std::fprintf(stderr, "spill: %lld prompt tokens from %s onto slot %d (the scheduler held %.1f ms)\n",
                 static_cast<long long>(r), m_.spill_ephemeral() ? "RAM" : "NVMe", dst, ms);
  return true;
}

void BatchEngine::pc_clear() {
  for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
    if (busy(s)) continue;
    pc_evict(s);
  }
  pc_stats();
}

void BatchEngine::pc_park(Req &r, Finish f) {
  SlotCache &c = pc_[static_cast<size_t>(r.slot)];
  c.tick = ++pc_tick_;
  c.parked = clock::now();
  if (r.pc_dropped || f == Finish::error) {  // its pages went to a decode step this loop (or its state is not trusted)
    pc_evict(r.slot);
    return;
  }
  c.hist.clear();
  c.pend = static_cast<int64_t>(r.prefilled == r.prompt.size() ? r.prompt_len : r.prefilled);
  if (r.prefilled == r.prompt.size()) {  // the prompt, then every emitted token (the last one not fed yet)
    c.hist.assign(r.prompt.begin(), r.prompt.begin() + static_cast<std::ptrdiff_t>(r.prompt_len));
    c.hist.insert(c.hist.end(), r.out.begin(), r.out.end());
  } else {  // inside its prompt: the tokens fed and the next one
    c.hist.assign(r.prompt.begin(), r.prompt.begin() + static_cast<std::ptrdiff_t>(std::min(r.prompt.size(), r.prefilled + 1)));
  }
  c.media_spans = clip_media_spans(r.params.media_spans, static_cast<int64_t>(c.hist.size()));
  // a live state whose rows past the prompt came from decode steps continues only with prefix_live: the cold run would
  // prefill those tokens (other numerics); one made of prefill rows only, at the alignment, always
  const bool exact = r.pos <= static_cast<int64_t>(r.prompt.size()) && r.pos % std::max(1, m_.snap_align()) == 0;
  c.live = !r.aborted && r.pos >= cfg_.prefix_min_tokens && (cfg_.prefix_live || exact) && m_.snap_live(r.slot) ? r.pos : -1;
  if (c.live < 0 && c.snaps.empty()) pc_evict(r.slot);  // nothing to continue from: the pages go back
}

// The snapshot of slot c the store gives up first: not the newest one and not the newest two marks; of the rest, the one
// whose removal leaves the smallest gap relative to its distance from the newest (so snapshots thin out geometrically
// away from where the sequence is: an edit near its end recomputes little, one near its start up to about its distance).
size_t BatchEngine::pc_victim(const SlotCache &c) const {
  const size_t k = pc_spare(c);
  return k < c.snaps.size() ? k : 0;  // every one kept: the oldest
}

// The same, or c.snaps.size() when every one is kept.
size_t BatchEngine::pc_spare(const SlotCache &c) const {
  const size_t n = c.snaps.size();
  if (n <= 1) return n;
  std::vector<bool> keep(n, false);
  keep[n - 1] = true;
  for (size_t i = n, marks = 0; i-- > 0 && marks < 2;)
    if (c.snaps[i].mark) keep[i] = true, ++marks;
  const double tip = static_cast<double>(c.snaps[n - 1].pos);
  size_t best = n;
  double cost = 1e300;
  for (size_t i = 0; i + 1 < n; ++i) {
    if (keep[i]) continue;
    const double lo = i > 0 ? static_cast<double>(c.snaps[i - 1].pos) : 0.0, hi = static_cast<double>(c.snaps[i + 1].pos);
    const double v = (hi - lo) / (tip - lo + 1.0);
    if (v < cost) cost = v, best = i;
  }
  return best;
}

// prefix_slot_reserve: another slot's newest snapshot (the furthest point its sequence continues from: on a parked slot
// with prefix_mark_last its prompt's last aligned call end, where the next turn resumes) is kept; one per slot, so a
// store of more than twice the slots always leaves the asking slot room. Its own snapshots are never reserved against it.
bool BatchEngine::pc_reserved(int slot, size_t k, int current) const {
  if (!cfg_.prefix_slot_reserve || slot == current) return false;
  const SlotCache &c = pc_[static_cast<size_t>(slot)];
  size_t j = c.snaps.size();
  if (!busy(slot) && c.pend > 0) {  // (a drafter: a state at p continues only a prompt that matches token p too)
    const bool strict = m_.prefix_strict();
    while (j > 0 && (strict ? c.snaps[j - 1].pos >= c.pend : c.snaps[j - 1].pos > c.pend)) --j;
  }
  return j > 0 && k == j - 1;
}

bool BatchEngine::pc_free_one(int current, bool mark) {
  // a full store gives up a plain (unmarked) snapshot first: of the least recently used slot (the asking slot last), not
  // a slot's newest unless no other is left. A plain snapshot never displaces a marked one (the next turns' resume points)
  {
    int vs = -1;
    size_t vk = 0;
    int vlevel = 9;
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      for (size_t k = 0; k < c.snaps.size(); ++k) {
        if (c.snaps[k].mark || pc_reserved(s, k, current)) continue;
        const int level = (k + 1 == c.snaps.size() ? 2 : 0) + (s == current ? 1 : 0);
        const bool better = vs < 0 || level < vlevel || (level == vlevel && c.tick < pc_[static_cast<size_t>(vs)].tick);
        if (better) vs = s, vk = k, vlevel = level;
      }
    }
    if (vs >= 0) {
      SlotCache &c = pc_[static_cast<size_t>(vs)];
      // the slot's last snapshot is its resume point; written to NVMe before it goes (pc_evict below finds none left)
      if (vk + 1 == c.snaps.size() && c.live < 0 && !busy(vs)) pc_tier2_write(vs, c.hist, c.media_spans);
      m_.snap_free(c.snaps[vk].id);
      c.snaps.erase(c.snaps.begin() + static_cast<std::ptrdiff_t>(vk));
      --pc_count_;
      if (c.snaps.empty() && c.live < 0 && !busy(vs)) pc_evict(vs);
      return true;
    }
  }
  if (!mark) {
    // every one held is a mark: a plain snapshot takes the place of one that thinning would drop next (pc_spare: none of a slot's newest
    // two marks, nor its newest), of the least recently used slot. Else a store full of old turns refuses every chunk's snapshot, and
    // a prompt that is cancelled or shared half way starts over from its last turn.
    int vs = -1;
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      const size_t k = pc_spare(c);
      if (k >= c.snaps.size() || pc_reserved(s, k, current)) continue;
      if (vs < 0 || (s != current && (vs == current || c.tick < pc_[static_cast<size_t>(vs)].tick))) vs = s;
    }
    if (vs < 0) return false;
    SlotCache &c = pc_[static_cast<size_t>(vs)];
    const size_t k = pc_spare(c);
    m_.snap_free(c.snaps[k].id);
    c.snaps.erase(c.snaps.begin() + static_cast<std::ptrdiff_t>(k));
    --pc_count_;
    return true;
  }
  // the snapshot slot s gives up (pc_victim; with prefix_slot_reserve the oldest unreserved one when that is reserved);
  // n = none it may give
  auto pick = [&](int s) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    size_t k = pc_victim(c);
    if (!pc_reserved(s, k, current)) return k;
    for (k = 0; k < c.snaps.size(); ++k)
      if (!pc_reserved(s, k, current)) return k;
    return c.snaps.size();
  };
  int victim = -1;
  for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    if (c.snaps.empty() || pick(s) >= c.snaps.size()) continue;
    // the least recently used slot; the slot asking only when no other holds a snapshot
    const bool better = victim < 0 || (s != current && (victim == current || c.tick < pc_[static_cast<size_t>(victim)].tick));
    if (better) victim = s;
  }
  if (victim < 0) return false;
  SlotCache &c = pc_[static_cast<size_t>(victim)];
  const size_t k = pick(victim);
  if (k + 1 == c.snaps.size() && c.live < 0 && !busy(victim)) pc_tier2_write(victim, c.hist, c.media_spans);  // as above
  m_.snap_free(c.snaps[k].id);
  c.snaps.erase(c.snaps.begin() + static_cast<std::ptrdiff_t>(k));
  --pc_count_;
  if (c.snaps.empty() && c.live < 0 && !busy(victim)) pc_evict(victim);
  return true;
}

void BatchEngine::pc_snapshot(int slot, int64_t pos, bool mark, bool inside) {
  constexpr size_t kSlotSnaps = 8;  // per slot: what pc_victim thins down to
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  if (!c.snaps.empty() && c.snaps.back().pos >= pos) pc_drop(slot, pos - 1);  // the same position again: the newer state
  auto save = [&] { return inside ? m_.snap_take() : m_.snap_save(slot); };
  int id = save();
  if (id == -2) return;  // nothing captured inside the call
  while (id < 0) {
    if (!pc_free_one(slot, mark)) return;  // nothing it may displace
    id = save();
  }
  c.snaps.push_back({pos, id, mark});
  ++pc_count_;
  while (c.snaps.size() > kSlotSnaps) {
    const size_t k = pc_victim(c);
    m_.snap_free(c.snaps[k].id);
    c.snaps.erase(c.snaps.begin() + static_cast<std::ptrdiff_t>(k));
    --pc_count_;
  }
}

// The never-OOM governor's prefix-cache trim: the least recently used parked slot gives up its cache and its KV
// pages (pc_evict writes the newest snapshot to the Tier-2 spill store first when one is open). Loop thread only.
bool BatchEngine::governor_trim_prefix_cache() {
  if (!pc_on_) return false;
  return pc_evict_lru(-1, -1);
}

bool BatchEngine::pc_evict_lru(int keep_a, int keep_b) {
  int victim = -1;
  for (int s : free_slots_) {
    if (s == keep_a || s == keep_b || m_.kv_held_tokens(s) <= 0) continue;
    if (victim < 0 || pc_[static_cast<size_t>(s)].tick < pc_[static_cast<size_t>(victim)].tick) victim = s;
  }
  if (victim < 0) return false;
  pc_evict(victim);
  return true;
}

// ---- KV lending vs the prefix cache (BatchConfig::lend_park_s / lend_pressure) ----

void BatchEngine::lend_park_timeout() {
  if (!pc_on_ || !kv_shared_ || cfg_.lend_park_s <= 0) return;
  const auto now = clock::now();
  for (int s : free_slots_) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    if (m_.kv_held_tokens(s) <= 0 || !m_.kv_blocks_lend(s) || dsec(now - c.parked).count() < cfg_.lend_park_s) continue;
    std::fprintf(stderr, "engine: KV lending: a parked sequence (slot %d, %lld tokens) dropped after %.0f s parked: its pages go back to the lent experts\n",
                 s, static_cast<long long>(m_.kv_held_tokens(s)), dsec(now - c.parked).count());
    pc_evict(s);
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.lend_park_drops++;
  }
  pc_stats();
}

double BatchEngine::lend_park_wait_s() const {
  if (!pc_on_ || !kv_shared_ || cfg_.lend_park_s <= 0) return -1;
  const auto now = clock::now();
  double w = -1;
  for (int s : free_slots_) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    if (m_.kv_held_tokens(s) <= 0 || !m_.kv_blocks_lend(s)) continue;
    const double left = std::max(0.0, cfg_.lend_park_s - dsec(now - c.parked).count());
    w = w < 0 ? left : std::min(w, left);
  }
  return w;
}

void BatchEngine::lend_pressure(int slot, int64_t tokens, int keep_a, int keep_b) {
  if (!pc_on_ || !kv_shared_ || cfg_.lend_pressure == "kv") return;
  const bool idle_only = cfg_.lend_pressure == "idle";
  const auto now = clock::now();
  while (m_.kv_reserve_lends(slot, tokens)) {
    int victim = -1;
    for (int s : free_slots_) {
      if (s == slot || s == keep_a || s == keep_b || m_.kv_held_tokens(s) <= 0 || !m_.kv_blocks_lend(s)) continue;
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      if (idle_only && dsec(now - c.parked).count() < cfg_.lend_grace_s) continue;
      if (victim < 0 || c.tick < pc_[static_cast<size_t>(victim)].tick) victim = s;
    }
    if (victim < 0) return;
    pc_evict(victim);
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.lend_pressure_drops++;
  }
}

int BatchEngine::tier_for(int64_t n, int64_t rem) const {
  const int64_t margin = std::max<int64_t>(64, 2 * m_.kv_ahead(std::max(m_.draft_depth(1), m_.wide_depth())));
  for (int t = 0; t + 1 < tiers_; ++t) {
    const int64_t L = m_.rope_tier_limit(t);
    if (n + std::max(margin, std::min(rem, L / 4)) <= L) return t;
  }
  return tiers_ - 1;
}

// The longest usable cached prefix of T: a parked slot's live state or any slot's snapshot (src -1: none).
BatchEngine::PcCand BatchEngine::pc_find(const std::vector<int32_t> &T, const std::vector<MediaSpan> &T_spans, int tier) const {
  PcCand best;
  const bool strict = m_.prefix_strict();
  const int64_t TN = static_cast<int64_t>(T.size());
  const int64_t al = std::max(1, m_.snap_align()), chunk = std::max(1, m_.prefill_chunk());
  for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    const Req *b = busy(s);
    if (tiers_ > 1 && c.tier != tier) continue;  // another YaRN tier's rows
    if (b ? c.snaps.empty() : (c.hist.empty() || (c.live < 0 && c.snaps.empty()))) continue;
    const std::vector<MediaSpan> &b_spans = b ? b->params.media_spans : c.media_spans;
    const int64_t L = b ? lcp2(T, T_spans, b->prompt.data(), b->prompt_len, b->out, b_spans, m_.vocab())
                        : lcp2(T, T_spans, c.hist.data(), c.hist.size(), {}, b_spans, m_.vocab());
    // the calls from R keep a cold prefill's numerics (pf_call_rows) unless fewer than snap_align rows are left and
    // the cold run's last call does not start at R; never resume strictly inside a media span
    auto continues = [&](int64_t R) {
      return R >= cfg_.prefix_min_tokens && R < TN && (strict ? R < L : R <= L) &&
             !pos_inside_media_span(T_spans, R) && !pos_inside_media_span(b_spans, R);
    };
    auto usable = [&](int64_t R) { return continues(R) && (TN - R >= al || R == (TN - 1) / chunk * chunk); };
    // prefix_live gives up a cold prefill's numerics for the live state already (its rows past the prompt came from
    // decode steps), so it continues a prompt however few rows follow it; refusing a short follow-up turn re-reads
    // it from an older snapshot, or from position 0 once a full store has given the slot's snapshots up
    auto live_usable = [&](int64_t R) { return cfg_.prefix_live ? continues(R) : usable(R); };
    // ties: a parked slot's live state (nothing to copy), then its snapshot, then a running slot's snapshot
    auto better = [&](int64_t R, int rank) { return best.src < 0 || R > best.R || (R == best.R && rank > best.rank); };
    if (!b && c.live >= 0 && live_usable(c.live) && better(c.live, 2)) best = {s, c.live, -1, 2};
    for (size_t k = c.snaps.size(); k-- > 0;)
      if (usable(c.snaps[k].pos)) {
        if (!m_.snap_continue_ok(c.snaps[k].id, TN)) continue;  // c829: its prompt's row skipping leaves rings this prompt would read empty
        if (better(c.snaps[k].pos, b ? 0 : 1)) best = {s, c.snaps[k].pos, static_cast<int>(k), b ? 0 : 1};
        break;
      }
  }
  // Tier-2: a sequence the RAM tier gave up but NVMe still holds. It loses a tie with anything in RAM (rank -1): the
  // copy back costs a read of the record, so a state already in memory or on a slot is taken first.
  if (spill_on_) {
    const int i = spill_idx_.match(T, tier, cfg_.prefix_min_tokens, m_.vocab(), T_spans);
    if (i >= 0) {
      const model::KvSpillIndex::Entry *e = spill_idx_.get(i);
      if (e && (best.src < 0 || e->pos > best.R)) best = {-2, e->pos, i, -1, e->id};
    }
  }
  return best;
}

// In-flight prefix sharing (BatchConfig::prefix_share). A waiting request whose prompt starts like the prompt a running
// request is still prefilling would be placed before that prefill has left a snapshot, and prefill the common part
// again (N requests on one document: N prefills of it). pc_leader names the running request to wait for and the
// position `cut` (a multiple of snap_align both prompts can be cut at): the leader's snapshot is taken there
// (Req::share_cut: inside its call when the model can, StepModel::snap_inside, so the leader's calls and rows are the
// ones it runs alone; else its call ends there), then the waiting request is placed as any other and forks from it.
// A request arriving while the leader's call over `cut` is already running continues from the call end before it. It
// waits only while that
// saves it at least prefix_min_tokens the leader has not prefilled yet, and only when no cached state would take it
// further than the leader is now (prefill calls run one at a time, so the wait is the time of rows it would have
// prefilled itself). Null: place it now.
BatchEngine::Req *BatchEngine::pc_leader(const std::vector<int32_t> &T, const std::vector<MediaSpan> &T_spans,
                                         int tier, int64_t &cut) const {
  cut = -1;
  if (!pc_on_ || !cfg_.prefix_share) return nullptr;
  const int64_t TN = static_cast<int64_t>(T.size()), al = std::max(1, m_.snap_align());
  const int64_t gain = std::max(1, cfg_.prefix_min_tokens), strict = m_.prefix_strict() ? 1 : 0;
  Req *lead = nullptr;
  for (const auto &up : active_) {
    Req &b = *up;
    const int64_t TB = static_cast<int64_t>(b.prompt.size()), pb = static_cast<int64_t>(b.prefilled);
    if (pb >= TB || b.aborted || (tiers_ > 1 && b.tier != tier)) continue;
    if (m_.snap_min_len() && TN < TB) continue;  // c829: the leader's snapshot of cut only continues a prompt at least as long as the leader's
    if (std::min(TN, TB) - al - pb < gain) continue;  // nothing to gain whatever they share
    const int64_t L = lcp2(T, T_spans, b.prompt.data(), b.prompt_len, b.out, b.params.media_spans, m_.vocab());
    int64_t c = std::min({L - strict, TN - al, TB - al}) / al * al;
    if (pos_inside_media_span(T_spans, c)) c = clamp_before_media_span(T_spans, c) / al * al;
    if (c < cfg_.prefix_min_tokens || c - pb < gain) continue;
    if (c > cut) lead = &b, cut = c;
  }
  if (lead && pc_find(T, T_spans, tier).R > static_cast<int64_t>(lead->prefilled)) lead = nullptr;
  if (!lead) cut = -1;
  return lead;
}

int BatchEngine::place(const std::vector<int32_t> &T, const std::vector<MediaSpan> &T_spans,
                       int64_t need, bool use_cache, int64_t &start, int tier) {
  start = 0;
  if (free_slots_.empty()) return -1;
  if (!pc_on_) {  // the last free slot, a fresh sequence
    const int slot = free_slots_.back();
    if (kv_shared_ && !m_.kv_reserve(slot, need)) return -1;
    free_slots_.pop_back();
    m_.begin(slot);  // a fresh sequence (it drops the slot's pages) ...
    if (tiers_ > 1) m_.set_rope_tier(slot, tier);
    if (kv_shared_ && !m_.kv_reserve(slot, need)) throw std::logic_error("batch engine: pages taken between reserve and begin");  // ... taken again
    m_.note_prompt(slot,static_cast<int64_t>(T.size()),0);
    return slot;
  }
  // 1. the longest usable cached prefix: a parked slot's live state or any slot's snapshot
  PcCand best = use_cache ? pc_find(T, T_spans, tier) : PcCand{};
  const int64_t TN = static_cast<int64_t>(T.size());
  // XEN_PC_LCP_LOG=1 (diagnostic): per placement, every slot's common prefix with the prompt and its snapshots
  // (position, m = a mark), so a re-prefill can be told apart: the snapshot gone (evicted) or the prompt differing earlier
  static const bool lcp_log = util::env_flag("XEN_PC_LCP_LOG");
  if (lcp_log && use_cache) {
    std::string line;
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      const Req *b = busy(s);
      if (b ? c.snaps.empty() : c.hist.empty()) continue;
      const int64_t L = b ? lcp2(T, T_spans, b->prompt.data(), b->prompt_len, b->out, b->params.media_spans, m_.vocab())
                          : lcp2(T, T_spans, c.hist.data(), c.hist.size(), {}, c.media_spans, m_.vocab());
      line += " | slot " + std::to_string(s) + (b ? " running" : " parked") + " lcp=" + std::to_string(L) + " hist=" +
              std::to_string(b ? static_cast<int64_t>(b->prompt_len) : static_cast<int64_t>(c.hist.size())) + " live=" + std::to_string(c.live) + " snaps=";
      for (const Snap &sn : c.snaps) line += std::to_string(sn.pos) + (sn.mark ? "m" : "") + (m_.prefix_tracked(s, sn.id) ? "" : "u") + ",";
    }
    std::fprintf(stderr, "PC_LCP prompt=%lld chosen_src=%d chosen_R=%lld store=%d%s\n", static_cast<long long>(TN), best.src,
                 static_cast<long long>(best.R), pc_count_, line.c_str());
  }
  // 2. where it runs: in place on a parked source when that keeps at least half of what the slot could continue (or no
  //    other slot is free); else a copy into another slot (an empty one first, else the least recently used parked one)
  auto pick_free = [&](int not_this) {
    int pick = -1;
    for (int s : free_slots_) {
      if (s == not_this) continue;
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      const bool empty = c.hist.empty() && c.snaps.empty() && c.live < 0;
      if (pick < 0) {
        pick = s;
        continue;
      }
      const SlotCache &p = pc_[static_cast<size_t>(pick)];
      const bool pempty = p.hist.empty() && p.snaps.empty() && p.live < 0;
      if (empty != pempty) {
        if (empty) pick = s;
      } else if (!empty && c.tick < p.tick) {
        pick = s;
      }
    }
    return pick;
  };
  bool in_place = false, fork = false;
  int dst = -1;
  if (best.src >= 0) {
    const bool parked = is_free(best.src);
    if (parked && (2 * best.R >= pc_tip(best.src) || pick_free(best.src) < 0)) in_place = true;
    else if (best.snap >= 0 && pick_free(best.src) >= 0) fork = true;
    else if (parked) in_place = true;
    if (in_place) dst = best.src;
    else if (fork) dst = pick_free(best.src);
  } else if (best.src == -2) {  // a Tier-2 record: no source slot, it comes onto a free one
    dst = pick_free(-1);
    // chosen is used: the parked sequences evicted below go to Tier-2 first, and the record bound then drops the least
    // recently used record, which must not be the one about to come back
    spill_idx_.touch(best.rec);
  }
  if (dst < 0) {  // no usable prefix: a fresh sequence on an empty slot, else on the least recently used parked one
    best = PcCand{};
    dst = pick_free(-1);
  }
  // 3. pages: positions [0, need) on dst, evicting other parked sequences while the pool is short (the source's too, when
  //    it is not dst); first check that it can work at all, so nothing is evicted for a request that waits anyway. A fork
  //    keeps its source's pages: when that is what the pool lacks, the request runs in place on a parked source or from
  //    position 0 instead (with nothing running, waiting would never end)
  // prefix_fork_unshared: a fork whose pages below R the model shares with the source (StepModel:kv_fork_shares) needs
  // free pages for [R, need) only, and takes them after the fork (today: the whole [0, need) first, then the share lets
  // [0, R) go again - a transient that can evict parked sequences or turn the fork into a cold prefill)
  const bool fork_share = kv_shared_ && cfg_.prefix_fork_unshared && m_.kv_fork_shares();
  auto fits = [&](bool ip, int d, int keep) {
    if (!kv_shared_) return true;
    const int64_t P = std::max(1, m_.kv_page_tokens());
    auto up = [&](int64_t t) { return (t + P - 1) / P * P; };
    int64_t avail = m_.kv_free_tokens();
    for (int s : free_slots_) {
      if (s == keep) continue;
      const int64_t h = m_.kv_held_tokens(s);
      avail += s == d && ip ? std::max<int64_t>(0, h - up(best.R)) : h;
    }
    const int64_t shared = fork_share && keep >= 0 && best.R % P == 0 ? std::min(best.R, up(need)) : 0;  // (keep >= 0: the fork)
    return avail >= up(need) - (ip ? std::min(up(best.R), m_.kv_held_tokens(d)) : shared);
  };
  if (!fits(in_place, dst, fork ? best.src : -1)) {
    if (fork && is_free(best.src) && fits(true, best.src, -1)) {
      fork = false, in_place = true, dst = best.src;
    } else if (best.src != -1) {  // a RAM prefix or a Tier-2 record the pool cannot hold: run cold rather than wait
      best = PcCand{};
      fork = in_place = false;
      dst = pick_free(-1);
      if (!fits(false, dst, -1)) return -1;
    } else {
      return -1;
    }
  }
  const int keep_src = fork ? best.src : -1;
  free_slots_.erase(std::find(free_slots_.begin(), free_slots_.end(), dst));
  SlotCache &dc = pc_[static_cast<size_t>(dst)];
  if (in_place) {
    // Non-pooled models overwrite dst's global pages from best.R onward: spill its deeper prefix first if worth saving.
    if (spill_on_ && !kv_shared_ && !dc.snaps.empty() &&
        dc.snaps.back().pos - best.R >= std::max<int64_t>(1, cfg_.kv_spill_min_tokens))
      pc_tier2_write(dst, dc.hist, dc.media_spans);
    if (kv_shared_) m_.kv_trim(dst, best.R);
    pc_drop(dst, best.R);  // it writes from R on: later snapshots are over pages it overwrites
  } else {
    pc_evict(dst);
    m_.begin(dst);
    if (tiers_ > 1) m_.set_rope_tier(dst, tier);  // a fork's snapshot brings the same tier
  }
  dc.tier = tier;
  dc.hist.clear();
  dc.hist.shrink_to_fit();
  dc.media_spans.clear();
  dc.media_spans.shrink_to_fit();
  dc.live = -1;
  dc.pend = -1;
  dc.tick = ++pc_tick_;
  lend_pressure(dst, need, dst, keep_src);
  // (prefix_fork_unshared: a sharing fork maps [0, R) onto the source's pages first, then reserves the rest)
  const bool late = fork && fork_share && best.R % std::max(1, m_.kv_page_tokens()) == 0;
  if (late) m_.snap_fork(dst, best.src, pc_[static_cast<size_t>(best.src)].snaps[static_cast<size_t>(best.snap)].id);
  while (kv_shared_ && !m_.kv_reserve(dst, need))
    if (!pc_evict_lru(dst, keep_src)) {  // counted free above, so not expected: the slot goes back empty, the request waits
      pc_evict(dst);
      if (late) m_.begin(dst);  // the forked state is dropped with its pages
      free_slots_.push_back(dst);
      return -1;
    }
  if (best.src >= 0) {
    if (in_place && best.snap < 0) m_.resume(dst);
    else if (in_place) m_.snap_restore(dst, pc_[static_cast<size_t>(dst)].snaps[static_cast<size_t>(best.snap)].id);
    else if (!late) m_.snap_fork(dst, best.src, pc_[static_cast<size_t>(best.src)].snaps[static_cast<size_t>(best.snap)].id);
    pc_[static_cast<size_t>(best.src)].tick = pc_tick_;
    start = best.R;
  } else if (best.src == -2 && !pc_tier2_in(best, dst, T, T_spans, tier, start)) {
    best = PcCand{};  // the record's bytes are gone (the cap took them, or a file read failed): the cold prefill runs
  }
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.prefix_queries += static_cast<uint64_t>(TN);
    stats_.prefix_hits += static_cast<uint64_t>(start);
    if (best.src >= 0) (in_place ? (best.snap < 0 ? stats_.prefix_live : stats_.prefix_restores) : stats_.prefix_forks)++;
  }
  static const bool pc_log = util::env_flag("XEN_PF_LOG");
  if (pc_log && best.src >= 0)
    std::fprintf(stderr, "prefix: %lld of %lld prompt tokens from slot %d (%s) into slot %d\n", static_cast<long long>(start),
                 static_cast<long long>(TN), best.src, in_place ? (best.snap < 0 ? "live state" : "snapshot, in place") : "snapshot, copied", dst);
  m_.note_prompt(dst,TN,start);
  return dst;
}

void BatchEngine::loop() {
  // Finish pinning every prefix-cache snapshot host buffer before advertising readiness (/health -> 200) or admitting
  // requests, so on-demand host pinning never races with early GPU copy-engine (bcs) transfers.
  if (pc_on_ && (ready_bits_.load(std::memory_order_relaxed) & kNeedPrepin) != 0) {
    while (true) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) return;
      }
      if (m_.snap_prepin(1) <= 0) break;
    }
    ready_bits_.fetch_and(~kNeedPrepin, std::memory_order_acq_rel);
  }
  std::vector<Submit> submits;
  std::vector<uint64_t> cancels;
  std::vector<int> drops;
  log_at_ = clock::now();
  while (true) {
    {
      std::unique_lock<std::mutex> lk(mu_);
      if (active_.empty() && waiting_.empty() && resume_.empty()) {
        // the model's idle work (KV lending's refills) until it is done or a request arrives;
        // parked sequences past lend_park_s are dropped first (their pages become lendable), and the wait wakes for the next
        bool more = true;
        while (more) {
          lk.unlock();
          lend_park_timeout();
          int n = 0;
          do {
            n = m_.idle_work(kIdleBudget);
            std::lock_guard<std::mutex> l2(mu_);
            if (stop_ || !submits_.empty() || !cancels_.empty() || !drops_.empty()) break;
          } while (n > 0);
          const double w = lend_park_wait_s();
          lk.lock();
          auto wake = [&] { return stop_ || !submits_.empty() || !cancels_.empty() || !drops_.empty(); };
          if (w < 0) {
            // The never-OOM governor's admission gate: while it is held, a waiting request must not be stranded on
            // an unbounded wait. The loop wakes every 20 ms to re-read the flag (the governor clears it when the
            // pressure drops); with the gate open this is the plain unbounded wait it always was.
            if (admission_paused_.load(std::memory_order_acquire)) {
              more = !cv_.wait_for(lk, std::chrono::milliseconds(20), wake);
            } else {
              cv_.wait(lk, wake);
              more = false;
            }
          } else {
            more = !cv_.wait_for(lk, std::chrono::duration<double>(w + 0.05), wake);
          }
        }
      }
      if (stop_) return;
      submits.swap(submits_);
      cancels.swap(cancels_);
      drops.swap(drops_);
    }
    if (!drops.empty()) {  // c809: another engine overwrites these slots' sequences: their parked state and snapshots go (a busy slot is not touched: the caller only asks while nothing runs)
      for (int s : drops)
        if (!busy(s)) pc_evict(s);
      pc_stats();
      drops.clear();
      {
        std::lock_guard<std::mutex> lk(mu_);
        drop_done_ = drop_req_;
      }
      drop_cv_.notify_all();
    }
    events_.clear();
    for (auto &s : submits) waiting_.push_back(std::move(s));
    submits.clear();

    // The never-OOM governor's poll (set_loop_hook): once per loop iteration, on the loop thread, before admission,
    // so a level it decides takes effect in this iteration. A hook that throws is swallowed: the governor must never
    // take the engine down.
    if (loop_hook_) {
      try {
        loop_hook_();
      } catch (const std::exception &e) {
        std::fprintf(stderr, "engine: loop hook threw (%s); ignored\n", e.what());
      } catch (...) {
        std::fprintf(stderr, "engine: loop hook threw; ignored\n");
      }
    }

    // 1. cancels: waiting ones never run; running ones free their slot now.
    for (uint64_t id : cancels) {
      const auto w = std::find_if(waiting_.begin(), waiting_.end(), [&](const Submit &s) { return s.id == id; });
      bool found = false;
      if (w != waiting_.end()) {
        waiting_.erase(w);
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.waiting--;
        stats_.finished_by[static_cast<int>(Finish::cancelled)]++;
        found = true;
      } else {
        for (size_t i = 0; i < active_.size(); ++i)
          if (active_[i]->id == id) {
            if (pf_group_leave(id)) {
            } else if (pf_pend_.active && pf_pend_.id == id) {  // its split prefill call ends here
              m_.prefill_abort();
              pf_pend_.active = false;
              active_[i]->aborted = true;  // its live state is undefined (its snapshots stay valid)
            }
            retire(i, Finish::cancelled);
            found = true;
            break;
          }
        // a preempted request waiting to resume
        for (auto it = resume_.begin(); !found && it != resume_.end(); ++it)
          if ((*it)->id == id) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.waiting--;
            stats_.finished_by[static_cast<int>(Finish::cancelled)]++;
            stats_.e2e.observe(dsec(clock::now() - (*it)->t_submit).count());
            resume_.erase(it);
            found = true;
            break;
          }
      }
      if (found) {
        Event e;
        e.id = id;
        e.finish = Finish::cancelled;
        events_.push_back(std::move(e));
      }
    }
    cancels.clear();

    // 2. queue deadline, then admission into free slots
    {
      const auto now = clock::now();
      const auto late = admission_expired(waiting_, cfg_.admission, [&](const Submit &s) { return dsec(now - s.t_submit).count(); });
      for (auto it = late.rbegin(); it != late.rend(); ++it) {
        Event e;
        e.id = waiting_[*it].id;
        e.finish = Finish::expired;
        e.error = "queue deadline exceeded";
        events_.push_back(std::move(e));
        waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(*it));
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.waiting--;
        stats_.finished_by[static_cast<int>(Finish::expired)]++;
      }
    }
    // a shared KV pool admits a request only when its prompt's pages (+ headroom for its first token and
    // drafts) are free; preempted requests resume first, oldest preemption first. place() picks the slot and
    // continues a cached prefix of the prompt (prefilled = pos = the tokens already on the slot).
    auto pf_need = [&](size_t prompt) { return std::min<int64_t>(m_.capacity(), static_cast<int64_t>(prompt) + m_.max_rows()); };
    bool kv_blocked = false;
    while (!resume_.empty() && !free_slots_.empty()) {
      Req &r = *resume_.front();
      int64_t start = 0;
      const bool lps = !r.resumed && r.params.prompt_logprobs >= 0;  // preempted inside its prompt: every row's logprobs again
      const int tier = tier_for(static_cast<int64_t>(r.prompt.size()), r.params.max_tokens - r.generated);
      const int slot = place(r.prompt, r.params.media_spans, pf_need(r.prompt.size()), !lps && !r.no_cache, start, tier);
      if (slot < 0) {
        kv_blocked = true;
        break;
      }
      r.slot = slot;
      r.tier = tier;
      r.prefilled = static_cast<size_t>(start);
      r.pos = start;
      if (!r.resumed) r.cached = static_cast<size_t>(start);  // preempted inside its prompt: its first token comes from this prefill
      report_prompt(r);
      active_.push_back(std::move(resume_.front()));
      resume_.pop_front();
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.waiting--;
      stats_.running = static_cast<uint32_t>(active_.size());
    }
    // In-flight prefix sharing (pc_leader): the requests still waiting for a running request's prefix keep waiting (a
    // free slot stays theirs), the others are released; each leader's next cut is the nearest one waited for.
    size_t nheld = 0;
    for (auto &a : active_) a->share_cut = -1;
    for (Submit &w : waiting_) {
      if (!w.held) continue;
      Req *b = nullptr;
      for (auto &a : active_)
        if (a->id == w.hold_id) b = a.get();
      if (b && !b->aborted && static_cast<int64_t>(b->prefilled) < w.hold_len) {
        b->share_cut = b->share_cut < 0 ? w.hold_len : std::min(b->share_cut, w.hold_len);
        ++nheld;
      } else {
        w.held = false;
      }
    }
    // the waiting requests admission picks from (queue order): the ones not held
    struct Elig {
      const std::deque<Submit> &q;
      std::vector<size_t> idx;
      const Submit &operator[](size_t i) const { return q[idx[i]]; }
      size_t size() const { return idx.size(); }
    } elig{waiting_, {}};
    for (size_t i = 0; i < waiting_.size(); ++i)
      if (!waiting_[i].held) elig.idx.push_back(i);
    // the never-OOM governor's admission gate: while paused and at least one request is already running, no
    // additional waiting request takes a free slot (queue order and deadlines stay intact while running requests
    // finish). Deadlock-free invariant: when idle (active_.empty()), first shed reclaimable prefix-cache snapshots
    // and ALWAYS allow admitting request #1 so an idle server under RED pressure never deadlocks at 0 running.
    const bool admit_paused = admission_paused_.load(std::memory_order_acquire);
    if (admit_paused && active_.empty() && elig.size() > 0) governor_trim_prefix_cache();
    while (!kv_blocked && !util::should_block_admission(admit_paused, active_.size()) && resume_.empty() && elig.size() > 0 && free_slots_.size() > nheld) {
      const auto now = clock::now();
      const size_t ke = admission_pick(
          elig, cfg_.admission, [](const Submit &s) { return s.params.max_tokens; },
          [&](const Submit &s) { return dsec(now - s.t_submit).count(); });
      const size_t k = elig.idx[ke];
      int slot = -1, tier = 0;
      int64_t start = 0;
      {
        Submit &w = waiting_[k];
        const bool bad_w = w.prompt.empty() || static_cast<int64_t>(w.prompt.size()) >= m_.capacity() || w.params.max_tokens <= 0 ||
                           (w.params.prompt_logprobs >= 0 && !m_.prompt_logprobs());
        if (!bad_w) {
          // prompt logprobs need every prompt row's logits: no cached prefix
          tier = tier_for(static_cast<int64_t>(w.prompt.size()), w.params.max_tokens);
          int64_t cut = -1;
          if (Req *b = w.params.prompt_logprobs < 0 ? pc_leader(w.prompt, w.params.media_spans, tier, cut) : nullptr) {
            w.held = true;  // it waits for b's prefill to pass `cut`; the requests behind it go on
            w.hold_id = b->id;
            w.hold_len = cut;
            b->share_cut = b->share_cut < 0 ? cut : std::min(b->share_cut, cut);
            ++nheld;
            elig.idx.erase(elig.idx.begin() + static_cast<std::ptrdiff_t>(ke));
            static const bool hold_log = util::env_flag("XEN_PF_LOG");
            if (hold_log)
              std::fprintf(stderr, "prefix: request %llu waits for request %llu's prefill to reach %lld of its %zu prompt tokens (at %zu)\n",
                           static_cast<unsigned long long>(w.id), static_cast<unsigned long long>(b->id), static_cast<long long>(cut), w.prompt.size(), b->prefilled);
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.prefix_holds++;
            continue;
          }
          slot = place(w.prompt, w.params.media_spans, pf_need(w.prompt.size()), w.params.prompt_logprobs < 0, start, tier);
          if (slot < 0) break;  // waits for pages (the pick stays first)
        }
      }
      Submit s = std::move(waiting_[k]);
      waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(k));
      elig.idx.erase(elig.idx.begin() + static_cast<std::ptrdiff_t>(ke));
      for (size_t &x : elig.idx) x -= x > k;
      {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.waiting--;
        stats_.queue_time.observe(dsec(now - s.t_submit).count());
      }
      if (slot < 0) {  // a request that cannot run
        Event e;
        e.id = s.id;
        e.finish = s.params.max_tokens <= 0 ? Finish::length : Finish::error;
        if (e.finish == Finish::error) {
          const bool no_lp = s.params.prompt_logprobs >= 0 && !m_.prompt_logprobs();
          e.error_status = 400;
          e.error = no_lp ? "this engine cannot return prompt logprobs"
                          : "This model's maximum context length is " + std::to_string(m_.capacity()) + " tokens. Your prompt has " +
                                std::to_string(s.prompt.size()) + " tokens, which does not fit.";
        }
        events_.push_back(std::move(e));
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.finished_by[static_cast<int>(e.finish)]++;
        continue;
      }
      auto r = std::make_unique<Req>();
      r->id = s.id;
      r->prompt = std::move(s.prompt);
      r->params = s.params;
      // greedy requests with logprobs stay on the device's pick when the model computes logprobs itself
      r->host = !r->params.greedy() || (r->params.logprobs >= 0 && !m_.device_logprobs());
      if (!r->params.greedy()) {
        const int64_t V = m_.vocab();
        if (std::any_of(r->prompt.begin(), r->prompt.end(), [V](int32_t t) { return t >= V; })) {  // image ids
          std::vector<int32_t> ids;
          ids.reserve(r->prompt.size());
          for (const int32_t t : r->prompt)
            if (t < V) ids.push_back(t);
            else if (const int32_t mt = media_lp(t); mt >= 0) ids.push_back(mt);
          r->sampler = std::make_unique<Sampler>(r->params, ids);
        } else {
          r->sampler = std::make_unique<Sampler>(r->params, r->prompt);
        }
      }
      if (r->params.constraint) r->constraint = r->params.constraint->start();
      // The thinking budget starts counting with this request's first output token (BatchConfig::thinking_budget; -1 =
      // the request does not start inside its reasoning block, the feature is off, or there is nothing to close it with).
      {
        const int32_t tb = r->params.thinking_budget == -2 ? cfg_.thinking_budget : r->params.thinking_budget;  // per request
        r->think_left = think_on() && r->params.reasoning_open && tb >= 0 ? tb : -1;
      }
      if (r->params.prompt_logprobs >= 0) {
        r->prompt_lps.resize(r->prompt.size());
        r->prompt_lps[0].logprob = std::numeric_limits<float>::quiet_NaN();
      }
      r->slot = slot;
      r->tier = tier;
      r->prefilled = static_cast<size_t>(start);
      r->cached = static_cast<size_t>(start);
      r->pos = start;
      r->prompt_len = r->prompt.size();
      if (cfg_.burst_edit) {
        r->burst_drafter = std::make_unique<SuffixDrafterV5>();
        r->burst_drafter->reset(r->prompt.data(), r->prompt.size());
        r->burst_tree = false;
        r->burst_src = -1;
      }
      if (cfg_.lookup > 0 || cfg_.copy_lookup) {  // the lookup's history starts from the prompt (a resumed request's holds its output too)
        r->lk_hist = r->prompt;
        r->lk_idx.clear();
        r->lk_indexed = 0;
        r->lk_pend.clear();
        r->lk_used = false;
        r->cp_tab.clear();
        r->cp_indexed = 0;
        r->cp_src = -1;
        r->cp_streak = 0;
        r->cp_last_acc = 0;
        r->cp_cool = 0;
      }
      r->t_submit = s.t_submit;
      r->t_admit = now;
      report_prompt(*r);
      active_.push_back(std::move(r));
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.running = static_cast<uint32_t>(active_.size());
    }

    TtftHistogram ttft_add, prefill_add;
    uint64_t prompt_add = 0, gen_add = 0;
    bool burst_skip = false;  // a burst prefill call ran in step 3: no decode step this iteration (step 4)
    std::vector<std::pair<size_t, Finish>> done;  // (active index, reason), applied after the step

    // 3. one prefill call: the request with the fewest prompt tokens left (ties: the earliest
    //    admitted); sized to the stall budget while other requests decode
    {
      size_t best = active_.size();
      bool decoding = false;
      for (size_t i = 0; i < active_.size(); ++i) {
        const Req &r = *active_[i];
        if (r.prefilled == r.prompt.size()) {
          decoding |= r.next >= 0;
          continue;
        }
        if (best == active_.size()) best = i;
        else {
          const Req &b = *active_[best];
          const size_t lr = r.prompt.size() - r.prefilled, lb = b.prompt.size() - b.prefilled;
          if (lr < lb || (lr == lb && r.t_admit < b.t_admit)) best = i;
        }
      }
      // Burst admission (BatchConfig::pf_burst_min): many waiting short prompts while others decode run back to back, as
      // when nothing decodes, for at most pf_burst_ms since the last decode step. The next decode step follows after that.
      bool burst_on = false;
      if (decoding && cfg_.pf_burst_min > 0 && best < active_.size() && !pf_pend_.active) {
        int npf = 0;
        for (const auto &q : active_) npf += q->prefilled < q->prompt.size();
        const Req &b = *active_[best];
        if (npf >= cfg_.pf_burst_min && static_cast<int64_t>(b.prompt.size() - b.prefilled) <= cfg_.pf_burst_rows && b.params.prompt_logprobs < 0 &&
            last_step_end_ != clock::time_point{} && dsec(clock::now() - last_step_end_).count() * 1e3 < cfg_.pf_burst_ms) {
          // pf_group_ms: the next call must also fit in what is left of pf_burst_ms (a call is not interruptible, so the
          // flag alone only checks before it starts); a waiting group's call is predicted at pf_group_ms
          bool fits = true;
          if (cfg_.pf_group_ms > 0) {
            const auto [fa, fb] = pf_fit();
            double pred = fa + fb * static_cast<double>(std::min<int64_t>(static_cast<int64_t>(b.prompt.size() - b.prefilled), m_.prefill_chunk()));
            if (npf >= 2) pred = std::max(pred, cfg_.pf_group_ms);
            fits = dsec(clock::now() - last_step_end_).count() * 1e3 + pred <= cfg_.pf_burst_ms;
          }
          if (fits) {
            burst_on = true;
            decoding = false;
          }
        }
      }
      // The call's tail: the prompt's position advances; the last prompt row gives the first token.
      // ms: the model's call alone (the parts' sum of a split call). The first token's sampling and the first drafts
      // below are not prefill rows, so they stay out of the fit.
      // pre: a member of a call for several requests - its first token was read with the other members'
      // (pf_group_read), before the first member's first drafts reuse the head; such a call's time is not a sample of the fit.
      auto complete = [&](size_t i, int n, size_t depth, bool rows_lp, std::pair<double, double> fit, clock::time_point t0, double ms, int parts,
                          PfPending::Member *pre = nullptr) {
        const auto t_tail = clock::now();
        Req &r = *active_[i];
        r.prefilled += static_cast<size_t>(n);
        r.pos += n;
        // the cut's snapshot captured inside this call (before the call end's: positions ascend)
        if (r.snap_armed > 0) {
          if (pc_on_ && r.snap_armed >= cfg_.prefix_min_tokens) pc_snapshot(r.slot, r.snap_armed, r.snap_armed == pc_cut(r), true);
          r.snap_armed = -1;
        }
        // a snapshot of the sequence state after every call that ends at a multiple of the model's snap_align
        // (the prefix cache keeps the useful ones); a mark when the call ends at the request's cut (pc_cut) or ends its
        // prompt
        if (const int64_t e = static_cast<int64_t>(r.prefilled), al = std::max(1, m_.snap_align());
            pc_on_ && e >= cfg_.prefix_min_tokens && e % al == 0 && !pos_inside_media_span(r.params.media_spans, e))
          pc_snapshot(r.slot, e, r.prefilled == r.prompt.size() || e == pc_cut(r) ||
                                     (cfg_.prefix_mark_last && e == (static_cast<int64_t>(r.prompt.size()) - 1) / al * al));
        // prompt tokens counted once (a recompute after a preemption is not new prompt input)
        if (const size_t hi = std::min(r.prefilled, r.prompt_len); hi > r.prompt_counted) {
          prompt_add += static_cast<uint64_t>(hi - r.prompt_counted);
          r.prompt_counted = hi;
        }
        if (r.prefilled < r.prompt.size()) report_prompt(r);
        if (r.prefilled == r.prompt.size()) {  // the prompt's last row gives the first token
          Event e;
          e.id = r.id;
          bool gpu_pf_sampled = false;
          int32_t gpu_pf_tok = -1;
          if (!pre && r.host && m_.device_sample() && !r.constraint && r.params.logprobs < 0 && r.sampler &&
              r.sampler->gpu_sample_ok()) {
            const auto &sp = r.sampler->params();
            StepModel::GpuSampleReq greq{sp.temperature, sp.top_p, sp.top_k, sp.min_p,
                                         r.sampler->key(), r.sampler->n_out(), r.sampler->coupled()};
            gpu_pf_sampled = m_.prefill_sample_gpu(greq, gpu_pf_tok);
          }
          std::vector<float> row;
          if (pre) row = std::move(pre->row);
          else if (r.host && !gpu_pf_sampled) m_.prefill_logits(row);
          std::vector<Pick> pk(1);
          pk[0].r = &r;
          pk[0].row = (r.host && !gpu_pf_sampled) ? row.data() : nullptr;
          pk[0].tok = gpu_pf_sampled ? gpu_pf_tok : (pre ? pre->tok : m_.prefill_pick());  // greedy requests keep the device's pick
          if (r.host && !gpu_pf_sampled) sample_rows(pk);
          else if (pre && pre->has_lp) {
            pk[0].lp = std::move(pre->lp);
            pk[0].has_lp = true;
          } else if (!pre && r.params.logprobs >= 0) {
            m_.prefill_logprobs(pk[0].tok, r.params.logprobs, pk[0].lp);
            pk[0].has_lp = true;
          }
          if (!r.prompt_lps.empty()) e.prompt_logprobs = std::move(r.prompt_lps);
          if (!r.resumed) e.cached_tokens = static_cast<int32_t>(r.cached);
          const bool th_forced = think_pending(r);  // a thinking close queued before the prompt's end (a 1-token budget)
          const int32_t th_tok = think_take(r, pk[0].tok);
          pk[0].tok = th_tok;
          const Finish f = emit(r, th_tok, pk[0].has_lp ? &pk[0].lp : nullptr, e, th_forced);
          if (f == Finish::none && think_due(r)) think_cut(r);
          // a first token that does not finish its request goes to the client here (before its first
          // drafts and the other requests' step); TTFT is taken when it is handed over
          const auto t1 = clock::now();
          if (!r.resumed) {
            ttft_add.observe(dsec(t1 - r.t_submit).count());
            prefill_add.observe(dsec(t1 - r.t_admit).count());
          }
          if (f == Finish::none) {
            std::vector<Event> now(1);
            now[0] = std::move(e);
            publish_early(now);
          }
          if (f == Finish::none && m_.draft_depth(1) > 0 && r.think_force.empty()) {
            // the drafts for the step it joins: as many as a step of the decoding requests allows
            int dec_n = 0;
            for (const auto &q : active_) dec_n += q->prefilled == q->prompt.size();
            const auto dn = r.sampler ? r.sampler->draft_noise() : Sampler::DraftNoise{};
            m_.draft_sampling(r.slot, dn.key, dn.pos, dn.inv_t);
            const int first_d = std::max(m_.draft_depth(std::max(1, dec_n)), cfg_.conf_rows ? m_.conf_draft_depth(std::max(1, dec_n)) : 0);
            r.drafts = m_.first_drafts(r.slot, pk[0].tok, first_d, std::max(1, dec_n));
            r.tree = m_.draft_parents(r.slot);
            r.conf = cfg_.conf_rows && r.tree.empty() && !r.drafts.empty() ? m_.draft_probs(r.slot) : std::vector<float>{};
          }
          r.resumed = false;
          ++gen_add;
          if (f != Finish::none) {
            e.finish = f;
            events_.push_back(std::move(e));
            done.push_back({i, f});
          }
        }
        // XEN_PF_LOG=1 (diagnostic): every prefill call, its prediction, the decode gap and the call's tail (the
        // snapshots, the first token and the first drafts)
        static const bool pf_log = util::env_flag("XEN_PF_LOG");
        if (pf_log) {
          std::fprintf(stderr, "pf-call at %.1f rows %d depth %zu decoding %d predicted %.1f took %.1f ms in %d parts; since the last decode step %.1f ms; tail %.1f ms\n",
                       std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(), n, depth, decoding ? 1 : 0, fit.first + fit.second * n, ms, parts,
                       dsec(clock::now() - last_step_end_).count() * 1e3, dsec(clock::now() - t_tail).count() * 1e3);
          if (cfg_.adaptive_prefill) {
            const auto [aa, ab] = adaptive_fit(static_cast<int64_t>(depth));
            std::fprintf(stderr, "  apf rows %d step %.1f fit a %.2f b %.4f budget %d\n",
                         n, decode_step_median_ms(), aa, ab, apf_budget_);
          }
        }
        if (!rows_lp && !pre) {
          record_prefill(n, ms);
          // The adaptive controller's samples are its own budgeted calls (while others decode): a solo or warm-up
          // whole-chunk call or a merged group's time is not a sample of the controller's call size.
          if (cfg_.adaptive_prefill && decoding) record_prefill_adaptive(n, ms, static_cast<int64_t>(depth));
        }
        log_prefill_tokens_ += static_cast<uint64_t>(n);
        log_prefill_s_ += ms * 1e-3;
        ++log_prefill_calls_;
      };
      // the members of a call for several requests complete in the call's order: every first token was read
      // first (pf_group_read), then each member's snapshots, first token and first drafts
      auto finish_group = [&]() {
        pf_group_read();
        bool first = true;
        for (auto &mb : pf_pend_.group) {
          size_t i = active_.size();
          for (size_t k = 0; k < active_.size(); ++k)
            if (active_[k]->id == mb.id) i = k;
          if (i == active_.size()) throw std::logic_error("batch engine: a merged prefill call lost a request");
          complete(i, mb.n, mb.depth, false, pf_pend_.fit, pf_pend_.t0, first ? pf_pend_.ms : 0.0, pf_pend_.parts, &mb);
          first = false;
        }
        pf_pend_.group.clear();
      };
      // XEN_PREFILL_SHARE=s (0<s<1): while other requests decode, prefill gets about s of the loop's wall time (a credit
      // earned at s x loop time and spent by each prefill call / part); unset: one prefill call or part every loop.
      static const double pf_share = [] { const char *v = std::getenv("XEN_PREFILL_SHARE"); return v && *v ? std::atof(v) : 0.0; }();
      const bool pf_shared = decoding && pf_share > 0 && pf_share < 1;
      const auto pf_now = clock::now();
      if (!pf_shared) pf_credit_ms_ = 0;
      else if (pf_loop_t_ != clock::time_point{}) pf_credit_ms_ = std::min(pf_credit_ms_ + pf_share * dsec(pf_now - pf_loop_t_).count() * 1e3, 250.0);
      pf_loop_t_ = pf_now;
      const bool warming = (ready_bits_.load(std::memory_order_relaxed) & kWarming) != 0;
      bool pf_hold = pf_shared && pf_credit_ms_ < 0;
      if (pf_hold) {
      } else if (pf_pend_.active && !pf_pend_.group.empty()) {
        if (!pf_pend_.finished) {  // the next part (all the rest once nothing decodes, except warm-up cold-start splits)
          const auto ta = clock::now();
          pf_pend_.finished = m_.prefill_advance((decoding || warming) ? pf_pend_.layers : m_.prefill_layers());
          pf_pend_.ms += dsec(clock::now() - ta).count() * 1e3;
          ++pf_pend_.parts;
        }
        if (pf_pend_.finished) {
          pf_pend_.active = false;
          finish_group();
        }
      } else if (pf_pend_.active) {
        // the next part of a split call (all the rest once nothing decodes, except warm-up cold-start splits)
        size_t i = active_.size();
        for (size_t k = 0; k < active_.size(); ++k)
          if (active_[k]->id == pf_pend_.id) i = k;
        if (i == active_.size()) throw std::logic_error("batch engine: a split prefill call lost its request");
        const auto ta = clock::now();
        const bool fin = m_.prefill_advance((decoding || warming) ? pf_pend_.layers : m_.prefill_layers());
        pf_pend_.ms += dsec(clock::now() - ta).count() * 1e3;
        static const bool part_log = util::env_flag("XEN_PF_LOG");  // each part of a split call
        if (part_log)
          std::fprintf(stderr, "pf-part at %.1f took %.1f ms%s\n", std::chrono::duration<double, std::milli>(ta.time_since_epoch()).count(),
                       dsec(clock::now() - ta).count() * 1e3, fin ? " (last)" : "");
        ++pf_pend_.parts;
        if (fin) {
          pf_pend_.active = false;
          complete(i, pf_pend_.n, pf_pend_.depth, false, pf_pend_.fit, pf_pend_.t0, pf_pend_.ms, pf_pend_.parts);
        }
      } else if (best < active_.size()) {
        const size_t i = best;
        Req &r = *active_[i];
        try {
        const bool rows_lp = r.params.prompt_logprobs >= 0 && !r.resumed;  // a resumed prompt sent them already
        const int L = m_.prefill_layers();
        // whole calls in parts for every prompt (StepModel:prefill_long_parts)
        const bool long_parts = decoding && !rows_lp && cfg_.prefill_part_ms > 0 && L > 1 && m_.prefill_long_parts();
        // the next call of a request: its rows (the call it runs alone: who else waits changes nothing)
        // The adaptive budget is decided once per loop for the request being scheduled (`r`, below); the other
        // members of a merged call use the same decision's pure value at their own position without moving the state.
        int ad_budget = 0;
        auto call_rows = [&](const Req &q, bool lp_rows) {
        const bool lp_long = decoding && !lp_rows && cfg_.prefill_part_ms > 0 && L > 1 && m_.prefill_long_parts();
        int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(m_.prefill_chunk()), q.prompt.size() - q.prefilled));
        if (decoding && !lp_long) {
          if (!cfg_.adaptive_prefill) n = std::min(n, budget_rows());
          else if (&q == &r) n = std::min(n, ad_budget > 0 ? ad_budget : (ad_budget = adaptive_rows(static_cast<int64_t>(q.prefilled))));
          else n = std::min(n, adaptive_rows_at(static_cast<int64_t>(q.prefilled)));
        }
        if (decoding && !lp_long) {
          // a budgeted call keeps snap_align's rule too (a multiple of it, no tail under it left behind): the model's
          // calls of fewer rows run another GDN path (the chunked scan needs 64-row chunks), which gives other bits than
          // one call
          const int64_t al = std::max(1, m_.snap_align()), rem = static_cast<int64_t>(q.prompt.size() - q.prefilled);
          int64_t nn = n;
          if (al > 1 && nn < rem) {
            nn = std::max(al, nn / al * al);
            if (nn >= rem) nn = rem;
            else if (rem - nn < al) nn = rem - al >= al ? (rem - al) / al * al : rem;
          }
          n = static_cast<int>(nn);
        }
        if (!decoding) {
          n = pf_call_rows(q);
        } else {
          const int64_t p = static_cast<int64_t>(q.prefilled);
          // a call ends where a waiting request continues from (pc_leader), and at the request's cut, unless the model
          // snapshots inside a call (below)
          if (const int64_t h = q.share_cut; h > p && h < p + n && !pc_inside(q)) n = static_cast<int>(h - p);
          if (const int64_t a = pc_cut(q); a > p && a < p + n && !pc_inside(q)) n = static_cast<int>(a - p);
        }
        return n;
        };
        const int n = call_rows(r, rows_lp);
        // the position a request's call of nq rows captures a snapshot at (-1: none)
        auto arm_pos = [&](const Req &q, int nq) -> int64_t {
          if (!pc_inside(q)) return -1;
          const int64_t lo = static_cast<int64_t>(q.prefilled), hi = lo + nq, a = pc_cut(q), h = q.share_cut;
          return h > lo && h < hi ? h : a > lo && a < hi ? a : -1;
        };
        // a cut inside this call: the model captures its snapshot there
        // One position per call: where a waiting request continues from (pc_leader) before the request's own cut. The
        // call itself is the one the request runs alone, so its rows do not depend on who waits for it.
        // EngineConfig::prefill_merge: the other waiting prompts whose whole remaining prompt is the one
        // call they would run alone, with nothing captured inside it, share this call when the model says each may
        // (StepModel::prefill_mergeable); the members' rows are their own calls', so a reply does not depend on who waited.
        std::vector<std::pair<size_t, int>> grp;  // (active index, rows), the best request first
        int grp_rows = 0;                         // the call's rows with the padding
        bool coalesce_hold = false;
        if (const int mmax = std::min(cfg_.prefill_merge, m_.prefill_merge_max()); mmax > 1 && !rows_lp) {
          auto whole = [&](const Req &q, int nq) {
            return static_cast<size_t>(nq) == q.prompt.size() - q.prefilled && arm_pos(q, nq) < 0 && m_.prefill_mergeable(q.slot, q.prompt.data() + q.prefilled, nq);
          };
          if (whole(r, n)) {
            std::vector<size_t> cand;
            bool unmergeable_waiting = false;
            for (size_t k = 0; k < active_.size(); ++k)
              if (k != i && active_[k]->prefilled < active_[k]->prompt.size()) {
                if (active_[k]->params.prompt_logprobs >= 0 && !active_[k]->resumed) unmergeable_waiting = true;
                else cand.push_back(k);
              }
            std::sort(cand.begin(), cand.end(), [&](size_t a, size_t b) {
              const Req &x = *active_[a], &y = *active_[b];
              const size_t lx = x.prompt.size() - x.prefilled, ly = y.prompt.size() - y.prefilled;
              return lx != ly ? lx < ly : x.t_admit != y.t_admit ? x.t_admit < y.t_admit : a < b;
            });
            const int pad = std::max(1, m_.prefill_merge_pad()), cap = m_.prefill_merge_rows();
            int total = n;
            grp.push_back({i, n});
            // pf_group_ms (a burst, or others decoding): a burst's group call is not split into parts (no decode step runs in
            // it) and a group of 16 runs about a second, so its members stop at the predicted time (the sum of their lone calls: a
            // merged call costs about that). Nothing decoding and no burst: no cap.
            const bool gcap = cfg_.pf_group_ms > 0 && (burst_on || decoding);
            const auto gfit = pf_fit();
            // PF_FUSED: a fused call (group lanes) costs about one lone call of the group's total rows (fit.first + fit.second *
            // rows), not the sum of the members' lone calls
            static const bool fused_pred = [] { const char *e = std::getenv("XEN_QWEN38_PF_FUSED"); return e && e[0] == '1'; }();
            // the fit's own slope (about 27 ms + 0.32 ms/row in a probe run's "predicted" column) is what a fused group's rows cost (0.32-0.34 ms/row
            // measured: x13 1027 rows took 337 ms, predicted 352), so the factor is 1 (XEN_PF_FUSED_SCALE overrides; w3's guess of 0.62 let a 250 ms cap pass x13)
            static const double fused_row_scale = [] { const char *e = std::getenv("XEN_PF_FUSED_SCALE"); const double v = e ? std::atof(e) : 0.0; return v > 0.05 && v <= 2.0 ? v : 1.0; }();
            double gms = gfit.first + gfit.second * n;
            bool hit_cap = gcap && gms >= cfg_.pf_group_ms;
            int64_t sum_rows = n;
            for (size_t k : cand) {
              if (static_cast<int>(grp.size()) >= mmax) {
                hit_cap = true;
                break;
              }
              const Req &q = *active_[k];
              const int nq = call_rows(q, false);
              if (gcap) {
                if (fused_pred) {
                  sum_rows += nq;
                  gms = gfit.first + fused_row_scale * gfit.second * static_cast<double>(sum_rows);
                } else {
                  gms += gfit.first + gfit.second * nq;
                }
                if (gms > cfg_.pf_group_ms) break;
              }
              const int at = (total + pad - 1) / pad * pad;
              if (at + nq > cap) {
                hit_cap = true;
                continue;
              }
              if (!whole(q, nq)) {
                unmergeable_waiting = true;
                continue;
              }
              if (gcap) {
                const int64_t next_rows = sum_rows + nq;
                const double next_gms = fused_pred ? (gfit.first + fused_row_scale * gfit.second * static_cast<double>(next_rows))
                                                   : (gms + gfit.first + gfit.second * nq);
                if (next_gms > cfg_.pf_group_ms) {
                  hit_cap = true;
                  break;
                }
                sum_rows = next_rows;
                gms = next_gms;
              }
              grp.push_back({k, nq});
              total = at + nq;
            }
            // Short-prompt prefill coalescing (XEN_PF_COALESCE_MS / XEN_PF_COALESCE_MIN): while other streams decode,
            // briefly hold a small waiting set of short mergeable prompts so staggered arrivals batch into one merged /
            // fused call instead of running lone calls one by one. Never holds when nothing decodes (0 ms at 1u), during
            // burst mode, when any non-mergeable prompt is waiting, or once the target count / group cap / window expires.
            if (decoding && cfg_.pf_coalesce_ms > 0 && m_.slots() >= 2 && !unmergeable_waiting && !hit_cap && total < cap) {
              const int target = std::min(std::max(2, cfg_.pf_coalesce_min), mmax);
              if (static_cast<int>(grp.size()) < target) {
                clock::time_point oldest = r.t_admit;
                for (const auto &[k, _] : grp) oldest = std::min(oldest, active_[k]->t_admit);
                if (dsec(pf_now - oldest).count() * 1e3 < cfg_.pf_coalesce_ms) coalesce_hold = true;
              }
            }
            if (grp.size() < 2 || total > cap) grp.clear();
            grp_rows = total;
          }
        }
        if (coalesce_hold) {
          pf_hold = true;
        } else {
        r.snap_armed = -1;
        if (const int64_t arm = arm_pos(r, n); arm > 0) {
          m_.snap_arm(r.slot, arm);
          r.snap_armed = arm;
        }
        const auto t0 = clock::now();
        const auto fit = pf_fit();
        const size_t depth = r.prefilled;
        const size_t end = r.prefilled + static_cast<size_t>(n);
        const int32_t next = end < r.prompt.size() ? r.prompt[end] : -1;
        // while others decode, a prompt prefilled in this one call (a short prompt) whose call
        // is predicted longer than prefill_part_ms runs in parts of whole layers, a decode step between
        // them (bit-identical to one call). Longer prompts keep their stall-budget calls whole.
        int parts = 1;
        if (decoding && !rows_lp && cfg_.prefill_part_ms > 0 && L > 1 && (long_parts || (r.prefilled == 0 && end == r.prompt.size())))
          parts = std::clamp(static_cast<int>(std::ceil((fit.first + fit.second * n) / cfg_.prefill_part_ms)), 1, L);
        else if (warming && !rows_lp && L > 1 && n > 256)
          // Split large cold-start warm-up prefills into layer parts (draining queues between parts) so a single
          // cold-JIT / oneDNN-verify submission on a desktop GPU never approaches Linux xe's 5 s job_timeout_ms.
          parts = std::min(L, 4);
        if (!grp.empty()) {  // one call for the group, in parts while others decode
          const int total = grp_rows;
          int gparts = 1;
          if (decoding && cfg_.prefill_part_ms > 0 && L > 1)
            gparts = std::clamp(static_cast<int>(std::ceil((fit.first + fit.second * total) / cfg_.prefill_part_ms)), 1, L);
          pf_pend_ = PfPending{};
          pf_pend_.active = true;
          pf_pend_.id = r.id;
          pf_pend_.n = total;
          pf_pend_.layers = (L + gparts - 1) / gparts;
          pf_pend_.fit = fit;
          pf_pend_.t0 = t0;
          std::vector<StepModel::PrefillSeg> segs;
          for (const auto &[k, nq] : grp) {
            Req &q = *active_[k];
            q.snap_armed = -1;
            pf_pend_.group.push_back(PfPending::Member{q.id, nq, q.prefilled});
            segs.push_back(StepModel::PrefillSeg{q.slot, q.prompt.data() + q.prefilled, nq, -1});
          }
          m_.prefill_begin_many(segs);
          pf_pend_.finished = m_.prefill_advance(std::max(1, pf_pend_.layers));
          pf_pend_.ms = dsec(clock::now() - t0).count() * 1e3;
          pf_pend_.parts = 1;
          if (pf_pend_.finished) {
            pf_pend_.active = false;
            finish_group();
          }
        } else if (parts > 1) {
          pf_pend_ = PfPending{};
          pf_pend_.active = true;
          pf_pend_.id = r.id;
          pf_pend_.n = n;
          pf_pend_.depth = depth;
          pf_pend_.layers = (L + parts - 1) / parts;
          pf_pend_.fit = fit;
          pf_pend_.t0 = t0;
          m_.prefill_begin(r.slot, r.prompt.data() + r.prefilled, n, next);
          const bool fin = m_.prefill_advance(pf_pend_.layers);
          pf_pend_.ms = dsec(clock::now() - t0).count() * 1e3;
          if (util::env_flag("XEN_PF_LOG"))  // each part of a split call
            std::fprintf(stderr, "pf-part at %.1f took %.1f ms (first)\n", std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(), pf_pend_.ms);
          pf_pend_.parts = 1;
          if (fin) {
            pf_pend_.active = false;
            complete(i, n, depth, false, fit, t0, pf_pend_.ms, 1);
          }
        } else {
        if (rows_lp && m_.device_logprobs()) {
          const size_t base = r.prefilled;
          const int k = r.params.prompt_logprobs;
          // row j scores prompt token base + j + 1 (the last prompt row scores the first output: none)
          std::vector<int32_t> tg(static_cast<size_t>(n), -1);
          for (int j = 0; j < n; ++j) {
            const size_t p = base + static_cast<size_t>(j) + 1;
            if (p < r.prompt.size()) tg[static_cast<size_t>(j)] = media_lp(r.prompt[p]);
          }
          std::vector<TokenLogprob> all(static_cast<size_t>(n));
          // one many-row head per chunk when the model has it, else a head per 4-row group
          if (m_.prefill_row_logprobs(r.slot, r.prompt.data() + r.prefilled, n, next, tg.data(), k, all.data())) {
            for (int j = 0; j < n; ++j)
              if (tg[static_cast<size_t>(j)] >= 0) r.prompt_lps[base + static_cast<size_t>(j) + 1] = std::move(all[static_cast<size_t>(j)]);
          } else {
          std::vector<int32_t> t;
          std::vector<TokenLogprob> lps;
          m_.prefill_each(r.slot, r.prompt.data() + r.prefilled, n, next, [&](int row0, int rows) {
            t.assign(tg.begin() + row0, tg.begin() + row0 + rows);
            lps.assign(static_cast<size_t>(rows), TokenLogprob{});
            m_.row_logprobs(rows, t.data(), k, lps.data());
            for (int j = 0; j < rows; ++j)
              if (t[static_cast<size_t>(j)] >= 0) r.prompt_lps[base + static_cast<size_t>(row0 + j) + 1] = std::move(lps[static_cast<size_t>(j)]);
          });
          }
        } else if (rows_lp) {
          const size_t base = r.prefilled;
          const int k = r.params.prompt_logprobs;
          m_.prefill_rows(r.slot, r.prompt.data() + r.prefilled, n, next, [&](int row0, int rows, const float *lg) {
            // row j's logits score prompt token base + j + 1 (the last prompt row scores the first output)
            parallel(static_cast<size_t>(rows), [&](size_t j) {
              const size_t p = base + static_cast<size_t>(row0) + j + 1;
              if (p < r.prompt.size() && media_lp(r.prompt[p]) >= 0)
                Sampler::raw_logprobs(lg + j * static_cast<size_t>(m_.vocab()), m_.vocab(), media_lp(r.prompt[p]), k, r.prompt_lps[p]);
            });
          });
        } else {
          m_.prefill(r.slot, r.prompt.data() + r.prefilled, n, next);
        }
        complete(i, n, depth, rows_lp, fit, t0, dsec(clock::now() - t0).count() * 1e3, 1);
        }
        }
        } catch (const util::KvCapacityError &ex) {
          // The model refused this request's call before it touched the device: the slot's position + the call's rows are past
          // the slot's KV. One request's error, never the server's (it used to escape the engine thread: std::terminate).
          m_.prefill_abort();
          pf_pend_ = PfPending{};
          if (!r.no_cache && static_cast<int64_t>(r.prompt.size()) < m_.capacity()) {
            // The prompt itself fits (admission checked), so the slot's state was ahead of what the engine thought (a cached
            // prefix it continued from): drop what the slot held and run the request again from token 0, no cache. The
            // preempted-request path (step 5) takes it back to the waiting list and places it afresh.
            std::fprintf(stderr, "engine: request %llu: %s; its prompt has %zu tokens and fits, so it runs again from token 0 without the prefix cache\n",
                         static_cast<unsigned long long>(r.id), ex.what(), r.prompt.size());
            pc_free_snaps(r.slot);
            SlotCache &c = pc_[static_cast<size_t>(r.slot)];
            c.hist.clear();
            c.live = -1;
            c.pend = -1;
            if (kv_shared_) m_.kv_release(r.slot);
            r.no_cache = true;
            r.preempt = true;
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.kv_state_retries++;
          } else {
            // It cannot fit even from token 0: it ends alone, with the counts; its slot and pages go back (Finish::error: its state is
            // not trusted, pc_park drops it); every other request goes on.
            r.aborted = true;
            Event e;
            e.id = r.id;
            e.finish = Finish::error;
            e.error_status = 400;
            e.error = "This model's maximum context length is " + std::to_string(m_.capacity()) + " tokens per request. Your prompt has " +
                      std::to_string(r.prompt.size()) + " tokens (" + std::to_string(r.prefilled) + " already prefilled; the next call of " +
                      std::to_string(ex.rows()) + " rows starts at position " + std::to_string(ex.pos()) + "), which does not fit.";
            std::fprintf(stderr, "engine: request %llu failed alone: %s\n", static_cast<unsigned long long>(r.id), ex.what());
            events_.push_back(std::move(e));
            done.push_back({i, Finish::error});
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.kv_capacity_errors++;
          }
        } catch (const util::MediaRowsError &ex) {
          // An image of this request could not be encoded when its rows came up, before the call touched the device: it ends
          // alone (Finish::error, as above), every other request goes on.
          m_.prefill_abort();
          pf_pend_ = PfPending{};
          r.aborted = true;
          Event e;
          e.id = r.id;
          e.finish = Finish::error;
          e.error_status = 503;
          e.error = ex.what();
          std::fprintf(stderr, "engine: request %llu failed alone: %s\n", static_cast<unsigned long long>(r.id), ex.what());
          events_.push_back(std::move(e));
          done.push_back({i, Finish::error});
        }
      }
      if (pf_shared && !pf_hold) pf_credit_ms_ -= dsec(clock::now() - pf_now).count() * 1e3;
      if (burst_on && !pf_hold) burst_skip = true;
    }

    // 4. one decode step over every request with a token to feed
    {
      std::vector<size_t> dec;
      for (size_t i = 0; i < active_.size(); ++i) {
        const Req &r = *active_[i];
        const bool finished = std::any_of(done.begin(), done.end(), [&](const auto &d) { return d.first == i; });
        // a request whose prompt completed above joins this step: its first token went out
        // early and its first drafts were made for this step.
        if (!finished && r.prefilled == r.prompt.size() && r.next >= 0 &&
            !std::any_of(events_.begin(), events_.end(), [&](const Event &e) { return e.id == r.id; }))
          dec.push_back(i);
      }
      if (burst_skip) dec.clear();  // burst admission: the next prefill call goes first (BatchConfig::pf_burst_min)
      if (!dec.empty()) dec = kv_ensure(dec, done);  // the step's pages (a shared pool may preempt)
      const bool copy_spec = (cfg_.copy_lookup || cfg_.burst_edit) && dec.size() == 1 && m_.lookup_seg_rows_max() > 1;
      if (!dec.empty() && (m_.draft_depth(1) > 0 || copy_spec)) {
        const auto t0 = clock::now();
        const uint64_t gen0 = gen_add;
        spec_step(dec, done, gen_add);
        step_ms_.push_back(dsec(clock::now() - t0).count() * 1e3);
        if (cfg_.adaptive_prefill) record_step_ms(step_ms_.back());
        last_step_end_ = clock::now();
        // XEN_PF_LOG: every speculative step (rows = sequences in it, tokens = what it produced) beside the pf-call lines
        static const bool spec_log = util::env_flag("XEN_PF_LOG");
        if (spec_log)
          std::fprintf(stderr, "spec-step at %.1f seqs %zu tokens %llu took %.1f ms\n", std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(),
                       dec.size(), static_cast<unsigned long long>(gen_add - gen0), step_ms_.back());
      } else if (!dec.empty()) {
        if ((cfg_.copy_lookup || cfg_.burst_edit) && m_.draft_depth(1) == 0) {
          for (size_t i : dec) {
            active_[i]->drafts.clear();
            active_[i]->lk_used = false;
          }
        }
        std::vector<int> slots;
        std::vector<int32_t> toks;
        bool host = false;
        for (size_t i : dec) {
          slots.push_back(active_[i]->slot);
          toks.push_back(active_[i]->next);
          host |= active_[i]->host;
        }
        const auto t0 = clock::now();
        m_.step(slots, toks.data());
        const int rows = static_cast<int>(dec.size());
        std::vector<int32_t> dev(static_cast<size_t>(rows));
        m_.picks(rows, dev.data());
        static const bool step_log = util::env_flag("XEN_PF_LOG");  // the steps beside the calls
        if (step_log)
          std::fprintf(stderr, "step at %.1f rows %d took %.1f ms\n", std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(), rows,
                       dsec(clock::now() - t0).count() * 1e3);
        bool gpu_sampled = false;
        if (host && m_.device_sample()) {
          bool all_ok = true;
          for (size_t i : dec) {
            const Req &r = *active_[i];
            if (!r.host) continue;
            if (!r.sampler || r.constraint || r.params.logprobs >= 0 || !r.sampler->gpu_sample_ok()) {
              all_ok = false;
              break;
            }
          }
          if (all_ok) {
            std::vector<StepModel::GpuSampleReq> greqs(static_cast<size_t>(rows));
            for (int k = 0; k < rows; ++k) {
              const Req &r = *active_[dec[static_cast<size_t>(k)]];
              auto &g = greqs[static_cast<size_t>(k)];
              if (!r.host || !r.sampler) {
                g.temperature = 0.0f;
              } else {
                const auto &sp = r.sampler->params();
                g.temperature = sp.temperature;
                g.top_p = sp.top_p;
                g.top_k = sp.top_k;
                g.min_p = sp.min_p;
                g.rng_key = r.sampler->key();
                g.rng_pos = r.sampler->n_out();
                g.coupled = r.sampler->coupled();
              }
            }
            gpu_sampled = m_.sample_gpu(rows, greqs.data(), dev.data());
          }
        }
        int cn = 0;  // candidate rows (cands_for), 0 = full rows
        if (host && !gpu_sampled) {
          std::vector<const Req *> hr;
          for (size_t i : dec) hr.push_back(active_[i].get());
          if (const int T = cands_for(hr); T > 0) cn = m_.logits_cands(rows, T, cand_ids_, cand_vals_);
          else m_.logits(rows, logits_);
        }
        std::vector<Pick> pk(static_cast<size_t>(rows));
        std::vector<Pick> hp;  // the host rows
        for (int k = 0; k < rows; ++k) {
          Pick &p = pk[static_cast<size_t>(k)];
          p.r = active_[dec[static_cast<size_t>(k)]].get();
          p.tok = dev[static_cast<size_t>(k)];
          if (!gpu_sampled && p.r->host && cn > 0) {
            p.cid = cand_ids_.data() + static_cast<size_t>(k) * cn;
            p.cval = cand_vals_.data() + static_cast<size_t>(k) * cn;
            p.cn = cn;
          } else if (!gpu_sampled && p.r->host) {
            p.row = logits_.data() + static_cast<size_t>(k) * static_cast<size_t>(m_.vocab());
          }
        }
        if (!gpu_sampled) {
          for (auto &p : pk)
            if (p.r->host) hp.push_back(std::move(p));
          sample_rows(hp);
        }
        if (cn > 0 && std::any_of(hp.begin(), hp.end(), [](const Pick &p) { return p.tok < 0; })) {
          // a kept set left empty (every candidate -inf, nothing drawn): those rows on the full row (sample())
          m_.logits(rows, logits_);
          std::vector<Pick> again;
          std::vector<size_t> at;
          for (size_t h = 0, k = 0; k < pk.size(); ++k) {
            if (!pk[k].r->host) continue;
            if (hp[h].tok < 0) {
              Pick p = std::move(hp[h]);
              p.cn = 0;
              p.row = logits_.data() + k * static_cast<size_t>(m_.vocab());
              again.push_back(std::move(p));
              at.push_back(h);
            }
            ++h;
          }
          sample_rows(again);
          for (size_t i = 0; i < at.size(); ++i) hp[at[i]] = std::move(again[i]);
        }
        if (!gpu_sampled) {
          for (size_t k = 0, h = 0; k < pk.size(); ++k)
            if (pk[k].r->host) pk[k] = std::move(hp[h++]);
        }
        {  // device logprobs of the greedy rows that want them, and of the sampled candidate rows' draws
          std::vector<const Req *> lr(pk.size(), nullptr);
          std::vector<int32_t> lt(dev);
          bool any = false;
          for (size_t k = 0; k < pk.size(); ++k)
            if (pk[k].r->params.logprobs >= 0 && (!pk[k].r->host || (pk[k].cn > 0 && !pk[k].has_lp))) lr[k] = pk[k].r, lt[k] = pk[k].tok, any = true;
          if (any) {
            std::vector<TokenLogprob> lps;
            device_lps(lr, lt.data(), lps);
            for (size_t k = 0; k < pk.size(); ++k)
              if (lr[k]) {
                pk[k].lp = std::move(lps[k]);
                pk[k].has_lp = true;
              }
          }
        }
        step_ms_.push_back(dsec(clock::now() - t0).count() * 1e3);
        if (cfg_.adaptive_prefill) record_step_ms(step_ms_.back());
        last_step_end_ = clock::now();
        std::vector<Event> now;  // the going requests' tokens at once (a finish at the iteration's end)
        for (int k = 0; k < rows; ++k) {
          Pick &p = pk[static_cast<size_t>(k)];
          Req &r = *p.r;
          r.pos += 1;
          Event e;
          e.id = r.id;
          const bool th_forced = think_pending(r);  // the row's pick gives way to an armed thinking close
          const int32_t th_tok = think_take(r, p.tok);
          p.tok = th_tok;
          const Finish f = emit(r, th_tok, p.has_lp ? &p.lp : nullptr, e, th_forced);
          if (f == Finish::none && think_due(r)) think_cut(r);
          ++gen_add;
          e.finish = f;
          if (f == Finish::none) {
            now.push_back(std::move(e));
          } else {
            events_.push_back(std::move(e));
            done.push_back({dec[static_cast<size_t>(k)], f});
          }
        }
        publish_early(now);
      }
    }

    // 5. retire (highest index first so the others stay valid), stats, hand off; the preempted requests leave
    //    their slots for resume_ (the same pass, so every index stays valid)
    {
      std::vector<std::pair<size_t, int>> out;  // (index, 0 retire / 1 preempted)
      for (const auto &d : done) out.push_back({d.first, 0});
      for (size_t i = 0; i < active_.size(); ++i)
        if (active_[i]->preempt) out.push_back({i, 1});
      std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
      std::vector<std::unique_ptr<Req>> pre;
      for (const auto &[i, kind] : out) {
        if (kind == 0) {
          const auto f = std::find_if(done.begin(), done.end(), [&](const auto &d) { return d.first == i; })->second;
          retire(i, f);
          continue;
        }
        auto r = std::move(active_[i]);
        active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(i));
        free_slots_.push_back(r->slot);  // its pages went back in kv_ensure
        r->slot = -1;
        r->preempt = false;
        if (r->generated > 0) {  // recompute the prompt + every emitted token; the next token then comes from that prefill
          r->prompt.resize(r->prompt_len);
          r->prompt.insert(r->prompt.end(), r->out.begin(), r->out.end());
          r->resumed = true;
        }
        r->prompt_lps.clear();
        if (!r->resumed && r->params.prompt_logprobs >= 0) {  // preempted inside its prompt: they are computed again
          r->prompt_lps.resize(r->prompt.size());
          r->prompt_lps[0].logprob = std::numeric_limits<float>::quiet_NaN();
        }
        r->prefilled = 0;
        r->pos = 0;
        r->drafts.clear();
        r->tree.clear();
        pre.push_back(std::move(r));
      }
      // oldest admitted resumes first
      std::sort(pre.begin(), pre.end(), [](const auto &a, const auto &b) { return a->t_admit < b->t_admit; });
      for (auto &r : pre) resume_.push_back(std::move(r));
      if (!pre.empty()) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.preemptions += pre.size();
        stats_.waiting += static_cast<uint32_t>(pre.size());
        stats_.running = static_cast<uint32_t>(active_.size());
      }
    }
    if (kv_shared_ || m_.kv_fill_tokens() >= 0) kv_stats();
    if (pc_on_) pc_stats();
    {
      std::lock_guard<std::mutex> lk(stats_mu_);
      ++stats_.steps;
      stats_.prompt_tokens += prompt_add;
      stats_.generation_tokens += gen_add;
      merge(stats_.ttft, ttft_add);
      merge(stats_.prefill_time, prefill_add);
      merge(stats_.itl, itl_add_);
      itl_add_ = ItlHistogram{};
    }
    if (!events_.empty() && sink_) sink_->on_events(events_.data(), events_.size());

    if (cfg_.log_interval_s > 0) {
      const auto now = clock::now();
      if (dsec(now - log_at_).count() >= cfg_.log_interval_s && (!step_ms_.empty() || log_prefill_tokens_)) {
        std::vector<double> v = step_ms_;
        std::sort(v.begin(), v.end());
        char kvs[96] = "", pcs[256] = "";
        const auto st = stats();
        if (kv_shared_)
          std::snprintf(kvs, sizeof kvs, "; KV pool %lld / %lld tokens used, %llu preemptions", static_cast<long long>(st.kv_used_tokens),
                        static_cast<long long>(st.kv_pool_tokens), static_cast<unsigned long long>(st.preemptions));
        if (pc_on_)  // 
          std::snprintf(pcs, sizeof pcs, "; prefix cache %llu / %llu prompt tokens hit, %u snapshots", static_cast<unsigned long long>(st.prefix_hits),
                        static_cast<unsigned long long>(st.prefix_queries), st.prefix_snapshots);
        if (pc_on_ && spill_on_) {  // the Tier-2 counters in the periodic line (a resume that missed was invisible before)
          const size_t used = std::strlen(pcs);
          std::snprintf(pcs + used, sizeof pcs - used, "; spill %llu saves, %llu restores, %llu prompt tokens from NVMe, %.1f GiB on disk",
                        static_cast<unsigned long long>(st.spill_saves), static_cast<unsigned long long>(st.spill_restores),
                        static_cast<unsigned long long>(st.spill_skipped_tokens), static_cast<double>(st.spill_bytes) / 1073741824.0);
        }
        // host RAM: a growing RSS shows up here long before the kernel's OOM killer ends the process (exit 137, no log)
        char hms[96] = "";
        const util::HostMem hm = util::host_mem();
        if (hm.ok)
          std::snprintf(hms, sizeof hms, "; host RSS %.1f GiB, %.1f / %.1f GiB free", static_cast<double>(util::self_rss()) / 1073741824.0,
                        static_cast<double>(hm.available) / 1073741824.0, static_cast<double>(hm.total) / 1073741824.0);
        std::fprintf(stderr, "engine: %zu running, %zu waiting; %zu decode steps median %.2f ms p90 %.2f; prefill %llu tokens in %llu calls at %.0f tok/s%s%s%s\n",
                     active_.size(), waiting_.size() + resume_.size(), v.size(), v.empty() ? 0.0 : v[v.size() / 2],
                     v.empty() ? 0.0 : v[std::min(v.size() - 1, v.size() * 9 / 10)],
                     static_cast<unsigned long long>(log_prefill_tokens_), static_cast<unsigned long long>(log_prefill_calls_),
                     log_prefill_s_ > 0 ? static_cast<double>(log_prefill_tokens_) / log_prefill_s_ : 0.0, kvs, pcs, hms);
        step_ms_.clear();
        log_prefill_tokens_ = 0;
        log_prefill_s_ = 0;
        log_prefill_calls_ = 0;
        log_at_ = now;
      }
    }
  }
}

}  // namespace xenithium::core
