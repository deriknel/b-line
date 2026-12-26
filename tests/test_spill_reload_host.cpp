// Host-only gate: a request continued from a Tier-2 (NVMe) record gets THAT record's state, never another sequence's.
//
// place() picks the record (pc_find) and reloads it (pc_tier2_in) after evicting the parked sequences it needs room from;
// each eviction writes the evicted sequence to Tier-2 first, and once the index holds --kv-spill-records records every
// write drops the least recently used one: the records behind it move down by one. The reload used the position pc_find
// had seen, so it restored the NEXT record: another conversation's state on the slot. When that record's position was
// past the end of the prompt, the request's prefill read past its prompt (r.prompt.data() + r.prefilled) until its slot
// reached the KV capacity (the 10 Dec "prompt outgrew the KV capacity" exit) or the read left mapped memory (the 11 Dec
// SIGSEGV in Model::pf_start), every loop spending its prefill call on it (the quarter-speed minutes); when it was
// inside the prompt, the answer was computed over the wrong conversation, silently.
//
// A scripted StepModel keeps each slot's whole token history as its "state" (snapshots, Tier-2 records and KV images are
// copies of it) and picks every token from a hash of that history, so a request continued from any other sequence's
// state answers differently; the reference answer is that pure function of the prompt. Its prefill copies the engine's
// rows the way the real model does (R.tokens.assign(tokens, tokens + m)), so a read past the prompt shows under
// AddressSanitizer, and it reserves the pages it writes as the real kv_need does.
//   1. the shift itself (no shared pool): A's record is chosen, the eviction for it writes C and the record bound drops
//      the oldest; the reload must be A's (or, when A itself was dropped, another record that continues the prompt, or a
//      cold prefill), never B's. Once with B's position past the end of the prompt, once inside it.
//   2. a soak with a shared pool small enough to preempt: multi-turn conversations over a common system prefix on 4 slots,
//      3 Tier-2 records; every answer equals the reference, no request is cached past its prompt, the model never
//      refuses a call (Stats::kv_state_retries 0), and preemptions + Tier-2 reloads both happen.
//   3. index.bin is written on the flusher thread (c564), and a restarted engine finds it.
//   4. an index write that fails is counted in the stats while every request is still answered.
//   5. a slow disk at shutdown: the final index is written however long it takes (not abandoned after 8 s).
// No GPU, no checkpoint, no network.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/model/kv_spill.hpp"
#include "xenithium/util/kv_capacity_error.hpp"

namespace core = xenithium::core;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

constexpr int32_t kEos = 0;
constexpr int kVocab = 64;

// The next token after a history: a function of every token in it.
int32_t pick_of(const std::vector<int32_t> &h) {
  uint64_t x = 1469598103934665603ull;
  for (int32_t t : h) x = (x ^ static_cast<uint64_t>(t)) * 1099511628211ull;
  x ^= x >> 29;
  if (x % 61 == 0) return kEos;
  return static_cast<int32_t>(10 + x % 50);
}

// What a correct engine answers: the prompt's pick, then each pick after feeding the previous one.
std::vector<int32_t> reference(const std::vector<int32_t> &prompt, int max_tokens) {
  std::vector<int32_t> h = prompt, out;
  while (static_cast<int>(out.size()) < max_tokens) {
    const int32_t t = pick_of(h);
    out.push_back(t);
    if (t == kEos) break;
    h.push_back(t);
  }
  return out;
}

class SpillModel final : public core::StepModel {
 public:
  SpillModel(int slots, int64_t cap, int64_t pool, bool slot_kv = false)
      : hist_(static_cast<size_t>(slots)), held_(static_cast<size_t>(slots), 0), kv_(static_cast<size_t>(slots)), cap_(cap), pool_(pool), slot_kv_(slot_kv) {}

  int slots() const override { return static_cast<int>(hist_.size()); }
  int64_t capacity() const override { return cap_; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return slots(); }
  int prefill_chunk() const override { return 64; }

  void begin(int s) override {
    std::lock_guard<std::mutex> lk(mu_);
    hist_.at(static_cast<size_t>(s)).clear();
    held_.at(static_cast<size_t>(s)) = 0;
  }
  void prefill(int s, const int32_t *t, int n, int32_t next) override {
    (void)next;
    std::lock_guard<std::mutex> lk(mu_);
    auto &h = hist_.at(static_cast<size_t>(s));
    if (n < 1) throw std::invalid_argument("spill model: prefill of no tokens");
    if (static_cast<int64_t>(h.size()) + n > cap_) throw xenithium::util::KvCapacityError(static_cast<int64_t>(h.size()), n, cap_);
    // the real model's kv_need: the call's pages, from the pool (a runtime_error when it is out ends the server)
    if (!reserve_locked(s, static_cast<int64_t>(h.size()) + n)) throw std::runtime_error("spill model: the KV pool is out of pages");
    std::vector<int32_t> rows;
    rows.assign(t, t + n);  // as Model::pf_start copies the call's tokens (R.tokens.assign)
    for (int32_t v : rows)
      if (v < 0 || v >= kVocab) ++bad_tokens_;  // a row that is not a prompt token: read from past the prompt
    h.insert(h.end(), rows.begin(), rows.end());
    write_kv(s);
    pf_slot_ = s;
    ++prefill_calls_;
  }
  int32_t prefill_pick() override {
    std::lock_guard<std::mutex> lk(mu_);
    return pick_of(hist_.at(static_cast<size_t>(pf_slot_)));
  }
  void prefill_logits(std::vector<float> &row) override {
    row.assign(static_cast<size_t>(kVocab), 0.0f);
    row[static_cast<size_t>(prefill_pick())] = 8.0f;
  }
  void step(const std::vector<int> &sl, const int32_t *t) override {
    std::lock_guard<std::mutex> lk(mu_);
    picks_.clear();
    for (size_t i = 0; i < sl.size(); ++i) {
      auto &h = hist_.at(static_cast<size_t>(sl[i]));
      h.push_back(t[i]);
      write_kv(sl[i]);
      if (pool_ > 0 && static_cast<int64_t>(h.size()) > held_.at(static_cast<size_t>(sl[i]))) ++unreserved_writes_;
      picks_.push_back(pick_of(h));
    }
  }
  void picks(int rows, int32_t *out) override {
    std::lock_guard<std::mutex> lk(mu_);
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i)] = picks_.at(static_cast<size_t>(i));
  }
  void logits(int rows, std::vector<float> &out) override {
    std::lock_guard<std::mutex> lk(mu_);
    out.assign(static_cast<size_t>(rows) * static_cast<size_t>(kVocab), 0.0f);
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i) * static_cast<size_t>(kVocab) + static_cast<size_t>(picks_.at(static_cast<size_t>(i)))] = 8.0f;
  }

  // shared pool (pool > 0): pages of 64 tokens, all or nothing
  int64_t kv_pool_tokens() const override { return pool_; }
  int64_t kv_free_tokens() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return free_locked();
  }
  bool kv_reserve(int s, int64_t tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    return reserve_locked(s, tokens);
  }
  void kv_release(int s) override {
    std::lock_guard<std::mutex> lk(mu_);
    held_.at(static_cast<size_t>(s)) = 0;
  }
  int64_t kv_held_tokens(int s) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return held_.at(static_cast<size_t>(s));
  }
  void kv_trim(int s, int64_t tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t &h = held_.at(static_cast<size_t>(s));
    h = std::min(h, up(tokens));
  }

  // the prefix cache: a snapshot is a copy of the slot's history
  int snap_capacity() const override { return 64; }
  int snap_save(int s) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (snaps_.size() >= 64) return -1;
    const int id = next_snap_++;
    snaps_[id] = hist_.at(static_cast<size_t>(s));
    return id;
  }
  void snap_restore(int s, int id) override {
    std::lock_guard<std::mutex> lk(mu_);
    hist_.at(static_cast<size_t>(s)) = snaps_.at(id);
  }
  void snap_fork(int dst, int src, int id) override {
    std::lock_guard<std::mutex> lk(mu_);
    hist_.at(static_cast<size_t>(dst)) = snaps_.at(id);
    if (dst != src) kv_.at(static_cast<size_t>(dst)) = kv_.at(static_cast<size_t>(src));
  }
  void snap_free(int id) override {
    std::lock_guard<std::mutex> lk(mu_);
    snaps_.erase(id);
  }

  // Tier-2: records keyed like the real store; a snapshot record holds the history, a KV record the positions it covers
  // slot_kv: fixed per-slot KV that the snapshot record does not hold (hy41, dory2); the KV record carries the history
  bool spill_on() const override { return true; }
  bool spill_kv_record() const override { return pool_ > 0 || (slot_kv_ && kv_record_); }
  void set_kv_record(bool on) { kv_record_ = on; }  // off: the records an engine without spill_kv_record() wrote
  uint64_t snap_spill(int s, int id) override {
    (void)s;
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = snaps_.find(id);
    if (it == snaps_.end()) return 0;
    const uint64_t key = ++next_key_;
    disk_snap_[key] = it->second;
    return key;
  }
  uint64_t kv_spill(int s, int64_t tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (held_.at(static_cast<size_t>(s)) < up(tokens) && pool_ > 0) return 0;
    const uint64_t key = ++next_key_;
    disk_kv_[key] = tokens;
    const auto &k = kv_.at(static_cast<size_t>(s));
    disk_img_[key].assign(k.begin(), k.begin() + std::min<int64_t>(tokens, static_cast<int64_t>(k.size())));
    return key;
  }
  bool kv_restore(int s, uint64_t key, int64_t tokens) override {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = disk_kv_.find(key);
    if (it == disk_kv_.end() || it->second != tokens) return false;
    if (pool_ > 0 && held_.at(static_cast<size_t>(s)) < up(tokens)) ++unreserved_writes_;  // the caller reserves them first
    const auto &img = disk_img_.at(key);
    auto &k = kv_.at(static_cast<size_t>(s));
    if (k.size() < img.size()) k.resize(img.size());
    std::copy(img.begin(), img.end(), k.begin());
    return true;
  }
  bool snap_restore_disk(int s, uint64_t key) override {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = disk_snap_.find(key);
    if (it == disk_snap_.end()) return false;
    hist_.at(static_cast<size_t>(s)) = slot_kv_ ? read_kv(s, it->second.size()) : it->second;
    ++disk_reloads_;
    return true;
  }
  void spill_drop(uint64_t kv_key, uint64_t snap_key) override {
    std::lock_guard<std::mutex> lk(mu_);
    disk_kv_.erase(kv_key);
    disk_img_.erase(kv_key);
    disk_snap_.erase(snap_key);
  }
  bool spill_has(uint64_t key) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return disk_snap_.count(key) > 0 || disk_kv_.count(key) > 0;
  }

  int bad_tokens() const {
    std::lock_guard<std::mutex> lk(mu_);
    return bad_tokens_;
  }
  int unreserved_writes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return unreserved_writes_;
  }
  int disk_reloads() const {
    std::lock_guard<std::mutex> lk(mu_);
    return disk_reloads_;
  }

 private:
  void write_kv(int s) {  // the history's tokens at their positions, over what an earlier sequence left there
    const auto &h = hist_.at(static_cast<size_t>(s));
    auto &k = kv_.at(static_cast<size_t>(s));
    if (k.size() < h.size()) k.resize(h.size());
    std::copy(h.begin(), h.end(), k.begin());
  }
  std::vector<int32_t> read_kv(int s, size_t n) const {
    std::vector<int32_t> h = kv_.at(static_cast<size_t>(s));
    h.resize(n);
    return h;
  }
  static int64_t up(int64_t t) { return (t + 63) / 64 * 64; }
  int64_t free_locked() const {
    int64_t used = 0;
    for (int64_t h : held_) used += h;
    return pool_ - used;
  }
  bool reserve_locked(int s, int64_t tokens) {
    if (pool_ <= 0) return true;
    if (tokens > cap_) return false;
    int64_t &h = held_.at(static_cast<size_t>(s));
    if (up(tokens) <= h) return true;
    if (up(tokens) - h > free_locked()) return false;
    h = up(tokens);
    return true;
  }

  mutable std::mutex mu_;
  std::vector<std::vector<int32_t>> hist_;
  std::vector<int64_t> held_;
  std::vector<std::vector<int32_t>> kv_;  // what each slot's KV memory holds by position; begin() leaves it, as a real slot's
  int64_t cap_, pool_;
  bool slot_kv_, kv_record_ = true;
  int pf_slot_ = 0;
  std::vector<int32_t> picks_;
  std::map<int, std::vector<int32_t>> snaps_;
  int next_snap_ = 0;
  std::map<uint64_t, std::vector<int32_t>> disk_snap_;
  std::map<uint64_t, int64_t> disk_kv_;
  std::map<uint64_t, std::vector<int32_t>> disk_img_;
  uint64_t next_key_ = 0;
  int bad_tokens_ = 0, unreserved_writes_ = 0, disk_reloads_ = 0, prefill_calls_ = 0;
};

struct Got {
  std::vector<int32_t> toks;
  core::Finish fin = core::Finish::none;
  int32_t cached = -1;
};

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, Got> by;
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      Got &g = by[e[i].id];
      g.toks.insert(g.toks.end(), e[i].tokens, e[i].tokens + e[i].n);
      if (e[i].cached_tokens >= 0) g.cached = e[i].cached_tokens;
      if (e[i].finish != core::Finish::none) g.fin = e[i].finish;
    }
    cv.notify_all();
  }
  bool wait_all(const std::vector<uint64_t> &ids, double s) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(s), [&] {
      for (uint64_t id : ids)
        if (by[id].fin == core::Finish::none) return false;
      return true;
    });
  }
};

core::SamplingParams greedy(int max_tokens) {
  core::SamplingParams p;
  p.temperature = 0.0f;
  p.max_tokens = max_tokens;
  return p;
}

struct TmpDir {
  std::string path;
  TmpDir() {
    char tpl[] = "/tmp/xen-spill-reload-XXXXXX";
    const char *d = ::mkdtemp(tpl);
    if (!d) throw std::runtime_error("mkdtemp");
    path = d;
  }
  ~TmpDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

core::BatchConfig cfg(const std::string &dir, int records) {
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  bc.prefix_min_tokens = 16;
  bc.kv_spill_dir = dir;
  bc.kv_spill_records = records;
  bc.kv_spill_min_tokens = 16;
  return bc;
}

// a prompt of len tokens in 10..59 that starts with `tag` (distinct tags: no common prefix)
std::vector<int32_t> prompt_of(int len, int32_t tag, uint32_t seed) {
  std::mt19937 g(seed);
  std::vector<int32_t> p(static_cast<size_t>(len));
  for (auto &t : p) t = static_cast<int32_t>(10 + g() % 50);
  p[0] = tag;
  return p;
}

// One request alone; its answer.
Got run_one(core::BatchEngine &e, Collect &sink, uint64_t id, const std::vector<int32_t> &prompt, int max_tokens) {
  e.submit(id, prompt, greedy(max_tokens));
  if (!sink.wait_all({id}, 20)) return Got{};
  std::lock_guard<std::mutex> lk(sink.mu);
  return sink.by[id];
}

// 1. The shift, deterministically: two slots, a record bound of 2. A, B, C, D run one after the other (each later one
// evicts the least recently parked slot to Tier-2: records A, B), then A's next turn E: the record pc_find picks is A's, and
// the eviction that frees a slot for E writes C, which pushes the oldest record out of the bound.
void test_shift(bool b_past_end) {
  const char *what = b_past_end ? "record B ends past the prompt" : "record B ends inside the prompt";
  TmpDir dir;
  SpillModel fm(2, 4096, 0);
  core::BatchEngine e(fm, cfg(dir.path, 2));
  Collect sink;
  e.start(&sink);
  const int out_n = 20;
  const auto PA = prompt_of(100, 1, 11), PB = prompt_of(b_past_end ? 300 : 110, 2, 12), PC = prompt_of(100, 3, 13), PD = prompt_of(100, 4, 14);
  const Got a = run_one(e, sink, 1, PA, out_n);
  run_one(e, sink, 2, PB, out_n);
  run_one(e, sink, 3, PC, out_n);
  run_one(e, sink, 4, PD, out_n);
  std::vector<int32_t> PE = PA;  // A's next turn: A's prompt, A's answer, five new tokens
  PE.insert(PE.end(), a.toks.begin(), a.toks.end());
  for (int k = 0; k < 5; ++k) PE.push_back(static_cast<int32_t>(20 + k));
  const auto s0 = e.stats();
  const Got g = run_one(e, sink, 5, PE, out_n);
  const auto s1 = e.stats();
  e.stop();
  expect(a.toks == reference(PA, out_n), std::string("shift (") + what + "): A answers as the reference");
  expect(g.fin != core::Finish::none, std::string("shift (") + what + "): A's next turn finishes");
  expect(g.toks == reference(PE, out_n), std::string("shift (") + what + "): A's next turn answers as a cold prefill would (not over B's state)");
  expect(g.cached >= 0 && g.cached < static_cast<int32_t>(PE.size()), std::string("shift (") + what + "): it continues from a position inside its prompt (cached " +
                                                                    std::to_string(g.cached) + " of " + std::to_string(PE.size()) + ")");
  expect(g.cached == 0 || g.cached == static_cast<int32_t>(PA.size()), std::string("shift (") + what + "): from A's record or from token 0, nothing else (cached " +
                                                                         std::to_string(g.cached) + ")");
  expect(s1.kv_state_retries == 0 && s1.kv_capacity_errors == 0, std::string("shift (") + what + "): the model never refused a call (" +
                                                                       std::to_string(s1.kv_state_retries) + " reruns)");
  expect(fm.bad_tokens() == 0, std::string("shift (") + what + "): every prefilled row was a prompt token (" + std::to_string(fm.bad_tokens()) + " were not)");
  expect(s1.spill_saves >= 3, std::string("shift (") + what + "): Tier-2 wrote the evicted sequences (" + std::to_string(s1.spill_saves) + " saves)");
  expect(s1.spill_restores - s0.spill_restores == 1 && g.cached == static_cast<int32_t>(PA.size()),
         std::string("shift (") + what + "): A's record is the one reloaded (it is kept over the records the eviction writes)");
}

// 1b. Fixed per-slot KV that the snapshot record does not hold (hy41, dory2): A, then B on the one slot, then A again. A's
// reload must bring A's KV back: over B's KV the snapshot answers from B's prompt. old_index: A's record was written without
// a KV record by an earlier engine and found again after a restart; it must not be used.
void test_slot_kv(bool old_index) {
  const char *what = old_index ? "slot KV, record without KV from an earlier engine" : "slot KV";
  TmpDir dir;
  SpillModel fm(1, 4096, 0, true);
  const int out_n = 20;
  const auto PA = prompt_of(100, 1, 21), PB = prompt_of(120, 2, 22);
  std::vector<int32_t> PE = PA;
  const auto next_turn = [&](const Got &a) {
    PE.insert(PE.end(), a.toks.begin(), a.toks.end());
    for (int k = 0; k < 5; ++k) PE.push_back(static_cast<int32_t>(20 + k));
  };
  Got g;
  uint64_t restores = 0;
  const auto ask_again = [&](core::BatchEngine &e, Collect &sink) {
    g = run_one(e, sink, 3, PE, out_n);
    restores = e.stats().spill_restores;
  };
  fm.set_kv_record(!old_index);
  {
    core::BatchEngine e(fm, cfg(dir.path, 4));
    Collect sink;
    e.start(&sink);
    next_turn(run_one(e, sink, 1, PA, out_n));
    run_one(e, sink, 2, PB, out_n);
    if (!old_index) ask_again(e, sink);
    e.stop();
  }
  if (old_index) {
    fm.set_kv_record(true);
    core::BatchEngine e(fm, cfg(dir.path, 4));
    Collect sink;
    e.start(&sink);
    ask_again(e, sink);
    e.stop();
  }
  expect(g.toks == reference(PE, out_n), std::string(what) + ": the next turn answers as a cold prefill would (not from the other sequence's KV)");
  expect(restores == (old_index ? 0u : 1u), std::string(what) + ": " + std::to_string(restores) + " reload(s)");
}

// 2. A soak: conversations over a common system prefix, several turns each, on 4 slots whose shared pool holds about two
// requests' worth, 3 Tier-2 records. Every answer must be the reference answer.
// Returns whether the run covered what it is for (preemptions and Tier-2 reloads both happened): the schedule depends on
// thread timing, so main() runs it again (another seed, up to 3 times) when it did not; every run's answers are checked.
bool test_soak(int attempt) {
  TmpDir dir;
  const int slots = 4;
  SpillModel fm(slots, 4096, 1536);
  core::BatchConfig bc = cfg(dir.path, 3);
  core::BatchEngine e(fm, bc);
  Collect sink;
  e.start(&sink);
  std::mt19937 rng(558u + static_cast<uint32_t>(attempt));
  const auto sys = prompt_of(160, 5, 99);  // the common system prefix (policy + tools)
  struct Conv {
    std::vector<int32_t> prompt;
    int turns_left = 0;
    uint64_t id = 0;
    int max_tokens = 0;
  };
  const int nconv = 24;
  std::vector<Conv> conv(static_cast<size_t>(nconv));
  uint64_t next_id = 100;
  std::vector<uint64_t> all;
  std::map<uint64_t, std::pair<std::vector<int32_t>, int>> asked;  // id -> (prompt, max_tokens)
  auto submit = [&](Conv &c) {
    c.id = next_id++;
    c.max_tokens = 8 + static_cast<int>(rng() % 120);
    asked[c.id] = {c.prompt, c.max_tokens};
    all.push_back(c.id);
    e.submit(c.id, c.prompt, greedy(c.max_tokens));
  };
  for (int i = 0; i < nconv; ++i) {
    Conv &c = conv[static_cast<size_t>(i)];
    c.prompt = sys;
    const auto user = prompt_of(20 + static_cast<int>(rng() % 200), static_cast<int32_t>(10 + i), 1000u + static_cast<uint32_t>(i));
    c.prompt.insert(c.prompt.end(), user.begin(), user.end());
    c.turns_left = 2 + static_cast<int>(rng() % 4);
  }
  // 8 conversations at a time (twice the slots), each next turn once the last one finished
  size_t started = 0;
  std::vector<size_t> live;
  while (started < conv.size() && live.size() < 8) {
    submit(conv[started]);
    live.push_back(started++);
  }
  const auto t_end = std::chrono::steady_clock::now() + std::chrono::seconds(120);
  bool timed_out = false;
  while (!live.empty()) {
    if (std::chrono::steady_clock::now() > t_end) {
      timed_out = true;
      break;
    }
    std::vector<size_t> next_live;
    {
      std::unique_lock<std::mutex> lk(sink.mu);
      sink.cv.wait_for(lk, std::chrono::milliseconds(200));
    }
    for (size_t k : live) {
      Conv &c = conv[k];
      Got g;
      {
        std::lock_guard<std::mutex> lk(sink.mu);
        g = sink.by[c.id];
      }
      if (g.fin == core::Finish::none) {
        next_live.push_back(k);
        continue;
      }
      if (--c.turns_left > 0 && g.fin != core::Finish::error) {
        c.prompt.insert(c.prompt.end(), g.toks.begin(), g.toks.end());
        const auto user = prompt_of(5 + static_cast<int>(rng() % 60), static_cast<int32_t>(10 + rng() % 50), static_cast<uint32_t>(rng()));
        c.prompt.insert(c.prompt.end(), user.begin(), user.end());
        submit(c);
        next_live.push_back(k);
      } else if (started < conv.size()) {
        submit(conv[started]);
        next_live.push_back(started++);
      }
    }
    live.swap(next_live);
  }
  const auto st = e.stats();
  e.stop();
  expect(!timed_out, "soak: every conversation finished within 120 s (" + std::to_string(all.size()) + " requests)");
  int wrong = 0, past = 0, unfinished = 0;
  std::string first_wrong;
  {
    std::lock_guard<std::mutex> lk(sink.mu);
    for (uint64_t id : all) {
      const Got &g = sink.by[id];
      const auto &[p, mt] = asked[id];
      if (g.fin == core::Finish::none) {
        ++unfinished;
        continue;
      }
      if (g.toks != reference(p, mt)) {
        if (first_wrong.empty())
          first_wrong = " (first: request " + std::to_string(id) + ", prompt " + std::to_string(p.size()) + ", cached " + std::to_string(g.cached) + ")";
        ++wrong;
      }
      if (g.cached >= static_cast<int32_t>(p.size())) ++past;
    }
  }
  expect(unfinished == 0, "soak: no request left unfinished (" + std::to_string(unfinished) + ")");
  expect(wrong == 0, "soak: every answer is the reference answer (" + std::to_string(wrong) + " of " + std::to_string(all.size()) + " differ)" + first_wrong);
  expect(past == 0, "soak: no request was continued from past its prompt's end (" + std::to_string(past) + ")");
  expect(st.kv_state_retries == 0 && st.kv_capacity_errors == 0, "soak: the model never refused a call (" + std::to_string(st.kv_state_retries) + " reruns, " +
                                                                    std::to_string(st.kv_capacity_errors) + " failures)");
  expect(fm.bad_tokens() == 0, "soak: every prefilled row was a prompt token (" + std::to_string(fm.bad_tokens()) + " were not)");
  expect(fm.unreserved_writes() == 0, "soak: nothing was written past a slot's reserved pages (" + std::to_string(fm.unreserved_writes()) + ")");
  const bool covered = st.preemptions > 0 && st.spill_saves > 3 && st.spill_restores > 0 && st.prefix_hits > 0;
  std::printf("[%s] soak (run %d): %llu preemptions, %llu Tier-2 saves, %llu reloads, %llu RAM prefix-cache tokens\n", covered ? "PASS" : "INFO",
              attempt + 1, static_cast<unsigned long long>(st.preemptions), static_cast<unsigned long long>(st.spill_saves),
              static_cast<unsigned long long>(st.spill_restores), static_cast<unsigned long long>(st.prefix_hits));
  return covered;
}

// 3. index.bin is written by the flusher thread, never fsynced on the scheduler thread, and what the engine saved is
// what a restarted engine finds (the shutdown flush included): c564 (PR #17's fsync after every Tier-2 save held every
// user 1-9 s when the disk was busy).
void test_index_offthread() {
  TmpDir dir;
  const uint64_t foreign0 = xenithium::model::KvSpillIndex::foreign_fsyncs().load();
  uint64_t tag = 0;
  uint64_t saves = 0;
  {
    SpillModel fm(2, 4096, 0);
    tag = fm.spill_model_tag();
    core::BatchEngine e(fm, cfg(dir.path, 3));
    Collect sink;
    e.start(&sink);
    for (int i = 0; i < 6; ++i) run_one(e, sink, 10 + static_cast<uint64_t>(i), prompt_of(100, static_cast<int32_t>(i + 1), 21 + i), 10);
    saves = e.stats().spill_saves;
    expect(saves >= 3, "index: Tier-2 saved records (" + std::to_string(saves) + ")");
    expect(xenithium::model::KvSpillIndex::foreign_fsyncs().load() == foreign0, "index: no index fsync on the scheduler thread while serving");
  }  // the destructor's shutdown flush: the final index is written on this thread, after the scheduler stopped
  expect(xenithium::model::KvSpillIndex::foreign_fsyncs().load() == foreign0 + 1,
         "index: the only index fsync outside the flusher thread is the final write at shutdown (the scheduler has stopped)");
  xenithium::model::KvSpillIndex back;
  expect(back.load_index_status(dir.path + "/index.bin", tag) == xenithium::model::KvSpillIndex::LoadResult::kOk && back.size() >= 1 && back.size() <= 3,
         "index: after shutdown index.bin loads (" + std::to_string(back.size()) + " records)");
  // a restarted engine restores them
  {
    SpillModel fm2(2, 4096, 0);
    core::BatchEngine e2(fm2, cfg(dir.path, 3));
    Collect sink2;
    e2.start(&sink2);
    run_one(e2, sink2, 99, prompt_of(100, 50, 77), 5);  // wait for the engine to be up
    expect(xenithium::model::KvSpillIndex::foreign_fsyncs().load() == foreign0 + 1, "index: restart: no index fsync on the scheduler thread");
  }
}

// 5. A slow disk at shutdown: the final index (with the slots the shutdown flush just wrote) is written however long it
// takes, not abandoned after a few seconds (c564 gave it 8 s and then left the older index on disk, so the flushed
// conversations were not found after a restart).
void test_index_slow_shutdown() {
  TmpDir dir;
  using Idx = xenithium::model::KvSpillIndex;
  uint64_t tag = 0;
  size_t serving = 0;
  double shutdown_s = 0;
  {
    SpillModel fm(2, 4096, 0);
    tag = fm.spill_model_tag();
    auto e = std::make_unique<core::BatchEngine>(fm, cfg(dir.path, 16));
    Collect sink;
    e->start(&sink);
    for (int i = 0; i < 4; ++i)
      run_one(*e, sink, 60 + static_cast<uint64_t>(i), prompt_of(100, static_cast<int32_t>(i + 1), 41 + static_cast<uint32_t>(i)), 10);
    const uint64_t saves = e->stats().spill_saves;
    for (int i = 0; i < 200; ++i) {  // the flusher has written what was saved while serving
      Idx now;
      if (now.load_index(dir.path + "/index.bin", tag) && now.size() == saves) {
        serving = now.size();
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    expect(saves >= 2 && serving == saves, "slow shutdown: index.bin holds the " + std::to_string(serving) + " records saved while serving");
    Idx::test_pause_before_rename_ms().store(8500);  // every index write from here on takes 8.5 s
    const auto t0 = std::chrono::steady_clock::now();
    e.reset();  // stop, the slot flush, the final index
    shutdown_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  Idx::test_pause_before_rename_ms().store(0);
  Idx back;
  const bool loaded = back.load_index_status(dir.path + "/index.bin", tag) == Idx::LoadResult::kOk;
  expect(loaded && back.size() > serving && shutdown_s >= 8.5,
         "slow shutdown: the final index took " + std::to_string(shutdown_s) + " s and is on disk with the flushed slots (" +
             std::to_string(back.size()) + " records, " + std::to_string(serving) + " before the stop)");
  {  // a restarted engine comes up over it
    SpillModel fm2(2, 4096, 0);
    core::BatchEngine e2(fm2, cfg(dir.path, 16));
    Collect sink2;
    e2.start(&sink2);
    run_one(e2, sink2, 98, prompt_of(100, 60, 88), 5);
  }
}

// 4. An index write that fails is counted (Stats::spill_index_write_failures, /metrics
// kv_spill_index_write_failures_total) while the engine keeps answering; the names of the index's tmp files are taken
// by folders, so every write fails (EISDIR, also as root), the final one at shutdown included.
void test_index_write_failure() {
  TmpDir dir;
  const std::string blocker = dir.path + "/index.bin.tmp." + std::to_string(static_cast<long>(::getpid()));
  std::filesystem::create_directory(blocker);
  std::filesystem::create_directory(blocker + ".final");  // the final write at shutdown uses its own tmp name
  uint64_t fails = 0, saves = 0;
  {
    SpillModel fm(2, 4096, 0);
    core::BatchEngine e(fm, cfg(dir.path, 3));
    Collect sink;
    e.start(&sink);
    bool answered = true;
    for (int i = 0; i < 6; ++i) {
      const std::vector<int32_t> p = prompt_of(100, static_cast<int32_t>(i + 1), 31 + static_cast<uint32_t>(i));
      answered = answered && run_one(e, sink, 40 + static_cast<uint64_t>(i), p, 10).toks == reference(p, 10);
    }
    expect(answered, "index write failure: every request is answered as the reference while the index cannot be written");
    for (int i = 0; i < 200 && e.stats().spill_index_write_failures == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(25));
    fails = e.stats().spill_index_write_failures;
    saves = e.stats().spill_saves;
  }
  expect(saves >= 3 && fails >= 1, "index write failure: counted in the engine's stats (" + std::to_string(fails) + " failed writes, " +
                                       std::to_string(saves) + " saves)");
  expect(!std::filesystem::exists(dir.path + "/index.bin"), "index write failure: no index.bin was written");
}

}  // namespace

int main() {
  try {
    test_shift(false);
    test_shift(true);
    test_slot_kv(false);
    test_slot_kv(true);
    test_index_offthread();
    test_index_write_failure();
    test_index_slow_shutdown();
    bool covered = false;
    for (int attempt = 0; attempt < 3 && !covered; ++attempt) covered = test_soak(attempt);
    expect(covered, "soak: preemptions, Tier-2 reloads and the RAM prefix cache all happened in one run (up to 3 runs)");
  } catch (const std::exception &ex) {
    std::printf("[FAIL] exception: %s\n", ex.what());
    ++g_failures;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
