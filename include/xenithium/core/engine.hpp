// The core's interface to everything above it (server/, tools).
//
// Threading contract: the engine owns its step loop on its own thread. Callers only
// submit, cancel and read stats; all of those are thread-safe and never block on a
// step. Results come back through EventSink::on_events, called from the engine
// thread once per step with every request's tokens for that step, so the server pays
// one wake-up per step, not one per token.
//
// Every submitted id receives exactly one event with finish != Finish::none (its
// last); after it the id is never mentioned again. cancel() of an id still running
// produces that final event with Finish::cancelled; cancel() of an unknown or
// finished id is a no-op.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>


namespace xenithium::core {

// A token-level constraint on a request's output (structured output). The engine starts
// one per request from SamplingParams::constraint, asks it for the allowed tokens before every pick
// and feeds it every emitted token.
class TokenConstraint {
 public:
  virtual ~TokenConstraint() = default;
  // Bitset over the vocabulary (bit t of word t / 64) of the tokens allowed next; null = any token.
  virtual const uint64_t* allowed() = 0;
  virtual void accept(int32_t token) = 0;
};

// Immutable and shared by every request that uses it (the server caches compiled grammars).
class ConstraintSpec {
 public:
  virtual ~ConstraintSpec() = default;
  virtual std::unique_ptr<TokenConstraint> start() const = 0;
  // c762: how an engine in another process compiles the same constraint (JSON text: the grammar's source, start_after, the
  // vocabulary's size / EOS ids / fingerprint; text::WireConstraints reads it). Empty = this spec cannot leave the process.
  virtual std::string wire() const { return {}; }
};

struct SamplingParams {
  float temperature = 1.0f;  // 0 = greedy
  float top_p = 1.0f;
  int32_t top_k = 0;  // 0 = off
  float min_p = 0.0f;
  bool has_seed = false;
  uint64_t seed = 0;
  int32_t max_tokens = 16;
  bool ignore_eos = false;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  std::vector<int32_t> stop_token_ids;  // in addition to the model's EOS ids
  int32_t logprobs = -1;         // >= 0: each generated token's logprob + this many top alternatives
  int32_t prompt_logprobs = -1;  // >= 0: the prompt's logprobs (echo) + this many top alternatives
  std::unordered_map<int32_t, float> logit_bias;  // added to the logits before sampling (OpenAI logit_bias)
  std::shared_ptr<const ConstraintSpec> constraint;  // structured output: only allowed tokens are picked
  // Prefix cache: a prompt position worth a snapshot of the sequence state (the server sets it to
  // where a chat request's generation prompt starts: the conversation's next turn shares everything before it). -1 = none.
  int32_t prefix_mark = -1;
  // The generation prompt ends inside the model's reasoning block, so the request's first output token is a reasoning
  // token (a chat whose template was rendered with thinking on; the server knows from its chat format). Only
  // BatchConfig::thinking_budget > 0 acts on it: the engine then closes the block for the request (Stats::thinking_cuts).
  bool reasoning_open = false;
  // this request's reasoning-token budget: -2 = the engine-wide BatchConfig::thinking_budget, -1 = no budget for it,
  // >= 0 = that many (the server sets it per request from the effort table / the request's own thinking_token_budget).
  int32_t thinking_budget = -2;

  // Plain greedy decoding: the device's own picks, no logits leave the cards.
  bool greedy() const {
    return temperature <= 0.0f && repetition_penalty == 1.0f && presence_penalty == 0.0f &&
           frequency_penalty == 0.0f && logit_bias.empty() && !constraint;
  }
};


// Logprob of one token (natural log, over the full vocabulary after penalties and
// temperature) and the top alternatives, best first.
struct TokenLogprob {
  float logprob = 0.0f;
  int32_t rank = 0;  // 1 + the tokens with a larger logit
  std::vector<std::pair<int32_t, float>> top;
};

// `expired`: the request waited in the queue past the deadline (--queue-timeout) and was
// never admitted; it produced no output.
enum class Finish : uint8_t { none, stop, length, cancelled, error, expired };

const char* finish_name(Finish f);  // "stop", "length", ... ("" for none)

// Sampling defaults from a checkpoint's generation_config.json (temperature, top_p,
// top_k, min_p, repetition_penalty), applied to requests that do not set
// them. Missing file or keys leave `sp` unchanged; returns false only on a parse error.
bool load_generation_defaults(const std::string& model_dir, SamplingParams& sp, std::string& err);

// One request's output for one step. MTP depth 3 accepts at most 4 tokens per step;
// the inline array keeps the per-step path free of allocations.
struct Event {
  static constexpr int kMaxTokens = 128;  // a step's tokens for one request (up to 128-row copy-lookup verify)
  uint64_t id = 0;
  uint8_t n = 0;
  int32_t tokens[kMaxTokens] = {};
  Finish finish = Finish::none;
  // The last token is a stop token (an EOS or stop_token_ids): counted in the usage but not
  // part of the text.
  bool stop_token = false;
  std::string error;  // set with Finish::error
  // With Finish::error: the HTTP status the request's error is (0 = an engine fault, 500). A request that cannot fit its slot is the
  // client's (400) and names its token counts in `error`.
  uint16_t error_status = 0;
  // Only when the request asked for them (SamplingParams::logprobs / prompt_logprobs):
  std::vector<TokenLogprob> logprobs;         // one per token in `tokens`
  std::vector<TokenLogprob> prompt_logprobs;  // once, on the request's first event: one per prompt
                                              // token, [0] has NaN (nothing predicts it)
  // Once, on the request's first event: the prompt tokens its prefill continued from the
  // prefix cache instead of computing (0 on a cold start); -1 on every other event.
  int32_t cached_tokens = -1;
};

class EventSink {
 public:
  virtual ~EventSink() = default;
  // Engine thread. Must not block: copy and hand off.
  virtual void on_events(const Event* events, size_t n) = 0;
};

// Histograms with fixed bounds (Prometheus le buckets), cheap to copy with Stats. One template, several bucket layouts:
// every `le` of vLLM's own layout for the same metric is present (a vLLM dashboard reads these unchanged), with extra
// bounds where B-Line's values sit (inter-token gaps of a few ms, queue times near zero) so histogram_quantile has
// a bucket narrower than the value it reads. observe() is a short linear scan and three adds: it runs on the engine
// thread, outside any lock (tests/test_metrics_hist_host.cpp measures it).
template <const double* B, int N>
struct HistogramT {
  static constexpr int kBounds = N;
  static constexpr const double* bounds = B;
  uint64_t bucket[N + 1] = {};  // per bucket (not cumulative); the last one is +Inf
  double sum = 0;
  uint64_t count = 0;
  void observe(double v) {
    int i = 0;
    while (i < N && v > B[i]) ++i;
    ++bucket[i];
    sum += v;
    ++count;
  }
};

inline constexpr double kBoundsLegacy[] = {0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 300};
// time to first token / prefill time: vLLM's 0.001 .. 2560 plus a bound about every 12 % from 0.1 s to 10 s, so a
// percentile read off the histogram is within a few % of the value it stands for
inline constexpr double kBoundsTtft[] = {0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                                         0.6,   0.7,   0.75, 0.8,  0.9,  1,    1.25, 1.5, 1.75,  2,   2.5,  3,   3.5,  4,   5,   6,   7.5, 10,
                                         12.5,  15,    20,   30,   40,   60,   80,   120, 160,   320, 640,  2560};
// end-to-end and queue time: vLLM's 0.3 .. 7680 plus 0.001 .. 0.2 (a queue time is mostly 0) and the same 12 % steps from 0.3 s to 15 s
inline constexpr double kBoundsRequest[] = {0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.25, 1.5, 1.75, 2, 2.5, 3,
                                            4,     5,     6,    7.5,   10,   12.5, 15, 20,  25,  30,  40,  50,  60,  90,  120, 180, 240, 360, 480, 960, 1920, 7680};
// inter-token latency and time per output token: every ms from 1 to 50, then vLLM's bounds
inline constexpr double kBoundsItl[] = {0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01,  0.011, 0.012, 0.013, 0.014, 0.015, 0.016,
                                        0.017, 0.018, 0.019, 0.02,  0.021, 0.022, 0.023, 0.024, 0.025, 0.026, 0.027, 0.028, 0.029, 0.03,  0.031,
                                        0.032, 0.033, 0.034, 0.035, 0.036, 0.037, 0.038, 0.039, 0.04,  0.041, 0.042, 0.043, 0.044, 0.045, 0.046,
                                        0.047, 0.048, 0.049, 0.05,  0.075, 0.1,   0.15,  0.2,   0.3,   0.4,   0.5,   0.75,  1,     2.5,
                                        5,     7.5,   10,    20,    40,    80};
// tokens per request (prompt, generated): 1.5 steps per octave up to 2^20
inline constexpr double kBoundsTokens[] = {1,    2,    3,     4,     6,     8,     12,    16,    24,    32,    48,    64,     96,
                                           128,  192,  256,   384,   512,   768,   1024,  1536,  2048,  3072,  4096,  6144,   8192,
                                           12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608, 262144, 393216, 524288, 786432, 1048576};
template <class T, size_t N> constexpr int bounds_count(const T (&)[N]) { return static_cast<int>(N); }

using Histogram = HistogramT<kBoundsLegacy, bounds_count(kBoundsLegacy)>;      // the request-prepare histogram (seconds, legacy layout)
using TtftHistogram = HistogramT<kBoundsTtft, bounds_count(kBoundsTtft)>;
using RequestHistogram = HistogramT<kBoundsRequest, bounds_count(kBoundsRequest)>;
using ItlHistogram = HistogramT<kBoundsItl, bounds_count(kBoundsItl)>;
using TokensHistogram = HistogramT<kBoundsTokens, bounds_count(kBoundsTokens)>;

template <class H>
inline void merge_histogram(H& to, const H& from) {
  for (int i = 0; i <= H::kBounds; ++i) to.bucket[i] += from.bucket[i];
  to.sum += from.sum;
  to.count += from.count;
}

// Counters are monotonic; the server exports them as Prometheus metrics.
struct Stats {
  uint64_t steps = 0;
  uint64_t spec_drafts = 0;           // one per request per speculative step
  uint64_t spec_accepted_tokens = 0;  // accepted draft tokens (bonus token excluded)
  uint64_t spec_draft_tokens = 0;     // proposed draft tokens (depth per speculative step)
  // Accepted drafts by position: [i] counts steps that accepted
  // draft i, so [i] / [i - 1] is position i's conditional acceptance ([0] / spec_drafts).
  static constexpr int kSpecPositions = 8;
  uint64_t spec_accepted_at[kSpecPositions] = {};
  // Lookup drafting (BatchConfig::lookup): speculative steps whose drafts came from the requests' own tokens, and the
  // tokens of those drafts accepted (included in the spec_* counters above).
  uint64_t lookup_steps = 0, lookup_accepted_tokens = 0;
  uint64_t prompt_tokens = 0;
  uint64_t generation_tokens = 0;
  // --thinking-budget: reasoning blocks the engine closed early (BatchConfig::thinking_budget; each forced its
  // request's closing string instead of letting the model reason until its answer's tokens ran out).
  uint64_t thinking_cuts = 0;
  uint64_t requests_finished = 0;
  uint32_t running = 0;
  uint32_t waiting = 0;
  uint32_t slots = 0;  // requests that run at once; 0 = unlimited (nothing ever waits)
  // Shared KV pool (0 = none: every slot owns its context): tokens in the pool, tokens held by the
  // running requests' pages, and requests preempted to free pages (their KV dropped; they wait and recompute it).
  int64_t kv_pool_tokens = 0, kv_used_tokens = 0;
  // No pool: the context the slots hold now and what they can (StepModel::kv_fill_tokens; -1 = the model does not say).
  int64_t kv_fill_tokens = -1, kv_slot_tokens = 0;
  uint64_t preemptions = 0;
  uint64_t yarn_retiers = 0;  // of them, requests that grew past their YaRN tier (re-prefilled in the next)
  // Prefix cache: prompt tokens of the requests that could use it (queries) and the tokens they
  // continued from a cached state instead of prefilling (hits); requests continued by kind (in place from the slot's live
  // state, in place from a snapshot, a copy into another slot); snapshots held now.
  uint64_t prefix_queries = 0, prefix_hits = 0;
  uint64_t prefix_live = 0, prefix_restores = 0, prefix_forks = 0;
  uint64_t prefix_holds = 0;  // requests that waited for a running request's prefill of their common prefix
  uint32_t prefix_snapshots = 0;
  // KV lending (qwen38): parked sequences dropped for the lent experts, by the park timeout / under reservation pressure
  uint64_t lend_park_drops = 0, lend_pressure_drops = 0;
  uint64_t kv_state_retries = 0;    // prefill calls the model refused for a prompt that fits (its slot's state was ahead): the request ran again from token 0
  uint64_t kv_capacity_errors = 0;  // requests a prefill call refused (position + rows past the slot's KV): failed alone with a 400
  // Tier-2 spill (--kv-spill-dir): sequences whose state was written to NVMe, requests continued from it, prompt tokens
  // those resumes skipped, the records the byte cap or the record bound removed, and the bytes held now.
  uint64_t spill_saves = 0, spill_restores = 0, spill_skipped_tokens = 0, spill_evictions = 0;
  uint64_t spill_bytes = 0;
  // Tier-2 reloads whose record had moved in the index between its choice and its reload (place's own evictions wrote
  // records first); before c558 the reload took whatever record then stood at the old place.
  uint64_t spill_index_moved = 0;
  // Writes of the Tier-2 index (index.bin, on its own thread) that failed: the file kept the last index written.
  uint64_t spill_index_write_failures = 0;
  // Request timing, from submit(): time in the queue, admission to the first token
  // (prefill), submit to the first token (TTFT), submit to the last event.
  RequestHistogram queue_time, e2e;
  TtftHistogram prefill_time, ttft;
  // Gap between one step's tokens for a request and its previous step's (the first token is the TTFT's; one sample per
  // request per step, whatever the number of tokens the step kept), the mean time per output token of each finished
  // request ((last - first token) / (tokens - 1)), and the prompt and generated tokens of each finished request.
  ItlHistogram itl, tpot;
  TokensHistogram prompt_len, generation_len;
  // Every submitted request's last event by reason, indexed by Finish (queue cancels and
  // queue-deadline expiries included, so the sum is all requests that ended).
  static constexpr int kFinishKinds = 6;
  uint64_t finished_by[kFinishKinds] = {};
};

struct ModelInfo {
  std::string name;  // served model name
  int32_t max_model_len = 0;
  SamplingParams default_sampling;  // generation_config.json defaults
  bool prompt_logprobs = true;      // the engine can return the prompt's logprobs (echo + logprobs)
};

class Engine {
 public:
  virtual ~Engine() = default;
  virtual void start(EventSink* sink) = 0;  // spawns the step thread
  virtual void stop() = 0;                  // joins it; outstanding ids are dropped
  // `id` is caller-chosen and unique among live requests.
  virtual void submit(uint64_t id, std::vector<int32_t> prompt, const SamplingParams& params) = 0;
  virtual void cancel(uint64_t id) = 0;
  virtual Stats stats() const = 0;
  virtual const ModelInfo& model() const = 0;
  // Ready to serve traffic (default true; BatchEngine returns false until startup prefix-cache pinning completes).
  virtual bool ready() const { return true; }
  // c809: another engine is about to overwrite the model's sequence state of `slot` (HybridEngine: the drafting engine's session lives on slot 0): forget this engine's cached prefix of
  // that slot (parked live state and snapshots) before returning. Default: nothing cached.
  virtual void drop_slot_cache(int /*slot*/) {}
};

}  // namespace xenithium::core
