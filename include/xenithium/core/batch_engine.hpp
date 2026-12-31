// The serving engine's step loop over any model that can run several sequences per decode
// step. Model-agnostic: the model is reached only through StepModel; each arch
// provides an adapter (qwen38: src/arch/qwen38/step_model.cpp).
//
// One thread owns the model. Per loop:
//   1. take new submits and cancels (a cancel frees its slot at once);
//   2. drop requests past the queue deadline, admit waiting requests into free slots (the
//      admission policy: fifo or sjf, core/admission.hpp);
//   3. one prefill call for the admitted request with the fewest prompt tokens left (shortest
//      remaining first, so prompts finish one after another instead of all at the end).
//      While other requests decode, the call is sized to the stall budget (prefill_stall_ms): the
//      decoding streams wait at most about that long per loop. A request whose prompt completes
//      gets its first token from that call and joins this loop's step (4). A short prompt's single call
//      predicted longer than prefill_part_ms while others decode runs in parts of whole layers, one part per loop;
//   4. one shared decode step over every request that has a token to feed (one row each); with a
//      drafter (StepModel::draft_depth(1) > 0) a speculative step instead: each request's token and
//      its drafts verified in one step, the accepted prefix plus one more token emitted (several
//      requests in one step);
//   5. retire finished requests and hand the step's events to the sink (one call).
// With StepModel::kv_pool_tokens > 0 the slots share a pool of KV pages. Admission reserves a
// prompt's pages (+ max_rows of headroom) before the request takes a slot (it waits while the pool cannot); before each
// decode step every decoding request reserves the positions the step and its drafts write, oldest admitted first. When
// the pool is out the youngest other request is preempted: its pages go back at once, and after the step it leaves its
// slot and waits (ahead of new requests) to be prefilled again over its prompt + every token it emitted, then continues
// (no output is repeated; its first token after the recompute comes from that prefill).
// The prefix cache (StepModel::snap_capacity() > 0, BatchConfig::prefix_cache). A finished request
// leaves its sequence on its slot (parked: its KV pages, its live state, and the model's snapshots of its state taken after
// its prefill calls at multiples of snap_align(), thinned per slot and held in a store of snap_capacity()). Admission looks
// for the longest prefix of the new prompt that a slot holds a usable state for (any slot's snapshot; a parked slot's live
// state when it is made of prefill rows at the alignment, or with prefix_live; with a drafter the token after the prefix
// must match too) and continues it: in place on a parked slot (when that keeps at least half of what the slot could
// continue), else as a copy of the source's KV pages into another slot (snap_fork; the source may be running). The
// prompt's rest is prefilled in calls that keep a cold prefill's numerics (pf_call_rows), and a request's prefix_mark cuts
// a call near there (pc_cut: its snapshot is where the conversation's next turn starts to differ). Parked sequences give
// their pages up first (least recently used) when admission or a decode step needs them, before any running request is
// preempted. Prompt-logprob requests start cold. Alone, every output is bit-identical to the cache off where the model's
// snap_align holds its promise (qwen35: Model::call_align; measured with the served kernels, round 101).
// Greedy requests use the model's own picks (no logits leave the device); sampling,
// penalties, logit_bias, logprobs and constraints read the step's logits on the host
// (core:Sampler), one host thread per row.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "xenithium/core/admission.hpp"
#include "xenithium/core/conf_rows.hpp"
#include "xenithium/core/engine.hpp"
#include "xenithium/core/sampler.hpp"
#include "xenithium/core/suffix_drafter.hpp"
#include "xenithium/model/kv_spill.hpp"

namespace xenithium::core {

class StepModel {
 public:
  virtual ~StepModel() = default;
  virtual int slots() const = 0;            // sequences the model holds state for
  virtual int64_t capacity() const = 0;     // tokens per slot (prompt + output)
  virtual int64_t vocab() const = 0;        // logits row length
  virtual int max_rows() const = 0;         // rows per decode step (one per sequence here)
  // Rows a step of `sequences` sequences may carry, <= max_rows(): a model whose largest step shape pays only from some
  // sequence count on keeps the smaller budget below it (the drafts per sequence and the unequal layouts follow it).
  virtual int step_rows_at(int sequences) const { (void)sequences; return max_rows(); }
  // Rows one sequence's verify segment may carry (the fed token + its drafts), <= max_rows(): a model whose kernels
  // hold fewer rows per sequence than per step refuses a longer segment, so every draft source stops one row short.
  virtual int seg_rows_max() const { return max_rows(); }
  // Maximum linear-chain verify rows for a single-sequence (N == 1) copy-lookup step (0 = use seg_rows_max()).
  virtual int lookup_seg_rows_max() const { return 0; }
  virtual int prefill_chunk() const = 0;    // most prompt tokens per prefill call
  virtual void begin(int slot) = 0;         // a fresh sequence on the slot (position 0)
  // Optional model metadata; does not influence admission, matching or batching.
  virtual void note_prompt(int,int64_t,int64_t) {}  // slot, input length, logical restored length
  // n prompt tokens (1..prefill_chunk) on the slot after what it holds; then prefill_pick /
  // prefill_logits read the row of the last of them. next: the prompt token after these n (-1 =
  // they end the prompt); a drafter needs it for the call's last row.
  virtual void prefill(int slot, const int32_t *tokens, int n, int32_t next) = 0;
  // The same with every row's logits (prompt logprobs): on_rows(row0, rows, logits [rows][vocab])
  // for consecutive groups of rows, row0 counted from tokens[0]. Only when prompt_logprobs().
  using RowsFn = std::function<void(int row0, int rows, const float *logits)>;
  virtual bool prompt_logprobs() const { return false; }
  virtual void prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) {
    (void)slot, (void)tokens, (void)n, (void)next, (void)on_rows;
  }
  // Logprobs computed on the model's side: only small per-row results leave it instead of
  // full logits rows. When device_logprobs():
  //   row_logprobs: the raw logprob of targets[r] (< 0: no target, out[r] untouched) with rank and the
  //     top_n best, for the rows of the last step / verify (rows in picks() order) or, inside
  //     prefill_each's callback, of that group of prompt rows;
  //   prefill_logprobs: the same for the row of the last prompt token of the last prefill call;
  //   prefill_each: prefill with a callback after each group of rows (row0 counted from tokens[0]).
  using EachFn = std::function<void(int row0, int rows)>;
  virtual bool device_logprobs() const { return false; }
  virtual void row_logprobs(int rows, const int32_t *targets, int top_n, TokenLogprob *out) { (void)rows, (void)targets, (void)top_n, (void)out; }
  virtual void prefill_logprobs(int32_t token, int top_n, TokenLogprob &out) { (void)token, (void)top_n, (void)out; }
  virtual void prefill_each(int slot, const int32_t *tokens, int n, int32_t next, const EachFn &on_rows) {
    (void)slot, (void)tokens, (void)n, (void)next, (void)on_rows;
  }
  // Prefill with every row's logprobs from one many-row head pass per chunk (instead of
  // prefill_each + row_logprobs per 4-row group): out[r] for row r of the n tokens scores targets[r]
  // (< 0: none, out[r] untouched). Returns false (nothing run) when the model cannot; the engine then
  // takes prefill_each.
  virtual bool prefill_row_logprobs(int slot, const int32_t *tokens, int n, int32_t next, const int32_t *targets, int top_n, TokenLogprob *out) {
    (void)slot, (void)tokens, (void)n, (void)next, (void)targets, (void)top_n, (void)out;
    return false;
  }
  // Speculative decoding (several sequences). A model with a drafter proposes up
  // to draft_depth(n) tokens per sequence in a step of n sequences (0: plain one-row segments, the
  // drafter still follows them); draft_depth(1) > 0 means a drafter is loaded, and the engine then
  // runs every decode step through verify + accept.
  //   first_drafts: `depth` drafts after a prompt (0..), given its first output token; `sequences` = the decoding
  // sequences of the step it joins (a model with two drafters picks one by it).
  //   verify: one segment per sequence (the fed token + its drafts), every segment the same rows;
  //     picks / logits then read the rows segment after segment.
  //   accept: per segment in verify's order, keep its first n rows; next[r] (r < n) is the token
  //     that follows row r (the accepted drafts, then the correction or bonus token); returns each
  //     segment's next `depth` drafts (fewer near the capacity; none for depth 0).
  // A model whose drafter drafts a tree (draft_parents) verifies the tree in its segment: SpecSeg::parent[r] = row r's
  // parent row (parent[0] = -1, parent[r] < r; null = a chain). Row r's picks then follow the tokens of its ancestors
  // only; accept takes the walked rows (SpecAccept::path[i] = the row of next[i]: 0, then each one a child of the one
  // before; null = rows 0 .. n - 1).
  struct SpecSeg {
    int slot = 0;
    const int32_t *tokens = nullptr;
    int rows = 1;
    const int *parent = nullptr;
  };
  struct SpecAccept {
    int n = 1;
    const int32_t *next = nullptr;
    int depth = 0;
    const int *path = nullptr;
  };
  // The parent rows of the slot's last drafts (first_drafts / accept) when they are a tree: [0] = -1 (the fed
  // token's row), [r] = draft r's parent row (drafts are rows 1..; any prefix is a tree); empty = a chain.
  virtual std::vector<int> draft_parents(int slot) const { (void)slot; return {}; }
  // Whether the next verify, of these sequences with these rows each, may carry draft trees. A
  // model drafts trees only where it verifies them, but a sequence it did not know of at the draft can join the step
  // (one that just finished its prefill); when the step then cannot take trees the model answers false and the engine
  // verifies each tree's first path as a chain (exact: a tree's leading rows whose parents are the rows before them
  // are a chain). qwen35: a tree step attends densely, so not once a sequence of the step passes the page budget.
  virtual bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const { (void)slots, (void)rows; return true; }
  virtual int draft_depth(int sequences) const { (void)sequences; return 0; }
  // A lone drafting sequence drafts wide_depth() (> draft_depth(1): a
  // 16-row tree and verify) after a verify that accepted wide_from() or more of its drafts, else draft_depth(1)'s pick;
  // 0 / 0 = never. The engine reserves KV for the wider step too.
  virtual int wide_depth() const { return 0; }
  virtual int wide_from() const { return 0; }
  // A speculative step's relative cost at `sequences` x `rows` rows each (any unit; only
  // ratios at one sequence count are used, to scale the engine's measured time of another depth). 0 = unknown: the
  // adaptive depth then only chooses among the shapes it has measured.
  virtual double spec_cost(int sequences, int rows) const { (void)sequences; (void)rows; return 0; }
  // True when the last verify recorded a step graph (a first use of its shape / bound); the adaptive depth then
  // leaves that step out of its measured times.
  virtual bool step_recorded() const { return false; }
  // Unequal segments. true = verify takes segments of B rows (the first ones) and then one-row
  // segments in one step (rows <= max_rows()), and accept() takes a depth per segment; the engine then gives each
  // request its own depth (BatchConfig::unequal_segments). spec_cost_rows: the relative cost of a step of `sequences`
  // segments and `rows` rows in all, `drafting` = some segment drafts after it (0 = unknown).
  virtual bool unequal_segments() const { return false; }
  // true = in a step of `sequences` each request runs one row per draft it holds (a drafter that stops at its weak drafts
  // gives them unequal numbers), rather than every request as many as the one with the fewest.
  virtual bool own_rows(int sequences) const { (void)sequences; return false; }
  // The deepest drafts pick_layout gives a request in a step of `sequences` (default: the
  // drafter's one-sequence depth). A model whose drafter at that count costs more per extra draft than the engine's
  // measured accept time shows (qwen35's MTP chain: one chained pass per further draft) caps it.
  virtual int layout_depth(int sequences) const { (void)sequences; return draft_depth(1); }
  virtual double spec_cost_rows(int sequences, int rows, bool drafting) const { (void)sequences, (void)rows, (void)drafting; return 0; }
  // Two classes of segments. unequal_classes: verify also takes the first segments B rows each and
  // then B2 rows each, 1 <= B2 <= B (not only one row). deep_depth: in a step of `sequences` whose one depth d leaves rows
  // free (sequences x (1 + d) < max_rows()), some requests may draft up to this many (> d; 0 = one depth for all).
  // draft_pass_ms: the model's cost of the accept's drafting pass at that count when the deepest request drafts `depth`
  // (the engine's measured accept time per (sequences, depth) replaces it; 0 = unknown: no second class).
  virtual bool unequal_classes() const { return false; }
  virtual int deep_depth(int sequences) const { (void)sequences; return 0; }
  virtual double draft_pass_ms(int sequences, int depth) const { (void)sequences, (void)depth; return 0; }
  // Rows by the drafts' confidence (BatchConfig::conf_rows). A step of `sequences` decoding requests takes one of a
  // fixed set of layouts (k requests b rows, the rest b2; k == sequences: every one b rows) whose verify replays a
  // step graph recorded ahead, and gives the b rows to the requests whose drafts the drafter is surest of.
  //   conf_layouts: the set at that count, today's layout included (empty: the mode does not apply there);
  //   conf_replays: whether a verify of these slots with these rows each (widest first) replays a recorded graph now
  //     (a layout that would record one while serving is not taken);
  //   conf_update_ms: the update's ms (verify + the drafter's pass) of `rows` rows at that count, for the pick's
  //     tokens per ms (0 = unknown: the mode stays off);
  //   draft_probs: each of the slot's last drafts' probability under the drafter (empty: unknown).
  struct RowClasses {
    int b = 1, k = 0, b2 = 1;
    int rows(int sequences) const { return k * b + (sequences - k) * b2; }
  };
  virtual std::vector<RowClasses> conf_layouts(int sequences) const { (void)sequences; return {}; }
  virtual bool conf_replays(std::span<const int> slots, std::span<const int> rows) const { (void)slots, (void)rows; return false; }
  virtual double conf_update_ms(int sequences, int rows) const { (void)sequences, (void)rows; return 0; }
  virtual std::vector<float> draft_probs(int slot) const { (void)slot; return {}; }
  // Drafts per request that the confidence layouts of `sequences` requests need (the drafter drafts them for every
  // request, the step gives its rows to the likeliest): > 0 where conf_layouts takes layouts past draft_depth's (9-16
  // streams on a 32-row step, XEN_CONF_ROWS_WIDE); then the engine drafts this many for every going request in place of
  // pick_depth / pick_deep's choice. 0: the draft_depth rule (the default).
  virtual int conf_draft_depth(int sequences) const { (void)sequences; return 0; }
  // KV positions one decode step of a sequence at draft depth d writes past its position (the verify rows and the drafter
  // passes after it, up to the next drafts; d 0: the one row). Default: the MTP drafter's.
  virtual int64_t kv_ahead(int depth) const { return depth > 0 ? 2 + 2 * static_cast<int64_t>(depth) : 1; }
  virtual std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) { (void)slot, (void)first, (void)depth, (void)sequences; return {}; }
  // A sampled request's drafter noise for its next drafts (Sampler::draft_noise; inv_t 0 = argmax drafts),
  // set before first_drafts / accept on every drafting request. A model without coupled drafting ignores it.
  virtual void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) { (void)slot, (void)key, (void)pos, (void)inv_t; }
  virtual void verify(const std::vector<SpecSeg> &segs) { (void)segs; }
  virtual std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) { return std::vector<std::vector<int32_t>>(a.size()); }
  // A prefill call in parts: prefill_begin as prefill (n <= prefill_chunk), then
  // prefill_advance(layers) per part until it returns true; prefill_pick / prefill_logits / the
  // drafts are then as after prefill(). Between parts the engine may run decode steps of OTHER slots
  // (only those). prefill_abort drops a pending call (the slot needs begin() before reuse).
  // prefill_layers() = the layers one call spans (0: no split calls; the engine then calls prefill).
  virtual int prefill_layers() const { return 0; }
  // true = while others decode, prompt calls stay whole prefill_chunk calls (not the stall
  // budget's) and every call runs in parts of whole layers sized to prefill_part_ms, long prompts too. For a model whose
  // call has a large fixed cost (the dense 27B), small budget calls waste it.
  virtual bool prefill_long_parts() const { return false; }
  virtual void prefill_begin(int slot, const int32_t *tokens, int n, int32_t next) { (void)slot, (void)tokens, (void)n, (void)next; }
  virtual bool prefill_advance(int layers) { (void)layers; return true; }
  virtual void prefill_abort() {}
  // One prefill call for several requests (EngineConfig::prefill_merge). A model whose call
  // can carry several sequences answers prefill_merge_max() > 1; prefill_mergeable(slot, tokens, n) = this slot's
  // call of n rows may share a call (it must be the call the slot would run alone: the model keeps a sequence's rows
  // bit for bit); the members' rows, each padded to a multiple of prefill_merge_pad(), stay within
  // prefill_merge_rows(). prefill_begin_many starts the call (prefill_advance as for one; prefill_abort breaks every
  // member's slot). After the call prefill_result(slot) selects the member whose row prefill_pick / prefill_logits /
  // prefill_logprobs read: every member's are read before the first first_drafts (which reuses the head).
  struct PrefillSeg {
    int slot = 0;
    const int32_t *tokens = nullptr;
    int n = 0;
    int32_t next = -1;
  };
  virtual int prefill_merge_max() const { return 1; }
  virtual int prefill_merge_rows() const { return 0; }
  virtual int prefill_merge_pad() const { return 1; }
  virtual bool prefill_mergeable(int slot, const int32_t *tokens, int n) const { (void)slot, (void)tokens, (void)n; return false; }
  virtual void prefill_begin_many(const std::vector<PrefillSeg> &segs) { (void)segs; }
  virtual void prefill_result(int slot) { (void)slot; }
  virtual int32_t prefill_pick() = 0;
  virtual void prefill_logits(std::vector<float> &row) = 0;
  // One decode step: row i = tokens[i] on slot slots[i] (each slot at most once).
  virtual void step(const std::vector<int> &slots, const int32_t *tokens) = 0;
  virtual void picks(int rows, int32_t *out) = 0;                 // greedy picks of the last step
  virtual void logits(int rows, std::vector<float> &out) = 0;     // [rows][vocab]
  // Direct on-device GPU sampling (eliminates full-vocab D2H logits copy + CPU softmax for
  // temperature / top_k / top_p / min_p / greedy). Returns true if all rows were sampled on GPU;
  // false falls back cleanly to CPU logits() without changing any state.
  struct GpuSampleReq {
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 0;        // 0 = disabled (full-vocab top_p / min_p / temperature)
    float min_p = 0.0f;
    uint64_t rng_key = 0;
    uint64_t rng_pos = 0;
    bool coupled = false; // true => Gumbel-max (matches Sampler::walk when coupled()), false => inverse-CDF
  };
  virtual bool device_sample() const { return false; }
  virtual bool sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) {
    (void)rows, (void)reqs, (void)out;
    return false;
  }
  virtual bool prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) {
    (void)req, (void)out;
    return false;
  }
  // The rows' sampling candidates instead of logits(): ids / vals [rows][n] (n returned),
  // each row's k best (value descending, lower id first, values rounded as logits()) for every k <= T. cand_tiles() = the
  // largest T the model serves (0 = none: logits() only). The engine uses it when every host request of the step reads
  // only its top_k (Sampler::cands_ok, no mask, no logprobs).
  virtual int cand_tiles() const { return 0; }
  // XEN_VERIFY_FETCH: called right before verify(): that verify also queues its readbacks behind the step - the
  // picks, and T > 0 the sampling candidates of T tiles (logits_cands' T) - so that the picks() and logits_cands(rows, T)
  // right after it take them without another host round trip. The same values either way; a model may ignore it.
  virtual void fetch_after_verify(int T) { (void)T; }
  // XEN_STEP_TIMERS: the model's own host times of the last verify and of the drafter pass(es) after it, ms
  // (ok = false: the model does not report them).
  struct HostTimes {
    bool ok = false;
    double verify_prep = 0;    // verify: host work before the step's submission (records, PLE ids, KV pages)
    double verify_submit = 0;  // its submission (graph replay)
    double verify_ple = 0;     // the PLE rows read on the host while the step runs
    double verify_wait = 0;    // waiting for the cards after the PLE rows (+ the readbacks queued behind it)
    double pass = 0;           // the accept's drafter pass(es), from their words to the drafts read
    double pass_wait = 0;      // of it: waiting for the cards
  };
  virtual HostTimes host_times() const { return {}; }
  virtual int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) {
    (void)rows, (void)T, (void)ids, (void)vals;
    return 0;
  }
  // Shared KV pages. kv_pool_tokens() > 0: the slots share a pool of that many tokens of KV, and a
  // sequence holds pages only for the positions it reserved: kv_reserve(slot, tokens) gives positions [0, tokens) of
  // the slot's sequence pages (all or nothing; false = the pool cannot now, nothing changed); kv_release(slot) returns
  // them (begin() does too). 0 (the default): every slot owns capacity() tokens and kv_reserve always succeeds.
  virtual int64_t kv_pool_tokens() const { return 0; }
  virtual int64_t kv_free_tokens() const { return 0; }
  // Without a pool: the tokens of context the slots hold now, for /metrics (-1 = not reported: no KV series).
  virtual int64_t kv_fill_tokens() const { return -1; }
  virtual bool kv_reserve(int slot, int64_t tokens) { (void)slot, (void)tokens; return true; }
  virtual void kv_release(int slot) { (void)slot; }
  // The prefix cache. snap_capacity() > 0: the model keeps snapshots of a slot's sequence state (what
  // is not in its KV pages: the recurrent states, a drafter's rings) and a request may continue another's sequence:
  //   snap_save(slot): the slot's state at its position, right after a prefill call, into the store: an id, or -1 when
  //     the store is full (the engine frees one and asks again);
  //   snap_restore(slot, id): the slot back at the snapshot's position. Its KV pages below that position must be the ones
  //     the snapshot was taken over (the same slot, no write below it since);
  //   snap_fork(dst, src, id): slot dst gets a copy of slot src's KV pages below the snapshot's position (dst reserved
  //     them) and the snapshot's state (src may be decoding: it writes only at or past its own position);
  //   snap_free(id);
  //   snap_live(slot) / resume(slot): the slot's own live state (its last sequence at its position) can take a prefill
  //     call next / resume it there instead of begin();
  //   kv_trim(slot, tokens): keep the pages of positions [0, tokens) only; kv_held_tokens: positions the slot holds pages for;
  //   prefix_strict(): a state at position p continues only a sequence whose token p is the one the slot saw there (a
  //     drafter wrote its KV row p - 1 from it); snap_align(): see below.
  virtual int snap_capacity() const { return 0; }
  virtual int snap_save(int slot) { (void)slot; return -1; }
  virtual void snap_restore(int slot, int id) { (void)slot, (void)id; }
  virtual void snap_fork(int dst, int src, int id) { (void)dst, (void)src, (void)id; }
  virtual void snap_free(int id) { (void)id; }
  virtual bool snap_live(int slot) const { (void)slot; return false; }
  virtual void resume(int slot) { (void)slot; }
  virtual void kv_trim(int slot, int64_t tokens) { (void)slot, (void)tokens; }
  virtual int64_t kv_held_tokens(int slot) const { (void)slot; return 0; }
  virtual int kv_page_tokens() const { return 64; }
  // Work the model does while the engine has nothing to run (qwen38: KV lending's refills), at most `budget`
  // units per call (a few ms); returns the units done (0: none left). The engine calls it until 0 or a request arrives.
  virtual int idle_work(int budget) { (void)budget; return 0; }
  // Prefix-cache startup pinning: pins the host buffers of up to `n` snapshot ids ahead of first use and returns how
  // many were pinned (0 when all are pinned, or when the model has no prefix cache). snap_prepin_done() reports whether
  // every snapshot host buffer is already pinned (true by default for models without host-buffer prepinning).
  // BatchEngine finishes this before advertising ready() (/health -> 200) or admitting requests.
  virtual int snap_prepin(int n) { (void)n; return 0; }
  virtual bool snap_prepin_done() const { return true; }
  // KV lending (qwen38). kv_blocks_lend(slot): the slot holds KV pages above the lend keep (they keep lent
  // experts out of VRAM); kv_reserve_lends(slot, tokens): that reservation would give lent experts back.
  virtual bool kv_blocks_lend(int slot) const { (void)slot; return false; }
  virtual bool kv_reserve_lends(int slot, int64_t tokens) const { (void)slot, (void)tokens; return false; }
  // snapshots only at multiples of this, and prefill calls that start and end at its multiples with at least this many
  // rows compute every row as a cold prefill does (qwen35: 64): the engine sizes a
  // continued prompt's calls so (pf_call_rows, pc_cut)
  virtual int snap_align() const { return 1; }
  // YaRN per request. Tier t holds positions < rope_tier_limit(t), ascending (the last = the
  // capacity); a fresh sequence runs in the tier set_rope_tier names (after begin, before its first prefill). One tier =
  // one factor for every request.
  virtual int rope_tiers() const { return 1; }
  virtual int64_t rope_tier_limit(int t) const { (void)t; return capacity(); }
  virtual void set_rope_tier(int slot, int t) { (void)slot, (void)t; }
  virtual bool prefix_strict() const { return draft_depth(1) > 0; }
  // c829: prompt-chunk row skipping (the DeepSeek bridge's PF_SKIP cone, c793) leaves the rings of the skipped rows empty in a snapshot, so a snapshot
  // is safe to resume only when the continuation is at least as long as the prompt that made it (the single-user path's rule, c809 PfxMark::n_src).
  // snap_continue_ok(id, prompt_len): may snapshot id continue a prompt of prompt_len tokens? snap_min_len(): the model's snapshots carry that
  // constraint, so in-flight prefix sharing (pc_leader) must not hold a waiting prompt shorter than the leader (a shorter one cannot use its snapshot).
  virtual bool snap_continue_ok(int id, int64_t prompt_len) const { (void)id, (void)prompt_len; return true; }
  virtual bool snap_min_len() const { return false; }
  // Snapshots from inside a prefill call. snap_inside(): the model can; snap_arm(slot,
  // pos) before the slot's next prefill call (pos a multiple of snap_align strictly inside it): the call also captures the
  // state at pos; snap_take() right after the call stores it (an id; -1 = the store is full: free one and ask again; -2 =
  // nothing captured). The engine then keeps a request's prefix_mark cut inside one call instead of ending a call there.
  virtual bool snap_inside() const { return false; }
  virtual void snap_arm(int slot, int64_t pos) { (void)slot, (void)pos; }
  virtual int snap_take() { return -2; }
  // Whether continuing slot's state (snapshot id, -1 = its live state) keeps the model's own derived per-position state
  // complete (qwen35: the trained sparse-attention selector's resident index; false = the continuation runs without it).
  // Reported by the XEN_PC_LCP_LOG diagnostic.
  virtual bool prefix_tracked(int slot, int id) const { (void)slot, (void)id; return true; }
  // snap_fork maps dst's pages below the snapshot onto the source's (refcounted) and accepts a dst holding fewer pages
  // than that (BatchConfig::prefix_fork_unshared then reserves the rest after the fork)
  virtual bool kv_fork_shares() const { return false; }
  // Tier-2 spill (BatchConfig::kv_spill_dir, model/kv_spill.hpp): what the engine is about to throw away goes to NVMe
  // and comes back on the next turn of the same conversation, instead of the whole prompt being prefilled again.
  //   spill_on(): the model has a spill store (its own --kv-spill-dir; off by default, and then none of these run).
  //   snap_spill(slot, id): the bytes behind a snapshot — its pinned host buffers plus the host-side state (position, the
  //     YaRN rope delta, the PLE context) — are written to the store; a key, 0 = nothing was written. The id stays the
  //     engine's to free as usual: what the tier wins back is the slot's KV pages and the table's place, not
  //     driver-pinned bytes (nothing in this codebase releases a snapshot's host buffers; the store reuses them).
  //   kv_spill(slot, tokens): the slot's KV pages of positions [0, tokens) are copied out to the store while the slot
  //     still holds them; a key, 0 = nothing written.
  //   kv_restore(slot, key, tokens): the bytes of a KV record go into slot's pages, which the caller has reserved for
  //     them (kv_reserve(slot, tokens) or more). false = the record is gone (the cap took it, or a bad file).
  //   snap_restore_disk(slot, key): the snapshot's bytes come back from the store and the slot stands at its position,
  //     as after snap_restore. false = gone; the caller takes the cold path.
  virtual bool spill_on() const { return false; }
  // Ephemeral Tier-2 store (e.g. in-process Host-RAM swap, --kv-spill-dir ram): no index.bin on disk and no
  // shutdown flush (contents vanish on process exit).
  virtual bool spill_ephemeral() const { return false; }
  virtual uint64_t spill_model_tag() const { return static_cast<uint64_t>(vocab()); }
  virtual void spill_clear() {}
  // Whether a slot's KV goes to the store as a record of its own (kv_spill / kv_restore) beside the snapshot record.
  // A shared pool always needs it. A model with fixed per-slot KV that snap_spill does not write must return true too:
  // without the KV record a reload puts the snapshot over whatever sequence the slot's KV held last.
  virtual bool spill_kv_record() const { return kv_pool_tokens() > 0; }
  virtual uint64_t snap_spill(int slot, int id) { (void)slot, (void)id; return 0; }
  virtual uint64_t kv_spill(int slot, int64_t tokens) { (void)slot, (void)tokens; return 0; }
  virtual bool kv_restore(int slot, uint64_t key, int64_t tokens) { (void)slot, (void)key, (void)tokens; return false; }
  virtual bool snap_restore_disk(int slot, uint64_t key) { (void)slot, (void)key; return false; }
  // The bytes of a record the engine has consumed (they live on a slot now) leave the store: the space is the cap's to
  // keep for the sequences still spilled. A key of 0 is skipped; a record already gone is not an error.
  virtual void spill_drop(uint64_t kv_key, uint64_t snap_key) { (void)kv_key, (void)snap_key; }
  // kv_spill of an image that belongs to the snapshot record snap_key (a store may keep or evict the two
  // together, and stop a save whose snapshot is already gone). The default ignores the pairing.
  virtual uint64_t kv_spill_for(int slot, int64_t tokens, uint64_t snap_key) {
    (void)snap_key;
    return kv_spill(slot, tokens);
  }
  // the store still holds record `key` (a reload checks the snapshot before it reads a multi-GiB KV image). The
  // default says yes, and the reload itself answers the miss.
  virtual bool spill_has(uint64_t key) const {
    (void)key;
    return true;
  }
  // The store's bytes on disk now (its cap's accounting), for the engine's stats.
  virtual uint64_t spill_disk_bytes() const { return 0; }
  // Records the store's cap or record bound removed, for the engine's Stats::spill_evictions.
  virtual uint64_t spill_evictions() const { return 0; }
};

struct BatchConfig {
  ModelInfo model;              // name, max_model_len (0 = the model's capacity), defaults
  std::vector<int32_t> eos_ids; // generation stops at these (unless ignore_eos)
  AdmissionConfig admission;
  double log_interval_s = 10.0; // stderr status line while busy; 0 = off
  // While any request decodes, a prefill call is sized so that it takes about this long
  // (ms), from a cost model (fixed + per row) fitted to the engine's own recent prefill calls.
  // 0 = off: full prefill_chunk calls always.
  double prefill_stall_ms = 0;
  // XEN_ADAPTIVE_PREFILL (opt-in, off by default): while any request decodes, the prefill call's target duration
  // is the call's fixed cost (the cheapest measured call since warm-up) plus one measured decode step (median of the
  // last 16 steps, at least 8 ms); prefill_stall_ms above 0 caps the added part. The row budget moves one 64-row
  // quantum per completed call (up when the call's measured time is under the target by more than a dead band, down
  // when over, hold inside it; a call over twice the target cuts the budget proportionally at once), and stays
  // within [256 rows or the chunk, prefill_chunk]. One managed quantity: the effective prefill row budget.
  // Off: every decision is exactly the static stall-budget path (prefill_stall_ms <= 0 = whole chunks).
  bool adaptive_prefill = false;
  // While any request decodes, a prompt prefilled in one call (it fits the call: a short
  // prompt) whose call is predicted longer than this (ms) runs in parts of whole layers with a decode
  // step between them (bit-identical to one call; its first token comes those steps later). Longer
  // prompts keep whole stall-budget calls. 0 = off. Calls with prompt logprobs never split.
  double prefill_part_ms = 0;
  // The waiting prompts one prefill call may carry (StepModel::prefill_begin_many; 0 / 1 = one
  // request per call). A member's rows are those of its own call, so replies do not change.
  int prefill_merge = 0;
  // Burst admission (64 clients arriving at once waited ~8 s for the last first token). While at least
  // pf_burst_min requests still wait to prefill and others decode, the loop runs their prefill calls back to back (the
  // calls the idle loop would run, whole, no stall budget) instead of one call per decode step, for at most
  // pf_burst_ms since the last decode step; then a decode step runs and the burst may start again. Only calls of at most
  // pf_burst_rows rows join (a long prompt keeps the stall-budgeted parts). Scheduling only: every request's tokens are
  // the same. 0 = off (the default).
  int pf_burst_min = 0;
  double pf_burst_ms = 300;
  int pf_burst_rows = 1024;
  // with a burst, a merged call stops adding members when the sum of their lone calls' predicted ms passes this, and a
  // call starts only if it fits in what is left of pf_burst_ms (0 = off: no time cap). Scheduling only.
  double pf_group_ms = 0;
  int sample_threads = 4;       // host threads sampling the rows of a step (1 = serial)
  // Prompt ids >= the vocabulary name image rows (the model's image input); the host sampler's penalties see
  // this token there (the input id of an image position in the model's format; -1: such ids are left out of the
  // penalties).
  int32_t media_token = -1;
  // The same per id (videos name the video token); empty = media_token for every id >= the vocabulary.
  std::function<int32_t(int32_t)> media_token_of;
  // The prefix cache, when the model has one (StepModel::snap_capacity() > 0). A finished request
  // leaves its sequence on its slot (parked: its KV pages, its live state and the snapshots taken after its prefill
  // calls); a new request continues the longest prefix of its prompt some slot holds a usable state for (in place on a
  // parked slot, or a copy of the KV into another slot), and prefills only the rest. false = every request from position 0.
  bool prefix_cache = true;
  int prefix_min_tokens = 256;   // a shorter common prefix is not reused (a slot's history is not given up for it)
  // A request's SamplingParams::prefix_mark (the server: where a chat's generation prompt starts) cuts a prefill call near
  // there (pc_cut: a snapshot the conversation's next turn continues from) when the mark is at least this far into the
  // prompt. The cut costs an extra call; below the mark the prompt is cheap to redo.
  int prefix_mark_min = 1024;
  // With a model that snapshots inside a prefill call (StepModel:snap_inside), the cut's
  // snapshot is taken inside the call that spans it instead of ending a call there (the same state bits, no extra call).
  // false = the cut calls (an A/B switch for probes; no server setting).
  bool prefix_inside = true;
  // In-flight prefix sharing: a waiting request whose prompt starts like the prompt a running request is still
  // prefilling waits for that prefill to pass their common part (its snapshot is taken there) and forks from it,
  // instead of prefilling the same tokens again in another slot (BatchEngine::pc_leader). Only for a common part of
  // prefix_min_tokens or more that the running request has not prefilled yet. false = every request placed at once (an
  // A/B switch for tests and probes; no server setting).
  bool prefix_share = true;
  // A parked sequence's live state after its decode steps is a valid continuation, but its output rows were computed by
  // decode steps where the run without the cache prefills them: other last bits, so a reply can differ from the cold
  // run's. false = a request continues from the snapshot at its previous prompt's mark instead and prefills
  // the reply again (results identical to the run without the cache); true = no reply re-prefill, and the live state
  // continues a prompt however few rows follow it (no snap_align rule for it: its numerics are not a cold prefill's).
  bool prefix_live = false;
  // Snapshot policy switches (all off = the policy above, bit for bit). The server turns prefix_mark_last and
  // prefix_slot_reserve on unless told otherwise (serve::Options::pc_mark_last / pc_slot_reserve) and takes
  // prefix_fork_unshared from XEN_PC_FORK_UNSHARED. See pc_cut / pc_free_one / place.
  // prefix_mark_last (XEN_PC_MARK_LAST=1): the mark's own aligned position is the request's cut also when it is the cold
  // run's last call start (the prompt ends less than snap_align after it), and the snapshot at the prompt's last aligned
  // call end is a mark too. Today's rule keeps snap_align rows after a cut, so with snap_align == prefill_chunk the cut
  // lands one chunk below the snapshot the next turn continues from, and that one stays plain: once the store is full of
  // marks a plain save finds nothing it may displace and is not taken at all. No call boundary moves: outputs are unchanged.
  bool prefix_mark_last = false;
  // prefix_slot_reserve (XEN_PC_SLOT_RESERVE=1): one snapshot per slot is never given up for another slot's snapshot: a
  // parked slot's newest one its next turn can continue from (below its last prompt's end with a drafter, at or below
  // it without: prefix_strict), a running slot's newest. The store's LRU runs over the rest; the asking slot's own
  // snapshots are thinned as before; marks keep their rule.
  bool prefix_slot_reserve = false;
  // prefix_fork_unshared (XEN_PC_FORK_UNSHARED=1): a fork onto another slot whose pages below the snapshot the model
  // shares (StepModel:kv_fork_shares) counts and reserves the pages past it only, after the fork. The same pages end up
  // mapped (the outputs are unchanged); only the transient double reservation of [0, R) goes.
  bool prefix_fork_unshared = false;
  // Tier-2 KV spillover (the server's --kv-spill-dir / --kv-spill-gib, model/kv_spill.hpp). Off ("") by default: then
  // nothing here runs and the prefix cache behaves exactly as before. With a directory, a parked sequence whose pages
  // are taken (or whose whole cache entry is dropped) has its KV page image and its newest snapshot written to NVMe
  // atomically (.tmp + fsync + rename), and its history stays in the engine's Tier-2 index: the next turn that matches
  // it reads the bytes back onto a slot and prefills only the new tail, instead of the whole prompt from token 0.
  std::string kv_spill_dir;
  double kv_spill_gib = 0;  // the cap over the directory; 0 = uncapped (the disk's own room is the limit)
  int kv_spill_records = 64;  // at most this many sequences held on disk (the least recently used go first; 0 = no bound)
  int64_t kv_spill_min_tokens = 1024;  // a sequence shorter than this is not worth a write and a cold prefill is taken
  // The thinking budget (--thinking-budget / XEN_THINKING_BUDGET, 0 = off: no request is touched and the engine decodes
  // exactly as before). With N > 0 a request whose prompt ends inside its reasoning block (SamplingParams::reasoning_open,
  // the server sets it for a thinking chat) may emit N reasoning tokens; at the Nth the engine closes the block itself:
  // the request's pending drafts are dropped, its closing string (thinking_close, the encoded --thinking-end-str) is
  // emitted one token per step in place of the model's picks, and the request keeps generating its answer with the
  // tokens `max_tokens` still leaves it. The same cut fires earlier when the budget would otherwise run out inside the
  // close and leave the answer empty: fewer than thinking_close.size() + kThinkingHeadroom tokens of `max_tokens` left.
  // A request that closes its own block first (it emits thinking_end) is never touched. Not implemented yet: a request
  // with a structured-output constraint should close with the bare thinking_end token only (it gets the whole close).
  int thinking_budget = 0;
  std::vector<int32_t> thinking_close;  // --thinking-end-str encoded with the checkpoint's tokenizer (empty = no cut)
  // The tokens a reply opens its reasoning with, when the model writes them itself (Muse-Glimmer: " to=self<|message|>"; empty =
  // the prompt ends inside the block). A reply that opens another way does not reason: its request is left alone.
  std::vector<int32_t> thinking_open;
  int32_t thinking_end = -1;            // the id of "</think>" (the block's own end; -1: the tokenizer has no such token)
  static constexpr int kThinkingHeadroom = 8;  // answer tokens the close must leave room for
  // KV lending vs the prefix cache (qwen38, StepModel::kv_blocks_lend). lend_park_s: a parked sequence holding pages above
  // the lend keep is dropped after this many seconds parked (its experts are lent again while idle; 0 = never).
  // lend_pressure: when a reservation would give lent experts back, first drop parked sequences holding pages above the
  // keep, least recently used first: "kv" = never (KV wins, the experts go), "lru" = any such parked sequence, "idle" =
  // those parked at least lend_grace_s.
  double lend_park_s = 3600;
  std::string lend_pressure = "kv";
  double lend_grace_s = 60;
  // The draft depth of a speculative step chosen from the running requests' acceptance
  // (per request: an average of each draft position's acceptance given the ones before it, over its recent steps) and the
  // engine's own step times per (sequences, rows per sequence): the depth in [0, StepModel::draft_depth(n)] with the most
  // tokens per ms, held unless another is better by depth_margin; every depth_explore-th step drafts the full depth (the
  // positions past a lower depth keep being measured), at most one change per depth_hold steps at a sequence count.
  // false = always draft_depth(n).
  bool adaptive_depth = true;
  double depth_margin = 0.10;
  int depth_hold = 32;  // spec steps at one sequence count between two depth changes
  int depth_explore = 16;
  // With a model that takes unequal segments (StepModel::unequal_segments) and adaptive_depth,
  // a depth per request: the k requests with the most expected tokens draft d tokens each, the rest none, the (k, d) with
  // the most expected tokens per ms (also where one depth for all is 0). false = one depth for all.
  bool unequal_segments = true;
  // Lookup drafting: with a drafter loaded, a step's drafts may come from the
  // request's own tokens instead: the latest earlier occurrence of its last `lookup` tokens (prompt + output) proposes the
  // tokens that followed it (up to the step's depth). Used for a step when, for every decoding request, the lookup's recent
  // yield (each proposal scored against the tokens that came, also on steps it did not draft) beats the drafter's; the
  // model's drafter pass of that step is skipped (its context deferred). Lossless: drafts only decide how many tokens a
  // verify keeps. 0 = off; else the match length (2..8).
  int lookup = 0;
  // Lossless suffix/n-gram context copy lookup (--copy-lookup / XEN_MUSE_COPY_LOOKUP): flat multi-occurrence 4-gram
  // index with backward suffix extension, cursor continuation, instant cold-hit gate, and adaptive long-span verify
  // (up to StepModel::lookup_seg_rows_max() rows when N == 1). Lossless: every proposed token is verified identically.
  bool copy_lookup = false;
  // Lossless BurstEdit M=32 (--burst-edit 1 / XEN_BURST_EDIT, default OFF): SuffixDrafterV5 with Edit-Bridge
  // local cursor re-sync, M=32 Xe2-aligned burst chains, 16-node multi-branch suffix trees, and per-slot dispatch.
  bool burst_edit = false;
  // Rows by the drafts' confidence: with a model that offers it (StepModel::conf_layouts), a step's rows go to the
  // drafts most likely accepted - k requests verify b rows, the rest b2 - among a fixed set of layouts whose step
  // graphs were recorded ahead, the one of the most expected tokens per ms (StepModel::conf_update_ms). A draft's
  // chance is learned per (draft position, the drafter's probability of it). Lossless: the rows only decide how many
  // drafts a verify can keep. false = off.
  bool conf_rows = false;
  // env XEN_CONF_LOGIT_BINS=1 (with conf_rows): a draft's probability is binned on logit(q) (16 bins over [-4, 9]) instead
  // of q (10 linear bins). Lossless: only the layout choice moves. false = off (as before).
  bool conf_logit_bins = false;
  // env XEN_VERIFY_FETCH=1: a speculative step's readbacks - the picks and the sampling candidates - are queued
  // behind its verify (StepModel::fetch_after_verify): one host wait per verify instead of three. Lossless: the same
  // kernels, buffers and values. false = off (as before).
  bool verify_fetch = false;
  // env XEN_STEP_TIMERS=1: the speculative step's host timeline, printed per 512 steps (one sequence / more).
  bool step_timers = false;
  // env XEN_PF_COALESCE_MS (0..2000, default 0 = off) & XEN_PF_COALESCE_MIN (2..16, default 4): while other streams
  // decode, briefly hold a small waiting set of short mergeable prompts (up to pf_coalesce_ms since the oldest arrived)
  // so staggered arrivals coalesce into one merged / fused prefill call. Never holds when nothing decodes (0 ms at 1u),
  // during burst mode, when any non-mergeable prompt waits, or once pf_coalesce_min prompts are ready.
  double pf_coalesce_ms = 0;
  int pf_coalesce_min = 4;
};

// Parse XEN_PF_COALESCE_MS (integer 0..2000, default 0) and XEN_PF_COALESCE_MIN (integer 2..16, default 4) from an
// env-lookup callable returning const char* (nullptr or "" = default). Throws std::invalid_argument on bad values.
template <class Get>
void pf_coalesce_parse(Get get, double &ms, int &min_n) {
  ms = 0;
  min_n = 4;
  auto parse_int = [](const char *name, const char *v, long lo, long hi) -> int {
    char *end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < lo || n > hi)
      throw std::invalid_argument(std::string(name) + "=" + v + ": integer in " + std::to_string(lo) + ".." + std::to_string(hi));
    return static_cast<int>(n);
  };
  if (const char *v = get("XEN_PF_COALESCE_MS"); v && *v) ms = static_cast<double>(parse_int("XEN_PF_COALESCE_MS", v, 0, 2000));
  if (const char *v = get("XEN_PF_COALESCE_MIN"); v && *v) min_n = parse_int("XEN_PF_COALESCE_MIN", v, 2, 16);
}

// A scratch request of the warm-up: its output is dropped.
struct WarmRequest {
  std::vector<int32_t> prompt;
  SamplingParams params;
};

class BatchEngine final : public Engine {
 public:
  static constexpr int kIdleBudget = 64;  // StepModel::idle_work units per call (qwen38: 64 lent experts)
  BatchEngine(StepModel &m, BatchConfig cfg);
  ~BatchEngine() override;

  void start(EventSink *sink) override;
  void stop() override;
  void submit(uint64_t id, std::vector<int32_t> prompt, const SamplingParams &params) override;
  void cancel(uint64_t id) override;
  Stats stats() const override;
  const ModelInfo &model() const override { return cfg_.model; }
  bool ready() const override { return ready_bits_.load(std::memory_order_acquire) == 0; }
  void drop_slot_cache(int slot) override;  // c809: runs on the loop thread; returns when the slot's cache is gone (a running slot is left alone)
  // Hold ready() false (/health -> 503) across backend startup phases outside warm_up() itself (e.g. bound-bucket
  // graph recording or auto KV-pool sizing).
  void set_warmup_pending(bool pending) {
    if (pending) ready_bits_.fetch_or(kWarmupPending, std::memory_order_acq_rel);
    else ready_bits_.fetch_and(~kWarmupPending, std::memory_order_acq_rel);
  }
  // Warm-up before serving: the first use of a shape pays one-time costs
  // (the first prefill call, step / drafter graph recording). Runs the waves through the step
  // loop one after another (a wave's requests submitted together, the next wave once all finished),
  // output dropped, then clears what they leave behind: the stats and the prefill cost model's
  // samples. Call before start(), not while serving. Returns the wall time in ms; throws if a
  // request ended in an error.
  double warm_up(const std::vector<std::vector<WarmRequest>> &waves);
  // Re-read the model's KV pool into stats() (kv_pool_tokens, kv_used_tokens) after the model re-sized it outside a step
  // (qwen35's kv_fit after the warm-up); /v1/models reports it. Call before start(), not while serving.
  void kv_refresh() { kv_stats(); }
  // The never-OOM memory governor's admission gate (util/memory_governor.hpp). While paused, no waiting request is
  // admitted into a free slot: the queue keeps its order and its deadline, running requests decode on, and the
  // first admission after the pause clears takes the oldest waiting request. Set from any thread (the governor's
  // poll runs on the serving loop; the flag is atomic so a backend may also set it from a watchdog).
  void set_admission_paused(bool paused) { admission_paused_.store(paused, std::memory_order_release); }
  bool admission_paused() const { return admission_paused_.load(std::memory_order_acquire); }
  // The governor's prefix-cache trim: drop the least recently used parked slot's cache and its KV pages (written to
  // the Tier-2 spill store first when one is open). Returns true when a slot was trimmed. Runs on the loop thread
  // (the governor's poll does); a no-op when the prefix cache is off.
  bool governor_trim_prefix_cache();
  // The governor's poll hook: `fn` runs once per scheduler loop iteration, on the loop thread, before admission
  // (so a level it decides takes effect in the same iteration). It must be cheap: the governor throttles its own
  // probe (XEN_NEVER_OOM_POLL_MS), so the steady-state cost is one clock read per loop. Empty = no hook. Set before
  // start(), not while serving.
  void set_loop_hook(std::function<void()> fn) { loop_hook_ = std::move(fn); }
  // Rows of the next prefill call while requests decode (the stall budget through the cost model).
  int budget_rows() const;
  std::pair<double, double> pf_fit() const;  // prefill call ms = a + b rows, from the recent calls
  // Adaptive budget (XEN_ADAPTIVE_PREFILL): rows for the next call starting at prompt position start_pos while
  // others decode, from the measured decode step time and the completed calls' measured times. adaptive_rows() also
  // applies the hysteresis to the budget in force (one decision per prefill call); adaptive_rows_at() is pure.
  int adaptive_rows(int64_t start_pos);
  int adaptive_rows_at(int64_t start_pos) const;
  // The adaptive cost fit at start_pos: call ms = a + b * rows (b includes the context term c * start_pos).
  std::pair<double, double> adaptive_fit(int64_t start_pos) const;
  double adaptive_fixed_ms() const;  // the cost model's fixed part (cheapest recent call)
  double adaptive_call_median_ms() const;  // median ms of the recent budget-limited calls at the budget in force
  double decode_step_median_ms() const;  // median of the recent measured decode steps (0: none yet)
  void record_prefill_adaptive(int rows, double ms, int64_t start_pos);  // a completed call's adaptive sample
  void record_step_ms(double ms);  // one measured decode step (engine thread; public for host tests like pf_fit)

 private:
  // A prompt token's logprob target: an image id (>= the vocabulary) scores the image token (the input id of an image
  // position in the model's format); -1 (no target) without BatchConfig::media_token
  int32_t media_lp(int32_t t) const { return t < m_.vocab() ? t : cfg_.media_token_of ? cfg_.media_token_of(t) : cfg_.media_token; }
  using clock = std::chrono::steady_clock;
  struct Submit {
    uint64_t id = 0;
    std::vector<int32_t> prompt;
    SamplingParams params;
    clock::time_point t_submit;
    // in-flight prefix sharing: it waits for request hold_id's prefill to reach hold_len (pc_leader)
    bool held = false;
    uint64_t hold_id = 0;
    int64_t hold_len = -1;
  };
  struct Req {
    uint64_t id = 0;
    std::vector<int32_t> prompt;
    SamplingParams params;
    std::unique_ptr<Sampler> sampler;  // host path only
    std::vector<Sampler::Row> prep;  // its verify rows, prepared in parallel (spec_step)
    std::vector<Sampler::LpStats> prep_lp;  // their logprob statistics (host rows with logprobs)
    std::unique_ptr<TokenConstraint> constraint;
    int slot = -1;
    size_t prefilled = 0;              // prompt tokens on the model
    int64_t pos = 0;                   // tokens on the slot
    int32_t next = -1;                 // the last emitted token (fed by the next decode step)
    int32_t generated = 0;
    bool host = false;                 // needs logits on the host
    std::vector<TokenLogprob> prompt_lps;  // prompt logprobs, sent with the first event
    std::vector<int32_t> drafts;           // speculative: the drafts for the next step
    std::vector<int> tree;  // their parent rows when they are a tree (StepModel::draft_parents)
    clock::time_point t_submit, t_admit;
    clock::time_point t_first{};       // its first emitted token (XEN_REQ_LOG, the time per output token)
    clock::time_point t_last{};        // its latest step's first token (the inter-token latency)
    size_t cached = 0;                 // prompt tokens continued from the prefix cache (first event, XEN_REQ_LOG)
    uint32_t dec_steps = 0;            // XEN_REQ_LOG: decode steps it took part in
    uint64_t dec_peers = 0;            // XEN_REQ_LOG: the other requests in those steps, summed
    // (shared KV pool): the emitted tokens, the submitted prompt's length; a preempted request (its pages taken
    // for another) waits in resume_ and recomputes its KV: prompt = the submitted prompt + every emitted token
    std::vector<int32_t> out;
    size_t prompt_len = 0, prompt_counted = 0;  // prompt_counted: prompt tokens already in Stats::prompt_tokens
    bool resumed = false;  // re-prefilling after a preemption (no prompt logprobs, no TTFT sample)
    int64_t snap_armed = -1;  // the cut position its current prefill call captures a snapshot at (snap_arm)
    int64_t share_cut = -1;   // a snapshot is taken here: waiting requests continue from it (pc_leader; set per loop)
    bool preempt = false;  // marked in this loop's KV check: moves to resume_ after the step
    int tier = 0;  // its YaRN tier (StepModel::rope_tiers); past the tier's positions it resumes in the next
    bool aborted = false;  // its split prefill call was dropped (the slot's live state is undefined)
    bool no_cache = false;  // its slot's state was out of step with the engine's (KvCapacityError): placed again without the prefix cache
    bool pc_dropped = false;  // finished, its pages taken in this loop's KV check: nothing to park
    // draft position j's acceptance given j - 1 accepted (-1: unseen); 15 positions (kDepthMax)
    float acc_p[15] = {-1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f};
    int acc_n[15] = {};  // its observations
    // lookup drafting (BatchConfig::lookup): the request's tokens (prompt, then each emitted one), the index of its
    // `lookup`-token windows (hash -> the position after the latest occurrence whose next token is known), the proposals
    // not yet scored (position, tokens), each drafter's recent yield (tokens per step) and whether this step's drafts are
    // the lookup's
    std::vector<int32_t> lk_hist;
    std::unordered_map<uint64_t, int32_t> lk_idx;
    size_t lk_indexed = 0;  // windows ending before this position are in lk_idx
    std::deque<std::pair<size_t, std::vector<int32_t>>> lk_pend;
    float lk_yield = 1.f, df_yield = 4.f;
    bool lk_used = false;
    bool burst_tree = false;
    int32_t burst_src = -1;
    std::unique_ptr<SuffixDrafterV5> burst_drafter;
    // Lossless context copy lookup (BatchConfig::copy_lookup): flat direct-mapped 4-gram table storing up to 4
    // recent positions per bucket (zero per-insert heap allocs), plus cursor continuation and streak/cooldown state.
    struct CopySlot {
      uint32_t tag = 0;
      int32_t pos[4] = {};
      uint8_t n = 0;
      uint8_t next = 0;
    };
    std::vector<CopySlot> cp_tab;
    size_t cp_indexed = 0;
    int32_t cp_src = -1;
    int cp_streak = 0;
    int cp_last_acc = 0;
    int cp_cool = 0;
    bool lay_draft = false;  // drafting in pick_layout's last layout (kept unless another leads by kLayStick)
    bool lay_deep = false;  // in pick_deep's deeper class (kept likewise)
    std::vector<float> conf;  // its drafts' probabilities under the drafter (StepModel::draft_probs; empty: unknown)
    // The thinking budget (BatchConfig::thinking_budget): reasoning tokens the request may still emit before the engine
    // closes its reasoning block (-1: not counting, because the feature is off, the request does not start inside its
    // reasoning, it already closed the block itself, or the engine cut it), and the closing tokens still to emit.
    int32_t think_left = -1;
    std::vector<int32_t> think_force;
    bool think_forced_tail = false;  // the last token emitted was the engine's close, not the model's pick (its drafts would continue the pick)
  };
  // A row to sample on the host: in (logits row), out (token, its logprob).
  struct Pick {
    Req *r = nullptr;
    const float *row = nullptr;
    const int32_t *cid = nullptr;  // the row's candidates instead of row (cn > 0)
    const float *cval = nullptr;
    int cn = 0;
    int32_t tok = -1;
    TokenLogprob lp;
    bool has_lp = false;
  };

  void loop();
  bool is_stop(const Req &r, int32_t tok) const;
  // Emits token `tok` for r (appends to ev); returns the finish reason (none = continues). `forced`: the engine's own
  // token (a thinking close) rather than the model's pick, so the request's stop tokens do not end it.
  // itl_out: when non-null, this request's inter-token gap goes to *itl_out instead of itl_add_ (the parallel
  // sampling workers hand their gap back this way, one slot per request; the engine thread merges them after the
  // loop). The engine thread's own callers leave it null and observe directly.
  Finish emit(Req &r, int32_t tok, TokenLogprob *lp, Event &ev, bool forced = false, double *itl_out = nullptr);
  // ---- the thinking budget (BatchConfig::thinking_budget) ----
  // The feature can do its one job: close the block. With neither a closing string nor the block's end token there is
  // nothing to inject, so every request runs as if the budget were 0.
  bool think_on() const { return cfg_.thinking_budget > 0 && (cfg_.thinking_end >= 0 || !cfg_.thinking_close.empty()); }
  // The request's reasoning block is still the engine's to close (a thinking request, the feature on, no close armed,
  // no constraint that would have to swallow the injected tokens).
  bool think_open(const Req &r) const {
    return think_on() && r.params.reasoning_open && r.think_left >= 0 && r.think_force.empty() && !r.constraint;
  }
  // The close is armed: its tokens go out one per step in place of the model's picks.
  bool think_pending(const Req &r) const { return !r.think_force.empty(); }
  // The next token to emit: the model's pick, or the armed close's next token when one is pending.
  int32_t think_take(Req &r, int32_t tok) {
    if (r.think_force.empty()) return tok;
    const int32_t t = r.think_force.front();
    r.think_force.erase(r.think_force.begin());
    return t;
  }
  // The block ran out its budget, or `max_tokens` no longer leaves room for the close and an answer.
  bool think_due(const Req &r) const;
  // Arm the close: drop the request's pending drafts (they continue the reasoning the cut abandons), queue its closing
  // tokens and count the cut.
  void think_cut(Req &r);
  // Logprobs on the model's side (device_logprobs) for the rows of the last step / verify:
  // row i belongs to reqs[i] (null: no logprobs wanted) and emitted toks[i]. Fills lps[i] (one model call).
  void device_lps(const std::vector<const Req *> &reqs, const int32_t *toks, std::vector<TokenLogprob> &lps);
  // the T of StepModel:logits_cands for a step's requests (the largest top_k of its host requests),
  // or 0 when one of them reads more than its top_k (a mask, a modifier, top_k off or above cand_tiles(), logprobs
  // without device_logprobs() or above kDevLpTop best).
  int cands_for(const std::vector<const Req *> &reqs) const;
  static constexpr int kDevLpTop = 20;  // the most top_logprobs the model's records carry (kernels::kLpMaxTop)
  void retire(size_t i, Finish f);
  // pages for the next decode step of the requests in cand (indexes in active_), oldest admitted first; when
  // the pool is out, the youngest other request is preempted (marked; pages released now). A request no preemption can
  // serve ends with length (appended to done). Returns the requests that decode this step.
  std::vector<size_t> kv_ensure(const std::vector<size_t> &cand, std::vector<std::pair<size_t, Finish>> &done);
  void preempt_now(size_t i);  // mark + release the pages (+ abort its split prefill)
  void kv_stats();
  void sample_rows(std::vector<Pick> &picks);   // host picks of a step, rows in parallel
  void parallel(size_t n, const std::function<void(size_t)> &fn);
  void record_prefill(int rows, double ms);
  // One speculative step over the decoding requests dec (indexes in active_,: all of them
  // in one verify); appends their events, and (i, reason) to done.
  void spec_step(const std::vector<size_t> &dec, std::vector<std::pair<size_t, Finish>> &done, uint64_t &gen_add);
  // Adaptive draft depth (BatchConfig::adaptive_depth).
  // kDepthMax 15: a whole 16-row segment of one sequence (XEN_SEG_ROWS 16, XEN_DRAFT_DEPTHS); the
  // model's depth table (7 by default) caps every pick.
  static constexpr int kDepthMax = 15, kSeqMax = 64;  // kSeqMax: 64 sequences (qwen38 on four cards)
  static constexpr float kLkAlpha = 0.3f;  // lookup drafting: the weight of a step in each drafter's recent yield
  static_assert(sizeof(Req::acc_p) / sizeof(float) == kDepthMax && sizeof(Req::acc_n) / sizeof(int) == kDepthMax, "acc_p / acc_n per draft position");
  int pick_depth(const std::vector<size_t> &going, int depth_max);
  void depth_observe(Req &r, int drafted, int accepted);
  // Unequal segments on (BatchConfig::unequal_segments, the model's, adaptive depth).
  bool unequal_on() const { return cfg_.unequal_segments && cfg_.adaptive_depth && m_.unequal_segments(); }
  // the next step's depth per going request (their order); expected tokens of a step of r at depth d
  std::vector<int> pick_layout(const std::vector<size_t> &going);
  double expected_tokens(const Req &r, int d) const;
  static constexpr int kHetRows = 128;  // a layout's rows at most (qwen38's 64- / 128-row steps)
  // A request drafting in the layout keeps its place unless another's expected tokens lead by this factor: a request
  // that starts drafting reads every context row deferred while it ran plain.
  static constexpr double kLayStick = 1.15;
  // A layout change needs this much more expected tokens per ms (below depth_margin's 10 %; depth_hold still
  // spaces the changes).
  static constexpr double kLayMargin = 0.03;
  // EMAs of a step's verify ms (the step without the accept) per (sequences, rows) and of its accept (commit + the
  // drafter's pass) per (sequences, drafts after it); counts < 0: warm-up steps to skip (constructor)
  double ver_ms_[kSeqMax + 1][kHetRows + 1] = {}, pass_ms_[kSeqMax + 1][2] = {};
  int ver_n_[kSeqMax + 1][kHetRows + 1], pass_n_[kSeqMax + 1][2];
  int cur_k_[kSeqMax + 1], cur_d_[kSeqMax + 1] = {};  // the held layout (cur_k_ -1: none yet, the constructor)
  uint64_t lay_since_[kSeqMax + 1] = {};
  // Two classes where the one depth for all is > 0 and leaves rows free (StepModel::deep_depth):
  // k requests draft dhi, the rest the one depth d; depth[i] of going[i] is raised in place. The (k, dhi) with the most
  // expected tokens per ms: ms = the verify of the layout's rows (ver_est) + the accept at its deepest draft (deep_ms_,
  // else the model's draft_pass_ms difference to a measured depth). Held as pick_layout's (kLayMargin, depth_hold).
  void pick_deep(const std::vector<size_t> &going, int d, std::vector<int> &depth);
  double ver_est(int N, int rows) const;  // the verify of N segments and `rows` rows: measured, else a measured neighbour scaled by the model's cost, else 0
  double deep_ms_[kSeqMax + 1][kDepthMax + 1] = {};  // EMA of the accept's ms per (sequences, deepest draft after it)
  int deep_n_[kSeqMax + 1][kDepthMax + 1] = {};
  int cur_k2_[kSeqMax + 1] = {}, cur_d2_[kSeqMax + 1] = {};  // the held deeper class (0 requests: none)
  uint64_t deep_since_[kSeqMax + 1] = {};
  bool explore_now_ = false;  // this step's layout is pick_layout's drafting explore (its accept not timed)
  bool lay_steady_ = true;    // this step's drafting requests drafted after the last step too (its pass timed)
  // Rows by the drafts' confidence (BatchConfig::conf_rows). conf_p_[j][b]: draft position j's acceptance given j
  // accepted before it, for drafts whose probability under the drafter falls in bin b of kConfBins over [0, 1] (-1:
  // unseen; the position's engine-wide mean glob_p_ then stands in); conf_tokens: a request's expected tokens at d
  // drafts by them; conf_observe: a verify's outcome; conf_layout: the step's rows per request (dec's order) from the
  // model's layout set, false = the mode does not apply to this step (rr stays).
  static constexpr int kConfBins = 10;  // (BatchConfig::conf_logit_bins: conf::kLogitBins, 16; the table holds the larger)
  float conf_p_[kDepthMax][conf::kBinsMax];
  double conf_tokens(const Req &r, int d) const;
  void conf_observe(const Req &r, int drafted, int accepted);
  bool conf_layout(const std::vector<size_t> &dec, const std::vector<int> &drafts_held, std::vector<int> &rr) const;
  // lookup drafting: index r.lk_hist's new windows, score the pending proposals, and propose up to k tokens after it
  void lk_index(Req &r);
  void lk_score(Req &r);
  std::vector<int32_t> lk_propose(Req &r, int k);
  // context copy lookup (BatchConfig::copy_lookup): flat 4-gram multi-occurrence index + longest backward suffix match
  void cp_index(Req &r);
  std::vector<int32_t> cp_propose(Req &r, int max_k, int &match_len, int32_t &src_pos);
  double spec_ms_[kSeqMax + 1][kDepthMax + 2] = {};  // EMA of a spec step's ms per (sequences, rows per sequence)
  static constexpr int kWarmSteps = 2;
  int step_n_[kSeqMax + 1][kDepthMax + 2];  // timed steps per shape; < 0: warm-up steps still to skip (constructor)
  int cur_depth_[kSeqMax + 1];  // -1: none yet (the constructor)
  uint64_t depth_since_[kSeqMax + 1] = {};  // spec_steps_ at the last change
  float glob_p_[kDepthMax] = {-1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f};  // every request's, the prior of a new one
  uint64_t spec_steps_ = 0;
  // The prefix cache. place: a free slot for a prompt (positions [0, need) of pages), continuing the longest
  // cached prefix when use_cache: returns the slot and sets start (prompt tokens already on it), or -1 (the pages are not
  // free even after evicting parked sequences: nothing changed).
  int place(const std::vector<int32_t> &prompt, const std::vector<MediaSpan> &media_spans,
            int64_t need, bool use_cache, int64_t &start, int tier);
  // the smallest YaRN tier holding n tokens plus room to grow: the rest of max_tokens up to a quarter of the
  // tier, and at least a page and the step's writes ahead (rem: the tokens it may still generate)
  int tier_for(int64_t n, int64_t rem) const;
  struct Snap {
    int64_t pos = 0;
    int id = -1;
    bool mark = false;  // at a request's cut (pc_cut) or its prompt's end (kept over the plain call-end ones)
  };
  struct SlotCache {
    std::vector<int32_t> hist;  // parked: the tokens behind the slot's state, and the one after them (pc_park)
    std::vector<MediaSpan> media_spans;  // parked: content-hashed media spans within hist
    int64_t live = -1;          // parked: the position its live state continues from (-1: none)
    std::vector<Snap> snaps;    // ascending positions; valid while the slot holds its pages
    uint64_t tick = 0;          // last use
    std::chrono::steady_clock::time_point parked{};  // when it was parked (lend_park_s / lend_grace_s)
    int tier = -1;  // the YaRN tier of its sequence (a prefix is reused in that tier only)
    int64_t pend = -1;  // parked: its last prompt's length (prefix_slot_reserve; -1: none)
  };
  const Req *busy(int slot) const;  // the active request on the slot (null: free)
  bool is_free(int slot) const;
  int64_t pc_tip(int slot) const;   // the furthest position the slot's cache continues from (-1: nothing)
  void pc_park(Req &r, Finish f);   // a retired request's slot keeps its sequence
  void pc_evict(int slot);          // a free slot's cache and pages dropped
  void pc_drop(int slot, int64_t above);  // snapshots past a position dropped (the slot writes there next)
  void pc_free_snaps(int slot);     // every snapshot of the slot
  void pc_snapshot(int slot, int64_t pos, bool mark, bool inside = false);  // inside: the call's capture (snap_take)
  bool pc_inside(const Req &r) const;  // r's cut goes inside a call (StepModel:snap_inside)
  int pf_call_rows(const Req &r) const;  // the next prefill call's rows when nothing decodes
  int64_t pc_cut(const Req &r) const;  // where r's prefill is cut for the next turn's snapshot (-1: nowhere)
  struct PcCand {  // a cached state a prompt can continue from
    int src = -1;   // its slot (-1: none)
    int64_t R = 0;  // the position
    int snap = -1;  // index in the source's snapshots; -1 = its live state (src -2: the record's place in spill_idx_ when chosen)
    int rank = -1;  // 2 a parked slot's live state, 1 its snapshot, 0 a running slot's snapshot
    uint64_t rec = 0;  // src -2: the Tier-2 record's id (KvSpillIndex::Entry::id), what pc_tier2_in reloads by
  };
  PcCand pc_find(const std::vector<int32_t> &T, const std::vector<MediaSpan> &T_spans, int tier) const;
  Req *pc_leader(const std::vector<int32_t> &T, const std::vector<MediaSpan> &T_spans, int tier, int64_t &cut) const;  // the running request T waits for (null: none)
  bool pc_free_one(int current, bool mark);    // one snapshot out of the store (the least used slot's least useful); false: none
  size_t pc_victim(const SlotCache &c) const;
  size_t pc_spare(const SlotCache &c) const;
  bool pc_evict_lru(int keep_a, int keep_b);  // the least recently used parked slot holding pages; false: none
  // KV lending: parked sequences above the lend keep dropped (BatchConfig::lend_park_s / lend_pressure)
  void lend_park_timeout();
  void lend_pressure(int slot, int64_t tokens, int keep_a, int keep_b);
  double lend_park_wait_s() const;  // seconds until the next park timeout (< 0: none pending)
  void pc_clear();                  // every cache (the warm-up's end)
  void pc_stats();

  StepModel &m_;
  BatchConfig cfg_;
  EventSink *sink_ = nullptr;
  std::thread thread_;

  std::mutex mu_;  // the inbox and stop_
  std::condition_variable cv_;
  std::vector<Submit> submits_;
  std::vector<uint64_t> cancels_;
  std::vector<int> drops_;  // c809: slots whose cache another engine overwrites (drop_slot_cache)
  uint64_t drop_req_ = 0, drop_done_ = 0;
  std::condition_variable drop_cv_;
  bool stop_ = false;

  mutable std::mutex stats_mu_;
  Stats stats_;
  ItlHistogram itl_add_;  // the engine thread's inter-token samples, added to stats_.itl under stats_mu_ at the step's end (no lock per token). Written ONLY on the engine thread: the parallel sampling workers in spec_step() record each request's gap in their own slot of a local vector (emit(..., &itl_s[k])) and the engine thread merges them after the loop.

  // engine thread only
  std::deque<Submit> waiting_;
  std::vector<std::unique_ptr<Req>> active_;
  std::deque<std::unique_ptr<Req>> resume_;  // preempted requests, readmitted before waiting_
  bool kv_shared_ = false;                   // the model's slots share a KV pool
  std::vector<int> free_slots_;
  bool pc_on_ = false;                       // the prefix cache
  int tiers_ = 1;  // the model's YaRN tiers
  std::vector<SlotCache> pc_;                // per slot
  uint64_t pc_tick_ = 0;
  int pc_count_ = 0;                         // snapshots held
  bool pc_reserved(int slot, size_t k, int current) const;  // prefix_slot_reserve: slot's snapshot k kept for it
  // Tier-2 spill (BatchConfig::kv_spill_dir): the sequences the RAM tier gave up, with the model's store keys of their
  // bytes. spill_on_ is false unless the model has a store and the config names a directory: then none of this runs.
  bool spill_on_ = false;
  model::KvSpillIndex spill_idx_;
  model::KvSpillIndexFlusher idx_flush_;  // index.bin is written on this thread (never fsynced on the scheduler thread)
  // The state a slot gives up goes to Tier-2: its newest snapshot's bytes and the KV page image below it, with the
  // tokens behind them in spill_idx_. `hist` is the sequence's tokens (a parked entry's history, or for a preempted
  // request its prompt and every token it emitted: what its next request will ask for).
  void pc_tier2_write(int slot, const std::vector<int32_t> &hist, const std::vector<MediaSpan> &media_spans,
                      bool save_idx = true);
  // The record pc_find chose (c.rec, found again by its id: place() may have written other records since, which moves
  // the index's positions) comes back onto dst (its pages reserved by the caller): the position it resumes from, always
  // inside T. A record that left the index meanwhile is replaced by another one that continues T (spill_idx_.match), if
  // any. false = none, or the bytes are gone (the cap took them, or a bad file): the index entry goes and the cold path
  // is taken.
  bool pc_tier2_in(const PcCand &c, int dst, const std::vector<int32_t> &T, const std::vector<MediaSpan> &T_spans,
                   int tier, int64_t &start);
  std::vector<Event> events_;
  // Events handed to the sink before the iteration ends - a step's tokens before
  // its drafter pass, a prompt's first token before its first drafts and the other requests' step. Only events that do
  // not finish their request: a finish still goes out at the iteration's end, after retire and the stats. A prompt's
  // first token does not keep its request out of the step that follows it.
  void publish_early(std::vector<Event> &evs);
  void report_prompt(const Req &r);  // Event::prompt_done, for a request that asked
  std::vector<float> logits_;
  std::vector<int32_t> cand_ids_;  // the step's candidate rows (StepModel:logits_cands)
  std::vector<float> cand_vals_;
  std::deque<std::pair<int, double>> pf_samples_;  // recent prefill calls: (rows, ms)
  bool pf_skipped_ = false;  // the last call's sample was left out of the fit (record_prefill)
  // XEN_ADAPTIVE_PREFILL state (untouched while the switch is off)
  struct PfSamplePos {
    int rows = 0;
    double ms = 0;
    int64_t pos = 0;  // prompt position the call started at
  };
  std::deque<PfSamplePos> apf_samples_;  // recent completed calls for the context-aware fit (kPfSamples)
  bool apf_skipped_ = false;             // the last adaptive sample was left out (first use / page fault)
  int apf_budget_ = 0;                   // the budget in force (rows; 0 = not chosen yet)
  double adaptive_last_ms_ = 0.0;        // the last completed adaptive call's measured time
  double apf_floor_ms_ = 0.0;            // cheapest adaptive call since warm-up (the call's fixed part)
  std::array<double, 8> apf_call_ms_{};  // recent budget-limited calls' ms at apf_budget_ (the newest 3 are the median)
  int apf_call_n_ = 0, apf_call_i_ = 0;
  static constexpr int kStepRing = 16;   // decode step samples kept (median window)
  std::array<double, kStepRing> step_ring_{};
  int step_ring_n_ = 0, step_ring_i_ = 0;
  struct PfPending {  // a prefill call split into parts
    bool active = false;
    uint64_t id = 0;   // its request
    int n = 0, layers = 0, parts = 0;
    size_t depth = 0;
    double ms = 0;     // the parts' time so far
    std::pair<double, double> fit;
    clock::time_point t0;
    // a call for several requests (StepModel::prefill_begin_many); n = its rows with the padding
    struct Member {
      uint64_t id = 0;
      int n = 0;
      size_t depth = 0;
      bool read = false;       // its first token was read (pf_group_read)
      std::vector<float> row{};  // a sampled request's logits
      int32_t tok = -1;
      bool has_lp = false;
      TokenLogprob lp{};
    };
    std::vector<Member> group;  // empty: the call is id's alone
    bool finished = false;      // the model's call ended; the members complete in the loop's prefill stage
  };
  PfPending pf_pend_;
  void pf_group_read();
  bool pf_group_leave(uint64_t id);
  // sampling workers
  struct Pool;
  std::unique_ptr<Pool> pool_;
  // status line
  clock::time_point log_at_;
  clock::time_point last_step_end_;  // the last decode step's end (XEN_PF_LOG)
  // XEN_STEP_TIMERS: a speculative step's host timeline, summed per class (0: one sequence, 1: more), printed per
  // kStepTimerSteps steps of a class
  struct StepTimerSums {
    int steps = 0;
    double gap = 0, layout = 0, verify = 0, picks = 0, cands = 0, sample = 0, publish = 0, accept = 0, tail = 0, total = 0;
    double v_prep = 0, v_submit = 0, v_ple = 0, v_wait = 0, pass = 0, pass_wait = 0;
    double rows = 0;
  };
  static constexpr int kStepTimerSteps = 512;
  StepTimerSums st_sum_[2];
  clock::time_point st_prev_end_{};  // the last speculative step's end (the gap between steps: the loop's own work)
  void step_timers_add(int cls, const StepTimerSums &one);
  double pf_credit_ms_ = 0;          // XEN_PREFILL_SHARE: prefill time credit while others decode
  clock::time_point pf_loop_t_{};    // XEN_PREFILL_SHARE: when the previous loop decided
  std::vector<double> step_ms_;
  uint64_t log_prefill_tokens_ = 0;
  double log_prefill_s_ = 0;
  uint64_t log_prefill_calls_ = 0;
  static constexpr uint32_t kNeedPrepin = 1u << 0;
  static constexpr uint32_t kWarming = 1u << 1;
  static constexpr uint32_t kWarmupPending = 1u << 2;
  std::atomic<uint32_t> ready_bits_{0};
  std::atomic<bool> admission_paused_{false};  // the never-OOM governor's admission gate (set_admission_paused)
  std::function<void()> loop_hook_;            // the governor's poll (set_loop_hook); loop thread only
};

}  // namespace xenithium::core
