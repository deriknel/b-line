// core:StepModel over the qwen38 Model: the serving engine's view of the model.
// Decode steps are one row per sequence (step_batch with 1-row segments); prefill runs on the
// slot's many-row path in ModelOptions::prefill_chunk pieces.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#pragma once

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/qwen38/model.hpp"
#include "xenithium/core/batch_engine.hpp"

namespace xenithium::arch::qwen38 {

class StepModelAdapter final : public core::StepModel {
 public:
  explicit StepModelAdapter(Model &m) : m_(m) {}
  int slots() const override { return m_.slots(); }
  int64_t capacity() const override { return m_.capacity(); }
  int64_t vocab() const override { return m_.config().vocab; }
  int max_rows() const override {
    check_wide_slots();
    return step_rows_;
  }
  // With 32-row steps (XEN_STEP_ROWS 32) a step of fewer than kRows32From sequences keeps the 16-row budget: its drafts
  // per sequence and layouts are the 16-row step's, so it runs the 16-row shape. With 64-row steps (XEN_STEP_ROWS 64,
  // the four-card default) a step of fewer than kRows64From sequences keeps the 32-row budget and its rule. With
  // 128-row steps (XEN_STEP_ROWS 128, opt-in) fewer than kRows128From sequences keep the 64-row budget; 16+ streams use
  // the 128-row budget (16 streams -> depth 7 instead of 3; 64 streams -> depth 1 instead of plain decode).
  int step_rows_at(int sequences) const override {
    if (step_rows_ <= kernels::kStepRows16) return step_rows_;
    if (sequences < rows32_from_) return kernels::kStepRows16;
    if (step_rows_ <= kernels::kStepRows32) return step_rows_;
    if (sequences < kRows64From) return kernels::kStepRows32;
    if (step_rows_ <= kernels::kStepRows64) return step_rows_;
    return sequences < kRows128From ? kernels::kStepRows64 : step_rows_;
  }
  // Sequences from which a step takes the 32-row budget (step_rows_at).
  static constexpr int kRows32From = 6;
  // (--rows32-from N, with --step-rows 32 or 64): the sequence count from which a step takes the 32-row budget,
  // 2..kRows32From (lower = 3-5 streams may draft deeper, e.g. 4 x 8 rows of code, at the 32-row shape's cost; the
  // adaptive depth / layouts still choose by measured step times). Default kRows32From (unchanged).
  void set_rows32_from(int n) { rows32_from_ = std::clamp(n, 2, kRows32From); }
  int rows32_from() const { return rows32_from_; }
  int rows32_from_ = kRows32From;
  // Sequences from which a step takes the 64-row budget (step_rows_at): served, 9 / 10 / 12 streams decode +3 / +3 /
  // +19 % per stream on it, 7 and 8 streams lose (their steps grow by more than their tokens).
  static constexpr int kRows64From = 9;
  // Sequences from which a step takes the 128-row budget (step_rows_at): at 16 streams a 128-row budget unlocks
  // depth-7 (16 x 8 = 128) instead of depth-3 (16 x 4 = 64), and at 64 streams it keeps depth-1 speculative decoding
  // active (64 x 2 = 128) instead of dropping to plain 1-row decode.
  static constexpr int kRows128From = 16;
  // Rows a decode step may carry: 128 (opt-in, where the model was loaded with ModelOptions::step_rows_cap 128), 64
  // (the four-card default), 32, 16, 8 or 4. Sets the drafters' depth per request count below.
  void set_step_rows(int rows) {
    const int cap = std::max(kernels::kStepRows32, m_.step_rows_cap());
    step_rows_ = rows <= kernels::kDecodeRows ? kernels::kDecodeRows
                 : rows <= kernels::kStepRows8 ? kernels::kStepRows8
                 : rows <= kernels::kStepRows16 ? kernels::kStepRows16
                 : rows <= kernels::kStepRows32 ? kernels::kStepRows32
                 : rows <= kernels::kStepRows64 ? std::min(kernels::kStepRows64, cap)
                                                : cap;
    check_wide_slots();
  }
  int prefill_chunk() const override { return m_.prefill_chunk(); }
  void begin(int slot) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  int prefill_layers() const override { return m_.config().layers; }
  // Four cards: every prompt call while others decode is a whole prefill_chunk call run in parts of whole layers
  // (serve.cpp prefill_part_ms 90), long prompts too, instead of the stall budget's calls.
  // XEN_QWEN38_PF_LONG_PARTS=1 / 0 forces it on / off for any card count (unset: four cards only).
  bool prefill_long_parts() const override {
    static const int force = [] {
      const char *e = std::getenv("XEN_QWEN38_PF_LONG_PARTS");
      return e && *e ? (e[0] == '0' ? 0 : 1) : -1;
    }();
    return force < 0 ? m_.cards() == 4 : force == 1;
  }
  void prefill_begin(int slot, const int32_t *tokens, int n, int32_t next) override;
  bool prefill_advance(int layers) override { return m_.prefill_advance(layers); }
  void prefill_abort() override { m_.prefill_abort(); }
  // one call for several slots (Model::prefill_begin(PrefillSeg *, count); off unless XEN_QWEN38_PF_MERGE=1)
  int prefill_merge_max() const override { return m_.prefill_merge_max(); }
  int prefill_merge_rows() const override { return m_.prefill_merge_rows(); }
  int prefill_merge_pad() const override { return 1; }  // a lane is exactly one segment: no padding rows
  bool prefill_mergeable(int slot, const int32_t *tokens, int n) const override { return m_.prefill_mergeable(slot, tokens, n); }
  void prefill_begin_many(const std::vector<PrefillSeg> &segs) override;
  void prefill_result(int slot) override;
  // Prompt logprobs: the head runs on every 4-row slice of the prefill.
  bool prompt_logprobs() const override { return true; }
  void prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) override;
  // Logprobs on the cards: Model:logprob_stats per row, merged on the host; only the
  // per-card records are copied. set_device_logprobs(false) = the host path (full logits rows).
  bool device_logprobs() const override { return dev_lp_; }
  void set_device_logprobs(bool on) { dev_lp_ = on; }
  void row_logprobs(int rows, const int32_t *targets, int top_n, core::TokenLogprob *out) override;
  void prefill_logprobs(int32_t token, int top_n, core::TokenLogprob &out) override;
  void prefill_each(int slot, const int32_t *tokens, int n, int32_t next, const EachFn &on_rows) override;
  // Every prompt row's logprobs from Model::prefill_logprobs (one many-row head per chunk); set_rows_logprobs(false) =
  // prefill_each + row_logprobs per 4-row slice, for A/B gates.
  bool prefill_row_logprobs(int slot, const int32_t *tokens, int n, int32_t next, const int32_t *targets, int top_n, core::TokenLogprob *out) override;
  void set_rows_logprobs(bool on) { rows_lp_ = on; }
  // Pass 1 KV-only on steps after which nothing drafts (default on); false = the whole pass, for A/B gates.
  void set_kv_only_pass1(bool on) { kv_only_ = on; }
  // MTP (several slots). A step holds step_rows rows in all (a sequence at most 4), so the depth follows the sequences
  // in it: 1 sequence MTP-3, 2 MTP-1 each; then with 8 rows 3-4 MTP-1 each (6-8 rows), 5+ plain rows; with 4 rows 3-4
  // plain rows (the drafter's pass 1 still runs on plain rows, KV-only: every slot's drafter KV stays complete for its
  // later drafts). 2 sequences draft MTP-1 each, although MTP-3 each would fit 8 rows (set_two_deep).
  static constexpr int kDepth = 3;
  // With both drafters loaded the step's sequence count picks the drafter (Model::mtp_drafts); each drafter keeps its
  // own rule. The user's cap (depth_) is the DFlash one then (its block - 1); the MTP layer's is kDepth.
  int draft_depth(int sequences) const override {
    if (!m_.has_drafter() && !m_.has_dflash()) return 0;
    if (!m_.mtp_drafts(std::max(1, sequences))) {  // the DFlash drafter: up to its block - 1, a segment's rows <= seg_rows_max()
      const int cap = std::min(depth_, seg_rows_max() - 1);
      if (sequences <= 1) return cap;
      return std::max(0, std::min(cap, step_rows_at(sequences) / sequences - 1));
    }
    const int cap = m_.has_dflash() ? std::min(depth_, kDepth) : depth_;
    if (sequences <= 1) return cap;
    if (sequences == 2 && !two_deep_) return 1;
    return std::max(0, std::min(cap, step_rows_at(sequences) / sequences - 1));
  }
  // The user's depth cap (--mtp-depth / XEN_MTP_DEPTH): MTP 1..kDepth (the default); DFlash 1..its block - 1.
  void set_depth(int d) { depth_ = std::clamp(d, 1, m_.has_dflash() ? m_.dflash()->max_depth() : kDepth); }
  // Rows one sequence's verify may carry (the model's segment limit).
  int seg_rows_max() const override { return m_.seg_rows_max(); }
  int lookup_seg_rows_max() const override { return m_.lookup_seg_rows_max(); }
  int depth() const { return depth_; }
  int depth_ = kDepth;
  // A speculative step's relative cost for the adaptive depth (BatchConfig::adaptive_depth): the verify of n x rows
  // rows, the drafter's pass 1 over them and the chain passes (rows - 2 of one row per sequence).
  bool step_recorded() const override { return m_.times().record > 0; }
  double spec_cost(int n, int rows) const override {
    if ((!m_.has_drafter() && !m_.has_dflash()) || n < 1 || rows < 1) return 0;
    const int all = n * rows, a8 = std::min(all, kernels::kStepRows8);
    // past 8 rows the 16-row shape (spec_cost_rows' fit: + kShape16Ms, then kRow16Ms per row); past 16 the 32-row shape
    // (shape32_ms)
    const double verify = 8.9 + 0.9 * a8 + 0.4 * n + (all > 4 ? 0.67 : 0.0) + (all > a8 ? kShape16Ms + kRow16Ms * (std::min(all, 16) - a8) : 0.0) +
                          shape32_ms(all) + shape64_ms(all) + shape128_ms(all);
    if (!m_.mtp_drafts(n))  // one pass (any depth), or the deferred context; + the MTP layer's KV pass
      return verify + (rows > 1 ? kDfPassMs : kDfCtxMs) + (m_.has_drafter() ? pass1_ms(all) : 0.0);
    const double chain = rows > 2 ? (rows - 2) * (kChainMs + kChainSeqMs * (n - 1)) : 0.0;
    return verify + pass1_ms(all) + chain + (m_.has_dflash() ? kDfCtxMs : 0.0);
  }
  static constexpr double kPass1Ms = 0.3, kPass1RowMs = 0.08, kChainMs = 0.6, kChainSeqMs = 0.1;
  static double pass1_ms(int rows) { return kPass1Ms + kPass1RowMs * rows; }  // the MTP layer's pass 1 over a step's rows
  // Unequal segments (Model::verify_batch's B-rows-then-one-row layouts): with the DFlash drafter a depth per segment
  // after it; with the MTP layer its pass 1 runs over the verify's layout (a seg_het word) and its layouts draft one
  // token (layout_depth): the chained passes are not in the accept time the engine takes. spec_cost_rows: a fit of the
  // verify + the drafter's pass; the engine scales the times it takes by it.
  bool unequal_segments() const override { return m_.has_dflash() || m_.has_drafter(); }
  // Rows by the drafts' confidence (BatchConfig::conf_rows), DFlash alone, where a step's drafts are kConfDepth each
  // today (4-row blocks: 13-16 streams on the 64-row budget, 7-8 on the 32-row one): today's n x 4 and k x 4 + rest x 2
  // for k = n/2 - 1 .. n/2 + 2. Four layouts keep 93-96 % of what every two-class layout would give in a host
  // simulation on recorded sampled traffic, at 8 step graphs per stream count (recorded at warm-up:
  // conf_graph_layouts). Their verify takes one drafter pass, as n x 4.
  static constexpr int kConfDepth = 3, kConfWide = kConfDepth + 1, kConfNarrow = 2;
  static_assert(core::conf::kWideDrafts == kConfDepth, "the wide layouts draft the same block as the 7-8 stream ones");
  // Opt-in (XEN_CONF_ROWS_WIDE=1, with --conf-rows): the same at 9-16 streams on the 32-row step (--step-rows 32), where
  // a step's rows are 32 and every stream would check one draft (draft_depth(n) < kConfDepth). The drafter drafts
  // kConfDepth for every stream (conf_draft_depth: the engine uses it in place of the adaptive depth) and the step's
  // 32 rows go to the drafts most likely accepted: conf::wide_layouts (k streams 3 or 4 rows, the rest 1 or 2, and
  // today's n x 2). extra_ms: the drafter's second pass these steps run (a pass holds 32 rows: 16 x 4 block rows need two,
  // today's 16 x 2 one), added to conf_update_ms of every layout (the replay simulation used +0.5 ms). Off: nothing changes.
  void set_conf_wide(bool on, double extra_ms = kConfWideExtraMs) {
    conf_wide_ = on;
    conf_extra_ms_ = extra_ms;
  }
  bool conf_wide() const { return conf_wide_; }
  static constexpr int kConfWideFrom = core::conf::kWideFrom, kConfWideTo = core::conf::kWideTo;
  static constexpr double kConfWideExtraMs = 0.5;
  // Whether the wide layouts take the step of n streams: the opt-in, DFlash alone, the 32-row budget, 9-16 streams,
  // today's draft depth below kConfDepth, the user's depth cap and the segment limit allow a 4-row block.
  bool conf_wide_applies(int n) const {
    return core::conf::wide_applies(conf_wide_, m_.has_dflash() && !m_.mtp_drafts(n), n, step_rows_at(n), draft_depth(n), depth_, seg_rows_max());
  }
  int conf_draft_depth(int n) const override { return conf_wide_applies(n) ? kConfDepth : 0; }
  std::vector<core::StepModel::RowClasses> conf_layouts(int n) const override;
  bool conf_replays(std::span<const int> slots, std::span<const int> rows) const override { return m_.verify_replays(slots, rows); }
  // The update (verify + the drafter's pass) by rows, least squares over probe seqs' two-class layouts with the
  // drafter loaded (four cards, 1K contexts): 16 streams 36-64 rows, 8 streams 16-32 rows. Only ratios at one stream
  // count matter (the pick compares layouts of one step).
  double conf_update_ms(int n, int rows) const override;
  std::vector<float> draft_probs(int slot) const override { return m_.draft_probs(slot); }
  // Every (rows, segment word) conf_layouts gives at 1..slots streams, for the warm-up to record (Model::record_layout_graphs).
  std::vector<std::pair<int, int>> conf_graph_layouts() const;
  int layout_depth(int n) const override { return m_.mtp_drafts(std::max(1, n)) ? 1 : draft_depth(1); }
  bool conf_wide_ = false;
  double conf_extra_ms_ = kConfWideExtraMs;
  // Past 8 rows (the 16-row shape) the verify is the 8-row fit at 8 rows + kShape16Ms + kRow16Ms per further row.
  double spec_cost_rows(int n, int rows, bool drafting) const override {
    if ((!m_.has_dflash() && !m_.has_drafter()) || n < 1 || rows < n) return 0;
    const int r8 = std::min(rows, kernels::kStepRows8);
    const double verify = 8.23 + 1.466 * r8 + 0.383 * n + (rows > 4 ? 0.141 : 0.0) + (rows > r8 ? kShape16Ms + kRow16Ms * (std::min(rows, 16) - r8) : 0.0) +
                          shape32_ms(rows) + shape64_ms(rows) + shape128_ms(rows);
    // the drafter of the step (the MTP layer's pass 1 runs drafting or not), + the other one's upkeep
    if (m_.mtp_drafts(n)) return verify + pass1_ms(rows) + (m_.has_dflash() ? kDfCtxMs : 0.0);
    return verify + (drafting ? kDfPassMs : kDfCtxMs) + (m_.has_drafter() ? pass1_ms(rows) : 0.0);
  }
  static constexpr double kShape16Ms = 2.79, kRow16Ms = 0.934;
  // Past 16 rows the 32-row shape: + kShape32Ms, then kRow32Ms per row past 16.
  static constexpr double kShape32Ms = 4.34, kRow32Ms = 0.514;
  static double shape32_ms(int rows) { return rows > 16 ? kShape32Ms + kRow32Ms * (rows - 16) : 0.0; }
  // Past 32 rows the 64-row shape (XEN_STEP_ROWS 64): over the 32-row line above, + kShape64Ms and kRow64Ms per row
  // past 32.
  // Fitted to the probe's 12 x 4 and 16 x 4 steps in the fit's units: past 32 rows a row costs less than the 32-row
  // line's (kRow64Ms < 0), after one step up.
  static constexpr double kShape64Ms = 7.8, kRow64Ms = -0.14;
  static double shape64_ms(int rows) { return rows > 32 ? kShape64Ms + kRow64Ms * (std::min(rows, kernels::kStepRows64) - 32) : 0.0; }
  // Past 64 rows the 128-row shape (XEN_STEP_ROWS 128): over the 64-row line above, + kShape128Ms and kRow128Ms per row
  // past 64 (marginal row cost stays positive: 0.514 - 0.25 = 0.264 ms/row, amortising expert reads across 128 rows).
  static constexpr double kShape128Ms = 5.5, kRow128Ms = -0.25;
  static double shape128_ms(int rows) { return rows > kernels::kStepRows64 ? kShape128Ms + kRow128Ms * (rows - kernels::kStepRows64) : 0.0; }
  static constexpr double kDfPassMs = 1.6, kDfCtxMs = 0.05;  // a DFlash pass / a deferred context pass
  // For A/B gates (probe serve --two-deep 1): 2 sequences at MTP-3 each in the 8-row shape.
  void set_two_deep(bool on) { two_deep_ = on; }
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override;
  // DFlash draft trees (ModelOptions::dflash_tree; the QSA / PLE / GDN tree rows verify them at any context: the
  // selection runs per row)
  std::vector<int> draft_parents(int slot) const override { return m_.draft_parents(slot); }
  bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const override {
    if (!m_.drafts_trees() || !m_.dflash() || slots.empty() || slots.size() != rows.size()) return false;
    if (!m_.dflash()->drafts_trees_at(static_cast<int>(slots.size()))) return false;
    for (int r : rows)
      if (r < 1 || r > kernels::kGdnMaxRows) return false;
    return true;
  }
  void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) override { m_.set_draft_noise(slot, key, pos, inv_t); }
  void verify(const std::vector<SpecSeg> &segs) override;
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;
  void step(const std::vector<int> &slots, const int32_t *tokens) override;
  void picks(int rows, int32_t *out) override;
  void logits(int rows, std::vector<float> &out) override { m_.logits(rows, out); }
  bool device_sample() const override { return m_.device_sample(); }
  bool sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) override { return m_.sample_gpu(rows, reqs, out); }
  bool prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) override { return m_.prefill_sample_gpu(last_, req, out); }
  int cand_tiles() const override { return HeadCands::max_tiles(); }
  int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) override {
    const int n = m_.take_fetched_cands(rows, T, ids, vals);  // XEN_VERIFY_FETCH: queued behind the verify
    return n >= 0 ? n : m_.logits_cands(rows, T, ids, vals);
  }
  void fetch_after_verify(int T) override { m_.arm_fetch(std::max(0, T)); }
  HostTimes host_times() const override {  // XEN_STEP_TIMERS
    const StepTimes &t = m_.times();
    HostTimes h;
    h.ok = true;
    h.verify_prep = t.prep, h.verify_submit = t.submit, h.verify_ple = t.ple_read;
    h.verify_wait = t.ple_before ? t.wait : std::max(0.0, t.wait - t.ple_read);
    h.pass = m_.draft_ms(), h.pass_wait = m_.draft_wait_ms();
    return h;
  }
  // The shared KV pool (ModelOptions::kv_pool_tokens); 0 with the fixed per-slot layout.
  int64_t kv_pool_tokens() const override { return m_.kv_shared() ? m_.kv_pool_tokens() : 0; }
  int64_t kv_free_tokens() const override { return m_.kv_free_tokens(); }
  bool kv_reserve(int slot, int64_t tokens) override { return m_.kv_reserve(slot, tokens); }
  void kv_release(int slot) override { m_.kv_release(slot); }
  int idle_work(int budget) override {  // the snapshot ids' host buffers first, then KV lending's refills
    const int p = m_.snap_prepin(1);
    return p ? p : m_.lend_idle(budget);
  }
  int snap_prepin(int n) override { return m_.snap_prepin(n); }
  bool snap_prepin_done() const override { return m_.snap_prepin_done(); }
  bool kv_blocks_lend(int slot) const override { return m_.kv_blocks_lend(slot); }
  bool kv_reserve_lends(int slot, int64_t tokens) const override { return m_.kv_reserve_lends(slot, tokens); }
  int64_t kv_held_tokens(int slot) const override { return m_.kv_held_tokens(slot); }
  // The prefix cache (ModelOptions::snap_gib; Model's snapshots, live resume, forks).
  int snap_capacity() const override { return m_.snap_capacity(); }
  int snap_save(int slot) override { return m_.snap_save(slot); }
  void snap_restore(int slot, int id) override { m_.snap_restore(slot, id); }
  void snap_fork(int dst, int src, int id) override { m_.snap_fork(dst, src, id); }
  void snap_free(int id) override { m_.snap_free(id); }
  bool snap_live(int slot) const override { return m_.live_ok(slot); }
  void resume(int slot) override { m_.use_slot(slot); }
  // Tier-2 spill (the server's --kv-spill-dir / --kv-spill-gib; Model's spill_init, src/arch/qwen38/kv_spill.cpp).
  // Off unless the backend opened the store: then spill_on() is false and the engine's Tier-2 paths never run.
  bool spill_on() const override { return m_.spill_on(); }
  uint64_t spill_model_tag() const override { return m_.spill_model_tag(); }
  void spill_clear() override { m_.spill_clear(); }
  uint64_t snap_spill(int slot, int id) override {
    (void)slot;
    return m_.spill_snapshot(id);
  }
  uint64_t kv_spill(int slot, int64_t tokens) override { return m_.spill_kv(slot, tokens); }
  uint64_t kv_spill_for(int slot, int64_t tokens, uint64_t snap_key) override { return m_.spill_kv(slot, tokens, snap_key); }
  bool kv_restore(int slot, uint64_t key, int64_t tokens) override { return m_.spill_load_kv(key, slot, tokens); }
  bool snap_restore_disk(int slot, uint64_t key) override { return m_.spill_load_snapshot(key, slot); }
  // forwarded at last (the engine's drops used to stop at the interface's no-op default, so a consumed or dead
  // record stayed on disk until the cap evicted it).
  void spill_drop(uint64_t kv_key, uint64_t snap_key) override { m_.spill_drop(kv_key, snap_key); }
  bool spill_has(uint64_t key) const override { return m_.spill_has(key); }
  uint64_t spill_disk_bytes() const override { return m_.spill_disk_bytes(); }
  uint64_t spill_evictions() const override { return m_.spill_evictions(); }
  void kv_trim(int slot, int64_t tokens) override { m_.kv_trim(slot, tokens); }
  int kv_page_tokens() const override { return model::KvPages::kPageTokens; }
  // Prefill calls that start and end at multiples of 64 with 64+ rows compute every row as a cold prefill does (gated
  // by probe prefix part 0); a call under 64 rows does not.
  int snap_align() const override { return 64; }
  int rope_tiers() const override { return m_.rope_tiers(); }  // ModelOptions::yarn_tiers
  int64_t rope_tier_limit(int t) const override { return m_.rope_tier_limit(t); }
  void set_rope_tier(int slot, int t) override { m_.set_rope_tier(slot, t); }

 private:
  Model &m_;
  int last_ = 0;  // row of the last prefilled token in the prefill's last slice
  bool dev_lp_ = true;
  bool rows_lp_ = true;
  bool kv_only_ = true;
  // More than 16 slots exist only on one or two cards with XEN_SLOTS_WIDE (the Model refuses them otherwise). A 16-row step
  // would run 16 of them and queue the rest: refused here, for the server's path and any probe that builds the adapter.
  void check_wide_slots() const {
    if (m_.cards() != 4 && m_.slots() > kernels::kStepRows16 && step_rows_ <= kernels::kStepRows16)
      throw std::invalid_argument("qwen38: " + std::to_string(m_.slots()) + " slots need 32-row steps on " + std::to_string(m_.cards()) +
                                  " card(s): --step-rows 32 (XEN_STEP_ROWS=32); a 16-row step runs 16 streams at most");
  }
  int step_rows_ = kernels::kStepRows16;  // set_step_rows: XEN_STEP_ROWS, or the setup's default (serve.cpp)
  bool two_deep_ = false;
  // merge the two cards' records of row r (rec = [card][n][kLpRec]) into out
  void merge_row(const std::vector<float> &rec, int n, int r, float xt, int top_n, core::TokenLogprob &out) const;
  std::vector<float> lp_rec_, lp_xt_;
  std::vector<float> rows_;  // prefill_rows' logits of one slice
  std::vector<int> vr_;  // rows of each segment of the last verify (unequal ones with MTP too)
  int vsegs_ = 0;            // its segments
  // accept's two drafters: the one that drafts after this verify; the other one follows the step
  std::vector<std::vector<int32_t>> accept_dflash(const std::vector<SpecAccept> &a);
  std::vector<std::vector<int32_t>> accept_mtp(const std::vector<SpecAccept> &a);
  // pass 1's next tokens: each verified row's following token (rows past n[k] repeat the segment's last kept one)
  int pass1_next(const std::vector<SpecAccept> &a, int32_t *nx) const;
};

}  // namespace xenithium::arch::qwen38
