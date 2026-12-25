// Xenithium · ds41 runtime: the device-side forward skeleton of DeepSeek-V4.1-Flash, written for the truncated model of the M2 test
// (embedding -> layer 0 -> layer 2 -> final norm -> head, one card) and shaped so the full backbone is the same loop.
//
// What is wired: embedding fan-out to the 4 hyper-connection streams, per layer mHC mix / pre / post (the pre-mix is handed to the next
// consumer, identity before layer 0), attention norm, q / kv paths, rope, window ring, compressor, indexer (full-row scores, top-512),
// core attention, grouped wo_a, wo_b, router, routed experts, shared expert, final collapse, norm, head.
// What is NOT wired (throws): Engram layers (1, 14) unless XEN_DS41_ENGRAM=1 (engram_flow.hpp, set_engram(); never run on a card), MTP / DSpark, chunked prefill (a prefill is one call from position 0). The candidate-block
// indexer of layers 20 .. 39 is wired behind XEN_DS41_CAND=1 (cand_flow.hpp; off = it still throws); never run on a card.
// Also not wired: positions above max_ctx, TP slices (one card holds everything).
//
// Nothing here has run on a card: it compiles (compile-only gate) and the host side (plan, upload, layouts) is tested on the host.
// A forward call needs a sycl::queue; creating one opens the card, so only the M2 window runner does that.
//
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference code and weights are MIT.
#pragma once

#include <stdexcept>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <sycl/sycl.hpp>

#include "cand_flow.hpp"
#include "device_arena.hpp"
#include "device_weights.hpp"
#include "engram_flow.hpp"
#include "runtime_plan.hpp"
#include "step_graph.hpp"
#include "tree_plan.hpp"
#include "head_pick_kernel.hpp"  // c810: PickNoise

namespace xenithium::tp4 {
class Exchange;
}

namespace xenithium::ds41::attn { struct CoreArgs; }  // c754: ext_args()

namespace xenithium::arch::ds41 {

struct ForwardOptions {
  int max_rows = 2048;       // tokens per call (a prefill is one call)
  int64_t max_ctx = 4096;    // positions per sequence (pools are sized for it)
  bool fake_quant = true;    // the reference's four in-place round trips: window KV fp8, compressed KV fp4, indexer fp4, attention output fp8
  int head_rows = 1;         // logits of the last head_rows tokens of the call
  int core_split = 5;        // key-tile splits of the core attention (<= 10)
  ExpertFmt experts = ExpertFmt::int4;  // c220 m6: expected weight format of every ExpertSet (--experts int4|xf4); a mismatch throws, never silently runs the wrong kernels
  bool fine_taps = false;    // per-op taps inside every layer (about 40 more per call for layers 0 + 2): named after the golden tensors; costs a host copy + queue wait each, so OFF by default
  bool mtp = false;          // c555: this Forward holds the DSpark drafter: main-hidden taps at the target layers + the drafter's scratch
  // c743 (TP4 trunk only): the work space of one TP4 card. tp_ranks > 1 sizes the head-dependent buffers for this card's 1/ranks of the heads, keeps the indexer buffers on rank 0 only
  // and skips the buffers only the one-card layer() reads (stream2 beyond the drafter's rows, the grouped-MoE prefill lists). idx_tile > 0: the indexer scores that many tokens at a time
  // (exact: every indexer step is per token). plan_ctx > max_ctx: size the indexer rows for that context (the 8 x 1M plan) without allocating its pools.
  int tp_ranks = 1;
  int tp_rank = 0;
  int idx_tile = 0;
  int64_t plan_ctx = 0;
};

// Per sequence: window rings (one per layer), the compressed pools / indexer keys / compressor state of the kv source layers.
class SeqState {
 public:
  SeqState(DeviceAllocator &a, const deepseek41::Config &c, const std::vector<int> &layers, int64_t max_ctx, DeviceAllocator *host_kv = nullptr /* c790 XEN_DS41_KV_HOST: pinned host allocator for the nvfp4 kv rows */);
  void reset(sycl::queue &q);  // zero everything, position 0
  uint16_t *ring(int layer) const;
  uint16_t *pool(int src_layer) const;      // compressed rows [rows][512] bf16
  uint16_t *idx_keys(int src_layer) const;  // [rows][128] bf16
  // c715 (XEN_DS41_KV_FP4=1): the pools are nvfp4; pool() / idx_keys() are then null and these four hold the rows
  bool fp4() const { return fp4_; }
  uint8_t *pool_q(int src_layer) const;     // kv codes [rows][256]
  uint8_t *pool_s(int src_layer) const;     // kv e4m3 scales [rows][32]
  uint8_t *idx_q(int src_layer) const;      // index codes [rows][64]
  uint8_t *idx_s(int src_layer) const;      // index e8m0 scales [rows][4]
  float *st_kv(int src_layer) const;        // [ratio][512]
  float *st_score(int src_layer) const;
  int64_t pos = 0;  // tokens already consumed
  // c809 prefix cache: the small per-sequence state (the window rings of this stage's layers + the compressor carry of its kv sources) is all that is not an append-only pool row.
  // save_small / load_small move it to / from a host blob (the queue is waited); with the pool rows below `pos` untouched, load_small puts the sequence back at a position it once had.
  // copy_pool_rows copies the pool / index-key rows of positions [0, upto) from another sequence (a fork); the host-KV tier is copied too.
  int64_t small_bytes() const;
  void save_small(sycl::queue &q, uint8_t *host) const;
  void load_small(sycl::queue &q, const uint8_t *host);
  void copy_pool_rows(sycl::queue &q, const SeqState &src, int64_t upto);
  int64_t bytes() const { return arena_.total(); }            // card bytes
  int64_t host_bytes() const { return host_ ? harena_.total() : 0; }  // c790: pinned host bytes
  bool host() const { return host_; }  // c840: the compressed pool (nvfp4 rows + scales) is in pinned host memory (XEN_DS41_KV_HOST)
  // c555: the undo record of the last continuation (verify) call: the window slots it overwrote, the compressor rows of its ratio > 1
  // kv owners, its start and length. Forward::rollback() reads it.
  static constexpr int kMaxVerify = 16;  // c760: 8 -> 16 (draft depth k <= 8 = 9 rows, prompt-lookup spans <= 12 = 13 rows); every use is checked in PROGRESS.md
  uint16_t *ring_save(int layer) const;  // [kMaxVerify][512] bf16
  float *comp_save(int layer) const;     // [2][kMaxVerify][512] f32: kv rows, then score rows (ratio > 1 owners only)
  int64_t last_pos0 = -1;
  int last_n = 0;
  // c774 draft trees (tree_plan.hpp): the pool / index-key rows of a verify call's branch rows live in a STASH after the logical rows,
  // stash_row0(ratio) + tree row (kMaxVerify rows more in every source's pool and keys); tree_save(src) = the scratch of the branch-tile
  // swaps: [kMaxVerify][512] bf16 pool rows, [kMaxVerify][128] bf16 key rows, then the ratio-2 state kv [2][512] and score [2][512] f32.
  int64_t stash_row0(int ratio) const { return (max_ctx_ + 63) / 64 * (64 / ratio) + 1; }
  uint16_t *tree_save(int src_layer) const;
  static constexpr int64_t kTreeSaveBytes = static_cast<int64_t>(kMaxVerify) * (512 + 128) * 2 + 2 * 2 * 512 * 4;
  // c819: the nvfp4 / host-KV form of the same scratch: [kMaxVerify][256] kv codes, [kMaxVerify][32] kv scales, [kMaxVerify][64] index codes, [kMaxVerify][4] index scales, then the same ratio-2 state floats
  static constexpr int64_t kTreeSaveBytesFp4 = static_cast<int64_t>(kMaxVerify) * (256 + 32 + 64 + 4) + 2 * 2 * 512 * 4;

 private:
  Arena arena_, harena_;
  bool fp4_ = false, host_ = false;
  int64_t max_ctx_ = 0;
  std::vector<int> ring_layers_, srcs_, src_ratio_;  // c809
};

// c542: the step profiler. With one set (Forward::set_profile), run_stage() and layer() drain the queue at every phase boundary and add the
// host wall time of the phase (device time + launch + the sync itself) to it. The waits slow the step down: use it for the breakdown of where
// a step goes, never for tokens/s. Numerics are unchanged (the same launches in the same order; only waits are added).
struct PhaseProfile {
  enum Phase { kEmbed, kEngram, kHcAttn, kQkv, kCompress, kIndexer, kCore, kWo, kHcFfn, kRouter, kPicks, kProvider, kMoe, kShared, kHcPost, kHead, kLogits,
               kCpuWait, kSubSharedGu, kSubFq, kSubDown, kCount };  // c721: the last three are sub-phase stamps inside the TP4 MoE block
  static const char *name(int p) {
    static const char *n[kCount] = {"embed+inputs", "engram", "hc_pre+attn_norm", "q/kv proj+rope", "compressor+idx keys", "indexer q/score/select",
                                    "attention core", "wo_a+wo_b", "hc_post+hc_pre+ffn_norm", "router", "picks d2h (sync)", "expert provider (host)",
                                    "routed MoE", "shared expert", "hc_post (ffn)", "final norm+head", "logits d2h", "gate/up + CPU experts (wait)",
                                    "  sub: shared gate/up", "  sub: gathers + act fq", "  sub: routed down+combine"};
    return (p >= 0 && p < kCount) ? n[p] : "?";
  }
  double sec[kCount] = {};
  int64_t calls[kCount] = {};
  std::chrono::steady_clock::time_point t{};
  void start() { t = std::chrono::steady_clock::now(); }
  void add(int p) {
    const auto n = std::chrono::steady_clock::now();
    sec[p] += std::chrono::duration<double>(n - t).count();
    ++calls[p];
    t = n;
  }
  void clear() {
    for (int i = 0; i < kCount; ++i) sec[i] = 0, calls[i] = 0;
  }
};

// c555: DeepSeek's own MTP = the DSpark block drafter (mtp.0..2; ref model.py DSparkBlock / forward_spec; Larry-DS ds41_dspark.cpp convention):
// main_hidden(p) = mean over the 4 streams entering layers 37 / 38 / 39, main_x = main_norm(main_proj(.)); every block keeps a 128-slot ring
// of kv_norm(wkv(main_x)) for ACCEPTED positions; a draft at p runs [bonus, noise x4] at p+1..p+5 through the 3 blocks (window = ring
// slots <= p + the 5 block rows, non-causal), head = trunk head on mtp.2.norm, then the Markov bias left to right. Its numbers only move
// acceptance: every draft is verified by the trunk.
struct MtpWeights {
  std::vector<LayerWeights> blocks;           // layers 40 .. 42 (upload_layer)
  const uint16_t *main_proj = nullptr;        // bf16 [hidden][3 * hidden] (card)
  const float *main_norm = nullptr, *norm = nullptr;  // f32 [hidden] (card)
  const uint16_t *markov_head = nullptr;      // bf16 [vocab][rank] (card)
  const uint16_t *head = nullptr;             // the trunk head of the stage (shared, not a copy)
  const uint8_t *head_q8 = nullptr;           // c743: the same head as the repacked Q8_0 slice (TP4, XEN_DS41_HEAD_Q8); head is then null
  std::vector<uint16_t> markov_embed_h;       // bf16 [vocab][rank] (host)
  const uint16_t *markov_embed = nullptr;     // the same on the card (on-card Markov + argmax; null = through the host)
  std::vector<uint16_t> embed_h;              // bf16 [vocab][hidden] (host: the block rows' embeddings)
  // c742 TP4 (every card holds a slice; Forward::set_tp4 was called): main_proj = this card's D/ranks output rows, markov_head = this card's vocab slice
  // [vocab/ranks][rank], markov_embed = the whole table (a gather of one row per Markov step), head = the card's vocab slice of the trunk head, embed =
  // the card's vocab slice of the embedding (the block rows' embeddings go through the exchange, like the trunk's).
  const uint16_t *embed = nullptr;
  std::vector<Buffer> bufs;
};

// Called with a copy on the host of an intermediate (golden tap points: embed, layers.N/in_h, attn_norm, attn out, ffn_norm, ffn out,
// layers.N/out_h, final/hc_pre, final/norm, final/logits; with ForwardOptions::fine_taps also the per-op names listed in m5prep/../m6prep/TAPS.md,
// all of them golden tensor names or derivable from one). dtype is "bf16", "f32" or "i32"; shape rows x cols.
using TapFn = std::function<void(const std::string &name, const void *host, const char *dtype, int64_t rows, int64_t cols)>;

class Forward {
 public:
  Forward(sycl::queue &q, DeviceAllocator &a, const deepseek41::Config &c, const std::vector<int> &layers, const ForwardOptions &o);
  void set_tap(TapFn f) { tap_ = std::move(f); }
  // c757 (XEN_DS41_HOSTPROF=1, default off): host wall-clock split of every TP4 call by window size n, no added syncs (steady_clock reads only):
  // prefetch start (hash ids + Engram prefetch thread), embed (host copy + its wait), layer launches (host time to enqueue / run all layers, Engram layers separate), head launches, final wait for the card, total.
  struct HostProf { double pre = 0, embed = 0, layers = 0, engram = 0, eg_join = 0, head = 0, wait = 0, total = 0; long calls = 0, launches = 0, graph_calls = 0; };
  void hostprof_report(int stage);  // prints the table per n to stderr and clears it
  void set_profile(PhaseProfile *p) { prof_ = p; }  // c542: nullptr = off (the default: no added waits)
  // c542: host seconds spent blocked on the card (the per-layer picks wait, the logits wait) and on the CPU experts since the last call;
  // wall minus these is host time spent submitting / planning (when that dominates, the card waits for the host)
  void take_block_times(double &card, double &cpu) { card = t_block_, cpu = t_cpu_wait_, t_block_ = t_cpu_wait_ = 0; }
  // XEN_DS41_ENGRAM=1: the host side of Engram layers 1 / 14 - the token history (hash ids) and the table rows. Both outlive the Forward; one HashState per sequence,
  // shared by every stage that owns an Engram layer (run() pushes the call's tokens once: a stage that finds them already there skips). Without them a layer 1 / 14 throws.
  void set_engram(xenithium::ds41::engram::HashState *ids, xenithium::ds41::engram::RowSource *rows) { eg_ids_ = ids; eg_rows_ = rows; }

  // ids: n token ids (host). n > 1 is a prefill and needs st.pos == 0; n == 1 is a decode step. Returns logits [head_rows][vocab] (fp32,
  // the last head_rows tokens of the call). Advances st.pos.
  std::vector<float> run(const ModelWeights &w, SeqState &st, const int32_t *ids, int n);
  ~Forward();

  // c537 (ds-06, the m3 stage model): routed experts that are NOT all on the card. When a provider is set, ModelWeights::experts is not used:
  // after each layer's router the call's picks (n rows x topk expert ids, a host copy; the queue has drained) go to the provider, which must make
  // every pick readable by the MoE kernels from VRAM before it returns (ExpertPool::ensure + HotCache::prepare) and returns that layer's table.
  using ExpertProvider = std::function<ExpertPtrs(int layer, const int32_t *picks, int n)>;
  void set_expert_provider(ExpertProvider p) { provider_ = std::move(p); }
  // c542: routed experts served on the CPU for one-row calls (decode). After the router, the picks, their route weights and the experts'
  // input row (xn_q, bf16) go to the host in one wait; `plan` returns the layer's slab table and sets sel[j] = k >= 0 for every pick it
  // serves on the CPU (output row k; the work runs asynchronously), -1 for the slab picks. The card then runs the slab picks' gate/up and
  // the shared expert's gate/up; `finish` waits for the CPU and returns its rows [k][hidden] (bf16 values, host memory valid until the next
  // plan), which are uploaded and mixed into moe_down in ascending expert id, the same sum as an all-card layer (same arithmetic: tested
  // bit-identical against moe_body.hpp in tests/ds41_cpu_experts_test.cpp). Multi-row calls (prefill) keep the provider path.
  using CpuPlan = std::function<ExpertPtrs(int layer, const int32_t *picks, const float *weights, int n, const uint16_t *x_bf16, int32_t *sel)>;
  using CpuFinish = std::function<const float *(int &rows)>;
  void set_cpu_experts(CpuPlan plan, CpuFinish finish) { cpu_plan_ = std::move(plan), cpu_finish_ = std::move(finish); }
  // c554 (XEN_DS41_EP4, the all-cards MoE): the routed experts of every layer run on ALL the runner's cards, each card one exact TP slice
  // (expert_pool.hpp xtp_slot: gate/up columns + down OUTPUT columns, so gathering gives the one-card bits). After the router the call's picks,
  // route weights and the experts' input (xn_q, bf16 [rows][hidden]) go to the host in one wait; `plan` gets them plus this card's device
  // copies (x_dev / idx_dev / w_dev) and starts the gate/up slices on every card (this card's queue included); the shared expert's gate/up is
  // queued here after it; `finish` gathers act, runs the down slices, gathers the routed sum and copies it into y_dev on THIS card's queue
  // (in order, before shared_down adds the shared expert). Takes precedence over the provider and the CPU path; no ModelWeights::experts.
  using RemotePlan = std::function<void(int layer, int rows, const int32_t *picks, const float *weights, const uint16_t *x_bf16, const uint16_t *x_dev,
                                        const int32_t *idx_dev, const float *w_dev)>;
  using RemoteFinish = std::function<void(int rows, float *y_dev)>;
  void set_remote_moe(RemotePlan plan, RemoteFinish finish) { remote_plan_ = std::move(plan), remote_finish_ = std::move(finish); }
  // c706 (XEN_DS41_EP4_DEVX): a remote MoE whose exchange needs no host wait. dev_only: the plan gets no host copies of the picks / weights /
  // input (the callbacks read the device pointers), so the call skips the packed d2h and its wait. graph_support: false = the remote MoE blocks the
  // host (EP4 host exchange), so the step graph stays off for this Forward; true = its work can be recorded. The hooks bracket a step-graph
  // recording / replay so the other cards' queues are recorded and replayed together with this stage's graph (EP4 donors).
  struct RemoteGraphHooks {
    std::function<void()> begin_capture, end_capture, abort_capture, begin_replay, end_replay;
  };
  void set_remote_dev_only(bool v) { remote_dev_only_ = v; }
  void set_remote_graph_support(bool v) { remote_graph_ok_ = v; }
  void set_remote_graph_hooks(RemoteGraphHooks h) { remote_hooks_ = std::move(h); }
  // c693 TP4 dense trunk: one exchange shared by all `ranks` stages (each stage owns one card / Forward) and this stage's rank.
  // In TP4 every stage holds all layers; run_stage embeds its vocab slice through the exchange, runs layer_tp4, and returns the
  // local vocab slice of the last head_rows logits [head_rows][vocab / ranks]. The server concatenates the slices. The routed
  // expert slices are served by tp4_plan_ (gate/up on this card, returns the local act device pointer) and tp4_down_ (down slice
  // into out_local_dev); the shared expert's local slices are launched by layer_tp4 around the two exchanges.
  using Tp4MoePlan = std::function<float *(int layer, int rows, const uint16_t *x_dev, const int32_t *idx_dev, const float *w_dev)>;
  using Tp4MoeDown = std::function<void(int rows, float *out_local_dev)>;
  // c757: ONE source of truth for the TP geometry: the attached exchange. set_tp4 checks the slice geometry against ex->ranks() (also without the lean work space) and, when ForwardOptions::tp_ranks / tp_rank were given
  // (lean work-space plan), that they equal the exchange's; every later geometry decision (WO_TILE, Engram wkv slice, head slice, ext attention) reads tp_ranks() below, never o_.tp_ranks.
  void set_tp4(xenithium::tp4::Exchange *ex, int rank);
  int tp_ranks() const;
  static constexpr int kExtSplits = 10;  // c754: key-tile splits of attn_core_mla (the core scratch is sized for them when XEN_DS41_EXT_ATTN is on)
  xenithium::ds41::attn::CoreArgs ext_args(const xenithium::ds41::attn::CoreArgs &ca, int R, int64_t hg) const;
  void check_ext_attn_tp4();  // c754: XEN_DS41_EXT_ATTN needs exactly 16 heads per card (checked when the exchange is attached: o_.tp_ranks is only set by the lean option)
  // c743: the embedding table lives in HOST memory (one copy for all 4 stages, bf16 [vocab][hidden]): the TP4 embed rows are copied from it to the card instead of gathered from the cards'
  // vocab slices over the exchange (the same rows, bit for bit; frees 0.31 GiB a card and one collective a step). Set after set_tp4, before the first call.
  void set_embed_host(const uint16_t *table) {
    if (table && step_graph_) throw std::runtime_error("set_embed_host: the host embedding does a host memcpy + wait per call, not allowed with the step graph");
    embed_host_ = table;
  }
  void set_tp4_moe(Tp4MoePlan plan, Tp4MoeDown down) { tp4_plan_ = std::move(plan), tp4_down_ = std::move(down); }
  // c763 XEN_DS41_PF_XCHG=1 (default off): TP4 calls of >= min_rows rows send the MoE activations over the exchange as bf16 (the fp8 round trip runs on the
  // card's own slice first: its 32-blocks never straddle a slice, so the values are the same, and they are exact in bf16) and the down slice reads them as
  // bf16 (down16, set by the server when its grouped MoE runs those calls); the wo_b and MoE outputs, rounded to bf16 values on the card before the gather
  // (the rounds the one-card path applies after it, element-wise), go as bf16 too. Same bits as the fp32 wire, half the bytes.
  using Tp4MoeDown16 = std::function<void(int rows, const uint16_t *act_bf16_dev, float *out_local_dev)>;
  void set_tp4_moe_down16(Tp4MoeDown16 down16, int min_rows) { tp4_down16_ = std::move(down16), pf_wire_min_ = min_rows; }
  void set_pf_wire(bool on) { pf_wire_ = on; }
  // c793 XEN_DS41_PF_SKIP (request "pf" bit 16): the total prompt length N of the request whose chunks follow (0 = off). Prompt chunks that no later work can read skip
  // the layers after the last kv-source layer (their only persistent state is the 128-row window ring: rows older than the cone below are never read again), and the
  // last kv-source layer keeps only its compressor + indexer keys. Bit-identical to the full run for every row the decode can ever read (proof in c793 PROGRESS.md).
  void set_pf_skip_end(int64_t n) { pf_skip_end_ = n; }
  int64_t pf_skip_layers_done() const { return pf_skip_done_; }  // layer calls skipped / reduced since construction (a counter for the logs)
  void set_pf_trunk(bool on) { pf_trunk_ = on; }  // c763 XEN_DS41_PF_TRUNK: trunk GEMMs of prompt chunks (>= pf_wire_min_ rows, 64) on XMX; per request like set_pf_wire  // c763: per request (the server's "pf" field); XEN_DS41_PF_XCHG=1 sets the default
  // c537 (ds-06 / ds-07): one pipeline stage's share of a call over w.layers (this stage's layers, ascending). first: the ids are embedded here;
  // otherwise import_handoff() must have brought the previous stage's rows for this call. last: final collapse, norm, head -> logits of the
  // last head_rows tokens; otherwise the result is empty and export_handoff() hands the rows on. run() == run_stage(.., true, true).
  // Each stage keeps its own SeqState (its layers' rings and pools); every stage advances its st.pos by n.
  std::vector<float> run_stage(const ModelWeights &w, SeqState &st, const int32_t *ids, int n, bool first, bool last);
  // c764 (TP4 only): ONE decode step for R users at once (Qwen StepModel::step: one row per slot). Row u is user u's next token ids[u] at its own
  // position sts[u]->pos; hss[u] is that user's Engram history (the server pushed ids[u] already, as for a 1-row call). The row-independent work
  // (embed, mixers, norms, every GEMM and gather, router, experts, head) runs once over the R rows with the same kernels as an R-row call; the
  // per-sequence work (Engram rows, window ring, compressor + state, index keys, indexer score / select + candidate carry, core attention) runs
  // per user with the 1-row arguments of a single-user decode step, so each user's attention is the single-user one. Same collectives per step
  // as a 1-row call. Returns run_stage's shape for R head rows (logits slices or head-pick words, row u = user u); every sts[u]->pos += 1.
  // R <= min(max_rows, SeqState::kMaxVerify); no taps, no MTP taps, no step graph (eager, like run_stage_tp4).
  std::vector<float> run_multi_tp4(const ModelWeights &w, const std::vector<SeqState *> &sts, const std::vector<xenithium::ds41::engram::HashState *> &hss,
                                   const int32_t *ids_host, int R);
  // c555: logits rows of the next calls (0 = ForwardOptions::head_rows). A verify call asks for all its rows (<= SeqState::kMaxVerify).
  void set_head_rows(int r) { head_rows_call_ = r; }
  // c555: undo the last call (a continuation of n <= kMaxVerify rows at pos0 > 0) except its first `keep` rows: the window slots of the
  // dropped rows get their old contents back, a ratio > 1 compressor state is set to what decoding the kept rows alone leaves, st.pos =
  // pos0 + keep. Pool / index-key rows of dropped positions stay (each is rewritten before any position can see it). Waits.
  void rollback(SeqState &st, int keep);
  // c774 draft trees (TP4 verify calls; tree_plan.hpp): the NEXT run_stage call feeds the rows of a tree (par[0] = -1, par[r] < r, rows in
  // depth-first preorder with the top-1 chain first). Row r is fed at position pos0 + depth(r); a chain-shaped tree is a plain call. Every
  // stage of the TP4 set gets the same tree. set_tree(nullptr, 0) clears it.
  void set_tree(const int *par, int n);
  // c774: after a tree call: keep the root path path[0..keep) (path[0] = 0) as positions pos0 .. pos0 + keep - 1 (ring slots, ratio-2
  // compressor state, pool / index-key rows from the stash; the dropped rows' slots get their saved rows back) and move the path rows'
  // DSpark taps to rows 0 .. keep - 1 (mtp_append(0, keep, pos0) then appends them). st.pos = pos0 + keep. No host wait (in-order queue).
  void rollback_tree(SeqState &st, const int *path, int keep);
  // c774: the DSpark LATTICE (ds41_tree.hpp TreeLattice): the block rows at p + 1 .. p + depth through the 3 blocks once, then per level one
  // launch set for that level's expansions (Markov bias of the expanded node, top-3 + log-sum-exp over the whole vocab, cross-card merge).
  // exps[e] = {level, pe, pk} (pe = -1: bonus). Out (host, after one wait): ids [E][3], x [E][3], lse [E]. TP4 only; every card returns the same.
  void mtp_draft_lattice(const MtpWeights &w, int64_t p, int bonus, const int32_t *exps, int E, int depth, int32_t *ids, float *x, float *lse);
  // c749: scheduling switches for the TP4 spec loop (bit mask; mask 0 runs the c742 kernels and copies. NOT behind the mask: the verify-window branch needs ForwardOptions::mtp, the peer exchange is sized from dspark_block and k, spec_room keeps max(k, 4) spare positions; every bit is bookkeeping only, greedy output is unchanged):
  //   1 head pick: a TP4 call returns per row (max, index, non-finite count) of this card's vocab slice instead of the slice (see head_pick_words)
  //   2 fused rollback: ONE kernel undoes every layer's ring slots + compressor rows from a task list, and rollback() does not wait (the queue is in-order)
  //   4 Engram prefetch: the Engram rows of a call (decode / verify, n <= kMaxVerify) are gathered + dequantised on a helper thread from the start of the call; the upload is async.
  //     c841: PROMPT CHUNKS (n > kMaxVerify) take the same helper-thread prefetch, default ON and independent of this mask (kill switch XEN_DS41_ENGRAM_CHUNK_PREFETCH=0):
  //     a chunk's token ids are already known at the call start, so the rows of layers 1 and 14 are fetched while layer 0 .. 13 compute. Numerics are bit-identical
  //     (the same gather_emb / rows); only the scheduling changes. Host-only: the pinned staging is host RAM, the scratch and VRAM are unchanged.
  enum : int { kC749Pick = 1, kC749Rollback = 2, kC749Prefetch = 4 };
  void set_c749(int mask) { c749_ = mask; }
  bool eg_chunk_prefetch() const { return eg_chunk_prefetch_; }  // c841: prompt-chunk Engram prefetch on (default) / off
  void set_pick_noise(const PickNoise *n) { if (n) pick_noise_ = *n; else pick_noise_.inv_t = 0.0f; }  // c810: the next TP4 calls with the head pick draw (Gumbel-max) instead of taking the argmax; nullptr = greedy
  static constexpr int kHeadPickWords = 3;  // per row: bits of the slice max, global vocab index, count of non-finite logits
  // after a TP4 call made with kC749Pick the call returns hr * kHeadPickWords floats holding these 32-bit words (bit-cast): see head_pick_words()
  static void head_pick_decode(const float *w, float &val, int32_t &idx, int32_t &nonfinite) {
    std::memcpy(&val, w, 4);
    std::memcpy(&idx, w + 1, 4);
    std::memcpy(&nonfinite, w + 2, 4);
  }
  // c555 DSpark (ForwardOptions::mtp; the stage that runs layers 37..39 and the head): the rows r0 .. r0 + m - 1 of the LAST call's main
  // hidden (accepted positions pos_first ..) go into every block's ring; mtp_draft drafts k (<= block) tokens after position p (bonus =
  // the trunk's token for p + 1). mtp_reset clears the rings (a new sequence).
  void mtp_reset();
  void mtp_append(const MtpWeights &w, int r0, int m, int64_t pos_first);
  // c760: ctx_p >= 0 (TP4 only) = a CHAINED block: positions p + 1 .. but the ring window is the one that ends at position ctx_p (the verified context), not p
  void mtp_draft(const MtpWeights &w, int64_t p, int bonus, int k, int32_t *out, int64_t ctx_p = -1);
  // c742: with set_tp4 the three above run on all four cards at once (one thread per card, the same call order on every card; the collectives need all ranks):
  // the drafter's weights are row slices, its attention and MoE use the trunk's exchanges, the head is the vocab slice plus a cross-card argmax, and every
  // card returns the same ids.
  void mtp_tap(bool on) { mtp_tap_on_ = on; }  // c742: the main-hidden taps (3 launches per decode token) only while a speculative request runs
  // c742 check mode (XEN_DS41_MTP_CHECK=1): the last mtp_draft's per-step local sums (logits slice + Markov bias), k rows of vocab/ranks floats, to compare with the full-vocab argmax
  std::vector<float> mtp_debug_rows(int k);
  void mtp_set_check(bool on) { mtp_check_ = on; }  // c742: the drafter keeps its per-step sums (check mode) only while a request asks
  // the hand-off of n rows: the hc streams [n][hc_mult][hidden] bf16, then the carried pre-mix [n][kHcCoef] f32 (what the next layer's hc_pre reads)
  int64_t handoff_bytes(int n) const;
  void export_handoff(int n, void *host);        // after a non-last run_stage; waits
  void import_handoff(int n, const void *host);  // before a non-first run_stage; waits
  // c542: the SIDE hand-off of a stage cut inside layers 20..39 (at an index-source layer 24 / 28 / 32 / 36): the later stage's layers read
  // the compressed pool + index keys of kv source `src` (layer 20) and the candidate carry of layer 20, which live on the earlier stage. The
  // earlier stage exports, after each run_stage, the pool / key rows THIS call wrote (j in [pos0 / ratio, (pos0 + n) / ratio)) and, with
  // carry, the call's candidate blocks (cblk rows + ncblk + the host Carry); the later stage imports them before its run_stage into a
  // REPLICA of the source in its own SeqState (SeqState allocates one for every kv_from its layers read). A byte copy: numerics unchanged.
  void set_side_export(int src, bool carry) { side_ex_src_ = src, side_ex_carry_ = carry; }
  void set_side_import(int src, bool carry) { side_im_src_ = src, side_im_carry_ = carry; }
  void export_side(const SeqState &st, int n, std::vector<uint8_t> &host);  // after run_stage (st.pos already advanced by n); waits
  void import_side(SeqState &st, int n, const std::vector<uint8_t> &host);  // before run_stage; waits

  // c694: XEN_DS41_STEP_GRAPH state. enabled = env read at construction; records / replays count this Forward's captures and
  // graph submissions (a replay is one host submit for the whole stage kernel chain); active = a graph is held for the current key.
  struct StepGraphInfo { bool enabled = false; bool active = false; uint64_t records = 0, replays = 0; int64_t bucket = 0; uint64_t captured_kernels = 0; };
  StepGraphInfo step_graph_info() const;

  const std::vector<ScratchBuf> &scratch() const { return layout_; }
  int64_t scratch_bytes() const { return scratch_total(layout_); }

 private:
  void engram_layer(const LayerWeights &lw, int n, int64_t pos0);  // Engram of layers 1 / 14: host ids + rows, wkv GEMM, gate
  void layer(const ModelWeights &w, const LayerWeights &lw, const ExpertSet &es, SeqState &st, int n, bool prefill, int64_t pos0);
  // c694 step graph (forward.cpp): a one-row, first/last stage decode call is captured once per (stage, bucket) and replayed.
  struct StepGraphState;
  bool step_graph_ = false;             // XEN_DS41_STEP_GRAPH at construction (default off: eager, unchanged)
  bool step_graph_submit_ = false;      // true while layer() records graph kernels: dynamic widths/pos, no host waits/copies
  bool step_graph_failed_ = false;      // a capture/replay failed: stay eager for the rest of this Forward
  bool graph_eligible(const ModelWeights &w, SeqState &st, const int32_t *ids_host, int n, bool first, bool last, int64_t pos0) const;
  std::vector<float> run_stage_graph(const ModelWeights &w, SeqState &st, const int32_t *ids_host, int n, bool first, bool last);
  void graph_stage_kernels(const ModelWeights &w, SeqState &st, int n, bool first, bool last, int64_t pos0);
  void graph_prepare_inputs(const ModelWeights &w, SeqState &st, const int32_t *ids_host, int n, bool first, int64_t pos0);
  step_graph::SlotCache<StepGraphState> step_graph_states_;  // c706: one recorded graph per SeqState (a graph holds that sequence's device pointers)
  uint64_t graph_records_ = 0, graph_replays_ = 0, graph_captured_kernels_ = 0;
  int64_t graph_bucket_rows_ = 128;     // launched indexer row bucket of the current/recorded graph
  int64_t graph_key_pos0_ = -1;
  float *graph_first_carry_ = nullptr;  // coef_carry_ buffer the recorded first layer reads (identity is copied there each step)
  int32_t *vis_slots_ = nullptr;        // per index-source layer visible-width device slot (fixed pointer for the graph)
  int vis_slots_n_ = 0;
  std::vector<int> vis_slot_of_layer_;  // layer id -> vis_slots_ index (-1 when the layer is not an index source)
  std::vector<int32_t> h_vis_;          // persistent host copies for the async copies before replay
  int32_t h_id_ = 0;
  int64_t h_pos_ = 0;
  std::vector<float> h_ident_;          // kHcCoef floats (identity pre-mix)
  struct EngramSlot { int layer = -1; int64_t rows = 0, cols = 0; uint16_t *dev = nullptr; std::vector<uint16_t> host; uint16_t *pin = nullptr; /* c785: pinned staging of the TP4 step graph */ };
  std::vector<EngramSlot> eng_slots_;
  std::unique_ptr<sycl::queue> side_q_;  // c721 (XEN_DS41_TP4_SHARED_SIDEQ=1): the shared expert's gate/up on a second in-order queue of the same card, overlapped with the routed gate/up
  bool side_q_on_ = false;
  std::vector<int32_t> tp4_vis_;  // c721: persistent host source of the per-layer visible-width upload (an async copy must not read a dead local)
  void layer_tp4(const ModelWeights &w, const LayerWeights &lw, SeqState &st, int n, bool prefill, int64_t pos0);
  // c785 XEN_DS41_GRAPH=1 (default off): the plain TP4 decode step (n == 1) of every card is recorded once into a SYCL command graph and replayed after that: one host submit
  // per token instead of ~1,100 kernel launches. One graph per SeqState and per key (start parity of the collective sequence, indexer bucket, head rows, pick); the host
  // inputs (token id, position, visible widths, embedding row, Engram rows) are copied to fixed device slots before every replay.
  struct Tp4GraphState;
  bool tp4_graph_ = false;
  int tp4_graph_mode_ = 0;  // XEN_DS41_GRAPH: 1 = plain decode steps (1 row), 2 = plus the MTP verify windows (2..kMaxVerify rows)
  bool tp4_graph_failed_ = false;
  bool tp4_graph_eligible(const ModelWeights &w, SeqState &st, int n, bool last) const;
  bool run_stage_tp4_graph(const ModelWeights &w, SeqState &st, const int32_t *ids_host, int n, bool last, std::vector<float> &out);  // false = not done, the caller runs the eager step
  step_graph::SlotCache<Tp4GraphState> tp4_graph_states_;
  mutable const char *tp4g_why_ = nullptr;  // last reason a step was not recorded (printed on change)
  step_graph::BadSizes tp4g_bad_;  // bit n set: a window of n rows failed to record, stays eager
  uint64_t tp4g_records_ = 0, tp4g_replays_ = 0, tp4g_fallbacks_ = 0, tp4g_nodes_ = 0;
  uint16_t *tp4g_pin_ = nullptr;  // pinned host staging of the graph's small inputs (ids, pos, identity, visible widths)
  size_t tp4g_pin_bytes_ = 0;
 public:
  bool tp4_graph_on() const { return tp4_graph_; }
  struct Tp4GraphInfo { bool enabled = false; uint64_t records = 0, replays = 0, fallbacks = 0, nodes = 0; };
  Tp4GraphInfo tp4_graph_info() const { return {tp4_graph_, tp4g_records_, tp4g_replays_, tp4g_fallbacks_, tp4g_nodes_}; }
 private:
  std::vector<float> run_stage_tp4(const ModelWeights &w, SeqState &st, const int32_t *ids_host, int n, bool last);
  // c764: the per-user context of a run_multi_tp4 call (null = every other call, the unchanged paths)
  struct MultiCall {
    std::vector<SeqState *> st;                               // row u's sequence
    std::vector<xenithium::ds41::engram::HashState *> hs;     // row u's Engram history
    std::vector<int64_t> pos;                                 // row u's position (st[u]->pos at the call)
    std::vector<xenithium::ds41::cand::Carry> carry;          // row u's layer-20 candidate carry (cblk row u * candidate_blocks)
  };
  MultiCall *multi_ = nullptr;
  void engram_layer_multi(const LayerWeights &lw, int R);  // c764: Engram rows of every user's position, one upload + wkv + gate over R rows
  std::vector<float> tp4_head_out(const ModelWeights &w, int n, int hr);  // c764: final mix, norm, head (+ c749 pick) of the last hr of n rows; waits
  void mtp_block(const LayerWeights &lw, int bi, int R);  // c555
  void need_piece(const char *name, int64_t bytes) const {  // c750: the arena's as<> does not check; pieces shrunk for TP4 (stream2, moe_act) are asserted where a path needs them
    if (s_.size_of(name) < bytes) throw std::runtime_error(std::string("scratch piece '") + name + "' is " + std::to_string(s_.size_of(name)) + " bytes, this path needs " + std::to_string(bytes));
  }
  void mtp_block_tp4(const LayerWeights &lw, int bi, int R);  // c742
  void mtp_append_tp4(const MtpWeights &w, int r0, int m, int64_t pos_first);
  // Opt-in fused 3-stage DSpark KV commit (XEN_DS41_DSPARK_FUSED_COMMIT=1): caches stacked 3-stage WKV + fixed 128-row scratch & shared zero-stride RoPE table.
  // Cache keys assume immutable MtpWeights device buffers over the lifetime of Forward (same contract as LayerWeights).
  struct DsparkFusedCache {
    uint16_t *kv3_local = nullptr;  // [kWindow][3 * kD] bf16 (384 KiB)
    uint16_t *kv3_full = nullptr;   // [kWindow][3 * kD] bf16 (384 KiB, TP4 only)
    float *rope_tbl = nullptr;      // [kWindow][kRope] f32 shared zero-stride RoPE table (32 KiB)
    uint16_t *wkv3_bf16 = nullptr;  // stacked [3 * slice][D] bf16
    uint8_t *wkv3_fp8 = nullptr;    // stacked [3 * slice][D] fp8 e4m3
    uint8_t *wkv3_s = nullptr;      // stacked [3 * slice / block][D / block] e8m0
    const void *key_w[3] = {nullptr, nullptr, nullptr};
    const void *key_s[3] = {nullptr, nullptr, nullptr};
    int key_slice = 0, key_D = 0, key_block = 0;
    bool key_fp8 = false;
  };
  bool dspark_fused_commit_ = false;
  DsparkFusedCache dspark_cache_{};
  bool prepare_dspark_fused_cache(const MtpWeights &w, int slice, bool need_full);
  void mtp_draft_tp4(const MtpWeights &w, int64_t p, int bonus, int k, int32_t *out, int64_t ctx_p = -1);
  bool mtp_tap_on_ = true;
  bool mtp_check_ = false;
  // c774: the lattice scratch "mtp_lat": Markov embedding rows [4][rank <= 256] bf16, per-card summaries [4][8], gathered [4][8 x 4], results ids / x [16][3], lse [16]
  static constexpr int kLatMaxLevel = 4, kLatMaxExp = 16, kLatMaxRanks = 4;
  static constexpr int64_t kLatMeBytes = 4 * 256 * 2;
  static constexpr int64_t kLatBytes = kLatMeBytes + (4 * 8 + 4 * 8 * 4 + 16 * 3) * 4 + (16 * 3 + 16) * 4;
  std::vector<int32_t> mtp_ids_;  // c742: persistent host ids of the drafter's block rows (the embed exchange reads them)
  // stride > cols: the device rows hold `stride` elements of which the first `cols` are the tap (copied packed)
  void tap(const std::string &name, const void *dev, const char *dtype, int64_t rows, int64_t cols, int64_t stride = 0);

  sycl::queue &q_;
  deepseek41::Config c_;
  ForwardOptions o_;
  std::vector<int> layers_;
  std::vector<ScratchBuf> layout_;
  std::vector<Arena::Piece> pieces_;
  Arena s_;
  Buffer inv_;           // [2][32] fp32 inverse frequencies: plain (theta 10000) and YaRN (compress theta)
  static constexpr int64_t kRepackTmpBytes = 16ll << 20;  // c743 "repack_tmp" (TP4 only): the largest TP4 wo slice is 10 MiB
 public:
  uint8_t *repack_tmp() const { return s_.as<uint8_t>("repack_tmp"); }
  static constexpr int64_t repack_tmp_bytes() { return kRepackTmpBytes; }
 private:
  int64_t idx_stride_ = 1;
  int idx_tile_ = 0;                   // c743: indexer tile (tokens per scoring pass; 0 = the whole call)
  bool cand_ = false;                  // XEN_DS41_CAND at construction: the two-level (candidate-block) indexer of layers 20 .. 39 (cand_flow.hpp)
  xenithium::ds41::cand::Carry cand_carry_;  // what layer 20 left for layers 24 .. 36 of the current call
  bool grouped_ = false;               // c545: XEN_DS41_MOE_GROUPED at construction (default on; "0" off)
  bool engram_ = false;                // XEN_DS41_ENGRAM at construction (engram_flow.hpp)
  bool idx_fast_ = false;              // XEN_DS41_IDX_FAST at construction (default ON): the c509 fast indexer kernels (ds41/attn_index_fast.hpp),
                                       // bit-identical to the old ones (tests/ds41_indexer_fast.cpp); "0" = old kernels for A/B
  bool attn_dec_ = false;              // c733 XEN_DS41_ATTN_DEC at construction (default OFF): decode core / idx_q / idx_key / compress kernels (ds41/attn_core_dec.hpp), bit-identical; decode rows only (R <= 4)
  bool ext_attn_ = false;              // c754 XEN_DS41_EXT_ATTN at construction (default OFF): decode / verify / drafter core = attn_core_mla (DPAS split-K, TP4 with 16 heads per card), not bit-identical
  bool core_fast_ = false;             // XEN_DS41_CORE_FAST at construction (default ON): the fast attention core kernels (ds41/attn_core_fast.hpp,
                                       // the c501b mapping), bit-identical to the old core (tests/ds41_core_fast.cpp); "0" = old attn_core for A/B
  xenithium::ds41::engram::HashState *eg_ids_ = nullptr;
  xenithium::ds41::engram::RowSource *eg_rows_ = nullptr;
  // c677, XEN_DS41_IQ_LIB (the library path; the engine process of the compact quant uses its own kernels and must NOT set it): 0 off (default), 1 = compact experts with q8 activations + dp4a (fast), 2 = compact experts, exact fp32 dequant (slow reference)
  int iq_mode_ = 0;
  struct IqScratch { int8_t *xq = nullptr, *aq = nullptr; float *xd = nullptr, *ad = nullptr; int16_t *xg = nullptr, *ag = nullptr; } iq_s_;
  void iq_alloc_scratch();
  float *coef_carry_ = nullptr, *coef_attn_ = nullptr, *coef_ffn_ = nullptr;
  TapFn tap_;
  PhaseProfile *prof_ = nullptr;  // c542
  double t_block_ = 0, t_cpu_wait_ = 0;  // c542
  bool hp_on_ = false;                    // c757 XEN_DS41_HOSTPROF
  std::map<int, HostProf> hp_;
  double hp_eg_ = 0, hp_eg_join_ = 0;     // Engram layer host time / prefetch wait inside the current call
  // c721 (XEN_DS41_TP4_STAMP=1): device-clock stamps at the phase marks instead of the profiler's queue drains: no host sync, so the phases of a TP4 decode
  // step are timed by the GPU itself (Qwen's dec_stamp pattern). stamp_report() prints the per-phase table of this stage.
  bool stamp_on_ = false;
  bool stamp_act_ = false;  // c757: this TP4 call is stamped
  int stamp_rows_ = 1;
  uint64_t *stamp_dev_ = nullptr;
  static constexpr int kStampMax = 4096;
  int stamp_n_ = 0;
  std::vector<int> stamp_phase_;
  std::vector<uint64_t> stamp_launch_, stamp_ticks_;
  double stamp_wall0_ = 0;
  std::chrono::steady_clock::time_point stamp_t0_;
  double stamp_acc_ticks_[PhaseProfile::kCount + 1] = {};
  double stamp_acc_launch_[PhaseProfile::kCount + 1] = {};
  int64_t stamp_acc_calls_[PhaseProfile::kCount + 1] = {};
  double stamp_span_ticks_ = 0, stamp_wall_s_ = 0;
  int64_t stamp_tokens_ = 0;
  void stamp_mark(int phase);
  void stamp_begin();
  void stamp_end();
 public:
  bool stamp_enabled() const { return stamp_on_; }
  void stamp_report(int stage);  // prints the accumulated table (stderr) and clears it
 private:
  void pmark(int phase) {         // c542: drain + account one phase (no-op without a profiler)
    if (stamp_on_) {
      if (stamp_act_) stamp_mark(phase);  // c757: only the calls with stamp_rows_ rows (XEN_DS41_TP4_STAMP_ROWS, default 1 = decode steps)
      return;
    }
    if (!prof_) return;
    q_.wait();
    prof_->add(phase);
  }
  int head_rows_call_ = 0;  // c555
  // c774 draft trees: the layout of the next / current tree call, its device tables and the branch-tile copy streams
  bool tree_next_ = false, tree_on_ = false, tree_last_ = false;
  TreeLayout tree_lay_;
  int64_t tree_pos0_ = -1;
  uint32_t *tree_dev_ = nullptr;             // [0, 16): ancestor masks, [16, 32): depths, [32, ..): remap tables (kTreeRemap ints a ratio)
  static constexpr int kTreeRemapPairs = 16;
  static constexpr int kTreeRemap = TreeLayout::kMaxRows * (1 + 2 * kTreeRemapPairs);  // per ratio: [16] counts, then [16][16] (group, stash row) pairs
  std::vector<uint32_t> tree_host_;          // the host source of tree_dev_ (lives until the call's wait)
  int64_t *tree_tasks_dev_ = nullptr;        // copy tasks (dst, src, words)
  int32_t *tree_streams_dev_ = nullptr;      // stream s = tasks [so[s], so[s + 1])
  static constexpr int kTreeMaxTasks = 16384, kTreeMaxStreams = 2048;
  std::vector<int64_t> tree_tasks_;          // host side (lives until the next call's wait, like c749_tasks_)
  std::vector<int32_t> tree_streams_;
  std::vector<int64_t> tree_acc_tasks_;      // rollback_tree's lists (separate: its upload is not waited on)
  std::vector<int32_t> tree_acc_streams_;
  std::vector<int> tree_stream_of_;          // [layer][tile][phase] -> stream (-1 = none); phases: 0 owner pre, 1 owner post, 2 index pre, 3 index post
  int tree_stream(int layer, int tile, int phase) const {
    const size_t i = (static_cast<size_t>(layer) * TreeLayout::kMaxRows + static_cast<size_t>(tile)) * 4 + static_cast<size_t>(phase);
    return i < tree_stream_of_.size() ? tree_stream_of_[i] : -1;
  }
  void tree_prepare(SeqState &st, int64_t pos0);   // builds + uploads the tables and streams of a tree call
  void tree_run_stream(int s);                     // one ordered copy stream (one launch)
  void tree_task(std::vector<int64_t> &tk, void *dst, const void *src, int64_t bytes);
  int c749_ = 0;
  bool eg_chunk_prefetch_ = true;              // c841: prompt-chunk Engram prefetch (XEN_DS41_ENGRAM_CHUNK_PREFETCH=0 = off); host-only, no VRAM change
  int64_t *c749_tasks_dev_ = nullptr;          // c749: device rollback task list (dst, src, words) x kC749MaxTasks
  PickNoise pick_noise_;                       // c810: see set_pick_noise
  int32_t *c749_pick_dev_ = nullptr;           // c749: head-pick triples [8][3]
  static constexpr int kC749MaxTasks = 1024;
  bool c749_tasks_inflight_ = false;           // c757: an async memcpy from c749_tasks_ may still be queued
  std::vector<int64_t> c749_tasks_;            // host side of the task list: must outlive the async copy (the next call's wait covers it)
  struct EgPre {                               // c749: Engram rows of the current call, filled by a helper thread
    std::vector<int> layers;
    std::vector<uint16_t *> emb;               // [layer slot] -> PINNED host rows [max(max_rows, kMaxVerify) * emb] (sycl::malloc_host; c757: the async upload to the card reads them; freed in ~Forward after the queue drained). c841: prompt chunks (n up to max_rows) use the same slots
    size_t cap_elems = 0;                       // elements per pinned slot
    std::vector<char> ready;
    std::mutex mu;
    std::condition_variable cv;
    std::string err;
    int n = 0;
    int64_t pos0 = -1;
    std::thread th;
  };
  std::unique_ptr<EgPre> egpre_;
  void engram_prefetch_start(int n, int64_t pos0);
  void engram_prefetch_join();
  std::vector<int64_t> mtp_pv_;  // c555: host inputs of the drafter (live until its wait)
  std::vector<int32_t> mtp_iv_;
  int32_t mtp_bonus_ = 0;
  std::vector<uint16_t> mtp_sv_;
  std::vector<float> mtp_fv_;
  int side_ex_src_ = -1, side_im_src_ = -1;  // c542: side hand-off (-1 = none)
  bool side_ex_carry_ = false, side_im_carry_ = false;
  bool side_ready_ = false;                   // import_side ran for the coming call
  xenithium::ds41::cand::Carry side_carry_;   // the imported carry, applied after run_stage clears its own
  CpuPlan cpu_plan_;     // c542
  CpuFinish cpu_finish_;
  std::vector<int32_t> h_picks_, h_sel_;  // c542: host copies of one call's picks / CPU selection (stable until the next call)
  std::vector<float> h_w_;
  std::vector<uint16_t> h_x_;
  std::vector<uint32_t> h_pack_;  // c542: the packed d2h copy of one call
  ExpertProvider provider_;  // c537: empty = every expert of a layer is in ModelWeights::experts (the M2 path, unchanged)
  RemotePlan remote_plan_;   // c554
  bool remote_dev_only_ = false, remote_graph_ok_ = false;  // c706: a remote MoE is not graph-recordable unless its installer says so (set_remote_graph_support(true))
  RemoteGraphHooks remote_hooks_;
  RemoteFinish remote_finish_;
  xenithium::tp4::Exchange *tp4_ = nullptr;  // c693 TP4 dense exchange (null = off, the unchanged path)
  // c731 / c738 XEN_DS41_WO_TILE (default off): the TP4 slices of attn.wo_a / attn.wo_b are repacked IN PLACE (through a temp buffer) into the tile-contiguous decode layout
  // at the first TP4 call; from then on every wo call goes through wo_tile_gemv (rows <= 8 per launch; longer prompt chunks run in pieces of 8 rows)
  int *hc_cnt_ = nullptr;  // c732 hc_norm_fused arrival counters (zeroed once in the constructor)
  bool hcn_ = false;       // XEN_DS41_HC_NORM at construction
  int wo_tiled_ = 0;  // 0 = not prepared, 1 = tiled, -1 = switch off, -2 = a repack failed half way (poisoned: every later prepare fails)
  void wo_tile_prepare(const ModelWeights &w);
  int tp4_rank_ = 0;
  const uint16_t *embed_host_ = nullptr;  // c743
  uint16_t *embed_pin_ = nullptr;  size_t embed_pin_cap_ = 0;  // c750: pinned (sycl::malloc_host) staging; was a pageable vector. Old note:       // c743: host staging of one call's embedding rows (lives until the next call: the copy is waited on anyway)
  void embed_rows_tp4(const int32_t *ids_host, int n, const uint16_t *embed_dev, uint16_t *dst_dev);
  Tp4MoePlan tp4_plan_;
  Tp4MoeDown tp4_down_;
  Tp4MoeDown16 tp4_down16_;  // c763
  int pf_wire_min_ = 1 << 30;
  bool pf_wire_ = false;     // c763 XEN_DS41_PF_XCHG=1
  bool idx_shard_ = false;    // c793 XEN_DS41_IDX_SHARD
  int64_t pf_skip_end_ = 0;   // c793
  int64_t pf_skip_done_ = 0;  // c793
  bool pf_trunk_ = false;    // c763 XEN_DS41_PF_TRUNK=1
  int pf_trunk_min_ = 64;
  bool experts_elsewhere() const { return static_cast<bool>(provider_) || static_cast<bool>(remote_plan_); }  // c554: no ModelWeights::experts
};

}  // namespace xenithium::arch::ds41
