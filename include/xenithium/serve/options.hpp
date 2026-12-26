// Xenithium · every setting of xenithium-server, parsed once (tools/server/options.cpp: the flag table, defaults and
// validation; docs/server-env.md: the meaning of each) and handed to the serving backend of the
// checkpoint's arch (serve/backend.hpp). A backend reads the fields that apply to it; arch-specific resolution of
// shared settings (e.g. flint's prefill numerics for `auto`) happens in its backend, never in the server.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace xenithium::serve {

struct Options {
  // ---- what and where ----
  std::string model_dir;
  std::string chat_template = "auto";  // auto | builtin | jinja | FILE
  std::string host = "0.0.0.0";
  int port = 8000;
  std::string served_name = "xenithium";
  bool stub = false;  // GPU-less scripted engine behind the real server
  bool plan = false;  // --plan: print the load's memory plan as JSON (no GPU, no model load) and exit
  bool report_launch = false;  // --report-launch: GET /v1/models shows the command line and XEN_ variables (benchmarks: run this yourself)
  double stub_step_ms = 2;
  int stub_tokens_per_step = 1;

  // ---- sequences, KV, cards ----
  int slots = 4;
  int64_t context = 32768;  // the max context: one request's most tokens (max_model_len); YaRN past the trained positions
  int max_output_tokens = 0;  // per-request API output cap; 0 = disabled
  int64_t kv_pool_tokens = -1;  // -1 = auto, N = a pool of N tokens shared by the slots (the server refuses 0)
  std::string kv = "int8";  // int8 | bf16 | int4 (hy41 defaults to int4 when !kv_explicit)
  bool kv_explicit = false;
  std::string kv_split = "heads";  // qwen38 TP4: heads | tokens (the two cards of a kv head split its tokens)
  bool kv_vrot = false;     // --kv int8-v4h: int8-v4 with V rotated (the arch's resolve sets it, kv then reads int8-v4)
  double reserve_gib = 0.25;
  bool reserve_explicit = false;
  int tp = 2, card = 0;  // cards (TP1 / TP2); TP1's card
  std::string emu_card = "off";  // off | b65 | b60 | b50: run as that card (XEN_EMU_CARD, util/cards.hpp, rt/card.hpp)
  // auto | b70 | b65 | b60 | b50: the launch shapes of that card's Xe cores on this card's memory (XEN_LAUNCH_PROFILE,
  // rt/launch_profile.hpp); auto = from the card (or the emulated card)
  std::string launch_profile = "auto";
  std::string wire = "bf16";
  std::string yarn_tiers = "on";  // qwen35 / qwen38 / llama: YaRN per request past the trained positions, or one factor
  std::string prefill_wire = "auto";  // the prefill two-card sums: bf16 partials or fp32; auto = qwen35 bf16, qwen38 fp32
  // qwen38's decode attention-side two-card sums: bf16 partials or fp32; auto = fp32 (qwen38 ignores --wire,
  // whose default bf16 would otherwise change the live numerics). qwen35 keeps --wire.
  std::string decode_wire = "auto";
  // qwen38's decode MoE combine two-card sum: bf16 partials or fp32; auto = fp32 (a numerics change: opt-in, KL-gated)
  std::string decode_moe_wire = "auto";
  int threads = 16;
  bool graphs = true;
  bool graphs_explicit = false;
  bool prefill_graphs = false;  // qwen38: prompt calls of fewer than 128 rows replay recorded graphs (--prefill-graphs)

  // ---- prefill ----
  int prefill_chunk = 0;  // 0 = the arch's
  double prefill_stall_ms = 100;
  double prefill_part_ms = -1;  // -1 = the arch's
  int pf_burst_min = 0;       // --prefill-burst-min N: waiting prompts that start a burst of prefill calls without decode steps (0 = off)
  double pf_burst_ms = 300;   // --prefill-burst-ms MS: the longest a burst runs since the last decode step
  double pf_group_ms = 0;     // --prefill-group-ms MS: a burst's merged call stops at this predicted time (0 = off)
  int prefill_merge = 16;  // qwen35: the waiting prompts one prefill call may carry; 1 = one each
  std::string prefill_attn = "auto";  // auto | exact | fast | int8 | int8-fast (auto kept: backends resolve it)
  std::string prefill_w4 = "a8";  // exact | dequant | a8
  int attn_tail = 2;  // qwen35 / llama prefill attention context splits: 1 = the last wave's work-groups, 2 = + calls under one wave, 0 = none
  int prefill_gemm_rows = 1024;  // qwen35: rows per call from which the wide W4A8 GEMMs take oneDNN (128..4096; below 1024 a numerics change that pays with KV lending)
  int prefill_short = 32;  // qwen35: prefill calls of <= N rows run their int4 GEMMs on the decode kernels (0 off, 1..32)
  std::string prefill_gemm = "onednn";  // onednn | onednn-all | esimd: qwen35 W4A8 prefill GEMMs n >= 6144 (onednn-all: every one) on oneDNN; qwen38 int8 trunk with chunks >= 2048
  std::string prefill_a8_keep;
  std::string prefill_a8_body = "auto";  // auto | slm | direct: qwen35 W4A8 prefill GEMM body
  std::string prefill_moe = "auto";  // qwen38: auto | w4a8 | w4a16 | w4a16-fast | w8a16 (auto: w4a8 on four cards, else w4a16; int8 experts: w8a16)
  std::string prefill_dense = "w8a8-row";  // qwen38
  int prefill_cold_stage = 128;  // qwen38
  int prefill_fetch = 0;        // qwen38 (two cards)
  std::string kv_lend = "on";  // qwen38: the KV pool's free pages hold cold experts (on|off)
  int64_t kv_lend_keep = 32768;  // qwen38: KV tokens kept free below the lent pages
  double kv_lend_park_s = 3600;  // qwen38: a parked prefix above the keep is dropped after this long (0 = never)
  std::string kv_lend_pressure = "kv";  // qwen38: kv | lru | idle (core:BatchConfig:lend_pressure)
  double kv_lend_grace_s = 60;  // qwen38: with idle, parked at least this long
  std::string expert_exchange = "on";  // qwen38: the hot experts follow the decode traffic while serving (on|off)

  // ---- weights ----
  std::string lm_head = "auto";  // auto | int8 | int4 | int4-rescore
  int lm_head_tiles = 32;
  std::string draft_head = "auto";
  std::string decode_moe = "w4a16";  // qwen38: auto | w4a8 | w4a16 | w8a16 (int8 experts: W8A16 for all but w4a8)
  std::string gdn_w4 = "int8";  // qwen38
  // qwen38: plan matrices (int8 rows at load) whose name contains one of these comma-separated patterns load as int4 g128
  // by round-to-nearest instead (ModelOptions::w4_tensors: GDN in_proj_qkv | z and out_proj only, the matrices with a W4
  // consumer); empty = none. w4_mse 1: their scales by the MSE clip search (ModelOptions::w4_mse)
  std::string w4_tensors;
  int w4_mse = 0;
  int w4_rot = 0;  // --w4-rot 1, the w4_tensors in a block-Hadamard basis (ModelOptions::w4_rot)
  int w4_items = 1024;  // qwen35
  int attn_select = 0;  // qwen35
  int prefill_select = 0;  // qwen35: page-selected prefill attention, pages; 0 = dense
  std::string select_heads = "auto";  // qwen35: auto = each sequence measures its heads' page counts (--attn-select) | same
  std::string decode_attn = "auto";  // qwen35: auto | exact | fast | int8 | int8-fast; auto = int8-fast on the int8 KV with dense attention, else exact
  std::string decode_w4 = "exact";  // qwen35: exact | a8: the decode int4 GEMMs on int8 activations; opt-in

  // ---- MoE placement ----
  long long hot = 0;  // routed experts held in VRAM over ALL layers (each split over the cards); 0 = as many as fit
  std::string hot_rank;
  // qwen38: the decode MoE's CPU path for cold experts; off by default
  std::string moe_cpu = "off";  // off | auto | avx512 | avx2
  int moe_cpu_threads = 8;  // per card
  std::string moe_cpu_cores;  // first core per card, "A,B" (empty = 0 and threads; -1 = unpinned)
  int moe_cpu_pct = 70;
  int moe_cpu_min_rows = 1;
  int moe_cpu_min_cold = 2;
  int moe_cpu_timeout_ms = 500;

  // ---- drafters ----
  std::string mtp;  // qwen38: the MTP drafter checkpoint
  std::string ple_dir;  // qwen38: the n-gram table's shard files from another directory (e.g. a copy on an SSD); empty = the model's
  int mtp_depth = 3;  // qwen38
  int drafter = 1;  // qwen35: the checkpoint's own MTP layer
  int draft_vocab = 98304;
  std::string drafter_model;  // a DFlash 2 / DBlaze-2 checkpoint (--drafter-model / --drafter-path)
  int drafter_depth = 0;      // optional explicit block-drafter chain depth (0 = auto/checkpoint max, 1..15)
  int drafter_defer = 64;
  double drafter_cut = 0.02;
  double drafter_adaptive_cut = 0.0;  // Hy4.1 DFly2.1/DBlaze cumulative confidence cutoff (0 = off, default)
  int drafter_sparse_reuse = 0;       // Hy4.1 verify-block sparse indexer reuse (0 = off default, 1 = on)
  int dyn_cache = -1;                 // Hy4.1 W-TinyLFU dynamic VRAM expert cache (-1 = auto ON for TP=1 cold, 0 = off, 1 = on)
  int drafter_tree = 7;  // DDTree: qwen35's DFlash 2 tree nodes per pass, one greedy stream (0 = the chain)
  int drafter_tree_seqs = 2;  // trees in steps of up to this many sequences (1 = one stream only)
  // auto | on | off: a sampled request's DSpine tree scores carry its draws (DFlashOptions::tree_noise: by_temperature,
  // always, off)
  std::string drafter_tree_noise = "auto";
  // qwen38 with a DFlash drafter: a feature of target layer t is captured after the attention mixer of layer t + 1 -
  // shift (0 = the completed output of layer t, SGLang's capture; ModelOptions::dflash_feat_shift)
  int drafter_feat_shift = 0;
  // 0 = a feature is the mean of the hyper-connection streams, 1 = the capture layer's attention input (its HC mix;
  // ModelOptions::dflash_feat_tap)
  int drafter_feat_tap = 0;
  // qwen38 (opt-in, off by default): the routed experts per token at test time and how the weights are calibrated.
  // moe_topk 0 = the checkpoint's num_experts_per_tok; 1..16 = that many. moe_topk_norm "" / "none" = the weights renormalised
  // over the picks (stock); "token_alpha" = also scaled by sum(top-r p) / sum(top-k_train p) (Ebing and Glavas 2026, Eq. 4).
  // (ModelOptions::moe_topk / moe_topk_norm; kernels/moe/moe_topk_norm.hpp)
  int moe_topk = 0;
  std::string moe_topk_norm;
  // qwen35 step rows:
  // step_rows: a step's rows in all, 8, 16, 32, 64 or 128 (64 / 128: qwen38 on four cards only; llama / flint run 8 at
  // any setting; 8 needs slots <= 8);
  // seg_rows: one sequence's verify, 8 or 16 (16 = the default: a drafter trained on a 16-token block, DSpine b16;
  // the GDN's pending logs hold 16 rows per slot: more VRAM per slot; 8 = a drafter trained on an 8-token block,
  // DFlash 2; llama / flint run 8 at any setting);
  // draft_depths: drafts per sequence in a step of 1, 2... sequences ("15,7,4,3": comma list, at most 16; missing
  // entries and "" keep the default table 7,7,4,3,1,1,1,1,0..); each <= seg_rows - 1, n x (depth + 1) <= step_rows;
  // drafter_wide: with seg_rows 16, one stream drafts 15 (a 16-row tree of drafter_tree_wide nodes, or a chain without
  // trees) after a verify that accepted this many drafts or more, else the table's pick (0 = the table only).
  // step_rows 0 = the model's default (qwen35 32; qwen38 16, on four cards 64 with the budget by stream count; 128 is
  // opt-in via --step-rows 128 / XEN_STEP_ROWS=128); step_rows_or(d) reads it
  int step_rows = 0;  // llama / flint run 8 at any setting above 8
  int rows32_from = 0;  // (qwen38, step_rows >= 32): streams from which a step takes the 32-row budget, 2..6; 0 = 6
  int step_rows_or(int def) const { return step_rows > 0 ? step_rows : def; }
  int seg_rows = 16;  // llama / flint run 8 at any setting
  std::string draft_depths;
  int drafter_wide = 7;
  int drafter_tree_wide = 15;
  bool drafter_cut_explicit = false;
  bool draft_vocab_explicit = false;
  bool drafter_tree_explicit = false;
  bool drafter_tree_wide_explicit = false;
  bool drafter_wide_explicit = false;
  bool drafter_feat_tap_explicit = false;
  bool drafter_explicit = false;
  // With a block drafter: the block drafter drafts steps of fewer sequences than this, the checkpoint's MTP layer
  // steps from this many on (the default 9: the block drafter for 1-8 sequences)
  int drafter_mtp_from = 9;
  // The block drafter's q, o, gate | up and down matrices as int4 (round-to-nearest per 128-k group
  // at load) on the W4A16 decode GEMMs, 0 = int8 per row. Drafts only (the output is the same); arch flint keeps int8.
  int drafter_int4 = 1;
  // qwen38 DFlash2 opt-in 4-bit drafter weights (0 = int8 default unchanged, 1 = int4 g128 RTN + fused w4a16 swiglu;
  // --q38-drafter-int4 / XEN_Q38_DRAFTER_INT4). Separate from drafter_int4 (1) so qwen38's default stays unchanged.
  int q38_drafter_int4 = 0;
  int adaptive_depth = 1;
  int unequal_segments = 1;  // a draft depth per request (qwen38 with DFlash)
  int lookup = 4;  // lookup drafting: the match length (0 = off)
  int copy_lookup = 0;  // lossless suffix/n-gram context copy lookup (0 = off, 1 = on; --copy-lookup / XEN_MUSE_COPY_LOOKUP)
  int burst_edit = 0;   // lossless BurstEdit M=32 + Edit-Bridge + suffix tree (0 = off default, 1 = opt-in; --burst-edit / XEN_BURST_EDIT)
  std::string spec_mode = "ze";  // speculative mode: exact (linear chain) or ze (16-node exact T=1.0 adaptive ZE tree; --spec-mode / XEN_SPEC_MODE)
  std::string qsa_model;  // opt-in distilled KVQSA global indexer safetensors (--qsa-model / XEN_MUSE_QSA_MODEL / XEN_QSA_MODEL)
  std::string selfspec_lora;  // opt-in 1-Loop Self-Speculative LoRA adapter dir/file (--selfspec-lora / XEN_SELFSPEC_LORA; inkling2)
  int qsa_topk = 512;     // selected 4-token blocks per global layer (--qsa-topk / XEN_MUSE_QSA_TOPK, 64..2048)
  int conf_rows = 1;  // rows by the drafts' confidence (0 = off, 1 = on, the default; qwen38 with the DFlash drafter)

  // ---- adapters ----
  std::string lora;  // a PEFT LoRA adapter directory (adapter_model.safetensors + adapter_config.json); qwen35 / llama only
  // v1.5 clean-room Layer-1 Engram graft (opt-in; completely disabled when engram_graft is empty)
  std::string engram_graft;         // --engram-graft FILE (bline-engram-graft-v1 .safetensors)
  std::string engram_tables;        // --engram-tables DIR (directory holding engram-L1.json or engram.json)
  double engram_graft_alpha = 1.0;  // --engram-graft-alpha F (>= 0; 0.0 = bit-exact bypass)

  // ---- prefix cache ----
  int prefix_cache = 1;
  double prefix_cache_gib = 8;
  int prefix_mark_min = 1024;
  int prefix_live = 0;
  // the snapshot store's policy (core::BatchConfig::prefix_mark_last / prefix_slot_reserve): the resume point of a
  // chat prompt is a mark, and each slot keeps the snapshot its next turn continues from; 0 = the plain LRU store
  int pc_mark_last = 1;
  int pc_slot_reserve = 1;

  // ---- Tier-2 KV spillover (core:BatchConfig, model/kv_spill.hpp) ----
  // What the prefix cache's RAM tier gives up (a parked sequence whose KV pages were taken, a preempted request, an
  // evicted cache entry) is written to a directory on NVMe and read back when the same conversation comes back, instead
  // of the whole prompt being prefilled again. Off ("") by default: then no part of it runs and the prefix cache
  // behaves exactly as without the feature. XEN_KV_SPILL_DIR / XEN_KV_SPILL_GIB name the same two settings when the
  // flags are not given; a flag always wins over its environment.
  std::string kv_spill_dir;
  double kv_spill_gib = 0;  // the byte cap over the directory; 0 = uncapped (the filesystem's own room is the limit)
  int kv_spill_records = 64;  // at most this many sequences held on disk, least recently used first (0 = no bound)
  int64_t kv_spill_min_tokens = 1024;  // a sequence shorter than this is not worth a write: the cold prefill is taken

  // ---- thinking budget (core:BatchConfig, engine:SamplingParams::reasoning_open) ----
  // A chat that starts inside its reasoning block may spend at most this many reasoning tokens before the engine closes
  // the block for it and lets it answer (0 = off: nothing of it runs, every request decodes as before). The closing text
  // is encoded with the checkpoint's tokenizer at launch; the engine emits it in place of the model's picks, one token
  // per step, and the request keeps the rest of its max_tokens for the answer. XEN_THINKING_BUDGET names the same
  // setting when the flag is not given; the flag wins.
  int thinking_budget = 0;
  // per-effort budgets, e.g. "minimal=512,low=512,medium=2048,high=4096,xhigh=8192,max=12288,ultra=12288,default=8192"
  // (empty = one budget for every request). XEN_THINKING_BUDGET_TABLE names the same setting when the flag is not given.
  // With a table and no --thinking-budget, the engine-wide budget is the table's default (else its largest entry).
  std::string thinking_budget_table;
  std::string thinking_end_str = "\n\nI have thought enough; time to answer.\n</think>\n\n";

  // ---- image input ----
  int vision = 0;  // load the checkpoint's vision tower (qwen38 / muse); 0 = text only
  std::string vision_model;  // muse: vision pack directory (--vision-model / XEN_MUSE_VISION_MODEL); empty = auto
  std::string vision_bridge;  // nemotron_h: vision projector bridge safetensors/dir (--vision-bridge / XEN_VISION_BRIDGE); empty = auto
  int vision_cpu = 0;  // muse: 1 = run vision encoder on CPU (0.00 GiB GPU VRAM; --vision-cpu / XEN_MUSE_VISION_CPU)
  bool vision_explicit = false;
  bool vision_cpu_explicit = false;
  long long vision_max_pixels = 1048576;  // an image is scaled down to at most this many pixels (~1,024 tokens at 1M)
  int vision_images = 16;  // images of the largest size the image rows hold at once (per card)
  // media URLs (image_url / input_image / video_url): http(s) fetched by the server; data: always
  int media_urls = 1;  // 0 = data: URLs only
  std::string media_domains;  // comma-separated host names a URL may name (empty = any)
  double media_timeout_s = 30;  // one fetch (connect, redirects, body)
  // video input (video_url parts) through an ffmpeg subprocess
  std::string vision_ffmpeg = "ffmpeg";  // ffmpeg executable (path or name on PATH; ffprobe beside it); empty = video off
  long long video_max_pixels = 25165824;  // pixels over all sampled frames of one video (the checkpoints' video processor)
  double video_fps = 2;  // frames sampled per second of video (at most 30)

  // ---- sampling defaults: a request's value where it sends none; empty = the checkpoint's
  // generation_config.json (the engine's defaults for what that file leaves out: temperature 1, top_p 1, top_k off,
  // min_p 0, penalties off). A request's own value always wins.
  std::string temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty;
  // Qwen4: 1 = "high" and an unset reasoning effort render as xhigh (the
  // thinking-budget table still keys on the word the client sent). -1 = not given: XEN_EFFORT_RAISE, else 0.
  int effort_raise = -1;
  // The "fast" preset (server/fast_preset.hpp) as the default of chat requests: "" / off (the default) or fast.
  // XEN_PRESET_DEFAULT names the same setting when the flag is not given.
  std::string preset_default;
  // What a chat request that does not ask gets: "" / on (the template's own default: Qwen4 thinks at high), off (a
  // request with neither enable_thinking nor an effort: as if it sent enable_thinking: false) or low / high / xhigh (a
  // request with no effort: that effort). XEN_DEFAULT_THINKING names the same setting when the flag is not given.
  std::string default_thinking;
  // c171: the n-gram repetition stop of chat requests that send no repetition_detection of their own (production vLLM's
  // B70_DEFAULT_REPETITION_DETECTION): "max=1,min=1,count=128" = one token 128 times in a row ends the choice with
  // finish_reason "repetition". Empty = off. XEN_REPETITION_DETECTION names the same setting when the flag is not given.
  std::string repetition_detection;
  // q38-sec: 1 = the markup guard (request text such as "<|im_end|>" or "<think>" never becomes a control token; the
  // default), 0 = the old flat tokenization of the rendered prompt. -1 = not given: XEN_MARKUP_GUARD, else 1.
  int markup_guard = -1;

  // ---- serving loop ----
  bool warmup = true;
  int sample_threads = 4;
  int max_queue = 0;
  std::string queue_policy = "fifo";
  double queue_aging_s = 10, queue_timeout_s = 0;
  int idle_timeout_s = 300;
  // The largest request body the server reads (a Content-Length above it, or the chunks a chunked upload accumulates);
  // -1 = no limit, for a reverse proxy that caps instead (--max-body-bytes / XEN_MAX_BODY_BYTES).
  int64_t max_body_bytes = 64ll * 1024 * 1024;
  std::string api_key_file;  // file holding the API key; /v1/* then needs "Authorization: Bearer <key>" (the key is never an argument)
  std::string model_alias;   // comma list of extra model names a request may send besides served_name
  int sse_keepalive_ms = 5000;
  std::string cors_origin = "*";
  double log_interval_s = 10;
  // ---- WSL2 mode (util/wsl.hpp, docs/wsl.md) ----
  // auto (detect: /dev/dxg with no xe driver or a Microsoft kernel) | on | off (--wsl / XEN_WSL). The server passes the
  // answer on to the rest of the process as XEN_WSL, so the memory estimate (l0::vram_state) follows it.
  std::string wsl = "auto";
  // Seconds without a request after which the server sends itself a 1-token request (a WSL2 keep-alive: Windows pages an
  // idle card's memory out and replies come back as garbage); -1 = the default (30 in WSL2 mode, off elsewhere),
  // 0 = off (--wsl-keepalive-s / XEN_WSL_KEEPALIVE_S).
  int wsl_keepalive_s = -1;

  // ---- Dory 2.0 elastic loop controls (0/-1/empty = Just Works defaults: K=4, last_loop KV, loop_draft=0) ----
  int dory_loops = 0;
  std::string dory_kv_mode;
  int dory_loop_draft = -1;

  // ---- OS weight page-cache release (0 = off default, 1 = posix_fadvise DONTNEED after VRAM upload) ----
  int release_weight_page_cache = 0;
};

// ServeOptions:draft_depths parsed ("" = none; false on a bad list: not 0..15 integers, more than 16)
inline bool parse_draft_depths(const std::string &s, std::vector<int> &out) {
  out.clear();
  if (s.empty()) return true;
  size_t p = 0;
  while (p <= s.size()) {
    const size_t e = std::min(s.find(',', p), s.size());
    const std::string t = s.substr(p, e - p);
    if (t.empty() || t.size() > 2 || t.find_first_not_of("0123456789") != std::string::npos) return false;
    const int d = std::stoi(t);
    if (d > 15 || out.size() >= 16) return false;
    out.push_back(d);
    p = e + 1;
  }
  return true;
}

}  // namespace xenithium:serve
