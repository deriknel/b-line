// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
// xenithium-server's options: the flag table, the shared validation and the help text. Model-specific resolution (an
// arch's `auto` values, the options it ignores) is in its serving backend (src/arch/<id>/serve.cpp).
//
//   xenithium-server --model DIR [--slots N] [--context N] [--port P] [--host H] ...
//   xenithium-server --stub --model DIR ...     GPU-less: a scripted engine behind the real server
//
// The model directory supplies the weights, tokenizer.json, the chat template and generation_config.json (sampling
// defaults and EOS ids). Options, defaults in brackets:
//
// --host H [127.0.0.1] --port P [8000] --served-model-name S [xenithium]
//   the bind address: loopback by default, so a bare start is reachable from this machine only. A host other machines
//   can reach (0.0.0.0, this machine's own address) needs --api-key-file FILE, or --allow-insecure-bind
//   (XEN_ALLOW_INSECURE_BIND=1) to say the openness is meant. --plan opens no socket and is never refused.
// --slots N [4] sequences decoded at once, one state slot each (qwen38 / qwen35 1..16, llama / flint 1..8; qwen38 on four cards 1..64, on one or two cards 17..32 with XEN_SLOTS_WIDE=1 and --step-rows 32)
// --context N [32768] the max context: one request's most tokens (prompt + output; max_model_len), not a per-slot
//   reservation (the slots share the KV pool). Past the checkpoint's trained positions (262,144 on qwen35 / qwen38,
//   524,288 on Nanbeige) the load applies static YaRN at the smallest factor (steps of 0.01) that reaches it, on every
//   request; flint needs none (windowed rotary)
// --kv-pool-tokens auto|N [auto] one KV pool shared by the slots, so a long conversation uses the room the others
//   leave free. qwen35 / llama / flint: auto = the VRAM left after the warm-up minus --reserve, capped at
//   slots x context. qwen38: N = a pool of N tokens for the slots and the drafter, allocated before the hot-expert
//   placement (VRAM not held for idle contexts goes to hot experts); auto = min(slots, 4) contexts of at most the
//   trained positions each, at least one --context. A full pool preempts the youngest request.
// --kv int8|bf16|int8-v4|fp16|int4 [int8] (fp16 only for NemoChonk Preview; int4 for Muse) the KV cache's precision. int8-v4 (qwen38 and the dense 27B): K int8, V int4 with a
//   bf16 scale per 32 dims; on qwen38 it frees VRAM per card for hot experts at a 524,288-token pool. A numerics
//   change; llama / flint refuse it.
// --kv-split heads|tokens [heads] qwen38 on four cards: how the two cards of a kv head store its KV. heads = both hold
//   all of its tokens; tokens = each holds every other token: a quarter of the KV per card (the pool's tokens per GiB
//   about 1.75x at int8-v4), the partner's q heads computed on both, one exchange per attention layer; a numerics change.
//   Other models and card counts refuse tokens.
// --hot N [0] (MoE: the routed experts kept in VRAM, counted over ALL layers; each hot expert is split over the cards,
//   so N cost N half-experts on each; 0 = as many as fit the VRAM left)
// --plan print the load's memory plan as JSON (VRAM per card, the KV tokens the pool will hold, hot experts, pinned
//   host memory) and exit: no GPU, no model load. Exit 2 with the reason when the load would refuse the settings.
// --hot-rank F qwen38: the hot-expert ranking (XRC1), read at boot when it exists and written every 60 s of decoding
//   and at exit; a file of another model is neither read nor written. Empty = the default placement, nothing recorded.
// --moe-cpu off|auto|avx512|avx2 [off] qwen38: a host thread pool per card computes part of each decode layer's cold
//   experts (pinned RAM, AVX-512 BF16 or AVX2 + FMA) while the cards compute the rest; auto = the best ISA the CPU
//   has, a CPU without either leaves it off. A numerics change (the pool's summation order) and host-CPU dependent.
// --moe-cpu-threads N [8] per card, --moe-cpu-cores A,B [0,N] first core per card (-1 = unpinned),
//   --moe-cpu-pct P [70] of each layer's cold experts form the pool's fixed set, --moe-cpu-min-cold N [2] (per row and
//   layer: a row routing to fewer of the set's experts keeps them on the cards; a row's own count, so a sequence's
//   tokens do not depend on its batch-mates), --moe-cpu-min-rows N [1] (> 1 makes them depend on the batch again),
//   --moe-cpu-timeout-ms MS [500] (a card's wait per layer; on a timeout it computes them itself and the path goes off)
// --reserve GIB [0.25] --graphs 0|1 [1] --prefill-chunk N [0 = the arch's: qwen38 4,096, qwen35 2,048] --threads N [16]
// --mtp DIR [none] the MTP drafter checkpoint (runtime/mtp-int4-g32): speculative steps, MTP-3 for one decoding
//   request and MTP-1 each for two, plain rows for three or four; --mtp-depth N [3] its depth for one sequence, 1..3
// --ple-dir DIR [model dir] qwen38: read the PLE n-gram table from the safetensors files in DIR (a copy of the files
//   holding it, e.g. on an SSD; read in place, never loaded)
// --prefill-stall-ms MS [100] while requests decode, size each prefill call to take about this long (0 = full
//   --prefill-chunk calls) --sample-threads N [4]
// --temperature X --top-p X --top-k N --min-p X --presence-penalty X --repetition-penalty X [the checkpoint's
//   generation_config.json]: the sampling of requests that send no value of their own
// --effort-raise 0|1 [0] (Qwen4) "high" and an unset reasoning effort render as xhigh
//   (XEN_EFFORT_RAISE when the flag is not given; the thinking-budget table still keys on the word sent)
// --default-thinking on|off|low|high|xhigh [on] what a chat request that does not ask gets: off = a request with neither
//   enable_thinking nor a reasoning effort answers without thinking; low / high / xhigh = a request with no effort thinks
//   at that effort (the thinking-budget table keys on it; --effort-raise 1 still renders high as xhigh); a request's own
//   field wins (XEN_DEFAULT_THINKING when the flag is not given)
// --preset-default off|fast [off] the "fast" preset (half thinking budget + short voice, never on tool turns or with the
//   request's own system prompt) as the default of chat requests; a request's "preset": "fast" / "off" wins
//   (XEN_PRESET_DEFAULT when the flag is not given; docs/fast-preset.md)
// --repetition-detection SPEC [off] c171: chat requests without their own repetition_detection end with finish_reason
//   "repetition" once their output ends in a pattern of min..max tokens repeated count times ("max=1,min=1,count=128",
//   production vLLM's B70_DEFAULT_REPETITION_DETECTION; XEN_REPETITION_DETECTION when the flag is not given)
// --markup-guard 0|1 [1] q38-sec: added-token text inside request data (messages, tool calls, tool schemas: "<|im_end|>",
//   "<|im_start|>system", "<think>", "<tool_call>") stays text, never a control token (a prompt-injection guard); prompts
//   without such text tokenize exactly as before. 0 = the old flat tokenization (XEN_MARKUP_GUARD when the flag is not given)
// --prefill-moe auto|w4a8|w4a16|w4a16-fast [auto] the prefill experts' activations: int8 or bf16 (w4a16-fast: bf16 with
//   the int4 widen's offset outside the DPAS operand, not the same bits); auto = w4a8 on four cards (the faster form
//   there), w4a16 on one or two (where the W4A8 kernels are slower); w8a16 = int8-row experts (the int8 bake, whose only
//   form it is: on that checkpoint auto picks it and w4a8 / w4a16-fast are refused)
// --prefill-dense w8a8|w8a8-row|w8a16 [w8a8-row] the prefill dense trunk's activations: int8 on s8 x s8 DPAS or bf16
//   (w8a8-row: int8 per row, the HC mixer on bf16)
// --decode-moe auto|w4a8|w4a16|w8a16 [w4a16] the decode experts' activations: int8 or bf16; auto = as the checkpoint's
//   experts were tuned (quantization_config.act_bits 8: w4a8). An int8-expert checkpoint (w8r1) runs W8A16: auto, w8a16
//   and w4a16 (bf16 activations) name it, w4a8 is refused; w8a16 on an int4 checkpoint is refused
// --gdn-w4 int8|int4|int4-qkvz [int8] the GDN projections' format: int8 rows (converted from the BF16 checkpoint) or
//   the directory's int4 GPTQ tensors (`xenithium-bake gdn4-calib`; int4-qkvz: in_proj_qkv | z only, out_proj int8):
//   a numerics change
// --w4-tensors PAT[,PAT..] [empty] qwen38: the int8 plan matrices whose name contains a pattern load as int4 g128 by
//   round-to-nearest at load (no bake; only the GDN in_proj_qkv | z and out_proj have a W4 consumer, e.g.
//   linear_attn.in_proj_qkv,linear_attn.out_proj): a numerics change; --w4-mse 0|1 [0] their scales by the MSE clip search;
//   --w4-rot 0|1 [0] those matrices in a block-Hadamard basis (H128 along k; their GEMMs rotate the input)
// --prefill-gemm-rows N [1024] qwen35 with --prefill-gemm onednn: the rows per call from which the wide W4A8 GEMMs
//   take oneDNN (128..4096). Below 1024: shorter prompts take oneDNN's rounding (a numerics change), and it pays only
//   while --kv-lend keeps the layouts
// --prefill-cold-stage N [128] VRAM blobs per card for copying a prefill call's multi-segment cold experts once, taken
//   only when some experts stay in host RAM (0 = read every segment over PCIe)
// --prefill-fetch N [0] qwen38 on two cards: VRAM for N cold expert blobs per layer, three times per card; a prompt
//   call of 4,096 rows and more copies each layer's cold experts (up to N) into it on the copy engine while the layers
//   before it compute, instead of its MoE reading them over PCIe (0 = off); identical output
// --prefill-graphs 0|1 [0] qwen38: a prompt call of fewer than 128 rows replays its layers from a recorded graph per
//   card once its shape (rows, position bucket, wire parities; any slot) has run twice; identical output, 1-2 ms less
//   per such call on two or four cards, 20-60 ms to record a shape
// --kv-lend on|off [on] qwen38: the KV pool's pages no sequence holds keep cold experts in VRAM (given back, no copy,
//   when the KV grows into them; refilled while the server is idle); identical output. On the dense 27B the pages keep
//   the wide prefill matrices' oneDNN layouts instead (no repack per call, given back the same way); there
//   --kv-lend-keep applies, the three below do not.
// --kv-lend-keep N [32768] KV tokens kept free below the lent pages (one eviction per N tokens of growth)
// --kv-lend-park-s S [3600] a parked prefix (prefix cache) holding pages above the keep is dropped after S seconds
//   parked, so its pages are lent to experts again while idle (0 = never)
// --kv-lend-pressure kv|lru|idle [kv] when a request's KV would give lent experts back: kv = it does (parked prefixes
//   stay); lru = parked prefixes above the keep are dropped first, least recently used first; idle = only those parked
//   at least --kv-lend-grace-s
// --kv-lend-grace-s S [60] see --kv-lend-pressure idle
// --expert-exchange on|off [on] qwen38 with cold experts: the hot set follows the decode traffic while serving
//   (exchanges between VRAM and pinned host memory on the copy engines; the same output)
// --prefill-part-ms MS [-1] while requests decode, a prompt that fits one prefill call runs it in parts of about this
//   long (whole layers), a decode step between them (0 = whole calls; -1 = the arch's: qwen38 12, qwen35 25 with every
//   call in parts)
// --vision 0|1 [0] image input: the checkpoint's vision tower loaded, image_url parts (data: URLs, PNG / JPEG) accepted
//   by /v1/chat/completions --vision-max-pixels N [1048576] an image is scaled down to at most N pixels (1M ~ 1,024
//   tokens) --vision-images N [16] largest images the image rows hold at once
// --media-urls 0|1 [1] media parts may name http:// / https:// URLs, fetched by the server (https through the
//   system's libssl.so.3 when present); 0 = data: URLs only --media-domains LIST [any] comma-separated host names a URL
//   may name (every redirect hop too) --media-timeout S [30] one fetch
// --vision-ffmpeg PATH [ffmpeg] video_url parts decoded by this ffmpeg (ffprobe beside it; the default name is also
//   looked up in util::ffmpeg_install_paths); empty or missing = video
//   parts get 400 --video-max-pixels N [25165824] pixels over all sampled frames of a video --video-fps F [2] frames
//   sampled per second
// --warmup 0|1 [1] scratch requests before listening, so the first request pays no first-use costs
// --prefill-merge N [16] (qwen35) the waiting prompts one prefill call may carry, 1..16: prompts whose whole remaining
//   prompt is one many-row call of 33..511 rows share a call of up to 1,023 rows (each padded to 16), so norms, GEMMs,
//   MLP and the two-card sums run once and the GDN core and the attention per prompt. A prompt's rows are its own
//   call's bit for bit. 1 = a call per prompt.
// --max-queue N [0 = unlimited] --queue-policy fifo|sjf [fifo] --queue-aging S [10]
// --max-body-bytes N [67108864] the largest request body read (a Content-Length above it, or the chunks a chunked
//   upload accumulates): -1 = no limit, for a reverse proxy that caps instead; 0 is refused
// --queue-timeout S [0] --idle-timeout S [300] --sse-keepalive-ms MS [5000]
// --cors-origin O [*] --log-interval S [10]
// --wsl auto|on|off [auto] WSL2 mode (docs/wsl.md; XEN_WSL): auto = on when /dev/dxg is there and the kernel is
//   Microsoft's or no xe driver is loaded. In the mode the free-VRAM budget is an estimate from Level Zero's total
//   (sysman reads none there; XEN_WSL_VRAM_MARGIN_GIB [1.0]) and the idle keep-alive below is on.
// --wsl-keepalive-s S [-1] after S seconds without a request the server sends itself a 1-token greedy request and
//   compares its answer with the first one (a loud warning when it changes: the card's memory came back wrong after a
//   Windows page-out); -1 = 30 in WSL2 mode, off elsewhere; 0 = off (XEN_WSL_KEEPALIVE_S)
// --stub-step-ms MS [2] --stub-tokens-per-step N [1] (stub only)
//
// The dense Qwen3.8-27B (arch qwen35) serves --slots sequences with its checkpoint's own MTP layer:
// --drafter 0|1 [1] (MTP-3 speculative steps), --draft-vocab K [98304] (the drafter's lm_head rows: token ids [0, K) +
// the special tokens; 0 = the whole vocabulary), --drafter-model DIR [none] (a DFlash 2 block drafter checkpoint, e.g.
// ~/models/qwen38-27b-dflash2, instead of the MTP layer: up to 7 drafts per step, an 8-row verify; --draft-vocab
// applies to it too; --drafter-defer N [64] its context rows of steps without drafts deferred per slot, 0 or 8..512;
// --drafter-cut P [0.02] one sequence's drafts kept while their confidence product >= P, 0 = all; --drafter-mtp-from
// N [9] with a DFlash drafter the checkpoint's MTP layer is loaded too and drafts for steps of N or more decoding
// sequences (0..16; 9 = the block drafter through 8 streams, MTP from 9), 0 = DFlash alone; --drafter-defer applies to
// MTP's KV rows too); --drafter-int4 0|1 [1] the block drafter's q, o, gate | up and down matrices as int4 (RTN at
// load, the same acceptance), 0 = int8 per row.
//
// qwen38: --drafter-model DIR (~/models/qwen38-flash-next-dflash2) serves the DFlash 2 drafter instead of --mtp (which
// is then not loaded; --drafter-mtp-from does not apply): 7 drafts per step and an 8-row verify per sequence,
// --drafter-defer / --drafter-cut / --draft-vocab as above; --mtp-depth applies to MTP only. --drafter-int4 does not apply
// (the drafter's matrices are int8 per row). --drafter-feat-shift 0|1 [0]: a feature of target layer t is captured after
// the attention mixer of layer t + 1 - shift (0 = layer t's completed output, the mean of its hyper-connection streams:
// SGLang's capture; 1 = one layer earlier). --drafter-feat-tap 0|1 [0]: 1 = the feature is that layer's attention input
// (its hyper-connection mixer's learned mix of the 4 streams) instead of the streams' mean. Without the flags the server reads
// XEN_DRAFTER_FEAT_TAP / XEN_DRAFTER_FEAT_SHIFT (0 or 1).
//
// --tp 1|2 [2]: qwen35 on two cards (TP2: every matrix split by head / column, the sums on the two-card wire) or on one
// (TP1: every matrix whole, no wire; the other card stays free, e.g. for a second server); --card N [0]: TP1's card
// (its Level Zero device index). qwen38: --tp 1|2|4.
//
// --emu-card off|b65|b60|b50 [off]: run as an Arc Pro B65 / B60 / B50 on a bigger Battlemage card (the B70): the kernels'
// launch shapes for its Xe cores, its VRAM for every budget; the server exports it as XEN_EMU_CARD (rt/card.hpp).
//
// --launch-profile auto|b70|b65|b60|b50 [auto]: the kernels' launch shapes for that card's Xe cores, on this card's
// memory (no VRAM hidden, unlike --emu-card); refused when the card has fewer cores than that one. The server exports
// it as XEN_LAUNCH_PROFILE (rt/launch_profile.hpp); the Fabric resolves it at open.
//
// --attn-select N [0] (opt-in): page-selected decode attention: every KV page's key bounds kept, and a decode step
// whose context passes N pages (N x 64 tokens) attends per sequence and kv head to N pages (the first, the last 16,
// the best page scores of the rest); 0 = dense attention; 32..4096.
// --select-heads auto|same [auto] (qwen35 with --attn-select N past 128) the pages each kv head keeps: auto = every
// sequence measures it (on its first 8 selected steps every head keeps N and the engine reads the page scores it
// computes anyway; heads whose attention is spread then keep more than N, sharp ones fewer, never under 128, the mean
// N; nothing to calibrate), same = N for every head. Not read with --attn-select 0.
// --prefill-select N [0] (qwen35, opt-in) page-selected prefill attention: a prefill call whose context passes N pages
// attends per attention row block and kv head to N pages chosen the same way, so the prompt's KV past that point is
// built on selected attention (another KV than a dense prefill's); 0 = dense prefill; 32..4096. Keeps the key bounds
// too. Runs with --prefill-attn auto, exact, int8-fast (int8 KV) or fast (bf16 KV).
// --decode-attn auto|exact|fast|int8|int8-fast [auto] (qwen35) the decode attention's numerics: fast = P.V on bf16 P
// only (on the int8 KV its q.k on int8 hi + lo q codes), int8 = q.k on int8 q per (row, head) x the int8 K codes,
// int8-fast = both (int8* need --kv int8; numerics changes; dense attention only: not with --attn-select). auto =
// int8-fast on the dense 27B with the int8 KV and dense attention, else exact.
// --decode-w4 exact|a8 [exact] (qwen35) a8 = the decode step's int4 GEMMs of the model (MLP, GDN, attention
// projections) on int8 activations per (row, 128-k group), the prefill W4A8's quantisation (a numerics change, opt-in;
// the drafters and lm_head stay W4A16; the dense 27B only).
// --wire bf16|fp32|int8 [bf16] the decode two-card sums' wire: bf16 partials, fp32 partials, or int8 (the dense 27B,
// TP2: 8-bit codes per 32 columns, 56 % of bf16's bytes, a numerics change).
// --rows32-from N [0 = 6] (qwen38 with --step-rows 32 / 64) the stream count from which a decode step takes the
//   32-row budget (2..6): fewer streams then draft deeper (e.g. 4 x 8 rows); the adaptive layouts pick by measured time.
// --decode-wire auto|bf16|fp32 [auto] (qwen38) the decode GDN / QSA two-card sums' wire: bf16 partials (half the
//   link bytes; a numerics change, KL-gated) or fp32; auto = fp32. qwen38 does not read --wire.
// --decode-moe-wire auto|bf16|fp32 [auto] (qwen38 TP2) the decode MoE combine's two-card sum: bf16 partials (each
//   card sends bf16(own), both sum bf16(own) + bf16(peer): half the combine's link words; a numerics change, KL-gated) or
//   fp32; auto = fp32. Env XEN_MOE_WIRE_BF16=1 turns it on too.
// --w4-items N [1024] the decode W4 GEMMs' k split target in work-items (512 = another fp32 order of the group sums).
// --prefill-attn auto|exact|fast|int8|int8-fast|onednn [auto = int8-fast on int8 KV, fast on bf16 KV] the prefill
// attention's numerics: exact = the decode path's; fast = the P.V sums as one bf16 number per term (half the P.V work,
// a numerics change; on the int8 KV its q.k runs on int8 hi + lo q codes); int8 / int8-fast: q.k on int8 q per (row,
// head) x the int8 K codes, P exact / P hi only; onednn = oneDNN's fused GQA attention in f16 on the gathered context.
// --prefill-w4 exact|dequant|a8 [a8] the prefill W4 GEMMs' numerics: exact = per-group fp32 sums; dequant =
// bf16(w x scale) weights with whole-k DPAS sums (a numerics change); a8 = int8 activations per (row, 128-k group),
// s8 x s4 DPAS (a numerics change; decode stays W4A16). --prefill-a8-keep SPEC: the W4 GEMMs that stay W4A16 under a8
// (ModelOptions:prefill_a8_keep, e.g. gdn+attn). --prefill-a8-body auto|slm|direct [auto]: the a8 GEMMs' ESIMD body
// (same outputs bit for bit): slm = the pipelined SLM body, direct = the SLM-free body, auto = slm at TP2, direct at TP1.
// --lm-head auto|int8|int4|int4-rescore [auto] the lm_head's format: auto = int4-rescore when the directory holds
// lm_head.weight and lm_head.qweight, int4 for an int4-only head, int8 otherwise; int8 = int8 rows (converted at load);
// int4 = the checkpoint's int4 g128 lm_head.qweight (`xenithium-bake head4-calib`; a numerics change);
// int4-rescore = the int4 rows score, each row's top --lm-head-tiles T [32] 16-column tiles per card are rescored by
// the int8 rows (both loaded, +636 MB per card; picks == int8 on every captured row).
// --chat-template auto|builtin|jinja|FILE [auto] the chat prompt renderer: auto = the checkpoint's own chat template
// (chat_template.jinja / tokenizer_config.json) through the engine's Jinja interpreter, the arch's built-in renderer
// when it ships none or it does not parse; builtin = the built-in renderer; jinja = the checkpoint's template or fail;
// FILE = that template file. The output parser is the arch's either way.
// --draft-head auto|int8|int4 [auto] the drafters' draft-vocabulary rows (auto = as the lm_head: int4 rows for int4 /
// int4-rescore).
//
// --reserve also sizes qwen35's auto KV pool. MoE / qwen38-only options (--hot-rank, --graphs (also arch flint),
// --prefill-moe / -dense, --decode-moe, --prefill-cold-stage, --prefill-fetch, --prefill-graphs, --mtp) do not apply to it.
//
// The prefix cache (qwen35, qwen38): --prefix-cache 0|1 [1] (finished requests leave their sequence on the slot and
// snapshots of its state; a new request continues the longest cached prefix of its prompt), --prefix-cache-gib F [8]
// (pinned host memory for the snapshots, both cards; one is ~147 MiB with the MTP drafter; allocated on first use, at
// most 8 per slot are kept), --prefix-mark-min N [1024] (a chat request's prefill call ends where its generation prompt
// starts when that is at least N tokens in: the snapshot the next turn continues from; costs one short call),
// --prefix-live 0|1 [0] (continue from a finished request's live state, its reply included: no reply re-prefill, but
// the reply's rows are decode rows where the run without the cache prefills them, so results differ in the last bits;
// 0 = from the mark's snapshot, identical results), --pc-mark-last 0|1 [1] (the snapshot where a chat prompt's next
// turn resumes is a mark, kept against plain snapshots), --pc-slot-reserve 0|1 [1] (each slot keeps the snapshot its
// next turn continues from against other slots' snapshots; 0 and 0 = the plain least-recently-used store). The two
// policy switches move no call boundary: outputs are those of the store without them.
//
// The Tier-2 KV spillover (--kv-spill-dir DIR, off by default): what the prefix cache's RAM tier gives up - a parked
// sequence whose KV pages were handed to another request, a preempted request, an evicted cache entry - is written to
// that directory on NVMe (one file per record, .tmp + fsync + rename, so a reader sees a whole record or none) and its
// tokens kept in the engine's Tier-2 index. The next request whose prompt starts with those tokens reads the bytes back
// onto a slot and prefills only its new tail, instead of the whole prompt from token 0. --kv-spill-gib F [0] caps the
// directory's bytes (the oldest-written records go first, never the one just written; a record the cap took reads as a
// miss and the sequence takes the cold prefill), --kv-spill-records N [64] bounds how many sequences are held,
// --kv-spill-min-tokens N [1024] skips writes for sequences too short to be worth one. Standard file I/O only: no
// /dev/shm (a directory under it is refused) and no driver host-buffer registration, so the tier costs no pinned memory
// beyond the caller's bounce buffer and survives a restart. XEN_KV_SPILL_DIR / XEN_KV_SPILL_GIB name the same two
// settings when the flags are not given.
//
// --step-rows 8|16|32|64 [0 = the model's], --seg-rows 8|16 [16], --draft-depths D1,D2.. [the built-in table] (qwen35):
// a step's rows in all; one sequence's verify rows (16 = a DSpine b16 drafter, 16-row GDN logs; 8 = an 8-block DFlash 2
// drafter, the 8-row GDN logs; llama / flint run 8); drafts per sequence at 1, 2.. sequences.
// --drafter-wide N [7]: with --seg-rows 16 one stream drafts 15 after N+ accepted drafts (the same output).
// --drafter-tree-noise auto|on|off [auto]: a sampled request's DSpine tree ranks its candidates with the request's own
// draws (score / T + the sampler's Gumbel noise at that position) instead of the tree temperature; the same
// distribution. auto = requests sampled at arch::kTreeNoiseFromTemperature or hotter, on = every sampled request.
// --adaptive-depth 0|1 [1]: the draft depth of each speculative step from the requests' acceptance and the step times;
// 0 = the fixed depth per request count.
// --unequal-segments 0|1 [1] (qwen38 with the DFlash drafter, the dense 27B with its drafter; with --adaptive-depth 1):
// each request its own draft depth - the requests expected to keep the most tokens draft, the rest run one row in the
// same step; 0 = one depth for all. The output is unchanged.
// --lookup 0|2..8 [4] (with a drafter) lookup drafting: a step's drafts may come from the request's own tokens (the
// tokens after the latest earlier occurrence of its last N tokens) when that has recently yielded more tokens per step
// than the drafter, skipping the drafter's pass. The output is unchanged.
// --conf-rows 0|1 [1] (qwen38 with the DFlash drafter alone; with --unequal-segments 1): where every stream drafts a
// 4-row block (13-16 streams, 7-8), each step gives its rows to the drafts the drafter is surest of: half the streams
// or so verify 4 rows, the rest 2, from a few layouts whose step graphs the warm-up records (contexts up to 64K tokens,
// before the longest contexts' graphs). The output is unchanged.

#include "options.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <filesystem>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/server/repetition.hpp"
#include "xenithium/server/thinking_budget.hpp"
#include "xenithium/server/fast_preset.hpp"
#include "xenithium/rt/launch_profile.hpp"
#include "xenithium/kernels/moe/moe_topk_norm.hpp"  // pure C++: the opt-in test-time MoE top-k names and bounds
#include "xenithium/util/cards.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/wsl.hpp"

namespace xenithium::server_cli {

namespace {

int parse_nonnegative_int(const char *v) {
  char *end = nullptr;
  errno = 0;
  const long long x = std::strtoll(v, &end, 10);
  if (errno != 0 || end == v || *end != '\0' || x < 0 || x > std::numeric_limits<int>::max()) return -1;
  return static_cast<int>(x);
}

struct Flag {
  std::string_view name, arg;  // arg empty = a switch without a value
  std::function<void(const std::string &)> set;
};

// `host_given` records that --host was on the command line (the loopback default applies only without it);
// `allow_insecure` is --allow-insecure-bind, the bind guard's escape hatch below.
std::vector<Flag> flags(serve::Options &o, std::string &kv_pool, bool &host_given, bool &allow_insecure) {
  auto str = [](std::string &f) { return [&f](const std::string &v) { f = v; }; };
  auto i32 = [](int &f) { return [&f](const std::string &v) { f = std::atoi(v.c_str()); }; };
  auto i64 = [](auto &f) { return [&f](const std::string &v) { f = std::atoll(v.c_str()); }; };
  auto f64 = [](double &f) { return [&f](const std::string &v) { f = std::atof(v.c_str()); }; };
  auto on = [](bool &f) { return [&f](const std::string &v) { f = std::atoi(v.c_str()) != 0; }; };
  return {
      // what and where
      {"--model", "DIR", str(o.model_dir)},
      {"--chat-template", "auto|builtin|jinja|FILE", str(o.chat_template)},
      {"--host", "H", [&o, &host_given](const std::string &v) { o.host = v; host_given = true; }},
      {"--port", "P", i32(o.port)},
      {"--served-model-name", "S", str(o.served_name)},
      {"--stub", "", [&o](const std::string &) { o.stub = true; }},
      {"--plan", "", [&o](const std::string &) { o.plan = true; }},
      {"--report-launch", "", [&o](const std::string &) { o.report_launch = true; }},
      {"--stub-step-ms", "MS", f64(o.stub_step_ms)},
      {"--stub-tokens-per-step", "N", i32(o.stub_tokens_per_step)},
      // sequences, KV, cards
      {"--slots", "N", i32(o.slots)},
      {"--context", "N", i64(o.context)},
      {"--max-output-tokens", "N", [&o](const std::string &v) { o.max_output_tokens = parse_nonnegative_int(v.c_str()); }},
      {"--kv-pool-tokens", "auto|N", str(kv_pool)},
      {"--kv", "int8|bf16|int8-v4|int8-v4h|fp16|int4", str(o.kv)},
      {"--kv-split", "heads|tokens", str(o.kv_split)},
      {"--reserve", "GIB", f64(o.reserve_gib)},
      {"--tp", "1|2|3|4", i32(o.tp)},
      {"--card", "N", i32(o.card)},
      {"--emu-card", "off|b65|b60|b50", str(o.emu_card)},
      {"--launch-profile", "auto|b70|b65|b60|b50", str(o.launch_profile)},
      {"--wire", "bf16|fp32|int8", str(o.wire)},
      {"--prefill-wire", "auto|bf16|fp32", str(o.prefill_wire)},
      {"--decode-wire", "auto|bf16|fp32", str(o.decode_wire)},
      {"--decode-moe-wire", "auto|bf16|fp32", str(o.decode_moe_wire)},
      {"--rows32-from", "0|2..6", i32(o.rows32_from)},
      {"--yarn-tiers", "on|off", str(o.yarn_tiers)},
      {"--threads", "N", i32(o.threads)},
      {"--graphs", "0|1", on(o.graphs)},
      // prefill
      {"--prefill-chunk", "N", i32(o.prefill_chunk)},
      {"--prefill-stall-ms", "MS", f64(o.prefill_stall_ms)},
      {"--prefill-part-ms", "MS", f64(o.prefill_part_ms)},
      {"--prefill-merge", "1..16", i32(o.prefill_merge)},
      {"--prefill-burst-min", "N", i32(o.pf_burst_min)},
      {"--prefill-burst-ms", "MS", f64(o.pf_burst_ms)},
      {"--prefill-group-ms", "MS", f64(o.pf_group_ms)},
      {"--prefill-attn", "auto|exact|fast|int8|int8-fast|onednn", str(o.prefill_attn)},
      {"--prefill-w4", "exact|dequant|a8", str(o.prefill_w4)},
      {"--prefill-gemm", "onednn|onednn-all|esimd", str(o.prefill_gemm)},
      {"--attn-tail", "0|1|2", i32(o.attn_tail)},
      {"--prefill-short", "0..32", i32(o.prefill_short)},
      {"--prefill-gemm-rows", "128..4096", i32(o.prefill_gemm_rows)},
      {"--prefill-a8-keep", "SPEC", str(o.prefill_a8_keep)},
      {"--prefill-a8-body", "auto|slm|direct", str(o.prefill_a8_body)},
      {"--prefill-moe", "auto|w4a8|w4a16|w4a16-fast|w8a16", str(o.prefill_moe)},
      {"--prefill-dense", "w8a8|w8a8-row|w8a16", str(o.prefill_dense)},
      {"--prefill-cold-stage", "N", i32(o.prefill_cold_stage)},
      {"--prefill-fetch", "N", i32(o.prefill_fetch)},
      {"--prefill-graphs", "0|1", on(o.prefill_graphs)},
      {"--kv-lend", "on|off", str(o.kv_lend)},
      {"--kv-lend-keep", "N", i64(o.kv_lend_keep)},
      {"--kv-lend-park-s", "S", f64(o.kv_lend_park_s)},
      {"--kv-lend-pressure", "kv|lru|idle", str(o.kv_lend_pressure)},
      {"--kv-lend-grace-s", "S", f64(o.kv_lend_grace_s)},
      {"--expert-exchange", "on|off", str(o.expert_exchange)},
      // weights
      {"--lm-head", "auto|int8|int4|int4-rescore", str(o.lm_head)},
      {"--lm-head-tiles", "1..32", i32(o.lm_head_tiles)},
      {"--draft-head", "auto|int8|int4", str(o.draft_head)},
      {"--decode-moe", "auto|w4a8|w4a16|w8a16", str(o.decode_moe)},
      {"--gdn-w4", "int8|int4|int4-qkvz", str(o.gdn_w4)},
      {"--w4-tensors", "PAT,PAT", str(o.w4_tensors)},
      {"--w4-mse", "0|1", i32(o.w4_mse)},
      {"--w4-rot", "0|1", i32(o.w4_rot)},
      {"--w4-items", "512|1024", i32(o.w4_items)},
      {"--attn-select", "0|32..4096", i32(o.attn_select)},
      {"--select-heads", "auto|same", str(o.select_heads)},
      {"--prefill-select", "0|32..4096", i32(o.prefill_select)},
      {"--decode-attn", "auto|exact|fast|int8|int8-fast", str(o.decode_attn)},
      {"--decode-w4", "exact|a8", str(o.decode_w4)},
      // MoE placement
      {"--hot", "N", i64(o.hot)},
      {"--hot-rank", "FILE", str(o.hot_rank)},
      {"--moe-cpu", "off|auto|avx512|avx2", str(o.moe_cpu)},
      {"--moe-cpu-threads", "N", i32(o.moe_cpu_threads)},
      {"--moe-cpu-cores", "A,B", str(o.moe_cpu_cores)},
      {"--moe-cpu-pct", "P", i32(o.moe_cpu_pct)},
      {"--moe-cpu-min-rows", "N", i32(o.moe_cpu_min_rows)},
      {"--moe-cpu-min-cold", "N", i32(o.moe_cpu_min_cold)},
      {"--moe-cpu-timeout-ms", "MS", i32(o.moe_cpu_timeout_ms)},
      // drafters
      {"--mtp", "DIR", str(o.mtp)},
      {"--ple-dir", "DIR", str(o.ple_dir)},
      {"--mtp-depth", "N", i32(o.mtp_depth)},
      {"--drafter", "0|1", i32(o.drafter)},
      {"--draft-vocab", "K", i32(o.draft_vocab)},
      {"--drafter-model", "DIR", str(o.drafter_model)},
      {"--drafter-path", "DIR", str(o.drafter_model)},
      {"--drafter-depth", "N", i32(o.drafter_depth)},
      {"--drafter-defer", "N", i32(o.drafter_defer)},
      {"--drafter-cut", "P", f64(o.drafter_cut)},
      {"--drafter-adaptive-cut", "P", f64(o.drafter_adaptive_cut)},
      {"--drafter-sparse-reuse", "0|1", i32(o.drafter_sparse_reuse)},
      {"--dyn-cache", "0|1", i32(o.dyn_cache)},
      {"--drafter-tree", "N", i32(o.drafter_tree)},
      {"--drafter-tree-seqs", "N", i32(o.drafter_tree_seqs)},
      {"--drafter-tree-noise", "auto|on|off", str(o.drafter_tree_noise)},
      {"--step-rows", "0|8|16|32|64|128", i32(o.step_rows)},
      {"--seg-rows", "8|16", i32(o.seg_rows)},
      {"--draft-depths", "D1,D2,..", str(o.draft_depths)},
      {"--drafter-wide", "N", i32(o.drafter_wide)},
      {"--drafter-tree-wide", "N", i32(o.drafter_tree_wide)},
      {"--drafter-mtp-from", "N", i32(o.drafter_mtp_from)},
      {"--drafter-int4", "0|1", i32(o.drafter_int4)},
      {"--dory-loops", "1..4", i32(o.dory_loops)},
      {"--dory-kv-mode", "last_loop|per_loop", str(o.dory_kv_mode)},
      {"--dory-loop-draft", "0|1", i32(o.dory_loop_draft)},
      {"--q38-drafter-int4", "0|1", i32(o.q38_drafter_int4)},
      {"--drafter-feat-shift", "0|1", i32(o.drafter_feat_shift)},
      {"--drafter-feat-tap", "0|1", i32(o.drafter_feat_tap)},
      {"--moe-topk", "0|1..16", [&o](const std::string &v) {  // strict: a typo must not read as 0 (= the stock top-k) in an A/B
         char *end = nullptr;
         const long n = std::strtol(v.c_str(), &end, 10);
         o.moe_topk = (!v.empty() && end && *end == '\0' && n >= -1000 && n <= 1000) ? static_cast<int>(n) : -1;
       }},
      {"--moe-topk-norm", "none|token_alpha", str(o.moe_topk_norm)},
      {"--adaptive-depth", "0|1", i32(o.adaptive_depth)},
      {"--unequal-segments", "0|1", i32(o.unequal_segments)},
      {"--lookup", "0|2..8", i32(o.lookup)},
      {"--copy-lookup", "0|1", i32(o.copy_lookup)},
      {"--burst-edit", "0|1", i32(o.burst_edit)},
      {"--spec-mode", "exact|ze", str(o.spec_mode)},
      {"--qsa-model", "PATH", str(o.qsa_model)},
      {"--qsa-topk", "64..8192", i32(o.qsa_topk)},
      {"--selfspec-lora", "PATH", str(o.selfspec_lora)},
      {"--conf-rows", "0|1", i32(o.conf_rows)},
      // adapters
      {"--lora", "DIR", str(o.lora)},
      {"--engram-graft", "FILE", str(o.engram_graft)},
      {"--engram-tables", "DIR", str(o.engram_tables)},
      {"--engram-graft-alpha", "F", [&o](const std::string &v) {
         char *end = nullptr;
         errno = 0;
         const double x = std::strtod(v.c_str(), &end);
         o.engram_graft_alpha = (!v.empty() && errno == 0 && end != v.c_str() && *end == '\0' && std::isfinite(x)) ? x : -1.0;
       }},
      // prefix cache
      {"--prefix-cache", "0|1", i32(o.prefix_cache)},
      {"--prefix-cache-gib", "F", f64(o.prefix_cache_gib)},
      {"--prefix-mark-min", "N", i32(o.prefix_mark_min)},
      {"--prefix-live", "0|1", i32(o.prefix_live)},
      {"--pc-mark-last", "0|1", i32(o.pc_mark_last)},
      {"--pc-slot-reserve", "0|1", i32(o.pc_slot_reserve)},
      // Tier-2 KV spillover (off by default; XEN_KV_SPILL_DIR / XEN_KV_SPILL_GIB when the flags are not given)
      {"--kv-spill-dir", "DIR", str(o.kv_spill_dir)},
      {"--kv-spill-gib", "F", f64(o.kv_spill_gib)},
      {"--kv-spill-records", "N", i32(o.kv_spill_records)},
      {"--kv-spill-min-tokens", "N", i64(o.kv_spill_min_tokens)},
      // thinking budget (0 = off; XEN_THINKING_BUDGET when the flag is not given)
      {"--thinking-budget", "N", i32(o.thinking_budget)},
      {"--thinking-budget-table", "TABLE", str(o.thinking_budget_table)},
      {"--thinking-end-str", "STR", str(o.thinking_end_str)},
      // image input
      {"--vision", "0|1", i32(o.vision)},
      {"--vision-model", "DIR", str(o.vision_model)},
      {"--vision-bridge", "PATH", str(o.vision_bridge)},
      {"--vision-cpu", "0|1", i32(o.vision_cpu)},
      {"--vision-max-pixels", "N", i64(o.vision_max_pixels)},
      {"--vision-images", "N", i32(o.vision_images)},
      {"--media-urls", "0|1", i32(o.media_urls)},
      {"--media-domains", "LIST", str(o.media_domains)},
      {"--media-timeout", "S", f64(o.media_timeout_s)},
      {"--vision-ffmpeg", "PATH", str(o.vision_ffmpeg)},
      {"--video-max-pixels", "N", i64(o.video_max_pixels)},
      {"--video-fps", "F", f64(o.video_fps)},
      // sampling defaults
      {"--temperature", "X", str(o.temperature)},
      {"--top-p", "X", str(o.top_p)},
      {"--top-k", "N", str(o.top_k)},
      {"--min-p", "X", str(o.min_p)},
      {"--presence-penalty", "X", str(o.presence_penalty)},
      {"--repetition-penalty", "X", str(o.repetition_penalty)},
      {"--effort-raise", "0|1", i32(o.effort_raise)},
      {"--preset-default", "off|fast", str(o.preset_default)},
      {"--default-thinking", "on|off|low|high|xhigh", str(o.default_thinking)},
      {"--repetition-detection", "SPEC", str(o.repetition_detection)},
      {"--markup-guard", "0|1", [&](const std::string &v) { o.markup_guard = v == "1" ? 1 : v == "0" ? 0 : -2; }},
      // serving loop
      {"--warmup", "0|1", on(o.warmup)},
      {"--release-weight-page-cache", "0|1", i32(o.release_weight_page_cache)},
      {"--sample-threads", "N", i32(o.sample_threads)},
      {"--max-queue", "N", i32(o.max_queue)},
      {"--max-body-bytes", "N", i64(o.max_body_bytes)},
      {"--wsl", "auto|on|off", str(o.wsl)},
      {"--wsl-keepalive-s", "S", i32(o.wsl_keepalive_s)},
      {"--queue-policy", "fifo|sjf", str(o.queue_policy)},
      {"--queue-aging", "S", f64(o.queue_aging_s)},
      {"--queue-timeout", "S", f64(o.queue_timeout_s)},
      {"--idle-timeout", "S", i32(o.idle_timeout_s)},
      {"--sse-keepalive-ms", "MS", i32(o.sse_keepalive_ms)},
      {"--cors-origin", "O", str(o.cors_origin)},
      {"--api-key-file", "FILE", str(o.api_key_file)},
      {"--allow-insecure-bind", "", [&allow_insecure](const std::string &) { allow_insecure = true; }},
      {"--model-alias", "A,B", str(o.model_alias)},
      {"--log-interval", "S", f64(o.log_interval_s)},
  };
}

bool one_of(const std::string &v, std::initializer_list<std::string_view> set) {
  for (const auto s : set)
    if (v == s) return true;
  return false;
}

// Four parts of 0..255 separated by dots, or not ("127.0.0.1" yes; "1.2.3", "127.0.0.256", "1.2.3.4.5" no).
bool valid_ipv4(const std::string &s) {
  int parts = 0;
  size_t pos = 0;
  while (true) {
    const size_t dot = s.find('.', pos);
    const std::string part = s.substr(pos, dot == std::string::npos ? std::string::npos : dot - pos);
    if (part.empty() || part.size() > 3) return false;
    for (const char c : part)
      if (c < '0' || c > '9') return false;
    if (std::atoi(part.c_str()) > 255) return false;
    if (++parts > 4) return false;
    if (dot == std::string::npos) break;
    pos = dot + 1;
  }
  return parts == 4;
}

bool eq_ignore_case(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i]))) return false;
  return true;
}

// Loopback: the only addresses no other machine can reach this server on - 127.0.0.0/8, ::1 and the name
// "localhost". Everything else (0.0.0.0, this machine's LAN address, a host name, an IPv6 global or unique-local
// address, and the empty host, which getaddrinfo reads as every interface) is reachable from outside, so it needs a
// key. An unusual spelling of ::1 ("0:0:0:0:0:0:0:1") counts as not loopback and is refused: the safe direction.
bool host_is_loopback(const std::string &h) {
  if (eq_ignore_case(h, "localhost")) return true;
  if (h == "::1") return true;
  return h.rfind("127.", 0) == 0 && valid_ipv4(h);
}

// Issue #9 (B-Line): the engine bound 0.0.0.0 and started with no API key unless --api-key-file was given, so
// running start-server.sh directly on a shared machine left an open inference endpoint on every network. The default
// bind is loopback now, and a non-loopback bind without a key is refused unless the operator asks for it. The
// message names the host and the three ways out; it never carries a key.
int refuse_insecure_bind(const std::string &host) {
  std::fprintf(stderr,
               "server: refusing to bind %s: it is not loopback and no --api-key-file is set, so the API would be open "
               "to every machine that can reach it\n",
               host.c_str());
  std::fprintf(stderr,
               "      bind 127.0.0.1 (the default: this machine only), name --api-key-file FILE, or accept it "
               "explicitly with --allow-insecure-bind (XEN_ALLOW_INSECURE_BIND=1)\n");
  return 2;
}

// The checks every backend relies on; arch-specific limits are the backends' (serve:OptionError).
int validate(const serve::Options &o) {
  auto bad = [](const char *msg) {
    std::fprintf(stderr, "%s\n", msg);
    return 2;
  };
  if (o.model_dir.empty()) return bad("--model DIR is required (the tokenizer and chat format come from it, also with --stub)");
  if (o.host.empty())
    return bad("--host takes an address (127.0.0.1 is the default: this machine only; 0.0.0.0 or this machine's own address opens the API to the network, and then --api-key-file is required)");
  if (o.host.find_first_not_of("0123456789.") == std::string::npos && !valid_ipv4(o.host))
    return bad(("--host: " + o.host + " is not an IPv4 address (four parts of 0..255); give an address or a host name getaddrinfo resolves").c_str());
  if (o.max_output_tokens < 0)
    return bad("--max-output-tokens / XEN_MAX_OUTPUT_TOKENS takes a nonnegative integer (0 = off)");
  const bool int8_attn = o.prefill_attn.rfind("int8", 0) == 0;
  if (o.slots < 1 || o.slots > 64 || !one_of(o.kv, {"int8", "bf16", "fp16", "int8-v4", "int8-v4h", "int4", "int4-swa8"}) || !one_of(o.wire, {"bf16", "fp32", "int8"}) || !one_of(o.prefill_wire, {"auto", "bf16", "fp32"}) || !one_of(o.decode_wire, {"auto", "bf16", "fp32"}) || !one_of(o.decode_moe_wire, {"auto", "bf16", "fp32"}) || !one_of(o.yarn_tiers, {"on", "off"}) || (o.w4_items != 512 && o.w4_items != 1024) ||
      !one_of(o.prefill_attn, {"auto", "exact", "fast", "int8", "int8-fast", "onednn"}) || (int8_attn && o.kv == "bf16") || !one_of(o.prefill_w4, {"exact", "dequant", "a8"}) || !one_of(o.prefill_gemm, {"onednn", "onednn-all", "esimd"}) || !one_of(o.prefill_a8_body, {"auto", "slm", "direct"}) ||
      !one_of(o.lm_head, {"auto", "int8", "int4", "int4-rescore"}) || o.lm_head_tiles < 1 || o.lm_head_tiles > 32 || !one_of(o.draft_head, {"auto", "int8", "int4"}) ||
      o.prefill_chunk < 0 || o.prefill_chunk % 4 || o.draft_vocab < 0 || o.draft_vocab % 32 || !one_of(o.prefill_moe, {"auto", "w4a8", "w4a16", "w4a16-fast", "w8a16"}) ||
      !one_of(o.prefill_dense, {"w8a8", "w8a8-row", "w8a16"}) || !one_of(o.decode_moe, {"w4a8", "w4a16", "w8a16", "auto"}) || !one_of(o.gdn_w4, {"int8", "int4", "int4-qkvz"}) ||
      !one_of(o.kv_lend, {"on", "off"}) || o.kv_lend_keep < 0 || o.kv_lend_park_s < 0 || o.kv_lend_grace_s < 0 ||
      !one_of(o.kv_lend_pressure, {"kv", "lru", "idle"}) || !one_of(o.kv_split, {"heads", "tokens"}) ||
      !one_of(o.expert_exchange, {"on", "off"}))
    return bad("--kv-split heads|tokens, --kv-lend on|off, --kv-lend-keep N >= 0, --kv-lend-park-s / --kv-lend-grace-s S >= 0, --kv-lend-pressure kv|lru|idle, --expert-exchange on|off, --slots takes 1..16 (qwen38 on four cards 1..64, on one or two cards up to 32 with XEN_SLOTS_WIDE=1 and --step-rows 32; llama / flint 1..8), --kv int8|bf16|int8-v4|int8-v4h (int8-v4: qwen38 and the dense 27B; int8-v4h, its V rotated: the dense 27B), --wire bf16|fp32|int8, --prefill-wire auto|bf16|fp32, --decode-wire auto|bf16|fp32, --decode-moe-wire auto|bf16|fp32, --w4-items 512|1024, --prefill-attn auto|exact|fast|int8|int8-fast|onednn (int8* need --kv int8 | int8-v4), --prefill-w4 exact|dequant|a8, --prefill-gemm onednn|onednn-all|esimd, --prefill-a8-body auto|slm|direct, --lm-head auto|int8|int4|int4-rescore, --lm-head-tiles 1..32, --draft-head auto|int8|int4, --prefill-chunk a multiple of 4 (0 = the arch's), --prefill-moe auto|w4a8|w4a16|w4a16-fast|w8a16, --decode-moe auto|w4a8|w4a16|w8a16, --prefill-dense w8a8|w8a8-row|w8a16, --gdn-w4 int8|int4|int4-qkvz, --draft-vocab a multiple of 32");
  if (o.drafter_defer < 0 || (o.drafter_defer > 0 && o.drafter_defer < 8) || o.drafter_defer > 512 || !(o.drafter_cut >= 0 && o.drafter_cut < 1) ||
      o.drafter_mtp_from < 0 || o.drafter_mtp_from > 64 || o.drafter_tree < 0 || o.drafter_tree > 7 ||
      o.drafter_tree_seqs < 1 || o.drafter_tree_seqs > 8 || o.drafter_wide < 0 || o.drafter_wide > 15 || o.drafter_tree_wide < 1 || o.drafter_tree_wide > 31)
    return bad("--drafter-defer takes 0 or 8..512 rows, --drafter-cut a probability in [0, 1), --drafter-mtp-from 0..64 sequences, --drafter-tree 0..7 nodes, --drafter-tree-seqs 1..8 sequences, --drafter-wide 0..15 accepted drafts, --drafter-tree-wide 1..31 nodes");
  if (!o.engram_graft.empty() && o.engram_tables.empty())
    return bad("--engram-graft FILE requires --engram-tables DIR (path to Layer-1 engram-L1.json / engram.json)");
  if (o.engram_graft.empty() && !o.engram_tables.empty()) {
    // Allow standalone --engram-tables DIR for native Engram architectures (e.g. Hy4.1-flash Engram-FP8).
    std::error_code ec;
    const std::filesystem::path ep(o.engram_tables);
    const bool native_engram = std::filesystem::is_regular_file(ep / "engram_meta.json", ec) ||
                               std::filesystem::is_regular_file(ep / "engram_L1.bin", ec);
    if (!native_engram)
      return bad("--engram-tables DIR requires --engram-graft FILE (clean-room bline-engram-graft-v1 .safetensors)");
  }
  if (!std::isfinite(o.engram_graft_alpha) || o.engram_graft_alpha < 0.0)
    return bad("--engram-graft-alpha takes a finite value >= 0.0 (0.0 = bit-exact bypass, 1.0 = default)");
  if (o.drafter_depth < 0 || o.drafter_depth > 15) return bad("--drafter-depth takes 0..15");
  if (o.drafter_int4 != 0 && o.drafter_int4 != 1) return bad("--drafter-int4 takes 0 or 1");
  if (!std::isfinite(o.drafter_adaptive_cut) || o.drafter_adaptive_cut < 0.0 || o.drafter_adaptive_cut >= 1.0)
    return bad("--drafter-adaptive-cut takes a probability in [0, 1)");
  if (o.release_weight_page_cache != 0 && o.release_weight_page_cache != 1)
    return bad("--release-weight-page-cache takes 0 or 1");
  if (o.drafter_sparse_reuse != 0 && o.drafter_sparse_reuse != 1)
    return bad("--drafter-sparse-reuse takes 0 or 1");
  if (o.dyn_cache != -1 && o.dyn_cache != 0 && o.dyn_cache != 1)
    return bad("--dyn-cache takes 0 or 1");
  if (o.dory_loops != 0 && (o.dory_loops < 1 || o.dory_loops > 4)) return bad("--dory-loops takes 1..4");
  if (!o.dory_kv_mode.empty() && o.dory_kv_mode != "last_loop" && o.dory_kv_mode != "per_loop") return bad("--dory-kv-mode takes last_loop or per_loop");
  if (o.dory_loop_draft != -1 && o.dory_loop_draft != 0 && o.dory_loop_draft != 1) return bad("--dory-loop-draft takes 0 or 1");
  if (o.q38_drafter_int4 != 0 && o.q38_drafter_int4 != 1) return bad("--q38-drafter-int4 takes 0 or 1");
  if (o.drafter_feat_shift != 0 && o.drafter_feat_shift != 1) return bad("--drafter-feat-shift takes 0 or 1");
  if (o.drafter_feat_tap != 0 && o.drafter_feat_tap != 1) return bad("--drafter-feat-tap takes 0 or 1");
  if (o.moe_topk < 0 || o.moe_topk > kernels::kMoeTopkLanes)
    return bad("--moe-topk / XEN_MOE_TOPK takes 0 (the checkpoint's) or 1..16 routed experts per token");
  if (kernels::moe_topk_norm_parse(o.moe_topk_norm) < 0) return bad("--moe-topk-norm / XEN_MOE_TOPK_NORM takes none or token_alpha");
  if (kernels::moe_topk_norm_parse(o.moe_topk_norm) != 0 && o.moe_topk == 0)
    return bad("--moe-topk-norm token_alpha rescales a changed expert count: give --moe-topk N too");
  if (o.w4_mse != 0 && o.w4_mse != 1) return bad("--w4-mse takes 0 or 1");
  if (o.w4_rot != 0 && o.w4_rot != 1) return bad("--w4-rot takes 0 or 1");
  if (o.rows32_from != 0 && (o.rows32_from < 2 || o.rows32_from > 6)) return bad("--rows32-from takes 0 (the default, 6) or 2..6");
  if (o.w4_rot != 0 && o.w4_tensors.empty()) return bad("--w4-rot 1 rotates the --w4-tensors matrices: name them (e.g. linear_attn.in_proj_qkv)");
  if (!one_of(o.drafter_tree_noise, {"auto", "on", "off"})) return bad("--drafter-tree-noise takes auto, on or off");
  {  // Step rows
    std::vector<int> dd;
    // 0 = the model's default (qwen35 32; qwen38 16, 64 on four cards); the checks below take qwen35's 32 (qwen38 reads no
    // seg rows or draft depths)
    const int step = o.step_rows_or(32);
    // 64 / 128 (qwen38 on four cards: the model refuses them elsewhere)
    if ((o.step_rows != 0 && o.step_rows != 8 && o.step_rows != 16 && o.step_rows != 32 && o.step_rows != 64 && o.step_rows != 128) ||
        (o.seg_rows != 8 && o.seg_rows != 16) || o.seg_rows > step)
      return bad("--step-rows takes 0 (the model's default), 8, 16, 32, 64 or 128, --seg-rows 8 or 16 (--seg-rows <= --step-rows)");
    if (o.step_rows == 8 && o.slots > 8) return bad("--step-rows 8 holds at most 8 sequences a step: --slots 1..8");
    if (!serve::parse_draft_depths(o.draft_depths, dd)) return bad("--draft-depths takes up to 16 comma-separated drafts per sequence, each 0..15 (\"15,7,4,3\")");
    for (size_t i = 0; i < dd.size(); ++i) {
      if (dd[i] > o.seg_rows - 1) return bad(("--draft-depths: " + std::to_string(dd[i]) + " drafts need --seg-rows 16 (8-row segments: at most 7)").c_str());
      if (static_cast<int>(i + 1) * (dd[i] + 1) > step)
        return bad(("--draft-depths: " + std::to_string(i + 1) + " sequences x " + std::to_string(dd[i] + 1) + " rows exceed --step-rows " + std::to_string(step)).c_str());
    }
  }
  if ((o.tp != 1 && o.tp != 2 && o.tp != 3 && o.tp != 4 && o.tp != 6 && o.tp != 8 && o.tp != 12) || o.card < 0 || (o.tp != 1 && o.card != 0))
    return bad("--tp takes 1, 2, 3, 4, 6, 8 or 12 (3: hy41; 4: qwen38/hy41/ling33; 6/8/12: ling33), --card a device index (TP1 only)");
  if (!util::emu_card_valid(o.emu_card) || o.emu_card == "b70")
    return bad(("--emu-card " + o.emu_card + ": takes off, b65, b60 or b50 (a card smaller than the B70 to run as)").c_str());
  if (!rt::launch_profile_valid(o.launch_profile))
    return bad(("--launch-profile " + o.launch_profile + ": takes auto, b70, b65, b60 or b50 (the card whose launch shapes to run)").c_str());
  if (o.attn_select != 0 && (o.attn_select < 32 || o.attn_select > 4096)) return bad("--attn-select takes 0 (dense) or 32..4096 pages");
  if (!one_of(o.decode_attn, {"auto", "exact", "fast", "int8", "int8-fast"}) || (o.decode_attn.rfind("int8", 0) == 0 && o.kv == "bf16"))
    return bad("--decode-attn takes auto|exact|fast|int8|int8-fast (int8* need --kv int8 | int8-v4)");
  if (o.prefill_select != 0 && (o.prefill_select < 32 || o.prefill_select > 4096)) return bad("--prefill-select takes 0 (dense) or 32..4096 pages");
  if (!(o.pf_group_ms >= 0)) return bad("--prefill-group-ms takes a time >= 0 (ms, 0 = off)");
  if (o.pf_burst_min < 0 || !(o.pf_burst_ms >= 0))
    return bad("--prefill-burst-min takes a waiting-prompt count >= 0 (0 = off), --prefill-burst-ms a time >= 0 (ms)");
  if (o.prefill_merge < 1 || o.prefill_merge > 16) return bad("--prefill-merge takes 1 (a call per prompt) to 16 prompts per call");
  if (!one_of(o.select_heads, {"same", "auto"})) return bad("--select-heads takes auto (each sequence measures its heads' page counts) or same (N pages for every head)");
  if (o.attn_select != 0 && !one_of(o.decode_attn, {"auto", "exact", "int8-fast"}))
    return bad("--attn-select runs with --decode-attn auto, exact or int8-fast (fast and int8 run on dense attention only)");
  if (!one_of(o.decode_w4, {"exact", "a8"})) return bad("--decode-w4 takes exact|a8");
  if (!one_of(o.moe_cpu, {"off", "auto", "avx512", "avx2"}) || o.moe_cpu_threads < 1 || o.moe_cpu_threads > 64 || o.moe_cpu_pct < 0 || o.moe_cpu_pct > 100 ||
      o.moe_cpu_min_rows < 1 || o.moe_cpu_min_rows > 8 || o.moe_cpu_min_cold < 1 || o.moe_cpu_timeout_ms < 1)
    return bad("--moe-cpu takes off|auto|avx512|avx2, --moe-cpu-threads 1..64, --moe-cpu-pct 0..100, --moe-cpu-min-rows 1..8, --moe-cpu-min-cold >= 1, --moe-cpu-timeout-ms >= 1");
  if (o.adaptive_depth != 0 && o.adaptive_depth != 1) return bad("--adaptive-depth takes 0 or 1");
  if (o.unequal_segments != 0 && o.unequal_segments != 1) return bad("--unequal-segments takes 0 or 1");
  if (o.lookup != 0 && (o.lookup < 2 || o.lookup > 8)) return bad("--lookup takes 0 (off) or a match length 2..8");
  if (o.copy_lookup != 0 && o.copy_lookup != 1) return bad("--copy-lookup takes 0 or 1");
  if (o.burst_edit != 0 && o.burst_edit != 1) return bad("--burst-edit takes 0 or 1");
  if (o.spec_mode != "exact" && o.spec_mode != "ze") return bad("--spec-mode takes exact or ze");
  if (o.qsa_topk < 64 || o.qsa_topk > 8192) return bad("--qsa-topk takes 64..8192");
  if (o.conf_rows != 0 && o.conf_rows != 1) return bad("--conf-rows takes 0 or 1");
  if (o.prefill_short < 0 || o.prefill_short > 32) return bad("--prefill-short takes 0 (off) .. 32 rows");
  if (o.prefill_gemm_rows < 128 || o.prefill_gemm_rows > 4096) return bad("--prefill-gemm-rows takes 128 .. 4096 rows per call");
  if (o.prefill_fetch < 0 || o.prefill_fetch > 512) return bad("--prefill-fetch takes 0 (off) .. 512 expert blobs per layer");
  if (o.hot < 0) return bad("--hot takes 0 (auto) or a positive expert count (the routed experts in VRAM over all layers)");
  if (o.attn_tail < 0 || o.attn_tail > 2 || (o.prefix_cache != 0 && o.prefix_cache != 1) || (o.prefix_live != 0 && o.prefix_live != 1) || !(o.prefix_cache_gib >= 0) || o.prefix_mark_min < 0 ||
      (o.pc_mark_last != 0 && o.pc_mark_last != 1) || (o.pc_slot_reserve != 0 && o.pc_slot_reserve != 1))
    return bad("--attn-tail takes 0, 1 or 2, --prefix-cache, --prefix-live, --pc-mark-last and --pc-slot-reserve take 0 or 1, --prefix-cache-gib a size >= 0, --prefix-mark-min a token count >= 0");
  if (!(o.kv_spill_gib >= 0) || o.kv_spill_records < 0 || o.kv_spill_min_tokens < 0)
    return bad("--kv-spill-gib takes a size >= 0 GiB (0 = uncapped), --kv-spill-records a record count >= 0 (0 = no bound), --kv-spill-min-tokens a token count >= 0");
  if (!o.thinking_budget_table.empty()) {
    xenithium::server::ThinkingTable tt;
    std::string terr;
    if (!xenithium::server::parse_thinking_table(o.thinking_budget_table, tt, terr)) return bad(("--thinking-budget-table: " + terr).c_str());
  }
  if (o.thinking_budget < 0)
    return bad("--thinking-budget takes a reasoning-token count >= 0 (0 = off: no request's reasoning block is touched)");
  if (o.effort_raise != 0 && o.effort_raise != 1) return bad("--effort-raise takes 0 or 1 (XEN_EFFORT_RAISE the same)");
  if (!o.default_thinking.empty() && !one_of(o.default_thinking, {"on", "off", "low", "high", "xhigh"}))
    return bad("--default-thinking takes on, off, low, high or xhigh (XEN_DEFAULT_THINKING the same)");
  {
    bool pf = false;
    std::string perr;
    if (!xenithium::server::parse_preset_default(o.preset_default, pf, perr)) return bad(("--preset-default / XEN_PRESET_DEFAULT: " + perr).c_str());
  }
  if (!o.repetition_detection.empty()) {  // c171
    xenithium::server::RepetitionSpec rs;
    std::string rerr;
    if (!xenithium::server::parse_repetition_spec(o.repetition_detection, rs, rerr)) return bad(("--repetition-detection: " + rerr).c_str());
  }
  if (o.markup_guard != 0 && o.markup_guard != 1) return bad("--markup-guard takes 0 or 1 (XEN_MARKUP_GUARD the same)");  // q38-sec
  if (o.max_body_bytes == 0 || o.max_body_bytes < -1)
    return bad("--max-body-bytes takes -1 (no limit) or a positive byte count (XEN_MAX_BODY_BYTES the same)");
  if ((o.vision != 0 && o.vision != 1) || (o.vision_cpu != 0 && o.vision_cpu != 1) || o.vision_max_pixels < 65536 || o.vision_max_pixels > 16777216 || o.vision_images < 1 || o.vision_images > 256)
    return bad("--vision / --vision-cpu take 0 or 1, --vision-max-pixels 65,536..16,777,216 pixels, --vision-images 1..256");
  if ((o.media_urls != 0 && o.media_urls != 1) || !(o.media_timeout_s > 0 && o.media_timeout_s <= 600))
    return bad("--media-urls takes 0 or 1, --media-timeout 0 < S <= 600 seconds");
  if (o.video_max_pixels < 65536 || o.video_max_pixels > 268435456 || !(o.video_fps > 0 && o.video_fps <= 30))
    return bad("--video-max-pixels takes 65,536..268,435,456 pixels, --video-fps 0 < F <= 30");
  if (o.sample_threads < 1 || o.sample_threads > 256)
    return bad("--sample-threads takes 1..256 threads");
  if (!util::wsl_setting_valid(o.wsl)) return bad("--wsl takes auto, on (1) or off (0) (XEN_WSL the same)");
  if (o.wsl_keepalive_s < -1 || o.wsl_keepalive_s > 3600)
    return bad("--wsl-keepalive-s takes 0 (off) or 1..3600 seconds (XEN_WSL_KEEPALIVE_S the same)");
  return -1;
}

}  // namespace

int parse(int argc, char **argv, serve::Options &o) {
  std::string kv_pool = "auto";
  bool body_given = false;  // --max-body-bytes on the command line wins over XEN_MAX_BODY_BYTES
  bool host_given = false, allow_insecure = false;
  const auto table = flags(o, kv_pool, host_given, allow_insecure);
  std::set<std::string_view> seen;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("xenithium-server --model DIR [options]   (every setting: docs/server-env.md)\n");
      for (const auto &f : table) std::printf("  %.*s %.*s\n", static_cast<int>(f.name.size()), f.name.data(), static_cast<int>(f.arg.size()), f.arg.data());
      return 0;
    }
    const Flag *hit = nullptr;
    for (const auto &f : table)
      if (f.name == a) hit = &f;
    if (!hit) {
      std::fprintf(stderr, "unknown option %s (xenithium-server --help; docs/server-env.md)\n", a.c_str());
      return 2;
    }
    seen.insert(hit->name);
    if (hit->arg.empty()) {
      hit->set("");
      continue;
    }
    if (i + 1 >= argc) {
      std::fprintf(stderr, "%s needs a value\n", a.c_str());
      return 2;
    }
    hit->set(argv[++i]);
    if (hit->name == "--max-body-bytes") body_given = true;
  }
  // The engine's own default bind is loopback (issue #9): with no --host the server listens on 127.0.0.1 only, so a
  // bare start-server.sh run is not open to the network. --host on the command line wins; an empty --host is refused
  // by validate() below.
  if (!host_given) o.host = "127.0.0.1";
  if (kv_pool != "auto") {
    char *end = nullptr;
    o.kv_pool_tokens = std::strtoll(kv_pool.c_str(), &end, 10);
    if (kv_pool.empty() || *end || o.kv_pool_tokens < 0) {
      std::fprintf(stderr, "--kv-pool-tokens takes auto or a token count\n");
      return 2;
    }
    if (o.kv_pool_tokens == 0) {  // the fixed per-slot layout (every slot owning --context tokens) is gone from the server
      std::fprintf(stderr, "--kv-pool-tokens 0 (a fixed context per slot) was removed: the slots share one KV pool; pass auto or a token count\n");
      return 2;
    }
  }
  const auto given = [&](std::string_view name) { return seen.count(name) != 0; };
  if (!given("--max-output-tokens"))
    if (const char *v = std::getenv("XEN_MAX_OUTPUT_TOKENS"); v && *v) o.max_output_tokens = parse_nonnegative_int(v);
  const auto parse_env_double = [](const char *v) -> double {
    char *end = nullptr;
    errno = 0;
    const double x = std::strtod(v, &end);
    if (errno != 0 || end == v || *end != '\0' || !std::isfinite(x) || x < 0.0) return -1.0;
    return x;
  };
  // The environment names the Tier-2 spill settings when the flags were not given (a unit file or container env that
  // carries the directory for every launch); --kv-spill-dir / --kv-spill-gib on the command line win over it.
  if (!given("--kv-spill-dir") && o.kv_spill_dir.empty())
    if (const char *v = util::env_value("XEN_KV_SPILL_DIR")) o.kv_spill_dir = v;
  if (!given("--kv-spill-gib") && o.kv_spill_gib == 0)
    if (const char *v = util::env_value("XEN_KV_SPILL_GIB")) o.kv_spill_gib = parse_env_double(v);
  // Burst admission (XEN_PREFILL_BURST_MIN) the same way; --prefill-burst-min wins.
  if (!given("--prefill-burst-min") && o.pf_burst_min == 0)
    if (const char *v = util::env_value("XEN_PREFILL_BURST_MIN")) o.pf_burst_min = parse_nonnegative_int(v);
  // The same for the thinking budget (a launcher that sets it for every model on the host); --thinking-budget wins.
  if (!given("--thinking-budget") && o.thinking_budget == 0)
    if (const char *v = util::env_value("XEN_THINKING_BUDGET")) o.thinking_budget = parse_nonnegative_int(v);
  if (!given("--thinking-budget-table") && o.thinking_budget_table.empty())
    if (const char *v = util::env_value("XEN_THINKING_BUDGET_TABLE")) o.thinking_budget_table = v;
  // c171: the repetition stop the same way; --repetition-detection wins (also an explicit "off")
  if (!given("--repetition-detection") && o.repetition_detection.empty())
    if (const char *v = util::env_value("XEN_REPETITION_DETECTION")) o.repetition_detection = v;
  // q38-tap: the DFlash feature tap / shift the same way, so a staged build's knobs.env (XEN_* only) can carry them;
  // --drafter-feat-tap / --drafter-feat-shift on the command line win (also an explicit 0). Anything but 0 / 1 is refused.
  {
    const auto bit = [](const char *v) { return std::string_view(v) == "1" ? 1 : std::string_view(v) == "0" ? 0 : -1; };
    o.drafter_feat_tap_explicit = given("--drafter-feat-tap");
    if (!given("--drafter-feat-tap"))
      if (const char *v = std::getenv("XEN_DRAFTER_FEAT_TAP"); v && v[0] != '\0') {
        const int b = bit(v);
        o.drafter_feat_tap = b;
        if (b >= 0) o.drafter_feat_tap_explicit = true;
      }
    if (!given("--drafter-feat-shift"))
      if (const char *v = util::env_value("XEN_DRAFTER_FEAT_SHIFT")) o.drafter_feat_shift = bit(v);
    // Opt-in test-time MoE top-k the same way (flags win, also an explicit 0 / none). A non-integer is refused by validate().
    if (!given("--moe-topk"))
      if (const char *v = std::getenv("XEN_MOE_TOPK"); v && v[0] != '\0') o.moe_topk = parse_nonnegative_int(v);
    if (!given("--moe-topk-norm"))
      if (const char *v = std::getenv("XEN_MOE_TOPK_NORM"); v && v[0] != '\0') o.moe_topk_norm = v;
    // XEN_STEP_ROWS when --step-rows was not passed on the command line (CLI wins, including --step-rows 0).
    // Raw getenv so "0" stays valid and non-integers / out-of-set values are refused cleanly by validate().
    if (!given("--step-rows")) {
      if (const char *v = std::getenv("XEN_STEP_ROWS"); v && v[0] != '\0') {
        char *end = nullptr;
        const long n = (v[0] >= '0' && v[0] <= '9') ? std::strtol(v, &end, 10) : -1;
        o.step_rows = (end != v && end && *end == '\0' && n >= 0 && n <= 1024) ? static_cast<int>(n) : -1;
      }
    }
    // q38-sec: the markup guard the same way (on unless --markup-guard 0 or XEN_MARKUP_GUARD=0; unset or empty = on).
    // Raw getenv: env_value() reads "0" as unset, and "0" is this switch's off.
    if (!given("--markup-guard")) {
      const char *v = std::getenv("XEN_MARKUP_GUARD");
      o.markup_guard = v == nullptr || v[0] == '\0' ? 1 : bit(v);
    }
    // q38-q4 (B1): allow direct xenithium-server launches (e.g. knobs.env) to pass these knobs via env when the CLI
    // flag is omitted; an explicit CLI flag always wins. Raw getenv so explicit "0" overrides non-zero defaults.
    o.kv_explicit = given("--kv");
    o.reserve_explicit = given("--reserve");
    o.drafter_cut_explicit = given("--drafter-cut");
    o.draft_vocab_explicit = given("--draft-vocab");
    o.drafter_tree_explicit = given("--drafter-tree");
    o.drafter_tree_wide_explicit = given("--drafter-tree-wide");
    o.drafter_wide_explicit = given("--drafter-wide");
    if (!given("--drafter-cut"))
      if (const char *v = std::getenv("XEN_DRAFTER_CUT"); v && v[0] != '\0') {
        char *end = nullptr;
        errno = 0;
        const double x = std::strtod(v, &end);
        o.drafter_cut = (errno == 0 && end != v && *end == '\0' && std::isfinite(x)) ? x : -1.0;
        o.drafter_cut_explicit = true;
      }
    if (!given("--drafter-adaptive-cut"))
      if (const char *v = std::getenv("XEN_DRAFTER_ADAPTIVE_CUT"); v && v[0] != '\0') {
        char *end = nullptr;
        errno = 0;
        const double x = std::strtod(v, &end);
        o.drafter_adaptive_cut = (errno == 0 && end != v && *end == '\0' && std::isfinite(x)) ? x : -1.0;
      }
    if (!given("--release-weight-page-cache"))
      if (const char *v = std::getenv("XEN_RELEASE_WEIGHT_PAGE_CACHE"); v && v[0] != '\0') {
        char *end = nullptr;
        errno = 0;
        const long x = std::strtol(v, &end, 10);
        o.release_weight_page_cache = (errno == 0 && end != v && *end == '\0' && (x == 0 || x == 1)) ? static_cast<int>(x) : -1;
      }
    if (!given("--drafter-sparse-reuse"))
      if (const char *v = std::getenv("XEN_HY41_SPARSE_VERIFY_REUSE"); v && v[0] != '\0') {
        char *end = nullptr;
        errno = 0;
        const long x = std::strtol(v, &end, 10);
        o.drafter_sparse_reuse = (errno == 0 && end != v && *end == '\0' && (x == 0 || x == 1)) ? static_cast<int>(x) : -1;
      }
    if (!given("--dyn-cache"))
      if (const char *v = std::getenv("XEN_HY41_DYN_CACHE"); v && v[0] != '\0') {
        char *end = nullptr;
        errno = 0;
        const long x = std::strtol(v, &end, 10);
        o.dyn_cache = (errno == 0 && end != v && *end == '\0' && (x == 0 || x == 1)) ? static_cast<int>(x) : -2;
      }
    if (!given("--sample-threads"))
      if (const char *v = std::getenv("XEN_SAMPLE_THREADS"); v && v[0] != '\0') {
        char *end = nullptr;
        errno = 0;
        const long long x = std::strtoll(v, &end, 10);
        o.sample_threads = (errno == 0 && end != v && *end == '\0' && x >= 1 && x <= 256) ? static_cast<int>(x) : -1;
      }
    if (!given("--kv-split"))
      if (const char *v = std::getenv("XEN_KV_SPLIT"); v && v[0] != '\0') o.kv_split = v;
    if (!given("--decode-wire"))
      if (const char *v = std::getenv("XEN_DECODE_WIRE"); v && v[0] != '\0') o.decode_wire = v;
    if (!given("--decode-moe-wire"))
      if (const char *v = std::getenv("XEN_DECODE_MOE_WIRE"); v && v[0] != '\0') o.decode_moe_wire = v;
    if (!given("--q38-drafter-int4"))
      if (const char *v = std::getenv("XEN_Q38_DRAFTER_INT4"); v && v[0] != '\0') o.q38_drafter_int4 = bit(v);
    if (!given("--copy-lookup"))
      if (const char *v = std::getenv("XEN_MUSE_COPY_LOOKUP"); v && v[0] != '\0') o.copy_lookup = bit(v);
    if (!given("--burst-edit"))
      if (const char *v = std::getenv("XEN_BURST_EDIT"); v && v[0] != '\0') o.burst_edit = bit(v);
    if (!given("--spec-mode"))
      if (const char *v = std::getenv("XEN_SPEC_MODE"); v && v[0] != '\0') o.spec_mode = v;
    if (!given("--qsa-model")) {
      if (const char *v = std::getenv("XEN_QSA_MODEL"); v && v[0] != '\0') o.qsa_model = v;
      else if (const char *v = std::getenv("XEN_MUSE_QSA_MODEL"); v && v[0] != '\0') o.qsa_model = v;
    }
    if (!given("--selfspec-lora"))
      if (const char *v = std::getenv("XEN_SELFSPEC_LORA"); v && v[0] != '\0') o.selfspec_lora = v;
    if (!given("--qsa-topk"))
      if (const char *v = std::getenv("XEN_MUSE_QSA_TOPK"); v && v[0] != '\0') o.qsa_topk = std::atoi(v);
    o.drafter_explicit = given("--drafter");
    o.graphs_explicit = given("--graphs");
    o.vision_explicit = given("--vision");
    o.vision_cpu_explicit = given("--vision-cpu");
    if (!given("--vision"))
      if (const char *v = std::getenv("XEN_VISION"); v && v[0] != '\0') {
        const int b = bit(v);
        o.vision = b;
        if (b >= 0) o.vision_explicit = true;
      }
    if (!given("--vision-cpu")) {
      const char *v = std::getenv("XEN_VISION_CPU");
      if (!v || v[0] == '\0') v = std::getenv("XEN_MUSE_VISION_CPU");
      if (v && v[0] != '\0') {
        const int b = bit(v);
        o.vision_cpu = b;
        if (b >= 0) o.vision_cpu_explicit = true;
      }
    }
    if (!given("--vision-model") && o.vision_model.empty()) {
      if (const char *v = std::getenv("XEN_VISION_MODEL"); v && v[0] != '\0') o.vision_model = v;
      else if (const char *v2 = std::getenv("XEN_MUSE_VISION_MODEL"); v2 && v2[0] != '\0') o.vision_model = v2;
    }
    // v1.5.2 UX: passing --vision-model or --drafter-model auto-enables the feature unless explicitly disabled.
    if (!o.vision_model.empty() && !o.vision_explicit && o.vision == 0) o.vision = 1;
    if (!o.drafter_model.empty() && !o.drafter_explicit && o.drafter == 0) o.drafter = 1;
    if (!given("--vision-bridge") && o.vision_bridge.empty())
      if (const char *v = std::getenv("XEN_VISION_BRIDGE"); v && v[0] != '\0') o.vision_bridge = v;
    if (!given("--prefix-live"))
      if (const char *v = std::getenv("XEN_PREFIX_LIVE"); v && v[0] != '\0') o.prefix_live = bit(v);
    if (!given("--prefill-graphs"))
      if (const char *v = std::getenv("XEN_PREFILL_GRAPHS"); v && v[0] != '\0') {
        const int b = bit(v);
        if (b < 0) {
          std::fprintf(stderr, "XEN_PREFILL_GRAPHS takes 0 or 1\n");
          return 2;
        }
        o.prefill_graphs = b != 0;
      }
  }
  if (!o.thinking_budget_table.empty()) {  // c113x: the table switches the feature on at its own default when --thinking-budget was not given
    xenithium::server::ThinkingTable tt;
    std::string terr;
    if (xenithium::server::parse_thinking_table(o.thinking_budget_table, tt, terr) && tt.on && !given("--thinking-budget") && o.thinking_budget == 0)
      o.thinking_budget = xenithium::server::thinking_table_engine_default(tt);
  }
  if (!given("--preset-default") && o.preset_default.empty())
    if (const char *v = util::env_value("XEN_PRESET_DEFAULT")) o.preset_default = v;
  if (!given("--default-thinking") && o.default_thinking.empty())
    if (const char *v = util::env_value("XEN_DEFAULT_THINKING")) o.default_thinking = v;
  // the effort raise the same way; --effort-raise wins
  if (o.effort_raise < 0) {
    const char *v = util::env_value("XEN_EFFORT_RAISE");
    o.effort_raise = v ? std::atoi(v) : 0;
  }
  // The request body cap the same way (a unit file or container env names it for every launch); --max-body-bytes wins.
  // std::getenv, not util::env_value: the latter reads "0" as unset, but a cap of 0 is a mistake to refuse loudly here,
  // the same as --max-body-bytes 0 (no cap is -1).
  if (!body_given)
    if (const char *v = std::getenv("XEN_MAX_BODY_BYTES"); v != nullptr && v[0] != '\0') o.max_body_bytes = std::atoll(v);
  // XEN_ALLOW_INSECURE_BIND names the same switch as --allow-insecure-bind (a unit file or a container env that
  // accepts a network bind for every launch); the flag on the command line sets it too. As every XEN_ switch, "0"
  // and the empty value leave it off (util::env_value).
  if (util::env_value("XEN_ALLOW_INSECURE_BIND")) allow_insecure = true;
  // WSL2 mode (docs/wsl.md): XEN_WSL / XEN_WSL_KEEPALIVE_S name the same settings when the flags were not given. Raw
  // getenv: "0" is a value here (off), not unset. A bad keep-alive value is refused by validate() (-2 is out of range).
  if (!given("--wsl"))
    if (const char *v = std::getenv("XEN_WSL"); v && v[0] != '\0') o.wsl = v;
  if (!given("--wsl-keepalive-s"))
    if (const char *v = std::getenv("XEN_WSL_KEEPALIVE_S"); v && v[0] != '\0') {
      const int x = parse_nonnegative_int(v);
      o.wsl_keepalive_s = x < 0 ? -2 : x;
    }
  if (const int rc = validate(o); rc != -1) return rc;
  // The bind guard (issue #9): a listen socket other machines can reach serves the API to them, and with no key that
  // is an open inference endpoint on the network. --plan prints the load's plan and exits without opening one, so a
  // plan run beside a live server is never refused for the host it would have used.
  if (!o.plan && !allow_insecure && o.api_key_file.empty() && !host_is_loopback(o.host)) return refuse_insecure_bind(o.host);
  return -1;
}

}  // namespace xenithium:server_cli
