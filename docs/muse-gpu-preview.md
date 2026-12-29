# Muse-Glimmer-1.5-30B on Intel Arc Pro B70 — B-Line `v1.4.1` Guide

Meta's **Muse-Glimmer-1.5-30B** (`muse` arch, dense 27.85B text + 50-layer ViT Vision) running on **1×, 2×, or 4× Intel Arc Pro B70 (32 GB)** GPUs in B-Line `v1.4.1`, with full OpenAI-compatible serving, native recipient/tool-call parsing, speculative drafting, multimodal Vision, and up to `8× 1M` concurrent context.

For the CPU-only reference forward, see [muse-glimmer.md](muse-glimmer.md). For benchmark rules and verification gates, see [RELEASE-CONDITIONS.md](RELEASE-CONDITIONS.md).

---

## Features Live in `v1.4.1`

- **Official INT4 QAT `g256` Fast Path (`scripts/muse/build_qat_pack.py`):** Byte-exact lossless repack of Meta's official [`Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) into B-Line's XMX `qat/` overlay (`XEN_MUSE_QAT_FULL=1`, `XEN_MUSE_QAT_HEAD=1`, `--draft-vocab 0` full `202,048` vocab). Also supports BF16-derived packs (`Mix-B22`, `Mix-A18`, `W4-g32`, `IQ4-XS`).
- **Multi-Card Scaling (`--tp 1`, `--tp 2`, `--tp 4`):** Fused INT8-g32 PCIe peer mailbox (`XEN_MUSE_WIRE_I8=1`, `-47%` TP2 / `-65%` TP4 PCIe traffic), pair-replicated KV (`kv_heads=2`), and 256-aligned unequal MLP splits (`{5120, 5120, 4864, 4864}`) on `TP4`.
- **Multi-Slot Serving (`--slots 1..8`) & Rotated 4-Bit KV (`--kv int4`):** Walsh-Hadamard rotated group-64 4-bit KV cuts KV VRAM by **`-45.5%`**: `128K` = **`526 MB`** (`int4`) vs **`965 MB`** (`int8`); `1M` = **`3.69 GiB`** (`int4`) vs **`6.76 GiB`** (`int8`), fitting **`8× 1M` live** on 2× B70 (`48.42 GiB`).
- **57× Sliding-Ring Prefix Cache + Multi-Slot `snap_fork` (`--prefix-cache`):** Caches global KV pages, 39 sliding-window rings, and DFlash-2 rings in host RAM (`0.000 GiB` VRAM), cutting 14.4K TTFT from `4.62 s → 0.081 s` (`9/9` bit-exact `ndiff=0`).
- **Host-RAM & NVMe Tier-2 KV Swap (`--kv-spill-dir ram` or `/path`):** Restores 128K `int4` sessions from RAM in **`111 ms`** (`TP2`, `39×` vs cold prefill) / **`164 ms`** (`TP4` deduped, `70×`), `205 ms` (`int8` RAM), or `543 ms` (NVMe CRC32), `ndiff=0`.
- **Multimodal Vision (`--vision 1` GPU / `--vision-cpu 1` CPU Offload):** Compact `1.91 GiB` `Q8-g128` Vision pack ([`Vision-Q8`](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line/tree/main/Vision-Q8)) runs on **Card 0 only** (`63–85 ms` warm encode, `+1.99 GiB` Card 0 / `+0.000 GiB` Cards 1–3, `0.9869` cos) or **zero-VRAM CPU offload** (`+0.000 GiB` GPU VRAM, `0.9972` cos), `22/22` visual Q&A across `TP1`/`TP2`/`TP4`, `0.0%` text decode regression.
- **Native Chat & Tool-Call Parser (`src/text/chat/parser_muse.cpp` + PR `#71`):** Splits `to=self` reasoning, `to=user`/`commentary` content, and `<atem:function_calls>` typed tool calls cleanly (`200/200` `chat-muse` unit tests + `24/24` concurrent tool calls verified).
- **Speculative Drafting (`DBlaze-P8` / `P7` / Meta Stock + Wide Trees + `--copy-lookup 1`):** Full-weight 2.77B unfrozen [`DBlaze-P8`](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8) (`safetensors` + `llama.cpp` GGUF `bf16`/`q8_0`), `--drafter-tree-wide 15..23`, and optional lossless context copy lookup (`--copy-lookup 1`, `0.00 GiB` VRAM).

---

## Requirements & Build

- Linux (Ubuntu 26.04 or container), Linux 7.0+ `xe` driver, Intel NEO `26.44.40734.8`, Intel oneAPI `2026.2+` (`icpx`, AOT `bmg`).
- Companion Hugging Face Collection (packs, QAT overlay, Vision pack, and DBlaze drafters with `SHA256SUMS`):
  👉 **[Muse-Glimmer-1.5-30B for Intel Arc Pro B70 (B-Line)](https://huggingface.co/collections/nxtlvltech/muse-glimmer-15-30b-for-intel-arc-pro-b70-b-line-6b280d38faec90e5a11d77ab)**

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DXENITHIUM_BUILD_TESTS=ON
cmake --build build --target bline-server xenithium-muse-engine xenithium-test-chat-muse -j8
./build/xenithium-test-chat-muse   # 200 passed, 0 failed
```
*(`build/bline-server` symlinks to `build/xenithium-server`, which remains available as a compatible binary for existing scripts.)*

To build the QAT `g256` overlay yourself from Meta's official INT4 checkpoint:
```bash
python3 scripts/muse/build_qat_pack.py \
  --src /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --out /path/to/muse-text-qat
```

---

## Launch Examples

### 1× Arc Pro B70 (`--drafter-tree-wide 23`, 128K `int4` KV, DBlaze-P8)
```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:0
export XEN_MUSE_QAT_FULL=1 XEN_MUSE_QAT_HEAD=1 XEN_MUSE_QAT_ONEDNN=1
export XEN_MUSE_QAT_DIR=/path/to/muse-text-qat/qat
export XEN_DFLASH_TREE_TEMP=1.4

./build/bline-server \
  --model /path/to/muse-text-w4g32 \
  --drafter 1 --drafter-model /path/to/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8 \
  --drafter-int4 1 --draft-vocab 0 \
  --drafter-wide 15 --drafter-tree 7 --drafter-tree-wide 23 \
  --tp 1 --kv int4 --slots 4 --context 131072 \
  --prefix-cache-gib 4 --kv-spill-dir ram \
  --port 8000 --served-model-name muse
```

### TP1 long-prompt scheduling on Intel Arc B390

Build for Panther Lake with `-DXENITHIUM_SYCL_DEVICE=ptl-h`.
For the existing TP1 INT4 QAT g256 launch, set `XEN_MUSE_PF_LONG_PARTS=1` and add `--prefill-part-ms 60`.
The server also enables layer parts by default on a single integrated GPU. Whole prompt chunks run in parts of whole layers, allowing another slot to decode between parts. The 60 ms value is a scheduling target; a single layer can take longer.
Use `XEN_MUSE_PF_LONG_PARTS=0` or `--prefill-part-ms 0` to disable this TP1 path. It is unavailable with `--engram-graft` or `--qsa-model`; the existing TP4 wave path is independent.

To check exact prefill parity, run the real-checkpoint regression with the existing QAT environment and model:

```bash
./build/xenithium-muse-engine --model /path/to/muse-text-w4g32 --tp 1 --kv int4 --context 8192 --prefill-chunk 512 --check-prefill-parts
```

Add `--drafter /path/to/drafter` (and `--drafter-int4 1` if applicable) to also verify DFlash feature taps and first drafts. The parity check uses chain drafts and tests abort/reuse.

### 2× or 4× Arc Pro B70 (`TP2` / `TP4` Peer, Fused INT8 Mailbox, `tw15`)
```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:0,1   # or 0,1,2,3 for --tp 4
export XEN_MUSE_QAT_FULL=1 XEN_MUSE_QAT_HEAD=1 XEN_MUSE_QAT_ONEDNN=1
export XEN_MUSE_QAT_DIR=/path/to/muse-text-qat/qat
export XEN_MUSE_WIRE_I8=1 XEN_MUSE_TP2_ROW=0

./build/bline-server \
  --model /path/to/muse-text-w4g32 \
  --drafter 1 --drafter-model /path/to/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8 \
  --drafter-int4 1 --draft-vocab 0 \
  --drafter-wide 15 --drafter-tree 7 --drafter-tree-wide 15 \
  --tp 2 --kv int4 --slots 8 --context 131072 \
  --prefix-cache-gib 8 --kv-spill-dir ram \
  --port 8000 --served-model-name muse
```

- **Drafter Checkpoint Format (1× / 2× / 4×):** Pass a standard BF16 safetensors DFlash-2 drafter (e.g. `DBlaze-P8`, `DBlaze-P7`, or the BF16 assistant) with `--drafter-int4 1` to quantize on load; pre-quantized `fractional_q4` checkpoints such as `Muse-Glimmer-1.5-30B-INT4-assistant` are not supported.

- **TP2 prefill without direct peer access (opt-in):** Set `XEN_MUSE_PF_LANES=2` on host-staged cards using the weight split, INT8 wire and oneDNN QAT. For prompt batches above 32 rows, the CPU waits for the sending card's copy to host memory before staging the rows in the receiving card's VRAM. Unset or `0` keeps the previous host path. A positive lane setting previously ignored on host-staged TP2 now enables this path.
- **TP4 prefill overlap (opt-in):** `--prefill-chunk 2048` plus `XEN_MUSE_PF_LANES=8` moves the int8 all-reduce payload onto the copy engines, software-pipelined over row lanes. `XEN_MUSE_PF_WAVE=4` additionally runs the chunk as 4 row lanes through every layer so one lanes exchange overlaps the others GEMM and attention. Needs TP4, the int8 wire (`XEN_MUSE_WIRE_I8=1`) and `XEN_MUSE_QAT_ONEDNN=1`; otherwise it falls back to the in-kernel mailbox. Measured on 4x Arc Pro B60 behind a PCIe Gen4 switch: pp4096 2,737 -> 3,700 (lanes) -> 4,209 tok/s (wave); decode unchanged. `WAVE=1` is bit-identical to the lane path; with 2 or more lanes the GEMM row slices change oneDNN accumulation order, so logprobs differ by up to ~0.04 while greedy text matched on the parity prompts. Both default off.
- **TP2 prefill overlap (opt-in):** `XEN_MUSE_PF_WAVE=2` runs the same wave on two direct-peer cards. One hop is enough there, so a lane's rows cross while the other lane computes. Same requirements as the TP2 lanes, which are on by default with the int8 wire.
- **TP4 int4 KV attention on integer codes (opt-in):** `XEN_MUSE_I4_ATTN=1` keeps the int4 K / V codes as integers in the attention kernel instead of widening every tile to bf16. `--kv int4` with `--tp 4` only (8 q heads per KV head); other shapes keep today's kernel. Greedy text can differ from the default kernel.
- **Faster int4 attention for decode steps (opt-in):** on top of `XEN_MUSE_I4_ATTN=1`. `XEN_MUSE_WIN_FAST=1` reads a windowed layer in one launch without SLM staging or a merge, for calls that leave a core free (16 rows on a 20-core card with TP4). `XEN_MUSE_ATTN_PIPE=1` overlaps the matrix and the vector work inside a tile for all other calls, prompts included. Both round differently from the default kernels, so greedy text can differ.
- **More than 4 parallel streams (opt-in):** `XEN_MUSE_STEP_ROWS=32` lets a speculative step of five or more sequences carry 32 rows in all instead of 16 and allows `--slots` up to 16. One to four sequences keep their 16-row steps. KV is reserved per slot, so 16 slots need twice the KV memory of 8 at the same `--context`.
- **Faster decode with 2 to 8 streams (opt-in):** `XEN_MUSE_TREE_SEQS=8` lets steps of up to 8 sequences verify draft trees; by default only a lone sequence does. `XEN_MUSE_WIDE_FROM=2` (with `XEN_MUSE_STEP_ROWS=32`) starts the 32-row steps at two sequences instead of five. Use them together: wide steps with chains lost 7% with two long chats. 2x B70, int8 KV, 4 streams: 474 to 610 tok/s in short chats, 302 to 350 at 61K tokens each. Not measured on one or four cards.
- **One KV pool for all slots (opt-in):** `--kv-pool-tokens N` gives the global layers one pool of `N` tokens instead of a full `--context` per slot, so `--slots 8 --context 1048576 --kv-pool-tokens 1048576` fits on one 32 GB card, and one conversation can still use all of it. `N` is at least one `--context`; more than slots x context is capped there. When the pool is full, new requests wait, finished conversations are moved out first, and then the youngest running one is preempted and resumed later (from RAM or disk with `--kv-spill-dir`, otherwise by reading it again). Needs `--tp 1 --kv int8`, and does not run with `--qsa-model` or `XEN_MUSE_KV_HOST=1`. The sliding rings and the drafter's rings stay per slot. Without the flag nothing changes. `XEN_MUSE_KV_POOL_SCRAMBLE=1` hands the pages out shuffled, as a check that results do not depend on where they lie.
- **Faster long prompts on the int8 KV (opt-in):** `XEN_MUSE_PF_ATTN=i8` reads prompts with int8 q.k on the stored K codes and P.V on bf16 P, as qwen35's int8-fast. `--kv int8` only; decode and verify steps are unchanged. On one and two cards each work item reads 16 rows per K / V load (2x B70, 43K prompt: 41% less attention time per chunk, 5,067 to 5,449 tok/s).
- **Faster decode in long chats on the int8 KV (opt-in):** `XEN_MUSE_DEC_ATTN=i8` runs the full layers' attention of a decode step on the same int8 q.k kernel, with a second set of int4 q codes for what the int8 ones round off. One sequence, up to 24 rows, on one and two cards; from 12K tokens on (65K for steps of 9 to 16 rows), below that and for several sequences the default kernel stays. 2x B70, 150K tokens: 33.8 to 29.2 ms per step. Greedy text can differ from the default kernel.
- **Long prompts with host-RAM global KV (opt-in):** `XEN_MUSE_PF_KV_STAGE=1` copies the prompt slot's used global int8 KV pages into one VRAM scratch buffer per card before each global layer's prompt attention, so the query blocks read VRAM instead of re-reading host RAM over PCIe. Host RAM stays the canonical KV, so slot capacity is unchanged; the scratch holds one slot at `--context` for one layer (264 MiB/card at 1M on TP2). Needs `XEN_MUSE_KV_HOST=1`, `--kv int8` and the weight split; single-slot prompt calls only (decode, verify, wave lanes and multi-slot prompt calls are unchanged). 2x Arc Pro B70, TP2, `--kv int8 --slots 8 --context 1048576`, KVQSA, `XEN_MUSE_PF_ATTN=i8`: pp32K 2,235 -> 3,046, pp64K 1,643 -> 2,834, pp128K 1,074 -> 2,442 tok/s; decode and greedy quality unchanged. Default off.
- **TP4 one-hop sums (opt-in):** for four direct-peer cards with the int8 wire (`XEN_MUSE_WIRE_I8=1`). `XEN_MUSE_PF_RS=1` runs the prefill wave's all-reduce as one hop to each column block's owner card and one back, instead of two full pair hops (needs `XEN_MUSE_PF_LANES` / `XEN_MUSE_PF_WAVE`). `XEN_MUSE_RS=1` does the same for decode steps and the DFlash-2 drafter. `XEN_MUSE_LOCAL_POLL=1` drops the system fence between polls of a card's own mailbox. Set it together with `XEN_MUSE_RS=1`, which gains nothing without it. All three are ignored on a host-staged fabric. Greedy text can differ from the default sums, which round the int8 codes in another order.
- **Faster small kernels in decode steps (opt-in):** `XEN_MUSE_FAST_HELPERS=1` runs the q/k preparation, the gate and swiglu of an int4 KV step as ESIMD kernels that work from registers, and writes the QAT scales of a row in whole blocks. `XEN_MUSE_CORR_IN_READERS=1` also adds the o projection's QAT correction inside the exchange kernel that reads it (TP4 with `XEN_MUSE_RS=1`). exp, sin and cos can differ in the last bit, so greedy text can differ.
- **bf16 prompt outputs (opt-in):** `XEN_MUSE_PF_BF16=1` lets the prefill wave's GEMMs write bf16 instead of fp32, which halves the traffic of every output and of the kernel that reads it. TP4 with `--kv int4`, on top of `XEN_MUSE_PF_RS=1`. The QAT correction is written first and the main matmul adds onto it in fp32, so outputs are rounded slightly differently. Three lanes (`XEN_MUSE_PF_WAVE=3`) were a little faster than four with it on 4x B60. On two cards it needs only the wave (`XEN_MUSE_PF_WAVE`) and works with `--kv int4` and `--kv int8`.
- **One-hop drafter context (opt-in):** `XEN_MUSE_CTX_RS=1` sends the drafter's context sums of a prompt chunk (64 rows or more) over the prefill lanes' one-hop int8 exchange instead of the mailboxes. Four direct-peer cards with the prefill lanes on.
- **Faster DFlash-2 kernels (opt-in):** `XEN_DF_FAST=1` uses ESIMD forms of the drafter's convolution, its top-16 over the vocabulary and the draft tree. The first two return the same bits; the tree sums its scores in another order, so nearly tied drafts can swap. Verification is unchanged.
- **Weights prefetched while the cards wait (opt-in):** on four cards a decode step spends part of its time in exchanges and window attention that leave the memory idle. `XEN_MUSE_AHEAD=1536,512,512,512,300,256,350` uses that time to bring part of the next weights into L2, `XEN_DF_AHEAD=5500` does the same in the DFlash-2 drafter. The values are tuned for a B60 (18 MB L2, 456 GB/s; B70 values may differ); see the comment at `ahead_b` in `src/arch/muse/engine_model.cpp`. Prefetch hints only: the outputs are the same bits. Exchange prefetch needs `--kv int4` and `XEN_MUSE_RS=1`; window-attention prefetch also needs `XEN_MUSE_WIN_FAST=1`.
- **Prompt GEMM row grid (opt-in):** `XEN_MUSE_GEMM_GRID=1` runs the QAT GEMMs of a prompt call on the next multiple of 64 rows, so a prompt length seen for the first time does not wait for oneDNN to compile a kernel for it. On four cards the sizes are warmed at load.
- **Add Vision:** Append `--vision 1 --vision-model /path/to/muse_vision_q8g128.safetensors` (GPU Card 0, `+1.99 GiB`; ensure `/usr/lib/x86_64-linux-gnu` precedes oneAPI in `LD_LIBRARY_PATH` and `OCL_ICD_VENDORS=/etc/OpenCL/vendors`), OR `--vision-cpu 1 --vision-model ...` (`+0.000 GiB` GPU VRAM).
- **Add Copy Lookup (for code editing / doc quoting):** Append `--copy-lookup 1` (`0.00 GiB` VRAM; kept `0` on standard benchmarks).
- **Non-P2P Chipset PCIe Slot Tip (from `#57`):** On motherboards where Card 1 sits on a chipset slot (`XEN_P2P_MODE=host`), two independent `1× B70` servers outperform host-mode `TP2`, and `--drafter-tree-wide 15` beats `23` in host mode.

---

## Verified Benchmarks (`v1.4.1`, `FAULT_DELTA = 0`)

Per [RELEASE-CONDITIONS.md](RELEASE-CONDITIONS.md): official Meta INT4 QAT `g256` repack, full `202,048` vocab (`--draft-vocab 0`), `Copy Lookup OFF`, 20 held-out GSM8K prompts (`max_tokens=600`).

| Setup | Drafter | Model-Card `temp=1.0` (Pooled / Med) | Greedy `temp=0.0` (Pooled / Med) |
|---|---|---:|---:|
| **1× B70 (`tw15`)** | Meta Stock | 154.5 / 158.6 tok/s | 182.0 / 177.4 tok/s |
| **1× B70 (`tw23`, `T=1.4`)** | **DBlaze-P8 Full** | **165.4 / 164.7 tok/s** | **196.8 / 198.8 tok/s** |
| **2× B70 TP2 (`tw15`)** | Meta Stock | 230.1 / 228.4 tok/s | 278.0 / 271.2 tok/s |
| **2× B70 TP2 (`tw15`)** | **DBlaze-P7** | **243.7 / 244.3 tok/s** | 292.4 / 295.7 tok/s |
| **2× B70 TP2 (`tw15`)** | **DBlaze-P8 Full** | 239.2 / 241.9 tok/s | **295.4 / 302.6 tok/s** *(+11.6% med)* |
| **4× B70 TP4 (`tw15`)** | **DBlaze-P7** | **308.0 / 317.9 tok/s** *(decode)* | **392.0 / 399.4 tok/s** *(decode)* |

- **Direct CLI Greedy (`max-new 256`, labeled separately):** `2× B70` DBlaze-P8 `364.9` pooled / `392.4` med (`524.3` max); `4× B70` DBlaze-P7 `455.1` pooled / `471.9` med (`682.8` max).
- **Independent Replication (`#57` / `#71`, `@deriknel` on 1× B70):** `177 tok/s` greedy / `158 tok/s` sampled (`DBlaze-P8`), `2,265 tok/s` 45K prefill, `0.6 s` 45K prefix-cache repeat, `24/24` concurrent tool calls, Vision PASS.

---

## Credits & Licence

Muse-Glimmer-1.5-30B © Meta Superintelligence Labs (Apache-2.0). B-Line is an extensively modified fork of Niluthon's Xenithium (Apache-2.0). Thanks to `@deriknel` for PRs `#61`, `#62`, `#65`, `#68`, `#71` and independent verification. No weights are distributed in this repository.
