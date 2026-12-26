# CHANGES

This branch is an unofficial, modified copy of [Xenithium](https://github.com/Niluthon/Xenithium) by Niluthon
(Apache-2.0), based on upstream commit `ab8e45b8573b8d1155edec48ec83b89f03974639` (3 December 2026; rebased from
`8cabdb1e` of 2 December 2026). It adds Qwen4-35B-A3B support and a set of serving changes made while running Xenithium
on Intel Arc Pro B70 cards. `git diff ab8e45b8573b8d1155edec48ec83b89f03974639` shows every change; each changed
upstream file also carries a short notice saying so (Apache-2.0, section 4(b)). Nothing here has been contributed
upstream or is endorsed by Niluthon.

New options are off by default. What applies by default: the Qwen4 behaviour (it only exists for Qwen4 folders:
renderer, span-by-span tokenization, the tokenizer-compat fallback, the markup decode rule, M-RoPE positions for image
rows), the reasoning-field rules
(`"off"`, JSON `false` and `enable_thinking=false` mean no thinking), the uncompressed peer mailboxes
(`XEN_UNCOMPRESSED=peer`), and bug fixes (the spill restore position, the reasoning block handed to the engine). Host
tests (`ctest -L host`, CPU only) cover the items below, except where noted under Tests; the GPU gates were extended
for the new shapes. The flags are listed here and in `xenithium-server --help`; `docs/server-env.md` covers the
settings `scripts/start-server.sh` reads (new: `XEN_PLE_RESIDENT`, `XEN_KV_FP4_QAT`, `XEN_UNCOMPRESSED`,
`XEN_OTHER_SERVER_OK`, `XEN_OTHER_CONTAINERS_OK`). Other new settings are passed as extra arguments or environment
variables.

### B-Line `v1.5.7` — `1× Arc Pro B70` Ceiling Breakthrough for `Hy4.1-flash` (`117.5 tok/s` Peak, `1,278 PP`, `1M` Context, `12 GB B580` / `16 GB B50` & `64 GB` Panther Lake Auto-Fit) (26 Dec 2026)
- **Zero-Flag `1× Arc Pro B70 (32 GB)` Ceiling Stack (`16` Unified Engine & Xe2 Kernel Upgrades, `0 B` Spills, `140/140` Host Tests, `FAULT_DELTA = 0`):**
  - **Dynamic Per-Chat GPU Expert Cache (W-TinyLFU, AUTO-ON on `TP=1`):** Token-weighted admission + async L0-BCS swaps (`0.046–0.110 ms/swap`, `93.7–97.3%` live hit rate, `0 ms` TTFT tax).
  - **Wave-2 IQ XMX Decode Roofline (`2.6×–3.1×` faster) & Cooperative VNNI-2 MLA Decode (`-7.7 ms/step`):** `.st.ca` L2-cached IQ loads + native `s8×s8` XMX + 1-inst `cbit` parity + SWAR sign-flip (`453.7 GB/s`), `2.79×` faster `swa64_dec8` & `1.91×` faster `dsa32_13k`, ESIMD `qa_kv` + zero-split decode, `TP=1` fused residual+next-pre iHC (`-158` launches/step, `-264 MiB/step` DRAM reads), and folded MoE zeroing (`-41` `memset`/step).
  - **Zero-Flag Async BCS Prefill Streaming (`3.07×` on EPYC, `6.36×` on `16T` Desktop) & `7×` Small-Cold CPU Fast-Path:** Auto-ON for discrete `TP=1` at `>= 1,024` tokens (`pf_stream_min_rows=1024`) while keeping short chat turns fast; per-worker Dekker slots + direct USM-host merge + high-QD Engram lookups (`1,256 PP / 55.5 unseen / 92.8 peak` even on 16-thread desktop CPUs).
  - **`DBlaze` / `DFly2.1` Roofline & VRAM Squeeze (`0.45–0.49 GiB`, `~98%` B70 DRAM Roofline):** `-389 MiB` VRAM + FREE `Q8_G32` shared target `lm_head`, `.st.ca` L2 caching + `40` fused graph launches (`1.31×–1.41×` faster, `-0.87 ms` V3 / `-1.34 ms` V4), plus **5-Phase `CardScratch` Arena Aliasing** reclaiming **`-1.745 GiB`** VRAM (resolving tight `31.3 GiB` B65 OOM reports).
  - **Verified Bare-Metal `1× Arc Pro B70` Receipts (`2xB60-48GB-IQ2XXS-Mix` `46.0 GB` + `Engram-FP8` + `DBlaze V3`, zero tuning flags):**
    - **`4K → 128K` Plain (`PP / TG`, `10/10` NIAH PASS):** `4K` **`1,235.8 / 40.58`**, `8K` **`1,256.3 / 40.41`**, `32K` **`1,278.3 / 39.44`**, `64K` **`1,265.6 / 38.30`**, `128K` **`1,239.6 / 34.26`**.
    - **Lossless `DBlaze V3 ZE-8` (`4/4` `100%` exact greedy parity):** `4K` **`60.30`** · `8K` **`59.10`** · `32K` **`57.70`** · `64K` **`50.04`** · `128K` **`41.72`**; Unseen 16-prompt avg **`73.66 tok/s` (`T=1.0`, `99.4` pk)** / **`72.93 tok/s` (`T=0.0`, `102.6` pk)**; Warm 5-turn coding **`117.45 tok/s` peak** (`82.22` session `T=0`, `75.27` `T=1`, `32.15 ms/step` median).
    - **Multi-Card Out-of-the-Box Lift (`IQ2XXS-Mix`, `100%` VRAM, zero flags):** `2× B70` **`190.6 tok/s` peak** (`130.0` unseen, `71.5` plain, `2,144 PP`); `4× B70` **`228.9 tok/s` peak** (`161.6` unseen, `95.6` plain, `2,700 PP`).
- **Native `1M` Context, Multi-User Concurrency, `12 GB B580` / `16 GB B50` & `64 GB` Panther Lake (`Arc B390` iGPU) Unlock:**
  - **Native `512K` & `1M` Context on One `32 GB` B70:** `512K` (`483,080` tok) **`835.7 PP` / `58.9 TG` NIAH PASS** (`27.56 GiB`); **`1M`** (`920,081` tok) **`709.5 PP` / `51.1 TG` NIAH PASS** (`4.63 GiB` KV, `27.60 GiB` total VRAM!).
  - **Multi-User Concurrency (`1× B70`, `30/30` clean, `0` mixed slots):** `C=2` **`72.0 tok/s`** (`41.9/user`), `C=4` **`92.9 tok/s`** (`26.5/user`), `C=8` **`136.4 tok/s`** (`19.5/user` Plain).
  - **Broader Intel Hardware:** Zero-OOM verified on **`12 GB Arc B580`** (`25–28 tok/s` @ `32K` in `8.0 GiB`) and **`16 GB Arc Pro B50`** (`30–38 tok/s` @ `64K` in `12.0 GiB`); removed hardcoded `32 GiB` VRAM cap & fixed unified-memory W-TinyLFU double-allocation on **`64 GB` Panther Lake (`Arc B390` iGPU)** (`46` host budget tests PASS, auto-fits `512/512` GPU-resident!).
  - **44-Task Quality Head-to-Head (`GSM8K`, `MBPP+`, `MMLU-Pro`, `Tool/JSON`, `T=0`):** `2xB60-48GB-IQ2XXS-Mix` (`46.0 GB` trunk) scored **`38/44 (86.4%)`**, beating both `INT4-Wave1` (`37/44 = 84.1%`) and `AngelSlim IQ2_CH` (`58.4 GB` trunk, `35/44 = 79.5%`, `3–0` head-to-head).
- **Community & Multi-Arch Fixes:**
  - **Issue `#130` (`@jds1-ai`, `@aetherionlabs`):** Fixed `dflash` `feat_step` + `DenseC` / `DenseM4` live-row clamps; live-verified `32/32` PASS (`14/14` exact greedy Plain == DFlash parity, `238–245 tok/s` agg) on `Muse-Glimmer-1.5` TP2 `C=8`.
  - Added AVX2 persistent-pool host-staged BF16 AllReduce for non-P2P topologies, plus `Hy4.1` `NF4_G32` Engram (`mode=3`, `-28.3 GiB` RAM/disk) support.

### B-Line `v1.5.6` — `Hy4.1-flash` Roofline Breakthrough, `DBlaze V3`, Native Vision & RCO Quants (25 Dec 2026)
- **Hy4.1-flash Xe2 Roofline Wave (`+67%` to `+104%` Decode, `3.67×` 120K Prefill, `0` Spills):**
  - 1-hop TP4 AllReduce (`48T AR`), 32-WG iHC, 8H XMX MLA + `1024T` MLA prefill, `chunk=1024` XMX prefill, `.st.uc` streaming loads + `.st.ca` bank-skewed SLM passes, 128-GRF direct `M=2..8` INT4/IQ MoE, lock-free L1D AVX2 host MoE (`3–4.6×` faster cold experts on `1× B70`), persistent `DFly2.1` LC-step SYCL graphs, `ZE-8` tree & `BurstEdit M=16` (`230.8 tok/s`, `2.46×` lossless), opt-in dense-trunk `Q6_G32`/`I4_G32+Q6_G32` tiers (`q8` default), and full-vocab all-arch coupled Gumbel-Max GPU sampler.
  - Live `FAULT_DELTA = 0` receipts: `4× B70` `INT4-Main` `102.0 / 100.9` plain, `129.0` (`148.5` peak) `DFly2.1 ZE-8`, **`139.0` (`T=1.0`) / `140.9` (`T=0.0`, `237.0` peak) with `DBlaze-FT-Hy4.1-Flash V3`** (`8/8` unanimous sweep, `+13.4%` `4× B70`, `+11.5%` `1× B70`), `C=8` `331.2 tok/s`, `4K → 120K` prefill `2,495 → 2,859 tok/s` (`5/5` NIAH PASS; default `--prefix-cache` ON sweep, `2,509–2,636 tok/s` raw uncached chunks); `3× B70` `IQ3_S-RCO` (`-40.5%` KL) `114.4 tok/s` (`139.7` peak); `2× B70` `IQ2_S-RCO` (`-24.0%` KL) `44.7 tok/s` @ `10K` with `256/256` VRAM experts + GPU Vision; `1× B70` + `hy41.xrc` `45.3–47.1` (`68.7` peak) and `128K` `C=4` `65.5 tok/s` (`28.99 GiB` VRAM, `83.4–86.9%` hot hit rate).
- **Native `Hy4.1` Vision (`SigLIP2-So400m` AnyRes + Perceive) & Community PRs:**
  - GPU BF16 (`--vision 1`, `6.8–14.6 ms` warm encode, `0.83 GiB`, `cos 0.9996–0.9999`) placed on last card (`#140` `@deriknel`); zero-VRAM CPU offload (`--vision-cpu 1`, `1.78×` AVX-512F / AVX2+FMA fallback, `#138` `@cowencow`).
  - Folded `#122` (`@deriknel`, `<tool_call:opensource>` & `</think:opensource>` + `preserve_thinking` → `preserved_thinking`), `#125` (`@deriknel`, Split-K `DFly2.1` ring attention `+12.5%` to `+29.2%`), `#139` (`@deriknel`, deterministic in-SLM bitonic sparse-indexer sort), plus `kRingMargin=16` (`#141` `Reported-by`), SWA chunk ring (`#123` `Reported-by`), and full Tier-2 `KvSpill` prefix cache (`#124`).
- **Cross-Arch Polish & GitHub Sponsors:**
  - `Dory 2.0` prefix cache, `--kv-spill-dir`, `--copy-lookup 1`, dynamic `fit_batch`, and iGPU `.st.uc` guards; `Cascade 3` fail-fast drafter validation and `--copy-lookup 1`; added `.github/FUNDING.yml` (`github: nxtlvlyt`) and Independent Writeups section.

### B-Line `v1.5.5` — Tencent `Hy4.1-flash` Roofline Overhaul (`2.2×` Decode, `2.3×` Prefill, Real `96`-Tensor XMX Sparse Indexer, `1× B70/B65` 64 GB RAM Hybrid) (24 Dec 2026)
- **Real `96`-Tensor Compressed Sparse Indexer (`HYV4FlashIndexer`) + Xe2 XMX DPAS Scoring (`src/arch/hy41/`):**
  - Loads all 96 shipped `compressed_indexer.*` tensors across the 12 DSA layers (`[0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]`) with a rollback-safe 16-slot tail ring (`idx_tail_keys`) and full prefix-cache snapshot/fork support.
  - Added Xe2 ESIMD XMX DPAS multi-query Stage 1 (`Hy41IdxScoreXmxK`: 16 queries share 16 compressed key groups in `8 KiB` SLM via cooperative VNNI-2 transpose + `16× xmx::dpas<8, 8>`) and exact deterministic O(G) 2-pass radix top-511 group selection (`2,048` attended tokens). Speeds up `32K` prefill **`1.90×`** over dense DSA (`527.3 → 1,000.1 tok/s`) with `4/4` `no_think` verbatim NIAH PASS at `4K / 16K / 32K / 64K` and flat `847.3 tok/s` prefill at `128K`.
- **Battlemage Xe2 XMX Roofline MoE, Prefill & Decode Kernels (`ZERO_WARNINGS_AND_SPILLS`, `2,288` ESIMD max `496 B`):**
  - Wave 1 `INT4-g128` SOA-16 on-load repack + uniform `kSplit=2` Xe2 XMX DPAS (`0.030 ms/L` = `490 GB/s` at `k=1`, `0.033 ms/L` at `k=4`, `0.047 ms/L` at `k=8`; `46/46` live B70 parity `max_err = 5.96e-08`), zero `oneDNN` on MoE prefill (`XEN_HY41_MOE_PF_ONEDNN=0` default).
  - 1-WG-per-row SLM job-filtered MoE reduce (`submit_moe_reduce_stage_slm`) for both `INT4` and `IQ` batched paths (~`1,536×` less job metadata reads on 512-token prefill, deterministic ascending FP32 reduction order).
  - 16× head-shared tiled MLA prefill FlashAttention (`18 KiB` SLM), `Q8_G32` VNNI-2 XMX MLA decode (`k_mla_absorb_q_q8`, `k_mla_project_v_and_gate_q8`, C14-clean 4-part Cody-Waite RoPE), 2-stage FlashDecoding Split-KV (`kFaSplitHi=64`, **`5.18×`** faster `31.5K` decode), zero-barrier SG16 register top-16 router, TP-sharded L0 dense MLP, and AVX2+FMA Wave 2 `IQ3_S/IQ2_S/IQ2_XXS` CPU cold-expert pool.
- **Async Background Engram Prefetch + GPU-Resident `DFly2.1` + `WIRE_I8` Alignment:**
  - True async background Engram prefetch (`0.71 ms/step`) + `MADV_NOHUGEPAGE`, 128B-aligned `WIRE_I8` P2P AllReduce, GPU-resident Card-0 `DFly2.1` KV ring + SYCL graph, and `7.9×` KV prefix cache reuse.
- **Verified Live Hardware Speeds (`FAULT_DELTA = 0`):**
  - `4× Arc Pro B70` (`INT4-Main`, `KL 0.00000`, `20.36 GiB/card`): **`53.8 tok/s`** plain (`T=1.0`, `54.7` pure) / **`71.7` (`T=1.0`) & `77.3` E2E (`81.9` pure, Greedy, `exact_match=True`) tok/s** `DFly2.1`; **`1,069.5 / 1,033.7 / 1,000.1 / 937.9 / 847.3 tok/s`** prefill (`4K–128K`); `1M` ctx + GPU `DFly2.1` in `26.18 GiB/card` (`599.2 tok/s` `41K` PF, `40.73 tok/s` decode).
  - `3× Arc Pro B70` (`IQ3_S-Flagship`, `23.72 GiB/card`, `0` cold RAM): **`54.0 tok/s`** plain / **`68.0` (`T=1.0`) & `75.1 tok/s` (Greedy, `exact_match=True`)** `DFly2.1`, **`870.3 tok/s`** `4K` prefill.
  - `2× Arc Pro B70` (`IQ2_S-Mix`, `28.07 GiB/card`, `0` cold RAM): **`48.3 tok/s`** plain, **`622.9 tok/s`** `4K` prefill.
  - `2× Arc Pro B70 / B60` (`IQ2_XXS-Mix`, `22.28 GiB/card`, `0` cold RAM): **`48.6 tok/s`** plain / **`63.7` (`T=1.0`) & `70.1 tok/s` (Greedy)** `DFly2.1`, **`629.5 tok/s`** `4K` prefill.
  - `1× Arc Pro B70 / B65` (`IQ2_XXS-Mix` Hybrid, `28.84 GiB` VRAM + `14.52 GiB` cold RAM — fits `64 GB` RAM desktops!): **`17.9 / 18.3 tok/s`** plain (`20.4–21.4` pure) / **`19.8 / 22.7 tok/s`** `DFly2.1` (`exact_match=True`), flat `116.1 → 114.6 tok/s` (`4K–30K`).
- **Full Cookbook Hygiene (`0 MISSING` across all 7 architectures):** Added `decode_image_aux()` (HEIC/AVIF/WebP), Issue `#76` pre-load `DFly2.1` validation in `check_options()`, runtime Sysman VRAM sizing, iGPU L2 guard, and lossless `--copy-lookup 1` on `hy41`.

### B-Line `v1.5.4` — Tencent `Hy4.1-flash` (Wave 1E + Wave 2 Pure-VRAM `IQ` Roofline), Post-Image KV Prefix Caching, & Community Muse Speedups (`#116–#119`) (24 Dec 2026)
- **New Native Architecture — Tencent `Hy4.1-flash` (`src/arch/hy41/`, `8/8` B-Line Cookbook PASS, `FAULT_DELTA = 0`):**
  - Full native C++20/SYCL/ESIMD implementation (`42` layers, `512` routed experts, `12× DSA MLA + 30× SWA`, `4`-stream IHC, native 4-layer `HY41ENG1` `FP8-E4M3` Engram at `0.000 GiB` VRAM via Host RAM `mmap` `<5 µs/tok` or NVMe `pread` `<0.15 ms/tok`, `DFly2.1` 5-layer speculative drafter, and 27-layer `SigLIP2` `Q8-g128` vision up to `2048×2048`).
  - **Wave 1E Roofline Engine:** Runtime `Q8_G32` VNNI-2 XMX DPAS dense trunk (`-4.20 GiB/card` VRAM, `LM_STREAM=0`), 2-hop `WIRE_I8` P2P AllReduce, persistent `L0-42L-single` SYCL graphs (zero host roundtrips across all 42 layers), 8 kernel fusions, and 64-thread AVX2+FMA EPYC host MoE pool (`142.3 GB/s`) + `Hy41HotRanker` (`hy41.xrc`).
  - **Wave 2 Pure-VRAM `IQ3_S / IQ2_S / IQ2_XXS` Xe2 XMX DPAS MoE + Auto-Detecting Loader (`hy41_iq_loader`):** `dpas<8, 1/4/8>` BF16-XOR + K-split SLM kernels (`22` ESIMD kernels max `124 B`, `0` spills, `0.038–0.054 ms/L` = `1.5–2.2 ms` across all 41 layers) running inside `L0-42L-single` SYCL graphs across all 7 unified hub subfolders on **`nxtlvltech/Tencent-Hy4.1-Flash-B-Line`**:
    - `4× Arc Pro B70` (`INT4-Main`, `KL = 0.00000`, `100%` VRAM): **`30.3 tok/s`** plain / **`37.0 tok/s`** `DFly2.1` (`exact_match=True`), `471.9 tok/s` `4K` prefill, `C=4` `88.5 tok/s`, **`1M` context (`1,048,576`) in `24.41 GiB/card`** (`40.8K` & `81.5K` NIAH exact passkey!).
    - `3× Arc Pro B70` (`3xB70-96GB-IQ3S-Flagship`, `KL = 0.02085`, `95.62%` top-1, `23.99 GiB` weights): **`34.8 tok/s`** plain / **`44.1` (`T=1.0`) & `44.4 tok/s` (Greedy)** `DFly2.1` (`exact_match=True`), `312.0 tok/s` `4K` prefill, `1M` `int4` KV fits in `27.80 GiB/card`.
    - `3× Arc Pro B70` (`INT4-Main`, `100%` VRAM `27.12 GiB/card`): **`30.7 tok/s`** plain / **`38.3 tok/s`** `DFly2.1` (`exact_match=True`).
    - `2× Arc Pro B70` (`2xB70-64GB-IQ2S-Mix`, `KL = 0.06291`, `91.25%` top-1, `28.39 GiB` weights, `0` cold RAM): **`32.3 tok/s`** plain / **`40.6` (`T=1.0`) & `42.6 tok/s` (Greedy)** `DFly2.1` (`exact_match=True`), `391.3 tok/s` `4K` prefill.
    - `2× Arc Pro B60` (`2xB60-48GB-IQ2XXS-Mix`, `KL = 0.11192`, `89.69%` top-1, **`22.74 GiB/card`** w/ 32K KV, `0` cold RAM): **`32.4 tok/s`** plain, `391.2 tok/s` `4K` prefill.
    - `2× / 1× Arc Pro B70` (`INT4-Main` Hybrid): `22.1–24.1` / `16.6–19.1 tok/s` plain; `26.7` / `19.4 tok/s` `DFly2.1` (`exact_match=True`).
  - **CLI & Catalog (`bline models`):** Auto-selects the exact optimal pure-VRAM Wave 1/Wave 2 tier across `4× B70`, `3× B70`, `4× B60`, `2× B70`, `2× B60`, and `1× B70` Hybrid; standalone `--engram-tables DIR` supported cleanly for native Hy4.1 Engram stores.
- **Post-Image KV Prefix Caching + `MediaEmbLruCache` (All Vision Models):** Content-hashed (`SHA-256`) media spans in `BatchEngine::lcp2()` allow KV prefix cache reuse across follow-up turns AFTER images without splitting mid-image spans or re-running the ViT encoder.
- **Community Muse Improvements (`@gregnetau`, PRs `#116–#119`):**
  - `#116`: Fixed `XEN_MUSE_LOCAL_POLL=1` `2^31`-cycle spin stall at 8+ streams (with compile-time `wire_pause()` assertions).
  - `#117`: Single-launch per-card `int4` KV compaction for accepted draft paths (`XEN_MUSE_COMPACT1=0` kill switch + `head_dim == 128` guard).
  - `#118`: Opt-in `XEN_MUSE_PF_BF16=1` BF16 prompt GEMM outputs.
  - `#119`: Opt-in `XEN_MUSE_CTX_RS=1` one-hop drafter context sums.

### B-Line `v1.5.3` — Dory 2.0 (`4B`) Battlemage Roofline, Universal MIT Vision Tower, Idle Auto-Unload (`#49`), Muse KVQSA Determinism (`#114`), NemoChonk `2× B60` VRAM Saver (`#115`), & Vision UR L0 v1 Graph Guard (24 Dec 2026)

- **Dory 2.0 (`4B`, `src/arch/dory2/`):** Native Battlemage ESIMD/XMX roofline port (`perf-v2`, `90.1%` B70 read floor, `W4_G32-Q8` `65.9 tok/s` `K=4` / `78.5 tok/s` `T=1.0` `loop_draft` / `149.6 tok/s` `K=1` / `1,042.6` `4K` prefill / `300.8 tok/s` `C=16`, `Q8_0` `59.5 / 63.1 tok/s` `loop_draft` / `1,027.4` `4K` prefill, `11K` NIAH PASS), wired with universal MIT `DeepSeekV41VisionEncoder` + `PostDecoderLayer` V3 vision graft and fixed `Backend::start()` `graft_->bind_recipient_tokenizer(&tok)` (with cross-arch regression guard in `test_engram_graft_host.cpp`).
- **Universal Native `DeepSeekV41VisionEncoder` (`src/vision/ds41_vision.cpp`) & Cascade 3 V3 Vision Bridge (`src/arch/nemotron_h/`):** Clean-room C++/SYCL/oneDNN `405.8 MiB` Q8 GPU (`28.9–31.5 ms`, `cos=0.99947`) + `0`-VRAM CPU (`cos=0.99993`) MIT vision tower + Cascade 3 `PostDecoderLayer` V3 bridge with per-slot causal SA KV cache.
- **Muse KVQSA Determinism, Sink/Recent Pinning & `--qsa-topk 8192` (Fixes `#114`, `@deriknel`):** Upgraded `MuseKvQsa` single-slot & multi-slot paths to a 10-bit (`1024`-bin) histogram + lock-free deterministic FP32 score cutoff (`kvqsa_select.hpp`), pinned sink (`default 2` pages) + recent pre-seam (`default 4` pages) outside the `top_k` budget, and raised `--qsa-topk` to `8192` (live `2× B70` `FAULT_DELTA=0`: `GRAPHS=1 vs 0` `4/8 -> 8/8` byte-exact, `32K topk=2048` `84/84`, `168K topk=4096` `66/84 -> 79/84` with `48/48` in-a-row in `79.3s`).
- **NemoChonk `2× B60` VRAM Saver & Banner Cleanup (Fixes `#115`, `@jaredgibb`):** Always-on lossless `-69–70.5 MiB/card` (`router_f32` skip under `router_bf16_`), opt-in `XEN_NEMO_RAM_TAPE` (`1`/`rank0` or `all`) host-USM verify tape (`~242 MiB` saved on rank 0, `try/catch q->wait()` teardown), and removed stale `v1.4.4`/`v1.5.0-rc1` banner tags (live `2× B70` `131K` `drm-resident-vram0` `FAULT_DELTA=0`: `-168.0 MiB/card` default, `-429.0 MiB` total on card 0 with `XEN_NEMO_RAM_TAPE=1`).
- **Opt-In Idle Auto-Unload & On-Demand Reload (PR `#49`, `@higumalu`):** Default-OFF process-level `sleep`/`wake` across `bline-router.py`, `bline-ui.py`, `bline-ctl.sh`, and `install.sh` (`26/26` `test-idle-unload.py` PASS).
- **Vision Row Limit HTTP `400` (PR `#36`, fixes `#30`):** Single requests exceeding server vision row capacity fail immediately with HTTP `400` + actionable env-var message instead of waiting 10 s for HTTP `503`.
- **GPU Vision + UR Level Zero v1 Graph Guard (`src/arch/common/dflash.cpp`, `include/xenithium/rt/graph_policy.hpp`, `tools/server/main.cpp`):** Auto-disables SYCL step/draft command graphs when GPU oneDNN vision uses `SYCL_UR_USE_LEVEL_ZERO_V2=0` (preventing the deterministic `~255`-request `SIGABRT`; override via `--graphs 1` or keep full graphs + `0`-VRAM vision via `--vision-cpu 1`).
- **OpenAI `reasoning_effort` Jinja Forwarding (`tools/server/server.cpp`) & Unified `bline models` Catalog (`scripts/bline-models.py`):** Top-level `reasoning_effort` / `enable_thinking` forwarded to Jinja templates; unified flagship subfolder + optional add-on catalog support preserving legacy `install.sh` compatibility.
- **Verification Gate:** `0` warnings on touched files, `0` `[bmg]` spills, `2,203` ESIMD kernels (`max 496 B`, `0 > 512 B`), `112/112` host `ctest` PASS, `21/21` Python `tests/install/` PASS (`2,126+` checks, `0` failed), `FAULT_DELTA = 0`.

## v1.5.2 — B-Line Cascade 3 (`130.3` Plain / `157.0–160.1 tok/s` `DBlaze-V2`, `+12.5 pp` Engram), Shared Native Vision (`B-Line Mini`), Zero-Flag "Just Works" UX & 9 Community PRs (23 Dec 2026)

Adds native C++20/SYCL/ESIMD support for **NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (`B-Line Cascade 3`)**, brings our shared native **`Inkling2VisionEncoder`** (`--vision 1` GPU Q8 `10.8 ms` / `--vision-cpu 1` zero-VRAM CPU) to **`B-Line Mini`**, polishes zero-flag **"Just Works"** unified Hugging Face auto-discovery, and merges **9 community PRs plus 5 bug fixes**:

- **B-Line Cascade 3 (`src/arch/nemotron_h/`, [`nxtlvltech/Nemotron-Labs-Cascade-3-30B-A3B-B-Line`](https://huggingface.co/nxtlvltech/Nemotron-Labs-Cascade-3-30B-A3B-B-Line)):**
  - Native 52-layer hybrid Mamba-2 + Pure-NoPE GQA (`32Q/2KV`) + ReLU² MoE (`128E top-6`) engine with `dt_min=0.0` `>16K` Mamba-2 stability fix, ESIMD XMX `dpas<8,8>` NoPE FlashAttention (`4.63×` @ 128K), ESIMD router (`7.7×`) + slim 128-GRF NVFP4 MoE (`97.7%` of B70 read floor, `XEN_C3_FAST_VERIFY=0` kill switch), shared `TpGpuSampler`, and `TP2 + EP2` (`WIRE_I8=1`).
  - **5 `imatrix` Quant Tiers (`< 0.25` KL, `5/5` rubric):** `B70-B60-NVFP4-Q8` (`17.58 GiB`, `KL 0.0321`), `B50-16GB-IQ3_S` (`14.83 GiB`, `KL 0.0625`), `B50-16GB-1M-Mix` (`13.29 GiB`, `KL 0.0879`), `B580-12GB-IQ2_S` (`11.61 GiB`, `KL 0.1186`), `B580-12GB-IQ2_XS` (`10.69 GiB`, `KL 0.1919`).
  - **Verified Speeds (`NVFP4-Q8`, Copy & Lookup OFF, `FAULT_DELTA = 0`):** `1× B70` Plain **`130.3 tok/s`** (`T=1.0`, `+29.1%`) / **`131.5 tok/s`** (Greedy); **`DBlaze-V2`** (`+0.24 GiB` INT4) **`157.0 tok/s`** `T=1.0` (`189.7` p90, Math `176.0`) / **`160.1 tok/s`** Greedy (`195.2` p90, Math `182.5`); `C=8` **`361.2–382.4 tok/s`**; `4K/32K/128K` prefill **`3,036.5 / 2,697.3 / 1,875.4 tok/s`**; `2× B70` prefill **`4,677.0 / 4,214.9 / 3,067.7 tok/s`**, `C=16` **`704.3 tok/s`**.
  - **Clean-Room DeepSeek Engram Graft (`Engram-L1-V3`, `63.04 MiB`, `tau = 0.70`, `6/6` gates PASS):** Factual QA **`37.5% → 50.0%` (`+12.5 pp`, `p=0.00592`)** strict / **`73.3% → 78.3%` (`+5.0 pp`)** entity, Code/3D-CAD QA **`28.3% → 36.7%` (`+8.3 pp`)**, `0.000%` shuffled fires across all `420` items; live `1× B70` C++ verified (`+79.0 MiB` VRAM, `6/6` byte-exact `alpha=0`, `6/6` live factual/CAD hits).
  - **Experimental Vision Graft Preview (`Vision-Graft`, `39.50 MB` BF16):** `131/300 (43.7%)` unseen synthetic technical OCR (`72.0%` terminal, `66.0%` code OCR, `44.0%` tables, `36.0%` UI, `34.0%` math; `1/6` OOD real) via `run_vision_graft_pytorch.py`; `0%` text slowdown (`5/5` text rubric); native C++ V3 `PostDecoderLayer` bridge scheduled for `v1.5.3`.
- **Shared Native C++ `Inkling2VisionEncoder` (`B-Line Mini`, `316.15 MiB` `Vision-Q8`):**
  - `39/39` golden parity (`cos = 0.99983`), **`10.8 ms`** warm GPU encode (`+0.351 GiB`) or **`+0.000 GiB`** via `--vision-cpu 1`, `5/5` multimodal checks PASS, `B-Line Mini` `12 GB B580` (`128K` + `SelfSpecLoRA` + `--vision-cpu 1`) verified live in `11.028 GiB`.
- **Zero-Flag "Just Works" UX Polish & `--vision-cpu 1` Fallback:**
  - Auto-enable `--vision 1` / `--drafter 1` when model path given, direct `.safetensors` paths, sibling `../QAT-g256/` & `../Vision-Q8/` auto-discovery, Muse TP2/TP4 `row_split=0` default, Host-KV `--qsa-model` tip, automatic tight-VRAM CPU vision fallback (`vision_headroom.hpp`), `engram-L1.json` adapter-dir fallback (`#91` `@memearchivarius`), and pure-C++ multi-threaded FP32 fallback in `vit_linear_cpu()` when `ONEAPI_DEVICE_SELECTOR=level_zero:0,1` hides CPU devices from oneDNN (`#91` `@jaredgibb`, `max_err = 2.38e-7`).
- **9 Merged Community PRs & 5 Bug Fixes:** `#108` (`@jds1-ai`, NemoChonk TP2 `upload_serializer.hpp` `6/6` loads), `#109` (`@hnws`, Muse `Read.Read`/`Bash.Bash` parser), `#110` + PR `#111` (`@hnws`, Muse KVQSA spill/restore `4/4` recall), `#105` + PR `#106`/`#107` (`@glorysdj`, deterministic oneDNN QAT + Panther Lake `B390` fuse), PR `#100` & `#101` (`@gregnetau`, TP4 one-hop RS `+23.0%` decode / `+15.5%` prefill, `!fab.host_staged()` lane fix, opt-in `XEN_MUSE_GEMM_GRID=1` with `r0`/`row_split` clamp), PR `#99` & `#58` (`@deriknel`, `XEN_MUSE_PF_ATTN=i8` `+3.3%` @ 12K, Muse host W4-g32 reader `574/574`), PR `#102` & `#103` (`@nicois`, `/health` test & `setvars.sh` component fallback).
- **Verification Gate:** `0` build warnings, `0` `[bmg]` spills, `0` ESIMD payloads `> 512 B` (`1,893` server kernels max `496 B`; `414` XL kernels max `284 B`), `109/109` host `ctest` PASS, `tests/install/` PASS, DeepSeek `VERDICT: PASS`, `FAULT_DELTA = 0`.

## v1.5.1 — Muse Multi-Slot + SYCL-Graphed `KVQSA-V3 XMX` (`101.7 tok/s` `1× B70` `1M`, `418.7 tok/s` `8×120K` Host-KV) & `B-Line Mini` Native `45 MB KVQSA` + `31 MB` 1-Loop `SelfSpecLoRA` (23 Dec 2026)

Unlocks native SYCL step-graphed multi-slot `KVQSA-V3 XMX` (`--slots 1..16`) for Muse-Glimmer-1.5-30B and wires both `B-Line Mini` (`Inkling-2-Mini`) `45 MB` Global `KVQSA` (`--qsa-model`) and `31 MB` Q8 1-Loop `SelfSpecLoRA` (`--selfspec-lora`) directly into `bline-server`:

- **Muse-Glimmer-1.5-30B Multi-Slot `KVQSA-V3 XMX` + SYCL Step Graphs (`src/arch/muse/{kvqsa.hpp,kvqsa.cpp,engine_model.cpp}`):**
  - Removes the `v1.5.0` `--slots 1` restriction via device-side `decode_plan_multi()` (reading `(slot, pos0)` directly from `seg_rec_d`), 2-kernel batched `commit_accepted_batch()` across `N` segments × `13` global NoPE layers, power-of-2 `local_size=32` Xe2 sub-group safety, and SYCL step-graph capture (`XEN_MUSE_KVQSA_GRAPHS=1` default ON, `qsa=1`, preserving `if (i4_on && !use_trained)` and `--qsa-model` OFF invariance).
  - **Single-Card `1× B70` `1M` (same `1,000,000`-tok prompt as `v1.5.0`, `--slots 1`, `--kv int4`, `DBlaze-P8`):** **`101.74 tok/s` (`T=1.0`, `1.86×` / `+86.0%` vs `v1.5.0` `54.70`)** and **`189.32 tok/s` (Greedy `T=0.0`, separate)** in **`21.85 / 21.72 GiB`** resident VRAM (`NIAH PASS`; verified on `1× B70`, within `24 GB` B60 VRAM envelope; not yet benchmarked on physical B60); `256K` Host-RAM **`70.89` (`T=1.0`) / `96.49 tok/s` (`T=0.0` Greedy, `2.43×` vs `v1.5.0` `39.65`)** in `17.37 GiB`.
  - **Multi-Slot `2× B70` `8 × 120K` (`960,000` live KV, `--slots 8`, `--kv int4`, `DBlaze-P8`, `8/8` NIAH PASS):** Host-RAM Global KV (`XEN_MUSE_KV_HOST=1`, `10.59 GiB/card`) **`418.73 tok/s` (`T=1.0`, `1.46×` / `+46.0%` vs Dense Host-KV `286.77`, and `+48.1%` vs Dense GPU-VRAM `282.68` while saving `-0.88 GiB/card`)** and **`720.39 tok/s` (Greedy `T=0.0`, `1.43×` / `+42.8%` vs `504.44`, `99.1%` of GPU-VRAM `KVQSA` speed)**; GPU-VRAM (`12.42 GiB/card`) **`323.79 tok/s` (`T=1.0`, `+14.5%`)** / **`726.77 tok/s` (Greedy `T=0.0`, `+25.6%` vs `578.52`)**; Plain `--drafter 0` `C=8 T=0.0` **`124.56 tok/s` (`+6.4%` throughput; `18.87 vs 21.18 ms/step` = `1.12×` step speedup)**.
- **`B-Line Mini` (`src/arch/inkling2/`) Native `45 MB` Global `KVQSA` (`--qsa-model`, `--qsa-topk 512|1024`):**
  - Wires per-instance 8-visit global `KVQSA` (`inkling2_kvqsa_global.safetensors`, `+0.092 GiB` @ `64K–128K`, `+0.158 GiB` @ `256K`) with SYCL step graphs and multi-slot support (`1× B70`, `bline-mini-nvfp4-mxfp8-q8`): `64K` Plain **`45.15` (`+25.0%`) / `46.78` (`+28.5%`)**; `128K` Plain **`46.49` (`1.56×`, `+55.6%`) / `46.64` (`1.56×`, `+56.0%`, `NIAH PASS`)**; `128K` + `DFlare` **`46.40` (`T=1.0`, `2.06×`, `+106.1%` vs Dense `22.51`) / `79.32` (Greedy `T=0.0`, `2.68×`, `+167.6%` vs `29.64`, `NIAH PASS`, `18.66 GiB`)**; `256K` Plain **`45.84` (`2.09×`) / `46.15` (`2.10×`, `NIAH PASS`, `19.35 GiB`)** (flat `45.15–46.78 tok/s` across `64K–256K`); multi-slot `C=4 @ 32K` (`128K` live) **`75.14 tok/s`** agg, `4/4` NIAH PASS (`18.40 GiB`).
- **`B-Line Mini` (`src/arch/inkling2/`) Native `31 MB` Q8 1-Loop `SelfSpecLoRA` (`--selfspec-lora`):**
  - Packs `adapter_model.safetensors` (`30.93M` params) to `31.39 MiB` Q8 (`19.3×` smaller than `606.35 MiB` `mtp.safetensors`, total VRAM delta `+51–56 MiB` = `8.4×` smaller than `+454 MiB` `DFlare-i4`) with fused pair projections, in-graph confidence argmax, cached Prelude `L0..5` state reuse, and 20-visit local KV snapshot/restore.
  - Verified on `1× B70` (Copy OFF; compact `B580` packs enforce `< 11.4 GiB` resident VRAM; physical B580 throughput scales with memory bandwidth): `bline-mini-b580-iq2s` `64K` **`49.26` (`T=1.0`) / `52.87` (Greedy `T=0.0`) in `10.62 GiB`** (`< 11.0 GiB`), `128K` **`49.50` (`+1.8%`) / `52.63` (`+7.9%`) in `11.15 GiB`**; `bline-mini-b580-iq2s-mix` `128K` **`51.06` (`+7.7%`) / `52.37` (`+10.1%`) in `11.80 GiB`**; Tier-1 `32K` **`51.75 tok/s` (`+25.1%`, `1.25×` vs Plain `41.38`, `NIAH PASS`, `+51 MiB`)** and coexists with `--qsa-model` (`46.76 tok/s`, `+13.0%`, `NIAH PASS`, `+119 MiB` = `+51 MiB` SelfSpec + `+68 MiB` `32K` KVQSA). Disclosure: on `24–32 GB` cards at short context (`32K` 8-prompt chat: Plain `56.20`/`56.41` vs SelfSpec Copy-OFF `53.86`/`56.22` & Copy-ON `57.35`/`58.68`, `8/8` `prefix64` parity), `DFlare` remains the short-context speed leader (`77.5–89.6 tok/s`) while `SelfSpecLoRA` wins on `12 GB` VRAM headroom (`+51–56 MiB`) and `32K+` contexts.
- **Verification Gate:** `0` warnings on touched files, `0` ESIMD payloads `> 512 B` (`1,736` server kernels max `496 B`; `410` XL kernels max `284 B`), `106/106` host `ctest` PASS, `569/569` `muse-host` PASS, `test_inkling2_iq_host` PASS, `0 MISSING` Cookbook Audit across all 6 archs, `test-docs` `39/39` + `test-recommend` `201/201` + `test-oneapi-version` `30/30` PASS, `5/5` DeepSeek `VERDICT: PASS`, `FAULT_DELTA = 0`.

## v1.5.0 — B-Line Mini (Inkling-2-Mini) + B580/B50 Compact Tiers, Muse 1M `KVQSA-V3 XMX`, Cross-Model DeepSeek Engram Grafts & PRs `#81`/`#88`/`#96`/`#97` (22 Dec 2026)

Major flagship release adding a brand-new native looped-transformer architecture (`B-Line Mini` / `Inkling-2-Mini`) with bare-metal 12 GB B580 & 16 GB B50 compact IQ kernels, `1M`-context `KVQSA-V3 XMX` sparse attention for Muse (including single-card `1× B70` `1M` in `21.85 GiB`), stable opt-in cross-model DeepSeek Engram grafting across 3 architectures (Muse, NemoChonk, B-Line Mini), 4 community performance PRs (`#88`, `#96`, `#81`, `#97`), and the live-reported `--engram-graft --copy-lookup 1` verify-batch fix:

- **New Architecture — `B-Line Mini` (`src/arch/inkling2/`, `thinkingmachines/Inkling-2-Mini` 26B-A3B Looped MoE):**
  - Native C++20/SYCL/ESIMD looped transformer (6 Prelude + 12×3 Loop Core + 6 Coda = 48 visits) with Wave-2 cooperative-SLM prefill (`1.80×`), single-kernel subgroup-16 short-conv (`8.15×`), XMX `dpas<8,8>` QR (`3.80×`), GPU-resident `DFlare` (`3.83×` faster, sharing `lm_head` to save `-463 MiB` VRAM), deterministic `build_expert_bins` for `total_rk <= 256`, and zero-flag defaults (`1× B70` `T=1.0, p=0.95` Copy-OFF **`77.5–81.0 tok/s`**, Greedy `T=0.0` **`89.4–89.6 tok/s`** beating vLLM `84.7` OOTB, `4K` prefill **`2,206 tok/s`**, `32K` **`1,966 tok/s`**, `128K` **`1,230 tok/s`**, `C=8` **`142–145 tok/s`**, `Top-5 KL = 0.00032` `int8` / `0.00253` `int4`; note: zero-flag `depth=5` is the speed default with `0/10` full-512-tok greedy string match vs Plain, while `depth=3` gives `7–8/10` at `64.4–64.9 tok/s`).
  - **Compact GPU Tiers (`1× B50 16 GB` & `$249 1× B580 12 GB`):** Native SOA-16 tile repack + pre-converted BF16-XOR LUT `IQ3_S`/`IQ2_S` ESIMD MoE kernels (`+15% to +52%` Plain decode, `1,191–1,200 tok/s` `4K` prefill = `95.4–96.2%` of the Milestone-2 `1,247 tok/s` Tier-1 baseline, `87.4–88.0%` `C=8`, `10,240/10,240` LUT & `0.000e+00` `libggml-base` parity) + `--drafter-int4 1` (`+0.445 GiB` total `DFlare` overhead). Verified resident VRAM on `1× B70` (physical `B50`/`B580` throughput scales with memory bandwidth): `T2_b50_iq3s` **`14.87 GiB`** w/ `DFlare-i4 + 256K` (`KL=0.0779`, `5/5` rubric, `3/3` bit-exact), `T3A_b580_mix` **`11.18 GiB`** w/ `DFlare-i8 + 32K` (**`63.85 tok/s` `T=1.0`**) or **`11.34 GiB`** w/ `DFlare-i4 + 64K` (`KL=0.1150`, `5/5` rubric), and `T3B_b580_128k` **`11.22 GiB`** w/ `DFlare-i4 + 128K` (`KL=0.1282`, `5/5` rubric, `3/3` bit-exact).
  - **Post-Loop Coda `L18` DeepSeek Engram Graft:** Split-graph SYCL overlap across all 42 visits (`+56.3 MiB` GPU VRAM for `d=2304`, `+0.13 ms/step`, `25/25` bit-exact `alpha=0` on both Plain & `DFlare`, `-0.29%` factual prose PPL, `0W/0L` QA).
- **Muse-Glimmer-1.5-30B `KVQSA-V3 XMX` Sparse Global Attention (`--qsa-model`, `--slots 1`):**
  - Native Xe2 XMX DPAS sparse attention on all 13 global NoPE layers (`211 MiB` clean-room Apache-2.0 adapter): `2× B70` `1M` (`999,999`-tok suite prompt, `--kv int4`) **`77.44 tok/s` `T=1.0` (`1.83×`)** / **`151.50 tok/s` Greedy (`1.87×`)** (`13/13` `2× B70` `v1.5.0` suite NIAH PASS); **`1× B70` single-card `1M` (`1,000,000`-tok suite prompt) uses `21.85 GiB` resident VRAM** (verified on `1× B70`, within `24 GB` B60 VRAM envelope; not yet benchmarked on physical B60) at **`54.70 tok/s` `T=1.0` (`2.57×`)** / **`163.92 tok/s` Greedy (`2.87×`)**, plus Host-RAM global KV (`XEN_MUSE_KV_HOST=1`) **`126.30 tok/s` `T=1.0` (`2.94×`)** at `256K` (`1× B70`), **`85.06 tok/s` Greedy (`3.23×`)** at `512K` (`1× B70`, `11/11` `1× B70` `v1.5.0` suite NIAH PASS), **`158.20 tok/s` (`3.54×`)** at `256K` (`2× B70`), and **`42.26 tok/s` Plain (`--drafter 0`, `4.30×`)** at `512K` (`2× B70`).
  - Also defaults `XEN_MUSE_WIRE_I8=1` on TP2/TP4 weight-split, adds TP2 BCS prefill lane exchange (`7ba389c`/`01f225e`), cached row-max `TpGpuSampler`, and `qwen4` zero-flag DFlash-2 `feat-tap=1, cut=0.0` auto-defaults. Note: in `v1.5.0`, `--qsa-model` accelerates `--slots 1` deep context (`--slots > 1` runs dense attention; `2× B70 C=8 × 120K` = `381.78 tok/s` `T=1.0` in `11.47 GiB/card`, `8/8` NIAH).
- **Cross-Model DeepSeek Engram Grafts (`--engram-graft`) & Live `--copy-lookup 1` Fix:**
  - Stable opt-in clean-room Apache-2.0 Engram grafting across **Muse (L1, `160–165 MiB` GPU VRAM, `d=6656`)**, **NemoChonk (L1, `72.05 MiB` on-disk adapter, `d=3072`)**, and **B-Line Mini (Coda L18, `+56.3 MiB` GPU VRAM, `d=2304`)**, plus 1-command `scripts/make-engram-json.py` building bit-exact `engram-L1.json` directly from the single `model-00047-of-00048.safetensors` donor shard (`35/35` tests PASS).
  - **Live Wild Bugfix (`TreeBridgeBatch::kMaxRows = 512`):** Lifted the hardcoded 64-row cap in `src/engram_graft/utf8_bridge.{hpp,cpp}` that tripped when combining `--engram-graft` with `--copy-lookup 1` (`copy_max_rows=96`), bumped `GraftLayer` `max_rows` to `128` for copy-lookup in `muse/serve.cpp` and `nemochonk/serve.cpp`, and guarded SYCL step graphs with `(!graft_on || rows <= graft->max_rows())`. Live-verified on `1× B70` (`Muse + --engram-graft + --copy-lookup 1 + --slots 4`: `197.6 tok/s` `C=1`, `232.4 tok/s` `C=4`, `4× 8/8` exact lines, `0` errors, `FAULT_DELTA = 0`).
- **Community PRs Merged & Live-Verified (`@gregnetau`):**
  - `#88`: Muse 32-row speculative steps for 5+ streams and `--slots` up to `16`.
  - `#96`: Muse prefix snapshots in pinned host memory.
  - `#81`: `XEN_MUSE_PARTS=1` TP4 layered prefill chunking (`4× B70` 36K prompt alongside 4 decode streams: worst inter-token pause **`852.6 → 394.4 ms` = `2.16×` lower**, 36K prefill **`+20.9%`** faster, mid-prefill cancel `82.1 ms` worst gap).
  - `#97`: `XEN_MUSE_I4_ATTN=1` TP4 integer-code int4 KV attention (`4× B70` `90K` prefill **`+7.3%`**, `30K` **`+3.0%`**, `90K` decode **`+3.4%`**, `8/8` `T=1.0` exact copy PASS; guarded with `!use_trained` so `KVQSA` never conflicts).
- **Verification Gate:** `0` compiler warnings, `0` ESIMD kernels `> 512 B` (`1,829` server kernels max `496 B`), `108/108` host `ctest` PASS, `1,019/1,019` `engram-graft-host` PASS, `2/2` `.sh` + `20/20` `.py` (`2,265/2,265` checks) `tests/install/` PASS, `0 MISSING` Cookbook Audit across all 6 archs, DeepSeek 4.1 Flash `VERDICT: PASS`, `FAULT_DELTA = 0`.

## v1.4.5 — Cross-Architecture Speed Backport, Qwen4 `9,101 tok/s` Prefill & `300+ tok/s` `T=1.0` Decode, Multimodal Tool Images (`#59`, `#77`) & PR `#93` (22 Dec 2026)

Backports our verified `v1.4.4` NemoChonk speed, sampler, interconnect, and long-context engineering across all 6 B-Line architectures (`qwen38`, `qwen35`, `muse`, `nemochonk`, `ds41`, `flint`), adds major new Qwen4 integer-XMX QSA prefill & ESIMD HC kernels, merges PR `#93` (`@glorysdj`), and closes Issues `#59` and `#77`:

- **Qwen4 (`qwen38`):** Integer XMX `u8×s8` QSA prefill attention (`XEN_QSA_PF_XMX=3`), 2D-tiled 256-GRF QSA scorer (`XEN_QSA_PF_SCORE_XL=1`), tile-pruned selector (`2.85×` faster `128K` QSA attention), 256B-coalesced ESIMD `HC` mixers (`XEN_QWEN4_HC_ESIMD=1`), Level-Zero BCS 3-stage `INT8-g32` prefill AllReduce (`XEN_QWEN4_BCS_PREFILL=1`), `INT8-g32` decode wires (`XEN_QWEN4_WIRE_I8=1`), shared `TpGpuSampler`, L2 streaming policy (`DenseL2::stream` + iGPU guard), lossless `--copy-lookup 1`, and `verifies_trees()` fix. Verified on `2× B70` (`9,101 / 8,803 / 8,493 tok/s` `4K/32K/128K` prefill, `+32.6%–34.3%`; `DBlaze-FT` `300.7 tok/s` `T=1.0, p=0.95, top_k=20` & `285.6 tok/s` `T=1.0, p=0.95, top_k=0` `+67.3%` Copy OFF; Greedy `T=0.0` separate `334.4`, `10/10 LL10`; Code-Edit Greedy `--copy-lookup 1` `576.4 tok/s`, `3/3` bit-exact) and `1× B70` (`8,269 / 7,475 tok/s` `4K/128K`, `+46.0%`).
- **NemoChonk (`nemochonk`):** Stacked Wave-3 `GDP_STATE_ESIMD=2` + fused `b.attn_kv` (`239.5 tok/s` `4× B70`, `181.4 tok/s` `2× B70` zero-flag `T=1.0, p=0.95, top_k=0` Copy OFF, `10/10 LL10`), preserving `2× B60` Mixed Pack IQ `cut=0.25` + `dsa_tile` safety (`<= 22.8 GiB/card`).
- **Muse-Glimmer (`muse`):** Zero-flag `DBlaze-P8` defaults (`depth=15, draft_vocab=0`) + shared `TpGpuSampler` (`155.1 tok/s` `2× B70` `+37.5%`, `193.1 tok/s` `4× B70` `2.39×` vs Plain at `T=1.0, p=0.95, top_k=0` Copy OFF; `10/10 LL10`).
- **Qwen3.5 (`qwen35`) & DeepSeek 4.1 (`ds41`):** Hybrid Half-Row Owner BCS `INT8-g32` prefill AllReduce + `INT8-g32` TP2 decode wire (`XEN_QWEN35_WIRE_I8=1`), lossless `--copy-lookup 1`, PR `#82` Tier-2 NVMe `--kv-spill-dir` (`-33.2%` replay TTFT), fail-fast Issue `#76` drafter validation, shared `TpGpuSampler`, and `ds41` `WIRE_I8` + BCS `INT8-g32` peer collectives verified on `4× B70` (`0` bit diffs).
- **Multimodal Tool Images (`#59`, `#77`) & PR `#93`:** Fixed `src/text/chat/nemochonk.cpp` to honor `opt.images` on `role="tool"`, emit special `[IMG]` spans inside `[TOOL_RESULTS]...[/TOOL_RESULTS]`, preserve input order on media-bearing parallel tool batches, and reject `video_url` cleanly; verified live on `2× B70 --vision 1` for both NemoChonk (`#59`) and Muse (`#77`) with new CI host tests in `tests/test_chat.cpp`. Merged Intel contributor `@glorysdj`'s PR `#93` (`gdn: int8 qkvz projection stored as bf16 on the prompt path`).

## Muse-Glimmer-1.5-30B on Arc Pro B70: GPU preview (19 Dec 2026)

The dense 30B model (`muse` arch) now runs on one Arc Pro B70 through the B-Line engine: W4 `ct_zp` g32 projections
and head on the existing XMX kernels (our `muse-text-w4g32` pack, 16.11 GB), a new XMX attention wrapper for the
gated GQA with the [Local, Local, Local, Global] x 13 pattern (sliding window 2048 + full NoPE global, RoPE local
only), new small norm/SwiGLU/softcap kernels, bf16 KV, the checkpoint's chat template. See
`docs/muse-gpu-preview.md` and `RELEASE-NOTES-muse-gpu-preview.md`.

- `src/arch/muse`: `arch/engine_model/serve` (the `muse` engine model + server backend; registry wiring), the
  `gqa_fa` windowed-layer call path (`gqa_attn_fa_muse`, G=16/D=128), `tools/muse-engine` (engine-path
  parity/timing tool), `scripts/build-muse-gpu.sh` (standalone SYCL forward).
- Measured on 1 x B70 (bf16 KV, chunk 256): **1,370-1,410 tok/s prefill at 4K, 1,302 at 32K; 23.7-25.3 tok/s decode**
  at 4K/32K (28-29 short); parity vs the CPU w4g32 reference 24/24 greedy, 66/66 teacher-forced top-1, mean |dlogit|
  0.027 (the W4A16 XMX floor).
- Fixed: windowed layers ran whole groups and left the attention tail partial unset (NaN); they now call
  `attn_fa<FL>` directly, full layers keep the tail split + merge.
- Limits: one card only (no TP2), bf16 KV only (no int8/1M yet), no vision/DFlash-2/MTP/tool parser; w4g32 is a
  plain RTN pack ("capital" -> Italy, identical on CPU and GPU); raw needle 853 tokens PASS, 5,533-token raw prompt
  FAILS; pack not yet on HF.

## NemoChonk on Arc Pro B60/B70: GPU preview (community port, 19 Dec 2026)

NemoChonk-Nano-95B-A7B-Preview (`nemochonk` arch, build with `-DXENITHIUM_NEMOCHONK=ON`, off by default) runs on a
pair of Arc Pro B70 or B60 cards: all 28 expert blocks on the cards (14 per B70) or the 20-block mixed layout, MXFP4
experts via DPAS int8, Gated Delta Net and MQA attention on the XMX path, MTP and prefix cache. The implementation is
**TanWeiXuan's community port** (`nemochonk-b60`, a B-Line branch based on v1.1.3; 88 commits), with 2 x B70
measurements by **deriknel**; we merged it onto main (one conflict in `src/CMakeLists.txt`), fixed the two merge /
device issues below, and measured it on our 2 x B70 pair. See `docs/nemo-gpu-preview.md` and
`scripts/nemochonk/{README,RESULTS}.md`.

- `src/arch/nemochonk`, `include/xenithium/arch/nemochonk`, `src/kernels` additions: the arch, host/worker, GDP
  (linear attention), MQA attention, experts (DPAS int8 + MXFP4), router, wide residual, MTP, serve backend; registered
  under `XENITHIUM_NEMOCHONK` (CMake option) so default builds are unchanged.
- `scripts/nemochonk/`: pinned download + verify (TanWeiXuan's `nemo-nano-b60-int4-v1` release), `prepare.py`,
  `bake_b70.py` (all 28 blocks on two B70s, +12.375 GiB), MTP sidecar preparation, bench jobs + lookup grader,
  placement/prefix tests.
- Two fixes from the merge: the tokenizer's `tekken` flag collided with the CPU preview's `o200k` pre-tokenizer (one
  was renamed; raw-byte lookup for both), and the paired-card check accepts the PCI ids `0xe223` (B70) / `0xe211`
  (B60) for runtimes that report the card by PCI id only.
- Measured on our 2 x B70 pair (octo, 19 Dec): all-28 INT8 dense, FP16 KV: **998.7 tok/s prefill / 66.1 tok/s decode**
  at 512+64; 837.8 / 62.5 at 4096+128; 810.9 / 62.5 at 7680; 762.0 / 58.7 at 32256+512; BF16 dense 904.9 / 46.2 at
  512. Lookups 3/3 at 7,680 and 32,256. The community's 2 x B60 numbers are in `scripts/nemochonk/RESULTS.md`.
- Tests: `xenithium-test-nemochonk-host`, `-gdp`, `-kv`, `-mtp` pass; `-experts` on the real all-28 weights passes;
  `-prefix` with the MTP sidecar passes (depth 1/2/3); `xenithium-test-model` and `xenithium-test-tokenizer` pass;
  `tests/install/test-docs.py` passes.
- Limits: two cards only in this preview (no 1-card/4-card EP4 path yet); text only, one sequence per slot; the
  checkpoint is the community INT4-g128 conversion; `XEN_NEMO_TP_HEAD=1` with `XEN_NEMO_MTP_GPU=1` was ~200x slow on
  our pair (leave TP_HEAD off); INT8 dense is a quality-changing experiment (+1.50 %/+2.02 % BF16, +2.45 %/+1.65 %
  INT8 perplexity vs an approximate MXFP4 GGUF reference on 89 code / 99 prose tokens). Licence: Mistral 5 Ecosystem
  Open-Weight License, weights not re-hosted.

## Muse-Glimmer-1.5-30B: CPU preview (unreleased, M1)

An unofficial text-only CPU/host port of Meta's Muse-Glimmer-1.5-30B (`muse` arch): loader, tokenizer mode and
F32 forward, with greedy decode and a standalone binary; **no Intel Arc kernels, no server path, no vision, no
DFlash-2 drafter** yet. See `docs/muse-glimmer.md`.

- `src/arch/muse`, `include/xenithium/arch/muse`: config (the 52-layer `[L,L,L,G]` pattern), checkpoint reader for
  Meta's INT4 `fractional_q4` (group 256, fp16 scale/offset) and BF16 safetensors, and the host forward (gated
  GQA, 2048 sliding-window local layers with RoPE + NoPE global layers, centered RMSNorm, SwiGLU, tanh-softcapped
  lm_head). AVX2/FMA matvec kernels with runtime dispatch and a scalar fallback.
- `src/text/tokenizer.cpp`: new GPT-4o/o200k pre-tokenizer mode for Muse-Glimmer's `tokenizer.json` (digit runs of
  1-3, ` ?[^\s\p{L}\p{N}]+[\r\n/]*` punctuation runs, `ignore_merges`); golden `tests/data/tokenizer_golden_muse.json`
  (859 cases, 64,793 tokens, 0 mismatches against the HF tokenizer) in `tests/test_tokenizer.cpp`.
- `tools/muse-forward`: `xenithium-muse-forward` (standalone build script; also a CMake target on a full build),
  `ref_dump_hf.py` (reference dumps from Hugging Face transformers) and `llama_dump.cpp` (llama.cpp Q4_K
  reference dumper), `prompts.tsv`; `tests/muse_ref.py` (NumPy reference, tiny fixture, dump comparison);
  `tests/test_muse_host.cpp` + `tests/data/muse` (tiny INT4/BF16 fixtures, golden).
- Parity: BF16 checkpoint vs HF transformers F32 — 480/480 greedy tokens on 10 prompts, all-row mean |Δlogit|
  7.6e-6; INT4 checkpoint vs llama.cpp Q4_K GGUF — 6/10 prompts 48/48, the rest top-2 near-ties (gaps
  0.043–0.090), teacher-forced mean |Δ| 0.097. Details in `docs/muse-glimmer.md`.
- Not verified on cards (none used); the sizing and quant plan for the Arc fast path are in the doc.

## 1.1.0 (unreleased)

DeepSeek-V4.1-Flash-1214 is built in: our compact quant on 4 Arc Pro B70 cards (every expert in VRAM, DeepSeek's Engram tables in RAM), installed with
`scripts/bline-ctl.sh models install deepseek41-flash-1214-iq`, started with `XEN_MODEL_ENV=deepseek41-flash-1214-iq scripts/start-server.sh`, served through the same OpenAI API,
`/ui` chat and agent as every other model, with parallel tool calls. See `docs/deepseek.md`. Nothing changes for the other models.

- `src/arch/ds41`, `src/arch/deepseek41`, `src/kernels/ds41`, `tools/ds41_*`, `docs/ds41`: the DeepSeek-V4.1 engine tree (loader, 4-stage pipeline, CPU experts, Engram, indexer, fused hc, grouped MoE,
  the compact IQ expert kernels behind `XEN_DS41_IQ_LIB`), brought over from the ds41 line; device code is default off or env-switched.
- `tools/ds41_serve`: the engine process (`xenithium-ds41-1214-iq` for the compact quant, `xenithium-ds41-1214` for DeepSeek's own fp4 experts); CMake targets of the same names.
- `RemoteGenEngine` (`src/core/remote_gen_engine.cpp`) + `Backend::make_engine`: B-Line's server fronts the engine process over loopback (`XEN_DS41_ENGINE`).
- Tokenizer: loads DeepSeek's `tokenizer.json` (empty-Sequence normalizer, BOS / EOS / PAD in both vocab and added tokens, its own third Split pattern); ids equal the Hugging Face tokenizer's.
- Chat format `dsv41`: control tokens only are spans of their own (as DeepSeek's `tokenize_prompt`); goldens from the 1214 encoder; parallel-call parser stress.
- Installer and model menu: catalog entry `deepseek41-flash-1214-iq` (needs 4 cards on one PCIe root complex, 206 GiB RAM, about 328 GiB disk; said before anything is changed), `scripts/install-ds41.sh`,
  `scripts/start-ds41.sh`. Our quant is placed from a local folder (`--quant-from`, after you download it from `nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ`) by `scripts/ds41-place.py`; DeepSeek's Engram files are linked from
  your folder or fetched by sha256 from DeepSeek-AI's repository (never re-hosted). The launcher picks 4 cards on one root complex and refuses direct exchange across root
  complexes (`XEN_DS41_P2P=host` by hand only). The preset carries the measured engine switch set (TP4 trunk, 4-way experts, peer exchange, lean memory, Q8 head, DSpark k=3).
- `scripts/ds41-smoke.sh` / `ds41-smoke.py`: the installer's last step: starts engine + server, checks answers, streaming, a tool call, determinism and that drafting gives
  exactly the plain tokens, then stops both. `scripts/ds41-release-doc.py`: the speed and settings tables of `docs/deepseek.md`, copied only from our test logs.
- Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`, `src/server/messages.cpp`): stateless, over the chat path like
  `/v1/responses`, so Anthropic-API coding tools (Claude Code, the `anthropic` SDKs) can use the served model with no proxy: text, images, tool use
  (`tool_use` / `tool_result` blocks, `tool_choice` auto / any / tool / none), streaming events, thinking blocks (`thinking` enabled with a budget /
  adaptive / disabled, `output_config.effort` mapped to the model's efforts). The key check also takes the `x-api-key` header. `max_tokens` past the
  context room or the server's output cap is shortened to it (a stop at the context's end says `model_context_window_exceeded`); a prompt with no room
  left is the API's "prompt is too long". Not served: prefill (a final assistant message), Anthropic-defined tools (web search, bash, text editor,
  computer use), PDF documents, MCP connectors, message batches.
- Host gates: 56 in 1.0.0, 81 now (the DeepSeek ones: tokenizer and chat prompt ids against the reference, parallel tool calls end to end, the bridge, the installer and launcher); what still has to run on cards is listed in `docs/deepseek-card-checks.md`.

## 1.0.0 (13 Dec 2026, Eastern)

B-Line is our modified fork of Niluthon's Xenithium (Apache-2.0). B-Line 1.0.0 folds in the unreleased rc11
candidate and brings together the web chat page, opt-in jailed agent tools, live Metrics and Benchmark tabs,
unified TUI launcher, Windows 11 WSL2 mode, async Tier-2 spill index writes, a one-command installer with its
own downloader and measured model table, a host doctor, prebuilt/Docker packaging recipes, opt-in high-throughput
modes, security hardening, and three community contributions. Everything marked opt-in is off by default; on the
default path, answers match rc9.

### Web UI and chat (on by default)

- **One port for everything:** `scripts/install.sh` runs the web UI and the API on one port by default:
  `http://<host>:<port>/ui` is the dashboard, `http://<host>:<port>/v1` is the API, and `/` redirects to
  `/ui`. `--ui-port` still splits the two and `--no-ui` starts neither. `bline-ctl.sh ui` prints the URL
  and the key file path (never the key).
- **Per-model reasoning effort:** `/v1/models` lists each model's `reasoning_efforts` and
  `default_reasoning_effort`, and the chat page offers them per model in its dropdown.
- **Conversations that stay on your machine:** a sidebar with history, search, rename and delete;
  per-chat system prompt; presets; sampling controls (temperature, top-p, max tokens); a context-window
  meter read from `max_model_len`; one-click Markdown and JSON export; and scrubbed import. On loopback
  binds chats are stored atomically on disk under `$BLINE_HOME/chats/`; on shared non-loopback binds they
  stay in browser-local IndexedDB, so teammates never see each other's chats.
- **Vision and file attachments:** paste, drag or pick PNG/JPEG/WebP images (only when the model reports
  `image` in `architecture.input_modalities`) and UTF-8 text/code files. Images go through a SHA-256
  media cache that checks the Bearer key before any read or write; exports are scrubbed of keys and
  local paths.
- **Strict CSP:** all JavaScript is served from the five allow-listed `/ui/assets/*.js` files
  (theme, app, chat, agent, agent-web) under `script-src 'self'` — zero inline scripts, zero external
  URLs, no `'unsafe-inline'` for scripts.

### Metrics and Benchmark tabs (folded in from rc11)

- **Web page: a Metrics tab.** Live charts of the last 10 minutes (a reading every 2 s) plus a "Last hour" view
  (360 readings of 10 s in bounded memory) and CSV / JSON download: decode speed (all requests and per request),
  prefill next to decode speed (trailing 30 s average), requests running / waiting, requests started and ended per
  second by finish reason, KV cache use, prefix-cache hit rate, engine steps per second, tokens per step with the
  drafter, p50 / p90 / p99 of TTFT, ITL, end-to-end and queue time, prompt and output lengths, each card's power,
  temperature and busy share, and Tier-2 spill saves / restores / index moves and preemptions, with tiles and table
  views (plain SVG, no library, colour-blind checked, light and dark). New read-only `GET /ui/api/metrics` behind the
  API key with a bounded 300-reading ring (`?since=N`), started only when watched and stopping 30 s after the last
  read (zero polling when unwatched).
- **D3-safe multi-GPU polling and histogram accuracy:** `GpuLive.read()` skips D3-suspended GPUs
  (`power/runtime_status == "suspended"`, zero wake), `read_gpu_hwmon()` caches static sysfs discovery for 60 s,
  and `DrmVram` caches DRM fdinfo for 6 s (3x lower kernel BO-walk overhead; live Metrics tab UI CPU ~0.8–1.1%
  with `-0.41%` decode / `-0.69%` step overhead on Arc Pro B70). The `/metrics` endpoint adds
  `vllm:inter_token_latency_seconds`, `vllm:request_time_per_output_token_seconds`, `vllm:request_prompt_tokens`,
  `vllm:request_generation_tokens`, and `vllm:request_success_total{finished_reason}`; `kBoundsItl` adds 1 ms bounds
  from 20 to 50 ms (66 bounds total, keeping every vLLM `le`) and `BatchEngine::spec_step()` merges parallel worker
  ITL observations on the engine thread (fixing the unsynchronized increment race; live M3 p50/p90/p99 match client
  ITL within `-0.08% / +0.07% / -0.27%`, 8/8 histogram invariants `diff=0.0`).
- **Web page: a Benchmark tab.** Runs `xenithium-bench run --suite quick` against the page's own port (about 3 min)
  and displays the headline table (decode, mixes, 1 / 4 / 8 users, prompt reads, decode at 32K, quality, tokens per
  joule). New `GET` / `POST /ui/api/bench` behind the key accepts only `{"action": "start"}` or `{"action": "stop"}`
  (one run at a time; key passed only via `XEN_BENCH_API_KEY` env, redacted from logs; whitelisted headline fields).

### Opt-in agent tools, web, skills and MCP (off by default)

- **Jailed workspace tools:** `bline-ctl.sh agent enable DIR...` allow-lists folders for an agent loop
  in the web page. Plan mode is read-only; Ask mode shows every write as a unified diff and waits for
  Approve/Deny. Every open runs inside a kernel-enforced jail (`openat2` with a fail-closed `O_NOFOLLOW`
  fallback) that hard-denies `$BLINE_HOME`, the key file, `~/.ssh` and friends. Zero tools register and
  every `/ui/api/agent/*` route returns 403 unless the admin enables it in `$BLINE_HOME/agent.json`.
- **Safe web fetch and search:** `web_fetch` and `web_search` block loopback, private, link-local and
  cloud-metadata ranges (including POSIX 1-/2-/3-/4-part shorthand IPv4 literals), pin the resolved IP per
  hop, re-check every redirect (restricting cross-host redirects to approved hosts when `web_allowed_domains`
  is empty and restricting `allow_origin` strictly to hop 0), and require per-host approval in Ask mode.
  Search works key-less through DuckDuckGo's HTML endpoint or an admin-configured SearXNG.
- **Read-only skills:** `$BLINE_HOME/skills/<slug>/SKILL.md` files are validated, loaded and shown as
  toggleable chips; they are never executed as code.
- **MCP client:** a Python-stdlib JSON-RPC 2.0 client for stdio and Streamable HTTP servers that reads
  Claude Desktop's `mcpServers` format; secret-looking environment variables are scrubbed from child
  processes, stdio process groups are cleanly reaped on close, and every tool call goes through Ask
  approval in Ask mode.
- Docs: `docs/agent.md` and `docs/agent-web.md`.

### Engine reliability, Tier-2 spill, WSL2 and 24 GB presets (folded in from rc11)

- **No pause for everyone while the Tier-2 spill index is written:** with Tier-2 KV spill on (`--kv-spill-dir`,
  `XEN_KV_SPILL_DIR`, or the installer's copies), `<spill dir>/index.bin` is now written on its own thread
  (`KvSpillIndexFlusher` in `kv_spill.hpp`) with temporary file, `fsync`, rename, and directory `fsync`, coalescing
  saves without stalling the scheduler thread. Measured on 2 x B70, 16 users with spill on and concurrent NVMe write
  load: 10-second windows with fewer than 150 decode steps dropped from 7 of 116 (rc9) to 0 of 118 (median per-user
  speed 57.4 -> 60.5 tok/s; 28/28 answers identical after restart). Failed index writes keep the last valid index,
  log rate-limited errors, and increment `xenithium:kv_spill_index_write_failures_total`; clean stop (`SIGTERM`)
  writes the final index on the stopping thread with no artificial time cap so parked conversations persist across
  restarts.
- **Windows 11 + WSL2 mode (`docs/wsl.md`):** built on [a Reddit r/IntelArc user's WSL2 report](https://www.reddit.com/r/IntelArc/comments/1ygd7sl/comment/19tunbdefk536/)
  (Arc Pro B60 24 GB under Windows 11 + WSL2 + Docker, Level Zero through `/dev/dxg`, no `xe` driver; not tested by
  us on Windows). Auto-detected via `/dev/dxg` + Microsoft kernel or absent `xe` driver (`util/wsl.hpp`, override
  `XEN_WSL` / `--wsl auto|on|off`): estimates free VRAM from Level Zero total minus tracked allocations and
  `XEN_WSL_VRAM_MARGIN_GIB` (default 1.0 GiB), caps unset context/KV pool at `XEN_WSL_CONTEXT_CAP` (default 131072)
  to prevent silent spill into shared system RAM, runs an internal 1-token idle keep-alive (`XEN_WSL_KEEPALIVE_S`,
  default 30 s in WSL2 mode) with mismatch detection (`xenithium:idle_keepalive_mismatches_total`), adds a
  punctuation-repeat garbage guard (`xenithium:garbage_replies_total`), and auto-adds `compose.wsl.yaml` in
  `scripts/docker.sh`.
- **One 24 GB card presets:** `qwen4-35b-a3b-24gb` (text) and `qwen4-35b-a3b-24gb-vision` for Arc Pro B60
  (128K context/KV pool, 4 slots, `XEN_RESERVE=1.6`, hot-expert ceiling 9,500 text / 8,500 vision), selectable via
  `PRESET=qwen4-35b-a3b-24gb scripts/b70/serve-1card.sh`.
- **Optional DBlaze-FT drafter documentation:** documents `nxtlvltech/DBlaze-FT-Qwen4-35B-A3B` (Apache-2.0, weights
  on Hugging Face, none in this repo; retrain of RadixArk's `Qwen4-35B-A3B-Dflash2` on Qwen4 answers to NVIDIA's
  public `Nemotron-Agentic-v1` and `Nemotron-Post-Training-Dataset-v2` CC BY 4.0 datasets). Drop-in via `DRAFTER=`
  / `XEN_DRAFTER_MODEL` with `--drafter-feat-tap 1`; RadixArk's drafter remains the default. Measured on 2 x B70
  (BottleCap ThinkingCap int4, 1 user): +14.7% agent conversations (314.5 -> 360.7 tok/s), +17.0% tool calls
  (335 -> 392), +6.1% short thinking-off, flat on thinking-on chat/code/maths/prose and sampled bench; +11.3% stock
  Qwen4 and +8.2% Swift agent work; rc9 chart re-measure -0.9% to +3.3% (within noise; 16-user alone 1,075 vs 1,078
  tok/s); byte-identical replies (`docs/drafting.md`).

### Installer, CLI, updater and doctor

- **Step 1 model table with measured speeds (`scripts/bline-recommend.py`, `scripts/data/expected-speed.json`):**
  after detecting cards and RAM, Step 1 displays fitting models with measured tok/s for that exact card type and
  count plus their documented source (unmeasured combinations read "not measured", never estimated); Enter picks
  the default.
- **Native downloader (default):** models and drafters are fetched by `scripts/bline-fetch.py` — Python
  standard library only, no `pipx` or `hf` install required — with progress and ETA, resume, mirror
  fallback and a sha256 check of every file. `--downloader hf` keeps the old route.
- **`bline-ctl.sh doctor [--live|--json]`:** read-only host and server diagnostics (driver, cards, VRAM,
  ports, key file, `/health`, common fixes); works with or without a layout. `bline-ctl.sh -h`, `--help`
  and `help` print the full usage.
- **Update with live progress:** `bline-ctl.sh update` streams the build output and keeps the layout's
  environment (`XEN_ONEAPI`, `XEN_DNNL_ROOT`, …) across the upgrade.
- **Fits more machines:** per-TP VRAM fit in the model picker, small-card support (`--small-cards` for
  Arc B580 12 GB, B570 10 GB and B50 16 GB), low-RAM 32 GB desktops, Qwen3.8-Flash-Next wired into the
  catalog at pinned revisions, and the DFlash2 drafter licence note updated (RadixArk, Apache-2.0).
- **`xenithium-launch`** is built by `scripts/b70/build.sh`, and the Docker image runs the full host
  test gate (`ctest -L host`, no exclusions).

### Prebuilt engine tarballs and Docker image

- **Prebuilt engine tarballs (`docs/releasing.md`):** `scripts/b70/build-release.sh` takes `--variant`
  (default `bmg`, unified B70/B65/B60, or `b60` for `e211`-only) and `--pci-ids` (default `e223,e222,e211`), writes
  `<out-dir>/SHA256SUMS` listing every tarball in the output dir, and records `BLINE_GIT_DESCRIBE`.
  `scripts/install.sh` checks compatibility at the start of step 2: when a published pin fits this host, step 2
  installs the runtime libraries only (`scripts/install-deps.sh --runtime`: oneAPI 2026.2 runtime without compiler
  plus `libze1`, alongside NEO 26.44) and skips build tools and `ze-loader` source compile. For 1.0.0,
  `scripts/data/engine-release.json` ships with the honest unpublished `PLACEHOLDER` pin (no prebuilt engine tarball
  is published yet), so `bline-engine-fetch.py` refuses it strictly (accepts shape only with `--allow-placeholder`),
  and `install.sh` prints `no prebuilt engine published yet` and compiles cleanly from source until CI publishes
  icpx-built tarballs.
- **Prebuilt Docker image and release CI (`docs/docker.md`):** `compose.yaml` defaults to
  `ghcr.io/nxtlvlyt/b-line:v1.0.0` (`XEN_IMAGE` overrides); `scripts/docker.sh pull` fetches it once published, and
  `scripts/docker.sh build` builds locally right away. `scripts/docker.sh --profile ui up -d` adds the hardened `ui`
  profile service (loopback-only port, read-only API key, `devices: []`, `python3` in runtime deps, `./.bline-home`
  pre-created owned by your user). `docker/Dockerfile` ships `LICENSE` and `NOTICE` plus OCI labels
  (`org.xenithium=1` kept) and runs all host tests as a hard gate. `ci/release-artifacts.yml` (staged under
  `ci/` for 1.0.0; it lands in `.github/workflows/` in a follow-up alongside prebuilt downloads) packs
  `bmg` and `b60` tarballs, verifies `SHA256SUMS` and manifests, builds the image, and pushes GHCR images on `v*`
  tags when CI is enabled. Tests: `tests/install/test-docker.py`, `tests/install/test-prebuilt.py`,
  `tests/install/test-install.sh`.

### Unified TUI launcher and Chat tab

- **B-Line unified mode (`docs/launcher.md`):** `bline-ctl.sh launch` (plus `--dry-run`) and `scripts/launch.sh`
  open `xenithium-launch` against `$BLINE_HOME/layout` and `$BLINE_HOME/copies.env` (`--env`, `--standalone`, or an
  explicit `--bline-home` keep standalone behavior); `s` saves layout-owned keys atomically to `layout` (including
  front-door port updates without moving single-copy backend ports onto the UI port) without duplicating them into
  `copies.env`, and `r`/`x` drive `bline-ctl.sh start`/`stop`.
- **Re-enabled Chat tab (`3`) and `status --watch`:** Chat tab (`1`-`4`: Settings, Logs, Chat, Benchmark) streams
  conversations using Bearer auth read from the key file (never displayed or logged) and the served model field;
  `bline-ctl.sh status --watch` redraws status periodically. Tests: `launch` host gate (`44` `bline:` checks),
  `tests/install/test-tui-unify.sh`.

### Documentation and Connect your tools

- The README opens with a 3-step Quick Start on the first screen, the reunited Qwen4 results table, the
  Documentation Index, and new community Replications rows (including issue #20 by `mike-kfed` with 34/34 quality
  checks and issue #6 community rows by `ufaf0052` in `docs/b70-cookbook.md`).
- New `docs/connect.md`: copy-paste setups for Codex CLI, OpenCode, Cline, Continue, Open WebUI, Aider,
  Claude Code (through a local Anthropic-to-OpenAI proxy), Python and `curl` — the key stays in the key
  file, never in URLs or logs. The `/ui` Setup tab points at it.
- `scripts/bline-ctl.sh connect` wires a coding tool to this install in one command (`connect list`, `codex`,
  `opencode`, `continue`, `cline`, `aider`, `openwebui`; `--dry-run` by default, `--write` or `--check`): it prints
  the snippet and the launch line and never prints or writes the raw API key. The `/ui` Setup tab carries the same
  tools as copy-paste cards (Codex CLI, OpenCode, Continue, Aider).
- Broken internal links and stale references (rc8/rc9 wording, dead anchors) are fixed;
  `tests/install/test-docs.py` checks them all.

### Opt-in high-throughput engine modes (all off by default)

- **17 to 32 slots on one or two cards (`XEN_SLOTS_WIDE=1`, off by default):** raises total throughput at high
  concurrency at the cost of slower per-user speed above 16 streams (drafting turns off above 16 active streams).
  Requires `XEN_STEP_ROWS=32` (refused with 16-row steps or >32 slots; ~0.10 GiB/slot/card on 1 card, ~0.05 on 2).
  Measured (12 Dec, Arc Pro B70, rc9 vs flag): 2 cards 1,178 -> 1,248 tok/s total at 32 users (+5.9%), 1 card 810 ->
  850 (+4.9%). Also exposed in `xenithium-launch` under Capacity & memory.
- **Test-time MoE top-k (`XEN_MOE_TOPK` / `--moe-topk N`, qwen38):** route with N (1..16) experts per token instead
  of the checkpoint's default, with `XEN_MOE_TOPK_NORM=token_alpha` rescaling routed weights per token (arXiv
  2612.13386, Eq. 4). Opt-in only (1 card k=4 + `token_alpha` measured 1,040 vs 866 tok/s at 16 users thinking-off,
  trading longer thinking / slightly lower accuracy; k=8 remains the default).
- **Confidence rows and wide layouts (`XEN_CONF_LOGIT_BINS=1`, `XEN_CONF_ROWS_WIDE=1`):** bins the acceptance table
  on `logit(q)` and lets 9–16 streams draft 3 rows each on 32-row steps. Combined with `XEN_SLOTS_WIDE=1` and
  `XEN_MOE_TOPK=4` + `token_alpha`, measured 1,512 tok/s at 32 users on 2 cards (+16.7% vs 1,296 default) and 1,145
  tok/s at 32 users on 1 card (+29% vs 888). Graph VRAM floor limits long-context pre-record when enabled.

### Security hardening and reliability fixes

- **Authenticated loopback HTTP hardening:** `scripts/bline-connect.py`, `scripts/bline-doctor.py`, and
  `scripts/bline_update_lib.py` use a no-proxy, no-redirect HTTP opener so `HTTP_PROXY` or 3xx redirects can never
  receive a Bearer API key; backup files open with `O_CREAT | O_EXCL | O_NOFOLLOW` mode `0600`; IPv6 URLs are
  bracketed; `bline-connect.py continue --write` preserves YAML structure across 0-/2-/4-space indents, nested
  `models:`, empty `models: []`, and comments.
- **Clean shutdown and child reaping:** `bline-router.py` / `bline-ui.py` `SIGTERM` shuts down active agent turns
  and reaps `_RegexMatchWorker` processes; MCP `StdioTransport.close()` reaps process-group grandchildren on clean
  EOF; `_check_regex_safe()` fixes false positives/negatives and broken-pipe silent-zero errors in `grep_text`;
  brand-new chats assign `chat_id` on Turn 1 so per-chat web approval does not prompt twice; `/ui/api/status`
  polling runs only while the Status tab is active and uses D3-safe GPU hwmon reads.
- **Test-suite stability:** `xenithium-test-moe` accepts bf16 rounding-midpoint flips verified against router scores
  (`route-flip-host`, 1899/1899 PASS on 2 cards); `test-update-core.py` is deterministic (20/20); the `bench` host
  gate handles containers where `HOME` basename differs from the login name (issue #6, `ufaf0052`).

### Community contributions

- **Opt-in API output token cap** (`XEN_MAX_OUTPUT_TOKENS` / `--max-output-tokens`, "Max output" in the
  launcher): caps generated tokens, reasoning included, for Chat Completions, Responses and Completions;
  `0` disables the cap; `/v1/models` reports it when enabled. PR #19 by **Tan Wei Xuan (`TanWeiXuan`)**.
- **`--default-thinking` / `XEN_DEFAULT_THINKING`:** what a chat request that names no thinking field gets —
  `off` answers straight away, `low` / `high` / `xhigh` thinks at that effort (the flag wins over the
  environment variable, and a request's own field wins over both). PR #23 by **Derik Nel (`deriknel`)**.
- **`XEN_DEPS_DEBS` Docker build-arg:** reuse pre-fetched locked PPA `.deb` files in container builds
  (Podman only — `docker build` has no `--volume`); it covers the locked PPA `.deb` files only. PR #24
  by **Niklas Lönn (`nilo85`)**, including follow-up documentation commit `5ed832c`.

### Credits

- **Community PRs & reports (1.0.0 and earlier):** **Tan Wei Xuan (`TanWeiXuan`)** (PR #19, opt-in API output token
  cap); **Derik Nel (`deriknel`)** (PR #23 `--default-thinking`, earlier PR #13 and issue #12); **Niklas Lönn
  (`nilo85`)** (PR #24 and follow-up `5ed832c`, `XEN_DEPS_DEBS`); and earlier contributors already listed in the
  rc sections below including **bodogfoo** (PR #17, issue #15), **Archmonger** (PR #8), **ufaf0052** (issue #6),
  **dzbodula** (issue #11), **mike-kfed** (issue #20), and the author of the
  [Reddit r/IntelArc WSL2 report](https://www.reddit.com/r/IntelArc/comments/1ygd7sl/comment/19tunbdefk536/).
- **Upstream & model/dataset credits:** **RadixArk** (Apache-2.0): `Qwen4-35B-A3B-Dflash2` base drafter;
  **NVIDIA** (CC BY 4.0): public datasets (`Nemotron-Agentic-v1`, `Nemotron-Post-Training-Dataset-v2`) used for the
  optional DBlaze-FT drafter; **BottleCap** (Apache-2.0): ThinkingCap checkpoint used in drafter measurements;
  **the Qwen team**: `Qwen4-35B-A3B` (Apache-2.0) and `Qwen3.8-Flash-Next` (`qwen-community-1.0`); **Intel**
  (AutoRound `Qwen3.8-Flash-Next-W4A16-AutoRound`); **Inco AI** (Apache-2.0, `Qwen3.8-Flash-Next-DFlash2`);
  **Xe Serve** (Apache-2.0, small-card RAM-expert idea); **Julius Brussee** (Apache-2.0, `/caveman` voice).
- **Strata / Niko1221** (MIT, `github.com/Niko1221/Strata`): UX ideas adapted for the chat core (atomic
  file-per-chat persistence with revision-conflict backups), the SHA-256 auth-gated media cache, and the
  opt-in agent and skills UX (pre-execute approval gate, loop guards, polite-search pacing, "Used skill"
  badges, secret scrubbing). Strata's own stack is deliberately not copied.
- B-Line is **our modified fork of Niluthon's Xenithium** (Apache-2.0); upstream and Niluthon have not
  contributed to or endorsed any of it.

## rc9 (Dec 2026, Eastern, unreleased): Tier-2 reload fix (a session could be restored from another one's saved state), spill index across restarts, media input fixes

With KV spill off and no image or video input, rc9 gives the same answers as rc8. With spill on, a reload from disk now
always continues the conversation's own saved state.

- Engine, fix: a Tier-2 (disk) reload restores the record it chose, never the next one in the index. `place()` chose a
  saved record by its place in the spill index and reloaded it only after evicting the parked sequences it needed room
  from. Each eviction saves a record first, and once the index holds `--kv-spill-records` records (default 64) every
  save drops the least recently used one, which moves the records behind it down one place: the reload then took the
  record after the chosen one, another conversation's state. When that state's position was inside the new prompt, the
  request was answered over the other conversation's context, silently (another user's context on a shared server).
  When it was past the end of the prompt, the request never finished its prefill: every loop it read past its prompt,
  everyone else ran at about a quarter of their speed while its KV grew towards 1M positions, and it ended in `the
  prompt outgrew the KV capacity` (the server exited on rc7.1 and older; rc8 reran it from token 0, counted as a
  preemption) or a SIGSEGV in `Model::pf_start`. Present since the Tier-2 tier came in (the first B-Line commit, 4 Dec
  2026: every tag from rc2 to rc8 and the Qwen3.8 preview) whenever spill is on (`--kv-spill-dir`, `XEN_KV_SPILL_DIR`,
  or the installer's copies, which turn it on by default) and the record bound is above 0. Now every index record has a
  stable id; the reload finds the chosen record by id (it is kept from being the one dropped meanwhile), checks that it
  continues the prompt, and otherwise takes another record that does, or the cold prefill. New counter
  `xenithium:kv_spill_index_moved_total` and one log line (`moved in the index`) per reload whose record had moved.
  Host gate `spill-reload-host` (the shift with the wrong record inside and past the prompt, and a soak with
  preemptions; unfixed it gives a wrong answer and, under AddressSanitizer, the read past the prompt in the production
  stack).
- The Tier-2 spill index survives a restart (PR #17, bodogfoo; issue #15): it is kept in `<spill dir>/index.bin`
  (CRC-checked, written to a temporary file with mode 0600, `fsync`ed and renamed after every save) and read at start;
  records whose files are gone are dropped; a different model, bake, KV format, card count, drafter or spill layout
  drops the index and deletes the old records. On a clean stop the conversations parked on the cards are written first,
  for at most 20 s. The `xenithium:kv_spill_bytes` gauge is right from the start (deriknel). Developers: bump
  `KvSpill::kLayoutVersion` on any change of the KV or snapshot layout on disk, so an older `index.bin` is dropped.
- Media input (PR #8, Archmonger; field testing by deriknel):
  - Images in formats other than PNG and JPEG (WebP, GIF, BMP, TIFF, ...) are decoded through ffmpeg when it is
    installed (`--vision-ffmpeg`): a probe reads the size first (an image over the pixel cap is refused before
    decoding), the demuxer is chosen from the file's bytes and only the `file` protocol is allowed, with a 120 s and
    512 MiB bound. The 400 for an unreadable image says what the server takes and why the fallback refused it.
  - `input_text` and `output_text` content parts are accepted like `text`.
  - `GET /v1/models` lists `architecture.input_modalities` from the real media gate (`video` only when ffmpeg and
    ffprobe were found).
  - A request whose images or video need image rows held by running requests waits up to 10 s for them instead of
    getting 503 at once; a request never waits on rows it holds itself.
  - Request body cap: `--max-body-bytes N` / `XEN_MAX_BODY_BYTES` (default 64 MiB, `-1` = no cap, with a warning);
    the router's cap is `XEN_ROUTER_MAX_BODY` (default 256 MiB). The API key is checked before the body is read.
- Docs: `docs/server-env.md` "Tier-2 KV spill on disk" (the settings, restarts, the folder as user data, the reload by
  id); `docs/install.md`: the spill folder is safe to clear while the copies are stopped (it said at any time);
  `docs/troubleshooting.md`: the symptoms of the reload bug, the check and the stopgap; `SECURITY.md`: "Fixed issues".
- The prebuilt engine pin stays `PLACEHOLDER` (rc9 changes the engine again): installs and updates compile.

## rc8 (Dec 2026, Eastern, unreleased): the oversized-prefill crash fix, issue #6 follow-ups, background spill saves by default

With KV spill off (the default of the serve scripts) and no request hitting the new error path, rc8 gives the same
answers as rc7.1.

- Engine: a prefill call that the model refuses because the slot's KV would pass its capacity no longer ends the
  server. Before, the exception left the engine thread and the process exited (`server: qwen38 model: the prompt
  outgrew the KV capacity`), taking every running request with it. Now only that request is handled: when its prompt
  fits a slot it runs again from token 0 with the prefix cache off for it; when it cannot fit it fails alone with
  HTTP 400 naming the capacity and the prompt's tokens (an SSE error event for a stream). The admission refusal says
  the counts too and carries 400. New `/metrics` counters `xenithium:kv_state_retries_total` and
  `xenithium:kv_capacity_errors_total`. Host gate `kv-outgrew-host`.
- `scripts/install-deps.sh`: a run that stops before the packages are installed (Ctrl-C, a failed fetch, a failed apt call) removes
  what it added (the PPA / oneAPI source list and keyring, the priority-1001 pin file; an earlier pin file is put back). Once the install call has
  finished they stay. (issue #6)
- `scripts/bline-ctl.sh`: `stop --restore-clocks` and `restore-clocks` put the card minimum clocks and PCIe policy back to what
  the installer saved (sudo). A plain `stop` (also restart, the systemd unit) leaves them raised and says so. (issue #6)
- Tier-2 KV spill saves run on the background writer by default wherever spill is on: `scripts/b70/serve-1card.sh`,
  `serve-2card.sh` and `serve-smallcard.sh` set `XEN_SPILL_BATCH=1`, `XEN_SPILL_ASYNC=1` and `XEN_SPILL_STAGE_MIB=2048`
  when `--kv-spill-dir` (or `XEN_KV_SPILL_DIR`) is given, and `bline-ctl.sh` does the same for its copies (issue #6);
  `serve-qwen38.sh` already turned the writer on. These are our production values; measured on 2 x B70: the time one
  save held the scheduler 930 -> 170 ms on average. `XEN_SPILL_ASYNC=0` is the old synchronous save. The settings are
  now in `docs/server-env.md` and in the launcher (`xenithium-launch`, Diagnostics).
- The prebuilt engine pin (`scripts/data/engine-release.json`) is `PLACEHOLDER` again: it named the engine built from
  `bline-rc7`, which does not have the crash fix above, so an rc8 install or `bline-ctl.sh update` on a matching machine
  would have downloaded the old engine. Until an engine built from rc8 is published and pinned, step 3 and the update
  compile. The rc7 pin is kept as a test fixture (`tests/install/engine-release-rc7.json`) for the real-pin checks.
- `scripts/install.sh --host 0.0.0.0` with a single copy: the copy now listens on 0.0.0.0. Before, it was given the
  health-check address (127.0.0.1), so the option did not open a single copy to the network (copies behind a router
  were not affected: the router listens on `--host`). Health checks still go to 127.0.0.1.
- Docs: "Reach the API from another computer" in `docs/install.md` (the layout file's `host=` / `copy_host=` lines win
  over the script defaults) and a pointer in `docs/troubleshooting.md`; the one-card 8-bit numbers measured on rc7.1
  (10 Dec 2026: 152 tok/s for 1 user, 186 for 4 users, 171 for 16; 4,638 experts on the card) in README,
  `docs/qwen4-quant.md`, `docs/install.md`, `docs/SMALLCARD.md`, the installer's messages and the model catalog.

## rc7 (Dec 2026, Eastern, unreleased): prebuilt engine path, native downloader with import-local, community rows

Nothing below changes what the server answers. Defaults: step 3 uses the prebuilt engine when the pin matches your machine (`rc7-pin`: the engine built from the tag `bline-rc7`, asset `bline-engine-v0.7.0-rc7-linux-x86_64-bmg-neo26.44.tar.gz`, sha256 `71d8f9c7ada9be7f8659c7226a4a5933d7d3e5a6a6e1046043cff023c4c9d3f2`) and compiles otherwise; the model download is still the Hugging Face tool.

New:

- Prebuilt engine (`docs/install.md` "Prebuilt engine", `docs/releasing.md`): a reproducible packer (`scripts/b70/build-release.sh`: fixed modes and umask, `SOURCE_DATE_EPOCH`, files list equal to the manifest, a dry run that builds nothing; `dist/` is git-ignored), a pinned manifest (`scripts/data/engine-release.json`) with 64-hex sha256 validation, and `scripts/bline-engine-fetch.py` (https only, size-capped, sanitised tarball name, safe extraction, sha256 of the tarball and of every file, atomic swap). `install.sh` step 3 uses the prebuilt engine when the pin matches this machine (NEO compute runtime and oneAPI versions, CPU, kernel, glibc, GPU), else compiles; `--build-from-source` forces the compile. `bline-update.py` already knew this path and now finds a working fetcher.
- `scripts/bline-fetch.py` and `scripts/data/mirrors.json`: downloads with progress and ETA, resume, mirror fallback, sha256 per file and git-LFS pointer refusal; `import-local` reuses model files already on disk with a mandatory size pre-filter before any hashing (a sizes list ships for the 4-bit model). `install.sh --downloader native`, `--import-dir DIR`, `--mirror NAME`, also passed on by `bline-ctl.sh models install`.
- Docs: the community results of issue #9 (HP Z6 G4, 2 x B70: rc2, rc3, rc4 on int8 and rc3 on int4, quality 100 % in 10 runs, needles at 32k / 128k / 250k, PCIe Gen3 x16) in the cookbook; `docs/fast-preset.md` now says the preset was measured safe for everyday questions on Qwen4 only and costs accuracy on Qwen3.8 (248 right against 263; math -12, everyday -3).
- Tests: `tests/install/test-prebuilt.py`, `tests/install/test-fetch.py` and two new sections of `test-install.sh`, all on fake servers on 127.0.0.1.

## rc6 (Dec 2026, Eastern): opt-in fast preset, install fixes, 32 GB and chipset-slot fixes, troubleshooting page

With the preset off (the default) rc6 gives the same answers as rc5 on the cards (smoke: greedy items and the thinking-budget cases identical). Nothing below is on unless said.

New:

- Opt-in "fast" preset: `"preset": "fast"` on a chat request, or `XEN_PRESET_DEFAULT=fast` / `--preset-default fast` for the server. It halves the thinking budget in force and puts a short voice text in front. Never on a tool turn, never over a request's own system or developer message (unless the request sends `"preset_with_system": true`). Off by default. Measured numbers and the math loss are in `docs/fast-preset.md`. The voice text is the `/caveman` skill of Julius Brussee (Apache-2.0; NOTICE).
- `docs/troubleshooting.md`, linked from the README and `docs/install.md`.
- Community results for issue #6 (B60 24 GB, 2x B70) and issue #11 (2x B65, 32 GB desktop) in the cookbook, credited to the testers.

Fixes:

- `install-deps.sh` keeps a newer installed GPU runtime instead of pinning it down to the lock; fetching locked packages is bounded (`XEN_DEPS_FETCH_BUDGET`, default 120 s) and then names Intel's apt route; `--allow-downgrade` (`XEN_DEPS_DOWNGRADE=1`) replaces it on purpose (ufaf0052, #6).
- `install.sh`: the optional ASPM and clock steps say what they need when the write is refused (ufaf0052, #6). The low-RAM choice now comes before the RAM check, and a failing RAM check in `--dry-run` is a warning (dzbodula, #11).
- `check-pcie-topo.py`: a chipset-attached card gets no peer recommendation, with what to try instead (deriknel, #12). Docs explain the x1 reading in `lspci`.
- Host-staged two-card mode (`XEN_P2P_MODE=host` with `XEN_PF_SEL_OWNER_TP2=1`): the selection flag lines were built for four cards only, so the first long prompt on two cards threw. Fixed, host-tested, not yet run on two cards (deriknel, #12).
- A peer mailbox that cannot be made resident now names the two cards and their link and says what to try (deriknel, #12).
- Server start-up names a missing drafter folder, a missing `config.json`, or a config with no block drafter (deriknel, PR #13).

## rc5 (9 Dec 2026, Eastern): web chat page, model picker, safe updates, low-RAM and kernel guards

On the cards rc5 gives the same answers as rc4 (card smoke: 20 of 20 greedy answers identical, thinking-budget cases identical).

New:

- Web chat and status page at `/ui` (localhost; the router serves it with several copies, `scripts/bline-ui.py` with one; `--ui-port`, `--no-ui`): key gate, streaming chat with a collapsible thinking block, per-copy status, copyable setup snippets.
- Model picker with a fit check: `scripts/bline-ctl.sh models list|info|install` and a Models tab in the web page; 9-entry catalog checked against the README and docs (`check-catalog`). A 24 GB Arc Pro B60 is offered Qwen4 int4 (int8 still needs 32 GB per card).
- Safe updates: `scripts/bline-ctl.sh update` (stage, smoke test, swap, roll back on any failure after the swap; `--check`, `--dry-run`, `--from-tarball`), `check-settings` and `reset-settings` (backs up first).

Fixes and checks:

- Kernel guard for `XEN_UNCOMPRESSED=all` on Linux older than 7.2: the engine, `scripts/start-server.sh` and the installer warn and use `peer` (override `XEN_UNCOMPRESSED_ALL_OLD_KERNEL=1`). Finding and fix by bodogfoo (commit `ced688b`, issue #15); host test `kernel-guard-host`.
- Installer picks the low-RAM settings (`XEN_PLE_RESIDENT=0`, `XEN_PREFIX_CACHE_GIB=3`) on a host under 40 GiB of RAM, prints what it chose, `--low-ram auto|on|off`. From dzbodula (#11) and deriknel (#12).
- Docs: "Building from source" (`--build-from-source`, the container route, `install-deps.sh` warning, the `reasoning` field and `max_tokens`) for ufaf0052's B60 report (#6); the low-RAM note now says the installer does it.
- PCIe link check in `check-pcie-topo.py` (slot width of x16 cards, chipset-attached cards), run by `start-server.sh` as a warning only (`XEN_TOPO_CHECK=0` to skip). Prompted by the r/IntelArcPro 2x B70 x8/x8 report and deriknel (#12).
- Router: the copy's slot is given back before the client gets the last bytes of an answer (the "40 requests at once" test flaked because a fast client could still see the slot in use).
- rc4 host-test fixes: `launch` (XEN_W8_ONE_CARD in the launcher schema, as proposed by Archmonger in #8; the two ranking checks no longer depend on a built server) and `thinking-budget-host` (the close's room counts the block's end token; no drafts after the engine's close; two stale checks).
- Thinking budget: the close's room counts the block's end token and no drafts are built on the engine's close; output unchanged (card smoke identical to rc4).
- Launcher schema: `launch` test fixes as above; the router and install tests now use their own free ports.

## rc4 (8 Dec 2026, Eastern): picks from upstream Xenithium v0.1.0, tool-call fixes, small cards

Picked from Niluthon's Xenithium `v0.1.0` (tag `b088533`) with `git cherry-pick -x`, original author and message kept; the
upstream commit is named in each message. Not picked: the web console and Docker, upstream's own Qwen4 port, 128-row steps,
the settings catalog (every catalog hunk was dropped or redone as an environment variable or flag).

- Decode kernels sized to the card's thread slots, with the launch profile they need (`--launch-profile auto|b70|b65|b60|b50`, `XEN_LAUNCH_PROFILE`) and the Arc Pro B50 card row: `7bbed59`, `57c7a69`, `9e15572`, `59eb354`, `5dc4621`.
  Same bits on a B70 by construction (a B70's profile is pinned by a compile-time check); the gain is on cards with fewer cores' slots, not on a B70.
- Chat parser: `854dd06`, a tool call inside the thinking block ends the reasoning when the request has tools.
- Robustness: row reader without readahead, retried reads and slow-gather logs (`2499685`), `--ple-dir` (`e7e98c5`, `eb54fe3`), SSE keep-alive comments while a
  stream is silent (`ca048f1`, `--sse-keepalive-ms`, default 5000, `0` = off; comment lines only), deep-lookup crash fix (`6925105`).
- Off by default here (upstream has them on): the decode attention on the fa body for long chains and wide trees (`f5b7491`, `6a6109e`; B-Line `XEN_ATTN_DEC_FA=1`,
  re-implemented gates and test from `1587462` / `d5a3230`), deep lookup for copying requests (`4023042`; B-Line `XEN_LOOKUP_DEEP=1`).
- Qwen4 prefill attention on integer XMX (`5f0152f` ... `422129d`, 11 commits), off by default: `XEN_QSA_PF_XMX=1|2|3`. On our two-card test mode 2 read 3-5 % slower
  at 6K and 32K and its greedy text differs from the default (it is not bit-identical), so it stays off.
- Ours: `tool_choice: "none"` renders no tools on Qwen4 and Qwen3.8 and the server logs a warning when a dropped call leaves the reply empty (reported in nxtlvlyt/b-line issue #10);
  a `toolcall-set` host test; the Qwen4 and Qwen3.8 chat goldens run against upstream's checkpoint-encoder goldens (differences listed in the release notes);
  12 GB / 16 GB small-card presets with the DFlash 2 drafter, `scripts/install.sh --small-cards`, `XEN_VRAM_CAP_GIB` ([docs/SMALLCARD.md](docs/SMALLCARD.md)).

## Rebase onto upstream Xenithium `ab8e45b8` (3 Dec 2026) and Qwen4 wiring

Rebased the B-Line port onto Niluthon's Xenithium upstream `master` (`ab8e45b8`, 3 December 2026; 40 newer upstream
commits by Niluthon and upstream contributors):

- Upstream changes brought in from Niluthon's Xenithium:
  - Batched speculative-decode accept behind `XEN_ACCEPT_BATCH=1` (upstream PR #36, off by default).
  - Copy kernels for small device-to-device transfers ahead of compute kernels on Arc B60 / Level Zero v2 (upstream
    PR #33).
  - Prefix-cache policy switches `--pc-mark-last 0|1` and `--pc-slot-reserve 0|1` (now on by default),
    `XEN_PC_FORK_UNSHARED`, `XEN_PC_LCP_LOG`, resident-snapshot abort/short-prompt fixes (upstream PR #34), and
    `prefix_live` continuing short follow-up turns.
  - `qwen38` MTP prompt pass copying next tokens from pinned `next_host`.
  - Qwen3 near-miss tool-call recovery and `XEN_TOOL_PARSE_LOG` (upstream PR #40; also applies to Qwen4).
  - Quoted image placeholders read as text next to real images, over-long prompt context-length errors (upstream
    PR #31), images with trained QSA and ViT device `attn_scale` (upstream PR #22), `prefix35` repeat/layer-hash probe
    modes (upstream PR #35), and the upstream README / moved recommended-settings docs refresh.
- Our Qwen4 / `qwen38` wiring on top of the rebase:
  - `XEN_ACCEPT_BATCH=1` (off by default, same switch as upstream `qwen35`) now also batches Qwen4 / `qwen38` draft-tree
    accepts per card: new `qsa_kv_move_many` (all QSA layers and up to 16 segments per launch) and `ple_move_many` (PLE
    conv-ring moves), with byte-exact GPU tests in `tests/test_qsa.cpp` and `tests/test_ple.cpp` and updated docs /
    launcher schema (`docs/server-env.md`, `tools/launch/settings.cpp`).
  - Copy kernels for small D2D head/MTP handoffs in `src/arch/qwen38/{prefill,drafter}.cpp` and
    `DFlash::save_step_features` in `src/arch/common/dflash.cpp` (ahead of `final_mix`, `hc_mixer`, `mtp_pass`, and
    `df_rows_gather`, matching upstream PR #33 for Arc B60 / Level Zero v2).
  - `placeholder_literals` clears `ChatOptions::spans` on its equality re-render so Qwen4's caller spans are never
    mutated.
  - Updated `scripts/install.sh` pre-baked format ancestry checks (`BAKED_MIN_COMMIT` / `BAKED8_MIN_COMMIT`) to the
    rebased commits `ca440bc` and `0b52ab5` (formerly `8c9e28b` and `7cf0ed9`).

## Stability, readiness, and tester feedback fixes (6 Dec 2026)

rc2 (branch bline-rc2), on top of the above: issue #9 bind default 127.0.0.1 and refusal of a non-loopback bind without a key
(`--allow-insecure-bind`), ffmpeg input format and protocol whitelist for video; qwen38 prefix snapshot copy chain ordered with queue
waits (`XEN_SNAP_NOSYNC=1` opts out); installer: Arc Pro B60 warning and 24 GB preset seeded into copies.env (issue #6);
moe_rows near-tie tolerance in tests/test_moe.cpp (test only); DFlash2 licence wording (Apache-2.0). See RELEASE-NOTES-rc2.md.

Fixes prompted by tester reports (issues #4, #5, and community feedback; all engine defaults unchanged unless noted):

- Small-card presets now run the DFlash 2 drafter (they had it off, so 1.01 tokens per step); launcher passes `--drafter-feat-tap 1`, `NODRAFT=1` opts out.
- Small cards, experimental, off by default (branch `bline-smallcard`; the idea is Xe Serve's, Apache-2.0): `XEN_VRAM_CAP_GIB`
  (every budget sees at most that much VRAM per card: sysman size and free memory, `Device::budget_vram`, `--plan`; refused
  at start when not 4-1024), presets `qwen4-35b-a3b-small12` / `-small16` (opt-in by name), `scripts/b70/serve-smallcard.sh`,
  `install.sh --small-cards` (B580 / Pro B50 by PCI id, one card per copy), `scripts/smallcard-budget.py`,
  `docs/SMALLCARD.md` (budget, speed estimate, how to test on a capped B70). Host tests only; no GPU run yet.
- Readiness gate (issue #5): `/health` and `/ping` return HTTP `503` (`Retry-After: 1`) until prefix-cache host buffer
  pre-pinning (`snap_prepin`), `warm_up()`, and post-warm-up setup (bucket graphs / `kv_fit`) all complete, guarded by a
  single atomic `ready_bits_` bitmask in `BatchEngine` (fail-closed on warm-up error).
- Resident PLE `mlock()` (issue #5): `RowReader::make_resident()` calls `::mlock()` so heavy page-cache churn cannot
  swap out the ~20 GiB PLE table, with a non-fatal fallback and clear warning if `RLIMIT_MEMLOCK` is too low; serve
  scripts raise `ulimit -l`, `bline-ctl.sh unit` sets `LimitMEMLOCK=infinity`, and `install.sh` warns when the hard
  limit is below 24 GiB.
- Prefix-cache snapshot eviction & host/device UAF fixes (issue #5):
  - `qwen38` and `qwen35` snapshot save/restore/eviction/teardown and Tier-2 spill reload wait on per-card copy events
    before reusing or unpinning `r.host[c]`, and drain GPU queues before any lazy `alloc_host()`.
  - `qwen38::Model::prefill_abort()` drains compute and side queues (per-queue `try/catch`) before dropping `pf_run_`;
    `pf_start()` waits on its small pageable metadata copies; `qwen38` MTP passes track per-buffer copy events
    (`seg_ev`, `ids_ev`, `next_ev`); `Head::Head()` waits on its TP>1 `empty` copy; `logprob_stats`, `pf_head_rows`,
    `snap_fork`, `kv_copy_pairs`, `qwen35::pf_step`, and `VisionTower::encode` hoist `int64_t` bounds checks and add
    no-throw unwind drain guards; `embed_gather`/`embed_gather_ext` require explicit positive `vocab`/`extra_rows` and
    clamp out-of-range IDs; `BatchEngine::pc_tier2_in()` fixes a missing `++pc_count_` update.
- `kv-lend` × `expert-exchange` synchronization and startup/warm-up hardening (issue #5):
  - Cross-engine `ccs`/`bcs` fences around expert exchange Stage 1/Stage 2 and `lend_raise`/`lend_idle`, 4 KiB
    `KvLend` alignment, 256-blob `lend_copy` chunking, and skipping `xpl_->round()` during warm-up (`!learn_`).
  - Behind existing flags (behaviour unchanged when `kv-lend=off`): uncompressed KV pool BOs when `opt_.kv_lend` is on
    (`Fabric::alloc_uncompressed()`), DFlash VRAM headroom budgeting with eager fallback on graph finalize failure, and
    higher graph headroom floors only when `kv_lend_on()`.
  - Resident and warm-up PLE rows pre-publish before `run_graph`/`submit_step` (no GPU spin-wait), NVMe spin-wait
    budget tightened to `[200M, 1.0B]` cycles, device USM alloc/free hardened in `pf_dense`, `onednn_pf`, and
    `w4a16_rows`, a 32-token priming wave prepended to `serve::warm_plan()`, and large warm-up prefills split into up to
    4 layer parts. New 1-card GPU gate suite: `scripts/b70/gate-lend-uaf.sh`.
- Top-level `enable_thinking` (tester feedback): `/v1/chat/completions` and `/v1/responses` accept top-level boolean
  `"enable_thinking"` (non-bool returns HTTP `400`; explicit `chat_template_kwargs.enable_thinking` still wins).
- Arc Pro B60 (24 GB) installer support & docs (issue #4 and tester feedback): `scripts/install.sh` accepts 24 GB B60
  cards (`0xe211`) alongside B70/B65 with VRAM notes and fake-machine tests; `docker/Dockerfile` keeps a hard `ctest`
  gate on all host tests except the two known failures (`thinking-budget-host`, `launch`); docs add the Ubuntu 24.04
  Docker route, `XEN_SERVED_NAME` gateway-sharing tip, and 45 GB pre-baked download note.

## Qwen4-35B-A3B (`model_type qwen4_moe`)

Served by the existing `qwen38` arch module (the same graph as Qwen3.8 Flash-Next at smaller sizes); every size is read
from `config.json`. Details and the bring-up order: `docs/qwen4-35b-a3b.md`.

- Arch gate: `qwen4_moe` / `Qwen4Moe*` accepted (`src/arch/qwen38/arch.cpp`, `src/text/chat_registry.cpp`).
- Attention: a group-8 QSA kernel instance (16 q / 2 kv heads) for one or two cards; other head shapes are refused at
  load with a message (`qsa_heads_built`).
- Hyper-connections: the register norm for hidden 2048.
- Chat format: a built-in Qwen4 renderer (`src/text/chat/template_qwen4.cpp`) that matches the official template byte
  for byte (effort turn, compact thinking, tool turns, `preserve_thinking`), effort aliases (none/false/0/disabled = off,
  minimal = low, medium = high, max/ultra = xhigh), and `enable_thinking=false` wins over any effort.
- Tokenizer: reads `tokenizer-compat/tokenizer.json` when the root has none; keeps Qwen4's six markup tokens (`<think>`,
  `<tool_call>`, `<tool_response>` and their closers) when decoding with special tokens skipped, so reasoning and tool
  calls are parsed.
- Reference tokenization: a Qwen4 prompt is tokenized span by span like the model card's reference encoder
  (`encoding_qwen4.py`): template scaffold with control tokens, request text as plain text. Chat markup typed into a
  message (`<|im_end|>`, `<think>`, ...) stays text and can no longer become a control token. Also for Jinja templates
  that add system turns after the effort turn. `xenithium-render-tokens --flat` shows the old behaviour.
- `--effort-raise 0|1` / `XEN_EFFORT_RAISE` (default 0): `high` and an unset effort render as `xhigh`.
- `--default-thinking on|off|low|high|xhigh` / `XEN_DEFAULT_THINKING` (default `on`, the template decides): what a chat
  request that sends neither `enable_thinking` nor a reasoning effort gets. A request's own field wins; `--effort-raise`
  and `XEN_THINKING_BUDGET_TABLE` follow it. `xenithium-render-tokens --default-thinking` shows the same prompt.
- Opt-in "fast" preset (`"preset": "fast"` in a chat request, or `--preset-default fast` / `XEN_PRESET_DEFAULT`, default off): half the thinking budget plus a short-voice system prefix; never on tool turns or with the request's own system prompt unless `preset_with_system`. Voice text from github.com/JuliusBrussee/caveman (Apache-2.0, NOTICE). See `docs/fast-preset.md`; gate `fast-preset-host`.
- Bake: `rtn`, `check-layout`, `synth` and `assemble --act-bits 16 --natives optional` take the expert shape and layer
  count from the source config; `assemble` copies `tokenizer-compat/`.
- PLE table: `XEN_PLE_RESIDENT=1` copies the int8-row table into host RAM at load (`RowReader::make_resident`).
- KV: `XEN_KV_FP4_QAT=1` (Qwen4 only, default off) applies the QAT NVFP4 round trip to K and V before the store, as the
  model was trained (the round trip only: the KV cache itself stays int8 / int8-v4; NVFP4 storage is a known gap). The auto KV pool counts each context at most 262,144 tokens before the experts.
- DFlash 2: a null `num_target_layers` and causal blocks (RadixArk's Qwen4 DFlash 2 drafter) load; `--drafter-feat-tap`
  and `--drafter-feat-shift` choose which layer's output feeds the drafter. `--drafter-feat-tap 1` (the input the next
  layer's attention reads) is the setting we serve with. The drafter, our changes around it, the numbers with it on and
  off, and its licence status: `docs/drafting.md`.
- Presets: `models/presets/qwen4-35b-a3b.env` and `.tp2.env`; `start-server.sh` and `make-hot-rank.sh` accept
  `qwen4_moe`.
- Reference check: `tools/qwen4_ref/qwen4_ref.py` (layer-truncated and whole-model comparisons against transformers).

## Weights and multi-card decode (qwen38)

- `--w4-tensors PAT,...` and `--w4-mse 0|1`: chosen dense matrices (the GDN projections) as int4 g128 at load.
- `--w4-rot 0|1` (default 0): those matrices in a block-Hadamard basis (H128 along k); their GEMMs rotate the input.
- `--decode-wire auto|bf16|fp32` (default auto = fp32): the decode step's two-card attention-side sums on a bf16 wire.
- `--rows32-from N` (with `--step-rows 32` or 64): the stream count from which a step takes the 32-row budget.
- `--decode-moe-wire auto|bf16|fp32` (default auto = fp32) / `XEN_MOE_WIRE_BF16=1`: the decode MoE combine's two-card
  sum on bf16 partials (a numerics change; exact host form in `kernels/moe/moe_wire_ref.hpp`).
- `XEN_HC_PAIR_NORM=1` (two cards): the decode GDN / QSA sum made inside the next mixer's norm launch (same bits, fewer
  launches).
- Fabric: the mailboxes the other cards write into are allocated uncompressed (on recent kernels the runtime compresses
  peer-accessible device memory and peer stores read back wrong); `XEN_UNCOMPRESSED` = `peer` (default) / `all` / `none`.

## Thinking budgets and reasoning fields

- `--thinking-budget N` / `XEN_THINKING_BUDGET`: a forced close of the reasoning block after N tokens (0 = off, N < 0
  exits 2), `--thinking-end-str S`.
- `--thinking-budget-table "minimal=512,...,default=8192"` / `XEN_THINKING_BUDGET_TABLE`: per-effort budgets; a request's
  own `thinking_token_budget` wins. The OpenRouter-style `{"reasoning":{"effort":X}}` alias is read when
  `reasoning_effort` is not set; `"off"` and JSON `false` mean no thinking.
- The server hands the engine the open reasoning block for thinking chat requests (the budget is armed over HTTP).
- `scripts/b70/serve-1card.sh` / `serve-2card.sh` (6 Dec): `XEN_EFFORT_RAISE=1` and `XEN_THINKING_BUDGET=8192` by
  default (0 restores the official template / no cap). Engine defaults are unchanged.
- `xenithium-render-tokens`: a chat request -> the prompt text and token ids the server builds, offline (template parity
  checks).

## KV spill tier (NVMe / RAM)

- `--kv-spill-dir`, `--kv-spill-gib`, `--kv-spill-min-tokens`, `--kv-spill-records`: parked sessions are written to disk
  and restored on resume instead of a cold prefill (default off). Counters in the engine line and `/metrics`.
- Fixes: the restored state resumes at its position, failed records are dropped, the last snapshot is written before a
  slot is freed, a KV image is only committed with its snapshot.
- Batched copies (default; `XEN_SPILL_BATCH=0` = one page at a time, `XEN_SPILL_BOUNCE_MIB`, 64): a KV image as runs of
  consecutive pages through a large bounce, a slice-by-8 CRC (same value), and an optional background writer
  (`XEN_SPILL_ASYNC=1`, `XEN_SPILL_STAGE_MIB`) with separate data and commit threads, so a save no longer holds every
  user on the engine thread. Keys never repeat after a restart, a record and its snapshot are kept or evicted together,
  drops cancel pending writes, and every way out of a save releases its buffers.

## Prefill scheduling and images (qwen38)

- `--prefill-burst-min N` / `--prefill-burst-ms MS`: burst admission (many short prompts run back to back).
- `--prefill-group-ms MS`: a stall cap for merged calls.
- `XEN_QWEN38_PF_MERGE=1` (with `--prefill-merge N`, four cards): one prefill call for several sequences;
  `XEN_QWEN38_PF_FUSED=1`, `XEN_QWEN38_PF_FUSED_LANES`, `XEN_PF_FUSED_SCALE`: fused group lanes for merged calls.
- `XEN_QWEN38_MROPE` (with `--vision 1`): image rows use M-RoPE 3-D positions; the drafter prefill takes them too. On by
  default for Qwen4 (`qwen4_moe`, which was trained that way; `XEN_QWEN38_MROPE=0` turns it off), off for Qwen3.8 (`=1`).
- `XEN_GRAPH_FLOOR_GIB`, `XEN_GRAPH_ROOM_MIB`: VRAM headroom for decode graphs.

## Two-card prompt read (qwen38)

Environment switches read at load (`include/xenithium/arch/qwen38/pf_exact.hpp`), all off by default. They act on two
cards with expert TP only (one and four cards are unchanged) and keep every output bit: they move per-row work to one
card or skip work no card reads. `scripts/b70/serve-2card.sh` turns them on; `docs/b70-cookbook.md` step 6a has the
numbers.

- `XEN_PF_OWNER_TP2=1|2`: the four-card "rows by owner, in lanes" prompt path on two cards (each row's mixers, PLE and
  shared expert on one card, the sums left with it, lanes overlap the copies with work); 1 also shares the GDN input as
  int8 rows (W8A8-row trunk), 2 as bf16 rows. `XEN_PF_OWNER_TP2_LANES=1..4` caps the lanes, `XEN_PF_OWNER_TP2_MOE=1|2`
  sets the MoE calls per lane set.
- `XEN_PF_SEL_OWNER_TP2=1` and `XEN_PF_ROUTE_OWNER_TP2=1` (with `XEN_PF_OWNER_TP2`): the QSA indexer's select, and the
  MoE router and top-k (W4A16 prompt experts), on each row's own card, the picks shared.
- `XEN_PF_SHARED_OWN=1`: a split two-card call without lanes runs the shared expert on the card's own rows only.
- `XEN_PF_DFLASH_CTX=0..3`: the DFlash 2 drafter's context pass of a prompt's last call runs after the first token is
  picked (1), and a call longer than the drafter's ring runs it on the rows the ring keeps (2); 3 = both.
- The lane cut and lane count rules moved out of `Model::pf_start` unchanged; the load log prints the switches in effect.

## Server and diagnostics

- `--api-key-file FILE`: `/v1/*` needs `Authorization: Bearer <key>` (401 otherwise); the key is read from a file,
  never from the command line. `/health`, `/ping`, `/version`, `/metrics` stay open.
- `--model-alias A,B`: extra model names a request may send.
- `XEN_WARM_SWEEP=1`: one more warm-up wave so decode graphs of every row count are recorded at boot.
- `XEN_PF_LOG`: also logs speculative steps and graph recordings. `XEN_GRAPH_LOG=1`: graph recordings only.
- `XEN_STEP_TIMERS=1`: a speculative step's host timeline, printed every 512 steps. `XEN_VERIFY_FETCH=1`: a verify's
  readbacks are queued behind its step graph (same kernels and tokens, fewer host waits). Both off by default.
- `scripts/start-server.sh` and `scripts/make-hot-rank.sh`: the "containers hold the cards" check now counts only
  containers that can reach the cards (privileged, a `/dev/dri` device, a device cgroup rule for the DRM major or every
  major, an Intel CDI device, or a bind mount of `/dev` or `/dev/dri`; Docker and Podman) instead of every container;
  `XEN_OTHER_CONTAINERS_OK=1` skips it. The launcher's own check (`tools/launch`) is unchanged.
  The check is `xen_gpu_containers` in the new `scripts/container-check.sh`. `start-server.sh` also refuses an
  `XEN_UNCOMPRESSED` other than `peer`, `all` or `none` before launch (the engine does the same, later and less friendly).
- Structured output: a JSON schema's string `pattern` is supported instead of answering 400 (`src/text/json_regex.cpp`:
  the ECMA-262 subset without lookaround, backreferences or `\b`, compiled to a byte DFA over the decoded value; ^ / $
  only at the ends of top-level alternatives). It also applies to a `tool_choice` named / required tool's parameters,
  where agents such as omp put patterns. A schema the grammar cannot express under `tool_choice` now answers 400 with
  `param` `tool_choice` instead of `response_format`. Compiling is bounded: a pattern's DFA states keep only the NFA
  states with byte edges (and the end), the unanchored ends share one loop, a state that has matched with nothing
  required after it is one state, and a schema's patterns share a work budget (~0.4 s), with at most 128 different
  patterns of up to 4096 bytes (const / enum patterns count). The server compiles a schema outside its lock and caches
  refusals as it caches grammars. With `minLength` / `maxLength`, a patterned string only takes bytes that still leave
  a match of an allowed length; `\` and `\u` are offered only where an escape can continue (not mid-UTF-8, not after
  the last character a pattern takes). A `pattern` next to `anyOf` / `oneOf` / `allOf` applies to their string
  branches; next to `$ref`, or with a different pattern in a branch, it answers 400 (it is never ignored).
- `scripts/oneapi-env.sh`: a component-layout oneAPI with neither the umbrella folder nor `setvars.sh` is found through
  `compiler/2026.2*` / `compiler/latest` (and `dnnl/...`).

## 8-bit experts option (int8 rows, W8A16)

A second routed-expert format for Qwen4-35B-A3B: int8 with one symmetric fp32 scale per output row (the trunk's own
load-time rule, `quantize_i8_rows`), bf16 activations. Off unless you bake or download it (`scripts/install.sh --bits
8`); the live int4 build is unchanged. Details, CPU and card numbers: `docs/qwen4-quant.md` ("Q8 experts option").

- Bake: `xenithium-bake rtn --bits 8` (per expert `weight` I8 + `weight_scale` F32, file metadata
  `xenithium_expert_format w8r1`), `assemble --expert-bits 8` (the `quantization_config`: `bits 8`, `group_size -1`,
  `packing_format xenithium:w8-row`, `xenithium_expert_format w8r1`), `pack-native` (`native/experts-LNN.w8r1.tp2`),
  `check-layout --bits 8`; `scripts/b70/bake.sh` `BITS=8` (and `PLE=`, `THREADS=`).
- Loader: `Config::wfmt` (`ExpertFormat`) from the config with a format version check; `validate()`, the expert
  store and `pack-native` refuse a config that does not match the expert files (tensor names, file metadata), mixed
  bakes, a newer format, and `native/` packs of the other format. Blob layout `kernels/pack.hpp` `moe_w8_layout`
  (`pack_dense_i8` tiles + fp32 row scales; 1,583,104 bytes per expert per card at TP2), `moe_tp_layout` / `moe_split_tp`
  / `moe_tp_content` take the format.
- Kernels: `MoeShape::wfmt`; decode W8 bodies for gate_up / down (every row shape 1-32, row tiers, two- / four-block
  bodies, the verify and multi-stream steps; one fp32 chain per k part, the row scale once: `dense_gemm`'s int8 sums;
  gate_up k split 8 at every row shape, as int4, so a row's bits do not depend on its step's row count);
  prefill W8 blocks (`moe_rows_gate_up_w8_blk` / `moe_rows_down_w8_blk`, 256 GRF); the test helper `moe_swiglu_rows`.
  Refused with int8 experts: W4A8, rotation, the CPU expert path, 64-row steps, segment kernels.
- Server: `--decode-moe` / `--prefill-moe` take `w8a16` (on an int8 bake `auto` and `w4a16` mean it); one card refused
  unless `XEN_W8_ONE_CARD=1`; four cards, `--moe-cpu`, the MTP drafter refused. Presets `qwen4-35b-a3b-w8.env` /
  `.tp2.env`; `serve-2card.sh` takes an int8 bake (since 6 Dec, `serve-1card.sh` takes it too: see below).
- Tests: host `moe-w8-host` (new), `qwen4-host` and `quant-host` extended; GPU `moe` W8 sections (bit-exact against
  `dense_gemm` int8 and exact sums, prefill against decode). First card run (5 Dec): 468 checks passed, 14 failed;
  fixed since: the decode gate_up k split (16 at 1-8 rows, 8 at 16-32 broke "16 rows == 8 + 8"), the
  prefill y check (it read h back after a second call, whose list order can differ; now the first call's h, and the
  rerun is compared per assignment), and the h-vs-reference bound for W8 (elements past 4 ulps are held to the fp32
  summation error bound: near-cancelling g / u, see `tests/test_moe.cpp` `h_ok`). The bit-exact sections also run gate_up
  k split 8, the default now. Second run 608 / 0; the card KL probe still had int8 rows 1 vs rows 4 DIFFERENT (int4
  bit-identical): under the kernels' default fast floating point the compiler re-associated the swiglu `g x sigmoid(g)
  x u` per instance, and the W8 one-row bodies (1-row steps, the 1-row slot tier of 8- / 16- / 32-row steps) multiplied
  (g sigmoid(g)) u where every other instance had (g u) sigmoid(g) (IGC ISA): a bf16 h flipped about once in 10^5, so a
  row's bits depended on its step's rows. Fixed with one W8 swiglu, product order pinned (`src/kernels/moe/w8_swiglu.hpp`,
  reassociation off; decode gate_up, prefill W8 block, `moe_swiglu_rows`); int4 instances unchanged. New W8 gate:
  1- / 2-row steps against the same rows in 4- / 8- / 16- / 32-row steps, 16 inputs x 32 rows, one card and TP2 on both
  wires. Third run on the cards: 628 / 628, and the KL probe's rows 1 vs rows 4 bit-identical.

## Tools

- `xenithium-probe` / `xenithium-inspect`: TP2 half-expert budgets, int8-v4 KV (`--kv-v4`), `--dec-wire`, `--w4-rot`.
- `xenithium-probe model`: `--pf-exact-gate` and `--pf-dfctx-gate` (each prompt-read switch bit for bit against all of
  them off, then timing), `--dec-moe-wire`, `--count-experts`, `--rows 5..8` with `--dflash`.

## Tests

New host gates: `qwen4-host`, `qwen4-segments-host`, `thinking-effort-host`, `thinking-budget-host`, `kv-spill-host`,
`kv-spill-async-host`, `pf-merge-host`, `qwen38-mrope-host`, `pf-exact-host`, `pf-dfctx-host`, `moe-w8-host`; extended: `chat`,
`tokenizer`, `server`, `quant-host`, `moe-cpu-host` and the GPU gates (`qsa`, `gdn`, `moe`, `ple`, `head`, `w4kn`,
`dflash`, `wire`). Known: `thinking-budget-host` has four failing checks (forced-close cases of the thinking budget),
the same before and after this branch's clean-up; not investigated, so treat the forced close as less tested than the
rest. Also not implemented: a request with a structured-output constraint that hits the budget gets the whole close
string, not the bare end token. `server` has timing checks that can fail on a busy host (passes on a rerun).

Test data under `tests/data/` includes files from the public Qwen/Qwen4-35B-A3B repository and goldens made with
reference tools (transformers, tokenizers, jinja2, the Qwen4 reference encoder); some rules and test vectors follow
vLLM and SGLang. See NOTICE. `tests/data/qwen4/dflash2/config.json` is a synthetic fixture we wrote with the drafter's
sizes, not RadixArk's file (that repository's page lists Apache-2.0). The `dflash` gate also checks your own download when
`XENITHIUM_QWEN4_DFLASH2_DIR` points at it.

## Cookbook, proof and docs (this repository only)

- `docs/b70-cookbook.md`: build, bake, serve on one or two Arc Pro B70 cards, bench, results and known limits.
- `docs/drafting.md`: the DFlash 2 drafter (RadixArk), what we changed around it, acceptance and speed with it on and off.
- `scripts/b70/`: the cookbook's scripts (runtime download, build, bake, serve, bench, checks). They are new files.
- `scripts/install.sh`, `docs/install.md`: one command from a fresh Ubuntu 26.04 box to a served Qwen4-35B-A3B (checks,
  runtime, build, download with pinned revisions and sha256, bake, serve, smoke test, uninstall). It calls the
  `scripts/b70/` scripts. With 3 to 8 cards it runs several copies (default 2 cards each) behind `scripts/bline-router.py`
  (Python 3 standard library; one port, one API key, least-busy copy, same conversation to the same copy, health checks,
  429 when full); `scripts/bline-ctl.sh` starts, stops and restarts them. `scripts/data/*.sha256` list the pinned model
  files. New files; no engine code changed. Tests: `tests/install/` (fakes, host only).
  Later: `--pci LIST` (exact cards by PCI address; Level Zero numbers checked with a masked `xenithium-probe`),
  `--share-host` (beside other GPU programs on other cards; off by default, with a warning), `--no-serve` (steps 1-5
  only), `--model-dir` more than once; a card another program has open (its render node) is refused, also by
  `bline-ctl.sh` before it starts a copy; `BLINE_STOP_KILL=0` (stop never sends SIGKILL), `BLINE_RETRY_MIN` (a
  minimum pause before a copy is started again); a check for oneDNN's headers
  before the build; `XEN_ONEAPI` may name a conda / pip oneAPI environment (`scripts/oneapi-env.sh`).
  After the first run on real cards: the router turns Nagle off towards the client (TCP_NODELAY; one streaming user
  was 11 % slower through it: 296 vs 333 tok/s), and `bline-ctl.sh` waits `BLINE_STAGGER` only between copy starts, no
  longer after the last one (with `BLINE_STAGGER=60` the router came up after the installer's 30 s wait for it).
  After a review: with `--pci` / `--share-host` the Level Zero card numbers are never guessed (no probe answer: stop),
  and a masked probe that lists more cards than the mask is not taken as a check; `--share-host` stops when a card in
  use has no render node; a download or bake never writes into a `--model-dir` folder; `--uninstall` and a rerun stop
  and remove nothing when a server does not stop; the installer prints the measured 2 x 1-card total.
  Pre-baked download (5 Dec 2026): by default step 4 downloads the 4-bit model `nxtlvltech/Qwen4-35B-A3B-B-Line-int4` (about
  45 GB, built from Qwen's originals with `scripts/b70/bake.sh`) at a pinned revision into a `.part` folder, checks it (only the
  listed plain files, our `SHA256SUMS` identical to `scripts/data/qwen4-35b-a3b-bline-int4.sha256`, the format in
  `config.json`, the commit that added the format, every file's sha256), renames it into place and skips the bake;
  `--from-source` keeps the earlier path (Qwen's BF16 originals + `bake.sh`). While `install.sh` has no pinned revision it
  says so and does `--from-source`. The disk check wants about 60 GB (+1 GB drafter) instead of about 190 GB. The drafter
  still comes from RadixArk's page. Tests: `tests/install/` (fake hf serving fake baked files).
  The format check reads `ple_embedding_dtype` from `text_config`, where the bake writes it (it looked only at the top
  level, which the real 4-bit download does not have, so the default path stopped after the download; the fake had it
  at the top level).
  `--bits 8` (6 Dec 2026): the 8-bit experts instead: the pre-baked `nxtlvltech/Qwen4-35B-A3B-B-Line-int8` (about 60 GB)
  at a pinned revision, checked the same way against `scripts/data/qwen4-35b-a3b-bline-int8.sha256` (format `rtn8` /
  `w8r1`, commit `0b52ab5` / pre-rebase `7cf0ed9`), or `--from-source` with `BITS=8 bake.sh`; 2-card copies by default; the smoke test and
  summary use its served name `qwen4-35b-a3b-w8`. Without the flag nothing changes.
  8-bit on one card (6 Dec 2026, owner decision; no engine change): `--bits 8` is allowed with 1 card and with
  `--copies-of 1` (an odd last card becomes a 1-card copy, as with 4-bit), with one warning giving the measured speeds
  (142 tok/s for 1 user, 183 tok/s together for 4 users, on one Arc Pro B70). The RAM check wants the experts that do
  not fit the card in host RAM: 59 GiB free for the first 1-card 8-bit copy (30 + 21 + 8), 51 more for each further one;
  2-card copies need what 4-bit copies need. `scripts/b70/serve-1card.sh` serves a `w8r1` model with
  `XEN_W8_ONE_CARD=1` and the `qwen4-35b-a3b-w8` preset (vision off by default, as measured) instead of refusing it,
  and prints one speed note. Before this, both refused. The 4-bit paths are unchanged (the installer's dry-run output
  for 1-8 cards is byte-identical to before).
  Web UI (7 Dec 2026): a built-in localhost chat and status page at `/ui`. New: `scripts/bline_ui_lib.py` (the shared
  Python 3 standard-library pieces: the Prometheus scrape and the 6 s decode-rate window, the status payload, the
  security headers), `scripts/bline-ui.py` (the single-copy dashboard server, loopback only), the router's `/ui` and
  `/ui/api/status` routes, and `scripts/ui/index.html` (one self-contained page: Chat, Status, Setup and Models tabs).
  The key is typed once per tab (`sessionStorage`), sent only as a Bearer header, never in a URL or a log; `/ui` itself
  needs no key and the status payload names the key file's path, never its content. `install.sh` gains `--no-ui` and
  `--ui-port N`; `bline-ctl.sh` gains `logs ui`. Tests: `tests/install/test-ui.py` (offline), and `/ui`, `--no-ui` and
  key-leak checks in `test-router.py` and `test-install.sh`.
  Safe updates (8 Dec 2026): `scripts/bline-ctl.sh update` - a transactional day-2 upgrade
  (`git pull --ff-only`, or a release tarball whose sha256 is verified before extraction): it snapshots code, layout,
  settings and engine binaries first, stages the new engine before stopping anything, swaps it in, runs the live smoke
  test (one answered question plus a refused keyless request) and on any failure rolls code, engine binaries, layout
  and the running stack back; exit codes 0/1/2/3/4 (docs/install.md, "Updating B-Line"); `--check`, `--dry-run`,
  `--no-restart`, `--keep-backups`; a second update is refused with the running PID. Backups live under
  `~/.local/share/bline/backups/`; the snapshot of the last successful update is never pruned.
  `check-settings` (run quietly by `start`/`status`, never blocking) warns when a saved setting names a key this
  version does not know or a model file's preset changed since it was saved; a commit bump alone is an info, never a
  warning; `reset-settings` backs up first (sha256 manifest, `--restore` verifies and snapshots) and resets
  `copies.env` and the preset-backed model files only - custom files, weights, the key and the layout are never
  touched. `install.sh` writes `settings.meta` (so a fresh install starts clean) and `--uninstall` removes
  `settings.meta` and `backups/`. New files: `scripts/bline_update_lib.py`, `scripts/bline_settings.py`,
  `scripts/bline-update.py`; host-only tests: `tests/install/test-update-core.py`, `test-settings.py`,
  `test-update-e2e.py` (fakes; the e2e also checks the API key never reaches an output, a log or a backup). No engine
  code changed.
- `proof/`: the one-card measurement with raw stream logs, a recompute script and the client that ran it.
- `UPDATES.md`: dated log of later results.

## rc3: one engine for Qwen4 and Qwen3.8

The Qwen3.8 engine pieces of `q38-final` (the build behind the Qwen3.8 numbers) merged onto `release-rc2`, so one release serves both
models: host-staged card-to-card transport (`XEN_P2P_MODE=host|topo`, `XEN_SPIN_BACKOFF`, `XEN_HOST_*`, docs/transport.md),
the bf16 decode wire on four cards, 128-row decode steps (`--step-rows 128`, kMaxRows 128), the one-hop MoE combine, the
repetition stop (`--repetition-detection`), the markup guard (`--markup-guard`, Qwen3.8 only), `XEN_PF_LANES_MAX`, `XEN_DEC_OWNER_MIN_ROWS`,
`XEN_PLE_MLOCK`. Every switch keeps the old default of the model it did not come from: Qwen4 prompts still use the span encoder, the
guard is off for every arch but qwen38, the new wires and transports are opt-in. The card gates (greedy output identical to the previous builds on both models) passed; the numbers are in RELEASE-NOTES-rc3.md.

### rc3: the Qwen3.8 release layer

- `scripts/install.sh --model qwen4|qwen38` (default qwen4): for qwen38 the installer checks the PCIe root complexes with
  `scripts/b70/check-pcie-topo.py` (one root complex: direct peer transport; several or unknown: host-staged transport, and
  `--p2p peer` across root complexes is refused unless `--unsafe-cross-rc`), takes 4, 2 or 1 cards per copy, checks RAM and disk,
  downloads Intel's public checkpoint and Inco AI's drafter at pinned revisions (sha256 lists `scripts/data/qwen38-*.sha256`) or
  uses folders given with `--model-dir` (including B-Line's own checkpoint, found by its content), and serves with
  `scripts/b70/serve-qwen38.sh`. `scripts/bline-ctl.sh` and the router learned the qwen38 copies (`--max-inflight` from the slots).
- `docs/qwen38.md`, the README section, `docs/install.md` rows and `NOTICE` credits for Qwen, Intel AutoRound and Inco AI; the chat template
  `models/presets/qwen38-flash-next-chat_template.jinja`.
- `tests/install/`: the fake-machine installer suite covers both models, the topology checker and `--model-dir` with both checkpoint layouts.
