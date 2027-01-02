# NemoChonk-Nano-95B-A7B on Intel Arc Pro B70 & B60 (`v1.4.4`)

Full SOTA GPU serving for Mistral 5 Nano (**`NemoChonk-Nano-95B-A7B-Preview`**) on **4× B70, 2× B70, 2× B60 (24 GB), and 1× B70 (experimental)** GPUs in B-Line (`v1.4.4`) — built on the community GPU work by **`@TanWeiXuan`** (`#51`), **`@deriknel`** (`#53–#56`, `#72`, `#82`, `#83`, `#90`), **`@gregnetau`** (`#75`, `#79`, `#89`), **`@glorysdj`** (`#84–#87`), and **`@nicois`** (`#70`).

<p align="center">
  <img src="images/nemo-b70-hero.png" alt="NemoChonk-Nano-95B-A7B v1.4.4 on Intel Arc Pro B70 &amp; B60" width="100%">
</p>

## What's New in `v1.4.4`

- **6-Kernel XMX Prefill — Beats `xe-serve` 5-for-5 (`4K → 256K`) + `1M` NIAH `4/4 PASS` at `2,013 tok/s`:** 128-GRF FP8 indexer &amp; block-max selector (`index_scores_fp8_128`, `select_tokens_bm_128`), `nsplit=2` 100%-EU-saturated 128-GRF `attend_i4_s8_128`, BCS bulk 3-stage overlap all-reduce, and `NemoGdpScanParK` parallel GDP scan push **`2× B70`** cold prefill to **`7,128 tok/s` (`4K`) → `6,254` (`32K`) → `5,812` (`64K`) → `5,440` (`128K`) → `5,075` (`256K`, `2.65×` faster than `xe-serve` `1,912`!)** and **`1M` NIAH `4/4 PASS` at `2,013 tok/s`** (`28.84 GiB/card`, `1.62×` faster, saving `-5.1 min` TTFT). **`4× B70` peer quad** hits **`6,369 → 4,691 tok/s`**, **`2× B60` Mixed Pack** hits **`4,450` (`4K`) / `3,596 tok/s` (`128K`)**, and **`1× B70` `IQ2_S+IQ2_XXS`** hits **`1,344 tok/s`** (`5.44×` vs `v1.4.2`).
- **Fused Small-Row MoE + ESIMD/128-GRF Non-MoE Decode + 256-Bin/1-DMA Sampler:** `k_ep_verify_small_mxfp4`, `k_route_top10_and_bin_small`, `k_ep_reduce_and_pack`, fused `dense_gemm_sqrelu_bf16`, ESIMD `streams` &amp; zero-spill `wht64`, graph-safe 128-GRF `attend_i4_s8_decode_128` + `index_scores_fp8_dec_128`, `XEN_NEMO_DENSE_STREAM=1`, 256-bin/1-DMA `TpGpuSampler`, Gumbel-max `Sampler::coupled()`, and the `model.cpp::verifies_trees()` fix push **zero-flag `build/bline-server`** at model-card **`T=1.0, top_p=0.95` (Copy Lookup OFF)** to **`238.0 tok/s` on `4× B70`** (`+73.1%` vs `v1.4.2`, `+11.8%` vs `v1.4.3`), **`176.4 tok/s` on `2× B70`** (`+50.9%` vs `v1.4.2`, beating `xe-serve` `172.2` peak out of the box!), and **`119.6 tok/s` on `2× B60` Mixed Pack** (`+33.0%` vs `v1.4.2`).
- **Zero-Flag Pack-Aware Defaults &amp; First-Class `bline-server` / `bline-bench` Aliases:** Omitting `--drafter-tree-wide` / `--drafter-cut` automatically selects **`wide=5, cut=0.08, tree_temp=1.5`** on `TP1/TP2` MXFP4, **`wide=5, cut=0.25, tree_temp=1.0`** on `TP1/TP2` IQ/Mixed packs (`2× B60` / `1× B70`), and **`wide=7, cut=0.25`** on `TP4`, while `build/bline-server` and `build/bline-bench` ship as first-class symlinks alongside `xenithium-server`/`xenithium-bench` (zero breakage to existing scripts). Also rejects pre-quantized `fractional_q4` drafters cleanly with an actionable hint (`#76`).
- **Multi-Slot `C=1..8` Scaling (`1→4→1` Drain PASS):** **`4× B70` `C=8`** hits **`491.1` wall / `682.1` sum-of-streams dec** at `T=1.0` (**`500.0` wall / `708.3` sum-dec** greedy); **`2× B70` `C=8`** hits **`387.6` wall / `526.5` sum-dec** at `T=1.0` (**`402.3` wall** greedy) with verified `#72` `1→4→1` Wide-Tree recovery.
- **Community PRs Merged Since `v1.4.3`:** **`#84–#87`** (`@glorysdj`: Intel Panther Lake `Arc B390` iGPU support, `docs/ptl-b390.md`, Gumbel top-code finiteness, test portability), **`#89`** (`@gregnetau`: deep-context GQA flash-attention split), and **`#90`** (`@deriknel`: NemoChonk live free-VRAM `fit_batch()` prompt batch sizing), building on `#70`, `#75`, `#79`, `#82`, and `#83`.

---

## 1. Verified `v1.4.4` Master Benchmarks (`RELEASE-CONDITIONS.md`, `FAULT_DELTA = 0`)

All primary decode numbers follow [`docs/RELEASE-CONDITIONS.md`](RELEASE-CONDITIONS.md): **`T=1.0, top_p=0.95` with Copy Lookup OFF (`--lookup 0 --copy-lookup 0`)** across 10 held-out 5-domain prompts (`2× Math, 2× Code, 2× Tool, 2× Prose, 2× Chat`, `max_tokens=512`) on zero-flag **`build/bline-server`** (`commit 060ed64`), `FAULT_DELTA = 0` (`SEL`, `errsrc`, `PCIe AER`, `xe` kernel log), and **`10/10` byte-exact `LL10` lossless parity (`ndiff = 0`)** across `4× B70`, `2× B70`, and `2× B60` Mixed. Greedy (`T=0.0`) is measured and labeled separately.

### 1A. `4× B70`, `2× B70`, `2× B60` &amp; `1× B70` Headline Decode (Zero-Flag, Copy Lookup OFF)

| Setup | Pack &amp; Zero-Flag Default | Peak VRAM / Card | **`T=1.0, p=0.95` Decode / Wall `tok/s`** | vs `v1.4.2` / `v1.4.3` | *Greedy `T=0.0` (Separate)* |
|---|---|---:|---|---:|---:|
| **4× B70 `TP4`** *(quad `0–3`)* | `MXFP4+Q8`, `tw7, cut=0.25` | `15.21 GiB` | **`238.0`** / `231.3` *(med `248.3`; Math `284–310`, Tool `275`, Code `252`; Plain `184.2`)* | **`+73.1%`** / **`+11.8%`** | **`264.2`** / `256.3` *(med **`268.9`**; Plain `187.5`)* |
| **2× B70 `TP2`** | `MXFP4+Q8`, `tw5, cut=0.08, t=1.5` | `27.69–27.90 GiB` | **`176.4`** / `172.0` *(3-run mean `176.2/177.6/175.5`; Math `210–226`, Tool `195–200`, Code `184–190`; Plain `134.4`)* | **`+50.9%`** / **`+10.3%`** | **`186.2–187.0`** *(med **`195.2`**; Plain `135.4`)* |
| **2× B60 `24 GB`*** | `2×B60 Mixed` (`41.38 GiB`, `KL 0.0568`), auto IQ `tw5, cut=0.25` | `21.95–23.20 GiB`* | **`119.6`** / `117.2` *(med `123.5`, `15.88 ms/step`, `52.4%` acc)* | **`+33.0%`** / **`+3.3%`** | **`126.3`** / `123.7` *(med `124.1`)* |
| **1× B70 `TP1`** (exp.) | `IQ2_S+IQ2_XXS` (`28.5 GiB`, `32K --kv int4`), Plain `iq_xmx=1` | `28.99 GiB` | **`61.9`** *(`PROMPTS_5`, `16.21 ms/step`; `4K` prefill **`1,344 tok/s`**, **`5.44×`**)* | — | **`62.1`** *(`16.16 ms/step`)* |

*\*`2× B60` Mixed Pack (`41.38 GiB`) measured on `2× B70` with `XEN_NEMO_BATCH=1024`: `4K` prefill uses `21.95 GiB/card`, `128K` prefill uses `22.03 GiB/card`, Plain uses `21.95 GiB/card`, and pinned `batch=1024` + `head_w4=1` decode peaks at `22.999` READY / `23.202 GiB` post-6-graphs (`22.952 GiB` card 1, inside `23.5 GiB` B60 usable VRAM). On real 24 GB B60 hardware (unpinned), PR `#90` `fit_batch` automatically enforces the `0.5 GiB` VRAM reserve (`<= 22.8 GiB/card`), and `XEN_NEMO_DRAFTER_HEAD_W4=0` frees an additional `~210 MiB/card`.*

### 1B. Multi-Slot Concurrency (`--slots 8 --graphs 1`, `ctx=16K`, `max_tokens=384`, Zero-Flag, Copy Lookup OFF)

Solo `C=1` runs Wide-Tree; `C=2..8` automatically engages shared multi-slot drafting (`0` crashes, `0` leaked slots, verified Issue `#72` `1→4→1` drain recovery on `2× B70` at `226.9` wall / `236.0` dec).

| Topology (Peak VRAM / Card) | Concurrency | **`T=1.0` Wall Aggregate `tok/s`** | **`T=1.0` Sum-of-Streams Decode `tok/s`** (`per-user`) | *Greedy `T=0.0` Wall / Sum-Dec `tok/s`* |
|---|---:|---:|---:|---:|
| **4× B70 `TP4`** (`15.81 GiB/card`) | `C=1` | `213.8` | `227.8` (`227.8/u`) | — |
| **4× B70 `TP4`** (`15.81 GiB/card`) | `C=4` | **`394.4`** | **`488.1`** (`122.0/u`) | — |
| **4× B70 `TP4`** (`15.81 GiB/card`) | `C=8` | **`491.1`** | **`682.1`** (`85.3/u`, **`+17.6%`** vs `v1.4.3`) | **`500.0`** wall / **`708.3`** sum-dec (`88.5/u`) |
| **2× B70 `TP2`** (`27.40 GiB/card`) | `C=1` (pre / post `#72` drain) | `210.4` / **`226.9`** | `220.1` / **`236.0`** | — |
| **2× B70 `TP2`** (`27.40 GiB/card`) | `C=2` | **`272.0`** (`+15.7%` vs `v1.4.3`) | `295.1` (`147.5/u`) | — |
| **2× B70 `TP2`** (`27.40 GiB/card`) | `C=4` | **`323.6`** (`+13.9%` vs `v1.4.3`) | `388.0` (`97.0/u`) | — |
| **2× B70 `TP2`** (`27.40 GiB/card`) | `C=8` | **`387.6`** (`+11.0%` vs `v1.4.3`) | **`526.5`** (`65.8/u`) | **`402.3`** wall / **`533.5`** sum-dec (`66.7/u`) |

### 1C. Cold Prompt Prefill Ladder (`4K → 256K` &amp; `1M` NIAH `4/4 PASS`, `--kv int4`)

<p align="center">
  <img src="images/nemo-quant-pareto.png" alt="NemoChonk-Nano-95B-A7B Quantization Quality vs Size Pareto Frontier" width="100%">
</p>

| Prompt Length | **`2× B70` `MXFP4+Q8`** (`27.53 GiB/card`, `b4096`) | `xe-serve` `2× B70` Ref | `2× B70` vs `xe-serve` | **`4× B70` Peer Quad `8–11`** (`b4096`) | **`2× B60` Mixed** (`21.95–22.03 GiB/card`, `b1024`) |
|---:|---:|---:|---:|---:|---:|
| **`4K`** (`4,096`) | **`7,128 tok/s`** (`0.57 s`) | `6,791` | **`+5.0%`** | **`6,369 tok/s`** *(quad `0–3`: `5,985`)* | **`4,450 tok/s`** (`0.92 s`) |
| **`32K`** (`32,768`) | **`6,254 tok/s`** (`5.24 s`) | `6,117` | **`+2.2%`** | **`5,740 tok/s`** | **`4,078 tok/s`** (`8.03 s`) |
| **`64K`** (`65,536`) | **`5,812 tok/s`** (`11.28 s`) | `5,497` | **`+5.7%`** | **`5,363 tok/s`** | — |
| **`128K`** (`131,072`) | **`5,440 tok/s`** (`24.09 s`) | `3,730` | **`+45.8%`** | **`5,059 tok/s`** | **`3,596 tok/s`** (`36.45 s`, **`5.44×`** vs pre-XMX) |
| **`256K`** (`262,144`) | **`5,075 tok/s`** (`51.66 s`) | `1,912` | **`2.65×` (`+165%`)** | **`4,691 tok/s`** *(quad `0–3`: `4,487`)* | — |

- **`1M` Context NIAH (`--kv int4`, `2× B70`, `build/bline-server`, `28.84 GiB/card`):** **`4/4 PASS`** exact recall across the full `1,000,000`-token ladder: `256K` **`3,142`** (`1.74×`), `512K` **`2,589`** (`1.68×`), `768K` **`2,232`** (`1.64×`), **`1M` `2,013 tok/s`** (`496.7 s`, **`1.62×` faster than `v1.4.3` `1,245`**, saving **`-5.11 min` TTFT**!).
- **`1× B70` `IQ2_S+IQ2_XXS` Prefill (`28.87 GiB`, `32K` ctx):** `4K` **`1,344 tok/s`** (`3.05 s`, **`+17.6%`** vs `v1.4.3` `1,143`, **`5.44×`** vs `v1.4.2` `247`!).
- **Top-1 Parity:** Exact matching top-1 picks across the full ladder (`4K`: `1032`, `32K`: `1032`, `64K`: `36233`, `128K`: `21449`, `256K`: `41881`).

### 1D. Lossless Parity &amp; PR `#82` Persistent Tier-2 KV Spill Restart

- **`LL10` Exact Lossless Parity (Zero-Flag `DBlaze-2 V2` vs Plain, `T=0.0`):** **`10/10` exact byte-for-byte (`ndiff = 0`)** on **`4× B70`** (`340.1 tok/s`), **`2× B70`** (`299.7 tok/s`), AND **`2× B60` Mixed** (`194.6 tok/s`).
- **PR `#82` Tier-2 KV Spill Cold Restart (`--kv-spill-dir`, `2× B70`):** **`3/3` byte-exact output match (`0` mismatch)** after full server restart.

---

## 2. Download Verified Packs (Hugging Face)

- **Primary `2×/4× B70` Weight Pack (`51.3 GiB` incl. `mtp/`, `KL = 0.00467`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line` (`MXFP4-Q8/`)](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line/tree/main/MXFP4-Q8)
- **`2× B60 (24 GB)` Mixed Pack (`41.38 GiB`, `KL = 0.05681`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line` (`2xB60-Mixed/`)](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line/tree/main/2xB60-Mixed)
- **Cross-Platform `DBlaze-2 V2` Drafter (`safetensors` + `llama.cpp` GGUF `bf16`/`q8_0`/`q4_k_m`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2`](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2)
- **Another drafter that works here, `tlwu`'s DFlash 2 (`1.12 GB`):** [`tlwu/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2). Pass its folder as `--drafter-model`, no other flag changes. It reads the normalized input of four attention layers and of the output head (`tap_mode: readout` in its config) instead of block outputs; the engine picks the tap from the config. Its selector was trained on 32 candidates per position, of which the engine scores the best 16.
- **30-Layer Pixtral Vision Pack (`1.684 GiB` `Q8-g128`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line` (`Vision-Q8/`)](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line/tree/main/Vision-Q8)

```bash
hf download nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line --include "MXFP4-Q8/*" --local-dir ~/models/nemo
(cd ~/models/nemo-mxfp4-q8 && sha256sum -c SHA256SUMS && cd mtp && sha256sum -c SHA256SUMS)

hf download nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2 --local-dir ~/models/nemochonk-dblaze2-v2
(cd ~/models/nemochonk-dblaze2-v2 && sha256sum -c SHA256SUMS)

# Optional Vision Tower (GPU Card-0 or zero-VRAM CPU offload)
hf download nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line --include "Vision-Q8/*" --local-dir ~/models/nemo
(cd ~/models/nemo-vision-q8 && sha256sum -c SHA256SUMS)
```

---

## 3. Build (Linux, NEO `26.44`, oneAPI `2026.2+`)

```bash
source scripts/oneapi-env.sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
  -DXENITHIUM_NEMOCHONK=ON -DXENITHIUM_BUILD_TESTS=ON
cmake --build build --target bline-server xenithium-nemochonk xenithium-test-nemochonk-host -j8
```
*(`build/bline-server` symlinks to `build/xenithium-server`, which remains available as a compatible binary for existing scripts.)*

---

## 4. Launch Commands (Zero Hidden Env Vars Required)

In `v1.4.4`, Wide-Tree (`TP1/TP2`: `tree=7, tree_wide=5, cut=0.08`; `TP4`: `tree=7, tree_wide=7, cut=0.25`), on-load INT4 drafter + `HEAD_W4`, 256-bin/1-DMA `TpGpuSampler`, fused small-row MXFP4 MoE + ESIMD streams/wht64/128-GRF DSA decode, XMX prefill (`MXFP4`, `IQ3_S`/`IQ2_S`, `DSA`, `GDP`), INT8 wire, and VRAM-safe auto prefill batching (`4096` / `2048` on B70, `1024` on B60) are all **enabled by default**.

### 4× Arc Pro B70 (`TP4`) with `DBlaze-2 V2` (`238.0 tok/s` solo `T=1.0`, `491 wall / 682 sum` @ `C=8`, `1M` Capable)
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1,2,3"
build/bline-server \
  --model ~/models/nemo-mxfp4-q8 \
  --host 127.0.0.1 --port 8000 \
  --tp 4 --kv int4 --context 131072 --slots 8 \
  --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --lookup 0 --graphs 1 --warmup 1
```
*(Set `--context 1048576 --slots 1` for full `1M` context in `15.0 GiB/card`.)*

### 2× Arc Pro B70 (`TP2`) with `DBlaze-2 V2` (`176.4 tok/s` solo `T=1.0`, `388 wall / 526 sum` @ `C=8`)
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/bline-server \
  --model ~/models/nemo-mxfp4-q8 \
  --host 127.0.0.1 --port 8000 \
  --tp 2 --kv int4 --context 131072 --slots 4 \
  --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --lookup 0 --graphs 1 --warmup 1
```
*(Pass `--drafter-cut 0.25 --drafter-tree-wide 7` to override the `TP2` `wide=5, cut=0.08` default; pass `--drafter-tree 0 --drafter-depth 5` to force chain mode; omit `--drafter-model` and pass `--mtp-depth 3` for built-in MTP-3; pass `--drafter 0` for plain decode.)*

### 2× Arc Pro B60 (`24 GB`) Mixed Pack (`119.6 tok/s` `T=1.0`, `128K` Prefill `3,596 tok/s`, Auto IQ `cut=0.25`)
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/bline-server \
  --model ~/models/nemo-2xb60-mixed \
  --host 127.0.0.1 --port 8000 \
  --tp 2 --kv int4 --context 131072 --slots 1 \
  --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --lookup 0 --graphs 1 --warmup 1
```
*(Real 24 GB B60 hardware automatically selects `batch=1024`; when simulating B60 VRAM on 32 GB B70 cards, pass `XEN_NEMO_BATCH=1024` to enforce the exact `<= 22.76 GiB/card` cap.)*

*(Those batch sizes are ceilings: the engine loads the weights, the KV slots and the drafter first, then takes the largest batch, halving down to 128, that fits the VRAM left on every card with room for the vision tower and `--reserve-gib` (at least 0.5 GiB). If 128 does not fit it stops with the numbers. `XEN_NEMO_BATCH=N` skips all of that.)*

### Full `1M` Context, Persistent Tier-2 KV Spill & Lossless Copy Lookup
```bash
# Full 1M context (1,048,576 tokens) on 2x or 4x B70
build/bline-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 \
  --kv int4 --context 1048576 --slots 1 --drafter 0 --graphs 1 --warmup 1

# Persistent disk Tier-2 KV spill (PR #82, survives server restarts) + Copy Lookup
build/bline-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 \
  --kv int4 --context 32768 --slots 8 --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --prefix-cache 1 --kv-spill-dir /var/cache/bline-spill --copy-lookup 1 --graphs 1 --warmup 1
```

### 30-Layer Pixtral Vision (GPU Card-0 or Zero-VRAM CPU Offload + PR `#70` HEIC/AVIF/WebP)
```bash
# GPU Card-0 Vision (+1.71 GiB VRAM on Card 0 only, ~84 ms warm encode / 1.09 s OCR)
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/bline-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 --kv int4 --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --graphs 1 --vision 1 --vision-model ~/models/nemo-vision-q8

# Zero-VRAM CPU Vision (+0.000 GiB GPU VRAM across all cards, 2.73 s OCR)
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1;opencl:cpu"
build/bline-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 --kv int4 --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --graphs 1 --vision-cpu 1 --vision-model ~/models/nemo-vision-q8
```

---

## Credits & Licensing

Built on the community NemoChonk and B-Line work by **`@TanWeiXuan`** (`#51`), **`@deriknel`** (`#53–#56`, `#72`, `#82`, `#83`, `#90`), **`@gregnetau`** (`#75`, `#79`, `#89`), **`@glorysdj`** (`#84–#87`), and **`@nicois`** (`#70`). Model weights follow the **Mistral 5 Ecosystem Open-Weight License** (`2026 - Mistral`). **B-Line** (Apache-2.0, see [LICENSE](../LICENSE) and [NOTICE](../NOTICE)) is an extensively modified fork originally based on [Xenithium](https://github.com/Niluthon/Xenithium) by **Niluthon** (Apache-2.0, not endorsed).
