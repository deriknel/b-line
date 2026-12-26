<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/bline-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="media/bline-logo-light.svg">
  <img alt="B-Line" src="media/bline-logo-light.svg" width="320">
</picture>

<h3>Run frontier local AI at full speed on Intel Arc Pro GPUs.</h3>

Chat, code, tool-call, and work with images locally — pure C++20, SYCL &amp; XMX, zero Python runtime.

[Models](#models) · [Quick Start](#quick-start) · [DBlaze Drafters](#dblaze-drafters-cross-platform) · [Hardware](#hardware--platforms) · [Release Conditions](docs/RELEASE-CONDITIONS.md) · [Docs](#documentation)

<p>
  <a href="https://github.com/nxtlvlyt/b-line/releases/latest"><img src="https://img.shields.io/github/v/release/nxtlvlyt/b-line?style=flat-square&color=0284c7&label=release" alt="Latest Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-16a34a?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/nxtlvltech"><img src="https://img.shields.io/badge/Hugging%20Face-nxtlvltech-f59e0b?style=flat-square&logo=huggingface&logoColor=white" alt="Hugging Face"></a>
  <a href="https://x.com/nxtlvltech"><img src="https://img.shields.io/badge/X-@nxtlvltech-111827?style=flat-square&logo=x&logoColor=white" alt="X @nxtlvltech"></a>
  <a href="https://github.com/sponsors/nxtlvlyt"><img src="https://img.shields.io/badge/Sponsor-nxtlvlyt-db61a2?style=flat-square&logo=githubsponsors&logoColor=white" alt="Sponsor nxtlvlyt"></a>
</p>

</div>

**Open source, local, and built for real-world throughput.** Run frontier open-weight models on 1×, 2×, or 4× Intel Arc Pro B70 / B65 / B60 / B50 and Arc B580 cards — with full **OpenAI Chat Completions (`/v1/chat/completions`)**, **OpenAI Responses (`/v1/responses`)**, and **Anthropic Messages (`/v1/messages` + `/v1/messages/count_tokens`)** APIs, built-in Web UI, clean-room cross-model **DeepSeek Engram Grafts**, **`1M` `KVQSA-V3` XMX sparse attention**, and strict, reproducible **[Release & Benchmark Conditions](docs/RELEASE-CONDITIONS.md)** (`temp=1.0` model-card headlines, full vocab, copy lookup OFF, `FAULT_DELTA = 0`).

<p align="center">
  <a href="docs/nemo-gpu-preview.md"><img src="docs/images/nemo-b70-hero.png" alt="NemoChonk-Nano-95B-A7B v1.4.4 on Intel Arc Pro B70 &amp; B60 — 238.0 tok/s on 4x B70 (+73%), 176.4 tok/s on 2x B70 (+51%), 119.6 tok/s on 2x B60 (+33%) at T=1.0, plus 5-for-5 XMX prefill over xe-serve (7,128 to 5,075 tok/s)" width="100%"></a>
</p>

<p align="center">
  <a href="docs/muse-gpu-preview.md"><img src="docs/images/muse-b70-hero.png" alt="Muse-Glimmer-1.5-30B on Intel Arc Pro B70 — 165 / 244 / 318 tok/s model-card temp=1.0, up to 399 tok/s greedy" width="100%"></a>
</p>

---

## Models

Click any model for verified speeds, packs, and setup guides. All downloadable packs ship with `SHA256SUMS` on **[Hugging Face](https://huggingface.co/nxtlvltech)**.

<details open>
<summary><b>Tencent Hy4.1-flash</b> · Tencent — <b>1× B70 Ceiling:</b> <code>117.5 tok/s</code> peak / <code>73.7</code> unseen avg (<code>1,236–1,278 PP</code>, <code>40.6 TG</code> plain, <b><code>1M</code> NIAH PASS</b>, <code>C=8</code> <code>136.4 tok/s</code>, <code>12 GB B580</code> &amp; <code>64 GB</code> Panther Lake OK); <code>2× B70</code> <code>190.6</code> pk; <code>4× B70</code> <code>228.9–237.0</code> pk (<code>v1.5.7</code>)</summary>
<br>

Native C++20/SYCL/ESIMD architecture (`src/arch/hy41/`, `42` layers, `512` routed experts, hybrid `12× DSA MLA + 30× SWA`, `4`-stream IHC, deterministic in-SLM sorted **96-tensor XMX Compressed Sparse Indexer**, native 4-layer `HY41ENG1` `FP8` Engram at `0.000 GiB` VRAM with `0.71 ms` async background prefetch, Native `SigLIP2-So400m` AnyRes GPU/AVX-512/AVX2 CPU Vision) with Battlemage Xe2 XMX DPAS `INT4-SOA16` + RCO `IQ3_S / IQ2_S / IQ2_XXS` MoE (`0` spills), `chunk=1024` XMX prefill, lock-free L1D AVX2 host MoE + bundled `hy41.xrc` hotness ranker (`83.4–86.9%` hit rate), persistent `DFly2.1` Split-K ring graphs, **`BurstEdit M=16`** (`230.8 tok/s` lossless), and **`DBlaze-FT-Hy4.1-Flash V3`** (`8/8` unanimous sweep vs stock `DFly2.1`):

| Pack / Hardware (`--kv int4 --graphs 1`) | Disk &amp; V2 KL | Plain (`Greedy / T=1.0`) | `DFly2.1` / **`DBlaze V3`** (`T=1.0` / Peak) | Prefill &amp; VRAM | Unified HF Hub |
|---|---|---|---|---|---|
| **4× Arc Pro B70 (`INT4-Main`)** | `80.53 GiB` · **`KL 0.00000`** (`100%`) | **`102.0` / `100.9 tok/s`** | `DFly` `129.0` (`148.5`) · **`DBlaze V3` `139.0` (`211.8` / `237.0` `T=0`)** · `C=8` **`331.2`** | **`2,495 → 2,859 tok/s`** (`4K–120K`, `5/5` NIAH, `3.67×` faster `120K`) | [`INT4-Main`](https://huggingface.co/nxtlvltech/Tencent-Hy4.1-Flash-B-Line/tree/main/INT4-Main) |
| **3× Arc Pro B70 (`IQ3_S Flagship RCO`)** | `71.14 GiB` · **`KL 0.01240`** (`-40.5%` KL!) | **`73.4` / `75.5 tok/s`** | `DFly ZE-8` **`114.4 tok/s`** (peak **`139.7`**) | **`1,188 tok/s`** `4K` NIAH PASS · `23.72 GiB/card` (`0` cold RAM) | [`3xB70-96GB-IQ3S-Flagship`](https://huggingface.co/nxtlvltech/Tencent-Hy4.1-Flash-B-Line/tree/main/3xB70-96GB-IQ3S-Flagship) |
| **2× Arc Pro B70 (`IQ2_XXS` / `IQ2_S RCO`)** | `46.0` / `57.6 GiB` · Pure VRAM | **`71.5 tok/s`** (`13.2 ms`) | **`DBlaze V3` `130.0` avg (`190.6` peak)** · `IQ2_S`: `183.3` peak | **`2,144–2,160 PP`** (`4K` NIAH PASS) · `0` cold-RAM offload | [`2xB70-64GB-IQ2S-Mix`](https://huggingface.co/nxtlvltech/Tencent-Hy4.1-Flash-B-Line/tree/main/2xB70-64GB-IQ2S-Mix) |
| **1× Arc Pro B70 (`IQ2_XXS-Mix`, Zero Flags)** | `45.97 GiB` · **`38/44` (`86.4%`)** | **`40.6` / `39.8 tok/s`** (`128K`: `34.3`) | **`DBlaze V3` `73.7` avg (`117.5` peak)** · `16T` desk `55.5` (`92.8` pk) · `C=8` **`136.4`** | **`1,236–1,278 PP`** (`4K–128K`) · **`1M` NIAH `710 PP`** · W-TinyLFU `93–97%` hit · `12 GB B580` `28 tok/s` | [`2xB60-48GB-IQ2XXS-Mix`](https://huggingface.co/nxtlvltech/Tencent-Hy4.1-Flash-B-Line/tree/main/2xB60-48GB-IQ2XXS-Mix) |
| **Add-Ons (`Engram-FP8` · `DBlaze V3` · `Vision-Hy41`)** | `Engram` (`61.47 GiB`, `0` VRAM) · `DBlaze V3` (`1.19 GiB`) · `Vision-Hy41` (`0.87 GiB` BF16) | `0.71 ms` async Engram | **`+13.4%` (`4× B70`) / `+11.5%` (`1× B70`)** drop-in | GPU Vision `6.8–14.6 ms` (`cos 0.9999`) or `0`-VRAM AVX-512/AVX2 CPU Vision (`1.78×`) | [`DBlaze V3`](https://huggingface.co/nxtlvltech/DBlaze-FT-Hy4.1-Flash) · [Setup Guide](docs/hy41-flash.md) |

</details>

<details>
<summary><b>B-Line Dory 2.0 (NVIDIA-Nemotron-Labs-Dory2.0-4B)</b> · NVIDIA — <code>78.5–80.3 tok/s</code> (<code>K=4 loop_draft</code>) / <code>150.7 tok/s</code> (<code>K=1</code>) / <code>300.8 tok/s</code> (<code>C=16</code>) on 1× B70 (<code>90.1%</code> read floor), <code>48.3%</code> Tech OCR Vision (<code>v1.5.3</code>)</summary>
<br>

New native C++20/SYCL/ESIMD looped hybrid **Householder-3 Gated DeltaNet + Pure-NoPE GQA (`24Q/8KV`)** engine (`src/arch/dory2/`, 14 Prelude + 24×`K` Loop + 14 Coda) with Battlemage DPAS VNNI-2 `W4_G32`/`Q8_0` kernels (`544 GB/s` = `90.1%` B70 read floor), graphed zero-extra-weight `K=1 -> K=4` self-speculation (`--dory-loop-draft 1`, `τ = 3.66–3.75`), `256K` `last_loop` `int4` KV in `6.07 GiB` (`11K` NIAH PASS), opt-in **MIT `DeepSeek-Vision-Q8` (`405.8 MiB`) + Apache-2.0 `Vision-Graft V3` (`40.15 MB`)** (`48.33%` unseen technical OCR — `82.0%` code, `76.0%` terminal, `0.45–0.78 s` GPU / `0.000 GiB` CPU, `1/6` OOD real diagrams, `0%` text degradation), and opt-in Prelude Layer-1 DeepSeek Engram pilot (`72.05 MiB`, OFF by default):

| Pack / Hardware (`1× Arc Pro B70`, `--kv int4`) | Disk &amp; Live KL | `K=4` `loop_draft` (`T=1.0 / Greedy`) | `K=1` Elastic / `C=16` | `4K` Prefill (`K=4 / K=1`) | Unified HF Hub |
|---|---|---|---|---|---|
| **Flagship Near-Lossless (`Q8_0`)** (B70/B60/B50/B580/B390) | `4.07 GiB` · `KL 0.00078` | **`59.5` / `63.1 tok/s`** (`49.1` plain) | **`113.0`** / **`251.5 tok/s`** | **`1,027` / `2,503 tok/s`** | [`Q8_0`](https://huggingface.co/nxtlvltech/NVIDIA-Nemotron-Labs-Dory2.0-4B-B-Line/tree/main/Q8_0) |
| **Ultra-Compact (`W4_G32-Q8`)** (8–12 GB GPUs / 16 GB laptops) | `2.69 GiB` · `KL 0.04371` | **`78.5` / `80.3 tok/s`** (`66.1` plain) | **`150.7`** / **`300.8 tok/s`** | **`1,043` / `2,547 tok/s`** | [`W4_G32-Q8`](https://huggingface.co/nxtlvltech/NVIDIA-Nemotron-Labs-Dory2.0-4B-B-Line/tree/main/W4_G32-Q8) |
| **Opt-In Add-Ons (`Vision-Graft` · `DeepSeek-Vision-Q8` · `Engram-L1`)** | `40.15 MB` + `405.8 MiB` · `72.05 MiB` (OFF by default) | `0.45–0.78 s` GPU OCR (`+0.41 GiB`) / `0.000 GiB` CPU | `48.33%` tech OCR (`82%` code / `76%` term) | `0.0000%` text delta | [`NVIDIA-Nemotron-Labs-Dory2.0-4B-B-Line`](https://huggingface.co/nxtlvltech/NVIDIA-Nemotron-Labs-Dory2.0-4B-B-Line) |

</details>

<details open>
<summary><b>B-Line Cascade 3 (Nemotron-Labs-Cascade-3-30B-A3B)</b> · NVIDIA — <code>157.0 tok/s</code> (<code>T=1.0</code>) / <code>160.1 tok/s</code> (Greedy, <code>195.2</code> p90) w/ <code>DBlaze-V2</code> on 1× B70, <code>704 tok/s</code> 2× B70 <code>C=16</code>, <code>+12.5 pp</code> DeepSeek Engram (<code>v1.5.2</code>)</summary>
<br>

New native C++20/SYCL/ESIMD 52-layer hybrid **Mamba-2 + Pure-NoPE GQA (`32Q/2KV`) + ReLU² MoE (`128E top-6`)** engine (`src/arch/nemotron_h/`) with `dt_min=0.0` `>16K` Mamba-2 stability fix, ESIMD XMX `dpas<8,8>` NoPE FlashAttention (`4.63×` @ 128K), ESIMD router + slim 128-GRF NVFP4 MoE (`97.7%` of B70 read floor), shared `TpGpuSampler`, `TP2 + EP2` (`WIRE_I8=1`), `DBlaze-V2` drafter (`+0.24 GiB` INT4), and clean-room Layer-1 DeepSeek Engram grafting (`63.04 MiB`, `tau = 0.70`, `0.000%` shuffled fires):

| Pack / Hardware | Quant & Context | Decode (`T=1.0` / Greedy) | Prefill (`4K / 32K / 128K`) | Unified HF Hub |
|---|---|---|---|---|
| **1× Arc Pro B70 / B60** (`17.58 GiB`, `KL 0.0321`) | `NVFP4-Q8` + `DBlaze-V2` (`--drafter-int4 1`) | **`157.0` / `160.1 tok/s`** (`130.3` / `131.5` plain; `195.2` p90) | **`3,037 / 2,697 / 1,875 tok/s`** | [`B70-B60-NVFP4-Q8`](https://huggingface.co/nxtlvltech/Nemotron-Labs-Cascade-3-30B-A3B-B-Line/tree/main/B70-B60-NVFP4-Q8) |
| **2× Arc Pro B70 (`TP2+EP2`)** | `NVFP4-Q8` + `DBlaze-V2` (`1M` `int8` KV in `10.74 GiB/card`) | **`148.0+` / `155.5+ tok/s`** (`C=16`: **`704.3 tok/s`**) | **`4,677 / 4,215 / 3,068 tok/s`** | [`B70-B60-NVFP4-Q8`](https://huggingface.co/nxtlvltech/Nemotron-Labs-Cascade-3-30B-A3B-B-Line/tree/main/B70-B60-NVFP4-Q8) |
| **1× Arc Pro B50 (16 GB)** | `IQ3_S` (`14.83 GiB`, `KL 0.0625`) or `1M-Mix` (`13.29 GiB`, `KL 0.0879`) | `100+ tok/s` (`XEN_CASCADE3_CPU_EMBED=1`) | `256K–1M` `int4` KV | [`B50-16GB-IQ3_S`](https://huggingface.co/nxtlvltech/Nemotron-Labs-Cascade-3-30B-A3B-B-Line/tree/main/B50-16GB-IQ3_S) · [`B50-16GB-1M-Mix`](https://huggingface.co/nxtlvltech/Nemotron-Labs-Cascade-3-30B-A3B-B-Line/tree/main/B50-16GB-1M-Mix) |
| **1× Arc B580 (12 GB)** | `IQ2_S` (`11.61 GiB`) or `IQ2_XS` (`10.69 GiB`) + `DBlaze-V2` | **`97.1 tok/s`** in `11.02 GiB` (`XEN_CASCADE3_CPU_EMBED=1`) | `64K–128K` `int4` KV | [`B580-12GB-IQ2_S`](https://huggingface.co/nxtlvltech/Nemotron-Labs-Cascade-3-30B-A3B-B-Line/tree/main/B580-12GB-IQ2_S) · [`B580-12GB-IQ2_XS`](https://huggingface.co/nxtlvltech/Nemotron-Labs-Cascade-3-30B-A3B-B-Line/tree/main/B580-12GB-IQ2_XS) |
| **Add-Ons (`DBlaze-V2` · `Engram-L1-V3` · `Vision-Graft`)** | `+0.24 GiB` drafter · `+79 MiB` Engram (`+12.5 pp` strict / `+5.0 pp` entity / `+8.3 pp` CAD) · `39.5 MB` Vision preview (`43.7%` tech OCR) | `0.000%` shuffled fires (`420` items) | — | [`Nemotron-Labs-Cascade-3-30B-A3B-B-Line`](https://huggingface.co/nxtlvltech/Nemotron-Labs-Cascade-3-30B-A3B-B-Line) |

</details>

<details open>
<summary><b>B-Line Mini (Inkling-2-Mini 26B-A3B)</b> · Thinking Machines — <code>77.5–81.0 tok/s</code> (<code>T=1.0</code>) / <code>89.4–89.6 tok/s</code> (Greedy) on 1× B70, <code>63.85 tok/s</code> in <code>11.18 GiB</code> for 12 GB B580, <code>2.68×</code> 128K <code>KVQSA</code> (<code>v1.5.1</code>)</summary>
<br>

New native C++20/SYCL/ESIMD looped-transformer architecture (`src/arch/inkling2/`, 6 Prelude + 12×3 Loop + 6 Coda = 48 visits) with cooperative-SLM prefill (`1.80×`), GPU-resident `DFlare` sharing `lm_head` (`-463 MiB`), `--drafter-int4 1`, native SOA-16 BF16-XOR `IQ3_S`/`IQ2_S` ESIMD MoE kernels, Post-Loop Coda Layer-18 DeepSeek Engram grafting (`+56.3 MiB`, `+0.13 ms/step`, `25/25` bit-exact `alpha=0`), plus **`v1.5.1` native `45 MB` Global `KVQSA`** (`--qsa-model`) and **`31 MB` Q8 1-Loop `SelfSpecLoRA`** (`--selfspec-lora`), plus **`v1.5.2` native `316 MiB` `Vision-Q8`** (`10.8 ms` GPU / `+0.000 GiB` `--vision-cpu 1`):

| Tier &amp; Target GPU (Resident VRAM Verified on `1× B70`*) | Quant Mix (`Q8_0` Trunk) | Disk Size | Top-5 KL (`int8`) | Resident VRAM (w/ `DFlare` + Ctx) | `T=1.0` `DFlare` (`Plain`) | *Greedy `T=0.0` (Separate)* |
|---|---|---:|---:|---:|---:|---:|
| **Tier 1 (`1× B70 / B60`)** `nvfp4-mxfp8-q8` | `20 NVFP4 + 4 MXFP8` | `16.20 GiB` | **`0.00032`** | `17.72 GiB` (`64K`) | **`77.5–81.0`** (`53.8` Plain) | **`89.4–89.6`** (`4K` prefill **`2,206`**, `C=8` **`142–145`**) |
| **Tier 2 (`1× B50 16 GB`)** `b50-iq3s` | `24 IQ3_S` | `11.78 GiB` | **`0.07794`** | **`14.87 GiB`** (`256K`, `< 15.2`) | **`50.06`** (`43.48` Plain) | **`54.15`** (`4K` `1,191`†, `C=8` `129.5`, `5/5` rubric) |
| **Tier 3A (`1× B580 12 GB` Hero)** `b580-iq2s-mix` | `6 IQ3_S + 18 IQ2_S` | `9.84 GiB` | **`0.11495`** | **`11.18 GiB`** (`32K` `i8`) / **`11.34 GiB`** (`64K` `i4`) | **`63.85`** (`32K`) / `49.69` (`64K`) | **`58.06`** (`64K`, `4K` `1,197`†, `5/5` rubric) |
| **Tier 3B (`1× B580 12 GB` 128K)** `b580-iq2s` | `24 IQ2_S` | `9.19 GiB` | **`0.12817`** | **`11.22 GiB`** (`128K`, `< 11.4`) | **`51.24`** (`47.09` Plain) | **`56.50`** (`4K` `1,200`†, `5/5` rubric) |

*\*Compact tiers verified on `1× B70` enforcing `< 15.2 GiB` (`B50`) and `< 11.4 GiB` (`B580`) resident VRAM via `/proc/PID/fdinfo`; physical `B50`/`B580` throughput scales with memory bandwidth. †Compact-tier `4K` prefill (`1,191–1,200 tok/s`) was measured against the Milestone-2 `1,247 tok/s` Tier-1 baseline (`95.4–96.2%` of baseline) prior to Wave-2 cooperative-SLM (`2,206 tok/s`). On Tier-1 `DFlare`, zero-flag `depth=5` is the speed default (`0/10` full-512-tok greedy string parity vs Plain; `depth=3` achieves `7–8/10` at `64.4–64.9 tok/s`; compact `T2`/`T3B` verified `3/3` bit-exact Plain vs `DFlare`).*

- **`v1.5.1` Native `45 MB` Global `KVQSA` (`--qsa-model`, `1× B70`, Copy OFF, `+0.092 GiB` @ `64K–128K`, `+0.158 GiB` @ `256K`, `FAULT_DELTA = 0`):** `128K` + `DFlare` hits **`46.40 tok/s` `T=1.0` (`2.06×` / `+106.1%` vs Dense `22.51`)** / **`79.32 tok/s` Greedy (`2.68×` / `+167.6%` vs `29.64`, `NIAH PASS`)**; `128K` Plain **`46.49` (`1.56×`) / `46.64` (`1.56×`)**; `256K` Plain **`45.84` (`2.09×`) / `46.15` (`2.10×`, `NIAH PASS`)** — flat `45.15–46.78 tok/s` across `64K–256K`! Multi-slot `C=4 @ 32K` (`128K` live, SYCL graphed): **`75.14 tok/s`** agg, `4/4` NIAH PASS.
- **`v1.5.1` Native `31 MB` Q8 1-Loop `SelfSpecLoRA` (`--selfspec-lora`, Copy OFF, `31.39 MiB` weights = `19.3×` smaller than `606.35 MiB` `mtp.safetensors`, `+51–56 MiB` total VRAM = `8.4×` smaller than `DFlare-i4`, `FAULT_DELTA = 0`):** On `12 GB B580` packs (verified on `1× B70`), `bline-mini-b580-iq2s` hits **`49.26` (`T=1.0`) / `52.87` (Greedy) @ `64K` in `10.62 GiB`** and **`49.50` (`+1.8%`) / `52.63` (`+7.9%`) @ `128K` in `11.15 GiB`**; Tier-1 `32K` hits **`51.75 tok/s` (`+25.1%` vs Plain `41.38`, `NIAH PASS`)** and coexists with `--qsa-model` (`46.76 tok/s`, `NIAH PASS`, `+119 MiB` = `+51 MiB` SelfSpec + `+68 MiB` `32K` KVQSA). *(On `24–32 GB` cards at short context, `DFlare` remains the short-context speed leader at `77.5–89.6 tok/s` vs `SelfSpecLoRA` Copy-OFF `53.86`/`56.22` &amp; Copy-ON `57.35`/`58.68`, `8/8` `prefix64` parity.)*
- **Links:** [Hugging Face Collection (8 repos: 4 Quant Tiers + `DBlaze-FT V4`, Coda `L18` Engram, `KVQSA`, `SelfSpecLoRA`)](https://huggingface.co/collections/nxtlvltech/b-line-mini-inkling-2-mini-26b-a3b-for-intel-arc-b-line-6b2b291a29dd552d52c7c833)

</details>

<details open>
<summary><b>NemoChonk-Nano-95B-A7B</b> · Mistral — <code>238.0 / 176.4 tok/s</code> (4× / 2× B70), <code>119.6 tok/s</code> (2× B60), <code>7,128 → 5,075 tok/s</code> XMX Prefill, <code>1M</code> NIAH 4/4, L1 Engram V3</summary>
<br>

Full `v1.4.4` stack: **6-kernel XMX prefill** beating `xe-serve` **5-for-5 from `4K` to `256K`** on `2× B70` (`7,128` 4K, `6,254` 32K, `5,812` 64K, `5,440` 128K, **`5,075` 256K = `2.65×`!**; **`2,013 tok/s` at `1M` NIAH `4/4 PASS`**, saving `-5.1 min` TTFT), **fused small-row MXFP4 MoE + ESIMD streams/`wht64` + graph-safe 128-GRF DSA + 256-bin/1-DMA `TpGpuSampler`** pushing **zero-flag `build/bline-server`** to **`238.0 tok/s`** on `4× B70` (`+73.1%` vs `v1.4.2`, `+11.8%` vs `v1.4.3`), **`176.4 tok/s`** on `2× B70` (`+50.9%` vs `v1.4.2`, beating `xe-serve` `172.2` peak out of the box!), and **`119.6 tok/s`** on `2× B60` Mixed Pack (auto pack-aware IQ `cut=0.25`), first-class **`bline-server` &amp; `bline-bench`** aliases (`-> xenithium-server`/`xenithium-bench`), plus community PRs **`#70`** (`@nicois` HEIC/AVIF/WebP), **`#84–#87`** (`@glorysdj` Intel Panther Lake `Arc B390` iGPU), **`#89`** (`@gregnetau` deep-context GQA), and **`#90`** (`@deriknel` live free-VRAM `fit_batch`).

| Setup (`build/bline-server`, Zero-Flag, 10 Held-Out 5-Domain Prompts, Copy Lookup OFF) | Mode | Peak VRAM / Card | **Model-Card `T=1.0, p=0.95` Decode / Wall `tok/s`** | *Greedy `T=0.0` (Separate)* |
|---|---|---:|---:|---:|
| **4× Arc Pro B70 `TP4`** (`MXFP4 + Q8_0`, `1M` ctx `--kv int4`) | **Zero-Flag Wide-Tree** (`tw7, cut=0.25`) | `15.21 GiB` | **`238.0`** / `231.3` *(med `248.3`; **`+73.1%`** vs `v1.4.2`, **`+11.8%`** vs `v1.4.3`; Plain `184.2`)* | **`264.2`** / `256.3` *(med `268.9`)* |
| **2× Arc Pro B70 `TP2`** (`MXFP4 + Q8_0`, `1M` ctx `--kv int4`) | **Zero-Flag Wide-Tree** (`tw5, cut=0.08, t=1.5`) | `27.69–27.90 GiB` | **`176.4`** / `172.0` *(3-run mean; **`+50.9%`** vs `v1.4.2`, beats `xe-serve` `172.2` OOTB; Plain `134.4`)* | **`186.2–187.0`** *(med **`195.2`**)* |
| **2× Arc Pro B60 `24 GB`** (`Mixed Pack`, `KL 0.0568`, `128K --kv int4`)* | **Zero-Flag Auto IQ** (`tw5, cut=0.25`) | `21.95–23.20 GiB`* | **`119.6`** / `117.2` *(med `123.5`; **`+33.0%`** vs `v1.4.2`, **`+3.3%`** vs `v1.4.3`)* | **`126.3`** / `123.7` |
| **1× Arc Pro B70 `TP1`** (`IQ2_S+IQ2_XXS` `28.5 GiB`, `32K --kv int4`, exp.) | Plain (`iq_xmx=1`, `4K` **`1,344 tok/s`** = **`5.44×`**) | `28.99 GiB` | **`61.9`** *(`PROMPTS_5`, `16.21 ms/step`)* | **`62.1`** *(`16.16 ms/step`)* |

*\*`2× B60` Mixed Pack (`41.38 GiB`) verified on `2× B70` with `XEN_NEMO_BATCH=1024` (`21.95 GiB/card` 4K prefill `4,450 tok/s`, `22.03 GiB/card` 128K prefill `3,596 tok/s`, `22.999` READY / `23.202 GiB` peak post-6-graphs under pinned batch + `head_w4=1`; real 24 GB B60 runs unpinned PR `#90` `fit_batch` enforcing the `0.5 GiB` reserve `<= 22.8 GiB/card`).*

<p align="center">
  <a href="docs/nemo-gpu-preview.md"><img src="docs/images/nemo-quant-pareto.png" alt="NemoChonk-Nano-95B-A7B Quantization Quality vs Size Pareto Frontier — B-Line MXFP4+Q8 (KL 0.00467) and 2x B60 Mixed Pack (KL 0.05681)" width="100%"></a>
</p>

- **5-for-5 Prefill &amp; `1M` NIAH (`2× B70`, `--kv int4`):** `4K` **`7,128`** · `32K` **`6,254`** · `64K` **`5,812`** · `128K` **`5,440`** · **`256K` `5,075 tok/s`** (**`2.65×`** vs `xe-serve` `1,912`); **`4× B70` peer quad:** `4K` **`6,369`** → `128K` **`5,059`** → `256K` **`4,691 tok/s`**; **`1M` NIAH `4/4 PASS` at `2,013 tok/s`** (`28.84 GiB/card`, `1.62×` faster, `-5.1 min` TTFT).
- **Concurrency (`--slots 8 --graphs 1`, `ctx=16K`, `T=1.0`, Copy OFF, Zero-Flag):** **`4× B70`** `C=4` **`394.4`** wall (`488.1` sum-dec), `C=8` **`491.1`** wall (**`682.1`** sum-dec, `85.3/u`; Greedy **`500.0`** wall / **`708.3`** sum-dec); **`2× B70`** `C=2` **`272.0`** wall (`295.1` dec), `C=4` **`323.6`** wall (`388.0` dec), `C=8` **`387.6`** wall (`526.5` sum-dec; Greedy **`402.3`** wall) — Issue `#72` `1→4→1` drain PASS, `10/10` `LL10` exact lossless on both `4× B70` (`340.1 tok/s`), `2× B70` (`299.7 tok/s`), and `2× B60` Mixed (`194.6 tok/s`).
- **v1.4.5 Wave-3, Vision (`#59`) &amp; v1.5.0 Engram Graft V3:** Stacked `GDP_STATE_ESIMD=2` + fused `b.attn_kv` pushes zero-flag `C=1` `T=1.0, p=0.95, top_k=0` Copy OFF to **`239.5 tok/s`** (`4× B70`) and **`181.4 tok/s`** (`2× B70`), plus `4× B70` `C=8` multi-slot (`--slots 8, ctx 64K`) **`523.72 tok/s`** agg (`74.15/user`), preserving `2× B60` Mixed Pack IQ `cut=0.25` headroom (`<= 22.8 GiB/card`); 30-layer Pixtral Vision OCR **`1.09 s`** GPU (`+1.71 GiB` Card 0 only, `84 ms` warm encode) or **`2.73 s`** CPU (`+0.000 GiB` VRAM), now with multimodal `role="tool"` image support (`#59`); PR `#82` `--kv-spill-dir` **`3/3` byte-exact** cold-restart restore; **`v1.5.0` DeepSeek Layer-1 Engram Graft V3** (`72.05 MiB` on-disk adapter, `d=3072`, plus `basalt_pr3932` export) lifts held-out factual QA **`71.7% → 82.5%`** strict (`86.7% → 92.5%` entity, `0/180` shuffled fires); `FAULT_DELTA = 0`.
- **Links:** [NemoChonk `v1.4.4` GPU Guide](docs/nemo-gpu-preview.md) · [CPU Preview](docs/nemo-cpu-preview.md) · [`MXFP4 + Q8_0` Pack](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line/tree/main/MXFP4-Q8) · [`2× B60` Mixed Pack](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line/tree/main/2xB60-Mixed) · [`DBlaze-2 V2` Drafter](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2) · [`Vision Q8` Pack](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line/tree/main/Vision-Q8) · [`Engram L1 Graft V3`](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3)

</details>

<details open>
<summary><b>Muse-Glimmer-1.5-30B</b> · Meta — <code>165 / 244 / 318 tok/s</code> (1× / 2× / 4× B70, <code>temp=1.0</code>)</summary>
<br>

Full `v1.4.1` stack: official Meta INT4 QAT `g256` XMX repack (`scripts/muse/build_qat_pack.py`), fused INT8-g32 PCIe mailbox (`XEN_MUSE_WIRE_I8=1`), rotated 4-bit KV (`--kv int4`, **`8× 1M` live** on 2×/4× B70), multi-slot `--slots 1..8`, **57×** prefix cache + `snap_fork`, **111 ms** Host-RAM KV restore (`--kv-spill-dir ram`), GPU &amp; zero-VRAM CPU **Vision** (`22/22`), native recipient/tool parser (`200/200`), and lossless `--copy-lookup 1`.

| Setup (`xenithium-server`, QAT `g256`, Copy Lookup OFF) | Drafter | Model-Card `temp=1.0` (Pooled / Med) | Greedy `temp=0.0` (Labeled Separately) |
|---|---|---:|---:|
| **1× Arc Pro B70** (`tw23`) | **DBlaze-P8 Full (2.77B)** | **165.4 / 164.7 tok/s** *(Stock `158.5/157.6`)* | **196.8 / 198.8 tok/s** *(Stock `188.4/186.9`)* |
| **2× Arc Pro B70 TP2** (`tw15`) | **DBlaze-P7 / P8 Full** | **243.7 / 244.3 tok/s** *(P7; P8 `239.2/241.9`)* | **295.4 / 302.6 tok/s** *(P8; +11.6% vs Stock `271.2`)* |
| **4× Arc Pro B70 TP4** (`tw15`) | **DBlaze-P7** | **308.0 / 317.9 tok/s** *(decode)* | **392.0 / 399.4 tok/s** *(decode)* |

- **Concurrency &amp; 4-Bit KV (`2× B70`, `temp=1.0`):** `8× 8K` = **`507.8 tok/s`** (`62.5/user`); `8× 128K` = **`323.1 tok/s`** (`39.9/user`, `128K` KV = `965 MB` `int8` / `526 MB` `int4`); **`8× 1M`** live in `48.42 GiB` (`1M` KV = `3.69 GiB` `int4` vs `6.76 GiB` `int8`).
- **v1.4.5 Zero-Flag, Vision (`#77`) &amp; Copy Lookup:** Zero-flag `DBlaze-P8` defaults (`depth=15, draft_vocab=0`) + on-device `TpGpuSampler` (`k=0`) lift zero-flag `T=1.0, p=0.95, top_k=0` (`10×512`, Copy OFF) to **`155.1 tok/s`** (`2× B70`, **`+37.5%`** vs `v1.4.4`) and **`193.1 tok/s`** (`4× B70`, **`2.39×`** vs Plain; Greedy `175.3 / 231.2`, `10/10 LL10`). GPU Vision `63–85 ms` (`+1.99 GiB` Card 0 only) or CPU Vision (`+0.000 GiB` VRAM), `0.0%` text decode regression, with multimodal `role="tool"` images verified (`#77`). Paired `OFF vs ON` code editing with `--copy-lookup 1`: `517.7 → 1,165.5 tok/s` (`temp=1.0`), `611.2 → 1,781.5 tok/s` (`temp=0.0`).
- **v1.5.1 Multi-Slot &amp; SYCL-Graphed `KVQSA-V3 XMX` (`--qsa-model`, `--slots 1..16`, Copy OFF, `FAULT_DELTA = 0`):**
  - **Single-Card `1× B70` `1M` (same `1,000,000`-tok prompt as `v1.5.0`, `--slots 1`, SYCL-graphed `qsa=1`):** **`101.74 tok/s` `T=1.0` (`1.86×` / `+86.0%` vs `v1.5.0` `54.70`)** and **`189.32 tok/s` Greedy** in **`21.85 / 21.72 GiB`** resident VRAM (`NIAH PASS`; verified on `1× B70`, within `24 GB` B60 VRAM envelope; not yet benchmarked on physical B60); `256K` Host-RAM **`70.89` (`T=1.0`) / `96.49 tok/s` (Greedy, `2.43×` vs `v1.5.0` `39.65`)** in `17.37 GiB`.
  - **Multi-Slot `2× B70` `8 × 120K` (`960,000` live KV, `--slots 8`, `DBlaze-P8`, `8/8` NIAH PASS):** Host-RAM Global KV (`XEN_MUSE_KV_HOST=1`, only **`10.59 GiB/card`**) hits **`418.73 tok/s` `T=1.0` (`1.46×` / `+46.0%` vs Dense Host-KV `286.77`, and `+48.1%` vs Dense GPU-VRAM `282.68` while saving `-0.88 GiB/card`!)** and **`720.39 tok/s` Greedy (`1.43×`, `99.1%` of GPU-VRAM `KVQSA` speed!)**; GPU-VRAM (`12.42 GiB/card`) hits **`323.79 tok/s` `T=1.0` (`+14.5%`)** / **`726.77 tok/s` Greedy (`+25.6%`)**; Plain `C=8 T=0.0` **`124.56 tok/s` (`+6.4%` throughput; `18.87 vs 21.18 ms/step` = `1.12×` step speedup)**.
- **v1.5.0 `1M` `KVQSA-V3 XMX`, Engram Graft &amp; Community PRs (`#88`, `#96`, `#81`, `#97`):**
  - **`KVQSA-V3 XMX` (`--qsa-model`, `--slots 1`):** `2× B70` `1M` (`999,999`-tok suite prompt, `--kv int4`) hits **`77.44 tok/s` `T=1.0` (`1.83×`)** / **`151.50 tok/s` Greedy (`1.87×`)** (`13/13` `2× B70` `v1.5.0` suite NIAH PASS); **`1× B70` single-card `1M` (`1,000,000`-tok suite prompt) uses `21.85 GiB` resident VRAM** (verified on `1× B70`, within `24 GB` B60 VRAM envelope; not yet benchmarked on physical B60) at **`54.70 tok/s` `T=1.0` (`2.57×`)** / **`163.92 tok/s` Greedy (`2.87×`)**, plus `256K` Host-RAM **`126.30 tok/s` `T=1.0` (`2.94×`)** and `512K` Host-RAM **`85.06 tok/s` Greedy (`3.23×`)** (`11/11` `1× B70` `v1.5.0` suite NIAH PASS).
  - **Multi-Slot &amp; PRs (`@gregnetau`):** `2× B70` `C=8 × 120K` (`960K` live KV tokens in `11.47 GiB/card`) hits **`381.78 tok/s` `T=1.0`** (`8/8` NIAH); `PR #88` (`32`-row speculative steps, `--slots` up to `16`); `PR #96` (pinned host snapshots); `PR #81` (`XEN_MUSE_PARTS=1` cuts worst `4× B70` multi-stream decode pause **`2.16×`**, `852.6 → 394.4 ms`, while speeding `36K` prefill **`+20.9%`**); `PR #97` (`XEN_MUSE_I4_ATTN=1` speeds `90K` int4 prefill **`+7.3%`** and decode **`+3.4%`**, guarded cleanly with `!use_trained`).
  - **Engram Graft + Copy Lookup Fix:** Clean-room DeepSeek Layer-1 Engram (`--engram-graft`, `160–165 MiB` GPU VRAM on Muse `d=6656`) now lifts `TreeBridgeBatch::kMaxRows` to `512` (fixing `--engram-graft --copy-lookup 1` `copy_max_rows=96` verified live on `1× B70 --slots 4` at `232.4 tok/s`, `4× 8/8` exact, `0` faults).
- **Links:** [Muse GPU Guide](docs/muse-gpu-preview.md) · [Engram Graft Guide](docs/engram-graft.md) · [Unified Hugging Face Repo](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line) · [HF Collection](https://huggingface.co/collections/nxtlvltech/muse-glimmer-15-30b-for-intel-arc-pro-b70-b-line-6b280d38faec90e5a11d77ab) · [DeepSeek Engram Grafts Collection](https://huggingface.co/collections/nxtlvltech/deepseek-engram-grafts-cross-platform-6b2b101729dd552d52c47cc9)

</details>

<details>
<summary><b>Qwen4-35B-A3B</b> · Qwen — <code>322–334 / 439–443 tok/s</code> (1× / 2× B70), <code>1,122 tok/s</code> @ 16 users</summary>
<br>

![Qwen4-35B-A3B on Intel Arc Pro B70](docs/images/hero.png)

| Metric (4-bit experts, int8 dense, DFlash-2 on, 1M ctx) | 2× Arc Pro B70 | 1× Arc Pro B70 |
|---|---:|---:|
| 1 user decode | **439–443 tok/s** | **322–334 tok/s** *(141 drafter off)* |
| 16 users concurrent total | **1,122 tok/s** | **773 tok/s** |
| Longest prompt tested | **1M tokens** | **192K tokens** |

- **`v1.4.5` Full Stack (`bline-server`, `--kv int8 --prefix-cache 0`, Copy OFF):** Integer XMX `u8×s8` QSA prefill (`2.85×` faster `128K` attention) + 256B ESIMD `HC` mixers + Level-Zero BCS 3-stage `INT8-g32` prefill AllReduce + `INT8-g32` decode wires + shared `TpGpuSampler` + PR `#93` (`@glorysdj` BF16 `qkvz` prompt GDN) deliver **`9,101 / 8,803 / 8,493 tok/s`** (`4K / 32K / 128K`, **`+32.6%–34.3%`**) on `2× B70` and **`8,269 / 7,475 tok/s`** (`4K / 128K`, **`+46.0%`**) on `1× B70`, plus `2× B70` `DBlaze-FT` **`300.7 tok/s`** (`T=1.0, p=0.95, top_k=20`, `10×512`) and **`285.6 tok/s`** (`top_k=0`, **`+67.3%`** vs `v1.4.4`; Greedy `T=0.0` separate `334.4`, `10/10 LL10`; Code-Edit Greedy `--copy-lookup 1` **`576.4 tok/s`**, `3/3` bit-exact).
- Supports **8-bit experts** (`--bits 8`, KL `0.0272` vs `0.0445`), experimental **12 / 16 GB small-card mode** (`--small-cards`), and optional agent/tool-tuned **`DBlaze-FT`** drafter (`+15–17%` on agent &amp; tool workloads).
- **Links:** [Qwen4 Guide](docs/qwen4-35b-a3b.md) · [Small Cards (12/16 GB)](docs/SMALLCARD.md) · [Hugging Face Collection (`1,500+` downloads)](https://huggingface.co/collections/nxtlvltech/qwen4-and-qwen38-for-intel-arc-pro-b70-b-line-6b284d95f4db6fa5d5a64c7c)

</details>

<details>
<summary><b>Qwen3.8-Flash-Next</b> · Qwen — 4× B70 Sparse QSA, <code>262K–1M</code> multi-user serving</summary>
<br>

- Multi-card peer fabric (`scripts/install.sh --model qwen38`) with trained `K8V4` QSA, DFlash-2 speculative decoding, and async NVMe Tier-2 KV spill.
- **Links:** [Qwen3.8 Guide](docs/qwen38.md) · [Trained QSA Notes](docs/trained-k8v4-qsa.md) · [Hugging Face Pack](https://huggingface.co/nxtlvltech/Qwen3.8-Flash-Next-B-Line-int4)

</details>

<details>
<summary><b>DeepSeek-V4.1-Flash</b> · DeepSeek — 6× B70, <code>1M</code> context &amp; NVMe slot reload</summary>
<br>

- Custom B-Line IQ quantization kernels (`XEN_DS41_IQ_XMX=1`), resident Engram tables, and `~7.3 s` engine / `11.1 s` wall `1M` NVMe slot reload.
- **Links:** [DeepSeek Guide](docs/deepseek.md) · [IQ Formats](docs/ds41-iq-formats.md) · [Hugging Face Collection](https://huggingface.co/collections/nxtlvltech/deepseek-v41-flash-for-intel-arc-pro-b70-b-line-6b284d95fa481a47713b6e48)

</details>

---

## Quick Start

### Option 1 — One-command installer (Qwen4 / Qwen3.8 on Ubuntu 26.04)

```bash
git clone https://github.com/nxtlvlyt/b-line && cd b-line
scripts/install.sh --dry-run     # inspects GPUs, RAM, and disk — changes nothing
scripts/install.sh               # installs driver, builds engine, downloads verified pack & serves
```

- **Web UI:** `http://127.0.0.1:8000/ui` (key at `~/.local/share/bline/api-key`, never printed).
- **Coding Tools:** Connect Codex CLI, OpenCode, Cline, Continue, Open WebUI, or Claude Code → **[Connect your tools](docs/connect.md)**.
- **Day-2 Control:** `scripts/bline-ctl.sh status | ui | doctor | logs | update | stop | start`.

### Option 2 — Build from source (Muse-Glimmer 1.5 `v1.4.1`, all models)

```bash
git clone https://github.com/nxtlvlyt/b-line && cd b-line
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DXENITHIUM_BUILD_TESTS=ON
cmake --build build --target bline-server xenithium-muse-engine xenithium-test-chat-muse -j8
```

`build/bline-server` and `build/bline-bench` are created automatically alongside the compatible `xenithium-server` and `xenithium-bench` binaries. See **[docs/muse-gpu-preview.md](docs/muse-gpu-preview.md)** for ready-to-paste `1×`, `2×`, and `4×` B70 launch commands and `scripts/muse/build_qat_pack.py`.

---

## DBlaze Drafters (Cross-Platform)

<p align="center">
  <a href="https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8"><img src="docs/images/muse-dblaze-p8-h2h.png" alt="DBlaze-P8 2.77B Full-Weight vs Meta Stock head-to-head on Intel Arc Pro B70" width="100%"></a>
</p>

Our zero-contamination **DBlaze** speculative drafters are trained purely inside Intel Arc Pro B70 VRAM (including the **2.77B full-weight unfrozen** `Muse DBlaze-P8` on 8× B70) and published for the **entire local AI community**:

- **Standard Hugging Face `safetensors`** — drop-in format for B-Line and other DFlash-2 / DFly2.1 compatible engines, including our new **`DBlaze-FT-Hy4.1-Flash V3`** ([`nxtlvltech/DBlaze-FT-Hy4.1-Flash`](https://huggingface.co/nxtlvltech/DBlaze-FT-Hy4.1-Flash), `8/8` sweep, **`+13.4%`** on `4× B70` / **`+11.5%`** on `1× B70`, under Tencent Hy License v1.0).
- **Native `llama.cpp` GGUF (`bf16`, `q8_0`, `q4_k_m`)** — `arch=dflash`, `81/81` tensors verified with `gguf.GGUFReader`, ready for `llama.cpp` DFlash builds on NVIDIA, AMD, Intel, and Apple Silicon.

👉 **[Browse DBlaze Speculative Drafters Collection on Hugging Face](https://huggingface.co/collections/nxtlvltech/dblaze-speculative-drafters-cross-platform-6b284d950f70562767078ac7)**

---

## Independent Writeups & Community Benchmarks

Community engineers and independent labs testing **B-Line** and **DBlaze** on real Intel Arc Battlemage hardware:

- **nanowire.sh** — [*From 31 to 200 tok/s: Muse Glimmer 1.5 (30B, QAT INT4) on One Intel Arc Pro B70*](https://nanowire.sh/logs/muse-glimmer-arc-pro-b70/) (`118–201 tok/s` daily coding/chat, `584–908 tok/s` lossless file edits, `2,675 tok/s` 23K prefill, `2× 256K` `int8` KV + GPU Vision on `1× B70`)
- **Qiita (`@h-nabata`)** — [*Running Qwen4 at 600+ tok/s on Intel GPUs (B-Line + DFlash2, 2× Arc Pro B70)*](https://qiita.com/h-nabata/items/c83ea2a973df647f3844)
- **Qiita (`@h-nabata`)** — [*Inference Engine Shootout on Qwen4-35B-A3B (2× Arc Pro B70)*](https://qiita.com/h-nabata/items/906ac25b0dfc8c048ae5) *(B-Line was the only tested engine to scale cleanly from `1× → 2× B70`)*
- **Qiita (`@h-nabata`)** — [*Testing NemoChonk (Mistral 5 Nano Preview) on B-Line + 2× Arc Pro B70*](https://qiita.com/h-nabata/items/030e61934c1c89c5b83f)
- **r/IntelArc Community** — [*Qwen4-35B-A3B on 2× Arc Pro B70 at 462 tok/s decode, 1M context on PCIe 3.0*](https://www.reddit.com/r/IntelArc/comments/1yg5yys/qwen435ba3b_on_2_intel_arc_pro_b70_with_462_toks/)
- **GitHub Replications (`label:replication`)** — [`#34`](https://github.com/nxtlvlyt/b-line/issues/34) (`2× B70` `417 / 1,148 tok/s` Qwen4), [`#57`](https://github.com/nxtlvlyt/b-line/issues/57) & [`#104`](https://github.com/nxtlvlyt/b-line/issues/104) (`1× B70` Muse + DBlaze-P8 + Vision), [`#91`](https://github.com/nxtlvlyt/b-line/issues/91) (`2× B60` `16× 131K` slots), [`#113`](https://github.com/nxtlvlyt/b-line/issues/113) (`2× B65`), [`#126`](https://github.com/nxtlvlyt/b-line/issues/126) (`1× B580` `100 W` `111 tok/s`), and [`#142`](https://github.com/nxtlvlyt/b-line/issues/142) (`1× B60` VM passthrough).
- **Ecosystem Adoption:** Other inference engines are integrating our open **DBlaze** drafters too (e.g., [`PolyStrata`](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/models/qwen4.md) `--dflash2-drafter dblaze-ft`).

---

## Hardware & Platforms

- **Recommended GPUs:** 1×, 2×, or 4× **Intel Arc Pro B70 / B65 (32 GB)** or **B60 (24 GB)** on Linux 7.0+ (`xe` driver), NEO `26.44`, oneAPI `2026.2+`.
- **12–16 GB Cards &amp; Intel Core Ultra iGPUs:** Arc B580 / Pro B50 via `scripts/install.sh --small-cards` ([docs/SMALLCARD.md](docs/SMALLCARD.md)), plus **Intel Panther Lake `Arc B390` iGPU** support (`PRs #84–#87` &amp; `#93` by `@glorysdj`, [docs/ptl-b390.md](docs/ptl-b390.md)).
- **Ubuntu 24.04 &amp; Windows 11 (WSL2):** Run via Docker ([docs/docker.md](docs/docker.md), [docs/wsl.md](docs/wsl.md)) — the container bundles its own oneAPI runtime and does not touch host oneAPI.
- **Community Replications:** Independently verified by community builders across 1×/2×/4× B70, B65, B60, Proxmox passthrough, and Threadripper/Ryzen hosts — see [`label:replication`](https://github.com/nxtlvlyt/b-line/issues?q=label%3Areplication) and [`#57`](https://github.com/nxtlvlyt/b-line/issues/57).

---

## Documentation

| Guide | What it covers |
|---|---|
| [RELEASE-CONDITIONS.md](docs/RELEASE-CONDITIONS.md) | Sampling, lossless verification, zero-contamination, disclosure &amp; `FAULT_DELTA = 0` rules |
| [nemo-gpu-preview.md](docs/nemo-gpu-preview.md) | NemoChonk-Nano-95B-A7B `v1.4.4` (`TP4`/`TP2`/`2× B60`/`1× B70`, 6-kernel XMX prefill, Wide-Tree, `1M` NIAH, Vision) |
| [muse-gpu-preview.md](docs/muse-gpu-preview.md) | Muse-Glimmer 1.5 `v1.4.1` build, `TP1`/`TP2`/`TP4`, Vision, 4-bit KV &amp; launch commands |
| [install.md](docs/install.md) | Installer flags, day-2 updates, rollback &amp; safety checks ([SECURITY.md](SECURITY.md)) |
| [connect.md](docs/connect.md) | OpenAI (`/v1/chat/completions`, `/v1/responses`) &amp; Anthropic (`/v1/messages`) API + coding tools |
| [bench-guide.md](docs/bench-guide.md) | Running reproducible `bline-bench` (`xenithium-bench`) suites &amp; comparing servers |
| [drafting.md](docs/drafting.md) | DFlash-2 &amp; DBlaze speculative decoding details |
| [engram-graft.md](docs/engram-graft.md) | **v1.5.0 Stable (Opt-In):** Clean-room Apache-2.0 cross-model DeepSeek Engram grafting (`--engram-graft`, Muse / NemoChonk / B-Line Mini) + `scripts/make-engram-json.py` |
| [hy41-flash.md](docs/hy41-flash.md) | **v1.5.7:** Tencent Hy4.1-flash (`1× B70` `117.5 tok/s` peak / `1,278 PP` / `1M` NIAH / `C=8 136.4` / `B580` &amp; `64 GB` Panther Lake, plus `2×/3×/4×` B70) |
| [troubleshooting.md](docs/troubleshooting.md) | PCIe topology, chipset slots (`XEN_P2P_MODE=host`), kernels, RAM &amp; containers |
| [upstream-reference.md](docs/upstream-reference.md) | Archived upstream reference tables, kernel map &amp; architecture overview |

---

## Licence &amp; Attribution

**B-Line** is licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)).<br>
B-Line is an extensively modified fork originally based on [Xenithium](https://github.com/Niluthon/Xenithium) by **Niluthon** (Apache-2.0, upstream commit `ab8e45b8`); upstream copyright and modification notices are preserved in [NOTICE](NOTICE). Not endorsed by Niluthon or any model creator.

Model weights, drafters, and LoRA adapters are subject to their respective upstream licenses (Meta, Qwen, DeepSeek, Mistral, Tencent, Thinking Machines, RadixArk, Inco AI) and are not distributed in this repository. Huge thanks to community contributors and testers (`@deriknel`, `@cowencow`, `@TanWeiXuan`, `@gregnetau`, `@glorysdj`, `@nicois`, `@kemnitzs`, `@higumalu`, `@jaredgibb`, `@hnws`, `@fogliaye91-cmd`, `@memearchivarius`, `@DeathActiveSandwich`, `@athenagaliotos-pixel`, `@violet17`, `@jds1-ai`, `@aetherionlabs`, `@x0ffsec`, and everyone in [`label:replication`](https://github.com/nxtlvlyt/b-line/issues?q=label%3Areplication)).
