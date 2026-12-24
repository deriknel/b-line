# Tencent Hy4.1-flash on Intel Arc (`B-Line v1.5.5`)

Native B-Line C++20/SYCL/ESIMD architecture guide for **[tencent/Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4)** packaged in the combined **Wave 1 + Wave 2** unified Hugging Face hub **[nxtlvltech/Tencent-Hy4.1-Flash-B-Line](https://huggingface.co/nxtlvltech/Tencent-Hy4.1-Flash-B-Line)**.

`bline models install hy41-flash --tier auto` automatically picks the highest-quality **100% pure-VRAM** pack for your Intel Arc Pro GPUs (`4× B70`, `3× B70`, `4× B60`, `2× B70`, `2× B60`), or a `1× B70 / B65` hybrid configuration (`2xB60-48GB-IQ2XXS-Mix` fits in **`28.84 GiB` VRAM + only `14.52 GiB` cold RAM** for `64 GB` RAM desktops, or explicit `--tier INT4-Main` for official lossless `KL 0.00000`).

---

## Architecture & `v1.5.5` Roofline Engine Summary

- **Backbone (`HYV4FlashForConditionalGeneration`):** `42` layers (`1` dense + `41` MoE with `512` routed experts, `16` active + `1` shared expert), `hidden_size = 3072`, `vocab_size = 120,832`, **`1M` max context (`1,048,576`)**.
- **Real 96-Tensor Compressed Sparse Indexer (`HYV4FlashIndexer`):** Loads all 96 shipped `compressed_indexer.*` tensors across the 12 DSA layers (`[0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]`). Runs Xe2 ESIMD XMX DPAS multi-query scoring (`Hy41IdxScoreXmxK`, `8 KiB` SLM VNNI-2 cooperative transpose) + exact deterministic 2-pass radix top-511 group selection (`2,048` attended tokens) with a rollback-safe 16-slot tail ring (`idx_tail_keys`) and prefix-cache snapshot/fork support (`1.90×` faster `32K` prefill vs dense!).
- **Hybrid Attention & FlashDecoding:** `12` DSA MLA (`kv_lora_rank = 512`, `q_lora_rank = 1024`, `index_topk = 2048`) + `30` SWA (`64Q`, window `512`) + `4`-stream IHC. `Q8_G32` VNNI-2 XMX MLA absorb/project (C14-clean 4-part Cody-Waite RoPE), 2-stage FlashDecoding Split-KV (`kFaSplitHi=64`, **`5.18×`** faster `31.5K` decode), and 16× head-shared tiled prefill FlashAttention (`18 KiB` SLM).
- **Battlemage Xe2 XMX ESIMD MoE (`INT4-SOA16` + Wave 2 `IQ3_S / IQ2_S / IQ2_XXS`):** On-load SOA-16 repack + uniform `kSplit=2` XMX DPAS (`0.030 ms/L` = `490 GB/s` at `k=1`, `0.033 ms/L` at `k=4`, `0.047 ms/L` at `k=8`, `0` spills, `0` `oneDNN` on MoE prefill), 1-WG-per-row SLM job-filtered reduce (`submit_moe_reduce_stage_slm`), zero-barrier SG16 register top-16 router, and AVX2+FMA EPYC host MoE pool for both `INT4` and Wave 2 `IQ` cold experts.
- **Native 4-Layer Async Engram (`HY41ENG1` `FP8-E4M3`):** Native n-gram tables at `L1, L11, L21, L31` (`61.47 GiB`, `0.000000` bit-exact, **`0.000 GiB` VRAM**) with true async background prefetch (`0.71 ms/step`) + `MADV_NOHUGEPAGE` (`mmap` or NVMe `pread`).
- **GPU-Resident Speculative Decoding (`DFly2.1/`):** 5-layer KV/Index-shared drafter (`1.19 GiB`, `1.26–1.27 GiB` VRAM) with persistent Card-0 GPU KV ring + SYCL graph, delivering **`77.3` E2E / `81.9 tok/s` pure decode** (`4× B70`, `exact_match=True`), **`75.1 tok/s`** (`3× B70`, `exact_match=True`), and **`22.7 tok/s`** (`1× B70`, `exact_match=True`).
- **Multimodal Vision (`Vision-SigLIP2-Q8/`):** 27-layer `SigLIP2` native vision tower (`0.62 GiB`, `Q8-g128`, `min_cos = 0.999943`, up to `2048×2048`, GPU or `0.000 GiB` CPU, HEIC/AVIF/WebP via `decode_image_aux`).
- **Zero-Thinking Mode Tip:** Hy4.1-flash's chat template uses OpenAI top-level `"reasoning_effort": "no_think"` for instant direct answers (default is `"high"` reasoning).

---

## Combined Wave 1 + Wave 2 Unified Hugging Face Folders (`SHA256SUMS` Verified)

| Folder | Size | Recipe / Role | Target Hardware | V2 Full-Vocab KL | Top-1 Agree | Status |
|---|---:|---|---|---:|---:|---|
| `INT4-Main/` | `80.53 GiB` | Official lossless `INT4-g128` experts + `FP8/BF16` trunk (`51/51` SHA256) | `4× B70 (128 GB)` / `3× B70 (96 GB)` pure VRAM, or `1×/2× B70` Hybrid | **`0.00000`** (exact) | **`100.00%`** | **Pick 1 main pack** |
| `3xB70-96GB-IQ3S-Flagship/` | `71.14 GiB` | 5-domain `imatrix` pure-VRAM (`gu`: `41× IQ3_S`, `dn`: `26× INT4 + 15× IQ3_S`) | `3× B70 (96 GB)` or `4× B60 (96 GB)` pure VRAM (`23.72 GiB` weights) | **`0.02085`** | **`95.62%`** | **Pick 1 main pack** |
| `2xB70-64GB-IQ2S-Mix/` | `57.56 GiB` | 5-domain `imatrix` pure-VRAM (`gu`: `41× IQ2_S`, `dn`: `33× IQ3_S + 8× IQ2_S`) | `2× B70 (64 GB)` pure VRAM (`28.07 GiB` weights) | **`0.06291`** | **`91.25%`** | **Pick 1 main pack** |
| `2xB60-48GB-IQ2XXS-Mix/` | `45.97 GiB` | 5-domain `imatrix` pure-VRAM (`gu`: `41× IQ2_XXS`, `dn`: `16× IQ2_S + 25× IQ2_XXS`) | `2× B60 (48 GB)` pure VRAM (`22.28 GiB/card`) or **`1× B70/B65` 64 GB RAM Hybrid** | **`0.11192`** | **`89.69%`** | **Pick 1 main pack** |
| `Engram-FP8/` | `61.47 GiB` | Native 4-layer `HY41ENG1` `FP8-E4M3` tables (`9/9` SHA256) | **`0.000 GiB` VRAM** (Host RAM `mmap` or NVMe `pread`) | `0.00000` (exact) | `100.00%` | **Required for full quality** |
| `DFly2.1/` | `1.19 GiB` | 5-layer KV/Index-shared speculative drafter (`2/2` SHA256) | `1.26 GiB` VRAM (or `0.000 GiB` CPU) | lossless | `exact_match` | Optional |
| `Vision-SigLIP2-Q8/` | `0.62 GiB` | 27-layer `SigLIP2` vision tower up to `2048×2048` (`2/2` SHA256) | `~0.62 GiB` VRAM (or `0.000 GiB` CPU) | `cos 0.999943` | — | Optional |

---

## Verified Hardware Matrix (`B-Line v1.5.5`, `FAULT_DELTA = 0`)

All headlines use model-card `T=1.0, p=0.95` Copy-OFF first (greedy labeled separately), `SYCL_UR_USE_LEVEL_ZERO_V2=1`, and `FAULT_DELTA = 0` (`SEL = 0`, `xe/AER = 0`):

| Hardware | Pack | Card 0 Weights / Cold RAM | RAM Floor (`pread` / `mmap`) | Plain (`T=1.0` / Greedy) | `DFly2.1` (`T=1.0` / Greedy) | `4K` Prefill | Key Highlights |
|---|---|---|---:|---:|---:|---:|---|
| **4× Arc Pro B70 (128 GB)** | `INT4-Main/` | `20.36 GiB` / `0.00 GiB` | `16 GiB` / `80 GiB` | **`53.8` / `53.4 tok/s`** | **`71.7` / `77.3` E2E (`81.9` pure) tok/s** (`exact_match`) | **`1,069.5 tok/s`** | **`1,070 → 1,034 → 1,000 → 938 → 847 tok/s`** (`4K–128K`); `1M` ctx + `DFly` in `26.18 GiB/card` (`40.7 tok/s`) |
| **3× Arc Pro B70 (96 GB)** | `3xB70-96GB-IQ3S-Flagship/` | `23.72 GiB` / `0.00 GiB` | `16 GiB` / `80 GiB` | **`54.0` / `53.7 tok/s`** | **`68.0` / `75.1 tok/s`** (`exact_match`) | **`870.3 tok/s`** | `100%` pure VRAM (`0` cold RAM), `4K` NIAH PASS |
| **2× Arc Pro B70 (64 GB)** | `2xB70-64GB-IQ2S-Mix/` | `28.07 GiB` / `0.00 GiB` | `16 GiB` / `80 GiB` | **`48.3` / `48.3 tok/s`** | — | **`622.9 tok/s`** | `100%` pure VRAM (`0` cold RAM), `4K` NIAH PASS |
| **2× Arc Pro B70 / B60 (48 GB)** | `2xB60-48GB-IQ2XXS-Mix/` | **`22.28 GiB`** / `0.00 GiB` | `16 GiB` / `80 GiB` | **`48.6` / `48.7 tok/s`** | **`63.7` / `70.1 tok/s`** | **`629.5 tok/s`** | **`22.60 GiB/card`** w/ `32K` `int4` KV (`100%` pure VRAM, `0` cold RAM) |
| **1× Arc Pro B70 / B65 (32 GB)** | `2xB60-48GB-IQ2XXS-Mix/` (Hybrid) | `28.84 GiB` / **`14.52 GiB`** | **`32–64 GiB`** / `96 GiB` | **`17.9` / `18.3 tok/s`** (`20.4–21.4` pure) | **`19.8` / `22.7 tok/s`** (`exact_match`) | **`116.1 tok/s`** | **Fits `64 GB` RAM desktops!** `310/512` hot VRAM + AVX2 Wave 2 IQ cold MoE; `114.6 tok/s` @ `30K` |

### Long-Context Sparse Prefill Ladder (`4× Arc Pro B70`, `INT4-Main`)

| Prompt Length | Sparse Indexer Prefill | Dense Control (`XEN_HY41_SPARSE_INDEXER=0`) | `no_think` NIAH |
|---|---:|---:|---|
| **`4K`** (`4,166` tok) | **`1,069.5 tok/s`** | — | **PASS** (`AMBER-4096-DELTA`) |
| **`16K`** (`16,455` tok) | **`1,033.7 tok/s`** | — | **PASS** (`COBALT-16384-SIGMA`) |
| **`32K`** (`32,848` tok) | **`998.5–1,000.1 tok/s`** (`1.90×` vs Dense) | `527.3 tok/s` | **PASS** (`EMERALD-32768-ORION`) |
| **`64K`** (`65,608` tok) | **`937.9 tok/s`** | — | **PASS** (`SAPPHIRE-65536-VEGA`) |
| **`128K`** (`122,968` tok) | **`847.3 tok/s`** | — | Localized to neighbor line `2303` vs needle `2305` at 55K depth |

---

## Install & Run

### 1. Guided Install via `bline-ctl.sh`

```bash
# Dry-run plan (auto-picks pure-VRAM Wave 1/Wave 2 pack or 1x B70 Hybrid)
scripts/bline-ctl.sh models install hy41-flash --tier auto --with engram,drafter,vision --dry-run

# Execute download
scripts/bline-ctl.sh models install hy41-flash --tier auto --with engram,drafter,vision --yes
```

### 2. Server Launch Examples

```bash
# 4x Arc Pro B70 (128 GB) — official lossless INT4-Main, 100% pure VRAM, 1M KV ready
ZE_AFFINITY_MASK=0,1,2,3 build/bline-server \
  --model ~/models/hy41-flash/INT4-Main \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --drafter-model ~/models/hy41-flash/DFly2.1 \
  --vision-model ~/models/hy41-flash/Vision-SigLIP2-Q8 \
  --tp 4 --kv int4 --context 262144 --graphs 1

# 3x Arc Pro B70 (96 GB) — pure-VRAM IQ3_S+INT4 Flagship (75.1 tok/s DFly2.1, 870 tok/s 4K prefill)
ZE_AFFINITY_MASK=0,1,2 build/bline-server \
  --model ~/models/hy41-flash/3xB70-96GB-IQ3S-Flagship \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --drafter-model ~/models/hy41-flash/DFly2.1 \
  --vision-model ~/models/hy41-flash/Vision-SigLIP2-Q8 \
  --tp 3 --kv int4 --context 131072 --graphs 1

# 2x Arc Pro B70 (64 GB) — pure-VRAM IQ2_S+IQ3_S Mix (48.3 tok/s plain, 623 tok/s 4K prefill)
ZE_AFFINITY_MASK=0,1 build/bline-server \
  --model ~/models/hy41-flash/2xB70-64GB-IQ2S-Mix \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --tp 2 --kv int4 --context 65536 --graphs 1

# 2x Arc Pro B60 (48 GB) — pure-VRAM IQ2_XXS+IQ2_S Mix (48.6 plain / 70.1 DFly2.1 in 22.6 GiB/card!)
ZE_AFFINITY_MASK=0,1 build/bline-server \
  --model ~/models/hy41-flash/2xB60-48GB-IQ2XXS-Mix \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --drafter-model ~/models/hy41-flash/DFly2.1 \
  --tp 2 --kv int4 --context 32768 --graphs 1

# 1x Arc Pro B70 / B65 (32 GB) + 64 GB RAM Desktop — 28.8 GiB VRAM + 14.5 GiB cold RAM (22.7 tok/s DFly2.1!)
XEN_HY41_ENGRAM_BACKEND=pread build/bline-server \
  --model ~/models/hy41-flash/2xB60-48GB-IQ2XXS-Mix \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --drafter-model ~/models/hy41-flash/DFly2.1 \
  --tp 1 --kv int4 --context 32768 --graphs 1
```

---

## Engram Storage Backends (`0.000 GiB` VRAM)

- **Host RAM `mmap` (default, `0.71 ms/step` async prefetch + `MADV_NOHUGEPAGE`):** Recommended when host RAM has `>= 64 GiB` headroom above the base RAM floor.
- **Direct NVMe `pread` (`XEN_HY41_ENGRAM_BACKEND=pread`):** Zero host-RAM footprint for the `61.47 GiB` Engram tables (`16 GiB` host RAM is sufficient for all `2×/3×/4×` pure-VRAM packs, and **`64 GB` host RAM** runs `1× Arc Pro B70 / B65` Hybrid comfortably!).

---

## License & Attribution

- **Model Weights:** Derived from `tencent/Hy4.1-flash-INT4` and distributed under the **Tencent Hy License, Version 1.0** (derived from Apache-2.0 with Section 10 MaaS commercial terms).
- **Inference Engine:** B-Line (Apache-2.0; see repository `LICENSE` and `NOTICE`).
