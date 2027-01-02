# B-Line on Panther Lake (Arc B390 integrated graphics)

<sub>B-Line, built on Niluthon's Xenithium.</sub>

Qwen4-35B-A3B (the B-Line int4 pack) runs on one Panther Lake laptop / mini-PC GPU: Intel Core Ultra X7 358H and
Ultra 7 366H, Arc B390 (12 Xe3 cores, 96 CUs, 2.5 GHz), integrated, sharing the system's LPDDR5 memory. It is one card,
`--tp 1`. Discrete Arc cards are not affected by anything on this page.

## What is different on an integrated GPU

| | on a discrete card | on Arc B390 (`ZE_DEVICE_PROPERTY_FLAG_INTEGRATED`) |
| --- | --- | --- |
| Free memory | sysman reads the card's VRAM | there is no device-local memory; budgets come from `/proc/meminfo` MemAvailable (at most Level Zero's total, less what the server holds) less `XEN_IGPU_MARGIN_GIB` (default 4.0) |
| Decode dense matrices | `streamed` hint (past L2), +2 % on B70 | matrices over 4 MiB keep the default hint: `streamed` reads them at 60-80 % of the 113.5 GB/s read ceiling, through L2 at 96-99 % |
| Prefill HC mixer | one call per chunk | 512-row parts (`hc_mixer_rows_part`, the same bits) so the normed rows stay in cache; `XEN_PF_HC_PART=<rows>` overrides, 0 = one call (one discrete card takes 512-row parts too) |

None of these change a value: the integrated path gives the same tokens and logprobs as the same build would with the
discrete card's choices.

## Build

The engine builds ahead of time for the B390 with `-DXENITHIUM_SYCL_DEVICE=ptl-h`. We build and run in a container
(no oneAPI on the host): `intel/omix:0.5.0-devel-ubuntu24.04` (oneAPI 2026.2 and the compute runtime) with oneDNN added
(`intel-oneapi-dnnl-devel-2026.1`).

```sh
RGID=$(getent group render | cut -d: -f3)    # the numeric gid: the image has no 'render' group
docker run --rm -v $PWD:/work -w /work <image> bash -lc '
  source scripts/oneapi-env.sh
  cmake -S . -B build-ptl -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DXENITHIUM_SYCL_DEVICE=ptl-h
  ninja -C build-ptl xenithium-server xenithium-bench'
```

Or with the repository's `docker/Dockerfile`:

```sh
docker build -f docker/Dockerfile --build-arg XENITHIUM_SYCL_DEVICE=ptl-h -t b-line:ptl-h .
```

## Run

```sh
docker run -d --device /dev/dri --group-add $RGID --network host -e XEN_PLE_RESIDENT=0 \
  -v $PWD:/work -v /path/to/models:/models:ro -w /work <image> bash -lc '
  source scripts/oneapi-env.sh
  exec build-ptl/xenithium-server --model /models/Qwen4-35B-A3B-B-Line-int4 --tp 1 --card 0 --slots 1 \
    --context 40960 --kv-pool-tokens 40960 --kv int8-v4 --host 127.0.0.1 --port 8080 \
    --mtp /models/Qwen4-35B-A3B-B-Line-int4/runtime/mtp-int4-vhead --drafter 1 --mtp-depth 2'
```

- **Memory:** the whole model, the KV pool and the desktop share one pool of system memory (about 61 GiB usable on a
  64 GB machine). Keep `XEN_PLE_RESIDENT=0` (the engram table stays on disk instead of 21 GB of host RAM) and size the
  context to what you need. The server prints its estimate once: `l0: integrated GPU ...: budgets from MemAvailable ...`.
  MemAvailable drops as pages are touched, not when Level Zero allocates them, so an allocation not yet written (a
  fresh KV pool) is not in a later reading; the margin covers that. Raise `XEN_IGPU_MARGIN_GIB` if the desktop needs
  more room, or give `--kv-pool-tokens` / `--context` explicitly.
- **MTP depth 2:** `--mtp-depth 2` is 6-10 % faster than the default 3 on B390 (the step is bandwidth-bound and a third
  draft is accepted too rarely to pay for itself). Drafting is lossless: the same tokens as without it at temperature 0.
- **DFlash2:** `--drafter 1 --drafter-model <Qwen4-35B-A3B-Dflash2> --drafter-feat-tap 1` instead of `--mtp`.

## Measured

`xenithium-bench run --suite quick` (model-card sampling: T 0.7, top-p 0.95, top-k 20; seed 1), one slot,
`--context 40960 --kv int8-v4`, Core Ultra X7 358H with 64 GB LPDDR5, kernel 7.0.0-44, `intel/omix:0.5.0` runtime.
Upstream main with #84-#86, then with #87 too. Each leg is a fresh server; legs ran in the order A B B A, and the kernel log showed no GPU fault or reset across them.

| | decode, benchmark mix | agentic mix | prefill 2K / 8K / 32K tok/s | decode at 32K depth |
| --- | --- | --- | --- | --- |
| #84-#86, no drafter | 28.2 tok/s | 28.1 | 2,141 / 2,238 / 2,178 | 27.8 |
| + #87 (iGPU tuning), no drafter | 33.8 | 33.8 | 2,270 / 2,359 / 2,336 | 33.1 |
| #84-#86, MTP depth 2 | 48.5 | 47.7 | 2,090 / 2,159 / 2,134 | 49.2 |
| + #87, MTP depth 2 | **55.6** | 55.2 | 2,172 / 2,270 / 2,238 | 56.4 |

MTP accepts 2.2 tokens per step on this mix. TTFT for the short category prompts is 114-162 ms.

### Four slots at 128K context

`xenithium-bench run --suite quick` and `--scenario quality` (T 0.7, top-p 0.95, top-k 20; seed 1),
`--slots 4 --context 131072 --kv-pool-tokens 131072 --kv int8-v4 --drafter 1 --mtp-depth 2`, `XEN_PLE_RESIDENT=0`,
Core Ultra X7 358H (64 GB LPDDR5X, kernel 7.4.0, oneAPI 2026.2.2, `67509ba1`, 23-24 GiB RAM free):

| | decode (bench / agentic) | 4-stream total (per-stream) | prefill 2K / 8K / 32K tok/s | decode at 32K (hit TTFT) | quality |
| --- | --- | --- | --- | --- | --- |
| `--slots 4`, MTP depth 2 | 56.1 / 57.1 tok/s | 121 tok/s (35.8) | 2,329 / 2,543 / 2,453 | 59.9 tok/s (138 ms) | 34/34 (100 %) |

Concurrency (64 requests, 0 failed): 1 stream 54.6 tok/s total (55.5/stream, TTFT 134 ms), 4 streams 121 tok/s total
(35.8/stream, TTFT 748 ms), 8 queued streams 113 tok/s total (32.7/stream). Keep the NVMe carrying the non-resident
PLE table idle under load: heavy concurrent disk writes can trigger `card 0 timed out waiting for the step's PLE rows`.

## Dory 2.0 4B

`W4_G32-Q8` pack, `--tp 1 --context 131072 --kv-pool-tokens 131072 --kv int4 --dory-kv-mode last_loop --graphs 1`
(T 1.0, top-p 0.95, top-k 0; seed 1, `performance` power profile, 0 failed requests, fresh server per leg).
Like-for-like `--slots 1` comparison of `--dory-loop-draft 0` vs `1` at `K=2` and `K=4`:

| config (`--slots 1`) | decode (bench / agentic) | prefill 2K / 8K / 32K tok/s | decode at 32K (hit TTFT) |
| --- | --- | --- | --- |
| `K=1`, `--dory-loop-draft 0` | 39.4 / 39.3 tok/s | 1,011 / 862 / 496 | - |
| `K=2`, `--dory-loop-draft 0` | 27.4 / 27.3 tok/s | 663 / 543 / 313 | 18.6 tok/s (394 ms) |
| `K=2`, `--dory-loop-draft 1` | 25.6 / 24.2 tok/s | 410 / 328 / 189 | 6.9 tok/s (680 ms) |
| `K=4`, `--dory-loop-draft 0` | 17.6 / 17.3 tok/s | 422 / 356 / 202 | 11.0 tok/s (665 ms) |
| `K=4`, `--dory-loop-draft 1` | 20.6 / 20.3 tok/s | 278 / 226 / 135 | 4.6 tok/s (912 ms) |

At `K=2` on B390, `--dory-loop-draft 0` is faster across decode, prefill, and 32K depth. At `K=4`,
`--dory-loop-draft 1` speeds up short-context decode by 17 % (3.76 tok/step) while slowing prefill (~35 %)
and 32K deep decode (11.0 -> 4.6 tok/s).

Four-slot concurrency (`K=2`, `--dory-loop-draft 0`, `--slots 4`, 0 failed requests): 28.4 / 28.2 tok/s single-stream,
88.7 tok/s total at 4 concurrent streams (24.7/stream, TTFT 231 ms), 81.6 tok/s at 8 queued streams, 658 / 563 / 317 tok/s
prefill, 18.3 tok/s at 32K depth (hit TTFT 398 ms).

## Muse-Glimmer-1.5-30B

The W4-g32 pack with Meta's INT4 QAT g256 overlay on oneDNN (`XEN_MUSE_QAT_FULL=1 XEN_MUSE_QAT_HEAD=1
XEN_MUSE_QAT_ONEDNN=1 XEN_MUSE_QAT_DIR=...`), `--tp 1 --slots 1 --kv int8 --draft-vocab 0`, uses about 25 GiB.
Decode is 7.9 tok/s without a drafter (129 ms per step against 120 ms for the 13.7 GB the step reads). With the
DBlaze-P8 drafter, `--drafter-int4 1 --drafter-wide 15 --drafter-tree 7 --drafter-tree-wide 31` was the fastest of
the tree widths 7 / 15 / 23 / 31 (33-58 tok/s greedy on four chat prompts). `--draft-vocab 98304` / `32768` and
`--copy-lookup 1` were slower.

- **`XEN_MUSE_QAT_CORR_FUSE=1`** (numerics switch, off by default, TP1): the gate | up projection runs its QAT main
  matmul alone and the swiglu prequant adds the g256 correction (rs . corr, fp32) itself, instead of a second oneDNN
  matmul that reads and writes the whole fp32 [rows][2 x 19968] output again. That pass is bandwidth-bound and costs
  about 10 % of a B390 prefill; on B70 (5x the bandwidth) it is cheap and the switch is slightly slower (4K TTFT 1.33 -> 1.38 s), so keep it off there.

  | B390, `bline-server`, 256 out, legs A B B A | 4K TTFT | 32K TTFT | decode |
  | --- | --- | --- | --- |
  | off (temp 0 / 0.7) | 4.26 / 4.26 s, 4.27 / 4.26 s | 36.17 / 36.13 s, 36.10 / 36.06 s | 7.4-7.8 tok/s |
  | on (temp 0 / 0.7) | 3.87 / 3.86 s, 3.87 / 3.87 s | 33.35 / 33.51 s, 33.65 / 33.69 s | 7.5-7.7 tok/s |

  The correction's sum runs in another order, so logits move: teacher-forced on the ten
  `tools/muse-forward/prompts.tsv` prompts (748 rows, full vocabulary), KL(main || switch) is 1.45e-3 mean, 1.6e-2
  p99, top-1 739/748. Against the CPU reference (`xenithium-muse-forward`, the INT4 checkpoint) it is 3.64e-3 with the
  switch and 3.36e-3 without, top-1 733 and 734 of 748.

## Not supported yet

- `XEN_QSA_PF_XMX` (the XMX QSA prefill) stays off on B390 as everywhere: against the default path it measures KL
  0.15 / top-1 87 % on our 36K-position text, but so does `XEN_QSA_PF_TILES=1` (the decode tiling, no XMX), so the
  number is how far two valid roundings of the QSA prefill drift apart on this model, not an XMX fault. It has not
  passed a KL gate against the reference model yet.
- Tests that need two devices (`wire`) are skipped; `moe` fails on B390 exactly as on B70 (W8 1-bit differences,
  pre-existing).
