# Qwen3.8-Flash-Next on Intel Arc Pro B70 (B-Line)

<sub>Copyright 2026 nxtlvltech. B-Line, an unofficial modified copy of Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).</sub>

A complete guide to running **Qwen3.8-Flash-Next** on **4 Intel Arc Pro B70 / B65 cards (32 GB each)** — and on 2 cards or 1 card with cold experts in host RAM — using B-Line.

**Credit:** Xenithium is Niluthon's native C++20 / SYCL / ESIMD inference engine (Apache-2.0); B-Line is our unofficial modified fork rebased onto upstream commit `ab8e45b` (3 Dec 2026), not endorsed by Niluthon. **Qwen3.8-Flash-Next** is Qwen's model. The public W4A16 checkpoint is Intel's ([Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)); its HF card states `"license": "other"`, `"license_name": "qwen-community-1.0"`, `"license_link": "LICENSE"` — the Qwen community licence; per Intel's checkpoint README it follows the licence of the original model. Speculative decoding uses the third-party **DFlash 2** drafter by **Inco AI** (checkpoint [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2), HF card `"license": "apache-2.0"`; blog [inco.ai/blog/dflash2](https://inco.ai/blog/dflash2); code [github.com/z-lab/dflash](https://github.com/z-lab/dflash)); B-Line **never re-hosts** the drafter or any third-party weights — the installer downloads them directly from Hugging Face to your disk.

**One command instead:** `scripts/install.sh --model qwen38` checks your PCIe root-complex topology, installs the 26.44 user-space GPU driver (no sudo), builds the engine, downloads the checkpoint and drafter, and starts the server with an API key. See [docs/install.md](install.md). This page explains the hardware, PCIe topology rules, expected speeds, settings, manual path, and model-download plan.

---

## Expected speeds

Community reports on other inference engines see roughly **~85 tok/s on 1x Arc Pro B70** and **under 150 tok/s on 4 cards**. On **4x Arc Pro B70 in a single PCIe root complex**, B-Line gives **~250 tok/s for 1 user on normal answers** (median 250.8 tok/s) and **311 tok/s on pure writing** (median 311.3), **746 tok/s total for 16 users** and **935 tok/s total for 64 users**. Basis: the 1-user figures are the parity run of 8 Dec 2026 (3 repeats x 12 requests per workload, 2 runs of the release build and 2 of our production build, ABBA order, same cards), taken while other jobs kept the box busy (load 5-23); the 16 / 64 user figures are the release card gate of 8 Dec 2026 (same 4 cards). An earlier build of ours read 298.3 tok/s for 1 user on a quiet box (7 Dec 2026). **Parity passed:** greedy output of the release build is identical to production (8 of 8 prompts), and speed is within 0.5% (250.8 vs 249.7 normal answers, 311.3 vs 309.6 pure writing).

**Why one root complex.** For full speed all 4 cards must sit in **one PCIe root complex**. Inside one root complex the cards access each other's memory directly (direct card-to-card access), so partial results never take a detour through system RAM, and that is what makes this speed possible. Cards spread over several root complexes cannot do this safely, so B-Line switches them to a slower, safe host-staged mode (see below).

| Setup | Cards | Transport (`XEN_P2P_MODE`) | Experts in VRAM | 1 user (tok/s) | 16 users total (tok/s) | 64 users total (tok/s) | Status / source |
|---|---:|---|---|---:|---:|---:|---|
| **B-Line 4-card preset (same PCIe root complex)** | 4 x B70 (32 GB) | `peer` (direct P2P) | **100%** (14.51 GiB/card) | **~250** *(normal answers, median; 311 pure writing)* | **746** | **935** | 1 user: parity run 8 Dec 2026 (box busy). 16 / 64 users: release card gate, 8 Dec 2026 (4x B70). Greedy output identical to production 8/8 in both. Quiet box, earlier build, 7 Dec: 298 |
| Upstream Xenithium reference (easy bench, 220 W cap) | 4 x B70 (32 GB) | `peer` | 100% | 353 | 757 *(16 slots)* | — | Upstream `README.md` easy mode (different bench mix, 16 slots) |
| **B-Line 4-card host-staged (across root complexes)** | 4 x B70 (32 GB) | `host` (or `topo`) | **100%** (14.51 GiB/card) | *not yet measured by us* | *not yet measured by us* | *not yet measured by us* | Safe across root complexes (zero peer BAR writes); expected slower than same-RC `peer`; hard-bench numbers not yet measured by us (needs a cross-root-complex card window) |
| **B-Line 2-card mode (TP2, experts in RAM)** | 2 x B70 (32 GB) | `peer` (same RC) or `host` | ~73% hot + ~15–16 GiB cold in RAM | **141** *(community result, issue #16; not our measurement)* | **205** *(community, #16)* | 217 *(64 clients queued on 16 slots; community, #16)* | A tester's rc7 run (`2c7ca38`, Threadripper 3970X, stock W4A16 + DFlash 2, 2.57 tokens per speculative step); total throughput levels off from 16 clients up (host-RAM staging bound). Details: [cookbook](b70-cookbook.md#2-x-arc-pro-b70-qwen38-flash-next-on-rc3-and-rc7-issue-16) |
| **B-Line 1-card mode (TP1, experts in RAM)** | 1 x B70 (32 GB) | none | ~31% hot + ~40 GiB cold in RAM | ~88.4 at 262K *(community result by a Reddit tester — not our measurement)* | — *(default 4 slots)* | — | Reddit tester's community run on 9950X + 1x B70 (`XEN_MOE_CPU=avx512`, 22 threads); hard-bench on this build not yet measured by us |
| Other engines (community reports) | 1x / 4x B70 | — | — | ~85 (1x) / <150 (4x) | — | — | Public community reports |

> **Honesty note:** Only the 4-card single-root-complex figures (~250 1-user / 746 / 935 tok/s, measured 8 Dec 2026) are our measured B-Line Qwen3.8 headline numbers. Multi-copy 8-card layouts (`2 x 4` cards behind `bline-router.py`) are **estimates only** (`ESTIMATE ONLY, not measured`). Host-staged (`XEN_P2P_MODE=host` / `topo`) throughput and final release-build re-measurements are part of our pre-publish card verification checklist.

---

## Hardware and memory breakdown

Qwen3.8-Flash-Next (`qwen4_exp`) is a 48-layer MoE + Gated DeltaNet hybrid (36 GDN layers + 12 QSA attention layers, hidden size 2560, 24 Q / 2 KV heads, 512 routed experts with top-10 routing and intermediate size 640, plus a ~47.7 GiB FP8 per-layer embedding / n-gram table).

In Intel's symmetric int4 (`group_size=128`) checkpoint, the 24,576 routed experts take **58.03 GiB** in total:

| Layout | Routed experts per card | Dense + runtime + DFlash 2 per card | Remaining VRAM per card (KV pool) | Cold experts in host RAM | Min free host RAM (installer) | Default slots (`XEN_SLOTS`) |
|---|---:|---:|---:|---:|---:|---:|
| **4 x 32 GB (TP4, recommended)** | **14.51 GiB** | ~7.5–10.0 GiB | ~6.75–9.27 GiB (production setting `int8-v4`, heads split: **1,259,968 tok** measured at 64 slots) | **0 GiB (all in VRAM)** | **32 GiB** *(>= 96 GiB recommended in host-staged mode for `XEN_PLE_RESIDENT=1`)* | **64** |
| **2 x 32 GB (TP2, RAM experts)** | 29.02 GiB total (~21 GiB hot fit) | ~7.6 GiB | ~2.2 GiB (**524K tok** `int8-v4`) | **~15–16 GiB** (`XEN_MOE_CPU=auto`, `XEN_KV_LEND=on`) | **48 GiB** | **16** |
| **1 x 32 GB (TP1, RAM experts)** | 58.03 GiB total (~18 GiB hot fit) | ~8.2 GiB | ~4.4 GiB (**524K tok** `int8-v4`) | **~40 GiB** (`XEN_MOE_CPU=auto`, `XEN_KV_LEND=on`) | **64 GiB** | **4** |

### Why 4 cards are the sweet spot

On 4 x 32 GB Arc Pro B70 / B65 cards, **every single routed expert fits in VRAM** (14.51 GiB/card). The CPU expert path (`XEN_MOE_CPU=off`) never runs, PCIe is never stalled streaming cold expert weights, and ~6.75–9.27 GiB/card remains for the KV cache. With the production setting (`XEN_KV=int8-v4`, `XEN_KV_SPLIT=heads`) the release gate measured a pool of **1,259,968 tokens** at 64 slots and 262,144 context; YaRN per-request scaling reaches 1,048,576 on request. The larger `XEN_KV_SPLIT=tokens` pool is opt-in and not part of the measured production setup.

### 2-card and 1-card modes (experts in host RAM)

If you have 1 or 2 Arc Pro B70 / B65 cards, B-Line still runs Qwen3.8-Flash-Next without requiring 4 cards:

- **2 cards (`--copies-of 2` or automatic on a 2-card box):** Hot experts fill VRAM (~73% of experts, plus unused KV pages via `XEN_KV_LEND=on`), while ~15–16 GiB of cold experts stay in pinned host RAM and execute via `XEN_MOE_CPU=auto` (CPU AVX-512/AVX2 + PCIe staging). Uses `XEN_KV=int8-v4`, a 524,288-token KV pool, and 16 slots.
- **1 card (`--copies-of 1` or automatic on a 1-card box):** Roughly ~31% of experts stay hot in VRAM and **~40 GiB** live in pinned host RAM (`XEN_MOE_CPU=auto`, `XEN_KV=int8-v4`, 524,288-token KV pool, 4 slots).
  - **1-card community tips** (from a Reddit tester's Ryzen 9 9950X + 64 GB DDR5 + 1x B70 run achieving 88.4 tok/s at 262K context — community result, not our measurement): keep the KV pool at least as large as `--context` (e.g. `XEN_KV_POOL_TOKENS=262144` for 262K context), try `--step-rows 16` with `XEN_SEG_ROWS=8` when using the DFlash 2 drafter, pin `XEN_MOE_CPU=avx512` on AVX-512 CPUs and tune thread count (22 threads beat 32 on a 16-core 9950X), and set `XEN_HOT_RANK=auto` so warm restarts keep the learned hot-expert ranking.

### 24 GB Arc Pro B60 note

`scripts/install.sh --model qwen38` selects 32 GB Arc Pro B70 (`0xe223`) and B65 (`0xe222`) cards and names any 24 GB Arc Pro B60 (`0xe211`) without using it. Four B60 cards have 96 GB total VRAM instead of 128 GB; if you run manually on 4x B60, lower `XEN_SLOTS` / `XEN_KV_POOL_TOKENS` or switch to `XEN_KV=int8-v4` and `XEN_MOE_CPU=auto` if the experts + KV pool exceed 24 GB/card.

### Software requirements

| Component | Version / notes |
|---|---|
| OS | Ubuntu 26.04 LTS (tested base) |
| Linux kernel | **7.0 or newer** with the in-tree `xe` driver. On kernel **7.2.7 / 7.3.7+**, the driver enables device memory compression on peer-accessible allocations; B-Line sets `XEN_UNCOMPRESSED=peer` by default so peer mailboxes stay uncompressed while weights keep compression. On kernel 7.0 stock Ubuntu, `XEN_UNCOMPRESSED=peer` is a harmless no-op. |
| GPU user-space driver | **Intel compute-runtime `26.44.40734.8`** + IGC `2.43.9` + gmmlib `22.10.2`, unpacked into `~/neo-26.44.40734.8` by `scripts/b70/get-neo-26.44.sh` (sha256 verified, no sudo, does not replace your system driver). Older system runtimes such as Ubuntu 26.04's stock 26.05 miscompile odd-row kernels. |
| Level Zero loader | `v1.34.0` (built from source into `~/ze-loader-1.34.0` by `scripts/b70/build-ze-loader.sh` if system `libze1` + `libze-dev` are absent). |
| Compiler & oneDNN | Intel oneAPI **2026.2** (`icpx`) + oneDNN **3.13** (`intel-oneapi-compiler-dpcpp-cpp-2026.2`, `intel-oneapi-dnnl-devel-2026.1`), CMake, Ninja. |
| Disk space | ~175 GiB free for Phase 1 (the installer's free-space check; the model itself is about 169 GiB on disk) (`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` 181.2 GB in 29 files + DFlash 2 drafter 1.2 GB + rename margin). No local bake space needed. |

---

## PCIe root-complex topology: why one root complex matters (and host-staged mode)

### Why one PCIe root complex is strongly preferred for 4-card direct P2P

In default direct-P2P mode (`XEN_P2P_MODE=peer`), all 4 cards exchange partial sums, MoE activations, and tiny 4-byte readiness flags directly across PCIe BAR memory on every layer and decode step.

- **All 4 cards in ONE PCIe root complex** (either behind a single 4-slot PCIe switch/riser or on root ports of the same CPU root complex): direct P2P stays local to that root complex or switch. This is where B-Line achieves **~250 tok/s (1 user, busy box) / 746 tok/s (16 users) / 935 tok/s (64 users)** with `0` PCIe/xe faults.
- **Cards split across TWO OR MORE PCIe root complexes** (common on dual-socket servers and AMD EPYC 7xx2/7xx3/9xx4 multi-die boards where slots belong to different NBIO root complexes such as `0000:00`, `0000:40`, `0000:80`, `0000:c0`): sustained direct GPU-to-GPU peer BAR writes and zero-backoff spin-polling across root complexes can trigger **AMD EPYC Data Fabric sync floods, PCIe Completion Timeouts (CTOs), and hard machine resets**.

### How to check your machine's PCIe layout

Run B-Line's read-only topology checker (no GPU access, no root needed):

```bash
python3 -I scripts/b70/check-pcie-topo.py
```

It reads Linux sysfs (`/sys/bus/pci/devices/<bdf>`) using the exact same `pciDDDD:BB` + bridge-chain rules as the C++ engine (`src/util/transport.cpp`), with an automatic `lspci -Dtv` fallback. Exit codes: `0` = all cards share one root complex (direct P2P safe), `3` = cards span multiple root complexes, `4` = topology unknown.

You can also verify manually with `lspci -Dtv`:

```bash
lspci -Dtv
# Good (one root complex — all four e223/e222 GPUs sit under ONE +-[0000:XX]- block):
# +-[0000:80]-+-01.1-[81-8a]----00.0-[82-8a]-+-01.0-[83]----00.0  Intel ... [e223]
#             |                              +-02.0-[84]----00.0  Intel ... [e223]
#             |                              +-03.0-[85]----00.0  Intel ... [e223]
#             |                              \-04.0-[86]----00.0  Intel ... [e223]
#
# Cross-RC (two root complexes — 0000:00 and 0000:40):
# +-[0000:00]-+-01.1-[03]----00.0  Intel ... [e223]
# |           \-01.2-[04]----00.0  Intel ... [e223]
# \-[0000:40]-+-01.1-[44]----00.0  Intel ... [e223]
#             \-01.2-[48]----00.0  Intel ... [e223]
```

Or directly from sysfs:

```bash
for d in /sys/bus/pci/devices/*; do
  grep -qiE '0xe22[23]' "$d/device" 2>/dev/null && readlink -f "$d"
done
```

Look at the `pciDDDD:BB` component in each printed path (for example `pci0000:80` vs `pci0000:00` and `pci0000:40`). If all 4 cards print the same `pciDDDD:BB`, they share one root complex.

### PCIe link check (warnings only)

`check-pcie-topo.py` also reads the **slot link** of every card (the link at the host's root port: the card itself reports a small internal link behind its own PCIe switch, which says nothing about the slot) and warns when:

- a x16 card (Arc Pro B70 / B65) sits in a slot that is x8 or narrower. The Reddit r/IntelArcPro report of two B70 on a x8/x8 bifurcated board (233 tok/s for one user, about 1500 at 8 users, which looked like two one-card copies and not tensor parallel) is this case. One card still works; tensor parallel across the cards and the model load are slower;
- a card hangs off the chipset: an Intel PCH root port, or more bridges between the root port and the card than the card's own switch pair (an extra switch, usually the chipset). The chipset's link to the CPU (usually x4) is shared with everything else on it. A card behind the chipset also counts as sitting on the same root complex as the others in the root-complex check, which says nothing about its bandwidth.

Cards lower their link width when idle, so the check uses the width the root port is set up for (its maximum), not the width at this moment. `scripts/start-server.sh` runs `check-pcie-topo.py --warn-only` and prints what it finds to stderr; it never changes a setting or stops the start. `XEN_TOPO_CHECK=0` turns it off. Run it by hand to see the layout: `python3 -I scripts/b70/check-pcie-topo.py`.

**Why `lspci` shows x1 on the GPU.** Each B70 has its own PCIe switch on the board, between the slot and the GPU. `lspci -vv` (or `/sys/bus/pci/devices/<gpu>/current_link_speed`) on the GPU function reports that internal link, typically `2.5 GT/s x1`, whatever the slot is. The slot link is the one at the host's root port (the first bridge above the card), and that is what `check-pcie-topo.py` reads. To check by hand, look at the root port: `lspci -vv -s <root port>` and read `LnkCap` (what the slot is wired for) and `LnkSta` (now; an idle card lowers it). Example from a tester's 2-card board (issue #12): the GPUs both read x1 2.5 GT/s, while the root ports read x16 for the CPU slot and x4 at 8 GT/s for the chipset slot.

**A card on the chipset and the transport mode.** With two or more cards and one of them behind the chipset, `check-pcie-topo.py` prints no `XEN_P2P_MODE` recommendation, only a warning. We have not tested tensor parallel across a chipset-attached card, and we have not measured `peer` against `host` on such a layout ([transport.md](transport.md): the host-staged mode is not measured on cards yet). `peer` is direct GPU-to-GPU copies; `host` stages every inter-card payload and flag through host RAM, so no card touches another card's memory. The safe layout is one server per card, which is what the tester with this board runs (all experts resident, quality 34/34 on each). If you try tensor parallel across the chipset card and it fails or is slow, set `XEN_P2P_MODE=host`. Nothing is changed for you.

### What to do if your cards span multiple root complexes

1. **Best performance:** Move all 4 cards into slots wired to the **same** PCIe root complex (or onto one 4-slot PCIe switch backplane/riser). If you have an 8- or 12-card machine where 4 cards already share a root complex, `scripts/install.sh --model qwen38` prints a `--pci <bdf1>,<bdf2>,<bdf3>,<bdf4>` tip naming those 4 cards.
2. **Safe without moving hardware — host-staged mode (`XEN_P2P_MODE=host`):** Every inter-card payload, mailbox, and readiness flag is double-buffered through host-pinned system RAM (`sycl::malloc_host`) with L1+L2 bypass loads, system fences, and bounded exponential spin backoff (`XEN_SPIN_BACKOFF=1024`). Zero direct GPU-to-GPU peer BAR reads or writes are issued.
   - `scripts/install.sh --model qwen38` runs `check-pcie-topo.py` automatically: if your cards span root complexes (or topology cannot be read), `--p2p auto` **automatically switches to `XEN_P2P_MODE=host`**.
   - If you explicitly pass `--p2p peer` on a cross-RC layout, the installer **refuses to start** unless you also pass `--unsafe-cross-rc`.
   - When host-staged mode is active and your box has >= 96 GiB free RAM per copy, the installer automatically enables `XEN_PLE_RESIDENT=1` so the ~47.7 GiB PLE table stays resident in RAM instead of causing unhidden file/page-cache reads before each step.
3. **Hybrid topology mode (`XEN_P2P_MODE=topo`):** Enables direct P2P only for pairs behind a shared PCIe switch and host-stages all other pairs. On dual-RC hosts (2 cards on RC A + 2 cards on RC B), see [docs/transport.md](transport.md) for the opt-in `XEN_P2P_TOPO_RC=1` + `XEN_HOST_*` flags (pending card A/B validation).

---

## Quick start (one command)

```bash
git clone https://github.com/nxtlvlyt/b-line && cd b-line
scripts/install.sh --model qwen38 --dry-run   # inspects cards, PCIe root complexes, RAM, disk; changes nothing
scripts/install.sh --model qwen38             # asks before downloads and sudo
```

Common variations:

```bash
scripts/install.sh --model qwen38 --p2p host               # force safe host-staged transport
scripts/install.sh --model qwen38 --pci 83:00.0,84:00.0,85:00.0,86:00.0   # pick 4 same-RC cards on a larger box
scripts/install.sh --model qwen38 --copies-of 2            # 2-card mode (cold experts in host RAM)
scripts/install.sh --model qwen38 --copies-of 1            # 1-card mode (cold experts in host RAM)
scripts/install.sh --model qwen38 --no-drafter             # skip the third-party DFlash 2 drafter
scripts/install.sh --model qwen38 --model-dir ~/my-models  # reuse checkpoint/drafter already on disk (read-only)
```

Full flag reference, router details, `bline-ctl.sh`, and `--uninstall`: [docs/install.md](install.md).

---

## Manual setup (step by step)

Run from the repository root on Ubuntu 26.04 with `render`/`video` group membership.

### 1. Toolchain and 26.44 user-space GPU driver

```bash
sudo apt install -y git curl build-essential cmake ninja-build pipx
# Install Intel oneAPI 2026.2 + oneDNN 3.13 (either via Intel's official oneAPI apt repo, or scripts/install-deps.sh)
scripts/b70/get-neo-26.44.sh          # unpacks Intel compute-runtime 26.44.40734.8 to ~/neo-26.44.40734.8 (no sudo)
scripts/b70/build-ze-loader.sh        # builds Level Zero loader 1.34.0 to ~/ze-loader-1.34.0 if system libze-dev missing
```

### 2. Build and host tests

```bash
scripts/b70/build.sh --test           # Release AOT build for Battlemage (bmg) + ctest -L host
```

### 3. Download weights (Phase 1: Intel AutoRound int4 + third-party DFlash 2 drafter)

```bash
pipx install huggingface_hub && pipx ensurepath   # open a new shell if newly installed
hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897 --local-dir ~/models/qwen38-w4a16-intel
# Optional but strongly recommended for the ~250 tok/s 1-user speed (third-party drafter by Inco AI, Apache-2.0):
hf download incoai/Qwen3.8-Flash-Next-DFlash2 --revision a22a1744e85c17364dcc54a6a420af7135d4c7f6 --local-dir ~/models/qwen38-flash-next-dflash2
```

*(Both 40-hex `--revision` hashes above are the pinned commits. The matching `sha256sum -c` lists ship in this repository at `scripts/data/qwen38-model.sha256` and `scripts/data/qwen38-drafter.sha256`; `scripts/install.sh --model qwen38` checks every listed file after it downloads.)*

### 4. Check PCIe layout and Level Zero card indices

```bash
python3 -I scripts/b70/check-pcie-topo.py
source scripts/oneapi-env.sh && source scripts/b70/env-neo.sh
LD_LIBRARY_PATH=$PWD/build:$LD_LIBRARY_PATH ZE_FLAT_DEVICE_HIERARCHY=FLAT build/xenithium-probe devices
```

### 5. Serve

**4 cards on one PCIe root complex (full direct-P2P speed):**

```bash
CARDS=0,1,2,3 MODEL=~/models/qwen38-w4a16-intel DRAFTER=~/models/qwen38-flash-next-dflash2 \
  scripts/b70/serve-qwen38.sh --api-key-file ~/.local/share/bline/api-key
```

**4 cards spanning multiple PCIe root complexes (safe host-staged mode):**

```bash
CARDS=0,1,2,3 XEN_P2P_MODE=host XEN_PLE_RESIDENT=1 \
  MODEL=~/models/qwen38-w4a16-intel DRAFTER=~/models/qwen38-flash-next-dflash2 \
  scripts/b70/serve-qwen38.sh --api-key-file ~/.local/share/bline/api-key
```

*(Omit `XEN_PLE_RESIDENT=1` if your host has less than 96 GiB free RAM.)*

**2 cards or 1 card (cold experts in host RAM):**

```bash
# 2 cards (TP2, 16 slots, >= 48 GiB free RAM):
CARDS=0,1 MODEL=~/models/qwen38-w4a16-intel DRAFTER=~/models/qwen38-flash-next-dflash2 scripts/b70/serve-qwen38.sh
# 1 card (TP1, 4 slots, >= 64 GiB free RAM):
CARDS=0 MODEL=~/models/qwen38-w4a16-intel DRAFTER=~/models/qwen38-flash-next-dflash2 scripts/b70/serve-qwen38.sh
```

Quick smoke test + markup-guard check:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-flash-next-w4a16-intel","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
python3 scripts/b70/injection-check.py http://127.0.0.1:8000 --model qwen38-flash-next-w4a16-intel
```

### 6b. Card clock and PCIe power settings (root, optional)

To prevent the GPUs from downclocking between short decode kernels or PCIe links from entering power-saving states between transfers:

```bash
# as root; not persistent (a reboot resets them)
for d in /sys/class/drm/card*/device/tile*/gt*/freq0; do
  [ -w "$d/min_freq" ] && cat "$d/rp0_freq" > "$d/min_freq"
done
echo performance > /sys/module/pcie_aspm/parameters/policy
# undo: echo 1200 > .../min_freq (your card's old value); echo default > /sys/module/pcie_aspm/parameters/policy
```

`scripts/install.sh --model qwen38` offers to apply these only to the cards in use (saving the old values once and restoring them on `--uninstall`).

---

## Settings reference

### Defaults set by `scripts/b70/serve-qwen38.sh`

| Setting | 4-card default | 2-card / 1-card default | Why |
|---|---:|---:|---|
| `XEN_Q38_TP` | `4` | `2` / `1` | Tensor-parallel card count derived from `CARDS`. |
| `XEN_SLOTS` | `64` | `16` / `4` | Concurrent decoding slots. 64 slots drive ~935 tok/s aggregate on 4 cards; lower to `16` for a larger KV pool per user. |
| `XEN_CONTEXT` | `262144` | `262144` | Max per-request context: the model's native length on every layout (YaRN to 1,048,576 only when asked per request). |
| `XEN_KV` | `int8-v4` | `int8-v4` | The production setting on every layout (keys int8, values int4). `int8` changes the numerics (greedy output no longer matches production) and the 1-user speed; keep `int8-v4` unless you re-measure. |
| `XEN_KV_SPLIT` | `heads` | `heads` | Production setting. `tokens` (TP4 only) gives a larger pool but is not part of the proven production setup (numerics and 1-user speed differ). |
| `XEN_RESERVE` | `1.6` | `0.25` | Production's VRAM headroom per card (GiB) on 4 cards. |
| `XEN_VISION` | `1` | `0` | Image input on, as in production (4 cards); off on 1-2 cards to keep VRAM for experts. |
| `XEN_CHAT_TEMPLATE` | `models/presets/qwen38-flash-next-chat_template.jinja` | same | Production's chat template (the checkpoint's plus the thinking switch and effort mapping). |
| `XEN_KV_POOL_TOKENS` | `auto` | `524288` | On TP4 claims all remaining VRAM after weights/drafter/graphs; on TP2/TP1 caps the pool so more hot experts fit in VRAM. |
| `XEN_MOE_CPU` | `off` | `auto` | The CPU expert path stays off on 4 cards (production setting); 1–2 cards run cold experts on CPU/PCIe (`auto`). |
| `XEN_KV_LEND` | `on` | `on` (`lru`, 300 s grace) | Lends idle KV pages to hold extra hot experts on 1–2 cards and returns pages as conversations grow. |
| `XEN_P2P_MODE` | `peer` (same RC) or `host` (cross RC) | `peer` / `host` (TP2) | Inter-card transport. Auto-selected by `scripts/install.sh --model qwen38` via `check-pcie-topo.py`. |
| `XEN_UNCOMPRESSED` | `peer` | `peer` | Allocates peer-accessible VRAM mailboxes uncompressed (fixes kernel >= 7.2.7 / 7.3.7 driver compression faults while keeping compression on weights). |
| `XEN_PREFIX_CACHE_GIB` | `24` | `8` | Host RAM for remembered conversations (`XEN_PC_MARK_LAST=1`, `XEN_PC_SLOT_RESERVE=1`, `XEN_PREFIX_MARK_MIN=256` on every layout); 2-/1-card default to `8` to leave host RAM for cold experts. |
| `XEN_MARKUP_GUARD` | `1` | `1` | Encodes user/tool text as plain text so literal `<|im_start|>` / `<|im_end|>` tokens in user prompts cannot inject chat roles. |
| `XEN_REPETITION_DETECTION` | `max=1,min=1,count=128` | `max=1,min=1,count=128` | Stops degenerate infinite-repeat loops cleanly without altering normal outputs. |
| `XEN_SPILL_BATCH` / `XEN_SPILL_ASYNC` | `1` / `1` *(when `--kv-spill-dir` is given)* | `1` / `1` | Batched, two-thread async NVMe Tier-2 KV spill (eliminates ~30 s scheduler stalls when long parked sessions spill to disk). |

For upstream Xenithium's full Qwen3.8 tuning rationale and tried-and-rejected switches, see [docs/qwen38-flash-next/recommended-settings.md](qwen38-flash-next/recommended-settings.md) and [docs/server-env.md](server-env.md).

### Opt-in B-Line `q38-final` switches (default-off / default-unchanged)

Every additional B-Line engine optimization on this branch is opt-in so default numerics remain bit-for-bit aligned with upstream unless enabled:

| Switch | Effect | Verification gate |
|---|---|---|
| `--step-rows 128` / `XEN_STEP_ROWS=128` | Raises TP4 decode step capacity from 64 to 128 rows for high-concurrency batches (extra scratch VRAM printed at load). | `scripts/gate-rows128.sh` |
| `XEN_SLOTS_WIDE=1` (with `XEN_SLOTS` 17..32 and `--step-rows 32`) | One or two cards may run 17-32 slots (default 16; a 16-row step runs 16 streams at most, so 32-row steps are required). Four cards already take 64. At 17+ streams every stream decodes plain, with no drafts: about +5 to 6 % in all, slower for each user ([server-env.md](server-env.md#opt-in-17-to-32-slots-on-one-or-two-cards-xen_slots_wide)). | `test_q38_wins_host` (limits), card plan in the c565 notes |
| `--decode-wire bf16`, `--decode-moe-wire bf16`, `XEN_DFLASH_WIRE_BF16=1`, `XEN_HC_PAIR_NORM=1`, `--q38-drafter-int4`, `XEN_DEC_OWNER_MIN_ROWS`, `XEN_DEC_SKIP_FINAL_RES_SHARE` | Opt-in TP4 decode bandwidth / kernel optimizations (`q38-wins`). | `scripts/gate-q38-wins.sh` |
| `XEN_P2P_MODE=topo`, `XEN_P2P_TOPO_RC=1`, `XEN_HOST_SMALL_MAIL=1`, `XEN_HOST_PLE_OVERLAP=1`, `XEN_HOST_FLAG_WAIT=1`, `XEN_HOST_BATCH_COPY=1`, `XEN_SPIN_BACKOFF=N` | Dual-RC / host-staged latency optimizations (zero cross-RC peer BAR writes). | [docs/transport.md](transport.md), `test_wire`, `test_moe` |
| `XEN_PF_DFLASH_CTX=0..3`, `XEN_VERIFY_FETCH=1`, `XEN_PF_LANES_MAX=N`, `XEN_PF_COALESCE_MS`/`MIN`, `XEN_QWEN38_PF_MERGE=1`, `XEN_QWEN38_PF_FUSED=1`, `XEN_QWEN38_PF_FUSED_OWNER=1`, `XEN_QWEN38_PF_LONG_PARTS=0/1` | Prefill latency and multi-lane batching controls. | `test_pf_merge_host`, GPU parity probes |
| `XEN_QWEN38_MROPE=1` (with `XEN_VISION=1`) | 3-axis M-RoPE for multimodal image rows (refused with YaRN tiers). | `test_qwen38_mrope_host` |
| `XEN_THINKING_BUDGET=N`, `XEN_THINKING_BUDGET_TABLE="..."` | Caps reasoning tokens (per-server, per-effort table, or per-request `thinking_token_budget`; accepts `reasoning.effort="off"` / `false`). | `test_thinking_budget_host`, `test_thinking_effort_host` |
| `XEN_PLE_RESIDENT=1` (+ `XEN_PLE_MLOCK=1`) | Keeps the ~47.7 GiB PLE table resident in host RAM (strongly recommended with `XEN_P2P_MODE=host` when >= 96 GiB RAM is free). | Startup RAM check |

---

## Model-download plan

B-Line ships **no model weights** in this repository. Downloads follow a two-phase plan:

### Phase 1 (Now — Public Release)

1. **Main checkpoint:** [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (181.2 GB in 29 files at the pinned revision, symmetric int4 group 128 + FP8 PLE).
   - Ready to serve directly with zero local baking time and zero extra baking disk space.
   - Downloaded via `hf download` into `<target>.part`, validated by content (`qwen4_exp`, symmetric int4 g128, all index shards present) and `sha256sum -c` against the pinned manifest `scripts/data/qwen38-model.sha256` (generated from the HF API listing at revision `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`), then atomically renamed into place.
2. **Speculative drafter (optional, on by default; `--no-drafter` skips it):** Third-party DFlash 2 drafter ([`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2), 1.2 GB in 6 files at the pinned revision; by **Inco AI**, Apache-2.0 — see the credit at the top of this page).
   - **Never re-hosted by B-Line.** Always fetched directly from its upstream Hugging Face repository to the user's local disk, with a prompt reminding users to check the licence on its Hugging Face page.

### Phase 2 (now on Hugging Face - B-Line's own int4 checkpoint)

B-Line's symmetric int4 checkpoint of Qwen3.8-Flash-Next is published as `nxtlvltech/Qwen3.8-Flash-Next-B-Line-int4` (generic calibration data only; see its model card for how it was made and its licence, which is Qwen's).

- It is used through `--model-dir` (see above); the default install still downloads Intel's public AutoRound checkpoint.
- Intel's public AutoRound checkpoint stays supported.

---

## Benchmarking and checks

With a server running on `http://127.0.0.1:8000`:

```bash
# Standard suite (or upstream hard bench):
build/xenithium-bench run
# Concurrency sweep up to 64 streams on a 64-slot 4-card server:
build/xenithium-bench run --set concurrency.levels=1,4,8,16,32,64
# B-Line helper wrapper (uses scripts/b70/bench.sh):
scripts/b70/bench.sh
# Markup-guard check (verifies raw <|im_start|>/<|im_end|> in user messages cannot inject roles):
python3 scripts/b70/injection-check.py http://127.0.0.1:8000 --model qwen38-flash-next-w4a16-intel
```

Before enabling opt-in `q38-rows128` or `q38-wins` switches on a new driver/kernel, run the shipped GPU bit-exact gates:

```bash
scripts/gate-rows128.sh
scripts/gate-q38-wins.sh
```

---

## Known limits and pre-publish status

- **Release card gate (8 Dec 2026, 4x B70, one root complex):** greedy output identical to production (8 of 8 one at a time, 8 of 8 at once), 16 users 746 tok/s, 64 users 935 tok/s, load 70 s, no new faults logged. Its own 1-user run read 242 tok/s on a busy box; the later **parity run (8 Dec) passed**: greedy 8/8 identical to production, 1 user 250.8 tok/s normal answers and 311.3 pure writing (medians, box busy, load 5-23), within 0.5% of production. The release build has not been re-run alone on a quiet box; the quiet-box figure (298.3, an earlier build) is from 7 Dec.
- **Model upload in progress:** B-Line's own int4 checkpoint (`nxtlvltech/Qwen3.8-Flash-Next-B-Line-int4`) is not on Hugging Face yet (upload running). This preview installs Intel's public checkpoint, which the numbers above were measured with.
- **Still not measured by us:** cross-root-complex `XEN_P2P_MODE=host` / `topo` speeds (needs a card window across two root complexes), 2-card and 1-card hard-bench speeds, and the opt-in `scripts/gate-rows128.sh` / `scripts/gate-q38-wins.sh` GPU gates on this release build. Those switches are off by default.
- **Checksums:** `scripts/data/qwen38-model.sha256` and `qwen38-drafter.sha256` hold the sha256 of every large (LFS) file at the pinned revisions, taken from the Hugging Face API. The small files have no sha256 in the API; for those the lists carry the git blob id and the `--revision` pin is the check; mark them 'verify after download'.
- **Vision + 4 cards:** Enabling `XEN_VISION=1` takes ~0.7 GiB/card from the KV pool (on 2-card/1-card modes it also displaces a slice of hot experts into host RAM). `XEN_QWEN38_MROPE=1` requires `XEN_VISION=1` and is refused with YaRN tiers.
- **Cross-RC direct P2P:** Never force `--p2p peer --unsafe-cross-rc` across PCIe root complexes on AMD EPYC hosts unless you specifically accept the risk of PCIe completion timeouts and hard resets.
