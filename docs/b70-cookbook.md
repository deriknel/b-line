# Qwen4-35B-A3B on one or two Intel Arc Pro B70

<sub>Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).</sub>

A cookbook: what we ran, how to build it, how to serve it on 1 card or 2 cards, and how we measured it.

**Credit:** Xenithium is Niluthon's engine (Apache-2.0); this is our Qwen4 port and patches on it. DFlash2 drafter by
RadixArk (not included; see [drafting.md](drafting.md)). Qwen4 by Qwen.

This is an unofficial port. It is not made or endorsed by Niluthon and is not part of upstream Xenithium
(<https://github.com/Niluthon/Xenithium>). Upstream is adding its own Qwen4 support; when that ships, prefer it.

**One command instead:** `scripts/install.sh` runs steps 1-6 below for you (see [install.md](install.md)). By default it downloads our pre-baked 4-bit model (about 45 GB) instead of steps 4 and 5; `--from-source` does steps 4 and 5 as written here. This page is the manual path and keeps every detail.

## What you get

| | 2 cards (TP2) | 1 card (TP1) |
|---|---:|---:|
| 1 user, decode | 439-443 tok/s | 334 tok/s |
| 16 users at once, total | 1,122 tok/s | 773 tok/s |
| longest prompt tested | 1M tokens | 192K tokens (the KV cache has room for one 1M chat; not run) |
| quality vs the BF16 model (2,048 tokens) | KL 0.0445, same top token 92.0 % | not measured separately |

Same model on both: 4-bit experts, int8 dense weights at run time, KV cache with int8 keys and int4 values, 16 slots,
1M context, vision on, RadixArk's DFlash2 draft model. The full tables are in [Results](#results). With the drafter
off, one card gives 141 tok/s for one user ([proof](../proof/PROOF.md)).

## What we ran on

| Part | Version |
|---|---|
| GPUs | 2 x Intel Arc Pro B70, 32 GB each (Battlemage G31) |
| Host | AMD EPYC 7713 (64 cores, PCIe 4.0), 512 GiB RAM |
| OS | Ubuntu 26.04.1 LTS, kernel 7.3.7 (mainline build) with its in-tree `xe` driver |
| GPU user-space driver | Intel compute-runtime **26.44.40734.8** (`libze-intel-gpu1`, `intel-opencl-icd`, `intel-ocloc`), IGC 2.43.9, gmmlib 22.10.2: Intel's release `.deb` files, unpacked into a folder, **not installed** |
| Level Zero loader | 1.34.0, built from source |
| Compiler | Intel oneAPI 2026.2.0 DPC++/C++ (`icpx` 2026.2.0.20261001), oneDNN 3.13 |
| Build tools | CMake 4.2, Ninja 1.13 |
| Engine | Xenithium upstream master `8cabdb1e` (2 Dec 2026) + our patches + our Qwen4 port: this repository. Its engine code is the build we measured on 4 Dec; only comments, docs, notices, one log message and one test changed since. |

**Kernel.** Upstream Xenithium lists the stock Ubuntu 26.04 kernel (7.0) for B70 cards. Every number here ran on 7.3.7;
we have not run this port on 7.0 ourselves. Two replications did, on the stock Ubuntu kernel 7.0.0-44 with runtime 26.44
([#1](https://github.com/nxtlvlyt/b-line/issues/1), [#2](https://github.com/nxtlvlyt/b-line/issues/2); numbers in the README's [Replications](../README.md#replications)): both ran clean, quality 34/34.
The driver memory compression that `XEN_UNCOMPRESSED` works around needs kernel 7.2.7 or newer, so on 7.0 the switch
has nothing to do: #1's control run with `none` gave the same numbers within noise. The crash below is a 7.3.7 problem.

**The kernel 7.3.7 crash and its fix.** On kernel 7.3.7 with runtime 26.35 or 26.44, our first multi-card Xenithium
servers crashed about 30 seconds after launch: a card read a GPU address that was not mapped, the driver logged a
CAT error and the device was lost. The cause: on these versions the runtime may compress device memory, and the
mailboxes that the *other* card writes into (for the cross-card sums) were compressed. A peer card's writes do not go
through the owner's compression, so the owner read them back wrong. The fix in this fork: those peer mailboxes are
allocated uncompressed (`XEN_UNCOMPRESSED=peer`, the default; `all` and `none` exist for testing; see
[server-env.md](server-env.md)). Everything else keeps compression. With it, 2-card serving ran clean on 7.3.7 in all
our runs. We reported the root cause upstream:
[Niluthon/Xenithium#28](https://github.com/Niluthon/Xenithium/issues/28#issuecomment-7386107390).

**Why the 26.44 runtime.** The engine compiles its GPU code ahead of time with the `ocloc` it finds. We build with
the 26.44 `ocloc` and run on 26.44. Our first runs used Ubuntu 26.04's own runtime (26.05) instead, and kernels that
handle an odd number of rows gave wrong results: prompts of odd length came out as garbage (perplexity 2,264 instead
of 1.95 on the same prompts). On 26.44 they are right. Xenithium's own install script pins runtime 26.35; we have not
tested this port on 26.35.

The 26.44 files are unpacked, not installed, so only the server process uses them and the rest of the machine stays
on its system driver. If the box is yours alone you can install the same `.deb` files system-wide instead.

**Host memory and disk.** The server copies the model's 21 GB engram table (per-layer embeddings) into RAM at load,
locks it with `mlock()` so heavy disk or download I/O cannot swap it out, and refuses to start with less than that + 8 GiB
available. If `RLIMIT_MEMLOCK` is too low, it warns and continues unlocked; the serve scripts raise `ulimit -l` where
allowed (and `bline-ctl.sh unit` sets `LimitMEMLOCK=infinity`; `compose.yaml` sets `memlock: -1`). On a host whose
default user hard limit is under 24 GiB, add `* soft memlock unlimited` and `* hard memlock unlimited` to
`/etc/security/limits.d/99-bline-memlock.conf` and log out and in again. Baking needs about 190 GB of disk (source
106 GB, work folder 21 GB, output 58 GB; or about 60 GB with the pre-baked 4-bit download).

## Steps

The scripts are in [`scripts/b70/`](../scripts/b70). Run them from the repo root unless noted. Server-side steps run on
the machine with the cards.

### 1. Toolchain

```bash
sudo apt install -y git curl build-essential pipx
git clone https://github.com/nxtlvlyt/b-line ~/qwen4-port && cd ~/qwen4-port
scripts/install-deps.sh                     # Xenithium's: oneAPI 2026.2, oneDNN, Level Zero, the GPU runtime, cmake, ninja, ffmpeg
sudo usermod -aG render,video "$USER"       # GPU access; log out and in again
```

After logging in again: `cd ~/qwen4-port` and check that the cards show up (`ls /dev/dri/renderD*`).

`install-deps.sh` installs Xenithium's pinned GPU runtime (26.35) system-wide, unless a newer one is already installed
(then it keeps that one and never downgrades without `--allow-downgrade`). 26.35 is not the runtime we measured;
step 2 is required, not optional. If Launchpad does not answer, the script stops after about 2 minutes: install only
oneAPI from Intel's apt repository (`sudo apt install intel-oneapi-compiler-dpcpp-cpp-2026.2 intel-oneapi-dnnl-devel-2026.1`)
and continue with step 2. A oneAPI 2026.2 installed elsewhere works too (`export XEN_ONEAPI=<dir>`).

**oneAPI layouts.** The scripts find oneAPI 2026.2 in the umbrella folder (`$XEN_ONEAPI`, then
`/opt/intel/oneapi/2026.2`) or in the component layout the apt packages alone give (`/opt/intel/oneapi/compiler/2026.2*`,
`compiler/latest`, with oneDNN in `dnnl/2026.2*` or `dnnl/latest`; `ONEAPI_ROOT` moves the root). `env-neo.sh` takes the
first of these, then the lib folder beside the `icpx` on your PATH, that holds `libsycl.so*`, and prints the one it
chose. Set `ONEAPI_LIB=<the folder with libsycl.so>` to pick another; it must hold `libsycl.so*` or the script stops
and names `ONEAPI_LIB`.

**Ubuntu 24.04 hosts.** Intel's oneAPI 2026.2 apt packages require `glibc 2.43` (Ubuntu 26.04; Ubuntu 24.04 ships
`glibc 2.39`). On Ubuntu 24.04 with a Linux 7.0+ kernel (`xe` driver), use the **Docker image** (`docker/Dockerfile`,
`compose.yaml`, or `scripts/docker.sh`), which runs Ubuntu 26.04 and oneAPI 2026.2 inside the container over the host's
kernel and `/dev/dri` (see [README: Run with Docker Compose](../README.md#run-with-docker-compose)). Testers have also
run natively on Ubuntu 24.04.5 with kernel 7.0 (see [README Replications](../README.md#replications)), but that native
24.04 path is **reported working only — exact oneAPI install details are unknown and not verified by us**.

### 2. The 26.44 GPU runtime (no sudo)

```bash
scripts/b70/get-neo-26.44.sh       # downloads 6 .debs into ~/neo-26.44.40734.8, checks sha256, unpacks
scripts/b70/build-ze-loader.sh     # optional: the loader our numbers used, into ~/ze-loader-1.34.0
```

`scripts/b70/env-neo.sh` is what the other scripts source. It puts the unpacked libraries first, points the Level Zero
loader at the unpacked driver only (`ZE_ENABLE_ALT_DRIVERS`) and gives OpenCL (which oneDNN uses) its own vendors
folder, because the packaged `intel.icd` names the system driver's path. It finds both folders above by default; if
you put them elsewhere, **export** `NEO_DIR` / `ZE_LOADER_DIR` in every shell that builds or serves (`export NEO_DIR=...`;
a plain `NEO_DIR=...` line is not seen by the scripts you start from that shell, so they fall back to the default folder).
When the folder has no unpacked driver the script stops and names `NEO_DIR`.

### 3. Build

```bash
cd ~/qwen4-port && scripts/b70/build.sh --test
```

This is Xenithium's normal build (icpx, Release, Ninja, ahead-of-time code for Battlemage) with one change: a small
`ocloc` wrapper goes first on `PATH`, so the device code is compiled by the 26.44 compiler. `--test` runs the CPU-only
gates (`ctest -L host`). Expected: all pass except `thinking-budget-host` (fails 4 checks, the same as on the base
before the port) and sometimes `launch-host` on a fresh tree ("MoE ranking none yet").

### 4. Weights

**Faster / smaller download (recommended on slow connections):** download our pre-baked 4-bit model (~45 GB instead of
the ~106 GB BF16 source, and skip step 5; this is what `scripts/install.sh` downloads by default) plus the 0.8 GB drafter:

```bash
pipx install huggingface_hub && pipx ensurepath     # the `hf` command; open a new shell after ensurepath
hf download nxtlvltech/Qwen4-35B-A3B-B-Line-int4 --revision d22d73d8e36bb86eaa60c696c576925df694e557 \
  --local-dir ~/models/qwen4-35b-a3b-w4             # pre-baked 4-bit, ~45 GB; verify with scripts/data/qwen4-35b-a3b-bline-int4.sha256
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 \
  --local-dir ~/models-src/Qwen4-35B-A3B-Dflash2    # 395M params, BF16, ~0.8 GB
```

**Or from Qwen's BF16 originals** (`scripts/install.sh --from-source`, then bake in step 5; ~106 GB download, ~190 GB disk):

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir ~/models-src/Qwen4-35B-A3B                    # BF16, ~106 GB
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 \
  --local-dir ~/models-src/Qwen4-35B-A3B-Dflash2                                         # 395M params, BF16
```

The drafter's page lists Apache-2.0 (checked 8 Dec 2026; none on 4 Dec); read [drafting.md](drafting.md) before you share it.

For answer quality (reasoning effort `xhigh`, thinking budget), see [qwen4-best-answers.md](qwen4-best-answers.md).

### 5. Bake the 4-bit model (CPU only)

```bash
cd ~/qwen4-port
SRC=~/models-src/Qwen4-35B-A3B OUT=~/models/qwen4-35b-a3b-w4 scripts/b70/bake.sh
```

| Step | What it makes | Our time |
|---|---|---|
| `ple` | the engram table as int8 rows (19.7 GiB) | 68 s |
| `rtn` | 40 layers x 256 experts, int4, group 128, round-to-nearest | 57 s |
| `assemble --act-bits 16 --natives optional` | the checkpoint the server loads | 9 s |
| `pack-native` | two-card expert packs (without them the server packs at load) | 14 s |
| `xenithium-inspect --cards 2 --context 1048576` | checks the layout and prints the 2-card memory budget | <1 s |

Why these formats, and what we measured against them (group-16 GPTQ, Sergio's XeBit4, BF16 trunk): see
[qwen4-quant.md](qwen4-quant.md).

**Optional: 8-bit experts** (`BITS=8 ... scripts/b70/bake.sh`, default `OUT=~/models/qwen4-35b-a3b-w8`, or the
pre-baked [nxtlvltech/Qwen4-35B-A3B-B-Line-int8](https://huggingface.co/nxtlvltech/Qwen4-35B-A3B-B-Line-int8)): experts
int8 per output row, closer to the BF16 model (on the cards KL 0.0272 against 0.0445, same top token 94.5-94.8 % against
92.0 %), two cards only, about half the KV room (1,853,568 tokens), 364 against 424 tok/s for 1 user in the same
session. Measured on cards 5 Dec 2026: see [qwen4-quant.md, Q8 experts option](qwen4-quant.md#q8-experts-option).

The steps took about 2.5 minutes, about 4 minutes wall clock in all (NVMe disks). The output folder also gets the
model's `LICENSE`, `README.md` and tokenizer files.

### 6. Serve

Find your card numbers first (Level Zero indices, flat hierarchy):

```bash
cd ~/qwen4-port
source scripts/oneapi-env.sh && source scripts/b70/env-neo.sh
LD_LIBRARY_PATH=$PWD/build:$LD_LIBRARY_PATH ZE_FLAT_DEVICE_HIERARCHY=FLAT build/xenithium-probe devices
```

**Two cards:**

```bash
CARDS=0,1 MODEL=~/models/qwen4-35b-a3b-w4 DRAFTER=~/models-src/Qwen4-35B-A3B-Dflash2 scripts/b70/serve-2card.sh
```

This turns on the prompt-read switches ([6a](#6a-prompt-read-switches-two-cards)): prompts are read about a third
faster, with the same output bits, for a smaller KV pool. `PROMPT_SWITCHES=0` in front of the command starts the server
without them.

**One card:**

```bash
CARD=0 MODEL=~/models/qwen4-35b-a3b-w4 DRAFTER=~/models-src/Qwen4-35B-A3B-Dflash2 scripts/b70/serve-1card.sh
```

The server runs in the foreground and is ready when it logs `serving on` and `/health` answers `200` (about 20-30 s on 2 cards; `/health` and `/ping` return `503` until all prefix-cache snapshot host buffers are pinned, and any early request waits for pinning to finish). Use a second
terminal for everything after this. The scripts write `models/qwen4-35b-a3b.env`, a copy of the shipped preset that
names your `MODEL` folder. Any `XEN_*` setting in the table below can be overridden from the environment
(e.g. `XEN_VISION=0`), and extra arguments go to the server (e.g. `--api-key-file FILE`).

Both scripts start the server through `start-server.sh`, which refuses to run while another container can reach the
cards: a privileged one, or one with a `/dev/dri` device, a device rule for the cards or a bind mount of `/dev` or
`/dev/dri` (Docker or Podman). Containers that map no card (web servers, databases) are fine. If one can reach the
cards but does not use them, start with `XEN_OTHER_CONTAINERS_OK=1`. It also stops early on an `XEN_UNCOMPRESSED` other
than `peer` (the default, also when empty), `all` or `none`.

On one card `XEN_RESERVE=1.6` is required (the script sets it). With the default 0.25 GiB kept free, the KV cache,
the experts and the vision tower left 0.04 GiB, and the first 64K-token prompt crashed the server. With 1.6 GiB it ran
the whole bench and three 192K prompts at the same speed. Turning vision off (`XEN_VISION=0`) is the other way out.

What the settings are:

| Setting | Value | Why |
|---|---|---|
| `XEN_MODEL_ENV` | `qwen4-35b-a3b` | the preset: 1M context, int8-v4 KV, engram table in RAM, no hot-expert set (on 2 cards every expert fits in VRAM) |
| `XEN_Q38_TP` | 2 or 1 | cards; Qwen4 runs on the engine's `qwen38` path (the Qwen3.8 Flash-Next graph, at Qwen4's sizes) |
| `XEN_KV` | `int8-v4` | int8 keys, int4 values |
| `XEN_KV_POOL_TOKENS` | `auto` | all VRAM the weights leave: 3.41M tokens on 2 cards with the prompt-read switches (3.96M without them), 1.05M on 1 |
| `XEN_SLOTS` | 16 | conversations at once |
| `XEN_VISION` | 1 | image input on (~1 GiB) |
| `XEN_DRAFTER_MODEL` | the DFlash2 folder | speculative decoding ([drafting.md](drafting.md)) |
| `XEN_DRAFTER_CUT` | 0 | check every draft token (faster here than skipping low-confidence ones: 411 vs 386 tok/s) |
| `XEN_QWEN38_MROPE` | 1 | the multimodal position layout for image rows (already on by default for Qwen4 in this build) |
| `--drafter-feat-tap 1` | | feed the drafter the input the next layer's attention reads ([drafting.md](drafting.md)) |
| `--step-rows 32` | | 8-16 users each verify 2-3 drafts per step instead of about 1 |
| `--decode-wire bf16` | | 2 cards: decode partial sums cross between the cards as bf16 (half the bytes) |
| `XEN_EFFORT_RAISE` | 1 | 1 = `high` and an unset reasoning effort think at `xhigh`; 0 = the official template |
| `XEN_DEFAULT_THINKING` | on | off = a chat request that sends neither `enable_thinking` nor a reasoning effort answers without thinking; low / high / xhigh = a request with no effort thinks at that effort; a request's own field wins |
| `XEN_THINKING_BUDGET` | 8192 | the reasoning block is closed after this many tokens so the model answers; a request's own `thinking_token_budget` wins; 0 = no cap |
| `XEN_PF_*`, `XEN_PREFILL_CHUNK`, `XEN_RESERVE` | 2 cards: see [6a](#6a-prompt-read-switches-two-cards) | the prompt-read switches (`serve-2card.sh` only) |

The server listens on `127.0.0.1:8000` and serves the name `qwen4-35b-a3b`. It has no API key by default: add
`--api-key-file FILE` or put an authenticating proxy in front before you open it to a network.

**Sharing one gateway (`XEN_SERVED_NAME`):** requests naming a different `"model"` get HTTP 404. When putting multiple
instances or models behind one OpenAI-compatible gateway (e.g. LiteLLM, Open WebUI, or nginx), set `XEN_SERVED_NAME`
before starting the serve script (for example `XEN_SERVED_NAME=qwen4-int4 CARDS=0,1 ... scripts/b70/serve-2card.sh`, or
in `~/.local/share/bline/copies.env` when using `install.sh`) so `/v1/models` and request routing use the exact ID your
gateway expects. Pass `--model-alias name1,name2` if one server should accept additional model names.

Try it:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in five words."}],
       "max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
python3 scripts/b70/injection-check.py http://127.0.0.1:8000     # should print PASS
```

### 6a. Prompt-read switches (two cards)

Without these switches, both cards run some steps of every prompt row (the residual mixers, the shared expert, the
attention index, the expert routing). The switches give each row to one card for those steps and share the result, and
move the drafter's prompt pass off the first token's path. Every one is off in the engine; `serve-2card.sh` turns them
on, and one card ignores them. On every check we ran, the output bits were the same as without them: greedy and seeded
chat replies, greedy replies to 32K and 128K prompts, and the probe gates below (last-token logits bit for bit).

| Setting | `serve-2card.sh` | What it does |
|---|---|---|
| `XEN_PF_OWNER_TP2` | 1 | each row's residual mixers, PLE and shared expert run on one card, the sums stay with that card, and the copies between the cards overlap with work in lanes (what the engine already does on four cards). 1 shares the GDN layers' input as int8 rows (with the default `XEN_PREFILL_DENSE=w8a8-row`; otherwise it runs as 2), 2 as bf16 rows |
| `XEN_PF_SEL_OWNER_TP2` | 1 | the attention indexer's scores and top-512 pick for a row on one card, the picks shared (needs `XEN_PF_OWNER_TP2`) |
| `XEN_PF_OWNER_TP2_LANES` | 2 | at most 2 lanes (0 = up to 4); 2 measured 2-3 % faster |
| `XEN_PF_ROUTE_OWNER_TP2` | 1 | the MoE router and top-k for a row on one card, the picks shared (needs `XEN_PF_OWNER_TP2`) |
| `XEN_PF_DFLASH_CTX` | 3 | the drafter's context pass over the prompt: 1 = after the first token is picked instead of before it; 2 = only over a step's last 2,176 rows (the ones the drafter's ring keeps); 3 = both |
| `XEN_PREFILL_CHUNK` | 8192 | prompt rows per step (the preset has 4,096) |
| `XEN_RESERVE` | 0.9 | GiB kept free per card; all our 8,192-row runs used it |

`XEN_PF_SHARED_OWN=1` (the shared expert on each card's own rows, without lanes) is in the code too; it measured no
gain, so the script leaves it off. Without the script, export the same settings before `scripts/start-server.sh`:

```bash
export XEN_PF_OWNER_TP2=1 XEN_PF_SEL_OWNER_TP2=1 XEN_PF_OWNER_TP2_LANES=2 XEN_PF_ROUTE_OWNER_TP2=1 XEN_PF_DFLASH_CTX=3
export XEN_PREFILL_CHUNK=8192 XEN_RESERVE=0.9
```

The load log names what is in effect (`exact two-card prefill switches: ...` and `DFlash context pass switch ...`). A
value out of range stops the load with a message.

**Measured** 4 Dec 2026 on two cards: prompt tokens / time to the first token, one request at a time, fresh prompts of
real source code, thinking off, drafter on, median of 2-4 runs.

| 2 cards | 8K | 32K | 128K | first token, 128K |
|---|---:|---:|---:|---:|
| switches off (4,096-row chunks) | 8,410 | 8,290 | 7,850 | 16.7 s |
| `XEN_PF_OWNER_TP2`, `_SEL_` and `_LANES` only (4,096-row chunks) | 10,570 | 10,620 | 10,240 | 12.8 s |
| all of the above (`serve-2card.sh`) | 11,160 | 11,270 | 10,850 | 12.1 s |

All on is 33 / 36 / 38 % faster than off. The last row comes from a second session the same day, in which the middle
row measured 10,770 / 10,720 / 10,330. Decode did not change: 1 / 4 / 16 users 442 / 792 / 1,132 tok/s total with
everything on (441 / 790 / 1,133 without the last four rows of the settings table). A 1M-token prompt: 3 of 3
passphrases found, 173 s to the first token (288 s with the switches off).

**The cost is KV cache.** The 8,192-row chunks' buffers and the 0.9 GiB reserve come out of the auto KV pool:

| 2 cards | KV pool (tokens) | chats of 262K at once | chats of 1M at once |
|---|---:|---:|---:|
| switches off | 3,961,664 | 15 | 3 |
| `XEN_PF_OWNER_TP2`, `_SEL_` and `_LANES` only | 3,957,824 | 15 | 3 |
| all on (`serve-2card.sh`) | 3,406,656 | 12 | 3 |

One request can still be 1M tokens. If you need the context more than the last few percent of prompt speed, go back to
4,096-row chunks and keep the rest: `XEN_PREFILL_CHUNK=4096 XEN_RESERVE=0.25 scripts/b70/serve-2card.sh`. We measured
the routing and drafter switches only together with 8,192-row chunks.

To check the bits on your own two cards, the probe runs every mode against all switches off in one load and prints
PASS / FAIL per check, then the timing (the flags we ran them with; `tok.bin` is a token file made with
`tools/qwen4_ref/qwen4_ref.py tokens` as in [qwen4-35b-a3b.md](qwen4-35b-a3b.md), cycled to the length a gate needs):

```bash
F="--model $HOME/models/qwen4-35b-a3b-w4 --tp 2 --ppl tok.bin --dflash $HOME/models-src/Qwen4-35B-A3B-Dflash2 \
   --df-feat-tap 1 --mtp-vocab 98304 --kv-bytes 1 --kv-v4 1 --pf-chunk 4096 --pf-dense-a8 2 --pf-onednn 1024 --dec-wire bf16"
# owner, select, lane and routing switches (load with the two whose buffers are made at load)
XEN_PF_OWNER_TP2=1 XEN_PF_SEL_OWNER_TP2=1 build/xenithium-probe model $F --pf-exact-gate 16
# the drafter's context pass
build/xenithium-probe model $F --pf-dfctx-gate 1
```

Run them from the repo root with the runtime set up as in step 6 (`ZE_AFFINITY_MASK` = your two cards,
`ZE_FLAT_DEVICE_HIERARCHY=FLAT`) and with no server on those cards.

### 6b. Card clock and PCIe power settings (root, optional)

All the numbers in this cookbook were measured with two host settings that are not the defaults:

- **GPU minimum clock = maximum clock.** On our cards the B70's `min_freq` was 1,200 MHz by default; we set it to
  the card's `rp0_freq` (2,800 MHz), so the card does not drop its clock between the short kernels of a decode step.
- **PCIe ASPM policy `performance`**, so the links do not go into power-saving states between transfers.

```bash
# as root; not persistent (a reboot resets them)
for d in /sys/class/drm/card*/device/tile*/gt*/freq0; do
  [ -w "$d/min_freq" ] && cat "$d/rp0_freq" > "$d/min_freq"
done
echo performance > /sys/module/pcie_aspm/parameters/policy
# undo: echo 1200 > .../min_freq (your card's old value) ; echo default > /sys/module/pcie_aspm/parameters/policy
```

We did not measure these two settings on their own, so we cannot say how much each one adds, or what they cost in
power. Check the sysfs paths on your system first: the layout differs between kernel and driver versions (ours:
kernel 7.3.7, xe driver).

### 7. Bench

Concurrency and 64K rows (Xenithium's `xenithium-bench`, a client only; it can measure any OpenAI-compatible server
the same way):

```bash
cd ~/qwen4-port && URL=http://127.0.0.1:8000/v1 scripts/b70/bench.sh my-run
```

1 / 4 / 8 / 16 streams in a closed loop with fixed 600-800-token replies, thinking off, sampled; then a 64,000-token
document per agent for 1 and 4 agents, 2,000 tokens of answers each.

Long-context rows (prompt read, needles and one-user decode at 64K / 128K / 192K). Needs the `tokenizers` Python
package (`python3 -m venv ~/lc && ~/lc/bin/pip install tokenizers`) and a folder of source code to cut documents from:

```bash
~/lc/bin/python scripts/b70/long-context.py http://127.0.0.1:8000 \
  ~/models-src/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json <folder of source code> lc.jsonl 64000,128000,192000
```

A quick one-user check from any machine: [`scripts/b70/reproduce.sh`](../scripts/b70/reproduce.sh) (Python standard
library only; six cases from four prompts, greedy and temperature 0.6). It times the stream on the client; the token
count is the server's `usage` block. An earlier copy of it ([proof/reproduce.sh](../proof/reproduce.sh)) ran the
[one-card proof](../proof/PROOF.md).

```bash
BASE_URL=http://127.0.0.1:8000/v1 MODEL=qwen4-35b-a3b scripts/b70/reproduce.sh
```

Optional quality check against the BF16 model (needs a `transformers` with Qwen4 support in its own venv; CPU is
enough): the repo's `tools/qwen4_ref/qwen4_ref.py` writes reference log-probs and `build/xenithium-probe model ...
--lp-ref` compares (KL, same-top-token rate, perplexity).

## The DFlash2 drafter

RadixArk's DFlash2 drafter is what takes one user from 186 to 439 tok/s on two cards. Its credit, licence (Apache-2.0), the
download with a pinned revision, our changes around it (loader, feature tap, serving settings), acceptance rates and
numbers with it on and off are in [drafting.md](drafting.md).

## The prompt-injection fix

Builds of this port before the fix turned chat markup typed **inside a message** (`<|im_end|>`,
`<|im_start|>system`, `<think>`, `<tool_call>`) into real control tokens. A user message could close its own turn and
open a fake system turn. Qwen's reference encoder keeps such text as plain text. This repository has the fix.

The fix tokenizes the prompt in segments, like the reference encoder: template scaffolding with control tokens,
message text without them. Checked against the reference encoder (`encoding_qwen4.py`): 37 of 37 markup probes give the
reference token ids (10 of 37 before), and the host gate `xenithium-test-qwen4-segments-host` compares 373 reference
cases (tool calls, images, odd whitespace, random conversations). Ordinary chat prompts give the same token ids as
before. Tool results that end in a newline, and messages split into several text parts, now match the reference too
(one token different from older builds). `scripts/b70/injection-check.py` checks a running server.

Still true after the fix:
- `/v1/completions` takes a raw prompt and parses control tokens in it, by design (as vLLM and llama.cpp do). Don't
  pass untrusted text there.
- Clients may still send `system` / `developer` messages. A gateway that forwards untrusted `messages` must strip them.
- A custom chat template whose text differs from the built-in one falls back to the old plain tokenization (logged
  once).

## Results

Measured 4 Dec 2026 on the setup above, with our build of this engine code (only comments, docs, notices, one log
message and one test differ), or with the build just before the injection fix (same GPU code; rerun with the fix:
1 user 442-443, 16 users 1,123 total). These tables were measured without the prompt-read switches of step 6a, which
came later the same day. With them, decode is the same (1 / 4 / 16 users: 442 / 792 / 1,132 tok/s total), and the
prompt read, the 1M-token first token and the KV cache change as step 6a shows.

How to read them: **each** = the decode speed one request sees (tokens per second while it streams). **Total** = all
tokens of all streams over the wall-clock time of the round, which also counts first-token waits and streams that
finish at different times, so N x each is more than total. Replies of 600-800 tokens, thinking off, sampled. Rows with
64K-192K prompt reads, needles and decode at depth come from `long-context.py`; the rest from `bench.sh`.

**2 cards (TP2)**

| | 4 Dec 2026 |
|---|---:|
| 1 user | 439-443 (4.04 tokens per step) |
| 4 users, each / total | 197 / 706-785 (two runs) |
| 8 users, each / total | 143 / 952 |
| 16 users, each / total | 80 / 1,122 |
| first token, median at 1 / 16 users | 28 / 98 ms |
| 64K-token document, 1 agent | 453-478 |
| 64K-token document, 4 agents, each / total | 204 / 614-647 |
| prompt read at 64K / 128K / 192K tokens | 8,120 / 7,880 / 7,630 tok/s |
| 1 user decoding at 64K / 128K / 192K (1,024 tokens, temp 0.6) | 314 / 329 / 328 |
| passphrase in a code document at 10 / 50 / 90 %, 64K / 128K / 192K | 9 of 9 found |
| 1M-token prompt (one passphrase at 35 %) | found, 288 s to the first token |
| KV cache | 3,961,664 tokens: 15 chats of 262K, or 3 of 1M, at once |

**1 card (TP1)**

| | 4 Dec 2026 |
|---|---:|
| 1 user | 334 (4.05 tokens per step) |
| 4 users, each / total | 153 / 522 |
| 8 users, each / total | 103 / 670 |
| 16 users, each / total | 56 / 773 |
| first token, median at 1 / 16 users | 31 / 161 ms |
| 64K-token document, 1 agent | 356 |
| 64K-token document, 4 agents, each / total | 143 / 439 |
| prompt read at 64K / 128K / 192K tokens | 6,180 / 4,930-5,970 / 4,800-5,210 tok/s |
| 1 user decoding at 64K / 128K / 192K | 245 / 186 / 211 |
| passphrase at 10 / 50 / 90 %, 64K / 128K / 192K | 9 of 9 found |
| KV cache | 1,048,576 tokens (725,440 while spare experts still sit in it): 4 chats of 262K; one 1M chat by memory, not run |

At 4 / 8 / 16 users one card gives 38-48 % more total tokens than half of a pair (first 4-user run). A pair is 31 %
faster for one user and holds about twice the context per card.

**Prompt read by prompt size** (tokens per second; measured 4 Dec 2026 in one session on the setup above). Prompt
tokens divided by the time to the first token, one request at a time, a fresh prompt each time (nothing from the prefix
cache), thinking off, drafter on. Median of 2-4 runs; single runs for the repeated-paragraph and 1-card rows at
64K / 128K and for the switch row at 64K. The last row comes from a second session the same day (step 6a).

| prompt | 8K | 16K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|---:|
| 2 cards, real source code | 8,410 | 8,330 | 8,290 | 8,130 | 7,850 |
| 2 cards, repeated paragraphs (the prompt of the [Radiance R9700 fork](https://github.com/machddev/radiance-r9700-qwen4)'s bench) | 8,210 | 8,280 | 8,290 | 8,060 | 7,800 |
| 1 card, real source code | 6,530 | 6,450 | 6,370 | 6,210 | 5,960 |
| 2 cards + `XEN_PF_OWNER_TP2`, `_SEL_` and `_LANES` ([6a](#6a-prompt-read-switches-two-cards)), real source code | 10,570 | 10,660 | 10,620 | 10,420 | 10,240 |
| 2 cards + all prompt-read switches (`serve-2card.sh`, [6a](#6a-prompt-read-switches-two-cards)), real source code | 11,160 | - | 11,270 | - | 10,850 |

First token for a 128K-token prompt: 16.7 s on 2 cards, 12.8 s with `XEN_PF_OWNER_TP2`, `_SEL_` and `_LANES`,
12.1 s with all the switches, 22.0 s on 1 card. The prompt's kind makes no real difference. Without the switches, two
cards read prompts 1.29-1.32x faster than one. The switches (same output bits as without them on every check we ran)
make each prompt row's mixers, shared expert, attention-index pick and expert routing run on one card instead of both,
overlap the cards' sums in two lanes, and move the drafter's prompt pass off the first token's path.

**One user on one card, by prompt type, drafter on and off:** 141 tok/s with no drafter on every prompt; with it,
186 (free prose) to 426 (greedy code), median 322 over 18 runs, same text either way. Raw stream logs, the recompute
script and the client are in [proof/](../proof/PROOF.md).

**How we got here** (2 cards, same bench):

| Change | 1 user | 16 users, total |
|---|---:|---:|
| no drafter | 186 | 879 |
| the model's own MTP layer, best depth (2) | 285 | - |
| DFlash2, features = mean of the 4 streams | 305 | - |
| DFlash2, features = the next layer's attention input | 386 | 929 |
| + check every draft token (`XEN_DRAFTER_CUT=0`) | 411-414 | 931-946 |
| + 32-row steps + bf16 partial sums between the cards | 436-443 on chat prompts; code and 64K unchanged | 1,122 |

The one-user number moves with the text the model writes, because that changes how many drafts land: we saw 400-504
tok/s on 2 cards across seeds and prompt types; code runs faster (~470).

**Quality** (2 cards): against the BF16 model in `transformers` (2,048 tokens), KL 0.0445 and the same top token
92.0 % of the time. Against llama.cpp (SYCL, the UD-Q4_K_XL GGUF) on 608 positions of 19 prompts, our top token
equals llama.cpp's 93.4 % of the time. Code, chat and reasoning answers are coherent with thinking on and off; tool calls
and image input work. 4-bit for the largest dense matrices was tried and dropped: plain 4-bit fell below our bar (91 %
same top token vs BF16); a rotated 4-bit version passed it but was slower when served.

### Next to NVIDIA cards

![Qwen4-35B-A3B on 1 and 2 Intel Arc Pro B70 cards next to NVIDIA setups. 1 user, tok/s: 2 x B70 439, 1 x B70 334, RTX 4090 + 3090 Ti + 3090 199 (code 321), RTX 4090 + 3090 Ti 193 (code 311), RTX 4090 alone 299 (code 355). 16 users at once, tok/s each (total / 16): 2 x B70 70, 1 x B70 48, 3 NVIDIA cards 71, 2 NVIDIA cards 73, RTX 4090 alone n/a](images/intel-vs-nvidia.png)

The NVIDIA rows are our own runs of other engines on other machines (vLLM with our patches, which are not part of this
repository, and Strata's `alesha-pro` fork). They are there for context, and their raw logs are not in this
repository. In this image, "16 users at once" counts every row the same way: total tokens per second ÷ 16. That gives
70 (2 cards) and 48 (1 card) for the B70s. The tables above give the decode speed each stream sees while it streams:
80 and 56. Both come from the same runs (1,122 / 16 and 773 / 16 for the image).

### Community results

A tester's own numbers, from nxtlvlyt/b-line issue #12 (shared with their OK; their setup in their words):

- Setup: 2 x Arc Pro B70 run as two one-card servers (the cards sit on separate root complexes, so no TP2), i9-14900KF, 32 GB RAM; bline-rc3 with the calibrated Qwen4 int4 checkpoint (`d22d73d8`); 16 slots, 262K context, `int8-v4` KV, DFlash 2 drafter.
- Card 0, 1 user: code 335 tok/s, prose 247. 4 users: 509 tok/s total. 16 users: 897 tok/s total. A 41K-token prompt: first token after 6.72 s.
- Quality 34 of 34 on their set. No DEVICE_LOST or reset since 8 Dec 2026 over several hundred million tokens.
- With all 10,240 experts on the card the largest KV pool was about 750-800K tokens.

For a 32 GB host, see "Low-RAM hosts" in [install.md](install.md) (the same tester's settings).

#### 2 x Arc Pro B65 on a 32 GB desktop (issue #11)

A tester's own numbers from nxtlvlyt/b-line [issue #11](https://github.com/nxtlvlyt/b-line/issues/11) (dzbodula; shared with their OK). We did not repeat them.

- **Host:** 2 x Arc Pro B65 (32 GB each) with a **180 W** power cap per card, in CPU slots at PCIe Gen5 x8 / x8; Ryzen 9 9950X, ASUS ProArt X870E-Creator, **32 GB** DDR5-6000 with a desktop session and browsers running; Ubuntu 26.04.1, kernel 7.0.0-44; runtime 26.44.40734.8 via `get-neo-26.44.sh`, Level Zero loader 1.34.0, icpx 2026.2.0. Built from `main` at `cef0952`; pre-baked int4 model `52ea655`, DFlash2 drafter `cb9d9b2`.
- **Serving:** `serve-2card.sh` defaults (TP2, DFlash2, 16 slots, prompt-read switches, vision on) with the two low-RAM settings, `XEN_PLE_RESIDENT=0` and `XEN_PREFIX_CACHE_GIB=3` (the default 8 GiB of pinned prefix cache pushed about 0.5 GB of the desktop into swap; at 3 GiB there was none and no speed change). Load to serving about 15 s; all 10,240 experts hot; KV pool 3,406,016 tokens.
- **Speed (`xenithium-bench run --suite standard`, 0 failed requests):** 373 tok/s for one user on the benchmark mix (code 358, math 523, prose 263); concurrency: 1 user 354 tok/s each, 4 users 188 each (677 total), 16 users 64.2 each, **931 tok/s total**. About 297 W for both cards. Prompt read about 7,300 to 7,900 tok/s from 2K to 128K tokens (128K first token 16.2 s).
- **Quality:** 34/34.

#### 2 x Arc Pro B60: the first dual-B60 numbers and a recommended profile (issue #4)

A tester's own numbers from nxtlvlyt/b-line [issue #4](https://github.com/nxtlvlyt/b-line/issues/4) (TanWeiXuan (#4); shared with their OK). Their issue text was written with AI assistance (GPT-6.2 Sol); the results below are their own measurements on their hardware. We did not repeat them.

- **Host:** 2 x Arc Pro B60 (24 GB each), TP2, 220 W power cap per card; Ryzen 7 9700X, ASRock X870 Taichi Creator, 60 GiB RAM; Ubuntu 24.04.5, kernel 7.0.0-44, in-tree Xe; runtime 26.44.40734.8, oneAPI 2026.2.0, Level Zero loader 1.34.0.
- **Serving:** B-Line `266eeb8` with a local request-parser patch that advertises and enforces the 65,536-token output limit (later [PR #19](https://github.com/nxtlvlyt/b-line/pull/19)); the published int4 bake `52ea655` (RTN g128 routed experts); the RadixArk DFlash2 drafter `cb9d9b2` (block 8, feature tap 1); one slot, 258,048-token context and KV pool, `int8-v4` KV, vision on, 8 GiB host prefix cache, 1.5 GiB reserve per card, thinking budget 12,288, effort raising off. The first run had `PROMPT_SWITCHES=0`.

Results (`xenithium-bench run --suite standard`, 0 failed requests, all 10,240 experts resident):

| 2 x B60, one stream | Result |
|---|---:|
| Decode, benchmark mix | 332 tok/s |
| Decode, agentic mix | 319 tok/s |
| Quality (greedy) | 34/34 |
| JSON schema | 3/3 |
| Decode-stage mean summed board power | 223 W |

| Prefill target | Actual prompt tokens | Prefill tok/s | TTFT |
|---:|---:|---:|---:|
| 2K | 2,034 | 6,798 | 0.30 s |
| 8K | 7,732 | 6,521 | 1.19 s |
| 32K | 29,962 | 6,368 | 4.70 s |
| 64K | 60,885 | 6,270 | 9.71 s |
| 128K | 123,667 | 6,011 | 20.57 s |

Deep decode: 241 tok/s at 32K, 231 at 109K. The same profile retrieved a planted code from 256,050 fresh prompt tokens in 47.1 s. The kernel log showed zero new Xe faults or resets during the run.

**Follow-up: the prompt-read switches on** (same profile; medians of three cold `xenithium-bench` source-code prompts per depth, zero cache hits). At the 4,096-row chunk the switches improved prefill +19.3 %, +19.1 % and +22.2 % at 8K, 32K and 128K. With the switches on, moving to 8,192 rows changed it by -3.1 %, +0.3 % and +0.9 % and used another 1.75 GiB per card.

| Prompt-read switches | 8K tok/s · TTFT | 32K tok/s · TTFT | 128K tok/s · TTFT |
|---|---:|---:|---:|
| Off, 4,096 rows | 6,504 · 1.21 s | 6,393 · 4.90 s | 6,007 · 20.93 s |
| On, 4,096 rows | 7,757 · 1.02 s | 7,612 · 4.12 s | 7,340 · 17.13 s |
| On, 8,192 rows | 7,519 · 1.03 s | 7,637 · 4.13 s | 7,404 · 16.97 s |

| Prompt-read switches | Peak used, GPU 0 / 1 | Minimum free, GPU 0 / 1 |
|---|---:|---:|
| Off, 4,096 rows | 13.91 / 13.68 GiB | 9.99 / 10.22 GiB |
| On, 4,096 rows | 13.91 / 13.69 GiB | 10.00 / 10.22 GiB |
| On, 8,192 rows | 15.67 / 15.44 GiB | 8.24 / 8.47 GiB |

Every configuration kept 10,240/10,240 experts resident; quality 34/34, vision 1/1, and the passphrase was found at 249,089 / 249,074 / 249,044 actual prompt tokens (table order). Zero failed requests, and no Xe faults or resets in the captured kernel journal.

**Recommended B60 profile** (the tester's default, agreed in the issue): the five prompt-read switches of [6a](#6a-prompt-read-switches-two-cards) - `XEN_PF_OWNER_TP2=1`, `XEN_PF_SEL_OWNER_TP2=1`, `XEN_PF_OWNER_TP2_LANES=2`, `XEN_PF_ROUTE_OWNER_TP2=1`, `XEN_PF_DFLASH_CTX=3` - with 4,096-row chunks (`XEN_PREFILL_CHUNK=4096`), on the serving setup above. 8,192-row chunks buy nothing on 24 GB cards (-3.1 % to +0.9 %) and cost another 1.75 GiB per card.

#### Arc Pro B60 (24 GB preset) and 2 x B70 on an x16 desktop (issue #6)

A tester's own numbers from nxtlvlyt/b-line [issue #6](https://github.com/nxtlvlyt/b-line/issues/6) (jds1-ai; shared with their OK; their labels). Their measurements and report were produced with AI assistance (Claude Code). We did not repeat them.

- **How:** one native build per release on the B60 host (icpx 2026.2.0, NEO 26.44.40734.8 unpacked by `get-neo-26.44.sh`, Level Zero loader 1.34.0 built from source, oneDNN 3.13; nothing installed system-wide, no Docker). Qwen4-35B-A3B int4 with the RadixArk DFlash2 drafter. Ubuntu 24.04, kernel 7.0.0-43, GPU clocks pinned to rp0. Thinking off (proven empty on every reply), greedy, 512-token answers, streamed. Decode is measured client-side as (completion tokens - 1) / (last chunk - first chunk), median of 4 prompts (one code prompt and three essays, so the mix is prose-heavy); two fresh launches per arm, which agree within 0.3%. C=4 is 4 prompts at once.
- **B60 host:** 2 x Arc Pro B60 on a Xeon Platinum 8173M, 92 GiB RAM, each card under its own host bridge, PCIe 3.0 x8. The 24 GB preset as written by the installer: `XEN_CONTEXT=131072 XEN_SLOTS=4 XEN_KV_POOL_TOKENS=262144 XEN_RESERVE=1.6 XEN_VISION=0`. One card: `hot experts` 9060 of 10240 on the first rc2 launch (9180 on the second, 9938 with the drafter off), 9051 of 10240 on rc4. Two cards: 10240 of 10240.
- **x16 desktop, one host:** 2 x Arc Pro B70 on a Threadripper PRO 3945WX, both cards alone in one root complex, PCIe 4.0 x16, 16 slots, 1,048,576-token context, `--reserve` 1.6 on one card and 0.9 on two. The same build tree as the B60 host. This host differs from ours in more than the link width (CPU, one root complex, two launches per arm), so the tester labels it "x16 desktop, one host" and does not credit the higher figure to x16 alone.

**rc2 rows** (`bline-rc2`, checkpoint `52ea655b`, earlier than the pinned `d22d73d8`). Quality: structured-output battery 20/20; `tool_choice: "none"` fails ([#10](https://github.com/nxtlvlyt/b-line/issues/10)); on 2 cards `template_tool_response` fails.

| rc2, decode tok/s | B60 1 card | B60 2 cards | B70 1 card (x16 desktop, one host) | B70 2 cards (x16 desktop, one host) |
|---|---|---|---|---|
| Median of 4 prompts | 177.5 | 256.1 | 259.2 | 327.6 |
| Code prompt / three essays | 248 / 146, 209, 137 | 303 / 219, 293, 197 | 364 / 212, 307, 200 | 461 / 272, 383, 251 |
| Drafter off (one card) | 97.2 | n/a | 143.9 | n/a |
| C=4 aggregate | 291 | 438 | 458 | 619 |
| 32K prompt, first token, cold | 8.97 s | 5.21 s | 5.25 s | 2.70 s |

**rc4 rows** (`bline-rc4`, `b2eb177e`, pinned checkpoint `d22d73d8`, same B60 host and method). Quality: battery 20/20, needle 3/3, codeword recall 8/8; Golden Set 13/13 measured, including `template_tool_response` (`code_canonical` unmeasured, no sandbox on the host); `tool_choice: "none"` passes (#10).

| rc4 (rc2 in brackets), decode tok/s | B60 1 card | B60 2 cards |
|---|---|---|
| Median of 4 prompts | 174.8 (177.5) | 261.5 (256.1) |
| Code prompt / three essays | 238 / 149, 201, 133 | 307 / 216, 307, 209 |
| Drafter off (one card) | 97.4 (97.2) | n/a |
| C=4 aggregate | 297 (291) | 462 (438) |
| 32K prompt, first token, cold | 8.95 s (8.97 s) | 5.19 s (5.21 s) |

- Going from rc2 to rc4 changes both the code and the checkpoint, and the output text differs, so these columns are not a code-only comparison.
- 2-card decode at 32K depth (serve-bench `--long 32768`, a needle task): 221 and 243 tok/s on the two rc4 launches, 223 and 246 on rc2. The launches differ by about 10%, so read it as a range. Prefill is about 6.35K tok/s on both.
- Output identity: one card, drafter on vs off, byte-identical on 4 of 4 prompts on both hosts; the two-card text on the B60 host (separate root complexes) matches the B70 host (one root complex) byte for byte on 4 of 4 prompts.
- **Correction on `template_tool_response` (2 cards, rc2 checkpoint `52ea655b`):** we first read the failure as a greedy near-tie. The tester's logprobs say it was a clear preference. The reply forks at its second token, after "I": `'ll` (starts "I'll look up...", which calls `get_order_status` again) at -0.413 against ` looked` (starts the read-back of the tool result) at -1.788, a lead of 1.375 nats. On `d22d73d8`, two cards read the result back (` looked` -0.219) and `'ll` is not in the top 2. So on two cards the checkpoint decides this case. One-card logprobs on `52ea655b` were not read.
- **Cross-root peer:** the dual-B60 runs used the peer path across root complexes (`mode peer`, `XEN_P2P_MODE` unset): no reset, hang or error over three 2-card launches and their quality runs (rc2 and rc4), on one Xeon Platinum 8173M board. That is one data point, not a claim that cross-root peer is safe in general; for Qwen3.8 the installer keeps the host-staged default across root complexes (`docs/qwen38.md`).

#### 1 x Arc Pro B60: `xenithium-bench` on three builds (issue #6, ufaf0052)

A tester's own numbers from nxtlvlyt/b-line [issue #6](https://github.com/nxtlvlyt/b-line/issues/6) (ufaf0052 (#6); shared with their OK; their label for every row below: **"1× B60, Gen3 x8, DDR3 host, pre-d22d73d8 checkpoint"**). We did not repeat them. Only the `xenithium-bench` rows are listed here: the tester's own streaming-script figures are a different measurement and are not community results.

- **Host:** Xeon E5-2686 v4 (Broadwell, AVX2 only), 60 GiB DDR3-1866 on 2 channels; 1 x Arc Pro B60 24 GB at PCIe Gen3 x8, ReBAR on; Ubuntu 26.04, kernel 7.0.0-42, NEO 26.44.40734.8.
- **Model:** the same files for all three builds: Qwen4-35B-A3B int4 (an earlier download, not the `d22d73d8` checkpoint), DFlash2 drafter.
- **Builds:** A = `326ce187` in Docker (their production config); B = rc2 `fc8cbcf`, native, as `install.sh` set it up with the 24 GB preset; C = rc7.1 (`2c7ca38`, tree `26f7499`), compiled natively (`build.sh --test`: 46 host tests passed). B and C ran with Tier-2 KV spill at the installer's default. Hot experts 9182 of 10240 on A and B, 9172 on C.
- **Bench:** `xenithium-bench run --suite quick --thinking off`, method v1, seed 1, default sampling; one binary (rc2's) for all runs; loopback, no other traffic; clocks and ASPM at defaults (2,400 MHz under load). Two windows, A B B A and A C C A, a fresh launch for every run.

| tok/s unless noted; label: 1× B60, Gen3 x8, DDR3 host, pre-d22d73d8 checkpoint | decode, benchmark mix | agentic mix | C=1 total | C=4 total | C=8 total | prefill 32K | 32K deep-decode, cold TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 326ce187 | 260 | 244 | 206 | 334 | 336 | 3,674 | 8.94 s |
| B1 rc2 | 255 | 244 | 208 | 329 | 328 | 3,668 | 9.72 s |
| B2 rc2 | 254 | 234 | 206 | 338 | 339 | 3,673 | 11.34 s |
| A2 326ce187 | 248 | 237 | 204 | 338 | 332 | 3,672 | 8.94 s |
| A3 326ce187 | 252 | 227 | 206 | 343 | 334 | 3,670 | 8.94 s |
| C1 rc7.1 | 255 | 222 | 204 | 338 | 339 | 3,670 | 10.35 s |
| C2 rc7.1 | 264 | 249 | 196 | 337 | 338 | 3,671 | 9.67 s |
| A4 326ce187 | 261 | 247 | 205 | 343 | 337 | 3,672 | 8.94 s |

Power during decode about 119 W, about 1.7 tok/J.

- **Speed is the same on the three builds:** decode, concurrency and prefill agree within the run-to-run spread (build A alone spans 248 to 261 tok/s between launches). The tester's earlier 261 vs about 310 tok/s comparison came from their own non-streaming script and is withdrawn; `xenithium-bench` shows no gap.
- **One consistent difference, the cold TTFT of the 32K deep-decode step:** A reads 8.94 s on all four launches, B and C read 9.67 to 11.34 s. The plain 32K prefill TTFT in the same runs is the same everywhere (about 8.54 s). The B and C logs show `Tier-2 save of slot N (4096 / 7936 tokens) held the scheduler 1380-2295 ms` with the spill folder on a consumer NVMe drive. The tester has not confirmed the cause with a spill-off run. On our side the Qwen4 launch path did not turn the background spill writer on (only the Qwen3.8 one did); a fix that turns it on is queued.

#### 2 x Arc Pro B70, Qwen3.8-Flash-Next on rc3 and rc7 (issue #16)

A tester's own numbers from nxtlvlyt/b-line [issue #16](https://github.com/nxtlvlyt/b-line/issues/16) (jinsoojinsoo; shared with their OK and credited to the issue). Their report was drafted with an AI agent from their raw bench logs; the measurements are theirs, on their hardware. We did not repeat them. This fills the 2-card Qwen3.8 cell we had not measured.

- **Host:** 2 x Arc Pro B70 (32 GB each), TP2, AMD Threadripper 3970X / TRX40, 121 GiB RAM; Ubuntu 26.04.1, kernel 7.0.0-44 (rc3 run) and 7.0.0-48 (rc7 run); runtime 26.44.40734.8 mounted via `NEO_DIR`, oneAPI 2026.2.0 in a container.
- **Model and serving:** stock [Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) at `4c67bf68`, Inco AI's DFlash 2 drafter at `a22a1744`; the `serve-qwen38.sh` TP2 preset (16 slots, `int8-v4` KV, 524,288-token pool, 262,144 context, prefix cache on). Cold start to healthy about 80 s.

**rc3** (`b72de7c`; `xenithium-bench` standard and long-context scenarios, thinking off, 0 failed requests in 7 runs):

| Metric | Result |
|---|---:|
| One stream, closed loop | 140 tok/s per request (125 total), median TTFT 114 ms |
| Total at 1 / 4 / 8 / 16 clients | 125 / 162 / 215 / 204 tok/s |
| Per user at 8 / 16 clients | 30.8 / 13.8 tok/s |
| Prompt read 8K / 32K (no prefix hit) | 3,956 / 4,131 tok/s |
| Deep decode at 32K / 109K / 250K | 108 / 92.0 / 90.7 tok/s |
| Needle at 80 % depth, 32K / 128K / 250K | found at all three |
| Quality (34 checkable, greedy) / JSON | 34/34 / 3/3 |
| Board power, clocks | 285-431 W, 2,200-2,800 MHz, no throttling |

**rc7** (`2c7ca38`; the `xenithium-bench` concurrency scenario, engine corpus, seed 1, thinking off, `XEN_REQ_LOG=1`; 352 requests, 0 failed):

| Clients | Total tok/s | Median decode tok/s per request | Median TTFT |
|---:|---:|---:|---:|
| 1 | 123.5 | 141.1 | 121 ms |
| 16 | 204.9 | 13.8 | 822 ms |
| 64 | 216.9 | 13.9 | 65.4 s |

The 64-client row is queued load on a 16-slot server, not 64 decoding at once. The drafter averaged 2.57 tokens per speculative step over 8,755 server steps. Total throughput levels off at about 205-217 tok/s from 16 clients up while clocks and power stay well under the cap: on two cards about 15-16 GiB of cold experts per card come from host RAM, and that path, not GPU compute, sets the ceiling. The kernel was 7.0; see [DEVICE_LOST on kernel 7.0](troubleshooting.md#device_lost-after-tens-of-minutes-on-kernel-70) before long soaks on that line.

#### 2 x Arc Pro B70 on an HP Z6 G4: rc2, rc3 and rc4, int8 and int4 (issue #9)

A tester's own numbers from nxtlvlyt/b-line [issue #9](https://github.com/nxtlvlyt/b-line/issues/9) (mtothelee-creator; follow-up run of 9 Dec 2026, shared with their OK and credited to the issue). We did not repeat them.

- **Host:** HP Z6 G4, Xeon Gold 6230R, 192 GB DDR4, 2 x Arc Pro B70 32 GB, TP2, Qwen4-35B-A3B with the DFlash2 drafter, 16 slots, thinking off. The same `xenithium-bench` harness throughout. rc2 and rc3 ran overnight (9 Dec, 3:00-3:20 AM ET), rc4 the next morning (5:30-5:36 AM ET), each with a pass of the tester's own production build (`ff76329`, int8) in the same window. rc4 is `b2eb177` plus minor local patches whose defaults leave the upstream kernel path unchanged.
- **PCIe:** under load (73 samples) the upstream port of each card stayed at 8 GT/s x16, which is Gen3, the CPU's limit. The card-internal endpoints read 2.5 GT/s x1, which is normal for them.

`xenithium-bench concurrency`, total tok/s with all streams together:

| build | 1 stream | 4 streams | 16 streams |
|---|---:|---:|---:|
| production (int8) | 339.6 | 550.2 | 883.3 |
| rc2 (int8) | 335.5 | 560.8 | 868.2 |
| rc3 (int8) | 334.4 | 563.4 | 875.6 |
| rc4 (int8) | 334.7 | 561.7 | 915.6 |
| rc3 + int4 checkpoint | 388.5 | 705.5 | 1,100.4 |

Production and rc4 were measured back to back; rc2 and rc3 are from the overnight window, where production read 333 / 557 / 869.

- rc2, rc3 and rc4 on int8 are within about 2 % of production at 1 and 4 streams. At 16 streams rc4 is about 4 % ahead (915.6 against 883.3); rc2 and rc3 are level with or slightly below production.
- **int4 on rc3 is the clear gain:** +14 % at 1 stream and +25-28 % at 4 and 16 streams. Its KV pool is 3.21M tokens against 1.52M on int8 (about twice), and it gets 17-20 % more tokens per joule at 4 and 16 streams.
- rc4 against production by category (sum of per-stream decode tok/s, 1 / 4 / 16 streams): code 400.0 / 823.5 / 1,358.4 against 391.6 / 818.9 / 1,310.4 (+2 % / +1 % / +4 %); prose 236.1 / 579.1 / 1,163.9 against 238.8 / 571.9 / 1,122.1 (-1 % / +1 % / +4 %).
- The "400 tok/s at 1 user" of the first report in the README's Replications table is the per-stream decode tok/s of the concurrency table, which leaves out the prompt. On that column the int8 builds are at 392-414.

Quality and stability:

- `xenithium-bench quality` (34 questions, greedy): 100 % in all 10 runs, on rc2, rc3 int8, rc3 int4 and rc4.
- Needle at 32k, 128k and 250k tokens: found on rc2, rc3 int8 and rc3 int4.
- 0 failed requests in every bench run. The drafter accepts about 2.3 tokens per speculative step on the mixed concurrency bench, on every build.
- rc4 was warm and ready in 11.8 s and refuses a non-loopback bind without a key (as rc2 introduced). `tool_choice: "none"` ([#10](https://github.com/nxtlvlyt/b-line/issues/10)) was still an empty reply on rc2 and rc3 and is fixed on rc4.
- The one-off 33/34 with the prefix cache on (first report) did not come back in 10 of 10 reruns (5 with the cache off, 5 on and warm), nor in our own card test.

## Known limits

- **One or two cards only.** Four cards are refused at load (the attention kernel is built for 8 query heads per KV
  head on 1 or 2 cards). `--step-rows 64` needs four cards.
- **Plain round-to-nearest 4-bit experts.** No calibrated quantization yet. The 8-bit-experts option (also round to
  nearest) is closer to BF16 ([qwen4-quant.md](qwen4-quant.md#q8-experts-option)); it needs two cards.
- **Long prompts are read one at a time.** A 262K-token prompt holds the prompts behind it for about 39 s (measured
  without the prompt-read switches); a 1M prompt takes about 3 minutes to the first token with them, 5 without.
- **The prompt-read switches cost KV cache** (8,192-row chunks): on 2 cards 12 chats of 262K fit at once instead of 15
  (step 6a).
- **The drafter costs ~1 GiB per card** of KV cache: on 2 cards, 15 chats of 262K fit at once instead of 16.
- **One card needs `XEN_RESERVE` >= 1.6** with vision on (above). One card was tested to 192K-token prompts.
- **Runtime and kernel:** we measured on runtime 26.44 and kernel 7.3.7; two replications ran runtime 26.44 on kernel
  7.0.0-44 ([#1](https://github.com/nxtlvlyt/b-line/issues/1), [#2](https://github.com/nxtlvlyt/b-line/issues/2)). Runtime 26.05 gives wrong results; 26.35 is untested.
- **Vision** was checked with simple images only (a colour; left/right and top/bottom layout).
- **Thinking:** at `high` Qwen4 thinks briefly and sometimes skips thinking on counting tasks. The serve scripts
  set `XEN_EFFORT_RAISE=1` (maps `high` to `xhigh`) and `XEN_THINKING_BUDGET=8192` (a runaway reasoning block is closed
  after 8,192 tokens); set either to 0 for the official behaviour.
- **KV cache in NVFP4** (the format the model was trained with) is not built. `XEN_KV_FP4_QAT=1` applies the FP4 round
  trip to int8-v4 KV, off by default, not measured yet.
- **Tests:** a few bit-exact GPU checks at Qwen4 sizes fail in the `moe` and `gdn` gates while their error-bound
  checks pass; one upstream-size `gdn` test hit a device loss on our cards (serving never did).
- **Not tested by us:** other hosts and CPUs, Arc Pro B60 / B65, the Docker image, more than 16 slots. (Independent testers have replicated on 1x and 2x B60, 1x and 2x B65, Ubuntu 24.04.5, Proxmox VM, and the Docker image; see [README Replications](../README.md#replications).)

## Credit and licence

Xenithium is Niluthon's engine (Apache-2.0); this is our Qwen4 port and patches on it. DFlash2 drafter by RadixArk.
Qwen4 by Qwen.

- **Engine:** Apache-2.0, Copyright 2026 Niluthon. The port's `NOTICE` keeps Niluthon's notices and states what we
  changed; `CHANGES.md` lists the changes.
- **Qwen4-35B-A3B:** by Qwen, Apache-2.0 (its model card). The 4-bit bake is a modified copy: if you share it, keep the
  model's `LICENSE` (the bake copies it) and say that it was quantized.
- **Qwen4-35B-A3B-Dflash2:** by RadixArk, <https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2>. Its repository
  lists Apache-2.0 on its model page as of 8 Dec 2026 (it published none on 4 Dec). We do not re-host its weights or
  config; the cookbook gives the download with a pinned revision. Keep its licence with any copy you share. Details: [drafting.md](drafting.md).
- **DDTree** (the draft-tree idea): Liran Ringel and Yaniv Romano, arXiv:2604.12989; the engine's own implementation,
  credited in `NOTICE`.
- **This cookbook, `scripts/b70/` and `proof/`:** Apache-2.0, Copyright 2026 nxtlvltech (the repository's `LICENSE`).

No weights are shipped in this repository.

**What any copy of the port must keep (Apache-2.0, sections 4 and 6):**
1. `LICENSE`, unchanged.
2. `NOTICE`, with Niluthon's copyright line, the model-licence paragraph and the DDTree attribution, unchanged. Our own
   notes go in a separate, clearly marked part of it.
3. Every copyright, patent, trademark and attribution notice in the source files.
4. A prominent notice in each file we changed, saying that we changed it (section 4(b)).
5. No use of Niluthon's name or the Xenithium name that suggests they made or endorse this port (section 6 grants no
   trademark rights). Call it "our Qwen4 port of Xenithium", not "Xenithium for Qwen4".
