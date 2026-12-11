# Qwen4-35B-A3B on Xenithium (unofficial port)

This page covers the Qwen4-35B-A3B support on this branch: how it fits the engine, what changed, the flags, the tests
and the bring-up order. It is part of an unofficial modified copy of Xenithium (see NOTICE and CHANGES.md).

## How the port works

Qwen4-35B-A3B (`model_type qwen4_moe`) uses the same graph as Qwen3.8 Flash-Next (`qwen4_exp`); transformers' Qwen4Moe
classes pass through to Qwen4Exp. So it is served by the existing `qwen38` arch module with a family flag, not a new
arch. All sizes are read from `config.json` at run time.

| Size | Qwen3.8 Flash-Next | Qwen4-35B-A3B |
| --- | --- | --- |
| hidden / layers | 2560 / 48 | 2048 / 40 (30 GDN + 10 QSA) |
| q / kv heads | 24 / 2 (12 per kv head) | 16 / 2 (**8 per kv head**) |
| GDN k / v heads | 16 / 48 | 16 / 32 |
| experts | 512 top-10, inter 640 | 256 top-8, inter 512 |
| hc low rank, PLE row | 320, 160 | 256, 128 |
| context | 262,144 | 1,048,576 native |

## What changed (by area)

**Arch gate.** `arch.cpp`: `family_of()` accepts `qwen4_moe` / `Qwen4Moe*`; `Config::family` is set from it and
`describe()` names it.

**QSA attention, group 8.** `qsa.cpp`: a `G = 8` instance of the attention kernel (one full 8-row DPAS call, no padding
rows) for decode, tree rows and the prefill tile groups, on the int8-K cache-line path. `qsa_heads_built()` says which
head shapes have a kernel: 12 per kv head (Qwen3.8) on 1, 2 or 4 cards; 8 per kv head (Qwen4) on 1 or 2 cards.
`QsaSet::from` refuses anything else at load with a message; Qwen4 on four cards is refused (not built).

**hc norm.** `hc_fused.cpp`: the register norm `norm_reg<…,256>` for hidden 2048, same arithmetic as the generic path.

**Chat format.** `ChatTemplate::qwen4` with a native renderer, `template_qwen4.cpp`: the system effort line, compact
`<think>…</think>`, `<|im_start|>tool` turns, tool results in the order of their calls, `preserve_thinking` (default
true), and the generation prompt `…assistant\n<think>` (plus `</think>` when the effort is off). `open_chat_format()`
picks it from the model folder's `config.json`. The Jinja path also reads `tokenizer-compat/chat_template.jinja` and is
used by default when that file exists.

Effort names clients send are mapped to Qwen4's four efforts by both renderers:

| Sent | Used |
| --- | --- |
| none, false, 0, disabled | off |
| minimal | low |
| medium | high |
| max, ultra | xhigh |

An explicit `enable_thinking=false` (top-level or inside `chat_template_kwargs`; explicit `chat_template_kwargs.enable_thinking` wins) wins over any effort. `--effort-raise 1` renders `high` and an unset effort as
`xhigh`.

**Tokenizer.**
- `tokenizer-compat/tokenizer.json` is loaded when the root has no `tokenizer.json`.
- Qwen4 marks `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>` and `</tool_response>` as special.
  The decoder keeps these six (`is_markup`) when it skips special tokens, so the reasoning / tool parser sees them.
- Prompts are tokenized span by span like the reference encoder (`encoding_qwen4.py`): scaffold segments with control
  tokens, request text as plain text. Text a user types that looks like chat markup stays text.

**Bake.**
- `rtn`, `check-layout` and `synth` take the expert shape and layer count from the source config (`expert_shape()`).
- `selftest-calib` checks the checkpoint's own last layer and expert.
- `assemble --act-bits 16 --natives optional` covers the RTN flow (no `tune`) and copies `tokenizer-compat/`.
- The calibration / prompt tools render with the checkpoint's own format.

**PLE / engram.**
- `XEN_PLE_RESIDENT=1`: `RowReader::make_resident()` copies the whole table into host RAM at load (21.1 GB of int8
  rows); each step then copies rows from RAM instead of reading files. The load is refused below the table + 8 GiB of
  `MemAvailable`.
- The derived PLE layout matches the checkpoint: 160,003,584 rows = 128 × 1,250,028.

**KV.**
- `int8-v4` works unchanged and is the preset.
- `XEN_KV_FP4_QAT=1` (Qwen4 only) applies the QAT NVFP4 round trip to K and V in the prep kernel before the store (one
  E4M3 scale per 16 values, E2M1 codes, ties to even), as the model was trained. Off by default.
- `shared_pool_auto` counts each context at most 262,144 tokens before the experts.

**Images.** With `--vision 1`, image rows use M-RoPE 3-D positions by default for Qwen4 (it was trained that way;
`XEN_QWEN38_MROPE=0` turns it off).

**DFlash 2.** A null `num_target_layers` and causal blocks (RadixArk's Qwen4 DFlash 2 drafter) load; the target layer
ids are still bounds-checked. The drafter, the feature tap and the numbers with it on and off: [drafting.md](drafting.md).

**Scripts and presets.** `start-server.sh` and `make-hot-rank.sh` accept `qwen4_moe`. Presets
`models/presets/qwen4-35b-a3b.env` and `.tp2.env`: TP2, 1M context, int8-v4, no hot set, no CPU MoE, resident PLE,
drafters and vision off, 16 slots on an explicit 1,048,576-token KV pool.

## Flags (new or changed)

| Env / flag | Default | Meaning |
| --- | --- | --- |
| `XEN_MODEL_ENV=qwen4-35b-a3b` | | the presets above (`XEN_MODEL=~/models/qwen4-35b-a3b-w4`) |
| `XEN_PLE_RESIDENT` | off (preset: 1) | the engram table in host RAM |
| `XEN_KV_FP4_QAT` | off | QAT FP4 round trip of K / V before the store (qwen4_moe only) |
| `XEN_KV` | preset `int8-v4` | `bf16` / `int8` / `int8-v4` all work |
| `XEN_VISION` | preset 0 | 1 loads the 333-tensor vision tower |
| `XEN_QWEN38_MROPE` | on for Qwen4 | M-RoPE positions for image rows; 0 = off |
| `XEN_MTP` / `XEN_DRAFTER_MODEL` | preset empty | drafters off by default |
| `--effort-raise` / `XEN_EFFORT_RAISE` | 0 | `high` and an unset effort render as `xhigh` |
| `--default-thinking` / `XEN_DEFAULT_THINKING` | on | `off`: a request with no `enable_thinking` and no effort answers without thinking; `low` / `high` / `xhigh`: a request with no effort thinks at that effort |
| `xenithium-bake assemble --act-bits 16 --natives optional` | 8 / required | the RTN flow |

## Tests

- `qwen4-host`: the official `config.json`; the official BF16 checkpoint's tensors as sparse safetensors headers
  (`validate()` clean, PLE rows, vision tensors, the MTP layer); the RTN bake's layout and the TP2 budget; the PLE layout;
  the NVFP4 reference; the resident PLE table against the pread path; the KV pool auto size.
- `qwen4-segments-host`: Qwen4 requests rendered by the built-in renderer, the checkpoint Jinja and a Jinja with an
  extra system note, compared text and token ids with the reference encoder (golden:
  `tests/data/qwen4/segments_golden_qwen4.json`, generator `gen_segments_golden_qwen4.py`).
- `chat`: Qwen4 render cases from Python jinja2 over the official template (built-in and Jinja byte-equal), parser cases
  and the effort aliases.
- `tokenizer`: token ids equal HF tokenizers on a mixed corpus, plus decode checks with the markup rule.
- GPU gates (`qsa`, `gdn`, `moe`, `ple`, `head`): Qwen4 shapes added.

The tokenizer and segments tests need the model folder: `XENITHIUM_TOKENIZER_MODEL_QWEN4=<folder>` (else
`~/models-qwen4/Qwen4-35B-A3B`); without it they skip.

## Bring-up

**1. Bake on the CPU** (no cards; about an hour, mostly I/O).

```bash
B=build/xenithium-bake; SRC=~/models-qwen4/Qwen4-35B-A3B; OUT=~/models/qwen4-35b-a3b-w4
nice -n 19 $B ple --src $SRC --out $OUT.work/ple                  # BF16 shards -> int8 rows (~21.1 GB)
nice -n 19 $B rtn --src $SRC --out $OUT                           # 40 layers x 256 experts, int4 g128 RTN
nice -n 19 $B assemble --src $SRC --out $OUT --ple $OUT.work/ple --act-bits 16 --natives optional
nice -n 19 $B pack-native --model $OUT --out $OUT/native          # TP2 blobs (else the engine packs at load)
nice -n 19 $B mtp --src $SRC --draft-head 0 --out $OUT/runtime/mtp-int4-vhead   # the MTP drafter (see the presets)
build/xenithium-inspect $OUT --cards 2 --context 1048576 --kv-bytes 1 --kv-v4 1   # validate() + the TP2 budget (int8-v4), no cards
```

**2. Reference check.** Needs a transformers with `qwen4_moe` in its own venv. The truncated first-layers check runs
on the CPU:

```bash
PY=<venv>/bin/python   # torch (CPU), transformers with qwen4_moe, safetensors, tokenizers, numpy
R=tools/qwen4_ref/qwen4_ref.py; T=~/qwen4-ref; mkdir -p $T $T/xen-L4 $T/xen-full
$PY -I $R truncate --src $SRC --out $T/bf16-L4 --layers 4           # 3 GDN + 1 QSA + the PLE block
$PY -I $R truncate --src $OUT --out $T/w4-L4 --layers 4
$PY -I $R tokens --tokenizer $SRC --out $T/tok.bin --chunk 512 --chunks 4
$PY -I $R ref --model $T/bf16-L4 --tokens $T/tok.bin --lp $T/ref-L4.xlp --hidden $T/ref-L4.xmh --layers-out 0,1,3 --layer-out $T/ref-L4.npz
$PY -I $R ref --model $SRC --tokens $T/tok.bin --lp $T/ref-full.xlp --hidden $T/ref-full.xmh   # whole model, slower
```

**3. Two cards.** Pick the two cards by Level Zero index (`ZE_AFFINITY_MASK`), then run the GPU gates, compare with the
reference, and serve:

```bash
export ZE_AFFINITY_MASK=<a>,<b> ZE_FLAT_DEVICE_HIERARCHY=FLAT
build/xenithium-probe devices                                     # must list exactly the 2 cards
ctest --test-dir build -R '^(l0|wire|qsa|gdn|moe|ple|head|kernels)$' --output-on-failure
build/xenithium-probe model --model $T/w4-L4 --ppl $T/tok.bin --rows 1,pf --lp-ref $T/ref-L4.xlp --hidden-out $T/xen-L4
$PY -I $R cmp-hidden $T/ref-L4.xmh $T/xen-L4/tok.xmh
build/xenithium-probe model --model $OUT --ppl $T/tok.bin --rows 1,4,pf --lp-ref $T/ref-full.xlp --hidden-out $T/xen-full
$PY -I $R cmp-hidden $T/ref-full.xmh $T/xen-full/tok.xmh
SERVE_PLAN=1 XEN_MODEL_ENV=qwen4-35b-a3b scripts/start-server.sh   # the memory plan
XEN_MODEL_ENV=qwen4-35b-a3b scripts/start-server.sh                # add XEN_OTHER_SERVER_OK=1 beside another server
```

(`xenithium-probe --hidden-out DIR` writes DIR/tok.xmh and does not create DIR: hence the `mkdir -p`.) Raise
`XEN_KV_POOL_TOKENS` in `qwen4-35b-a3b.tp2.env` to what `SERVE_PLAN` shows fits, or try `auto`.

## Known gaps

1. **KV storage in NVFP4 (`--kv nvfp4-qat`)**: 288 B per head-token (144 B each for K and V, head dim 256) instead of
   404 B (int8 K 260 B + int4 V 144 B), about 1.4x the tokens. Needs the store in prep, the K / V
   loads in the score / attention kernels, `budget()`, the spill record sizes and the option. The reference quantiser
   and its tests are in place.
2. **Faster paths not added yet**: router `topk<16>` / decode `P16` for 256 experts, W4A8 block prefill instances for
   256-wide experts, a GDN ABI instance for hidden 2048, `hc_sum_combine_norm` at 2048 (TP4 only).
3. **Four cards**: needs a 4-head QSA instance or the split by tokens at 8 heads, and kv-head replication for the
   DFlash 2 drafter's 2 kv heads.
4. **Tools still sized for Qwen3.8**: `tools/mtp_ref`, `xenithium-probe`'s default layer lists (pass `--layers`) and
   `head` floors, launcher labels.
5. **AutoRound W4A8 `tune`** on two cards for quality over RTN, and `mtp-tune`.
6. **`--thinking-end-str`** defaults to "...\n</think>\n\n"; with thinking budgets on Qwen4, set it to end with
   "</think>" so the answer does not start with "\n\n".
