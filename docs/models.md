# The models folder

Xenithium serves a checkpoint from a **folder**, not a single file. The engine reads the model's files
straight out of the directory you point it at — there is no model registry, no import step and nothing to
install. This page describes what that folder must contain, where to keep it, and how to get a model into it.

## Where the models live

The server is told which folder to load with `--model <dir>` (or `XEN_MODEL` in [`server.env`](server-env.md) / a
per-model settings file). The path is taken as written: your shell expands a `~` in the argument,
`scripts/start-server.sh` and the launcher expand a leading `~` in a settings file, and the server itself expands
nothing. Example:

```
./build/xenithium-server --model ~/models/flint-int4 ...
```

By convention people keep their checkpoints under `~/models/`, one folder per checkpoint (and one folder per
drafter). Two settings name the folder, and they are not the same thing:

- **`XEN_MODEL`** — the checkpoint directory the server loads. This is the one the engine reads.
- **`XEN_MODELS_DIR`** — a **launcher-only** setting. The launcher's `m` list scans this folder to list the
  checkpoints you can serve and the DFlash drafter list; the server itself never reads it. Default: the project's
  own `models/` folder. Set it to `~/models` to have the launcher list the checkpoints you downloaded there.

`scripts/download-model.sh` writes into that same folder so a download lands where the launcher looks: `MODELS_DIR`
when you set it, else an exported `XEN_MODELS_DIR`, else `~/models`. The helper reads no settings file, so point it
somewhere else by exporting the variable rather than saving it in `server.env`.

A `~/models/` folder typically looks like this — a checkpoint and its drafter, each its own directory:

```
~/models/
  flint-int4/                 # a checkpoint
    config.json
    tokenizer.json
    chat_template.jinja
    model-00001-of-00001.safetensors
    model.safetensors.index.json
  flint-dflash2/              # a drafter: its own checkpoint folder
    config.json
    tokenizer.json
    ...
  qwen38-27b/
```

## What a checkpoint folder contains

The engine reads these files from the folder you pass to `--model`:

| File | Required | What it is |
| --- | --- | --- |
| `config.json` | **yes** | The model config. Its `model_type` field selects the architecture; for a multimodal checkpoint the architecture fields live under `text_config`. |
| `*.safetensors` | **yes** (at least one) | The weights, in the [safetensors](https://huggingface.co/docs/safetensors) format. A checkpoint is one file or many shards. |
| `tokenizer.json` | **yes** | The tokenizer, in Hugging Face `tokenizers` format (BPE, byte-level or SentencePiece-style). |
| a chat template | **yes** (in practice) | Read in this order of preference: `chat_template.jinja`, then `chat_template.json`, then the `chat_template` field of `tokenizer_config.json`. Without one the server starts but cannot render a chat prompt. |
| `model.safetensors.index.json` | no | The sharding index: which tensor lives in which `.safetensors` file. If present it is cross-checked against the shards; a tensor listed in the wrong file, or listed but in no shard, is a load error. |
| `tokenizer_config.json` | no | Read for the `tokenizer_class`, the `chat_template` and the special tokens (`*_token` fields). |
| `preprocessor_config.json` | no | The image preprocessor (multimodal checkpoints only). |
| `video_preprocessor_config.json` | no | The video preprocessor (multimodal checkpoints only). |

A checkpoint is simply the set of files a Hugging Face model repository ships — you do not convert, quantise or
repackage it. The failure messages name the missing piece with the folder it was looked for in: no `config.json`
gives `<dir>/config.json: cannot open`; a folder with no weights gives `<dir>: no .safetensors files`.

### The architecture is picked from `config.json`

The `model_type` field of `config.json` selects the architecture module. Its value is what the checkpoint ships
with, not the engine's name for the family, so two of the four differ from the architecture's name:

| Architecture | `model_type` in `config.json` |
| --- | --- |
| `qwen38` (Qwen3.8 Flash-Next) | `qwen4_exp` |
| `qwen35` (Qwen3.8-27B) | `qwen3_5` |
| `llama` (Nanbeige4.3-33B) | `llama` |
| `flint` (Recursive Flint) | `flint` |
| `deepseek41` (DeepSeek-V4.1-Flash-1214, [docs/deepseek.md](deepseek.md)) | `deepseek_v41` |

A `model_type` no module serves is refused at load with the value it read:
`<dir>: no architecture module serves model_type '<value>'`. [Supported
models](../README.md#models) names the architecture of every checkpoint Xenithium is tested with, and the
table under [Getting a model](#getting-a-model) the folder name each one's preset expects.

## Getting a model

This repository ships no checkpoints — each one is a third-party download with its own licence, shown on the page
you download it from. [Supported models](../README.md#models) names the Hugging Face repository of every
checkpoint and drafter.

`scripts/download-model.sh` fetches a whole repository into your models folder:

```
scripts/download-model.sh <huggingface-repo> [local-name]
```

It writes to `~/models/<local-name>` (the repo's own name when you omit the second argument); `MODELS_DIR`
overrides the destination folder. It uses `hf` (Hugging Face `huggingface_hub`) when it is on your `PATH`, then
`huggingface-cli`, and falls back to a shallow `git clone`. For a gated repository set `HF_TOKEN` first. For
example, the W4A16 Flash-Next checkpoint under the name the preset expects:

```
scripts/download-model.sh Intel/Qwen3.8-Flash-Next-W4A16-AutoRound qwen38-w4a16
```

Then point the server (or a per-model settings file) at the folder it created:

```
XEN_MODEL=~/models/qwen38-w4a16
```

### The repositories, and the local names the presets use

The local names below are the ones the shipped presets in `models/presets/` and the [Supported
models](../README.md#models) table use, so a download under that name drops straight into a preset.

| Local name | Arch | Hugging Face repository |
| --- | --- | --- |
| `qwen38-w4a16` / `qwen38-w4a16-intel` | `qwen38` | [Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) |
| `qwen38-flash-next-dflash2` (drafter) | `qwen38` | [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) |
| `swift15-w4a16-autoround` | `qwen35` | [ukisai/Swift-1.5-Qwen3.8-27b-W4A16-AutoRound](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b-W4A16-AutoRound) |
| `Qwen3.8-27B-W4A16-AutoRound` | `qwen35` | [dbirks/Qwen3.8-27B-W4A16-AutoRound](https://huggingface.co/dbirks/Qwen3.8-27B-W4A16-AutoRound) |
| `swift15-27b-int4-baked` | `qwen35` | [Launch80/Swift-1.5-Qwen3.8-27B-Uncensored-Int4-baked](https://huggingface.co/Launch80/Swift-1.5-Qwen3.8-27B-Uncensored-Int4-baked) |
| `qwen38-27b-dspine-b16` (drafter) | `qwen35` | [tencent/Qwen3.8-27B-DSpine-b16](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16) |
| `qwen38-27b-dflash2` (drafter) | `qwen35` | [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| `qwen38-27b-dflash2-int4-gptq` (drafter) | `qwen35` | [Launch80/Qwen3.8-27B-DFlash2-Int4-baked-drafter](https://huggingface.co/Launch80/Qwen3.8-27B-DFlash2-Int4-baked-drafter) |
| `nanbeige43-33b-int4` | `llama` | [Nanbeige/Nanbeige4.3-33B-INT4](https://huggingface.co/Nanbeige/Nanbeige4.3-33B-INT4) |
| `flint-int4` | `flint` | [RecursiveSI/flint-int4](https://huggingface.co/RecursiveSI/flint-int4) |
| `nemochonk` *(GPU preview, 2 cards; CPU preview also available)* | `nemochonk` / `nemo` | [`TanWeiXuan/b-line` `nemo-nano-b60-int4-v1`](https://github.com/TanWeiXuan/b-line/releases/tag/nemo-nano-b60-int4-v1) (INT4-g128, the GPU preview's checkpoint) or [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| `deepseek41-flash-1214-iq` | `deepseek41` | our compact quant (not published yet: installed from a local folder; the repository name is a placeholder) + the Engram files of [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214); installed by `scripts/install-ds41.sh`, see [deepseek.md](deepseek.md) |

The **NemoChonk** folder (`~/models/nemochonk`, the `nemochonk` row) is a Mistral-format checkpoint, not a
`config.json` + `tokenizer.json` one: it holds `params.json`, four `consolidated-*.safetensors` shards (~60 GB), the
safetensors index and `tekken.json` (the tokenizer). Two paths read it: the **GPU preview** (`nemochonk` arch, a pair of
Arc Pro B70/B60 cards, build with `-DXENITHIUM_NEMOCHONK=ON`; the checkpoint is the pinned INT4-g128 release
`nemo-nano-b60-int4-v1`, with `scripts/nemochonk/download.py` + `bake_b70.py` — see [nemo-gpu-preview.md](nemo-gpu-preview.md))
and the **CPU preview** (`nemo` arch, `scripts/nemo-cpu.sh --download` — [nemo-cpu-preview.md](nemo-cpu-preview.md)).

A drafter (a `DFlash 2` or `DSpine` block drafter, or the checkpoint's own MTP layer) is a separate checkpoint
folder of its own, named by `XEN_DRAFTER_MODEL` — download it the same way and give the server both folders.

### Community packs

Packs that B-Line users baked and tested on their own cards. They are **community-supported**: the maintainers have
not tested them, and questions go to the pack's own page or issue. Each one keeps the licence of the model it was
made from.

| Local name | Arch | Hugging Face repository | What it is |
| --- | --- | --- | --- |
| `qwen4-35b-a3b-uncensored-w4` | `qwen38` (`qwen4_moe`) | [Crash9830/Qwen4-35B-A3B-Uncensored-B-Line-int4](https://huggingface.co/Crash9830/Qwen4-35B-A3B-Uncensored-B-Line-int4) | [OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) baked with `scripts/b70/bake.sh` (int4 g128, round to nearest). Same layout as the stock Qwen4 pack and a byte-identical engram table, so it drops in by pointing `XEN_MODEL` at it with the stock pack's settings and drafter. Tested on 1x B70 with B-Line v1.5.6. Bake recipe, test method and known limits on the card; [#201](https://github.com/nxtlvlyt/b-line/issues/201). |

## Per-model settings

A checkpoint's own settings (slots, context, drafter, KV cache, …) live in a `<id>.env` file beside it — the
shipped presets in `models/presets/`, your own in `models/`. How the settings files are chosen and edited is in
[server.env](server-env.md), "Per-model settings files".
