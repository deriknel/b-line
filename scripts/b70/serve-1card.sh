#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech
#
# serve-1card.sh - Qwen4-35B-A3B on ONE Arc Pro B70 (TP1) with the DFlash2 drafter. The settings our 1-card numbers
# were measured with (see the results tables in docs/b70-cookbook.md). Runs in the foreground: use a second terminal for requests.
#
# Usage (from the port's repo root):
#   CARD=0 MODEL=$HOME/models/qwen4-35b-a3b-w4 DRAFTER=$HOME/models-src/Qwen4-35B-A3B-Dflash2 \
#     scripts/b70/serve-1card.sh [extra server flags]
#   CARD       the Level Zero device index (check with xenithium-probe devices, docs/b70-cookbook.md step 6)  default 0
#   PORT / HOST and XEN_* overrides as in serve-2card.sh
#   MODEL may be the 8-bit-experts bake ($HOME/models/qwen4-35b-a3b-w8): served on one card at about 152 tok/s for one user
#   (see below).
#   PRESET     another one-card preset of models/presets/ (4-bit only), e.g. qwen4-35b-a3b-24gb or qwen4-35b-a3b-24gb-vision
#              for ONE 24 GB card (Arc Pro B60; docs/install.md "One 24 GB card"). Its XEN_SLOTS / XEN_VISION /
#              XEN_KV_POOL_TOKENS / XEN_RESERVE are then this script's defaults (your environment still wins).
#
# XEN_RESERVE=1.6 is REQUIRED on one card with vision on. With the default 0.25 GiB the auto KV pool, the experts and
# all graphs left 0.04 GiB free, and the first 64K-token prompt crashed the server (UR_RESULT_ERROR_OUT_OF_RESOURCES).
# With 1.6 GiB kept free: same speed, stable through the whole bench and three 192K prompts. (Or XEN_VISION=0.)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CARD=${CARD:-0}
MODEL=$(realpath -m "${MODEL:-$HOME/models/qwen4-35b-a3b-w4}")
DRAFTER=$(realpath -m "${DRAFTER:?DRAFTER = the downloaded RadixArk/Qwen4-35B-A3B-Dflash2 folder}")
[ -x build/xenithium-server ] || { echo "run from the port's repo root after build.sh" >&2; exit 1; }
[ -f "$MODEL/config.json" ] || { echo "no baked model at $MODEL (bake.sh, or set MODEL)" >&2; exit 1; }
[ -f "$DRAFTER/config.json" ] || { echo "no drafter at $DRAFTER" >&2; exit 1; }
# The 8-bit-experts bake (bake.sh BITS=8, docs/qwen4-quant.md "Q8 experts option") is served on one card too: its experts
# (30.1 GiB) do not all fit a 31.3 GiB card, so the engine keeps about 4,600 of the 10,240 on the card and reads the rest
# from host RAM over PCIe. Measured on one B70 (10 Dec 2026): 152 tok/s for 1 user, 186 tok/s together for 4 users
# (171 for 16). Two cards are faster (364); the int4 bake on one card is faster still (334). XEN_W8_ONE_CARD=1 is what lets
# the engine do it; it is set here for a w8r1 model. The 8-bit preset (qwen4-35b-a3b-w8) is taken as serve-2card.sh does.
ENV_ID=qwen4-35b-a3b
VISION_DEFAULT=1
if grep -Eq '"xenithium_expert_format": *"w8r1"' "$MODEL/config.json"; then
  ENV_ID=qwen4-35b-a3b-w8
  VISION_DEFAULT=0   # as the -w8 preset and the measured one-card run (XEN_VISION=1 turns it on; less KV room then)
  export XEN_W8_ONE_CARD=1
  echo "serve-1card: 8-bit on one card: about 152 tok/s for one user on a B70 (4-bit: 334); 2 cards: 364" >&2
fi
if [ -n "${PRESET:-}" ]; then
  [ "$ENV_ID" = qwen4-35b-a3b ] || { echo "serve-1card: PRESET=$PRESET budgets the 4-bit model; $MODEL is the 8-bit bake" >&2; exit 1; }
  case $PRESET in *[!a-z0-9.-]*|"") echo "serve-1card: PRESET=$PRESET: a preset name from models/presets/ (no path)" >&2; exit 1 ;; esac
  ENV_ID=$PRESET
fi
[ -f "models/presets/$ENV_ID.env" ] || { echo "serve-1card: no models/presets/$ENV_ID.env in this checkout" >&2; exit 1; }
# a value of the chosen preset (empty when it sets none): with PRESET, the defaults below yield to the preset's own
preset_value() { [ -n "${PRESET:-}" ] || return 0; env -i HOME="$HOME" bash -c 'set -a; source "$1" >/dev/null 2>&1; printf "%s" "${!2-}"' _ "models/presets/$ENV_ID.env" "$1"; }
P_SLOTS=$(preset_value XEN_SLOTS) P_VISION=$(preset_value XEN_VISION) P_POOL=$(preset_value XEN_KV_POOL_TOKENS) P_RESERVE=$(preset_value XEN_RESERVE)

# shellcheck disable=SC1091
source scripts/oneapi-env.sh
# shellcheck disable=SC1091
source "$HERE/env-neo.sh"
export LD_LIBRARY_PATH=$PWD/build:$LD_LIBRARY_PATH

{ grep -v '^XEN_MODEL=' "models/presets/$ENV_ID.env"; printf 'XEN_MODEL=%q\n' "$MODEL"; } > "models/$ENV_ID.env"

export ZE_AFFINITY_MASK=$CARD ZE_FLAT_DEVICE_HIERARCHY=FLAT XEN_Q38_TP=1
export XEN_MODEL_ENV=$ENV_ID XEN_HOST=${HOST:-127.0.0.1} XEN_PORT=${PORT:-8000}
export XEN_KV=${XEN_KV:-int8-v4} XEN_VISION=${XEN_VISION:-${P_VISION:-$VISION_DEFAULT}} XEN_KV_POOL_TOKENS=${XEN_KV_POOL_TOKENS:-${P_POOL:-auto}} XEN_SLOTS=${XEN_SLOTS:-${P_SLOTS:-16}}
export XEN_DRAFTER_MODEL=$DRAFTER XEN_DRAFTER_CUT=${XEN_DRAFTER_CUT:-0} XEN_QWEN38_MROPE=${XEN_QWEN38_MROPE:-1}
export XEN_EFFORT_RAISE=${XEN_EFFORT_RAISE:-1}   # high and unset effort think at xhigh (0 = the official template)
export XEN_THINKING_BUDGET=${XEN_THINKING_BUDGET:-8192}   # close a runaway reasoning block after 8,192 tokens (0 = off); a request's own thinking_token_budget wins
export XEN_RESERVE=${XEN_RESERVE:-${P_RESERVE:-1.6}}
# there is no 1-card preset file; these two come from the 2-card one
export XEN_PREFILL_CHUNK=${XEN_PREFILL_CHUNK:-4096} XEN_SAMPLE_THREADS=${XEN_SAMPLE_THREADS:-8}
# Panther Lake iGPU build (build.sh XEN_SYCL_DEVICE=ptl-h, Arc B390): use whole-chunk prompt calls
# split into layer parts targeting 60 ms while other requests decode.
if grep -qx 'XENITHIUM_SYCL_DEVICE:STRING=ptl-h' build/CMakeCache.txt 2>/dev/null; then
  export XEN_QWEN38_PF_LONG_PARTS=${XEN_QWEN38_PF_LONG_PARTS:-1} XEN_PREFILL_PART_MS=${XEN_PREFILL_PART_MS:-60}
fi

# Raise memlock limit where permitted so XEN_PLE_RESIDENT=1 can mlock the 21 GB PLE table in RAM.
ulimit -l unlimited 2>/dev/null || ulimit -l "$(ulimit -Hl)" 2>/dev/null || true

# Tier-2 KV spill (--kv-spill-dir among the flags, or XEN_KV_SPILL_DIR): a save to disk goes through the background writer,
# so a long parked session being written does not hold every running request (a synchronous save held the scheduler
# 1.4-2.3 s per 4,096-token slot on a consumer NVMe, issue #6). These are our production values since 10 Dec 2026 (mean
# hold per save 930 -> 170 ms, docs/server-env.md). The engine's own default is still the synchronous save:
# XEN_SPILL_ASYNC=0 goes back to it. The 2 GiB staging is pinned host RAM; when it is full a save waits, it never grows.
_spill_on=0
[ -z "${XEN_KV_SPILL_DIR:-}" ] || _spill_on=1
for _a in "$@"; do case $_a in --kv-spill-dir|--kv-spill-dir=*) _spill_on=1 ;; esac; done
if [ "$_spill_on" = 1 ]; then
  export XEN_SPILL_BATCH=${XEN_SPILL_BATCH:-1} XEN_SPILL_ASYNC=${XEN_SPILL_ASYNC:-1} XEN_SPILL_STAGE_MIB=${XEN_SPILL_STAGE_MIB:-2048}
fi
unset _spill_on _a

# same extra flags as our 1-card run (--decode-wire only changes anything with two cards)
exec scripts/start-server.sh --drafter-feat-tap 1 --step-rows 32 --decode-wire bf16 "$@"
