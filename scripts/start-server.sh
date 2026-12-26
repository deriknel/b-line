#!/usr/bin/env bash
# Starts xenithium-server (build it first: scripts/build-host.sh xenithium-server).
# Settings come from ./server.env when present (KEY=value lines), else the defaults below; every
# setting is documented in docs/server-env.md. SERVE_ENV=FILE reads FILE instead of ./server.env
# (scripts/launch.sh uses it). Extra arguments are appended to the command line (a later flag
# wins). SERVE_DRY_RUN=1 prints the command instead of running it; SERVE_PLAN=1 prints the load's memory plan.
# Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
set -euo pipefail
cd "$(dirname "$0")/.."
env_file=${SERVE_ENV:-server.env}
if [[ -n "${SERVE_ENV:-}" && ! -f "$env_file" ]]; then
  echo "start-server: SERVE_ENV=$env_file not found" >&2
  exit 1
fi
# the caller's model choice (XEN_MODEL_ENV=... scripts/start-server.sh) wins over the settings file's
caller_model_env=${XEN_MODEL_ENV-$'\x01'}
if [[ -f "$env_file" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$env_file"
  set +a
fi
[[ "$caller_model_env" != $'\x01' ]] && XEN_MODEL_ENV=$caller_model_env
# WSL2 mode (docs/wsl.md) caps only a context / KV pool that you did not set yourself (here: the environment or the
# settings file); a preset's or the default's is capped. Recorded before the per-model files fill in theirs.
wsl_own_context=${XEN_CONTEXT:+1}
wsl_own_pool=${XEN_KV_POOL_TOKENS:+1}
[[ "${XEN_KV_POOL_TOKENS:-}" == auto ]] && wsl_own_pool=""   # auto is no choice of size (serve-1card.sh passes it on)
# Per-model settings (docs/server-env.md, "Per-model settings files"): one checkpoint's settings, under the settings file
# and the caller's environment (a key set there wins), over the defaults below. The shipped files are the presets in
# models/presets/; your own are models/<id>.env (the launcher writes them, git ignores them) and replace the preset of
# the same name, so an update of the project never changes your settings.
# XEN_MODEL_ENV = an id or a path; unset / auto = the file whose XEN_MODEL is this checkpoint; empty = none. A file for
# another checkpoint than XEN_MODEL is not applied (auto lookup instead).
# dir/presets/name.env -> dir/name.env (where your file of that name is); any other path as it is.
user_file() { local d; d=$(dirname "$1"); if [[ "$(basename "$d")" == presets ]]; then printf '%s/%s' "$(dirname "$d")" "$(basename "$1")"; else printf '%s' "$1"; fi; }
# dir/name.env -> itself when it exists, else the preset dir/presets/name.env when that exists, else itself.
settings_file() { local u; u=$(user_file "$1"); local p; p="$(dirname "$u")/presets/$(basename "$u")"; if [[ -f "$u" || ! -f "$p" ]]; then printf '%s' "$u"; else printf '%s' "$p"; fi; }
model_env_model() { env -i HOME="$HOME" bash -c 'source "$1" >/dev/null 2>&1; printf "%s" "${XEN_MODEL/#\~/$HOME}"' _ "$1"; }
same_dir() { [[ -n "$1" && -n "$2" && "$(readlink -f "$1" 2>/dev/null || echo "$1")" == "$(readlink -f "$2" 2>/dev/null || echo "$2")" ]]; }
model_env=${XEN_MODEL_ENV-auto}
model_env_file=""
want_model=${XEN_MODEL:-$HOME/models/qwen38-w4a16}
want_model=${want_model/#\~/$HOME}
if [[ -n "$model_env" && "$model_env" != auto ]]; then
  if [[ "$model_env" == */* || "$model_env" == *.env ]]; then model_env_file=$(settings_file "$model_env"); else model_env_file=$(settings_file "models/$model_env.env"); fi
  if [[ ! -f "$model_env_file" ]]; then
    echo "start-server: XEN_MODEL_ENV=$model_env: $model_env_file not found; no per-model settings" >&2
    model_env_file=""
  elif [[ -n "${XEN_MODEL:-}" ]] && ! same_dir "$want_model" "$(model_env_model "$model_env_file")"; then
    echo "start-server: $model_env_file is for $(model_env_model "$model_env_file"), not XEN_MODEL=$XEN_MODEL; looking up that model's file" >&2
    model_env_file="" model_env=auto
  fi
fi
if [[ "$model_env" == auto ]]; then
  for f in models/*.env models/presets/*.env; do
    [[ -f "$f" ]] || continue
    [[ "$f" =~ \.tp[0-9]+\.env$ ]] && continue  # a setup file (it names no checkpoint)
    [[ "$f" == models/presets/* && -f "models/${f##*/}" ]] && continue  # your file of that name replaces the preset
    grep -q "^XEN_PRESET_EXPLICIT=1" "$f" && continue  # a variant that needs extra files: only by name (XEN_MODEL_ENV=<id>)
    [[ -f "$f" ]] && same_dir "$want_model" "$(model_env_model "$f")" && { model_env_file=$f; break; }
  done
fi
env_pairs() { env -i HOME="$HOME" bash -c 'set -a; source "$1" >/dev/null 2>&1; for k in $(compgen -v XEN_); do printf "%s\t%s\n" "$k" "${!k}"; done' _ "$1"; }
if [[ -n "$model_env_file" ]]; then
  declare -A model_vals=()
  while IFS=$'\t' read -r k v; do [[ -n "$k" ]] && model_vals[$k]=$v; done < <(env_pairs "$model_env_file")
  # Per-setup settings (docs/server-env.md "Per-setup settings files"): <id>.tp<N>.env holds one card count's own
  # settings over the model's file; N = the setup key's value (XEN_Q38_TP, or XEN_TP for the qwen35 runtime's model
  # types) from the environment, the settings file, the model's file, else 2. Your file replaces the preset of the same
  # name, as for the model's file. The setup file never sets the setup key, the checkpoint or its served name.
  setup_model=${XEN_MODEL:-${model_vals[XEN_MODEL]:-}}
  if grep -qE '"model_type": *"(qwen3_5|llama|flint)"' "${setup_model/#\~/$HOME}/config.json" 2>/dev/null; then setup_key=XEN_TP; else setup_key=XEN_Q38_TP; fi
  setup_value=${!setup_key:-${model_vals[$setup_key]:-2}}
  setup_env_file=$(settings_file "${model_env_file%.env}.tp$setup_value.env")
  if [[ -f "$setup_env_file" ]]; then
    while IFS=$'\t' read -r k v; do
      [[ -n "$k" && "$k" != "$setup_key" && "$k" != XEN_MODEL && "$k" != XEN_SERVED_NAME && "$k" != XEN_MODELS_DIR && -z "${!k+x}" ]] && export "$k=$v"
    done < <(env_pairs "$setup_env_file")
    echo "start-server: per-setup settings from $setup_env_file" >&2
  fi
  # every XEN_ key of the model's file that neither the settings file, the environment nor the setup file set
  for k in "${!model_vals[@]}"; do
    [[ -z "${!k+x}" ]] && export "$k=${model_vals[$k]}"
  done
  echo "start-server: per-model settings from $model_env_file" >&2
fi
XEN_MODEL=${XEN_MODEL:-$HOME/models/qwen38-w4a16}
# XEN_UNCOMPRESSED (docs/server-env.md): the engine accepts only these; refuse anything else before anything loads
case "${XEN_UNCOMPRESSED:-}" in
  ""|peer|all|none) ;;
  *) echo "start-server: XEN_UNCOMPRESSED=${XEN_UNCOMPRESSED}: use peer (the default, also when empty), all or none" >&2; exit 1 ;;
esac
# XEN_UNCOMPRESSED=all on Linux < 7.2 ends in UR_RESULT_ERROR_DEVICE_LOST (bodogfoo's measurement on 7.0.0-34, issue #15):
# warn and use the default (peer) instead; XEN_UNCOMPRESSED_ALL_OLD_KERNEL=1 keeps `all` (the engine has the same guard)
if [[ "${XEN_UNCOMPRESSED:-}" == all && "${XEN_UNCOMPRESSED_ALL_OLD_KERNEL:-}" != 1 ]]; then
  _kr=${BLINE_KERNEL:-$(uname -r)}
  if [[ "$_kr" =~ ^([0-9]+)\.([0-9]+) ]] && (( BASH_REMATCH[1] < 7 || (BASH_REMATCH[1] == 7 && BASH_REMATCH[2] < 2) )); then
    echo "start-server: WARNING: XEN_UNCOMPRESSED=all on kernel $_kr (older than 7.2) causes UR_RESULT_ERROR_DEVICE_LOST on these cards; using peer instead. Set XEN_UNCOMPRESSED_ALL_OLD_KERNEL=1 to keep all." >&2
    export XEN_UNCOMPRESSED=peer
  fi
  unset _kr
fi
# PCIe link check (warning only): a x16 card in a x8 or narrower slot, or a card behind the chipset, explains slow
# tensor parallel (docs/qwen38.md "PCIe link check"). Reads sysfs, touches nothing, never stops the start.
# XEN_TOPO_CHECK=0 turns it off.
if [[ "${XEN_TOPO_CHECK:-1}" != 0 ]] && command -v python3 >/dev/null 2>&1 && [[ -f "$(dirname "$0")/b70/check-pcie-topo.py" ]]; then
  timeout 10 python3 -I "$(dirname "$0")/b70/check-pcie-topo.py" --warn-only --no-lspci 2>/dev/null | sed 's/^/start-server: /' >&2 || true
fi
# XEN_P2P_MODE / XEN_SPIN_BACKOFF (docs/transport.md, docs/server-env.md): refuse bad values up front
case "${XEN_P2P_MODE:-}" in
  ""|peer|host|topo) ;;
  *) echo "start-server: XEN_P2P_MODE=${XEN_P2P_MODE}: use peer (the default, also when empty), host or topo" >&2; exit 1 ;;
esac
if [[ -n "${XEN_SPIN_BACKOFF:-}" ]]; then
  _sb="${XEN_SPIN_BACKOFF#"${XEN_SPIN_BACKOFF%%[!0]*}"}"
  if ! [[ "${XEN_SPIN_BACKOFF}" =~ ^[0-9]+$ ]] || (( ${#_sb} > 7 )) || (( ${_sb:-0} > 1000000 )); then
    echo "start-server: XEN_SPIN_BACKOFF=${XEN_SPIN_BACKOFF}: integer GT cycles in 0..1000000" >&2
    exit 1
  fi
  unset _sb
fi
for _k in XEN_P2P_TOPO_RC XEN_HOST_SMALL_MAIL XEN_HOST_PLE_OVERLAP XEN_HOST_FLAG_WAIT XEN_HOST_BATCH_COPY XEN_VERIFY_FETCH XEN_STEP_TIMERS XEN_PLE_MLOCK XEN_QWEN38_PF_FUSED_OWNER XEN_QWEN38_PF_LONG_PARTS XEN_MOE_WIRE_BF16 XEN_DFLASH_WIRE_BF16 XEN_DEC_SKIP_FINAL_RES_SHARE XEN_Q38_DRAFTER_INT4 XEN_HC_PAIR_NORM; do
  case "${!_k:-}" in
    ""|0|1) ;;
    *) echo "start-server: ${_k}=${!_k}: use 0 (the default, also when empty) or 1" >&2; exit 1 ;;
  esac
done
unset _k
case "${XEN_PF_DFLASH_CTX:-}" in
  ""|0|1|2|3) ;;
  *) echo "start-server: XEN_PF_DFLASH_CTX=${XEN_PF_DFLASH_CTX}: use 0..3 (0 or empty = off)" >&2; exit 1 ;;
esac
case "${XEN_PF_LANES_MAX:-}" in
  ""|0|1|2|3|4) ;;
  *) echo "start-server: XEN_PF_LANES_MAX=${XEN_PF_LANES_MAX}: use 0..4 (0 or empty = default)" >&2; exit 1 ;;
esac
if [[ -n "${XEN_PF_COALESCE_MS:-}" ]]; then
  _cm="${XEN_PF_COALESCE_MS#"${XEN_PF_COALESCE_MS%%[!0]*}"}"
  if ! [[ "${XEN_PF_COALESCE_MS}" =~ ^[0-9]+$ ]] || (( ${#_cm} > 4 )) || (( ${_cm:-0} > 2000 )); then
    echo "start-server: XEN_PF_COALESCE_MS=${XEN_PF_COALESCE_MS}: integer ms in 0..2000" >&2
    exit 1
  fi
  unset _cm
fi
if [[ -n "${XEN_PF_COALESCE_MIN:-}" ]]; then
  _cn="${XEN_PF_COALESCE_MIN#"${XEN_PF_COALESCE_MIN%%[!0]*}"}"
  if ! [[ "${XEN_PF_COALESCE_MIN}" =~ ^[0-9]+$ ]] || (( ${#_cn} > 2 )) || (( ${_cn:-0} < 2 )) || (( ${_cn:-0} > 16 )); then
    echo "start-server: XEN_PF_COALESCE_MIN=${XEN_PF_COALESCE_MIN}: integer prompts in 2..16" >&2
    exit 1
  fi
  unset _cn
fi
case "${XEN_PLE_RESIDENT:-}" in
  ""|0|off|1|on) ;;
  *) echo "start-server: XEN_PLE_RESIDENT=${XEN_PLE_RESIDENT}: use 0/off (the default, also when empty) or 1/on" >&2; exit 1 ;;
esac
for _k in XEN_DECODE_WIRE XEN_DECODE_MOE_WIRE; do
  case "${!_k:-}" in
    ""|auto|bf16|fp32) ;;
    *) echo "start-server: ${_k}=${!_k}: use auto (the default, also when empty), bf16 or fp32" >&2; exit 1 ;;
  esac
done
unset _k
if [[ -n "${XEN_DEC_OWNER_MIN_ROWS:-}" ]]; then
  _om="${XEN_DEC_OWNER_MIN_ROWS#"${XEN_DEC_OWNER_MIN_ROWS%%[!0]*}"}"
  if ! [[ "${XEN_DEC_OWNER_MIN_ROWS}" =~ ^[0-9]+$ ]] || (( ${#_om} > 3 )) || (( ${_om:-0} < 4 )) || (( ${_om:-0} > 129 )); then
    echo "start-server: XEN_DEC_OWNER_MIN_ROWS=${XEN_DEC_OWNER_MIN_ROWS}: integer rows in 4..129" >&2
    exit 1
  fi
  unset _om
fi
# The launcher's models folder (the m list scans it); the server itself never reads it (empty = the project's models/).
XEN_MODELS_DIR=${XEN_MODELS_DIR:-}
# issue #9: the engine's bind defaults to loopback (127.0.0.1: this machine only). A non-loopback XEN_HOST needs an
# API key (--api-key-file, via server.env or extra arguments) or XEN_ALLOW_INSECURE_BIND=1, or the server refuses
# to start (tools/server/options.cpp's bind guard); the engine reads XEN_ALLOW_INSECURE_BIND itself, and the flag is
# passed below so the dry run shows it.
XEN_HOST=${XEN_HOST:-127.0.0.1}
XEN_PORT=${XEN_PORT:-8000}
XEN_SERVED_NAME=${XEN_SERVED_NAME:-xenithium}
XEN_SLOTS=${XEN_SLOTS:-4}
# opt-in, qwen38 on one or two cards: 17 to 32 slots (the server reads it from its environment; empty = off)
XEN_SLOTS_WIDE=${XEN_SLOTS_WIDE:-}
export XEN_SLOTS_WIDE
XEN_CONTEXT=${XEN_CONTEXT:-262144}
XEN_MAX_OUTPUT_TOKENS=${XEN_MAX_OUTPUT_TOKENS:-0}
XEN_KV_POOL_TOKENS=${XEN_KV_POOL_TOKENS:-auto}
XEN_KV=${XEN_KV:-int8}
XEN_KV_SPLIT=${XEN_KV_SPLIT:-heads}
XEN_HOT=${XEN_HOT:-}
XEN_HOT_RANK=${XEN_HOT_RANK-auto}
XEN_MOE_CPU=${XEN_MOE_CPU:-off}
XEN_MOE_CPU_THREADS=${XEN_MOE_CPU_THREADS:-8}
XEN_MOE_CPU_CORES=${XEN_MOE_CPU_CORES:-}
XEN_MOE_CPU_PCT=${XEN_MOE_CPU_PCT:-70}
XEN_MOE_CPU_MIN_ROWS=${XEN_MOE_CPU_MIN_ROWS:-1}
XEN_MOE_CPU_MIN_COLD=${XEN_MOE_CPU_MIN_COLD:-2}
XEN_MOE_CPU_TIMEOUT_MS=${XEN_MOE_CPU_TIMEOUT_MS:-500}
XEN_RESERVE=${XEN_RESERVE:-0.25}
XEN_GRAPHS=${XEN_GRAPHS:-1}
XEN_PREFILL_CHUNK=${XEN_PREFILL_CHUNK:-0}
XEN_PREFILL_STALL_MS=${XEN_PREFILL_STALL_MS:-100}
XEN_PREFILL_PART_MS=${XEN_PREFILL_PART_MS:--1}
XEN_PREFILL_MERGE=${XEN_PREFILL_MERGE:-16}
XEN_PREFILL_MOE=${XEN_PREFILL_MOE:-auto}
XEN_PREFILL_DENSE=${XEN_PREFILL_DENSE:-w8a8-row}
XEN_DECODE_MOE=${XEN_DECODE_MOE:-w4a16}
XEN_GDN_W4=${XEN_GDN_W4:-int8}
XEN_PREFILL_COLD_STAGE=${XEN_PREFILL_COLD_STAGE:-128}
XEN_PREFILL_FETCH=${XEN_PREFILL_FETCH:-0}
XEN_PREFILL_GRAPHS=${XEN_PREFILL_GRAPHS:-0}
XEN_KV_LEND=${XEN_KV_LEND:-on}
XEN_KV_LEND_KEEP=${XEN_KV_LEND_KEEP:-32768}
XEN_KV_LEND_PARK_S=${XEN_KV_LEND_PARK_S:-3600}
XEN_KV_LEND_PRESSURE=${XEN_KV_LEND_PRESSURE:-kv}
XEN_KV_LEND_GRACE_S=${XEN_KV_LEND_GRACE_S:-60}
XEN_EXPERT_EXCHANGE=${XEN_EXPERT_EXCHANGE:-on}
XEN_SAMPLE_THREADS=${XEN_SAMPLE_THREADS:-4}
# the sampling of requests that send no value of their own (empty = the checkpoint's generation_config.json)
XEN_TEMPERATURE=${XEN_TEMPERATURE:-}
XEN_TOP_P=${XEN_TOP_P:-}
XEN_TOP_K=${XEN_TOP_K:-}
XEN_MIN_P=${XEN_MIN_P:-}
XEN_PRESENCE_PENALTY=${XEN_PRESENCE_PENALTY:-}
XEN_REPETITION_PENALTY=${XEN_REPETITION_PENALTY:-}
XEN_MTP=${XEN_MTP:-}
# qwen38: the n-gram table's files from another folder (a copy on an SSD); empty = the model's
XEN_PLE_DIR=${XEN_PLE_DIR:-}
XEN_DRAFTER=${XEN_DRAFTER:-1}
XEN_DRAFTER_MODEL=${XEN_DRAFTER_MODEL:-}
XEN_LORA_ADAPTER=${XEN_LORA_ADAPTER:-}
XEN_DRAFT_VOCAB=${XEN_DRAFT_VOCAB:-98304}
XEN_DRAFTER_DEFER=${XEN_DRAFTER_DEFER:-64}
XEN_DRAFTER_CUT=${XEN_DRAFTER_CUT:-0.02}
XEN_DRAFTER_ADAPTIVE_CUT=${XEN_DRAFTER_ADAPTIVE_CUT:-0}
XEN_HY41_SPARSE_VERIFY_REUSE=${XEN_HY41_SPARSE_VERIFY_REUSE:-0}
XEN_DRAFTER_TREE=${XEN_DRAFTER_TREE:-7}
XEN_DRAFTER_TREE_SEQS=${XEN_DRAFTER_TREE_SEQS:-2}
XEN_DRAFTER_TREE_NOISE=${XEN_DRAFTER_TREE_NOISE:-auto}
# 0 = the model's default (qwen35 32; qwen38 16, 64 on four cards; 128 opt-in on qwen38 TP4)
XEN_STEP_ROWS=${XEN_STEP_ROWS:-0}
XEN_SEG_ROWS=${XEN_SEG_ROWS:-16}
XEN_DRAFT_DEPTHS=${XEN_DRAFT_DEPTHS:-}
XEN_DRAFTER_WIDE=${XEN_DRAFTER_WIDE:-7}
XEN_DRAFTER_TREE_WIDE=${XEN_DRAFTER_TREE_WIDE:-15}
XEN_DRAFTER_MTP_FROM=${XEN_DRAFTER_MTP_FROM:-9}
XEN_DRAFTER_INT4=${XEN_DRAFTER_INT4:-1}
XEN_WIRE=${XEN_WIRE:-bf16}
XEN_PREFILL_WIRE=${XEN_PREFILL_WIRE:-auto}
XEN_YARN_TIERS=${XEN_YARN_TIERS:-on}
XEN_TP=${XEN_TP:-2}
XEN_CARD=${XEN_CARD:-0}
XEN_Q38_TP=${XEN_Q38_TP:-2}
XEN_Q38_CARD=${XEN_Q38_CARD:-0}
# run as an Arc Pro B65 / B60 / B50 on the B70s (off | b65 | b60 | b50): its launch shapes and VRAM (docs/server-env.md)
XEN_EMU_CARD=${XEN_EMU_CARD:-off}
# the kernels' launch shapes of another card's Xe cores on these cards' memory (auto | b70 | b65 | b60 | b50; auto = from
# the card or the emulated card; docs/server-env.md)
XEN_LAUNCH_PROFILE=${XEN_LAUNCH_PROFILE:-auto}
# each arch keeps its own TP pair: qwen35 (model_type qwen3_5), llama (Nanbeige4.3, model_type llama) and flint (Recursive
# Flint INT4, model_type flint): the qwen35 runtime, XEN_TP / XEN_CARD; qwen38 XEN_Q38_TP / XEN_Q38_CARD
if grep -qE '"model_type": *"(qwen3_5|llama|flint)"' "${XEN_MODEL/#\~/$HOME}/config.json" 2>/dev/null; then tp=$XEN_TP card=$XEN_CARD
else tp=$XEN_Q38_TP card=$XEN_Q38_CARD; fi
XEN_W4_ITEMS=${XEN_W4_ITEMS:-1024}
XEN_ATTN_SELECT=${XEN_ATTN_SELECT:-0}
XEN_PREFILL_SELECT=${XEN_PREFILL_SELECT:-0}
XEN_SELECT_HEADS=${XEN_SELECT_HEADS:-auto}
XEN_DECODE_ATTN=${XEN_DECODE_ATTN:-auto}
XEN_DECODE_W4=${XEN_DECODE_W4:-exact}
XEN_PREFILL_ATTN=${XEN_PREFILL_ATTN:-auto}
XEN_PREFILL_W4=${XEN_PREFILL_W4:-a8}
XEN_PREFILL_GEMM=${XEN_PREFILL_GEMM:-onednn}
XEN_PREFILL_GEMM_ROWS=${XEN_PREFILL_GEMM_ROWS:-1024}
XEN_ATTN_TAIL=${XEN_ATTN_TAIL:-2}
XEN_PREFILL_SHORT=${XEN_PREFILL_SHORT:-32}
XEN_PREFILL_A8_BODY=${XEN_PREFILL_A8_BODY:-auto}
XEN_LM_HEAD=${XEN_LM_HEAD:-auto}
XEN_LM_HEAD_TILES=${XEN_LM_HEAD_TILES:-32}
XEN_DRAFT_HEAD=${XEN_DRAFT_HEAD:-auto}
XEN_PREFILL_A8_KEEP=${XEN_PREFILL_A8_KEEP:-}
XEN_PREFIX_CACHE=${XEN_PREFIX_CACHE:-1}
XEN_PREFIX_CACHE_GIB=${XEN_PREFIX_CACHE_GIB:-8}
XEN_PREFIX_MARK_MIN=${XEN_PREFIX_MARK_MIN:-1024}
XEN_PREFIX_LIVE=${XEN_PREFIX_LIVE:-0}
XEN_PC_MARK_LAST=${XEN_PC_MARK_LAST:-1}
XEN_PC_SLOT_RESERVE=${XEN_PC_SLOT_RESERVE:-1}
XEN_ADAPTIVE_DEPTH=${XEN_ADAPTIVE_DEPTH:-1}
XEN_UNEQUAL_SEGMENTS=${XEN_UNEQUAL_SEGMENTS:-1}
XEN_LOOKUP=${XEN_LOOKUP:-4}
XEN_CONF_ROWS=${XEN_CONF_ROWS:-1}
XEN_MTP_DEPTH=${XEN_MTP_DEPTH:-3}
XEN_WARMUP=${XEN_WARMUP:-1}
XEN_RELEASE_WEIGHT_PAGE_CACHE=${XEN_RELEASE_WEIGHT_PAGE_CACHE:-0}
XEN_MAX_QUEUE=${XEN_MAX_QUEUE:-0}
XEN_MAX_BODY_BYTES=${XEN_MAX_BODY_BYTES:-67108864}
if [[ "$XEN_MAX_BODY_BYTES" == "-1" ]]; then
  echo "start-server: WARNING: XEN_MAX_BODY_BYTES=-1 turns the request body cap OFF." >&2
  echo "start-server: WARNING: the server will buffer request bodies of any size. Unauthenticated /v1/ bodies are" >&2
  echo "start-server: WARNING: refused once the request head is parsed, but an authenticated client can still fill" >&2
  echo "start-server: WARNING: memory with them. Set a cap in bytes, or run behind a reverse proxy that caps it." >&2
fi
XEN_QUEUE_POLICY=${XEN_QUEUE_POLICY:-fifo}
XEN_QUEUE_AGING=${XEN_QUEUE_AGING:-10}
XEN_QUEUE_TIMEOUT=${XEN_QUEUE_TIMEOUT:-0}
XEN_IDLE_TIMEOUT=${XEN_IDLE_TIMEOUT:-300}
XEN_SSE_KEEPALIVE_MS=${XEN_SSE_KEEPALIVE_MS:-5000}
XEN_LOG_INTERVAL=${XEN_LOG_INTERVAL:-10}
XEN_STUB=${XEN_STUB:-0}
XEN_REPORT_LAUNCH=${XEN_REPORT_LAUNCH:-0}
XEN_CHAT_TEMPLATE=${XEN_CHAT_TEMPLATE:-auto}
XEN_VISION=${XEN_VISION:-0}
XEN_VISION_MAX_PIXELS=${XEN_VISION_MAX_PIXELS:-1048576}
XEN_VISION_IMAGES=${XEN_VISION_IMAGES:-16}
XEN_MEDIA_URLS=${XEN_MEDIA_URLS:-1}
XEN_MEDIA_DOMAINS=${XEN_MEDIA_DOMAINS:-}
XEN_MEDIA_TIMEOUT=${XEN_MEDIA_TIMEOUT:-30}
XEN_VISION_FFMPEG=${XEN_VISION_FFMPEG-ffmpeg}
XEN_VIDEO_MAX_PIXELS=${XEN_VIDEO_MAX_PIXELS:-25165824}
XEN_VIDEO_FPS=${XEN_VIDEO_FPS:-2}

# WSL2 mode (docs/wsl.md; a Reddit r/IntelArc user's WSL2 report): Windows' Linux VM reaches the card through /dev/dxg,
# with no xe driver. There an allocation past the card's memory does not fail: Windows backs it with shared system memory,
# and the 1M-token KV pool of the Qwen4 preset ran at 20-44 tok/s instead of 270+. So in WSL2 mode a context or KV pool
# that you did not set yourself is capped at XEN_WSL_CONTEXT_CAP tokens (131072; off = no cap). The engine does the rest
# itself (xenithium-server --wsl: the free-VRAM estimate that sizes the hot experts, the idle keep-alive).
# XEN_WSL = auto (the default, also when empty) | on (1) | off (0). BLINE_WSL_ROOT is for the tests only (a fake tree).
wsl_detect() {
  local r=${BLINE_WSL_ROOT:-}
  [[ -e "$r/dev/dxg" ]] || return 1
  grep -qiE 'microsoft|wsl' "$r/proc/version" 2>/dev/null && return 0
  [[ ! -e "$r/sys/module/xe" ]]
}
case "${XEN_WSL:-auto}" in
  1|on) wsl=1 ;;
  0|off) wsl=0 ;;
  auto) wsl=0; wsl_detect && wsl=1 ;;
  *) echo "start-server: XEN_WSL=${XEN_WSL}: use auto (the default, also when empty), on (1) or off (0)" >&2; exit 1 ;;
esac
if [[ $wsl == 1 ]]; then
  export XEN_WSL=1
  wsl_cap=${XEN_WSL_CONTEXT_CAP:-131072}
  if [[ "$wsl_cap" != off && "$wsl_cap" != 0 ]]; then
    if ! [[ "$wsl_cap" =~ ^[0-9]{4,8}$ ]] || (( wsl_cap < 4096 )); then
      echo "start-server: XEN_WSL_CONTEXT_CAP=${wsl_cap}: a token count of at least 4096, or off" >&2
      exit 1
    fi
    if [[ -z "$wsl_own_context" && "$XEN_CONTEXT" =~ ^[0-9]+$ ]] && (( XEN_CONTEXT > wsl_cap )); then
      echo "start-server: WSL2 mode: context $XEN_CONTEXT -> $wsl_cap tokens (XEN_WSL_CONTEXT_CAP; set XEN_CONTEXT yourself to go past it, docs/wsl.md)" >&2
      XEN_CONTEXT=$wsl_cap
    fi
    if [[ -z "$wsl_own_pool" ]] && { [[ "$XEN_KV_POOL_TOKENS" == auto ]] || { [[ "$XEN_KV_POOL_TOKENS" =~ ^[0-9]+$ ]] && (( XEN_KV_POOL_TOKENS > wsl_cap )); }; }; then
      echo "start-server: WSL2 mode: KV pool $XEN_KV_POOL_TOKENS -> $wsl_cap tokens (a pool past the card's memory spills into Windows' shared memory: 20-44 tok/s instead of 270+; docs/wsl.md)" >&2
      XEN_KV_POOL_TOKENS=$wsl_cap
    fi
  fi
  [[ -n "$wsl_own_context" && "$XEN_CONTEXT" =~ ^[0-9]+$ ]] && (( XEN_CONTEXT > 131072 )) &&
    echo "start-server: WSL2 mode: your XEN_CONTEXT=$XEN_CONTEXT is kept; past 131072 tokens watch the speed (a KV pool past the card's memory goes to shared memory, docs/wsl.md)" >&2
  wsl_ka=${XEN_WSL_KEEPALIVE_S:-30}
  echo "start-server: WSL2 mode on: hot experts sized from the card's total memory, idle keep-alive $([[ "$wsl_ka" == 0 ]] && echo off || echo "every $wsl_ka s") (docs/wsl.md)" >&2
elif [[ "${XEN_WSL:-auto}" != auto ]]; then
  export XEN_WSL=0
fi

cmd=(./build/xenithium-server --model "$XEN_MODEL" --host "$XEN_HOST" --port "$XEN_PORT" --served-model-name "$XEN_SERVED_NAME"
     --slots "$XEN_SLOTS" --context "$XEN_CONTEXT" --kv-pool-tokens "$XEN_KV_POOL_TOKENS" --kv "$XEN_KV" --kv-split "$XEN_KV_SPLIT" --reserve "$XEN_RESERVE" --graphs "$XEN_GRAPHS"
     --prefill-chunk "$XEN_PREFILL_CHUNK" --prefill-stall-ms "$XEN_PREFILL_STALL_MS" --prefill-part-ms "$XEN_PREFILL_PART_MS" --prefill-merge "$XEN_PREFILL_MERGE" --prefill-moe "$XEN_PREFILL_MOE" --prefill-dense "$XEN_PREFILL_DENSE" --decode-moe "$XEN_DECODE_MOE" --gdn-w4 "$XEN_GDN_W4" --prefill-cold-stage "$XEN_PREFILL_COLD_STAGE" --prefill-fetch "$XEN_PREFILL_FETCH" --prefill-graphs "$XEN_PREFILL_GRAPHS" --sample-threads "$XEN_SAMPLE_THREADS" --warmup "$XEN_WARMUP" --release-weight-page-cache "$XEN_RELEASE_WEIGHT_PAGE_CACHE" --max-queue "$XEN_MAX_QUEUE" --max-body-bytes "$XEN_MAX_BODY_BYTES" --queue-policy "$XEN_QUEUE_POLICY"
     --queue-aging "$XEN_QUEUE_AGING" --queue-timeout "$XEN_QUEUE_TIMEOUT" --idle-timeout "$XEN_IDLE_TIMEOUT" --sse-keepalive-ms "$XEN_SSE_KEEPALIVE_MS"
     --log-interval "$XEN_LOG_INTERVAL" --drafter "$XEN_DRAFTER" --draft-vocab "$XEN_DRAFT_VOCAB" --drafter-defer "$XEN_DRAFTER_DEFER" --drafter-cut "$XEN_DRAFTER_CUT" --drafter-adaptive-cut "$XEN_DRAFTER_ADAPTIVE_CUT" --drafter-sparse-reuse "$XEN_HY41_SPARSE_VERIFY_REUSE" --drafter-tree "$XEN_DRAFTER_TREE" --drafter-tree-seqs "$XEN_DRAFTER_TREE_SEQS" --drafter-tree-noise "$XEN_DRAFTER_TREE_NOISE" --step-rows "$XEN_STEP_ROWS" --seg-rows "$XEN_SEG_ROWS" --drafter-wide "$XEN_DRAFTER_WIDE" --drafter-tree-wide "$XEN_DRAFTER_TREE_WIDE" --drafter-mtp-from "$XEN_DRAFTER_MTP_FROM" --drafter-int4 "$XEN_DRAFTER_INT4" --wire "$XEN_WIRE" --prefill-wire "$XEN_PREFILL_WIRE" --yarn-tiers "$XEN_YARN_TIERS" --tp "$tp" --card "$card" --emu-card "$XEN_EMU_CARD" --launch-profile "$XEN_LAUNCH_PROFILE" --w4-items "$XEN_W4_ITEMS" --attn-select "$XEN_ATTN_SELECT" --prefill-select "$XEN_PREFILL_SELECT" --decode-attn "$XEN_DECODE_ATTN" --decode-w4 "$XEN_DECODE_W4"
     --prefill-attn "$XEN_PREFILL_ATTN" --prefill-w4 "$XEN_PREFILL_W4" --prefill-gemm "$XEN_PREFILL_GEMM" --attn-tail "$XEN_ATTN_TAIL" --prefill-short "$XEN_PREFILL_SHORT" --prefill-a8-body "$XEN_PREFILL_A8_BODY" --lm-head "$XEN_LM_HEAD" --lm-head-tiles "$XEN_LM_HEAD_TILES" --draft-head "$XEN_DRAFT_HEAD"
     --prefill-gemm-rows "$XEN_PREFILL_GEMM_ROWS" --kv-lend "$XEN_KV_LEND" --kv-lend-keep "$XEN_KV_LEND_KEEP" --kv-lend-park-s "$XEN_KV_LEND_PARK_S" --kv-lend-pressure "$XEN_KV_LEND_PRESSURE" --kv-lend-grace-s "$XEN_KV_LEND_GRACE_S" --expert-exchange "$XEN_EXPERT_EXCHANGE" --prefix-cache "$XEN_PREFIX_CACHE" --prefix-cache-gib "$XEN_PREFIX_CACHE_GIB" --prefix-mark-min "$XEN_PREFIX_MARK_MIN" --prefix-live "$XEN_PREFIX_LIVE" --pc-mark-last "$XEN_PC_MARK_LAST" --pc-slot-reserve "$XEN_PC_SLOT_RESERVE"
     --adaptive-depth "$XEN_ADAPTIVE_DEPTH" --unequal-segments "$XEN_UNEQUAL_SEGMENTS" --lookup "$XEN_LOOKUP" --conf-rows "$XEN_CONF_ROWS" --mtp-depth "$XEN_MTP_DEPTH" --chat-template "${XEN_CHAT_TEMPLATE/#\~/$HOME}"
     --vision "$XEN_VISION" --vision-max-pixels "$XEN_VISION_MAX_PIXELS" --vision-images "$XEN_VISION_IMAGES"
     --media-urls "$XEN_MEDIA_URLS" --media-timeout "$XEN_MEDIA_TIMEOUT"
     --vision-ffmpeg "${XEN_VISION_FFMPEG/#\~/$HOME}" --video-max-pixels "$XEN_VIDEO_MAX_PIXELS" --video-fps "$XEN_VIDEO_FPS")
[[ -n "$XEN_MEDIA_DOMAINS" ]] && cmd+=(--media-domains "$XEN_MEDIA_DOMAINS")
# WSL2 mode, decided above (the engine reads XEN_WSL too; the flag shows it in a dry run)
[[ $wsl == 1 ]] && cmd+=(--wsl on)
[[ $wsl == 0 && "${XEN_WSL:-auto}" == 0 ]] && cmd+=(--wsl off)
[[ -n "$XEN_TEMPERATURE" ]] && cmd+=(--temperature "$XEN_TEMPERATURE")
[[ -n "$XEN_TOP_P" ]] && cmd+=(--top-p "$XEN_TOP_P")
[[ -n "$XEN_TOP_K" ]] && cmd+=(--top-k "$XEN_TOP_K")
[[ -n "$XEN_MIN_P" ]] && cmd+=(--min-p "$XEN_MIN_P")
[[ -n "$XEN_PRESENCE_PENALTY" ]] && cmd+=(--presence-penalty "$XEN_PRESENCE_PENALTY")
[[ -n "$XEN_REPETITION_PENALTY" ]] && cmd+=(--repetition-penalty "$XEN_REPETITION_PENALTY")
[[ -n "$XEN_DRAFTER_MODEL" ]] && cmd+=(--drafter-model "${XEN_DRAFTER_MODEL/#\~/$HOME}")
[[ -n "$XEN_LORA_ADAPTER" ]] && cmd+=(--lora "${XEN_LORA_ADAPTER/#\~/$HOME}")
[[ -n "$XEN_DRAFT_DEPTHS" ]] && cmd+=(--draft-depths "$XEN_DRAFT_DEPTHS")
cmd+=(--select-heads "$XEN_SELECT_HEADS")
[[ -n "$XEN_PREFILL_A8_KEEP" ]] && cmd+=(--prefill-a8-keep "$XEN_PREFILL_A8_KEEP")
[[ -n "$XEN_HOT" ]] && cmd+=(--hot "$XEN_HOT")
# MoE hot-expert ranking (qwen38): the server records it while serving and saves it every 60 s of
# decoding and at exit; the next start places the hot set from it. auto = the model's own folder in .cache/experts/ of
# this repo (nothing has to exist: the first run creates it).
moe=0
grep -qE '"model_type": *"(qwen4_exp|qwen4_moe)"' "${XEN_MODEL/#\~/$HOME}/config.json" 2>/dev/null && moe=1
expert_dir=$PWD/.cache/experts/$(basename "${XEN_MODEL%/}")
if [[ "$XEN_HOT_RANK" == auto ]]; then
  XEN_HOT_RANK=""
  if [[ "$moe" == 1 ]]; then
    XEN_HOT_RANK=$expert_dir/hot-rank.xrc
  fi
fi
XEN_HOT_RANK=${XEN_HOT_RANK/#\~/$HOME}
[[ -n "$XEN_HOT_RANK" ]] && cmd+=(--hot-rank "$XEN_HOT_RANK")
[[ -n "$XEN_MTP" ]] && cmd+=(--mtp "$XEN_MTP")
[[ -n "$XEN_PLE_DIR" ]] && cmd+=(--ple-dir "${XEN_PLE_DIR/#\~/$HOME}")
# the decode MoE's CPU path for cold experts (qwen38; off by default)
cmd+=(--moe-cpu "$XEN_MOE_CPU" --moe-cpu-threads "$XEN_MOE_CPU_THREADS" --moe-cpu-pct "$XEN_MOE_CPU_PCT" --moe-cpu-min-rows "$XEN_MOE_CPU_MIN_ROWS"
      --moe-cpu-min-cold "$XEN_MOE_CPU_MIN_COLD"
      --moe-cpu-timeout-ms "$XEN_MOE_CPU_TIMEOUT_MS")
[[ -n "$XEN_MOE_CPU_CORES" ]] && cmd+=(--moe-cpu-cores "$XEN_MOE_CPU_CORES")
[[ "$XEN_STUB" == 1 ]] && cmd+=(--stub)
[[ "$XEN_REPORT_LAUNCH" == 1 ]] && cmd+=(--report-launch)
[[ "$XEN_MAX_OUTPUT_TOKENS" != 0 ]] && cmd+=(--max-output-tokens "$XEN_MAX_OUTPUT_TOKENS")
# issue #9: the bind guard's escape hatch, passed through (the engine reads the same env; "0" and empty leave it
# off, as every XEN_ switch). A non-loopback bind then starts without an API key only when this is set.
if [[ -n "${XEN_ALLOW_INSECURE_BIND:-}" && "${XEN_ALLOW_INSECURE_BIND}" != "0" ]]; then cmd+=(--allow-insecure-bind); fi
cmd+=("$@")

# DeepSeek-V4.1-Flash-1214 (XEN_ENGINE=ds41, models/presets/deepseek41-flash-1214-iq.env): its engine is a separate process that scripts/start-ds41.sh starts
# before this server; the server then reaches it over loopback (XEN_DS41_ENGINE). Nothing of this runs for any other model.
ds41=0
if [[ "${XEN_ENGINE:-}" == ds41 ]]; then
  ds41=1
  # shellcheck source=start-ds41.sh
  source "$(dirname "$0")/start-ds41.sh"
  ds41_prepare
fi
if [[ "${SERVE_DRY_RUN:-0}" == 1 ]]; then
  [[ $ds41 == 1 ]] && { echo "# engine process, started first:"; ds41_print; echo "# then the server:"; }
  printf '%q ' "${cmd[@]}"
  echo
  exit 0
fi
[[ -x build/xenithium-server ]] || { echo "start-server: build/xenithium-server missing; run scripts/build-host.sh xenithium-server" >&2; exit 1; }
# SERVE_PLAN=1: the load's memory plan as JSON (VRAM per card, pinned host RAM, KV tokens, hot experts); no GPU, no
# model load, so it runs beside a live server (the launcher's estimate)
if [[ "${SERVE_PLAN:-0}" == 1 ]]; then exec "${cmd[@]}" --plan; fi
# a running server holds both cards, unless both it and this one are TP1 on different cards (one model per card)
# XEN_OTHER_SERVER_OK=1 skips this check for a second server on other cards than the running one's (its own
# ZE_AFFINITY_MASK, e.g. a side model on two spare cards beside another server); the port check below still holds.
while [[ "${XEN_OTHER_SERVER_OK:-0}" != 1 ]] && read -r pid args; do
  [[ -z "$pid" ]] && continue
  if [[ "$tp" == 1 && " $args " == *" --tp 1 "* && " $args " != *" --card $card "* ]]; then continue; fi
  echo "start-server: a xenithium-server is already running (pid $pid)$([[ "$tp" == 1 ]] && echo " on card $card or both cards")" >&2
  exit 1
done < <(pgrep -a -x xenithium-serve || true)
if (exec 3<>"/dev/tcp/127.0.0.1/$XEN_PORT") 2>/dev/null; then
  echo "start-server: port $XEN_PORT is in use" >&2
  exit 1
fi
# other containers that can reach the cards (privileged, a /dev/dri device, a device rule for the cards, an Intel CDI
# device, a bind mount of /dev or /dev/dri: scripts/container-check.sh) hold them; this project's own
# (label org.xenithium, docker/Dockerfile) share the host's process table, so a server in one was caught by the check
# above. Containers that map no card (CPU-only services) are fine. XEN_OTHER_CONTAINERS_OK=1 skips the check.
# shellcheck disable=SC1091
source scripts/container-check.sh
others=$(xen_gpu_containers)
if [[ "$XEN_STUB" != 1 && -n "$others" ]]; then
  echo "start-server: containers that can reach the cards are running ($others); stop them first, or set XEN_OTHER_CONTAINERS_OK=1 if they do not use the cards" >&2
  exit 1
fi
# Raise memlock limit where permitted so XEN_PLE_RESIDENT=1 can mlock the resident PLE table in RAM.
ulimit -l unlimited 2>/dev/null || ulimit -l "$(ulimit -Hl)" 2>/dev/null || true
[[ $ds41 == 1 ]] && ds41_start
exec "${cmd[@]}"
