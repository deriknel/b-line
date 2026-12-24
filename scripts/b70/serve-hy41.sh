#!/usr/bin/env bash
# Launch B-Line server for Tencent Hy4.1-flash (1x / 2x / 3x / 4x Intel Arc Pro B70 / B60).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export SYCL_UR_USE_LEVEL_ZERO_V2="${SYCL_UR_USE_LEVEL_ZERO_V2:-1}"
if [ -n "${CARDS:-}" ]; then
  export ZE_AFFINITY_MASK="$CARDS"
  IFS=, read -ra _CARDS <<<"$CARDS"
  TP="${XEN_TP:-${#_CARDS[@]}}"
elif [ -n "${CARD:-}" ]; then
  export ZE_AFFINITY_MASK="$CARD"
  TP="${XEN_TP:-1}"
else
  TP="${XEN_TP:-4}"
fi
MODEL_PATH="${MODEL:-${XEN_MODEL:-$HOME/models/hy41-flash/INT4-Main}}"
ARGS=(
  --model "$MODEL_PATH"
  --tp "$TP"
  --kv "${XEN_KV:-int4}"
  --context "${XEN_CONTEXT:-262144}"
  --slots "${XEN_SLOTS:-8}"
  --graphs "${XEN_GRAPHS:-1}"
  --host "${HOST:-127.0.0.1}"
  --port "${PORT:-8080}"
)
[ -z "${SERVED_NAME:-}" ] || ARGS+=(--served-name "$SERVED_NAME")
[ -z "${XEN_HY41_ENGRAM_DIR:-}" ] || ARGS+=(--engram-tables "$XEN_HY41_ENGRAM_DIR")
[ -z "${DRAFTER:-}" ] || ARGS+=(--drafter-model "$DRAFTER")
exec "$ROOT/build/bline-server" "${ARGS[@]}" "$@"
