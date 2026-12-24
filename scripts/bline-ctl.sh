#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#
# bline-ctl.sh - start, stop and watch the servers install.sh set up.
#
#   scripts/bline-ctl.sh start            start the supervisor: it starts every copy (and the router) and restarts any
#                                         that dies. Safe to run twice.
#   scripts/bline-ctl.sh stop             stop the supervisor, the router and all copies
#   scripts/bline-ctl.sh stop --restore-clocks   the same, then put the card minimum clocks (and the PCIe power policy) back to
#                                         the values install.sh saved (clocks.saved, aspm.saved); needs root (sudo), once
#   scripts/bline-ctl.sh restore-clocks   only that last part, without stopping anything
#   scripts/bline-ctl.sh restart
#   scripts/bline-ctl.sh sleep [NAME]     unload a copy (or all copies) to free GPU VRAM; supervisor keeps it asleep
#   scripts/bline-ctl.sh wake [NAME]      reload a sleeping copy (or all copies) on demand
#   scripts/bline-ctl.sh status [--watch] what runs, and whether each answers /health; --watch redraws it every
#                                         ${BLINE_WATCH_INTERVAL:-2} s (BLINE_WATCH_COUNT=N stops after N refreshes)
#   scripts/bline-ctl.sh ui               print the web dashboard URL and key file path (never prints the key)
#   scripts/bline-ctl.sh logs [NAME]      follow a log (NAME: copy1, copy2, ..., router, ui, supervisor; default all)
#   scripts/bline-ctl.sh launch ARGS...   the interactive launcher against this B-Line home (passes --root and
#                                         --bline-home, then ARGS: --check, --render WxH, ...; --dry-run prints
#                                         the command it would run and exits, even without a build)
#   scripts/bline-ctl.sh models ARGS...   the model picker: models list | models info ID |
#                                         models install ID [--tier auto|SUBFOLDER] [--with ADDONS] [--dry-run] |
#                                         models set-engram-dir DIR | models get-engram-dir;
#                                         works even before install.sh has written a layout
#   scripts/bline-ctl.sh agent ARGS...    opt-in agent workspace allow-list: agent status | enable DIR... |
#                                         allow DIR... | revoke DIR... | disable (OFF by default)
#   scripts/bline-ctl.sh doctor [--live|--json]  read-only host & server diagnostics (driver, cards, VRAM, ports,
#                                         key file, /health, common fixes); works with or without a layout
#   scripts/bline-ctl.sh connect [TOOL]     wire a coding tool to this B-Line: connect list | codex | opencode |
#                                         continue | cline | aider | openwebui, with --dry-run (default), --write or
#                                         --check; prints the snippet and launch command, and never prints or writes
#                                         the raw API key; works with or without a layout (docs/connect.md)
#   scripts/bline-ctl.sh unit             print a systemd --user unit that runs the supervisor (optional; see docs/install.md)
#   scripts/bline-ctl.sh update [options] the transactional day-2 upgrade (bline-update.py: --check, --dry-run, --yes,
#                                         --from-tarball, --tarball-sha256=HEX, --build-from-source, --no-restart, ...)
#   scripts/bline-ctl.sh check-settings   warn about saved settings that conflict with this version (docs/install.md)
#   scripts/bline-ctl.sh reset-settings   back up and reset copies.env and the preset-backed model settings
#   scripts/bline-ctl.sh supervise        the supervisor loop itself (start runs this in the background)
#
# start and status also run a non-fatal saved-settings check (check-settings --quiet-ok: silent when there is
# nothing to warn about; it never changes the exit status and never blocks). The update/settings commands work
# without a layout: the repository is then the folder this script lives in.
#
# It reads $BLINE_HOME/layout (default ~/.local/share/bline/layout), written by install.sh. Pid files, logs and KV spill
# folders are under $BLINE_HOME too. Everything it starts is yours: no root, no system service.
# Every process it starts carries BLINE_TAG=<BLINE_HOME>:<name> in its environment; a pid file is only acted on when the
# process has that tag (a pid file left from before a reboot can name an unrelated process).
# The copies read $BLINE_HOME/copies.env (empty at first; XEN_* lines there override the cookbook settings for every
# copy) instead of the repo's server.env.
set -euo pipefail
BLINE_HOME=$(realpath -m "${BLINE_HOME:-$HOME/.local/share/bline}")
LAYOUT=$BLINE_HOME/layout
RUN=$BLINE_HOME/run
LOGS=$BLINE_HOME/logs
if [ "$(id -u)" = 0 ] && [ "${BLINE_ALLOW_ROOT:-0}" != 1 ]; then echo "bline-ctl: run it as the user that installed B-Line, not as root" >&2; exit 2; fi
cmd=${1:-status}
# stop works from the pid files alone (also after the layout is gone); models, agent, doctor and the update/settings
# commands work without a layout too (the repo is then this script's folder); connect does as well; everything else needs the layout
USAGE="usage: bline-ctl.sh start|stop [--restore-clocks]|restore-clocks|restart|sleep [NAME]|wake [NAME]|status [--watch]|ui|logs [NAME]|models|agent|doctor [--live|--json]|connect [TOOL] [--dry-run|--write|--check]|launch [--dry-run] [ARGS...]|unit|update|check-settings|reset-settings|supervise"
case $cmd in
  -h|--help|help) echo "$USAGE"; exit 0 ;;
  start|restart|sleep|wake|status|ui|logs|launch|unit|supervise)
    [ -f "$LAYOUT" ] || { echo "bline-ctl: no $LAYOUT: run scripts/install.sh first" >&2; exit 1; } ;;
  stop|restore-clocks|models|agent|doctor|connect|update|check-settings|reset-settings) ;;
  *) echo "$USAGE" >&2; exit 2 ;;
esac

# layout: key=value lines (repo, scripts, model_kind, model, drafter, served_name, keyfile, neo_dir, ze_loader,
# xen_oneapi, xen_dnnl_root, host, copy_host, port, spill_gib, share_host, p2p_mode, slots, ple_resident, smallcard: 12 or 16 for --small-cards, ui_port, no_ui, idle_unload_s, wake_timeout, lazy_start)
# and "copy NAME CARDS PORT [RENDER_NODES]" / "router PORT" lines
# The values below are only fallbacks: the layout's lines win, so to change the listen address edit host= (and, with one
# copy, copy_host=) in the layout, not this script (docs/install.md "Reach the API from another computer").
REPO= SCRIPTS= MODEL_KIND_L=qwen4 MODEL= DRAFTER= SERVED_NAME_L= KEYFILE= NEO_DIR_L= ZE_LOADER_L= ONEAPI_L= DNNL_L=
HOST_L=127.0.0.1 COPY_HOST= PORT_L= UI_PORT= NO_UI_L=0 SPILL_GIB= SHARE_L=0 P2P_MODE_L= SLOTS_L= PLE_RES_L= SMALL_L=
IDLE_UNLOAD_L= WAKE_TIMEOUT_L= LAZY_START_L=0
COPIES=()
ROUTER_PORT=
while IFS= read -r line; do
  case $line in
    repo=*) REPO=${line#repo=} ;; scripts=*) SCRIPTS=${line#scripts=} ;; model_kind=*) MODEL_KIND_L=${line#model_kind=} ;;
    model=*) MODEL=${line#model=} ;; drafter=*) DRAFTER=${line#drafter=} ;; served_name=*) SERVED_NAME_L=${line#served_name=} ;;
    keyfile=*) KEYFILE=${line#keyfile=} ;; neo_dir=*) NEO_DIR_L=${line#neo_dir=} ;;
    ze_loader=*) ZE_LOADER_L=${line#ze_loader=} ;; host=*) HOST_L=${line#host=} ;; copy_host=*) COPY_HOST=${line#copy_host=} ;;
    xen_oneapi=*) ONEAPI_L=${line#xen_oneapi=} ;; xen_dnnl_root=*) DNNL_L=${line#xen_dnnl_root=} ;;
    port=*) PORT_L=${line#port=} ;; spill_gib=*) SPILL_GIB=${line#spill_gib=} ;; share_host=*) SHARE_L=${line#share_host=} ;;
    p2p_mode=*) P2P_MODE_L=${line#p2p_mode=} ;; slots=*) SLOTS_L=${line#slots=} ;; ple_resident=*) PLE_RES_L=${line#ple_resident=} ;; smallcard=*) SMALL_L=${line#smallcard=} ;;
    ui_port=*) UI_PORT=${line#ui_port=} ;; no_ui=*) NO_UI_L=${line#no_ui=} ;;
    idle_unload_s=*) IDLE_UNLOAD_L=${line#idle_unload_s=} ;; wake_timeout=*) WAKE_TIMEOUT_L=${line#wake_timeout=} ;;
    lazy_start=*) LAZY_START_L=${line#lazy_start=} ;;
    "copy "*) COPIES+=("${line#copy }") ;;
    "router "*) ROUTER_PORT=${line#router } ;;
  esac
done < <(cat "$LAYOUT" 2>/dev/null)
IDLE_UNLOAD_EFF=${BLINE_IDLE_UNLOAD_S:-$IDLE_UNLOAD_L}
WAKE_TIMEOUT_EFF=${BLINE_WAKE_TIMEOUT:-$WAKE_TIMEOUT_L}
LAZY_START_EFF=${BLINE_LAZY_START:-$LAZY_START_L}
[ -n "$SCRIPTS" ] || SCRIPTS=$REPO/scripts
# no layout (models, update, check-settings, reset-settings, stop): the repo is the one this script lives in (BASH_SOURCE, symlink-resolved)
[ -n "$REPO" ] || REPO=$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]}")")")
if [ "$cmd" = models ]; then shift; exec python3 -I "$REPO/scripts/bline-models.py" "$@"; fi
if [ "$cmd" = doctor ]; then shift; exec python3 -I "$REPO/scripts/bline-doctor.py" --bline-home "$BLINE_HOME" --repo "$REPO" "$@"; fi
# connect: the coding-tool wiring command (scripts/bline-connect.py); no layout needed, it falls back to clean defaults
if [ "$cmd" = connect ]; then shift; exec python3 -I "$REPO/scripts/bline-connect.py" --bline-home "$BLINE_HOME" "$@"; fi
if [ "$cmd" = agent ]; then
  shift
  agent_args=(--bline-home "$BLINE_HOME")
  if [ -n "$KEYFILE" ]; then
    agent_args+=(--key-file "$KEYFILE")
  fi
  exec python3 -I "$REPO/scripts/bline_agent_lib.py" "${agent_args[@]}" "$@"
fi
# launch: the interactive launcher against this B-Line home (the layout above is required, like start and status)
if [ "$cmd" = launch ]; then
  shift
  if [ "${1:-}" = --dry-run ]; then
    shift
    printf '%q ' "$REPO/build/xenithium-launch" --root "$REPO" --bline-home "$BLINE_HOME" "$@"
    printf '\n'
    exit 0
  fi
  if [ ! -x "$REPO/build/xenithium-launch" ]; then
    echo "bline-ctl: $REPO/build/xenithium-launch is missing or not executable; run scripts/build-host.sh xenithium-launch" >&2
    exit 1
  fi
  exec "$REPO/build/xenithium-launch" --root "$REPO" --bline-home "$BLINE_HOME" "$@"
fi
# behind a router or single-port UI front door the copies listen on 127.0.0.1 only; a bare single copy listens on the host you chose
if [ -z "$COPY_HOST" ]; then
  if [ -n "$ROUTER_PORT" ] || { [ -n "$UI_PORT" ] && [ "$UI_PORT" = "$PORT_L" ]; }; then COPY_HOST=127.0.0.1
  else COPY_HOST=$HOST_L; fi
fi
reach() { case $1 in 0.0.0.0|localhost|"") echo 127.0.0.1 ;; *) echo "$1" ;; esac; }
# The card clocks install.sh raised (optional step, needs root) are NOT put back by a plain stop: restart and the systemd
# unit stop and start again, and a restart must not slow the card down. They are put back by `stop --restore-clocks`,
# `restore-clocks` and `install.sh --uninstall`. Same rules as the installer: only sysfs min_freq files and plain numbers.
SYSFS=${BLINE_SYSFS:-/sys}
clocks_pending() { [ -s "$BLINE_HOME/clocks.saved" ] || [ -s "$BLINE_HOME/aspm.saved" ]; }
restore_clocks() {
  clocks_pending || { echo "bline-ctl: no saved card clocks (clocks.saved / aspm.saved): nothing to restore"; return 0; }
  local f v bad=0 left=() ok=0 pol
  while read -r f v; do
    if [[ $f == "$SYSFS"/* && ${f#"$SYSFS"} =~ ^/[A-Za-z0-9_./:-]+/min_freq$ && $f != *..* && $v =~ ^[0-9]+$ ]]; then
      if printf '%s\n' "$v" | sudo tee "$f" >/dev/null 2>&1; then echo "bline-ctl: restored $f to $v"; ok=$((ok + 1))
      else echo "bline-ctl: could not write $f (needs root): run: echo $v | sudo tee $f" >&2; left+=("$f $v"); bad=1; fi
    else echo "bline-ctl: skipped a bad line in clocks.saved" >&2; fi
  done < <(cat "$BLINE_HOME/clocks.saved" 2>/dev/null)
  pol=$(cat "$BLINE_HOME/aspm.saved" 2>/dev/null || true)
  if [[ $pol =~ ^[a-z]+$ ]]; then
    if printf '%s\n' "$pol" | sudo tee "$SYSFS/module/pcie_aspm/parameters/policy" >/dev/null 2>&1; then echo "bline-ctl: restored the PCIe power policy to $pol"; rm -f "$BLINE_HOME/aspm.saved"
    else echo "bline-ctl: could not set the PCIe power policy (needs root): run: echo $pol | sudo tee $SYSFS/module/pcie_aspm/parameters/policy" >&2; bad=1; fi
  fi
  if [ $bad = 0 ]; then rm -f "$BLINE_HOME/clocks.saved"; elif ((${#left[@]})); then printf '%s\n' "${left[@]}" > "$BLINE_HOME/clocks.saved"; fi
  return $bad
}
if [ "$cmd" = restore-clocks ]; then restore_clocks; exit $?; fi
if [ "$cmd" = stop ] && [ ! -d "$RUN" ]; then
  echo "bline-ctl: nothing runs"
  if [ "${2:-}" = --restore-clocks ]; then restore_clocks; exit $?; fi
  clocks_pending && echo "bline-ctl: the card minimum clocks are still raised (saved values in $BLINE_HOME/clocks.saved): scripts/bline-ctl.sh restore-clocks puts them back (sudo)"
  exit 0
fi
mkdir -p "$RUN" "$LOGS"; chmod 700 "$BLINE_HOME"

env_tag() {  # env_tag PID : prints the process's BLINE_TAG (empty when it has none or is gone)
  local l; while IFS= read -r -d '' l; do case $l in BLINE_TAG=*) printf '%s' "${l#BLINE_TAG=}"; return 0 ;; esac; done 2>/dev/null < "/proc/$1/environ"
  return 0
}
tagged() {  # tagged PIDFILE NAME : the pid in the file is alive and is ours
  local p; p=$(cat "$1" 2>/dev/null) || return 1; [[ $p =~ ^[0-9]+$ ]] || return 1
  [ "$(env_tag "$p")" = "$BLINE_HOME:$2" ]
}
alive() { tagged "$RUN/$1.pid" "$1"; }
sleeping() { [ -f "$RUN/$1.sleep" ]; }
health() { curl -fsS -m 3 -o /dev/null "http://$2:$1/health" 2>/dev/null; }
others_ours() {  # 0 when every running xenithium-server was started from this BLINE_HOME
  local p
  while read -r p; do
    [ -n "$p" ] || continue
    [[ $(env_tag "$p") == "$BLINE_HOME:"* ]] || { echo "$p"; return 1; }
  done < <(pgrep -x xenithium-serve 2>/dev/null || true)
}
log() { echo "$(date '+%F %T') $*" >> "$LOGS/supervisor.log"; }
holders() {  # holders NODES : "PID COMM" of each process (not ours) that has one of the render nodes NODES (comma list) open
  local n args=() f p
  IFS=, read -ra n <<<"$1"
  for f in "${n[@]}"; do [ -n "$f" ] && [ "$f" != - ] && args+=(${args[0]+-o} -lname "$(printf '%s' "$f" | sed 's/[][*?\\]/\\&/g')"); done
  [ "${#args[@]}" -gt 0 ] || return 0
  { find /proc/[0-9]*/fd -maxdepth 1 \( "${args[@]}" \) 2>/dev/null || true; } | while IFS= read -r f; do p=${f#/proc/}; echo "${p%%/*}"; done | sort -un |
    while read -r p; do
      [[ $(env_tag "$p") == "$BLINE_HOME:"* ]] && continue
      printf '%s %s\n' "$p" "$(cat "/proc/$p/comm" 2>/dev/null || echo '?')"
    done
}

start_copy() {  # NAME CARDS PORT [RENDER_NODES]
  local name=$1 cards=$2 port=$3 nodes=${4:--} spill=$BLINE_HOME/spill/$1 script env=() foreign held
  if [ "$MODEL_KIND_L" = qwen38 ]; then
    script=$SCRIPTS/b70/serve-qwen38.sh
    env+=("CARDS=$cards")
    [ -z "$P2P_MODE_L" ] || env+=("XEN_P2P_MODE=$P2P_MODE_L")
    [ -z "$SLOTS_L" ] || env+=("XEN_SLOTS=$SLOTS_L")
    [ -z "$PLE_RES_L" ] || env+=("XEN_PLE_RESIDENT=$PLE_RES_L")
    [ -z "$SERVED_NAME_L" ] || env+=("SERVED_NAME=$SERVED_NAME_L")
  elif [ "$MODEL_KIND_L" = hy41 ]; then
    script=$SCRIPTS/b70/serve-hy41.sh
    env+=("CARDS=$cards" "SYCL_UR_USE_LEVEL_ZERO_V2=${SYCL_UR_USE_LEVEL_ZERO_V2:-1}")
    [ -z "$P2P_MODE_L" ] || env+=("XEN_P2P_MODE=$P2P_MODE_L")
    [ -z "$SLOTS_L" ] || env+=("XEN_SLOTS=$SLOTS_L")
    [ -z "$SERVED_NAME_L" ] || env+=("SERVED_NAME=$SERVED_NAME_L")
  else
    case $cards in *,*) script=$SCRIPTS/b70/serve-2card.sh; env+=("CARDS=$cards") ;;
                   *)   script=$SCRIPTS/b70/serve-1card.sh; env+=("CARD=$cards")
                        # install.sh --small-cards: a 12 / 16 GB card runs the smallcard preset (docs/SMALLCARD.md)
                        case $SMALL_L in 12|16) script=$SCRIPTS/b70/serve-smallcard.sh; env+=("SMALL=$SMALL_L") ;; esac ;; esac
  fi
  local extra=(--api-key-file "$KEYFILE")
  if [ -n "$SPILL_GIB" ] && [ "$SPILL_GIB" != off ]; then
    mkdir -p "$spill"; extra+=(--kv-spill-dir "$spill" --kv-spill-gib "$SPILL_GIB")
    # The Tier-2 save writes on a background thread, so a long parked session going to disk does not hold every running
    # request: a synchronous save held the scheduler 1.4-2.3 s per 4096-token slot on a consumer NVMe (issue 6). The engine's
    # own default is still the synchronous save; serve-qwen38.sh already turns the writer on, the Qwen4 serve scripts did not.
    # XEN_SPILL_ASYNC=0 (in copies.env or the environment) is the way back; 2 GiB of pinned staging is plenty for a bounded
    # queue (a full queue makes the save wait, it never grows).
    env+=("XEN_SPILL_BATCH=${XEN_SPILL_BATCH:-1}" "XEN_SPILL_ASYNC=${XEN_SPILL_ASYNC:-1}")
    [ "$MODEL_KIND_L" = qwen38 ] || env+=("XEN_SPILL_STAGE_MIB=${XEN_SPILL_STAGE_MIB:-2048}")
  fi
  # a card runs one server at a time: never start a copy while another program has one of its cards open
  held=$(holders "$nodes" | tr '\n' ' ')
  if [ -n "$held" ]; then rm -f "$RUN/$name.pid"; log "$name not started: its card(s) are open in another program (pid ${held% }; nodes $nodes)"; return 0; fi
  # start-server.sh refuses a second xenithium-server; the copies run side by side on different cards (each its own
  # ZE_AFFINITY_MASK, set by the serve scripts from CARD / CARDS), so that check is skipped for them, but only while
  # every running server is one of ours. With share_host=1 (install.sh --share-host) other servers on other cards are
  # expected: every copy skips it (the render node check above guards its own cards).
  if [ "$SHARE_L" = 1 ]; then env+=(XEN_OTHER_SERVER_OK=1); fi
  if [ "${#COPIES[@]}" -gt 1 ]; then
    if [ "$SHARE_L" = 1 ]; then :
    elif foreign=$(others_ours); then env+=(XEN_OTHER_SERVER_OK=1)
    else log "a xenithium-server that B-Line did not start is running (pid $foreign): $name will not start beside it"; fi
    # the expert ranking each server saves (start-server.sh: .cache/experts/<model>/hot-rank.xrc by default) is one
    # file per copy here, so copies of the same model never write the same file
    mkdir -p "$BLINE_HOME/experts"; env+=("XEN_HOT_RANK=$BLINE_HOME/experts/$name.xrc")
  fi
  [ -f "$BLINE_HOME/copies.env" ] || ( umask 077; : > "$BLINE_HOME/copies.env" )
  ( cd "$REPO"
    [ -z "$NEO_DIR_L" ] || export NEO_DIR=$NEO_DIR_L
    [ -z "$ZE_LOADER_L" ] || export ZE_LOADER_DIR=$ZE_LOADER_L
    [ -z "$ONEAPI_L" ] || export XEN_ONEAPI=$ONEAPI_L
    [ -z "$DNNL_L" ] || export XEN_DNNL_ROOT=$DNNL_L
    export BLINE_TAG="$BLINE_HOME:$name" SERVE_ENV="$BLINE_HOME/copies.env"
    ulimit -l unlimited 2>/dev/null || ulimit -l "$(ulimit -Hl)" 2>/dev/null || true
    env "${env[@]}" MODEL="$MODEL" DRAFTER="$DRAFTER" PORT="$port" HOST="$COPY_HOST" \
      setsid "$script" "${extra[@]}" >> "$LOGS/$name.log" 2>&1 < /dev/null &
    echo $! > "$RUN/$name.pid" )
  log "started $name (cards $cards, port $port)"
}

lifecycle_args() {  # populates caller's `largs` array when idle-unload or lazy-start is enabled
  largs=()
  local on=0
  if [ -n "$IDLE_UNLOAD_EFF" ] && [ "$IDLE_UNLOAD_EFF" != 0 ] && [ "$IDLE_UNLOAD_EFF" != off ]; then
    largs+=(--idle-unload-s "$IDLE_UNLOAD_EFF")
    on=1
  fi
  if [ "$LAZY_START_EFF" = 1 ]; then
    largs+=(--lazy-start)
    on=1
  fi
  if [ "$on" = 1 ]; then
    [ -z "$WAKE_TIMEOUT_EFF" ] || largs+=(--wake-timeout "$WAKE_TIMEOUT_EFF")
    [ -z "$SERVED_NAME_L" ] || largs+=(--served-model "$SERVED_NAME_L")
    largs+=(--ctl-script "$REPO/scripts/bline-ctl.sh")
  fi
}

start_router() {
  local backends=() c rargs=() largs=() extra=(--key-file-display "$KEYFILE" --api-base "http://$(reach "$HOST_L"):$ROUTER_PORT/v1" --bline-home "$BLINE_HOME")
  for c in "${COPIES[@]}"; do read -r _ _ p _ <<<"$c"; backends+=(--backend "http://127.0.0.1:$p"); done
  [ -z "$SLOTS_L" ] || rargs+=(--max-inflight "$SLOTS_L")
  if [ "$NO_UI_L" = 1 ]; then extra+=(--no-ui); fi
  lifecycle_args
  ( cd "$REPO"
    export BLINE_TAG="$BLINE_HOME:router"
    setsid python3 -I "$REPO/scripts/bline-router.py" --listen "$HOST_L:$ROUTER_PORT" --key-file "$KEYFILE" "${extra[@]}" \
      "${rargs[@]}" "${largs[@]}" "${backends[@]}" >> "$LOGS/router.log" 2>&1 < /dev/null &
    echo $! > "$RUN/router.pid" )
  log "started router (port $ROUTER_PORT)"
}

# Single-copy dashboard (scripts/bline-ui.py).
# When ui_port == port (single-port default), it listens on host:ui_port and fronts copy1 for both /v1 and /ui.
# When ui_port != port (explicit --ui-port or an older layout), it listens on 127.0.0.1:ui_port beside copy1.
start_ui() {
  local c1_port=$PORT_L ui_listen="127.0.0.1:$UI_PORT" ui_api="http://$(reach "$HOST_L"):$PORT_L/v1" uargs=() largs=()
  if [ "${#COPIES[@]}" -gt 0 ]; then read -r _ _ c1_port _ <<<"${COPIES[0]}"; fi
  if [ "$UI_PORT" = "$PORT_L" ]; then
    ui_listen="$HOST_L:$UI_PORT"
    ui_api="http://$(reach "$HOST_L"):$UI_PORT/v1"
  fi
  [ -z "$SLOTS_L" ] || uargs+=(--max-inflight "$SLOTS_L")
  lifecycle_args
  ( cd "$REPO"
    export BLINE_TAG="$BLINE_HOME:ui"
    setsid python3 -I "$REPO/scripts/bline-ui.py" --listen "$ui_listen" \
      --backend "http://$(reach "$COPY_HOST"):$c1_port" --key-file "$KEYFILE" \
      --api-base "$ui_api" --bline-home "$BLINE_HOME" "${uargs[@]}" "${largs[@]}" >> "$LOGS/ui.log" 2>&1 < /dev/null &
    echo $! > "$RUN/ui.pid" )
  log "started ui (port $UI_PORT)"
}

sleep_copy() {  # NAME : mark sleeping first (so supervisor does not restart), then stop the copy cleanly
  local target=$1 c name found=0
  for c in "${COPIES[@]}"; do
    read -r name _ <<<"$c"
    if [ "$name" = "$target" ]; then found=1; break; fi
  done
  if [ "$found" = 0 ]; then echo "bline-ctl: unknown copy '$target'" >&2; return 2; fi
  ( exec 8>"$RUN/$target.life.lock"; flock 8
    : > "$RUN/$target.sleep"
    stop_pid "$RUN/$target.pid" "$target" || return 1
    log "slept $target" )
}

wake_copy() {  # NAME : clear sleep marker and start the copy if not already running
  local target=$1 c name cards port nodes found=0
  for c in "${COPIES[@]}"; do
    read -r name cards port nodes <<<"$c"
    if [ "$name" = "$target" ]; then found=1; break; fi
  done
  if [ "$found" = 0 ]; then echo "bline-ctl: unknown copy '$target'" >&2; return 2; fi
  ( exec 8>"$RUN/$target.life.lock"; flock 8
    rm -f "$RUN/$target.sleep"
    if alive "$target"; then return 0; fi
    start_copy "$target" "$cards" "$port" "$nodes" 8>&-
    if ! alive "$target"; then
      echo "bline-ctl: failed to wake $target (see $LOGS/supervisor.log)" >&2
      return 1
    fi
    log "woke $target" )
}

supervise() {
  # carry our tag (under systemd the unit starts this without it); exec keeps the pid
  [ "${BLINE_TAG:-}" = "$BLINE_HOME:supervisor" ] || exec env BLINE_TAG="$BLINE_HOME:supervisor" "$0" supervise
  echo $$ > "$RUN/supervisor.pid"
  trap 'exit 0' TERM INT
  local stagger=${BLINE_STAGGER:-8} tick=${BLINE_TICK:-5} quick=${BLINE_QUICK_DEATH:-120} retry_min=${BLINE_RETRY_MIN:-0} c name cards port nodes now d f why last=0 w
  [[ $retry_min =~ ^[0-9]+$ ]] || retry_min=0
  declare -A started=() fails=() next=()
  # With lazy_start=1 and a front door (router or ui) that wakes copies on demand, mark not-yet-running copies
  # sleeping before the first loop pass so they do not preload VRAM at boot.
  if [ "$LAZY_START_EFF" = 1 ] && { [ -n "$ROUTER_PORT" ] || [ -n "$UI_PORT" ]; }; then
    for c in "${COPIES[@]}"; do
      read -r name _ <<<"$c"
      alive "$name" || : > "$RUN/$name.sleep"
    done
    log "lazy-start enabled: copies begin sleeping until the first inference request"
  fi
  log "supervisor up (pid $$)"
  while :; do
    for c in "${COPIES[@]}"; do
      read -r name cards port nodes <<<"$c"
      if sleeping "$name"; then
        started[$name]=
        next[$name]=
        fails[$name]=0
        continue
      fi
      alive "$name" && continue
      now=$(date +%s)
      if [ -n "${started[$name]:-}" ] && [ -z "${next[$name]:-}" ]; then
        # it died: right after its start counts as a failure in a row, and the next try waits longer (up to 5 min)
        if [ $((now - started[$name])) -lt "$quick" ]; then fails[$name]=$(( ${fails[$name]:-0} + 1 )); else fails[$name]=0; fi
        d=0; f=${fails[$name]}; [ "$f" -le 6 ] || f=6; [ "$f" = 0 ] || { d=$(( 15 << (f - 1) )); [ "$d" -le 300 ] || d=300; }
        # BLINE_RETRY_MIN=S: never start a copy again sooner than S seconds after it died (default 0: a copy that ran
        # for a while is started again at once). For machines that want a pause between one engine's stop and the next start.
        if [ "$d" -lt "$retry_min" ]; then d=$retry_min; why=" (next try in ${d}s: BLINE_RETRY_MIN; see $LOGS/$name.log)"; else why=; fi
        [ "$f" = 0 ] || why=" (died within ${quick}s of its start, ${fails[$name]} time(s) in a row; next try in ${d}s; see $LOGS/$name.log)"
        next[$name]=$((now + d))
        log "$name is down$why"
      fi
      [ "${next[$name]:-0}" -le "$now" ] || continue
      # BLINE_STAGGER seconds between two starts (the serve scripts all write models/<id>.env at their start).
      # Only before the next start, not after the last one: the router below is not held back by it.
      w=$(( last + stagger - $(date +%s) )); [ "$w" -le 0 ] || sleep "$w"
      sleeping "$name" && continue
      now=$(date +%s)
      next[$name]=
      started[$name]=$now
      start_copy "$name" "$cards" "$port" "$nodes"
      last=$now
    done
    if [ -n "$ROUTER_PORT" ] && ! alive router; then start_router; fi
    if [ -n "$UI_PORT" ] && [ -z "$ROUTER_PORT" ] && ! alive ui; then start_ui; fi
    sleep "$tick"
  done
}

pid_live() { kill -0 "$1" 2>/dev/null && ! grep -q '^State:[[:space:]]*Z' "/proc/$1/status" 2>/dev/null; }
stop_pid() {  # PIDFILE NAME : only a process that carries our tag is signalled; a stale file is just removed
  # BLINE_STOP_WAIT seconds after SIGTERM (default 30), then SIGKILL; BLINE_STOP_KILL=0: never SIGKILL (the pid file stays
  # and stop exits 1 when one is still running)
  local f=$1 p
  tagged "$f" "$2" || { rm -f "$f"; return 0; }
  p=$(cat "$f"); kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true
  for _ in $(seq 1 "${BLINE_STOP_WAIT:-30}"); do pid_live "$p" || break; sleep 1; done
  if pid_live "$p"; then
    if [ "${BLINE_STOP_KILL:-1}" = 0 ]; then echo "bline-ctl: $2 (pid $p) still runs ${BLINE_STOP_WAIT:-30} s after SIGTERM; not killed (BLINE_STOP_KILL=0)" >&2; return 1; fi
    kill -KILL -- "-$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null || true
  fi
  rm -f "$f"
}

# the servers never start without the key: an empty --api-key-file would mean no key check at all
need_key() { [ -n "$KEYFILE" ] && [ -s "$KEYFILE" ] || { echo "bline-ctl: the API key file ${KEYFILE:-(none in $LAYOUT)} is missing or empty; run scripts/install.sh again" >&2; exit 1; }; }
# the saved-settings check after start and in status: non-fatal, never changes the exit status, never
# blocks; silent when there is nothing to warn about (check-settings --quiet-ok)
settings_check() {
  [ -f "$REPO/scripts/bline-update.py" ] || return 0
  python3 -I "$REPO/scripts/bline-update.py" check-settings --bline-home "$BLINE_HOME" --repo "$REPO" --quiet-ok 2>/dev/null || true
}
# status once: what runs, and whether each answers /health; the exit status is 0 only when every entry is healthy
status_once() {
  rc=0
  if alive supervisor; then echo "supervisor: running (pid $(cat "$RUN/supervisor.pid"))"; else echo "supervisor: not running"; rc=1; fi
  for c in "${COPIES[@]}"; do
    read -r name cards port _ <<<"$c"
    if sleeping "$name"; then
      if alive "$name"; then st=unloading; else st=sleeping; fi
    else
      st=down; alive "$name" && st=process-up
      health "$port" "$(reach "$COPY_HOST")" && st=healthy
    fi
    printf '%-8s cards %-7s port %-5s %s\n' "$name" "$cards" "$port" "$st"
    [ "$st" = healthy ] || [ "$st" = sleeping ] || rc=1
  done
  if [ -n "$ROUTER_PORT" ]; then
    st=down; alive router && st=process-up; health "$ROUTER_PORT" "$(reach "$HOST_L")" && st=healthy
    printf '%-8s port %-7s %s   <- the one to use\n' router "$ROUTER_PORT" "$st"
    [ "$st" = healthy ] || rc=1
  fi
  if [ -n "$UI_PORT" ]; then
    if [ "$UI_PORT" = "$PORT_L" ]; then
      st=down; alive ui && st=process-up; health "$UI_PORT" "$(reach "$HOST_L")" && st=healthy
      printf '%-8s port %-5s %s   <- the one to use (API + web dashboard: http://%s:%s/ui)\n' ui "$UI_PORT" "$st" "$(reach "$HOST_L")" "$UI_PORT"
    else
      st=down; alive ui && st=process-up; health "$UI_PORT" 127.0.0.1 && st=healthy
      printf '%-8s port %-5s %s   <- the web dashboard: http://127.0.0.1:%s/ui (loopback only)\n' ui "$UI_PORT" "$st" "$UI_PORT"
    fi
    [ "$st" = healthy ] || rc=1
  fi
  settings_check
  return $rc
}
# status --watch: print the status once, then redraw it every BLINE_WATCH_INTERVAL seconds (default 2; the value
# must be a positive integer, anything else falls back to the default). BLINE_WATCH_COUNT=N (a positive integer)
# makes it finite: N refreshes, then the exit status of a plain status run. SIGINT / SIGTERM exit 0, cleanly.
watch_status() {
  local interval=${BLINE_WATCH_INTERVAL:-2} count=${BLINE_WATCH_COUNT:-} n=0 rc=0
  [[ $interval =~ ^[1-9][0-9]*$ ]] || interval=2
  [[ $count =~ ^[1-9][0-9]*$ ]] || count=
  trap 'exit 0' INT TERM
  while :; do
    if [ -t 1 ]; then printf '\033[H\033[2J'; fi
    rc=0
    status_once || rc=$?
    n=$((n + 1))
    if [ -n "$count" ] && [ "$n" -ge "$count" ]; then return "$rc"; fi
    sleep "$interval"
  done
}
case $cmd in
  supervise) need_key; supervise ;;
  start)
    need_key
    exec 9>"$RUN/start.lock"; flock -n 9 || { echo "bline-ctl: another start is running"; exit 0; }   # two starts at once: one supervisor
    if alive supervisor; then echo "bline-ctl: already running (supervisor pid $(cat "$RUN/supervisor.pid"))"; exit 0; fi
    ( export BLINE_TAG="$BLINE_HOME:supervisor"; nohup setsid "$0" supervise >> "$LOGS/supervisor.log" 2>&1 < /dev/null 9>&- &
      echo $! > "$RUN/supervisor.pid" )
    echo "bline-ctl: started. Copies take about 30-90 s each to load; check with: scripts/bline-ctl.sh status"
    settings_check
    ;;
  stop)
    rc=0
    stop_pid "$RUN/supervisor.pid" supervisor || { echo "bline-ctl: the supervisor still runs: not stopping the copies (it would restart them)" >&2; exit 1; }   # first, so nothing is restarted
    # every pid file, also of copies an older layout had
    for f in "$RUN"/*.pid; do [ -e "$f" ] || continue; n=$(basename "$f" .pid); stop_pid "$f" "$n" || rc=1; done
    rm -f "$RUN"/*.sleep "$RUN"/*.life.lock
    [ $rc = 0 ] && echo "bline-ctl: stopped" || echo "bline-ctl: not everything stopped (see above)" >&2
    if [ "${2:-}" = --restore-clocks ]; then
      if [ $rc = 0 ]; then restore_clocks || rc=1; else echo "bline-ctl: clocks not restored: something still runs" >&2; fi
    elif [ $rc = 0 ] && [ -z "${BLINE_NO_CLOCK_NOTE:-}" ] && clocks_pending; then
      echo "bline-ctl: the card minimum clocks are still raised (saved values in $BLINE_HOME/clocks.saved): scripts/bline-ctl.sh restore-clocks puts them back (sudo)"
    fi
    exit $rc
    ;;
  sleep)
    rc=0
    if [ -n "${2:-}" ]; then
      sleep_copy "$2" || rc=$?
    else
      for c in "${COPIES[@]}"; do read -r name _ <<<"$c"; sleep_copy "$name" || rc=1; done
    fi
    exit $rc
    ;;
  wake)
    need_key
    rc=0
    if [ -n "${2:-}" ]; then
      wake_copy "$2" || rc=$?
    else
      for c in "${COPIES[@]}"; do read -r name _ <<<"$c"; wake_copy "$name" || rc=1; done
    fi
    exit $rc
    ;;
  restart) "$0" stop; "$0" start ;;
  status)
    rc=0
    if [ "${2:-}" = --watch ]; then watch_status || rc=$?; else status_once || rc=$?; fi
    exit $rc
    ;;
  ui)
    if [ -n "$ROUTER_PORT" ]; then
      if [ "$NO_UI_L" = 1 ]; then echo "bline-ctl: web UI is disabled (no_ui=1 in $LAYOUT)" >&2; exit 1; fi
      echo "http://$(reach "$HOST_L"):$ROUTER_PORT/ui"
      echo "key file: $KEYFILE"
    elif [ -n "$UI_PORT" ]; then
      if [ "$UI_PORT" = "$PORT_L" ]; then
        echo "http://$(reach "$HOST_L"):$UI_PORT/ui"
      else
        echo "http://127.0.0.1:$UI_PORT/ui"
      fi
      echo "key file: $KEYFILE"
    else
      echo "bline-ctl: web UI is disabled (no ui_port in $LAYOUT)" >&2
      exit 1
    fi
    ;;
  logs)
    if [ -n "${2:-}" ]; then
      case $2 in */*|*..*) echo "bline-ctl: bad name" >&2; exit 1 ;; esac
      exec tail -n 50 -F "$LOGS/$2.log"
    fi
    exec tail -n 20 -F "$LOGS"/*.log
    ;;
  unit)
    cat <<EOF
# ~/.config/systemd/user/bline.service  (then: systemctl --user daemon-reload && systemctl --user enable --now bline)
# 'loginctl enable-linger \$USER' (root) keeps it running when you are logged out.
[Unit]
Description=B-Line servers (supervisor)

[Service]
Environment="BLINE_HOME=$BLINE_HOME"
ExecStart="$REPO/scripts/bline-ctl.sh" supervise
ExecStop="$REPO/scripts/bline-ctl.sh" stop
Restart=on-failure
KillMode=process
LimitMEMLOCK=infinity

[Install]
WantedBy=default.target
EOF
    ;;
  update|check-settings|reset-settings)
    [ -f "$REPO/scripts/bline-update.py" ] || { echo "bline-ctl: $REPO/scripts/bline-update.py is missing (an older checkout?); run scripts/install.sh again" >&2; exit 1; }
    exec python3 -I "$REPO/scripts/bline-update.py" "$cmd" --bline-home "$BLINE_HOME" --repo "$REPO" "${@:2}"
    ;;
  *) echo "$USAGE" >&2; exit 2 ;;
esac
