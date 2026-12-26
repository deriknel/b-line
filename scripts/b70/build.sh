#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech
#
# build.sh - build B-Line (our modified fork of Niluthon's Xenithium) the way our numbers were built: Xenithium's own
# recipe (icpx, Release, Ninja, AOT for Battlemage) with ONE change: the device code is compiled ahead of time by the
# ocloc of compute-runtime 26.44 (IGC 2.43), the same runtime the server then runs on (env-neo.sh). CPU only; no card is used.
#
# Usage (from the port's repo root, after `git checkout <tag>`):
#   scripts/b70/build.sh [--test]
#   NEO_DIR=...        the unpacked runtime (default $HOME/neo-26.44.40734.8); export it if elsewhere
#   XEN_ONEAPI=...     oneAPI 2026.2+'s umbrella folder (default: newest >= 2026.2 under $ONEAPI_ROOT or /opt/intel/oneapi,
#                      via scripts/oneapi-env.sh; a component-layout install without that folder is found through
#                      setvars.sh or $ONEAPI_ROOT/compiler/<ver >= 2026.2>/bin)
#   ZE_LOADER_DIR=...  optional loader build (default $HOME/ze-loader-1.34.0 if it exists; else the system libze-dev)
#   JOBS=...           parallel jobs (default: nproc). We built with 16 jobs on a 512 GiB host; if the build runs out
#                      of memory on a smaller one, lower JOBS.
#   XEN_SYCL_DEVICE=...  ocloc -device name for the AOT step (default bmg); ptl-h for a Panther Lake iGPU (Arc B390).
#                      Changing it needs a fresh BUILD folder.
set -euo pipefail
NEO_DIR=$(realpath -m "${NEO_DIR:-$HOME/neo-26.44.40734.8}")
BUILD=$(realpath -m "${BUILD:-build}")
JOBS=${JOBS:-$(nproc)}
if [ -z "${ZE_LOADER_DIR:-}" ] && [ -e "$HOME/ze-loader-1.34.0/lib/libze_loader.so.1" ]; then ZE_LOADER_DIR=$HOME/ze-loader-1.34.0; fi
[ -f CMakeLists.txt ] && [ -f scripts/oneapi-env.sh ] || { echo "run from the port's repo root" >&2; exit 1; }
OCLOC_REAL=$NEO_DIR/root/usr/bin/ocloc-26.44.1
[ -x "$OCLOC_REAL" ] || { echo "no $OCLOC_REAL: NEO_DIR=$NEO_DIR has no unpacked runtime (run get-neo-26.44.sh, or: export NEO_DIR=<the folder it unpacked into>)" >&2; exit 1; }

# oneAPI 2026.2+ (icpx + SYCL + oneDNN 3.13+), Xenithium's own env script (XEN_ONEAPI / XEN_DNNL_ROOT select other installs)
# shellcheck disable=SC1091
source scripts/oneapi-env.sh
command -v icpx > /dev/null || { echo "icpx not found: install oneAPI 2026.2+ (scripts/install-deps.sh); an umbrella folder elsewhere: export XEN_ONEAPI=<it>; a component layout is found through /opt/intel/oneapi/setvars.sh or \$ONEAPI_ROOT/compiler/<ver >= 2026.2>/bin/icpx (ONEAPI_ROOT default /opt/intel/oneapi)" >&2; exit 1; }

# put a wrapper named `ocloc` first on PATH so the AOT step uses the 26.44 compiler with its own libraries
W=$BUILD/.ocloc-2644; mkdir -p "$W"
cat > "$W/ocloc" <<WRAP
#!/bin/sh
export LD_LIBRARY_PATH="$NEO_DIR/root/usr/lib/x86_64-linux-gnu:$NEO_DIR/root/usr/local/lib:\${LD_LIBRARY_PATH:-}"
exec "$OCLOC_REAL" "\$@"
WRAP
chmod 0755 "$W/ocloc"
export PATH="$W:$PATH"
EXTRA=()
if [ -n "${ZE_LOADER_DIR:-}" ]; then
  export CPATH="$ZE_LOADER_DIR/include${CPATH:+:$CPATH}" LIBRARY_PATH="$ZE_LOADER_DIR/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
  EXTRA=(-DCMAKE_EXE_LINKER_FLAGS="-L$ZE_LOADER_DIR/lib" -DCMAKE_SHARED_LINKER_FLAGS="-L$ZE_LOADER_DIR/lib")
fi

[ -z "${XEN_SYCL_DEVICE:-}" ] || EXTRA+=(-DXENITHIUM_SYCL_DEVICE="$XEN_SYCL_DEVICE")

cmake -S . -B "$BUILD" -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release "${EXTRA[@]}"
cmake --build "$BUILD" -j "$JOBS" --target xenithium-server xenithium-bake xenithium-inspect xenithium-probe \
  xenithium-bench xenithium-render-tokens xenithium-launch
sha256sum "$BUILD/xenithium-server"

if [ "${1:-}" = --test ]; then
  # CPU-only host test gates.
  cmake --build "$BUILD" -j "$JOBS"
  ctest --test-dir "$BUILD" -L host --output-on-failure
fi
