#!/usr/bin/env bash
# Builds the text-only CPU preview of the muse arch (Muse-Glimmer-1.5-30B) without the B-Line
# oneAPI/SYCL toolchain: a plain g++ binary with the checkpoint reader, the tokenizer (GPT-4o word
# pattern + ignore_merges) and the F32 host forward. AVX2/FMA are used when the host has them
# (runtime dispatch in src/arch/muse/model.cpp; a scalar fallback runs everywhere else).
#
#   tools/muse-forward/build-standalone.sh            -> build/xenithium-muse-forward
#   tools/muse-forward/build-standalone.sh /path/to/xenithium-muse-forward
#
# The full CMake build on a B-Line machine builds the same tool as target `xenithium-muse-forward`
# (see docs/muse-glimmer.md).
set -euo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
out="${1:-$here/build/xenithium-muse-forward}"
cxx="${CXX:-g++}"
mkdir -p "$(dirname "$out")"
"$cxx" -O3 -march=native -std=c++20 -I "$here/include" \
  "$here/src/arch/muse/config.cpp" "$here/src/arch/muse/weights.cpp" "$here/src/arch/muse/model.cpp" \
  "$here/src/model/checkpoint.cpp" "$here/src/model/config.cpp" "$here/src/util/json.cpp" \
  "$here/src/util/image.cpp" "$here/src/util/image_jpeg.cpp" "$here/src/util/image_png.cpp" \
  "$here/src/text/tokenizer.cpp" "$here/src/text/unicode.cpp" "$here/src/text/jinja.cpp" \
  "$here/tools/muse-forward/main.cpp" -o "$out" -pthread
echo "built $out"
