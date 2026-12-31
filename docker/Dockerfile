# syntax=docker/dockerfile:1.7
#
# Xenithium image: builds the engine with the toolchain it is tested with (oneAPI 2026.2 DPC++, oneAPI's oneDNN, Level
# Zero + the Intel GPU user-mode driver with its OpenCL device) and ships a runtime image without the compiler.
#
#   XEN_BUILD_REV=$(git describe --always --dirty) docker compose build    (compose.yaml at the repo root; the usual way)
#   docker build -f docker/Dockerfile --build-arg XEN_BUILD_REV=$(git describe --always --dirty) -t xenithium:beta .
#
# XEN_BUILD_REV: the revision GET /v1/models reports as "build" (the context has no .git: .dockerignore); without it,
# "unknown", and a benchmark page cannot say which revision to check out.
#
# Stages: deps (compiler, oneDNN, build tools: scripts/install-deps.sh) -> build (the engine, then the host test gates)
# -> runtime (SYCL runtime, oneDNN, Level Zero, the GPU driver, ffmpeg, the binaries, scripts/, models/presets/, docs/).
# The host supplies only the kernel driver (xe) and /dev/dri. Layout inside: /opt/xenithium is the project root
# (build/, scripts/, models/, docs/), as on the host, so scripts/start-server.sh and the launcher run unchanged.
# Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).

ARG BASE=ubuntu:26.04

# ---------------------------------------------------------------- deps
FROM ${BASE} AS deps
# locked = the versions in docker/deps.lock (the tested ones); latest = the apt sources' newest
ARG XEN_DEPS=locked
# a mirror of the locked GPU-driver .deb files, tried before the PPA's file store (scripts/install-deps.sh)
ARG XEN_DEPS_MIRROR=
# local folder with the locked .debs (podman build --volume), tried before the PPA file store
ARG XEN_DEPS_DEBS=
WORKDIR /opt/xenithium
COPY docker/keys/ docker/keys/
COPY docker/deps.lock docker/
COPY scripts/install-deps.sh scripts/
RUN XEN_DEPS=${XEN_DEPS} XEN_DEPS_MIRROR=${XEN_DEPS_MIRROR} XEN_DEPS_DEBS=${XEN_DEPS_DEBS} XEN_DEPS_STRICT=1 scripts/install-deps.sh && \
    rm -rf /var/lib/apt/lists/*
# No oneCCL, by design (the two-card exchange is the engine's own): fail if anything pulls it in.
RUN if dpkg -l | grep -qi 'intel-oneapi-ccl'; then echo "oneCCL must not be in this image" >&2; exit 1; fi

# ---------------------------------------------------------------- build
FROM deps AS build
ARG XEN_BUILD_REV=
ARG XEN_LINK_JOBS=4
ARG XENITHIUM_SYCL_DEVICE=bmg
COPY . /opt/xenithium
ENV XEN_ONEAPI=/opt/intel/oneapi/2026.2
# Same configure as scripts/build-host.sh (Release, icpx, AOT for XENITHIUM_SYCL_DEVICE, default bmg), then the host gates (ctest label host; the gpu
# gates need the cards: run scripts/test.sh on the host or in the container). Skip building unused GPU-only test
# binaries so CI runners stay fast and within disk/RAM limits. Every host test is a hard gate: any failure aborts.
RUN bash -c 'set -euo pipefail; source scripts/oneapi-env.sh; \
      cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_JOB_POOLS=link=1 -DCMAKE_JOB_POOL_LINK=link \
        -DXENITHIUM_SYCL_DEVICE="${XENITHIUM_SYCL_DEVICE}" \
        -DXENITHIUM_BUILD_REV="${XEN_BUILD_REV}" -DXENITHIUM_BUILD_GPU_TESTS=OFF -DXENITHIUM_LINK_JOBS="${XEN_LINK_JOBS}"; \
      cmake --build build -j "$(nproc)"; \
      ctest --test-dir build -L host --output-on-failure'
# What the runtime image takes: the tools, bline-* symlinks (bline-server, bline-bench), and the shared libraries from build/.
RUN mkdir -p /stage/build && \
    find build -maxdepth 1 \( -type f -o -type l \) \
      \( -name 'xenithium-*' ! -name 'xenithium-test-*' ! -name 'xenithium-check-*' ! -name 'xenithium-xrv-*' -o -name 'bline-*' ! -name 'bline-test-*' -o -name '*.so' \) \
      -exec cp -a {} /stage/build/ \; && \
    ls -la /stage/build

# ---------------------------------------------------------------- runtime
FROM ${BASE} AS runtime
# marks this project's containers: the "containers hold the cards" checks skip them (their servers are seen as processes)
LABEL org.xenithium=1
# the OCI labels ghcr.io shows for the image; the release CI passes the tag as XEN_BUILD_REV, and a build without
# the arg gets the default, so the version label resolves instead of staying undefined
ARG XEN_BUILD_REV=v1.0.0
LABEL org.opencontainers.image.title="B-Line" \
      org.opencontainers.image.description="B-Line, built on Niluthon's Xenithium" \
      org.opencontainers.image.source="https://github.com/nxtlvlyt/b-line" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${XEN_BUILD_REV}"
ARG XEN_DEPS=locked
ARG XEN_DEPS_MIRROR=
# local folder with the locked .debs (podman build --volume), tried before the PPA file store
ARG XEN_DEPS_DEBS=
WORKDIR /opt/xenithium
COPY docker/keys/ docker/keys/
COPY docker/deps.lock docker/
COPY scripts/install-deps.sh scripts/
RUN XEN_DEPS=${XEN_DEPS} XEN_DEPS_MIRROR=${XEN_DEPS_MIRROR} XEN_DEPS_DEBS=${XEN_DEPS_DEBS} XEN_DEPS_STRICT=1 scripts/install-deps.sh --runtime && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /stage/build/ build/
COPY scripts/ scripts/
COPY models/presets/ models/presets/
COPY docs/server-env.md docs/launcher.md docs/bench.md docs/
COPY docker/entrypoint.sh docker/
# Apache-2.0 compliance: the license and the third-party notices ship in the runtime image at /opt/xenithium/
COPY LICENSE NOTICE /opt/xenithium/
# The docker client (compose.yaml mounts the host's socket): the launcher and start-server.sh check which containers hold
# the cards, as on the host.
COPY --from=docker:29-cli /usr/local/bin/docker /usr/local/bin/docker
ENV XEN_ONEAPI=/opt/intel/oneapi/2026.2 ZE_ENABLE_VALIDATION_LAYER=0
# Every library the binaries and the SYCL Level Zero adapters load must resolve (a missing libumf / libhwloc makes SYCL
# report "no device" while Level Zero works), and the OpenCL ICD oneDNN builds its GPU kernels through must be there.
RUN bash -c 'set -euo pipefail; source scripts/oneapi-env.sh; \
      test -x build/bline-server && test -x build/xenithium-server; \
      missing=$(ldd build/xenithium-* build/*.so "$CMPLR_ROOT"/lib/libur_adapter_level_zero*.so.0 | grep "not found" || true); \
      [[ -z "$missing" ]] || { echo "unresolved libraries:"; echo "$missing"; exit 1; }; \
      ls /etc/OpenCL/vendors/intel*.icd; \
      ldd build/bline-server | grep -E "dnnl|sycl"'
ENTRYPOINT ["/opt/xenithium/docker/entrypoint.sh"]
CMD ["scripts/start-server.sh"]
