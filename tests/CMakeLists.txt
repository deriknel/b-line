# The gates: xenithium_test(NAME [GPU] [TIMEOUT s] LIBS ...) builds build/xenithium-test-NAME from test_NAME.cpp and
# registers it with ctest under the label host or gpu. scripts/test.sh runs `ctest -L host`, then `-L gpu` when no
# other process holds the cards. A new gate = one line here.
# Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).

# ---- host --------------------------------------------------------------------------------------------------------------
xenithium_test(model LIBS xenithium_model)  # checkpoint parsing (synthetic shards + the real model when present)
if(XENITHIUM_EXPERIMENTAL_FITQ2)
  xenithium_test(fitq2 LIBS xenithium_fitq2)  # experimental FITQ 2.0 manifest + host decoder
  target_compile_definitions(xenithium-test-fitq2 PRIVATE
    XENITHIUM_FITQ2_VECTORS="${PROJECT_SOURCE_DIR}/tests/data/fitq2")
endif()
xenithium_test(muse-host LIBS xenithium_model xenithium_text)  # muse arch host reference: real config.json -> 52-layer pattern, INT4/BF16 loader, tiny forward == tests/muse_ref.py golden (tests/data/muse)
xenithium_test(nemo-host LIBS xenithium_model)  # nemo arch host reference: real params.json -> 40-block table, MXFP4 dequant, weight validator, tiny forward == tests/nemo_ref.py golden (tests/data/nemo)
xenithium_test(adapter LIBS xenithium_model)  # a PEFT LoRA directory: refusals by name, the qwen35 placement on one and two cards
xenithium_test(qsa-host LIBS xenithium_pack)
xenithium_test(ple-host LIBS xenithium_model)
xenithium_test(row-reader-host LIBS xenithium_model)  # q38-q4 (B4): RowReader::make_resident / lock_resident byte-identical to pread()
xenithium_test(eval LIBS xenithium_eval Threads::Threads)
xenithium_test(tokenizer LIBS xenithium_text)
xenithium_test(chat LIBS xenithium_text)
xenithium_test(toolcall-set LIBS xenithium_text)  # the six agent tasks of a tester (read, search, tests, weather, ticket, no tool) as raw Qwen3.8 outputs through the chat parser
xenithium_test(jinja LIBS xenithium_text)
target_compile_definitions(xenithium-test-jinja PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(server LIBS xenithium_serve)
target_compile_definitions(xenithium-test-server PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data/vision
xenithium_test(launch TIMEOUT 120 LIBS xenithium_launch)
target_compile_definitions(xenithium-test-launch PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(models-script TIMEOUT 120 LIBS xenithium_launch)  # scripts/download-model.sh: the rejections, the folder it picks, the git-LFS refusal (a stub git, no network)
target_compile_definitions(xenithium-test-models-script PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(bench LIBS xenithium_bench)  # the benchmark tool: decoders, corpus pin, suites, run file, a local endpoint end to end
xenithium_test(quant-host LIBS xenithium_quant xenithium_model)  # + the int8-row expert bake (rtn --bits 8): quantize_i8_rows per row, the export read back
xenithium_test(route-record LIBS xenithium_model)  # the hot-expert ranking recorded while serving
xenithium_test(placement LIBS xenithium_model)  # the live expert exchange's policy
xenithium_test(kv-spill-host LIBS xenithium_model)  # Tier-2 KV spill: save -> the RAM tier gives it up -> byte-identical reload, the --kv-spill-gib cap, the atomic (.tmp + fsync + rename) write, a restart over the directory
xenithium_test(kv-spill-async-host LIBS xenithium_model Threads::Threads)  # the batched KV-image copy plan (byte order = page by page), the slice-by-8 CRC, the background record writer (XEN_SPILL_ASYNC)
xenithium_test(thinking-budget-host TIMEOUT 120 LIBS xenithium_serve)  # --thinking-budget: the cutoff closes a runaway reasoning block with the encoded --thinking-end-str, drops its pending drafts, keeps the KV state consistent and leaves a non-empty answer; budget 0 and a self-closed block are untouched; the flag / XEN_THINKING_BUDGET parse and the negative-budget exit 2
target_sources(xenithium-test-thinking-budget-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)  # the gate drives the server's own command line (server_cli::parse)
xenithium_test(kv-outgrew-host TIMEOUT 120 LIBS xenithium_serve)  # a request whose prefill the model refuses (position + rows past its slot's KV: "the prompt outgrew the KV capacity") or whose prompt fills the slot fails alone with a 400 naming the counts; neighbours decode on unchanged, the slots are freed, the engine keeps serving; a full shared pool only waits
xenithium_test(lazy-media-host TIMEOUT 120 LIBS xenithium_model Threads::Threads)  # images named by id and encoded when prompt processing reaches them: a request with more images than the store holds, evicted / failing / concurrent encodes
xenithium_test(spill-reload-host TIMEOUT 180 LIBS xenithium_serve)
xenithium_test(prefix-cache-images TIMEOUT 120 LIBS xenithium_serve)  # v1.5.4: content-hashed post-image KV prefix caching (RAM + Tier-2 spill + mid-image clamp + LRU ViT skip)  # a Tier-2 (NVMe) reload restores the record that was chosen, found by its id after place()'s own evictions wrote and trimmed records (the index's places move): never another sequence's state, never a position past the prompt (the prefill read past its prompt: c558); a soak with preemptions, the RAM prefix cache and 3 records gives every answer the reference answer
xenithium_test(thinking-effort-host TIMEOUT 120 LIBS xenithium_serve)  # the per-effort thinking budget table, reasoning.effort alias, own thinking_token_budget, --thinking-budget-table
target_sources(xenithium-test-thinking-effort-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(fast-preset-host TIMEOUT 120 LIBS xenithium_serve)  # the opt-in "fast" preset: request field + XEN_PRESET_DEFAULT, never on tool turns / own system prompts, the voice prefix (byte-equal to tests/data/fast_preset_voice.txt, credit in NOTICE), the halved thinking budget
target_sources(xenithium-test-fast-preset-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
target_compile_definitions(xenithium-test-fast-preset-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(metrics-hist-host TIMEOUT 120 LIBS xenithium_serve Threads::Threads)  # c590: the /metrics latency and length histograms: bucket layouts (every vLLM le present), observe edges, merge, the stub engine's inter-token and per-request samples, observe() cost on the step thread
xenithium_test(itl-parallel-host TIMEOUT 120 LIBS xenithium_serve Threads::Threads)  # c636: ITL histogram counted once under parallel speculative sampling (no bucket/+Inf vs count race)
xenithium_test(kernel-guard-host LIBS xenithium_util)  # bodogfoo's kernel < 7.2 guard for XEN_UNCOMPRESSED=all (issue #15): the release parse, the threshold, the override
xenithium_test(bind-host TIMEOUT 120 LIBS xenithium_serve)  # issue #9's bind guard: the loopback default, the refusal of a non-loopback bind without an API key, --allow-insecure-bind / XEN_ALLOW_INSECURE_BIND acceptance, one loopback socket on the spare test port
target_sources(xenithium-test-bind-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)  # the gate drives the server's own command line (server_cli::parse)

# --max-body-bytes / XEN_MAX_BODY_BYTES: -1 is the "no limit" sentinel, 0 and below -1 are refused, the flag wins
# over the env.
xenithium_test(max-body-host TIMEOUT 120 LIBS xenithium_serve)
target_sources(xenithium-test-max-body-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(pf-merge-host LIBS xenithium_util)  # qwen38 merged prefill call: the lane planner, its refusals, and a toy hybrid model run merged vs solo bit for bit
xenithium_test(pf-exact-host LIBS xenithium_util)  # the exact two-card prompt-read switches' host decisions (pf_exact.hpp: env parse, what applies, lane counts / cuts as before when off, MoE calls, gates); the bits: probe model --pf-exact-gate
xenithium_test(pf-dfctx-host LIBS xenithium_util)  # the DFlash context pass switches' host decisions (pf_exact.hpp PfDfCtx: XEN_PF_DFLASH_CTX parse, what applies, which passes are kept, the ring rule and a ring simulation); the bits: probe model --pf-dfctx-gate
xenithium_test(repetition-host LIBS xenithium_serve)  # c171: the n-gram repetition stop (vLLM B70-0010): spec, request field, exact trigger point, --repetition-detection / XEN_REPETITION_DETECTION
target_sources(xenithium-test-repetition-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(drafter-tap-env-host LIBS xenithium_serve)  # q38-tap: --drafter-feat-tap / --drafter-feat-shift and their XEN_DRAFTER_FEAT_TAP / _SHIFT fallbacks (the flag wins, a bad value exits 2)
target_sources(xenithium-test-drafter-tap-env-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(moe-topk-env-host LIBS xenithium_serve)  # c587: --moe-topk / --moe-topk-norm and XEN_MOE_TOPK / XEN_MOE_TOPK_NORM (defaults off, the flag wins, bad values and token_alpha without a count exit 2)
target_sources(xenithium-test-moe-topk-env-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(cli-env-host LIBS xenithium_serve)  # q38-q4 (B1): XEN_DRAFTER_CUT / XEN_SAMPLE_THREADS / XEN_KV_SPLIT / XEN_PREFIX_LIVE / XEN_PREFILL_GRAPHS env fallbacks (CLI > env > default, bad values exit 2)
target_sources(xenithium-test-cli-env-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(markup-guard-host LIBS xenithium_serve)  # q38-sec: request text such as <|im_end|> / <think> never becomes a control token (encode_guarded, Jinja + built-in spans, production template, 17 c178 cases, --markup-guard / XEN_MARKUP_GUARD)
target_sources(xenithium-test-markup-guard-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(wsl-host TIMEOUT 120 LIBS xenithium_serve)  # WSL2 mode (docs/wsl.md): detection over fake trees, the free-VRAM estimate (Level Zero total, card-table cap, margin), --wsl / --wsl-keepalive-s + env, the idle keep-alive and its answer check end to end over a scripted engine, the garbage-reply guard
target_sources(xenithium-test-wsl-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)  # the gate drives the server's own command line (server_cli::parse)
xenithium_test(transport-host LIBS xenithium_util)  # inter-card transport policy (XEN_P2P_MODE, XEN_SPIN_BACKOFF) and Linux sysfs PCIe switch/root-port topology detection (fake sysfs trees)
xenithium_test(rows128-host LIBS xenithium_serve)  # qwen38 TP4 128-row decode steps: row/segment/wire bounds, 4-word MoE mask packing, exact per-card VRAM accounting, --step-rows / XEN_STEP_ROWS CLI+env parse, tiering
xenithium_test(decode-profile-host LIBS xenithium_util)  # XEN_DEC_PROFILE server output for one, two and four cards
xenithium_test(conf-rows-host LIBS xenithium_util)  # rows by the drafts' confidence at 9-16 streams on 32 rows (XEN_CONF_ROWS_WIDE) and the logit(q) bins (XEN_CONF_LOGIT_BINS): bins math, layout tables and the pick vs a host replay simulator's policy (golden), row-budget invariants, the default path == the old loop
target_sources(xenithium-test-rows128-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(q38-wins-host LIBS xenithium_serve xenithium_model)  # q38-wins: TP4 bf16 wire math, decode_tuning parsers/policies, DFlash2 int4 plan, CLI/env defaults unchanged, start-server.sh dry-run validation
target_sources(xenithium-test-q38-wins-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
target_compile_definitions(xenithium-test-q38-wins-host PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(moe-cpu-host LIBS xenithium_pack)  # the decode MoE's CPU path (ISAs bit-equal, reference, pool)
xenithium_test(moe-w8-host LIBS xenithium_pack)  # the int8-row expert blobs (w8r1): layout sizes, moe_w8_pack == pack_dense_i8, the TP 1 / 2 / 4 splits == each card's code slice, every byte written
xenithium_test(route-flip-host LIBS xenithium_util)  # c593: moe_rows vs decode routing: two router summation orders + bf16 route keys flip a logit near a rounding midpoint; route_tol::judge accepts exactly those rows and refuses real differences
xenithium_test(cards LIBS xenithium_util)  # the Battlemage card table (B70 / B65 / B60 / B50), identification, XEN_EMU_CARD
xenithium_test(launch-shapes LIBS xenithium_util)  # the launch-shape choices by launch profile; which shipped W4 launches a B70 packs
xenithium_test(smallcard LIBS xenithium_util)  # 12 / 16 GB cards: the two opt-in presets, the budget script's numbers, SMALLCARD.md (no GPU)
target_compile_definitions(xenithium-test-smallcard PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(b580-autodefaults-host LIBS xenithium_util)  # v1.5.13: the <= 16 GiB single-card auto-defaults (smallcard_defaults.hpp: VRAM classes, tp, explicit overrides, hot-rank seed, prefill-route seed, adaptive draft width); no GPU
xenithium_test(image LIBS xenithium_util)  # data URLs, the PNG / JPEG decoders vs the reference's pixels
target_compile_definitions(xenithium-test-image PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(fetch LIBS xenithium_util Threads::Threads)  # media URLs (http, https via dlopen'd OpenSSL)
target_compile_definitions(xenithium-test-fetch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(video-host LIBS xenithium_model xenithium_text)  # video sampling / sizing / pixels / tokens vs the reference, the ffmpeg frame source
target_compile_definitions(xenithium-test-video-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(qwen38-mrope-host LIBS xenithium_model xenithium_pack)  # qwen38 M-RoPE: the reference's positions / cos / sin / rotations, the prep kernel's row choice, the chunk state
target_compile_definitions(xenithium-test-qwen38-mrope-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(qwen35-host-prefill)
xenithium_test(moe-topk-host LIBS xenithium_model xenithium_pack)  # c587: opt-in test-time MoE top-k + token_alpha (Eq. 4): the routing math vs a full-softmax reference, the lane algorithm, default identity, bounds / refusals, Config
target_compile_definitions(xenithium-test-moe-topk-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(ds41-vision-host TIMEOUT 120 LIBS xenithium_ds41_vision xenithium_kernels xenithium_kernels_xl xenithium_model xenithium_util Threads::Threads)
target_compile_options(xenithium-test-ds41-vision-host PRIVATE -fsycl)
target_link_options(xenithium-test-ds41-vision-host PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})
xenithium_test(hy41-vision-host TIMEOUT 120 LIBS xenithium_hy41_vision xenithium_kernels xenithium_model xenithium_util Threads::Threads)
target_compile_options(xenithium-test-hy41-vision-host PRIVATE -fsycl)
target_link_options(xenithium-test-hy41-vision-host PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})
xenithium_test(ling33-vision-host TIMEOUT 120 LIBS xenithium_ling33_vision xenithium_model xenithium_util Threads::Threads)
target_compile_options(xenithium-test-ling33-vision-host PRIVATE -fsycl)
target_link_options(xenithium-test-ling33-vision-host PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})
xenithium_test(hy41-dfly21-host TIMEOUT 120 LIBS xenithium_hy41_dfly21 xenithium_model xenithium_util Threads::Threads)
xenithium_test(hy41-tail-v4-host TIMEOUT 120 LIBS xenithium_hy41_dfly21 xenithium_model xenithium_util Threads::Threads)
target_compile_options(xenithium-test-hy41-tail-v4-host PRIVATE -fsycl)
target_link_options(xenithium-test-hy41-tail-v4-host PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})
target_compile_options(xenithium-test-hy41-dfly21-host PRIVATE -fsycl)
target_link_options(xenithium-test-hy41-dfly21-host PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})
xenithium_test(hy41-perf-kernels-host TIMEOUT 120 LIBS xenithium_hy41_cpu_moe xenithium_hy41_moe_esimd Threads::Threads)
target_include_directories(xenithium-test-hy41-perf-kernels-host PRIVATE ${PROJECT_SOURCE_DIR}/src/arch)
target_compile_options(xenithium-test-hy41-perf-kernels-host PRIVATE -fsycl -fsycl-targets=spir64_gen -mavx2 -mfma)
target_link_options(xenithium-test-hy41-perf-kernels-host PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})
xenithium_test(hy41-iq1-h128 TIMEOUT 180 LIBS xenithium_hy41_cpu_moe xenithium_hy41_moe_esimd xenithium_hadamard xenithium_model Threads::Threads)
target_include_directories(xenithium-test-hy41-iq1-h128 PRIVATE ${PROJECT_SOURCE_DIR}/src/arch ${PROJECT_SOURCE_DIR}/src/kernels)
target_compile_options(xenithium-test-hy41-iq1-h128 PRIVATE -fsycl -fsycl-targets=spir64_gen -mavx2 -mfma)
target_link_options(xenithium-test-hy41-iq1-h128 PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})
xenithium_test(hy41-1x-ceiling-gpu GPU SOURCE test_hy41_1x_ceiling_gpu.cpp TIMEOUT 180 LIBS xenithium_arch xenithium_hy41_moe_esimd xenithium_rt xenithium_model Threads::Threads)
target_include_directories(xenithium-test-hy41-1x-ceiling-gpu PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_options(xenithium-test-hy41-1x-ceiling-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen)
target_link_options(xenithium-test-hy41-1x-ceiling-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})
xenithium_test(hy41-iq-loader-host TIMEOUT 120 LIBS xenithium_hy41_cpu_moe xenithium_hy41_moe_esimd xenithium_model Threads::Threads)
target_compile_options(xenithium-test-hy41-iq-loader-host PRIVATE -fsycl -fsycl-targets=spir64_gen)
target_link_options(xenithium-test-hy41-iq-loader-host PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})
xenithium_test(inkling2-vision-host TIMEOUT 120 LIBS xenithium_arch xenithium_kernels xenithium_kernels_xl xenithium_model xenithium_util Threads::Threads)
target_compile_options(xenithium-test-inkling2-vision-host PRIVATE -fsycl)
target_link_options(xenithium-test-inkling2-vision-host PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})
if(XENITHIUM_NEMOCHONK)
  target_compile_definitions(xenithium-test-inkling2-vision-host PRIVATE XENITHIUM_HAS_NEMOCHONK=1)
endif()
xenithium_test(vision-host LIBS xenithium_model)  # the image processor (resize, patches, tables) vs the reference
target_compile_definitions(xenithium-test-vision-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
if(XENITHIUM_NEMOCHONK)
  xenithium_test(nemochonk-host LIBS xenithium_model xenithium_text xenithium_serve)
  xenithium_test(nemochonk-kv-pool)  # the shared KV pool's bookkeeping against a plain model of the memory
  xenithium_test(inkling2-iq-host LIBS ${CMAKE_DL_LIBS})
  target_link_options(xenithium-test-nemochonk-host PRIVATE -fiopenmp)
  xenithium_test(nemochonk-gdp GPU LIBS xenithium_arch xenithium_model xenithium_pack)
  # The CPU quantization oracle must use correctly rounded FP32 division
  # before nearest-even rounding. Reciprocal estimates can change a tie.
  target_compile_options(xenithium-test-nemochonk-gdp PRIVATE -fp-model=precise)
  target_link_options(xenithium-test-nemochonk-gdp PRIVATE -fiopenmp)
  xenithium_test(nemochonk-kv GPU LIBS xenithium_arch xenithium_model xenithium_pack)
  target_link_options(xenithium-test-nemochonk-kv PRIVATE -fiopenmp)
  xenithium_test(nemochonk-mtp GPU LIBS xenithium_arch xenithium_model)
  target_link_options(xenithium-test-nemochonk-mtp PRIVATE -fiopenmp)
  xenithium_test(nemochonk-experts GPU LIBS xenithium_arch xenithium_model xenithium_pack)
  target_link_options(xenithium-test-nemochonk-experts PRIVATE -fiopenmp)
  set_tests_properties(nemochonk-experts PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  xenithium_test(nemochonk-prefix GPU TIMEOUT 600 LIBS xenithium_arch xenithium_serve)
  target_link_options(xenithium-test-nemochonk-prefix PRIVATE -fiopenmp)
  set_tests_properties(nemochonk-prefix PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()
# Qwen4-35B-A3B (qwen4_moe under arch qwen38) without weights: its config, the official checkpoint's tensors as sparse
# headers (validate, the RTN bake's layout, the TP2 plan / budget), the PLE layout, the QAT NVFP4 quantiser, resident PLE rows
xenithium_test(qwen4-host LIBS xenithium_model xenithium_serve)
target_compile_definitions(xenithium-test-qwen4-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(qwen38-rowguard-host)
# Qwen4 prompts tokenized span by span = the reference encoder (encoding_qwen4.py + tiktoken) id for id, every
# renderer (built-in, checkpoint Jinja, a Jinja with an operator system note); --effort-raise (high / unset -> xhigh)
xenithium_test(qwen4-segments-host LIBS xenithium_model xenithium_serve xenithium_text)
target_compile_definitions(xenithium-test-qwen4-segments-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# c220 (xen-ds41-m1): DeepSeek-V4.1-Flash arch module, host only: config / roles / tensor plan / byte layout / registry / validate on sparse
# headers (set DS41_REAL_DIR for the real src-1017 headers), and the CPU reference ops vs tests/data/ds41/golden.txt (gen_golden.py)
xenithium_test(ds41-config SOURCE host/ds41_config.cpp LIBS xenithium_model)
target_compile_definitions(xenithium-test-ds41-config PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(ds41-ref SOURCE host/ds41_ref.cpp LIBS xenithium_model)
target_compile_definitions(xenithium-test-ds41-ref PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# xen-ds41-m2-fixes: rope float32, torch top-k tie order, Engram int64 guard, vs real torch output (tests/data/ds41/gen_torch_golden.py)
xenithium_test(ds41-fixes SOURCE host/ds41_fixes.cpp LIBS xenithium_model)
target_compile_definitions(xenithium-test-ds41-fixes PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# v1.5 clean-room cross-model Engram graft host core gate: UTF-8 holdback/fuzz, tree clone/rollback, Layer-1 Plan/RowCache, adapter loader, alpha=0 bypass, CLI flags, spill-tag & clean-room IP check
xenithium_test(engram-graft-host LIBS xenithium_engram_graft xenithium_model xenithium_serve Threads::Threads)
target_sources(xenithium-test-engram-graft-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
target_compile_definitions(xenithium-test-engram-graft-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# ---- gpu ---------------------------------------------------------------------------------------------------------------
xenithium_test(l0 GPU TIMEOUT 120 LIBS xenithium_rt)
xenithium_test(kernels GPU LIBS xenithium_kernels)
xenithium_test(w4kn GPU LIBS xenithium_kernels)  # onednn-refactor: the kn-layout decode GEMM vs w4a16_gemm_rows
xenithium_test(head GPU LIBS xenithium_kernels)
xenithium_test(moe GPU LIBS xenithium_kernels)
xenithium_test(gdn GPU LIBS xenithium_kernels)
xenithium_test(qsa GPU LIBS xenithium_kernels)
set(_xen_gpu_excl "")
if(NOT XENITHIUM_BUILD_GPU_TESTS)
  set(_xen_gpu_excl EXCLUDE_FROM_ALL)
endif()
# Real trained weights and both reserved B60s are required; not a default ctest.
add_executable(xenithium-check-trained-qsa-storage ${_xen_gpu_excl} check_trained_qsa_storage.cpp)
xenithium_sycl(xenithium-check-trained-qsa-storage)
target_link_libraries(xenithium-check-trained-qsa-storage PRIVATE xenithium_arch)
# XRV replay of the trained QSA decode score stage: the FMA reference vs the XMX scorer (XEN_QSA_XMX_SCORE) on fixed inputs,
# timing + top-512 identity against an fp64 CPU reference (exit 1 on a selection mismatch beyond near ties). Not a default ctest.
add_executable(xenithium-xrv-qsa-trained-score ${_xen_gpu_excl} xrv_qsa_trained_score.cpp)
xenithium_sycl(xenithium-xrv-qsa-trained-score)
target_link_libraries(xenithium-xrv-qsa-trained-score PRIVATE xenithium_kernels)
xenithium_test(gqa GPU LIBS xenithium_kernels)
xenithium_test(tqsa-accept GPU LIBS xenithium_kernels)  # XEN_ACCEPT_BATCH: batched == per-segment accept, byte for byte
xenithium_test(gqa128 GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(gqa-flint GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(moe-aff GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(dflash GPU LIBS xenithium_kernels xenithium_arch)  # + DFlashConfig::load on tests/data/qwen4/dflash2
target_compile_definitions(xenithium-test-dflash PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(ple GPU LIBS xenithium_kernels)
xenithium_test(lora GPU LIBS xenithium_arch)  # LoRA deltas: lora_apply vs the host reference through the loaded adapter, zero-adapter invariance, the guards
xenithium_test(lora-epilogue GPU LIBS xenithium_kernels)  # LoRA delta epilogues: dense_gemm_bf16_out / dense_gemm_accum / pf_dense_accum vs dense_gemm + host accum (windows, scales, guards, contracts)
xenithium_test(wire GPU LIBS xenithium_kernels)  # the two-card sums' bits for every row count and slot width
set_tests_properties(wire PROPERTIES SKIP_RETURN_CODE 77)  # one GPU visible: skipped
xenithium_test(rows16 GPU LIBS xenithium_kernels)  # the 16-row kernel shape keeps every row's bits
xenithium_test(vision GPU TIMEOUT 900 LIBS xenithium_arch)  # the encoder kernels + the vision tower vs the reference
target_compile_definitions(xenithium-test-vision PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(vision-model GPU TIMEOUT 900 LIBS xenithium_arch xenithium_text)  # the 27B's M-RoPE (decode == prefill after images, snapshots)
target_compile_definitions(xenithium-test-vision-model PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(autoround GPU LIBS xenithium_quant_gpu xenithium_quant)

# c220 m2-loader: the ds41 loader (converted format -> buffers, host dequant, sha256): hand-built matrices, a synthetic directory with every refusal,
# and (when the converted layers 0 / 2 + head are on this machine, DS41_LOADER_DIRS) the real data against tests/data/ds41/loader_golden.tsv
xenithium_test(ds41-loader SOURCE host/ds41_loader.cpp TIMEOUT 900 LIBS xenithium_model)
target_compile_definitions(xenithium-test-ds41-loader PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# c220 m3-runtime: the ds41 kernels' host emulation tests, now built here (they were standalone scripts, src/arch/ds41/*_check.sh / attn_build.sh):
# hc / router / moe run the kernels' portable bodies against the M1 host refs, attn runs the attention CPU path against the refs. Host only.
foreach(t hc router moe attn)
  xenithium_test(ds41-${t} SOURCE ../src/arch/ds41/${t}_test.cpp LIBS xenithium_model)
  target_include_directories(xenithium-test-ds41-${t} PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src)
  target_compile_options(xenithium-test-ds41-${t} PRIVATE -ffp-contract=off -Wno-overriding-option)
endforeach()
# M4 attn-slm: the 64-key core tile re-tiled to two 32-key sub-tiles (SLM 84 -> 52 KiB), bitwise against the old phases (host only)
xenithium_test(ds41-attn-slm-bits SOURCE ds41_attn_slm_bits.cpp)
target_include_directories(xenithium-test-ds41-attn-slm-bits PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src)
target_compile_options(xenithium-test-ds41-attn-slm-bits PRIVATE -ffp-contract=off -Wno-overriding-option)
# the ds41 runtime: VRAM plan, allocator helpers, expert re-pack into the kernels' tile layout, upload of the converted layers on HostAllocator under a byte budget
xenithium_test(ds41-runtime SOURCE ../src/arch/ds41/runtime_test.cpp TIMEOUT 900 LIBS xenithium_model)
target_include_directories(xenithium-test-ds41-runtime PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src/arch/ds41)
target_compile_definitions(xenithium-test-ds41-runtime PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# c220 m7: the 3-stage x 2-card pipeline (expert pool + hot cache, stage hand-off, KV per stage, --plan numbers) and its host emulation of a 6-layer model vs the single-stage path, bit for bit
xenithium_test(ds41-pipeline SOURCE ../src/arch/ds41/pipeline_test.cpp TIMEOUT 900 LIBS xenithium_model)
target_include_directories(xenithium-test-ds41-pipeline PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src/arch/ds41)
target_compile_options(xenithium-test-ds41-pipeline PRIVATE -ffp-contract=off -Wno-overriding-option)
target_compile_definitions(xenithium-test-ds41-pipeline PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# c220 m5 id-range: the global range of every ds41 launch for the design shapes (1M contexts, 8 slots, 64K-row chunks) against INT_MAX
# (icpx's default -fsycl-id-queries-range=int) and the Level Zero group limit; the sources and build flags match the model. Host only.
xenithium_test(ds41-head-q8-layout SOURCE host/ds41_head_q8_layout.cpp LIBS xenithium_model)
target_include_directories(xenithium-test-ds41-head-q8-layout PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src/kernels)
# c793 XEN_DS41_PF_SKIP: the prompt-chunk layer skipping never leaves a read row depending on an uncomputed one (host only).
xenithium_test(ds41-pf-skip SOURCE host/ds41_pf_skip.cpp)
target_include_directories(xenithium-test-ds41-pf-skip PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41)
# c829: the bridge's PF_SKIP cone x prefix cache: a snapshot of a prompt of length N continues only prompts at least N long (host only).
xenithium_test(ds41-bridge-snap SOURCE host/ds41_bridge_snap.cpp)
target_include_directories(xenithium-test-ds41-bridge-snap PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41)
xenithium_test(ds41-launch-sizes SOURCE host/ds41_launch_sizes.cpp LIBS xenithium_model)
target_include_directories(xenithium-test-ds41-launch-sizes PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src/kernels)
target_compile_definitions(xenithium-test-ds41-launch-sizes PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# c220 m7 attn: contraction guard. icpx turned -ffp-contract=off back on through -fp-model=precise (device code then used the hardware mad in the attention
# phases); src/arch/ds41/attn_fp.hpp pins it off with a pragma. Built with the effective device flag (-ffp-contract=on); compares the phase functions bit by bit
# with a volatile-product reference. tests/ds41_attn_contract_build.sh also builds the canary (contraction on) that must differ. Host only.
xenithium_test(ds41-attn-contract SOURCE ds41_attn_contract.cpp)
target_include_directories(xenithium-test-ds41-attn-contract PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src)
target_compile_options(xenithium-test-ds41-attn-contract PRIVATE -ffp-contract=on -fno-fast-math -march=native -Wno-overriding-option)

# c220 m7 comp-proj: the compressor projections stay fp32 for ratio > 1 (device GEMM order vs exact; policy). Host only.
xenithium_test(ds41-comp-proj SOURCE ds41_comp_proj.cpp)
target_include_directories(xenithium-test-ds41-comp-proj PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src)
target_compile_options(xenithium-test-ds41-comp-proj PRIVATE -ffp-contract=off -Wno-overriding-option)

# =====================================================================================================================
# job 45-ds41-host-layers / sub-7 — ctest integration for the ds41 gates. Registers the m8-local gates (sub-3 engram,
# sub-4 candidate indexer, sub-5 mtp, sub-6 chunked prefill) from the sources that are in the tree, and puts the
# `ds41` label on every ds41 gate beside the host/gpu label xenithium_test() gives it: `ctest -L ds41` and
# `ctest -R ds41` then select the same set, and scripts/test.sh still runs -L host and -L gpu exactly as before.
# New gates belong ABOVE this include; xenithium_test() labels them wherever they are.
include(${CMAKE_CURRENT_SOURCE_DIR}/ds41_ctest.cmake)

# c360 ds41-ready: DeepSeek-V4.1 chat format (template + DSML parser) against DeepSeek's own encoder (tests/data/ds41/gen_chat_golden.py), and the Engram flow
# compact IQ experts: dequantisation / row dots vs the ggml library (vectors made on the fly, SKIPs without the library) and the expert upload gate (synthetic files)
xenithium_test(ds41-iq-host SOURCE ds41_iq_host_test.cpp)
# c694: decode step graph host rules (env switch, width buckets, dynamic group math)
xenithium_test(ds41-step-graph SOURCE ds41_step_graph_test.cpp)
target_include_directories(xenithium-test-ds41-step-graph PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src)
target_include_directories(xenithium-test-ds41-iq-host PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels)
target_compile_options(xenithium-test-ds41-iq-host PRIVATE -ffp-contract=off -fno-fast-math)
target_compile_definitions(xenithium-test-ds41-iq-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(ds41-iq-experts SOURCE ds41_iq_experts_test.cpp LIBS xenithium_model)
# c686 EP4: the host half of the all-cards MoE runner (tools/ds41_m3/ep4_runner.hpp): slice geometry, the peer-exchange rule, and bit identity of
# the IQ row slices + host exchange gathers against a one-card reference (the engine's portable IQ row dot). No SYCL.
xenithium_test(ds41-ep4 SOURCE ds41_ep4_test.cpp)
target_include_directories(xenithium-test-ds41-ep4 PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/tools/ds41_m3)
target_compile_options(xenithium-test-ds41-ep4 PRIVATE -ffp-contract=off -fno-fast-math)
# c706 EP4 device-side exchange: the flag protocol and the daemon of tools/ds41_m3/ep4_devx.hpp against simulated cards (no SYCL).
xenithium_test(ds41-ep4-devx SOURCE ds41_ep4_devx_test.cpp)
target_include_directories(xenithium-test-ds41-ep4-devx PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/tools/ds41_m3)
# c693 TP4 dense trunk: host slice geometry, transport/topology rule, row-sliced GEMV/router/shared/hc bit identity. No SYCL.
xenithium_test(ds41-tp4 SOURCE ds41_tp4_test.cpp LIBS xenithium_util)
target_include_directories(xenithium-test-ds41-tp4 PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_options(xenithium-test-ds41-tp4 PRIVATE -ffp-contract=off -fno-fast-math)
# c721: host model of the peer collectives' flag + double-buffer protocol (threads, no SYCL), and the 4-way rank rule
xenithium_test(ds41-c726-mailbox SOURCE ds41_c726_mailbox_test.cpp)
target_include_directories(xenithium-test-ds41-c726-mailbox PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_options(xenithium-test-ds41-c726-mailbox PRIVATE -ffp-contract=off -fno-fast-math)
# c765: no multi-item ESIMD kernel under src/arch/ds41 or tools/ds41_serve launched over a plain sycl::range (DPC++ range rounding broke the exchange kernels). Reads the sources; no SYCL.
xenithium_test(ds41-c765-no-rounded-esimd SOURCE ds41_c765_no_rounded_esimd_test.cpp)
xenithium_test(ds41-tp4-peer-model SOURCE ds41_tp4_peer_model_test.cpp)
target_include_directories(xenithium-test-ds41-tp4-peer-model PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_include_directories(xenithium-test-ds41-iq-experts PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src)
target_compile_options(xenithium-test-ds41-iq-experts PRIVATE -ffp-contract=off)
# the bridge to the DeepSeek engine process (tools/ds41_serve): requests, streaming, cancel, errors over a fake engine on loopback
xenithium_test(remote-gen-engine TIMEOUT 120 LIBS xenithium_model Threads::Threads)
# the deepseek41 serving adapter: option refusals, --plan numbers, and (c681) the bridge backend behind XEN_DS41_ENGINE
xenithium_test(ds41-serve-skeleton SOURCE ds41_serve_skeleton.cpp LIBS xenithium_model)
target_include_directories(xenithium-test-ds41-serve-skeleton PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41)
target_compile_definitions(xenithium-test-ds41-serve-skeleton PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# DeepSeek through B-Line's server, host only: real tokenizer + dsv41 chat format + RemoteGenEngine + a fake engine process (SKIPs without the 1214 tokenizer.json)
xenithium_test(ds41-bridge-e2e SOURCE test_ds41_bridge_e2e.cpp TIMEOUT 300 LIBS xenithium_serve xenithium_model Threads::Threads)
target_compile_definitions(xenithium-test-ds41-bridge-e2e PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# the DeepSeek engine process's pure-host core (request parsing, sampling, stop rules, report shapes; tools/ds41_serve)
xenithium_test(ds41-serve-core SOURCE ../tools/ds41_serve/ds41_1214_selftest.cpp)
target_include_directories(xenithium-test-ds41-serve-core PRIVATE ${PROJECT_SOURCE_DIR}/tools/ds41_serve)
# c762: the DSML call constraint (tool_choice required / named for DeepSeek) on the real 1214 tokenizer (SKIPs without it)
# c792: end-of-reply ids of a model folder (the DeepSeek-1214 replies-run-to-length blocker), real 1214 tokenizer (SKIPs without it)
xenithium_test(eos-resolve SOURCE test_eos_resolve.cpp LIBS xenithium_text)
xenithium_test(graph-policy SOURCE test_graph_policy.cpp)
xenithium_test(dsml-constraint SOURCE test_dsml_constraint.cpp TIMEOUT 300 LIBS xenithium_text)
# c762: the DeepSeek engine process's constrained pick (tools/ds41_serve/ds41_constrain.hpp), host only
xenithium_test(ds41-constrain-pick SOURCE test_ds41_constrain_pick.cpp LIBS xenithium_util)
xenithium_test(ds41-chat-dsv41 SOURCE test_chat_dsv41.cpp LIBS xenithium_text)
# Muse-Glimmer: the recipient-message output parser, host only
xenithium_test(chat-muse SOURCE test_chat_muse.cpp LIBS xenithium_text)
# Hy4.1-flash: the output parser and the effort words, host only
xenithium_test(chat-hy41 SOURCE test_chat_hy41.cpp LIBS xenithium_text)
xenithium_test(chat-ling33 SOURCE test_chat_ling33.cpp LIBS xenithium_text)
target_compile_definitions(xenithium-test-ds41-chat-dsv41 PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# c733 / c738: one-card identity gate + microbenchmark of the decode attention kernels (bf16 pool only in this tree) (GPU label)
xenithium_test(ds41-attn-dec-bench GPU SOURCE ds41_attn_dec_bench.cpp LIBS xenithium_ds41)
target_compile_options(xenithium-test-ds41-attn-dec-bench PRIVATE -ffp-contract=off -fno-fast-math)
# c749: rollback plan (ring + compressor restore), spec_decode / spec_accept arithmetic + stop handling, greedy-pick merge tie rule. No SYCL.
xenithium_test(ds41-spec-host SOURCE ds41_spec_host.cpp)
target_include_directories(xenithium-test-ds41-spec-host PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/tools)
xenithium_test(ds41-dspark-kv-host SOURCE test_ds41_dspark_kv_host.cpp LIBS xenithium_model)
target_include_directories(xenithium-test-ds41-dspark-kv-host PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src)
target_compile_options(xenithium-test-ds41-dspark-kv-host PRIVATE -ffp-contract=off -Wno-overriding-option)
# c764: the step bridge (B-Line BatchEngine -> RemoteStepModel -> /v1/sm/* -> StepServer) over a toy engine, loopback only
xenithium_test(ds41-step-bridge-host SOURCE ds41_step_bridge_host.cpp LIBS xenithium_serve xenithium_model)
xenithium_test(ds41-gumbel-host SOURCE ds41_gumbel_host.cpp)  # c810: the cards' Gumbel-max pick keeps the target's distribution under chains / trees
target_include_directories(xenithium-test-ds41-gumbel-host PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/tools)
xenithium_test(hybrid-engine-host SOURCE hybrid_engine_host.cpp)  # c810: HybridEngine routing
xenithium_test(ds41-tree-host SOURCE ds41_tree_host.cpp LIBS xenithium_model)  # c774: draft trees (layout, walk, best-first, trunk bookkeeping sim, Engram path ids, spec loop)
target_include_directories(xenithium-test-ds41-tree-host PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/tools)
# c749: fused rollback kernel vs plain copies, real row sizes, one card
xenithium_test(ds41-rollback-card GPU TIMEOUT 300 SOURCE ds41_rollback_card.cpp)
target_include_directories(xenithium-test-ds41-rollback-card PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
# c749: head pick kernel vs the host argmax rule, one card
xenithium_test(ds41-headpick-card GPU TIMEOUT 300 SOURCE ds41_headpick_card.cpp)
target_include_directories(xenithium-test-ds41-headpick-card PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
# c754: one-card accuracy gate + timing of the DPAS split-K MLA decode attention (attn_core_mla) vs attn_core_dec (GPU label)
xenithium_test(ds41-attn-mla-bench GPU SOURCE ds41_attn_mla_bench.cpp LIBS xenithium_ds41)
target_compile_options(xenithium-test-ds41-attn-mla-bench PRIVATE -ffp-contract=off -fno-fast-math)
# c840: one-card bench + bit-identity gate for the dense trunk XMX GEMM tiles (row tile 32/64/96, column tile 1/2/4, k batch 16/32) at the TP4 prompt-chunk shapes (GPU label)
xenithium_test(ds41-trunk-xmx-bench GPU TIMEOUT 900 SOURCE ds41_trunk_xmx_bench.cpp LIBS xenithium_ds41_xl)
target_compile_options(xenithium-test-ds41-trunk-xmx-bench PRIVATE -ffp-contract=off -fno-fast-math)
# c840: one-card gate + bench for the XMX prompt attention core (attn_core_xmx.cpp, XEN_DS41_CORE_XMX=1) vs the scalar fast core (GPU label)
xenithium_test(ds41-core-xmx-card GPU TIMEOUT 1800 SOURCE ds41_core_xmx_card_test.cpp LIBS xenithium_ds41)
target_compile_options(xenithium-test-ds41-core-xmx-card PRIVATE -ffp-contract=off -fno-fast-math)
# c840: one-card gate + bench for the XMX indexer score (idx_xmx.cpp, XEN_DS41_IDX_XMX=1) vs the scalar fast kernel (GPU label)
xenithium_test(ds41-idx-xmx-card GPU TIMEOUT 1800 SOURCE ds41_idx_xmx_card_test.cpp LIBS xenithium_ds41)
target_compile_options(xenithium-test-ds41-idx-xmx-card PRIVATE -ffp-contract=off -fno-fast-math)

xenithium_test(nemotron-h-host SOURCE nemotron_h_host.cpp LIBS xenithium_model xenithium_util)
xenithium_test(nemotron-h-prefix GPU TIMEOUT 600 LIBS xenithium_arch xenithium_serve)
target_link_options(xenithium-test-nemotron-h-prefix PRIVATE -fiopenmp)
set_tests_properties(nemotron-h-prefix PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
target_include_directories(xenithium-test-nemotron-h-host PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)

xenithium_test(dory2-host SOURCE dory2_host.cpp LIBS xenithium_model xenithium_util xenithium_engram_graft)
target_include_directories(xenithium-test-dory2-host PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)

xenithium_test(hy41-host SOURCE hy41_host.cpp LIBS xenithium_model xenithium_util)
target_include_directories(xenithium-test-hy41-host PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
xenithium_test(ling33-host SOURCE test_ling33_host.cpp LIBS xenithium_model xenithium_util Threads::Threads)
target_include_directories(xenithium-test-ling33-host PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
xenithium_test(ling33-pack-host SOURCE test_ling33_pack_host.cpp LIBS xenithium_model xenithium_util Threads::Threads)
target_include_directories(xenithium-test-ling33-pack-host PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)

xenithium_test(suffix-drafter-v5-host SOURCE test_suffix_drafter_v5_host.cpp LIBS xenithium_serve xenithium_util)
target_include_directories(xenithium-test-suffix-drafter-v5-host PRIVATE ${PROJECT_SOURCE_DIR}/include)

xenithium_test(ze-tree-exactness-host SOURCE test_ze_tree_exactness_host.cpp LIBS xenithium_util)
target_include_directories(xenithium-test-ze-tree-exactness-host PRIVATE ${PROJECT_SOURCE_DIR}/include)

xenithium_test(vit-cpu-fallback-host SOURCE test_vit_cpu_fallback_host.cpp LIBS Threads::Threads)

xenithium_test(dspine2-host SOURCE test_dspine2_host.cpp LIBS xenithium_model xenithium_util)
target_include_directories(xenithium-test-dspine2-host PRIVATE ${PROJECT_SOURCE_DIR}/include)

xenithium_test(page-cache-host SOURCE test_page_cache_host.cpp LIBS xenithium_util)
target_include_directories(xenithium-test-page-cache-host PRIVATE ${PROJECT_SOURCE_DIR}/include)

# the never-OOM tiered dynamic memory governor: the whole GREEN/YELLOW/ORANGE/RED decision table, hysteresis,
# env overrides and the hook/stats contract, on a CPU-only host (no SYCL, no Level Zero)
xenithium_test(never-oom-host SOURCE test_never_oom_host.cpp LIBS xenithium_util Threads::Threads)
target_include_directories(xenithium-test-never-oom-host PRIVATE ${PROJECT_SOURCE_DIR}/include)

xenithium_test(hy41-adaptive-verify-host SOURCE test_hy41_adaptive_verify_host.cpp LIBS xenithium_util)
target_include_directories(xenithium-test-hy41-adaptive-verify-host PRIVATE ${PROJECT_SOURCE_DIR}/include)

# Issue #156: the opt-in --qwen4-loopfix degenerate-head mask (layer 39 o_proj, heads 9 and 12): the
# masked deep copy zeroes exactly the two heads' columns, leaves every other byte alone, never writes
# the source, and fails closed on any other geometry / format. Pure host (no SYCL).
xenithium_test(qwen4-loopfix-host)

# Opt-in --script-filter foreign-script logit filter (ScriptGuard clean port): pure header test + the
# real CLI/env parser and core::Sampler wiring (off / auto / ban-cjk), pure CPU.
xenithium_test(script-guard-host)
xenithium_test(script-filter-cli-host TIMEOUT 120 LIBS xenithium_serve)
target_sources(xenithium-test-script-filter-cli-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
target_include_directories(xenithium-test-script-filter-cli-host PRIVATE ${PROJECT_SOURCE_DIR}/include)

# Clean-room Xing4.1-Flash compatibility scaffolding (arch_xing41 + IndexShare scheduler + VRAM planner):
# CPU-tested host modules, live weight verification pending. The xing41/ folder keeps the staged files
# byte-for-byte; these gates compile them directly with the host flags and run them from xing41/.
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/empty-sysfs)
add_executable(xenithium-test-xing41-arch ../xing41/tests/test_arch_xing41.cpp ../xing41/arch_xing41.cpp)
add_executable(xenithium-test-xing41-indexshare ../xing41/tests/test_indexshare.cpp ../xing41/arch_xing41.cpp)
add_executable(xenithium-test-xing41-vram-plan ../xing41/tests/test_vram_planner.cpp ../xing41/arch_xing41.cpp ../xing41/vram_planner.cpp)
add_executable(xenithium-test-xing41-chat-template ../xing41/tests/test_chat_template.cpp ../xing41/arch_xing41.cpp)
foreach(_xt xing41-arch xing41-indexshare xing41-vram-plan xing41-chat-template)
  xenithium_host(xenithium-test-${_xt})
  target_include_directories(xenithium-test-${_xt} PRIVATE ${PROJECT_SOURCE_DIR}/xing41)
endforeach()
add_test(NAME xing41-arch COMMAND xenithium-test-xing41-arch config.json WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/xing41)
add_test(NAME xing41-indexshare COMMAND xenithium-test-xing41-indexshare config.json WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/xing41)
add_test(NAME xing41-vram-plan COMMAND xenithium-test-xing41-vram-plan config.json WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/xing41)
add_test(NAME xing41-chat-template COMMAND xenithium-test-xing41-chat-template config.json chat_template.jinja WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/xing41)
set_tests_properties(xing41-arch xing41-indexshare xing41-vram-plan xing41-chat-template PROPERTIES LABELS host TIMEOUT 60
  ENVIRONMENT "BLINE_SYSFS=${CMAKE_BINARY_DIR}/empty-sysfs;ZE_AFFINITY_MASK=")
find_program(XING41_PYTHON3 python3)
if(XING41_PYTHON3)
  execute_process(COMMAND ${XING41_PYTHON3} -c "import jinja2" RESULT_VARIABLE _xing41_jinja_rc OUTPUT_QUIET ERROR_QUIET)
  if(_xing41_jinja_rc EQUAL 0)
    add_test(NAME xing41-chat-template-py COMMAND ${XING41_PYTHON3} tests/check_chat_template.py .
             WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/xing41)
    set_tests_properties(xing41-chat-template-py PROPERTIES LABELS host TIMEOUT 60
      ENVIRONMENT "BLINE_SYSFS=${CMAKE_BINARY_DIR}/empty-sysfs;ZE_AFFINITY_MASK=")
  endif()
endif()

xenithium_test(hybrid-kv-host SOURCE test_hybrid_kv_host.cpp LIBS xenithium_model xenithium_util)
target_include_directories(xenithium-test-hybrid-kv-host PRIVATE ${PROJECT_SOURCE_DIR}/include)

xenithium_test(hy41-sparse-reuse-host SOURCE test_hy41_sparse_reuse_host.cpp LIBS xenithium_util)
xenithium_test(hy41-scratch-arena-host SOURCE test_hy41_scratch_arena_host.cpp LIBS xenithium_util)
target_include_directories(xenithium-test-hy41-scratch-arena-host PRIVATE ${PROJECT_SOURCE_DIR}/include)
xenithium_test(hadamard-weight-host SOURCE test_hadamard_weight_host.cpp LIBS xenithium_model xenithium_hy41_cpu_moe xenithium_util Threads::Threads)
target_include_directories(xenithium-test-hadamard-weight-host PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_include_directories(xenithium-test-hy41-sparse-reuse-host PRIVATE ${PROJECT_SOURCE_DIR}/include)

xenithium_test(bcs-cold-stream-host SOURCE test_bcs_cold_stream_host.cpp LIBS xenithium_util)
xenithium_test(hy41-dyn-cache-host SOURCE test_hy41_dyn_cache_host.cpp LIBS xenithium_hy41_cpu_moe)
xenithium_test(hy41-host-ar-host SOURCE test_hy41_host_ar_host.cpp LIBS xenithium_hy41_cpu_moe Threads::Threads)
target_include_directories(xenithium-test-hy41-host-ar-host PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_include_directories(xenithium-test-bcs-cold-stream-host PRIVATE ${PROJECT_SOURCE_DIR}/include)
xenithium_test(hy41-cold-fastpath-host SOURCE test_hy41_cold_fastpath_host.cpp LIBS xenithium_hy41_cpu_moe Threads::Threads)
target_include_directories(xenithium-test-hy41-cold-fastpath-host PRIVATE ${PROJECT_SOURCE_DIR}/include)

xenithium_test(hy41-p0-graph-bucket-host SOURCE test_hy41_p0_graph_bucket_host.cpp LIBS xenithium_util)
target_include_directories(xenithium-test-hy41-p0-graph-bucket-host PRIVATE ${PROJECT_SOURCE_DIR}/include)

xenithium_test(hy41-p2p-v2-gpu GPU SOURCE test_hy41_p2p_v2_gpu.cpp TIMEOUT 300 LIBS xenithium_arch xenithium_rt xenithium_model Threads::Threads)
target_include_directories(xenithium-test-hy41-p2p-v2-gpu PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_options(xenithium-test-hy41-p2p-v2-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen)
target_link_options(xenithium-test-hy41-p2p-v2-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})
xenithium_test(hy41-p4-mla-nh-gpu GPU SOURCE test_hy41_p4_mla_nh_gpu.cpp TIMEOUT 300 LIBS xenithium_arch xenithium_rt xenithium_model Threads::Threads)
target_include_directories(xenithium-test-hy41-p4-mla-nh-gpu PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_options(xenithium-test-hy41-p4-mla-nh-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen)
target_link_options(xenithium-test-hy41-p4-mla-nh-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})

xenithium_test(hy41-p4-b2-idx-gpu GPU SOURCE test_hy41_p4_b2_idx_gpu.cpp TIMEOUT 300 LIBS xenithium_arch xenithium_rt xenithium_model Threads::Threads)
target_include_directories(xenithium-test-hy41-p4-b2-idx-gpu PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_options(xenithium-test-hy41-p4-b2-idx-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen)
target_link_options(xenithium-test-hy41-p4-b2-idx-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})

xenithium_test(hy41-p5b-route-scatter-gpu GPU SOURCE test_hy41_p5b_route_scatter_gpu.cpp TIMEOUT 300 LIBS xenithium_arch xenithium_rt xenithium_model Threads::Threads)
target_include_directories(xenithium-test-hy41-p5b-route-scatter-gpu PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_options(xenithium-test-hy41-p5b-route-scatter-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen)
target_link_options(xenithium-test-hy41-p5b-route-scatter-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})

xenithium_test(hy41-nvfp4-dense-gpu GPU SOURCE test_hy41_nvfp4_dense_gpu.cpp TIMEOUT 300 LIBS xenithium_arch xenithium_rt xenithium_model Threads::Threads)
target_include_directories(xenithium-test-hy41-nvfp4-dense-gpu PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_options(xenithium-test-hy41-nvfp4-dense-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen)
target_link_options(xenithium-test-hy41-nvfp4-dense-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})

xenithium_test(hy41-shared-kv-verify-gpu GPU SOURCE test_hy41_shared_kv_verify_gpu.cpp TIMEOUT 300 LIBS xenithium_arch xenithium_rt xenithium_model Threads::Threads)
target_include_directories(xenithium-test-hy41-shared-kv-verify-gpu PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_options(xenithium-test-hy41-shared-kv-verify-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen)
target_link_options(xenithium-test-hy41-shared-kv-verify-gpu PRIVATE -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg" -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS})
