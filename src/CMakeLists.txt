# The engine's libraries, in layer order (a layer links only the ones above it):
#
#   xenithium_util        JSON, HTTP client helpers, image input (PNG / JPEG / data URLs), card specs host
#   xenithium_text        tokenizer, Unicode, Jinja, chat formats + parsers            host
#   xenithium_serve       core (engine interface, batch engine, sampler) + HTTP server host
#   xenithium_eval        log-prob records, the KL gate                                 host
#   xenithium_pack        weight packers + exact host references (src/kernels)          host
#   xenithium_model       checkpoint, config, placement, the arch registry + HOST arch code   host
#   xenithium_rt          Level Zero devices, queues, the two-card fabric               SYCL
#   xenithium_kernels(_xl) the kernels (src/kernels/CMakeLists.txt)                     SYCL
#   xenithium_arch        DEVICE arch code: loaders, each arch's Model                  SYCL
#   xenithium_gpu_engine  SERVE arch code: StepModel adapters + serving backends        SYCL
#   xenithium_quant(_gpu) the offline bake's calibration and AutoRound                  host / SYCL
#
# Archs contribute their sources through src/arch/<id>/sources.cmake (cmake/Xenithium.cmake: xenithium_arch_sources).
# Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).

option(XENITHIUM_EXPERIMENTAL_FITQ2 "Build the experimental FITQ 2.0 manifest/decoder backend" OFF)
option(XENITHIUM_NEMOCHONK "Build the experimental dual-B60 NemoChonk Preview runtime" OFF)
set(XENITHIUM_ARCHS common qwen38 qwen35 llama flint deepseek41 ds41 muse nemo inkling2 nemotron_h dory2 hy41 ling33 CACHE INTERNAL "arch modules under src/arch/")
if(XENITHIUM_NEMOCHONK)
  list(APPEND XENITHIUM_ARCHS nemochonk)
  set_property(SOURCE model/registry.cpp serve/registry.cpp APPEND PROPERTY COMPILE_DEFINITIONS XENITHIUM_NEMOCHONK)
endif()
foreach(arch IN LISTS XENITHIUM_ARCHS)
  include(arch/${arch}/sources.cmake)
endforeach()

# ---- host libraries --------------------------------------------------------------------------------------------------
add_library(xenithium_util STATIC util/json.cpp util/http.cpp util/image.cpp util/image_png.cpp util/image_jpeg.cpp
            util/fetch.cpp util/tls.cpp util/video.cpp util/cards.cpp util/transport.cpp util/page_cache.cpp
            util/memory_governor.cpp)  # media URLs (https by the system's OpenSSL, loaded with dlopen); the never-OOM memory governor
xenithium_host(xenithium_util)
target_link_libraries(xenithium_util PUBLIC ${CMAKE_DL_LIBS})

add_library(xenithium_text STATIC
  text/tokenizer.cpp text/unicode.cpp text/json_constraint.cpp text/json_regex.cpp text/jinja.cpp text/chat_registry.cpp
  text/chat/nemochonk.cpp text/chat/request.cpp text/chat/template_qwen38.cpp text/chat/template_qwen4.cpp text/chat/template_nanbeige.cpp text/chat/template_flint.cpp text/chat/template_dsv41.cpp
  text/chat/parse_args.cpp text/chat/parser_qwen3.cpp text/chat/parser_glm47.cpp text/chat/parser_dsv41.cpp text/chat/parser_muse.cpp text/chat/parser_inkling.cpp text/chat/parser_ling33.cpp text/chat/formats.cpp)
xenithium_host(xenithium_text)
target_link_libraries(xenithium_text PUBLIC xenithium_util)

add_library(xenithium_serve STATIC core/engine.cpp core/sampler.cpp core/stub_engine.cpp core/suffix_drafter.cpp core/batch_engine.cpp server/http.cpp server/server.cpp
            server/placeholder_literals.cpp server/responses.cpp server/messages.cpp)  # /v1/responses, /v1/messages
xenithium_host(xenithium_serve)
target_link_libraries(xenithium_serve PUBLIC xenithium_text Threads::Threads)

add_library(xenithium_eval STATIC eval/logprobs.cpp eval/reference.cpp)
xenithium_host(xenithium_eval)
target_link_libraries(xenithium_eval PUBLIC xenithium_util)

add_library(xenithium_model STATIC
  model/checkpoint.cpp model/adapter.cpp model/bulk_read.cpp model/row_reader.cpp model/route_counts.cpp model/route_record.cpp model/placement.cpp model/config.cpp model/registry.cpp model/vision.cpp
  core/remote_gen_engine.cpp  # c681: the bridge to the DeepSeek engine process (host only; the ds41 serving backend builds it, so it lives here, not in xenithium_serve)
  core/remote_step_model.cpp  # c764: the step bridge (B-Line's BatchEngine drives the DeepSeek engine process slot by slot; host only, same reason)
  model/kv_spill.cpp  # the Tier-2 KV spill store (plain file I/O; include/xenithium/model/kv_spill.hpp)
  ${XENITHIUM_ARCH_HOST})
xenithium_host(xenithium_model)
target_link_libraries(xenithium_model PUBLIC xenithium_util xenithium_pack Threads::Threads)

if(XENITHIUM_EXPERIMENTAL_FITQ2)
  add_library(xenithium_fitq2 STATIC fitq2/manifest.cpp fitq2/decode.cpp)
  xenithium_host(xenithium_fitq2)
  target_link_libraries(xenithium_fitq2 PUBLIC xenithium_model xenithium_util xenithium_pack)
endif()
# ds41 host sources (device_weights.hpp -> iq_experts.hpp) include the kernels' portable bodies as "ds41/iqk_body.hpp"
target_include_directories(xenithium_model PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/kernels)

# v1.5 clean-room Apache-2.0 cross-model Engram graft host core (UTF-8 suffix bridge, slot tracker, Layer-1 RowCache store, adapter loader)
add_library(xenithium_engram_graft STATIC
  engram_graft/utf8_bridge.cpp
  engram_graft/graft_plan.cpp
  engram_graft/graft_adapter.cpp
  engram_graft/slot_tracker.cpp)
xenithium_host(xenithium_engram_graft)
target_include_directories(xenithium_engram_graft PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(xenithium_engram_graft PUBLIC xenithium_model xenithium_text Threads::Threads)

# ---- device libraries ------------------------------------------------------------------------------------------------
add_library(xenithium_rt STATIC rt/l0.cpp rt/device.cpp rt/fabric.cpp rt/card.cpp rt/bcs_cold_stream.cpp)
xenithium_sycl(xenithium_rt)
target_link_libraries(xenithium_rt PUBLIC xenithium_util Threads::Threads)

add_subdirectory(kernels)

add_library(xenithium_engram_graft_gpu STATIC engram_graft/graft_layer.cpp)
xenithium_sycl(xenithium_engram_graft_gpu)
target_include_directories(xenithium_engram_graft_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(xenithium_engram_graft_gpu PUBLIC xenithium_engram_graft xenithium_rt xenithium_kernels Threads::Threads)

add_library(xenithium_ds41_vision STATIC vision/ds41_vision.cpp)
xenithium_sycl(xenithium_ds41_vision)
target_include_directories(xenithium_ds41_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(xenithium_ds41_vision PUBLIC xenithium_rt xenithium_model xenithium_kernels xenithium_kernels_xl Threads::Threads)

add_library(xenithium_hy41_vision STATIC vision/hy41_vision.cpp)
xenithium_sycl(xenithium_hy41_vision)
target_include_directories(xenithium_hy41_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(xenithium_hy41_vision PUBLIC xenithium_rt xenithium_model xenithium_kernels Threads::Threads)

add_library(xenithium_ling33_vision STATIC vision/ling33_vision.cpp)
xenithium_sycl(xenithium_ling33_vision)
target_include_directories(xenithium_ling33_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(xenithium_ling33_vision PUBLIC xenithium_rt xenithium_model xenithium_util Threads::Threads)

add_library(xenithium_hy41_dfly21 STATIC arch/hy41/hy41_dfly21.cpp arch/hy41/hy41_tail_v4.cpp)
xenithium_sycl(xenithium_hy41_dfly21)
target_include_directories(xenithium_hy41_dfly21 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(xenithium_hy41_dfly21 PUBLIC xenithium_rt xenithium_model xenithium_util Threads::Threads)

add_library(xenithium_hy41_cpu_moe STATIC arch/hy41/hy41_cpu_moe.cpp)
target_include_directories(xenithium_hy41_cpu_moe PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_compile_options(xenithium_hy41_cpu_moe PRIVATE -mavx2 -mfma -mf16c)
target_link_libraries(xenithium_hy41_cpu_moe PUBLIC Threads::Threads)

add_library(xenithium_hadamard STATIC kernels/gemm/hadamard.cpp)
xenithium_sycl(xenithium_hadamard)
target_include_directories(xenithium_hadamard PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(xenithium_hadamard PUBLIC xenithium_rt)

add_library(xenithium_hy41_moe_esimd STATIC arch/hy41/hy41_moe_esimd.cpp arch/hy41/hy41_iq_loader.cpp)
xenithium_sycl(xenithium_hy41_moe_esimd)
target_include_directories(xenithium_hy41_moe_esimd PUBLIC ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/arch)
target_link_libraries(xenithium_hy41_moe_esimd PUBLIC xenithium_rt xenithium_model xenithium_hadamard Threads::Threads)

add_library(xenithium_arch STATIC ${XENITHIUM_ARCH_DEVICE} load/dense_store.cpp)
xenithium_sycl(xenithium_arch)
target_link_libraries(xenithium_arch PUBLIC xenithium_rt xenithium_model xenithium_kernels xenithium_engram_graft_gpu xenithium_ds41_vision xenithium_hy41_vision xenithium_ling33_vision)

# c220 ds41: DeepSeek-V4.1 device code in ONE library: the kernels (src/kernels/ds41), the forward ops and forward skeleton, the SYCL allocator
# (src/arch/ds41/{forward*,device_alloc*}). Not linked into xenithium_arch or the server. IEEE fp32 divide and sqrt (the e4m3-scale fp4 round trip
# divides by a non power of two): the compile flags here and, because AOT picks them at link, INTERFACE link options for the executables that use it.
# Building it compiles all of that for bmg (AOT, no link of a binary, no device opened).
add_library(xenithium_ds41 STATIC
  kernels/ds41/gemv_qkv.cpp kernels/ds41/trunk_dpas.cpp kernels/ds41/hc.cpp kernels/ds41/hc_fused.cpp kernels/ds41/router.cpp kernels/ds41/moe.cpp kernels/ds41/iqk.cpp kernels/ds41/attn_prep.cpp kernels/ds41/attn_index.cpp kernels/ds41/attn_index_fast.cpp kernels/ds41/attn_core.cpp kernels/ds41/attn_core_fast.cpp kernels/ds41/attn_core_dec.cpp kernels/ds41/attn_small_dec.cpp kernels/ds41/attn_core_mla.cpp kernels/ds41/kv_fp4.cpp kernels/ds41/kv_split.cpp kernels/ds41/gemv.cpp kernels/ds41/wo_tile.cpp kernels/ds41/hc_norm_fused.cpp kernels/ds41/head_q8.cpp
  arch/ds41/forward_ops.cpp arch/ds41/forward.cpp arch/ds41/device_alloc.cpp)
xenithium_sycl(xenithium_ds41)
# Global ranges pass INT_MAX (GemmK of wq_b at 1,724 rows is 7.2e9 items; see arch/ds41/launch_sizes.hpp, tests/host/ds41_launch_sizes.cpp): 64-bit id queries,
# not icpx's default -fsycl-id-queries-range=int. kernels/ds41/id_range_guard.hpp turns a TU built without it into an error.
# m5 review: icpx device code defaults to fast math (reassociation, fma contraction, reciprocal math, flush denormals). The host golden runs contract-off,
# strict IEEE; tests/ds41_e2e_build.sh sycl-compile and tools/ds41_m2/build.sh already use these flags, but the CMake library (the one the runner links) did not.
set(XEN_DS41_FP -fno-fast-math -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
target_compile_options(xenithium_ds41 PRIVATE ${XEN_DS41_FP} -fsycl-id-queries-range=size_t)
target_link_options(xenithium_ds41 INTERFACE ${XEN_DS41_FP} -fsycl-id-queries-range=size_t)
target_include_directories(xenithium_ds41 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/kernels ${CMAKE_CURRENT_SOURCE_DIR}/arch/ds41)
target_link_libraries(xenithium_ds41 PUBLIC xenithium_rt xenithium_model)
# c681: the XMX prefill kernels of the compact IQ experts (ESIMD, dpas) need 256 GRF: their own shared library linked with -doubleGRF, as xenithium_kernels_xl
add_library(xenithium_ds41_xl SHARED kernels/ds41/iqk_xmx.cpp kernels/ds41/iq_pf_tp.cpp kernels/ds41/trunk_xmx.cpp kernels/ds41/attn_core_xmx.cpp kernels/ds41/idx_xmx.cpp)  # c763: + the grouped MoE prefill on the TP4 slices; c840: + XMX prompt attention / indexer
target_compile_options(xenithium_ds41_xl PRIVATE ${XENITHIUM_SYCL_FLAGS} ${XEN_DS41_FP} -fsycl-id-queries-range=size_t)
target_link_options(xenithium_ds41_xl PRIVATE -fsycl -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS} "-fsycl-targets=${XENITHIUM_SYCL_TARGET}"
                    "-Xsycl-target-backend=${XENITHIUM_SYCL_TARGET}" "-device ${XENITHIUM_SYCL_DEVICE} -options -doubleGRF" ${XEN_DS41_FP})
target_include_directories(xenithium_ds41_xl PUBLIC ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/kernels)
target_link_libraries(xenithium_ds41 PUBLIC xenithium_ds41_xl)

add_library(xenithium_gpu_engine STATIC ${XENITHIUM_ARCH_SERVE} serve/backend.cpp serve/registry.cpp)
xenithium_sycl(xenithium_gpu_engine)
target_link_libraries(xenithium_gpu_engine PUBLIC xenithium_arch xenithium_serve)

# ---- offline bake ----------------------------------------------------------------------------------------------------
# Calibration mix (native parquet / snappy / JSON readers), AutoRound tuning of the routed experts on the cards and / or
# the CPU, baked engine-native weights + an AutoRound export.
add_library(xenithium_quant STATIC quant/parquet.cpp quant/calib.cpp quant/autoround.cpp quant/export.cpp)
xenithium_host(xenithium_quant)
target_compile_options(xenithium_quant PRIVATE -O3)
target_link_libraries(xenithium_quant PUBLIC xenithium_text xenithium_pack Threads::Threads)  # pack: the int8-row expert bake (quantize_i8_rows)

# The AutoRound GPU worker (SYCL kernels). Precise fp and IEEE fp32 division on the device (by default device division
# is approximate even under -fp-model=precise): the quantiser's w / s must round
# like the host's, or codes flip at the boundaries.
add_library(xenithium_quant_gpu STATIC quant/autoround_gpu.cpp)
xenithium_sycl(xenithium_quant_gpu)
target_compile_options(xenithium_quant_gpu PRIVATE -O3 -fp-model=precise -foffload-fp32-prec-div)
# AOT compiles the device code when the executable links, and the division precision is chosen there: without this on
# the link line the compile flag above has no effect.
target_link_options(xenithium_quant_gpu INTERFACE -foffload-fp32-prec-div)
target_link_libraries(xenithium_quant_gpu PUBLIC xenithium_quant)

if(XENITHIUM_NEMOCHONK)
  # Verify packed expert stacks and use the Intel OpenMP runtime for the host experts.
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  target_link_libraries(xenithium_arch PUBLIC OpenSSL::Crypto)
  target_link_options(xenithium_arch INTERFACE -fiopenmp)
  target_link_libraries(xenithium_model PUBLIC OpenSSL::Crypto)
endif()
