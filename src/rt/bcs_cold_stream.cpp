// B-Line · Shared Level-Zero BCS Double-Buffered Cold-Expert PCIe Streamer (PORTING-COOKBOOK §B.7 #4).
// Copyright 2026 nxtlvltech. Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/rt/bcs_cold_stream.hpp"

#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

#include <sycl/sycl.hpp>

namespace xenithium::rt {

BcsColdExpertStreamer::BcsColdExpertStreamer(BcsColdExpertStreamer &&other) noexcept
    : fab_(other.fab_),
      list_(other.list_),
      epool_(other.epool_),
      ev_{other.ev_[0], other.ev_[1]},
      in_flight_{other.in_flight_[0], other.in_flight_[1]},
      stage_{other.stage_[0], other.stage_[1]},
      work_(other.work_),
      slab_bytes_(other.slab_bytes_),
      rank_(other.rank_) {
  other.fab_ = nullptr;
  other.list_ = nullptr;
  other.epool_ = nullptr;
  other.ev_[0] = other.ev_[1] = nullptr;
  other.in_flight_[0] = other.in_flight_[1] = false;
  other.stage_[0] = other.stage_[1] = nullptr;
  other.work_ = nullptr;
  other.slab_bytes_ = 0;
  other.rank_ = 0;
}

BcsColdExpertStreamer &BcsColdExpertStreamer::operator=(BcsColdExpertStreamer &&other) noexcept {
  if (this != &other) {
    if (fab_) shutdown(*fab_);
    fab_ = other.fab_;
    list_ = other.list_;
    epool_ = other.epool_;
    ev_[0] = other.ev_[0];
    ev_[1] = other.ev_[1];
    in_flight_[0] = other.in_flight_[0];
    in_flight_[1] = other.in_flight_[1];
    stage_[0] = other.stage_[0];
    stage_[1] = other.stage_[1];
    work_ = other.work_;
    slab_bytes_ = other.slab_bytes_;
    rank_ = other.rank_;
    other.fab_ = nullptr;
    other.list_ = nullptr;
    other.epool_ = nullptr;
    other.ev_[0] = other.ev_[1] = nullptr;
    other.in_flight_[0] = other.in_flight_[1] = false;
    other.stage_[0] = other.stage_[1] = nullptr;
    other.work_ = nullptr;
    other.slab_bytes_ = 0;
    other.rank_ = 0;
  }
  return *this;
}

BcsColdExpertStreamer::~BcsColdExpertStreamer() {
  if (fab_) {
    shutdown(*fab_);
  }
}

bool BcsColdExpertStreamer::init(Fabric &fab, size_t rank, size_t slab_bytes, bool need_third_work_slab) {
  if (fab_) shutdown(*fab_);
  if (slab_bytes == 0u || rank >= fab.size()) return false;

  // C03 iGPU guard: integrated GPUs share host memory (LPDDR/DDR), so BCS PCIe streaming is a pointless memcpy.
  if (fab.device(rank).has(sycl::aspect::ext_oneapi_is_integrated_gpu)) {
    return false;
  }

  fab_ = &fab;
  rank_ = rank;
  slab_bytes_ = align64_bytes(slab_bytes);

  ze_context_handle_t ctx = fab.ze_context();
  ze_device_handle_t dev = fab.ze_device(rank);

  ze_command_queue_desc_t qd{};
  qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  qd.ordinal = fab.copy(rank).ordinal();
  qd.index = 0;
  qd.flags = 0;
  qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;

  if (zeCommandListCreateImmediate(ctx, dev, &qd, &list_) != ZE_RESULT_SUCCESS) {
    list_ = nullptr;
    shutdown(fab);
    return false;
  }

  ze_event_pool_desc_t epd{};
  epd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
  epd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
  epd.count = 2u;
  if (zeEventPoolCreate(ctx, &epd, 1, &dev, &epool_) != ZE_RESULT_SUCCESS) {
    epool_ = nullptr;
    shutdown(fab);
    return false;
  }

  for (int b = 0; b < 2; ++b) {
    ze_event_desc_t ed{};
    ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
    ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
    ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
    ed.index = static_cast<uint32_t>(b);
    if (zeEventCreate(epool_, &ed, &ev_[b]) != ZE_RESULT_SUCCESS) {
      ev_[b] = nullptr;
      shutdown(fab);
      return false;
    }
  }

  try {
    stage_[0] = static_cast<uint8_t *>(fab.alloc(rank, slab_bytes_));
    stage_[1] = static_cast<uint8_t *>(fab.alloc(rank, slab_bytes_));
    if (need_third_work_slab) {
      work_ = static_cast<uint8_t *>(fab.alloc(rank, slab_bytes_));
    }
  } catch (...) {
    shutdown(fab);
    return false;
  }

  if (!stage_[0] || !stage_[1] || (need_third_work_slab && !work_)) {
    shutdown(fab);
    return false;
  }

  in_flight_[0] = false;
  in_flight_[1] = false;
  return true;
}

void BcsColdExpertStreamer::drain_all() {
  for (int b = 0; b < 2; ++b) {
    if (in_flight_[b] && ev_[b]) {
      l0::check(zeEventHostSynchronize(ev_[b], UINT64_MAX), "bcs_cold_stream: zeEventHostSynchronize");
      in_flight_[b] = false;
    }
  }
}

void BcsColdExpertStreamer::shutdown(Fabric &fab) {
  if (list_ && ev_[0]) {
    for (int b = 0; b < 2; ++b) {
      if (in_flight_[b] && ev_[b]) {
        (void)zeEventHostSynchronize(ev_[b], UINT64_MAX);
        in_flight_[b] = false;
      }
    }
    // Unconditional barrier fence on list_ before destruction (portable across all L0 1.x versions).
    (void)zeEventHostReset(ev_[0]);
    if (zeCommandListAppendBarrier(list_, ev_[0], 0, nullptr) == ZE_RESULT_SUCCESS) {
      (void)zeEventHostSynchronize(ev_[0], UINT64_MAX);
    }
  }
  in_flight_[0] = false;
  in_flight_[1] = false;

  for (int b = 0; b < 2; ++b) {
    if (ev_[b]) {
      (void)zeEventDestroy(ev_[b]);
      ev_[b] = nullptr;
    }
  }
  if (epool_) {
    (void)zeEventPoolDestroy(epool_);
    epool_ = nullptr;
  }
  if (list_) {
    (void)zeCommandListDestroy(list_);
    list_ = nullptr;
  }
  // Free USM slabs while fab.ze_context() is still alive (never destroys ze_context).
  if (work_) {
    fab.release(work_);
    work_ = nullptr;
  }
  for (int b = 0; b < 2; ++b) {
    if (stage_[b]) {
      fab.release(stage_[b]);
      stage_[b] = nullptr;
    }
  }
  slab_bytes_ = 0;
  fab_ = nullptr;
}

void BcsColdExpertStreamer::submit_group(int buf, const BcsCopySpan *spans, size_t n_spans) {
  const int b = buf & 1;
  if (!list_ || !ev_[b]) {
    throw std::runtime_error("bcs_cold_stream: submit_group called on inactive streamer");
  }
  // Invariant I1: drain both slots so list_ is idle before resetting ev_[b] and appending a new barrier.
  drain_all();
  l0::check(zeEventHostReset(ev_[b]), "bcs_cold_stream: zeEventHostReset");
  for (size_t i = 0; i < n_spans; ++i) {
    if (spans[i].bytes == 0u) continue;
    l0::check(zeCommandListAppendMemoryCopy(list_, spans[i].dst_dev, spans[i].src_host, spans[i].bytes,
                                            nullptr, 0, nullptr),
              "bcs_cold_stream: zeCommandListAppendMemoryCopy");
  }
  // Spec-guaranteed barrier: ev_[b] signals strictly after EVERY appended copy completes in VRAM.
  l0::check(zeCommandListAppendBarrier(list_, ev_[b], 0, nullptr),
            "bcs_cold_stream: zeCommandListAppendBarrier");
  in_flight_[b] = true;
}

void BcsColdExpertStreamer::wait_group(int buf) {
  const int b = buf & 1;
  if (!in_flight_[b]) return;
  if (!ev_[b]) {
    in_flight_[b] = false;
    return;
  }
  l0::check(zeEventHostSynchronize(ev_[b], UINT64_MAX), "bcs_cold_stream: zeEventHostSynchronize");
  in_flight_[b] = false;
}

}  // namespace xenithium::rt
