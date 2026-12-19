#pragma once
#include <array>
#include <mutex>
#include <stdexcept>
#include <sycl/sycl.hpp>

namespace xenithium::nemochonk {
// Each stage owns one in-order queue and a separate in-order TP peer queue.
// Only transient buffers may be shared between layers on the same queue.
// Peer reads finish before the next upload via the owner's dependency event.
enum class Slot {
  block_x, block_y, block_skip, block_logits, block_ids, block_weights, block_z, block_reduced, block_routed,
  shared_ff, dense_ff,
  att_query, att_key, att_value, att_result, att_index_key, att_normal, att_index_query, att_head_weights, att_selected,
  converted, plane, gdp_plane, qkv, decay, beta, gate, result,
  ranks, partials, bins, pre, hidden, values, ids, input, dense_a8, dense_scales, expert_a8, expert_scales, gram, count
};
struct StageScratch {
  sycl::queue &queue;
  const int rows;
  StageScratch(sycl::queue &q, int n) : queue(q), rows(n) {
    if (!q.is_in_order())
      throw std::invalid_argument("stage scratch requires an in-order queue");
  }
  StageScratch(const StageScratch &) = delete;
  StageScratch &operator=(const StageScratch &) = delete;
  ~StageScratch() {
    queue.wait();
    for (auto &s : buffers)
      if (s.data)
        sycl::free(s.data, queue);
  }

  template <typename T> T *get(sycl::queue &q, Slot id, size_t count) {
    // Layers of one stage may be built on several threads at load.
    const std::lock_guard<std::mutex> lock(mutex);
    auto &s = buffers[static_cast<size_t>(id)];
    if (q != queue || (s.data && s.bytes != count * sizeof(T)))
      throw std::logic_error("incompatible NemoChonk stage scratch");
    if (!s.data) {
      s.bytes = count * sizeof(T);
      s.data = sycl::aligned_alloc_device(4096, s.bytes, q);
      if (!s.data)
        throw std::bad_alloc();
    }
    return static_cast<T *>(s.data);
  }

private:
  struct Buffer {
    void *data{};
    size_t bytes{};
  };
  std::array<Buffer, static_cast<size_t>(Slot::count)> buffers{};
  std::mutex mutex;
};
} // namespace xenithium::nemochonk
