#include "prefill_trace.hpp"
// NemoChonk Nano Preview, fixed text checkpoint. One sequence, two cards with
// contiguous layer ownership. No CPU attention, hidden host experts or P2P requirement.
#include "xenithium/arch/nemochonk/model.hpp"
#include "engram_graft/graft_adapter.hpp"
#include "xenithium/engram_graft/graft_layer.hpp"
#include "tp_model.hpp"
#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/kv_spill.hpp"
#include <deque>
#include <unordered_map>
#include "layer.hpp"
#include "selection.hpp"
#include "placement.hpp"
#include "experts.hpp"
#include "mtp_experts.hpp"
#include "gdp.hpp"
#include "attention.hpp"
#include "gpu_sample.hpp"
#include "host.hpp"
#include "host_worker.hpp"
#include "staging.hpp"
#include <openssl/evp.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <array>
#include <future>
#include <optional>
#include <numeric>
#include <limits>
#include <chrono>
#include <cstdlib>
#include <bit>
#include <cstdio>
#include <fstream>
#include <cstring>
#include <cmath>
#include <sstream>
#include <algorithm>
#include <filesystem>

namespace xenithium::nemochonk {
namespace {
constexpr int dim = kHiddenDim, vocab_size = 262144, latent = 768, width = 4096, routes = 10;
constexpr float epsilon = 1e-5f;
constexpr size_t file_bytes = 58024733888ull;
void ensure(bool ok, const std::string &s) {
  if (!ok)
    throw std::runtime_error("NemoChonk: " + s);
}
bool enabled(const char *key) {
  const auto *value = std::getenv(key);
  return value && std::string_view(value) == "1";
}
float draft_margin() {
  const char *v = std::getenv("XEN_NEMO_DRAFT_MARGIN");
  if (!v || !*v)
    return 0;
  char *end = nullptr;
  float m = std::strtof(v, &end);
  ensure(!*end && std::isfinite(m) && m >= 0, "invalid XEN_NEMO_DRAFT_MARGIN");
  return m;
}
} // namespace

void pick_rows(Layer &l, const float *logits, int rows, int cols, int *scratch, Winner *winners,
               bool runner_up) {
  ensure(cols > 0 && cols <= vocab_size && cols % 256 == 0 && rows >= 1 && rows <= arch::nemochonk::kMaxSlots,
         "invalid pick shape");
  const int groups = cols / 256;
  auto first = l.q.parallel_for(sycl::nd_range<1>(rows * cols, 256), [=](sycl::nd_item<1> it) {
    const int i = it.get_global_id(0);
    const float v = logits[i];
    auto g = it.get_group();
    const float m = sycl::reduce_over_group(g, v, sycl::maximum<float>());
    const int j = sycl::reduce_over_group(g, !sycl::isfinite(v) ? -1 : v == m ? i : rows * cols, sycl::minimum<int>());
    if (!it.get_local_id(0))
      scratch[it.get_group(0)] = j;
  });
  l.record(first, "pick");
  auto last = l.q.parallel_for(sycl::nd_range<1>(rows * 256, 256), [=](sycl::nd_item<1> it) {
    const int r = it.get_group(0);
    int j = cols;
    float v = -INFINITY, next = -INFINITY;
    for (int i = it.get_local_id(0); i < groups; i += 256) {
      const int k = scratch[r * groups + i];
      if (k < 0) {
        j = -1;
        break;
      }
      if (logits[k] > v) {
        next = v;
        j = k - r * cols;
        v = logits[k];
      } else if (runner_up) {
        next = sycl::fmax(next, logits[k]);
      }
    }
    const float m = sycl::reduce_over_group(it.get_group(), v, sycl::maximum<float>());
    const int k = sycl::reduce_over_group(it.get_group(), j < 0 ? -1 : v == m ? j : cols, sycl::minimum<int>());
    // Other groups' winners plus every other score in the winning group
    // contain the exact runner-up, including ties in the same group.
    float second = -INFINITY;
    if (runner_up && unsigned(k) < unsigned(cols)) {
      const int col = k / 256 * 256 + it.get_local_id(0);
      const float same = col == k ? -INFINITY : logits[r * cols + col];
      second = sycl::reduce_over_group(it.get_group(), sycl::fmax(j == k ? next : v, same), sycl::maximum<float>());
    }
    if (!it.get_local_id(0))
      winners[r] = {k, m, second};
  });
  l.record(last, "pick");
}

namespace {
// The shortlist is used for recursive draft proposals only. Sorting keeps
// the usual smallest-token-ID tie rule after gathering the original rows.
std::vector<int> draft_ids() {
  const char *path = std::getenv("XEN_NEMO_DRAFT_IDS");
  if (!path || !*path)
    return {};
  std::ifstream in(path);
  ensure(bool(in), "cannot open draft token IDs");
  std::vector<int> ids;
  while (in >> std::ws && !in.eof()) {
    int id;
    ensure(bool(in >> id) && unsigned(id) < vocab_size && ids.size() < vocab_size, "invalid draft token ID");
    ids.push_back(id);
  }
  std::sort(ids.begin(), ids.end());
  ensure(!in.bad() && ids.size() >= 256 && ids.size() < vocab_size && ids.size() % 256 == 0 &&
             std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
         "draft IDs require distinct tokens in multiples of 256");
  return ids;
}
struct Mapping {
  const uint8_t *data;
  explicit Mapping(const std::string &path) {
    ensure(std::filesystem::file_size(path) == file_bytes, "unexpected GGUF length");
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    ensure(fd >= 0, "open " + path);
    void *p = mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    ensure(p != MAP_FAILED, "mmap failed");
    data = static_cast<const uint8_t *>(p);
    ensure(!memcmp(data, "GGUF", 4), "invalid GGUF");
  }
  ~Mapping() { munmap(const_cast<uint8_t *>(data), file_bytes); }
};
struct Spec {
  std::string key, type, sha;
  int k, n, e;
  size_t offset, bytes;
};
using Index = std::array<std::vector<Spec>, 41>;
std::string digest(const void *data, size_t bytes) {
  unsigned char md[32];
  unsigned int size = 0;
  ensure(EVP_Digest(data, bytes, md, &size, EVP_sha256(), nullptr) == 1 && size == 32, "index digest");
  char actual[65];
  for (int i = 0; i < 32; i++)
    std::sprintf(actual + 2 * i, "%02x", md[i]);
  return actual;
}
Index read_index(const std::string &dir, int &gpu_blocks) {
  std::ifstream f(dir + "/tensors.tsv", std::ios::binary);
  std::string text((std::istreambuf_iterator<char>(f)), {});
  gpu_blocks = arch::nemochonk::gpu_blocks_per_card(text);
  std::istringstream input(text);
  Index idx;
  Spec s;
  while (input >> s.key >> s.type >> s.k >> s.n >> s.e >> s.offset >> s.bytes >> s.sha) {
    int layer = 40;
    if (s.key.starts_with("blk.")) {
      auto end = s.key.find('.', 4);
      layer = std::stoi(s.key.substr(4, end - 4));
      s.key.erase(0, end + 1);
    }
    idx.at(layer).push_back(s);
  }
  return idx;
}
std::vector<Spec> read_mtp_index(const std::string &dir) {
  std::ifstream f(dir + "/mtp.tsv", std::ios::binary);
  std::string text((std::istreambuf_iterator<char>(f)), {});
  ensure(digest(text.data(), text.size()) == "00b5f01de6e69769ec9372bf00ffacc7a45f29a8e2749c56f397d1b91ed94e87",
         "unsupported MTP index");
  std::istringstream input(text);
  std::vector<Spec> tensors;
  Spec s;
  while (input >> s.key >> s.type >> s.k >> s.n >> s.e >> s.offset >> s.bytes >> s.sha)
    tensors.push_back(s);
  return tensors;
}

// DPAS expects VNNI tiles. Stream the 1.5 GiB output projection by row slices
// into the final packed allocation rather than retaining a second full head.
void load_tensor(Layer &l, const Spec &s, const uint8_t *base) {
  Tensor t{nullptr, s.bytes, s.k, s.n, s.e, s.type == "BF16"};
  if (s.e > 1 || s.key == "token_embd.weight") {
    t.data = const_cast<uint8_t *>(base + s.offset);
  } else if (t.bf16 && s.n % 16 == 0) {
    // Experimental W8A16. Quantise only aligned BF16 projections. FP32
    // router parameters, indexer, embeddings, shared and routed experts
    // stay in the original representations. Limit host staging by tile.
    const bool w8 = int8_projection(s.key, t.bf16, s.n, enabled("XEN_NEMO_INT8"));
    if (w8)
      t.row_scale = l.alloc<float>(s.n);
    auto dst = l.alloc<uint8_t>(w8 ? s.bytes / 2 : s.bytes);
    t.data = dst;
    const uint16_t *src = reinterpret_cast<const uint16_t *>(base + s.offset);
    constexpr int limit = 4096;
    const size_t elems = size_t(std::min(limit, s.n)) * s.k;
    std::vector<uint16_t> tile(w8 ? 0 : elems);
    std::vector<int8_t> codes(w8 ? elems : 0), packed(codes.size());
    std::vector<float> scales(w8 ? limit : 0);
    for (int i = 0; i < s.n; i += limit) {
      int m = std::min(limit, s.n - i);
      const auto *part = src + size_t(i) * s.k;
      if (w8) {
        kernels::quantize_i8_rows(part, m, s.k, codes.data(), scales.data());
        kernels::pack_dense_i8(codes.data(), m, s.k, packed.data());
        l.q.memcpy(t.row_scale + i, scales.data(), m * sizeof(float));
      } else
        kernels::pack_dense_bf16(part, m, s.k, tile.data());
      // Full 128-column groups only. Reassemble independently packed N tiles.
      const auto *bytes =
          w8 ? reinterpret_cast<const uint8_t *>(packed.data()) : reinterpret_cast<const uint8_t *>(tile.data());
      const size_t width = w8 ? 1 : 2;
      if (m == s.n)
        l.q.memcpy(dst, bytes, size_t(m) * s.k * width);
      else
        for (int g = 0; g < s.k / 128; ++g)
          l.q.memcpy(dst + size_t(g * s.n + i) * 128 * width, bytes + size_t(g * m) * 128 * width,
                     size_t(m) * 128 * width);
      l.q.wait_and_throw();
    }
  } else {
    t.data = l.alloc<uint8_t>(s.bytes);
    l.q.memcpy(t.data, base + s.offset, s.bytes).wait_and_throw();
  }
  l.tensors.emplace(s.key, t);
}

void read_streams(Layer &l, const float *s, const char *read, const char *norm, float *x, int rows = 1) {
  auto w = l.param(read);
  l.q.parallel_for(sycl::range<1>(rows * dim), [=](sycl::id<1> idx) {
    int i = idx[0];
    x[i] = s[3 * i] * w[0] + s[3 * i + 1] * w[1] + s[3 * i + 2] * w[2];
  });
  l.rms(x, l.param(norm), x, dim, epsilon, rows);
}
// Carry the updated streams in registers into the next read. Preserve the
// separate RMS reduction and the stored streams for the subsequent mix.
template <bool Read = false>
void write_streams(Layer &l, float *s, const char *mix, const char *write, const float *x, int rows,
                   const float *read = nullptr, float *next = nullptr) {
  auto m = l.param(mix), w = l.param(write);
  l.q.parallel_for(sycl::range<1>(rows * dim), [=](sycl::id<1> idx) {
    int i = idx[0];
    float a = s[i * 3], b = s[i * 3 + 1], c = s[i * 3 + 2];
    float updated[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      updated[j] = m[3 * j] * a + m[3 * j + 1] * b + m[3 * j + 2] * c + w[j] * x[i];
      s[i * 3 + j] = updated[j];
    }
    if constexpr (Read)
      next[i] = updated[0] * read[0] + updated[1] * read[1] + updated[2] * read[2];
  });
}
// Bias adjusts selection only. Unbiased sigmoid scores receive normalized mass.
sycl::event route(Layer &l, const float *all_logits, int *all_ids, float *all_weights, int rows) {
  auto bias = l.param("exp_probs_b.bias");
  return l.q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> scores(512, h);
    h.parallel_for(sycl::nd_range<1>(rows * 256, 256), [=](sycl::nd_item<1> it) {
      int j = it.get_local_id(0);
      const auto row = it.get_group(0);
      const auto *logits = all_logits + row * 512;
      auto *ids = all_ids + row * routes;
      auto *weights = all_weights + row * routes;
      float pa = 1 / (1 + sycl::exp(-logits[j])), pb = 1 / (1 + sycl::exp(-logits[j + 256]));
      scores[j] = pa + bias[j];
      scores[j + 256] = pb + bias[j + 256];
      auto group = it.get_group();
      for (int r = 0; r < routes; r++) {
        sycl::group_barrier(group);
        float val = sycl::fmax(scores[j], scores[j + 256]);
        float mx = sycl::reduce_over_group(group, val, sycl::maximum<float>());
        int best = sycl::reduce_over_group(group, scores[j] == mx ? j : (scores[j + 256] == mx ? j + 256 : 512),
                                           sycl::minimum<int>());
        if (best == 512 && j == 0) {
          ids[r] = -1;
          weights[r] = std::numeric_limits<float>::quiet_NaN();
        }
        if (best < 512 && j == best % 256) {
          ids[r] = best;
          weights[r] = best < 256 ? pa : pb;
          scores[best] = -INFINITY;
        }
      }
      sycl::group_barrier(group);
      if (j == 0) {
        float sum = 0;
        for (int r = 0; r < routes; r++)
          sum += weights[r];
        for (int r = 0; r < routes; r++)
          weights[r] = weights[r] / sycl::fmax(sum, 6.103515625e-5f) * 3.16f;
      }
    });
  });
}
// The two stages may overlap. Count host work per stage and phase without
// injecting queue barriers or timing each GPU launch. No token IDs are logged.
struct Phase {
  using Clock = std::chrono::steady_clock;
  int64_t rows = 0;
  double elapsed = 0, host = 0, readback = 0;
  std::array<std::array<int, 512>, 20> counts{};
  static double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }
  void report(int card, const char *name) const {
    if (!rows)
      return;
    std::fprintf(stderr, "NemoChonk profile %s card=%d rows=%lld stage_ms=%.3f host_ms=%.3f readback_ms=%.3f\n", name,
                 card, static_cast<long long>(rows), 1000 * elapsed, 1000 * host, 1000 * readback);
    for (int i = 0; i < 20; ++i) {
      auto tally = counts[i];
      if (!*std::max_element(tally.begin(), tally.end()))
        continue;
      std::array<int, 512> order;
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return tally[a] > tally[b]; });
      std::fprintf(stderr, "NemoChonk routes %s layer=%d", name, card * 20 + i);
      for (int id : order)
        if (tally[id])
          std::fprintf(stderr, " %d=%d", id, tally[id]);
      std::fprintf(stderr, "\n");
    }
  }
};
using HotMap = std::array<std::vector<int>, 40>;
HotMap hot_map(const Index &index) {
  HotMap map;
  const char *path = std::getenv("XEN_NEMO_HOT_MAP");
  if (!path || !*path)
    return map;
  std::ifstream in(path);
  ensure(bool(in), "cannot open hot expert map");
  while (in >> std::ws && !in.eof()) {
    int layer, expert;
    ensure(bool(in >> layer >> expert) && unsigned(layer) < map.size() && unsigned(expert) < 512, "invalid hot expert");
    auto &list = map[layer];
    if (list.empty())
      ensure(std::any_of(index[layer].begin(), index[layer].end(), [](const Spec &s) {
        return s.key == "ffn_up_exps.weight" && s.sha == "-" && s.type == "MXFP4";
      }), "hot map references a non-host layer");
    ensure(std::find(list.begin(), list.end(), expert) == list.end(), "duplicate hot expert");
    list.push_back(expert);
  }
  ensure(!in.bad(), "hot map read error");
  return map;
}

constexpr size_t mx_bytes = MtpExperts::stack_bytes / 512;
constexpr size_t hot_per_row = (MtpExperts::scratch_bytes + routes * latent * sizeof(float));
struct HotExperts {
  std::array<int, 512> slots;
  int *map;
  float *cold;
  MtpExperts gpu{};
  const bool cpu_act = enabled("XEN_NEMO_HOT_CPU_ACT");
  std::vector<float> mid, result, merged;
  std::optional<sycl::event> activation_ready;
  HotExperts(Layer &l, const std::vector<int> &list) {
    if (cpu_act) {
      mid.resize(l.capacity * routes * width);
      result.resize(l.capacity * routes * latent);
      merged.resize(l.capacity * latent);
    }
    slots.fill(-1);
    for (size_t i = 0; i < list.size(); ++i)
      slots[list[i]] = static_cast<int>(i);
    map = l.alloc<int>(slots.size());
    l.q.memcpy(map, slots.data(), sizeof(slots)).wait_and_throw();
    auto upload = [&](const char *name) {
      const auto &t = l.tensors.at(name);
      ensure(t.experts == 512 && t.bytes == MtpExperts::stack_bytes, "unexpected host expert shape");
      auto *dst = l.alloc<uint8_t>(list.size() * mx_bytes);
      for (size_t i = 0; i < list.size(); ++i)
        l.q.memcpy(dst + i * mx_bytes, static_cast<const uint8_t *>(t.data) + list[i] * mx_bytes, mx_bytes);
      l.q.wait_and_throw();
      return dst;
    };
    gpu = {upload("ffn_up_exps.weight"), upload("ffn_down_exps.weight"), l.alloc<float>(l.capacity * routes * width),
           l.alloc<float>(l.capacity * routes * latent)};
    cold = l.alloc<float>(l.capacity * routes * latent);
    std::fprintf(stderr, "NemoChonk hot layer=%d resident=%zu bytes=%zu\n", l.id, list.size(), list.size() * 2 * mx_bytes);
  }
  void start(Layer &l, int rows, const int *ids, const float *input) {
    if (!cpu_act) {
      gpu.project_hot(l.q, input, ids, map, rows, l.events);
      return;
    }
    l.record(gpu.hot_raw(l.q, input, ids, map, rows, true), "expert_hot_up");
    activation_ready = l.q.memcpy(mid.data(), gpu.hidden, rows * routes * width * sizeof(float));
  }
  void activate(Layer &l, int rows, const int *ids, const int *h_ids) {
    for (int i = 0; i < rows * routes; ++i)
      ensure(unsigned(h_ids[i]) < 512, "invalid hot expert ID");
    activation_ready->wait_and_throw();
    host_activate(mid.data(), h_ids, slots.data(), rows);
    l.q.memcpy(gpu.hidden, mid.data(), rows * routes * width * sizeof(float));
    l.record(gpu.hot_raw(l.q, nullptr, ids, map, rows, false), "expert_hot_down");
    activation_ready = l.q.memcpy(result.data(), gpu.projected, rows * routes * latent * sizeof(float));
  }
  void finish(Layer &l, int rows, const int *h_ids, const float *h_weights, const float *host, float *out) {
    activation_ready->wait_and_throw();
    host_merge(merged.data(), result.data(), host, h_weights, h_ids, slots.data(), rows);
    l.q.memcpy(out, merged.data(), rows * latent * sizeof(float));
  }
  void merge(Layer &l, int rows, const int *ids, const float *weights, const float *host, float *out) {
    auto *resident = map;
    auto *a = gpu.projected, *b = cold;
    l.q.memcpy(b, host, rows * routes * latent * sizeof(float));
    // Host validates all IDs before this dispatch. Retain original route order.
    l.record(l.q.parallel_for(sycl::range<1>(rows * latent), [=](sycl::id<1> j) {
      float sum = 0;
      for (int r = 0; r < routes; ++r) {
        const int i = (j[0] / latent) * routes + r;
        const auto *src = resident[ids[i]] >= 0 ? a : b;
        sum = sycl::fma(weights[i], src[i * latent + j[0] % latent], sum);
      }
      out[j] = sum;
    }), "expert_hot_merge");
  }
};
// Each pipeline stage has its own pair of expert queues. Move the
// existing expert scratch to those queues, leaving dense scratch on the
// original pair. Nothing here is shared across overlapping prompt stages.
struct ExpertStage {
  sycl::queue owner, peer;
  StageScratch local, remote;
  ExpertStage(sycl::queue &a, sycl::queue &b, int rows)
      : owner(a.get_context(), a.get_device(), sycl::property::queue::in_order{}),
        peer(b.get_context(), b.get_device(), sycl::property::queue::in_order{}),
        local(owner, rows), remote(peer, rows) {}
};
struct HostRequest {
  std::optional<sycl::event> ready;
  std::optional<HostWorker::Ticket> job;
};
struct Block {
  HostWorker *worker = nullptr;
  PrefillStage *staging = nullptr;
  std::unique_ptr<PrefillStage::Cache> cache;
  ExpertStage *expert_stage = nullptr;
  std::unique_ptr<Layer> peer;
  Layer l;
  std::unique_ptr<Gdp> gdp;
  std::unique_ptr<Attention> att;
  std::unique_ptr<Experts> experts;
  KernelTimes *expert_peer_events = nullptr;
  std::optional<MtpExperts> gpu_mtp;
  std::unique_ptr<HotExperts> hot;
  float *x, *y, *skip, *hidden, *z, *logits, *weights, *reduced, *routed;
  int *ids;
  std::vector<float> h_in, h_out;
  std::vector<int> h_ids;
  std::vector<float> h_weights;
  const bool fuse_streams = enabled("XEN_NEMO_FUSE_STREAMS");
  bool moe = false, ff = false;
  Block(sycl::queue &q, int i, int ctx, const std::string &dir, const uint8_t *base, const std::vector<Spec> &tensors,
        bool device_draft = false, arch::nemochonk::KvMode kv = arch::nemochonk::KvMode::fp16,
        const std::vector<int> &resident = {}, sycl::queue *other = nullptr, StageScratch *pool = nullptr,
        StageScratch *peer_pool = nullptr, ExpertStage *stage = nullptr, int slots = 1)
      : l(q, i, ctx, pool) {
    if (const char *flag = std::getenv("XEN_NEMO_ROUTER_ROWS")) {
      if (std::string_view(flag) == "1")
        l.router_min_rows = 2;
      else if (std::string_view(flag) == "wide")
        l.router_min_rows = 5;
    }
    if (other && enabled("XEN_NEMO_TP_BACKBONE")) {
      peer = std::make_unique<Layer>(*other, i, ctx, peer_pool);
      l.peer = peer.get();
    }
    std::string up, down;
    for (const auto &s : tensors) {
      if (trunk_plane(s.key, s.type == "BF16", s.n, s.k, s.e, peer != nullptr)) {
        Spec half = s;
        half.n /= 2;
        half.bytes /= 2;
        load_tensor(l, half, base);
        half.offset += half.bytes;
        load_tensor(*peer, half, base);
        auto &t = l.tensors.at(s.key);
        t.n = s.n;
        if (l.split_prefill) {
          // Keep both packed halves local for prompt work. The verifier
          // uses the original TP layout, without moving weights or state.
          const auto &right = peer->tensors.at(s.key);
          const size_t bytes = right.row_scale ? half.bytes / 2 : half.bytes;
          t.upper = l.alloc<uint8_t>(bytes);
          q.memcpy(t.upper, right.data, bytes);
          if (right.row_scale) {
            t.upper_scale = l.alloc<float>(half.n);
            q.memcpy(t.upper_scale, right.row_scale, half.n * sizeof(float));
          }
        }
      } else {
        load_tensor(l, s, base);
      }
      if (s.key == "ffn_up_exps.weight")
        up = s.sha;
      if (s.key == "ffn_down_exps.weight")
        down = s.sha;
    }
    q.wait_and_throw();
    if (l.tensors.contains("ssm_a.weight"))
      gdp = std::make_unique<Gdp>(l, slots);
    else
      att = std::make_unique<Attention>(l, kv, slots);
    x = l.work<float>(Slot::block_x, l.capacity * dim);
    y = l.work<float>(Slot::block_y, l.capacity * dim);
    ff = l.tensors.contains("ffn_norm.weight");
    moe = !up.empty();
    if (ff)
      hidden = l.work<float>(moe ? Slot::shared_ff : Slot::dense_ff, l.capacity * (moe ? width : 12288));
    if (!moe)
      return;
    skip = l.work<float>(Slot::block_skip, l.capacity * dim);
    logits = l.work<float>(Slot::block_logits, l.capacity * 512);
    ids = l.work<int>(Slot::block_ids, l.capacity * routes);
    weights = l.work<float>(Slot::block_weights, l.capacity * routes);
    z = l.work<float>(Slot::block_z, l.capacity * latent);
    reduced = l.work<float>(Slot::block_reduced, l.capacity * latent);
    routed = l.work<float>(Slot::block_routed, l.capacity * dim);
    if (device_draft) {
      // The entire sidecar has already passed its pinned digest. Only the
      // two MXFP4 tensors still point into its host allocation.
      auto upload = [&](const char *name) {
        auto &t = l.tensors.at(name);
        ensure(t.bytes == MtpExperts::stack_bytes && t.experts == 512, "invalid MTP stack");
        auto *dst = l.alloc<uint8_t>(t.bytes);
        q.memcpy(dst, t.data, t.bytes).wait_and_throw();
        t.data = dst;
        return dst;
      };
      gpu_mtp.emplace(MtpExperts{upload("ffn_up_exps.weight"), upload("ffn_down_exps.weight"),
                                 l.alloc<float>(routes * width), l.alloc<float>(routes * latent)});
    } else if (up == "-") {
      h_in.resize(l.capacity * latent);
      if (!resident.empty())
        hot = std::make_unique<HotExperts>(l, resident);
      h_out.resize(l.capacity * latent * (hot ? routes : 1));
      h_ids.resize(l.capacity * routes);
      h_weights.resize(l.capacity * routes);
    } else {
      std::string prefix = dir + "/int4/blk." + std::to_string(i) + ".ffn_";
      expert_stage = stage;
      if (stage) {
        other = &stage->peer;
        pool = &stage->local;
        peer_pool = &stage->remote;
      }
      experts = std::make_unique<Experts>(stage ? stage->owner : q, prefix + "up_exps.weight.i4",
                                          prefix + "down_exps.weight.i4", up, down,
                                          enabled("XEN_NEMO_TP_EXPERTS") ? other : nullptr, enabled("XEN_NEMO_EP"),
                                          pool, peer_pool, configured_expert_switch());
    }
  }
  ~Block() {
    if (peer) {
      l.q.wait();
      peer->q.wait();
    }
    // Host vectors must outlive queued readbacks, also on exceptions.
    if (!h_in.empty())
      l.q.wait();
  }
  void reset() {
    if (gdp)
      gdp->reset(l);
    else
      att->reset(l);
  }
  void reset(int slot) {
    if (gdp)
      gdp->reset(l, slot);
    else
      att->reset(l, slot);
  }
  void router(int rows) {
    l.mv("ffn_gate_inp.weight", skip, logits, rows);
    l.record(route(l, logits, ids, weights, rows), "route");
    l.mv("ffn_latent_down.weight", skip, z, rows);
  }
  void compute_host(int rows, Phase *profile, sycl::event ready) {
    const auto wait_start = profile ? Phase::Clock::now() : Phase::Clock::time_point{};
    ready.wait_and_throw();
    if (profile)
      profile->readback += Phase::seconds(wait_start);
    auto host = [&](const char *name) { return static_cast<const uint8_t *>(l.tensors.at(name).data); };
    const auto before = profile ? Phase::Clock::now() : Phase::Clock::time_point{};
    if (hot && hot->cpu_act)
      hot->activate(l, rows, ids, h_ids.data());
    host_moe(host("ffn_up_exps.weight"), host("ffn_down_exps.weight"), h_in.data(), h_ids.data(), h_weights.data(),
             h_out.data(), rows, hot ? hot->slots.data() : nullptr);
    if (profile) {
      profile->host += Phase::seconds(before);
      for (int j = 0; j < rows * routes; ++j)
        ++profile->counts[l.id % 20][h_ids[j]];
    }
  }
  void readback(HostRequest &request, int rows, Phase *profile) {
    if (prompt_trace) {
      ++prompt_trace->cpu_jobs;
      prompt_trace->cpu_bytes += rows * (2 * latent * sizeof(float) + routes * (sizeof(int) + sizeof(float)));
    }
    router(rows);
    l.q.memcpy(h_in.data(), z, rows * latent * sizeof(float));
    l.q.memcpy(h_ids.data(), ids, rows * routes * sizeof(int));
    request.ready = l.q.memcpy(h_weights.data(), weights, rows * routes * sizeof(float));
    // The optional hot CPU activation path submits more work to l.q and
    // must remain on the stage thread after hot->start.
    if (worker && !(hot && hot->cpu_act)) {
      request.job.emplace(worker->submit([this, rows, profile, ready = *request.ready] {
        compute_host(rows, profile, ready);
      }));
    }
  }
  void forward(float *streams, int slot, int pos, int rows, Phase *profile, bool verify = false) {
    // Start the host expert readback before scheduling attention.
    HostRequest request;
    std::optional<sycl::event> expert_done;
    if (moe) {
      read_streams(l, streams, "hc_moe_read.weight", "ffn_pre_exp_norm.weight", skip, rows);
      if (expert_stage) {
        // The router consumes the *incoming* stream. After it produces z,
        // ids and weights, attention and the shared FFN are independent
        // of both expert projections. The owner reduction joins the peer.
        router(rows);
        auto &q = expert_stage->owner;
        q.ext_oneapi_submit_barrier({l.q.ext_oneapi_submit_barrier()});
        experts->step(z, ids, weights, reduced, rows, nullptr, nullptr, l.prefill);
        expert_done.emplace(q.ext_oneapi_submit_barrier());
      } else if (staging && l.prefill) {
        router(rows);
        staging->run(l, ids, h_ids.data(), z, weights, reduced, rows, cache.get());
      } else if (!experts) {
        readback(request, rows, profile);
      }
    }
    read_streams(l, streams, "hc_attn_read.weight", "attn_norm.weight", x, rows);
    if (gdp)
      gdp->step(l, x, y, slot, pos, rows, verify);
    else
      att->step(l, x, y, slot, pos, rows);
    if (ff && fuse_streams) {
      write_streams<true>(l, streams, "hc_attn_mix.weight", "hc_attn_write.weight", y, rows,
                          l.param("hc_ffn_read.weight"), x);
      l.rms(x, l.param("ffn_norm.weight"), x, dim, epsilon, rows);
    } else {
      write_streams(l, streams, "hc_attn_mix.weight", "hc_attn_write.weight", y, rows);
      if (!ff)
        return;
      read_streams(l, streams, "hc_ffn_read.weight", "ffn_norm.weight", x, rows);
    }
    feed(rows, profile, request, expert_done);
    write_streams(l, streams, "hc_ffn_mix.weight", "hc_ffn_write.weight", y, rows);
  }
  void forward_batch(float *streams, const int *slots, const int *positions, int n_seqs, Phase *profile) {
    if (n_seqs == 1) {
      forward(streams, slots[0], positions[0], 1, profile, false);
      return;
    }
    HostRequest request;
    std::optional<sycl::event> expert_done;
    if (moe) {
      read_streams(l, streams, "hc_moe_read.weight", "ffn_pre_exp_norm.weight", skip, n_seqs);
      if (expert_stage) {
        router(n_seqs);
        auto &q = expert_stage->owner;
        q.ext_oneapi_submit_barrier({l.q.ext_oneapi_submit_barrier()});
        experts->step(z, ids, weights, reduced, n_seqs, nullptr, nullptr, l.prefill);
        expert_done.emplace(q.ext_oneapi_submit_barrier());
      } else if (!experts) {
        readback(request, n_seqs, profile);
      }
    }
    read_streams(l, streams, "hc_attn_read.weight", "attn_norm.weight", x, n_seqs);
    if (gdp)
      gdp->step_batch(l, x, y, slots, positions, n_seqs);
    else
      att->step_batch(l, x, y, slots, positions, n_seqs);
    if (ff && fuse_streams) {
      write_streams<true>(l, streams, "hc_attn_mix.weight", "hc_attn_write.weight", y, n_seqs,
                          l.param("hc_ffn_read.weight"), x);
      l.rms(x, l.param("ffn_norm.weight"), x, dim, epsilon, n_seqs);
    } else {
      write_streams(l, streams, "hc_attn_mix.weight", "hc_attn_write.weight", y, n_seqs);
      if (!ff)
        return;
      read_streams(l, streams, "hc_ffn_read.weight", "ffn_norm.weight", x, n_seqs);
    }
    feed(n_seqs, profile, request, expert_done);
    write_streams(l, streams, "hc_ffn_mix.weight", "hc_ffn_write.weight", y, n_seqs);
  }
  void feed(int rows, Phase *profile, HostRequest &request, const std::optional<sycl::event> &expert_done = {}) {
    if (gpu_mtp) {
      ensure(rows == 1, "MTP experts require one row");
      router(rows);
      gpu_mtp->step(l.q, z, ids, weights, reduced, l.events);
    } else if (experts && !expert_done) {
      router(rows);
      experts->step(z, ids, weights, reduced, rows, l.events, expert_peer_events, l.prefill);
    }
    if (hot)
      hot->start(l, rows, ids, z);
    l.mv(moe ? "ffn_up_shexp.weight" : "ffn_up.weight", x, hidden, rows);
    auto h = hidden;
    l.q.parallel_for(sycl::range<1>(rows * (moe ? width : 12288)), [=](sycl::id<1> j) {
      float u = 16.f * sycl::tanh(sycl::fmax(0.f, h[j]) * (1.f / 16.f));
      h[j] = u * u;
    });
    l.mv(moe ? "ffn_down_shexp.weight" : "ffn_down.weight", hidden, y, rows);
    if (moe) {
      if (request.ready) {
        // In the isolated run, count only worker time still outstanding
        // after the independent attention and shared FFN have completed.
        if (prompt_trace && prompt_trace->sync)
          l.q.wait_and_throw();
        auto start = prompt_trace ? PrefillTrace::Clock::now() : PrefillTrace::Clock::time_point{};
        if (request.job)
          request.job->join();
        else
          compute_host(rows, profile, *request.ready);
        if (prompt_trace)
          prompt_trace->join_ms += PrefillTrace::ms(start);
        if (hot && hot->cpu_act)
          hot->finish(l, rows, h_ids.data(), h_weights.data(), h_out.data(), reduced);
        else if (hot)
          hot->merge(l, rows, ids, weights, h_out.data(), reduced);
        else
          l.q.memcpy(reduced, h_out.data(), rows * latent * sizeof(float));
      }
      if (expert_done)
        l.q.ext_oneapi_submit_barrier({*expert_done});
      l.rms(reduced, l.param("ffn_routed_norm.weight"), reduced, latent, epsilon, rows);
      l.mv("ffn_latent_up.weight", reduced, routed, rows);
      auto a = y, b = routed;
      l.q.parallel_for(sycl::range<1>(rows * dim), [=](sycl::id<1> j) { a[j] += b[j]; });
    }
  }
};

// One native NextN layer, with independent sparse KV and the target embedding
// and output tables. Pair h[t] with token[t+1], never with token[t].
namespace sx = sycl::ext::oneapi::experimental;
struct Draft {
  using BF = sycl::ext::oneapi::bfloat16;
  using Graph = sx::command_graph<sx::graph_state::executable>;
  int slots_ = 1;
  std::vector<uint8_t> data;
  std::unique_ptr<Block> block;
  const uint16_t *table;
  const arch::nemochonk::PixtralVisionStore *vision_store = nullptr;
  BF *emb;
  float *concat, *residual, *recursive, *history;
  std::vector<uint16_t> staging;
  std::array<std::unique_ptr<Graph>, 2> pre_graphs;
  std::unique_ptr<Graph> post_graph;
  bool graph_failed = false;
  Draft(Layer &head, const std::string &dir, arch::nemochonk::KvMode kv, int slots = 1)
      : slots_(slots), staging(head.capacity * dim) {
    const auto tensors = read_mtp_index(dir);
    constexpr size_t bytes = 1872648192;
    std::ifstream bin(dir + "/mtp.bin", std::ios::binary | std::ios::ate);
    ensure(bin.tellg() == std::streampos(bytes), "MTP length");
    data.resize(bytes);
    bin.seekg(0);
    ensure(bin.read(reinterpret_cast<char *>(data.data()), bytes) &&
               digest(data.data(), bytes) == "840aa5636fa7473d6f2a945106bdfbe4a054fea6bb145adfd9636dfdc8284f7b",
           "MTP digest");
    block = std::make_unique<Block>(head.q, 41, head.ctx, dir, data.data(), tensors, MtpExperts::enabled(), kv,
                                    std::vector<int>{}, nullptr, head.scratch, nullptr, nullptr, slots);
    if (block->gpu_mtp) {
      std::vector<uint8_t>().swap(data);
      std::fprintf(stderr, "NemoChonk MTP MXFP4 card 1: %zu device bytes for experts and scratch\n",
                   2 * MtpExperts::stack_bytes + MtpExperts::scratch_bytes);
    } else
      std::fprintf(stderr, "NemoChonk MTP MXFP4 host\n");
    auto &l = block->l;
    table = static_cast<const uint16_t *>(head.tensors.at("token_embd.weight").data);
    emb = l.alloc<BF>(head.capacity * dim);
    concat = l.alloc<float>(2 * head.capacity * dim);
    residual = l.alloc<float>(head.capacity * dim);
    recursive = l.alloc<float>(dim);
    // [0..slots-1] = committed last target hidden per slot; [slots] = staging prev; [slots+1..slots+cap] = current batch.
    history = l.alloc<float>((size_t(slots) + 1 + head.capacity) * dim);
  }
  float *slot_hist(int slot) const { return history + size_t(slot) * dim; }
  float *work_prev() const { return history + size_t(slots_) * dim; }
  float *work_cur() const { return history + size_t(slots_ + 1) * dim; }
  void stage_tokens(const int32_t *tokens, int rows) {
    for (int i = 0; i < rows; i++) {
      if (tokens[i] >= vocab_size && vision_store) {
        std::memcpy(staging.data() + i * dim, vision_store->row_ptr(tokens[i] - vocab_size), 2 * dim);
      } else {
        ensure(unsigned(tokens[i]) < vocab_size, "MTP token");
        std::memcpy(staging.data() + i * dim, table + size_t(tokens[i]) * dim, 2 * dim);
      }
    }
  }
  void project_device(const float *h, int rows) {
    auto &b = *block;
    auto &l = b.l;
    auto *e = emb;
    auto *a = b.x, *u = b.y, *c = concat;
    l.q.parallel_for(sycl::range<1>(rows * dim), [=](sycl::id<1> j) { a[j] = float(e[j]); });
    l.rms(a, l.param("nextn.enorm.weight"), a, dim, epsilon, rows);
    l.rms(h, l.param("nextn.hnorm.weight"), u, dim, epsilon, rows);
    l.q.parallel_for(sycl::range<1>(rows * dim), [=](sycl::id<1> j) {
      int i = j[0] + (j[0] / dim) * dim;
      c[i] = a[j];
      c[i + dim] = u[j];
    });
    l.mv("nextn.eh_proj.weight", concat, residual, rows);
    l.rms(residual, l.param("attn_norm.weight"), a, dim, epsilon, rows);
  }
  void project(const float *h, const int32_t *tokens, int rows) {
    auto &l = block->l;
    stage_tokens(tokens, rows);
    l.q.memcpy(emb, staging.data(), 2 * rows * dim).wait_and_throw();
    project_device(h, rows);
  }
  // slot_hist(slot) carries the last committed target hidden across chunks.
  // Rebuild accepted pairs from target h, discarding recursive predictions.
  void prime(int slot, int pos, const int32_t *tokens, int rows) {
    int skip = pos == 0;
    auto &b = *block;
    int start = pos - 1 + skip;
    b.att->rewind(slot, start);
    if (!skip)
      b.l.q.memcpy(work_prev(), slot_hist(slot), dim * sizeof(float));
    if (rows > skip) {
      project(work_prev() + skip * dim, tokens + skip, rows - skip);
      b.att->append(b.l, b.x, slot, start, rows - skip);
    }
    b.l.q.memcpy(slot_hist(slot), work_prev() + size_t(rows) * dim, dim * sizeof(float));
  }
  void propose(int slot, const float *h, int32_t token, int pos, Phase *phase, bool use_graphs = false) {
    auto &b = *block;
    auto &l = b.l;
    auto *r = residual, *y = b.y;
    const bool can_graph = use_graphs && slot == 0 && !graph_failed && b.gpu_mtp && !phase &&
                           !l.events && !b.hot && (h == slot_hist(0) || h == recursive);
    if (can_graph) {
      if (!l.converted)
        l.cast_input(concat, 1, 2 * dim);
      stage_tokens(&token, 1);
      l.q.memcpy(emb, staging.data(), 2 * dim).wait_and_throw();
      const int h_idx = (h == recursive) ? 1 : 0;
      if (!pre_graphs[h_idx]) {
        try {
          sx::command_graph<sx::graph_state::modifiable> g(l.q.get_context(), l.q.get_device());
          g.begin_recording(l.q);
          try {
            project_device(h, 1);
            l.rms(r, l.param("ffn_pre_exp_norm.weight"), b.skip, dim, epsilon);
          } catch (...) {
            g.end_recording();
            throw;
          }
          g.end_recording();
          pre_graphs[h_idx] = std::make_unique<Graph>(g.finalize());
        } catch (const sycl::exception &error) {
          if (l.q.ext_oneapi_get_state() != sx::queue_state::executing)
            throw;
          graph_failed = true;
          std::fprintf(stderr, "NemoChonk disabling MTP draft graphs: %s\n", error.what());
        }
      }
      if (!graph_failed) {
        l.q.ext_oneapi_graph(*pre_graphs[h_idx]);
        b.att->step(l, b.x, y, slot, pos, 1);
        if (!post_graph) {
          try {
            HostRequest dummy;
            sx::command_graph<sx::graph_state::modifiable> g(l.q.get_context(), l.q.get_device());
            g.begin_recording(l.q);
            try {
              l.q.parallel_for(sycl::range<1>(dim), [=](sycl::id<1> j) { r[j] += y[j]; });
              l.rms(r, l.param("ffn_norm.weight"), b.x, dim, epsilon);
              b.feed(1, nullptr, dummy);
              l.q.parallel_for(sycl::range<1>(dim), [=](sycl::id<1> j) { r[j] += y[j]; });
              l.rms(r, l.param("nextn.shared_head_norm.weight"), recursive, dim, epsilon);
            } catch (...) {
              g.end_recording();
              throw;
            }
            g.end_recording();
            post_graph = std::make_unique<Graph>(g.finalize());
          } catch (const sycl::exception &error) {
            if (l.q.ext_oneapi_get_state() != sx::queue_state::executing)
              throw;
            graph_failed = true;
            std::fprintf(stderr, "NemoChonk disabling MTP draft post graph: %s\n", error.what());
          }
        }
        if (!graph_failed) {
          l.q.ext_oneapi_graph(*post_graph);
          return;
        }
        HostRequest request;
        l.q.parallel_for(sycl::range<1>(dim), [=](sycl::id<1> j) { r[j] += y[j]; });
        l.rms(r, l.param("ffn_norm.weight"), b.x, dim, epsilon);
        b.feed(1, phase, request);
        l.q.parallel_for(sycl::range<1>(dim), [=](sycl::id<1> j) { r[j] += y[j]; });
        l.rms(r, l.param("nextn.shared_head_norm.weight"), recursive, dim, epsilon);
        return;
      }
      project_device(h, 1);
      l.rms(r, l.param("ffn_pre_exp_norm.weight"), b.skip, dim, epsilon);
    } else {
      project(h, &token, 1);
      l.rms(r, l.param("ffn_pre_exp_norm.weight"), b.skip, dim, epsilon);
    }
    HostRequest request;
    if (!b.gpu_mtp)
      b.readback(request, 1, phase);
    b.att->step(l, b.x, y, slot, pos, 1);
    l.q.parallel_for(sycl::range<1>(dim), [=](sycl::id<1> j) { r[j] += y[j]; });
    l.rms(r, l.param("ffn_norm.weight"), b.x, dim, epsilon);
    b.feed(1, phase, request);
    l.q.parallel_for(sycl::range<1>(dim), [=](sycl::id<1> j) { r[j] += y[j]; });
    l.rms(r, l.param("nextn.shared_head_norm.weight"), recursive, dim, epsilon);
  }
};
} // namespace
Placement plan_placement(const std::string &dir, const std::string &mtp) {
  Placement plan;
  plan.tp = enabled("XEN_NEMO_TP_BACKBONE");
  plan.split_prefill = enabled("XEN_NEMO_SPLIT_PREFILL");
  ensure(!plan.split_prefill || plan.tp, "XEN_NEMO_SPLIT_PREFILL requires XEN_NEMO_TP_BACKBONE=1");
  plan.tp_experts = enabled("XEN_NEMO_TP_EXPERTS");
  plan.whole_experts = plan.tp_experts && enabled("XEN_NEMO_EP");
  plan.tp_gdp = plan.tp && enabled("XEN_NEMO_INT8") && enabled("XEN_NEMO_TP_GDP");
  const auto index = read_index(dir, plan.gpu_blocks);
  const auto hot = hot_map(index);
  for (size_t i = 0; i < hot.size(); ++i)
    if (!hot[i].empty()) {
      plan.hot[i / 20] += hot[i].size();
      plan.hot_scratch[i / 20] += std::max(kRows, configured_prefill_rows()) * hot_per_row + 512 * sizeof(int);
    }
  const bool int8 = enabled("XEN_NEMO_INT8");
  auto count = [&](int card, const std::vector<Spec> &tensors, bool trunk = false) {
    for (const auto &s : tensors) {
      const auto bytes = dense_bytes(s.key, s.type == "BF16", s.n, s.e, s.bytes, int8);
      if ((s.key == "output.weight" && enabled("XEN_NEMO_TP_HEAD")) ||
          trunk_plane(s.key, s.type == "BF16", s.n, s.k, s.e, trunk && plan.tp)) {
        plan.dense[0] += bytes / 2;
        plan.dense[1] += bytes / 2;
        if (trunk && plan.split_prefill)
          plan.dense[card] += bytes / 2;
      } else {
        plan.dense[card] += bytes;
      }
    }
  };
  for (size_t i = 0; i < index.size(); ++i)
    count(i < 20 ? 0 : 1, index[i], i < 40); // the shared output head is at index 40
  if (!mtp.empty()) {
    count(1, read_mtp_index(mtp));
    const int n = static_cast<int>(draft_ids().size());
    plan.dense[1] += dense_bytes("output.weight", true, n, 1, size_t(n) * dim * 2, int8);
  }
  return plan;
}

// Self-contained spill payload header shared by Host-RAM and NVMe Tier-2 records.
struct NemoSpillHdr {
  static constexpr uint32_t kMagic = 0x4E4D5350u; // "NMSP"
  static constexpr uint32_t kVer = 1u;
  uint32_t magic = kMagic;
  uint32_t ver = kVer;
  int32_t pos = 0;
  int32_t kv_mode = 0;
  int32_t has_draft = 0;
  uint32_t reserved = 0;
  uint64_t payload_bytes = 0;
};

struct RawBuf {
  char *p = nullptr;
  size_t n = 0;
  RawBuf() = default;
  RawBuf(const RawBuf &) = delete;
  RawBuf &operator=(const RawBuf &) = delete;
  RawBuf(RawBuf &&o) noexcept : p(o.p), n(o.n) {
    o.p = nullptr;
    o.n = 0;
  }
  RawBuf &operator=(RawBuf &&o) noexcept {
    if (this != &o) {
      reset();
      p = o.p;
      n = o.n;
      o.p = nullptr;
      o.n = 0;
    }
    return *this;
  }
  ~RawBuf() { reset(); }
  void reset() {
    if (p) {
      std::free(p);
      p = nullptr;
    }
    n = 0;
  }
  bool alloc(size_t bytes) {
    reset();
    if (bytes == 0)
      return true;
    void *mem = std::malloc(bytes);
    if (!mem)
      return false;
#ifdef MADV_HUGEPAGE
    if (bytes >= (2ull << 20))
      (void)::madvise(mem, bytes, MADV_HUGEPAGE);
#endif
    p = static_cast<char *>(mem);
    n = bytes;
    return true;
  }
};

struct Model::Impl {
  // Both KV prefixes stay in place while parked. The host stores GDP state and, for
  // MTP, the last committed target hidden row, never a draft prediction.
  struct Snapshot {
    int pos = 0;
    std::vector<float> data;
  };
  std::vector<Snapshot> cache;
  const bool detailed = enabled("XEN_NEMO_EVENTS");
  const bool trace = enabled("XEN_NEMO_PREFILL_TRACE");
  const bool sync_copies = enabled("XEN_NEMO_SYNC_COPIES");
  const bool profile = detailed || enabled("XEN_NEMO_PROFILE");
  KernelTimes times[2][2], draft_kernels;
  KernelTimes peer_draft, peer_times[2][2];
  Phase draft_phase;
  Phase phases[2][2];
  bool decoding = false;
  int depth = 0, verifying = 0;
  int verify_slot = 0;
  bool verify_multi = false;
  std::vector<int> verify_slots;
  bool verify_used_host_tape = false;
  double draft_time = 0;
  const float min_margin = draft_margin();
  float margin = 0;
  std::vector<int32_t> verify_inputs;
  std::vector<int32_t> step_picks;
  int step_n = 0;
  int last_head_rows = 0;
  std::vector<float> copy_snap_;

  // Tier-2 Host-RAM & NVMe KV+GDP spill state (0 VRAM overhead when inactive).
  struct RamRec {
    int pos = 0;
    bool has_draft = false;
    RawBuf buf;
  };
  bool spill_ram_on = false;
  std::string engram_graft_sha256;
  float engram_graft_alpha = 1.0f;
  float engram_graft_tau = 0.0f;
  engram_graft::GraftLayer *engram_graft = nullptr;
  uint64_t spill_ram_cap = 0;
  uint64_t spill_ram_bytes = 0;
  uint64_t spill_ram_evicts = 0;
  uint64_t spill_next_key = 1;
  std::unordered_map<uint64_t, RamRec> ram_recs;
  std::deque<uint64_t> ram_lru;
  std::unique_ptr<model::KvSpill> disk_spill;
  char *spill_bounce[2]{};
  static constexpr size_t kSpillBounceBytes = 32ull << 20;

  ~Impl() {
    for (auto &q : queues)
      q.wait();
    for (int c = 0; c < 2; ++c) {
      if (spill_bounce[c] && size_t(c) < queues.size()) {
        sycl::free(spill_bounce[c], queues[c]);
        spill_bounce[c] = nullptr;
      }
    }
    if (profile)
      for (int c = 0; c < 2; ++c)
        for (int d = 0; d < 2; ++d)
          phases[c][d].report(c, d ? "decode" : "prefill");
    if (detailed) {
      for (int c = 0; c < 2; ++c)
        for (int d = 0; d < 2; ++d)
          times[c][d].report(c, d ? "decode" : "prefill");
      if (queues.size() == 4)
        for (int c = 0; c < 2; ++c)
          for (int d = 0; d < 2; ++d)
            peer_times[c][d].report(c, d ? "decode" : "prefill");
      peer_draft.report(0, "draft");
      draft_kernels.report(1, "draft");
      std::fprintf(stderr, "NemoChonk draft proposals=%lld host_ms=%.3f readback_ms=%.3f\n",
                   static_cast<long long>(draft_phase.rows), draft_phase.host * 1000, draft_phase.readback * 1000);
    }
  }
  Mapping base;
  int ctx;
  int num_slots = 1;
  arch::nemochonk::KvMode kv_mode = arch::nemochonk::KvMode::fp16;
  bool copy_lookup = false;
  int copy_max_rows = 32;
  int head_batch = 4;
  std::vector<int> slot_pos;
  int last_slot = 0;
  std::vector<sycl::queue> queues;
  std::array<std::unique_ptr<StageScratch>, 4> pools;
  std::array<std::unique_ptr<HostWorker>, 2> workers;
  std::array<std::unique_ptr<PrefillStage>, 2> staging;
  std::array<std::unique_ptr<ExpertStage>, 2> expert_stages;
  std::array<std::unique_ptr<Block>, 40> blocks;
  const bool switch_ep = configured_expert_switch();
  bool exchanged = false, exchange_failed = false;
  uint8_t *exchange_scratch[2]{};
  std::vector<std::pair<Experts *, Experts *>> pairs;
  void place_experts(bool decode) {
    if (!switch_ep)
      return;
    ensure(!exchange_failed, "incomplete expert exchange, reload the model");
    if (exchanged == decode)
      return;
    exchange_failed = true;
    auto start = PrefillTrace::Clock::now();
    for (auto &q : queues)
      q.wait_and_throw();
    for (auto [a, b] : pairs)
      a->exchange(*b, queues[0], queues[1], exchange_scratch[0], exchange_scratch[1]);
    queues[0].wait_and_throw();
    queues[1].wait_and_throw();
    exchanged = decode;
    exchange_failed = false;
    if (trace)
      std::fprintf(stderr, "NemoChonk expert_exchange decode=%d bytes_per_card=%zu ms=%.4f\n", decode,
                   pairs.size() * 792 * 1024 * 1024, PrefillTrace::ms(start));
  }
  std::unique_ptr<Layer> head, peer_head;
  static constexpr int half_vocab = vocab_size / 2;
  float *peer_input = nullptr, *peer_logits = nullptr;
  int *peer_scratch = nullptr;
  Winner *peer_winners = nullptr;
  std::vector<float> head_transfer;
  std::array<Winner, arch::nemochonk::kMaxSlots> peer_results{}, local_results{};
  std::array<float, arch::nemochonk::kMaxSlots> last_row_max{};
  std::array<int32_t, arch::nemochonk::kMaxSlots> last_row_pick{};
  GpuSampler gpu_sampler;
  bool gpu_sample_on = [] {
    const char *v = std::getenv("XEN_NEMO_GPU_SAMPLE");
    return !v || std::string_view(v) != "0";
  }();
  std::unique_ptr<Draft> draft;
  const arch::nemochonk::PixtralVisionStore *vision_store = nullptr;
  std::vector<int> shortlist;
  void init_shortlist(const std::string &dir) {
    shortlist = draft_ids();
    if (shortlist.empty())
      return;
    ensure(device_pick, "draft shortlist requires device picks");
    int gpu_blocks;
    const auto index = read_index(dir, gpu_blocks);
    for (auto spec : index[40]) {
      if (spec.key != "output.weight")
        continue;
      ensure(spec.n == vocab_size && spec.k == dim && spec.type == "BF16", "unsupported draft head");
      const size_t stride = dim * sizeof(uint16_t);
      std::vector<uint8_t> gathered(shortlist.size() * stride);
      for (size_t r = 0; r < shortlist.size(); ++r)
        std::memcpy(gathered.data() + r * stride, base.data + spec.offset + shortlist[r] * stride, stride);
      spec.offset = 0;
      spec.n = static_cast<int>(shortlist.size());
      spec.bytes = gathered.size();
      spec.key = "draft_head.weight";
      load_tensor(*head, spec, gathered.data());
      short_logits = head->alloc<float>(spec.n);
      short_scratch = head->alloc<int>(spec.n / 256);
      std::fprintf(stderr, "NemoChonk draft shortlist %d of %d tokens, target unchanged\n", spec.n, vocab_size);
      return;
    }
    throw std::runtime_error("NemoChonk: missing output projection");
  }
  float *short_logits = nullptr;
  int *short_scratch = nullptr;
  using Graph = sx::command_graph<sx::graph_state::executable>;
  // Indexed by [rows - 1][verify ? 1 : 0][layer_start] for rows in 1..4 (decode & MTP verify).
  std::array<std::array<std::array<std::unique_ptr<Graph>, 40>, 2>, 4> graphs;
  bool use_graphs;

  void set_stage_flags(int card) {
    const int end = (card + 1) * 20;
    for (int i = card * 20; i < end; ++i) {
      auto &l = blocks[i]->l;
      l.prefill = !decoding;
      if (blocks[i]->peer)
        blocks[i]->peer->prefill = l.prefill;
    }
    if (detailed) {
      auto *events = &times[card][decoding];
      for (int i = card * 20; i < end; ++i) {
        blocks[i]->l.events = events;
        blocks[i]->expert_peer_events = &peer_times[1 - card][decoding];
        if (blocks[i]->peer)
          blocks[i]->peer->events = &peer_times[1 - card][decoding];
      }
      if (card == 1) {
        head->events = events;
        if (draft)
          draft->block->l.events = events;
      }
    }
  }

  void stage(int card, int slot, int position, int rows, Phase *phase, bool gdp_verify) {
    PrefillTrace stats;
    stats.sync = sync_copies;
    TraceScope scope(trace && !decoding ? &stats : nullptr);
    float *x = stream[card];
    const int end = (card + 1) * 20;
    set_stage_flags(card);
    const bool graft_on = (engram_graft != nullptr && engram_graft->alpha() != 0.0f);
    auto eligible = [&](int i) {
      if (graft_on && card == 0 && i == 0) return false;
      const auto &b = blocks[i];
      return b->gdp && (!b->moe || b->experts);
    };
    auto &q = queues[card];
    const bool allow_graphs =
        use_graphs && slot == 0 && decoding && rows >= 1 && rows <= 4 && !verify_used_host_tape;
    for (int i = card * 20; i < end;) {
      if (graft_on && card == 0 && i == 1) {
        if (rows <= engram_graft->max_rows()) {
          engram_graft->apply_layer1(q, x, rows);
        } else {
          float *h_devs[1] = {x};
          engram_graft->apply_prefill_tiled(h_devs, rows);
        }
      }
      if (!allow_graphs || !eligible(i)) {
        blocks[i++]->forward(x, slot, position, rows, phase, gdp_verify);
        continue;
      }
      int j = i + 1;
      while (j < end && eligible(j))
        ++j;
      auto &g_slot = graphs[rows - 1][gdp_verify ? 1 : 0][i];
      if (!g_slot) {
        for (int k = i; k < j; ++k) {
          if (gdp_verify && rows > 1)
            blocks[k]->gdp->ensure_verify_tape(blocks[k]->l);
          if (!blocks[k]->l.converted)
            blocks[k]->l.cast_input(blocks[k]->x, 1, 1);
        }
        try {
          sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
          graph.begin_recording(q);
          try {
            for (int k = i; k < j; ++k)
              blocks[k]->forward(x, slot, position, rows, phase, gdp_verify);
          } catch (...) {
            graph.end_recording();
            throw;
          }
          graph.end_recording();
          g_slot = std::make_unique<Graph>(graph.finalize());
        } catch (const sycl::exception &error) {
          if (q.ext_oneapi_get_state() != sx::queue_state::executing)
            throw;
          for (int k = i; k < j; ++k)
            blocks[k]->gdp->cancel_recording(slot, position, rows);
          use_graphs = false;
          std::fprintf(stderr, "NemoChonk disabling command graphs: %s\n", error.what());
          continue;
        }
        if (profile)
          std::fprintf(stderr, "NemoChonk graph card=%d layers=%d..%d rows=%d verify=%d\n", card, i, j - 1, rows,
                       gdp_verify ? 1 : 0);
      } else {
        for (int k = i; k < j; ++k)
          blocks[k]->gdp->replay(slot, position, rows);
      }
      q.ext_oneapi_graph(*g_slot);
      i = j;
    }
    if (prompt_trace)
      stats.report(card, position, rows);
  }

  void stage_batch(int card, const int *slots, const int *positions, int n_seqs, Phase *phase) {
    float *x = stream[card];
    const int end = (card + 1) * 20;
    const bool graft_on = (engram_graft != nullptr && engram_graft->alpha() != 0.0f);
    set_stage_flags(card);
    for (int i = card * 20; i < end; ++i) {
      if (graft_on && card == 0 && i == 1)
        engram_graft->apply_layer1(queues[0], x, n_seqs);
      blocks[i]->forward_batch(x, slots, positions, n_seqs, phase);
    }
  }

  float *stream[2], *final_norm, *gpu_logits;
  sycl::ext::oneapi::bfloat16 *emb;
  using Streams = std::array<float, dim * 3>;
  const int outer;
  float *alternate = nullptr;
  const int batch = configured_prefill_rows();
  const int row_capacity = std::max(kRows, batch);
  std::vector<Streams> transfer = std::vector<Streams>(row_capacity);
  std::vector<uint16_t> embedding_rows = std::vector<uint16_t>(outer * dim);
  int *d_pick = nullptr;
  Winner *d_winners = nullptr;
  bool device_pick = !enabled("XEN_NEMO_HOST_PICK");
  const bool serial = enabled("XEN_NEMO_SERIAL");
  bool device_verify = false;
  bool wide_handoff = false;
  std::vector<float> row;
  int best = -1, pending = -1;

  Impl(const std::string &dir, int context, int snapshots, bool capture, arch::nemochonk::KvMode kv, int chunk,
       int slots, bool copy_lk)
      : base(dir + "/base.gguf"), ctx(context), num_slots(slots), kv_mode(kv), copy_lookup(copy_lk),
        copy_max_rows(std::min(32, configured_prefill_rows())), head_batch(std::max(4, slots)),
        slot_pos(size_t(slots), 0), head_transfer(size_t(std::max(4, slots)) * dim), use_graphs(capture),
        outer(configured_chunk(chunk)), row(vocab_size) {
    ensure(arch::nemochonk::context_supported(ctx), "expected 1..1048576 context");
    ensure(num_slots >= 1 && num_slots <= arch::nemochonk::kMaxSlots, "expected 1..8 slots");
    ensure(snapshots >= 0 && snapshots <= 128, "invalid snapshot capacity");
    cache.resize(size_t(snapshots));
    verify_inputs.resize(size_t(std::max(head_batch, copy_max_rows)), 0);
    step_picks.resize(size_t(std::max(head_batch, copy_max_rows)), 0);
    ensure(!min_margin || device_pick, "adaptive drafts require device picks");
    const bool int8 = enabled("XEN_NEMO_INT8");
    std::fprintf(stderr, "NemoChonk prefill window=%d slots=%d copy_lookup=%d dense_a8=%d expert_a8=%d stage=%d chunk_gdp=%d\n",
                 outer, num_slots, copy_lookup ? 1 : 0, int8 && enabled("XEN_NEMO_DENSE_A8"),
                 enabled("XEN_NEMO_EXPERT_A8"), enabled("XEN_NEMO_STAGE"), enabled("XEN_NEMO_GDP_CHUNK"));
    if (int8)
      std::fprintf(stderr, "NemoChonk experimental INT8 projections and output head, BF16 decode activations\n");
    const char *kv_name = kv_mode == arch::nemochonk::KvMode::int4    ? "int4 (rotated G64), FP8 E4M3 scaled sparse index"
                          : kv_mode == arch::nemochonk::KvMode::int8_v4 ? "int8-v4, FP16 sparse index"
                                                                        : "fp16, FP16 sparse index";
    std::fprintf(stderr, "NemoChonk KV %s (ctx=%d, slots=%d)\n", kv_name, ctx, num_slots);
    int gpu_blocks = 0;
    Index idx = read_index(dir, gpu_blocks);
    auto dev = sycl::device::get_devices(sycl::info::device_type::gpu);
    ensure(dev.size() == 2, "select exactly two B60s or two B70s via ONEAPI_DEVICE_SELECTOR");
    auto first = dev[0].get_info<sycl::info::device::name>();
    auto second = dev[1].get_info<sycl::info::device::name>();
    ensure(arch::nemochonk::supported_pair(first, second, gpu_blocks),
           "expected matching dual B60 or B70 devices (28 GPU blocks require B70s), got " + first + " and " + second);
    std::fprintf(stderr, "NemoChonk %s + %s, %d target INT4 blocks per GPU, %d host MXFP4 blocks\n", first.c_str(),
                 second.c_str(), gpu_blocks, 28 - 2 * gpu_blocks);
    const bool tp = enabled("XEN_NEMO_TP_BACKBONE") || enabled("XEN_NEMO_TP_EXPERTS");
    ensure(!tp || !use_graphs, "TP2 backbone requires eager execution");
    if (enabled("XEN_NEMO_SPLIT_PREFILL")) {
      ensure(enabled("XEN_NEMO_TP_BACKBONE"), "XEN_NEMO_SPLIT_PREFILL requires XEN_NEMO_TP_BACKBONE=1");
      std::fprintf(stderr, "NemoChonk backbone prefill=layer decode=tp2 experts=%s\n",
                   enabled("XEN_NEMO_TP_EXPERTS") ? "distributed" : "layer");
    }
    queues.reserve(tp ? 4 : 2);
    ensure(!detailed || !use_graphs, "XEN_NEMO_EVENTS requires --graphs 0");
    const auto props = detailed ? sycl::property_list{sycl::property::queue::in_order{},
                                                       sycl::property::queue::enable_profiling{}}
                                : sycl::property_list{sycl::property::queue::in_order{}};
    // XEN_NEMO_HOST_HANDOFF=1 (from @deriknel PR #54): keep separate contexts on boards without PCIe P2P.
    const bool host_handoff = !tp && enabled("XEN_NEMO_HOST_HANDOFF");
    if (host_handoff)
      std::fprintf(stderr, "NemoChonk prompt handoff through host memory\n");
    if (tp || (outer >= 1024 && !host_handoff)) {
      if (detailed)
        std::fprintf(stderr, "NemoChonk TP2 kernel profiling uses synchronous host staging for peer transfers\n");
      wide_handoff = !serial && !detailed && !use_graphs && batch > 128;
      device_verify = !serial && !detailed && !use_graphs && enabled("XEN_NEMO_VERIFY_DEVICE");
      sycl::context shared(dev);
      for (int i = 0; i < (tp ? 4 : 2); ++i)
        queues.emplace_back(shared, dev[i % 2], props);
      std::fprintf(stderr, "NemoChonk TP2 dense=%d experts=%d, layer-owned state\n",
                   enabled("XEN_NEMO_TP_BACKBONE"), enabled("XEN_NEMO_TP_EXPERTS"));
    } else {
      for (auto &d : dev)
        queues.emplace_back(d, props);
    }
    if (enabled("XEN_NEMO_VERIFY_DEVICE"))
      std::fprintf(stderr, "NemoChonk verification transfer=%s\n", device_verify ? "device" : "host");
    if (batch > kRows)
      for (size_t i = 0; i < queues.size(); ++i)
        pools[i] = std::make_unique<StageScratch>(queues[i], batch);
    if (enabled("XEN_NEMO_OVERLAP_EP") && enabled("XEN_NEMO_TP_EXPERTS") && enabled("XEN_NEMO_EP") && !serial &&
        !detailed) {
      for (int i = 0; i < 2; ++i)
        expert_stages[i] = std::make_unique<ExpertStage>(queues[i], queues[3 - i], row_capacity);
      std::fprintf(stderr, "NemoChonk asynchronous whole experts per stage\n");
    }
    const auto hot = hot_map(idx);
    const int keep = configured_stage_keep();
    if (enabled("XEN_NEMO_STAGE")) {
      ensure(!std::any_of(hot.begin(), hot.end(), [](const auto &v) { return !v.empty(); }),
             "XEN_NEMO_STAGE requires an empty hot map");
      if (keep)
        std::fprintf(stderr, "NemoChonk persistent staged experts=%d per layer bytes=%zu\n", keep,
                     PrefillStage::cache_bytes(row_capacity, keep));
      std::fprintf(stderr, "NemoChonk GPU prefill staging, 2 x 16 experts per stage, %zu scratch bytes each\n",
                   PrefillStage::scratch(row_capacity));
    }
    for (int i = 0; i < 40; i++) {
      auto &b = blocks[i];
      b = std::make_unique<Block>(queues[i / 20], i, ctx, dir, base.data, idx[i], false, kv_mode, hot[i],
                                  tp ? &queues[3 - i / 20] : nullptr, pools[i / 20].get(), pools[3 - i / 20].get(),
                                  expert_stages[i / 20].get(), num_slots);
      if (!b->h_in.empty() && !b->hot && enabled("XEN_NEMO_STAGE")) {
        auto &stage = staging[i / 20];
        if (!stage)
          stage = std::make_unique<PrefillStage>(b->l.q, row_capacity);
        b->staging = stage.get();
        if (keep)
          b->cache = std::make_unique<PrefillStage::Cache>(b->l, row_capacity, keep);
      }
      if (!b->h_in.empty() && enabled("XEN_NEMO_HOST_WORKER")) {
        auto &worker = workers[i / 20];
        if (!worker)
          worker = std::make_unique<HostWorker>();
        b->worker = worker.get();
      }
      std::fprintf(stderr, "NemoChonk layer %02d card %d %s %s\n", i, i / 20, b->att ? "DSA" : "GDP",
                   b->experts ? "INT4"
                   : b->moe   ? "MXFP4-host"
                   : b->ff    ? "dense"
                              : "no-ffn");
    }
    if (switch_ep) {
      std::vector<Experts *> list[2];
      for (int i = 0; i < 40; ++i)
        if (blocks[i]->experts)
          list[i / 20].push_back(blocks[i]->experts.get());
      ensure(list[0].size() == list[1].size(), "unbalanced expert exchange");
      for (size_t i = 0; i < list[0].size(); ++i)
        pairs.emplace_back(list[0][i], list[1][i]);
      for (int c = 0; c < 2; ++c)
        exchange_scratch[c] = blocks[c * 20]->l.alloc<uint8_t>(Experts::exchange_tile);
      std::fprintf(stderr, "NemoChonk expert placement prefill=layer decode=whole pairs=%zu\n", pairs.size());
    }
    head = std::make_unique<Layer>(queues[1], 40, ctx, pools[1].get());
    for (auto s : idx[40]) {
      if (s.key == "output.weight" && enabled("XEN_NEMO_TP_HEAD")) {
        ensure(device_pick, "TP head requires device picks");
        ensure(s.n == vocab_size && s.k == dim && s.type == "BF16", "unsupported output matrix");
        peer_head = std::make_unique<Layer>(queues[0], 40, ctx);
        peer_input = peer_head->alloc<float>(size_t(head_batch) * dim);
        peer_logits = peer_head->alloc<float>(size_t(head_batch) * half_vocab);
        peer_scratch = peer_head->alloc<int>(size_t(head_batch) * (half_vocab / 256));
        peer_winners = peer_head->alloc<Winner>(size_t(head_batch));
        s.n /= 2;
        s.bytes /= 2;
        load_tensor(*peer_head, s, base.data);
        s.offset += s.bytes;
        std::fprintf(stderr, "NemoChonk TP2 output head, %d rows per card\n", s.n);
      }
      load_tensor(*head, s, base.data);
    }
    stream[0] = blocks[0]->l.alloc<float>(size_t(row_capacity) * dim * 3);
    if (outer >= 1024 && batch < outer && !serial && !detailed && !host_handoff)
      alternate = blocks[0]->l.alloc<float>(size_t(row_capacity) * dim * 3);
    stream[1] = head->alloc<float>(size_t(row_capacity) * dim * 3);
    final_norm = head->alloc<float>(size_t(std::max(head_batch, copy_max_rows)) * dim);
    gpu_logits = head->alloc<float>(size_t(head_batch) * (peer_head ? half_vocab : vocab_size));
    emb = blocks[0]->l.alloc<sycl::ext::oneapi::bfloat16>(size_t(row_capacity) * dim);
    d_pick = head->alloc<int>(size_t(head_batch) * (vocab_size / 256));
    d_winners = head->alloc<Winner>(size_t(head_batch));
    if (gpu_sample_on)
      gpu_sampler.init(*head, peer_head.get(), head_batch);
    std::fprintf(stderr, "NemoChonk rows=%d pick=%s head_batch=%d gpu_sample=%d\n", batch,
                 device_pick ? "device" : "host", head_batch, gpu_sample_on ? 1 : 0);
    for (auto &q : queues)
      q.wait_and_throw();
  }

  void reset_slot(int slot) {
    ensure(slot >= 0 && slot < num_slots, "invalid slot");
    if (engram_graft) engram_graft->reset_slot(slot);
    if (verifying && (verify_multi || verify_slot == slot)) {
      verifying = 0;
      verify_multi = false;
      verify_slots.clear();
      verify_used_host_tape = false;
    }
    draft_time = 0;
    if (draft)
      draft->block->reset(slot);
    slot_pos[size_t(slot)] = 0;
    if (last_slot == slot) {
      best = pending = -1;
      step_n = 0;
      last_head_rows = 0;
    }
    for (auto &b : blocks)
      b->reset(slot);
  }

  void ensure_spill_bounce() {
    for (int c = 0; c < 2; ++c) {
      if (!spill_bounce[c]) {
        spill_bounce[c] = sycl::malloc_host<char>(kSpillBounceBytes, queues[c]);
        ensure(spill_bounce[c] != nullptr, "failed to allocate pinned spill bounce buffer");
      }
    }
  }

  size_t calc_spill_payload_bytes(int pos, bool has_draft) const {
    size_t bytes = snapshot_floats(has_draft) * sizeof(float);
    for (const auto &b : blocks) {
      if (b->att) {
        for (const auto &p : b->att->kv_pieces(0, pos))
          bytes += p.second;
      }
    }
    if (has_draft && draft && pos > 1) {
      for (const auto &p : draft->block->att->kv_pieces(0, pos - 1))
        bytes += p.second;
    }
    return bytes;
  }

  void ram_evict_to_fit(uint64_t keep_key) {
    if (spill_ram_cap == 0)
      return;
    while (spill_ram_bytes > spill_ram_cap && !ram_lru.empty()) {
      const uint64_t k = ram_lru.front();
      ram_lru.pop_front();
      if (k == keep_key) {
        if (ram_lru.empty()) {
          ram_lru.push_back(k);
          break;
        }
        ram_lru.push_back(k);
        continue;
      }
      auto it = ram_recs.find(k);
      if (it == ram_recs.end())
        continue;
      spill_ram_bytes -= it->second.buf.n;
      ram_recs.erase(it);
      ++spill_ram_evicts;
    }
  }

  sycl::event first_card(int slot, const int32_t *tokens, int position, Streams *out, int rows, int offset = 0,
                         bool gdp_verify = false) {
    auto *phase = profile ? &phases[0][decoding] : nullptr;
    const auto before = phase ? Phase::Clock::now() : Phase::Clock::time_point{};
    const auto *table = static_cast<const uint16_t *>(head->tensors.at("token_embd.weight").data);
    for (int i = 0; i < rows; ++i) {
      if (tokens[i] >= vocab_size && vision_store) {
        std::memcpy(embedding_rows.data() + size_t(offset + i) * dim,
                    vision_store->row_ptr(tokens[i] - vocab_size), dim * 2);
      } else {
        ensure(unsigned(tokens[i]) < vocab_size, "token outside vocabulary");
        std::memcpy(embedding_rows.data() + size_t(offset + i) * dim, table + size_t(tokens[i]) * dim, dim * 2);
      }
    }
    auto *e = emb;
    auto *first = stream[0];
    queues[0].memcpy(e, embedding_rows.data() + size_t(offset) * dim, size_t(rows) * dim * 2);
    queues[0].parallel_for(sycl::range<1>(size_t(rows) * dim), [=](sycl::id<1> j) {
      const size_t i = j[0];
      first[i * 3] = first[i * 3 + 1] = first[i * 3 + 2] = float(e[i]);
    });
    stage(0, slot, position, rows, phase, gdp_verify);
    auto done = out ? queues[0].memcpy(out, first, size_t(rows) * sizeof(Streams)) : queues[0].ext_oneapi_submit_barrier();
    if (out)
      done.wait_and_throw();
    if (phase) {
      phase->rows += rows;
      phase->elapsed += Phase::seconds(before);
    }
    return done;
  }

  void second_card(int slot, const Streams *in, int position, int rows, const int32_t *tokens, bool gdp_verify = false,
                   bool prime_draft = true) {
    auto *phase = profile ? &phases[1][decoding] : nullptr;
    const auto before = phase ? Phase::Clock::now() : Phase::Clock::time_point{};
    if (in)
      queues[1].memcpy(stream[1], in, size_t(rows) * sizeof(Streams)).wait_and_throw();
    stage(1, slot, position, rows, phase, gdp_verify);
    if (depth) {
      read_streams(*head, stream[1], "hc_head_read.weight", "output_norm.weight", draft->work_cur(), rows);
      if (prime_draft && !verifying)
        draft->prime(slot, position, tokens, rows);
    }
    if (phase) {
      phase->rows += rows;
      phase->elapsed += Phase::seconds(before);
    }
  }

  void predict(int last) {
    read_streams(*head, stream[1] + size_t(last) * 3 * dim, "hc_head_read.weight", "output_norm.weight", final_norm);
    project_head(final_norm, 1, nullptr, false);
  }

  void project_head(const float *x, int rows = 1, int32_t *out = nullptr, bool confidence = false) {
    ensure(rows >= 1 && rows <= head_batch, "project_head rows exceed head_batch");
    last_head_rows = rows;
    if (!peer_head) {
      head->mv("output.weight", x, gpu_logits, rows);
      select(gpu_logits, rows, out, confidence);
      return;
    }
    if (detailed)
      peer_head->events = head->events == &draft_kernels ? &peer_draft : &times[0][decoding];
    const size_t bytes = size_t(rows) * dim * sizeof(float);
    if (verifying && device_verify) {
      queues[0].memcpy(peer_input, x, bytes, queues[1].ext_oneapi_submit_barrier());
      head->mv("output.weight", x, gpu_logits, rows);
    } else {
      auto ready = queues[1].memcpy(head_transfer.data(), x, bytes);
      head->mv("output.weight", x, gpu_logits, rows);
      ready.wait_and_throw();
      queues[0].memcpy(peer_input, head_transfer.data(), bytes);
    }
    peer_head->mv("output.weight", peer_input, peer_logits, rows);
    pick_rows(*head, gpu_logits, rows, half_vocab, d_pick, d_winners, confidence);
    pick_rows(*peer_head, peer_logits, rows, half_vocab, peer_scratch, peer_winners, confidence);
    auto local = queues[1].memcpy(local_results.data(), d_winners, size_t(rows) * sizeof(Winner));
    queues[0].memcpy(peer_results.data(), peer_winners, size_t(rows) * sizeof(Winner)).wait_and_throw();
    local.wait_and_throw();
    for (int r = 0; r < rows; ++r) {
      const auto winner = merge_winners(peer_results[r], local_results[r], half_vocab);
      ensure(winner.id >= 0, "non-finite logit");
      best = winner.id;
      last_row_max[size_t(r)] = winner.score;
      last_row_pick[size_t(r)] = best;
      if (confidence)
        margin = winner.score - winner.second;
      if (out)
        out[r] = best;
    }
  }

  void select(const float *logits, int count, int32_t *out, bool confidence) {
    if (device_pick) {
      std::array<Winner, arch::nemochonk::kMaxSlots> winners;
      pick_rows(*head, logits, count, vocab_size, d_pick, d_winners, confidence);
      queues[1].memcpy(winners.data(), d_winners, size_t(count) * sizeof(Winner)).wait_and_throw();
      for (int r = 0; r < count; ++r) {
        best = winners[r].id;
        last_row_max[size_t(r)] = winners[r].score;
        last_row_pick[size_t(r)] = best;
        if (confidence)
          margin = winners[r].score - winners[r].second;
        ensure(unsigned(best) < vocab_size, "non-finite logit");
        if (out)
          out[r] = best;
      }
      return;
    }
    for (int r = 0; r < count; ++r) {
      queues[1].memcpy(row.data(), logits + size_t(r) * vocab_size, vocab_size * sizeof(float)).wait_and_throw();
      best = 0;
      for (int i = 0; i < vocab_size; i++) {
        ensure(std::isfinite(row[i]), "non-finite logit");
        if (row[i] > row[best])
          best = i;
      }
      last_row_max[size_t(r)] = row[best];
      last_row_pick[size_t(r)] = best;
      if (out)
        out[r] = best;
    }
  }

  void copy_logits_direct(float *dst_base, int rows) {
    if (peer_head) {
      for (int i = 0; i < rows; ++i) {
        auto *dst = dst_base + size_t(i) * vocab_size;
        queues[0].memcpy(dst, peer_logits + size_t(i) * half_vocab, half_vocab * sizeof(float)).wait_and_throw();
        queues[1].memcpy(dst + half_vocab, gpu_logits + size_t(i) * half_vocab, half_vocab * sizeof(float)).wait_and_throw();
      }
      return;
    }
    queues[1].memcpy(dst_base, gpu_logits, size_t(rows) * vocab_size * sizeof(float)).wait_and_throw();
  }

  void copy_logits(std::vector<float> &out, int rows = 1) {
    if (!device_pick && !verifying && rows == 1 && last_head_rows == 1 && !peer_head) {
      out = row;
      return;
    }
    out.resize(size_t(rows) * vocab_size);
    if (rows <= last_head_rows) {
      copy_logits_direct(out.data(), rows);
      return;
    }
    // Chunked logits readback for wide verify (rows > head_batch): re-project from final_norm on Card 1.
    for (int off = 0; off < rows; off += head_batch) {
      const int n = std::min(head_batch, rows - off);
      project_head(final_norm + size_t(off) * dim, n, nullptr, false);
      copy_logits_direct(out.data() + size_t(off) * vocab_size, n);
    }
    last_head_rows = 0;
  }

  void pipeline(int slot, const int32_t *tokens, int n) {
    const int p0 = slot_pos[size_t(slot)];
    const std::array<float *, 2> slots{stream[0], alternate};
    std::array<std::optional<sycl::event>, 2> consumed;
    auto start = [&](int i) {
      const int buf = (i / batch) % 2;
      auto fence = consumed[buf];
      return std::async(std::launch::async, [&, this, i, buf, fence] {
        if (fence)
          queues[0].ext_oneapi_submit_barrier({*fence});
        stream[0] = slots[buf];
        return first_card(slot, tokens + i, p0 + i, nullptr, std::min(batch, n - i), i, false);
      });
    };
    try {
      auto producer = start(0);
      for (int i = 0; i < n; i += batch) {
        const int buf = (i / batch) % 2, count = std::min(batch, n - i);
        auto ready = producer.get();
        if (trace) {
          PrefillTrace stats;
          stats.sync = sync_copies;
          TraceScope scope(&stats);
          consumed[buf] =
              peer_copy(PrefillTrace::stage, queues[1], stream[1], slots[buf], size_t(count) * sizeof(Streams), ready);
          stats.report(1, p0 + i, 0);
        } else {
          consumed[buf] = queues[1].memcpy(stream[1], slots[buf], size_t(count) * sizeof(Streams), ready);
        }
        if (i + count < n)
          producer = start(i + count);
        second_card(slot, nullptr, p0 + i, count, tokens + i, false, true);
      }
      queues[1].wait_and_throw();
    } catch (...) {
      stream[0] = slots[0];
      for (auto &q : queues)
        q.wait();
      throw;
    }
    stream[0] = slots[0];
  }

  void forward(int slot, const int32_t *tokens, int n) {
    ensure(slot >= 0 && slot < num_slots, "invalid slot");
    int &p = slot_pos[size_t(slot)];
    ensure(n > 0 && n <= ctx - p, "context exhausted");
    place_experts(decoding);
    if (!engram_graft && !decoding && alternate && n > batch) {
      pipeline(slot, tokens, n);
    } else if (!decoding && wide_handoff && n <= batch) {
      if (engram_graft) engram_graft->begin_prefill_chunk(slot, tokens, n);
      auto ready = first_card(slot, tokens, p, nullptr, n, 0, false);
      PrefillTrace stats;
      stats.sync = sync_copies;
      TraceScope scope(trace ? &stats : nullptr);
      peer_copy(PrefillTrace::stage, queues[1], stream[1], stream[0], size_t(n) * sizeof(Streams), ready);
      if (trace)
        stats.report(1, p, 0);
      second_card(slot, nullptr, p, n, tokens, false, true);
    } else if (n <= batch || serial || decoding || engram_graft != nullptr) {
      for (int i = 0; i < n; i += batch) {
        int count = std::min(batch, n - i);
        if (engram_graft) engram_graft->begin_prefill_chunk(slot, tokens + i, count);
        first_card(slot, tokens + i, p + i, transfer.data(), count, 0, false);
        second_card(slot, transfer.data(), p + i, count, tokens + i, false, true);
      }
    } else {
      std::vector<Streams> rows(n);
      std::vector<std::promise<void>> ready(n);
      auto producer = std::async(std::launch::async, [&, this] {
        for (int i = 0; i < n; i += batch) {
          try {
            first_card(slot, tokens + i, p + i, rows.data() + i, std::min(batch, n - i), 0, false);
            ready[i].set_value();
          } catch (...) {
            ready[i].set_exception(std::current_exception());
            return;
          }
        }
      });
      for (int i = 0; i < n; i += batch) {
        ready[i].get_future().get();
        second_card(slot, rows.data() + i, p + i, std::min(batch, n - i), tokens + i, false, true);
      }
      producer.get();
    }
    p += n;
    last_slot = slot;
    best = -1;
    step_n = 1;
    pending = (n - 1) % batch;
    if (decoding) {
      resolve();
      step_picks[0] = best;
    } else {
      queues[1].wait_and_throw();
    }
  }

  void forward_batch(const std::vector<int> &slots, const int32_t *tokens) {
    const int n_seqs = static_cast<int>(slots.size());
    ensure(n_seqs >= 1 && n_seqs <= num_slots, "invalid batch size");
    if (n_seqs == 1) {
      forward(slots[0], tokens, 1);
      return;
    }
    std::array<int, arch::nemochonk::kMaxSlots> positions{};
    uint32_t seen = 0;
    for (int r = 0; r < n_seqs; ++r) {
      const int sl = slots[size_t(r)];
      ensure(sl >= 0 && sl < num_slots && !(seen & (1u << sl)), "invalid or duplicate batch slot");
      ensure(slot_pos[size_t(sl)] < ctx, "context exhausted");
      seen |= (1u << sl);
      positions[size_t(r)] = slot_pos[size_t(sl)];
    }
    place_experts(true);
    if (engram_graft) engram_graft->begin_step_batch(slots, tokens);
    auto *phase0 = profile ? &phases[0][1] : nullptr;
    const auto before0 = phase0 ? Phase::Clock::now() : Phase::Clock::time_point{};
    const auto *table = static_cast<const uint16_t *>(head->tensors.at("token_embd.weight").data);
    for (int i = 0; i < n_seqs; ++i) {
      if (tokens[i] >= vocab_size && vision_store) {
        std::memcpy(embedding_rows.data() + size_t(i) * dim,
                    vision_store->row_ptr(tokens[i] - vocab_size), dim * 2);
      } else {
        ensure(unsigned(tokens[i]) < vocab_size, "token outside vocabulary");
        std::memcpy(embedding_rows.data() + size_t(i) * dim, table + size_t(tokens[i]) * dim, dim * 2);
      }
    }
    auto *e = emb;
    auto *first = stream[0];
    queues[0].memcpy(e, embedding_rows.data(), size_t(n_seqs) * dim * 2);
    queues[0].parallel_for(sycl::range<1>(size_t(n_seqs) * dim), [=](sycl::id<1> j) {
      const size_t i = j[0];
      first[i * 3] = first[i * 3 + 1] = first[i * 3 + 2] = float(e[i]);
    });
    stage_batch(0, slots.data(), positions.data(), n_seqs, phase0);
    queues[0].memcpy(transfer.data(), first, size_t(n_seqs) * sizeof(Streams)).wait_and_throw();
    if (phase0) {
      phase0->rows += n_seqs;
      phase0->elapsed += Phase::seconds(before0);
    }

    auto *phase1 = profile ? &phases[1][1] : nullptr;
    const auto before1 = phase1 ? Phase::Clock::now() : Phase::Clock::time_point{};
    queues[1].memcpy(stream[1], transfer.data(), size_t(n_seqs) * sizeof(Streams)).wait_and_throw();
    stage_batch(1, slots.data(), positions.data(), n_seqs, phase1);
    read_streams(*head, stream[1], "hc_head_read.weight", "output_norm.weight", final_norm, n_seqs);
    if (depth) {
      for (int r = 0; r < n_seqs; ++r) {
        queues[1].memcpy(draft->work_cur(), final_norm + size_t(r) * dim, dim * sizeof(float));
        draft->prime(slots[size_t(r)], positions[size_t(r)], tokens + r, 1);
      }
    }
    if (phase1) {
      phase1->rows += n_seqs;
      phase1->elapsed += Phase::seconds(before1);
    }
    for (int r = 0; r < n_seqs; ++r)
      slot_pos[size_t(slots[size_t(r)])] += 1;
    project_head(final_norm, n_seqs, step_picks.data(), false);
    step_n = n_seqs;
    pending = -1;
    best = step_picks[0];
  }

  std::vector<int32_t> propose(int slot, int32_t token, int count) {
    ensure(slot >= 0 && slot < num_slots, "invalid draft slot");
    const int p = slot_pos[size_t(slot)];
    ensure(depth && p > 0 && count >= 0 && count <= depth && !verifying, "invalid draft request");
    std::vector<int32_t> result;
    const auto start = Phase::Clock::now();
    if (detailed)
      head->events = draft->block->l.events = &draft_kernels;
    for (int i = 0; i < count && p + i + 1 < ctx; ++i) {
      draft->propose(slot, i ? draft->recursive : draft->slot_hist(slot), token, p - 1 + i,
                     detailed ? &draft_phase : nullptr, use_graphs);
      const bool confidence = min_margin > 0 && i + 1 < count;
      if (shortlist.empty()) {
        project_head(draft->recursive, 1, nullptr, confidence);
      } else {
        head->mv("draft_head.weight", draft->recursive, short_logits);
        pick_rows(*head, short_logits, 1, static_cast<int>(shortlist.size()), short_scratch, d_winners, confidence);
        queues[1].memcpy(local_results.data(), d_winners, sizeof(Winner)).wait_and_throw();
        const int id = local_results[0].id;
        ensure(unsigned(id) < shortlist.size(), "non-finite draft logit");
        best = shortlist[id];
        if (confidence)
          margin = local_results[0].score - local_results[0].second;
      }
      token = best;
      result.push_back(token);
      if (confidence && margin < min_margin)
        break;
    }
    if (detailed) {
      draft_phase.rows += result.size();
      head->events = draft->block->l.events = &times[1][decoding];
    }
    if (!result.empty())
      draft_time += Phase::seconds(start);
    best = -1;
    return result;
  }

  void resolve() {
    if (pending < 0)
      return;
    predict(pending);
    pending = -1;
  }
};

Model::Model(const std::string &dir, int context, int snapshots, bool graphs, const std::string &mtp, int depth,
             arch::nemochonk::KvMode kv, int chunk, int slots, bool copy_lookup, int tp, const DFlashParams &dflash,
             double vram_reserve_gib, double card0_later_gib, int64_t kv_pool_tokens) {
  const char *fab_env = std::getenv("XEN_NEMO_TP_FABRIC");
  const bool is_pack = std::filesystem::exists(std::filesystem::path(dir) / "trunk.safetensors");
  const bool use_tp_fabric =
      is_pack || !dflash.dir.empty() || (tp == 1 || tp == 4) || (!fab_env || std::string_view(fab_env) != "0");
  if (use_tp_fabric) {
    TpConfig cfg;
    cfg.dir = dir;
    cfg.tp = tp;
    cfg.context = context;
    cfg.snapshots = snapshots;
    cfg.graphs = graphs;
    cfg.mtp = dflash.dir.empty() ? mtp : std::string{};
    cfg.mtp_depth = dflash.dir.empty() ? depth : 0;
    cfg.kv = kv;
    cfg.chunk = chunk;
    cfg.slots = slots;
    cfg.kv_pool_tokens = kv_pool_tokens;
    cfg.copy_lookup = copy_lookup;
    cfg.vram_reserve_gib = vram_reserve_gib;
    cfg.card0_later_gib = card0_later_gib;
    cfg.dflash_dir = dflash.dir;
    cfg.dflash_depth = dflash.depth;
    cfg.dflash_dense_bytes = dflash.dense_bytes;
    cfg.dflash_cut = dflash.cut;
    cfg.dflash_cut_explicit = dflash.cut_explicit;
    cfg.dflash_defer = dflash.defer;
    cfg.dflash_tree = dflash.tree;
    cfg.dflash_tree_wide = dflash.tree_wide;
    cfg.dflash_tree_noise = dflash.tree_noise;
    tp_impl = make_tp_model(cfg);
    return;
  }
  ensure(tp == 2, "legacy layer-split path requires --tp 2");
  ensure(kv_pool_tokens == 0, "the layer-split path has no shared KV pool");
  impl = std::make_unique<Impl>(dir, context, snapshots, graphs, kv, chunk, slots, copy_lookup);
  if (!mtp.empty()) {
    impl->draft = std::make_unique<Draft>(*impl->head, mtp, kv, slots);
    if (!impl->draft->block->gpu_mtp && enabled("XEN_NEMO_HOST_WORKER")) {
      auto &worker = impl->workers[1];
      if (!worker)
        worker = std::make_unique<HostWorker>();
      impl->draft->block->worker = worker.get();
    }
    impl->init_shortlist(dir);
  }
  set_depth(depth);
}
double Model::draft_seconds() const { return tp_impl ? tp_impl->draft_seconds() : impl->draft_time; }
bool Model::has_dflash() const { return tp_impl && tp_impl->has_dflash(); }
double Model::dflash_draft_ms() const { return tp_impl ? tp_impl->dflash_draft_ms() : 0.0; }
int Model::dflash_passes() const { return tp_impl ? tp_impl->dflash_passes() : 0; }
void Model::draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) {
  if (tp_impl) tp_impl->draft_sampling(slot, key, pos, inv_t);
}
void Model::capture_enable(bool on) {
  ensure(tp_impl != nullptr, "capture_enable requires TP Fabric model path");
  tp_impl->capture_enable(on);
}
bool Model::capture_enabled() const { return tp_impl && tp_impl->capture_enabled(); }
int Model::capture_chunk() const { return tp_impl ? tp_impl->capture_chunk() : 0; }
void Model::capture_take(int rows, std::vector<uint16_t> &taps, std::vector<uint16_t> &head_input,
                         std::vector<int32_t> *picks, std::vector<float> *top1_logp) {
  ensure(tp_impl != nullptr, "capture_take requires TP Fabric model path");
  tp_impl->capture_take(rows, taps, head_input, picks, top1_logp);
}
int Model::prefill_chunk() const { return tp_impl ? tp_impl->prefill_chunk() : impl->outer; }
int Model::slots() const { return tp_impl ? tp_impl->slots() : impl->num_slots; }
int Model::max_rows() const {
  if (tp_impl) return tp_impl->max_rows();
  return std::max({impl->num_slots, impl->depth ? 4 : 1, impl->copy_lookup ? impl->copy_max_rows : 1});
}
int Model::lookup_seg_rows_max() const { return tp_impl ? tp_impl->lookup_seg_rows_max() : (impl->copy_lookup ? impl->copy_max_rows : 0); }
int Model::draft_depth(int sequences) const { return tp_impl ? tp_impl->draft_depth(sequences) : (sequences == 1 ? impl->depth : 0); }
void Model::set_depth(int depth) {
  if (tp_impl) { tp_impl->set_depth(depth); return; }
  const bool any_live = std::any_of(impl->slot_pos.begin(), impl->slot_pos.end(), [](int p) { return p > 0; });
  ensure(depth >= 0 && depth <= 3 && (!depth || impl->draft) && !any_live, "set depth after begin, before prefill");
  impl->depth = depth;
}
void Model::set_vision_store(const arch::nemochonk::PixtralVisionStore *store) {
  if (tp_impl) { tp_impl->set_vision_store(store); return; }
  impl->vision_store = store;
  if (impl->draft)
    impl->draft->vision_store = store;
}
void Model::set_engram_graft(engram_graft::GraftLayer *graft) {
  if (tp_impl) { tp_impl->set_engram_graft(graft); return; }
  if (impl->engram_graft != graft) {
    for (auto &q : impl->queues) q.wait();
    for (auto &r : impl->graphs)
      for (auto &v : r)
        for (auto &g : v) g.reset();
  }
  impl->engram_graft = graft;
  if (graft) graft->init_slots(impl->num_slots, static_cast<int>(impl->cache.size()));
}
sycl::queue *Model::card0_queue() {
  if (tp_impl) return tp_impl->card0_queue();
  return impl->queues.empty() ? nullptr : &impl->queues[0];
}
std::vector<sycl::queue *> Model::card_queues() {
  if (tp_impl) return tp_impl->card_queues();
  if (impl->queues.empty()) return {};
  return {&impl->queues[0]};
}
bool Model::verifies_trees(std::span<const int> slots, std::span<const int> rows) const {
  if (tp_impl) return tp_impl->verifies_trees(slots, rows);
  (void)slots; (void)rows;
  return false;
}

bool Model::own_rows(int sequences) const { return tp_impl && tp_impl->own_rows(sequences); }

std::vector<int> Model::draft_parents(int slot) const {
  if (tp_impl) return tp_impl->draft_parents(slot);
  return {};
}
std::vector<int32_t> Model::first_drafts(int slot, int32_t first, int depth, int sequences) {
  if (tp_impl) return tp_impl->first_drafts(slot, first, depth, sequences);
  ensure(slot >= 0 && slot < impl->num_slots && sequences >= 1, "invalid first_drafts");
  impl->resolve();
  if (sequences != 1 || !impl->depth || depth <= 0)
    return {};
  return impl->propose(slot, first, depth);
}

void Model::verify(const std::vector<SpecSeg> &segments) {
  if (tp_impl) { tp_impl->verify(segments); return; }
  auto &m = *impl;
  ensure(!segments.empty() && (m.depth > 0 || m.copy_lookup) && !m.verifying, "invalid verify state");
  if (segments.size() > 1) {
    const int n_seqs = static_cast<int>(segments.size());
    ensure(n_seqs <= m.num_slots, "too many verify segments");
    uint32_t seen_slots = 0;
    std::vector<int> slots_v(static_cast<size_t>(n_seqs));
    std::vector<int32_t> toks_v(static_cast<size_t>(n_seqs));
    for (int r = 0; r < n_seqs; ++r) {
      const auto &s = segments[static_cast<size_t>(r)];
      ensure(s.slot >= 0 && s.slot < m.num_slots && !s.parent && s.tokens && s.rows == 1,
             "multi-slot verify requires 1-row segments");
      ensure(!(seen_slots & (1u << s.slot)), "duplicate slot in multi-slot verify");
      seen_slots |= (1u << s.slot);
      const int p0 = m.slot_pos[size_t(s.slot)];
      ensure(p0 > 0 && p0 < m.ctx, "invalid multi-slot verify range");
      slots_v[static_cast<size_t>(r)] = s.slot;
      toks_v[static_cast<size_t>(r)] = s.tokens[0];
    }
    m.decoding = true;
    m.forward_batch(slots_v, toks_v.data());
    m.verify_slots = std::move(slots_v);
    if (m.verify_inputs.size() < static_cast<size_t>(n_seqs))
      m.verify_inputs.resize(static_cast<size_t>(n_seqs));
    std::copy_n(toks_v.begin(), n_seqs, m.verify_inputs.begin());
    m.verify_multi = true;
    m.verifying = n_seqs;
    m.verify_used_host_tape = false;
    return;
  }
  auto &s = segments.front();
  ensure(s.slot >= 0 && s.slot < m.num_slots && !s.parent && s.tokens && s.rows >= 1, "invalid verify segment");
  const int p0 = m.slot_pos[size_t(s.slot)];
  ensure(p0 > 0 && s.rows <= m.ctx - p0, "invalid verify range");
  const int max_r = std::max(m.depth ? 4 : 1, m.copy_lookup ? m.copy_max_rows : 1);
  ensure(s.rows <= max_r && s.rows <= m.batch, "verify rows exceed limit");

  m.decoding = true;
  m.place_experts(true);
  m.verify_multi = false;
  m.verify_slots.clear();
  m.verify_slot = s.slot;
  m.verifying = s.rows;
  std::copy_n(s.tokens, s.rows, m.verify_inputs.begin());

  // Use on-device 3-entry GDP tape for MTP <=4 rows; use 0-VRAM host GDP snapshot for wide copy-lookup (>4 rows or no MTP).
  const bool use_host_tape = (s.rows > 4 || m.depth == 0);
  m.verify_used_host_tape = use_host_tape;
  if (use_host_tape && s.rows > 1) {
    const size_t need_floats = snapshot_floats(m.depth > 0);
    if (m.copy_snap_.size() != need_floats)
      m.copy_snap_.resize(need_floats);
    float *dst = m.copy_snap_.data();
    for (const auto &b : m.blocks) {
      if (b->gdp) {
        b->gdp->save(s.slot, dst);
        dst += Gdp::snapshot_floats;
      }
    }
    if (m.depth)
      m.queues[1].memcpy(dst, m.draft->slot_hist(s.slot), dim * sizeof(float));
    m.queues[0].wait_and_throw();
    m.queues[1].wait_and_throw();
  }

  const bool gdp_verify = !use_host_tape;
  if (m.engram_graft) {
    const int seg_slot_arr[1] = {s.slot};
    const int seg_len_arr[1] = {s.rows};
    const int *seg_parent_arr[1] = {s.parent};
    m.engram_graft->begin_verify_segments(seg_slot_arr, seg_len_arr, s.tokens, seg_parent_arr);
  }
  if (m.device_verify) {
    auto ready = m.first_card(s.slot, s.tokens, p0, nullptr, s.rows, 0, gdp_verify);
    m.queues[1].memcpy(m.stream[1], m.stream[0], size_t(s.rows) * sizeof(Impl::Streams), ready);
    m.second_card(s.slot, nullptr, p0, s.rows, s.tokens, gdp_verify, false);
  } else {
    m.first_card(s.slot, s.tokens, p0, m.transfer.data(), s.rows, 0, gdp_verify);
    m.second_card(s.slot, m.transfer.data(), p0, s.rows, s.tokens, gdp_verify, false);
  }

  // Always read normalized final hidden rows into final_norm (supports both MTP and copy-lookup up to 32 rows).
  const float *h_src = nullptr;
  if (m.depth && s.rows <= m.head_batch) {
    h_src = m.draft->work_cur();
  } else {
    read_streams(*m.head, m.stream[1], "hc_head_read.weight", "output_norm.weight", m.final_norm, s.rows);
    h_src = m.final_norm;
  }

  if (s.rows <= m.head_batch) {
    m.project_head(h_src, s.rows, m.step_picks.data(), false);
  } else {
    for (int off = 0; off < s.rows; off += m.head_batch) {
      const int n = std::min(m.head_batch, s.rows - off);
      m.project_head(m.final_norm + size_t(off) * dim, n, m.step_picks.data() + off, false);
    }
    m.last_head_rows = 0; // gpu_logits only holds the last chunk; logits() re-projects from final_norm
  }
  m.pending = m.best = -1;
}

std::vector<std::vector<int32_t>> Model::accept(const std::vector<SpecAccept> &accepted) {
  if (tp_impl) return tp_impl->accept(accepted);
  auto &m = *impl;
  if (m.verify_multi) {
    const int n_seqs = static_cast<int>(m.verify_slots.size());
    ensure(static_cast<int>(accepted.size()) == n_seqs && m.verifying == n_seqs, "invalid multi-slot accept");
    for (int k = 0; k < n_seqs; ++k) {
      const auto &a = accepted[static_cast<size_t>(k)];
      ensure(!a.path && a.next && a.n == 1 && a.depth >= 0 && a.depth <= m.depth, "invalid multi-slot accept item");
    }
    const std::vector<int> slots_done = m.verify_slots;
    m.verifying = 0;
    m.verify_multi = false;
    m.verify_slots.clear();
    m.verify_used_host_tape = false;
    std::vector<std::vector<int32_t>> out(static_cast<size_t>(n_seqs));
    for (int k = 0; k < n_seqs; ++k) {
      const auto &a = accepted[static_cast<size_t>(k)];
      if (m.depth && a.depth > 0)
        out[static_cast<size_t>(k)] = m.propose(slots_done[static_cast<size_t>(k)], a.next[0], a.depth);
    }
    return out;
  }
  ensure(accepted.size() == 1 && m.verifying, "no verify pending");
  auto &a = accepted.front();
  const int slot = m.verify_slot;
  const int p0 = m.slot_pos[size_t(slot)];
  ensure(!a.path && a.next && a.n >= 1 && a.n <= m.verifying && a.depth >= 0 && a.depth <= m.depth, "invalid prefix");
  ensure(std::equal(a.next, a.next + a.n - 1, m.verify_inputs.begin() + 1), "non-prefix acceptance");

  if (a.n < m.verifying) {
    if (m.verify_used_host_tape) {
      // Exact rollback: restore all 32 GDP layers (and draft slot_hist if MTP) from host copy_snap_,
      // rewind DSA to p0, and replay accepted a.n tokens.
      const float *src = m.copy_snap_.data();
      for (auto &b : m.blocks) {
        if (b->gdp) {
          b->gdp->restore(slot, src, p0);
          src += Gdp::snapshot_floats;
        } else {
          b->att->rewind(slot, p0);
        }
      }
      if (m.depth)
        m.queues[1].memcpy(m.draft->slot_hist(slot), src, dim * sizeof(float));
      if (m.engram_graft) m.engram_graft->begin_prefill_chunk(slot, m.verify_inputs.data(), a.n);
      m.first_card(slot, m.verify_inputs.data(), p0, m.transfer.data(), a.n, 0, false);
      m.second_card(slot, m.transfer.data(), p0, a.n, m.verify_inputs.data(), false, false);
    } else {
      for (auto &b : m.blocks) {
        if (b->gdp)
          b->gdp->commit_prefix(slot, a.n, p0 + a.n);
        else
          b->att->rewind(slot, p0 + a.n);
      }
      if (m.engram_graft) m.engram_graft->commit_verify(slot, a.n - 1);
    }
  } else if (m.engram_graft) {
    m.engram_graft->commit_verify(slot, a.n - 1);
  }
  if (m.depth)
    m.draft->prime(slot, p0, m.verify_inputs.data(), a.n);
  m.slot_pos[size_t(slot)] = p0 + a.n;
  m.verifying = 0;
  m.verify_used_host_tape = false;
  if (m.depth && a.depth > 0)
    return {m.propose(slot, a.next[a.n - 1], a.depth)};
  return {{}};
}

int Model::snap_capacity() const { return tp_impl ? tp_impl->snap_capacity() : static_cast<int>(impl->cache.size()); }

bool Model::snap_live(int slot) const {
  if (tp_impl) return tp_impl->snap_live(slot);
  return slot >= 0 && slot < impl->num_slots && snap_capacity() > 0 && impl->slot_pos[size_t(slot)] > 0 &&
         !impl->verifying;
}

void Model::resume(int slot) {
  if (tp_impl) { tp_impl->resume(slot); return; }
  ensure(snap_live(slot), "no live prefix");
  if (impl->depth)
    impl->draft->block->att->rewind(slot, impl->slot_pos[size_t(slot)] - 1);
  impl->draft_time = 0;
  impl->best = impl->pending = -1;
}

int Model::snap_save(int slot) {
  if (tp_impl) return tp_impl->snap_save(slot);
  ensure(slot >= 0 && slot < impl->num_slots && impl->slot_pos[size_t(slot)] > 0 && !impl->verifying,
         "invalid snapshot position");
  for (int id = 0; id < snap_capacity(); ++id) {
    auto &snap = impl->cache[size_t(id)];
    if (snap.pos)
      continue;
    try {
      snap.data.resize(snapshot_floats(impl->depth > 0));
    } catch (const std::bad_alloc &) {
      return -1;
    }
    auto *dst = snap.data.data();
    for (const auto &block : impl->blocks) {
      if (block->gdp) {
        block->gdp->save(slot, dst);
        dst += Gdp::snapshot_floats;
      }
    }
    if (impl->depth)
      impl->queues[1].memcpy(dst, impl->draft->slot_hist(slot), dim * sizeof(float));
    for (auto &q : impl->queues)
      q.wait_and_throw();
    snap.pos = impl->slot_pos[size_t(slot)];
    if (impl->engram_graft) impl->engram_graft->snap_save(slot, id);
    return id;
  }
  return -1;
}

void Model::snap_restore(int slot, int id) {
  if (tp_impl) { tp_impl->snap_restore(slot, id); return; }
  ensure(slot >= 0 && slot < impl->num_slots && id >= 0 && id < snap_capacity(), "invalid snapshot id");
  const auto &snap = impl->cache[size_t(id)];
  ensure(snap.pos > 0 && snap.pos <= impl->slot_pos[size_t(slot)], "snapshot past live prefix");
  ensure(snap.data.size() == snapshot_floats(impl->depth > 0), "snapshot draft mode mismatch");
  const float *src = snap.data.data();
  for (const auto &block : impl->blocks) {
    if (block->gdp) {
      block->gdp->restore(slot, src, snap.pos);
      src += Gdp::snapshot_floats;
    } else {
      block->att->rewind(slot, snap.pos);
    }
  }
  if (impl->depth)
    impl->queues[1].memcpy(impl->draft->slot_hist(slot), src, dim * sizeof(float));
  for (auto &q : impl->queues)
    q.wait_and_throw();
  impl->slot_pos[size_t(slot)] = snap.pos;
  if (impl->engram_graft) impl->engram_graft->snap_restore(slot, id);
  impl->verifying = 0;
  impl->verify_multi = false;
  impl->verify_slots.clear();
  impl->verify_used_host_tape = false;
  resume(slot);
}

void Model::snap_fork(int dst, int src, int id) {
  if (tp_impl) { tp_impl->snap_fork(dst, src, id); return; }
  ensure(dst >= 0 && dst < impl->num_slots && src >= 0 && src < impl->num_slots && id >= 0 && id < snap_capacity(),
         "invalid snap_fork args");
  if (dst == src) {
    snap_restore(dst, id);
    return;
  }
  const auto &snap = impl->cache[size_t(id)];
  ensure(snap.pos > 0 && snap.pos <= impl->slot_pos[size_t(src)], "fork snapshot past source live prefix");
  ensure(snap.data.size() == snapshot_floats(impl->depth > 0), "fork snapshot draft mode mismatch");
  const float *gsrc = snap.data.data();
  for (const auto &block : impl->blocks) {
    if (block->gdp) {
      block->gdp->restore(dst, gsrc, snap.pos);
      gsrc += Gdp::snapshot_floats;
    } else {
      block->att->copy_kv_d2d(dst, src, snap.pos);
    }
  }
  if (impl->depth) {
    impl->draft->block->att->copy_kv_d2d(dst, src, std::max(0, snap.pos - 1));
    impl->queues[1].memcpy(impl->draft->slot_hist(dst), gsrc, dim * sizeof(float));
  }
  for (auto &q : impl->queues)
    q.wait_and_throw();
  impl->slot_pos[size_t(dst)] = snap.pos;
  if (impl->engram_graft) impl->engram_graft->snap_fork(dst, id);
  impl->verifying = 0;
  impl->verify_multi = false;
  impl->verify_slots.clear();
  impl->verify_used_host_tape = false;
  resume(dst);
}

void Model::snap_free(int id) {
  if (tp_impl) { tp_impl->snap_free(id); return; }
  ensure(id >= 0 && id < snap_capacity(), "invalid snapshot id");
  impl->cache[size_t(id)].pos = 0;
  if (impl->engram_graft) impl->engram_graft->snap_free(id);
}

int64_t Model::kv_fill_tokens() const {
  if (tp_impl) return tp_impl->kv_fill_tokens();
  int64_t total = 0;
  for (int p : impl->slot_pos)
    total += int64_t(p);
  return total;
}

int64_t Model::kv_pool_tokens() const { return tp_impl ? tp_impl->kv_pool_tokens() : 0; }
int64_t Model::kv_free_tokens() const { return tp_impl ? tp_impl->kv_free_tokens() : 0; }
bool Model::kv_reserve(int slot, int64_t tokens) { return tp_impl ? tp_impl->kv_reserve(slot, tokens) : true; }
void Model::kv_trim(int slot, int64_t tokens) {
  if (tp_impl) tp_impl->kv_trim(slot, tokens);
}
int64_t Model::kv_held_tokens(int slot) const { return tp_impl ? tp_impl->kv_held_tokens(slot) : 0; }
int Model::kv_page_tokens() const { return tp_impl ? tp_impl->kv_page_tokens() : 64; }
int64_t Model::kv_ahead(int depth) const { return tp_impl ? tp_impl->kv_ahead(depth) : core::StepModel::kv_ahead(depth); }

void Model::kv_release(int slot) {
  if (tp_impl) { tp_impl->kv_release(slot); return; }
  if (slot < 0 || slot >= impl->num_slots)
    return;
  impl->reset_slot(slot);
}

void Model::set_engram_graft_spill_key(const std::string &adapter_sha256, float alpha, float tau) {
  if (tp_impl) {
    tp_impl->set_engram_graft_spill_key(adapter_sha256, alpha, tau);
    return;
  }
  impl->engram_graft_sha256 = adapter_sha256;
  impl->engram_graft_alpha = alpha;
  impl->engram_graft_tau = tau;
}

bool Model::spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) {
  if (tp_impl) return tp_impl->spill_init(dir, cap_bytes, err);
  spill_clear();
  impl->spill_ram_on = false;
  impl->spill_ram_cap = 0;
  impl->spill_ram_bytes = 0;
  impl->spill_ram_evicts = 0;
  impl->disk_spill.reset();
  if (dir.empty())
    return true;
  std::string lower = dir;
  for (char &ch : lower)
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (lower == "ram" || lower == "memory" || lower == "host") {
    impl->spill_ram_on = true;
    impl->spill_ram_cap = cap_bytes;
    return true;
  }
  auto sp = std::make_unique<model::KvSpill>();
  if (!sp->open(dir, cap_bytes, err))
    return false;
  impl->disk_spill = std::move(sp);
  return true;
}

bool Model::spill_on() const {
  if (tp_impl) return tp_impl->spill_on();
  return impl->spill_ram_on || (impl->disk_spill && impl->disk_spill->is_open());
}

bool Model::spill_ephemeral() const { return tp_impl ? tp_impl->spill_ephemeral() : impl->spill_ram_on; }

uint64_t Model::spill_model_tag() const {
  if (tp_impl) return tp_impl->spill_model_tag();
  // Deterministic 64-bit tag encoding arch, kv_mode, ctx, and draft flag.
  uint64_t h = 0x4E454D4F43484F4Eull;
  h ^= uint64_t(impl->kv_mode) * 0x9E3779B97F4A7C15ull;
  h ^= uint64_t(impl->ctx) * 0xBF58476D1CE4E5B9ull;
  h ^= uint64_t(impl->depth > 0 ? 1u : 0u) * 0x94D049BB133111EBull;
  return engram_graft::combine_spill_tag(
      h, impl->engram_graft_sha256, impl->engram_graft_alpha, impl->engram_graft_tau);
}

void Model::spill_clear() {
  if (tp_impl) { tp_impl->spill_clear(); return; }
  impl->ram_recs.clear();
  impl->ram_lru.clear();
  impl->spill_ram_bytes = 0;
  if (impl->disk_spill && impl->disk_spill->is_open()) {
    for (uint64_t k : impl->disk_spill->keys())
      impl->disk_spill->erase(k);
  }
}

uint64_t Model::spill_cap_bytes() const {
  if (tp_impl) return tp_impl->spill_cap_bytes();
  if (impl->spill_ram_on)
    return impl->spill_ram_cap;
  return (impl->disk_spill && impl->disk_spill->is_open()) ? impl->disk_spill->cap_bytes() : 0;
}

size_t Model::spill_record_bytes(int64_t tokens) const {
  if (tp_impl) return tp_impl->spill_record_bytes(tokens);
  if (tokens <= 0 || tokens > impl->ctx)
    return 0;
  return sizeof(NemoSpillHdr) + impl->calc_spill_payload_bytes(int(tokens), impl->depth > 0);
}

uint64_t Model::snap_spill(int slot, int id) {
  if (tp_impl) return tp_impl->snap_spill(slot, id);
  if (!spill_on() || slot < 0 || slot >= impl->num_slots || id < 0 || id >= snap_capacity())
    return 0;
  const auto &snap = impl->cache[size_t(id)];
  const int pos = snap.pos;
  const bool has_draft = impl->depth > 0;
  if (pos <= 0 || pos > impl->slot_pos[size_t(slot)] || snap.data.size() != snapshot_floats(has_draft))
    return 0;

  const size_t payload_bytes = impl->calc_spill_payload_bytes(pos, has_draft);
  const size_t total_bytes = sizeof(NemoSpillHdr) + payload_bytes;
  if (impl->spill_ram_on && impl->spill_ram_cap > 0 && total_bytes > impl->spill_ram_cap)
    return 0;

  NemoSpillHdr hdr;
  hdr.pos = pos;
  hdr.kv_mode = static_cast<int32_t>(impl->kv_mode);
  hdr.has_draft = has_draft ? 1 : 0;
  hdr.payload_bytes = payload_bytes;

  try {
    impl->ensure_spill_bounce();
    for (auto &q : impl->queues)
      q.wait_and_throw();

    if (impl->spill_ram_on) {
      RawBuf buf;
      if (!buf.alloc(total_bytes))
        return 0;
      char *out = buf.p;
      std::memcpy(out, &hdr, sizeof(hdr));
      out += sizeof(hdr);
      const size_t gdp_bytes = snap.data.size() * sizeof(float);
      std::memcpy(out, snap.data.data(), gdp_bytes);
      out += gdp_bytes;

      auto stream_att = [&](Attention &att, int card, int tokens) {
        for (const auto &piece : att.kv_pieces(slot, tokens)) {
          size_t done = 0;
          while (done < piece.second) {
            const size_t chunk = std::min(Impl::kSpillBounceBytes, piece.second - done);
            impl->queues[size_t(card)].memcpy(impl->spill_bounce[card], piece.first + done, chunk).wait_and_throw();
            std::memcpy(out, impl->spill_bounce[card], chunk);
            out += chunk;
            done += chunk;
          }
        }
      };
      for (int i = 0; i < 40; ++i)
        if (impl->blocks[size_t(i)]->att)
          stream_att(*impl->blocks[size_t(i)]->att, i / 20, pos);
      if (has_draft && impl->draft && pos > 1)
        stream_att(*impl->draft->block->att, 1, pos - 1);

      const uint64_t key = impl->spill_next_key++;
      impl->spill_ram_bytes += buf.n;
      impl->ram_recs.emplace(key, Impl::RamRec{pos, has_draft, std::move(buf)});
      impl->ram_lru.push_back(key);
      impl->ram_evict_to_fit(key);
      return key;
    }

    // NVMe path (CRC32-checked via model::KvSpill::Out).
    model::KvSpill::Meta m;
    m.key = impl->disk_spill->next_key();
    m.kind = model::KvSpill::kSnapshot;
    m.slot = slot;
    m.pos = pos;
    m.aux[0] = static_cast<int64_t>(impl->kv_mode);
    m.aux[1] = has_draft ? 1 : 0;
    m.aux[2] = static_cast<int64_t>(spill_model_tag());
    m.aux[3] = static_cast<int64_t>(payload_bytes);
    m.bytes = total_bytes;

    model::KvSpill::Out out;
    std::string err;
    if (!out.open(*impl->disk_spill, m, &err))
      return 0;
    if (!out.write(&hdr, sizeof(hdr)))
      return 0;
    if (!out.write(snap.data.data(), snap.data.size() * sizeof(float)))
      return 0;

    auto stream_att_disk = [&](Attention &att, int card, int tokens) -> bool {
      for (const auto &piece : att.kv_pieces(slot, tokens)) {
        size_t done = 0;
        while (done < piece.second) {
          const size_t chunk = std::min(Impl::kSpillBounceBytes, piece.second - done);
          impl->queues[size_t(card)].memcpy(impl->spill_bounce[card], piece.first + done, chunk).wait_and_throw();
          if (!out.write(impl->spill_bounce[card], chunk))
            return false;
          done += chunk;
        }
      }
      return true;
    };
    for (int i = 0; i < 40; ++i)
      if (impl->blocks[size_t(i)]->att && !stream_att_disk(*impl->blocks[size_t(i)]->att, i / 20, pos))
        return 0;
    if (has_draft && impl->draft && pos > 1 && !stream_att_disk(*impl->draft->block->att, 1, pos - 1))
      return 0;
    if (!out.finish(&err))
      return 0;
    return m.key;
  } catch (...) {
    return 0;
  }
}

bool Model::snap_restore_disk(int slot, uint64_t key) {
  if (tp_impl) return tp_impl->snap_restore_disk(slot, key);
  if (!spill_on() || slot < 0 || slot >= impl->num_slots || key == 0 || impl->verifying)
    return false;
  const bool want_draft = impl->depth > 0;
  try {
    impl->ensure_spill_bounce();
    for (auto &q : impl->queues)
      q.wait_and_throw();

    if (impl->spill_ram_on) {
      auto it = impl->ram_recs.find(key);
      if (it == impl->ram_recs.end() || it->second.buf.n < sizeof(NemoSpillHdr)) {
        impl->reset_slot(slot);
        return false;
      }
      const char *in = it->second.buf.p;
      const size_t avail = it->second.buf.n;
      NemoSpillHdr hdr;
      std::memcpy(&hdr, in, sizeof(hdr));
      in += sizeof(hdr);
      if (hdr.magic != NemoSpillHdr::kMagic || hdr.ver != NemoSpillHdr::kVer ||
          hdr.kv_mode != static_cast<int32_t>(impl->kv_mode) || hdr.has_draft != (want_draft ? 1 : 0) ||
          hdr.pos <= 0 || hdr.pos > impl->ctx) {
        impl->reset_slot(slot);
        return false;
      }
      const size_t expect_payload = impl->calc_spill_payload_bytes(hdr.pos, want_draft);
      if (hdr.payload_bytes != expect_payload || avail != sizeof(NemoSpillHdr) + expect_payload) {
        impl->reset_slot(slot);
        return false;
      }

      const size_t gdp_floats = snapshot_floats(want_draft);
      const size_t gdp_bytes = gdp_floats * sizeof(float);
      std::vector<float> gdp_host(gdp_floats);
      std::memcpy(gdp_host.data(), in, gdp_bytes);
      in += gdp_bytes;

      const float *gsrc = gdp_host.data();
      for (const auto &b : impl->blocks) {
        if (b->gdp) {
          b->gdp->restore(slot, gsrc, hdr.pos);
          gsrc += Gdp::snapshot_floats;
        }
      }
      if (want_draft && impl->draft)
        impl->queues[1].memcpy(impl->draft->slot_hist(slot), gsrc, dim * sizeof(float));

      auto restore_att = [&](Attention &att, int card, int tokens) {
        for (const auto &piece : att.kv_pieces(slot, tokens)) {
          size_t done = 0;
          while (done < piece.second) {
            const size_t chunk = std::min(Impl::kSpillBounceBytes, piece.second - done);
            std::memcpy(impl->spill_bounce[card], in, chunk);
            in += chunk;
            impl->queues[size_t(card)].memcpy(piece.first + done, impl->spill_bounce[card], chunk).wait_and_throw();
            done += chunk;
          }
        }
        att.set_next(slot, tokens);
      };
      for (int i = 0; i < 40; ++i)
        if (impl->blocks[size_t(i)]->att)
          restore_att(*impl->blocks[size_t(i)]->att, i / 20, hdr.pos);
      if (want_draft && impl->draft)
        restore_att(*impl->draft->block->att, 1, std::max(0, hdr.pos - 1));

      for (auto &q : impl->queues)
        q.wait_and_throw();
      impl->slot_pos[size_t(slot)] = hdr.pos;
      impl->verifying = 0;
      impl->verify_multi = false;
      impl->verify_slots.clear();
      impl->verify_used_host_tape = false;
      impl->best = impl->pending = -1;
      impl->draft_time = 0;
      return true;
    }

    // NVMe path (CRC32 verified before committing restored slot).
    model::KvSpill::In in;
    model::KvSpill::Meta meta;
    std::string err;
    if (!in.open(*impl->disk_spill, key, &meta, &err)) {
      impl->reset_slot(slot);
      return false;
    }
    NemoSpillHdr hdr;
    if (in.read(&hdr, sizeof(hdr)) != sizeof(hdr)) {
      impl->reset_slot(slot);
      return false;
    }
    if (hdr.magic != NemoSpillHdr::kMagic || hdr.ver != NemoSpillHdr::kVer ||
        hdr.kv_mode != static_cast<int32_t>(impl->kv_mode) || hdr.has_draft != (want_draft ? 1 : 0) ||
        hdr.pos <= 0 || hdr.pos > impl->ctx || hdr.pos != meta.pos ||
        meta.aux[2] != static_cast<int64_t>(spill_model_tag())) {
      impl->reset_slot(slot);
      return false;
    }
    const size_t expect_payload = impl->calc_spill_payload_bytes(hdr.pos, want_draft);
    if (hdr.payload_bytes != expect_payload) {
      impl->reset_slot(slot);
      return false;
    }
    const size_t gdp_floats = snapshot_floats(want_draft);
    const size_t gdp_bytes = gdp_floats * sizeof(float);
    std::vector<float> gdp_host(gdp_floats);
    if (in.read(gdp_host.data(), gdp_bytes) != gdp_bytes) {
      impl->reset_slot(slot);
      return false;
    }
    const float *gsrc = gdp_host.data();
    for (const auto &b : impl->blocks) {
      if (b->gdp) {
        b->gdp->restore(slot, gsrc, hdr.pos);
        gsrc += Gdp::snapshot_floats;
      }
    }
    if (want_draft && impl->draft)
      impl->queues[1].memcpy(impl->draft->slot_hist(slot), gsrc, dim * sizeof(float));

    auto restore_att_disk = [&](Attention &att, int card, int tokens) -> bool {
      for (const auto &piece : att.kv_pieces(slot, tokens)) {
        size_t done = 0;
        while (done < piece.second) {
          const size_t chunk = std::min(Impl::kSpillBounceBytes, piece.second - done);
          if (in.read(impl->spill_bounce[card], chunk) != chunk)
            return false;
          impl->queues[size_t(card)].memcpy(piece.first + done, impl->spill_bounce[card], chunk).wait_and_throw();
          done += chunk;
        }
      }
      att.set_next(slot, tokens);
      return true;
    };
    for (int i = 0; i < 40; ++i) {
      if (impl->blocks[size_t(i)]->att && !restore_att_disk(*impl->blocks[size_t(i)]->att, i / 20, hdr.pos)) {
        impl->reset_slot(slot);
        return false;
      }
    }
    if (want_draft && impl->draft && !restore_att_disk(*impl->draft->block->att, 1, std::max(0, hdr.pos - 1))) {
      impl->reset_slot(slot);
      return false;
    }
    if (!in.finish(&err)) {
      impl->reset_slot(slot);
      return false;
    }
    for (auto &q : impl->queues)
      q.wait_and_throw();
    impl->slot_pos[size_t(slot)] = hdr.pos;
    if (impl->engram_graft) impl->engram_graft->reset_slot(slot);
    impl->verifying = 0;
    impl->verify_multi = false;
    impl->verify_slots.clear();
    impl->verify_used_host_tape = false;
    impl->best = impl->pending = -1;
    impl->draft_time = 0;
    return true;
  } catch (...) {
    impl->reset_slot(slot);
    return false;
  }
}

void Model::spill_drop(uint64_t kv_key, uint64_t snap_key) {
  if (tp_impl) { tp_impl->spill_drop(kv_key, snap_key); return; }
  auto drop_one = [&](uint64_t key) {
    if (key == 0)
      return;
    if (impl->spill_ram_on) {
      auto it = impl->ram_recs.find(key);
      if (it != impl->ram_recs.end()) {
        impl->spill_ram_bytes -= it->second.buf.n;
        impl->ram_recs.erase(it);
      }
      return;
    }
    if (impl->disk_spill && impl->disk_spill->is_open())
      impl->disk_spill->erase(key);
  };
  drop_one(kv_key);
  if (snap_key != kv_key)
    drop_one(snap_key);
}

bool Model::spill_has(uint64_t key) const {
  if (tp_impl) return tp_impl->spill_has(key);
  if (key == 0)
    return false;
  if (impl->spill_ram_on)
    return impl->ram_recs.find(key) != impl->ram_recs.end();
  return impl->disk_spill && impl->disk_spill->is_open() && impl->disk_spill->has(key);
}

uint64_t Model::spill_disk_bytes() const {
  if (tp_impl) return tp_impl->spill_disk_bytes();
  if (impl->spill_ram_on)
    return impl->spill_ram_bytes;
  return (impl->disk_spill && impl->disk_spill->is_open()) ? impl->disk_spill->stats().bytes : 0;
}

uint64_t Model::spill_evictions() const {
  if (tp_impl) return tp_impl->spill_evictions();
  if (impl->spill_ram_on)
    return impl->spill_ram_evicts;
  return (impl->disk_spill && impl->disk_spill->is_open()) ? impl->disk_spill->stats().evictions : 0;
}

Model::~Model() = default;
int64_t Model::capacity() const { return tp_impl ? tp_impl->capacity() : impl->ctx; }
void Model::begin(int slot) {
  if (tp_impl) { tp_impl->begin(slot); return; }
  impl->reset_slot(slot);
}

void Model::prefill(int slot, const int32_t *tokens, int n, int32_t next) {
  if (tp_impl) { tp_impl->prefill(slot, tokens, n, next); return; }
  ensure(slot >= 0 && slot < impl->num_slots && n > 0 && n <= prefill_chunk() &&
             n <= capacity() - impl->slot_pos[size_t(slot)],
         "prefill limits");
  impl->decoding = false;
  impl->forward(slot, tokens, n);
}

int32_t Model::prefill_pick() {
  if (tp_impl) return tp_impl->prefill_pick();
  impl->resolve();
  ensure(impl->best >= 0, "no prediction");
  return impl->best;
}

void Model::prefill_logits(std::vector<float> &row) {
  if (tp_impl) { tp_impl->prefill_logits(row); return; }
  prefill_pick();
  impl->copy_logits(row, 1);
}

void Model::step(const std::vector<int> &slots, const int32_t *tokens) {
  if (tp_impl) { tp_impl->step(slots, tokens); return; }
  ensure(!slots.empty() && static_cast<int>(slots.size()) <= impl->num_slots, "invalid step batch");
  impl->decoding = true;
  impl->forward_batch(slots, tokens);
}

void Model::picks(int n, int32_t *out) {
  if (tp_impl) { tp_impl->picks(n, out); return; }
  if (impl->verifying) {
    ensure(n == impl->verifying, "verify pick rows");
    std::copy_n(impl->step_picks.data(), n, out);
    return;
  }
  if (impl->step_n > 1) {
    ensure(n == impl->step_n, "batch pick rows");
    std::copy_n(impl->step_picks.data(), n, out);
    return;
  }
  ensure(n == 1, "pick rows");
  *out = prefill_pick();
}

void Model::logits(int n, std::vector<float> &out) {
  if (tp_impl) { tp_impl->logits(n, out); return; }
  if (impl->verifying) {
    ensure(n == impl->verifying, "verify logit rows");
    impl->copy_logits(out, n);
    return;
  }
  if (impl->step_n > 1) {
    ensure(n == impl->step_n, "batch logit rows");
    impl->copy_logits(out, n);
    return;
  }
  ensure(n == 1, "logit rows");
  prefill_logits(out);
}

bool Model::device_sample() const { return tp_impl ? tp_impl->device_sample() : impl->gpu_sample_on; }

bool Model::sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) {
  if (tp_impl) return tp_impl->sample_gpu(rows, reqs, out);
  if (!impl->gpu_sample_on || !reqs || !out || rows < 1)
    return false;
  if (impl->verifying)
    ensure(rows == impl->verifying, "verify gpu sample rows");
  else if (impl->step_n > 1)
    ensure(rows == impl->step_n, "batch gpu sample rows");
  else {
    ensure(rows == 1, "single gpu sample row");
    impl->resolve();
  }
  const int cols1 = impl->peer_head ? Impl::half_vocab : vocab_size;
  const int cols0 = impl->peer_head ? Impl::half_vocab : 0;
  sycl::queue *q0 = impl->peer_head ? &impl->queues[0] : nullptr;
  const float *l0 = impl->peer_head ? impl->peer_logits : nullptr;
  if (rows <= impl->last_head_rows) {
    return impl->gpu_sampler.sample(impl->queues[1], impl->gpu_logits, cols1, q0, l0, cols0, rows, reqs,
                                    impl->last_row_max.data(), impl->last_row_pick.data(), out);
  }
  // Wide verify (rows > head_batch, e.g. --copy-lookup 1 with 9..32 rows): chunk from final_norm on GPU.
  std::vector<int32_t> tmp(size_t(rows), -1);
  for (int off = 0; off < rows; off += impl->head_batch) {
    const int n = std::min(impl->head_batch, rows - off);
    impl->project_head(impl->final_norm + size_t(off) * dim, n, nullptr, false);
    if (!impl->gpu_sampler.sample(impl->queues[1], impl->gpu_logits, cols1, q0, l0, cols0, n, reqs + off,
                                  impl->last_row_max.data(), impl->last_row_pick.data(), tmp.data() + off)) {
      impl->last_head_rows = 0;
      return false;
    }
  }
  impl->last_head_rows = 0;
  std::copy_n(tmp.data(), rows, out);
  return true;
}

bool Model::prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) {
  if (tp_impl) return tp_impl->prefill_sample_gpu(req, out);
  if (!impl->gpu_sample_on)
    return false;
  impl->resolve();
  if (impl->last_head_rows < 1)
    return false;
  const int cols1 = impl->peer_head ? Impl::half_vocab : vocab_size;
  const int cols0 = impl->peer_head ? Impl::half_vocab : 0;
  sycl::queue *q0 = impl->peer_head ? &impl->queues[0] : nullptr;
  const float *l0 = impl->peer_head ? impl->peer_logits : nullptr;
  int32_t tok = -1;
  if (!impl->gpu_sampler.sample(impl->queues[1], impl->gpu_logits, cols1, q0, l0, cols0, 1, &req,
                                impl->last_row_max.data(), impl->last_row_pick.data(), &tok))
    return false;
  out = tok;
  return true;
}
int Model::cand_tiles() const { return tp_impl ? tp_impl->cand_tiles() : 0; }

int Model::logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) {
  return tp_impl ? tp_impl->logits_cands(rows, T, ids, vals) : 0;
}

} // namespace xenithium::nemochonk
