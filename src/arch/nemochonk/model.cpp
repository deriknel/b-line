#include "prefill_trace.hpp"
// NemoChonk Nano Preview, fixed text checkpoint. One sequence, two cards with
// contiguous layer ownership. No CPU attention, hidden host experts or P2P requirement.
#include "xenithium/arch/nemochonk/model.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/kernels/pack.hpp"
#include "layer.hpp"
#include "selection.hpp"
#include "placement.hpp"
#include "experts.hpp"
#include "mtp_experts.hpp"
#include "gdp.hpp"
#include "attention.hpp"
#include "host.hpp"
#include "host_worker.hpp"
#include "staging.hpp"
#include <openssl/evp.h>
#include <atomic>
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
  ensure(cols > 0 && cols <= vocab_size && cols % 256 == 0 && rows >= 1 && rows <= kRows, "invalid pick shape");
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
    l.q.memcpy(t.data, base + s.offset, s.bytes);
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
        bool device_draft = false, bool v4 = false, const std::vector<int> &resident = {},
        sycl::queue *other = nullptr, StageScratch *pool = nullptr, StageScratch *peer_pool = nullptr,
        ExpertStage *stage = nullptr)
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
      gdp = std::make_unique<Gdp>(l);
    else
      att = std::make_unique<Attention>(l, v4);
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
  // One sequence's part of a pass: its state for this block, and its rows' first position and count. The rows of
  // the sequences follow each other in the stream buffers.
  struct Rows {
    Gdp *gdp;
    Attention *att;
    int pos, rows;
  };
  void forward(float *streams, int pos, int rows, Phase *profile, bool verify = false) {
    const Rows one{gdp.get(), att.get(), pos, rows};
    forward(streams, &one, 1, rows, profile, verify);
  }
  // The matrix products run once over all `rows`; each sequence's recurrent state or cache then moves over its
  // own rows. This block's own gdp / att (the active slot's) lends the workspace.
  void forward(float *streams, const Rows *seq, int count, int rows, Phase *profile, bool verify) {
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
    if (gdp) {
      gdp->project(l, x, rows);
      for (int i = 0, first = 0; i < count; first += seq[i++].rows)
        seq[i].gdp->advance(l, *gdp, first, seq[i].rows, rows, seq[i].pos, verify);
      gdp->finish(l, y, rows);
    } else {
      bool sparse = false;
      for (int i = 0; i < count; ++i)
        sparse |= Attention::reads_index(seq[i].pos, seq[i].rows);
      att->project(l, x, rows, sparse);
      for (int i = 0, first = 0; i < count; first += seq[i++].rows)
        seq[i].att->advance(l, *att, first, seq[i].rows, seq[i].pos);
      att->finish(l, y, rows);
    }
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
  void feed(int rows, Phase *profile, HostRequest &request, const std::optional<sycl::event> &expert_done = {}) {
    if (gpu_mtp) {
      // The native kernel takes one row. Rows of several sequences go through it one after the other.
      router(rows);
      for (int r = 0; r < rows; ++r)
        gpu_mtp->step(l.q, z + r * latent, ids + r * routes, weights + r * routes, reduced + r * latent, l.events);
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
// A prompt token's BF16 embedding row: the table's, or for an id at or above the vocabulary what the image
// store says it stands for (an image row, or the break / end token of an image's grid).
const uint16_t *embedding(const uint16_t *table, const ImageRows *images, int32_t token) {
  if (unsigned(token) >= unsigned(vocab_size)) {
    int32_t real = -1;
    const uint16_t *row = images ? images->row(token, real) : nullptr;
    if (row)
      return row;
    token = real;
  }
  ensure(unsigned(token) < unsigned(vocab_size), "token outside vocabulary");
  return table + size_t(token) * dim;
}
struct Draft {
  const ImageRows *images = nullptr;
  using BF = sycl::ext::oneapi::bfloat16;
  std::vector<uint8_t> data;
  std::unique_ptr<Block> block;
  const uint16_t *table;
  BF *emb;
  float *concat, *residual, *recursive, *history;
  float *gathered;  // input rows of several sequences, side by side
  std::vector<uint16_t> staging;
  Draft(Layer &head, const std::string &dir, bool v4) : staging(head.capacity * dim) {
    const auto tensors = read_mtp_index(dir);
    constexpr size_t bytes = 1872648192;
    std::ifstream bin(dir + "/mtp.bin", std::ios::binary | std::ios::ate);
    ensure(bin.tellg() == std::streampos(bytes), "MTP length");
    data.resize(bytes);
    bin.seekg(0);
    ensure(bin.read(reinterpret_cast<char *>(data.data()), bytes) &&
               digest(data.data(), bytes) == "840aa5636fa7473d6f2a945106bdfbe4a054fea6bb145adfd9636dfdc8284f7b",
           "MTP digest");
    block = std::make_unique<Block>(head.q, 41, head.ctx, dir, data.data(), tensors, MtpExperts::enabled(), v4,
                                    std::vector<int>{}, nullptr, head.scratch);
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
    recursive = l.alloc<float>(kRows * dim);
    gathered = l.alloc<float>(kRows * dim);
    history = l.alloc<float>((head.capacity + 1) * dim);
  }
  void project(const float *h, const int32_t *tokens, int rows) {
    auto &b = *block;
    auto &l = b.l;
    for (int i = 0; i < rows; i++) {
      std::memcpy(staging.data() + i * dim, embedding(table, images, tokens[i]), 2 * dim);
    }
    auto *e = emb;
    auto *a = b.x, *u = b.y, *c = concat;
    l.q.memcpy(e, staging.data(), 2 * rows * dim).wait_and_throw();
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
  // history[0] carries the last committed target hidden across chunks.
  // Rebuild accepted pairs from target h, discarding recursive predictions.
  void prime(int pos, const int32_t *tokens, int rows) {
    int skip = pos == 0;
    auto &b = *block;
    int start = pos - 1 + skip;
    b.att->rewind(start);
    if (rows > skip) {
      project(history + skip * dim, tokens + skip, rows - skip);
      b.att->append(b.l, b.x, start, rows - skip);
    }
    b.l.q.memcpy(history, history + rows * dim, dim * sizeof(float));
  }
  void propose(const float *h, int32_t token, int pos, Phase *phase) {
    Attention *own = block->att.get();
    propose(h, &token, &own, &pos, 1, phase);
  }
  // One proposal for each of `rows` sequences: row r continues the sequence whose draft cache is att[r], at pos[r].
  // The results are the rows of `recursive`.
  void propose(const float *h, const int32_t *tokens, Attention *const *att, const int *pos, int rows, Phase *phase) {
    project(h, tokens, rows);
    auto &b = *block;
    auto &l = b.l;
    auto *r = residual, *y = b.y;
    l.rms(r, l.param("ffn_pre_exp_norm.weight"), b.skip, dim, epsilon, rows);
    HostRequest request;
    if (!b.gpu_mtp)
      b.readback(request, rows, phase);
    bool sparse = false;
    for (int i = 0; i < rows; ++i)
      sparse |= Attention::reads_index(pos[i], 1);
    b.att->project(l, b.x, rows, sparse);
    for (int i = 0; i < rows; ++i)
      att[i]->advance(l, *b.att, i, 1, pos[i]);
    b.att->finish(l, y, rows);
    l.q.parallel_for(sycl::range<1>(rows * dim), [=](sycl::id<1> j) { r[j] += y[j]; });
    l.rms(r, l.param("ffn_norm.weight"), b.x, dim, epsilon, rows);
    b.feed(rows, phase, request);
    l.q.parallel_for(sycl::range<1>(rows * dim), [=](sycl::id<1> j) { r[j] += y[j]; });
    l.rms(r, l.param("nextn.shared_head_norm.weight"), recursive, dim, epsilon, rows);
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

namespace sx = sycl::ext::oneapi::experimental;
struct Model::Impl {
  // Both KV prefixes stay in place. The host stores GDP state and, for
  // MTP, the last committed target hidden row, never a draft prediction.
  struct Snapshot {
    int pos = 0, slot = 0;
    std::vector<float> data;
  };
  std::vector<Snapshot> cache;
  // One set of sequence state per slot: the recurrent state of the GDP layers, the caches of the attention layers
  // and of the draft block, the draft's history rows and the counters. The weights are shared. The active slot's
  // set sits in the blocks, the others wait here, and select() swaps pointers, so everything below still runs
  // one sequence. A step of several sequences runs them one after the other.
  struct Seq {
    std::array<std::unique_ptr<Gdp>, 40> gdp;
    std::array<std::unique_ptr<Attention>, 41> att;  // [40]: the draft block's
    float *history = nullptr;
    int pos = 0, verifying = 0, best = -1, pending = -1;
    std::array<int32_t, 4> inputs{}, picks{};
  };
  std::vector<Seq> seqs = std::vector<Seq>(1);
  int active = 0;
  // The slots of the verify that awaits its accept, and the rows of the last step of several sequences (picks,
  // and logits on the host since the device rows are overwritten by the next sequence).
  std::vector<int> order;
  std::vector<int32_t> step_picks;
  std::vector<float> step_logits;
  // A decode step of several sequences runs as one pass: their rows sit one after the other in the stream
  // buffers, so every matrix product reads its weights once for all of them (XEN_NEMO_SHARED_PASS=0 runs the
  // sequences one after the other instead). `parts` is set while such a pass runs, `shared_rows` while its
  // logits are the current ones.
  struct Part {
    int slot, pos, rows;
  };
  std::vector<Part> parts;
  bool shared_verify = false, shared_seen = false;
  int shared_rows = 0;
  float *shared_hidden = nullptr;
  const bool share = [] {
    const char *v = std::getenv("XEN_NEMO_SHARED_PASS");
    return !(v && v[0] == '0');
  }();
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
  double draft_time = 0;
  const float min_margin = draft_margin();
  float margin = 0;
  std::array<float, kRows> margins{};  // per row of the last pick with confidence
  std::array<int32_t, 4> inputs{}, picks{};
  ~Impl() {
    for (auto &q : queues)
      q.wait();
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
  int ctx, pos = 0;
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
    // The prior phase has consumed its expert outputs on the two owner
    // queues. Never resume inference with a partially exchanged stack.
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
      std::fprintf(stderr, "NemoChonk expert_exchange decode=%d bytes_per_card=%zu ms=%.4f\n",
                   decode, pairs.size() * 792 * 1024 * 1024, PrefillTrace::ms(start));
  }
  std::unique_ptr<Layer> head, peer_head;
  static constexpr int half_vocab = vocab_size / 2;
  float *peer_input = nullptr, *peer_logits = nullptr;
  int *peer_scratch = nullptr;
  Winner *peer_winners = nullptr;
  std::array<float, kRows * dim> head_transfer;
  std::array<Winner, kRows> peer_results{}, local_results{};
  std::unique_ptr<Draft> draft;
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
      // Gather before packing. Never take a prefix of the VNNI byte stream.
      const size_t stride = dim * sizeof(uint16_t);
      std::vector<uint8_t> gathered(shortlist.size() * stride);
      for (size_t r = 0; r < shortlist.size(); ++r)
        std::memcpy(gathered.data() + r * stride, base.data + spec.offset + shortlist[r] * stride, stride);
      spec.offset = 0;
      spec.n = static_cast<int>(shortlist.size());
      spec.bytes = gathered.size();
      spec.key = "draft_head.weight";
      load_tensor(*head, spec, gathered.data());
      short_logits = head->alloc<float>(size_t(kRows) * spec.n);
      short_scratch = head->alloc<int>(kRows * (spec.n / 256));
      std::fprintf(stderr, "NemoChonk draft shortlist %d of %d tokens, target unchanged\n", spec.n, vocab_size);
      return;
    }
    throw std::runtime_error("NemoChonk: missing output projection");
  }
  float *short_logits = nullptr;
  int *short_scratch = nullptr;
  using Graph = sx::command_graph<sx::graph_state::executable>;
  std::array<std::unique_ptr<Graph>, 40> graphs;
  bool use_graphs;
  // Decode only. Capture runs of GPU-only GDP blocks. All USM addresses
  // are fixed for the model lifetime. Attention consumes a dynamic position
  // and CPU experts synchronize with the host, so both are graph boundaries.
  void stage(int card, int position, int rows, Phase *phase) {
    PrefillTrace stats;
    stats.sync = sync_copies;
    TraceScope scope(trace && !decoding ? &stats : nullptr);
    float *x = stream[card];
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
    auto eligible = [&](int i) {
      const auto &b = blocks[i];
      return b->gdp && (!b->moe || b->experts);
    };
    if (!parts.empty()) {
      std::vector<Block::Rows> seq(parts.size());
      for (int i = card * 20; i < end; ++i) {
        for (size_t p = 0; p < parts.size(); ++p) {
          const auto &part = parts[p];
          const bool live = part.slot == active;
          seq[p] = {live ? blocks[i]->gdp.get() : seqs[part.slot].gdp[i].get(),
                    live ? blocks[i]->att.get() : seqs[part.slot].att[i].get(), part.pos, part.rows};
        }
        blocks[i]->forward(x, seq.data(), static_cast<int>(seq.size()), rows, phase, shared_verify);
      }
      return;
    }
    auto &q = queues[card];
    for (int i = card * 20; i < end;) {
      if (!use_graphs || !decoding || rows != 1 || !eligible(i)) {
        blocks[i++]->forward(x, position, rows, phase, verifying > 0);
        continue;
      }
      int j = i + 1;
      while (j < end && eligible(j))
        ++j;
      if (!graphs[i]) {
        try {
          sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
          graph.begin_recording(q);
          try {
            for (int k = i; k < j; ++k)
              blocks[k]->forward(x, position, 1, phase);
          } catch (...) {
            graph.end_recording();
            throw;
          }
          graph.end_recording();
          graphs[i] = std::make_unique<Graph>(graph.finalize());
        } catch (const sycl::exception &error) {
          // A replay failure cannot be retried safely. Only recording and
          // finalization have no device side effects to roll back.
          if (q.ext_oneapi_get_state() != sx::queue_state::executing)
            throw;
          for (int k = i; k < j; ++k)
            blocks[k]->gdp->cancel_recording(position);
          use_graphs = false;
          std::fprintf(stderr, "NemoChonk disabling command graphs: %s\n", error.what());
          continue;
        }
        if (profile)
          std::fprintf(stderr, "NemoChonk graph card=%d layers=%d..%d\n", card, i, j - 1);
      } else {
        // Recording advanced these counters on the first call. Subsequent
        // graph submissions only execute device code.
        for (int k = i; k < j; ++k)
          blocks[k]->gdp->replay(position);
      }
      q.ext_oneapi_graph(*graphs[i]);
      i = j;
    }
    if (prompt_trace)
      stats.report(card, position, rows);
  }
  float *stream[2], *final_norm, *gpu_logits;
  sycl::ext::oneapi::bfloat16 *emb;
  using Streams = std::array<float, dim * 3>;
  const ImageRows *images = nullptr;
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
  Impl(const std::string &dir, int context, int snapshots, bool capture, bool v4, int chunk)
      : base(dir + "/base.gguf"), ctx(context), use_graphs(capture), outer(configured_chunk(chunk)), row(vocab_size) {
    ensure(arch::nemochonk::context_supported(ctx), "expected 1..262144 context");
    ensure(snapshots >= 0 && snapshots <= 32, "invalid snapshot capacity");
    cache.resize(snapshots);
    ensure(!min_margin || device_pick, "adaptive drafts require device picks");
    const bool int8 = enabled("XEN_NEMO_INT8");
    std::fprintf(stderr, "NemoChonk prefill window=%d dense_a8=%d expert_a8=%d stage=%d chunk_gdp=%d\n",
                 outer, int8 && enabled("XEN_NEMO_DENSE_A8"), enabled("XEN_NEMO_EXPERT_A8"),
                 enabled("XEN_NEMO_STAGE"), enabled("XEN_NEMO_GDP_CHUNK"));
    if (int8)
      std::fprintf(stderr, "NemoChonk experimental INT8 projections and output head, BF16 decode activations\n");
    std::fprintf(stderr, "NemoChonk KV %s, FP16 sparse index\n", v4 ? "int8-v4" : "fp16");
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
    ensure(!tp || !capture, "TP2 backbone requires eager execution");
    if (enabled("XEN_NEMO_SPLIT_PREFILL")) {
      ensure(enabled("XEN_NEMO_TP_BACKBONE"), "XEN_NEMO_SPLIT_PREFILL requires XEN_NEMO_TP_BACKBONE=1");
      std::fprintf(stderr, "NemoChonk backbone prefill=layer decode=tp2 experts=%s\n",
                   enabled("XEN_NEMO_TP_EXPERTS") ? "distributed" : "layer");
    }
    queues.reserve(tp ? 4 : 2);
    ensure(!detailed || !capture, "XEN_NEMO_EVENTS requires --graphs 0");
    const auto props = detailed ? sycl::property_list{sycl::property::queue::in_order{},
                                                       sycl::property::queue::enable_profiling{}}
                                : sycl::property_list{sycl::property::queue::in_order{}};
    // XEN_NEMO_HOST_HANDOFF=1 keeps the wide window on separate contexts: the stages exchange residual rows
    // through host memory, as the 128-token window does, for boards whose cards cannot copy to each other
    // (no PCI peer-to-peer path between their slots). The first card still prepares the next batch while the
    // second finishes the current one.
    const bool host_handoff = !tp && enabled("XEN_NEMO_HOST_HANDOFF");
    if (host_handoff)
      std::fprintf(stderr, "NemoChonk prompt handoff through host memory\n");
    if (tp || (outer >= 1024 && !host_handoff)) {
      if (detailed)
        std::fprintf(stderr, "NemoChonk TP2 kernel profiling uses synchronous host staging for peer transfers\n");
      // Only a shared context can submit cross-device USM copies with
      // event dependencies. Keep the staged diagnostic and graph paths.
      wide_handoff = !serial && !detailed && !capture && batch > 128;
      device_verify = !serial && !detailed && !capture && enabled("XEN_NEMO_VERIFY_DEVICE");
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
    if (enabled("XEN_NEMO_OVERLAP_EP") && enabled("XEN_NEMO_TP_EXPERTS") && enabled("XEN_NEMO_EP") &&
        !serial && !detailed) {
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
        std::fprintf(stderr, "NemoChonk persistent staged experts=%d per layer bytes=%zu\n",
                     keep, PrefillStage::cache_bytes(row_capacity, keep));
      std::fprintf(stderr, "NemoChonk GPU prefill staging, 2 x 16 experts per stage, %zu scratch bytes each\n",
                   PrefillStage::scratch(row_capacity));
    }
    // A block's load is host work (read, SHA-256, unpack) followed by its own uploads, and blocks share nothing
    // but the read-only mapping, so several load at once: XEN_NEMO_LOAD_THREADS (default 12; 1 with TP2 weights,
    // whose blocks use both cards' queues).
    {
      int threads = 12;
      if (const char *v = std::getenv("XEN_NEMO_LOAD_THREADS")) {
        char *end = nullptr;
        const long n = std::strtol(v, &end, 10);
        ensure(end != v && !*end && n >= 1 && n <= 40, "XEN_NEMO_LOAD_THREADS must be 1..40");
        threads = static_cast<int>(n);
      }
      if (tp)
        threads = 1;
      std::atomic<int> next{0};
      std::atomic<bool> failed{false};
      auto load = [&] {
        for (int i; !failed && (i = next++) < 40;) {
          try {
            blocks[i] = std::make_unique<Block>(queues[i / 20], i, ctx, dir, base.data, idx[i], false, v4, hot[i],
                                                tp ? &queues[3 - i / 20] : nullptr, pools[i / 20].get(),
                                                pools[3 - i / 20].get(), expert_stages[i / 20].get());
          } catch (...) {
            failed = true;
            throw;
          }
        }
      };
      std::vector<std::future<void>> loaders;
      for (int w = 1; w < threads; ++w)
        loaders.push_back(std::async(std::launch::async, load));
      std::exception_ptr error;
      try {
        load();
      } catch (...) {
        error = std::current_exception();
      }
      for (auto &f : loaders) {
        try {
          f.get();
        } catch (...) {
          if (!error)
            error = std::current_exception();
        }
      }
      if (error)
        std::rethrow_exception(error);
    }
    for (int i = 0; i < 40; i++) {
      auto &b = blocks[i];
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
        peer_input = peer_head->alloc<float>(kRows * dim);
        peer_logits = peer_head->alloc<float>(kRows * half_vocab);
        peer_scratch = peer_head->alloc<int>(kRows * (half_vocab / 256));
        peer_winners = peer_head->alloc<Winner>(kRows);
        // Split original rows before VNNI packing and per-row quantization.
        s.n /= 2;
        s.bytes /= 2;
        load_tensor(*peer_head, s, base.data);
        s.offset += s.bytes;
        std::fprintf(stderr, "NemoChonk TP2 output head, %d rows per card\n", s.n);
      }
      load_tensor(*head, s, base.data);
    }
    stream[0] = blocks[0]->l.alloc<float>(row_capacity * dim * 3);
    if (outer >= 1024 && batch < outer && !serial && !detailed && !host_handoff)
      alternate = blocks[0]->l.alloc<float>(row_capacity * dim * 3);
    stream[1] = head->alloc<float>(row_capacity * dim * 3);
    final_norm = head->alloc<float>(dim);
    gpu_logits = head->alloc<float>(kRows * (peer_head ? half_vocab : vocab_size));
    shared_hidden = head->alloc<float>(kRows * dim);
    emb = blocks[0]->l.alloc<sycl::ext::oneapi::bfloat16>(row_capacity * dim);
    d_pick = head->alloc<int>(kRows * (vocab_size / 256));
    d_winners = head->alloc<Winner>(kRows);
    std::fprintf(stderr, "NemoChonk rows=%d pick=%s\n", batch, device_pick ? "device" : "host");
    for (auto &q : queues)
      q.wait_and_throw();
  }
  void stash(Seq &s) {
    for (int i = 0; i < 40; ++i) {
      s.gdp[i] = std::move(blocks[i]->gdp);
      s.att[i] = std::move(blocks[i]->att);
    }
    if (draft) {
      s.att[40] = std::move(draft->block->att);
      s.history = draft->history;
    }
    s.pos = pos, s.verifying = verifying, s.best = best, s.pending = pending;
    s.inputs = inputs, s.picks = picks;
  }
  void load(Seq &s) {
    for (int i = 0; i < 40; ++i) {
      blocks[i]->gdp = std::move(s.gdp[i]);
      blocks[i]->att = std::move(s.att[i]);
    }
    if (draft) {
      draft->block->att = std::move(s.att[40]);
      draft->history = s.history;
    }
    pos = s.pos, verifying = s.verifying, best = s.best, pending = s.pending;
    inputs = s.inputs, picks = s.picks;
  }
  void select(int slot) {
    ensure(slot >= 0 && slot < static_cast<int>(seqs.size()), "slot");
    if (slot == active)
      return;
    // A pending prediction reads the shared stream: take it before another sequence writes there.
    resolve();
    stash(seqs[active]);
    load(seqs[slot]);
    active = slot;
  }
  int pos_of(int slot) const { return slot == active ? pos : seqs[slot].pos; }
  int verifying_of(int slot) const { return slot == active ? verifying : seqs[slot].verifying; }
  // After the draft block is loaded: the state sets of slots 1 .. n - 1 (slot 0's were made with the blocks).
  void add_slots(int n, bool v4) {
    ensure(n >= 1 && n <= 8 && seqs.size() == 1 && !pos, "1..8 slots, before the first prefill");
    seqs.resize(n);
    for (int s = 1; s < n; ++s) {
      auto &q = seqs[s];
      for (int i = 0; i < 40; ++i) {
        if (blocks[i]->gdp)
          q.gdp[i] = std::make_unique<Gdp>(blocks[i]->l);
        else
          q.att[i] = std::make_unique<Attention>(blocks[i]->l, v4);
      }
      if (draft) {
        q.att[40] = std::make_unique<Attention>(draft->block->l, v4);
        q.history = draft->block->l.alloc<float>((head->capacity + 1) * dim);
      }
    }
    for (auto &q : queues)
      q.wait_and_throw();
    if (n > 1)
      std::fprintf(stderr, "NemoChonk %d sequence slots, served in turns\n", n);
  }
  void reset() {
    verifying = 0;
    draft_time = 0;
    if (draft)
      draft->block->reset();
    pos = 0;
    best = pending = -1;
    for (auto &b : blocks)
      b->reset();
  }
  sycl::event first_card(const int32_t *tokens, int position, Streams *out, int rows, int offset = 0) {
    auto *phase = profile ? &phases[0][decoding] : nullptr;
    const auto before = phase ? Phase::Clock::now() : Phase::Clock::time_point{};
    const auto *table = static_cast<const uint16_t *>(head->tensors.at("token_embd.weight").data);
    for (int i = 0; i < rows; ++i) {
      std::memcpy(embedding_rows.data() + (offset + i) * dim, embedding(table, images, tokens[i]), dim * 2);
    }
    auto *e = emb;
    auto *first = stream[0];
    queues[0].memcpy(e, embedding_rows.data() + offset * dim, rows * dim * 2);
    queues[0].parallel_for(sycl::range<1>(rows * dim), [=](sycl::id<1> j) {
      int i = j[0];
      first[i * 3] = first[i * 3 + 1] = first[i * 3 + 2] = float(e[i]);
    });
    stage(0, position, rows, phase);
    auto done = out ? queues[0].memcpy(out, first, rows * sizeof(Streams)) : queues[0].ext_oneapi_submit_barrier();
    if (out)
      done.wait_and_throw();
    if (phase) {
      phase->rows += rows;
      phase->elapsed += Phase::seconds(before);
    }
    return done;
  }
  void second_card(const Streams *in, int position, int rows, const int32_t *tokens) {
    auto *phase = profile ? &phases[1][decoding] : nullptr;
    const auto before = phase ? Phase::Clock::now() : Phase::Clock::time_point{};
    if (in)
      queues[1].memcpy(stream[1], in, rows * sizeof(Streams)).wait_and_throw();
    stage(1, position, rows, phase);
    if (depth && parts.empty()) {
      read_streams(*head, stream[1], "hc_head_read.weight", "output_norm.weight", draft->history + dim, rows);
      if (!verifying)
        draft->prime(position, tokens, rows);
    }
    // Device 1 can still have queued work when submission ends.
    if (phase) {
      phase->rows += rows;
      phase->elapsed += Phase::seconds(before);
    }
  }
  // The rows of `parts` through both cards and the head. Each sequence's output rows go to its draft history,
  // as second_card leaves them for one sequence.
  void shared_pass(const int32_t *tokens, int rows, bool verify, int32_t *picked) {
    ensure(rows >= 1 && rows <= kRows && !parts.empty(), "shared pass rows");
    shared_verify = verify;
    first_card(tokens, 0, transfer.data(), rows);
    second_card(transfer.data(), 0, rows, tokens);
    read_streams(*head, stream[1], "hc_head_read.weight", "output_norm.weight", shared_hidden, rows);
    if (depth) {
      int first = 0;
      for (const auto &part : parts) {
        float *history = part.slot == active ? draft->history : seqs[part.slot].history;
        queues[1].memcpy(history + dim, shared_hidden + first * dim, part.rows * dim * sizeof(float));
        first += part.rows;
      }
    }
    project_head(shared_hidden, rows, picked);
    shared_rows = rows;
    if (!shared_seen) {
      shared_seen = true;
      std::fprintf(stderr, "NemoChonk shared decode pass: %zu sequences, %d rows\n", parts.size(), rows);
    }
  }
  void predict(int last) {
    read_streams(*head, stream[1] + last * 3 * dim, "hc_head_read.weight", "output_norm.weight", final_norm);
    project_head(final_norm);
  }
  void project_head(const float *x, int rows = 1, int32_t *out = nullptr, bool confidence = false) {
    if (!peer_head) {
      head->mv("output.weight", x, gpu_logits, rows);
      select(gpu_logits, rows, out, confidence);
      return;
    }
    if (detailed)
      peer_head->events = head->events == &draft_kernels ? &peer_draft : &times[0][decoding];
    const size_t bytes = rows * dim * sizeof(float);
    if (verifying && device_verify) {
      // Both shards only read x. The two winner readbacks below fence
      // the peer copy and both projections before x can be reused.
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
    auto local = queues[1].memcpy(local_results.data(), d_winners, rows * sizeof(Winner));
    queues[0].memcpy(peer_results.data(), peer_winners, rows * sizeof(Winner)).wait_and_throw();
    local.wait_and_throw();
    for (int r = 0; r < rows; ++r) {
      const auto winner = merge_winners(peer_results[r], local_results[r], half_vocab);
      ensure(winner.id >= 0, "non-finite logit");
      best = winner.id;
      if (confidence)
        margins[r] = margin = winner.score - winner.second;
      if (out)
        out[r] = best;
    }
  }
  void select(const float *logits, int count, int32_t *out, bool confidence) {
    if (device_pick) {
      std::array<Winner, kRows> winners;
      pick_rows(*head, logits, count, vocab_size, d_pick, d_winners, confidence);
      queues[1].memcpy(winners.data(), d_winners, count * sizeof(Winner)).wait_and_throw();
      for (int r = 0; r < count; ++r) {
        best = winners[r].id;
        if (confidence)
          margins[r] = margin = winners[r].score - winners[r].second;
        ensure(unsigned(best) < vocab_size, "non-finite logit");
        if (out)
          out[r] = best;
      }
      return;
    }
    for (int r = 0; r < count; ++r) {
      queues[1].memcpy(row.data(), logits + r * vocab_size, vocab_size * sizeof(float)).wait_and_throw();
      best = 0;
      for (int i = 0; i < vocab_size; i++) {
        ensure(std::isfinite(row[i]), "non-finite logit");
        if (row[i] > row[best])
          best = i;
      }
      if (out)
        out[r] = best;
    }
  }
  void copy_logits(std::vector<float> &out, int rows = 1, bool device = false) {
    if (peer_head) {
      out.resize(size_t(rows) * vocab_size);
      for (int i = 0; i < rows; ++i) {
        auto *dst = out.data() + i * vocab_size;
        queues[0].memcpy(dst, peer_logits + i * half_vocab, half_vocab * sizeof(float)).wait_and_throw();
        queues[1].memcpy(dst + half_vocab, gpu_logits + i * half_vocab, half_vocab * sizeof(float)).wait_and_throw();
      }
      return;
    }
    if (!device_pick && !verifying && !device) {
      out = row;
      return;
    }
    out.resize(size_t(rows) * vocab_size);
    queues[1].memcpy(out.data(), gpu_logits, out.size() * sizeof(float)).wait_and_throw();
  }
  // Keep both residual buffers on device 0. The consumer copies directly
  // into its in-order stream. Only reuse a slot after that copy completes.
  // Each embedding upload has a distinct host slice for the full chunk.
  void pipeline(const int32_t *tokens, int n) {
    const std::array<float *, 2> slots{stream[0], alternate};
    std::array<std::optional<sycl::event>, 2> consumed;
    auto start = [&](int i) {
      const int slot = (i / batch) % 2;
      auto fence = consumed[slot];
      return std::async(std::launch::async, [&, this, i, slot, fence] {
        if (fence)
          queues[0].ext_oneapi_submit_barrier({*fence});
        stream[0] = slots[slot];
        return first_card(tokens + i, pos + i, nullptr, std::min(batch, n - i), i);
      });
    };
    try {
      auto producer = start(0);
      for (int i = 0; i < n; i += batch) {
        const int slot = (i / batch) % 2, count = std::min(batch, n - i);
        auto ready = producer.get();
        if (trace) {
          PrefillTrace stats;
          stats.sync = sync_copies;
          TraceScope scope(&stats);
          consumed[slot] = peer_copy(PrefillTrace::stage, queues[1], stream[1], slots[slot], count * sizeof(Streams), ready);
          stats.report(1, pos + i, 0);
        } else {
          consumed[slot] = queues[1].memcpy(stream[1], slots[slot], count * sizeof(Streams), ready);
        }
        if (i + count < n)
          producer = start(i + count);
        second_card(nullptr, pos + i, count, tokens + i);
      }
      queues[1].wait_and_throw();
    } catch (...) {
      // The future has joined. Drain both queues before reusing uploads.
      stream[0] = slots[0];
      for (auto &q : queues)
        q.wait();
      throw;
    }
    stream[0] = slots[0];
  }
  void forward(const int32_t *tokens, int n) {
    ensure(n > 0 && n <= ctx - pos, "context exhausted");
    place_experts(decoding);
    if (!decoding && alternate && n > batch) {
      pipeline(tokens, n);
    } else if (!decoding && wide_handoff && n <= batch) {
      // A single physical prompt batch needs no producer thread or second
      // buffer. The prefill completion wait below fences embedding reuse.
      auto ready = first_card(tokens, pos, nullptr, n);
      PrefillTrace stats;
      stats.sync = sync_copies;
      TraceScope scope(trace ? &stats : nullptr);
      peer_copy(PrefillTrace::stage, queues[1], stream[1], stream[0], n * sizeof(Streams), ready);
      if (trace)
        stats.report(1, pos, 0);
      second_card(nullptr, pos, n, tokens);
    } else if (n <= batch || serial || decoding) {
      for (int i = 0; i < n; i += batch) {
        int count = std::min(batch, n - i);
        first_card(tokens + i, pos + i, transfer.data(), count);
        second_card(transfer.data(), pos + i, count, tokens + i);
      }
    } else {
      // One in-order queue and one set of recurrent states per stage. Move a
      // complete residual row over host memory after layer 19. The first GPU
      // can begin the next batch while the second finishes the previous one.
      // At most one outer chunk of staging. On a consumer exception
      // the async future joins before any storage or input is released.
      std::vector<Streams> rows(n);
      std::vector<std::promise<void>> ready(n);
      auto producer = std::async(std::launch::async, [&, this] {
        for (int i = 0; i < n; i += batch) {
          try {
            first_card(tokens + i, pos + i, rows.data() + i, std::min(batch, n - i));
            ready[i].set_value();
          } catch (...) {
            ready[i].set_exception(std::current_exception());
            return;
          }
        }
      });
      for (int i = 0; i < n; i += batch) {
        ready[i].get_future().get();
        second_card(rows.data() + i, pos + i, std::min(batch, n - i), tokens + i);
      }
      producer.get();
    }
    pos += n;
    // A non-final prefill chunk needs only recurrent and attention state.
    // Keep its last residual live until the caller asks for a prediction.
    best = -1;
    pending = (n - 1) % batch;
    if (decoding)
      resolve();
    else
      queues[1].wait_and_throw();
  }
  std::vector<int32_t> propose(int32_t token, int count) {
    ensure(depth && pos > 0 && count >= 0 && count <= depth && !verifying, "invalid draft request");
    std::vector<int32_t> result;
    const auto start = Phase::Clock::now();
    // Attribute recursive proposals (including their use of the shared
    // output matrix) separately from target verification and KV repair.
    if (detailed)
      head->events = draft->block->l.events = &draft_kernels;
    for (int i = 0; i < count && pos + i + 1 < ctx; ++i) {
      draft->propose(i ? draft->recursive : draft->history, token, pos - 1 + i, detailed ? &draft_phase : nullptr);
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
      // This proposal is always verified. Skip only its descendants.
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
  // What accept() does after a shared pass, for all its sequences together: the draft cache takes each one's
  // accepted pairs, then every proposal step runs once with a row per sequence still drafting. The values are
  // those of prime() and propose() per sequence; only the calls are shared.
  struct Accepted {
    int slot, pos, n, depth;
    int32_t next;
    std::array<int32_t, 4> inputs;
  };
  std::vector<std::vector<int32_t>> draft_shared(const std::vector<Accepted> &list) {
    const int count = static_cast<int>(list.size());
    auto &b = *draft->block;
    auto &q = b.l.q;
    auto att = [&](int slot) { return slot == active ? b.att.get() : seqs[slot].att[40].get(); };
    auto history = [&](int slot) { return slot == active ? draft->history : seqs[slot].history; };
    const auto start = Phase::Clock::now();
    if (detailed)
      head->events = b.l.events = &draft_kernels;
    // prime(): pair h[t] with token[t + 1] over each sequence's accepted rows.
    std::vector<int32_t> tokens;
    int rows = 0;
    for (const auto &a : list) {
      q.memcpy(draft->gathered + rows * dim, history(a.slot), a.n * dim * sizeof(float));
      tokens.insert(tokens.end(), a.inputs.begin(), a.inputs.begin() + a.n);
      rows += a.n;
    }
    draft->project(draft->gathered, tokens.data(), rows);
    b.att->project_keys(b.l, b.x, rows);
    for (int i = 0, first = 0; i < count; first += list[i++].n) {
      const auto &a = list[i];
      att(a.slot)->rewind(a.pos - 1);
      att(a.slot)->store(b.l, *b.att, first, a.n, a.pos - 1);
      q.memcpy(history(a.slot), history(a.slot) + a.n * dim, dim * sizeof(float));
    }
    // propose(): sequences leave as their depth, the context or a low margin ends their chain.
    std::vector<std::vector<int32_t>> result(count);
    std::vector<int> live;
    std::vector<int32_t> token(count);
    for (int i = 0; i < count; ++i) {
      token[i] = list[i].next;
      if (list[i].depth > 0)
        live.push_back(i);
    }
    for (int step = 0; !live.empty(); ++step) {
      std::vector<int> now, at;
      std::vector<int32_t> in;
      std::vector<Attention *> cache;
      for (int i : live) {
        const auto &a = list[i];
        const int end = a.pos + a.n;  // the sequence's position after this accept
        if (step >= a.depth || end + step + 1 >= ctx)
          continue;
        // The first step reads the last committed row, later ones the sequence's previous proposal.
        const float *from = step ? draft->recursive + size_t(std::find(live.begin(), live.end(), i) - live.begin()) * dim
                                 : history(a.slot);
        q.memcpy(draft->gathered + now.size() * dim, from, dim * sizeof(float));
        now.push_back(i);
        at.push_back(end - 1 + step);
        in.push_back(token[i]);
        cache.push_back(att(a.slot));
      }
      if (now.empty())
        break;
      const int n = static_cast<int>(now.size());
      draft->propose(draft->gathered, in.data(), cache.data(), at.data(), n, detailed ? &draft_phase : nullptr);
      bool confidence = false;
      for (int i : now)
        confidence |= min_margin > 0 && step + 1 < list[i].depth;
      std::vector<int32_t> picked(n);
      if (shortlist.empty()) {
        project_head(draft->recursive, n, picked.data(), confidence);
      } else {
        head->mv("draft_head.weight", draft->recursive, short_logits, n);
        pick_rows(*head, short_logits, n, static_cast<int>(shortlist.size()), short_scratch, d_winners, confidence);
        queues[1].memcpy(local_results.data(), d_winners, n * sizeof(Winner)).wait_and_throw();
        for (int r = 0; r < n; ++r) {
          const int id = local_results[r].id;
          ensure(unsigned(id) < shortlist.size(), "non-finite draft logit");
          picked[r] = shortlist[id];
          margins[r] = local_results[r].score - local_results[r].second;
        }
      }
      live.clear();
      std::vector<int> keep;
      for (int r = 0; r < n; ++r) {
        const int i = now[r];
        token[i] = picked[r];
        result[i].push_back(picked[r]);
        // This proposal is always verified. Skip only its descendants.
        const bool last = min_margin > 0 && step + 1 < list[i].depth && margins[r] < min_margin;
        if (!last)
          keep.push_back(r);
      }
      // Rows that go on move to the front, in order, so `recursive` row k is live[k]'s proposal.
      for (size_t k = 0; k < keep.size(); ++k) {
        if (keep[k] != static_cast<int>(k))
          q.memcpy(draft->recursive + k * dim, draft->recursive + size_t(keep[k]) * dim, dim * sizeof(float));
        live.push_back(now[keep[k]]);
      }
    }
    if (detailed) {
      for (const auto &r : result)
        draft_phase.rows += r.size();
      head->events = b.l.events = &times[1][decoding];
    }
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
             bool v4, int chunk, int slots)
    : impl(std::make_unique<Impl>(dir, context, snapshots, graphs, v4, chunk)) {
  ensure(slots == 1 || !graphs, "several slots require eager execution");
  if (!mtp.empty()) {
    ensure(!graphs, "MTP requires eager execution");
    impl->draft = std::make_unique<Draft>(*impl->head, mtp, v4);
    if (!impl->draft->block->gpu_mtp && enabled("XEN_NEMO_HOST_WORKER")) {
      auto &worker = impl->workers[1];
      if (!worker)
        worker = std::make_unique<HostWorker>();
      impl->draft->block->worker = worker.get();
    }
    impl->init_shortlist(dir);
  }
  impl->add_slots(slots, v4);
  set_depth(depth);
}
int Model::slots() const {
  return static_cast<int>(impl->seqs.size());
}
int Model::seg_rows_max() const {
  return impl->depth ? 4 : 1;
}
double Model::draft_seconds() const {
  return impl->draft_time;
}
int Model::prefill_chunk() const {
  return impl->outer;
}
int Model::max_rows() const {
  return (impl->depth ? 4 : 1) * slots();
}
int Model::draft_depth(int sequences) const {
  return sequences >= 1 && sequences <= slots() ? impl->depth : 0;
}
void Model::set_depth(int depth) {
  ensure(depth >= 0 && depth <= 3 && (!depth || impl->draft) && !impl->pos, "set depth after begin, before prefill");
  impl->depth = depth;
}
std::vector<int32_t> Model::first_drafts(int slot, int32_t first, int depth, int sequences) {
  ensure(sequences >= 1 && sequences <= slots(), "sequence count");
  impl->select(slot);
  impl->resolve();
  return impl->propose(first, depth);
}
void Model::verify(const std::vector<SpecSeg> &segments) {
  auto &m = *impl;
  ensure(!segments.empty() && segments.size() <= m.seqs.size() && m.depth && m.order.empty(), "MTP segments");
  m.place_experts(true);
  m.step_picks.clear();
  m.step_logits.clear();
  m.shared_rows = 0;
  if (segments.size() > 1 && m.share) {
    std::vector<int32_t> tokens;
    m.parts.clear();
    for (auto &s : segments) {
      ensure(std::find(m.order.begin(), m.order.end(), s.slot) == m.order.end(), "one segment per slot");
      m.select(s.slot);
      ensure(m.pos > 0 && !m.verifying && !s.parent && s.tokens && s.rows >= 1 && s.rows <= 4 &&
                 s.rows <= m.ctx - m.pos,
             "invalid verify chain");
      m.decoding = true;
      m.verifying = s.rows;
      std::copy_n(s.tokens, s.rows, m.inputs.begin());
      m.pending = m.best = -1;
      m.parts.push_back({s.slot, m.pos, s.rows});
      m.order.push_back(s.slot);
      tokens.insert(tokens.end(), s.tokens, s.tokens + s.rows);
    }
    m.step_picks.resize(tokens.size());
    m.shared_pass(tokens.data(), static_cast<int>(tokens.size()), true, m.step_picks.data());
    m.parts.clear();
    return;
  }
  std::vector<float> rows;
  for (auto &s : segments) {
    ensure(std::find(m.order.begin(), m.order.end(), s.slot) == m.order.end(), "one segment per slot");
    m.select(s.slot);
    ensure(m.pos > 0 && !m.verifying && !s.parent && s.tokens && s.rows >= 1 && s.rows <= 4 &&
               s.rows <= m.ctx - m.pos,
           "invalid verify chain");
    m.decoding = true;
    m.verifying = s.rows;
    std::copy_n(s.tokens, s.rows, m.inputs.begin());
    if (m.device_verify) {
      // As in prompt pipelining, the consumer queue waits for the producer.
      // Verification always resolves all picks before the next embedding upload.
      auto ready = m.first_card(s.tokens, m.pos, nullptr, s.rows);
      m.queues[1].memcpy(m.stream[1], m.stream[0], s.rows * sizeof(Impl::Streams), ready);
      m.second_card(nullptr, m.pos, s.rows, s.tokens);
    } else {
      m.first_card(s.tokens, m.pos, m.transfer.data(), s.rows);
      m.second_card(m.transfer.data(), m.pos, s.rows, s.tokens);
    }
    m.project_head(m.draft->history + dim, s.rows, m.picks.data());
    m.pending = m.best = -1;
    m.order.push_back(s.slot);
    m.step_picks.insert(m.step_picks.end(), m.picks.begin(), m.picks.begin() + s.rows);
    if (segments.size() > 1) {
      m.copy_logits(rows, s.rows);
      m.step_logits.insert(m.step_logits.end(), rows.begin(), rows.end());
    }
  }
}
std::vector<std::vector<int32_t>> Model::accept(const std::vector<SpecAccept> &accepted) {
  auto &m = *impl;
  ensure(!m.order.empty() && accepted.size() == m.order.size(), "no verify pending");
  const auto order = std::move(m.order);
  m.order.clear();
  m.step_picks.clear();
  m.step_logits.clear();
  m.shared_rows = 0;
  std::vector<std::vector<int32_t>> drafts;
  if (order.size() > 1 && m.share) {
    std::vector<Impl::Accepted> list;
    for (size_t i = 0; i < order.size(); ++i) {
      auto &a = accepted[i];
      m.select(order[i]);
      ensure(m.verifying && !a.path && a.next && a.n >= 1 && a.n <= m.verifying && a.depth >= 0 &&
                 a.depth <= m.depth,
             "invalid prefix");
      ensure(std::equal(a.next, a.next + a.n - 1, m.inputs.begin() + 1), "non-prefix acceptance");
      if (a.n < m.verifying) {
        for (auto &b : m.blocks) {
          if (b->gdp)
            b->gdp->commit_prefix(a.n, m.pos + a.n);
          else
            b->att->rewind(m.pos + a.n);
        }
      }
      list.push_back({order[i], m.pos, a.n, a.depth, a.next[a.n - 1], m.inputs});
      m.pos += a.n;
      m.verifying = 0;
    }
    return m.draft_shared(list);
  }
  for (size_t i = 0; i < order.size(); ++i) {
    auto &a = accepted[i];
    m.select(order[i]);
    ensure(m.verifying && !a.path && a.next && a.n >= 1 && a.n <= m.verifying && a.depth >= 0 && a.depth <= m.depth,
           "invalid prefix");
    ensure(std::equal(a.next, a.next + a.n - 1, m.inputs.begin() + 1), "non-prefix acceptance");
    if (a.n < m.verifying) {
      for (auto &b : m.blocks) {
        if (b->gdp)
          b->gdp->commit_prefix(a.n, m.pos + a.n);
        else
          b->att->rewind(m.pos + a.n);
      }
    }
    m.draft->prime(m.pos, m.inputs.data(), a.n);
    m.pos += a.n;
    m.verifying = 0;
    drafts.push_back(m.propose(a.next[a.n - 1], a.depth));
  }
  return drafts;
}
int Model::snap_capacity() const {
  return static_cast<int>(impl->cache.size());
}
bool Model::snap_live(int slot) const {
  return slot >= 0 && slot < slots() && snap_capacity() > 0 && impl->pos_of(slot) > 0 && !impl->verifying_of(slot);
}
void Model::resume(int slot) {
  ensure(snap_live(slot), "no live prefix");
  impl->select(slot);
  // Proposals may have appended speculative rows even if none were
  // committed. The first new token must pair with history[0] again.
  if (impl->depth)
    impl->draft->block->att->rewind(impl->pos - 1);
  impl->draft_time = 0;
  impl->best = impl->pending = -1;
}
int Model::snap_save(int slot) {
  impl->select(slot);
  ensure(impl->pos > 0 && !impl->verifying, "invalid snapshot position");
  for (int id = 0; id < snap_capacity(); ++id) {
    auto &snap = impl->cache[id];
    if (snap.pos)
      continue;
    snap.data.resize(snapshot_floats(impl->depth > 0));
    auto *dst = snap.data.data();
    for (const auto &block : impl->blocks)
      if (block->gdp) {
        block->gdp->save(dst);
        dst += Gdp::snapshot_floats;
      }
    if (impl->depth)
      impl->queues[1].memcpy(dst, impl->draft->history, dim * sizeof(float));
    for (auto &q : impl->queues)
      q.wait_and_throw();
    snap.pos = impl->pos;
    snap.slot = slot;
    return id;
  }
  return -1;
}
void Model::snap_restore(int slot, int id) {
  ensure(id >= 0 && id < snap_capacity(), "invalid snapshot id");
  const auto &snap = impl->cache[id];
  impl->select(slot);
  ensure(snap.slot == slot && snap.pos > 0 && snap.pos <= impl->pos, "snapshot past live prefix");
  ensure(snap.data.size() == snapshot_floats(impl->depth > 0), "snapshot draft mode mismatch");
  const float *src = snap.data.data();
  for (const auto &block : impl->blocks) {
    if (block->gdp) {
      block->gdp->restore(src, snap.pos);
      src += Gdp::snapshot_floats;
    } else
      block->att->rewind(snap.pos);
  }
  if (impl->depth)
    impl->queues[1].memcpy(impl->draft->history, src, dim * sizeof(float));
  for (auto &q : impl->queues)
    q.wait_and_throw();
  impl->pos = snap.pos;
  impl->verifying = 0;
  resume(slot);
}
// The snapshot's prefix onto another slot: the source's committed cache rows are copied (it may be running), the
// recurrent state and the draft row come from the snapshot.
void Model::snap_fork(int dst, int src, int id) {
  ensure(id >= 0 && id < snap_capacity() && dst != src && src >= 0 && src < slots(), "invalid snapshot fork");
  const auto &snap = impl->cache[id];
  ensure(snap.slot == src && snap.pos > 0 && snap.pos <= impl->pos_of(src), "snapshot past the source's prefix");
  ensure(snap.data.size() == snapshot_floats(impl->depth > 0), "snapshot draft mode mismatch");
  impl->select(dst);
  ensure(!impl->verifying, "fork onto a verifying slot");
  const auto &from = impl->seqs[src];
  const float *data = snap.data.data();
  for (int i = 0; i < 40; ++i) {
    auto &block = *impl->blocks[i];
    if (block.gdp) {
      block.gdp->restore(data, snap.pos);
      data += Gdp::snapshot_floats;
    } else
      block.att->copy_prefix(*from.att[i], snap.pos);
  }
  if (impl->depth) {
    impl->draft->block->att->copy_prefix(*from.att[40], snap.pos - 1);
    impl->queues[1].memcpy(impl->draft->history, data, dim * sizeof(float));
  }
  for (auto &q : impl->queues)
    q.wait_and_throw();
  impl->pos = snap.pos;
  impl->draft_time = 0;
  impl->best = impl->pending = -1;
}
void Model::snap_free(int id) {
  ensure(id >= 0 && id < snap_capacity(), "invalid snapshot id");
  impl->cache[id].pos = 0;
}
Model::~Model() = default;
void Model::set_images(const ImageRows *images) {
  impl->images = images;
  if (impl->draft)
    impl->draft->images = images;
}
int64_t Model::capacity() const {
  return impl->ctx;
}
void Model::begin(int slot) {
  impl->select(slot);
  impl->reset();
}
void Model::prefill(int slot, const int32_t *tokens, int n, int32_t) {
  impl->select(slot);
  ensure(n > 0 && n <= prefill_chunk() && n <= capacity() - impl->pos, "prefill limits");
  impl->step_picks.clear();
  impl->step_logits.clear();
  impl->shared_rows = 0;
  impl->decoding = false;
  impl->forward(tokens, n);
}
int32_t Model::prefill_pick() {
  impl->resolve();
  ensure(impl->best >= 0, "no prediction");
  return impl->best;
}
void Model::prefill_logits(std::vector<float> &row) {
  prefill_pick();
  impl->copy_logits(row);
}
void Model::step(const std::vector<int> &slots, const int32_t *tokens) {
  auto &m = *impl;
  ensure(!slots.empty() && slots.size() <= m.seqs.size() && m.order.empty(), "sequence count");
  m.step_picks.clear();
  m.step_logits.clear();
  m.shared_rows = 0;
  if (slots.size() > 1 && m.share) {
    const int n = static_cast<int>(slots.size());
    m.parts.clear();
    for (int i = 0; i < n; ++i) {
      for (const auto &part : m.parts)
        ensure(part.slot != slots[i], "one row per slot");
      m.select(slots[i]);
      ensure(!m.verifying && m.pos < m.ctx, "context exhausted");
      m.decoding = true;
      m.parts.push_back({slots[i], m.pos, 1});
    }
    m.step_picks.resize(n);
    m.shared_pass(tokens, n, false, m.step_picks.data());
    const auto parts = std::move(m.parts);
    m.parts.clear();
    for (int i = 0; i < n; ++i) {
      m.select(parts[i].slot);
      if (m.depth)
        m.draft->prime(m.pos, tokens + i, 1);
      ++m.pos;
      m.best = m.pending = -1;
    }
    return;
  }
  std::vector<float> row;
  for (size_t i = 0; i < slots.size(); ++i) {
    m.select(slots[i]);
    m.decoding = true;
    m.forward(tokens + i, 1);
    if (slots.size() == 1)
      break;  // picks and logits read this sequence's device row
    ensure(m.best >= 0, "no prediction");
    m.step_picks.push_back(m.best);
    m.copy_logits(row);
    m.step_logits.insert(m.step_logits.end(), row.begin(), row.end());
  }
}
void Model::picks(int n, int32_t *out) {
  if (!impl->step_picks.empty()) {
    ensure(n == static_cast<int>(impl->step_picks.size()), "step pick rows");
    std::copy_n(impl->step_picks.data(), n, out);
    return;
  }
  ensure(n == 1, "pick rows");
  *out = prefill_pick();
}
void Model::logits(int n, std::vector<float> &out) {
  if (impl->shared_rows) {
    ensure(n == impl->shared_rows, "shared pass logit rows");
    impl->copy_logits(out, n, true);
    return;
  }
  if (!impl->step_logits.empty()) {
    ensure(size_t(n) * vocab_size == impl->step_logits.size(), "step logit rows");
    out = impl->step_logits;
    return;
  }
  if (impl->verifying) {
    ensure(n == impl->verifying, "verify logit rows");
    impl->copy_logits(out, n);
    return;
  }
  ensure(n == 1, "logit rows");
  prefill_logits(out);
}
} // namespace xenithium::nemochonk
