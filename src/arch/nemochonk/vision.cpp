#include "vision.hpp"
#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/model/vision.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace xenithium::nemochonk {
namespace {
using bf16 = kernels::vit_bf16;
using kernels::VitAct;

void need(bool ok, const std::string &why) {
  if (!ok)
    throw std::runtime_error("NemoChonk vision: " + why);
}

// y = x * rsqrt(mean(x^2) + eps) * weight per row, in FP32 (the reference's RMSNorm).
template <class In, class Out> sycl::event rms(sycl::queue &q, int rows, int n, const In *x, const float *weight, Out *y) {
  constexpr int lanes = 16;
  return q.parallel_for(sycl::nd_range<1>(size_t(rows) * lanes, lanes), [=](sycl::nd_item<1> it) {
    const size_t r = it.get_group(0);
    const int lane = static_cast<int>(it.get_local_id(0));
    const In *in = x + r * n;
    float sum = 0.f;
    for (int c = lane; c < n; c += lanes) {
      const float v = static_cast<float>(in[c]);
      sum += v * v;
    }
    sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
    const float scale = sycl::rsqrt(sum / n + 1e-5f);
    Out *out = y + r * n;
    for (int c = lane; c < n; c += lanes)
      out[c] = Out(static_cast<float>(in[c]) * scale * weight[c]);
  });
}

// The residual stream stays in FP32: a few patches carry values near 2e5, where a BF16 sum drops a block's update.
sycl::event add(sycl::queue &q, size_t count, float *x, const bf16 *update) {
  return q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) { x[i] += static_cast<float>(update[i]); });
}

// a = silu(a) * b
sycl::event gate(sycl::queue &q, size_t count, bf16 *a, const bf16 *b) {
  return q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
    const float x = static_cast<float>(a[i]);
    a[i] = bf16(x / (1.f + sycl::exp(-x)) * static_cast<float>(b[i]));
  });
}

// The encoder's shape, from the first line of vision.tsv.
struct Shape {
  int hidden = 0, heads = 0, layers = 0, inner = 0, patch = 0, merge = 0, max_side = 0;
  int32_t image_id = -1, break_id = -1, end_id = -1;
  float theta = 10000.f;
  explicit Shape(const std::string &dir) {
    std::ifstream index(dir + "/vision.tsv");
    need(static_cast<bool>(index), "cannot open vision.tsv in " + dir + " (scripts/nemochonk/prepare_vision.py writes it)");
    std::string line, field;
    std::getline(index, line);
    std::istringstream in(line);
    in >> field;
    need(field == "#", "vision.tsv has no header");
    while (in >> field) {
      const auto eq = field.find('=');
      need(eq != std::string::npos, "bad vision.tsv header");
      const std::string key = field.substr(0, eq);
      const double value = std::stod(field.substr(eq + 1));
      if (key == "hidden") hidden = int(value);
      else if (key == "heads") heads = int(value);
      else if (key == "layers") layers = int(value);
      else if (key == "intermediate") inner = int(value);
      else if (key == "patch") patch = int(value);
      else if (key == "merge") merge = int(value);
      else if (key == "max_image") max_side = int(value);
      else if (key == "theta") theta = float(value);
      else if (key == "image_token") image_id = int32_t(value);
      else if (key == "break_token") break_id = int32_t(value);
      else if (key == "end_token") end_id = int32_t(value);
    }
    const bool usable = hidden > 0 && heads > 0 && layers > 0 && inner > 0 && patch > 0 && merge == 2 && hidden % heads == 0 &&
                        (hidden / heads) % 4 == 0 && max_side >= patch * merge && image_id >= 0 && break_id >= 0 && end_id >= 0;
    need(usable, "vision.tsv has no usable header");
  }
  int64_t pixels(int64_t asked) const {
    const int64_t unit = int64_t(patch) * merge;
    return std::clamp<int64_t>(asked, unit * unit, int64_t(max_side) * max_side);
  }
  // Most patches of one image. A grid of merged tokens covers the image, so a side can round up by almost one token.
  int capacity(int64_t asked) const {
    const int64_t unit = int64_t(patch) * merge, cap = pixels(asked);
    int most = 0;
    for (int64_t gw = 1; gw * unit <= max_side; ++gw) {
      const int64_t gh = std::min<int64_t>(cap / (gw * unit * unit) + 1, max_side / unit);
      most = std::max<int>(most, int(gw * gh * merge * merge));
    }
    return most;
  }
  // Device bytes of the workspaces for n patches into a model `width` wide.
  size_t workspace(size_t n, int width) const {
    const size_t hd = hidden / heads;
    return 2 * (n * 3 * patch * patch + 4 * n * hidden + n * 3 * hidden + 2 * n * inner + n / 4 * hidden + 2 * (n / 4) * width) +
           4 * (n * hidden + 2 * n * (hd / 2) + 1);
  }
};

uint64_t fingerprint(const util::Image &img) {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&](const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i)
      h = (h ^ p[i]) * 1099511628211ull;
  };
  const int size[2] = {img.w, img.h};
  mix(reinterpret_cast<const uint8_t *>(size), sizeof size);
  mix(img.rgb.data(), img.rgb.size());
  return h;
}
} // namespace

struct Vision::Impl {
  struct Tensor {
    void *data{};
    int rows{}, cols{};
  };
  struct Entry {
    int64_t base{};
    int grid_h{}, grid_w{};
    uint64_t key{}, used{};
    std::vector<uint16_t> rows;  // [grid_h * grid_w][width]
    int count() const { return grid_h * (grid_w + 1); }
  };

  sycl::queue q;
  std::unordered_map<std::string, Tensor> tensors;
  std::vector<void *> owned;
  size_t bytes = 0;
  const Shape shape;
  const int hidden, heads, layers, inner, patch, merge, max_side;
  const int32_t image_id, break_id, end_id;
  const float theta;
  int width = 0;
  int64_t vocab = 0, pixels = 0;
  int capacity = 0;  // most patches of one image
  size_t keep = 16;
  // Workspaces for the largest image.
  bf16 *pix{}, *y{}, *normed{}, *qkv{}, *att{}, *h1{}, *h3{}, *merged{}, *mid{}, *wide{}, *out{};
  float *x{}, *cs{}, *sn{}, *scale{};

  std::mutex encode_mutex;          // one image on the card at a time
  mutable std::mutex store_mutex;   // the maps below
  std::map<int64_t, std::shared_ptr<Entry>> by_base;
  std::unordered_map<uint64_t, std::shared_ptr<Entry>> by_key;
  int64_t next_base = 0;
  uint64_t tick = 0;

  template <class T> T *device(size_t count) {
    auto *p = sycl::aligned_alloc_device<T>(4096, count, q);
    need(p, "out of device memory");
    owned.push_back(p);
    bytes += count * sizeof(T);
    return p;
  }
  const bf16 *w(const std::string &name) const { return static_cast<const bf16 *>(tensors.at(name).data); }
  const float *g(const std::string &name) const { return static_cast<const float *>(tensors.at(name).data); }

  Impl(const std::string &dir, int card, int64_t vocab_size, int model_width, int64_t max_pixels, int images)
      : shape(dir), hidden(shape.hidden), heads(shape.heads), layers(shape.layers), inner(shape.inner), patch(shape.patch),
        merge(shape.merge), max_side(shape.max_side), image_id(shape.image_id), break_id(shape.break_id), end_id(shape.end_id),
        theta(shape.theta), width(model_width), vocab(vocab_size), keep(static_cast<size_t>(std::max(images, 1))), next_base(vocab_size) {
    auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    need(card >= 0 && card < static_cast<int>(gpus.size()), "no such card");
    q = sycl::queue(gpus[card], sycl::property::queue::in_order{});
    std::ifstream index(dir + "/vision.tsv");
    std::ifstream data(dir + "/vision.bin", std::ios::binary);
    need(index && data, "cannot open vision.tsv / vision.bin in " + dir + " (scripts/nemochonk/prepare_vision.py writes them)");
    std::string line;
    std::vector<char> buffer;
    while (std::getline(index, line)) {
      std::istringstream in(line);
      std::string name, dtype;
      if (line.rfind("#", 0) == 0)
        continue;
      long long rows = 0, cols = 0, offset = 0, size = 0;
      in >> name >> dtype >> rows >> cols >> offset >> size;
      need(!in.fail() && (dtype == "BF16" || dtype == "F32") && size == rows * cols * (dtype == "BF16" ? 2 : 4), "bad index line: " + line);
      buffer.resize(size);
      data.seekg(offset);
      data.read(buffer.data(), size);
      need(data.gcount() == size, "vision.bin is shorter than its index");
      auto *dst = device<char>(size);
      q.memcpy(dst, buffer.data(), size).wait();
      tensors[name] = {dst, int(rows), int(cols)};
    }
    need(tensors.at("w_out").rows == width && tensors.at("patch").cols == 3 * patch * patch, "encoder does not match this model");
    pixels = shape.pixels(max_pixels);
    capacity = shape.capacity(max_pixels);
    const size_t weights = bytes;
    const size_t n = capacity, hd = hidden / heads;
    pix = device<bf16>(n * 3 * patch * patch);
    x = device<float>(n * hidden), y = device<bf16>(n * hidden), normed = device<bf16>(n * hidden);
    qkv = device<bf16>(n * 3 * hidden), att = device<bf16>(n * hidden);
    h1 = device<bf16>(n * inner), h3 = device<bf16>(n * inner);
    merged = device<bf16>(n * hidden), mid = device<bf16>(n / 4 * hidden);
    wide = device<bf16>(n / 4 * width), out = device<bf16>(n / 4 * width);
    cs = device<float>(n * hd / 2), sn = device<float>(n * hd / 2);
    scale = device<float>(1);
    need(bytes - weights == shape.workspace(n, width), "workspace plan out of step with the load");
    const float s = 1.f / std::sqrt(float(hd));
    q.memcpy(scale, &s, sizeof s).wait();
  }
  ~Impl() {
    q.wait();
    for (auto *p : owned)
      sycl::free(p, q);
  }

  // The token grid mistral_common gives an image, under this server's pixel cap as well.
  void grid(int w, int h, int &gw, int &gh) const {
    double fw = w, fh = h;
    const double ratio = std::max({fh / max_side, fw / max_side, std::sqrt(fw * fh / double(pixels))});
    if (ratio > 1) {
      fw = std::max(std::round(fw / ratio), 1.);
      fh = std::max(std::round(fh / ratio), 1.);
    }
    const int unit = patch * merge;
    gw = (int(fw) - 1) / unit + 1;
    gh = (int(fh) - 1) / unit + 1;
    while (int64_t(gw) * gh * merge * merge > capacity)  // rounding up both sides can pass the cap
      (gw >= gh ? gw : gh) -= 1;
  }

  void encode(const util::Image &img, Entry &e) {
    const std::lock_guard<std::mutex> lock(encode_mutex);
    const auto start = std::chrono::steady_clock::now();
    const int unit = patch * merge, hd = hidden / heads, half = hd / 2;
    const int pw = e.grid_w * merge, ph = e.grid_h * merge, n = pw * ph, tokens = e.grid_w * e.grid_h;
    util::Image sized;
    const util::Image *src = &img;
    if (img.w != e.grid_w * unit || img.h != e.grid_h * unit) {
      model::resize_bicubic_u8(img, e.grid_w * unit, e.grid_h * unit, sized);
      src = &sized;
    }
    // Patches as rows of [channel][row][column], normalised with the dataset statistics.
    constexpr float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, dev[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    const int cols = 3 * patch * patch;
    std::vector<bf16> host(size_t(n) * cols);
    for (int py = 0; py < ph; ++py)
      for (int px = 0; px < pw; ++px) {
        bf16 *dst = host.data() + (size_t(py) * pw + px) * cols;
        for (int c = 0; c < 3; ++c)
          for (int ky = 0; ky < patch; ++ky) {
            const uint8_t *row = src->rgb.data() + (size_t(py * patch + ky) * src->w + px * patch) * 3 + c;
            for (int kx = 0; kx < patch; ++kx)
              dst[(c * patch + ky) * patch + kx] = bf16((row[kx * 3] / 255.f - mean[c]) / dev[c]);
          }
      }
    // Rotary angles: the first quarter of a head follows the patch row, the second its column.
    std::vector<float> c(size_t(n) * half), s(size_t(n) * half);
    for (int py = 0; py < ph; ++py)
      for (int px = 0; px < pw; ++px)
        for (int i = 0; i < half; ++i) {
          const bool column = i >= half / 2;
          const int j = column ? 2 * (i - half / 2) + 1 : 2 * i;
          const float angle = float(column ? px : py) * std::pow(theta, -float(2 * j) / float(hd));
          c[(size_t(py) * pw + px) * half + i] = std::cos(angle);
          s[(size_t(py) * pw + px) * half + i] = std::sin(angle);
        }
    q.memcpy(pix, host.data(), host.size() * sizeof(bf16));
    q.memcpy(cs, c.data(), c.size() * sizeof(float));
    q.memcpy(sn, s.data(), s.size() * sizeof(float));

    using kernels::vit_linear;
    vit_linear(q, n, hidden, cols, pix, cols, w("patch"), nullptr, VitAct::none, nullptr, y, hidden);
    rms(q, n, hidden, y, g("ln_pre"), x);
    for (int l = 0; l < layers; ++l) {
      const std::string p = "l" + std::to_string(l) + ".";
      rms(q, n, hidden, x, g(p + "an"), normed);
      vit_linear(q, n, hidden, hidden, normed, hidden, w(p + "q"), nullptr, VitAct::none, nullptr, qkv, 3 * hidden);
      vit_linear(q, n, hidden, hidden, normed, hidden, w(p + "k"), nullptr, VitAct::none, nullptr, qkv + hidden, 3 * hidden);
      vit_linear(q, n, hidden, hidden, normed, hidden, w(p + "v"), nullptr, VitAct::none, nullptr, qkv + 2 * hidden, 3 * hidden);
      kernels::vit_rope(q, n, heads, hd, cs, sn, qkv);
      kernels::vit_attention(q, n, heads, hd, qkv, scale, att);
      vit_linear(q, n, hidden, hidden, att, hidden, w(p + "o"), nullptr, VitAct::none, nullptr, y, hidden);
      add(q, size_t(n) * hidden, x, y);
      rms(q, n, hidden, x, g(p + "fn"), normed);
      vit_linear(q, n, inner, hidden, normed, hidden, w(p + "w1"), nullptr, VitAct::none, nullptr, h1, inner);
      vit_linear(q, n, inner, hidden, normed, hidden, w(p + "w3"), nullptr, VitAct::none, nullptr, h3, inner);
      gate(q, size_t(n) * inner, h1, h3);
      vit_linear(q, n, hidden, inner, h1, inner, w(p + "w2"), nullptr, VitAct::none, nullptr, y, hidden);
      add(q, size_t(n) * hidden, x, y);
    }
    rms(q, n, hidden, x, g("pre_norm"), normed);
    // The four patches of a merged token one after the other: (0,0), (0,1), (1,0), (1,1).
    {
      const bf16 *from = normed;
      bf16 *to = merged;
      const int width_ = hidden, gw = e.grid_w, m = merge;
      q.parallel_for(sycl::range<2>(size_t(tokens) * m * m, size_t(width_)), [=](sycl::id<2> id) {
        const size_t token = id[0] / (m * m), pos = id[0] % (m * m);
        const size_t ty = token / gw, tx = token % gw;
        const size_t patch_row = (ty * m + pos / m) * (size_t(gw) * m) + tx * m + pos % m;
        to[id[0] * width_ + id[1]] = from[patch_row * width_ + id[1]];
      });
    }
    vit_linear(q, tokens, hidden, 4 * hidden, merged, 4 * hidden, w("merge"), nullptr, VitAct::none, nullptr, mid, hidden);
    vit_linear(q, tokens, width, hidden, mid, hidden, w("w_in"), nullptr, VitAct::gelu_tanh, nullptr, wide, width);
    vit_linear(q, tokens, width, width, wide, width, w("w_out"), nullptr, VitAct::none, nullptr, out, width);
    e.rows.resize(size_t(tokens) * width);
    q.memcpy(e.rows.data(), out, e.rows.size() * sizeof(uint16_t)).wait_and_throw();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "NemoChonk vision: %d x %d image -> %d x %d tokens (%d patches) in %.0f ms\n", img.w, img.h, e.grid_w,
                 e.grid_h, n, ms);
    if (const char *path = std::getenv("XEN_NEMO_VISION_DUMP")) {
      std::ofstream f(path, std::ios::binary);
      const int32_t head[3] = {e.grid_h, e.grid_w, width};
      f.write(reinterpret_cast<const char *>(head), sizeof head);
      f.write(reinterpret_cast<const char *>(e.rows.data()), e.rows.size() * sizeof(uint16_t));
    }
  }
};

Vision::Vision(const std::string &dir, int card, int64_t vocab, int width, int64_t max_pixels, int images)
    : impl(std::make_unique<Impl>(dir, card, vocab, width, max_pixels, images)) {
  std::fprintf(stderr, "NemoChonk vision on card %d: %d blocks, images up to %lld pixels (%d patches), %.2f GiB\n", card,
               impl->layers, static_cast<long long>(impl->pixels), impl->capacity, impl->bytes / 1073741824.);
}
Vision::~Vision() = default;
int32_t Vision::image_token() const { return impl->image_id; }
int64_t Vision::max_pixels() const { return impl->pixels; }
size_t Vision::device_bytes() const { return impl->bytes; }
size_t Vision::plan_bytes(const std::string &dir, int64_t max_pixels) {
  const Shape shape(dir);
  std::error_code failed;
  const auto weights = std::filesystem::file_size(dir + "/vision.bin", failed);
  need(!failed, "cannot open vision.bin in " + dir);
  const size_t n = shape.capacity(max_pixels);
  // The attention kernel keeps FP32 scores of [heads][patches][patches] for the image in hand.
  return weights + shape.workspace(n, 3072) + size_t(shape.heads) * n * n * sizeof(float);
}

bool Vision::add_image(const util::Image &img, Tokens &out, int &status, std::string &err, uint64_t) {
  auto &m = *impl;
  if (img.w < 1 || img.h < 1 || img.rgb.size() != size_t(img.w) * img.h * 3) {
    status = 400;
    err = "empty or malformed image";
    return false;
  }
  const uint64_t key = fingerprint(img);
  std::shared_ptr<Impl::Entry> entry;
  {
    const std::lock_guard<std::mutex> lock(m.store_mutex);
    if (auto it = m.by_key.find(key); it != m.by_key.end())
      entry = it->second;
  }
  if (!entry) {
    auto fresh = std::make_shared<Impl::Entry>();
    fresh->key = key;
    m.grid(img.w, img.h, fresh->grid_w, fresh->grid_h);
    try {
      m.encode(img, *fresh);
    } catch (const std::exception &e) {
      status = 503;
      err = std::string("image encoder failed: ") + e.what();
      return false;
    }
    const std::lock_guard<std::mutex> lock(m.store_mutex);
    if (auto it = m.by_key.find(key); it != m.by_key.end()) {
      entry = it->second;  // another request encoded the same picture meanwhile
    } else {
      if (m.next_base + fresh->count() > INT32_MAX) {
        status = 503;
        err = "image ids exhausted: restart the server";
        return false;
      }
      fresh->base = m.next_base;
      m.next_base += fresh->count();
      m.by_key[key] = fresh;
      m.by_base[fresh->base] = fresh;
      entry = fresh;
      // Forget the least recently used pictures no request holds. Their ids are never issued again.
      while (m.by_key.size() > m.keep) {
        auto oldest = m.by_key.end();
        for (auto it = m.by_key.begin(); it != m.by_key.end(); ++it)
          if (it->second.use_count() == 2 && it->second != entry && (oldest == m.by_key.end() || it->second->used < oldest->second->used))
            oldest = it;
        if (oldest == m.by_key.end())
          break;
        m.by_base.erase(oldest->second->base);
        m.by_key.erase(oldest);
      }
    }
  }
  {
    const std::lock_guard<std::mutex> lock(m.store_mutex);
    entry->used = ++m.tick;
  }
  out.base = entry->base;
  out.count = entry->count();
  out.lease = entry;
  return true;
}

const uint16_t *Vision::row(int32_t id, int32_t &token) const {
  auto &m = *impl;
  token = -1;
  const std::lock_guard<std::mutex> lock(m.store_mutex);
  auto it = m.by_base.upper_bound(id);
  if (it == m.by_base.begin())
    return nullptr;
  const auto &e = *std::prev(it)->second;
  const int64_t at = int64_t(id) - e.base;
  if (at < 0 || at >= e.count())
    return nullptr;
  const int col = int(at % (e.grid_w + 1)), line = int(at / (e.grid_w + 1));
  if (col == e.grid_w) {
    token = at + 1 == e.count() ? m.end_id : m.break_id;
    return nullptr;
  }
  // The entry outlives this call: the request that names the id holds its lease.
  return e.rows.data() + (size_t(line) * e.grid_w + col) * m.width;
}

}  // namespace xenithium::nemochonk
