// Xenithium · muse arch: the image encoder (vision.hpp). The blocks run on the shared ViT kernels (kernels/encoder:
// oneDNN matmul with bias / GELU / residual, layer norm, rotary, scaled dot-product attention); what is Muse's own is
// the host side (resize, patches, the position table's taps, the windows), attention inside a window as one call per
// window, the pixel shuffle, and the adapter + projection + weightless RMS norm that end in the text model's hidden.
// Added in 2026 for the Muse-Glimmer port (not upstream; see NOTICE, CHANGES.md). Apache-2.0.
#include "xenithium/arch/muse/vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::muse {

namespace k = xenithium::kernels;
using bf16 = k::vit_bf16;

namespace {

std::string slurp(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
int int_of(const json::Value &o, std::string_view key, int fallback) {
  const json::Value *v = o.get(key);
  return v && v->is_number() ? static_cast<int>(v->num) : fallback;
}

}  // namespace

bool VisionSpec::load(const std::string &dir, const model::Checkpoint &ck, VisionSpec &out, std::string &why) {
  json::Value root;
  std::string err;
  if (!json::parse(slurp(dir + "/config.json"), root, &err) || !root.is_object()) return why = "config.json: " + err, false;
  const json::Value *v = root.get_object("vision_config");
  if (!v) return why = "config.json has no vision_config", false;
  if (!ck.find("vision.patch_w")) return why = "the folder has no vision.safetensors (engines/bline/muse_vision_pack.py writes it from the BF16 checkpoint)", false;
  VisionSpec s;
  model::VisionConfig &c = s.vc;
  c.present = true;
  c.depth = int_of(*v, "num_hidden_layers", 0), c.hidden = int_of(*v, "hidden_size", 0), c.heads = int_of(*v, "num_attention_heads", 0);
  c.inter = int_of(*v, "intermediate_size", 0), c.patch = int_of(*v, "patch_size", 14), c.merge = int_of(*v, "merge_size", 2);
  c.temporal = int_of(*v, "patch_temporal", 2), c.in_ch = 3;
  s.side = int_of(*v, "pos_emb_height", 32);
  if (int_of(*v, "pos_emb_width", s.side) != s.side) return why = "a position table that is not square", false;
  c.num_pos = s.side * s.side;
  if (const json::Value *e = v->get("layer_norm_eps"); e && e->is_number()) s.ln_eps = static_cast<float>(e->num);
  if (const json::Value *r = v->get_object("rope_parameters"))
    if (const json::Value *t = r->get("rope_theta"); t && t->is_number()) s.rope_theta = static_cast<float>(t->num);
  if (const std::string *a = v->get_string("hidden_act"); !a || *a != "gelu") return why = "vision hidden_act is not gelu", false;
  const json::Value *lt = v->get_array("layer_types");
  if (!lt || static_cast<int>(lt->arr.size()) != c.depth) return why = "vision_config.layer_types does not name every block", false;
  for (const json::Value &t : lt->arr) s.full.push_back(t.str == "full_attention");
  s.merged = c.hidden * c.merge * c.merge;
  if (int_of(root, "out_hidden_size", s.merged) != s.merged) return why = "out_hidden_size is not hidden x merge^2", false;
  s.adapter = int_of(root, "projector_hidden_size", 0);
  c.image_token = int_of(root, "image_token_id", -1);
  const json::Value *t = root.get_object("text_config");
  c.out_hidden = int_of(t ? *t : root, "hidden_size", 0);
  if (const json::Value *e = (t ? *t : root).get("rms_norm_eps"); e && e->is_number()) s.rms_eps = static_cast<float>(e->num);
  if (c.depth <= 0 || c.hidden <= 0 || c.heads <= 0 || c.hidden % c.heads || (c.hidden / c.heads) % 4 || c.inter <= 0 || s.adapter <= 0 || c.out_hidden <= 0 ||
      c.image_token < 0 || c.merge != 2)
    return why = "vision_config is not one this build reads", false;
  // the processor's cap, and the tokens that open and close an image (the chat template prints the placeholder only)
  json::Value pr;
  if (json::parse(slurp(dir + "/processor_config.json"), pr, &err) && pr.is_object())
    if (const json::Value *ip = pr.get_object("image_processor")) s.max_tokens = int_of(*ip, "max_image_tokens", s.max_tokens);
  json::Value tk;
  if (json::parse(slurp(dir + "/tokenizer.json"), tk, &err) && tk.is_object())
    if (const json::Value *at = tk.get_array("added_tokens"))
      for (const json::Value &a : at->arr) {
        const std::string *content = a.get_string("content");
        if (!content) continue;
        if (*content == "<|image_start|>") c.vision_start = int_of(a, "id", -1);
        if (*content == "<|image_end|>") c.vision_end = int_of(a, "id", -1);
      }
  if (c.vision_start < 0 || c.vision_end < 0) return why = "tokenizer.json has no <|image_start|> / <|image_end|>", false;
  out = std::move(s);
  return true;
}

// MuseGlimmerImageProcessor.smart_resize, in units of patch x merge pixels (Python floats are doubles)
void vision_grid(const VisionSpec &vs, int height, int width, int max_tokens, int &gh, int &gw) {
  const double unit = static_cast<double>(vs.vc.patch * vs.vc.merge);
  double ih = height / unit, iw = width / unit;
  const double ratio = ih > 0 ? iw / ih : 1.0;
  if (ih * iw > max_tokens) {
    ih = std::sqrt(max_tokens / ratio);
    iw = ih * ratio;
  }
  const double want = static_cast<double>(height) / width;
  int64_t bh = 0, bw = 0;
  double best = 0;
  // (the reference takes the first of equal candidates out of a set; for a square image it is the larger grid, as here)
  for (const double h : {std::floor(ih), std::ceil(ih)})
    for (const double w : {std::floor(iw), std::ceil(iw)}) {
      if (h < 1 || w < 1 || h * w > max_tokens) continue;
      const double d = std::fabs(h / w - want);
      if (bh == 0 || d < best || (d == best && h * w > static_cast<double>(bh * bw))) bh = static_cast<int64_t>(h), bw = static_cast<int64_t>(w), best = d;
    }
  if (bh == 0) bh = std::max<int64_t>(1, std::llround(ih)), bw = std::max<int64_t>(1, std::llround(iw));
  gh = static_cast<int>(bh) * vs.vc.merge, gw = static_cast<int>(bw) * vs.vc.merge;
}

// get_vision_window_index with a merge size of 1: the grid is padded to whole windows (a full extra row / column of
// padding when a side is already a multiple, which only adds empty windows), the windows go row-major
void vision_windows(int gh, int gw, int side, std::vector<int32_t> &order, std::vector<int32_t> &seg) {
  order.clear(), seg.clear();
  seg.push_back(0);
  for (int wr = 0; wr * side < gh; ++wr)
    for (int wc = 0; wc * side < gw; ++wc) {
      for (int r = wr * side; r < std::min(gh, (wr + 1) * side); ++r)
        for (int c = wc * side; c < std::min(gw, (wc + 1) * side); ++c) order.push_back(r * gw + c);
      seg.push_back(static_cast<int32_t>(order.size()));
    }
}

bool vision_preprocess(const VisionSpec &vs, const util::Image &img, int max_tokens, model::VisionInput &out, std::string &err) {
  const model::VisionConfig &vc = vs.vc;
  if (img.w <= 0 || img.h <= 0) return err = "empty image", false;
  int gh, gw;
  vision_grid(vs, img.h, img.w, std::min(max_tokens, vs.max_tokens), gh, gw);
  const int P = vc.patch, H = gh * P, W = gw * P, N = gh * gw, pd = vc.patch_dim(), hd = vc.head_dim(), half = hd / 2, quarter = hd / 4;
  // the fast processor has no Lanczos for tensors and resizes with antialiased bicubic, as the Qwen one does
  util::Image rs;
  model::resize_bicubic_u8(img, W, H, rs);
  std::vector<int32_t> order, seg;
  vision_windows(gh, gw, vs.side, order, seg);
  out = model::VisionInput{};
  out.gh = gh, out.gw = gw, out.height = H, out.width = W;
  out.patches.resize(static_cast<size_t>(N) * pd);
  out.pos_idx.resize(static_cast<size_t>(N) * 4);
  out.pos_w.resize(static_cast<size_t>(N) * 4);
  out.rope_cos.resize(static_cast<size_t>(N) * half);
  out.rope_sin.resize(static_cast<size_t>(N) * half);
  std::vector<float> inv_freq(static_cast<size_t>(quarter));
  for (int i = 0; i < quarter; ++i) inv_freq[static_cast<size_t>(i)] = 1.0f / std::pow(vs.rope_theta, static_cast<float>(2 * i) / static_cast<float>(half));
  // one axis of the position table: the two taps and weights of place `index` of `size` (bilinear, half-pixel
  // centres, a tap outside the table counts as zero)
  const auto taps = [&](int index, int size, int tap[2], float w[2]) {
    const float src = (static_cast<float>(index) + 0.5f) * static_cast<float>(vs.side) / static_cast<float>(size) - 0.5f;
    const float fl = std::floor(src);
    for (int o = 0; o < 2; ++o) {
      const int raw = static_cast<int>(fl) + o;
      tap[o] = std::clamp(raw, 0, vs.side - 1);
      w[o] = raw >= 0 && raw <= vs.side - 1 ? std::max(0.0f, 1.0f - std::fabs(src - fl - static_cast<float>(o))) : 0.0f;
    }
  };
  for (int k2 = 0; k2 < N; ++k2) {
    const int n = order[static_cast<size_t>(k2)], r = n / gw, c = n % gw;
    // the patch: [frame][channel][row][column], the image repeated over the frames; (x / 255 - mean) / std
    uint16_t *p = out.patches.data() + static_cast<size_t>(k2) * pd;
    for (int ch = 0; ch < 3; ++ch)
      for (int y = 0; y < P; ++y)
        for (int x = 0; x < P; ++x) {
          const uint8_t u = rs.rgb[(static_cast<size_t>(r * P + y) * W + static_cast<size_t>(c * P + x)) * 3 + ch];
          const uint16_t b = k::bf16_bits((static_cast<float>(u) * static_cast<float>(vc.rescale) - vc.mean[ch]) / vc.std[ch]);
          for (int t = 0; t < vc.temporal; ++t) p[((t * 3 + ch) * P + y) * P + x] = b;
        }
    // the position table. The reference samples it over a (width, height) grid and adds the result to the patches in
    // raster order, so patch n reads row n / gh (of gw) and column n % gh (of gh): the patch's own place only when the
    // grid is square. Kept as the checkpoint was trained.
    int th[2], tw[2];
    float wh[2], ww[2];
    taps(n / gh, gw, th, wh);
    taps(n % gh, gh, tw, ww);
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) {
        out.pos_idx[static_cast<size_t>(k2) * 4 + a * 2 + b] = th[a] * vs.side + tw[b];
        out.pos_w[static_cast<size_t>(k2) * 4 + a * 2 + b] = k::bf16_bits(wh[a] * ww[b]);
      }
    // the rotary angles: the column's (from 1) on the first quarter of the frequencies, the row's on the second;
    // the kernel pairs dimension i with i + head_dim / 2
    for (int i = 0; i < quarter; ++i) {
      const float aw = static_cast<float>(c + 1) * inv_freq[static_cast<size_t>(i)], ah = static_cast<float>(r + 1) * inv_freq[static_cast<size_t>(i)];
      out.rope_cos[static_cast<size_t>(k2) * half + i] = std::cos(aw), out.rope_sin[static_cast<size_t>(k2) * half + i] = std::sin(aw);
      out.rope_cos[static_cast<size_t>(k2) * half + quarter + i] = std::cos(ah), out.rope_sin[static_cast<size_t>(k2) * half + quarter + i] = std::sin(ah);
    }
  }
  return true;
}

// ---- the tower --------------------------------------------------------------------------------------------------------

struct VisionTower::Block {
  bf16 *qkv_w = nullptr, *qkv_b = nullptr, *proj_w = nullptr, *proj_b = nullptr, *fc1_w = nullptr, *fc1_b = nullptr, *fc2_w = nullptr, *fc2_b = nullptr;
  float *n1g = nullptr, *n1b = nullptr, *n2g = nullptr, *n2b = nullptr;
};

struct VisionTower::Impl {
  Fabric &fab;
  int card;
  VisionSpec vs;
  int max_patches;
  std::vector<void *> owned;
  std::vector<Block> blocks;
  bf16 *patch_w = nullptr, *pos = nullptr, *ad1 = nullptr, *ad2 = nullptr, *proj = nullptr;
  float *pre_g = nullptr, *pre_b = nullptr, *post_g = nullptr, *post_b = nullptr, *attn_scale = nullptr;
  bf16 *x[2] = {}, *xn = nullptr, *qkv = nullptr, *o = nullptr, *h = nullptr, *patches = nullptr, *pw = nullptr, *mrg = nullptr, *a1 = nullptr, *a2 = nullptr, *pj = nullptr;
  int32_t *idx = nullptr, *src = nullptr;
  float *cs = nullptr, *sn = nullptr;
  Impl(Fabric &f, int c, const VisionSpec &s, int n) : fab(f), card(c), vs(s), max_patches(n) {}
  void *dev(size_t bytes) {
    void *p = fab.alloc(static_cast<size_t>(card), std::max<size_t>(bytes, 4096));
    if (!p) throw std::runtime_error("muse vision tower: out of device memory");
    owned.push_back(p);
    return p;
  }
};

namespace {
// Query rows of one attention call over n patches: what keeps the call's scores under kAttnBytes.
constexpr size_t kAttnBytes = size_t{1536} << 20;
int attn_rows(int n, int heads) { return static_cast<int>(std::clamp<size_t>(kAttnBytes / (static_cast<size_t>(heads) * static_cast<size_t>(n) * 6), 64, static_cast<size_t>(n))); }
}  // namespace

size_t VisionTower::bytes(const VisionSpec &vs, int max_patches) {
  const size_t H = static_cast<size_t>(vs.vc.hidden), I = static_cast<size_t>(vs.vc.inter), M = static_cast<size_t>(vs.merged), A = static_cast<size_t>(vs.adapter);
  const size_t n = static_cast<size_t>(max_patches), T = n / 4, heads = static_cast<size_t>(vs.vc.heads);
  const size_t params = H * vs.vc.patch_dim() + static_cast<size_t>(vs.vc.num_pos) * H + vs.vc.depth * (4 * H * H + 2 * H * I + 9 * H + I) + M * A + A * A + A * vs.vc.out_hidden;
  const size_t scratch = n * (7 * H + I + vs.vc.patch_dim()) * 2 + T * (M + 2 * A + static_cast<size_t>(vs.vc.out_hidden)) * 2 + n * 64;
  // a full block's attention: the scores in fp32 and the probabilities in bf16, every head at once (oneDNN's SDPA),
  // for attn_rows query rows a call
  const size_t attn = heads * static_cast<size_t>(attn_rows(max_patches, vs.vc.heads)) * n * 6;
  return params * 2 + scratch + attn + (size_t{64} << 20);
}

VisionTower::VisionTower(Fabric &fab, int card, const model::Checkpoint &ck, const VisionSpec &vs, int max_patches) : m_(new Impl(fab, card, vs, max_patches)) {
  Impl &m = *m_;
  const model::VisionConfig &vc = vs.vc;
  const int64_t H = vc.hidden, I = vc.inter, M = vs.merged, A = vs.adapter;
  sycl::queue &q = fab.compute(static_cast<size_t>(card));
  std::vector<uint16_t> buf;
  const auto up = [&](const std::string &name, int64_t n) {
    vision_read_tensor(ck, "vision." + name, buf, n);
    auto *p = static_cast<bf16 *>(m.dev(buf.size() * 2));
    q.memcpy(p, buf.data(), buf.size() * 2).wait();
    return p;
  };
  const auto up_f32 = [&](const std::string &name, int64_t n) {
    vision_read_tensor(ck, "vision." + name, buf, n);
    std::vector<float> f(buf.size());
    for (size_t i = 0; i < buf.size(); ++i) f[i] = k::bf16_value(buf[i]);
    auto *p = static_cast<float *>(m.dev(f.size() * 4));
    q.memcpy(p, f.data(), f.size() * 4).wait();
    return p;
  };
  try {
    m.patch_w = up("patch_w", H * vc.patch_dim());
    m.pos = up("pos", static_cast<int64_t>(vc.num_pos) * H);
    m.pre_g = up_f32("ln_pre.g", H), m.pre_b = up_f32("ln_pre.b", H);
    for (int b = 0; b < vc.depth; ++b) {
      const std::string p = "blocks." + std::to_string(b) + ".";
      Block B;
      B.n1g = up_f32(p + "norm1.g", H), B.n1b = up_f32(p + "norm1.b", H);
      B.qkv_w = up(p + "qkv_w", 3 * H * H), B.qkv_b = up(p + "qkv_b", 3 * H);
      B.proj_w = up(p + "proj_w", H * H), B.proj_b = up(p + "proj_b", H);
      B.n2g = up_f32(p + "norm2.g", H), B.n2b = up_f32(p + "norm2.b", H);
      B.fc1_w = up(p + "fc1_w", I * H), B.fc1_b = up(p + "fc1_b", I);
      B.fc2_w = up(p + "fc2_w", H * I), B.fc2_b = up(p + "fc2_b", H);
      m.blocks.push_back(B);
    }
    m.post_g = up_f32("ln_post.g", H), m.post_b = up_f32("ln_post.b", H);
    m.ad1 = up("adapter1_w", A * M), m.ad2 = up("adapter2_w", A * A), m.proj = up("projection_w", static_cast<int64_t>(vc.out_hidden) * A);
    const size_t n = static_cast<size_t>(max_patches), T = n / 4;
    for (auto &x : m.x) x = static_cast<bf16 *>(m.dev(n * H * 2));
    m.xn = static_cast<bf16 *>(m.dev(n * H * 2));
    m.qkv = static_cast<bf16 *>(m.dev(n * 3 * H * 2));
    m.o = static_cast<bf16 *>(m.dev(n * H * 2));
    m.h = static_cast<bf16 *>(m.dev(n * I * 2));
    m.patches = static_cast<bf16 *>(m.dev(n * vc.patch_dim() * 2));
    m.idx = static_cast<int32_t *>(m.dev(n * 4 * 4));
    m.pw = static_cast<bf16 *>(m.dev(n * 4 * 2));
    m.src = static_cast<int32_t *>(m.dev(n * 4));
    m.cs = static_cast<float *>(m.dev(n * (vc.head_dim() / 2) * 4));
    m.sn = static_cast<float *>(m.dev(n * (vc.head_dim() / 2) * 4));
    m.mrg = static_cast<bf16 *>(m.dev(T * M * 2));
    m.a1 = static_cast<bf16 *>(m.dev(T * A * 2));
    m.a2 = static_cast<bf16 *>(m.dev(T * A * 2));
    m.pj = static_cast<bf16 *>(m.dev(T * static_cast<size_t>(vc.out_hidden) * 2));
    m.attn_scale = static_cast<float *>(m.dev(sizeof(float)));
    const float scale = 1.f / std::sqrt(static_cast<float>(vc.head_dim()));
    q.memcpy(m.attn_scale, &scale, sizeof scale).wait();
  } catch (...) {
    for (void *p : m.owned) fab.release(p);
    delete m_;
    throw;
  }
}

VisionTower::~VisionTower() {
  try {
    m_->fab.compute(static_cast<size_t>(m_->card)).wait();
  } catch (...) {
  }
  for (void *p : m_->owned) m_->fab.release(p);
  delete m_;
}

namespace {
class MuseShuffleK;
class MuseVisRmsK;
}  // namespace

void VisionTower::encode(const model::VisionInput &in, const std::vector<void *> &dst) {
  const auto t0 = std::chrono::steady_clock::now();
  Impl &m = *m_;
  const model::VisionConfig &vc = m.vs.vc;
  const int N = in.patches_n(), H = vc.hidden, I = vc.inter, M = m.vs.merged, A = m.vs.adapter, hd = vc.head_dim(), heads = vc.heads, T = N / 4, D = vc.out_hidden;
  if (N > m.max_patches || N % 4 || dst.empty()) throw std::invalid_argument("muse vision tower: " + std::to_string(N) + " patches (at most " + std::to_string(m.max_patches) + ")");
  // the windows, and for every output token its four patches' places in window order (the 2x2 block, row-major)
  std::vector<int32_t> order, seg;
  vision_windows(in.gh, in.gw, m.vs.side, order, seg);
  std::vector<int32_t> place(static_cast<size_t>(N)), src(static_cast<size_t>(N));
  for (int k2 = 0; k2 < N; ++k2) place[static_cast<size_t>(order[static_cast<size_t>(k2)])] = k2;
  const int tw = in.gw / 2;
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < 4; ++j) src[static_cast<size_t>(t) * 4 + j] = place[static_cast<size_t>((2 * (t / tw) + j / 2) * in.gw + 2 * (t % tw) + j % 2)];
  sycl::queue &q = m.fab.compute(static_cast<size_t>(m.card));
  const size_t half = static_cast<size_t>(hd / 2);
  try {
    q.memcpy(m.cs, in.rope_cos.data(), static_cast<size_t>(N) * half * 4);
    q.memcpy(m.sn, in.rope_sin.data(), static_cast<size_t>(N) * half * 4);
    q.memcpy(m.patches, in.patches.data(), in.patches.size() * 2);
    q.memcpy(m.idx, in.pos_idx.data(), in.pos_idx.size() * 4);
    q.memcpy(m.pw, in.pos_w.data(), in.pos_w.size() * 2);
    q.memcpy(m.src, src.data(), src.size() * 4);
    k::vit_linear(q, N, H, vc.patch_dim(), m.patches, vc.patch_dim(), m.patch_w, nullptr, k::VitAct::none, nullptr, m.xn, H);
    k::vit_pos_add(q, N, H, m.pos, m.idx, m.pw, m.xn);
    k::vit_layer_norm(q, N, H, m.xn, m.pre_g, m.pre_b, m.vs.ln_eps, m.x[0]);
    for (size_t b = 0; b < m.blocks.size(); ++b) {
      const Block &B = m.blocks[b];
      bf16 *x = m.x[0], *y = m.x[1];
      k::vit_layer_norm(q, N, H, x, B.n1g, B.n1b, m.vs.ln_eps, m.xn);
      k::vit_linear(q, N, 3 * H, H, m.xn, H, B.qkv_w, B.qkv_b, k::VitAct::none, nullptr, m.qkv, 3 * H);
      k::vit_rope(q, N, heads, hd, m.cs, m.sn, m.qkv);
      if (m.vs.full[b]) {
        const int part = attn_rows(N, heads), parts = (N + part - 1) / part, each = (N + parts - 1) / parts;
        for (int q0 = 0; q0 < N; q0 += each) k::vit_attention_rows(q, N, q0, std::min(each, N - q0), heads, hd, m.qkv, m.attn_scale, m.o);
      } else {
        for (size_t w = 0; w + 1 < seg.size(); ++w) {
          const int s = seg[w], len = seg[w + 1] - s;
          if (len > 0) k::vit_attention(q, len, heads, hd, m.qkv + static_cast<size_t>(s) * 3 * H, m.attn_scale, m.o + static_cast<size_t>(s) * H);
        }
      }
      k::vit_linear(q, N, H, H, m.o, H, B.proj_w, B.proj_b, k::VitAct::none, x, y, H);
      k::vit_layer_norm(q, N, H, y, B.n2g, B.n2b, m.vs.ln_eps, m.xn);
      k::vit_linear(q, N, I, H, m.xn, H, B.fc1_w, B.fc1_b, k::VitAct::gelu_erf, nullptr, m.h, I);
      k::vit_linear(q, N, H, I, m.h, I, B.fc2_w, B.fc2_b, k::VitAct::none, y, x, H);
    }
    k::vit_layer_norm(q, N, H, m.x[0], m.post_g, m.post_b, m.vs.ln_eps, m.xn);
    {  // the pixel shuffle: token t's row is, per hidden dimension, its four patches' values
      const bf16 *xn = m.xn;
      bf16 *mrg = m.mrg;
      const int32_t *sp = m.src;
      q.parallel_for<MuseShuffleK>(sycl::range<2>(static_cast<size_t>(T) * 4, static_cast<size_t>(H)), [=](sycl::id<2> id) {
        const size_t tj = id[0], d = id[1];
        mrg[(tj / 4) * static_cast<size_t>(4 * H) + d * 4 + tj % 4] = xn[static_cast<size_t>(sp[tj]) * H + d];
      });
    }
    k::vit_linear(q, T, A, M, m.mrg, M, m.ad1, nullptr, k::VitAct::gelu_erf, nullptr, m.a1, A);
    k::vit_linear(q, T, A, A, m.a1, A, m.ad2, nullptr, k::VitAct::gelu_erf, nullptr, m.a2, A);
    k::vit_linear(q, T, D, A, m.a2, A, m.proj, nullptr, k::VitAct::none, nullptr, m.pj, D);
    {  // perception_emb_norm: x / sqrt(mean(x^2) + eps), no weight
      const bf16 *pin = m.pj;
      auto *out = static_cast<bf16 *>(dst[0]);
      const float eps = m.vs.rms_eps;
      q.parallel_for<MuseVisRmsK>(sycl::range<1>(static_cast<size_t>(T)), [=](sycl::id<1> id) {
        const bf16 *r = pin + id[0] * static_cast<size_t>(D);
        float ss = 0.f;
        for (int j = 0; j < D; ++j) {
          const float v = static_cast<float>(r[j]);
          ss += v * v;
        }
        const float s = sycl::rsqrt(ss / static_cast<float>(D) + eps);
        bf16 *w = out + id[0] * static_cast<size_t>(D);
        for (int j = 0; j < D; ++j) w[j] = bf16(static_cast<float>(r[j]) * s);
      });
    }
    q.wait_and_throw();
    // XEN_MUSE_VIS_DUMP=<file>: the rows of the last image as int32 tokens, int32 width, then bf16 words (to compare
    // with the reference encoder)
    if (const char *path = std::getenv("XEN_MUSE_VIS_DUMP"); path && *path) {
      std::vector<uint16_t> rows(static_cast<size_t>(T) * D);
      q.memcpy(rows.data(), dst[0], rows.size() * 2).wait();
      std::ofstream f(path, std::ios::binary | std::ios::trunc);
      const int32_t head[2] = {T, D};
      f.write(reinterpret_cast<const char *>(head), sizeof head);
      f.write(reinterpret_cast<const char *>(rows.data()), static_cast<std::streamsize>(rows.size() * 2));
    }
  } catch (...) {
    try {
      q.wait();
    } catch (...) {
    }
    throw;
  }
  last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace xenithium::arch::muse
