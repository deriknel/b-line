// Xenithium · muse arch: checkpoint reader (INT4 fractional_q4 and BF16 safetensors).
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/muse/weights.hpp"

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string_view>

#include <fcntl.h>
#include <unistd.h>

#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::muse {

namespace {

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("muse weights: " + what); }

std::string shape_str(const std::vector<int64_t> &s) {
  std::string out = "[";
  for (size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s[i]);
  return out + "]";
}

// A safetensors directory with lazy per-shard fds.
class Reader {
 public:
  explicit Reader(const std::string &dir) : ck_(model::Checkpoint::open(dir, false)) { fds_.assign(ck_.shards().size(), -1); }
  ~Reader() {
    for (int fd : fds_)
      if (fd >= 0) ::close(fd);
  }
  const model::Checkpoint &ck() const { return ck_; }
  const model::TensorInfo *find(std::string_view name) const { return ck_.find(name); }
  const model::TensorInfo &at(std::string_view name) const { return ck_.at(name); }
  void pread(std::string_view name, uint64_t offset, size_t bytes, void *dst) const {
    const model::TensorInfo &t = ck_.at(name);
    if (offset > t.bytes || bytes > t.bytes - offset) fail(std::string(name) + ": read outside the tensor");
    const int fd = shard_fd(t.shard);
    uint8_t *p = static_cast<uint8_t *>(dst);
    while (bytes > 0) {
      const ssize_t n = ::pread(fd, p, bytes, static_cast<off_t>(t.offset + offset));
      if (n < 0) {
        if (errno == EINTR) continue;
        fail(std::string(name) + ": pread: " + std::strerror(errno));
      }
      if (n == 0) fail(std::string(name) + ": short read");
      p += n;
      offset += static_cast<uint64_t>(n);
      bytes -= static_cast<size_t>(n);
    }
  }
  std::vector<uint8_t> bytes_of(std::string_view name) const {
    const model::TensorInfo &t = ck_.at(name);
    std::vector<uint8_t> out(t.bytes);
    if (t.bytes) pread(name, 0, t.bytes, out.data());
    return out;
  }

 private:
  int shard_fd(uint32_t shard) const {
    if (shard >= fds_.size()) fail("shard index out of range");
    if (fds_[shard] < 0) {
      const int fd = ::open(ck_.shards()[shard].path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) fail(ck_.shards()[shard].path + ": open: " + std::strerror(errno));
      fds_[shard] = fd;
    }
    return fds_[shard];
  }
  model::Checkpoint ck_;
  mutable std::vector<int> fds_;
};

// The zero points mark the W4-g32 pack. Next to another layout's tensors, or without the codes, the format is unclear.
bool is_w4g32_pack(const Reader &r) {
  if (r.find("lm_head.weight_zero_point") == nullptr) return false;
  if (r.find("lm_head.weight_packed") == nullptr) fail("lm_head: weight_zero_point without weight_packed");
  for (const char *other : {"lm_head.weight_offset", "lm_head.weight"})
    if (r.find(other) != nullptr) fail(std::string("ambiguous checkpoint: lm_head.weight_zero_point (W4-g32) and ") + other);
  return true;
}
bool is_q4_checkpoint(const Reader &r) { return !is_w4g32_pack(r) && r.find("lm_head.weight_packed") != nullptr; }
Dense::Kind kind_of(const Reader &r) {
  return is_w4g32_pack(r) ? Dense::Kind::w4g32 : is_q4_checkpoint(r) ? Dense::Kind::int4 : Dense::Kind::bf16;
}

// A tensor's shape as [rows, cols] (a 1-D tensor: rows = 1) or throws.
void need_2d(const model::TensorInfo &t, int rows, int cols, const char *what) {
  if (t.shape.size() != 2 || t.shape[0] != rows || t.shape[1] != cols)
    fail(std::string(what) + " (" + t.name + "): shape " + shape_str(t.shape) + ", expected [" + std::to_string(rows) + "," +
         std::to_string(cols) + "]");
}
void need_1d(const model::TensorInfo &t, int n, const char *what) {
  if (t.shape.size() != 1 || t.shape[0] != n)
    fail(std::string(what) + " (" + t.name + "): shape " + shape_str(t.shape) + ", expected [" + std::to_string(n) + "]");
}

// One [rows, cols] linear matrix. INT4: packed [rows, cols/2] U8, scale/offset [rows, cols/256] F16.
Dense load_dense(const Reader &r, const std::string &name, int rows, int cols, Dense::Kind kind) {
  Dense d;
  d.rows = rows;
  d.cols = cols;
  if (kind == Dense::Kind::w4g32) {
    d.kind = kind;
    if (cols % 32 != 0 || rows % 8 != 0) fail(name + ": W4-g32 needs cols % 32 == 0 and rows % 8 == 0");
    const model::TensorInfo &p = r.at(name + ".weight_packed");
    const model::TensorInfo &s = r.at(name + ".weight_scale");
    const model::TensorInfo &z = r.at(name + ".weight_zero_point");
    need_2d(p, rows, cols / 8, "weight_packed");
    if (p.dtype != model::DType::i32) fail(p.name + ": expected I32, got " + p.dtype_str);
    need_2d(s, rows, cols / 32, "weight_scale");
    if (s.dtype != model::DType::f16) fail(s.name + ": expected F16, got " + s.dtype_str);
    need_2d(z, rows / 8, cols / 32, "weight_zero_point");
    if (z.dtype != model::DType::i32) fail(z.name + ": expected I32, got " + z.dtype_str);
    const std::vector<uint8_t> pb = r.bytes_of(p.name), sb = r.bytes_of(s.name), zb = r.bytes_of(z.name);
    const size_t n = static_cast<size_t>(rows), groups = static_cast<size_t>(cols / 32);
    if (pb.size() != n * (cols / 8) * 4 || sb.size() != n * groups * 2 || zb.size() != n / 8 * groups * 4)
      fail(name + ": W4-g32 tensor data does not match its shape");
    d.codes.resize(pb.size() / 4);
    d.scale.resize(sb.size() / 2);
    d.zero.resize(zb.size() / 4);
    std::memcpy(d.codes.data(), pb.data(), pb.size());
    std::memcpy(d.scale.data(), sb.data(), sb.size());
    std::memcpy(d.zero.data(), zb.data(), zb.size());
    return d;
  }
  const bool int4 = kind == Dense::Kind::int4;
  if (int4) {
    d.kind = Dense::Kind::int4;
    if (cols % 256 != 0) fail(name + ": INT4 group size 256 needs cols % 256 == 0, got " + std::to_string(cols));
    const model::TensorInfo &p = r.at(name + ".weight_packed");
    const model::TensorInfo &s = r.at(name + ".weight_scale");
    const model::TensorInfo &o = r.at(name + ".weight_offset");
    need_2d(p, rows, cols / 2, "weight_packed");
    if (p.dtype != model::DType::u8) fail(p.name + ": expected U8, got " + p.dtype_str);
    need_2d(s, rows, cols / 256, "weight_scale");
    if (s.dtype != model::DType::f16) fail(s.name + ": expected F16, got " + s.dtype_str);
    need_2d(o, rows, cols / 256, "weight_offset");
    if (o.dtype != model::DType::f16) fail(o.name + ": expected F16, got " + o.dtype_str);
    d.packed = r.bytes_of(p.name);
    const std::vector<uint8_t> sb = r.bytes_of(s.name), ob = r.bytes_of(o.name);
    d.scale.resize(sb.size() / 2);
    d.offset.resize(ob.size() / 2);
    std::memcpy(d.scale.data(), sb.data(), sb.size());
    std::memcpy(d.offset.data(), ob.data(), ob.size());
  } else {
    d.kind = Dense::Kind::bf16;
    const model::TensorInfo &w = r.at(name + ".weight");
    need_2d(w, rows, cols, "weight");
    if (w.dtype != model::DType::bf16) fail(w.name + ": expected BF16, got " + w.dtype_str);
    const std::vector<uint8_t> b = r.bytes_of(w.name);
    d.bits.resize(b.size() / 2);
    std::memcpy(d.bits.data(), b.data(), b.size());
  }
  return d;
}

// A norm gain: BF16 (INT4/BF16 checkpoints store the norms BF16) or F32. `centered`: the HF
// MuseGlimmerTextCenteredRMSNorm stores `weight` and multiplies by (1 + weight).
std::vector<float> load_norm(const Reader &r, const std::string &name, int n, bool centered) {
  const model::TensorInfo &t = r.at(name);
  need_1d(t, n, "norm");
  std::vector<float> out(n);
  const std::vector<uint8_t> b = r.bytes_of(name);
  if (t.dtype == model::DType::f32) {
    std::memcpy(out.data(), b.data(), b.size());
  } else if (t.dtype == model::DType::bf16) {
    for (int i = 0; i < n; ++i) {
      uint16_t h;
      std::memcpy(&h, b.data() + 2 * i, 2);
      out[i] = bf16_to_f32(h);
    }
  } else {
    fail(name + ": expected BF16 or F32, got " + t.dtype_str);
  }
  if (centered)
    for (float &v : out) v += 1.0f;
  return out;
}

const char *kPrefix = "model.language_model.";

std::string layer_name(int layer, const std::string &rest) {
  return std::string(kPrefix) + "layers." + std::to_string(layer) + "." + rest;
}

}  // namespace

size_t Dense::bytes() const {
  if (kind == Kind::w4g32) return codes.size() * 4 + scale.size() * 2 + zero.size() * 4;
  if (kind == Kind::int4) return packed.size() + scale.size() * 2 + offset.size() * 2;
  return bits.size() * 2;
}

void Dense::row_f32(int r, float *out) const {
  if (r < 0 || r >= rows) fail("row out of range");
  if (kind == Kind::bf16) {
    const uint16_t *row = bits.data() + static_cast<size_t>(r) * cols;
    for (int j = 0; j < cols; ++j) out[j] = bf16_to_f32(row[j]);
    return;
  }
  if (kind == Kind::w4g32) {
    // W4 ct_zp g32: w = (q - z) * scale per 32-wide group, rounded to BF16 (the GPU path's contract).
    const uint32_t *c = codes.data() + static_cast<size_t>(r) * (cols / 8);
    const uint16_t *sc = scale.data() + static_cast<size_t>(r) * (cols / 32);
    const uint32_t *zp = zero.data() + static_cast<size_t>(r / 8) * (cols / 32);
    for (int g = 0; g < cols / 32; ++g) {
      const float s = f16_to_f32(sc[g]);
      const int z = static_cast<int>((zp[g] >> (4 * (r % 8))) & 15u);
      for (int j = 0; j < 32; ++j)
        out[g * 32 + j] = bf16_round(static_cast<float>(static_cast<int>((c[g * 4 + j / 8] >> (4 * (j % 8))) & 15u) - z) * s);
    }
    return;
  }
  // fractional_q4: w = (q + offset) * scale per 256-wide group, rounded to BF16 (the trained values).
  const int groups = cols / 256;
  const uint8_t *p = packed.data() + static_cast<size_t>(r) * (cols / 2);
  const uint16_t *sc = scale.data() + static_cast<size_t>(r) * groups;
  const uint16_t *of = offset.data() + static_cast<size_t>(r) * groups;
  for (int g = 0; g < groups; ++g) {
    const float s = f16_to_f32(sc[g]), o = f16_to_f32(of[g]);
    const uint8_t *pg = p + g * 128;
    float *og = out + g * 256;
    for (int k = 0; k < 128; ++k) {
      const uint8_t b = pg[k];
      og[2 * k] = bf16_round((static_cast<float>(b & 0x0f) + o) * s);
      og[2 * k + 1] = bf16_round((static_cast<float>(b >> 4) + o) * s);
    }
  }
}

Weights load_weights(const std::string &model_dir, const Config &cfg) {
  Reader r(model_dir);
  Weights w;
  const Dense::Kind kind = kind_of(r);
  w.format = kind == Dense::Kind::w4g32 ? "w4g32" : kind == Dense::Kind::int4 ? "int4" : "bf16";
  auto dense = [&](const std::string &name, int rows, int cols) { return load_dense(r, name, rows, cols, kind); };

  w.embed = dense(std::string(kPrefix) + "embed_tokens", cfg.vocab, cfg.hidden);
  w.head = dense("lm_head", cfg.vocab, cfg.hidden);
  w.final_norm = load_norm(r, std::string(kPrefix) + "norm.weight", cfg.hidden, false);
  w.bytes += w.embed.bytes() + w.head.bytes() + w.final_norm.size() * 4;
  w.parameters += static_cast<int64_t>(cfg.vocab) * cfg.hidden * 2;

  const int q_dim = cfg.heads * cfg.head_dim, kv_dim = cfg.kv_heads * cfg.head_dim;
  w.layers.resize(cfg.layers);
  for (int i = 0; i < cfg.layers; ++i) {
    LayerW &l = w.layers[i];
    l.input_norm = load_norm(r, layer_name(i, "input_layernorm.weight"), cfg.hidden, true);
    l.post_attn_norm = load_norm(r, layer_name(i, "post_attention_layernorm.weight"), cfg.hidden, true);
    l.pre_ffn_norm = load_norm(r, layer_name(i, "pre_feedforward_layernorm.weight"), cfg.hidden, true);
    l.post_ffn_norm = load_norm(r, layer_name(i, "post_feedforward_layernorm.weight"), cfg.hidden, true);
    l.q = dense(layer_name(i, "self_attn.q_proj"), q_dim, cfg.hidden);
    l.k = dense(layer_name(i, "self_attn.k_proj"), kv_dim, cfg.hidden);
    l.v = dense(layer_name(i, "self_attn.v_proj"), kv_dim, cfg.hidden);
    l.o = dense(layer_name(i, "self_attn.o_proj"), cfg.hidden, q_dim);
    l.gate = dense(layer_name(i, "self_attn.gate_proj"), q_dim, cfg.hidden);
    l.mlp_gate = dense(layer_name(i, "mlp.gate_proj"), cfg.intermediate, cfg.hidden);
    l.mlp_up = dense(layer_name(i, "mlp.up_proj"), cfg.intermediate, cfg.hidden);
    l.mlp_down = dense(layer_name(i, "mlp.down_proj"), cfg.hidden, cfg.intermediate);
    for (const Dense *d : {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.mlp_gate, &l.mlp_up, &l.mlp_down}) w.bytes += d->bytes();
    w.bytes += (l.input_norm.size() + l.post_attn_norm.size() + l.pre_ffn_norm.size() + l.post_ffn_norm.size()) * 4;
    // per layer: q (q_dim x hidden), k/v (kv_dim x hidden each), gate (q_dim x hidden), o (hidden x q_dim), 3 SwiGLU matrices.
    w.parameters += static_cast<int64_t>(2 * q_dim + 2 * kv_dim) * cfg.hidden + static_cast<int64_t>(cfg.hidden) * q_dim +
                    static_cast<int64_t>(3) * cfg.intermediate * cfg.hidden;
    w.parameters += static_cast<int64_t>(4) * cfg.hidden;
  }
  return w;
}

std::vector<std::string> validate(const std::string &model_dir, const Config &cfg) {
  std::vector<std::string> errs;
  try {
    Reader r(model_dir);
    const bool int4 = is_q4_checkpoint(r);
    const int q_dim = cfg.heads * cfg.head_dim, kv_dim = cfg.kv_heads * cfg.head_dim;
    auto want = [&](const std::string &name, const std::vector<int64_t> &shape, model::DType dt, bool optional = false) {
      const model::TensorInfo *t = r.find(name);
      if (!t) {
        if (!optional) errs.push_back("missing tensor " + name);
        return;
      }
      if (t->shape != shape) errs.push_back(name + ": shape " + shape_str(t->shape) + ", expected " + shape_str(shape));
      if (t->dtype != dt) errs.push_back(name + ": dtype " + t->dtype_str + ", expected " + std::string(model::dtype_name(dt)));
    };
    const bool w4g32 = is_w4g32_pack(r);
    auto want_dense = [&](const std::string &name, int rows, int cols) {
      if (w4g32) {
        if (cols % 32 != 0 || rows % 8 != 0) {
          errs.push_back(name + ": W4-g32 needs cols % 32 == 0 and rows % 8 == 0");
          return;
        }
        for (const char *other : {".weight", ".weight_offset"})
          if (r.find(name + other) != nullptr) errs.push_back(name + other + ": present in a W4-g32 pack (unexpected)");
        want(name + ".weight_packed", {rows, cols / 8}, model::DType::i32);
        want(name + ".weight_scale", {rows, cols / 32}, model::DType::f16);
        want(name + ".weight_zero_point", {rows / 8, cols / 32}, model::DType::i32);
      } else if (int4) {
        want(name + ".weight_packed", {rows, cols / 2}, model::DType::u8);
        want(name + ".weight_scale", {rows, cols / 256}, model::DType::f16);
        want(name + ".weight_offset", {rows, cols / 256}, model::DType::f16);
        if (r.find(name + ".weight") != nullptr) errs.push_back(name + ".weight: present in an INT4 checkpoint (unexpected)");
      } else {
        want(name + ".weight", {rows, cols}, model::DType::bf16);
      }
    };
    want_dense(std::string(kPrefix) + "embed_tokens", cfg.vocab, cfg.hidden);
    want_dense("lm_head", cfg.vocab, cfg.hidden);
    want(std::string(kPrefix) + "norm.weight", {cfg.hidden}, model::DType::bf16, true);
    auto want_norm = [&](const std::string &name, int n) {
      const model::TensorInfo *t = r.find(name);
      if (!t) {
        errs.push_back("missing tensor " + name);
        return;
      }
      if (t->shape != std::vector<int64_t>{n}) errs.push_back(name + ": shape " + shape_str(t->shape));
      if (t->dtype != model::DType::bf16 && t->dtype != model::DType::f32) errs.push_back(name + ": dtype " + t->dtype_str);
    };
    for (int i = 0; i < cfg.layers; ++i) {
      want_norm(layer_name(i, "input_layernorm.weight"), cfg.hidden);
      want_norm(layer_name(i, "post_attention_layernorm.weight"), cfg.hidden);
      want_norm(layer_name(i, "pre_feedforward_layernorm.weight"), cfg.hidden);
      want_norm(layer_name(i, "post_feedforward_layernorm.weight"), cfg.hidden);
      want_dense(layer_name(i, "self_attn.q_proj"), q_dim, cfg.hidden);
      want_dense(layer_name(i, "self_attn.k_proj"), kv_dim, cfg.hidden);
      want_dense(layer_name(i, "self_attn.v_proj"), kv_dim, cfg.hidden);
      want_dense(layer_name(i, "self_attn.o_proj"), cfg.hidden, q_dim);
      want_dense(layer_name(i, "self_attn.gate_proj"), q_dim, cfg.hidden);
      want_dense(layer_name(i, "mlp.gate_proj"), cfg.intermediate, cfg.hidden);
      want_dense(layer_name(i, "mlp.up_proj"), cfg.intermediate, cfg.hidden);
      want_dense(layer_name(i, "mlp.down_proj"), cfg.hidden, cfg.intermediate);
    }
  } catch (const std::exception &e) {
    errs.push_back(std::string("checkpoint: ") + e.what());
  }
  return errs;
}

}  // namespace xenithium::arch::muse
