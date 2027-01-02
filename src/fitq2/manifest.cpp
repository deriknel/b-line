#include "xenithium/fitq2/manifest.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "xenithium/util/json.hpp"

namespace xenithium::fitq2 {

namespace {

[[noreturn]] void fail(const std::string &path, const std::string &what) {
  throw std::runtime_error("fitq2 " + path + ": " + what);
}

int64_t as_i64(const json::Value &v, const std::string &what) {
  if (!v.is_number()) throw std::runtime_error("fitq2: " + what + " is not a number");
  return static_cast<int64_t>(v.num);
}

double as_double(const json::Value &v, const std::string &what) {
  if (!v.is_number()) throw std::runtime_error("fitq2: " + what + " is not a number");
  return v.num;
}

bool legal_code(std::string_view c) {
  static constexpr std::string_view codes[] = {
      "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5",
      "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"};
  for (auto x : codes)
    if (x == c) return true;
  return false;
}

bool legal_kind(std::string_view k) {
  return k == "packed" || k == "plain8" || k == "int8row" || k == "packedrow" || k == "exact" || k == "signs";
}

}  // namespace

Manifest Manifest::open(const std::string &dir) {
  Manifest m;
  m.dir = dir;
  m.path = (std::filesystem::path(dir) / "fitq_manifest.json").string();
  std::ifstream f(m.path, std::ios::binary);
  if (!f) fail(m.path, "cannot open");
  std::ostringstream ss;
  ss << f.rdbuf();
  json::Value root;
  std::string err;
  if (!json::parse(ss.str(), root, &err)) fail(m.path, "JSON: " + err);
  const auto *format = root.get_string("format");
  if (!format || *format != "FITQ") fail(m.path, "format is not FITQ");
  const auto *version = root.get("version");
  if (!version || as_i64(*version, "version") != 2) fail(m.path, "version is not 2");
  const auto *tile_order = root.get_string("tile_order");
  if (!tile_order || *tile_order != "input_major") fail(m.path, "tile_order is not input_major");
  const auto *meta = root.get_object("meta");
  if (!meta) fail(m.path, "missing meta");
  const auto *snap = meta->get_string("snapshot");
  if (!snap || (*snap != "2.0" && *snap != "2.0-dev")) fail(m.path, "unsupported meta.snapshot");
  m.snapshot = *snap;
  if (const auto *a8 = meta->get("a8_block_size")) {
    if (a8->is_null()) m.a8_block_size = 0;
    else m.a8_block_size = static_cast<int>(as_i64(*a8, "meta.a8_block_size"));
  }
  if (const auto *rf = meta->get_array("required_features")) {
    for (const auto &v : rf->arr) {
      if (!v.is_string()) fail(m.path, "meta.required_features is not a string array");
      m.required_features.push_back(v.str);
    }
  }
  if (!m.required_features.empty())
    fail(m.path, "unknown required feature: " + m.required_features.front());
  const auto *names = meta->get_object("names");
  if (!names) fail(m.path, "missing meta.names");
  for (const auto &kv : names->obj) {
    if (!kv.second.is_string() || kv.second.str.empty()) fail(m.path, "meta.names." + kv.first + " is not a non-empty string");
    m.names[kv.first] = kv.second.str;
  }
  for (const char *k : {"embedding", "experts", "head", "layers"})
    if (!m.names.count(k)) fail(m.path, std::string("meta.names missing ") + k);

  const auto *tensors = root.get_object("tensors");
  if (!tensors || tensors->obj.empty()) fail(m.path, "missing or empty tensors object");
  for (const auto &kv : tensors->obj) {
    TensorRecord r;
    r.name = kv.first;
    const json::Value &v = kv.second;
    if (!v.is_object()) fail(m.path, "tensor " + r.name + " is not an object");
    auto str = [&](const char *key) -> std::string {
      const auto *x = v.get(key);
      if (!x || x->is_null()) return {};
      if (!x->is_string()) fail(m.path, "tensor " + r.name + "." + key + " is not a string");
      return x->str;
    };
    r.kind = str("kind");
    r.code = str("code");
    r.role = str("role");
    r.dtype = str("dtype");
    r.sign_in = str("sign_in");
    r.tile_order = str("tile_order");
    if (!legal_kind(r.kind)) fail(m.path, "tensor " + r.name + " has unknown kind " + r.kind);
    if (!r.code.empty() && !legal_code(r.code))
      fail(m.path, "tensor " + r.name + " has illegal/unknown FITQ 2.0 code " + r.code);
    if (const auto *x = v.get("shape")) {
      if (!x->is_array()) fail(m.path, "tensor " + r.name + ".shape is not an array");
      for (const auto &d : x->arr) r.shape.push_back(as_i64(d, "tensor " + r.name + ".shape"));
    }
    if (const auto *x = v.get("layer")) r.layer = static_cast<int>(as_i64(*x, "layer"));
    if (const auto *x = v.get("shard")) r.shard = static_cast<int>(as_i64(*x, "shard"));
    if (const auto *x = v.get("unit")) r.unit = as_double(*x, "unit");
    if (const auto *x = v.get("rot_in")) r.rot_in = static_cast<int>(as_i64(*x, "rot_in"));
    if (const auto *x = v.get("rot_out")) r.rot_out = static_cast<int>(as_i64(*x, "rot_out"));
    if (const auto *x = v.get("n")) r.n = static_cast<int>(as_i64(*x, "n"));
    if (const auto *x = v.get("block")) r.block = static_cast<int>(as_i64(*x, "block"));
    const auto *parts = v.get_object("parts");
    if (!parts) fail(m.path, "tensor " + r.name + " has no parts object");
    for (const auto &pk : parts->obj) {
      if (!pk.second.is_string() || pk.second.str.empty())
        fail(m.path, "tensor " + r.name + ".parts." + pk.first + " is not a non-empty safetensors name");
      r.parts[pk.first] = pk.second.str;
    }
    for (const auto &f : v.obj) {
      if (f.first == "kind" || f.first == "code" || f.first == "role" || f.first == "dtype" ||
          f.first == "sign_in" || f.first == "tile_order" || f.first == "shape" || f.first == "layer" ||
          f.first == "shard" || f.first == "unit" || f.first == "rot_in" || f.first == "rot_out" ||
          f.first == "n" || f.first == "block" || f.first == "parts")
        continue;
      if (f.second.is_string()) r.extra[f.first] = f.second.str;
    }
    if (r.kind == "packed" && r.tile_order != "input_major")
      fail(m.path, "tensor " + r.name + " tile_order is not input_major");
    m.tensors.emplace(r.name, std::move(r));
  }
  return m;
}

const TensorRecord *Manifest::find(std::string_view name) const {
  const auto it = tensors.find(std::string(name));
  return it == tensors.end() ? nullptr : &it->second;
}

const TensorRecord &Manifest::at(std::string_view name) const {
  const auto *r = find(name);
  if (!r) throw std::runtime_error("fitq2 " + path + ": no tensor " + std::string(name));
  return *r;
}

}  // namespace xenithium::fitq2
