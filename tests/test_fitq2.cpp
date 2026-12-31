// Experimental FITQ 2.0 manifest + host decoder gates against the official vectors_v2.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "xenithium/fitq2/decode.hpp"
#include "xenithium/fitq2/manifest.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
using namespace xenithium;

namespace {

int fails = 0;
void check(bool ok, const std::string &what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

const json::Value *array_at(const json::Value &obj, const char *key) {
  const auto *v = obj.get(key);
  return v && v->is_array() ? v : nullptr;
}

bool compare_first(const std::vector<float> &got, const json::Value &want, const std::string &what) {
  const auto *a = want.get_array("first16_rotated");
  if (!a) a = want.get_array("first16");
  if (!a) return true;
  if (got.size() < a->arr.size()) return false;
  for (size_t i = 0; i < a->arr.size(); ++i) {
    const double w = a->arr[i].num;
    const double g = got[i];
    const double tol = 1e-5 * std::max(1.0, std::fabs(w));
    if (std::fabs(g - w) > tol) {
      std::printf("  mismatch %s[%zu]: got %.9g want %.9g\n", what.c_str(), i, g, w);
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  const char *env = std::getenv("XEN_FITQ2_VECTORS");
#ifdef XENITHIUM_FITQ2_VECTORS
  const char *def = XENITHIUM_FITQ2_VECTORS;
#else
  const char *def = "../tests/data/fitq2";
#endif
  const fs::path vec = argc > 1 ? argv[1] : (env ? env : def);
  if (!fs::exists(vec / "single" / "fitq_manifest.json")) {
    std::printf("SKIP: FITQ2 vectors not found at %s\n", vec.c_str());
    return 0;
  }

  const auto manifest = fitq2::Manifest::open((vec / "single").string());
  const auto ck = model::Checkpoint::open((vec / "single").string());
  check(manifest.snapshot == "2.0-dev" || manifest.snapshot == "2.0", "manifest snapshot is 2.0/2.0-dev");
  check(manifest.a8_block_size == 128, "a8_block_size = 128");
  check(manifest.required_features.empty(), "required_features empty");
  check(manifest.names.count("embedding") && manifest.names.count("experts") && manifest.names.count("head") &&
            manifest.names.count("layers"),
        "meta.names has embedding/experts/head/layers");
  check(!manifest.tensors.empty(), "manifest has tensors");

  std::ifstream f(vec / "EXPECTED.json");
  std::ostringstream ss;
  ss << f.rdbuf();
  json::Value expected;
  std::string err;
  check(json::parse(ss.str(), expected, &err), "EXPECTED.json parses");
  const auto *files = expected.get_object("files");
  const auto *single = files ? files->get_object("single") : nullptr;
  const auto *want_tensors = single ? single->get_object("tensors") : nullptr;
  check(want_tensors != nullptr, "EXPECTED.json has files.single.tensors");

  size_t checked = 0;
  for (const auto &kv : manifest.tensors) {
    const auto &t = kv.second;
    const auto *w = want_tensors ? want_tensors->get_object(t.name) : nullptr;
    if (!w) continue;
    if (t.kind == "packed" || t.kind == "plain8") {
      const auto got = fitq2::decode_matrix_rotated(manifest, ck, t);
      check(compare_first(got, *w, t.name), "matrix decode " + t.name);
      ++checked;
    } else if (t.kind == "packedrow" || t.kind == "int8row") {
      const auto got = fitq2::decode_rows(manifest, ck, t);
      check(compare_first(got, *w, t.name), "rows decode " + t.name);
      ++checked;
    } else if (t.kind == "signs") {
      const auto got = fitq2::decode_signs(manifest, ck, t);
      const auto *neg = array_at(*w, "first16_neg");
      bool ok = neg != nullptr && got.size() >= neg->arr.size();
      for (size_t i = 0; ok && i < neg->arr.size(); ++i)
        ok = (got[i] < 0 ? 1 : 0) == static_cast<int>(neg->arr[i].num);
      check(ok, "sign decode " + t.name);
      ++checked;
    }
  }
  check(checked > 20, "decoded a meaningful set of tensors (" + std::to_string(checked) + ")");

  // Signed int8 + epilogue must reproduce the float reference, and the VNNI pack
  // must be the layout gemm_int8_m4 reads (round-trips on every DPAS-legal matrix).
  size_t i8_checked = 0, vnni_checked = 0;
  for (const auto &kv : manifest.tensors) {
    const auto &t = kv.second;
    if (t.kind != "packed" && t.kind != "plain8") continue;
    const auto ref = fitq2::decode_matrix_rotated(manifest, ck, t);
    const auto i8 = fitq2::decode_matrix_i8(manifest, ck, t);
    bool recon = i8.n == t.shape[0] && i8.k == t.shape[1] && ref.size() == i8.w.size();
    double worst = 0;
    const float shift = static_cast<float>(i8.centre) - 128.f;
    for (int64_t r = 0; recon && r < i8.n; ++r) {
      const float sc = i8.scale[static_cast<size_t>(r)];
      for (int64_t c = 0; c < i8.k; ++c) {
        const float got = sc * (static_cast<float>(i8.w[static_cast<size_t>(r * i8.k + c)]) - shift);
        const float want = ref[static_cast<size_t>(r * i8.k + c)];
        const double rel = std::fabs(static_cast<double>(got) - want) / std::max(1.0, std::fabs(static_cast<double>(want)));
        worst = std::max(worst, rel);
      }
    }
    // scale*(q-centre) versus (q-centre)*unit*s_row: same value, one multiply reassociated.
    check(recon && worst < 1e-6, "int8 reconstructs " + t.name);

    constexpr int m = 4;
    std::vector<int8_t> a(static_cast<size_t>(m) * static_cast<size_t>(i8.k));
    for (int r = 0; r < m; ++r)
      for (int64_t c = 0; c < i8.k; ++c)
        a[static_cast<size_t>(r) * i8.k + c] = static_cast<int8_t>(((r * 17 + static_cast<int>(c) * 3) % 251) - 120);
    std::vector<float> y(static_cast<size_t>(m) * static_cast<size_t>(i8.n));
    fitq2::gemm_i8_epilogue(a.data(), m, i8, y.data());
    bool gemm_ok = true;
    for (int r = 0; gemm_ok && r < m; ++r) {
      for (int64_t col = 0; col < i8.n; ++col) {
        double acc = 0;
        for (int64_t c = 0; c < i8.k; ++c)
          acc += static_cast<double>(a[static_cast<size_t>(r) * i8.k + c]) * static_cast<double>(ref[static_cast<size_t>(col) * i8.k + c]);
        const double g = y[static_cast<size_t>(r) * i8.n + col];
        const double tol = 1e-5 * std::max(1.0, std::fabs(acc));
        if (std::fabs(g - acc) > tol) gemm_ok = false;
      }
    }
    check(gemm_ok, "int8 epilogue gemm " + t.name);

    if (i8.dp_ready()) {
      const auto packed = fitq2::pack_matrix_vnni(i8);
      const int ntiles = static_cast<int>(i8.n / 16);
      const int chunks = static_cast<int>(i8.k / 32);
      bool round = packed.size() == static_cast<size_t>(chunks) * ntiles * 512;
      for (int chunk = 0; round && chunk < chunks; ++chunk) {
        for (int tile = 0; tile < ntiles; ++tile) {
          const int8_t *block = packed.data() + (static_cast<size_t>(chunk) * ntiles + tile) * 512;
          for (int lane = 0; lane < 16; ++lane) {
            const int row = tile * 16 + lane;
            for (int kk = 0; kk < 32; ++kk) {
              const int dword = (kk / 4) * 16 + lane;
              const int8_t got = block[dword * 4 + (kk % 4)];
              const int8_t want = i8.w[static_cast<size_t>(row) * i8.k + chunk * 32 + kk];
              if (got != want) round = false;
            }
          }
        }
      }
      check(round, "vnni pack " + t.name);
      ++vnni_checked;
    }
    ++i8_checked;
  }
  check(i8_checked >= 16, "int8 path covered the code ladder (" + std::to_string(i8_checked) + ")");
  check(vnni_checked >= 1, "at least one matrix packed for gemm_int8_m4");

  // Sharded folder must decode the same logical tensor identically.
  if (fs::exists(vec / "sharded" / "fitq_manifest.json")) {
    const auto sm = fitq2::Manifest::open((vec / "sharded").string());
    const auto sc = model::Checkpoint::open((vec / "sharded").string(), true, true);
    const auto &t = sm.at("model.language_model.layers.0.proj_fq2.weight");
    const auto got = fitq2::decode_matrix_rotated(sm, sc, t);
    const auto &orig = manifest.at("model.language_model.layers.0.proj_fq2.weight");
    const auto got_orig = fitq2::decode_matrix_rotated(manifest, ck, orig);
    bool same = got.size() == got_orig.size();
    for (size_t i = 0; same && i < got.size(); ++i) same = std::fabs(got[i] - got_orig[i]) < 1e-6f;
    check(same, "sharded == single for proj_fq2.weight");

    // An index that lists FITQ2 padding entries must still open with skip_fitq_pads: pads
    // stay out of the catalog, but each weight_map entry is checked against the shard that
    // actually carries it (the fixture shards duplicate __fitq_shard_pad and __fitq_pad_*).
    const fs::path tmp = fs::temp_directory_path() / ("xenithium_fitq2_pads_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    const fs::path src = vec / "sharded";
    for (const auto &e : fs::directory_iterator(src)) {
      if (!e.is_regular_file() || e.path().extension() != ".safetensors") continue;
      fs::create_symlink(fs::absolute(e.path()), tmp / e.path().filename(), ec);
      if (ec) {
        ec.clear();
        fs::copy_file(e.path(), tmp / e.path().filename(), fs::copy_options::overwrite_existing, ec);
      }
    }
    std::ifstream sf(src / "model.safetensors.index.json");
    std::ostringstream sb;
    sb << sf.rdbuf();
    const std::string base_index = sb.str();
    const std::string marker = "\"weight_map\": {";
    const auto at = base_index.find(marker);
    auto write_index = [&](const std::string &entries) {
      std::string text = base_index;
      if (at != std::string::npos) text.insert(at + marker.size(), entries);
      std::ofstream out(tmp / "model.safetensors.index.json", std::ios::binary);
      out << text;
    };

    write_index("\n    \"__fitq_shard_pad\": \"model-00002-of-00004.safetensors\","
                "\n    \"__fitq_pad_0\": \"model-00003-of-00004.safetensors\",");
    bool pad_index_ok = false;
    try {
      const auto pc = model::Checkpoint::open(tmp.string(), true, true);
      pad_index_ok = pc.find("__fitq_shard_pad") == nullptr && pc.find("__fitq_pad_0") == nullptr &&
                     pc.find("model.language_model.layers.0.proj_fq2.weight.streams") != nullptr;
    } catch (const std::exception &e) {
      std::printf("  pad index: %s\n", e.what());
    }
    check(pad_index_ok, "sharded opens with an index that lists pad entries");

    write_index("\n    \"__fitq_pad_29\": \"model-00004-of-00004.safetensors\",");
    bool wrong_shard_rejected = false;
    try {
      model::Checkpoint::open(tmp.string(), true, true);
    } catch (const std::exception &) {
      wrong_shard_rejected = true;
    }
    check(wrong_shard_rejected, "pad listed in a shard that does not carry it is rejected");
    fs::remove_all(tmp, ec);
  }

  std::printf("%s: FITQ2 backend, %d failures, %zu tensors checked\n", fails ? "FAILED" : "PASSED", fails, checked);
  return fails ? 1 : 0;
}
