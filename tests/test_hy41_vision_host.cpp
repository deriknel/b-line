// SPDX-License-Identifier: Apache-2.0
// Host & GPU golden parity test for B-Line Hy4.1-flash SigLIP2-So400m AnyRes Vision Encoder.
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/vision/hy41_vision.hpp"

using namespace xenithium::vision;

#define CHECK(cond)                                                               \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
      return 1;                                                                   \
    }                                                                             \
  } while (0)

static float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static double cosine_f32(const std::vector<float> &a, const std::vector<float> &b, float &max_abs) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  max_abs = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

static int test_grid_and_math() {
  Hy41VisionConfig cfg;

  // 1. Exact multiples of 32
  auto p0 = plan_hy41_image_grid(128, 128, cfg);
  CHECK(p0.resized_height == 128 && p0.resized_width == 128);
  CHECK(p0.grid_h == 8 && p0.grid_w == 8 && p0.merged_h == 4 && p0.merged_w == 4);
  CHECK(p0.out_tokens() == 20);  // 4 * (4 + 1)

  auto p1 = plan_hy41_image_grid(256, 160, cfg);
  CHECK(p1.resized_width == 256 && p1.resized_height == 160);
  CHECK(p1.grid_h == 10 && p1.grid_w == 16 && p1.out_tokens() == 45);

  // 2. Arbitrary AnyRes non-multiple of 32 (matches HYV4VLImageProcessor 530x1010 -> 544x1024)
  auto p2 = plan_hy41_image_grid(1010, 530, cfg);
  CHECK(p2.resized_height == 544 && p2.resized_width == 1024);
  CHECK(p2.grid_h == 34 && p2.grid_w == 64 && p2.out_tokens() == 561);

  // 3. Large image capped <= 2048x2048
  auto p3 = plan_hy41_image_grid(4000, 3000, cfg);
  CHECK(static_cast<int64_t>(p3.resized_height) * p3.resized_width <= cfg.max_pixels);
  CHECK((p3.resized_height % 32) == 0 && (p3.resized_width % 32) == 0);

  // 4. Tiny image raised >= min_pixels (4096)
  auto p4 = plan_hy41_image_grid(32, 32, cfg);
  CHECK(static_cast<int64_t>(p4.resized_height) * p4.resized_width >= cfg.min_pixels);
  CHECK((p4.resized_height % 32) == 0 && (p4.resized_width % 32) == 0);

  // 5. Extreme aspect ratio > 200 rejected
  bool threw = false;
  try {
    (void)plan_hy41_image_grid(10000, 10, cfg);
  } catch (const std::exception &) {
    threw = true;
  }
  CHECK(threw);

  // 6. Unfold 2x2 channel-major layout check
  // grid 2x2, hidden=2 -> merged 1x1, out_dim=8 where col = c*4 + dr*2 + dc
  std::vector<float> vit = {
      10.f, 100.f,  // (0,0)
      20.f, 200.f,  // (0,1)
      30.f, 300.f,  // (1,0)
      40.f, 400.f,  // (1,1)
  };
  std::vector<float> unf;
  unfold_hy41_merge_f32(vit.data(), 2, 2, 2, 2, unf);
  CHECK(unf.size() == 8);
  CHECK(unf[0] == 10.f && unf[1] == 20.f && unf[2] == 30.f && unf[3] == 40.f);
  CHECK(unf[4] == 100.f && unf[5] == 200.f && unf[6] == 300.f && unf[7] == 400.f);

  // 7. Pos embed interpolation determinism & bounds
  std::vector<float> pos_tbl(4 * 4 * 2, 0.0f);
  for (int i = 0; i < 16; ++i) {
    pos_tbl[static_cast<size_t>(i) * 2 + 0] = static_cast<float>(i);
    pos_tbl[static_cast<size_t>(i) * 2 + 1] = -static_cast<float>(i);
  }
  std::vector<float> pos_out;
  interpolate_hy41_pos_embed_f32(pos_tbl.data(), 4, 2, 2, 4, pos_out);
  CHECK(pos_out.size() == 2 * 4 * 2);
  for (float v : pos_out) CHECK(std::isfinite(v));

  // 8. Non-16-multiple seq & mseq grid planning (exercises 16-row GEMM padding in GPU forward)
  auto p_odd = plan_hy41_image_grid(96, 96, cfg);
  CHECK(p_odd.grid_h == 6 && p_odd.grid_w == 6 && p_odd.vit_patches() == 36 && p_odd.merged_h == 3 &&
        p_odd.merged_w == 3 && p_odd.out_tokens() == 12);
  auto p_ocr = plan_hy41_image_grid(384, 224, cfg);
  CHECK(p_ocr.grid_h == 14 && p_ocr.grid_w == 24 && p_ocr.vit_patches() == 336 && p_ocr.merged_h == 7 &&
        p_ocr.merged_w == 12 && p_ocr.out_tokens() == 91);
  auto p_1080 = plan_hy41_image_grid(1920, 1080, cfg);
  CHECK(p_1080.resized_width == 1920 && p_1080.resized_height == 1088 && p_1080.grid_h == 68 && p_1080.grid_w == 120);

  // 9. Scratch sizing monotonicity
  const size_t sc_1024 = hy41_vision_scratch_bytes(cfg, int64_t(1024) * 1024);
  const size_t sc_2048 = hy41_vision_scratch_bytes(cfg, int64_t(2048) * 2048);
  CHECK(sc_1024 > 0 && sc_2048 > sc_1024);

  // 10. Zero-flag auto-discovery, direct .safetensors path, nested config.json & preprocessor_config.json
  {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "hy41_vision_host_ux_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    const fs::path model_dir = tmp / "INT4-Main";
    const fs::path vis_dir = tmp / "Vision-Hy41";
    fs::create_directories(model_dir);
    fs::create_directories(vis_dir);
    {
      std::ofstream(vis_dir / "hy41_vision.safetensors") << "stub";
      std::ofstream(vis_dir / "other_unrelated.safetensors") << "stub";
      std::ofstream(vis_dir / "config.json")
          << "{\"vision_config\": {\"num_hidden_layers\": 27, \"hidden_size\": 1152, "
             "\"num_attention_heads\": 16, \"intermediate_size\": 4304, \"patch_size\": 16, "
             "\"spatial_merge_size\": 2, \"out_hidden_size\": 3072, \"max_image_size\": 2048}}";
      std::ofstream(vis_dir / "preprocessor_config.json")
          << "{\"min_pixels\": 8192, \"max_pixels\": 2097152}";
    }
    // Auto-discover sibling ../Vision-Hy41/
    const std::string auto_path = resolve_hy41_vision_path(model_dir.string(), "");
    CHECK(fs::path(auto_path) == fs::canonical(vis_dir));
    // Direct .safetensors file path preserved verbatim (not stripped to directory)
    const std::string direct_path =
        resolve_hy41_vision_path(model_dir.string(), (vis_dir / "hy41_vision.safetensors").string());
    CHECK(fs::path(direct_path) == fs::canonical(vis_dir / "hy41_vision.safetensors"));
    // Nested vision_config + preprocessor_config.json pixel bounds
    const auto loaded_cfg = load_hy41_vision_config_from_path(direct_path);
    CHECK(loaded_cfg.layers == 27 && loaded_cfg.hidden == 1152 && loaded_cfg.out_hidden_size == 3072);
    CHECK(loaded_cfg.min_pixels == 8192 && loaded_cfg.max_pixels == 2097152);
    // Reject missing path cleanly
    bool bad_threw = false;
    try {
      (void)resolve_hy41_vision_path(model_dir.string(), (tmp / "Missing").string());
    } catch (const std::exception &) {
      bad_threw = true;
    }
    CHECK(bad_threw);
    fs::remove_all(tmp, ec);
  }

  // Explicit --vision 0 must win over --vision-cpu 1 / XEN_VISION_CPU=1
  if (hy41_vision_enabled(0, /*vision_explicit=*/true, /*vision_cpu=*/1)) return 1;
  if (hy41_vision_enabled(0, /*vision_explicit=*/true, /*vision_cpu=*/0)) return 1;
  if (hy41_vision_enabled(0, /*vision_explicit=*/false, /*vision_cpu=*/0)) return 1;
  if (!hy41_vision_enabled(0, /*vision_explicit=*/false, /*vision_cpu=*/1)) return 1;
  if (!hy41_vision_enabled(1, /*vision_explicit=*/true, /*vision_cpu=*/0)) return 1;
  if (!hy41_vision_enabled(1, /*vision_explicit=*/true, /*vision_cpu=*/1)) return 1;
  std::printf("[PASS] test_grid_and_math\n");
  return 0;
}

struct GoldenCase {
  uint32_t img_h = 0, img_w = 0, grid_h = 0, grid_w = 0, out_tokens = 0, out_dim = 0;
  std::vector<uint8_t> rgb;
  std::vector<float> patches;
  std::vector<float> emb_pos;
  std::vector<float> vit_last;
  std::vector<float> out_q8;
};

static bool load_golden(const std::string &path, std::vector<GoldenCase> &cases) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  char magic[8] = {};
  in.read(magic, 8);
  if (!in || std::memcmp(magic, "HY41VIS1", 8) != 0) return false;
  uint32_t n = 0;
  in.read(reinterpret_cast<char *>(&n), 4);
  cases.resize(n);
  for (uint32_t i = 0; i < n; ++i) {
    auto &c = cases[i];
    uint32_t hdr[6] = {};
    in.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
    c.img_h = hdr[0];
    c.img_w = hdr[1];
    c.grid_h = hdr[2];
    c.grid_w = hdr[3];
    c.out_tokens = hdr[4];
    c.out_dim = hdr[5];
    const size_t n_pix = static_cast<size_t>(c.img_h) * c.img_w * 3;
    const size_t n_pat = static_cast<size_t>(c.grid_h) * c.grid_w;
    c.rgb.resize(n_pix);
    c.patches.resize(n_pat * 768);
    c.emb_pos.resize(n_pat * 1152);
    c.vit_last.resize(n_pat * 1152);
    c.out_q8.resize(static_cast<size_t>(c.out_tokens) * c.out_dim);
    in.read(reinterpret_cast<char *>(c.rgb.data()), static_cast<std::streamsize>(c.rgb.size()));
    in.read(reinterpret_cast<char *>(c.patches.data()), static_cast<std::streamsize>(c.patches.size() * 4));
    in.read(reinterpret_cast<char *>(c.emb_pos.data()), static_cast<std::streamsize>(c.emb_pos.size() * 4));
    in.read(reinterpret_cast<char *>(c.vit_last.data()), static_cast<std::streamsize>(c.vit_last.size() * 4));
    in.read(reinterpret_cast<char *>(c.out_q8.data()), static_cast<std::streamsize>(c.out_q8.size() * 4));
    if (!in) return false;
  }
  return true;
}

static int run_golden_suite(const std::string &pack_dir, const std::string &golden_path,
                            bool use_gpu, int max_cases) {
  std::vector<GoldenCase> cases;
  CHECK(load_golden(golden_path, cases));
  CHECK(!cases.empty());

  std::unique_ptr<sycl::queue> q;
  if (use_gpu) {
    q = std::make_unique<sycl::queue>(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("[GPU] device=%s\n", q->get_device().get_info<sycl::info::device::name>().c_str());
  }

  Hy41VisionEncoder enc(use_gpu ? q.get() : nullptr, pack_dir, !use_gpu, 16);
  const auto &st = enc.stats();
  std::printf("[%s] loaded layers=%d q8=%d bf16=%d gpu=%.3f GiB host=%.3f GiB load=%.2fs\n",
              use_gpu ? "GPU" : "CPU", st.layers, st.q8_modules, st.bf16_tensors,
              static_cast<double>(st.gpu_bytes) / 1073741824.0,
              static_cast<double>(st.host_bytes) / 1073741824.0, st.load_seconds);
  if (!use_gpu) CHECK(st.gpu_bytes == 0);
  CHECK(st.q8_modules == 135 || (st.q8_modules == 0 && st.bf16_tensors >= 140));

  const int n_run = std::min(static_cast<int>(cases.size()), max_cases);
  for (int ci = 0; ci < n_run; ++ci) {
    const auto &c = cases[static_cast<size_t>(ci)];
    std::vector<float> got_emb, got_vit;
    std::vector<uint16_t> got_out_bf16;
    int got_toks = 0;
    double ms = 0.0;
    std::string err;
    const bool ok = enc.encode_patches_taps(c.patches.data(), static_cast<int>(c.grid_h),
                                            static_cast<int>(c.grid_w), got_emb, got_vit,
                                            got_out_bf16, got_toks, ms, err);
    if (!ok) std::fprintf(stderr, "encode_patches_taps error: %s\n", err.c_str());
    CHECK(ok);
    CHECK(got_toks == static_cast<int>(c.out_tokens));

    std::vector<float> got_out(got_out_bf16.size());
    for (size_t i = 0; i < got_out_bf16.size(); ++i) got_out[i] = bf16_to_f32(got_out_bf16[i]);

    float me = 0, mv = 0, mo = 0;
    const double ce = cosine_f32(got_emb, c.emb_pos, me);
    const double cv = cosine_f32(got_vit, c.vit_last, mv);
    const double co = cosine_f32(got_out, c.out_q8, mo);
    std::printf("[%s Case %d grid=%ux%u -> %u toks] %.1f ms | cos_emb=%.7f(max=%.4f) cos_vit=%.7f(max=%.4f) cos_out=%.7f(max=%.4f)\n",
                use_gpu ? "GPU" : "CPU", ci, c.grid_h, c.grid_w, c.out_tokens, ms, ce, me, cv, mv, co, mo);
    CHECK(ce >= 0.9999);
    CHECK(cv >= 0.999);
    CHECK(co >= 0.9995);

    // End-to-end Image -> preprocess -> encode check
    xenithium::util::Image im;
    im.w = static_cast<int>(c.img_w);
    im.h = static_cast<int>(c.img_h);
    im.rgb = c.rgb;
    std::vector<uint16_t> e2e_bf16;
    Hy41GridPlan plan;
    double e2e_ms = 0.0;
    CHECK(enc.encode(im, e2e_bf16, plan, e2e_ms, err));
    CHECK(plan.grid_h == static_cast<int>(c.grid_h) && plan.grid_w == static_cast<int>(c.grid_w));
    CHECK(plan.out_tokens() == static_cast<int>(c.out_tokens));
    std::vector<float> e2e_f32(e2e_bf16.size());
    for (size_t i = 0; i < e2e_bf16.size(); ++i) e2e_f32[i] = bf16_to_f32(e2e_bf16[i]);
    float me2e = 0.0f;
    const double ce2e = cosine_f32(e2e_f32, c.out_q8, me2e);
    std::printf("[%s Case %d E2E Image %ux%u] %.1f ms | cos_e2e=%.7f(max=%.4f)\n",
                use_gpu ? "GPU" : "CPU", ci, c.img_w, c.img_h, e2e_ms, ce2e, me2e);
    // Exact-size cases must match >= 0.999; bicubic-resized AnyRes case matches >= 0.99 (minor PIL vs C++ bicubic rounding)
    const double min_e2e = (c.img_h == c.grid_h * 16 && c.img_w == c.grid_w * 16) ? 0.999 : 0.99;
    CHECK(ce2e >= min_e2e);
  }
  return 0;
}

int main() {
  if (test_grid_and_math() != 0) return 1;

  const char *pack = std::getenv("XEN_HY41_VIS_PACK");
  const char *gold = std::getenv("XEN_HY41_VIS_GOLDEN");
  if (pack && *pack && gold && *gold) {
    const bool run_gpu = std::getenv("XEN_HY41_VIS_GPU") && std::atoi(std::getenv("XEN_HY41_VIS_GPU")) != 0;
    const bool all_cpu = std::getenv("XEN_HY41_VIS_ALL_CASES") && std::atoi(std::getenv("XEN_HY41_VIS_ALL_CASES")) != 0;
    if (!run_gpu) {
      if (run_golden_suite(pack, gold, false, all_cpu ? 3 : 2) != 0) return 1;
    } else {
      if (run_golden_suite(pack, gold, true, 3) != 0) return 1;
    }
  } else {
    std::printf("[SKIP] real-weight golden parity (set XEN_HY41_VIS_PACK & XEN_HY41_VIS_GOLDEN)\n");
  }
  std::printf("hy41_vision_host: ALL CHECKS PASS\n");
  return 0;
}
