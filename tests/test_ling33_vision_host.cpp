// B-Line host gate: Ling-3.3-flash Qwen3-VL Vision math + real Shard-1 PyTorch parity (cos >= 0.999, 0 GPUs).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "xenithium/vision/ling33_vision.hpp"

using namespace xenithium;
using namespace xenithium::vision;

namespace {

int g_pass = 0, g_fail = 0;

void check(bool ok, const std::string &what) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void test_grid_and_rope_math() {
  Ling33VisionConfig cfg;
  auto p1 = plan_ling33_image_grid(640, 480, cfg);
  check((p1.resized_height % 32) == 0 && (p1.resized_width % 32) == 0, "smart_resize aligns to factor=32");
  check(p1.out_tokens() == p1.merged_h * p1.merged_w && p1.vit_patches() == p1.out_tokens() * 4, "2x2 spatial merge token count");

  // Preprocessing synthetic RGB image
  util::Image img;
  img.w = 64; img.h = 64;
  img.rgb.resize(static_cast<size_t>(img.w) * static_cast<size_t>(img.h) * 3u, 128u);
  std::vector<float> patches;
  Ling33GridPlan gp;
  preprocess_ling33_image(img, cfg, patches, gp);
  check(gp.grid_h == 4 && gp.grid_w == 4 && gp.out_tokens() == 4, "64x64 -> 4x4 grid -> 4 merged tokens");
  check(patches.size() == 16u * 1536u, "merge-ordered patch buffer size");

  // 2D RoPE unit-norm check (cos^2 + sin^2 == 1)
  std::vector<float> cs, sn;
  build_ling33_2d_rope(4, 4, cfg, cs, sn);
  double max_err = 0.0;
  for (size_t i = 0; i < cs.size(); ++i) {
    max_err = std::max(max_err, std::fabs(static_cast<double>(cs[i]) * cs[i] + static_cast<double>(sn[i]) * sn[i] - 1.0));
  }
  check(max_err < 1e-6, "2D Vision RoPE exact unit circle (FP64->FP32)");
}

void test_real_weight_pytorch_parity() {
  namespace fs = std::filesystem;
  const char *env_gold = std::getenv("LING33_GOLDEN_DIR");
  if (!env_gold || !env_gold[0]) {
    std::printf("  (skipping real-weight Vision parity: LING33_GOLDEN_DIR not set)\n");
    return;
  }
  const fs::path gdir = fs::path(env_gold) / "golden_vision";
  const fs::path st = gdir / "ling33_vision_bf16.safetensors";
  const fs::path pf = gdir / "patches_4x4.f32";
  const fs::path gf = gdir / "golden_out_4x4.f32";
  if (!fs::exists(st) || !fs::exists(pf) || !fs::exists(gf)) {
    std::printf("  (skipping real-weight Vision parity: %s not present)\n", gdir.c_str());
    return;
  }

  std::vector<float> patches(16u * 1536u), golden(4u * 4096u);
  {
    std::ifstream f(pf, std::ios::binary);
    f.read(reinterpret_cast<char *>(patches.data()), static_cast<std::streamsize>(patches.size() * 4u));
  }
  {
    std::ifstream f(gf, std::ios::binary);
    f.read(reinterpret_cast<char *>(golden.data()), static_cast<std::streamsize>(golden.size() * 4u));
  }

  Ling33VisionConfig cfg;
  Ling33VisionEncoder enc(st.string(), cfg, /*cpu_offload=*/true, -1, 16);
  check(enc.stats().cpu_offload && enc.stats().gpu_bytes == 0, "CPU offload uses 0 B GPU VRAM");

  std::vector<uint16_t> out_bf16;
  double ms = 0.0;
  std::string err;
  const bool ok = enc.encode_patches(patches.data(), 4, 4, out_bf16, ms, err);
  check(ok && out_bf16.size() == golden.size(), "encode_patches succeeded on real 27L Shard-1 weights");

  if (ok && out_bf16.size() == golden.size()) {
    double dot = 0.0, na = 0.0, nb = 0.0, mad = 0.0;
    for (size_t i = 0; i < golden.size(); ++i) {
      const double a = static_cast<double>(bf16_to_f32(out_bf16[i]));
      const double b = static_cast<double>(golden[i]);
      dot += a * b; na += a * a; nb += b * b;
      mad = std::max(mad, std::fabs(a - b));
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
    std::printf("  Real-weight 27L Ling-3.3 Vision CPU vs PyTorch: cos=%.8f mad=%.6f (%.1f ms, 0 B VRAM)\n",
                cos_sim, mad, ms);
    check(cos_sim >= 0.9999, "real-weight 27L Vision parity cos >= 0.9999 vs PyTorch");
  }
}

}  // namespace

int main() {
  test_grid_and_rope_math();
  test_real_weight_pytorch_parity();
  std::printf("ling33-vision-host: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
