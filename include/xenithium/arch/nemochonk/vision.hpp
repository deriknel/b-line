// Xenithium · nemochonk arch: 30-layer Pixtral Vision Tower + Mistral3 2x2 PatchMerger + Adapter
// Supports --vision 1 (Card-0 GPU only, +~1.75 GiB Card 0 / +0.000 GiB Card 1)
// and --vision-cpu 1 (zero-VRAM host CPU offload, +0.000 GiB GPU VRAM).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/server/server.hpp"
#include "xenithium/util/video.hpp"
#include "xenithium/util/image.hpp"

namespace sycl {
inline namespace _V1 {
class queue;
}
}  // namespace sycl

namespace xenithium::arch::nemochonk {

struct PixtralConfig {
  int hidden = 2048;
  int intermediate = 6144;
  int heads = 16;
  int layers = 30;
  int patch_size = 14;
  int spatial_merge = 2;
  int max_image_size = 1540;
  float rope_theta = 10000.0f;
  float norm_eps = 1e-5f;
  int text_hidden = 3072;
  int32_t image_token_id = 10;
  int32_t image_break_id = 12;
  int32_t image_end_id = 13;
  int group = 128;

  int head_dim() const { return hidden / heads; }
  int patch_dim() const { return 3 * patch_size * patch_size; }
  int merge_factor() const { return patch_size * spatial_merge; }
  // Card 0 scratch the encoder allocates at the first image of max_pixels and keeps (Impl::ensure_gpu_scratch).
  int64_t scratch_bytes(int64_t max_pixels) const {
    const int64_t patches = max_pixels / (patch_size * patch_size);
    return patches * (int64_t(hidden) * (4 + 2 * 4 + 2 * 3 + 2) + int64_t(intermediate) * 2 * 2 + patch_dim() * 2 +
                      text_hidden + head_dim() / 2 * 4 * 2);
  }
};

struct PixtralStats {
  bool cpu_offload = false;
  double load_seconds = 0.0;
  size_t gpu_bytes = 0;   // Card 0 only; 0 in CPU offload mode
  size_t host_bytes = 0;
  int layers = 0;
  int bf16_modules = 0;
  int q8_modules = 0;
};

// XEN_NEMO_VISION_RAM=1: the encoder runs on card 0, its q8 weights wait in pinned host RAM and cross PCIe per image.
inline bool pixtral_weights_in_ram() {
  const char *e = std::getenv("XEN_NEMO_VISION_RAM");
  return e && *e == '1';
}
// Card-0 VRAM of the encoder's weights and its unpack buffers, without the per-image scratch.
inline double pixtral_weights_gib() { return pixtral_weights_in_ram() ? 0.30 : 1.75; }

class PixtralVisionEncoder {
 public:
  // card0_q may be nullptr when cpu_offload == true (0.000 GiB GPU VRAM).
  PixtralVisionEncoder(sycl::queue *card0_q, const std::string &pack_dir, bool cpu_offload, int threads = 16);
  ~PixtralVisionEncoder();
  PixtralVisionEncoder(const PixtralVisionEncoder &) = delete;
  PixtralVisionEncoder &operator=(const PixtralVisionEncoder &) = delete;

  const PixtralConfig &config() const;
  const PixtralStats &stats() const;

  // Preprocess + encode RGB image into [ht * wt][text_hidden] bf16 embeddings.
  bool encode_image(const util::Image &img, int64_t max_pixels, std::vector<uint16_t> &out_bf16,
                    int &out_ht, int &out_wt, double &encode_ms, std::string &err);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Host-RAM image embedding ring store (0.000 GiB GPU VRAM).
class PixtralVisionStore {
 public:
  PixtralVisionStore(std::unique_ptr<PixtralVisionEncoder> enc, int64_t vocab, int64_t max_pixels, int max_images);
  ~PixtralVisionStore();
  PixtralVisionStore(const PixtralVisionStore &) = delete;
  PixtralVisionStore &operator=(const PixtralVisionStore &) = delete;

  int64_t vocab() const { return vocab_; }
  int64_t capacity_rows() const { return cap_rows_; }
  int text_hidden() const { return text_hidden_; }
  int64_t max_pixels() const { return max_pixels_; }
  const PixtralConfig &config() const { return enc_->config(); }
  const PixtralStats &stats() const { return enc_->stats(); }

  bool add_image(const util::Image &img, server::MediaHook::Tokens &out, int &status, std::string &err, uint64_t owner = 0);

  const uint16_t *row_ptr(int64_t row) const;

 private:
  struct AllocState;
  std::unique_ptr<PixtralVisionEncoder> enc_;
  int64_t vocab_ = 0;
  int64_t max_pixels_ = 2371600;  // 1540 * 1540
  int64_t cap_rows_ = 0;
  int text_hidden_ = 3072;
  std::vector<uint16_t> pool_;  // [cap_rows_][text_hidden_] bf16 on host
  std::shared_ptr<AllocState> alloc_;
};

class PixtralMediaHook final : public server::MediaHook {
 public:
  explicit PixtralMediaHook(PixtralVisionStore &store, const std::string &vision_ffmpeg = {}) : store_(store) {
    if (!vision_ffmpeg.empty()) {
      std::string why;
      (void)util::find_video_tools(vision_ffmpeg, tools_, why);
    }
  }
  bool add_image(const util::Image &img, Tokens &out, int &status, std::string &err, uint64_t owner = 0) override {
    return store_.add_image(img, out, status, err, owner);
  }
  bool decode_image_aux(const std::string &bytes, util::Image &out, std::string &err) override {
    if (tools_.ffmpeg.empty()) return false;
    return util::decode_image_ffmpeg(bytes, tools_, 120.0, out, err);
  }
  int32_t image_token() const override { return store_.config().image_token_id; }
  int64_t max_pixels() const override { return store_.max_pixels(); }
  int32_t pad_token(int64_t) const override { return store_.config().image_token_id; }
  std::string media_tag() const override { return "pixtral"; }

 private:
  PixtralVisionStore &store_;
  util::VideoTools tools_;
};

std::string resolve_vision_pack_dir(const std::string &vision_model_opt, const std::string &model_dir);

}  // namespace xenithium::arch::nemochonk
