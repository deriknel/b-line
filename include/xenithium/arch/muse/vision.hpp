// Xenithium · muse arch: the image encoder (ViT-G/14, 50 blocks of window / full attention, 2x2 pixel shuffle, the
// adapter and the projection into the text model's hidden size) on the card, and the host side that turns an image
// into its input. Follows transformers' MuseGlimmerVisionModel / MuseGlimmerImageProcessor.
// Added in 2026 for the Muse-Glimmer port (not upstream; see NOTICE, CHANGES.md). Apache-2.0.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/arch/common/vision.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/image.hpp"

namespace xenithium::model {
class Checkpoint;
}

namespace xenithium::arch::muse {

struct VisionSpec {
  // vc: depth, hidden, heads, inter, patch, merge, temporal, num_pos (side x side), out_hidden (the text hidden),
  // image_token (<|patch|>), vision_start / vision_end (<|image_start|> / <|image_end|>)
  model::VisionConfig vc;
  std::vector<uint8_t> full;  // per block: 1 = attention over the whole image, 0 = inside its window
  int side = 32;              // the position table is side x side; a window is side x side patches
  int merged = 0;             // the tower's output per token: hidden x merge^2
  int adapter = 0;            // the adapter's width
  float ln_eps = 1e-5f, rms_eps = 1e-6f, rope_theta = 10000.f;
  int max_tokens = 4096;      // the processor's max_image_tokens
  // false + why when the folder has no image encoder (config.json's vision_config, vision.safetensors' tensors)
  static bool load(const std::string &dir, const model::Checkpoint &ck, VisionSpec &out, std::string &why);
};

// The resize target of an image, in patches (both even): the processor's smart_resize with at most max_tokens tokens.
void vision_grid(const VisionSpec &vs, int height, int width, int max_tokens, int &gh, int &gw);
// The windows of a gh x gw grid: order[k] = the raster patch at place k (windows row-major, patches row-major inside
// one), seg = the windows' first places and the total.
void vision_windows(int gh, int gw, int side, std::vector<int32_t> &order, std::vector<int32_t> &seg);
// An image -> the tower's input, patches in window order.
bool vision_preprocess(const VisionSpec &vs, const util::Image &img, int max_tokens, model::VisionInput &out, std::string &err);

class VisionTower final : public arch::VisionEncoder {
 public:
  VisionTower(Fabric &fab, int card, const model::Checkpoint &ck, const VisionSpec &vs, int max_patches);
  ~VisionTower() override;
  static size_t bytes(const VisionSpec &vs, int max_patches);
  // dst[0]: [tokens][out_hidden] bf16 on the card, the rows the text model reads in place of an embedding
  void encode(const model::VisionInput &in, const std::vector<void *> &dst) override;
  double last_ms() const override { return last_ms_; }

 private:
  struct Block;
  struct Impl;
  Impl *m_ = nullptr;
  double last_ms_ = 0;
};

}  // namespace xenithium::arch::muse
