#pragma once
// Image input for NemoChonk: the checkpoint's vision encoder (a Pixtral-style ViT: patch embedding, RMSNorm,
// pre-norm blocks of 2D-rotary attention and a gated SiLU feed-forward, then RMSNorm, a 2 x 2 patch merger and a
// two-layer adapter into the language model's width) on one card, and the rows its images hold in a prompt.
//
// The weights come from scripts/nemochonk/prepare_vision.py (vision.bin + vision.tsv), which reorders three
// tensors so the encoder kernels of kernels/encoder/vit.hpp apply as they are.
//
// An image takes grid_h x (grid_w + 1) prompt positions, as mistral_common lays them out: grid_w image rows
// then a break token per grid row, the last break replaced by the end token. The server hands a request one
// range of virtual ids (>= the vocabulary) per image; the model asks ImageRows what each id stands for.
#include "xenithium/arch/nemochonk/model.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/util/image.hpp"
#include <cstdint>
#include <memory>
#include <string>

namespace xenithium::nemochonk {

// The encoder and the store of encoded images, as the server's media hook.
class Vision final : public server::MediaHook, public ImageRows {
public:
  // dir holds vision.bin and vision.tsv. card: the Level Zero GPU (0 or 1) that holds the encoder.
  Vision(const std::string &dir, int card, int64_t vocab, int width, int64_t max_pixels, int images);
  ~Vision() override;
  Vision(const Vision &) = delete;
  Vision &operator=(const Vision &) = delete;

  bool add_image(const util::Image &img, Tokens &out, int &status, std::string &err, uint64_t owner = 0) override;
  int32_t image_token() const override;
  int64_t max_pixels() const override;
  const uint16_t *row(int32_t id, int32_t &token) const override;

  size_t device_bytes() const;  // weights and workspaces on the card
  // What a load will hold on the card, for --plan: the weights file, the workspaces and the attention scores of
  // the largest image. Throws when dir has no encoder.
  static size_t plan_bytes(const std::string &dir, int64_t max_pixels);

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

}  // namespace xenithium::nemochonk
