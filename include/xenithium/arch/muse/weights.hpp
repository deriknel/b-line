// Xenithium · muse arch: checkpoint reader for the Muse-Glimmer-1.5-30B language model.
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
//
// Two checkpoint layouts are read, both the HF safetensors of the same model:
//  - INT4 (`Muse-Glimmer-1.5-30B-INT4`, ~16 GB): the trained QAT checkpoint. Every linear weight is stored as
//    `weight_packed` (uint8 [N, K/2], low nibble = even column), `weight_scale` (F16 [N, K/256]) and
//    `weight_offset` (F16 [N, K/256], a fractional zero point); w = (q + offset) * scale, rounded to BF16
//    (qat_quantization_spec.json: "dequantizes bit for bit to the trained bfloat16 values").
//  - BF16 (`Muse-Glimmer-1.5-30B`, ~60 GB): the weights as BF16.
//  - W4-g32 (`Muse-Glimmer-1.5-30B-B-Line-W4-g32`, ~16 GB): the pack the GPU preview runs, B-Line's dense W4 ct_zp
//    layout: `weight_packed` (I32 [N, K/8], code i of word j at bits 4i), `weight_scale` (F16 [N, K/32]) and
//    `weight_zero_point` (I32 [N/8, K/32], nibble r % 8 = row r); w = (q - z) * scale, rounded to BF16. Read here so
//    the host forward is the CPU reference of the GPU path over the same pack.
// The forward uses the trained BF16 values and F32 arithmetic in both cases (the M1 quality reference path);
// the INT4 serving recipe (dynamic per-token INT8 activations, INT4 group-32 global KV) is M2 work.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/arch/muse/config.hpp"

namespace xenithium::arch::muse {

// bf16 = the top 16 bits of f32 (bit moves only; valid for the finite values in a checkpoint).
inline float bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  __builtin_memcpy(&f, &u, sizeof f);
  return f;
}
inline uint32_t f32_bits(float f) {
  uint32_t u;
  __builtin_memcpy(&u, &f, sizeof u);
  return u;
}
inline float bits_f32(uint32_t u) {
  float f;
  __builtin_memcpy(&f, &u, sizeof f);
  return f;
}
// Round to nearest even, the conversion the INT4 spec's `.to(torch.bfloat16)` does.
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = f32_bits(f);
  if ((u & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>(u >> 16);  // inf / nan unchanged
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
inline float bf16_round(float f) { return bf16_to_f32(f32_to_bf16(f)); }
// The same round-to-nearest-even without the inf/nan branch (finite checkpoint values only); the hot matvec loop.
inline float bf16_round_fast(float f) {
  uint32_t u = f32_bits(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return bits_f32(u & 0xffff0000u);
}

// IEEE binary16 -> f32 (checkpoint scales/offsets are F16).
inline float f16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t u;
  if (exp == 0x1fu) {
    u = sign | 0x7f800000u | (mant << 13);
  } else if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ffu;
      u = sign | (exp << 23) | (mant << 13);
    }
  } else {
    u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  return bits_f32(u);
}

// One linear weight matrix [rows = out, cols = in].
struct Dense {
  enum class Kind : uint8_t { bf16, int4, w4g32 };
  int rows = 0, cols = 0;
  Kind kind = Kind::bf16;
  std::vector<uint16_t> bits;    // bf16: [rows * cols]
  std::vector<uint8_t> packed;   // int4: [rows, cols / 2], low nibble = even column
  std::vector<uint16_t> scale;   // int4: [rows, cols / 256] F16
  std::vector<uint16_t> offset;  // int4: [rows, cols / 256] F16
  std::vector<uint32_t> codes;   // w4g32: [rows, cols / 8], code i of a word at bits 4i; its scale is [rows, cols / 32]
  std::vector<uint32_t> zero;    // w4g32: [rows / 8, cols / 32], nibble r % 8 = row r
  size_t bytes() const;
  // Row r as the checkpoint's F32 values; int4 dequant: bf16((q + offset) * scale), w4g32: bf16((q - z) * scale).
  void row_f32(int r, float *out) const;
};

struct LayerW {
  Dense q, k, v, o, gate;            // self_attn.{q,k,v,o,gate}_proj
  Dense mlp_gate, mlp_up, mlp_down;  // mlp.{gate,up,down}_proj
  // CenteredRMSNorm gains with the checkpoint's +1 already applied (1 + weight), F32.
  std::vector<float> input_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm;
};

struct Weights {
  Dense embed, head;
  std::vector<float> final_norm;  // the final RMSNorm gain as stored (not centered)
  std::vector<LayerW> layers;
  std::string format;  // "int4" or "bf16"
  size_t bytes = 0;    // resident weight bytes
  int64_t parameters = 0;
};

// Reads the language-model tensors; throws std::runtime_error naming the offending tensor on a missing or
// malformed one. The vision tower, the DFlash-2 drafter and the INT4 vision encoder are not read.
Weights load_weights(const std::string &model_dir, const Config &cfg);
// Checks every M1 tensor (names, shapes, dtypes) without reading the payloads.
std::vector<std::string> validate(const std::string &model_dir, const Config &cfg);

}  // namespace xenithium::arch::muse
