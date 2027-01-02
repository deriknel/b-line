// Xenithium · experimental FITQ 2.0 host decoder.
//
// decode_matrix_rotated / decode_rows are the float reference (rotated basis).
// decode_matrix_i8 is the same matrix in the signed-int8 form kernels::gemm_int8_m4
// already multiplies, packed by pack_matrix_vnni into that kernel's VNNI blocks.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "xenithium/fitq2/manifest.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::fitq2 {

enum class Family : uint8_t { V16_LIN, V16_TERN, U4_V8, Q2, Q3, Q4 };

struct CodeInfo {
  std::string_view name;
  int V = 0;
  int L = 0;
  int kS = 0;       // total bits per step
  int kS_c = 0;     // coarse bits per step (== kS for non-split)
  int f_bits = 0;   // 0 = non-split, else fine bits per value
  int W = 0;        // u32 words per 256-value tile
  int sc = 1;
  int delta = 0;
  int c256 = 0;
  Family family = Family::Q3;
  bool split() const { return f_bits != 0; }
  double centre() const { return static_cast<double>(c256) / 256.0; }
};

CodeInfo code_info(std::string_view name);

// Part bytes from the safetensors shard named by the manifest.
std::vector<uint8_t> read_part(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t,
                               std::string_view part);

std::vector<int8_t> decode_signs(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t);

// Decode a packed/plain8 matrix into the stored (rotated-basis) float32 weights [N,K].
std::vector<float> decode_matrix_rotated(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t);

// Decode int8row/packedrow tables [R,D] to float32.
std::vector<float> decode_rows(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t);

// Signed-int8 view of a packed or plain8 matrix, row-major [n, k].
//
// q is the decoded unsigned code (plain8: the stored u8). It always fits in a byte, so
//   w[r, c] = q[r, c] - 128
// is an int8, and the float reference reconstructs exactly as
//   w_f[r, c] = scale[r] * (w[r, c] - (centre - 128))
// with scale[r] = unit * s_row[r]. That is the same real value as
// decode_matrix_rotated's (q - centre) * unit * s_row; the two float
// expressions differ only by multiply association (under 1e-6 relative
// on the vectors_v2 fixtures). plain8 uses unit = 1 and centre = 128, so the
// bias term is zero and this is (u8 - 128) * s_row, matching decode_matrix_rotated.
// Packed codes use code_info(code).centre() and the manifest unit. out_signs are not
// applied here; the float decoder does not apply them either.
//
// kernels::gemm_int8_m4 computes C[m, n] = A[m, k] * W^T in int32 over this w
// (after pack_matrix_vnni). The matching epilogue, for an int8 activation in the
// same rotated basis, is
//   y[r, c] = scale[c] * (C[r, c] - (centre - 128) * sum_k A[r, k])
// which equals sum_k float(A[r, k]) * w_f[c, k]. A8 block quant and the input
// Hadamard stay with the caller: this only removes the weight decode from that GEMM.
struct Int8Matrix {
  int64_t n = 0;
  int64_t k = 0;
  double centre = 128.0;          // plain8: 128, packed: c256/256
  std::vector<int8_t> w;          // [n, k] row-major, q - 128
  std::vector<float> scale;       // [n] unit * s_row (plain8: s_row)
  bool dp_ready() const { return n > 0 && k > 0 && (n % 16) == 0 && (k % 32) == 0; }
};

Int8Matrix decode_matrix_i8(const Manifest &m, const model::Checkpoint &ck, const TensorRecord &t);

// VNNI blocks of 512 bytes, [k/32][n/16][512]: the B operand of gemm_int8_m4
// (kernels::pack_weights_vnni). Requires dp_ready(); throws otherwise.
std::vector<int8_t> pack_matrix_vnni(const Int8Matrix &mat);

// Host stand-in for gemm_int8_m4 + the epilogue above. A is row-major int8 [m, k].
// y is row-major float [m, n].
void gemm_i8_epilogue(const int8_t *a, int m, const Int8Matrix &mat, float *y);

}  // namespace xenithium::fitq2
