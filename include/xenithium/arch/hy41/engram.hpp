// B-Line · Hy4.1-flash zero-VRAM HY41ENG1 Engram store (bit-exact FP8-E4M3 & INT8, RAM mmap + async NVMe pread).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xenithium::arch::hy41 {

enum class EngramBackend { mmap, pread };

// Bit-exact IEEE-like FP8 E4M3FN (PyTorch torch.float8_e4m3fn) byte -> float32 LUT (0.000000 max error).
float fp8_e4m3fn_to_f32(uint8_t b);
uint16_t f32_to_bf16_rne(float f);
float bf16_to_f32(uint16_t h);

// Decode a single HY41ENG1 row into 96 bf16 values:
//   mode == 1 (100 B): 96 B fp8_e4m3fn + 4 B LE f32 scale (bit-exact match to upstream `_fp8_round_trip`)
//   mode == 2 (100 B): 96 B int8 + 4 B LE f32 scale
//   mode == 3 ( 54 B): NF4_G32 = 48 B packed nibbles (lo=even, hi=odd) + 3x2 B LE bf16 scales (3 groups of 32)
void decode_engram_row_bf16(const uint8_t *row, uint32_t mode, uint16_t out96_bf16[96]);
void encode_engram_row_nf4_g32(const uint16_t in96_bf16[96], uint8_t out54[54]);

class EngramLayerReader {
 public:
  EngramLayerReader() = default;
  ~EngramLayerReader();

  EngramLayerReader(const EngramLayerReader &) = delete;
  EngramLayerReader &operator=(const EngramLayerReader &) = delete;
  EngramLayerReader(EngramLayerReader &&other) noexcept;
  EngramLayerReader &operator=(EngramLayerReader &&other) noexcept;

  void open(const std::string &bin_path, const std::string &lut_path, int layer_idx_expected,
            const std::vector<int64_t> &head_vocab_sizes, const std::vector<int64_t> &head_offsets,
            const std::vector<int64_t> &hash_multipliers, int pad_id, EngramBackend backend);
  void close();

  bool is_open() const { return fd_ >= 0; }
  int layer_idx() const { return layer_idx_; }
  uint32_t mode() const { return mode_; }  // 1 = fp8_e4m3 (100B), 2 = int8 (100B), 3 = nf4_g32 (54B)
  int row_bytes() const { return row_bytes_; }
  uint64_t n_rows() const { return n_rows_; }
  int head_dim() const { return head_dim_; }
  int num_heads() const { return static_cast<int>(head_vocab_sizes_.size()); }
  EngramBackend backend() const { return backend_; }

  // Compute exact 16 global flat row indices for one token given [tok_t, tok_tm1, tok_tm2].
  void hash_token(int32_t tok_t, int32_t tok_tm1, int32_t tok_tm2, int64_t out_flat_idx[16]) const;

  // Read & decode `n_indices` rows (each 96 bf16) into `out_bf16` ([n_indices * 96]).
  // Dispatches across a persistent worker pool (pread: n_indices >= 4, mmap: n_indices >= 32).
  void lookup_rows_bf16(const int64_t *flat_indices, int n_indices, uint16_t *out_bf16) const;
  void lookup_row_range_bf16(const int64_t *flat_indices, int i0, int i1, uint16_t *out_bf16) const;
  bool is_mlocked() const { return mlocked_; }

 private:
  int fd_ = -1;
  void *mm_ = nullptr;
  size_t mm_len_ = 0;
  bool mlocked_ = false;
  int layer_idx_ = -1;
  uint32_t mode_ = 1;
  uint64_t n_rows_ = 0;
  int head_dim_ = 96;
  int row_bytes_ = 100;
  int pad_id_ = 120002;
  EngramBackend backend_ = EngramBackend::mmap;

  std::vector<int32_t> lut_;
  std::vector<int64_t> head_vocab_sizes_;
  std::vector<int64_t> head_offsets_;
  std::vector<int64_t> hash_multipliers_;
};

class EngramStore {
 public:
  EngramStore();
  ~EngramStore();
  EngramStore(const EngramStore &) = delete;
  EngramStore &operator=(const EngramStore &) = delete;
  EngramStore(EngramStore &&) noexcept;
  EngramStore &operator=(EngramStore &&) noexcept;

  void open(const std::string &engram_dir, EngramBackend backend = EngramBackend::mmap);
  bool is_open() const { return !layers_.empty(); }
  EngramBackend backend() const { return backend_; }
  const std::string &dir() const { return dir_; }

  // slot in 0..3 corresponding to 0-based layers {1, 11, 21, 31}
  const EngramLayerReader &layer(int slot) const { return layers_.at(static_cast<size_t>(slot)); }

  // Lookup all `rows` tokens for `slot` (0..3):
  //   tok_t[r], tok_tm1[r], tok_tm2[r] -> out_bf16 [rows * 16 * 96] (1536 bf16 per token).
  void lookup_batch_bf16(int slot, int rows, const int32_t *tok_t, const int32_t *tok_tm1, const int32_t *tok_tm2,
                         uint16_t *out_bf16) const;

  // Parallel multi-slot lookup across slots [slot_begin, slot_end) in ONE persistent-pool wave!
  // out_ptrs[s] must point to [rows * 16 * 96] uint16_t for every s in [slot_begin, slot_end).
  void lookup_slots_bf16(int slot_begin, int slot_end, int rows, const int32_t *tok_t, const int32_t *tok_tm1,
                         const int32_t *tok_tm2, uint16_t *const out_ptrs[4]) const;

  // Persistent background async prefetch (0 per-step thread spawns): overlaps Engram reads behind GPU layers!
  // Safe to call repeatedly: always pair with wait_async() before reading out_ptrs or reusing buffers.
  void start_async_slots(int slot_begin, int slot_end, int rows, const int32_t *tok_t, const int32_t *tok_tm1,
                         const int32_t *tok_tm2, uint16_t *const out_ptrs[4]);
  void wait_async();

  // Resolve Engram directory cleanly (explicit --engram-tables or sibling ../Engram-FP8 / ../engram-fp8).
  static std::string resolve_dir(const std::string &model_dir, const std::string &explicit_dir);

 private:
  struct AsyncState;
  std::string dir_;
  EngramBackend backend_ = EngramBackend::mmap;
  std::vector<EngramLayerReader> layers_;
  std::unique_ptr<AsyncState> async_;
};

}  // namespace xenithium::arch::hy41
