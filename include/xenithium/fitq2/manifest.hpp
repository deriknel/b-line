// Xenithium · experimental FITQ 2.0 manifest reader (fitq_manifest.json).
//
// FITQ 2.0 stores quantized weights in standard Hugging Face safetensors shards plus a
// compact canonical manifest. This class parses and validates the manifest; tensor bytes
// are read through model::Checkpoint.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::fitq2 {

struct TensorRecord {
  std::string name;
  std::string kind;
  std::string code;
  std::string role;
  std::string dtype;
  std::string sign_in;
  std::string tile_order;
  std::vector<int64_t> shape;
  int layer = -1;
  int shard = -1;
  double unit = 0.0;
  int rot_in = 1, rot_out = 1;
  int n = 0, block = 0;
  std::map<std::string, std::string> parts;  // part name -> safetensors tensor name
  std::map<std::string, std::string> extra;
};

struct Manifest {
  std::string dir;
  std::string path;
  std::string snapshot;
  int a8_block_size = 128;
  std::map<std::string, std::string> names;  // embedding, experts, head, layers
  std::vector<std::string> required_features;
  std::map<std::string, TensorRecord> tensors;

  static Manifest open(const std::string &dir);
  const TensorRecord *find(std::string_view name) const;
  const TensorRecord &at(std::string_view name) const;
};

}  // namespace xenithium::fitq2
