// Xenithium · arch module "qwen38": Qwen3.8-Flash-Next (HF model_type qwen4_exp) and Qwen4-35B-A3B (HF model_type
// qwen4_moe, the same graph at smaller sizes; transformers' Qwen4Moe classes are pass-throughs of Qwen4Exp's).
//
// The typed configuration, read from config.json and checked for the invariants the
// engine relies on. Semantics follow the model's own configuration and checkpoint.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/model/arch.hpp"

namespace xenithium::arch::qwen38 {

// The checkpoint family behind the one arch module: the graph is the same, the chat format and the KV numerics the
// model was trained with differ (qwen4_moe: Qwen4 chat template, QAT NVFP4 K / V on the QSA layers).
enum class Family : uint8_t { qwen4_exp, qwen4_moe };
const char *family_name(Family f);
// model_type / architectures -> family; false when neither names one this module serves.
bool family_of(const model::ModelConfig &mc, Family *out);

// The routed experts' format on disk, from quantization_config (the format version: xenithium_expert_format):
//   w4g128  int4, group 128, symmetric, fp16 group scales: E.{gate,up,down}_proj.{qweight I32, qzeros I32, scales F16}
//           (packing auto_round:auto_gptq; no xenithium_expert_format key, or "w4g128")
//   w8r1    int8 per output row, symmetric, fp32 row scale: E.{gate,up,down}_proj.{weight I8 [n][k], weight_scale F32 [n]}
//           (bits 8, group_size -1, packing xenithium:w8-row, xenithium_expert_format "w8r1"; xenithium-bake rtn --bits 8)
// A format this build does not know (a newer bake's) is refused by Config::parse. Older builds refuse w8r1 (they stop at
// its group_size -1).
enum class ExpertFormat : uint8_t { w4g128, w8r1 };
const char *expert_format_name(ExpertFormat f);  // "w4g128" | "w8r1"

struct Config {
  Family family = Family::qwen4_exp;
  // trunk
  int hidden = 0;
  int layers = 0;
  int64_t vocab = 0;
  int64_t max_positions = 0;
  double rms_eps = 0;
  bool tie_embeddings = false;
  std::vector<bool> full_attention;  // per layer: true = QSA (softmax), false = GDN (linear)
  int full_interval = 0;

  // full attention (QSA): gated GQA + a block indexer
  int q_heads = 0, kv_heads = 0, head_dim = 0;
  double partial_rotary = 0;  // fraction of head_dim that is rotated
  double rope_theta = 0;
  std::vector<int> mrope_section;  // rope_parameters.mrope_section (t, h, w frequencies), empty when absent
  std::string output_gate;    // "sigmoid"
  int idx_heads = 0, idx_kv_heads = 0, idx_head_dim = 0;
  int idx_compress = 0;       // tokens per compressed key block
  int idx_budget = 0;         // tokens attended per query (selected blocks x compress)

  // linear attention (Gated DeltaNet)
  int lin_k_heads = 0, lin_v_heads = 0, lin_k_dim = 0, lin_v_dim = 0, conv_kernel = 0;

  // MoE
  int experts = 0, topk = 0, moe_inter = 0, shared_inter = 0;
  // Opt-in test-time top-k (XEN_MOE_TOPK / XEN_MOE_TOPK_NORM; kernels/moe/moe_topk_norm.hpp). parse() leaves topk = the
  // checkpoint's num_experts_per_tok (= topk_train) and norm_k 0; apply_moe_topk() sets topk to the override and norm_k to
  // k_train for token_alpha. Every size in the engine reads topk, so the override reaches routing, gather, combine,
  // prefill and the verify paths through this one field.
  int topk_train = 0, norm_k = 0;
  // r: 0 = unset; norm: 0 none, 1 token_alpha. Throws std::invalid_argument with the reason when the setting is refused.
  void apply_moe_topk(int r, int norm);

  // hyper-connections
  int hc = 0, hc_lowrank = 0;

  // per-layer n-gram embedding (PLE)
  std::vector<int> ple_layer_ids;  // as written in config.json
  int ple_layer = -1;              // the decoder layer that holds the block (from the checkpoint)
  int ngram = 0, heads_per_ngram = 0, ple_dim = 0, ple_conv_kernel = 0, ple_split_parts = 0;
  int64_t ngram_vocab_base = 0;
  int64_t ple_seed = 0;            // config `seed` (hash multipliers); 1234 when absent
  int64_t ple_divisor = 0;         // make_ngram_vocab_size_divisible_by (table rows padded to it)

  // speculative drafter
  int mtp_layers = 0;

  // quantisation of the routed experts (w_group -1 = per output row)
  ExpertFormat wfmt = ExpertFormat::w4g128;
  int w_bits = 0, w_group = 0;
  bool w_sym = false;
  std::string w_packing;
  bool w_unquantized = false;
  // quantization_config.act_bits: 8 = the experts were tuned for int8 activations (the AutoRound W4A8
  // bake); 16 (absent) = bf16 activations (the GPTQ / AutoRound W4A16 export). Picks the decode MoE numerics by default.
  int act_bits = 16;
  bool w_rotate = false;  // quantization_config.xenithium_rotation == "hadamard-x128-h64" // no quantization_config: a BF16 source (fused BF16 experts), the bake's input
  int hadamard_block = 0; // bline-quant V3 block-Hadamard pre-rotated weights (0 = off, 128 or 256)

  int64_t bos = -1;
  std::vector<int64_t> eos;

  int full_layers() const;
  int ple_heads() const { return (ngram - 1) * heads_per_ngram; }
  int ple_head_dim() const { return ple_heads() > 0 ? ple_dim / ple_heads() : 0; }
  int lin_qkv() const { return 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim; }

  // Throws std::runtime_error naming the key or the broken invariant.
  static Config parse(const model::ModelConfig &cfg);
};

// Tensor-name prefix of the language model in this checkpoint family.
inline constexpr const char *kPrefix = "model.language_model.";

model::ArchEntry entry();

}  // namespace xenithium::arch::qwen38
