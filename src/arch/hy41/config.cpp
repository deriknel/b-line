#include "xenithium/arch/hy41/config.hpp"
#include "xenithium/kernels/hadamard.hpp"

#include <algorithm>
#include <stdexcept>

namespace xenithium::arch::hy41 {

namespace {

int int_or(const json::Value &o, const char *k, int def) {
  if (const json::Value *v = o.get(k); v && v->is_number()) return static_cast<int>(v->num);
  return def;
}

float flt_or(const json::Value &o, const char *k, float def) {
  if (const json::Value *v = o.get(k); v && v->is_number()) return static_cast<float>(v->num);
  return def;
}

bool bool_or(const json::Value &o, const char *k, bool def) {
  if (const json::Value *v = o.get(k); v && v->is_bool()) return v->b;
  return def;
}

std::vector<int> int_arr_or(const json::Value &o, const char *k, std::vector<int> def) {
  if (const json::Value *a = o.get_array(k)) {
    std::vector<int> out;
    out.reserve(a->arr.size());
    for (const auto &v : a->arr) {
      if (v.is_number()) out.push_back(static_cast<int>(v.num));
    }
    if (!out.empty()) return out;
  }
  return def;
}

}  // namespace

bool Config::matches(const model::ModelConfig &mc) {
  const std::string mt = mc.model_type();
  if (mt == "hy_v4_flash" || mt == "hy41_flash" || mt == "hy41") return true;
  if (const json::Value *tc = mc.root().get_object("text_config")) {
    if (const std::string *tmt = tc->get_string("model_type")) {
      if (*tmt == "hy_v4_flash" || *tmt == "hy41_flash") return true;
    }
  }
  for (const auto &a : mc.architectures()) {
    if (a == "HYV4FlashForConditionalGeneration" || a == "HYV4FlashForCausalLM") return true;
  }
  return false;
}

Config Config::parse(const model::ModelConfig &mc) {
  Config c;
  const json::Value &r = mc.root();
  const json::Value &t = mc.text();

  c.hidden = int_or(t, "hidden_size", c.hidden);
  c.layers = int_or(t, "num_hidden_layers", c.layers);
  c.vocab = int_or(t, "vocab_size", c.vocab);
  c.dense_intermediate = int_or(t, "intermediate_size", c.dense_intermediate);
  c.first_k_dense_replace = int_or(t, "first_k_dense_replace", c.first_k_dense_replace);

  c.n_routed_experts = int_or(t, "n_routed_experts", int_or(t, "num_local_experts", c.n_routed_experts));
  c.n_shared_experts = int_or(t, "n_shared_experts", c.n_shared_experts);
  c.topk = int_or(t, "num_experts_per_tok", c.topk);
  c.moe_hidden = int_or(t, "routed_expert_hidden_size", int_or(t, "moe_hidden_size", c.moe_hidden));
  c.moe_intermediate = int_or(t, "moe_intermediate_size", c.moe_intermediate);
  c.routed_scaling_factor = flt_or(t, "routed_scaling_factor", c.routed_scaling_factor);
  c.swiglu_limit = flt_or(t, "swiglu_limit", c.swiglu_limit);
  c.norm_topk_prob = bool_or(t, "norm_topk_prob", c.norm_topk_prob);

  c.dsa_heads = int_or(t, "num_attention_heads", c.dsa_heads);
  c.swa_heads = int_or(t, "swa_num_attention_heads", c.swa_heads);
  c.q_lora_rank = int_or(t, "q_lora_rank", c.q_lora_rank);
  c.kv_lora_rank = int_or(t, "kv_lora_rank", c.kv_lora_rank);
  c.qk_nope_head_dim = int_or(t, "qk_nope_head_dim", c.qk_nope_head_dim);
  c.qk_rope_head_dim = int_or(t, "qk_rope_head_dim", c.qk_rope_head_dim);
  c.v_head_dim = int_or(t, "v_head_dim", c.v_head_dim);
  c.sliding_window = int_or(t, "sliding_window", c.sliding_window);

  if (const json::Value *rp = t.get_object("rope_parameters")) {
    if (const json::Value *ds = rp->get_object("deepseek_sparse_attention")) {
      c.dsa_rope_theta = flt_or(*ds, "rope_theta", c.dsa_rope_theta);
    }
    if (const json::Value *sw = rp->get_object("sliding_attention")) {
      c.swa_rope_theta = flt_or(*sw, "rope_theta", c.swa_rope_theta);
    }
  }

  c.index_n_heads = int_or(t, "index_n_heads", int_or(t, "compressed_indexer_num_attention_heads", c.index_n_heads));
  c.index_head_dim = int_or(t, "index_head_dim", int_or(t, "compressed_indexer_head_dim", c.index_head_dim));
  c.index_topk = int_or(t, "index_topk", int_or(t, "compressed_indexer_candidate_topk", c.index_topk));
  c.index_compress_ratio = int_or(t, "compressed_indexer_compress_ratio", c.index_compress_ratio);
  c.index_group_topk = int_or(t, "compressed_indexer_group_topk", c.index_group_topk);

  c.hc_mult = int_or(t, "hc_mult", c.hc_mult);
  c.hc_magnitude = flt_or(t, "hc_magnitude", c.hc_magnitude);
  c.hc_eps = flt_or(t, "hc_eps", c.hc_eps);
  c.rms_eps = flt_or(t, "rms_norm_eps", c.rms_eps);

  // config.json stores 1-based engram_layer_ids ([2, 12, 22, 32]) -> 0-based ([1, 11, 21, 31])
  if (const json::Value *ea = t.get_array("engram_layer_ids")) {
    c.engram_layers_0based.clear();
    for (const auto &v : ea->arr) {
      if (v.is_number()) c.engram_layers_0based.push_back(static_cast<int>(v.num) - 1);
    }
  }
  c.engram_max_ngram = int_or(t, "engram_max_ngram_size", c.engram_max_ngram);
  c.engram_n_head_per_ngram = int_or(t, "engram_n_head_per_ngram", c.engram_n_head_per_ngram);
  c.engram_embed_per_ngram = int_or(t, "engram_n_embed_per_ngram", c.engram_embed_per_ngram);
  if (c.engram_n_head_per_ngram > 0) {
    c.engram_head_dim = c.engram_embed_per_ngram / c.engram_n_head_per_ngram;
  }
  c.engram_pad_id = int_or(t, "engram_pad_id", c.engram_pad_id);
  c.engram_seed = int_or(t, "engram_seed", c.engram_seed);

  c.max_position_embeddings = int_or(t, "max_position_embeddings", c.max_position_embeddings);
  c.bos_token_id = int_or(t, "bos_token_id", int_or(r, "bos_token_id", c.bos_token_id));
  c.eos_token_id = int_or(t, "eos_token_id", int_or(r, "eos_token_id", c.eos_token_id));
  c.pad_token_id = int_or(t, "pad_token_id", int_or(r, "pad_token_id", c.pad_token_id));
  c.image_token_id = int_or(r, "image_token_id", c.image_token_id);

  c.dfly_num_layers = int_or(r, "dfly_num_hidden_layers", c.dfly_num_layers);
  c.dfly_block_size = int_or(r, "dfly_block_size", c.dfly_block_size);
  c.dfly_target_kv_layers = int_arr_or(r, "dfly_target_kv_layers", c.dfly_target_kv_layers);

  c.hadamard_block = kernels::parse_hadamard_block_json(r, "hy41");
  if (c.hadamard_block == 0 && &t != &r) {
    c.hadamard_block = kernels::parse_hadamard_block_json(t, "hy41");
  }
  if (c.hadamard_block > 0) {
    kernels::validate_hadamard_block(c.hadamard_block, c.moe_hidden, "hy41 moe_hidden");
    kernels::validate_hadamard_block(c.hadamard_block, c.moe_intermediate, "hy41 moe_intermediate");
  }

  if (const json::Value *vc = r.get_object("vision_config")) {
    c.vision_layers = int_or(*vc, "num_hidden_layers", c.vision_layers);
    c.vision_hidden = int_or(*vc, "hidden_size", c.vision_hidden);
    c.vision_patch_size = int_or(*vc, "patch_size", c.vision_patch_size);
  }

  // Parse layer_types (sliding_attention vs deepseek_sparse_attention)
  c.is_swa.assign(static_cast<size_t>(c.layers), false);
  if (const json::Value *lt = t.get_array("layer_types"); lt && static_cast<int>(lt->arr.size()) == c.layers) {
    for (int i = 0; i < c.layers; ++i) {
      if (lt->arr[static_cast<size_t>(i)].is_string() &&
          lt->arr[static_cast<size_t>(i)].str == "sliding_attention") {
        c.is_swa[static_cast<size_t>(i)] = true;
      }
    }
  } else if (const json::Value *sp = t.get_array("swa_pattern"); sp && static_cast<int>(sp->arr.size()) == c.layers) {
    for (int i = 0; i < c.layers; ++i) {
      c.is_swa[static_cast<size_t>(i)] = (sp->arr[static_cast<size_t>(i)].is_number() &&
                                          sp->arr[static_cast<size_t>(i)].num != 0.0);
    }
  } else {
    // Default Hy4.1 pattern: L0, L1 DSA then 10x (3 SWA + 1 DSA)
    for (int i = 0; i < c.layers; ++i) {
      c.is_swa[static_cast<size_t>(i)] = (i >= 2 && ((i - 1) % 4 != 0));
    }
  }

  // Parse mlp_layer_types (dense vs sparse)
  c.is_sparse.assign(static_cast<size_t>(c.layers), true);
  if (const json::Value *mt = t.get_array("mlp_layer_types"); mt && static_cast<int>(mt->arr.size()) == c.layers) {
    for (int i = 0; i < c.layers; ++i) {
      c.is_sparse[static_cast<size_t>(i)] =
          (mt->arr[static_cast<size_t>(i)].is_string() && mt->arr[static_cast<size_t>(i)].str == "sparse");
    }
  } else {
    for (int i = 0; i < std::min(c.first_k_dense_replace, c.layers); ++i) {
      c.is_sparse[static_cast<size_t>(i)] = false;
    }
  }

  if (c.hidden <= 0 || c.layers <= 0 || c.vocab <= 0 || c.hc_mult != 4) {
    throw std::runtime_error("hy41: invalid config dimensions (expected hidden>0, layers>0, vocab>0, hc_mult==4)");
  }
  if (c.moe_hidden % c.moe_int4_group != 0 || c.moe_intermediate % c.moe_int4_group != 0) {
    throw std::runtime_error("hy41: moe_hidden & moe_intermediate must be multiples of 128");
  }
  return c;
}

int Config::n_dsa_layers() const {
  int n = 0;
  for (bool s : is_swa)
    if (!s) ++n;
  return n;
}

int Config::n_swa_layers() const {
  int n = 0;
  for (bool s : is_swa)
    if (s) ++n;
  return n;
}

int Config::engram_slot(int lid) const {
  for (size_t i = 0; i < engram_layers_0based.size(); ++i) {
    if (engram_layers_0based[i] == lid) return static_cast<int>(i);
  }
  return -1;
}

int Config::dsa_slot(int lid) const {
  if (!is_dsa_layer(lid)) return -1;
  int s = 0;
  for (int i = 0; i < lid; ++i)
    if (!is_swa[static_cast<size_t>(i)]) ++s;
  return s;
}

int Config::swa_slot(int lid) const {
  if (!is_swa_layer(lid)) return -1;
  int s = 0;
  for (int i = 0; i < lid; ++i)
    if (is_swa[static_cast<size_t>(i)]) ++s;
  return s;
}

ShardRange Config::split_range(int total, int rank, int tp) {
  if (tp <= 0 || rank < 0 || rank >= tp || total < 0) {
    throw std::invalid_argument("hy41::Config::split_range: invalid total/rank/tp");
  }
  const int base = total / tp;
  const int rem = total % tp;
  const int count = base + (rank < rem ? 1 : 0);
  const int begin = rank * base + std::min(rank, rem);
  return ShardRange{begin, count};
}

}  // namespace xenithium::arch::hy41
