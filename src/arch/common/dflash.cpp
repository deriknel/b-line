// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/rt/graph_policy.hpp"
#include "xenithium/arch/common/dense_hint.hpp"
#include "xenithium/util/wsl.hpp"
#include <array>
#include <cstdlib>
#include <string_view>
#include "xenithium/arch/common/drafter_archs.hpp"
#include "xenithium/arch/common/dspine_head.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/drafter/dspine.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/gemm/mlp.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/kernels/residual/muse_pair_norm.hpp"
#include "xenithium/kernels/residual/rmsnorm.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"

namespace xenithium::arch {

namespace k = kernels;
using model::ModelConfig;

namespace {

int as_int(int64_t v, const char *what) {
  if (v < 0 || v > 1 << 30) throw std::runtime_error(std::string("dflash config.json: ") + what + " out of range");
  return static_cast<int>(v);
}
void need(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error("dflash config.json: " + what);
}

// pinned host words (DFlash::host_): block ids, records, anchors, drafts
// Four cards: a pass's sums of this many rows and more go as an owner sum + a share by copies (DFlash::submit).
// Served (qwen38 TP4, measured): the update gap -0.35 ms at 12 streams and -0.38 at 16 (32-64 rows a sum); from 24
// rows instead (6 / 7 streams) -0.1 / 0.0 ms, inside the spread, so 32.
constexpr int kOwnerSumRows = 32;
static_assert(util::kHostSmallMailDFlashMinRows == kOwnerSumRows, "small-mail DFlash threshold matches peer");
constexpr int kIdsOff = 0, kRecOff = k::kMaxRows, kAnchorOff = kRecOff + k::kMaxSegs * k::kSegRec, kDraftOff = kAnchorOff + k::kMaxSegs;
constexpr int kPfRecOff = kDraftOff + k::kMaxSegs * k::kMaxRows;
constexpr int kKeysOff = (kPfRecOff + k::kSegRec + 1) / 2 * 2;  // the block rows' top-16 keys (uint64, 8-byte aligned)
// the segments' draft-noise records (k::DraftNoiseRec, 8 words each, 8-byte aligned)
constexpr int kNoiseOff = kKeysOff + 2 * k::kMaxRows * k::kDfTopK;
constexpr int kNoiseWords = static_cast<int>(sizeof(k::DraftNoiseRec) / 4);
constexpr int kHostWords = kNoiseOff + k::kMaxSegs * kNoiseWords;

}  // namespace

bool DFlashConfig::is_dflash(const std::string &dir) {
  try {
    const auto mc = ModelConfig::load(dir);
    for (const auto &a : mc.architectures())
      if (is_block_drafter_arch(a)) return true;
  } catch (const std::exception &) {
  }
  return false;
}

DFlashConfig DFlashConfig::load(const std::string &dir, int max_block) {
  const auto mc = ModelConfig::load(dir);
  bool arch = false, ds = false;
  for (const auto &a : mc.architectures()) arch |= a == kDFlash2Arch, ds |= is_dspine_arch(a);
  need(arch || ds, "architectures names none of " + block_drafter_arch_names() + " (" + dir + ")");
  const json::Value &t = mc.root();
  DFlashConfig c;
  c.kind = ds && !arch ? Kind::dspine : Kind::dflash2;
  c.hidden = as_int(ModelConfig::need_int(t, "hidden_size"), "hidden_size");
  c.layers = as_int(ModelConfig::need_int(t, "num_hidden_layers"), "num_hidden_layers");
  c.q_heads = as_int(ModelConfig::need_int(t, "num_attention_heads"), "num_attention_heads");
  c.kv_heads = as_int(ModelConfig::need_int(t, "num_key_value_heads"), "num_key_value_heads");
  c.head_dim = as_int(ModelConfig::need_int(t, "head_dim"), "head_dim");
  c.inter = as_int(ModelConfig::need_int(t, "intermediate_size"), "intermediate_size");
  c.vocab = ModelConfig::need_int(t, "vocab_size");
  c.max_positions = ModelConfig::need_int(t, "max_position_embeddings");
  c.eps = ModelConfig::need_num(t, "rms_norm_eps");
  c.window = as_int(ModelConfig::need_int(t, "sliding_window"), "sliding_window");
  // the target's layer count; null / absent (RadixArk's Qwen4-35B-A3B DFlash 2 config) = not stated: the target_layer_ids
  // bounds check against the target then stands alone (0 here)
  c.target_layers_total = as_int(ModelConfig::int_or(t, "num_target_layers", 0), "num_target_layers");
  c.causal = ModelConfig::need_bool(t, "is_causal");
  const json::Value &rope = ModelConfig::need(t, "rope_parameters");
  c.theta = ModelConfig::need_num(rope, "rope_theta");
  need(ModelConfig::str_or(rope, "rope_type", "default") == "default", "rope_type other than default is not implemented");
  need(ModelConfig::num_or(t, "partial_rotary_factor", 1.0) == 1.0 && ModelConfig::num_or(rope, "partial_rotary_factor", 1.0) == 1.0, "partial rotary is not implemented");
  // the kernels rotate the halves (dims i and i + 64): NeoX style; FoPE is another rotation
  for (const char *key : {"rope_is_neox_style", "is_neox_style"})
    if (const json::Value *s = t.get(key)) need(!s->is_bool() || s->b, std::string(key) + " false (interleaved rotary) is not implemented");
  if (const json::Value *s = rope.get("use_fope")) need(!(s->is_bool() && s->b), "rope_parameters.use_fope true is not implemented");
  if (const json::Value *b = t.get("attention_bias")) need(!(b->is_bool() && b->b), "attention_bias true is not implemented");
  need(ModelConfig::str_or(t, "hidden_act", "silu") == "silu", "hidden_act other than silu");
  for (const auto &s : ModelConfig::need_strs(t, "layer_types")) need(s == "sliding_attention", "layer type '" + s + "' (sliding_attention expected)");
  const json::Value &d = ModelConfig::need(t, "dflash_config");
  if (c.kind == Kind::dspine) {  // DSpine's config contract
    c.block = as_int(ModelConfig::need_int(t, "block_size"), "block_size");
    const json::Value &b = ModelConfig::need(d, "selected_prefix_code_bridge");
    need(ModelConfig::need_int(b, "code_size") == k::kDsCode && ModelConfig::need_int(b, "rank") == k::kDsRank, "selected_prefix_code_bridge code_size 1024, rank 512 (kernel constants)");
    c.bridge_eps = ModelConfig::need_num(b, "eps");
    need(ModelConfig::need_bool(d, "draft_block_causal"), "draft_block_causal true");
    need(ModelConfig::str_or(d, "selected_prefix_decode_mode", "") == "serial", "selected_prefix_decode_mode serial");
    need(ModelConfig::str_or(d, "selected_prefix_feature_write_mode", "") == "independent", "selected_prefix_feature_write_mode independent");
    need(!ModelConfig::need_bool(d, "selected_prefix_terminal"), "selected_prefix_terminal false");
    const auto fl = ModelConfig::need_ints(d, "selected_prefix_feature_layers");
    need(static_cast<int>(fl.size()) == c.layers, "selected_prefix_feature_layers = every layer");
    for (size_t i = 0; i < fl.size(); ++i) need(fl[i] == static_cast<int64_t>(i) + 1, "selected_prefix_feature_layers = 1..layers");
    const json::Value &sp = ModelConfig::need(t, "code_bridge_second_pass");
    need(ModelConfig::str_or(sp, "mode", "") == "serial_table" && ModelConfig::need_int(sp, "first_exact") == c.layers - 1 && ModelConfig::need_int(sp, "head_topk") == k::kDfTopK,
         "code_bridge_second_pass: serial_table, first_exact = layers - 1, head_topk 16");
    need(c.causal, "is_causal true");
    c.sel_topk = k::kDfTopK;
  } else {
    c.block = as_int(ModelConfig::need_int(d, "block_size"), "block_size");
    c.conv_group = as_int(ModelConfig::need_int(d, "conv_group_size"), "conv_group_size");
    c.conv_taps = as_int(ModelConfig::need_int(d, "conv_kernel_size"), "conv_kernel_size");
    c.sel_rank = as_int(ModelConfig::need_int(d, "selector_rank"), "selector_rank");
    c.sel_topk = as_int(ModelConfig::need_int(d, "selector_top_k"), "selector_top_k");
    // is_causal: z-lab's DFlash 2 checkpoints (Qwen3.8 Flash-Next, the 27B) are false: every block row reads every block
    // row. RadixArk's Qwen4-35B-A3B DFlash 2 is true ("5 causal GQA layers"): block row j reads block rows 0..j, the
    // same mask DSpine's block uses (df_attn's causal flag; its GPU gate checks both against df_attn_ref)
    // the keys RadixArk's config adds, at their neutral values (anything else would change the arithmetic)
    if (const json::Value *s = d.get("attention_sink_bias")) need(!(s->is_bool() && s->b), "attention_sink_bias true is not implemented");
    if (const json::Value *s = t.get("attention_sink_bias")) need(!(s->is_bool() && s->b), "attention_sink_bias true is not implemented");
    if (const json::Value *s = t.get("use_gemma_norm")) need(!(s->is_bool() && s->b), "use_gemma_norm true is not implemented");
    if (const json::Value *s = d.get("attention_mode")) need(s->is_null() || (s->is_string() && s->str == "gqa"), "dflash_config.attention_mode other than gqa");
    if (const json::Value *s = d.get("projector_type")) need(s->is_null(), "dflash_config.projector_type is not implemented");
    if (const json::Value *s = d.get("attention_value_scale")) need(s->is_null() || (s->is_number() && s->num == 1.0), "dflash_config.attention_value_scale is not implemented");
    if (const json::Value *s = d.get("output_multiplier")) need(!s->is_number() || s->num == 1.0, "dflash_config.output_multiplier != 1 is not implemented");
    if (const json::Value *s = d.get("final_logit_softcapping")) need(s->is_null() || (s->is_number() && s->num <= 0), "dflash_config.final_logit_softcapping is not implemented");
    if (t.get("block_size") && !t.get("block_size")->is_null())
      need(ModelConfig::need_int(t, "block_size") == ModelConfig::need_int(d, "block_size"), "block_size and dflash_config.block_size differ");
    need(c.conv_taps == 2, "conv_kernel_size 2 (kernel constant)");
    need(c.sel_rank % 16 == 0, "selector_rank a multiple of 16");
    need(c.conv_group > 0 && c.hidden % c.conv_group == 0, "hidden a multiple of conv_group_size");
  }
  c.mask_id = ModelConfig::need_int(d, "mask_token_id");
  for (const int64_t v : ModelConfig::need_ints(d, "target_layer_ids")) c.target_layers.push_back(as_int(v, "target_layer_ids"));
  if (const json::Value *s = d.get("input_embedding_scale")) need(!s->is_number() || s->num == 1.0, "input_embedding_scale != 1 is not implemented");
  if (const json::Value *s = t.get("output_multiplier")) need(!s->is_number() || s->num == 1.0, "output_multiplier != 1 is not implemented");
  if (const json::Value *s = t.get("final_logit_softcapping")) need(s->is_null() || (s->is_number() && s->num <= 0), "final_logit_softcapping is not implemented");
  need(c.head_dim == k::kDfDim, "head_dim 128 (kernel constant)");
  // the kernels keep the best 16 of a row; a selector trained on more candidates scores those 16 the same way
  need(c.sel_topk >= k::kDfTopK, "selector_top_k >= 16 (the kernels keep 16)");
  if (const json::Value *s = d.get("tap_mode"); s && !s->is_null()) {
    need(s->is_string() && s->str == "readout", "dflash_config.tap_mode other than readout is not implemented");
    c.readout = true;
  }
  need(c.hidden % 128 == 0, "hidden a multiple of 128");
  need(c.q_heads % c.kv_heads == 0 && c.q_heads / c.kv_heads <= k::kDfMaxGroup, "q heads per kv head <= 8");
  // a pass drafts at most a verify's rows per sequence; DSpine's block is causal, so its first rows are exactly what the
  // trained block gives
  c.trained_block = c.block;
  // the 27B verifies <= 8 rows per sequence (qwen35 kGdnMaxRows); 16 with the 16-row trees (kGdnWideRows)
  c.block = std::min(c.block, max_block);
  need(c.block >= 2 && c.block <= k::kStepRows16, "block_size 2..16 (a verify segment's rows)");
  need(!c.target_layers.empty() && c.mask_id >= 0 && c.mask_id < c.vocab, "target_layer_ids / mask_token_id");
  need(c.window >= 2, "sliding_window");
  // GPTQ int4 Linears (dflash_dense_plan): the loader reads scale x (code - 8) per 128-k group, in order
  if (const json::Value *q = t.get("quantization_config"); q && !q->is_null()) {
    const std::string qm = ModelConfig::str_or(*q, "quant_method", "");
    const json::Value *sym = q->get("sym"), *act = q->get("desc_act");
    const bool gptq_ok = (qm == "gptq") &&
                         (ModelConfig::int_or(*q, "bits", -1) == 4) &&
                         (ModelConfig::int_or(*q, "group_size", -1) == k::kW4Group) &&
                         (sym && sym->is_bool() && sym->b) &&
                         (!act || !act->is_bool() || !act->b);
    if (!gptq_ok) {
      const std::string kind = qm.empty() ? "unknown" : qm;
      throw std::runtime_error(
          "dflash: unsupported pre-quantized drafter checkpoint (quant_method='" + kind +
          "'; only BF16/FP16 safetensors or symmetric GPTQ 4-bit group_size=128 without desc_act are supported). "
          "Pass a standard BF16 safetensors drafter (e.g. DBlaze-P8 / DBlaze-P7 or the BF16 assistant) "
          "with --drafter-int4 1 to quantize on load.");
    }
  }
  return c;
}

DFlash::DFlash(Fabric &fab, const std::string &dir, const std::string &target_dir, const DFlashTarget &tcfg, int64_t capacity, const DFlashOptions &opt)
    : fab_(fab), dir_(dir), cfg_(DFlashConfig::load(dir, opt.wide > 0 ? k::kStepRows16 : 8)), tgt_(tcfg), opt_(opt) {
  draft_graphs_off_ = rt::graph_policy::draft_graphs_disabled(std::getenv("XEN_DRAFT_GRAPHS"));
  const int C = static_cast<int>(fab.size());
  if (C != 1 && C != 2 && C != 4) throw std::runtime_error("dflash: runs on one card (TP1), two (TP2) or four (TP4)");
  if (opt.slots < 1 || opt.slots > k::kMaxSegs) throw std::invalid_argument("dflash: slots 1..64");
  // DFlash-2 coupled tree noise (df_tree / df_tree_noise) supports --drafter-tree-noise on.
  const char *vmap_env = std::getenv("XEN_DRAFT_VOCAB_MAP");
  const bool has_vmap = (vmap_env && vmap_env[0] != '\0');
  if ((!tcfg.gather && static_cast<int>(tcfg.embed.size()) != C) || (opt.vocab == 0 && !has_vmap && static_cast<int>(tcfg.lm.size()) != C))
    throw std::invalid_argument("dflash: the target's embedding table (or gather) and lm_head rows per card");
  if (cfg_.hidden != tcfg.hidden || cfg_.vocab != tcfg.vocab || (cfg_.target_layers_total > 0 && cfg_.target_layers_total != tcfg.layers))
    throw std::runtime_error("dflash: the drafter's hidden / vocabulary / target layers do not match the target");
  if (cfg_.readout && !tcfg.readouts) throw std::runtime_error("dflash: this target has no readout taps (dflash_config.tap_mode readout)");
  for (int l : cfg_.target_layers)
    if (l < 0 || (cfg_.readout ? l > tcfg.layers : l + 1 >= tcfg.layers)) throw std::runtime_error("dflash: a target layer id past the target's layers - 1");
  const int H = cfg_.hidden, L = cfg_.layers, D = k::kDfDim;
  if ((cfg_.q_heads % C) || (cfg_.kv_heads % C) || (cfg_.inter % C) || (static_cast<int64_t>(cfg_.target_layers.size()) * H) % (C * 128))
    throw std::runtime_error("dflash: heads / intermediate / features must split over the cards");
  cap_ = capacity;
  hq_ = cfg_.q_heads / C;
  hkv_ = cfg_.kv_heads / C;
  ipc_ = cfg_.inter / C;
  fcols_ = static_cast<int>(cfg_.target_layers.size()) * H / C;
  // The window + a block and a verify segment's rows (<= 16 each; capped at 2 x 64 = 128 tokens past the window so
  // 128-row step support adds zero extra per-slot ring VRAM while keeping >= window + kMaxRows slack).
  ring_ = (cfg_.window + 2 * k::kStepRows64 + 127) / 128 * 128;
  const model::Checkpoint ck = model::Checkpoint::open(dir);
  dense_ = std::make_unique<load::DenseStore>(fab);
  dense_->load(ck, dflash_dense_plan(ck, cfg_, opt.dense_bytes), opt.threads);
  if (has_vmap) {  // frequency-ranked draft vocabulary map (raw int32 sorted unique token IDs)
    std::FILE *mf = std::fopen(vmap_env, "rb");
    if (!mf) throw std::runtime_error(std::string("dflash: cannot open XEN_DRAFT_VOCAB_MAP: ") + vmap_env);
    std::fseek(mf, 0, SEEK_END);
    const long fsz = std::ftell(mf);
    std::fseek(mf, 0, SEEK_SET);
    if (fsz <= 0 || (fsz % 4) != 0) {
      std::fclose(mf);
      throw std::runtime_error("dflash: invalid XEN_DRAFT_VOCAB_MAP file size");
    }
    const size_t K = static_cast<size_t>(fsz / 4);
    vocab_map_h_.resize(K);
    const size_t nr = std::fread(vocab_map_h_.data(), 4, K, mf);
    std::fclose(mf);
    if (nr != K) throw std::runtime_error("dflash: short read on XEN_DRAFT_VOCAB_MAP");
    if (K < static_cast<size_t>(k::kDfTopK) || (K % static_cast<size_t>(16 * C)) != 0 || static_cast<int64_t>(K) > tcfg.vocab)
      throw std::invalid_argument("dflash: XEN_DRAFT_VOCAB_MAP size must be a multiple of 16*C and <= vocab");
    for (size_t i = 0; i < K; ++i) {
      if (vocab_map_h_[i] < 0 || vocab_map_h_[i] >= tcfg.vocab || (i > 0 && vocab_map_h_[i] <= vocab_map_h_[i - 1]))
        throw std::invalid_argument("dflash: XEN_DRAFT_VOCAB_MAP must contain strictly increasing valid token IDs");
    }
    const model::Checkpoint tck = model::Checkpoint::open(target_dir);
    model::DenseSpec sp;
    sp.name = opt.head_w4 ? "lm_head.qweight" : "lm_head.weight";
    sp.key = "lm_head.weight";
    sp.split = model::DenseSpec::Split::rows;
    sp.store = opt.head_w4 ? model::DenseSpec::Store::w4 : opt.dense_bytes == 2 ? model::DenseSpec::Store::bf16 : model::DenseSpec::Store::i8;
    sp.w4_layout = model::DenseSpec::W4Layout::gptq;
    if (tck.find("lm_head.biases")) {
      sp.name = "lm_head.weight";
      sp.store = model::DenseSpec::Store::w4;
      sp.w4_layout = model::DenseSpec::W4Layout::mlx;
      sp.w4_group = k::kW4AffGroup;
    } else if (tck.find("lm_head.weight_packed")) {
      sp.name = "lm_head.weight_packed";
      sp.store = model::DenseSpec::Store::w4;
      sp.w4_layout = model::DenseSpec::W4Layout::ct_zp;
      sp.w4_group = k::kW4ZpGroup;
    }
    // Coalesce sorted token IDs into contiguous [start, end) ranges.
    int64_t r0 = vocab_map_h_[0], r1 = r0 + 1;
    for (size_t i = 1; i < K; ++i) {
      if (vocab_map_h_[i] == r1) {
        ++r1;
      } else {
        sp.row_ranges.push_back({r0, r1});
        r0 = vocab_map_h_[i];
        r1 = r0 + 1;
      }
    }
    sp.row_ranges.push_back({r0, r1});
    sp.comp = model::Component::mtp;
    sp.layer = 0;
    if (!tck.find(sp.name)) throw std::runtime_error("dflash: the target has no " + sp.name + " for XEN_DRAFT_VOCAB_MAP");
    head_store_ = std::make_unique<load::DenseStore>(fab);
    head_store_->load(tck, {sp}, opt.threads);
    head_n_ = static_cast<int>(K / static_cast<size_t>(C));
    std::fprintf(stderr, "dflash: loaded frequency-ranked draft vocab map %s (K=%zu, ranges=%zu, head_n=%d/card)\n",
                 vmap_env, K, sp.row_ranges.size(), head_n_);
  } else if (opt.vocab > 0) {  // the draft vocabulary: ids [0, K) + 128 rows at the first eos rounded down to 64 (MtpOptions::vocab)
    if (opt.vocab % 32 || tcfg.eos.empty()) throw std::invalid_argument("dflash: draft vocabulary K a multiple of 32, and an eos id");
    if (opt.vocab % (16 * C)) throw std::invalid_argument("dflash: draft vocabulary K a multiple of 64 at four cards (16 rows per card)");
    const int64_t e0 = *std::min_element(tcfg.eos.begin(), tcfg.eos.end()), s0 = e0 / 64 * 64;
    if (opt.vocab > s0 || s0 + 128 > tcfg.vocab) throw std::invalid_argument("dflash: draft vocabulary past the special tokens");
    sub_k_ = opt.vocab;
    sub_s0_ = static_cast<int>(s0);
    const model::Checkpoint tck = model::Checkpoint::open(target_dir);
    model::DenseSpec sp;
    sp.name = opt.head_w4 ? "lm_head.qweight" : "lm_head.weight";  // the target's int4 head rows
    sp.key = "lm_head.weight";
    sp.split = model::DenseSpec::Split::rows;
    sp.store = opt.head_w4 ? model::DenseSpec::Store::w4 : opt.dense_bytes == 2 ? model::DenseSpec::Store::bf16 : model::DenseSpec::Store::i8;
    sp.w4_layout = model::DenseSpec::W4Layout::gptq;
    if (tck.find("lm_head.biases")) {  // an affine int4 head (arch flint): its own rows, as the target reads them
      sp.name = "lm_head.weight";
      sp.store = model::DenseSpec::Store::w4;
      sp.w4_layout = model::DenseSpec::W4Layout::mlx;
      sp.w4_group = k::kW4AffGroup;
    } else if (tck.find("lm_head.weight_packed")) {  // ct_zp int4 g32 head (arch muse): top-K + 128 special tokens
      sp.name = "lm_head.weight_packed";
      sp.store = model::DenseSpec::Store::w4;
      sp.w4_layout = model::DenseSpec::W4Layout::ct_zp;
      sp.w4_group = k::kW4ZpGroup;
    }
    sp.row_ranges = {{0, opt.vocab}, {s0, s0 + 128}};
    sp.comp = model::Component::mtp;
    sp.layer = 0;
    if (!tck.find(sp.name)) throw std::runtime_error("dflash: the target has no " + sp.name + " for the draft vocabulary");
    head_store_ = std::make_unique<load::DenseStore>(fab);
    head_store_->load(tck, {sp}, opt.threads);
    head_n_ = (sub_k_ + 128) / C;
  }
  // rope (Qwen3 default): inv_freq_i = theta^(-2i / 128) in fp32, angle = fp32(pos x inv_freq_i), bf16 cos / sin
  std::vector<uint16_t> cs(static_cast<size_t>(cap_) * (D / 2)), sn(cs.size());
  {
    std::vector<float> inv(D / 2);
    for (int i = 0; i < D / 2; ++i) inv[static_cast<size_t>(i)] = static_cast<float>(1.0 / std::pow(cfg_.theta, static_cast<double>(2 * i) / D));
    for (int64_t p = 0; p < cap_; ++p)
      for (int i = 0; i < D / 2; ++i) {
        const float a = static_cast<float>(p) * inv[static_cast<size_t>(i)];
        cs[static_cast<size_t>(p) * (D / 2) + i] = k::bf16_bits(static_cast<float>(std::cos(static_cast<double>(a))));
        sn[static_cast<size_t>(p) * (D / 2) + i] = k::bf16_bits(static_cast<float>(std::sin(static_cast<double>(a))));
      }
  }
  // the selector's codebooks (card 0 only): bf16 [vocab][rank] each, read as stored
  std::vector<std::pair<const model::TensorInfo *, const bf16 **>> books;
  cards_.resize(static_cast<size_t>(C));
  bytes_.assign(static_cast<size_t>(C), 0);
  if (opt.rows < 0 || opt.rows > kRows) throw std::invalid_argument("dflash: rows 0..kRows");
  rows_ = opt.rows > 0 ? opt.rows : kRows;
  const size_t R = static_cast<size_t>(rows_), NS = static_cast<size_t>(opt.slots);
  const bool ds = cfg_.kind == DFlashConfig::Kind::dspine;
  const int kvn = 2 * hkv_ * D, proj_n = ds ? 0 : 2 * cfg_.conv_taps * (H / cfg_.conv_group);
  for (int c = 0; c < C; ++c) {
    Card &cd = cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    auto at = [&](const std::string &n) -> const load::DeviceTensor & { return dense_->at(c, n); };
    auto vec = [&](const std::string &n) { return reinterpret_cast<const bf16 *>(at(n).ptr); };
    auto dev = [&](size_t b) {
      b = std::max<size_t>(b, 4096);
      void *p = fab.alloc(static_cast<size_t>(c), b);
      cd.mem.push_back(p);
      bytes_[static_cast<size_t>(c)] += b;
      return p;
    };
    const bool igpu = arch::card_integrated(fab.ze_device(static_cast<size_t>(c)));
    k::w4_set_device_integrated(q.get_device(), igpu);
    auto stream_lm = [&](arch::LmMat m) {
      if (!m.is_w4()) m.d = arch::streamed_for(m.d, igpu);
      return m;
    };
    cd.fc = arch::streamed_for(at("fc.weight").dense(), igpu);
    if (!ds) cd.sel = arch::streamed_for(at("candidate_selector.hidden_projection.weight").dense(), igpu);
    cd.hnorm = vec("hidden_norm.weight");
    cd.fnorm = vec("norm.weight");
    if (cd.fc.n != H || cd.fc.k != fcols_ || (!ds && (cd.sel.n != cfg_.sel_rank || cd.sel.k != H))) throw std::runtime_error("dflash: fc / selector slice shapes");
    for (int l = 0; l < L; ++l) {
      const std::string P = "layers." + std::to_string(l) + ".";
      Layer ly;
      ly.in_ln = vec(P + "input_layernorm.weight");
      ly.post_ln = vec(P + "post_attention_layernorm.weight");
      ly.qn = vec(P + "self_attn.q_norm.weight");
      ly.kn = vec(P + "self_attn.k_norm.weight");
      if (!ds) {
        ly.abase = vec(P + "attention_conv.base_kernel");
        ly.mbase = vec(P + "mlp_conv.base_kernel");
        ly.aproj = arch::streamed_for(at(P + "attention_conv.kernel_projection.weight").dense(), igpu);
        ly.mproj = arch::streamed_for(at(P + "mlp_conv.kernel_projection.weight").dense(), igpu);
      }
      ly.q = stream_lm(lm_mat(at(P + "self_attn.q_proj.weight")));
      ly.kv = arch::streamed_for(at(P + "self_attn.k_proj.weight").dense(), igpu);
      ly.o = stream_lm(lm_mat(at(P + "self_attn.o_proj.weight")));
      ly.gate_up = stream_lm(lm_mat(at(P + "mlp.gate_proj.weight")));
      ly.down = stream_lm(lm_mat(at(P + "mlp.down_proj.weight")));
      if (ly.q.n != hq_ * D || ly.q.k != H || ly.kv.n != kvn || ly.kv.k != H || ly.o.n != H || ly.o.k != hq_ * D || ly.aproj.n != proj_n ||
          ly.mproj.n != proj_n || ly.gate_up.n != 2 * ipc_ || ly.down.n != H || ly.down.k != ipc_)
        throw std::runtime_error("dflash: unexpected layer slice shapes (layer " + std::to_string(l) + ")");
      const size_t rb = NS * static_cast<size_t>(ring_) * hkv_ * D * 2;
      ly.ring.k = static_cast<bf16 *>(dev(rb));
      ly.ring.v = static_cast<bf16 *>(dev(rb));
      q.memset(ly.ring.k, 0, rb);  // a key the window never wrote stays finite (0 x V)
      q.memset(ly.ring.v, 0, rb);
      ly.ring.ring = ring_;
      ly.ring.hkv = hkv_;
      cd.layers.push_back(ly);
    }
    if (head_n_ > 0) {
      head_w_.push_back(lm_mat(head_store_->at(c, "lm_head.weight")));  // lm_head kept L2-cached (non-streamed)
      if (head_w_.back().is_w4()) k::w4_set_cached(head_w_.back().w4.w);
      if (head_w_.back().n != head_n_ || head_w_.back().k != H) throw std::runtime_error("dflash: draft head slice shape");
      if (c == 0 && !vocab_map_h_.empty()) {
        vocab_map_d_ = static_cast<int32_t *>(dev(vocab_map_h_.size() * sizeof(int32_t)));
        q.memcpy(vocab_map_d_, vocab_map_h_.data(), vocab_map_h_.size() * sizeof(int32_t));
      }
    }
    const int vpc = head_n_ > 0 ? head_n_ : tcfg.lm[static_cast<size_t>(c)].n;
    // submit() multiplies context rows that start at ctx_row0 > 0 when a step is drafted in several passes, and dense_gemm
    // reads whole row shapes (9-16 rows as 16, 17-32 as 32): up to 15 rows past the last live one. They must be readable.
    cd.feat_step = static_cast<bf16 *>(dev((R + k::kStepRows16) * fcols_ * 2));
    cd.feat_save = static_cast<bf16 *>(dev(R * fcols_ * 2));
    cd.feat_pf = static_cast<bf16 *>(dev(static_cast<size_t>(opt.prefill_rows) * fcols_ * 2));
    for (bf16 **pp : {&cd.t, &cd.tn, &cd.res, &cd.xn, &cd.xc, &cd.mix, &cd.mlp, &cd.hout}) *pp = static_cast<bf16 *>(dev(R * H * 2));
    cd.part = static_cast<float *>(dev(R * H * 4));
    cd.dyn = static_cast<float *>(dev(R * std::max(proj_n, 16) * 4));
    cd.yq = static_cast<float *>(dev(R * hq_ * D * 4));
    cd.ykv_b = static_cast<float *>(dev(R * kvn * 4));
    cd.ykv_c = static_cast<float *>(dev(R * kvn * 4));
    cd.qb = static_cast<bf16 *>(dev(R * hq_ * D * 2));
    cd.kb = static_cast<bf16 *>(dev(R * hkv_ * D * 2));
    cd.vb = static_cast<bf16 *>(dev(R * hkv_ * D * 2));
    cd.apart = static_cast<float *>(dev(k::df_attn_part_floats(rows_, 1, hq_, cfg_.window) * 4));
    cd.attn = static_cast<bf16 *>(dev(R * hq_ * D * 2));
    cd.gu = static_cast<float *>(dev(R * 2 * ipc_ * 4));
    cd.silu = static_cast<float *>(dev(static_cast<size_t>(k::kSiluTabSize) * 4));
    k::swiglu_table(q, cd.silu);
    cd.h = static_cast<bf16 *>(dev(R * ipc_ * 2));
    cd.logits = static_cast<float *>(dev(R * vpc * 4));
    cd.hp = static_cast<float *>(dev(R * std::max(cfg_.sel_rank, 16) * 4));
    cd.topk_scratch = dev(k::df_topk_scratch_bytes(vpc));
    cd.keys = static_cast<uint64_t *>(dev(R * k::kDfTopK * 8));
    cd.rec = static_cast<int32_t *>(dev(k::kMaxSegs * k::kSegRec * 4));
    cd.pf_rec = static_cast<int32_t *>(dev(k::kSegRec * 4));
    cd.anchors = static_cast<int32_t *>(dev(k::kMaxSegs * 4));
    cd.noise = static_cast<k::DraftNoiseRec *>(dev(k::kMaxSegs * sizeof(k::DraftNoiseRec)));
    q.memset(cd.noise, 0, k::kMaxSegs * sizeof(k::DraftNoiseRec));
    cd.drafts = static_cast<int32_t *>(dev(k::kMaxSegs * k::kMaxRows * 4));
    cd.cos = static_cast<bf16 *>(dev(cs.size() * 2));
    cd.sin = static_cast<bf16 *>(dev(sn.size() * 2));
    q.memcpy(cd.cos, cs.data(), cs.size() * 2);
    q.memcpy(cd.sin, sn.data(), sn.size() * 2);
    // GEMM inputs past the live rows stay finite: zero every activation once
    for (bf16 *p : {cd.t, cd.tn, cd.res, cd.xn, cd.xc, cd.mix, cd.mlp, cd.hout}) q.memset(p, 0, R * H * 2);
    q.memset(cd.feat_step, 0, (R + k::kStepRows16) * fcols_ * 2);
    q.memset(cd.attn, 0, R * hq_ * D * 2);
    q.memset(cd.h, 0, R * ipc_ * 2);
    q.memset(cd.rec, 0, k::kMaxSegs * k::kSegRec * 4);
    cd.wire.error = static_cast<uint32_t *>(dev(64));
    const uint32_t local = opt.local_poll && !fab.host_staged() ? k::kWireLocalSlots : 0u;
    cd.wire.spin_backoff = fab.spin_backoff() | local;
    q.memset(cd.wire.error, 0, 64);
    if (C > 1) {  // TP1: no wire (the sums are the card's own partials, the top-k its own list)
      const size_t tw_words = C == 4 ? k::kDfTopkWireWords4 : k::kDfTopkWireWords;  // two hops at four cards
      cd.wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), k::pair_wire_words(H, C) * 4));
      cd.mem.push_back(cd.wire.inbox);
      cd.tw.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), tw_words * 4));
      cd.mem.push_back(cd.tw.inbox);
      k::df_topk_wire_init(q, cd.tw.inbox, tw_words);
    }
    cd.tw.step = static_cast<int32_t *>(dev(64));
    q.memset(cd.tw.step, 0, 64);
    cd.tw.error = cd.wire.error + 1;  // its own word (wire_error: bit 0 the sums, bit 1 the top-k merge)
    cd.tw.spin_backoff = fab.spin_backoff() | local;
    if (opt.ctx_defer > 0) {  // the deferred context's rows, scratch and many-row wire
      const size_t B = static_cast<size_t>(opt.ctx_defer);
      cd.backlog = static_cast<bf16 *>(dev(NS * B * fcols_ * 2));
      q.memset(cd.backlog, 0, NS * B * fcols_ * 2);
      cd.fl_t = static_cast<bf16 *>(dev(B * H * 2));
      cd.fl_tn = static_cast<bf16 *>(dev(B * H * 2));
      cd.fl_part = static_cast<float *>(dev(B * H * 4));
      cd.fl_ykv = static_cast<float *>(dev(B * kvn * 4));
      cd.fl_rec = static_cast<int32_t *>(dev(NS * k::kSegRec * 4));
      if (C > 1) {
        cd.fl_wire.rows_max = opt.ctx_defer;
        cd.fl_wire.n_max = H;
        cd.fl_wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), k::pair_rows_wire_words(opt.ctx_defer, H, C) * 4));
        cd.mem.push_back(cd.fl_wire.inbox);
        cd.fl_wire.error = cd.wire.error;
        cd.fl_wire.spin_backoff = fab.spin_backoff();
      }
    }
    if (c == 0 && !ds) {
      for (const char *nm : {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}) {
        const model::TensorInfo &ti = ck.at(nm);
        if (ti.dtype != model::DType::bf16 || ti.shape.size() != 2 || ti.shape[0] != tcfg.vocab || ti.shape[1] != cfg_.sel_rank)
          throw std::runtime_error(std::string("dflash: ") + nm + " is not bf16 [vocab][selector_rank]");
        void *dst = dev(ti.bytes);
        const char *lp_env = std::getenv("XEN_LOW_PIN");
        const bool low_pin = (lp_env && lp_env[0] != '\0') ? (std::string_view(lp_env) != "0") : util::wsl_mode();
        constexpr size_t kBounceBytes = 32ull << 20;
        const size_t csz = low_pin ? std::min<size_t>(ti.bytes, kBounceBytes) : ti.bytes;
        void *stage = fab.alloc_host(csz);
        const int fd = ::open(ck.shards()[ti.shard].path.c_str(), O_RDONLY);
        if (fd < 0) {
          fab.release(stage);
          throw std::runtime_error("dflash: cannot open " + ck.shards()[ti.shard].path);
        }
        size_t off = 0;
        try {
          while (off < ti.bytes) {
            const size_t want = std::min<size_t>(csz, ti.bytes - off);
            size_t got = 0;
            while (got < want) {
              const ssize_t r = ::pread(fd, static_cast<char *>(stage) + got, want - got, static_cast<off_t>(ti.offset + off + got));
              if (r <= 0) break;
              got += static_cast<size_t>(r);
            }
            if (got != want) throw std::runtime_error(std::string("dflash: short read of ") + nm);
            q.memcpy(static_cast<char *>(dst) + off, stage, want).wait();
            off += want;
          }
        } catch (...) {
          ::close(fd);
          fab.release(stage);
          throw;
        }
        ::close(fd);
        fab.release(stage);
        (std::string(nm).find("predecessor") != std::string::npos ? cd.pred_cb : cd.succ_cb) = static_cast<const bf16 *>(dst);
      }
    }
    q.wait();
  }
  for (int c = 0; c < C && C == 2; ++c) {
    Card &cd = cards_[static_cast<size_t>(c)];
    cd.wire.peer_inbox = cards_[static_cast<size_t>(1 - c)].wire.inbox;
    cd.tw.peer_inbox = cards_[static_cast<size_t>(1 - c)].tw.inbox;
    k::pair_wire_init(fab.compute(static_cast<size_t>(c)), H, cd.wire.inbox).wait();
    if (cd.fl_wire.inbox) {
      cd.fl_wire.peer_inbox = cards_[static_cast<size_t>(1 - c)].fl_wire.inbox;
      k::pair_rows_wire_init(fab.compute(static_cast<size_t>(c)), opt.ctx_defer, H, cd.fl_wire.inbox).wait();
    }
  }
  if (C == 4) {  // the four-card sums (recursive doubling, every inbox by the host), the top-k in two hops
    const bool staged = fab.host_staged();
    const bool pair_dir = fab.pair_direct_peer();
    const util::HostTransportTuning &tune = fab.host_tuning();
    k::WireQuad dq, rq;
    for (int c = 0; c < C; ++c) {
      const size_t sc = static_cast<size_t>(c);
      dq.inbox[sc] = cards_[sc].wire.inbox;
      rq.inbox[sc] = cards_[sc].fl_wire.inbox;
      if (pair_dir) {
        dq.hop1_inbox[sc] = static_cast<uint32_t *>(fab.alloc_pair_mailbox(sc, sc ^ 1, k::pair_wire_words(H, 2) * 4));
        cards_[sc].mem.push_back(dq.hop1_inbox[sc]);
        k::pair_wire_init(fab.compute(sc), H, dq.hop1_inbox[sc], 2).wait();
        cards_[sc].tw.hop1_inbox = static_cast<uint32_t *>(fab.alloc_pair_mailbox(sc, sc ^ 1, k::kDfTopkWireWords * 4));
        cards_[sc].mem.push_back(cards_[sc].tw.hop1_inbox);
        k::df_topk_wire_init(fab.compute(sc), cards_[sc].tw.hop1_inbox, k::kDfTopkWireWords).wait();
      }
    }
    for (int c = 0; c < C; ++c) {
      Card &cd = cards_[static_cast<size_t>(c)];
      cd.wire.quad = dq;
      cd.wire.quad.card = c;
      cd.tw.peer_inbox = pair_dir ? cards_[static_cast<size_t>(c ^ 1)].tw.hop1_inbox : cards_[static_cast<size_t>(c ^ 1)].tw.inbox;
      cd.tw.peer2_inbox = cards_[static_cast<size_t>(c ^ 2)].tw.inbox;
      k::pair_wire_init(fab.compute(static_cast<size_t>(c)), H, cd.wire.inbox, C).wait();
      if (cd.fl_wire.inbox) {
        cd.fl_wire.quad = rq;
        cd.fl_wire.quad.card = c;
        k::pair_rows_wire_init(fab.compute(static_cast<size_t>(c)), opt.ctx_defer, H, cd.fl_wire.inbox, C).wait();
      }
    }
    // The pass's sums of kOwnerSumRows rows and more (submit): an owner sum and a share by copies. One use each for the
    // whole pass: its sums alternate their parity, so a card's sum after next cannot land in a receive region its peer
    // still reads, and every card sends once per exchange, so the counts agree.
    auto zeroed = [&](int c, size_t bytes, bool mailbox) {
      bytes = std::max<size_t>(bytes, 4096);
      void *p = mailbox ? fab.alloc_mailbox(static_cast<size_t>(c), bytes) : fab.alloc(static_cast<size_t>(c), bytes);
      cards_[static_cast<size_t>(c)].mem.push_back(p);
      fab.compute(static_cast<size_t>(c)).memset(p, 0, bytes).wait();
      return p;
    };
    k::OwnerMail sum_mail, share_mail;
    std::array<uint32_t *, k::kWireCardsMax> sum_lines{}, share_lines{};
    std::array<float *, k::kWireCardsMax> recv{}, pair_recv{};
    bf16 *share_stage = nullptr;
    if (staged) {
      auto *sl = static_cast<uint32_t *>(zeroed(0, k::kOwnerCopyLineBytes, true));
      auto *shl = static_cast<uint32_t *>(zeroed(0, k::kOwnerCopyLineBytes, true));
      for (int c = 0; c < C; ++c) sum_lines[static_cast<size_t>(c)] = sl, share_lines[static_cast<size_t>(c)] = shl;
      const size_t stage_bytes = 2ull * k::kPairRows * static_cast<size_t>(H) * sizeof(bf16);
      share_stage = static_cast<bf16 *>(fab.alloc_host(stage_bytes));
      cards_[0].mem.push_back(share_stage);
      std::memset(share_stage, 0, stage_bytes);
    }
    for (int c = 0; c < C; ++c) {
      const size_t sc = static_cast<size_t>(c);
      sum_mail.inbox[sc] = static_cast<uint32_t *>(zeroed(c, k::owner_sum_words(H) * 4, true));
      share_mail.inbox[sc] = static_cast<uint32_t *>(zeroed(c, k::owner_share_words(H) * 4, true));
      k::owner_mail_init(fab.compute(sc), sum_mail.inbox[sc], k::owner_sum_words(H)).wait();
      k::owner_mail_init(fab.compute(sc), share_mail.inbox[sc], k::owner_share_words(H)).wait();
      if (pair_dir) {
        const size_t spw = k::owner_sum_pair_words(H), shpw = k::owner_share_pair_words(H);
        sum_mail.pair_inbox[sc] = static_cast<uint32_t *>(fab.alloc_pair_mailbox(sc, sc ^ 1, spw * 4));
        share_mail.pair_inbox[sc] = static_cast<uint32_t *>(fab.alloc_pair_mailbox(sc, sc ^ 1, shpw * 4));
        cards_[sc].mem.push_back(sum_mail.pair_inbox[sc]);
        cards_[sc].mem.push_back(share_mail.pair_inbox[sc]);
        k::owner_mail_init(fab.compute(sc), sum_mail.pair_inbox[sc], spw).wait();
        k::owner_mail_init(fab.compute(sc), share_mail.pair_inbox[sc], shpw).wait();
        const size_t pr_bytes = k::owner_sum_pair_copy_elems(H) * sizeof(float);
        pair_recv[sc] = static_cast<float *>(fab.alloc_pair_mailbox(sc, sc ^ 1, pr_bytes));
        cards_[sc].mem.push_back(pair_recv[sc]);
        fab.compute(sc).memset(pair_recv[sc], 0, pr_bytes).wait();
      }
      if (!staged) {
        sum_lines[sc] = static_cast<uint32_t *>(zeroed(c, k::kOwnerCopyLineBytes, true));
        share_lines[sc] = static_cast<uint32_t *>(zeroed(c, k::kOwnerCopyLineBytes, true));
      }
      const size_t recv_bytes = k::owner_sum_copy_elems(H) * sizeof(float);
      recv[sc] = static_cast<float *>(fab.alloc_stage(sc, recv_bytes));
      cards_[sc].mem.push_back(recv[sc]);
      fab.compute(sc).memset(recv[sc], 0, recv_bytes).wait();
    }
    for (int c = 0; c < C; ++c) {
      Card &cd = cards_[static_cast<size_t>(c)];
      cd.own_wire = cd.wire;
      cd.own_wire.bf16 = false;
      cd.own_wire.owner = sum_mail;
      cd.own_wire.owner.card = c;
      cd.own_wire.copy.recv = recv;
      if (pair_dir) cd.own_wire.copy.pair_recv = pair_recv;
      cd.own_wire.copy.flags.lines = sum_lines;
      cd.own_wire.copy.flags.count = static_cast<uint32_t *>(zeroed(c, k::kOwnerCopyCountBytes, false));
      cd.own_wire.copy.flags.host_staged = staged;
      cd.own_wire.copy.flags.spin_backoff = fab.spin_backoff();
      cd.own_wire.copy.flags.fused_wait = staged && tune.flag_wait;
      cd.own_wire.copy.min_rows = staged ? util::owner_sum_copy_min_rows(staged, tune.small_mail) : 0;
      cd.own_wire.copy.batch_copy = staged && tune.batch_copy;
      cd.own_share = k::OwnerShare{share_mail, cd.wire.error, cd.wire.wait_cycles};
      cd.own_share.mail.card = c;
      cd.own_share.spin_backoff = fab.spin_backoff();
      cd.own_share.copy.flags.lines = share_lines;
      cd.own_share.copy.flags.count = static_cast<uint32_t *>(zeroed(c, k::kOwnerCopyCountBytes, false));
      cd.own_share.copy.flags.host_staged = staged;
      cd.own_share.copy.flags.spin_backoff = fab.spin_backoff();
      cd.own_share.copy.flags.fused_wait = staged && tune.flag_wait;
      cd.own_share.copy.min_rows = staged ? util::owner_share_copy_min_rows(staged, tune.small_mail) : 0;
      if (staged) {
        cd.own_share.copy.host_stage = share_stage;
        cd.own_share.copy.host_n_max = H;
      }
    }
    // Every buffer the peers' copies land in (the sums' receive buffers, the shared outputs), mapped on them now: a
    // pass's first copy into an unmapped one stalls until the owner's wait times out (Fabric::ready_for_peer_copies).
    if (!staged) {
      for (int c = 0; c < C; ++c) {
        const Card &cd = cards_[static_cast<size_t>(c)];
        fab.ready_for_peer_copies(static_cast<size_t>(c), std::array<void *, 4>{recv[static_cast<size_t>(c)], cd.t, cd.mix, cd.mlp});
      }
    } else if (pair_dir) {
      for (int c = 0; c < C; ++c) fab.ready_for_peer_copies(static_cast<size_t>(c), pair_recv[static_cast<size_t>(c)]);
    }
  }
  host_ = static_cast<int32_t *>(fab.alloc_host(kHostWords * 4));
  std::memset(host_, 0, kHostWords * 4);
  if (ds) load_dspine(dir, target_dir);
}

namespace {
// a bf16 tensor's elements [off, off + n) from its shard (pread)
void read_bf16(const model::Checkpoint &ck, const std::string &nm, size_t off, size_t n, void *dst) {
  const model::TensorInfo &ti = ck.at(nm);
  if (ti.dtype != model::DType::bf16 || (off + n) * 2 > ti.bytes) throw std::runtime_error("dflash: " + nm + " is not bf16 of the expected size");
  const int fd = ::open(ck.shards()[ti.shard].path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("dflash: cannot open " + ck.shards()[ti.shard].path);
  size_t got = 0;
  const size_t want = n * 2;
  while (got < want) {
    const ssize_t r = ::pread(fd, static_cast<char *>(dst) + got, want - got, static_cast<off_t>(ti.offset + off * 2 + got));
    if (r <= 0) break;
    got += static_cast<size_t>(r);
  }
  ::close(fd);
  if (got != want) throw std::runtime_error("dflash: short read of " + nm);
}
}  // namespace

// DSpine's code bridge (replicated per card, bf16), its codebook (pinned host: only anchor rows are read per pass) and
// card 0's vocabulary tables over the draft head's candidate indices (built here on the card: TG = bf16(bf16(lm_head
// row x norm) W_last), TSV = bf16(bf16(32 codebook row) [G_p; A]^T)).
void DFlash::load_dspine(const std::string &dir, const std::string &target_dir) {
  const int H = cfg_.hidden, L = cfg_.layers, Cd = k::kDsCode, Rk = k::kDsRank;
  const size_t R = static_cast<size_t>(rows_), C = cards_.size();
  const model::Checkpoint ck = model::Checkpoint::open(dir);
  auto shape_is = [&](const std::string &nm, std::vector<int64_t> s) {
    if (ck.at(nm).shape != s) throw std::runtime_error("dflash (DSpine): unexpected shape of " + nm);
  };
  shape_is("selected_prefix_bridge.read_weight", {Cd, H});
  shape_is("selected_prefix_bridge.early_read_weights", {L - 1, Cd, H});
  shape_is("selected_prefix_bridge.feature_write_weights", {L, H, Rk});
  for (const char *nm : {"selected_prefix_bridge.gate.weight", "selected_prefix_bridge.predecessor_gate.weight", "selected_prefix_bridge.prev.weight"}) shape_is(nm, {Rk, Cd});
  shape_is("selected_prefix_bridge.gate.bias", {Rk});
  shape_is("selected_prefix_bridge.codebook", {cfg_.vocab, Cd});
  {  // the terminal projection is disabled in the checkpoints this serves: a nonzero one is refused
    std::vector<uint16_t> o(static_cast<size_t>(Cd) * Rk);
    read_bf16(ck, "selected_prefix_bridge.out.weight", 0, o.size(), o.data());
    for (uint16_t v : o)
      if (v & 0x7fff) throw std::runtime_error("dflash (DSpine): a nonzero terminal projection (selected_prefix_bridge.out.weight) is not implemented");
  }
  // bf16 [n][k] row-major -> packed tiles on every card: int8 per row (absmax / 127) like the drafter's other int8
  // matrices, or bf16 when its matrices are (DFlashOptions::dense_bytes 2)
  const bool bridge_i8 = opt_.dense_bytes != 2;
  auto upload = [&](const std::vector<uint16_t> &w, int n, int kk) {
    const size_t elems = k::dense_packed_elems(n, kk);
    std::vector<int8_t> codes, pk_i8;
    std::vector<uint16_t> pk_bf16;
    std::vector<float> scale;
    if (bridge_i8) {
      codes.resize(static_cast<size_t>(n) * kk);
      scale.resize(static_cast<size_t>(n));
      k::quantize_i8_rows(w.data(), n, kk, codes.data(), scale.data());
      pk_i8.resize(elems);
      k::pack_dense_i8(codes.data(), n, kk, pk_i8.data());
    } else {
      pk_bf16.resize(elems);
      k::pack_dense_bf16(w.data(), n, kk, pk_bf16.data());
    }
    const void *tiles = bridge_i8 ? static_cast<const void *>(pk_i8.data()) : static_cast<const void *>(pk_bf16.data());
    const size_t tile_bytes = elems * (bridge_i8 ? 1 : 2), scale_bytes = scale.size() * 4;
    std::vector<k::DenseWeights> out;
    for (size_t c = 0; c < C; ++c) {
      k::DenseWeights dw;
      void *tile_mem = fab_.alloc(c, tile_bytes);
      cards_[c].mem.push_back(tile_mem);
      fab_.compute(c).memcpy(tile_mem, tiles, tile_bytes).wait();
      dw.w = tile_mem;
      if (bridge_i8) {
        auto *scale_mem = static_cast<float *>(fab_.alloc(c, scale_bytes));
        cards_[c].mem.push_back(scale_mem);
        fab_.compute(c).memcpy(scale_mem, scale.data(), scale_bytes).wait();
        dw.scale = scale_mem;
      }
      bytes_[c] += tile_bytes + scale_bytes;
      dw.kind = bridge_i8 ? k::DenseKind::i8 : k::DenseKind::bf16;
      dw.n = n;
      dw.k = kk;
      out.push_back(dw);
    }
    return out;
  };
  std::vector<uint16_t> buf;
  for (int l = 0; l < L; ++l) {
    buf.resize(static_cast<size_t>(Cd) * H);
    if (l < L - 1) read_bf16(ck, "selected_prefix_bridge.early_read_weights", static_cast<size_t>(l) * Cd * H, buf.size(), buf.data());
    else read_bf16(ck, "selected_prefix_bridge.read_weight", 0, buf.size(), buf.data());
    const auto rw = upload(buf, Cd, H);
    buf.resize(static_cast<size_t>(H) * Rk);
    read_bf16(ck, "selected_prefix_bridge.feature_write_weights", static_cast<size_t>(l) * H * Rk, buf.size(), buf.data());
    const auto ww = upload(buf, H, Rk);
    for (size_t c = 0; c < C; ++c) cards_[c].layers[static_cast<size_t>(l)].bread = rw[c], cards_[c].layers[static_cast<size_t>(l)].bwrite = ww[c];
  }
  std::vector<uint16_t> wl_t(static_cast<size_t>(Rk) * H);  // W_last^T [rank][hidden] (the TG build's weight)
  for (int h = 0; h < H; ++h)
    for (int r = 0; r < Rk; ++r) wl_t[static_cast<size_t>(r) * H + h] = buf[static_cast<size_t>(h) * Rk + r];
  buf.resize(static_cast<size_t>(3) * Rk * Cd);
  read_bf16(ck, "selected_prefix_bridge.gate.weight", 0, static_cast<size_t>(Rk) * Cd, buf.data());
  read_bf16(ck, "selected_prefix_bridge.predecessor_gate.weight", 0, static_cast<size_t>(Rk) * Cd, buf.data() + static_cast<size_t>(Rk) * Cd);
  read_bf16(ck, "selected_prefix_bridge.prev.weight", 0, static_cast<size_t>(Rk) * Cd, buf.data() + static_cast<size_t>(2) * Rk * Cd);
  const auto pw = upload(buf, 3 * Rk, Cd);
  const std::vector<uint16_t> p2(buf.begin() + static_cast<std::ptrdiff_t>(Rk) * Cd, buf.end());  // [G_p; A] (the TSV build's weight)
  std::vector<uint16_t> bias(static_cast<size_t>(Rk));
  read_bf16(ck, "selected_prefix_bridge.gate.bias", 0, bias.size(), bias.data());
  for (size_t c = 0; c < C; ++c) {
    Card &cd = cards_[c];
    auto &q = fab_.compute(c);
    auto dev = [&](size_t b) {
      b = std::max<size_t>(b, 4096);
      void *p = fab_.alloc(c, b);
      cd.mem.push_back(p);
      bytes_[c] += b;
      q.memset(p, 0, b);
      return p;
    };
    cd.bpack = pw[c];
    auto *bb = static_cast<bf16 *>(dev(bias.size() * 2));
    q.memcpy(bb, bias.data(), bias.size() * 2);
    cd.bbias = bb;
    cd.brms = static_cast<float *>(dev(R * 4));
    cd.bproj = static_cast<float *>(dev(R * Cd * 4));
    cd.bcode = static_cast<bf16 *>(dev(R * Cd * 2));
    cd.bpacked = static_cast<float *>(dev(R * 3 * Rk * 4));
    cd.bmsg = static_cast<bf16 *>(dev(R * Rk * 2));
    q.wait();
  }
  // the codebook, pinned host
  const size_t cb_elems = static_cast<size_t>(cfg_.vocab) * Cd;
  codebook_ = static_cast<bf16 *>(fab_.alloc_host(cb_elems * 2));
  read_bf16(ck, "selected_prefix_bridge.codebook", 0, cb_elems, codebook_);
  // card 0's tables over the candidate indices: v < sub_k -> token v, else v - sub_k + sub_s0 (the draft vocabulary); all
  // of the vocabulary without one
  const int64_t n = !vocab_map_h_.empty() ? static_cast<int64_t>(vocab_map_h_.size()) : (sub_k_ > 0 ? sub_k_ + 128 : cfg_.vocab);
  auto tok_of = [&](int64_t v) {
    if (!vocab_map_h_.empty()) return static_cast<int64_t>(vocab_map_h_[(v >= 0 && v < static_cast<int64_t>(vocab_map_h_.size())) ? static_cast<size_t>(v) : 0]);
    return sub_k_ > 0 && v >= sub_k_ ? v - sub_k_ + sub_s0_ : v;
  };
  Card &c0 = cards_[0];
  auto &q = fab_.compute(0);
  auto alloc0 = [&](size_t b) {
    void *p = fab_.alloc(0, std::max<size_t>(b, 4096));
    c0.mem.push_back(p);
    bytes_[0] += b;
    return p;
  };
  auto *tg = static_cast<bf16 *>(alloc0(static_cast<size_t>(n) * Rk * 2));
  auto *tsv = static_cast<bf16 *>(alloc0(static_cast<size_t>(n) * 2 * Rk * 2));
  c0.tg = tg;
  c0.tsv = tsv;
  // the build's weights on card 0 (freed after)
  auto pack0 = [&](const std::vector<uint16_t> &w, int nn, int kk, void *&mem) {
    std::vector<uint16_t> pk(k::dense_packed_elems(nn, kk));
    k::pack_dense_bf16(w.data(), nn, kk, pk.data());
    mem = fab_.alloc(0, pk.size() * 2);
    q.memcpy(mem, pk.data(), pk.size() * 2).wait();
    k::DenseWeights dw;
    dw.w = mem;
    dw.kind = k::DenseKind::bf16;
    dw.n = nn;
    dw.k = kk;
    return dw;
  };
  void *m_wl = nullptr, *m_p2 = nullptr;
  const k::DenseWeights w_tg = pack0(wl_t, Rk, H, m_wl), w_tsv = pack0(p2, 2 * Rk, Cd, m_p2);
  const model::Checkpoint tck = model::Checkpoint::open(target_dir);
  // TG rows: bf16 lm_head.weight, or the GPTQ int4 head dequantised to bf16 a chunk at a time (no dense copy kept).
  if (!tck.find("lm_head.weight") && !tck.find("lm_head.qweight"))
    throw std::runtime_error("dflash (DSpine): the target needs lm_head.weight bf16 [vocab][hidden] or GPTQ lm_head.qweight (int4, dequantised at load)");
  constexpr int kChunk = 4096;
  auto *stage = static_cast<uint16_t *>(fab_.alloc_host(static_cast<size_t>(kChunk) * H * 2));
  void *a = fab_.alloc(0, static_cast<size_t>(kChunk) * H * 2), *a2 = fab_.alloc(0, static_cast<size_t>(kChunk) * H * 2);
  for (int64_t r0 = 0; r0 < n; r0 += kChunk) {
    const int m = static_cast<int>(std::min<int64_t>(kChunk, n - r0));
    // head rows of the chunk's tokens (contiguous runs: at most two, the draft vocabulary's specials start a new one)
    for (int i = 0; i < m;) {
      const int64_t t0 = tok_of(r0 + i);
      int run = 1;
      while (i + run < m && tok_of(r0 + i + run) == t0 + run) ++run;
      dflash::read_lm_head_rows_bf16(tck, cfg_.vocab, H, t0, run, stage + static_cast<size_t>(i) * H);
      i += run;
    }
    q.memcpy(a, stage, static_cast<size_t>(m) * H * 2).wait();  // the stage is rewritten below
    k::ds_scale_rows(q, m, H, static_cast<const bf16 *>(a), c0.fnorm, 1.f, static_cast<bf16 *>(a2));
    k::pf_dense(q, m, w_tg, static_cast<const bf16 *>(a2), H, k::PfOut{nullptr, tg + static_cast<size_t>(r0) * Rk, Rk});
    // codebook rows of the same tokens (pinned host: gather on the host into the stage)
    for (int i = 0; i < m; ++i) std::memcpy(stage + static_cast<size_t>(i) * Cd, codebook_ + static_cast<size_t>(tok_of(r0 + i)) * Cd, static_cast<size_t>(Cd) * 2);
    q.wait();  // the head rows' GEMM has read a
    q.memcpy(a, stage, static_cast<size_t>(m) * Cd * 2);
    k::ds_scale_rows(q, m, Cd, static_cast<const bf16 *>(a), nullptr, 32.f, static_cast<bf16 *>(a2));
    k::pf_dense(q, m, w_tsv, static_cast<const bf16 *>(a2), Cd, k::PfOut{nullptr, tsv + static_cast<size_t>(r0) * 2 * Rk, 2 * Rk});
    q.wait();
  }
  for (void *p : {a, a2, m_wl, m_p2}) fab_.release(p);
  fab_.release(stage);
}

DFlash::~DFlash() {
  for (size_t c = 0; c < fab_.size(); ++c) fab_.compute(c).wait();
  graphs_.clear();
  for (const auto &hw : head_w_)
    if (hw.is_w4()) k::w4_clear_cached(hw.w4.w);
  for (auto &cd : cards_)
    for (void *p : cd.mem) fab_.release(p);
  if (host_) fab_.release(host_);
  if (codebook_) fab_.release(codebook_);
}

size_t DFlash::card_bytes(int c) const {
  size_t b = bytes_[static_cast<size_t>(c)];
  for (const auto &kv : dense_->stats().card_bytes[static_cast<size_t>(c)]) b += kv.second;
  if (head_store_)
    for (const auto &kv : head_store_->stats().card_bytes[static_cast<size_t>(c)]) b += kv.second;
  return b;
}

int DFlash::feature_of(int layer) const {
  for (size_t j = 0; j < cfg_.target_layers.size(); ++j)
    if (cfg_.target_layers[j] == layer) return static_cast<int>(j);
  return -1;
}

void DFlash::capture(int c, sycl::queue &q, int j, const bf16 *res, int rows, bf16 *dst) const {
  const int H = cfg_.hidden;
  const int lo = std::max(j * H, c * fcols_), hi = std::min((j + 1) * H, (c + 1) * fcols_);
  if (hi > lo) k::df_copy_cols(q, rows, res, H, lo - j * H, dst, fcols_, lo - c * fcols_, hi - lo);
}

void DFlash::capture_mean(int c, sycl::queue &q, int j, const bf16 *res, int streams, int rows, bf16 *dst) const {
  const int H = cfg_.hidden;
  const int lo = std::max(j * H, c * fcols_), hi = std::min((j + 1) * H, (c + 1) * fcols_);
  if (hi > lo) k::df_mean_cols(q, rows, res, streams, H, lo - j * H, dst, fcols_, lo - c * fcols_, hi - lo);
}

const char *const *DFlash::stage_names() {
  static const char *const n[kStages] = {"context fc + norm", "context k|v + prep", "norm + conv proj + conv", "q, k|v", "prep + attention",
                                         "o + sum + conv", "mlp norm + conv proj + conv", "gate|up + swiglu", "down + sum + conv", "head + top-k + select"};
  return n;
}

namespace {
// ds_tree's noise for a DFlashOptions::tree_noise mode over the segments' records
k::DsTreeNoise ds_tree_noise(DFlashOptions::TreeNoise mode, const k::DraftNoiseRec *rec) {
  switch (mode) {
    case DFlashOptions::TreeNoise::off: return {};
    case DFlashOptions::TreeNoise::always: return {rec};
    case DFlashOptions::TreeNoise::by_temperature:  // core::Sampler's inv_t is 1.0f / T: equal at T = the bound
      return {rec, 1.0f / static_cast<float>(kTreeNoiseFromTemperature)};
  }
  return {};
}

k::DfTreeNoise df_tree_noise(DFlashOptions::TreeNoise mode, const k::DraftNoiseRec *rec) {
  switch (mode) {
    case DFlashOptions::TreeNoise::off: return {};
    case DFlashOptions::TreeNoise::always: return {rec};
    case DFlashOptions::TreeNoise::by_temperature:
      return {rec, 1.0f / static_cast<float>(kTreeNoiseFromTemperature)};
  }
  return {};
}
}  // namespace

// Every GPU operation of a pass (pass() fills the pinned words first). Recorded into graphs, or run directly with
// DFlashOptions::profile (each stage waited and timed).
void DFlash::submit(int ns, int ctx_rows, int block_rows, int ctx_row0, int tree) {
  const int H = cfg_.hidden, rc = ns * ctx_rows, rb = ns * block_rows;
  const size_t C = cards_.size();
  const float eps = static_cast<float>(cfg_.eps);
  auto wire_of = [&](Card &cd) -> const k::PairWire * { return C > 1 ? &cd.wire : nullptr; };  // TP1: no two-card sum
  // A sum of the pass: every card ends with every row. Four cards, from kOwnerSumRows rows: each row is summed by its
  // owner (the partials go there by copies) and the owners share their rows by copies, instead of two hops of every
  // row's fp32 partial through the mailboxes; the same bits ((p0 + p1) + (p2 + p3) either way). A card writes its rows
  // into its peers' `out`: safe by the pass's order, because the next sum into the same buffer completes on a card only
  // after every peer sent the partial of that sum, and a peer's GEMM that makes it is queued behind its readers of `out`.
  // XEN_DF_AHEAD="x,a,r": KB of the next matrix brought into L2 during an exchange (x, at r GB/s, default 300) and of o during attention (a, at once); default none
  static const std::array<int, 3> ahead_kb = [] {
    std::array<int, 3> v{0, 0, 300};
    const char *e = std::getenv("XEN_DF_AHEAD");
    for (size_t i = 0; e && *e && i < v.size(); ++i) {
      v[i] = std::max(0, std::atoi(e));
      e = std::strchr(e, ',');
      if (e) ++e;
    }
    return v;
  }();
  auto ahead_mat = [&](sycl::queue &q, const void *w, size_t bytes, int kb, bool paced) -> const k::L2AheadSet * {
    if (!w || kb <= 0) return nullptr;
    k::L2AheadSet a;
    // spread over the whole matrix: its tiles are read side by side
    a.add(k::l2_ahead_flat(w, bytes, static_cast<int>(std::max<size_t>(1, bytes / (static_cast<size_t>(kb) * 1024))) * 256));
    if (paced && ahead_kb[2] > 0) a.cyc16 = k::l2_ahead_pace(ahead_kb[2]);
    return ahead_pool_.put(q, a);
  };
  auto ahead_dense = [&](sycl::queue &q, const k::DenseWeights &d) { return ahead_mat(q, d.w, d.w ? d.bytes() : 0, ahead_kb[0], true); };
  auto reduce = [&](Card &cd, sycl::queue &q, int rows, int parity, bf16 *Card::*out, const k::L2AheadSet *ahead = nullptr) {
    // Host-staged default: owner path from kOwnerMinRows (4) on fp32 wire; with XEN_HOST_SMALL_MAIL=1 restores peer's
    // kOwnerSumRows (32) threshold so small batches use 1-launch WireQuad instead of 6-7 copy/flag/take commands.
    const int own_min = util::dflash_owner_sum_min_rows(fab_.host_staged(), wire_bf16_, fab_.host_tuning().small_mail);
    const bool use_own = C == 4 && rows >= own_min;
    if (!use_own && opt_.rs_wire && C == 4 && H == 6656 && !fab_.host_staged() && !cd.wire.quad.hop1_inbox[static_cast<size_t>(cd.wire.quad.card)] && wire_of(cd) == &cd.wire) {
      k::muse_pair_reduce_rs(q, rows, H, cd.part, cd.wire, parity, cd.*out, ahead);
      return;
    }
    if (!use_own) {
      k::pair_reduce(q, rows, H, cd.part, wire_of(cd), parity, cd.*out);
      return;
    }
    k::pair_reduce(q, rows, H, cd.part, &cd.own_wire, parity, cd.*out);
    k::OwnerShare share = cd.own_share;
    for (size_t i = 0; i < C; ++i) share.copy.buf[i] = cards_[i].*out;
    k::owner_share(q, rows, H, cd.*out, share, parity);
  };
  int32_t *ids = host_ + kIdsOff, *rec = host_ + kRecOff, *anc = host_ + kAnchorOff;
  // every pair_reduce on the wire alternates its parity: draw one only for a sum that runs
  const int pc = rc > 0 ? wire_parity() : 0;  // the fc sum (context rows)
  auto t_mark = std::chrono::steady_clock::now();
  auto mark = [&](int stage) {  // profile only: every stage waited on both cards
    if (!opt_.profile) return;
    for (size_t c = 0; c < C; ++c) fab_.compute(c).wait();
    const auto now = std::chrono::steady_clock::now();
    stage_ms_[stage] += std::chrono::duration<double, std::milli>(now - t_mark).count();
    t_mark = now;
  };
  if (opt_.profile) {
    for (size_t c = 0; c < C; ++c) fab_.compute(c).wait();
    t_mark = std::chrono::steady_clock::now();
  }
  for (size_t c = 0; c < C; ++c) {
    Card &cd = cards_[c];
    auto &q = fab_.compute(c);
    q.memcpy(cd.rec, rec, static_cast<size_t>(ns) * k::kSegRec * 4);
    // DSpine: every card's bridge reads the anchors (before the fc sum: a host copy behind a queued mailbox wait can hold
    // the submitting thread until the peer's 1 s wait gives up, eager / profile passes)
    if (rb > 0 && cfg_.kind == DFlashConfig::Kind::dspine) q.memcpy(cd.anchors, anc, static_cast<size_t>(ns) * 4);
    if (rc > 0) {
      k::dense_gemm(q, rc, cd.feat_step + static_cast<size_t>(ctx_row0) * fcols_, cd.fc, cd.part);
      reduce(cd, q, rc, pc, &Card::t);
      k::rms_norm_plain(q, rc, H, cd.t, nullptr, cd.hnorm, eps, cd.tn);
    }
    if (rb > 0) {
      if (tgt_.gather) tgt_.gather(q, static_cast<int>(c), ids, rb, cd.res);  // the target's own gather (arch flint)
      else k::embed_gather(q, tgt_.embed[c], ids, rb, H, 1, cd.res, static_cast<int32_t>(tgt_.vocab));
    }
  }
  mark(0);
  const k::DfRope rope{nullptr, nullptr, static_cast<int>(cap_)};
  // gate | up + swiglu: the dense GEMM and the swiglu launch, or (int4 matrices) the W4 GEMM with swiglu in its epilogue
  auto gate_up = [&](sycl::queue &q, int rows, const bf16 *x, const Layer &ly, Card &cd) {
    if (ly.gate_up.is_w4()) {
      k::w4a16_gemm_rows_swiglu(q, rows, x, ly.gate_up.w4.w, ly.gate_up.w4.scales, cd.silu, cd.h, ipc_, H);
      return;
    }
    k::dense_gemm(q, rows, x, ly.gate_up.d, cd.gu);
    k::swiglu(q, rows, ipc_, cd.gu, cd.h);
  };
  // Stage-major: each stage is submitted for both cards before the next (a card's sum never waits on the peer's host
  // submission of the whole layer); profile marks sit between the stages.
  for (int l = 0; l < cfg_.layers; ++l) {
    const int pa = rb > 0 ? wire_parity() : 0, pm = rb > 0 ? wire_parity() : 0;
    auto each = [&](int stage, const std::function<void(Card &, const Layer &, sycl::queue &)> &fn) {
      for (size_t c = 0; c < C; ++c) fn(cards_[c], cards_[c].layers[static_cast<size_t>(l)], fab_.compute(c));
      mark(stage);
    };
    const int pn = cards_[0].layers[static_cast<size_t>(l)].aproj.n;
    if (rc > 0)  // the verified rows' context K / V
      each(1, [&](Card &cd, const Layer &ly, sycl::queue &q) {
        k::dense_gemm(q, rc, cd.tn, ly.kv, cd.ykv_c);
        k::df_prep(q, rc, ctx_rows, cd.rec, hq_, hkv_, nullptr, cd.ykv_c, ly.qn, ly.kn, eps, k::DfRope{cd.cos, cd.sin, rope.positions}, nullptr, nullptr, nullptr, ly.ring);
      });
    if (rb == 0) continue;
    if (cfg_.kind == DFlashConfig::Kind::dspine) {  // DSpine's layer (no convolution, a causal block) + its bridge
      const float beps = static_cast<float>(cfg_.bridge_eps);
      each(2, [&](Card &cd, const Layer &ly, sycl::queue &q) { k::rms_norm_plain(q, rb, H, cd.res, nullptr, ly.in_ln, eps, cd.xn); });
      each(3, [&](Card &cd, const Layer &ly, sycl::queue &q) {
        lm_gemm(q, rb, cd.xn, ly.q, cd.yq);
        k::dense_gemm(q, rb, cd.xn, ly.kv, cd.ykv_b);
      });
      each(4, [&](Card &cd, const Layer &ly, sycl::queue &q) {
        k::df_prep(q, rb, block_rows, cd.rec, hq_, hkv_, cd.yq, cd.ykv_b, ly.qn, ly.kn, eps, k::DfRope{cd.cos, cd.sin, rope.positions}, cd.qb, cd.kb, cd.vb, ly.ring);
        k::df_attn(q, rb, block_rows, cd.rec, hq_, hkv_, cd.qb, cd.kb, cd.vb, ly.ring, cfg_.window, cd.apart, cd.attn, true);
      });
      each(5, [&](Card &cd, const Layer &ly, sycl::queue &q) {
        lm_gemm(q, rb, cd.attn, ly.o, cd.part);
        reduce(cd, q, rb, pa, &Card::mix);
      });
      each(6, [&](Card &cd, const Layer &ly, sycl::queue &q) { k::rms_norm_plain(q, rb, H, cd.res, cd.mix, ly.post_ln, eps, cd.xn); });
      each(7, [&](Card &cd, const Layer &ly, sycl::queue &q) {
        gate_up(q, rb, cd.xn, ly, cd);
      });
      each(8, [&](Card &cd, const Layer &ly, sycl::queue &q) {
        lm_gemm(q, rb, cd.h, ly.down, cd.part);
        reduce(cd, q, rb, pm, &Card::mlp);
        // the bridge: raw = res + mlp -> codes -> the predecessor message -> res = raw + rms delta (rows past the anchor)
        k::ds_bridge_in(q, rb, H, cd.res, cd.mlp, beps, cd.brms, cd.xc);
        k::dense_gemm(q, rb, cd.xc, ly.bread, cd.bproj);
        k::ds_codes(q, rb, block_rows, cd.bproj, cd.anchors, codebook_, beps, cd.bcode);
        k::dense_gemm(q, rb, cd.bcode, cd.bpack, cd.bpacked);
        k::ds_message(q, rb, block_rows, cd.bpacked, cd.bbias, cd.bmsg);
        k::dense_gemm(q, rb, cd.bmsg, ly.bwrite, cd.part);
        k::ds_bridge_out(q, rb, block_rows, H, cd.res, cd.brms, cd.part);
      });
      continue;
    }
    // attention sublayer: norm, prepare conv, q | k | v, prep, attention, o + sum, finish conv
    each(2, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      k::rms_norm_plain(q, rb, H, cd.res, l > 0 ? cd.mlp : nullptr, ly.in_ln, eps, cd.xn);
      k::dense_gemm(q, rb, cd.xn, ly.aproj, cd.dyn);
      k::df_conv(q, rb, block_rows, H, cfg_.conv_group, cd.xn, cd.dyn, pn, 0, ly.abase, cd.xc);
    });
    each(3, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      lm_gemm(q, rb, cd.xc, ly.q, cd.yq);
      k::dense_gemm(q, rb, cd.xc, ly.kv, cd.ykv_b);
    });
    each(4, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      k::df_prep(q, rb, block_rows, cd.rec, hq_, hkv_, cd.yq, cd.ykv_b, ly.qn, ly.kn, eps, k::DfRope{cd.cos, cd.sin, rope.positions}, cd.qb, cd.kb, cd.vb, ly.ring);
      // is_causal (RadixArk's Qwen4 DFlash 2): block row j reads block rows 0..j; z-lab's checkpoints read the whole block
      k::df_attn(q, rb, block_rows, cd.rec, hq_, hkv_, cd.qb, cd.kb, cd.vb, ly.ring, cfg_.window, cd.apart, cd.attn, cfg_.causal,
                 ahead_mat(q, ly.o.w4.w, static_cast<size_t>(ly.o.w4.n) * ly.o.w4.k / 2, ahead_kb[1], false));
    });
    each(5, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      lm_gemm(q, rb, cd.attn, ly.o, cd.part);
      reduce(cd, q, rb, pa, &Card::mix, ahead_dense(q, ly.mproj));
      k::df_conv(q, rb, block_rows, H, cfg_.conv_group, cd.mix, cd.dyn, pn, 1, ly.abase + 2 * H, cd.xc);
    });
    // MLP sublayer
    each(6, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      k::rms_norm_plain(q, rb, H, cd.res, cd.xc, ly.post_ln, eps, cd.xn);
      k::dense_gemm(q, rb, cd.xn, ly.mproj, cd.dyn);
      k::df_conv(q, rb, block_rows, H, cfg_.conv_group, cd.xn, cd.dyn, pn, 0, ly.mbase, cd.xc);
    });
    each(7, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      gate_up(q, rb, cd.xc, ly, cd);
    });
    each(8, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      lm_gemm(q, rb, cd.h, ly.down, cd.part);
      reduce(cd, q, rb, pm, &Card::mix, l + 1 < cfg_.layers ? ahead_dense(q, cd.layers[static_cast<size_t>(l + 1)].aproj) : nullptr);
      k::df_conv(q, rb, block_rows, H, cfg_.conv_group, cd.mix, cd.dyn, pn, 1, ly.mbase + 2 * H, cd.mlp);
    });
  }
  if (rb > 0) {
    for (size_t c = 0; c < C; ++c) {
      Card &cd = cards_[c];
      auto &q = fab_.compute(c);
      k::rms_norm_plain(q, rb, H, cd.res, cfg_.kind == DFlashConfig::Kind::dspine ? nullptr : cd.mlp, cd.fnorm, eps, cd.hout);
      const LmMat &hw = head_w_.empty() ? tgt_.lm[c] : head_w_[c];
      lm_gemm(q, rb, cd.hout, hw, cd.logits);
      k::df_topk(q, cd.logits, hw.n, rb, hw.n, static_cast<int>(c) * hw.n, cd.topk_scratch, C > 1 ? &cd.tw : nullptr, cd.keys);
    }
    // card 0 selects only after both cards' merges are queued: a device-to-host copy can block the submitting thread
    // until its queue drains, and card 0's merge waits on card 1's list (a 1 s mailbox timeout per pass)
    Card &cd = cards_[0];
    auto &q = fab_.compute(0);
    q.memcpy(cd.noise, host_ + kNoiseOff, static_cast<size_t>(ns) * sizeof(k::DraftNoiseRec));  // read at replay
    if (cfg_.kind == DFlashConfig::Kind::dspine) {
      const k::DsTail tail{cd.res, H, eps, cd.brms, cd.bmsg};
      if (tree > 0)  // DSpine's best-first tree
        k::ds_tree(q, ns, block_rows, cd.keys, cd.bpacked, cd.tsv, cd.tg, cd.bbias, tail, sub_k_, sub_s0_, tree, static_cast<float>(opt_.tree_cut), cd.drafts,
                   static_cast<float>(1.0 / (opt_.tree_temp > 0 ? opt_.tree_temp : 1.5)),  // DSpine's auto 1.5
                   ds_tree_noise(opt_.tree_noise, cd.noise));
      else
        k::ds_select(q, ns, block_rows, cd.keys, cd.bpacked, cd.tsv, cd.tg, cd.bbias, tail, sub_k_, sub_s0_, cd.drafts, cd.noise);
    } else {
      k::dense_gemm(q, rb, cd.hout, cd.sel, cd.hp);
      q.memcpy(cd.anchors, anc, static_cast<size_t>(ns) * 4);
      const int vmap_n = static_cast<int>(vocab_map_h_.size());
      if (tree > 0)  // the best-first tree (its words in the drafts' buffers)
        k::df_tree(q, ns, block_rows, cd.keys, cd.hp, cfg_.sel_rank, cd.pred_cb, cd.succ_cb, cd.anchors, sub_k_, sub_s0_, tree, static_cast<float>(opt_.tree_cut), cd.drafts,
                   static_cast<float>(1.0 / (opt_.tree_temp > 0 ? opt_.tree_temp : 1.0)), vocab_map_d_, vmap_n,
                   df_tree_noise(opt_.tree_noise, cd.noise));  // DFlash 2's auto 1 + DICE coupled tree noise
      else
        k::df_select(q, ns, block_rows, cd.keys, cd.hp, cfg_.sel_rank, cd.pred_cb, cd.succ_cb, cd.anchors, sub_k_, sub_s0_, cd.drafts, cd.noise, vocab_map_d_, vmap_n);
    }
    const int tree_ints = tree >= k::kTreeRows ? k::kDfWideTreeInts : k::kDfTreeInts;
    q.memcpy(host_ + kDraftOff, cd.drafts, static_cast<size_t>(tree > 0 ? ns * tree_ints : ns * (block_rows - 1)) * 4);
    q.memcpy(host_ + kKeysOff, cd.keys, static_cast<size_t>(rb) * k::kDfTopK * 8);  // the drafts' confidences
  }
  mark(9);
}

std::vector<std::vector<int32_t>> DFlash::pass(const std::vector<Seg> &segs, int ctx_rows, int block_rows, int ctx_row0, int step_seqs) {
  const int ns = static_cast<int>(segs.size());
  if (ns < 1 || ns > k::kMaxSegs || ctx_rows < 0 || block_rows < 0 || block_rows == 1 || ctx_row0 < 0 || ctx_row0 + ns * ctx_rows > rows_ || ns * block_rows > rows_ ||
      block_rows > cfg_.block || (ctx_rows == 0 && block_rows == 0))
    throw std::invalid_argument("dflash: pass segments / rows");
  for (const auto &g : segs)
    if (g.slot < 0 || g.slot >= opt_.slots || g.ctx_p0 < 0 || g.ctx_p0 + ctx_rows > cap_ || (block_rows > 0 && (g.start < 1 || g.start + block_rows > cap_)))
      throw std::invalid_argument("dflash: pass slot / positions");
  const size_t C = cards_.size();
  const int rb = ns * block_rows;
  wait_ms_ = 0;
  if (opt_.ctx_defer > 0) {  // the deferred context
    if (block_rows == 0) {   // context only: stash the rows, no pass
      const auto t0 = std::chrono::steady_clock::now();
      defer(segs, ctx_rows, ctx_row0);
      ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return std::vector<std::vector<int32_t>>(static_cast<size_t>(ns));
    }
    // the block reads the ring below its start: the deferred rows first (this pass's own context rows rewrite from ctx_p0)
    for (const auto &g : segs) settle(g.slot, ctx_rows > 0 ? g.ctx_p0 : g.start);
  }
  for (size_t c = 0; c < C; ++c) fab_.compute(c).wait();  // the pinned words of the last pass are free
  const auto t0 = std::chrono::steady_clock::now();
  // A tree for one greedy sequence (DFlash 2's selector or DSpine's), or a tree per segment for steps of up to tree_seqs
  // sequences. Sampled segments draft the same tree (the engine walks it with the sampler's draws); with
  // DFlashOptions::tree_noise (DSpine) their tree scores also carry those draws. The tree holds at most the step's depth (block_rows - 1 drafts):
  // a best-first tree of that budget, not the preorder prefix of a larger one (several sequences draft shallower blocks).
  const bool wide_tree_ok = (cfg_.kind != DFlashConfig::Kind::dspine && ns == 1 && block_rows > k::kStepRows8 && opt_.tree_wide >= k::kTreeRows);
  const int tree = drafts_trees_at(std::max(ns, step_seqs)) && block_rows >= 2
                       ? (wide_tree_ok ? std::min(opt_.tree_wide, k::kWideTreeRows - 1)
                                       : std::min({block_rows > k::kStepRows8 ? opt_.tree_wide : opt_.tree, k::kTreeRows - 1, block_rows - 1}))
                       : 0;
  tree_par_.assign(static_cast<size_t>(ns), {});
  int32_t *ids = host_ + kIdsOff, *rec = host_ + kRecOff, *anc = host_ + kAnchorOff;
  std::memset(rec, 0, k::kMaxSegs * k::kSegRec * 4);
  auto *nz = reinterpret_cast<k::DraftNoiseRec *>(host_ + kNoiseOff);
  for (int i = 0; i < ns; ++i) {
    const Seg &g = segs[static_cast<size_t>(i)];
    nz[i] = static_cast<size_t>(g.slot) < noise_.size() ? noise_[static_cast<size_t>(g.slot)] : k::DraftNoiseRec{};
    int32_t *w = rec + i * k::kSegRec;
    w[k::kDfRecStart] = static_cast<int32_t>(g.start);
    w[k::kDfRecCtx] = static_cast<int32_t>(g.ctx_p0);
    w[k::kDfRecSlot] = g.slot;
    anc[i] = g.anchor;
    for (int r = 0; r < block_rows; ++r) ids[i * block_rows + r] = r == 0 ? g.anchor : static_cast<int32_t>(cfg_.mask_id);
  }
  if (opt_.profile || draft_graphs_off_) {  // eager pass: bypasses command-graph cache; submit() updates par_ directly
    submit(ns, ctx_rows, block_rows, ctx_row0, tree);
    if (opt_.profile) ++stage_passes_;
  } else {
    // One recorded graph per card per (segments, context rows, block rows, first context row, start parity); every
    // per-pass input is in the pinned words / device records.
    const GraphKey key{ns, ctx_rows, block_rows, ctx_row0, par_, tree};
    auto it = graphs_.find(key);
    bool ran_eager = false;
    if (it == graphs_.end()) {
      // Bounded: each pass graph holds ~10 MiB of device memory per card, and mixed concurrency with adaptive draft depths
      // keeps producing new keys (unbounded, multi-agent traffic filled 24 GB cards in 15-25 min). Every pass ends with
      // both cards drained (below), so an evicted graph is never in flight.
      static const size_t cap = [] {
        const char *e = std::getenv("XEN_DRAFT_GRAPHS");
        if (e && *e) return static_cast<size_t>(std::max(4, std::atoi(e)));
        // qwen35 decode step graphs (XEN_STEP_GRAPHS=1) share the same ~1 GiB per card: 72 pass graphs + 32 step graphs
        const char *sg = std::getenv("XEN_STEP_GRAPHS");
        return sg && sg[0] == '1' ? size_t{72} : size_t{96};
      }();
      auto evict_one = [&] {
        if (graphs_.empty()) return false;
        auto lru = graphs_.begin();
        for (auto g = graphs_.begin(); g != graphs_.end(); ++g)
          if (g->second.used < lru->second.used) lru = g;
        graphs_.erase(lru);
        ++graphs_evicted_;
        return true;
      };
      while (graphs_.size() >= cap) {
        const bool first_cap = graphs_evicted_ == 0;
        evict_one();
        if (first_cap)
          std::fprintf(stderr, "dflash: pass graphs at the cap of %zu (XEN_DRAFT_GRAPHS): the least recently used is evicted from now on\n", cap);
      }
      // VRAM headroom budget (matching Model::graph_room): stop DFlash graphs from pushing active lent KV BOs into TTM
      // eviction when free VRAM drops below opt_.graph_room_mib.
      static const bool rec_log = util::env_flag("XEN_GRAPH_LOG");
      if (opt_.vram_free_mib && opt_.graph_room_mib > 0 && !graphs_.empty()) {
        const double f0 = opt_.vram_free_mib();
        if (f0 >= opt_.graph_room_mib * 1.5 && graph_keep_ > 0) {
          // VRAM recovered comfortably above budget (e.g. desktop/KV release): clear the low-watermark ratchet.
          graph_keep_ = -1;
        } else if (f0 >= 0 && f0 < opt_.graph_room_mib) {
          const int alive = static_cast<int>(graphs_.size());
          const bool first = graph_keep_ < 0;
          if (first) graph_keep_ = std::max(4, alive * 3 / 4);
          const int want = alive > graph_keep_ ? std::min(2, alive - graph_keep_ + 1) : alive == graph_keep_ ? 1 : 0;
          int n = 0;
          while (n < want && evict_one()) ++n;
          if (first && n > 0)
            std::fprintf(stderr, "dflash: pass graphs: below %.0f MiB of free VRAM (%.0f) with %d graphs: new graphs replace LRU, %d kept\n",
                         opt_.graph_room_mib, f0, alive, graph_keep_);
          else if (rec_log && n > 0)
            std::fprintf(stderr, "dflash-graph-evict %d, %zu alive, %.0f MiB free\n", n, graphs_.size(), f0);
        }
      }
      auto try_record = [&]() -> bool {
        namespace sx = sycl::ext::oneapi::experimental;
        const auto tr = std::chrono::steady_clock::now();
        std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
        for (size_t c = 0; c < C; ++c) g.emplace_back(fab_.compute(c).get_context(), fab_.compute(c).get_device());
        const int p0 = par_;
        size_t rec = 0;
        try {
          for (; rec < C; ++rec) g[rec].begin_recording(fab_.compute(rec));
          submit(ns, ctx_rows, block_rows, ctx_row0, tree);
        } catch (...) {
          for (size_t c = 0; c < rec; ++c) {
            try {
              g[c].end_recording();
            } catch (...) {
            }
          }
          par_ = p0;
          throw;
        }
        for (size_t c = 0; c < C; ++c) g[c].end_recording();
        Graph e;
        e.end_par = par_;
        par_ = p0;
        try {
          for (size_t c = 0; c < C; ++c) e.exec.push_back(g[c].finalize());
        } catch (const std::exception &) {
          return false;
        }
        it = graphs_.emplace(key, std::move(e)).first;
        ++graphs_n_;
        const double rec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
        graphs_ms_ += rec_ms;
        // XEN_GRAPH_LOG=1: every pass graph recorded (a recording while serving costs about a pass or more)
        if (rec_log)
          std::fprintf(stderr, "dflash-graph-record at %.1f segs %d ctx %d block %d row0 %d par %d tree %d took %.1f ms (alive %zu, recorded %d, evicted %lld)\n",
                       std::chrono::duration<double, std::milli>(tr.time_since_epoch()).count(), ns, ctx_rows, block_rows, ctx_row0, p0, tree, rec_ms, graphs_.size(),
                       graphs_n_, static_cast<long long>(graphs_evicted_));
        return true;
      };
      if (!try_record()) {
        // Recording failed (likely tight VRAM): evict all cached pass graphs and retry once, then fall back to eager.
        const int alive = static_cast<int>(graphs_.size());
        graphs_evicted_ += alive;
        graphs_.clear();
        if (alive > 0) {
          const int base = graph_keep_ > 0 ? std::min(graph_keep_, alive) : alive;
          graph_keep_ = std::max(4, base * 3 / 4);
        }
        if (!try_record()) {
          if (graphs_eager_++ == 0)
            std::fprintf(stderr, "dflash: pass graph finalize failed after evicting %d graphs; this pass runs without a graph\n", alive);
          submit(ns, ctx_rows, block_rows, ctx_row0, tree);
          ran_eager = true;
        }
      }
    }
    if (!ran_eager) {
      it->second.used = ++graph_tick_;
      // both cards' graphs in flight together: the mailbox waits inside pair up across the cards
      for (size_t c = 0; c < C; ++c) fab_.compute(c).ext_oneapi_graph(it->second.exec[c]);
      par_ = it->second.end_par;
    }
  }
  const auto tw = std::chrono::steady_clock::now();
  for (size_t c = 0; c < C; ++c) fab_.compute(c).wait_and_throw();
  wait_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
  std::vector<std::vector<int32_t>> out(static_cast<size_t>(ns));
  if (keep_probs_ && rb > 0 && probs_.empty()) probs_.resize(static_cast<size_t>(opt_.slots));
  if (rb > 0 && tree > 0) {  // the tree's nodes (join order) as verify rows (preorder), per segment
    for (int s = 0; s < ns; ++s) {
      if (keep_probs_) probs_[static_cast<size_t>(segs[static_cast<size_t>(s)].slot)].clear();
      const bool wide = tree >= k::kTreeRows;
      const int tree_kN = wide ? k::kWideTreeRows : k::kTreeRows;
      const int tree_ints = wide ? k::kDfWideTreeInts : k::kDfTreeInts;
      const int32_t *w = host_ + kDraftOff + s * tree_ints;
      const int n = std::clamp(w[0], 0, tree_kN - 1);
      int jpar[k::kWideTreeRows] = {-1}, node[k::kWideTreeRows] = {}, par[k::kWideTreeRows] = {};
      for (int i = 1; i <= n; ++i) jpar[i] = w[tree_kN + i];
      if (wide) k::tree_preorder_n<k::kWideTreeRows>(jpar, n + 1, node, par);
      else k::tree_preorder(jpar, n + 1, node, par);
      tree_par_[static_cast<size_t>(s)].assign(par, par + n + 1);
      for (int r = 1; r <= n; ++r) out[static_cast<size_t>(s)].push_back(w[node[r]]);
    }
  } else if (rb > 0)
    for (int i = 0; i < ns; ++i) {
      auto &o = out[static_cast<size_t>(i)];
      o.assign(host_ + kDraftOff + i * (block_rows - 1), host_ + kDraftOff + (i + 1) * (block_rows - 1));
      if (keep_probs_) {  // the drafts' probabilities (draft_probs), before a cut below shortens the drafts
        std::vector<double> p;
        probs_of(o, i * block_rows, p);
        probs_[static_cast<size_t>(segs[static_cast<size_t>(i)].slot)].assign(p.begin(), p.end());
      }
      // one sequence only: a step of several shares its rows (the shortest segment sets them for all)
      if (opt_.conf_cut > 0 && ns == 1) o.resize(static_cast<size_t>(confident(o, i * block_rows)));
    }
  ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

void DFlash::prefill_ctx(int m, int64_t pos0, int slot, const std::vector<Lend> &lend, int parity, int row0) {
  if (m < 1 || row0 < 0 || row0 + m > opt_.prefill_rows || pos0 < 0 || pos0 + m > cap_ || slot < 0 || slot >= opt_.slots)
    throw std::invalid_argument("dflash: prefill rows");
  settle(slot, pos0);  // the slot's deferred rows below the chunk first
  const int skip = std::max(0, m - ring_);  // a chunk longer than the ring: only its last rows go there (one launch, a slot once)
  const int H = cfg_.hidden;
  const float eps = static_cast<float>(cfg_.eps);
  // Stage-major over the cards: every card's fc and sum are queued before any card's later work. A sum waits on the
  // device for the peer card's partial, so a host wait after card 0's sum but before card 1's fc (pf_dense's oneDNN
  // route checks a new shape with a read-back and frees a scratch: both wait for the queue) would stall card 0 until the
  // sum's bounded wait gives up and leave a wrong context sum.
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &cd = cards_[c];
    auto &q = fab_.compute(c);
    // the record from kernel arguments: no pinned words a later chunk could rewrite before the copy runs (the 27B waits
    // after every chunk; qwen38's next chunk may be submitted before this one ran)
    k::df_rec_set(q, cd.pf_rec, pos0 + skip, slot);
    k::pf_dense(q, m, cd.fc, cd.feat_pf + static_cast<size_t>(row0) * fcols_, fcols_, k::PfOut{lend[c].part, nullptr, H});
  }
  if (cards_.size() > 1 && ctx_reduce && ctx_reduce(m)) {
  } else if (cards_.size() > 1 && lend[0].split != nullptr) {
    const size_t C = cards_.size();
    sycl::queue *qs[k::kWireCardsMax] = {};
    const float *parts[k::kWireCardsMax] = {};
    bf16 *ts[k::kWireCardsMax] = {};
    k::PairSplit sps[k::kWireCardsMax] = {};
    for (size_t c = 0; c < C; ++c) {
      if (!lend[c].split || lend[c].split_seq != lend[0].split_seq)
        throw std::invalid_argument("dflash: prefill_ctx requires uniform split descriptors and split_seq across cards");
      qs[c] = &fab_.compute(c);
      parts[c] = lend[c].part;
      ts[c] = lend[c].t;
      sps[c] = *lend[c].split;
    }
    k::pair_split_rows(qs, m, H, parts, ts, sps, lend[0].split_seq);
  } else {
    for (size_t c = 0; c < cards_.size(); ++c) k::pair_reduce_rows(fab_.compute(c), m, H, lend[c].part, lend[c].wire, parity, lend[c].t);
  }
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &cd = cards_[c];
    const Lend &b = lend[c];
    auto &q = fab_.compute(c);
    k::rms_norm_plain(q, m, H, b.t, nullptr, cd.hnorm, eps, b.tn);
    const k::DfRope rp{cd.cos, cd.sin, static_cast<int>(cap_)};
    for (const Layer &ly : cd.layers) {
      k::pf_dense(q, m - skip, ly.kv, b.tn + static_cast<size_t>(skip) * H, H, k::PfOut{b.ykv, nullptr, ly.kv.n});
      k::df_prep(q, m - skip, 0, cd.pf_rec, hq_, hkv_, nullptr, b.ykv, ly.qn, ly.kn, eps, rp, nullptr, nullptr, nullptr, ly.ring);
    }
  }
}

void DFlash::save_step_features(int rows) {
  if (rows < 1 || rows > rows_) throw std::invalid_argument("dflash: save_step_features rows");
  const size_t n = static_cast<size_t>(rows) * fcols_;
  for (size_t c = 0; c < cards_.size(); ++c) {
    // copy kernel, not d2d q.memcpy: stage_step_features (df_rows_gather) right behind reads feat_save and
    // overwrites feat_step (a d2d memcpy was seen overtaken on B60 / L0 v2)
    auto *dst = reinterpret_cast<uint16_t *>(cards_[c].feat_save);
    const auto *src = reinterpret_cast<const uint16_t *>(cards_[c].feat_step);
    fab_.compute(c).parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { dst[i] = src[i]; });
  }
}

void DFlash::stage_step_features(const int (&map)[kRows], int n) {
  for (size_t c = 0; c < cards_.size(); ++c) k::df_rows_gather(fab_.compute(c), n, fcols_, cards_[c].feat_save, cards_[c].feat_step, map);
}

void DFlash::set_noise(int slot, uint64_t key, uint64_t pos, float inv_t) {
  if (slot < 0 || slot >= opt_.slots) return;
  if (noise_.size() != static_cast<size_t>(opt_.slots)) noise_.assign(static_cast<size_t>(opt_.slots), k::DraftNoiseRec{});
  auto &r = noise_[static_cast<size_t>(slot)];
  r.key = key, r.pos = pos, r.inv_t = inv_t;
}

// How many of a segment's drafts to keep: the chain of their confidences (each draft's softmax probability among its
// block row's top-16 logits; draft j comes from block row j + 1) stays >= conf_cut.
int DFlash::confident(const std::vector<int32_t> &drafts, int row0) const {
  std::vector<double> p;
  probs_of(drafts, row0, p);
  double run = 1;
  for (size_t j = 0; j < p.size(); ++j) {
    run *= p[j];
    if (run < opt_.conf_cut) return static_cast<int>(j);
  }
  return static_cast<int>(drafts.size());
}

void DFlash::probs_of(const std::vector<int32_t> &drafts, int row0, std::vector<double> &out) const {
  const auto *keys = reinterpret_cast<const uint64_t *>(host_ + kKeysOff);
  out.resize(drafts.size());
  for (size_t j = 0; j < drafts.size(); ++j) {
    const uint64_t *kr = keys + (static_cast<size_t>(row0) + j + 1) * k::kDfTopK;
    double mx = -1e30, se = 0, sel = -1e30;
    for (int b = 0; b < k::kDfTopK; ++b) mx = std::max(mx, static_cast<double>(k::df_key_value(kr[b])));
    for (int b = 0; b < k::kDfTopK; ++b) {
      const double v = k::df_key_value(kr[b]);
      se += std::exp(v - mx);
      int64_t t = k::df_key_index(kr[b]);
      if (!vocab_map_h_.empty()) t = vocab_map_h_[(t >= 0 && t < static_cast<int64_t>(vocab_map_h_.size())) ? static_cast<size_t>(t) : 0];
      else if (sub_k_ > 0 && t >= sub_k_) t = t - sub_k_ + sub_s0_;
      if (t == drafts[j]) sel = v;
    }
    out[j] = sel > -1e29 ? std::exp(sel - mx) / se : 0.0;
  }
}

// ---- the deferred context ----
// A context-only pass's rows (the verified rows of a step without drafts) are stashed per slot; the ring sees them at
// the next settle(), as one many-row pass (fc, sum, norm, five kv projections, ring writes: prefill_ctx's kernels).
// Rows of a later step that start inside the stashed rows replace the rows from there on (a step rewrites the
// positions its last verify rejected), as the passes would have in order.
void DFlash::defer(const std::vector<Seg> &segs, int ctx_rows, int ctx_row0) {
  const int ns = static_cast<int>(segs.size()), B = opt_.ctx_defer;
  if (ctx_rows < 1) return;
  if (ctx_rows > B) throw std::invalid_argument("dflash: context rows past the deferred backlog");
  if (pend_.empty()) pend_.resize(static_cast<size_t>(opt_.slots));
  int64_t dst[k::kMaxSegs] = {};
  for (int i = 0; i < ns; ++i) {
    const Seg &g = segs[static_cast<size_t>(i)];
    Pend &p = pend_[static_cast<size_t>(g.slot)];
    if (p.n > 0 && (g.ctx_p0 < p.p0 || g.ctx_p0 > p.p0 + p.n)) settle(g.slot, g.ctx_p0);  // not a continuation
    if (p.n == 0) p.p0 = g.ctx_p0;
    int keep = static_cast<int>(g.ctx_p0 - p.p0);
    if (keep + ctx_rows > B) {  // full: the rows before these into the ring now
      settle(g.slot, g.ctx_p0);
      p.p0 = g.ctx_p0;
      keep = 0;
    }
    dst[i] = static_cast<int64_t>(g.slot) * B + keep;
    p.n = keep + ctx_rows;
  }
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &cd = cards_[c];
    k::df_ctx_stash(fab_.compute(c), ns, ctx_rows, fcols_, cd.feat_step + static_cast<size_t>(ctx_row0) * fcols_, cd.backlog, dst);
  }
}

void DFlash::settle(int slot, int64_t pos) {
  if (pend_.empty() || slot < 0 || slot >= opt_.slots) return;
  Pend &p = pend_[static_cast<size_t>(slot)];
  if (p.n == 0) return;
  const int64_t keep = std::clamp<int64_t>(pos - p.p0, 0, p.n);
  if (keep > 0) flush(slot, static_cast<int>(keep));
  p.n = 0;
}

void DFlash::flush(int slot, int m) {
  const int H = cfg_.hidden;
  const float eps = static_cast<float>(cfg_.eps);
  const int par = fl_par_;
  fl_par_ ^= 1;
  const int64_t p0 = pend_[static_cast<size_t>(slot)].p0;
  // stage-major over the cards, as prefill_ctx (no host wait between a card's sum and its peer's fc)
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &cd = cards_[c];
    auto &q = fab_.compute(c);
    k::df_rec_set(q, cd.fl_rec + static_cast<size_t>(slot) * k::kSegRec, p0, slot);
    const bf16 *feat = cd.backlog + static_cast<size_t>(slot) * opt_.ctx_defer * fcols_;
    k::pf_dense(q, m, cd.fc, feat, fcols_, k::PfOut{cd.fl_part, nullptr, H});
  }
  for (size_t c = 0; c < cards_.size(); ++c)
    k::pair_reduce_rows(fab_.compute(c), m, H, cards_[c].fl_part, cards_.size() > 1 ? &cards_[c].fl_wire : nullptr, par, cards_[c].fl_t);
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &cd = cards_[c];
    auto &q = fab_.compute(c);
    int32_t *rec = cd.fl_rec + static_cast<size_t>(slot) * k::kSegRec;
    k::rms_norm_plain(q, m, H, cd.fl_t, nullptr, cd.hnorm, eps, cd.fl_tn);
    const k::DfRope rp{cd.cos, cd.sin, static_cast<int>(cap_)};
    for (const Layer &ly : cd.layers) {
      k::pf_dense(q, m, ly.kv, cd.fl_tn, H, k::PfOut{cd.fl_ykv, nullptr, ly.kv.n});
      k::df_prep(q, m, 0, rec, hq_, hkv_, nullptr, cd.fl_ykv, ly.qn, ly.kn, eps, rp, nullptr, nullptr, nullptr, ly.ring);
    }
  }
  ++flushes_;
}

void DFlash::set_wire_bf16(bool on) {
  if (on == wire_bf16_ && !(on && wire_i8_)) return;
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();  // no recorded pass in flight
  graphs_.clear();
  wire_bf16_ = on;
  if (on && wire_i8_) {
    wire_i8_ = false;
    for (size_t c = 0; c < cards_.size(); ++c) cards_[c].wire.i8 = false;
  }
  const size_t C = cards_.size();
  const int H = cfg_.hidden;
  const bool need_stage = on && C == k::kWireCardsMax && !fab_.host_staged();
  for (size_t c = 0; c < C; ++c) {
    Card &cd = cards_[c];
    cd.wire.bf16 = on;
    if (C == k::kWireCardsMax) {
      cd.own_wire.bf16 = on;
      if (need_stage && !cd.own_wire.copy.stage) {
        const size_t bytes = static_cast<size_t>(k::kPairRows) * static_cast<size_t>(H) * sizeof(bf16);
        auto *st = static_cast<bf16 *>(fab_.alloc(c, bytes));
        cd.mem.push_back(st);
        bytes_[c] += bytes;
        fab_.compute(c).memset(st, 0, bytes).wait();
        cd.own_wire.copy.stage = st;
      }
    }
    if (cd.fl_wire.inbox) cd.fl_wire.bf16 = on;
  }
}

void DFlash::set_wire_i8(bool on) {
  if (cards_.size() != 2 || (on == wire_i8_ && !(on && wire_bf16_))) return;
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();  // no recorded pass in flight
  graphs_.clear();
  wire_i8_ = on;
  if (on) wire_bf16_ = false;
  for (size_t c = 0; c < cards_.size(); ++c) {
    cards_[c].wire.i8 = on;
    if (on) cards_[c].wire.bf16 = false;
  }
}

uint32_t DFlash::wire_error() {
  uint32_t e = 0;
  for (size_t c = 0; c < cards_.size(); ++c) {
    uint32_t v = 0;
    uint32_t v2[2] = {0, 0};
    fab_.compute(c).memcpy(v2, cards_[c].wire.error, 8).wait();
    v = (v2[0] ? 1u : 0u) | (v2[1] ? 2u : 0u);
    e |= v;
  }
  return e;
}

void DFlash::wire_reset() {
  const int C = static_cast<int>(cards_.size());
  for (int c = 0; c < C; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  if (C < 2) return;
  const int H = cfg_.hidden;
  for (int c = 0; c < C; ++c) {
    Card &cd = cards_[static_cast<size_t>(c)];
    sycl::queue &q = fab_.compute(static_cast<size_t>(c));
    k::pair_wire_init(q, H, cd.wire.inbox, C).wait();
    if (C == 4 && cd.wire.quad.hop1_inbox[static_cast<size_t>(c)]) k::pair_wire_init(q, H, cd.wire.quad.hop1_inbox[static_cast<size_t>(c)], 2).wait();
    k::df_topk_wire_init(q, cd.tw.inbox, C == 4 ? k::kDfTopkWireWords4 : k::kDfTopkWireWords).wait();
    if (cd.tw.hop1_inbox) k::df_topk_wire_init(q, cd.tw.hop1_inbox, k::kDfTopkWireWords).wait();
    if (cd.fl_wire.inbox) k::pair_rows_wire_init(q, opt_.ctx_defer, H, cd.fl_wire.inbox, C).wait();
    q.memset(cd.wire.error, 0, 64).wait();
  }
}

std::vector<uint16_t> DFlash::read_hidden(int rows) {
  std::vector<uint16_t> v(static_cast<size_t>(rows) * cfg_.hidden);
  fab_.compute(0).memcpy(v.data(), cards_[0].hout, v.size() * 2).wait();
  return v;
}

std::vector<uint64_t> DFlash::read_keys(int rows) {
  std::vector<uint64_t> v(static_cast<size_t>(rows) * k::kDfTopK);
  fab_.compute(0).memcpy(v.data(), cards_[0].keys, v.size() * 8).wait();
  return v;
}

std::vector<float> DFlash::read_hp(int rows) {
  std::vector<float> v(static_cast<size_t>(rows) * cfg_.sel_rank);
  fab_.compute(0).memcpy(v.data(), cards_[0].hp, v.size() * 4).wait();
  return v;
}

size_t DFlash::ring_slot_bytes(int c) const {
  return cards_[static_cast<size_t>(c)].layers.size() * 2 * static_cast<size_t>(ring_) * hkv_ * k::kDfDim * 2;
}

std::vector<std::pair<void *, size_t>> DFlash::ring_pieces(int c, int slot) const {
  const size_t n = static_cast<size_t>(ring_) * hkv_ * k::kDfDim;
  std::vector<std::pair<void *, size_t>> v;
  for (const auto &ly : cards_[static_cast<size_t>(c)].layers)
    for (bf16 *r : {ly.ring.k, ly.ring.v}) v.push_back({r + static_cast<size_t>(slot) * n, n * 2});
  return v;
}

void DFlash::ring_copy(int c, sycl::queue &q, int slot, void *host, bool save) const {
  const size_t n = static_cast<size_t>(ring_) * hkv_ * k::kDfDim;  // elements of one slot's ring of one layer
  auto *h = static_cast<bf16 *>(host);
  for (const auto &ly : cards_[static_cast<size_t>(c)].layers)
    for (bf16 *r : {ly.ring.k, ly.ring.v}) {
      bf16 *d = r + static_cast<size_t>(slot) * n;
      if (save) q.memcpy(h, d, n * 2);
      else q.memcpy(d, h, n * 2);
      h += n;
    }
}

std::vector<uint16_t> DFlash::read_ring(int c, int layer, int slot, bool v) {
  settle(slot, std::numeric_limits<int64_t>::max());  // the deferred rows first
  const auto &ly = cards_[static_cast<size_t>(c)].layers.at(static_cast<size_t>(layer));
  const size_t n = static_cast<size_t>(ring_) * hkv_ * k::kDfDim;
  std::vector<uint16_t> out(n);
  fab_.compute(static_cast<size_t>(c)).memcpy(out.data(), (v ? ly.ring.v : ly.ring.k) + static_cast<size_t>(slot) * n, n * 2).wait();
  return out;
}

}  // namespace xenithium::arch
