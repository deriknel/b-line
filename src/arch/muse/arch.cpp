// Xenithium · muse arch: the engine's Arch for Muse-Glimmer-1.5-30B (text only, B-Line dense W4 ct_zp g32 pack).
// Changed in 2026 by nxtlvltech: new file for the GPU/engine path (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/muse/arch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

#include "xenithium/arch/muse/config.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"

namespace xenithium::arch::muse {

namespace {

using model::Component;
using model::DType;
using model::ModelConfig;


constexpr const char *kPrefix = "model.language_model.";
constexpr const char *kLayerNorms[4] = {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"};

std::string L(int layer, std::string_view rest) { return std::string(kPrefix) + "layers." + std::to_string(layer) + "." + std::string(rest); }
std::string T(std::string_view rest) { return std::string(kPrefix) + std::string(rest); }

bool eat(std::string_view &s, std::string_view p) {
  if (s.substr(0, p.size()) != p) return false;
  s.remove_prefix(p.size());
  return true;
}
int eat_int(std::string_view &s) {
  int v = 0;
  size_t i = 0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
  if (i == 0) return -1;
  s.remove_prefix(i);
  return v;
}

class Muse final : public model::Arch {
 public:
  explicit Muse(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "muse"; }

  std::string describe() const override {
    std::ostringstream o;
    o << "muse (Muse-Glimmer-1.5-30B, HF muse_glimmer, text only): " << c_.layers << " layers, hidden " << c_.hidden << ", vocab " << c_.vocab << "\n"
      << "  attention: " << c_.heads << " q / " << c_.kv_heads << " kv heads x " << c_.head_dim << " (group " << c_.heads / c_.kv_heads
      << "), gated (separate gate_proj), per-head scaleless RMSNorm on Q (x " << c_.qk_scale << ") and K, SwiGLU " << c_.intermediate << "\n"
      << "  pattern: " << c_.n_local << " sliding (window " << c_.sliding_window << ", RoPE theta " << c_.rope_theta << ") + " << c_.n_global
      << " full causal NoPE layers; centered (1 + w) layer norms, plain final norm, weight-less embedding norm\n"
      << "  weights: dense W4 ct_zp g32 (w = (q - z) x s, group 32; embedding and lm_head 4-bit too), norms BF16; logits: 20 tanh(x * "
      << c_.output_multiplier << " / 20)";
    return o.str();
  }

  model::TensorRole classify(std::string_view name) const override {
    model::TensorRole r;
    std::string_view s = name;
    if (eat(s, "lm_head.")) return {Component::lm_head, -1, -1};
    if (!eat(s, kPrefix)) return r;
    if (eat(s, "embed_tokens.")) return {Component::embedding, -1, -1};
    if (eat(s, "norm.")) return {Component::norm, -1, -1};
    if (!eat(s, "layers.")) return r;
    r.layer = eat_int(s);
    if (r.layer < 0 || !eat(s, ".")) return {Component::other, -1, -1};
    if (eat(s, "mlp.")) r.comp = Component::dense_mlp;
    else if (eat(s, "self_attn.")) r.comp = Component::attention;
    else if (eat(s, "input_layernorm.") || eat(s, "post_attention_layernorm.") || eat(s, "pre_feedforward_layernorm.") ||
             eat(s, "post_feedforward_layernorm."))
      r.comp = Component::norm;
    return r;
  }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *warnings) const override {
    std::vector<std::string> bad;
    auto fmt = [](const std::vector<int64_t> &v) {
      std::string s = "[";
      for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
      return s + "]";
    };
    auto want = [&](const std::string &name, std::initializer_list<DType> dts, std::vector<int64_t> shape) {
      const model::TensorInfo *t = ck.find(name);
      if (!t) {
        bad.push_back("missing " + name);
        return;
      }
      bool dt_ok = false;
      for (DType d : dts) dt_ok |= t->dtype == d;
      if (!dt_ok || t->shape != shape)
        bad.push_back(name + ": " + t->dtype_str + " " + fmt(t->shape) + ", want " + std::string(model::dtype_name(*dts.begin())) + " " + fmt(shape));
    };
    // Dense W4 ct_zp g32: codes [n][k/8], scales F16 [n][k/32], zero points I32 [n/8][k/32], shape I32 [2].
    auto want_w4 = [&](const std::string &module, int64_t n, int64_t k) {
      want(module + ".weight_packed", {DType::i32}, {n, k / 8});
      want(module + ".weight_scale", {DType::f16}, {n, k / 32});
      want(module + ".weight_zero_point", {DType::i32}, {n / 8, k / 32});
      want(module + ".weight_shape", {DType::i32}, {2});
    };
    const int64_t H = c_.hidden, I = c_.intermediate, QD = static_cast<int64_t>(c_.heads) * c_.head_dim, KD = static_cast<int64_t>(c_.kv_heads) * c_.head_dim;
    want_w4("lm_head", c_.vocab, H);
    want_w4(T("embed_tokens"), c_.vocab, H);
    want(T("norm.weight"), {DType::bf16}, {H});
    for (int l = 0; l < c_.layers; ++l) {
      for (const char *n : kLayerNorms) want(L(l, std::string(n) + ".weight"), {DType::bf16}, {H});
      want_w4(L(l, "self_attn.q_proj"), QD, H);
      want_w4(L(l, "self_attn.k_proj"), KD, H);
      want_w4(L(l, "self_attn.v_proj"), KD, H);
      want_w4(L(l, "self_attn.gate_proj"), QD, H);
      want_w4(L(l, "self_attn.o_proj"), H, QD);
      want_w4(L(l, "mlp.gate_proj"), I, H);
      want_w4(L(l, "mlp.up_proj"), I, H);
      want_w4(L(l, "mlp.down_proj"), H, I);
    }
    size_t other = 0;
    std::map<std::string, int> other_names;
    for (const auto &t : ck.tensors())
      if (classify(t.name).comp == Component::other) {
        ++other;
        if (other_names.size() < 8) other_names[t.name] = 1;
      }
    if (warnings) {
      warnings->push_back("dense W4 ct_zp g32: w = (q - z) x s per (row, 32-k group); embedding and lm_head 4-bit");
      warnings->push_back("text-only: the vision tower and the DFlash-2 drafter are not read");
    }
    for (const auto &kv : other_names) bad.push_back("unclassified tensor " + kv.first);
    if (other > other_names.size()) bad.push_back("... " + std::to_string(other - other_names.size()) + " more unclassified");
    return bad;
  }

  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override;

  // Placement: single card (TP1) for now: every W4 matrix whole on the card, embedding replicated, lm_head by row
  // (whole on 1 card); norms replicated. The four names per W4 module are the pack's.
  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    using S = model::DenseSpec;
    const bool need_col = (p.force_col_split || p.kv_bytes == 1 || p.kv_v4 || p.seqs > 1 ||
                           muse_kv_host_env_on(std::getenv("XEN_MUSE_KV_HOST")));
    const bool row_split = resolve_muse_tp2_row_policy(p.cards, need_col, std::getenv("XEN_MUSE_TP2_ROW")).row_split;
    std::vector<S> out;
    auto add = [&](std::string name, S::Split split, S::Store store, Component comp, int layer, std::string key) {
      if (!ck.find(name)) throw std::runtime_error("muse dense plan: missing " + name);
      S sp;
      sp.name = std::move(name);
      sp.key = std::move(key);
      sp.split = split;
      if (row_split && split != S::Split::host) sp.split = S::Split::replicate;  // TP2 row split: full weights on each card
      sp.store = store;
      if (store == S::Store::w4) {
        sp.w4_layout = S::W4Layout::ct_zp;
        sp.w4_group = 32;
      }
      sp.comp = comp;
      sp.layer = layer;
      out.push_back(std::move(sp));
    };
    auto append = [&](std::vector<std::string> names) {
      for (const auto &n : names)
        if (!ck.find(n)) throw std::runtime_error("muse dense plan: missing " + n);
      out.back().append = std::move(names);
    };
    auto packed = [](const std::string &module) { return module + ".weight_packed"; };
    auto qblks = [](const std::string &module) { return module + ".qblocks"; };
    const bool is_mix = ck.find(qblks(T("embed_tokens"))) != nullptr || ck.find(qblks("lm_head")) != nullptr ||
                        (c_.layers > 0 && ck.find(qblks(L(0, "self_attn.q_proj"))) != nullptr);
    auto add_w4_opt = [&](const std::string &mod, S::Split split, Component comp, int layer, std::string key) {
      if (is_mix && !ck.find(packed(mod))) return;
      add(packed(mod), split, S::Store::w4, comp, layer, std::move(key));
    };
    const auto R = S::Store::raw;
    add_w4_opt(T("embed_tokens"), S::Split::replicate, Component::embedding, -1, "embed");
    add_w4_opt("lm_head", row_split ? S::Split::replicate : S::Split::rows, Component::lm_head, -1, "lm_head");
    add(T("norm.weight"), S::Split::replicate, R, Component::norm, -1, "final_norm");
    for (int l = 0; l < c_.layers; ++l) {
      const std::string P = "l" + std::to_string(l) + ".";
      add(L(l, "input_layernorm.weight"), S::Split::replicate, R, Component::norm, l, P + "in");
      add(L(l, "post_attention_layernorm.weight"), S::Split::replicate, R, Component::norm, l, P + "post_attn");
      add(L(l, "pre_feedforward_layernorm.weight"), S::Split::replicate, R, Component::norm, l, P + "pre_ffn");
      add(L(l, "post_feedforward_layernorm.weight"), S::Split::replicate, R, Component::norm, l, P + "post_ffn");
      add_w4_opt(L(l, "self_attn.q_proj"), S::Split::rows, Component::attention, l, P + "q");
      add_w4_opt(L(l, "self_attn.k_proj"), S::Split::rows, Component::attention, l, P + "k");
      add_w4_opt(L(l, "self_attn.v_proj"), S::Split::rows, Component::attention, l, P + "v");
      add_w4_opt(L(l, "self_attn.gate_proj"), S::Split::rows, Component::attention, l, P + "gate");
      add_w4_opt(L(l, "self_attn.o_proj"), S::Split::cols, Component::attention, l, P + "o");
      if (!is_mix || ck.find(packed(L(l, "mlp.gate_proj")))) {
        add(packed(L(l, "mlp.gate_proj")), S::Split::rows, S::Store::w4, Component::dense_mlp, l, P + "mlp_gu");  // [gate | up]
        append({packed(L(l, "mlp.up_proj"))});
      }
      add_w4_opt(L(l, "mlp.down_proj"), S::Split::cols, Component::dense_mlp, l, P + "mlp_down");
    }
    return out;
  }

 private:
  Config c_;
};

model::Budget Muse::budget(const model::Checkpoint &ck, const model::DeployParams &p) const {
  if (p.cards != 1 && p.cards != 2 && p.cards != 4)
    throw std::runtime_error("muse budget: the engine runtime serves 1, 2, or 4 cards (TP1/TP2/TP4)");
  if (p.cards > 1 && (c_.heads % p.cards || (c_.kv_heads % p.cards && p.cards % c_.kv_heads)))
    throw std::runtime_error("muse budget: head counts do not split over " + std::to_string(p.cards) + " cards");
  if (p.kv_bytes != 1 && p.kv_bytes != 2) throw std::runtime_error("muse budget: kv_bytes must be 1 or 2");
  const bool need_col = (p.force_col_split || p.kv_bytes == 1 || p.kv_v4 || p.seqs > 1 ||
                         muse_kv_host_env_on(std::getenv("XEN_MUSE_KV_HOST")));
  const bool row_split = resolve_muse_tp2_row_policy(p.cards, need_col, std::getenv("XEN_MUSE_TP2_ROW")).row_split;
  const double C = row_split ? 1.0 : static_cast<double>(p.cards);
  const double hkv_card = row_split ? static_cast<double>(c_.kv_heads) : static_cast<double>(std::max(1, c_.kv_heads / p.cards));
  const double per_w = 4.0 / 8.0 + 2.0 / 32.0 + 0.5 / 32.0;  // codes + fp16 scale + 4-bit zero point per g32 group
  auto w4 = [&](double rows, double cols, double split) { return rows * cols / split * per_w; };
  auto bf16 = [&](double rows, double cols, double split) { return rows * cols * 2 / split; };
  model::Budget b;
  const double H = c_.hidden, I = c_.intermediate, QD = static_cast<double>(c_.heads) * c_.head_dim;
  const double KDc = hkv_card * c_.head_dim;
  auto row = [&](std::string name, double resident, double step, std::string note) { b.rows.push_back({std::move(name), resident, step, std::move(note)}); };
  const double emb = w4(c_.vocab, H, 1);
  row("embedding", emb, 0, "W4 g32 replicated table; a step gathers + dequantises its rows + the weight-less RMSNorm");
  {
    const double lm = w4(c_.vocab, H, C);
    row("lm_head", lm, lm, row_split ? "W4 g32 replicated; fp32 logits + tanh softcap (card 0)" : "W4 vocab-sharded; fp32 logits + tanh softcap");
  }
  {
    const double per = w4(QD, H, C) * 2 + w4(KDc, H, 1) * 2 + w4(H, QD, C);
    row("attention x" + std::to_string(c_.layers), per * c_.layers, per * c_.layers, "W4: q, k, v, gate, o (KV pair-replicated at TP4)");
  }
  {
    const double per = w4(2 * I, H, C) + w4(H, I, C);
    row("dense MLP x" + std::to_string(c_.layers), per * c_.layers, per * c_.layers, "W4: gate | up, down; SwiGLU");
  }
  {
    const double norms = bf16(4.0 * c_.layers + 1, H, 1);
    row("norms x" + std::to_string(4 * c_.layers + 1), norms, norms, "replicated bf16 vectors (layer norms centered 1 + w; final plain)");
  }
  const bool kv4 = p.kv_bytes == 1 && p.kv_v4;
  const bool swa8 = kv4 && p.kv_swa_i8;
  const double kv_layer_i4 = 2.0 * hkv_card * (c_.head_dim * 0.5 + 8.0);
  const double kv_layer_i8 = 2.0 * hkv_card * c_.head_dim + 2.0 * hkv_card * 4.0;
  const double kv_layer_bf16 = 2.0 * hkv_card * c_.head_dim * 2.0;
  const double kv_layer_glob = kv4 ? kv_layer_i4 : (p.kv_bytes == 1 ? kv_layer_i8 : kv_layer_bf16);
  const double kv_layer_loc = swa8 ? kv_layer_i8 : kv_layer_glob;
  b.kv_bytes_per_token = c_.n_global * kv_layer_glob;
  {
    const double ring = c_.n_local * static_cast<double>(c_.sliding_window) * kv_layer_loc * p.seqs;
    const double glob = c_.n_global * static_cast<double>(p.context) * kv_layer_glob * p.seqs;
    const std::string kv_lbl = swa8 ? "int4-swa8 (SWA=8-bit + Global=4-bit)" : (kv4 ? "4-bit" : p.kv_bytes == 1 ? "8-bit" : "bf16");
    row("KV cache (" + std::to_string(p.context) + " x " + std::to_string(p.seqs) + " slot, SWA ring " + std::to_string(c_.sliding_window) + ")",
        ring + glob, glob, kv_lbl + " KV per card: " + std::to_string(c_.n_global) + " global layers at context + " +
                                     std::to_string(c_.n_local) + " sliding rings");
  }
  (void)ck;
  double resident = 0, step = 0;
  for (const auto &r : b.rows) {
    resident += r.resident_bytes;
    step += r.step_bytes;
  }
  b.resident_non_expert = resident;
  const double vram = p.vram_gib * (1ull << 30), reserve = p.reserve_gib * (1ull << 30);
  b.floor_ms = step / (p.bandwidth_gbs * 1e9) * 1e3;
  char buf[200];
  if (resident + reserve > vram)
    std::snprintf(buf, sizeof buf, "does NOT fit: %.2f GiB resident + %.2f reserve > %.2f GiB VRAM per card", resident / (1ull << 30), p.reserve_gib, p.vram_gib);
  else
    std::snprintf(buf, sizeof buf, "fits: %.2f GiB free per card after the reserve (room for %.0f context tokens per slot)", (vram - reserve - resident) / (1ull << 30),
                  (vram - reserve - resident) / std::max(1.0, b.kv_bytes_per_token * p.seqs));
  b.notes.push_back(buf);
  b.notes.push_back("dense only, no routed experts; the step reads every weight once (16.1 GB)");
  b.notes.push_back("not modelled: activation scratch, recorded graphs (covered by the reserve)");
  return b;
}

}  // namespace

model::ArchEntry entry() {
  return {
      "muse",
      "Muse-Glimmer-1.5-30B text stack (Meta, Apache-2.0): dense causal transformer, gated GQA, [L,L,L,G]x13 sliding-2048/full-NoPE, W4 ct_zp g32",
      "dense Muse-Glimmer 1.5 30B",
      "muse_glimmer",
      [](const ModelConfig &mc) {
        if (mc.model_type() == "muse_glimmer") return true;
        for (const auto &a : mc.architectures())
          if (a == "MuseGlimmerForConditionalGeneration") return true;
        return false;
      },
      [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<Muse>(Config::load(mc.dir())); },
  };
}

}  // namespace xenithium::arch::muse
