// Chat formats by arch id: one line per arch that has one.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/text/chat_formats.hpp"
#include "xenithium/text/chat.hpp"

#include <fstream>
#include <sstream>
#include <string>

#include "xenithium/text/jinja.hpp"

namespace xenithium::text {

Flag flag_of(const json::Value *v) {
  if (!v || v->is_null()) return Flag::unset;
  if (v->is_bool()) return v->b ? Flag::yes : Flag::no;
  return Flag::other;
}

std::unique_ptr<ChatFormat> open_chat_format(std::string_view arch_id) {
  if (arch_id == "nemochonk") return make_nemochonk_chat_format();
  if (arch_id == "qwen38") return make_chat_format();
  // the dense Qwen3.8-27B ships the same chat_template.jinja byte for byte and the same special tokens:
  // the same format
  if (arch_id == "qwen35") return make_chat_format();
  // Llama-family checkpoints: the one served (Nanbeige4.3-33B) ships ChatML with <think> and XML tool calls
  if (arch_id == "llama") return make_chat_format(ChatTemplate::nanbeige43);
  // Recursive Flint: its own role-marker template and the GLM-4.7-style tool-call parser
  if (arch_id == "flint") return make_chat_format(ChatTemplate::flint);
  // Muse-Glimmer: prompts come from the checkpoint's own chat_template.jinja (the Jinja renderer); its own parser
  // reads the recipient of each message (parser_muse.cpp)
  if (arch_id == "muse") return make_muse_chat_format();
  if (arch_id == "inkling2") return make_inkling_chat_format();
  if (arch_id == "nemotron_h") return make_chat_format();
  if (arch_id == "dory2") return make_chat_format();
  if (arch_id == "hy41") return make_chat_format(ChatTemplate::hy41);
  if (arch_id == "ling33") return make_ling33_chat_format();
  // DeepSeek-V4.1-Flash: DSML tool calls, numeric reasoning effort (c360 ds41-ready)
  if (arch_id == "deepseek41") return make_chat_format(ChatTemplate::dsv41);
  return nullptr;
}

namespace {

// config.json's model_type in a checkpoint directory ("" when unreadable); Qwen4's text-only type (qwen4_moe_text, top
// level or text_config) reads as qwen4_moe
std::string model_type_of(const std::string &dir) {
  std::ifstream f(dir + "/config.json", std::ios::binary);
  if (!f) return {};
  std::ostringstream ss;
  ss << f.rdbuf();
  json::Value v;
  if (!json::parse(ss.str(), v) || !v.is_object()) return {};
  const std::string *t = v.get_string("model_type");
  if (t && (*t == "qwen4_moe" || *t == "qwen4_moe_text")) return "qwen4_moe";
  if (const json::Value *tc = v.get_object("text_config"))  // a nested text config names the family too
    if (const std::string *n = tc->get_string("model_type"); n && (*n == "qwen4_moe" || *n == "qwen4_moe_text")) return "qwen4_moe";
  return t ? *t : std::string();
}

}  // namespace

std::unique_ptr<ChatFormat> open_chat_format(std::string_view arch_id, const std::string &model_dir, std::string_view source, std::string *note) {
  // one arch module serves two families with different chat formats: Qwen4 (qwen4_moe) under arch qwen38
  auto base = arch_id == "qwen38" && model_type_of(model_dir) == "qwen4_moe" ? make_chat_format(ChatTemplate::qwen4) : open_chat_format(arch_id);
  auto say = [&](const std::string &s) {
    if (note) *note = s;
  };
  if (!base) {
    say("no chat format for arch " + std::string(arch_id));
    return nullptr;
  }
  if (source == "builtin") {
    say("built-in renderer (arch " + std::string(arch_id) + ")");
    return base;
  }
  json::Value globals;
  std::string tpl = jinja::load_chat_template(model_dir, &globals), from = "the checkpoint's chat template";
  if (source != "auto" && source != "jinja") {
    std::ifstream f{std::string(source), std::ios::binary};
    if (!f) {
      say("cannot read the chat template " + std::string(source));
      return nullptr;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    tpl = ss.str();
    from = std::string(source);
  }
  if (tpl.empty()) {
    if (source == "jinja") {
      say("the checkpoint ships no chat template");
      return nullptr;
    }
    say("built-in renderer (the checkpoint ships no chat template)");
    return base;
  }
  std::string err;
  auto t = jinja::Template::parse(tpl, &err);
  if (!t) {
    if (source != "auto") {
      say(from + " does not parse: " + err);
      return nullptr;
    }
    say("built-in renderer (" + from + " does not parse: " + err + ")");
    return base;
  }
  // a developer role the template knows is kept, else it is renamed to system
  const bool developer = tpl.find("'developer'") != std::string::npos || tpl.find("\"developer\"") != std::string::npos;
  say("Jinja renderer over " + from + (t->iterates_content() ? " (content as parts)" : " (content as one string)"));
  std::string img_ph = (arch_id == "nemotron_h" || arch_id == "dory2") ? std::string("<SPECIAL_998>") : (arch_id == "hy41" ? std::string("<｜hy_image▁pad:opensource｜>") : (arch_id == "ling33" ? std::string("<|vision_start|><|image_pad|><|vision_end|>") : std::string()));
  return make_jinja_chat_format(std::move(base), std::move(t), std::move(globals), developer, std::move(img_ph));
}

}  // namespace xenithium:text
