// B-Line · inclusionAI/Ling-3.3-flash (Bailing V3) chat format renderer and streaming output parser.
#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat_internal.hpp"
#include "xenithium/text/chat_formats.hpp"

namespace xenithium::text {
namespace {

using namespace chat::detail;
using std::string_view;

// Ling-3.3-flash output literals: <think>...</think>, <tool_call>NAME + <arg_key>K</arg_key><arg_value>V</arg_value></tool_call>,
// plus Bailing V3 special tokens (stripped if they ever leak past the detokenizer).
inline constexpr Literal kLing33Literals[] = {
    {"<think>", kThinkStart},
    {"</think>", kThinkEnd},
    {"<tool_call>", kToolStart},
    {"</tool_call>", kToolEnd},
    {"<arg_key>", kArgKeyStart},
    {"</arg_key>", kArgKeyEnd},
    {"<arg_value>", kArgValStart},
    {"</arg_value>", kArgValEnd},
    {"<|role_end|>", kSpecial},
    {"<|endoftext|>", kSpecial},
    {"<|startoftext|>", kSpecial},
    {"<|vision_start|>", kSpecial},
    {"<|vision_end|>", kSpecial},
    {"<|image_pad|>", kSpecial},
    {"<|video_start|>", kSpecial},
    {"<|video_end|>", kSpecial},
    {"<|video_pad|>", kSpecial},
};

// Parse `<arg_key>K</arg_key><arg_value>V</arg_value>...` pairs (ignoring whitespace between tags).
// Repeated keys preserve first-seen key order and overwrite with the latest value (matching Python dict semantics).
Value parse_ling33_xml_args(string_view raw) {
  Value args = Value::object();
  constexpr string_view kKeyOpen = "<arg_key>";
  constexpr string_view kKeyClose = "</arg_key>";
  constexpr string_view kValOpen = "<arg_value>";
  constexpr string_view kValClose = "</arg_value>";
  size_t pos = 0;
  while (pos < raw.size()) {
    const size_t ko = raw.find(kKeyOpen, pos);
    if (ko == npos) break;
    const size_t ks = ko + kKeyOpen.size();
    const size_t kc = raw.find(kKeyClose, ks);
    if (kc == npos) break;
    const size_t vo = raw.find(kValOpen, kc + kKeyClose.size());
    if (vo == npos) break;
    const size_t vs = vo + kValOpen.size();
    const size_t vc = raw.find(kValClose, vs);
    if (vc == npos) break;
    const string_view key = py_strip(raw.substr(ks, kc - ks));
    const string_view val_sv = raw.substr(vs, vc - vs);
    if (!key.empty()) {
      Value v;
      const string_view trimmed = py_strip(val_sv);
      if (!trimmed.empty() && py_json_loads(trimmed, v)) {
        args.set(std::string(key), std::move(v));
      } else {
        args.set(std::string(key), Value::string(std::string(val_sv)));
      }
    }
    pos = vc + kValClose.size();
  }
  return args;
}

class Ling33Parser final : public OutputParser {
 public:
  Ling33Parser(bool thinking, bool tools, const Value *schemas, bool suppress)
      : thinking_(thinking), tools_(tools), suppress_(suppress), schemas_(schemas),
        lex_(kLing33Literals), reasoning_(thinking) {}

  void feed(string_view text, std::vector<Delta> &out) override {
    out_ = &out;
    lex_.feed(text, [&](Lit k, string_view t) { step(k, t); });
  }

  void finish(std::vector<Delta> &out) override {
    out_ = &out;
    lex_.finish([&](Lit k, string_view t) { step(k, t); });
    if (in_call_) end_call();
    rws_.clear();
    if (suppress_) {
      emit_content(held_);
    } else if (calls_ == 0 && !called_) {
      std::string rest = held_ + after_;
      if (!(tool_seen_ && !emitted_ && all_space(rest))) emit_content(rest);
    }
    held_.clear();
    after_.clear();
  }

  int tool_calls() const override { return calls_; }
  bool tool_markup() const override { return called_; }

 private:
  void step(Lit k, string_view t) {
    if (k == kSpecial) return;
    if (in_call_) {
      if (k == kToolEnd) return end_call();
      if (!in_args_ && k == kArgKeyStart) in_args_ = true;
      (in_args_ ? args_ : name_) += t;
      return;
    }
    if (reasoning_) {
      if (k == kThinkStart) return;
      if (k == kThinkEnd) {
        reasoning_ = false;
        return;
      }
      if (k == kToolStart) {
        reasoning_ = false;
        return begin_call();
      }
      if (thinking_) add_reasoning(t);
      return;
    }
    if (k == kThinkStart) {
      reasoning_ = true;
      return;
    }
    if (k == kThinkEnd) return;
    if (k == kToolStart) return begin_call();
    add_text(t);
  }

  void add_reasoning(string_view t) {
    rws_ += t;
    const size_t end = last_nonspace_end(rws_);
    if (end == 0) return;
    if (!out_->empty() && out_->back().kind == Delta::reasoning) out_->back().text.append(rws_, 0, end);
    else out_->push_back({Delta::reasoning, rws_.substr(0, end), 0});
    rws_.erase(0, end);
  }

  void begin_call() {
    rws_.clear();
    tool_seen_ = in_call_ = true;
    in_args_ = false;
    name_.clear();
    args_.clear();
  }

  void end_call() {
    in_call_ = false;
    if (suppress_) return;
    if (name_.empty() && args_.empty()) return;
    std::string name(py_strip(name_));
    Value args = Value::object();
    if (name.empty()) {
      if (all_space(args_)) return;
      Value body;
      if (!py_json_loads(py_strip(args_), body) || !body.is_object()) return;
      const Value *nm = body.get("name");
      if (!nm || !nm->is_string() || nm->str.empty()) return;
      name = nm->str;
      const Value *a = body.get("arguments");
      if (!a) a = body.get("parameters");
      if (a && a->is_object()) {
        args = *a;
      } else if (a && a->is_string()) {
        if (!py_json_loads(a->str, args) || !args.is_object()) args = Value::object();
      } else {
        for (const auto &kv : body.obj) {
          if (kv.first != "name") args.set(kv.first, kv.second);
        }
      }
    } else {
      args = parse_ling33_xml_args(args_);
    }
    if (tools_ && !tool_known(name)) return;
    fix_arg_types(args, schemas_, name);
    called_ = true;
    if (!tools_) return;
    out_->push_back({Delta::tool_start, name, calls_});
    out_->push_back({Delta::tool_args, json::dump(args, json::Style::python), calls_});
    ++calls_;
  }

  bool tool_known(const std::string &name) const {
    if (!schemas_ || !schemas_->is_array()) return true;
    for (const auto &t : schemas_->arr) {
      const Value *f = t.get_object("function");
      const Value *nm = (f ? f : &t)->get("name");
      if (nm && nm->is_string() && nm->str == name) return true;
    }
    return false;
  }

  void add_text(string_view t) {
    if (tool_seen_ && !suppress_) {
      after_ += t;
      return;
    }
    held_ += t;
    if (suppress_) {
      emit_content(held_);
      held_.clear();
      return;
    }
    const size_t end = last_nonspace_end(held_);
    if (end == 0) return;
    size_t from = 0;
    if (!emitted_) from = skip_space(held_, 0);
    if (end > from) emit_content(string_view(held_).substr(from, end - from));
    held_.erase(0, end);
  }

  void emit_content(string_view s) {
    if (s.empty()) return;
    emitted_ = true;
    if (!out_->empty() && out_->back().kind == Delta::content) out_->back().text.append(s);
    else out_->push_back({Delta::content, std::string(s), 0});
  }

  bool thinking_ = true;
  bool tools_ = false;
  bool suppress_ = false;
  const Value *schemas_ = nullptr;
  Lexer lex_;
  std::vector<Delta> *out_ = nullptr;
  bool reasoning_ = true;
  bool in_call_ = false;
  bool in_args_ = false;
  bool tool_seen_ = false;
  bool called_ = false;
  bool emitted_ = false;
  int calls_ = 0;
  std::string rws_;
  std::string held_;
  std::string after_;
  std::string name_;
  std::string args_;
};

std::string strip_newlines(string_view s) {
  size_t a = 0, b = s.size();
  while (a < b && s[a] == '\n') ++a;
  while (b > a && s[b - 1] == '\n') --b;
  return std::string(s.substr(a, b - a));
}

std::string lstrip_newlines(string_view s) {
  size_t a = 0;
  while (a < s.size() && s[a] == '\n') ++a;
  return std::string(s.substr(a));
}

std::string rstrip_newlines(string_view s) {
  size_t b = s.size();
  while (b > 0 && s[b - 1] == '\n') --b;
  return std::string(s.substr(0, b));
}

class Ling33Chat final : public ChatFormat {
 public:
  bool render(const Value &messages, const Value *tools, const ChatOptions &opt, std::string &out, std::string &err) const override {
    if (opt.spans) opt.spans->clear();
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, false, opt.images)) return false;
    if (msgs.empty()) return fail(err, "No messages provided.");

    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;

    const bool enable_thinking = (opt.enable_thinking != Flag::no);
    const bool preserve_thinking = (opt.preserve_thinking != Flag::no);
    const string_view thinking_instr = enable_thinking ? "detailed thinking on" : "detailed thinking off";

    out.clear();

    // 1. System turn
    out += "<role>SYSTEM</role>";
    bool has_thinking_instr = false;
    if (msgs[0].role == "system") {
      const std::string sys = msgs[0].content();
      if (sys.find("detailed thinking on") != npos || sys.find("detailed thinking off") != npos) {
        has_thinking_instr = true;
      }
      out += sys;
      if ((!tl.empty() || !has_thinking_instr) && !sys.empty() && sys.back() != '\n') {
        out += '\n';
      }
    }
    if (!tl.empty()) {
      out += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
             "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
      for (const auto &t : tl) {
        out += '\n';
        out += json::dump(t, json::Style::compact);
      }
      out += "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\n"
             "If you need to use a function, for each function call, output the function name and arguments within the following XML format:\n"
             "<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n"
             "<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n";
    }
    if (!has_thinking_instr) out += thinking_instr;
    out += "<|role_end|>";

    // Find last real user query index (matching chat_template.jinja)
    size_t last_query_idx = msgs.size() - 1;
    for (size_t i = msgs.size(); i-- > 0;) {
      if (msgs[i].role == "user") {
        const std::string c = msgs[i].content();
        if (!(starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>"))) {
          last_query_idx = i;
          break;
        }
      }
    }

    // 2. Conversation turns
    for (size_t i = 0; i < msgs.size(); ++i) {
      const auto &m = msgs[i];
      if (m.role == "system") {
        if (i == 0) continue;
        out += "<role>SYSTEM</role>";
        out += m.content();
        out += "<|role_end|>";
      } else if (m.role == "user") {
        out += "<role>HUMAN</role>";
        out += m.content();
        out += "<|role_end|>";
      } else if (m.role == "assistant") {
        std::string content = m.content();
        std::string reasoning;
        if (m.reasoning && m.reasoning->is_string() && !m.reasoning->str.empty()) {
          reasoning = m.reasoning->str;
        } else if (const size_t ce = content.find("</think>"); ce != npos) {
          string_view before = string_view(content).substr(0, ce);
          const size_t cs = before.rfind("<think>");
          if (cs != npos) before = before.substr(cs + 7);
          reasoning = strip_newlines(before);
          content = lstrip_newlines(string_view(content).substr(ce + 8));
        }
        if (!m.calls.empty()) content = rstrip_newlines(content);
        if ((preserve_thinking || i > last_query_idx) && !reasoning.empty()) {
          out += "<role>ASSISTANT</role>\n<think>";
          out += strip_newlines(reasoning);
          out += "</think>";
          out += lstrip_newlines(content);
        } else {
          out += "<role>ASSISTANT</role>\n<think></think>";
          out += content;
        }
        for (size_t ci = 0; ci < m.calls.size(); ++ci) {
          if ((ci == 0 && !content.empty()) || ci > 0) out += '\n';
          const auto &tc = m.calls[ci];
          out += "<tool_call>";
          out += tc.name;
          if (tc.args.is_object()) {
            for (const auto &kv : tc.args.obj) {
              out += "\n<arg_key>";
              out += kv.first;
              out += "</arg_key>\n<arg_value>";
              if (kv.second.is_string()) out += kv.second.str;
              else out += json::dump(kv.second, json::Style::compact);
              out += "</arg_value>";
            }
          }
          out += "\n</tool_call>";
        }
        out += "<|role_end|>";
      } else if (m.role == "tool") {
        if (i == 0 || msgs[i - 1].role != "tool") out += "<role>OBSERVATION</role>";
        out += "\n<tool_response>\n";
        out += m.content();
        out += "\n</tool_response>";
        if (i + 1 == msgs.size() || msgs[i + 1].role != "tool") out += "<|role_end|>";
      } else {
        out += "<role>";
        out += m.role;
        out += "</role>";
        out += m.content();
        out += "<|role_end|>";
      }
    }

    // 3. Generation prompt
    if (opt.add_generation_prompt) {
      out += "<role>ASSISTANT</role>";
      out += enable_thinking ? "\n<think>" : "\n<think></think>";
    }
    return true;
  }

  bool thinking(const Value *enable_thinking) const override {
    if (!enable_thinking || enable_thinking->is_null()) return true;
    bool b = true;
    return lax_bool(*enable_thinking, b) ? b : true;
  }

  std::unique_ptr<OutputParser> parser(bool thinking, bool tools) const override {
    return std::make_unique<Ling33Parser>(thinking, tools, nullptr, false);
  }
  std::unique_ptr<OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return std::make_unique<Ling33Parser>(thinking, have, have ? tools : nullptr, false);
  }
  std::unique_ptr<OutputParser> parser_no_tool_calls(bool thinking) const override {
    return std::make_unique<Ling33Parser>(thinking, false, nullptr, true);
  }
};

}  // namespace

std::unique_ptr<ChatFormat> make_ling33_chat_format() { return std::make_unique<Ling33Chat>(); }

}  // namespace xenithium::text
