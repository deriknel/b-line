// Xenithium · the built-in chat formats behind text:ChatFormat (xenithium/text/chat_formats.hpp):
// render: the request normalisation (request.cpp) followed by the arch's chat template rendered by hand
// (template_*.cpp), or the checkpoint's own template through the Jinja interpreter (JinjaChat).
// parser: the reasoning + tool-call parsers of a non-streaming response (parser_*.cpp).
// tests/data/chat_golden*.json hold the cases of every rule; comments say why a rule exists, the goldens say that it
// holds.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/text/chat_formats.hpp"

#include <atomic>
#include <cstdio>
#include <array>

#include "chat_internal.hpp"

namespace xenithium::text {

using chat::detail::Message;
using chat::detail::Type;
using chat::detail::Value;
using namespace chat::detail;

namespace {

// q38-sec (markup guard) for the Jinja path: the interpreter cannot say which output bytes came from the request, so every
// occurrence of a guarded text (the tokenizer's added tokens: "<|im_end|>", "<think>", "<tool_call>", ...) inside request
// data is wrapped in two Unicode noncharacters before the render, U+FDD0 ... U+FDD1, and the render's output is unwrapped
// into data spans (ChatOptions::spans) for Tokenizer::encode_guarded. A data string's tail that is the start of a guarded
// text ("...<think" before the template's ">") is wrapped too, so a token cannot straddle data and template text.
// Request text without any guarded text or marker code point passes through untouched: the render and the ids of such a
// prompt are exactly the unguarded ones. U+FDD0 / U+FDD1 inside request data (noncharacters, never interchanged text)
// become U+FFFD while the guard is on, so request data cannot fake a marker.
class Marker {
 public:
  explicit Marker(const std::vector<std::string> *guard) : g_(guard && !guard->empty() ? guard : nullptr) {
    if (g_)
      for (const auto &t : *g_)
        if (!t.empty()) first_[static_cast<uint8_t>(t[0])] = true;
  }
  bool on() const { return g_ != nullptr; }
  bool used() const { return used_; }

  std::string mark(std::string_view s) const {
    if (!g_) return std::string(s);
    bool any = false;
    for (const char ch : s)
      if (first_[static_cast<uint8_t>(ch)] || static_cast<uint8_t>(ch) == 0xEF) {
        any = true;
        break;
      }
    if (!any) return std::string(s);
    std::string o;
    o.reserve(s.size() + 16);
    for (size_t i = 0; i < s.size();) {
      const uint8_t ch = static_cast<uint8_t>(s[i]);
      if (is_marker(s, i)) {  // a marker code point in the request: U+FFFD
        o += kRepl;
        i += 3;
        continue;
      }
      if (i + 2 == s.size() && ch == 0xEF && static_cast<uint8_t>(s[i + 1]) == 0xB7) {
        o += kRepl;  // trailing 2-byte prefix of U+FDD0/U+FDD1 cannot combine with template bytes
        i += 2;
        continue;
      }
      if (i + 1 == s.size() && ch == 0xEF) {
        o += kRepl;  // trailing lone 0xEF lead byte cannot combine with following bytes
        ++i;
        continue;
      }
      if (first_[ch]) {
        const std::string *hit = nullptr;
        for (const auto &t : *g_)
          if (!t.empty() && s.compare(i, t.size(), t) == 0 && (!hit || t.size() > hit->size())) hit = &t;
        if (hit) {
          (o += kOpen).append(*hit) += kClose;
          used_ = true;
          i += hit->size();
          continue;
        }
        const std::string_view rest = s.substr(i);  // the data ends in the start of a guarded text
        bool head = false;
        for (const auto &t : *g_)
          if (t.size() > rest.size() && t.compare(0, rest.size(), rest) == 0) {
            head = true;
            break;
          }
        if (head) {
          (o += kOpen).append(rest) += kClose;
          used_ = true;
          break;
        }
      }
      o += static_cast<char>(ch);
      ++i;
    }
    return o;
  }

  // A request value with every string (object keys included) marked.
  Value value(const Value &v) const {
    if (!g_) return v;
    switch (v.type) {
      case Type::string: return Value::string(mark(v.str));
      case Type::array: {
        Value a = Value::array();
        for (const auto &x : v.arr) a.push(value(x));
        return a;
      }
      case Type::object: {
        Value o = Value::object();
        for (const auto &kv : v.obj) o.set(mark(kv.first), value(kv.second));
        return o;
      }
      default: return v;
    }
  }

  // A message's content as one string (a template that does not iterate the parts): the text parts marked, the media
  // placeholders (kImagePart / kVideoPart: the template's own scaffold) as they are.
  std::string joined(const Message &m, std::string_view sep, std::string_view img_ph = {}) const {
    std::string s;
    for (size_t k = 0; k < m.parts.size(); ++k) {
      if (k) s += sep;
      const bool is_img = (k < m.image.size() && m.image[k] == 1);
      const bool is_med = (k < m.image.size() && m.image[k] != 0);
      s += is_img && !img_ph.empty() ? std::string(img_ph) : (is_med ? m.parts[k] : mark(m.parts[k]));
    }
    return s;
  }

  // The rendered text without the markers; spans = its data / scaffold spans (ascending from 0, no empty span). An open
  // marker without its close (a template that cut a marked string) keeps the rest as data: the safe side.
  static void unmark(std::string &t, std::vector<text::TextSpan> &spans) {
    std::vector<text::TextSpan> raw{{0, true}};
    std::string o;
    o.reserve(t.size());
    int depth = 0;
    bool orphan_close = false;
    for (size_t i = 0; i < t.size();) {
      if (is_marker(t, i)) {
        if (static_cast<uint8_t>(t[i + 2]) == 0x90) {
          if (depth++ == 0) raw.push_back({o.size(), false});
        } else if (depth > 0) {
          if (--depth == 0) raw.push_back({o.size(), true});
        } else {
          orphan_close = true;
        }
        i += 3;
        continue;
      }
      o += t[i++];
    }
    t.swap(o);
    if (orphan_close) {  // a template sliced off an opening marker: fail closed (all data)
      spans.assign(1, {0, false});
      return;
    }
    spans.clear();
    for (size_t k = 0; k < raw.size(); ++k) {
      if (k + 1 < raw.size() && raw[k + 1].begin == raw[k].begin) continue;  // empty: the next one starts here too
      if (!spans.empty() && spans.back().special == raw[k].special) continue;  // the same kind goes on
      spans.push_back(raw[k]);
    }
    if (spans.empty() || spans.front().begin != 0) spans.insert(spans.begin(), {0, true});
  }
  static void strip(std::string &t) {  // an error message the template built from marked data
    std::vector<text::TextSpan> unused;
    unmark(t, unused);
  }

 private:
  static constexpr std::string_view kOpen = "\xEF\xB7\x90", kClose = "\xEF\xB7\x91", kRepl = "\xEF\xBF\xBD";
  static bool is_marker(std::string_view s, size_t i) {
    return i + 3 <= s.size() && static_cast<uint8_t>(s[i]) == 0xEF && static_cast<uint8_t>(s[i + 1]) == 0xB7 &&
           (static_cast<uint8_t>(s[i + 2]) == 0x90 || static_cast<uint8_t>(s[i + 2]) == 0x91);
  }
  const std::vector<std::string> *g_;
  std::array<bool, 256> first_{};
  mutable bool used_ = false;
};

class Glm47Chat : public text::ChatFormat {
 public:
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, true, opt.images)) return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;
    return render_template_flint(msgs, have_tools ? &tl : nullptr, opt, out, err);
  }
  // The parser's view: on unless chat_template_kwargs sets enable_thinking (a JSON null counts as unset).
  bool thinking(const Value *v) const override {
    if (!v || v->is_null()) return true;
    switch (v->type) {
      case Type::boolean: return v->b;
      case Type::number: return v->num != 0;
      case Type::string: return !v->str.empty();
      case Type::array: return !v->arr.empty();
      case Type::object: return !v->obj.empty();
      default: return true;
    }
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override { return make_glm47_parser(thinking, tools, nullptr); }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override {
    return make_glm47_parser(thinking, false, nullptr, true);
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return make_glm47_parser(thinking, have, have ? tools : nullptr);
  }
  bool exclude_tools_on_none() const override { return true; }
  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
};

// Hy4.1-flash: prompts come from the checkpoint's chat_template.jinja only; the output is Flint's grammar with its own tags.
// The template knows two efforts, no_think and high, and refuses any other word; it has no enable_thinking.
class Hy41Chat final : public Glm47Chat {
 public:
  bool render(const Value &, const Value *, const text::ChatOptions &, std::string &, std::string &err) const override {
    err = "hy41 has no built-in chat template: the model folder needs its chat_template.jinja";
    return false;
  }
  const Value *effort_alias(const Value *e, Value &store) const override {
    if (!e || e->is_null()) return e;
    const char *to = nullptr;
    if (e->is_bool()) to = e->b ? "high" : "no_think";
    else if (e->is_number()) to = (e->num == 0) ? "no_think" : "high";
    else if (e->is_string()) {
      const std::string k = ascii_lower(std::string(py_strip(e->str)));
      for (const char *w : {"no_think", "none", "off", "false", "0", "disabled"})
        if (k == w) to = "no_think";
      for (const char *w : {"minimal", "low", "medium", "high", "xhigh", "max", "ultra"})
        if (k == w) to = "high";
    }
    if (!to) return e;  // the template names the words it takes
    store = Value::string(to);
    return &store;
  }
  const Value *effort_for(const text::ChatOptions &opt, Value &store) const override {
    const Value *e = effort_alias(opt.reasoning_effort, store);
    if (opt.enable_thinking == text::Flag::no && (!e || e->is_null() || e == &store)) {
      store = Value::string("no_think");
      return &store;
    }
    if ((!e || e->is_null()) && opt.enable_thinking == text::Flag::yes) {
      store = Value::string("high");
      return &store;
    }
    return e;
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override {
    return make_glm47_parser(thinking, tools, nullptr, false, true);
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override {
    return make_glm47_parser(thinking, false, nullptr, true, true);
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return make_glm47_parser(thinking, have, have ? tools : nullptr, false, true);
  }
  std::vector<std::string_view> reasoning_efforts() const override { return {"no_think", "high"}; }
  std::string_view default_reasoning_effort() const override { return "high"; }
};

// DeepSeek-V4.1-Flash (c360): the hand-written renderer of the checkpoint's template and the DSML parser. thinking is ON unless chat_template_kwargs says otherwise
// (the template's default, "thinking" mode); a reasoning_effort of "none" turns it off in the TEMPLATE too (chat_template.jinja line 16), which this method cannot
// see: the serve adapter must read the opening of the rendered prompt (prompt_opens_reasoning, serve_dsv41.cpp), not this answer, for the parser state.
class Dsv41Chat final : public text::ChatFormat {
 public:
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, true, false)) return false;  // developer kept (the renderer maps it to system); no image parts
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;
    return render_template_dsv41(msgs, have_tools ? &tl : nullptr, opt, out, err);
  }
  bool thinking(const Value *v) const override {
    if (!v || v->is_null()) return true;
    switch (v->type) {
      case Type::boolean: return v->b;
      case Type::number: return v->num != 0;
      case Type::string: return !v->str.empty();
      case Type::array: return !v->arr.empty();
      case Type::object: return !v->obj.empty();
      default: return true;
    }
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override { return make_dsv41_parser(thinking, tools, nullptr); }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return make_dsv41_parser(thinking, have, have ? tools : nullptr);
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override { return make_dsv41_parser(thinking, false, nullptr, true); }
  bool dsml_calls() const override { return true; }  // c762: tool_choice required / named = a DSML call block by constraint
  bool exclude_tools_on_none() const override { return true; }  // rc4 43fc463 / issue #10: with the tools rendered the model still writes a call and the reply is empty
  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
};

class Qwen3Chat final : public text::ChatFormat {
 public:
  explicit Qwen3Chat(ChatTemplate t) : tpl_(t) {}
  ChatTemplate template_kind() const { return tpl_; }
  bool native_spans() const override { return tpl_ == ChatTemplate::qwen4; }
  // tool_choice "none": the prompt is rendered without the tools (as Flint's). With them rendered the model still wrote a call,
  // the parser dropped it and the client got an empty reply with finish_reason stop (reported in nxtlvlyt/b-line issue #10).
  bool exclude_tools_on_none() const override { return true; }
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out,
              std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, tpl_ == ChatTemplate::qwen4, opt.images)) return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;
    if (tpl_ == ChatTemplate::nanbeige43) return render_template_nanbeige(msgs, have_tools ? &tl : nullptr, opt, out, err);
    if (tpl_ == ChatTemplate::qwen4) {
      text::ChatOptions o = opt;
      Value store;
      o.reasoning_effort = effort_for(opt, store);
      return render_template_qwen4(msgs, have_tools ? &tl : nullptr, o, out, err);
    }
    return render_template_qwen38(msgs, have_tools ? &tl : nullptr, opt, out, err);
  }
  const Value *effort_alias(const Value *e, Value &store) const override {
    if (tpl_ == ChatTemplate::qwen4) return qwen4_effort_alias(e, store);
    return e;
  }
  const Value *effort_for(const text::ChatOptions &opt, Value &store) const override {
    if (tpl_ == ChatTemplate::qwen4) return qwen4_effort_for(opt, store);
    return opt.reasoning_effort;
  }

  // chat_template_kwargs.get("enable_thinking", True) under Python truthiness: an explicit null
  // is off here although the template treats it as undefined (on).
  // Qwen4 (qwen4) follows its template instead: a null enable_thinking is unset there (template_qwen4.cpp, the
  // official Jinja template, vLLM's Qwen4Parser: `toggle is not False`), so the prompt opens <think> and the parser must
  // expect reasoning; off here would put the reasoning and its </think> into the answer.
  bool thinking(const Value *v) const override {
    if (!v) return true;
    switch (v->type) {
      case Type::null: return tpl_ == ChatTemplate::qwen4;
      case Type::boolean: return v->b;
      case Type::number: return v->num != 0;
      case Type::string: return !v->str.empty();
      case Type::array: return !v->arr.empty();
      case Type::object: return !v->obj.empty();
    }
    return true;
  }

  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override {
    return make_qwen3_parser(thinking, tools, nullptr);
  }

  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override {
    return make_qwen3_parser(thinking, false, nullptr, true);
  }

  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return make_qwen3_parser(thinking, have, have ? tools : nullptr);
  }
  std::vector<std::string_view> reasoning_efforts() const override {
    if (tpl_ == ChatTemplate::qwen4) return {"off", "low", "high", "xhigh"};
    if (tpl_ == ChatTemplate::qwen38) return {"off", "low", "medium", "xhigh"};
    return {};
  }
  std::string_view default_reasoning_effort() const override {
    if (tpl_ == ChatTemplate::qwen4) return "high";
    if (tpl_ == ChatTemplate::qwen38) return "xhigh";
    return {};
  }

 private:
  ChatTemplate tpl_;
};

// The checkpoint's template through the Jinja interpreter, over the normalised conversation.
class JinjaChat final : public text::ChatFormat {
 public:
  JinjaChat(std::unique_ptr<text::ChatFormat> base, std::shared_ptr<const text::jinja::Template> tpl, Value globals, bool keep_developer,
            std::string image_placeholder = {})
      : base_(std::move(base)), tpl_(std::move(tpl)), globals_(std::move(globals)), keep_developer_(keep_developer),
        image_placeholder_(std::move(image_placeholder)) {
    is_hy41_ = (dynamic_cast<const Hy41Chat *>(base_.get()) != nullptr);
  }

  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    if (opt.spans) opt.spans->clear();
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, keep_developer_, opt.images)) return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;
    // q38-sec: with a guard, every string the request brings in (message text, reasoning, tool calls, tool schemas,
    // chat_template_kwargs values) is marked; without one (or without spans) mk passes everything through unchanged
    const Marker mk(opt.spans ? opt.guard : nullptr);
    const bool parts = tpl_->iterates_content();
    Value conv = Value::array();
    for (const auto &m : msgs) {
      Value o = Value::object();
      o.set("role", Value::string(m.role));
      if (parts) {
        Value c = Value::array();
        for (size_t k = 0; k < m.parts.size(); ++k) {
          Value part = Value::object();
          if (k < m.image.size() && m.image[k]) {  // the template prints its own placeholder for an image / video item
            part.set("type", Value::string(m.image[k] == 2 ? "video" : "image"));
          } else {
            part.set("type", Value::string("text"));
            part.set("text", Value::string(mk.mark(m.parts[k])));
          }
          c.push(std::move(part));
        }
        o.set("content", std::move(c));
      } else {
        o.set("content", Value::string((mk.on() || !image_placeholder_.empty()) ? mk.joined(m, "\n", image_placeholder_) : m.joined("\n")));
      }
      if (m.reasoning) o.set("reasoning_content", mk.value(*m.reasoning));
      if (!m.calls.empty()) {
        Value calls = Value::array();
        for (const auto &c : m.calls) {
          Value fn = Value::object();
          fn.set("name", Value::string(mk.mark(c.name)));
          fn.set("arguments", mk.value(c.args));
          Value call = Value::object();
          call.set("id", Value::string(mk.mark(c.id)));
          call.set("type", Value::string("function"));
          call.set("function", std::move(fn));
          calls.push(std::move(call));
        }
        o.set("tool_calls", std::move(calls));
      }
      if (m.tool_call_id) o.set("tool_call_id", mk.value(*m.tool_call_id));
      conv.push(std::move(o));
    }
    Value ctx = globals_;
    if (opt.kwargs && opt.kwargs->is_object())  // null kwargs are dropped (the template sees them undefined)
      for (const auto &kv : opt.kwargs->obj)
        if (!kv.second.is_null()) ctx.set(kv.first, mk.value(kv.second));
    ctx.set("messages", std::move(conv));
    if (have_tools) {
      Value t = Value::array();
      for (auto &x : tl) t.push(mk.on() ? mk.value(x) : std::move(x));
      ctx.set("tools", std::move(t));
    } else {
      ctx.set("tools", Value());
    }
    ctx.set("add_generation_prompt", Value::boolean(opt.add_generation_prompt));
    auto flag = [&](const char *k, text::Flag f) {
      if (f == text::Flag::yes || f == text::Flag::no) ctx.set(k, Value::boolean(f == text::Flag::yes));
      else if (f == text::Flag::unset) ctx.erase(k);
    };
    flag("enable_thinking", opt.enable_thinking);
    flag("preserve_thinking", opt.preserve_thinking);
    // Tencent Hy4.1 chat_template.jinja spells the kwarg `preserved_thinking` (with a trailing d);
    // mirror preserve_thinking unless the caller explicitly passed chat_template_kwargs.preserved_thinking.
    if (is_hy41_ && (opt.preserve_thinking == text::Flag::yes || opt.preserve_thinking == text::Flag::no)) {
      const Value *explicit_pt = (opt.kwargs && opt.kwargs->is_object()) ? opt.kwargs->get("preserved_thinking") : nullptr;
      if (!explicit_pt || explicit_pt->is_null())
        ctx.set("preserved_thinking", Value::boolean(opt.preserve_thinking == text::Flag::yes));
    }
    Value effort_store;
    if (const Value *e = base_->effort_for(opt, effort_store); e && !e->is_null()) {
      ctx.set("reasoning_effort", mk.value(*e));
      // Dory 2.0 Jinja templates toggle efficient mode via medium_effort; bridge OpenAI reasoning_effort="medium"
      // unless the caller explicitly supplied chat_template_kwargs.medium_effort or disabled thinking.
      if (e->is_string() && e->str == "medium" && opt.enable_thinking != text::Flag::no &&
          (!opt.kwargs || !opt.kwargs->is_object() || !opt.kwargs->get("medium_effort"))) {
        ctx.set("medium_effort", Value::boolean(true));
      }
    }
    if (!tpl_->render(ctx, out, err)) {
      if (mk.used()) Marker::strip(err);
      return false;
    }
    if (mk.used()) {  // the q38 markup guard (opt.guard set): the request-data marks become the spans (else: no request text needed a guard)
      Marker::unmark(out, *opt.spans);
      return true;
    }
    if (opt.spans && !opt.guard) jinja_spans(messages, tools, opt, out);  // Qwen4's reference spans; under the Qwen3.8 guard no request text needing it = no spans (the flat ids)
    return true;
  }
  // A Jinja render's spans come from the built-in renderer (only Qwen4's fills them) when its text is the Jinja
  // text byte for byte, or that text with extra system turns right after the effort turn (an operator template such as
  // a default system note; a system message's content is data in the reference encoder). Any number of such turns,
  // and a note whose text holds chat markup (such a template may let a request replace the note through
  // chat_template_kwargs) is one data span, never control tokens. Anything else: no spans, the flat
  // tokenization as before (logged once: request text can then become control tokens).
  void jinja_spans(const Value &messages, const Value *tools, const text::ChatOptions &opt, const std::string &jin) const {
    opt.spans->clear();
    text::ChatOptions o = opt;
    std::vector<text::TextSpan> nsp;
    o.spans = &nsp;
    std::string nat, nerr;
    if (!base_->render(messages, tools, o, nat, nerr) || nsp.empty()) return;
    if (nat == jin) {
      *opt.spans = std::move(nsp);
      return;
    }
    static constexpr std::string_view kEnd = "<|im_end|>\n", kSys = "<|im_start|>system\n";
    auto flat = [&] {
      static std::atomic<bool> warned{false};
      if (!warned.exchange(true))
        std::fprintf(stderr, "chat: the Jinja template's text differs from the built-in renderer's beyond system turns after the effort turn; "
                             "tokenizing it flat (request text that looks like chat markup becomes control tokens)\n");
    };
    const size_t e0 = nat.find(kEnd);
    if (e0 == std::string::npos || jin.size() <= nat.size()) return flat();
    const size_t E = e0 + kEnd.size(), ins = jin.size() - nat.size();
    if (jin.compare(0, E, nat, 0, E) != 0 || jin.compare(E + ins, std::string::npos, nat, E, std::string::npos) != 0) return flat();
    const std::string_view region = std::string_view(jin).substr(E, ins);
    if (region.size() < kSys.size() + kEnd.size() || region.substr(0, kSys.size()) != kSys || region.substr(region.size() - kEnd.size()) != kEnd) return flat();
    // the inserted turns: <|im_start|>system\n BODY <|im_end|>\n, back to back, no markup inside a body. Otherwise the
    // whole region is ONE system turn whose body is data (markup in it stays text).
    struct Turn {
      size_t body_b, body_e;  // offsets in jin
    };
    std::vector<Turn> turns;
    for (size_t pos = 0; pos < region.size();) {
      const std::string_view rest = region.substr(pos);
      size_t end = rest.size() < kSys.size() || rest.substr(0, kSys.size()) != kSys ? std::string_view::npos : rest.find(kEnd, kSys.size());
      if (end == std::string_view::npos) {
        turns.clear();
        break;
      }
      const std::string_view body = rest.substr(kSys.size(), end - kSys.size());
      if (body.find("<|im_start|>") != std::string_view::npos || body.find("<|im_end|>") != std::string_view::npos) {
        turns.clear();
        break;
      }
      turns.push_back({E + pos + kSys.size(), E + pos + end});
      pos += end + kEnd.size();
    }
    if (turns.empty()) turns.push_back({E + kSys.size(), E + ins - kEnd.size()});
    std::vector<text::TextSpan> &s = *opt.spans;
    bool flag_e = true, has_e = false;
    for (const auto &x : nsp) {
      if (x.begin < E) {
        s.push_back(x);
        flag_e = x.special;
      } else if (x.begin == E) {
        has_e = true;
      }
    }
    for (const Turn &t : turns) {
      s.push_back({t.body_b - kSys.size(), true});
      if (t.body_e > t.body_b) s.push_back({t.body_b, false});
      s.push_back({t.body_e, true});
    }
    if (!has_e && E < nat.size()) s.push_back({E + ins, flag_e});
    for (const auto &x : nsp)
      if (x.begin >= E) s.push_back({x.begin + ins, x.special});
  }
  bool thinking(const Value *v) const override { return base_->thinking(v); }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override { return base_->parser(thinking, tools); }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override { return base_->parser(thinking, tools); }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override { return base_->parser_no_tool_calls(thinking); }
  void finish_content(std::string &content, bool tool_markup) const override { base_->finish_content(content, tool_markup); }
  bool exclude_tools_on_none() const override { return base_->exclude_tools_on_none(); }
  bool native_spans() const override { return base_->native_spans(); }
  const Value *effort_alias(const Value *e, Value &store) const override { return base_->effort_alias(e, store); }
  const Value *effort_for(const text::ChatOptions &opt, Value &store) const override { return base_->effort_for(opt, store); }
  std::vector<std::string_view> reasoning_efforts() const override { return base_->reasoning_efforts(); }
  std::string_view default_reasoning_effort() const override { return base_->default_reasoning_effort(); }
  std::shared_ptr<const core::ConstraintSpec> content_constraint(std::shared_ptr<const core::ConstraintSpec> inner,
                                                                 const text::Tokenizer &tok) const override {
    return base_->content_constraint(std::move(inner), tok);
  }

 private:
  std::unique_ptr<text::ChatFormat> base_;
  std::shared_ptr<const text::jinja::Template> tpl_;
  Value globals_;
  bool keep_developer_;
  bool is_hy41_ = false;
  std::string image_placeholder_;
};

}  // namespace

std::unique_ptr<ChatFormat> make_jinja_chat_format(std::unique_ptr<ChatFormat> base, std::shared_ptr<const jinja::Template> tpl, json::Value globals,
                                                   bool keep_developer, std::string image_placeholder) {
  return std::make_unique<JinjaChat>(std::move(base), std::move(tpl), std::move(globals), keep_developer, std::move(image_placeholder));
}

std::unique_ptr<ChatFormat> make_chat_format(ChatTemplate t) {
  if (t == ChatTemplate::flint) return std::make_unique<Glm47Chat>();
  if (t == ChatTemplate::hy41) return std::make_unique<Hy41Chat>();
  if (t == ChatTemplate::dsv41) return std::make_unique<Dsv41Chat>();
  return std::make_unique<Qwen3Chat>(t);
}

}  // namespace xenithium:text
