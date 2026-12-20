// Xenithium · Muse-Glimmer's output parser and chat format: messages addressed to a recipient.
#include "chat_internal.hpp"
#include "xenithium/text/chat_formats.hpp"

namespace xenithium::text {
namespace {
using namespace chat::detail;
using std::string_view;

constexpr string_view kStart = "<|start|>", kMessage = "<|message|>", kEom = "<|eom|>", kEot = "<|eot|>";

// The reply is a run of messages. The prompt ends at "<|start|>assistant", so the output opens inside a header:
//   [ to=RECIPIENT]<|message|>BODY<|eom|><|start|>assistant to=RECIPIENT<|message|>BODY ... <|eot|>
// (the tokenizer keeps these four tokens in the decoded text: tokenizer.cpp). Recipient "self" is reasoning,
// "user" and "commentary" (and no recipient) are content, any other recipient is a tool call whose body is
//   <atem:function_calls><atem:invoke name="NAME"><atem:parameter name="K">V</atem:parameter>...</atem:invoke></atem:function_calls>
// one call a message. Parameter values are taken as written and typed by the tool's schema. Messages of one kind are
// joined with a blank line. A call to a name the request does not have, or with no tools in the request, is returned
// as content, as written. no_calls (tool_choice "none"): every call is dropped.
class MuseParser final : public OutputParser {
 public:
  MuseParser(bool tools, const Value *schemas, bool no_calls) : tools_(tools), no_calls_(no_calls), schemas_(schemas) {}

  void feed(string_view s, std::vector<Delta> &out) override {
    pending_.append(s);
    drain(out, false);
  }
  void finish(std::vector<Delta> &out) override {
    drain(out, true);
    if (!header_ && kind_ == call) end_call(out);
    pending_.clear();
  }
  int tool_calls() const override { return count_; }
  bool tool_markup() const override { return markup_; }

 private:
  enum Kind : uint8_t { reasoning, content, call };

  // the bytes at the end of s that may be the start of a marker: kept until more text arrives
  static size_t held(string_view s) {
    for (size_t n = std::min(s.size(), kMessage.size() - 1); n > 0; --n) {
      const string_view tail = s.substr(s.size() - n);
      for (string_view m : {kStart, kMessage, kEom, kEot})
        if (m.substr(0, n) == tail) return n;
    }
    return 0;
  }

  void drain(std::vector<Delta> &out, bool final) {
    for (;;) {
      const string_view s = pending_;
      if (header_) {
        const size_t m = s.find(kMessage);
        if (m == string_view::npos) {
          if (final) pending_.clear();  // a header with no body
          return;
        }
        open(s.substr(0, m));
        pending_.erase(0, m + kMessage.size());
        continue;
      }
      size_t end = string_view::npos, skip = 0;
      for (string_view m : {kEom, kEot, kStart}) {
        const size_t p = s.find(m);
        if (p < end) end = p, skip = m.size();
      }
      const bool closed = end != string_view::npos;
      const size_t take = closed ? end : final ? s.size() : s.size() - held(s);
      text(s.substr(0, take), out);
      if (!closed) {
        pending_.erase(0, take);
        return;
      }
      const bool start = s.substr(end, skip) == kStart;
      pending_.erase(0, end + skip);
      if (kind_ == call) end_call(out);
      // <|eom|> and <|eot|> leave the parser between messages: text there is dropped until the next header
      header_ = true;
      between_ = !start;
    }
  }

  void open(string_view header) {
    header_ = false;
    if (between_) {  // the header starts at <|start|>: drop what came before it
      const size_t p = header.rfind(kStart);
      header = p == string_view::npos ? string_view() : header.substr(p + kStart.size());
    }
    between_ = false;
    const size_t to = header.find("to=");
    recipient_ = to == string_view::npos ? std::string("user") : std::string(py_strip(header.substr(to + 3)));
    kind_ = recipient_ == "self" ? reasoning : recipient_ == "user" || recipient_ == "commentary" || recipient_.empty() ? content : call;
    first_ = true;
    body_.clear();
  }

  void text(string_view t, std::vector<Delta> &out) {
    if (t.empty()) return;
    if (kind_ == call) {
      body_ += t;
      return;
    }
    emit(kind_ == reasoning ? Delta::reasoning : Delta::content, t, out);
  }

  void emit(Delta::Kind k, string_view t, std::vector<Delta> &out) {
    bool &any = k == Delta::reasoning ? any_reasoning_ : any_content_;
    std::string piece;
    if (first_ && any) piece = "\n\n";
    first_ = false;
    any = true;
    piece += t;
    if (!out.empty() && out.back().kind == k) out.back().text += piece;
    else out.push_back({k, std::move(piece), 0});
  }

  static string_view attr_name(string_view tag) {
    const size_t a = tag.find("name=\"");
    if (a == string_view::npos) return {};
    const size_t b = tag.find('"', a + 6);
    return b == string_view::npos ? string_view() : tag.substr(a + 6, b - a - 6);
  }

  void end_call(std::vector<Delta> &out) {
    kind_ = content;
    markup_ = true;
    if (no_calls_) return;
    const string_view raw = body_;
    constexpr string_view inv = "<atem:invoke", par = "<atem:parameter", pend = "</atem:parameter>";
    std::string name = recipient_;
    if (const size_t i = raw.find(inv); i != string_view::npos)
      if (const size_t e = raw.find('>', i); e != string_view::npos)
        if (const string_view n = attr_name(raw.substr(i, e - i)); !n.empty()) name = std::string(n);
    Value args = Value::object();
    for (size_t pos = 0; (pos = raw.find(par, pos)) != string_view::npos;) {
      const size_t e = raw.find('>', pos);
      if (e == string_view::npos) break;
      const string_view key = attr_name(raw.substr(pos, e - pos));
      const size_t v1 = raw.find(pend, e + 1);
      const string_view value = raw.substr(e + 1, v1 == string_view::npos ? string_view::npos : v1 - e - 1);
      if (!key.empty()) args.set(std::string(key), Value::string(std::string(value)));
      if (v1 == string_view::npos) break;
      pos = v1 + pend.size();
    }
    if (!tools_ || !known(name)) {  // not a call this request can make: the reader sees what was written
      first_ = true;
      emit(Delta::content, raw, out);
      return;
    }
    fix_arg_types(args, schemas_, name);
    out.push_back({Delta::tool_start, name, count_});
    out.push_back({Delta::tool_args, json::dump(args, json::Style::python), count_});
    ++count_;
  }

  bool known(const std::string &name) const {
    if (!schemas_ || !schemas_->is_array()) return true;
    for (const auto &t : schemas_->arr) {
      const Value *f = t.get_object("function");
      const std::string *n = f ? f->get_string("name") : nullptr;
      if (n && *n == name) return true;
    }
    return false;
  }

  const bool tools_, no_calls_;
  const Value *schemas_;
  bool header_ = true, between_ = false, first_ = true, any_reasoning_ = false, any_content_ = false, markup_ = false;
  Kind kind_ = content;
  std::string pending_, recipient_, body_;
  int count_ = 0;
};

// Prompts come from the checkpoint's chat_template.jinja (the Jinja format wraps this one): there is no built-in
// renderer. The model always reasons; the template takes reasoning_effort low / medium / high / xhigh.
class MuseChat final : public ChatFormat {
 public:
  bool render(const Value &, const Value *, const ChatOptions &, std::string &, std::string &err) const override {
    err = "Muse-Glimmer has no built-in chat template: serve it with the checkpoint's chat_template.jinja";
    return false;
  }
  bool thinking(const Value *) const override { return true; }
  std::unique_ptr<OutputParser> parser(bool, bool tools) const override { return std::make_unique<MuseParser>(tools, nullptr, false); }
  std::unique_ptr<OutputParser> parser(bool, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return std::make_unique<MuseParser>(have, have ? tools : nullptr, false);
  }
  std::unique_ptr<OutputParser> parser_no_tool_calls(bool) const override { return std::make_unique<MuseParser>(false, nullptr, true); }
  bool exclude_tools_on_none() const override { return true; }
  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
  std::vector<string_view> reasoning_efforts() const override { return {"low", "medium", "high", "xhigh"}; }
  string_view default_reasoning_effort() const override { return "xhigh"; }
};

}  // namespace

std::unique_ptr<ChatFormat> make_muse_chat_format() { return std::make_unique<MuseChat>(); }

}  // namespace xenithium:text
