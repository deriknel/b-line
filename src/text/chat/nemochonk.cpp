// NemoChonk Nano, text-only Tekken v15 (mistral_common 1.13.1).
#include <algorithm>
#include "chat_internal.hpp"
#include "xenithium/text/chat_formats.hpp"

#include <unordered_map>
#include <unordered_set>

namespace xenithium::text {
namespace {
using namespace chat::detail;
using std::string_view;

constexpr string_view kCall = "[TOOL_CALLS]";
constexpr string_view kArgs = "[ARGS]";
constexpr string_view kThink = "[THINK]";
constexpr string_view kEndThink = "[/THINK]";
constexpr string_view kEos = "</s>";

// The prompt ends outside the reasoning block. Calls form a suffix with no end
// delimiter. Buffer that suffix so a truncated JSON object is never dispatched.
class NemoParser final : public OutputParser {
 public:
  NemoParser(bool tools, const Value *schemas) : tools_(tools), restricted_(schemas != nullptr) {
    if (schemas) {
      for (const auto &t : schemas->arr)
        if (const auto *fn = t.get_object("function"))
          if (const auto *name = fn->get_string("name")) names_.insert(*name);
    }
  }

  void feed(string_view s, std::vector<Delta> &out) override {
    if (done_) return;
    pending_.append(s);
    if (!markup_) drain(out, false);
  }
  void finish(std::vector<Delta> &out) override {
    if (done_) return;
    if (!markup_) drain(out, true);
    if (markup_ && tools_) parse_calls(out);
    done_ = true;
  }
  int tool_calls() const override { return count_; }
  bool tool_markup() const override { return markup_; }

 private:
  bool tools_, restricted_, thinking_ = false, done_ = false, markup_ = false;
  std::unordered_set<std::string> names_;
  std::string pending_;
  int count_ = 0;

  void drain(std::vector<Delta> &out, bool final) {
    string_view s = pending_;
    size_t start = 0, i = 0;
    auto emit = [&] {
      if (i > start) out.push_back({thinking_ ? Delta::reasoning : Delta::content, std::string(s.substr(start, i - start))});
    };
    while (i < s.size()) {
      if (s[i] != '[' && s[i] != '<') {
        ++i;
        continue;
      }
      const auto rest = s.substr(i);
      string_view hit;
      bool partial = false;
      for (auto tag : {kThink, kEndThink, kCall, kEos}) {
        if (thinking_ && tag == kCall) continue;  // a mention inside reasoning is not a tool call
        if (starts_with(rest, tag)) hit = tag;
        else if (starts_with(tag, rest)) partial = true;
      }
      if (hit.empty()) {
        if (partial && !final) break;
        ++i;
        continue;
      }
      emit();
      i += hit.size();
      start = i;
      if (hit == kCall) {
        markup_ = true;
        break;
      }
      if (hit == kEos) {
        done_ = true;
        pending_.clear();
        return;
      }
      thinking_ = hit == kThink;
    }
    emit();
    pending_.erase(0, i);
  }

  // Delimit calls only between JSON objects. A string argument can itself
  // contain braces, escaped quotes, or the literal text "[TOOL_CALLS]".
  void parse_calls(std::vector<Delta> &out) {
    string_view tail = pending_;
    while (!tail.empty()) {
      const size_t args = tail.find(kArgs);
      if (args == npos) return;
      const auto name = std::string(py_strip(tail.substr(0, args)));
      if (name.empty() || name.find_first_of("[]<> \t\r\n") != npos) return;
      tail.remove_prefix(args + kArgs.size());
      tail.remove_prefix(skip_space(tail, 0));
      if (tail.empty() || tail[0] != '{') return;
      size_t i = 0, depth = 0;
      bool quoted = false, escaped = false;
      while (i < tail.size()) {
        char ch = tail[i++];
        if (escaped) escaped = false;
        else if (quoted && ch == '\\') escaped = true;
        else if (ch == '"') quoted = !quoted;
        else if (!quoted && ch == '{') ++depth;
        else if (!quoted && ch == '}' && --depth == 0) break;
      }
      const auto raw = tail.substr(0, i);
      Value value;
      if (depth || !json::parse(raw, value) || !value.is_object()) return;
      tail.remove_prefix(i);
      tail.remove_prefix(skip_space(tail, 0));
      if (!tail.empty() && tail != kEos && !starts_with(tail, kCall)) return;
      if (!restricted_ || names_.count(name)) {
        out.push_back({Delta::tool_start, name, count_});
        out.push_back({Delta::tool_args, std::string(raw), count_++});
      }
      if (!starts_with(tail, kCall)) return;
      tail.remove_prefix(kCall.size());
    }
  }
};

class NemoChat final : public ChatFormat {
 public:
  bool thinking(const Value *) const override { return false; }
  bool native_spans() const override { return true; }
  std::vector<string_view> reasoning_efforts() const override { return {"low", "high", "max"}; }
  string_view default_reasoning_effort() const override { return "high"; }
  // Generic OpenAI-compatible clients also send these effort names.
  const Value *effort_alias(const Value *effort, Value &store) const override {
    if (!effort || !effort->is_string()) return effort;
    if (effort->str == "minimal") store = Value::string("low");
    else if (effort->str == "medium") store = Value::string("high");
    else if (effort->str == "xhigh") store = Value::string("max");
    else return effort;
    return &store;
  }
  std::unique_ptr<OutputParser> parser(bool, bool tools) const override {
    return std::make_unique<NemoParser>(tools, nullptr);
  }
  std::unique_ptr<OutputParser> parser(bool, const Value *tools) const override {
    return std::make_unique<NemoParser>(tools && !tools->arr.empty(), tools);
  }

  bool render(const Value &messages, const Value *tools, const ChatOptions &opt,
              std::string &out, std::string &err) const override {
    out.clear();
    if (opt.spans) opt.spans->clear();
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, true, opt.images)) return false;
    string_view effort = default_reasoning_effort();
    Value alias;
    if (const Value *e = effort_for(opt, alias); e && !e->is_null())
      effort = e->is_string() ? string_view(e->str) : string_view();
    if (opt.enable_thinking == Flag::no || (effort != "low" && effort != "high" && effort != "max"))
      return fail(err, "NemoChonk requires reasoning. Choose reasoning_effort low, high or max.");

    Value schemas = Value::array();
    if (tools && !tools->is_null() && !(tools->is_array() && tools->arr.empty())) {
      if (!normalise_tools(*tools, schemas.arr, err)) return false;
      for (auto &t : schemas.arr) {
        t.erase("defer_loading");
        auto &fn = *t.get("function");
        fn.erase("strict");
        fn.erase("defer_loading");
        if (!fn.get_string("description")) fn.set("description", Value::string(""));
        if (!fn.get_object("parameters")) fn.set("parameters", Value::object());
      }
    }

    auto append = [&](string_view s, bool special) {
      if (s.empty()) return;
      if (opt.spans && (opt.spans->empty() || opt.spans->back().special != special))
        opt.spans->push_back({out.size(), special});
      out.append(s);
    };
    auto token = [&](string_view s) { append(s, true); };
    auto data = [&](string_view s) { append(s, false); };
    token("<s>");
    bool first_user = true;
    for (size_t i = 0; i < msgs.size(); ++i) {
      const auto &m = msgs[i];
      if (m.role == "system" || m.role == "developer") {
        token("[SYSTEM_PROMPT]");
        data(m.content());
        token("[/SYSTEM_PROMPT]");
      } else if (m.role == "user") {
        if (first_user) {
          if (!schemas.arr.empty()) {
            token("[AVAILABLE_TOOLS]");
            data(json::dump(schemas, json::Style::python));
            token("[/AVAILABLE_TOOLS]");
          }
          Value settings = Value::object();
          settings.set("reasoning_effort", Value::string(effort));
          token("[MODEL_SETTINGS]");
          data(json::dump(settings, json::Style::python));
          token("[/MODEL_SETTINGS]");
          first_user = false;
        }
        token("[INST]");
        bool seen = false;
        for (;; ++i) {
          const auto &user = msgs[i];
          if (std::find(user.image.begin(), user.image.end(), 1) == user.image.end()) {
            const std::string text = user.content();
            if (!text.empty()) {
              if (seen) data("\n\n");
              data(text);
              seen = true;
            }
          } else {
            // Content chunks in the order sent, as mistral_common encodes them: text as data, an image as
            // its placeholder (the server replaces each [IMG] by the image's rows and break / end tokens).
            if (seen) data("\n\n");
            for (size_t k = 0; k < user.parts.size(); ++k) {
              if (k < user.image.size() && user.image[k] == 1) token("[IMG]");
              else if (k < user.image.size() && user.image[k]) return fail(err, "NemoChonk takes images, not video.");
              else data(user.parts[k]);
            }
            seen = true;
          }
          if (i + 1 == msgs.size() || msgs[i + 1].role != "user") break;
        }
        token("[/INST]");
      } else if (m.role == "assistant") {
        // The shared OpenAI normalizer folds thinking content parts into
        // text. Split off the v15 leading thought chunk before joining turns.
        std::string text;
        std::vector<const ToolCall *> calls;
        bool thought = false;
        for (;; ++i) {
          auto &part = msgs[i];
          const Value *reason = part.reasoning;
          if (const auto *chunks = messages.arr[i].get_array("content")) {
            for (size_t j = 0; j < chunks->arr.size(); ++j) {
              auto &chunk = chunks->arr[j];
              auto *kind = chunk.get_string("type");
              if (!kind || *kind != "thinking") continue;
              if (j || reason) return fail(err, "NemoChonk expects a single leading thinking part.");
              reason = chunk.get("thinking");
              part.parts.erase(part.parts.begin());
            }
          }
          if (reason && reason->is_string() && !reason->str.empty() && opt.preserve_thinking != Flag::no) {
            if (thought || !text.empty()) return fail(err, "NemoChonk reasoning must precede assistant text.");
            token(kThink);
            data(reason->str);
            token(kEndThink);
            thought = true;
          }
          const std::string content = part.content();
          if (!text.empty() && !content.empty()) text += "\n\n";
          text += content;
          for (const auto &call : part.calls) calls.push_back(&call);
          if (i + 1 == msgs.size() || msgs[i + 1].role != "assistant") break;
        }
        // The official encoder strips trailing ASCII spaces only for plain strings.
        if (!thought) while (!text.empty() && text.back() == ' ') text.pop_back();
        data(text);
        for (const auto *call : calls) {
          token(kCall);
          data(call->name);
          token(kArgs);
          data(json::dump(call->args, json::Style::python));
        }
        token(kEos);
        // v15 omits call IDs on the wire. Reorder parallel results by ID before stripping it.
        std::unordered_map<std::string, std::string> results;
        while (i + 1 < msgs.size() && msgs[i + 1].role == "tool") {
          const auto &result = msgs[++i];
          if (!result.tool_call_id || !result.tool_call_id->is_string())
            return fail(err, "NemoChonk requires tool_call_id on tool results.");
          Message original;
          if (!content_parts(messages.arr[i], "tool", "tool", original, false, err)) return false;
          if (!results.emplace(result.tool_call_id->str, original.content()).second)
            return fail(err, "Duplicate tool result ID.");
        }
        for (const auto *call : calls) {
          auto it = results.find(call->id);
          if (it == results.end()) return fail(err, "Missing or duplicate tool call ID.");
          token("[TOOL_RESULTS]");
          data(it->second);
          token("[/TOOL_RESULTS]");
          results.erase(it);
        }
        if (!results.empty()) return fail(err, "Unexpected tool result ID.");
      } else {
        return fail(err, "Unexpected NemoChonk role or unpaired tool result.");
      }
    }
    if (first_user) return fail(err, "NemoChonk requires a user message.");
    return true;
  }
};
}  // namespace

std::unique_ptr<ChatFormat> make_nemochonk_chat_format() { return std::make_unique<NemoChat>(); }
}  // namespace xenithium::text
