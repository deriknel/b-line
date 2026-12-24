// Xenithium · host gate: Hy4.1-flash's chat format (Hy41Chat, formats.cpp). No model, no device.
// Every output is fed whole, one byte at a time and in random chunks: the three must agree, and equal the expectation.
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "xenithium/text/chat.hpp"
#include "xenithium/text/chat_formats.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace json = xenithium::json;
namespace text = xenithium::text;
int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string &what) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::printf("FAIL  %s\n", what.c_str());
  }
}

struct Parsed {
  std::string reasoning, content, calls;  // calls: name(args) joined with ';'
  bool operator==(const Parsed &o) const { return reasoning == o.reasoning && content == o.content && calls == o.calls; }
};

Parsed fold(const std::vector<text::Delta> &d) {
  Parsed p;
  for (const auto &x : d) {
    if (x.kind == text::Delta::reasoning) p.reasoning += x.text;
    else if (x.kind == text::Delta::content) p.content += x.text;
    else if (x.kind == text::Delta::tool_start) p.calls += (p.calls.empty() ? "" : ";") + x.text;
    else p.calls += "(" + x.text + ")";
  }
  return p;
}

enum Mode { with_tools, no_tools, choice_none };

Parsed run(const text::ChatFormat &f, const json::Value &tools, Mode mode, const std::string &out, int chunk, unsigned seed) {
  auto p = mode == choice_none ? f.parser_no_tool_calls(true) : mode == no_tools ? f.parser(true, false) : f.parser(true, &tools);
  std::vector<text::Delta> d;
  std::mt19937 rng(seed);
  for (size_t i = 0; i < out.size();) {
    const size_t n = chunk > 0 ? static_cast<size_t>(chunk) : chunk == 0 ? out.size() : 1 + rng() % 9;
    p->feed(std::string_view(out).substr(i, n), d);
    i += std::min(n, out.size() - i);
  }
  p->finish(d);
  return fold(d);
}

void expect(const text::ChatFormat &f, const json::Value &tools, Mode mode, const std::string &name, const std::string &out,
            const Parsed &want) {
  const Parsed whole = run(f, tools, mode, out, 0, 0);
  check(whole == want, name + ": whole\n  reasoning " + whole.reasoning + "\n  content " + whole.content + "\n  calls " + whole.calls);
  check(run(f, tools, mode, out, 1, 0) == whole, name + ": one byte at a time");
  for (unsigned s = 1; s <= 20; ++s) check(run(f, tools, mode, out, -1, s) == whole, name + ": random chunks");
}
}  // namespace

int main() {
  auto f = text::open_chat_format("hy41");
  check(f != nullptr, "open_chat_format(hy41)");
  if (!f) return 1;
  json::Value tools;
  check(json::parse(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
        "city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":"object"},"metric":{"type":"boolean"}}}}},
        {"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{}}}}])", tools), "tools json");
  // the short tags below, as the model writes them
  const auto hy = [](std::string s) {
    for (const char *n : {"think", "tool_calls", "tool_call", "arg_key", "arg_value"})
      for (const char *o : {"<", "</"}) {
        const std::string from = std::string(o) + n + ">", to = std::string(o) + n + ":opensource>";
        for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size()) s.replace(p, from.size(), to);
      }
    return s;
  };
  const std::string call = hy("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>");
  const std::string args = R"(get_weather({"city": "Paris", "days": 3}))";
  expect(*f, tools, no_tools, "answer", hy("17*23 = 391.</think>391"), {"17*23 = 391.", "391", ""});
  expect(*f, tools, with_tools, "text and a call", hy("Need it.</think>I'll check.<tool_calls>") + call + hy("</tool_calls>"), {"Need it.", "I'll check.", args});
  expect(*f, tools, with_tools, "two calls, typed values, no arguments",
         hy("</think><tool_calls><tool_call>get_weather<arg_key>opts</arg_key><arg_value>{\"a\": [1, 2]}</arg_value><arg_key>metric</arg_key>"
            "<arg_value>true</arg_value></tool_call><tool_call>now</tool_call></tool_calls>"),
         {"", "", R"(get_weather({"opts": {"a": [1, 2]}, "metric": true});now({}))"});
  expect(*f, tools, with_tools, "a value with markup and lines of its own",
         hy("</think><tool_calls><tool_call>get_weather<arg_key>city</arg_key><arg_value>") + "a < b:\n<b>c</b> <tool_call>" + hy("</arg_value></tool_call></tool_calls>"),
         {"", "", R"(get_weather({"city": "a < b:\n<b>c</b> <tool_call>"}))"});
  expect(*f, tools, with_tools, "plain <think> and <tool_call> are text", hy("r</think>") + "Use <think> and <tool_call>.", {"r", "Use <think> and <tool_call>.", ""});
  expect(*f, tools, choice_none, "tool_choice none drops the call", hy("r</think>Checking.<tool_calls>") + call + hy("</tool_calls>"), {"r", "Checking.", ""});
  expect(*f, tools, with_tools, "a call cut off by the token limit keeps what closed",
         hy("</think><tool_calls><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>da"), {"", "", R"(get_weather({"city": "Paris"}))"});

  // the template takes no_think and high only
  const auto effort = [&](const char *word, text::Flag on) {
    json::Value w = json::Value::string(word ? word : ""), store;
    text::ChatOptions o;
    o.reasoning_effort = word ? &w : nullptr;
    o.enable_thinking = on;
    const json::Value *e = f->effort_for(o, store);
    return e && e->is_string() ? e->str : std::string("unset");
  };
  using text::Flag;
  for (const char *w : {"none", "off", "no_think", "NONE"}) check(effort(w, Flag::unset) == "no_think", std::string("effort ") + w);
  for (const char *w : {"minimal", "low", "medium", "high", "xhigh", "max"}) check(effort(w, Flag::unset) == "high", std::string("effort ") + w);
  check(effort(nullptr, Flag::unset) == "unset" && effort(nullptr, Flag::no) == "no_think" && effort("high", Flag::no) == "no_think", "enable_thinking=false is no_think");
  check(effort("banana", Flag::unset) == "banana", "an unknown word goes to the template, which refuses it");
  std::printf("chat-hy41: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
