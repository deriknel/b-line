// Xenithium · host gate: Muse-Glimmer's output parser (parser_muse.cpp). No model, no device.
// Every output is fed whole, one byte at a time and in random chunks: the three must agree, and equal the expectation.
// The first two outputs are what the W4-g32 pack wrote on a B70 for those requests.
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
  auto f = text::open_chat_format("muse");
  check(f != nullptr, "open_chat_format(muse)");
  if (!f) return 1;
  json::Value tools;
  check(json::parse(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
        "city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":"object"},"metric":{"type":"boolean"}}}}},
        {"type":"function","function":{"name":"fs.read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])", tools), "tools json");

  const std::string call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                           "<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
  expect(*f, tools, no_tools, "answer", " to=self<|message|>17*23 = 391.<|eom|><|start|>assistant to=user<|message|>391",
         {"17*23 = 391.", "391", ""});
  expect(*f, tools, with_tools, "commentary and a call",
         " to=self<|message|>Need call get_weather<|eom|><|start|>assistant to=commentary<|message|>I'll check.<|eom|>"
         "<|start|>assistant to=get_weather<|message|>" + call,
         {"Need call get_weather", "I'll check.", R"(get_weather({"city": "Paris", "days": 3}))"});
  expect(*f, tools, with_tools, "two calls, typed values, a value over several lines",
         " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
         "<atem:parameter name=\"opts\">{\"a\": [1, 2]}</atem:parameter>\n<atem:parameter name=\"metric\">true</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=fs.read<|message|><atem:function_calls>\n"
         "<atem:invoke name=\"fs.read\">\n<atem:parameter name=\"path\">a\nb < c</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
         {"", "", R"(get_weather({"opts": {"a": [1, 2]}, "metric": true});fs.read({"path": "a\nb < c"}))"});
  expect(*f, tools, with_tools, "no recipient is the user", "<|message|>Hello <there> | you", {"", "Hello <there> | you", ""});
  expect(*f, tools, with_tools, "two reasoning messages, two content messages",
         " to=self<|message|>one<|eom|><|start|>assistant to=self<|message|>two<|eom|><|start|>assistant to=commentary<|message|>A<|eom|>"
         "<|start|>assistant to=user<|message|>B<|eot|>",
         {"one\n\ntwo", "A\n\nB", ""});
  expect(*f, tools, with_tools, "a tool the request does not have is content", " to=rm_rf<|message|><atem:invoke name=\"rm_rf\"></atem:invoke>",
         {"", "<atem:invoke name=\"rm_rf\"></atem:invoke>", ""});
  expect(*f, tools, no_tools, "a call with no tools is content", " to=get_weather<|message|>" + call, {"", call, ""});
  expect(*f, tools, choice_none, "tool_choice none drops the call",
         " to=commentary<|message|>Checking.<|eom|><|start|>assistant to=get_weather<|message|>" + call, {"", "Checking.", ""});
  expect(*f, tools, with_tools, "a call cut off by the token limit keeps what closed",
         " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:par",
         {"", "", R"(get_weather({"city": "Paris"}))"});
  std::printf("chat-muse: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
