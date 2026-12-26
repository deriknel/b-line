// B-Line host gate: Ling-3.3-flash (Bailing V3) chat format renderer and streaming tool/reasoning parser.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/text/chat.hpp"
#include "xenithium/util/json.hpp"

using namespace xenithium;

namespace {

int g_pass = 0, g_fail = 0;

void check(bool ok, const std::string &what) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

struct Parsed {
  std::string reasoning, content, calls;
  bool operator==(const Parsed &o) const {
    return reasoning == o.reasoning && content == o.content && calls == o.calls;
  }
};

Parsed fold(const std::vector<text::Delta> &ds) {
  Parsed p;
  for (const auto &d : ds) {
    if (d.kind == text::Delta::reasoning) p.reasoning += d.text;
    else if (d.kind == text::Delta::content) p.content += d.text;
    else if (d.kind == text::Delta::tool_start) {
      if (!p.calls.empty()) p.calls += ';';
      p.calls += d.text + '(';
    } else if (d.kind == text::Delta::tool_args) {
      p.calls += d.text + ')';
    }
  }
  return p;
}

enum Mode { no_tools, with_tools, choice_none };

Parsed run(const text::ChatFormat &f, const json::Value &tools, Mode mode, const std::string &out, int chunk, unsigned seed) {
  auto p = mode == choice_none ? f.parser_no_tool_calls(true)
                               : mode == no_tools ? f.parser(true, false) : f.parser(true, &tools);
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

void expect(const text::ChatFormat &f, const json::Value &tools, Mode mode, const std::string &name,
            const std::string &out, const Parsed &want) {
  const Parsed whole = run(f, tools, mode, out, 0, 0);
  check(whole == want, name + ": whole\n  reasoning=" + whole.reasoning + "\n  content=" + whole.content + "\n  calls=" + whole.calls);
  check(run(f, tools, mode, out, 1, 0) == whole, name + ": one byte at a time");
  for (unsigned s = 1; s <= 20; ++s) check(run(f, tools, mode, out, -1, s) == whole, name + ": random chunks");
}

}  // namespace

int main() {
  auto f = text::open_chat_format("ling33");
  check(f != nullptr, "open_chat_format(ling33)");
  if (!f) return 1;

  json::Value tools;
  check(json::parse(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
        "city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":"object"},"metric":{"type":"boolean"}}}}},
        {"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{}}}}])", tools), "tools json");

  const std::string call = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>"
                           "\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>";
  const std::string want_call = R"(get_weather({"city": "Paris", "days": 3}))";

  expect(*f, tools, no_tools, "reasoning + answer",
         "17 * 23 = 391.</think>391<|role_end|>",
         {"17 * 23 = 391.", "391", ""});

  expect(*f, tools, with_tools, "reasoning + text + tool call",
         "Need weather.</think>Checking now.\n" + call + "<|role_end|>",
         {"Need weather.", "Checking now.", want_call});

  expect(*f, tools, with_tools, "two calls, typed values, no-arg tool",
         "</think><tool_call>get_weather\n<arg_key>opts</arg_key>\n<arg_value>{\"a\": [1, 2]}</arg_value>"
         "\n<arg_key>metric</arg_key>\n<arg_value>true</arg_value>\n</tool_call>\n"
         "<tool_call>now\n</tool_call>",
         {"", "", R"(get_weather({"opts": {"a": [1, 2]}, "metric": true});now({}))"});

  expect(*f, tools, with_tools, "multiline and angle-bracket arg_value",
         "</think><tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>a < b:\n<b>c</b></arg_value>\n</tool_call>",
         {"", "", R"(get_weather({"city": "a < b:\n<b>c</b>"}))"});

  expect(*f, tools, choice_none, "tool_choice none suppresses call",
         "r</think>Checking." + call,
         {"r", "Checking.", ""});

  expect(*f, tools, with_tools, "truncated call keeps closed args",
         "</think><tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>da",
         {"", "", R"(get_weather({"city": "Paris"}))"});

  // Built-in renderer checks (thinking ON, thinking OFF, tools, observations)
  json::Value msgs;
  check(json::parse(R"([
    {"role":"system","content":"You are helpful."},
    {"role":"user","content":"Weather in Paris?"},
    {"role":"assistant","reasoning_content":"Check tool","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"days\":3}"}}]},
    {"role":"tool","tool_call_id":"c1","content":"22C sunny"}
  ])", msgs), "msgs json");

  std::string rendered, err;
  text::ChatOptions opt;
  opt.enable_thinking = text::Flag::yes;
  check(f->render(msgs, &tools, opt, rendered, err), "render thinking ON: " + err);
  check(rendered.find("<role>SYSTEM</role>You are helpful.") == 0, "system role marker");
  check(rendered.find("detailed thinking on<|role_end|>") != std::string::npos, "detailed thinking on");
  check(rendered.find("<role>HUMAN</role>Weather in Paris?<|role_end|>") != std::string::npos, "human role marker");
  check(rendered.find("<role>OBSERVATION</role>\n<tool_response>\n22C sunny\n</tool_response><|role_end|>") != std::string::npos, "observation tool_response");
  check(rendered.ends_with("<role>ASSISTANT</role>\n<think>") && f->thinking(nullptr), "thinking ON ends with <think> and default thinking true");

  opt.enable_thinking = text::Flag::no;
  check(f->render(msgs, nullptr, opt, rendered, err), "render thinking OFF: " + err);
  check(rendered.find("detailed thinking off<|role_end|>") != std::string::npos, "detailed thinking off");
  json::Value f_off = json::Value::boolean(false); check(!f->thinking(&f_off), "thinking(false) is false");
  check(rendered.ends_with("<role>ASSISTANT</role>\n<think></think>"), "thinking OFF ends with empty think block");

  // Optional live checkpoint template open check when LING33_TEST_SRC_DIR is set
  const char *env_src = std::getenv("LING33_TEST_SRC_DIR");
  const std::string ck_dir = (env_src && env_src[0]) ? std::string(env_src) : std::string();
  if (!ck_dir.empty() && std::filesystem::exists(ck_dir + "/chat_template.jinja")) {
    std::string note;
    auto jf = text::open_chat_format("ling33", ck_dir, "auto", &note);
    check(jf != nullptr, "open_chat_format(ling33, src-fp8, auto): " + note);
    std::string out2, err2;
    text::ChatOptions opt2;
    opt2.enable_thinking = text::Flag::yes;
    check(jf->render(msgs, &tools, opt2, out2, err2), "src-fp8 auto render: " + err2);
    check(out2.find("<role>HUMAN</role>") != std::string::npos, "src-fp8 auto render has HUMAN");
    check(out2.ends_with("<role>ASSISTANT</role>\n<think>"), "src-fp8 auto render ends with ASSISTANT think");
  }

  std::printf("chat-ling33: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
