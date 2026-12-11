// Host-only gate for the per-effort thinking budgets: an example table (
// minimal=512 ... max=12288, default=8192), the request fields clients send (reasoning_effort, the reasoning.effort alias,
// chat_template_kwargs.reasoning_effort / enable_thinking, thinking_token_budget) and the command line (--thinking-budget-table,
// XEN_THINKING_BUDGET_TABLE). Every expectation is a rule of server/thinking_budget.hpp.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../tools/server/options.hpp"
#include "xenithium/serve/options.hpp"
#include "xenithium/server/chat_request.hpp"
#include "xenithium/server/thinking_budget.hpp"
#include "xenithium/util/json.hpp"

namespace sv = xenithium::server;
namespace json = xenithium::json;
namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
const char *kTable = "minimal=512,low=512,medium=2048,high=4096,xhigh=8192,max=12288,ultra=12288,default=8192";

int budget(const sv::ThinkingTable &t, const std::string &body, bool thinking_off = false) {
  json::Value v;
  std::string err;
  if (!json::parse(body, v, &err)) { std::printf("bad json in gate: %s\n", err.c_str()); ++g_failures; return -99; }
  return sv::thinking_budget_for(t, v, thinking_off);
}
int parse_line(const std::vector<const char *> &args, xenithium::serve::Options &o) {
  std::vector<char *> argv;
  for (const char *a : args) argv.push_back(const_cast<char *>(a));
  return xenithium::server_cli::parse(static_cast<int>(argv.size()), argv.data(), o);
}
}  // namespace

int main() {
  std::printf("== thinking-effort gate ==\n");
  sv::ThinkingTable t;
  std::string err;
  expect(sv::parse_thinking_table(kTable, t, err) && t.on, "the reference table parses");
  expect(t.by_effort.size() == 7 && t.def == 8192 && t.by_effort["minimal"] == 512 && t.by_effort["max"] == 12288, "7 efforts + default 8192");
  expect(sv::thinking_table_engine_default(t) == 8192, "engine-wide default = the table's default");

  struct C { const char *body; int want; const char *what; };
  const std::vector<C> cases = {
      {R"({"messages":[]})", 8192, "no effort sent -> default 8192"},
      {R"({"reasoning_effort":"minimal"})", 512, "minimal -> 512"},
      {R"({"reasoning_effort":"low"})", 512, "low -> 512"},
      {R"({"reasoning_effort":"medium"})", 2048, "medium -> 2048"},
      {R"({"reasoning_effort":"high"})", 4096, "high -> 4096"},
      {R"({"reasoning_effort":"xhigh"})", 8192, "xhigh -> 8192"},
      {R"({"reasoning_effort":"max"})", 12288, "max -> 12288"},
      {R"({"reasoning_effort":"ultra"})", 12288, "ultra -> 12288"},
      {R"({"reasoning_effort":" HIGH "})", 4096, "case and spaces are ignored"},
      {R"({"reasoning_effort":"weird"})", 8192, "an effort the table does not name -> default"},
      {R"({"reasoning_effort":"none"})", -1, "none -> no budget"},
      {R"({"reasoning_effort":"off"})", -1, "off -> no budget"},
      {R"({"reasoning_effort":"false"})", -1, "false -> no budget"},
      {R"({"reasoning_effort":"0"})", -1, "\"0\" -> no budget"},
      {R"({"reasoning_effort":0})", -1, "0 -> no budget"},
      {R"({"reasoning_effort":"disabled"})", -1, "disabled -> no budget"},
      {R"({"reasoning_effort":"auto"})", 8192, "auto = unset -> default"},
      {R"({"reasoning_effort":null})", 8192, "null = unset -> default"},
      {R"({"reasoning":{"effort":"medium"}})", 2048, "OpenRouter-style alias reasoning.effort=medium -> 2048"},
      {R"({"reasoning":{"effort":"Max"}})", 12288, "alias is lower-cased"},
      {R"({"reasoning":{"effort":"none"}})", -1, "alias none -> no budget"},
      {R"({"reasoning":{"effort":"bogus"}})", 8192, "alias with an unknown value is ignored -> default"},
      {R"({"reasoning":{"effort":"low"},"reasoning_effort":"high"})", 4096, "the top-level field wins over the alias"},
      {R"({"chat_template_kwargs":{"reasoning_effort":"low"}})", 512, "chat_template_kwargs.reasoning_effort=low -> 512"},
      {R"({"chat_template_kwargs":{"reasoning_effort":"off"}})", -1, "chat_template_kwargs effort off -> no budget"},
      {R"({"reasoning_effort":"high","chat_template_kwargs":{"reasoning_effort":"low"}})", 4096, "top level beats kwargs"},
      {R"({"reasoning_effort":"high","thinking_token_budget":300})", 300, "the request's own thinking_token_budget wins"},
      {R"({"thinking_token_budget":-1})", -1, "a negative own budget = none"},

      {R"({"reasoning":{"effort":"off"}})", -1, "alias off (Qwen4's own name) -> no budget"},
      {R"({"reasoning":{"effort":" OFF "}})", -1, "alias off, any case -> no budget"},
      {R"({"reasoning_effort":false})", -1, "the JSON false -> no budget"},
      {R"({"chat_template_kwargs":{"reasoning_effort":false}})", -1, "chat_template_kwargs effort false -> no budget"},
      {R"({"reasoning_effort":true})", 8192, "the JSON true is not an effort -> default"},
  };
  for (const C &c : cases) expect(budget(t, c.body) == c.want, std::string(c.what) + " (" + c.body + ")");
  expect(budget(t, R"({"reasoning_effort":"high"})", true) == -1, "enable_thinking=false -> no budget");
  expect(budget(t, R"({"thinking_token_budget":50})", true) == 50, "enable_thinking=false: the request's own budget is still passed (the engine ignores it: no open block)");

  // the template options agree with the budget: an "off" alias / a JSON false turn thinking off
  auto thinking = [&](const std::string &body) {
    json::Value v, alias;
    std::string err;
    if (!json::parse(body, v, &err)) { ++g_failures; return std::string("bad json"); }
    xenithium::text::ChatOptions opt;
    const json::Value *et = sv::chat_reasoning_options(v, v.get_object("chat_template_kwargs"), opt, alias);
    const std::string eff = opt.reasoning_effort && opt.reasoning_effort->is_string() ? opt.reasoning_effort->str : "-";
    return std::string(!et ? "unset" : (et->is_bool() && et->b) ? "on" : "off") + "/" + eff;
  };
  expect(thinking(R"({"reasoning":{"effort":"off"}})") == "off/off", "alias off: thinking off, the template sees effort off (got " + thinking(R"({"reasoning":{"effort":"off"}})") + ")");
  expect(thinking(R"({"reasoning_effort":false})") == "off/-", "reasoning_effort false: thinking off (got " + thinking(R"({"reasoning_effort":false})") + ")");
  expect(thinking(R"({"chat_template_kwargs":{"reasoning_effort":false}})") == "off/-", "kwargs effort false: thinking off");
  expect(thinking(R"({"reasoning":{"effort":"high"}})") == "on/high", "alias high: thinking on, effort high");
  // kept on purpose (the reference template's rule, "off wins"): enable_thinking true + effort off renders off, no 400
  expect(thinking(R"({"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"off"}})") == "off/off", "enable_thinking true + effort off: off wins (reference template rule)");
  // top-level enable_thinking (bool): same meaning as chat_template_kwargs.enable_thinking; explicit kwargs wins
  expect(thinking(R"({"enable_thinking":false})") == "off/-", "top-level enable_thinking=false -> off");
  expect(thinking(R"({"enable_thinking":true})") == "on/-", "top-level enable_thinking=true -> on");
  expect(thinking(R"({"enable_thinking":null})") == "unset/-", "top-level enable_thinking=null -> unset");
  expect(thinking(R"({"enable_thinking":false,"reasoning_effort":"high"})") == "off/high", "top-level enable_thinking=false beats reasoning_effort=high");
  expect(thinking(R"({"enable_thinking":true,"reasoning_effort":"off"})") == "off/off", "top-level enable_thinking=true + effort off: off wins");
  expect(thinking(R"({"enable_thinking":false,"chat_template_kwargs":{"preserve_thinking":true}})") == "off/-", "top-level enable_thinking=false applies when kwargs omits it");
  expect(thinking(R"({"enable_thinking":false,"chat_template_kwargs":{"enable_thinking":true}})") == "on/-", "explicit chat_template_kwargs.enable_thinking=true wins over top-level false");
  expect(thinking(R"({"enable_thinking":true,"chat_template_kwargs":{"enable_thinking":false}})") == "off/-", "explicit chat_template_kwargs.enable_thinking=false wins over top-level true");

  sv::ThinkingTable nodef;
  expect(sv::parse_thinking_table("low=100,high=900", nodef, err) && nodef.def == -1 && sv::thinking_table_engine_default(nodef) == 900, "no default entry: engine default = the largest entry");
  expect(budget(nodef, R"({"reasoning_effort":"low"})") == 100 && budget(nodef, R"({"messages":[]})") == -1 && budget(nodef, R"({"reasoning_effort":"max"})") == -1,
         "no default entry: unlisted / unsent efforts get no budget (vLLM: table.get(default) is None)");
  sv::ThinkingTable dash;
  expect(sv::parse_thinking_table("low=-1,default=64", dash, err) && budget(dash, R"({"reasoning_effort":"low"})") == -1, "an entry of -1 = no budget for that effort");
  sv::ThinkingTable empty;
  expect(sv::parse_thinking_table("", empty, err) && !empty.on && budget(empty, R"({"reasoning_effort":"low"})") == -1, "an empty table is off");
  sv::ThinkingTable badt;
  expect(!sv::parse_thinking_table("low", badt, err) && !err.empty(), "a malformed entry is refused");
  expect(!sv::parse_thinking_table("low=abc", badt, err), "a non-number is refused");
  expect(!sv::parse_thinking_table("low=-5", badt, err), "-5 is refused");

  // the command line
  ::unsetenv("XEN_THINKING_BUDGET");
  ::unsetenv("XEN_THINKING_BUDGET_TABLE");
  xenithium::serve::Options o;
  expect(parse_line({"xenithium-server", "--model", "/tmp", "--thinking-budget-table", kTable}, o) == -1, "options: --thinking-budget-table validates");
  expect(o.thinking_budget == 8192 && o.thinking_budget_table == kTable, "options: the table switches the engine on at its default (8192)");
  xenithium::serve::Options o2;
  expect(parse_line({"xenithium-server", "--model", "/tmp", "--thinking-budget", "100", "--thinking-budget-table", kTable}, o2) == -1 &&
             o2.thinking_budget == 100, "options: an explicit --thinking-budget stays as the engine default");
  xenithium::serve::Options o3;
  expect(parse_line({"xenithium-server", "--model", "/tmp", "--thinking-budget-table", "low=x"}, o3) == 2, "options: a bad table exits 2");
  ::setenv("XEN_THINKING_BUDGET_TABLE", kTable, 1);
  xenithium::serve::Options o4;
  expect(parse_line({"xenithium-server", "--model", "/tmp"}, o4) == -1 && o4.thinking_budget == 8192 && o4.thinking_budget_table == kTable,
         "options: XEN_THINKING_BUDGET_TABLE names the same setting");
  ::unsetenv("XEN_THINKING_BUDGET_TABLE");

  // --default-thinking: an effort keys the table when the request sends none; the request's own effort wins
  {
    json::Value none, own;
    std::string jerr;
    json::parse(R"({"messages":[]})", none, &jerr);
    json::parse(R"({"reasoning_effort":"xhigh"})", own, &jerr);
    expect(sv::thinking_budget_for(t, none, false, sv::default_effort_of("low")) == 512, "default thinking low: no effort sent -> low's 512");
    expect(sv::thinking_budget_for(t, own, false, sv::default_effort_of("low")) == 8192, "default thinking low: the request's xhigh wins -> 8192");
    expect(sv::thinking_budget_for(t, none, false, sv::default_effort_of("off")) == 8192 && sv::default_effort_of("on").empty(),
           "default thinking on / off name no effort -> the table's default");
  }
  for (const char *v : {"on", "off", "low", "high", "xhigh"}) {
    xenithium::serve::Options od;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--default-thinking", v}, od) == -1 && od.default_thinking == v,
           std::string("options: --default-thinking ") + v + " is accepted");
  }
  {
    xenithium::serve::Options od;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--default-thinking", "medium"}, od) == 2, "options: --default-thinking medium exits 2");
    ::setenv("XEN_DEFAULT_THINKING", "xhigh", 1);
    xenithium::serve::Options oe;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, oe) == -1 && oe.default_thinking == "xhigh", "options: XEN_DEFAULT_THINKING names the same setting");
    ::unsetenv("XEN_DEFAULT_THINKING");
  }

  if (g_failures) { std::printf("FAILED: %d failure(s)\n", g_failures); return 1; }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
