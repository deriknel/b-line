// Host-only gate for qwen38's chat format against the golden
// (tests/data/chat_golden.json):
// render: every case byte-equal to the golden's prompt, or rejected (with the golden's exact
// message where the case asks for it).
// parser: every model output parsed to the golden's non-streaming reasoning / content /
// tool calls, fed whole, one byte at a time and in random chunks (all identical).
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <filesystem>
#include <unistd.h>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/text/chat_formats.hpp"
#include "xenithium/server/chat_request.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace json = xenithium::json;
namespace text = xenithium::text;

int g_checks = 0, g_failures = 0;
bool g_verbose = false;

bool check(bool ok, const std::string &what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
  } else if (g_verbose) {
    std::printf("[PASS] %s\n", what.c_str());
  }
  return ok;
}

std::string show(const std::string &s) {
  std::string o;
  json::write_string(s, o);
  return o;
}

// Python str.lstrip over the whitespace a model actually emits around content.
std::string lstrip_py(const std::string &s) {
  size_t i = 0;
  while (i < s.size()) {
    const auto c = static_cast<unsigned char>(s[i]);
    if (c == ' ' || (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x1f)) {
      ++i;
    } else if (s.compare(i, 2, "\xc2\xa0") == 0 || s.compare(i, 2, "\xc2\x85") == 0) {
      i += 2;
    } else if (s.compare(i, 3, "\xe3\x80\x80") == 0 || s.compare(i, 3, "\xe2\x80\xa8") == 0 ||
               s.compare(i, 3, "\xe2\x80\xa9") == 0) {
      i += 3;
    } else {
      break;
    }
  }
  return s.substr(i);
}

// ---- render ------------------------------------------------------------------------------------

void render_case(const text::ChatFormat &fmt, const json::Value &c) {
  const std::string name = "render/" + *c.get_string("name");
  const json::Value &req = *c.get("request");
  const json::Value *opts = c.get("options");
  text::ChatOptions opt;
  if (const json::Value *v = opts->get("add_generation_prompt")) opt.add_generation_prompt = v->is_bool() && v->b;
  opt.enable_thinking = text::flag_of(opts->get("enable_thinking"));
  opt.preserve_thinking = text::flag_of(opts->get("preserve_thinking"));
  opt.reasoning_effort = opts->get("reasoning_effort");
  // every option but add_generation_prompt is a chat_template_kwargs member (the Jinja renderer passes them all)
  json::Value kw = json::Value::object();
  for (const auto &m : opts->obj)
    if (m.first != "add_generation_prompt") kw.set(m.first, m.second);
  opt.kwargs = &kw;
  std::string out, err;
  const bool ok = fmt.render(*req.get("messages"), req.get("tools"), opt, out, err);
  if (const std::string *want = c.get_string("prompt")) {
    if (!check(ok && out == *want, name)) {
      if (!ok) std::printf("    rejected: %s\n", err.c_str());
      size_t i = 0;
      while (i < out.size() && i < want->size() && out[i] == (*want)[i]) ++i;
      std::printf("    first difference at byte %zu\n    want: %s\n    got:  %s\n", i,
                  show(want->substr(i, 120)).c_str(), show(out.substr(i, 120)).c_str());
    }
    return;
  }
  const json::Value *exact = c.get("error_exact");
  const std::string &want = *c.get_string("error");
  if (!check(!ok, name + " rejected")) return;
  if (exact && exact->is_bool() && exact->b && !check(err == want, name + " message"))
    std::printf("    want: %s\n    got:  %s\n", want.c_str(), err.c_str());
}

// ---- parser ------------------------------------------------------------------------------------

struct Parsed {
  std::string reasoning, content;
  std::vector<std::pair<std::string, std::string>> calls;
  bool well_formed = true;  // tool_start then its tool_args, indices 0, 1...
  int count = 0;
  bool markup = false;  // the parser's tool_markup
  bool operator==(const Parsed &o) const {
    return reasoning == o.reasoning && content == o.content && calls == o.calls;
  }
};

bool g_no_tool_calls = false;  // the case's request has tool_choice "none" (parser_no_tool_calls)

Parsed run_parser(const text::ChatFormat &fmt, bool thinking, const json::Value *tools,
                  const std::string &output, const std::vector<size_t> &cuts) {
  auto p = g_no_tool_calls ? fmt.parser_no_tool_calls(thinking) : fmt.parser(thinking, tools);
  std::vector<text::Delta> d;
  size_t from = 0;
  for (size_t cut : cuts) {
    p->feed(std::string_view(output).substr(from, cut - from), d);
    from = cut;
  }
  p->feed(std::string_view(output).substr(from), d);
  p->finish(d);
  Parsed r;
  for (const auto &x : d) {
    switch (x.kind) {
      case text::Delta::reasoning: r.reasoning += x.text; break;
      case text::Delta::content: r.content += x.text; break;
      case text::Delta::tool_start:
        r.well_formed &= x.index == static_cast<int>(r.calls.size());
        r.calls.push_back({x.text, ""});
        break;
      case text::Delta::tool_args:
        r.well_formed &= !r.calls.empty() && x.index == static_cast<int>(r.calls.size()) - 1 &&
                         r.calls.back().second.empty();
        if (!r.calls.empty()) r.calls.back().second = x.text;
        break;
    }
  }
  r.count = p->tool_calls();
  r.markup = p->tool_markup();
  return r;
}

std::string describe(const Parsed &p) {
  std::string s = "reasoning=" + show(p.reasoning) + " content=" + show(p.content) + " calls=[";
  for (const auto &c : p.calls) s += c.first + " " + c.second + "; ";
  return s + "]";
}

int g_deviations = 0;

void parser_case(const text::ChatFormat &fmt, const json::Value &c) {
  const std::string name = "parser/" + *c.get_string("name");
  if (const std::string *skip = c.get_string("skip")) {
    std::printf("[SKIP] %s: %s\n", name.c_str(), skip->c_str());
    return;
  }
  const std::string &output = *c.get_string("output");
  // The parser's view of enable_thinking must match the golden's truthiness.
  const bool thinking = fmt.thinking(c.get("enable_thinking"));
  check(thinking == c.get("thinking")->b, name + " thinking()");
  const json::Value *tools = c.get("tools");
  if (tools && tools->is_null()) tools = nullptr;
  const json::Value *req = c.get_object("request");
  const std::string *tc = req ? req->get_string("tool_choice") : nullptr;
  g_no_tool_calls = tc && *tc == "none" && req->get_array("tools") && !req->get_array("tools")->arr.empty();

  const json::Value &exp = *c.get("expected");
  Parsed want;
  if (const std::string *s = exp.get_string("reasoning")) want.reasoning = *s;
  if (const std::string *s = exp.get_string("content")) want.content = *s;
  for (const auto &tc : exp.get("tool_calls")->arr)
    want.calls.push_back({*tc.get_string("name"), *tc.get_string("arguments")});

  Parsed whole = run_parser(fmt, thinking, tools, output, {});
  // A whole answer goes through finish_content (as the server's non-streamed answers do), which
  // must give the golden's content exactly. The streamed content may differ in one
  // documented way: content followed by tool-call markup keeps its leading whitespace (released
  // before the call was known); the golden's content has it stripped.
  std::string fin = whole.content;
  fmt.finish_content(fin, whole.markup);
  bool same = whole.reasoning == want.reasoning && whole.calls == want.calls && fin == want.content;
  bool deviation = false;
  if (whole.content != want.content) {
    deviation = c.get("reference_tools_called")->b && lstrip_py(whole.content) == want.content;
    same &= deviation;
  }
  if (!check(same && whole.well_formed && whole.count == static_cast<int>(whole.calls.size()), name)) {
    std::printf("    want: %s\n    got:  %s\n", describe(want).c_str(), describe(whole).c_str());
  } else if (deviation) {
    ++g_deviations;
    std::printf("[DEV ] %s: content %s, reference %s (leading whitespace before a tool call)\n",
                name.c_str(), show(whole.content).c_str(), show(want.content).c_str());
  }

  // Chunking must not matter: one byte at a time, and random splits.
  std::vector<size_t> bytes;
  for (size_t i = 1; i < output.size(); ++i) bytes.push_back(i);
  const Parsed by_byte = run_parser(fmt, thinking, tools, output, bytes);
  if (!check(by_byte == whole && by_byte.well_formed, name + " 1-byte chunks"))
    std::printf("    whole: %s\n    bytes: %s\n", describe(whole).c_str(), describe(by_byte).c_str());
  std::mt19937 rng(static_cast<uint32_t>(output.size() * 2654435761u + 7));
  for (int round = 0; round < 8; ++round) {
    std::vector<size_t> cuts;
    for (size_t i = 1; i < output.size(); ++i)
      if (rng() % 5 == 0) cuts.push_back(i);
    const Parsed split = run_parser(fmt, thinking, tools, output, cuts);
    if (!check(split == whole && split.well_formed, name + " random chunks #" + std::to_string(round))) {
      std::printf("    whole: %s\n    split: %s\n", describe(whole).c_str(), describe(split).c_str());
      break;
    }
  }
}

// A recovery case beyond the golden (calls the reference parser loses): the whole result must be `want`, and every
// split of the output (each single cut, one byte at a time) must give the same result.
int g_recovery = 0;
void recovery_case(const text::ChatFormat &fmt, const std::string &name, bool thinking, const json::Value *tools,
                   const std::string &output, const Parsed &want) {
  ++g_recovery;
  const std::string n = "recovery/" + name;
  const Parsed whole = run_parser(fmt, thinking, tools, output, {});
  if (!check(whole == want && whole.well_formed && whole.count == static_cast<int>(whole.calls.size()), n))
    std::printf("    want: %s\n    got:  %s\n", describe(want).c_str(), describe(whole).c_str());
  bool ok = true;
  for (size_t i = 1; i < output.size() && ok; ++i) {
    const Parsed split = run_parser(fmt, thinking, tools, output, {i});
    if (!(split == whole && split.well_formed)) {
      ok = false;
      std::printf("    cut %zu: %s\n    whole: %s\n", i, describe(split).c_str(), describe(whole).c_str());
    }
  }
  check(ok, n + " every cut");
  std::vector<size_t> bytes;
  for (size_t i = 1; i < output.size(); ++i) bytes.push_back(i);
  const Parsed by_byte = run_parser(fmt, thinking, tools, output, bytes);
  if (!check(by_byte == whole && by_byte.well_formed, n + " 1-byte chunks"))
    std::printf("    whole: %s\n    bytes: %s\n", describe(whole).c_str(), describe(by_byte).c_str());
}

Parsed want_of(std::string reasoning, std::string content, std::vector<std::pair<std::string, std::string>> calls) {
  Parsed p;
  p.reasoning = std::move(reasoning);
  p.content = std::move(content);
  p.calls = std::move(calls);
  return p;
}

void recovery_cases(const text::ChatFormat &fmt) {
  json::Value tools;
  check(json::parse(R"([{"type":"function","function":{"name":"execute_code","parameters":{"type":"object","properties":{"code":{"type":"string"}}}}},
                       {"type":"function","function":{"name":"terminal","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}}}}])",
                    tools),
        "recovery tools json");
  const json::Value *t = &tools;
  // (A) a Hermes JSON call inside <tool_call>: returned, its arguments typed by the schema.
  recovery_case(fmt, "json_call", true, t,
                "r</think>Now the driver:\n\n<tool_call>\n{\"name\": \"terminal\", \"arguments\": {\"command\": \"ls -l\", \"timeout\": \"30\"}}\n</tool_call>",
                want_of("r", "Now the driver:", {{"terminal", "{\"command\": \"ls -l\", \"timeout\": 30}"}}));
  recovery_case(fmt, "json_call_string_args", false, t,
                "Flushing:<tool_call>{\"name\": \"terminal\", \"arguments\": \"{\\\"command\\\": \\\"sync\\\"}\"}</tool_call>",
                want_of("", "Flushing:", {{"terminal", "{\"command\": \"sync\"}"}}));
  recovery_case(fmt, "json_call_parameters", false, t,
                "<tool_call>{\"name\": \"execute_code\", \"parameters\": {\"code\": \"print(1 > 0)\"}}</tool_call>",
                want_of("", "", {{"execute_code", "{\"code\": \"print(1 > 0)\"}"}}));
  recovery_case(fmt, "json_call_then_xml_call", false, t,
                "a<tool_call>{\"name\": \"terminal\", \"arguments\": {}}</tool_call>\n<tool_call>\n<function=execute_code>\n<parameter=code>\nx\n</parameter>\n</function>\n</tool_call>",
                want_of("", "a", {{"terminal", "{}"}, {"execute_code", "{\"code\": \"x\"}"}}));
  recovery_case(fmt, "json_call_not_json", false, t, "a<tool_call>not json</tool_call> b", want_of("", "a b", {}));
  recovery_case(fmt, "json_call_cut", false, t, "a<tool_call>{\"name\": \"terminal\", \"argu", want_of("", "a", {}));
  // A </tool_call> outside any parameter closes a call with no </function>: the next call is its own.
  recovery_case(fmt, "tool_end_without_function_end", false, t,
                "go<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</tool_call>\n<tool_call>\n<function=execute_code>\n<parameter=code>\ny\n</parameter>\n</function>\n</tool_call>",
                want_of("", "go", {{"terminal", "{\"command\": \"ls\"}"}, {"execute_code", "{\"code\": \"y\"}"}}));
  // (B) a call that lost its `<function` prefix, for a request tool name.
  recovery_case(fmt, "missing_function_prefix", true, t,
                "r</think>Copying and re-running:\n\n=execute_code>\n<parameter=code>\nfrom hermes_tools import terminal\nprint(terminal('ls'))\n</parameter>",
                want_of("r", "Copying and re-running:", {{"execute_code", "{\"code\": \"from hermes_tools import terminal\\nprint(terminal('ls'))\"}"}}));
  recovery_case(fmt, "missing_function_prefix_closed", false, t,
                "=terminal>  \n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>\nafter",
                want_of("", "", {{"terminal", "{\"command\": \"pwd\"}"}}));
  // ... never for an unknown name, nor without the <parameter= that follows, nor mid-line.
  recovery_case(fmt, "missing_prefix_unknown_name", false, t,
                "Running:\n\n=execute_cod>\n<parameter=code>\nx\n</parameter>",
                want_of("", "Running:\n\n=execute_cod>\n<parameter=code>\nx\n</parameter>", {}));
  recovery_case(fmt, "missing_prefix_longer_name", false, t,
                "=terminals>\n<parameter=command>\nx\n</parameter>",
                want_of("", "=terminals>\n<parameter=command>\nx\n</parameter>", {}));
  recovery_case(fmt, "prose_eq_name_gt", false, t, "Set a=foo> b and\n=terminal> is the arrow\n=terminal>\nno param\n=",
                want_of("", "Set a=foo> b and\n=terminal> is the arrow\n=terminal>\nno param\n=", {}));
  recovery_case(fmt, "prose_mid_line", false, t, "x =terminal>\n<parameter=command>\nls\n</parameter>",
                want_of("", "x =terminal>\n<parameter=command>\nls\n</parameter>", {}));
  // (C) inside <tool_call>, a `<function=` that lost its `<` (or `<function`): the call is returned; with no
  // parameters it is an empty call (the tool reports the missing argument instead of the turn ending silently).
  recovery_case(fmt, "preamble_function_lost_lt", true, t,
                "r</think>Testing:\n\n<tool_call>\nfunction=execute_code>\n<parameter=code>\nprint(1 > 0)\n</parameter>\n</function>\n</tool_call>",
                want_of("r", "Testing:", {{"execute_code", "{\"code\": \"print(1 > 0)\"}"}}));
  recovery_case(fmt, "preamble_eq_name", false, t,
                "<tool_call>\n=terminal>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
                want_of("", "", {{"terminal", "{\"command\": \"ls\"}"}}));
  recovery_case(fmt, "preamble_function_lost_lt_no_params", false, t,
                "Checking:\n<tool_call>\nfunction=execute_code>\n</function>\n</tool_call>",
                want_of("", "Checking:", {{"execute_code", "{}"}}));
  recovery_case(fmt, "preamble_lost_lt_then_call", false, t,
                "<tool_call>\nfunction=terminal>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=execute_code>\n<parameter=code>\ny\n</parameter>\n</function>\n</tool_call>",
                want_of("", "", {{"terminal", "{\"command\": \"pwd\"}"}, {"execute_code", "{\"code\": \"y\"}"}}));
  recovery_case(fmt, "preamble_unknown_name", false, t,
                "a<tool_call>\nfunction=execute_cod>\n<parameter=code>\nx\n</parameter>\n</function>\n</tool_call>",
                want_of("", "a", {}));
  // With no tools in the request the prefix-less form stays text.
  recovery_case(fmt, "missing_prefix_no_tools", false, nullptr, "=terminal>\n<parameter=command>\nls\n</parameter>",
                want_of("", "=terminal>\n<parameter=command>\nls\n</parameter>", {}));
  // (D) a call to one of the request's tools inside the thinking block (no </think>, no <tool_call>) ends the reasoning.
  const std::string inline_call = "Checking.\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>";
  const Parsed ls = want_of("Checking.\n", "", {{"terminal", "{\"command\": \"ls\"}"}});
  recovery_case(fmt, "call_in_thinking", true, t, inline_call, ls);
  recovery_case(fmt, "call_in_thinking_cut", true, t, "Checking.\n<function=terminal>\n<parameter=command>\nls", want_of("Checking.\n", "", {{"terminal", "{}"}}));
  // ... another name stays reasoning (the reference does too), and so does a name cut off before its `>`.
  recovery_case(fmt, "call_in_thinking_unknown_name", true, t, "a <function=x> b</think>c", want_of("a <function=x> b", "c", {}));
  recovery_case(fmt, "call_in_thinking_cut_name", true, t, "a <function=termin", want_of("a <function=termin", "", {}));
  // ... with no tools the same text stays reasoning.
  recovery_case(fmt, "call_in_thinking_no_tools", true, nullptr, inline_call, want_of(inline_call, "", {}));
  // ... and the ordinary endings are unchanged: </think> then a call, <tool_call> inside the thinking block.
  recovery_case(fmt, "call_after_think_end", true, t, "Checking.</think>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>",
                want_of("Checking.", "", {{"terminal", "{\"command\": \"ls\"}"}}));
  recovery_case(fmt, "tool_call_in_thinking", true, t,
                "Checking.\n<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>", ls);
}

std::string default_golden(const char *file) {
  std::string f = __FILE__;
  const size_t slash = f.find_last_of('/');
  return (slash == std::string::npos ? std::string(".") : f.substr(0, slash)) + "/data/" + file;
}

bool load_golden(const std::string &path, json::Value &golden) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::printf("chat: cannot open %s\n", path.c_str());
    return false;
  }
  std::stringstream ss;
  ss << in.rdbuf();
  std::string err;
  if (!json::parse(ss.str(), golden, &err)) {
    std::printf("chat: bad golden %s: %s\n", path.c_str(), err.c_str());
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  std::string path = default_golden("chat_golden.json");
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "-v") g_verbose = true;
    else path = a;
  }
  json::Value golden;
  if (!load_golden(path, golden)) return 2;
  auto fmt = text::open_chat_format("qwen38");
  if (!check(fmt != nullptr, "open_chat_format(qwen38)")) return 1;

  const auto &render = golden.get_array("render")->arr;
  const auto &parser = golden.get_array("parser")->arr;
  for (const auto &c : render) {
    // deliberate deviation from the reference renderer: this server accepts the Responses API's
    // input_text / output_text parts as text (the acceptance is covered in test_server.cpp); the
    // golden case pins the reference's rejection of them, so it is skipped here.
    if (*c.get_string("name") == "list_content_parts") continue;
    render_case(*fmt, c);
  }
  for (const auto &c : parser) parser_case(*fmt, c);
  g_no_tool_calls = false;
  recovery_cases(*fmt);

  // The bool overload is the schema-less form: same parse, arguments left as strings.
  {
    auto p = fmt->parser(true, true);
    std::vector<text::Delta> d;
    p->feed("r</think><tool_call><function=f><parameter=n>\n5\n</parameter></function></tool_call>", d);
    p->finish(d);
    check(d.size() == 3 && d[1].kind == text::Delta::tool_start && d[1].text == "f" &&
              d[2].text == "{\"n\": \"5\"}" && p->tool_calls() == 1,
          "parser(thinking, bool): untyped arguments");
  }

  // Nanbeige4.3 (arch llama): its template's renders (the parser is the same as above).
  size_t nb_render = 0;
  {
    json::Value nb;
    auto fmt_nb = text::open_chat_format("llama");
    if (check(fmt_nb != nullptr, "open_chat_format(llama)") && load_golden(default_golden("chat_golden_nanbeige.json"), nb)) {
      const auto &r = nb.get_array("render")->arr;
      for (const auto &c : r) render_case(*fmt_nb, c);
      nb_render = r.size();
    } else {
      check(false, "chat_golden_nanbeige.json");
    }
  }

  // Recursive Flint (arch flint): its template's renders and its own (GLM-4.7-style) parser.
  size_t fl_render = 0, fl_parser = 0;
  {
    json::Value fl;
    auto fmt_fl = text::open_chat_format("flint");
    if (check(fmt_fl != nullptr, "open_chat_format(flint)") && load_golden(default_golden("chat_golden_flint.json"), fl)) {
      check(fmt_fl->exclude_tools_on_none(), "flint: tool_choice none renders no tools");
      const auto &r = fl.get_array("render")->arr;
      for (const auto &c : r) render_case(*fmt_fl, c);
      const auto &pc = fl.get_array("parser")->arr;
      for (const auto &c : pc) parser_case(*fmt_fl, c);
      fl_render = r.size(), fl_parser = pc.size();
    } else {
      check(false, "chat_golden_flint.json");
    }
  }

  // Qwen4-35B-A3B (qwen4_moe under arch qwen38; tests/data/qwen4 = its config.json + tokenizer-compat/): the format is
  // picked from config.json's model_type, both renderers - the built-in one (template_qwen4.cpp) and the checkpoint's own
  // Jinja template, found under tokenizer-compat/ - byte-equal to the Python jinja2 golden (tests/data/chat_golden_qwen4.json,
  // tests/data/qwen4/gen_chat_golden_qwen4.py), the effort aliases, and the shared parser on Qwen4's compact outputs.
  size_t q4_render = 0, q4_parser = 0;
  {
    const std::string dir = default_golden("qwen4");
    std::string note_b, note_j;
    auto nat = text::open_chat_format("qwen38", dir, "builtin", &note_b);
    auto jin = text::open_chat_format("qwen38", dir, "auto", &note_j);
    json::Value q4;
    if (check(nat && jin && note_j.find("Jinja") != std::string::npos, "qwen4: built-in and Jinja formats (" + note_j + ")") &&
        load_golden(default_golden("chat_golden_qwen4.json"), q4)) {
      std::printf("chat: qwen4: %s\n", note_j.c_str());
      for (const auto &c : q4.get_array("render")->arr) {
        // deliberate deviation from the checkpoint's template: enable_thinking=false + effort low is the template's
        // "Conflicting thinking settings" error, here enable_thinking=false wins (covered by the check below)
        if (*c.get_string("name") == "err-conflict-off") continue;
        render_case(*nat, c);
        json::Value cc = c;
        cc.set("name", json::Value::string("jinja-qwen4/" + *c.get_string("name")));
        render_case(*jin, cc);
        ++q4_render;
      }
      for (const auto &c : q4.get_array("parser")->arr) {
        parser_case(*nat, c);
        ++q4_parser;
      }
      {  // Tool results arrive in reverse call order. Media keeps the run in input order.
        json::Value msgs;
        json::parse(R"([
          {"role":"user","content":"Look"},
          {"role":"assistant","content":null,"tool_calls":[
            {"id":"a","type":"function","function":{"name":"read","arguments":"{}"}},
            {"id":"b","type":"function","function":{"name":"capture","arguments":"{}"}}]},
          {"role":"tool","tool_call_id":"b","content":[{"type":"text","text":"before"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},{"type":"text","text":"after"}]},
          {"role":"tool","tool_call_id":"a","content":[{"type":"text","text":"one"},{"type":"text","text":"two"}]}
        ])", msgs);
        json::Value media;
        json::parse(R"([
          {"role":"user","content":"Look"},
          {"role":"assistant","content":null,"tool_calls":[
            {"id":"a","type":"function","function":{"name":"clip","arguments":"{}"}},
            {"id":"b","type":"function","function":{"name":"preview","arguments":"{}"}}]},
          {"role":"tool","tool_call_id":"a","content":[{"type":"text","text":"start"},
            {"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}},{"type":"text","text":"end"}]},
          {"role":"tool","tool_call_id":"b","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
            {"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}]}
        ])", media);
        const std::string image = "<|vision_start|><|image_pad|><|vision_end|>";
        const std::string video = "<|vision_start|><|video_pad|><|vision_end|>";
        for (const text::ChatFormat *f : {nat.get(), jin.get()}) {
          text::ChatOptions opt;
          std::vector<text::TextSpan> spans;
          opt.images = true;
          opt.spans = &spans;
          std::string out, err;
          const std::string renderer = f == nat.get() ? " (built-in)" : " (Jinja)";
          auto special_count = [&](const std::string &token) {
            int count = 0;
            for (const auto &span : spans)
              if (span.special && span.begin <= out.size() && token.size() <= out.size() - span.begin &&
                  out.compare(span.begin, token.size(), token) == 0) ++count;
            return count;
          };
          const std::string turns = "<|im_start|>tool\nbefore" + image + "after\n<|im_end|>\n<|im_start|>tool\none\ntwo\n<|im_end|>\n";
          check(f->render(msgs, nullptr, opt, out, err) && special_count(image) == 1 && out.find(turns) != std::string::npos,
                "qwen4: tool image stays a placeholder between text parts, text-only result joins with newlines" + renderer);
          const bool ok = f->render(media, nullptr, opt, out, err);
          check(ok && out.find("<|im_start|>tool\nstart" + video + "end\n<|im_end|>\n") != std::string::npos,
                "qwen4: tool video stays a placeholder between text parts" + renderer);
          check(ok && out.find("<|im_start|>tool\n" + image + video + "\n<|im_end|>\n") != std::string::npos,
                "qwen4: media-only tool result keeps image and video adjacent and in order" + renderer);
          check(ok && special_count(image) == 1 && special_count(video) == 2,
                "qwen4: tool image and both videos have special spans" + renderer);
        }
      }
      json::Value store;
      const json::Value none = json::Value::string("none"), med = json::Value::string("Medium"), bogus = json::Value::string("bogus"), n = json::Value::integer(1);
      // the JSON false / 0 as well (the server's thinking switch reads them as off): off, not a 400
      const json::Value bfalse = json::Value::boolean(false), zero = json::Value::integer(0);
      check(nat->effort_alias(&bfalse, store)->str == "off" && nat->effort_alias(&zero, store)->str == "off" &&
                jin->effort_alias(&bfalse, store)->str == "off",
            "qwen4: effort false / 0 (JSON) -> off");
      check(nat->effort_alias(&none, store)->str == "off" && nat->effort_alias(&med, store)->str == "high" &&
                nat->effort_alias(&bogus, store) == &bogus && nat->effort_alias(&n, store) == &n && nat->effort_alias(nullptr, store) == nullptr &&
                jin->effort_alias(&none, store)->str == "off",
            "qwen4: effort aliases (none -> off, medium -> high; others as sent)");
      // an explicit enable_thinking=false wins over every effort word (some clients, Open WebUI among them, send
      // reasoning_effort=minimal with it; that pair was a 400 "Conflicting thinking settings"): each renders as off, byte-equal
      // to effort off, in both renderers. Effort off / none with enable_thinking=true stays off (the server maps it first);
      // a bogus effort string is still a 400.
      {
        json::Value msgs;
        std::string perr;
        json::parse("[{\"role\":\"user\",\"content\":\"hi\"}]", msgs, &perr);
        auto render_with = [&](const text::ChatFormat &f, const char *effort, text::Flag think, std::string &out_s, std::string &err_s) {
          json::Value ev = json::Value::string(effort);
          text::ChatOptions o;
          o.enable_thinking = think;
          o.reasoning_effort = effort[0] ? &ev : nullptr;
          return f.render(msgs, nullptr, o, out_s, err_s);
        };
        bool all_ok = true;
        std::string ref, e0;
        all_ok = render_with(*nat, "off", text::Flag::no, ref, e0) && ref.find("Reasoning effort is set to off.") != std::string::npos;
        for (const char *eff : {"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "Minimal", " LOW "}) {
          for (const text::ChatFormat *f : {nat.get(), jin.get()}) {
            std::string o1, e1;
            const bool ok = render_with(*f, eff, text::Flag::no, o1, e1);
            if (!ok || o1 != ref) {
              std::printf("    enable_thinking=false + effort '%s': %s\n", eff, ok ? "prompt differs from effort off" : e1.c_str());
              all_ok = false;
            }
          }
        }
        check(all_ok, "qwen4: enable_thinking=false wins over every effort word (built-in and Jinja)");
        std::string o2, e2;
        check(!render_with(*nat, "banana", text::Flag::no, o2, e2) && !render_with(*jin, "banana", text::Flag::no, o2, e2),
              "qwen4: enable_thinking=false + bogus effort is still rejected");
        std::string o3, e3, o4, e4;
        check(render_with(*nat, "low", text::Flag::unset, o3, e3) && o3.find("effort is set to low.") != std::string::npos &&
                  render_with(*nat, "minimal", text::Flag::yes, o4, e4) && o4.find("effort is set to low.") != std::string::npos,
              "qwen4: effort alone / with enable_thinking=true is unchanged (minimal -> low)");
      }
      // the qwen38 format keeps its efforts untouched; a qwen4_exp directory never gets Qwen4's format
      auto q38 = text::open_chat_format("qwen38");
      check(q38->effort_alias(&none, store) == &none, "qwen38: no effort aliases");
      // the parser's thinking switch follows the renderer: Qwen4 renders a null enable_thinking as unset (<think>
      // opened, reasoning first), so its parser expects reasoning; qwen38 keeps its Python-truthiness rule (null = off)
      const json::Value jnull, jfalse = json::Value::boolean(false), jtrue = json::Value::boolean(true);
      check(nat->thinking(&jnull) && jin->thinking(&jnull) && nat->thinking(nullptr) && !nat->thinking(&jfalse) && nat->thinking(&jtrue) &&
                !q38->thinking(&jnull) && q38->thinking(nullptr),
            "qwen4: enable_thinking null = unset = thinking on for the parser too (qwen38: null = off, as before)");
    } else {
      check(false, "chat_golden_qwen4.json");
    }
  }

  // The Jinja renderer (text/jinja.hpp) over each checkpoint's own template against the same golden renders: the
  // interpreter's gate. A checkpoint that is not on this machine is skipped.
  size_t jinja_cases = 0;
  {
    const char *home = std::getenv("HOME");
    const std::string models = std::getenv("XENITHIUM_MODELS") ? std::getenv("XENITHIUM_MODELS") : std::string(home ? home : "") + "/models";
    const struct {
      const char *arch, *dir, *golden;
    } sets[] = {{"qwen38", "qwen38-w4a16", "chat_golden.json"},
                {"llama", "nanbeige43-33b-int4", "chat_golden_nanbeige.json"},
                {"flint", "flint-int4", "chat_golden_flint.json"}};
    for (const auto &st : sets) {
      const std::string dir = models + "/" + st.dir;
      std::ifstream probe(dir + "/tokenizer_config.json");
      if (!probe) {
        std::printf("chat: [SKIP] jinja %s: %s not present\n", st.arch, dir.c_str());
        continue;
      }
      std::string note;
      auto jf = text::open_chat_format(st.arch, dir, "jinja", &note);
      if (!check(jf != nullptr, std::string("jinja ") + st.arch + ": " + note)) continue;
      std::printf("chat: jinja %s: %s\n", st.arch, note.c_str());
      json::Value g;
      if (!load_golden(default_golden(st.golden), g)) continue;
      for (const auto &c : g.get_array("render")->arr) {
        json::Value cc = c;
        cc.set("name", json::Value::string(std::string("jinja-") + st.arch + "/" + *c.get_string("name")));
        render_case(*jf, cc);
        ++jinja_cases;
      }
    }
  }

  // Issue #59: NemoChonk multimodal tool results (text+image, media-only, video rejection, images-off rejection,
  // and preserving input order when any parallel tool result carries media while still reordering text-only batches).
  {
    auto nf = text::open_chat_format("nemochonk", "", "builtin", nullptr);
    check(nf != nullptr, "nemochonk: builtin chat format opens");
    if (nf) {
      auto special_count = [](const std::string &out, const std::vector<text::TextSpan> &spans, const std::string &tok) {
        int count = 0;
        for (size_t s = 0; s < spans.size(); ++s) {
          if (!spans[s].special) continue;
          const size_t beg = spans[s].begin;
          const size_t end = s + 1 < spans.size() ? spans[s + 1].begin : out.size();
          size_t pos = beg;
          while (pos + tok.size() <= end) {
            const size_t hit = out.find(tok, pos);
            if (hit == std::string::npos || hit + tok.size() > end) break;
            ++count;
            pos = hit + tok.size();
          }
        }
        return count;
      };
      // 1) Parallel tool results with image in second call arriving first: keeps input order so [IMG] matches server.cpp image_urls order.
      json::Value mixed;
      json::parse(R"([
        {"role":"user","content":"Inspect both"},
        {"role":"assistant","content":null,"tool_calls":[
          {"id":"a","type":"function","function":{"name":"read","arguments":"{}"}},
          {"id":"b","type":"function","function":{"name":"capture","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"b","content":[
          {"type":"text","text":"before"},
          {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
          {"type":"text","text":"after"}]},
        {"role":"tool","tool_call_id":"a","content":[{"type":"text","text":"one"},{"type":"text","text":"two"}]}
      ])", mixed);
      {
        text::ChatOptions opt;
        std::vector<text::TextSpan> spans;
        opt.images = true;
        opt.spans = &spans;
        std::string out, err;
        const bool ok = nf->render(mixed, nullptr, opt, out, err);
        const std::string want = "[TOOL_RESULTS]before[IMG]after[/TOOL_RESULTS][TOOL_RESULTS]onetwo[/TOOL_RESULTS]";
        check(ok && out.find(want) != std::string::npos && special_count(out, spans, "[IMG]") == 1,
              "nemochonk: parallel tool result with image preserves input order and emits special [IMG] span");
        // Verify images=false rejects image_url in tool result.
        text::ChatOptions opt_off;
        opt_off.images = false;
        std::string out_off, err_off;
        check(!nf->render(mixed, nullptr, opt_off, out_off, err_off),
              "nemochonk: tool image_url rejected when opt.images is false");
      }
      // 2) Text-only parallel tool results arriving out of order still reorder by call ID.
      json::Value text_only;
      json::parse(R"([
        {"role":"user","content":"Run both"},
        {"role":"assistant","content":null,"tool_calls":[
          {"id":"a","type":"function","function":{"name":"first","arguments":"{}"}},
          {"id":"b","type":"function","function":{"name":"second","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"b","content":"second_out"},
        {"role":"tool","tool_call_id":"a","content":"first_out"}
      ])", text_only);
      {
        text::ChatOptions opt;
        opt.images = true;
        std::string out, err;
        const bool ok = nf->render(text_only, nullptr, opt, out, err);
        const std::string want = "[TOOL_RESULTS]first_out[/TOOL_RESULTS][TOOL_RESULTS]second_out[/TOOL_RESULTS]";
        check(ok && out.find(want) != std::string::npos,
              "nemochonk: text-only parallel tool results still reorder by call ID");
      }
      // 3) Media-only tool result (two images, no text) emits adjacent [IMG][IMG] special spans.
      json::Value media_only;
      json::parse(R"([
        {"role":"user","content":"Snap"},
        {"role":"assistant","content":null,"tool_calls":[
          {"id":"a","type":"function","function":{"name":"snap","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"a","content":[
          {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
          {"type":"image_url","image_url":{"url":"data:image/png;base64,BBBB"}}]}
      ])", media_only);
      {
        text::ChatOptions opt;
        std::vector<text::TextSpan> spans;
        opt.images = true;
        opt.spans = &spans;
        std::string out, err;
        const bool ok = nf->render(media_only, nullptr, opt, out, err);
        check(ok && out.find("[TOOL_RESULTS][IMG][IMG][/TOOL_RESULTS]") != std::string::npos &&
                  special_count(out, spans, "[IMG]") == 2,
              "nemochonk: media-only tool result emits adjacent [IMG] special spans");
      }
      // 4) Video inside tool result is rejected cleanly (matching role=user).
      json::Value video_tool;
      json::parse(R"([
        {"role":"user","content":"Clip"},
        {"role":"assistant","content":null,"tool_calls":[
          {"id":"a","type":"function","function":{"name":"clip","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"a","content":[
          {"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}]}
      ])", video_tool);
      {
        text::ChatOptions opt;
        opt.images = true;
        std::string out, err;
        const bool ok = nf->render(video_tool, nullptr, opt, out, err);
        check(!ok && err.find("NemoChonk does not support video input.") != std::string::npos,
              "nemochonk: video_url inside tool result rejected cleanly");
      }
    }
  }

  // Issue #77: Muse-Glimmer Jinja multimodal tool results (user image, tool text+image, tool media-only, images-off rejection).
  {
    namespace fs = std::filesystem;
    const auto uniq = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp_dir = fs::temp_directory_path() / ("xenithium_test_chat_muse_issue77_" + std::to_string(static_cast<long long>(::getpid())) + "_" + std::to_string(static_cast<long long>(uniq)));
    std::error_code ec;
    struct TmpCleanup { fs::path p; ~TmpCleanup() { std::error_code e; fs::remove_all(p, e); } } tmp_cleanup{tmp_dir};
    fs::create_directories(tmp_dir, ec);
    check(!ec, "muse: temp dir created");
    {
      std::ofstream jf(tmp_dir / "chat_template.jinja", std::ios::binary);
      jf << R"JINJA({%- macro render_content(content) -%}
{%- if content is string -%}{{- content -}}
{%- elif content is not none -%}
{%- for part in content -%}
{%- set part_type = part.get('type', '') -%}
{%- if part_type in ['image', 'input_image', 'image_url'] -%}{{- '<|patch|>' -}}
{%- elif part_type in ['video', 'input_video', 'video_url'] -%}{{- '<|video|>' -}}
{%- elif part_type in ['text', 'input_text', 'output_text'] -%}{{- part.get('text', '') -}}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- endmacro -%}
{%- for message in messages -%}
{%- set role = message['role'] -%}
{%- if role == 'user' -%}<|start|>user<|message|>{{- render_content(message['content']) -}}<|eot|>
{%- elif role == 'tool' -%}
{%- set tname = message.get('name') or message.get('tool_call_id') or 'tool' -%}
{{- '<|start|>tool ' ~ tname ~ '<|message|><tool_output name="' ~ tname ~ '">\n' -}}
{{- render_content(message['content']) -}}
{{- '\n</tool_output><|eot|>' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%})JINJA";
      check(jf.good(), "muse: temp chat_template.jinja written");
    }
    std::string note;
    auto mf = text::open_chat_format("muse", tmp_dir.string(), "auto", &note);
    check(mf != nullptr && note.find("Jinja") != std::string::npos, "muse: Jinja format opens (" + note + ")");
    if (mf) {
      json::Value msgs;
      json::parse(R"([
        {"role":"user","content":[
          {"type":"text","text":"Check frame"},
          {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]},
        {"role":"assistant","content":null,"tool_calls":[
          {"id":"call_1","type":"function","function":{"name":"capture","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"call_1","content":[
          {"type":"text","text":"before"},
          {"type":"image_url","image_url":{"url":"data:image/png;base64,BBBB"}},
          {"type":"text","text":"after"}]},
        {"role":"tool","tool_call_id":"call_1","content":[
          {"type":"image_url","image_url":{"url":"data:image/png;base64,CCCC"}},
          {"type":"image_url","image_url":{"url":"data:image/png;base64,DDDD"}}]}
      ])", msgs);
      text::ChatOptions opt;
      opt.images = true;
      std::string out, err;
      const bool ok = mf->render(msgs, nullptr, opt, out, err);
      check(ok && out.find("<|start|>user<|message|>Check frame<|patch|><|eot|>") != std::string::npos,
            "muse: user image renders <|patch|>");
      check(ok && out.find("<tool_output name=\"call_1\">\nbefore<|patch|>after\n</tool_output><|eot|>") != std::string::npos,
            "muse: tool text+image renders <|patch|> between text parts");
      check(ok && out.find("<tool_output name=\"call_1\">\n<|patch|><|patch|>\n</tool_output><|eot|>") != std::string::npos,
            "muse: media-only tool result renders adjacent <|patch|> tokens in input order");
      text::ChatOptions opt_off;
      opt_off.images = false;
      std::string out_off, err_off;
      check(!mf->render(msgs, nullptr, opt_off, out_off, err_off),
            "muse: tool image_url rejected when opt.images is false");
    }
  }

  // Inkling2 (B-Line Mini) user + tool-result image_url test (Jinja template with <|unused_200054|>)
  {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "xen_test_chat_inkling2_tool_img";
    std::filesystem::create_directories(tmp_dir);
    {
      std::ofstream jf(tmp_dir / "chat_template.jinja");
      jf << R"JINJA({%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}
{%- for message in messages -%}
{%- set header = namespace(text=role_token[message.role]) -%}
{%- if message.role == "tool" -%}
{%- if message.name is defined and message.name -%}{%- set header.text = header.text ~ message.name -%}
{%- elif message.tool_call_id is defined and message.tool_call_id -%}
{%- for prev in messages -%}{%- if prev.role == "assistant" and prev.tool_calls -%}
{%- for tc in prev.tool_calls -%}{%- if tc.id is defined and tc.id == message.tool_call_id and tc.function.name is defined -%}{%- set header.text = header.text ~ tc.function.name -%}{%- endif -%}{%- endfor -%}
{%- endif -%}{%- endfor -%}{%- endif -%}{%- endif -%}
{%- set rtok = header.text -%}
{%- if message.content is string -%}
{{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
{%- elif message.content -%}
{%- for part in message.content -%}
{%- if part.type is not defined or part.type in ("text", "input_text") -%}
{{- rtok ~ "<|content_text|>" ~ part.text ~ "<|end_message|>" -}}
{%- elif part.type in ("image", "input_image", "image_url") -%}
{%- if message.role not in ("user", "tool") -%}{{- raise_exception("Image content is only supported for user and tool messages") -}}{%- endif -%}
{{- rtok ~ "<|content_image|><|unused_200054|><|end_message|>" -}}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- endfor -%})JINJA";
      check(jf.good(), "inkling2: temp chat_template.jinja written");
    }
    std::string note;
    auto ikf = text::open_chat_format("inkling2", tmp_dir.string(), "auto", &note);
    check(ikf != nullptr && note.find("Jinja") != std::string::npos, "inkling2: Jinja format opens (" + note + ")");
    if (ikf) {
      json::Value msgs;
      json::parse(R"([
        {"role":"user","content":[
          {"type":"text","text":"Read this image"},
          {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]},
        {"role":"assistant","content":null,"tool_calls":[
          {"id":"call_1","type":"function","function":{"name":"snap","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"call_1","name":"snap","content":[
          {"type":"text","text":"frame"},
          {"type":"image_url","image_url":{"url":"data:image/png;base64,BBBB"}}]}
      ])", msgs);
      text::ChatOptions opt;
      opt.images = true;
      std::string out, err;
      const bool ok = ikf->render(msgs, nullptr, opt, out, err);
      check(ok && out.find("<|message_user|><|content_image|><|unused_200054|><|end_message|>") != std::string::npos,
            "inkling2: user image renders <|unused_200054|>");
      check(ok && out.find("<|message_tool|>snap<|content_image|><|unused_200054|><|end_message|>") != std::string::npos,
            "inkling2: tool image_url renders <|unused_200054|>");
      text::ChatOptions opt_off;
      opt_off.images = false;
      std::string out_off, err_off;
      check(!ikf->render(msgs, nullptr, opt_off, out_off, err_off),
            "inkling2: tool image_url rejected when opt.images is false");
    }
  }


  // Nemotron-H (B-Line Cascade 3) user + tool-result image_url test (Jinja content-as-one-string -> <SPECIAL_998>)
  {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "xen_test_chat_nemotron_h_tool_img";
    std::filesystem::create_directories(tmp_dir);
    {
      std::ofstream jf(tmp_dir / "chat_template.jinja");
      jf << R"JINJA({%- for message in messages -%}
{%- if message.role == "user" -%}
{{- "<|im_start|>user\n" ~ (message.content | string) ~ "<|im_end|>\n" -}}
{%- elif message.role == "assistant" -%}
{{- "<|im_start|>assistant\n" ~ (message.content | default("", true) | string) ~ "<|im_end|>\n" -}}
{%- elif message.role == "tool" -%}
{{- "<|im_start|>user\n<tool_response>\n" ~ (message.content | string) ~ "\n</tool_response><|im_end|>\n" -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- "<|im_start|>assistant\n" -}}{%- endif -%})JINJA";
      check(jf.good(), "nemotron_h: temp chat_template.jinja written");
    }
    std::string note;
    auto nhf = text::open_chat_format("nemotron_h", tmp_dir.string(), "auto", &note);
    check(nhf != nullptr && note.find("Jinja") != std::string::npos, "nemotron_h: Jinja format opens (" + note + ")");
    if (nhf) {
      json::Value msgs;
      json::parse(R"([
        {"role":"user","content":[
          {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
          {"type":"text","text":"What is in this chart?"}]},
        {"role":"assistant","content":null,"tool_calls":[
          {"id":"call_1","type":"function","function":{"name":"crop","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"call_1","name":"crop","content":[
          {"type":"image_url","image_url":{"url":"data:image/png;base64,BBBB"}},
          {"type":"text","text":"zoomed crop"}]}
      ])", msgs);
      text::ChatOptions opt;
      opt.images = true;
      std::string out, err;
      const bool ok = nhf->render(msgs, nullptr, opt, out, err);
      check(ok && out.find("<|im_start|>user\n<SPECIAL_998>\nWhat is in this chart?<|im_end|>\n") != std::string::npos,
            "nemotron_h: user image renders <SPECIAL_998> before text");
      check(ok && out.find("<tool_response>\n<SPECIAL_998>\nzoomed crop\n</tool_response><|im_end|>\n") != std::string::npos,
            "nemotron_h: tool image_url renders <SPECIAL_998> inside <tool_response>");
      text::ChatOptions opt_off;
      opt_off.images = false;
      std::string out_off, err_off;
      check(!nhf->render(msgs, nullptr, opt_off, out_off, err_off),
            "nemotron_h: tool image_url rejected when opt.images is false");
    }
    std::filesystem::remove_all(tmp_dir);
  }

  // Top-level OpenAI reasoning_effort -> Jinja render context forwarding (Inkling-2-Mini & Dory 2.0)
  {
    const auto ts = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" + std::to_string(getpid());
    const std::filesystem::path tmp_ink = std::filesystem::temp_directory_path() / ("xen_test_inkling_effort_" + ts);
    const std::filesystem::path tmp_dory = std::filesystem::temp_directory_path() / ("xen_test_dory_effort_" + ts);
    std::filesystem::create_directories(tmp_ink);
    std::filesystem::create_directories(tmp_dory);
    {
      std::ofstream jf(tmp_ink / "chat_template.jinja");
      jf << R"JINJA({%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
{%- if eff is string -%}{%- set key = eff | trim -%}{%- if key not in effort_map -%}{{- raise_exception("Unknown reasoning_effort: " ~ eff) -}}{%- endif -%}{%- set num = effort_map[key] -%}{%- else -%}{%- set num = eff | float -%}{%- endif -%}
{{- "<|message_system|>Thinking effort level: " -}}{%- if num == 0.0 -%}0{%- else -%}{{ num }}{%- endif -%}{{- "<|end_message|>" -}}
{%- for m in messages -%}{{- m.role ~ ":" ~ m.content -}}{%- endfor -%})JINJA";
    }
    {
      std::ofstream jf(tmp_dory / "chat_template.jinja");
      jf << R"JINJA({%- set enable_thinking = enable_thinking if enable_thinking is defined else True -%}
{%- set medium_effort = medium_effort if medium_effort is defined else False -%}
{%- for m in messages -%}{{- m.content -}}{%- if m.role == "user" and medium_effort -%}{{- "\n\n{reasoning effort: efficient}" -}}{%- endif -%}{%- endfor -%}
{%- if enable_thinking -%}{{- "<think>\n" -}}{%- else -%}{{- "<think></think>" -}}{%- endif -%})JINJA";
    }
    auto render_req = [](text::ChatFormat &fmt, const char *req_json, std::string &out, bool &think_out) {
      json::Value req, alias;
      if (!json::parse(req_json, req)) return false;
      const json::Value *msgs = req.get("messages");
      const json::Value *kw = req.get_object("chat_template_kwargs");
      text::ChatOptions opt;
      const json::Value *et = xenithium::server::chat_reasoning_options(req, kw, opt, alias);
      opt.enable_thinking = text::flag_of(et);
      opt.kwargs = kw;
      think_out = fmt.thinking(et);
      std::string err;
      return fmt.render(*msgs, nullptr, opt, out, err);
    };
    auto inkf = text::open_chat_format("inkling2", tmp_ink.string(), "auto");
    check(inkf != nullptr, "inkling2: Jinja format opens for reasoning_effort test");
    if (inkf) {
      std::string out; bool th = false;
      check(render_req(*inkf, R"({"messages":[{"role":"user","content":"hi"}]})", out, th) &&
                out.find("Thinking effort level: 0.9") != std::string::npos && th,
            "inkling2: default reasoning_effort -> 0.9 (thinking on)");
      check(render_req(*inkf, R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none"})", out, th) &&
                out.find("Thinking effort level: 0<") != std::string::npos && !th,
            "inkling2: top-level reasoning_effort=none -> 0 (thinking off)");
      check(render_req(*inkf, R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low"})", out, th) &&
                out.find("Thinking effort level: 0.2") != std::string::npos && th,
            "inkling2: top-level reasoning_effort=low -> 0.2");
      check(render_req(*inkf, R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"off"})", out, th) &&
                out.find("Thinking effort level: 0<") != std::string::npos && !th,
            "inkling2: top-level reasoning_effort=off aliases cleanly to none -> 0");
      check(render_req(*inkf, R"({"messages":[{"role":"user","content":"hi"}],"enable_thinking":false})", out, th) &&
                out.find("Thinking effort level: 0<") != std::string::npos && !th,
            "inkling2: top-level enable_thinking=false maps to effort none -> 0");
      check(render_req(*inkf, R"({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"reasoning_effort":"medium"}})", out, th) &&
                out.find("Thinking effort level: 0.7") != std::string::npos && th,
            "inkling2: chat_template_kwargs.reasoning_effort=medium -> 0.7");
      check(!render_req(*inkf, R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"banana"})", out, th),
            "inkling2: unknown reasoning_effort still fails cleanly");
    }
    auto doryf = text::open_chat_format("dory2", tmp_dory.string(), "auto");
    check(doryf != nullptr, "dory2: Jinja format opens for reasoning_effort test");
    if (doryf) {
      std::string out; bool th = false;
      check(render_req(*doryf, R"({"messages":[{"role":"user","content":"hi"}]})", out, th) &&
                out.find("{reasoning effort: efficient}") == std::string::npos && out.find("<think>\n") != std::string::npos,
            "dory2: default renders thinking on without medium_effort");
      check(render_req(*doryf, R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none"})", out, th) &&
                out.find("<think></think>") != std::string::npos && out.find("{reasoning effort: efficient}") == std::string::npos,
            "dory2: top-level reasoning_effort=none disables thinking");
      check(render_req(*doryf, R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"medium"})", out, th) &&
                out.find("{reasoning effort: efficient}") != std::string::npos && out.find("<think>\n") != std::string::npos,
            "dory2: top-level reasoning_effort=medium enables medium_effort efficient tag");
      check(render_req(*doryf, R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"medium","chat_template_kwargs":{"medium_effort":false}})", out, th) &&
                out.find("{reasoning effort: efficient}") == std::string::npos && out.find("<think>\n") != std::string::npos,
            "dory2: explicit chat_template_kwargs.medium_effort=false overrides reasoning_effort=medium");
    }
    const auto tmp_hy41 = std::filesystem::temp_directory_path() / ("xen_test_hy41_effort_" + ts);
    std::filesystem::create_directories(tmp_hy41);
    {
      std::ofstream f(tmp_hy41 / "chat_template.jinja");
      f << "{%- if not reasoning_effort is defined -%}{%- set reasoning_effort = 'high' -%}"
        << "{%- elif reasoning_effort not in ['no_think', 'high'] -%}"
        << "{{- raise_exception('bad effort: ' + reasoning_effort) -}}{%- endif -%}"
        << "{%- if not preserved_thinking is defined -%}{%- set preserved_thinking = false -%}{%- endif -%}"
        << "<sys>reasoning_effort:{{ reasoning_effort }};preserved:{{ preserved_thinking }};tools:{{ 1 if tools else 0 }}</sys>"
        << "{%- for m in messages -%}<{{ m.role }}>{%- if m.reasoning_content and preserved_thinking -%}<t>{{ m.reasoning_content }}</t>{%- endif -%}{{ m.content }}</{{ m.role }}>{%- endfor -%}"
        << "{%- if add_generation_prompt -%}"
        << "{%- if reasoning_effort == 'no_think' -%}<asst><think:opensource></think:opensource>"
        << "{%- else -%}<asst><think:opensource>{%- endif -%}{%- endif -%}";
    }
    auto hy41f = text::open_chat_format("hy41", tmp_hy41.string(), "auto");
    check(hy41f != nullptr, "hy41: Jinja format opens for reasoning_effort test");
    if (hy41f) {
      std::string out; bool th = false;
      check(render_req(*hy41f, R"({"messages":[{"role":"user","content":"hi"}]})", out, th) &&
                out.find("reasoning_effort:high") != std::string::npos &&
                out.find("<think:opensource></think:opensource>") == std::string::npos && th,
            "hy41: default renders reasoning_effort=high with open think");
      check(render_req(*hy41f, R"({"messages":[{"role":"user","content":"hi"}],"enable_thinking":false})", out, th) &&
                out.find("reasoning_effort:no_think") != std::string::npos &&
                out.find("<think:opensource></think:opensource>") != std::string::npos && !th,
            "hy41: top-level enable_thinking=false maps to reasoning_effort=no_think");
      check(render_req(*hy41f, R"({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}})", out, th) &&
                out.find("reasoning_effort:no_think") != std::string::npos &&
                out.find("<think:opensource></think:opensource>") != std::string::npos && !th,
            "hy41: chat_template_kwargs.enable_thinking=false maps to reasoning_effort=no_think");
      check(render_req(*hy41f, R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none"})", out, th) &&
                out.find("reasoning_effort:no_think") != std::string::npos && !th,
            "hy41: top-level reasoning_effort=none aliases to no_think");
      check(render_req(*hy41f, R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"no_think"})", out, th) &&
                out.find("reasoning_effort:no_think") != std::string::npos && !th,
            "hy41: explicit reasoning_effort=no_think disables thinking");
      check(render_req(*hy41f, R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"medium"})", out, th) &&
                out.find("reasoning_effort:high") != std::string::npos && th,
            "hy41: OpenAI reasoning_effort=medium maps cleanly to high");
      // Hy4.1 preserve_thinking -> preserved_thinking mirror (with and without tools, plus explicit preserved_thinking precedence)
      auto render_hy41_pt = [&](const char *msgs_json, const char *tools_json, text::Flag pt_flag, const char *kw_json, std::string &o) {
        json::Value mv, tv, kv;
        if (!json::parse(msgs_json, mv)) return false;
        const json::Value *tp = nullptr;
        if (tools_json) {
          if (!json::parse(tools_json, tv)) return false;
          tp = &tv;
        }
        text::ChatOptions opt;
        opt.preserve_thinking = pt_flag;
        if (kw_json) {
          if (!json::parse(kw_json, kv)) return false;
          opt.kwargs = &kv;
        }
        std::string err;
        return hy41f->render(mv, tp, opt, o, err);
      };
      const char *kHist = R"([{"role":"user","content":"q1"},{"role":"assistant","reasoning_content":"chain","content":"a1"},{"role":"user","content":"q2"}])";
      const char *kTool = R"([{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}])";
      check(render_hy41_pt(kHist, nullptr, text::Flag::yes, nullptr, out) &&
                out.find("<t>chain</t>") != std::string::npos && out.find("tools:0") != std::string::npos,
            "hy41: preserve_thinking=yes mirrors onto preserved_thinking=true (no tools)");
      check(render_hy41_pt(kHist, kTool, text::Flag::yes, nullptr, out) &&
                out.find("<t>chain</t>") != std::string::npos && out.find("tools:1") != std::string::npos,
            "hy41: preserve_thinking=yes mirrors onto preserved_thinking=true (with tools)");
      check(render_hy41_pt(kHist, kTool, text::Flag::no, nullptr, out) &&
                out.find("<t>chain</t>") == std::string::npos && out.find("tools:1") != std::string::npos,
            "hy41: preserve_thinking=no mirrors onto preserved_thinking=false (with tools)");
      check(render_hy41_pt(kHist, nullptr, text::Flag::yes, R"({"preserved_thinking":false})", out) &&
                out.find("<t>chain</t>") == std::string::npos,
            "hy41: explicit chat_template_kwargs.preserved_thinking=false overrides preserve_thinking=yes");
      check(render_hy41_pt(kHist, nullptr, text::Flag::no, R"({"preserved_thinking":true})", out) &&
                out.find("<t>chain</t>") != std::string::npos,
            "hy41: explicit chat_template_kwargs.preserved_thinking=true overrides preserve_thinking=no");
    }
    std::filesystem::remove_all(tmp_hy41);
    std::filesystem::remove_all(tmp_ink);
    std::filesystem::remove_all(tmp_dory);
  }

  std::printf("chat: %zu render cases, %zu parser cases, %d leading-whitespace deviations; nanbeige43 %zu render cases; flint %zu render, %zu parser; "
              "qwen4 %zu render (x2: built-in + Jinja), %zu parser; jinja %zu render cases\n",
              render.size(), parser.size(), g_deviations, nb_render, fl_render, fl_parser, q4_render, q4_parser, jinja_cases);
  std::printf("chat: %d tool-call recovery cases\n", g_recovery);
  std::printf("chat: %d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
