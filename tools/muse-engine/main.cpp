// xenithium-muse-engine: the engine-path forward of Muse-Glimmer-1.5-30B (text only) on one Arc Pro B70: the
// checkpoint's W4 ct_zp g32 pack loaded through the engine's DenseStore, every projection and the head on the
// engine's W4 XMX GEMMs (w4a16_gemm_rows / w4a16_gemm_pf), the gated GQA / norms / SwiGLU kernels in
// src/arch/muse/engine_kernels.cpp. Greedy decode; dumps use the M1 reference dump schema (tests/muse_ref.py).
//
//   xenithium-muse-engine --model PACK --validate
//   xenithium-muse-engine --model PACK --prompt "..." [--max-new 32] [--prefill-chunk 256] [--context 8192]
//   xenithium-muse-engine --model PACK --batch prompts.tsv --max-new 48 --out-dir DIR [--ref-dir DIR]
//   xenithium-muse-engine --model PACK --batch prompts.tsv --drafter DIR --capture-dir DIR [--max-new N]
//     (DBlaze capture: greedy reply, then a teacher-forced prefill pass saving the 5 target taps (layers
//      1/13/25/37/49, the exact bf16 features the drafter reads) and the target head input (post-final-norm xn)
//      per position: raw files converted to Qwen4-style .ckpt by scripts/muse_capture_to_ckpt.py)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "xenithium/arch/muse/arch.hpp"
#include "xenithium/arch/muse/config.hpp"
#include "xenithium/arch/muse/engine_model.hpp"
#include "xenithium/arch/muse/vision.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/serve/backend.hpp"
#include "xenithium/text/jinja.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

namespace muse = xenithium::arch::muse;
namespace text = xenithium::text;
namespace json = xenithium::json;

namespace {

std::vector<int32_t> parse_tokens(const std::string &s) {
  std::vector<int32_t> out;
  size_t at = 0;
  while (at < s.size()) {
    const size_t comma = s.find(',', at);
    const std::string piece = s.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
    if (!piece.empty()) out.push_back(static_cast<int32_t>(std::stol(piece)));
    if (comma == std::string::npos) break;
    at = comma + 1;
  }
  return out;
}

void usage(const char *a0) {
  std::fprintf(stderr,
               "usage: %s --model PACK [--validate]\n"
               "          --prompt TEXT [--max-new N] | --chat TEXT [--system S] [--effort E] | --tokens a,b,c [--max-new N]\n"
               "          | --batch FILE [--ref-dir DIR] | --batch FILE --capture-dir DIR --drafter DIR\n"
               "       options: --out FILE --out-dir DIR --context N --prefill-chunk N --top K --quiet [--plan] [--chunked]\n"
               "                --kv bf16|int8|int4 --drafter DIR [--drafter-depth N] [--drafter-tree N] [--drafter-cut F] [--drafter-int4 0|1]\n"
               "                --tp 1|2|4 (TP2 weight split / TP4 quad require XEN_MUSE_TP2_ROW=0 and XEN_MUSE_QAT_FULL=1 for TP4)\n"
               "                --capture-dir DIR [--capture-eos 200001,200008]\n"
               "                --check-prefill-parts (interleaved split/whole parity on two slots)\n",
               a0);
}

std::string read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct Step {
  int32_t token = 0;
  std::vector<float> logits;
  int32_t argmax = 0;
};

void write_dump(const std::string &out_file, const std::vector<int32_t> &prompt, const std::vector<int32_t> &generated,
                const std::vector<Step> &steps, int n_vocab, int top_k, const std::string &model_dir) {
  const std::string bin_file = out_file + ".logits.f32";
  std::FILE *fb = std::fopen(bin_file.c_str(), "wb");
  if (!fb) throw std::runtime_error("cannot write " + bin_file);
  for (const Step &s : steps) std::fwrite(s.logits.data(), sizeof(float), s.logits.size(), fb);
  std::fclose(fb);
  std::FILE *f = std::fopen(out_file.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + out_file);
  std::fprintf(f, "{\"model\":\"%s\",\"prompt\":[", model_dir.c_str());
  for (size_t i = 0; i < prompt.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", prompt[i]);
  std::fprintf(f, "],\"generated\":[");
  for (size_t i = 0; i < generated.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", generated[i]);
  std::fprintf(f, "],\"n_vocab\":%d,\"steps\":[", n_vocab);
  std::vector<int32_t> idx;
  for (size_t i = 0; i < steps.size(); ++i) {
    const auto &lg = steps[i].logits;
    idx.resize(lg.size());
    for (size_t j = 0; j < lg.size(); ++j) idx[j] = static_cast<int32_t>(j);
    const size_t k = std::min<size_t>(static_cast<size_t>(top_k), lg.size());
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) { return lg[a] != lg[b] ? lg[a] > lg[b] : a < b; });
    std::fprintf(f, "%s{\"step\":%zu,\"token\":%d,\"logit\":%.6f,\"full_row\":%zu,\"top\":[", i ? "," : "", i, steps[i].token,
                 static_cast<double>(lg[idx[0]]), i);
    for (size_t j = 0; j < k; ++j) std::fprintf(f, "%s[%d,%.6f]", j ? "," : "", idx[j], static_cast<double>(lg[idx[j]]));
    std::fprintf(f, "]}");
  }
  std::fprintf(f, "],\"full_logits_file\":\"%s\",\"full_logits_rows\":%zu}\n", bin_file.c_str(), steps.size());
  std::fclose(f);
}

struct Job {
  std::string name;
  std::vector<int32_t> tokens;
  bool teacher_force = false;
};

bool g_chunked = false;  // --chunked: a dump with chunked prefill (only the chunk's last row per call)

// Real-checkpoint regression: keep the prompt's logits, QAT head input and DFlash taps bit-exact across
// several layer boundaries while another slot runs the normal decode/verify graphs.
void check_prefill_parts(muse::EngineModel &m) {
  const int n = std::min(512, m.prefill_chunk());
  if (n < 64 || m.slots() < 2 || !m.prefill_long_parts())
    throw std::runtime_error("prefill parity needs two slots and prefill chunk >= 64");
  std::vector<int32_t> prompt(static_cast<size_t>(n)), other(32);
  for (int i = 0; i < n; ++i) prompt[static_cast<size_t>(i)] = 1000 + (i * 37) % 7000;
  for (size_t i = 0; i < other.size(); ++i) other[i] = 9000 + static_cast<int32_t>(i * 31);
  prompt[0] = other[0] = m.config().bos_token_id;

  m.capture_enable(m.has_drafter());
  m.begin(1);
  m.prefill(1, prompt.data(), n, -1);
  const int32_t expected_pick = m.prefill_pick();
  std::vector<float> expected_logits, actual_logits;
  m.prefill_logits(expected_logits);
  std::vector<uint16_t> expected_taps, expected_head, actual_taps, actual_head;
  const int draft_depth = m.draft_depth(2);
  std::vector<int32_t> expected_drafts;
  if (m.has_drafter()) {
    m.capture_take(n, expected_taps, expected_head);
    expected_drafts = m.first_drafts(1, expected_pick, draft_depth, 2);
  }

  m.begin(1);
  m.begin(0);
  m.prefill(0, other.data(), static_cast<int>(other.size()), -1);
  int32_t next = m.prefill_pick();
  std::vector<int32_t> drafts;
  if (m.has_drafter()) drafts = m.first_drafts(0, next, draft_depth, 2);

  m.prefill_begin(1, prompt.data(), n, -1);
  int parts = 1, decode_steps = 0;
  while (!m.prefill_advance(3)) {
    ++parts;
    if (m.has_drafter()) {
      std::vector<int32_t> feed{next};
      feed.insert(feed.end(), drafts.begin(), drafts.end());
      m.verify({{0, feed.data(), static_cast<int>(feed.size()), nullptr}});
      std::vector<int32_t> picks(feed.size());
      m.picks(static_cast<int>(picks.size()), picks.data());
      int keep = 1;
      while (keep < static_cast<int>(feed.size()) && picks[static_cast<size_t>(keep - 1)] == feed[static_cast<size_t>(keep)]) ++keep;
      next = picks[static_cast<size_t>(keep - 1)];
      auto out = m.accept({{keep, picks.data(), draft_depth, nullptr}});
      drafts = out.empty() ? std::vector<int32_t>{} : std::move(out[0]);
    } else {
      m.step({0}, &next);
      m.picks(1, &next);
    }
    ++decode_steps;
  }
  m.prefill_logits(actual_logits);
  if (m.prefill_pick() != expected_pick || actual_logits != expected_logits)
    throw std::runtime_error("split prefill logits differ from the whole prompt");
  if (m.has_drafter()) {
    m.capture_take(n, actual_taps, actual_head);
    if (actual_taps != expected_taps || actual_head != expected_head)
      throw std::runtime_error("split prefill taps or final head input differ");
    if (m.first_drafts(1, expected_pick, draft_depth, 2) != expected_drafts)
      throw std::runtime_error("split prefill drafts differ");
  }

  // An aborted part must not leave the slot or scratch pending when the request is re-admitted.
  m.begin(1);
  m.prefill_begin(1, prompt.data(), n, -1);
  if (m.prefill_advance(1)) throw std::runtime_error("expected a pending prefill part");
  m.prefill_abort();
  m.begin(1);
  m.prefill(1, prompt.data(), n, -1);
  m.prefill_logits(actual_logits);
  if (actual_logits != expected_logits) throw std::runtime_error("prefill after abort differs");
  std::printf("PASS: %d layers in %d parts with %d interleaved decode steps; logits%s and abort/reuse match the whole prompt.\n",
              m.prefill_layers(), parts, decode_steps, m.has_drafter() ? ", taps, head input, drafts" : "");
}


void run_job(muse::EngineModel &m, const Job &job, int max_new, int top_k, const std::string &out_file, bool quiet, const std::string &model_dir,
             const text::Tokenizer *tok) {
  const auto &cfg = m.config();
  // every prompt row's logits are needed for a dump; a chunked prefill call returns only its last row
  const int chunk = (out_file.empty() || g_chunked) ? m.prefill_chunk() : 1;
  std::vector<Step> steps;
  std::vector<int32_t> generated;
  std::vector<int32_t> prompt = job.tokens;
  m.begin(0);
  double prompt_s = 0.0, decode_s = 0.0;
  {
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t at = 0; at < job.tokens.size(); at += static_cast<size_t>(chunk)) {
      const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk), job.tokens.size() - at));
      m.prefill(0, job.tokens.data() + at, n, static_cast<int32_t>(at + static_cast<size_t>(n) < job.tokens.size() ? job.tokens[at + static_cast<size_t>(n)] : -1));
      std::vector<float> row;
      m.prefill_logits(row);
      Step s;
      s.token = job.tokens[at + static_cast<size_t>(n) - 1];
      s.logits = std::move(row);
      s.argmax = static_cast<int32_t>(std::max_element(s.logits.begin(), s.logits.end()) - s.logits.begin());
      steps.push_back(std::move(s));
    }
    prompt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  const int64_t gen_from = static_cast<int64_t>(job.tokens.size()) - 1;
  std::vector<int32_t> teacher_tokens;
  if (job.teacher_force) {
    for (int64_t s = gen_from + 1; s < static_cast<int64_t>(steps.size()) && (int)(s - gen_from) <= max_new; ++s)
      teacher_tokens.push_back(steps[static_cast<size_t>(s)].token);
    generated = teacher_tokens;
  } else if (!m.has_drafter()) {
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < max_new; ++i) {
      const int32_t next = steps.back().argmax;
      generated.push_back(next);
      const int32_t feed = next;
      m.step({0}, &feed);
      std::vector<float> row;
      m.logits(1, row);
      Step s;
      s.token = next;
      s.logits = std::move(row);
      s.argmax = static_cast<int32_t>(std::max_element(s.logits.begin(), s.logits.end()) - s.logits.begin());
      steps.push_back(std::move(s));
      if (!quiet && max_new >= 16 && ((i + 1) % 8 == 0 || i + 1 == max_new)) {
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::printf("  ... %sdecode %d/%d (%.1f s, %.3f s/tok, %.1f tok/s)\n", job.name.empty() ? "" : (job.name + " ").c_str(), i + 1,
                    max_new, el, el / (i + 1), (i + 1) / el);
        std::fflush(stdout);
      }
    }
    decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  } else {
    // DFlash-2 speculative decode: each verify step runs the fed token + its drafts (1..16 rows), walks the engine's
    // accept rule (keep the leading drafts that equal the emitted tokens, plus one), and drafts the next block. The
    // tokens and the per-token logits rows are the plain greedy loop's bit for bit (the verify rows are independent).
    const auto t1 = std::chrono::steady_clock::now();
    const int V = static_cast<int>(m.vocab());
    const bool want_logits = !out_file.empty();
    const int depth_max = m.draft_depth(1);
    std::vector<int32_t> toks, picks, nx, drafts;
    std::vector<float> rows_logits;
    int32_t next = steps.back().argmax;
    generated.push_back(next);  // the prompt's first output token
    drafts = m.first_drafts(0, next, depth_max, 1);
    int spec_steps = 0, spec_drafts = 0, spec_kept = 0;
    while (static_cast<int>(generated.size()) < max_new) {
      const int rows = 1 + static_cast<int>(drafts.size());
      toks.assign(static_cast<size_t>(rows), next);
      for (int r = 1; r < rows; ++r) toks[static_cast<size_t>(r)] = drafts[static_cast<size_t>(r - 1)];
      m.verify({{0, toks.data(), rows, nullptr}});
      picks.resize(static_cast<size_t>(rows));
      m.picks(rows, picks.data());
      if (want_logits) m.logits(rows, rows_logits);
      nx.clear();
      bool hit_max = false;
      int keep = 0;
      for (int r = 0; r < rows; ++r) {
        Step s;
        s.token = toks[static_cast<size_t>(r)];
        if (want_logits) s.logits.assign(rows_logits.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(r) * V),
                                         rows_logits.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(r + 1) * V));
        s.argmax = picks[static_cast<size_t>(r)];
        steps.push_back(std::move(s));
        const int32_t tok = picks[static_cast<size_t>(r)];
        nx.push_back(tok);
        generated.push_back(tok);
        ++keep;
        if (static_cast<int>(generated.size()) >= max_new) {
          hit_max = true;
          break;
        }
        if (r + 1 >= rows || tok != toks[static_cast<size_t>(r + 1)]) break;  // the draft was not the emitted token
      }
      next = nx[static_cast<size_t>(keep - 1)];
      ++spec_steps;
      spec_drafts += rows - 1;
      spec_kept += keep - 1;
      const bool more = static_cast<int>(generated.size()) < max_new;
      auto d = m.accept({{keep, nx.data(), more ? depth_max : 0, nullptr}});
      drafts = d.empty() ? std::vector<int32_t>{} : std::move(d[0]);
      if (!quiet && max_new >= 16 && ((static_cast<int>(generated.size()) % 8) == 0 || generated.size() == static_cast<size_t>(max_new))) {
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::printf("  ... %sdecode %zu/%d (%.1f s, %.3f s/tok, %.1f tok/s)\n", job.name.empty() ? "" : (job.name + " ").c_str(),
                    generated.size(), max_new, el, el / static_cast<double>(generated.size()), static_cast<double>(generated.size()) / el);
        std::fflush(stdout);
      }
      if (hit_max) {
        // the last emitted token's own logits row (the plain loop feeds every generated token): one 1-row verify
        m.verify({{0, &next, 1, nullptr}});
        int32_t pk = 0;
        m.picks(1, &pk);
        std::vector<float> row;
        m.logits(1, row);
        Step s;
        s.token = next;
        s.logits = std::move(row);
        s.argmax = pk;
        steps.push_back(std::move(s));
        m.accept({{1, &next, 0, nullptr}});
        break;
      }
      if (!more) break;
    }
    decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    if (!quiet)
      std::printf("spec: %d verify steps, %.2f tok/step, %.2f drafts/step, %.2f accepted/step, depth %d\n", spec_steps,
                  spec_steps > 0 ? static_cast<double>(generated.size() - 1) / spec_steps : 0.0,
                  spec_steps > 0 ? static_cast<double>(spec_drafts) / spec_steps : 0.0,
                  spec_steps > 0 ? static_cast<double>(spec_kept) / spec_steps : 0.0, depth_max);
  }
  if (!quiet) {
    if (!job.name.empty()) std::printf("[%s] ", job.name.c_str());
    std::printf("prompt: %zu tokens in %.2f s (%.3f s/tok, %.1f tok/s, chunk %d)\n", job.tokens.size(), prompt_s,
                prompt_s / std::max<size_t>(job.tokens.size(), 1), job.tokens.size() / std::max(prompt_s, 1e-9), chunk);
    if (!job.teacher_force)
      std::printf("greedy: %d tokens in %.2f s (%.3f s/tok, %.1f tok/s)\n", max_new, decode_s, decode_s / std::max(max_new, 1),
                  max_new / std::max(decode_s, 1e-9));
    std::printf("generated:");
    for (int32_t t : generated) std::printf(" %d", t);
    std::printf("\n");
    if (tok) {
      std::string txt;
      for (int32_t t : generated) tok->decode_piece(t, txt, true);
      std::printf("generated text: %s\n", txt.c_str());
    }
    std::fflush(stdout);
  }
  if (!out_file.empty()) {
    write_dump(out_file, prompt, generated, steps, cfg.vocab, top_k, model_dir);
    if (!quiet) std::printf("wrote %s (+ %s, %zu rows)\n", out_file.c_str(), (out_file + ".logits.f32").c_str(), steps.size());
  }
}

// Teacher-forced parity over `chunk`-row calls: rows are produced by prefill calls only (the reference dumps' rows
// are prompt[0..s] for s < P, then prompt + generated[0..]); a chunk of rows of ONE call returns only the last row,
// so teacher-forcing feeds one row per call.
void run_tf(muse::EngineModel &m, const Job &job, const std::string &out_file, int top_k, bool quiet, const std::string &model_dir,
            const text::Tokenizer *tok) {
  (void)tok;
  const auto &cfg = m.config();
  std::vector<Step> steps;
  m.begin(0);
  for (size_t i = 0; i < job.tokens.size(); ++i) {
    const int32_t t = job.tokens[i];
    m.prefill(0, &t, 1, -1);
    std::vector<float> row;
    m.prefill_logits(row);
    Step s;
    s.token = t;
    s.logits = std::move(row);
    s.argmax = static_cast<int32_t>(std::max_element(s.logits.begin(), s.logits.end()) - s.logits.begin());
    steps.push_back(std::move(s));
  }
  if (!quiet) std::printf("[%s] teacher-forced: %zu rows\n", job.name.c_str(), steps.size());
  if (!out_file.empty()) write_dump(out_file, job.tokens, {}, steps, cfg.vocab, top_k, model_dir);
}

// ---- DBlaze capture -----------------------------------------------------------------------------------------------
// One record per job: greedy reply (DFlash spec decode when the drafter is loaded, else plain greedy), then a
// teacher-forced prefill pass over prompt + reply saving the 5 target taps [T][5 H] (the exact bf16 features the
// drafter reads at serve time) and the target head input [T][H] (post-final-norm xn: frozen lm_head -> teacher logits).
// Raw little-endian: "MUSECAP1", u32 T, prompt_len, hidden, taps, vocab, gen_len; i32 ids[T]; u16 taps[T*taps*hidden];
// u16 head[T*hidden].  scripts/muse_capture_to_ckpt.py converts to the Qwen4 DBlaze .ckpt layout.
bool eos_of(const std::vector<int32_t> &eos, int32_t t) {
  for (int32_t e : eos)
    if (t == e) return true;
  return false;
}

void capture_run_job(muse::EngineModel &m, const Job &job, int max_new, bool quiet, const std::string &cap_dir,
                     const std::vector<int32_t> &eos, const text::Tokenizer *tok, bool align) {
  const auto &cfg = m.config();
  const int H = cfg.hidden, V = cfg.vocab;
  const std::string raw_path = cap_dir + "/" + job.name + ".raw";
  const std::string meta_path = cap_dir + "/" + job.name + ".json";
  if (access(meta_path.c_str(), F_OK) == 0 && access(raw_path.c_str(), F_OK) == 0) {
    if (!quiet) std::printf("[%s] capture exists, skipped\n", job.name.c_str());
    return;
  }
  const int chunk = m.prefill_chunk();
  std::vector<int32_t> generated;
  int spec_steps = 0, spec_drafts = 0, spec_kept = 0, depth_max = 0;
  const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  m.begin(0);
  // 1) greedy reply: prompt prefill (chunks), first token from the last prompt row, then spec or plain decode
  {
    std::vector<float> row;
    for (size_t at = 0; at < job.tokens.size(); at += static_cast<size_t>(chunk)) {
      const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk), job.tokens.size() - at));
      m.prefill(0, job.tokens.data() + at, n, static_cast<int32_t>(at + static_cast<size_t>(n) < job.tokens.size() ? job.tokens[at + static_cast<size_t>(n)] : -1));
    }
    m.prefill_logits(row);
    int32_t next = static_cast<int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
    generated.push_back(next);
    if (m.has_drafter() && !eos_of(eos, next) && static_cast<int>(generated.size()) < max_new) {
      depth_max = m.draft_depth(1);
      std::vector<int32_t> toks, picks, nx, drafts = m.first_drafts(0, next, depth_max, 1);
      while (!eos_of(eos, next) && static_cast<int>(generated.size()) < max_new) {
        const int rows = 1 + static_cast<int>(drafts.size());
        toks.assign(static_cast<size_t>(rows), next);
        for (int r = 1; r < rows; ++r) toks[static_cast<size_t>(r)] = drafts[static_cast<size_t>(r - 1)];
        m.verify({{0, toks.data(), rows, nullptr}});
        picks.resize(static_cast<size_t>(rows));
        m.picks(rows, picks.data());
        nx.clear();
        bool stop = false, hit_max = false;
        int keep = 0;
        for (int r = 0; r < rows; ++r) {
          const int32_t tok = picks[static_cast<size_t>(r)];
          nx.push_back(tok);
          generated.push_back(tok);
          ++keep;
          if (eos_of(eos, tok)) { stop = true; break; }
          if (static_cast<int>(generated.size()) >= max_new) { hit_max = true; break; }
          if (r + 1 >= rows || tok != toks[static_cast<size_t>(r + 1)]) break;  // the draft was not the emitted token
        }
        next = nx[static_cast<size_t>(keep - 1)];
        ++spec_steps;
        spec_drafts += rows - 1;
        spec_kept += keep - 1;
        const bool more = !stop && !hit_max && static_cast<int>(generated.size()) < max_new;
        auto d = m.accept({{keep, nx.data(), more ? depth_max : 0, nullptr}});
        drafts = d.empty() ? std::vector<int32_t>{} : std::move(d[0]);
        if (!more) break;
      }
    } else if (!m.has_drafter()) {
      int32_t cur = next;
      while (!eos_of(eos, cur) && static_cast<int>(generated.size()) < max_new) {
        m.step({0}, &cur);
        m.logits(1, row);
        cur = static_cast<int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
        generated.push_back(cur);
      }
    }
  }
  const double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0;
  // 2) teacher-forced pass over prompt + reply: the same `run()` path the drafter's taps come from.  align=true runs
  //    16-row verify calls and also keeps the engine's per-row argmax pick for the greedy-alignment check (slow);
  //    align=false runs prefill chunks (fast; the hidden/taps are the same kind of chunked prefill pass Qwen4's XCAP
  //    endpoint captures, and there are no picks).
  std::vector<int32_t> ids = job.tokens;
  ids.insert(ids.end(), generated.begin(), generated.end());
  const int T = static_cast<int>(ids.size());
  std::vector<uint16_t> taps, head;
  std::vector<int32_t> picks_all;
  taps.reserve(static_cast<size_t>(T) * 5 * H);
  head.reserve(static_cast<size_t>(T) * H);
  picks_all.reserve(static_cast<size_t>(T));
  m.capture_enable(true);
  m.begin(0);
  {
    std::vector<uint16_t> tp, hd;
    std::vector<int32_t> pk;
    if (align) {
      for (size_t at = 0; at < ids.size(); at += 16) {
        const int n = static_cast<int>(std::min<size_t>(16, ids.size() - at));
        m.verify({{0, ids.data() + at, n, nullptr}});
        m.capture_take(n, tp, hd);
        pk.resize(static_cast<size_t>(n));
        m.picks(n, pk.data());
        taps.insert(taps.end(), tp.begin(), tp.end());
        head.insert(head.end(), hd.begin(), hd.end());
        picks_all.insert(picks_all.end(), pk.begin(), pk.end());
        m.accept({{n, ids.data() + at, 0, nullptr}});
      }
    } else {
      for (size_t at = 0; at < ids.size(); at += static_cast<size_t>(chunk)) {
        const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk), ids.size() - at));
        m.prefill(0, ids.data() + at, n, -1);
        m.capture_take(n, tp, hd);
        taps.insert(taps.end(), tp.begin(), tp.end());
        head.insert(head.end(), hd.begin(), hd.end());
      }
    }
  }
  m.capture_enable(false);
  if (static_cast<int>(taps.size()) != T * 5 * H || static_cast<int>(head.size()) != T * H || (align && static_cast<int>(picks_all.size()) != T))
    throw std::runtime_error("capture: tap/head/pick size mismatch");
  // greedy alignment: on every fed reply row r (loss_mask=1), the teacher argmax at r is the emitted token r+1.
  // (The first reply token is predicted by the last prompt row; record separately whether the verify pass matches
  // the prefill pass there.)
  const int P0 = static_cast<int>(job.tokens.size());
  int align_checked = 0, align_bad = 0;
  int prefill_ok = -1;
  if (align) {
    prefill_ok = (P0 >= 1 && picks_all[static_cast<size_t>(P0 - 1)] == ids[static_cast<size_t>(P0)]) ? 1 : 0;
    for (int t = P0; t + 1 < T; ++t) {
      ++align_checked;
      if (picks_all[static_cast<size_t>(t)] != ids[static_cast<size_t>(t + 1)]) ++align_bad;
    }
  }
  // 3) write raw + meta atomically
  {
    const std::string tmp = raw_path + ".tmp";
    std::FILE *f = std::fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + tmp);
    const char magic[8] = {'M', 'U', 'S', 'E', 'C', 'A', 'P', '1'};
    const uint32_t hdr[6] = {static_cast<uint32_t>(T), static_cast<uint32_t>(job.tokens.size()), static_cast<uint32_t>(H),
                             static_cast<uint32_t>(5), static_cast<uint32_t>(V), static_cast<uint32_t>(generated.size())};
    bool ok = std::fwrite(magic, 1, 8, f) == 8 && std::fwrite(hdr, 4, 6, f) == 6 &&
              std::fwrite(ids.data(), 4, ids.size(), f) == ids.size() && std::fwrite(taps.data(), 2, taps.size(), f) == taps.size() &&
              std::fwrite(head.data(), 2, head.size(), f) == head.size() &&
              (picks_all.empty() || std::fwrite(picks_all.data(), 4, picks_all.size(), f) == picks_all.size());
    if (std::fclose(f) != 0) ok = false;
    if (!ok) throw std::runtime_error("short write " + tmp);
    if (std::rename(tmp.c_str(), raw_path.c_str()) != 0) throw std::runtime_error("cannot rename " + raw_path);
  }
  {
    std::FILE *f = std::fopen(meta_path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + meta_path);
    std::fprintf(f, "{\"name\":\"%s\",\"prompt_tokens\":%zu,\"gen_tokens\":%zu,\"T\":%d,\"hidden\":%d,\"taps\":5,"
                    "\"gen_s\":%.1f,\"spec_steps\":%d,\"spec_drafts\":%d,\"spec_kept\":%d,\"depth\":%d,\"eos_stop\":%s,"
                    "\"align_checked\":%d,\"align_bad\":%d,\"first_reply_prefill_vs_verify_ok\":%d,\"align_mode\":\"%s\",\"generated\":[",
                 job.name.c_str(), job.tokens.size(), generated.size(), T, H, gen_s, spec_steps, spec_drafts, spec_kept, depth_max,
                 (!generated.empty() && eos_of(eos, generated.back())) ? "true" : "false", align_checked, align_bad, prefill_ok,
                 align ? "verify16" : "prefill");
    for (size_t i = 0; i < generated.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", generated[i]);
    std::fprintf(f, "]}\n");
    std::fclose(f);
  }
  if (!quiet) {
    std::string txt;
    if (tok) for (int32_t t : generated) tok->decode_piece(t, txt, true);
    std::printf("[%s] prompt %zu + reply %zu = %d rows, %.1f s gen (%d steps, %.2f tok/step), align %s %d/%d, raw %s%s\n", job.name.c_str(),
                job.tokens.size(), generated.size(), T, gen_s, spec_steps,
                spec_steps > 0 ? static_cast<double>(generated.size() - 1) / spec_steps : 0.0, align ? "verify16" : "prefill(none)",
                align_checked - align_bad, align_checked,
                raw_path.c_str(), txt.empty() ? "" : ("\n  reply: " + txt.substr(0, 160)).c_str());
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::string model, prompt, chat, system, effort, tokens_arg, out_path, batch_path, out_dir, ref_dir, capture_dir, capture_eos;
  std::string vision_parity_dir;
  int vision_cpu = 0;
  int capture_align = 1;
  int max_new = 0, top_k = 64, prefill_chunk = 1024;
  int64_t context = 8192;
  bool validate = false, quiet = false, plan = false, chunked = false;
  bool check_parts = false;
  int tp = 1;
  std::string kv = "bf16", drafter_dir;
  int drafter_depth = 15, drafter_tree = 0, drafter_int4 = 0, draft_vocab = 0;
  double drafter_cut = 0.0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char *what) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", what);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model") model = need("--model");
    else if (a == "--prompt") prompt = need("--prompt");
    else if (a == "--chat") chat = need("--chat");
    else if (a == "--system") system = need("--system");
    else if (a == "--effort") effort = need("--effort");
    else if (a == "--tokens") tokens_arg = need("--tokens");
    else if (a == "--max-new") max_new = std::stoi(need("--max-new"));
    else if (a == "--out") out_path = need("--out");
    else if (a == "--batch") batch_path = need("--batch");
    else if (a == "--out-dir") out_dir = need("--out-dir");
    else if (a == "--ref-dir") ref_dir = need("--ref-dir");
    else if (a == "--context") context = std::stoll(need("--context"));
    else if (a == "--prefill-chunk") prefill_chunk = std::stoi(need("--prefill-chunk"));
    else if (a == "--tp") tp = std::stoi(need("--tp"));
    else if (a == "--top") top_k = std::stoi(need("--top"));
    else if (a == "--quiet") quiet = true;
    else if (a == "--validate") validate = true;
    else if (a == "--plan") plan = true;
    else if (a == "--chunked") chunked = true;
    else if (a == "--check-prefill-parts") check_parts = true;
    else if (a == "--kv") kv = need("--kv");
    else if (a == "--drafter") drafter_dir = need("--drafter");
    else if (a == "--drafter-depth") drafter_depth = std::stoi(need("--drafter-depth"));
    else if (a == "--drafter-tree") drafter_tree = std::stoi(need("--drafter-tree"));
    else if (a == "--drafter-cut") drafter_cut = std::stod(need("--drafter-cut"));
    else if (a == "--drafter-int4") drafter_int4 = std::stoi(need("--drafter-int4"));
    else if (a == "--draft-vocab") draft_vocab = std::stoi(need("--draft-vocab"));
    else if (a == "--capture-dir") capture_dir = need("--capture-dir");
    else if (a == "--capture-eos") capture_eos = need("--capture-eos");
    else if (a == "--capture-align") capture_align = std::stoi(need("--capture-align"));
    else if (a == "--vision-parity") vision_parity_dir = need("--vision-parity");
    else if (a == "--vision-cpu") vision_cpu = std::stoi(need("--vision-cpu"));
    else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
    else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); usage(argv[0]); return 2; }
  }
  if (!vision_parity_dir.empty()) {
    try {
      const std::string meta_raw = read_file(vision_parity_dir + "/golden_meta.json");
      if (meta_raw.empty()) throw std::runtime_error("missing golden_meta.json in " + vision_parity_dir);
      json::Value meta;
      std::string jerr;
      if (!json::parse(meta_raw, meta, &jerr) || !meta.is_object()) throw std::runtime_error("bad golden_meta.json: " + jerr);
      const json::Value *garr = meta.get_array("grid_thw");
      if (!garr || garr->arr.empty() || !garr->arr[0].is_array() || garr->arr[0].arr.size() < 3)
        throw std::runtime_error("golden_meta.json missing grid_thw");
      const int gh = static_cast<int>(std::llround(garr->arr[0].arr[1].num));
      const int gw = static_cast<int>(std::llround(garr->arr[0].arr[2].num));
      const int n_patches = gh * gw;
      const int n_merged = (gh / 2) * (gw / 2);

      auto read_f32 = [](const std::string &p, size_t n) {
        std::vector<float> v(n);
        std::FILE *f = std::fopen(p.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + p);
        const size_t got = std::fread(v.data(), sizeof(float), n, f);
        std::fclose(f);
        if (got != n) throw std::runtime_error("short read on " + p);
        return v;
      };
      std::unique_ptr<xenithium::l0::Loader> loader;
      std::unique_ptr<xenithium::Fabric> fab;
      if (!vision_cpu) {
        loader = std::make_unique<xenithium::l0::Loader>(xenithium::l0::Loader::open());
        fab = std::make_unique<xenithium::Fabric>(*loader, xenithium::serve::cards_for(*loader, 1, 0, "muse", true, false), false);
      }
      muse::MuseVisionEncoder enc(vision_cpu ? nullptr : fab.get(), vision_parity_dir, vision_cpu != 0, 16);
      const auto &vc = enc.config();
      const auto pv = read_f32(vision_parity_dir + "/golden_pv.f32", static_cast<size_t>(n_patches) * vc.patch_dim());
      const auto ref = read_f32(vision_parity_dir + "/golden_out_bf16.f32", static_cast<size_t>(n_merged) * vc.text_hidden);
      std::vector<uint16_t> out_bf16;
      double enc_ms = 0.0;
      enc.encode_patches(pv.data(), gh, gw, out_bf16, enc_ms);
      // Warm run for stable latency measurement
      double enc_ms2 = 0.0;
      enc.encode_patches(pv.data(), gh, gw, out_bf16, enc_ms2);

      double dot = 0.0, na = 0.0, nb = 0.0, min_row_cos = 1.0;
      const int H = vc.text_hidden;
      for (int r = 0; r < n_merged; ++r) {
        double rd = 0.0, ra = 0.0, rb = 0.0;
        for (int c = 0; c < H; ++c) {
          const uint32_t u = static_cast<uint32_t>(out_bf16[static_cast<size_t>(r) * H + c]) << 16;
          float a;
          __builtin_memcpy(&a, &u, 4);
          const float b = ref[static_cast<size_t>(r) * H + c];
          rd += static_cast<double>(a) * b;
          ra += static_cast<double>(a) * a;
          rb += static_cast<double>(b) * b;
        }
        dot += rd;
        na += ra;
        nb += rb;
        const double rc = rd / (std::sqrt(ra * rb) + 1e-12);
        if (rc < min_row_cos) min_row_cos = rc;
      }
      const double global_cos = dot / (std::sqrt(na * nb) + 1e-12);
      const auto &st = enc.stats();
      std::printf("VISION_PARITY mode=%s grid=%dx%d merged=%d global_cos=%.6f min_row_cos=%.6f cold_ms=%.1f warm_ms=%.1f gpu_gib=%.3f host_gib=%.3f load_s=%.2f\n",
                  vision_cpu ? "cpu" : "gpu", gh, gw, n_merged, global_cos, min_row_cos, enc_ms, enc_ms2,
                  st.gpu_bytes / 1073741824.0, st.host_bytes / 1073741824.0, st.load_seconds);
      // Also test end-to-end PNG decode + Lanczos-3 preprocess + encode_image if test_parity.png is present.
      const std::string png_raw = read_file(vision_parity_dir + "/test_parity.png");
      if (!png_raw.empty()) {
        xenithium::util::Image img;
        std::string ierr;
        if (!xenithium::util::decode_image(reinterpret_cast<const uint8_t *>(png_raw.data()), png_raw.size(), img, ierr))
          throw std::runtime_error("decode test_parity.png: " + ierr);
        std::vector<uint16_t> out_e2e;
        int m_e2e = 0;
        double e2e_ms = 0.0;
        if (!enc.encode_image(img, 1048576, out_e2e, m_e2e, e2e_ms, ierr))
          throw std::runtime_error("encode_image failed: " + ierr);
        if (m_e2e != n_merged) throw std::runtime_error("encode_image merged count mismatch");
        double d2 = 0.0, a2 = 0.0, b2 = 0.0;
        for (int r = 0; r < n_merged; ++r) {
          for (int c = 0; c < H; ++c) {
            const uint32_t u = static_cast<uint32_t>(out_e2e[static_cast<size_t>(r) * H + c]) << 16;
            float a;
            __builtin_memcpy(&a, &u, 4);
            const float b = ref[static_cast<size_t>(r) * H + c];
            d2 += static_cast<double>(a) * b;
            a2 += static_cast<double>(a) * a;
            b2 += static_cast<double>(b) * b;
          }
        }
        const double e2e_cos = d2 / (std::sqrt(a2 * b2) + 1e-12);
        std::printf("VISION_E2E_PNG mode=%s img=%dx%d merged=%d global_cos=%.6f e2e_ms=%.1f\n",
                    vision_cpu ? "cpu" : "gpu", img.w, img.h, m_e2e, e2e_cos, e2e_ms);
        if (e2e_cos < 0.995) return 1;
      }
      return global_cos >= 0.995 ? 0 : 1;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "vision-parity error: %s\n", e.what());
      return 1;
    }
  }
  if (model.empty()) { usage(argv[0]); return 2; }
  g_chunked = chunked;
  try {
    const auto mc = xenithium::model::ModelConfig::load(model);
    const auto arch = xenithium::model::open_arch(mc);
    if (validate) {
      const auto ck = xenithium::model::Checkpoint::open(model, false);
      std::vector<std::string> warnings;
      const auto bad = arch->validate(ck, &warnings);
      std::printf("arch: %s\n%s\n", std::string(arch->id()).c_str(), arch->describe().c_str());
      for (const auto &w : warnings) std::printf("warning: %s\n", w.c_str());
      if (bad.empty()) {
        std::printf("validate: OK (the pack has every engine-path tensor with the expected shape and dtype)\n");
        return 0;
      }
      std::printf("validate: %zu problems\n", bad.size());
      for (size_t i = 0; i < bad.size() && i < 40; ++i) std::printf("  %s\n", bad[i].c_str());
      return 1;
    }
    if (plan) {
      const auto ck = xenithium::model::Checkpoint::open(model, false);
      xenithium::model::DeployParams p;
      p.cards = tp;
      p.context = context;
      p.seqs = 1;
      p.kv_bytes = kv == "bf16" ? 2 : 1;
      p.kv_v4 = kv == "int4";
      const auto b = arch->budget(ck, p);
      std::printf("arch=%s cards=%d context=%lld kv=%s\n", std::string(arch->id()).c_str(), tp, static_cast<long long>(context), kv.c_str());
      for (const auto &r : b.rows)
        std::printf("  %-48s resident %8.3f GiB  step %.3f GiB  %s\n", r.name.c_str(), r.resident_bytes / 1073741824.0,
                    r.step_bytes / 1073741824.0, r.note.c_str());
      std::printf("resident %.2f GiB, floor %.2f ms/token at %.0f GB/s\n", b.resident_non_expert / 1073741824.0, b.floor_ms, p.bandwidth_gbs);
      for (const auto &n : b.notes) std::printf("  note: %s\n", n.c_str());
      return 0;
    }

    const bool need_tok = !prompt.empty() || !chat.empty();
    text::Tokenizer tok;
    std::string tok_err;
    bool have_tok = tok.load(model, tok_err);
    if (need_tok && !have_tok) {
      std::fprintf(stderr, "tokenizer: %s\n", tok_err.c_str());
      return 2;
    }
    std::vector<Job> jobs;
    if (!batch_path.empty()) {
      std::ifstream bf(batch_path);
      if (!bf) { std::fprintf(stderr, "cannot read %s\n", batch_path.c_str()); return 2; }
      std::string line;
      while (std::getline(bf, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) { std::fprintf(stderr, "batch line without a TAB: %s\n", line.c_str()); return 2; }
        Job j;
        j.name = line.substr(0, tab);
        if (!ref_dir.empty()) {
          const std::string rp = ref_dir + "/" + j.name + ".json";
          json::Value ref;
          std::string rerr;
          const std::string rtext = read_file(rp);
          if (rtext.empty() || !json::parse(rtext, ref, &rerr)) {
            if (!quiet) std::printf("[%s] no reference dump at %s; skipped\n", j.name.c_str(), rp.c_str());
            continue;
          }
          const json::Value *pr = ref.get_array("prompt"), *ge = ref.get_array("generated");
          if (!pr || !ge) { std::fprintf(stderr, "%s: not a reference dump\n", rp.c_str()); return 2; }
          for (const json::Value &v : pr->arr) j.tokens.push_back(static_cast<int32_t>(std::stol(v.str)));
          for (const json::Value &v : ge->arr) j.tokens.push_back(static_cast<int32_t>(std::stol(v.str)));
          j.teacher_force = true;
        } else {
          j.tokens = parse_tokens(line.substr(tab + 1));
          if (j.tokens.empty()) { std::fprintf(stderr, "batch line with no tokens: %s\n", line.c_str()); return 2; }
        }
        jobs.push_back(std::move(j));
      }
      if (jobs.empty()) { std::fprintf(stderr, "no jobs in %s\n", batch_path.c_str()); return 2; }
    } else if (!prompt.empty() || !chat.empty()) {
      std::string text_in;
      if (!chat.empty()) {
        json::Value globals;
        const std::string tpl_text = text::jinja::load_chat_template(model, &globals);
        std::string rerr;
        auto tpl = text::jinja::Template::parse(tpl_text, &rerr);
        if (!tpl) { std::fprintf(stderr, "chat template: %s\n", rerr.c_str()); return 2; }
        json::Value ctx = globals;
        json::Value msgs = json::Value::array();
        if (!system.empty()) {
          json::Value m = json::Value::object();
          m.set("role", json::Value::string("system"));
          m.set("content", json::Value::string(system));
          msgs.push(std::move(m));
        }
        {
          json::Value m = json::Value::object();
          m.set("role", json::Value::string("user"));
          m.set("content", json::Value::string(chat));
          msgs.push(std::move(m));
        }
        ctx.set("messages", std::move(msgs));
        ctx.set("tools", json::Value());
        ctx.set("add_generation_prompt", json::Value::boolean(true));
        if (!effort.empty()) ctx.set("reasoning_effort", json::Value::string(effort));
        if (!tpl->render(ctx, text_in, rerr)) { std::fprintf(stderr, "chat template: %s\n", rerr.c_str()); return 2; }
        std::printf("chat prompt (%zu chars)\n", text_in.size());
      } else {
        text_in = prompt;
      }
      const int32_t bos = muse::Config::load(model).bos_token_id;
      Job j;
      j.tokens = tok.encode(text_in);
      if (j.tokens.empty() || j.tokens.front() != bos) j.tokens.insert(j.tokens.begin(), bos);
      jobs.push_back(std::move(j));
    } else if (!tokens_arg.empty()) {
      Job j;
      j.tokens = parse_tokens(tokens_arg);
      if (j.tokens.empty()) { std::fprintf(stderr, "no --tokens given\n"); return 2; }
      jobs.push_back(std::move(j));
    } else if (!check_parts) {
      std::fprintf(stderr, "nothing to do: --prompt, --chat, --tokens or --batch\n");
      return 2;
    }
    if (max_new < 0) max_new = 0;
    if (!capture_dir.empty()) {
      if (batch_path.empty()) throw std::runtime_error("--capture-dir needs --batch FILE (name<TAB>token ids)");
      if (drafter_dir.empty()) throw std::runtime_error("--capture-dir needs --drafter DIR (its feature buffers hold the taps)");
      if (max_new < 1) throw std::runtime_error("--capture-dir needs --max-new N > 0");
      if (mkdir(capture_dir.c_str(), 0777) != 0 && errno != EEXIST) throw std::runtime_error("cannot create capture dir " + capture_dir);
    }

    const auto t_open = std::chrono::steady_clock::now();
    auto loader = std::make_unique<xenithium::l0::Loader>(xenithium::l0::Loader::open());
    auto fab = std::make_unique<xenithium::Fabric>(*loader, xenithium::serve::cards_for(*loader, tp, 0, "muse", true, true), false);
    muse::EngineOptions eo;
    eo.context = context;
    eo.prefill_chunk = prefill_chunk;
    if (check_parts) {
      if (tp != 1 || drafter_tree != 0) throw std::runtime_error("--check-prefill-parts requires TP1 and chain drafts");
      eo.slots = 2;
      eo.prefill_long_parts = true;
    }
    eo.quiet = quiet;
    eo.kv = kv;
    eo.drafter_dir = drafter_dir;
    eo.drafter_depth = drafter_depth;
    eo.drafter_tree = drafter_tree;
    eo.drafter_tree_wide = drafter_tree > 0 ? drafter_tree : 15;
    eo.draft_vocab = draft_vocab;
    eo.drafter_cut = drafter_cut;
    eo.drafter_dense_bytes = drafter_int4 ? 4 : 1;
    muse::EngineModel m(*fab, model, eo);
    if (check_parts) {
      check_prefill_parts(m);
      return 0;
    }
    const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_open).count();
    const auto &st = m.stats();
    const auto &cfg = m.config();
    if (!quiet) {
      std::printf("model: muse engine path (W4 ct_zp g32 XMX GEMMs + Muse attention kernels); LLM %.2f B params, 16.11 GB W4 weights; %d layers = %d local "
                  "(window %d, RoPE theta %.0f) + %d global (NoPE); KV %.0f MB (%s); drafter %.0f MB; context %lld; prefill chunk %d; drafter %s; open %.1f s\n",
                  st.parameters / 1e9, st.layers, st.local_layers, cfg.sliding_window, cfg.rope_theta, st.global_layers, st.kv_bytes / 1e6,
                  kv.c_str(), st.drafter_bytes / 1e6, static_cast<long long>(context), m.prefill_chunk(),
                  drafter_dir.empty() ? "none" : drafter_dir.c_str(), open_s);
      std::fflush(stdout);
    }
    for (const Job &job : jobs) {
      if (!capture_dir.empty()) {
        if (job.teacher_force) throw std::runtime_error("--capture-dir needs a plain --batch of token ids (no --ref-dir)");
        std::vector<int32_t> eos = {200001, 200008};
        if (!capture_eos.empty()) {
          eos.clear();
          for (int32_t t : parse_tokens(capture_eos)) eos.push_back(t);
        }
        capture_run_job(m, job, max_new, quiet, capture_dir, eos, have_tok ? &tok : nullptr, capture_align != 0);
        continue;
      }
      std::string out_file;
      if (!batch_path.empty()) {
        if (!out_dir.empty()) out_file = out_dir + "/" + job.name + ".json";
      } else {
        out_file = out_path;
      }
      if (job.teacher_force) run_tf(m, job, out_file, top_k, quiet, model, have_tok ? &tok : nullptr);
      else run_job(m, job, max_new, top_k, out_file, quiet, model, have_tok ? &tok : nullptr);
    }
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
