#include <filesystem>
// xenithium-server: the OpenAI-compatible HTTP server over the serving engine.
// xenithium-server --model DIR [options] (options: tools/server/options.cpp, docs/server-env.md; --help)
// xenithium-server --stub --model DIR... GPU-less: a scripted engine behind the real server
// Arch-agnostic: the checkpoint's config.json picks the arch (model:open_arch), the arch picks its chat format
// (text:open_chat_format) and its serving backend (serve:open_backend: loads the model, owns it, warms it up). The
// model dir supplies the weights, tokenizer.json, the chat template and generation_config.json (sampling defaults and
// EOS ids).
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include <execinfo.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "options.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/core/hybrid_engine.hpp"
#include "xenithium/core/stub_engine.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/graph_policy.hpp"
#include "xenithium/serve/backend.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/host_mem.hpp"
#include "xenithium/util/page_cache.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/tls.hpp"
#include "xenithium/util/wsl.hpp"

namespace core = xenithium::core;
namespace serve = xenithium::serve;
namespace text = xenithium::text;
namespace json = xenithium::json;

extern char **environ;

namespace xenithium {
const char *build_rev();  // `git describe --always --dirty` at build time (cmake/BuildRev.cmake)
}  // namespace xenithium

namespace {

xenithium::server::Server *g_server = nullptr;

// The oneAPI compiler this server was built with ("2025.3.0" from __INTEL_LLVM_COMPILER = 20250300), else the
// compiler's own version string.
std::string oneapi_version() {
#ifdef __INTEL_LLVM_COMPILER
  char v[32];
  std::snprintf(v, sizeof v, "%d.%d.%d", __INTEL_LLVM_COMPILER / 10000, __INTEL_LLVM_COMPILER / 100 % 100, __INTEL_LLVM_COMPILER % 100);
  return v;
#else
  return std::string("not oneAPI: ") + __VERSION__;
#endif
}

// The XEN_ variables as the server was started with them, taken first thing in main: the server sets some of its own
// later (XEN_EMU_CARD), which are not part of how it was started.
std::vector<std::string> g_start_env;

void on_signal(int) {
  if (g_server) g_server->stop();
}

// A crash (segfault, abort, bus error, illegal instruction, FP trap) says so in the log with a backtrace before the
// process dies, instead of only an exit status in the launcher. Async-signal-safe calls only (write, backtrace*), then
// the default action re-raised (core dump / status 128 + N as before). SIGKILL cannot be caught: the host-RAM watchdog
// below warns before the kernel's OOM killer sends it.
void on_fatal(int sig) {
  char msg[160];
  const char *name = sig == SIGSEGV ? "SIGSEGV (segmentation fault)" : sig == SIGABRT ? "SIGABRT (abort)" : sig == SIGBUS ? "SIGBUS (bus error)"
                     : sig == SIGILL ? "SIGILL (illegal instruction)" : sig == SIGFPE ? "SIGFPE (arithmetic trap)" : "fatal signal";
  const int n = std::snprintf(msg, sizeof msg, "\nserver: crashed on %s (signal %d, exit status %d); backtrace:\n", name, sig, 128 + sig);
  if (n > 0) (void)!write(STDERR_FILENO, msg, static_cast<size_t>(n));
  void *frames[64];
  const int depth = backtrace(frames, 64);
  backtrace_symbols_fd(frames, depth, STDERR_FILENO);
  std::signal(sig, SIG_DFL);
  std::raise(sig);
}

void install_crash_handlers() {
  void *warm[1];
  (void)backtrace(warm, 1);  // loads libgcc now: the first backtrace may allocate, not allowed inside the handler
  for (int sig : {SIGSEGV, SIGABRT, SIGBUS, SIGILL, SIGFPE}) std::signal(sig, on_fatal);
}

// Host RAM watchdog: every 5 s; when MemAvailable falls under util:host_mem_low's floor it logs this process's RSS and
// what is left, so a server the kernel later OOM-kills (SIGKILL: exit 137 and no message of its own) leaves the reason in
// its log. It warns once, not repeatedly: a recovery is logged once and the next fall below the floor warns again.
class MemWatch {
 public:
  MemWatch() : th_([this] { run(); }) {}
  ~MemWatch() {
    {
      std::lock_guard<std::mutex> g(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    th_.join();
  }

 private:
  void run() {
    bool warned = false;
    std::unique_lock<std::mutex> lk(mu_);
    while (!cv_.wait_for(lk, std::chrono::seconds(5), [this] { return stop_; })) {
      const xenithium::util::HostMem m = xenithium::util::host_mem();
      if (!m.ok) continue;
      const double gib = 1073741824.0, rss = static_cast<double>(xenithium::util::self_rss()) / gib;
      const double avail = static_cast<double>(m.available) / gib, total = static_cast<double>(m.total) / gib;
      if (xenithium::util::host_mem_low(m)) {
        if (!warned) {
          std::fprintf(stderr,
                       "server: WARNING host RAM low: this server holds %.1f GiB (RSS), %.1f of %.1f GiB left on the host; at 0 the kernel's OOM "
                       "killer ends the server (exit status 137, nothing more in this log)\n",
                       rss, avail, total);
          warned = true;
        }
      } else if (warned) {
        std::fprintf(stderr, "server: host RAM back to %.1f of %.1f GiB free (this server holds %.1f GiB)\n", avail, total, rss);
        warned = false;
      }
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::thread th_;
};

// EOS ids: text::resolve_eos_ids (generation_config.json, else tokenizer_config.json eos_token, else the tokenizer's end tokens). c792: an empty set means every reply runs to max_tokens.
std::vector<int32_t> eos_ids(const std::string &dir, const text::Tokenizer &tok) {
  std::string src;
  auto out = text::resolve_eos_ids(dir, tok, &src);
  if (out.empty() && std::filesystem::exists(std::filesystem::path(dir) / "trunk.safetensors") &&
      std::filesystem::exists(std::filesystem::path(dir) / "tekken.json")) {
    out = {2};
    src = "nemochonk pack default </s>";
  }
  if (out.empty())
    std::fprintf(stderr, "server: WARNING no end-of-reply token id found in %s (generation_config.json eos_token_id, tokenizer_config.json eos_token): replies will run to max_tokens\n", dir.c_str());
  else
    std::fprintf(stderr, "server: end-of-reply token ids (%s):", src.c_str());
  for (int32_t t : out) std::fprintf(stderr, " %d", t);
  if (!out.empty()) std::fprintf(stderr, "\n");
  return out;
}

core::BatchConfig batch_config(const serve::Options &o, const core::ModelInfo &info, const std::vector<int32_t> &eos, const core::AdmissionConfig &adm,
                               double arch_part_ms, const text::Tokenizer &tok) {
  core::BatchConfig bc;
  bc.model = info;
  bc.eos_ids = eos;
  bc.admission = adm;
  bc.log_interval_s = o.log_interval_s;
  bc.prefill_stall_ms = o.prefill_stall_ms;
  bc.prefill_part_ms = o.prefill_part_ms >= 0 ? o.prefill_part_ms : arch_part_ms;
  bc.pf_burst_min = o.pf_burst_min;
  bc.pf_burst_ms = o.pf_burst_ms;
  bc.pf_group_ms = o.pf_group_ms;
  bc.prefill_merge = o.prefill_merge;  // (a model whose calls take one sequence runs as with 1)
  bc.sample_threads = std::max(1, o.sample_threads);
  bc.prefix_cache = o.prefix_cache != 0;  // (a model without snapshots runs without it)
  bc.prefix_mark_min = o.prefix_mark_min;
  bc.prefix_live = o.prefix_live != 0;
  bc.prefix_mark_last = o.pc_mark_last != 0;  // the snapshot store's policy (on by default; 0 / 0 = the plain LRU store)
  bc.prefix_slot_reserve = o.pc_slot_reserve != 0;
  bc.prefix_fork_unshared = xenithium::util::env_flag("XEN_PC_FORK_UNSHARED");  // a switch the server reads (unset = off)
  // Tier-2 spill (model/kv_spill.hpp): off with no directory named, and inert unless the model opened its store (the
  // backend does that from the same option; a model without one runs exactly as before).
  bc.kv_spill_dir = o.kv_spill_dir;
  bc.kv_spill_gib = o.kv_spill_gib;
  bc.kv_spill_records = o.kv_spill_records;
  bc.kv_spill_min_tokens = o.kv_spill_min_tokens;
  bc.lend_park_s = o.kv_lend_park_s;  // KV lending vs the prefix cache (qwen38; other archs report no lent pages)
  bc.lend_pressure = o.kv_lend_pressure;
  bc.lend_grace_s = o.kv_lend_grace_s;
  bc.adaptive_depth = o.adaptive_depth != 0;
  bc.unequal_segments = o.unequal_segments != 0;
  bc.lookup = o.lookup;
  bc.copy_lookup = o.copy_lookup != 0;
  bc.burst_edit = o.burst_edit != 0;
  bc.conf_rows = o.conf_rows != 0;
  bc.conf_logit_bins = bc.conf_rows && xenithium::util::env_flag("XEN_CONF_LOGIT_BINS");  // env only, off by default
  if (bc.conf_logit_bins) std::fprintf(stderr, "server: rows by the drafts' confidence: draft probabilities in 16 logit bins (XEN_CONF_LOGIT_BINS)\n");
  bc.verify_fetch = xenithium::util::env_flag("XEN_VERIFY_FETCH");  // env only, off by default
  bc.step_timers = xenithium::util::env_flag("XEN_STEP_TIMERS");
  core::pf_coalesce_parse([](const char *n) { return std::getenv(n); }, bc.pf_coalesce_ms, bc.pf_coalesce_min);
  // The thinking budget (--thinking-budget / XEN_THINKING_BUDGET): the closing string is encoded once here, with the
  // checkpoint's own tokenizer, so the engine injects tokens the model was trained on. Without either the closing
  // string's tokens or the block's own end token there is nothing to inject, and the engine leaves every request alone.
  bc.thinking_budget = o.thinking_budget;
  if (o.thinking_budget > 0) {
    bc.thinking_close = tok.encode(o.thinking_end_str);
    bc.thinking_end = tok.token_id("</think>");
    if (bc.thinking_end < 0) bc.thinking_end = tok.token_id("</think:opensource>");  // Hy4.1
  }
  return bc;
}

}  // namespace

int server_main(int argc, char **argv) {
  serve::Options o;
  if (const int rc = xenithium::server_cli::parse(argc, argv, o); rc >= 0) return rc;
  // --emu-card reaches the device layer and the kernels (one in a shared library) through the environment, before any
  // device is opened or plan computed (rt/card.hpp); the flag wins over an inherited XEN_EMU_CARD
  setenv("XEN_EMU_CARD", o.emu_card.c_str(), 1);
  setenv("XEN_LAUNCH_PROFILE", o.launch_profile.c_str(), 1);  // the same way (rt/launch_profile.hpp)
  // WSL2 mode (docs/wsl.md): decided here, before any device is opened, and handed to the device layer (l0::vram_state's
  // memory estimate) as XEN_WSL=1 / 0, so the whole process follows one answer
  const xenithium::util::WslProbe wsl_probe = xenithium::util::wsl_probe();
  const bool wsl = xenithium::util::wsl_mode_of(o.wsl);
  setenv("XEN_WSL", wsl ? "1" : "0", 1);
  const bool gpu_vision = (o.vision != 0 && o.vision_cpu == 0);
  const auto vis_ur = xenithium::rt::graph_policy::resolve_vision_ur(
      gpu_vision, std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2"), o.graphs_explicit, o.graphs);
  if (vis_ur.set_ur_l0_v1) {
    // oneAPI 2026.2 UR Level Zero v2 + NEO 26.44 + oneDNN v3.13.2 segfaults in libze_intel_gpu.so.1
    // on back-to-back GPU matmul calls; default to Level Zero v1 when GPU vision is active (non-empty user env wins).
    setenv("SYCL_UR_USE_LEVEL_ZERO_V2", "0", 1);
  }
  if (vis_ur.disable_graphs) {
    o.graphs = false;
    setenv("XEN_MUSE_GRAPHS", "0", 1);
    setenv("XEN_INKLING2_GRAPHS", "0", 1);
    setenv("XEN_CASCADE3_GRAPHS", "0", 1);
    setenv("XEN_HY41_GRAPHS", "0", 1);
    setenv("XEN_DRAFT_GRAPHS", "0", 1);
    std::fprintf(stderr,
                 "server: GPU vision uses UR Level Zero v1 (SYCL_UR_USE_LEVEL_ZERO_V2=0); "
                 "auto-disabling SYCL step/draft graphs to prevent the ~255-request L0 v1 graph-event SIGABRT "
                 "(override with --graphs 1, or keep full graphs + 0-VRAM vision via --vision-cpu 1)\n");
  }
  const int wsl_keepalive_s = o.wsl_keepalive_s >= 0 ? o.wsl_keepalive_s : wsl ? xenithium::util::kWslKeepaliveS : 0;
  if (wsl)
    std::fprintf(stderr, "server: WSL2 mode %s (%s): free VRAM is estimated from the card's total less a %.2f GiB margin "
                         "(XEN_WSL_VRAM_MARGIN_GIB); idle keep-alive %s (docs/wsl.md)\n",
                 xenithium::util::wsl_setting_of(o.wsl) == xenithium::util::WslSetting::automatic ? "detected" : "on (--wsl / XEN_WSL)", wsl_probe.why.c_str(), xenithium::util::wsl_margin_gib(),
                 wsl_keepalive_s > 0 ? ("every " + std::to_string(wsl_keepalive_s) + " s idle").c_str() : "off (--wsl-keepalive-s 0)");
  else if (wsl_probe.wsl)
    std::fprintf(stderr, "server: WSL2 signals found (%s) but WSL2 mode is off (--wsl off / XEN_WSL=0)\n", wsl_probe.why.c_str());
  // XEN_VRAM_CAP_GIB (small-card tests, docs/SMALLCARD.md): refuse a value the budgets would silently ignore
  if (!xenithium::util::vram_cap_valid(xenithium::util::vram_cap_text())) {
    std::fprintf(stderr, "XEN_VRAM_CAP_GIB takes off or a number of GiB from 4 to 1024 (for example 11.8 for a 12 GB card)\n");
    return 2;
  }
  core::AdmissionConfig adm;
  if (!core::parse_queue_policy(o.queue_policy, adm.policy)) {
    std::fprintf(stderr, "--queue-policy takes fifo or sjf\n");
    return 2;
  }
  try {  // validate env-only coalescing knobs before opening devices / loading weights
    double cms = 0;
    int cmin = 4;
    core::pf_coalesce_parse([](const char *n) { return std::getenv(n); }, cms, cmin);
  } catch (const std::invalid_argument &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
  }
  adm.aging_s = o.queue_aging_s;
  adm.timeout_s = o.queue_timeout_s;
  if (o.plan) {  // the load's memory plan only: no tokenizer, no device, no model load
    try {
      const auto pcfg = xenithium::model::ModelConfig::load(o.model_dir);
      std::printf("%s\n", serve::plan_backend(o, pcfg, xenithium::model::open_arch(pcfg)->id()).c_str());
      return 0;
    } catch (const serve::OptionError &e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 2;
    }
  }

  text::Tokenizer tok;
  std::string err;
  if (!tok.load(o.model_dir, err)) {
    std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
    return 1;
  }
  const auto mcfg = xenithium::model::ModelConfig::load(o.model_dir);
  const auto arch = xenithium::model::open_arch(mcfg);
  std::string chat_note;
  const auto chat = text::open_chat_format(arch->id(), o.model_dir, o.chat_template, &chat_note);
  if (!chat && o.chat_template != "auto" && o.chat_template != "builtin") {
    std::fprintf(stderr, "--chat-template %s: %s\n", o.chat_template.c_str(), chat_note.c_str());
    return 1;
  }
  std::fprintf(stderr, "server: chat: %s\n", chat_note.c_str());
  core::ModelInfo info;
  info.name = o.served_name;
  if (!core::load_generation_defaults(o.model_dir, info.default_sampling, err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  {  // The launch's sampling defaults over generation_config.json (the same ranges as a request's)
    auto &sp = info.default_sampling;
    auto num = [&](const std::string &v, const char *flag, double lo, double hi, bool lo_open, float &out) {
      if (v.empty()) return true;
      char *end = nullptr;
      const double d = std::strtod(v.c_str(), &end);
      if (end == v.c_str() || *end != '\0' || !(lo_open ? d > lo : d >= lo) || d > hi) {
        std::fprintf(stderr, "%s %s: a number in %s%g, %g]\n", flag, v.c_str(), lo_open ? "(" : "[", lo, hi);
        return false;
      }
      out = static_cast<float>(d);
      return true;
    };
    bool ok = num(o.temperature, "--temperature", 0, 100, false, sp.temperature) && num(o.top_p, "--top-p", 0, 1, true, sp.top_p) &&
              num(o.min_p, "--min-p", 0, 1, false, sp.min_p) && num(o.presence_penalty, "--presence-penalty", -2, 2, false, sp.presence_penalty) &&
              num(o.repetition_penalty, "--repetition-penalty", 0, 100, true, sp.repetition_penalty);
    if (ok && !o.top_k.empty()) {
      char *end = nullptr;
      const long k = std::strtol(o.top_k.c_str(), &end, 10);
      if (end == o.top_k.c_str() || *end != '\0' || k < -1) {
        std::fprintf(stderr, "--top-k %s: -1 or 0 (off) or a positive count\n", o.top_k.c_str());
        ok = false;
      } else {
        sp.top_k = k <= 0 ? 0 : static_cast<int32_t>(std::min<long>(k, 1L << 30));
      }
    }
    if (!ok) return 1;
    std::fprintf(stderr, "server: sampling defaults (a request's own values win): temperature %g, top_p %g, top_k %d, min_p %g, presence_penalty %g, repetition_penalty %g%s\n",
                 sp.temperature, sp.top_p, sp.top_k, sp.min_p, sp.presence_penalty, sp.repetition_penalty,
                 o.temperature.empty() && o.top_p.empty() && o.top_k.empty() && o.min_p.empty() && o.presence_penalty.empty() && o.repetition_penalty.empty()
                     ? " (generation_config.json)"
                     : " (launch settings over generation_config.json)");
  }
  const auto eos = eos_ids(o.model_dir, tok);

  std::unique_ptr<serve::Backend> backend;  // owns the model the engine steps (declared first: destroyed last)
  std::unique_ptr<core::Engine> engine;
  int64_t vocab = 0;
  if (o.stub) {
    core::StubConfig sc;
    info.max_model_len = static_cast<int32_t>(o.context);
    sc.model = info;
    sc.script = tok.encode("The quick brown fox jumps over the lazy dog. ");
    sc.eos_ids = eos;
    sc.step_ms = o.stub_step_ms;
    sc.tokens_per_step = o.stub_tokens_per_step;
    sc.slots = o.slots;
    sc.admission = adm;
    engine = std::make_unique<core::StubEngine>(sc);
  } else {
    try {
      backend = serve::open_backend(o, mcfg, arch->id());
    } catch (const serve::OptionError &e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 2;
    }
    if (o.release_weight_page_cache != 0) {
      xenithium::util::PageCacheReleaseOptions pco;
      if (!o.ple_dir.empty()) pco.exclude_paths.push_back(o.ple_dir);
      if (!o.engram_tables.empty()) pco.exclude_paths.push_back(o.engram_tables);
      if (!o.kv_spill_dir.empty()) pco.exclude_paths.push_back(o.kv_spill_dir);
      pco.skip_mmap_backed = true;
      pco.skip_open_fds = true;
      auto st = xenithium::util::release_model_dir_weight_page_cache(o.model_dir, pco);
      if (!o.drafter_model.empty() && o.drafter_model != o.model_dir) {
        const auto dst = xenithium::util::release_model_dir_weight_page_cache(o.drafter_model, pco);
        st.files_attempted += dst.files_attempted;
        st.files_released += dst.files_released;
        st.files_skipped_mmap += dst.files_skipped_mmap;
        st.files_skipped_open_fd += dst.files_skipped_open_fd;
        st.files_skipped_excluded += dst.files_skipped_excluded;
        st.files_skipped_other += dst.files_skipped_other;
        st.bytes_released += dst.bytes_released;
      }
      std::fprintf(stderr,
                   "server: released OS weight page cache (%zu files, %.2f GiB; skipped mmap=%zu open=%zu excl=%zu)\n",
                   st.files_released, static_cast<double>(st.bytes_released) / 1073741824.0,
                   st.files_skipped_mmap, st.files_skipped_open_fd, st.files_skipped_excluded);
    }
    vocab = backend->vocab();
    if (auto remote = backend->make_engine(info, eos)) {  // an engine that is not a StepModel (DeepSeek-V4.1: its engine process over loopback)
      engine = std::move(remote);
    } else {
      core::BatchConfig bc = batch_config(o, info, eos, adm, backend->prefill_part_ms(), tok);
      if (o.thinking_budget > 0) {
        const std::string end_note =
            bc.thinking_end >= 0 ? " (</think> = " + std::to_string(bc.thinking_end) + ")" : " (this tokenizer has no </think> token)";
        std::fprintf(stderr, "server: thinking budget %d reasoning tokens, then %zu close token(s)%s\n", o.thinking_budget,
                     bc.thinking_close.size(), end_note.c_str());
      }
      if (xenithium::server::MediaHook *mh = backend->media()) {  // Image ids -> the image token
        bc.media_token = mh->image_token();
        bc.media_token_of = [mh](int32_t id) { return mh->pad_token(id); };
      }
      auto be = std::make_unique<core::BatchEngine>(backend->step_model(), bc);
      backend->start(*be, tok, o.warmup);
      if (auto fast = backend->make_fast_engine(info, eos)) {  // c810: the step bridge decodes plain; a lone request drafts through the second engine
        core::HybridEngine::Config hc;
        hc.engine_thinking_budget = o.thinking_budget > 0;
        hc.fast_max_prompt = static_cast<size_t>(std::max<int64_t>(0, o.context));  // the context (info.max_model_len is not set yet here: window 3 logged "prompt <= 0"): the engine refuses what does not fit; XEN_DS41_FAST_MAX_PROMPT lowers it
        if (const char *e = std::getenv("XEN_DS41_FAST_MAX_PROMPT")) hc.fast_max_prompt = static_cast<size_t>(std::max(0L, std::atol(e)));
        std::fprintf(stderr, "server: hybrid engine: a lone request (prompt <= %zu tokens) drafts through the engine's /v1/generate, concurrent requests use the step bridge\n", hc.fast_max_prompt);
        engine = std::make_unique<core::HybridEngine>(std::move(be), std::move(fast), hc);
      } else {
        engine = std::move(be);
      }
    }
  }

  xenithium::server::Config scfg;
  scfg.host = o.host;
  scfg.port = o.port;
  scfg.idle_timeout_s = o.idle_timeout_s;
  scfg.sse_keepalive_ms = o.sse_keepalive_ms;
  scfg.idle_touch_ms = wsl_keepalive_s * 1000;  // WSL2: the idle 1-token request (0 = off)
  scfg.wsl = wsl;
  scfg.cors_origin = o.cors_origin;
  scfg.max_queue = o.max_queue;
  // The request body cap: -1 = no limit (a reverse proxy caps instead), the default 64 MiB otherwise.
  scfg.limits.max_body_bytes = o.max_body_bytes < 0 ? static_cast<size_t>(-1) : static_cast<size_t>(o.max_body_bytes);
  if (o.max_body_bytes < 0) std::fprintf(stderr, "server: no request body limit (--max-body-bytes -1): a reverse proxy should cap it\n");
  scfg.max_output_tokens = o.max_output_tokens;
  if (!o.api_key_file.empty()) {  // c112x: the key comes from a file, never from argv
    std::ifstream kf(o.api_key_file);
    std::string key((std::istreambuf_iterator<char>(kf)), std::istreambuf_iterator<char>());
    if (key.size() >= 3 && static_cast<unsigned char>(key[0]) == 0xEF && static_cast<unsigned char>(key[1]) == 0xBB &&
        static_cast<unsigned char>(key[2]) == 0xBF)
      key.erase(0, 3);  // strip optional UTF-8 BOM
    auto is_ws = [](char ch) { return ch == '\n' || ch == '\r' || ch == ' ' || ch == '\t'; };
    size_t lead = 0;
    while (lead < key.size() && is_ws(key[lead])) ++lead;
    key.erase(0, lead);
    while (!key.empty() && is_ws(key.back())) key.pop_back();
    if (key.empty()) {
      std::fprintf(stderr, "server: --api-key-file %s is missing or empty; refusing to start without the key\n", o.api_key_file.c_str());
      return 2;
    }
    scfg.api_key = key;
    std::fprintf(stderr, "server: API key auth on for /v1/* (key from file, %zu bytes)\n", key.size());
  }
  for (size_t a = 0; a < o.model_alias.size();) {
    size_t b = o.model_alias.find(',', a);
    if (b == std::string::npos) b = o.model_alias.size();
    if (b > a) scfg.model_aliases.push_back(o.model_alias.substr(a, b - a));
    a = b + 1;
  }
  if (!o.thinking_budget_table.empty()) {  // per-effort budgets (validated at option parsing)
    std::string terr;
    xenithium::server::parse_thinking_table(o.thinking_budget_table, scfg.thinking, terr);
    std::fprintf(stderr, "server: thinking budget table on (%zu efforts, default %d)\n", scfg.thinking.by_effort.size(), scfg.thinking.def);
  }
  {
    std::string perr;
    xenithium::server::parse_preset_default(o.preset_default, scfg.preset_default_fast, perr);  // validated at option parsing
    if (scfg.preset_default_fast) std::fprintf(stderr, "server: fast preset is the default of chat requests (half thinking budget + short voice; \"preset\": \"off\" opts out)\n");
  }
  scfg.engine_thinking_budget = o.thinking_budget;
  scfg.effort_raise = o.effort_raise == 1;
  scfg.default_thinking = o.default_thinking == "on" ? "" : o.default_thinking;
  if (scfg.default_thinking == "off") std::fprintf(stderr, "server: thinking is off unless a request asks for it (--default-thinking off)\n");
  else if (!scfg.default_thinking.empty())
    std::fprintf(stderr, "server: a request that sends no reasoning effort thinks at %s (--default-thinking)\n", scfg.default_thinking.c_str());
  if (scfg.effort_raise) std::fprintf(stderr, "server: effort raise on (Qwen4: \"high\" and an unset effort render as xhigh)\n");
  if (!o.repetition_detection.empty()) {  // c171: the default repetition stop of chat requests (validated at option parsing)
    std::string rerr;
    if (!xenithium::server::parse_repetition_spec(o.repetition_detection, scfg.repetition, rerr)) {
      std::fprintf(stderr, "server: --repetition-detection: %s\n", rerr.c_str());
      return 2;
    }
    if (scfg.repetition.on)
      std::fprintf(stderr, "server: repetition stop on for chat requests without their own (pattern %d..%d tokens x %d)\n",
                   scfg.repetition.min_pattern, scfg.repetition.max_pattern, scfg.repetition.min_count);
  }
  // q38-sec: the markup guard is the Qwen3.8 prompt path (default on there); every other arch keeps its own span encoder
  // (Qwen4: Tokenizer::encode_spans), so its prompts are tokenized exactly as before.
  scfg.markup_guard = o.markup_guard != 0 && arch->id() == "qwen38";
  if (arch->id() == "qwen38")
    std::fprintf(stderr, "server: markup guard %s\n", scfg.markup_guard ? "on (request text never becomes a control token)"
                                                                         : "OFF (--markup-guard 0 / XEN_MARKUP_GUARD=0: spans without the guard)");
  scfg.eos_ids = eos;
  scfg.vocab = vocab;  // token masks cover the logits row (structured output); 0 with the stub
  scfg.media = backend ? backend->media() : nullptr;  // Image input (--vision 1)
  if (backend) {  // What the model runs on (GET /v1/models): its cards, their count the TP width
    scfg.devices = backend->devices();
    scfg.tensor_parallel = static_cast<int>(scfg.devices.size());
  }
  scfg.build = xenithium::build_rev();  // what it runs
  scfg.oneapi = oneapi_version();
  scfg.machine = xenithium::util::this_machine();
  if (backend) scfg.drafter = backend->drafter();
  if (o.report_launch) fill_launch(scfg, std::vector<std::string>(argv + 1, argv + argc), g_start_env);  // and how it was started (opt-in: it shows local paths)
  scfg.fetch.enabled = o.media_urls != 0;  // Http(s) media URLs
  scfg.fetch.allowed_domains = xenithium::util::split_domains(o.media_domains);
  scfg.fetch.timeout_s = o.media_timeout_s;
  if (scfg.media) {
    std::string why;
    const bool https = xenithium::util::tls::available(&why);
    if (!scfg.fetch.enabled) std::fprintf(stderr, "server: media URLs: data: only (--media-urls 0)\n");
    else
      std::fprintf(stderr, "server: media URLs: data:, http://%s (timeout %.0f s, %s)\n", https ? ", https://" : "", scfg.fetch.timeout_s,
                   o.media_domains.empty() ? "any host" : ("hosts " + o.media_domains).c_str());
    if (scfg.fetch.enabled && !https) std::fprintf(stderr, "server: %s\n", why.c_str());
  }
  xenithium::server::Server server(scfg, *engine, tok, chat.get());
  if (!server.listen(err)) {
    std::fprintf(stderr, "server: %s\n", err.c_str());
    return 1;
  }
  g_server = &server;
  MemWatch mem_watch;
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  std::signal(SIGPIPE, SIG_IGN);
  engine->start(server.sink());
  std::fprintf(stderr, "server: %s on http://%s:%d (model %s, max_model_len %d)%s\n", o.stub ? "stub engine" : "serving", o.host.c_str(), server.port(),
               o.served_name.c_str(), engine->model().max_model_len, chat ? "" : "; no chat format for this arch");
  server.run();
  g_server = nullptr;  // qwen38-27b: a second SIGINT during shutdown hit the destroyed server (segfault after "stopped")
  engine->stop();
  std::fprintf(stderr, "server: stopped\n");
  return 0;
}

// An exception that escapes (a bad option found while the model loads, e.g. a --prefill-a8-keep item or --lm-head int4
// on a directory without lm_head.qweight) ends the server with its message and exit 1, without an abort's core dump. No
// unwinding: catching it in main hung in the destructors of the half-built devices and threads.
int main(int argc, char **argv) {
  for (char **e = environ; e && *e; ++e)
    if (std::string_view(*e).starts_with("XEN_")) g_start_env.emplace_back(*e);
  install_crash_handlers();
  std::set_terminate([] {
    if (const std::exception_ptr e = std::current_exception()) {
      try {
        std::rethrow_exception(e);
      } catch (const std::exception &x) {
        std::fprintf(stderr, "server: %s\n", x.what());
      } catch (...) {
        std::fprintf(stderr, "server: unknown exception\n");
      }
    }
    std::_Exit(1);
  });
  return server_main(argc, argv);
}
