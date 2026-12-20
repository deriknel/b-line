// OpenAI-compatible HTTP server over the core's Engine interface.
// One thread runs an epoll loop over the listening socket, every connection and an
// eventfd the engine signals once per step; generation requests are parsed, rendered and
// tokenized on prepare threads (Config:prepare_threads) and come back through the same eventfd. Engine events are handed over under a
// short lock and drained in the loop, so the engine thread never touches a socket
// and the server never waits on a step. Every connection that received tokens in a
// step is written once (one HTTP chunk per step), with TCP_NODELAY so a streamed
// step leaves the host as soon as it is decoded.
// Endpoints: POST /v1/completions, POST /v1/chat/completions (both with SSE streaming,
// `n` choices, logprobs/echo), GET /v1/models and /v1/models/{id}, /health and /ping (readiness:
// 503 with Retry-After: 1 until engine.ready(), e.g. while prefix-cache host buffers finish pinning,
// then 200), /version, /metrics (Prometheus, including the speculative-decoding counters), CORS preflight.
// Request surface: sampling parameters (temperature, top_p,
// top_k, min_p, seed, penalties, logit_bias, stop/stop_token_ids), max_tokens /
// max_completion_tokens, tool_choice (auto / none / required / a named function).
// Structured output (response_format json_object / json_schema, guided_json /
// guided_choice, structured_outputs json / choice) is enforced token by token
// (text/json_constraint.hpp); guided_regex / guided_grammar answer 400. No API key: `Authorization` is accepted and ignored. A client that
// disconnects mid-generation cancels its request in the engine immediately.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "xenithium/core/engine.hpp"
#include "xenithium/util/machine.hpp"
#include "xenithium/util/secrets.hpp"
#include "xenithium/server/http.hpp"
#include "xenithium/server/chat_request.hpp"
#include "xenithium/server/repetition.hpp"
#include "xenithium/server/thinking_budget.hpp"
#include "xenithium/server/fast_preset.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/fetch.hpp"
#include "xenithium/util/image.hpp"

namespace xenithium::server {

// Image input. The model side of an image content part (data: URLs only): the server decodes the image
// (util:decode_image) on a prepare thread and hands it here; the model registers it and answers with the token ids
// that name it in the prompt. The chat template prints one placeholder token (image_token) per image; the server
// replaces the k-th one with the k-th image's ids. The lease keeps the image's rows while the request lives.
class MediaHook {
 public:
  virtual ~MediaHook() = default;
  struct Tokens {
    std::shared_ptr<void> lease;
    int64_t base = 0;  // ids base.. base + count - 1
    int count = 0;
  };
  // false + err: status 400 (an image the model cannot take) or 503 (no room now: retry). owner names the calling
  // request so the vision store can avoid waiting on rows the request holds for its own earlier images.
  virtual bool add_image(const util::Image &img, Tokens &out, int &status, std::string &err, uint64_t owner = 0) = 0;
  virtual int32_t image_token() const = 0;
  virtual int64_t max_pixels() const = 0;  // the cap a larger image is scaled down to
  // An image in a format the native decoders do not read (WebP, GIF, BMP, ...): the server tries the hook after
  // util:decode_image refuses the bytes; a hook with ffmpeg decodes it there. The default answers false and the
  // caller keeps the native decoder's message.
  virtual bool decode_image_aux(const std::string &bytes, util::Image &out, std::string &err) {
    (void)bytes, (void)out, (void)err;
    return false;
  }
  // Video input. A video file's bytes -> one Tokens per temporal patch (two frames) and the text shown before
  // each ("<1.5 seconds>"); the template prints one video placeholder token (video_token) per video, which the server
  // replaces by, per frame, the timestamp's tokens, <|vision_start|>, the frame's ids, <|vision_end|>.
  // false + err as add_image; a hook without video support answers 400 with its reason.
  virtual bool add_video(const std::string &bytes, std::vector<Tokens> &frames, std::vector<std::string> &stamps, int &status,
                         std::string &err, uint64_t owner = 0) {
    (void)bytes, (void)frames, (void)stamps, (void)owner;
    status = 400;
    err = "video input is not supported by this server";
    return false;
  }
  // Whether video_url parts are taken (ffmpeg resolved at startup, video enabled). GET /v1/models declares video
  // from this: a hook without video answers false, and its entry declares text and image only.
  virtual bool video_on(std::string &why) const {
    why = "video input is not supported by this server";
    return false;
  }
  virtual int32_t video_token() const { return -1; }
  virtual int32_t vision_start() const { return -1; }
  virtual int32_t vision_end() const { return -1; }
  // true: the template prints the image placeholder bare, and the server puts vision_start / vision_end around the
  // image's ids (Muse-Glimmer; Qwen's templates print the two themselves).
  virtual bool image_wrap() const { return false; }
  // The pad token shown at a virtual id (image or video): prompt logprobs, penalties.
  virtual int32_t pad_token(int64_t id) const { (void)id; return image_token(); }
};

// A card the model runs on, as GET /v1/models reports it (benchmarks record what they measured on).
struct Device {
  std::string name;  // the driver's name, e.g. "Intel(R) Arc(TM) Pro B65 Graphics"
  uint64_t memory_bytes = 0;  // device-local memory as the driver reports it (a 32 GB B65: 30.3 GiB)
  int memory_gb = 0;  // the nominal size, the card table's (util:nominal_vram_gb); 0 = not known
  std::string pci = {};  // PCI address "0000:01:00.0"; empty when the driver reports none
  std::string driver = {};  // the GPU driver's version, "1.17.39395+16" (rt:Loader:driver_version_text); empty = not known
};

struct Config {
  std::string host = "0.0.0.0";  // every interface: reachable from the LAN
  int port = 8000;  // 0 = pick a free port (tests)
  int backlog = 1024;
  http::Limits limits;
  size_t max_output_buffer = 64ull * 1024 * 1024;  // per connection; a slower reader is dropped
  int idle_timeout_s = 300;  // close a connection with no traffic and no request; 0 = never
  // A streaming response silent this long (a long prefill, a queue wait) gets an SSE comment line
  // (": keep-alive") so a client with a read timeout keeps waiting; 0 = never.
  int sse_keepalive_ms = 5000;
  // WSL2 idle keep-alive (util/wsl.hpp, docs/wsl.md): after this many ms with no request running, waiting or being
  // prepared, the server submits a request of its own to the engine (a fixed short prompt, greedy, 1 token, never seen
  // by a client) and compares its answer with the first one; a different answer is logged as a loud warning (the card's
  // memory came back wrong after Windows paged it out) and counted in /metrics. 0 = off (the default; the server's
  // main sets --wsl-keepalive-s x 1000, 30 s in WSL2 mode).
  int idle_touch_ms = 0;
  bool wsl = false;  // WSL2 mode is on (the warnings name it and docs/wsl.md)
  std::string cors_origin = "*";  // Access-Control-Allow-Origin; empty = no CORS headers
  // non-empty = every /v1/* route needs "Authorization: Bearer <api_key>" (401 otherwise); /health, /ping, /version and
  // /metrics stay open, as in vLLM. Empty = no auth (the old behaviour).
  std::string api_key;
  // model names a request may send besides the served name (exact match; /v1/models still lists the served name only).
  std::vector<std::string> model_aliases;
  // per-effort thinking budgets (on = the table decides every chat request's budget; see thinking_budget.hpp).
  ThinkingTable thinking;
  // XEN_PRESET_DEFAULT=fast / --preset-default fast: chat requests get the "fast" preset (fast_preset.hpp) unless they
  // send "preset": "off". Default off: only a request that sends "preset": "fast" gets it.
  bool preset_default_fast = false;
  // the engine-wide --thinking-budget (what a request with no budget of its own gets: engine value -2); the fast preset halves it
  int engine_thinking_budget = 0;
  // Qwen4: "high" and an unset reasoning effort render as xhigh (text::ChatOptions::effort_raise).
  // --effort-raise 1 / XEN_EFFORT_RAISE=1.
  bool effort_raise = false;
  // --default-thinking / XEN_DEFAULT_THINKING: what a chat request that does not ask gets. "" / on = the template's own
  // default (Qwen4: thinking on, effort high); off = a request that sends neither enable_thinking nor a reasoning
  // effort gets thinking off (as if it sent enable_thinking: false); low / high / xhigh = a request that sends no
  // reasoning effort is rendered with that effort, and the thinking-budget table keys on it. A request's own field wins.
  std::string default_thinking;
  // the default n-gram repetition stop of chat requests (off = none; a request's own repetition_detection wins; see
  // repetition.hpp). Production vLLM's B70_DEFAULT_REPETITION_DETECTION.
  RepetitionSpec repetition;
  // the q38 markup guard (text::ChatOptions::spans + guard + Tokenizer::encode_guarded), the Qwen3.8 prompt path: added-token
  // text inside request data is ordinary text; prompts whose data holds none get the same ids as without it. Off (the
  // default) = the format's flat or span encoding. A format that is span-native (Qwen4: ChatFormat::native_spans) always
  // keeps its own span encoder, whatever this says; tools/server/main.cpp sets it only for arch qwen38 (--markup-guard 0 /
  // XEN_MARKUP_GUARD=0 turn it off there).
  bool markup_guard = true;
  // Requests allowed to wait for a slot (beyond the ones running); one more gets 429 with
  // Retry-After instead of queueing. 0 = unlimited. Needs an engine that reports its slots.
  int max_queue = 0;
  // Maximum generated tokens per API request, including reasoning. 0 = disabled.
  int max_output_tokens = 0;
  // Structured output: the logits row length the token masks cover (0 = the tokenizer's
  // ids) and the ids that may end a constrained document.
  int64_t vocab = 0;
  std::vector<int32_t> eos_ids;
  // Threads that parse, render and tokenize generation requests, so a long prompt or a
  // first grammar compile does not stall the loop's streams. 0 = on the loop thread.
  int prepare_threads = 2;
  // Image input (nullptr = text only: image parts answer 400).
  MediaHook* media = nullptr;
  // How media URLs are loaded (data: always; http(s) fetched unless fetch.enabled is false).
  util::FetchOptions fetch;
  // The cards the model runs on, in rank order, and its tensor-parallel width (GET /v1/models; empty / 0 = not
  // reported, as with the stub engine).
  std::vector<Device> devices;
  int tensor_parallel = 0;
  // What it runs (GET /v1/models; empty = not reported): the build's `git describe`, the oneAPI compiler it was built
  // with ("2025.3.0") and the drafter ("none", "mtp", "dflash2", "dspine", "+mtp" when both draft: serve::Backend:drafter).
  std::string build, oneapi, drafter;
  // The machine it runs on (OS, kernel, CPU, host memory; util:this_machine); an empty kernel = not reported.
  util::Machine machine;
  // How it was started, only with --report-launch (it shows local paths): the command line's arguments after the
  // program and the XEN_ variables it saw, so a benchmark can show the launch and anyone can start the same. Values of
  // secrets are hidden before they get here (fill_launch below). Empty = not reported.
  std::vector<std::string> launch_args;
  std::vector<std::pair<std::string, std::string>> launch_env;
};

// What --report-launch hides: util/secrets.hpp (shared with xenithium-bench, which hides the same in a run's notes).
using util::hide_url_credentials;
using util::secret_name;
using util::secret_value;

// How the server was started, as GET /v1/models shows it with --report-launch: `args` (the arguments after the program)
// with the value of a secret-named flag (--x-token V, --x-token=V) or a secret-looking value hidden, every URL's
// password hidden; `env` ("NAME=VALUE", the XEN_ ones kept, sorted) the same way.
void fill_launch(Config &cfg, const std::vector<std::string> &args, const std::vector<std::string> &env);

class Server {
 public:
  // chat: the model's chat format; nullptr = /v1/chat/completions answers 400.
  Server(Config cfg, core::Engine& engine, const text::Tokenizer& tok, const text::ChatFormat* chat);
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  bool listen(std::string& err);
  int port() const;
  core::EventSink* sink();  // pass to Engine:start
  void run();  // serves until stop
  void stop();  // any thread; async-signal-safe
  size_t live_generations() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium:server
