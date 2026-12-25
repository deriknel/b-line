// Xenithium · the serving backend registry: one line per runtime (serve/backend.hpp).
#include <algorithm>
#include <stdexcept>
#include <string>

#include "xenithium/arch/ds41/serve.hpp"
#include "xenithium/arch/muse/serve.hpp"
#include "xenithium/arch/inkling2/serve.hpp"
#include "xenithium/arch/nemotron_h/serve.hpp"
#include "xenithium/arch/dory2/serve.hpp"
#include "xenithium/arch/hy41/serve.hpp"
#include "xenithium/arch/ling33/serve.hpp"
#include "xenithium/arch/qwen35/serve.hpp"
#ifdef XENITHIUM_NEMOCHONK
#include "xenithium/arch/nemochonk/serve.hpp"
#endif
#include "xenithium/arch/qwen38/serve.hpp"
#include "xenithium/serve/backend.hpp"

namespace xenithium::serve {

const std::vector<BackendEntry> &backend_registry() {
  static const std::vector<BackendEntry> entries = {
      arch::qwen38::serve_entry(),
#ifdef XENITHIUM_NEMOCHONK
      arch::nemochonk::serve_entry(),
#endif
      arch::qwen35::serve_entry(),  // also the llama and flint archs
      arch::muse::serve_entry(),
      arch::inkling2::serve_entry(),
      arch::nemotron_h::serve_entry(),
      arch::dory2::serve_entry(),
      arch::hy41::serve_entry(),
      arch::ling33::serve_entry(),
      arch::ds41::serve_entry(),    // c360: deepseek41, a skeleton: --plan and the option checks work, open() lists what is missing
  };
  return entries;
}

namespace {

// --lora on an arch whose runtime has no adapter path: refused here, once, for every runtime.
void check_lora(const BackendEntry &e, const Options &opt, std::string_view arch_id) {
  if (opt.lora.empty() || std::find(e.lora_archs.begin(), e.lora_archs.end(), arch_id) != e.lora_archs.end()) return;
  std::string have;
  for (const auto &entry : backend_registry())
    for (const auto a : entry.lora_archs) have += (have.empty() ? "" : ", ") + std::string(a);
  throw OptionError("--lora: arch " + std::string(arch_id) + " has no LoRA adapter path (archs that do: " + (have.empty() ? "none" : have) + ")");
}

}  // namespace

std::unique_ptr<Backend> open_backend(const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id) {
  for (const auto &e : backend_registry())
    for (const auto a : e.archs)
      if (a == arch_id) {
        if (opt.kv == "fp16" && arch_id != "nemochonk") throw OptionError("--kv fp16 requires NemoChonk Preview");
        if (opt.kv == "int4" && arch_id != "muse" && arch_id != "nemochonk" && arch_id != "inkling2" && arch_id != "nemotron_h" && arch_id != "dory2" && arch_id != "hy41" && arch_id != "ling33") throw OptionError("--kv int4 is currently supported on Muse, NemoChonk, Inkling2, NemotronH, Dory2, Hy4.1, and Ling3.3 only");
        check_lora(e, opt, arch_id);
        return e.open(opt, cfg, arch_id);
      }
  throw OptionError("no serving adapter for arch " + std::string(arch_id));
}

std::string plan_backend(const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id) {
  for (const auto &e : backend_registry())
    for (const auto a : e.archs)
      if (a == arch_id) {
        if (opt.kv == "fp16" && arch_id != "nemochonk") throw OptionError("--kv fp16 requires NemoChonk Preview");
        if (opt.kv == "int4" && arch_id != "muse" && arch_id != "nemochonk" && arch_id != "inkling2" && arch_id != "nemotron_h" && arch_id != "dory2" && arch_id != "hy41" && arch_id != "ling33") throw OptionError("--kv int4 is currently supported on Muse, NemoChonk, Inkling2, NemotronH, Dory2, Hy4.1, and Ling3.3 only");
        if (!e.plan) throw OptionError("--plan: the " + std::string(e.name) + " runtime has no memory plan (its weights are all in VRAM)");
        check_lora(e, opt, arch_id);
        return e.plan(opt, cfg, arch_id);
      }
  throw OptionError("no serving adapter for arch " + std::string(arch_id));
}

}  // namespace xenithium:serve
