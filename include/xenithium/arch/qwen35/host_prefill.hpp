// SPDX-License-Identifier: Apache-2.0
// Opt-in host-staged TP2 prefill transport policy for qwen35 (see LICENSE, NOTICE).
#pragma once

#include <cstring>
#include <stdexcept>
#include <string>

namespace xenithium::arch::qwen35 {

// Parses XEN_QWEN35_HOST_PREFILL:
//   unset / empty / "mailbox" -> false (stock shared-host row mailbox)
//   "split"                   -> true  (double-buffered pinned SplitHost wire)
// Any other non-empty value throws std::invalid_argument.
inline bool parse_host_prefill_split(const char *setting) {
  if (!setting || !*setting || std::strcmp(setting, "mailbox") == 0) return false;
  if (std::strcmp(setting, "split") == 0) return true;
  throw std::invalid_argument(std::string("XEN_QWEN35_HOST_PREFILL=") + setting + ": use mailbox (default) or split");
}

}  // namespace xenithium::arch::qwen35
