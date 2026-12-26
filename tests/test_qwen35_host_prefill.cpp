// SPDX-License-Identifier: Apache-2.0
// Host gate for qwen35 opt-in host-staged TP2 prefill policy (include/xenithium/arch/qwen35/host_prefill.hpp).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "xenithium/arch/qwen35/host_prefill.hpp"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char *msg) {
  ++g_checks;
  if (!ok) {
    std::printf("[FAIL] %s\n", msg);
    ++g_failures;
  }
}

bool throws_bad(const char *val) {
  try {
    (void)xenithium::arch::qwen35::parse_host_prefill_split(val);
    return false;
  } catch (const std::invalid_argument &) {
    return true;
  }
}

struct FakeSplitHost {
  static constexpr int kSlots = 2;
  float *part[kSlots][2]{};
  void *share[kSlots]{};
  size_t share_bytes = 0;
};

struct FakeCard {
  std::unique_ptr<FakeSplitHost> pf_host;
  std::vector<void *> mem;
  struct {
    int rows_max = 16;
    int card = -1;
    unsigned spin_backoff = 0;
    uint32_t *flags = nullptr;
    FakeSplitHost *host = nullptr;
  } pf_split;
  bool has_inbox = true;
  ~FakeCard() {
    for (void *p : mem) std::free(p);
  }
};

void simulate_wire(int C, bool host_staged, const char *mode) {
  bool prefill_bcs = true;
  std::unique_ptr<FakeCard> cards[2] = {std::make_unique<FakeCard>(), std::make_unique<FakeCard>()};
  if (C == 2 && host_staged) {
    prefill_bcs = false;
    if (xenithium::arch::qwen35::parse_host_prefill_split(mode) && cards[0]->has_inbox) {
      auto &owner = *cards[0];
      auto host_zeroed = [&](size_t bytes) {
        bytes = std::max<size_t>(4096, bytes);
        void *p = std::malloc(bytes);
        check(p != nullptr, "malloc succeeded");
        owner.mem.push_back(p);
        std::memset(p, 0, bytes);
        return p;
      };
      constexpr int H = 256;
      const size_t part_bytes = ((owner.pf_split.rows_max + 1) / 2) * static_cast<size_t>(H) * sizeof(float);
      owner.pf_host = std::make_unique<FakeSplitHost>();
      auto &sh = *owner.pf_host;
      sh.share_bytes = static_cast<size_t>(owner.pf_split.rows_max) * H * 2 + 512;
      for (int s = 0; s < FakeSplitHost::kSlots; ++s) {
        for (int c = 0; c < 2; ++c) sh.part[s][c] = static_cast<float *>(host_zeroed(part_bytes));
        sh.share[s] = host_zeroed(sh.share_bytes);
      }
      auto *flags = static_cast<uint32_t *>(host_zeroed(512));
      for (int c = 0; c < 2; ++c) {
        cards[c]->pf_split.card = c;
        cards[c]->pf_split.flags = flags;
        cards[c]->pf_split.host = &sh;
        cards[c]->pf_split.spin_backoff = 1024;
      }
    }
  }
  const bool expect_host = (C == 2 && host_staged);
  const bool expect_split = expect_host && xenithium::arch::qwen35::parse_host_prefill_split(mode);
  check(prefill_bcs == !expect_host, "peer BCS disabled exactly on host-staged TP2");
  check((cards[0]->pf_host != nullptr) == expect_split, "card 0 owns SplitHost only when split selected");
  check((cards[1]->pf_split.host != nullptr) == expect_split, "card 1 references SplitHost only when split selected");
  if (expect_split) {
    check(cards[0]->pf_split.host == cards[1]->pf_split.host, "both cards share one SplitHost");
    check(cards[0]->pf_split.flags == cards[1]->pf_split.flags, "both cards share one flag block");
    check(cards[0]->pf_split.card == 0 && cards[1]->pf_split.card == 1, "card indices set");
    check(cards[0]->pf_split.flags[127] == 0, "flags zero-initialized");
  } else {
    check(cards[0]->mem.empty(), "no host staging buffers allocated when unused");
  }
}

}  // namespace

int main() {
  check(!xenithium::arch::qwen35::parse_host_prefill_split(nullptr), "nullptr -> mailbox");
  check(!xenithium::arch::qwen35::parse_host_prefill_split(""), "empty -> mailbox");
  check(!xenithium::arch::qwen35::parse_host_prefill_split("mailbox"), "mailbox -> false");
  check(xenithium::arch::qwen35::parse_host_prefill_split("split"), "split -> true");
  for (const char *bad : {"SPLIT", "auto", "1", "host", "peer"}) {
    check(throws_bad(bad), "invalid value rejected");
  }
  simulate_wire(1, false, "split");
  simulate_wire(2, false, "split");
  simulate_wire(2, true, nullptr);
  simulate_wire(2, true, "mailbox");
  simulate_wire(2, true, "split");
  std::printf("qwen35-host-prefill: %d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
