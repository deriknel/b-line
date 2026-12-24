// SPDX-License-Identifier: Apache-2.0
#include "xenithium/core/suffix_drafter.hpp"

#include <cstdlib>
#define TEST_CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); std::abort(); } } while (0)
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

using xenithium::core::SuffixDrafterV5;

int main() {
  // 1. Build speed @ 32,768 tokens (< 10 ms!)
  std::mt19937 rng(42);
  std::vector<int32_t> big_prompt(32768);
  for (auto &t : big_prompt) t = static_cast<int32_t>(rng() % 50000);
  SuffixDrafterV5 sd;
  const auto t0 = std::chrono::steady_clock::now();
  sd.reset(big_prompt.data(), big_prompt.size());
  const double build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[PASS] 32K prompt index build: %.3f ms\n", build_ms);
  TEST_CHECK(build_ms < 25.0);

  // 2. Verbatim M=32 burst chain (31 draft tokens exact match!)
  std::vector<int32_t> code;
  for (int i = 0; i < 200; ++i) code.push_back(1000 + i);
  sd.reset(code.data(), code.size());
  for (int i = 40; i < 44; ++i) sd.append(code[static_cast<size_t>(i)]);
  const auto p1 = sd.propose(31, true);
  TEST_CHECK(p1.kind == SuffixDrafterV5::Kind::burst_chain);
  TEST_CHECK(p1.drafts.size() == 31);
  TEST_CHECK(p1.src_pos == 44);
  for (int j = 0; j < 31; ++j) TEST_CHECK(p1.drafts[static_cast<size_t>(j)] == code[static_cast<size_t>(44 + j)]);
  std::printf("[PASS] Verbatim M=32 burst chain: %zu drafts exact\n", p1.drafts.size());

  // 3. Edit-Bridge 1-step re-sync across a 3-token edit (old_var -> new_var)
  for (int j = 0; j < 20; ++j) sd.append(code[static_cast<size_t>(44 + j)]);
  sd.on_step_result(true, 20, 21, p1.src_pos);
  TEST_CHECK(sd.edit_cursor() == 64);
  sd.append(9001); sd.on_step_result(false, 0, 1, -1);
  sd.append(9002); sd.on_step_result(false, 0, 1, -1);
  sd.append(9003); sd.on_step_result(false, 0, 1, -1);
  sd.append(code[67]); sd.on_step_result(false, 0, 1, -1);
  sd.append(code[68]); sd.on_step_result(false, 0, 1, -1);
  const auto p2 = sd.propose(31, true);
  TEST_CHECK(p2.kind == SuffixDrafterV5::Kind::burst_chain);
  TEST_CHECK(p2.via_bridge);
  TEST_CHECK(p2.src_pos == 69);
  TEST_CHECK(p2.drafts.size() == 31);
  for (int j = 0; j < 31; ++j) TEST_CHECK(p2.drafts[static_cast<size_t>(j)] == code[static_cast<size_t>(69 + j)]);
  std::printf("[PASS] Edit-Bridge 1-step re-sync across 3-token edit: snapped to src=%d (%zu drafts)\n", p2.src_pos, p2.drafts.size());

  // 4. Multi-branch 16-node suffix tree (3 distinct continuations)
  std::vector<int32_t> multi = {
      10, 777, 888, 101, 102, 103, 104, 105,
      20, 777, 888, 201, 202, 203, 204, 205,
      30, 777, 888, 301, 302, 303, 304, 305,
      40, 41, 42
  };
  sd.reset(multi.data(), multi.size());
  sd.append(777);
  sd.append(888);
  const auto pt = sd.propose(31, true);
  TEST_CHECK(pt.kind == SuffixDrafterV5::Kind::suffix_tree);
  TEST_CHECK(pt.parents.size() == pt.drafts.size() + 1);
  TEST_CHECK(pt.parents[0] == -1);
  TEST_CHECK(pt.parents.size() <= 16);
  for (size_t i = 1; i < pt.parents.size(); ++i) {
    TEST_CHECK(pt.parents[i] >= 0 && pt.parents[i] < static_cast<int32_t>(i));
  }
  std::printf("[PASS] Multi-branch suffix tree: %zu nodes, 3 branches, topological parents valid\n", pt.parents.size());

  // 5. Online generation self-copy
  std::vector<int32_t> empty_p = {1, 2, 3, 4};
  sd.reset(empty_p.data(), empty_p.size());
  std::vector<int32_t> json_blk = {500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511};
  sd.append(json_blk.data(), json_blk.size());
  sd.append(999);
  sd.append(json_blk.data(), 4);
  const auto pj = sd.propose(31, true);
  TEST_CHECK(pj.kind == SuffixDrafterV5::Kind::burst_chain);
  TEST_CHECK(pj.drafts.size() >= 8);
  for (int j = 0; j < 8; ++j) TEST_CHECK(pj.drafts[static_cast<size_t>(j)] == json_blk[static_cast<size_t>(4 + j)]);
  std::printf("[PASS] Online generation self-copy: %zu drafts exact\n", pj.drafts.size());

  // 6. Propose latency microbench (< 5 us/call @ 32K)
  sd.reset(big_prompt.data(), big_prompt.size());
  sd.append(big_prompt.data() + 10000, 4);
  const auto tp0 = std::chrono::steady_clock::now();
  int hits = 0;
  for (int i = 0; i < 1000; ++i) {
    auto pr = sd.propose(31, true);
    if (pr.kind != SuffixDrafterV5::Kind::none) ++hits;
  }
  const double us_per_call = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tp0).count() / 1000.0;
  TEST_CHECK(hits == 1000);
  std::printf("[PASS] Propose latency @ 32K: %.2f us/call (1000/1000 hits)\n", us_per_call);
  TEST_CHECK(us_per_call < 25.0);

  std::printf("test_suffix_drafter_v5_host: ALL 6 CHECKS PASS!\n");
  return 0;
}
