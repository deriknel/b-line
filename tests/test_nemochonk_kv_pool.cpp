// SPDX-License-Identifier: Apache-2.0
// The shared KV pool against a plain model of the memory: whatever the slots reserve, trim and release, every slot reads
// back the rows it wrote, the ranges stay apart and inside the pool, and a reservation fails only when the pool is short.
#include "../src/arch/nemochonk/kv_pool.hpp"

#include <cstdio>
#include <random>

using xenithium::nemochonk::KvMove;
using xenithium::nemochonk::KvPool;

int main() {
  constexpr int64_t P = KvPool::kPage;
  int64_t moved = 0, refused = 0, bad = 0;
  for (int seed = 0; seed < 200; ++seed) {
    std::mt19937 rng(seed);
    const int slots = 1 + int(rng() % 8);
    const int64_t ctx = 32 * P, total = ctx * (1 + int64_t(rng() % slots));
    KvPool pool(slots, ctx, total);
    std::vector<uint32_t> mem(size_t(total / P), 0);  // one word a page
    std::vector<std::vector<uint32_t>> want(static_cast<size_t>(slots));
    uint32_t stamp = 0;
    for (int step = 0; step < 2000; ++step) {
      const int s = int(rng() % slots);
      auto &w = want[size_t(s)];
      const int op = int(rng() % 10);
      if (op == 0) {
        pool.trim(s, 0), w.clear();
      } else if (op == 1) {
        const int64_t n = int64_t(rng() % (w.size() + 1));
        pool.trim(s, n * P), w.resize(size_t(n));
      } else {
        const int64_t n = std::min<int64_t>(ctx, (int64_t(w.size()) + 1 + int64_t(rng() % (op == 2 ? 32 : 3))) * P - int64_t(rng() % P));
        const int64_t need = (n + P - 1) / P - pool.held(s) / P;
        std::vector<KvMove> moves;
        const bool room = need * P <= pool.free();
        if (pool.reserve(s, n, moves) != room) ++bad;
        if (!room) {
          ++refused;
          if (!moves.empty()) ++bad;
          continue;
        }
        for (const KvMove &m : moves) {
          ++moved;
          std::vector<uint32_t> t(mem.begin() + m.from / P, mem.begin() + (m.from + m.tokens) / P);
          std::copy(t.begin(), t.end(), mem.begin() + m.to / P);
        }
        while (int64_t(w.size()) * P < n) {
          w.push_back(++stamp);
          mem[size_t(pool.base(s) / P) + w.size() - 1] = stamp;
        }
      }
      for (int o = 0; o < slots; ++o) {
        if (pool.held(o) && (pool.base(o) < 0 || pool.base(o) + pool.held(o) > total || pool.base(o) % P)) ++bad;
        for (size_t i = 0; i < want[size_t(o)].size(); ++i)
          if (mem[size_t(pool.base(o) / P) + i] != want[size_t(o)][i]) ++bad;
      }
    }
  }
  std::printf("nemochonk kv pool: %lld moves, %lld refusals, %lld errors\n", (long long)moved, (long long)refused, (long long)bad);
  return bad || !moved || !refused;
}
