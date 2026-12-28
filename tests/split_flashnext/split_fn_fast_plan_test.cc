// The read plan of the fast Flash-Next load: every task is served once, inside one read, and every read is whole tensors.
#include <cassert>
#include <cstdio>
#include <random>
#include <set>

#include "../../engine/model/flashnext/fast_plan.h"

using namespace crucible;
struct Entry { std::string name; uint64_t start, end; };

int main() {
  std::mt19937 random(7);
  for (int round = 0; round < 300; ++round) {
    fast_load::Catalog catalog;
    std::vector<FastTask> tasks;
    for (int shard = 0; shard < 3; ++shard) {
      std::vector<Entry> entries;
      uint64_t at = 0;
      const int count = 1 + int(random() % 60);
      for (int i = 0; i < count; ++i) {
        at += random() % 4 ? 0 : random() % (200 << 10);  // unlisted tensors
        const uint64_t bytes = random() % 12 ? 1 + random() % (5 << 20) : fast_load::kBlock * (1 + random() % 4) + random() % 99;
        entries.push_back({std::to_string(shard) + "." + std::to_string(i), at, at + bytes});
        at += bytes;
      }
      const std::string header(100, 'x');
      const size_t base = catalog.items.size();
      catalog.Add("s" + std::to_string(shard), header, entries);
      for (int i = 0; i < count;) {
        const auto& first = catalog.items[base + size_t(i)].extent;
        if (first.bytes > fast_load::kBlock && random() % 2) {  // a plain copy in pieces
          for (uint64_t o = 0; o < first.bytes; o += fast_load::kBlock)
            tasks.push_back({uint32_t(tasks.size()), shard, first.at + o, first.at + std::min(first.bytes, o + fast_load::kBlock), random() % 2, true});
          ++i;
          continue;
        }
        const int n = std::min<int>(count - i, 1 + int(random() % 6));
        const auto& last = catalog.items[base + size_t(i + n - 1)].extent;
        for (int copies = 1 + int(random() % 3); copies--;)  // several tasks may read the same tensors
          tasks.push_back({uint32_t(tasks.size()), shard, first.at, last.at + last.bytes, random() % 5 ? 0 : last.bytes});
        i += n;
      }
    }
    // A task over a piece's tensor cannot happen: keep the ranges of this test apart.
    const auto all = tasks;
    std::shuffle(tasks.begin(), tasks.end(), random);
    const FastPlan plan = PlanFastBatches(catalog, tasks);
    std::vector<int> served(all.size());
    std::set<std::pair<int, uint64_t>> starts;
    assert(plan.batches.size() == plan.tasks.size());
    for (size_t i = 0; i < plan.batches.size(); ++i) {
      const auto& b = plan.batches[i];
      assert(b.id == i && b.count && !plan.tasks[i].empty() && starts.insert({b.shard, b.at}).second);
      const auto &head = catalog.items[b.first].extent, &tail = catalog.items[b.first + b.count - 1].extent;
      assert(head.shard == b.shard && tail.shard == b.shard && head.at + b.start == b.at);
      assert(b.start % fast_load::kBlock == 0 && (b.count == 1 ? b.at + b.bytes <= tail.at + tail.bytes : !b.start && tail.at + tail.bytes == b.at + b.bytes));
      if (plan.tasks[i].size() > 1 && b.bytes > fast_load::kBatchBytes)  // only tasks that share bytes may exceed the size
        for (const uint32_t t : plan.tasks[i]) assert(all[t].begin < b.at + b.bytes);
      for (const uint32_t t : plan.tasks[i]) {
        ++served[t];
        assert(all[t].shard == b.shard && all[t].begin >= b.at && all[t].end <= b.at + b.bytes);
      }
    }
    for (const int n : served) assert(n == 1);
    for (const auto& a : plan.batches) for (const auto& b : plan.batches)
      if (&a != &b && a.shard == b.shard) assert(a.at + a.bytes <= b.at || b.at + b.bytes <= a.at);
  }
  // A range that does not end at a listed tensor is refused.
  fast_load::Catalog catalog;
  catalog.Add("s", "h", std::vector<Entry>{{"a", 0, 100}, {"b", 100, 200}});
  try { PlanFastBatches(catalog, {{0, 0, 9, 150, 0}}); assert(false); } catch (const std::runtime_error&) {}
  std::puts("fast plan: ok");
}
