// The read plan of the fast load (CRUCIBLE_FN_LOAD): load tasks that lie together in a shard share one read.
// Host-only: tests/split_flashnext/split_fn_fast_plan_test.cc.
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "../../exl3/fast_load.h"

namespace crucible {

// What one load task reads: bytes [begin, end) of a shard, from the start of a tensor to the end of a tensor. A piece is a
// part of one large tensor instead: it starts at a checksum block and is read alone.
struct FastTask {
  uint32_t task;
  int shard;
  uint64_t begin, end;
  uint64_t card_bytes;  // what it writes to the card
  bool piece = false;
};
// The batch with id i serves the tasks of entry i.
struct FastPlan {
  std::vector<fast_load::Batch> batches;
  std::vector<std::vector<uint32_t>> tasks;
};

// A task is never cut, so a batch can be larger than kBatchBytes (the front-ordered lm_head). Batches that write to the
// card come first and spread over the first two thirds of the reads: the slow link then works beside the other device
// from the start, and the largest conversion does not end last.
inline FastPlan PlanFastBatches(const fast_load::Catalog& catalog, std::vector<FastTask> tasks) {
  constexpr uint64_t kGap = 64 << 10;  // unused bytes that one read may span
  std::stable_sort(tasks.begin(), tasks.end(), [](const FastTask& a, const FastTask& b) {
    return std::pair(a.shard, a.begin) < std::pair(b.shard, b.begin);
  });
  struct Group { int shard; uint64_t begin, end, card; std::vector<uint32_t> tasks; bool piece; };
  std::vector<Group> groups;
  for (const FastTask& t : tasks) {
    if (!groups.empty()) {
      Group& g = groups.back();
      const uint64_t end = std::max(g.end, t.end);
      if (!g.piece && !t.piece && g.shard == t.shard && (t.begin < g.end || (t.begin - g.end <= kGap && end - g.begin <= fast_load::kBatchBytes))) {
        g.end = end, g.card += t.card_bytes, g.tasks.push_back(t.task);
        continue;
      }
    }
    groups.push_back({t.shard, t.begin, t.end, t.card_bytes, {t.task}, t.piece});
  }
  std::vector<Group> card, rest;
  uint64_t card_total = 0, rest_total = 0;
  for (Group& g : groups) {
    (g.card ? card_total : rest_total) += g.end - g.begin;
    (g.card ? card : rest).push_back(std::move(g));
  }
  std::stable_sort(card.begin(), card.end(), [](const Group& a, const Group& b) { return a.end - a.begin > b.end - b.begin; });

  FastPlan plan;
  const auto add = [&](Group& g) {
    const auto& items = catalog.items;
    auto first = std::partition_point(items.begin(), items.end(), [&](const auto& item) {
      return std::pair(item.extent.shard, item.extent.at + item.extent.bytes) <= std::pair(g.shard, g.begin);
    });
    uint32_t count = 0;
    while (first + count != items.end() && first[count].extent.shard == g.shard && first[count].extent.at < g.end) ++count;
    fast_load::Need(count, "the read plan does not match the tensors of the checkpoint");
    const auto &head = first->extent, &tail = first[count - 1].extent;
    const uint64_t start = g.begin - head.at;
    fast_load::Need(g.piece ? count == 1 && start % fast_load::kBlock == 0 && g.end - g.begin == std::min(fast_load::kBlock, head.bytes - start)
                            : !start && tail.at + tail.bytes == g.end,
                    "the read plan does not match the tensors of the checkpoint");
    plan.batches.push_back({g.shard, g.begin, g.end - g.begin, uint32_t(first - items.begin()), count, start, uint32_t(plan.batches.size())});
    plan.tasks.push_back(std::move(g.tasks));
  };
  size_t c = 0, r = 0;
  for (uint64_t card_done = 0, rest_done = 0; c < card.size() || r < rest.size();) {
    // card_done / card_total <= rest_done / (2/3 of rest_total)
    const bool take_card = c < card.size() && (r == rest.size() || double(card_done) * double(rest_total) * 2 <= double(rest_done) * double(card_total) * 3);
    Group& g = take_card ? card[c++] : rest[r++];
    (take_card ? card_done : rest_done) += g.end - g.begin;
    add(g);
  }
  return plan;
}

}  // namespace crucible
