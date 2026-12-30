// The last two launches of a prompt as the two lanes of one (CRUCIBLE_SPLIT join=1): tokens, K/V pages, recurrent state,
// checkpoint and MTP rows are those of two launches, also when the prefix tree has blocks of the first part already. No HIP.
#include "../batch_mock_engine.h"
#include "../mock_qsa_kv_slab.h"
#include "../../engine/runtime/prefill_lanes.h"
#include "../../engine/runtime/tail_join.h"

#include <cstdio>
#include <memory>

using namespace crucible;

namespace {

constexpr uint64_t kPage = 64, kState = 256;
constexpr int kLane = 4096;

using Pages = std::vector<std::pair<int32_t, int32_t>>;

// Every row writes one byte of its page. Each launch reads the K/V before it and the state, so a wrong bit of either
// changes the state, and the token after it.
struct TailEngine : MockEngine {
  MockQsaKvSlab* slab = nullptr;
  QsaUnifiedKvController* pool = nullptr;
  bool join = false;
  uint8_t kv_bits = 0;  // stands for the other rounding of a decode pass
  std::vector<std::vector<int>> joined;
  std::map<int, std::vector<std::pair<int, int>>> launches;  // (first position, rows), by slot
  std::vector<std::pair<int, int>> stacks = std::vector<std::pair<int, int>>(2 * kLane, {-1, -1});

  struct PrefillLaneSpan {
    int stream = 0;
    const int* tokens = nullptr;
    int rows = 0;
    bool predict = true;
    int keep = 0;
    bool ended = false;
  };
  int PrefillLaneRows() const { return kLane; }
  int PrefillLaneBatchLanes() const { return 2; }
  std::vector<int> PrefillLaneBatch(std::vector<PrefillLaneSpan>&, const PrefillBetween* = nullptr) { std::abort(); }
  void SetPhaseRouting(int, bool) {}
  void RestorePagedPrefixState(int slot, std::span<const int> prefix) { histories[slot].assign(prefix.begin(), prefix.end()); }

  std::vector<uint8_t>& Page(int32_t id) { return const_cast<std::vector<uint8_t>&>(slab->ReadPage(id)); }
  static void Mix(uint32_t& sum, uint32_t value) { sum = (sum ^ value) * 16777619u; }
  int Lane(int slot, const int* ids, int rows, int offset) {
    auto& history = histories[slot];
    const size_t start = history.size();
    launches[slot].push_back({int(start), rows});
    const auto pages = pool->SlotPages(slot);
    uint32_t sum = 0;
    for (const uint8_t byte : slab->ReadGdn(slot)) Mix(sum, byte);
    for (size_t at = 0; at < start; ++at) Mix(sum, Page(pages.at(at / 64)).at(at % 64));
    for (int i = 0; i < rows; ++i) {
      const size_t at = start + size_t(i);
      Mix(sum, uint32_t(ids[i]));
      Page(pages.at(at / 64)).at(at % 64) = uint8_t((uint32_t(ids[i]) * 7 + at) & 0x7f) | kv_bits;
      stacks[size_t(offset + i)] = {ids[i], int(at)};
    }
    slab->StampGdn(slot, uint8_t(sum >> 24));
    history.insert(history.end(), ids, ids + rows);
    return int(sum >> 28);
  }
  std::vector<int> Prefill(const int* ids, int rows, const std::string&, bool predict, const PrefillBetween* = nullptr,
                           int = 0) {
    const int token = Lane(selected, ids, rows, 0);
    return predict ? std::vector<int>{token} : std::vector<int>{};
  }
  bool CanJoinTail() const { return join; }
  std::vector<int> PrefillTail(const PrefillLaneSpan& head, const PrefillLaneSpan& tail, const Pages& pages) {
    CHECK(head.stream == tail.stream && !head.predict && tail.predict && tail.tokens == head.tokens + head.rows);
    joined.push_back({head.rows, tail.rows, int(pages.size())});
    Lane(head.stream, head.tokens, head.rows, 0);
    slab->card_gdn = slab->ReadGdn(head.stream);
    for (const auto& [own, shared] : pages) Page(own) = Page(shared);
    return {-1, Lane(tail.stream, tail.tokens, tail.rows, kLane)};
  }
};

ServeRequest Prompt(int salt, size_t length, int tokens, int spec) {
  ServeRequest r = Request(1, tokens);
  r.spec = spec;
  r.ids.resize(length);
  for (size_t i = 0; i < length; ++i) r.ids[i] = int((i * 7 + size_t(salt) * 5 + i / 11) % 16);
  return r;
}

struct Rig {
  MockQsaKvSlab slab{kPage, kState, 3};
  QsaUnifiedKvController pool;
  TailEngine engine;
  BatchSession<TailEngine> session;
  std::map<uint64_t, std::vector<std::pair<size_t, std::vector<std::pair<int, int>>>>> warm;  // rows of the MTP
  std::vector<int> order;  // 0: MTP rows, 1: the prompt end
  Rig(bool card, bool join) : pool(slab, Options()), session(Shape(engine, slab, pool, join), 3) {
    slab.card_room = card;
    pool.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    BatchSpecHooks h;
    const auto read = [this](uint64_t id, size_t start, int rows, int offset) {
      const auto from = engine.stacks.begin() + offset;
      warm[id].push_back({start, {from, from + rows}});
      std::fill_n(engine.stacks.begin(), rows, std::pair{-9, -9});  // MtpWarm writes the first rows of the buffer
      order.push_back(0);
    };
    h.check = [](const ServeRequest&) { return std::string(); };
    h.open = [](uint64_t, int, const ServeRequest&, size_t) {};
    h.chunk = [read](uint64_t id, size_t start, int rows, bool) { read(id, start, rows, 0); };
    h.chunk_stacks = [read](uint64_t id, size_t start, int rows, int offset, bool skip) {
      CHECK(!skip);
      read(id, start, rows, offset);
    };
    h.first = [this](uint64_t, int) { order.push_back(1); };
    h.step = [](uint64_t, int last, size_t, uint64_t) { return std::vector<int>{(last + 1) % 16}; };
    h.close = [](uint64_t) {};
    h.settle = [] {};
    session.SetSpecHooks(h);
    session.SetUnifiedKvPool(&pool);
  }
  static QsaKvPoolOptions Options() {
    QsaKvPoolOptions opts;
    opts.max_slots = 3;
    opts.pages_per_segment = 256;
    opts.min_segments = 1;
    opts.max_segments = 4;
    opts.page_payload_bytes = opts.page_budget_bytes = kPage;
    opts.recurrent_checkpoint_bytes = kState;
    opts.cache_budget_bytes = 8 * kState;
    return opts;
  }
  static TailEngine& Shape(TailEngine& e, MockQsaKvSlab& slab, QsaUnifiedKvController& pool, bool join) {
    e.slab = &slab;
    e.pool = &pool;
    e.join = join;
    e.context = 20480;
    e.prefill_rows = kLane;
    e.launch_rows = 2 * kLane;
    return e;
  }
  int Run(uint64_t id, const ServeRequest& prompt, size_t cached) {
    session.Open(id, prompt, true);
    CHECK(pool.SlotTokenCount(0) > 0);
    std::vector<BatchEvent> events;
    while (events.empty()) {
      events = session.Prefill(id);
      CHECK(!session.TrySettlePrompt());
    }
    CHECK(events[0].token.has_value());
    if (events.back().done) CHECK(events.back().cached_tokens == cached);
    return *events[0].token;
  }
};

// One history of prompts, with everything that a client or a later turn can see of it.
struct Seen {
  std::vector<int> tokens, order;
  std::vector<std::vector<uint8_t>> pages, states;
  decltype(Rig::warm) warm;
  std::map<int, std::vector<std::pair<int, int>>> launches;
  bool operator==(const Seen&) const = default;
};

Seen History(bool card, bool join, int spec, int tokens, std::vector<std::vector<int>>& joined) {
  Rig rig(card, join);
  Seen seen;
  const auto look = [&](int slot) {
    for (const int32_t page : rig.pool.SlotPages(slot)) seen.pages.push_back(rig.slab.ReadPage(page));
    seen.states.push_back(rig.slab.ReadGdn(slot));
  };
  // The tree gets blocks of prompt 1 with the bits of another rounding, and one checkpoint at row 448.
  rig.engine.kv_bits = 0x80;
  seen.tokens.push_back(rig.Run(1, Prompt(1, 500, 50, spec), 0));
  look(0);
  rig.engine.kv_bits = 0;
  // Its first 400 rows again, then other ones: no checkpoint matches, and six blocks are in the tree.
  auto second = Prompt(1, 1000, tokens, spec);
  for (size_t i = 400; i < second.ids.size(); ++i) second.ids[i] = int((i * 5 + i / 7) % 16);
  seen.tokens.push_back(rig.Run(2, second, 0));
  if (tokens > 1) look(1);
  // The next turn of prompt 2 starts from the checkpoint at the border.
  auto third = second;
  third.ids.resize(2100);
  for (size_t i = 1000; i < third.ids.size(); ++i) third.ids[i] = int((i * 3 + i / 5) % 16);
  seen.tokens.push_back(rig.Run(3, third, 960));
  rig.session.Close(1);
  CHECK(!rig.session.TrySettlePrompt() && !rig.pool.CardOnlyCheckpoint());
  CHECK(rig.pool.CheckpointOrderSoundForTest() && rig.pool.CheckpointStoreSizeForTest() == 3);
  // The host's copies too: other prompts took the card.
  for (uint64_t id = 4; id < 6; ++id) {
    auto again = id == 4 ? second : third;
    again.ids.push_back(3);
    seen.tokens.push_back(rig.Run(id, again, id == 4 ? 960 : 2048));
    if (tokens > 1) rig.session.Close(id);
  }
  seen.order = rig.order;
  seen.warm = rig.warm;
  seen.launches = rig.engine.launches;
  joined = rig.engine.joined;
  return seen;
}

void SameAsTwoLaunches() {
  for (const int spec : {0, 7}) {
    for (const int tokens : {1, 40}) {
      std::vector<std::vector<int>> none, joined;
      const Seen host = History(false, false, spec, tokens, none);
      CHECK(host == History(true, false, spec, tokens, none) && none.empty());
      const Seen one = History(true, true, spec, tokens, joined);
      CHECK(one.tokens == host.tokens && one.pages == host.pages && one.states == host.states);
      CHECK(one.warm == host.warm && one.launches == host.launches && one.order == host.order);
      CHECK(joined.size() >= 3 && joined[0] == (std::vector<int>{448, 52, 0}));
      CHECK(joined[1] == (std::vector<int>{960, 40, 6}) && joined[2] == (std::vector<int>{1088, 52, 0}));
    }
  }
}

// Launches that stay two, or are one anyway.
void NotJoined() {
  const auto joins = [](const ServeRequest& prompt) {
    Rig rig(true, true);
    rig.session.Open(1, prompt, true);
    while (rig.session.Prefill(1).empty()) {}
    return rig.engine.joined.size();
  };
  CHECK(joins(Prompt(1, 1000, 9, 0)) == 1);
  CHECK(joins(Prompt(1, 1024, 9, 0)) == 0);  // ends on a page boundary: one launch
  CHECK(joins(Prompt(1, 60, 9, 0)) == 0);
  CHECK(joins(Prompt(1, 6000, 9, 0)) == 0);  // the first launch has more rows than a lane
  CHECK(joins(Prompt(1, 4096 + 40, 9, 0)) == 1);
  auto bypass = Prompt(1, 1000, 9, 0);
  bypass.cache_control = "bypass";
  CHECK(joins(bypass) == 0);
  Rig off(false, true);  // no room for a checkpoint on the card
  off.session.Open(1, Prompt(1, 1000, 9, 0), true);
  while (off.session.Prefill(1).empty()) {}
  CHECK(off.engine.joined.empty() && off.pool.CheckpointStoreSizeForTest() == 1);
}

// The real lane order: in every layer lane 0 is done with its attention half before lane 1 starts, and lane 1 comes
// before the next layer of lane 0. So the state at the border exists between the two.
void LaneOrder() {
  PrefillLanes lanes;
  const std::array<int, 2> rows{960, 40}, first{960, 39};
  lanes.PlanBatch(rows, kLane, 2);
  CHECK(lanes.Offset(1) == kLane && lanes.Rows(0) == 960 && lanes.Rows(1) == 40);
  std::array<int, 2> done{-1, -1};
  const auto run = [&](std::span<const PrefillLanes::Step> steps) {
    for (const auto& step : steps) {
      if (step.kind == PrefillLanes::Kind::kInject) continue;
      CHECK(step.layer == done[step.lane] + 1);
      CHECK(step.lane == 0 ? done[1] == step.layer - 1 : done[0] == step.layer);
      done[step.lane] = step.layer;
    }
  };
  for (int layer = 0; layer < 48; ++layer) {
    const std::array<int, 2> all{};
    run(lanes.BatchLayer(layer, layer != 3, layer == 47 ? std::span<const int>(first) : std::span<const int>(all)));
  }
  run(lanes.Flush());
  CHECK(done[0] == 47 && done[1] == 47);
}

void Ledger() {
  std::array<uint8_t, 64> slab{};
  const auto throws = [](auto f) {
    try { f(); } catch (const std::logic_error&) { return true; }
    return false;
  };
  BorderCapture capture;
  CHECK(!capture.On());
  capture.Begin(slab.data(), {{slab.data(), 16}, {slab.data() + 32, 8}});
  const auto copy = capture.Take(slab.data() + 32);
  CHECK(capture.On() && copy.offset == 32 && copy.bytes == 8);
  CHECK(throws([&] { capture.Take(slab.data() + 32); }) && throws([&] { capture.Take(slab.data() + 1); }));
  CHECK(throws([&] { capture.End(); }) && !capture.On());
  capture.Begin(slab.data(), {{slab.data(), 16}});
  capture.Take(slab.data());
  capture.End();
  CHECK(!capture.On());
}

}  // namespace

int main() {
  LaneOrder();
  Ledger();
  NotJoined();
  SameAsTwoLaunches();
  std::puts("PASS");
}
