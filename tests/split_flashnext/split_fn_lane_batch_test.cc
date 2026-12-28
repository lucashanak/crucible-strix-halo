// Lane batches of BatchSession (two-device split): every prompt gets the launches, the state and the tokens of a solo
// run, also with decoders between the layers and when a prompt ends in the middle. No HIP.
#include "../batch_mock_engine.h"
#include "../../engine/runtime/prefill_lanes.h"
#include "../../engine/serve/batched_serve_protocol.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>

using namespace crucible;

namespace {

constexpr int kLane = 4096, kSlots = 8;

#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                                 \
    }                                                                               \
  } while (0)

struct LaneEngine : MockEngine {
  int lanes = 3;
  bool wide = false;  // CRUCIBLE_SPLIT wide=1
  bool PrefillWideLaunches() const { return wide; }
  int PrefillLaneRows() const { return kLane; }
  int PrefillBatchRows() const { return kLane; }
  int Length() const {
    const auto found = histories.find(selected);
    return found == histories.end() ? 0 : int(found->second.size());
  }
  void SetPhaseRouting(int, bool) {}
  void RestorePagedPrefixState(int slot, std::span<const int> prefix) { histories[slot].assign(prefix.begin(), prefix.end()); }

  struct PrefillLaneSpan {
    int stream = 0;
    const int* tokens = nullptr;
    int rows = 0;
    bool predict = true;
    int keep = 0;
    bool ended = false;
  };
  // (slot, first position, rows) of every bulk launch of a prompt, by slot, and the rows of each lane batch.
  std::map<int, std::vector<std::pair<int, int>>> launches;
  std::vector<std::vector<int>> lane_batches;
  // The padded residual: the token and position of each row, as (token, position).
  std::vector<std::pair<int, int>> stacks = std::vector<std::pair<int, int>>(4 * kLane, {-1, -1});
  int PrefillLaneBatchLanes() const { return lanes; }

  void Rows(int stream, const int* ids, int rows, int offset) {
    auto& history = histories[stream];
    launches[stream].push_back({int(history.size()), rows});
    for (int i = 0; i < rows; ++i) stacks[size_t(offset + i)] = {ids[i], int(history.size()) + i};
    history.insert(history.end(), ids, ids + rows);
  }
  std::vector<int> Prefill(const int* ids, int rows, const std::string& dump, bool predict,
                           const PrefillBetween* between = nullptr, int keep = 0) {
    PrefillLanes().Plan(rows, kLane, std::max(lanes, 1));
    launches[selected].push_back({Length(), rows});
    for (int i = 0; i < rows; ++i) stacks[size_t(i)] = {ids[i], Length() + i};
    return MockEngine::Prefill(ids, rows, dump, predict, between, keep);
  }
  std::vector<int> PrefillBatch(const std::vector<PrefillSpan>& spans) {
    int offset = 0;
    for (const auto& span : spans) {
      const auto& history = histories[span.stream];
      launches[span.stream].push_back({int(history.size()), span.rows});
      for (int i = 0; i < span.rows; ++i) stacks[size_t(offset + i)] = {span.tokens[i], int(history.size()) + i};
      offset += span.rows;
    }
    return MockEngine::PrefillBatch(spans);
  }
  // As Engine::PrefillLaneBatch: the streams advance first, the passes run between the layers.
  std::vector<int> PrefillLaneBatch(std::vector<PrefillLaneSpan>& spans, const PrefillBetween* between = nullptr) {
    ++calls;
    std::vector<int> rows;
    for (const auto& span : spans) rows.push_back(span.rows);
    PrefillLanes plan;
    plan.PlanBatch(rows, kLane, lanes);
    lane_batches.push_back(rows);
    for (size_t i = 0; i < spans.size(); ++i) Rows(spans[i].stream, spans[i].tokens, spans[i].rows, int(i) * kLane);
    if (between)
      for (int layer = 0; layer < 48; ++layer)
        if (InterleaveAfterLayer(layer, between->every, 48)) { between->run(); ++between_runs; }
    last.assign(spans.size(), -1);
    for (size_t i = 0; i < spans.size(); ++i)
      if (spans[i].predict && !spans[i].ended) last[i] = (spans[i].tokens[spans[i].rows - 1] + 1) % 16;
    return last;
  }
};

struct Slab final : QsaKvSlabBackend {
  void ConfigureDynamic(uint32_t, uint32_t, uint32_t, int) override {}
  bool TryAllocateKvSegment(uint32_t) override { return true; }
  void FreeKvSegment(uint32_t) override {}
  void BindSlotPages(int, std::span<const int32_t>, bool) override {}
  void CopyPageRows(int32_t, int, int32_t, int, int) override {}
  void CopyFromOverflow(int32_t, int, int) override {}
  void ExtractKvPage(int32_t, uint8_t*) override {}
  void RestoreKvPage(int32_t, const uint8_t*) override {}
  bool SaveRecurrentCheckpoint(int, uint8_t*) override { return true; }
  void RestoreRecurrentCheckpoint(int, const uint8_t*) override {}
  bool CopyRecurrentState(int, int) override { return true; }
  void Synchronize() override {}
};

// What the draft model reads of each prompt: (first row, the stacks of the rows), by request.
using Warm = std::map<uint64_t, std::vector<std::pair<size_t, std::vector<std::pair<int, int>>>>>;

struct Rig {
  Slab slab;
  std::unique_ptr<QsaUnifiedKvController> pool;
  LaneEngine engine;
  BatchSession<LaneEngine> session;
  Warm warm;
  int skips = 0;
  explicit Rig(bool paged, int lanes = 3) : session(Shape(engine, lanes), kSlots) {
    BatchSpecHooks h;
    const auto read = [this](uint64_t id, size_t start, int rows, int offset) {
      const auto from = engine.stacks.begin() + offset;
      warm[id].push_back({start, {from, from + rows}});
      std::fill_n(engine.stacks.begin(), rows, std::pair{-9, -9});  // MtpWarm writes the first rows of the buffer
    };
    h.check = [](const ServeRequest&) { return std::string(); };
    h.open = [](uint64_t, int, const ServeRequest&, size_t) {};
    h.chunk = [read](uint64_t id, size_t start, int rows, bool) { read(id, start, rows, 0); };
    h.chunk_stacks = [read, this](uint64_t id, size_t start, int rows, int offset, bool skip) {
      skips += skip;
      read(id, start, rows, offset);
    };
    h.first = [](uint64_t, int) {};
    h.step = [](uint64_t, int last, size_t, uint64_t) { return std::vector<int>{(last + 1) % 16}; };
    h.close = [](uint64_t) {};
    h.propose = [](uint64_t, int last, size_t, uint64_t, int) { return VerifySpan{-1, {last}, 0, 1}; };
    h.accept = [](uint64_t, int, std::span<const int> greedy) { return std::vector<int>(greedy.begin(), greedy.end()); };
    h.settle = [] {};
    session.SetSpecHooks(h);
    session.SetPassRows(kDefaultPackedRows, kWideDecoders);
    if (!paged) return;
    QsaKvPoolOptions opts;
    opts.max_slots = kSlots;
    opts.pages_per_segment = 512;
    opts.min_segments = 1;
    opts.max_segments = 8;
    opts.page_payload_bytes = opts.page_budget_bytes = opts.recurrent_checkpoint_bytes = 64;
    opts.cache_budget_bytes = 4096;
    pool = std::make_unique<QsaUnifiedKvController>(slab, opts);
    pool->SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    session.SetUnifiedKvPool(pool.get());
  }
  static LaneEngine& Shape(LaneEngine& e, int lanes) {
    e.context = 20480;
    e.prefill_rows = kLane;
    e.launch_rows = std::max(lanes, 1) * kLane;
    e.lanes = lanes;
    return e;
  }
};

ServeRequest Prompt(int salt, size_t length, int tokens = 6, int spec = 7) {
  ServeRequest r = Request(1, tokens);
  r.spec = spec;
  r.ids.resize(length);
  for (size_t i = 0; i < length; ++i) r.ids[i] = int((i * 7 + size_t(salt) * 5 + i / 11) % 16);
  return r;
}

std::map<uint64_t, std::vector<int>> Tokens(const std::vector<BatchEvent>& events) {
  std::map<uint64_t, std::vector<int>> tokens;
  for (const auto& event : events) {
    CHECK(!event.error);
    if (event.token) tokens[event.request_id].push_back(*event.token);
  }
  return tokens;
}

// Runs the prompts in one prefill_batch and alone, and compares launches, state, warm-up rows and first tokens.
void AgainstSolo(bool paged, const std::vector<ServeRequest>& prompts, std::vector<std::vector<int>> batches,
                 bool decoders) {
  Rig together(paged);
  std::vector<uint64_t> ids, running;
  if (decoders)
    for (uint64_t id : {101, 102}) {
      CHECK(!together.session.Open(id, Prompt(int(id), 40, 200), true).empty());
      while (together.session.Prefill(id).empty()) {}
      running.push_back(id);
    }
  for (size_t i = 0; i < prompts.size(); ++i) {
    ids.push_back(i + 1);
    together.session.Open(ids.back(), prompts[i], true);
  }
  int parts = 0;
  const auto part = [&](std::vector<BatchEvent> events) {
    ++parts;
    for (const auto& [id, tokens] : Tokens(events)) CHECK(id > 100 && !tokens.empty());
  };
  const auto events = together.session.PrefillBatch(ids, running, decoders ? 8 : 0, part);
  CHECK(together.engine.lane_batches == batches);
  if (decoders) CHECK(parts == int(std::min<size_t>(batches.size(), kLaneBatchLaunches)) * InterleavePasses(8, 48));
  else CHECK(parts == 0);
  const auto tokens = Tokens(events);
  together.session.SettlePrompt();
  for (size_t i = 0; i < prompts.size(); ++i) {
    Rig alone(paged);
    alone.session.Open(1, prompts[i], true);
    std::vector<BatchEvent> first;
    while (first.empty()) first = alone.session.Prefill(1);
    alone.session.SettlePrompt();
    CHECK(tokens.at(ids[i]) == Tokens(first).at(1));
    const int slot = int(i) + int(running.size());
    CHECK(together.engine.histories.at(slot) == alone.engine.histories.at(0));
    CHECK(together.engine.launches.at(slot) == alone.engine.launches.at(0));
    CHECK(together.warm[ids[i]] == alone.warm[1]);
  }
  // Everybody decodes on.
  ids.insert(ids.end(), running.begin(), running.end());
  std::erase_if(ids, [&](uint64_t id) {
    return std::any_of(events.begin(), events.end(), [&](const auto& e) { return e.request_id == id && e.done; });
  });
  if (!ids.empty()) CHECK(Tokens(together.session.VerifyStep(ids)).size() == ids.size());
}

void Solo() {
  // Unpaged: a prompt is one launch. Paged: the page-aligned part, then the tail in PrefillBatch.
  for (const bool decoders : {false, true}) {
    AgainstSolo(false, {Prompt(1, 3000), Prompt(2, 1025), Prompt(3, 4096)}, {{3000, 1025, 4096}}, decoders);
    AgainstSolo(true, {Prompt(1, 3000), Prompt(2, 1500), Prompt(3, 4096)}, {{2944, 1472, 4096}}, decoders);
    AgainstSolo(true, {Prompt(1, 3008), Prompt(2, 3003)}, {{3008, 2944}}, decoders);
    // The first lane ends its request with its first token while the others go on.
    AgainstSolo(false, {Prompt(1, 2000, 1), Prompt(2, 3000), Prompt(3, 2500, 1, 0)}, {{2000, 3000, 2500}}, decoders);
    AgainstSolo(false, {Prompt(1, 2000), Prompt(2, 3000, 1), Prompt(3, 2500)}, {{2000, 3000, 2500}}, decoders);
    // More prompts than lanes: the fourth is next, with nobody beside it.
    AgainstSolo(false, {Prompt(1, 2000), Prompt(2, 3000), Prompt(3, 2500), Prompt(4, 1100)}, {{2000, 3000, 2500}}, false);
    // Short prompts keep their packed launch.
    AgainstSolo(false, {Prompt(1, 2000), Prompt(2, 3000), Prompt(3, 300), Prompt(4, 400)}, {{2000, 3000}}, decoders);
  }
  // A shared prefix gives every prompt one more launch.
  auto a = Prompt(1, 3000), b = Prompt(2, 3000);
  a.shared_prefix_tokens = b.shared_prefix_tokens = 512;
  for (const bool decoders : {false, true}) AgainstSolo(true, {a, b}, {{512, 512}, {2432, 2432}}, decoders);
}

// A decode pass can end a prompt of the launch (a pause for K/V pages, here a close). Its peers go on.
void Ended() {
  for (const uint64_t gone : {1, 2, 3}) {
    Rig rig(false);
    rig.session.Open(9, Prompt(9, 40, 200), true);
    while (rig.session.Prefill(9).empty()) {}
    for (uint64_t id : {1, 2, 3}) rig.session.Open(id, Prompt(int(id), 2000 + 100 * id), true);
    int parts = 0;
    const auto events = rig.session.PrefillBatch({1, 2, 3}, {9}, 8, [&](std::vector<BatchEvent>) {
      if (++parts == 2) rig.session.Close(gone);
    });
    const auto tokens = Tokens(events);
    CHECK(tokens.size() == 2 && !tokens.contains(gone) && !rig.session.Poisoned());
    rig.session.SettlePrompt();
    CHECK(rig.warm.size() == 3 && !rig.warm.contains(gone));  // two prompts and the decoder
    std::vector<uint64_t> ids{9};
    for (const auto& [id, first] : tokens) ids.push_back(id);
    CHECK(Tokens(rig.session.VerifyStep(ids)).size() == 3);
  }
}

// One long prompt keeps the interleaved launch of Prefill. Without lanes nothing changes.
void Alone() {
  Rig rig(false);
  rig.session.Open(9, Prompt(9, 40, 200), true);
  while (rig.session.Prefill(9).empty()) {}
  rig.session.Open(1, Prompt(1, 3000), true);
  int parts = 0;
  CHECK(rig.session.PrefillBatch({1}, {9}, 8, [&](std::vector<BatchEvent>) { ++parts; }).size() == 1);
  CHECK(parts == InterleavePasses(8, 48) && rig.engine.lane_batches.empty());

  Rig none(false, 0);
  for (uint64_t id : {1, 2}) none.session.Open(id, Prompt(int(id), 2000), true);
  CHECK(none.session.PrefillBatch({1, 2}).size() == 2 && none.engine.lane_batches.empty());
  CHECK(none.engine.prefill_batch_calls == 0);
  bool refused = false;
  try { none.session.PrefillBatch({1}, {1}, 8, [](std::vector<BatchEvent>) {}); }
  catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused && !none.session.Poisoned());
}

// wide=1: every prompt of a lane batch still has one lane, also with more rows left. Only the prompt that is left over
// runs a launch of several lanes beside the decoders.
void Wide() {
  std::map<uint64_t, std::vector<int>> tokens[2];
  for (const bool wide : {false, true}) {
    Rig rig(false);
    rig.engine.wide = wide;
    rig.session.Open(9, Prompt(9, 40, 200), true);
    while (rig.session.Prefill(9).empty()) {}
    const auto a = Prompt(1, 14000), b = Prompt(2, 6000);
    rig.session.Open(1, a, true);
    rig.session.Open(2, b, true);
    tokens[wide] = Tokens(rig.session.PrefillBatch({1, 2}, {9}, 8, [](std::vector<BatchEvent>) {}));
    CHECK((rig.engine.lane_batches == std::vector<std::vector<int>>{{4096, 4096}, {4096, 1904}}));
    CHECK(rig.engine.histories.at(1) == a.ids && rig.engine.histories.at(2) == b.ids);
    // Two lane batches used the passes of this command, so the rest of prompt 1 runs without decoders, as before.
    CHECK((rig.engine.launches.at(1) == std::vector<std::pair<int, int>>{{0, 4096}, {4096, 4096}, {8192, 5808}}));

    Rig one(false);
    one.engine.wide = wide;
    one.session.Open(9, Prompt(9, 40, 200), true);
    while (one.session.Prefill(9).empty()) {}
    one.session.Open(1, a, true);
    int parts = 0;
    one.session.PrefillBatch({1}, {9}, 8, [&](std::vector<BatchEvent>) { ++parts; });
    const int first = one.engine.launches.at(1).front().second;
    CHECK(first == (wide ? 3 * kLane : kLane) && parts == InterleavePasses(8, 48));
  }
  CHECK(tokens[0] == tokens[1] && tokens[0].size() == 2);
}

void Protocol() {
  const auto parse = [](const char* line) { return ParseBatchCommand(line, 4096); };
  const auto refuses = [&](const char* line) {
    try { parse(line); } catch (const std::runtime_error&) { return true; }
    return false;
  };
  const auto command = parse(R"({"op":"prefill_batch","request_ids":[1,2],"decoders":[3],"every":8})");
  CHECK((command.request_ids == std::vector<uint64_t>{1, 2} && command.decoders == std::vector<uint64_t>{3}));
  CHECK(command.every == 8 && parse(R"({"op":"prefill_batch","request_ids":[1,2]})").decoders.empty());
  CHECK(refuses(R"({"op":"prefill_batch","request_ids":[1,2],"decoders":[2],"every":8})"));
  CHECK(refuses(R"({"op":"prefill_batch","request_ids":[1,2],"decoders":[3]})"));
  CHECK(refuses(R"({"op":"prefill_batch","request_ids":[1,2],"decoders":[],"every":8})"));
  CHECK(refuses(R"({"op":"prefill_batch","request_ids":[1,2],"every":8})"));
  CHECK(refuses(R"({"op":"step","request_ids":[1,2],"decoders":[3],"every":8})"));
}

}  // namespace

int main() {
  Solo();
  Ended();
  Alone();
  Wide();
  Protocol();
  std::puts("PASS");
}
