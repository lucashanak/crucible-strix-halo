// The launches that BatchSession plans for an engine that cuts them into prompt lanes (two-device split): every one must
// pass PrefillLanes::Plan. The engine refuses a last lane of 8 rows or fewer, and a refusal there ends the session. No HIP.
#include "../batch_mock_engine.h"
#include "../../engine/runtime/prefill_lanes.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <set>

using namespace crucible;

namespace {

constexpr int kLane = 4096;

#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                                 \
    }                                                                               \
  } while (0)

struct LaneEngine : MockEngine {
  int lanes = 2;
  bool split = true;
  bool wide = false;                           // CRUCIBLE_SPLIT wide=1
  std::vector<std::pair<int, int>> launched;  // (first position, rows) of every bulk launch
  bool PrefillWideLaunches() const { return split && wide; }
  int PrefillLaneRows() const { return split ? kLane : 0; }
  int Length() const {
    const auto found = histories.find(selected);
    return found == histories.end() ? 0 : int(found->second.size());
  }
  void SetPhaseRouting(int, bool) {}
  void RestorePagedPrefixState(int slot, std::span<const int> prefix) { histories[slot].assign(prefix.begin(), prefix.end()); }
  std::vector<int> Prefill(const int* ids, int rows, const std::string& dump, bool predict,
                           const PrefillBetween* between = nullptr, int keep = 0) {
    launched.push_back({Length(), rows});
    if (split) PrefillLanes().Plan(rows, kLane, lanes);  // as Engine::Prefill: throws std::logic_error
    return MockEngine::Prefill(ids, rows, dump, predict, between, keep);
  }
};

// A pool that keeps no bytes: only the page counts and the save points matter here.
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

struct Rig {
  Slab slab;
  std::unique_ptr<QsaUnifiedKvController> pool;
  LaneEngine engine;
  BatchSession<LaneEngine> session;
  Rig(bool paged, int lanes, bool split) : session(Shape(engine, lanes, split), 1) {
    if (!paged) return;
    QsaKvPoolOptions opts;
    opts.max_slots = 1;
    opts.pages_per_segment = 64;
    opts.min_segments = 1;
    opts.max_segments = 8;
    opts.page_payload_bytes = opts.page_budget_bytes = opts.recurrent_checkpoint_bytes = 64;
    opts.cache_budget_bytes = 4096;
    pool = std::make_unique<QsaUnifiedKvController>(slab, opts);
    pool->SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    session.SetUnifiedKvPool(pool.get());
  }
  static LaneEngine& Shape(LaneEngine& e, int lanes, bool split) {
    e.context = 20480;
    e.prefill_rows = kLane;
    e.launch_rows = lanes * kLane;
    e.lanes = lanes;
    e.split = split;
    return e;
  }
  // The rows of the bulk launches of request 1 from here to its first token.
  std::vector<int> Prefill(const ServeRequest& request) {
    engine.chunks.clear();
    while (session.Prefill(1).empty()) {}
    CHECK(engine.histories[0] == request.ids);
    std::vector<int> bulk;
    for (const int rows : engine.chunks)
      if (rows < 0) bulk.push_back(-rows);
    return bulk;
  }
};

ServeRequest Prompt(size_t length, int tokens = 1) {
  ServeRequest r = Request(1, tokens);
  r.ids.resize(length);
  std::iota(r.ids.begin(), r.ids.end(), 0);
  for (int& id : r.ids) id %= 16;
  return r;
}

// An append of `added` rows to a held slot with `live` rows (paged pool).
std::vector<int> Append(size_t live, size_t length, int lanes, bool split) {
  Rig rig(true, lanes, split);
  auto first = Prompt(live - 1, 8);
  first.pause_at = 2;
  rig.session.Open(1, first, true);
  auto events = std::vector<BatchEvent>{};
  while (events.empty()) events = rig.session.Prefill(1);
  auto next = first;
  next.pause_at = 0;
  for (bool held = false; !held; events = held ? events : rig.session.Step({1}))
    for (const auto& event : events) {
      if (event.token) next.ids.push_back(*event.token);
      held |= event.held;
    }
  CHECK(next.ids.size() == live + 1 && length > live + 1);
  while (next.ids.size() < length) next.ids.push_back(int(next.ids.size() % 16));
  rig.session.Append(1, next);
  return rig.Prefill(next);
}

std::vector<int> Cold(const ServeRequest& request, bool paged, int lanes, bool split) {
  Rig rig(paged, lanes, split);
  rig.session.Open(1, request, true);
  return rig.Prefill(request);
}

// Launches that the split could not run: the sweeps must meet them with the integrated plan, or they prove nothing.
int Short(const std::vector<int>& launches) {
  int n = 0;
  for (const int rows : launches) n += PrefillLanes::ShortTail(rows, kLane);
  return n;
}

void TestAppend() {
  // 1,083 live rows, 5,204 tokens: the pre-tail cut at 5,184 leaves 4,101 rows. The launch ends one page earlier, and
  // the save point at 5,184 stays.
  CHECK((Append(1083, 5204, 2, false) == std::vector<int>{4101, 20}));
  CHECK((Append(1083, 5204, 2, true) == std::vector<int>{4037, 64, 20}));
  int hit = 0, cases = 0;
  for (const int lanes : {2, 3})
    for (size_t live = 1083; live < 1083 + 64; ++live)
      for (size_t length = live + size_t(lanes - 1) * kLane + 1; length <= live + size_t(lanes - 1) * kLane + 80; length += 3) {
        hit += Short(Append(live, length, lanes, false));
        CHECK(Short(Append(live, length, lanes, true)) == 0);
        ++cases;
      }
  std::printf("appends: %d cases, %d short tails in the integrated plan\n", cases, hit);
  CHECK(hit > 50);
}

// The other limits that can end a launch anywhere: a route boundary, a shared prefix and a breakpoint.
void TestCold() {
  int hit = 0;
  for (const int lanes : {2, 3})
    for (const bool paged : {false, true})
      for (int at = (lanes - 1) * kLane - 2; at <= (lanes - 1) * kLane + 70; ++at) {
        std::vector<ServeRequest> requests(4, Prompt(size_t(lanes) * kLane + 500));
        requests[0].think_moe_top_k = 8;
        requests[0].think_moe_start = at;
        requests[1].shared_prefix_tokens = at;
        requests[2].cache_breakpoints = {at};
        requests[3].ids.resize(size_t(at));
        for (const auto& request : requests) {
          hit += Short(Cold(request, paged, lanes, false));
          CHECK(Short(Cold(request, paged, lanes, true)) == 0);
        }
      }
  std::printf("cold prompts: %d short tails in the integrated plan\n", hit);
  CHECK(hit >= 2 * 2 * 8);
}

// A slot checkpoint at 6,144 (without exact resume, whose Pre point ends the launch earlier anyway) and a prompt of 10,244 tokens: one grid chunk and
// a rest of 4 rows. The rest never becomes a lane of its own; the chunk ends 8 rows earlier and the rest stays on the bulk
// kernels.
std::vector<int> CorePoint(int lanes, bool split, bool exact) {
  Rig rig(false, lanes, split);
  std::map<int, std::vector<int>> buffers;
  BatchCacheHooks hooks;
  hooks.restore = [](const ServeRequest&) { return BatchRestore{}; };
  hooks.peek = [](const ServeRequest&) { return size_t(0); };
  hooks.bytes = [] { return size_t(0); };
  hooks.checkpoint_save = [&](int slot, int index) { buffers[index] = rig.engine.histories[slot]; };
  hooks.checkpoint_load = [&](int slot, int index, const SlotCheckpoint& point) {
    CHECK(buffers.at(index) == point.hist);
    rig.engine.histories[slot] = point.hist;
  };
  rig.session.SetCoreRows(kPrefillLaunchCoreRows);
  rig.session.SetSavePoints(0, 0);
  rig.session.SetExactResume(exact);
  rig.session.SetCacheHooks(hooks);
  rig.session.Open(1, Prompt(6144), true);
  rig.Prefill(Prompt(6144));
  const auto next = Prompt(10244);
  rig.session.Open(1, next, true);
  return rig.Prefill(next);
}

void TestCorePoint() {
  CHECK((CorePoint(2, false, false) == std::vector<int>{4100}));
  CHECK((CorePoint(2, true, false) == std::vector<int>{4088, 12}));
  CHECK((CorePoint(1, true, false) == std::vector<int>{4088, 12}));
  for (const bool split : {false, true}) CHECK((CorePoint(2, split, true) == std::vector<int>{4088, 12}));
}

// ---- Decoders between the layers (three lanes)

struct Ran {
  std::vector<std::pair<int, int>> launches;  // (first position, rows)
  std::vector<size_t> saves, captures;        // positions of the slot checkpoints and the host captures
  std::vector<int> history, tokens;
  int passes = 0;
  bool operator==(const Ran&) const = default;
};

enum class Stop { kNone, kPromptGone, kDecoderEnds };

struct Setup {
  bool wide = false, decoders = false, paged = false, saves = false;
  size_t capture = 0;  // a host capture point at each multiple of it
  Stop stop = Stop::kNone;
};

// Request 1 beside two plain decoders in slots 0 and 1. The prompt is always in slot 2.
Ran Beside(const ServeRequest& request, Setup setup) {
  Slab slab;
  std::unique_ptr<QsaUnifiedKvController> pool;
  LaneEngine engine;
  Rig::Shape(engine, 3, true);
  engine.context = 1 << 17;
  engine.wide = setup.wide;
  BatchSession<LaneEngine> session(engine, 4);
  if (setup.paged) {
    QsaKvPoolOptions opts;
    opts.max_slots = 4;
    opts.pages_per_segment = 256;
    opts.min_segments = 1;
    opts.max_segments = 16;
    opts.page_payload_bytes = opts.page_budget_bytes = opts.recurrent_checkpoint_bytes = 64;
    opts.cache_budget_bytes = 4096;
    pool = std::make_unique<QsaUnifiedKvController>(slab, opts);
    pool->SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    session.SetUnifiedKvPool(pool.get());
  }
  Ran ran;
  BatchCacheHooks hooks;
  hooks.restore = [](const ServeRequest&) { return BatchRestore{}; };
  hooks.peek = [](const ServeRequest&) { return size_t(0); };
  hooks.bytes = [] { return size_t(0); };
  if (setup.capture) {
    hooks.capture = [&](const ServeRequest& r, size_t cursor) {
      if (r.ids == request.ids && cursor % setup.capture == 0) ran.captures.push_back(cursor);
    };
    hooks.next_capture = [&](const ServeRequest&, size_t at) { return (at / setup.capture + 1) * setup.capture; };
  }
  if (setup.saves) {
    hooks.checkpoint_save = [&](int slot, int) {
      if (slot == 2) ran.saves.push_back(engine.histories[slot].size());
    };
    hooks.checkpoint_load = [](int, int, const SlotCheckpoint&) {};
    session.SetCoreRows(kPrefillLaunchCoreRows);
    session.SetExactResume(true);
  }
  if (setup.saves || setup.capture) session.SetCacheHooks(hooks);
  // Both decoders hold their slots in every run, so the prompt sees the same session.
  for (const uint64_t id : {8, 9}) {
    auto decoder = Prompt(40, id == 9 && setup.stop == Stop::kDecoderEnds ? 5 : 20000);
    decoder.ids[0] = int(id);
    session.Open(id, decoder, true);
    while (session.Prefill(id).empty()) {}
  }
  session.Open(1, request, true);
  engine.launched.clear();
  ran.saves.clear();
  std::vector<uint64_t> live;
  if (setup.decoders) live = {8, 9};
  std::map<uint64_t, int> decoded;
  bool gone = false;
  for (std::vector<BatchEvent> events; events.empty() && !gone;) {
    const auto part = [&](std::vector<BatchEvent> tokens) {
      ++ran.passes;
      for (const auto& event : tokens) {
        CHECK(event.request_id != 1 && !event.error);
        decoded[event.request_id] += event.token.has_value();
        if (event.done) std::erase(live, event.request_id);
      }
      if (setup.stop == Stop::kPromptGone && ran.passes == 3) {
        session.Close(1);
        gone = true;
      }
    };
    const auto decoders = live;
    events = session.Prefill(1, decoders, decoders.empty() ? 0 : 5, part);
    for (const auto& event : events)
      if (event.token) ran.tokens.push_back(*event.token);
    CHECK(!gone || events.empty());
  }
  CHECK(!session.Poisoned());
  ran.launches = engine.launched;
  ran.history = engine.histories[2];
  if (setup.decoders) CHECK(decoded[8] > 0 && ran.passes % InterleavePasses(5, 48) == (gone ? 3 : 0));
  if (setup.stop == Stop::kDecoderEnds) CHECK(live == std::vector<uint64_t>{8} && decoded[9] < decoded[8]);
  // The other requests go on.
  if (!live.empty()) CHECK(session.VerifyStep(live).size() == live.size());
  for (const auto& [at, rows] : ran.launches) CHECK(!PrefillLanes::ShortTail(rows, kLane));
  return ran;
}

std::vector<std::pair<int, int>> Rows(std::initializer_list<int> rows) {
  std::vector<std::pair<int, int>> launches;
  int at = 0;
  for (const int n : rows) launches.push_back({at, n}), at += n;
  return launches;
}

// wide=1: beside decoders a prompt gets the launches, the state, the save points and the token that it gets alone.
// Without the key it gets the launches of one lane, as before.
void TestWide() {
  // The plans of the engine before the key, written out.
  CHECK((Beside(Prompt(12288), {.decoders = true}).launches == Rows({4096, 4096, 4096})));
  CHECK((Beside(Prompt(12289), {.decoders = true}).launches == Rows({4096, 4096, 4096, 1})));
  CHECK((Beside(Prompt(30000), {.decoders = true}).launches == Rows({4096, 4096, 4096, 4096, 4096, 4096, 4096, 1328})));
  CHECK((Beside(Prompt(12288), {.wide = true, .decoders = true}).launches == Rows({12288})));
  CHECK((Beside(Prompt(30000), {.wide = true, .decoders = true}).launches == Rows({12288, 12288, 5424})));
  std::vector<size_t> lengths{30000, 31021, 65536, 105000};
  for (size_t length = 4090; length <= 12288 + 40; length += 97) lengths.push_back(length);
  for (const size_t edge : {4096, 8192, 12288, 16384})
    for (size_t d = 0; d <= 12; ++d) lengths.push_back(edge + d);
  int merged = 0, passes_saved = 0;
  for (const size_t length : lengths)
    for (const Setup base : {Setup{}, Setup{.paged = true}, Setup{.saves = true}, Setup{.saves = true, .capture = 8192},
                             Setup{.paged = true, .capture = 4096}}) {
      const auto with = [&](bool wide, bool decoders) {
        Setup setup = base;
        setup.wide = wide;
        setup.decoders = decoders;
        return Beside(Prompt(length), setup);
      };
      const Ran alone = with(false, false), narrow = with(false, true);
      Ran wide = with(true, true);
      CHECK(with(true, false) == alone);  // the key changes nothing without decoders
      passes_saved += narrow.passes - wide.passes;
      wide.passes = 0;
      CHECK(wide == alone);
      CHECK(narrow.history == alone.history && narrow.tokens == alone.tokens);
      // Every launch ends at a border of the narrow plan, and the narrow plan has no launch above one lane.
      std::set<int> borders;
      for (const auto& [at, rows] : narrow.launches) {
        borders.insert(at + rows);
        CHECK(rows <= kLane);
      }
      for (const auto& [at, rows] : wide.launches) {
        CHECK(borders.contains(at + rows));
        merged += rows > kLane;
      }
      CHECK(narrow.captures == wide.captures);
      // The narrow plan saves the points of the wide one, and more at its additional launch ends.
      for (const size_t at : wide.saves) CHECK(std::find(narrow.saves.begin(), narrow.saves.end(), at) != narrow.saves.end());
    }
  std::printf("wide launches: %zu lengths, %d merged launches beside decoders, %d passes fewer\n", lengths.size(), merged,
              passes_saved);
  CHECK(merged > 200);
}

// A prompt that is closed, and a decoder that ends, inside a launch of three lanes.
void TestWideStops() {
  for (const bool paged : {false, true}) {
    const Ran gone = Beside(Prompt(30000), {.wide = true, .decoders = true, .paged = paged, .stop = Stop::kPromptGone});
    CHECK(gone.launches.size() == 1 && gone.launches[0].second == 3 * kLane && gone.passes == 3 && gone.tokens.empty());
    const Ran alone = Beside(Prompt(30000), {.paged = paged});
    const Ran ends = Beside(Prompt(30000), {.wide = true, .decoders = true, .paged = paged, .stop = Stop::kDecoderEnds});
    CHECK(ends.launches == alone.launches && ends.history == alone.history && ends.tokens == alone.tokens);
  }
}

// The key counts only for an engine with the split; an engine without the trait has none.
struct NoWide : MockEngine {};
void TestTrait() {
  LaneEngine engine;
  CHECK(!EngineWideLaunches(engine) && !EngineWideLaunches(NoWide{}));
  engine.wide = true;
  CHECK(EngineWideLaunches(engine));
  engine.split = false;
  CHECK(!EngineWideLaunches(engine));
}

}  // namespace

int main() {
  TestTrait();
  TestWide();
  TestWideStops();
  TestAppend();
  TestCold();
  TestCorePoint();
  std::puts("split launches: ok");
}
