// CPU checks of the Flash-Next split: the lane order of a prompt launch (engine/runtime/prefill_lanes.h) and the memory
// budget of the card (engine/split/plan.h). No HIP.
#include <cstdint>
#include <cstdio>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../engine/runtime/prefill_lanes.h"
#include "../../engine/split/plan.h"

using crucible::kMaxPrefillLanes;
using crucible::PrefillLanes;
using Kind = PrefillLanes::Kind;
using Step = PrefillLanes::Step;

namespace {

int failures = 0;

#define CHECK(ok, ...)                                                    \
  do {                                                                    \
    if (!(ok)) {                                                          \
      ++failures;                                                         \
      std::printf("FAIL %s:%d %s: ", __FILE_NAME__, __LINE__, #ok);       \
      std::printf(__VA_ARGS__);                                           \
      std::printf("\n");                                                  \
    }                                                                     \
  } while (0)

bool Throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::logic_error&) {
    return true;
  }
  return false;
}

std::string Text(std::span<const Step> steps) {
  std::string out;
  for (const Step& s : steps) {
    out += s.kind == Kind::kInject ? "i" : s.kind == Kind::kFront ? "f" : "w";
    out += char('A' + s.lane);
    out += std::to_string(s.layer) + " ";
  }
  if (!out.empty()) out.pop_back();
  return out;
}

void Order() {
  PrefillLanes p;
  p.Plan(8192, 4096, 2);
  CHECK(p.Lanes() == 2 && !p.Pending(), "%d lanes", p.Lanes());
  const auto is = [&](std::span<const Step> got, const char* want) {
    const std::string text = Text(got);
    CHECK(text == want, "got \"%s\", want \"%s\"", text.c_str(), want);
  };
  is(p.Layer(0, true), "fA0 fB0");
  CHECK(p.Pending(), "layer 0 leaves two hops open");
  is(p.Flush(), "iA0 iB0");  // before the PLE of layer 1
  CHECK(!p.Pending(), "a flush leaves nothing");
  is(p.Flush(), "");
  is(p.Layer(1, true), "fA1 fB1");
  is(p.Layer(2, true), "iA1 fA2 iB1 fB2");
  is(p.Layer(3, false), "iA2 wA3 iB2 wB3");  // local experts
  CHECK(!p.Pending(), "a local layer opens no hop");
  is(p.Layer(4, false), "wA4 wB4");
  is(p.Layer(5, true), "fA5 fB5");
  // The pruned last layer: rows below `first` have no reader, so lane A only writes its caches.
  is(p.Layer(6, true, 4096), "iA5 wA6 iB5 fB6");
  is(p.Flush(), "iB6");
  is(p.Layer(7, true, 4095), "fA7 fB7");
  is(p.Layer(8, true, 8192), "iA7 wA8 iB7 wB8");
  is(p.Flush(), "");
}

void Rows() {
  PrefillLanes p;
  p.Plan(9000, 4096, 3);
  CHECK(p.Lanes() == 3 && p.Rows(0) == 4096 && p.Rows(1) == 4096 && p.Rows(2) == 808, "%d %d", p.Lanes(), p.Rows(2));
  CHECK(p.Offset(0) == 0 && p.Offset(1) == 4096 && p.Offset(2) == 8192, "offsets");
  CHECK(p.LaneRow(0, 5000) == 4096 && p.LaneRow(1, 5000) == 904 && p.LaneRow(2, 5000) == 0, "local rows");
  // One lane may have any row count: a short tail has its own launch.
  for (int rows : {1, 7, 8, 9, 300, 4096}) {
    p.Plan(rows, 4096, 2);
    CHECK(p.Lanes() == 1 && p.Rows(0) == rows, "%d rows: %d lanes", rows, p.Lanes());
  }
  // A last lane of 1..8 rows is refused, 9 rows are the least.
  for (int lanes = 2; lanes <= kMaxPrefillLanes; ++lanes)
    for (int tail = 1; tail <= 12; ++tail) {
      const int rows = (lanes - 1) * 4096 + tail;
      const bool refused = Throws([&] { PrefillLanes().Plan(rows, 4096, lanes); });
      CHECK(refused == (tail <= 8), "%d lanes, tail %d: refused %d", lanes, tail, refused);
    }
  CHECK(Throws([] { PrefillLanes().Plan(8192 + 9, 4096, 2); }), "three lanes with room for two");
  CHECK(!Throws([] { PrefillLanes().Plan(4 * 4096, 4096, 4); }), "four full lanes");
}

void PendingPlan() {
  PrefillLanes p;
  p.Plan(8192, 4096, 2);
  p.Layer(0, true);
  CHECK(Throws([&] { p.Plan(4096, 4096, 2); }), "a new plan with open hops");
  p.Reset();
  CHECK(!p.Pending() && !Throws([&] { p.Plan(4096, 4096, 2); }), "a reset drops them");
}

// A lane batch: each lane runs the steps of its rows alone, whatever its peers do.
void Batch() {
  PrefillLanes p;
  const std::vector<int> rows{3008, 9, 4096};
  p.PlanBatch(rows, 4096, 3);
  CHECK(p.Lanes() == 3 && p.Rows(0) == 3008 && p.Rows(1) == 9 && p.Rows(2) == 4096, "%d lanes", p.Lanes());
  CHECK(p.Offset(1) == 4096 && p.Extent() == 3 * 4096, "extent %d", p.Extent());
  const auto refused = [](std::vector<int> n, int lanes) {
    return Throws([&] { PrefillLanes().PlanBatch(n, 4096, lanes); });
  };
  CHECK(refused({}, 3) && refused({3000, 8}, 3) && refused({3000, 4097}, 3) && refused({9, 9, 9}, 2) && refused({9}, 0),
        "shapes");
  CHECK(!refused({9}, 1) && !refused({4096, 4096, 4096, 9}, 4), "shapes");
  // The pruned last layer takes the first row of each lane by itself.
  const std::vector<int> firsts{3008, 0, 4095};
  p.BatchLayer(3, true, std::vector<int>(3));
  const auto last = p.BatchLayer(4, true, firsts);
  CHECK(Text(last) == "iA3 wA4 iB3 fB4 iC3 fC4", "%s", Text(last).c_str());
  CHECK(last[1].first == 3008 && last[3].first == 0 && last[5].first == 4095, "first rows");
  CHECK(Throws([&] { p.Drop(1); }) && Throws([&] { p.PlanBatch(rows, 4096, 3); }), "an open hop");
  p.Flush();
  // Every lane alone, against the batch with one lane dropped after layer 5.
  for (int drop = -1; drop < 3; ++drop) {
    std::vector<std::string> together(3), alone(3);
    const auto add = [](std::vector<std::string>& to, std::span<const Step> steps, int lane) {
      for (Step s : steps) {
        const int at = lane < 0 ? s.lane : lane;
        s.lane = 0;
        to[at] += Text({&s, 1}) + ":" + std::to_string(s.first) + " ";
      }
    };
    p.PlanBatch(rows, 4096, 3);
    for (int l = 0; l < 12; ++l) {
      add(together, p.BatchLayer(l, l % 4 != 3, l == 11 ? firsts : std::vector<int>(3)), -1);
      if (l == 5 || l == 11) add(together, p.Flush(), -1);
      if (l == 5 && drop >= 0) p.Drop(drop);
    }
    for (int lane = 0; lane < 3; ++lane) {
      PrefillLanes one;
      one.Plan(rows[lane], 4096, 3);
      for (int l = 0; l < (lane == drop ? 6 : 12); ++l) {
        add(alone, one.Layer(l, l % 4 != 3, l == 11 ? firsts[lane] : 0), lane);
        if (l == 5 || l == 11) add(alone, one.Flush(), lane);
      }
      CHECK(together[lane] == alone[lane], "drop %d lane %d: %s / %s", drop, lane, together[lane].c_str(),
            alone[lane].c_str());
    }
  }
  p.Plan(8192, 4096, 2);
  CHECK(p.Layer(0, false).size() == 2, "a new launch has all its lanes");
}

// Runs whole launches against a model of the engine: every rule that the kernels rely on, for every lane count, tail,
// pruned row, split between local and remote layers, and flush pattern.
void Model() {
  constexpr int kLayers = 48, kLane = 512;
  int launches = 0;
  for (int lanes = 1; lanes <= kMaxPrefillLanes; ++lanes)
    for (int tail : {9, 100, kLane})
      for (int local : {0, 2, kLayers})
        for (int every : {0, 1, 8})
          for (int first : {0, 1, kLane, (lanes - 1) * kLane + tail - 1, (lanes - 1) * kLane + tail}) {
            const int rows = (lanes - 1) * kLane + tail;
            if (first > rows) continue;
            ++launches;
            PrefillLanes p;
            p.Plan(rows, kLane, lanes);
            // done[lane]: the layers whose output is in the lane's rows. open[lane]: the layer of its open hop, or -1.
            std::vector<int> done(lanes, 0), open(lanes, -1);
            int bad = 0, order = 0;
            const auto run = [&](std::span<const Step> steps, int layer) {
              int next = 0;  // attention of one layer: lane 0, 1, 2 ...
              for (const Step& s : steps) {
                if (s.lane < 0 || s.lane >= lanes) { ++bad; return; }
                if (s.kind == Kind::kInject) {
                  bad += open[s.lane] != s.layer;
                  open[s.lane] = -1;
                  ++done[s.lane];
                  continue;
                }
                order += s.lane != next++;
                bad += s.layer != layer || open[s.lane] >= 0 || done[s.lane] != layer;
                const int from = layer == kLayers - 1 ? first : 0;
                const bool cache_only = p.LaneRow(s.lane, from) == p.Rows(s.lane);
                const bool remote = layer < kLayers - local;
                bad += (s.kind == Kind::kFront) != (remote && !cache_only);
                if (s.kind == Kind::kFront) open[s.lane] = layer;
                else ++done[s.lane];
              }
              bad += layer >= 0 && next != lanes;
            };
            for (int l = 0; l < kLayers; ++l) {
              if (l == 1) run(p.Flush(), -1);
              run(p.Layer(l, l < kLayers - local, l == kLayers - 1 ? first : 0), l);
              if (every && l % every == every - 1) {
                run(p.Flush(), -1);
                for (int o : open) bad += o >= 0;
              }
            }
            run(p.Flush(), -1);
            for (int lane = 0; lane < lanes; ++lane) bad += open[lane] >= 0 || done[lane] != kLayers;
            CHECK(!bad && !order && !p.Pending(), "lanes %d tail %d local %d every %d first %d: bad %d order %d", lanes,
                  tail, local, every, first, bad, order);
          }
  std::printf("model: %d launches\n", launches);
}

// The budget table of the design, in GiB. The numbers come from the memory maps of the integrated engine, not from a
// two-device run; the test holds the decision (what fits), not the measurements.
void Budget() {
  constexpr double kGiB = 1024.0 * 1024 * 1024;
  const auto gib = [](double g) { return std::uint64_t(g * kGiB); };
  const auto refusal = [&](int slots, std::uint64_t ctx, double card_free) {
    const std::uint64_t kv = slots * (gib(0.155) + 27456 * ctx);
    const crucible::split::Need needs[] = {
        {"weights without trunk experts", true, gib(7.02)}, {"workspace", true, gib(1.72)},
        {"QSA scratch", true, gib(0.63)},                   {"head and draft", true, gib(0.45)},
        {"plans", true, gib(1.50)},                         {"MTP experts", true, gib(1.18)},
        {"second lane", true, gib(0.45)},                   {"slots", true, kv},
        {"trunk experts", false, gib(56.9)},                {"expert scratch", false, gib(0.5)},
    };
    return crucible::split::BudgetRefusal(needs, {gib(card_free), gib(100), gib(1.5), gib(8)});
  };
  CHECK(refusal(2, 131072, 23.9).empty(), "2 x 128K must fit: %s", refusal(2, 131072, 23.9).c_str());
  CHECK(refusal(1, 262144, 23.9).empty(), "1 x 256K must fit: %s", refusal(1, 262144, 23.9).c_str());
  const std::string no = refusal(4, 262144, 23.9);
  CHECK(!no.empty() && no.find("slots") != std::string::npos, "4 x 256K must be refused by name: \"%s\"", no.c_str());
  CHECK(!refusal(2, 131072, 16.0).empty(), "a card with another tenant must be refused");

  using crucible::split::BudgetRefusal;
  using crucible::split::Need;
  const Need one[] = {{"a", true, 100}, {"b", false, 50}};
  CHECK(BudgetRefusal(one, {110, 60, 10, 10}).empty(), "an exact fit fits");
  CHECK(!BudgetRefusal(one, {109, 60, 10, 10}).empty(), "one byte short on the card");
  CHECK(!BudgetRefusal(one, {110, 59, 10, 10}).empty(), "one byte short on the experts' device");
  CHECK(!BudgetRefusal(one, {5, 60, 10, 10}).empty(), "a reserve above the free memory must not wrap");
}

}  // namespace

int main() {
  Order();
  Rows();
  PendingPlan();
  Batch();
  Model();
  Budget();
  std::printf("%s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
