// One full context must fit in the K/V pool of the two-device split, and the memory fit must not hide that it does not.
// No HIP.
#include "../../engine/runtime/batch_admission.h"
#include "../../engine/runtime/qwen4_kv_pool.h"
#include "../../engine/runtime/split_pool.h"

#include <cstdio>
#include <cstdlib>
#include <numeric>

using namespace crucible;

namespace {

#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                                 \
    }                                                                               \
  } while (0)

constexpr std::uint64_t Need(std::uint64_t context) {
  return SplitContextSegments(context, kQsaPagesPerSegment, kKvPageTokens);
}

void TestSegments() {
  static_assert(Need(262144) == 16);
  static_assert(Need(262143) == 16 && Need(262145) == 17 && Need(262144 - 16384) == 15);
  static_assert(Need(1) == 1 && Need(8192) == 1 && Need(16384) == 1 && Need(16385) == 2 && Need(40960) == 3);
  static_assert(SplitContextSegments(8192, 64, kKvPageTokens) == 2);
}

void TestRefusal() {
  const std::string why = SplitPoolRefusal(262144, 16, 15, 256);
  for (const char* part : {"262144 tokens needs 16 segments", "15 are available", "15 fit on the card", "256 is the most of a pool"})
    CHECK(why.find(part) != why.npos);
  CHECK(SplitPoolRefusal(262144, 16, 16, 256).empty() && SplitPoolRefusal(262144, 16, 17, 256).empty());
  // A context that is longer than a pool can be.
  CHECK(SplitPoolRefusal(5u << 20, 320, 400, 256).find("256 are available (400 fit on the card") != std::string::npos);
  // A small context, and no segment at all.
  CHECK(SplitPoolRefusal(8192, 1, 1, 256).empty() && !SplitPoolRefusal(8192, 1, 0, 256).empty());
  // wide=1 needs two lanes.
  CHECK(SplitWideRefusal(true, 1).find("chunks=2") != std::string::npos);
  for (const int lanes : {1, 2, 3}) CHECK(SplitWideRefusal(false, lanes).empty() && (lanes < 2 || SplitWideRefusal(true, lanes).empty()));
  CHECK(SplitPoolContexts(35, 16, 262144) == "room for 2 full contexts of 262144 tokens (16 segments each)");
  CHECK(SplitPoolContexts(17, 16, 262144) == "room for 1 full context of 262144 tokens (16 segments each)");
}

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

// The controller agrees: one slot of a fixed pool grows to exactly the full context with that many segments, and to no
// full context with one segment less.
void TestController() {
  for (const int segments : {15, 16, 17}) {
    Slab slab;
    QsaKvPoolOptions opts;
    opts.max_slots = 8;
    opts.pages_per_segment = kQsaPagesPerSegment;
    opts.min_segments = opts.max_segments = std::uint32_t(segments);
    opts.page_payload_bytes = opts.page_budget_bytes = opts.recurrent_checkpoint_bytes = 64;
    opts.cache_budget_bytes = 4096;
    QsaUnifiedKvController pool(slab, opts);
    pool.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    std::vector<int32_t> ids(262144);
    std::iota(ids.begin(), ids.end(), 0);
    // A prompt of a full context less some rows, then rows of decode passes up to the last position.
    const std::size_t prompt = 262144 - 100;
    const auto open = pool.OpenRequest(1, 0, 1, {}, std::span<const int32_t>(ids).first(prompt), {}, "auto");
    CHECK(open.ok == (segments >= 16) && open.exceeds_pool == (segments < 16));
    if (!open.ok) continue;
    for (std::size_t at = prompt; at < ids.size(); at += 4)
      CHECK(pool.CommitDecodeTokens(0, std::span<const int32_t>(ids).subspan(at, 4)).outcome == QsaCommitOutcome::Ok);
  }
}

// FitLimits::keep_context: where the fit of one device lowers --ctx, the split refuses. The other steps stay.
void TestFit() {
  AdmissionMemory memory;
  memory.streams = 8;
  memory.context = 262144;
  const AdmissionTry charge = [](int streams, int context) {
    AdmissionCharge c;
    c.allowed = true;
    c.new_states_bytes = std::uint64_t(streams - 1) * std::uint64_t(context) * 40000;
    c.first_slot_bytes = std::uint64_t(context) * 40000;
    return c;
  };
  memory.new_states_bytes = charge(8, 262144).new_states_bytes;
  memory.first_slot_bytes = charge(8, 262144).first_slot_bytes;
  FitLimits limits;
  limits.min_streams = 2;
  const auto fit = [&](std::uint64_t gib, bool keep) {
    memory.host_free = memory.device_free = AdmissionReserveBytes() + (gib << 30);
    limits.keep_context = keep;
    return FitServeLayout(memory, charge, limits);
  };
  for (const bool keep : {false, true}) {
    CHECK(fit(100, keep).step == FitStep::kRequested);
    const FitLayout fewer = fit(24, keep);
    CHECK(fewer.step == FitStep::kStreams && fewer.context == 262144);
  }
  const FitLayout lower = fit(6, false), kept = fit(6, true);
  CHECK(lower.step == FitStep::kContext && lower.context < 262144);
  CHECK(kept.step == FitStep::kRefused && kept.reason.find("does not lower --ctx") != std::string::npos);
  CHECK(kept.reason.find("262,144") != std::string::npos);
}

}  // namespace

int main() {
  TestSegments();
  TestRefusal();
  TestController();
  TestFit();
  std::puts("split pool: ok");
}
