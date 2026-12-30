// Changed in 2026 by the two-GPU split fork, not by the Crucible authors. See docs/SPLIT.md.
// The standalone plugin uses only the templated EXL3 operations, not the engine's shared grids.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "nemochonk_backend.h"
#include "../layers/numerics.h"
#include "../model/nemochonk/forward.h"

#ifdef __HIPCC__
namespace crucible::nemochonk {
void PlanUmaSession(const ffi::SessionConfig& cfg, int cap, uint64_t need, int reserve_mib, NemoPagedOptions& paged_opts) {
  size_t available=0, total=0;
  HIP_OK(hipMemGetInfo(&available,&total));
  const uint64_t host_avail = AvailableHostMemoryForStart().value_or(0);
  if (!FitsSession(need,cfg.cache_mib,host_avail,available,reserve_mib))
    throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk needs more free memory for these slots and cache");
  if (paged_opts.kv_pool_pages == 0 && paged_opts.kv_pages_per_segment == 0) {
    const uint64_t min_pages = KvPagePool::PagesForTokens(size_t(cap));
    const uint32_t min_ctx_segs = std::clamp<uint32_t>(
        uint32_t((min_pages + kKvDefaultPagesPerSegment - 1) / kKvDefaultPagesPerSegment),
        1u, kKvMaxSegments);
    const uint64_t reserve_bytes = uint64_t(std::max(0, reserve_mib)) << 20;
    const uint64_t cache_bytes = uint64_t(std::max(0, cfg.cache_mib)) << 20;
    const uint64_t fixed_extra = need + cache_bytes + reserve_bytes;
    const uint64_t uma_avail = std::min<uint64_t>(host_avail, available);
    const uint64_t kv_avail = uma_avail > fixed_extra ? (uma_avail - fixed_extra) : 0;
    const uint64_t raw_pages = kv_avail / kNemoPageBudgetBytes;
    const uint64_t max_uma_pages = raw_pages > uint64_t(cfg.slots) ? (raw_pages - uint64_t(cfg.slots)) : 0;
    const uint64_t max_uma_segs = max_uma_pages / kKvDefaultPagesPerSegment;
    if (max_uma_pages < min_pages || max_uma_segs < uint64_t(min_ctx_segs)) {
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk unified KV pool needs more free UMA memory for this context");
    }
    // Phase 2C: Chunked dynamic GPU segments (1024 pages = 402.25 MiB each).
    // An explicit floor can exceed the non-fit target, but never the UMA limit.
    // M2: Always round up target_pages to full segments and guarantee max_segs >= min_ctx_segs.
    const uint64_t target_pages = cfg.fit
        ? std::min<uint64_t>(max_uma_pages, uint64_t(kKvMaxSegments) * kKvDefaultPagesPerSegment)
        : std::min<uint64_t>(std::max<uint64_t>(min_pages * uint64_t(std::max(cfg.slots, 2)),
                                                min_pages + cache_bytes / kNemoPagePayloadBytes),
                             max_uma_pages);
    const uint32_t target_segs = uint32_t((target_pages + kKvDefaultPagesPerSegment - 1) / kKvDefaultPagesPerSegment);
    const uint32_t max_segs = std::clamp<uint32_t>(
        std::min<uint32_t>(std::max(target_segs, cfg.kv_min_segments),
                           uint32_t(std::min<uint64_t>(max_uma_segs, kKvMaxSegments))),
        min_ctx_segs, kKvMaxSegments);
    paged_opts.kv_pages_per_segment = kKvDefaultPagesPerSegment;
    paged_opts.kv_max_segments = max_segs;
    paged_opts.kv_min_segments = std::min(cfg.kv_min_segments ? cfg.kv_min_segments : 1u, max_segs);
  }
}

namespace {
constexpr uint64_t kMib = 1ull << 20;
constexpr uint64_t kSegmentBytes = uint64_t(kKvDefaultPagesPerSegment) * kNemoPagePayloadBytes;

uint32_t SegmentsForContext(int context) {
  return uint32_t((KvPagePool::PagesForTokens(size_t(context)) + kKvDefaultPagesPerSegment - 1) / kKvDefaultPagesPerSegment);
}

static_assert(kSplitStateBytes == kNemoGdpCheckpointBytes && kSplitTailBytes == kNemoPagePayloadBytes);
// Memory that a session of `slots` slots allocates after the engine load, with a K/V pool of `segments`. The counterpart
// of AdditionalReservation: slot 0 exists, and the lookup indices and the conversation cache are host memory.
std::vector<split::Need> SessionNeeds(int context, int slots, bool rebase, bool card_states, uint32_t segments,
                                      int cache_mib) {
  const uint64_t n = uint64_t(slots);
  const uint64_t states = (64 + (n - 1) * 272 + (rebase && n > 1 ? n * 32 : 0)) * kMib + (n + 1) * kNemoPagePayloadBytes;
  return {{"K/V pool", true, segments * kSegmentBytes},
          {"more slots and batch buffers", true, states},
          {"prompt states on the card", true, card_states ? kSplitCardStates * kSplitCardStateBytes : 0},
          {"lookup indices (host)", false, n * (64 * uint64_t(context) + kMib)},
          {"conversation cache (host)", false, uint64_t(cache_mib) * kMib}};
}

uint64_t Sum(const std::vector<split::Need>& needs, bool card) {
  uint64_t bytes = 0;
  for (const auto& need : needs) if (need.card == card) bytes += need.bytes;
  return bytes;
}
}  // namespace

NemoSplit::NemoSplit(const ffi::LoadConfig& cfg) : runtime(split::Runtime::Open()) {
  if (!runtime) return;
  std::string refused;
  const auto refuse = [&](bool bad, const char* what) {
    if (bad) refused += (refused.empty() ? "" : "; ") + std::string(what);
  };
  const auto& options = runtime->options();
  const bool exact = NumericsExact();
  refuse(exact, "CRUCIBLE_EXACT=1");
  if (!exact) {
    const auto trunk = trunk::ParseOption(SwitchText("CRUCIBLE_NEMO_TRUNK"), false);
    refuse(trunk.dir.empty(), "a start without the full-k54 trunk (--trunk DIR)");
    refuse(trunk.native_prefill != trunk::NativePrefill::kAll, "native_prefill other than all");
  }
  refuse(!cfg.dflash_dir.empty(), "--dflash");
  refuse(SwitchText("CRUCIBLE_ABLATE") != nullptr, "CRUCIBLE_ABLATE");
  refuse(SwitchText("CRUCIBLE_ROUTER_BIAS") != nullptr, "CRUCIBLE_ROUTER_BIAS");
  static_assert(kMaxPromptParts == 2);
  for (const std::string& what : NanoKeyRefusals(options)) refuse(true, what.c_str());
  if (!refused.empty())
    throw ffi::Failure(CRUCIBLE_E_CONFIG, "NemoChonk: the two-device split (CRUCIBLE_SPLIT) does not support: " + refused);
  try {
    (void)ParseDraftPolicy(options.draft);  // the network reads it again, after the weights
  } catch (const std::invalid_argument& e) {
    throw ffi::Failure(CRUCIBLE_E_CONFIG, e.what());
  }

  if (!options.hot.empty()) {
    try {
      load.hot = HotExperts::Parse(ReadText(options.hot), options.hot);  // Weights compares it with the checkpoint
    } catch (const std::exception& e) {
      throw ffi::Failure(CRUCIBLE_E_CONFIG, std::string("NemoChonk: ") + e.what());
    }
  }

  load.runtime = runtime.get();
  load.experts_reserve = std::max(load.experts_reserve, uint64_t(std::max(0, cfg.host_reserve_mib)) * kMib);
  // The load knows no slot count. Plan for one slot here; PlanSession checks the rest.
  load.later = SessionNeeds(cfg.context, 1, false, options.card_states, SegmentsForContext(cfg.context), 0);
  // RunLayerPause saves three FP16 rows and up to two FP32 rows of the model width for each prompt position.
  load.later.push_back({"pause stash", true, uint64_t(kPromptRows) * kWidth * (3 * sizeof(uint16_t) + 2 * sizeof(float))});
  const auto experts = SplitExperts::Needs(kPromptRows, std::max(1, options.chunks), bool(load.hot),
                                           options.nlanes, options.own_copies);
  load.later.insert(load.later.end(), experts.begin(), experts.end());
}

void NemoSplit::PlanSession(const ffi::SessionConfig& cfg, int context, int cap, bool rebase, NemoPagedOptions& opts) const {
  if (!cfg.state_dir.empty())
    throw ffi::Failure(CRUCIBLE_E_CONFIG, "NemoChonk: the two-device split (CRUCIBLE_SPLIT) does not support: --state-dir");
  if (cfg.kv_pool_pages || cfg.kv_pages_per_segment || cfg.kv_max_segments)
    throw ffi::Failure(CRUCIBLE_E_CONFIG, "NemoChonk: the two-device split sets the size of the K/V pool itself");
  // The slots share the pool: one context must fit, all of them only if the card has the room. The pool never grows: a
  // growth check would read the memory of the wrong device. A full pool evicts cold pages, then pauses or refuses.
  const uint32_t one = SegmentsForContext(cap), least = std::max(one, cfg.kv_min_segments);
  if (least > kKvMaxSegments)
    throw ffi::Failure(CRUCIBLE_E_REFUSED, "NemoChonk: --ctx exceeds the largest K/V pool");
  auto needs = SessionNeeds(context, cfg.slots, rebase && cfg.slot_resume, runtime->options().card_states, least,
                            cfg.cache_mib);
  split::Room room{0, split::FreeBytes(runtime->Experts()), 0, load.experts_reserve};
  const bool one_device = runtime->Loopback();
  if (one_device) {
    for (auto& need : needs) need.card = false;
  } else {
    room.card_free = split::FreeBytes(split::Runtime::Card());
    room.card_reserve = load.card_reserve;
  }
  if (const auto refusal = split::BudgetRefusal(needs, room); !refusal.empty())
    throw ffi::Failure(CRUCIBLE_E_REFUSED, "NemoChonk: " + std::to_string(cfg.slots) + " slots with room for one context of " +
                                               std::to_string(cap) + " tokens do not fit\n" + refusal);
  const uint64_t spare = one_device ? room.experts_free - room.experts_reserve - Sum(needs, false)
                                    : room.card_free - room.card_reserve - Sum(needs, true);
  // Cold prompt pages may use what the slots leave, up to the budget of the conversation cache.
  const uint64_t cold = uint64_t(cfg.cache_mib) * kMib / kSegmentBytes;
  opts.kv_pages_per_segment = kKvDefaultPagesPerSegment;
  opts.kv_min_segments = opts.kv_max_segments =
      SplitPoolSegments(one, least, cfg.slots, cold, least + spare / kSegmentBytes, kKvMaxSegments);
  std::fprintf(stderr, "NemoChonk split: %s\n",
               SplitPoolText(opts.kv_max_segments, one, cap, cfg.slots, load.hot.count).c_str());
}
}  // namespace crucible::nemochonk
#endif

namespace crucible::ffi {
std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& cfg) {
  if (cfg.context < 1 || cfg.context > nemochonk::kNemoContext)
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,"NemoChonk context outside 1..1048576");
  try {
    crucible::ValidateNumericsSwitches();
    (void)crucible::NumericsExact();
  } catch (const std::invalid_argument& e) {
    throw Failure(CRUCIBLE_E_CONFIG, e.what());
  }
  try {
    return std::make_unique<nemochonk::NemoEngine<nemochonk::Network>>(cfg);
  } catch (const nemochonk::NemoCapacityError& e) {
    throw Failure(CRUCIBLE_E_REFUSED,e.what());
  } catch (const nemochonk::NemoSplitError& e) {
    throw Failure(CRUCIBLE_E_CONFIG, e.what());
  } catch (const nemochonk::NemoAblationError& e) {
    throw Failure(CRUCIBLE_E_CONFIG, std::string("CRUCIBLE_ABLATE error: ") + e.what());
  } catch (const nemochonk::NemoRouterBiasError& e) {
    throw Failure(CRUCIBLE_E_CONFIG, std::string("CRUCIBLE_ROUTER_BIAS error: ") + e.what());
  }
}
}  // namespace crucible::ffi
