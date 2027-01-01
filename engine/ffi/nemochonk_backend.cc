// Changed in 2026 by the two-GPU split fork, not by the Crucible authors. See docs/SPLIT.md.
// The standalone plugin uses only the templated EXL3 operations, not the engine's shared grids.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "nemochonk_backend.h"
#include "../layers/numerics.h"
#include "../model/nemochonk/forward.h"
#include "../model/nemochonk/flash_forward.h"
#ifdef __HIPCC__
#include "../model/nemochonk/flash_gpu.h"
#endif

#ifdef __HIPCC__
namespace crucible::nemochonk {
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

NemoSplit::NemoSplit(const ffi::LoadConfig& cfg, bool flash) : runtime(split::Runtime::Open()) {
  if (!runtime) return;
  if (flash) throw ffi::Failure(CRUCIBLE_E_CONFIG, "NemoChonk Flash does not support the two-device split (CRUCIBLE_SPLIT)");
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
    // Nano ships its own consolidated index. An unrelated config.json must
    // not redirect a Nano checkpoint to the Flash loader.
    if (std::filesystem::is_regular_file(cfg.checkpoint+"/model.safetensors.index.json") &&
        !std::filesystem::is_regular_file(cfg.checkpoint+"/consolidated.safetensors.index.json")) {
#ifdef __HIPCC__
      using Flash = nemochonk::flash::Decoder<nemochonk::flash::Gpu,nemochonk::flash::GpuExecution>;
#else
      using Flash = nemochonk::flash::Decoder<nemochonk::flash::Host>;
#endif
      return std::make_unique<nemochonk::NemoEngine<Flash,true>>(cfg);
    }
    if (!cfg.mtp_file.empty() || !cfg.vision_tower.empty())
      throw Failure(CRUCIBLE_E_CONFIG,"--mtp and --vision-tower require NemoChonk Flash");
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
