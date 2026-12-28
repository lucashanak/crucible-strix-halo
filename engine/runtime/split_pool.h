// The K/V pool of the Flash-Next two-device split: how many segments one full context takes, and the texts about it.
// No HIP.
#pragma once
#include <cstdint>
#include <string>

namespace crucible {

// Segments that hold one full context of `context` tokens. No spare page: a full context takes PagesForTokens(context)
// pages (QsaUnifiedKvController::OpenRequest and Grow), a row past the last page goes to the slot's overflow page, and
// FitSplitPool holds the overflow pages and the staging page back before it counts segments. A split pool has its final
// size from the start, so the low-water rule (NeedsLowWaterExpand) never asks for more.
constexpr std::uint64_t SplitContextSegments(std::uint64_t context, std::uint32_t pages_per_segment,
                                             std::uint32_t page_tokens) {
  const std::uint64_t tokens = std::uint64_t(pages_per_segment) * page_tokens;
  return (context + tokens - 1) / tokens;
}

// Why the server cannot start with this pool; empty when one full context fits. `card`: segments that fit on the card.
// `limit`: the most segments of a pool.
inline std::string SplitPoolRefusal(std::uint64_t context, std::uint64_t need, std::uint64_t card, std::uint64_t limit) {
  const std::uint64_t have = card < limit ? card : limit;
  if (have >= need) return {};
  return "split K/V pool: one full context of " + std::to_string(context) + " tokens needs " + std::to_string(need) +
         " segments, and " + std::to_string(have) + " are available (" + std::to_string(card) + " fit on the card, " +
         std::to_string(limit) + " is the most of a pool). ";
}

// Why the server cannot start with wide=1; empty when it can. With one lane a launch has nothing to merge.
inline std::string SplitWideRefusal(bool wide, int lanes) {
  if (!wide || lanes >= 2) return {};
  return "CRUCIBLE_SPLIT wide=1 joins the prompt lanes of a launch, and this start has " + std::to_string(lanes) +
         ". Use chunks=2 or more, or leave wide out";
}

// The end of the log line of the pool.
inline std::string SplitPoolContexts(std::uint64_t segments, std::uint64_t need, std::uint64_t context) {
  const std::uint64_t full = segments / need;
  return "room for " + std::to_string(full) + " full context" + (full == 1 ? "" : "s") + " of " + std::to_string(context) +
         " tokens (" + std::to_string(need) + " segments each)";
}

}  // namespace crucible
