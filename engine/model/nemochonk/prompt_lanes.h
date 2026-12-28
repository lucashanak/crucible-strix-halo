// SPDX-License-Identifier: Apache-2.0
// Two lanes of one prompt launch of the two-device split (nlanes=2 of CRUCIBLE_SPLIT): the cut, the place of a lane in
// the arrays of the workspace, the mid-pass checkpoint and the launch order. Host only, no HIP. The launches are in
// split_lanes.h.
//
// A launch of m rows is cut at row b, a multiple of 128. While the experts' device computes one lane, the card computes
// and copies the other. A block of a lane goes from one wait for the experts to the next. The blocks run in the order
// A0 B0 A1 B1 ..., so all scratch of a block is free again when the other lane starts. Lane B finds the recurrent
// state and the K/V rows of lane A, because its mixer of a layer runs after that of lane A on the same stream.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "schema.h"
#include "split_plan.h"

namespace crucible::nemochonk {

inline constexpr int kMaxPromptLanes = 2;
// Below 4,096 rows the index keys of the attention take another kernel (native_prefill.h).
inline constexpr int kMinLaneRows = PromptPack::kLongRows;

// The first row of lane B, 0: the launch runs as one. `prompt` is the first prompt of lane B in a pack.
struct LaneCut {
  int row = 0;
  std::size_t prompt = 0;
  constexpr explicit operator bool() const { return row > 0; }
};
// One prompt. Rounds down, so every launch of 8,192 rows or more gives two lanes of at least 4,096.
constexpr LaneCut CutLanes(int m) {
  if (m < 2 * kMinLaneRows) return {};
  return {m / 2 / PromptPack::kPanel * PromptPack::kPanel, 0};
}
// Several prompts: the start of a prompt that is nearest to the middle. Lane A keeps the padding before it.
inline LaneCut CutLanes(const PromptPack& pack) {
  LaneCut best;
  const auto off = [&](int row) { return std::abs(2 * row - pack.total); };
  for (std::size_t i = 1; i < pack.at.size(); ++i) {
    const int row = pack.at[i];
    if (row < kMinLaneRows || pack.total - row < kMinLaneRows) continue;
    if (!best || off(row) < off(best.row)) best = {row, i};
  }
  return best;
}

// Prompts first..end-1 of a pack as a pack of their own, with rows that count from the first of them.
inline PromptPack LanePack(const PromptPack& pack, std::size_t first, std::size_t end) {
  if (first >= end || end > pack.rows.size()) throw std::logic_error("NemoChonk: a lane without a prompt");
  return PromptPack({pack.rows.begin() + std::ptrdiff_t(first), pack.rows.begin() + std::ptrdiff_t(end)}, kPromptRows);
}

// What must hold for a launch in lanes. Otherwise it runs as one, with the launches of a build without lanes.
struct LaneGate {
  bool key = false;           // nlanes=2
  bool prompt = false;        // a prompt pass, not exact, not packed decode, no verify, no fork
  bool native = false;        // the BF16 and MXFP8 kernels of a long prompt pass
  bool experts_away = false;  // no trunk layer keeps its experts on the card
  bool pause = false;         // decode passes run between the layers
  bool dump = false;          // the route dump, a profile, taps of a drafter: they need whole layers
  constexpr bool Open() const { return key && !Closed(); }
  // Why a launch with the key runs as one; null: the gate is open.
  constexpr const char* Closed() const {
    return pause           ? "decode passes run between its layers"
           : dump          ? "a route dump, profile or drafter reads whole layers"
           : !experts_away ? "a trunk layer keeps its experts on the card"
           : !prompt       ? "it is not a plain prompt pass"
           : !native       ? "it does not use the BF16 and MXFP8 kernels"
                           : nullptr;
  }
};

// The row of the mid-pass checkpoint (0: none) as lane A (0) or B (1) counts it. A checkpoint at the cut belongs to lane
// A, whose last row is the last one before it.
constexpr int LaneCheckpoint(int row, int cut, int lane) {
  if (row <= 0) return 0;
  return lane == 0 ? (row <= cut ? row : 0) : (row > cut ? row - cut : 0);
}
// The `final_chunk` of RunNativeGdpScan for the last chunk of a lane. Lane A of one prompt is not the end of the prompt:
// the scan must then save a checkpoint at its last row, as it does for a chunk in the middle of a launch.
constexpr bool LaneEndsPrompt(int lane, bool pack) { return pack || lane != 0; }

// The attention reads the keys as a stream from 16,384 tokens on. All rows of a launch take one path, so a lane decides
// with the position of its launch, but with the context of its own rows.
constexpr bool StreamedAttention(int launch_pos, int context, int window) {
  return launch_pos >= window && context > window;
}

// First elements of the rows from `base` on. x, shortcut and update hold FP32 rows, or BF16 rows in the first half of the
// same range. The streams are three BF16 rows for each row.
struct LaneOffset {
  int base = 0;
  constexpr std::size_t Floats() const { return std::size_t(base) * kWidth; }
  constexpr std::size_t Streams() const { return std::size_t(base) * 3 * kWidth; }
  // x at the join: the BF16 panels of the whole launch without a gap.
  constexpr std::size_t JoinedPanel() const { return std::size_t(base) * kWidth; }
};

// True if a hop of any lane is open.
template <class Lanes>
constexpr bool LaneHopOpen(const Lanes& lanes) {
  return std::ranges::any_of(lanes, [](const auto& lane) { return lane.hop.cuts.parts != 0; });
}

// The part of an expert layer of a prompt pass. A lane leaves it at the wait for the second device and comes back after
// the other lane had its turn.
enum class MixturePart { kWhole, kBeforeWait, kAfterWait };

// The launches of the lanes, from layer 0 to the wide read of the first layer after the last experts. Returns that layer.
//   Enter(lane)           the state of this lane becomes that of the network
//   Receive(i)            waits for the experts of layer i, then `up`
//   Layer(i)              the wide read, the routes of layer i+1 if they start here, and the mixer or the dense layer. For
//                         an expert layer only the part before the wait
//   JoinWide(i)           the wide read of layer i into the panels of the whole launch
template <class Ops>
std::size_t RunLaneBlocks(std::string_view pattern, int lanes, Ops&& ops) {
  const std::size_t last = pattern.rfind('E');
  if (last == pattern.npos || last + 1 >= pattern.size()) throw std::logic_error("NemoChonk: no layer to join the lanes");
  std::size_t from = 0;  // first layer of the block; above 0 the expert layer before it is still open
  for (std::size_t to = pattern.find('E'); to != pattern.npos; to = pattern.find('E', to + 1)) {
    for (int lane = 0; lane < lanes; ++lane) {
      ops.Enter(lane);
      if (from) ops.Receive(from - 1);
      for (std::size_t i = from; i <= to; ++i) ops.Layer(i);
    }
    from = to + 1;
  }
  for (int lane = 0; lane < lanes; ++lane) {
    ops.Enter(lane);
    ops.Receive(last);
    ops.JoinWide(last + 1);
  }
  return last + 1;
}

// What the server log says about the lanes.
struct PromptLaneCount {
  std::uint64_t launches = 0, rows = 0;  // in two lanes
  std::uint64_t whole = 0;               // with nlanes=2: prompt launches of 8,192 rows or more that ran as one
  // The log gives the first reason, so a key without effect does not stay silent.
  void Whole(int m, const char* why) {
    if (!whole++) std::fprintf(stderr, "NemoChonk split: a prompt launch of %d rows runs as one: %s\n", m, why);
  }
  ~PromptLaneCount() {
    if (launches || whole)
      std::fprintf(stderr, "NemoChonk split: prompt lanes: %llu launches in two lanes (%llu rows), %llu of 8,192 rows or more as one\n",
                   static_cast<unsigned long long>(launches), static_cast<unsigned long long>(rows),
                   static_cast<unsigned long long>(whole));
  }
};

// ---- Sizes of the prompt channel.

// Rows of one slot: the longest part of any pass, in whole blocks of the panel. The FP32 rows of the short forms take
// twice the bytes of a BF16 row. With lanes a slot still takes a full pass, because most launches run as one.
inline int PromptSlotRows(int pass_rows, int chunks) {
  int rows = 2 * kSplitShortRows;
  for (int m = 1; m <= pass_rows; ++m) {
    const PromptCuts cuts = CutPrompt(m, PromptForm::kLongPanel, chunks);
    for (int p = 0; p < cuts.parts; ++p) rows = std::max(rows, cuts.at[p + 1] - cuts.at[p]);
  }
  return PromptPack::Panels(rows);
}
constexpr int PromptSlots(int chunks, int lanes) { return std::max({chunks, lanes, 1}); }
// Pinned bytes of the channel.
constexpr std::uint64_t PromptSlotBytes(const SplitWire& wire, int slots) {
  return std::uint64_t(slots) *
         (wire.OutBytes(SplitWire::kBf16Row) + std::uint64_t(wire.rows) * SplitWire::kBf16Row);
}

// Pinned memory of both hop channels and scratch of the card that depend on the keys, for split::BudgetRefusal.
inline std::uint64_t HopBytes(const SplitWire& decode, const SplitWire& prompt, int chunks, int lanes, bool hot) {
  return decode.OutBytes(SplitWire::kFp32Row) + std::uint64_t(decode.rows) * SplitWire::kFp32Row +
         PromptSlotBytes(prompt, PromptSlots(chunks, lanes)) + (hot ? kHotBytes : 0);
}
// claim: bytes of both copies of split::Channel::Claim.
inline std::vector<split::Need> HopNeeds(int pass_rows, int chunks, int lanes, bool hot, bool own_copies, std::uint64_t claim) {
  std::vector<split::Need> needs{
      {"expert hops (pinned)", false,
       HopBytes(SplitWire{kSplitDecodeRows}, SplitWire{PromptSlotRows(pass_rows, chunks)}, chunks, lanes, hot)}};
  if (own_copies) needs.push_back({"copy engines of the prompt lanes", true, claim});
  return needs;
}

}  // namespace crucible::nemochonk
