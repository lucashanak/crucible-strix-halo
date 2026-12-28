// SPDX-License-Identifier: Apache-2.0
// The hops of the prompt passes: slots, offsets and events, without the kernels of the experts. tests/split runs this
// file against a fake HIP.
#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "../../split/split.h"
#include "prompt_lanes.h"

namespace crucible::nemochonk {

struct PromptHop {
  PromptCuts cuts{};  // parts == 0: nothing is open
  std::array<split::Hop, kMaxPromptParts> hop{};
  PromptForm form = PromptForm::kRows;
  int group = -1;
  int first = 0;  // first row of the lane in the stage
};

class PromptHops {
 public:
  // Not owned. The stage is on the card and holds a whole pass; the inputs and `mixture` are on the experts' device and
  // hold one hop.
  struct Memory {
    std::uint8_t *stage_ids, *stage_weights, *stage_rows, *stage_mixture;
    std::uint8_t *ids, *weights, *bf16_rows, *fp32_rows, *mixture;
  };
  PromptHops(split::Runtime& runtime, const SplitWire& wire, int pass_rows, int chunks, int lanes, const Memory& memory)
      : runtime_(runtime), wire_(wire), pass_rows_(pass_rows), chunks_(chunks), lanes_(std::max(lanes, 1)), at_(memory),
        channel_(runtime, {"nano_prompt", wire.OutBytes(SplitWire::kBf16Row), std::uint32_t(wire.rows) * SplitWire::kBf16Row,
                           PromptSlots(chunks, lanes), true}) {}

  // Rows first..first+m-1 of the stage. `launch(rows)`: the experts of one part, from the inputs to `mixture`.
  template <class Launch>
  PromptHop Send(int group, int first, int m, PromptForm form, split::HopNote note, Launch&& launch) {
    Check(open_ < lanes_, "a prompt hop is already open");
    Check(first >= 0 && first % PromptPack::kPanel == 0 && m > 0 && m <= pass_rows_ - first, "invalid rows of a prompt pass");
    Check((form == PromptForm::kLongPanel) == (m > kSplitShortRows),
          "only a prompt pass of more than 1,024 rows has the long form");
    Check(form != PromptForm::kShortPanel || m > 8, "a prompt pass of up to 8 rows has no panel");
    Check(first == 0 || form == PromptForm::kLongPanel, "a lane needs the long form");
    using split::Way;
    PromptHop prompt{CutPrompt(m, form, chunks_), {}, form, group, first};
    const auto& at = prompt.cuts.at;
    const std::uint32_t out_row = form == PromptForm::kLongPanel ? SplitWire::kBf16Row : SplitWire::kFp32Row;
    std::uint8_t* const rows_in = form == PromptForm::kLongPanel ? at_.bf16_rows : at_.fp32_rows;

    split::AbortGuard guard(runtime_, "the launches of a prompt hop failed");
    ++open_;
    // All parts leave the card first, so that the copy of the second part runs beside the experts of the first one.
    for (int p = 0; p < prompt.cuts.parts; ++p) {
      const std::size_t row = std::size_t(first + at[p]);
      const std::uint32_t n = at[p + 1] - at[p];
      prompt.hop[p] = channel_.Begin(note);
      channel_.SendBulk(prompt.hop[p], Way::kOut,
                        {{at_.stage_ids + row * SplitWire::kIdBytes, wire_.Ids(), n * SplitWire::kIdBytes},
                         {at_.stage_weights + row * SplitWire::kWeightBytes, wire_.Weights(), n * SplitWire::kWeightBytes},
                         {at_.stage_rows + row * out_row, wire_.Rows(), n * out_row}});
    }
    for (int p = 0; p < prompt.cuts.parts; ++p) {
      const split::Hop& hop = prompt.hop[p];
      const std::size_t row = std::size_t(first + at[p]);
      const int n = at[p + 1] - at[p];
      channel_.ReceiveBulk(hop, Way::kOut,
                           {{at_.ids, wire_.Ids(), n * SplitWire::kIdBytes},
                            {at_.weights, wire_.Weights(), n * SplitWire::kWeightBytes},
                            {rows_in, wire_.Rows(), n * out_row}});
      runtime_.OnExperts([&] { launch(n); });
      // A part starts at a block of the panel, so its panel is a contiguous range of the panel of the pass.
      const std::uint32_t back = form == PromptForm::kRows ? n * SplitWire::kFp32Row
                                                           : PromptPack::Panels(n) * SplitWire::kBf16Row;
      channel_.SendBulk(hop, Way::kBack, {{at_.mixture, 0, back}});
      channel_.ReceiveBulk(hop, Way::kBack, {{at_.stage_mixture + row * SplitWire::kBf16Row, 0, back}});
    }
    guard.Done();
    return prompt;
  }

  void Finish(PromptHop& prompt) {
    Check(open_ > 0 && prompt.cuts.parts > 0, "no prompt hop is open");
    split::AbortGuard guard(runtime_, "the end of a prompt hop failed");
    for (int p = 0; p < prompt.cuts.parts; ++p) {
      channel_.Join(prompt.hop[p]);
      channel_.End(prompt.hop[p]);
    }
    prompt.cuts.parts = 0;
    --open_;
    guard.Done();
  }

  // copies=own: see split::Channel::Claim. Before the first card copy of a launch in lanes.
  void Claim() { channel_.Claim(); }
  int Open() const noexcept { return open_; }  // hops between Send and Finish, at most one a lane

 private:
  static void Check(bool ok, const char* what) {
    if (!ok) throw std::logic_error(std::string("Nemochonk split: ") + what);
  }
  split::Runtime& runtime_;
  const SplitWire wire_;
  const int pass_rows_, chunks_, lanes_;
  const Memory at_;
  split::Channel channel_;
  int open_ = 0;
};

}  // namespace crucible::nemochonk
