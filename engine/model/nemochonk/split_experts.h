// SPDX-License-Identifier: Apache-2.0
// The trunk experts on the second device: scratch, tables and both hop channels. All launches are enqueued without a
// host wait. The experts' work runs on the default stream of the experts' device, inside split::DeviceScope.
#pragma once
#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../runtime/fatal.h"
#include "../../split/split.h"
#include "gpu_forward.h"
#include "kernels/native_expert_sparse.h"
#include "split_hot.h"
#include "split_plan.h"
#include "split_route.h"

namespace crucible::nemochonk {

class SplitExperts {
 public:
  // pass_rows: the largest prompt pass (Network::PassRows()). chunks: 1 or 2 parts of a long prompt pass; the
  // runtime's option 0 means 1. More than kMaxPromptParts is a SwitchFatal.
  SplitExperts(split::Runtime&, const SplitTables&, int pass_rows);
  SplitExperts(const SplitExperts&) = delete;
  SplitExperts& operator=(const SplitExperts&) = delete;
  // Scratch of both devices, for split::BudgetRefusal. hot: with hot experts.
  static std::vector<split::Need> Needs(int pass_rows, int chunks, bool hot = false);

  // Decode and verify, 1..kSplitDecodeRows rows. `group` is ExpertWeights::moe_index.
  //   hop = Open(); then Route (the scan or pack kernel sends) or Send (own launch); then Run; card work that does not
  //   need the mixture; Finish. An exception between Open and Finish: Abort (split::AbortGuard).
  split::Hop Open();
  // Arguments for ScanRoute / PackRoute that publish the hop. Enqueue the kernel on the card's default stream BEFORE Run.
  gpu::SplitRouting Route(const split::Hop&, const gpu::Routing&, int m);
  void Send(const split::Hop&, const int* ids, const float* weights, const float* down, int m);
  // Experts' device: receive, W1, activation, W2, mix and norm, send the FP32 rows back.
  void Run(const split::Hop&, int group, int m, ExpertMode);
  // Send and Run of a pass whose hot experts run on the card, on its default stream and beside the other experts. All
  // ten outputs of a row are added on the experts' device. Afterwards as with Run. `scratch`: the card's route tiles.
  bool HasHot(int group, int m) const;  // the pass is wide enough and the layer has hot experts
  void RunHot(const split::Hop&, int group, const int* ids, const float* weights, const float* down, int m,
              gpu::Scratch* scratch);
  // Card, default stream: receive into `mixture` (m x kLatent FP32, row-major) and close the hop.
  void Finish(const split::Hop&, float* mixture, int m);

  // Prompt passes, 1..pass_rows rows. The card buffers belong to this class because the mixer between SendPrompt and
  // FinishPrompt reuses the phase memory of the workspace. One pass is open at a time.
  struct Stage {
    int* ids;           // pass_rows x kTop
    float* weights;     // pass_rows x kTop
    void* rows;         // BF16 [m][kLatent] for kLongPanel, else FP32 [m][kLatent]
    const void* mixture;  // result: BF16 panel (128-row blocks), or FP32 [m][kLatent] for kRows
  };
  Stage PromptStage() const;
  struct Prompt {
    PromptCuts cuts{};  // parts == 0: nothing is open
    std::array<split::Hop, kMaxPromptParts> hop{};
    PromptForm form = PromptForm::kRows;
    int group = -1;
  };
  // The caller has enqueued the kernels that fill ids, weights and rows of PromptStage() on the default stream. Enqueues
  // for every part: DMA out, the experts, DMA back. The stage must not change until FinishPrompt.
  Prompt SendPrompt(int group, int m, PromptForm);
  // The default stream waits for all parts; then PromptStage().mixture is valid for the dense work enqueued after it,
  // until the next SendPrompt. Closes the hops and sets cuts.parts = 0.
  void FinishPrompt(Prompt&);

  split::Runtime& Runtime() const noexcept { return *runtime_; }

 private:
  split::Runtime* runtime_ = nullptr;
  struct State;                   // scratch, stage, channels
  std::shared_ptr<State> state_;  // type-erased, so a TU that only owns the object needs no definition
};

namespace split_detail {

inline void Check(bool ok, const char* what) {
  if (!ok) throw std::logic_error(std::string("Nemochonk split: ") + what);
}

// chunks= of CRUCIBLE_SPLIT. 0: not set.
inline int PromptParts(int chunks) {
  if (chunks < 0 || chunks > kMaxPromptParts)
    SwitchFatal("CRUCIBLE_SPLIT: chunks=" + std::to_string(chunks) + " is not supported by Nemochonk; use 1 to " +
                std::to_string(kMaxPromptParts));
  return std::max(chunks, 1);
}

// Rows of one slot of the prompt channel: the longest part of any pass, in whole blocks of the panel. The FP32 rows of
// the short forms take twice the bytes of a BF16 row.
inline int PromptSlotRows(int pass_rows, int chunks) {
  int rows = 2 * kSplitShortRows;
  for (int m = 1; m <= pass_rows; ++m) {
    const PromptCuts cuts = CutPrompt(m, PromptForm::kLongPanel, chunks);
    for (int p = 0; p < cuts.parts; ++p) rows = std::max(rows, cuts.at[p + 1] - cuts.at[p]);
  }
  return kernels::g64::PanelRows(rows);
}

inline int StageRows(int pass_rows) { return kernels::g64::PanelRows(std::max(pass_rows, 2 * kSplitShortRows)); }

// The experts' device has the phase arena of the workspace, at the same offsets. The phases 5a, 7 and 7b of
// workspace_layout.h prove that the buffers below are disjoint.
using Arena = workspace_layout::ActivePhasePlan;
inline constexpr std::size_t kArenaBytes = Arena::kOffGpuScratch + sizeof(gpu::Scratch);
static_assert(Arena::kOffGpuScratch % alignof(gpu::Scratch) == 0);
static_assert(std::size_t(kSplitDecodeRows) * kTop * kInner * sizeof(float) <= workspace_layout::kMoeExpertMidBudget &&
              std::size_t(kSplitShortRows) * kTop * kInner * sizeof(std::uint16_t) <= workspace_layout::kMoeExpertMidBudget);
static_assert(std::size_t(kSplitShortRows) * kTop * kLatent * sizeof(float) <= Arena::kExpertOutBytes);

static_assert(kHotRowsMax == gpu::kFusedRows);
// Card memory of the hot experts: the mixer uses the workspace at the same time, so W1 and W2 have their own outputs.
inline constexpr std::size_t kHotRoutes = std::size_t(kHotRowsMax) * kTop;
inline constexpr std::size_t kHotMid = kHotRoutes * kInner * sizeof(float), kHotOut = kHotRoutes * kLatent * sizeof(float);
inline constexpr std::size_t kHotScratch = kHotMid + kHotOut + kHotRoutes * sizeof(int) + kMoe * sizeof(HotMask);

}  // namespace split_detail

struct SplitExperts::State {
  struct Hot {
    Hot(split::Runtime& rt, const SplitTables& tables)
        : rows(rt.options().hot_rows ? rt.options().hot_rows : kHotRowsDefault),
          mid(rt.Card(), split_detail::kHotMid),
          out(rt.Card(), split_detail::kHotOut),
          ids(rt.Card(), split_detail::kHotRoutes * sizeof(int), true),
          masks(rt.Card(), kMoe * sizeof(HotMask)),
          outputs(rt, {"nano_hot", kHotBytes, 0, 1, false, true}) {
      split::Upload(rt.Card(), masks.Data(), tables.hot->layer.data(), kMoe * sizeof(HotMask));
      for (int g = 0; g < kMoe; ++g)
        for (const std::uint32_t word : tables.hot->layer[std::size_t(g)].word) used[std::size_t(g)] |= word != 0;
    }
    const int rows;
    std::array<bool, kMoe> used{};
    split::DeviceMemory mid, out, ids, masks;
    // One slot is enough: the card sends the next hop after it has received the mixture of this one.
    split::Channel outputs;
  };
  State(split::Runtime& rt, const SplitTables& remote, int pass)
      : runtime(rt),
        tables(remote),
        pass_rows(pass),
        chunks(split_detail::PromptParts(rt.options().chunks)),
        decode_wire{kSplitDecodeRows},
        prompt_wire{split_detail::PromptSlotRows(pass, chunks)},
        ids(rt.Experts(), std::size_t(prompt_wire.rows) * SplitWire::kIdBytes, true),
        weights(rt.Experts(), std::size_t(prompt_wire.rows) * SplitWire::kWeightBytes, true),
        arena(rt.Experts(), split_detail::kArenaBytes),
        stage_ids(rt.Card(), std::size_t(split_detail::StageRows(pass)) * SplitWire::kIdBytes, true),
        stage_weights(rt.Card(), std::size_t(split_detail::StageRows(pass)) * SplitWire::kWeightBytes, true),
        stage_rows(rt.Card(), std::size_t(split_detail::StageRows(pass)) * SplitWire::kBf16Row),
        stage_mixture(rt.Card(), std::size_t(split_detail::StageRows(pass)) * SplitWire::kBf16Row),
        decode(rt, {"nano_decode", decode_wire.OutBytes(SplitWire::kFp32Row),
                    std::uint32_t(kSplitDecodeRows) * SplitWire::kFp32Row, 1, false}),
        prompt(rt, {"nano_prompt", prompt_wire.OutBytes(SplitWire::kBf16Row),
                    std::uint32_t(prompt_wire.rows) * SplitWire::kBf16Row, chunks, true}) {
    if (tables.hot) hot = std::make_unique<Hot>(rt, tables);
    runtime.OnExperts([&] {
      HIP_OK(kernels::linear::InitActivationTable(Scratch()->activation, Scratch()->dense_activation));
      HIP_OK(hipStreamSynchronize(nullptr));
    });
  }
  State(const State&) = delete;
  State& operator=(const State&) = delete;
  ~State() {
    // An open hop has a waiter without a producer: release it at once, not after the timeout.
    if (decode_open || prompt_open) runtime.Abort("the Nemochonk experts were closed with an open hop");
    runtime.Drain();
  }

  gpu::Scratch* Scratch() const { return arena.As<gpu::Scratch>(split_detail::Arena::kOffGpuScratch); }
  // The expert launches of `m` received rows, on the default stream of the current device. FP32 rows are in `Down()`,
  // BF16 rows in `Rows()`.
  float* Down() const { return arena.As<float>(split_detail::Arena::kOffDown); }
  std::uint16_t* Rows() const { return arena.As<std::uint16_t>(split_detail::Arena::kOffExpertRows); }
  float* Mixture() const { return arena.As<float>(split_detail::Arena::kOffMixture); }

  void Launch(int group, int m, ExpertMode mode) const {
    auto* const scratch = Scratch();
    auto* const mid = arena.As<float>(split_detail::Arena::kOffExpertMid);
    auto* const out = scratch->expert_out;
    const auto table = tables.Group(group);
    const int* const id = ids.As<int>();
    if (mode == ExpertMode::kFused) {
      Fused(table, id, Down(), mid, out, scratch, m);
    } else {
      gpu::Experts(scratch, table, id, Down(), mid, out, m, false, mode == ExpertMode::kPrompt,
                   mode == ExpertMode::kBatched);
    }
    Mix(group, m);
  }
  // The experts of a fused pass on either device. An empty projection adds no block: the grids are those of the
  // integrated pass without its dense half.
  static void Fused(kernels::ExpertTable table, const int* id, const float* down, float* mid, float* out,
                    gpu::Scratch* scratch, int m) {
    gpu::ProjectExperts<6, false>({table, id, down, mid, scratch}, {}, nullptr, m);
    HIP_OK(kernels::PrepareInput(mid, mid, std::size_t(m) * kTop * kInner, true, nullptr));
    gpu::ProjectExperts<5, true>({table, id, mid, out, scratch}, {}, nullptr, m);
  }
  void Mix(int group, int m) const {
    const float* const out = Scratch()->expert_out;
    gpu::MixAndNormalize(Mixture(), out, weights.As<float>(), tables.norm[group], m);
  }
  void LaunchPanel(int group, int m) const {
    auto* const scratch = Scratch();
    HIP_OK(kernels::native_experts::PrefillExpertsAndMixPanel(
        tables.Group(group), ids.As<int>(), weights.As<float>(), tables.norm[group], Down(),
        arena.As<std::uint16_t>(split_detail::Arena::kOffExpertMid), reinterpret_cast<std::uint16_t*>(scratch->expert_out),
        reinterpret_cast<std::uint16_t*>(Mixture()), scratch->activation, scratch->tiles, scratch->perm,
        scratch->ordinal, m, nullptr, Rows(), workspace_layout::kExpertMidSlots, workspace_layout::kExpertTileStep));
  }
  void CheckGroup(int group) const {
    split_detail::Check(group >= 0 && group < kMoe && tables.tables && tables.norm[group], "invalid expert group");
  }

  split::Runtime& runtime;
  const SplitTables tables;
  const int pass_rows, chunks;
  const SplitWire decode_wire, prompt_wire;
  // Experts' device. An id is an address, so the ids start as zeros and only ids are ever written to them.
  split::DeviceMemory ids, weights, arena;
  // Card.
  split::DeviceMemory stage_ids, stage_weights, stage_rows, stage_mixture;
  split::Channel decode, prompt;
  std::unique_ptr<Hot> hot;  // null: no hot experts
  bool decode_open = false, prompt_open = false;
};

inline SplitExperts::SplitExperts(split::Runtime& runtime, const SplitTables& tables, int pass_rows)
    : runtime_(&runtime) {
  split_detail::Check(pass_rows > 0 && pass_rows <= kChunk, "invalid prompt pass size");
  split_detail::Check(tables.tables != nullptr, "the expert tables are missing");
  state_ = std::make_shared<State>(runtime, tables, pass_rows);
}

inline std::vector<split::Need> SplitExperts::Needs(int pass_rows, int chunks, bool hot) {
  split_detail::Check(pass_rows > 0 && pass_rows <= kChunk, "invalid prompt pass size");
  chunks = split_detail::PromptParts(chunks);
  const SplitWire decode{kSplitDecodeRows}, prompt{split_detail::PromptSlotRows(pass_rows, chunks)};
  constexpr std::uint64_t kRoutes = SplitWire::kIdBytes + SplitWire::kWeightBytes;
  const std::uint64_t pinned =
      decode.OutBytes(SplitWire::kFp32Row) + std::uint64_t(decode.rows) * SplitWire::kFp32Row +
      chunks * (prompt.OutBytes(SplitWire::kBf16Row) + std::uint64_t(prompt.rows) * SplitWire::kBf16Row) +
      (hot ? kHotBytes : 0);
  std::vector<split::Need> needs{
      {"prompt stage of the experts", true,
       std::uint64_t(split_detail::StageRows(pass_rows)) * (kRoutes + 2 * SplitWire::kBf16Row)},
      {"expert scratch", false, split_detail::kArenaBytes + prompt.rows * kRoutes},
      {"expert hops (pinned)", false, pinned}};
  if (hot) needs.push_back({"scratch of the hot experts", true, split_detail::kHotScratch});
  return needs;
}

inline split::Hop SplitExperts::Open() {
  split_detail::Check(!state_->decode_open, "a decode hop is already open");
  const split::Hop hop = state_->decode.Begin();
  state_->decode_open = true;
  return hop;
}

inline gpu::SplitRouting SplitExperts::Route(const split::Hop& hop, const gpu::Routing& route, int m) {
  split_detail::Check(m > 0 && m <= gpu::kFusedRows && route.down, "invalid routing of a decode hop");
  auto& s = *state_;
  std::uint8_t* const host = s.decode.Host(hop, split::Way::kOut);
  const SplitWire& wire = s.decode_wire;
  return {{route.router, reinterpret_cast<int*>(host + wire.Ids()), reinterpret_cast<float*>(host + wire.Weights()),
           reinterpret_cast<float*>(host + wire.Rows()), s.decode.Publish(hop, split::Way::kOut, unsigned(m))},
          route.down};
}

inline void SplitExperts::Send(const split::Hop& hop, const int* ids, const float* weights, const float* down, int m) {
  split_detail::Check(m > 0 && m <= kSplitDecodeRows && ids && weights && down, "invalid send of a decode hop");
  auto& s = *state_;
  const SplitWire& wire = s.decode_wire;
  // A Part has no const pointer, because Receive uses it as well. Send only reads.
  s.decode.Send(hop, split::Way::kOut,
                {{const_cast<int*>(ids), wire.Ids(), m * SplitWire::kIdBytes},
                 {const_cast<float*>(weights), wire.Weights(), m * SplitWire::kWeightBytes},
                 {const_cast<float*>(down), wire.Rows(), m * SplitWire::kFp32Row}});
}

inline void SplitExperts::Run(const split::Hop& hop, int group, int m, ExpertMode mode) {
  auto& s = *state_;
  s.CheckGroup(group);
  split_detail::Check(m > 0 && m <= (mode == ExpertMode::kFused ? gpu::kFusedRows : kSplitDecodeRows),
                      "invalid width of a decode hop");
  split::AbortGuard guard(s.runtime, "the expert launches of a decode pass failed");
  const SplitWire& wire = s.decode_wire;
  s.decode.Receive(hop, split::Way::kOut,
                   {{s.ids.As<int>(), wire.Ids(), m * SplitWire::kIdBytes},
                    {s.weights.As<float>(), wire.Weights(), m * SplitWire::kWeightBytes},
                    {s.Down(), wire.Rows(), m * SplitWire::kFp32Row}});
  s.runtime.OnExperts([&] { s.Launch(group, m, mode); });
  s.decode.Send(hop, split::Way::kBack, {{s.Mixture(), 0, m * SplitWire::kFp32Row}});
  guard.Done();
}

inline bool SplitExperts::HasHot(int group, int m) const {
  const auto* const hot = state_->hot.get();
  return hot && m >= hot->rows && m <= kHotRowsMax && group >= 0 && group < kMoe && hot->used[std::size_t(group)];
}

inline void SplitExperts::RunHot(const split::Hop& hop, int group, const int* ids, const float* weights, const float* down,
                                 int m, gpu::Scratch* scratch) {
  using split::Way;
  auto& s = *state_;
  s.CheckGroup(group);
  split_detail::Check(HasHot(group, m) && ids && weights && down && scratch, "invalid hot pass");
  auto& hot = *s.hot;
  split::AbortGuard guard(s.runtime, "the launches of a pass with hot experts failed");
  const SplitWire& wire = s.decode_wire;
  std::uint8_t* const host = s.decode.Host(hop, Way::kOut);
  HIP_OK(gpu::LaunchHotSend({ids, weights, down, hot.masks.As<HotMask>() + group, hot.ids.As<int>(),
                             reinterpret_cast<int*>(host + wire.Ids()), reinterpret_cast<float*>(host + wire.Weights()),
                             reinterpret_cast<float*>(host + wire.Rows()), s.decode.Publish(hop, Way::kOut, unsigned(m))},
                            m));
  // The experts' device gets its launches first: it has the longer part of the work.
  s.decode.Receive(hop, Way::kOut,
                   {{s.ids.As<int>(), wire.Ids(), m * SplitWire::kIdBytes},
                    {s.weights.As<float>(), wire.Weights(), m * SplitWire::kWeightBytes},
                    {s.Down(), wire.Rows(), m * SplitWire::kFp32Row}});
  s.runtime.OnExperts([&] {
    s.Fused(s.tables.Group(group), s.ids.As<int>(), s.Down(), s.arena.As<float>(split_detail::Arena::kOffExpertMid),
            s.Scratch()->expert_out, s.Scratch(), m);
  });

  s.Fused(s.tables.CardGroup(group), hot.ids.As<int>(), down, hot.mid.As<float>(), hot.out.As<float>(), scratch, m);
  const split::Hop outputs = hot.outputs.Begin();
  auto* const rows = reinterpret_cast<std::uint32_t*>(hot.outputs.Host(outputs, Way::kOut));
  HIP_OK(gpu::LaunchHotOutputs(hot.out.As<float>(), hot.ids.As<int>(), rows,
                               hot.outputs.Publish(outputs, Way::kOut, unsigned(m * kTop)), m));
  const split::Gate gate = hot.outputs.Await(outputs, Way::kOut);
  s.runtime.OnExperts([&] {
    HIP_OK(gpu::LaunchHotMerge(s.Scratch()->expert_out, s.ids.As<int>(), rows, gate, m));
    s.Mix(group, m);
  });
  hot.outputs.End(outputs);
  s.decode.Send(hop, Way::kBack, {{s.Mixture(), 0, m * SplitWire::kFp32Row}});
  guard.Done();
}

inline void SplitExperts::Finish(const split::Hop& hop, float* mixture, int m) {
  split_detail::Check(m > 0 && m <= kSplitDecodeRows && mixture, "invalid end of a decode hop");
  auto& s = *state_;
  s.decode.Receive(hop, split::Way::kBack, {{mixture, 0, m * SplitWire::kFp32Row}});
  s.decode.End(hop);
  s.decode_open = false;
}

inline SplitExperts::Stage SplitExperts::PromptStage() const {
  const auto& s = *state_;
  return {s.stage_ids.As<int>(), s.stage_weights.As<float>(), s.stage_rows.Data(), s.stage_mixture.Data()};
}

inline SplitExperts::Prompt SplitExperts::SendPrompt(int group, int m, PromptForm form) {
  auto& s = *state_;
  s.CheckGroup(group);
  split_detail::Check(!s.prompt_open, "a prompt hop is already open");
  split_detail::Check(m > 0 && m <= s.pass_rows, "invalid width of a prompt pass");
  split_detail::Check((form == PromptForm::kLongPanel) == (m > kSplitShortRows),
                      "only a prompt pass of more than 1,024 rows has the long form");
  split_detail::Check(form != PromptForm::kShortPanel || m > 8, "a prompt pass of up to 8 rows has no panel");
  using split::Way;
  Prompt prompt{CutPrompt(m, form, s.chunks), {}, form, group};
  const auto& at = prompt.cuts.at;
  const SplitWire& wire = s.prompt_wire;
  const std::uint32_t out_row = form == PromptForm::kLongPanel ? SplitWire::kBf16Row : SplitWire::kFp32Row;
  void* const rows_in = form == PromptForm::kLongPanel ? static_cast<void*>(s.Rows()) : s.Down();

  split::AbortGuard guard(s.runtime, "the launches of a prompt hop failed");
  s.prompt_open = true;
  // All parts leave the card first, so that the copy of the second part runs beside the experts of the first one.
  for (int p = 0; p < prompt.cuts.parts; ++p) {
    const std::uint32_t first = at[p], n = at[p + 1] - at[p];
    prompt.hop[p] = s.prompt.Begin();
    s.prompt.SendBulk(prompt.hop[p], Way::kOut,
                      {{s.stage_ids.As<int>(std::size_t(first) * SplitWire::kIdBytes), wire.Ids(), n * SplitWire::kIdBytes},
                       {s.stage_weights.As<float>(std::size_t(first) * SplitWire::kWeightBytes), wire.Weights(),
                        n * SplitWire::kWeightBytes},
                       {s.stage_rows.Data() + std::size_t(first) * out_row, wire.Rows(), n * out_row}});
  }
  for (int p = 0; p < prompt.cuts.parts; ++p) {
    const split::Hop& hop = prompt.hop[p];
    const int first = at[p], n = at[p + 1] - at[p];
    s.prompt.ReceiveBulk(hop, Way::kOut,
                         {{s.ids.As<int>(), wire.Ids(), n * SplitWire::kIdBytes},
                          {s.weights.As<float>(), wire.Weights(), n * SplitWire::kWeightBytes},
                          {rows_in, wire.Rows(), n * out_row}});
    s.runtime.OnExperts([&] {
      if (form == PromptForm::kRows) s.Launch(group, n, ExpertMode::kPrompt);
      else s.LaunchPanel(group, n);
    });
    // A part starts at a block of the panel, so its panel is a contiguous range of the panel of the pass.
    const std::uint32_t back = form == PromptForm::kRows ? n * SplitWire::kFp32Row
                                                         : kernels::g64::PanelRows(n) * SplitWire::kBf16Row;
    s.prompt.SendBulk(hop, Way::kBack, {{s.Mixture(), 0, back}});
    s.prompt.ReceiveBulk(hop, Way::kBack,
                         {{s.stage_mixture.Data() + std::size_t(first) * SplitWire::kBf16Row, 0, back}});
  }
  guard.Done();
  return prompt;
}

inline void SplitExperts::FinishPrompt(Prompt& prompt) {
  auto& s = *state_;
  split_detail::Check(s.prompt_open && prompt.cuts.parts > 0, "no prompt hop is open");
  split::AbortGuard guard(s.runtime, "the end of a prompt hop failed");
  for (int p = 0; p < prompt.cuts.parts; ++p) {
    s.prompt.Join(prompt.hop[p]);
    s.prompt.End(prompt.hop[p]);
  }
  prompt.cuts.parts = 0;
  s.prompt_open = false;
  guard.Done();
}

}  // namespace crucible::nemochonk
