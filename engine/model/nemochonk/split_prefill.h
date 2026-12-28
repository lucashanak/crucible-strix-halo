// SPDX-License-Identifier: Apache-2.0
// Prompt passes with the experts on the second device: definitions of Network::SplitPromptRoute and
// Network::SplitPromptFinish. Included at the end of forward.h, inside __HIPCC__.
//
// Helpers go into struct SplitPrefillOps, which is a friend of Network, so they need no declaration in forward.h.
//
// Order of one MoE layer, all on the card's default stream except the hop:
//   layer i, before the mixer   down, gate, routes -> stage; SendPrompt (the experts start)
//   layer i                     the mixer
//   layer i+1, NativeMixture    shared expert, expansion of `up`; SplitPromptFinish (the stream waits); up
// Memory before the mixer: NativeWide has written a_->x, a_->shortcut and, for a fused DSA layer, gpu.prepared. The
// route kernels then read a_->shortcut as a panel and leave gpu.prepared alone. For FP32 shortcut rows gpu.prepared
// holds nothing and is their scratch. The held wide update is in a_->update, which they do not touch.
// gpu::ProjectLossless uses no scratch at all for 8 rows or fewer, the only row counts that take it here.
#pragma once
#include <stdexcept>

namespace crucible::nemochonk {

// The scratch of the route kernels ends before gpu.prepared, where a fused DSA layer keeps its input.
static_assert(Workspace::P::kOffDown + Workspace::P::kDownBytes <= Workspace::P::kOffRouting &&
              Workspace::P::kOffRouting + Workspace::P::kRoutingBytes <= Workspace::P::kOffPrepared);
static_assert(kSplitShortRows == kernels::linear::kShortPass);
// FP32 rows of a short pass fit into the BF16 rows of a full stage.
static_assert(size_t(kSplitShortRows) * SplitWire::kFp32Row <= size_t(kPromptRows) * SplitWire::kBf16Row);

inline PromptForm SplitPrefillOps::Form(const Network& n, int m) {
  if (FastExperts(n, m)) return m > kSplitShortRows ? PromptForm::kLongPanel : PromptForm::kShortPanel;
  // The integrated engine runs these passes with RoutedMixture. The experts' device has no counterpart.
  if (n.DynamicRouted(m) || m * kTop > workspace_layout::kRoutedSlots)
    throw std::logic_error("NemoChonk: this prompt pass has no two-device path (routes of mixed width or bias, or "
                           "too many rows without the BF16 expert kernels)");
  return PromptForm::kRows;
}

inline void Network::SplitPromptRoute(const ExpertWeights& next, int m, bool shortcut_panel) {
  if (!split_ || exact_ || pass_ || !prefill_ || lane_->hop.cuts.parts != 0)
    throw std::logic_error("NemoChonk: a prompt hop opened outside a prompt pass or before the last one was closed");
  if (!RemoteExperts(next)) return;  // local=N: NativeMixture runs this layer as on one device
  const PromptForm form = SplitPrefillOps::Form(*this, m);
  const float* const bias = UniformBiasPtr(next, m, false);
  const SplitExperts::Stage stage = split_->PromptStage(lane_->base);
  auto* prof = native_prefill_.profile;
  if (form == PromptForm::kLongPanel) {
    SplitPrefillOps::DownAndGate(*this, next, m, shortcut_panel, a_->down, a_->routing);
    native_prefill_detail::EventTimer tm(prof ? &prof->other_ms : nullptr);
    HIP_OK(kernels::native_route::Launch(a_->routing, bias, a_->down, stage.ids, stage.weights,
                                         static_cast<uint16_t*>(stage.rows), m));
  } else {
    // RouteAndPrepare rewrites the rows in place, so they can go to the stage at once.
    auto* const rows = static_cast<float*>(stage.rows);
    SplitPrefillOps::DownAndGate(*this, next, m, shortcut_panel, rows, a_->routing);
    native_prefill_detail::EventTimer tm(prof ? &prof->other_ms : nullptr);
    gpu::RouteAndPrepare(stage.ids, stage.weights, a_->routing, bias, rows, m);
  }

  split::AbortGuard guard(split_->Runtime(), "a prompt hop failed while it was sent");
  lane_->hop = split_->SendPrompt(next.moe_index, m, form, lane_->base, lane_->note);
  if (RouteDumpActive()) {
    // The dump reads a_->indices. It waits for the card, so a run with a dump has less overlap.
    Buffer::Copy(a_->indices, stage.ids, size_t(m) * kTop * sizeof(int));
    DumpGpuIndices(next.moe_index, m, false);
    CheckDevice();
  }
  guard.Done();
}

inline const void* Network::SplitPromptFinish(const ExpertWeights& w, int m, bool* panel) {
  if (!split_) throw std::logic_error("NemoChonk: a prompt hop without a second device");
  split::AbortGuard guard(split_->Runtime(), "a prompt hop failed while it was received");
  PromptHop& hop = lane_->hop;
  const auto& cuts = hop.cuts;
  if (cuts.parts < 1 || cuts.at[size_t(cuts.parts)] != m || hop.group != w.moe_index ||
      hop.first != lane_->base)
    throw std::logic_error("NemoChonk: the open prompt hop does not belong to this expert layer");
  if (panel) *panel = hop.form != PromptForm::kRows;
  split_->FinishPrompt(hop);
  guard.Done();
  return split_->PromptStage(lane_->base).mixture;
}

}  // namespace crucible::nemochonk
