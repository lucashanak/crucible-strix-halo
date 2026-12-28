// SPDX-License-Identifier: Apache-2.0
// Several prompts in one pass of the two-device split: definitions of the Network members that know the prompts.
// Included at the end of forward.h, inside __HIPCC__ and before native_prefill_forward.h.
#pragma once
#include "kernels/native_scan_ring.h"

namespace crucible::nemochonk {

// The prompts of the packed pass that runs now. Everything else in a pass works on flat rows.
struct Network::PackState {
  std::span<const PackedPrompt> prompts;
  PromptPack plan;
  std::vector<MidCkptState> mid;  // rows of the pass, not of the prompt
};

// A packed pass exists only for the two-device split. It runs the kernels of a long native pass and nothing else.
inline int Network::PackRows() const {
  const bool native = split_ && !exact_ && !dflash_gpu_ && !route_dump_.Enabled() &&
                      native_prefill_.mode == trunk::NativePrefill::kAll;
  return native ? kPromptRows : 0;
}

// The prompts lie one behind the other, each from a multiple of 128 rows on. Only the recurrent scan, the attention and
// the end of the pass know the prompts; all other kernels treat every row alone. The padding rows between two prompts get
// zeros from both mixers, and no state or K/V page takes them.
inline void Network::PrefillPack(std::span<const PackedPrompt> prompts, const std::function<void(size_t)>& done) {
  Require(PackRows() && !pack_ && !pass_ && !verifying_ && !fork_.Branched() && override_rows_.empty() &&
              ActiveRoutes().empty(), "a packed prompt pass is not possible here");
  std::vector<int> rows;
  uint32_t seen = 0;
  for (const auto& p : prompts) {
    Require(p.slot >= 0 && p.slot < configured_slots_ && slots_[p.slot] && !(seen >> p.slot & 1) && p.pos >= 0 &&
                p.pos + int(p.ids.size()) <= cap_ && p.logits >= 0 && p.logits <= 1 && p.cut >= 0 &&
                p.cut < int(p.ids.size()), "invalid packed prompt");
    seen |= 1u << p.slot;
    rows.push_back(int(p.ids.size()));
  }
  PackState state{prompts, PromptPack(std::move(rows), PackRows()), {}};
  const auto& plan = state.plan;
  std::vector<int> ids(size_t(plan.total), prompts[0].ids[0]);
  for (size_t i = 0; i < prompts.size(); ++i) {
    MaterializeLive(*slots_[prompts[i].slot]);
    std::ranges::copy(prompts[i].ids, ids.begin() + plan.at[i]);
    state.mid.push_back({prompts[i].cut ? plan.at[i] + prompts[i].cut : 0});
  }
  struct Scope {
    Network& net;
    bool prefill = net.prefill_;
    int final_rows = net.final_rows_;
    ~Scope() {
      net.prefill_ = prefill;
      net.final_rows_ = final_rows;
      net.pack_ = nullptr;
      net.hidden_row_ = 0;
      net.mid_ckpt_ = {};
    }
  } scope{*this};
  prefill_ = true;
  final_rows_ = 0;
  mid_ckpt_ = {};
  pack_ = &state;
  Select(prompts[0].slot);
  Target(ids, 0, 0);
  pack_ = nullptr;
  for (size_t i = 0; i < prompts.size(); ++i) {
    const auto& p = prompts[i];
    const int m = int(p.ids.size());
    Select(p.slot);
    hidden_row_ = size_t(plan.at[i]);
    mid_ckpt_ = {p.cut, state.mid[i].copied_layers, false};
    SaveMidPassAnchor(m);
    if (p.logits) {
      Head(a_->hidden + (hidden_row_ + size_t(m) - 1) * kWidth, 1);
      CheckLaunch();
      CheckDevice();
    }
    CommitPath(p.ids, p.pos, p.mtp, m - 1);
    hidden_row_ = 0;
    done(i);
  }
}

// True if a prompt of this pass is longer than the attention can read without the index.
inline bool Network::NeedsIndex(int pos, int m) const {
  if (!pack_) return pos + m > dsa_detail::topk;
  return std::ranges::any_of(pack_->prompts, [](const auto& p) { return p.pos + int(p.ids.size()) > dsa_detail::topk; });
}

// RunNativeGdpScan for prompts first..end-1 of the pack, each with the state and the checkpoint of its slot. `io` starts
// at the first row of prompt `first`.
inline void Network::PackedGdpScan(const RecurrentWeights& w, kernels::GdpRows io, int layer, bool compact, size_t first,
                                   size_t end) {
  SlotState* const slot = slot_;
  const auto& plan = pack_->plan;
  for (size_t i = first; i < end; ++i) {
    slot_ = slots_[pack_->prompts[i].slot].get();
    mid_ckpt_ = pack_->mid[i];
    const int offset = plan.at[i] - plan.at[first];
    const auto rows = compact ? kernels::native_scan::detail::AdvanceGdpIo<true>(io, offset)
                              : kernels::native_scan::detail::AdvanceGdpIo<false>(io, offset);
    RunNativeGdpScan(w, rows, plan.rows[i], layer, compact, /*panel_out=*/true, plan.at[i], /*final_chunk=*/true);
    pack_->mid[i] = mid_ckpt_;
  }
  mid_ckpt_ = {};
  slot_ = slot;
}

}  // namespace crucible::nemochonk
