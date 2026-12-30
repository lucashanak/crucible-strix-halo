// SPDX-License-Identifier: Apache-2.0
// Prompt spans of a NemoSession and several prompts in one pass. Included by nemochonk_backend.h, after NemoSession.
#pragma once

namespace crucible::nemochonk {

// fuse: a cut on the last full page can be a checkpoint inside the pass.
inline NemoSession::SpanPlan NemoSession::PlanSpan(const Slot& s, int end, bool fuse) const {
  // A resumed chunk can end between the last full page and the upcoming capture frontier.
  // Split on the last full 64-token grid only when disk spill is active; RAM-only sessions
  // already retain exact off-grid prompt checkpoints without a second 72-layer tail pass.
  // Without spill, a branch point at `end` is saved after this span and makes the grid checkpoint redundant.
  const bool exact_mode = NumericsExact();
  SpanPlan plan;
  plan.grid = end - end % int(kKvPageTokens);
  const auto precedes = [grid = plan.grid](int boundary) {
    return boundary > grid && boundary - grid < int(kKvPageTokens);
  };
  plan.capture_grid = paged_ && s.cache.host && !exact_mode && plan.grid > s.cursor &&
      (precedes(int(s.route.safe_prompt_tokens)) || precedes(s.request.cache_prefix_tokens) ||
       precedes(s.request.shared_prefix_tokens)) && ClampCachedTokens(plan.grid, s.images) == plan.grid &&
      !BranchSavedAt(s, end);
  if (paged_ && s.cache.host && !exact_mode && s.request.cache_control != "bypass" && s.cursor < end) {
    plan.splits = PlanPrefillSplits(s.cursor, end, plan.grid, plan.capture_grid, fuse, s.route.safe_prompt_tokens,
                                    s.request.cache_breakpoints, prefill_checkpoint_interval_, s.pool_images, exact_mode,
                                    s.request.cache_control, int(kKvPageTokens));
  }
  return plan;
}

inline void NemoSession::PublishSpan(Slot& s, int span_pos, size_t rows, bool want_mtp) {
  // A routed refresh has no release-time replay. Publish its prompt only
  // after the target and any required draft rows are complete.
  const bool publish = s.request.cache_control == "auto" ||
                       (s.route.Routed() && s.request.cache_control == "refresh");
  if (paged_ && s.pool_seq_opened && publish && size_t(span_pos) < s.route.safe_prompt_tokens &&
      (!draft_ || want_mtp)) {
    const size_t done_tokens = std::min(size_t(span_pos) + rows, s.route.safe_prompt_tokens);
    const size_t done_blocks = done_tokens / kKvPageTokens;
    if (kv_pool_->CanonicalizeCompletedBlocks(s.pool_seq_id, done_blocks) > 0) {
      model_.BindSlotPages(s.index, PageSpan(s.pool_seq_id));
    }
  }
}

// The checkpoint row (0: none) of a pass that reads the rest of this prompt, or nothing if the prompt cannot share a
// pass: it takes other kernels, or more than one pass.
inline std::optional<int> NemoSession::PackCut(const Slot& s) const {
  const int end = int(s.request.ids.size());
  if (!PromptPack::Fits(end - s.cursor) || s.route.Routed() || s.replay || s.reply_tenant || s.request.ablate ||
      !s.images.empty() || s.route.safe_prompt_tokens != size_t(end))
    return {};
  for (const int prefix : {s.request.cache_prefix_tokens, s.request.shared_prefix_tokens})
    if (s.cache.host && s.cursor < prefix && prefix < end) return {};
  const auto splits = PlanSpan(s, end, model_.SupportsMidPassCheckpoint()).splits;
  if (!splits.split_points.empty()) return {};
  return splits.fused_grid_cut;
}

// PrefillOne for several prompts in one pass.
inline void NemoSession::PrefillPack(const std::vector<Slot*>& slots, const std::vector<int>& cuts, Events& out) {
  const auto start = Clock::now();
  std::vector<PackedPrompt> prompts;
  for (auto& other : slots_) if (other.Deferred()) FlushDeferredPromptCapture(other);
  for (size_t i = 0; i < slots.size(); ++i) {
    Slot& s = *slots[i];
    model_.Select(s.index);
    if (!s.cursor) model_.Reset();
    NoteRoute(s, s.cursor, false);
    prompts.push_back({s.index, std::span<const int>(s.request.ids).subspan(size_t(s.cursor)), s.cursor,
                       s.request.max_tokens ? 1 : 0, WantsMtp(s), cuts[i]});
  }
  const auto run = [&] {
    model_.PrefillPack(prompts, [&](size_t i) {
      Slot& s = *slots[i];
      const auto prompt = std::span<const int>(s.request.ids);
      const int end = int(prompt.size());
      const auto plan = PlanSpan(s, end, cuts[i] > 0);
      PublishSpan(s, s.cursor, prompts[i].ids.size(), prompts[i].mtp);
      if (cuts[i]) CaptureMidPass(s, prompt.first(size_t(plan.grid)));
      s.cache.Append(prompts[i].ids);
      s.cache.RememberImages(s.images, size_t(end));
      s.cursor = end;
      MaybeCapturePrefill(s, prompt, end, true, NumericsExact(), plan.capture_grid, plan.grid, plan.splits.end_planned_cut);
      if (s.cache.live && s.request.max_tokens > 1) model_.SavePrompt();
      if (s.request.max_tokens) Emit(s, out, 0);
    });
  };
  if (layer_pause_) model_.WithLayerPause({layer_pause_->every, [&] { RunInterleaveDecode(); }}, run);
  else run();
  const double seconds = std::max(0.0, Seconds(start) - (layer_pause_ ? layer_pause_->decode_seconds : 0.0));
  // Only now: a release may replay the tail of its prompt over the rows of the others.
  for (Slot* s : slots) {
    s->progress.prefill_seconds += seconds;
    Finish(*s, out);
  }
}

inline ffi::Events NemoSession::PrefillPacked(const std::vector<uint64_t>& ids, const std::vector<uint64_t>& decoders, int every,
                                               const ffi::PartCallback& part) {
  const int pack_rows = Info().pack_rows;
  Check(pack_rows > 0, "this session has no packed prompt pass");
  const auto batch = Resolve(ids, false);
  if (!decoders.empty()) {
    Check(every > 0 && part, "interleaved prefill needs a callback and interval");
    (void)Resolve(decoders, true);
  }
  // One launch for each full pack and for each prompt that cannot share a pass. Near a full pool no decode pass fits
  // between the layers. Then the launches stay short, and the decoders run between them.
  const bool inside = decoders.empty() || (model_.SupportsLayerInterleave() && DecodeRoom(decoders.size()));
  struct Launch { std::vector<Slot*> slots; std::vector<int> cuts; int rows = 0; };
  std::vector<Launch> launches;
  size_t open = SIZE_MAX;
  for (size_t i = 0; i < ids.size(); ++i) {
    Slot& s = *batch[i];
    const int rows = int(s.request.ids.size()) - s.cursor;
    const auto cut = PackCut(s);
    if (!cut) {
      launches.push_back({{&s}, {}, rows});
      continue;
    }
    if (open == SIZE_MAX || !inside || launches[open].rows + rows > pack_rows) {
      open = launches.size();
      launches.emplace_back();
    }
    Launch& pack = launches[open];
    pack.slots.push_back(&s);
    pack.cuts.push_back(*cut);
    pack.rows += PromptPack::Panels(rows);
  }
  const PinnedPrompts clear{*this};
  for (size_t i = 0; i < ids.size(); ++i) Pin(*batch[i]);
  // The launches share the decode passes of one prompt chunk: the server keeps output room for no more.
  const int count = int(launches.size());
  const int step = decoders.empty() ? 0 : std::min(every * count, int(kPattern.size()) - 1);
  int left = decoders.empty() ? 0 : NemoInterleavePasses(every), ahead = count;
  LayerPauseState state{decoders, step, 0, 0, 0, part, 0, 0.0};
  return Guard([&] {
    Events out;
    for (const Launch& launch : launches) {
      state.chunk_rows = launch.rows;
      state.passes_left = state.initial_passes = std::min(NemoInterleavePasses(step), (left + ahead - 1) / ahead);
      const int given = state.passes_left;
      --ahead;
      state.decode_seconds = 0;
      if (!decoders.empty() && !inside && !state.live_decoders.empty()) {
        state.prefill_slot_index = launch.slots[0]->index;
        layer_pause_ = &state;
        RunInterleaveDecode(/*always=*/true);
        layer_pause_ = nullptr;
        state.decode_seconds = 0;
      }
      if (inside && !state.live_decoders.empty()) layer_pause_ = &state;
      state.prefill_slot_index = launch.slots[0]->index;
      if (launch.cuts.empty()) PrefillOne(*launch.slots[0], out, launch.rows);
      else PrefillPack(launch.slots, launch.cuts, out);
      layer_pause_ = nullptr;
      left -= given - state.passes_left;
    }
    return out;
  });
}

}  // namespace crucible::nemochonk
