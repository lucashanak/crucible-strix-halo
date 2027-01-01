// SPDX-License-Identifier: Apache-2.0
// A prompt launch in two lanes: definitions of Network::PlanPromptLanes and Network::RunPromptLanes. Included at the end
// of forward.h, inside __HIPCC__. The order of the launches and the reasons are in prompt_lanes.h.
#pragma once

namespace crucible::nemochonk {

// Where to cut this launch. Below 4,096 rows a side, beside decode passes and with any tool that looks at whole layers,
// the launch runs as one.
inline LaneCut Network::PlanPromptLanes(int m) {
  if (!split_ || m < 2 * kMinLaneRows) return {};
  const auto& options = split_->Runtime().options();
  if (options.nlanes < 2) return {};
  LaneGate gate;
  gate.key = true;
  gate.prompt = prefill_ && !exact_ && !pass_ && !verifying_ && !dflash_wide_verify_ && !fork_.Branched();
  gate.native = native_prefill_.mode == trunk::NativePrefill::kAll && UseNativeBf16(m) && UseNativeMx8(m) &&
                native_prefill_.mx8_tile_min <= kMinLaneRows && !DynamicRouted(m) && !ablation_active_ &&
                SplitPrefillOps::FastExperts(*this, m);
  gate.experts_away = options.card_layers == 0;
  gate.pause = bool(Pause().run);
  gate.dump = RouteDumpActive() || route_dump_.Enabled() || native_prefill_.profile || dflash_gpu_;
  const LaneCut cut = !gate.Open() ? LaneCut{} : pack_ ? CutLanes(pack_->plan) : CutLanes(m);
  if (!cut && prefill_)
    lane_count_.Whole(m, gate.Closed() ? gate.Closed() : "no prompt of the pack starts with 4,096 rows on each side");
  return cut;
}

struct Network::LaneOps {
  Network& net;
  int pos;  // of the launch
  std::array<kernels::native_wide::WideOutLayout, kMaxPromptLanes> joined{};
  using Fmt = kernels::native_wide::BufFormat;

  void Enter(int index) { net.EnterLane(net.lanes_[size_t(index)]); }
  void Receive(size_t i) {
    PromptLane& lane = *net.lane_;
    net.NativeMixture(net.plan_.layers[i].experts, lane.rows, lane.shortcut_panel, false, &lane.update_fmt,
                      MixturePart::kAfterWait);
  }
  // The body of the layer loop of Target, for a native prompt pass.
  void Layer(size_t i) {
    PromptLane& lane = *net.lane_;
    const auto& l = net.plan_.layers[i];
    const int m = lane.rows;
    const auto wr = net.Wide(net.X(), l.first, l.shortcut, m, i, true, lane.update_fmt, pos + lane.base, &lane.held);
    const bool panel = wr.x == Fmt::kPanelRaw, prepared = wr.x == Fmt::kPanelPrepared;
    if (l.shortcut.read) lane.shortcut_panel = wr.shortcut == Fmt::kPanelRaw;
    lane.update_fmt = Fmt::kFp32;
    if (l.shortcut.read) net.SplitPromptRoute(net.plan_.layers[i + 1].experts, m, lane.shortcut_panel);
    switch (kPattern[i]) {
      case 'M': net.Recurrent(l.recurrent, m, l.index, panel, &lane.update_fmt, 0); break;
      case '*': net.Attention(l.attention, m, pos + lane.base, l.index, nullptr, wr, &lane.update_fmt); break;
      case '-': net.Dense(l.dense, m, prepared, &lane.update_fmt); break;
      case 'E':
        net.NativeMixture(l.experts, m, lane.shortcut_panel, prepared, &lane.update_fmt, MixturePart::kBeforeWait);
        break;
    }
  }
  void JoinWide(size_t i) {
    PromptLane& lane = *net.lane_;
    const auto& l = net.plan_.layers[i];
    Require(!l.shortcut.read && !LaneHopOpen(std::span(&lane, 1)), "the lanes cannot join here");
    // BF16 panels take half the room of FP32 rows. So lane A ends before the target of lane B, and lane B has read its old x.
    auto* const x = reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(net.a_->x) + LaneOffset{lane.base}.JoinedPanel());
    joined[size_t(lane.index)] = net.Wide(x, l.first, l.shortcut, lane.rows, i, true, lane.update_fmt, pos + lane.base,
                                          &lane.held);
  }
};

// Layers 0 to 67 in two lanes, and the wide read of layer 68 for all rows. Returns 68, the layer where Target goes on with
// the whole launch, and what the wide read left for it.
inline size_t Network::RunPromptLanes(LaneCut cut, int m, int pos, kernels::native_wide::WideOutLayout* joined) {
  PackState* const pack = pack_;
  const MidCkptState mid = mid_ckpt_;
  Require(cut && cut.row % PromptPack::kPanel == 0 && m - cut.row >= kMinLaneRows && !HopOpen() && lane_ == &lanes_[0] &&
              mid.copied_layers == 0, "invalid lanes of a prompt launch");

  // Back to the launch as one, also on an exception. The hops stay as they are: OpenHopGuard must see them.
  struct Scope {
    Network& net;
    PackState* pack;
    MidCkptState mid;
    ~Scope() {
      net.lane_ = &net.lanes_[0];
      net.pack_ = pack;
      net.mid_ckpt_ = mid;
      for (PromptLane& lane : net.lanes_) {
        PromptHop hop = lane.hop;
        lane = {};
        lane.hop = hop;
      }
    }
  } scope{*this, pack, mid};

  std::array<std::optional<PackState>, kMaxPromptLanes> packs;
  for (int k = 0; k < kMaxPromptLanes; ++k) {
    PromptLane& lane = lanes_[size_t(k)];
    lane.index = k;
    lane.base = k ? cut.row : 0;
    lane.rows = k ? m - cut.row : cut.row;  // lane A of a pack with the padding after its last prompt
    lane.launch_end = pos + m;
    lane.ends_prompt = LaneEndsPrompt(k, pack != nullptr);
    lane.note = {unsigned(k + 1), 1};
    lane.mid.row = LaneCheckpoint(mid.row, cut.row, k);
    if (!pack) continue;
    const size_t first = k ? cut.prompt : 0, end = k ? pack->prompts.size() : cut.prompt;
    packs[size_t(k)].emplace(PackState{pack->prompts.subspan(first, end - first), LanePack(pack->plan, first, end), {}});
    for (size_t i = first; i < end; ++i)
      packs[size_t(k)]->mid.push_back({pack->mid[i].row ? pack->mid[i].row - lane.base : 0});
    lane.pack = &*packs[size_t(k)];
  }
  mid_ckpt_ = lanes_[0].mid;
  pack_ = lanes_[0].pack;

  LaneOps ops{*this, pos};
  const size_t next = RunLaneBlocks(kPattern, kMaxPromptLanes, ops);
  using Fmt = kernels::native_wide::BufFormat;
  Require(!HopOpen(), "a hop is open where the lanes join");
  for (const PromptLane& lane : lanes_)
    Require(ops.joined[size_t(lane.index)].x == Fmt::kPanelRaw && !lane.held.update, "the lanes left other formats");
  *joined = ops.joined[0];

  // The recurrent layers 68 and 70 scan the whole launch. They count on from here, in rows of the launch.
  lane_->mid = mid_ckpt_;
  scope.mid.copied_layers = lanes_[0].mid.copied_layers + lanes_[1].mid.copied_layers;
  if (pack) {
    size_t i = 0;
    for (const auto& part : packs)
      for (const MidCkptState& state : part->mid) pack->mid[i++].copied_layers = state.copied_layers;
    Require(i == pack->mid.size(), "a prompt of the pack is in no lane");
  }
  if (!lane_count_.launches++)
    std::fprintf(stderr, "NemoChonk split: first prompt launch in two lanes: %d and %d rows, %zu prompt(s)\n", cut.row,
                 m - cut.row, pack ? pack->prompts.size() : size_t(1));
  lane_count_.rows += uint64_t(m);
  return next;
}

}  // namespace crucible::nemochonk
