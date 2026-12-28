// Flash-Next: the trunk experts on the second device. The existing MoE launch code runs there unchanged, with the
// engine's pointers swapped to a MoeSide (Engine::ExpertScope). This class owns that side, the staging on the card and
// both hop channels. Included by engine.hip only, and never in a Qwen4 build.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "../gfx1151/warmup.h"
#include "../layers/prefill_moe.h"
#include "../model/flashnext/geometry.h"
#include "../split/split.h"
#include "prefill_lanes.h"

namespace crucible {

// Every engine member that the MoE code reads, writes or bakes into jobs, for the experts' device. ExpertScope swaps
// each with the engine's member of the name in the comment.
struct MoeSide {
  float* x = nullptr;        // x_
  float* rlog = nullptr;     // rlog_
  float* wts = nullptr;      // wts_
  float* y = nullptr;        // abl_y_: the store-y output. Non-null, so do not ask "is ablation on" inside the scope
  float* partial = nullptr;  // partial_
  __half* xh = nullptr;      // xh_
  int* sel = nullptr;        // sel_moe_, zeroed: ids are addresses
  int* map = nullptr;        // map_
  int* mapj = nullptr;       // mapj_
  int* rowl = nullptr;       // rowl_
  unsigned* done = nullptr;      // moe_done_
  unsigned* sg_ctl = nullptr;    // moe_sg_ctl_
  unsigned* moe_sync = nullptr;  // moe_sync_
  std::size_t partial_cap = 0;   // partial_capacity_
  std::size_t xh_cap = 0;        // xh_capacity_
  PrefillMoe pf{};               // pf_moe_: dispatch, jobs, items and scratch, baked once by InitPrefill inside the scope
  // buffers_: what Zeros, Scratch and Upload allocate inside the scope. The card's warm-up must never read these.
  std::vector<DeviceSpan> buffers;
};

class SplitExperts {
 public:
  struct Shape {
    int decode_rows;    // kPackedRows
    int decode_slots;   // decode hops that may be open at once: 1, or 2 with decode lanes (runtime/decode_lanes.h)
    int lane_rows;      // pf_lane_rows_
    int lanes;          // 1..kMaxPrefillLanes; also the slots of the prompt channel
    int moe_capacity;   // moe_capacity_
    std::size_t partial_floats, xh_halves;
    std::size_t moe_slots;    // StageInputs::moe_slots, for PlanMoe
    bool moe_all_tile;        // StageInputs::moe_all_tile
  };
  SplitExperts(split::Runtime&, const Shape&);
  SplitExperts(const SplitExperts&) = delete;
  SplitExperts& operator=(const SplitExperts&) = delete;
  static std::vector<split::Need> Needs(const Shape&);  // both devices, for split::BudgetRefusal

  // ONE side for decode and for all lanes: every lane is unpacked into the same x, sel, wts and xh, in order on the
  // default stream of the experts' device, so the jobs and pf are baked once.
  MoeSide& Side();
  bool Remote(int layer) const;  // layer < kLayers - options().card_layers; never the MTP layer
  int Lanes() const;

  // Decode, 1..kPackedRows rows. Wire out: x as fp16 [R][kHidden] (lossless: every expert input transform rounds to fp16
  // first) and the fp32 router logits [R][kExperts + 1]; back: y as fp32 [R][kHidden].
  split::Hop DecodeOut(int R, const float* x, const float* rlog, split::HopNote note = {});  // card: pack and publish; experts: wait, unpack to Side()
  split::Gate NextDecode() const;  // Channel::Ahead of the decode channel
  void DecodeBack(const split::Hop&, int R);                       // experts: Side().y to the slot, publish
  // Card: wait, H[r][s] = fmaf(post[r][s], y[r], H[r][s]), end of the hop.
  void DecodeInject(const split::Hop&, int R, const float* post, float* H, int ldh);

  // Prompt, 1..lane_rows rows. Wire out: ids, weights [R][moe_capacity + 1], xh as fp16 [R][kHidden]; back: y as fp32.
  // PromptOut copies its sources into staging of the hop's slot on the card (a dense copy), because the next lane's front
  // overwrites xh_, sel_moe_ and wts_, then sends in bulk and unpacks into Side().sel, .wts and .xh.
  split::Hop PromptOut(int rows, const __half* xh, const int* sel, const float* wts);
  void ClaimPromptCopies();  // copies=own: split::Channel::Claim of the prompt channel, no open hop
  void PromptBack(const split::Hop&, int rows);  // experts: Side().y; the copy to the card starts at once
  // Card: join, add y with the arithmetic of the fused combine (Fp16ResidualAdd4 when h_fp16), end of the hop.
  void PromptInject(const split::Hop&, int rows, const float* post, void* H, int ldh, bool h_fp16);

  split::Runtime& Runtime() const noexcept { return *runtime_; }

 private:
  split::Runtime* runtime_ = nullptr;
  struct State;  // split_experts_tu.hip
  std::shared_ptr<State> state_;
};

}  // namespace crucible
