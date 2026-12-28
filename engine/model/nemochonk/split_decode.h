// SPDX-License-Identifier: Apache-2.0
// Decode and verify passes with the experts on the second device: definitions of the Network::Split* members that
// forward.h declares, except the two prompt members (split_prefill.h). Included at the end of forward.h, inside
// __HIPCC__. Every caller tests `split_` or RemoteExperts() first, so the integrated path has one pointer test.
//
// One mixer layer and its MoE layer, fused decode (FuseDecode(m), 1..16 rows). The experts run beside the mixer.
//
//   card, default stream                               experts' device, default stream
//   gate and `down` with the mixer inputs
//   scan or K/V pack + routing blocks, which publish   receive
//   the rest of the mixer, w.out                       W1, activation
//   wide write and read (no expert blocks)             W2
//   shared W1, shared activation                       mix, norm, send back
//   receive `mixture`
//   shared W2 + up, wide write
//
//   SplitOpenDecode     opens split_hop_. Its result is the route argument of ScanRoute or PackRoute, which publish.
//   SplitRunDecode      the experts' work. Call it after the launch that publishes: a producer is enqueued first.
//   SplitSendDecode     both, for a DSA layer above 2,048 tokens of context, which routes with a launch of its own.
//   SplitAttend         a DSA layer up to 2,048 tokens of context: PackRoute publishes, then the attention and w.out.
//   SplitDecodeMixture  DecodeMixture's counterpart. Closes the hop.
//
// Launch orders (order= of CRUCIBLE_SPLIT). The arithmetic, its inputs and so the results are the same in all of them.
//   0  as above. w.out and the shared W1 take the sidecar's own stream, as in the integrated path.
//   1  projections with nothing beside them stay on the default stream: two event waits less for each. With more than
//      one row the shared W2 runs before the wait for the experts, and only `up` after it.
//   2  1, and a GDP layer with more than one row routes and sends in launches of their own, right after gate and `down`.
//      The experts then do not wait for the GDP input projection. The scan runs without routing blocks.
//   3  2, and the routes always go first, at one row and in DSA layers too: the narrow projections, routing and sending
//      (one kernel, RouteAndSend; with hot experts the launches named below), and only then the wide input projection of
//      the mixer, on the default stream. A pass of the target then uses no side stream at all. In a DSA layer the routes
//      leave before Q/K/V on both sides of 2,048 tokens of context. A GDP layer without experts behind it runs its two
//      projections in sequence; at one row they stay one kernel.
//   4  3, and at one to three rows `up` is the kernel of four rows. At one row the shared W2 then runs alone, before the
//      wait for the experts.
// PlanMixer and PlanMixture (split_plan.h) hold these rules, SplitLaunches counts what ran.
//
// Why 3 and 4 may reorder, from workspace_layout.h and the launches:
//   - The input of Q/K/V, a_->gpu.prepared, shares memory with a_->gpu.expert_out and must outlive the routes and the hot
//     launches. Those read a_->routing, a_->indices, a_->weights and a_->down. RouteRow writes the last three in place;
//     nobody reads the raw `down` later. SplitExperts::RunHot (2 to 16 rows) writes on the card only hot.ids, hot.mid,
//     hot.out, pinned memory and tiles, perm and ordinal of the scratch: GroupRoutes writes these three; W1 with its wide
//     kernel, PrepareInput, W2 with its wide kernel write hot.mid or hot.out. The three lie behind the union (static
//     assert in gpu_forward.h), `down` lies in front of `prepared` (static assert below).
//   - The GDP logits read a_->x, gate and `down` read a_->shortcut. No launch between them and the scan writes either.
//   - The sidecar scratch (partials, counters, packed input) serves one projection at a time. Overlap::Run joins its side
//     stream before it returns, so none is open when the default stream uses the scratch.
//   - `up` of four rows reads a_->mixture and writes a_->routed up to row 4. Both hold 32 rows beside all that is live in
//     this phase (7b of workspace_layout.h). The rows past the pass hold old values: floats, no addresses. No reader takes
//     them, and a layer pause has its own copy of the prompt's routed rows.
//   - The one-row shared W2 is DecodeBlock<5,1> with the same block numbers, partials and store in trunk::Project
//     (FrontDecode) and in TrunkUp. `up` is g64::Dot, whose rows do not mix: one chain of additions for each row.
//
// Hot experts (hot= of CRUCIBLE_SPLIT). With each order, a pass of hotrows= to 16 rows into a layer with hot experts routes
// in a launch of its own, as with order 2, in GDP and DSA layers. SplitSendDecode then lets the card compute the hot
// experts before the rest of the mixer. SplitExperts::RunHot has the rest. The passes of one row, the MTP layer, the
// passes of 17 to 32 rows and prompt passes never use them.
//
// SplitBatchMixture is Mixture's counterpart for passes of up to 32 rows that are not fused (17..32 rows of several
// streams). There the experts run beside the shared expert only.
//
// With the trunk sidecars w.out and the shared W1 have no part in the expert launches of the integrated path. So
// `WithProjection` with nothing to run beside it is the dense half of those launches, with the same kernel.
//
// The MTP layer keeps its experts on the card. DecodeDraft, its attention and DecodeMixture<4,true> do not come here.
#pragma once
#include <stdexcept>
#include <string>

namespace crucible::nemochonk {

// The last checks before the first pass. The backend refuses the same settings earlier and with one message. Here they
// protect a direct user of Network: each of them would otherwise skip a projection or read the experts on the card.
inline void Network::InitSplit(const SplitLoad& split) {
  Require(!exact_, "the two-device split needs fast numerics");
  Require(!plan_.vision.loaded, "the two-device split does not support vision");
  // Two streams that differ in the bias share a pass. It then needs the dynamic routes.
  Require(!router_bias_active_, "the two-device split does not support CRUCIBLE_ROUTER_BIAS");
  for (size_t i=0;i<kPattern.size();++i) {
    const auto& l=plan_.layers[i];
    const bool full=kPattern[i]=='M' ? l.recurrent.out.sidecar && l.recurrent.sidecar.q :
                    kPattern[i]=='*' ? l.attention.out.sidecar && l.attention.q.sidecar :
                    kPattern[i]=='E' ? l.experts.shared.w1.sidecar && l.experts.shared.w2.sidecar : true;
    Require(full, "the two-device split needs the full k54 trunk (CRUCIBLE_NEMO_TRUNK)");
  }
  split_=std::make_unique<SplitExperts>(*split.runtime,w_.Remote(),PassRows());
  // RunLayerPause saves the streams, the update and the routed rows: 43,008 bytes a row. Above 88 MiB it needs this.
  constexpr size_t row=3*kWidth*sizeof(uint16_t)+2*kWidth*sizeof(float);
  static_assert(row==43008);
  split_pause_stash_.Allocate(size_t(PassRows())*row);
  const auto& options=split.runtime->options();
  SetSplitDecode(ParseDraftPolicy(options.draft),options.order);
  // The load plan of the card (SplitWeightNeeds) has one line for these two.
  static_assert(kernels::screen::kBytes+kTileWords*sizeof(uint16_t)<=kNetworkTables);
}

inline Network::OpenHopGuard::~OpenHopGuard() {
  // The two devices no longer agree on the order of the hops, so there is no way back.
  if (net.HopOpen()) net.AbortDevice("an exception left a target pass with an open hop");
}

inline void Network::RequireNoHop(const char* where) const {
  if (HopOpen()) throw std::logic_error("NemoChonk: a hop between the devices is open at "+std::string(where));
}

inline void Network::CheckSplitTarget(int m) const {
  RequireNoHop("the start of a target pass");
  if (DynamicRouted(m))
    throw std::invalid_argument("the two-device split supports only routes with 10 experts and one bias per pass");
  if (dflash_wide_verify_) throw std::logic_error("NemoChonk: a wide verify pass has no two-device path");
  // Only prefill_ opens a prompt hop. This test switch would send a decode pass down the native path without one.
  if (native_prefill_.decode) throw std::logic_error("NemoChonk: native decode has no two-device path");
}

inline gpu::SplitRouting Network::SplitOpenDecode(const ExpertWeights& next,int m) {
  RequireNoHop("the start of a decode hop");
  split_hop_=split_->Open();
  return split_->Route(split_hop_,{{a_->indices,a_->weights,a_->routing,UniformBiasPtr(next,m)},a_->down},m);
}

inline void Network::SplitRunDecode(const ExpertWeights& next,int m) {
  split_->Run(split_hop_,next.moe_index,m,ExpertMode::kFused);
}

inline void Network::SplitSendDecode(const ExpertWeights& next,int m) {
  RequireNoHop("the start of a decode hop");
  split_hop_=split_->Open();
  if (split_->HasHot(next.moe_index,m))
    return split_->RunHot(split_hop_,next.moe_index,a_->indices,a_->weights,a_->down,m,&a_->gpu);
  split_->Send(split_hop_,a_->indices,a_->weights,a_->down,m);
  SplitRunDecode(next,m);
}

// Of a target layer. `next`: its expert layer, on the experts' device; null for kGdp.
inline MixerLaunches Network::SplitMixer(MixerKind kind,const ExpertWeights* next,int m) const {
  return PlanMixer(split_order_,m,kind,next && split_->HasHot(next->moe_index,m));
}

// Gate and `down` are in a_->routing and a_->down. The wide projection of the mixer has not been launched yet.
inline void Network::SplitRouteFirst(const ExpertWeights& next,int m) {
  using P=workspace_layout::ActivePhasePlan;
  static_assert(P::kOffDown+P::kDownBytes<=P::kOffPrepared);
  ++split_launches_.first;
  if (split_->HasHot(next.moe_index,m)) {
    ++split_launches_.hot;
    gpu::RouteAndPrepare(a_->indices,a_->weights,a_->routing,UniformBiasPtr(next,m),a_->down,m);
    return SplitSendDecode(next,m);
  }
  gpu::LaunchRouteAndSend(SplitOpenDecode(next,m),m);
  SplitRunDecode(next,m);
}

inline void Network::SplitProject(const LinJob* job,const float* input,float* out,int m) {
  if (split_order_>=1) trunk::Project(*job,input,out,m,0,nullptr,nullptr,true,nullptr);
  else sidecar_.WithProjection(job,input,out,m,[] {});
}

inline void Network::SplitAttend(const AttentionWeights& w,const ExpertWeights& next,gpu::CacheRows cache,int m,
                                 int context) {
  const vector_ops::Normalize index{nullptr,a_->ik,w.k_norm,w.k_bias,128,false};
  const MixerLaunches order=SplitMixer(MixerKind::kDsa,&next,m);
  if (order.early) {
    if (order.input!=InputAt::kAfter) {  // else Attention has sent them before Q/K/V
      gpu::RouteAndPrepare(a_->indices,a_->weights,a_->routing,UniformBiasPtr(next,m),a_->down,m);
      SplitSendDecode(next,m);
    }
    // Without routing blocks: `down` is null.
    gpu::DecodeAttention<false>(&a_->gpu.attention,cache,a_->q,a_->k,a_->v,index,a_->heads,m,context,gpu::Routing{},fork_);
  } else {
    gpu::DecodeAttention<false>(&a_->gpu.attention,cache,a_->q,a_->k,a_->v,index,a_->heads,m,context,
                                SplitOpenDecode(next,m),fork_);
    SplitRunDecode(next,m);
  }
  SplitProject(w.out.sidecar,a_->heads,a_->update,m);
}

inline void Network::SplitDecodeMixture(const ExpertWeights& w,int m,size_t layer) {
  if (split_hop_.slot<0) throw std::logic_error("NemoChonk: no decode hop is open for this expert layer");
  auto* shared=a_->k;  // As in DecodeMixture.
  if (RouteDumpActive()) DumpGpuIndices(w.moe_index,m,false);
  SplitProject(w.shared.w1.sidecar,a_->x,shared,m);
  // The activation blocks of MixAndNormalize without its rows, which run on the experts' device.
  constexpr int threads=vector_ops::kNormThreads;
  gpu::MixNorm<<<m*(kInner/threads),threads>>>(nullptr,nullptr,nullptr,nullptr,0,shared,nullptr);
  HIP_OK(hipGetLastError());
  // It reads the activation and writes a_->update. `up` writes a_->routed, so the two never needed an order.
  const MixtureLaunches order=PlanMixture(split_order_,m);
  ++split_launches_.layers;
  if (m<4) ++split_launches_.narrow, split_launches_.up4+=order.up_rows==4;
  if (order.w2_ahead) SplitProject(w.shared.w2.sidecar,shared,a_->update,m);
  split_->Finish(split_hop_,a_->mixture,m);
  split_hop_={};

  // The end of DecodeMixture with a sidecar for the shared W2.
  const auto& next=plan_.layers[layer+1];
  const kernels::WideRead first{next.first.read,next.first.norm,a_->x};
  kernels::WideRead second{};
  if (next.shortcut.read) second={next.shortcut.read,next.shortcut.norm,a_->shortcut};
  const gpu::WideFinish finish{a_->streams,first,second,wide_[layer],&a_->gpu.output_done,nullptr,LayerAblate(layer)};
  const gpu::Projection up{w.up.q8,a_->routed};
  if (!order.up_rows) gpu::ProjectTrunkUp(*w.shared.w2.sidecar,shared,a_->update,a_->mixture,up);
  else if (order.w2_ahead) gpu::ProjectPair<5>(nullptr,{},a_->mixture,up,order.up_rows);
  else sidecar_.WithProjection(w.shared.w2.sidecar,shared,a_->update,m,[&] {
    gpu::ProjectPair<5>(nullptr,{},a_->mixture,up,m);
  });
  gpu::FinishWide<true>(a_->update,a_->routed,m,finish);
  HIP_OK(hipGetLastError());
}

inline void Network::SplitBatchMixture(const ExpertWeights& w,int m) {
  if (m>kSplitDecodeRows)
    throw std::logic_error("NemoChonk: "+std::to_string(m)+" rows outside a prompt pass have no two-device path");
  RequireNoHop("the start of a batched hop");
  Bf(a_->routing,a_->shortcut,w.gate,m,kExperts,kWidth,false);
  Bf(a_->down,a_->shortcut,w.down,m,kLatent,kWidth,false);
  gpu::RouteAndPrepare(a_->indices,a_->weights,a_->routing,UniformBiasPtr(w,m),a_->down,m);
  split_hop_=split_->Open();
  split_->Send(split_hop_,a_->indices,a_->weights,a_->down,m);
  // Mixture's choice of the expert kernels. A target pass that is neither a batch nor a verify pass groups its routes
  // like a prompt pass. No engine path makes one with more than 16 rows.
  const bool batched=pass_ || verifying_ || m<=gpu::kMaxVerify;
  split_->Run(split_hop_,w.moe_index,m,batched ? ExpertMode::kBatched : ExpertMode::kPrompt);
  if (RouteDumpActive()) DumpGpuIndices(w.moe_index,m,false);
  // The shared expert goes ahead of the wait. It reads a_->x and writes a_->mid, gpu.prepared and a_->update. For these
  // rows none of them reaches a_->mixture (workspace_layout.h, phase 7b).
  Dense(w.shared,m);
  split_->Finish(split_hop_,a_->mixture,m);
  split_hop_={};
  Bf(a_->routed,a_->mixture,w.up,m,kWidth,kLatent);
}

}  // namespace crucible::nemochonk
