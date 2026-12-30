// Private members of class Engine for the two-device split. Included inside the class body of engine.hip. The definitions
// are in split_engine.inc, the prompt lanes in split_prefill_members.inc. Qwen4 has no split and gets empty functions.
#ifdef QWEN4_MODEL_TARGET
#include "split_none.inc"
#else
  // Two-device split (runtime/split_experts.h). split_ == nullptr: integrated, and nothing below runs.
  //
  // Makes the experts' device current and swaps the members named in MoeSide; the destructor swaps back, also on an
  // exception. It matters only while the host enqueues: kernels take pointers by value. Not nestable. It also clears
  // prof_: a Mark inside would record an event of the other device, and Collect cannot subtract the two.
  struct ExpertScope {
    explicit ExpertScope(Owner& engine);
    ~ExpertScope();
    ExpertScope(const ExpertScope&) = delete;
    ExpertScope& operator=(const ExpertScope&) = delete;
    Owner& e;
    split::DeviceScope device;
    bool prof;
    void Swap() noexcept;
  };
  // Shows one lane of a launch as a launch of its own: pf_H_ (in fp16 or fp32 rows of pf_hstride_, by pf_pass_h_fp16_),
  // rows_ and post_ start at the lane's first row, pf_lane_ is the lane (part of the plan key), and pf_cut_.cut is
  // lane-local: cut - offset when offset < cut <= offset + rows, else 0. The destructor restores all of them.
  struct LaneScope {
    LaneScope(Owner& engine, int lane, int offset, int rows);
    ~LaneScope();
    LaneScope(const LaneScope&) = delete;
    LaneScope& operator=(const LaneScope&) = delete;
    Owner& e;
    float* H;
    float* post;
    int64_t* rows;
    int lane, cut;
  };
  // The rest of BlockMoe after the router, for a remote layer: hop out, the launches that BlockMoe would pick for G and R
  // with a store-y target inside ExpertScope, hop back, inject. sg_stage and stage as BlockMoe computed them.
  // False, and nothing done, for a layer whose experts are on this device.
  // With decode lanes the hop stays open and the lane's Inject ends it (split_decode_lanes.inc).
  bool SplitMoe(int li, const Layer& L, const LayerGroups& G, int R, bool sg_stage, bool stage);
  split::Hop SplitMoeOut(int li, const Layer& L, const LayerGroups& G, int R, bool sg_stage, bool stage,
                         split::HopNote note);
  // After a host wait and before its results leave the engine. One pointer test when integrated.
  void CheckSplit() const {
    if (split_) split_->Check();
  }
  void RefuseInSplit(const char* what) const {
    if (split_) crucible::SwitchFatal(std::string("CRUCIBLE_SPLIT does not support ") + what);
  }
  // Rows of one pass over the row scratch: one lane of a split launch, else the whole launch with its join rows.
  // Without the split it follows pf_room_rows_.
  int LaneRows() const { return pf_lane_rows_; }

  // The card keeps this much free. The plans of the decode and prompt launches and the draft head come after the
  // constructor, so its checks and the K/V pool leave room for them. Sizes from the memory maps, not from a run.
  static constexpr size_t kSplitCardReserve = size_t(1536) << 20;
  static constexpr size_t kSplitPlans = size_t(1536) << 20;
  static constexpr size_t kSplitDraftHead = size_t(464) << 20;
  static constexpr size_t kSplitCardHold = kSplitCardReserve + kSplitPlans + kSplitDraftHead;
  static constexpr size_t kSplitHostReserve = size_t(4) << 30;  // the experts' device shares its memory with the host

  // The steps of the constructor, in this order. Without the split each one does nothing.
  void OpenSplit();
  void SetSplitSwitches();
  bool LoadSplit(const std::string& dir, bool streaming);  // false: the caller loads
  void CutSplitLaunch();
  int SplitLanes() const;
  void OpenSplitExperts(int capacity, int lane_capacity);
  void CheckSplitGrids();
  void FinishSplitStart();
  // Sizes the paged K/V pool from the card's memory, with all segments allocated at once.
  void FitSplitPool(QsaKvPoolOptions& opts) const;
  // ckpt=1: room for one recurrent checkpoint on the card, as long as the engine. Null without the key.
  void OpenCardCheckpoint();
  uint8_t* CardCheckpoint() const { return card_checkpoint_; }
  uint8_t* card_checkpoint_ = nullptr;
  void WarmSplitExperts();
  void DrainSplit() noexcept {
    if (split_wake_) split_wake_->Stop();
    if (split_) split_->Drain();
    if (lane_H_) lane_page_.Report();
  }
  // wake=1: after the last hop of a decode pass. A prompt ends the launch, its ExpertScope sees to that. Loopback has one
  // device, whose dense work must not wait.
  void WakeExperts() {
    if (split_wake_ && !warming_ && lane_page_.Wake()) split_wake_->Start(split_experts_->NextDecode());
  }
  static void RequireSplitRoom(std::span<const split::Need> needs, const split::Room& room);

  bool SplitActive() const noexcept { return split_ != nullptr; }
  // What an MTP cache leaves free. On a card no OS shares the memory, and the pool and slot checks hold back the plans.
  size_t MtpReserve() const {
    const size_t reserve = crucible::MtpCacheReserveBytes();
    return split_ ? std::min(reserve, kSplitCardReserve) : reserve;
  }
  // True when a trunk layer runs its prefill MoE on this engine's own device: always, except in a split without local
  // layers. The MTP layer prefills its caches only.
  bool OwnPrefillMoe() const { return !split_ || !split_experts_->Remote(kLayers - 1); }

  std::unique_ptr<split::Runtime> split_;  // before m_: it outlives everything on the experts' device
  std::unique_ptr<crucible::SplitExperts> split_experts_;
  std::unique_ptr<crucible::SplitWake> split_wake_;  // after split_experts_, whose memory it reads
  // expert_items_ of the experts' device. ExpertScope swaps the two, because the key does not name a device.
  std::map<std::tuple<size_t, int, int, int>, GemvItem*> split_expert_items_;
  // Rows that one pass over the scratch holds: the stage arena, MoE scratch, x_, xh_, dots_, ss_, rlog_, wts_, sel_ and
  // the pf_* attention buffers. Equal to pf_room_rows_ when integrated; one lane (prefill_rows_) in split mode, where
  // pf_room_rows_ = launch rows still sizes pf_H_, post_, tok_, rows_, ple_packed_ and the capacity check of Prefill.
  int pf_lane_rows_ = 0;
  int pf_lane_ = 0;  // set by LaneScope, part of the plan key
  crucible::PrefillLanes pf_lanes_;

#include "split_decode_members.inc"
#include "split_prefill_members.inc"
#endif
