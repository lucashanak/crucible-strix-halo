// Private members of class Engine that only the split prompt path needs. Included inside the class body of engine.hip,
// never in a Qwen4 build.

  // PrefillMoeHalf cut in two. The integrated path runs Front, then Back(store_y = false); same launches, same order.
  //
  // Front, card: HC read, router, route, route dump; for R <= 8 also LaunchPrefillPack, so xh_ always holds the fp16
  // expert input when it returns.
  void PrefillMoeFront(int li, const Layer& L, const PrefillLayer& P, int R, int first, bool half_x);
  // Back: dispatch, plan, tile and pair kernels, combine. store_y (split): writes y [R][kHidden] fp32 to abl_y_ instead of
  // the residual, and runs inside ExpertScope.
  void PrefillMoeBack(int li, const Layer& L, const PrefillLayer& P, int R, int first, bool half_x, bool store_y);

  // The remote MoE half of one lane, inside its LaneScope: front, hop out, the experts' launches, hop back. The hop stays
  // open in pf_lane_hops_[pf_lane_]; the card may run other lanes until SplitPromptInject.
  void SplitPromptOut(int li, const Layer& L, const PrefillLayer& P, int R, int first, bool half_x) {
    split::AbortGuard guard(*split_, "an exception in a prompt hop");
    PrefillMoeFront(li, L, P, R, first, half_x);
    const int rows = R - first;
    const split::Hop hop = split_experts_->PromptOut(rows, xh_, sel_moe_, wts_);
    {
      ExpertScope experts(*this);
      PrefillMoeBack(li, L, P, R, first, half_x, true);
    }
    split_experts_->PromptBack(hop, rows);  // outside the scope: Side() holds the experts' pointers again
    pf_lane_hops_[pf_lane_] = hop;
    pf_lane_first_[pf_lane_] = first;
    Mark("moe_send");
    guard.Done();
  }
  // Joins that hop and adds y to the lane's rows. R: the lane's rows, as in SplitPromptOut.
  void SplitPromptInject(int R) {
    split::AbortGuard guard(*split_, "an exception in a prompt hop");
    const int first = pf_lane_first_[pf_lane_];
    split_experts_->PromptInject(pf_lane_hops_[pf_lane_], R - first, post_, PrefillHAt(R, first), PrefillHStride(R),
                                 UseFp16PrefillH(R));
    Mark("moe_inject");
    guard.Done();
  }

 public:
  // One conversation of a lane batch.
  struct PrefillLaneSpan {
    int stream = 0;
    const int* tokens = nullptr;
    int rows = 0;
    bool predict = true;
    int keep = 0;        // the first row whose final trunk stacks the caller reads (Prefill)
    bool ended = false;  // set by a decode pass between the layers that ended this request: its lane stops
  };
  // Lane batch: the bulk prefill of up to PrefillLaneBatchLanes() conversations in one launch, each in its own lane. A lane
  // runs the kernels, row counts and positions of Prefill for that conversation alone. Span i has its rows at
  // i * PrefillLaneRows() of the launch (CopyPrefillStacks) and its logits in row i. Returns the greedy ID of each span
  // with predict that did not end, else -1.
  std::vector<int> PrefillLaneBatch(std::vector<PrefillLaneSpan>& spans, const PrefillBetween* between = nullptr);
  // join=1: whether the selected stream may run the launch up to its last page boundary and the launch after it as one,
  // with the bits of two. Two launches make a lazy GDN state plain in between, which rounds; the WY scan has none.
  bool CanJoinTail() const;
  // That launch: head in lane 0, tail in lane 1, one stream. The state between them goes to the card's checkpoint. pages:
  // QsaUnifiedKvController::BeginCardCapture. After a launch of its own the head would read these blocks from the shared
  // pages, whose K/V can come from a decode pass, so the tail gets those bits here too. Returns as PrefillLaneBatch.
  std::vector<int> PrefillTail(const PrefillLaneSpan& head, const PrefillLaneSpan& tail,
                               std::span<const std::pair<int32_t, int32_t>> pages);
  // wide=1: a prompt's launch has all lanes also when decode passes run between its layers.
  bool PrefillWideLaunches() const { return SplitActive() && split_->options().wide; }
  // The most conversations of a lane batch; 0: this engine runs none.
  int PrefillLaneBatchLanes() const {
    const int lanes = SplitActive() && CanPrefillBatch(true) ? split_experts_->Lanes() : 0;
    return lanes > 1 && pf_H_ && LaneRows() > kMaxRows ? lanes : 0;
  }
  // sched=N of CRUCIBLE_SPLIT: the prompt order that the server is asked for.
  int SplitSchedule() const { return SplitActive() ? split_->options().sched : 0; }

 private:
  bool CutLaneBatch(const std::vector<PrefillLaneSpan>& spans);
  void UploadLaneBatch(const std::vector<PrefillLaneSpan>& spans);
  std::vector<int> LaneBatchHeads(const std::vector<PrefillLaneSpan>& spans, bool h_fp16);

  // After the attention half of layer li in lane 0: its state, or its K/V of the blocks that the tree has already.
  void CaptureBorder(int li);
  void CapturePart(const void* source) {
    const auto copy = pf_border_.Take(source);
    HIP_OK(hipMemcpyAsync(CardCheckpoint() + copy.offset, source, copy.bytes, hipMemcpyDeviceToDevice, 0));
  }
  crucible::BorderCapture pf_border_;  // on only inside PrefillTail
  std::span<const std::pair<int32_t, int32_t>> pf_border_pages_;

  // Selects the conversation of a lane in a lane batch; else every lane holds rows of the active sequence.
  // Returns the position of the lane's first row. pos0: the position of the first row of the launch (not in a batch).
  int BindLane(int lane, int pos0) {
    if (!pf_lane_batch_) return pos0 + pf_lanes_.Offset(lane);
    SelectStream(pf_lane_streams_[lane]);
    return pf_lane_pos0_[lane];
  }

  // Runs steps of pf_lanes_ for the current launch (pos0, plans of each lane in pf_lane_plans_). An inject uses the first
  // row of its own front.
  void RunPrefillSteps(std::span<const crucible::PrefillLanes::Step> steps, int pos0) {
    using Kind = crucible::PrefillLanes::Kind;
    split::AbortGuard guard(*split_, "an exception with an open prompt hop");
    for (const auto& step : steps) {
      const int offset = pf_lanes_.Offset(step.lane), rows = pf_lanes_.Rows(step.lane);
      const int at = BindLane(step.lane, pos0);
      const LaneScope lane(*this, step.lane, offset, rows);
      if (step.kind == Kind::kInject) {
        SplitPromptInject(rows);
        continue;
      }
      // No row of this lane has a reader: cache rows only, as the pruned chunk of the integrated path.
      const bool cache_only = step.first == rows;
      PrefillBlock(step.layer, m_.L[step.layer], pf_lane_plans_[step.lane]->layers[step.layer], rows, at, cache_only,
                   cache_only ? 0 : step.first);
      if (pf_border_.On() && step.lane == 0) CaptureBorder(step.layer);
    }
    guard.Done();
  }
  // Before the uploads of a launch and after each decode pass between its layers (its host wait gives the engines back).
  // One lane has no overlap to protect.
  void ClaimPromptCopies() {
    if (split_->options().own_copies && pf_lanes_.Lanes() > 1) split_experts_->ClaimPromptCopies();
  }
  void SplitPromptLayer(int layer, int pos0, int first) {
    RunPrefillSteps(pf_lanes_.Layer(layer, split_experts_->Remote(layer), first), pos0);
  }

  // Cuts the launch into pf_lanes_. True when every lane may keep its residual in fp16: one buffer has one format.
  bool CutPrefillLanes(int R, bool pass_ablated) {
    pf_lanes_.Plan(R, pf_lane_rows_, split_experts_->Lanes());
    bool fp16 = true;
    for (int lane = 0; lane < pf_lanes_.Lanes(); ++lane)
      fp16 = fp16 && CanUseFp16PrefillH(pf_lanes_.Rows(lane), pass_ablated);
    return fp16;
  }
  // Plans of all lanes of the launch, into pf_lane_plans_. A plan in that array is never evicted.
  void PlanPrefillLanes(bool h_fp16) {
    pf_lane_plans_.fill(nullptr);
    for (int lane = 0; lane < pf_lanes_.Lanes(); ++lane) {
      const int rows = pf_lanes_.Rows(lane);
      const LaneScope scope(*this, lane, pf_lanes_.Offset(lane), rows);
      pf_lane_plans_[lane] = &PrefillPlansFor(rows, h_fp16);
    }
  }
  // The PLE of every lane, in row order; it writes the residual of all rows, so the injects come first. The rows of the
  // launch are in pf_host_rows_ and rows_, and the host gather of lane 0 has started (PleRowsUploaded).
  void SplitPromptPle(int pos0, bool h_fp16) {
    RunPrefillSteps(pf_lanes_.Flush(), pos0);
    for (int lane = 0; lane < pf_lanes_.Lanes(); ++lane) {
      const int offset = pf_lanes_.Offset(lane), rows = pf_lanes_.Rows(lane);
      const int at = BindLane(lane, pos0);
      const LaneScope scope(*this, lane, offset, rows);
      if (lane) PleRowsUploaded(pf_host_rows_->data() + (size_t)offset * 16, rows * 16);
      Ple(rows, at, PrefillH(rows), PrefillHStride(rows), h_fp16);
      if (pf_border_.On() && lane == 0) CapturePart(sequence_->ple_ring);
      PrefillCutPle(at);
    }
  }
#if CRUCIBLE_DEBUG_NONFINITE & 13
  static constexpr bool kDebugReadsRows = true;  // Dump checks every row after every layer
#else
  static constexpr bool kDebugReadsRows = false;
#endif

  // Unpins the plans and ends a lane batch when the launch ends, on every path.
  struct LanePlanPins {
    explicit LanePlanPins(Owner& engine) : e(engine) {}
    ~LanePlanPins() {
      e.pf_lane_plans_.fill(nullptr);
      e.pf_lane_batch_ = false;
    }
    LanePlanPins(const LanePlanPins&) = delete;
    LanePlanPins& operator=(const LanePlanPins&) = delete;
    Owner& e;
  };

  std::array<const PrefillPlans*, crucible::kMaxPrefillLanes> pf_lane_plans_{};
  std::array<split::Hop, crucible::kMaxPrefillLanes> pf_lane_hops_{};
  std::array<int, crucible::kMaxPrefillLanes> pf_lane_first_{};  // `first` of the open hop: its y starts at this lane row
  bool pf_lane_batch_ = false;  // the current launch is a lane batch; these are the conversations of its lanes
  std::array<int, crucible::kMaxPrefillLanes> pf_lane_streams_{}, pf_lane_pos0_{};
