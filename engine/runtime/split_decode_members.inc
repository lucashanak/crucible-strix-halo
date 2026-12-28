// Private members of class Engine for the decode lanes of the split (decode_lanes.h). Included by split_members.inc
// inside the class body. The definitions are in split_decode_lanes.inc. With dlanes=1 lane_H_ is null and nothing runs.
  //
  // Lanes share every scratch buffer and all plans, because each device runs its launches in one order. Only two things
  // of a lane live on while the other lane's dense half runs: its residual rows H_ and the inject gates post_. Those have
  // a place of their own, and an output projection has the two addresses in its job, so each (lane, rows) has its jobs.
  struct DecodeLanePlan {
    Group a_out[kLayers];  // copies of the a_out groups of PlansFor(rows) with other addresses in the jobs
  };
  // Moves H_ and post_ to the lanes' block of rows for one pass, before the embedding. Trunk runs the layers in two
  // lanes, copies the rows back into H_ in the caller's order and restores both members. The destructor restores them
  // too, after an exception. Without lanes nothing moves, and Trunk returns false: the caller runs the pass as one.
  struct DecodeLaneRows {
    DecodeLaneRows(Owner& engine, crucible::DecodeLanes lanes);
    ~DecodeLaneRows() { Restore(); }
    DecodeLaneRows(const DecodeLaneRows&) = delete;
    DecodeLaneRows& operator=(const DecodeLaneRows&) = delete;
    // `spans`: the pass as its caller gave it, with `row` in the caller's order. `pre`: the joint step before some layers
    // (the PLE), over the rows of both lanes.
    bool Trunk(const std::vector<crucible::DecodeSpan>& spans, const std::function<void(int)>& pre);
    void Restore() noexcept;
    Owner& e;
    const crucible::DecodeLanes lanes;
    float* H;
    float* post;
    bool moved;
  };
  // Shows one lane as a pass of its own for the dense half of one layer: H_, post_, verify_spans_ and the output jobs.
  struct DecodeLaneScope {
    DecodeLaneScope(Owner& engine, const crucible::DecodeLanes& lanes, int lane);
    ~DecodeLaneScope();
    DecodeLaneScope(const DecodeLaneScope&) = delete;
    DecodeLaneScope& operator=(const DecodeLaneScope&) = delete;
    Owner& e;
    float* H;
    float* post;
    std::vector<crucible::DecodeSpan> spans;
  };
  struct OpenDecodeHop {
    split::Hop hop;
    int rows = 0;
  };

  void CheckDecodeLaneSwitches(std::string& bad) const;
  // The bytes of the lanes on the card, 0 without them.
  uint64_t DecodeLaneBytes() const;
  void OpenDecodeLanes();
  void WarmDecodeLanes();  // the jobs of every row count, at the start: a pass never builds one
  crucible::DecodeLanes PlanLanes(const std::vector<crucible::DecodeSpan>& spans, bool dump);
  // Forward's one span. An engine that runs a stream outside of its own list gets no lanes.
  crucible::DecodeLanes PlanLanes(int rows, int pos, int replay, int commit, bool dump);
  void RunLanedTrunk(const crucible::DecodeLanes& lanes, const std::function<void(int)>& pre);
  const Group& OutGroup(int li, const LayerGroups& G) const {
    return lane_out_ && li < kLayers ? lane_out_->a_out[li] : G.a_out;
  }

  crucible::DecodeLaneRoom lane_room_;
  float* lane_H_ = nullptr;     // [lane_room_.Rows()][kWide]
  float* lane_post_ = nullptr;  // [lane_room_.Rows()][kStreams]
  std::vector<std::unique_ptr<DecodeLanePlan>> lane_plans_[crucible::kDecodeLanes];  // by row count
  crucible::DecodeLanePage lane_page_;
  // Set while a lane's dense half is enqueued.
  const DecodeLanePlan* lane_out_ = nullptr;
  int lane_index_ = 0, lane_users_ = 0;
  OpenDecodeHop lane_hops_[crucible::kDecodeLanes];
