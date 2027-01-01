// Members of Network for a prompt launch in two lanes (nlanes=2). Included inside the class body, under __HIPCC__. The
// definitions are in split_lanes.h. tests/split/split_nano_lanes_test.cc puts both into a network of its own on a fake HIP.
  // What a lane of a prompt launch keeps between two blocks (prompt_lanes.h). All other scratch is free then. Outside of
  // RunPromptLanes the first entry stands for the whole launch: every field but `hop` has its default.
  struct PromptLane {
    int base = 0, rows = 0, index = 0;
    int launch_end = 0;       // context of a launch in lanes: the attention chooses its path with it
    bool ends_prompt = true;  // see LaneEndsPrompt
    bool shortcut_panel = false;
    kernels::native_wide::BufFormat update_fmt = kernels::native_wide::BufFormat::kFp32;
    kernels::native_wide::HeldUpdate held{};
    PromptHop hop{};          // the open prompt hop; closed at every layer pause
    split::HopNote note{};    // columns of the trace
    PackState* pack = nullptr;
    MidCkptState mid{};       // rows of the lane
  };
  std::array<PromptLane, kMaxPromptLanes> lanes_{};
  PromptLane* lane_ = &lanes_[0];
  PromptLaneCount lane_count_;
  struct LaneOps;  // split_lanes.h
  void EnterLane(PromptLane& lane) {
    lane_->mid = mid_ckpt_;
    lane_ = &lane;
    mid_ckpt_ = lane.mid;
    pack_ = lane.pack;
  }
  LaneCut PlanPromptLanes(int m);  // counts the launch when it runs as one
  size_t RunPromptLanes(LaneCut, int m, int pos, kernels::native_wide::WideOutLayout* joined);
  // The rows of the lane that is launched now; of the whole launch outside of RunPromptLanes.
  float* X() const { return a_->x + LaneOffset{lane_->base}.Floats(); }
  float* Update() const { return a_->update + LaneOffset{lane_->base}.Floats(); }
  float* Shortcut() const { return a_->shortcut + LaneOffset{lane_->base}.Floats(); }
  uint16_t* PackedStreams() const { return a_->packed_streams + LaneOffset{lane_->base}.Streams(); }
