// The split members that class Engine calls (split_members.inc), for a build without the split: Qwen4. Included inside
// the class body of engine.hip.
  static constexpr bool SplitActive() noexcept { return false; }
  static void OpenSplit() {}
  static bool LoadSplit(const std::string&, bool) { return false; }
  static void CutSplitLaunch() {}
  static void OpenSplitExperts(int, int) {}
  static void CheckSplitGrids() {}
  static void FinishSplitStart() {}
  static void FitSplitPool(const QsaKvPoolOptions&) {}
  static void OpenCardCheckpoint() {}
  static uint8_t* CardCheckpoint() { return nullptr; }
  static void WarmSplitExperts() {}
  static void DrainSplit() noexcept {}
  static void CheckSplit() {}
  static void RefuseInSplit(const char*) {}
  static const Group& OutGroup(int, const LayerGroups& G) { return G.a_out; }
  static bool SplitMoe(int, const Layer&, const LayerGroups&, int, bool, bool) { return false; }
  // The decode lanes (split_decode_members.inc).
  struct DecodeLaneRows {
    DecodeLaneRows(const Owner&, const crucible::DecodeLanes&) {}
    template <class Pre>
    static constexpr bool Trunk(const std::vector<crucible::DecodeSpan>&, Pre&&) { return false; }
  };
  static void WarmDecodeLanes() {}
  static crucible::DecodeLanes PlanLanes(const std::vector<crucible::DecodeSpan>&, bool) { return {}; }
  static crucible::DecodeLanes PlanLanes(int, int, int, int, bool) { return {}; }
  static size_t MtpReserve() { return crucible::MtpCacheReserveBytes(); }
  static bool OwnPrefillMoe() { return true; }
  int LaneRows() const { return pf_room_rows_; }
