// Members of class Engine for the two-device split (CRUCIBLE_SPLIT): start, scopes and the decode hop. Included by
// engine.hip after the class; empty in a Qwen4 build. The prompt lanes are in split_prefill_members.inc.
#ifndef QWEN4_MODEL_TARGET

void Engine::OpenSplit() {
  split_ = split::Runtime::Open();
  if (split_) SetSplitSwitches();
}

void Engine::SetSplitSwitches() {
  std::string bad;
  const auto refuse = [&](bool set, const char* what) {
    if (set) bad += std::string(bad.empty() ? "" : ", ") + what;
  };
  const auto given = [](const char* v) { return v && *v; };
  const auto on = [](const char* v) { return v && *v && std::strcmp(v, "0") != 0; };
  const auto is = [](const char* v, const char* value) { return v && !std::strcmp(v, value); };
  refuse(NumericsExact(), "CRUCIBLE_EXACT=1");
  refuse(on(crucible::SwitchText("CRUCIBLE_ABLATE")), "CRUCIBLE_ABLATE");
  refuse(on(crucible::SwitchText("CRUCIBLE_LOOP_ADAPTER")), "CRUCIBLE_LOOP_ADAPTER");
  refuse(given(crucible::SwitchText("CRUCIBLE_MOE_TOP_K")), "CRUCIBLE_MOE_TOP_K (or --moe-top-k)");
  refuse(uma_overlap_, "CRUCIBLE_UMA_OVERLAP=1");
  refuse(draft_chain_.lead, "CRUCIBLE_DRAFT_CHAIN=lead");
  refuse(is(crucible::SwitchText("CRUCIBLE_PLE_HOST"), "0"), "CRUCIBLE_PLE_HOST=0");
  refuse(on(crucible::SwitchText("CRUCIBLE_LOOKAHEAD")), "CRUCIBLE_LOOKAHEAD above 0");
  refuse(given(crucible::SwitchText("CRUCIBLE_PF_TILES")), "CRUCIBLE_PF_TILES");
  refuse(given(crucible::SwitchText("CRUCIBLE_PF_LAUNCH_ROWS")), "CRUCIBLE_PF_LAUNCH_ROWS (chunks=N sets the lanes)");
  const char* const pad_h = crucible::SwitchText("CRUCIBLE_PF_PAD_H");
  refuse(pad_h && !is(pad_h, "1"), "CRUCIBLE_PF_PAD_H=0");
  refuse(NumericsOn("CRUCIBLE_PF_EXACT_SPLIT"), "CRUCIBLE_PF_EXACT_SPLIT");
  refuse(split_->options().card_layers > kLayers, "local=N above the number of layers");
  refuse(split_->options().nlanes > 1, "nlanes=2 (Nano only)");
  refuse(split_->options().order || !split_->options().draft.empty(), "order= and draft= (Nano only)");
  refuse(!split_->options().hot.empty(), "hot= (Nano only)");
  refuse(split_->options().wake && (split_->Loopback() || split_->options().serial), "wake=1 with loopback or serial");
  CheckDecodeLaneSwitches(bad);
  if (!bad.empty()) crucible::SwitchFatal("CRUCIBLE_SPLIT does not work with: " + bad);
  // The lookahead helper reads the static weights beside the dense kernels. On the card it only takes compute units.
  setenv("CRUCIBLE_LOOKAHEAD", "0", 1);
  setenv("CRUCIBLE_PLE_HOST", "1", 1);  // the PLE table does not fit on the card
  // The default reserve of 9 GiB is for memory that the OS shares. --admission-reserve-mib keeps its value.
  if (AdmissionReserveBytes() == kAdmissionReserve) SetAdmissionReserveBytes(kSplitCardHold);
}

void Engine::RequireSplitRoom(std::span<const split::Need> needs, const split::Room& room) {
  const std::string text = split::BudgetRefusal(needs, room);
  if (!text.empty()) crucible::LoadFatal("load error: " + text);
}

bool Engine::LoadSplit(const std::string& dir, bool streaming) {
  if (!split_) return false;
  const int remote = kLayers - split_->options().card_layers;
  {
    // The experts are most of the pack. Check them before a load that takes minutes and could exhaust the host.
    st::Checkpoint pack(dir);
    uint64_t bytes = 0;
    for (const auto& [name, file] : pack.IndexMap()) {
      int layer = -1, at = 0;
      if (std::sscanf(name.c_str(), "model.language_model.layers.%d.mlp.%n", &layer, &at) != 1) continue;
      if (!at || layer >= remote) continue;
      const std::string_view tail = std::string_view(name).substr(size_t(at));
      if (!tail.starts_with("experts.") && !tail.starts_with("shared_expert.")) continue;
      const auto& tensor = pack.Info(name);
      bytes += tensor.end - tensor.begin;
    }
    // In loopback the "card" has the same memory: nothing else is charged here.
    const split::Need need[] = {{"weights of the trunk experts", false, bytes}};
    RequireSplitRoom(need, {split::FreeBytes(split::Runtime::Card()), split::FreeBytes(split_->Experts()), 0,
                            kSplitHostReserve});
  }
  const SplitPlacement placement{split_->Experts(), remote};
  Loader(dir).Load(m_, streaming, &placement);
  return true;
}

// Several lanes need lanes that end on a core part (PrefillLaunchSetting has the same rule for merged launches).
int Engine::SplitLanes() const {
  const int chunks = split_->options().chunks;
  const bool merges = prefill_rows_ > 0 && prefill_rows_ % kPrefillLaunchCoreRows == 0;
  if (chunks > 1 && prefill_rows_ > 0 && !merges)
    crucible::SwitchFatal(crucible::FatalText(
        "CRUCIBLE_SPLIT chunks=%d needs prefill rows that are a multiple of %d, not %d", chunks,
        kPrefillLaunchCoreRows, prefill_rows_));
  return chunks ? chunks : merges ? 2 : 1;
}

// The split has its own launch: whole lanes of one prefill chunk, no joins.
void Engine::CutSplitLaunch() {
  if (split_) {
    // Before the weights load.
    if (const std::string why = crucible::SplitWideRefusal(split_->options().wide, SplitLanes()); !why.empty())
      crucible::SwitchFatal(why);
    // The ready line checks what else turns lane batches off.
    if (const std::string why = crucible::SplitScheduleRefusal(split_->options().sched, SplitLanes()); !why.empty())
      crucible::SwitchFatal(why);
    pf_launch_rows_ = SplitLanes() * prefill_rows_;
    pf_join_rows_ = 0;
  }
  pf_lane_rows_ = split_ ? prefill_rows_ : PrefillRoomRows(pf_launch_rows_, pf_join_rows_);
}

void Engine::OpenSplitExperts(int capacity, int lane_capacity) {
  if (!split_) return;
  const crucible::StageInputs in = ArenaInputs(lane_capacity);
  const crucible::MoePlan moe = crucible::PlanMoe(in);
  SplitExperts::Shape shape{};
  shape.decode_rows = kPackedRows;
  shape.decode_slots = split_->options().dlanes;
  shape.lane_rows = LaneRows();
  shape.lanes = SplitLanes();
  shape.moe_capacity = moe_capacity_;
  shape.partial_floats = in.decode_partial;
  shape.xh_halves = kXh;
  shape.moe_all_tile = in.moe_all_tile;
  shape.moe_slots = in.moe_slots;
  if (in.bulk) {
    // The experts' plan knows slots per row only. Take the number that covers the engine's own limits
    // (pf_moe_slots_ and pf_moe_plain_slots_), which count the wider routes of the phases too.
    const size_t plain_rows = in.moe_all_tile ? std::min(in.launch, crucible::kStagePlainRows) : in.launch;
    shape.moe_slots =
        std::max((moe.slots + in.launch - 1) / in.launch, (moe.plain_slots + plain_rows - 1) / plain_rows);
  }

  // What the constructor allocates from here on, and what comes later (plans, draft head).
  const uint64_t f = sizeof(float), h = sizeof(__half);
  const uint64_t launch = capacity, lane = lane_capacity, chunk = prefill_rows_;
  const uint64_t core = std::min(prefill_rows_, kPrefillCoreRows);
  const uint64_t launch_rows = launch * (kStreams * f + sizeof(int) + kPleHeads * sizeof(int64_t) +
                                         (m_.ple.host ? kPleHeads * m_.ple.RowWords() * sizeof(uint16_t) : 0)) +
                               (prefill_rows_ > 0 ? uint64_t(pf_room_rows_) * (kWide + 64) * f : 0);
  const uint64_t lane_rows =
      lane * ((kHidden + (kRank + kStreams) * kStreams + kStreams + kExperts + 1 + moe_capacity_ + 1) * f +
              (kSelBlocks + 1 + moe_capacity_) * sizeof(int) + std::max(kWide, kGdnQkvWidth) * h);
  uint64_t attention = 0;  // the pf_* buffers of InitPrefill, less the small ones
  if (in.bulk) {
    const uint64_t parts = (lane + kPrefillCoreRows - 1) / kPrefillCoreRows;
    attention = 2 * parts * prefill::kGdnPrepPartFloats * f + 3 * kGdnHeads * ((core + 63) / 64 * 64) * 128 * f +
                chunk * (kWide * f + kQsaOutWidth * (f + h)) +
                lane * ((2 * kRank + kHidden) * h + (2 * kGdnHeads + kStreams) * f) +
                (ctx_ / 4 > kQsaCandidates ? QsaSelectScratchFloats(int(core)) * f : 0);
  }
  const uint64_t scores = std::min<uint64_t>(lane, kPrefillCoreRows) * crucible::PadLpddr5xFloatStride(ctx_ / 4) * f +
                          QsaScratchFloats(kPackedRows) * f;
  const uint64_t heads = uint64_t(kPackedRows) * (kVocab + 4 * kWide + 2 * kHidden) * f;
  // A paged slot keeps its trunk K/V in the pool (FitSplitPool), which takes what is left at the end.
  const uint64_t slot =
      paged_kv_ ? SequenceState::FixedBytes() + MissingMtpCacheBytes(SequenceState::MtpCapacity(ctx_, mtp_rows_),
                                                                     compact_state_, false, qsa_pool_bf16_, qsa_kv_layout_)
                : SequenceState::ServeBytes(ctx_, compact_state_, mtp_rows_, 0, 0, qsa_pool_bf16_, qsa_kv_layout_);
  const uint64_t arena = crucible::StageArenaLayout(crucible::PlanAttention(in).bytes,
                                                    split_->options().card_layers ? moe.bytes : 0, true).bytes;
  std::vector<split::Need> needs{{"rows of one launch", true, launch_rows}, {"rows of one lane", true, lane_rows},
                                 {"stage arena", true, arena},              {"prefill scratch", true, attention},
                                 {"QSA scores", true, scores},              {"logits and stacks", true, heads},
                                 {"state of the first slot", true, slot},   {"decode and prefill plans", true, kSplitPlans},
                                 {"draft head", true, kSplitDraftHead}};
  if (const uint64_t bytes = DecodeLaneBytes()) needs.push_back({"decode lanes", true, bytes});
  const auto experts = SplitExperts::Needs(shape);
  needs.insert(needs.end(), experts.begin(), experts.end());
  const uint64_t card_free = split::FreeBytes(split::Runtime::Card());
  RequireSplitRoom(needs, {card_free, split::FreeBytes(split_->Experts()), kSplitCardReserve, kSplitHostReserve});

  split_experts_ = std::make_unique<SplitExperts>(*split_, shape);
  if (split_->options().wake) {
    const MoeSide& side = split_experts_->Side();
    if (side.xh_cap * sizeof(__half) < crucible::SplitWake::kReadBytes) throw std::logic_error("split: no memory for wake=1 to read");
    split_wake_ = std::make_unique<crucible::SplitWake>(*split_, side.xh);
    std::fprintf(stderr, "split: a launch of up to %u ms keeps device %d awake after each decode pass (wake=1)\n",
                 crucible::kWakeMs, split_->Experts());
  }
  std::fprintf(stderr,
               "split: experts of %d of %d layers on device %d%s, %d prefill %s of %d rows, %.2f GiB free on the card "
               "after the weights\n",
               kLayers - split_->options().card_layers, kLayers, split_->Experts(), split_->Loopback() ? " (loopback)" : "",
               shape.lanes, shape.lanes == 1 ? "lane" : "lanes", shape.lane_rows, double(card_free) / (1ull << 30));
  OpenDecodeLanes();
}

// Both devices run the stream-grid kernels: the MTP layer on the card, the trunk experts on the other one.
void Engine::CheckSplitGrids() {
  if (!split_) return;
  const ExpertScope experts(*this);
  MoeSgCheckGrids(moe_b128_);
  if (moe_b128_ == kMoeB128Stage) MoeSgStageCheckGrids();
}

// The experts' spans, on their own device: one list for both would fault.
void Engine::WarmSplitExperts() {
  if (!split_) return;
  const ExpertScope experts(*this);
  std::vector<DeviceSpan> remote = m_.expert_buffers;
  remote.insert(remote.end(), buffers_.begin(), buffers_.end());
  WarmDeviceBuffers(remote);
}

void Engine::FinishSplitStart() {
  if (!split_) return;
  // The zeroing launches of both devices must end before the host or the other device writes the same memory.
  split_->Drain();
  split_->Check();
  if (split_->options().wide)
    std::fprintf(stderr, "split: a prompt beside decoders takes launches of up to %d rows (wide=1)\n", pf_launch_rows_);
  const split::Need later[] = {{"decode and prefill plans", true, kSplitPlans}, {"draft head", true, kSplitDraftHead}};
  RequireSplitRoom(later, {split::FreeBytes(split::Runtime::Card()), split::FreeBytes(split_->Experts()),
                           kSplitCardReserve, kSplitHostReserve});
}

void Engine::OpenCardCheckpoint() {
  if (!split_ || !split_->options().card_checkpoint || card_checkpoint_) return;
  card_checkpoint_ = Zeros<uint8_t>(RecurrentCheckpointBytes());
  std::fprintf(stderr, "split: the newest prompt checkpoint stays on the card (%.1f MB)\n",
               double(RecurrentCheckpointBytes()) / 1e6);
}

void Engine::FitSplitPool(QsaKvPoolOptions& opts) const {
  if (!split_) return;
  if (!opts.state_dir.empty()) RefuseInSplit("a state disk (--state-dir)");
  // The controller's own limits (QsaUnifiedKvController).
  opts.pages_per_segment = opts.pages_per_segment ? std::min(opts.pages_per_segment, uint32_t(kQsaPagesPerSegment))
                                                  : uint32_t(kQsaPagesPerSegment);
  // The caller's limit comes from the free host memory, which says nothing about the card. In loopback the "card" shares
  // the host's memory, and FreeBytes counts that. kSplitHostReserve guards the host itself.
  opts.max_segments = uint32_t(kQsaMaxSegments);
  const uint64_t segment = uint64_t(opts.pages_per_segment) * opts.page_payload_bytes;
  // The slots exist, their MTP caches may not. The slab adds an overflow page for each slot, a staging page and tables.
  constexpr uint64_t kTables = uint64_t(64) << 20;
  uint64_t held = AdmissionReserveBytes() + uint64_t(opts.max_slots + 1) * opts.page_payload_bytes + kTables;
  for (const auto& state : sequences_)
    held += MissingMtpCacheBytes(state->mtp_capacity, state->compact_state, state->qc.contains(kLayers), qsa_pool_bf16_,
                                 qsa_kv_layout_);
  const uint64_t free = split::FreeBytes(split::Runtime::Card());
  const uint64_t fits = free > held ? (free - held) / segment : 0;
  // A request may use the whole --ctx, so one full context fits, or the server does not start.
  const uint64_t need = crucible::SplitContextSegments(uint64_t(ctx_), opts.pages_per_segment, kKvPageTokens);
  const std::string refusal = crucible::SplitPoolRefusal(uint64_t(ctx_), need, fits, opts.max_segments);
  if (!refusal.empty())
    throw crucible::AdmissionRefused(refusal + crucible::FatalText(
        "%.2f GiB free on the card, %.2f GiB held for plans, draft head, MTP caches and the reserve, and "
        "one segment needs %.2f GiB; reduce --ctx or --streams, or free memory",
        double(free) / (1ull << 30), double(held) / (1ull << 30), double(segment) / (1ull << 30)));
  // Fixed size: the pool grows and shrinks by the free host memory.
  opts.max_segments = opts.min_segments = uint32_t(std::min<uint64_t>(opts.max_segments, fits));
  std::fprintf(stderr, "split K/V pool: %u segments, %.2f GiB on the card, %llu positions for all slots and the cache, %s\n",
               opts.max_segments, double(opts.max_segments * segment) / (1ull << 30),
               static_cast<unsigned long long>(opts.max_segments) * opts.pages_per_segment * kKvPageTokens,
               crucible::SplitPoolContexts(opts.max_segments, need, uint64_t(ctx_)).c_str());
}

Engine::ExpertScope::ExpertScope(Engine& engine)
    : e(engine), device(engine.split_->Experts()), prof(std::exchange(engine.prof_, false)) {
  if (e.split_wake_ && e.in_prefill_) e.split_wake_->Stop();
  Swap();
}
Engine::ExpertScope::~ExpertScope() {
  Swap();
  e.prof_ = prof;
}
void Engine::ExpertScope::Swap() noexcept {
  MoeSide& s = e.split_experts_->Side();
  std::swap(e.x_, s.x);
  std::swap(e.rlog_, s.rlog);
  std::swap(e.wts_, s.wts);
  std::swap(e.abl_y_, s.y);
  std::swap(e.partial_, s.partial);
  std::swap(e.xh_, s.xh);
  std::swap(e.sel_moe_, s.sel);
  std::swap(e.map_, s.map);
  std::swap(e.mapj_, s.mapj);
  std::swap(e.rowl_, s.rowl);
  std::swap(e.moe_done_, s.done);
  std::swap(e.moe_sg_ctl_, s.sg_ctl);
  std::swap(e.moe_sync_, s.moe_sync);
  std::swap(e.partial_capacity_, s.partial_cap);
  std::swap(e.xh_capacity_, s.xh_cap);
  std::swap(e.pf_moe_, s.pf);
  std::swap(e.buffers_, s.buffers);
  std::swap(e.expert_items_, e.split_expert_items_);
}

Engine::LaneScope::LaneScope(Engine& engine, int lane_index, int offset, int count)
    : e(engine), H(e.pf_H_), post(e.post_), rows(e.rows_), lane(e.pf_lane_), cut(e.pf_cut_.cut) {
  if (offset) {
    // Rows of a launch of several lanes are always in the padded buffer (PrefillLanes::Plan).
    if (!H || count <= kMaxRows) throw std::logic_error("split prefill: a second lane needs the padded residual");
    const size_t row_bytes = size_t(e.pf_hstride_) * (e.pf_pass_h_fp16_ ? sizeof(uint16_t) : sizeof(float));
    e.pf_H_ = reinterpret_cast<float*>(reinterpret_cast<char*>(H) + size_t(offset) * row_bytes);
    e.post_ = post + size_t(offset) * kStreams;
    e.rows_ = rows + size_t(offset) * kPleHeads;
  }
  e.pf_lane_ = lane_index;
  e.pf_cut_.cut = cut > offset && cut <= offset + count ? cut - offset : 0;
}
Engine::LaneScope::~LaneScope() {
  e.pf_H_ = H;
  e.post_ = post;
  e.rows_ = rows;
  e.pf_lane_ = lane;
  e.pf_cut_.cut = cut;
}

// Cuts a lane batch and checks it on the host, before any stream changes. Returns whether its residual is fp16.
bool Engine::CutLaneBatch(const std::vector<PrefillLaneSpan>& spans) {
  const int count = int(spans.size());
  if (count < 1 || count > PrefillLaneBatchLanes() || pf_join_set_)
    throw std::logic_error("prefill lane batch: invalid launch");
  std::vector<int> lane_rows(spans.size());
  for (int i = 0; i < count; ++i) lane_rows[i] = spans[i].rows;
  pf_lanes_.PlanBatch(lane_rows, pf_lane_rows_, split_experts_->Lanes());
  pf_lane_batch_ = true;
  // One buffer has one format, and each lane must keep the format of its own launch.
  const bool h_fp16 = CanUseFp16PrefillH(lane_rows[0], abl_y_ != nullptr);
  for (int i = 0; i < count; ++i) {
    const PrefillLaneSpan& span = spans[i];
    if (CanUseFp16PrefillH(span.rows, abl_y_ != nullptr) != h_fp16)
      throw std::logic_error("prefill lane batch: lanes with different residual formats");
    for (int j = 0; j < i; ++j)
      if (spans[j].stream == span.stream && !pf_border_.On())
        throw std::logic_error("prefill lane batch: one stream in two lanes");
    SelectStream(span.stream);
    if (ActivePassLoop() > 0) throw std::logic_error("prefill lane batch: a looped stream");
    if (!ContextRowsFit((int)Length(), span.rows, sequence_->EffectiveCapacity(0), pf_room_rows_) ||
        !ValidTokenIds(std::span<const int>(span.tokens, span.rows), kVocab))
      throw std::logic_error("prefill lane batch: rows outside the context or the vocabulary");
  }
  return h_fp16;
}

// The rows of a lane batch: into the state of each stream, then to the device. Starts the PLE gather of lane 0.
void Engine::UploadLaneBatch(const std::vector<PrefillLaneSpan>& spans) {
  const int count = int(spans.size()), extent = pf_lanes_.Extent();
  for (int i = 0; i < count; ++i) {
    const PrefillLaneSpan& span = spans[i];
    SelectStream(span.stream);
    EnsureGdnFp32(*sequence_);
    CheckRopeRows(sequence_->hist.size(), span.rows, sequence_->rope_mode);
    const std::string error = sequence_->retained.Forward(span.rows, 0, span.rows);
    if (!error.empty()) throw std::logic_error("prefill lane batch: " + error);
    pf_lane_streams_[i] = span.stream;
    pf_lane_pos0_[i] = int(sequence_->hist.size());
    sequence_->hist.insert(sequence_->hist.end(), span.tokens, span.tokens + span.rows);
  }
  if (!pf_host_tokens_) pf_host_tokens_ = std::make_unique<PinnedInputBuffer<int, kMaxPrefillLaunchRows>>();
  if (!pf_host_rows_) pf_host_rows_ = std::make_unique<PinnedInputBuffer<int64_t, kMaxPrefillLaunchRows * 16>>();
  // The rows between a short lane and the next one stay zero. No kernel reads them.
  std::vector<int> tokens(size_t(extent), 0);
  for (int i = 0; i < count; ++i) std::copy_n(spans[i].tokens, spans[i].rows, tokens.data() + pf_lanes_.Offset(i));
  pf_host_tokens_->CopyTo(tok_, tokens.data(), extent);
  pf_host_rows_->FillTo(rows_, extent * 16, [&](int64_t* rows) {
    std::fill_n(rows, size_t(extent) * 16, int64_t(0));
    for (int i = 0; i < count; ++i) {
      const int at = BindLane(i, 0);
      PleRows(at, spans[i].rows, rows + size_t(pf_lanes_.Offset(i)) * 16);
    }
  });
  PleRowsUploaded(pf_host_rows_->data(), pf_lanes_.Rows(0) * 16);
}

std::vector<int> Engine::PrefillLaneBatch(std::vector<PrefillLaneSpan>& spans, const PrefillBetween* between) {
  const LanePlanPins plan_pins(*this);
  const bool h_fp16 = CutLaneBatch(spans);
  const int count = int(spans.size());
  InPrefillScope prefill_scope(in_prefill_, true, pf_pass_h_fp16_, h_fp16);
  SettlePleSide();
  pf_cut_ = {};
  pf_cut_done_.clear();
  PlanPrefillLanes(h_fp16);
  ClaimPromptCopies();
  pass_wait_.Begin(pf_lanes_.Extent() >= crucible::runtime::kLongPassMinRows);
  UploadLaneBatch(spans);
  if (between && !InterleaveAllowed(spans[0].rows, kMaxRows, PrefillH(spans[0].rows) != H_)) between = nullptr;
  Mark("start");
  std::array<int, crucible::kMaxPrefillLanes> last_first{};  // Prefill's `first` of the last layer, for each lane
  for (int i = 0; i < count; ++i) {
    const int rows = spans[i].rows, ldh = PrefillHStride(rows);
    const LaneScope lane(*this, i, pf_lanes_.Offset(i), rows);
    const int* const ids = tok_ + pf_lanes_.Offset(i);
    if (h_fp16) EmbedFp16Kernel<<<dim3(kHidden / 256, rows), 256>>>(m_.embed, ids, PrefillHFp16(rows), ldh);
    else EmbedKernel<<<dim3(kHidden / 256, rows), 256>>>(m_.embed, ids, PrefillH(rows), ldh);
    last_first[i] = PrefillPrunes(rows, spans[i].predict, spans[i].keep, "")
                        ? rows
                        : PrefillFirstRow(rows, spans[i].predict, spans[i].keep, "");
  }
  Mark("embed");
  loop_pass_ = 0;
  int live = count;
  const std::array<int, crucible::kMaxPrefillLanes> all{};
  RunTrunk(
      [&](int) {
        SplitPromptPle(0, h_fp16);
        Mark("ple");
      },
      [&](int l) {
        if (!live) return;
        const auto& firsts = l == kLayers - 1 ? last_first : all;
        RunPrefillSteps(pf_lanes_.BatchLayer(l, split_experts_->Remote(l), {firsts.data(), size_t(count)}), 0);
      },
      [&](int l) {
        if (!live) return;
        const bool pass = between && InterleaveAfterLayer(l, between->every, kLayers);
        if (pass || l == kLayers - 1 || kDebugReadsRows) RunPrefillSteps(pf_lanes_.Flush(), 0);
        if (!pass) return;
        const crucible::runtime::PassWait<crucible::runtime::StreamEvent>::Pause wait_pause(pass_wait_);
        const std::string scope = profile_scope_;
        // The decode pass selects its own streams; every step of this launch selects the stream of its lane.
        std::array<bool, crucible::kMaxPrefillLanes> before{};
        for (int i = 0; i < count; ++i) before[i] = spans[i].ended;
        between->run();
        if (l < kLayers - 1) ClaimPromptCopies();
        profile_scope_ = scope;
        loop_active_passes_ = 0;
        loop_pass_ = 0;
        for (int i = 0; i < count; ++i)
          if (spans[i].ended && !before[i]) {
            pf_lanes_.Drop(i);
            --live;
          }
      });
  last_prefill_rows_ = pf_lanes_.Extent();
  last_prefill_h_fp16_ = h_fp16;
  auto results = LaneBatchHeads(spans, h_fp16);
  SelectStream(spans.back().stream);
  return results;
}

bool Engine::CanJoinTail() const {
  return split_ && split_->options().join_tail && CardCheckpoint() && PrefillLaneBatchLanes() >= 2 && !interleave_check_ &&
         !NumericsExact() && !pf_gdn_micro_ && !prefill::GdnEager() && pf_gdn_prog_ && prefill::GdnWyWmmaFits() &&
         !sequence_->gdn_lazy && !sequence_->gdn_bf16 && sequence_->borrowed_gdn_layers.empty();
}

std::vector<int> Engine::PrefillTail(const PrefillLaneSpan& head, const PrefillLaneSpan& tail,
                                     std::span<const std::pair<int32_t, int32_t>> pages) {
  SelectStream(head.stream);
  if (!CanJoinTail() || head.stream != tail.stream) throw std::logic_error("prompt tail join: not possible here");
  std::vector<std::pair<const void*, size_t>> parts;
  for (const auto& span : sequence_->FixedSpans()) parts.emplace_back(span.pointer, span.bytes);
  pf_border_.Begin(sequence_->FixedSlabBase(), std::move(parts));
  pf_border_pages_ = pages;
  try {
    std::vector<PrefillLaneSpan> spans{head, tail};
    auto greedy = PrefillLaneBatch(spans);  // ends with a host wait and CheckSplit
    if (sequence_->gdn_lazy) throw std::logic_error("prompt tail join: a lazy GDN state");
    pf_border_.End();
    return greedy;
  } catch (...) {
    pf_border_.Cancel();
    throw;
  }
}

void Engine::CaptureBorder(int li) {
  if (!m_.L[li].attn) {
    CapturePart(sequence_->gstate.at(li));
    CapturePart(sequence_->ghist.at(li));
    CapturePart(sequence_->gpend.at(li));
    return;
  }
  for (const auto& [own, shared] : pf_border_pages_)
    paged_kv_slab_->CopyLayerPage(QsaUnifiedKvSlab::TrunkQsaIndex(li), own, shared);
}

// The heads of a lane batch and its host wait. Returns the greedy IDs.
std::vector<int> Engine::LaneBatchHeads(const std::vector<PrefillLaneSpan>& spans, bool h_fp16) {
  const int count = int(spans.size());
  // The heads as in Prefill, from the last lane to the first: each uses row 0 of logits_ before its copy to row i.
  bool any = false;
  auto* const scores = confidence_ ? confidence_->BeginPrefill(count) : nullptr;
  for (int i = count - 1; i >= 0; --i) {
    if (!spans[i].predict || spans[i].ended) continue;
    any = true;
    BindLane(i, 0);
    const int rows = spans[i].rows, head_row = rows - 1, ldh = PrefillHStride(rows);
    {
      const LaneScope lane(*this, i, pf_lanes_.Offset(i), rows);
      float* row = PrefillH(rows) + size_t(head_row) * ldh;
      if (h_fp16) {
        Fp16RowsToFp32Kernel<<<dim3(kWide / 1024, 1), 256>>>(PrefillHFp16(rows, head_row), ldh, H_, kWide, 1);
        row = H_;
      }
      HcReadR<1>(m_.final_hc, false, head_row, row);
    }
    HIP_OK(hipMemcpyAsync(x_, x_ + size_t(head_row) * kHidden, kHidden * sizeof(float), hipMemcpyDeviceToDevice, 0));
    RunGroup(pf_head_, true, true);
    if (lm_head_lora_.dev.Valid())
      crucible::LaunchLmHeadLoraAdd(lm_head_lora_.dev, x_, kHidden, logits_, kVocab, lm_head_lora_.mid, 1, 0);
    LaunchHeadArgmax(logits_, 1, ids_ + i, partial_, scores ? scores + i : nullptr);
    if (i > 0)
      HIP_OK(hipMemcpyAsync(logits_ + size_t(i) * kVocab, logits_, kVocab * sizeof(float), hipMemcpyDeviceToDevice, 0));
  }
  Mark("head");
  SleepForDevice();
  Collect();
  HIP_OK(hipDeviceSynchronize());
  FinishPleGather();
  CheckSplit();
  for (int i = 0; interleave_check_ && i < count; ++i) {
    if (spans[i].ended) continue;
    BindLane(i, 0);
    const LaneScope lane(*this, i, pf_lanes_.Offset(i), spans[i].rows);
    CheckChunk(pf_lane_pos0_[i], spans[i].rows, spans[i].predict, i);
  }
  std::vector<int> results(spans.size(), -1);
  if (any) {
    std::vector<int> ids(spans.size(), -1);
    HIP_OK(hipMemcpy(ids.data(), ids_, ids.size() * sizeof(int), hipMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i) {
      if (!spans[i].predict || spans[i].ended) continue;
      results[i] = ids[i];
      sampling::RequireFiniteHeadIds(std::span<const int>(&results[i], 1));
    }
  }
#if CRUCIBLE_DEBUG_NONFINITE & 1
  RequireNoNonfiniteSites();
#endif
  return results;
}

split::Hop Engine::SplitMoeOut(int li, const Layer& L, const LayerGroups& G, int R, bool sg_stage, bool stage,
                               split::HopNote note) {
  const auto route = [&] {
    if (!MoeOverrideActive()) MoeRouteKernel<<<R, kExperts>>>(rlog_, sel_moe_, wts_);
    else MoeRouteDynKernel<<<R, kExperts>>>(rlog_, sel_moe_, wts_, moe_top_k_, moe_alpha_norm_ ? 1 : 0);
  };
  // The wire carries the router logits, not the ids. A route dump or a count reads the ids on the card.
  if (route_dump_ || ecount_) {
    route();
    if (route_dump_) DumpRoutes(li, R);
    if (ecount_) CountExpertsKernel<<<1, 32>>>(sel_moe_, R, ecount_, moe_top_k_);
  }
  const split::Hop hop = split_experts_->DecodeOut(R, x_, rlog_, note);
  {
    const ExpertScope experts(*this);
    if (sg_stage) {
      MoeSgStage(L, G, R, true, false);
    } else if (stage) {
      MoeStage(L, G, true, false);
    } else {
      route();
      MoeRows(li, L, G, R, false, false, true);
    }
  }
  split_experts_->DecodeBack(hop, R);
  // After the last hop of the pass, in both lanes. The next pass starts after the drafts.
  if (!split_experts_->Remote(li + 1) && note.lane != 1) WakeExperts();
  return hop;
}

bool Engine::SplitMoe(int li, const Layer& L, const LayerGroups& G, int R, bool sg_stage, bool stage) {
  if (!split_ || !split_experts_->Remote(li)) return false;
  if (lane_out_) {  // RunLanedTrunk holds the guard
    lane_hops_[lane_index_] = {SplitMoeOut(li, L, G, R, sg_stage, stage, {unsigned(lane_index_) + 1, unsigned(lane_users_)}), R};
    return true;
  }
  // The trace names lane and users only with dlanes=2: without the key its lines stay as they were.
  const size_t users = !lane_H_ ? 0 : VerificationSpansActive() ? verify_spans_.size() : batch_streams_.empty() ? 1 : batch_streams_.size();
  split::AbortGuard guard(*split_, "an exception in a decode hop");
  const split::Hop hop = SplitMoeOut(li, L, G, R, sg_stage, stage, {0, unsigned(users)});
  split_experts_->DecodeInject(hop, R, post_, H_, kWide);
  guard.Done();
  Mark("moe_split");
  return true;
}

#include "split_decode_lanes.inc"

#endif  // QWEN4_MODEL_TARGET
