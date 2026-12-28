// The decode lanes of the split: definitions of the members in split_decode_members.inc. Included by split_engine.inc.

void Engine::CheckDecodeLaneSwitches(std::string& bad) const {
  if (split_->options().dlanes < 2) return;
  // Loops, ablation and a LoRA on lm_head stop every split. These two only stop the lanes.
  if (split_->options().card_layers) bad += std::string(bad.empty() ? "" : ", ") + "dlanes=2 with local=N";
  const char* const dump = crucible::SwitchText("CRUCIBLE_ROUTE_DUMP");
  if (dump && *dump) bad += std::string(bad.empty() ? "" : ", ") + "dlanes=2 with CRUCIBLE_ROUTE_DUMP";
  // A lane may have one row, and the cut is proved for the verify kernel alone: PlanLanes would run every such pass as one.
  if (GdnVerifyMinRows() != 1) bad += std::string(bad.empty() ? "" : ", ") + "dlanes=2 with CRUCIBLE_GDN_VERIFY other than 1";
}

uint64_t Engine::DecodeLaneBytes() const {
  if (!split_ || split_->options().dlanes < 2) return 0;
  const uint64_t rows = crucible::DecodeLaneRoom{crucible::LaneCaps(split_->options().dlane_users)}.Rows();
  return rows * ((kWide + kStreams) * sizeof(float) + kLayers * sizeof(LinJob));
}

void Engine::OpenDecodeLanes() {
  if (!split_ || split_->options().dlanes < 2) return;
  lane_room_.caps = crucible::LaneCaps(split_->options().dlane_users);
  lane_H_ = Scratch<float>(size_t(lane_room_.Rows()) * kWide);
  lane_post_ = Scratch<float>(size_t(lane_room_.Rows()) * kStreams);
  lane_page_.Open(split_->options().dlane_test);
}

void Engine::WarmDecodeLanes() {
  if (!lane_H_ || !lane_plans_[0].empty()) return;
  std::vector<LinJob> jobs;
  struct Place {
    Group* group;
    size_t at;
  };
  std::vector<Place> places;
  int plans = 0;
  for (int lane = 0; lane < crucible::kDecodeLanes; ++lane) {
    lane_plans_[lane].resize(size_t(lane_room_.caps.rows[lane]) + 1);
    for (int rows = 1; rows <= lane_room_.caps.rows[lane]; ++rows) {
      if (!plans_.contains(rows)) continue;  // WarmPlans decides how wide a pass can get
      const Plans& joint = PlansFor(rows);
      auto plan = std::make_unique<DecodeLanePlan>();
      const size_t first = size_t(lane_room_.First(lane, rows));
      for (Group& to : plan->a_out) {
        const Group& from = joint.L[&to - plan->a_out].a_out;
        if (from.jobs.size() != 1 || from.jobs[0].epi != kEpiResidual || from.jobs[0].dst != H_ || from.jobs[0].aux != post_)
          crucible::SwitchFatal("CRUCIBLE_SPLIT dlanes=2: an output projection of this checkpoint does not add to the residual rows");
        to = from;
        to.jobs[0].dst = lane_H_ + first * kWide;
        to.jobs[0].aux = lane_post_ + first * kStreams;
        places.push_back({&to, jobs.size()});
        jobs.push_back(to.jobs[0]);
      }
      lane_plans_[lane][size_t(rows)] = std::move(plan);
      ++plans;
    }
  }
  LinJob* const device = Upload(jobs);
  for (const Place& place : places) {
    const bool front = place.group->d_front != nullptr;
    place.group->d_jobs = device + place.at;
    if (front) place.group->d_front = place.group->d_jobs;
  }
  std::fprintf(stderr,
               "split: two decode lanes for up to %d users, %d job plans (up to %d and %d rows), %.2f MiB on the card\n",
               split_->options().dlane_users, plans, lane_room_.caps.rows[0], lane_room_.caps.rows[1],
               double(DecodeLaneBytes()) / (1 << 20));
}

crucible::DecodeLanes Engine::PlanLanes(const std::vector<crucible::DecodeSpan>& spans, bool dump) {
  if (!lane_H_) return {};
  int rows = 0;
  for (const auto& span : spans) rows += span.rows;
  if (rows < 2 || warming_) return {};
  crucible::DecodeLanes lanes;
  if (lane_page_.On() && !dump && !ecount_ && !route_dump_ && loop_active_passes_ == 0)
    lanes = crucible::PlanDecodeLanes(spans, split_->options().dlane_users);
  for (int lane = 0; lane < crucible::kDecodeLanes && lanes.On(); ++lane) {
    bool fits = lane_plans_[lane].size() > size_t(lanes.rows[lane]) && lane_plans_[lane][size_t(lanes.rows[lane])];
    // The cut is proved for the verify kernel. GdnKernel and the wide pending rows have loops of their own.
    for (const auto& span : lanes.spans[lane]) fits = fits && GdnVerifyOn(span.rows) && !WidePend(span.rows, span.replay);
    if (!fits) lanes = {};
  }
  // A whole prompt chunk of a few rows commits all of them. It is no verify pass and does not count as one.
  if (lanes.On() || spans.size() > 1 || spans[0].commit < spans[0].rows) lane_page_.Count(lanes);
  return lanes;
}

crucible::DecodeLanes Engine::PlanLanes(int rows, int pos, int replay, int commit, bool dump) {
  if (!lane_H_ || !batch_streams_.empty()) return {};
  for (size_t s = 0; s < sequences_.size(); ++s)
    if (sequences_[s].get() == sequence_) return PlanLanes({{int(s), 0, pos, rows, replay, commit}}, dump);
  return {};
}

Engine::DecodeLaneRows::DecodeLaneRows(Engine& engine, crucible::DecodeLanes plan)
    : e(engine), lanes(std::move(plan)), H(engine.H_), post(engine.post_), moved(lanes.On()) {
  if (!moved) return;
  // The rows of both lanes are one block, which ends lane A where lane B starts.
  const size_t first = size_t(e.lane_room_.First(0, lanes.rows[0]));
  e.H_ = e.lane_H_ + first * kWide;
  e.post_ = e.lane_post_ + first * kStreams;
}

bool Engine::DecodeLaneRows::Trunk(const std::vector<crucible::DecodeSpan>& spans, const std::function<void(int)>& pre) {
  if (!moved) return false;
  e.RunLanedTrunk(lanes, pre);
  const float* from = e.H_;
  Restore();
  for (const int i : lanes.order) {
    const crucible::DecodeSpan& span = spans[size_t(i)];
    HIP_OK(hipMemcpyAsync(e.H_ + size_t(span.row) * kWide, from, sizeof(float) * size_t(span.rows) * kWide,
                          hipMemcpyDeviceToDevice, 0));
    from += size_t(span.rows) * kWide;
  }
  return true;
}

void Engine::DecodeLaneRows::Restore() noexcept {
  if (!moved) return;
  e.H_ = H;
  e.post_ = post;
  moved = false;
}

Engine::DecodeLaneScope::DecodeLaneScope(Engine& engine, const crucible::DecodeLanes& lanes, int lane)
    : e(engine), H(engine.H_), post(engine.post_), spans(lanes.spans[lane]) {
  const int rows = lanes.rows[lane];
  const size_t first = size_t(e.lane_room_.First(lane, rows));
  e.H_ = e.lane_H_ + first * kWide;
  e.post_ = e.lane_post_ + first * kStreams;
  e.verify_spans_.swap(spans);
  e.lane_out_ = e.lane_plans_[lane][size_t(rows)].get();
  e.lane_index_ = lane;
  e.lane_users_ = lanes.users;
}

Engine::DecodeLaneScope::~DecodeLaneScope() {
  e.H_ = H;
  e.post_ = post;
  e.verify_spans_.swap(spans);
  e.lane_out_ = nullptr;
}

void Engine::RunLanedTrunk(const crucible::DecodeLanes& lanes, const std::function<void(int)>& pre) {
  // Up to two hops are open between the launches of a layer. An exception anywhere leaves the devices out of step.
  split::AbortGuard guard(*split_, "an exception in the decode lanes");
  const Plans* const plans[] = {&PlansFor(lanes.rows[0]), &PlansFor(lanes.rows[1])};
  struct Steps {
    Engine& e;
    const crucible::DecodeLanes& lanes;
    const Plans* const* plans;
    void Inject(int lane) {
      const OpenDecodeHop& open = e.lane_hops_[lane];
      const size_t first = size_t(e.lane_room_.First(lane, open.rows));
      e.split_experts_->DecodeInject(open.hop, open.rows, e.lane_post_ + first * kStreams, e.lane_H_ + first * kWide, kWide);
      e.Mark("moe_split");
    }
    void Front(int lane, int layer) {
      const DecodeLaneScope scope(e, lanes, lane);
      e.Block(layer, e.m_.L[layer], plans[lane]->L[layer], lanes.rows[lane], 0, 0, 1);  // the spans hold the positions
    }
  } steps{*this, lanes, plans};
  crucible::DecodeLaneOrder order(steps);
  loop_pass_ = 0;
  RunTrunk(
      [&](int layer) {
        order.Flush();
        pre(layer);
      },
      [&](int layer) { order.Layer(layer); },
      [&](int layer) {
        if (layer == kLayers - 1) order.Flush();
      });
  guard.Done();
}
