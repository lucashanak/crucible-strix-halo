// Standalone translation unit of the Flash-Next expert side: SplitExperts (runtime/split_experts.h) and its hop kernels.
#define MODULAR_BUILD 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include <algorithm>
#include <stdexcept>
#include <string>

#include "../layers/moe_sg.h"
#include "../layers/moe_stage.h"
#include "../layers/split_experts_kernels.h"
#include "split_experts.h"
#include "stage_plan.h"

namespace crucible {
namespace {

using split::Way;

constexpr std::uint32_t kXRow = kHidden * sizeof(__half);       // x on both wires
constexpr std::uint32_t kLogitRow = kSplitLogits * sizeof(float);
constexpr std::uint32_t kYRow = kHidden * sizeof(float);        // y, back
static_assert(kXRow + kLogitRow == 7172 && kYRow == kWide);

// Checked before anything is allocated: the job tables of the decode kernels are laid out for kPackedRows rows.
void CheckShape(const SplitExperts::Shape& s) {
  if (s.decode_slots < 1 || s.decode_slots > 2 || s.decode_rows < 1 || s.decode_rows > kPackedRows || s.lane_rows < 0 || s.lanes < 1 ||
      s.lanes > kMaxPrefillLanes || s.moe_capacity < 1 || s.moe_capacity > kExperts)
    throw std::logic_error("SplitExperts: invalid shape");
}

// Offsets of the prompt wire. They depend on the slot's capacity only: a receive that runs after a timeout must never
// put another part into the id buffer, because ids are addresses.
struct PromptWire {
  std::uint32_t ids_row, wts_row, wts_at, x_at, out_bytes, back_bytes;
  explicit PromptWire(const SplitExperts::Shape& s)
      : ids_row(s.moe_capacity * sizeof(int)), wts_row((s.moe_capacity + 1) * sizeof(float)) {
    const std::uint64_t rows = s.lane_rows;
    const auto align = [](std::uint64_t n) { return (n + 255) / 256 * 256; };
    const std::uint64_t w = align(rows * ids_row), x = w + align(rows * wts_row);
    if (x + rows * kXRow > UINT32_MAX || rows * kYRow > UINT32_MAX)
      throw std::logic_error("SplitExperts: too many lane rows");
    wts_at = w;
    x_at = x;
    out_bytes = x + rows * kXRow;
    back_bytes = rows * kYRow;
  }
  std::uint64_t StageBytes() const { return std::uint64_t(out_bytes) + back_bytes; }  // the card's staging of one slot
};

// Sizes on the experts' device: what the engine's constructor gives its own members of the same name, for the rows that
// the experts see.
struct SideSizes {
  std::size_t rows, x, rlog, wts, y, sel, maps, rowl, done, partial, xh;  // elements
  MoePlan scratch;                                                       // bytes
  explicit SideSizes(const SplitExperts::Shape& s) {
    const int k = s.moe_capacity;
    const std::size_t jobs = MoeExpertJobs(kPackedRows, k), lane = s.lane_rows;
    rows = std::max<std::size_t>(kPackedRows, lane);
    x = std::size_t(kPackedRows) * kHidden;
    rlog = std::size_t(kPackedRows) * kSplitLogits;
    wts = rows * (k + 1);
    y = rows * kHidden;
    sel = rows * k;
    maps = std::size_t(kPackedRows) * k;
    rowl = jobs * kMaxRows;
    done = jobs;
    partial = std::max(s.partial_floats, jobs * kMaxRows * (2 * kMoeInter + kHidden));
    xh = std::max({s.xh_halves, MoeDownXhOffset(k) + MoeDownHalves(kPackedRows, k), lane * kHidden});
    StageInputs in;
    in.capacity = rows;
    in.launch = lane;
    in.bulk = lane > 0;
    in.moe_slots = s.moe_slots;
    in.moe_all_tile = s.moe_all_tile;
    scratch = PlanMoe(in);
  }
  std::uint64_t RowBytes(int k) const {
    return (x + rlog + wts + y) * sizeof(float) + (sel + 2 * maps + rowl) * sizeof(int) +
           (done + MoeSgCtlWords(k) + kMoeStageWords) * sizeof(unsigned);
  }
  std::uint64_t JobBytes() const { return partial * sizeof(float) + xh * sizeof(__half); }
};

constexpr std::uint64_t DecodeWireBytes() { return std::uint64_t(kPackedRows) * (kXRow + kLogitRow + kYRow); }

}  // namespace

struct SplitExperts::State {
  struct Staging {
    int* ids;
    float* wts;
    __half* x;
    float* y;
  };

  State(split::Runtime& runtime, const Shape& s)
      : rt(runtime),
        shape(s),
        wire(s),
        decode(runtime, {"fn_decode", kPackedRows * (kXRow + kLogitRow), kPackedRows * kYRow, shape.decode_slots, false}) {
    const SideSizes n(s);
    MoeSide& m = side;
    m.x = Experts<float>(n.x);
    m.rlog = Experts<float>(n.rlog);
    m.wts = Experts<float>(n.wts);
    m.y = Experts<float>(n.y);
    m.sel = Experts<int>(n.sel);
    m.map = Experts<int>(n.maps);
    m.mapj = Experts<int>(n.maps);
    m.rowl = Experts<int>(n.rowl);
    m.done = Experts<unsigned>(n.done);
    m.sg_ctl = Experts<unsigned>(MoeSgCtlWords(s.moe_capacity));
    m.moe_sync = Experts<unsigned>(kMoeStageWords);
    m.partial = Experts<float>(m.partial_cap = n.partial);
    m.xh = Experts<__half>(m.xh_cap = n.xh);
    if (s.lane_rows > 0) {
      char* at = Experts<char>(n.scratch.bytes);
      m.pf.pg = reinterpret_cast<float*>(at + n.scratch.pg);
      m.pf.pu = reinterpret_cast<float*>(at + n.scratch.pu);
      m.pf.pd = reinterpret_cast<float*>(at + n.scratch.pd);
      m.pf.xg = reinterpret_cast<__half*>(at + n.scratch.xg);
      m.pf.xu = reinterpret_cast<__half*>(at + n.scratch.xu);
      m.pf.xd = reinterpret_cast<__half*>(at + n.scratch.xd);
      prompt = std::make_unique<split::Channel>(
          rt, split::ChannelShape{"fn_prompt", wire.out_bytes, wire.back_bytes, s.lanes, true});
      for (int l = 0; l < s.lanes; ++l) {
        const split::DeviceMemory& d = memory.emplace_back(rt.Card(), wire.StageBytes(), true);
        stage[l] = {d.As<int>(), d.As<float>(wire.wts_at), d.As<__half>(wire.x_at), d.As<float>(wire.out_bytes)};
      }
    }
    // While an ExpertScope is open the engine has swapped `side` with its own members. The hops use these copies.
    x = m.x, rlog = m.rlog, wts = m.wts, y = m.y, sel = m.sel, xh = m.xh;
  }
  // The kernels in flight use this memory.
  ~State() { rt.Drain(); }

  template <class T>
  T* Experts(std::size_t n) {
    const split::DeviceMemory& d = memory.emplace_back(rt.Experts(), n * sizeof(T), true);
    side.buffers.push_back({d.Data(), n * sizeof(T)});
    return d.As<T>();
  }

  void CheckDecode(int R) const {
    if (R < 1 || R > shape.decode_rows)
      throw std::logic_error("SplitExperts: decode hop of " + std::to_string(R) + " rows");
  }
  split::Channel& Prompt(int rows) const {
    if (!prompt || rows < 1 || rows > shape.lane_rows)
      throw std::logic_error("SplitExperts: prompt hop of " + std::to_string(rows) + " rows");
    return *prompt;
  }

  split::Runtime& rt;
  const Shape shape;
  const PromptWire wire;
  std::vector<split::DeviceMemory> memory;  // both devices
  MoeSide side;
  Staging stage[kMaxPrefillLanes]{};  // card, by slot of the prompt channel
  float *x = nullptr, *rlog = nullptr, *wts = nullptr, *y = nullptr;
  int* sel = nullptr;
  __half* xh = nullptr;
  split::Channel decode;
  std::unique_ptr<split::Channel> prompt;
};

SplitExperts::SplitExperts(split::Runtime& runtime, const Shape& shape) : runtime_(&runtime) {
  CheckShape(shape);
  state_ = std::make_shared<State>(runtime, shape);
}

std::vector<split::Need> SplitExperts::Needs(const Shape& shape) {
  CheckShape(shape);
  const SideSizes n(shape);
  const PromptWire wire(shape);
  const std::uint64_t lanes = shape.lanes;
  return {{"expert rows and job maps", false, n.RowBytes(shape.moe_capacity)},
          {"expert decode scratch", false, n.JobBytes()},
          {"expert prefill scratch", false, n.scratch.bytes},
          // Host memory, which the integrated GPU shares.
          {"pinned hop buffers", false, std::uint64_t(shape.decode_slots) * DecodeWireBytes() + (shape.lane_rows ? lanes * wire.StageBytes() : 0)},
          {"prompt hop staging", true, shape.lane_rows ? lanes * wire.StageBytes() : 0}};
}

MoeSide& SplitExperts::Side() { return state_->side; }
bool SplitExperts::Remote(int layer) const { return layer >= 0 && layer < kLayers - runtime_->options().card_layers; }
int SplitExperts::Lanes() const { return state_->shape.lanes; }

split::Hop SplitExperts::DecodeOut(int R, const float* x, const float* rlog, split::HopNote note) {
  State& s = *state_;
  s.CheckDecode(R);
  split::AbortGuard guard(s.rt, "decode hop to the experts");
  const split::Hop hop = s.decode.Begin(note);
  std::uint32_t* wx = reinterpret_cast<std::uint32_t*>(s.decode.Host(hop, Way::kOut));
  float* wlog = reinterpret_cast<float*>(s.decode.Host(hop, Way::kOut) + std::size_t(kPackedRows) * kXRow);
  {
    const split::DeviceScope card(split::Runtime::Card());
    const split::Signal signal = s.decode.Publish(hop, Way::kOut, R);
    SplitDecodePackKernel<<<R, kSplitThreads>>>(x, rlog, wx, wlog, signal);
    HIP_OK(hipGetLastError());
  }
  s.rt.OnExperts([&] {
    const split::Gate gate = s.decode.Await(hop, Way::kOut);
    SplitDecodeUnpackKernel<<<R, kSplitThreads>>>(gate, wx, wlog, s.x, s.rlog);
    HIP_OK(hipGetLastError());
  });
  guard.Done();
  return hop;
}

split::Gate SplitExperts::NextDecode() const { return state_->decode.Ahead(); }

void SplitExperts::DecodeBack(const split::Hop& hop, int R) {
  State& s = *state_;
  s.CheckDecode(R);
  split::AbortGuard guard(s.rt, "decode hop from the experts");
  s.decode.Send(hop, Way::kBack, {{s.y, 0, R * kYRow}});
  guard.Done();
}

void SplitExperts::DecodeInject(const split::Hop& hop, int R, const float* post, float* H, int ldh) {
  State& s = *state_;
  s.CheckDecode(R);
  split::AbortGuard guard(s.rt, "decode inject");
  const split::DeviceScope card(split::Runtime::Card());
  const split::Gate gate = s.decode.Await(hop, Way::kBack);
  const float* wy = reinterpret_cast<const float*>(s.decode.Host(hop, Way::kBack));
  SplitDecodeInjectKernel<<<R, kSplitThreads>>>(gate, wy, post, H, ldh);
  HIP_OK(hipGetLastError());
  s.decode.End(hop);
  guard.Done();
}

void SplitExperts::ClaimPromptCopies() {
  if (state_->prompt) state_->prompt->Claim();
}

split::Hop SplitExperts::PromptOut(int rows, const __half* xh, const int* sel, const float* wts) {
  State& s = *state_;
  split::Channel& prompt = s.Prompt(rows);
  split::AbortGuard guard(s.rt, "prompt hop to the experts");
  const split::Hop hop = prompt.Begin();
  const State::Staging& st = s.stage[hop.slot];
  const std::uint32_t ids_bytes = rows * s.wire.ids_row, wts_bytes = rows * s.wire.wts_row, x_bytes = rows * kXRow;
  {
    const split::DeviceScope card(split::Runtime::Card());
    const std::size_t xq = x_bytes / sizeof(uint4);
    const int grid = static_cast<int>(std::min<std::size_t>((xq + kSplitThreads - 1) / kSplitThreads, 512));
    SplitPromptStageKernel<<<grid, kSplitThreads>>>(
        reinterpret_cast<const uint4*>(xh), reinterpret_cast<uint4*>(st.x), xq,
        reinterpret_cast<const std::uint32_t*>(sel), reinterpret_cast<std::uint32_t*>(st.ids), ids_bytes / 4,
        reinterpret_cast<const std::uint32_t*>(wts), reinterpret_cast<std::uint32_t*>(st.wts), wts_bytes / 4);
    HIP_OK(hipGetLastError());
  }
  prompt.SendBulk(hop, Way::kOut,
                  {{st.ids, 0, ids_bytes}, {st.wts, s.wire.wts_at, wts_bytes}, {st.x, s.wire.x_at, x_bytes}});
  prompt.ReceiveBulk(hop, Way::kOut,
                     {{s.sel, 0, ids_bytes}, {s.wts, s.wire.wts_at, wts_bytes}, {s.xh, s.wire.x_at, x_bytes}});
  guard.Done();
  return hop;
}

void SplitExperts::PromptBack(const split::Hop& hop, int rows) {
  State& s = *state_;
  split::Channel& prompt = s.Prompt(rows);
  split::AbortGuard guard(s.rt, "prompt hop from the experts");
  prompt.SendBulk(hop, Way::kBack, {{s.y, 0, rows * kYRow}});
  prompt.ReceiveBulk(hop, Way::kBack, {{s.stage[hop.slot].y, 0, rows * kYRow}});
  guard.Done();
}

void SplitExperts::PromptInject(const split::Hop& hop, int rows, const float* post, void* H, int ldh, bool h_fp16) {
  State& s = *state_;
  split::Channel& prompt = s.Prompt(rows);
  split::AbortGuard guard(s.rt, "prompt inject");
  prompt.Join(hop);
  const split::DeviceScope card(split::Runtime::Card());
  const float* y = s.stage[hop.slot].y;
  const int grid = (rows * kSplitCombBlocks * 32 + kSplitThreads - 1) / kSplitThreads;
  if (h_fp16) SplitPromptInjectKernel<true><<<grid, kSplitThreads>>>(rows, y, post, H, ldh);
  else SplitPromptInjectKernel<false><<<grid, kSplitThreads>>>(rows, y, post, H, ldh);
  HIP_OK(hipGetLastError());
  prompt.End(hop);
  guard.Done();
}

}  // namespace crucible
