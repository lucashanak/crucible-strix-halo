// CPU test of the prompt lanes of Nano (nlanes=2). It runs the real engine/model/nemochonk/split_lanes.h, prompt_lanes.h
// and prompt_hops.h with the real channel (split.hip) on the fake HIP of tests/split/fake. Only the kernels are small
// stand-ins: `Network` below has the members that split_lanes.h uses, and each kernel mixes one number for each row. The
// numbers stand at the first and the last bytes of a row at its real address, so a wrong offset, a missing event, a
// wrong order or scratch of the other lane gives other numbers than the launch as one.
// Not covered here: the code of the real kernels' callers in native_prefill_forward.h and gpu_forward.h. The stand-ins
// follow their contract; tests/nemochonk/split_live.cc compares the real ones.
#define SPLIT_FAKE_HIP 1
#ifndef NEMOCHONK_PREFILL_16K
#define NEMOCHONK_PREFILL_16K 1  // launches of 16,384 rows, as in the plugin
#endif
#include "../../engine/split/split.hip"
#include "fake/world.h"

#include <sys/mman.h>

#include <fstream>
#include <numeric>
#include <optional>

#include <span>
#include <string>

#include "../../engine/model/nemochonk/final_rows.h"
#include "../../engine/model/nemochonk/prompt_hops.h"
#include "../../engine/model/nemochonk/split_vision.h"

namespace crucible::nemochonk {
namespace kernels::native_wide {
enum class BufFormat : uint8_t { kFp32, kBf16, kPanelRaw, kPanelPrepared };
struct WideOutLayout {
  BufFormat x = BufFormat::kFp32, shortcut = BufFormat::kFp32;
  bool dsa_fused = false, dsa_q_norm = false;
};
struct HeldUpdate {
  const uint16_t* update = nullptr;
};
}  // namespace kernels::native_wide
namespace trunk {
enum class NativePrefill { kOff, kAll };
}
inline void Require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

using Fmt = kernels::native_wide::BufFormat;
constexpr int kSlots = 6, kCap = 60000, kScanRows = 8192, kTopk = 2048, kWindow = 16384;

inline uint64_t Mix(uint64_t h, uint64_t v) {
  h = (h ^ v) * 0x9e3779b97f4a7c15ull;
  return h ^ (h >> 29);
}
template <class... V>
uint64_t Hash(V... v) {
  uint64_t h = 77;
  ((h = Mix(h, uint64_t(v))), ...);
  return h;
}
// A row of `bytes` bytes holds its number at both ends.
inline void Put(void* row, size_t bytes, uint64_t v) {
  std::memcpy(row, &v, 8);
  std::memcpy(static_cast<uint8_t*>(row) + bytes - 8, &v, 8);
}
inline uint64_t Get(const void* row, size_t bytes) {
  uint64_t a, b;
  std::memcpy(&a, row, 8);
  std::memcpy(&b, static_cast<const uint8_t*>(row) + bytes - 8, 8);
  return a == b ? a : Mix(a, b);  // half overwritten: a number that no right run has
}
constexpr size_t kFp32 = kWidth * sizeof(float), kBf16 = kWidth * sizeof(uint16_t), kStream = 3 * kBf16;

template <class T>
struct Pages {  // rows are sparse, so only touched pages take memory
  explicit Pages(size_t n) : bytes(n * sizeof(T)) {
    data = static_cast<T*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(data != MAP_FAILED);
  }
  Pages(const Pages&) = delete;
  ~Pages() { munmap(data, bytes); }
  size_t bytes;
  T* data;
};

struct Layer {
  int index = 0, recurrent = 0, attention = 0;
  int dense = 0;
  struct { int moe_index; } experts;
  int first = 0;
  struct Read { bool read = false; } shortcut;
};

class Network;
struct SplitPrefillOps {
  static bool FastExperts(const Network&, int m) { return m > 8; }
};

struct FakeSplit {
  explicit FakeSplit(split::Runtime& rt)
      : runtime(rt), wire{PromptSlotRows(kPromptRows, 1)},
        ids(0, Room(SplitWire::kIdBytes), true), weights(0, Room(SplitWire::kWeightBytes), true),
        rows(0, Room(SplitWire::kBf16Row)), mixture(0, Room(SplitWire::kBf16Row)),
        in_ids(rt.Experts(), Room(SplitWire::kIdBytes), true), in_weights(rt.Experts(), Room(SplitWire::kWeightBytes), true),
        in_rows(rt.Experts(), Room(SplitWire::kBf16Row)), out(rt.Experts(), Room(SplitWire::kBf16Row)),
        hops(rt, wire, kPromptRows, 1, rt.options().nlanes,
             {ids.Data(), weights.Data(), rows.Data(), mixture.Data(), in_ids.Data(), in_weights.Data(), in_rows.Data(),
              in_rows.Data(), out.Data()}) {}
  static size_t Room(uint32_t row) { return size_t(kPromptRows) * row; }
  split::Runtime& Runtime() const { return runtime; }
  void ClaimCopies() {
    ++claims;
    hops.Claim();
  }
  split::Runtime& runtime;
  SplitWire wire;
  split::DeviceMemory ids, weights, rows, mixture, in_ids, in_weights, in_rows, out;
  PromptHops hops;
  int claims = 0;
};

class Network {
 public:
  explicit Network(split::Runtime& rt) : split_(std::make_unique<FakeSplit>(rt)) {
    int gdp = 0, dsa = 0, moe = 0;
    for (size_t i = 0; i < kPattern.size(); ++i) {
      Layer l{};
      if (kPattern[i] == 'M') l.index = gdp++;
      if (kPattern[i] == '*') l.index = dsa++;
      if (kPattern[i] == 'E') l.experts.moe_index = moe++;
      l.shortcut.read = i + 1 < kPattern.size() && kPattern[i + 1] == 'E';
      plan_.layers.push_back(l);
    }
    CHECK(gdp == kGdp && dsa == kDsa && moe == kMoe);
    for (auto& s : live) s.fill(1);
    for (auto& s : kv) s.assign(size_t(kCap), 0);
    for (auto& s : pages) s.assign(size_t(kCap), 0);
  }

  // Target of forward.h for a prompt pass.
  void Target(std::span<const int> tokens, int pos) {
    int m = int(tokens.size());
    mid_ckpt_.valid = false;
    mid_ckpt_.copied_layers = 0;
    const LaneCut cut = PlanPromptLanes(m);
    if (cut) split_->ClaimCopies();
    log += "embed;";
    Enqueue(nullptr, [this, ids = std::vector<int>(tokens.begin(), tokens.end())] {
      for (size_t r = 0; r < ids.size(); ++r) Put(ws.streams.data + r * 3 * kWidth, kStream, Hash(ids[r]));
    });
    if (!override_rows.empty()) Scatter();
    struct Guard {
      Network& net;
      ~Guard() {
        if (net.HopOpen()) net.split_->runtime.Abort("an exception left a target pass with an open hop");
      }
    } guard{*this};
    kernels::native_wide::WideOutLayout joined{};
    const size_t start = cut ? RunPromptLanes(cut, m, pos, &joined) : 0;
    CHECK(lane_ == &lanes_[0] && lane_->base == 0 && lane_->launch_end == 0 && lane_->ends_prompt && !lane_->note.users);
    kernels::native_wide::HeldUpdate held{};
    Fmt update_fmt = Fmt::kFp32;
    bool shortcut_panel = false;
    for (size_t i = start; i < kPattern.size(); ++i) {
      const auto& l = plan_.layers[i];
      const auto wr = start && i == start ? joined : Wide(a_->x, l.first, l.shortcut, m, i, true, update_fmt, pos, &held);
      if (l.shortcut.read) shortcut_panel = wr.shortcut == Fmt::kPanelRaw;
      update_fmt = Fmt::kFp32;
      if (l.shortcut.read) SplitPromptRoute(plan_.layers[i + 1].experts, m, shortcut_panel);
      switch (kPattern[i]) {
        case 'M': Recurrent(l.recurrent, m, l.index, wr.x == Fmt::kPanelRaw, &update_fmt, 0); break;
        case '*': Attention(l.attention, m, pos, l.index, nullptr, wr, &update_fmt); break;
        case '-': Dense(l.dense, m, wr.x == Fmt::kPanelPrepared, &update_fmt); break;
        case 'E': NativeMixture(l.experts, m, shortcut_panel, wr.x == Fmt::kPanelPrepared, &update_fmt); break;
      }
    }
    CHECK(!HopOpen());
    Wide(a_->hidden, 0, Layer::Read{}, m, kPattern.size(), false, update_fmt, pos, &held);
    if (!pack_ && mid_ckpt_.row > 0 && mid_ckpt_.row < m && mid_ckpt_.copied_layers == kGdp) mid_ckpt_.valid = true;
  }
  bool HopOpen() const noexcept { return LaneHopOpen(lanes_); }

  // gpu::ScatterEmbedOverrides with the slices and the buffer of the split.
  void Scatter() {
    if (!vision) vision = std::make_unique<SplitVision>(split_->runtime);
    const OverrideStage stage = vision->Stage();
    stage.Slices(int(override_rows.size()), [&](int first, int n) {
      CHECK(n > 0 && n <= stage.capacity);
      ++override_slices;
      split::Upload(0, stage.rows, override_rows.data() + first, size_t(n) * sizeof(int));
      split::Upload(0, stage.embeds, override_embeds.data() + size_t(first) * kWidth, size_t(n) * kFp32);
      Enqueue(nullptr, [=, this] {
        for (int i = 0; i < n; ++i)
          Put(ws.streams.data + size_t(stage.rows[i]) * 3 * kWidth, kStream, Hash(Get(stage.embeds + size_t(i) * kWidth, kFp32)));
      });
    });
  }
  std::vector<int> override_rows;
  std::vector<float> override_embeds;
  std::unique_ptr<SplitVision> vision;
  int override_slices = 0;

  struct MidCkptState { int row = 0; int copied_layers = 0; bool valid = false; } mid_ckpt_{};
  struct PackState {
    std::span<const PackedPrompt> prompts;
    PromptPack plan;
    std::vector<MidCkptState> mid;
  };
  PackState* pack_ = nullptr;

  // ---- The kernels.

  static uint16_t* Mixer(float* update, int m) { return reinterpret_cast<uint16_t*>(update) + size_t(m) * kWidth; }
  bool NeedsIndex(int pos, int m) const {
    if (!pack_) return pos + m > kTopk;
    return std::ranges::any_of(pack_->prompts, [](const auto& p) { return p.pos + int(p.ids.size()) > kTopk; });
  }
  std::string Tag() const { return lane_->note.lane ? std::string(1, char('@' + lane_->note.lane)) : ""; }

  template <class S>
  kernels::native_wide::WideOutLayout Wide(float* y, int, S shortcut, int m, size_t i, bool, Fmt fmt, int pos,
                                           kernels::native_wide::HeldUpdate* held) {
    log += Tag() + "w" + std::to_string(i) + ";";
    const auto before = std::exchange(*held, {});
    auto* const streams = PackedStreams();
    auto* const sc = reinterpret_cast<uint16_t*>(Shortcut());
    const bool head = i == kPattern.size();
    const char here = head ? 'R' : kPattern[i], prev = i ? kPattern[i - 1] : 0;
    const bool mixer = prev == 'M' || prev == '*';
    Require(!i || fmt == Fmt::kBf16, "the update of the last layer is not BF16");
    const uint16_t* const u = !i ? nullptr : mixer ? Mixer(Update(), m) : reinterpret_cast<const uint16_t*>(Update());
    const bool hold = (here == 'E' || here == '-') && mixer && kPattern[i + 1] == 'M';
    if (hold) held->update = u;
    const bool q_norm = here == '*' && NeedsIndex(pos, m);
    Enqueue(nullptr, [=, this, extra = prev == 'E'] {
      for (int r = 0; r < m; ++r) {
        uint64_t s = Get(streams + size_t(r) * 3 * kWidth, kStream);
        if (before.update) s = Hash(s, Get(before.update + size_t(r) * kWidth, kBf16));
        if (u) s = Hash(s, Get(u + size_t(r) * kWidth, kBf16));
        if (extra) s = Hash(s, routed[size_t(r)]);
        if (!hold) Put(streams + size_t(r) * 3 * kWidth, kStream, s);
        const uint64_t x = Hash(s, i, 1);
        if (!i || head) {
          Put(y + size_t(r) * kWidth, kFp32, x);
        } else {
          Put(reinterpret_cast<uint16_t*>(y) + size_t(r) * kWidth, kBf16, x);
          if (here == '*') Put(reinterpret_cast<uint16_t*>(y) + size_t(PromptPack::Panels(m) + r) * kWidth, kBf16, Hash(x, 2));
        }
        if (q_norm) prepared[size_t(r)] = Hash(x, 3);
        if (shortcut.read) Put(sc + size_t(r) * kWidth, kBf16, Hash(s, i, 4));
      }
    });
    if (!i || head) return {};
    if (here == '*') return {Fmt::kPanelPrepared, Fmt::kPanelRaw, true, q_norm};
    if (here == 'M') return {Fmt::kPanelRaw, shortcut.read ? Fmt::kPanelRaw : Fmt::kFp32};
    return {Fmt::kPanelPrepared, Fmt::kFp32};
  }

  void Scan(int slot, int layer, int first, int rows, int row_base, bool final_chunk, MidCkptState& mid) {
    const auto run = [&](int from, int n) {
      Enqueue(nullptr, [=, this] {
        for (int r = from; r < from + n; ++r) {
          auto& state = live[size_t(slot)][size_t(layer)];
          state = Hash(state, gdp_in[size_t(first + r)]);
          gdp_out[size_t(first + r)] = state;
        }
      });
    };
    const auto save = [&] {
      Enqueue(nullptr, [=, this] { saved[size_t(slot)][size_t(layer)] = live[size_t(slot)][size_t(layer)]; });
      ++mid.copied_layers;
    };
    // The rules of RunNativeGdpScan.
    const int cut = mid.row > row_base && mid.row < row_base + rows ? mid.row - row_base : 0;
    if (cut) {
      run(0, cut);
      save();
      run(cut, rows - cut);
      return;
    }
    run(0, rows);
    if (mid.row > 0 && !final_chunk && mid.row == row_base + rows) save();
  }

  template <class W>
  void Recurrent(const W&, int m, int layer, bool panel, Fmt* fmt, int) {
    log += Tag() + "M" + std::to_string(layer) + ";";
    const float* const x = X();
    Enqueue(nullptr, [=, this] {
      tile = 1000 + uint64_t(layer);
      for (int r = 0; r < m; ++r)
        gdp_in[size_t(r)] = panel ? Get(reinterpret_cast<const uint16_t*>(x) + size_t(r) * kWidth, kBf16)
                                  : Get(x + size_t(r) * kWidth, kFp32);
      std::fill(gdp_out.begin(), gdp_out.begin() + m, 0);  // the padding between prompts
    });
    if (pack_) {
      for (size_t i = 0; i < pack_->prompts.size(); ++i)
        Scan(pack_->prompts[i].slot, layer, pack_->plan.at[i], pack_->plan.rows[i], pack_->plan.at[i], true, pack_->mid[i]);
      mid_ckpt_ = {};
    } else {
      for (int base = 0; base < m; base += kScanRows) {
        const int step = std::min(kScanRows, m - base);
        Scan(0, layer, base, step, base, base + step == m && lane_->ends_prompt, mid_ckpt_);
      }
    }
    Out(m, layer, gdp_out);
    *fmt = Fmt::kBf16;
  }
  void Out(int m, int layer, std::vector<uint64_t>& rows) {
    uint16_t* const to = Mixer(Update(), m);
    Enqueue(nullptr, [=, &rows] {
      for (int r = 0; r < m; ++r) Put(to + size_t(r) * kWidth, kBf16, Hash(rows[size_t(r)], layer));
    });
  }

  void Attend(int slot, int layer, int first, int pos, int rows, int launch_end, bool index) {
    const int context = pos + rows;
    const bool streamed = final_rows::UseAttendNativeWide(true, std::max(context, launch_end), kWindow);
    if (layer == 0) paths.push_back(streamed);
    CHECK(context <= kCap);
    Enqueue(nullptr, [=, this] {
      auto &k = kv[size_t(slot * kDsa + layer)], &idx = pages[size_t(slot * kDsa + layer)];
      for (int r = 0; r < rows; ++r) {
        k[size_t(pos + r)] = att_in[size_t(first + r)];
        if (index) idx[size_t(pos + r)] = Hash(prepared[size_t(first + r)], 5);
      }
      uint64_t seen = 0;
      for (int p = 0; p < context; ++p) {
        seen = Hash(seen, k[size_t(p)]);
        if (context > kTopk && index) seen = Hash(seen, idx[size_t(p)]);
        if (p >= pos) att_out[size_t(first + p - pos)] = Hash(seen, streamed);  // the two paths may round in another way
      }
    });
  }
  template <class W>
  void Attention(const W&, int m, int pos, int layer, std::nullptr_t, kernels::native_wide::WideOutLayout wide, Fmt* fmt) {
    log += Tag() + "*" + std::to_string(layer) + ";";
    const auto* const x = reinterpret_cast<const uint16_t*>(X());
    CHECK(wide.dsa_fused && wide.dsa_q_norm == NeedsIndex(pos, m));
    Enqueue(nullptr, [=, this] {
      tile = 2000 + uint64_t(layer);
      for (int r = 0; r < m; ++r)
        att_in[size_t(r)] = Hash(Get(x + size_t(r) * kWidth, kBf16), Get(x + size_t(PromptPack::Panels(m) + r) * kWidth, kBf16));
      std::fill(att_out.begin(), att_out.begin() + m, 0);
    });
    if (pack_) {
      // The index is needed for a prompt of its own above 2,048 tokens; the real pass writes it for all or none.
      for (size_t i = 0; i < pack_->prompts.size(); ++i)
        Attend(pack_->prompts[i].slot, layer, pack_->plan.at[i], pack_->prompts[i].pos, pack_->plan.rows[i], 0, wide.dsa_q_norm);
    } else {
      Attend(0, layer, 0, pos, m, lane_->launch_end, wide.dsa_q_norm);
    }
    Out(m, layer + 100, att_out);
    *fmt = Fmt::kBf16;
  }

  void Dense(int, int m, bool prepared_x, Fmt* fmt) {
    log += Tag() + "D;";
    CHECK(prepared_x);
    const auto* const x = reinterpret_cast<const uint16_t*>(X());
    auto* const to = reinterpret_cast<uint16_t*>(Update());
    Enqueue(nullptr, [=, this] {
      tile = 3000;
      for (int r = 0; r < m; ++r) Put(to + size_t(r) * kWidth, kBf16, Hash(Get(x + size_t(r) * kWidth, kBf16), 6));
    });
    *fmt = Fmt::kBf16;
  }

  template <class W>
  void SplitPromptRoute(const W& next, int m, bool panel) {
    log += Tag() + "r" + std::to_string(next.moe_index) + ";";
    CHECK(panel && lane_->hop.cuts.parts == 0);
    if (fail_lane == lane_->index && fail_group == next.moe_index) throw std::runtime_error("a launch failed");
    const auto* const sc = reinterpret_cast<const uint16_t*>(Shortcut());
    FakeSplit& s = *split_;
    const size_t base = size_t(lane_->base);
    std::uint8_t* const ids = s.ids.Data() + base * SplitWire::kIdBytes;
    std::uint8_t* const weights = s.weights.Data() + base * SplitWire::kWeightBytes;
    std::uint8_t* const rows = s.rows.Data() + base * SplitWire::kBf16Row;
    Enqueue(nullptr, [=, this, g = next.moe_index] {
      tile = 4000;
      for (int r = 0; r < m; ++r) {
        const uint64_t v = Hash(Get(sc + size_t(r) * kWidth, kBf16), g);
        Put(ids + size_t(r) * SplitWire::kIdBytes, SplitWire::kIdBytes, v);
        Put(weights + size_t(r) * SplitWire::kWeightBytes, SplitWire::kWeightBytes, Hash(v, 7));
        Put(rows + size_t(r) * SplitWire::kBf16Row, SplitWire::kBf16Row, Hash(v, 8));
      }
    });
    lane_->hop = s.hops.Send(next.moe_index, lane_->base, m, PromptForm::kLongPanel, lane_->note, [&](int n) {
      Enqueue(nullptr, [&s, n, g = next.moe_index] {
        for (int r = 0; r < n; ++r)
          Put(s.out.Data() + size_t(r) * SplitWire::kBf16Row, SplitWire::kBf16Row,
              Hash(g, Get(s.in_ids.Data() + size_t(r) * SplitWire::kIdBytes, SplitWire::kIdBytes),
                   Get(s.in_weights.Data() + s.wire.Ids() + size_t(r) * SplitWire::kWeightBytes, SplitWire::kWeightBytes),
                   Get(s.in_rows.Data() + size_t(r) * SplitWire::kBf16Row, SplitWire::kBf16Row)));
      });
    });
    most_open = std::max(most_open, s.hops.Open());
    slots.push_back(lane_->hop.hop[0].slot);
    CHECK(HopOpen());
  }

  template <class W>
  void NativeMixture(const W& w, int m, bool, bool prepared_x, Fmt* fmt, MixturePart part = MixturePart::kWhole) {
    const int g = w.moe_index;
    const auto expand = [&] { Enqueue(nullptr, [=, this] { tile = 5000 + uint64_t(g); }); };
    if (part != MixturePart::kAfterWait) {
      *fmt = Fmt::kFp32;
      Dense(0, m, prepared_x, fmt);
    }
    if (part == MixturePart::kBeforeWait) return;
    if (part == MixturePart::kWhole) expand();
    log += Tag() + "f" + std::to_string(g) + ";";
    PromptHop& hop = lane_->hop;
    CHECK(hop.cuts.parts == 1 && hop.cuts.at[1] == m && hop.group == g && hop.first == lane_->base);
    split_->hops.Finish(hop);
    if (part == MixturePart::kAfterWait) expand();
    const std::uint8_t* const mix = split_->mixture.Data() + size_t(lane_->base) * SplitWire::kBf16Row;
    Enqueue(nullptr, [=, this] {
      for (int r = 0; r < m; ++r)
        routed[size_t(r)] = Hash(Get(mix + size_t(r) * SplitWire::kBf16Row, SplitWire::kBf16Row), tile);
    });
  }

  bool UseNativeBf16(int) const { return native; }
  bool UseNativeMx8(int) const { return native; }
  bool DynamicRouted(int) const { return false; }
  bool RouteDumpActive() const { return dump; }
  const LayerPause& Pause() const { return pause; }

  // ---- What the test sets and reads.

  struct Plan {
    std::vector<Layer> layers;
  } plan_;
  struct Arrays {
    Pages<uint16_t> streams{size_t(kPromptRows) * 3 * kWidth};
    Pages<float> x{size_t(kPromptRows) * kWidth}, update{size_t(kPromptRows) * kWidth}, shortcut{size_t(kPromptRows) * kWidth};
  } ws;
  struct Workspace {
    uint16_t* packed_streams;
    float *x, *update, *shortcut, *hidden;
  } workspace_{ws.streams.data, ws.x.data, ws.update.data, ws.shortcut.data, ws.shortcut.data};
  Workspace* a_ = &workspace_;
  std::unique_ptr<FakeSplit> split_;
  bool prefill_ = true, exact_ = false, pass_ = false, verifying_ = false, dflash_wide_verify_ = false;
  bool ablation_active_ = false, dflash_gpu_ = false, native = true, dump = false;
  struct { bool branched = false; bool Branched() const { return branched; } } fork_;
  struct {
    trunk::NativePrefill mode = trunk::NativePrefill::kAll;
    int mx8_tile_min = 65;
    void* profile = nullptr;
  } native_prefill_;
  struct { bool on = false; bool Enabled() const { return on; } } route_dump_;
  LayerPause pause;
  uint64_t tile = 0;  // Tiles(): each user leaves its own mark
  std::vector<uint64_t> routed = Rows(), prepared = Rows(), gdp_in = Rows(), gdp_out = Rows(), att_in = Rows(), att_out = Rows();
  std::array<std::array<uint64_t, kGdp>, kSlots> live{}, saved{};
  std::array<std::vector<uint64_t>, size_t(kSlots) * kDsa> kv, pages;
  std::string log;
  std::vector<int> slots;
  std::vector<bool> paths;
  int most_open = 0, fail_lane = -1, fail_group = -1;

#include "../../engine/model/nemochonk/split_lane_members.inc"

 private:
  static std::vector<uint64_t> Rows() { return std::vector<uint64_t>(size_t(kPromptRows) + 128); }
};
}  // namespace crucible::nemochonk

#include "../../engine/model/nemochonk/split_lanes.h"

using namespace crucible::nemochonk;

namespace {

constexpr const char* kLanes = "1,nlanes=2,copies=own";

std::vector<int> Tokens(int n, int seed) {
  std::vector<int> ids;
  for (int i = 0; i < n; ++i) ids.push_back(1000 + (i * 719 + seed * 31) % 13001);
  return ids;
}

struct Job {
  std::vector<int> rows{};    // one prompt, or a pack
  std::vector<int> cuts{};    // the checkpoint of each prompt, from its start; empty: none
  int pos = 0;                // of one prompt. Above 0: its first `pos` tokens are in the cache
  int seed = 1;
  std::pair<int, int> image{};  // of one prompt: first row of an image and the row after it, in this launch
};
struct Result {
  std::vector<uint64_t> values;
  std::vector<bool> valid;
  std::string log;
  std::vector<int> slots;
  std::vector<bool> paths;
  std::uint64_t launches = 0, whole = 0;
  int most_open = 0, claims = 0, slices = 0;
};

Result Run(const char* value, const Job& job) {
  world.rng.seed(unsigned(job.seed));
  const auto runtime = Open(value);
  Result out;
  {
    Network net(*runtime);
    const auto finish = [&] {
      hipStreamSynchronize(nullptr);
      runtime->Check();
    };
    std::vector<std::vector<int>> ids;
    int total = 0;
    if (job.rows.size() == 1) {
      const auto all = Tokens(job.pos + job.rows[0], job.seed);
      for (size_t k = 0; k < size_t(kDsa); ++k)  // what an earlier request left: any numbers do
        for (int p = 0; p < job.pos; ++p) net.kv[k][size_t(p)] = Hash(k, all[size_t(p)]), net.pages[k][size_t(p)] = Hash(k, p);
      net.mid_ckpt_ = {job.cuts.empty() ? 0 : job.cuts[0]};
      total = job.rows[0];
      for (int r = job.image.first; r < job.image.second; ++r) {
        net.override_rows.push_back(r);
        net.override_embeds.resize(net.override_embeds.size() + kWidth);
        Put(&net.override_embeds[net.override_embeds.size() - kWidth], kFp32, Hash(r, 99));
      }
      net.Target(std::span(all).subspan(size_t(job.pos)), job.pos);
      out.valid.push_back(net.mid_ckpt_.valid);
      CHECK(net.mid_ckpt_.row == (job.cuts.empty() ? 0 : job.cuts[0]));
      finish();
    } else {
      std::vector<PackedPrompt> prompts;
      for (size_t i = 0; i < job.rows.size(); ++i) ids.push_back(Tokens(job.rows[i], job.seed + int(i)));
      for (size_t i = 0; i < ids.size(); ++i) {
        PackedPrompt p;
        p.slot = int(i);
        p.ids = ids[i];
        prompts.push_back(p);
      }
      Network::PackState state{prompts, PromptPack(job.rows, kPromptRows), {}};
      std::vector<int> flat(size_t(state.plan.total), ids[0][0]);
      for (size_t i = 0; i < ids.size(); ++i) {
        std::ranges::copy(ids[i], flat.begin() + state.plan.at[i]);
        const int cut = job.cuts.empty() ? 0 : job.cuts[i];
        state.mid.push_back({cut ? state.plan.at[i] + cut : 0});
      }
      net.pack_ = &state;
      net.Target(flat, 0);
      CHECK(net.pack_ == &state);
      for (size_t i = 0; i < ids.size(); ++i) {
        const int cut = job.cuts.empty() ? 0 : job.cuts[i];
        CHECK(state.mid[i].row == (cut ? state.plan.at[i] + cut : 0));
        out.valid.push_back(cut && state.mid[i].copied_layers == kGdp);
        CHECK(cut || state.mid[i].copied_layers == 0);
      }
      net.pack_ = nullptr;
      finish();
      total = state.plan.total;
    }
    for (int r = 0; r < total; ++r) out.values.push_back(Get(net.a_->hidden + size_t(r) * kWidth, kFp32));
    for (const auto& s : net.live) out.values.insert(out.values.end(), s.begin(), s.end());
    for (const auto& s : net.saved) out.values.insert(out.values.end(), s.begin(), s.end());
    for (const auto& s : net.kv) out.values.push_back(std::accumulate(s.begin(), s.end(), uint64_t(1), Mix));
    out.log = net.log, out.slots = net.slots, out.paths = net.paths;
    out.launches = net.lane_count_.launches, out.whole = net.lane_count_.whole;
    out.most_open = net.most_open, out.claims = net.split_->claims, out.slices = net.override_slices;
  }
  return out;
}

// Both ways, and the same numbers. Returns the run with the key.
Result Same(const Job& job, bool lanes, const char* value = kLanes) {
  const Result one = Run("1", job), two = Run(value, job);
  CHECK(one.launches == 0 && one.most_open == 1 && one.claims == 0);
  CHECK(two.launches == (lanes ? 1 : 0) && two.claims == (lanes ? 1 : 0));
  if (one.values != two.values) {
    size_t i = 0;
    while (one.values[i] == two.values[i]) ++i;
    std::fprintf(stderr, "other number at %zu of %zu, first prompt %d rows at %d\n", i, one.values.size(), job.rows[0], job.pos);
  }
  CHECK(one.values == two.values && one.valid == two.valid);
  if (!lanes) CHECK(one.log == two.log && one.slots.size() == two.slots.size() && two.most_open == 1);
  return two;
}

void TestCut() {
  for (int m = 1; m <= kPromptRows; ++m) {
    const LaneCut cut = CutLanes(m);
    CHECK(bool(cut) == (m >= 8192));
    if (cut) CHECK(cut.row % 128 == 0 && cut.row >= 4096 && m - cut.row >= 4096 && std::abs(m - 2 * cut.row) < 256);
  }
  constexpr std::pair<int, int> kExpected[] = {{8191, 0},    {8192, 4096}, {8193, 4096},  {8194, 4096},
                                               {8319, 4096}, {8320, 4096}, {12000, 5888}, {16384, 8192}};
  for (const auto& [m, row] : kExpected) CHECK(CutLanes(m).row == row);

  const auto pack = [](std::vector<int> rows) { return CutLanes(PromptPack(std::move(rows), kPromptRows)); };
  CHECK(pack({4095, 4095}).row == 0);              // 4,096 + 4,095: lane B is one row short
  CHECK(pack({4095, 2000, 2200}).row == 4096 && pack({4095, 2000, 2200}).prompt == 1);
  CHECK(pack({3000, 3000, 3000}).row == 0);        // 3,072 and 6,144 of 9,144: 3,000 rows are left
  CHECK(pack({3000, 3000, 3000, 3000}).row == 6144 && pack({3000, 3000, 3000, 3000}).prompt == 2);
  CHECK(pack({1100, 4000, 4000, 4000}).row == 5248);  // 1,152 + 4,096; the padding of 52 and 96 rows is in lane A
  CHECK(pack({2000, 2000, 2000}).row == 0);
  CHECK(pack({3300, 1700, 4095, 2700, 4010}).row == 9216 && pack({3300, 1700, 4095, 2700, 4010}).prompt == 3);
  const PromptPack whole({1100, 4000, 4000, 4000}, kPromptRows);
  const PromptPack a = LanePack(whole, 0, 2), b = LanePack(whole, 2, 4);
  CHECK(a.at == std::vector<int>({0, 1152}) && a.total == 5152 && b.at == std::vector<int>({0, 4096}) && b.total == 8096);
}

void TestCheckpointRows() {
  constexpr int b = 8192;
  CHECK(LaneCheckpoint(0, b, 0) == 0 && LaneCheckpoint(0, b, 1) == 0);
  CHECK(LaneCheckpoint(b - 1, b, 0) == b - 1 && LaneCheckpoint(b - 1, b, 1) == 0);
  CHECK(LaneCheckpoint(b, b, 0) == b && LaneCheckpoint(b, b, 1) == 0);
  CHECK(LaneCheckpoint(b + 1, b, 0) == 0 && LaneCheckpoint(b + 1, b, 1) == 1);
  CHECK(!LaneEndsPrompt(0, false) && LaneEndsPrompt(1, false) && LaneEndsPrompt(0, true) && LaneEndsPrompt(1, true));
}

void TestAttentionPath() {
  for (const int pos : {0, 1, 10000, 16383, 16384}) {
    const int m = 16384, b = CutLanes(m).row, end = pos + m;
    const bool whole = final_rows::UseAttendNativeWide(true, end, kWindow);
    CHECK(whole == (pos > 0));
    CHECK(final_rows::UseAttendNativeWide(true, std::max(pos + b, end), kWindow) == whole);
  }
}

void TestGate() {
  LaneGate open{true, true, true, true, false, false};
  CHECK(open.Open());
  for (bool LaneGate::*field : {&LaneGate::key, &LaneGate::prompt, &LaneGate::native, &LaneGate::experts_away,
                                &LaneGate::pause, &LaneGate::dump}) {
    LaneGate gate = open;
    gate.*field = !(gate.*field);
    CHECK(!gate.Open());
    // Without the key there is nothing to report. Every other reason has a text.
    CHECK((gate.Closed() != nullptr) == (field != &LaneGate::key));
  }
  const auto runtime = Open(kLanes);
  Network net(*runtime);
  CHECK(net.PlanPromptLanes(8192).row == 4096 && !net.PlanPromptLanes(8191));
  const auto off = [&](auto&& set, auto&& reset) {
    set();
    CHECK(!net.PlanPromptLanes(16384));
    reset();
    CHECK(net.PlanPromptLanes(16384).row == 8192);
  };
  for (bool* flag : {&net.exact_, &net.pass_, &net.verifying_, &net.dflash_wide_verify_, &net.fork_.branched,
                     &net.ablation_active_, &net.dflash_gpu_, &net.dump, &net.route_dump_.on})
    off([&] { *flag = true; }, [&] { *flag = false; });
  for (bool* flag : {&net.prefill_, &net.native}) off([&] { *flag = false; }, [&] { *flag = true; });
  off([&] { net.pause = {5, [] {}}; }, [&] { net.pause = {}; });
  off([&] { net.native_prefill_.profile = &net; }, [&] { net.native_prefill_.profile = nullptr; });
  off([&] { net.native_prefill_.mx8_tile_min = 4097; }, [&] { net.native_prefill_.mx8_tile_min = 65; });
  for (const char* value : {"1", "1,nlanes=1", "1,nlanes=2,local=1"}) {
    const auto other = Open(value);
    Network without(*other);
    CHECK(!without.PlanPromptLanes(16384));
    CHECK(without.lane_count_.whole == (std::string_view(value).ends_with("local=1") ? 1 : 0));
  }
}

// The order by hand for the first blocks, and by the pattern for all.
void TestOrder() {
  const Result two = Same({{8192}}, true);
  CHECK(two.log.starts_with(
      "embed;"
      "Aw0;AM0;Aw1;AD;Aw2;AM1;Aw3;AD;Aw4;AM2;Aw5;Ar0;A*0;Aw6;AD;"  // M-M-M*E
      "Bw0;BM0;Bw1;BD;Bw2;BM1;Bw3;BD;Bw4;BM2;Bw5;Br0;B*0;Bw6;BD;"
      "Af0;Aw7;Ar1;AM3;Aw8;AD;Bf0;Bw7;Br1;BM3;Bw8;BD;"             // ME
      "Af1;Aw9;Ar2;AM4;Aw10;AD;Bf1;Bw9;Br2;BM4;Bw10;BD;"));
  CHECK(two.log.ends_with("Af27;Aw68;Bf27;Bw68;M30;w69;D;w70;M31;w71;D;w72;"));
  CHECK(two.most_open == 2 && two.slots.size() == 2 * size_t(kMoe));
  for (size_t i = 0; i < two.slots.size(); ++i) CHECK(two.slots[i] == int(i % 2));

  // Without the lanes: each hop closes before the next one opens, also with the key and too few rows.
  const Result one = Run("1", {{8192}});
  CHECK(one.log.starts_with("embed;w0;M0;w1;D;w2;M1;w3;D;w4;M2;w5;r0;*0;w6;D;f0;w7;r1;M3;w8;D;f1;w9;r2;M4;w10;D;f2;"));
  CHECK(one.log.ends_with("f27;w68;M30;w69;D;w70;M31;w71;D;w72;") && one.whole == 0);
  const Result few = Same({{8191}}, false);
  CHECK(few.whole == 0 && few.log == one.log);
}

void TestSame() {
  for (const int m : {8193, 8194, 8250, 8319, 8320, 12000, 16384}) Same({{m}}, true);
  Same({{8192}}, true, "1,nlanes=2,copies=own,serial");
  for (int seed = 2; seed < 6; ++seed) Same({{8192}, {}, 0, seed}, true);
  // The path of the attention follows the end of the launch: lane A of one that goes on at 1 to 16,383 ends below the
  // window, and still takes the path of the whole.
  for (const int pos : {0, 1, 10000, 16383, 16384, 32768}) {
    const Result two = Same({{16384}, {}, pos}, true);
    CHECK(two.paths == std::vector<bool>({pos > 0, pos > 0}));
  }
  Same({{8192}, {}, 10000}, true);  // lane B starts at 14,096 and ends above 16,384
}

// Image rows before, across and behind the cut of the lanes, in slices of the small buffer on the card.
void TestImages() {
  const Result text = Run(kLanes, {{8192}});
  for (const auto& [from, to] : {std::pair{4095, 4097}, {3000, 6025}, {0, 1024}, {5167, 8192}, {4096, 5121}}) {
    const Result two = Same({{8192}, {}, 0, 1, {from, to}}, true);
    CHECK(two.values != text.values && two.log == text.log);
    CHECK(two.slices == (to - from + kSplitOverrideRows - 1) / kSplitOverrideRows);
  }
  Same({{16384}, {8200}, 10000, 2, {7000, 10025}}, true);  // with a checkpoint inside the image, behind cached tokens
  Same({{2048}, {}, 0, 1, {0, 2048}}, false);              // the launch beside decoders: a part of an image only
}

// The tower runs on the experts' device. The card is current again, also after an exception.
void TestEncode() {
  for (const char* value : {"1", "loopback"}) {
    const auto runtime = Open(value);
    const int experts = runtime->Experts();
    {
      const SplitVision vision(*runtime);
      const OverrideStage stage = vision.Stage();
      CHECK(world.current == 0 && vision.scratch.Device() == experts && vision.stage.Device() == 0);
      CHECK(vision.scratch.Bytes() == kVisionWorkspaceBytes && vision.stage.Bytes() == kSplitOverrideBytes);
      CHECK(world.Owner(stage.embeds, size_t(stage.capacity) * kFp32) == 0);
      CHECK(world.Owner(stage.rows, size_t(stage.capacity) * sizeof(int)) == 0);
      const int in[2] = {3, 4};
      const auto encode = [&](bool fail) {
        return vision.Encode([&] {
          CHECK(world.current == experts);
          int* const at = vision.scratch.As<int>();
          CHECK(hipMemcpy(at, in, sizeof in, hipMemcpyHostToDevice) == hipSuccess);
          Enqueue(nullptr, [=] { at[0] += at[1]; });
          if (fail) throw std::runtime_error("a launch failed");
          std::vector<int> out(1);
          CHECK(hipMemcpy(out.data(), at, sizeof(int), hipMemcpyDeviceToHost) == hipSuccess);
          return out;
        });
      };
      CHECK(encode(false) == std::vector<int>{7} && world.current == 0);
      bool thrown = false;
      try {
        encode(true);
      } catch (const std::runtime_error&) {
        thrown = true;
      }
      CHECK(thrown && world.current == 0);
      CHECK(encode(false) == std::vector<int>{7} && world.current == 0);
      runtime->Check();
    }
    CHECK(world.current == 0);
  }
}

void TestCheckpoints() {
  for (const int m : {8192, 16384}) {
    const int b = CutLanes(m).row;
    for (const int row : {1, b - 1, b, b + 1, m - 5}) {
      if (m == 16384 && (row == 1 || row == m - 5)) continue;
      const Result two = Same({{m}, {row}}, true);
      CHECK(two.valid == std::vector<bool>({true}));
    }
  }
  CHECK(Same({{8192}, {8192}}, true).valid == std::vector<bool>({false}));  // the end of a launch is no checkpoint
  // m = 16,383: lane B has 8,319 rows, so its scan takes two chunks.
  CHECK(Same({{16383}, {8064 + 8192}}, true).valid[0]);
}

void TestPacks() {
  Same({{4000, 4095}}, false);  // 8,191 rows
  CHECK(Same({{3000, 3000, 3000}}, false).whole == 1);  // long enough, but no prompt starts at a cut
  Same({{1025, 1100, 2040, 1100, 3000}}, true);                         // lane A: no prompt above 2,048 tokens, so no index
  Same({{4095, 1500, 2048, 1300}}, true);                         // the same for lane B
  Same({{3000, 3000, 3000, 3000}, {2990, 1, 0, 1700}}, true);     // padding of 72 rows before the cut
  Same({{1100, 4000, 4000, 4000}, {0, 3999, 64, 0}}, true);
  Same({{3300, 1700, 4095, 2700, 4010}, {3290, 1690, 4090, 2690, 4000}}, true);
}

void TestFailures() {
  for (const int lane : {0, 1})
    for (const int group : {0, 1, 27}) {
      const auto runtime = Open(kLanes);
      const int before = world.timeouts;
      const auto ids = Tokens(8192, 3);
      auto net = std::make_unique<Network>(*runtime);
      net->fail_lane = lane, net->fail_group = group;
      bool thrown = false;
      try {
        net->Target(ids, 0);
      } catch (const std::runtime_error&) {
        thrown = true;
      }
      // Lane A fails with only the hop of lane B open, or none in the first block; lane B with that of lane A.
      const bool open = lane == 1 || group > 0;
      CHECK(thrown && net->HopOpen() == open && runtime->Lost() == open);
      if (open) CHECK(net->lanes_[size_t(1 - lane)].hop.cuts.parts == 1 && net->lanes_[size_t(lane)].hop.cuts.parts == 0);
      CHECK(net->lane_ == &net->lanes_[0] && net->lanes_[1].base == 0 && !net->pack_);
      runtime->Drain();
      CHECK(world.timeouts == before);
      if (open) Fails(FatalKind::kDevice, [&] { runtime->Check(); });
      net.reset();
    }
  // A launch of a hop that HIP rejects, at the hop of either lane.
  for (const int n : {1, 3, 5, 8, 9}) {
    const auto runtime = Open(kLanes);
    const auto ids = Tokens(8192, 3);
    Network net(*runtime);
    const int before = world.timeouts;
    world.reject = n;
    Fails(FatalKind::kDevice, [&] { net.Target(ids, 0); });
    CHECK(world.reject == 0 && runtime->Lost());
    runtime->Drain();
    CHECK(world.timeouts == before);
  }
  // Two open hops at the end, and what the slots refuse.
  const auto runtime = Open(kLanes);
  {
    FakeSplit split(*runtime);
    const auto send = [&](int first, int m) {
      return split.hops.Send(0, first, m, PromptForm::kLongPanel, {}, [](int) {});
    };
    Refuses([&] { send(100, 4096); });
    Refuses([&] { send(12800, 4096); });  // behind the last row of the stage
    PromptHop a = send(0, 4096), b = send(4096, 4096);
    CHECK(split.hops.Open() == 2 && a.hop[0].slot == 0 && b.hop[0].slot == 1);
    Refuses([&] { send(8192, 4096); });
    std::array<PromptHop, 2> none{}, second{PromptHop{}, b};
    struct Lane {
      PromptHop hop;
    };
    CHECK(!LaneHopOpen(std::array{Lane{none[0]}, Lane{none[1]}}) && LaneHopOpen(std::array{Lane{second[0]}, Lane{second[1]}}));
  }
  CHECK(runtime->Lost());
}

void TestKeysAndMemory() {
  const auto refused = [](const char* value) { return NanoKeyRefusals(ParseOptions(value)); };
  CHECK(refused("1").empty() && refused("1,chunks=2,order=4").empty() && refused("1,nlanes=2").empty() && refused(kLanes).empty());
  CHECK(refused("1,copies=own").size() == 1 && refused("1,copies=own,nlanes=1").size() == 1);
  for (const char* key : {"queues=own", "wide=1", "sched=1", "dlanes=2", "wake=1"})
    CHECK(refused(("1,nlanes=2," + std::string(key)).c_str()).size() == 1);
  CHECK(refused("1,chunks=3").size() == 1);
  CHECK(refused("1,nlanes=2,local=1").size() == 1 && refused("1,local=1").empty());

  const SplitWire wire{PromptSlotRows(kPromptRows, 1)};
  CHECK(wire.rows == 16384 && PromptSlotRows(kPromptRows, 2) < 16384);
  CHECK(PromptSlots(1, 1) == 1 && PromptSlots(2, 1) == 2 && PromptSlots(1, 2) == 2);
  CHECK(PromptSlotBytes(wire, PromptSlots(1, 1)) == 51642368 && PromptSlotBytes(wire, PromptSlots(1, 2)) == 103284736);
  CHECK(2 * Channel::kClaimBytes == 131072);

  // The addresses of a lane.
  CHECK(LaneOffset{}.Floats() == 0 && LaneOffset{}.Streams() == 0 && LaneOffset{}.JoinedPanel() == 0);
  CHECK(LaneOffset{8192}.Floats() == 25165824 && LaneOffset{8192}.Streams() == 75497472 && LaneOffset{8192}.JoinedPanel() == 25165824);

  // What SplitExperts::Needs adds for the hops: the second slot in pinned memory, and the claim on the card.
  const std::uint64_t context = 4 * 421789696ull, claim = 2 * Channel::kClaimBytes;
  const auto sum = [&](int lanes, bool own, bool card) {
    std::uint64_t bytes = 0;
    for (const Need& n : HopNeeds(kPromptRows, 1, lanes, true, own, claim)) bytes += n.card == card ? n.bytes : 0;
    return bytes;
  };
  CHECK(sum(2, true, false) == sum(1, false, false) + 51642368 && sum(2, false, false) == sum(2, true, false));
  CHECK(sum(1, false, true) == 0 && sum(2, false, true) == 0 && sum(2, true, true) == 131072);

  // Four K/V segments of one context of 262,144 tokens must fit beside the claim. One byte less is refused.
  std::vector<Need> needs{{"K/V pool", true, context}};
  for (const Need& n : HopNeeds(kPromptRows, 1, 2, true, true, claim))
    if (n.card) needs.push_back(n);
  CHECK(BudgetRefusal(needs, {context + claim, 0, 0, 0}).empty());
  CHECK(BudgetRefusal(needs, {context + claim - 1, 0, 0, 0}).find("copy engines of the prompt lanes") != std::string::npos);
}

void TestTraceColumns() {
  const std::string path = "/tmp/split_nano_lanes_" + std::to_string(getpid());
  for (const bool lanes : {false, true}) {
    unlink(path.c_str());
    Run(((lanes ? std::string(kLanes) : std::string("1")) + ",trace=" + path).c_str(), {{8192}});
    std::ifstream in(path);
    int count[3] = {};
    for (std::string line; std::getline(in, line);) {
      std::istringstream words(line);
      std::vector<std::string> w;
      for (std::string s; words >> s;) w.push_back(s);
      if (w.empty() || w[0] != "nano_prompt") continue;
      if (w.size() == 7) ++count[0];
      if (w.size() == 7) continue;
      CHECK(w.size() == 9 && w[8] == "1");
      ++count[std::stoi(w[7])];
    }
    CHECK(lanes ? count[0] == 0 && count[1] == 2 * kMoe && count[2] == 2 * kMoe : count[0] == 2 * kMoe && !count[1] && !count[2]);
  }
  unlink(path.c_str());
}

}  // namespace

int main() {
  TestCut();
  TestCheckpointRows();
  TestAttentionPath();
  TestKeysAndMemory();
  TestGate();
  TestOrder();
  TestTraceColumns();
  TestSame();
  TestImages();
  TestEncode();
  TestCheckpoints();
  TestPacks();
  TestFailures();
  CHECK(world.blocks.empty() && world.streams.empty() && world.events.empty());
  std::puts("split nano lanes: ok");
}
