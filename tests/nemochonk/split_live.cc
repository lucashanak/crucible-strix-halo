// SPDX-License-Identifier: Apache-2.0
// The real engine on one or two devices: rungs T3 (two distinct expert groups), T4 (all weights) and T5 (speed) of the
// two-device split. One load, then a fixed list of cases. Each case writes one JSON line with a hash per logit row, so
// a run is compared with another run, not with a constant. tools/nemo_split_check.py starts the runs and compares them.
//
//   nemochonk_split_live CHECKPOINT --out FILE [--distinct N] [--ids FILE] [--cases A,B*] [--speed] [--fault | --fault-hot]
//                        [--routes FILE] [--slots 8] [--context 40960] [--cache-mib 2048] [--hot LIST]
// --decode: only the decode cases (DecodeCases): pass times by width, launch orders and draft policies. Needs --slots 16.
//   nemochonk_split_live --list [--ids FILE] [--speed] [--cases ...]     case names and input digests, no GPU
//
// The mode is the environment of the server: CRUCIBLE_SPLIT unset is the integrated reference, "loopback" both sides on
// one chip, "1" two devices; CRUCIBLE_NEMO_TRUNK names the k54 trunk.
// --distinct N loads N of the 28 trunk expert groups and runs group g as g mod N. The text is nonsense but
//   deterministic, so all modes must agree bit for bit. 0 (default) loads all groups.
// --ids   int32 tokens of real text (raw file). Without it the prompts are synthetic, and speed cases mean little.
// --orders 2,3,4,2: with --decode --prompts in place of the draft cases the same work under each launch order (OrderCases).
//   Needs --slots 16.
// Each result of a split run has the launch order and "launches": the counts of SplitLaunches (split_plan.h).
// --prompts FILE: with --decode only the draft cases (DraftCases) on these prompts, and the fixed widths of one row.
// --overlay FILE: the server's --draft-overlay. It changes the drafts only, so one user must get the same tokens.
// --hot LIST adds the cases for hot experts (HotCases). The list only chooses the ids of the hot-x cases, so the reference
//   takes it as well. The split uses hot experts only with hot=LIST in CRUCIBLE_SPLIT.
// --routes writes the expert ids of each MoE layer. It waits for the device in each layer and so hides ordering bugs:
//   use it only to find the layer of a known difference.
// --fault runs last: a lost hop must end in a device error and a poisoned session, not in a token. The card waits for the
//   experts and the experts' stream sleeps.
// --fault-hot is the same for the other direction, which only hot experts have: the experts wait for the card's outputs
//   (nano_hot). It needs hot= and trace= in CRUCIBLE_SPLIT, and two devices without `serial`. A lost hop ends the runtime,
//   so a process can lose only one.
// --lanes: only the cases of the prompt lanes (LaneCases), with --hot behind the others: compare a run with nlanes=2 with
//   one without. All of them need --slots 8 --context 262144 --kv-segments 5 and real text in --ids. "lanes" of a result counts the launches in lanes.
// --one FILE: with nlanes=2, one load for both sides. Every lane-* and time-* case runs twice, as one launch (into FILE)
//   and in lanes (into --out). The two runs have tenants of their own, so none finds the cached pages of the other.
// --kv-segments N: the least segments of the K/V pool. 0: room for every slot at full context.
// --fault-lane 1|2: a lost hop of lane A or B inside a prompt launch. It needs nlanes=2 and trace=, and two devices.
#define MODULAR_SKIP_SHARED_GLOBALS 1  // as in nemochonk_backend.cc
#include "../../engine/ffi/nemochonk_backend.h"
#include "../../engine/layers/numerics.h"
#include "../../engine/runtime/fatal.h"
#include "../../engine/runtime/sha256.h"
#include "../../engine/split/split.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

// --fault-hot: the card's stream must stop between two launches of one pass, after the routes have left and before the
// hot outputs do. A card that stops before the pass loses the hop of the routes (nano_decode) instead. So this TU, the
// only one of the binary with SplitExperts::RunHot, puts a sleep before LaunchHotOutputs. Without the switch it adds none.
#include "../../engine/model/nemochonk/split_hot.h"
namespace crucible::nemochonk::gpu {
inline unsigned g_stall_hot_ms = 0;  // above 0: the next launch of hot outputs waits so long, once
inline hipError_t StallHotOutputs(const float* out, const int* card_ids, std::uint32_t* host, split::Signal ready, int m) {
  static unsigned sleep_ms;
  if (g_stall_hot_ms) {
    sleep_ms = std::exchange(g_stall_hot_ms, 0u);
    const auto late = [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms)); };
    if (const hipError_t e = hipLaunchHostFunc(nullptr, late, nullptr); e != hipSuccess) return e;
  }
  return LaunchHotOutputs(out, card_ids, host, ready, m);
}
}  // namespace crucible::nemochonk::gpu

// --fault-lane: the experts' stream must stop when the block of one lane starts, not before the launch.
#include "../../engine/model/nemochonk/prompt_lanes.h"
namespace crucible::nemochonk {
inline int g_stall_lane = 0;           // 1 or 2: the first block of this lane, once
inline unsigned g_stall_lane_ms = 0;
template <class Ops>
struct StallOps {
  Ops& ops;
  void Enter(int lane) {
    if (g_stall_lane == lane + 1) {
      g_stall_lane = 0;
      const auto late = [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(g_stall_lane_ms)); };
      const split::DeviceScope scope(ops.net.split_->Runtime().Experts());
      if (hipLaunchHostFunc(nullptr, late, nullptr) != hipSuccess) throw std::runtime_error("hipLaunchHostFunc failed");
    }
    ops.Enter(lane);
  }
  void Receive(std::size_t i) { ops.Receive(i); }
  void Layer(std::size_t i) { ops.Layer(i); }
  void JoinWide(std::size_t i) { ops.JoinWide(i); }
};
template <class Ops>
std::size_t StallLaneBlocks(std::string_view pattern, int lanes, Ops& ops) {
  return RunLaneBlocks(pattern, lanes, StallOps<Ops>{ops});
}
}  // namespace crucible::nemochonk

// The backend makes the network itself and has no field for distinct_groups on purpose: it is not a live option. A
// derived network sets it on the way in, so the tests run the backend's own load path. Hence Network must not be final
// in this TU, and its members must be open to run one expert layer. The standard and HIP headers come before the macros.
#define final
#define private public
#define LaunchHotOutputs StallHotOutputs
#define RunLaneBlocks StallLaneBlocks
#include "../../engine/model/nemochonk/forward.h"
#undef LaunchHotOutputs
#undef RunLaneBlocks
#undef private
#undef final
// The admission and pool rules of the backend are in its source file. This TU takes the place of the plugin's object.
#include "../../engine/ffi/nemochonk_backend.cc"

namespace {
using namespace crucible;
using namespace crucible::ffi;
using Clock = std::chrono::steady_clock;

int g_distinct = 0;
struct TestNetwork;
TestNetwork* g_network = nullptr;
split::Runtime* g_runtime = nullptr;
int g_checkpoint_row = 0;       // LaneCases: the checkpoint of the first launch that is longer
std::string g_checkpoint_hash;  // of the saved state and anchor

struct TestNetwork : nemochonk::Network {
  TestNetwork(const std::string& root, int capacity, bool vision = false, const std::string& overlay = {},
              const std::string& overlay_sha256 = {}, bool raw_bf16 = false,
              std::optional<nemochonk::trunk::NativePrefill> native_prefill = std::nullopt, bool native_head = false,
              bool native_lossless = false, const nemochonk::SplitLoad& split = {})
      : Network(root, capacity, vision, overlay, overlay_sha256, raw_bf16, native_prefill, native_head,
                native_lossless, Adapt(split)) { g_network = this; }

  // The server puts a checkpoint only behind the last page of a launch. This one can be at the cut of the lanes. The rest
  // of the launch then runs again from it, so the logits show the saved state.
  void Prefill(std::span<const int> ids, int pos, int logits, bool mtp) override {
    const int row = g_checkpoint_row;
    if (!row || int(ids.size()) <= row) return Network::Prefill(ids, pos, logits, mtp);
    g_checkpoint_row = 0;
    if (mid_ckpt_.row) throw std::runtime_error("split_live: the launch has a checkpoint of the session");
    std::vector<uint8_t> bank(nemochonk::kBank + nemochonk::kWidth * sizeof(float));
    WithMidPassCheckpoint(row, [&] {
      Network::Prefill(ids, pos, logits, mtp);
      ExtractMidPassCheckpoint(selected_slot_, bank.data());  // throws when the lanes lost it
    });
    Sha256 sha;
    sha.Update(bank.data(), bank.size());
    g_checkpoint_hash = sha.HexDigest().substr(0, 16);
    RestoreGdpCheckpoint(selected_slot_, bank.data());
    Network::Prefill(ids.subspan(size_t(row)), pos + row, logits, mtp);
  }

  // One expert layer with chosen routes, from the routes to the normalized mixture: the launches of a fused decode pass.
  // `down` and the weights are made up, the experts are real.
  std::vector<float> ExpertPass(int group, const std::vector<int>& ids) {
    using namespace nemochonk;
    const int m = int(ids.size()) / kTop;
    std::vector<float> weights(ids.size()), down(size_t(m) * kLatent), out(size_t(m) * kLatent);
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = .19f / float(1 + i % kTop) + .001f * float(i / kTop);
    uint32_t noise = 12345 + uint32_t(group);
    for (float& x : down) {
      noise = noise * 1664525u + 1013904223u;
      x = RoundBf((float(noise >> 16) / 32768.f - 1.f) * 1.5f);
    }
    Buffer::Upload(a_->indices, ids.data(), ids.size() * sizeof(int));
    Buffer::Upload(a_->weights, weights.data(), weights.size() * sizeof(float));
    Buffer::Upload(a_->down, down.data(), down.size() * sizeof(float));
    const auto& w = *std::ranges::find_if(plan_.layers, [&](const auto& l) { return l.experts.moe_index == group; });
    const ExpertWeights& e = w.experts;
    if (split_) {
      SplitSendDecode(e, m);
      split_->Finish(split_hop_, a_->mixture, m);
      split_hop_ = {};
    } else {
      gpu::ProjectExperts<6, false>({e.table, a_->indices, a_->down, a_->expert_mid, &a_->gpu}, {}, nullptr, m);
      HIP_OK(kernels::PrepareInput(a_->expert_mid, a_->expert_mid, size_t(m) * kTop * kInner, true, nullptr));
      gpu::ProjectExperts<5, true>({e.table, a_->indices, a_->expert_mid, a_->gpu.expert_out, &a_->gpu}, {}, nullptr, m);
      gpu::MixAndNormalize(a_->mixture, a_->gpu.expert_out, a_->weights, e.norm, m);
    }
    HIP_OK(hipStreamSynchronize(nullptr));
    if (g_runtime) g_runtime->Check();
    Buffer::Fetch(out.data(), a_->mixture, out.size() * sizeof(float));
    return out;
  }
  int HotLayers(int rows = nemochonk::kHotRowsMax) const {
    int n = 0;
    for (int g = 0; g < nemochonk::kMoe; ++g) n += split_ && split_->HasHot(g, rows);
    return n;
  }

 private:
  static nemochonk::SplitLoad Adapt(nemochonk::SplitLoad split) {
    split.distinct_groups = g_distinct;
    g_runtime = split.runtime;
    return split;
  }
};

[[noreturn]] void Fail(const std::string& what) { throw std::runtime_error("split_live: " + what); }
void Need(bool ok, const std::string& what) {
  if (!ok) Fail(what);
}
double Since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Fnv {
  uint64_t h = 14695981039346656037ull;
  void Add(const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
  }
  template <class T>
  void Add(const T& value) {
    Add(&value, sizeof(value));
  }
  std::string Hex() const {
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(h));
    return text;
  }
};

std::string Quote(const std::string& s) {
  std::string out = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') out += '\\', out += c;
    else if (static_cast<unsigned char>(c) < 0x20) out += ' ';
    else out += c;
  }
  return out + '"';
}

// ---- Cases ----

enum class Kind {
  kPlain,  // each stream opens after `join` decode steps
  kReuse,  // the first stream, then its follow-up turn, a branch before the end of the prompt and an exact retry
  kFork,   // a second stream copies the slot of the first
  kPack,   // several prompts in one pass against each of them alone
  kWarm,   // the first `warm` tokens, then the whole prompt behind the cached ones
  kExperts,  // expert layers alone, with chosen routes
};
struct Stream {
  OpenRequest r;
  int join = 0;
};
struct Case {
  std::string name;
  std::vector<Stream> streams;
  Kind kind = Kind::kPlain;
  bool logits = true;  // false: tokens only. No logit copy then waits between two steps, as in the server.
  int every = 0;       // above 0: a prompt that joins runs with decode passes between its layers
  std::string draft;   // --decode: the policy and the launch order, as the keys of CRUCIBLE_SPLIT
  int order = 0;
  int warm = 0;  // kPack: rows of each prompt that an earlier request leaves in the cache
  bool lanes_first = false;  // --one: the run in lanes before the one without
  int checkpoint = 0;  // kPlain: a checkpoint behind this row of the first launch, and the rest of the launch from it
  int decoders = 1;  // kPack with every > 0: the first streams, which decode together in every pass until all end
  std::vector<std::pair<int, std::vector<int>>> experts;  // kExperts: group and routes

  std::string Digest() const {
    Fnv f;
    f.Add(kind), f.Add(logits), f.Add(every);
    if (order || !draft.empty()) f.Add(order), f.Add(draft.data(), draft.size());
    if (warm) f.Add(warm);
    if (decoders != 1) f.Add(decoders);
    if (checkpoint) f.Add(checkpoint);
    for (const auto& [group, ids] : experts) f.Add(group), f.Add(ids.data(), ids.size() * sizeof(int));
    for (const auto& s : streams) {
      f.Add(s.r.ids.data(), s.r.ids.size() * sizeof(int));
      f.Add(s.join), f.Add(s.r.max_tokens), f.Add(s.r.spec), f.Add(s.r.lookup), f.Add(s.r.lookup_min);
      f.Add(s.r.temperature), f.Add(s.r.min_p), f.Add(s.r.seed), f.Add(s.r.cache_prefix_tokens);
      f.Add(s.r.cache_control.data(), s.r.cache_control.size());
    }
    return f.Hex();
  }
};

class Text {
 public:
  explicit Text(const std::string& path) {
    if (path.empty()) {
      for (int i = 0; i < 40000; ++i) ids_.push_back(1000 + int(int64_t(i) * 719 % 13000));
      return;
    }
    std::ifstream in(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    Need(bytes.size() >= 4096 && bytes.size() % sizeof(int) == 0, "--ids needs at least 1,024 int32 tokens: " + path);
    ids_.resize(bytes.size() / sizeof(int));
    std::memcpy(ids_.data(), bytes.data(), bytes.size());
    std::erase_if(ids_, [](int id) { return id < 1000 || id >= nemochonk::kVocab; });  // no control tokens
    Need(!ids_.empty(), "--ids holds no text tokens");
  }
  // BOS and n - 1 tokens.
  std::vector<int> Take(size_t offset, int n) const {
    std::vector<int> out{1};
    for (int i = 1; i < n; ++i) out.push_back(ids_[(offset + size_t(i)) % ids_.size()]);
    return out;
  }

 private:
  std::vector<int> ids_;
};

OpenRequest Request(std::vector<int> ids, int tokens, int spec, int lookup = 0) {
  OpenRequest r;
  r.ids = std::move(ids);
  r.max_tokens = tokens;
  r.default_stop = false;  // equal lengths, also past EOS
  r.spec = spec;
  r.lookup = lookup;
  r.lookup_min = lookup ? 1 : r.lookup_min;  // The nonsense text of --distinct repeats single tokens at best.
  r.cache_control = "bypass";
  return r;
}
OpenRequest Sampled(OpenRequest r) {
  r.temperature = 0.7;
  r.min_p = 0.005;
  r.seed = 1257;
  return r;
}

std::vector<Case> ExactCases(const Text& text) {
  std::vector<Case> out;
  size_t at = 0;
  // Each prompt gets its own text, so no case can hit the pages of another one.
  const auto prompt = [&](int n) { return text.Take(at += 977, n); };
  // Prompt lengths on both sides of each kernel choice: 8 and 1,024 rows, a 64-row page, the 2,048 rows of the sparse
  // attention (2,040 crosses it in decode), and two parts with chunks=2 (4,097).
  for (const int n : {5, 9, 63, 64, 65, 129, 1023, 1025, 2040, 4097}) {
    const auto ids = prompt(n);
    for (const int spec : {0, 5})
      out.push_back({"p" + std::to_string(n) + "-s" + std::to_string(spec), {{Request(ids, 32, spec)}}});
  }
  out.push_back({"p129-s2", {{Request(prompt(129), 32, 2)}}});  // the linear window; three and more drafts are a tree
  out.push_back({"p135-sampled", {{Sampled(Request(prompt(135), 32, 5))}}});
  // Lookup windows of eight rows: 8, 16 and 32 packed rows.
  const auto copy = [&] {
    auto ids = prompt(300);
    const std::vector<int> again(ids.begin() + 1, ids.begin() + 80);
    ids.insert(ids.end(), again.begin(), again.end());
    return Request(std::move(ids), 40, 0, 7);
  };
  for (const int streams : {1, 2, 4}) {
    Case c{"lookup" + std::to_string(streams), {}};
    for (int i = 0; i < streams; ++i) c.streams.push_back({copy()});
    out.push_back(std::move(c));
  }
  // Streams that join one after another. With drafts the pass grows over 16 rows and falls again.
  const auto batch = [&](const std::string& name, int streams, int spec, int tokens, bool logits) {
    Case c{name, {}, Kind::kPlain, logits};
    for (int i = 0; i < streams; ++i) {
      auto r = Request(prompt(17 + 31 * i), tokens + i, spec);
      c.streams.push_back({i % 2 ? Sampled(std::move(r)) : std::move(r), 2 * i});
    }
    out.push_back(std::move(c));
  };
  batch("b4-s3", 4, 3, 24, true);
  batch("b8-s3", 8, 3, 32, true);
  batch("b8-s0", 8, 0, 24, true);
  batch("b8-s3-quiet", 8, 3, 48, false);
  out.push_back({"p4097-s5-quiet", {{Request(prompt(4097), 48, 5)}}, Kind::kPlain, false});
  // A long prompt with decode passes of three other streams between its layers.
  Case between{"between", {}, Kind::kPlain, true, 5};
  for (int i = 0; i < 3; ++i) between.streams.push_back({Request(prompt(40 + i), 96, 3)});
  between.streams.push_back({Request(prompt(9000), 12, 3), 2});
  out.push_back(std::move(between));
  // Packed prompt passes: the first and the last length that fit, both sides of the sparse attention, a full pass.
  const auto pack = [&](const std::string& name, std::initializer_list<int> rows, int spec, int every, int warm = 0) {
    Case c{name, {}, Kind::kPack, true, every};
    c.warm = warm;
    if (every) c.streams.push_back({Request(prompt(70), 160, spec)});
    for (const int n : rows) {
      c.streams.push_back({Request(prompt(n), 12, spec)});
      c.streams.back().r.cache_control = "auto";
    }
    out.push_back(std::move(c));
  };
  pack("pack2-s0", {1100, 1025}, 0, 0);
  pack("pack4-s0", {1025, 2509, 4095, 2904}, 0, 0);
  pack("pack4-s5", {2904, 1025, 2047, 2509}, 5, 0);
  pack("pack5-full-s5", {3300, 1700, 4095, 2700, 4010}, 5, 0);
  pack("pack1-between-s5", {2700}, 5, 5);
  pack("pack4-between-s5", {2509, 1500, 4095, 2904}, 5, 5);
  // The scheduler asks for fewer decode passes in a pass of several prompts, and for the rest of prompts behind a cached
  // prefix (prefill_pack_warm): on both sides of the sparse attention, also behind a last page that is not full.
  pack("pack4-between15-s5", {2509, 1500, 4095, 2904}, 5, 15);
  pack("pack3-warm640-s5", {2000, 3300, 4700}, 5, 0, 640);
  pack("pack3-warm5000-s5", {6100, 7500, 8900}, 5, 0, 5000);
  pack("pack2-warm5000-between15-s5", {6500, 7500}, 5, 15, 5000);
  out.push_back({"p16500-s5", {{Request(prompt(16500), 8, 5)}}});  // one full pass of 16,384 rows
  // Checkpoints: the same prompt again, a follow-up turn, a branch. And a copied slot.
  for (const int n : {125, 2053}) {
    auto r = Request(prompt(n), 9, 3);
    r.cache_control = "auto";
    r.cache_prefix_tokens = n - 7;
    out.push_back({"reuse" + std::to_string(n), {{std::move(r)}}, Kind::kReuse});
  }
  auto donor = Request(prompt(200), 24, 3);
  donor.cache_control = "auto";
  out.push_back({"fork", {{std::move(donor)}}, Kind::kFork});
  // Passes of one, two and three rows without drafts, on both sides of the sparse attention. HotCases has the wider ones.
  for (const int context : {200, 2100})
    for (const int rows : {1, 2, 3}) {
      Case c{"rows" + std::to_string(rows) + "-c" + std::to_string(context), {}};
      for (int i = 0; i < rows; ++i) c.streams.push_back({Request(prompt(context), 24, 0)});
      out.push_back(std::move(c));
    }
  return out;
}

// The prompt lanes of nlanes=2 against one lane. lane-pN: one prompt, on both sides of the shortest launch in lanes and of
// each cut, then several launches. lane-warm: a launch of 16,384 rows from about 10,000 on, so lane B crosses 16,384, and
// from 1,200 on. lane-ckptN: a checkpoint at the cut (8,192) and on each side of it. lane-packN: 8K, 12K and 16K rows; in
// -short lane A has only prompts of up to 2,048 tokens. lane-pack-warm640: prompts that go on behind 640 cached tokens.
// lane-between: decode passes between the layers of short launches; the rest of the prompt may use lanes once the others end.
// time-X-a, -b: launch times, with --one in both orders. time-warmup is not for reading.
std::vector<Case> LaneCases(const Text& text) {
  std::vector<Case> out;
  size_t at = 200000;
  const auto prompt = [&](int n) { return text.Take(at += 977, n); };
  for (const int n : {8191, 8192, 8193, 8250, 12000, 16384, 16500, 40000, 100000, 250000})
    out.push_back({"lane-p" + std::to_string(n), {{Request(prompt(n), 24, 5)}}});
  for (const int cached : {10000, 1200}) {
    Case warm{"lane-warm" + std::to_string(cached), {{Request(prompt(cached + 16384), 24, 5)}}, Kind::kWarm};
    warm.streams[0].r.cache_control = "auto";
    warm.warm = cached;
    out.push_back(std::move(warm));
  }
  const auto same = prompt(16384);
  for (const int row : {8191, 8192, 8193}) {
    Case c{"lane-ckpt" + std::to_string(row), {{Request(same, 24, 5)}}};
    c.checkpoint = row;
    out.push_back(std::move(c));
  }
  const auto pack = [&](const std::string& name, std::initializer_list<int> rows, int every, int cached = 0) {
    Case c{name, {}, Kind::kPack, true, every};
    c.warm = cached;
    if (every) c.streams.push_back({Request(prompt(70), 160, 5)});
    for (const int n : rows) {
      c.streams.push_back({Request(prompt(n), 12, 5)});
      c.streams.back().r.cache_control = "auto";
    }
    out.push_back(std::move(c));
  };
  pack("lane-pack8k", {4095, 2000, 2200}, 0);
  pack("lane-pack8k-short", {1025, 1100, 2040, 1100, 3000}, 0);
  pack("lane-pack12k", {3000, 3000, 3000, 3000}, 0);
  pack("lane-pack16k", {3300, 1700, 4095, 2700, 4010}, 0);
  pack("lane-pack-warm640", {3300, 2700, 4095, 4010}, 0, 640);
  pack("lane-between-pack", {2509, 1500, 4095, 2904}, 5);
  Case between{"lane-between", {}, Kind::kPlain, true, 5};
  for (int i = 0; i < 3; ++i) between.streams.push_back({Request(prompt(40 + i), 96, 3)});
  between.streams.push_back({Request(prompt(18676), 12, 3), 2});
  out.push_back(std::move(between));
  // The rows of time-burst are those of eight prompts of the trace of 28 Dec 2026 that filled one launch.
  out.push_back({"time-warmup", {{Request(prompt(16384), 8, 0)}}});
  for (const bool lanes_first : {false, true}) {
    const size_t from = out.size();
    out.push_back({"time-8k", {{Request(prompt(8192), 24, 0)}}});
    out.push_back({"time-16k", {{Request(prompt(16384), 24, 0)}}});
    pack("time-burst", {2557, 2264, 2151, 1614, 1639, 2074, 1870, 1495}, 0);
    if (lanes_first) out.push_back({"time-100k", {{Request(prompt(100000), 24, 0)}}});
    for (size_t i = from; i < out.size(); ++i) out[i].name += lanes_first ? "-b" : "-a", out[i].lanes_first = lanes_first;
  }
  return out;
}

// Hot experts. hot-xM-KIND: M rows through each expert layer alone, with every route hot, none, or both in one row and
// in one pass. hot-rM-cC: M rows of the whole model after C tokens of context, on both sides of the sparse attention.
// hot-pack: decode passes of several streams inside a packed prompt pass.
std::vector<Case> HotCases(const Text& text, const nemochonk::HotExperts& hot) {
  using namespace nemochonk;
  std::vector<Case> out;
  for (const int m : {4, 5, 7, 8, 12, 16})
    for (const std::string kind : {"all", "none", "mixed"}) {
      Case c{"hot-x" + std::to_string(m) + "-" + kind, {}, Kind::kExperts};
      for (int g = 0; g < kMoe; ++g) {
        std::vector<int> in, cold, ids;
        for (int e = 0; e < nemochonk::kExperts; ++e) (hot.Has(g, e) ? in : cold).push_back(e);
        if (int(in.size()) < kTop || int(cold.size()) < kTop) continue;
        for (int r = 0; r < m; ++r) {
          // Routes from the hot experts: all, none; in a mixed pass rows of 5, 10, 0 and 1.
          const int from_hot = kind == "all" ? kTop : kind == "none" ? 0 : std::array{5, kTop, 0, 1}[size_t(r % 4)];
          for (int k = 0; k < kTop; ++k) {
            // Alternate, so the order of the additions crosses between the devices. Each kind's first route is the same in
            // all rows, which gives a wide group; the others spread.
            const bool is_hot = from_hot == 5 ? k % 2 == 0 : k < from_hot;
            const auto& pick = is_hot ? in : cold;
            const size_t step = k < 2 ? size_t(k) : size_t(k) + size_t(r) * 7;
            ids.push_back(pick[step % pick.size()]);
          }
          // Ten different experts, as the router gives.
          for (int k = 0; k < kTop; ++k)
            for (auto row = ids.end() - kTop; std::find(row, row + k, row[k]) != row + k;) {
              const auto& pick = hot.Has(g, row[k]) ? in : cold;
              row[k] = pick[size_t(std::ranges::find(pick, row[k]) - pick.begin() + 1) % pick.size()];
            }
        }
        c.experts.emplace_back(g, std::move(ids));
      }
      Need(!c.experts.empty(), "--hot: no layer of the list has ten hot experts");
      out.push_back(std::move(c));
    }
  size_t at = 50000;
  const auto prompt = [&](int n) { return text.Take(at += 977, n); };
  for (const int context : {200, 2100}) {
    const auto add = [&](int rows, int streams, int spec) {
      Case c{"hot-r" + std::to_string(rows) + "-c" + std::to_string(context), {}};
      for (int i = 0; i < streams; ++i) c.streams.push_back({Request(prompt(context), 24, spec)});
      out.push_back(std::move(c));
    };
    add(4, 4, 0), add(8, 8, 0);
    add(12, 4, 2);  // three rows for each stream
    // Two lookup windows of eight rows.
    Case c{"hot-r16-c" + std::to_string(context), {}};
    for (int i = 0; i < 2; ++i) {
      auto ids = prompt(context - 80);
      const std::vector<int> again(ids.begin() + 1, ids.begin() + 81);
      ids.insert(ids.end(), again.begin(), again.end());
      c.streams.push_back({Request(std::move(ids), 40, 0, 7)});
    }
    out.push_back(std::move(c));
  }
  const auto pack = [&](const std::string& name, int decoders, int context, std::initializer_list<int> rows) {
    Case c{name, {}, Kind::kPack, true, 5};
    c.decoders = decoders;
    for (int i = 0; i < decoders; ++i) c.streams.push_back({Request(prompt(context), 64, 0)});
    for (const int n : rows) {
      c.streams.push_back({Request(prompt(n), 12, 0)});
      c.streams.back().r.cache_control = "auto";
    }
    out.push_back(std::move(c));
  };
  pack("hot-pack4-between4", 4, 70, {2509, 1500, 4095, 2904});
  pack("hot-pack2-between6", 6, 70, {2700, 3300});
  pack("hot-pack2-between4-c2100", 4, 2100, {2700, 3300});
  // Passes of one, two and three rows between the layers of a prompt: the four-row `up` of order 4 writes past them.
  pack("hot-pack1-between1", 1, 70, {2700});
  pack("hot-pack2-between2", 2, 70, {2700, 3300});
  pack("hot-pack1-between3-c2100", 3, 2100, {2700});
  // Twelve rows: a lookup window of eight beside four streams of one row. hot-r12 reached 9 and 11 rows only (window r2-exact).
  Case wide{"hot-r12-window", {}};
  auto ids = prompt(300);
  const std::vector<int> again(ids.begin() + 1, ids.begin() + 81);
  ids.insert(ids.end(), again.begin(), again.end());
  wide.streams.push_back({Request(std::move(ids), 40, 0, 7)});
  for (int i = 0; i < 4; ++i) wide.streams.push_back({Request(prompt(200), 40, 0)});
  out.push_back(std::move(wide));
  return out;
}

// Tokens only. speed-arN: N rows in each pass, so step_ms is the pass time at R = N.
std::vector<Case> SpeedCases(const Text& text) {
  std::vector<Case> out;
  size_t at = 1000;
  const auto add = [&](const std::string& name, int streams, int prompt, int tokens, int spec) {
    Case c{"speed-" + name, {}, Kind::kPlain, false};
    for (int i = 0; i < streams; ++i) c.streams.push_back({Request(text.Take(at += 1511, prompt), tokens, spec)});
    out.push_back(std::move(c));
  };
  for (const int rows : {1, 2, 4, 8}) add("ar" + std::to_string(rows), rows, 200, 64, 0);
  add("mtp1", 1, 200, 256, 5);
  add("mtp4", 4, 200, 128, 3);
  add("p33000", 1, 33000, 2, 5);
  return out;
}

// One user, four and eight under several draft policies, and passes of a fixed width under each launch order. Tokens only.
// nd-rN-oK: N rows, order K. nd-uN-oK-POLICY: N users. The same N has the same prompts, so the tokens must agree.
std::vector<Case> DecodeCases(const Text& text) {
  std::vector<Case> out;
  const auto add = [&](std::string name, int streams, int tokens, int spec, int order, std::string draft) {
    Case c{std::move(name), {}, Kind::kPlain, false, 0, std::move(draft), order};
    for (int i = 0; i < streams; ++i) c.streams.push_back({Request(text.Take(3000 + size_t(i) * 1511, 200), tokens, spec)});
    out.push_back(std::move(c));
  };
  add("nd-warm", 4, 32, 3, 0, "");
  for (const int rows : {1, 2, 3, 4, 8, 16})
    for (const int order : {0, 1, 2, 3, 4, 0})  // 0 again: the spread between two equal runs
      add("nd-r" + std::to_string(rows) + "-o" + std::to_string(order) + (order || out.back().order == 0 ? "" : "b"),
          rows, 96, 0, order, "");
  // A repeated text gives lookup windows of eight rows: 32 rows for four streams, outside the fused path.
  Case wide{"nd-r32-o0", {}, Kind::kPlain, false};
  for (int i = 0; i < 4; ++i) {
    auto ids = text.Take(9000 + size_t(i) * 977, 300);
    const std::vector<int> again(ids.begin() + 1, ids.begin() + 200);
    ids.insert(ids.end(), again.begin(), again.end());
    wide.streams.push_back({Request(std::move(ids), 160, 0, 7)});
  }
  out.push_back(std::move(wide));
  const auto users = [&](int n, int tokens, int order, const char* draft) {
    add("nd-u" + std::to_string(n) + "-o" + std::to_string(order) + "-" + (*draft ? draft : "default"), n, tokens, 5,
        order, draft);
  };
  for (const char* draft : {"", "33333221", "53333221:2:0.8", "53333221:2:1.3", "53333221:2:1.6", "53333221:2:2"})
    users(1, 512, 0, draft);
  for (const char* draft : {"", "52222221", "51111111", "53333221:3", "53333221:4", "53333221:6"}) users(4, 256, 0, draft);
  for (const char* draft : {"", "53333220", "53333222", "53333223", "53333221:3", "53333221:4", "53333222:4", "53333221:6"})
    users(8, 192, 0, draft);
  for (const int n : {1, 4, 8})
    for (const int order : {1, 2, 3, 4}) users(n, n == 1 ? 512 : n == 4 ? 256 : 192, order, "");
  return out;
}

// The file is int32: a length, that many tokens, again. The tokens are fed as they are, control tokens too: drafters are
// trained on chats, not on raw text.
std::vector<std::vector<int>> ReadPrompts(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<std::vector<int>> prompts;
  for (int n = 0; in.read(reinterpret_cast<char*>(&n), sizeof(n));) {
    Need(n > 0 && n <= 4096, "--prompts: a length outside 1 to 4,096");
    auto& ids = prompts.emplace_back(size_t(n));
    Need(bool(in.read(reinterpret_cast<char*>(ids.data()), n * std::streamsize(sizeof(int)))), "--prompts ends early");
    Need(std::ranges::all_of(ids, [](int id) { return id >= 0 && id < nemochonk::kVocab; }), "--prompts: not a token");
  }
  Need(prompts.size() >= 8, "--prompts needs at least eight prompts: " + path);
  return prompts;
}

// Each prompt alone, then eight together, all with the live defaults.
std::vector<Case> DraftCases(const std::string& path) {
  const auto prompts = ReadPrompts(path);
  std::vector<Case> out;
  const auto add = [&](std::string name, size_t first, size_t count, int tokens, int spec) {
    Case c{std::move(name), {}, Kind::kPlain, false, 0, "", 2};
    for (size_t i = first; i < first + count; ++i) c.streams.push_back({Request(prompts[i], tokens, spec)});
    out.push_back(std::move(c));
  };
  add("dr-warm", 0, 4, 32, 5);
  add("dr-r1", 0, 1, 512, 0);  // no drafts: the pass time and the clock of the card at one row
  for (size_t i = 0; i < prompts.size(); ++i) add("dr-u1-" + std::to_string(i), i, 1, 768, 5);
  add("dr-u8", 0, 8, 384, 5);
  return out;
}

// Launch orders side by side, tokens only. or-rN-oK: N users without drafts, so N rows in each pass. or-KIND-P-oK: prompt P
// with the live drafts, the nine prompts of the nano-prof window. or-u8-oK: eight users with drafts. All runs of one work
// follow each other. An order given twice shows the spread; its second run has a `b` at the end.
std::vector<Case> OrderCases(const std::string& path, const std::vector<int>& orders) {
  const auto prompts = ReadPrompts(path);
  Need(prompts.size() == 16, "--orders needs the 16 prompts of draft-prompts.pl");
  std::vector<Case> out;
  const auto add = [&](const std::string& name, const std::vector<int>& which, int tokens, int spec) {
    std::set<int> seen;
    for (const int order : orders) {
      Case c{"or-" + name + "-o" + std::to_string(order) + (seen.insert(order).second ? "" : "b"), {}, Kind::kPlain, false, 0, "", order};
      for (const int i : which) c.streams.push_back({Request(prompts[size_t(i)], tokens, spec)});
      out.push_back(std::move(c));
    }
  };
  const auto first = [](int n) {
    std::vector<int> which;
    for (int i = 0; i < n; ++i) which.push_back(i);
    return which;
  };
  add("warm", first(4), 32, 5);
  for (const int rows : {1, 2, 3, 4, 8, 16}) add("r" + std::to_string(rows), first(rows), 97, 0);
  const std::pair<const char*, std::array<int, 3>> kinds[] = {{"code", {1, 9, 12}}, {"prose", {0, 5, 8}}, {"think", {3, 10, 11}}};
  for (const auto& [kind, which] : kinds)
    for (const int i : which) add(std::string(kind) + "-" + std::to_string(i), {i}, 384, 5);
  add("u8", first(8), 384, 5);
  return out;
}

// "a,b*": names, or prefixes with a star.
bool Selected(const std::string& name, const std::string& filter) {
  if (filter.empty()) return true;
  std::stringstream in(filter);
  for (std::string part; std::getline(in, part, ',');) {
    if (part == name) return true;
    if (part.ends_with('*') && name.starts_with(part.substr(0, part.size() - 1))) return true;
  }
  return false;
}

// ---- Route dump ----

// The records that the engine appended to CRUCIBLE_ROUTE_DUMP since the last call, as [layer, rows, hash].
class RouteTail {
 public:
  explicit RouteTail(std::string path) : path_(std::move(path)), at_(sizeof(nemochonk::RouteDumpFileHeader)) {}
  std::string Json() {
    if (path_.empty()) return {};
    std::ifstream in(path_, std::ios::binary);
    in.seekg(std::streamoff(at_));
    std::string out;
    nemochonk::RouteDumpRecordHeader h;
    while (in.read(reinterpret_cast<char*>(&h), sizeof(h))) {
      Need(h.record_magic == nemochonk::kRouteDumpRecordMagic, "bad route dump record");
      std::vector<char> body(h.rows * sizeof(nemochonk::RouteDumpRowMeta) + h.total_slots * sizeof(int32_t));
      Need(bool(in.read(body.data(), std::streamsize(body.size()))), "short route dump record");
      Fnv f;
      f.Add(body.data(), body.size());
      out += (out.empty() ? "[" : ",[") + std::to_string(h.moe_layer) + "," + std::to_string(h.rows) + ",\"" + f.Hex() +
             "\"]";
      at_ += sizeof(h) + body.size();
    }
    return ",\"routes\":[" + out + "]";
  }

 private:
  std::string path_;
  size_t at_;
};

// ---- Runs ----

struct Track {
  uint64_t id = 0;
  std::vector<int> tokens;
  std::vector<std::string> rows;  // the first 64 bits of the SHA-256 of each logit row
  uint64_t cached = 0;
  int64_t proposed = 0, accepted = 0;
  bool done = false;
};

class Runner {
 public:
  Runner(EngineBackend& engine, SessionBackend& session)
      : engine_(engine), session_(session), row_(size_t(engine.Info().vocab)) {}

  // The fields of the result line after the name.
  std::string Run(const Case& c) {
    tracks_.clear();
    step_ms_.clear();
    step_rows_.clear();
    logits_ = c.logits;
    finite_ = true;
    widest_ = 0;
    if (g_network) g_network->split_launches_ = {}, g_network->lane_count_ = {};
    g_checkpoint_row = c.checkpoint;
    g_checkpoint_hash.clear();
    prefill_s_ = packed_s_ = 0;
    parts_ = 0;
    switch (c.kind) {
      case Kind::kPlain: Plain(c); break;
      case Kind::kReuse: Reuse(c.streams.at(0).r); break;
      case Kind::kFork: Fork(c.streams.at(0).r); break;
      case Kind::kPack: Pack(c); break;
      case Kind::kExperts: Experts(c); break;
      case Kind::kWarm: {
        auto head = c.streams.at(0).r;
        head.ids.resize(size_t(c.warm));
        Whole(head);
        Whole(c.streams[0].r);
        Need(tracks_.back().cached > 0, "a warm prompt found no cached prefix");
        break;
      }
    }
    if (c.checkpoint) {
      Need(!g_checkpoint_hash.empty(), "no launch was longer than the row of the checkpoint");
      tracks_.at(0).rows.push_back(g_checkpoint_hash);
    }
    return Json(c);
  }
  uint64_t StartOne(const OpenRequest& r) {  // up to the first token; the slot stays open
    const uint64_t id = Open(r, 0);
    Prefill(id, {}, 0);
    return id;
  }
  void Forget() { tracks_.clear(); }

 private:
  Track& Find(uint64_t id) {
    for (auto& t : tracks_)
      if (t.id == id) return t;
    Fail("event of an unknown request");
  }
  uint64_t Open(const OpenRequest& r, uint64_t donor) {
    const uint64_t id = ++next_id_;
    const auto events = donor ? session_.OpenFork(id, r, donor) : session_.Open(id, r);
    Need(events.size() == 1 && events[0].kind == CRUCIBLE_EVENT_OPENED, "open failed");
    tracks_.push_back({});
    tracks_.back().id = id;
    tracks_.back().cached = events[0].cached_tokens;
    return id;
  }
  // `order` holds the requests of the pass in the order of their logit rows.
  int Take(const Events& events, std::span<const uint64_t> order) {
    std::map<uint64_t, size_t> first;
    std::map<uint64_t, int64_t> proposed;
    for (const uint64_t id : order) first[id] = Find(id).tokens.size(), proposed[id] = Find(id).proposed;
    for (const auto& e : events) {
      Need(first.contains(e.request_id), "event of a request outside the pass");
      auto& t = Find(e.request_id);
      Need(!t.done, "event after the end of a request");
      if (e.kind == CRUCIBLE_EVENT_TOKEN) t.tokens.push_back(e.token);
      else if (e.kind == CRUCIBLE_EVENT_DONE) t.done = true;
      else Fail("unexpected event " + std::to_string(e.kind) + ": " + e.message);
      t.proposed = e.draft_proposed;
      t.accepted = e.draft_accepted;
    }
    int rows = 0, width = 0;
    for (const uint64_t id : order) {
      auto& t = Find(id);
      width += 1 + int(t.proposed - proposed[id]);
      for (size_t i = first[id]; i < t.tokens.size(); ++i, ++rows)
        if (logits_) t.rows.push_back(HashRow(rows));
    }
    widest_ = std::max(widest_, width);
    if (rows) Need(rows == engine_.LogitRows(), "the engine holds another number of committed logit rows");
    return width;
  }
  std::string HashRow(int row) {
    engine_.CopyLogits(row, 1, row_.data());
    finite_ = finite_ && std::all_of(row_.begin(), row_.end(), [](float x) { return std::isfinite(x); });
    Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(row_.data()), row_.size() * sizeof(float));
    return sha.HexDigest().substr(0, 16);
  }
  std::vector<uint64_t> Active(uint64_t except = 0) const {
    std::vector<uint64_t> ids;
    for (const auto& t : tracks_)
      if (!t.done && !t.tokens.empty() && t.id != except) ids.push_back(t.id);
    return ids;
  }
  void Prefill(uint64_t id, std::vector<uint64_t> decoders, int every) {
    const auto start = Clock::now();
    while (Find(id).tokens.empty()) {
      const auto part = [&](const Events& events) {
        std::erase_if(decoders, [&](uint64_t d) { return Find(d).done; });
        Take(events, decoders);
      };
      std::erase_if(decoders, [&](uint64_t d) { return Find(d).done; });
      // `part` changes its own list while the session walks the argument.
      const auto live = decoders;
      const auto events = live.empty() ? session_.Prefill(id, {}, 0, {}) : session_.Prefill(id, live, every, part);
      Take(events, std::span(&id, 1));
    }
    prefill_s_ += Since(start);
  }
  void Decode(std::vector<uint64_t> ids, bool draft, bool rotate = true) {
    // Another row order in each pass, as slots come and go in the server.
    if (rotate && ids.size() > 1) std::rotate(ids.begin(), ids.begin() + std::ptrdiff_t(step_ms_.size() % ids.size()), ids.end());
    const auto start = Clock::now();
    const auto events = draft ? session_.VerifyStep(ids) : session_.Step(ids);
    step_ms_.push_back(1e3 * Since(start));
    step_rows_.push_back(Take(events, ids));
  }
  void Plain(const Case& c) {
    size_t opened = 0;
    bool draft = false;
    for (int step = 0;; ++step) {
      for (; opened < c.streams.size() && c.streams[opened].join <= step; ++opened) {
        const auto& r = c.streams[opened].r;
        draft = draft || r.spec || r.lookup;
        const uint64_t id = Open(r, 0);
        Prefill(id, c.every ? Active(id) : std::vector<uint64_t>{}, c.every);
      }
      const auto ids = Active();
      if (ids.empty() && opened == c.streams.size()) return;
      if (!ids.empty()) Decode(ids, draft);
    }
  }
  std::vector<int> Whole(const OpenRequest& r) {
    const uint64_t id = Open(r, 0);
    Prefill(id, {}, 0);
    while (!Find(id).done) Decode({id}, r.spec || r.lookup);
    return Find(id).tokens;
  }
  void Reuse(const OpenRequest& first) {
    const auto reply = Whole(first);
    auto next = first;
    next.shared_prefix_tokens = int(first.ids.size());  // keep the state of the first prompt for the retry
    next.ids.insert(next.ids.end(), reply.begin(), reply.end());
    next.ids.insert(next.ids.end(), {2, 3, 110870, 4});
    Whole(next);
    auto branch = first;
    branch.ids.resize(size_t(first.cache_prefix_tokens));
    branch.ids.insert(branch.ids.end(), {3, 1032, 4});
    Whole(branch);
    Whole(first);
  }
  // Prompts of unequal length in one pass. An engine without packed passes (the reference) reads each prompt alone, in a
  // session where nothing else runs. every > 0: stream 0 decodes between the layers of the pass. Then each stream decodes
  // alone, so its logits show its K/V rows, recurrent state and drafts. The engine keeps the prompt logits of the last
  // prompt only, so row 0 of a stream has no hash.
  void Pack(const Case& c) {
    const bool packs = session_.Info().pack_rows > 0;
    const size_t first = c.every ? size_t(c.decoders) : 0;
    std::vector<uint64_t> ids;
    // Several decoders stay together until the end, so that every pass has the same rows with and without the prompts.
    const auto together = [&] {
      const auto live = [&] {
        std::vector<uint64_t> some(ids.begin(), ids.begin() + std::ptrdiff_t(first));
        std::erase_if(some, [&](uint64_t id) { return Find(id).done; });
        return some;
      };
      for (auto some = live(); !some.empty(); some = live()) Decode(some, true, false);
    };
    const auto finish = [&](size_t i) {
      while (!Find(ids[i]).done) Decode({ids[i]}, c.streams[i].r.spec);
    };
    for (size_t i = first; c.warm && i < c.streams.size(); ++i) {
      auto head = c.streams[i].r;
      head.ids.resize(size_t(c.warm));
      Whole(head);
    }
    for (size_t i = 0; i < c.streams.size(); ++i) {
      ids.push_back(Open(c.streams[i].r, 0));
      Need(!c.warm || i < first || Find(ids[i]).cached > 0, "a warm prompt found no cached prefix");
      if (packs && i >= first) continue;
      Prefill(ids[i], {}, 0);
      if (logits_) Find(ids[i]).rows[0] = "-";
      if (packs) continue;
      if (first < 2) finish(i);
      else if (i + 1 == first) together();
      else if (i >= first) finish(i);
    }
    if (packs) {
      const std::vector<uint64_t> prompts(ids.begin() + std::ptrdiff_t(first), ids.end());
      const std::vector<uint64_t> live(ids.begin(), ids.begin() + std::ptrdiff_t(first));
      auto running = live;
      const auto part = [&](const Events& events) {
        std::erase_if(running, [&](uint64_t id) { return Find(id).done; });
        Take(events, running);
        ++parts_;
      };
      const auto start = Clock::now();
      for (const auto& e : session_.PrefillPacked(prompts, live, c.every, first ? PartCallback(part) : nullptr)) {
        auto& t = Find(e.request_id);
        Need(e.kind == CRUCIBLE_EVENT_TOKEN && t.tokens.empty(), "a packed prompt gave something else than one token");
        t.tokens.push_back(e.token);
        if (logits_) t.rows.push_back("-");
      }
      packed_s_ = Since(start);
      prefill_s_ += packed_s_;
      Need(!first || parts_ > 1, "no decode pass ran inside the packed pass");
      for (const uint64_t id : prompts) Need(Find(id).tokens.size() == 1, "a packed prompt gave no token");
      if (first > 1) together();
      for (size_t i = 0; i < ids.size(); ++i) finish(i);
    }
    // The checkpoints inside the pass: prompts that leave the first ones after their last full page.
    for (size_t i = first; i < c.streams.size(); ++i) {
      auto branch = c.streams[i].r;
      if (branch.ids.size() % 64 == 0) continue;
      branch.ids[branch.ids.size() - branch.ids.size() % 64] = 1032;
      Whole(branch);
    }
  }
  // One track per layer, one hash per row of the mixture.
  void Experts(const Case& c) {
    for (const auto& [group, ids] : c.experts) {
      const auto out = g_network->ExpertPass(group, ids);
      auto& t = tracks_.emplace_back();
      for (size_t at = 0; at < out.size(); at += nemochonk::kLatent) {
        finite_ = finite_ && std::all_of(&out[at], &out[at] + nemochonk::kLatent, [](float x) { return std::isfinite(x); });
        Sha256 sha;
        sha.Update(reinterpret_cast<const uint8_t*>(&out[at]), nemochonk::kLatent * sizeof(float));
        t.rows.push_back(sha.HexDigest().substr(0, 16));
        t.tokens.push_back(group);
      }
      widest_ = int(t.rows.size());
    }
  }
  void Fork(const OpenRequest& r) {
    const uint64_t donor = Open(r, 0);
    Prefill(donor, {}, 0);
    const uint64_t child = Open(r, donor);
    Need(Find(child).cached == r.ids.size(), "OpenFork did not copy the slot");
    Prefill(child, {}, 0);
    for (auto ids = Active(); !ids.empty(); ids = Active()) Decode(ids, true);
  }

  std::string Json(const Case& c) const {
    std::string out = ",\"finite\":" + std::string(finite_ ? "true" : "false") + ",\"streams\":[";
    size_t tokens = 0, prompt = 0;
    for (const auto& s : c.streams) prompt += s.r.ids.size();
    for (size_t i = 0; i < tracks_.size(); ++i) {
      const auto& t = tracks_[i];
      tokens += t.tokens.size();
      out += (i ? ",{" : "{") + std::string("\"cached\":") + std::to_string(t.cached) +
             ",\"proposed\":" + std::to_string(t.proposed) + ",\"accepted\":" + std::to_string(t.accepted) +
             ",\"tokens\":[";
      for (size_t j = 0; j < t.tokens.size(); ++j) out += (j ? "," : "") + std::to_string(t.tokens[j]);
      out += "],\"rows\":[";
      for (size_t j = 0; j < t.rows.size(); ++j) out += (j ? ",\"" : "\"") + t.rows[j] + "\"";
      out += "]}";
    }
    double decode_ms = 0;
    for (const double ms : step_ms_) decode_ms += ms;
    auto sorted = step_ms_;
    std::sort(sorted.begin(), sorted.end());
    char timing[256];
    std::snprintf(timing, sizeof(timing),
                  "],\"prompt_tokens\":%zu,\"decode_tokens\":%zu,\"prefill_s\":%.4f,\"decode_s\":%.4f,\"steps\":%zu,"
                  "\"step_ms\":%.3f,\"widest\":%d",
                  prompt, tokens - tracks_.size(), prefill_s_, decode_ms / 1e3, sorted.size(),
                  sorted.empty() ? 0.0 : sorted[sorted.size() / 2], widest_);
    out += timing;
    if (g_runtime) {
      const auto& n = g_network->split_launches_;
      out += ",\"order\":" + std::to_string(g_network->split_order_) + ",\"launches\":{\"layers\":" + std::to_string(n.layers) +
             ",\"first\":" + std::to_string(n.first) + ",\"hot\":" + std::to_string(n.hot) + ",\"narrow\":" +
             std::to_string(n.narrow) + ",\"up4\":" + std::to_string(n.up4) + "}";
      const auto& lanes = g_network->lane_count_;
      out += ",\"lanes\":{\"launches\":" + std::to_string(lanes.launches) + ",\"rows\":" + std::to_string(lanes.rows) +
             ",\"whole\":" + std::to_string(lanes.whole) + "},\"packed_s\":" + std::to_string(packed_s_);
    }
    for (size_t i = 0; i < step_ms_.size(); ++i) {
      std::snprintf(timing, sizeof(timing), "%s[%d,%.3f]", i ? "," : ",\"passes\":[", step_rows_[i], step_ms_[i]);
      out += timing;
    }
    return out + (step_ms_.empty() ? "" : "]");
  }

  EngineBackend& engine_;
  SessionBackend& session_;
  std::vector<float> row_;
  std::vector<Track> tracks_;
  std::vector<double> step_ms_;
  std::vector<int> step_rows_;
  uint64_t next_id_ = 0;
  double prefill_s_ = 0, packed_s_ = 0;  // packed_s_: only the pass of several prompts
  int parts_ = 0;  // decode passes inside the packed pass of a case
  int widest_ = 0;
  bool logits_ = true, finite_ = true;
};

// The receives of the trace that waited for the whole timeout, as "channel way". After the first one the abort word ends
// all others at once. Complete only after Runtime::Check() has failed: that drains both devices and writes the trace.
std::vector<std::string> TimedOut(bool with_slot = false) {
  std::vector<std::string> out;
  std::ifstream in(g_runtime->options().trace);
  for (std::string line; std::getline(in, line);) {
    std::istringstream fields(line);
    std::string channel, way;
    double slot = 0, serial = 0, wait_us = 0;
    if (!line.starts_with('#') && fields >> channel >> way >> slot >> serial >> wait_us &&
        wait_us >= 990. * g_runtime->options().timeout_ms)
      out.push_back(channel + " " + way + (with_slot ? " slot " + std::to_string(int(slot)) : ""));
  }
  return out;
}

// A hop that does not arrive. Two devices: one stream sleeps longer than the timeout, the experts' stream, or with `hot`
// the card's, in a pass of four rows. Loopback has one stream and `serial` waits on the host after each hop, so nothing
// can be late there; the abort word stands in.
std::string Fault(Runner& runner, SessionBackend& session, const Text& text, bool hot, int lane) {
  Need(g_runtime, "--fault needs CRUCIBLE_SPLIT");
  const bool one_by_one = g_runtime->Loopback() || g_runtime->options().serial;
  const bool traced = !one_by_one && !g_runtime->options().trace.empty();
  runner.Forget();
  std::vector<uint64_t> ids;
  if (hot) {
    Need(traced, "--fault-hot needs two devices without serial, and trace=");
    Need(g_network->HotLayers(4) > 0, "--fault-hot: no layer uses hot experts in a pass of four rows");
    for (int i = 0; i < 4; ++i) ids.push_back(runner.StartOne(Request(text.Take(70 + size_t(i) * 977, 70), 16, 0)));
  } else {
    if (lane) Need(traced && g_runtime->options().nlanes == 2, "--fault-lane needs two devices without serial, nlanes=2 and trace=");
    // Beside an open stream the session keeps launches of one chunk, which are too short for lanes.
    if (!lane) ids.push_back(runner.StartOne(Request(text.Take(70, 70), 16, 5)));
  }
  const auto step = [&] { return hot ? session.Step(ids) : session.VerifyStep(ids); };
  static unsigned sleep_ms = 0;
  sleep_ms = g_runtime->options().timeout_ms + 1500;
  if (hot) {
    nemochonk::gpu::g_stall_hot_ms = sleep_ms;
  } else if (lane) {
    nemochonk::g_stall_lane = lane, nemochonk::g_stall_lane_ms = sleep_ms;
  } else if (g_runtime->Loopback() || g_runtime->options().serial) {
    g_runtime->Abort("split_live --fault");
  } else {
    const split::DeviceScope scope(g_runtime->Experts());
    const auto late = [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms)); };
    Need(hipLaunchHostFunc(nullptr, late, nullptr) == hipSuccess, "hipLaunchHostFunc failed");
  }
  const auto start = Clock::now();
  std::string message;
  try {
    if (lane) (void)runner.StartOne(Request(text.Take(5000, 9000), 4, 0));
    else step();
  } catch (const FatalError& e) {
    Need(e.Kind() == FatalKind::kDevice, std::string("a lost hop gave another error: ") + e.what());
    message = e.what();
  }
  const double seconds = Since(start);
  Need(!nemochonk::g_stall_lane, "the prompt launch had no lanes");
  Need(!hot || !nemochonk::gpu::g_stall_hot_ms, "the pass of four rows launched no hot experts");
  Need(!message.empty(), "a pass with a lost hop returned a token");
  Need(g_runtime->Lost() && session.Poisoned(), "a lost hop left the session usable");
  try {
    step();
    Fail("a poisoned session accepted a step");
  } catch (const Failure& e) {
    Need(e.Status() == CRUCIBLE_E_POISONED, "a poisoned session gave another status");
  }
  Need(seconds < sleep_ms / 1e3 + 5, "the device error came too late");
  std::string lost;
  if (traced) {
    const auto hops = TimedOut(lane != 0);
    for (const auto& hop : hops) lost += (lost.empty() ? "" : ", ") + hop;
    // Lane A has the first slot of a launch, lane B the second.
    const std::string wanted = lane ? "nano_prompt back slot " + std::to_string(lane - 1)
                                    : hot ? "nano_hot out" : "nano_decode back";
    Need(lost == wanted, "the hop that timed out was not " + wanted + " but: " + (lost.empty() ? "none" : lost));
  }
  char out[64];
  std::snprintf(out, sizeof(out), "{\"fault\":true,\"seconds\":%.2f,\"hop\":", seconds);
  return out + Quote(lost) + ",\"message\":" + Quote(message) + "}";
}

struct Device {
  std::string name, arch;
  bool integrated = false;
  size_t free = 0;
};
std::vector<Device> Devices() {
  int n = 0, current = 0;
  Need(hipGetDeviceCount(&n) == hipSuccess && hipGetDevice(&current) == hipSuccess, "no HIP device");
  std::vector<Device> out(static_cast<size_t>(n));
  for (int d = 0; d < n; ++d) {
    hipDeviceProp_t p{};
    size_t total = 0;
    Need(hipGetDeviceProperties(&p, d) == hipSuccess && hipSetDevice(d) == hipSuccess &&
             hipMemGetInfo(&out[size_t(d)].free, &total) == hipSuccess, "cannot read a HIP device");
    out[size_t(d)].name = p.name, out[size_t(d)].arch = p.gcnArchName, out[size_t(d)].integrated = p.integrated;
  }
  Need(hipSetDevice(current) == hipSuccess, "cannot restore the HIP device");
  return out;
}

struct Args {
  std::string checkpoint, out, one, ids, cases, routes, prompts, overlay, hot;
  std::vector<int> orders;
  int distinct = 0, slots = 8, context = 40960, cache_mib = 2048;
  bool list = false, speed = false, decode = false, fault = false, fault_hot = false, lanes = false;
  int fault_lane = 0, kv_segments = 0;
};
Args Parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    const auto value = [&] {
      Need(i + 1 < argc, "missing value of " + k);
      return std::string(argv[++i]);
    };
    if (k == "--out") a.out = value();
    else if (k == "--one") a.one = value();
    else if (k == "--ids") a.ids = value();
    else if (k == "--prompts") a.prompts = value();
    else if (k == "--orders") {
      std::stringstream in(value());
      for (std::string part; std::getline(in, part, ',');) {
        Need(part.size() == 1 && part[0] >= '0' && part[0] <= '4', "--orders takes a list of 0 to 4");
        a.orders.push_back(part[0] - '0');
      }
    }
    else if (k == "--overlay") a.overlay = value();
    else if (k == "--cases") a.cases = value();
    else if (k == "--hot") a.hot = value();
    else if (k == "--routes") a.routes = value();
    else if (k == "--distinct") a.distinct = std::stoi(value());
    else if (k == "--slots") a.slots = std::stoi(value());
    else if (k == "--context") a.context = std::stoi(value());
    else if (k == "--cache-mib") a.cache_mib = std::stoi(value());
    else if (k == "--list") a.list = true;
    else if (k == "--speed") a.speed = true;
    else if (k == "--decode") a.decode = true;
    else if (k == "--fault") a.fault = true;
    else if (k == "--lanes") a.lanes = true;
    else if (k == "--fault-lane") a.fault_lane = std::stoi(value());
    else if (k == "--kv-segments") a.kv_segments = std::stoi(value());
    else if (k == "--fault-hot") a.fault_hot = true;
    else if (!k.starts_with("--") && a.checkpoint.empty()) a.checkpoint = k;
    else Fail("unknown argument " + k);
  }
  Need(a.list || (!a.checkpoint.empty() && !a.out.empty()), "usage: CHECKPOINT --out FILE [options], or --list");
  Need(a.distinct >= 0 && a.distinct <= nemochonk::kMoe && a.slots >= 1 && a.slots <= nemochonk::kMaxSlots,
       "--distinct or --slots is out of range");
  Need(a.orders.empty() || (a.decode && !a.prompts.empty()), "--orders needs --decode and --prompts");
  Need(int(a.fault) + int(a.fault_hot) + int(a.fault_lane != 0) <= 1, "each kind of --fault needs a process of its own");
  Need(a.fault_lane >= 0 && a.fault_lane <= nemochonk::kMaxPromptLanes && a.kv_segments >= 0, "--fault-lane takes 1 or 2");
  Need(!a.lanes || (!a.decode && !a.speed), "--lanes goes with the exact cases only");
  Need(a.one.empty() || (a.lanes && a.routes.empty()), "--one needs --lanes");
  return a;
}

int Main(int argc, char** argv) {
  const Args args = Parse(argc, argv);
  const Text text(args.ids);
  auto cases = args.lanes && args.hot.empty() ? LaneCases(text) :
               !args.decode ? ExactCases(text) : args.prompts.empty() ? DecodeCases(text) :
               args.orders.empty() ? DraftCases(args.prompts) : OrderCases(args.prompts, args.orders);
  if (!args.hot.empty() && !args.decode) {
    auto more = HotCases(text, nemochonk::HotExperts::Parse(nemochonk::ReadText(args.hot), args.hot));
    std::move(more.begin(), more.end(), std::back_inserter(cases));
  }
  if (args.lanes && !args.hot.empty()) {  // the cases with a stored reference, then those of the lanes
    auto more = LaneCases(text);
    std::move(more.begin(), more.end(), std::back_inserter(cases));
  }
  if (args.speed) {
    auto more = SpeedCases(text);
    std::move(more.begin(), more.end(), std::back_inserter(cases));
  }
  std::erase_if(cases, [&](const Case& c) { return !Selected(c.name, args.cases); });
  Need(!cases.empty(), "--cases selects nothing");
  if (args.list) {
    for (const auto& c : cases) std::printf("%s %s\n", c.name.c_str(), c.Digest().c_str());
    return 0;
  }
  for (const auto& c : cases) {
    Need(int(c.streams.size()) + (c.kind == Kind::kFork) <= args.slots, c.name + " needs more --slots");
    for (const auto& s : c.streams)
      Need(int(s.r.ids.size()) + s.r.max_tokens + 32 <= args.context, c.name + " needs a larger --context");
  }

  // Both are read once, before the first HIP call and in the network's constructor.
  Need(SetRuntimeMemoryDefaults(), "cannot set the ROCm memory defaults");
  Need(!NumericsExact(), "the split needs default numerics");
  if (!args.routes.empty()) {
    std::filesystem::remove(args.routes);  // the engine appends
    Need(setenv("CRUCIBLE_ROUTE_DUMP", args.routes.c_str(), 1) == 0, "cannot set CRUCIBLE_ROUTE_DUMP");
  }
  std::ofstream out(args.out, std::ios::trunc);
  Need(bool(out), "cannot write " + args.out);
  std::ofstream one;
  if (!args.one.empty()) one.open(args.one, std::ios::trunc), Need(bool(one), "cannot write " + args.one);

  FatalScope fatal(FatalMode::kThrow);
  g_distinct = args.distinct;
  const auto before = Devices();
  const auto start = Clock::now();
  LoadConfig load;
  load.checkpoint = args.checkpoint;
  load.context = args.context;
  load.draft_overlay = args.overlay;
  auto engine = std::make_unique<nemochonk::NemoEngine<TestNetwork>>(load);
  SessionConfig config;
  config.slots = args.slots;
  config.cache_mib = args.cache_mib;
  // Room for every slot at full context from the start, in every mode: results then never depend on free memory.
  // Counted for all slots together: a segment for each slot would not leave the room for hot experts.
  config.kv_min_segments =
      uint32_t((args.slots * (args.context / 64 + 2) + kKvDefaultPagesPerSegment - 1) / kKvDefaultPagesPerSegment);
  if (args.kv_segments) config.kv_min_segments = uint32_t(args.kv_segments);
  auto session = engine->CreateSession(config);
  const double load_s = Since(start);

  const auto after = Devices();
  const auto env = [](const char* name) { return Quote(std::getenv(name) ? std::getenv(name) : ""); };
  std::string meta = "{\"meta\":{\"split\":" + env("CRUCIBLE_SPLIT") + ",\"trunk\":" + env("CRUCIBLE_NEMO_TRUNK") +
                     ",\"distinct\":" + std::to_string(args.distinct) + ",\"load_s\":" + std::to_string(load_s) +
                     ",\"hot_layers\":" + std::to_string(g_network->HotLayers()) +
                     ",\"devices\":[";
  double used = 0;
  for (size_t d = 0; d < after.size(); ++d) {
    const double gib = (double(before[d].free) - double(after[d].free)) / double(1u << 30);
    used += gib;
    char size[32];
    std::snprintf(size, sizeof(size), "%.2f", gib);
    meta += (d ? ",{" : "{") + std::string("\"name\":") + Quote(after[d].name) + ",\"arch\":" + Quote(after[d].arch) +
            ",\"integrated\":" + (after[d].integrated ? "true" : "false") + ",\"used_gib\":" + size + "}";
    std::printf("device %zu %s %s: %s GiB\n", d, after[d].name.c_str(), after[d].arch.c_str(), size);
  }
  out << meta << "]}}" << std::endl;
  if (one.is_open()) {
    Need(g_runtime && g_runtime->options().nlanes == 2, "--one needs nlanes=2");
    one << meta << "]}}" << std::endl;
  }
  std::printf("loaded in %.1f s, CRUCIBLE_SPLIT=%s\n", load_s, env("CRUCIBLE_SPLIT").c_str());
  std::fflush(stdout);
  // All 28 groups take 44 GiB. A loader that ignores the reduction would give a valid but expensive run.
  Need(!args.distinct || args.distinct > 14 || used < 40, "the loader ignored --distinct");

  Runner runner(*engine, *session);
  RouteTail routes(args.routes);
  const auto run = [&](const Case& c, std::ofstream& to, const char* note) {
    const auto t = Clock::now();
    if (g_runtime && args.decode) g_network->SetSplitDecode(nemochonk::ParseDraftPolicy(c.draft), c.order);
    const auto epoch = [] {
      return std::to_string(std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
    };
    const auto from = epoch();
    const auto fields = runner.Run(c);
    to << "{\"case\":" << Quote(c.name) << ",\"input\":\"" << c.Digest() << "\",\"at\":[" << from << "," << epoch() << "]"
       << fields << routes.Json() << "}" << std::endl;
    std::printf("%-20s %6.2f s%s\n", c.name.c_str(), Since(t), note);
    std::fflush(stdout);
  };
  // The runtime reads nlanes again at each prompt launch. Its slots and copy engines stay those of two lanes.
  const auto run_as_one = [&](Case c) {
    int& nlanes = const_cast<split::Options&>(g_runtime->options()).nlanes;
    for (auto& s : c.streams) s.r.tenant.fill(1);
    nlanes = 1;
    run(c, one, " as one");
    nlanes = 2;
  };
  for (const auto& c : cases) {
    const bool twice = one.is_open() && (c.name.starts_with("lane-") || c.name.starts_with("time-"));
    if (twice && !c.lanes_first) run_as_one(c);
    run(c, out, "");
    if (twice && c.lanes_first) run_as_one(c);
  }
  if (args.fault || args.fault_hot || args.fault_lane) {
    const auto line = Fault(runner, *session, text, args.fault_hot, args.fault_lane);
    out << line << std::endl;
    std::printf("fault: %s\n", line.c_str());
  }
  {
    const FatalScope record(FatalMode::kRecord);  // destructors must not throw
    session.reset();
    engine.reset();
  }
  out << "{\"end\":true}" << std::endl;
  if (one.is_open()) one << "{\"end\":true}" << std::endl;
  Need(bool(out), "short write to " + args.out);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    return Main(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
