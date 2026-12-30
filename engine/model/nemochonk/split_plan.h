// Host-side facts of the two-device split that the loader, the network and the backend share. No HIP: this header is
// also part of the plain host build.
#pragma once
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../split/plan.h"
#include "model.h"
#include "schema.h"

namespace crucible::split {
class Runtime;
}

namespace crucible::nemochonk {

// ---- Hot experts: trunk experts that the card holds as well (hot=FILE of CRUCIBLE_SPLIT).
//
// The experts' device keeps every expert, so which experts are hot changes the time of a pass and never its result. In a
// decode pass of HotRows() to 16 rows the experts' device skips the hot ones and the card computes them beside it.

// An id in the list of the experts' device whose output comes from the card. Like every id from kExperts on it is no
// address: the kernels write zeros for such a route. It differs from padding, for which the card computes nothing.
inline constexpr int kHotRoute = kExperts + 1;
inline constexpr int kHotRowsDefault = 4, kHotRowsMax = 16;  // 16: gpu::kFusedRows, the widest pass of the fused kernels

struct HotMask {
  std::uint32_t word[kExperts / 32]{};
  constexpr bool Has(int id) const { return unsigned(id) < unsigned(kExperts) && (word[id / 32] >> (id % 32) & 1u); }
  // What each device reads for a route. Exactly one of them computes a valid id.
  constexpr int OnExperts(int id) const { return Has(id) ? kHotRoute : unsigned(id) < unsigned(kExperts) ? id : kExperts; }
  constexpr int OnCard(int id) const { return Has(id) ? id : kExperts; }
};

// Text, one item per line; lines that start with # are comments:
//   crucible-hot-experts 1
//   routers SHA256        of the F32 router_biases of the 28 trunk layers, in order: the list belongs to one checkpoint
//   experts N             the sum of the lists
//   0: 37 52 100          28 lines, one per trunk MoE layer: ids in rising order, may be empty
// tools/nemo_hot_experts.py list writes it.
struct HotExperts {
  std::array<HotMask, kMoe> layer{};
  int count = 0;
  std::string routers;

  explicit operator bool() const { return count > 0; }
  bool Has(int group, int expert) const { return group >= 0 && group < kMoe && layer[std::size_t(group)].Has(expert); }

  // `name` is for the message only. Throws std::invalid_argument.
  static HotExperts Parse(std::string_view text, const std::string& name) {
    int line = 0;
    const auto refuse = [&](const std::string& why) {
      throw std::invalid_argument("CRUCIBLE_SPLIT hot=" + name + ", line " + std::to_string(line) + ": " + why);
    };
    const auto next = [&] {
      while (!text.empty()) {
        const std::size_t end = text.find('\n');
        std::string_view s = text.substr(0, end);
        text = end == text.npos ? std::string_view() : text.substr(end + 1);
        ++line;
        while (!s.empty() && (s.back() == ' ' || s.back() == '\r')) s.remove_suffix(1);
        if (!s.empty() && s[0] != '#') return s;
      }
      ++line;
      refuse("the file ends early");
      return std::string_view();
    };
    const auto number = [&](std::string_view s) {
      int value = -1;
      const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
      if (error != std::errc() || end != s.data() + s.size() || value < 0) refuse("bad number '" + std::string(s) + "'");
      return value;
    };
    const auto after = [&](std::string_view key) {
      const std::string_view s = next();
      if (!s.starts_with(key) || s.size() == key.size()) refuse("expected '" + std::string(key) + "...'");
      return s.substr(key.size());
    };
    HotExperts out;
    if (const auto version = after("crucible-hot-experts "); version != "1")
      refuse("version " + std::string(version) + " of the list, this build reads version 1");
    out.routers = after("routers ");
    if (out.routers.size() != 64 || out.routers.find_first_not_of("0123456789abcdef") != std::string::npos)
      refuse("routers needs a SHA-256 in lower case");
    const int promised = number(after("experts "));
    for (int g = 0; g < kMoe; ++g) {
      std::string_view s = next();
      const std::string key = std::to_string(g) + ":";
      if (!s.starts_with(key)) refuse("expected the list of layer " + std::to_string(g));
      s.remove_prefix(key.size());
      for (int last = -1; !s.empty();) {
        if (s[0] != ' ') refuse("one space goes before each expert");
        s.remove_prefix(1);
        const std::size_t end = s.find(' ');
        const int e = number(s.substr(0, end));
        s = end == s.npos ? std::string_view() : s.substr(end);
        if (e >= kExperts) refuse("expert " + std::to_string(e) + " of " + std::to_string(kExperts));
        if (e <= last) refuse("the experts are not in rising order");
        last = e;
        out.layer[std::size_t(g)].word[e / 32] |= 1u << (e % 32);
        ++out.count;
      }
    }
    while (!text.empty()) {
      const std::size_t end = text.find('\n');
      const std::string_view s = text.substr(0, end);
      text = end == text.npos ? std::string_view() : text.substr(end + 1);
      ++line;
      if (!s.empty() && s[0] != '#') refuse("text after the last layer");
    }
    if (out.count != promised)
      refuse("the lists hold " + std::to_string(out.count) + " experts, not " + std::to_string(promised));
    if (!out.count) refuse("the list is empty; leave hot= out instead");
    return out;
  }
};

// How the weights are placed. A default value is the integrated path.
struct SplitLoad {
  split::Runtime* runtime = nullptr;  // outlives Weights and Network
  // Tests only (rung T3): load this many trunk expert groups and point group g at group g mod N. 0: all 28.
  int distinct_groups = 0;
  HotExperts hot;  // hot=FILE, parsed. Weights compares its `routers` with the checkpoint
  // Memory that others allocate after the weights: K/V pool, slots 1 and up, everything Network::Configure allocates,
  // the pause stash (backend) and SplitExperts::Needs. Weights adds its own arenas and what the Network constructor
  // allocates (workspace, slot 0, head screen, tiles). It refuses with one table, before it reads the first weight.
  std::vector<split::Need> later;
  std::uint64_t card_reserve = 1536ull << 20, experts_reserve = 4ull << 30;
  explicit operator bool() const { return runtime != nullptr; }
};

// Image rows that the card takes at once (split_vision.h). An image has up to 3,025, so a large one goes in three slices.
inline constexpr int kSplitOverrideRows = 1024;
inline constexpr std::uint64_t kSplitOverrideBytes = std::uint64_t(kSplitOverrideRows) * (kWidth * sizeof(float) + sizeof(int));

// Pointers valid on the experts' device. The trunk groups 0..kMoe-1 in the order of Weights::Experts:
// tables + 4 * kExperts * group is the ExpertTable of that group (W1, scales of W1, W2, scales of W2).
struct SplitTables {
  const std::uint8_t* const* tables = nullptr;
  std::array<const std::uint16_t*, kMoe> norm{};
  // Hot experts: the same table on the card, where only their entries are not null, and the lists. Null: no hot experts.
  const std::uint8_t* const* card = nullptr;
  const HotExperts* hot = nullptr;
  const std::uint8_t* const* Group(int group) const { return tables + std::size_t(4) * kExperts * group; }
  const std::uint8_t* const* CardGroup(int group) const { return card + std::size_t(4) * kExperts * group; }
};

// ---- Launch orders of a fused decode pass (order= of CRUCIBLE_SPLIT; split_decode.h explains them). Rows: 1..16.

enum class MixerKind {
  kGdp,        // GDP without an expert layer behind it
  kGdpRouted,  // GDP before an expert layer that runs on the experts' device
  kDsa,        // attention before such a layer
};
enum class InputAt {
  kFused,  // one kernel with the narrow projections (gate, `down`, logits)
  kSide,   // on the sidecar's own stream, beside the narrow projections
  kAfter,  // on the default stream: behind the routes when the layer has some, else before the logits
};
struct MixerLaunches {
  InputAt input;  // the wide input projection of the mixer
  bool early;     // the routes leave in launches of their own; the scan or the K/V pack has no routing blocks
  constexpr bool operator==(const MixerLaunches&) const = default;
};
// `hot`: this layer uses hot experts at this width. A layer whose experts run on the card launches as with order 0.
constexpr MixerLaunches PlanMixer(int order, int rows, MixerKind kind, bool hot) {
  const bool routed = kind != MixerKind::kGdp, dsa = kind == MixerKind::kDsa;
  if (order >= 3 && (routed || rows > 1)) return {InputAt::kAfter, routed};
  return {!dsa && rows == 1 ? InputAt::kFused : InputAt::kSide, dsa ? hot : routed && rows > 1 && (order >= 2 || hot)};
}
struct MixtureLaunches {
  bool w2_ahead;  // the shared W2 runs before the wait for the experts
  int up_rows;    // the rows of the launch of `up`; 0: one kernel with the shared W2 (gpu::ProjectTrunkUp)
  constexpr bool operator==(const MixtureLaunches&) const = default;
};
constexpr MixtureLaunches PlanMixture(int order, int rows) {
  if (order >= 4) return {true, std::max(rows, 4)};
  return {order >= 1 && rows > 1, rows == 1 ? 0 : rows};
}
// What the fused passes of a network launched, in expert layers. The host counts; tests and measurements read it.
struct SplitLaunches {
  std::uint64_t layers = 0;  // all layers with experts on the experts' device
  std::uint64_t first = 0;   // the routes left before the wide input projection (order 3 and 4)
  std::uint64_t hot = 0;     // of these: with hot experts
  std::uint64_t narrow = 0;  // layers of passes with 1 to 3 rows
  std::uint64_t up4 = 0;     // of these: `up` ran as the kernel of four rows (order 4)
};

// draft= of CRUCIBLE_SPLIT: DEPTHS[:LEAD[:BAR]], for example 33332211:2.5:1.2. DEPTHS has one digit for each number of
// active decoders from 1 to 8: 0..5 for one decoder (a tree), 0..3 for more. LEAD and BAR: 0.1..9. Both only choose the
// rows of a verify pass. The target still selects every token.
inline DraftPolicy ParseDraftPolicy(std::string_view text) {
  DraftPolicy p;
  if (text.empty()) return p;
  const std::string all(text);
  const auto refuse = [&] {
    throw std::invalid_argument("CRUCIBLE_SPLIT: draft=" + all + " is not DEPTHS[:LEAD[:BAR]]: eight digits (the first "
                                "0..5, the others 0..3), then numbers from 0.1 to 9");
  };
  const auto word = [&] {
    const std::size_t end = text.find(':');
    const std::string_view w = text.substr(0, end);
    text = end == text.npos ? std::string_view() : text.substr(end + 1);
    if (end != std::string_view::npos && text.empty()) refuse();
    return w;
  };
  const std::string_view depths = word();
  if (depths.size() != 8) refuse();
  for (std::size_t i = 0; i < 8; ++i) {
    if (depths[i] < '0' || depths[i] > (i ? '3' : '0' + kTreeDepth)) refuse();
    p.depth[i + 1] = depths[i] - '0';
  }
  for (float* value : {&p.lead, &p.bar}) {
    if (text.empty()) break;
    const std::string_view w = word();
    const auto [end, error] = std::from_chars(w.data(), w.data() + w.size(), *value);
    if (error != std::errc() || end != w.data() + w.size() || !(*value >= .1f && *value <= 9)) refuse();
  }
  if (!text.empty()) refuse();
  return p;
}

// The number in the tensor names of a trunk group: a MoE layer is stored under the mixer before it.
constexpr int SplitGroupLayer(int group) {
  for (std::size_t i = 1; i < kPattern.size(); ++i)
    if (kPattern[i] == 'E' && group-- == 0) return int(i) - 1;
  return -1;
}
static_assert(SplitGroupLayer(kMoe - 1) > 0 && SplitGroupLayer(kMoe) == -1);

// The trunk group and the number of a routed expert tensor ("layers.<i>.experts.<e>. ..."), or nothing.
// "shared_experts." and "mtp_layers." never match.
struct SplitExpertId {
  int group, expert;
};
inline std::optional<SplitExpertId> SplitExpertOf(std::string_view key) {
  const auto skip = [&](std::string_view text) {
    if (!key.starts_with(text)) return false;
    key.remove_prefix(text.size());
    return true;
  };
  const auto number = [&](int limit) {
    int n = 0, digits = 0;
    while (!key.empty() && key[0] >= '0' && key[0] <= '9' && n < limit) {
      n = 10 * n + (key[0] - '0');
      key.remove_prefix(1);
      ++digits;
    }
    return digits && n < limit ? n : -1;
  };
  if (!skip("layers.")) return {};
  const int layer = number(int(kPattern.size()) - 1);
  if (layer < 0 || kPattern[layer + 1] != 'E' || !skip(".experts.")) return {};
  const int expert = number(kExperts);
  if (expert < 0 || !skip(".")) return {};
  int group = 0;
  for (int i = 1; i <= layer; ++i) group += kPattern[i] == 'E';
  return SplitExpertId{group, expert};
}
inline std::optional<int> SplitExpertGroup(std::string_view key) {
  const auto id = SplitExpertOf(key);
  return id ? std::optional<int>(id->group) : std::nullopt;
}

// Which device holds which expert group. The default is the integrated path: every group on the card, once.
// In split mode the experts' device always holds every loaded group. The card holds only the groups that the last
// `local` MoE layers use, so a pass that ignores `local` is still correct, and single hot experts of the other layers.
class ExpertPlacement {
 public:
  ExpertPlacement() = default;
  ExpertPlacement(bool split, int distinct_groups, int local, const HotExperts& hot = {})
      : split_(split), distinct_(distinct_groups ? distinct_groups : kMoe), local_(local) {
    if (distinct_groups < 0 || distinct_groups > kMoe)
      throw std::invalid_argument("NemoChonk: distinct expert groups must be 0.." + std::to_string(kMoe));
    if (local < 0 || local > kMoe || (local && (!split || !distinct_groups)))
      throw std::invalid_argument(
          "NemoChonk: CRUCIBLE_SPLIT local=N keeps whole expert layers on the card and works only in the test "
          "that loads a few distinct expert groups");
    if (hot && (!split || local)) throw std::invalid_argument("NemoChonk: CRUCIBLE_SPLIT hot= does not work with local=N");
    hot_ = hot;
    // A stored expert serves every group with the same source.
    for (int g = 0; g < kMoe; ++g)
      for (int w = 0; w < kExperts / 32; ++w) hot_stored_[std::size_t(Source(g))].word[w] |= hot.layer[std::size_t(g)].word[w];
  }
  bool Split() const { return split_; }
  bool Reduced() const { return distinct_ < kMoe; }
  // The group whose tensors stand in for `group`.
  int Source(int group) const { return group % distinct_; }
  bool Loaded(int group) const { return group < distinct_; }
  // The MoE layer runs its experts on the card.
  bool RunsOnCard(int group) const { return !split_ || group >= kMoe - local_; }
  // The card holds this expert of a layer that runs on the experts' device.
  bool Hot(int group, int expert) const { return hot_.Has(group, expert); }
  const HotExperts& HotList() const { return hot_; }
  // The hot experts that are stored, each once, by the group of their tensors.
  std::vector<SplitExpertId> HotStored() const {
    std::vector<SplitExpertId> out;
    for (int g = 0; g < kMoe; ++g)
      for (int e = 0; e < kExperts; ++e)
        if (hot_stored_[std::size_t(g)].Has(e)) out.push_back({g, e});
    return out;
  }
  // Where the tensors of a loaded group go. Both can hold.
  bool OnExperts(int group) const { return split_ && Loaded(group); }
  bool OnCard(int group) const {
    if (!Loaded(group)) return false;
    for (int g = group; g < kMoe; g += distinct_)
      if (RunsOnCard(g)) return true;
    return false;
  }
  // The same for any tensor. Everything but the trunk experts and the vision tower lives on the card.
  bool OnExperts(std::string_view key) const {
    if (split_ && schema::IsVisionTensor(key)) return true;
    const auto group = split_ ? SplitExpertGroup(key) : std::nullopt;
    return group && OnExperts(*group);
  }
  bool OnCard(std::string_view key) const {
    if (!split_ && !Reduced()) return true;
    if (split_ && schema::IsVisionTensor(key)) return false;
    const auto id = SplitExpertOf(key);
    return !id || OnCard(id->group) || hot_stored_[std::size_t(id->group)].Has(id->expert);
  }
  // One table row per group that is stored on the card: rows with the same source share memory, and the in-place W2
  // reorder must run once.
  std::vector<int> CardRows() const {
    std::vector<int> rows;
    std::array<bool, kMoe> seen{};
    for (int g = 0; g < kMoe; ++g)
      if (RunsOnCard(g) && !std::exchange(seen[Source(g)], true)) rows.push_back(g);
    return rows;
  }

 private:
  bool split_ = false;
  int distinct_ = kMoe, local_ = 0;
  HotExperts hot_;
  std::array<HotMask, kMoe> hot_stored_{};
};

// Prompt states that stay on the card (Network::SaveCardState): one from the prompt and one from the end of a turn.
inline constexpr int kSplitCardStates = 2;
// The recurrent state with its anchor, then room for the K/V rows of one page. The backend compares both with the store's.
inline constexpr std::uint64_t kSplitStateBytes = 31'666'176, kSplitTailBytes = 411'904;
inline constexpr std::uint64_t kSplitCardStateBytes = kSplitStateBytes + kSplitTailBytes;

// Segments of the K/V pool that all slots of a session share. `one`: a full context. `least`: the pool that must fit, not
// below `one` and not above `room`. `cold`: extra segments for cold pages. `room`: what the card can hold.
constexpr std::uint32_t SplitPoolSegments(std::uint32_t one, std::uint32_t least, int slots, std::uint64_t cold,
                                          std::uint64_t room, std::uint32_t limit) {
  const std::uint64_t want = std::max<std::uint64_t>(std::uint64_t(one) * std::uint64_t(slots), least) + cold;
  return std::uint32_t(std::min({want, room, std::uint64_t(limit)}));
}

// The line of the server log that says what the pool holds. `cap`: tokens of a full context, `one`: its segments.
inline std::string SplitPoolText(std::uint32_t segments, std::uint32_t one, int cap, int slots, int hot) {
  std::string text = "K/V pool of " + std::to_string(segments) + " segments, room for " + std::to_string(segments / one) +
                     " full context" + (segments / one == 1 ? "" : "s") + " of " + std::to_string(cap) + " tokens (" +
                     std::to_string(one) + " segments each), " + std::to_string(slots) + " slots";
  return hot ? text + ", " + std::to_string(hot) + " hot experts on the card" : text;
}

// The keys of CRUCIBLE_SPLIT that Nano does not take.
inline std::vector<std::string> NanoKeyRefusals(const split::Options& o) {
  std::vector<std::string> out;
  const auto refuse = [&](bool bad, const char* what) {
    if (bad) out.push_back(what);
  };
  refuse(o.chunks > 2, "CRUCIBLE_SPLIT chunks above 2");
  refuse(o.own_queues, "CRUCIBLE_SPLIT queues=own (Flash-Next only)");
  refuse(o.nlanes > 1 && o.card_layers > 0, "CRUCIBLE_SPLIT nlanes=2 with local=N: no launch could run in lanes");
  refuse(o.own_copies && o.nlanes < 2, "CRUCIBLE_SPLIT copies=own without nlanes=2");
  refuse(o.wide, "CRUCIBLE_SPLIT wide=1 (Flash-Next only)");
  refuse(o.sched, "CRUCIBLE_SPLIT sched= (Flash-Next only)");
  refuse(o.dlanes > 1, "CRUCIBLE_SPLIT dlanes=2 (Flash-Next only)");
  refuse(o.card_checkpoint, "CRUCIBLE_SPLIT ckpt=1 (Flash-Next only)");
  refuse(o.join_tail, "CRUCIBLE_SPLIT join=1 (Flash-Next only)");
  refuse(o.wake, "CRUCIBLE_SPLIT wake=1 (Flash-Next only)");
  return out;
}

// One slot of a hop: ids, weights, rows. Every offset depends on the capacity only, never on the rows of a pass: a stale
// word can then never reach the id buffer as anything but an id (rule 6 of split.h).
struct SplitWire {
  int rows;  // capacity of a slot
  static constexpr std::uint32_t kIdBytes = kTop * sizeof(int), kWeightBytes = kTop * sizeof(float);
  static constexpr std::uint32_t kFp32Row = kLatent * sizeof(float), kBf16Row = kLatent * sizeof(std::uint16_t);
  constexpr std::uint32_t Ids() const { return 0; }
  constexpr std::uint32_t Weights() const { return std::uint32_t(rows) * kIdBytes; }
  constexpr std::uint32_t Rows() const { return Weights() + std::uint32_t(rows) * kWeightBytes; }
  constexpr std::uint32_t OutBytes(std::uint32_t row_bytes) const { return Rows() + std::uint32_t(rows) * row_bytes; }
};
inline constexpr int kSplitDecodeRows = 32;
// The outputs of the hot experts on their way to the experts' device: BF16, a place for each route of the widest pass, so
// a route has the same place in both lists. MixAndNormalize rounds each expert output to BF16 before it uses it, so this
// rounding loses nothing. The experts' device adds all ten outputs of a row in route order: two partial sums from two
// devices would be another order of additions.
inline constexpr std::uint32_t kHotBytes = std::uint32_t(kHotRowsMax) * kTop * kLatent * sizeof(std::uint16_t);

// How the expert part of a pass runs. Each value names the launches of the integrated path that it must reproduce.
enum class ExpertMode {
  kFused,    // DecodeGdp / DecodeMixture: ProjectExperts<6,false>, PrepareInput, ProjectExperts<5,true>, 1..16 rows
  kBatched,  // Mixture with pass_ or verifying_: gpu::Experts(..., prefill=false, batched=true), 1..32 rows
  kPrompt,   // gpu::Experts(..., prefill=true, batched=false), rows of a prompt pass that has no BF16 path
};

// The formats of a prompt hop, chosen with the conditions of Network::NativeMixture.
enum class PromptForm {
  kLongPanel,   // fast BF16 experts and m > 1,024: BF16 rows out (native_route::Launch), BF16 panel back
  kShortPanel,  // fast BF16 experts and 8 < m <= 1,024: FP32 rows out (gpu::RouteAndPrepare), BF16 panel back
  kRows,        // otherwise, at most 1,024 rows: FP32 rows out, FP32 row-major rows back (ExpertMode::kPrompt)
};
inline constexpr int kSplitShortRows = 1024;  // kernels::linear::kShortPass

// Cuts of a prompt pass. More than one part only for kLongPanel, at a multiple of 128 rows (the panel block), and only
// when every part has more than kSplitShortRows rows: a shorter part would take other kernels than the reference.
inline constexpr int kMaxPromptParts = 2;
struct PromptCuts {
  int parts = 0;
  std::array<int, kMaxPromptParts + 1> at{};  // at[0] = 0, at[parts] = m
};
constexpr PromptCuts CutPrompt(int m, PromptForm form, int chunks) {
  const int half = (m / 2 + 127) / 128 * 128;
  if (chunks >= 2 && form == PromptForm::kLongPanel && half > kSplitShortRows && m - half > kSplitShortRows)
    return {2, {0, half, m}};
  return {1, {0, m, 0}};
}

// Several prompts in one pass. Each starts at a panel, so every kernel sees its rows as in a pass of its own, and each
// has enough rows for the kernels of a long pass. A prompt of kLongRows would take another kernel for the DSA index keys.
struct PromptPack {
  static constexpr int kPanel = 128, kLongRows = 4096;
  static constexpr int kMinRows = kSplitShortRows + 1, kMaxRows = kLongRows - 1;
  // Beside decoders a pass stays below the full 16,384 rows: about 2.2 s, with a decode pass every 0.2 s.
  static constexpr int kContendedRows = 3 * kLongRows;
  static constexpr bool Fits(int rows) { return rows >= kMinRows && rows <= kMaxRows; }
  static constexpr int Panels(int rows) { return (rows + kPanel - 1) / kPanel * kPanel; }

  std::vector<int> at;    // first row of each prompt
  std::vector<int> rows;  // rows of each prompt
  int total = 0;          // rows of the pass; the padding after the last prompt is not in it

  PromptPack(std::vector<int> prompts, int capacity) : rows(std::move(prompts)) {
    int next = 0;
    for (const int n : rows) {
      if (!Fits(n)) throw std::invalid_argument("NemoChonk: a packed prompt needs 1,025 to 4,095 rows");
      at.push_back(next);
      total = next + n;
      next += Panels(n);
    }
    if (rows.empty() || total > capacity) throw std::invalid_argument("NemoChonk: the packed prompts do not fit into one pass");
  }
  // The recurrent stage reads at most `step` rows at once and must not cut a prompt: one past its last prompt.
  std::size_t ChunkEnd(std::size_t first, int step) const {
    std::size_t end = first + 1;
    while (end < rows.size() && at[end] + rows[end] - at[first] <= step) ++end;
    return end;
  }
};

}  // namespace crucible::nemochonk
