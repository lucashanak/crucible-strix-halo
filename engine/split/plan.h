// Options, serial order and memory budget of the two-device split. Host only, no HIP.
#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace crucible::split {

enum class Mode { kOff, kTwoGpu, kLoopback };

struct Options {
  Mode mode = Mode::kOff;
  bool serial = false;               // drain both devices around every hop (finds ordering bugs)
  int card_layers = 0;               // local=N: MoE layers that keep their experts on the card. A model may refuse N > 0
  int chunks = 0;                    // 1..4 parts (Nano) or lanes (Flash-Next) of a prompt pass; 0: the model's default
  std::uint32_t timeout_ms = 10000;  // 100..600000
  int order = 0;                     // launch order of a decode pass, 0..4 (Nano: split_decode.h). 0: the first version
  int sched = 0;                     // prompt order of the server, 0..3 (Flash-Next): 1 gather a burst, 2 short follow-ups pass
  std::string hot;                   // list of trunk experts that the card holds as well (Nano). Empty: none
  int hot_rows = 0;                  // the narrowest decode pass that uses them, 2..16; 0: the model's default
  bool own_queues = false;           // queues=own: the card's bulk streams never share a hardware queue with the dense one
  bool own_copies = false;           // copies=own: each bulk stream takes its copy engine before the dense stream asks for one
  bool wide = false;                 // wide=1: a prompt keeps launches of all lanes beside running decoders (Flash-Next)
  int nlanes = 1;                    // prompt lanes of Nano, 1..2 (nemochonk/prompt_lanes.h). Not with chunks above 1
  bool card_states = true;           // cardstates=0: Nano saves prompt states to host memory at once and restores them from there
  int dlanes = 1;                    // decode lanes, 1..2 (Flash-Next, runtime/decode_lanes.h): 2 needs a second slot
  int dlane_users = 6;               // dlaneusers=N, 1..8: a decode pass with more users runs as one. Needs dlanes=2
  bool wake = false;                 // wake=1: a small launch keeps the experts' device awake during the drafts (Flash-Next)
  std::string dlane_test;            // dlanetest=FILE: a test turns the lanes on and off between passes (runtime/decode_lane_page.h)
  bool card_checkpoint = false;      // ckpt=1: the newest prompt checkpoint stays on the card, its host copy follows the first token (Flash-Next)
  bool join_tail = false;            // join=1: a prompt's last two launches run as two lanes of one (Flash-Next). Needs ckpt=1
  std::string draft;                 // draft policy of the model (Nano: ParseDraftPolicy). Empty: that of one device
  std::string trace;                 // file for the wait time of each receive; empty: off
};

// CRUCIBLE_SPLIT = unset | "" | "0"     -> kOff
//                = "1"[,key...]         -> kTwoGpu
//                = "loopback"[,key...]  -> kLoopback: both sides on device 0
// keys: serial | local=N | chunks=N | timeout=MS | order=N | sched=N | hot=FILE | hotrows=N | queues=own | copies=own |
//       wide=N | nlanes=N | cardstates=N | dlanes=N | dlaneusers=N | dlanetest=FILE | wake=N | ckpt=N | join=N |
//       draft=POLICY | trace=PATH
//       (trace must be last; its PATH may hold commas, the FILE of hot may not; hotrows needs hot;
//       dlaneusers and dlanetest need dlanes=2; nlanes=2 needs chunks=1;
//       join=1 needs ckpt=1)
// Anything else throws std::invalid_argument with the accepted forms.
Options ParseOptions(const char* text);

// Serials only grow and wrap at 2^32.
constexpr bool Reached(std::uint32_t flag, std::uint32_t serial) {
  return static_cast<std::int32_t>(flag - serial) >= 0;
}

enum class Way : int { kOut = 0, kBack = 1 };  // kOut: card -> experts, kBack: experts -> card

inline constexpr int kMaxSlots = 8;

// Host-side order check of one channel. Each hop passes Begin, Sent(kOut), Received(kOut), Sent(kBack),
// Received(kBack), End, in this order. A one-way channel ends after Received(kOut). Hops on different slots may interleave.
class Ledger {
 public:
  explicit Ledger(int slots, bool one_way = false);  // 1..kMaxSlots
  struct Ticket {
    int slot = -1;
    std::uint32_t serial = 0;
  };
  Ticket Begin();  // std::logic_error when the next slot is still open
  Ticket Ahead() const noexcept { return {next_, serial_ + 1}; }  // what the next Begin returns
  void Sent(const Ticket&, Way);  // std::logic_error on a wrong order
  void Received(const Ticket&, Way);
  void End(const Ticket&);
  int Open() const noexcept;  // hops between Begin and End

 private:
  struct Slot {
    std::uint32_t serial = 0;
    int step = 0;  // 0: closed, 1: begun, 2..5: after each of the four calls
  };
  std::vector<Slot> slots_;
  bool one_way_;
  std::uint32_t serial_ = 0;
  int next_ = 0;
};

// One line of a memory plan. `card` selects the device.
struct Need {
  std::string_view what;
  bool card;
  std::uint64_t bytes;
};
struct Room {
  std::uint64_t card_free, experts_free, card_reserve, experts_reserve;
};
// Empty string: fits. Otherwise a table with needed, free and missing bytes per device.
std::string BudgetRefusal(std::span<const Need>, const Room&);

// ---- Definitions. Inline: the host tests and the plain host library of a model link no HIP object.

inline Options ParseOptions(const char* text) {
  const std::string_view all = text ? text : "";
  Options o;
  if (all.empty() || all == "0") return o;
  const auto refuse = [&](const std::string& why) {
    throw std::invalid_argument("CRUCIBLE_SPLIT='" + std::string(all) + "': " + why +
                                ". Accepted: 0, or 1 or loopback, then any of ,serial ,local=N (0 or more) ,chunks=N (1..4) "
                                ",timeout=MS (100..600000) ,order=N (0..4) ,sched=N (0..3) ,hot=FILE ,hotrows=N (2..16) "
                                ",queues=own ,copies=own ,wide=N (0..1) ,nlanes=N (1..2) ,cardstates=N (0..1) ,dlanes=N (1..2) ,dlaneusers=N (1..8) ,dlanetest=FILE ,wake=N (0..1) ,ckpt=N (0..1) ,join=N (0..1) ,draft=POLICY ,trace=PATH (last)");
  };
  std::string_view rest = all;
  const auto word = [&] {
    const std::size_t comma = rest.find(',');
    const std::string_view w = rest.substr(0, comma);
    rest = comma == rest.npos ? std::string_view() : rest.substr(comma + 1);
    if (comma != std::string_view::npos && rest.empty()) refuse("a comma at the end");
    return w;
  };
  const std::string_view mode = word();
  if (mode == "1") o.mode = Mode::kTwoGpu;
  else if (mode == "loopback") o.mode = Mode::kLoopback;
  else refuse("unknown mode '" + std::string(mode) + "'");
  std::vector<std::string_view> seen;
  while (!rest.empty()) {
    constexpr std::string_view kTrace = "trace=";
    if (rest.starts_with(kTrace)) {
      o.trace = rest.substr(kTrace.size());
      if (o.trace.empty()) refuse("trace needs a path");
      break;
    }
    const std::string_view item = word();
    const std::size_t equals = item.find('=');
    const std::string_view key = item.substr(0, equals);
    if (std::find(seen.begin(), seen.end(), key) != seen.end()) refuse("'" + std::string(key) + "' twice");
    seen.push_back(key);
    const auto number = [&](long low, long high) {
      const std::string_view digits = equals == item.npos ? std::string_view() : item.substr(equals + 1);
      long value = 0;
      const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), value);
      if (error != std::errc() || end != digits.data() + digits.size() || digits.empty() || value < low || value > high)
        refuse("bad number in '" + std::string(item) + "'");
      return value;
    };
    if (item == "serial") o.serial = true;
    else if (key == "local") o.card_layers = static_cast<int>(number(0, 1000));
    else if (key == "chunks") o.chunks = static_cast<int>(number(1, 4));
    else if (key == "timeout") o.timeout_ms = static_cast<std::uint32_t>(number(100, 600000));
    else if (key == "order") o.order = static_cast<int>(number(0, 4));
    else if (key == "sched") o.sched = static_cast<int>(number(0, 3));
    else if (key == "hotrows") o.hot_rows = static_cast<int>(number(2, 16));
    else if (key == "hot") {
      o.hot = equals == item.npos ? std::string_view() : item.substr(equals + 1);
      if (o.hot.empty()) refuse("hot needs a file");
    }
    else if (key == "queues") {
      if (item != "queues=own") refuse("queues takes only 'own'");
      o.own_queues = true;
    }
    else if (key == "copies") {
      if (item != "copies=own") refuse("copies takes only 'own'");
      o.own_copies = true;
    }
    else if (key == "wide") o.wide = number(0, 1) != 0;
    else if (key == "nlanes") o.nlanes = static_cast<int>(number(1, 2));
    else if (key == "cardstates") o.card_states = number(0, 1) != 0;
    else if (key == "dlanes") o.dlanes = static_cast<int>(number(1, 2));
    else if (key == "dlaneusers") o.dlane_users = static_cast<int>(number(1, 8));
    else if (key == "wake") o.wake = number(0, 1) != 0;
    else if (key == "ckpt") o.card_checkpoint = number(0, 1) != 0;
    else if (key == "join") o.join_tail = number(0, 1) != 0;
    else if (key == "dlanetest") {
      o.dlane_test = equals == item.npos ? std::string_view() : item.substr(equals + 1);
      if (o.dlane_test.empty()) refuse("dlanetest needs a file");
    }
    else if (key == "draft") {
      o.draft = equals == item.npos ? std::string_view() : item.substr(equals + 1);
      if (o.draft.empty()) refuse("draft needs a policy");
    }
    else refuse("unknown key '" + std::string(item) + "'");
  }
  if (o.hot_rows && o.hot.empty()) refuse("hotrows needs hot=FILE");
  if (o.nlanes > 1 && o.chunks > 1) refuse("nlanes=2 does not go with chunks above 1");
  if (o.dlanes < 2 && std::find(seen.begin(), seen.end(), "dlaneusers") != seen.end()) refuse("dlaneusers needs dlanes=2");
  if (o.dlanes < 2 && !o.dlane_test.empty()) refuse("dlanetest needs dlanes=2");
  if (o.join_tail && !o.card_checkpoint) refuse("join=1 needs ckpt=1");
  return o;
}

inline Ledger::Ledger(int slots, bool one_way) : one_way_(one_way) {
  if (slots < 1 || slots > kMaxSlots) throw std::invalid_argument("split: a channel needs 1.." + std::to_string(kMaxSlots) + " slots");
  slots_.resize(static_cast<std::size_t>(slots));
}

namespace plan_detail {
// Moves one slot from step `from` to `from + 1`.
template <class SlotT>
void Advance(std::vector<SlotT>& slots, const Ledger::Ticket& t, int from, const char* call) {
  const bool known = t.slot >= 0 && t.slot < static_cast<int>(slots.size());
  if (!known || slots[t.slot].step != from || slots[t.slot].serial != t.serial) {
    static constexpr const char* kState[] = {"closed", "begun", "sent out", "received out", "sent back", "received back"};
    throw std::logic_error(std::string("split: ") + call + " out of order: slot " + std::to_string(t.slot) + ", hop " +
                           std::to_string(t.serial) +
                           (known ? std::string(", the slot is at hop ") + std::to_string(slots[t.slot].serial) + ", " +
                                        kState[slots[t.slot].step]
                                  : std::string(", no such slot")));
  }
  ++slots[t.slot].step;
}
}  // namespace plan_detail

inline Ledger::Ticket Ledger::Begin() {
  Slot& slot = slots_[next_];
  if (slot.step != 0)
    throw std::logic_error("split: Begin while slot " + std::to_string(next_) + " is still open (hop " +
                           std::to_string(slot.serial) + ")");
  slot = {++serial_, 1};
  const Ticket ticket{next_, serial_};
  next_ = (next_ + 1) % static_cast<int>(slots_.size());
  return ticket;
}
inline void Ledger::Sent(const Ticket& t, Way way) {
  if (one_way_ && way == Way::kBack) throw std::logic_error("split: Send(kBack) on a one-way channel");
  plan_detail::Advance(slots_, t, way == Way::kOut ? 1 : 3, way == Way::kOut ? "Send(kOut)" : "Send(kBack)");
}
inline void Ledger::Received(const Ticket& t, Way way) {
  plan_detail::Advance(slots_, t, way == Way::kOut ? 2 : 4, way == Way::kOut ? "Receive(kOut)" : "Receive(kBack)");
}
inline void Ledger::End(const Ticket& t) {
  plan_detail::Advance(slots_, t, one_way_ ? 3 : 5, "End");
  slots_[t.slot].step = 0;
}
inline int Ledger::Open() const noexcept {
  return static_cast<int>(std::count_if(slots_.begin(), slots_.end(), [](const Slot& s) { return s.step != 0; }));
}

inline std::string BudgetRefusal(std::span<const Need> needs, const Room& room) {
  std::uint64_t card = room.card_reserve, experts = room.experts_reserve;
  for (const Need& n : needs) (n.card ? card : experts) += n.bytes;
  if (card <= room.card_free && experts <= room.experts_free) return {};
  std::string text = "The split does not fit into memory. GiB:\n";
  constexpr std::uint64_t kNone = std::numeric_limits<std::uint64_t>::max();
  const auto line = [&](std::string_view what, std::uint64_t on_card, std::uint64_t on_experts) {
    std::string row = "  " + std::string(what);
    row.resize(std::max<std::size_t>(row.size() + 1, 44), ' ');
    for (const std::uint64_t bytes : {on_card, on_experts}) {
      char cell[32];
      if (bytes == kNone) std::snprintf(cell, sizeof cell, "%10s", "-");
      else std::snprintf(cell, sizeof cell, "%10.2f", static_cast<double>(bytes) / (1ull << 30));
      row += cell;
    }
    text += row + "\n";
  };
  std::string head(44, ' ');
  text += head + "      card   experts\n";
  for (const Need& n : needs) line(n.what, n.card ? n.bytes : kNone, n.card ? kNone : n.bytes);
  line("reserve", room.card_reserve, room.experts_reserve);
  line("needed", card, experts);
  line("free", room.card_free, room.experts_free);
  line("missing", card > room.card_free ? card - room.card_free : 0,
       experts > room.experts_free ? experts - room.experts_free : 0);
  return text;
}

}  // namespace crucible::split
