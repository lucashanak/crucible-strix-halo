// wake=1: keeps the integrated GPU busy with one small launch while the card drafts, so its clocks do not fall between
// two decode passes. The launch reads a little of the experts' own memory. It ends when the first rows of the next pass
// arrive, on Stop, on an abort, or after kWakeMs, whichever comes first, so nothing waits for it longer than that.
#pragma once
#include <cstdint>

#include "../split/plan.h"
#include "../split/signal_types.h"
#include "../split/split.h"

namespace crucible {

inline constexpr std::uint32_t kWakeMs = 4;

// What the launch looks at in each round, as values: the end of it is host code and a CPU test covers it.
struct WakeView {
  std::uint32_t flag, serial;  // the flag of the next pass's first hop, and the serial that it gets
  std::uint32_t stop, turn;    // Stop writes the turn of the last launch
  std::uint32_t abort;
  std::uint64_t spent, ticks;
};
#ifdef __HIPCC__
__host__ __device__
#endif
constexpr bool WakeEnds(const WakeView& v) {
  return v.abort != 0 || static_cast<std::int32_t>(v.flag - v.serial) >= 0 ||
         static_cast<std::int32_t>(v.stop - v.turn) >= 0 || v.spent >= v.ticks;
}

class SplitWake {
 public:
  // `read`: at least kReadBytes of the experts' device that no other launch frees.
  static constexpr std::uint32_t kReadBytes = 1u << 20;
  SplitWake(split::Runtime&, const void* read);
  ~SplitWake();  // stops and waits
  SplitWake(const SplitWake&) = delete;
  SplitWake& operator=(const SplitWake&) = delete;
  // On the default stream of the experts' device. `next`: Channel::Ahead of the decode channel.
  void Start(const split::Gate& next);
  void Stop() noexcept;  // host only, also when nothing runs

 private:
  split::Runtime& runtime_;
  const std::uint32_t* read_;
  split::HostMemory stop_;
  std::uint32_t turn_ = 0;
};

}  // namespace crucible
