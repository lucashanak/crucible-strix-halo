// Kernel arguments with which a model kernel publishes or waits itself. The device functions are in signal.h.
#pragma once
#include <cstdint>

namespace crucible::split {

struct Signal {
  std::uint32_t* flag;  // pinned
  unsigned* counter;    // memory of the sending device, one per slot and way, zero between launches
  std::uint32_t serial;
  unsigned units;  // calls of Arrive in the launch
#ifdef __HIPCC__
  __device__ void Arrive() const;
#endif
};

// `trace`: when a receive started to wait and when it ended. Pinned; wall_clock64() of the receiving device.
struct WaitStamp {
  std::uint64_t start, stop;  // stop is written last; 0: the receive has not run yet
};

struct Gate {
  const std::uint32_t* flag;  // pinned
  std::uint32_t* abort;       // pinned, sticky
  std::uint64_t ticks;        // of wall_clock64()
  std::uint32_t serial;
  WaitStamp* stamp = nullptr;  // null without a trace; block 0 writes it
#ifdef __HIPCC__
  __device__ bool Wait() const;
  __device__ bool Poll(std::uint64_t start) const;  // Wait without the stamp
#endif
};

}  // namespace crucible::split
