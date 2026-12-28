// Device side of Signal and Gate, for kernels that publish or wait themselves.
//
// Producer: write the rows to pinned memory, __threadfence_system() in EVERY wave, __syncthreads(), then one thread calls
// Arrive() once per unit (usually a block). Compute in VRAM or registers and only store: a card kernel must never read
// pinned rows back, each load is a USB4 round trip.
// Consumer: one lane of a block calls Wait(), then __syncthreads(), then EVERY wave calls __threadfence_system()
// before its first read of the rows: the waves of a block may run on two CUs, and the polling load refreshed the L0 of
// only one. When Wait() returns false (timeout or abort) the kernel must not use the rows.
#pragma once
#include <hip/hip_runtime.h>

#include "plan.h"
#include "signal_types.h"

namespace crucible::split {

// The last unit resets the counter and publishes. Launches that share a counter must not overlap.
__device__ __forceinline__ void Signal::Arrive() const {
  __threadfence_system();
  const unsigned done = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
  if (done + 1 != units) return;
  *counter = 0;
  __threadfence_system();
  __hip_atomic_store(flag, serial, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ bool Gate::Wait() const {
  const std::uint64_t begin = wall_clock64();
  const bool arrived = Poll(begin);
  if (stamp && blockIdx.x == 0) {
    stamp->start = begin;
    __threadfence_system();
    __hip_atomic_store(&stamp->stop, static_cast<std::uint64_t>(wall_clock64()), __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
  }
  return arrived;
}

__device__ __forceinline__ bool Gate::Poll(std::uint64_t start) const {
  const auto aborted = [&] { return __hip_atomic_load(abort, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != 0; };
  if (aborted()) return false;
  for (std::uint32_t polls = 1;; ++polls) {
    const std::uint32_t now = __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    if (static_cast<std::int32_t>(now - serial) >= 0) return true;  // Reached()
    if (wall_clock64() - start > ticks) {
      __hip_atomic_store(abort, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
      return false;
    }
    if (polls % 64 == 0 && aborted()) return false;
    __builtin_amdgcn_s_sleep(8);
  }
}

}  // namespace crucible::split
