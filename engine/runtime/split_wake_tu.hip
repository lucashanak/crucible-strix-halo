// Standalone translation unit of SplitWake (split_wake.h) and its kernel. Flash-Next only.
#define MODULAR_BUILD 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include <hip/hip_runtime.h>

#include "../gfx1151/common.h"
#include "split_wake.h"

namespace crucible {
namespace {

constexpr int kWakeThreads = 64, kWakeLineWords = 32;  // each thread reads another line of 128 bytes

struct WakeArgs {
  const std::uint32_t* read;  // the experts' memory
  const std::uint32_t *flag, *stop, *abort;  // pinned
  std::uint32_t serial, turn;
  std::uint64_t ticks;
};

__global__ void __launch_bounds__(kWakeThreads) SplitWakeKernel(WakeArgs a) {
  const std::uint64_t start = wall_clock64();
  constexpr std::uint32_t kWords = SplitWake::kReadBytes / 4;
  const auto load = [](const std::uint32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  };
  for (std::uint32_t at = threadIdx.x * kWakeLineWords;; at = (at + kWakeThreads * kWakeLineWords) % kWords) {
    (void)*static_cast<const volatile std::uint32_t*>(a.read + at);
    if (WakeEnds({load(a.flag), a.serial, load(a.stop), a.turn, load(a.abort), wall_clock64() - start, a.ticks})) return;
    __builtin_amdgcn_s_sleep(8);
  }
}

}  // namespace

SplitWake::SplitWake(split::Runtime& runtime, const void* read)
    : runtime_(runtime), read_(static_cast<const std::uint32_t*>(read)), stop_(sizeof(std::uint32_t)) {}

SplitWake::~SplitWake() {
  Stop();
  runtime_.Drain();
}

void SplitWake::Start(const split::Gate& next) {
  ++turn_;
  const WakeArgs args{read_, next.flag, reinterpret_cast<const std::uint32_t*>(stop_.Data()), next.abort, next.serial, turn_,
                      next.ticks / runtime_.options().timeout_ms * kWakeMs};
  runtime_.OnExperts([&] {
    SplitWakeKernel<<<1, kWakeThreads>>>(args);
    HIP_OK(hipGetLastError());
  });
}

void SplitWake::Stop() noexcept {
  __atomic_store_n(reinterpret_cast<std::uint32_t*>(stop_.Data()), turn_, __ATOMIC_RELEASE);
}

}  // namespace crucible
