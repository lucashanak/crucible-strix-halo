// Device memory of the weight loader: one bump arena per device, and the placement of a two-device split.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <utility>
#include <vector>

#include "../../gfx1151/common.h"
#include "../../gfx1151/warmup.h"
#include "../../runtime/fatal.h"
#include "static_layout.h"
#ifndef QWEN4_MODEL_TARGET
#include "../../split/split.h"
#endif

namespace crucible {

// Makes the experts' device current for one allocation, copy or load task. Qwen4 has no split and does not link it.
#ifdef QWEN4_MODEL_TARGET
struct LoadDeviceScope { explicit LoadDeviceScope(int) {} };
#else
using LoadDeviceScope = split::DeviceScope;
#endif

// Smaller arenas limit unused reservation and retry high-order allocation more
// often when the kernel falls back to small physical pages.
class Arena {
 public:
  static constexpr int kCurrentDevice = -1;
  // device: allocate there; kCurrentDevice takes the device that is current at each allocation.
  explicit Arena(size_t chunk = size_t(256) << 20, bool single = false, int device = kCurrentDevice)
      : chunk_(chunk), single_(single), device_(device) {}
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  ~Arena() { for (const auto& s : buffers_) if (s.pointer) HIP_OK_CLEANUP(hipFree(const_cast<void*>(s.pointer))); }
  std::vector<DeviceSpan> Release() noexcept { cur_ = nullptr; off_ = 0; return std::exchange(buffers_, {}); }
  uint8_t* Alloc(size_t n) {
    n = AlignWeightBytes(n);
    if (single_ && (n > chunk_ || (cur_ && n > chunk_ - off_)))
      crucible::LoadFatal("load error: static arena capacity exceeded");
    if (n > chunk_) {
      uint8_t* p = Reserve(n);
      total_ += n;
      return p;
    }
    if (!cur_ || n > chunk_ - off_) {
      cur_ = Reserve(chunk_);
      off_ = 0;
    }
    uint8_t* p = cur_ + off_;
    off_ += n;
    total_ += n;
    return p;
  }
  size_t total() const { return total_; }
  size_t reserved() const { return reserved_; }
  const std::vector<DeviceSpan>& buffers() const { return buffers_; }
  uint8_t* base() const { return cur_; }
  bool Owns(const uint8_t* p) const {
    return std::any_of(buffers_.begin(), buffers_.end(), [p](const DeviceSpan& s) {
      const auto* b = static_cast<const uint8_t*>(s.pointer);
      return p >= b && p < b + s.bytes;
    });
  }

 private:
  uint8_t* Reserve(size_t n) {
    std::optional<LoadDeviceScope> scope;
    if (device_ != kCurrentDevice) scope.emplace(device_);
    buffers_.reserve(buffers_.size() + 1);
    uint8_t* p = nullptr;
    HIP_OK(hipMalloc(&p, n));
    reserved_ += n;
    buffers_.push_back({p,n});
#ifdef CRUCIBLE_QSA_TRACE
    TraceBuffer(p,n);
#endif
    return p;
  }
  std::vector<DeviceSpan> buffers_;
  const size_t chunk_;
  const bool single_;
  const int device_;
  uint8_t* cur_ = nullptr;
  size_t off_ = 0, total_ = 0, reserved_ = 0;
};

// Two-device split: routed and shared experts and d_experts of the trunk layers 0..remote_layers-1 go to
// experts_device. Everything else, also the MTP layer with its experts, stays on device 0.
struct SplitPlacement {
  int experts_device = 0;
  int remote_layers = 0;
};

}  // namespace crucible
