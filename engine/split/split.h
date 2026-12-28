// Two-device runtime: device scopes, memory on a fixed device, and channels that carry rows between the card and the
// experts' device through pinned host memory. Host API; the kernels and all definitions are in split.hip.
//
// Rules
//  1. The card is HIP device 0 and stays the current device. Expert work runs inside DeviceScope / Runtime::OnExperts,
//     on the default stream of the experts' device.
//  2. Rows and flags cross in coherent pinned memory only. A flag in VRAM never arrives.
//  3. Enqueue the producer before the waiter. The channel checks this and throws std::logic_error.
//  4. No host wait per hop. The host waits where the engine waits today and then calls Runtime::Check() before a
//     token, a logit or a checkpoint leaves the engine.
//  5. A failed hop is final: sticky abort word, both devices drain, FatalError(kDevice).
//  6. After a timeout the expert kernels still run on stale rows, and an expert id is an address. So an id buffer is
//     zero at creation, and ids have a FIXED offset in the slot that does not depend on the row count: every word that
//     can reach the id buffer is then an id or 0.
#pragma once
#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>

#include "plan.h"
#include "signal_types.h"

namespace crucible::split {

// Makes `device` current on this thread and restores the caller's device. HIP's current device is per thread and
// starts at 0: open one at the top of every worker thread that touches the experts.
class DeviceScope {
 public:
  explicit DeviceScope(int device);
  ~DeviceScope();
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

 private:
  int previous_ = -1;
};

// hipMalloc on a fixed device, freed in that device's scope. Move-only. Throws on failure, never falls back to managed
// or host memory. The owner drains the device before it drops memory that a queued kernel uses.
class DeviceMemory {
 public:
  DeviceMemory() = default;
  DeviceMemory(int device, std::size_t bytes, bool zero = false);
  DeviceMemory(DeviceMemory&& o) noexcept { Swap(o); }
  DeviceMemory& operator=(DeviceMemory&& o) noexcept {
    DeviceMemory old(std::move(o));
    Swap(old);
    return *this;
  }
  std::uint8_t* Data() const noexcept { return data_.get(); }
  std::size_t Bytes() const noexcept { return bytes_; }
  int Device() const noexcept { return device_; }
  template <class T>
  T* As(std::size_t offset = 0) const {
    return reinterpret_cast<T*>(Data() + offset);
  }

 private:
  void Swap(DeviceMemory& o) noexcept {
    std::swap(data_, o.data_);
    std::swap(bytes_, o.bytes_);
    std::swap(device_, o.device_);
  }
  std::shared_ptr<std::uint8_t> data_;  // the deleter holds the device
  std::size_t bytes_ = 0;
  int device_ = -1;
};

// Coherent, mapped, portable pinned host memory, zeroed. The same pointer is valid on the CPU and both devices.
class HostMemory {
 public:
  HostMemory() = default;
  explicit HostMemory(std::size_t bytes);
  HostMemory(HostMemory&& o) noexcept { Swap(o); }
  HostMemory& operator=(HostMemory&& o) noexcept {
    HostMemory old(std::move(o));
    Swap(old);
    return *this;
  }
  std::uint8_t* Data() const noexcept { return data_.get(); }
  std::size_t Bytes() const noexcept { return bytes_; }

 private:
  void Swap(HostMemory& o) noexcept {
    std::swap(data_, o.data_);
    std::swap(bytes_, o.bytes_);
  }
  std::shared_ptr<std::uint8_t> data_;
  std::size_t bytes_ = 0;
};

// On the current device: memset, then hipStreamSynchronize(nullptr). hipMemset alone returns early on a card.
void ZeroAndWait(void* p, std::size_t bytes);
// Synchronous copies from and to any host memory, in the scope of `device`.
void Upload(int device, void* dst, const void* src, std::size_t bytes);
void Fetch(int device, void* dst, const void* src, std::size_t bytes);
// Card: free VRAM. Integrated: the least of hipMemGetInfo, MemAvailable and the cgroup's room.
std::uint64_t FreeBytes(int device);

// One device-local range of a hop. `at` is the offset inside the slot's pinned area. `at` and `bytes`: multiples of 4.
struct Part {
  void* device;
  std::uint32_t at;
  std::uint32_t bytes;
};
inline constexpr int kMaxParts = 4;

struct Hop {
  int slot = -1;
  std::uint32_t serial = 0;
};

// For the trace only: which part of a pass the hop carries. users == 0: the line has no such columns.
struct HopNote {
  unsigned lane = 0;   // 0: the whole pass; 1, 2: its first or second decode lane
  unsigned users = 0;  // of the whole pass
};

class Channel;

class Runtime {
 public:
  // Reads CRUCIBLE_SPLIT. Null when it is off. Otherwise checks that device 0 is discrete and a second device is
  // integrated (kTwoGpu), or takes any single device (kLoopback). A bad value or device order is a SwitchFatal.
  static std::unique_ptr<Runtime> Open();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  ~Runtime() = default;  // the state aborts, drains and frees when its last owner (runtime or channel) goes

  const Options& options() const noexcept;
  static constexpr int Card() { return 0; }
  int Experts() const noexcept;  // 0 in loopback
  bool Loopback() const noexcept;

  // Runs f with the experts' device current. Launches inside use its default stream.
  template <class F>
  decltype(auto) OnExperts(F&& f) const {
    const DeviceScope scope(Experts());
    return std::forward<F>(f)();
  }

  // Call after the engine's own host wait and before a result leaves the engine. Throws FatalError(kDevice) when a hop
  // timed out, Abort was called or an error word is set. Costs a few host loads.
  void Check() const;
  bool Lost() const noexcept;
  void Abort(const char* why) noexcept;  // sets the sticky abort word: all waiting kernels return
  void Drain() noexcept;                 // waits for every stream of both devices, also the channels' own streams

  // Registers a pinned word that a model kernel sets on its own error (for example a bounded spin that gave up).
  // Check() treats a nonzero value as lost. The word lives as long as the runtime.
  std::uint32_t* ErrorWord(const char* what);

  struct State;  // split.hip

 private:
  friend class Channel;
  explicit Runtime(std::shared_ptr<State> state) : state_(std::move(state)) {}
  std::shared_ptr<State> state_;
};

struct ChannelShape {
  const char* name;          // string literal, used in messages and the trace
  std::uint32_t out_bytes;   // pinned bytes of one slot, card -> experts
  std::uint32_t back_bytes;  // pinned bytes of one slot, experts -> card
  int slots = 1;             // hops that may be open at once, 1..kMaxSlots
  bool bulk = false;         // creates the two own card streams; the *Bulk calls and Join need it
  bool one_way = false;      // rows go card -> experts only: End comes after Receive(kOut) or Await(kOut). Small hops
};

// A set of slots with their own pinned areas, flags and counters. One channel per traffic class (decode, prompt).
// Not thread-safe: one enqueuing thread.
//
// Device of each call, set by the channel: Send(kOut) and Receive(kBack) run on the card, Receive(kOut) and Send(kBack)
// on the experts' device. "The dense stream" is the card's default stream.
//
// Slot reuse: Begin() hands out slots round robin. The Send(kOut) of a hop is enqueued after the dense work that reads
// the rows of the previous hop on that slot.
class Channel {
 public:
  Channel(Runtime&, const ChannelShape&);
  Channel(const Channel&) = delete;
  Channel& operator=(const Channel&) = delete;
  ~Channel() = default;

  Hop Begin(HopNote = {});
  void End(const Hop&);  // small hop: after Receive(kBack); bulk hop: after Join

  // Small hops (decode, up to about 256 KiB), on the default stream of the device of the call. One launch: copy with
  // shader waves, then publish; or wait, fence in every wave, then copy. A receive that timed out copies nothing.
  void Send(const Hop&, Way, std::initializer_list<Part>);
  void Receive(const Hop&, Way, std::initializer_list<Part>);

  // Large hops (prompt). hipMemcpyAsync moves the bytes, a one-wave kernel publishes or waits.
  //
  // The channel owns two card streams, `out` and `back`, both hipStreamNonBlocking: a default stream would take turns
  // with the dense stream and remove the overlap. All events are inside the channel:
  //  SendBulk(kOut)     card, stream `out`. Starts after the dense work enqueued so far. The dense stream does not wait.
  //                     The source must stay unchanged until Join of this hop.
  //  ReceiveBulk(kOut)  experts, default stream.
  //  SendBulk(kBack)    experts, default stream.
  //  ReceiveBulk(kBack) card, stream `back`. Starts at once: enqueue it directly after SendBulk(kBack). The dense stream
  //                     must not touch the destination between SendBulk(kOut) and Join.
  //  Join               the dense stream waits for the end of ReceiveBulk(kBack). Work enqueued after it may read the rows.
  // hipStreamSynchronize(nullptr) alone does not cover a hop that was not joined. After Join it does.
  // HIP takes the hardware queues of all streams of one priority from one small pool, so an own stream may share a queue
  // with the dense stream. That cannot deadlock (rule 3), but it costs the overlap; the trace shows it. With queues=own
  // both streams have the highest priority. That pool has other queues, which the dense stream never gets.
  void SendBulk(const Hop&, Way, std::initializer_list<Part>);
  void ReceiveBulk(const Hop&, Way, std::initializer_list<Part>);
  void Join(const Hop&);

  // copies=own, else nothing. HIP gives a stream one SDMA engine at its first large copy and takes it back at the next
  // hipDeviceSynchronize. The card has two. When the dense stream copies first, `out` gets the second and `back` shares one
  // in turn: every other time that of `out`. An engine works in order, so the next lane's `out` then stands behind a `back`
  // that waits for the experts, and the lanes lose their overlap. Claim gives all engines back (it waits for the card), then
  // copies kClaimBytes on `out` and on `back`. Call it with no open hop, before the dense copies of a launch.
  void Claim();
  static constexpr std::size_t kClaimBytes = 64 * 1024;  // HIP copies up to 16 KiB with a shader, which takes no engine

  // For a model kernel that writes the pinned rows and publishes itself. Counts as the Send of that way.
  // `units`: how often the kernel calls Signal::Arrive. The launch must run on the default stream of the sender.
  Signal Publish(const Hop&, Way, unsigned units);
  // For a model kernel that waits itself, on the default stream of the receiver. Counts as the Receive of that way.
  Gate Await(const Hop&, Way);

  // The wait for the rows of the hop that the next Begin returns, for a launch that only looks at the flag. It is no
  // Receive: the hop's own one still follows.
  Gate Ahead() const;

  std::uint8_t* Host(const Hop&, Way) const noexcept;  // the slot's pinned area
  const ChannelShape& Shape() const noexcept { return shape_; }

  struct State;  // split.hip

 private:
  ChannelShape shape_;
  std::shared_ptr<State> state_;
};

// Ends an open hop on an exception: the two devices no longer agree on the order, so the runtime aborts.
class AbortGuard {
 public:
  AbortGuard(Runtime& runtime, const char* why) : runtime_(&runtime), why_(why) {}
  AbortGuard(const AbortGuard&) = delete;
  AbortGuard& operator=(const AbortGuard&) = delete;
  ~AbortGuard() {
    if (runtime_) runtime_->Abort(why_);
  }
  void Done() { runtime_ = nullptr; }

 private:
  Runtime* runtime_;
  const char* why_;
};

// A value that depends on the current device (for example a co-resident grid size), computed once per device. Replaces
// a function-local static.
class PerDeviceInt {
 public:
  template <class F>
  int Get(F&& compute) {
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= kDevices) return compute();
    if (!known_[d]) {
      value_[d] = compute();
      known_[d] = true;
    }
    return value_[d];
  }

 private:
  static constexpr int kDevices = 8;
  int value_[kDevices]{};
  bool known_[kDevices]{};
};

}  // namespace crucible::split
