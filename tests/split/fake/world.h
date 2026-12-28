// The fake HIP of the CPU tests of the split: see split_fake_hip_test.cc. Include it after engine/split/split.hip with
// SPLIT_FAKE_HIP set. Its streams are queues, and a random scheduler picks which one runs next.
#pragma once
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <utility>
#include <unistd.h>

using namespace crucible;
using namespace crucible::split;

#define CHECK(x) \
  do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::_Exit(1); } } while (0)

// ---- Fake HIP.

enum class Step { kDone, kProgress, kBlocked, kWaits };  // kWaits: a receive whose flag is not there
struct Op {
  std::function<Step()> run;
  std::uint32_t* abort = nullptr;  // of a receive
};
struct FakeStream {
  int device;
  std::deque<Op> queue;
  int priority = 0;
};
struct FakeEvent {
  int device;
  std::shared_ptr<bool> done;
};
struct Block {
  std::size_t bytes;
  int device;  // -1: pinned host memory
};

struct World {
  std::vector<bool> integrated{false, true};
  std::vector<bool> has_kernels{true, true};
  int current = 0;
  std::map<std::uint8_t*, Block> blocks;
  std::vector<std::unique_ptr<FakeStream>> defaults;
  std::set<FakeStream*> streams;
  std::set<FakeEvent*> events;
  std::mt19937 rng{1};
  int timeouts = 0, synchronizes = 0;
  std::uint64_t clock = 1;
  std::string commands;  // one entry a launch of a hop, in the order of the host
  template <class... A>
  void Note(const char* what, hipStream_t on, A... values) {
    commands += std::string(what) + ' ' + std::to_string(current) + (on ? " own" : " default");
    ((commands += ' ' + std::to_string(values)), ...);
    commands += '\n';
  }
  bool fail_malloc = false;
  int greatest = -1;      // highest stream priority; HIP on AMD GPUs: 1 (low) to -1 (high)
  bool clamps = false;    // every new stream gets the normal priority
  std::vector<int> made;  // priority of each new stream; kPlain: made without one
  // The two copy engines of the card as rocclr (therock-10.1, SdmaEngineAllocator) hands them out: one for each stream at
  // its first copy above 16 KiB, a free one if there is one, else in turn; hipDeviceSynchronize takes them back.
  std::map<FakeStream*, int> engine;
  unsigned engine_turn = 0;
  int reject = 0;  // n: the n-th hop launch from now is rejected
  hipError_t last_error = hipSuccess;

  bool Rejected() {
    if (reject == 0 || --reject > 0) return false;
    last_error = hipErrorOutOfMemory;
    return true;
  }

  FakeStream* Resolve(hipStream_t s) {
    if (s) {
      CHECK(streams.count(s) && s->device == current);  // a stream belongs to one device
      return s;
    }
    while (static_cast<int>(defaults.size()) <= current)
      defaults.push_back(std::make_unique<FakeStream>(FakeStream{static_cast<int>(defaults.size()), {}}));
    return defaults[current].get();
  }
  std::vector<FakeStream*> All() const {
    std::vector<FakeStream*> all(streams.begin(), streams.end());
    for (const auto& d : defaults) all.push_back(d.get());
    return all;
  }
  int Owner(const void* p, std::size_t bytes) const {
    const auto* at = static_cast<const std::uint8_t*>(p);
    auto it = blocks.upper_bound(const_cast<std::uint8_t*>(at));
    CHECK(it != blocks.begin());
    --it;
    CHECK(at + bytes <= it->first + it->second.bytes);
    return it->second.device;
  }
  // One step of a random stream. When only receives are left waiting, one of them times out.
  void Run() {
    std::vector<FakeStream*> busy;
    for (FakeStream* s : All())
      if (!s->queue.empty()) busy.push_back(s);
    CHECK(!busy.empty());
    std::shuffle(busy.begin(), busy.end(), rng);
    std::uint32_t* abort = nullptr;
    for (FakeStream* s : busy) {
      const Step step = s->queue.front().run();
      if (step == Step::kDone) s->queue.pop_front();
      if (step == Step::kDone || step == Step::kProgress) return;
      if (step == Step::kWaits) abort = s->queue.front().abort;
    }
    CHECK(abort);  // streams wait for each other without a receive: a deadlock
    ++timeouts;
    *abort = 1;
  }
  void Finish(const std::function<bool(FakeStream*)>& mine) {
    const auto open = [&] {
      for (FakeStream* s : All())
        if (mine(s) && !s->queue.empty()) return true;
      return false;
    };
    while (open()) Run();
  }
} world;

void Enqueue(hipStream_t on, std::function<void()> work) {
  world.Resolve(on)->queue.push_back({[work] {
    work();
    return Step::kDone;
  }});
}
void EnqueueCopy(hipStream_t on, void* to, const void* from, std::size_t bytes) {
  auto half = std::make_shared<int>(0);
  world.Resolve(on)->queue.push_back({[=] {
    const std::size_t cut = bytes / 8 * 4;
    if ((*half)++ == 0) {
      std::memcpy(to, from, cut);
      return Step::kProgress;
    }
    std::memcpy(static_cast<char*>(to) + cut, static_cast<const char*>(from) + cut, bytes - cut);
    return Step::kDone;
  }});
}

const char* hipGetErrorString(hipError_t) { return "fake error"; }
hipError_t hipGetLastError() { return std::exchange(world.last_error, hipSuccess); }
hipError_t hipGetDeviceCount(int* n) { return *n = static_cast<int>(world.integrated.size()), hipSuccess; }
hipError_t hipGetDevice(int* d) { return *d = world.current, hipSuccess; }
hipError_t hipSetDevice(int d) {
  if (d < 0 || d >= static_cast<int>(world.integrated.size())) return hipErrorInvalidDevice;
  return world.current = d, hipSuccess;
}
hipError_t hipDeviceGetAttribute(int* v, hipDeviceAttribute_t a, int d) {
  if (a == hipDeviceAttributeIntegrated) return *v = world.integrated.at(d), hipSuccess;
  return *v = 1000 * (d + 1), hipSuccess;  // the card ticks once per us
}
hipError_t hipDeviceGetName(char* name, int length, hipDevice_t d) {
  return std::snprintf(name, length, "%s", world.integrated.at(d) ? "small" : "big"), hipSuccess;
}
hipError_t Allocate(void** p, std::size_t bytes, int device) {
  if (world.fail_malloc) return hipErrorOutOfMemory;
  *p = std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096);
  std::memset(*p, 0xa5, bytes);
  world.blocks[static_cast<std::uint8_t*>(*p)] = {bytes, device};
  return hipSuccess;
}
hipError_t Release(void* p, int device) {
  const auto it = world.blocks.find(static_cast<std::uint8_t*>(p));
  CHECK(it != world.blocks.end() && it->second.device == device);
  world.blocks.erase(it);
  std::free(p);
  return hipSuccess;
}
hipError_t hipMalloc(void** p, std::size_t bytes) { return Allocate(p, bytes, world.current); }
hipError_t hipFree(void* p) { return Release(p, world.current); }
hipError_t hipHostMalloc(void** p, std::size_t bytes, unsigned flags) {
  CHECK(flags == (hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
  return Allocate(p, bytes, -1);
}
hipError_t hipHostFree(void* p) { return Release(p, -1); }
hipError_t hipMemset(void* p, int value, std::size_t bytes) {  // returns early, as on a card
  CHECK(world.Owner(p, bytes) == world.current);
  Enqueue(nullptr, [=] { std::memset(p, value, bytes); });
  return hipSuccess;
}
void CheckCopy(void* to, const void* from, std::size_t bytes, hipMemcpyKind kind, bool pinned) {
  const void* device = kind == hipMemcpyHostToDevice ? to : from;
  const void* host = kind == hipMemcpyHostToDevice ? from : to;
  CHECK(kind == hipMemcpyHostToDevice || kind == hipMemcpyDeviceToHost);
  CHECK(world.Owner(device, bytes) == world.current);
  if (pinned) CHECK(world.Owner(host, bytes) == -1);
}
hipError_t hipMemcpy(void* to, const void* from, std::size_t bytes, hipMemcpyKind kind) {
  CheckCopy(to, from, bytes, kind, false);
  hipStreamSynchronize(nullptr);
  return std::memcpy(to, from, bytes), hipSuccess;
}
hipError_t hipMemcpyAsync(void* to, const void* from, std::size_t bytes, hipMemcpyKind kind, hipStream_t on) {
  CheckCopy(to, from, bytes, kind, true);
  FakeStream* const mine = world.Resolve(on);
  if (world.current == 0 && bytes > 16 * 1024 && !world.engine.count(mine)) {
    bool used[2] = {};
    for (const auto& [stream, engine] : world.engine) used[engine] = true;
    world.engine[mine] = !used[0] ? 0 : !used[1] ? 1 : static_cast<int>(world.engine_turn++ % 2);
  }
  return EnqueueCopy(on, to, from, bytes), hipSuccess;
}
hipError_t hipMemGetInfo(std::size_t* free, std::size_t* total) {
  return *free = world.current == 0 ? 24000 : std::size_t{1} << 50, *total = *free, hipSuccess;
}
constexpr int kPlain = 99;
hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned flags) {
  CHECK(flags == hipStreamNonBlocking);  // any other stream takes turns with the default stream
  world.streams.insert(*s = new FakeStream{world.current, {}});
  world.made.push_back(kPlain);
  return hipSuccess;
}
hipError_t hipStreamCreateWithPriority(hipStream_t* s, unsigned flags, int priority) {
  CHECK(world.current == 0);
  hipStreamCreateWithFlags(s, flags);
  world.made.back() = (*s)->priority = world.clamps ? 0 : priority;
  return hipSuccess;
}
hipError_t hipStreamGetPriority(hipStream_t s, int* priority) { return *priority = s->priority, hipSuccess; }
hipError_t hipDeviceGetStreamPriorityRange(int* least, int* greatest) {
  CHECK(world.current == 0);
  return *least = 1, *greatest = world.greatest, hipSuccess;
}
hipError_t hipStreamDestroy(hipStream_t s) {
  CHECK(world.Resolve(s)->queue.empty());
  world.streams.erase(s);
  delete s;
  return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t s) {
  ++world.synchronizes;
  FakeStream* mine = world.Resolve(s);
  return world.Finish([=](FakeStream* x) { return x == mine; }), hipSuccess;
}
hipError_t hipDeviceSynchronize() {
  const int device = world.current;
  if (device == 0) world.engine.clear();
  return world.Finish([=](FakeStream* x) { return x->device == device; }), hipSuccess;
}
hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned) {
  world.events.insert(*e = new FakeEvent{world.current, nullptr});
  return hipSuccess;
}
hipError_t hipEventDestroy(hipEvent_t e) { return world.events.erase(e), delete e, hipSuccess; }
hipError_t hipEventRecord(hipEvent_t e, hipStream_t s) {
  CHECK(e->device == world.current);
  auto done = e->done = std::make_shared<bool>(false);
  return Enqueue(s, [=] { *done = true; }), hipSuccess;
}
hipError_t hipStreamWaitEvent(hipStream_t s, hipEvent_t e, unsigned) {
  CHECK(e->device == world.current && e->done);
  auto done = e->done;  // a later record of the event does not move this wait
  world.Resolve(s)->queue.push_back({[=] { return *done ? Step::kDone : Step::kBlocked; }});
  return hipSuccess;
}

namespace crucible::split {
void LaunchSend(hipStream_t on, const CopyParts& parts, Signal signal) {
  CHECK(world.Owner(signal.flag, 4) == -1 && world.Owner(signal.counter, 4) == world.current);
  for (int p = 0; p < parts.n; ++p) {
    CHECK(world.Owner(parts.part[p].from, parts.part[p].words * 4) == world.current);
    CHECK(world.Owner(parts.part[p].to, parts.part[p].words * 4) == -1);
    EnqueueCopy(on, parts.part[p].to, parts.part[p].from, parts.part[p].words * 4);
  }
  if (world.Rejected() || !world.has_kernels.at(world.current)) return;
  world.Note("send", on, parts.n, parts.n ? parts.part[0].words : 0, signal.serial, signal.units);
  Enqueue(on, [=] {
    CHECK(*signal.counter == 0);
    *signal.flag = signal.serial;
  });
}
void LaunchReceive(hipStream_t on, const CopyParts& parts, const Gate& gate) {
  CHECK(world.Owner(gate.flag, 4) == -1 && world.Owner(gate.abort, 4) == -1);
  if (world.Rejected()) return;
  world.Note("receive", on, parts.n, parts.n ? parts.part[0].words : 0, gate.serial, gate.ticks, gate.stamp != nullptr);
  auto start = std::make_shared<std::uint64_t>(0);
  world.Resolve(on)->queue.push_back({[=] {
                                        if (*start == 0) *start = world.clock;
                                        const bool aborted = *gate.abort != 0;
                                        if (!aborted && !Reached(*gate.flag, gate.serial)) return Step::kWaits;
                                        if (gate.stamp) *gate.stamp = {*start, world.clock += 7};
                                        if (!aborted)
                                          for (int p = 0; p < parts.n; ++p)
                                            std::memcpy(parts.part[p].to, parts.part[p].from, parts.part[p].words * 4);
                                        return Step::kDone;
                                      },
                                      gate.abort});
  for (int p = 0; p < parts.n; ++p) {
    CHECK(world.Owner(parts.part[p].to, parts.part[p].words * 4) == world.current);
    CHECK(world.Owner(parts.part[p].from, parts.part[p].words * 4) == -1);
  }
}
}  // namespace crucible::split

// ---- Tests.

std::unique_ptr<Runtime> Open(const char* value) {
  setenv("CRUCIBLE_SPLIT", value, 1);
  return Runtime::Open();
}
template <class F>
FatalError Fails(FatalKind kind, F&& f) {
  const FatalScope scope(FatalMode::kThrow);
  try {
    f();
  } catch (const FatalError& e) {
    CHECK(e.Kind() == kind);
    return e;
  }
  CHECK(!"no FatalError");
  std::abort();
}
template <class F>
void Refuses(F&& f) {
  try {
    f();
  } catch (const std::logic_error&) {
    return;
  }
  CHECK(!"no logic_error");
}
