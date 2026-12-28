// CPU test of the host part of engine/split/split.hip against a fake HIP that really executes the queues. Every stream
// is a queue; a random scheduler picks which stream runs next, and copies run in two halves. So a missing event, a wrong
// device or a waiter without a producer gives wrong rows, a refusal or a timeout in some seed.
#define SPLIT_FAKE_HIP 1
#include "../../engine/split/split.hip"
#include "../../engine/runtime/decode_lanes.h"
#include "../../engine/runtime/split_wake.h"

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

void TestOpen() {
  unsetenv("CRUCIBLE_SPLIT");
  CHECK(!Runtime::Open() && !Open("0") && !Open(""));
  Fails(FatalKind::kSwitch, [] { Open("yes"); });
  Fails(FatalKind::kSwitch, [] { Open("1,trace=/no/such/dir/x"); });
  for (const std::vector<bool>& order : {std::vector<bool>{true, false}, {false}, {true}, {false, false}}) {
    world.integrated = order;
    const std::string why = Fails(FatalKind::kSwitch, [] { Open("1"); }).what();
    CHECK(why.find("HIP_VISIBLE_DEVICES") != why.npos);
    const auto loop = Open("loopback");  // any single device
    CHECK(loop && loop->Loopback() && loop->Experts() == 0);
  }
  world.integrated = {false, false, true};
  world.has_kernels = {true, true, true};
  CHECK(Open("1")->Experts() == 2);
  world.has_kernels = {true, true, false};
  CHECK(std::string(Fails(FatalKind::kSwitch, [] { Open("1"); }).what()).find("GPU_ARCH") != std::string::npos);
  world.integrated = {false, true};
  world.has_kernels = {true, true};
}

void TestMemory() {
  {
    DeviceMemory zero(1, 100, true);  // the memset returns early, the constructor waits
    for (int i = 0; i < 100; ++i) CHECK(zero.Data()[i] == 0);
    CHECK(world.current == 0 && zero.Device() == 1 && zero.Bytes() == 100);
    DeviceMemory moved = std::move(zero);
    CHECK(moved.Data() && !zero.Data() && zero.Device() == -1);
    moved = DeviceMemory(0, 8);
    CHECK(world.blocks.size() == 1);
    const int in[2] = {3, 4};
    int out[2] = {};
    Upload(0, moved.Data(), in, 8);
    Fetch(0, out, moved.Data(), 8);
    CHECK(out[0] == 3 && out[1] == 4 && *moved.As<int>(4) == 4);
    CHECK(!DeviceMemory(0, 0).Data() && !HostMemory(0).Data());
    world.fail_malloc = true;
    Fails(FatalKind::kDevice, [] { DeviceMemory(1, 8); });
    world.fail_malloc = false;
    CHECK(world.current == 0);
  }
  CHECK(world.blocks.empty());
  CHECK(FreeBytes(0) == 24000 && FreeBytes(1) > 0 && FreeBytes(1) < std::uint64_t{1} << 50);
  try {
    const DeviceScope outer(1);
    const DeviceScope inner(0);
    CHECK(world.current == 0);
    throw 1;
  } catch (int) {
  }
  CHECK(world.current == 0);
  PerDeviceInt value;
  int calls = 0;
  const auto compute = [&] { return ++calls, world.current + 10; };
  CHECK(value.Get(compute) == 10 && value.Get(compute) == 10);
  const DeviceScope scope(1);
  CHECK(value.Get(compute) == 11 && value.Get(compute) == 11 && calls == 2);
}

// The use of a model: `lanes` independent chains of `layers` hops. A layer: dense work writes the source, the hop, expert
// work, dense work that reads the rows. The host never waits before the end.
constexpr int kWords = 24;
int Dense(int h, int l, int i) { return static_cast<int>(h * 3u + l * 7u + i); }
int Expert(int x, int id, int l) { return static_cast<int>(x * 5u - id + l); }
int Merge(int h, int y) { return static_cast<int>(h ^ (y * 9u)); }

enum class Kind { kSmall, kBulk, kOwnKernels };

void Chain(const char* value, Kind kind, int lanes, int layers, std::uint32_t seed) {
  world.rng.seed(seed);
  const int before = world.timeouts;
  const auto runtime = Open(value);
  const int device = runtime->Experts();
  Channel channel(*runtime, {"chain", kWords * 8 + 16, kWords * 4, lanes, kind == Kind::kBulk});
  struct Lane {
    DeviceMemory h{0, kWords * 4, true}, x{0, kWords * 4}, id{0, kWords * 4}, y{0, kWords * 4};
  };
  std::vector<Lane> lane(lanes);
  DeviceMemory ex(device, kWords * 4), eid(device, kWords * 4, true), ey(device, kWords * 4);
  std::vector<std::vector<int>> want(lanes, std::vector<int>(kWords, 0));
  constexpr std::uint32_t kIds = kWords * 4 + 16;
  for (int l = 0; l < layers; ++l) {
    std::vector<Hop> hop(lanes);
    for (int n = 0; n < lanes; ++n) {
      int *h = lane[n].h.As<int>(), *x = lane[n].x.As<int>(), *id = lane[n].id.As<int>();
      int *px = ex.As<int>(), *pid = eid.As<int>(), *py = ey.As<int>();
      Enqueue(nullptr, [=] {
        for (int i = 0; i < kWords; ++i) x[i] = Dense(h[i], l, i), id[i] = (i * 11 + l + n) % 64;
      });
      const Hop now = hop[n] = channel.Begin();
      const std::initializer_list<Part> out = {{x, 0, kWords * 4}, {id, kIds, kWords * 4}};
      const std::initializer_list<Part> in = {{px, 0, kWords * 4}, {pid, kIds, kWords * 4}};
      if (kind == Kind::kBulk) channel.SendBulk(now, Way::kOut, out), channel.ReceiveBulk(now, Way::kOut, in);
      else channel.Send(now, Way::kOut, out), channel.Receive(now, Way::kOut, in);
      const auto work = [=] {
        for (int i = 0; i < kWords; ++i) py[i] = Expert(px[i], pid[i], l);
      };
      if (kind == Kind::kOwnKernels) {  // the expert kernel writes the pinned rows, the card's kernel reads them
        const Signal signal = channel.Publish(now, Way::kBack, 1);
        int* host = reinterpret_cast<int*>(channel.Host(now, Way::kBack));
        runtime->OnExperts([&] {
          Enqueue(nullptr, [=] {
            work();
            std::memcpy(host, py, kWords * 4);
            *signal.flag = signal.serial;
          });
        });
      } else {
        runtime->OnExperts([&] { Enqueue(nullptr, work); });
        if (kind == Kind::kBulk) {
          channel.SendBulk(now, Way::kBack, {{py, 0, kWords * 4}});
          channel.ReceiveBulk(now, Way::kBack, {{lane[n].y.Data(), 0, kWords * 4}});
        } else {
          channel.Send(now, Way::kBack, {{py, 0, kWords * 4}});
        }
      }
    }
    for (int n = 0; n < lanes; ++n) {
      int *h = lane[n].h.As<int>(), *y = lane[n].y.As<int>();
      if (kind == Kind::kBulk) channel.Join(hop[n]);
      else if (kind == Kind::kSmall) channel.Receive(hop[n], Way::kBack, {{y, 0, kWords * 4}});
      else {
        const Gate gate = channel.Await(hop[n], Way::kBack);
        const int* host = reinterpret_cast<const int*>(channel.Host(hop[n], Way::kBack));
        const auto start = std::make_shared<std::uint64_t>(0);
        world.Resolve(nullptr)->queue.push_back({[=] {
                                                   if (*start == 0) *start = world.clock;
                                                   if (*gate.abort) return Step::kDone;
                                                   if (!Reached(*gate.flag, gate.serial)) return Step::kWaits;
                                                   if (gate.stamp) *gate.stamp = {*start, world.clock += 7};
                                                   std::memcpy(y, host, kWords * 4);
                                                   return Step::kDone;
                                                 },
                                                 gate.abort});
      }
      Enqueue(nullptr, [=] {
        for (int i = 0; i < kWords; ++i) h[i] = Merge(h[i], y[i]);
      });
      channel.End(hop[n]);
      for (int i = 0; i < kWords; ++i)
        want[n][i] = Merge(want[n][i], Expert(Dense(want[n][i], l, i), (i * 11 + l + n) % 64, l));
    }
    CHECK(world.current == 0);
  }
  hipStreamSynchronize(nullptr);  // the engine's own wait; after Join and End it covers every hop
  runtime->Check();
  for (int n = 0; n < lanes; ++n) CHECK(std::memcmp(lane[n].h.Data(), want[n].data(), kWords * 4) == 0);
  CHECK(world.timeouts == before);
}

// A decode pass of Flash-Next with two lanes (runtime/decode_lanes.h): the card computes lane B's dense half while the
// experts of lane A run. Both lanes share the card's scratch and the experts' side, as in the engine. `lost`: the hop of
// a lane (2 * layer + lane) whose rows never leave the card. Returns the sum of both lanes' rows, or -1 after a loss.
struct LaneSteps {
  Runtime& runtime;
  Channel& channel;
  int device, lost;
  bool spoil;  // the lanes share the rows that must be a lane's own
  int *h[2], *post[2], *x, *ex, *ey;
  Hop hops[2];
  std::string log;
  void Front(int lane, int layer) {
    int *row = h[lane], *gate = post[spoil ? 0 : lane], *scratch = x;
    log += "AB"[lane];
    Enqueue(nullptr, [=] {
      for (int i = 0; i < kWords; ++i) scratch[i] = Dense(row[i], layer, i), gate[i] = scratch[i] % 5 + lane;
    });
    const Hop hop = hops[lane] = channel.Begin({unsigned(lane) + 1, 1});
    int* wire = reinterpret_cast<int*>(channel.Host(hop, Way::kOut));
    const Signal signal = channel.Publish(hop, Way::kOut, 4 - lane);
    if (2 * layer + lane != lost)
      Enqueue(nullptr, [=] {
        std::memcpy(wire, scratch, kWords * 4);
        *signal.flag = signal.serial;
      });
    channel.Receive(hop, Way::kOut, {{ex, 0, kWords * 4}});
    int *in = ex, *out = ey;
    runtime.OnExperts([&] {
      Enqueue(nullptr, [=] {
        for (int i = 0; i < kWords; ++i) out[i] = Expert(in[i], lane, layer);
      });
    });
    channel.Send(hop, Way::kBack, {{ey, 0, kWords * 4}});
  }
  void Inject(int lane) {
    log += "ab"[lane];
    channel.Receive(hops[lane], Way::kBack, {{x + kWords, 0, kWords * 4}});
    int *row = h[lane], *gate = post[spoil ? 0 : lane], *y = x + kWords;
    Enqueue(nullptr, [=] {
      for (int i = 0; i < kWords; ++i) row[i] = Merge(row[i], y[i] * gate[i]);
    });
    channel.End(hops[lane]);
  }
};

bool DecodeLanesRun(const char* value, int layers, std::uint32_t seed, int lost, bool spoil = false) {
  world.rng.seed(seed);
  const int before = world.timeouts;
  const auto runtime = Open(value);
  Channel channel(*runtime, {"lanes", kWords * 4, kWords * 4, 2});
  DeviceMemory h(0, 2 * kWords * 4, true), post(0, 2 * kWords * 4, true), x(0, 2 * kWords * 4, true);
  DeviceMemory ex(runtime->Experts(), kWords * 4, true), ey(runtime->Experts(), kWords * 4, true);
  LaneSteps steps{*runtime, channel, runtime->Experts(), lost, spoil, {h.As<int>(), h.As<int>(kWords * 4)},
                  {post.As<int>(), post.As<int>(kWords * 4)}, x.As<int>(), ex.As<int>(), ey.As<int>(), {}, {}};
  crucible::DecodeLaneOrder order(steps);
  std::vector<int> want(2 * kWords, 0);
  for (int l = 0; l < layers; ++l) {
    if (l == 1) order.Flush();  // the PLE
    order.Layer(l);
    for (int i = 0; i < 2 * kWords; ++i) {
      const int d = Dense(want[i], l, i % kWords);
      want[i] = Merge(want[i], Expert(d, i / kWords, l) * (d % 5 + i / kWords));
    }
  }
  order.Flush();
  hipStreamSynchronize(nullptr);
  for (const FakeStream* s : world.All()) CHECK(s->queue.empty() || lost >= 0);  // nothing waits for ever
  if (lost >= 0) {
    CHECK(runtime->Lost());
    Fails(FatalKind::kDevice, [&] { runtime->Check(); });
    for (const FakeStream* s : world.All()) CHECK(s->queue.empty());
    return false;
  }
  runtime->Check();
  CHECK(world.timeouts == before);
  std::string expected = "ABab";
  for (int l = 1; l < layers; ++l) expected += l == 1 ? "AB" : "aAbB";
  if (layers > 1) expected += "ab";
  CHECK(steps.log == expected);
  return std::memcmp(h.Data(), want.data(), want.size() * 4) == 0;
}

void TestDecodeLanes() {
  for (const char* value : {"1", "loopback"})
    for (std::uint32_t seed = 0; seed < 40; ++seed) CHECK(DecodeLanesRun(value, 6, seed, -1));
  int wrong = 0;
  for (std::uint32_t seed = 0; seed < 20; ++seed) wrong += !DecodeLanesRun("1", 6, seed, -1, true);
  CHECK(wrong == 20);  // lanes that share the inject gates give other rows
  // A lost hop in either lane, in the first, a middle and the last layer: an error, and no wait without an end.
  for (const int lost : {0, 1, 4, 5, 10, 11})
    for (std::uint32_t seed = 0; seed < 5; ++seed) CHECK(!DecodeLanesRun("1", 6, seed, lost));
  // One slot is not enough, and the ledger says so before anything runs.
  const auto runtime = Open("1");
  Channel one(*runtime, {"one", 4, 4, 1});
  const Hop hop = one.Begin();
  try {
    one.Begin();
    CHECK(false);
  } catch (const std::logic_error&) {
  }
  for (const Way way : {Way::kOut, Way::kBack}) one.Send(hop, way, {}), one.Receive(hop, way, {});
  one.End(hop);
  runtime->Drain();
  // An exception while both hops are open.
  const auto broken = Open("1");
  try {
    AbortGuard guard(*broken, "a lane threw");
    Channel channel(*broken, {"two", 4, 4, 2});
    const Hop a = channel.Begin(), b = channel.Begin();
    channel.Send(a, Way::kOut, {}), channel.Send(b, Way::kOut, {});
    channel.Receive(a, Way::kOut, {});
    throw 1;
  } catch (int) {
  }
  CHECK(broken->Lost());
  Fails(FatalKind::kDevice, [&] { broken->Check(); });
}

// wake=1: a launch on the experts' stream between two passes, with the end that split_wake.h gives it. It ends at the next
// pass's first hop, on Stop, on an abort or after its time, and the hops behind it are the same.
void TestWake() {
  using crucible::WakeEnds;
  static_assert(!WakeEnds({4, 5, 0, 1, 0, 9, 10}));
  static_assert(WakeEnds({5, 5, 0, 1, 0, 9, 10}) && WakeEnds({6, 5, 0, 1, 0, 9, 10}));  // the hop
  static_assert(WakeEnds({4, 5, 1, 1, 0, 9, 10}) && WakeEnds({4, 5, 0, 1, 1, 9, 10}));  // Stop, abort
  static_assert(WakeEnds({4, 5, 0, 1, 0, 10, 10}));                                     // time
  static_assert(!WakeEnds({0xffffffffu, 0, 0xffffffffu, 0, 0, 0, 1}) && WakeEnds({0, 0xffffffffu, 0, 1, 0, 0, 1}));
  enum class By { kHop, kStop, kAbort, kTime };
  for (const By by : {By::kHop, By::kStop, By::kAbort, By::kTime})
    for (std::uint32_t seed = 0; seed < 20; ++seed) {
      world.rng.seed(seed);
      const int before = world.timeouts;
      const auto runtime = Open("1");
      Channel channel(*runtime, {"wake", 4, 4, 2});
      DeviceMemory out(0, 4, true), in(runtime->Experts(), 4, true);
      const auto pass = [&] {
        const Hop hop = channel.Begin();
        channel.Send(hop, Way::kOut, {{out.Data(), 0, 4}});
        channel.Receive(hop, Way::kOut, {{in.Data(), 0, 4}});
        channel.Send(hop, Way::kBack, {{in.Data(), 0, 4}});
        channel.Receive(hop, Way::kBack, {{out.Data(), 0, 4}});
        channel.End(hop);
      };
      pass();
      const Gate next = channel.Ahead();
      CHECK(next.serial == 2 && !next.stamp && next.ticks == 10000 * 2000);  // clock of the experts' device
      const std::uint32_t stopped = by == By::kStop ? 1 : 0;
      const std::uint64_t ticks = by == By::kTime ? 50 : 1u << 30;
      const auto start = std::make_shared<std::uint64_t>(0);
      const auto ended = std::make_shared<bool>(false);
      runtime->OnExperts([&] {
        world.Resolve(nullptr)->queue.push_back({[=] {
                                                   if (*start == 0) *start = world.clock;
                                                   world.clock += 5;
                                                   if (!WakeEnds({*next.flag, next.serial, stopped, 1, *next.abort,
                                                                  world.clock - *start, ticks}))
                                                     return Step::kProgress;
                                                   *ended = true;
                                                   return Step::kDone;
                                                 },
                                                 next.abort});
      });
      if (by == By::kAbort) runtime->Abort("a test");
      else if (by != By::kTime) pass();
      runtime->Drain();
      CHECK(*ended && world.timeouts == before);
      if (by == By::kAbort) Fails(FatalKind::kDevice, [&] { runtime->Check(); });
      else runtime->Check();
    }
}

// The chain of a decode pass with hot experts: the card computes the hot routes beside the experts' device, which adds
// all of them in route order. The orders of the two devices are random, so a merge before its rows shows as a wrong sum.
// lost: a layer whose hot outputs never leave the card.
void HotChain(const char* value, int layers, std::uint32_t seed, int lost) {
  world.rng.seed(seed);
  const int before = world.timeouts;
  const auto runtime = Open(value);
  Channel decode(*runtime, {"nano_decode", kWords * 8, kWords * 4}), outputs(*runtime, {"nano_hot", kWords * 4, 0, 1, false, true});
  const int device = runtime->Experts();
  DeviceMemory h(0, kWords * 4, true), id(0, kWords * 4, true), y(0, kWords * 4, true), out(0, kWords * 4);
  DeviceMemory ex(device, kWords * 4, true), eid(device, kWords * 4, true), eout(device, kWords * 4), sum(device, kWords * 4, true);
  std::vector<int> want(kWords, 0);
  const auto hot = [](int route) { return route % 3 == 1; };
  const auto expert = [](int x, int route) { return static_cast<int>(x * 5u + route * 77u); };
  const auto mix = [](int s, int v) { return static_cast<int>(s * 31u + v); };  // the order of the additions matters
  for (int l = 0; l < layers; ++l) {
    int *ph = h.As<int>(), *pid = id.As<int>(), *py = y.As<int>(), *po = out.As<int>();
    int *px = ex.As<int>(), *pe = eid.As<int>(), *pu = eout.As<int>(), *ps = sum.As<int>();
    Enqueue(nullptr, [=] {
      for (int i = 0; i < kWords; ++i) pid[i] = (i * 5 + l) % 60;
    });
    const Hop hop = decode.Begin();
    decode.Send(hop, Way::kOut, {{ph, 0, kWords * 4}, {pid, kWords * 4, kWords * 4}});
    decode.Receive(hop, Way::kOut, {{px, 0, kWords * 4}, {pe, kWords * 4, kWords * 4}});
    runtime->OnExperts([&] {
      Enqueue(nullptr, [=] {
        for (int i = 0; i < kWords; ++i) pu[i] = hot(pe[i]) ? 0 : expert(px[i], pe[i]);
      });
    });
    const Hop side = outputs.Begin();
    int* const host = reinterpret_cast<int*>(outputs.Host(side, Way::kOut));
    const Signal signal = outputs.Publish(side, Way::kOut, 1);
    Enqueue(nullptr, [=] {
      for (int i = 0; i < kWords; ++i) po[i] = hot(pid[i]) ? expert(ph[i], pid[i]) : 0;
    });
    Enqueue(nullptr, [=] {
      for (int i = 0; i < kWords; ++i) if (hot(pid[i])) host[i] = po[i];
      if (l != lost) *signal.flag = signal.serial;
    });
    const Gate gate = outputs.Await(side, Way::kOut);
    runtime->OnExperts([&] {
      const auto start = std::make_shared<std::uint64_t>(0);
      world.Resolve(nullptr)->queue.push_back({[=] {
                                                 if (*start == 0) *start = world.clock;
                                                 if (*gate.abort) return Step::kDone;
                                                 if (!Reached(*gate.flag, gate.serial)) {
                                                   if (world.clock - *start <= gate.ticks) return Step::kWaits;
                                                   *gate.abort = 1, ++world.timeouts;
                                                   return Step::kDone;
                                                 }
                                                 if (gate.stamp) *gate.stamp = {*start, world.clock += 7};
                                                 for (int i = 0; i < kWords; ++i) if (hot(pe[i])) pu[i] = host[i];
                                                 return Step::kDone;
                                               },
                                               gate.abort});
      Enqueue(nullptr, [=] {
        for (int i = 0, s = 0; i < kWords; ++i) ps[i] = s = mix(s, pu[i]);
      });
    });
    outputs.End(side);
    decode.Send(hop, Way::kBack, {{ps, 0, kWords * 4}});
    decode.Receive(hop, Way::kBack, {{py, 0, kWords * 4}});
    Enqueue(nullptr, [=] {
      for (int i = 0; i < kWords; ++i) ph[i] = Merge(ph[i], py[i]);
    });
    decode.End(hop);
    std::vector<int> sums(kWords);
    for (int i = 0, s = 0; i < kWords; ++i) sums[i] = s = mix(s, expert(want[i], (i * 5 + l) % 60));
    for (int i = 0; i < kWords; ++i) want[i] = Merge(want[i], sums[i]);
  }
  hipStreamSynchronize(nullptr);
  if (lost < 0) {
    runtime->Check();
    CHECK(std::memcmp(h.Data(), want.data(), kWords * 4) == 0 && world.timeouts == before);
    return;
  }
  CHECK(runtime->Lost());
  CHECK(std::string(Fails(FatalKind::kDevice, [&] { runtime->Check(); }).what()).find("lost each other") != std::string::npos);
  CHECK(world.timeouts == before + 1);  // the first wait only: every later one ends at the abort word
  for (const FakeStream* s : world.All()) CHECK(s->queue.empty());
}

void TestHot() {
  for (const char* value : {"1", "loopback", "1,serial", "loopback,serial"})
    for (std::uint32_t seed = 0; seed < 25; ++seed) HotChain(value, seed == 0 ? 28 : 6, seed, -1);
  for (const int layer : {0, 3, 5})
    for (std::uint32_t seed = 0; seed < 5; ++seed) HotChain("1", 6, seed, layer);
  {
    const auto runtime = Open("1");
    Refuses([&] { Channel(*runtime, {"both", 64, 64, 1, false, true}); });
    Refuses([&] { Channel(*runtime, {"bulk", 64, 0, 1, true, true}); });
    Channel one(*runtime, {"one", 64, 0, 1, false, true});
    const Hop h = one.Begin();
    one.Send(h, Way::kOut, {});
    one.Receive(h, Way::kOut, {});
    Refuses([&] { one.Send(h, Way::kBack, {}); });
    one.End(h);
    runtime->Drain();
    runtime->Check();
  }
  CHECK(world.blocks.empty());
}

void TestChains() {
  for (const char* value : {"1", "loopback", "1,serial", "loopback,serial"})
    for (const Kind kind : {Kind::kSmall, Kind::kBulk, Kind::kOwnKernels})
      for (const int lanes : {1, 2, 4})
        for (std::uint32_t seed = 0; seed < 25; ++seed) Chain(value, kind, lanes, seed == 0 ? 48 : 6, seed);
  CHECK(world.blocks.empty() && world.streams.empty() && world.events.empty());
}

// queues=own: only the two bulk streams, both with the highest priority, and the same rows. Without the key the calls are
// the old ones.
// Without a new key the hops give the commands that they gave before the decode lanes. The numbers come from this test
// over split.hip of commit 7254713.
void TestCommands() {
  const auto digest = [](const char* value, Kind kind, int lanes) {
    world.commands.clear();
    Chain(value, kind, lanes, 4, 1);
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (const unsigned char c : world.commands) h = (h ^ c) * 0x100000001b3ull;
    return h;
  };
  const std::uint64_t got[] = {digest("1", Kind::kSmall, 1), digest("1", Kind::kBulk, 3), digest("loopback", Kind::kSmall, 1),
                               digest("1,serial", Kind::kOwnKernels, 1), digest("1", Kind::kOwnKernels, 1)};
  const std::uint64_t want[] = {0x51ef774367e9ba26ull, 0xc7e9b423b2d9944eull, 0x8974e54d4675a01cull, 0x45747470e4791866ull, 0x45747470e4791866ull};
  for (int i = 0; i < 5; ++i) {
    if (got[i] != want[i]) std::fprintf(stderr, "commands %d: 0x%016llxull\n", i, static_cast<unsigned long long>(got[i]));
    CHECK(got[i] == want[i] || std::getenv("PRINT_DIGEST"));
  }
}

void TestOwnQueues() {
  const auto made = [](const char* value, bool bulk) {
    world.made.clear();
    const auto runtime = Open(value);
    Channel channel(*runtime, {"queues", 64, 64, 2, bulk});
    CHECK(static_cast<int>(world.streams.size()) == (bulk ? 2 : 0));
    return world.made;
  };
  for (const char* mode : {"1", "loopback"}) {
    const std::string own = std::string(mode) + ",queues=own";
    CHECK((made(mode, true) == std::vector<int>{kPlain, kPlain}) && made(mode, false).empty());
    CHECK((made(own.c_str(), true) == std::vector<int>{-1, -1}) && made(own.c_str(), false).empty());
    for (std::uint32_t seed = 0; seed < 25; ++seed) Chain(own.c_str(), Kind::kBulk, 3, 6, seed);
  }
  CHECK(world.streams.empty() && world.blocks.empty());
  for (const int greatest : {0, 1}) {  // no priority above that of the dense stream
    world.greatest = greatest;
    const std::string why = Fails(FatalKind::kSwitch, [] { Open("1,queues=own"); }).what();
    CHECK(why.find("above normal") != why.npos && Open("1"));  // without the key nobody asks
  }
  world.greatest = -1;
  world.clamps = true;
  {
    const auto runtime = Open("1,queues=own");
    Fails(FatalKind::kSwitch, [&] { Channel(*runtime, {"clamped", 64, 64, 1, true}); });
  }
  world.clamps = false;
  CHECK(world.streams.empty() && world.blocks.empty());
  for (const char* value : {"1", "true"}) {
    setenv("DEBUG_HIP_IGNORE_STREAM_PRIORITY", value, 1);
    const std::string why = Fails(FatalKind::kSwitch, [] { Open("1,queues=own"); }).what();
    CHECK(why.find("DEBUG_HIP_IGNORE_STREAM_PRIORITY") != why.npos && Open("1"));
  }
  for (const char* value : {"", "0"}) {
    setenv("DEBUG_HIP_IGNORE_STREAM_PRIORITY", value, 1);
    CHECK(Open("1,queues=own"));
  }
  unsetenv("DEBUG_HIP_IGNORE_STREAM_PRIORITY");
  CHECK(world.current == 0);
}

// Launches as the engine queues them: the dense stream copies the launch's rows first, then the hops copy both ways.
// Without copies=own `out` and `back` get one engine in every other launch; with it never, also when the dense stream
// holds an engine before the claim.
void TestOwnCopies() {
  constexpr std::uint32_t kBig = Channel::kClaimBytes;
  const auto shared = [](const char* value) {
    world.engine.clear();
    world.engine_turn = 0;
    const auto runtime = Open(value);
    Channel channel(*runtime, {"copies", kBig, kBig, 2, true});
    DeviceMemory rows(0, kBig), x(0, kBig), y(0, kBig), ex(runtime->Experts(), kBig);
    HostMemory host(kBig);
    std::string seen;
    for (int launch = 0; launch < 8; ++launch) {
      const auto upload = [&] {
        CHECK(hipMemcpyAsync(rows.Data(), host.Data(), kBig, hipMemcpyHostToDevice, nullptr) == hipSuccess);
      };
      if (launch % 3 == 0) upload();  // a plan upload before the claim
      channel.Claim();
      upload();
      const Hop hop = channel.Begin();
      bool refused = false;
      try {
        channel.Claim();  // nothing without the key
      } catch (const std::logic_error&) {
        refused = true;
      }
      CHECK(refused == (std::string(value) != "1"));
      channel.SendBulk(hop, Way::kOut, {{x.Data(), 0, kBig}});
      channel.ReceiveBulk(hop, Way::kOut, {{ex.Data(), 0, kBig}});
      channel.SendBulk(hop, Way::kBack, {{ex.Data(), 0, kBig}});
      channel.ReceiveBulk(hop, Way::kBack, {{y.Data(), 0, kBig}});
      channel.Join(hop);
      channel.End(hop);
      std::vector<int> of;
      for (const auto& [stream, engine] : world.engine)
        if (stream != world.Resolve(nullptr)) of.push_back(engine);
      CHECK(of.size() == 2);
      seen += of[0] == of[1] ? 'S' : 'F';
      hipDeviceSynchronize();
      runtime->Check();
    }
    return seen;
  };
  CHECK(shared("1") == "FSFSFSFS");
  CHECK(shared("1,copies=own") == "FFFFFFFF" && shared("1,queues=own,copies=own") == "FFFFFFFF");
}

// `serial`: both devices are idle after every call, and before a kernel of the model that Publish or Await prepares.
void TestSerial() {
  const auto runtime = Open("1,serial");
  Channel channel(*runtime, {"serial", 64, 64, 1, true});
  DeviceMemory a(0, 64), b(1, 64);
  const auto idle = [] {
    for (const FakeStream* s : world.All()) CHECK(s->queue.empty());
  };
  const auto busy = [&] {
    Enqueue(nullptr, [] {});
    runtime->OnExperts([] { Enqueue(nullptr, [] {}); });
  };
  Hop h = channel.Begin();
  busy(), channel.SendBulk(h, Way::kOut, {{a.Data(), 0, 64}}), idle();
  busy(), channel.ReceiveBulk(h, Way::kOut, {{b.Data(), 0, 64}}), idle();
  busy(), channel.SendBulk(h, Way::kBack, {{b.Data(), 0, 64}}), idle();
  busy(), channel.ReceiveBulk(h, Way::kBack, {{a.Data(), 0, 64}}), idle();
  busy(), channel.Join(h), idle();
  channel.End(h);
  h = channel.Begin();
  busy(), channel.Send(h, Way::kOut, {}), idle();
  busy(), channel.Receive(h, Way::kOut, {}), idle();
  busy();
  const Signal signal = channel.Publish(h, Way::kBack, 1);
  idle();
  runtime->OnExperts([&] { Enqueue(nullptr, [=] { *signal.flag = signal.serial; }); });
  busy(), channel.Await(h, Way::kBack), idle();
  channel.End(h);
  runtime->Check();
}

void TestRefusals() {
  const auto runtime = Open("1");
  Channel small(*runtime, {"small", 64, 32}), bulk(*runtime, {"bulk", 64, 32, 2, true});
  DeviceMemory a(0, 64), b(1, 64);
  const Hop h = small.Begin();
  Refuses([&] { small.Begin(); });
  Refuses([&] { small.Receive(h, Way::kOut, {}); });  // no producer yet
  Refuses([&] { small.Await(h, Way::kOut); });
  Refuses([&] { small.Send(h, Way::kOut, {{a.Data(), 2, 4}}); });
  Refuses([&] { small.Send(h, Way::kOut, {{a.Data(), 0, 6}}); });
  Refuses([&] { small.Send(h, Way::kOut, {{a.Data(), 60, 8}}); });
  Refuses([&] { small.Send(h, Way::kOut, {{a.Data(), 0xfffffffcu, 8}}); });
  Refuses([&] { small.Send(h, Way::kOut, {{nullptr, 0, 4}}); });
  Refuses([&] { small.Send(h, Way::kOut, {{}, {}, {}, {}, {}}); });
  Refuses([&] { small.SendBulk(h, Way::kOut, {}); });
  Refuses([&] { small.Join(h); });
  Refuses([&] { small.Publish(h, Way::kOut, 0); });
  Refuses([&] { small.Send(Hop{}, Way::kOut, {}); });
  small.Send(h, Way::kOut, {{a.Data(), 0, 64}, {nullptr, 0, 0}});  // the refused calls changed nothing
  small.Receive(h, Way::kOut, {{b.Data(), 0, 64}});
  small.Send(h, Way::kBack, {});
  Refuses([&] { small.Receive(h, Way::kBack, {{a.Data(), 0, 36}}); });  // the way back is smaller
  small.Receive(h, Way::kBack, {});
  small.End(h);
  const Hop g = bulk.Begin();
  bulk.SendBulk(g, Way::kOut, {{a.Data(), 0, 64}});
  bulk.ReceiveBulk(g, Way::kOut, {{b.Data(), 0, 64}});
  bulk.SendBulk(g, Way::kBack, {{b.Data(), 0, 32}});
  Refuses([&] { bulk.Join(g); });
  bulk.ReceiveBulk(g, Way::kBack, {{a.Data(), 0, 32}});
  Refuses([&] { bulk.End(g); });
  bulk.Join(g);
  Refuses([&] { bulk.Join(g); });
  bulk.End(g);
  // One allocation per flag, one counter per slot on the sending device.
  std::set<const void*> flags, counters;
  for (int i = 0; i < 2; ++i) {
    const Hop f = bulk.Begin();
    const Signal out = bulk.Publish(f, Way::kOut, 3);
    CHECK(out.units == 3 && out.serial == f.serial && world.blocks.count(reinterpret_cast<std::uint8_t*>(out.flag)));
    CHECK(world.Owner(out.counter, 4) == 0);
    const Gate in = bulk.Await(f, Way::kOut);
    CHECK(in.flag == out.flag && in.serial == f.serial && in.ticks == 10000 * 2000);  // clock of the receiver
    const Signal back = bulk.Publish(f, Way::kBack, 1);
    CHECK(world.Owner(back.counter, 4) == 1);
    flags.insert({out.flag, back.flag});
    counters.insert({out.counter, back.counter});
    CHECK(bulk.Await(f, Way::kBack).ticks == 10000 * 1000);
    bulk.End(f);
  }
  CHECK(flags.size() == 4 && counters.size() == 4);
  runtime->Drain();
  runtime->Check();
}

void TestLoss() {
  // The producer never runs: the receive times out and copies nothing, Check drains and throws.
  auto runtime = Open("1");
  {
    Channel channel(*runtime, {"lost", 64, 64});
    DeviceMemory b(1, 64, true), a(0, 64, true);
    const Hop h = channel.Begin();
    std::memset(channel.Host(h, Way::kOut), 1, 64);
    channel.Publish(h, Way::kOut, 1);
    channel.Receive(h, Way::kOut, {{b.Data(), 0, 64}});
    channel.Send(h, Way::kBack, {{b.Data(), 0, 64}});
    channel.Receive(h, Way::kBack, {{a.Data(), 0, 64}});
    channel.End(h);
    CHECK(!runtime->Lost());
    hipStreamSynchronize(nullptr);
    CHECK(runtime->Lost());
    const std::string why = Fails(FatalKind::kDevice, [&] { runtime->Check(); }).what();
    CHECK(why.find("10000 ms") != why.npos && b.Data()[0] == 0);
    for (const FakeStream* s : world.All()) CHECK(s->queue.empty());
    Fails(FatalKind::kDevice, [&] { runtime->Check(); });  // the abort is final
  }
  runtime = Open("1");
  runtime->Check();  // a new runtime is healthy
  std::uint32_t *first = runtime->ErrorWord("spin"), *second = runtime->ErrorWord("select");
  CHECK(first != second && *first == 0);
  *second = 5;
  CHECK(runtime->Lost());
  CHECK(std::string(Fails(FatalKind::kDevice, [&] { runtime->Check(); }).what()).find("select (code 5)") != std::string::npos);

  // An exception inside a hop.
  runtime = Open("1");
  try {
    AbortGuard guard(*runtime, "a pass threw");
    throw 1;
  } catch (int) {
  }
  CHECK(std::string(Fails(FatalKind::kDevice, [&] { runtime->Check(); }).what()).find("a pass threw") != std::string::npos);
  runtime = Open("1");
  { AbortGuard(*runtime, "no").Done(); }
  runtime->Check();
  {  // a channel dies with a hop whose producer never came; the runtime goes before the channel
    auto channel = std::make_unique<Channel>(*runtime, ChannelShape{"orphan", 64, 64});
    const Hop h = channel->Begin();
    channel->Publish(h, Way::kOut, 1);
    channel->Receive(h, Way::kOut, {});
    runtime.reset();
    const int before = world.timeouts;
    channel.reset();
    CHECK(world.timeouts == before);  // aborted at once, no timeout
  }
  CHECK(world.blocks.empty());
}

// A hop launch that HIP rejects throws at its call, with the HIP error, and frees the other device without a timeout.
void TestRejectedLaunch() {
  for (const bool bulk : {false, true})
    for (int n = 1; n <= 4; ++n) {  // out: send, receive; back: send, receive
      auto runtime = Open("1");
      {
        Channel channel(*runtime, {"rejected", 64, 64, 1, bulk});
        DeviceMemory a(0, 64, true), b(1, 64, true);
        const int before = world.timeouts;
        world.reject = n;
        const std::string why = Fails(FatalKind::kDevice, [&] {
          AbortGuard guard(*runtime, "a rejected launch");
          const Hop h = channel.Begin();
          for (const Way way : {Way::kOut, Way::kBack}) {
            void* const from = way == Way::kOut ? a.Data() : b.Data();
            void* const to = way == Way::kOut ? b.Data() : a.Data();
            if (bulk) channel.SendBulk(h, way, {{from, 0, 64}}), channel.ReceiveBulk(h, way, {{to, 0, 64}});
            else channel.Send(h, way, {{from, 0, 64}}), channel.Receive(h, way, {{to, 0, 64}});
          }
          guard.Done();
        }).what();
        CHECK(why.find("fake error") != why.npos && why.find("hipGetLastError") != why.npos);
        CHECK(world.reject == 0 && runtime->Lost());
        runtime->Drain();
        CHECK(world.timeouts == before);
        const std::string later = Fails(FatalKind::kDevice, [&] { runtime->Check(); }).what();
        CHECK(later.find("a rejected launch") != later.npos);
      }
    }
  CHECK(world.blocks.empty());
}

void TestTrace(Kind kind) {  // kOwnKernels: a model kernel that waits itself (Await) is in the trace too
  char path[] = "/tmp/split_trace_XXXXXX";
  const int file = mkstemp(path);
  CHECK(file >= 0);
  close(file);
  Chain((std::string("1,trace=") + path).c_str(), kind, 2, 5, 3);
  std::ifstream in(path);
  std::string line;
  CHECK(std::getline(in, line) && line == "# channel way slot serial wait_us start_us units [lane users]");
  double last_start[2] = {};
  int lines = 0, back = 0;
  while (std::getline(in, line)) {
    std::istringstream words(line);
    std::string name, way;
    int slot = -1, serial = 0;
    double us = 0, begin = 0;
    unsigned units = 9;
    CHECK(words >> name >> way >> slot >> serial >> us >> begin >> units);
    CHECK(units == 0 && !(words >> name));  // no Publish(kOut) in these chains
    CHECK(begin >= last_start[way == "back"]);  // the receives of one device run in this order
    last_start[way == "back"] = begin;
    CHECK(name == "chain" && (way == "out" || way == "back") && slot == (serial - 1) % 2 && us >= (way == "out" ? 3.5 : 7));
    back += way == "back";
    ++lines;
  }
  CHECK(lines == 20 && back == 10);
  // More receives than the ring holds, without a host wait.
  {
    const auto runtime = Open((std::string("1,trace=") + path).c_str());
    Channel channel(*runtime, {"many", 4, 4});
    for (int i = 0; i < 33000; ++i) {
      const Hop h = channel.Begin();
      for (const Way way : {Way::kOut, Way::kBack}) channel.Send(h, way, {}), channel.Receive(h, way, {});
      channel.End(h);
    }
    runtime->Drain();
    runtime->Check();
  }
  std::ifstream again(path);
  std::string last;
  while (std::getline(again, line)) last = line;
  CHECK(last == "# 464 receives not recorded: the ring was full");
  unlink(path);
}

// The units of Publish(kOut) stand in the lines of both ways of that hop, and of no later hop of the slot.
void TestTraceUnits() {
  char path[] = "/tmp/split_trace_XXXXXX";
  const int file = mkstemp(path);
  CHECK(file >= 0);
  close(file);
  const std::vector<unsigned> rows{12, 0, 5, 1, 0};  // 0: a plain Send
  {
    const auto runtime = Open((std::string("1,trace=") + path).c_str());
    Channel channel(*runtime, {"units", 64, 64, 2});
    DeviceMemory y(runtime->Experts(), 64, true), h(Runtime::Card(), 64, true);
    for (const unsigned units : rows) {
      const Hop hop = channel.Begin({units == 5 ? 2u : 0u, units == 5 ? 7u : units});  // units == 0: no note
      if (units) {
        const Signal signal = channel.Publish(hop, Way::kOut, units);
        Enqueue(nullptr, [=] { *signal.flag = signal.serial; });
      } else {
        channel.Send(hop, Way::kOut, {{h.Data(), 0, 64}});
      }
      channel.Receive(hop, Way::kOut, {{y.Data(), 0, 64}});
      channel.Send(hop, Way::kBack, {{y.Data(), 0, 64}});
      channel.Receive(hop, Way::kBack, {{h.Data(), 0, 64}});
      channel.End(hop);
    }
    runtime->Drain();
    runtime->Check();
  }
  std::ifstream in(path);
  std::string line;
  std::getline(in, line);
  std::map<std::string, std::vector<unsigned>> seen;
  while (std::getline(in, line)) {
    std::istringstream words(line);
    std::string name, way, skip;
    unsigned units = 99;
    CHECK(words >> name >> way >> skip >> skip >> skip >> skip >> units);
    seen[way].push_back(units);
    unsigned lane = 99, users = 99;
    if (words >> lane >> users) CHECK(units && lane == (units == 5 ? 2 : 0) && users == (units == 5 ? 7 : units));
    else CHECK(units == 0);
  }
  CHECK(seen["out"] == rows && seen["back"] == rows);
  unlink(path);
}

int main() {
  TestOpen();
  TestMemory();
  TestChains();
  TestCommands();
  TestDecodeLanes();
  TestWake();
  TestOwnQueues();
  TestOwnCopies();
  TestHot();
  TestSerial();
  TestRefusals();
  TestLoss();
  TestRejectedLaunch();
  for (const Kind kind : {Kind::kSmall, Kind::kOwnKernels}) TestTrace(kind);
  TestTraceUnits();
  CHECK(world.blocks.empty() && world.streams.empty() && world.events.empty());
  std::puts("split fake HIP: ok");
}
