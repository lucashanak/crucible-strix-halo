// Definitions of split.h: the hop kernels, memory on a fixed device, the runtime and the channels.
// With SPLIT_FAKE_HIP this file is plain C++: tests/split/split_fake_hip_test.cc brings a fake HIP and the two launches.
#ifdef SPLIT_FAKE_HIP
#include <hip/hip_runtime_api.h>
#else
#include <hip/hip_runtime.h>

#include "signal.h"
#endif

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "../runtime/fatal.h"
#include "../switches.h"
#include "split.h"

namespace crucible::split {

// ---- Launches. The only functions that the fake HIP replaces. A launch returns nothing: each caller asks
// hipGetLastError, so that a rejected launch is reported here and not as a hop that did not arrive.

struct CopyPart {
  std::uint32_t* to;
  const std::uint32_t* from;
  std::uint32_t words;
};
struct CopyParts {
  CopyPart part[kMaxParts];
  int n;
};

// Copies the parts, then publishes `signal` (its `units` is ignored). Without parts: one wave that publishes.
void LaunchSend(hipStream_t on, const CopyParts& parts, Signal signal);
// Waits, then copies. Copies nothing after a timeout or an abort.
void LaunchReceive(hipStream_t on, const CopyParts& parts, const Gate& gate);

#ifndef SPLIT_FAKE_HIP
namespace {

constexpr int kHopThreads = 256;
constexpr int kWave = 32;
// At most this many blocks: each block of a receive polls the flag, and on the card a poll is a USB4 round trip.
constexpr std::uint32_t kHopBlocks = 32;

__device__ __forceinline__ void CopyWords(const CopyParts& parts) {
  const std::uint32_t stride = gridDim.x * blockDim.x;
  const std::uint32_t first = blockIdx.x * blockDim.x + threadIdx.x;
  for (int p = 0; p < parts.n; ++p) {
    const CopyPart part = parts.part[p];
    for (std::uint32_t i = first; i < part.words; i += stride) part.to[i] = part.from[i];
  }
}

__global__ __launch_bounds__(kHopThreads) void SplitSendKernel(CopyParts parts, Signal signal) {
  CopyWords(parts);
  __threadfence_system();  // in every wave: its rows are out before the block counts itself
  __syncthreads();
  if (threadIdx.x == 0) signal.Arrive();
}

__global__ __launch_bounds__(kHopThreads) void SplitReceiveKernel(CopyParts parts, Gate gate) {
  __shared__ int arrived;
  if (threadIdx.x == 0) arrived = gate.Wait() ? 1 : 0;
  __syncthreads();
  if (!arrived) return;
  __threadfence_system();  // in every wave, see signal.h
  CopyWords(parts);
}

int HopGrid(const CopyParts& parts) {
  std::uint32_t words = 1;
  for (int p = 0; p < parts.n; ++p) words = std::max(words, parts.part[p].words);
  return static_cast<int>(std::min((words - 1) / kHopThreads + 1, kHopBlocks));
}

}  // namespace

void LaunchSend(hipStream_t on, const CopyParts& parts, Signal signal) {
  const int grid = HopGrid(parts);
  signal.units = static_cast<unsigned>(grid);
  SplitSendKernel<<<grid, parts.n ? kHopThreads : kWave, 0, on>>>(parts, signal);
}
void LaunchReceive(hipStream_t on, const CopyParts& parts, const Gate& gate) {
  SplitReceiveKernel<<<HopGrid(parts), parts.n ? kHopThreads : kWave, 0, on>>>(parts, gate);
}
#endif  // SPLIT_FAKE_HIP

namespace {

// ---- HIP errors, by the rules of runtime/fatal.h.

void OkAt(hipError_t error, int line, const char* expression) {
  if (error != hipSuccess) HipFailed(hipGetErrorString(error), __FILE__, line, expression);
}
void CleanupAt(hipError_t error, int line, const char* expression) noexcept {
  if (error != hipSuccess) HipCleanupFailed(hipGetErrorString(error), __FILE__, line, expression);
}
#define SPLIT_OK(x) OkAt((x), __LINE__, #x)
#define SPLIT_CLEANUP(x) CleanupAt((x), __LINE__, #x)

// Runs f with `device` current. For destructors and Drain: reports nothing and never throws.
template <class F>
hipError_t OnDevice(int device, F&& f) noexcept {
  int before = 0;
  if (const hipError_t e = hipGetDevice(&before); e != hipSuccess) return e;
  if (before == device) return f();
  if (const hipError_t e = hipSetDevice(device); e != hipSuccess) return e;
  const hipError_t result = f();
  const hipError_t back = hipSetDevice(before);
  return result != hipSuccess ? result : back;
}

bool Integrated(int device) {
  int value = 0;
  SPLIT_OK(hipDeviceGetAttribute(&value, hipDeviceAttributeIntegrated, device));
  return value != 0;
}

std::string DeviceText(int device) {
  char name[128] = "unknown";
  if (hipDeviceGetName(name, sizeof name, device) != hipSuccess) std::strcpy(name, "unknown");
  return "device " + std::to_string(device) + " (" + name + (Integrated(device) ? ", integrated)" : ", discrete)");
}

int ClockKhz(int device) {
  int khz = 0;
  if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) != hipSuccess || khz <= 0)
    khz = 100000;  // the 100 MHz reference clock of RDNA
  return khz;
}

// ---- Free host memory, for an integrated device.

constexpr std::uint64_t kNoLimit = ~std::uint64_t{0};

std::uint64_t MemAvailable() {
  std::ifstream in("/proc/meminfo");
  for (std::string line; std::getline(in, line);) {
    std::uint64_t kib = 0;
    if (std::sscanf(line.c_str(), "MemAvailable: %" SCNu64, &kib) == 1) return kib << 10;
  }
  return kNoLimit;
}

// The least room of this process's cgroup (v2) and its parents. File cache counts as free: the kernel drops it first.
std::uint64_t CgroupRoom() {
  std::string path;
  std::ifstream self("/proc/self/cgroup");
  for (std::string line; std::getline(self, line);)
    if (line.starts_with("0::")) path = line.substr(3);
  if (path == "/") path.clear();
  std::uint64_t least = kNoLimit;
  while (true) {
    const std::string dir = "/sys/fs/cgroup" + path + "/";
    std::uint64_t max = 0, used = 0;
    // memory.max holds the word "max" without a limit: then the read fails.
    if ((std::ifstream(dir + "memory.max") >> max) && (std::ifstream(dir + "memory.current") >> used)) {
      std::ifstream stat(dir + "memory.stat");
      std::string key;
      std::uint64_t value = 0, cache = 0;
      while (stat >> key >> value)
        if (key == "active_file" || key == "inactive_file") cache += value;
      used -= std::min(used, cache);
      least = std::min(least, max - std::min(max, used));
    }
    if (path.empty()) return least;
    const std::size_t cut = path.rfind('/');
    path.resize(cut == path.npos ? 0 : cut);
  }
}

}  // namespace

// ---- Device scope and memory.

DeviceScope::DeviceScope(int device) {
  int current = 0;
  SPLIT_OK(hipGetDevice(&current));
  if (current == device) return;
  SPLIT_OK(hipSetDevice(device));
  previous_ = current;
}
DeviceScope::~DeviceScope() {
  if (previous_ >= 0) SPLIT_CLEANUP(hipSetDevice(previous_));
}

DeviceMemory::DeviceMemory(int device, std::size_t bytes, bool zero) : bytes_(bytes), device_(device) {
  if (bytes == 0) return;
  const DeviceScope scope(device);
  void* p = nullptr;
  SPLIT_OK(hipMalloc(&p, bytes));
  if (!p) throw std::bad_alloc();
  data_.reset(static_cast<std::uint8_t*>(p),
              [device](std::uint8_t* q) { SPLIT_CLEANUP(OnDevice(device, [q] { return hipFree(q); })); });
  if (zero) ZeroAndWait(p, bytes);
}

HostMemory::HostMemory(std::size_t bytes) : bytes_(bytes) {
  if (bytes == 0) return;
  void* p = nullptr;
  SPLIT_OK(hipHostMalloc(&p, bytes, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
  if (!p) throw std::bad_alloc();
  data_.reset(static_cast<std::uint8_t*>(p), [](std::uint8_t* q) { SPLIT_CLEANUP(hipHostFree(q)); });
  std::memset(p, 0, bytes);
}

void ZeroAndWait(void* p, std::size_t bytes) {
  if (bytes == 0) return;
  SPLIT_OK(hipMemset(p, 0, bytes));
  SPLIT_OK(hipStreamSynchronize(nullptr));
}
void Upload(int device, void* dst, const void* src, std::size_t bytes) {
  if (bytes == 0) return;
  const DeviceScope scope(device);
  SPLIT_OK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
}
void Fetch(int device, void* dst, const void* src, std::size_t bytes) {
  if (bytes == 0) return;
  const DeviceScope scope(device);
  SPLIT_OK(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost));
}

std::uint64_t FreeBytes(int device) {
  const DeviceScope scope(device);
  std::size_t free = 0, total = 0;
  SPLIT_OK(hipMemGetInfo(&free, &total));
  if (!Integrated(device)) return free;
  return std::min({static_cast<std::uint64_t>(free), MemAvailable(), CgroupRoom()});
}

// ---- Trace: how long each receive waited.

class Trace {
 public:
  struct Label {
    const char* channel;
    Way way;
    int slot;
    std::uint32_t serial;
    int khz;
    unsigned units;  // of the hop's Publish(kOut): the rows of a decode pass. 0: a hop without it
    HopNote note;
  };

  void Open(const std::string& path) {
    file_ = std::fopen(path.c_str(), "a");
    if (!file_) SwitchFatal("CRUCIBLE_SPLIT: cannot write the trace file " + path);
    std::fprintf(file_, "# channel way slot serial wait_us start_us units [lane users]\n");
    stamps_ = HostMemory(kEntries * sizeof(WaitStamp));
    labels_.resize(kEntries);
  }
  ~Trace() {
    if (!file_) return;
    if (dropped_) std::fprintf(file_, "# %" PRIu64 " receives not recorded: the ring was full\n", dropped_);
    std::fclose(file_);
  }
  // Null when the trace is off or the ring is full of receives that have not run.
  WaitStamp* Next(const Label& label) {
    if (!file_) return nullptr;
    if (head_ - tail_ == kEntries) Collect();
    if (head_ - tail_ == kEntries) {
      ++dropped_;
      return nullptr;
    }
    labels_[head_ % kEntries] = label;
    return Stamp(head_++);
  }
  // Writes the receives that have run, in the order of the enqueues.
  void Collect() noexcept {
    if (!file_ || head_ == tail_) return;
    for (; tail_ != head_; ++tail_) {
      WaitStamp* stamp = Stamp(tail_);
      const std::uint64_t stop = __atomic_load_n(&stamp->stop, __ATOMIC_ACQUIRE);
      if (stop == 0) break;
      const Label& l = labels_[tail_ % kEntries];
      // `start` is on the clock of the receiving device: compare it only with receives of the same way.
      std::fprintf(file_, "%s %s %d %u %.2f %.2f %u", l.channel, l.way == Way::kOut ? "out" : "back", l.slot, l.serial,
                   static_cast<double>(stop - stamp->start) * 1000.0 / l.khz,
                   static_cast<double>(stamp->start) * 1000.0 / l.khz, l.units);
      if (l.note.users) std::fprintf(file_, " %u %u", l.note.lane, l.note.users);
      std::fputc('\n', file_);
      *stamp = {};
    }
    std::fflush(file_);
  }

 private:
  static constexpr std::uint64_t kEntries = 65536;
  WaitStamp* Stamp(std::uint64_t i) const { return reinterpret_cast<WaitStamp*>(stamps_.Data()) + i % kEntries; }
  std::FILE* file_ = nullptr;
  HostMemory stamps_;
  std::vector<Label> labels_;
  std::uint64_t head_ = 0, tail_ = 0, dropped_ = 0;
};

// ---- Runtime.

struct Runtime::State {
  struct Word {
    std::string what;
    HostMemory memory;
    std::uint32_t* At() const { return reinterpret_cast<std::uint32_t*>(memory.Data()); }
  };

  Options options;
  int experts = 0;
  int khz[2] = {0, 0};  // of the card and of the experts' device
  int bulk_priority = 0;  // queues=own: the priority of the channels' own streams, above the 0 of the dense stream
  HostMemory abort{sizeof(std::uint32_t)};
  Trace trace;
  mutable std::mutex mutex;  // guards `words` and `why`; the trace belongs to the enqueuing thread
  std::deque<Word> words;
  std::string why;

  std::uint32_t* AbortWord() const { return reinterpret_cast<std::uint32_t*>(abort.Data()); }

  void Abort(const char* reason) noexcept {
    {
      const std::lock_guard lock(mutex);
      if (why.empty()) why = reason ? reason : "aborted";
    }
    __atomic_store_n(AbortWord(), 1u, __ATOMIC_RELEASE);
  }

  void Drain() noexcept {
    // hipDeviceSynchronize covers every stream of the device, also the non-blocking ones.
    for (const int device : {Card(), experts}) {
      const hipError_t error = OnDevice(device, [] { return hipDeviceSynchronize(); });
      if (error != hipSuccess) {
        std::fprintf(stderr, "split: device %d does not drain: %s\n", device, hipGetErrorString(error));
        Abort("a device failed while it drained");
      }
      if (experts == Card()) break;
    }
    trace.Collect();
  }

  // Empty: healthy.
  std::string Fault() const {
    const std::lock_guard lock(mutex);
    for (const Word& w : words)
      if (const std::uint32_t code = __atomic_load_n(w.At(), __ATOMIC_ACQUIRE))
        return w.what + " (code " + std::to_string(code) + ")";
    if (__atomic_load_n(AbortWord(), __ATOMIC_ACQUIRE) == 0) return {};
    return why.empty() ? "a hop did not arrive within " + std::to_string(options.timeout_ms) +
                             " ms (CRUCIBLE_SPLIT=...,trace=PATH shows which)"
                       : why;
  }

  ~State() {
    __atomic_store_n(AbortWord(), 1u, __ATOMIC_RELEASE);
    Drain();
  }
};

namespace {

// Fails early when the binary has no code object for a device, instead of a timeout in the first pass.
void ProbeKernels(int device) {
  const DeviceScope scope(device);
  const HostMemory flag(sizeof(std::uint32_t));
  const DeviceMemory counter(device, sizeof(unsigned), true);
  auto* word = reinterpret_cast<std::uint32_t*>(flag.Data());
  LaunchSend(nullptr, CopyParts{}, Signal{word, counter.As<unsigned>(), 1, 1});
  SPLIT_OK(hipGetLastError());
  SPLIT_OK(hipStreamSynchronize(nullptr));
  if (__atomic_load_n(word, __ATOMIC_ACQUIRE) != 1)
    SwitchFatal("CRUCIBLE_SPLIT: " + DeviceText(device) +
                " did not run a kernel of this build. Build with -DGPU_ARCH=gfx1151,gfx1100");
}

// queues=own: the highest stream priority of the card. Refuses at the start when it would not separate the queues.
int HighestStreamPriority() {
  const char* const ignored = SwitchText("DEBUG_HIP_IGNORE_STREAM_PRIORITY");
  if (ignored && *ignored && std::strcmp(ignored, "0") != 0)
    SwitchFatal("CRUCIBLE_SPLIT queues=own does not work with DEBUG_HIP_IGNORE_STREAM_PRIORITY=" + std::string(ignored) +
                ": HIP then gives all streams the queues of one pool. Unset the variable");
  int least = 0, greatest = 0;
  const DeviceScope scope(Runtime::Card());
  SPLIT_OK(hipDeviceGetStreamPriorityRange(&least, &greatest));
  if (greatest >= 0)  // a lower number is a higher priority, and 0 is the priority of the dense stream
    SwitchFatal("CRUCIBLE_SPLIT queues=own needs a stream priority above normal. " + DeviceText(Runtime::Card()) +
                " offers " + std::to_string(least) + " to " + std::to_string(greatest) + ". Leave queues=own out");
  return greatest;
}

}  // namespace

std::unique_ptr<Runtime> Runtime::Open() {
  Options options;
  try {
    options = ParseOptions(SwitchText("CRUCIBLE_SPLIT"));
  } catch (const std::invalid_argument& e) {
    SwitchFatal(e.what());
  }
  if (options.mode == Mode::kOff) return nullptr;

  int count = 0;
  SPLIT_OK(hipGetDeviceCount(&count));
  if (count < 1) SwitchFatal("CRUCIBLE_SPLIT: HIP shows no device");
  int experts = Card();
  if (options.mode == Mode::kTwoGpu) {
    experts = -1;
    for (int d = 1; d < count && experts < 0; ++d)
      if (Integrated(d)) experts = d;
    if (Integrated(Card()) || experts < 0) {
      std::string seen;
      for (int d = 0; d < count; ++d) seen += (d ? ", " : "") + DeviceText(d);
      SwitchFatal("CRUCIBLE_SPLIT=1 needs the discrete card as device 0 and an integrated GPU after it. HIP shows " + seen +
                  ". Set the order with HIP_VISIBLE_DEVICES, for example HIP_VISIBLE_DEVICES=1,0");
    }
  }

  const DeviceScope scope(Card());
  auto state = std::make_shared<State>();
  state->options = options;
  state->experts = experts;
  state->khz[0] = ClockKhz(Card());
  state->khz[1] = ClockKhz(experts);
  if (options.own_queues) state->bulk_priority = HighestStreamPriority();
  if (!options.trace.empty()) state->trace.Open(options.trace);
  ProbeKernels(Card());
  if (experts != Card()) ProbeKernels(experts);
  std::fprintf(stderr, "split: dense on %s, experts on %s%s\n", DeviceText(Card()).c_str(), DeviceText(experts).c_str(),
               options.serial ? ", serial" : "");
  return std::unique_ptr<Runtime>(new Runtime(std::move(state)));
}

const Options& Runtime::options() const noexcept { return state_->options; }
int Runtime::Experts() const noexcept { return state_->experts; }
bool Runtime::Loopback() const noexcept { return state_->options.mode == Mode::kLoopback; }

bool Runtime::Lost() const noexcept {
  if (__atomic_load_n(state_->AbortWord(), __ATOMIC_ACQUIRE) != 0) return true;
  const std::lock_guard lock(state_->mutex);
  return std::any_of(state_->words.begin(), state_->words.end(),
                     [](const State::Word& w) { return __atomic_load_n(w.At(), __ATOMIC_ACQUIRE) != 0; });
}

void Runtime::Check() const {
  state_->trace.Collect();
  if (!Lost()) return;
  const std::string fault = state_->Fault();
  state_->Abort(fault.c_str());  // an error word alone does not stop the waiting kernels
  state_->Drain();
  Fatal(FatalKind::kDevice, 1, "split: the two devices lost each other: " + fault);
}

void Runtime::Abort(const char* why) noexcept { state_->Abort(why); }
void Runtime::Drain() noexcept { state_->Drain(); }

std::uint32_t* Runtime::ErrorWord(const char* what) {
  State::Word word{what, HostMemory(sizeof(std::uint32_t))};
  const std::lock_guard lock(state_->mutex);
  return state_->words.emplace_back(std::move(word)).At();
}

// ---- Channel.

struct Channel::State {
  static constexpr std::size_t kPage = 4096;
  static constexpr std::size_t kCounterStride = 256;  // bytes between two counters: no shared cache line

  std::shared_ptr<Runtime::State> runtime;
  ChannelShape shape;
  Ledger ledger;
  std::size_t stride[2];                // bytes between two slots' pinned areas
  HostMemory area[2];
  std::vector<HostMemory> flag[2];      // one allocation per flag
  DeviceMemory counter[2];              // on the sending device
  unsigned units[kMaxSlots] = {};       // of each open hop's Publish(kOut), for the trace
  HopNote note[kMaxSlots] = {};         // of each open hop, for the trace
  hipStream_t stream[2] = {};           // bulk: the card's own streams, `out` and `back`
  struct Events {
    hipEvent_t dense = nullptr;         // the dense work before SendBulk(kOut)
    hipEvent_t back = nullptr;          // the end of ReceiveBulk(kBack)
    bool unjoined = false;
  };
  std::vector<Events> events;           // one per slot, bulk only
  DeviceMemory claim;                   // copies=own: the card's side of the copies of Claim

  State(std::shared_ptr<Runtime::State> r, const ChannelShape& s)
      : runtime(std::move(r)), shape(s), ledger(s.slots, s.one_way), events(static_cast<std::size_t>(s.slots)) {}

  // Not in the constructor: the destructor must run when an allocation fails half way.
  void Allocate() {
    const std::size_t bytes[2] = {shape.out_bytes, shape.back_bytes};
    for (const Way way : {Way::kOut, Way::kBack}) {
      const int w = static_cast<int>(way);
      stride[w] = (bytes[w] + kPage - 1) / kPage * kPage;
      area[w] = HostMemory(stride[w] * shape.slots);
      for (int i = 0; i < shape.slots; ++i) flag[w].emplace_back(sizeof(std::uint32_t));
      counter[w] = DeviceMemory(Sender(way), kCounterStride * shape.slots, true);
    }
    if (!shape.bulk) return;
    if (runtime->options.own_copies) {
      if (std::min(shape.out_bytes, shape.back_bytes) < kClaimBytes) Refuse("copies=own needs slots of 64 KiB or more");
      claim = DeviceMemory(Runtime::Card(), 2 * kClaimBytes, true);
    }
    const DeviceScope scope(Runtime::Card());
    for (hipStream_t& s : stream) {
      if (!runtime->options.own_queues) {
        SPLIT_OK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        continue;
      }
      SPLIT_OK(hipStreamCreateWithPriority(&s, hipStreamNonBlocking, runtime->bulk_priority));
      int priority = 0;
      SPLIT_OK(hipStreamGetPriority(s, &priority));
      if (priority != runtime->bulk_priority)
        SwitchFatal("CRUCIBLE_SPLIT queues=own: HIP made a stream of priority " + std::to_string(priority) + ", not " +
                    std::to_string(runtime->bulk_priority));
    }
    if (runtime->options.own_queues)
      std::fprintf(stderr, "split: channel %s has queues of its own on the card, stream priority %d\n", shape.name,
                   runtime->bulk_priority);
    for (Events& e : events)
      for (hipEvent_t* event : {&e.dense, &e.back}) SPLIT_OK(hipEventCreateWithFlags(event, hipEventDisableTiming));
  }

  ~State() {
    if (ledger.Open() != 0) runtime->Abort("a channel was destroyed with an open hop");
    runtime->Drain();
    SPLIT_CLEANUP(OnDevice(Runtime::Card(), [&] {
      hipError_t first = hipSuccess;
      const auto keep = [&](hipError_t e) {
        if (first == hipSuccess) first = e;
      };
      for (const Events& e : events)
        for (const hipEvent_t event : {e.dense, e.back})
          if (event) keep(hipEventDestroy(event));
      for (const hipStream_t s : stream)
        if (s) keep(hipStreamDestroy(s));
      return first;
    }));
  }

  int Sender(Way way) const { return way == Way::kOut ? Runtime::Card() : runtime->experts; }
  int Receiver(Way way) const { return way == Way::kOut ? runtime->experts : Runtime::Card(); }

  std::uint8_t* Host(int slot, Way way) const {
    const int w = static_cast<int>(way);
    return area[w].Data() + stride[w] * static_cast<std::size_t>(slot);
  }
  std::uint32_t* Flag(int slot, Way way) const {
    return reinterpret_cast<std::uint32_t*>(flag[static_cast<int>(way)][slot].Data());
  }
  Signal SignalOf(const Hop& hop, Way way, unsigned units) const {
    return {Flag(hop.slot, way), counter[static_cast<int>(way)].As<unsigned>(kCounterStride * hop.slot), hop.serial, units};
  }
  // One call per receive: it takes the next stamp of the trace.
  Gate GateOf(const Hop& hop, Way way) const {
    const int khz = runtime->khz[way == Way::kOut ? 1 : 0];
    return {Flag(hop.slot, way), runtime->AbortWord(),
            static_cast<std::uint64_t>(runtime->options.timeout_ms) * khz, hop.serial,
            runtime->trace.Next({shape.name, way, hop.slot, hop.serial, khz, units[hop.slot], note[hop.slot]})};
  }

  [[noreturn]] void Refuse(const std::string& what) const {
    throw std::logic_error(std::string("split channel ") + shape.name + ": " + what);
  }
  void NeedBulk(const char* call) const {
    if (!shape.bulk) Refuse(std::string(call) + " needs ChannelShape::bulk");
  }
  // Every launch goes through here before the ledger moves, so a bad argument leaves the order intact.
  CopyParts Parts(const Hop& hop, Way way, std::initializer_list<Part> parts, bool send) const {
    if (hop.slot < 0 || hop.slot >= shape.slots) Refuse("a hop that Begin did not return");
    if (parts.size() > kMaxParts) Refuse("more than " + std::to_string(kMaxParts) + " parts");
    const std::uint64_t room = way == Way::kOut ? shape.out_bytes : shape.back_bytes;
    CopyParts out{};
    for (const Part& p : parts) {
      if (p.at % 4 || p.bytes % 4 || reinterpret_cast<std::uintptr_t>(p.device) % 4)
        Refuse("a part is not a multiple of 4 bytes");
      if (std::uint64_t{p.at} + p.bytes > room)
        Refuse("a part ends at byte " + std::to_string(std::uint64_t{p.at} + p.bytes) + " of a slot of " +
               std::to_string(room));
      if (p.bytes == 0) continue;
      if (!p.device) Refuse("a part without memory");
      auto* device = static_cast<std::uint32_t*>(p.device);
      auto* host = reinterpret_cast<std::uint32_t*>(Host(hop.slot, way) + p.at);
      out.part[out.n++] = send ? CopyPart{host, device, p.bytes / 4} : CopyPart{device, host, p.bytes / 4};
    }
    return out;
  }
  // `serial`: nothing of this hop runs beside anything else.
  void Settle() const {
    if (runtime->options.serial) runtime->Drain();
  }
};

namespace {

Ledger::Ticket TicketOf(const Hop& hop) { return {hop.slot, hop.serial}; }

void CopyAsync(const CopyParts& parts, hipMemcpyKind kind, hipStream_t on) {
  for (int p = 0; p < parts.n; ++p)
    SPLIT_OK(hipMemcpyAsync(parts.part[p].to, parts.part[p].from, std::size_t{parts.part[p].words} * 4, kind, on));
}

}  // namespace

Channel::Channel(Runtime& runtime, const ChannelShape& shape)
    : shape_(shape), state_(std::make_shared<State>(runtime.state_, shape)) {
  if (shape.one_way && (shape.bulk || shape.back_bytes)) state_->Refuse("a one-way channel has no bulk hops and no way back");
  state_->Allocate();
}

Hop Channel::Begin(HopNote note) {
  const Ledger::Ticket t = state_->ledger.Begin();
  state_->units[t.slot] = 0;
  state_->note[t.slot] = note;
  return {t.slot, t.serial};
}

void Channel::End(const Hop& hop) {
  State& s = *state_;
  if (hop.slot >= 0 && hop.slot < shape_.slots && s.events[hop.slot].unjoined) s.Refuse("End before Join");
  s.ledger.End(TicketOf(hop));
}

void Channel::Send(const Hop& hop, Way way, std::initializer_list<Part> parts) {
  State& s = *state_;
  const CopyParts copy = s.Parts(hop, way, parts, true);
  s.Settle();
  s.ledger.Sent(TicketOf(hop), way);
  {
    const DeviceScope scope(s.Sender(way));
    LaunchSend(nullptr, copy, s.SignalOf(hop, way, 0));
    SPLIT_OK(hipGetLastError());
  }
  s.Settle();
}

void Channel::Receive(const Hop& hop, Way way, std::initializer_list<Part> parts) {
  State& s = *state_;
  const CopyParts copy = s.Parts(hop, way, parts, false);
  s.Settle();
  s.ledger.Received(TicketOf(hop), way);
  {
    const DeviceScope scope(s.Receiver(way));
    LaunchReceive(nullptr, copy, s.GateOf(hop, way));
    SPLIT_OK(hipGetLastError());
  }
  s.Settle();
}

void Channel::SendBulk(const Hop& hop, Way way, std::initializer_list<Part> parts) {
  State& s = *state_;
  s.NeedBulk("SendBulk");
  const CopyParts copy = s.Parts(hop, way, parts, true);
  s.Settle();
  s.ledger.Sent(TicketOf(hop), way);
  {
    const DeviceScope scope(s.Sender(way));
    hipStream_t on = nullptr;
    if (way == Way::kOut) {
      on = s.stream[0];
      const hipEvent_t dense = s.events[hop.slot].dense;
      SPLIT_OK(hipEventRecord(dense, nullptr));
      SPLIT_OK(hipStreamWaitEvent(on, dense, 0));
    }
    CopyAsync(copy, hipMemcpyDeviceToHost, on);
    LaunchSend(on, CopyParts{}, s.SignalOf(hop, way, 0));
    SPLIT_OK(hipGetLastError());
  }
  s.Settle();
}

void Channel::ReceiveBulk(const Hop& hop, Way way, std::initializer_list<Part> parts) {
  State& s = *state_;
  s.NeedBulk("ReceiveBulk");
  const CopyParts copy = s.Parts(hop, way, parts, false);
  s.Settle();
  s.ledger.Received(TicketOf(hop), way);
  {
    const DeviceScope scope(s.Receiver(way));
    // `back` needs no event on the dense stream: the flag it waits for follows the experts, they follow this hop's
    // SendBulk(kOut), and that follows the dense work that read the destination's previous rows.
    const hipStream_t on = way == Way::kBack ? s.stream[1] : nullptr;
    LaunchReceive(on, CopyParts{}, s.GateOf(hop, way));
    SPLIT_OK(hipGetLastError());
    CopyAsync(copy, hipMemcpyHostToDevice, on);  // also after a timeout, see rule 6 in split.h
    if (way == Way::kBack) {
      SPLIT_OK(hipEventRecord(s.events[hop.slot].back, on));
      s.events[hop.slot].unjoined = true;
    }
  }
  s.Settle();
}

void Channel::Join(const Hop& hop) {
  State& s = *state_;
  s.NeedBulk("Join");
  if (hop.slot < 0 || hop.slot >= shape_.slots || !s.events[hop.slot].unjoined) s.Refuse("Join without ReceiveBulk(kBack)");
  {
    const DeviceScope scope(Runtime::Card());
    SPLIT_OK(hipStreamWaitEvent(nullptr, s.events[hop.slot].back, 0));
  }
  s.events[hop.slot].unjoined = false;
  s.Settle();
}

void Channel::Claim() {
  State& s = *state_;
  s.NeedBulk("Claim");
  if (!s.runtime->options.own_copies) return;
  if (s.ledger.Open() != 0) s.Refuse("Claim with an open hop");
  {
    const DeviceScope scope(Runtime::Card());
    SPLIT_OK(hipDeviceSynchronize());
    // No wait here: it would give the engines back. The bytes mean nothing. The first hop's own copy to the slot follows
    // on `out`; `back` only reads the slot, into memory that nothing else reads.
    std::uint8_t* const card = s.claim.Data();
    SPLIT_OK(hipMemcpyAsync(s.Host(0, Way::kOut), card, kClaimBytes, hipMemcpyDeviceToHost, s.stream[0]));
    SPLIT_OK(hipMemcpyAsync(card + kClaimBytes, s.Host(0, Way::kBack), kClaimBytes, hipMemcpyHostToDevice, s.stream[1]));
  }
  s.Settle();
}

Signal Channel::Publish(const Hop& hop, Way way, unsigned units) {
  State& s = *state_;
  if (units == 0) s.Refuse("Publish without units");
  s.Parts(hop, way, {}, true);
  s.Settle();
  s.ledger.Sent(TicketOf(hop), way);
  if (way == Way::kOut) s.units[hop.slot] = units;
  return s.SignalOf(hop, way, units);
}

Gate Channel::Await(const Hop& hop, Way way) {
  State& s = *state_;
  s.Parts(hop, way, {}, false);
  s.Settle();
  s.ledger.Received(TicketOf(hop), way);
  return s.GateOf(hop, way);
}

Gate Channel::Ahead() const {
  const State& s = *state_;
  const Ledger::Ticket next = s.ledger.Ahead();
  const int khz = s.runtime->khz[1];
  return {s.Flag(next.slot, Way::kOut), s.runtime->AbortWord(),
          static_cast<std::uint64_t>(s.runtime->options.timeout_ms) * khz, next.serial};
}

std::uint8_t* Channel::Host(const Hop& hop, Way way) const noexcept { return state_->Host(hop.slot, way); }

#undef SPLIT_OK
#undef SPLIT_CLEANUP

}  // namespace crucible::split
