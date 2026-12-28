// GPU test of engine/split on synthetic data, no model. A few seconds.
//   HIP_VISIBLE_DEVICES=1,0 split_hop_gpu two     both devices, the card first
//   split_hop_gpu loopback                        both sides on device 0
// Every chain feeds the rows of a hop into the next one, so a stale, torn or misplaced row changes the result, which is
// compared bit for bit with the same arithmetic on the CPU. Then latency, rate, and how much of a prompt hop runs beside
// a dense kernel. Exit code 0: all checks passed.
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "../../engine/runtime/fatal.h"
#include "../../engine/split/signal.h"
#include "../../engine/split/split.h"

using namespace crucible;
using namespace crucible::split;
using u32 = std::uint32_t;

#define CHECK(x) \
  do { if (!(x)) { std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)
#define OK(x) CHECK((x) == hipSuccess)

constexpr u32 kIds = 10;  // ids and weights per row

__host__ __device__ inline u32 Dense(u32 h, u32 layer, u32 i) { return h * 3 + layer * 7 + i; }
__host__ __device__ inline u32 Id(u32 layer, u32 lane, u32 i) { return (i * 11 + layer + lane * 5) & 511; }
__host__ __device__ inline u32 Weight(u32 layer, u32 lane, u32 i) { return i * 2654435761u ^ (layer * 31 + lane); }
__host__ __device__ inline u32 Expert(u32 x, u32 id, u32 weight, u32 layer) { return x * 5 - id + (weight >> 3) + layer; }
__host__ __device__ inline u32 Merge(u32 h, u32 y) { return h ^ (y * 9); }

#define FOR_WORDS(i, n) \
  for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += gridDim.x * blockDim.x)

__global__ void DenseKernel(u32* x, u32* ids, u32* weights, const u32* h, u32 words, u32 slots, u32 layer, u32 lane) {
  FOR_WORDS(i, words) x[i] = Dense(h[i], layer, i);
  FOR_WORDS(i, slots) ids[i] = Id(layer, lane, i);
  FOR_WORDS(i, slots) weights[i] = Weight(layer, lane, i);
}
__global__ void ExpertKernel(u32* y, const u32* x, const u32* ids, const u32* weights, u32 words, u32 slots, u32 layer) {
  FOR_WORDS(i, words) y[i] = Expert(x[i], ids[i % slots], weights[i % slots], layer);
}
__global__ void MergeKernel(u32* h, const u32* y, u32 words) { FOR_WORDS(i, words) h[i] = Merge(h[i], y[i]); }

// Model kernels that publish and wait themselves (signal.h).
__global__ void OwnSendKernel(u32* host, const u32* rows, u32 words, Signal signal) {
  FOR_WORDS(i, words) host[i] = rows[i];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) signal.Arrive();
}
__global__ void OwnReceiveKernel(u32* rows, const u32* host, u32 words, Gate gate) {
  __shared__ int arrived;
  if (threadIdx.x == 0) arrived = gate.Wait() ? 1 : 0;
  __syncthreads();
  if (!arrived) return;
  __threadfence_system();
  FOR_WORDS(i, words) rows[i] = host[i];
}

// Arithmetic without memory traffic, in every compute unit.
__global__ void BurnKernel(u32* sink, u32 rounds) {
  float a = 1.0f + threadIdx.x, b = 0.999f;
  for (u32 i = 0; i < rounds; ++i) a = fmaf(a, b, 0.5f), b = fmaf(b, 0.9999f, 1e-5f);
  if (a == -1.0f) sink[threadIdx.x] = 1;
}

constexpr int kThreads = 256;
int Grid(u32 words) { return static_cast<int>(std::clamp<u32>((words + kThreads - 1) / kThreads, 1, 192)); }

std::string mode;  // "1" or "loopback"
std::unique_ptr<Runtime> Open(const std::string& keys = "") {
  setenv("CRUCIBLE_SPLIT", (mode + keys).c_str(), 1);
  return Runtime::Open();
}
double Ms(const std::function<void()>& f) {
  const auto start = std::chrono::steady_clock::now();
  f();
  OK(hipStreamSynchronize(nullptr));
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

enum class Kind { kSmall, kBulk, kOwn };

struct Work {  // buffers of one chain
  u32 words, slots;
  DeviceMemory h, x, ids, weights, y;
  Work(u32 rows, u32 row_words)
      : words(rows * row_words), slots(rows * kIds), h(0, words * 4, true), x(0, words * 4), ids(0, slots * 4),
        weights(0, slots * 4), y(0, words * 4) {}
};

// `lanes` chains of `layers` hops, queued without a host wait. Returns the time of the whole queue in ms.
double RunChains(Runtime& runtime, Kind kind, int lanes, int layers, u32 rows, u32 row_words) {
  std::vector<Work> work;
  for (int n = 0; n < lanes; ++n) work.emplace_back(rows, row_words);
  const u32 words = work[0].words, slots = work[0].slots;
  const int device = runtime.Experts();
  DeviceMemory ex(device, words * 4), eids(device, slots * 4, true), eweights(device, slots * 4), ey(device, words * 4);
  Channel channel(runtime, {"test", (2 * slots + words) * 4, words * 4, lanes, kind == Kind::kBulk});
  const u32 at_weights = slots * 4, at_rows = slots * 8;
  const double ms = Ms([&] {
    std::vector<Hop> hop(lanes);
    for (int l = 0; l < layers; ++l) {
      for (int n = 0; n < lanes; ++n) {
        Work& w = work[n];
        DenseKernel<<<Grid(words), kThreads>>>(w.x.As<u32>(), w.ids.As<u32>(), w.weights.As<u32>(), w.h.As<u32>(), words,
                                               slots, l, n);
        const Hop now = hop[n] = channel.Begin();
        const std::initializer_list<Part> out = {
            {w.ids.Data(), 0, slots * 4}, {w.weights.Data(), at_weights, slots * 4}, {w.x.Data(), at_rows, words * 4}};
        const std::initializer_list<Part> in = {
            {eids.Data(), 0, slots * 4}, {eweights.Data(), at_weights, slots * 4}, {ex.Data(), at_rows, words * 4}};
        if (kind == Kind::kBulk) {
          channel.SendBulk(now, Way::kOut, out);
          channel.ReceiveBulk(now, Way::kOut, in);
        } else {
          channel.Send(now, Way::kOut, out);
          channel.Receive(now, Way::kOut, in);
        }
        runtime.OnExperts([&] {
          ExpertKernel<<<Grid(words), kThreads>>>(ey.As<u32>(), ex.As<u32>(), eids.As<u32>(), eweights.As<u32>(), words, slots,
                                                  l);
        });
        if (kind == Kind::kSmall) channel.Send(now, Way::kBack, {{ey.Data(), 0, words * 4}});
        if (kind == Kind::kBulk) {
          channel.SendBulk(now, Way::kBack, {{ey.Data(), 0, words * 4}});
          channel.ReceiveBulk(now, Way::kBack, {{w.y.Data(), 0, words * 4}});
        }
        if (kind == Kind::kOwn) {
          const Signal signal = channel.Publish(now, Way::kBack, Grid(words));
          auto* host = reinterpret_cast<u32*>(channel.Host(now, Way::kBack));
          runtime.OnExperts([&] { OwnSendKernel<<<Grid(words), kThreads>>>(host, ey.As<u32>(), words, signal); });
        }
      }
      for (int n = 0; n < lanes; ++n) {
        Work& w = work[n];
        if (kind == Kind::kSmall) channel.Receive(hop[n], Way::kBack, {{w.y.Data(), 0, words * 4}});
        if (kind == Kind::kBulk) channel.Join(hop[n]);
        if (kind == Kind::kOwn) {
          const Gate gate = channel.Await(hop[n], Way::kBack);
          const auto* host = reinterpret_cast<const u32*>(channel.Host(hop[n], Way::kBack));
          OwnReceiveKernel<<<Grid(words), kThreads>>>(w.y.As<u32>(), host, words, gate);
        }
        MergeKernel<<<Grid(words), kThreads>>>(w.h.As<u32>(), w.y.As<u32>(), words);
        channel.End(hop[n]);
      }
    }
  });
  runtime.Check();
  std::vector<u32> got(words);
  for (int n = 0; n < lanes; ++n) {
    Fetch(0, got.data(), work[n].h.Data(), words * 4);
    for (u32 i = 0; i < words; ++i) {
      u32 h = 0;
      for (int l = 0; l < layers; ++l)
        h = Merge(h, Expert(Dense(h, l, i), Id(l, n, i % slots), Weight(l, n, i % slots), l));
      if (got[i] != h) {
        std::fprintf(stderr, "FAILED kind %d, %d lanes, %d layers, %u rows: lane %d row %u word %u is %08x, not %08x\n",
                     static_cast<int>(kind), lanes, layers, rows, n, i / row_words, i % row_words, got[i], h);
        std::exit(1);
      }
    }
  }
  return ms;
}

void Exactness(Runtime& runtime, const char* name) {
  for (u32 rows = 1; rows <= 32; ++rows) RunChains(runtime, Kind::kSmall, 1, 2, rows, 768);
  for (const int layers : {28, 48}) {
    RunChains(runtime, Kind::kSmall, 1, layers, 1, 768);
    RunChains(runtime, Kind::kSmall, 2, layers, 5, 2560);  // two open slots
    RunChains(runtime, Kind::kOwn, 1, layers, 6, 2560);
  }
  RunChains(runtime, Kind::kBulk, 1, 28, 129, 384);
  RunChains(runtime, Kind::kBulk, 2, 4, 8192, 384);
  RunChains(runtime, Kind::kBulk, 1, 4, 16384, 384);
  RunChains(runtime, Kind::kBulk, 4, 2, 4096, 2560);
  std::printf("rows arrive bit for bit (%s): ok\n", name);
}

void Loss() {
  const FatalScope scope(FatalMode::kThrow);
  auto runtime = Open(",timeout=200");
  {
    Channel channel(*runtime, {"lost", 4096, 4096});
    DeviceMemory rows(runtime->Experts(), 4096, true), back(0, 4096, true);
    const Hop hop = channel.Begin();
    std::memset(channel.Host(hop, Way::kOut), 1, 4096);
    channel.Publish(hop, Way::kOut, 1);  // and no kernel that does it
    const double ms = Ms([&] {
      channel.Receive(hop, Way::kOut, {{rows.Data(), 0, 4096}});
      channel.Send(hop, Way::kBack, {{rows.Data(), 0, 4096}});
      channel.Receive(hop, Way::kBack, {{back.Data(), 0, 4096}});
      channel.End(hop);
    });
    bool thrown = false;
    try {
      runtime->Check();
    } catch (const FatalError& e) {
      thrown = e.Kind() == FatalKind::kDevice;
    }
    CHECK(thrown && runtime->Lost() && ms < 5000);
    std::vector<u32> got(1024, 1);
    Fetch(runtime->Experts(), got.data(), rows.Data(), 4096);
    CHECK(std::all_of(got.begin(), got.end(), [](u32 v) { return v == 0; }));
  }
  runtime = Open();
  RunChains(*runtime, Kind::kSmall, 1, 4, 2, 768);  // a new runtime works
  std::puts("a missing sender ends in FatalError(kDevice): ok");
}

void Trace() {
  char path[] = "/tmp/split_hop_XXXXXX";
  const int file = mkstemp(path);
  CHECK(file >= 0);
  close(file);
  {
    const auto runtime = Open(std::string(",trace=") + path);
    RunChains(*runtime, Kind::kSmall, 1, 28, 1, 768);
    RunChains(*runtime, Kind::kBulk, 2, 4, 1024, 384);
  }
  std::ifstream in(path);
  int lines = 0;
  for (std::string line; std::getline(in, line);) {
    if (line.starts_with('#')) continue;
    char name[32], way[8];
    int slot;
    u32 serial;
    double us;
    CHECK(std::sscanf(line.c_str(), "%31s %7s %d %u %lf", name, way, &slot, &serial, &us) == 5 && us >= 0 && us < 1e6);
    ++lines;
  }
  unlink(path);
  CHECK(lines == 2 * 28 + 2 * 2 * 4);
  std::puts("trace: ok");
}

double Median(int runs, const std::function<double()>& f) {
  std::vector<double> t;
  for (int i = 0; i < runs; ++i) t.push_back(f());
  std::sort(t.begin(), t.end());
  return t[runs / 2];
}

void Speed(Runtime& runtime) {
  struct Decode {
    const char* name;
    u32 rows, out, back;  // bytes per row
  };
  for (const Decode& d : {Decode{"empty", 0, 0, 0}, Decode{"Nano, 1 row", 1, 3152, 3072}, Decode{"Nano, 4 rows", 4, 3152, 3072},
                          Decode{"Flash-Next, 1 row", 1, 7172, 10240}, Decode{"Flash-Next, 6 rows", 6, 7172, 10240}}) {
    const u32 out = std::max(d.rows * d.out, 4u), back = std::max(d.rows * d.back, 4u);
    Channel channel(runtime, {"speed", out, back});
    DeviceMemory a(0, out), b(runtime.Experts(), out), c(runtime.Experts(), back), e(0, back);
    constexpr int kHops = 48;
    const double ms = Median(9, [&] {
      return Ms([&] {
        for (int i = 0; i < kHops; ++i) {
          const Hop hop = channel.Begin();
          if (d.rows) {
            channel.Send(hop, Way::kOut, {{a.Data(), 0, out}});
            channel.Receive(hop, Way::kOut, {{b.Data(), 0, out}});
            channel.Send(hop, Way::kBack, {{c.Data(), 0, back}});
            channel.Receive(hop, Way::kBack, {{e.Data(), 0, back}});
          } else {
            for (const Way way : {Way::kOut, Way::kBack}) channel.Send(hop, way, {}), channel.Receive(hop, way, {});
          }
          channel.End(hop);
        }
      });
    });
    std::printf("hop there and back, %-20s %7.1f us\n", d.name, ms * 1000 / kHops);
  }

  // A prompt hop of 16,384 Nano rows, alone and beside a dense kernel of the same length.
  constexpr u32 kOut = 16384 * 1616, kBack = 16384 * 1536;
  Channel channel(runtime, {"rate", kOut, kBack, 1, true});
  DeviceMemory a(0, kOut), b(runtime.Experts(), kOut), c(runtime.Experts(), kBack), e(0, kBack), sink(0, kThreads * 4);
  const auto hop = [&](u32 rounds) {
    const Hop h = channel.Begin();
    channel.SendBulk(h, Way::kOut, {{a.Data(), 0, kOut}});
    channel.ReceiveBulk(h, Way::kOut, {{b.Data(), 0, kOut}});
    channel.SendBulk(h, Way::kBack, {{c.Data(), 0, kBack}});
    channel.ReceiveBulk(h, Way::kBack, {{e.Data(), 0, kBack}});
    if (rounds) BurnKernel<<<384, kThreads>>>(sink.As<u32>(), rounds);
    channel.Join(h);
    channel.End(h);
  };
  const double alone = Median(5, [&] { return Ms([&] { hop(0); }); });
  const auto burn = [&](u32 rounds) {
    return Median(3, [&] { return Ms([&] { BurnKernel<<<384, kThreads>>>(sink.As<u32>(), rounds); }); });
  };
  burn(1000);
  u32 rounds = 20000;
  for (int i = 0; i < 3; ++i) rounds = static_cast<u32>(std::clamp(rounds * alone / burn(rounds), 1000.0, 1e8));
  const double dense = burn(rounds), both = Median(5, [&] { return Ms([&] { hop(rounds); }); });
  runtime.Check();
  const double sum = alone + dense, share = (sum - both) / std::min(alone, dense);
  std::printf("prompt hop, 16,384 rows: %.2f ms, %.2f GB/s over both ways\n", alone, (kOut + double{kBack}) / alone / 1e6);
  std::printf("beside a dense kernel: hop %.2f + dense %.2f ms alone, %.2f ms together, %.0f %% of the shorter one hidden\n",
              alone, dense, both, share * 100);
  // On two devices the copies must run beside dense work, or both prompt estimates fall.
  if (!runtime.Loopback() && share < 0.6) {
    std::puts("FAILED: less than 60 % of the hop runs beside the dense kernel");
    std::exit(1);
  }
}

int main(int argc, char** argv) {
  const std::string word = argc == 2 ? argv[1] : "";
  if (word != "two" && word != "loopback") return std::fprintf(stderr, "usage: %s two|loopback\n", argv[0]), 2;
  mode = word == "two" ? "1" : "loopback";
  {
    const auto runtime = Open();
    CHECK(runtime && runtime->Loopback() == (mode == "loopback"));
    std::printf("free: card %.1f GiB, experts %.1f GiB\n", FreeBytes(0) / 1073741824.0,
                FreeBytes(runtime->Experts()) / 1073741824.0);
    Exactness(*runtime, "overlapped");
    Speed(*runtime);
  }
  {
    const auto runtime = Open(",serial");
    RunChains(*runtime, Kind::kSmall, 2, 4, 5, 768);
    RunChains(*runtime, Kind::kBulk, 2, 3, 1024, 384);
    std::puts("serial: ok");
  }
  Trace();
  Loss();
  std::puts("split hop: ok");
}
