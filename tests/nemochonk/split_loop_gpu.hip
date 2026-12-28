// SPDX-License-Identifier: Apache-2.0
// Rung T2 of the Nemochonk two-device split: SplitExperts without a model, on the card and the experts' device.
//
//   nemochonk_split_loop_gpu [1|loopback] [checks|speed|all] [dead=PERCENT]
//
// checks  Every expert path of SplitExperts against the launches of the integrated engine, bit for bit: routes and
//         prepared rows of both chips, decode hops of 1 to 32 rows, prompt hops in one and in two parts.
// speed   All 72 layers of the real pattern with 28 hops, for 1, 2, 4, 16, 32 and 16,384 rows: the experts alone, the
//         dense half alone, then both in a pass, serial and overlapped. The mixture of every hop of every pass is
//         compared with the integrated launches. Gate G-B: 1 row at most 12 ms, 16,384 rows at most 3.4 s.
// dead    Share of the W1 outputs that have no positive weight, in percent (default 75). The W2 kernels skip zeros.
//
// Exit code: 0 passed, 1 a wrong result or an error, 2 exact but above a limit of gate G-B.
//
// What is synthetic. The expert weights are random: 64 distinct experts of real size and format stand for 14,336. The
// routes are skewed random routes of 10 out of 512. The dense half runs the kernels of the engine in the order of the
// engine on random weights, with these differences:
//  - The 8 attention layers run as GDP layers.
//  - A prompt pass expands Q8 weights where the engine expands Huffman weights.
//  - 17 to 32 rows run the fused decode kernels in panels of 16 rows.
// For the bias of these choices the dense half also runs alone on the experts' device: compare it with the integrated
// measurement that is printed beside it.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../engine/model/nemochonk/gpu_forward.h"
#include "../../engine/model/nemochonk/trunk_device.h"
#include "../../engine/model/nemochonk/kernels/expert_scales.h"
#include "../../engine/model/nemochonk/kernels/native_expert_sparse.h"
#include "../../engine/model/nemochonk/kernels/native_route.h"
#include "../../engine/model/nemochonk/kernels/native_scan_ring.h"
#include "../../engine/model/nemochonk/kernels/native_wide.h"
#include "../../engine/model/nemochonk/split_experts.h"
#include "../../engine/model/nemochonk/split_route.h"

namespace {
struct Launches {
  long launches = 0, blocks = 0;
};
std::array<Launches, 8> launches{};
}  // namespace

// Every kernel launch of this binary passes here: launches and blocks per device.
extern "C" hipError_t hipLaunchKernel(const void* function, dim3 blocks, dim3 threads, void** args, size_t lds,
                                      hipStream_t stream) {
  using Launch = decltype(&hipLaunchKernel);
  static const auto next = reinterpret_cast<Launch>(dlsym(RTLD_NEXT, "hipLaunchKernel"));
  if (!next) {
    std::fputs("hipLaunchKernel not found\n", stderr);
    std::abort();
  }
  int device = 0;
  if (hipGetDevice(&device) == hipSuccess && device >= 0 && device < int(launches.size())) {
    ++launches[device].launches;
    launches[device].blocks += long(blocks.x) * blocks.y * blocks.z;
  }
  return next(function, blocks, threads, args, lds, stream);
}

// Inside the model's namespace: the EXL3 headers bring Flash-Next's kExperts and kTop into crucible.
namespace crucible::nemochonk::split_loop {
namespace k = kernels;
using split::DeviceMemory;

constexpr int kTemplates = 4;  // Router inputs. Consecutive layers use different ones, so stale rows show.
constexpr int kExpertSets = 64;
constexpr int kFold = 256;

// ---- Kernels of the test.

__device__ __forceinline__ uint32_t Hash(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

__global__ void FillWords(uint32_t* out, size_t words, uint32_t seed, uint32_t mask) {
  const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
  if (i < words) out[i] = Hash(uint32_t(i) + Hash(seed)) & mask;
}

// Random FP4 weights in the stored order of W1. An output is dead when none of its weights is positive.
__global__ void FillFirst(uint32_t* out, uint32_t seed, unsigned dead) {
  constexpr int words = kLatent / 8;
  const unsigned i = blockIdx.x * 256 + threadIdx.x;
  if (i >= unsigned(kInner) * words) return;
  uint32_t v = Hash(i + Hash(seed));
  if (Hash(i / words + Hash(seed + 1)) % 100 < dead) v |= 0x88888888u;
  out[i] = v;
}

// Router logits with popular experts, and rows that MX preparation does not change: 0 to 15 eighths.
__global__ void FillInputs(float* logits, float* down, const float* popularity, uint32_t seed) {
  const unsigned row = blockIdx.x, t = threadIdx.x;
  for (unsigned i = t; i < kExperts; i += 256)
    logits[size_t(row) * kExperts + i] = popularity[i] + float(Hash(row * kExperts + i + Hash(seed)) & 1023u) * 0x1p-8f;
  for (unsigned i = t; i < kLatent; i += 256)
    down[size_t(row) * kLatent + i] = float(Hash(row * kLatent + i + Hash(seed + 1)) & 15u) * 0.125f;
}

template <class T>
__global__ void FillValue(T* out, size_t count, T value) {
  const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
  if (i < count) out[i] = value;
}

// One sum per row over all of its words and their positions.
__global__ void FoldRows(const uint32_t* x, int words, unsigned long long* out) {
  const uint32_t* row = x + size_t(blockIdx.x) * words;
  unsigned long long sum = 0;
  for (int i = threadIdx.x; i < words; i += kFold)
    sum += (static_cast<unsigned long long>(Hash(row[i] ^ uint32_t(i * 0x9e3779b9u))) << 16) + row[i];
  atomicAdd(out + blockIdx.x, sum);
}

// The routing blocks of ScanRoute and PackRoute without the rest of the grid.
__global__ void __launch_bounds__(512) RouteOnly(gpu::SplitRouting route) {
  gpu::RouteRow(route.router, route.down, blockIdx.x);
}

// ---- Host helpers. All of them work on the current device.

void Launched() { HIP_OK(hipGetLastError()); }

void Randomize(const DeviceMemory& m, uint32_t seed, uint32_t mask) {
  const size_t words = m.Bytes() / 4;
  FillWords<<<(words + 255) / 256, 256>>>(m.As<uint32_t>(), words, seed, mask);
  Launched();
}

template <class T>
void Constant(const DeviceMemory& m, T value) {
  const size_t count = m.Bytes() / sizeof(T);
  FillValue<<<(count + 255) / 256, 256>>>(m.As<T>(), count, value);
  Launched();
}

template <class T>
std::vector<T> Get(int device, const T* p, size_t count) {
  std::vector<T> out(count);
  split::Fetch(device, out.data(), p, count * sizeof(T));
  return out;
}

double Milliseconds(const std::function<void()>& f) {
  const auto start = std::chrono::steady_clock::now();
  f();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

double Median(int warm, int count, const std::function<double()>& pass) {
  for (int i = 0; i < warm; ++i) pass();
  std::vector<double> times;
  for (int i = 0; i < count; ++i) times.push_back(pass());
  std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
  return times[times.size() / 2];
}

int failures = 0;

// ---- Synthetic weights and inputs.

struct ExpertBank {
  static constexpr size_t kWeights = size_t(kInner) * kLatent / 2;
  static constexpr size_t kScales = (k::w2::kScaleCodes / 12 + 4096) * sizeof(uint32_t);

  ExpertBank(int device, unsigned dead)
      : w1(device, kExpertSets * kWeights),
        w2(device, kExpertSets * kWeights),
        s1(device, kExpertSets * kScales),
        s2(device, kExpertSets * kScales),
        table(device, size_t(kMoe) * 4 * kExperts * sizeof(void*)),
        norm(device, kLatent * sizeof(uint16_t)) {
    std::mt19937 rng(20261227);
    std::vector<uint8_t> first(kExpertSets * kScales), second(kExpertSets * kScales);
    for (int e = 0; e < kExpertSets; ++e) {
      std::vector<uint8_t> scales(k::w2::kScaleCodes);
      const auto pack = [&](std::vector<uint8_t>& all, auto down) {
        for (auto& x : scales) x = uint8_t(119 + (rng() >> 13) % 4);
        const auto words = k::expert_scales::Pack<decltype(down)::value>(scales);
        if (words.size() * 4 > kScales) throw std::logic_error("the scales of an expert are too long");
        std::memcpy(all.data() + e * kScales, words.data(), words.size() * 4);
      };
      pack(first, std::false_type{});
      pack(second, std::true_type{});
    }
    split::Upload(device, s1.Data(), first.data(), first.size());
    split::Upload(device, s2.Data(), second.data(), second.size());
    std::vector<const uint8_t*> rows(table.Bytes() / sizeof(void*));
    for (int g = 0; g < kMoe; ++g)
      for (int e = 0; e < kExperts; ++e) {
        const size_t set = size_t(e * 7 + g * 13) % kExpertSets;
        const std::array<const uint8_t*, 4> parts{w1.Data() + set * kWeights, s1.Data() + set * kScales,
                                                  w2.Data() + set * kWeights, s2.Data() + set * kScales};
        for (int p = 0; p < 4; ++p) rows[(size_t(g) * 4 + p) * kExperts + e] = parts[p];
      }
    split::Upload(device, table.Data(), rows.data(), table.Bytes());
    const split::DeviceScope scope(device);
    for (int e = 0; e < kExpertSets; ++e) {
      FillFirst<<<kWeights / 1024, 256>>>(w1.As<uint32_t>(e * kWeights), 1000 + 2 * e, dead);
      Launched();
    }
    Randomize(w2, 77, ~0u);
    Constant(norm, uint16_t(0x3f80));
    HIP_OK(hipStreamSynchronize(nullptr));
  }
  SplitTables Tables() const {
    SplitTables t{table.As<const uint8_t*>(), {}};
    t.norm.fill(norm.As<uint16_t>());
    return t;
  }
  DeviceMemory w1, w2, s1, s2, table, norm;
};

struct Inputs {
  Inputs(int device, int rows)
      : rows(rows),
        logits(device, size_t(kTemplates) * rows * kExperts * sizeof(float)),
        down(device, size_t(kTemplates) * rows * kLatent * sizeof(float)),
        bias(device, kExperts * sizeof(float), true) {
    const split::DeviceScope scope(device);
    for (int t = 0; t < kTemplates; ++t) {
      std::vector<float> popularity(kExperts);
      std::vector<int> order(kExperts);
      for (int e = 0; e < kExperts; ++e) order[e] = e;
      std::mt19937 rng(500 + t);
      for (int e = kExperts - 1; e > 0; --e) std::swap(order[e], order[rng() % unsigned(e + 1)]);
      for (int e = 0; e < kExperts; ++e) popularity[order[e]] = -1.f - 0.75f * std::log2(1.f + float(e) / 16.f);
      const DeviceMemory on_device(device, popularity.size() * sizeof(float));
      split::Upload(device, on_device.Data(), popularity.data(), on_device.Bytes());
      FillInputs<<<rows, 256>>>(Logits(t), Down(t), on_device.As<float>(), 9000 + 10 * t);
      Launched();
      HIP_OK(hipStreamSynchronize(nullptr));
    }
  }
  float* Logits(int t) const { return logits.As<float>() + size_t(t) * rows * kExperts; }
  float* Down(int t) const { return down.As<float>() + size_t(t) * rows * kLatent; }
  const int rows;
  DeviceMemory logits, down, bias;
};

// ---- The launches of the integrated engine, on the experts' device and in plain buffers.

enum class Path { kFused, kBatched, kRows, kShortPanel, kLongPanel };
constexpr const char* kPathName[] = {"fused decode", "batched decode", "prompt rows", "short panel", "long panel"};
bool IsPanel(Path p) { return p == Path::kShortPanel || p == Path::kLongPanel; }
size_t MixtureBytes(Path p, int m) {
  return IsPanel(p) ? size_t(k::g64::PanelRows(m)) * kLatent * 2 : size_t(m) * kLatent * 4;
}
Path DecodePath(int m) { return m <= gpu::kFusedRows ? Path::kFused : Path::kBatched; }
PromptForm Form(Path p) {
  return p == Path::kLongPanel ? PromptForm::kLongPanel : p == Path::kShortPanel ? PromptForm::kShortPanel : PromptForm::kRows;
}

// The routes and the prepared rows, as the engine makes them for this path.
void Route(const Inputs& in, int t, int m, Path path, int* ids, float* weights, void* rows) {
  if (path == Path::kLongPanel) {
    HIP_OK(k::native_route::Launch(in.Logits(t), in.bias.As<float>(), in.Down(t), ids, weights, static_cast<uint16_t*>(rows), m));
    return;
  }
  HIP_OK(hipMemcpyAsync(rows, in.Down(t), size_t(m) * kLatent * 4, hipMemcpyDeviceToDevice, nullptr));
  gpu::RouteAndPrepare(ids, weights, in.Logits(t), in.bias.As<float>(), static_cast<float*>(rows), m);
}

class Reference {
 public:
  Reference(int device, int rows)
      : device_(device),
        ids_(device, size_t(kTemplates) * rows * kTop * 4, true),
        weights_(device, size_t(kTemplates) * rows * kTop * 4),
        rows_(device, size_t(kTemplates) * std::max(rows * 2, 4 * kSplitShortRows) * kLatent),
        mid_(device, workspace_layout::kMoeExpertMidBudget),
        scratch_(device, sizeof(gpu::Scratch)),
        mixture_(device, size_t(k::g64::PanelRows(std::max(rows, 2 * kSplitShortRows))) * kLatent * 2),
        capacity_(rows) {
    const split::DeviceScope scope(device);
    HIP_OK(k::linear::InitActivationTable(Scratch()->activation, Scratch()->dense_activation));
    HIP_OK(hipStreamSynchronize(nullptr));
  }
  gpu::Scratch* Scratch() const { return scratch_.As<gpu::Scratch>(); }
  int* Ids(int t) const { return ids_.As<int>() + size_t(t) * capacity_ * kTop; }
  float* Weights(int t) const { return weights_.As<float>() + size_t(t) * capacity_ * kTop; }
  uint8_t* Rows(int t) const { return rows_.Data() + rows_.Bytes() / kTemplates * t; }
  const uint8_t* Mixture() const { return mixture_.Data(); }

  void RouteAll(const Inputs& in, int m, Path path) const {
    for (int t = 0; t < kTemplates; ++t) Route(in, t, m, path, Ids(t), Weights(t), Rows(t));
  }
  void Run(const SplitTables& tables, int g, int m, Path path) const {
    const int t = g % kTemplates;
    const auto table = tables.Group(g);
    const auto* norm = tables.norm[g];
    auto* const mid = mid_.As<float>();
    auto* const out = Scratch()->expert_out;
    auto* const down = reinterpret_cast<float*>(Rows(t));
    auto* const mixture = mixture_.As<float>();
    switch (path) {
      case Path::kFused:
        // DecodeGdp, WideDecode and DecodeMixture without their dense blocks.
        gpu::ProjectExperts<6, false>({table, Ids(t), down, mid, Scratch()}, {}, nullptr, m);
        HIP_OK(k::PrepareInput(mid, mid, size_t(m) * kTop * kInner, true, nullptr));
        gpu::ProjectExperts<5, true>({table, Ids(t), mid, out, Scratch()}, {}, nullptr, m);
        gpu::MixAndNormalize(mixture, out, Weights(t), norm, m);
        return;
      case Path::kBatched:
      case Path::kRows:
        gpu::Experts(Scratch(), table, Ids(t), down, mid, out, m, false, path == Path::kRows, path == Path::kBatched);
        gpu::MixAndNormalize(mixture, out, Weights(t), norm, m);
        return;
      case Path::kShortPanel:
      case Path::kLongPanel:
        HIP_OK(k::native_experts::PrefillExpertsAndMixPanel(
            table, Ids(t), Weights(t), norm, down, reinterpret_cast<uint16_t*>(mid), reinterpret_cast<uint16_t*>(out),
            reinterpret_cast<uint16_t*>(mixture), Scratch()->activation, Scratch()->tiles, Scratch()->perm,
            Scratch()->ordinal, m, nullptr, reinterpret_cast<const uint16_t*>(Rows(t)), workspace_layout::kExpertMidSlots,
            workspace_layout::kExpertTileStep));
        return;
    }
  }

 private:
  int device_;
  DeviceMemory ids_, weights_, rows_, mid_, scratch_, mixture_;
  int capacity_;
};

// The sums of the rows of all mixtures of a pass.
class Sums {
 public:
  Sums(int device, int rows)
      : device_(device), rows_(k::g64::PanelRows(rows)), data_(device, size_t(kMoe) * rows_ * 8, true) {}
  void Clear() const { HIP_OK(hipMemsetAsync(data_.Data(), 0, data_.Bytes(), nullptr)); }
  void Add(int g, const void* mixture, int m, Path path) const {
    const int rows = IsPanel(path) ? k::g64::PanelRows(m) : m;
    FoldRows<<<rows, kFold>>>(static_cast<const uint32_t*>(mixture), IsPanel(path) ? kLatent / 2 : kLatent,
                              data_.As<unsigned long long>() + size_t(g) * rows_);
    Launched();
  }
  std::vector<unsigned long long> Values() const {
    return Get(device_, data_.As<unsigned long long>(), size_t(kMoe) * rows_);
  }

 private:
  int device_, rows_;
  DeviceMemory data_;
};

// ---- The dense half of a pass.

class Dense {
 public:
  // The mixers. The attention layers run as GDP layers.
  struct Mixer {
    LinJob q, key, value, gate, out;
    k::g64::Matrix logits, wide, wide_out;
  };
  struct Pair {
    LinJob w1, w2;
    k::Mx8Matrix mx1, mx2;
  };

  Dense(int device, const Inputs& in, bool prompt)
      : device(device),
        in_(in),
        pool_(device, 768u << 20),
        half_in_(device, kDenseWidth * sizeof(__half)),
        half_out_(device, kDenseWidth * sizeof(__half)),
        scales_(device, size_t(k::kGdpInput) * kWidth / 64 * 2),
        exponents_(device, size_t(kDenseWidth) * kWidth / 32),
        quarter_(device, size_t(k::kGdpChannels) * 4 * 2),
        ones_(device, kWidth * 2),
        zeros_(device, 4096, true),
        minus_(device, 4096),
        trunk_(device, trunk::kScratch, true),
        live_(device, size_t(kBanks) * kSequences * k::kGdpLiveFloats * 4, true),
        saved_(device, size_t(kBanks) * kSequences * k::kGdpWindowFloats * 4, true),
        windows_(device, kSequences * sizeof(k::GdpWindow)),
        streams_(device, prompt ? size_t(kChunk) * 3 * kWidth * 2 : size_t(kSplitDecodeRows) * 3 * kWidth * 4),
        first_(device, streams_.Bytes()),
        x_(device, Bytes(prompt, kWidth, 1)),
        shortcut_(device, Bytes(prompt, kWidth, 1)),
        update_(device, Bytes(prompt, kWidth, 2)),
        routed_(device, Bytes(prompt, kWidth, 1)),
        qkv_(device, prompt ? size_t(Layout::kRecChunk) * k::kGdpInput * 2 : size_t(kSplitDecodeRows) * k::kGdpInput * 4),
        logits_(device, size_t(Rows(prompt)) * k::kGdpLogits * 4),
        heads_(device, std::max(size_t(kSplitDecodeRows) * k::kGdpOutput, k::native_scan::ScanRing::kFloats) * 4),
        prepared_(device, std::max(size_t(kSplitDecodeRows) * kDenseWidth * 4, prompt ? size_t(kChunk) * k::kGdpOutput * 2 : 0)),
        routing_(device, size_t(Rows(prompt)) * kExperts * 4),
        down_(device, size_t(Rows(prompt)) * kLatent * 4),
        shared_(device, prompt ? std::max(size_t(kChunk) * kInner, size_t(kPairRows) * kDenseWidth) * 2
                               : size_t(kSplitDecodeRows) * kInner * 4),
        tiles_(device, prompt ? size_t(k::kGdpInput) * kWidth * 2 : 4096),
        more_tiles_(device, prompt ? (size_t(kWidth) * (kLatent + kInner) + size_t(kInner) * kWidth) * 2 : 4096),
        activation_(device, sizeof(gpu::Scratch::dense_activation)),
        table_(device, sizeof(gpu::Scratch::activation)),
        ids_(device, size_t(Rows(prompt)) * kTop * 4, true),
        weights_(device, size_t(Rows(prompt)) * kTop * 4),
        rows_(device, size_t(Rows(prompt)) * kLatent * 4),
        mixture_(device, std::max(size_t(kSplitDecodeRows) * 2, size_t(Rows(prompt))) * kLatent * 2) {
    const split::DeviceScope scope(device);
    // No E4M3 code of all ones, which is NaN.
    Randomize(pool_, 4242, 0xbfbfbfbfu);
    Constant(half_in_, uint16_t(0x249c));   // 0.018 in FP16: a projection keeps the size of its input
    Constant(half_out_, uint16_t(0x3c00));  // 1
    Constant(scales_, uint16_t(0x397b));    // 2.4e-4 in BF16
    Constant(exponents_, uint8_t(122));
    Constant(quarter_, uint16_t(0x3e80));
    Constant(ones_, uint16_t(0x3f80));
    Constant(minus_, -3.f);
    Constant(mixture_, uint16_t(0x3f80));
    if (prompt) Constant(first_, uint16_t(0x3f80));
    else Constant(first_, 1.f);
    HIP_OK(k::linear::InitActivationTable(table_.As<uint16_t>(), activation_.As<uint16_t>()));
    std::vector<k::GdpWindow> windows;
    for (int s = 0; s < kSequences; ++s)
      windows.push_back({live_.As<float>() + size_t(s) * kBanks * k::kGdpLiveFloats,
                         saved_.As<float>() + size_t(s) * kBanks * k::kGdpWindowFloats, s * k::kGdpWindowRows,
                         k::kGdpWindowRows});
    split::Upload(device, windows_.Data(), windows.data(), windows_.Bytes());
    for (const char kind : kPattern) {
      if (kind == 'M' || kind == '*') {
        Mixer w{Job(kWidth, 3072, 5, 3), Job(kWidth, 9216, 4, 3), Job(kWidth, 4608, 5, 3), Job(kWidth, 1536, 5, 3),
                Job(1536, kWidth, 5, 3), Q8(k::kGdpLogits, kWidth), {}, {}};
        if (prompt) {
          w.wide = Q8(k::kGdpInput, kWidth);
          w.wide_out = Q8(kWidth, k::kGdpOutput);
        }
        mixers_.push_back(w);
      } else {
        const bool shared = kind == 'E';
        const int inner = shared ? kInner : kDenseWidth;
        Pair p{Job(kWidth, inner, 5, shared ? 6 : 3), Job(inner, kWidth, 5, shared ? 8 : 12), {}, {}};
        if (prompt) {
          p.mx1 = {Carve(size_t(inner) * kWidth), exponents_.Data(), inner, kWidth};
          p.mx2 = {Carve(size_t(inner) * kWidth), exponents_.Data(), kWidth, inner};
        }
        pairs_.push_back(p);
        if (shared) {
          gates_.push_back(Q8(kExperts, kWidth, true));
          downs_.push_back(Q8(kLatent, kWidth, true));
          ups_.push_back(Q8(kWidth, kLatent));
        }
      }
    }
    HIP_OK(hipStreamSynchronize(nullptr));
  }

  // All layers of a pass. Without `experts` the routes stay on the card and every mixture is a constant.
  void Pass(int m, SplitExperts* experts, const Sums* sums) {
    HIP_OK(hipMemcpyAsync(streams_.Data(), first_.Data(), size_t(m) * 3 * kWidth * (m > kSplitDecodeRows ? 2 : 4),
                          hipMemcpyDeviceToDevice, nullptr));
    HIP_OK(hipMemcpyAsync(x_.Data(), first_.Data(), size_t(m) * kWidth * (m > kSplitDecodeRows ? 2 : 4),
                          hipMemcpyDeviceToDevice, nullptr));
    if (m > kSplitDecodeRows) PromptPass(m, experts, sums);
    else DecodePass(m, experts, sums);
  }

  const int device;

 private:
  using Layout = workspace_layout::ActivePhasePlan;
  static constexpr int kBanks = 8, kSequences = kSplitDecodeRows / k::kGdpWindowRows, kPairRows = 4096;
  static int Rows(bool prompt) { return prompt ? kChunk : kSplitDecodeRows; }
  static size_t Bytes(bool prompt, int width, int halves) {
    return std::max(size_t(kSplitDecodeRows) * width * 4, prompt ? size_t(kChunk) * width * 2 * halves : 0);
  }

  // The weights of successive layers follow each other in the pool, so a layer finds nothing in a cache.
  uint8_t* Carve(size_t bytes) {
    if (next_ + bytes > pool_.Bytes()) next_ = 0;
    auto* p = pool_.Data() + next_;
    next_ += (bytes + 65535) / 65536 * 65536;
    return p;
  }
  k::g64::Matrix Q8(int n, int width, bool panel = false) {
    return {Carve(size_t(n) * width), scales_.As<uint16_t>(), n, width, panel, 8};
  }
  LinJob Job(int in, int out, int bits, int splits) {
    auto* const work = trunk_.Data() + trunk::kCounters;
    return {reinterpret_cast<const uint32_t*>(Carve(size_t(in) * out / 8 * bits)), half_in_.As<__half>(),
            half_out_.As<__half>(), nullptr, reinterpret_cast<__half*>(work),
            reinterpret_cast<float*>(work + trunk::kSplitXhBytes), nullptr, nullptr, trunk_.As<unsigned>(), 0, in, out,
            bits, splits, 1, in, out, kEpiStore};
  }
  k::WideRead Read(const DeviceMemory& out) const { return {zeros_.As<float>(), ones_.As<uint16_t>(), out.As<float>()}; }
  k::GdpWeights Params() const {
    return {quarter_.As<uint16_t>(), ones_.As<uint16_t>(), zeros_.As<float>(), minus_.As<float>()};
  }
  static k::WideFactors Factors() { return {{{.5f, .5f, .5f}, {.5f, .5f, .5f}, {1, 1, 1}, {.95f, .95f, .95f}}}; }
  template <class F>
  static void Panels(int m, F f) {
    for (int r = 0; r < m; r += gpu::kFusedRows) f(r, std::min(gpu::kFusedRows, m - r));
  }

  template <class RouteArg>
  void Scan(int m, int layer, const RouteArg* route) {
    const k::GdpRows io{qkv_.As<float>(), logits_.As<float>(), heads_.As<float>(), k::kGdpInput, k::kGdpLogits,
                        k::kGdpOutput, true};
    const k::GdpState live{live_.As<float>(), nullptr}, saved{saved_.As<float>(), nullptr};
    const auto launch = [&]<bool Save, bool Batch>() {
      const auto* windows = Batch ? windows_.As<k::GdpWindow>() : nullptr;
      const dim3 blocks(k::kGdpHeads + (route ? m : 0), Batch ? m / k::kGdpWindowRows : 1);
      if (route)
        gpu::ScanRoute<Save, Batch, false, true, RouteArg><<<blocks, 512>>>(m, Params(), io, live, saved, windows, layer,
                                                                           *route, TreeFork{}, k::GdpBankMap{});
      else
        k::gdp_detail::scan<512, Save, Batch, false, true><<<blocks, 512>>>(m, Params(), io, live, saved, windows, layer,
                                                                           TreeFork{}, k::GdpBankMap{});
      Launched();
    };
    if (m > k::kGdpWindowRows) launch.template operator()<true, true>();
    else if (m > 1) launch.template operator()<true, false>();
    else launch.template operator()<false, false>();
  }

  void DecodePass(int m, SplitExperts* experts, const Sums* sums) {
    size_t mixer = 0, pair = 0;
    int moe = 0;
    split::Hop hop;
    auto* const x = x_.As<float>();
    auto* const update = update_.As<float>();
    auto* const prepared = prepared_.As<float>();
    auto* const shared = shared_.As<float>();
    for (size_t i = 0; i < kPattern.size(); ++i) {
      const char kind = kPattern[i];
      if (kind != 'M') {
        // The wide pass between a mixer and its MoE, dense or attention layer. No expert blocks in it.
        const k::WideRead second = kind == '*' ? Read(shortcut_) : k::WideRead{};
        gpu::WideDecode(streams_.As<float>(), Read(x_), second, {update, nullptr, zeros_.As<float>(), zeros_.As<float>()},
                        Factors(), kind == '*' ? prepared : x, nullptr, m);
      }
      const gpu::WideFinish finish{streams_.As<float>(), Read(x_), Read(shortcut_), Factors(), nullptr, nullptr, {}};
      if (kind == 'M' || kind == '*') {
        const bool next = i + 1 < kPattern.size() && kPattern[i + 1] == 'E';
        Mix(mixers_[mixer], int(mixer) % kBanks, m, next ? moe : -1, experts, hop);
        ++mixer;
      } else if (kind == 'E') {
        const auto& p = pairs_[pair++];
        Panels(m, [&](int r, int n) {
          overlap_.WithProjection(&p.w1, x + size_t(r) * kWidth, shared + size_t(r) * kInner, n, [] {});
        });
        gpu::MixNorm<<<m*(kInner / k_norm), k_norm>>>(nullptr, nullptr, nullptr, nullptr, 0, shared, nullptr);
        Launched();
        const float* mixture = mixture_.As<float>();
        if (experts) {
          experts->Finish(hop, mixture_.As<float>(), m);
          if (sums) sums->Add(moe, mixture, m, DecodePath(m));
        }
        Panels(m, [&](int r, int n) {
          const gpu::Projection up{ups_[moe], routed_.As<float>() + size_t(r) * kWidth};
          const float* const in = shared + size_t(r) * kInner;
          const float* const mixed = mixture + size_t(r) * kLatent;
          float* const out = update + size_t(r) * kWidth;
          if (n == 1) gpu::ProjectTrunkUp(p.w2, in, out, mixed, up);
          else overlap_.WithProjection(&p.w2, in, out, n, [&] { gpu::ProjectPair<5>(nullptr, {}, mixed, up, n); });
        });
        gpu::FinishWide<true>(update, routed_.As<float>(), m, finish);
        Launched();
        ++moe;
      } else {
        const auto& p = pairs_[pair++];
        overlap_.Run([&](hipStream_t stream) {
          trunk::ProjectActivated(p.w1, x, prepared, m, stream);
          trunk::Project(p.w2, prepared, update, m, 0, nullptr, nullptr, true, stream);
        });
        gpu::FinishWide<false>(update, nullptr, m, finish);
        Launched();
      }
    }
  }

  // One mixer. `moe`: the expert group of the next layer, whose routes and expert rows this layer makes, or -1.
  void Mix(const Mixer& w, int layer, int m, int moe, SplitExperts* experts, split::Hop& hop) {
    const trunk::GdpInput input{&w.q, &w.key, &w.value, &w.gate};
    Panels(m, [&](int r, int n) {
      const float* const x = x_.As<float>() + size_t(r) * kWidth;
      gpu::InputGrid grid{x, x, shortcut_.As<float>() + size_t(r) * kWidth, {}, {}, {},
                          {w.logits, logits_.As<float>() + size_t(r) * k::kGdpLogits}, {}, {}};
      if (moe >= 0) {
        grid.gate = {gates_[moe], routing_.As<float>() + size_t(r) * kExperts};
        grid.down = {downs_[moe], down_.As<float>() + size_t(r) * kLatent};
      }
      float* const qkv = qkv_.As<float>() + size_t(r) * k::kGdpInput;
      if (n == 1) input.Launch<1>(x, qkv, nullptr, gpu::GdpExtras{grid});
      else overlap_.Run([&](hipStream_t stream) { input.ProjectInto(x, qkv, n, true, stream); },
                        [&] { gpu::ProjectInput<4, 8>(grid, n); });
    });
    const int t = std::max(moe, 0) % kTemplates;
    const gpu::Routing route{{ids_.As<int>(), weights_.As<float>(), in_.Logits(t), in_.bias.As<float>()}, in_.Down(t)};
    if (moe < 0) {
      Scan<gpu::Routing>(m, layer, nullptr);
    } else if (m > gpu::kFusedRows) {
      Scan<gpu::Routing>(m, layer, nullptr);
      gpu::RouteAndPrepare(route.router.ids, route.router.weights, route.router.logits, route.router.bias, route.down, m);
      if (experts) {
        hop = experts->Open();
        experts->Send(hop, route.router.ids, route.router.weights, route.down, m);
        experts->Run(hop, moe, m, ExpertMode::kBatched);
      }
    } else if (experts) {
      hop = experts->Open();
      const gpu::SplitRouting remote = experts->Route(hop, route, m);
      Scan(m, layer, &remote);
      experts->Run(hop, moe, m, ExpertMode::kFused);
    } else {
      Scan(m, layer, &route);
    }
    Panels(m, [&](int r, int n) {
      overlap_.WithProjection(&w.out, heads_.As<float>() + size_t(r) * k::kGdpOutput, update_.As<float>() + size_t(r) * kWidth,
                              n, [] {});
    });
  }

  void PromptPass(int m, SplitExperts* experts, const Sums* sums) {
    namespace nw = k::native_wide;
    size_t mixer = 0, pair = 0;
    int moe = 0;
    std::optional<SplitExperts::Prompt> prompt;
    nw::HeldUpdate held{};
    auto* const streams = streams_.As<uint16_t>();
    auto* const update = update_.As<uint16_t>();
    auto* const mixed = update + size_t(m) * kWidth;  // the update of a mixer, beside that of an MoE or dense layer
    auto* const x = x_.As<uint16_t>();
    auto* const up_tile = more_tiles_.As<uint16_t>();
    auto* const first_tile = up_tile + size_t(kWidth) * kLatent;
    auto* const second_tile = first_tile + size_t(kInner) * kWidth;
    for (size_t i = 0; i < kPattern.size(); ++i) {
      const char kind = kPattern[i];
      const bool after_moe = i && kPattern[i - 1] == 'E';
      const uint16_t* const extra = after_moe ? routed_.As<uint16_t>() : nullptr;
      if (kind == 'M' || kind == '*') {
        if (i) {
          const uint16_t* const source = kind == '*' ? mixed : update;
          if (held.update)
            HIP_OK(nw::ApplyWideTwoUpdates(nullptr, m, streams, Read(x_), Read(shortcut_), source, extra, Factors(), held));
          else
            HIP_OK((nw::ApplyWideBf16<true, 2>(nullptr, m, streams, Read(x_), Read(shortcut_), source, extra, Factors())));
          held = {};
        }
        if (i + 1 < kPattern.size() && kPattern[i + 1] == 'E') Send(m, moe, i > 0, experts, prompt);
        MixPrompt(mixers_[mixer], int(mixer) % kBanks, m, mixed);
        ++mixer;
        continue;
      }
      if (i + 1 < kPattern.size() && kPattern[i + 1] == 'M') {
        HIP_OK(nw::ApplyWideHoldPanel(nullptr, m, streams, Read(x_), mixed, Factors()));
        held = {mixed, Factors()};
      } else {
        HIP_OK((nw::ApplyWideSinglePanel<true, true, 2, 2>(nullptr, m, streams, Read(x_), mixed, nullptr, Factors())));
      }
      const auto& p = pairs_[pair++];
      if (kind == '-') {
        for (int r = 0; r < m; r += kPairRows) {
          const int n = std::min(kPairRows, m - r);
          HIP_OK(nw::ProjectMx8DensePairPrepared(p.mx1, p.mx2, x + size_t(r) * kWidth, update + size_t(r) * kWidth, true, n,
                                                 shared_.As<uint16_t>(), tiles_.As<uint16_t>(), tiles_.As<uint16_t>(),
                                                 activation_.As<uint16_t>()));
        }
        continue;
      }
      overlap_.Run([&](hipStream_t stream) {
        HIP_OK(k::native_prefill::ExpandQ8(ups_[moe], up_tile, stream));
        HIP_OK(k::native_prefill::ExpandMx8(p.mx1, first_tile, stream));
        HIP_OK(k::native_prefill::ExpandMx8(p.mx2, second_tile, stream));
      });
      HIP_OK(nw::ProjectMx8DensePairPrepared(p.mx1, p.mx2, x, update, true, m, shared_.As<uint16_t>(), first_tile,
                                             second_tile, activation_.As<uint16_t>(), true, true));
      const uint16_t* mixture = mixture_.As<uint16_t>();
      if (experts) {
        experts->FinishPrompt(*prompt);
        prompt.reset();
        mixture = static_cast<const uint16_t*>(experts->PromptStage().mixture);
        if (sums) sums->Add(moe, mixture, m, Path::kLongPanel);
      }
      HIP_OK(k::native_tile::MultiplyBf16(mixture, up_tile, routed_.As<uint16_t>(), kWidth, kLatent, m));
      ++moe;
    }
  }

  void Send(int m, int moe, bool has_shortcut, SplitExperts* experts, std::optional<SplitExperts::Prompt>& prompt) {
    const uint16_t* const in = (has_shortcut ? shortcut_ : x_).As<uint16_t>();
    auto* const tiles = tiles_.As<uint16_t>();
    HIP_OK(k::native_prefill::ExpandQ8Panel(downs_[moe], tiles));
    HIP_OK(k::native_prefill::ExpandQ8Panel(gates_[moe], tiles + size_t(kLatent) * kWidth));
    HIP_OK(k::native_tile::MultiplyDownGate(in, tiles, down_.As<float>(), routing_.As<float>(), m));
    if (experts) {
      const auto stage = experts->PromptStage();
      Route(in_, moe % kTemplates, m, Path::kLongPanel, stage.ids, stage.weights, stage.rows);
      prompt = experts->SendPrompt(moe, m, PromptForm::kLongPanel);
    } else {
      Route(in_, moe % kTemplates, m, Path::kLongPanel, ids_.As<int>(), weights_.As<float>(), rows_.Data());
    }
  }

  void MixPrompt(const Mixer& w, int layer, int m, uint16_t* out) {
    auto* const tiles = tiles_.As<uint16_t>();
    auto* const out_tile = more_tiles_.As<uint16_t>();
    HIP_OK(k::native_prefill::ExpandQ8(w.wide, tiles));
    const k::GdpRows io{qkv_.As<float>(), logits_.As<float>(), heads_.As<float>(), k::kGdpInput, k::kGdpLogits,
                        k::kGdpOutput, true};
    auto* const live = live_.As<float>() + size_t(layer) * k::kGdpLiveFloats;
    for (int r = 0; r < m; r += Layout::kRecChunk) {
      const int n = std::min(int(Layout::kRecChunk), m - r);
      const bool last = r + n == m;
      const uint16_t* const in = x_.As<uint16_t>() + size_t(r) * kWidth;
      HIP_OK((k::native_tile::Launch<k::native_tile::Out::kBf16>(in, tiles, qkv_.As<uint16_t>(), k::kGdpInput, kWidth, n)));
      const auto scan = [&] {
        HIP_OK(k::g64::ProjectLogits(w.logits, in, logits_.As<float>(), n));
        HIP_OK(k::native_scan::LaunchScanRing<true>(nullptr, n, Params(), io, prepared_.As<uint16_t>(),
                                                    {live, live + k::kGdpMatrix}, heads_.As<float>(), r, last));
      };
      if (last)
        overlap_.Run([&](hipStream_t stream) { HIP_OK(k::native_prefill::ExpandQ8(w.wide_out, out_tile, stream)); }, scan);
      else scan();
    }
    HIP_OK(k::native_tile::MultiplyBf16(prepared_.As<uint16_t>(), out_tile, out, kWidth, k::kGdpOutput, m));
  }

  static constexpr int k_norm = vector_ops::kNormThreads;
  const Inputs& in_;
  size_t next_ = 0;
  DeviceMemory pool_, half_in_, half_out_, scales_, exponents_, quarter_, ones_, zeros_, minus_, trunk_;
  DeviceMemory live_, saved_, windows_, streams_, first_, x_, shortcut_, update_, routed_, qkv_, logits_, heads_, prepared_;
  DeviceMemory routing_, down_, shared_, tiles_, more_tiles_, activation_, table_, ids_, weights_, rows_, mixture_;
  std::vector<Mixer> mixers_;
  std::vector<Pair> pairs_;
  std::vector<k::g64::Matrix> gates_, downs_, ups_;
  trunk::Overlap overlap_;
};

// ---- Checks.

template <class T>
bool Same(const char* what, const std::vector<T>& got, const std::vector<T>& expected) {
  if (got.size() == expected.size() && !std::memcmp(got.data(), expected.data(), got.size() * sizeof(T))) return true;
  size_t at = 0, wrong = 0;
  for (size_t i = got.size(); i-- > 0;)
    if (std::memcmp(&got[i], &expected[i], sizeof(T))) at = i, ++wrong;
  std::printf("FAIL %s: %zu of %zu values differ, the first at %zu\n", what, wrong, got.size(), at);
  ++failures;
  return false;
}

struct Bench {
  int experts;
  ExpertBank bank;
  Inputs card, remote;
  Reference reference;
  Bench(int experts, int rows, unsigned dead)
      : experts(experts), bank(experts, dead), card(0, rows), remote(experts, rows), reference(experts, rows) {}
};

// One hop of `m` rows through SplitExperts against the integrated launches on the experts' device.
void CheckHop(const Bench& b, split::Runtime& runtime, SplitExperts& experts, Path path, int m, int g, bool publish) {
  const int t = g % kTemplates;
  const std::string name = std::string(kPathName[int(path)]) + ", " + std::to_string(m) + " rows" + (publish ? ", published" : "");
  runtime.OnExperts([&] {
    b.reference.RouteAll(b.remote, m, path);
    b.reference.Run(b.bank.Tables(), g, m, path);
    HIP_OK(hipStreamSynchronize(nullptr));
  });
  const auto expected = Get(b.experts, b.reference.Mixture(), MixtureBytes(path, m));

  const size_t row_bytes = path == Path::kLongPanel ? kLatent * 2 : kLatent * 4;
  const DeviceMemory ids(0, size_t(m) * kTop * 4, true), weights(0, size_t(m) * kTop * 4), rows(0, m * row_bytes);
  const DeviceMemory mixture(0, MixtureBytes(path, m));
  std::vector<uint8_t> got;
  if (path == Path::kFused || path == Path::kBatched) {
    HIP_OK(hipMemsetAsync(mixture.Data(), 0xa5, mixture.Bytes(), nullptr));
    const split::Hop hop = experts.Open();
    if (publish) {
      HIP_OK(hipMemcpyAsync(rows.Data(), b.card.Down(t), rows.Bytes(), hipMemcpyDeviceToDevice, nullptr));
      RouteOnly<<<m, 512>>>(experts.Route(
          hop, {{ids.As<int>(), weights.As<float>(), b.card.Logits(t), b.card.bias.As<float>()}, rows.As<float>()}, m));
      Launched();
    } else {
      Route(b.card, t, m, path, ids.As<int>(), weights.As<float>(), rows.Data());
      experts.Send(hop, ids.As<int>(), weights.As<float>(), rows.As<float>(), m);
    }
    experts.Run(hop, g, m, path == Path::kFused ? ExpertMode::kFused : ExpertMode::kBatched);
    experts.Finish(hop, mixture.As<float>(), m);
    HIP_OK(hipStreamSynchronize(nullptr));
    runtime.Check();
    got = Get(0, mixture.Data(), mixture.Bytes());
  } else {
    const auto stage = experts.PromptStage();
    HIP_OK(hipMemsetAsync(const_cast<void*>(stage.mixture), 0xa5, MixtureBytes(path, m), nullptr));
    Route(b.card, t, m, path, stage.ids, stage.weights, stage.rows);
    HIP_OK(hipMemcpyAsync(ids.Data(), stage.ids, ids.Bytes(), hipMemcpyDeviceToDevice, nullptr));
    HIP_OK(hipMemcpyAsync(weights.Data(), stage.weights, weights.Bytes(), hipMemcpyDeviceToDevice, nullptr));
    HIP_OK(hipMemcpyAsync(rows.Data(), stage.rows, rows.Bytes(), hipMemcpyDeviceToDevice, nullptr));
    auto prompt = experts.SendPrompt(g, m, Form(path));
    experts.FinishPrompt(prompt);
    HIP_OK(hipStreamSynchronize(nullptr));
    runtime.Check();
    got = Get(0, static_cast<const uint8_t*>(stage.mixture), MixtureBytes(path, m));
  }
  // The routes of the two chips first: if they differ, the mixture must differ as well.
  bool ok = Same((name + ": ids").c_str(), Get(0, ids.As<int>(), size_t(m) * kTop),
                 Get(b.experts, b.reference.Ids(t), size_t(m) * kTop));
  ok &= Same((name + ": weights").c_str(), Get(0, weights.As<uint32_t>(), size_t(m) * kTop),
             Get(b.experts, reinterpret_cast<const uint32_t*>(b.reference.Weights(t)), size_t(m) * kTop));
  ok &= Same((name + ": rows").c_str(), Get(0, rows.Data(), rows.Bytes()),
             Get(b.experts, const_cast<const uint8_t*>(b.reference.Rows(t)), rows.Bytes()));
  ok &= Same((name + ": mixture").c_str(), got, expected);
  if (ok) std::printf("PASS %s\n", name.c_str());
}

void CheckRefusal(const char* what, const std::function<void()>& f) {
  try {
    f();
  } catch (const std::logic_error&) {
    std::printf("PASS refused: %s\n", what);
    return;
  }
  std::printf("FAIL not refused: %s\n", what);
  ++failures;
}

void Checks(const Bench& b, split::Runtime& runtime, SplitExperts& experts, bool all) {
  int g = 0;
  const auto run = [&](Path path, std::initializer_list<int> rows, bool publish = false) {
    for (const int m : rows)
      if (m <= b.card.rows) CheckHop(b, runtime, experts, path, m, g++ % kMoe, publish);
  };
  if (all) {
    run(Path::kFused, {1, 2, 3, 4, 5, 6, 8, 9, 16}, true);
    run(Path::kFused, {1, 4, 7, 16});
    run(Path::kBatched, {1, 4, 5, 16, 17, 32});
    run(Path::kRows, {1, 5, 8, 100});
    run(Path::kShortPanel, {9, 64, 129, 1024});
  }
  // From 2,049 rows a pass can have two parts. Each part must give the bits that the whole pass gives.
  run(Path::kLongPanel, {1025, 2048, 2300, 4096, 5000, 16384});
  if (!all) return;
  CheckRefusal("a long prompt form for a short pass", [&] { experts.SendPrompt(0, 1024, PromptForm::kLongPanel); });
  CheckRefusal("a group that does not exist", [&] { experts.SendPrompt(kMoe, 64, PromptForm::kShortPanel); });
  CheckRefusal("the end of a prompt hop that is not open", [&] {
    SplitExperts::Prompt none{};
    experts.FinishPrompt(none);
  });
  CheckRefusal("33 decode rows", [&] { experts.Send({}, b.reference.Ids(0), b.reference.Weights(0), b.card.Down(0), 33); });
  // A refused call opens nothing: the next hop works.
  run(Path::kFused, {2}, true);
}

// ---- Speed.

constexpr std::array kSizes{1, 2, 4, 16, 32, 16384};
struct Row {
  double experts = 0, dense = 0, dense_integrated = 0, serial = 0, overlapped = 0, one_part = 0;
  std::vector<unsigned long long> sums;
  Launches card, remote;
};

double TimedPass(Dense& dense, int m, split::Runtime* runtime, SplitExperts* experts, const Sums* sums) {
  if (sums) sums->Clear();
  HIP_OK(hipStreamSynchronize(nullptr));
  return Milliseconds([&] {
    dense.Pass(m, experts, sums);
    HIP_OK(hipStreamSynchronize(nullptr));
    if (runtime) runtime->Check();
  });
}

int Passes(int m) { return m > kSplitDecodeRows ? 2 : 20; }  // of two, the slower one
int Warm(int m) { return m > kSplitDecodeRows ? 1 : 3; }
Path LoopPath(int m) { return m > kSplitDecodeRows ? Path::kLongPanel : DecodePath(m); }

void MeasureExperts(const Bench& b, const Sums& sums, int m, Row& row) {
  const split::DeviceScope scope(b.experts);
  const auto tables = b.bank.Tables();
  b.reference.RouteAll(b.remote, m, LoopPath(m));
  HIP_OK(hipStreamSynchronize(nullptr));
  row.experts = Median(Warm(m), Passes(m), [&] {
    sums.Clear();
    HIP_OK(hipStreamSynchronize(nullptr));
    return Milliseconds([&] {
      for (int g = 0; g < kMoe; ++g) {
        b.reference.Run(tables, g, m, LoopPath(m));
        sums.Add(g, b.reference.Mixture(), m, LoopPath(m));
      }
      HIP_OK(hipStreamSynchronize(nullptr));
    });
  });
  row.sums = sums.Values();
}

double MeasureSplit(Dense& dense, split::Runtime& runtime, SplitExperts& experts, const Sums& sums, int m, Row& row,
                    const char* how) {
  const double ms = Median(Warm(m), Passes(m), [&] {
    launches = {};
    const double pass = TimedPass(dense, m, &runtime, &experts, &sums);
    // Without the sums, which are not part of a pass.
    row.card = {launches[0].launches - kMoe, launches[0].blocks - long(kMoe) * m};
    if (!runtime.Loopback()) row.remote = launches[runtime.Experts()];
    const auto got = sums.Values();
    if (got != row.sums) {
      const size_t at = std::mismatch(got.begin(), got.end(), row.sums.begin()).first - got.begin();
      const size_t stride = got.size() / kMoe;
      std::printf("FAIL %s pass of %d rows: wrong mixture, first in expert layer %zu, row %zu\n", how, m, at / stride,
                  at % stride);
      ++failures;
    }
    return pass;
  });
  std::printf("  %-10s %6d rows  %9.2f ms\n", how, m, ms);
  std::fflush(stdout);
  return ms;
}

struct Arguments {
  std::string mode = "1";
  bool checks = true, speed = true;
  unsigned dead = 75;
};

Arguments Parse(int argc, char** argv) {
  Arguments a;
  for (int i = 1; i < argc; ++i) {
    const std::string_view s = argv[i];
    if (s == "1" || s == "loopback") a.mode = s;
    else if (s == "checks") a.speed = false;
    else if (s == "speed") a.checks = false;
    else if (s == "all") a.checks = a.speed = true;
    else if (s.starts_with("dead=") && s.size() > 5 && s.find_first_not_of("0123456789", 5) == s.npos)
      a.dead = unsigned(std::min(std::atoi(argv[i] + 5), 100));
    else throw std::invalid_argument("usage: nemochonk_split_loop_gpu [1|loopback] [checks|speed|all] [dead=PERCENT]");
  }
  return a;
}

std::unique_ptr<split::Runtime> Open(const std::string& text) {
  setenv("CRUCIBLE_SPLIT", text.c_str(), 1);
  auto runtime = split::Runtime::Open();
  if (!runtime) throw std::runtime_error("CRUCIBLE_SPLIT=" + text + " opened no runtime");
  return runtime;
}

int Main(int argc, char** argv) {
  const Arguments args = Parse(argc, argv);
  int device = 0;
  {
    const auto runtime = Open(args.mode);
    device = runtime->Experts();
    // The memory of this test beside SplitExperts, rounded up. It refuses before it takes any from a resident model.
    auto needs = SplitExperts::Needs(kChunk, kMaxPromptParts);
    needs.push_back({"test inputs and dense half", true, args.speed ? 4ull << 30 : 1ull << 30});
    needs.push_back({"test experts and reference", false, args.speed && !runtime->Loopback() ? 6ull << 30 : 2ull << 30});
    if (runtime->Loopback())
      for (auto& n : needs) n.card = true;
    const std::string refusal = split::BudgetRefusal(
        needs, {split::FreeBytes(0), runtime->Loopback() ? 0 : split::FreeBytes(device), 1ull << 30,
                runtime->Loopback() ? 0 : 8ull << 30});
    if (!refusal.empty()) throw std::runtime_error(refusal);
  }
  const Bench bench(device, kChunk, args.dead);
  std::array<Row, kSizes.size()> rows;
  std::unique_ptr<Dense> dense;
  std::optional<Sums> card_sums;

  if (args.speed) {
    {
      const Sums sums(device, kChunk);
      for (size_t i = 0; i < kSizes.size(); ++i) MeasureExperts(bench, sums, kSizes[i], rows[i]);
    }
    dense = std::make_unique<Dense>(0, bench.card, true);
    card_sums.emplace(0, kChunk);
    for (size_t i = 0; i < kSizes.size(); ++i)
      rows[i].dense = Median(Warm(kSizes[i]), Passes(kSizes[i]), [&] { return TimedPass(*dense, kSizes[i], nullptr, nullptr, nullptr); });
    if (device != 0) {
      const split::DeviceScope scope(device);
      Dense other(device, bench.remote, true);
      for (size_t i = 0; i < kSizes.size(); ++i)
        rows[i].dense_integrated =
            Median(Warm(kSizes[i]), Passes(kSizes[i]), [&] { return TimedPass(other, kSizes[i], nullptr, nullptr, nullptr); });
    }
  }

  for (const char* keys : {",chunks=2", ",chunks=1", ",serial,chunks=2"}) {
    const std::string text = args.mode + keys;
    const bool serial = std::string_view(keys).starts_with(",serial"), two = std::string_view(keys).ends_with("2");
    const auto runtime = Open(text);
    SplitExperts experts(*runtime, bench.bank.Tables(), kChunk);
    std::printf("CRUCIBLE_SPLIT=%s\n", text.c_str());
    if (args.checks) Checks(bench, *runtime, experts, two && !serial);
    if (!args.speed) continue;
    for (size_t i = 0; i < kSizes.size(); ++i) {
      const int m = kSizes[i];
      if (!two && m <= kSplitDecodeRows) continue;
      const double ms = MeasureSplit(*dense, *runtime, experts, *card_sums, m, rows[i], serial ? "serial" : "overlapped");
      (serial ? rows[i].serial : two ? rows[i].overlapped : rows[i].one_part) = ms;
    }
  }

  bool slow = false;
  if (args.speed) {
    std::printf("\n28 expert layers, dead=%u. Milliseconds of one pass, median.\n", args.dead);
    std::puts("   rows   experts  dense card  dense iGPU    serial  overlapped  one part   card launches/blocks   experts'");
    for (size_t i = 0; i < kSizes.size(); ++i) {
      const Row& r = rows[i];
      std::printf("%7d %9.2f %11.2f %11.2f %9.2f %11.2f %9.2f   %6ld/%-9ld %6ld/%ld\n", kSizes[i], r.experts, r.dense,
                  r.dense_integrated, r.serial, r.overlapped, r.one_part, r.card.launches, r.card.blocks, r.remote.launches,
                  r.remote.blocks);
    }
    std::puts("Integrated engine, measured: whole decode pass 16.3, 20.4 and 22.9 ms at 1, 2 and 4 rows; 16,384 rows:");
    std::puts("experts 1,650 to 1,669 ms, dense half 3,697 to 3,948 ms. A dense iGPU time below that makes the pass");
    std::puts("times here optimistic by the same factor, unless the experts are the longer half.");
    if (args.mode == "1") {
      const auto gate = [&](int m, double limit) {
        const double ms = rows[std::find(kSizes.begin(), kSizes.end(), m) - kSizes.begin()].overlapped;
        const bool ok = ms <= limit;
        slow |= !ok;
        std::printf("G-B %s: %d rows %.2f ms, limit %.0f ms\n", ok ? "PASS" : "MISS", m, ms, limit);
      };
      gate(1, 12);
      gate(16384, 3400);
    }
  }
  if (failures) {
    std::printf("FAIL: %d wrong results\n", failures);
    return 1;
  }
  std::puts(slow ? "exact, but above a limit" : "PASS");
  return slow ? 2 : 0;
}
}  // namespace crucible::nemochonk::split_loop

int main(int argc, char** argv) {
  try {
    return crucible::nemochonk::split_loop::Main(argc, argv);
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
  }
}
