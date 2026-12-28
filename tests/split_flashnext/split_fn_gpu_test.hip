// GPU test of the Flash-Next split without a model (step 1 of the plan): the hops of SplitExperts against the CPU, the
// lanes of a prompt launch with routes that differ per lane, the real MoE launches on both devices with random tiles,
// and a synthetic 48-layer decode loop with its two time gates.
//
//   HIP_VISIBLE_DEVICES=1,0 CRUCIBLE_SPLIT=1 split_fn_gpu_test          card + integrated GPU, time gates on
//   HIP_VISIBLE_DEVICES=0 CRUCIBLE_SPLIT=loopback split_fn_gpu_test     one device, exact comparisons only
//   options: --only decode,prompt,lanes,moe,loop   --passes N (timed passes of the loop, default 30)
//
// Loopback must match the integrated launches bit for bit. On two chips the MoE result is compared bit for bit too, but
// a difference below kChipTolerance is reported and passes: the two chips run different code objects.
//
// The loop has 48 Gated DeltaNet layers. The model has 36 of them and 12 QSA layers, and also the PLE and the head, so
// its dense time is a lower bound of the real one; the truncated and the full model give the real one.
// Built with the kernel objects of the engine (cmake/split_flashnext.cmake); not a ctest, it needs a GPU window.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "../../engine/gfx1151/common.h"
#include "../../engine/model/flashnext/geometry.h"
#include "../../engine/exl3/decode_split.h"
#include "../../engine/exl3/exl3_ring.h"
#include "../../engine/exl3/front6.h"
#include "../../engine/exl3/row_policy.h"
#include "../../engine/layers/dense_rows.h"
#include "../../engine/layers/gdn_rows.h"
#include "../../engine/layers/hc_int8.h"
#include "../../engine/layers/hc_wmma2.h"
#include "../../engine/layers/moe_rows.h"
#include "../../engine/layers/moe_sg.h"
#include "../../engine/layers/moe_sg_stage.h"
#include "../../engine/runtime/prefill_lanes.h"
#include "../../engine/runtime/split_experts.h"

namespace crucible {

// ---- A toy trunk layer for the lane test. The route depends on the data and on the row, so a lane that reads the rows
// of another lane gives other bits. Host and device run the same functions; every step is one rounding.

constexpr int kToyKeyScale = 4096;

__host__ __device__ inline float ToyMix(float a, float b, float c, float d) {
  const float s = ((a + b) + c) + d;
  return s * 0.25f;
}
__host__ __device__ inline int ToyKey(float x0) {
  const float a = fabsf(x0) * float(kToyKeyScale);
  return a < 1e9f ? int(a) & (kExperts - 1) : 0;
}
__host__ __device__ inline int ToyId(int key, int j, int row, int layer) {
  return (key + 53 * j + 7 * row + 29 * layer) & (kExperts - 1);
}
__host__ __device__ inline float ToyWeight(int key, int j, int layer) {
  return float(1 + ((key + 3 * j + layer) & 7)) * 0.0625f;
}
__host__ __device__ inline float ToyGate(int s, int row, int layer) {
  return float(2 * (s + 1) - ((row + layer) & 3)) * 0.0625f;
}
__host__ __device__ inline float ToyExpert(float x, float w, int id) {
  const float bias = float(id) * (1.f / 4096.f);  // exact
  return fmaf(x, w, bias);
}

// One block per row. `row0` is the launch row of the lane's first row.
template <class Real>
__global__ void __launch_bounds__(256)
    ToyFrontKernel(const Real* __restrict__ H, int ldh, int row0, int layer, __half* __restrict__ xh,
                   int* __restrict__ sel, float* __restrict__ wts, float* __restrict__ post) {
  const int r = blockIdx.x, t = threadIdx.x;
  const Real* h = H + (size_t)r * ldh;
  const auto at = [&](int c) {
    return ToyMix(float(h[c]), float(h[kHidden + c]), float(h[2 * kHidden + c]), float(h[3 * kHidden + c]));
  };
  for (int c = t; c < kHidden; c += 256)
    xh[(size_t)r * kHidden + c] = __float2half_rn(ClampFp16Range(at(c)));
  if (t > kTopK) return;
  const int key = ToyKey(at(0));
  if (t < kTopK) sel[r * kTopK + t] = ToyId(key, t, row0 + r, layer);
  wts[r * (kTopK + 1) + t] = ToyWeight(key, t, layer);
  if (t < kStreams) post[r * kStreams + t] = ToyGate(t, row0 + r, layer);
}

__global__ void __launch_bounds__(256)
    ToyExpertsKernel(const __half* __restrict__ xh, const int* __restrict__ sel, const float* __restrict__ wts,
                     float* __restrict__ y) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < kHidden; c += 256)
    y[(size_t)r * kHidden + c] = ToyExpert(__half2float(xh[(size_t)r * kHidden + c]), wts[r * (kTopK + 1) + c % (kTopK + 1)],
                                           sel[r * kTopK + c % kTopK]);
}

}  // namespace crucible

namespace {

using namespace crucible;
using split::DeviceMemory;
using split::DeviceScope;

constexpr double kDenseGateMs = 12.0;  // dense half of 48 layers, one row
constexpr double kHopGateUs = 60.0;    // both ways of one layer
constexpr float kChipTolerance = 1e-5f;  // of the largest value
constexpr int kRoutedK = 4, kSharedK = 6, kDenseK = 6;  // widths of the pack that we serve
constexpr int kLaneRows = 4096;

int failures = 0;

void Report(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++failures;
}

template <class... A>
std::string Text(const char* format, A... args) {
  char line[512];
  std::snprintf(line, sizeof line, format, args...);
  return line;
}

double Now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Difference {
  std::size_t count = 0, first = 0;
  float largest = 0, scale = 0;
};
template <class T>
Difference Compare(const std::vector<T>& got, const std::vector<T>& want) {
  Difference d;
  if (got.size() != want.size()) return {got.size() + want.size(), 0, INFINITY, 0};
  for (std::size_t i = 0; i < got.size(); ++i) {
    const float w = float(want[i]), g = float(got[i]);
    if (std::isfinite(w)) d.scale = std::max(d.scale, std::fabs(w));
    if (std::memcmp(&got[i], &want[i], sizeof(T)) == 0) continue;
    if (!d.count++) d.first = i;
    const float off = std::fabs(g - w);
    d.largest = std::isfinite(off) ? std::max(d.largest, off) : INFINITY;
  }
  return d;
}
template <class T>
bool Same(const std::vector<T>& got, const std::vector<T>& want, const std::string& what) {
  const Difference d = Compare(got, want);
  if (d.count)
    std::printf("     %s: %zu of %zu differ, first at %zu (%.9g, want %.9g), largest %.3g\n", what.c_str(), d.count,
                got.size(), d.first, d.first < got.size() ? double(got[d.first]) : 0.0,
                d.first < want.size() ? double(want[d.first]) : 0.0, d.largest);
  return d.count == 0;
}

class Random {
 public:
  explicit Random(std::uint64_t seed) : rng_(seed) {}
  std::vector<float> Floats(std::size_t n, float low, float high) {
    std::uniform_real_distribution<float> u(low, high);
    std::vector<float> v(n);
    for (float& f : v) f = u(rng_);
    return v;
  }
  std::vector<_Float16> Halves(std::size_t n, float low, float high) {
    std::uniform_real_distribution<float> u(low, high);
    std::vector<_Float16> v(n);
    for (_Float16& f : v) f = static_cast<_Float16>(u(rng_));
    return v;
  }
  // +-[0.25, 1.25] * scale: the shape of an EXL3 sign and scale vector.
  std::vector<_Float16> Scales(std::size_t n, float scale) {
    std::uniform_real_distribution<float> u(0.25f, 1.25f);
    std::vector<_Float16> v(n);
    for (_Float16& f : v) f = static_cast<_Float16>((rng_() & 1 ? scale : -scale) * u(rng_));
    return v;
  }
  std::vector<int> Ids(std::size_t n, int below) {
    std::vector<int> v(n);
    for (int& i : v) i = int(rng_() % std::uint64_t(below));
    return v;
  }
  std::vector<std::uint32_t> Words(std::size_t n) {
    std::vector<std::uint32_t> v(n + n % 2);
    for (std::size_t i = 0; i < v.size(); i += 2) {
      const std::uint64_t w = rng_();
      std::memcpy(&v[i], &w, 8);
    }
    v.resize(n);
    return v;
  }

 private:
  std::mt19937_64 rng_;
};

// Memory of one check: freed together, after both devices are idle.
class Memory {
 public:
  explicit Memory(split::Runtime& rt) : rt_(rt) {}
  ~Memory() { rt_.Drain(); }
  template <class T>
  T* Zeros(int device, std::size_t n) {
    return blocks_.emplace_back(device, n * sizeof(T), true).template As<T>();
  }
  template <class T>
  T* Copy(int device, const std::vector<T>& host) {
    T* p = blocks_.emplace_back(device, host.size() * sizeof(T)).template As<T>();
    split::Upload(device, p, host.data(), host.size() * sizeof(T));
    return p;
  }

 private:
  split::Runtime& rt_;
  std::vector<DeviceMemory> blocks_;
};

template <class T>
void Put(int device, T* to, const std::vector<T>& host) {
  split::Upload(device, to, host.data(), host.size() * sizeof(T));
}
template <class T>
std::vector<T> Get(int device, const T* from, std::size_t n) {
  std::vector<T> host(n);
  split::Fetch(device, host.data(), from, n * sizeof(T));
  return host;
}
__half* AsHalf(_Float16* p) { return reinterpret_cast<__half*>(p); }
const _Float16* AsFloat16(const __half* p) { return reinterpret_cast<const _Float16*>(p); }

void Finish(split::Runtime& rt) {
  rt.Drain();
  rt.Check();
}

template <class F>
double MedianMs(split::Runtime& rt, int passes, F&& pass) {
  std::vector<double> ms;
  for (int i = 0; i < passes + 3; ++i) {
    rt.Drain();
    const double start = Now();
    pass();
    rt.Drain();
    if (i >= 3) ms.push_back((Now() - start) * 1e3);  // three warm-up passes
  }
  rt.Check();
  std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
  return ms[ms.size() / 2];
}

// ---- Decode hop: pack, unpack, inject.

void TestDecodeHop(split::Runtime& rt, SplitExperts& experts) {
  constexpr int kGuard = 1;
  Random random(11);
  Memory memory(rt);
  const int card = split::Runtime::Card(), other = rt.Experts();
  const MoeSide& side = experts.Side();
  float* x = memory.Zeros<float>(card, kPackedRows * kHidden);
  float* rlog = memory.Zeros<float>(card, kPackedRows * (kExperts + 1));
  float* post = memory.Zeros<float>(card, kPackedRows * kStreams);
  float* H = memory.Zeros<float>(card, (kPackedRows + kGuard) * kWide);
  std::string bad;
  for (int R = 1; R <= kPackedRows; ++R) {
    auto hx = random.Floats(std::size_t(R) * kHidden, -4.f, 4.f);
    hx[1] = 3e-6f, hx[2] = -0.f, hx[3] = 65000.f, hx[4] = 1e-9f;  // subnormal, signed zero, large, below the range
    const auto hlog = random.Floats(std::size_t(R) * (kExperts + 1), -9.f, 9.f);
    const auto hpost = random.Floats(std::size_t(R) * kStreams, -1.f, 1.f);
    const auto hy = random.Floats(std::size_t(R) * kHidden, -2.f, 2.f);
    const auto hH = random.Floats(std::size_t(R + kGuard) * kWide, -8.f, 8.f);
    Put(card, x, hx), Put(card, rlog, hlog), Put(card, post, hpost), Put(card, H, hH);
    const split::Hop hop = experts.DecodeOut(R, x, rlog);
    const auto got_x = Get(other, side.x, hx.size());
    const auto got_log = Get(other, side.rlog, hlog.size());
    Put(other, side.y, hy);
    experts.DecodeBack(hop, R);
    experts.DecodeInject(hop, R, post, H, kWide);
    const auto got_H = Get(card, H, hH.size());
    rt.Check();
    auto want_x = hx;
    for (float& v : want_x) v = float(static_cast<_Float16>(v));
    auto want_H = hH;  // the guard row must not change
    for (int r = 0; r < R; ++r)
      for (int s = 0; s < kStreams; ++s)
        for (int c = 0; c < kHidden; ++c) {
          float& h = want_H[std::size_t(r) * kWide + s * kHidden + c];
          h = std::fma(hpost[r * kStreams + s], hy[std::size_t(r) * kHidden + c], h);
        }
    const std::string rows = " R=" + std::to_string(R);
    if (!Same(got_x, want_x, "x" + rows) | !Same(got_log, hlog, "logits" + rows) | !Same(got_H, want_H, "H" + rows)) bad += rows;
  }
  Report(bad.empty(), "decode hop, 1..32 rows" + (bad.empty() ? "" : ":" + bad));

  for (int R : {1, 8, 32}) {
    constexpr int kHops = 100;
    const double ms = MedianMs(rt, 5, [&] {
      for (int i = 0; i < kHops; ++i) {
        const split::Hop hop = experts.DecodeOut(R, x, rlog);
        experts.DecodeBack(hop, R);
        experts.DecodeInject(hop, R, post, H, kWide);
      }
    });
    std::printf("     decode hop alone, R=%d: %.1f us both ways\n", R, ms * 1e3 / kHops);
  }
}

// ---- Prompt hop: staging, copy, inject.

template <class Real>
void PromptInjectOnHost(std::vector<Real>& H, int ldh, int rows, const std::vector<float>& post, const std::vector<float>& y) {
  for (int r = 0; r < rows; ++r)
    for (int s = 0; s < kStreams; ++s) {
      const float gate = post[std::size_t(r) * kStreams + s];
      Real* h = &H[std::size_t(r) * ldh + s * kHidden];
      const float* v = &y[std::size_t(r) * kHidden];
      for (int c = 0; c < kHidden; ++c) {
        const float sum = std::fma(gate, v[c], float(h[c]));
        if constexpr (sizeof(Real) == 2) h[c] = static_cast<Real>(ClampFp16Range(sum));
        else h[c] = sum;
      }
    }
}

template <class Real>
bool PromptHopCase(split::Runtime& rt, SplitExperts& experts, int rows, int ldh, std::uint64_t seed) {
  Random random(seed);
  Memory memory(rt);
  const int card = split::Runtime::Card(), other = rt.Experts();
  const MoeSide& side = experts.Side();
  const auto hx = random.Halves(std::size_t(rows) * kHidden, -4.f, 4.f);
  const auto hsel = random.Ids(std::size_t(rows) * kTopK, kExperts);
  const auto hwts = random.Floats(std::size_t(rows) * (kTopK + 1), 0.f, 1.f);
  const auto hpost = random.Floats(std::size_t(rows) * kStreams, -1.f, 1.f);
  auto hy = random.Floats(std::size_t(rows) * kHidden, -2.f, 2.f);
  hy[0] = 1e6f;  // the fp16 residual clamps
  const auto base = random.Floats(std::size_t(rows + 1) * ldh, -8.f, 8.f);
  std::vector<Real> want(base.begin(), base.end());
  Real* H = memory.Copy(card, want);
  _Float16* xh = memory.Copy(card, hx);
  int* sel = memory.Copy(card, hsel);
  float* wts = memory.Copy(card, hwts);
  float* post = memory.Copy(card, hpost);
  const split::Hop hop = experts.PromptOut(rows, AsHalf(xh), sel, wts);
  const auto got_sel = Get(other, side.sel, hsel.size());
  const auto got_wts = Get(other, side.wts, hwts.size());
  const auto got_x = Get(other, AsFloat16(side.xh), hx.size());
  Put(other, side.y, hy);
  experts.PromptBack(hop, rows);
  experts.PromptInject(hop, rows, post, H, ldh, sizeof(Real) == 2);
  const auto got = Get(card, H, want.size());
  rt.Check();
  PromptInjectOnHost(want, ldh, rows, hpost, hy);
  const std::string what = Text(" %d rows fp%d", rows, int(8 * sizeof(Real)));
  return Same(got_sel, hsel, "ids" + what) & Same(got_wts, hwts, "weights" + what) & Same(got_x, hx, "x" + what) &
         Same(got, want, "H" + what);
}

void TestPromptHop(split::Runtime& rt, SplitExperts& experts) {
  std::string bad;
  for (int rows : {1, 7, 8, 9, 32, 300, kLaneRows}) {
    // A bulk launch pads the row stride; a launch of 8 rows or fewer keeps the fp32 stacks.
    if (rows > 8 && !PromptHopCase<_Float16>(rt, experts, rows, kWide + 128, 100 + rows)) bad += Text(" %d/fp16", rows);
    if (!PromptHopCase<float>(rt, experts, rows, rows > 8 ? kWide + 128 : kWide, 200 + rows)) bad += Text(" %d/fp32", rows);
  }
  Report(bad.empty(), "prompt hop, 1..4096 rows" + (bad.empty() ? "" : ":" + bad));

  Memory memory(rt);
  const int card = split::Runtime::Card();
  const auto* xh = memory.Zeros<__half>(card, std::size_t(kLaneRows) * kHidden);
  const auto* sel = memory.Zeros<int>(card, std::size_t(kLaneRows) * kTopK);
  const auto* wts = memory.Zeros<float>(card, std::size_t(kLaneRows) * (kTopK + 1));
  const auto* post = memory.Zeros<float>(card, std::size_t(kLaneRows) * kStreams);
  auto* H = memory.Zeros<_Float16>(card, std::size_t(kLaneRows) * kWide);
  const double ms = MedianMs(rt, 5, [&] {
    const split::Hop hop = experts.PromptOut(kLaneRows, xh, sel, wts);
    experts.PromptBack(hop, kLaneRows);
    experts.PromptInject(hop, kLaneRows, post, H, kWide, true);
  });
  const double mb = kLaneRows * (4.0 * kTopK + 4.0 * (kTopK + 1) + 2.0 * kHidden + 4.0 * kHidden) / 1e6;
  std::printf("     prompt hop alone, %d rows: %.2f ms both ways, %.1f MB, %.2f GB/s\n", kLaneRows, ms, mb, mb / ms);
}

// ---- Lanes: the engine's step order with the toy layer, against one pass on the CPU.

template <class Real>
std::vector<Real> LanesOnHost(std::vector<Real> H, int ldh, int rows, int layers) {
  std::vector<float> x(kHidden);
  for (int l = 0; l < layers; ++l)
    for (int r = 0; r < rows; ++r) {
      Real* h = &H[std::size_t(r) * ldh];
      for (int c = 0; c < kHidden; ++c)
        x[c] = ToyMix(float(h[c]), float(h[kHidden + c]), float(h[2 * kHidden + c]), float(h[3 * kHidden + c]));
      const int key = ToyKey(x[0]);
      for (int c = 0; c < kHidden; ++c) {
        const float xc = float(static_cast<_Float16>(ClampFp16Range(x[c])));
        const float y = ToyExpert(xc, ToyWeight(key, c % (kTopK + 1), l), ToyId(key, c % kTopK, r, l));
        for (int s = 0; s < kStreams; ++s) {
          Real& v = h[s * kHidden + c];
          const float sum = std::fma(ToyGate(s, r, l), y, float(v));
          if constexpr (sizeof(Real) == 2) v = static_cast<Real>(ClampFp16Range(sum));
          else v = sum;
        }
      }
    }
  return H;
}

template <class Real>
void TestLanesOf(split::Runtime& rt, SplitExperts& experts, const char* name) {
  constexpr int kToyLayers = 6, kToyLane = 512, kLdh = kWide + 128, kMost = kToyLane * kMaxPrefillLanes;
  Random random(31);
  Memory memory(rt);
  const int card = split::Runtime::Card();
  const MoeSide& side = experts.Side();
  const auto base = random.Floats(std::size_t(kMost) * kLdh, -1.f, 1.f);
  const std::vector<Real> start(base.begin(), base.end());
  const std::vector<Real> want = LanesOnHost(start, kLdh, kMost, kToyLayers);  // rows are independent of the cut
  Real* H = memory.Zeros<Real>(card, start.size());
  // One scratch for all lanes, as in the engine: the front of lane B overwrites what lane A sent.
  __half* xh = memory.Zeros<__half>(card, std::size_t(kToyLane) * kHidden);
  int* sel = memory.Zeros<int>(card, std::size_t(kToyLane) * kTopK);
  float* wts = memory.Zeros<float>(card, std::size_t(kToyLane) * (kTopK + 1));
  float* post = memory.Zeros<float>(card, std::size_t(kMost) * kStreams);
  PrefillLanes lanes;
  std::string bad;
  for (int count = 1; count <= experts.Lanes(); ++count)
    for (int tail : {9, kToyLane})
      for (int flush : {0, 2}) {
        const int rows = (count - 1) * kToyLane + tail;
        Put(card, H, start);
        lanes.Plan(rows, kToyLane, count);
        split::Hop open[kMaxPrefillLanes];
        const auto run = [&](std::span<const PrefillLanes::Step> steps) {
          for (const PrefillLanes::Step& s : steps) {
            const int n = lanes.Rows(s.lane), at = lanes.Offset(s.lane);
            Real* rows_of = H + std::size_t(at) * kLdh;
            float* post_of = post + std::size_t(at) * kStreams;
            if (s.kind == PrefillLanes::Kind::kInject) {
              experts.PromptInject(open[s.lane], n, post_of, rows_of, kLdh, sizeof(Real) == 2);
              continue;
            }
            ToyFrontKernel<Real><<<n, 256>>>(rows_of, kLdh, at, s.layer, xh, sel, wts, post_of);
            HIP_OK(hipGetLastError());
            open[s.lane] = experts.PromptOut(n, xh, sel, wts);
            rt.OnExperts([&] {
              ToyExpertsKernel<<<n, 256>>>(side.xh, side.sel, side.wts, side.y);
              HIP_OK(hipGetLastError());
            });
            experts.PromptBack(open[s.lane], n);
          }
        };
        for (int l = 0; l < kToyLayers; ++l) {
          if (flush && l % flush == flush - 1) run(lanes.Flush());
          run(lanes.Layer(l, true));
        }
        run(lanes.Flush());
        const auto got = Get(card, H, std::size_t(rows) * kLdh);
        rt.Check();
        const std::vector<Real> part(want.begin(), want.begin() + got.size());
        const std::string what = Text(" %d lanes, tail %d, flush %d", count, tail, flush);
        if (!Same(got, part, name + what)) bad += what + ";";
      }
  Report(bad.empty(), Text("lanes with their own routes, %s, 1..%d lanes", name, experts.Lanes()) + (bad.empty() ? "" : ":" + bad));
}

// ---- The real MoE launches with random tiles.

struct Matrix {
  std::uint32_t* tiles;
  _Float16 *suh, *svh;
};
std::size_t TileWords(int I, int O, int K) { return std::size_t(O / 16) * (I / 16) * TileDwords(K); }

// The same random experts on one device, and the job tables of the decode launches (Engine::BuildLayer).
class ExpertSet {
 public:
  static constexpr int kPool = 64;  // about 157 MB: more than the caches of both chips
  struct Host {
    std::vector<std::uint32_t> tiles[3];
    std::vector<_Float16> suh[3], svh[3];
  };
  static constexpr int In(int m) { return m == 2 ? kMoeInter : kHidden; }
  static constexpr int Out(int m) { return m == 2 ? kHidden : kMoeInter; }
  static Host Make(Random& random, int K) {
    Host h;
    for (int m = 0; m < 3; ++m) {
      h.tiles[m] = random.Words(TileWords(In(m), Out(m), K));
      h.suh[m] = random.Scales(In(m), 1.f);
      h.svh[m] = random.Scales(Out(m), 0.05f);
    }
    return h;
  }

  // The scratch of `like` with the same sizes on `device`; on the experts' device the side itself.
  ExpertSet(split::Runtime& rt, int device, const std::vector<Host>& pool, const Host& shared, const MoeSide& like, bool own)
      : device_(device), memory_(rt), partial_cap_(like.partial_cap), xh_cap_(like.xh_cap) {
    if (own) {
      const std::size_t jobs = MoeExpertJobs(kPackedRows);
      x = memory_.Zeros<float>(device, kPackedRows * kHidden);
      sel_ = memory_.Zeros<int>(device, kPackedRows * kTopK);
      wts_ = memory_.Zeros<float>(device, kPackedRows * (kTopK + 1));
      map_ = memory_.Zeros<int>(device, kPackedRows * kTopK);
      mapj_ = memory_.Zeros<int>(device, kPackedRows * kTopK);
      rowl_ = memory_.Zeros<int>(device, jobs * kMaxRows);
      done_ = memory_.Zeros<unsigned>(device, jobs);
      ctl_ = memory_.Zeros<unsigned>(device, kSgCtlWords);
      partial_ = memory_.Zeros<float>(device, partial_cap_);
      xh_ = memory_.Zeros<__half>(device, xh_cap_);
    } else {
      x = like.x, sel_ = like.sel, wts_ = like.wts, map_ = like.map, mapj_ = like.mapj, rowl_ = like.rowl;
      done_ = like.done, ctl_ = like.sg_ctl, partial_ = like.partial, xh_ = like.xh;
    }
    std::vector<ExpertPtrs> table(kExperts);
    std::vector<ExpertPtrs> on_device;
    for (const Host& h : pool) on_device.push_back(Load(h, kRoutedK));
    for (int e = 0; e < kExperts; ++e) table[e] = on_device[e * 7 % kPool];
    table_ = memory_.Copy(device, table);
    first_ = table[0];
    shared_ = Load(shared, kSharedK);
  }

  // post != nullptr: adds the MoE output into H, as the engine on one device. post == nullptr: stores y [R][kHidden].
  void Run(int R, const float* logits, const float* post, float* out) {
    const Jobs& jobs = JobsFor(R);
    const DeviceScope scope(device_);
    if (R <= kMoeSgStageMaxR) {
      LaunchMoeSgStageModeModular(R, kMoeB128Stage, kRoutedK, kSharedK,
                                  MoeSgStageArgs{jobs.gu, jobs.dn, logits, table_, post, out, ctl_});
    } else {
      MoeRouteKernel<<<R, kExperts>>>(logits, sel_, wts_);
      LaunchMoeRowsUniqueModular(sel_, R, table_, jobs.gu, jobs.dn, map_, mapj_, rowl_, done_);
      LaunchMoeRowsInSlotsModular(jobs.gu, map_, mapj_, R);
      LaunchMoeSgModeModular(std::min(R, kMaxRows), kMoeB128Stage, kRoutedK, kSharedK, jobs.gu, jobs.dn, ctl_, R);
      LaunchMoeRowsCombineModular(post == nullptr, jobs.dn, map_, mapj_, wts_, post, out, R);
    }
    HIP_OK(hipGetLastError());
  }

  float* x = nullptr;  // the fp32 rows that the launches read

 private:
  struct Jobs {
    int R;
    LinJob *gu, *dn;
  };
  ExpertPtrs Load(const Host& h, int K) {
    ExpertPtrs p{};
    for (int m = 0; m < 3; ++m) {
      p.tiles[m] = memory_.Copy(device_, h.tiles[m]);
      p.suh[m] = AsHalf(memory_.Copy(device_, h.suh[m]));
      p.svh[m] = AsHalf(memory_.Copy(device_, h.svh[m]));
      p.K[m] = K;
    }
    return p;
  }
  const Jobs& JobsFor(int R) {
    for (const Jobs& j : jobs_)
      if (j.R == R) return j;
    const int rows = std::min(R, kMaxRows), routed = R * kTopK;
    std::size_t partial = 0, xh = 0;
    std::vector<LinJob> gu, dn;
    const auto add = [&](std::vector<LinJob>& to, int job, int m) {
      const ExpertPtrs& e = job < routed ? first_ : shared_;  // the unique kernel moves the routed slots to their expert
      LinJob j{};
      j.tiles = e.tiles[m], j.suh = e.suh[m], j.svh = e.svh[m];
      j.src = m == 2 ? nullptr : x;
      j.partial = partial_ + partial, j.xh = xh_ + xh;
      j.cache_policy = 4;
      j.I = In(m), j.O = Out(m), j.K = e.K[m], j.S = 1, j.R = rows, j.lds = m == 2 ? 0 : kHidden, j.epi = kEpiStore;
      partial += std::size_t(rows) * j.O, xh += std::size_t(rows) * j.I;
      to.push_back(j);
    };
    for (int u = 0; u < MoeExpertJobs(R); ++u) add(gu, u, 0), add(gu, u, 1);
    for (int u = 0; u < MoeExpertJobs(R); ++u) add(dn, u, 2);
    if (partial > partial_cap_ || xh > xh_cap_) {
      std::printf("FAIL the expert scratch holds %zu partials and %zu inputs, R=%d needs %zu and %zu\n", partial_cap_,
                  xh_cap_, R, partial, xh);
      std::exit(1);
    }
    jobs_.push_back({R, memory_.Copy(device_, gu), memory_.Copy(device_, dn)});
    return jobs_.back();
  }

  int device_;
  Memory memory_;
  std::size_t partial_cap_, xh_cap_;
  int *sel_ = nullptr, *map_ = nullptr, *mapj_ = nullptr, *rowl_ = nullptr;
  float *wts_ = nullptr, *partial_ = nullptr;
  unsigned *done_ = nullptr, *ctl_ = nullptr;
  __half* xh_ = nullptr;
  ExpertPtrs* table_ = nullptr;
  ExpertPtrs first_{}, shared_{};
  std::vector<Jobs> jobs_;
};

// Equal bits, or on two chips a difference below kChipTolerance.
bool Close(split::Runtime& rt, const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
  const Difference d = Compare(got, want);
  if (!d.count) return true;
  Same(got, want, what);
  return !rt.Loopback() && d.largest <= kChipTolerance * d.scale;
}

void TestMoe(split::Runtime& rt, SplitExperts& experts, ExpertSet& on_card, ExpertSet& remote) {
  Random random(51);
  Memory memory(rt);
  const int card = split::Runtime::Card(), other = rt.Experts();
  const MoeSide& side = experts.Side();
  float* rlog = memory.Zeros<float>(card, kPackedRows * (kExperts + 1));
  float* post = memory.Zeros<float>(card, kPackedRows * kStreams);
  float* H = memory.Zeros<float>(card, kPackedRows * kWide);
  float* card_y = memory.Zeros<float>(card, kPackedRows * kHidden);
  std::string bad;
  for (int R : {1, 2, 3, 4, 5, 6, 8, 9, 16, 32})
    for (int ties = 0; ties < 2; ++ties) {
      auto hx = random.Floats(std::size_t(R) * kHidden, -0.75f, 0.75f);
      for (float& v : hx) v = float(static_cast<_Float16>(v));  // the HC read gives fp16-exact rows
      auto hlog = random.Floats(std::size_t(R) * (kExperts + 1), -4.f, 4.f);
      if (ties)  // equal winners: the order of ids decides, and rows share experts
        for (int r = 0; r < R; ++r)
          for (int e = 0; e < kTopK + 4; ++e) hlog[std::size_t(r) * (kExperts + 1) + (e * 13 + r) % kExperts] = 5.f;
      const auto hpost = random.Floats(std::size_t(R) * kStreams, -1.f, 1.f);
      const auto hH = random.Floats(std::size_t(R) * kWide, -1.f, 1.f);
      Put(card, on_card.x, hx), Put(card, rlog, hlog), Put(card, post, hpost), Put(card, H, hH);
      on_card.Run(R, rlog, post, H);
      const auto want = Get(card, H, hH.size());
      on_card.Run(R, rlog, nullptr, card_y);
      const auto want_y = Get(card, card_y, std::size_t(R) * kHidden);
      Put(card, H, hH);
      const split::Hop hop = experts.DecodeOut(R, on_card.x, rlog);
      remote.Run(R, side.rlog, nullptr, side.y);
      experts.DecodeBack(hop, R);
      experts.DecodeInject(hop, R, post, H, kWide);
      const auto got = Get(card, H, hH.size());
      const auto got_y = Get(other, side.y, want_y.size());
      rt.Check();
      const std::string what = Text(" R=%d%s", R, ties ? " ties" : "");
      const bool moved = Compare(want, hH).count > want.size() / 2;  // a launch that does nothing must not pass
      if (!moved) std::printf("     the integrated launch changed nothing:%s\n", what.c_str());
      if (!moved | !Close(rt, got_y, want_y, "y" + what) | !Close(rt, got, want, "H" + what)) bad += what;
    }
  Report(bad.empty(), "MoE launches on both devices" + (bad.empty() ? "" : ":" + bad));
}

// ---- The synthetic decode loop, one row.

class DenseTrunk {
 public:
  static constexpr int kDepth = 48;

  DenseTrunk(split::Runtime& rt, float* x, float* H)
      : memory_(rt), policy_(ResolveRowPolicy(1, kDenseK, kRoutedK)), x_(x), H_(H) {
    // Every layer has its own copy of one random layer: the bytes that it reads must not come from a cache.
    Random random(71);
    const auto fn = random.Halves(std::size_t(kRank + kStreams) * kWide, -0.04f, 0.04f);
    const auto up = random.Halves(std::size_t(kWide) * kRank, -0.04f, 0.04f);
    std::vector<std::uint8_t> fnq(Hc8Bytes(kRank + kStreams, kWide, kHc8FnGroup)), upq(Hc8Bytes(kWide, kRank, kHc8UpGroup));
    Hc8Quantize(fn.data(), kRank + kStreams, kWide, kHc8FnGroup, fnq.data(), nullptr);
    Hc8Quantize(up.data(), kWide, kRank, kHc8UpGroup, upq.data(), nullptr);
    const auto w1 = random.Floats(kWide, 0.95f, 1.05f);
    const auto router = random.Halves(std::size_t(kExperts + 1) * kHidden, -0.1f, 0.1f);
    const MatrixHost qkv(random, kHidden, kGdnQkvWidth), z(random, kHidden, kGdnValueWidth), o(random, kGdnValueWidth, kHidden);
    const auto ab = random.Halves(std::size_t(2) * kGdnHeads * kHidden, -0.05f, 0.05f);
    const auto conv = random.Floats(std::size_t(kGdnQkvWidth) * 4, -0.125f, 0.125f);
    const auto a_log = random.Floats(kGdnHeads, -2.5f, -1.5f), dt = random.Floats(kGdnHeads, -0.5f, 0.5f);
    const auto gamma = random.Floats(kGdnDim, 0.95f, 1.05f);

    HcScratch();
    qkv_ = Zeros<float>(kGdnQkvWidth), z_ = Zeros<float>(kGdnValueWidth);
    partial_ = Zeros<float>(std::size_t(kPartialSplits) * (kGdnQkvWidth + kGdnValueWidth));
    xh_ = Zeros<__half>(2 * std::size_t(kHidden) + kGdnValueWidth);
    post = Zeros<float>(kStreams);
    rlog_ = Zeros<float>(kExperts + 1);
    for (int l = 0; l < kDepth; ++l) {
      LayerOf t{};
      for (HcW8* hc : {&t.hca, &t.hcm}) hc->fn = Copy(fnq), hc->up = Copy(upq);
      t.w1 = Copy(w1);
      t.router = AsHalf(Copy(router));
      t.in = Build({JobOf(qkv, x_, qkv_, kEpiStore), JobOf(z, x_, z_, kEpiStore)});
      t.out = Build({JobOf(o, nullptr, H_, kEpiResidual)});
      t.gdn = GdnArgs{qkv_, z_, x_, AsHalf(Copy(ab)), Copy(conv), Copy(a_log), Copy(dt), Copy(gamma),
                      Zeros<float>(std::size_t(16) * kGdnQkvWidth), Zeros<float>(std::size_t(kGdnHeads) * kGdnDim * kGdnDim),
                      t.out.host[0].suh, t.out.host[0].xh, Zeros<float>(std::size_t(kGdnHeads) * kMaxRows * kPend), 0, 1, 0, 1};
      layers_.push_back(std::move(t));
    }
  }

  // The recurrent state back to its start, so that two runs of the loop can be compared.
  void Reset() {
    const DeviceScope scope(split::Runtime::Card());
    for (const LayerOf& t : layers_) {
      split::ZeroAndWait(t.gdn.hist, std::size_t(16) * kGdnQkvWidth * sizeof(float));
      split::ZeroAndWait(t.gdn.state, std::size_t(kGdnHeads) * kGdnDim * kGdnDim * sizeof(float));
      split::ZeroAndWait(t.gdn.pend, std::size_t(kGdnHeads) * kMaxRows * kPend * sizeof(float));
    }
    pos_ = 0;
  }
  // Attention half, HC read and router of one layer: the launches of Engine::BlockAttention and the head of BlockMoe at
  // R = 1. The logits of random weights could be non-finite, so nothing routes on them.
  void Layer(int l) {
    LayerOf& t = layers_[l];
    HcQ8Launch(kRank + kStreams, t.w1, H_, 1, x_, post, hc_, t.hca, false, false);
    RunGroup(t.in, true);
    GdnArgs a = t.gdn;
    a.pos0 = pos_;
    LaunchGdnCore(a, policy_.state);
    RunGroup(t.out, false);
    HcQ8Launch(kRank + kStreams, t.w1, H_, 1, x_, post, hc_, t.hcm, false, false);
    LaunchF16RouterSplit5(t.router, kExperts + 1, x_, kHidden, rlog_, kExperts + 1, 1);
  }
  void NextRow() { ++pos_; }
  std::size_t Bytes() const { return bytes_; }

  float* post = nullptr;

 private:
  static constexpr int kPartialSplits = 16, kItemBlocks = 8, kRingBlocks = 80;
  struct MatrixHost {
    MatrixHost(Random& random, int in, int out)
        : I(in), O(out), tiles(random.Words(TileWords(in, out, kDenseK))), suh(random.Scales(in, 1.f)), svh(random.Scales(out, 0.05f)) {}
    int I, O;
    std::vector<std::uint32_t> tiles;
    std::vector<_Float16> suh, svh;
  };
  struct Group {
    std::vector<LinJob> host;
    LinJob* jobs;
    GemvItem* items;
    int nitems;
    std::size_t lds;
  };
  struct LayerOf {
    HcW8 hca, hcm;
    float* w1;
    __half* router;
    Group in, out;
    GdnArgs gdn;
  };
  template <class T>
  T* Copy(const std::vector<T>& v) {
    bytes_ += v.size() * sizeof(T);
    return memory_.Copy(split::Runtime::Card(), v);
  }
  template <class T>
  T* Zeros(std::size_t n) {
    return memory_.Zeros<T>(split::Runtime::Card(), n);
  }
  void HcScratch() {
    const DeviceScope scope(split::Runtime::Card());
    hc_ = HcW2Alloc();
    hc_.hi_only = true;
  }
  LinJob JobOf(const MatrixHost& m, const float* src, float* dst, int epi) {
    LinJob j{};
    j.tiles = Copy(m.tiles), j.suh = AsHalf(Copy(m.suh)), j.svh = AsHalf(Copy(m.svh));
    j.src = src, j.dst = dst, j.aux = epi == kEpiResidual ? post : nullptr;
    j.I = m.I, j.O = m.O, j.K = kDenseK, j.S = 1, j.R = 1;
    j.lds = src ? kHidden : 0, j.ldd = epi == kEpiResidual ? 0 : m.O, j.epi = epi;
    return j;
  }
  // Engine::Build for a dense group in front tile order.
  Group Build(std::vector<LinJob> jobs) {
    std::vector<std::pair<int, int>> io;
    for (const LinJob& j : jobs) io.push_back({j.I, j.O});
    const std::vector<int> splits = DecodeSplits(io);
    std::vector<GemvItem> items;
    std::size_t partial = 0, xh = 0;
    int span = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
      LinJob& j = jobs[i];
      j.S = splits[i];
      if (!FrontFitsShape(j.I / 16, j.O / 16, j.S) || j.S > kPartialSplits) {
        std::printf("FAIL no front order for %d x %d with split %d\n", j.I, j.O, j.S);
        std::exit(1);
      }
      j.cache_policy = policy_.cache;
      j.done = Zeros<unsigned>(j.O / 128);
      j.partial = partial_ + partial, partial += std::size_t(j.S) * j.O;
      j.xh = xh_ + xh, xh += j.I;
      span = std::max(span, j.I / 16 / j.S);
      for (int s = 0; s < j.S; ++s)
        for (int b = 0; b < j.O / 16; b += kItemBlocks) items.push_back({int(i), s, b, std::min(kItemBlocks, j.O / 16 - b)});
    }
    return {jobs, memory_.Copy(split::Runtime::Card(), jobs), memory_.Copy(split::Runtime::Card(), items), int(items.size()),
            std::size_t(span) * 32};
  }
  // Engine::RunGroup for one row, front order, fused input and output (policy fuse = 3).
  void RunGroup(const Group& g, bool in) {
    if (!in && g.host.size() == 1 && Front6Fits(g.host[0], 1))
      LaunchFront6(1, g.jobs, g.items, g.nitems, g.lds);
    else
      LaunchLinRingFlowModular(false, true, std::min(kRingBlocks, g.nitems), 2 * g.lds, g.jobs, g.items, g.nitems,
                               int(g.lds / 4), in, true);
  }

  Memory memory_;
  const RowPolicy policy_;
  float *x_, *H_;
  HcWScratch hc_{};  // lives as long as the process
  float *qkv_ = nullptr, *z_ = nullptr, *partial_ = nullptr, *rlog_ = nullptr;
  __half* xh_ = nullptr;
  std::vector<LayerOf> layers_;
  std::size_t bytes_ = 0;
  int pos_ = 0;
};

void TestLoop(split::Runtime& rt, SplitExperts& experts, ExpertSet& on_card, ExpertSet& remote, int passes) {
  Random random(91);
  Memory memory(rt);
  const int card = split::Runtime::Card();
  const MoeSide& side = experts.Side();
  const auto start = random.Floats(kWide, -1.f, 1.f);
  float* H = memory.Zeros<float>(card, kWide);
  std::vector<float*> logits, remote_logits;
  for (int l = 0; l < DenseTrunk::kDepth; ++l) {
    const auto h = random.Floats(kExperts + 1, -4.f, 4.f);
    logits.push_back(memory.Copy(card, h));
    remote_logits.push_back(memory.Copy(rt.Experts(), h));
  }
  DenseTrunk trunk(rt, on_card.x, H);
  std::printf("     loop: %d layers, %.2f GB of dense weights\n", DenseTrunk::kDepth, trunk.Bytes() / 1e9);

  const auto dense = [&] {
    for (int l = 0; l < DenseTrunk::kDepth; ++l) trunk.Layer(l);
    trunk.NextRow();
  };
  const auto moe = [&] {
    for (int l = 0; l < DenseTrunk::kDepth; ++l) remote.Run(1, remote_logits[l], nullptr, side.y);
  };
  const auto integrated = [&] {
    for (int l = 0; l < DenseTrunk::kDepth; ++l) {
      trunk.Layer(l);
      on_card.Run(1, logits[l], trunk.post, H);
    }
    trunk.NextRow();
  };
  const auto two = [&](bool drain) {
    for (int l = 0; l < DenseTrunk::kDepth; ++l) {
      trunk.Layer(l);
      const split::Hop hop = experts.DecodeOut(1, on_card.x, logits[l]);
      remote.Run(1, side.rlog, nullptr, side.y);
      experts.DecodeBack(hop, 1);
      experts.DecodeInject(hop, 1, trunk.post, H, kWide);
      if (drain) rt.Drain();
    }
    trunk.NextRow();
  };
  // The recurrent state and H after three rows, from the same start.
  const auto rows = [&](auto&& pass) {
    trunk.Reset();
    std::vector<float> all;
    for (int i = 0; i < 3; ++i) {
      Put(card, H, start);
      pass();
      const auto h = Get(card, H, kWide);
      rt.Check();
      all.insert(all.end(), h.begin(), h.end());
    }
    return all;
  };
  const auto want = rows(integrated);
  const auto got = rows([&] { two(false); });
  const auto drained = rows([&] { two(true); });
  const bool finite = std::all_of(want.begin(), want.end(), [](float v) { return std::isfinite(v); });
  Report(finite, "synthetic loop stays finite");
  Report(Same(got, drained, "H of the loop"), "synthetic loop: overlapped equals drained");
  if (rt.Loopback()) Report(Same(got, want, "H of the loop"), "synthetic loop: split equals integrated");
  else {
    const Difference d = Compare(got, want);
    std::printf("     loop on two chips against the card alone: %zu of %zu values differ, largest %.3g of %.3g\n", d.count,
                want.size(), d.largest, d.scale);
  }

  const auto reset = [&](auto&& pass) {
    return [&] {
      const DeviceScope scope(card);
      HIP_OK(hipMemsetAsync(H, 0, kWide * sizeof(float), 0));
      pass();
    };
  };
  const double dense_ms = MedianMs(rt, passes, reset(dense));
  const double moe_ms = MedianMs(rt, passes, moe);
  const double split_ms = MedianMs(rt, passes, reset([&] { two(false); }));
  const double hop_us = (split_ms - dense_ms - moe_ms) * 1e3 / DenseTrunk::kDepth;
  std::printf("     loop, one row: dense %.2f ms, MoE %.2f ms, split pass %.2f ms, hop %.1f us per layer\n", dense_ms, moe_ms,
              split_ms, hop_us);
  if (rt.Loopback() || rt.options().serial) {
    std::printf("     no time gates: they need two GPUs without serial\n");
    return;
  }
  Report(dense_ms <= kDenseGateMs, Text("gate: dense pass %.2f ms, at most %.0f", dense_ms, kDenseGateMs));
  Report(hop_us <= kHopGateUs, Text("gate: hop %.1f us per layer, at most %.0f", hop_us, kHopGateUs));
}

int Run(const std::string& only, int passes) {
  const auto runtime = split::Runtime::Open();
  if (!runtime) {
    std::printf("FAIL set CRUCIBLE_SPLIT=1 or CRUCIBLE_SPLIT=loopback\n");
    return 2;
  }
  split::Runtime& rt = *runtime;
  const auto on = [&](const char* name) { return only.empty() || ("," + only + ",").find(std::string(",") + name + ",") != only.npos; };
  const std::size_t jobs = MoeExpertJobs(kPackedRows);
  const SplitExperts::Shape shape{kPackedRows, 1, kLaneRows, kMaxPrefillLanes, kTopK,
                                  jobs * kMaxRows * (2 * kMoeInter + kHidden),
                                  jobs * kMaxRows * (2 * std::size_t(kHidden) + kMoeInter), std::size_t(kTopK) + 1, true};
  SplitExperts experts(rt, shape);
  Finish(rt);
  if (on("decode")) TestDecodeHop(rt, experts);
  if (on("prompt")) TestPromptHop(rt, experts);
  if (on("lanes")) {
    TestLanesOf<_Float16>(rt, experts, "fp16");
    TestLanesOf<float>(rt, experts, "fp32");
  }
  if (on("moe") || on("loop")) {
    // The start-up check of the engine: the co-resident grid of every width, on each device.
    for (const int device : {split::Runtime::Card(), rt.Experts()}) {
      const DeviceScope scope(device);
      MoeSgCheckGrids(kMoeB128Stage);
      MoeSgStageCheckGrids();
    }
    Random random(41);
    std::vector<ExpertSet::Host> pool;
    for (int i = 0; i < ExpertSet::kPool; ++i) pool.push_back(ExpertSet::Make(random, kRoutedK));
    const ExpertSet::Host shared = ExpertSet::Make(random, kSharedK);
    ExpertSet on_card(rt, split::Runtime::Card(), pool, shared, experts.Side(), true);
    ExpertSet remote(rt, rt.Experts(), pool, shared, experts.Side(), false);
    if (on("moe")) TestMoe(rt, experts, on_card, remote);
    if (on("loop")) TestLoop(rt, experts, on_card, remote, passes);
  }
  Finish(rt);
  std::printf("%s %d failures\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string only;
  int passes = 30;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--only" && i + 1 < argc) only = argv[++i];
    else if (key == "--passes" && i + 1 < argc) passes = std::max(1, std::atoi(argv[++i]));
    else {
      std::fprintf(stderr, "usage: split_fn_gpu_test [--only decode,prompt,lanes,moe,loop] [--passes N]\n");
      return 2;
    }
  }
  try {
    return Run(only, passes);
  } catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
  }
}
