// The Flash-Next Loader on a real checkpoint without a GPU: this program defines the HIP memory calls itself. Device memory
// is an address range that is never touched, and each copy adds a hash of its 256-byte lines and their addresses to its
// allocation. Equal sums in two runs mean equal bytes at equal places, in whatever order and pieces they came.
//
//   Placement of the split: device 0 the card, device 1 the experts of all trunk layers. A build with QWEN4_MODEL_TARGET
//   checks Qwen4 instead: one device, with the n-gram table.
//   fn_load_check DIR [CARD_GB_PER_S [EXPERTS_GB_PER_S]]   (CRUCIBLE_FN_LOAD as for the server)
// The speeds hold up the copies as the links of the machine would, so the time is an estimate of a real load. 0: no limit.
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <sys/resource.h>

#include <deque>
#include <fstream>
#include <mutex>
#include <shared_mutex>

#include "../../engine/model/flashnext/model.h"

namespace {
struct Allocation { uintptr_t at; size_t bytes; int device; std::atomic<uint64_t> sum{0}, written{0}; };
std::deque<Allocation> allocations;
std::shared_mutex table;
std::atomic<int> odd{0};
thread_local int device = 0;

struct Link {
  double seconds_per_byte = 0;
  std::mutex mutex;
  std::chrono::steady_clock::time_point free_at{};
  void Pass(size_t n) {
    if (!seconds_per_byte) return;
    std::chrono::steady_clock::time_point until;
    {
      const std::lock_guard<std::mutex> lock(mutex);
      free_at = std::max(free_at, std::chrono::steady_clock::now()) +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(double(n) * seconds_per_byte));
      until = free_at;
    }
    std::this_thread::sleep_until(until);
  }
} links[2];

[[gnu::target("sse4.2")]] uint64_t Line(const uint8_t* p, uint64_t place) {
  uint64_t a = place, b = ~place, w[2];
  for (int i = 0; i < 256; i += 16) {
    std::memcpy(w, p + i, 16);
    a = __builtin_ia32_crc32di(a, w[0]), b = __builtin_ia32_crc32di(b, w[1]);
  }
  uint64_t h = (a << 32 | b) + place * 0x9e3779b97f4a7c15ull;
  h = (h ^ h >> 30) * 0xbf58476d1ce4e5b9ull;
  return h ^ h >> 27;
}
void Write(void* to, const void* from, size_t n) {
  Allocation* a = nullptr;
  size_t index = 0;
  {
    const std::shared_lock lock(table);
    for (auto& x : allocations) {
      if (uintptr_t(to) >= x.at && uintptr_t(to) < x.at + x.bytes) { a = &x; break; }
      ++index;
    }
  }
  const size_t offset = a ? uintptr_t(to) - a->at : 0;
  if (!a || n > a->bytes - offset || offset % 256) { ++odd; return; }
  uint64_t sum = 0;
  const auto* p = static_cast<const uint8_t*>(from);
  for (size_t i = 0; i + 256 <= n; i += 256) sum += Line(p + i, (uint64_t(index) << 40) + offset + i);
  if (n % 256) {
    uint8_t last[256] = {};
    std::memcpy(last, p + n / 256 * 256, n % 256);
    sum += Line(last, (uint64_t(index) << 40) + offset + n / 256 * 256);
  }
  a->sum += sum, a->written += n;
  links[a->device].Pass(n);
}
// CHECK_NO_MAPS=1: from the first staging buffer on, the mapped shards cannot be read. The fast load must work, because every
// byte it sends comes from a checked read; the stock load must crash.
void CloseMaps() {
  std::ifstream maps("/proc/self/maps");
  std::vector<std::pair<uintptr_t, uintptr_t>> found;
  for (std::string line; std::getline(maps, line);)
    if (line.ends_with(".safetensors")) {
      char* end = nullptr;
      const uintptr_t from = std::strtoull(line.c_str(), &end, 16);
      found.push_back({from, std::strtoull(end + 1, nullptr, 16)});
    }
  for (const auto& [from, to] : found) if (mprotect(reinterpret_cast<void*>(from), to - from, PROT_NONE)) std::abort();
  std::fprintf(stderr, "check: %zu mapped ranges closed\n", found.size());
}
}  // namespace

extern "C" {
hipError_t hipSetDevice(int d) { device = d; return d == 0 || d == 1 ? hipSuccess : hipErrorInvalidDevice; }
hipError_t hipGetDevice(int* d) { *d = device; return hipSuccess; }
hipError_t hipMalloc(void** p, size_t n) {
  *p = mmap(nullptr, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (*p == MAP_FAILED) return hipErrorOutOfMemory;
  const std::unique_lock lock(table);
  auto& a = allocations.emplace_back();
  a.at = uintptr_t(*p), a.bytes = n, a.device = device;
  return hipSuccess;
}
hipError_t hipFree(void*) { return hipSuccess; }
hipError_t hipHostMalloc(void** p, size_t n, unsigned) {
  static std::once_flag once;
  if (getenv("CHECK_NO_MAPS")) std::call_once(once, CloseMaps); *p = std::aligned_alloc(4096, (n + 4095) / 4096 * 4096); return *p ? hipSuccess : hipErrorOutOfMemory; }
hipError_t hipHostFree(void* p) { std::free(p); return hipSuccess; }
hipError_t hipMemcpy(void* to, const void* from, size_t n, hipMemcpyKind kind) {
  if (kind != hipMemcpyHostToDevice) return hipErrorInvalidValue;
  Write(to, from, n);
  return hipSuccess;
}
hipError_t hipMemcpyAsync(void* to, const void* from, size_t n, hipMemcpyKind kind, hipStream_t) { return hipMemcpy(to, from, n, kind); }
hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) { *s = reinterpret_cast<hipStream_t>(1); return hipSuccess; }
hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
hipError_t hipDeviceSynchronize() { return hipSuccess; }
}

int main(int argc, char** argv) {
  if (argc < 2) return std::fprintf(stderr, "usage: fn_load_check DIR [CARD_GB_PER_S [EXPERTS_GB_PER_S]]\n"), 2;
  for (int i = 0; i < 2; ++i) if (argc > 2 + i && std::atof(argv[2 + i]) > 0) links[i].seconds_per_byte = 1e-9 / std::atof(argv[2 + i]);
#ifndef QWEN4_MODEL_TARGET
  setenv("CRUCIBLE_PLE_HOST", "1", 1);
#endif
  const auto start = std::chrono::steady_clock::now();
  const auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
  auto model = std::make_unique<crucible::Model>();
  {
    crucible::Loader loader(argv[1]);
    std::fprintf(stderr, "check: header and validation %.2f s\n", since());
#ifdef QWEN4_MODEL_TARGET
    loader.Load(*model, true);
#else
    const crucible::SplitPlacement placement{1, crucible::kLayers};
    loader.Load(*model, true, &placement);
#endif
  }
  rusage use{};
  getrusage(RUSAGE_SELF, &use);
  std::fprintf(stderr, "check: loaded after %.2f s, %.0f s of CPU, %ld major faults, %.1f GiB read\n", since(),
               double(use.ru_utime.tv_sec + use.ru_stime.tv_sec), use.ru_majflt, double(use.ru_inblock) / (2 << 20));
  // The pointer tables of the experts hold addresses. They are the last allocations, and only their size counts.
  uint64_t written[2] = {}, sum[2] = {};
  const size_t tables = size_t(crucible::kLayers) + 1;
  for (size_t i = 0; i + tables < allocations.size(); ++i) {
    const auto& a = allocations[i];
    sum[a.device] += a.sum, written[a.device] += a.written;
  }
  for (int d = 0; d < 2; ++d)
    std::printf("SUM device %d: %llu bytes %016llx\n", d, (unsigned long long)written[d], (unsigned long long)sum[d]);
  if (odd) std::printf("ODD %d copies outside an allocation or not at a multiple of 256\n", odd.load());
  std::printf("PLE %lld %lld %lld\n", (long long)model->ple.mult[0], (long long)model->ple.vocab[0], (long long)model->ple.offset[1]);
  std::fflush(stdout);
  std::_Exit(odd ? 1 : 0);
}
