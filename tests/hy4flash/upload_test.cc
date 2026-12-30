// Host test of the Hy4.1 weight upload (gpu_weights.h): what arrives in device memory for each kind of tensor.
#include "../../engine/model/hy4flash/gpu_weights.h"

#undef NDEBUG
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <random>

namespace hy = crucible::hy4flash;
namespace wd = hy::weight_detail;

// Host memory instead of a device. A write outside a block or on a written byte is an error.
struct Host {
  struct Area { std::vector<uint8_t> bytes, written; };
  static inline std::vector<std::unique_ptr<Area>> areas;
  static inline std::mutex mutex;
  static inline int lanes = 0;
  static void Write(uint8_t* dst, const uint8_t* from, size_t n) {
    const std::lock_guard<std::mutex> lock(mutex);
    for (auto& a : areas) {
      if (dst < a->bytes.data() || dst >= a->bytes.data() + a->bytes.size()) continue;
      const size_t at = size_t(dst - a->bytes.data());
      assert(n <= a->bytes.size() - at);
      for (size_t i = 0; i < n; ++i) assert(!std::exchange(a->written[at + i], 1));
      std::memcpy(dst, from, n);
      return;
    }
    assert(!"write outside the arenas");
  }
  uint8_t* Allocate(size_t n) {
    areas.push_back(std::make_unique<Area>(Area{std::vector<uint8_t>(n, 0xee), std::vector<uint8_t>(n)}));
    return areas.back()->bytes.data();
  }
  struct Lane {
    Lane() { const std::lock_guard<std::mutex> lock(mutex); ++lanes; }
    std::vector<uint8_t> stage = std::vector<uint8_t>(wd::kStageBytes, 0xdd);
    uint8_t* Stage() { return stage.data(); }
    void Copy(uint8_t* dst, size_t n) { Write(dst, stage.data(), n); }
    void CopyColumns(uint8_t* dst, size_t pitch, size_t width, int columns) {
      for (int c = 0; c < columns; ++c) Write(dst + c * pitch, stage.data() + c * width, width);
    }
  };
};

struct Tensor { std::string name; int in = 0, out = 0, k = 0, front = 0; std::vector<uint8_t> bytes = {}; };

int main() {
  const auto dir = std::filesystem::temp_directory_path() / ("hy4-upload-" + std::to_string(getpid()));
  std::filesystem::create_directory(dir);
  struct Remove { std::filesystem::path p; ~Remove() { std::filesystem::remove_all(p); } } remove{dir};
  std::mt19937_64 rng(7);
  std::vector<Tensor> tensors;
  const auto add = [&](std::string name, size_t n) -> Tensor& {
    tensors.push_back({std::move(name)});
    auto& b = tensors.back().bytes;
    b.resize(n);
    for (auto& x : b) x = uint8_t(rng());
    return tensors.back();
  };
  const auto matrix = [&](const std::string& name, int in, int out, int k, int front) {
    auto& t = add(name, size_t(in / 16) * (out / 16) * crucible::TileDwords(k) * 4);
    t.in = in, t.out = out, t.k = k, t.front = front;
  };
  for (int i = 0; i < 300; ++i) {
    matrix("e" + std::to_string(i), 512, 1024, 2 + i % 3, 0);
    add("s" + std::to_string(i), 2 * (512 + i));  // not a multiple of 256: padding
  }
  matrix("wide", 8192, 16384, 4, 0);  // several strips with columns
  matrix("head", 4096, 16384, 6, 1);  // several contiguous strips
  add("big", 3 * wd::kStageBytes + 1234);
  add("last", 6);

  std::string header = "{";
  uint64_t at = 0;
  for (const auto& t : tensors) {
    const bool words = t.in;
    header += (at ? ",\"" : "\"") + t.name + "\":{\"dtype\":\"" + (words ? "I16" : "U8") + "\",\"shape\":[" +
              std::to_string(t.bytes.size() / (words ? 2 : 1)) + "],\"data_offsets\":[" + std::to_string(at) + "," +
              std::to_string(at + t.bytes.size()) + "]}";
    at += t.bytes.size();
  }
  header += "}";
  const auto file = dir / "a.safetensors";
  {
    std::ofstream f(file, std::ios::binary);
    const uint64_t n = header.size();
    f.write(reinterpret_cast<const char*>(&n), 8).write(header.data(), std::streamsize(n));
    for (const auto& t : tensors) f.write(reinterpret_cast<const char*>(t.bytes.data()), std::streamsize(t.bytes.size()));
    assert(f.good());
  }

  // Two arenas; between the tensors small values from host memory, as the expert descriptors.
  const std::array<uint32_t, 5> inline_words{1, 2, 3, 4, 5};
  wd::Layout layout;
  const size_t half = tensors.size() / 2;
  layout.capacities = {0, 0};
  for (size_t i = 0; i < tensors.size(); ++i)
    layout.capacities[i >= half] += hy::Hy4Align256(tensors[i].bytes.size()) + hy::Hy4Align256(sizeof(inline_words));
  const auto load = [&](st::Checkpoint& ck, std::vector<std::pair<const uint8_t*, const uint8_t*>>& places) {
    Host gpu;
    wd::Upload<Host> upload(gpu, layout);
    for (size_t i = 0; i < tensors.size(); ++i) {
      if (i == 0 || i == half) upload.Begin();
      const auto& t = tensors[i];
      hy::Hy4DeviceLinear l{};
      l.in_dim = t.in, l.out_dim = t.out, l.exl3_k = t.k, l.front_s = t.front;
      const auto* p = upload.Put(t.bytes.size(), ck, t.name, t.in ? &l : nullptr);
      auto words = inline_words;  // gone before Finish
      places.push_back({static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(upload.Put(sizeof(words), words.data()))});
    }
    upload.Finish();
  };

  std::vector<std::pair<const uint8_t*, const uint8_t*>> places;
  {
    st::Checkpoint ck(dir.string(), st::Checkpoint::Unindexed{});
    ck.AddFile("a.safetensors");
    load(ck, places);
  }
  assert(Host::lanes == wd::Upload<Host>::kLanes);
  for (const auto& a : Host::areas) for (const uint8_t w : a->written) assert(w);
  const auto padded = [](const uint8_t* p, size_t n) {
    for (size_t i = n; i < hy::Hy4Align256(n); ++i) if (p[i]) return false;
    return true;
  };
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    std::vector<uint8_t> want = t.bytes;
    auto* tiles = reinterpret_cast<uint32_t*>(want.data());
    if (t.in && t.front) crucible::exl3_host::RepackTrellisToFront(t.bytes.data(), t.in, t.out, t.k, t.front, tiles);
    else if (t.in) crucible::exl3_host::RepackTrellisToCrucible(t.bytes.data(), t.in, t.out, t.k, tiles);
    assert(!std::memcmp(places[i].first, want.data(), want.size()) && padded(places[i].first, want.size()));
    assert(!std::memcmp(places[i].second, inline_words.data(), sizeof(inline_words)) && padded(places[i].second, sizeof(inline_words)));
  }

  // A shard that became shorter after its header was read: the load fails with the name of a tensor.
  {
    st::Checkpoint ck(dir.string(), st::Checkpoint::Unindexed{});
    ck.AddFile("a.safetensors");
    std::filesystem::resize_file(file, std::filesystem::file_size(file) - 1000);
    std::string error;
    const crucible::FatalScope scope(crucible::FatalMode::kThrow);
    try { load(ck, places); } catch (const std::exception& e) { error = e.what(); }
    assert(error.find("big") != error.npos || error.find("last") != error.npos);
  }
  std::cout << "hy4 upload: ok\n";
}
