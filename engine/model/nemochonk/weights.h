// Changed in 2026 by the two-GPU split fork, not by the Crucible authors. See docs/SPLIT.md.
#pragma once
#include "draft_loader.h"
#include "../../switches.h"
#include "loader.h"
#include "fast_load.h"
#include "split_plan.h"
#include "vision.h"
#include <array>
#include <cmath>
#include <deque>
#include <map>
#include <memory>
#include <new>
#include <optional>
#ifdef __HIPCC__
#include "../../gfx1151/common.h"
#include "kernels/gdp.h"
#include "kernels/huffman_device.h"
#include "kernels/g64.h"
#include "kernels/native_prefill.h"
#include "kernels/sparse_decode.h"
#include "trunk_device.h"
#include "../../split/split.h"
#else
#include "trunk_pack.h"
#endif
#include "kernels/expert_scales.h"

namespace crucible::nemochonk {
#ifdef __HIPCC__
// Pinned host memory for uploads on the default stream. Settle waits until the device has read it.
class Staging {
 public:
  explicit Staging(size_t bytes) {
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&data_), bytes, hipHostMallocPortable));
    HIP_OK(hipEventCreate(&read_));
  }
  Staging(const Staging&) = delete;
  Staging& operator=(const Staging&) = delete;
  ~Staging() {
    if (sent_) HIP_OK_CLEANUP(hipEventSynchronize(read_));
    if (read_) HIP_OK_CLEANUP(hipEventDestroy(read_));
    if (data_) HIP_OK_CLEANUP(hipHostFree(data_));
  }
  uint8_t* Data() const { return data_; }
  void Send(void* device, size_t bytes) {
    sent_ = true;
    HIP_OK(hipMemcpyAsync(device, data_, bytes, hipMemcpyHostToDevice, nullptr));
    HIP_OK(hipEventRecord(read_, nullptr));
  }
  void Settle() {
    if (sent_) HIP_OK(hipEventSynchronize(read_));
    sent_ = false;
  }
 private:
  uint8_t* data_ = nullptr;
  hipEvent_t read_ = nullptr;
  bool sent_ = false;
};
using DenseFeed = fast::Feed<Staging>;
#endif
class Buffer {
 public:
  Buffer() = default;
  explicit Buffer(size_t bytes) { Allocate(bytes); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void Allocate(size_t n) {
    Require(!ptr_ && n, "bad allocation request");
#ifdef __HIPCC__
    HIP_OK(hipMalloc(reinterpret_cast<void**>(&ptr_), n));
#else
    ptr_ = static_cast<uint8_t*>(::operator new(n, std::align_val_t{256}));
#endif
  }
  bool TryAllocate(size_t n) noexcept {
    if (ptr_ || !n) return false;
#ifdef __HIPCC__
    const hipError_t err = hipMalloc(reinterpret_cast<void**>(&ptr_), n);
    if (err != hipSuccess) {
      ptr_ = nullptr;
      (void)hipGetLastError();
      return false;
    }
    return ptr_ != nullptr;
#else
    ptr_ = static_cast<uint8_t*>(::operator new(n, std::align_val_t{256}, std::nothrow));
    return ptr_ != nullptr;
#endif
  }
  void Reset() {
    if (!ptr_) return;
#ifdef __HIPCC__
    HIP_OK(hipFree(ptr_));
#else
    ::operator delete(ptr_, std::align_val_t{256});
#endif
    ptr_ = nullptr;
  }
  ~Buffer() {
    if (!ptr_) return;
#ifdef __HIPCC__
    HIP_OK_CLEANUP(hipFree(ptr_));
#else
    ::operator delete(ptr_,std::align_val_t{256});
#endif
  }
  uint8_t* Data() const { return ptr_; }
  static void Upload(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpy(dst,src,bytes,hipMemcpyHostToDevice));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  static void Fetch(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpy(dst,src,bytes,hipMemcpyDeviceToHost));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  static void Copy(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpyAsync(dst,src,bytes,hipMemcpyDeviceToDevice,0));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  void Zero(size_t n) {
#ifdef __HIPCC__
    HIP_OK(hipMemsetAsync(ptr_,0,n,0));
#else
    std::memset(ptr_,0,n);
#endif
  }
 private:
  uint8_t* ptr_ = nullptr;
};

inline uint64_t Reservation(int context, bool exact = true, bool vision = false,
                            std::optional<trunk::NativePrefill> native_override = std::nullopt) {
  Require(context > 0 && context <= kNemoContext, "context outside 1..1048576");
  // Covers sizeof(Workspace) + kBank + gpu::kSnapshots, checked in forward.h.
  const uint64_t base = (exact ? kResident : kPackedResident) + kTables + kWorkspaceBudget + (256ULL<<20) + 262144 + 6440ULL*context;
  uint64_t total = vision ? base + kVisionResident + kVisionWorkspaceBytes : base;
#ifdef __HIPCC__
  const auto opt = trunk::ParseOption(SwitchText("CRUCIBLE_NEMO_TRUNK"), exact);
  const auto mode = native_override ? *native_override : opt.native_prefill;
  Require(!exact || mode == trunk::NativePrefill::kOff, "native prefill requires non-exact inference");
  if (!opt.dir.empty()) total = trunk::Reservation(total, trunk::Pack{});
  total += trunk::NativePrefillReservation(mode);
#else
  (void)native_override;
#endif
  return total;
}
// Admission at session creation covers only allocations after engine load.
// Unified dynamic paged KV pool shares physical pages across all 1..16 slots.
// Each additional slot holds O(1) GDP bank, eight verification states, draft
// anchor, prior logits, and a 64 KiB device page table (no static per-slot KV).
inline uint64_t AdditionalReservation(int context, int slots, bool resume, int cache_mib) {
  Require(context>0 && context<=kNemoContext && slots>=1 && slots<=kMaxSlots && cache_mib>=0,
          "invalid session memory plan");
  constexpr uint64_t mib=1ULL<<20;
  // Single-slot lookup also uses the packed pass. Each peer needs
  // 104.25 MiB beyond the previous four-row rollback bank.
  const uint64_t shared=(64 + (resume && slots>1 ? slots*32 : 0))*mib;
  // LookupIndex uses up to two 14-byte chains plus a four-byte token per
  // ring entry. Round up to a power of two and allow two bucket arrays.
  const uint64_t lookup=slots*(64ULL*context + mib);
  return cache_mib*mib + shared + lookup + uint64_t(slots-1)*(272*mib);
}
inline void CheckScales(const std::string& name, const uint8_t* src, size_t bytes) {
  if (name.ends_with(".qscale_weight")) {
    Require(bytes%4 == 0, "partial scale");
    for (size_t i = 0; i < bytes; i += 4) {
      uint32_t bits;
      std::memcpy(&bits,src+i,4);
      Require(bits && bits < 0x7f800000u && !(bits & 0x7fffffu), "expected positive power-of-two qscale");
    }
  } else if (name.ends_with(".weight_scale")) {
    Require(!std::memchr(src,255,bytes), "invalid UE8M0 scale");
  }
}

// Only unscaled, non-vision matrices reach this check. Embeddings need
// random access, and the four-tap filters feed the recurrent kernel.
inline bool LosslessProjection(std::string_view key, int width) {
  return key!="tok_embeddings" && (width==kWidth || width==1536 || width==kLatent);
}

#ifdef __HIPCC__
// Slab arena eliminates per-matrix ROCm BO fragmentation (~0.6 MiB/BO) while keeping
// every suballocation 256-byte aligned.
class DeviceSlabArena {
 public:
  uint8_t* Alloc(size_t bytes) {
    const size_t n = Aligned(bytes);
    if (n == 0) return nullptr;
    if (slabs_.empty() || n > free_) {
      const size_t cap = std::max(n, kSlabBytes);
      slabs_.emplace_back(cap);
      free_ = cap;
    }
    free_ -= n;
    return slabs_.back().Data() + free_;
  }
 private:
  static constexpr size_t kSlabBytes = 32ULL << 20;
  std::deque<Buffer> slabs_;
  size_t free_ = 0;
};

// Standalone test helper for single-matrix lossless Huffman device loads.
struct LosslessMatrix {
  Buffer words, rows, table;
  kernels::huffman::View view{};

  void Load(std::span<const uint16_t> raw) {
    const auto packed = kernels::huffman::Pack(raw);
    words.Allocate(packed.words.size() * sizeof(uint32_t));
    rows.Allocate(packed.rows.size() * sizeof(kernels::huffman::Row));
    table.Allocate(sizeof(packed.table));
    Buffer::Upload(words.Data(), packed.words.data(), packed.words.size() * sizeof(uint32_t));
    Buffer::Upload(rows.Data(), packed.rows.data(), packed.rows.size() * sizeof(kernels::huffman::Row));
    Buffer::Upload(table.Data(), packed.table.data(), sizeof(packed.table));
    view = {reinterpret_cast<const uint32_t*>(words.Data()),
            reinterpret_cast<const kernels::huffman::Row*>(rows.Data()),
            reinterpret_cast<const uint32_t*>(table.Data()),
            unsigned(packed.words.size()), unsigned(packed.rows.size()), packed.escape_bits};
  }
};

#endif

inline size_t GroupedMatrixBytes(int n, int k, int bits = 8) noexcept {
  const size_t count = size_t(n) * size_t(k);
  const size_t bytes = count * size_t(bits) / 8;
  return Aligned(bytes + count / (bits == 8 ? 32 : 16));
}

inline size_t ScaledMatrixBytes(int n, int k) noexcept {
  const size_t count = size_t(n) * size_t(k);
  return Aligned(count + count / 32);
}

// Preserve routing, routed expert down projections, and index scores at eight bits.
// Pack the readout separately. GDP output needs a finer scale than the concatenated input.
inline int ProjectionBits(const std::string& key,int n,int k) {
  if (key.starts_with("mtp")) return n%32==0 && k%512==0 && !key.ends_with(".gate") ? 4 : 8;
  if (!key.starts_with("layers.")) return 8;
  if (key.find(".attention.")!=std::string::npos && key.find(".indexer.")==std::string::npos) return 6;
  if (key.ends_with(".w1") || key.ends_with(".w2")) return 5;
  return 8;
}

// The readout splits at this row into an eight-bit head and a six-bit tail.
inline constexpr int kHeadRows = 65536;

// The matrices that Weights::PackG64 takes out of the streamed payload, with their qscales.
inline bool PacksGrouped(const std::string& name, const Tensor& t) {
  return t.resident && t.dtype == "BF16" && t.shape.size() == 2 && t.shape[1] % 64 == 0 &&
         name.ends_with(".weight") && name != "tok_embeddings.weight" && !schema::IsVisionTensor(name);
}

// Bytes of the arena for all Q4/Q5/Q6/Q8 projections.
inline size_t GroupedArenaBytes(const Layout& schema) {
  std::unordered_set<std::string> gdp_handled;
  size_t total = 0;
  for (size_t i = 0; i < kPattern.size(); ++i) if (kPattern[i] == 'M') {
    const auto p = "layers." + std::to_string(i) + ".attention.";
    // One matrix for the four GDP inputs and one for the two GDP logits.
    int input = 0, logits = 0;
    const bool pack_input = schema.at(p + "wq.weight").resident;
    for (auto part : {"wq", "wk", "wv", "wo_gate"}) {
      input += int(schema.at(p + part + ".weight").shape[0]);
      if (pack_input) gdp_handled.insert(p + part + ".weight");
    }
    for (auto part : {"w_decay", "w_beta"}) {
      logits += int(schema.at(p + part + ".weight").shape[0]);
      gdp_handled.insert(p + part + ".weight");
    }
    if (pack_input) total += GroupedMatrixBytes(input, kWidth, 4);
    total += GroupedMatrixBytes(logits, kWidth, 8);
  }
  for (const auto& [name, t] : schema) {
    if (!PacksGrouped(name, t) || gdp_handled.contains(name)) continue;
    const auto key = name.substr(0, name.size() - 7);
    const int n = int(t.shape[0]), k = int(t.shape[1]);
    if (key == "output") total += GroupedMatrixBytes(kHeadRows, k, 8) + GroupedMatrixBytes(n - kHeadRows, k, 6);
    else total += GroupedMatrixBytes(n, k, ProjectionBits(key, n, k));
  }
  return total;
}

// Rows of one slice of PackG64. A read of the fast load ends at a checksum block or at the end of the matrix.
inline int PackRows(int rows, int k, bool checked) {
  const int step = int(kStage / 2 / k / 64) * 64, block = int(fast::kBlock / 2 / k);
  return checked && rows > step ? step / block * block : step;
}

// Every read of Weights::PackG64 and then of Weights::PackNativePrefill, in their order. `schema` is their input.
inline std::vector<fast::Slice> PackReads(const Layout& schema, bool mx8, bool bf16) {
  std::vector<fast::Slice> out;
  std::unordered_set<std::string> done;
  const auto whole = [&](const std::string& name) { out.push_back({name, 0, schema.at(name).Bytes()}); };
  const auto rows = [&](const std::string& key, int first, int count) {
    const auto name = key + ".weight", scale = key + ".qscale_weight";
    const size_t k = size_t(schema.at(name).shape[1]);
    const int step = PackRows(count, int(k), true);
    for (int i = 0; i < count; i += step) {
      const size_t start = size_t(first + i) * k, n = size_t(std::min(count - i, step)) * k;
      out.push_back({name, start * 2, n * 2});
      if (schema.contains(scale)) out.push_back({scale, start / 8, n / 8});
    }
    done.insert(name);
  };
  const auto all = [&](const std::string& key) { rows(key, 0, int(schema.at(key + ".weight").shape[0])); };
  const auto gdp = [&](auto visit) {
    for (size_t i = 0; i < kPattern.size(); ++i) if (kPattern[i] == 'M') visit("layers." + std::to_string(i) + ".attention.");
  };
  gdp([&](const std::string& p) {
    if (schema.at(p + "wq.weight").resident) for (auto part : {"wq", "wk", "wv", "wo_gate"}) all(p + part);
    for (auto part : {"w_decay", "w_beta"}) all(p + part);
  });
  for (const auto& [name, t] : schema) {
    if (!PacksGrouped(name, t) || done.contains(name)) continue;
    const auto key = name.substr(0, name.size() - 7);
    if (key != "output") { all(key); continue; }
    rows(key, 0, kHeadRows);
    rows(key, kHeadRows, int(t.shape[0]) - kHeadRows);
  }
  if (bf16) gdp([&](const std::string& p) {
    for (auto part : {"wq", "wk", "wv", "wo_gate"}) whole(p + part + ".weight");
    if (!schema.at(p + "wo.weight").resident) whole(p + "wo.weight");
  });
  if (mx8) for (const auto& [name, t] : schema) {
    if (t.dtype != "BF16" || t.shape.size() != 2 || !name.starts_with("layers.") || !name.ends_with(".weight")) continue;
    const auto scale = name.substr(0, name.size() - 7) + ".qscale_weight";
    if (schema.contains(scale)) whole(name), whole(scale);
  }
  return out;
}

// Bytes of the arena for the MXFP8 prompt weights.
inline size_t NativeMx8Bytes(const Layout& schema) {
  size_t total = 0;
  for (const auto& [name, t] : schema) {
    if (t.dtype != "BF16" || t.shape.size() != 2 || !name.starts_with("layers.") || !name.ends_with(".weight")) continue;
    if (schema.contains(name.substr(0, name.size() - 7) + ".qscale_weight"))
      total += ScaledMatrixBytes(int(t.shape[0]), int(t.shape[1]));
  }
  return total;
}

// Prompt weights of the GDP inputs: name, rows, bits.
inline constexpr std::array<std::tuple<const char*, int, int>, 4> kNativeGdpParts{{
    {"wq", 3072, 5}, {"wk", 9216, 4}, {"wv", 4608, 5}, {"wo_gate", 1536, 5},
}};
// Bytes of their arena. The output projection joins them when decode has no eight or six-bit copy of it.
template<class Grouped>
size_t NativeGdpBytes(Grouped grouped) {
  size_t total = 0;
  for (size_t i = 0; i < kPattern.size(); ++i) if (kPattern[i] == 'M') {
    for (const auto& [part, rows, bits] : kNativeGdpParts) total += GroupedMatrixBytes(rows, kWidth, bits);
    if (!grouped("layers." + std::to_string(i) + ".attention.wo")) total += GroupedMatrixBytes(kWidth, 1536, 6);
  }
  return total;
}

// Head screen (409.6 MiB) and prompt tiles (108 MiB), both allocated by the Network constructor.
inline constexpr uint64_t kNetworkTables = 520ULL << 20;
// The packed scales of one group without escapes: 32,768 bytes per W1 and 24,576 bytes per W2.
inline constexpr uint64_t kGroupScales =
    uint64_t(kExperts) * (kernels::expert_scales::kScalesPerMatrix / 12 + kernels::expert_scales::kScalesPerMatrix / 16) * 4;
// Weights::StoreScales takes three large slabs, then small ones.
inline constexpr uint64_t kScaleSlab = 256ULL << 20, kScaleSlabMore = 16ULL << 20;
inline constexpr uint64_t ScaleSlabBytes(uint64_t bytes) {
  const auto up = [](uint64_t n, uint64_t unit) { return (n + unit - 1) / unit * unit; };
  return bytes <= 3 * kScaleSlab ? up(bytes, kScaleSlab) : up(bytes, kScaleSlabMore);
}

// Everything that Weights and the Network constructor allocate in split mode, for split::BudgetRefusal. `schema` is the
// checkpoint before any packing. `trunk_scratch` is trunk::kScratch, or 0 without the full-k54 trunk. The size of the
// packed expert scales is known only after reading them: the plan adds a quarter for escapes.
inline std::vector<split::Need> SplitWeightNeeds(Layout schema, const ExpertPlacement& placement,
                                                 trunk::NativePrefill mode, uint64_t trunk_scratch) {
  std::vector<split::Need> needs;
  const auto add = [&](std::string_view what, bool card, uint64_t bytes) {
    if (bytes) needs.push_back({what, card, bytes});
  };
  const auto drop = [&](const std::string& key) {
    schema.at(key + ".weight").resident = false;
    if (const auto scale = schema.find(key + ".qscale_weight"); scale != schema.end()) scale->second.resident = false;
  };
  if (trunk_scratch) {
    const trunk::Pack pack;
    for (const auto& m : pack.matrices) for (const auto& source : m.sources) drop(source);
    add("trunk projections (EXL3)", true, Aligned(pack.Resident()) + trunk_scratch);
  }
  add("grouped projections, heads, MTP", true, GroupedArenaBytes(schema));
  if (trunk::NativePrefillNeedsMx8(mode)) add("prompt weights MXFP8", true, NativeMx8Bytes(schema));
  if (trunk::NativePrefillNeedsBf16(mode))
    add("prompt weights GDP", true, NativeGdpBytes([&](const std::string& key) { return schema.at(key + ".weight").resident; }));
  std::vector<std::string> packed;
  for (const auto& [name, t] : schema) if (PacksGrouped(name, t)) packed.push_back(name.substr(0, name.size() - 7));
  for (const auto& key : packed) drop(key);

  uint64_t dense = 0, card_experts = 0, hot = 0, experts = 0, tower = 0;
  for (const auto& [key, t] : schema) {
    if (!t.resident || key.ends_with(".weight_scale")) continue;
    const auto bytes = Aligned(t.Bytes());
    if (placement.OnExperts(key)) (schema::IsVisionTensor(key) ? tower : experts) += bytes;
    if (!placement.OnCard(key)) continue;
    const auto id = SplitExpertGroup(key);
    (key.find(".experts.") == std::string::npos ? dense : id && !placement.OnCard(*id) ? hot : card_experts) += bytes;
  }
  if (hot) hot += placement.HotStored().size() * (kGroupScales / kExperts) * 5 / 4 + kScaleSlabMore;
  const auto scales = [](uint64_t groups) { return groups * kGroupScales * 5 / 4; };
  uint64_t remote = 0;
  for (int g = 0; g < kMoe; ++g) remote += placement.OnExperts(g);
  add("embedding and small tensors", true, dense);
  add("experts on the card (MTP)", true,
      card_experts + scales(placement.CardRows().size() + 1) + kScaleSlabMore + kTables);
  add("hot trunk experts on the card", true, hot);
  add("workspace and slot 0", true, kWorkspaceBudget + (256ULL << 20));
  add("head screen and prompt tiles", true, kNetworkTables);
  add("trunk experts", false, experts);
  add("trunk expert scales and tables", false, ScaleSlabBytes(scales(remote)) + kTables);
  if (tower) {
    add("vision tower", false, tower);
    add("vision scratch", false, kVisionWorkspaceBytes);
    add("image rows", true, kSplitOverrideBytes);
  }
  return needs;
}

struct NativeOverlayBytes {
  uint64_t mx8_dsa = 0;
  uint64_t mx8_dense = 0;
  uint64_t mx8_shared = 0;
  uint64_t mx8_indexer = 0;
  uint64_t bf16_gdp = 0;
  uint64_t bf16_gdp_logits = 0;
  uint64_t bf16_routed = 0;
  uint64_t bf16_indexer = 0;
  uint64_t bf16_head = 0;
  uint64_t Total() const noexcept {
    return mx8_dsa + mx8_dense + mx8_shared + mx8_indexer + bf16_gdp + bf16_gdp_logits +
           bf16_routed + bf16_indexer + bf16_head;
  }
};

struct NemoCapacityError : std::runtime_error { using std::runtime_error::runtime_error; };
struct NemoSplitError : std::runtime_error { using std::runtime_error::runtime_error; };  // a bad CRUCIBLE_SPLIT setting
class Weights {
 public:
  explicit Weights(const std::string& root, int context, bool exact=true, bool vision=false,
                   const std::string& draft_overlay={},
                   const std::string& draft_overlay_sha256={}, bool raw_bf16=false,
                   std::optional<trunk::NativePrefill> native_prefill_override = std::nullopt,
                   bool load_native_head = false, bool load_native_lossless = false, const SplitLoad& split = {})
      : exact_(exact), vision_(vision), raw_bf16_(raw_bf16) {
    Require(!raw_bf16 || exact, "raw BF16 projections require exact mode");
    const char* trunk_spec = SwitchText("CRUCIBLE_NEMO_TRUNK");
#ifdef __HIPCC__
    const auto trunk_opt = trunk::ParseOption(trunk_spec, exact_);
    native_prefill_ = native_prefill_override ? *native_prefill_override : trunk_opt.native_prefill;
    Require(!exact_ || (native_prefill_ == trunk::NativePrefill::kOff && !load_native_head && !load_native_lossless),
            "native prefill overlay requires non-exact inference");
    Require(!split || (!exact_ && !load_native_head && !load_native_lossless),
            "the two-device split requires non-exact inference without lossless prompt weights");
    Require(!split.distinct_groups || !exact_, "distinct expert groups require non-exact inference");
    runtime_ = split.runtime;
    placement_ = ExpertPlacement(bool(split), split.distinct_groups, split ? split.runtime->options().card_layers : 0, split.hot);
#else
    Require(!split, "the two-device split requires a HIP build");
    placement_ = ExpertPlacement(false, split.distinct_groups, 0);
    Require(!trunk_spec, "CRUCIBLE_NEMO_TRUNK requires a HIP build");
    Require(!native_prefill_override || *native_prefill_override == trunk::NativePrefill::kOff,
            "native prefill requires a HIP build");
    (void)load_native_head;
    (void)load_native_lossless;
#endif
    try {
      load_ = fast::ParseOptions(SwitchText("CRUCIBLE_NEMO_LOAD"));
    } catch (const std::invalid_argument& e) { throw NemoSplitError(std::string("NemoChonk: ") + e.what()); }
    const fast::Trace trace(load_.trace,"nemo");
    ValidateParams(ReadText(root + "/params.json"));
    auto schema = Schema(vision_,raw_bf16_);
    auto index = ParseIndex(ReadText(root + "/consolidated.safetensors.index.json"),schema);
    // Reject incomplete downloads before reserving tens of GiB. Stream checks the reopened files too.
#ifdef __HIPCC__
    std::unordered_map<std::string,uint64_t> offsets;
    fast::Catalog catalog;
#endif
    std::array<uint64_t,4> sizes{};
    for (const auto& [key,t] : schema) sizes[index.at(key)] += t.Bytes();
    for (int i=0;i<4;++i) {
      File file(root + "/" + Shard(i));
      auto header = file.Header();
      Require(file.size-8-header.size() == sizes[i], "incomplete shard");
      const auto entries = ParseNemoHeader(header,schema,sizes[i]);
#ifdef __HIPCC__
      if (load_.fast) catalog.Add(Shard(i),header,entries);
#endif
      for (const auto& e : entries) {
        Require(index.at(e.name) == i, "wrong shard");
#ifdef __HIPCC__
        if (schema.at(e.name).dtype != "U8") offsets.emplace(e.name,8+header.size()+e.start);
#endif
      }
    }
#ifdef __HIPCC__
    if (split.hot) CheckHotList(root,index,offsets);
#endif
    // kResident already counts full BF16 weights plus .qscale_weight, so raw_bf16
    // (which keeps BF16 weights and drops .qscale_weight) is strictly bounded by it.
    auto need = Reservation(context, exact_, vision_, native_prefill_override);
    if (placement_.Reduced()) {
      for (auto& [key,t] : schema) {
        const auto group = SplitExpertGroup(key);
        if (!group || placement_.Loaded(*group)) continue;
        t.resident = false;
        if (!CompactScales(key)) need -= Aligned(t.Bytes());
      }
    }
    DraftOverlay draft(exact_,schema,draft_overlay,draft_overlay_sha256);
    draft_overlay_sha256_ = draft.Sha256Hex();
#ifdef __HIPCC__
    if (split) {
      CheckSplitBudget(schema, split, trunk_opt.dir.empty() ? 0 : trunk::kScratch);
    } else {
      size_t available = 0, total = 0;
      HIP_OK(hipMemGetInfo(&available,&total));
      if (available < need) throw NemoCapacityError("insufficient GPU memory for this context");
    }
    trace("headers checked");
    const bool fast_load = load_.fast && !exact_ && !draft.Loaded() && !load_native_head && !load_native_lossless;
    if (load_.fast && !fast_load)
      std::fprintf(stderr,"NemoChonk: the fast load has no exact mode, draft overlay or lossless prompt weights: stock load\n");
    if (fast_load) {
      FastLoad(root,schema,index,offsets,draft,trunk_opt.dir,std::move(catalog),trace);
    } else {
    if (!trunk_opt.dir.empty()) trunk_.Load(trunk_opt.dir,root,schema);
    trace("shards hashed, trunk loaded");
    if (exact_) {
      PackProjections(root,schema,index,offsets);
    } else {
      PackG64(root,schema,index,offsets,draft);
      if (native_prefill_ != trunk::NativePrefill::kOff || load_native_head) {
        PackNativePrefill(root, schema, index, offsets, native_prefill_, load_native_head, load_native_lossless);
      }
    }
    trace("projections packed");
#else
    Require(!draft.Loaded(), "draft overlay requires a HIP build");
    const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    Require(pages > 0 && page > 0 && uint64_t(pages)*page >= need, "insufficient host memory");
#endif
#ifdef __HIPCC__
    Reserve(schema,index);
    trace("memory reserved");
#else
    Reserve(schema,index);
#endif
    Stream(root,schema,index,[&](const std::string& key, uint64_t offset, const uint8_t* src, size_t size) {
#ifdef __HIPCC__
      if (auto* trained=draft.Find(key,offset,size)) src=trained;
      if (CompactScales(key)) {
        Require(offset==0,"partial expert scale matrix");
        StoreScales(key,PackScales(key,{src,size}));
        return;
      }
#endif
      CheckScales(key,src,size);
#ifdef __HIPCC__
      // The 256-byte arena alignment leaves room for these expanded scalars.
      if (ExpandedScalar(key)) {
        std::array<float,kernels::kGdpHeads> expanded;
        for (size_t j=0;j<size/sizeof(uint16_t);++j)
          expanded[j] = kernels::format::Expand(reinterpret_cast<const uint16_t*>(src)[j]);
        Buffer::Upload(address_.at(key),expanded.data(),size*2);
        return;
      }
      if (placement_.OnExperts(key)) {
        split::Upload(runtime_->Experts(),remote_address_.at(key) + offset,src,size);
        if (!placement_.OnCard(key)) return;
      }
#endif
      Buffer::Upload(address_.at(key) + offset,src,size);
    });
#ifdef __HIPCC__
    }
#endif
    trace("all weights in place");
    MakeTables();
#ifdef __HIPCC__
    draft.Finish();
    if (exact_) {
      kernels::linear::StripeW2<><<<dim3(kLatent/16,kExperts,kMoe+1),256>>>(
          reinterpret_cast<uint8_t* const*>(tables_.Data()));
      HIP_OK(hipGetLastError());
    } else {
      auto rows = placement_.CardRows();
      rows.push_back(kMoe);
      ReorderW2(Experts(0),rows);
      ReorderHotW2();
    }
    if (runtime_) {
      // The remote table holds every group. Its first rows are the loaded ones.
      std::vector<int> rows;
      for (int g=0;g<kMoe;++g) if (placement_.OnExperts(g)) rows.push_back(g);
      runtime_->OnExperts([&] { ReorderW2(remote_.tables,rows); });
    }
    StackFilters();
    // The side streams of the card start on finished weights and zeroed counters.
    if (runtime_) HIP_OK(hipDeviceSynchronize());
    trace("tables and W2 order");
    if (load_.sums) PrintSums(schema);
#endif
  }
  const uint16_t* Bf(const std::string& key) const {
    return reinterpret_cast<const uint16_t*>(address_.at(key));
  }
  // A tensor of the vision tower, on the device that encodes the images: with two devices the experts' one.
  const uint16_t* VisionBf(const std::string& key) const {
#ifdef __HIPCC__
    if (runtime_) return reinterpret_cast<const uint16_t*>(remote_address_.at(key));
#endif
    return Bf(key);
  }
  const float* Float(const std::string& key) const {
    return reinterpret_cast<const float*>(address_.at(key));
  }
  // Two-device split: the trunk experts on the second device. Empty when integrated. In split mode Experts(g) of a trunk
  // group points at null entries, so a card launch that uses them faults at once.
  const SplitTables& Remote() const { return remote_; }
  // True when the MoE layer of this group runs its experts on the card: always when integrated and for the MTP layer. In
  // split mode only for the last local=N layers, which only the test with few distinct groups accepts.
  bool ExpertsOnCard(int group) const { return group >= kMoe || placement_.RunsOnCard(group); }
  const uint8_t* const* Experts(int group) const {
    return reinterpret_cast<const uint8_t* const*>(tables_.Data()) + group*4*kExperts;
  }
  bool HasVision() const noexcept { return vision_; }
  bool RawBf16() const noexcept { return raw_bf16_; }
  const std::string& DraftOverlaySha256() const noexcept { return draft_overlay_sha256_; }
#ifdef __HIPCC__
  const LinJob* Trunk(const std::string& key) const { return trunk_.Find(key); }
  const std::string& TrunkDigest() const { return trunk_.Digest(); }
  trunk::NativePrefill NativePrefill() const noexcept { return native_prefill_; }
  const NativeOverlayBytes& NativeBytes() const noexcept { return native_bytes_; }
  bool HasMx8(const std::string& key) const { return scaled_.contains(key); }
  bool HasLossless(const std::string& key) const { return lossless_.contains(key); }
  bool HasNativeGdp(const std::string& key) const { return native_gdp_.contains(key); }
  bool HasQ8(const std::string& key) const { return grouped_.contains(key); }
  kernels::Mx8Matrix Mx8(const std::string& key) const { return scaled_.at(key); }
  kernels::huffman::View Lossless(const std::string& key) const { return lossless_.at(key); }
  kernels::g64::Matrix NativeGdp(const std::string& key) const { return native_gdp_.at(key); }
  kernels::GdpWeights Gdp(int layer) const { return gdp_[layer]; }
  bool Exact() const { return exact_; }
  kernels::g64::Matrix Q8(const std::string& key) const { return grouped_.at(key); }
#endif
 private:
  const bool exact_;
  const bool vision_;
  const bool raw_bf16_;
  std::string draft_overlay_sha256_;
  fast::Options load_;
#ifdef __HIPCC__
  trunk::Sidecar<Buffer> trunk_;
  using Offsets = std::unordered_map<std::string,uint64_t>;
  kernels::huffman::View LoadLossless(const std::string& key, std::span<const uint16_t> raw) {
    const auto packed = kernels::huffman::Pack(raw);
    uint8_t* words_ptr = lossless_arena_.Alloc(packed.words.size() * sizeof(uint32_t));
    uint8_t* rows_ptr = lossless_arena_.Alloc(packed.rows.size() * sizeof(kernels::huffman::Row));
    uint8_t* table_ptr = lossless_arena_.Alloc(sizeof(packed.table));
    Buffer::Upload(words_ptr, packed.words.data(), packed.words.size() * sizeof(uint32_t));
    Buffer::Upload(rows_ptr, packed.rows.data(), packed.rows.size() * sizeof(kernels::huffman::Row));
    Buffer::Upload(table_ptr, packed.table.data(), sizeof(packed.table));
    const kernels::huffman::View view{
        reinterpret_cast<const uint32_t*>(words_ptr),
        reinterpret_cast<const kernels::huffman::Row*>(rows_ptr),
        reinterpret_cast<const uint32_t*>(table_ptr),
        unsigned(packed.words.size()),
        unsigned(packed.rows.size()),
        packed.escape_bits};
    lossless_[key] = view;
    return view;
  }
  void PackG64(const std::string& root, Layout& schema, const Index& index, const Offsets& offsets, DraftOverlay& draft,
               DenseFeed* feed = nullptr) {
    // Pre-size one contiguous GPU arena for all Q4/Q5/Q6/Q8 projections (1 BO instead of ~168 BOs).
    constexpr int high = kHeadRows;
    const size_t grouped_total = GroupedArenaBytes(schema);
    if (grouped_total) grouped_arena_.Allocate(grouped_total);
    size_t grouped_pos = 0;
    auto alloc_grouped = [&](const std::string& key, int n, int k, int bits = 8) -> kernels::g64::Matrix& {
      const size_t count = size_t(n) * size_t(k);
      const size_t bytes = count * size_t(bits) / 8;
      const size_t span = GroupedMatrixBytes(n, k, bits);
      Require(grouped_pos + span <= grouped_total, "grouped arena overflow");
      uint8_t* ptr = grouped_arena_.Data() + grouped_pos;
      grouped_pos += span;
      auto& view = grouped_[key];
      view = {ptr, reinterpret_cast<uint16_t*>(ptr + bytes), n, k,
              bits == 8 && k == kWidth && n != kVocab && n % 128 == 0, bits};
      return view;
    };

    Buffer source(kStage), scales(kStage/16), error(sizeof(int));
    std::vector<uint16_t> raw(feed ? 0 : kStage/2);
    std::vector<float> qs(feed ? 0 : kStage/64);
    error.Zero(sizeof(int));
    auto* bad=reinterpret_cast<int*>(error.Data());
    auto* w=reinterpret_cast<uint16_t*>(source.Data());
    auto read=[&](const std::string& name, size_t start, size_t bytes, void* dst) {
      File file(root+"/"+Shard(index.at(name)));
      file.Read(offsets.at(name)+start,dst,bytes);
      schema.at(name).resident=false;
    };
    auto load=[&](const std::string& name, size_t start, size_t bytes, void* host, void* device) {
      if (feed) {
        feed->Take(name,start,bytes).Send(device,bytes);
        schema.at(name).resident=false;
        return;
      }
      read(name,start,bytes,host);
      Buffer::Upload(device,host,bytes);
    };
    // Pack complete rows into the final allocation. The two heads share
    // one BF16 upload per slice, without a second read of the checkpoint.
    auto append=[&](const std::string& key, kernels::g64::Matrix dst, int first, int source_row=0) {
      const auto name=key+".weight", scale=key+".qscale_weight";
      const int n=std::min(dst.n-first,int(schema.at(name).shape[0])-source_row), k=dst.k;
      const int step=PackRows(n,k,feed!=nullptr);
      for (int i=0;i<n;i+=step) {
        const int rows=std::min(n-i,step);
        const size_t start=size_t(source_row+i)*k, count=size_t(rows)*k;
        auto* trained=draft.Find(name,start*2,count*2);
        if (trained) {
          schema.at(name).resident=false;
          if (schema.contains(scale)) schema.at(scale).resident=false;
          Buffer::Upload(w,trained,count*2);
        } else {
          load(name,start*2,count*2,raw.data(),w);
        }
        // The drafter file already supplies the learned BF16 values.
        if (!trained && schema.contains(scale)) {
          // Match the official projection before requantizing. The BF16
          // source already carries the exponent, not an unscaled FP8 code.
          load(scale,start/8,count/8,qs.data(),scales.Data());
          HIP_OK(kernels::PrepareDense(w,reinterpret_cast<float*>(scales.Data()),count,bad,nullptr));
        }
        const size_t offset=size_t(first+i)*k;
        if (dst.bits==8) {
          HIP_OK(kernels::g64::Pack<false>(w,{dst.values+offset,dst.scales+offset/64,rows,k,dst.panel},bad));
        } else {
          // Each slice starts at a panel boundary in both bit planes.
          auto* extra=dst.values+size_t(dst.n)*k/2+offset*(dst.bits-4)/8;
          HIP_OK(kernels::g64::PackLow(w,{dst.values+offset/2,dst.scales+offset/32,rows,k,false,dst.bits,0,dst.row_major},bad,extra));
        }
      }
      return n;
    };
    for (size_t i=0;i<kPattern.size();++i) if (kPattern[i]=='M') {
      const auto p="layers."+std::to_string(i)+".attention.";
      if (schema.at(p+"wq.weight").resident) {
        auto& input = alloc_grouped(p+"input", kernels::kGdpInput, kWidth, 4);
        int first=0;
        for (auto part:{"wq","wk","wv","wo_gate"}) first+=append(p+part,input,first);
      }
      auto& logits = alloc_grouped(p+"logits", kernels::kGdpLogits, kWidth, 8);
      const int beta_start=append(p+"w_decay",logits,0);
      append(p+"w_beta",logits,beta_start);
    }
    for (const auto& [name,t]:schema) {
      if (!PacksGrouped(name,t)) continue;
      const auto key=name.substr(0,name.size()-7);
      if (key=="output") {
        auto& head = alloc_grouped(key, high, kWidth, 8);
        head.panel = false;
        append(key, head, 0);
        auto& tail = alloc_grouped("output_tail", kVocab - high, kWidth, 6);
        tail.row_major = true;
        append(key, tail, 0, high);
        continue;
      }
      const int bits=ProjectionBits(key,int(t.shape[0]),int(t.shape[1]));
      append(key, alloc_grouped(key, int(t.shape[0]), int(t.shape[1]), bits), 0);
    }
    Require(grouped_pos == grouped_total, "grouped arena size mismatch");
    int invalid;
    Buffer::Fetch(&invalid,bad,sizeof(invalid));
    Require(!invalid,"invalid projection weight or scale");
  }
  void PackNativePrefill(const std::string& root, const Layout& schema, const Index& index,
                         const Offsets& offsets, trunk::NativePrefill mode, bool load_head,
                         bool load_lossless, DenseFeed* feed = nullptr) {
    const bool want_mx8 = trunk::NativePrefillNeedsMx8(mode);
    const bool want_bf16 = trunk::NativePrefillNeedsBf16(mode);
    const size_t max_count = size_t(kDenseWidth) * kWidth;
    Buffer source, scales, error;
    if (want_mx8 || (want_bf16 && !load_lossless)) {
      source.Allocate(max_count * 2);
      error.Allocate(sizeof(int));
      error.Zero(sizeof(int));
    }
    if (want_mx8) scales.Allocate(max_count / 8);

    // Pre-size single contiguous arena for all MXFP8 native prefill weights (1 BO instead of 152 BOs).
    const size_t scaled_total = want_mx8 ? NativeMx8Bytes(schema) : 0;
    if (scaled_total) scaled_arena_.Allocate(scaled_total);
    size_t scaled_pos = 0;

    auto read = [&](const std::string& name, void* dst) {
      const auto& t = schema.at(name);
      File file(root + "/" + Shard(index.at(name)));
      file.Read(offsets.at(name), dst, t.Bytes());
    };
    // `host`: scratch of the stock load, any element type.
    auto load = [&](const std::string& name, auto& host, void* device) {
      const auto bytes = schema.at(name).Bytes();
      if (feed) return feed->Take(name, 0, bytes).Send(device, bytes);
      host.resize(bytes / sizeof(host[0]));
      read(name, host.data());
      Buffer::Upload(device, host.data(), bytes);
    };

    // Compact Q5_G32 (wq/wv/wo_gate) + Q4_G32 (wk, matching full-k54 decode precision) + Q6_G32 (wo)
    // in one single GPU arena (1 BO, 1,197 MiB vs 2,869 MiB Huffman). MoE/indexer/logits reuse grouped_ Q8_G64.
    if (want_bf16 && !load_lossless) {
      const size_t gdp_total = NativeGdpBytes([&](const std::string& key) { return grouped_.contains(key); });
      if (gdp_total) native_gdp_arena_.Allocate(gdp_total);
      size_t gdp_pos = 0;
      auto alloc_gdp = [&](const std::string& key, int n, int k, int bits) -> kernels::g64::Matrix {
        const size_t count = size_t(n) * size_t(k);
        const size_t bytes = count * size_t(bits) / 8;
        const size_t span = GroupedMatrixBytes(n, k, bits);
        Require(gdp_pos + span <= gdp_total, "native GDP arena overflow");
        uint8_t* ptr = native_gdp_arena_.Data() + gdp_pos;
        gdp_pos += span;
        kernels::g64::Matrix m{ptr, reinterpret_cast<uint16_t*>(ptr + bytes), n, k, false, bits};
        native_gdp_[key] = m;
        native_bytes_.bf16_gdp += span;
        return m;
      };
      auto* bad = reinterpret_cast<int*>(error.Data());
      auto* w_dev = reinterpret_cast<uint16_t*>(source.Data());
      std::vector<uint16_t> raw;
      for (size_t i = 0; i < kPattern.size(); ++i) if (kPattern[i] == 'M') {
        const auto p = "layers." + std::to_string(i) + ".attention.";
        for (const auto& [part, rows, bits] : kNativeGdpParts) {
          const auto dst = alloc_gdp(p + part, rows, kWidth, bits);
          const size_t count = size_t(rows) * kWidth;
          load(p + part + ".weight", raw, w_dev);
          uint8_t* extra = bits > 4 ? (dst.values + count / 2) : nullptr;
          HIP_OK(kernels::g64::PackLow(w_dev, dst, bad, extra));
        }
        if (!grouped_.contains(p + "wo")) {
          const auto dst_wo = alloc_gdp(p + "wo", kWidth, 1536, 6);
          const size_t count = size_t(kWidth) * 1536;
          load(p + "wo.weight", raw, w_dev);
          uint8_t* extra = dst_wo.values + count / 2;
          HIP_OK(kernels::g64::PackLow(w_dev, dst_wo, bad, extra));
        }
      }
      Require(gdp_pos == gdp_total, "native GDP arena size mismatch");
    }

    for (const auto& [name, t] : schema) {
      if (t.dtype != "BF16" || t.shape.size() != 2 || !name.ends_with(".weight") ||
          schema::IsVisionTensor(name)) continue;
      const auto key = name.substr(0, name.size() - 7);
      const bool is_head = (key == "output");
      if (!key.starts_with("layers.") && !(load_head && is_head)) continue;
      const auto scale = key + ".qscale_weight";
      const int n = int(t.shape[0]), k = int(t.shape[1]);
      if (schema.contains(scale)) {
        if (!want_mx8) continue;
        std::vector<uint16_t> raw;
        std::vector<float> qs;
        load(name, raw, source.Data());
        load(scale, qs, scales.Data());
        const size_t count = size_t(n) * k;
        const size_t span = ScaledMatrixBytes(n, k);
        Require(scaled_pos + span <= scaled_total, "scaled arena overflow");
        uint8_t* dst = scaled_arena_.Data() + scaled_pos;
        scaled_pos += span;
        const bool striped = (k == kInner);
        HIP_OK(kernels::PackMx8(reinterpret_cast<uint16_t*>(source.Data()),
                                reinterpret_cast<float*>(scales.Data()),
                                dst, dst + count, n, k,
                                reinterpret_cast<int*>(error.Data()), nullptr, striped));
        scaled_[key] = {dst, dst + count, n, k, striped};
        const uint64_t bytes = uint64_t(count) + uint64_t(count) / 32;
        if (key.find(".indexer.") != std::string::npos) native_bytes_.mx8_indexer += bytes;
        else if (key.find(".attention.") != std::string::npos) native_bytes_.mx8_dsa += bytes;
        else if (key.find(".shared_experts.") != std::string::npos) native_bytes_.mx8_shared += bytes;
        else native_bytes_.mx8_dense += bytes;
      } else if ((want_bf16 && load_lossless && LosslessProjection(key, k)) || (load_head && is_head)) {
        std::vector<uint16_t> raw(size_t(n) * k);
        read(name, raw.data());
        const auto view = LoadLossless(key, raw);
        const uint64_t bytes = uint64_t(view.word_count) * 4 +
                               uint64_t(view.rows) * sizeof(kernels::huffman::Row) +
                               kernels::huffman::kTableSize * sizeof(uint32_t);
        if (is_head) native_bytes_.bf16_head += bytes;
        else if (key.find(".indexer.") != std::string::npos) native_bytes_.bf16_indexer += bytes;
        else if (key.ends_with(".w_decay") || key.ends_with(".w_beta")) native_bytes_.bf16_gdp_logits += bytes;
        else if (key.find(".attention.") != std::string::npos) native_bytes_.bf16_gdp += bytes;
        else native_bytes_.bf16_routed += bytes;
      }
    }
    Require(!want_mx8 || scaled_pos == scaled_total, "scaled arena size mismatch");
    if (want_mx8 || (want_bf16 && !load_lossless)) {
      int bad = 0;
      Buffer::Fetch(&bad, error.Data(), sizeof(bad));
      Require(!bad, "invalid native prefill weight or scale");
    }
  }
  void PackProjections(const std::string& root, Layout& schema, const Index& index,
                       const std::unordered_map<std::string,uint64_t>& offsets) {
    const size_t max_count = size_t(kDenseWidth)*kWidth;
    Buffer source(max_count*2), scales(max_count/8), error(sizeof(int));
    error.Zero(sizeof(int));
    size_t scaled_total = 0;
    if (!raw_bf16_) {
      for (const auto& [name, t] : schema) {
        if (!t.resident || t.dtype != "BF16" || t.shape.size() != 2 || !name.ends_with(".weight") ||
            schema::IsVisionTensor(name)) continue;
        const auto key = name.substr(0, name.size() - 7);
        if (schema.contains(key + ".qscale_weight")) {
          scaled_total += ScaledMatrixBytes(int(t.shape[0]), int(t.shape[1]));
        }
      }
      if (scaled_total) scaled_arena_.Allocate(scaled_total);
    }
    size_t scaled_pos = 0;
    auto read = [&](const std::string& name, void* dst) {
      auto& t = schema.at(name);
      File file(root+"/"+Shard(index.at(name)));
      file.Read(offsets.at(name),dst,t.Bytes());
      t.resident = false;  // Stream still checks the header, but skips this payload.
    };
    for (const auto& [name,t] : schema) {
      if (!t.resident || t.dtype!="BF16" || t.shape.size()!=2 || !name.ends_with(".weight") ||
          schema::IsVisionTensor(name)) continue;
      const auto key = name.substr(0,name.size()-7);
      const auto scale = key+".qscale_weight";
      const int n = int(t.shape[0]), k = int(t.shape[1]);
      if (schema.contains(scale)) {
        // The BF16 oracle streams the original matrix into the regular arena.
        if (raw_bf16_) continue;
        std::vector<uint16_t> raw(size_t(n)*k);
        std::vector<float> qs(raw.size()/32);
        read(name,raw.data());
        read(scale,qs.data());
        Buffer::Upload(source.Data(),raw.data(),t.Bytes());
        Buffer::Upload(scales.Data(),qs.data(),qs.size()*sizeof(float));
        const size_t count = size_t(n)*k;
        const size_t span = ScaledMatrixBytes(n, k);
        Require(scaled_pos + span <= scaled_total, "exact scaled arena overflow");
        uint8_t* dst = scaled_arena_.Data() + scaled_pos;
        scaled_pos += span;
        const bool striped = (k == kInner);
        HIP_OK(kernels::PackMx8(reinterpret_cast<uint16_t*>(source.Data()),
                                reinterpret_cast<float*>(scales.Data()),
                                dst, dst + count, n, k,
                                reinterpret_cast<int*>(error.Data()), nullptr, striped));
        scaled_[key] = {dst, dst + count, n, k, striped};
      } else if (LosslessProjection(key,k)) {
        std::vector<uint16_t> raw(size_t(n)*k);
        read(name,raw.data());
        LoadLossless(key, raw);
      }
    }
    Require(scaled_pos == scaled_total, "exact scaled arena size mismatch");
    int bad;
    Buffer::Fetch(&bad,error.Data(),sizeof(bad));
    Require(!bad,"invalid MXFP8 weight or scale");
  }
  void StackFilters() {
    filters_.Allocate(kGdp*kernels::kGdpChannels*4*sizeof(uint16_t));
    auto* dst = reinterpret_cast<uint16_t*>(filters_.Data());
    int layer = 0;
    for (size_t i=0;i<kPattern.size();++i) if (kPattern[i]=='M') {
      auto p = "layers."+std::to_string(i)+".attention.";
      gdp_[layer++] = {dst,Bf(p+"o_norm.weight"),Float(p+"decay.A_log"),Float(p+"decay.dt_bias")};
      for (auto [part,count] : {std::pair{"q",3072},{"k",9216},{"v",4608}}) {
        Buffer::Copy(dst,Bf(p+part+"_conv1d.weight"),count*4*sizeof(uint16_t));
        dst += count*4;
      }
    }
  }
  // Decode skips zero inputs, which needs W2 by columns. Reorder it in place.
  // The scratch copy holds a few experts and is free again after the load.
  // Runs on the current device. `rows`: the groups of the table to reorder, each matrix once.
  static void ReorderW2(const uint8_t* const* tables, const std::vector<int>& rows) {
    constexpr int batch=32;
    static_assert(kExperts%batch==0);
    Buffer work(size_t(batch)*kernels::w2::kBytes);
    // The load owns these planes. Every later reader sees them as constant.
    auto* planes=const_cast<uint8_t* const*>(tables);
    for (int group : rows)
      for (int i=0;i<kExperts;i+=batch)
        HIP_OK(kernels::sparse::Reorder(planes,(group*4+2)*kExperts+i,batch,work.Data(),nullptr));
    HIP_OK(hipDeviceSynchronize());
  }

  // The same for the hot experts, which lie anywhere in their groups: a table of their planes alone.
  void ReorderHotW2() const {
    constexpr int batch=32;
    std::vector<uint8_t*> planes;
    for (const auto& id : placement_.HotStored())
      planes.push_back(address_.at(GroupPrefix(id.group) + ".experts." + std::to_string(id.expert) + ".w2.weight"));
    if (planes.empty()) return;
    Buffer work(size_t(batch)*kernels::w2::kBytes), table(planes.size()*sizeof(void*));
    Buffer::Upload(table.Data(),planes.data(),planes.size()*sizeof(void*));
    for (int i=0;i<int(planes.size());i+=batch)
      HIP_OK(kernels::sparse::Reorder(reinterpret_cast<uint8_t* const*>(table.Data()),i,
                                      std::min(batch,int(planes.size())-i),work.Data(),nullptr));
    HIP_OK(hipDeviceSynchronize());
  }
  // A list of another checkpoint would only cost time, but nobody would see why the gain is missing.
  void CheckHotList(const std::string& root, const Index& index, const std::unordered_map<std::string,uint64_t>& offsets) const {
    Sha256 hash;
    std::array<float,kExperts> biases;
    for (int g=0;g<kMoe;++g) {
      const auto key = GroupPrefix(g) + ".router_biases";
      File(root + "/" + Shard(index.at(key))).Read(offsets.at(key),biases.data(),sizeof(biases));
      hash.Update(reinterpret_cast<const uint8_t*>(biases.data()),sizeof(biases));
    }
    const auto found = hash.HexDigest(), &wanted = placement_.HotList().routers;
    if (found != wanted)
      throw NemoSplitError("NemoChonk: hot=" + runtime_->options().hot + " was made for another checkpoint (routers " +
                           wanted.substr(0,12) + ", this one has " + found.substr(0,12) + ")");
  }

  // Refuse before the first weight is read. In loopback both sides share the memory of one device.
  void CheckSplitBudget(const Layout& schema, const SplitLoad& split, uint64_t trunk_scratch) const {
    auto needs = SplitWeightNeeds(schema, placement_, native_prefill_, trunk_scratch);
    needs.insert(needs.end(), split.later.begin(), split.later.end());
    split::Room room{0, split::FreeBytes(runtime_->Experts()), 0, split.experts_reserve};
    if (runtime_->Loopback()) {
      for (auto& need : needs) need.card = false;
    } else {
      room.card_free = split::FreeBytes(split::Runtime::Card());
      room.card_reserve = split.card_reserve;
    }
    const auto refusal = split::BudgetRefusal(needs, room);
    if (!refusal.empty()) throw NemoCapacityError(refusal);
  }

  // The number of escape words depends on the matrix. Grow the scale
  // storage in slabs instead of scanning the checkpoint twice or making
  // one device allocation per expert. No matrix crosses a slab boundary.
  template<class Memory> struct ScaleSlabs {
    std::deque<Memory> slabs;
    size_t free = 0;
    // `where`: the leading constructor arguments of Memory, before the size.
    template<class... Where> uint8_t* Take(size_t bytes, size_t slab, Where... where) {
      Require(bytes<=slab,"oversized scale matrix");
      if (bytes>free) {
        slabs.emplace_back(where...,slab);
        free=slab;
      }
      free-=bytes;
      return slabs.back().Data()+free;
    }
  };
  void StoreScales(const std::string& key, std::span<const uint32_t> words) {
    if (placement_.OnExperts(key)) split::Upload(runtime_->Experts(),PlaceScales(key,words.size_bytes(),true),words.data(),words.size_bytes());
    if (placement_.OnCard(key)) Buffer::Upload(PlaceScales(key,words.size_bytes(),false),words.data(),words.size_bytes());
  }
  uint8_t* PlaceScales(const std::string& key, size_t size, bool remote) {
    const auto slab=[](size_t used) { return used<3 ? kScaleSlab : kScaleSlabMore; };
    const auto bytes=Aligned(size);
    if (load_.sums) scale_bytes_[key]=size;
    // In split mode the card holds little more than the scales of the MTP layer.
    auto* dest=remote ? remote_scales_.Take(bytes,slab(remote_scales_.slabs.size()),runtime_->Experts())
                      : card_scales_.Take(bytes,runtime_ ? kScaleSlabMore : slab(card_scales_.slabs.size()));
    (remote ? remote_address_ : address_).emplace(key,dest);
    return dest;
  }

  // One reader of the fast load: pinned memory for a batch, and a stream for each device. The thread that uses it creates it.
  struct Reader {
    static constexpr size_t kSide = 1 << 20;  // converted scalars
    uint8_t* stage = nullptr;
    size_t side = 0;
    hipStream_t card = nullptr, experts = nullptr;
    int device = -1;
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    explicit Reader(split::Runtime* runtime) {
      HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&stage),fast::kBatchBytes+kSide,hipHostMallocPortable));
      HIP_OK(hipStreamCreateWithFlags(&card,hipStreamNonBlocking));
      if (!runtime) return;
      device=runtime->Experts();
      const split::DeviceScope scope(device);
      HIP_OK(hipStreamCreateWithFlags(&experts,hipStreamNonBlocking));
    }
    ~Reader() {
      if (experts) { HIP_OK_CLEANUP(hipStreamSynchronize(experts)); HIP_OK_CLEANUP(hipStreamDestroy(experts)); }
      if (card) { HIP_OK_CLEANUP(hipStreamSynchronize(card)); HIP_OK_CLEANUP(hipStreamDestroy(card)); }
      if (stage) HIP_OK_CLEANUP(hipHostFree(stage));
    }
    void Send(bool remote, void* dst, const void* src, size_t bytes) {
      if (!remote) { HIP_OK(hipMemcpyAsync(dst,src,bytes,hipMemcpyHostToDevice,card)); return; }
      const split::DeviceScope scope(device);
      HIP_OK(hipMemcpyAsync(dst,src,bytes,hipMemcpyHostToDevice,experts));
    }
    void Wait() {
      if (experts) HIP_OK(hipStreamSynchronize(experts));
      HIP_OK(hipStreamSynchronize(card));
      side=0;
    }
  };

  // The same memory contents as the stock load, in one pass over the shards: the trunk file, the packed projections and
  // the tensors that go to a device as they are load at the same time.
  void FastLoad(const std::string& root, Layout& schema, const Index& index, const Offsets& offsets, DraftOverlay& draft,
                const std::string& trunk_dir, fast::Catalog catalog, const fast::Trace& trace) {
    trunk::VerifyBaseIndex(root);
    fast::Source source(root,load_.mirror,std::move(catalog),"NemoChonk");
    // The trunk says which shards it belongs to. Without one only the official shards are known.
    const auto shards=trunk_dir.empty() ? trunk::OfficialShards()
                                        : trunk::Pack().ValidateIndex(ReadText(trunk_dir+"/"+trunk::kIndex)).shards;
    const std::array<const char*,4> pinned{shards[0].c_str(),shards[1].c_str(),shards[2].c_str(),shards[3].c_str()};
    source.Verify(load_.receipt,pinned);
    trace("shards bound to the checkpoint");
    const auto drop=[](Layout& layout, const std::string& key) {
      layout.at(key+".weight").resident=false;
      if (const auto scale=layout.find(key+".qscale_weight"); scale!=layout.end()) scale->second.resident=false;
    };
    if (!trunk_dir.empty())
      for (const auto& m : trunk::Schedule()) for (const auto& key : m.sources) drop(schema,key);
    Layout rest=schema;
    for (const auto& [name,t] : schema) if (PacksGrouped(name,t)) drop(rest,name.substr(0,name.size()-7));

    fast::Queue queue(fast::PlanBatches(source.Tensors(),[&](const std::string& name) { return rest.at(name).resident; }),source);
    const auto& items=source.Tensors().items;
    std::vector<std::vector<uint32_t>> words(items.size());
    const int copies=source.HasMirror() ? std::max(4,load_.threads/2) : 0, count=load_.threads+copies;
    std::vector<std::unique_ptr<Reader>> readers;
    readers.resize(size_t(count));
    std::atomic<bool> placed{false};
    std::atomic<size_t> ahead{0};
    fast::Crew crew;
    if (!trunk_dir.empty()) crew.Start([&] {
      Layout unused=rest;
      trunk_.Load(trunk_dir,root,unused,true);
      trace("trunk loaded");
    });
    crew.Start([&] {
      Reserve(rest,index);
      placed=true;
      trace("memory reserved");
    });
    fast::ReadAll(source,queue,load_.threads,copies,crew,
      [&](int w, size_t bytes) {
        auto& reader=readers[size_t(w)];
        Require(bytes<=fast::kBatchBytes,"a batch is larger than its buffer");
        if (reader) return reader->stage;
        reader=std::make_unique<Reader>(runtime_);
        // The large reservations take a while. Bring the first batches into the page cache meanwhile.
        while (!placed && !crew.stop) {
          const size_t i=ahead++;
          if (w>=load_.threads || i>=queue.Size()/8) std::this_thread::sleep_for(std::chrono::milliseconds(1));
          else source.ReadRaw(queue[i].shard,queue[i].at,reader->stage,queue[i].bytes);
        }
        return reader->stage;
      },
      [&](int w, const fast::Batch& b, const uint8_t* bytes) {
        auto& reader=*readers[size_t(w)];
        for (uint32_t i=b.first;i<b.first+b.count;++i) {
          const auto& [key,extent]=items[i];
          const auto* src=bytes+(extent.at+b.start-b.at);
          const size_t size=b.count==1 ? b.bytes : extent.bytes;
          if (CompactScales(key)) {
            words[i]=PackScales(key,{src,size});
            continue;
          }
          CheckScales(key,src,size);
          if (ExpandedScalar(key)) {
            auto* wide=reinterpret_cast<float*>(reader.stage+fast::kBatchBytes+reader.side);
            reader.side+=Aligned(size*2);
            Require(b.start==0 && reader.side<=Reader::kSide,"too many scalars in one batch");
            for (size_t j=0;j<size/2;++j) wide[j]=kernels::format::Expand(reinterpret_cast<const uint16_t*>(src)[j]);
            reader.Send(false,address_.at(key),wide,size*2);
            continue;
          }
          if (placement_.OnExperts(key)) reader.Send(true,remote_address_.at(key)+b.start,src,size);
          if (placement_.OnCard(key)) reader.Send(false,address_.at(key)+b.start,src,size);
        }
        reader.Wait();
      });

    {
      DenseFeed feed(source,PackReads(schema,trunk::NativePrefillNeedsMx8(native_prefill_),trunk::NativePrefillNeedsBf16(native_prefill_)),4,6);
      PackG64(root,schema,index,offsets,draft,&feed);
      if (native_prefill_!=trunk::NativePrefill::kOff)
        PackNativePrefill(root,schema,index,offsets,native_prefill_,false,false,&feed);
      feed.Finish();
      trace("projections packed");
    }
    crew.Join();
    trace("tensors read");
    for (const auto& [key,t] : schema) Require(t.resident==rest.at(key).resident,"the fast load and the packing disagree");
    UploadScales(items,words,readers);
  }
  // The packed scales get the addresses of the stock load. Neighbors in a slab go up in one copy.
  void UploadScales(const std::vector<fast::Catalog::Item>& items, const std::vector<std::vector<uint32_t>>& words,
                    const std::vector<std::unique_ptr<Reader>>& readers) {
    struct Piece { uint8_t* dest; const std::vector<uint32_t>* words; };
    struct Run { bool remote; std::vector<Piece> pieces; size_t bytes; };
    std::array<std::vector<Run>,2> runs;
    const auto add=[&](size_t i, bool remote) {
      const size_t size=words[i].size()*4, bytes=Aligned(size);
      auto* dest=PlaceScales(items[i].name,size,remote);
      auto& list=runs[remote];
      if (list.empty() || list.back().pieces.back().dest!=dest+bytes || list.back().bytes+bytes>fast::kBatchBytes) list.push_back({remote,{},0});
      list.back().pieces.push_back({dest,&words[i]});
      list.back().bytes+=bytes;
    };
    for (size_t i=0;i<items.size();++i) if (!words[i].empty()) {
      if (placement_.OnExperts(items[i].name)) add(i,true);
      if (placement_.OnCard(items[i].name)) add(i,false);
    }
    auto& all=runs[0];
    all.insert(all.end(),runs[1].begin(),runs[1].end());
    std::atomic<size_t> next{0};
    fast::Crew crew;
    for (const auto& reader : readers) if (reader) crew.Start([&,r=reader.get()] {
      for (size_t i;!crew.stop && (i=next++)<all.size();) {
        auto* base=all[i].pieces.back().dest;  // slabs fill downwards
        std::memset(r->stage,0,all[i].bytes);
        for (const auto& p : all[i].pieces) std::memcpy(r->stage+(p.dest-base),p.words->data(),p.words->size()*4);
        r->Send(all[i].remote,base,r->stage,all[i].bytes);
        r->Wait();
      }
    });
    crew.Join();
  }
  static std::vector<uint32_t> PackScales(const std::string& key, std::span<const uint8_t> raw) {
    return key.ends_with(".w2.weight_scale") ? kernels::expert_scales::Pack<true>(kernels::w2::OrderScales(raw))
                                             : kernels::expert_scales::Pack<false>(raw);
  }

  // Checksums of the weights in device memory, by name and without the padding: equal lines mean equal weights.
  void PrintSums(const Layout& schema) const {
    std::vector<uint8_t> host;
    std::map<std::string,std::map<std::string,uint32_t>> groups;
    const auto add=[&](const char* group, const std::string& key, bool remote, const void* p, size_t bytes) {
      host.resize(bytes);
      if (remote) split::Fetch(runtime_->Experts(),host.data(),p,bytes); else Buffer::Fetch(host.data(),p,bytes);
      groups[group][key]=fast::BlockSum(host.data(),bytes);
    };
    const auto size=[&](const std::string& key) {
      if (const auto it=scale_bytes_.find(key);it!=scale_bytes_.end()) return it->second;
      return size_t(schema.at(key).Bytes())*(ExpandedScalar(key) ? 2 : 1);
    };
    for (const auto& [key,p] : remote_address_) add(schema::IsVisionTensor(key) ? "vision tower" : "experts device",key,true,p,size(key));
    for (const auto& [key,p] : address_) add("card tensors",key,false,p,size(key));
    for (const auto& [key,m] : grouped_) add("card grouped",key,false,m.values,GroupedBytes(m));
    for (const auto& [key,m] : native_gdp_) add("card prompt GDP",key,false,m.values,GroupedBytes(m));
    for (const auto& [key,m] : scaled_) add("card prompt MXFP8",key,false,m.values,size_t(m.n)*m.k*33/32);
    if (trunk_.Data()) add("card trunk","arena",false,trunk_.Data(),trunk::Pack{}.Resident());
    add("card filters","all",false,filters_.Data(),kGdp*kernels::kGdpChannels*4*sizeof(uint16_t));
    for (const auto& [group,sums] : groups) {
      Sha256 hash;
      for (const auto& [key,sum] : sums) {
        hash.Update(reinterpret_cast<const uint8_t*>(key.data()),key.size());
        hash.Update(reinterpret_cast<const uint8_t*>(&sum),4);
      }
      std::fprintf(stderr,"nemo load sums: %s: %zu tensors %s\n",group.c_str(),sums.size(),hash.HexDigest().c_str());
    }
  }
  static size_t GroupedBytes(const kernels::g64::Matrix& m) {
    const size_t count=size_t(m.n)*m.k;
    return count*m.bits/8+count/(m.bits==8 ? 32 : 16);
  }
  std::unordered_map<std::string,size_t> scale_bytes_;  // only for the checksums
  ScaleSlabs<Buffer> card_scales_;
  Buffer grouped_arena_;
  std::unordered_map<std::string,kernels::g64::Matrix> grouped_;
  Buffer native_gdp_arena_;
  std::unordered_map<std::string,kernels::g64::Matrix> native_gdp_;
  Buffer filters_;
  std::array<kernels::GdpWeights,kGdp> gdp_;
  Buffer scaled_arena_;
  std::unordered_map<std::string,kernels::Mx8Matrix> scaled_;
  DeviceSlabArena lossless_arena_;
  std::unordered_map<std::string,kernels::huffman::View> lossless_;
  trunk::NativePrefill native_prefill_ = trunk::NativePrefill::kOff;
  NativeOverlayBytes native_bytes_{};
#endif
  static bool ExpandedScalar(const std::string& key) {
    return key.ends_with(".A_log") || key.ends_with(".dt_bias") || key.ends_with("_logit");
  }
  bool CompactScales([[maybe_unused]] const std::string& key) const {
#ifdef __HIPCC__
    return !exact_ && key.ends_with(".weight_scale");
#else
    return false;
#endif
  }
  void Reserve(const Layout& schema, const Index& index) {
    std::array<uint64_t,4> sizes{}, remote{};
    for (const auto& [key,t] : schema) {
      if (!t.resident || CompactScales(key)) continue;
      if (placement_.OnCard(key)) sizes[index.at(key)] += Aligned(t.Bytes());
      if (placement_.OnExperts(key)) remote[index.at(key)] += Aligned(t.Bytes());
    }
    for (int i=0; i<4; ++i) {
      if (sizes[i]) arenas_[i].Allocate(sizes[i]);
#ifdef __HIPCC__
      if (remote[i]) remote_arenas_[i] = split::DeviceMemory(runtime_->Experts(),remote[i]);
#endif
    }
    for (const auto& [key,t] : schema) {
      if (!t.resident || CompactScales(key)) continue;
      auto i = index.at(key);
      if (placement_.OnCard(key)) {
        sizes[i] -= Aligned(t.Bytes());
        address_.emplace(key,arenas_[i].Data()+sizes[i]);
      }
#ifdef __HIPCC__
      if (placement_.OnExperts(key)) {
        remote[i] -= Aligned(t.Bytes());
        remote_address_.emplace(key,remote_arenas_[i].Data()+remote[i]);
      }
#endif
    }
  }
  using Addresses = std::unordered_map<std::string,uint8_t*>;
  static void AppendGroup(std::vector<const uint8_t*>& pointers, const Addresses& address, const std::string& prefix) {
    for (const auto* name : {".w1.weight",".w1.weight_scale",".w2.weight",".w2.weight_scale"})
      for (int i=0;i<kExperts;++i)
        pointers.push_back(address.at(prefix + ".experts." + std::to_string(i) + name));
  }
  void AppendHot(std::vector<const uint8_t*>& pointers, int group) const {
    const auto prefix = GroupPrefix(placement_.Source(group)) + ".experts.";
    for (const auto* name : {".w1.weight",".w1.weight_scale",".w2.weight",".w2.weight_scale"})
      for (int i=0;i<kExperts;++i)
        pointers.push_back(placement_.Hot(group,i) ? address_.at(prefix + std::to_string(i) + name) : nullptr);
  }
  static std::string GroupPrefix(int group) { return "layers." + std::to_string(SplitGroupLayer(group)); }
  void MakeTables() {
    std::vector<const uint8_t*> pointers;
    for (int g=0;g<kMoe;++g) {
      // A card launch that uses a remote expert must fault, so its entries are null.
      if (placement_.RunsOnCard(g)) AppendGroup(pointers,address_,GroupPrefix(placement_.Source(g)));
      else AppendHot(pointers,g);
    }
    AppendGroup(pointers,address_,"mtp_layers.0");
    Require(pointers.size()*sizeof(void*) == kTables,"incorrect expert layout");
    tables_.Allocate(kTables);
    Buffer::Upload(tables_.Data(),pointers.data(),kTables);
#ifdef __HIPCC__
    if (runtime_) MakeRemoteTables();
#endif
  }
#ifdef __HIPCC__
  // The table of the trunk groups and a copy of each layer's expert norm, in one allocation.
  void MakeRemoteTables() {
    std::vector<const uint8_t*> pointers;
    for (int g=0;g<kMoe;++g) AppendGroup(pointers,remote_address_,GroupPrefix(placement_.Source(g)));
    const int device = runtime_->Experts();
    const size_t bytes = pointers.size()*sizeof(void*), base = Aligned(bytes);
    constexpr size_t stride = Aligned(kLatent*sizeof(uint16_t));
    remote_tables_ = split::DeviceMemory(device,base + kMoe*stride);
    split::Upload(device,remote_tables_.Data(),pointers.data(),bytes);
    remote_.tables = remote_tables_.As<const uint8_t*>();
    if (placement_.HotList()) {
      remote_.card = Experts(0);
      remote_.hot = &placement_.HotList();
    }
    std::array<uint16_t,kLatent> norm;
    for (int g=0;g<kMoe;++g) {
      auto* dest = remote_tables_.As<uint16_t>(base + g*stride);
      split::Fetch(split::Runtime::Card(),norm.data(),Bf(GroupPrefix(g) + ".routed_expert_norm.weight"),sizeof(norm));
      split::Upload(device,dest,norm.data(),sizeof(norm));
      remote_.norm[g] = dest;
    }
  }
  split::Runtime* runtime_ = nullptr;  // null: integrated
  std::array<split::DeviceMemory,4> remote_arenas_;
  ScaleSlabs<split::DeviceMemory> remote_scales_;
  Addresses remote_address_;
  split::DeviceMemory remote_tables_;
#endif
  ExpertPlacement placement_;
  std::array<Buffer,4> arenas_;
  Addresses address_;
  Buffer tables_;
  SplitTables remote_;
};

// Resolve names only while loading. The forward pass uses the same typed
// schedule on CPU and GPU, with device views for the packed projections.
using BfWeight = const uint16_t*;
#ifdef __HIPCC__
using WideLogits = const float*;
using Quantized = kernels::g64::Matrix;
struct Scaled { kernels::Mx8Matrix mx; Quantized q8; int n; BfWeight raw=nullptr; int k=0; const LinJob* sidecar=nullptr; };
using Lossless = kernels::huffman::View;
struct Plain { Lossless lossless; Quantized q8; const LinJob* sidecar=nullptr; };
#else
using WideLogits = BfWeight;
using Plain = BfWeight;
struct Scaled { BfWeight weight; const float* scales; int n,k; };
using Lossless = BfWeight;
#endif
struct WideWeights { WideLogits read; BfWeight norm; };
struct DenseWeights { Scaled w1,w2; };
struct ExpertWeights {
  Plain gate,down;
  BfWeight norm;
  Plain up;
  const float* bias;
  const uint8_t* const* table;
  DenseWeights shared;
  int moe_index = -1;
};
struct RecurrentWeights {
  Lossless q,k,v,gate,decay,beta;
  Plain out;
#ifdef __HIPCC__
  kernels::GdpWeights params;
  Quantized input,logits;
  trunk::GdpInput sidecar{};
  Quantized native_q{}, native_k{}, native_v{}, native_gate{}, native_out{};
#else
  BfWeight qc,kc,vc,log,bias,norm;
#endif
};
struct AttentionWeights {
  Scaled q,k,v,iq,out;
  Plain ik,iw;
  BfWeight q_norm,q_bias,k_norm,k_bias;
};
struct LayerWeights {
  WideWeights first,shortcut;
  WideLogits write,retention;
  RecurrentWeights recurrent;
  AttentionWeights attention;
  ExpertWeights experts;
  DenseWeights dense;
  int index;
};

struct WeightPlan {
  explicit WeightPlan(const Weights& w) : w_(w) {
    int gdp=0, dsa=0, moe=0;
    for (size_t i=0;i<layers.size();++i) {
      auto& l = layers[i];
      const char kind = kPattern[i];
      const auto p = "layers."+std::to_string(kind=='E' ? i-1 : i)+".";
      const auto branch = p+(kind=='E' || kind=='-' ? "ffn" : "attention");
      const auto conn = branch+"_connection.";
      l.first = {Logits(conn+"reader.read_logit"),w.Bf(branch+"_norm.weight")};
      if (i+1<layers.size() && kPattern[i+1]=='E')
        l.shortcut = {Logits(p+"shortcut_moe_reader.read_logit"),w.Bf(p+"shortcut_moe_pre_norm.weight")};
      l.write = Logits(conn+"writer.write_logit");
      l.retention = Logits(conn+"writer.discount.retention_logit");
      switch (kind) {
        case 'M': l.index=gdp++; l.recurrent=GdpLayer(p+"attention.",l.index); break;
        case '*': l.index=dsa++; l.attention=Attention(p+"attention."); break;
        case '-': l.dense=Dense(p+"ffn.ffn.",kDenseWidth); break;
        case 'E': l.experts=Experts(p,moe++); break;
      }
    }
    readout = {Logits("wide_residual_readout.read_logit"),w.Bf("norm.weight")};
    embedding = w.Bf("tok_embeddings.weight");
#ifdef __HIPCC__
    if (!w.Exact()) {
      target_head=w.Q8("output");
      target_tail=w.Q8("output_tail");
      if (w.HasLossless("output")) head=View("output");
    } else head=View("output");
#else
    head=View("output");
#endif
    input = Mx("mtp_linear",kWidth,2*kWidth);
    embed_norm = w.Bf("mtp_norm_e.weight");
    hidden_norm = w.Bf("mtp_norm_h.weight");
    final_norm = w.Bf("mtp_norm.weight");
    const std::string p = "mtp_layers.0.";
    shortcut_norm = w.Bf(p+"shortcut_moe_pre_norm.weight");
    attention_norm = w.Bf(p+"attention_norm.weight");
    ffn_norm = w.Bf(p+"ffn_norm.weight");
    draft_attention = Attention(p+"attention.");
    draft_experts = Experts(p,kMoe);
    if (w.HasVision()) {
      vision.loaded = true;
      vision.patch_conv = w.VisionBf("vision_encoder.patch_conv.weight");
      vision.ln_pre = w.VisionBf("vision_encoder.ln_pre.weight");
      vision.pre_mm_projector_norm = w.VisionBf("pre_mm_projector_norm.weight");
      vision.patch_merger = w.VisionBf("patch_merger.merging_layer.weight");
      vision.adapter_w_in = w.VisionBf("vision_language_adapter.w_in.weight");
      vision.adapter_w_out = w.VisionBf("vision_language_adapter.w_out.weight");
      for (int i = 0; i < kVisionLayers; ++i) {
        const std::string lp = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
        vision.layers[i] = {
            w.VisionBf(lp + "attention_norm.weight"),
            w.VisionBf(lp + "ffn_norm.weight"),
            w.VisionBf(lp + "attention.wq.weight"),
            w.VisionBf(lp + "attention.wk.weight"),
            w.VisionBf(lp + "attention.wv.weight"),
            w.VisionBf(lp + "attention.wo.weight"),
            w.VisionBf(lp + "feed_forward.w1.weight"),
            w.VisionBf(lp + "feed_forward.w2.weight"),
            w.VisionBf(lp + "feed_forward.w3.weight"),
        };
      }
    }
  }
  std::array<LayerWeights,kPattern.size()> layers{};
  WideWeights readout;
  BfWeight embedding,embed_norm,hidden_norm,final_norm,shortcut_norm,attention_norm,ffn_norm;
  Lossless head{};
#ifdef __HIPCC__
  Quantized target_head{},target_tail{};
#endif
  Scaled input;
  AttentionWeights draft_attention;
  ExpertWeights draft_experts;
  VisionWeightsPlan vision;
 private:
  WideLogits Logits(const std::string& key) const {
#ifdef __HIPCC__
    return w_.Float(key);
#else
    return w_.Bf(key);
#endif
  }
  Lossless View(const std::string& key) const {
#ifdef __HIPCC__
    return w_.Lossless(key);
#else
    return w_.Bf(key+".weight");
#endif
  }
  Scaled Mx(const std::string& key, int n, int k=kWidth) const {
#ifdef __HIPCC__
    if (w_.RawBf16()) return {{},{},n,w_.Bf(key+".weight"),k};
    const auto mx = w_.HasMx8(key) ? w_.Mx8(key) : kernels::Mx8Matrix{};
    if (auto* job=w_.Trunk(key)) return {mx,{},n,nullptr,0,job};
    if (w_.Exact()) return {w_.Mx8(key),{},n};
    return {mx,w_.Q8(key),n};
#else
    return {w_.Bf(key+".weight"),w_.RawBf16() ? nullptr : w_.Float(key+".qscale_weight"),n,k};
#endif
  }
  Plain Projection(const std::string& key) const {
#ifdef __HIPCC__
    const auto ll = w_.HasLossless(key) ? w_.Lossless(key) : Lossless{};
    if (auto* job=w_.Trunk(key)) return {ll,{},job};
    if (!w_.Exact()) return {ll,w_.Q8(key)};
    return {View(key),{}};
#else
    return w_.Bf(key+".weight");
#endif
  }
  DenseWeights Dense(const std::string& p, int inner) const {
    return {Mx(p+"w1",inner),Mx(p+"w2",kWidth,inner)};
  }
  ExpertWeights Experts(const std::string& p, int index) const {
    return {Projection(p+"gate"),Projection(p+"routed_expert_down_proj"),
            w_.Bf(p+"routed_expert_norm.weight"),Projection(p+"routed_expert_up_proj"),
            w_.Float(p+"router_biases"),w_.Experts(index),Dense(p+"shared_experts.",kInner),
            index};
  }
  RecurrentWeights GdpLayer(const std::string& p, int index) const {
#ifdef __HIPCC__
    const bool has_ll = w_.HasLossless(p+"wq");
    const Lossless lq = has_ll ? View(p+"wq") : Lossless{};
    const Lossless lk = has_ll ? View(p+"wk") : Lossless{};
    const Lossless lv = has_ll ? View(p+"wv") : Lossless{};
    const Lossless lg = has_ll ? View(p+"wo_gate") : Lossless{};
    const Lossless ld = has_ll ? View(p+"w_decay") : Lossless{};
    const Lossless lb = has_ll ? View(p+"w_beta") : Lossless{};
    const auto opt_gdp = [&](const std::string& name) {
      return w_.HasNativeGdp(name) ? w_.NativeGdp(name) : Quantized{};
    };
    const Quantized nq = opt_gdp(p+"wq"), nk = opt_gdp(p+"wk"), nv = opt_gdp(p+"wv"), ng = opt_gdp(p+"wo_gate");
    const Quantized nat_wo = w_.HasNativeGdp(p+"wo") ? w_.NativeGdp(p+"wo")
                                                     : (w_.HasQ8(p+"wo") ? w_.Q8(p+"wo") : Quantized{});
    if (auto* q=w_.Trunk(p+"wq")) {
      trunk::GdpInput input{q,w_.Trunk(p+"wk"),w_.Trunk(p+"wv"),w_.Trunk(p+"wo_gate")};
      Require(input.k && input.v && input.gate,"incomplete GDP input");
      return {lq,lk,lv,lg,ld,lb,Projection(p+"wo"),w_.Gdp(index),{},w_.Q8(p+"logits"),input,nq,nk,nv,ng,nat_wo};
    }
    if (!w_.Exact()) return {lq,lk,lv,lg,ld,lb,Projection(p+"wo"),w_.Gdp(index),
                              w_.Q8(p+"input"),w_.Q8(p+"logits"),{},nq,nk,nv,ng,nat_wo};
#endif
    return {View(p+"wq"),View(p+"wk"),View(p+"wv"),View(p+"wo_gate"),
            View(p+"w_decay"),View(p+"w_beta"),Projection(p+"wo"),
#ifdef __HIPCC__
            w_.Gdp(index),{},{},{},{},{},{},{},{}};
#else
            w_.Bf(p+"q_conv1d.weight"),w_.Bf(p+"k_conv1d.weight"),w_.Bf(p+"v_conv1d.weight"),
            w_.Bf(p+"decay.A_log"),w_.Bf(p+"decay.dt_bias"),w_.Bf(p+"o_norm.weight")};
#endif
  }
  AttentionWeights Attention(const std::string& p) const {
    const auto i=p+"indexer.";
#ifdef __HIPCC__
    const bool stacked=w_.Trunk(p+"qkv")!=nullptr;
    Scaled sq = stacked ? Mx(p+"qkv",4608) : Mx(p+"wq",4096);
    Scaled sk = stacked ? Scaled{} : Mx(p+"wk",256);
    Scaled sv = stacked ? Scaled{} : Mx(p+"wv",256);
    if (stacked && w_.HasMx8(p+"wq")) {
      sq.mx = w_.Mx8(p+"wq");
      sk.mx = w_.Mx8(p+"wk"); sk.n = 256;
      sv.mx = w_.Mx8(p+"wv"); sv.n = 256;
    }
    return {sq,sk,sv,Mx(i+"wq_b",512),Mx(p+"wo",kWidth,4096),
            Projection(i+"wk"),Projection(i+"weights_proj"),w_.Bf(i+"q_input_norm.weight"),
            w_.Bf(i+"q_input_norm.bias"),w_.Bf(i+"k_norm.weight"),w_.Bf(i+"k_norm.bias")};
#else
    return {Mx(p+"wq",4096),Mx(p+"wk",256),Mx(p+"wv",256),Mx(i+"wq_b",512),Mx(p+"wo",kWidth,4096),
            Projection(i+"wk"),Projection(i+"weights_proj"),w_.Bf(i+"q_input_norm.weight"),
            w_.Bf(i+"q_input_norm.bias"),w_.Bf(i+"k_norm.weight"),w_.Bf(i+"k_norm.bias")};
#endif
  }
  const Weights& w_;
};
}  // namespace crucible::nemochonk
