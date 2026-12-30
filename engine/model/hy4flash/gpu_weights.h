// Changed in 2026 by the two-GPU split fork, not by the Crucible authors. See docs/SPLIT.md.
// Validate the selected checkpoint and plan its arenas before the first HIP allocation.
// Only the Engram projections live here. The SSD reader owns the token maps and tables.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef __HIPCC__
#include "../../gfx1151/pinned_buffer.h"
#endif
#include "../../exl3/fast_load.h"
#include "kv_pool_layout.h"
#include "weights.h"

namespace crucible::hy4flash {
namespace weight_detail {

inline Hy4FlashConfig PackConfig(const std::filesystem::path& root) {
  const auto json = ReadConfig((root / "config.json").string());
  auto cfg = ParseConfig(json);
  Require(cfg.exl3, "EXL3 backbone");
  const config::Fields model(json);
  model.Number("image_start_token_id", 120118);
  model.Number("image_end_token_id", 120119);
  model.Number("image_newline_token_id", 120121);
  const config::Fields v(model.Get("vision_config"));
  v.Text("hidden_act", "gelu");
  v.Text("interpolate_mode", "bilinear");
  v.Text("projector_type", "rmsnorm_mlp_adapter");
  v.Number("rms_norm_eps", 1e-5);
  v.Number("max_image_size", kVitGrid * kVitPatch);
  v.Number("num_channels", 3);
  v.Number("num_key_value_heads", kVitHeads);
  v.Number("cat_extra_token", 0);
  v.Number("temporal_patch_size", 1);
  v.Flag("add_patchemb_bias", true);
  v.Flag("perceive_pre_norm", true);
  v.Flag("perceive_post_norm", false);
  if (v.Has("use_2d_rope")) v.Flag("use_2d_rope", false);
  if (model.Has("dfly_context_local_window") && model.Get("dfly_context_local_window") != "null")
    model.Number("dfly_context_local_window", 0);
  return cfg;
}

// ValidateWeights prefetches all indexed mul1 markers. If an external draft
// replaces the indexed one, or drafting is off, do not open draft-only shards.
// Check the selected names and shard ownership against the original index so
// that reading the retained headers directly cannot hide a bad index entry.
inline std::unique_ptr<st::Checkpoint> OpenBackbone(const std::filesystem::path& root, bool skip_draft) {
  auto indexed = std::make_unique<st::Checkpoint>(root.string());
  const auto& index = indexed->IndexMap();
  const auto draft = [](const auto& entry) { return entry.first.starts_with("model.dfly_layers."); };
  if (!skip_draft || std::none_of(index.begin(), index.end(), draft)) return indexed;

  std::unordered_set<std::string> shards;
  for (const auto& entry : index) if (!draft(entry)) shards.insert(entry.second);
  auto selected = std::make_unique<st::Checkpoint>(root.string(), st::Checkpoint::Unindexed{});
  for (const auto& file : shards) selected->AddFile(file);
  size_t retained = 0;
  for (const auto& [name, file] : index) {
    if (!shards.contains(file)) continue;
    Require(selected->Has(name) && selected->IndexMap().at(name) == file, name);
    ++retained;
  }
  Require(selected->IndexMap().size() == retained, "backbone shard index");
  return selected;
}

// The same binding walk sizes the allocations and fills them. Use one block per
// text layer, plus the embedding/head, vision and draft blocks, not one per tensor.
struct Layout {
  std::vector<size_t> capacities;
  void Begin() { capacities.push_back(0); }
  const void* Put(size_t bytes, auto&&...) {
    capacities.back() += Hy4Align256(bytes);
    return nullptr;
  }
};

template <class Sink>
class Binder {
 public:
  Binder(st::Checkpoint& ck, Sink& sink) : ck_(ck), sink_(sink) {}

  void Target(Hy4DeviceWeights& w) {
    sink_.Begin();
    w.embedding_bf16 = Half("model.embed_tokens.weight");
    w.norm_bf16 = Half("model.norm.weight");
    w.hc_head = Ihc("model.hc_head.hc_head_");
    w.lm_head = Linear("lm_head");
    w.inv_freq_sparse = Frequencies(1e7);
    w.inv_freq_swa = Frequencies(1e4);
    for (int i = 0; i < kLayers; ++i) {
      sink_.Begin();
      auto& layer = w.layers[i];
      const auto p = "model.layers." + std::to_string(i) + ".";
      layer.hc_attn = Ihc(p + "hc_attn_layer.hc_pre.hc_");
      layer.hc_mlp = Ihc(p + "hc_mlp_layer.hc_pre.hc_");
      layer.attention = Attention(p);
      layer.mlp_norm_bf16 = Half(p + "post_attention_layernorm.weight");
      if (Sparse(i)) layer.indexer = Indexer(p + "self_attn.compressed_indexer.");
      if (i == 0) {
        layer.dense = Mlp(p + "mlp.");
        layer.output_norm_bf16 = Half(p + "mlp.post_fc2_norm.weight");
      } else {
        layer.moe = Moe(p + "mlp.");
        layer.output_norm_bf16 = Half(p + "mlp.combine_output_norm.weight");
      }
      if (const int slot = kEngramSlot[i]; slot >= 0)
        w.engram[slot] = Engram(p + "engram_layer.");
    }
  }

  void Draft(Hy4DeviceDflyWeights& w) {
    sink_.Begin();
    const std::string p = "model.dfly_layers.";
    for (int i = 0; i < kDflyLayers; ++i) {
      const auto layer = p + std::to_string(i) + ".";
      w.layers[i].attention = Attention(layer);
      w.layers[i].mlp_norm_bf16 = Half(layer + "post_attention_layernorm.weight");
      w.layers[i].mlp = Mlp(layer + "mlp.");
    }
    const auto f = p + "mtp_fusion.";
    w.enorm_bf16 = Half(f + "enorm.weight");
    w.hnorm_bf16 = Half(f + "hnorm.weight");
    w.eh_proj = Linear(f + "eh_proj");
    w.fusion_gate[0] = Vector(f + "gate");
    w.fusion_gate[1] = Vector(f + "gate1");
    w.fusion_gate[2] = Vector(f + "gate2");
    w.final_norm_bf16 = Half(p + "final_norm.weight");
    const auto lc = p + "logit_correction.";
    w.embed_norm_bf16 = Half(lc + "embed_norm.weight");
    w.hidden_norm_bf16 = Half(lc + "hidden_norm.weight");
    w.correction = Mlp(lc);
    w.out_proj = Linear(lc + "out_proj");
    w.slot_scale = Vector(lc + "slot_scale");
    w.confidence = Linear(p + "confidence_head.proj");
    w.confidence_bias = Vector(p + "confidence_head.proj.bias");
  }

  void Vision(Hy4DeviceVisionWeights& w) {
    sink_.Begin();
    w.patch = Affine("vit.embeddings.patch_embedding");
    // Keep the class slot. The position sampler uses indices 1..16384.
    w.position_bf16 = Half("vit.embeddings.position_embedding.weight");
    for (int i = 0; i < kVitLayers; ++i) {
      auto& layer = w.layers[i];
      const auto p = "vit.layers." + std::to_string(i) + ".";
      layer.input_norm_f16 = Half(p + "input_layernorm.weight");
      layer.input_bias_f16 = Half(p + "input_layernorm.bias");
      layer.mlp_norm_f16 = Half(p + "post_attention_layernorm.weight");
      layer.mlp_bias_f16 = Half(p + "post_attention_layernorm.bias");
      layer.q = Affine(p + "self_attn.q_proj");
      layer.k = Affine(p + "self_attn.k_proj");
      layer.v = Affine(p + "self_attn.v_proj");
      layer.o = Affine(p + "self_attn.o_proj");
      layer.up = Affine(p + "mlp.dense_h_to_4h", kVitInter);
      layer.down = Affine(p + "mlp.dense_4h_to_h");
    }
    w.merge_norm_bf16 = Half("vit.perceive.norm.weight");
    w.merge_2x2 = Affine("vit.perceive.proj.0");
    w.merge_1x1 = Affine("vit.perceive.proj.2");
    w.newline_f16 = Half("vit.perceive.image_newline");
  }

 private:
  st::Checkpoint& ck_;
  Sink& sink_;

  const void* Tensor(const std::string& name, const Hy4DeviceLinear* packed = nullptr) {
    const auto& t = ck_.Info(name);
    return sink_.Put(t.end - t.begin, ck_, name, packed);
  }
  const uint16_t* Half(const std::string& name) { return static_cast<const uint16_t*>(Tensor(name)); }
  const float* Float(const std::string& name) { return static_cast<const float*>(Tensor(name)); }

  Hy4DeviceVector Vector(const std::string& name) {
    const auto& type = ck_.Info(name).dtype;
    if (type == "F32") return {.f32 = Float(name)};
    if (type == "F16") return {.f16 = Half(name)};
    Require(type == "BF16", name);
    return {.bf16 = Half(name)};
  }

  Hy4DeviceLinear Linear(const std::string& p, int logical_out = 0) {
    const auto tile = p + ".trellis";
    if (ck_.Has(tile)) {
      const auto& s = ck_.Info(tile).shape;
      const int k = exl3_host::WidthCodeFromTrellisWords(s[2]);
      const int physical = int(s[1]) * 16;
      // Hy4Exl3Shape forces front_s=1 only for lm_head. Experts use engine order.
      auto l = Hy4Exl3Shape(int(s[0]) * 16, logical_out ? logical_out : physical, k);
      Require(l.out_dim == physical, tile);
      l.tiles = static_cast<const uint32_t*>(Tensor(tile, &l));
      l.in_scale = Half(p + ".suh");
      l.out_scale = Half(p + ".svh");
      return l;
    }
    // Preserve the native type, including official BF16 draft weights. Flatten
    // the input axes of OIHW convolutions without transposing the payload.
    const auto weight = p + ".weight";
    const auto& t = ck_.Info(weight);
    const int out = int(t.shape[0]);
    Require(!logical_out || out == logical_out, weight);
    const int in = int((t.end - t.begin) / st::DtypeBytes(t.dtype) / out);
    const auto values = Vector(weight);
    Hy4DeviceLinear l{in, out, out};
    l.weight_f16 = values.f16;
    l.weight_bf16 = values.bf16;
    l.weight_f32 = values.f32;
    return l;
  }

  Hy4DeviceAffine Affine(const std::string& p, int logical_out = 0) {
    return {Linear(p, logical_out), Half(p + ".bias")};
  }
  Hy4DeviceIhc Ihc(const std::string& p) {
    return {Float(p + "fn"), Float(p + "base"), Float(p + "scale")};
  }
  Hy4DeviceMlp Mlp(const std::string& p) {
    return {Linear(p + "gate_proj"), Linear(p + "up_proj"), Linear(p + "down_proj")};
  }
  Hy4DeviceMoe Moe(const std::string& p) {
    Hy4DeviceMoe m;
    m.router = Linear(p + "gate");
    m.correction_bias = Float(p + "gate.e_score_correction_bias");
    m.reduce = Linear(p + "routed_expert_down_proj");
    m.expand = Linear(p + "routed_expert_up_proj");
    m.shared = Mlp(p + "shared_experts.");
    std::array<Hy4DeviceMlp, kExperts> experts;
    for (int i = 0; i < kExperts; ++i) experts[i] = Mlp(p + "experts." + std::to_string(i) + ".");
    m.uniform_k = {Hy4UniformExpertK(experts, &Hy4DeviceMlp::gate), Hy4UniformExpertK(experts, &Hy4DeviceMlp::up),
                   Hy4UniformExpertK(experts, &Hy4DeviceMlp::down)};
    m.experts = static_cast<const Hy4DeviceMlp*>(sink_.Put(sizeof(experts), experts.data()));
    return m;
  }
  Hy4DeviceAttention Attention(const std::string& layer) {
    const auto p = layer + "self_attn.";
    Hy4DeviceAttention a;
    a.input_norm_bf16 = Half(layer + "input_layernorm.weight");
    a.post_norm_bf16 = Half(p + "post_proj_norm.weight");
    a.qa = Linear(p + "q_a_proj");
    a.q_norm_bf16 = Half(p + "q_a_layernorm.weight");
    a.qb = Linear(p + "q_b_proj");
    a.kva = Linear(p + "kv_a_proj_with_mqa", kKvLora + kRope);
    a.kv_norm_bf16 = Half(p + "kv_a_layernorm.weight");
    a.kvb = Linear(p + "kv_b_proj");
    a.gate = Linear(p + "linear_gate");
    a.output = Linear(p + "o_proj");
    a.sinks = Vector(p + "learnable_sink_param");
    return a;
  }
  Hy4DeviceIndexer Indexer(const std::string& p) {
    Hy4DeviceIndexer x;
    x.query = Linear(p + "query_projection");
    x.token_key = Linear(p + "token_key_projection");
    x.head_weight = Linear(p + "head_weight_projection");
    x.key_value = Linear(p + "key_value_projection");
    x.key_gate = Linear(p + "key_gate_projection");
    x.token_norm_bf16 = Half(p + "token_key_norm.weight");
    x.key_norm = Float(p + "key_norm.weight");
    x.intra_group_ape = Float(p + "intra_group_ape");
    return x;
  }
  Hy4DeviceEngram Engram(const std::string& p) {
    Hy4DeviceEngram e;
    e.key = Linear(p + "key_proj");
    e.value = Linear(p + "value_proj");
    e.head_norm_f16 = Half(p + "head_norm.weight");
    e.key_bias_f16 = Half(p + "key_proj.bias");
    e.value_bias_f16 = Half(p + "value_proj.bias");
    e.norm_key_f16 = Half(p + "norm_key.weight");
    e.norm_query_f16 = Half(p + "norm_query.weight");
    e.branch_scales_f16 = Half(p + "branch_scales");
    e.gamma_bf16 = Half(p + "unified_pre_gamma");
    return e;
  }
  const double* Frequencies(double theta) {
    std::array<double, kRope / 2> freq;
    for (int i = 0; i < kRope / 2; ++i) freq[i] = std::pow(theta, -2.0 * i / kRope);
    return static_cast<const double*>(sink_.Put(sizeof(freq), freq.data()));
  }
};

using Block = std::unique_ptr<uint8_t, void (*)(uint8_t*)>;
inline constexpr size_t kStageBytes = 16u << 20;
static_assert(kStageBytes >= 128 * kVocab * kMaxExl3K / 8);

// Weights go up in strips of at most kStageBytes; adjacent tensors (notably expert scales) share one. Bind only plans the
// strips, in order: places and contents do not depend on the threads. Finish fills and copies them on kLanes threads, each
// with one raw buffer and one staging buffer.
template <class Device>
class Upload {
 public:
  static constexpr int kLanes = 8;
  Upload(Device& gpu, const Layout& layout) : gpu_(gpu), layout_(layout) {}

  void Begin() {
    FinishBlock();
    remaining_ = layout_.capacities.at(block_++);
    next_ = gpu_.Allocate(remaining_);
  }
  // Returns when the device has all weights. The checkpoints must stay open until then.
  void Finish() {
    FinishBlock();
    Require(block_ == layout_.capacities.size(), "weight arena count");
    std::atomic<size_t> next{0};
    fast_load::Crew crew;
    for (int i = 0; i < kLanes; ++i) crew.Start([&] {
      typename Device::Lane lane;
      const auto raw = std::make_unique_for_overwrite<uint8_t[]>(kStageBytes);
      for (size_t s; !crew.stop && (s = next++) < strips_.size();) {
        const Strip& strip = strips_[s];
        for (const Fill& f : strip.fills) {
          uint8_t* out = lane.Stage() + f.at;
          f.run(out, raw.get());
          std::memset(out + f.bytes, 0, Hy4Align256(f.bytes) - f.bytes);
        }
        if (strip.columns) lane.CopyColumns(strip.dst, strip.pitch, strip.bytes / strip.columns, strip.columns);
        else lane.Copy(strip.dst, strip.bytes);
      }
    });
    crew.Join();
    strips_.clear();
  }
  const void* Put(size_t bytes, const void* data) {
    auto* dst = Reserve(bytes);
    const auto* from = static_cast<const uint8_t*>(data);
    Stage(dst, bytes, [kept = std::vector<uint8_t>(from, from + bytes)](uint8_t* out, uint8_t*) {
      std::memcpy(out, kept.data(), kept.size());
    });
    return dst;
  }
  const void* Put(size_t bytes, st::Checkpoint& ck, const std::string& name, const Hy4DeviceLinear* packed) {
    auto* dst = Reserve(bytes);
    (void)ck.Info(name);  // reads the header now: the lanes only look it up
    if (packed) {
      Repack(ck, name, *packed, dst, bytes);
    } else {
      for (size_t i = 0; i < bytes; i += kStageBytes) {
        const auto chunk = std::min(bytes - i, kStageBytes);
        Stage(dst + i, chunk, [&ck, name, i, chunk](uint8_t* out, uint8_t*) { ck.ReadRange(name, i, out, chunk); });
      }
    }
    return dst;
  }

 private:
  using Run = std::function<void(uint8_t* out, uint8_t* raw)>;
  struct Fill { size_t at, bytes; Run run; };
  struct Strip {
    uint8_t* dst;
    size_t bytes;
    std::vector<Fill> fills;
    size_t pitch = 0;
    int columns = 0;  // 0: contiguous
  };
  Device& gpu_;
  const Layout& layout_;
  std::vector<Strip> strips_;
  size_t block_ = 0, remaining_ = 0;
  uint8_t* next_ = nullptr;
  bool open_ = false;  // the last strip can grow

  uint8_t* Reserve(size_t bytes) {
    const size_t n = Hy4Align256(bytes);
    Require(n <= remaining_, "weight arena overflow");
    auto* dst = next_;
    next_ += n;
    remaining_ -= n;
    return dst;
  }
  void FinishBlock() {
    Require(!remaining_, "weight arena size");
    open_ = false;
  }
  void Stage(uint8_t* dst, size_t bytes, Run run) {
    const size_t n = Hy4Align256(bytes);
    Require(n <= kStageBytes, "weight upload strip");
    if (!open_ || strips_.back().bytes + n > kStageBytes || strips_.back().dst + strips_.back().bytes != dst)
      strips_.push_back({dst, 0, {}});
    open_ = true;
    auto& strip = strips_.back();
    strip.fills.push_back({strip.bytes, bytes, std::move(run)});
    strip.bytes += n;
  }
  void Repack(st::Checkpoint& ck, const std::string& name, const Hy4DeviceLinear& l, uint8_t* dst, size_t bytes) {
    const size_t row_bytes = bytes / l.in_dim;
    const int step = int(kStageBytes / row_bytes / 128) * 128;
    Require(step > 0 && l.front_s <= 1, name);
    for (int i = 0; i < l.in_dim; i += step) {
      const int rows = std::min(step, l.in_dim - i);
      const size_t offset = i * row_bytes, n = rows * row_bytes;
      Run run = [&ck, name, offset, n, rows, out_dim = l.out_dim, k = l.exl3_k, front = l.front_s](uint8_t* out, uint8_t* raw) {
        ck.ReadRange(name, offset, raw, n);
        auto* host = reinterpret_cast<uint32_t*>(out);
        if (front) exl3_host::RepackTrellisToFront(raw, rows, out_dim, k, front, host);
        else exl3_host::RepackTrellisToCrucible(raw, rows, out_dim, k, host);
      };
      // At S=1 each front strip is contiguous. Engine order instead stores
      // one strip per output tile column with a full input-column pitch.
      if (!l.front_s && rows < l.in_dim) {
        const int columns = l.out_dim / 16;
        strips_.push_back({dst + offset / columns, n, {}, bytes / columns, columns});
        strips_.back().fills.push_back({0, n, std::move(run)});
        open_ = false;
      } else {
        Stage(dst + offset, n, std::move(run));
      }
    }
  }
};

#ifdef __HIPCC__
struct HipDevice {
  std::vector<Block> blocks;
  uint8_t* Allocate(size_t bytes) {
    uint8_t* p = nullptr;
    HIP_OK(hipMalloc(&p, bytes));
    blocks.push_back(Block(p, [](uint8_t* ptr) { HIP_OK_CLEANUP(hipFree(ptr)); }));
    return p;
  }
  // One thread's staging buffer and stream. Each copy is complete on return, so the buffer can be reused.
  class Lane {
   public:
    Lane() { HIP_OK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking)); }
    ~Lane() { HIP_OK_CLEANUP(hipStreamSynchronize(stream_)); HIP_OK_CLEANUP(hipStreamDestroy(stream_)); }
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;
    uint8_t* Stage() { return reinterpret_cast<uint8_t*>(pinned_.data()); }
    void Copy(uint8_t* dst, size_t bytes) {
      HIP_OK(hipMemcpyAsync(dst, Stage(), bytes, hipMemcpyHostToDevice, stream_));
      HIP_OK(hipStreamSynchronize(stream_));
    }
    void CopyColumns(uint8_t* dst, size_t pitch, size_t width, int columns) {
      HIP_OK(hipMemcpy2DAsync(dst, pitch, Stage(), width, width, columns, hipMemcpyHostToDevice, stream_));
      HIP_OK(hipStreamSynchronize(stream_));
    }

   private:
    PinnedBuffer<uint32_t, kStageBytes / sizeof(uint32_t)> pinned_;
    hipStream_t stream_ = nullptr;
  };
};
#endif
}  // namespace weight_detail

class Hy4GpuWeights {
 public:
  const Hy4FlashConfig config;
  // PlanArena uses the validated payload totals. DeviceBytes also accounts
  // for alignment, device expert descriptors, omitted markers and host maps.
  uint64_t text_bytes = 0, vision_bytes = 0, draft_bytes = 0;
  int head_k = 0;
  Hy4DeviceWeights target;
  Hy4DeviceVisionWeights vision;
  Hy4DeviceDflyWeights draft;

  explicit Hy4GpuWeights(const std::filesystem::path& root, std::filesystem::path mtp = {},
                         bool enable_draft = true, bool enable_vision = true)
      : config(weight_detail::PackConfig(root)),
        ck_(weight_detail::OpenBackbone(root, !enable_draft || !mtp.empty())) {
    if (enable_draft && mtp.empty() && !ck_->Has("model.dfly_layers.final_norm.weight")) {
      std::error_code error;
      if (std::filesystem::exists(root / "mtp.safetensors", error)) mtp = root / "mtp.safetensors";
      Require(!error, "mtp.safetensors status");
    }
    if (enable_draft && !mtp.empty()) {
      external_.emplace(mtp.has_parent_path() ? mtp.parent_path().string() : ".", st::Checkpoint::Unindexed{});
      external_->AddFile(mtp.filename().string());
    }
    const auto payload = ValidateWeights(*ck_, config, external_ ? &*external_ : nullptr);
    text_bytes = payload.text;
    vision_bytes = enable_vision ? payload.vision : 0;
    draft_bytes = enable_draft ? payload.draft : 0;
    Bind(layout_, target, vision, draft);
    head_k = target.lm_head.exl3_k;
  }

  st::Checkpoint& Checkpoint() { return *ck_; }
  const st::Checkpoint& Checkpoint() const { return *ck_; }
  uint64_t DeviceBytes() const {
    return std::accumulate(layout_.capacities.begin(), layout_.capacities.end(), uint64_t{0});
  }
  void Load();

 private:
  std::unique_ptr<st::Checkpoint> ck_;
  std::optional<st::Checkpoint> external_;
  weight_detail::Layout layout_;
  std::vector<weight_detail::Block> blocks_;

  void Bind(auto& sink, Hy4DeviceWeights& t, Hy4DeviceVisionWeights& v, Hy4DeviceDflyWeights& d) {
    weight_detail::Binder backbone(*ck_, sink);
    backbone.Target(t);
    if (vision_bytes) backbone.Vision(v);
    if (draft_bytes) weight_detail::Binder(external_ ? *external_ : *ck_, sink).Draft(d);
  }
};

#ifdef __HIPCC__
inline void Hy4GpuWeights::Load() {
  Require(blocks_.empty(), "repeated GPU weight load");
  weight_detail::HipDevice gpu;
  weight_detail::Upload upload(gpu, layout_);
  Hy4DeviceWeights t;
  Hy4DeviceVisionWeights v;
  Hy4DeviceDflyWeights d;
  Bind(upload, t, v, d);
  upload.Finish();
  ck_->EvictAndReleaseAll();
  if (external_) external_->EvictAndReleaseAll();
  // Publish only complete descriptors. A failed upload frees its own blocks.
  blocks_ = std::move(gpu.blocks);
  target = t;
  vision = v;
  draft = d;
}
#endif

}  // namespace crucible::hy4flash
