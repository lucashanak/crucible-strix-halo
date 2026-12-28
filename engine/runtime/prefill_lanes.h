// The order of work of one prompt launch on two devices. No HIP: tests/split_flashnext checks it on the CPU.
//
// A launch of R rows is cut into lanes of consecutive rows. Every lane has its own slot of the prompt channel. Per layer
//   inject(A, l-1)  front(A, l)  inject(B, l-1)  front(B, l)
// so the experts work on one lane while the card runs the other. The attention half of layer l touches the K/V and the
// recurrent state in row order: lane A, then lane B, as in one launch.
//
// A lane batch (PlanBatch) has the same order of work, but every lane holds the rows of another conversation. Its lanes
// start at the same offsets and may all be shorter than a full lane.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace crucible {

inline constexpr int kMaxPrefillLanes = 4;

class PrefillLanes {
 public:
  enum class Kind : std::uint8_t {
    kInject,  // join the hop of (lane, layer) and add y into the lane's rows
    kFront,   // attention half, HC read, router and route of (lane, layer), then send; the experts are enqueued with it
    kWhole,   // the whole block on the card, no hop: a layer with local experts, or a lane that runs cache-only
  };
  struct Step {
    Kind kind;
    std::int8_t lane;
    std::int16_t layer;
    std::int32_t first = 0;  // the first row of the lane with a reader after this layer; Rows(lane): cache rows only
  };

  // Cuts `rows` into lanes of `lane_rows`; only the last lane may be shorter. Throws std::logic_error when an inject is
  // pending, when more than `lanes` lanes are needed, or when a launch of several lanes ends in a lane of 8 rows or fewer
  // (such rows take the decode kernels and the fp32 residual, so the caller gives them their own launch).
  void Plan(int rows, int lane_rows, int lanes);
  // A lane batch: lane i holds rows[i] rows of its own conversation. Throws std::logic_error when an inject is pending,
  // for more than `lanes` lanes, and for a lane of 8 rows or fewer or of more than lane_rows rows.
  void PlanBatch(std::span<const int> rows, int lane_rows, int lanes);
  // The conversation of `lane` ended between two layers: the lane gets no more steps. Its inject may not be pending.
  void Drop(int lane);
  // Whether a launch of `rows` rows would end in such a lane. Every caller that plans launches asks this first.
  // lane_rows 0: no lanes.
  static constexpr bool ShortTail(int rows, int lane_rows) {
    return lane_rows > 0 && rows > lane_rows && (rows - 1) % lane_rows < kSmallRows;
  }
  int Lanes() const noexcept { return count_; }
  int Offset(int lane) const noexcept { return lane * lane_rows_; }
  int Rows(int lane) const noexcept { return lane_count_[lane]; }
  // The rows from the start of the first lane to the end of the last one, with the unused rows of short lanes.
  int Extent() const noexcept { return count_ ? Offset(count_ - 1) + Rows(count_ - 1) : 0; }
  // A row index of the launch in rows of `lane`, clamped to 0..Rows(lane). For `first` of the pruned last layer: a lane
  // whose clamped first row equals Rows(lane) runs cache-only.
  int LaneRow(int lane, int row) const noexcept {
    const int r = row - Offset(lane);
    return r < 0 ? 0 : r > Rows(lane) ? Rows(lane) : r;
  }

  // The steps of trunk layer `layer`, in order. remote: its experts are on the second device. first: the first row of
  // the launch that still has a reader after this layer (0: all). Valid until the next call.
  std::span<const Step> Layer(int layer, bool remote, int first = 0) {
    std::array<int, kMaxPrefillLanes> firsts{};
    for (int lane = 0; lane < count_; ++lane) firsts[lane] = LaneRow(lane, first);
    return BatchLayer(layer, remote, {firsts.data(), std::size_t(count_)});
  }
  // The same with the first row of each lane, in rows of that lane.
  std::span<const Step> BatchLayer(int layer, bool remote, std::span<const int> firsts);
  // The pending injects, in lane order. Call it before the PLE (it writes all rows), before an interleaved decode (it
  // reuses the scratch), before a dump, and after the last layer.
  std::span<const Step> Flush();
  bool Pending() const noexcept { return pending_ != 0; }
  // Drops pending injects after an abort of the launch.
  void Reset() noexcept { pending_ = 0; }

 private:
  static constexpr int kSmallRows = 8;  // such a launch takes the decode kernels (kPrefillJoinSmallRows)
  int lane_rows_ = 0, count_ = 0;
  unsigned pending_ = 0;                              // bit per lane
  unsigned dropped_ = 0;                              // bit per lane
  std::array<int, kMaxPrefillLanes> lane_count_{};    // rows of each lane
  std::array<std::int16_t, kMaxPrefillLanes> layer_{};  // layer of the pending inject
  std::array<Step, 2 * kMaxPrefillLanes> steps_{};

  // Moves the pending inject of `lane`, if there is one, to steps_[n].
  void TakeInject(int lane, std::size_t& n) {
    if (!(pending_ >> lane & 1u)) return;
    steps_[n++] = {Kind::kInject, std::int8_t(lane), layer_[lane]};
    pending_ &= ~(1u << lane);
  }
};

inline void PrefillLanes::Plan(int rows, int lane_rows, int lanes) {
  if (pending_) throw std::logic_error("prefill lanes: a new launch with a pending inject");
  if (rows < 1 || lane_rows < 1 || lanes < 1 || lanes > kMaxPrefillLanes)
    throw std::logic_error("prefill lanes: invalid launch shape");
  const int count = (rows - 1) / lane_rows + 1;
  if (count > lanes) throw std::logic_error("prefill lanes: the launch needs more lanes than the engine has");
  if (ShortTail(rows, lane_rows))
    throw std::logic_error("prefill lanes: a tail of 8 rows or fewer needs its own launch");
  lane_rows_ = lane_rows;
  count_ = count;
  dropped_ = 0;
  for (int lane = 0; lane < count; ++lane) lane_count_[lane] = lane + 1 < count ? lane_rows : rows - Offset(lane);
}

inline void PrefillLanes::PlanBatch(std::span<const int> rows, int lane_rows, int lanes) {
  if (pending_) throw std::logic_error("prefill lanes: a new launch with a pending inject");
  if (rows.empty() || lanes > kMaxPrefillLanes || rows.size() > std::size_t(lanes > 0 ? lanes : 0))
    throw std::logic_error("prefill lanes: invalid lane batch");
  for (const int n : rows)
    if (n <= kSmallRows || n > lane_rows) throw std::logic_error("prefill lanes: invalid rows in a lane batch");
  lane_rows_ = lane_rows;
  count_ = int(rows.size());
  dropped_ = 0;
  for (int lane = 0; lane < count_; ++lane) lane_count_[lane] = rows[lane];
}

inline void PrefillLanes::Drop(int lane) {
  if (lane < 0 || lane >= count_ || pending_ >> lane & 1u)
    throw std::logic_error("prefill lanes: cannot drop this lane");
  dropped_ |= 1u << lane;
}

inline std::span<const PrefillLanes::Step> PrefillLanes::BatchLayer(int layer, bool remote,
                                                                   std::span<const int> firsts) {
  if (!count_ || firsts.size() != std::size_t(count_))
    throw std::logic_error("prefill lanes: a layer without a planned launch");
  std::size_t n = 0;
  for (int lane = 0; lane < count_; ++lane) {
    if (dropped_ >> lane & 1u) continue;
    TakeInject(lane, n);
    const bool front = remote && firsts[lane] < Rows(lane);
    steps_[n++] = {front ? Kind::kFront : Kind::kWhole, std::int8_t(lane), std::int16_t(layer), firsts[lane]};
    if (!front) continue;
    layer_[lane] = std::int16_t(layer);
    pending_ |= 1u << lane;
  }
  return {steps_.data(), n};
}

inline std::span<const PrefillLanes::Step> PrefillLanes::Flush() {
  std::size_t n = 0;
  for (int lane = 0; lane < count_; ++lane) TakeInject(lane, n);
  return {steps_.data(), n};
}

}  // namespace crucible
