// SPDX-License-Identifier: Apache-2.0
// Images with the experts on the second device. The tower and its scratch live on the experts' device and an image is
// encoded there, on its default stream, between two target passes. The embeddings go to the host, as with one device. The
// card has only a small buffer: a target pass scatters the rows of an image into its input before the first layer, so the
// lanes, hops and layer pauses of a prompt never see an image.
// Tests: tests/split/split_nano_lanes_test.cc on a fake HIP, tests/nemochonk/split_placement_test.cc for the memory plan.
#pragma once
#include <algorithm>
#include <cstdint>
#include <utility>

#include "../../split/split.h"
#include "split_plan.h"
#include "vision_cache.h"

namespace crucible::nemochonk {

// Where a target pass puts the image rows that it scatters, on the device of the pass. More rows go in slices.
struct OverrideStage {
  float* embeds = nullptr;
  int* rows = nullptr;
  int capacity = 0;
  // launch(first, n) for each slice of `count` rows.
  template <class F>
  void Slices(int count, F&& launch) const {
    for (int first = 0; first < count; first += capacity) launch(first, std::min(capacity, count - first));
  }
};

struct SplitVision {
  explicit SplitVision(const split::Runtime& rt)
      : runtime(rt), scratch(rt.Experts(), kVisionWorkspaceBytes), stage(split::Runtime::Card(), kSplitOverrideBytes) {}
  OverrideStage Stage() const {
    return {stage.As<float>(), stage.As<int>(std::size_t(kSplitOverrideRows) * kWidth * sizeof(float)), kSplitOverrideRows};
  }
  // f launches the tower and waits for it. The card is current again afterwards, also after an exception.
  template <class F>
  decltype(auto) Encode(F&& f) const {
    return runtime.OnExperts(std::forward<F>(f));
  }

  const split::Runtime& runtime;
  split::DeviceMemory scratch, stage;
};

}  // namespace crucible::nemochonk
