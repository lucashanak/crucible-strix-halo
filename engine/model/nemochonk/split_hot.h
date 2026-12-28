// SPDX-License-Identifier: Apache-2.0
// The launches of a decode pass with hot experts (split_plan.h) beside the expert kernels. They have a translation unit
// of their own: kernels added to the backend's unit change the code of kernels that the integrated path uses.
#pragma once
#include <hip/hip_runtime_api.h>

#include <cstdint>

#include "../../split/signal_types.h"
#include "split_plan.h"

namespace crucible::nemochonk::gpu {

// Hot experts (split_plan.h). The one place that divides the routes of a pass: it runs after RouteAndPrepare, whatever
// launch computed the gate, and leaves `ids` as they are.
struct HotSend {
  const int* ids;  // of the pass, in VRAM like the next two
  const float* weights;
  const float* down;
  const HotMask* mask;  // of the layer, in VRAM
  int* card_ids;        // VRAM: the routes that the card computes
  // Pinned memory, laid out by SplitWire: the routes of the experts' device, with the weights of all ten.
  int* out_ids;
  float* out_weights;
  float* out_rows;
  split::Signal ready;  // units = rows of the pass
};

// Each sets the units of its signal and runs on the default stream of the current device. `m`: rows of the pass.
hipError_t LaunchHotSend(HotSend, int m);
// Card: the outputs of the hot routes, in BF16 to pinned memory (kHotBytes).
hipError_t LaunchHotOutputs(const float* out, const int* card_ids, std::uint32_t* host, split::Signal ready, int m);
// Experts' device: waits for the card, then puts its outputs in the places that the cold launches left at zero.
hipError_t LaunchHotMerge(float* out, const int* ids, const std::uint32_t* host, split::Gate gate, int m);

}  // namespace crucible::nemochonk::gpu
