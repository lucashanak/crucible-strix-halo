// SPDX-License-Identifier: Apache-2.0
#include "split_hot.h"

#include "../../split/signal.h"
#include "kernels/formats.h"

namespace crucible::nemochonk::gpu {
namespace {

// One block per row.
__global__ void __launch_bounds__(256) SendHotRoutes(HotSend s) {
  const int row = blockIdx.x, t = threadIdx.x;
  for (int i = t; i < kLatent; i += 256) s.out_rows[row * kLatent + i] = s.down[row * kLatent + i];
  if (t < kTop) {
    const int at = row * kTop + t, id = s.ids[at];
    s.out_ids[at] = s.mask->OnExperts(id);
    s.out_weights[at] = s.weights[at];
    s.card_ids[at] = s.mask->OnCard(id);
  }
  __threadfence_system();
  __syncthreads();
  if (!t) s.ready.Arrive();
}

// One block per route, two values per store.
__global__ void __launch_bounds__(128) SendHotOutputs(const float* out, const int* card_ids, std::uint32_t* host,
                                                      split::Signal ready) {
  const int slot = blockIdx.x, t = threadIdx.x;
  if (card_ids[slot] < kExperts) {
    out += slot * kLatent;
    host += slot * (kLatent / 2);
    for (int i = t; i < kLatent / 2; i += 128)
      host[i] = std::uint32_t(kernels::format::Bfloat(out[2 * i])) | std::uint32_t(kernels::format::Bfloat(out[2 * i + 1])) << 16;
  }
  __threadfence_system();
  __syncthreads();
  if (!t) ready.Arrive();
}

__global__ void __launch_bounds__(128) MergeHotOutputs(float* out, const int* ids, const std::uint32_t* host,
                                                       split::Gate gate) {
  __shared__ int arrived;
  const int slot = blockIdx.x, t = threadIdx.x;
  if (!t) arrived = gate.Wait() ? 1 : 0;
  __syncthreads();
  if (!arrived || ids[slot] != kHotRoute) return;
  __threadfence_system();
  out += slot * kLatent;
  host += slot * (kLatent / 2);
  for (int i = t; i < kLatent / 2; i += 128) {
    const std::uint32_t two = host[i];
    out[2 * i] = kernels::format::Expand(std::uint16_t(two));
    out[2 * i + 1] = kernels::format::Expand(std::uint16_t(two >> 16));
  }
}

}  // namespace

hipError_t LaunchHotSend(HotSend s, int m) {
  s.ready.units = unsigned(m);
  SendHotRoutes<<<m, 256>>>(s);
  return hipGetLastError();
}
hipError_t LaunchHotOutputs(const float* out, const int* card_ids, std::uint32_t* host, split::Signal ready, int m) {
  ready.units = unsigned(m * kTop);
  SendHotOutputs<<<m * kTop, 128>>>(out, card_ids, host, ready);
  return hipGetLastError();
}
hipError_t LaunchHotMerge(float* out, const int* ids, const std::uint32_t* host, split::Gate gate, int m) {
  MergeHotOutputs<<<m * kTop, 128>>>(out, ids, host, gate);
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::gpu
