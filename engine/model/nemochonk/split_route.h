// SPDX-License-Identifier: Apache-2.0
// The routing blocks of a decode pass that also send. ScanRoute (fused_decode.h) and PackRoute
// (decode_rows.h) call the unqualified RouteRow(route.router, route.down, row) for every route type except
// DynamicRouting, so SplitRouting selects the overload below without an edit of either kernel.
#pragma once
#include "../../split/signal.h"
#include "gpu_forward.h"

namespace crucible::nemochonk::gpu {

struct SplitRouter {
  vector_ops::Router card;
  // Pinned memory, laid out by SplitWire.
  int* ids;
  float* weights;
  float* rows;
  split::Signal ready;  // units = rows of the pass
};
struct SplitRouting {
  SplitRouter router;
  float* down;
};

// The results stay in VRAM as well: the route dump reads them there.
__device__ __forceinline__ void RouteRow(SplitRouter r, float* down, int row) {
  RouteRow(r.card, down, row);
  __syncthreads();
  const int t = threadIdx.x;
  for (int i = t; i < kLatent; i += kExperts) r.rows[row * kLatent + i] = down[row * kLatent + i];
  if (t < kTop) {
    r.ids[row * kTop + t] = r.card.ids[row * kTop + t];
    r.weights[row * kTop + t] = r.card.weights[row * kTop + t];
  }
  __threadfence_system();
  __syncthreads();
  if (!t) r.ready.Arrive();
}

// Routing and sending as a launch of its own, one block per row like RoutePrepared.
static __global__ void __launch_bounds__(kExperts) RouteAndSend(SplitRouter router, float* down) {
  RouteRow(router, down, blockIdx.x);
}
inline void LaunchRouteAndSend(const SplitRouting& route, int m) {
  RouteAndSend<<<m, kExperts>>>(route.router, route.down);
  HIP_OK(hipGetLastError());
}

}  // namespace crucible::nemochonk::gpu
