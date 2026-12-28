// Flash-Next split: the hop kernels of SplitExperts (runtime/split_experts.h). Included by split_experts_tu.hip only.
//
// A decode hop packs, converts and publishes in one launch, and waits and converts in one launch: two launches a layer
// less than with separate copies. Prompt rows move by DMA, so their two kernels touch VRAM only.
#pragma once
#include "../gfx1151/common.h"
#include "../model/flashnext/geometry.h"
#include "../split/signal.h"

namespace crucible {

constexpr int kSplitThreads = 256;
constexpr int kSplitWords = kHidden / 2;       // words of one fp16 row
constexpr int kSplitLogits = kExperts + 1;     // the routed experts and the shared gate
constexpr int kSplitCombBlocks = kHidden / 128;
constexpr int kSplitXPer = kSplitWords / kSplitThreads;   // words of x per thread
constexpr int kSplitLogPer = kExperts / kSplitThreads;    // logits per thread, without the shared gate
static_assert(kSplitWords % kSplitThreads == 0 && kExperts % kSplitThreads == 0 && kHidden % 128 == 0);

// True for every thread of the block once the rows of `gate` may be read. The barrier orders the block behind the one
// polling lane; the fence is per wave, because the waves of a block may run on two CUs with their own L0.
// `arrived` is one shared int of the kernel.
__device__ __forceinline__ bool SplitArrived(const split::Gate& gate, int* arrived) {
  if (threadIdx.x == 0) *arrived = gate.Wait() ? 1 : 0;
  __syncthreads();
  if (*arrived == 0) return false;
  __threadfence_system();
  return true;
}

// Card, one block per row: x as fp16 and the router logits to pinned memory, then publish (one unit per block).
// __float2half is the first step of every expert input transform (RoundH), so the wire loses nothing.
__global__ void __launch_bounds__(kSplitThreads)
    SplitDecodePackKernel(const float* __restrict__ x, const float* __restrict__ rlog, uint32_t* __restrict__ wx,
                          float* __restrict__ wlog, split::Signal signal) {
  const int r = blockIdx.x, t = threadIdx.x;
  const float2* xr = reinterpret_cast<const float2*>(x + (size_t)r * kHidden) + t;
  const float* lr = rlog + (size_t)r * kSplitLogits + t;
  float2 v[kSplitXPer];
  float e[kSplitLogPer];
#pragma unroll
  for (int k = 0; k < kSplitXPer; ++k) v[k] = xr[kSplitThreads * k];
#pragma unroll
  for (int k = 0; k < kSplitLogPer; ++k) e[k] = lr[kSplitThreads * k];
  uint32_t* xw = wx + (size_t)r * kSplitWords + t;
  float* lw = wlog + (size_t)r * kSplitLogits + t;
#pragma unroll
  for (int k = 0; k < kSplitXPer; ++k) {
    const __half2 h = __floats2half2_rn(v[k].x, v[k].y);
    xw[kSplitThreads * k] = *reinterpret_cast<const uint32_t*>(&h);
  }
#pragma unroll
  for (int k = 0; k < kSplitLogPer; ++k) lw[kSplitThreads * k] = e[k];
  if (t == 0) lw[kExperts] = lr[kExperts];  // the shared gate
  __threadfence_system();
  __syncthreads();
  if (t == 0) signal.Arrive();
}

// Experts' device, one block per row: wait, then x back to fp32 and the logits. After a timeout both keep old values.
__global__ void __launch_bounds__(kSplitThreads)
    SplitDecodeUnpackKernel(split::Gate gate, const uint32_t* __restrict__ wx, const float* __restrict__ wlog,
                            float* __restrict__ x, float* __restrict__ rlog) {
  __shared__ int arrived;
  if (!SplitArrived(gate, &arrived)) return;
  const int r = blockIdx.x, t = threadIdx.x;
  const uint32_t* xw = wx + (size_t)r * kSplitWords + t;
  const float* lw = wlog + (size_t)r * kSplitLogits + t;
  uint32_t v[kSplitXPer];
  float e[kSplitLogPer];
#pragma unroll
  for (int k = 0; k < kSplitXPer; ++k) v[k] = xw[kSplitThreads * k];
#pragma unroll
  for (int k = 0; k < kSplitLogPer; ++k) e[k] = lw[kSplitThreads * k];
  float2* xr = reinterpret_cast<float2*>(x + (size_t)r * kHidden) + t;
  float* lr = rlog + (size_t)r * kSplitLogits + t;
#pragma unroll
  for (int k = 0; k < kSplitXPer; ++k) xr[kSplitThreads * k] = __half22float2(*reinterpret_cast<const __half2*>(&v[k]));
#pragma unroll
  for (int k = 0; k < kSplitLogPer; ++k) lr[kSplitThreads * k] = e[k];
  if (t == 0) lr[kExperts] = lw[kExperts];
}

// Card, one block per row: wait, then H[r][s] = fmaf(post[r][s], y[r], H[r][s]), the last step of MoeSgStageKernel,
// MoeStageKernel and MoeRowsCombineKernel. Every pinned word is read once, and all loads of a thread issue before the
// first use: each is a round trip over the link.
__global__ void __launch_bounds__(kSplitThreads)
    SplitDecodeInjectKernel(split::Gate gate, const float* __restrict__ wy, const float* __restrict__ post,
                            float* __restrict__ H, int ldh) {
  constexpr int kPer = kHidden / kSplitThreads;
  __shared__ int arrived;
  if (!SplitArrived(gate, &arrived)) return;
  const int r = blockIdx.x, t = threadIdx.x;
  float y[kPer], g[kStreams];
#pragma unroll
  for (int k = 0; k < kPer; ++k) y[k] = wy[(size_t)r * kHidden + t + kSplitThreads * k];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) g[s] = post[r * kStreams + s];
  float* hr = H + (size_t)r * ldh;
#pragma unroll
  for (int k = 0; k < kPer; ++k) {
    const int d = t + kSplitThreads * k;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) hr[s * kHidden + d] = __fmaf_rn(g[s], y[k], hr[s * kHidden + d]);
  }
}

// Card: the sources of a prompt hop into the staging of its slot. xq: 16-byte elements; words: ids and weights.
__global__ void __launch_bounds__(kSplitThreads)
    SplitPromptStageKernel(const uint4* __restrict__ x, uint4* __restrict__ sx, size_t xq,
                           const uint32_t* __restrict__ ids, uint32_t* __restrict__ sids, size_t nids,
                           const uint32_t* __restrict__ wts, uint32_t* __restrict__ swts, size_t nwts) {
  const size_t stride = (size_t)gridDim.x * kSplitThreads;
  const size_t first = (size_t)blockIdx.x * kSplitThreads + threadIdx.x;
  for (size_t i = first; i < xq; i += stride) sx[i] = x[i];
  for (size_t i = first; i < nids; i += stride) sids[i] = ids[i];
  for (size_t i = first; i < nwts; i += stride) swts[i] = wts[i];
}

// Card: the residual part of PrefillMoeCombineKernel, with its wave layout: one wave per row and 128 columns.
// Fp16: Fp16ResidualAdd4 as there. Fp32: that kernel writes h += gate * y, which compiles to this fmaf.
template <bool Fp16>
__global__ void __launch_bounds__(kSplitThreads)
    SplitPromptInjectKernel(int rows, const float* __restrict__ y, const float* __restrict__ post,
                            void* __restrict__ H, int ldh) {
  const int w = blockIdx.x * (kSplitThreads / 32) + (threadIdx.x >> 5);
  if (w >= rows * kSplitCombBlocks) return;
  const int r = w / kSplitCombBlocks, c = w % kSplitCombBlocks * 128 + (threadIdx.x & 31) * 4;
  const float4 q = *reinterpret_cast<const float4*>(y + (size_t)r * kHidden + c);
  const float v[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    const float gate = post[r * kStreams + s];
    const size_t at = (size_t)r * ldh + s * kHidden + c;
    if constexpr (Fp16) {
      Fp16ResidualAdd4(static_cast<uint16_t*>(H) + at, v, gate);
    } else {
      float4* h = reinterpret_cast<float4*>(static_cast<float*>(H) + at);
      const float4 o = *h;
      *h = make_float4(__fmaf_rn(gate, v[0], o.x), __fmaf_rn(gate, v[1], o.y), __fmaf_rn(gate, v[2], o.z),
                       __fmaf_rn(gate, v[3], o.w));
    }
  }
}

}  // namespace crucible
