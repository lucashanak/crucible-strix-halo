// Signed 32 x 32 + 64 bit multiply-add in one instruction, for the DSA index scores.
#pragma once
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>

namespace crucible::nemochonk::kernels {

// sum += a * b. Clang otherwise emits unsigned MADs and sign corrections.
__device__ __forceinline__ void mad_i64(int64_t& sum, int a, int b) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
  // These chips can forward the first half of the result into the addend of the same instruction. The destination must
  // not overlap a source, and the compiler does not check that inside asm.
  int64_t next;
  asm("v_mad_i64_i32 %0, null, %1, %2, %3" : "=&v"(next) : "v"(a), "v"(b), "v"(sum));
  sum = next;
#else
  asm("v_mad_i64_i32 %0, null, %1, %2, %0" : "+v"(sum) : "v"(a), "v"(b));
#endif
}

}  // namespace crucible::nemochonk::kernels
#endif
