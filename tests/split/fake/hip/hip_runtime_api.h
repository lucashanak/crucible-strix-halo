// The part of the HIP API that engine/split uses, for split_fake_hip_test.cc. The definitions are in that test.
#pragma once
#include <cstddef>

enum hipError_t {
  hipSuccess = 0,
  hipErrorInvalidValue = 1,
  hipErrorOutOfMemory = 2,
  hipErrorInvalidDevice = 101,
  hipErrorInvalidHandle = 400,
};
enum hipDeviceAttribute_t { hipDeviceAttributeIntegrated, hipDeviceAttributeWallClockRate };
enum hipMemcpyKind { hipMemcpyHostToHost, hipMemcpyHostToDevice, hipMemcpyDeviceToHost, hipMemcpyDeviceToDevice };
struct FakeStream;
struct FakeEvent;
using hipStream_t = FakeStream*;
using hipEvent_t = FakeEvent*;
using hipDevice_t = int;

inline constexpr unsigned hipHostMallocPortable = 1, hipHostMallocMapped = 2, hipHostMallocCoherent = 0x40000000;
inline constexpr unsigned hipStreamNonBlocking = 1, hipEventDisableTiming = 2;

const char* hipGetErrorString(hipError_t);
hipError_t hipGetLastError();
hipError_t hipGetDeviceCount(int*);
hipError_t hipGetDevice(int*);
hipError_t hipSetDevice(int);
hipError_t hipDeviceGetAttribute(int*, hipDeviceAttribute_t, int);
hipError_t hipDeviceGetName(char*, int, hipDevice_t);
hipError_t hipDeviceSynchronize();
hipError_t hipMalloc(void**, std::size_t);
hipError_t hipFree(void*);
hipError_t hipHostMalloc(void**, std::size_t, unsigned);
hipError_t hipHostFree(void*);
hipError_t hipMemset(void*, int, std::size_t);
hipError_t hipMemcpy(void*, const void*, std::size_t, hipMemcpyKind);
hipError_t hipMemcpyAsync(void*, const void*, std::size_t, hipMemcpyKind, hipStream_t);
hipError_t hipMemGetInfo(std::size_t* free, std::size_t* total);
hipError_t hipStreamCreateWithFlags(hipStream_t*, unsigned);
hipError_t hipStreamCreateWithPriority(hipStream_t*, unsigned, int priority);
hipError_t hipStreamGetPriority(hipStream_t, int*);
hipError_t hipDeviceGetStreamPriorityRange(int* least, int* greatest);
hipError_t hipStreamDestroy(hipStream_t);
hipError_t hipStreamSynchronize(hipStream_t);
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned);
hipError_t hipEventCreateWithFlags(hipEvent_t*, unsigned);
hipError_t hipEventDestroy(hipEvent_t);
hipError_t hipEventRecord(hipEvent_t, hipStream_t);
