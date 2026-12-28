// Included by engine.hip, outside every namespace. A one-file build (make, bench/*.hip) links no kernel objects, so it
// takes in the two sources of the two-device split. A CMake build (MODULAR_BUILD) links their objects instead.
#pragma once
#if !defined(MODULAR_BUILD) && !defined(QWEN4_MODEL_TARGET)
#include "../split/split.hip"
#include "split_experts_tu.hip"
#include "split_wake_tu.hip"
#undef MODULAR_BUILD
#undef MODULAR_SKIP_SHARED_GLOBALS
#endif
