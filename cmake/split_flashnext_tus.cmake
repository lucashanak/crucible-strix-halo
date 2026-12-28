# Flash-Next two-device split: the expert side and its hop kernels. Included by CMakeLists.txt before the engine library.
# Not in CRUCIBLE_CORE_KERNEL_TU_SPECS: the Qwen4 plugin builds that list and has no split.
add_hip_tu(crucible_split_experts engine/runtime/split_experts_tu.hip SPLIT_EXPERTS_OBJ)
add_hip_tu(crucible_split_wake engine/runtime/split_wake_tu.hip SPLIT_WAKE_OBJ)
list(APPEND CRUCIBLE_KERNEL_TU_OBJS "${SPLIT_EXPERTS_OBJ}" "${SPLIT_WAKE_OBJ}")
