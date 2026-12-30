# Flash-Next two-device split: tests (tests/split_flashnext). Included at the end of CMakeLists.txt.
if(QWEN4_MODEL_TARGET)
  return()
endif()

# Lane order and memory budget, no HIP.
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/split_flashnext/split_fn_lanes_test.cc")
  add_executable(split_fn_lanes_test tests/split_flashnext/split_fn_lanes_test.cc)
  target_compile_options(split_fn_lanes_test PRIVATE -UNDEBUG)
  add_test(NAME split_fn_lanes_test COMMAND split_fn_lanes_test)
endif()

# Read plan of the fast load (CRUCIBLE_FN_LOAD), no HIP.
add_executable(split_fn_fast_plan_test tests/split_flashnext/split_fn_fast_plan_test.cc)
target_link_libraries(split_fn_fast_plan_test PRIVATE Threads::Threads)
target_compile_options(split_fn_fast_plan_test PRIVATE -O2 -UNDEBUG)
add_test(NAME split_fn_fast_plan_test COMMAND split_fn_fast_plan_test)

# The two decode lanes: the cut of every pass, the state logic of a cut user, the order of the steps. No HIP.
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/split_flashnext/split_fn_decode_lanes_test.cc")
  add_executable(split_fn_decode_lanes_test tests/split_flashnext/split_fn_decode_lanes_test.cc)
  target_compile_options(split_fn_decode_lanes_test PRIVATE -O2 -UNDEBUG)
  add_test(NAME split_fn_decode_lanes_test COMMAND split_fn_decode_lanes_test)
endif()

# The launches that the batch session plans for an engine with prompt lanes, no HIP.
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/split_flashnext/split_fn_launch_test.cc")
  add_executable(split_fn_launch_test tests/split_flashnext/split_fn_launch_test.cc)
  target_link_libraries(split_fn_launch_test PRIVATE crucible_host crucible_constraint Threads::Threads)
  target_compile_options(split_fn_launch_test PRIVATE -O2 -UNDEBUG)
  add_test(NAME split_fn_launch_test COMMAND split_fn_launch_test)
endif()

# One full context in the K/V pool of the split, no HIP.
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/split_flashnext/split_fn_pool_test.cc")
  add_executable(split_fn_pool_test tests/split_flashnext/split_fn_pool_test.cc)
  target_link_libraries(split_fn_pool_test PRIVATE crucible_host crucible_constraint Threads::Threads)
  target_compile_options(split_fn_pool_test PRIVATE -O2 -UNDEBUG)
  add_test(NAME split_fn_pool_test COMMAND split_fn_pool_test)
endif()

# Lane batches of the batch session against solo prompts, no HIP.
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/split_flashnext/split_fn_lane_batch_test.cc")
  add_executable(split_fn_lane_batch_test tests/split_flashnext/split_fn_lane_batch_test.cc)
  target_link_libraries(split_fn_lane_batch_test PRIVATE crucible_host crucible_constraint Threads::Threads)
  target_compile_options(split_fn_lane_batch_test PRIVATE -O2 -UNDEBUG)
  add_test(NAME split_fn_lane_batch_test COMMAND split_fn_lane_batch_test)
endif()

# The checkpoint on the card (ckpt=1): its host copy in every order of saves, loads, ends and failures. No HIP.
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/split_flashnext/split_fn_card_checkpoint_test.cc")
  add_executable(split_fn_card_checkpoint_test tests/split_flashnext/split_fn_card_checkpoint_test.cc)
  target_link_libraries(split_fn_card_checkpoint_test PRIVATE crucible_host crucible_constraint Threads::Threads)
  target_compile_options(split_fn_card_checkpoint_test PRIVATE -O2 -UNDEBUG)
  add_test(NAME split_fn_card_checkpoint_test COMMAND split_fn_card_checkpoint_test)
endif()

# The last two launches of a prompt as one (join=1) against two launches. No HIP.
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/split_flashnext/split_fn_tail_join_test.cc")
  add_executable(split_fn_tail_join_test tests/split_flashnext/split_fn_tail_join_test.cc)
  target_link_libraries(split_fn_tail_join_test PRIVATE crucible_host crucible_constraint Threads::Threads)
  target_compile_options(split_fn_tail_join_test PRIVATE -O2 -UNDEBUG)
  add_test(NAME split_fn_tail_join_test COMMAND split_fn_tail_join_test)
endif()

# The reader of the traces (CRUCIBLE_SPLIT=...,trace=FILE).
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME split_fn_trace_selftest
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/split_fn_trace.py" selftest)

# Hops, lanes, MoE launches and the synthetic decode loop, without a model. Not part of ALL or ctest: it needs a GPU, and
# a run on both devices needs GPU_ARCH=gfx1151,gfx1100. It links the kernel objects like the smoke binary.
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/split_flashnext/split_fn_gpu_test.hip")
  add_hip_tu(split_fn_gpu_test_obj tests/split_flashnext/split_fn_gpu_test.hip SPLIT_FN_GPU_OBJ)
  set(SPLIT_FN_GPU_BIN "${CMAKE_BINARY_DIR}/bin/split_fn_gpu_test")
  add_custom_command(OUTPUT "${SPLIT_FN_GPU_BIN}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
    COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
            "${SPLIT_FN_GPU_OBJ}" ${CRUCIBLE_KERNEL_TU_OBJS}
            -Wl,--start-group "$<TARGET_FILE:crucible_host>" "$<TARGET_FILE:crucible_constraint>"
            "$<TARGET_FILE:crucible_xgr_core>" -Wl,--end-group
            ${CRUCIBLE_LINK_RPATH} -pthread -o "${SPLIT_FN_GPU_BIN}"
    DEPENDS "${SPLIT_FN_GPU_OBJ}" ${CRUCIBLE_KERNEL_TU_OBJS} crucible_host crucible_constraint crucible_xgr_core VERBATIM)
  add_custom_target(split_fn_gpu_test DEPENDS "${SPLIT_FN_GPU_BIN}")
endif()

# The Loader on a real checkpoint with HIP calls that only hash on the CPU: tests/split_flashnext/fn_load_check.hip.
# Not part of ALL or ctest: it needs the checkpoint. It never opens a GPU.
add_hip_tu(fn_load_check_obj tests/split_flashnext/fn_load_check.hip FN_LOAD_CHECK_OBJ)
set(FN_LOAD_CHECK_BIN "${CMAKE_BINARY_DIR}/bin/fn_load_check")
add_custom_command(OUTPUT "${FN_LOAD_CHECK_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${FN_LOAD_CHECK_OBJ}" ${CRUCIBLE_KERNEL_TU_OBJS}
          -Wl,--start-group "$<TARGET_FILE:crucible_host>" "$<TARGET_FILE:crucible_constraint>"
          "$<TARGET_FILE:crucible_xgr_core>" -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -pthread -o "${FN_LOAD_CHECK_BIN}"
  DEPENDS "${FN_LOAD_CHECK_OBJ}" ${CRUCIBLE_KERNEL_TU_OBJS} crucible_host crucible_constraint crucible_xgr_core VERBATIM)
add_custom_target(fn_load_check DEPENDS "${FN_LOAD_CHECK_BIN}")
