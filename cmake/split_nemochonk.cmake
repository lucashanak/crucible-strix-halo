# Nemochonk two-device split: tests. Included at the end of CMakeLists.txt. No target here is part of a default build
# or of ctest, except the two host tests. GPU_ARCH=gfx1151,gfx1100 gives binaries that run on both chips.

# split_nemo_gpu_test(NAME SOURCE OBJECTS...): a standalone GPU test, target and binary bin/NAME.
function(split_nemo_gpu_test NAME SOURCE)
  add_hip_tu(${NAME}_obj "${SOURCE}" test_obj -x hip)
  set(bin "${CMAKE_BINARY_DIR}/bin/${NAME}")
  add_custom_command(OUTPUT "${bin}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
    COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
            "${test_obj}" ${ARGN} ${CRUCIBLE_LINK_RPATH} -pthread -o "${bin}"
    DEPENDS "${test_obj}" ${ARGN} VERBATIM)
  add_custom_target(${NAME} DEPENDS "${bin}")
endfunction()

# Rung T1: kernels of the dense half on synthetic data, on the card alone. The other kernel checks that run there have
# targets in CMakeLists.txt (nemochonk_gpu_tests); these three had none.
foreach(op IN ITEMS dsa gdp mx8)
  split_nemo_gpu_test(nemochonk_kernel_${op}_gpu tests/nemochonk/kernel_${op}.hip)
endforeach()
set(NEMO_CARD_TESTS "")
foreach(op IN ITEMS g64 sparse_w2 huffman native_prefill native_wide native_scan native_attend native_select native_gather native_tile)
  list(APPEND NEMO_CARD_TESTS "${CMAKE_BINARY_DIR}/bin/nemochonk_${op}_gpu")
endforeach()
add_custom_target(nemochonk_split_card_tests DEPENDS
  nemochonk_kernel_dsa_gpu nemochonk_kernel_gdp_gpu nemochonk_kernel_mx8_gpu ${NEMO_CARD_TESTS})

# The placement table, no GPU.
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/nemochonk/split_placement_test.cc")
  add_executable(nemochonk_split_placement_test tests/nemochonk/split_placement_test.cc)
  target_compile_options(nemochonk_split_placement_test PRIVATE -UNDEBUG)
  target_include_directories(nemochonk_split_placement_test PRIVATE "${CMAKE_SOURCE_DIR}")
  target_link_libraries(nemochonk_split_placement_test PRIVATE crucible_host Threads::Threads)
  add_test(NAME nemochonk_split_placement_test COMMAND nemochonk_split_placement_test)
endif()

# Rung T2: the synthetic 28-layer loop on both devices, no model.
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/nemochonk/split_loop_gpu.hip")
  split_nemo_gpu_test(nemochonk_split_loop_gpu tests/nemochonk/split_loop_gpu.hip ${NEMO_SPLIT_OBJS})
endif()

# Rungs T3 to T5: the real engine and the check list in one process. The TU holds the whole engine, so the plugin's
# backend object is not linked. Usage: tests/nemochonk/split_live.cc; runs and comparisons: tools/nemo_split_check.py.
add_hip_tu(nemochonk_split_live_obj tests/nemochonk/split_live.cc NEMO_SPLIT_LIVE_OBJ -x hip)
set(NEMO_SPLIT_LIVE "${CMAKE_BINARY_DIR}/bin/nemochonk_split_live")
add_custom_command(OUTPUT "${NEMO_SPLIT_LIVE}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${NEMO_SPLIT_LIVE_OBJ}" "${NEMO_DFLASH2}" ${NEMO_SCALAR_OBJS} ${NEMO_SPLIT_OBJS}
          -Wl,--start-group "$<TARGET_FILE:crucible_host>" "$<TARGET_FILE:crucible_constraint>"
          "$<TARGET_FILE:crucible_xgr_core>" -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -pthread -o "${NEMO_SPLIT_LIVE}"
  DEPENDS "${NEMO_SPLIT_LIVE_OBJ}" "${NEMO_DFLASH2}" ${NEMO_SCALAR_OBJS} ${NEMO_SPLIT_OBJS} crucible_host crucible_constraint crucible_xgr_core
  VERBATIM)
add_custom_target(nemochonk_split_live DEPENDS "${NEMO_SPLIT_LIVE}")
add_test(NAME nemo_lanes_window_selftest
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/nemo_lanes_window.py" selftest)
add_test(NAME nemo_split_check_selftest
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/nemo_split_check.py" selftest)
