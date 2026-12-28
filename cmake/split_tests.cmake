# Tests of the shared two-device layer (engine/split). Included at the end of CMakeLists.txt.
add_executable(split_plan_test tests/split/split_plan_test.cc)
add_executable(split_fake_hip_test tests/split/split_fake_hip_test.cc)
target_include_directories(split_fake_hip_test PRIVATE tests/split/fake)
# The test includes the HIP source as plain C++.
set_property(SOURCE tests/split/split_fake_hip_test.cc APPEND PROPERTY OBJECT_DEPENDS
  "${CMAKE_SOURCE_DIR}/engine/split/split.hip")
# The prompt lanes of Nano: engine/model/nemochonk/split_lanes.h in a small network on the same fake HIP.
add_executable(split_nano_lanes_test tests/split/split_nano_lanes_test.cc)
target_include_directories(split_nano_lanes_test PRIVATE tests/split/fake)
target_compile_options(split_nano_lanes_test PRIVATE -O2)
set_property(SOURCE tests/split/split_nano_lanes_test.cc APPEND PROPERTY OBJECT_DEPENDS
  "${CMAKE_SOURCE_DIR}/engine/split/split.hip;${CMAKE_SOURCE_DIR}/engine/model/nemochonk/split_lane_members.inc")
foreach(name IN ITEMS split_plan_test split_fake_hip_test split_nano_lanes_test)
  target_compile_options(${name} PRIVATE -UNDEBUG)
  add_test(NAME ${name} COMMAND ${name})
endforeach()

# GPU test, not part of ALL or ctest: both devices need GPU_ARCH=gfx1151,gfx1100. Usage: tests/split/split_hop_gpu.hip.
add_hip_tu(split_hop_gpu_obj tests/split/split_hop_gpu.hip SPLIT_HOP_OBJ)
set(SPLIT_HOP_BIN "${CMAKE_BINARY_DIR}/bin/split_hop_gpu")
add_custom_command(OUTPUT "${SPLIT_HOP_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${SPLIT_HOP_OBJ}" "${SPLIT_OBJ}" ${CRUCIBLE_LINK_RPATH} -o "${SPLIT_HOP_BIN}"
  DEPENDS "${SPLIT_HOP_OBJ}" "${SPLIT_OBJ}" VERBATIM)
add_custom_target(split_hop_gpu DEPENDS "${SPLIT_HOP_BIN}")
