# MiniMax M2.7 uses the Strata engine cache, GPU kernels and Ling router.
if(NOT STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP OR NOT CMAKE_SYSTEM_NAME MATCHES "^(Linux|Windows)$")
  message(FATAL_ERROR "MiniMax M2 requires Linux or Windows with STRATA_ENABLE_CUDA=ON")
endif()
if(NOT CMAKE_CUDA_ARCHITECTURES MATCHES "^[0-9]+$" OR CMAKE_CUDA_ARCHITECTURES LESS 75)
  message(FATAL_ERROR "Choose one numeric CUDA architecture for MiniMax M2, e.g. -DCMAKE_CUDA_ARCHITECTURES=75")
endif()
find_package(Threads REQUIRED)
add_library(strata_minimax_m2 STATIC batch_moe.cpp helpers.cpp profile.cpp file_tier.cpp kv_storage.cpp sessions.cpp cpu_experts.cpp decode_graph.cu residency.cpp dense.cu expert_mma.cu ops.cu
  ../ling32/ling32_layers.cu
  # M2's calibration and reference runs use precise division, square root
  # and trigonometry here. The parent kernel target enables fast math.
  ../kernels/cuda/native_qsa.cu ../kernels/cuda/native_moe.cu ../kernels/cuda/native_rope.cu)
target_compile_definitions(strata_minimax_m2 PRIVATE STRATA_L32_ROUTER_ONLY=1)
target_include_directories(strata_minimax_m2 PUBLIC ../ling32 PRIVATE ../../third_party/ggml)
target_link_libraries(strata_minimax_m2 PUBLIC strata_engine strata_spec CUDA::cudart Threads::Threads)
target_compile_options(strata_minimax_m2 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
if(WIN32)
  target_sources(strata_minimax_m2 PRIVATE ../platform/vram_guard.cpp)
endif()
if(MSVC)
  # Keep the same host stack and code page as the main Strata executable.
  target_compile_options(strata_minimax_m2 PUBLIC
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj,/utf-8>
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj;/utf-8>)
  target_compile_definitions(strata_minimax_m2 PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_options(strata_minimax_m2 INTERFACE "LINKER:/STACK:8388608")
else()
  target_compile_options(strata_minimax_m2 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffunction-sections,-fdata-sections>
    $<$<COMPILE_LANGUAGE:CXX>:-ffunction-sections;-fdata-sections>)
  target_link_options(strata_minimax_m2 INTERFACE -Wl,--gc-sections)
endif()
# Keep the SM75 reduction order and fused prefill specialization local to this
# shape. Resolve these symbols before the default object in libstrata_kernels.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "75")
  target_sources(strata_minimax_m2 PRIVATE ../kernels/cuda/iq_kernels.cu)
  target_compile_definitions(strata_minimax_m2 PRIVATE STRATA_MM2_IQ_PREFILL=1)
endif()
add_executable(strata-minimax-m2 main.cpp)
strata_utf8_manifest(strata-minimax-m2)
target_compile_definitions(strata-minimax-m2 PRIVATE MM2_BUILD_ARCH=${CMAKE_CUDA_ARCHITECTURES})
target_link_libraries(strata-minimax-m2 PRIVATE strata_minimax_m2)
install(TARGETS strata-minimax-m2 RUNTIME DESTINATION bin COMPONENT minimax_m2)

# Local calibration driver. The serving binary never accepts layer swap commands.
add_executable(strata-minimax-m2-probe EXCLUDE_FROM_ALL main.cpp)
strata_utf8_manifest(strata-minimax-m2-probe)
target_compile_definitions(strata-minimax-m2-probe PRIVATE MM2_BUILD_ARCH=${CMAKE_CUDA_ARCHITECTURES} MM2_CALIBRATION)
target_link_libraries(strata-minimax-m2-probe PRIVATE strata_minimax_m2)

if(STRATA_BUILD_TESTS)
  set(STRATA_M2_TEST_GGUF "" CACHE FILEPATH "Optional first shard of MiniMax M2.7 UD-Q4_K_M for the dense test")
  set(tests host_memory router rope greedy schedule profile elastic helpers file_tier sessions sampler layer_split serve_input chat attention kv8 kv4 kv_storage fast_attention residency batch_moe decode_graph expert_mma)
  if(STRATA_M2_TEST_GGUF)
    list(APPEND tests dense)
    set(dense_args "${STRATA_M2_TEST_GGUF}")
  endif()
  foreach(test IN LISTS tests)
    add_executable(mm2_${test}_test ${test}_test.cpp)
    target_link_libraries(mm2_${test}_test PRIVATE strata_minimax_m2)
    strata_utf8_manifest(mm2_${test}_test)
    target_compile_options(mm2_${test}_test PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/UNDEBUG,-UNDEBUG>)
    if(test STREQUAL "helpers")
      target_compile_definitions(mm2_helpers_test PRIVATE MM2_BUILD_ARCH=${CMAKE_CUDA_ARCHITECTURES})
    endif()
    add_test(NAME mm2_${test} COMMAND mm2_${test}_test ${${test}_args})
    set_tests_properties(mm2_${test} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)
  endforeach()
  add_test(NAME mm2_min1 COMMAND mm2_decode_graph_test)
  set_tests_properties(mm2_min1 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240 ENVIRONMENT "STRATA_PCIE_MIN1=1")
  add_test(NAME mm2_prefill_max COMMAND mm2_batch_moe_test --largest)
  set_tests_properties(mm2_prefill_max PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)
  add_test(NAME mm2_expert_mma64 COMMAND mm2_expert_mma_test 8 1 64)
  set_tests_properties(mm2_expert_mma64 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)
endif()
