cmake_minimum_required(VERSION 3.16)
project(fuselane LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(fuselane
  src/conv_naive.cpp
  src/conv_implicit_gemm.cpp
  src/epilogue.cpp
  src/overlap_schedule.cpp
)
target_include_directories(fuselane PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(fuselane PRIVATE -Wall -Wextra -ffp-contract=off)

function(fuselane_cxx target)
  target_link_libraries(${target} PRIVATE fuselane)
  target_compile_options(${target} PRIVATE -Wall -Wextra -ffp-contract=off)
endfunction()

add_executable(fuselane_conv src/cli.cpp)
fuselane_cxx(fuselane_conv)

add_executable(fuselane_bench src/bench.cpp)
fuselane_cxx(fuselane_bench)

add_executable(fuselane_test_conv tests/test_conv.cpp)
fuselane_cxx(fuselane_test_conv)

add_executable(fuselane_test_overlap tests/test_overlap.cpp)
fuselane_cxx(fuselane_test_overlap)

enable_testing()
add_test(NAME conv COMMAND fuselane_test_conv)
add_test(NAME overlap COMMAND fuselane_test_overlap)

option(FUSELANE_CUDA "Build CUDA kernels when nvcc is available" ON)
if(FUSELANE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(FUSELANE_CUDA_ARCHS 70 75 80 86 90)

    add_library(fuselane_cuda STATIC
      cuda/naive_conv.cu
      cuda/implicit_gemm_tiled.cu
    )
    target_include_directories(fuselane_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(fuselane_cuda PROPERTIES CUDA_ARCHITECTURES "${FUSELANE_CUDA_ARCHS}")

    add_executable(fuselane_bench_cuda cuda/bench_conv.cu)
    target_link_libraries(fuselane_bench_cuda PRIVATE fuselane_cuda fuselane)
    set_target_properties(fuselane_bench_cuda PROPERTIES CUDA_ARCHITECTURES "${FUSELANE_CUDA_ARCHS}")

    add_executable(fuselane_wmma cuda/wmma_fused_fp16.cu)
    set_target_properties(fuselane_wmma PROPERTIES CUDA_ARCHITECTURES "${FUSELANE_CUDA_ARCHS}")

    if(CUTLASS_DIR)
      add_executable(fuselane_cutlass cuda/cutlass_fused_fp16.cu)
      target_include_directories(fuselane_cutlass PRIVATE ${CUTLASS_DIR}/include)
      target_compile_options(fuselane_cutlass PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
      set_target_properties(fuselane_cutlass PROPERTIES CUDA_ARCHITECTURES 80)
    endif()

    find_path(CUDNN_INCLUDE_DIR cudnn.h)
    find_library(CUDNN_LIBRARY cudnn)
    if(CUDNN_INCLUDE_DIR AND CUDNN_LIBRARY)
      add_executable(fuselane_cudnn cuda/bench_vs_cudnn.cu)
      target_include_directories(fuselane_cudnn PRIVATE ${CUDNN_INCLUDE_DIR})
      target_link_libraries(fuselane_cudnn PRIVATE fuselane_cuda ${CUDNN_LIBRARY})
      set_target_properties(fuselane_cudnn PROPERTIES CUDA_ARCHITECTURES "${FUSELANE_CUDA_ARCHS}")
    endif()

    find_path(NCCL_INCLUDE_DIR nccl.h)
    find_library(NCCL_LIBRARY nccl)
    if(NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
      add_executable(fuselane_nccl cuda/nccl_overlap.cu)
      target_include_directories(fuselane_nccl PRIVATE ${NCCL_INCLUDE_DIR})
      target_link_libraries(fuselane_nccl PRIVATE fuselane_cuda ${NCCL_LIBRARY})
      set_target_properties(fuselane_nccl PROPERTIES CUDA_ARCHITECTURES "${FUSELANE_CUDA_ARCHS}")
    endif()
  endif()
endif()
