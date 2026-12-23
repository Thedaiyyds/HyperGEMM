cmake_minimum_required(VERSION 3.26)
project(HyperGEMM LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(HYPERGEMM_BUILD_PYTHON "Build PyTorch _C extension" ON)
option(HYPERGEMM_BUILD_TESTS "Compile test-only legacy QMMA reference kernel" ON)
option(HYPERGEMM_ENABLE_ALL_SCHEDULERS "Compile all M3 ablation schedulers (S0-S3)" OFF)
set(HYPERGEMM_CUDA_ARCHS "120f" CACHE STRING "Semicolon-separated CUDA SM archs (e.g. 120f or 120a;121a)")
set(HYPERGEMM_CUTLASS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass" CACHE PATH "Path to CUTLASS 4.x checkout")

if(NOT EXISTS "${HYPERGEMM_CUTLASS_DIR}/include/cutlass/arch/reg_reconfig.h")
  message(FATAL_ERROR "CUTLASS headers not found at ${HYPERGEMM_CUTLASS_DIR}. Run scripts/fetch_cutlass.sh or pass -DHYPERGEMM_CUTLASS_DIR=...")
endif()

find_package(CUDAToolkit REQUIRED)
if(CUDAToolkit_VERSION VERSION_LESS "13.0")
  message(FATAL_ERROR "HyperGEMM requires CUDA Toolkit >= 13.0 (found ${CUDAToolkit_VERSION})")
endif()
if("120f" IN_LIST HYPERGEMM_CUDA_ARCHS AND CUDAToolkit_VERSION VERSION_LESS "13.1")
  message(FATAL_ERROR "compute_120f/sm_120f family-specific target requires CUDA Toolkit >= 13.1 (found ${CUDAToolkit_VERSION})")
endif()

# Build explicit -gencode flags (required for compute_120f/compute_120a family/arch features)
set(HYPERGEMM_GENCODE_FLAGS "")
foreach(arch IN LISTS HYPERGEMM_CUDA_ARCHS)
  list(APPEND HYPERGEMM_GENCODE_FLAGS "-gencode=arch=compute_${arch},code=sm_${arch}")
endforeach()

# 1. Pure C++/CUDA static library (ZERO libtorch dependency)
set(HYPERGEMM_CORE_SOURCES
  csrc/runtime/device_props.cpp
  csrc/kernels/dense_fp8_gemm.cu
  csrc/kernels/grouped_fp8_gemm.cu
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/plan_moe_tiles.cu")
  list(APPEND HYPERGEMM_CORE_SOURCES csrc/kernels/plan_moe_tiles.cu)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/fused_moe_fp8.cu")
  list(APPEND HYPERGEMM_CORE_SOURCES csrc/kernels/fused_moe_fp8.cu)
endif()
if(HYPERGEMM_BUILD_TESTS)
  list(APPEND HYPERGEMM_CORE_SOURCES csrc/kernels/legacy_qmma_ref.cu)
endif()

add_library(hypergemm STATIC ${HYPERGEMM_CORE_SOURCES})
set_target_properties(hypergemm PROPERTIES CUDA_ARCHITECTURES OFF)
target_include_directories(hypergemm
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/include
    ${CUDAToolkit_INCLUDE_DIRS}
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
    ${HYPERGEMM_CUTLASS_DIR}/include
)
target_compile_definitions(hypergemm
  PUBLIC
    $<$<BOOL:${HYPERGEMM_BUILD_TESTS}>:HYPERGEMM_BUILD_TESTS=1>
    $<$<BOOL:${HYPERGEMM_ENABLE_ALL_SCHEDULERS}>:HYPERGEMM_ENABLE_ALL_SCHEDULERS=1>
)
target_compile_options(hypergemm PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --expt-relaxed-constexpr -Xptxas=-v ${HYPERGEMM_GENCODE_FLAGS}>
)
target_link_libraries(hypergemm PUBLIC CUDA::cudart CUDA::cuda_driver)

# 2. Thin PyTorch TORCH_LIBRARY extension (compiled by host g++, no nvcc minor-version check)
if(HYPERGEMM_BUILD_PYTHON)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import sysconfig; from torch.utils.cpp_extension import include_paths; print(';'.join(include_paths(device_type='cuda') + [sysconfig.get_path('include')]))"
    OUTPUT_VARIABLE TORCH_INC_DIRS OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _TORCH_RC
  )
  if(NOT _TORCH_RC EQUAL 0)
    message(FATAL_ERROR "Failed to query PyTorch paths via ${Python3_EXECUTABLE}")
  endif()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "from torch.utils.cpp_extension import library_paths; print(';'.join(library_paths(device_type='cuda')))"
    OUTPUT_VARIABLE TORCH_LIB_DIRS OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _TORCH_LIB_RC
  )
  if(NOT _TORCH_LIB_RC EQUAL 0)
    message(FATAL_ERROR "Failed to query PyTorch library_paths via ${Python3_EXECUTABLE}")
  endif()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(int(torch.compiled_with_cxx11_abi()))"
    OUTPUT_VARIABLE TORCH_CXX11_ABI OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _TORCH_ABI_RC
  )
  if(NOT _TORCH_ABI_RC EQUAL 0)
    message(FATAL_ERROR "Failed to query PyTorch CXX11 ABI via ${Python3_EXECUTABLE}")
  endif()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
    OUTPUT_VARIABLE PY_EXT_SUFFIX OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _PY_EXT_RC
  )
  if(NOT _PY_EXT_RC EQUAL 0)
    message(FATAL_ERROR "Failed to query Python EXT_SUFFIX via ${Python3_EXECUTABLE}")
  endif()

  set(HYPERGEMM_EXT_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/python/hypergemm" CACHE PATH "Output directory for _C extension")
  add_library(hypergemm_C MODULE csrc/bindings/torch_ops.cpp)
  set_target_properties(hypergemm_C PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    OUTPUT_NAME "_C"
    PREFIX ""
    SUFFIX "${PY_EXT_SUFFIX}"
    LIBRARY_OUTPUT_DIRECTORY "${HYPERGEMM_EXT_OUTPUT_DIR}"
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "\$ORIGIN/../torch/lib"
  )
  target_include_directories(hypergemm_C PRIVATE ${TORCH_INC_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/csrc/include)
  target_compile_definitions(hypergemm PUBLIC _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI})
  target_compile_definitions(hypergemm_C PRIVATE TORCH_EXTENSION_NAME=_C)
  target_compile_options(hypergemm_C PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
  target_link_directories(hypergemm_C PRIVATE ${TORCH_LIB_DIRS})
  target_link_libraries(hypergemm_C PRIVATE hypergemm torch torch_cpu torch_cuda torch_python c10 c10_cuda)
  # Rely on `import torch` loading libtorch before `_C` rather than baking a host-specific BUILD_RPATH.
endif()
