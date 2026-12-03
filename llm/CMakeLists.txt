cmake_minimum_required(VERSION 3.20)
project(NeuroMindsLLM LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(Threads REQUIRED)
set(NM_LLAMA_SOURCE "" CACHE PATH "Patched pinned llama.cpp source")
set(NM_LLVM_BIN "" CACHE PATH "Directory with matching MLIR/LLVM tools")
if(NOT EXISTS "${NM_LLAMA_SOURCE}/src/llama-graph.cpp")
  message(FATAL_ERROR "Prepare the pinned llama.cpp checkout with tools/llm_assets.py")
endif()
if(NM_LLVM_BIN)
  set(NM_LLVM_SEARCH HINTS "${NM_LLVM_BIN}" NO_DEFAULT_PATH)
endif()
foreach(tool NM_MLIR_OPT NM_MLIR_TRANSLATE NM_LLC)
  unset(${tool} CACHE)
endforeach()
find_program(NM_MLIR_OPT NAMES mlir-opt mlir-opt-22 mlir-opt-21 mlir-opt-20 ${NM_LLVM_SEARCH} REQUIRED)
find_program(NM_MLIR_TRANSLATE NAMES mlir-translate mlir-translate-22 mlir-translate-21 mlir-translate-20 ${NM_LLVM_SEARCH} REQUIRED)
find_program(NM_LLC NAMES llc llc-22 llc-21 llc-20 ${NM_LLVM_SEARCH} REQUIRED)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_WEBUI OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_AVX2 ON CACHE BOOL "" FORCE)
set(GGML_FMA ON CACHE BOOL "" FORCE)
set(GGML_F16C ON CACHE BOOL "" FORCE)
set(GGML_AVX512 OFF CACHE BOOL "" FORCE)
set(GGML_BMI2 ON CACHE BOOL "" FORCE)
add_subdirectory("${NM_LLAMA_SOURCE}" upstream EXCLUDE_FROM_ALL)

set(NM_KERNEL_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/kernels.o")
add_custom_command(OUTPUT "${NM_KERNEL_OBJECT}"
  COMMAND "${NM_MLIR_OPT}" "${CMAKE_CURRENT_SOURCE_DIR}/kernels.mlir"
    --convert-vector-to-llvm --convert-scf-to-cf --expand-strided-metadata
    --finalize-memref-to-llvm --convert-arith-to-llvm --convert-index-to-llvm
    --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts
    -o "${CMAKE_CURRENT_BINARY_DIR}/kernels.llvm.mlir"
  COMMAND "${NM_MLIR_TRANSLATE}" --mlir-to-llvmir "${CMAKE_CURRENT_BINARY_DIR}/kernels.llvm.mlir"
    -o "${CMAKE_CURRENT_BINARY_DIR}/kernels.ll"
  COMMAND "${NM_LLC}" -O=3 -mattr=+avx2,+fma -filetype=obj -relocation-model=pic
    "${CMAKE_CURRENT_BINARY_DIR}/kernels.ll" -o "${NM_KERNEL_OBJECT}"
  DEPENDS kernels.mlir VERBATIM)
set_source_files_properties("${NM_KERNEL_OBJECT}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(nm_llm_runtime STATIC inspector.cpp "${NM_KERNEL_OBJECT}")
target_include_directories(nm_llm_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${NM_LLAMA_SOURCE}/ggml/src")
target_link_libraries(nm_llm_runtime PUBLIC ggml ggml-cpu Threads::Threads)
target_compile_options(nm_llm_runtime PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(llama PRIVATE nm_llm_runtime)
add_executable(nm-llm runner.cpp)
target_link_libraries(nm-llm PRIVATE llama nm_llm_runtime)
set_target_properties(nm-llm PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")
