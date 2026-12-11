# C++ / CUDA runtime for YOLO11n TensorRT engines.
#
# Build (edge-yolo env active, headers fetched once with ./fetch_deps.sh):
#   cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build
cmake_minimum_required(VERSION 3.24)
project(edge_yolo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
# RTX 4090 (Ada, sm_89) is the main GPU; RTX 3090 (Ampere, sm_86) is the second data point.
set(CMAKE_CUDA_ARCHITECTURES 86 89)

find_package(CUDAToolkit REQUIRED)

# TensorRT: headers from cpp/third_party (fetch_deps.sh), libraries from the pip wheel in the env.
set(TP ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
if(NOT EXISTS ${TP}/tensorrt/include/NvInfer.h)
  message(FATAL_ERROR "TensorRT headers missing: run cpp/fetch_deps.sh")
endif()
if(NOT DEFINED TENSORRT_LIB_DIR)
  execute_process(COMMAND python -c "import os, tensorrt_libs; print(os.path.dirname(tensorrt_libs.__file__))"
                  OUTPUT_VARIABLE TENSORRT_LIB_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
endif()
find_library(NVINFER NAMES nvinfer libnvinfer.so.10 PATHS ${TENSORRT_LIB_DIR} NO_DEFAULT_PATH REQUIRED)
message(STATUS "TensorRT libs: ${TENSORRT_LIB_DIR}")

add_library(edge_runtime STATIC src/trt_engine.cpp src/image.cpp src/postprocess.cpp src/preprocess.cu src/gpu_filter.cu)
target_include_directories(edge_runtime PUBLIC src)
target_include_directories(edge_runtime SYSTEM PUBLIC ${TP}/tensorrt/include)  # silence deprecation warnings in TRT headers
target_include_directories(edge_runtime PRIVATE ${TP}/stb)
target_link_libraries(edge_runtime PUBLIC ${NVINFER} CUDA::cudart)

add_executable(edge_infer tools/edge_infer.cpp)
target_link_libraries(edge_infer PRIVATE edge_runtime)
add_executable(bench_preprocess tools/bench_preprocess.cpp)
target_link_libraries(bench_preprocess PRIVATE edge_runtime)
add_executable(bench_infer tools/bench_infer.cpp)
target_link_libraries(bench_infer PRIVATE edge_runtime)
add_executable(bench_e2e tools/bench_e2e.cpp)
target_link_libraries(bench_e2e PRIVATE edge_runtime)
add_executable(bench_pipeline tools/bench_pipeline.cpp)
target_link_libraries(bench_pipeline PRIVATE edge_runtime)
set_target_properties(edge_infer bench_preprocess bench_infer bench_e2e bench_pipeline PROPERTIES BUILD_RPATH ${TENSORRT_LIB_DIR})
