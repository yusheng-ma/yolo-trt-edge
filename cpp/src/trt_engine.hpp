// Minimal TensorRT 10 runtime wrapper: one engine, one execution context, static I/O shapes.
#pragma once

#include <NvInferRuntime.h>
#include <cuda_runtime.h>  // C++ API: typed cudaMalloc(T**) overloads

#include <memory>
#include <string>
#include <vector>

namespace edge {

#define CUDA_CHECK(x)                                                                       \
    do {                                                                                    \
        cudaError_t e_ = (x);                                                               \
        if (e_ != cudaSuccess) edge::fail(std::string(#x) + ": " + cudaGetErrorString(e_)); \
    } while (0)

[[noreturn]] void fail(const std::string& msg);

struct Tensor {
    std::string name;
    nvinfer1::Dims dims;
    nvinfer1::DataType dtype;
    bool is_input;
    size_t count;  // number of elements
    size_t bytes;
    void* device = nullptr;
};

class TrtEngine {
   public:
    explicit TrtEngine(const std::string& engine_path);
    ~TrtEngine();
    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    const Tensor& input() const { return tensors_[in_]; }
    const Tensor& output() const { return tensors_[out_]; }
    // Enqueue inference on `stream` (input already in input().device). Asynchronous.
    void enqueue(cudaStream_t stream);

   private:
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    std::vector<Tensor> tensors_;
    int in_ = -1, out_ = -1;
};

size_t dtype_size(nvinfer1::DataType t);

}  // namespace edge
