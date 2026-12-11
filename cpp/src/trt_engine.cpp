#include "trt_engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace edge {

void fail(const std::string& msg) {
    std::fprintf(stderr, "error: %s\n", msg.c_str());
    std::exit(1);
}

namespace {
class Logger : public nvinfer1::ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::fprintf(stderr, "[TRT] %s\n", msg);
    }
};
Logger g_logger;
}  // namespace

size_t dtype_size(nvinfer1::DataType t) {
    switch (t) {
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kHALF: return 2;
        case nvinfer1::DataType::kINT8: return 1;
        case nvinfer1::DataType::kINT32: return 4;
        case nvinfer1::DataType::kUINT8: return 1;
        default: fail("unsupported tensor data type");
    }
}

TrtEngine::TrtEngine(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("cannot open engine " + path);
    std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    runtime_.reset(nvinfer1::createInferRuntime(g_logger));
    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine_) fail("deserialize failed (engine built for another GPU / TensorRT version?)");
    context_.reset(engine_->createExecutionContext());
    if (!context_) fail("createExecutionContext failed");

    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
        Tensor t;
        t.name = engine_->getIOTensorName(i);
        t.dims = engine_->getTensorShape(t.name.c_str());
        t.dtype = engine_->getTensorDataType(t.name.c_str());
        t.is_input = engine_->getTensorIOMode(t.name.c_str()) == nvinfer1::TensorIOMode::kINPUT;
        t.count = 1;
        for (int d = 0; d < t.dims.nbDims; ++d) {
            if (t.dims.d[d] < 0) fail("dynamic shapes are not supported: " + t.name);
            t.count *= static_cast<size_t>(t.dims.d[d]);
        }
        t.bytes = t.count * dtype_size(t.dtype);
        CUDA_CHECK(cudaMalloc(&t.device, t.bytes));
        if (!context_->setTensorAddress(t.name.c_str(), t.device)) fail("setTensorAddress " + t.name);
        (t.is_input ? in_ : out_) = static_cast<int>(tensors_.size());
        tensors_.push_back(t);
    }
    if (in_ < 0 || out_ < 0 || tensors_.size() != 2) fail("expected exactly one input and one output");
}

TrtEngine::~TrtEngine() {
    for (auto& t : tensors_) cudaFree(t.device);
}

void TrtEngine::enqueue(cudaStream_t stream) {
    if (!context_->enqueueV3(stream)) fail("enqueueV3 failed");
}

}  // namespace edge
