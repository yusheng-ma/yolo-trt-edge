// edge_infer: run a TensorRT YOLO11 engine over a list of images, write detections as CSV.
//
//   edge_infer --engine <file.engine> --list <images.txt> --out <dets.csv> [--conf 0.001 --iou 0.7 --max-det 300]
//              [--preprocess cpu|gpu]  (default gpu: fused CUDA kernel; cpu: reference letterbox)
//              [--post cpu|gpu]        (default cpu: download the full head output and scan it;
//                                       gpu: threshold on the GPU, download only the candidates; NMS on the CPU)
//              [--dump-inputs N]   (debug: raw float32 CHW of the first N inputs, <out>.input_<id>.f32)
//
// images.txt: one "<image_id> <path>" per line. Output CSV: image_id,cls,score,x,y,w,h
// (cls = YOLO class index 0..79, box in original-image pixels, COCO xywh). Scored by
// scripts/eval_coco.py --backend dets-csv so every variant uses the same pycocotools script.
#include <cuda_fp16.h>

#include <cstdio>
#include <memory>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "image.hpp"
#include "postprocess.hpp"
#include "gpu_filter.cuh"
#include "preprocess.cuh"
#include "trt_engine.hpp"

using namespace edge;

int main(int argc, char** argv) {
    std::string engine_path, list_path, out_path;
    PostprocessParams pp;
    int dump_inputs = 0;  // debug: write the first N preprocessed inputs as raw float32 CHW next to --out
    std::string pre = "gpu", post = "cpu";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) fail("missing value for " + a);
            return argv[++i];
        };
        if (a == "--engine") engine_path = next();
        else if (a == "--list") list_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--conf") pp.conf = std::stof(next());
        else if (a == "--iou") pp.iou = std::stof(next());
        else if (a == "--max-det") pp.max_det = std::stoi(next());
        else if (a == "--dump-inputs") dump_inputs = std::stoi(next());
        else if (a == "--preprocess") pre = next();
        else if (a == "--post") post = next();
        else fail("unknown argument " + a);
    }
    if (engine_path.empty() || list_path.empty() || out_path.empty())
        fail("usage: edge_infer --engine E --list L --out O [--conf --iou --max-det]");

    TrtEngine eng(engine_path);
    const Tensor& in = eng.input();
    const Tensor& out = eng.output();
    if (in.dtype != nvinfer1::DataType::kFLOAT || in.dims.nbDims != 4 || in.dims.d[1] != 3)
        fail("expected float input Bx3xSxS");
    const int batch = static_cast<int>(in.dims.d[0]);  // batch-B engines: B images per inference
    if (batch > 1 && dump_inputs > 0) fail("--dump-inputs needs a batch-1 engine");
    const int size = static_cast<int>(in.dims.d[2]);
    const size_t in_slot = 3 * static_cast<size_t>(size) * size;  // floats per image
    const size_t out_slot = out.count / batch;                     // head-output values per image
    const int nc = static_cast<int>(out.dims.d[1]) - 4, na = static_cast<int>(out.dims.d[2]);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    float* h_in;
    void* h_out;
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_in), in.bytes));
    CUDA_CHECK(cudaMallocHost(&h_out, out.bytes));
    std::vector<float> pred(out.count);
    if (pre != "cpu" && pre != "gpu") fail("--preprocess must be cpu or gpu");
    if (post != "cpu" && post != "gpu") fail("--post must be cpu or gpu");
    if (post == "gpu" && out.dtype != nvinfer1::DataType::kFLOAT) fail("--post gpu needs a float32 head output");
    std::unique_ptr<GpuFilter> filter;
    if (post == "gpu") filter = std::make_unique<GpuFilter>(nc, na, nc * na);  // room for every score: exact
    uint8_t* d_src = nullptr;  // raw RGB image on the device (gpu preprocessing), grown as needed
    size_t d_src_bytes = 0;

    std::ifstream lf(list_path);
    if (!lf) fail("cannot open " + list_path);
    std::FILE* of = std::fopen(out_path.c_str(), "w");
    if (!of) fail("cannot write " + out_path);
    std::fprintf(of, "image_id,cls,score,x,y,w,h\n");

    struct Item {
        long id;
        int w, h;
        Letterbox g;
    };
    std::string line;
    long n = 0;
    bool more = true;
    while (more) {
        // Fill up to `batch` slots; a short last batch leaves the remaining slots unused.
        std::vector<Item> items;
        while (static_cast<int>(items.size()) < batch) {
            if (!std::getline(lf, line)) {
                more = false;
                break;
            }
            std::istringstream ss(line);
            long id;
            std::string path;
            if (!(ss >> id >> path)) continue;
            Image img = load_rgb(path);
            const int k = static_cast<int>(items.size());
            Letterbox g = letterbox_geometry(img.w, img.h, size);
            if (pre == "cpu") {
                letterbox_cpu(img, size, g, h_in + k * in_slot);
            } else {
                if (img.rgb.size() > d_src_bytes) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));  // the previous slot's kernel may still read d_src
                    cudaFree(d_src);
                    d_src_bytes = img.rgb.size();
                    CUDA_CHECK(cudaMalloc(&d_src, d_src_bytes));
                }
                // Same stream: this upload waits for the previous slot's letterbox kernel.
                CUDA_CHECK(cudaMemcpyAsync(d_src, img.rgb.data(), img.rgb.size(), cudaMemcpyHostToDevice, stream));
                letterbox_gpu(d_src, img.w, img.h, g, size, static_cast<float*>(in.device) + k * in_slot, stream);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(stream));  // img (pageable source) goes out of scope
            }
            items.push_back({id, img.w, img.h, g});
        }
        if (items.empty()) break;
        if (pre == "cpu")
            CUDA_CHECK(cudaMemcpyAsync(in.device, h_in, in.bytes, cudaMemcpyHostToDevice, stream));
        if (n < dump_inputs) {
            if (pre == "gpu") {
                CUDA_CHECK(cudaMemcpyAsync(h_in, in.device, in.bytes, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            std::FILE* df = std::fopen((out_path + ".input_" + std::to_string(items[0].id) + ".f32").c_str(), "wb");
            if (!df) fail("cannot write input dump");
            std::fwrite(h_in, 1, in.bytes, df);
            std::fclose(df);
        }
        eng.enqueue(stream);
        if (post == "cpu") {
            CUDA_CHECK(cudaMemcpyAsync(h_out, out.device, out.bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (out.dtype == nvinfer1::DataType::kHALF) {
                const __half* hp = static_cast<const __half*>(h_out);
                for (size_t k = 0; k < out.count; ++k) pred[k] = __half2float(hp[k]);
            } else if (out.dtype == nvinfer1::DataType::kFLOAT) {
                std::memcpy(pred.data(), h_out, out.bytes);
            } else {
                fail("unsupported output type");
            }
        }
        for (size_t k = 0; k < items.size(); ++k) {
            const Item& it = items[k];
            std::vector<Detection> dets;
            if (post == "gpu") {
                filter->enqueue(static_cast<const float*>(out.device) + k * out_slot, pp.conf, 0, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<Candidate> cands = filter->collect(0, stream);
                dets = nms_candidates(cands, it.g, it.w, it.h, pp);
            } else {
                dets = postprocess(pred.data() + k * out_slot, nc, na, it.g, it.w, it.h, pp);
            }
            for (const Detection& d : dets)
                std::fprintf(of, "%ld,%d,%.5f,%.3f,%.3f,%.3f,%.3f\n", it.id, d.cls, d.score, d.x1, d.y1,
                             d.x2 - d.x1, d.y2 - d.y1);
            if (++n % 1000 == 0) std::fprintf(stderr, "  %ld images\n", n);
        }
    }
    std::fclose(of);
    std::fprintf(stderr, "wrote %s (%ld images)\n", out_path.c_str(), n);
    cudaFree(d_src);
    cudaFreeHost(h_in);
    cudaFreeHost(h_out);
    cudaStreamDestroy(stream);
    return 0;
}
