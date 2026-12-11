// edge_infer: run a TensorRT YOLO11 engine over a list of images, write detections as CSV.
//
//   edge_infer --engine <file.engine> --list <images.txt> --out <dets.csv> [--conf 0.001 --iou 0.7 --max-det 300]
//              [--dump-inputs N]   (debug: raw float32 CHW of the first N inputs, <out>.input_<id>.f32)
//
// images.txt: one "<image_id> <path>" per line. Output CSV: image_id,cls,score,x,y,w,h
// (cls = YOLO class index 0..79, box in original-image pixels, COCO xywh). Scored by
// scripts/eval_coco.py --backend dets-csv so every variant uses the same pycocotools script.
#include <cuda_fp16.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "image.hpp"
#include "postprocess.hpp"
#include "trt_engine.hpp"

using namespace edge;

int main(int argc, char** argv) {
    std::string engine_path, list_path, out_path;
    PostprocessParams pp;
    int dump_inputs = 0;  // debug: write the first N preprocessed inputs as raw float32 CHW next to --out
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
        else fail("unknown argument " + a);
    }
    if (engine_path.empty() || list_path.empty() || out_path.empty())
        fail("usage: edge_infer --engine E --list L --out O [--conf --iou --max-det]");

    TrtEngine eng(engine_path);
    const Tensor& in = eng.input();
    const Tensor& out = eng.output();
    if (in.dtype != nvinfer1::DataType::kFLOAT || in.dims.nbDims != 4 || in.dims.d[0] != 1 || in.dims.d[1] != 3)
        fail("expected float input 1x3xSxS");
    const int size = static_cast<int>(in.dims.d[2]);
    const int nc = static_cast<int>(out.dims.d[1]) - 4, na = static_cast<int>(out.dims.d[2]);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    float* h_in;
    void* h_out;
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_in), in.bytes));
    CUDA_CHECK(cudaMallocHost(&h_out, out.bytes));
    std::vector<float> pred(out.count);

    std::ifstream lf(list_path);
    if (!lf) fail("cannot open " + list_path);
    std::FILE* of = std::fopen(out_path.c_str(), "w");
    if (!of) fail("cannot write " + out_path);
    std::fprintf(of, "image_id,cls,score,x,y,w,h\n");

    std::string line;
    long n = 0;
    while (std::getline(lf, line)) {
        std::istringstream ss(line);
        long id;
        std::string path;
        if (!(ss >> id >> path)) continue;
        Image img = load_rgb(path);
        Letterbox g = letterbox_geometry(img.w, img.h, size);
        letterbox_cpu(img, size, g, h_in);
        if (n < dump_inputs) {
            std::FILE* df = std::fopen((out_path + ".input_" + std::to_string(id) + ".f32").c_str(), "wb");
            if (!df) fail("cannot write input dump");
            std::fwrite(h_in, 1, in.bytes, df);
            std::fclose(df);
        }
        CUDA_CHECK(cudaMemcpyAsync(in.device, h_in, in.bytes, cudaMemcpyHostToDevice, stream));
        eng.enqueue(stream);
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
        for (const Detection& d : postprocess(pred.data(), nc, na, g, img.w, img.h, pp))
            std::fprintf(of, "%ld,%d,%.5f,%.3f,%.3f,%.3f,%.3f\n", id, d.cls, d.score, d.x1, d.y1, d.x2 - d.x1,
                         d.y2 - d.y1);
        if (++n % 1000 == 0) std::fprintf(stderr, "  %ld images\n", n);
    }
    std::fclose(of);
    std::fprintf(stderr, "wrote %s (%ld images)\n", out_path.c_str(), n);
    cudaFreeHost(h_in);
    cudaFreeHost(h_out);
    cudaStreamDestroy(stream);
    return 0;
}
