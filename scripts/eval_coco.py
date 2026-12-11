#!/usr/bin/env python3
"""COCO val2017 mAP for one model variant, scored with pycocotools.

Same preprocessing / postprocessing (scripts/common.py) for every backend.
Appends one row to results/coco_eval.csv; detections JSON goes to $EDGE_YOLO_DATA/eval/.

Examples:
    CUDA_VISIBLE_DEVICES=0 python scripts/eval_coco.py --backend pytorch
    python scripts/eval_coco.py --backend onnx --model data/models/yolo11n_640.onnx
    CUDA_VISIBLE_DEVICES=0 python scripts/eval_coco.py --backend trt --model engines/yolo11n_640_fp16_rtx4090.engine --precision fp16
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import io
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import common as C

CSV_FIELDS = ["date", "commit", "variant", "backend", "precision", "imgsz", "n_images",
              "conf", "iou", "max_det", "mAP50_95", "mAP50", "device", "versions", "note"]


class CocoVal(torch.utils.data.Dataset):
    def __init__(self, img_infos, imgsz):
        self.infos, self.imgsz = img_infos, imgsz

    def __len__(self):
        return len(self.infos)

    def __getitem__(self, k):
        info = self.infos[k]
        img = cv2.imread(str(C.COCO_IMAGES / info["file_name"]))
        chw, gain, pad = C.letterbox(img, self.imgsz)
        return torch.from_numpy(chw), info["id"], gain, pad, img.shape[:2]


def make_pytorch_backend(args):
    from ultralytics import YOLO

    # True FP32: no TF32 in conv / matmul.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda:0")
    model = YOLO(str(args.model or C.WEIGHTS)).model.fuse().eval().to(dev)

    @torch.inference_mode()
    def run(x: torch.Tensor) -> torch.Tensor:
        out = model(x.to(dev, non_blocking=True))
        return (out[0] if isinstance(out, (list, tuple)) else out)[0]  # (84, N)

    name = torch.cuda.get_device_name(0)
    return run, f"cuda:{name}", f"torch {torch.__version__}"


def make_onnx_backend(args):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(args.model), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def run(x: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(sess.run(None, {in_name: x.numpy()})[0][0])  # (84, N)

    return run, "cpu", f"onnxruntime {ort.__version__}"


def make_trt_backend(args):
    import tensorrt as trt

    runner = C.TrtRunner(args.model)

    def run(x: torch.Tensor) -> torch.Tensor:
        return runner(x)[0]  # (84, N), float32 on GPU

    return run, f"cuda:{torch.cuda.get_device_name(0)}", f"tensorrt {trt.__version__}"


BACKENDS = {"pytorch": make_pytorch_backend, "onnx": make_onnx_backend, "trt": make_trt_backend}


def read_dets_csv(path: Path, img_ids: set[int], cat_ids: list[int]) -> list[dict]:
    """Detections from cpp edge_infer: image_id,cls,score,x,y,w,h (cls = YOLO index)."""
    with path.open() as f:
        return [{"image_id": int(r["image_id"]), "category_id": cat_ids[int(r["cls"])],
                 "bbox": [float(r[k]) for k in ("x", "y", "w", "h")], "score": float(r["score"])}
                for r in csv.DictReader(f) if int(r["image_id"]) in img_ids]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=[*BACKENDS, "dets-csv"], required=True,
                    help="dets-csv: score a detections CSV from cpp edge_infer (--model = the CSV)")
    ap.add_argument("--model", type=Path, help="weights (.pt), .onnx, TensorRT .engine or detections CSV; "
                    "default: yolo11n.pt")
    ap.add_argument("--device-name", default="", help="dets-csv only: GPU the detections were produced on")
    ap.add_argument("--variant", help="row name in the CSV (default: derived from backend)")
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4, help="dataloader workers (keep small)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for onnxruntime / torch")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N images (by image id); written only if --csv is given explicitly, "
                         "never to the main results/coco_eval.csv")
    ap.add_argument("--csv", type=Path, help="default: results/coco_eval.csv (full 5000-image runs only)")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    if args.backend in ("pytorch", "trt") and "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES explicitly (shared server policy).")
    if args.backend in ("onnx", "trt") and args.model is None:
        raise SystemExit(f"--model is required for the {args.backend} backend")

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(C.COCO_ANN))
    cat_ids = sorted(gt.getCatIds())  # 80 ids; index order == YOLO class index
    assert len(cat_ids) == 80
    infos = gt.loadImgs(sorted(gt.getImgIds()))
    if args.limit:
        infos = infos[: args.limit]

    if args.backend == "dets-csv":
        dets, t0 = read_dets_csv(args.model, {i["id"] for i in infos}, cat_ids), time.time()
        device, versions = f"cuda:{args.device_name}", "C++ runtime (cpp/tools/edge_infer)"
        prog = C.Progress(f"eval_coco {args.variant or 'dets-csv'}", total=len(infos))
    else:
        run, device, versions = BACKENDS[args.backend](args)
        loader = torch.utils.data.DataLoader(CocoVal(infos, args.imgsz), batch_size=None, shuffle=False,
                                             num_workers=args.workers, pin_memory=args.backend != "onnx")

        dets, t0 = [], time.time()
        prog = C.Progress(f"eval_coco {args.variant or args.backend}", total=len(infos))
        for k, (x, img_id, gain, pad, hw) in enumerate(loader):
            raw = run(x.unsqueeze(0))
            boxes, scores, cls = C.postprocess(raw, gain, pad, hw, args.conf, args.iou, args.max_det)
            boxes, scores, cls = boxes.cpu().numpy(), scores.cpu().numpy(), cls.cpu().numpy()
            for b, s, c in zip(boxes, scores, cls):
                dets.append({"image_id": int(img_id), "category_id": cat_ids[int(c)],
                             "bbox": [round(float(v), 3) for v in (b[0], b[1], b[2] - b[0], b[3] - b[1])],
                             "score": round(float(s), 5)})
            prog.update(k + 1)
            if (k + 1) % 1000 == 0:
                print(f"  {k + 1}/{len(infos)} images, {time.time() - t0:.0f}s", flush=True)

    prog.phase("pycocotools scoring")
    variant = args.variant or (f"trt_{args.model.stem}" if args.backend == "trt" else
                               f"cpp_{args.model.stem}" if args.backend == "dets-csv" else
                               f"{args.backend}_{args.precision}")
    out_dir = C.DATA / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    det_path = out_dir / f"{variant}_dets.json"
    det_path.write_text(json.dumps(dets))

    dt_coco = gt.loadRes(str(det_path))
    ev = COCOeval(gt, dt_coco, "bbox")
    ev.params.imgIds = [i["id"] for i in infos]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    map5095, map50 = float(ev.stats[0]), float(ev.stats[1])
    prog.close()
    print(f"{variant}: mAP50-95={map5095:.4f} mAP50={map50:.4f} ({len(infos)} images, {time.time() - t0:.0f}s)")

    main_csv = C.REPO / "results/coco_eval.csv"
    if args.limit and (args.csv is None or args.csv.resolve() == main_csv):
        print("--limit set without a separate --csv: not writing")
        return
    args.csv = (args.csv or main_csv).resolve()
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    new = not args.csv.exists()
    with args.csv.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"date": dt.date.today().isoformat(), "commit": C.git_commit(), "variant": variant,
                    "backend": args.backend, "precision": args.precision, "imgsz": args.imgsz,
                    "n_images": len(infos), "conf": args.conf, "iou": args.iou, "max_det": args.max_det,
                    "mAP50_95": f"{map5095:.4f}", "mAP50": f"{map50:.4f}", "device": device,
                    "versions": versions, "note": args.note})
    print(f"appended to {args.csv.relative_to(C.REPO)}")


if __name__ == "__main__":
    main()
