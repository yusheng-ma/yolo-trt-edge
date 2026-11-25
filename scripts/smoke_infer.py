#!/usr/bin/env python3
"""Smoke test: run YOLO11n on one COCO image on the GPU and save the image with boxes.

Not a benchmark. Only checks that torch + CUDA + ultralytics work end to end.

Example:
    CUDA_VISIBLE_DEVICES=0 python scripts/smoke_infer.py \
        --image data/coco/val2017/000000000139.jpg --out results/smoke_yolo11n.jpg
"""
import argparse
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("EDGE_YOLO_DATA", REPO / "data"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", type=Path, default=DATA / "coco/val2017/000000000139.jpg")
    ap.add_argument("--weights", type=Path, default=DATA / "weights/yolo11n.pt",
                    help="downloaded here by ultralytics if missing")
    ap.add_argument("--out", type=Path, default=REPO / "results/smoke_yolo11n.jpg")
    ap.add_argument("--device", default="0", help="CUDA device index inside CUDA_VISIBLE_DEVICES")
    args = ap.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES explicitly (shared server policy).")

    import torch
    from ultralytics import YOLO

    assert torch.cuda.is_available(), "CUDA not available"
    print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), GPU: {torch.cuda.get_device_name(0)}")

    args.weights.parent.mkdir(parents=True, exist_ok=True)
    if not args.weights.exists():
        # ultralytics downloads into the CWD; download there then move.
        cwd = os.getcwd()
        os.chdir(args.weights.parent)
        YOLO(args.weights.name)
        os.chdir(cwd)

    model = YOLO(str(args.weights))
    res = model.predict(str(args.image), device=args.device, imgsz=640, verbose=False)[0]

    names = res.names
    for box in res.boxes:
        cls = int(box.cls)
        print(f"  {names[cls]:<14s} conf={float(box.conf):.2f} xyxy={[round(v) for v in box.xyxy[0].tolist()]}")
    print(f"{len(res.boxes)} detections")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.save(filename=str(args.out))
    print(f"saved {args.out.relative_to(REPO) if args.out.is_relative_to(REPO) else args.out}")


if __name__ == "__main__":
    main()
