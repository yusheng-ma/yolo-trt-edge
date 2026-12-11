#!/usr/bin/env python3
"""Export YOLO11n to a static-shape ONNX model (batch B, default 1, 3 x imgsz x imgsz).

Output tensor: (1, 84, N) = box cx,cy,w,h + 80 class scores, decoded inside the
graph; NMS is NOT in the graph (done by scripts/common.py or later on the GPU).

Example:
    python scripts/export_onnx.py            # -> $EDGE_YOLO_DATA/models/yolo11n_640.onnx
"""
import argparse
import shutil
from pathlib import Path

import common as C


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, default=C.WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=1, help="static batch size (batch sweep)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--out", type=Path, help="default: $EDGE_YOLO_DATA/models/yolo11n_<imgsz>.onnx")
    args = ap.parse_args()

    from ultralytics import YOLO
    import onnx

    out = args.out or C.MODELS / (f"yolo11n_{args.imgsz}" + (f"_b{args.batch}" if args.batch > 1 else "") + ".onnx")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Export on CPU: the graph does not depend on the device.
    produced = YOLO(str(args.weights)).export(format="onnx", imgsz=args.imgsz, opset=args.opset,
                                              dynamic=False, simplify=True, batch=args.batch, device="cpu")
    shutil.move(produced, out)

    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    shape = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]
    print(f"saved {out}")
    print(f"  inputs : {[(i.name, shape(i)) for i in m.graph.input]}")
    print(f"  outputs: {[(o.name, shape(o)) for o in m.graph.output]}")
    print(f"  opset {m.opset_import[0].version}, {len(m.graph.node)} nodes")


if __name__ == "__main__":
    main()
