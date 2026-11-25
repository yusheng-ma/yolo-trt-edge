"""Shared paths, preprocessing and postprocessing.

Every model variant (PyTorch, ONNX, TensorRT FP32/FP16/INT8) goes through the
same letterbox + decode + NMS here, so accuracy differences come only from the
model / engine itself.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("EDGE_YOLO_DATA", REPO / "data"))
ENGINES = Path(os.environ.get("EDGE_YOLO_ENGINES", REPO / "engines"))

COCO_IMAGES = DATA / "coco/val2017"
COCO_ANN = DATA / "coco/annotations/instances_val2017.json"
WEIGHTS = DATA / "weights/yolo11n.pt"
MODELS = DATA / "models"  # ONNX files


def git_commit() -> str:
    """Short SHA of HEAD, with '-dirty' if tracked files have uncommitted changes."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=REPO).returncode != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def letterbox(img_bgr: np.ndarray, size: int = 640, pad_value: int = 114):
    """Resize keeping aspect ratio and pad to size x size (same rule as Ultralytics LetterBox).

    Returns (CHW float32 RGB in [0,1], gain, (pad_x, pad_y)).
    """
    h, w = img_bgr.shape[:2]
    r = min(size / h, size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    if (new_w, new_h) != (w, h):
        img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img_bgr, top, bottom, left, right, cv2.BORDER_CONSTANT,
                             value=(pad_value, pad_value, pad_value))
    chw = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
    return chw, r, (left, top)


def postprocess(pred, gain: float, pad: tuple[int, int], orig_hw: tuple[int, int],
                conf: float = 0.001, iou: float = 0.7, max_det: int = 300, max_nms: int = 30000):
    """Decode one image's raw YOLO output and run class-aware NMS.

    pred: torch tensor (84, N): rows 0-3 = box cx, cy, w, h in letterboxed pixels,
          rows 4-83 = class scores (already sigmoid). Multi-label: every
          (box, class) pair above `conf` is a candidate, like Ultralytics val.
    Returns (boxes_xyxy in original-image pixels [K,4], scores [K], class_idx [K]).
    """
    import torch
    import torchvision

    pred = pred.float()
    boxes_cxcywh, scores = pred[:4].T, pred[4:].T  # (N,4), (N,80)
    i, j = (scores > conf).nonzero(as_tuple=True)
    s = scores[i, j]
    if s.numel() > max_nms:
        top = s.topk(max_nms).indices
        i, j, s = i[top], j[top], s[top]
    b = boxes_cxcywh[i]
    xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], dim=1)
    keep = torchvision.ops.batched_nms(xyxy, s, j, iou)[:max_det]
    xyxy, s, j = xyxy[keep], s[keep], j[keep]
    # Undo letterbox.
    xyxy[:, [0, 2]] -= pad[0]
    xyxy[:, [1, 3]] -= pad[1]
    xyxy /= gain
    h, w = orig_hw
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0, h)
    return xyxy, s, j
