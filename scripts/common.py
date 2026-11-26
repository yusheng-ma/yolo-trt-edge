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
        # results/ is excluded: scripts append to it while running, which is not a code change.
        # Tracked changes or untracked files in code dirs (results/ excluded: scripts append to it).
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", ".", ":!results"],
                                              cwd=REPO, text=True).strip())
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


def calib_image_list(n: int, seed: int = 0) -> list[Path]:
    """Deterministic random sample of n COCO *train2017* images for INT8 calibration
    (never val2017, which is the test set)."""
    import random

    files = sorted((DATA / "coco/train2017").glob("*.jpg"))
    return sorted(random.Random(seed).sample(files, n))


def gpu_tag(name: str) -> str:
    """'NVIDIA GeForce RTX 4090' -> 'rtx4090' (engines are GPU-specific)."""
    return name.lower().replace("nvidia", "").replace("geforce", "").replace(" ", "")


class TrtRunner:
    """Minimal TensorRT 10 engine runner: one input, one output, static shapes, torch CUDA buffers."""

    def __init__(self, engine_path: Path):
        import tensorrt as trt
        import torch

        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        assert self.engine is not None, f"failed to load {engine_path}"
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()  # non-default stream (TensorRT warns on the legacy default stream)
        to_torch = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int8: torch.int8}
        self.buffers = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            buf = torch.empty(shape, dtype=to_torch[self.engine.get_tensor_dtype(name)], device="cuda")
            self.buffers[name] = buf
            self.context.set_tensor_address(name, buf.data_ptr())
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_name = name

    @property
    def input(self):
        return self.buffers[self.input_name]

    @property
    def output(self):
        return self.buffers[self.output_name]

    def execute(self, stream) -> None:
        """Enqueue inference on `stream` (torch.cuda.Stream); input buffer must already be filled."""
        self.context.execute_async_v3(stream.cuda_stream)

    def __call__(self, x):
        import torch

        with torch.cuda.stream(self.stream):
            self.input.copy_(x, non_blocking=True)
            self.execute(self.stream)
        self.stream.synchronize()
        return self.output


class Progress:
    """Tiny progress reporter read by tools/jobmon.py (bar, it/s, ETA).

    Writes ~/.cache/edge-yolo/progress/<host>_<pid>.json (a few hundred bytes, throttled);
    removed on close().
    """

    DIR = Path.home() / ".cache/edge-yolo/progress"

    def __init__(self, task: str, total: int | None = None, min_interval: float = 2.0):
        import socket
        import time

        self.DIR.mkdir(parents=True, exist_ok=True)
        self.path = self.DIR / f"{socket.gethostname().split('.')[0]}_{os.getpid()}.json"
        self.min_interval, self._last, self._time = min_interval, 0.0, time.time
        self.state = {"pid": os.getpid(), "task": task, "phase": task, "done": 0, "total": total,
                      "phase_start": self._time(), "start": self._time()}
        self._write(force=True)

    def phase(self, name: str, total: int | None = None) -> None:
        self.state.update(phase=name, done=0, total=total, phase_start=self._time())
        self._write(force=True)

    def update(self, done: int) -> None:
        self.state["done"] = done
        self._write()

    def _write(self, force: bool = False) -> None:
        import json

        now = self._time()
        if not force and now - self._last < self.min_interval:
            return
        self._last, self.state["updated"] = now, now
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        tmp.replace(self.path)

    def close(self) -> None:
        self.path.unlink(missing_ok=True)
