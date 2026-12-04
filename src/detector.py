"""YOLOv9 ONNX inference, GPU-first.

onnxruntime is the primary backend and is pointed at the GPU whenever the
machine has one: TensorRT and CUDA are tried before the CPU, and FP16 is used
automatically when the export or the --half flag asks for it. OpenCV's DNN
module is kept only as a last-resort fallback so the project still runs on a
box with no onnxruntime at all.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

FALLBACK_CLASSES = [
    "bicycle", "bike", "boat", "bus", "car", "cng", "easybike", "horsecart",
    "launch", "leguna", "rickshaw", "tractor", "truck", "van", "wheelbarrow",
]

# Preference order when no explicit provider list is given. Each GPU backend
# falls through to the next if it is not installed or the hardware is absent,
# and CPU is always the final catch-all.
GPU_PROVIDERS = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
]


def load_classes(model: Path, explicit: Path | None = None) -> list[str]:
    """Read class names from an explicit file, a sibling .classes.txt, or a data.yaml.

    The 10- and 15-class models order their classes differently, so guessing
    here would mislabel every detection.
    """
    candidates = [
        explicit,
        model.parent / f"{model.stem}.classes.txt",
        model.parent / "classes.txt",
        model.parent / "data.yaml",
    ]
    for cand in candidates:
        if cand is None or not Path(cand).exists():
            continue
        cand = Path(cand)
        text = cand.read_text()

        if cand.suffix in (".yaml", ".yml"):
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("names:") and "[" in line:
                    inner = line.split("[", 1)[1].rsplit("]", 1)[0]
                    names = [x.strip().strip("'\"") for x in inner.split(",") if x.strip()]
                    if names:
                        return names
        else:
            names = [l.strip() for l in text.splitlines() if l.strip()]
            if names:
                return names

    return list(FALLBACK_CLASSES)


# A fixed palette keyed by class id. Computing it once avoids seeding a fresh
# RNG on every drawn box, and keeps a class the same colour across frames.
_COLORS: dict[int, tuple[int, int, int]] = {}


def color_for(index: int) -> tuple[int, int, int]:
    color = _COLORS.get(index)
    if color is None:
        rng = np.random.default_rng(index * 97 + 11)
        color = tuple(int(v) for v in rng.integers(60, 255, 3))
        _COLORS[index] = color
    return color


def letterbox(img, size: int):
    """Resize preserving aspect ratio and pad to square."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, r, left, top


def draw(frame, detections, classes) -> None:
    """Draw boxes and labels onto the frame in place."""
    for x1, y1, x2, y2, cid, score in detections:
        color = color_for(cid)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{classes[cid]} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, max(10, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


class Detector:
    """Runs an exported YOLOv9 ONNX model.

    Prefers onnxruntime on the GPU (TensorRT or CUDA) and falls back, in order,
    to onnxruntime on the CPU and finally to OpenCV's DNN module, which keeps
    PyTorch out of the local install. ``backend`` reports which one won so the
    startup banner can show it.
    """

    def __init__(self, model: Path, imgsz: int = 640, conf: float = 0.35,
                 iou: float = 0.45, classes: list[str] | None = None,
                 stretch: bool = False, providers: list[str] | None = None,
                 device_id: int = 0, half: bool = False):
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self.classes = list(classes) if classes else list(FALLBACK_CLASSES)
        self.stretch = stretch
        self.session = None
        self._dtype = np.float32

        try:
            self._init_onnxruntime(model, providers, device_id, half)
        except Exception:
            # No onnxruntime, or it could not place the model on any provider.
            self.net = cv2.dnn.readNetFromONNX(str(model))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.backend = "opencv-dnn:CPU"

    def _init_onnxruntime(self, model, providers, device_id, half) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 0                  # let ORT pick the thread count
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available = ort.get_available_providers()
        wanted = providers or GPU_PROVIDERS
        use = [p for p in wanted if p in available] or ["CPUExecutionProvider"]

        # Per-provider options: pin the CUDA/TensorRT device and let TensorRT
        # build an FP16 engine and cache it so the slow first-run build is paid
        # only once.
        provider_options = []
        for p in use:
            if p == "CUDAExecutionProvider":
                provider_options.append({"device_id": device_id})
            elif p == "TensorrtExecutionProvider":
                provider_options.append({
                    "device_id": device_id,
                    "trt_fp16_enable": half,
                    "trt_engine_cache_enable": True,
                })
            else:
                provider_options.append({})

        self.session = ort.InferenceSession(
            str(model), opts, providers=use, provider_options=provider_options)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        # Feed FP16 when the export itself is FP16, or when --half was asked for
        # on a GPU run. A CPU run stays FP32 because ORT's CPU kernels do not
        # gain from half precision.
        on_gpu = any(p in use[0] for p in ("CUDA", "Tensorrt"))
        if "float16" in str(inp.type) or (half and on_gpu):
            self._dtype = np.float16
        active = self.session.get_providers()[0]
        short = active.replace("ExecutionProvider", "")
        precision = "fp16" if self._dtype == np.float16 else "fp32"
        self.backend = f"onnxruntime:{short}:{precision}"

    def _forward(self, blob: np.ndarray) -> np.ndarray:
        if self.session is not None:
            return self.session.run(None, {self.input_name: blob})[0]
        self.net.setInput(blob)
        return self.net.forward()

    def _preprocess(self, frame):
        """frame (BGR, HxWx3) -> (blob NCHW, scale_x, scale_y, pad_x, pad_y)."""
        if self.stretch:
            # The 10-class export was resized "640x640 (Stretch)". Letterboxing
            # here instead would be a train/serve preprocessing mismatch.
            h, w = frame.shape[:2]
            img = cv2.resize(frame, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
            rx, ry, padx, pady = self.imgsz / w, self.imgsz / h, 0.0, 0.0
        else:
            img, r, padx, pady = letterbox(frame, self.imgsz)
            rx = ry = r

        # BGR->RGB, HWC->CHW, add batch, scale to 0..1 in the model's dtype.
        blob = img[:, :, ::-1].transpose(2, 0, 1)[None]
        blob = np.ascontiguousarray(blob, dtype=self._dtype) / self._dtype(255)
        return blob, rx, ry, padx, pady

    def __call__(self, frame):
        nc = len(self.classes)
        blob, rx, ry, padx, pady = self._preprocess(frame)
        out = np.asarray(self._forward(blob))
        if out.ndim == 3:
            out = out[0]

        # Ultralytics exports (4+nc, N). Decide orientation by shape, not by nc:
        # the channel axis is always far smaller than the anchor axis.
        if out.shape[0] < out.shape[1]:
            out = out.T
        if out.shape[1] != 4 + nc:
            raise RuntimeError(
                f"ONNX output {out.shape} implies {out.shape[1] - 4} classes but the "
                f"class list has {nc}. Point --names at the matching .classes.txt.")
        out = out.astype(np.float32, copy=False)      # scores/boxes back to fp32

        scores = out[:, 4:]
        cls_id = scores.argmax(1)
        cls_score = scores[np.arange(len(scores)), cls_id]
        keep = cls_score >= self.conf
        if not keep.any():
            return []

        box, cls_id, cls_score = out[keep, :4], cls_id[keep], cls_score[keep]

        # cx,cy,w,h in model pixels -> x,y,w,h in original frame pixels
        x = (box[:, 0] - box[:, 2] / 2 - padx) / rx
        y = (box[:, 1] - box[:, 3] / 2 - pady) / ry
        w, h = box[:, 2] / rx, box[:, 3] / ry
        rects = np.stack([x, y, w, h], 1)

        # Class-aware NMS: shift each class into its own coordinate band so a car
        # box never suppresses an overlapping bus box. One NMS call stays fast.
        offset = (cls_id.astype(np.float32) * (max(frame.shape[:2]) + 1))[:, None]
        nms_rects = rects + np.hstack([offset, offset, np.zeros_like(offset), np.zeros_like(offset)])
        idxs = cv2.dnn.NMSBoxes(nms_rects.tolist(), cls_score.tolist(), self.conf, self.iou)
        if len(idxs) == 0:
            return []

        H, W = frame.shape[:2]
        results = []
        for i in np.asarray(idxs).flatten():
            bx, by, bw, bh = rects[i]
            x1, y1 = max(0, int(bx)), max(0, int(by))
            x2, y2 = min(W - 1, int(bx + bw)), min(H - 1, int(by + bh))
            if x2 > x1 and y2 > y1:
                results.append((x1, y1, x2, y2, int(cls_id[i]), float(cls_score[i])))
        return results
