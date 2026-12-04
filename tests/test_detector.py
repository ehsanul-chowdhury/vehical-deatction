"""Tests for src/detector.py: class loading, geometry, colours, and the
output-decoding / class-aware-NMS path (driven by a stub ONNX session so no
model file or GPU is needed)."""
import numpy as np
import pytest

from src import detector as D
from src.detector import Detector, color_for, letterbox, load_classes


class _StubSession:
    """Stands in for an onnxruntime InferenceSession: run() returns a fixed
    network output regardless of the input blob."""

    def __init__(self, output):
        self._output = output

    def run(self, _outputs, _inputs):
        return [self._output]


def _make_detector(output, classes, conf=0.35, iou=0.45, stretch=True):
    """Build a Detector wired to a stub session, bypassing model loading."""
    det = object.__new__(Detector)
    det.imgsz, det.conf, det.iou = 640, conf, iou
    det.classes = list(classes)
    det.stretch = stretch
    det._dtype = np.float32
    det.session = _StubSession(output)
    det.input_name = "images"
    return det


# -- load_classes ----------------------------------------------------------

def test_load_classes_from_sibling_txt(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"")
    (tmp_path / "m.classes.txt").write_text("car\nbus\ntruck\n")
    assert load_classes(model) == ["car", "bus", "truck"]


def test_load_classes_from_yaml(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"")
    (tmp_path / "data.yaml").write_text("nc: 2\nnames: [car, 'bus']\n")
    assert load_classes(model) == ["car", "bus"]


def test_load_classes_explicit_wins(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"")
    (tmp_path / "m.classes.txt").write_text("wrong\n")
    explicit = tmp_path / "right.txt"
    explicit.write_text("van\nbike\n")
    assert load_classes(model, explicit) == ["van", "bike"]


def test_load_classes_falls_back(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"")
    assert load_classes(model) == D.FALLBACK_CLASSES


# -- geometry & colours -----------------------------------------------------

def test_letterbox_is_square_and_preserves_ratio():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    canvas, r, left, top = letterbox(img, 640)
    assert canvas.shape == (640, 640, 3)
    assert r == pytest.approx(1.0)        # 640 wide already fits
    assert top == 80 and left == 0        # padded top/bottom only


def test_color_for_is_deterministic_and_cached():
    assert color_for(3) == color_for(3)
    assert all(60 <= c <= 255 for c in color_for(3))


# -- decode path ------------------------------------------------------------

def _blank_output(nc, n_anchors):
    # Ultralytics layout: (4 + nc, N).
    return np.zeros((4 + nc, n_anchors), dtype=np.float32)


def test_decode_single_box():
    classes = ["a", "b", "c"]
    out = _blank_output(nc=3, n_anchors=10)
    out[:4, 0] = [100, 100, 40, 40]       # cx, cy, w, h
    out[4 + 1, 0] = 0.9                    # class "b"
    det = _make_detector(out, classes)

    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    results = det(frame)
    assert len(results) == 1
    x1, y1, x2, y2, cid, score = results[0]
    assert cid == 1 and score == pytest.approx(0.9, abs=1e-6)
    assert (x1, y1, x2, y2) == (80, 80, 120, 120)


def test_conf_threshold_filters_everything():
    out = _blank_output(nc=3, n_anchors=10)
    out[:4, 0] = [100, 100, 40, 40]
    out[4 + 1, 0] = 0.9
    det = _make_detector(out, ["a", "b", "c"], conf=0.95)
    assert det(np.zeros((640, 640, 3), np.uint8)) == []


def test_class_aware_nms_keeps_overlapping_different_classes():
    # Two heavily overlapping boxes (IoU > iou threshold) of different classes:
    # a class-agnostic NMS would drop one; the class-aware offset keeps both.
    out = _blank_output(nc=3, n_anchors=10)
    out[:4, 0] = [100, 100, 40, 40]
    out[4 + 1, 0] = 0.9                    # class 1
    out[:4, 5] = [105, 105, 40, 40]
    out[4 + 2, 5] = 0.8                    # class 2, overlaps box above
    det = _make_detector(out, ["a", "b", "c"])
    results = det(np.zeros((640, 640, 3), np.uint8))
    assert sorted(cid for *_, cid, _ in results) == [1, 2]


def test_decode_handles_transposed_output():
    # An export shaped (N, 4+nc) must be auto-transposed and decode identically.
    classes = ["a", "b", "c"]
    out = _blank_output(nc=3, n_anchors=10)
    out[:4, 0] = [100, 100, 40, 40]
    out[4 + 1, 0] = 0.9
    det = _make_detector(out.T.copy(), classes)   # feed (10, 7)
    results = det(np.zeros((640, 640, 3), np.uint8))
    assert len(results) == 1 and results[0][4] == 1


def test_wrong_class_count_raises():
    out = _blank_output(nc=3, n_anchors=10)
    det = _make_detector(out, ["a", "b"])          # 2 classes, model has 3
    with pytest.raises(RuntimeError, match="classes"):
        det(np.zeros((640, 640, 3), np.uint8))
