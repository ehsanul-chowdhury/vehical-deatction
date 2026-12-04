# RoadWatch — real-time vehicle detection (YOLOv9)

Real-time vehicle detection for South Asian traffic, trained on local vehicle
classes including rickshaw, CNG, easybike, leguna and horsecart. It runs ONNX
inference — GPU-first, with a CPU fallback — on an RTSP IP camera, a webcam or
a video file, and streams the annotated frames to a browser.

![label verification](demo/roadwatch_label_verification.jpg)

## Classes

The shipped 10-class model detects:

`bicycle`, `bike`, `bus`, `car`, `cng`, `easybike`, `leguna`, `rickshaw`,
`truck`, `van`

The 15-class training recipe adds `boat`, `horsecart`, `launch`, `tractor` and
`wheelbarrow` (see [Training](#training)).

## Accuracy

Validation metrics from the training runs in [`models/runs/`](models/runs):

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Size |
|---|---|---|---|---|---|
| `yolov9s` (default, fast) | 0.884 | 0.679 | 0.890 | 0.808 | 28 MB |
| `yolov9c` (accurate) | 0.896 | 0.697 | 0.892 | 0.850 | 97 MB |

## Before you start: the model file

Model weights are **not stored in git** — they are large binaries, excluded by
[.gitignore](.gitignore). A fresh clone will not run until you copy an exported
model in:

```
models/roadwatch_yolov9s.onnx     28 MB, the default
models/roadwatch_yolov9c.onnx     97 MB, more accurate and slower
```

The same applies to `demo/dhaka/roadwatch_demo.mp4`, which only the demo mode
needs.

## Install

### Windows

```bat
setup.bat
```

Creates a virtual environment, installs the dependencies, and reports anything
missing. Run it once. Then:

```bat
run.bat                        pick a source interactively
run.bat --source 0             laptop webcam
run.bat --source rtsp://...    IP camera
run-demo.bat                   replay the recorded clip as a fake camera
```

### Linux

```bash
chmod +x setup.sh && ./setup.sh
```

Creates the virtual environment, installs the dependencies, picks
`onnxruntime-gpu` when it sees CUDA (otherwise the CPU build), and reports any
missing model file. Then:

```bash
.venv/bin/python detect.py --source 0              # laptop webcam
.venv/bin/python detect.py --source rtsp://...     # IP camera
.venv/bin/python detect.py --source 0 --half       # FP16 on a GPU
```

Open <http://localhost:8000>. The startup banner also prints a LAN address, so
a phone or laptop on the same wifi can watch.

## GPU

Inference goes through onnxruntime, and the detector asks for the GPU before
the CPU on every run: it tries the **TensorRT**, then **CUDA**, then **CoreML**
execution providers, and only falls back to CPU if none is available. The
startup banner prints which one it got, e.g. `backend onnxruntime:CUDA:fp16`.

On an NVIDIA CUDA machine:

```bash
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
.venv/bin/python detect.py --source 0 --half
```

- `--half` runs FP16 — faster on any modern GPU, with negligible accuracy loss.
- `--device N` selects the GPU index for a multi-GPU box.
- `--providers CUDAExecutionProvider,CPUExecutionProvider` pins the provider
  list by hand if the automatic order picks the wrong one.

onnxruntime (and `onnxruntime-gpu`) publish wheels up to Python 3.12 only. On a
newer Python everything still works, just on the slower OpenCV DNN backend.

## Demo without a camera

Replay the bundled clip through the full live pipeline, as if it were an IP
camera. On Windows, `run-demo.bat` does both steps in order. By hand, the
detector must be **listening before** the publisher dials in. Terminal 1:

```bash
OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_flags;listen|rtsp_transport;tcp" .venv/bin/python detect.py --source rtsp://127.0.0.1:8554/live
```

Terminal 2:

```bash
.venv/bin/python demo/rtsp_server.py
```

## Useful flags

| Flag | Why |
|---|---|
| `--setup` | Build an RTSP URL step by step; asks the brand and hides the password |
| `--token SECRET` | Require `?t=SECRET` to view. Use whenever the page leaves your machine |
| `--half` | FP16 inference on the GPU |
| `--device N` | GPU index for the CUDA/TensorRT provider |
| `--quality 45` | Lower JPEG quality. MJPEG is ~24 Mbit/s at 720p/q55/15fps, so drop this for remote viewers |
| `--window` | Native desktop window instead of the browser |
| `--connect` | Let viewers change the camera from the browser. Needs `--token` off localhost |
| `--model` | Point at the `yolov9c` export for higher accuracy |

## Performance

With `onnxruntime-gpu` on a CUDA machine the `yolov9s` model runs comfortably in
real time at 640px. On CPU it is much slower: on a 2015 MacBook Pro the OpenCV
DNN backend manages about **0.5 fps**, and the CPU onnxruntime build roughly
doubles that. Budget for this before demoing on an old laptop without a GPU.

## Security notes

- Never expose the camera itself to the internet. Run the detector on the
  camera's LAN and publish only the viewer, behind `--token`.
- `parse_source()` in [src/server.py](src/server.py) deliberately accepts only
  RTSP/HTTP URLs, webcam indices, and video files inside the project directory,
  so the browser picker cannot be used to probe internal hosts or read
  arbitrary files.
- RTSP passwords are read with `getpass` and redacted by `redact()` before
  reaching a browser or a log.

## Tests

```bash
pip install pytest
pytest
```

The suite covers the pure logic — class loading, source validation, password
redaction, letterbox geometry, and the detector's output decoding and
class-aware NMS (with a stub ONNX session, so no model file is needed).

## Training

Training runs on Kaggle on a T4 GPU. The notebooks in [`notebooks/`](notebooks)
are generated from the scripts in [`training/`](training) so there is one
source of truth; regenerate them with `python training/build_notebook.py`.

```bash
training/push_to_kaggle.sh <kaggle-username> 15class   # reproduces the paper
training/watch_kaggle.sh  <kaggle-username> 15class    # poll, then pull weights
```

See `training/train_yolo.py` for the hyperparameters (they reproduce
arXiv:2410.08230: YOLOv9-C, 640px, 40 epochs, SGD).

## Layout

```
detect.py              entry point, argument parsing, RTSP setup wizard
src/camera.py          capture thread, keeps only the newest frame, reconnects
src/detector.py        ONNX inference (GPU-first), NMS, box drawing
src/server.py          MJPEG HTTP server and the browser UI
src/viewer.py          native window mode
demo/rtsp_server.py    publishes a video file as a fake RTSP camera
tests/                 pytest suite for the pure logic
training/              dataset audit, VOC conversion, Kaggle training helpers
models/runs/           training curves, confusion matrix, validation batches
```

## License

MIT — see [LICENSE](LICENSE).
