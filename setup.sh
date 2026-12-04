#!/usr/bin/env bash
# One-time setup on Linux. Safe to run again; it reuses an existing .venv.
#   chmod +x setup.sh && ./setup.sh
set -uo pipefail
cd "$(dirname "$0")"

echo "============================================"
echo "  RoadWatch - vehicle detection setup"
echo "============================================"
echo

# -- 1. Pick an interpreter ----------------------------------------------
# onnxruntime is the fast path but publishes no wheels above Python 3.12, so
# prefer a version it supports and only fall back to plain python3.
PY=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then PY="$cand"; break; fi
done
if [ -z "$PY" ]; then
  echo "[ERROR] No Python 3 found. Install Python 3.12 from your package"
  echo "        manager or https://www.python.org/downloads/ and retry."
  exit 1
fi
echo "  interpreter : $("$PY" --version 2>&1)"
echo

# -- 2. Virtual environment ----------------------------------------------
if [ -x ".venv/bin/python" ]; then
  echo "  venv        : reusing existing .venv"
else
  echo "  venv        : creating .venv ..."
  "$PY" -m venv .venv || { echo "[ERROR] Could not create the virtual environment."; exit 1; }
fi
VPY=".venv/bin/python"
echo

# -- 3. Required packages ------------------------------------------------
echo "Installing required packages (opencv, numpy) ..."
"$VPY" -m pip install --upgrade pip --quiet
if ! "$VPY" -m pip install -r requirements.txt --quiet; then
  echo "[ERROR] Could not install the required packages."
  echo "        Check your internet connection and run setup.sh again."
  exit 1
fi
echo "  done."
echo

# -- 4. Inference backend ------------------------------------------------
# GPU is the fast path. On an NVIDIA CUDA machine install onnxruntime-gpu;
# otherwise the CPU build. Failure is not fatal - detector.py falls back to
# the slower OpenCV DNN backend, which needs nothing extra.
if "$VPY" - <<'PYEOF' 2>/dev/null
import ctypes.util, sys
sys.exit(0 if ctypes.util.find_library("cudart") or ctypes.util.find_library("cudart64_12") else 1)
PYEOF
then
  echo "CUDA detected - installing onnxruntime-gpu ..."
  PKG="onnxruntime-gpu"
else
  echo "No CUDA detected - installing onnxruntime (CPU build) ..."
  PKG="onnxruntime"
fi
if "$VPY" -m pip install "$PKG" --quiet >/dev/null 2>&1; then
  echo "  done ($PKG)."
else
  echo "  [skipped] No $PKG wheel for this Python version."
  echo "            The slower OpenCV DNN backend will be used instead."
fi
echo

# -- 5. Optional demo dependency -----------------------------------------
# PyAV bundles ffmpeg and is only needed by demo/rtsp_server.py.
echo "Installing PyAV (optional, needed only for the RTSP demo) ..."
if "$VPY" -m pip install av --quiet >/dev/null 2>&1; then
  echo "  done."
else
  echo "  [skipped] PyAV unavailable; the demo publisher will not work."
fi
echo

# -- 6. Check the large files that git does not carry --------------------
echo "============================================"
echo "  Checking files not stored in git"
echo "============================================"
if [ -f "models/roadwatch_yolov9s.onnx" ]; then
  echo "  [ok]      models/roadwatch_yolov9s.onnx"
else
  echo "  [MISSING] models/roadwatch_yolov9s.onnx"
  echo "            Model weights are too large for git. Copy the .onnx"
  echo "            file into models/ before running."
fi
if [ -f "demo/dhaka/roadwatch_demo.mp4" ]; then
  echo "  [ok]      demo/dhaka/roadwatch_demo.mp4"
else
  echo "  [absent]  demo/dhaka/roadwatch_demo.mp4 (only the RTSP demo needs it)"
fi
echo

echo "============================================"
echo "  Setup complete."
echo "============================================"
echo
echo "  .venv/bin/python detect.py --source 0              laptop webcam"
echo "  .venv/bin/python detect.py --source rtsp://...     IP camera"
echo "  .venv/bin/python detect.py --source 0 --half       FP16 on a GPU"
echo
echo "  Then open http://localhost:8000 in a browser."
