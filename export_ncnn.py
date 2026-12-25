#!/usr/bin/env python3
"""
Export fine-tuned YOLO11n to NCNN format for Raspberry Pi ARM NEON inference.
Run on laptop (Windows RTX 3050): python export_ncnn.py
"""

from pathlib import Path
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent
# Trained checkpoints live one level up (E:\interceptor_vision_pipeline\runs\...)
RUNS_CANDIDATES = [
    ROOT_DIR / "runs" / "drone_yolo11n" / "weights" / "best.pt",
    ROOT_DIR.parent / "runs" / "drone_yolo11n" / "weights" / "best.pt",
]
BEST_WEIGHTS = None
for c in RUNS_CANDIDATES:
    if c.exists():
        BEST_WEIGHTS = c
        break
if BEST_WEIGHTS is None:
    BEST_WEIGHTS = RUNS_CANDIDATES[0]  # fallback for error message

EXPORT_DIR = ROOT_DIR.parent / "runs" / "drone_yolo11n" / "ncnn_model"


def export_ncnn() -> None:
    if not BEST_WEIGHTS.exists():
        print(f"[ERROR] best.pt not found at {BEST_WEIGHTS}")
        print("   Train first, or point to a trained checkpoint.")
        return

    print(f"[EXPORT] Loading model from {BEST_WEIGHTS}")
    model = YOLO(str(BEST_WEIGHTS))

    print(f"[EXPORT] Exporting to NCNN format -> {EXPORT_DIR}")
    # NCNN export produces two files: ncnn_model.ncnn.param + ncnn_model.ncnn.bin
    model.export(
        format="ncnn",
        imgsz=640,
        half=False,        # NCNN on Pi uses FP32 by default; FP16 optional on Pi 5
        simplify=True,
        nms=True,
        agnostic_nms=False,
    )

    param_file = EXPORT_DIR / "ncnn_model.ncnn.param"
    bin_file = EXPORT_DIR / "ncnn_model.ncnn.bin"
    if param_file.exists() and bin_file.exists():
        print(f"[OK] NCNN export complete:")
        print(f"   {param_file} ({param_file.stat().st_size / 1024:.1f} KB)")
        print(f"   {bin_file} ({bin_file.stat().st_size / 1024:.1f} KB)")
        print("")
        print("   Copy both files to your Raspberry Pi and run inference with:")
        print("   yolo predict model=ncnn_model.ncnn source=...")
    else:
        print("[ERROR] Export did not produce expected .param / .bin files")


if __name__ == "__main__":
    export_ncnn()
