# Interceptor Vision Pipeline

A real-time foveated target acquisition, kinematic state estimation, and Line-of-Sight (LOS) angular rate pipeline engineered for autonomous drone interception. The system combines a fine-tuned **YOLO11n** detector with a **6-state constant-acceleration Kalman Filter**, statistical **Mahalanobis gating**, and **pinhole camera Jacobian projection** to generate smooth Proportional Navigation guidance cues from monocular video.

Developed for edge-AI compatibility: tested on laptop first (RTX 3050 6GB), then optimized for edge deployment (Jetson Orin Nano, Raspberry Pi 5, or x86 SBC via TensorRT / NCNN / OpenVINO).

---

## What we want

Build a complete, autonomous vision seeker for a fast-speed interceptor drone that:

- Detects and locks onto enemy drones from monocular video
- Maintains lock through fast banking turns, motion blur, and brief occlusions
- Outputs Line-of-Sight angles and angular rates for Proportional Navigation guidance
- Runs at low latency on lightweight onboard companion computers
- Deploys to edge hardware without requiring a powerful laptop GPU in flight

---

## What we have achieved

### Dataset
- **Source:** Kaggle Drone Dataset (`yolo_dataset_v3_negative`), ~2 GB
- **Splits:** 7,108 train / 1,526 val / 1,524 test images
- **Classes:** Single class `0: drone`
- **Negative frames:** ~9% empty-label sky/clutter background frames for hard-negative mining
- **Dataset config:** `data/drone_dataset/drone_data.yaml` generated

### Model training
- Base weights: `yolo11n.pt` (COCO pretrained)
- Fine-tuned to single-class drone detector
- Trained to epoch 32/40 before pausing (accuracy sufficient for now)
- Metrics at epoch 32: mAP50 ≈ 0.949, mAP50-95 ≈ 0.557, Precision 0.944, Recall 0.915
- Checkpoints saved: `runs/drone_yolo11n/weights/best.pt` and `last.pt`
- Training hyperparameters tuned for RTX 3050 6GB laptop (batch 12 or 24, workers 2, imgsz 640, degrees 15.0, close_mosaic 8, cache=False)

### Pipeline code (laptop-ready)
- `tracker.py` — `InterceptorTracker` state machine (ACQUIRE → TRACK → COAST) with decoupled confidence thresholds, scale consistency gate, Mahalanobis gate (d² < 9.21)
- `transforms/kalman_2d.py` — 6-state constant-acceleration Kalman filter (position, velocity, acceleration in pixel space) with Joseph-form update
- `geometry.py` — Pinhole camera projection, LOS angles/elevation rates, ROI clamping and global-coordinate mapping
- `generator/pipeline.py` — Runtime loop with exact dt timing, HUD overlay, latency profiling (Mean Step ms, P95 ms, FPS)
- `train_drone.py` — Dataset resolver and fine-tuning script with resume support

### Performance (laptop, RTX 3050 6GB)
- Mean Step Latency: ~17.61 ms (≈ 56.8 FPS) baseline
- After config fixes: ~19.41 ms (≈ 51.5 FPS), P95 Step: 31.87 ms

### Edge export
- Exported trained `best.pt` to **NCNN format** for ARM NEON inference (Raspberry Pi)
- Output files: `model.ncnn.param` and `model.ncnn.bin` in `runs/drone_yolo11n/weights/best_ncnn_model/`

---

## Repository structure

```
interceptor_vision_pipeline/
├── data/
│   ├── drone_dataset/
│   │   └── drone_data.yaml      # Ultralytics dataset config
│   └── raw_kaggle/
│       └── yolo_dataset_v3_negative/  # Pre-split train/val/test drone dataset
├── generator/
│   └── pipeline.py              # Main runtime loop, HUD, latency profiler
├── transforms/
│   ├── kalman_2d.py             # 6-state Kalman filter + Mahalanobis math
│   └── synthetic_source.py      # Deterministic physics simulator for validation
├── weights/
│   ├── yolo11n.pt               # Base COCO pretrained weights
│   └── best.pt                  # Fine-tuned checkpoint (in runs/)
├── runs/
│   └── drone_yolo11n/
│       ├── weights/
│       │   ├── best.pt
│       │   ├── last.pt
│       │   └── best_ncnn_model/ # NCNN export for edge
│       ├── results.csv
│       └── args.yaml
├── tracker.py                   # Foveated state machine (ACQUIRE/TRACK/COAST)
├── geometry.py                  # Camera projection & LOS rate math
├── train_drone.py               # Dataset resolver & YOLO11n fine-tuner
├── export_ncnn.py               # NCNN export script for Raspberry Pi
└── README.md
```

---

## How to run

### Prerequisites
- Windows laptop with NVIDIA GPU (tested on RTX 3050 6GB)
- Python 3.11+
- `pip install ultralytics opencv-python numpy`

### Train or resume training
```powershell
# Fresh training
python train_drone.py

# Resume from last checkpoint
python train_drone.py --resume --weights runs/drone_yolo11n/weights/last.pt

# Generate drone_data.yaml only (skip training)
python train_drone.py --yaml-only
```

### Run inference on video (laptop)
```powershell
python generator/pipeline.py
```
The script defaults to `data/Screen Recording 2026-11-27 180441.mp4` and uses `runs/drone_yolo11n/weights/best.pt`. Press `q` to quit, `r` to force reset to ACQUIRE mode.

### Export to NCNN (Raspberry Pi)
```powershell
python export_ncnn.py
```
Copies `model.ncnn.param` and `model.ncnn.bin` to `runs/drone_yolo11n/weights/best_ncnn_model/`. Transfer both files to your Pi and run:
```
yolo predict task=detect model=best_ncnn_model imgsz=640 source=...
```

---

## Next plan

### Immediate (Stage 1: Edge optimization)
1. **Validate on laptop footage** — confirm tracker holds lock through far/small targets and fast turns using `best.pt`
2. **Deploy NCNN model to edge device** — Raspberry Pi 5 or Jetson Orin Nano; measure real FPS and latency
3. **Dual-model, reduced-resolution export** — ACQUIRE at 416×416 or 480×480, TRACK at 160×160 or 192×192 to cut FLOPs by 44–61%
4. **Headless execution** — gate `cv2.imshow` behind `debug_draw=False`, zero-copy ROI slicing, `np.float32` matrices

### Future (Stage 2: Strapdown interceptor guidance)
- **8-state Kalman filter** with log-scale area expansion for passive time-to-go ($t_{go} = 1 / \dot{s}$) and closing speed ($V_c$)
- **IMU/gyroscope ego-motion compensation** — fuse flight controller gyro rates to derotate strapdown camera motion
- **Hybrid visual bridging in COAST mode** — Lucas-Kanade optical flow or correlation tracker inside ROI
- **Delayed Kalman Filter (DKF)** latency compensation — timestamp frames at shutter capture, forward-propagate to $t_{now} + t_{actuator\_delay}$
- **Multi-target association** — ByteTrack-style two-stage track association for swarm/decoy rejection

---

## Key files to edit for tuning

| Symptom | File | Parameter |
|---------|------|-----------|
| Locks onto birds/clouds/trees | `tracker.py` | `conf_acquire` (0.35 → 0.45) |
| Drops lock during sharp rolls | `tracker.py` | `conf_track` (0.25 → 0.18) |
| Crop lags behind pitch/roll reversals | `transforms/kalman_2d.py` | `jerk_std` (150 → 350) |
| Resets during brief blur bursts | `tracker.py` | `max_coast_frames` (5 → 12) |
| LOS rates jitter | `transforms/kalman_2d.py` | `meas_std` in measurement noise **R** |

---

## License

Internal project — interceptor drone vision pipeline development.