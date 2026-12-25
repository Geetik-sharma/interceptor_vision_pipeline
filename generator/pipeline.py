import sys
import time
from pathlib import Path
import cv2
import math
import numpy as np

# Ensure project root is on sys.path when running generator/pipeline.py directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tracker import InterceptorTracker, TrackerMode, TrackOutput
from transforms.synthetic_source import SyntheticTargetSource


def compute_los_angles(
    pred_uv: tuple[float, float],
    vel_uv: tuple[float, float],
    img_w: int,
    img_h: int,
    hfov_deg: float = 60.0,
) -> tuple[float, float, float, float]:
    """
    Converts pixel state (u, v, du, dv) into Line-of-Sight (LOS) azimuth/elevation
    angles (deg) and angular rates (deg/s) for Proportional Navigation guidance.
    """
    cu, cv = img_w * 0.5, img_h * 0.5
    f_px = (img_w * 0.5) / np.tan(np.deg2rad(hfov_deg * 0.5))

    u, v = pred_uv
    du, dv = vel_uv

    az_rad = np.arctan2(u - cu, f_px)
    el_rad = np.arctan2(v - cv, f_px)

    # Derivative of arctan(x / f): d(theta)/dt = (dx/dt) / (f * (1 + (x/f)^2))
    az_rate_rad = du / (f_px * (1.0 + ((u - cu) / f_px) ** 2))
    el_rate_rad = dv / (f_px * (1.0 + ((v - cv) / f_px) ** 2))

    return (
        float(np.rad2deg(az_rad)),
        float(np.rad2deg(el_rad)),
        float(np.rad2deg(az_rate_rad)),
        float(np.rad2deg(el_rate_rad)),
    )


def draw_hud(
    frame: np.ndarray,
    out: TrackOutput,
    fps: float,
    is_occluded: bool,
    roi_size: int = 256,
) -> np.ndarray:
    """Renders ROI search box, Kalman prediction crosshair, velocity lead vector, and LOS HUD."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Optical center reticle
    cv2.drawMarker(vis, (w // 2, h // 2), (180, 180, 180), cv2.MARKER_CROSS, 16, 1)

    if out.mode == TrackerMode.TRACK and out.locked and out.pred_uv is not None:
        pu, pv = int(round(out.pred_uv[0])), int(round(out.pred_uv[1]))

        # 1. Draw 256x256 ROI window if active
        if out.roi_anchor is not None:
            u0, v0 = out.roi_anchor
            cv2.rectangle(vis, (u0, v0), (u0 + roi_size, v0 + roi_size), (000, 255, 0), 2)

        # 2. Draw raw YOLO detection box (red) if detected this frame
        if out.box_xyxy is not None:
            x1, y1, x2, y2 = out.box_xyxy.astype(int)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)

        # 3. Draw Kalman filtered center + 0.20s velocity lead vector (cyan/orange)
        color = (0, 165, 255) if out.box_xyxy is None else (255, 255, 0)
        cv2.circle(vis, (pu, pv), 5, color, -1)
        if out.vel_uv is not None:
            # Only draw arrow if we have a fresh detection (not in COAST mode)
            # and if velocity is significant enough to avoid jitter
            if out.box_xyxy is not None:
                speed = math.sqrt(out.vel_uv[0]**2 + out.vel_uv[1]**2)
                if speed > 20:  # Minimum speed threshold to avoid jitter when hovering
                    lead_u = int(round(pu + 0.20 * out.vel_uv[0]))
                    lead_v = int(round(pv + 0.20 * out.vel_uv[1]))
                    cv2.arrowedLine(vis, (pu, pv), (lead_u, lead_v), color, 2, tipLength=0.25)

        az, el, az_r, el_r = compute_los_angles(out.pred_uv, out.vel_uv or (0.0, 0.0), w, h)
        status = "COAST" if out.box_xyxy is None else "TRACK"
        hud_text = f"MODE: {status} | FPS: {fps:.1f} | LOS: ({az:+.1f}, {el:+.1f}) deg | RATE: ({az_r:+.1f}, {el_r:+.1f}) deg/s"
    else:
        hud_text = f"MODE: ACQUIRE | FPS: {fps:.1f} | SCANNING FULL FRAME"

    if is_occluded:
        hud_text += " [OCCLUDED]"

    cv2.putText(vis, hud_text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 3)
    cv2.putText(vis, hud_text, (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 1)
    return vis


def run_pipeline(use_mock_detector: bool = True, max_frames: int = 360) -> None:
    source = SyntheticTargetSource(width=1280, height=720, fps=60.0)
    tracker = InterceptorTracker(model_path=str(ROOT_DIR / "weights" / "yolo11n.pt"))

    # Optional deterministic mock detector for verifying synthetic silhouettes before real video
    if use_mock_detector:
        rng = np.random.default_rng(7)
        current_gt: list[np.ndarray | None] = [None]

        def mock_yolo(img: np.ndarray, imgsz: int, conf: float) -> np.ndarray:
            gt = current_gt[0]
            if gt is None:
                return np.empty((0, 6), dtype=np.float32)
            noisy_box = gt + rng.normal(0.0, 1.5, size=4).astype(np.float32)
            # Map global gt_box into either 640 letterbox or 256 ROI coordinates
            if tracker.mode == TrackerMode.ACQUIRE:
                scale = 640.0 / 1280.0
                pad_v = (640.0 - 720.0 * scale) * 0.5
                box = np.array([
                    noisy_box[0] * scale,
                    noisy_box[1] * scale + pad_v,
                    noisy_box[2] * scale,
                    noisy_box[3] * scale + pad_v,
                ], dtype=np.float32)
            else:
                u0, v0 = tracker.kf.x[0, 0] - 128.0, tracker.kf.x[1, 0] - 128.0
                u0 = float(np.clip(u0, 0.0, 1280.0 - 256.0))
                v0 = float(np.clip(v0, 0.0, 720.0 - 256.0))
                box = np.array([
                    noisy_box[0] - u0,
                    noisy_box[1] - v0,
                    noisy_box[2] - u0,
                    noisy_box[3] - v0,
                ], dtype=np.float32)
                if box[2] < 0 or box[3] < 0 or box[0] > 256 or box[1] > 256:
                    return np.empty((0, 6), dtype=np.float32)
            return np.array([[box[0], box[1], box[2], box[3], 0.92, 4.0]], dtype=np.float32)

        tracker._run_yolo = mock_yolo

    smooth_fps = 60.0
    pos_errors: list[float] = []

    for _ in range(max_frames):
        t0 = time.perf_counter()

        # TODO 1: Pull next frame from source: frame, gt_box, is_occluded, dt = source.next_frame()
        #         If use_mock_detector is True, set current_gt[0] = gt_box
# TODO 1: Pull next frame from source
        frame, gt_box, is_occluded, dt = source.next_frame()
        if use_mock_detector:
            current_gt[0] = gt_box
        # TODO 2: Step the tracker: out = tracker.step(frame, dt)
        #         If gt_box is not None and out.pred_uv is not None:
        #         compute Euclidean pixel error between out.pred_uv and gt_box center,
        #         and append to pos_errors.
        out = tracker.step(frame, dt)
        if gt_box is not None and out.pred_uv is not None:
            gt_cx = 0.5 * (gt_box[0] + gt_box[2])
            gt_cy = 0.5 * (gt_box[1] + gt_box[3])
            err = float(np.hypot(out.pred_uv[0] - gt_cx, out.pred_uv[1] - gt_cy))
            pos_errors.append(err)
        # TODO 3: Compute loop FPS using time.perf_counter() - t0, update smooth_fps,
        #         render vis = draw_hud(frame, out, smooth_fps, is_occluded),
        #         display with cv2.imshow("Interceptor Vision Pipeline", vis),
        #         and break if (cv2.waitKey(1) & 0xFF) == ord('q').
        elapsed = max(time.perf_counter() - t0, 1e-6)
        inst_fps = 1.0 / elapsed
        smooth_fps = 0.9 * smooth_fps + 0.1 * inst_fps

        vis = draw_hud(frame, out, smooth_fps, is_occluded)
        cv2.imshow("Interceptor Vision Pipeline", vis)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cv2.destroyAllWindows()
    if pos_errors:
        rmse = float(np.sqrt(np.mean(np.square(pos_errors))))
        print(f"Tracking Completed | Position RMSE: {rmse:.2f} px | Mean FPS: {smooth_fps:.1f}")


def run_live_pipeline(
    source: int | str = 0,
    target_classes: list[int] | None = None,
    hfov_deg: float = 60.0,
) -> None:
    """
    Runs real-time YOLO11n + 6-state Kalman tracking on a webcam (0) or video file path.
    Press 'r' to force reset to ACQUIRE mode, 'q' to quit.
    """
    cap = cv2.VideoCapture(source)
    # force a stable frame‑rate (e.g., 60 fps)
    cap.set(cv2.CAP_PROP_FPS, 60)          # ask the camera for 60 fps
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)   # optional – keep the same size the pipeline expects
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")

    tracker = InterceptorTracker(
        model_path=str(ROOT_DIR / "runs" / "drone_yolo11n" / "weights" / "best.pt"),
        target_classes=target_classes,
    )

    # 1. Warm up CUDA kernels for both 640x640 (ACQUIRE) and 256x256 (TRACK)
    tracker._run_yolo(np.zeros((640, 640, 3), dtype=np.uint8), imgsz=640, conf=0.5)
    tracker._run_yolo(np.zeros((256, 256, 3), dtype=np.uint8), imgsz=256, conf=0.5)

    prev_t = time.perf_counter()
    smooth_fps = 60.0
    step_times_ms: list[float] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

# TODO 1: Compute clamped wall-clock dt
        now = time.perf_counter()
        dt = float(np.clip(now - prev_t, 1e-4, 0.1))
        prev_t = now

# TODO 2: Time tracker.step(frame, dt) in isolation
        t_step0 = time.perf_counter()
        out = tracker.step(frame, dt)
        step_ms = (time.perf_counter() - t_step0) * 1000.0
        step_times_ms.append(step_ms)

# TODO 3: Update smooth_fps, render HUD, and handle 'r' / 'q' keys
        inst_fps = 1000.0 / max(step_ms, 1e-3)
        smooth_fps = 0.9 * smooth_fps + 0.1 * inst_fps

        vis = draw_hud(frame, out, smooth_fps, is_occluded=False)
        cv2.imshow("Interceptor Vision Pipeline - LIVE", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            tracker._reset_to_acquire()

    cap.release()
    cv2.destroyAllWindows()
    if step_times_ms:
        arr = np.array(step_times_ms)
        print(
            f"Live Benchmark | Mean Step: {arr.mean():.2f} ms ({1000.0 / arr.mean():.1f} FPS) | "
            f"P95 Step: {np.percentile(arr, 95):.2f} ms"
        )

if __name__ == "__main__":
    run_live_pipeline(

        source=str(ROOT_DIR / "data" / "Screen Recording 2026-11-27 180441.mp4"),
        # source=0,
        target_classes=[0],
    )