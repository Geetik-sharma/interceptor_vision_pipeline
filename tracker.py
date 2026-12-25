from dataclasses import dataclass
from enum import Enum, auto
import numpy as np
from ultralytics import YOLO

from geometry import (
    extract_clamped_roi,
    letterbox_forward,
    letterbox_inverse,
    roi_to_global,
    xyxy_to_cxcywh,
)
from transforms.kalman_2d import KalmanFilter2D


class TrackerMode(Enum):
    ACQUIRE = auto()
    TRACK = auto()


@dataclass
class TrackOutput:
    mode: TrackerMode
    locked: bool
    box_xyxy: np.ndarray | None          # Full-frame [x1, y1, x2, y2] when detected
    pred_uv: tuple[float, float] | None  # Kalman (u, v) estimate for guidance
    vel_uv: tuple[float, float] | None   # Kalman (du, dv) in px/s
    roi_anchor: tuple[int, int] | None   # (u0, v0) top-left of 256x256 crop in TRACK mode


class InterceptorTracker:
    def __init__(
        self,
        model_path: str = "weights/yolo11n.pt",
        target_classes: list[int] | None = None,
        conf_acquire: float = 0.35,
        conf_track: float = 0.15,
        roi_size: int = 256,
        max_coast_frames: int = 5,
    ) -> None:
        self.model = YOLO(model_path)
        self.target_classes = target_classes
        self.conf_acquire = conf_acquire
        self.conf_track = conf_track
        self.roi_size = roi_size
        self.max_coast_frames = max_coast_frames

        self.kf = KalmanFilter2D(jerk_std=350.0, meas_std=3.0)
        self.mode = TrackerMode.ACQUIRE
        self.missed_frames = 0
        self.ref_wh: tuple[float, float] | None = None

    def _run_yolo(self, img: np.ndarray, imgsz: int, conf: float) -> np.ndarray:
        """Runs YOLO inference on GPU and returns (N, 6) array: [x1, y1, x2, y2, conf, cls]."""
        results = self.model.predict(
            source=img,
            imgsz=imgsz,
            conf=conf,
            classes=self.target_classes,
            device=0,
            half=True,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return np.empty((0, 6), dtype=np.float32)
        return boxes.data.cpu().numpy()

    def _reset_to_acquire(self) -> TrackOutput:
        """Clears filter lock and returns tracker to full-frame search."""
        self.kf.initialized = False
        self.mode = TrackerMode.ACQUIRE
        self.missed_frames = 0
        self.ref_wh = None
        return TrackOutput(TrackerMode.ACQUIRE, False, None, None, None, None)

    def step(self, frame: np.ndarray, dt: float) -> TrackOutput:
        raw_h, raw_w = frame.shape[:2]

        # =====================================================================
        # 1. ACQUIRE MODE: Full-frame 640x640 search
        # =====================================================================
        if self.mode == TrackerMode.ACQUIRE:
            canvas, scale, pad_u, pad_v = letterbox_forward(frame, target_size=640)
            dets = self._run_yolo(canvas, imgsz=640, conf=self.conf_acquire)

            if len(dets) == 0:
                return TrackOutput(TrackerMode.ACQUIRE, False, None, None, None, None)

            # Highest-confidence detection is row 0
            global_box = letterbox_inverse(dets[0, :4], scale, pad_u, pad_v, raw_w, raw_h)
            cx, cy, w, h = xyxy_to_cxcywh(global_box)

            self.kf.initialize(float(cx), float(cy))
            self.ref_wh = (float(w), float(h))
            self.mode = TrackerMode.TRACK
            self.missed_frames = 0

            return TrackOutput(
                mode=TrackerMode.TRACK,
                locked=True,
                box_xyxy=global_box,
                pred_uv=(float(cx), float(cy)),
                vel_uv=(0.0, 0.0),
                roi_anchor=None,
            )

        # =====================================================================
        # 2. TRACK MODE: 256x256 native-resolution ROI lock + Kalman gating
        # =====================================================================
        pred_u, pred_v = self.kf.predict(dt)
        roi_patch, u0, v0 = extract_clamped_roi(frame, pred_u, pred_v, self.roi_size)
        dets = self._run_yolo(roi_patch, imgsz=self.roi_size, conf=self.conf_track)

        best_candidate = None  # Store (d2, global_box, cx, cy, w, h)
        ref_w, ref_h = self.ref_wh

        for det in dets:
            # TODO A: Convert local det[:4] to global_box via roi_to_global(..., u0, v0)
            #         and compute cx, cy, w, h = xyxy_to_cxcywh(global_box)
            global_box=roi_to_global(det[:4],u0,v0)
            cx, cy, w, h = xyxy_to_cxcywh(global_box)
            # TODO B: Scale consistency gate — skip candidate if (w / ref_w) or (h / ref_h)
            #         is outside [0.4, 2.5]
            ratio_w=w/(max(ref_w,1e-6))
            ratio_h=h/(max(ref_h,1e-6))
            if ((ratio_w>2.5 or ratio_w<0.4) or (ratio_h>2.5 or ratio_h<0.4)):
                continue
            # TODO C: Compute Mahalanobis distance d2 WITHOUT mutating self.kf yet:
            #         y = np.array([[cx], [cy]], dtype=np.float64) - self.kf.H @ self.kf.x
            #         S = self.kf.H @ self.kf.P @ self.kf.H.T + self.kf.R
            #         d2 = float((y.T @ np.linalg.solve(S, y))[0, 0])
            #         If d2 < 9.21 and (best_candidate is None or d2 < best_candidate[0]):
            #             best_candidate = (d2, global_box, cx, cy, w, h)
            z=np.array([[cx],[cy]], dtype=np.float64)
            y=z-(self.kf.H @ self.kf.x)
            S=self.kf.H @ self.kf.P @ self.kf.H.T + self.kf.R
            d2=float((y.T @ np.linalg.solve(S,y))[0,0])
            if d2 < 9.21 and (best_candidate is None or d2 < best_candidate[0]):
                best_candidate = (d2, global_box, cx, cy, w, h)

# TODO D: Finalize frame update:
        if best_candidate is not None:
            _, global_box, cx, cy, w, h = best_candidate
            self.kf.update(float(cx), float(cy))
            self.ref_wh = (0.8 * ref_w + 0.2 * float(w), 0.8 * ref_h + 0.2 * float(h))
            self.missed_frames = 0
            return TrackOutput(
                TrackerMode.TRACK,
                True,
                global_box,
                (float(self.kf.x[0, 0]), float(self.kf.x[1, 0])),
                (float(self.kf.x[2, 0]), float(self.kf.x[3, 0])),
                (u0, v0),
            )
        else:
            self.missed_frames += 1
            if self.missed_frames > self.max_coast_frames:
                return self._reset_to_acquire()
            return TrackOutput(
                TrackerMode.TRACK,
                True,
                None,
                (pred_u, pred_v),
                (float(self.kf.x[2, 0]), float(self.kf.x[3, 0])),
                (u0, v0),
            )


if __name__ == "__main__":
    tracker = InterceptorTracker(model_path="runs\\drone_yolo11n\\weights\\best.pt", target_classes=[0], max_coast_frames=5)
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    dt = 1.0 / 60.0

    # 1. Empty frame -> stays in ACQUIRE
    out = tracker.step(dummy_frame, dt)
    assert out.mode == TrackerMode.ACQUIRE and not out.locked

    # 2. Simulate an acquisition detection -> locks into TRACK
    tracker._run_yolo = lambda img, imgsz, conf: np.array(
        [[300.0, 200.0, 340.0, 240.0, 0.90, 4.0]], dtype=np.float32
    )
    out = tracker.step(dummy_frame, dt)
    assert out.mode == TrackerMode.TRACK and out.locked

    # 3. Drop detections -> coasts for max_coast_frames (3), then resets on frame 4
    tracker._run_yolo = lambda img, imgsz, conf: np.empty((0, 6), dtype=np.float32)
    for _ in range(3):
        out = tracker.step(dummy_frame, dt)
        assert out.mode == TrackerMode.TRACK and out.locked and out.box_xyxy is None

    out = tracker.step(dummy_frame, dt)
    assert out.mode == TrackerMode.ACQUIRE and not out.locked
    print("Module 3 (tracker.py) all state transitions passed!")