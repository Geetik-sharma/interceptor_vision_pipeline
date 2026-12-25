import cv2
import numpy as np


class SyntheticTargetSource:
    """
    Generates 1280x720 aerial test frames with a maneuvering aircraft silhouette,
    scripted cloud occlusion, distractor clutter, and ground-truth bounding boxes.
    """

    def __init__(self, width: int = 1280, height: int = 720, fps: float = 60.0) -> None:
        self.width = width
        self.height = height
        self.dt = 1.0 / fps
        self.t = 0.0
        self.rng = np.random.default_rng(42)

        # Precompute a static sky gradient background (BGR)
        y_grad = np.linspace(210, 140, height, dtype=np.uint8)[:, None]
        b = np.repeat(y_grad, width, axis=1)
        g = np.clip(b - 35, 0, 255).astype(np.uint8)
        r = np.clip(b - 75, 0, 255).astype(np.uint8)
        self.bg_template = np.stack([b, g, r], axis=-1)

    def _draw_aircraft(self, frame: np.ndarray, cx: float, cy: float, scale: float) -> np.ndarray:
        """Draws a high-contrast fixed-wing silhouette and returns its [x1, y1, x2, y2] box."""
        half_span = int(round(26 * scale))
        half_len = int(round(14 * scale))
        u, v = int(round(cx)), int(round(cy))

        # Fuselage + swept wings + tailplane
        cv2.ellipse(frame, (u, v), (half_span, max(3, int(4 * scale))), 0, 0, 360, (35, 35, 40), -1)
        cv2.ellipse(frame, (u, v), (max(4, int(5 * scale)), half_len), 0, 0, 360, (25, 25, 30), -1)
        cv2.line(frame, (u - half_span, v), (u + half_span, v), (20, 20, 25), max(2, int(3 * scale)))

        x1 = float(np.clip(u - half_span - 4, 0, self.width - 1))
        y1 = float(np.clip(v - half_len - 4, 0, self.height - 1))
        x2 = float(np.clip(u + half_span + 4, 0, self.width - 1))
        y2 = float(np.clip(v + half_len + 4, 0, self.height - 1))
        return np.array([x1, y1, x2, y2], dtype=np.float32)

    def next_frame(self) -> tuple[np.ndarray, np.ndarray | None, bool, float]:
        """
        Advances simulation by self.dt.
        Returns (frame_bgr, gt_box_xyxy_or_None, is_occluded, dt).
        """
        frame = self.bg_template.copy()

        # TODO 1: Compute curved target trajectory (cx, cy) and closure scale at self.t
        #         e.g. cx = 220.0 + 130.0 * self.t + 75.0 * np.sin(1.4 * self.t)
        #              cy = 360.0 + 95.0 * np.sin(1.1 * self.t)
        #              scale = 1.0 + 0.04 * self.t
        cx = 220.0 + 130.0 * self.t + 75.0 * np.sin(1.4 * self.t)
        cy = 360.0 + 95.0 * np.sin(1.1 * self.t)
        scale = 1.0 + 0.04 * self.t
        # TODO 2: Check occlusion window (e.g. is_occluded = 3.0 <= self.t <= 3.12).
        #         If NOT occluded, draw aircraft via self._draw_aircraft(frame, cx, cy, scale)
        #         and store gt_box; else set gt_box = None.
        is_occluded = 3.0 <= self.t <= 3.12
        if not is_occluded:
            gt_box = self._draw_aircraft(frame, cx, cy, scale)
        else:
            gt_box = None
        # TODO 3: Draw a moving distractor bird/blob at (950 - 90*self.t, 180 + 40*np.cos(2*self.t)),
        #         add subtle sensor noise, increment self.t += self.dt, and return
        #         (frame, gt_box, is_occluded, self.dt).
        dx = int(round(950.0 - 90.0 * self.t))
        dy = int(round(180.0 + 40.0 * np.cos(2.0 * self.t)))
        if 0 <= dx < self.width and 0 <= dy < self.height:
            cv2.circle(frame, (dx, dy), 7, (45, 45, 50), -1)
        noise = self.rng.normal(0.0, 2.5, frame.shape)
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        self.t += self.dt
        return (frame, gt_box, is_occluded, self.dt)