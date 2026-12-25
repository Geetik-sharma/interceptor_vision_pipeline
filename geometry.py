import cv2
import numpy as np


def letterbox_forward(
    frame: np.ndarray,
    target_size: int = 640,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, int, int]:
    """
    Scales `frame` uniformly to fit inside (target_size, target_size)
    with symmetric padding.
    Returns: (canvas, scale, pad_u, pad_v)
    """
    # Compute uniform scale s, resized (w_new, h_new), and integer offsets (pad_u, pad_v)
    raw_h, raw_w = frame.shape[:2]
    s=min((target_size/raw_h),(target_size/raw_w))
    W_new=round(raw_w*s)
    H_new=round(raw_h*s)
    # padding
    pad_u=(target_size-W_new)//2
    pad_v=(target_size-H_new)//2
    # Allocate (target_size, target_size, 3) uint8 array filled with pad_value
    canvas=np.full((target_size,target_size,3),pad_value,dtype=np.uint8)

    # Resize frame with cv2.resize and place into canvas
    resized=cv2.resize(frame,(W_new,H_new),interpolation=cv2.INTER_LINEAR)
    canvas[pad_v : pad_v + H_new, pad_u : pad_u + W_new] = resized
    return canvas, s, pad_u, pad_v


def letterbox_inverse(
    box_net: np.ndarray | list[float],
    scale: float,
    pad_u: int,
    pad_v: int,
    raw_w: int,
    raw_h: int,
) -> np.ndarray:
    box = np.asarray(box_net, dtype=np.float32).copy()

    # 1. Remove symmetric padding offsets (x at indices 0,2; y at indices 1,3)
    box[[0, 2]] -= pad_u
    box[[1, 3]] -= pad_v

    # 2. Undo uniform scaling back to native sensor resolution
    box /= scale

    # 3. Clamp to physical sensor bounds [0, raw_w] and [0, raw_h]
    box[[0, 2]] = np.clip(box[[0, 2]], 0.0, float(raw_w))
    box[[1, 3]] = np.clip(box[[1, 3]], 0.0, float(raw_h))

    return box


def extract_clamped_roi(
    frame: np.ndarray,
    pred_u: float,
    pred_v: float,
    roi_size: int = 256,
) -> tuple[np.ndarray, int, int]:
    raw_h, raw_w = frame.shape[:2]
    assert raw_w >= roi_size and raw_h >= roi_size, "Frame is smaller than ROI size"

    # 1. Shift from predicted center to ideal top-left anchor
    u_ideal = round(pred_u - roi_size / 2)
    v_ideal = round(pred_v - roi_size / 2)

    # 2. Clamp anchor so [u0 : u0 + roi_size] and [v0 : v0 + roi_size] stay within sensor bounds
    u0 = int(np.clip(u_ideal, 0, raw_w - roi_size))
    v0 = int(np.clip(v_ideal, 0, raw_h - roi_size))

    # 3. Slice in NumPy [row, col] = [v, u] order and ensure contiguous memory strides
    patch = frame[v0 : v0 + roi_size, u0 : u0 + roi_size]
    roi_patch = np.ascontiguousarray(patch)

    return roi_patch, u0, v0

def roi_to_global(
    box_roi: np.ndarray | list[float],
    anchor_u0: int,
    anchor_v0: int,
) -> np.ndarray:
    """
    Shifts local ROI box [x1, y1, x2, y2] into full-frame sensor coordinates.
    """
    box = np.asarray(box_roi, dtype=np.float32).copy()
    box[[0, 2]] += anchor_u0
    box[[1, 3]] += anchor_v0
    return box


def xyxy_to_cxcywh(box: np.ndarray | list[float]) -> np.ndarray:
    """
    Converts [x1, y1, x2, y2] to [center_u, center_v, width, height].
    """
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float32)

if __name__ == "__main__":
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)

    # 1. Letterbox round-trip check
    canvas, s, pu, pv = letterbox_forward(dummy)
    raw_box = np.array([300.0, 150.0, 340.0, 190.0], dtype=np.float32)
    net_box = raw_box * s + np.array([pu, pv, pu, pv], dtype=np.float32)
    recovered = letterbox_inverse(net_box, s, pu, pv, 1280, 720)
    assert np.allclose(raw_box, recovered, atol=1e-4)

    # 2. Boundary clamping & ROI shift check
    patch_tl, u0_tl, v0_tl = extract_clamped_roi(dummy, 10.0, 5.0)
    assert (u0_tl, v0_tl) == (0, 0) and patch_tl.shape == (256, 256, 3)

    patch_br, u0_br, v0_br = extract_clamped_roi(dummy, 1275.0, 715.0)
    assert (u0_br, v0_br) == (1024, 464) and patch_br.shape == (256, 256, 3)

    global_box = roi_to_global([10.0, 20.0, 50.0, 60.0], u0_br, v0_br)
    cx, cy, w, h = xyxy_to_cxcywh(global_box)
    assert np.allclose([cx, cy, w, h], [1054.0, 504.0, 40.0, 40.0])

    print("Module 1 (geometry.py) all checks passed!")