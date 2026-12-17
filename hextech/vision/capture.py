"""Thread-local MSS screen capture with automatic DWM / Alt-Tab handle recovery."""

from __future__ import annotations

import threading
from typing import Optional, Sequence

import cv2
import mss
import numpy as np

_tls = threading.local()


def get_mss() -> mss.mss:
    """Return a thread-local MSS instance."""
    inst = getattr(_tls, "sct", None)
    if inst is None:
        inst = mss.mss()
        _tls.sct = inst
    return inst


def reset_mss() -> mss.mss:
    """Dispose and recreate the current thread's MSS handle after DWM/Alt-Tab reset."""
    close_mss()
    inst = mss.mss()
    _tls.sct = inst
    return inst


def close_mss() -> None:
    """Close and clear the current thread's MSS handle (use in ephemeral worker threads)."""
    inst = getattr(_tls, "sct", None)
    if inst is not None:
        try:
            inst.close()
        except Exception:
            pass
        _tls.sct = None


def grab_region_bgr(rect: Sequence[int], reject_black: bool = False) -> Optional[np.ndarray]:
    """Capture screen region [left, top, width, height] as a BGR numpy array.

    Clamps coordinates to the virtual desktop bounds (`sct.monitors[0]`) and pads back
    onto a `(height, width, 3)` canvas so partially off-screen windowed captures never
    raise ScreenShotError or silently shift ROI coordinates.
    Automatically recovers once via `reset_mss()` on DWM/Alt-Tab black frames or display changes.
    """
    if not rect or len(rect) < 4:
        return None
    left, top, width, height = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
    if width <= 0 or height <= 0:
        return None
    for attempt in range(2):
        try:
            sct = get_mss() if attempt == 0 else reset_mss()
            v_mon = sct.monitors[0]
            v_left = int(v_mon["left"])
            v_top = int(v_mon["top"])
            v_right = v_left + int(v_mon["width"])
            v_bottom = v_top + int(v_mon["height"])

            c_left = max(v_left, left)
            c_top = max(v_top, top)
            c_right = min(v_right, left + width)
            c_bottom = min(v_bottom, top + height)
            c_w = c_right - c_left
            c_h = c_bottom - c_top
            exceeds_vmon = (
                left < v_left
                or top < v_top
                or (left + width) > v_right
                or (top + height) > v_bottom
            )
            if c_w <= 0 or c_h <= 0 or (exceeds_vmon and attempt == 0):
                if attempt == 0:
                    continue
                return None

            monitor = {"left": c_left, "top": c_top, "width": c_w, "height": c_h}
            raw = sct.grab(monitor)
            arr = np.asarray(raw, dtype=np.uint8)
            if arr.size == 0 or arr.ndim != 3 or arr.shape[2] < 3:
                if attempt == 0:
                    continue
                return None
            if reject_black and not np.any(arr[:, :, :3]):
                if attempt == 0:
                    continue
                return None

            bgr = arr[:, :, :3].copy() if arr.shape[2] == 3 else cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
            if (c_left, c_top, c_w, c_h) != (left, top, width, height):
                canvas = np.zeros((height, width, 3), dtype=np.uint8)
                oy = c_top - top
                ox = c_left - left
                bh = min(bgr.shape[0], height - oy)
                bw = min(bgr.shape[1], width - ox)
                if bh > 0 and bw > 0:
                    canvas[oy : oy + bh, ox : ox + bw] = bgr[:bh, :bw]
                return canvas
            return bgr
        except Exception:
            if attempt == 1:
                return None
    return None
