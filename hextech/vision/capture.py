"""Thread-local MSS screen capture with automatic DWM / Alt-Tab handle recovery."""

from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import mss
import numpy as np

_tls = threading.local()
_CAPTURE_LOCK = threading.RLock()
_VMON_TTL_SEC = 2.0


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
    _tls.v_mon = None
    _tls.v_mon_ts = 0.0


def _get_virtual_monitor(sct: mss.mss, force_refresh: bool = False) -> Dict[str, int]:
    """Return thread-local cached virtual desktop bounds (`sct.monitors[0]`) with 2.0s TTL."""
    now = time.monotonic()
    cached = getattr(_tls, "v_mon", None)
    cached_ts = float(getattr(_tls, "v_mon_ts", 0.0) or 0.0)
    if not force_refresh and cached is not None and (now - cached_ts) < _VMON_TTL_SEC:
        return cached
    v_mon = sct.monitors[0]
    _tls.v_mon = v_mon
    _tls.v_mon_ts = now
    return v_mon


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
            with _CAPTURE_LOCK:
                sct = get_mss() if attempt == 0 else reset_mss()
                v_mon = _get_virtual_monitor(sct, force_refresh=(attempt > 0))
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
                if c_w <= 0 or c_h <= 0:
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
            if reject_black and not arr[::8, ::8, :3].any() and not arr[:, :, :3].any():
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


def grab_subregions_bgr(
    rects: Sequence[Sequence[int]],
    reject_black: bool = False,
) -> List[Optional[np.ndarray]]:
    """Capture multiple screen regions in ONE single union-bbox MSS grab call.

    Computes the union bounding box of all valid in-bounds rects, performs one `sct.grab(union)`
    call (pure MSS/GDI, zero DWM/MPO touches), and slices out each rect in order.
    Returns `None` for invalid/out-of-bounds rects or black frames when `reject_black=True`.
    """
    n = len(rects)
    if n == 0:
        return []
    parsed: List[Optional[Tuple[int, int, int, int]]] = []
    any_valid = False
    for r in rects:
        if not r or len(r) < 4:
            parsed.append(None)
            continue
        rl, rt, rw, rh = int(r[0]), int(r[1]), int(r[2]), int(r[3])
        if rw <= 0 or rh <= 0:
            parsed.append(None)
            continue
        parsed.append((rl, rt, rw, rh))
        any_valid = True
    if not any_valid:
        return [None] * n

    for attempt in range(2):
        try:
            with _CAPTURE_LOCK:
                sct = get_mss() if attempt == 0 else reset_mss()
                v_mon = _get_virtual_monitor(sct, force_refresh=(attempt > 0))
                v_left = int(v_mon["left"])
                v_top = int(v_mon["top"])
                v_right = v_left + int(v_mon["width"])
                v_bottom = v_top + int(v_mon["height"])

                clamped: List[Optional[Tuple[int, int, int, int]]] = []
                u_left = v_right
                u_top = v_bottom
                u_right = v_left
                u_bottom = v_top
                has_in_bounds = False

                for item in parsed:
                    if item is None:
                        clamped.append(None)
                        continue
                    rl, rt, rw, rh = item
                    cl = max(v_left, rl)
                    ct = max(v_top, rt)
                    cr = min(v_right, rl + rw)
                    cb = min(v_bottom, rt + rh)
                    if cr <= cl or cb <= ct:
                        clamped.append(None)
                        continue
                    clamped.append((cl, ct, cr, cb))
                    has_in_bounds = True
                    if cl < u_left:
                        u_left = cl
                    if ct < u_top:
                        u_top = ct
                    if cr > u_right:
                        u_right = cr
                    if cb > u_bottom:
                        u_bottom = cb

                if not has_in_bounds or u_right <= u_left or u_bottom <= u_top:
                    if attempt == 0:
                        continue
                    return [None] * n

                union_mon = {
                    "left": u_left,
                    "top": u_top,
                    "width": u_right - u_left,
                    "height": u_bottom - u_top,
                }
                raw = sct.grab(union_mon)

            arr = np.asarray(raw, dtype=np.uint8)
            if arr.size == 0 or arr.ndim != 3 or arr.shape[2] < 3:
                if attempt == 0:
                    continue
                return [None] * n
            if reject_black and not arr[::8, ::8, :3].any() and not arr[:, :, :3].any():
                if attempt == 0:
                    continue
                return [None] * n

            ah, aw = arr.shape[:2]
            is_bgr3 = arr.shape[2] == 3
            results: List[Optional[np.ndarray]] = []
            for orig, clmp in zip(parsed, clamped):
                if orig is None or clmp is None:
                    results.append(None)
                    continue
                rl, rt, rw, rh = orig
                cl, ct, cr, cb = clmp
                sy0 = max(0, ct - u_top)
                sy1 = min(ah, cb - u_top)
                sx0 = max(0, cl - u_left)
                sx1 = min(aw, cr - u_left)
                if sy1 <= sy0 or sx1 <= sx0:
                    results.append(None)
                    continue
                sub_raw = arr[sy0:sy1, sx0:sx1]
                if reject_black and not sub_raw[::8, ::8, :3].any() and not sub_raw[:, :, :3].any():
                    results.append(None)
                    continue
                sub_bgr = sub_raw[:, :, :3].copy() if is_bgr3 else cv2.cvtColor(sub_raw, cv2.COLOR_BGRA2BGR)
                cw = cr - cl
                ch = cb - ct
                if (cl, ct, cw, ch) != (rl, rt, rw, rh):
                    canvas = np.zeros((rh, rw, 3), dtype=np.uint8)
                    oy = ct - rt
                    ox = cl - rl
                    bh = min(sub_bgr.shape[0], rh - oy)
                    bw = min(sub_bgr.shape[1], rw - ox)
                    if bh > 0 and bw > 0:
                        canvas[oy : oy + bh, ox : ox + bw] = sub_bgr[:bh, :bw]
                    results.append(canvas)
                else:
                    results.append(sub_bgr)
            return results
        except Exception:
            if attempt == 1:
                return [None] * n
    return [None] * n
