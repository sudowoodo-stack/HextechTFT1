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
    inst = getattr(_tls, "sct", None)
    if inst is not None:
        try:
            inst.close()
        except Exception:
            pass
    inst = mss.mss()
    _tls.sct = inst
    return inst


def grab_region_bgr(rect: Sequence[int]) -> Optional[np.ndarray]:
    """Capture screen region [left, top, width, height] as a BGR numpy array.

    Automatically recovers once if the GDI/MSS handle breaks after Alt-Tab or display change.
    """
    if not rect or len(rect) < 4:
        return None
    left, top, width, height = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
    if width <= 0 or height <= 0:
        return None
    monitor = {"left": left, "top": top, "width": width, "height": height}
    for attempt in range(2):
        try:
            sct = get_mss() if attempt == 0 else reset_mss()
            raw = sct.grab(monitor)
            arr = np.asarray(raw, dtype=np.uint8)
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        except Exception:
            if attempt == 1:
                return None
    return None
