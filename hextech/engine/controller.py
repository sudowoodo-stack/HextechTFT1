"""Safe Win32 mouse/keyboard action controller for TFT Standalone UE 5.7 with user-yield guard."""

from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from typing import Dict, List, Optional, Tuple

import keyboard

from ..vision.auto_roi import TFTAutoROI

user32 = ctypes.windll.user32

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
VK_LBUTTON = 0x01


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def get_cursor_pos() -> Tuple[int, int]:
    """Read mouse coordinates via pure Win32 GetCursorPos (never triggers FailSafe)."""
    pt = _POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def is_left_mouse_held() -> bool:
    """Return True if user is currently holding the left mouse button (VK_LBUTTON)."""
    return bool(user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)


class TFTActionController:
    """Executes safe, clamped UE5-tuned inputs while yielding whenever user holds LMB or leaves TFT."""

    def __init__(self, roi: TFTAutoROI, safe_mode: bool = True) -> None:
        self.roi = roi
        self.safe_mode = bool(safe_mode)

    def can_act(self, require_foreground: bool = True) -> bool:
        if self.safe_mode:
            return False
        if is_left_mouse_held():
            return False
        if require_foreground and not self.roi.is_tft_foreground():
            return False
        return True

    def move_to(self, x: int, y: int) -> bool:
        if self.safe_mode:
            return False
        cx, cy = self.roi.clamp_point(x, y)
        user32.SetCursorPos(cx, cy)
        return True

    def left_click(self, x: int, y: int, hold_s: float = 0.018, restore_cursor: bool = False) -> bool:
        if self.safe_mode or is_left_mouse_held():
            return False
        prev = get_cursor_pos() if restore_cursor else None
        cx, cy = self.roi.clamp_point(x, y)
        user32.SetCursorPos(cx, cy)
        time.sleep(0.010)
        user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(hold_s)
        user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        if prev is not None:
            time.sleep(0.008)
            user32.SetCursorPos(prev[0], prev[1])
        return True

    def right_click(self, x: int, y: int, hold_s: float = 0.024) -> bool:
        if self.safe_mode or is_left_mouse_held():
            return False
        cx, cy = self.roi.clamp_point(x, y)
        user32.SetCursorPos(cx, cy)
        time.sleep(0.012)
        user32.mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
        time.sleep(hold_s)
        user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
        return True

    def drag_ue5(
        self,
        src_xy: Tuple[int, int],
        dst_xy: Tuple[int, int],
        steps: int = 8,
        duration_s: float = 0.095,
        arrival_hold_s: float = 0.032,
    ) -> bool:
        """Smooth fast UE5-tuned drag-and-drop (~95ms + arrival hold for hex snap highlight)."""
        if self.safe_mode or is_left_mouse_held():
            return False
        sx, sy = self.roi.clamp_point(*src_xy)
        dx, dy = self.roi.clamp_point(*dst_xy)
        user32.SetCursorPos(sx, sy)
        time.sleep(0.015)
        user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(0.018)
        dt = max(0.005, duration_s / max(1, steps))
        for i in range(1, steps + 1):
            t = i / steps
            ix = int(round(sx + (dx - sx) * t))
            iy = int(round(sy + (dy - sy) * t))
            user32.SetCursorPos(ix, iy)
            time.sleep(dt)
        time.sleep(arrival_hold_s)
        user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        return True

    def press_key(self, key: str) -> bool:
        if self.safe_mode or is_left_mouse_held():
            return False
        try:
            keyboard.press_and_release(key)
            return True
        except Exception:
            return False

    # ---- High-level TFT primitives ----
    def buy_shop_slot(self, slot_idx: int, shop_slots: List[List[int]]) -> bool:
        if not (0 <= slot_idx < len(shop_slots)):
            return False
        r = shop_slots[slot_idx]
        cx = r[0] + r[2] // 2
        cy = r[1] + r[3] // 2
        return self.left_click(cx, cy, hold_s=0.020, restore_cursor=True)

    def press_roll(self) -> bool:
        return self.press_key("d")

    def press_buy_xp(self) -> bool:
        return self.press_key("f")

    def sell_at_point(self, xy: Tuple[int, int]) -> bool:
        if not self.can_act():
            return False
        self.move_to(xy[0], xy[1])
        time.sleep(0.025)
        return self.press_key("e")

    def pickup_orb(self, xy: Tuple[int, int]) -> bool:
        if not self.can_act():
            return False
        return self.right_click(xy[0], xy[1], hold_s=0.024)

    def scout_next_board(self) -> bool:
        return self.press_key("3")

    def return_home_board(self) -> bool:
        return self.press_key("space")

    def mirror_board_units(
        self,
        occupied_hexes: List[Tuple[int, int]],
        board_hexes: Dict[Tuple[int, int], Tuple[int, int]],
    ) -> int:
        """Symmetrically flip all occupied board units across the horizontal center (col <-> 6 - col)."""
        if not self.can_act():
            return 0
        occ_set = set(occupied_hexes)
        handled: set[Tuple[int, int]] = set()
        swaps = 0
        for r, c in sorted(occ_set):
            if (r, c) in handled or c == 3:
                continue
            mirror_rc = (r, 6 - c)
            src_xy = board_hexes.get((r, c))
            dst_xy = board_hexes.get(mirror_rc)
            if not src_xy or not dst_xy:
                continue
            if not self.can_act():
                break
            self.drag_ue5(src_xy, dst_xy)
            handled.add((r, c))
            handled.add(mirror_rc)
            swaps += 1
            time.sleep(0.045)
        return swaps
