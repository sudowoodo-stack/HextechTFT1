"""Safe Win32 mouse/keyboard action controller supporting all 22 TFT Computer-Use operations with user-yield & idle guard."""

from __future__ import annotations

import ctypes
import time
from typing import Dict, List, Optional, Tuple

import keyboard

from ..vision.auto_roi import TFTAutoROI

user32 = ctypes.windll.user32

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
VK_LBUTTON = 0x01
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

# Hardware XT scan codes reliably accepted by Unreal Engine 5.7 / DirectInput
_SCAN_CODES: Dict[str, int] = {
    "1": 0x02, "2": 0x03, "3": 0x04, "q": 0x10, "w": 0x11,
    "e": 0x12, "r": 0x13, "a": 0x1E, "s": 0x1F, "d": 0x20,
    "f": 0x21, "space": 0x39, "esc": 0x01,
}


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", ctypes.c_ulong), ("wParamL", ctypes.c_ushort), ("wParamH", ctypes.c_ushort)]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]


def _send_mouse_flag(flags: int) -> None:
    inp = _INPUT(type=INPUT_MOUSE, union=_INPUT_UNION(mi=_MOUSEINPUT(0, 0, 0, flags, 0, 0)))
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def _send_scancode_key(scancode: int, hold_s: float = 0.028) -> None:
    down = _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(0, scancode, KEYEVENTF_SCANCODE, 0, 0)))
    up = _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(0, scancode, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP, 0, 0)))
    user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT))
    time.sleep(hold_s)
    user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT))


def get_cursor_pos() -> Tuple[int, int]:
    """Read mouse coordinates via pure Win32 GetCursorPos (never triggers FailSafe)."""
    pt = _POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def is_left_mouse_held() -> bool:
    """Return True if user is currently holding the left mouse button (VK_LBUTTON)."""
    return bool(user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)


class TFTActionController:
    """Executes safe, clamped UE5-tuned inputs while yielding whenever user holds LMB, moves cursor, or Safe Mode is ON."""

    def __init__(self, roi: TFTAutoROI, safe_mode: bool = True, user_idle_grace_s: float = 0.35) -> None:
        self.roi = roi
        self.safe_mode = bool(safe_mode)
        self.user_idle_grace_s = float(user_idle_grace_s)
        self._last_bot_cursor: Optional[Tuple[int, int]] = None
        self._last_observed_cursor: Optional[Tuple[int, int]] = None
        self._last_user_move_ts: float = 0.0

    def poll_user_mouse_activity(self) -> bool:
        """Detect external user mouse motion accurately without false-tripping on stationary cursor."""
        cur = get_cursor_pos()
        if self._last_observed_cursor is not None:
            dx = abs(cur[0] - self._last_observed_cursor[0])
            dy = abs(cur[1] - self._last_observed_cursor[1])
            is_bot_pos = (
                self._last_bot_cursor is not None
                and abs(cur[0] - self._last_bot_cursor[0]) <= 6
                and abs(cur[1] - self._last_bot_cursor[1]) <= 6
            )
            if (dx > 12 or dy > 12) and not is_bot_pos:
                self._last_user_move_ts = time.time()
        self._last_observed_cursor = cur
        return (time.time() - self._last_user_move_ts) < self.user_idle_grace_s

    def is_user_busy(self) -> bool:
        return is_left_mouse_held() or self.poll_user_mouse_activity()

    def can_act(self, require_foreground: bool = True, check_idle: bool = False) -> bool:
        if self.safe_mode:
            return False
        if is_left_mouse_held():
            return False
        if check_idle and self.poll_user_mouse_activity():
            return False
        if require_foreground and not self.roi.is_tft_foreground():
            return False
        return True

    def _set_cursor(self, x: int, y: int) -> Tuple[int, int]:
        cx, cy = self.roi.clamp_point(x, y)
        user32.SetCursorPos(cx, cy)
        self._last_bot_cursor = (cx, cy)
        self._last_observed_cursor = (cx, cy)
        return cx, cy

    def move_to(self, x: int, y: int) -> bool:
        if self.safe_mode:
            return False
        self._set_cursor(x, y)
        return True

    def left_click(self, x: int, y: int, hold_s: float = 0.022, restore_cursor: bool = False) -> bool:
        if self.safe_mode or is_left_mouse_held():
            return False
        prev = get_cursor_pos() if restore_cursor else None
        self._set_cursor(x, y)
        time.sleep(0.012)
        _send_mouse_flag(MOUSEEVENTF_LEFTDOWN)
        time.sleep(hold_s)
        _send_mouse_flag(MOUSEEVENTF_LEFTUP)
        if prev is not None:
            time.sleep(0.008)
            user32.SetCursorPos(prev[0], prev[1])
            self._last_bot_cursor = prev
            self._last_observed_cursor = prev
        return True

    def right_click(self, x: int, y: int, hold_s: float = 0.026) -> bool:
        if self.safe_mode or is_left_mouse_held():
            return False
        self._set_cursor(x, y)
        time.sleep(0.014)
        _send_mouse_flag(MOUSEEVENTF_RIGHTDOWN)
        time.sleep(hold_s)
        _send_mouse_flag(MOUSEEVENTF_RIGHTUP)
        return True

    def drag_ue5(
        self,
        src_xy: Tuple[int, int],
        dst_xy: Tuple[int, int],
        steps: int = 8,
        duration_s: float = 0.095,
        arrival_hold_s: float = 0.036,
    ) -> bool:
        """Smooth fast UE5-tuned drag-and-drop (~95ms + arrival hold for hex/unit highlight snap)."""
        if self.safe_mode or is_left_mouse_held():
            return False
        sx, sy = self._set_cursor(*src_xy)
        dx, dy = self.roi.clamp_point(*dst_xy)
        time.sleep(0.016)
        _send_mouse_flag(MOUSEEVENTF_LEFTDOWN)
        time.sleep(0.020)
        dt = max(0.006, duration_s / max(1, steps))
        for i in range(1, steps + 1):
            t = i / steps
            ix = int(round(sx + (dx - sx) * t))
            iy = int(round(sy + (dy - sy) * t))
            self._set_cursor(ix, iy)
            time.sleep(dt)
        time.sleep(arrival_hold_s)
        _send_mouse_flag(MOUSEEVENTF_LEFTUP)
        return True

    def press_key(self, key: str) -> bool:
        if self.safe_mode or is_left_mouse_held():
            return False
        kl = (key or "").strip().lower()
        sc = _SCAN_CODES.get(kl)
        if sc is not None:
            try:
                _send_scancode_key(sc, hold_s=0.028)
                return True
            except Exception:
                pass
        try:
            keyboard.press_and_release(key)
            return True
        except Exception:
            return False

    # ---- High-level TFT Primitives (All 22 Symbolic Operations) ----
    def buy_shop_slot(self, slot_idx: int, shop_slots: List[List[int]]) -> bool:
        if not (0 <= slot_idx < len(shop_slots)):
            return False
        r = shop_slots[slot_idx]
        return self.left_click(r[0] + r[2] // 2, r[1] + r[3] // 2, hold_s=0.020, restore_cursor=True)

    def press_roll(self) -> bool:
        return self.press_key("d")

    def press_buy_xp(self) -> bool:
        return self.press_key("f")

    def toggle_shop_lock(self, lock_xy: Tuple[int, int]) -> bool:
        return self.left_click(lock_xy[0], lock_xy[1], hold_s=0.020, restore_cursor=True)

    def sell_at_point(self, xy: Tuple[int, int]) -> bool:
        if not self.can_act():
            return False
        self.move_to(xy[0], xy[1])
        time.sleep(0.025)
        return self.press_key("e")

    def deploy_bench_to_board(self, bench_xy: Tuple[int, int], hex_xy: Tuple[int, int]) -> bool:
        return self.drag_ue5(bench_xy, hex_xy)

    def bench_from_board(self, hex_xy: Tuple[int, int], bench_xy: Tuple[int, int]) -> bool:
        return self.drag_ue5(hex_xy, bench_xy)

    def swap_board_units(self, src_xy: Tuple[int, int], dst_xy: Tuple[int, int]) -> bool:
        return self.drag_ue5(src_xy, dst_xy)

    def equip_item_to_unit(self, item_xy: Tuple[int, int], unit_xy: Tuple[int, int]) -> bool:
        """Drag item/consumable (Remover, Reforger, Duplicator, Component, Completed) onto unit torso."""
        # Aim slightly above hex foot center (~26px * scale) to hit 3D unit body reliably
        sc = float(self.roi.last_window.get("scale") or 1.0)
        torso_xy = (unit_xy[0], int(round(unit_xy[1] - 24 * sc)))
        return self.drag_ue5(item_xy, torso_xy, duration_s=0.11, arrival_hold_s=0.040)

    def craft_item_pair_on_unit(
        self,
        slot_a_idx: int,
        slot_b_idx: int,
        item_centers: List[Tuple[int, int]],
        unit_xy: Tuple[int, int],
    ) -> bool:
        """Drag 2 components in DESCENDING slot index order so remaining item slots never shift!"""
        hi, lo = max(slot_a_idx, slot_b_idx), min(slot_a_idx, slot_b_idx)
        if hi >= len(item_centers) or lo < 0 or hi == lo:
            return False
        ok1 = self.equip_item_to_unit(item_centers[hi], unit_xy)
        if not ok1:
            return False
        time.sleep(0.085)
        return self.equip_item_to_unit(item_centers[lo], unit_xy)

    def open_anvil_slot(self, item_xy: Tuple[int, int], arena_center_xy: Tuple[int, int]) -> bool:
        """Drag an Item/Component Anvil onto arena center to pop open the Armory picker."""
        return self.drag_ue5(item_xy, arena_center_xy, duration_s=0.10, arrival_hold_s=0.035)

    def pick_armory_slot(self, armory_xy: Tuple[int, int]) -> bool:
        return self.left_click(armory_xy[0], armory_xy[1], hold_s=0.025)

    def pick_augment(self, click_xy: Tuple[int, int]) -> bool:
        return self.left_click(click_xy[0], click_xy[1], hold_s=0.025)

    def reroll_augment(self, reroll_xy: Tuple[int, int]) -> bool:
        return self.left_click(reroll_xy[0], reroll_xy[1], hold_s=0.022)

    def inspect_unit_at(self, unit_xy: Tuple[int, int]) -> bool:
        sc = float(self.roi.last_window.get("scale") or 1.0)
        return self.right_click(unit_xy[0], int(round(unit_xy[1] - 24 * sc)), hold_s=0.022)

    def close_inspect_panel(self, blank_top_left_xy: Tuple[int, int]) -> bool:
        """Left-click neutral top-left sky area to dismiss Inspect without moving Tactician."""
        return self.left_click(blank_top_left_xy[0], blank_top_left_xy[1], hold_s=0.016, restore_cursor=True)

    def carousel_move_to(self, wp_xy: Tuple[int, int]) -> bool:
        return self.right_click(wp_xy[0], wp_xy[1], hold_s=0.020)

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
