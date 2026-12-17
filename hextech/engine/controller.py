"""Safe Win32 mouse/keyboard action controller supporting all 26 TFT Computer-Use operations with user-yield & idle guard."""

from __future__ import annotations

import ctypes
import math
import threading
import time
from typing import Dict, List, Optional, Tuple

import keyboard

from ..vision.auto_roi import TFTAutoROI

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

# Enable Per-Monitor V2 DPI Awareness safely once so multi-monitor SendInput / GetCursorPos coordinates match [H5]
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
try:
    user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    user32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
    user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
except Exception:
    pass

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
VK_LBUTTON = 0x01
VK_RBUTTON = 0x02
VK_MBUTTON = 0x04
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

# Hardware XT scan codes & Win32 Virtual-Key codes reliably accepted by Unreal Engine 5.7
_SCAN_CODES: Dict[str, int] = {
    "1": 0x02, "2": 0x03, "3": 0x04, "q": 0x10, "w": 0x11,
    "e": 0x12, "r": 0x13, "a": 0x1E, "s": 0x1F, "d": 0x20,
    "f": 0x21, "space": 0x39, "esc": 0x01,
}
_VK_CODES: Dict[str, int] = {
    "1": 0x31, "2": 0x32, "3": 0x33, "q": 0x51, "w": 0x57,
    "e": 0x45, "r": 0x52, "a": 0x41, "s": 0x53, "d": 0x44,
    "f": 0x46, "space": 0x20, "esc": 0x1B,
}


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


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


def _send_mouse_flag(flags: int) -> bool:
    inp = _INPUT(type=INPUT_MOUSE, union=_INPUT_UNION(mi=_MOUSEINPUT(0, 0, 0, flags, 0, 0)))
    return bool(user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)) == 1)


def _send_scancode_key(scancode: int, hold_s: float = 0.030) -> bool:
    down = _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(0, scancode, KEYEVENTF_SCANCODE, 0, 0)))
    up = _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(0, scancode, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP, 0, 0)))
    sent = user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT))
    if sent != 1:
        return False
    try:
        time.sleep(hold_s)
    finally:
        user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT))
    return True


def _send_vk_scancode_key(vk: int, scancode: int, hold_s: float = 0.030) -> bool:
    """Send BOTH wVk and wScan (dwFlags=0 / KEYEVENTF_KEYUP) so UE 5.7 gets WM_KEYDOWN AND DirectInput scancode."""
    down = _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(vk, scancode, 0, 0, 0)))
    up = _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(vk, scancode, KEYEVENTF_KEYUP, 0, 0)))
    sent = user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT))
    if sent != 1:
        return False
    try:
        time.sleep(hold_s)
    finally:
        user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT))
    return True


def get_cursor_pos() -> Tuple[int, int]:
    """Read mouse coordinates via pure Win32 GetCursorPos (never triggers FailSafe)."""
    pt = _POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def get_last_input_tick() -> int:
    """Return Win32 tick count (ms, 32-bit unsigned) of the last keyboard/mouse input event via GetLastInputInfo."""
    try:
        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if user32.GetLastInputInfo(ctypes.byref(lii)):
            return int(lii.dwTime) & 0xFFFFFFFF
    except Exception:
        pass
    return 0


def _get_tick_count() -> int:
    try:
        return int(kernel32.GetTickCount()) & 0xFFFFFFFF
    except Exception:
        return int(time.monotonic() * 1000) & 0xFFFFFFFF


def is_left_mouse_held() -> bool:
    """Return True if user is currently holding the left mouse button (VK_LBUTTON)."""
    return bool(user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)


def is_any_mouse_button_held() -> bool:
    """Return True if user is currently holding LMB, RMB, or MMB."""
    return bool(
        (user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)
        or (user32.GetAsyncKeyState(VK_RBUTTON) & 0x8000)
        or (user32.GetAsyncKeyState(VK_MBUTTON) & 0x8000)
    )


class TFTActionController:
    """Executes safe, clamped UE5-tuned inputs while yielding on DND human activity (LMB/RMB/MMB, cursor, keyboard) or Safe Mode."""

    def __init__(
        self,
        roi: TFTAutoROI,
        safe_mode: bool = True,
        user_idle_grace_s: float = 0.35,
        dnd_mode: bool = True,
        dnd_idle_grace_s: float = 1.50,
    ) -> None:
        self.roi = roi
        self.safe_mode = bool(safe_mode)
        self.user_idle_grace_s = float(user_idle_grace_s)
        self.dnd_mode = bool(dnd_mode)
        self.dnd_idle_grace_s = float(dnd_idle_grace_s)
        self._input_lock = threading.RLock()
        self._last_bot_cursor: Optional[Tuple[int, int]] = None
        self._last_observed_cursor: Optional[Tuple[int, int]] = None
        self._last_user_move_ts: float = 0.0
        init_tick = get_last_input_tick()
        self._init_input_tick: int = init_tick
        self._last_seen_input_tick: int = init_tick
        self._last_bot_input_tick: int = 0
        self._use_setcursorpos_mode: bool = False
        self.is_bot_dragging: bool = False
        self.last_bot_drag_end_ts: float = 0.0
        self.abort_requested: bool = False
        self.last_bot_input_ts: float = 0.0
        self.last_craft_consumed_slots: List[int] = []
        self.last_mirrored_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []

    def request_abort(self) -> None:
        """Immediately request cancellation of any active click/drag without waiting on _input_lock."""
        self.abort_requested = True

    def clear_abort(self) -> None:
        """Clear a previously raised emergency abort flag."""
        self.abort_requested = False

    def _mark_bot_input(self) -> None:
        """Record bot Win32 input timestamp inside _input_lock so GetLastInputInfo echoes are filtered out."""
        with self._input_lock:
            self.last_bot_input_ts = time.time()
            self._last_bot_input_tick = _get_tick_count()
            lii_tick = get_last_input_tick()
            if lii_tick:
                self._last_seen_input_tick = lii_tick

    def poll_user_mouse_activity(self) -> bool:
        """Detect external human activity (LMB/RMB/MMB, cursor delta, keyboard/scroll via GetLastInputInfo) with 120ms bot-echo filter."""
        with self._input_lock:
            now = time.time()
            effective_grace = self.dnd_idle_grace_s if self.dnd_mode else self.user_idle_grace_s

            # 1) Cursor movement delta (filtered against last bot cursor position)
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
                    self._last_user_move_ts = now
            self._last_observed_cursor = cur

            # 2) System-wide GetLastInputInfo (catches keyboard typing, right-click, scroll wheel, mouse movement)
            last_tick = get_last_input_tick()
            has_new_input_since_init = bool(last_tick and last_tick != self._init_input_tick)
            if last_tick and last_tick != self._last_seen_input_tick:
                self._last_seen_input_tick = last_tick
                is_bot_echo = False
                if self._last_bot_input_tick:
                    delta_bot = min(
                        (last_tick - self._last_bot_input_tick) & 0xFFFFFFFF,
                        (self._last_bot_input_tick - last_tick) & 0xFFFFFFFF,
                    )
                    if delta_bot <= 120:
                        is_bot_echo = True
                if not is_bot_echo:
                    self._last_user_move_ts = now

            # 3) Active mouse button hold (LMB, RMB, MMB) extends DND grace once any human input occurred since init
            if is_any_mouse_button_held() and (self._last_user_move_ts > 0.0 or has_new_input_since_init):
                self._last_user_move_ts = now
                return True

            if self._last_user_move_ts <= 0.0:
                return False
            return (now - self._last_user_move_ts) < effective_grace

    def is_user_busy(self) -> bool:
        with self._input_lock:
            if is_any_mouse_button_held() and not self.is_bot_dragging:
                self._last_user_move_ts = time.time()
                return True
            return self.poll_user_mouse_activity()

    def can_act(self, require_foreground: bool = True, check_idle: bool = False) -> bool:
        if self.safe_mode or self.abort_requested:
            return False
        with self._input_lock:
            if is_any_mouse_button_held() and not self.is_bot_dragging:
                self._last_user_move_ts = time.time()
                return False
            if (check_idle or self.dnd_mode) and self.poll_user_mouse_activity():
                return False
            if require_foreground and not self.roi.is_tft_foreground():
                return False
            return True

    def _cursor_at(self, target_xy: Tuple[int, int], tol_px: float = 14.0) -> bool:
        """Return True if the live Win32 cursor is still within tol_px Euclidean distance of target_xy."""
        cur = get_cursor_pos()
        return math.hypot(cur[0] - target_xy[0], cur[1] - target_xy[1]) <= tol_px

    def _move_cursor_sendinput(self, x: int, y: int, clamp: bool = True) -> Tuple[int, int]:
        """Move cursor via SendInput (VIRTUALDESK absolute) with mixed-DPI SetCursorPos latch & UE5 hit-test wake."""
        with self._input_lock:
            cx, cy = self.roi.clamp_point(x, y) if clamp else (int(x), int(y))
            try:
                if self._use_setcursorpos_mode:
                    user32.SetCursorPos(cx, cy)
                    _send_mouse_flag(MOUSEEVENTF_MOVE)
                    self._mark_bot_input()
                    actual = get_cursor_pos()
                else:
                    vx = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
                    vy = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
                    vw = max(1, int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)))
                    vh = max(1, int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)))
                    nx = max(0, min(65535, int(round((cx - vx) * 65535.0 / max(1, vw - 1)))))
                    ny = max(0, min(65535, int(round((cy - vy) * 65535.0 / max(1, vh - 1)))))
                    inp = _INPUT(
                        type=INPUT_MOUSE,
                        union=_INPUT_UNION(
                            mi=_MOUSEINPUT(
                                nx,
                                ny,
                                0,
                                MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                                0,
                                0,
                            )
                        ),
                    )
                    sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
                    self._mark_bot_input()
                    time.sleep(0.002)
                    actual = get_cursor_pos()
                    err_px = math.hypot(actual[0] - cx, actual[1] - cy)
                    if sent == 1 and err_px > 12.0:
                        self._use_setcursorpos_mode = True
                    if sent != 1 or err_px > 6.0:
                        user32.SetCursorPos(cx, cy)
                        _send_mouse_flag(MOUSEEVENTF_MOVE)
                        self._mark_bot_input()
                        actual = get_cursor_pos()
            except Exception:
                user32.SetCursorPos(cx, cy)
                try:
                    _send_mouse_flag(MOUSEEVENTF_MOVE)
                except Exception:
                    pass
                self._mark_bot_input()
                actual = get_cursor_pos()
            self._last_bot_cursor = actual
            self._last_observed_cursor = actual
            return actual

    def _set_cursor(self, x: int, y: int) -> Tuple[int, int]:
        return self._move_cursor_sendinput(x, y, clamp=True)

    def move_to(self, x: int, y: int, require_foreground: bool = True) -> bool:
        with self._input_lock:
            if self.safe_mode or self.abort_requested:
                return False
            if is_any_mouse_button_held():
                self._last_user_move_ts = time.time()
                return False
            if require_foreground and not self.roi.is_tft_foreground():
                return False
            self._set_cursor(x, y)
            return True

    def left_click(
        self,
        x: int,
        y: int,
        hold_s: float = 0.055,
        restore_cursor: bool = False,
        pre_settle_s: float = 0.060,
        require_foreground: bool = True,
    ) -> bool:
        with self._input_lock:
            if self.safe_mode or self.abort_requested:
                return False
            if is_any_mouse_button_held():
                self._last_user_move_ts = time.time()
                return False
            if require_foreground and not self.roi.is_tft_foreground():
                return False
            sc = float(self.roi.last_window.get("scale") or 1.0)
            target_xy = self.roi.clamp_point(x, y)
            prev = get_cursor_pos() if restore_cursor else None
            self._set_cursor(target_xy[0], target_xy[1])
            time.sleep(pre_settle_s)
            if (
                self.safe_mode
                or self.abort_requested
                or is_any_mouse_button_held()
                or (require_foreground and not self.roi.is_tft_foreground())
            ):
                if is_any_mouse_button_held():
                    self._last_user_move_ts = time.time()
                return False
            if not self._cursor_at(target_xy, tol_px=14.0 * sc):
                self._last_user_move_ts = time.time()
                self._last_observed_cursor = get_cursor_pos()
                return False
            if not _send_mouse_flag(MOUSEEVENTF_LEFTDOWN):
                return False
            self._mark_bot_input()
            try:
                time.sleep(hold_s)
            finally:
                _send_mouse_flag(MOUSEEVENTF_LEFTUP)
                self._mark_bot_input()
            if prev is not None and not self.safe_mode and not self.abort_requested and not is_any_mouse_button_held():
                time.sleep(0.022)
                self._move_cursor_sendinput(prev[0], prev[1], clamp=False)
            return True

    def right_click(
        self,
        x: int,
        y: int,
        hold_s: float = 0.055,
        require_foreground: bool = True,
    ) -> bool:
        with self._input_lock:
            if self.safe_mode or self.abort_requested:
                return False
            if is_any_mouse_button_held():
                self._last_user_move_ts = time.time()
                return False
            if require_foreground and not self.roi.is_tft_foreground():
                return False
            sc = float(self.roi.last_window.get("scale") or 1.0)
            target_xy = self.roi.clamp_point(x, y)
            self._set_cursor(target_xy[0], target_xy[1])
            time.sleep(0.055)
            if (
                self.safe_mode
                or self.abort_requested
                or is_any_mouse_button_held()
                or (require_foreground and not self.roi.is_tft_foreground())
            ):
                if is_any_mouse_button_held():
                    self._last_user_move_ts = time.time()
                return False
            if not self._cursor_at(target_xy, tol_px=14.0 * sc):
                self._last_user_move_ts = time.time()
                self._last_observed_cursor = get_cursor_pos()
                return False
            if not _send_mouse_flag(MOUSEEVENTF_RIGHTDOWN):
                return False
            self._mark_bot_input()
            try:
                time.sleep(hold_s)
            finally:
                _send_mouse_flag(MOUSEEVENTF_RIGHTUP)
                self._mark_bot_input()
            return True

    def drag_ue5(
        self,
        src_xy: Tuple[int, int],
        dst_xy: Tuple[int, int],
        steps: int = 16,
        duration_s: float = 0.24,
        arrival_hold_s: float = 0.080,
        require_foreground: bool = True,
    ) -> bool:
        """Smoothstep UE5-tuned drag-and-drop with DPI-scaled cumulative user-wrench abort, RMB safe-cancel & guaranteed LEFTUP."""
        with self._input_lock:
            if self.safe_mode or self.abort_requested:
                return False
            if is_any_mouse_button_held():
                self._last_user_move_ts = time.time()
                return False
            if require_foreground and not self.roi.is_tft_foreground():
                return False
            sc = float(self.roi.last_window.get("scale") or 1.0)
            target_src = self.roi.clamp_point(*src_xy)
            self._set_cursor(target_src[0], target_src[1])
            sx, sy = target_src
            dx, dy = self.roi.clamp_point(*dst_xy)
            time.sleep(0.055)
            if (
                self.safe_mode
                or self.abort_requested
                or is_any_mouse_button_held()
                or (require_foreground and not self.roi.is_tft_foreground())
            ):
                if is_any_mouse_button_held():
                    self._last_user_move_ts = time.time()
                return False
            if not self._cursor_at((sx, sy), tol_px=14.0 * sc):
                self._last_user_move_ts = time.time()
                self._last_observed_cursor = get_cursor_pos()
                return False

            mouse_down = False
            aborted_by_wrench = False
            aborted_by_request = False
            self.is_bot_dragging = True
            try:
                if self.abort_requested:
                    return False
                if not _send_mouse_flag(MOUSEEVENTF_LEFTDOWN):
                    return False
                self._mark_bot_input()
                mouse_down = True
                time.sleep(0.055)
                if self.abort_requested:
                    aborted_by_request = True
                    return False
                n_steps = max(1, int(steps))
                dt = max(0.006, duration_s / n_steps)
                step_thresh = 28.0 * sc
                cum_thresh = 38.0 * sc
                drift_noise = 10.0 * sc
                cum_drift = 0.0
                expected_xy = (sx, sy)
                for i in range(1, n_steps + 1):
                    if self.abort_requested:
                        aborted_by_request = True
                        return False
                    if self.safe_mode or (require_foreground and not self.roi.is_tft_foreground()):
                        return False
                    # Abort drag immediately on single-step wrench or cumulative steady human pull
                    cur_actual = get_cursor_pos()
                    step_drift = math.hypot(cur_actual[0] - expected_xy[0], cur_actual[1] - expected_xy[1])
                    if step_drift > drift_noise:
                        cum_drift += step_drift
                    if step_drift > step_thresh or cum_drift > cum_thresh:
                        self._last_user_move_ts = time.time()
                        self._last_observed_cursor = cur_actual
                        aborted_by_wrench = True
                        return False
                    u = i / n_steps
                    # Smoothstep easing for natural pickup & snap
                    t = u * u * (3.0 - 2.0 * u)
                    ix = int(round(sx + (dx - sx) * t))
                    iy = int(round(sy + (dy - sy) * t))
                    self._set_cursor(ix, iy)
                    expected_xy = (ix, iy)
                    time.sleep(dt)
                time.sleep(arrival_hold_s)
                if self.abort_requested:
                    aborted_by_request = True
                    return False
                if self.safe_mode or (require_foreground and not self.roi.is_tft_foreground()):
                    return False
                cur_actual = get_cursor_pos()
                end_drift = math.hypot(cur_actual[0] - expected_xy[0], cur_actual[1] - expected_xy[1])
                if end_drift > drift_noise:
                    cum_drift += end_drift
                if end_drift > step_thresh or cum_drift > cum_thresh:
                    self._last_user_move_ts = time.time()
                    self._last_observed_cursor = cur_actual
                    aborted_by_wrench = True
                    return False
                released = _send_mouse_flag(MOUSEEVENTF_LEFTUP)
                self._mark_bot_input()
                mouse_down = not released
                return released
            finally:
                try:
                    if mouse_down:
                        if (aborted_by_wrench or aborted_by_request) and not self.safe_mode and self.roi.is_tft_foreground():
                            try:
                                if _send_mouse_flag(MOUSEEVENTF_RIGHTDOWN):
                                    self._mark_bot_input()
                                    try:
                                        time.sleep(0.015)
                                    finally:
                                        _send_mouse_flag(MOUSEEVENTF_RIGHTUP)
                                        self._mark_bot_input()
                            except Exception:
                                pass
                        try:
                            _send_mouse_flag(MOUSEEVENTF_LEFTUP)
                            self._mark_bot_input()
                        except Exception:
                            pass
                finally:
                    self.is_bot_dragging = False
                    self.last_bot_drag_end_ts = time.time()

    def press_key(self, key: str, require_foreground: bool = True) -> bool:
        with self._input_lock:
            if self.safe_mode or self.abort_requested:
                return False
            if is_any_mouse_button_held():
                self._last_user_move_ts = time.time()
                return False
            if require_foreground and not self.roi.is_tft_foreground():
                return False
            kl = (key or "").strip().lower()
            if not kl:
                return False
            vk = _VK_CODES.get(kl, 0)
            if not vk and len(kl) == 1:
                try:
                    res = int(user32.VkKeyScanW(ord(kl)))
                    if res != -1:
                        vk = res & 0xFF
                except Exception:
                    vk = 0
            sc = _SCAN_CODES.get(kl, 0)
            if not sc and vk:
                try:
                    sc = int(user32.MapVirtualKeyW(vk, 0)) & 0xFF
                except Exception:
                    sc = 0
            if vk:
                try:
                    if _send_vk_scancode_key(vk, sc, hold_s=0.055):
                        self._mark_bot_input()
                        return True
                    return False
                except Exception:
                    return False
            if sc:
                try:
                    if _send_scancode_key(sc, hold_s=0.055):
                        self._mark_bot_input()
                        return True
                    return False
                except Exception:
                    return False
            try:
                keyboard.press_and_release(key)
                self._mark_bot_input()
                return True
            except Exception:
                return False

    # ---- High-level TFT Primitives (All 26 Symbolic Operations) ----
    def buy_shop_slot(
        self,
        slot_idx: int,
        shop_slots: List[List[int]],
        restore_cursor: bool = False,
    ) -> bool:
        if not (0 <= slot_idx < len(shop_slots)):
            return False
        r = shop_slots[slot_idx]
        return self.left_click(
            r[0] + r[2] // 2,
            r[1] + r[3] // 2,
            hold_s=0.055,
            restore_cursor=restore_cursor,
        )

    def press_roll(self, btn_xy: Optional[Tuple[int, int]] = None) -> bool:
        if btn_xy is not None:
            return self.left_click(btn_xy[0], btn_xy[1], hold_s=0.055, restore_cursor=False)
        return self.press_key("d")

    def press_roll_or_click(self, roll_btn_xy: Optional[Tuple[int, int]] = None) -> bool:
        if roll_btn_xy is not None:
            return self.left_click(roll_btn_xy[0], roll_btn_xy[1], hold_s=0.055, restore_cursor=False)
        return self.press_key("d")

    def press_buy_xp(self, btn_xy: Optional[Tuple[int, int]] = None) -> bool:
        if btn_xy is not None:
            return self.left_click(btn_xy[0], btn_xy[1], hold_s=0.055, restore_cursor=False)
        return self.press_key("f")

    def press_buy_xp_or_click(self, xp_btn_xy: Optional[Tuple[int, int]] = None) -> bool:
        if xp_btn_xy is not None:
            return self.left_click(xp_btn_xy[0], xp_btn_xy[1], hold_s=0.055, restore_cursor=False)
        return self.press_key("f")

    def toggle_shop_lock(self, lock_xy: Tuple[int, int]) -> bool:
        return self.left_click(lock_xy[0], lock_xy[1], hold_s=0.055, restore_cursor=True)

    def sell_at_point(self, xy: Tuple[int, int]) -> bool:
        with self._input_lock:
            if self.abort_requested or not self.can_act():
                return False
            sc = float(self.roi.last_window.get("scale") or 1.0)
            torso_xy = (int(xy[0]), int(round(xy[1] - 24 * sc)))
            target_xy = self.roi.clamp_point(torso_xy[0], torso_xy[1])
            self._set_cursor(target_xy[0], target_xy[1])
            time.sleep(0.080)
            if (
                self.safe_mode
                or self.abort_requested
                or is_any_mouse_button_held()
                or not self.roi.is_tft_foreground()
            ):
                if is_any_mouse_button_held():
                    self._last_user_move_ts = time.time()
                return False
            if not self._cursor_at(target_xy, tol_px=14.0 * sc):
                self._last_user_move_ts = time.time()
                self._last_observed_cursor = get_cursor_pos()
                return False
            return self.press_key("e")

    def deploy_bench_to_board(self, bench_xy: Tuple[int, int], hex_xy: Tuple[int, int]) -> bool:
        sc = float(self.roi.last_window.get("scale") or 1.0)
        grab_xy = (int(bench_xy[0]), int(round(bench_xy[1] - 20.0 * sc)))
        return self.drag_ue5(grab_xy, hex_xy, duration_s=0.25, arrival_hold_s=0.090)

    def bench_from_board(self, hex_xy: Tuple[int, int], bench_xy: Tuple[int, int]) -> bool:
        sc = float(self.roi.last_window.get("scale") or 1.0)
        grab_xy = (int(hex_xy[0]), int(round(hex_xy[1] - 20.0 * sc)))
        return self.drag_ue5(grab_xy, bench_xy, duration_s=0.25, arrival_hold_s=0.090)

    def swap_board_units(self, src_xy: Tuple[int, int], dst_xy: Tuple[int, int]) -> bool:
        sc = float(self.roi.last_window.get("scale") or 1.0)
        grab_xy = (int(src_xy[0]), int(round(src_xy[1] - 20.0 * sc)))
        return self.drag_ue5(grab_xy, dst_xy, duration_s=0.26, arrival_hold_s=0.095)

    def equip_item_to_unit(self, item_xy: Tuple[int, int], unit_xy: Tuple[int, int]) -> bool:
        """Drag item/consumable (Remover, Reforger, Duplicator, Component, Completed) onto unit torso."""
        # Aim slightly above hex foot center (~24px * scale) to hit 3D unit body reliably
        sc = float(self.roi.last_window.get("scale") or 1.0)
        torso_xy = (unit_xy[0], int(round(unit_xy[1] - 24 * sc)))
        return self.drag_ue5(item_xy, torso_xy, duration_s=0.24, arrival_hold_s=0.080)

    def craft_item_pair_on_unit(
        self,
        slot_a_idx: int,
        slot_b_idx: int,
        item_centers: List[Tuple[int, int]],
        unit_xy: Tuple[int, int],
    ) -> bool:
        """Drag 2 components in DESCENDING slot index order so remaining item slots never shift!"""
        with self._input_lock:
            self.last_craft_consumed_slots = []
            hi, lo = max(slot_a_idx, slot_b_idx), min(slot_a_idx, slot_b_idx)
            if hi >= len(item_centers) or lo < 0 or hi == lo:
                return False
            ok1 = self.equip_item_to_unit(item_centers[hi], unit_xy)
            if not ok1:
                return False
            self.last_craft_consumed_slots.append(hi)
            time.sleep(0.24)
            if not self.can_act():
                return False
            ok2 = self.equip_item_to_unit(item_centers[lo], unit_xy)
            if ok2:
                self.last_craft_consumed_slots.append(lo)
            return ok2

    def open_anvil_slot(self, item_xy: Tuple[int, int], arena_center_xy: Tuple[int, int]) -> bool:
        """Drag an Item/Component Anvil onto arena center to pop open the Armory picker."""
        return self.drag_ue5(item_xy, arena_center_xy, duration_s=0.24, arrival_hold_s=0.080)

    def pick_armory_slot(self, armory_xy: Tuple[int, int]) -> bool:
        return self.left_click(armory_xy[0], armory_xy[1], hold_s=0.055)

    def pick_augment(self, click_xy: Tuple[int, int]) -> bool:
        return self.left_click(click_xy[0], click_xy[1], hold_s=0.055)

    def reroll_augment(self, reroll_xy: Tuple[int, int]) -> bool:
        return self.left_click(reroll_xy[0], reroll_xy[1], hold_s=0.055)

    def inspect_unit_at(self, unit_xy: Tuple[int, int]) -> bool:
        sc = float(self.roi.last_window.get("scale") or 1.0)
        return self.right_click(unit_xy[0], int(round(unit_xy[1] - 24 * sc)), hold_s=0.055)

    def close_inspect_panel(self, blank_top_left_xy: Tuple[int, int]) -> bool:
        """Left-click neutral top-left sky area to dismiss Inspect without moving Tactician."""
        return self.left_click(blank_top_left_xy[0], blank_top_left_xy[1], hold_s=0.045, restore_cursor=True)

    def carousel_move_to(self, wp_xy: Tuple[int, int]) -> bool:
        return self.right_click(wp_xy[0], wp_xy[1], hold_s=0.055)

    def pickup_orb(self, xy: Tuple[int, int]) -> bool:
        if not self.can_act():
            return False
        return self.right_click(xy[0], xy[1], hold_s=0.055)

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
        with self._input_lock:
            self.last_mirrored_pairs = []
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
                if self.swap_board_units(src_xy, dst_xy):
                    handled.add((r, c))
                    handled.add(mirror_rc)
                    self.last_mirrored_pairs.append(((r, c), mirror_rc))
                    swaps += 1
                    time.sleep(0.140)
            return swaps
