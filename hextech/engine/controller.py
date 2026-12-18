"""Safe Win32 mouse/keyboard action controller supporting all 26 TFT Computer-Use operations with user-yield & idle guard."""

from __future__ import annotations

import ctypes
import logging
import math
import random
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import keyboard

from ..vision.auto_roi import TFTAutoROI

_logger = logging.getLogger(__name__)

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
try:
    _winmm = ctypes.windll.winmm
except Exception:
    _winmm = None


class _HighResTimer:
    """Temporarily requests 1ms Windows multimedia timer resolution so smooth mouse loops run at ~90-100Hz without 15.6ms stutter."""

    def __enter__(self) -> "_HighResTimer":
        self._active = False
        if _winmm is not None:
            try:
                if int(_winmm.timeBeginPeriod(1)) == 0:
                    self._active = True
            except Exception:
                self._active = False
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._active and _winmm is not None:
            try:
                _winmm.timeEndPeriod(1)
            except Exception:
                pass
        self._active = False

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
        self._activity_lock = threading.Lock()
        self._compound_op_depth: int = 0
        self._last_uipi_warn_ts: float = -1e9
        self._last_bot_cursor: Optional[Tuple[int, int]] = None
        self._last_observed_cursor: Optional[Tuple[int, int]] = None
        self._last_user_move_ts: float = 0.0
        init_tick = get_last_input_tick()
        self._init_input_tick: int = init_tick
        self._last_seen_input_tick: int = init_tick
        self._last_bot_input_tick: int = 0
        self._use_setcursorpos_mode: bool = False
        self._sendinput_calibrated: bool = False
        self.is_bot_moving: bool = False
        self.is_bot_dragging: bool = False
        self.is_bot_input_active: bool = False
        self.last_bot_drag_end_ts: float = 0.0
        self.abort_requested: bool = False
        self.last_bot_input_ts: float = 0.0
        self.last_craft_consumed_slots: List[int] = []
        self.last_mirrored_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        self._rng = random.Random()

    def request_abort(self) -> None:
        """Immediately request cancellation of any active click/drag without waiting on _input_lock."""
        self.abort_requested = True

    def clear_abort(self) -> None:
        """Clear a previously raised emergency abort flag."""
        self.abort_requested = False

    def _jitter_xy(self, x: int, y: int, rx: int = 4, ry: int = 3) -> Tuple[int, int]:
        """Apply bounded Gaussian spatial jitter within [-rx, rx] x [-ry, ry] (returns exact (x, y) if radii <= 0)."""
        ix, iy = int(x), int(y)
        if rx <= 0 and ry <= 0:
            return ix, iy
        dx = 0
        dy = 0
        if rx > 0:
            dx = int(round(max(-float(rx), min(float(rx), self._rng.gauss(0.0, float(rx) * 0.45)))))
        if ry > 0:
            dy = int(round(max(-float(ry), min(float(ry), self._rng.gauss(0.0, float(ry) * 0.45)))))
        return ix + dx, iy + dy

    def _jitter_hold(self, base: float = 0.055) -> float:
        """Apply bounded natural hold-duration jitter around base (clamped to [0.038, 0.074]s)."""
        return max(0.038, min(0.074, float(base) + self._rng.gauss(0.0, 0.008)))

    def _mark_bot_input(self) -> None:
        """Record bot Win32 input timestamp under _activity_lock so GetLastInputInfo echoes are filtered out."""
        with self._activity_lock:
            self.last_bot_input_ts = time.time()
            self._last_bot_input_tick = _get_tick_count()
            lii_tick = get_last_input_tick()
            if lii_tick:
                self._last_seen_input_tick = lii_tick

    def _record_bot_cursor(self, actual: Tuple[int, int]) -> None:
        """Sync last bot & observed cursor under _activity_lock (leaf lock, never acquires _input_lock)."""
        with self._activity_lock:
            self._last_bot_cursor = actual
            self._last_observed_cursor = actual

    def _record_user_activity(self, cursor_pos: Optional[Tuple[int, int]] = None) -> None:
        """Mark human mouse/button intervention timestamp under _activity_lock."""
        with self._activity_lock:
            self._last_user_move_ts = time.time()
            if cursor_pos is not None:
                self._last_observed_cursor = cursor_pos

    def _poll_user_mouse_activity_locked(self) -> bool:
        """Internal poll assuming caller holds self._activity_lock (never blocks on _input_lock)."""
        now = time.time()
        effective_grace = self.dnd_idle_grace_s if self.dnd_mode else self.user_idle_grace_s

        # 1) Cursor movement delta (filtered against last bot cursor position & active bot glide)
        cur = get_cursor_pos()
        if not self.is_bot_moving and not self.is_bot_dragging:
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
            is_bot_echo = bool(self.is_bot_moving or self.is_bot_dragging or self.is_bot_input_active)
            if not is_bot_echo and self._last_bot_input_tick:
                delta_bot = min(
                    (last_tick - self._last_bot_input_tick) & 0xFFFFFFFF,
                    (self._last_bot_input_tick - last_tick) & 0xFFFFFFFF,
                )
                if delta_bot <= 120:
                    is_bot_echo = True
            if not is_bot_echo:
                self._last_user_move_ts = now

        # 3) Active mouse button hold (LMB, RMB, MMB) extends DND grace once any human input occurred since init
        if (
            not self.is_bot_dragging
            and not self.is_bot_input_active
            and is_any_mouse_button_held()
            and (self._last_user_move_ts > 0.0 or has_new_input_since_init)
        ):
            self._last_user_move_ts = now
            return True

        if self._last_user_move_ts <= 0.0:
            return False
        return (now - self._last_user_move_ts) < effective_grace

    def poll_user_mouse_activity(self) -> bool:
        """Detect external human activity (LMB/RMB/MMB, cursor delta, keyboard/scroll via GetLastInputInfo) with 120ms bot-echo filter (lock-decoupled from _input_lock)."""
        with self._activity_lock:
            return self._poll_user_mouse_activity_locked()

    def is_user_busy(self) -> bool:
        with self._activity_lock:
            if is_any_mouse_button_held() and not self.is_bot_dragging and not self.is_bot_input_active:
                self._last_user_move_ts = time.time()
                return True
            return self._poll_user_mouse_activity_locked()

    def can_act(
        self,
        require_foreground: bool = True,
        check_idle: bool = False,
        allow_dnd: bool = False,
    ) -> bool:
        if self.safe_mode or self.abort_requested:
            return False
        with self._activity_lock:
            if is_any_mouse_button_held() and not self.is_bot_dragging and not self.is_bot_input_active:
                self._last_user_move_ts = time.time()
                return False
            if (check_idle or (self.dnd_mode and not allow_dnd)) and self._poll_user_mouse_activity_locked():
                return False
        if require_foreground and not self.roi.is_tft_foreground():
            return False
        return True

    def _cursor_at(self, target_xy: Tuple[int, int], tol_px: float = 14.0) -> bool:
        """Return True if the live Win32 cursor is still within tol_px Euclidean distance of target_xy."""
        cur = get_cursor_pos()
        return math.hypot(cur[0] - target_xy[0], cur[1] - target_xy[1]) <= tol_px

    @staticmethod
    def _min_jerk_ease(u: float, gamma: float = 0.92) -> float:
        """Biomechanical minimum-jerk easing (slow start -> faster cruise -> gentle precise deceleration)."""
        uc = max(0.0, min(1.0, float(u)))
        ug = uc ** max(0.55, min(1.55, float(gamma)))
        return ug * ug * ug * (10.0 + ug * (-15.0 + 6.0 * ug))

    @staticmethod
    def compute_human_move_duration(
        dist_px: float,
        scale: float = 1.0,
        speed_mult: float = 1.0,
        min_duration_s: float = 0.0,
        rng: Optional[random.Random] = None,
        min_floor_s: float = 0.0,
    ) -> float:
        """Compute natural Fitts-law travel duration with organic fast/slow tempo variation (never robotic or instant)."""
        sc = max(0.5, float(scale or 1.0))
        norm_dist = max(0.0, float(dist_px)) / sc
        if norm_dist <= 3.0:
            return 0.0
        r = rng or random
        # Smooth Fitts curve: ~0.20s for 80px, ~0.34s for 350px, ~0.52s for 900px, ~0.62s for 1300px
        base_s = 0.115 + 0.00022 * norm_dist + 0.070 * math.log1p(norm_dist / 42.0)
        # Organic per-move fast/slow tempo variation
        tempo_jitter = r.uniform(0.80, 1.26)
        if min_floor_s > 0.0:
            sm = max(0.32, float(speed_mult))
            floor_s = float(min_floor_s)
        else:
            sm = max(0.45, float(speed_mult))
            floor_s = 0.11 * max(0.60, sm)
        dur = base_s * sm * tempo_jitter
        dur = max(floor_s, min(0.88, dur))
        if min_duration_s > 0.0:
            dur = max(dur, float(min_duration_s) * r.uniform(0.92, 1.18))
        return float(dur)

    @classmethod
    def build_human_trajectory(
        cls,
        start_xy: Tuple[int, int],
        end_xy: Tuple[int, int],
        duration_s: float,
        scale: float = 1.0,
        arc_scale: float = 1.0,
        rng: Optional[random.Random] = None,
    ) -> List[Tuple[int, int, float]]:
        """Generate a continuous cubic-Bezier minimum-jerk trajectory [(x, y, t_elapsed_s), ...] with variable fast/slow velocity."""
        x0, y0 = int(start_xy[0]), int(start_xy[1])
        x3, y3 = int(end_xy[0]), int(end_xy[1])
        dx = float(x3 - x0)
        dy = float(y3 - y0)
        dist = math.hypot(dx, dy)
        sc = max(0.5, float(scale or 1.0))
        if dist <= 2.0 or duration_s <= 0.0:
            return [(x3, y3, max(0.0, float(duration_s)))]

        r = rng or random
        # Enough steps so cursor glides at ~90-100Hz and max_step stays bounded even on 2500px multi-monitor moves
        n_steps = min(
            220,
            max(
                14,
                int(round(duration_s / 0.0105)),
                int(math.ceil(dist / max(10.0, 15.0 * sc))),
            ),
        )

        # Gentle natural hand arc perpendicular to travel vector
        nx = -dy / dist
        ny = dx / dist
        side = -1.0 if r.random() < 0.5 else 1.0
        arc_mag = min(dist * r.uniform(0.035, 0.125), 48.0 * sc) * max(0.0, float(arc_scale)) * side
        t1 = r.uniform(0.24, 0.38)
        t2 = r.uniform(0.64, 0.80)
        p1x = x0 + dx * t1 + nx * arc_mag
        p1y = y0 + dy * t1 + ny * arc_mag
        p2x = x0 + dx * t2 + nx * arc_mag * r.uniform(0.35, 0.85)
        p2y = y0 + dy * t2 + ny * arc_mag * r.uniform(0.35, 0.85)

        # Asymmetric gamma (<1.0 accelerates cleanly early, spends more time braking smoothly into target)
        gamma = r.uniform(0.82, 1.06)
        wobble_freq = r.uniform(1.5, 3.2)
        wobble_phase = r.uniform(0.0, math.tau)
        wobble_amp = min(2.2 * sc, dist * 0.008) * max(0.0, float(arc_scale))

        # Slight per-step dt micro-variation normalized to exact total duration_s
        raw_weights = [r.uniform(0.86, 1.14) for _ in range(n_steps)]
        w_sum = sum(raw_weights) or 1.0
        t_acc = 0.0
        pts: List[Tuple[int, int, float]] = []
        for i in range(1, n_steps + 1):
            t_acc += (raw_weights[i - 1] / w_sum) * duration_s
            if i == n_steps:
                pts.append((x3, y3, duration_s))
                break
            u = i / n_steps
            s = cls._min_jerk_ease(u, gamma=gamma)
            oms = 1.0 - s
            bx = (oms * oms * oms) * x0 + 3.0 * (oms * oms) * s * p1x + 3.0 * oms * (s * s) * p2x + (s * s * s) * x3
            by = (oms * oms * oms) * y0 + 3.0 * (oms * oms) * s * p1y + 3.0 * oms * (s * s) * p2y + (s * s * s) * y3
            # Tiny organic hand micro-tremor that vanishes smoothly at endpoints
            env = math.sin(math.pi * u)
            wob = math.sin(u * math.tau * wobble_freq + wobble_phase) * wobble_amp * env
            ix = int(round(bx + nx * wob))
            iy = int(round(by + ny * wob))
            pts.append((ix, iy, t_acc))
        return pts

    def _move_cursor_sendinput(
        self,
        x: int,
        y: int,
        clamp: bool = True,
        verify_exact: bool = True,
    ) -> Tuple[int, int]:
        """Emit a single Win32 cursor step via SendInput (VIRTUALDESK absolute) with mixed-DPI SetCursorPos latch & UE5 hit-test wake."""
        with self._input_lock:
            cx, cy = self.roi.clamp_point(x, y) if clamp else (int(x), int(y))
            try:
                vx = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
                vy = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
                vw = max(1, int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)))
                vh = max(1, int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)))
                if not clamp:
                    cx = max(vx, min(vx + vw - 1, cx))
                    cy = max(vy, min(vy + vh - 1, cy))
                if self._use_setcursorpos_mode:
                    user32.SetCursorPos(cx, cy)
                    _send_mouse_flag(MOUSEEVENTF_MOVE)
                    self._mark_bot_input()
                    actual = get_cursor_pos()
                else:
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
                    need_check = verify_exact or (not self._sendinput_calibrated) or (sent != 1)
                    if need_check:
                        if not self._sendinput_calibrated:
                            time.sleep(0.002)
                        actual = get_cursor_pos()
                        err_px = math.hypot(actual[0] - cx, actual[1] - cy)
                        if sent == 1 and not self._sendinput_calibrated:
                            if err_px > 12.0:
                                self._use_setcursorpos_mode = True
                            self._sendinput_calibrated = True
                        if sent != 1 or (verify_exact and err_px > 5.0):
                            if sent != 1:
                                now_warn = time.monotonic()
                                if (now_warn - self._last_uipi_warn_ts) >= 30.0:
                                    self._last_uipi_warn_ts = now_warn
                                    _logger.warning(
                                        "[Controller] SendInput returned %s (potential UIPI block — check admin/elevation match with TFT); falling back to SetCursorPos.",
                                        sent,
                                    )
                            user32.SetCursorPos(cx, cy)
                            _send_mouse_flag(MOUSEEVENTF_MOVE)
                            self._mark_bot_input()
                            actual = get_cursor_pos()
                    else:
                        actual = (cx, cy)
            except Exception:
                user32.SetCursorPos(cx, cy)
                try:
                    _send_mouse_flag(MOUSEEVENTF_MOVE)
                except Exception:
                    pass
                self._mark_bot_input()
                actual = get_cursor_pos()
            self._record_bot_cursor(actual)
            return actual

    def _set_cursor(self, x: int, y: int) -> Tuple[int, int]:
        return self._move_cursor_sendinput(x, y, clamp=True, verify_exact=True)

    def _smooth_move_to(
        self,
        target_xy: Tuple[int, int],
        clamp: bool = True,
        speed_mult: float = 1.0,
        min_duration_s: float = 0.0,
        arc_scale: float = 1.0,
        allow_lmb_held: bool = False,
        require_foreground: bool = True,
        min_floor_s: float = 0.0,
    ) -> Tuple[bool, bool, bool]:
        """Glide cursor smoothly from live position to target_xy (ZERO teleport) with variable fast/slow speed & human-wrench abort.

        Returns (ok, aborted_by_wrench, aborted_by_request).
        """
        with self._input_lock:
            if self.safe_mode:
                return False, False, False
            if self.abort_requested:
                return False, False, True
            if not allow_lmb_held and is_any_mouse_button_held():
                self._record_user_activity()
                return False, False, False
            if require_foreground and not self.roi.is_tft_foreground():
                return False, False, False

            sc = float(self.roi.last_window.get("scale") or 1.0)
            dst_x, dst_y = self.roi.clamp_point(target_xy[0], target_xy[1]) if clamp else (int(target_xy[0]), int(target_xy[1]))
            start_x, start_y = get_cursor_pos()
            dist = math.hypot(dst_x - start_x, dst_y - start_y)

            # Determine whether intermediate points should clamp to TFT window:
            # ONLY clamp midpoints if start is already inside TFT window; otherwise glide smoothly in from outside without edge-teleporting!
            win = self.roi.last_window or {}
            start_in_tft = False
            if clamp and win.get("found"):
                wl, wt = int(win.get("left", 0)), int(win.get("top", 0))
                ww, wh = int(win.get("width", 0)), int(win.get("height", 0))
                start_in_tft = (wl <= start_x <= wl + ww) and (wt <= start_y <= wt + wh)
            clamp_midpoints = bool(clamp and start_in_tft)

            duration_s = self.compute_human_move_duration(
                dist_px=dist,
                scale=sc,
                speed_mult=speed_mult,
                min_duration_s=min_duration_s,
                rng=self._rng,
                min_floor_s=min_floor_s,
            )
            if dist <= 3.0 * sc and min_duration_s <= 0.0:
                actual_near = self._move_cursor_sendinput(dst_x, dst_y, clamp=clamp, verify_exact=True)
                self._record_bot_cursor(actual_near)
                return True, False, False

            traj_min_dur = float(min_floor_s) if min_floor_s > 0.0 else 0.06
            traj = self.build_human_trajectory(
                (start_x, start_y),
                (dst_x, dst_y),
                duration_s=max(duration_s, traj_min_dur),
                scale=sc,
                arc_scale=arc_scale,
                rng=self._rng,
            )
            step_thresh = 28.0 * sc
            cum_thresh = 40.0 * sc
            drift_noise = 10.0 * sc
            cum_drift = 0.0
            recent_expected: List[Tuple[int, int]] = [(start_x, start_y)]
            prev_step_px = 0.0
            prev_bot_moving = self.is_bot_moving
            self.is_bot_moving = True
            t0 = time.perf_counter()
            try:
                with _HighResTimer():
                    n_pts = len(traj)
                    for idx, (ix, iy, t_target) in enumerate(traj):
                        if self.abort_requested:
                            return False, False, True
                        if self.safe_mode or (require_foreground and not self.roi.is_tft_foreground()):
                            return False, False, False
                        if not allow_lmb_held and is_any_mouse_button_held():
                            self._record_user_activity()
                            return False, False, False
                        # Abort immediately if user pulls/wrenches mouse away mid-glide (tolerate up to 2-tick OS SendInput lag)
                        cur_actual = get_cursor_pos()
                        step_drift = min(
                            math.hypot(cur_actual[0] - ex[0], cur_actual[1] - ex[1])
                            for ex in recent_expected
                        )
                        eff_step_thresh = max(step_thresh, prev_step_px * 1.45 + 12.0 * sc)
                        if step_drift > drift_noise:
                            cum_drift += step_drift
                        if step_drift > eff_step_thresh or cum_drift > cum_thresh:
                            self._record_user_activity(cur_actual)
                            return False, True, False

                        is_last = idx == (n_pts - 1)
                        step_clamp = clamp if is_last else clamp_midpoints
                        actual_step = self._move_cursor_sendinput(
                            ix,
                            iy,
                            clamp=step_clamp,
                            verify_exact=is_last,
                        )
                        self._record_bot_cursor(actual_step)
                        last_exp = recent_expected[-1]
                        prev_step_px = math.hypot(
                            actual_step[0] - last_exp[0],
                            actual_step[1] - last_exp[1],
                        )
                        recent_expected.append(actual_step)
                        if len(recent_expected) > 3:
                            del recent_expected[:-3]
                        rem = t_target - (time.perf_counter() - t0)
                        if rem > 0.0015:
                            time.sleep(rem)
                        elif not is_last:
                            time.sleep(0.002)
                return True, False, False
            finally:
                self.is_bot_moving = prev_bot_moving

    def move_to(
        self,
        x: int,
        y: int,
        require_foreground: bool = True,
        speed_mult: float = 1.0,
    ) -> bool:
        with self._input_lock:
            ok, _, _ = self._smooth_move_to(
                (x, y),
                clamp=True,
                speed_mult=speed_mult,
                require_foreground=require_foreground,
            )
            return ok

    def left_click(
        self,
        x: int,
        y: int,
        hold_s: float = 0.055,
        restore_cursor: bool = False,
        pre_settle_s: float = 0.055,
        require_foreground: bool = True,
        speed_mult: float = 1.0,
    ) -> bool:
        with self._input_lock:
            if self.safe_mode or self.abort_requested:
                return False
            if self.dnd_mode and self._compound_op_depth == 0 and self.is_user_busy():
                return False
            if is_any_mouse_button_held():
                self._record_user_activity()
                return False
            if require_foreground and not self.roi.is_tft_foreground():
                return False
            sc = float(self.roi.last_window.get("scale") or 1.0)
            target_xy = self.roi.clamp_point(x, y)
            prev = get_cursor_pos() if restore_cursor else None
            moved, _, _ = self._smooth_move_to(
                target_xy,
                clamp=True,
                speed_mult=speed_mult,
                require_foreground=require_foreground,
            )
            if not moved:
                return False
            time.sleep(max(0.025, pre_settle_s * self._rng.uniform(0.85, 1.25)))
            if (
                self.safe_mode
                or self.abort_requested
                or is_any_mouse_button_held()
                or (require_foreground and not self.roi.is_tft_foreground())
            ):
                if is_any_mouse_button_held():
                    self._record_user_activity()
                return False
            if not self._cursor_at(target_xy, tol_px=14.0 * sc):
                self._record_user_activity(get_cursor_pos())
                return False
            self.is_bot_input_active = True
            self._mark_bot_input()
            mouse_down_sent = False
            try:
                if not _send_mouse_flag(MOUSEEVENTF_LEFTDOWN):
                    return False
                mouse_down_sent = True
                self._mark_bot_input()
                time.sleep(max(0.030, hold_s * self._rng.uniform(0.85, 1.22)))
            finally:
                if mouse_down_sent:
                    _send_mouse_flag(MOUSEEVENTF_LEFTUP)
                self._mark_bot_input()
                self.is_bot_input_active = False
            if prev is not None and not self.safe_mode and not self.abort_requested and not is_any_mouse_button_held():
                time.sleep(self._rng.uniform(0.025, 0.045))
                self._smooth_move_to(
                    prev,
                    clamp=False,
                    speed_mult=0.90,
                    require_foreground=require_foreground,
                )
            return True

    def right_click(
        self,
        x: int,
        y: int,
        hold_s: float = 0.055,
        require_foreground: bool = True,
        speed_mult: float = 1.0,
        pre_settle_s: float = 0.055,
        carousel_fast: bool = False,
    ) -> bool:
        with self._input_lock:
            if self.safe_mode or self.abort_requested:
                return False
            if self.dnd_mode and self._compound_op_depth == 0 and self.is_user_busy():
                return False
            if is_any_mouse_button_held():
                self._record_user_activity()
                return False
            if require_foreground and not self.roi.is_tft_foreground():
                return False
            sc = float(self.roi.last_window.get("scale") or 1.0)
            target_xy = self.roi.clamp_point(x, y)
            moved, _, _ = self._smooth_move_to(
                target_xy,
                clamp=True,
                speed_mult=speed_mult,
                require_foreground=require_foreground,
                min_floor_s=0.045 if carousel_fast else 0.0,
            )
            if not moved:
                return False
            if pre_settle_s > 0.0:
                if carousel_fast:
                    time.sleep(
                        self._rng.uniform(
                            max(0.007, pre_settle_s * 0.70),
                            max(0.013, pre_settle_s * 1.30),
                        )
                    )
                else:
                    time.sleep(
                        self._rng.uniform(
                            max(0.014, pre_settle_s * 0.72),
                            max(0.022, pre_settle_s * 1.24),
                        )
                    )
            if (
                self.safe_mode
                or self.abort_requested
                or is_any_mouse_button_held()
                or (require_foreground and not self.roi.is_tft_foreground())
            ):
                if is_any_mouse_button_held():
                    self._record_user_activity()
                return False
            if not self._cursor_at(target_xy, tol_px=14.0 * sc):
                self._record_user_activity(get_cursor_pos())
                return False
            self.is_bot_input_active = True
            self._mark_bot_input()
            mouse_down_sent = False
            hold_floor = 0.018 if carousel_fast else 0.030
            try:
                if not _send_mouse_flag(MOUSEEVENTF_RIGHTDOWN):
                    return False
                mouse_down_sent = True
                self._mark_bot_input()
                time.sleep(max(hold_floor, hold_s * self._rng.uniform(0.85, 1.22)))
            finally:
                if mouse_down_sent:
                    _send_mouse_flag(MOUSEEVENTF_RIGHTUP)
                self._mark_bot_input()
                self.is_bot_input_active = False
            return True

    def drag_ue5(
        self,
        src_xy: Tuple[int, int],
        dst_xy: Tuple[int, int],
        steps: int = 16,
        duration_s: float = 0.28,
        arrival_hold_s: float = 0.080,
        require_foreground: bool = True,
        speed_mult: float = 1.0,
    ) -> bool:
        """Zero-teleport UE5-tuned human drag-and-drop: glides smoothly to src_xy, then drags along curved minimum-jerk trajectory to dst_xy."""
        _ = steps  # step count is dynamically derived from distance + high-res 100Hz pacing
        with self._input_lock:
            if self.safe_mode or self.abort_requested:
                return False
            if self.dnd_mode and self._compound_op_depth == 0 and self.is_user_busy():
                return False
            if is_any_mouse_button_held():
                self._record_user_activity()
                return False
            if require_foreground and not self.roi.is_tft_foreground():
                return False
            sc = float(self.roi.last_window.get("scale") or 1.0)
            target_src = self.roi.clamp_point(*src_xy)
            sx, sy = target_src
            dx, dy = self.roi.clamp_point(*dst_xy)

            # Phase 1: glide smoothly from current cursor position to pickup point (NO teleport!)
            moved_src, _, _ = self._smooth_move_to(
                target_src,
                clamp=True,
                speed_mult=max(0.85, float(speed_mult) * 0.96),
                require_foreground=require_foreground,
            )
            if not moved_src:
                return False
            time.sleep(self._rng.uniform(0.045, 0.068))
            if (
                self.safe_mode
                or self.abort_requested
                or is_any_mouse_button_held()
                or (require_foreground and not self.roi.is_tft_foreground())
            ):
                if is_any_mouse_button_held():
                    self._record_user_activity()
                return False
            if not self._cursor_at((sx, sy), tol_px=14.0 * sc):
                self._record_user_activity(get_cursor_pos())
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
                time.sleep(self._rng.uniform(0.048, 0.068))
                if self.abort_requested:
                    aborted_by_request = True
                    return False

                # Phase 2: curved minimum-jerk drag from src -> dst with natural fast/slow speed profile
                drag_ok, aborted_by_wrench, aborted_by_request = self._smooth_move_to(
                    (dx, dy),
                    clamp=True,
                    speed_mult=max(0.85, float(speed_mult) * 1.05),
                    min_duration_s=max(0.22, float(duration_s)),
                    arc_scale=0.80,
                    allow_lmb_held=True,
                    require_foreground=require_foreground,
                )
                if not drag_ok:
                    return False

                time.sleep(max(0.050, arrival_hold_s * self._rng.uniform(0.90, 1.18)))
                if self.abort_requested:
                    aborted_by_request = True
                    return False
                if self.safe_mode or (require_foreground and not self.roi.is_tft_foreground()):
                    return False
                if not self._cursor_at((dx, dy), tol_px=28.0 * sc):
                    self._record_user_activity(get_cursor_pos())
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
            if self.dnd_mode and self._compound_op_depth == 0 and self.is_user_busy():
                return False
            if is_any_mouse_button_held():
                self._record_user_activity()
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
            hold_s = self._jitter_hold(0.055)
            self.is_bot_input_active = True
            self._mark_bot_input()
            try:
                if vk:
                    try:
                        return bool(_send_vk_scancode_key(vk, sc, hold_s=hold_s))
                    except Exception:
                        return False
                if sc:
                    try:
                        return bool(_send_scancode_key(sc, hold_s=hold_s))
                    except Exception:
                        return False
                try:
                    keyboard.press_and_release(key)
                    return True
                except Exception:
                    return False
            finally:
                self._mark_bot_input()
                self.is_bot_input_active = False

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
        jx, jy = self._jitter_xy(r[0] + r[2] // 2, r[1] + r[3] // 2, 6, 4)
        return self.left_click(
            jx,
            jy,
            hold_s=0.055,
            restore_cursor=restore_cursor,
            speed_mult=0.95,
        )

    def press_roll(self, btn_xy: Optional[Tuple[int, int]] = None) -> bool:
        if btn_xy is not None:
            jx, jy = self._jitter_xy(btn_xy[0], btn_xy[1], 5, 3)
            return self.left_click(jx, jy, hold_s=0.055, restore_cursor=False, speed_mult=0.92)
        return self.press_key("d")

    def press_roll_or_click(self, roll_btn_xy: Optional[Tuple[int, int]] = None) -> bool:
        if roll_btn_xy is not None:
            jx, jy = self._jitter_xy(roll_btn_xy[0], roll_btn_xy[1], 5, 3)
            return self.left_click(jx, jy, hold_s=0.055, restore_cursor=False, speed_mult=0.92)
        return self.press_key("d")

    def press_buy_xp(self, btn_xy: Optional[Tuple[int, int]] = None) -> bool:
        if btn_xy is not None:
            jx, jy = self._jitter_xy(btn_xy[0], btn_xy[1], 5, 3)
            return self.left_click(jx, jy, hold_s=0.055, restore_cursor=False, speed_mult=0.92)
        return self.press_key("f")

    def press_buy_xp_or_click(self, xp_btn_xy: Optional[Tuple[int, int]] = None) -> bool:
        if xp_btn_xy is not None:
            jx, jy = self._jitter_xy(xp_btn_xy[0], xp_btn_xy[1], 5, 3)
            return self.left_click(jx, jy, hold_s=0.055, restore_cursor=False, speed_mult=0.92)
        return self.press_key("f")

    def toggle_shop_lock(self, lock_xy: Tuple[int, int]) -> bool:
        return self.left_click(lock_xy[0], lock_xy[1], hold_s=0.055, restore_cursor=True, speed_mult=1.05)

    def _infer_torso_offset_ref(self, unit_xy: Tuple[int, int], for_grab: bool = False) -> float:
        """Infer perspective-aware vertical torso/grab offset (in 1080p ref px) from unit_xy[1] vs board rows & bench."""
        row_offsets = (16.0, 13.0, 10.0, 6.0) if for_grab else (18.0, 14.0, 10.0, 6.0)
        bench_offset = 8.0
        win = self.roi.last_window or {}
        board_hexes = win.get("board_hexes") or {}
        bench_slots = win.get("bench_slots") or []
        uy = float(unit_xy[1])
        cands: List[Tuple[float, float]] = []
        if board_hexes:
            for r in range(4):
                ys = [float(board_hexes[(r, c)][1]) for c in range(7) if (r, c) in board_hexes]
                if ys:
                    row_y = sum(ys) / len(ys)
                    cands.append((abs(uy - row_y), row_offsets[r]))
        if bench_slots:
            b_ys = [float(pt[1]) for pt in bench_slots if pt and len(pt) >= 2]
            if b_ys:
                bench_y = sum(b_ys) / len(b_ys)
                cands.append((abs(uy - bench_y), bench_offset))
        if not cands:
            return 14.0
        cands.sort(key=lambda item: item[0])
        return float(cands[0][1])

    def sell_at_point(self, xy: Tuple[int, int], torso_offset_ref: Optional[float] = None) -> bool:
        with self._input_lock:
            if self.abort_requested or not self.can_act():
                return False
            sc = float(self.roi.last_window.get("scale") or 1.0)
            off_ref = (
                float(torso_offset_ref)
                if torso_offset_ref is not None
                else self._infer_torso_offset_ref(xy, for_grab=False)
            )
            torso_xy = (int(xy[0]), int(round(xy[1] - off_ref * sc)))
            target_xy = self.roi.clamp_point(torso_xy[0], torso_xy[1])
            moved, _, _ = self._smooth_move_to(
                target_xy,
                clamp=True,
                speed_mult=0.98,
                require_foreground=True,
            )
            if not moved:
                return False
            time.sleep(self._rng.uniform(0.065, 0.095))
            if (
                self.safe_mode
                or self.abort_requested
                or is_any_mouse_button_held()
                or not self.roi.is_tft_foreground()
            ):
                if is_any_mouse_button_held():
                    self._record_user_activity()
                return False
            if not self._cursor_at(target_xy, tol_px=14.0 * sc):
                self._record_user_activity(get_cursor_pos())
                return False
            self._compound_op_depth += 1
            try:
                return self.press_key("e")
            finally:
                self._compound_op_depth = max(0, self._compound_op_depth - 1)

    def deploy_bench_to_board(self, bench_xy: Tuple[int, int], hex_xy: Tuple[int, int]) -> bool:
        sc = float(self.roi.last_window.get("scale") or 1.0)
        off_ref = self._infer_torso_offset_ref(bench_xy, for_grab=True)
        grab_xy = self._jitter_xy(int(bench_xy[0]), int(round(bench_xy[1] - off_ref * sc)), 3, 2)
        drop_xy = self._jitter_xy(int(hex_xy[0]), int(hex_xy[1]), 3, 2)
        return self.drag_ue5(grab_xy, drop_xy, duration_s=0.30, arrival_hold_s=0.090, speed_mult=1.02)

    def bench_from_board(self, hex_xy: Tuple[int, int], bench_xy: Tuple[int, int]) -> bool:
        sc = float(self.roi.last_window.get("scale") or 1.0)
        off_ref = self._infer_torso_offset_ref(hex_xy, for_grab=True)
        grab_xy = self._jitter_xy(int(hex_xy[0]), int(round(hex_xy[1] - off_ref * sc)), 3, 2)
        drop_xy = self._jitter_xy(int(bench_xy[0]), int(bench_xy[1]), 3, 2)
        return self.drag_ue5(grab_xy, drop_xy, duration_s=0.30, arrival_hold_s=0.090, speed_mult=1.02)

    def swap_board_units(self, src_xy: Tuple[int, int], dst_xy: Tuple[int, int]) -> bool:
        sc = float(self.roi.last_window.get("scale") or 1.0)
        off_ref = self._infer_torso_offset_ref(src_xy, for_grab=True)
        grab_xy = self._jitter_xy(int(src_xy[0]), int(round(src_xy[1] - off_ref * sc)), 3, 2)
        drop_xy = self._jitter_xy(int(dst_xy[0]), int(dst_xy[1]), 3, 2)
        return self.drag_ue5(grab_xy, drop_xy, duration_s=0.32, arrival_hold_s=0.095, speed_mult=1.04)

    def equip_item_to_unit(
        self,
        item_xy: Tuple[int, int],
        unit_xy: Tuple[int, int],
        torso_offset_ref: Optional[float] = None,
    ) -> bool:
        """Drag item/consumable (Remover, Reforger, Duplicator, Component, Completed) onto row-aware unit torso."""
        sc = float(self.roi.last_window.get("scale") or 1.0)
        off_ref = (
            float(torso_offset_ref)
            if torso_offset_ref is not None
            else self._infer_torso_offset_ref(unit_xy, for_grab=False)
        )
        src_xy = self._jitter_xy(int(item_xy[0]), int(item_xy[1]), 3, 2)
        torso_xy = self._jitter_xy(int(unit_xy[0]), int(round(unit_xy[1] - off_ref * sc)), 3, 2)
        return self.drag_ue5(src_xy, torso_xy, duration_s=0.29, arrival_hold_s=0.085, speed_mult=1.02)

    def craft_item_pair_on_unit(
        self,
        slot_a_idx: int,
        slot_b_idx: int,
        item_centers: List[Tuple[int, int]],
        unit_xy: Tuple[int, int],
        verify_first_drag_fn: Optional[Callable[[], bool]] = None,
        torso_offset_ref: Optional[float] = None,
    ) -> bool:
        """Drag 2 components in DESCENDING slot index order with optional mid-craft Drag #1 fast-fail check!"""
        with self._input_lock:
            self.last_craft_consumed_slots = []
            hi, lo = max(slot_a_idx, slot_b_idx), min(slot_a_idx, slot_b_idx)
            if hi >= len(item_centers) or lo < 0 or hi == lo:
                return False
            if not self.can_act():
                return False
            self._compound_op_depth += 1
            try:
                try:
                    ok1 = self.equip_item_to_unit(item_centers[hi], unit_xy, torso_offset_ref=torso_offset_ref)
                except TypeError:
                    ok1 = self.equip_item_to_unit(item_centers[hi], unit_xy)
            finally:
                self._compound_op_depth = max(0, self._compound_op_depth - 1)
            if not ok1:
                return False
            self.last_craft_consumed_slots.append(hi)
            if callable(verify_first_drag_fn):
                time.sleep(0.10)
                try:
                    first_ok = bool(verify_first_drag_fn())
                except Exception:
                    first_ok = True
                if not first_ok:
                    if self.last_craft_consumed_slots and self.last_craft_consumed_slots[-1] == hi:
                        self.last_craft_consumed_slots.pop()
                    return False
                time.sleep(self._rng.uniform(0.10, 0.18))
            else:
                time.sleep(self._rng.uniform(0.20, 0.28))
            if not self.can_act():
                return False
            self._compound_op_depth += 1
            try:
                try:
                    ok2 = self.equip_item_to_unit(item_centers[lo], unit_xy, torso_offset_ref=torso_offset_ref)
                except TypeError:
                    ok2 = self.equip_item_to_unit(item_centers[lo], unit_xy)
            finally:
                self._compound_op_depth = max(0, self._compound_op_depth - 1)
            if ok2:
                self.last_craft_consumed_slots.append(lo)
            return ok2

    def open_anvil_slot(self, item_xy: Tuple[int, int], arena_center_xy: Tuple[int, int]) -> bool:
        """Drag an Item/Component Anvil onto arena center to pop open the Armory picker."""
        return self.drag_ue5(item_xy, arena_center_xy, duration_s=0.29, arrival_hold_s=0.085, speed_mult=1.02)

    def pick_armory_slot(self, armory_xy: Tuple[int, int]) -> bool:
        jx, jy = self._jitter_xy(armory_xy[0], armory_xy[1], 6, 4)
        return self.left_click(jx, jy, hold_s=0.055, speed_mult=1.05)

    def pick_augment(self, click_xy: Tuple[int, int]) -> bool:
        jx, jy = self._jitter_xy(click_xy[0], click_xy[1], 6, 4)
        return self.left_click(jx, jy, hold_s=0.055, speed_mult=1.05)

    def reroll_augment(self, reroll_xy: Tuple[int, int]) -> bool:
        jx, jy = self._jitter_xy(reroll_xy[0], reroll_xy[1], 6, 4)
        return self.left_click(jx, jy, hold_s=0.055, speed_mult=1.02)

    def inspect_unit_at(self, unit_xy: Tuple[int, int], torso_offset_ref: Optional[float] = None) -> bool:
        sc = float(self.roi.last_window.get("scale") or 1.0)
        off_ref = (
            float(torso_offset_ref)
            if torso_offset_ref is not None
            else self._infer_torso_offset_ref(unit_xy, for_grab=False)
        )
        return self.right_click(
            int(unit_xy[0]),
            int(round(unit_xy[1] - off_ref * sc)),
            hold_s=0.055,
            speed_mult=0.95,
        )

    def close_inspect_panel(self, blank_top_left_xy: Tuple[int, int]) -> bool:
        """Left-click neutral top-left sky area to dismiss Inspect without moving Tactician."""
        return self.left_click(blank_top_left_xy[0], blank_top_left_xy[1], hold_s=0.045, restore_cursor=True, speed_mult=0.95)

    def park_cursor_safe(self, win: Optional[Dict[str, Any]] = None) -> bool:
        """Zero-teleport humanized glide to neutral top-left-center arena margin (NO click) to dismiss UE 5.7 hover tooltips."""
        if self.safe_mode or self.abort_requested:
            return False
        try:
            if not self.can_act(allow_dnd=False):
                return False
        except TypeError:
            if not self.can_act():
                return False
        with self._input_lock:
            w = win if (isinstance(win, dict) and win.get("found")) else (self.roi.last_window or {})
            if not isinstance(w, dict) or not w.get("found"):
                return False
            wl = int(w.get("left", 0))
            wt = int(w.get("top", 0))
            ww = int(w.get("width", 0))
            wh = int(w.get("height", 0))
            if ww <= 0 or wh <= 0:
                return False
            sc = max(0.35, float(w.get("scale") or (wh / 1080.0) or 1.0))
            raw_pt = w.get("safe_park_pt")
            if raw_pt and isinstance(raw_pt, (tuple, list)) and len(raw_pt) >= 2:
                px, py = int(round(raw_pt[0])), int(round(raw_pt[1]))
            else:
                px = wl + int(round(320.0 * sc))
                py = wt + int(round(58.0 * sc))
            cur_x, cur_y = get_cursor_pos()
            if math.hypot(cur_x - px, cur_y - py) <= 45.0:
                return True
            jx = self._rng.randint(-10, 10)
            jy = self._rng.randint(-6, 6)
            tx = max(wl + 2, min(wl + ww - 2, px + jx))
            ty = max(wt + 2, min(wt + wh - 2, py + jy))
            ok, _, _ = self._smooth_move_to(
                (tx, ty),
                clamp=True,
                speed_mult=0.65,
                arc_scale=0.65,
                require_foreground=True,
            )
            return ok

    def carousel_move_to(self, wp_xy: Tuple[int, int]) -> bool:
        return self.right_click(
            wp_xy[0],
            wp_xy[1],
            hold_s=0.022,
            pre_settle_s=0.010,
            speed_mult=0.38,
            carousel_fast=True,
        )

    def pickup_orb(self, xy: Tuple[int, int]) -> bool:
        if not self.can_act():
            return False
        return self.right_click(xy[0], xy[1], hold_s=0.050, speed_mult=0.78)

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
                self._compound_op_depth += 1
                try:
                    swapped = self.swap_board_units(src_xy, dst_xy)
                finally:
                    self._compound_op_depth = max(0, self._compound_op_depth - 1)
                if swapped:
                    handled.add((r, c))
                    handled.add(mirror_rc)
                    self.last_mirrored_pairs.append(((r, c), mirror_rc))
                    swaps += 1
                    time.sleep(self._rng.uniform(0.11, 0.17))
            return swaps
