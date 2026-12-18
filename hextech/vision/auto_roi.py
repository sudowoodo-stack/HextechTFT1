"""TFT Standalone (UE 5.7) Bottom-Center HUD + Hor+ 3D Arena DPI-aware Window Tracker & Auto-ROI Engine."""

from __future__ import annotations

import ctypes
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import psutil
import win32gui
import win32process

TFT_PROCESS_NAMES = {
    "tftclient-win64-shipping.exe",
    "tftclient.exe",
    "league of legends.exe",
}
EXCLUDED_PROCESS_NAMES = {
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "browser.exe",
    "opera.exe",
    "brave.exe",
    "obs64.exe",
    "code.exe",
    "discord.exe",
}
TFT_TITLE_HINTS = ("teamfight tactics", "đấu trường chân lý", "league of legends (tm) client", "tft")


DWMWA_CLOAKED = 14


def _is_window_cloaked(hwnd: int) -> bool:
    """Return True if HWND is DWM-cloaked (e.g. hidden on another Windows Virtual Desktop via Win+Tab)."""
    try:
        cloaked = ctypes.c_int(0)
        hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            ctypes.c_void_p(int(hwnd)),
            ctypes.c_uint(DWMWA_CLOAKED),
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return bool(cloaked.value) if hr == 0 else False
    except Exception:
        return False


def _get_primary_screen_size() -> Tuple[int, int]:
    try:
        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:
        return 1920, 1080


class TFTAutoROI:
    """Tracks TFT Standalone / LoL game window and computes all HUD & Board ROIs.

    Uses UE5 ScaleToFit Bottom-Center scaling `hud_scale = min(w/1920, h/1080)` for bottom HUD
    (Shop 5 cards, Gold, Level/XP, Streak) so 16:10 (1440x900), 16:9 (1920x1080/2560x1440), and
    21:9 (3440x1440) all align pixel-accurately, and Hor+ `board_scale = h/1080` for the 3D arena.
    """

    def __init__(self, nudge_x: int = 0, nudge_y: int = 0) -> None:
        self._lock = threading.RLock()
        self.nudge_x = int(nudge_x)
        self.nudge_y = int(nudge_y)
        self.last_window: Dict[str, Any] = {}
        self._cached_hwnd: int = 0
        self._cached_pid: int = 0
        self._cached_process: str = ""

    def set_nudge(self, dx: int, dy: int) -> None:
        with self._lock:
            self.nudge_x = int(dx)
            self.nudge_y = int(dy)

    def find_tft_window(self) -> Dict[str, Any]:
        """Locate the active TFT game window (with fast cached-HWND path) and return full ROI geometry dict."""
        found_info: Optional[Dict[str, Any]] = None

        with self._lock:
            cached_hwnd = self._cached_hwnd
            cached_pid = self._cached_pid
            cached_process = self._cached_process

        # Fast path: reuse last valid TFT-process HWND without EnumWindows + psutil scans
        if cached_hwnd:
            try:
                hwnd = cached_hwnd
                if (
                    win32gui.IsWindow(hwnd)
                    and win32gui.IsWindowVisible(hwnd)
                    and not win32gui.IsIconic(hwnd)
                    and not _is_window_cloaked(hwnd)
                ):
                    _, pid = win32process.GetWindowThreadProcessId(hwnd)
                    if not cached_pid or pid == cached_pid:
                        cl_rect = win32gui.GetClientRect(hwnd)
                        w = cl_rect[2] - cl_rect[0]
                        h = cl_rect[3] - cl_rect[1]
                        if w >= 640 and h >= 400:
                            left, top = win32gui.ClientToScreen(hwnd, (0, 0))
                            found_info = {
                                "found": True,
                                "hwnd": hwnd,
                                "process": cached_process,
                                "title": (win32gui.GetWindowText(hwnd) or "").strip(),
                                "left": int(left),
                                "top": int(top),
                                "width": int(w),
                                "height": int(h),
                            }
                if found_info is None:
                    with self._lock:
                        if self._cached_hwnd == cached_hwnd:
                            self._cached_hwnd = 0
                            self._cached_pid = 0
                            self._cached_process = ""
            except Exception:
                with self._lock:
                    if self._cached_hwnd == cached_hwnd:
                        self._cached_hwnd = 0
                        self._cached_pid = 0
                        self._cached_process = ""

        if found_info is None:
            my_pid = os.getpid()
            candidates: List[Tuple[int, int, int, Dict[str, Any]]] = []

            def _enum_cb(hwnd: int, _extra: Any) -> bool:
                if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd) or _is_window_cloaked(hwnd):
                    return True
                try:
                    _, pid = win32process.GetWindowThreadProcessId(hwnd)
                    if pid == my_pid:
                        return True
                    proc_name = ""
                    try:
                        proc_name = (psutil.Process(pid).name() or "").lower()
                    except Exception:
                        pass
                    if proc_name in EXCLUDED_PROCESS_NAMES:
                        return True
                    is_proc = proc_name in TFT_PROCESS_NAMES
                    title = (win32gui.GetWindowText(hwnd) or "").strip()
                    tl = title.lower()
                    is_title = tl in ("tft", "teamfight tactics", "đấu trường chân lý") or any(
                        h in tl for h in ("teamfight tactics", "đấu trường chân lý", "league of legends (tm) client")
                    )
                    if not (is_proc or is_title):
                        return True
                    cl_rect = win32gui.GetClientRect(hwnd)
                    w = cl_rect[2] - cl_rect[0]
                    h = cl_rect[3] - cl_rect[1]
                    if w < 640 or h < 400:
                        return True
                    left, top = win32gui.ClientToScreen(hwnd, (0, 0))
                    info = {
                        "found": True,
                        "hwnd": hwnd,
                        "process": proc_name,
                        "title": title,
                        "left": int(left),
                        "top": int(top),
                        "width": int(w),
                        "height": int(h),
                    }
                    # Strictly prioritize actual TFT game processes over title-only matches
                    priority = 1 if is_proc else 0
                    candidates.append((priority, w * h, pid, info))
                except Exception:
                    pass
                return True

            try:
                win32gui.EnumWindows(_enum_cb, None)
            except Exception:
                pass

            if candidates:
                candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
                best_prio, _, best_pid, found_info = candidates[0]
                # Never permanently cache priority==0 title-only windows (only cache actual TFT processes)
                with self._lock:
                    if best_prio > 0:
                        self._cached_hwnd = int(found_info["hwnd"])
                        self._cached_pid = int(best_pid)
                        self._cached_process = str(found_info["process"])
                    else:
                        self._cached_hwnd = 0
                        self._cached_pid = 0
                        self._cached_process = ""

        if found_info is None:
            sw, sh = _get_primary_screen_size()
            found_info = {
                "found": False,
                "hwnd": 0,
                "process": "",
                "title": "",
                "left": 0,
                "top": 0,
                "width": sw,
                "height": sh,
            }

        rois = self.compute_rois(
            found_info["left"],
            found_info["top"],
            found_info["width"],
            found_info["height"],
        )
        found_info.update(rois)
        with self._lock:
            self.last_window = found_info
        return found_info

    def is_tft_foreground(self) -> bool:
        """Return True if the foreground window is TFT/LoL (strictly by verified TFT game process)."""
        try:
            fg = win32gui.GetForegroundWindow()
            if not fg or _is_window_cloaked(fg):
                return False
            with self._lock:
                cached_hwnd = self._cached_hwnd
                cached_process = self._cached_process
                last_win = self.last_window
            if cached_hwnd and fg == cached_hwnd and cached_process in TFT_PROCESS_NAMES:
                return True
            if last_win.get("found") and fg == last_win.get("hwnd") and last_win.get("process") in TFT_PROCESS_NAMES:
                return True
            _, pid = win32process.GetWindowThreadProcessId(fg)
            pname = (psutil.Process(pid).name() or "").lower()
            if pname in TFT_PROCESS_NAMES:
                with self._lock:
                    if fg != self._cached_hwnd:
                        self._cached_hwnd = 0
                        self._cached_pid = 0
                        self._cached_process = ""
                return True
            return False
        except Exception:
            return False

    def is_app_foreground(self, app_pid: Optional[int] = None) -> bool:
        """Return True if the foreground window belongs to our own HextechTFT process (or app_pid)."""
        try:
            fg = win32gui.GetForegroundWindow()
            if not fg:
                return False
            _, pid = win32process.GetWindowThreadProcessId(fg)
            target_pid = os.getpid() if app_pid is None else int(app_pid)
            return int(pid) == target_pid
        except Exception:
            return False

    def is_tft_or_app_foreground(self, app_pid: Optional[int] = None) -> bool:
        """Return True ONLY when foreground HWND is TFT or our HextechTFT app (scoping global hotkeys)."""
        return self.is_tft_foreground() or self.is_app_foreground(app_pid=app_pid)

    def compute_rois(self, left: int, top: int, width: int, height: int) -> Dict[str, Any]:
        """Compute all UE 5.7 TFT Standalone HUD & Hor+ 3D Arena ROIs (verified on 1920x1200 & 1440x900)."""
        board_scale = height / 1080.0
        # UE 5.7 TFT Standalone scales HUD vertically by height/1080 on 16:10, 16:9, and 21:9
        # (only clamp horizontally on ultra-narrow <4:3 windows so shop bar never overflows)
        hud_scale = min(height / 1080.0, width / 1480.0)
        cx = left + width / 2.0
        bottom = top + height

        def bottom_hud_rect(dx_from_center: float, y_ref_1080: float, w_ref: float, h_ref: float) -> List[int]:
            """Anchor bottom HUD controls relative to bottom-center using UE5 ScaleToFit hud_scale."""
            dist_from_bottom = (1080.0 - y_ref_1080) * hud_scale
            return [
                int(round(cx + dx_from_center * hud_scale)),
                int(round(bottom - dist_from_bottom)),
                max(1, int(round(w_ref * hud_scale))),
                max(1, int(round(h_ref * hud_scale))),
            ]

        def top_hud_rect(dx_from_center: float, y_ref_1080: float, w_ref: float, h_ref: float) -> List[int]:
            return [
                int(round(cx + dx_from_center * hud_scale)),
                int(round(top + y_ref_1080 * hud_scale)),
                max(1, int(round(w_ref * hud_scale))),
                max(1, int(round(h_ref * hud_scale))),
            ]

        def arena_rect(dx_from_center: float, y_ref_1080: float, w_ref: float, h_ref: float) -> List[int]:
            return [
                int(round(cx + dx_from_center * board_scale)),
                int(round(top + y_ref_1080 * board_scale)),
                max(1, int(round(w_ref * board_scale))),
                max(1, int(round(h_ref * board_scale))),
            ]

        # 5-card Shop Area (verified live on TFT Standalone UE 5.7 1920x1200: x=424..1544, y=1030..1194)
        shop_rect = bottom_hud_rect(-482, 927, 1008, 148)
        slot_w = shop_rect[2] / 5.0
        pad_x = max(2, int(round(6.0 * hud_scale)))
        shop_slots = [
            [
                int(round(shop_rect[0] + i * slot_w)) + pad_x,
                shop_rect[1],
                max(1, int(round(slot_w)) - 2 * pad_x),
                shop_rect[3],
            ]
            for i in range(5)
        ]

        # Gold badge (coin + digits above center shop) + wide coin-anchor band
        gold_rect = bottom_hud_rect(-24, 880, 68, 34)
        gold_wide_rect = bottom_hud_rect(-68, 876, 120, 40)

        # Level & XP panel (left of shop header) & Streak
        level_rect = bottom_hud_rect(-684, 878, 104, 36)
        xp_rect = bottom_hud_rect(-578, 878, 72, 36)
        streak_rect = bottom_hud_rect(54, 877, 76, 38)

        # Computer-Use HUD button centers (UE 5.7 live-verified)
        xp_btn_rect = bottom_hud_rect(-684, 927, 193, 70)
        roll_btn_rect = bottom_hud_rect(-684, 1003, 193, 70)
        shop_lock_rect = bottom_hud_rect(463, 878, 63, 38)
        xp_btn_pt = (xp_btn_rect[0] + xp_btn_rect[2] // 2, xp_btn_rect[1] + xp_btn_rect[3] // 2)
        roll_btn_pt = (roll_btn_rect[0] + roll_btn_rect[2] // 2, roll_btn_rect[1] + roll_btn_rect[3] // 2)
        shop_lock_pt = (shop_lock_rect[0] + shop_lock_rect[2] // 2, shop_lock_rect[1] + shop_lock_rect[3] // 2)
        arena_center_pt = (int(round(cx)), int(round(top + 560.0 * board_scale)))
        inspect_close_pt = (int(round(left + 28.0 * hud_scale)), int(round(top + 28.0 * hud_scale)))
        # Neutral top-left-center arena margin: right of item/trait sidebar, left of stage bar, zero hover tooltips
        safe_park_pt = (left + int(round(320.0 * hud_scale)), top + int(round(58.0 * hud_scale)))

        # Stage header top-center (live-verified: '2-2'/'3-2' spans dx_ref=-205..-133, timer digits '17'/'5'/'28' span +165..+224 excl. '^')
        stage_rect = top_hud_rect(-205, 4, 76, 38)
        timer_rect = top_hud_rect(165, 4, 60, 38)

        # Board + Bench + Combat unified scan boxes
        # Combat scan starts at y_ref=68 (~76px @1920x1200) to catch 100% of enemy backline red HP bars (y=90..117)!
        board_scan_rect = arena_rect(-620, 150, 1240, 525)
        bench_scan_rect = arena_rect(-620, 652, 1240, 183)
        combat_scan_rect = arena_rect(-620, 68, 1240, 622)
        orb_scan_rect = arena_rect(-580, 95, 1160, 608)
        # Start at y_ref=62 (+48px taller upward, identical y_ref=920 bottom) so top-cage Tacticians are never clipped
        carousel_arena_rect = arena_rect(-620, 62, 1240, 858)

        board_hexes = self.compute_board_hexes(left, top, width, height)
        bench_slots = self.compute_bench_slots(left, top, width, height)
        item_slots = self.compute_item_slots(left, top, width, height)
        augment_cards = self.compute_augment_cards(left, top, width, height)
        armory_slots = self.compute_armory_slots(left, top, width, height)

        return {
            "scale": board_scale,
            "hud_scale": hud_scale,
            "cx": cx,
            "shop_rect": shop_rect,
            "shop_slots": shop_slots,
            "gold_rect": gold_rect,
            "gold_wide_rect": gold_wide_rect,
            "level_rect": level_rect,
            "xp_rect": xp_rect,
            "streak_rect": streak_rect,
            "xp_btn_rect": xp_btn_rect,
            "roll_btn_rect": roll_btn_rect,
            "shop_lock_rect": shop_lock_rect,
            "xp_btn_pt": xp_btn_pt,
            "roll_btn_pt": roll_btn_pt,
            "shop_lock_pt": shop_lock_pt,
            "arena_center_pt": arena_center_pt,
            "inspect_close_pt": inspect_close_pt,
            "safe_park_pt": safe_park_pt,
            "stage_rect": stage_rect,
            "timer_rect": timer_rect,
            "board_scan_rect": board_scan_rect,
            "bench_scan_rect": bench_scan_rect,
            "combat_scan_rect": combat_scan_rect,
            "orb_scan_rect": orb_scan_rect,
            "carousel_arena_rect": carousel_arena_rect,
            "board_hexes": board_hexes,
            "bench_slots": bench_slots,
            "item_slots": item_slots,
            "augment_cards": augment_cards,
            "armory_slots": armory_slots,
        }

    def compute_board_hexes(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
        manual_cfg: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[Tuple[int, int], Tuple[int, int]]:
        """Compute 28 hex centers {(row, col): (screen_x, screen_y)} with TFT perspective projection."""
        with self._lock:
            nudge_x = self.nudge_x
            nudge_y = self.nudge_y
        if manual_cfg is not None:
            sx, sy, hw, hh = manual_cfg
            out: Dict[Tuple[int, int], Tuple[int, int]] = {}
            for r in range(4):
                stagger = (hw * 0.5) if (r % 2 == 1) else 0.0
                for c in range(7):
                    out[(r, c)] = (
                        int(round(sx + c * hw + stagger + nudge_x)),
                        int(round(sy + r * hh + nudge_y)),
                    )
            return out

        s = height / 1080.0
        cx = left + width / 2.0
        # Live-verified UE 5.7 blue-grid 1080p ref coordinates (fixes +56.1px X drift at (3,6) & +34.0px at (2,6))
        row_y_ref = [446.8, 517.8, 593.7, 675.3]
        row_dx_step = [115.1, 118.7, 123.2, 127.9]
        row_x_offset = [-54.6, 3.0, -58.3, 3.1]

        hexes: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for r in range(4):
            y = top + (row_y_ref[r] + nudge_y) * s
            step = row_dx_step[r] * s
            off = row_x_offset[r] * s
            for c in range(7):
                x = cx + (c - 3.0) * step + off + nudge_x * s
                hexes[(r, c)] = (int(round(x)), int(round(y)))
        return hexes

    def compute_bench_slots(self, left: int, top: int, width: int, height: int) -> List[Tuple[int, int]]:
        """Compute 9 bench slot centers [(sx, sy), ...] (live-verified UE 5.7 Hor+ 1080p ref)."""
        with self._lock:
            nudge_x = self.nudge_x
            nudge_y = self.nudge_y
        s = height / 1080.0
        cx = left + width / 2.0
        y = top + (780.3 + nudge_y) * s
        step = 116.3 * s
        return [
            (int(round(cx + (i - 4.0) * step - 66.8 * s + nudge_x * s)), int(round(y)))
            for i in range(9)
        ]

    def compute_item_slots(self, left: int, top: int, width: int, height: int) -> List[List[int]]:
        """Compute 10 item bench rectangles in TFT Standalone UE 5.7's 1x10 vertical left column."""
        s = min(height / 1080.0, width / 1480.0)
        slots: List[List[int]] = []
        base_x = left + int(round(11.0 * s))
        base_y = top + int(round(254.0 * s))
        slot_sz = max(20, int(round(45.0 * s)))
        for i in range(10):
            slots.append([base_x, base_y + int(round(i * 54.0 * s)), slot_sz, slot_sz])
        return slots

    def compute_augment_cards(self, left: int, top: int, width: int, height: int) -> List[Dict[str, Any]]:
        """Compute 3 UE 5.7 Augment choice cards (live-verified 1920x1200 / 1080p / 1440p geometry + gold reroll buttons)."""
        s = min(height / 1080.0, width / 1480.0)
        cx = left + width / 2.0
        modal_cy = top + height * (535.0 / 1080.0)
        gold_wide_top = int(round((top + height) - (1080.0 - 876.0) * s))
        card_dx = [-430.0, 0.0, 430.0]
        cards: List[Dict[str, Any]] = []
        for idx, dx in enumerate(card_dx):
            card_cx = cx + dx * s
            card_x = int(round(card_cx - 170.0 * s))
            card_y = int(round(modal_cy - 260.0 * s))
            card_w = max(1, int(round(340.0 * s)))
            card_h = max(1, int(round(520.0 * s)))
            card_bottom = card_y + card_h

            card_rect = [card_x, card_y, card_w, card_h]
            icon_rect = [
                int(round(card_cx - 88.0 * s)),
                int(round(card_y + 70.0 * s)),
                max(1, int(round(176.0 * s))),
                max(1, int(round(152.0 * s))),
            ]
            title_search_rect = [
                int(round(card_cx - 128.0 * s)),
                int(round(card_y + 242.0 * s)),
                max(1, int(round(256.0 * s))),
                max(1, int(round(84.0 * s))),
            ]
            title_rect = [
                int(round(card_cx - 126.0 * s)),
                int(round(card_y + 258.0 * s)),
                max(1, int(round(252.0 * s))),
                max(1, int(round(56.0 * s))),
            ]
            reroll_y = int(round(card_bottom + 52.0 * s))
            reroll_h = max(1, int(round(44.0 * s)))
            reroll_pt_y = int(round(card_bottom + 74.0 * s))
            if idx == 1:
                # Clamp middle card reroll_rect strictly above gold_wide_rect top so 16:10 gold coin never overlaps
                max_mid_bottom = gold_wide_top - 1
                if reroll_y + reroll_h > max_mid_bottom:
                    reroll_h = max(12, max_mid_bottom - reroll_y)
                    reroll_pt_y = min(reroll_pt_y, reroll_y + max(1, reroll_h // 2))
            reroll_rect = [
                int(round(card_cx - 56.0 * s)),
                reroll_y,
                max(1, int(round(112.0 * s))),
                reroll_h,
            ]
            click_pt = (int(round(card_cx)), int(round(modal_cy)))
            reroll_pt = (int(round(card_cx)), reroll_pt_y)

            cards.append({
                "index": idx,
                "card_rect": card_rect,
                "icon_rect": icon_rect,
                "title_search_rect": title_search_rect,
                "title_rect": title_rect,
                "reroll_rect": reroll_rect,
                "click_pt": click_pt,
                "reroll_pt": reroll_pt,
            })
        return cards

    def compute_armory_slots(self, left: int, top: int, width: int, height: int) -> List[Dict[str, Any]]:
        """Compute 5 centered Armory / Anvil modal choice cards."""
        s = min(height / 1080.0, width / 1480.0)
        cx = left + width / 2.0
        cy = top + height * 0.52
        slot_w = int(round(146 * s))
        slot_h = int(round(200 * s))
        offsets = [-340.0, -170.0, 0.0, 170.0, 340.0]
        slots: List[Dict[str, Any]] = []
        for idx, dx in enumerate(offsets):
            sx = int(round(cx + dx * s))
            sy = int(round(cy))
            slots.append({
                "index": idx,
                "rect": [sx - slot_w // 2, sy - slot_h // 2, slot_w, slot_h],
                "click_pt": (sx, sy),
            })
        return slots

    def clamp_point(self, x: int, y: int) -> Tuple[int, int]:
        """Clamp mouse coordinates strictly inside the TFT window rectangle."""
        with self._lock:
            w = self.last_window
            if not w or not w.get("found"):
                return int(x), int(y)
            l, t = int(w["left"]), int(w["top"])
            r, b = l + int(w["width"]) - 2, t + int(w["height"]) - 2
        return max(l + 2, min(r, int(x))), max(t + 2, min(b, int(y)))
