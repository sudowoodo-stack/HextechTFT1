"""TFT Standalone (UE 5.7) Hor+ DPI-aware Window Tracker & Auto-ROI Geometry Engine."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Any, Dict, List, Optional, Tuple

import psutil
import win32gui
import win32process

TFT_PROCESS_NAMES = {
    "tftclient-win64-shipping.exe",
    "tftclient.exe",
    "league of legends.exe",
}
TFT_TITLE_HINTS = ("teamfight tactics", "đấu trường chân lý", "league of legends (tm) client")


def _get_primary_screen_size() -> Tuple[int, int]:
    try:
        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:
        return 1920, 1080


class TFTAutoROI:
    """Tracks TFT Standalone / LoL game window and computes all HUD & Board ROIs via Hor+ scaling."""

    def __init__(self, nudge_x: int = 0, nudge_y: int = 0) -> None:
        self.nudge_x = int(nudge_x)
        self.nudge_y = int(nudge_y)
        self.last_window: Dict[str, Any] = {}

    def set_nudge(self, dx: int, dy: int) -> None:
        self.nudge_x = int(dx)
        self.nudge_y = int(dy)

    def find_tft_window(self) -> Dict[str, Any]:
        """Locate the active TFT game window and return full ROI geometry dict."""
        found_info: Optional[Dict[str, Any]] = None

        def _enum_cb(hwnd: int, _extra: Any) -> bool:
            nonlocal found_info
            if not win32gui.IsWindowVisible(hwnd):
                return True
            try:
                title = win32gui.GetWindowText(hwnd) or ""
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                proc_name = ""
                try:
                    proc_name = (psutil.Process(pid).name() or "").lower()
                except Exception:
                    pass
                is_match = (proc_name in TFT_PROCESS_NAMES) or any(h in title.lower() for h in TFT_TITLE_HINTS)
                if not is_match:
                    return True
                cl_rect = win32gui.GetClientRect(hwnd)
                w = cl_rect[2] - cl_rect[0]
                h = cl_rect[3] - cl_rect[1]
                if w < 640 or h < 400:
                    return True
                left, top = win32gui.ClientToScreen(hwnd, (0, 0))
                found_info = {
                    "found": True,
                    "hwnd": hwnd,
                    "process": proc_name,
                    "title": title,
                    "left": int(left),
                    "top": int(top),
                    "width": int(w),
                    "height": int(h),
                }
                return False
            except Exception:
                return True

        try:
            win32gui.EnumWindows(_enum_cb, None)
        except Exception:
            pass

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
        self.last_window = found_info
        return found_info

    def is_tft_foreground(self) -> bool:
        """Return True if the foreground window is TFT/LoL."""
        try:
            fg = win32gui.GetForegroundWindow()
            if not fg:
                return False
            if self.last_window.get("found") and fg == self.last_window.get("hwnd"):
                return True
            title = (win32gui.GetWindowText(fg) or "").lower()
            if any(h in title for h in TFT_TITLE_HINTS):
                return True
            _, pid = win32process.GetWindowThreadProcessId(fg)
            pname = (psutil.Process(pid).name() or "").lower()
            return pname in TFT_PROCESS_NAMES
        except Exception:
            return False

    def compute_rois(self, left: int, top: int, width: int, height: int) -> Dict[str, Any]:
        """Compute all Hor+ scaled regions from client (left, top, width, height) (1920x1080 ref)."""
        s = height / 1080.0
        cx = left + width / 2.0

        def hor_rect(dx_from_center: float, y_ref: float, w_ref: float, h_ref: float) -> List[int]:
            return [
                int(round(cx + dx_from_center * s)),
                int(round(top + y_ref * s)),
                max(1, int(round(w_ref * s))),
                max(1, int(round(h_ref * s))),
            ]

        # 5-card Shop Area (1920x1080 ref: x=474..1486, y=924..1072 -> centered around cx=960)
        shop_rect = hor_rect(-484, 924, 1008, 148)
        slot_w = shop_rect[2] / 5.0
        shop_slots = [
            [
                int(round(shop_rect[0] + i * slot_w)),
                shop_rect[1],
                max(1, int(round(slot_w))),
                shop_rect[3],
            ]
            for i in range(5)
        ]

        # Gold badge (center-bottom above shop: 1920x1080 ref x=874..986, y=876..916)
        gold_rect = hor_rect(-52, 878, 68, 34)
        gold_wide_rect = hor_rect(-96, 874, 160, 42)

        # Level & XP panel (left of shop: 1920x1080 ref x=270..462, y=882..924)
        level_rect = hor_rect(-690, 882, 108, 32)
        xp_rect = hor_rect(-582, 882, 88, 32)
        streak_rect = hor_rect(42, 878, 62, 34)

        # Stage header top-center (1920x1080 ref x=760..845, y=8..44)
        stage_rect = hor_rect(-200, 8, 92, 36)

        # Board + Bench + Combat unified scan box
        board_scan_rect = hor_rect(-540, 340, 1080, 480)
        combat_scan_rect = hor_rect(-540, 355, 1080, 350)

        # 28-hex board coordinates (4 rows x 7 cols, row 0 = front, row 3 = backline)
        board_hexes = self.compute_board_hexes(left, top, width, height)
        bench_slots = self.compute_bench_slots(left, top, width, height)
        item_slots = self.compute_item_slots(left, top, width, height)
        augment_cards = self.compute_augment_cards(left, top, width, height)

        return {
            "scale": s,
            "cx": cx,
            "shop_rect": shop_rect,
            "shop_slots": shop_slots,
            "gold_rect": gold_rect,
            "gold_wide_rect": gold_wide_rect,
            "level_rect": level_rect,
            "xp_rect": xp_rect,
            "streak_rect": streak_rect,
            "stage_rect": stage_rect,
            "board_scan_rect": board_scan_rect,
            "combat_scan_rect": combat_scan_rect,
            "board_hexes": board_hexes,
            "bench_slots": bench_slots,
            "item_slots": item_slots,
            "augment_cards": augment_cards,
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
        if manual_cfg is not None:
            sx, sy, hw, hh = manual_cfg
            out: Dict[Tuple[int, int], Tuple[int, int]] = {}
            for r in range(4):
                stagger = (hw * 0.5) if (r % 2 == 1) else 0.0
                for c in range(7):
                    out[(r, c)] = (
                        int(round(sx + c * hw + stagger + self.nudge_x)),
                        int(round(sy + r * hh + self.nudge_y)),
                    )
            return out

        s = height / 1080.0
        cx = left + width / 2.0
        # Perspective-accurate Hor+ parameters (1920x1080 TFT Standalone UE5 camera)
        # Row 0 (frontline) is slightly narrower than Row 3 (backline) due to camera pitch
        row_y_ref = [438.0, 514.0, 596.0, 684.0]
        row_dx_step = [115.0, 122.0, 129.5, 137.5]
        row_x_offset = [-28.0, 32.0, -32.0, 34.0]  # hex stagger per row

        hexes: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for r in range(4):
            y = top + (row_y_ref[r] + self.nudge_y) * s
            step = row_dx_step[r] * s
            off = row_x_offset[r] * s
            for c in range(7):
                x = cx + (c - 3.0) * step + off + self.nudge_x * s
                hexes[(r, c)] = (int(round(x)), int(round(y)))
        return hexes

    def compute_bench_slots(self, left: int, top: int, width: int, height: int) -> List[Tuple[int, int]]:
        """Compute 9 bench slot centers [(sx, sy), ...] (Hor+ 1080p ref)."""
        s = height / 1080.0
        cx = left + width / 2.0
        y = top + (782.0 + self.nudge_y) * s
        step = 117.0 * s
        return [
            (int(round(cx + (i - 4.0) * step - 14.0 * s + self.nudge_x * s)), int(round(y)))
            for i in range(9)
        ]

    def compute_item_slots(self, left: int, top: int, width: int, height: int) -> List[List[int]]:
        """Compute 10 item bench rectangles along left edge of TFT window."""
        s = height / 1080.0
        # 2 columns x 5 rows or vertical strip along left edge (x=285..345 in 1080p ref)
        slots: List[List[int]] = []
        base_x = left + int(round(36.0 * s))
        base_y = top + int(round(272.0 * s))
        slot_sz = max(20, int(round(44.0 * s)))
        gap = int(round(52.0 * s))
        for i in range(10):
            col = i % 2
            row = i // 2
            slots.append([
                base_x + col * gap,
                base_y + row * gap,
                slot_sz,
                slot_sz,
            ])
        return slots

    def compute_augment_cards(self, left: int, top: int, width: int, height: int) -> List[Dict[str, Any]]:
        """Compute 3 Augment choice cards (title rect, click center, reroll button center)."""
        s = height / 1080.0
        cx = left + width / 2.0
        card_dx = [-350.0, 0.0, 350.0]
        cards: List[Dict[str, Any]] = []
        for idx, dx in enumerate(card_dx):
            card_cx = int(round(cx + dx * s))
            title_w = int(round(260 * s))
            title_h = int(round(44 * s))
            title_rect = [
                card_cx - title_w // 2,
                int(round(top + 485 * s)),
                title_w,
                title_h,
            ]
            cards.append({
                "index": idx,
                "title_rect": title_rect,
                "card_rect": [
                    card_cx - int(round(148 * s)),
                    int(round(top + 250 * s)),
                    int(round(296 * s)),
                    int(round(520 * s)),
                ],
                "click_pt": (card_cx, int(round(top + 540 * s))),
                "reroll_pt": (card_cx, int(round(top + 880 * s))),
            })
        return cards

    def clamp_point(self, x: int, y: int) -> Tuple[int, int]:
        """Clamp mouse coordinates strictly inside the TFT window rectangle."""
        w = self.last_window
        if not w or not w.get("found"):
            return int(x), int(y)
        l, t = int(w["left"]), int(w["top"])
        r, b = l + int(w["width"]) - 2, t + int(w["height"]) - 2
        return max(l + 2, min(r, int(x))), max(t + 2, min(b, int(y)))
