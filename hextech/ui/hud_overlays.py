"""Pure-QPainter Click-Through (WDA_EXCLUDEFROMCAPTURE) In-Game HUD Overlays."""

from __future__ import annotations

import ctypes
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

if sys.platform == "win32":
    from ctypes import wintypes

    class _WIN32_RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]

    class _MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", _WIN32_RECT),
            ("rcWork", _WIN32_RECT),
            ("dwFlags", wintypes.DWORD),
            ("szDevice", wintypes.WCHAR * 32),
        ]

    _MONITOR_ENUM_PROC = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(_WIN32_RECT),
        wintypes.LPARAM,
    )

    try:
        _USER32 = ctypes.WinDLL("user32", use_last_error=True)
        _USER32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.c_void_p]
        _USER32.GetMonitorInfoW.restype = wintypes.BOOL
        _USER32.EnumDisplayMonitors.argtypes = [wintypes.HDC, ctypes.c_void_p, _MONITOR_ENUM_PROC, wintypes.LPARAM]
        _USER32.EnumDisplayMonitors.restype = wintypes.BOOL
    except Exception:
        _USER32 = None
else:
    _USER32 = None

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..config import BotConfig
from ..data.game_constants import BASE_COMPONENTS_VI, ITEM_VI_NAMES, strip_accents
from ..engine.bot_runner import BotRunner
from ..theme import TIER_COLORS, apply_win32_click_through


def _get_win32_monitor_rects() -> List[Tuple[str, int, int, int, int]]:
    """Return [(device_name, left, top, width, height), ...] in Win32 physical pixels."""
    if sys.platform != "win32" or _USER32 is None:
        return []
    monitors: List[Tuple[str, int, int, int, int]] = []
    try:
        get_monitor_info = _USER32.GetMonitorInfoW
        enum_monitors = _USER32.EnumDisplayMonitors

        def _cb(hmon, _hdc, lprect, _lparam) -> bool:
            mi = _MONITORINFOEXW()
            mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
            if get_monitor_info(hmon, ctypes.byref(mi)):
                r = mi.rcMonitor
                w = int(r.right - r.left)
                h = int(r.bottom - r.top)
                if w > 0 and h > 0:
                    monitors.append((str(mi.szDevice or ""), int(r.left), int(r.top), w, h))
            elif lprect:
                r = lprect.contents
                w = int(r.right - r.left)
                h = int(r.bottom - r.top)
                if w > 0 and h > 0:
                    monitors.append(("", int(r.left), int(r.top), w, h))
            return True

        cb = _MONITOR_ENUM_PROC(_cb)
        enum_monitors(None, None, cb, 0)
    except Exception:
        return []
    return monitors


class _ClickThroughLayer(QWidget):
    """Base frameless click-through QPainter overlay excluded from MSS screen capture."""

    def __init__(self) -> None:
        super().__init__(None)
        self._last_phys_rect: Optional[Tuple[int, int, int, int]] = None
        self._last_phys_ts: float = 0.0
        self._last_phys_dpr: float = 1.0
        self._last_logical_rect: Optional[QRect] = None
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set_physical_geometry(self, left: int, top: int, width: int, height: int) -> float:
        """Convert Win32 physical pixels into target-screen Qt logical geometry (125%/150% DPI & multi-monitor safe)."""
        phys_rect = (int(left), int(top), int(width), int(height))
        now = time.monotonic()
        if (
            self._last_phys_rect == phys_rect
            and self._last_logical_rect is not None
            and (now - self._last_phys_ts) < 5.0
            and self.geometry() == self._last_logical_rect
        ):
            return self._last_phys_dpr

        cx = phys_rect[0] + phys_rect[2] // 2
        cy = phys_rect[1] + phys_rect[3] // 2
        screens = QGuiApplication.screens()

        # Windows mixed-DPI multi-monitor path: resolve true physical monitor origin via Win32 EnumDisplayMonitors
        plat = (QGuiApplication.platformName() or "").lower()
        if screens and plat not in ("offscreen", "minimal", "minimalegl"):
            win_monitors = _get_win32_monitor_rects()
            if win_monitors:
                hit_mon_idx: Optional[int] = None
                nearest_mon_idx: Optional[int] = None
                nearest_mon_dist_sq: Optional[int] = None
                for idx, (_dev, ml, mt, mw, mh) in enumerate(win_monitors):
                    if ml <= cx < ml + mw and mt <= cy < mt + mh:
                        hit_mon_idx = idx
                        break
                    dx = 0 if ml <= cx <= ml + mw else (ml - cx if cx < ml else cx - (ml + mw))
                    dy = 0 if mt <= cy <= mt + mh else (mt - cy if cy < mt else cy - (mt + mh))
                    d2 = dx * dx + dy * dy
                    if nearest_mon_dist_sq is None or d2 < nearest_mon_dist_sq:
                        nearest_mon_dist_sq = d2
                        nearest_mon_idx = idx

                mon_idx = hit_mon_idx if hit_mon_idx is not None else nearest_mon_idx
                if mon_idx is not None:
                    dev_name, phys_l, phys_t, phys_w, phys_h = win_monitors[mon_idx]
                    matched_scr = None

                    # 1) Exact match by Win32 display device name (e.g. \\.\DISPLAY1)
                    if dev_name:
                        dev_norm = dev_name.strip().lower()
                        for s in screens:
                            if (s.name() or "").strip().lower() == dev_norm:
                                matched_scr = s
                                break

                    # 2) Match by physical pixel resolution round(geo.width()*dpr) x round(geo.height()*dpr)
                    if matched_scr is None:
                        size_matches = []
                        for s_idx, s in enumerate(screens):
                            g = s.geometry()
                            s_dpr = max(1.0, float(s.devicePixelRatio() or 1.0))
                            sw = int(round(g.width() * s_dpr))
                            sh = int(round(g.height() * s_dpr))
                            if abs(sw - phys_w) <= 2 and abs(sh - phys_h) <= 2:
                                size_matches.append((s_idx, s))
                        if len(size_matches) == 1:
                            matched_scr = size_matches[0][1]
                        elif len(size_matches) > 1:
                            for _si, s in size_matches:
                                g = s.geometry()
                                if g.x() == phys_l and g.y() == phys_t:
                                    matched_scr = s
                                    break
                            if matched_scr is None and phys_l == 0 and phys_t == 0:
                                prim = QGuiApplication.primaryScreen()
                                if any(s is prim for _si, s in size_matches):
                                    matched_scr = prim
                            if matched_scr is None:
                                for si, s in size_matches:
                                    if si == mon_idx:
                                        matched_scr = s
                                        break
                            if matched_scr is None:
                                matched_scr = min(
                                    (s for _si, s in size_matches),
                                    key=lambda s: (s.geometry().x() - phys_l) ** 2 + (s.geometry().y() - phys_t) ** 2,
                                )

                    # 3) Fallback by monitor index order when screen counts align on real display backends
                    if (
                        matched_scr is None
                        and len(screens) == len(win_monitors)
                        and 0 <= mon_idx < len(screens)
                        and any((s.name() or "").strip() for s in screens)
                    ):
                        matched_scr = screens[mon_idx]

                    if matched_scr is not None:
                        geo = matched_scr.geometry()
                        dpr = max(1.0, float(matched_scr.devicePixelRatio() or 1.0))
                        lx = geo.x() + int(round((left - phys_l) / dpr))
                        ly = geo.y() + int(round((top - phys_t) / dpr))
                        lw = max(1, int(round(width / dpr)))
                        lh = max(1, int(round(height / dpr)))
                        target_rect = QRect(lx, ly, lw, lh)
                        wh = self.windowHandle()
                        if wh is not None and wh.screen() is not matched_scr:
                            wh.setScreen(matched_scr)
                        if self.geometry() != target_rect:
                            self.setGeometry(target_rect)
                        self._last_phys_rect = phys_rect
                        self._last_phys_ts = now
                        self._last_phys_dpr = dpr
                        self._last_logical_rect = target_rect
                        return dpr

        # Fallback Qt-only screen mapping (offscreen / headless / non-Windows / unmatched)
        target_scr = None
        nearest_scr = None
        nearest_dist_sq: Optional[int] = None

        for scr in screens:
            geo = scr.geometry()
            dpr = max(1.0, float(scr.devicePixelRatio() or 1.0))
            phys_l = geo.x()
            phys_t = geo.y()
            phys_w = int(round(geo.width() * dpr))
            phys_h = int(round(geo.height() * dpr))
            if phys_l <= cx < phys_l + phys_w and phys_t <= cy < phys_t + phys_h:
                target_scr = scr
                break
            dx = 0 if phys_l <= cx <= phys_l + phys_w else (phys_l - cx if cx < phys_l else cx - (phys_l + phys_w))
            dy = 0 if phys_t <= cy <= phys_t + phys_h else (phys_t - cy if cy < phys_t else cy - (phys_t + phys_h))
            dist_sq = dx * dx + dy * dy
            if nearest_dist_sq is None or dist_sq < nearest_dist_sq:
                nearest_dist_sq = dist_sq
                nearest_scr = scr

        scr = target_scr or nearest_scr or QGuiApplication.primaryScreen()
        if scr is not None:
            geo = scr.geometry()
            dpr = max(1.0, float(scr.devicePixelRatio() or 1.0))
            phys_l = geo.x()
            phys_t = geo.y()
            lx = geo.x() + int(round((left - phys_l) / dpr))
            ly = geo.y() + int(round((top - phys_t) / dpr))
            lw = max(1, int(round(width / dpr)))
            lh = max(1, int(round(height / dpr)))
            target_rect = QRect(lx, ly, lw, lh)
            wh = self.windowHandle()
            if wh is not None and wh.screen() is not scr:
                wh.setScreen(scr)
            if self.geometry() != target_rect:
                self.setGeometry(target_rect)
            self._last_phys_rect = phys_rect
            self._last_phys_ts = now
            self._last_phys_dpr = dpr
            self._last_logical_rect = target_rect
            return dpr

        dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))
        target_rect = QRect(
            int(round(left / dpr)),
            int(round(top / dpr)),
            max(1, int(round(width / dpr))),
            max(1, int(round(height / dpr))),
        )
        if self.geometry() != target_rect:
            self.setGeometry(target_rect)
        self._last_phys_rect = phys_rect
        self._last_phys_ts = now
        self._last_phys_dpr = dpr
        self._last_logical_rect = target_rect
        return dpr

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        apply_win32_click_through(int(self.winId()), exclude_from_capture=True)


# ---------------------------------------------------------------------------
# 1. Pool Remaining + Win Chance + AI Coach + Right Opponent Pills Overlay
# ---------------------------------------------------------------------------
class PoolWinOverlay(_ClickThroughLayer):
    """Single ultra-light (<0.8ms/frame) QPainter overlay over TFT window:
    - Top-right dual card: TỈ LỆ THẮNG XX% | AI COACH
    - Right opponent HP column pills: [AFK] [TRANH] [WIN XX%] [⚔ 33%]
    - Shop 5-slot remaining pool pills
    """

    def __init__(self) -> None:
        super().__init__()
        self._data: Dict[str, Any] = {}
        self._dpr: float = 1.0
        self._last_render_sig: Optional[Tuple] = None
        self._step_summary_vi: str = ""
        self._unlock_badge_vi: str = ""

    def update_step_guide(self, guide_dict: Optional[Dict[str, Any]]) -> None:
        """Update live Safe Co-Pilot step summary & Set 19 unlock badge (deduplicated via _last_render_sig)."""
        if isinstance(guide_dict, dict):
            step_s = str(guide_dict.get("step_summary_vi") or guide_dict.get("summary_vi") or "").strip()
            unlock_done = bool(guide_dict.get("unlock_done", False))
            raw_unlock = str(
                guide_dict.get("unlock_badge_vi")
                or guide_dict.get("unlock_mission_vi")
                or ""
            ).strip()
            unlock_s = "" if unlock_done else raw_unlock
        else:
            step_s, unlock_s = "", ""

        if step_s == self._step_summary_vi and unlock_s == self._unlock_badge_vi:
            return
        self._step_summary_vi = step_s
        self._unlock_badge_vi = unlock_s
        if self._last_render_sig is not None and len(self._last_render_sig) >= 2:
            self._last_render_sig = self._last_render_sig[:-2] + (step_s, unlock_s)
        if self.isVisible() and self._data:
            self.update()

    def update_snapshot(self, summary: Dict[str, Any]) -> None:
        self._data = summary
        win = summary.get("window") or {}
        if not win.get("found") or not summary.get("foreground", True):
            self._last_render_sig = None
            if self.isVisible():
                self.hide()
            return
        wl, wt, ww, wh = int(win["left"]), int(win["top"]), int(win["width"]), int(win["height"])
        self._dpr = self.set_physical_geometry(wl, wt, ww, wh)
        players = summary.get("players") or []
        players_sig = tuple(
            (
                bool(getattr(pl, "is_me", False)),
                bool(getattr(pl, "alive", False)),
                int(getattr(pl, "hp", 0) or 0),
                int(getattr(pl, "next_opp_prob", 0) or 0),
                int(round(float(getattr(pl, "win_chance", 50.0) or 50.0))),
                len(getattr(pl, "contested_units", None) or ()),
                bool(getattr(pl, "is_afk", False)),
            )
            for pl in players[:8]
        )
        shop_slots = win.get("shop_slots") or []
        shop_slots_sig = tuple((int(s[0]), int(s[1])) for s in shop_slots[:5] if len(s) >= 2)
        shop_badges = summary.get("shop_badges") or []
        badges_sig = tuple(
            (int(info.get("remaining", 0)), int(info.get("own_copies", 0))) if info else None
            for info in shop_badges[:5]
        )
        sig = (
            wl,
            wt,
            ww,
            wh,
            round(float(win.get("scale") or 1.0), 3),
            round(float(self._dpr or 1.0), 3),
            round(float(summary.get("overall_win_chance", 50.0)), 1),
            str(summary.get("coach_action") or ""),
            str(summary.get("strength_label") or "Sân ổn"),
            int(summary.get("streak") or 0),
            players_sig,
            shop_slots_sig,
            badges_sig,
            self._step_summary_vi,
            self._unlock_badge_vi,
        )
        was_vis = self.isVisible()
        if not was_vis:
            self.show()
        if not was_vis or sig != self._last_render_sig:
            self._last_render_sig = sig
            self.update()

    @staticmethod
    def _draw_pill_right(p: QPainter, x_right: float, y: float, text: str, bg: QColor, fg: QColor, border: QColor) -> float:
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(text) + 12
        th = 18
        rect = QRectF(x_right - tw, y, tw, th)
        p.setBrush(bg)
        p.setPen(QPen(border, 1.0))
        p.drawRoundedRect(rect, 6, 6)
        p.setPen(fg)
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        return x_right - tw - 4

    def paintEvent(self, _ev) -> None:
        if not self._data:
            return
        win = self._data.get("window") or {}
        dpr = max(1.0, float(getattr(self, "_dpr", 1.0) or 1.0))
        sc = float(win.get("scale") or 1.0) / dpr
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        # 1) Top-right NoxuTFT-style dual card: TỈ LỆ THẮNG XX% | AI COACH
        win_pct = float(self._data.get("overall_win_chance", 50.0))
        coach_txt = str(self._data.get("coach_action") or "")
        strength = str(self._data.get("strength_label") or "Sân ổn")
        streak_val = int(self._data.get("streak") or 0)
        sub_label = f"{strength} • {'🔥+' if streak_val > 0 else '❄️'}{streak_val}" if streak_val != 0 else strength

        card_w = min(430 * sc, self.width() * 0.28)
        card_h = 46 * sc
        card_x = self.width() - card_w - 250 * sc
        card_y = 8 * sc
        if card_x > 10:
            rect = QRectF(card_x, card_y, card_w, card_h)
            grad = QLinearGradient(card_x, card_y, card_x, card_y + card_h)
            grad.setColorAt(0.0, QColor(12, 22, 42, 215))
            grad.setColorAt(1.0, QColor(6, 12, 24, 228))
            p.setBrush(grad)
            p.setPen(QPen(QColor(56, 189, 248, 150), 1.1))
            p.drawRoundedRect(rect, 11, 11)

            win_col = QColor("#34D399") if win_pct >= 58 else (QColor("#FBBF24") if win_pct >= 44 else QColor("#FB7185"))
            p.setFont(QFont("Segoe UI", max(8, int(9 * sc)), QFont.Weight.Black))
            p.setPen(win_col)
            p.drawText(QRectF(card_x + 10, card_y + 4, 125 * sc, 18 * sc), Qt.AlignmentFlag.AlignVCenter, f"TỈ LỆ THẮNG {win_pct:.0f}%")

            p.setFont(QFont("Segoe UI", max(7, int(8 * sc)), QFont.Weight.Bold))
            p.setPen(QColor("#FBBF24") if streak_val >= 3 else (QColor("#38BDF8") if streak_val <= -3 else QColor("#94A3B8")))
            p.drawText(QRectF(card_x + 10, card_y + 22 * sc, 125 * sc, 18 * sc), Qt.AlignmentFlag.AlignVCenter, sub_label)

            p.setPen(QColor("#E0F2FE"))
            p.setFont(QFont("Segoe UI", max(8, int(8.5 * sc)), QFont.Weight.DemiBold))
            p.drawText(
                QRectF(card_x + 135 * sc, card_y + 4, card_w - 144 * sc, card_h - 8),
                Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
                coach_txt,
            )

        # 1b) Sleek translucent Safe Co-Pilot Active Step & Set 19 Unlock Pill (directly below win-chance card)
        step_txt = self._step_summary_vi
        unlock_txt = self._unlock_badge_vi
        if card_x > 10 and (unlock_txt or step_txt):
            pill_h = 24 * sc
            pill_y = card_y + card_h + 4 * sc
            pill_rect = QRectF(card_x, pill_y, card_w, pill_h)
            pill_bg = QColor(12, 20, 38, 212)
            pill_bd = QColor(251, 191, 36, 185) if unlock_txt else QColor(56, 189, 248, 145)
            p.setBrush(pill_bg)
            p.setPen(QPen(pill_bd, 1.0))
            p.drawRoundedRect(pill_rect, 8 * sc, 8 * sc)

            pad_x = 8 * sc
            inner_l = card_x + pad_x
            inner_r = card_x + card_w - pad_x
            inner_w = max(40.0, inner_r - inner_l)

            # Avoid duplicating the same unlock sentence when step_summary_vi already embeds unlock_badge_vi
            step_render = step_txt
            if unlock_txt and step_render:
                u_norm = unlock_txt.lstrip("🔓✅ ").strip().lower()
                if u_norm and u_norm in step_render.lower():
                    # Keep only non-overlapping segment(s) after '|' if present, else render single unlock line
                    parts_pipe = [seg.strip() for seg in step_render.split("|") if seg.strip() and u_norm not in seg.lower()]
                    step_render = " • ".join(parts_pipe)

            if unlock_txt and step_render:
                u_disp = unlock_txt if unlock_txt.startswith(("🔓", "✅")) else f"🔓 {unlock_txt}"
                f_u = QFont("Segoe UI", max(7, int(round(7.8 * sc))), QFont.Weight.Black)
                p.setFont(f_u)
                fm_u = QFontMetrics(f_u)
                u_max_w = inner_w * 0.56
                u_elided = fm_u.elidedText(u_disp, Qt.TextElideMode.ElideRight, int(max(30.0, u_max_w - 10 * sc)))
                u_w = min(u_max_w, fm_u.horizontalAdvance(u_elided) + 12 * sc)
                u_rect = QRectF(inner_l, pill_y + 3 * sc, u_w, pill_h - 6 * sc)
                p.setBrush(QColor(245, 158, 11, 56))
                p.setPen(QPen(QColor(251, 191, 36, 185), 0.9))
                p.drawRoundedRect(u_rect, 5 * sc, 5 * sc)
                p.setPen(QColor("#FDE68A"))
                p.drawText(u_rect, Qt.AlignmentFlag.AlignCenter, u_elided)

                s_x = u_rect.right() + 7 * sc
                s_w = max(20.0, inner_r - s_x)
                f_s = QFont("Segoe UI", max(7, int(round(7.8 * sc))), QFont.Weight.DemiBold)
                p.setFont(f_s)
                fm_s = QFontMetrics(f_s)
                s_elided = fm_s.elidedText(step_render, Qt.TextElideMode.ElideRight, int(s_w))
                p.setPen(QColor("#E0F2FE"))
                p.drawText(
                    QRectF(s_x, pill_y, s_w, pill_h),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    s_elided,
                )
            elif unlock_txt:
                u_disp = unlock_txt if unlock_txt.startswith(("🔓", "✅")) else f"🔓 {unlock_txt}"
                f_u = QFont("Segoe UI", max(7, int(round(8.0 * sc))), QFont.Weight.Black)
                p.setFont(f_u)
                fm_u = QFontMetrics(f_u)
                u_elided = fm_u.elidedText(u_disp, Qt.TextElideMode.ElideRight, int(inner_w))
                p.setPen(QColor("#FDE68A"))
                p.drawText(
                    QRectF(inner_l, pill_y, inner_w, pill_h),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    u_elided,
                )
            else:
                s_disp = step_render if step_render.startswith(("📋", "▶", "⭐", "🔓")) else f"📋 {step_render}"
                f_s = QFont("Segoe UI", max(7, int(round(8.0 * sc))), QFont.Weight.DemiBold)
                p.setFont(f_s)
                fm_s = QFontMetrics(f_s)
                s_elided = fm_s.elidedText(s_disp, Qt.TextElideMode.ElideRight, int(inner_w))
                p.setPen(QColor("#E0F2FE"))
                p.drawText(
                    QRectF(inner_l, pill_y, inner_w, pill_h),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    s_elided,
                )

        # 2) Right opponent HP column pills: [AFK] [TRANH] [WIN XX%] [⚔ 33%]
        # Aligned to live-verified TFT Standalone UE 5.7 right player cards (y0=284*sc, step=82.8*sc)
        players = self._data.get("players") or []
        if players:
            p.setFont(QFont("Segoe UI", max(7, int(8 * sc)), QFont.Weight.Bold))
            base_y = 284 * sc
            row_step = 82.8 * sc
            x_edge = self.width() - 220 * sc
            opp_row = 0
            for pl in players[:8]:
                if getattr(pl, "is_me", False) or not getattr(pl, "alive", False):
                    continue
                ry = base_y + opp_row * row_step
                opp_row += 1
                xr = x_edge
                if getattr(pl, "next_opp_prob", 0) > 0:
                    xr = self._draw_pill_right(
                        p, xr, ry, f"⚔ {pl.next_opp_prob}%",
                        QColor(239, 68, 68, 200), QColor("#FFFFFF"), QColor(252, 165, 165, 180)
                    )
                wp = getattr(pl, "win_chance", 50.0)
                w_bg = QColor(16, 185, 129, 190) if wp >= 55 else QColor(245, 158, 11, 190)
                xr = self._draw_pill_right(
                    p, xr, ry, f"WIN {wp:.0f}%", w_bg, QColor("#04131E"), QColor(255, 255, 255, 110)
                )
                if getattr(pl, "contested_units", None):
                    xr = self._draw_pill_right(
                        p, xr, ry, f"TRANH {len(pl.contested_units)}",
                        QColor(249, 115, 22, 205), QColor("#FFFFFF"), QColor(253, 186, 116, 180)
                    )
                if getattr(pl, "is_afk", False):
                    self._draw_pill_right(
                        p, xr, ry, "AFK",
                        QColor(71, 85, 105, 200), QColor("#E2E8F0"), QColor(148, 163, 184, 150)
                    )

        # 3) Shop 5-slot remaining pool pills
        shop_slots = win.get("shop_slots") or []
        shop_badges = self._data.get("shop_badges") or []
        wl, wt = int(win.get("left", 0)), int(win.get("top", 0))
        p.setFont(QFont("Segoe UI", max(8, int(9 * sc)), QFont.Weight.Black))
        for i in range(min(5, len(shop_slots), len(shop_badges))):
            info = shop_badges[i]
            if not info:
                continue
            sx = (shop_slots[i][0] - wl) / dpr + 8 * sc
            sy = (shop_slots[i][1] - wt) / dpr + 6 * sc
            txt = f"{info['remaining']}" + (f" ({info['own_copies']})" if info["own_copies"] else "")
            r = QRectF(sx, sy, 52 * sc, 20 * sc)
            p.setBrush(QColor(8, 16, 30, 215))
            p.setPen(QPen(QColor("#38BDF8"), 1.2))
            p.drawRoundedRect(r, 6, 6)
            p.setPen(QColor("#7DD3FC"))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, txt)


# ---------------------------------------------------------------------------
# 2. 28-Hex Board Grid & MetaTFT Ghost Positioning Overlay
# ---------------------------------------------------------------------------
class BoardGridGhostOverlay(_ClickThroughLayer):
    """Click-through 28-hex center markers + MetaTFT Ghost Champion positions directly on TFT arena."""

    def __init__(self) -> None:
        super().__init__()
        self._win: Dict[str, Any] = {}
        self._hexes: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self._ghost: Dict[Tuple[int, int], str] = {}
        self._dpr: float = 1.0
        self._last_state_sig: Optional[Tuple] = None

    def set_state(self, win: Dict[str, Any], hexes: Dict[Tuple[int, int], Tuple[int, int]], ghost: Dict[Tuple[int, int], str]) -> None:
        self._win = win
        self._hexes = hexes
        self._ghost = ghost
        found = bool(win.get("found"))
        if found:
            self._dpr = self.set_physical_geometry(
                int(win["left"]), int(win["top"]), int(win["width"]), int(win["height"])
            )
        sig = (
            found,
            int(win.get("left", 0)),
            int(win.get("top", 0)),
            int(win.get("width", 0)),
            int(win.get("height", 0)),
            round(float(self._dpr or 1.0), 3),
            tuple(sorted(hexes.items())),
            tuple(sorted(ghost.items())),
        )
        if self.isVisible() and sig == self._last_state_sig:
            return
        self._last_state_sig = sig
        self.update()

    def paintEvent(self, _ev) -> None:
        if not self._hexes or not self._win:
            return
        wl, wt = int(self._win.get("left", 0)), int(self._win.get("top", 0))
        dpr = max(1.0, float(self._dpr or 1.0))
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))

        for rc, (sx, sy) in self._hexes.items():
            x, y = (sx - wl) / dpr, (sy - wt) / dpr
            ghost_name = self._ghost.get(rc, "")
            if ghost_name:
                p.setBrush(QColor(14, 116, 144, 185))
                p.setPen(QPen(QColor("#38BDF8"), 1.8))
                pill = QRectF(x - 38, y - 13, 76, 26)
                p.drawRoundedRect(pill, 9, 9)
                p.setPen(QColor("#FFFFFF"))
                p.drawText(pill, Qt.AlignmentFlag.AlignCenter, ghost_name[:9])
            else:
                p.setBrush(QColor(56, 189, 248, 120))
                p.setPen(QPen(QColor("#FFFFFF"), 1.0))
                p.drawEllipse(QPointF(x, y), 4.5, 4.5)


# ---------------------------------------------------------------------------
# 3. Top-Left Compact Liquid Glass Item Craft Advice HUD
# ---------------------------------------------------------------------------
class ItemCraftHUD(_ClickThroughLayer):
    """Independent Liquid Glass top-left HUD for BIS & Tempo Slam item crafting."""

    def __init__(self) -> None:
        super().__init__()
        self._advice: List[Dict[str, Any]] = []
        self._dpr: float = 1.0
        self._win_scale: float = 1.0
        self.shadow_hud_active: bool = True
        self._last_advice_sig: Optional[Tuple] = None

    def update_advice(self, win: Dict[str, Any], advice: List[Dict[str, Any]]) -> None:
        if not win.get("found") or not advice:
            self._advice = advice
            self._last_advice_sig = None
            if self.isVisible():
                self.hide()
            return
        sc = float(win.get("scale") or 1.0)
        w = int(310 * sc)
        h = int((28 + len(advice) * 28) * sc)
        y_off = 162 * sc if self.shadow_hud_active else 58 * sc
        px = int(win["left"] + 16 * sc)
        py = int(win["top"] + y_off)
        advice_sig = tuple(
            (
                str(a.get("tag") or "GỢI Ý").strip(),
                str(a.get("champ_name") or "").strip(),
                str(a.get("item_name") or a.get("reason") or a.get("text") or "").strip(),
                tuple(str(c) for c in (a.get("components") or []) if c),
            )
            for a in advice
            if isinstance(a, dict)
        )
        sig = (px, py, w, h, round(sc, 3), advice_sig)
        if self.isVisible() and sig == self._last_advice_sig:
            return
        self._advice = advice
        self._win_scale = sc
        self._dpr = self.set_physical_geometry(px, py, w, h)
        self._last_advice_sig = sig
        if not self.isVisible():
            self.show()
        self.update()

    def paintEvent(self, _ev) -> None:
        if not self._advice:
            return
        ui_sc = float(self._win_scale or 1.0) / max(1.0, float(self._dpr or 1.0))
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(10, 18, 34, 212))
        p.setPen(QPen(QColor(56, 189, 248, 130), 1.0))
        p.drawRoundedRect(QRectF(1, 1, self.width() - 2, self.height() - 2), 11, 11)

        p.setFont(QFont("Segoe UI", max(7, int(round(8 * ui_sc))), QFont.Weight.Black))
        p.setPen(QColor("#7DD3FC"))
        p.drawText(int(10 * ui_sc), int(18 * ui_sc), "⚒️ GỢI Ý GHÉP / LẮP ĐỒ")

        row_font = QFont("Segoe UI", max(7, int(round(8 * ui_sc))), QFont.Weight.DemiBold)
        p.setFont(row_font)
        fm = QFontMetrics(row_font)
        max_txt_w = max(80, int(self.width() - 18 * ui_sc))
        for i, a in enumerate(self._advice):
            if not isinstance(a, dict):
                continue
            y = int((38 + i * 26) * ui_sc)
            tag = str(a.get("tag") or "GỢI Ý").strip()
            tag_up = tag.upper()
            champ_name = str(a.get("champ_name") or "").strip()
            item_name = str(a.get("item_name") or a.get("reason") or a.get("text") or "").strip()
            comps = [str(c) for c in (a.get("components") or []) if c]
            comp_str = " + ".join(BASE_COMPONENTS_VI.get(c, c)[:7] for c in comps)

            if champ_name and item_name:
                body = f"{champ_name} ← {item_name}"
            elif item_name:
                body = item_name
            elif champ_name:
                body = champ_name
            else:
                body = "Giữ mảnh chờ xoay BIS đầu vòng" if "PANDORA" in tag_up else ""

            txt = (f"[{tag}] {body}".strip() + (f" ({comp_str})" if comp_str else "")).strip()
            if tag_up == "PANDORA" or "PANDORA" in tag_up:
                p.setPen(QColor("#C084FC"))
            elif "BIS" in tag_up:
                p.setPen(QColor("#6EE7B7"))
            else:
                p.setPen(QColor("#FDE68A"))
            p.drawText(int(10 * ui_sc), y, fm.elidedText(txt, Qt.TextElideMode.ElideRight, max_txt_w))


# ---------------------------------------------------------------------------
# 4. Top-Center 6.5s Auto-Fading Scout 7 Houses Toast HUD
# ---------------------------------------------------------------------------
class ScoutToastHUD(_ClickThroughLayer):
    """Auto-fading 6.5s top-center Liquid Glass toast after F5 Scout."""

    def __init__(self) -> None:
        super().__init__()
        self._report: Dict[str, Any] = {}
        self._dpr: float = 1.0
        self._win_scale: float = 1.0
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)

    def show_report(self, win: Dict[str, Any], report: Dict[str, Any]) -> None:
        self._report = report
        if not win.get("found"):
            self.hide()
            return
        sc = float(win.get("scale") or 1.0)
        self._win_scale = sc
        w = int(540 * sc)
        h = int(78 * sc)
        cx = int(win.get("left", 0) + win.get("width", 1920) / 2 - w / 2)
        cy = int(win.get("top", 0) + 58 * sc)
        self._dpr = self.set_physical_geometry(cx, cy, w, h)
        if not self.isVisible():
            self.show()
        self.update()
        self._hide_timer.start(6500)

    def paintEvent(self, _ev) -> None:
        if not self._report:
            return
        ui_sc = float(self._win_scale or 1.0) / max(1.0, float(self._dpr or 1.0))
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(8, 16, 32, 232))
        p.setPen(QPen(QColor("#38BDF8"), 1.4))
        p.drawRoundedRect(QRectF(1, 1, self.width() - 2, self.height() - 2), 13, 13)

        cnt = self._report.get("contested_count", 0)
        four_rem = self._report.get("four_cost_remaining", "--")
        hdr = (
            f"🔭 SOI 7 NHÀ  •  ⚠️ {cnt} nhà tranh  •  Bể 4v ~{four_rem}"
            if cnt > 0
            else f"🔭 SOI 7 NHÀ  •  ✅ Rộng bài (0 nhà tranh)  •  Bể 4v ~{four_rem}"
        )
        p.setFont(QFont("Segoe UI", max(8, int(round(10 * ui_sc))), QFont.Weight.Black))
        p.setPen(QColor("#FDBA74") if cnt > 0 else QColor("#6EE7B7"))
        p.drawText(int(14 * ui_sc), int(24 * ui_sc), hdr)

        p.setFont(QFont("Segoe UI", max(7, int(round(9 * ui_sc))), QFont.Weight.DemiBold))
        p.setPen(QColor("#E0F2FE"))
        p.drawText(int(14 * ui_sc), int(46 * ui_sc), str(self._report.get("side_advice", "")))

        open_s = self._report.get("open_s_tier") or []
        if open_s:
            titles = ", ".join(c.title for c in open_s[:3])
            p.setPen(QColor("#FDE68A"))
            p.drawText(int(14 * ui_sc), int(65 * ui_sc), f"S-Tier trống: {titles}")


# ---------------------------------------------------------------------------
# 5. Augment & Armory Floating Tags Overlays
# ---------------------------------------------------------------------------
class CardTagOverlay(_ClickThroughLayer):
    """Generic click-through badge overlay for 3 Augment cards or 3-5 Armory item slots."""

    def __init__(self) -> None:
        super().__init__()
        self._tags: List[Tuple[QRect, str, QColor]] = []
        self._dpr: float = 1.0
        self._last_tags_sig: Optional[Tuple] = None

    def show_tags(self, win: Dict[str, Any], tags: List[Tuple[List[int], str, str]]) -> None:
        if not win.get("found") or not tags:
            self._tags = []
            self._last_tags_sig = None
            if self.isVisible():
                self.hide()
            return
        wl, wt = int(win["left"]), int(win["top"])
        ww, wh = int(win["width"]), int(win["height"])
        dpr = self.set_physical_geometry(wl, wt, ww, wh)
        self._dpr = dpr
        parsed: List[Tuple[QRect, str, QColor]] = []
        tag_sig_items = []
        for r, txt, col in tags:
            qx = int(round((r[0] - wl) / dpr))
            qy = int(round((r[1] - wt) / dpr))
            qw = max(1, int(round(r[2] / dpr)))
            qh = max(1, int(round(r[3] / dpr)))
            t_s = str(txt)
            c_s = str(col)
            parsed.append((QRect(qx, qy, qw, qh), t_s, QColor(c_s)))
            tag_sig_items.append((qx, qy, qw, qh, t_s, c_s))
        sig = (wl, wt, ww, wh, round(float(dpr or 1.0), 3), tuple(tag_sig_items))
        if self.isVisible() and sig == self._last_tags_sig:
            return
        self._tags = parsed
        self._last_tags_sig = sig
        if not self.isVisible():
            self.show()
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(QFont("Segoe UI", 10, QFont.Weight.Black))
        for rect, txt, col in self._tags:
            pill = QRectF(rect.x(), max(2.0, rect.y() - 32.0), max(float(rect.width()), 150.0), 26.0)
            p.setBrush(QColor(8, 16, 30, 232))
            p.setPen(QPen(col, 1.8))
            p.drawRoundedRect(pill, 9, 9)
            p.setPen(col)
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, txt)


_AUG_CATEGORY_STYLE: Dict[str, Tuple[str, str]] = {
    "econ": ("Kinh tế", "#FBBF24"),
    "economy": ("Kinh tế", "#FBBF24"),
    "kinh te": ("Kinh tế", "#FBBF24"),
    "combat": ("Giao tranh", "#FB7185"),
    "giao tranh": ("Giao tranh", "#FB7185"),
    "item": ("Trang bị", "#38BDF8"),
    "items": ("Trang bị", "#38BDF8"),
    "trang bi": ("Trang bị", "#38BDF8"),
    "emblem": ("Ấn Tộc/Hệ", "#C084FC"),
    "trait": ("Ấn Tộc/Hệ", "#C084FC"),
    "an": ("Ấn Tộc/Hệ", "#C084FC"),
    "an toc/he": ("Ấn Tộc/Hệ", "#C084FC"),
    "reroll": ("Roll", "#34D399"),
    "roll": ("Roll", "#34D399"),
    "hero": ("Anh hùng", "#FDE047"),
    "anh hung": ("Anh hùng", "#FDE047"),
    "level": ("Lên cấp", "#60A5FA"),
    "len cap": ("Lên cấp", "#60A5FA"),
    "utility": ("Đa dụng", "#7DD3FC"),
    "da dung": ("Đa dụng", "#7DD3FC"),
}

_AUG_RARITY_STYLE: Dict[str, Tuple[str, str]] = {
    "silver": ("Bạc", "#CBD5E1"),
    "bac": ("Bạc", "#CBD5E1"),
    "1": ("Bạc", "#CBD5E1"),
    "gold": ("Vàng", "#FBBF24"),
    "vang": ("Vàng", "#FBBF24"),
    "2": ("Vàng", "#FBBF24"),
    "prismatic": ("Kim Cương", "#E879F9"),
    "kim cuong": ("Kim Cương", "#E879F9"),
    "3": ("Kim Cương", "#E879F9"),
}


class AugmentOverlay(_ClickThroughLayer):
    """Pure-QPainter Liquid Glass Click-Through Augment Advisor HUD (WDA_EXCLUDEFROMCAPTURE).

    Renders:
      - Centered Context Micro-Ribbon above cards (when clearing top Stage HUD)
      - Frosted Liquid Glass Advisor Cards anchored ABOVE each Augment card_rect (0px overlap with TFT card text)
      - Golden Hextech frame with 4 corner brackets around the #1 pick card (100% transparent interior)
      - Bottom Anchor Pill safely between card_bottom and TFT reroll_pt
    """

    def __init__(self) -> None:
        super().__init__()
        self._win: Dict[str, Any] = {}
        self._payload: Dict[str, Any] = {}
        self._choices: List[Dict[str, Any]] = []
        self._dpr: float = 1.0
        self._last_render_sig: Optional[Tuple] = None

    @staticmethod
    def _normalize_rarity(raw: Any) -> Tuple[str, str]:
        key = strip_accents(str(raw or "")).strip().lower()
        return _AUG_RARITY_STYLE.get(key, ("Vàng", "#FBBF24") if not key else (str(raw), "#CBD5E1"))

    @staticmethod
    def _normalize_category(raw: Any) -> Tuple[str, str]:
        txt = str(raw or "").strip()
        key = strip_accents(txt).lower()
        if key in _AUG_CATEGORY_STYLE:
            return _AUG_CATEGORY_STYLE[key]
        for k, val in _AUG_CATEGORY_STYLE.items():
            if k in key:
                return val
        return (txt[:12], "#7DD3FC")

    @staticmethod
    def _parse_avg_place(val: Any) -> Optional[float]:
        if val is None or val == "":
            return None
        try:
            s = str(val).strip().lstrip("#")
            f = float(s)
            if 1.0 <= f <= 8.5:
                return f
        except (TypeError, ValueError):
            pass
        return None

    @staticmethod
    def _resolve_badge(ch: Dict[str, Any]) -> Tuple[str, str]:
        is_best = bool(ch.get("is_best"))
        reroll = bool(ch.get("reroll_recommended"))
        pivot = str(ch.get("pivot_comp_title") or "").strip()
        tier = str(ch.get("tier") or "B").upper()
        action = str(ch.get("action") or "").strip().lower()
        raw_badge = str(ch.get("badge") or "").strip()

        if reroll:
            label = raw_badge if ("đổi" in raw_badge.lower() or "reroll" in raw_badge.lower()) else "↻ NÊN ĐỔI Ô NÀY"
            return (label, "#FB7185")
        if pivot or "pivot" in action or "xoay" in raw_badge.lower():
            label = raw_badge if raw_badge else "🔄 XOAY BÀI"
            return (label, "#C084FC")
        if raw_badge:
            if is_best or tier == "S+":
                return (raw_badge, "#FDE047")
            if tier == "S":
                return (raw_badge, "#F59E0B")
            if tier == "A":
                return (raw_badge, "#34D399")
            if tier in ("C", "D"):
                return (raw_badge, "#FB7185")
            return (raw_badge, "#38BDF8")
        if is_best and tier in ("S+", "S"):
            return ("★ CHỌN NGAY", "#FDE047")
        if tier == "S+":
            return ("★ CHỌN NGAY", "#FDE047")
        if tier == "S":
            return ("★ RẤT MẠNH", "#F59E0B")
        if tier == "A":
            return ("✓ NÊN LẤY", "#34D399")
        if tier in ("C", "D"):
            return ("↻ NÊN ĐỔI Ô NÀY", "#FB7185")
        return ("△ TẠM ĐƯỢC", "#38BDF8")

    @staticmethod
    def _extract_breakdown(ch: Dict[str, Any]) -> List[str]:
        raw_bd = ch.get("breakdown")
        lines: List[str] = []
        if isinstance(raw_bd, (list, tuple)):
            for item in raw_bd:
                if isinstance(item, dict):
                    txt = str(item.get("text") or item.get("label") or item.get("reason") or "").strip()
                else:
                    txt = str(item or "").strip()
                if txt:
                    lines.append(txt)
        elif isinstance(raw_bd, str) and raw_bd.strip():
            lines.extend([s.strip() for s in raw_bd.splitlines() if s.strip()])

        reason = str(ch.get("reason") or "").strip()
        if reason and not any(reason.lower() in ln.lower() for ln in lines):
            lines.append(reason)

        pivot = str(ch.get("pivot_comp_title") or "").strip()
        if pivot and len(lines) < 2:
            lines.append(f"✓ Có thể xoay bài: {pivot}")

        reroll_ev = ch.get("reroll_ev")
        if bool(ch.get("reroll_recommended")) and len(lines) < 2:
            if reroll_ev is not None:
                try:
                    ev_f = float(reroll_ev)
                    lines.append(f"⚠ Đổi ô này (+EV {ev_f:.1f}đ)" if ev_f > 0 else "⚠ Nên đổi để tìm lõi hợp bài hơn")
                except (TypeError, ValueError):
                    lines.append("⚠ Nên đổi để tìm lõi hợp bài hơn")
            else:
                lines.append("⚠ Nên đổi để tìm lõi hợp bài hơn")

        if not lines:
            lines.append("• Lõi đa dụng cân bằng")
        return lines[:2]

    @staticmethod
    def _line_color(line: str) -> QColor:
        s = line.lstrip()
        if s.startswith(("✓", "+", "★", "✅")):
            return QColor("#6EE7B7")
        if s.startswith(("-", "✕", "✖", "↻")):
            return QColor("#FDA4AF")
        if s.startswith("⚠"):
            return QColor("#FBBF24")
        return QColor("#CBD5E1")

    def _normalize_legacy_tags(self, tags: List[Any], win: Dict[str, Any]) -> Dict[str, Any]:
        aug_cards = win.get("augment_cards") or []
        choices: List[Dict[str, Any]] = []
        best_idx = 0
        best_score = -1.0
        for idx, item in enumerate(tags):
            if isinstance(item, dict):
                choices.append(dict(item))
                continue
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            rect = list(item[0]) if isinstance(item[0], (list, tuple)) and len(item[0]) == 4 else None
            txt = str(item[1] or "").strip()
            col_hex = str(item[2] or "#38BDF8") if len(item) >= 3 else "#38BDF8"

            tier = "A"
            m_tier = re.search(r"\b(S\+|S|A|B|C|D)\b", txt.upper())
            if m_tier:
                tier = m_tier.group(1)
            elif col_hex.upper() in ("#FDE047", "#F59E0B", "#FBBF24"):
                tier = "S"
            elif col_hex.upper() in ("#FB7185", "#EF4444"):
                tier = "C"

            score = {"S+": 94.0, "S": 88.0, "A": 76.0, "B": 65.0, "C": 52.0, "D": 42.0}.get(tier, 70.0)
            m_sc = re.search(r"(\d{2,3})\s*(?:đ|d|pt|%)", txt, flags=re.IGNORECASE)
            if m_sc:
                try:
                    score = float(m_sc.group(1))
                except ValueError:
                    pass

            card_meta = aug_cards[idx] if idx < len(aug_cards) else {}
            card_rect = card_meta.get("card_rect") or rect
            reroll_flag = ("đổi" in txt.lower() or "reroll" in txt.lower() or tier in ("C", "D"))
            if score > best_score:
                best_score = score
                best_idx = idx
            choices.append({
                "index": idx,
                "raw": txt,
                "name": txt,
                "en_name": "",
                "tier": tier,
                "score": score,
                "rarity": "",
                "badge": txt[:18],
                "reroll_recommended": reroll_flag,
                "is_best": False,
                "categories": [],
                "breakdown": [f"• {txt}"],
                "reason": txt,
                "card_rect": card_rect,
                "title_rect": rect,
                "reroll_pt": card_meta.get("reroll_pt"),
            })

        if choices and 0 <= best_idx < len(choices):
            if not any(bool(c.get("is_best")) for c in choices):
                choices[best_idx]["is_best"] = not bool(choices[best_idx].get("reroll_recommended"))
        return {
            "stage": "",
            "comp_title": "",
            "best_idx": best_idx,
            "choices": choices,
        }

    def show_tags(
        self,
        win: Dict[str, Any],
        tags: List[Tuple[List[int], str, str]],
        force_show: bool = False,
    ) -> None:
        """Legacy compatibility shim accepting [(rect, text, color_hex), ...]."""
        self.show_advice(win, tags, force_show=force_show)

    def show_advice(self, win: Dict[str, Any], payload: Any, force_show: bool = False) -> None:
        """Display rich Augment Advisor overlay (accepts rich dict payload OR legacy tuple list)."""
        win = dict(win or {})
        if not payload or (not force_show and not win.get("found")):
            self._payload = {}
            self._choices = []
            self._last_render_sig = None
            if self.isVisible():
                self.hide()
            return

        if isinstance(payload, dict):
            norm_payload = dict(payload)
            raw_choices = list(norm_payload.get("choices") or [])
        elif isinstance(payload, (list, tuple)):
            norm_payload = self._normalize_legacy_tags(list(payload), win)
            raw_choices = list(norm_payload.get("choices") or [])
        else:
            self._payload = {}
            self._choices = []
            self._last_render_sig = None
            if self.isVisible():
                self.hide()
            return

        if not raw_choices:
            self._payload = {}
            self._choices = []
            self._last_render_sig = None
            if self.isVisible():
                self.hide()
            return

        wl = int(win.get("left") or 0)
        wt = int(win.get("top") or 0)
        pw = max(640, int(win.get("width") or 1920))
        ph = max(400, int(win.get("height") or 1080))
        if force_show:
            self._dpr = 1.0
            target_rect = QRect(wl, wt, pw, ph)
            if self.geometry() != target_rect:
                self.setGeometry(target_rect)
        else:
            self._dpr = self.set_physical_geometry(wl, wt, pw, ph)

        aug_cards = win.get("augment_cards") or []
        best_idx = norm_payload.get("best_idx")
        reroll_indices = set(norm_payload.get("reroll_indices") or [])

        enriched: List[Dict[str, Any]] = []
        for pos, ch in enumerate(raw_choices[:3]):
            if not isinstance(ch, dict):
                continue
            entry = dict(ch)
            idx = int(entry.get("index", pos))
            card_meta = aug_cards[idx] if 0 <= idx < len(aug_cards) else (aug_cards[pos] if pos < len(aug_cards) else {})
            if not entry.get("card_rect"):
                entry["card_rect"] = card_meta.get("card_rect") or entry.get("title_rect")
            if not entry.get("title_rect"):
                entry["title_rect"] = card_meta.get("title_rect")
            if not entry.get("reroll_pt"):
                entry["reroll_pt"] = card_meta.get("reroll_pt")
            if "reroll_recommended" not in entry:
                entry["reroll_recommended"] = idx in reroll_indices
            if "is_best" not in entry and best_idx is not None:
                entry["is_best"] = (idx == int(best_idx))
            enriched.append(entry)

        if not enriched:
            self._payload = {}
            self._choices = []
            self._last_render_sig = None
            if self.isVisible():
                self.hide()
            return

        def _t_seq(val: Any) -> Tuple[Any, ...]:
            return tuple(val) if isinstance(val, (list, tuple)) else ()

        sc_raw = round(float(win.get("hud_scale") or win.get("scale") or 1.0), 3)
        choices_sig = tuple(
            (
                _t_seq(ch.get("card_rect")),
                _t_seq(ch.get("title_rect")),
                _t_seq(ch.get("reroll_rect")),
                _t_seq(ch.get("reroll_pt")),
                bool(ch.get("is_best")),
                bool(ch.get("reroll_recommended")),
                str(ch.get("tier") or ""),
                str(ch.get("score") if ch.get("score") is not None else ""),
                str(ch.get("avg_place") if ch.get("avg_place") is not None else ""),
                str(ch.get("meta_tier") or ""),
                str(ch.get("rarity") or ""),
                tuple(ch.get("categories") or ())
                if isinstance(ch.get("categories"), (list, tuple))
                else (str(ch.get("categories") or ""),),
                str(ch.get("name") or ""),
                str(ch.get("badge") or ""),
                str(ch.get("action") or ""),
                str(ch.get("pivot_comp_title") or ""),
                tuple(self._extract_breakdown(ch)),
            )
            for ch in enriched
        )
        sig = (
            wl,
            wt,
            pw,
            ph,
            round(float(self._dpr or 1.0), 3),
            sc_raw,
            str(norm_payload.get("stage") or ""),
            str(norm_payload.get("comp_title") or ""),
            choices_sig,
        )
        if self.isVisible() and sig == self._last_render_sig:
            return

        self._win = win
        self._payload = norm_payload
        self._choices = enriched
        self._last_render_sig = sig
        if not self.isVisible():
            self.show()
        self.update()

    @staticmethod
    def _draw_pill(
        p: QPainter,
        rect: QRectF,
        text: str,
        bg: QColor,
        fg: QColor,
        border: QColor,
        radius: float = 6.0,
        border_w: float = 1.0,
    ) -> None:
        p.setBrush(bg)
        p.setPen(QPen(border, border_w) if border_w > 0 else Qt.PenStyle.NoPen)
        p.drawRoundedRect(rect, radius, radius)
        p.setPen(fg)
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    @staticmethod
    def _draw_gold_card_frame(p: QPainter, rect: QRectF, sc: float) -> None:
        """Draw luminous Hextech gold frame + 4 corner brackets with 100% transparent interior."""
        r = max(8.0, 12.0 * sc)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # Outer soft gold glow layers
        p.setPen(QPen(QColor(253, 224, 71, 44), max(5.0, 8.0 * sc)))
        p.drawRoundedRect(rect.adjusted(-2.5 * sc, -2.5 * sc, 2.5 * sc, 2.5 * sc), r + 2.0 * sc, r + 2.0 * sc)
        p.setPen(QPen(QColor(253, 224, 71, 95), max(2.8, 4.0 * sc)))
        p.drawRoundedRect(rect.adjusted(-1.0 * sc, -1.0 * sc, 1.0 * sc, 1.0 * sc), r + 0.8 * sc, r + 0.8 * sc)

        # Crisp #FDE047 primary border
        p.setPen(QPen(QColor("#FDE047"), max(1.8, 2.2 * sc)))
        p.drawRoundedRect(rect, r, r)

        # 4 Hextech corner brackets
        bl = max(14.0, 20.0 * sc)
        off = 2.5 * sc
        x1, y1, x2, y2 = rect.left() - off, rect.top() - off, rect.right() + off, rect.bottom() + off
        p.setPen(QPen(QColor("#FEF08A"), max(2.4, 3.0 * sc), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        # Top-left
        p.drawLine(QPointF(x1, y1 + bl), QPointF(x1, y1))
        p.drawLine(QPointF(x1, y1), QPointF(x1 + bl, y1))
        # Top-right
        p.drawLine(QPointF(x2 - bl, y1), QPointF(x2, y1))
        p.drawLine(QPointF(x2, y1), QPointF(x2, y1 + bl))
        # Bottom-left
        p.drawLine(QPointF(x1, y2 - bl), QPointF(x1, y2))
        p.drawLine(QPointF(x1, y2), QPointF(x1 + bl, y2))
        # Bottom-right
        p.drawLine(QPointF(x2 - bl, y2), QPointF(x2, y2))
        p.drawLine(QPointF(x2, y2), QPointF(x2, y2 - bl))

    def paintEvent(self, _ev) -> None:
        if not self._choices or not self._win:
            return
        wl = int(self._win.get("left") or 0)
        wt = int(self._win.get("top") or 0)
        dpr = max(1.0, float(self._dpr or 1.0))
        sc = max(0.55, float(self._win.get("hud_scale") or self._win.get("scale") or 1.0) / dpr)

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        min_panel_y: Optional[float] = None
        span_left: Optional[float] = None
        span_right: Optional[float] = None

        for ch in self._choices:
            raw_rect = ch.get("card_rect") or ch.get("title_rect")
            if not raw_rect or len(raw_rect) < 4:
                continue
            cx_l = (float(raw_rect[0]) - wl) / dpr
            cy_t = (float(raw_rect[1]) - wt) / dpr
            cw = max(80.0 * sc, float(raw_rect[2]) / dpr)
            ch_h = max(40.0 * sc, float(raw_rect[3]) / dpr)
            card_rect = QRectF(cx_l, cy_t, cw, ch_h)
            card_cx = card_rect.center().x()

            is_best = bool(ch.get("is_best"))
            reroll = bool(ch.get("reroll_recommended"))
            tier = str(ch.get("tier") or "B").upper()
            tier_hex = TIER_COLORS.get(tier, "#38BDF8")
            tier_col = QColor(tier_hex)

            # 1) Golden highlight frame on #1 pick card (transparent interior!)
            if is_best and not reroll:
                self._draw_gold_card_frame(p, card_rect, sc)
            elif reroll:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(251, 113, 133, 145), max(1.3, 1.6 * sc), Qt.PenStyle.DashLine))
                p.drawRoundedRect(card_rect, max(8.0, 11.0 * sc), max(8.0, 11.0 * sc))

            # 2) Frosted Liquid Glass Advisor Card anchored ABOVE card_rect
            panel_w = max(cw, 286.0 * sc)
            panel_h = 118.0 * sc
            panel_x = max(6.0 * sc, min(self.width() - panel_w - 6.0 * sc, card_cx - panel_w / 2.0))
            panel_y = max(44.0 * sc, card_rect.top() - panel_h - 10.0 * sc)
            panel_rect = QRectF(panel_x, panel_y, panel_w, panel_h)

            if min_panel_y is None or panel_y < min_panel_y:
                min_panel_y = panel_y
            if span_left is None or panel_x < span_left:
                span_left = panel_x
            if span_right is None or panel_x + panel_w > span_right:
                span_right = panel_x + panel_w

            # Frosted glass backdrop + specular top rim
            grad = QLinearGradient(panel_x, panel_y, panel_x, panel_y + panel_h)
            if is_best and not reroll:
                grad.setColorAt(0.0, QColor(24, 28, 44, 238))
                grad.setColorAt(1.0, QColor(8, 13, 24, 245))
                bd_col = QColor("#FDE047")
                bd_w = max(1.5, 1.8 * sc)
            elif reroll:
                grad.setColorAt(0.0, QColor(28, 14, 26, 234))
                grad.setColorAt(1.0, QColor(10, 12, 22, 242))
                bd_col = QColor(251, 113, 133, 195)
                bd_w = max(1.2, 1.4 * sc)
            else:
                grad.setColorAt(0.0, QColor(12, 22, 40, 232))
                grad.setColorAt(1.0, QColor(6, 12, 24, 242))
                bd_col = QColor(tier_col.red(), tier_col.green(), tier_col.blue(), 165)
                bd_w = max(1.1, 1.3 * sc)

            rad = max(8.0, 12.0 * sc)
            p.setBrush(grad)
            p.setPen(QPen(bd_col, bd_w))
            p.drawRoundedRect(panel_rect, rad, rad)

            # Top glass specular glint
            p.setPen(QPen(QColor(255, 255, 255, 62), 1.0))
            p.drawLine(
                QPointF(panel_x + rad, panel_y + 1.0),
                QPointF(panel_x + panel_w - rad, panel_y + 1.0),
            )

            pad_x = 9.0 * sc
            inner_l = panel_x + pad_x
            inner_r = panel_x + panel_w - pad_x
            inner_w = max(60.0, inner_r - inner_l)

            # ---- Row 1: Tier Pill + Score + Meta Avg/Tier + Right-aligned Action Badge ----
            r1_y = panel_y + 7.0 * sc
            r1_h = 24.0 * sc

            badge_txt, badge_hex = self._resolve_badge(ch)
            badge_col = QColor(badge_hex)
            f_badge = QFont("Segoe UI", max(7, int(round(8.2 * sc))), QFont.Weight.Black)
            p.setFont(f_badge)
            fm_badge = QFontMetrics(f_badge)
            badge_max_w = inner_w * 0.48
            badge_elided = fm_badge.elidedText(badge_txt, Qt.TextElideMode.ElideRight, int(badge_max_w - 10 * sc))
            badge_w = min(badge_max_w, fm_badge.horizontalAdvance(badge_elided) + 12.0 * sc)
            badge_rect = QRectF(inner_r - badge_w, r1_y + 1.0 * sc, badge_w, r1_h - 2.0 * sc)
            badge_bg = QColor(badge_col.red(), badge_col.green(), badge_col.blue(), 46)
            self._draw_pill(p, badge_rect, badge_elided, badge_bg, badge_col, QColor(badge_col.red(), badge_col.green(), badge_col.blue(), 185), radius=6.0 * sc)

            # Tier Pill (left)
            f_tier = QFont("Segoe UI", max(8, int(round(9.5 * sc))), QFont.Weight.Black)
            p.setFont(f_tier)
            fm_tier = QFontMetrics(f_tier)
            tier_w = max(28.0 * sc, fm_tier.horizontalAdvance(tier) + 12.0 * sc)
            tier_rect = QRectF(inner_l, r1_y, tier_w, r1_h)
            tier_bg = QColor(tier_col.red(), tier_col.green(), tier_col.blue(), 44)
            self._draw_pill(p, tier_rect, tier, tier_bg, tier_col, tier_col, radius=6.5 * sc, border_w=1.3)

            # Score (e.g. 94đ)
            cur_x = tier_rect.right() + 6.0 * sc
            try:
                sc_val = float(ch.get("score") or 0.0)
            except (TypeError, ValueError):
                sc_val = 0.0
            score_txt = f"{sc_val:.0f}đ"
            f_score = QFont("Segoe UI", max(8, int(round(10.0 * sc))), QFont.Weight.Black)
            p.setFont(f_score)
            fm_score = QFontMetrics(f_score)
            score_w = fm_score.horizontalAdvance(score_txt) + 4.0 * sc
            p.setPen(QColor("#F8FAFC"))
            p.drawText(QRectF(cur_x, r1_y, score_w, r1_h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, score_txt)
            cur_x += score_w + 5.0 * sc

            # Optional Meta Avg (#3.98) or Meta Tier (Meta S)
            avg_val = self._parse_avg_place(ch.get("avg_place"))
            meta_tier = str(ch.get("meta_tier") or "").strip().upper()
            meta_txt = f"#{avg_val:.2f}" if avg_val is not None else (f"Meta {meta_tier}" if meta_tier else "")
            if meta_txt:
                f_meta = QFont("Segoe UI", max(7, int(round(7.8 * sc))), QFont.Weight.Bold)
                p.setFont(f_meta)
                fm_meta = QFontMetrics(f_meta)
                meta_w = fm_meta.horizontalAdvance(meta_txt) + 10.0 * sc
                if cur_x + meta_w <= badge_rect.left() - 4.0 * sc:
                    meta_rect = QRectF(cur_x, r1_y + 2.5 * sc, meta_w, r1_h - 5.0 * sc)
                    self._draw_pill(
                        p,
                        meta_rect,
                        meta_txt,
                        QColor(30, 58, 138, 95),
                        QColor("#BAE6FD"),
                        QColor(56, 189, 248, 120),
                        radius=5.0 * sc,
                    )

            # ---- Row 2: Up to 3 Category Chips + Right-aligned Rarity Tag ----
            r2_y = panel_y + 35.0 * sc
            r2_h = 19.0 * sc
            f_chip = QFont("Segoe UI", max(7, int(round(7.5 * sc))), QFont.Weight.Bold)
            p.setFont(f_chip)
            fm_chip = QFontMetrics(f_chip)

            rarity_raw = ch.get("rarity") or ""
            rar_lbl, rar_hex = self._normalize_rarity(rarity_raw)
            rar_col = QColor(rar_hex)
            rar_w = fm_chip.horizontalAdvance(rar_lbl) + 12.0 * sc
            rar_rect = QRectF(inner_r - rar_w, r2_y, rar_w, r2_h)
            self._draw_pill(
                p,
                rar_rect,
                rar_lbl,
                QColor(rar_col.red(), rar_col.green(), rar_col.blue(), 36),
                rar_col,
                QColor(rar_col.red(), rar_col.green(), rar_col.blue(), 145),
                radius=5.5 * sc,
            )

            cats_raw = ch.get("categories") or []
            if isinstance(cats_raw, str):
                cats_raw = [cats_raw]
            chip_x = inner_l
            chip_limit = rar_rect.left() - 5.0 * sc
            drawn_chips = 0
            for cat in list(cats_raw)[:3]:
                c_lbl, c_hex = self._normalize_category(cat)
                if not c_lbl:
                    continue
                cw_pill = fm_chip.horizontalAdvance(c_lbl) + 10.0 * sc
                if chip_x + cw_pill > chip_limit:
                    break
                cc = QColor(c_hex)
                self._draw_pill(
                    p,
                    QRectF(chip_x, r2_y, cw_pill, r2_h),
                    c_lbl,
                    QColor(cc.red(), cc.green(), cc.blue(), 34),
                    cc,
                    QColor(cc.red(), cc.green(), cc.blue(), 125),
                    radius=5.0 * sc,
                )
                chip_x += cw_pill + 4.0 * sc
                drawn_chips += 1

            if drawn_chips == 0:
                name_hint = str(ch.get("name") or "").strip()
                if name_hint:
                    el_name = fm_chip.elidedText(name_hint, Qt.TextElideMode.ElideRight, int(max(30.0, chip_limit - chip_x)))
                    p.setPen(QColor("#E2E8F0"))
                    p.drawText(QRectF(chip_x, r2_y, max(30.0, chip_limit - chip_x), r2_h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, el_name)

            # ---- 1px Glass Divider ----
            div_y = panel_y + 59.0 * sc
            p.setPen(QPen(QColor(255, 255, 255, 36), 1.0))
            p.drawLine(QPointF(inner_l, div_y), QPointF(inner_r, div_y))

            # ---- Row 3 & Row 4: 2 Elided Vietnamese Breakdown Lines ----
            lines = self._extract_breakdown(ch)
            f_line = QFont("Segoe UI", max(7, int(round(8.2 * sc))), QFont.Weight.DemiBold)
            p.setFont(f_line)
            fm_line = QFontMetrics(f_line)
            for li, raw_line in enumerate(lines[:2]):
                txt = raw_line.strip()
                if txt and txt[0] not in ("✓", "+", "★", "✅", "⚠", "-", "✕", "✖", "↻", "•"):
                    txt = f"• {txt}"
                elided = fm_line.elidedText(txt, Qt.TextElideMode.ElideRight, int(inner_w))
                ly = panel_y + (64.0 + li * 23.0) * sc
                p.setPen(self._line_color(txt))
                p.drawText(
                    QRectF(inner_l, ly, inner_w, 21.0 * sc),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    elided,
                )

            # 3) Bottom Anchor Pill (card_bottom + 6*sc, height 22*sc — safely above reroll_pt!)
            anchor_txt = ""
            anchor_bg = QColor(15, 23, 42, 230)
            anchor_fg = QColor("#FFFFFF")
            anchor_bd = QColor("#38BDF8")
            if reroll:
                anchor_txt = "↻ NÊN ĐỔI Ô NÀY"
                anchor_bg = QColor(190, 18, 60, 228)
                anchor_fg = QColor("#FFF1F2")
                anchor_bd = QColor("#FDA4AF")
            elif is_best:
                anchor_txt = "★ #1 KHUYÊN CHỌN"
                anchor_bg = QColor(245, 158, 11, 236)
                anchor_fg = QColor("#061222")
                anchor_bd = QColor("#FEF08A")

            if anchor_txt:
                pill_h = 22.0 * sc
                rr = ch.get("reroll_rect")
                reroll_pt = ch.get("reroll_pt")
                if isinstance(rr, (list, tuple)) and len(rr) >= 4:
                    # Place cleanly BELOW TFT's Reroll button (0px collision on 1080p/1200p/1440p/900p!)
                    pill_y = (float(rr[1] + rr[3]) - wt) / dpr + 6.0 * sc
                elif isinstance(reroll_pt, (list, tuple)) and len(reroll_pt) >= 2:
                    pill_y = (float(reroll_pt[1]) - wt) / dpr + 29.0 * sc
                else:
                    pill_y = card_rect.bottom() + 6.0 * sc
                pill_y = min(self.height() - pill_h - 6.0 * sc, pill_y)
                f_anc = QFont("Segoe UI", max(7, int(round(8.5 * sc))), QFont.Weight.Black)
                p.setFont(f_anc)
                fm_anc = QFontMetrics(f_anc)
                anc_w = max(138.0 * sc, fm_anc.horizontalAdvance(anchor_txt) + 22.0 * sc)
                anc_x = max(6.0 * sc, min(self.width() - anc_w - 6.0 * sc, card_cx - anc_w / 2.0))
                self._draw_pill(
                    p,
                    QRectF(anc_x, pill_y, anc_w, pill_h),
                    anchor_txt,
                    anchor_bg,
                    anchor_fg,
                    anchor_bd,
                    radius=8.5 * sc,
                    border_w=1.4,
                )

        # 4) Centered Context Micro-Ribbon (panel_y - 24*sc if panel_y > 68*sc)
        if min_panel_y is not None and min_panel_y > 68.0 * sc:
            stage_s = str(self._payload.get("stage") or "").strip() or "2-1"
            comp_s = str(self._payload.get("comp_title") or "").strip() or "Linh hoạt"
            rib_txt = f"⚡ CỐ VẤN LÕI • Vòng {stage_s} • {comp_s}"
            f_rib = QFont("Segoe UI", max(7, int(round(8.2 * sc))), QFont.Weight.Black)
            p.setFont(f_rib)
            fm_rib = QFontMetrics(f_rib)
            max_rib_w = max(240.0 * sc, self.width() - 40.0 * sc)
            rib_elided = fm_rib.elidedText(rib_txt, Qt.TextElideMode.ElideRight, int(max_rib_w - 22.0 * sc))
            rib_w = min(max_rib_w, fm_rib.horizontalAdvance(rib_elided) + 24.0 * sc)
            rib_h = 20.0 * sc
            rib_cx = (span_left + span_right) / 2.0 if (span_left is not None and span_right is not None) else (self.width() / 2.0)
            rib_x = max(10.0 * sc, min(self.width() - rib_w - 10.0 * sc, rib_cx - rib_w / 2.0))
            rib_y = min_panel_y - 24.0 * sc
            self._draw_pill(
                p,
                QRectF(rib_x, rib_y, rib_w, rib_h),
                rib_elided,
                QColor(8, 16, 32, 228),
                QColor("#E0F2FE"),
                QColor(56, 189, 248, 155),
                radius=9.0 * sc,
                border_w=1.1,
            )


# ---------------------------------------------------------------------------
# 6. Unified HUD Manager
# ---------------------------------------------------------------------------
class HUDManager:
    """Manages all 7 click-through in-game HUD overlays cleanly from the GUI thread."""

    def __init__(self, cfg: BotConfig, runner: BotRunner) -> None:
        from ..agent.shadow_hud import ShadowAgentHUD

        self.cfg = cfg
        self.runner = runner
        self.pool_enabled = cfg.show_pool_hud
        self.shadow_hud_enabled = cfg.agent_shadow_hud
        self.board_grid_visible = False
        self._ghost_map: Dict[Tuple[int, int], str] = {}
        self._last_aug_payload: Any = None
        self._last_armory_tags: list = []
        self._last_step_guide: Dict[str, Any] = {}
        self._is_tft_fg: bool = False
        self._dnd_mode: bool = bool(cfg.dnd_mode)
        self._fg_pending_hide: bool = False
        self._overlays_hidden_by_fg: bool = True
        self._signals_disconnected: bool = False

        self.pool_overlay = PoolWinOverlay()
        self.board_overlay = BoardGridGhostOverlay()
        self.item_hud = ItemCraftHUD()
        self.item_hud.shadow_hud_active = self.shadow_hud_enabled
        self.scout_toast = ScoutToastHUD()
        self.augment_overlay = AugmentOverlay()
        self.armory_overlay = CardTagOverlay()
        self.shadow_hud = ShadowAgentHUD()

        # 2-tick / 400ms debounce before hiding WDA overlays on transient TFT focus flicker (prevents DX12 MPO flashes)
        self._fg_hide_timer = QTimer(self.pool_overlay)
        self._fg_hide_timer.setSingleShot(True)
        self._fg_hide_timer.timeout.connect(self._on_fg_hide_timeout)

        self.runner.pool_hud_signal.connect(self._on_pool_update)
        self.runner.item_hud_signal.connect(self._on_item_advice)
        self.runner.augment_hud_signal.connect(self._on_augment_tags)
        if hasattr(self.runner, "armory_hud_signal"):
            self.runner.armory_hud_signal.connect(self._on_armory_tags)
        self.runner.scout_toast_signal.connect(self._on_scout_report)
        self.runner.shadow_plan_signal.connect(self._on_shadow_plan)
        if hasattr(self.runner, "step_guide_signal"):
            self.runner.step_guide_signal.connect(self._on_step_guide)

    def _all_overlays(self) -> Tuple[QWidget, ...]:
        return (
            self.pool_overlay,
            self.board_overlay,
            self.item_hud,
            self.scout_toast,
            self.augment_overlay,
            self.armory_overlay,
            self.shadow_hud,
        )

    def _hide_all(self) -> None:
        for ov in self._all_overlays():
            if ov.isVisible():
                ov.hide()

    def _on_fg_hide_timeout(self) -> None:
        self._fg_pending_hide = False
        if not self._is_tft_fg:
            self._overlays_hidden_by_fg = True
            self._hide_all()

    def set_dnd_mode(self, enabled: bool) -> None:
        self._dnd_mode = bool(enabled)
        if not self._is_tft_fg:
            if self._fg_hide_timer.isActive():
                self._fg_hide_timer.stop()
            self._fg_pending_hide = False
            self._overlays_hidden_by_fg = True
            self._hide_all()

    def set_foreground(self, is_fg: bool, is_app_fg: bool = False, immediate: bool = False) -> None:
        new_fg = bool(is_fg)
        self._is_tft_fg = new_fg
        if new_fg and self._is_tft_fg_live():
            was_pending = self._fg_pending_hide
            if self._fg_hide_timer.isActive():
                self._fg_hide_timer.stop()
            self._fg_pending_hide = False
            if self._overlays_hidden_by_fg or was_pending:
                self._overlays_hidden_by_fg = False
                if self.board_grid_visible and self._is_tft_fg_live():
                    self.refresh_board_grid()
                if self.pool_enabled and self._last_aug_payload and self._is_tft_fg_live():
                    self.augment_overlay.show_advice(self.runner.roi.last_window, self._last_aug_payload)
                if self.pool_enabled and self._last_armory_tags and self._is_tft_fg_live():
                    self.armory_overlay.show_tags(self.runner.roi.last_window, self._last_armory_tags)
            return

        self._is_tft_fg = False
        # Transitioning to non-TFT foreground: hide immediately on explicit DND/minimize/app-fg or already hidden;
        # otherwise wait 400ms (2 ticks) so transient UE 5.7/DWM focus flickers never hide+reshow WDA overlays.
        if immediate or bool(is_app_fg) or self._overlays_hidden_by_fg:
            if self._fg_hide_timer.isActive():
                self._fg_hide_timer.stop()
            self._fg_pending_hide = False
            self._overlays_hidden_by_fg = True
            self._hide_all()
        elif not self._fg_hide_timer.isActive():
            self._fg_pending_hide = True
            self._fg_hide_timer.start(400)

    def set_shadow_hud_enabled(self, enabled: bool) -> None:
        self.shadow_hud_enabled = bool(enabled)
        self.item_hud.shadow_hud_active = self.shadow_hud_enabled
        if not self.shadow_hud_enabled:
            self.shadow_hud.hide()

    def set_pool_hud_enabled(self, enabled: bool) -> None:
        self.pool_enabled = enabled
        if not enabled:
            self.pool_overlay.hide()
            self.item_hud.hide()
            self.augment_overlay.hide()
            self.armory_overlay.hide()
        elif self._last_step_guide:
            self.pool_overlay.update_step_guide(self._last_step_guide)

    def _is_tft_fg_live(self) -> bool:
        return bool(self._is_tft_fg and self.runner.roi.is_tft_foreground())

    def set_board_grid_visible(self, visible: bool) -> None:
        self.board_grid_visible = visible
        if visible:
            if self._is_tft_fg_live():
                self.refresh_board_grid()
        else:
            self.board_overlay.hide()

    def set_ghost_board(self, ghost_map: Dict[Tuple[int, int], str]) -> None:
        self._ghost_map = dict(ghost_map)
        if self.board_grid_visible and self._is_tft_fg_live():
            self.refresh_board_grid()

    def refresh_board_grid(self) -> None:
        if not self._is_tft_fg_live():
            self.board_overlay.hide()
            return
        win = self.runner.roi.find_tft_window()
        if not win.get("found"):
            self.board_overlay.hide()
            return
        hexes = self.runner._get_active_board_hexes(win)
        self.board_overlay.set_state(win, hexes, self._ghost_map)
        if self.board_grid_visible and self._is_tft_fg_live():
            if not self.board_overlay.isVisible():
                self.board_overlay.show()
        else:
            self.board_overlay.hide()

    def _on_step_guide(self, guide: Any) -> None:
        payload = dict(guide) if isinstance(guide, dict) else {}
        filtered = {
            "step_summary_vi": str(payload.get("step_summary_vi") or payload.get("summary_vi") or "").strip(),
            "unlock_badge_vi": str(payload.get("unlock_badge_vi") or payload.get("unlock_mission_vi") or "").strip(),
            "unlock_done": bool(payload.get("unlock_done", False)),
        }
        self._last_step_guide = filtered
        if self.pool_enabled:
            self.pool_overlay.update_step_guide(filtered)

    def _on_pool_update(self, summary: Dict[str, Any]) -> None:
        is_fg = bool(summary.get("foreground", True) and (summary.get("window") or {}).get("found"))
        if is_fg and not self.runner.roi.is_tft_foreground():
            is_fg = False
        self.set_foreground(is_fg)
        if not self._is_tft_fg_live():
            if not self._fg_pending_hide and self.pool_overlay.isVisible():
                self.pool_overlay.hide()
            return
        if self.pool_enabled:
            self.pool_overlay.update_snapshot(summary)
        if self.board_grid_visible:
            self.refresh_board_grid()

    def _on_item_advice(self, advice: List[Dict[str, Any]]) -> None:
        if not self._is_tft_fg_live():
            if not self._fg_pending_hide and self.item_hud.isVisible():
                self.item_hud.hide()
            return
        if self.pool_enabled:
            self.item_hud.shadow_hud_active = self.shadow_hud_enabled
            self.item_hud.update_advice(self.runner.roi.last_window, advice)

    def _on_augment_tags(self, payload: Any) -> None:
        has_data = bool(payload.get("choices")) if isinstance(payload, dict) else bool(payload)
        self._last_aug_payload = payload if has_data else None
        if not self._is_tft_fg_live():
            if not self._fg_pending_hide and self.augment_overlay.isVisible():
                self.augment_overlay.hide()
            return
        if self.pool_enabled and has_data:
            self.augment_overlay.show_advice(self.runner.roi.last_window, payload)
        else:
            if self.augment_overlay.isVisible():
                self.augment_overlay.hide()

    def _on_armory_tags(self, tags: list) -> None:
        self._last_armory_tags = list(tags) if tags else []
        if not self._is_tft_fg_live():
            if not self._fg_pending_hide and self.armory_overlay.isVisible():
                self.armory_overlay.hide()
            return
        if self.pool_enabled and tags:
            self.armory_overlay.show_tags(self.runner.roi.last_window, tags)
        else:
            if self.armory_overlay.isVisible():
                self.armory_overlay.hide()

    def _on_scout_report(self, report: Dict[str, Any]) -> None:
        if not self._is_tft_fg_live():
            if not self._fg_pending_hide and self.scout_toast.isVisible():
                self.scout_toast.hide()
            return
        self.scout_toast.show_report(self.runner.roi.last_window, report)

    def _on_shadow_plan(self, payload: Dict[str, Any]) -> None:
        if not self.shadow_hud_enabled:
            if self.shadow_hud.isVisible():
                self.shadow_hud.hide()
            return
        if not self._is_tft_fg_live():
            if not self._fg_pending_hide and self.shadow_hud.isVisible():
                self.shadow_hud.hide()
            return
        self.shadow_hud.set_plan(
            payload.get("window") or {},
            payload.get("actions") or [],
            phase=str(payload.get("phase") or "planning"),
            safe_mode=bool(payload.get("safe_mode", True)),
            foreground=bool(payload.get("foreground", True)),
        )

    def close_all(self) -> None:
        if not self._signals_disconnected:
            self._signals_disconnected = True
            for sig_name, slot in (
                ("pool_hud_signal", self._on_pool_update),
                ("item_hud_signal", self._on_item_advice),
                ("augment_hud_signal", self._on_augment_tags),
                ("armory_hud_signal", self._on_armory_tags),
                ("scout_toast_signal", self._on_scout_report),
                ("shadow_plan_signal", self._on_shadow_plan),
                ("step_guide_signal", self._on_step_guide),
            ):
                sig = getattr(self.runner, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect(slot)
                    except (RuntimeError, TypeError):
                        pass
        if self._fg_hide_timer.isActive():
            self._fg_hide_timer.stop()
        self._fg_pending_hide = False
        for ov in self._all_overlays():
            ov.close()
