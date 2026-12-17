"""Pure-QPainter Click-Through (WDA_EXCLUDEFROMCAPTURE) In-Game HUD Overlays."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..config import BotConfig
from ..data.game_constants import BASE_COMPONENTS_VI, ITEM_VI_NAMES
from ..engine.bot_runner import BotRunner
from ..theme import apply_win32_click_through


class _ClickThroughLayer(QWidget):
    """Base frameless click-through QPainter overlay excluded from MSS screen capture."""

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set_physical_geometry(self, left: int, top: int, width: int, height: int) -> float:
        """Convert Win32 physical pixels into target-screen Qt logical geometry (125%/150% DPI & multi-monitor safe)."""
        cx = left + width // 2
        cy = top + height // 2
        screens = QGuiApplication.screens()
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
            if self.windowHandle() is not None:
                self.windowHandle().setScreen(scr)
            self.setGeometry(lx, ly, lw, lh)
            return dpr

        dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))
        self.setGeometry(
            int(round(left / dpr)),
            int(round(top / dpr)),
            max(1, int(round(width / dpr))),
            max(1, int(round(height / dpr))),
        )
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

    def update_snapshot(self, summary: Dict[str, Any]) -> None:
        self._data = summary
        win = summary.get("window") or {}
        if not win.get("found") or not summary.get("foreground", True):
            self.hide()
            return
        self._dpr = self.set_physical_geometry(int(win["left"]), int(win["top"]), int(win["width"]), int(win["height"]))
        if not self.isVisible():
            self.show()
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

    def set_state(self, win: Dict[str, Any], hexes: Dict[Tuple[int, int], Tuple[int, int]], ghost: Dict[Tuple[int, int], str]) -> None:
        self._win = win
        self._hexes = hexes
        self._ghost = ghost
        if win.get("found"):
            self._dpr = self.set_physical_geometry(
                int(win["left"]), int(win["top"]), int(win["width"]), int(win["height"])
            )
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

    def update_advice(self, win: Dict[str, Any], advice: List[Dict[str, Any]]) -> None:
        self._advice = advice
        if not win.get("found") or not advice:
            self.hide()
            return
        sc = float(win.get("scale") or 1.0)
        self._win_scale = sc
        w = int(310 * sc)
        h = int((28 + len(advice) * 28) * sc)
        y_off = 162 * sc if self.shadow_hud_active else 58 * sc
        self._dpr = self.set_physical_geometry(
            int(win["left"] + 16 * sc),
            int(win["top"] + y_off),
            w,
            h,
        )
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

        p.setFont(QFont("Segoe UI", max(7, int(round(8 * ui_sc))), QFont.Weight.DemiBold))
        for i, a in enumerate(self._advice):
            y = int((38 + i * 26) * ui_sc)
            comps = a.get("components") or []
            comp_str = " + ".join(BASE_COMPONENTS_VI.get(c, c)[:7] for c in comps)
            txt = f"[{a['tag']}] {a['champ_name']} ← {a['item_name']}" + (f" ({comp_str})" if comp_str else "")
            p.setPen(QColor("#6EE7B7") if "BIS" in a["tag"] else QColor("#FDE68A"))
            p.drawText(int(10 * ui_sc), y, txt[:48])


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

    def show_tags(self, win: Dict[str, Any], tags: List[Tuple[List[int], str, str]]) -> None:
        if not win.get("found") or not tags:
            self.hide()
            return
        wl, wt = int(win["left"]), int(win["top"])
        dpr = self.set_physical_geometry(wl, wt, int(win["width"]), int(win["height"]))
        self._dpr = dpr
        self._tags = [
            (
                QRect(
                    int(round((r[0] - wl) / dpr)),
                    int(round((r[1] - wt) / dpr)),
                    max(1, int(round(r[2] / dpr))),
                    max(1, int(round(r[3] / dpr))),
                ),
                txt,
                QColor(col),
            )
            for r, txt, col in tags
        ]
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
        self._is_tft_fg: bool = False
        self._dnd_mode: bool = bool(cfg.dnd_mode)

        self.pool_overlay = PoolWinOverlay()
        self.board_overlay = BoardGridGhostOverlay()
        self.item_hud = ItemCraftHUD()
        self.item_hud.shadow_hud_active = self.shadow_hud_enabled
        self.scout_toast = ScoutToastHUD()
        self.augment_overlay = CardTagOverlay()
        self.armory_overlay = CardTagOverlay()
        self.shadow_hud = ShadowAgentHUD()

        self.runner.pool_hud_signal.connect(self._on_pool_update)
        self.runner.item_hud_signal.connect(self._on_item_advice)
        self.runner.augment_hud_signal.connect(self._on_augment_tags)
        if hasattr(self.runner, "armory_hud_signal"):
            self.runner.armory_hud_signal.connect(self._on_armory_tags)
        self.runner.scout_toast_signal.connect(self._on_scout_report)
        self.runner.shadow_plan_signal.connect(self._on_shadow_plan)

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

    def set_dnd_mode(self, enabled: bool) -> None:
        self._dnd_mode = bool(enabled)
        if not self._is_tft_fg:
            self._hide_all()

    def set_foreground(self, is_fg: bool) -> None:
        was_fg = self._is_tft_fg
        self._is_tft_fg = bool(is_fg)
        if not self._is_tft_fg:
            self._hide_all()
        elif not was_fg and self.board_grid_visible:
            self.refresh_board_grid()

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

    def _on_pool_update(self, summary: Dict[str, Any]) -> None:
        is_fg = bool(summary.get("foreground", True) and (summary.get("window") or {}).get("found"))
        if is_fg and not self.runner.roi.is_tft_foreground():
            is_fg = False
        self.set_foreground(is_fg)
        if not self._is_tft_fg_live():
            self.pool_overlay.hide()
            return
        if self.pool_enabled:
            self.pool_overlay.update_snapshot(summary)
        if self.board_grid_visible:
            self.refresh_board_grid()

    def _on_item_advice(self, advice: List[Dict[str, Any]]) -> None:
        if not self._is_tft_fg_live():
            self.item_hud.hide()
            return
        if self.pool_enabled:
            self.item_hud.shadow_hud_active = self.shadow_hud_enabled
            self.item_hud.update_advice(self.runner.roi.last_window, advice)

    def _on_augment_tags(self, tags: list) -> None:
        if not self._is_tft_fg_live():
            self.augment_overlay.hide()
            return
        if self.pool_enabled and tags:
            self.augment_overlay.show_tags(self.runner.roi.last_window, tags)
        else:
            self.augment_overlay.hide()

    def _on_armory_tags(self, tags: list) -> None:
        if not self._is_tft_fg_live():
            self.armory_overlay.hide()
            return
        if self.pool_enabled and tags:
            self.armory_overlay.show_tags(self.runner.roi.last_window, tags)
        else:
            self.armory_overlay.hide()

    def _on_scout_report(self, report: Dict[str, Any]) -> None:
        if not self._is_tft_fg_live():
            self.scout_toast.hide()
            return
        self.scout_toast.show_report(self.runner.roi.last_window, report)

    def _on_shadow_plan(self, payload: Dict[str, Any]) -> None:
        if not self.shadow_hud_enabled or not self._is_tft_fg_live():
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
        for ov in self._all_overlays():
            ov.close()
