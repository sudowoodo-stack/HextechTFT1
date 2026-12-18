"""Shadow Dry-Run Computer-Use HUD: renders planned action Bezier arrows & numbered target rings click-through over TFT."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF

from ..ui.hud_overlays import _ClickThroughLayer
from .actions import ActionType, AgentAction


def _action_accent(at: ActionType) -> QColor:
    if at in (ActionType.BUY_SHOP, ActionType.PICK_AUGMENT, ActionType.PICK_ARMORY, ActionType.PICKUP_ORB):
        return QColor("#38BDF8")  # Hextech Cyan
    if at in (ActionType.DEPLOY_BENCH_TO_BOARD, ActionType.SWAP_BOARD_UNITS, ActionType.BENCH_FROM_BOARD, ActionType.MIRROR_BOARD):
        return QColor("#34D399")  # Emerald
    if at in (ActionType.CRAFT_BIS_PAIR, ActionType.EQUIP_ITEM, ActionType.OPEN_ANVIL):
        return QColor("#FBBF24")  # Hextech Gold
    if at in (ActionType.USE_DUPLICATOR, ActionType.USE_MAGNETIC_REMOVER, ActionType.USE_REFORGER):
        return QColor("#C084FC")  # Violet
    if at in (ActionType.SELL_BENCH, ActionType.SELL_BOARD, ActionType.REROLL_AUGMENT):
        return QColor("#FB7185")  # Coral Rose
    return QColor("#7DD3FC")      # Sky


class ShadowAgentHUD(_ClickThroughLayer):
    """Pure-QPainter Click-Through Computer-Use Plan Overlay (0 Win32 inputs in Safe Co-Pilot Mode).

    Draws:
      - Top-left compact Computer-Use plan summary card (Safe Shadow vs Auto Mode + active phase + top 4 actions)
      - Glowing curved Bezier arrows from src_xy -> dst_xy for drags (deploy, equip, craft, swap, anvil, carousel)
      - Glowing numbered target rings + Vietnamese action pills for point clicks (buy, augment, armory, orb, roll, XP)
    """

    def __init__(self) -> None:
        super().__init__()
        self._win: Dict[str, Any] = {}
        self._actions: List[AgentAction] = []
        self._phase: str = "planning"
        self._safe_mode: bool = True
        self._dpr: float = 1.0
        self._last_render_sig: Optional[Tuple] = None

    def set_plan(
        self,
        win: Dict[str, Any],
        actions: List[AgentAction],
        phase: str = "planning",
        safe_mode: bool = True,
        force_show: bool = False,
        foreground: bool = True,
    ) -> None:
        self._win = dict(win or {})
        shown_actions = list(actions[:4])
        self._actions = shown_actions
        self._phase = phase
        self._safe_mode = bool(safe_mode)
        if not force_show and (not self._win.get("found") or not foreground):
            self._last_render_sig = None
            if self.isVisible():
                self.hide()
            return
        wl = int(self._win.get("left") or 0)
        wt = int(self._win.get("top") or 0)
        pw = max(640, int(self._win.get("width") or 1440))
        ph = max(400, int(self._win.get("height") or 900))
        if force_show:
            self._dpr = 1.0
            target_rect = QRect(wl, wt, pw, ph)
            if self.geometry() != target_rect:
                self.setGeometry(target_rect)
        else:
            self._dpr = self.set_physical_geometry(wl, wt, pw, ph)
        act_sig = tuple(
            (
                a.signature,
                a.action_type.value,
                str(a.label or ""),
                (int(a.src_xy[0]), int(a.src_xy[1])) if a.src_xy else None,
                (int(a.dst_xy[0]), int(a.dst_xy[1])) if a.dst_xy else None,
            )
            for a in shown_actions
        )
        sig = (
            wl,
            wt,
            pw,
            ph,
            round(float(self._win.get("scale") or 1.0), 3),
            round(float(self._dpr or 1.0), 3),
            str(phase),
            bool(safe_mode),
            act_sig,
        )
        was_vis = self.isVisible()
        if not was_vis:
            self.show()
        if not was_vis or sig != self._last_render_sig:
            self._last_render_sig = sig
            self.update()

    @staticmethod
    def _draw_bezier_arrow(
        p: QPainter,
        src: Tuple[float, float],
        dst: Tuple[float, float],
        color: QColor,
        rank: int,
        label: str,
        scale: float,
        canvas_w: float = 0.0,
        canvas_h: float = 0.0,
    ) -> None:
        sx, sy = src
        dx, dy = dst
        mx, my = (sx + dx) * 0.5, (sy + dy) * 0.5
        vx, vy = dx - sx, dy - sy
        dist = max(1.0, math.hypot(vx, vy))
        # Curve control point perpendicular to line for graceful arc
        lift = min(75.0 * scale, dist * 0.22)
        nx, ny = -vy / dist, vx / dist
        if ny > 0:
            nx, ny = -nx, -ny
        ctrl = QPointF(mx + nx * lift, my + ny * lift)

        path = QPainterPath(QPointF(sx, sy))
        path.quadTo(ctrl, QPointF(dx, dy))

        # Outer soft glow
        glow_col = QColor(color)
        glow_col.setAlpha(72)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(glow_col, max(5.0, 7.5 * scale), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawPath(path)

        # Crisp core line (solid for #1, dashed for secondary)
        core_pen = QPen(
            color,
            max(2.0, 2.8 * scale),
            Qt.PenStyle.SolidLine if rank == 1 else Qt.PenStyle.DashLine,
            Qt.PenCapStyle.RoundCap,
        )
        p.setPen(core_pen)
        p.drawPath(path)

        # Arrowhead oriented along end tangent (dst - ctrl)
        ang = math.atan2(dy - ctrl.y(), dx - ctrl.x())
        head_len = max(10.0, 14.0 * scale)
        spread = 0.45
        tip = QPointF(dx, dy)
        p1 = QPointF(dx - head_len * math.cos(ang - spread), dy - head_len * math.sin(ang - spread))
        p2 = QPointF(dx - head_len * math.cos(ang + spread), dy - head_len * math.sin(ang + spread))
        p.setBrush(QBrush(color))
        p.setPen(QPen(QColor("#07101E"), 1.0))
        p.drawPolygon(QPolygonF([tip, p1, p2]))

        # Origin numbered badge [#N]
        r_badge = max(10.0, 12.0 * scale)
        p.setBrush(QColor(8, 16, 32, 232))
        p.setPen(QPen(color, 1.8))
        p.drawEllipse(QPointF(sx, sy), r_badge, r_badge)
        p.setPen(color)
        p.setFont(QFont("Segoe UI", max(7, int(8 * scale)), QFont.Weight.Black))
        p.drawText(QRectF(sx - r_badge, sy - r_badge, r_badge * 2, r_badge * 2), Qt.AlignmentFlag.AlignCenter, f"#{rank}")

        # Destination subtle target ring
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(color, 1.6))
        p.drawEllipse(QPointF(dx, dy), r_badge * 1.15, r_badge * 1.15)

        # Mid-arc Vietnamese action pill
        arc_mid = QPointF(0.25 * sx + 0.5 * ctrl.x() + 0.25 * dx, 0.25 * sy + 0.5 * ctrl.y() + 0.25 * dy)
        ShadowAgentHUD._draw_label_pill(
            p,
            arc_mid.x(),
            arc_mid.y() - 16 * scale,
            f"#{rank} {label}",
            color,
            scale,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
        )

    @staticmethod
    def _draw_point_target(
        p: QPainter,
        dst: Tuple[float, float],
        color: QColor,
        rank: int,
        label: str,
        scale: float,
        canvas_w: float = 0.0,
        canvas_h: float = 0.0,
    ) -> None:
        dx, dy = dst
        outer_r = max(16.0, 22.0 * scale)
        inner_r = max(10.0, 13.0 * scale)

        glow = QColor(color)
        glow.setAlpha(60)
        p.setBrush(glow)
        p.setPen(QPen(color, 2.0))
        p.drawEllipse(QPointF(dx, dy), outer_r, outer_r)

        p.setBrush(QColor(8, 16, 32, 235))
        p.setPen(QPen(color, 1.8))
        p.drawEllipse(QPointF(dx, dy), inner_r, inner_r)

        p.setPen(color)
        p.setFont(QFont("Segoe UI", max(7, int(8.5 * scale)), QFont.Weight.Black))
        p.drawText(QRectF(dx - inner_r, dy - inner_r, inner_r * 2, inner_r * 2), Qt.AlignmentFlag.AlignCenter, f"#{rank}")

        ShadowAgentHUD._draw_label_pill(
            p,
            dx,
            dy - outer_r - 18 * scale,
            f"#{rank} {label}",
            color,
            scale,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
        )

    @staticmethod
    def _draw_label_pill(
        p: QPainter,
        cx: float,
        cy: float,
        text: str,
        border_col: QColor,
        scale: float,
        canvas_w: float = 0.0,
        canvas_h: float = 0.0,
    ) -> None:
        font = QFont("Segoe UI", max(8, int(8.8 * scale)), QFont.Weight.Bold)
        p.setFont(font)
        short = text[:34] + ("…" if len(text) > 34 else "")
        fm = p.fontMetrics()
        pw = fm.horizontalAdvance(short) + 16
        ph = max(20.0, 22.0 * scale)
        rx = cx - pw / 2.0
        ry = cy - ph / 2.0
        if canvas_w > 0 and canvas_h > 0:
            rx = max(6.0, min(canvas_w - pw - 6.0, rx))
            ry = max(6.0, min(canvas_h - ph - 6.0, ry))
        rect = QRectF(rx, ry, pw, ph)
        p.setBrush(QColor(8, 16, 32, 234))
        p.setPen(QPen(border_col, 1.3))
        p.drawRoundedRect(rect, 8, 8)
        p.setPen(QColor("#F8FAFC"))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, short)

    def paintEvent(self, _ev) -> None:
        if not self._win:
            return
        wl = int(self._win.get("left") or 0)
        wt = int(self._win.get("top") or 0)
        dpr = max(1.0, float(self._dpr or 1.0))
        sc = float(self._win.get("scale") or 1.0) / dpr

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        # 1) Top-left Liquid Glass Computer-Use Plan Panel
        card_x = 16.0 * sc
        card_y = 14.0 * sc
        shown_rows = self._actions[:4]
        card_w = max(260.0, 324.0 * sc)
        card_h = max(62.0, (44.0 + max(1, len(shown_rows)) * 22.0) * sc)
        card_rect = QRectF(card_x, card_y, card_w, card_h)

        grad = QLinearGradient(card_x, card_y, card_x, card_y + card_h)
        grad.setColorAt(0.0, QColor(11, 20, 38, 224))
        grad.setColorAt(1.0, QColor(6, 12, 24, 236))
        accent_hdr = QColor("#34D399") if self._safe_mode else QColor("#FBBF24")
        p.setBrush(grad)
        p.setPen(QPen(accent_hdr, 1.3))
        p.drawRoundedRect(card_rect, 12, 12)

        mode_txt = "🛡️ AGENT SHADOW (0 CLICK)" if self._safe_mode else "🤖 AGENT AUTO (ĐANG CHẠY)"
        phase_txt = self._phase.upper()
        p.setFont(QFont("Segoe UI", max(8, int(9 * sc)), QFont.Weight.Black))
        p.setPen(accent_hdr)
        p.drawText(QRectF(card_x + 12, card_y + 6, card_w - 86, 20 * sc), Qt.AlignmentFlag.AlignVCenter, mode_txt)

        # Phase pill right side of header
        ph_rect = QRectF(card_x + card_w - 78 * sc, card_y + 6, 68 * sc, 18 * sc)
        p.setBrush(QColor(56, 189, 248, 35))
        p.setPen(QPen(QColor("#38BDF8"), 1.0))
        p.drawRoundedRect(ph_rect, 6, 6)
        p.setFont(QFont("Segoe UI", max(7, int(7.5 * sc)), QFont.Weight.Black))
        p.setPen(QColor("#7DD3FC"))
        p.drawText(ph_rect, Qt.AlignmentFlag.AlignCenter, phase_txt)

        p.setFont(QFont("Segoe UI", max(8, int(8.2 * sc)), QFont.Weight.DemiBold))
        if not shown_rows:
            p.setPen(QColor("#94A3B8"))
            p.drawText(
                QRectF(card_x + 12, card_y + 30 * sc, card_w - 24, 20 * sc),
                Qt.AlignmentFlag.AlignVCenter,
                "Đang quan sát sân đấu & chờ hành động tối ưu…",
            )
        else:
            for idx, act in enumerate(shown_rows):
                ry = card_y + (32.0 + idx * 21.0) * sc
                col = _action_accent(act.action_type)
                p.setPen(col)
                p.drawText(
                    QRectF(card_x + 12, ry, card_w - 24, 19 * sc),
                    Qt.AlignmentFlag.AlignVCenter,
                    f"#{idx + 1}  {act.label or act.action_type.value}"[:44],
                )

        # 2) Draw spatial arrows / target rings for all shown planned actions (up to 4)
        cw, ch = float(self.width()), float(self.height())
        for rank, act in enumerate(shown_rows, start=1):
            col = _action_accent(act.action_type)
            lbl = act.label or act.action_type.value
            if act.src_xy and act.dst_xy:
                src_local = (float(act.src_xy[0] - wl) / dpr, float(act.src_xy[1] - wt) / dpr)
                dst_local = (float(act.dst_xy[0] - wl) / dpr, float(act.dst_xy[1] - wt) / dpr)
                self._draw_bezier_arrow(p, src_local, dst_local, col, rank, lbl, sc, canvas_w=cw, canvas_h=ch)
            elif act.dst_xy:
                dst_local = (float(act.dst_xy[0] - wl) / dpr, float(act.dst_xy[1] - wt) / dpr)
                self._draw_point_target(p, dst_local, col, rank, lbl, sc, canvas_w=cw, canvas_h=ch)
