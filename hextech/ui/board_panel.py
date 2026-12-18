"""Interactive 4x7 Hex Tactical Board Panel (SA BÀN TỰ ĐỘNG) with Scan, Grid Overlay, ±4px Nudge & Mirror F10."""

from __future__ import annotations

import math
import threading
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from PySide6.QtCore import QObject, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class HexBoardCanvas(QWidget):
    """Pure QPainter 4x7 TFT hexagonal board preview (occupied ally units + MetaTFT ghost labels)."""

    hex_toggled = Signal(int, int)
    occupied_changed = Signal(list)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 260)
        self.occupied: Set[Tuple[int, int]] = set()
        self.ghost_map: Dict[Tuple[int, int], str] = {}
        self._centers: Dict[Tuple[int, int], QPointF] = {}
        self._radius: float = 28.0

    def set_occupied(self, hexes: List[Tuple[int, int]]) -> None:
        self.occupied = set(hexes)
        self.update()

    def set_ghost_map(self, ghost_map: Dict[Tuple[int, int], str]) -> None:
        self.ghost_map = dict(ghost_map)
        self.update()

    def _compute_layout(self) -> None:
        w, h = self.width(), self.height()
        r = min((w - 40) / 14.2, (h - 32) / 7.2)
        self._radius = max(18.0, r)
        dx = self._radius * math.sqrt(3)
        dy = self._radius * 1.54
        total_w = dx * 7.5
        total_h = dy * 3 + self._radius * 2
        ox = (w - total_w) / 2.0 + self._radius
        oy = (h - total_h) / 2.0 + self._radius

        self._centers.clear()
        for row in range(4):
            stagger = (dx * 0.5) if (row % 2 == 1) else 0.0
            for col in range(7):
                self._centers[(row, col)] = QPointF(ox + col * dx + stagger, oy + row * dy)

    @staticmethod
    def _hex_poly(center: QPointF, radius: float) -> QPolygonF:
        pts = []
        for i in range(6):
            ang = math.radians(60 * i - 30)
            pts.append(QPointF(center.x() + radius * math.cos(ang), center.y() + radius * math.sin(ang)))
        return QPolygonF(pts)

    def paintEvent(self, _ev) -> None:
        self._compute_layout()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(8, 14, 26, 220))

        for (r, c), center in self._centers.items():
            poly = self._hex_poly(center, self._radius * 0.92)
            is_occ = (r, c) in self.occupied
            ghost = self.ghost_map.get((r, c), "")

            if is_occ:
                p.setBrush(QColor(16, 185, 129, 115))
                p.setPen(QPen(QColor("#34D399"), 2.0))
            elif ghost:
                p.setBrush(QColor(56, 189, 248, 65))
                p.setPen(QPen(QColor("#38BDF8"), 1.6, Qt.PenStyle.DashLine))
            else:
                p.setBrush(QColor(255, 255, 255, 12))
                p.setPen(QPen(QColor(148, 163, 184, 70), 1.1))
            p.drawPolygon(poly)

            # Label
            p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            if ghost:
                p.setPen(QColor("#E0F2FE"))
                p.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
                p.drawText(
                    int(center.x() - self._radius),
                    int(center.y() - 9),
                    int(self._radius * 2),
                    18,
                    Qt.AlignmentFlag.AlignCenter,
                    ghost[:10],
                )
            elif is_occ:
                p.setPen(QColor("#A7F3D0"))
                p.drawText(
                    int(center.x() - 16),
                    int(center.y() - 8),
                    32,
                    16,
                    Qt.AlignmentFlag.AlignCenter,
                    f"{r},{c}",
                )
            else:
                p.setPen(QColor(148, 163, 184, 90))
                p.setFont(QFont("Segoe UI", 7))
                p.drawText(
                    int(center.x() - 14),
                    int(center.y() - 7),
                    28,
                    14,
                    Qt.AlignmentFlag.AlignCenter,
                    f"{r},{c}",
                )

    def mousePressEvent(self, ev) -> None:
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        pt = ev.position()
        for (r, c), center in self._centers.items():
            if math.hypot(pt.x() - center.x(), pt.y() - center.y()) <= self._radius * 0.9:
                if (r, c) in self.occupied:
                    self.occupied.remove((r, c))
                else:
                    self.occupied.add((r, c))
                self.hex_toggled.emit(r, c)
                self.occupied_changed.emit(sorted(self.occupied))
                self.update()
                break


class _ScanResultBridge(QObject):
    """Thread-safe Qt signal bridge marshalling background board scans back to the GUI thread."""

    scan_finished = Signal(object)


class TacticalBoardDialog(QDialog):
    """Floating tactical 28-hex board manager (Scan, Clear, Grid Overlay, ±4px Nudge, Mirror F10)."""

    nudge_changed = Signal(int, int)
    grid_overlay_toggled = Signal(bool)
    occupied_changed = Signal(list)

    def __init__(
        self,
        on_scan: Callable[[], List[Tuple[int, int]]],
        on_mirror: Callable[[], None],
        initial_nudge: Tuple[int, int] = (0, 0),
        parent: Optional[QWidget] = None,
        stay_on_top: bool = False,
    ) -> None:
        super().__init__(parent)
        self.on_scan = on_scan
        self.on_mirror = on_mirror
        self.nudge_x, self.nudge_y = initial_nudge
        self._closed: bool = False
        self._scanning: bool = False
        self._scan_bridge = _ScanResultBridge(self)
        self._scan_bridge.scan_finished.connect(
            self._on_scan_finished,
            Qt.ConnectionType.QueuedConnection,
        )

        self.setWindowTitle("⬡ SA BÀN TỰ ĐỘNG (4×7)")
        if stay_on_top:
            self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.resize(540, 395)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        hdr = QLabel("⬡ SA BÀN CHIẾN THUẬT 28 Ô (Xanh lá: Tướng trên sân • Xanh dương: Sơ đồ MetaTFT)")
        hdr.setStyleSheet("font-size: 11px; font-weight: 700; color: #7DD3FC;")
        lay.addWidget(hdr)

        self.canvas = HexBoardCanvas()
        self.canvas.occupied_changed.connect(self.occupied_changed.emit)
        lay.addWidget(self.canvas, 1)

        # Row 1: Primary board controls
        r1 = QHBoxLayout()
        self.scan_btn = QPushButton("🔍 QUÉT BÀN")
        self.scan_btn.setToolTip("Tự nhận diện các ô đang có tướng trên bàn cờ (không cần kẻ F11)")
        self.scan_btn.setObjectName("primary_btn")
        self.scan_btn.clicked.connect(self._do_scan)
        r1.addWidget(self.scan_btn)

        clr_btn = QPushButton("🗑️ XÓA")
        clr_btn.clicked.connect(self._clear_occupied)
        r1.addWidget(clr_btn)

        self.grid_btn = QPushButton("🎯 XEM LƯỚI 28 Ô")
        self.grid_btn.setCheckable(True)
        self.grid_btn.setToolTip("Hiện chấm tâm 28 ô + Bóng Ma MetaTFT trực tiếp lên sân đấu")
        self.grid_btn.toggled.connect(self.grid_overlay_toggled.emit)
        r1.addWidget(self.grid_btn)

        flip_btn = QPushButton("⇄ ĐẢO BÀI (F10)")
        flip_btn.setToolTip("Đảo vị trí đội hình bàn cờ trái ⇄ phải")
        flip_btn.clicked.connect(self.on_mirror)
        r1.addWidget(flip_btn)
        lay.addLayout(r1)

        # Row 2: ±4px Nudge calibration controls
        r2 = QHBoxLayout()
        self.nudge_lbl = QLabel(f"Tinh chỉnh lưới: dx={self.nudge_x}px, dy={self.nudge_y}px")
        self.nudge_lbl.setStyleSheet("font-size: 11px; color: #94A3B8;")
        r2.addWidget(self.nudge_lbl, 1)

        for lbl, dx, dy, tip in [
            ("←", -4, 0, "Dịch lưới sa bàn sang trái 4px"),
            ("→", 4, 0, "Dịch lưới sa bàn sang phải 4px"),
            ("↑", 0, -4, "Dịch lưới sa bàn lên trên 4px"),
            ("↓", 0, 4, "Dịch lưới sa bàn xuống dưới 4px"),
        ]:
            b = QPushButton(lbl)
            b.setFixedWidth(34)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c, x=dx, y=dy: self._nudge(x, y))
            r2.addWidget(b)

        reset_b = QPushButton("Reset")
        reset_b.setToolTip("Đưa lưới sa bàn về tự động bám chuẩn cửa sổ game")
        reset_b.clicked.connect(self._reset_nudge)
        r2.addWidget(reset_b)
        lay.addLayout(r2)

    def showEvent(self, ev) -> None:
        self._closed = False
        super().showEvent(ev)

    def closeEvent(self, ev) -> None:
        self._closed = True
        self._scanning = False
        try:
            self.scan_btn.setEnabled(True)
            self.scan_btn.setText("🔍 QUÉT BÀN")
        except RuntimeError:
            pass
        super().closeEvent(ev)

    def _do_scan(self) -> None:
        if self._scanning or self._closed:
            return
        self._scanning = True
        self.scan_btn.setEnabled(False)
        self.scan_btn.setText("⏳ ĐANG QUÉT...")

        def _worker() -> None:
            occ: Optional[List[Tuple[int, int]]] = None
            try:
                res = self.on_scan()
                occ = list(res) if res is not None else []
            except Exception:
                occ = None
            finally:
                try:
                    from ..vision.capture import close_mss

                    close_mss()
                except Exception:
                    pass
            if not self._closed:
                try:
                    self._scan_bridge.scan_finished.emit(occ)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="TacticalBoardScan", daemon=True).start()

    def _on_scan_finished(self, occ: Any) -> None:
        self._scanning = False
        try:
            self.scan_btn.setEnabled(True)
            self.scan_btn.setText("🔍 QUÉT BÀN")
            if not self._closed and isinstance(occ, list):
                self.canvas.set_occupied(occ)
        except RuntimeError:
            pass

    def _clear_occupied(self) -> None:
        self.canvas.set_occupied([])
        self.occupied_changed.emit([])

    def _nudge(self, dx: int, dy: int) -> None:
        self.nudge_x += dx
        self.nudge_y += dy
        self.nudge_lbl.setText(f"Tinh chỉnh lưới: dx={self.nudge_x}px, dy={self.nudge_y}px")
        self.nudge_changed.emit(self.nudge_x, self.nudge_y)

    def _reset_nudge(self) -> None:
        self.nudge_x, self.nudge_y = 0, 0
        self.nudge_lbl.setText("Tinh chỉnh lưới: dx=0px, dy=0px")
        self.nudge_changed.emit(0, 0)
