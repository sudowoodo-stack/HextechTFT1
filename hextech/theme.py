"""Apple Liquid Glass + Hextech Dark QSS theme, vector SVG icons, and Windows DWM helpers."""

from __future__ import annotations

import ctypes
import sys
from typing import Dict, Optional

if sys.platform == "win32":
    from ctypes import wintypes

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

# Cost tier colors (TFT authentic palette)
COST_COLORS: Dict[int, str] = {
    1: "#94A3B8",  # Slate Gray
    2: "#22C55E",  # Emerald Green
    3: "#38BDF8",  # Sky Blue
    4: "#C084FC",  # Vivid Purple
    5: "#F59E0B",  # Hextech Gold
    6: "#FB7185",  # Prismatic Rose
    7: "#FDE047",  # Radiant Yellow
}

TIER_COLORS: Dict[str, str] = {
    "S+": "#FDE047",
    "S": "#F59E0B",
    "A": "#34D399",
    "B": "#38BDF8",
    "C": "#94A3B8",
    "D": "#EF4444",
}

LIQUID_GLASS_QSS = """
QMainWindow, QDialog {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #060A13, stop:0.5 #0A1222, stop:1 #070D19);
    color: #F1F5F9;
    font-family: 'Segoe UI Variable', 'Segoe UI', sans-serif;
}
QLabel {
    background: transparent;
    color: #E2E8F0;
    border: none;
}
QFrame#sidebar {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(12, 20, 36, 0.96), stop:1 rgba(7, 12, 24, 0.98));
    border-right: 1px solid rgba(255, 255, 255, 0.11);
}
QFrame#glass_card, QFrame#panel {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(255, 255, 255, 0.08), stop:1 rgba(15, 23, 42, 0.56));
    border: 1px solid rgba(255, 255, 255, 0.13);
    border-top: 1px solid rgba(255, 255, 255, 0.25);
    border-radius: 14px;
}
QFrame#status_pill {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 rgba(14, 116, 144, 0.45), stop:1 rgba(16, 185, 129, 0.30));
    border: 1px solid rgba(56, 189, 248, 0.48);
    border-top: 1px solid rgba(255, 255, 255, 0.32);
    border-radius: 11px;
}
QPushButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(255, 255, 255, 0.10), stop:1 rgba(255, 255, 255, 0.04));
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-top: 1px solid rgba(255, 255, 255, 0.26);
    border-radius: 11px;
    color: #E2E8F0;
    font-weight: 600;
    font-size: 12px;
    padding: 6px 12px;
}
QPushButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(56, 189, 248, 0.28), stop:1 rgba(56, 189, 248, 0.12));
    border-color: rgba(56, 189, 248, 0.68);
    color: #FFFFFF;
}
QPushButton:pressed {
    background: rgba(56, 189, 248, 0.35);
}
QPushButton#primary_btn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 rgba(56, 189, 248, 0.94), stop:1 rgba(52, 211, 153, 0.90));
    color: #061222;
    font-size: 13px;
    font-weight: 900;
    border: 1px solid rgba(255, 255, 255, 0.50);
    border-radius: 13px;
    padding: 8px 14px;
}
QPushButton#primary_btn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #7DD3FC, stop:1 #6EE7B7);
}
QPushButton#danger_btn {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(251, 113, 133, 0.92), stop:0.5 rgba(225, 29, 72, 0.86), stop:1 rgba(190, 18, 60, 0.90));
    color: #FFFFFF;
    font-size: 13px;
    font-weight: 800;
    border: 1px solid rgba(255, 180, 195, 0.65);
    border-top: 1px solid rgba(255, 255, 255, 0.55);
    border-radius: 13px;
    padding: 8px 14px;
}
QPushButton#amber_btn {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(251, 146, 60, 0.92), stop:1 rgba(234, 88, 12, 0.88));
    color: #FFFFFF;
    font-size: 12px;
    font-weight: 800;
    border: 1px solid rgba(254, 215, 170, 0.65);
    border-top: 1px solid rgba(255, 255, 255, 0.50);
    border-radius: 13px;
    padding: 7px 14px;
}
QLineEdit, QComboBox, QSpinBox {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-top: 1px solid rgba(255, 255, 255, 0.24);
    border-radius: 10px;
    color: #F8FAFC;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 600;
}
QSpinBox::up-button, QSpinBox::down-button {
    width: 0px;
    border: none;
}
QLineEdit:focus, QComboBox:hover, QSpinBox:focus {
    border: 1px solid rgba(56, 189, 248, 0.78);
    background: rgba(15, 27, 48, 0.88);
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background: #0B1526;
    color: #F8FAFC;
    border: 1px solid rgba(56, 189, 248, 0.45);
    selection-background-color: rgba(56, 189, 248, 0.30);
    outline: none;
}
QCheckBox {
    color: #CBD5E1;
    font-size: 12px;
    font-weight: 600;
    spacing: 7px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 5px;
    border: 1px solid rgba(148, 163, 184, 0.45);
    background: rgba(15, 23, 42, 0.75);
}
QCheckBox::indicator:checked {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #38BDF8, stop:1 #34D399);
    border-color: #7DD3FC;
}
QSlider::groove:horizontal {
    height: 5px;
    border-radius: 3px;
    background: rgba(255, 255, 255, 0.12);
}
QSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: #38BDF8;
    border: 1px solid #FFFFFF;
}
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #38BDF8, stop:1 #34D399);
    border-radius: 3px;
}
QScrollArea {
    border: none;
    background: transparent;
}
QScrollBar:vertical {
    width: 6px;
    background: transparent;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: rgba(255, 255, 255, 0.22);
    border-radius: 3px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: rgba(56, 189, 248, 0.58);
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QTextEdit#log_console {
    background: rgba(6, 11, 20, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 10px;
    color: #94A3B8;
    font-family: 'Cascadia Mono', 'Consolas', monospace;
    font-size: 11px;
    padding: 6px;
}
QTabWidget::pane {
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-top: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 14px;
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(255, 255, 255, 0.05), stop:1 rgba(10, 18, 32, 0.55));
    top: 4px;
}
QTabBar::tab {
    background: rgba(255, 255, 255, 0.05);
    color: #94A3B8;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 10px;
    padding: 6px 14px;
    margin-right: 6px;
    font-weight: 700;
    font-size: 12px;
}
QTabBar::tab:selected {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(56, 189, 248, 0.36), stop:1 rgba(16, 185, 129, 0.22));
    color: #F0F9FF;
    border: 1px solid rgba(56, 189, 248, 0.72);
}
QToolTip {
    background: rgba(12, 20, 36, 0.95);
    color: #F8FAFC;
    border: 1px solid rgba(56, 189, 248, 0.45);
    border-radius: 8px;
    padding: 6px 8px;
    font-size: 11px;
}
"""

_ICON_CACHE: Dict[str, QIcon] = {}

_SVG_PATHS: Dict[str, str] = {
    "hex": '<polygon points="12,2 21,7 21,17 12,22 3,17 3,7" fill="none" stroke="{color}" stroke-width="2"/>',
    "play": '<polygon points="6,4 20,12 6,20" fill="{color}"/>',
    "stop": '<rect x="5" y="5" width="14" height="14" rx="2" fill="{color}"/>',
    "bolt": '<polygon points="13,2 4,14 11,14 10,22 20,10 13,10" fill="{color}"/>',
    "refresh": '<path d="M20 12a8 8 0 1 1-2.34-5.66L20 9m0-5v5h-5" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
    "eye": '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7-10-7-10-7Z" fill="none" stroke="{color}" stroke-width="2"/><circle cx="12" cy="12" r="3" fill="{color}"/>',
    "settings": '<circle cx="12" cy="12" r="3.2" fill="none" stroke="{color}" stroke-width="2"/><path d="M12 2v3m0 14v3M4.9 4.9l2.1 2.1m10 10 2.1 2.1M2 12h3m14 0h3M4.9 19.1l2.1-2.1m10-10 2.1-2.1" stroke="{color}" stroke-width="2" stroke-linecap="round"/>',
    "pin": '<path d="M12 17v5M8 4h8l-1 6 3 3H6l3-3-1-6Z" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>',
    "scout": '<circle cx="11" cy="11" r="7" fill="none" stroke="{color}" stroke-width="2"/><path d="M20 20l-4.2-4.2" stroke="{color}" stroke-width="2.2" stroke-linecap="round"/>',
    "flip": '<path d="M4 12h16M8 8l-4 4 4 4M16 8l4 4-4 4" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
    "crown": '<path d="M3 18h18l-1-10-5 4-3-6-3 6-5-4-1 10Z" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>',
    "book": '<path d="M4 5a2 2 0 0 1 2-2h13v18H6a2 2 0 0 1-2-2V5Z" fill="none" stroke="{color}" stroke-width="2"/><path d="M8 7h7M8 11h7" stroke="{color}" stroke-width="1.8" stroke-linecap="round"/>',
}


def make_svg_icon(name: str, color: str = "#7DD3FC", size: int = 18) -> QIcon:
    """Create crisp 2x Retina cached vector QIcon without external files."""
    key = f"{name}:{color}:{size}"
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]
    body = _SVG_PATHS.get(name, _SVG_PATHS["hex"]).format(color=color)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>'
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    px = QPixmap(size * 2, size * 2)
    px.fill(Qt.GlobalColor.transparent)
    painter = QPainter(px)
    renderer.render(painter)
    painter.end()
    px.setDevicePixelRatio(2.0)
    icon = QIcon(px)
    _ICON_CACHE[key] = icon
    return icon


_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_NOACTIVATE = 0x08000000
_WS_EX_TOOLWINDOW = 0x00000080
_WDA_EXCLUDEFROMCAPTURE = 0x00000011
_SWP_STYLE_FLAGS = 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020  # NOSIZE|NOMOVE|NOZORDER|NOACTIVATE|FRAMECHANGED

_USER32_CONFIGURED = False
_AFFINITY_APPLIED_HWNDS: set[int] = set()


def _get_configured_user32():
    """Return ctypes.windll.user32 with Win64-safe argtypes/restype configured once."""
    global _USER32_CONFIGURED
    user32 = ctypes.windll.user32
    if not _USER32_CONFIGURED:
        try:
            user32.IsWindow.argtypes = [wintypes.HWND]
            user32.IsWindow.restype = wintypes.BOOL
        except Exception:
            pass
        try:
            user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.GetWindowLongW.restype = wintypes.LONG
        except Exception:
            pass
        try:
            user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.LONG]
            user32.SetWindowLongW.restype = wintypes.LONG
        except Exception:
            pass
        try:
            user32.SetWindowPos.argtypes = [
                wintypes.HWND,
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            ]
            user32.SetWindowPos.restype = wintypes.BOOL
        except Exception:
            pass
        try:
            user32.GetWindowDisplayAffinity.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            user32.GetWindowDisplayAffinity.restype = wintypes.BOOL
        except Exception:
            pass
        try:
            user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
            user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        except Exception:
            pass
        _USER32_CONFIGURED = True
    return user32


def _ensure_exclude_from_capture(user32, hwnd_w, hwnd: int) -> None:
    """Apply WDA_EXCLUDEFROMCAPTURE at most once per HWND (prevents Win11 DX12 MPO black flashes)."""
    try:
        cur_aff = wintypes.DWORD(0)
        if user32.GetWindowDisplayAffinity(hwnd_w, ctypes.byref(cur_aff)):
            if int(cur_aff.value) == _WDA_EXCLUDEFROMCAPTURE:
                _AFFINITY_APPLIED_HWNDS.add(hwnd)
                return
        elif hwnd in _AFFINITY_APPLIED_HWNDS:
            return
    except Exception:
        if hwnd in _AFFINITY_APPLIED_HWNDS:
            return
    if user32.SetWindowDisplayAffinity(hwnd_w, _WDA_EXCLUDEFROMCAPTURE):
        _AFFINITY_APPLIED_HWNDS.add(hwnd)
        if len(_AFFINITY_APPLIED_HWNDS) > 256:
            dead = [h for h in list(_AFFINITY_APPLIED_HWNDS) if not user32.IsWindow(wintypes.HWND(h))]
            for h in dead:
                _AFFINITY_APPLIED_HWNDS.discard(h)


def apply_win32_click_through(hwnd: int, exclude_from_capture: bool = True) -> None:
    """Apply WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW only on style diff + once-per-HWND WDA."""
    if sys.platform != "win32" or not hwnd:
        return
    try:
        user32 = _get_configured_user32()
        hwnd_w = wintypes.HWND(hwnd)
        if not user32.IsWindow(hwnd_w):
            return
        cur_style = int(user32.GetWindowLongW(hwnd_w, _GWL_EXSTYLE)) & 0xFFFFFFFF
        new_style = (
            cur_style | _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE | _WS_EX_TOOLWINDOW
        ) & 0xFFFFFFFF
        if new_style != cur_style:
            user32.SetWindowLongW(hwnd_w, _GWL_EXSTYLE, wintypes.LONG(new_style))
            user32.SetWindowPos(hwnd_w, wintypes.HWND(0), 0, 0, 0, 0, _SWP_STYLE_FLAGS)
        if exclude_from_capture:
            _ensure_exclude_from_capture(user32, hwnd_w, hwnd)
    except Exception:
        pass


def set_win32_click_through(hwnd: int, enabled: bool, keep_no_activate: bool = True) -> None:
    """Dynamically add/remove WS_EX_TRANSPARENT (+ WS_EX_NOACTIVATE) and flush via SWP_FRAMECHANGED only on style diff."""
    if sys.platform != "win32" or not hwnd:
        return
    try:
        user32 = _get_configured_user32()
        hwnd_w = wintypes.HWND(hwnd)
        if not user32.IsWindow(hwnd_w):
            return
        cur_style = int(user32.GetWindowLongW(hwnd_w, _GWL_EXSTYLE)) & 0xFFFFFFFF
        if enabled:
            new_style = (cur_style | _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE) & 0xFFFFFFFF
        elif keep_no_activate:
            new_style = ((cur_style & ~_WS_EX_TRANSPARENT) | _WS_EX_NOACTIVATE) & 0xFFFFFFFF
        else:
            new_style = (cur_style & ~(_WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE)) & 0xFFFFFFFF
        if new_style != cur_style:
            user32.SetWindowLongW(hwnd_w, _GWL_EXSTYLE, wintypes.LONG(new_style))
            user32.SetWindowPos(hwnd_w, wintypes.HWND(0), 0, 0, 0, 0, _SWP_STYLE_FLAGS)
    except Exception:
        pass


def apply_win32_acrylic_blur(
    hwnd: int,
    accent_color: int = 0xC8140C07,
    exclude_from_capture: bool = True,
    no_activate: bool = False,
    click_through: Optional[bool] = None,
) -> None:
    """Apply MPO-safe overlay Win32 flags (WS_EX_TOOLWINDOW, optional WS_EX_NOACTIVATE/click-through) + once-per-HWND WDA.

    Note: Undocumented SetWindowCompositionAttribute(ACCENT_ENABLE_ACRYLICBLURBEHIND) is intentionally omitted
    because combining DWM Acrylic backdrop with WDA_EXCLUDEFROMCAPTURE triggers Windows 11 DX12 MPO black flashes
    behind UE 5.7; FloatingLiquidOverlay.paintEvent renders the crisp 91-94% opaque Liquid Glass gradient directly.
    """
    _ = accent_color
    if sys.platform != "win32" or not hwnd:
        return
    try:
        user32 = _get_configured_user32()
        hwnd_w = wintypes.HWND(hwnd)
        if not user32.IsWindow(hwnd_w):
            return
        cur_style = int(user32.GetWindowLongW(hwnd_w, _GWL_EXSTYLE)) & 0xFFFFFFFF
        new_style = cur_style | _WS_EX_TOOLWINDOW
        if no_activate:
            new_style |= _WS_EX_NOACTIVATE
        if click_through is True:
            new_style |= _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE
        elif click_through is False:
            new_style &= ~_WS_EX_TRANSPARENT
        new_style &= 0xFFFFFFFF
        if new_style != cur_style:
            user32.SetWindowLongW(hwnd_w, _GWL_EXSTYLE, wintypes.LONG(new_style))
            user32.SetWindowPos(hwnd_w, wintypes.HWND(0), 0, 0, 0, 0, _SWP_STYLE_FLAGS)
        if exclude_from_capture:
            _ensure_exclude_from_capture(user32, hwnd_w, hwnd)
    except Exception:
        pass
