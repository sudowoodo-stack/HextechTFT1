"""Top-Edge Collapsible Liquid Glass Overlay (910x268, 60fps Y-slide + 40Hz hover + Pin + Live Roll Odds + Early Line)."""

from __future__ import annotations

import ctypes
import html
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QPoint, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..config import BotConfig
from ..data.metatft_sync import MetaComp, MetaTFTDatabase
try:
    from ..data.tier_s_plans import get_tier_s_blueprint
except ImportError:
    def get_tier_s_blueprint(_comp_or_key: Any) -> Optional[Dict[str, Any]]:
        return None
from ..engine.bot_runner import BotRunner
from ..theme import COST_COLORS, apply_win32_acrylic_blur, make_svg_icon, set_win32_click_through


def _is_alt_held() -> bool:
    """Return True while the user is physically holding the Alt key (VK_MENU = 0x12)."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x12) & 0x8000)
    except Exception:
        return False


_OVERLAY_TIER_S_INACTIVE_QSS = (
    "QPushButton { background: rgba(245,158,11,0.16); color: #FDE68A;"
    " border: 1px solid rgba(251,191,36,0.48); border-radius: 9px;"
    " font-weight: 800; font-size: 10px; padding: 1px 8px; }"
    "QPushButton:hover { background: rgba(245,158,11,0.34); color: #FFFFFF; border-color: #FDE047; }"
)

_OVERLAY_TIER_S_ACTIVE_QSS = (
    "QPushButton { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(56,189,248,0.34), stop:1 rgba(245,158,11,0.38));"
    " color: #FEF9C3; border: 1.4px solid #FDE047; border-radius: 9px;"
    " font-weight: 900; font-size: 10px; padding: 1px 8px; }"
    "QPushButton:hover { background: rgba(56,189,248,0.42); color: #FFFFFF; border-color: #FFFFFF; }"
)

_UNLOCK_PILL_PENDING_QSS = (
    "background: rgba(245,158,11,0.24); color: #FDE68A;"
    " border: 1px solid rgba(251,191,36,0.75); border-radius: 9px;"
    " padding: 1px 8px; font-size: 10px; font-weight: 800;"
)

_UNLOCK_PILL_DONE_QSS = (
    "background: rgba(16,185,129,0.22); color: #6EE7B7;"
    " border: 1px solid rgba(52,211,153,0.68); border-radius: 9px;"
    " padding: 1px 8px; font-size: 10px; font-weight: 800;"
)


def _is_tier_s_comp(comp: Optional[MetaComp]) -> bool:
    if comp is None:
        return False
    return bool(getattr(comp, "is_tier_s_pinned", False) or getattr(comp, "tier", "") == "S")


def _get_tier_s_rank(comp: MetaComp, fallback_rank: int) -> int:
    bp = getattr(comp, "build_path", None) or getattr(comp, "build_plan", None)
    for src in (comp, bp):
        if src is None:
            continue
        for attr in ("tier_s_rank", "pin_rank", "s_rank", "rank"):
            raw = src.get(attr) if isinstance(src, dict) else getattr(src, attr, None)
            if raw is not None and not isinstance(raw, bool):
                try:
                    val = int(raw)
                    if val > 0:
                        return val
                except (TypeError, ValueError):
                    pass
    return max(1, int(fallback_rank))


def _order_teams_tier_s_first(teams: List[MetaComp]) -> List[MetaComp]:
    pinned: List[Tuple[int, int, MetaComp]] = []
    tier_s_meta: List[Tuple[int, MetaComp]] = []
    rest: List[MetaComp] = []
    for idx, comp in enumerate(teams):
        if getattr(comp, "is_tier_s_pinned", False):
            pinned.append((_get_tier_s_rank(comp, 90 + idx), idx, comp))
        elif getattr(comp, "tier", "") == "S" and getattr(comp, "source", "") not in ("riot_ingame", "yaml", "code"):
            tier_s_meta.append((idx, comp))
        else:
            rest.append(comp)
    pinned.sort(key=lambda item: (item[0], item[1]))
    return [c for _, _, c in pinned] + [c for _, c in tier_s_meta] + rest


def _comps_equal(a: Optional[MetaComp], b: Optional[MetaComp]) -> bool:
    if a is None or b is None:
        return False
    if a is b:
        return True
    ack = str(getattr(a, "cluster_key", "") or "").strip()
    bck = str(getattr(b, "cluster_key", "") or "").strip()
    if ack and bck:
        return ack == bck and getattr(a, "source", "") == getattr(b, "source", "")
    return str(getattr(a, "title", "")) == str(getattr(b, "title", ""))


def _extract_unlock_text(comp: Optional[MetaComp], compact: bool = False) -> str:
    if comp is None:
        return ""
    bp = (
        getattr(comp, "build_path", None)
        or getattr(comp, "build_plan", None)
        or getattr(comp, "comp_build_path", None)
    )
    tier_bp = get_tier_s_blueprint(comp)
    for src in (comp, bp, tier_bp):
        if src is None:
            continue
        for attr in ("unlock_badge_vi", "unlock_rule_vi", "unlock_rule", "unlock_summary", "unlock_mission_vi", "unlock_mission", "unlock_vi", "unlock_tip"):
            raw = src.get(attr) if isinstance(src, dict) else getattr(src, attr, None)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
        missions = src.get("unlock_missions") if isinstance(src, dict) else getattr(src, "unlock_missions", None)
        if isinstance(missions, (list, tuple)) and missions:
            for m in missions[:1]:
                if isinstance(m, str) and m.strip():
                    return m.strip()
                if isinstance(m, dict):
                    ch = str(m.get("champ_name") or m.get("champ") or "").strip().title()
                    if compact:
                        m_type = str(m.get("type") or "")
                        if m_type == "stage2_rerolls":
                            req = int(m.get("required_rolls") or 4)
                            return f"{ch}: 0/{req} roll <2-4" if ch else f"0/{req} roll <2-4"
                        if m_type == "equip_trait_items":
                            mi = int(m.get("min_items") or 2)
                            return f"{ch}: {mi} đồ Beach Pop" if ch else f"{mi} đồ Beach Pop"
                        if m_type == "field_trait_count":
                            mu = int(m.get("min_unique") or 3)
                            return f"{ch}: {mu} K/DA·Ngoại Đạo" if ch else f"{mu} K/DA·Ngoại Đạo"
                    txt = str(
                        m.get("badge_vi")
                        or m.get("desc_vi")
                        or m.get("summary_vi")
                        or m.get("rule_vi")
                        or m.get("condition_vi")
                        or m.get("text")
                        or ""
                    ).strip()
                    if txt:
                        return f"{ch}: {txt}" if ch and ch.lower() not in txt.lower() else txt
                else:
                    txt = str(
                        getattr(m, "badge_vi", "")
                        or getattr(m, "desc_vi", "")
                        or getattr(m, "summary_vi", "")
                        or getattr(m, "rule_vi", "")
                        or getattr(m, "condition_vi", "")
                        or ""
                    ).strip()
                    ch = str(getattr(m, "champ_name", "") or getattr(m, "champ", "") or "").strip().title()
                    if txt:
                        return f"{ch}: {txt}" if ch and ch.lower() not in txt.lower() else txt
    return ""


def _normalize_stage_badge(raw_phase: Any, raw_idx: Any = None) -> str:
    txt = str(raw_phase or "").strip()
    low = txt.lower()
    if low in ("s2", "s2_opener", "stage2", "early", "open", "opener", "mở bài", "mo bai"):
        return "S2 Mở bài"
    if low in ("s3", "s3_bridge", "stage3", "mid", "bridge", "cầu nối", "cau noi"):
        return "S3 Cầu nối"
    if low in ("s4", "s4_rolldown", "stage4", "roll", "slowroll", "slow_roll", "rolldown", "roll_down"):
        return "S4 Roll"
    if low in ("s5", "s5_capout", "stage5", "cap", "capout", "late", "endgame", "final"):
        return "S5 Cap"
    if txt:
        return txt
    if raw_idx is not None and not isinstance(raw_idx, bool):
        try:
            idx = int(raw_idx)
            return {0: "S2 Mở bài", 1: "S3 Cầu nối", 2: "S4 Roll", 3: "S5 Cap"}.get(idx, f"S{idx + 2}")
        except (TypeError, ValueError):
            pass
    return ""


class FloatingLiquidOverlay(QWidget):
    """Frameless Apple Liquid Glass floating overlay tucked at top edge of screen."""

    comp_selected_signal = Signal(object)  # MetaComp
    dnd_toggled_signal = Signal(bool)
    open_augments_signal = Signal()

    def __init__(
        self,
        cfg: BotConfig,
        db: MetaTFTDatabase,
        runner: BotRunner,
        on_open_board: Callable[[], None],
        on_open_artifacts: Callable[[], None],
        on_open_quick_settings: Callable[[], None],
        on_open_augments: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(None)
        self.cfg = cfg
        self.db = db
        self.runner = runner
        self.on_open_board = on_open_board
        self.on_open_artifacts = on_open_artifacts
        self.on_open_quick_settings = on_open_quick_settings
        self.on_open_augments = on_open_augments

        self.pinned: bool = cfg.overlay_pinned
        self.expanded: bool = self.pinned
        self.dnd_mode: bool = bool(cfg.dnd_mode)
        self._suppressed_by_dnd: bool = False
        self._last_strip_sig: Optional[Tuple] = None
        self._last_safe_visual: Optional[Tuple] = None
        self._last_dnd_visual: Optional[bool] = None
        self._last_ps_visual: Optional[str] = None
        self._last_status_sig: Optional[Tuple] = None
        self._last_aug_ind_sig: Optional[Tuple[bool, str]] = None
        self._last_step_sig: Optional[Tuple] = None
        self._last_s_tier_sig: Optional[Tuple] = None
        self._last_s_tier_active_idx: int = -2
        self._last_unlock_badge_sig: Optional[Tuple[bool, str, bool]] = None
        self._latest_step_guide: Optional[Dict[str, Any]] = None
        self._s_tier_buttons: List[Tuple[MetaComp, QPushButton]] = []
        self._icon_cache: Dict[str, QPixmap] = {}
        self.all_teams: List[MetaComp] = []
        self.target_champs: List[str] = []
        self.active_comp: Optional[MetaComp] = None
        self.manual_owned: set[str] = set()
        self.early_lvl: int = 5

        self._dragging = False
        self._drag_offset = QPoint()
        self._current_y: float = 0.0
        self._target_y: float = 0.0
        self._click_through_active: bool = False

        self.setWindowTitle("HextechTFT")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.resize(cfg.overlay_w, cfg.overlay_h)

        # Position at saved X clamped into current virtual desktop (or centered on primary if unset / monitor unplugged)
        primary = QGuiApplication.primaryScreen()
        scr = primary.geometry() if primary is not None else QRect(0, 0, 1920, 1080)
        vg = primary.virtualGeometry() if primary is not None else scr
        default_x = scr.x() + max(0, (scr.width() - self.width()) // 2)
        if cfg.overlay_x == -1:
            x = default_x
        else:
            vg_min_x = vg.x()
            vg_max_x = vg.x() + max(0, vg.width() - self.width())
            if cfg.overlay_x + self.width() <= vg.x() or cfg.overlay_x >= vg.x() + vg.width():
                x = default_x
            else:
                x = max(vg_min_x, min(vg_max_x, cfg.overlay_x))
        target_scr = QGuiApplication.screenAt(QPoint(x + self.width() // 2, scr.y() + 20)) or primary
        t_geo = target_scr.geometry() if target_scr is not None else scr
        if target_scr is None or not vg.contains(QPoint(x + self.width() // 2, t_geo.y() + 20)):
            x = max(scr.x(), min(scr.x() + max(0, scr.width() - self.width()), default_x))
            t_geo = scr
        self._target_y = float(t_geo.y()) if self.pinned else float(t_geo.y() - self.height() + 14)
        self._current_y = self._target_y
        self.move(x, int(self._current_y))

        self._build_ui()
        init_ps = str(
            getattr(self.runner, "play_style_override", getattr(self.cfg, "play_style_override", "auto")) or "auto"
        )
        self.set_play_style_visual(init_ps)

        # 40Hz hover detector (4Hz when pinned) + on-demand 60fps Y-slide animator (0% CPU when idle/hidden)
        self._hover_timer = QTimer(self)
        self._hover_timer.setInterval(250 if self.pinned else 25)
        self._hover_timer.timeout.connect(self._poll_cursor_hover)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._step_slide_animation)

        self.runner.s_tier_signal.connect(self._on_s_tier_suggestions)
        if hasattr(self.runner, "step_guide_signal"):
            self.runner.step_guide_signal.connect(self.update_step_guide)
        if getattr(self.db, "comps", None):
            self.set_teams_list(list(self.db.comps))

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        hwnd = int(self.winId())
        want_ct = self._should_click_through()
        apply_win32_acrylic_blur(hwnd, no_activate=True, click_through=want_ct)
        self._click_through_active = want_ct
        live_auto = self._is_live_autoplay_active()
        self._hover_timer.setInterval(250 if (self.pinned and not live_auto) else 25)
        if not self._hover_timer.isActive():
            self._hover_timer.start()
        if abs(self._target_y - self._current_y) >= 0.8:
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        elif self._anim_timer.isActive():
            self._anim_timer.stop()
        self.refresh_target_strip()

    def hideEvent(self, ev) -> None:
        if self._hover_timer.isActive():
            self._hover_timer.stop()
        if self._anim_timer.isActive():
            self._anim_timer.stop()
        super().hideEvent(ev)

    def set_foreground_state(self, is_tft_fg: bool, is_app_fg: bool, dnd_mode: bool) -> None:
        """Suppress overlay completely (0% CPU, zero slide-down) when user works outside TFT/App in DND mode."""
        self.dnd_mode = bool(dnd_mode)
        self.set_dnd_visual(self.dnd_mode)
        if self.dnd_mode and not (is_tft_fg or is_app_fg):
            self._suppressed_by_dnd = True
            if self._hover_timer.isActive():
                self._hover_timer.stop()
            if self._anim_timer.isActive():
                self._anim_timer.stop()
            if self.isVisible():
                self.hide()
            return

        if self.cfg.show_overlay_on_start:
            self._suppressed_by_dnd = False
            if not self.isVisible():
                self.show()
            if self.isVisible():
                self._hover_timer.setInterval(250 if self.pinned else 25)
                if not self._hover_timer.isActive():
                    self._hover_timer.start()
                if abs(self._target_y - self._current_y) >= 0.8:
                    if not self._anim_timer.isActive():
                        self._anim_timer.start()
                elif self._anim_timer.isActive():
                    self._anim_timer.stop()
        else:
            self._suppressed_by_dnd = False
            if self.isVisible():
                self.hide()
            if self._hover_timer.isActive():
                self._hover_timer.stop()
            if self._anim_timer.isActive():
                self._anim_timer.stop()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 8, 14, 14)
        root.setSpacing(5)

        # Row 1: Quick action buttons
        r1 = QHBoxLayout()
        r1.setSpacing(5)

        self.safe_badge = QLabel("🛡️ SAFE")
        self.safe_badge.setToolTip("Safe Co-Pilot Mode: 100% chỉ đọc, khóa cứng mọi thao tác chuột/phím tự động")
        self.safe_badge.setStyleSheet(
            "color: #6EE7B7; font-weight: 900; background: rgba(16,185,129,0.22);"
            " border: 1px solid rgba(52,211,153,0.65); border-radius: 10px; padding: 2px 8px; font-size: 10px;"
        )
        r1.addWidget(self.safe_badge)

        self.btn_auto = self._pill_btn(f"TẮT ({self.cfg.hotkey_auto.upper()})", "#38BDF8")
        self.btn_auto.clicked.connect(self.runner.toggle_auto)
        r1.addWidget(self.btn_auto)

        self.btn_xa = self._pill_btn(f"XẢ ({self.cfg.hotkey_xa.upper()})", "#FB923C")
        self.btn_xa.clicked.connect(self.runner.toggle_xa)
        r1.addWidget(self.btn_xa)

        self.btn_roll = self._pill_btn(f"ROLL ({self.cfg.hotkey_roll.upper()})", "#34D399")
        self.btn_roll.clicked.connect(self.runner.toggle_roll)
        r1.addWidget(self.btn_roll)

        self.gold_lbl = QLabel("Vàng: --")
        self.gold_lbl.setStyleSheet(
            "color: #FDE68A; font-weight: 800; background: rgba(245,208,138,0.16);"
            " border: 1px solid rgba(245,208,138,0.45); border-radius: 11px; padding: 2px 10px; font-size: 11px;"
        )
        r1.addWidget(self.gold_lbl)

        self.btn_flip = self._pill_btn(f"⇄ ĐẢO ({self.cfg.hotkey_dao.upper()})", "#E2E8F0")
        self.btn_flip.setToolTip("Đảo vị trí đội hình bàn cờ trái ⇄ phải (trong Safe Mode chỉ lật Bóng Ma HUD)")
        self.btn_flip.clicked.connect(self.runner.trigger_mirror_board)
        r1.addWidget(self.btn_flip)

        btn_board = self._pill_btn("⬡ SA BÀN", "#7DD3FC")
        btn_board.clicked.connect(self.on_open_board)
        r1.addWidget(btn_board)

        self.btn_aug = self._pill_btn("⚡ LÕI", "#FBBF24")
        self.btn_aug.setToolTip("Mở Cố Vấn Lõi Nâng Cấp (So sánh 3 Lõi & Bảng Xếp Hạng Mùa 19)")
        self.btn_aug.clicked.connect(self._on_open_augments_clicked)
        r1.addWidget(self.btn_aug)

        btn_art = self._pill_btn("👑 CỔ VẬT", "#FDE68A")
        btn_art.clicked.connect(self.on_open_artifacts)
        r1.addWidget(btn_art)

        self.btn_scout = self._pill_btn(f"🔭 SCOUT ({self.cfg.hotkey_scout.upper()})", "#A5F3FC")
        self.btn_scout.clicked.connect(self.runner.trigger_scout_7)
        r1.addWidget(self.btn_scout)

        self.btn_orb = self._pill_btn("✨ NHẶT ĐỒ", "#C4B5FD")
        self.btn_orb.clicked.connect(self.runner.toggle_orb_pickup)
        r1.addWidget(self.btn_orb)

        self.btn_qwen = self._pill_btn("🧠 QWEN", "#F9A8D4")
        self.btn_qwen.clicked.connect(self.runner.toggle_qwen)
        r1.addWidget(self.btn_qwen)

        self.btn_agent = self._pill_btn("🤖 SHADOW", "#34D399")
        self.btn_agent.setToolTip("Shadow Agent HUD (vẽ mũi tên 22+ thao tác Computer-Use trong Safe Mode; bấm chạy Auto Agent khi đã tắt Safe Mode)")
        self.btn_agent.clicked.connect(self._on_agent_btn_clicked)
        r1.addWidget(self.btn_agent)

        self.btn_flex = self._pill_btn("🎯 FLEX", "#6EE7B7")
        self.btn_flex.clicked.connect(self.runner.toggle_flex)
        r1.addWidget(self.btn_flex)

        self.btn_style = self._pill_btn("🎯 AUTO", "#7DD3FC")
        self.btn_style.setToolTip(
            "Chế độ lên cấp / Slow Roll (Bấm để chuyển nhanh: AUTO → LV5 → LV6 → LV7 → FAST8 → FAST9)"
        )
        self.btn_style.clicked.connect(self._cycle_play_style)
        r1.addWidget(self.btn_style)

        r1.addStretch()

        self.btn_dnd = self._pill_btn("🌙 DND", "#A5B4FC" if self.dnd_mode else "#94A3B8")
        self.btn_dnd.setToolTip("Không Làm Phiền (DND): Tự ẩn Overlay/HUD, tắt âm & chặn phím tắt khi làm việc ngoài TFT")
        self.btn_dnd.clicked.connect(self._on_dnd_btn_clicked)
        self.set_dnd_visual(self.dnd_mode)
        r1.addWidget(self.btn_dnd)

        btn_qs = self._pill_btn("⚙", "#CBD5E1")
        btn_qs.setToolTip("Cài đặt nhanh")
        btn_qs.setFixedWidth(28)
        btn_qs.clicked.connect(self.on_open_quick_settings)
        r1.addWidget(btn_qs)

        self.btn_pin = self._pill_btn("📌", "#FDE68A" if self.pinned else "#94A3B8")
        self.btn_pin.setFixedWidth(28)
        self.btn_pin.setToolTip("Ghim Overlay luôn mở (Tắt = Tự trượt xuống khi di chuột lên mép trên cùng)")
        self.btn_pin.clicked.connect(self._toggle_pin)
        r1.addWidget(self.btn_pin)
        root.addLayout(r1)

        # Row 2: Comp Switcher + Meta stats + Roll Odds 5-slot
        r2 = QHBoxLayout()
        r2.setSpacing(6)

        btn_prev = self._pill_btn("◀", "#CBD5E1")
        btn_prev.setFixedWidth(26)
        btn_prev.setToolTip("Team trước (F12)")
        btn_prev.clicked.connect(lambda: self.runner.hotkey_action_signal.emit("prev_team"))
        r2.addWidget(btn_prev)

        self.comp_cb = QComboBox()
        self.comp_cb.setFixedHeight(26)
        self.comp_cb.setMinimumWidth(205)
        self.comp_cb.setStyleSheet("QComboBox { padding: 1px 8px; font-size: 11px; }")
        self.comp_cb.addItem("Chọn đội hình...")
        self.comp_cb.currentIndexChanged.connect(self._on_combo_pick)
        r2.addWidget(self.comp_cb)

        btn_next = self._pill_btn("▶", "#CBD5E1")
        btn_next.setFixedWidth(26)
        btn_next.setToolTip("Team sau (PageDown)")
        btn_next.clicked.connect(lambda: self.runner.hotkey_action_signal.emit("next_team"))
        r2.addWidget(btn_next)

        self.meta_lbl = QLabel("META • Chọn đội hình để xem thống kê")
        self.meta_lbl.setStyleSheet(
            "background: rgba(14,116,144,0.38); color: #ECFEFF; border: 1px solid rgba(56,189,248,0.45);"
            " border-radius: 9px; padding: 2px 9px; font-size: 10px; font-weight: 700;"
        )
        r2.addWidget(self.meta_lbl)

        self.odds_lbl = QLabel("Tỉ lệ Roll (5 ô): chọn tướng để tính xác suất")
        self.odds_lbl.setStyleSheet(
            "background: rgba(30,58,138,0.42); color: #E0F2FE; border: 1px solid rgba(56,189,248,0.35);"
            " border-radius: 9px; padding: 2px 9px; font-size: 10px; font-weight: 700;"
        )
        r2.addWidget(self.odds_lbl, 1)
        root.addLayout(r2)

        # Row 3: Live 4-Stage Build Stepper (GIỮ MÁU L4-7 button + Active Stage/Lineup/+Add + Set 19 Unlock Pill)
        r3 = QHBoxLayout()
        r3.setSpacing(6)
        self.btn_early_lvl = self._pill_btn(f"GIỮ MÁU L{self.early_lvl}", "#6EE7B7")
        self.btn_early_lvl.setToolTip("Bấm để xem nhanh line giữ máu Lv4 → Lv5 → Lv6 → Lv7 của MetaTFT")
        self.btn_early_lvl.clicked.connect(self._cycle_early_level)
        r3.addWidget(self.btn_early_lvl)

        self.early_lbl = QLabel("Chọn bài để mở lộ trình 4 giai đoạn & line giữ máu")
        self.early_lbl.setStyleSheet("font-size: 10px; color: #CBD5E1; font-weight: 600;")
        r3.addWidget(self.early_lbl, 1)

        self.unlock_pill_lbl = QLabel("")
        self.unlock_pill_lbl.setStyleSheet(_UNLOCK_PILL_PENDING_QSS)
        self.unlock_pill_lbl.setMaximumWidth(270)
        self.unlock_pill_lbl.setVisible(False)
        r3.addWidget(self.unlock_pill_lbl)
        root.addLayout(r3)

        # Row 3b: 1-Click Tier S Quick-Select Pills (populated by default with top 3 Tier S comps)
        self.s_tier_wrap = QHBoxLayout()
        self.s_tier_wrap.setSpacing(5)
        root.addLayout(self.s_tier_wrap)

        # Row 4: Target Champions Avatar Strip (scrollable horizontal)
        strip_scroll = QScrollArea()
        strip_scroll.setFixedHeight(84)
        strip_scroll.setWidgetResizable(True)
        strip_scroll.setFrameShape(QFrame.Shape.NoFrame)
        strip_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        strip_scroll.viewport().setStyleSheet("background: transparent;")
        strip_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip_host = QWidget()
        self.strip_host.setStyleSheet("background: transparent;")
        self.strip_lay = QHBoxLayout(self.strip_host)
        self.strip_lay.setContentsMargins(0, 2, 0, 2)
        self.strip_lay.setSpacing(6)
        self.strip_lay.addStretch()
        strip_scroll.setWidget(self.strip_host)
        root.addWidget(strip_scroll)

        # Bottom hint bar
        hint = QLabel("Rê chuột lên mép trên cùng để mở • Kéo ngang để dời • Bấm 📌 Ghim để giữ mở")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("font-size: 9px; color: rgba(148, 163, 184, 0.78);")
        root.addWidget(hint)

    @staticmethod
    def _pill_btn(text: str, color: str) -> QPushButton:
        b = QPushButton(text)
        b.setFixedHeight(24)
        b.setStyleSheet(
            f"QPushButton {{ background: rgba(255,255,255,0.08); color: {color}; border: 1px solid rgba(255,255,255,0.16);"
            " border-top: 1px solid rgba(255,255,255,0.28); border-radius: 10px; font-weight: 700; font-size: 10px; padding: 1px 8px; }"
            "QPushButton:hover { background: rgba(56,189,248,0.28); color: #FFFFFF; border-color: rgba(56,189,248,0.72); }"
        )
        return b

    # ---- Paint Liquid Glass Backdrop + Bottom Specular Handle ----
    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(1, 0, self.width() - 2, self.height() - 2)

        grad = QLinearGradient(0, 0, 0, self.height())
        grad.setColorAt(0.0, QColor(10, 18, 34, 232))
        grad.setColorAt(1.0, QColor(6, 11, 22, 240))
        p.setBrush(grad)
        p.setPen(QPen(QColor(125, 211, 252, 95), 1.2))
        p.drawRoundedRect(r, 16, 16)

        # Top specular highlight
        p.setPen(QPen(QColor(255, 255, 255, 60), 1.0))
        p.drawLine(18, 1, self.width() - 18, 1)

        # Glowing bottom drag handle pill (visible even when tucked at top edge!)
        hw = 96
        hx = (self.width() - hw) / 2.0
        hy = self.height() - 8.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(56, 189, 248, 210))
        p.drawRoundedRect(QRectF(hx, hy, hw, 4.0), 2.0, 2.0)

    # ---- Hover & 60fps Slide Animation ----
    def _current_screen_rect(self) -> QRect:
        scr = QGuiApplication.screenAt(self.geometry().center()) or QGuiApplication.primaryScreen()
        return scr.geometry()

    def _is_live_autoplay_active(self) -> bool:
        if bool(getattr(self.runner, "safe_mode", True)):
            return False
        return bool(
            getattr(self.runner, "auto_running", False)
            or getattr(self.runner, "xa_running", False)
            or getattr(self.runner, "agent_autoplay_enabled", False)
        )

    def _is_bot_input_recent(self) -> bool:
        ctrl = getattr(self.runner, "controller", None)
        if ctrl is None:
            return False
        if bool(getattr(ctrl, "is_bot_dragging", False)) or bool(getattr(ctrl, "is_bot_moving", False)):
            return True
        last_ts = float(getattr(ctrl, "last_bot_input_ts", 0.0) or 0.0)
        return last_ts > 0.0 and (time.time() - last_ts) < 0.8

    def _should_click_through(self) -> bool:
        return self._is_live_autoplay_active() and not _is_alt_held()

    def _set_click_through(self, enabled: bool) -> None:
        want = bool(enabled)
        if want == self._click_through_active:
            return
        self._click_through_active = want
        if self.isVisible():
            set_win32_click_through(int(self.winId()), want)

    def _poll_cursor_hover(self) -> None:
        if not self.isVisible() or self._dragging:
            return
        live_auto = self._is_live_autoplay_active()
        alt_held = _is_alt_held()
        bot_recent = self._is_bot_input_recent()

        # Dynamically toggle Win32 click-through so SendInput clicks/drags never hit the overlay or steal TFT focus
        self._set_click_through(live_auto and not alt_held)

        desired_iv = 250 if (self.pinned and not live_auto) else 25
        if self._hover_timer.interval() != desired_iv:
            self._hover_timer.setInterval(desired_iv)
        scr = self._current_screen_rect()
        if self.pinned:
            self.expanded = True
            self._target_y = float(scr.y())
        else:
            if (live_auto or bot_recent) and not alt_held:
                # Never expand/slide down on top-edge hover caused by bot cursor during live Autoplay
                self.expanded = False
            else:
                pos = QCursor.pos()
                in_x = self.x() - 20 <= pos.x() <= self.x() + self.width() + 20
                if not self.expanded:
                    if in_x and pos.y() <= scr.y() + 18:
                        self.expanded = True
                else:
                    # Stay expanded while cursor is inside overlay bounds (+24px cushion)
                    if not (in_x and pos.y() <= scr.y() + self.height() + 24):
                        self.expanded = False

            self._target_y = float(scr.y()) if self.expanded else float(scr.y() - self.height() + 14)

        if abs(self._target_y - self._current_y) >= 0.8 and not self._anim_timer.isActive():
            self._anim_timer.start()

    def _step_slide_animation(self) -> None:
        if not self.isVisible() or self._dragging:
            return
        diff = self._target_y - self._current_y
        if abs(diff) < 0.8:
            self._current_y = self._target_y
            target_int = int(round(self._current_y))
            if self.y() != target_int:
                self.move(self.x(), target_int)
            if self._anim_timer.isActive():
                self._anim_timer.stop()
            return
        self._current_y += diff * 0.24
        self.move(self.x(), int(round(self._current_y)))

    def _toggle_pin(self) -> None:
        self.pinned = not self.pinned
        self.cfg.overlay_pinned = self.pinned
        self.cfg.save()
        self.btn_pin.setStyleSheet(
            f"QPushButton {{ background: {'rgba(245,158,11,0.32)' if self.pinned else 'rgba(255,255,255,0.08)'};"
            f" color: {'#FDE68A' if self.pinned else '#94A3B8'}; border: 1px solid rgba(255,255,255,0.20);"
            " border-radius: 10px; font-weight: 700; font-size: 10px; }}"
        )
        scr = self._current_screen_rect()
        if self.pinned:
            self.expanded = True
            self._target_y = float(scr.y())
        else:
            pos = QCursor.pos()
            in_x = self.x() - 20 <= pos.x() <= self.x() + self.width() + 20
            self.expanded = bool(in_x and pos.y() <= scr.y() + self.height() + 24)
            self._target_y = float(scr.y()) if self.expanded else float(scr.y() - self.height() + 14)
        self._hover_timer.setInterval(250 if self.pinned else 25)
        if abs(self._target_y - self._current_y) >= 0.8 and not self._anim_timer.isActive():
            self._anim_timer.start()

    # Horizontal drag support
    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_offset = ev.globalPosition().toPoint() - self.pos()

    def mouseMoveEvent(self, ev) -> None:
        if self._dragging:
            nx = ev.globalPosition().toPoint().x() - self._drag_offset.x()
            self.move(nx, self.y())

    def mouseReleaseEvent(self, ev) -> None:
        if self._dragging:
            self._dragging = False
            self.cfg.overlay_x = self.x()
            self.cfg.save()

    # ---- Data Updates ----
    def set_teams_list(self, teams: List[MetaComp]) -> None:
        self.all_teams = _order_teams_tier_s_first(list(teams or []))
        self.comp_cb.blockSignals(True)
        self.comp_cb.clear()
        self.comp_cb.addItem("Chọn đội hình...", None)
        s_rank_counter = 0
        matched_idx = -1
        for idx, c in enumerate(self.all_teams):
            if _is_tier_s_comp(c):
                s_rank_counter += 1
                rank = _get_tier_s_rank(c, s_rank_counter)
                label = f"⭐ [S#{rank}] {c.title} ({c.avg_place}) • {c.play_style}"
            else:
                label = f"[{c.tier}] {c.title} ({c.avg_place})"
            self.comp_cb.addItem(label, c)
            if matched_idx < 0 and _comps_equal(self.active_comp, c):
                matched_idx = idx
        if matched_idx >= 0:
            self.comp_cb.setCurrentIndex(matched_idx + 1)
        self.comp_cb.blockSignals(False)
        self._render_default_tier_s_pills()

    def _on_combo_pick(self, idx: int) -> None:
        if idx <= 0:
            return
        comp = self.comp_cb.itemData(idx)
        if isinstance(comp, MetaComp):
            self.comp_selected_signal.emit(comp)
        elif idx - 1 < len(self.all_teams):
            self.comp_selected_signal.emit(self.all_teams[idx - 1])

    def update_targets(self, targets: List[str], comp: Optional[MetaComp]) -> None:
        comp_changed = not _comps_equal(self.active_comp, comp)
        self.target_champs = list(targets)
        self.active_comp = comp
        if comp_changed:
            # Preserve fresh step_guide already emitted by runner.set_targets() for this exact comp
            lg = self._latest_step_guide if isinstance(self._latest_step_guide, dict) else None
            lg_matches = False
            if lg and comp is not None:
                comp_ck_l = str(getattr(comp, "cluster_key", "") or "").strip()
                lg_id = str(lg.get("comp_id") or "").strip()
                lg_title = str(lg.get("comp_title") or "").strip()
                lg_matches = (bool(comp_ck_l) and lg_id == comp_ck_l) or (bool(lg_title) and lg_title == comp.title)
            if not lg_matches:
                self._latest_step_guide = None
                self._last_step_sig = None
        if comp:
            self.meta_lbl.setText(f"META • {comp.title} • {comp.play_style} • {comp.avg_place}")
            comp_ck = str(getattr(comp, "cluster_key", "") or "").strip()
            match_idx = -1
            for i, t in enumerate(self.all_teams):
                if t is comp:
                    match_idx = i
                    break
            if match_idx < 0 and comp_ck:
                first_ck_idx = -1
                for i, t in enumerate(self.all_teams):
                    if str(getattr(t, "cluster_key", "") or "").strip() == comp_ck:
                        if first_ck_idx < 0:
                            first_ck_idx = i
                        if getattr(t, "source", "") == getattr(comp, "source", ""):
                            match_idx = i
                            break
                if match_idx < 0:
                    match_idx = first_ck_idx
            if match_idx < 0:
                for i, t in enumerate(self.all_teams):
                    if t.title == comp.title:
                        match_idx = i
                        break
            if match_idx >= 0:
                self.comp_cb.blockSignals(True)
                self.comp_cb.setCurrentIndex(match_idx + 1)
                self.comp_cb.blockSignals(False)
            if self._latest_step_guide is None:
                self._render_comp_default_stepper(comp)
        else:
            self.meta_lbl.setText("META • Đội hình tự chọn")
            self.early_lbl.setText("Chọn bài MetaTFT để xem lộ trình 4 giai đoạn & line giữ máu Lv4-7")
            self._set_unlock_pill("", pending=False, done=False)
        self._refresh_s_tier_active_highlight()
        odds = self.runner.live_pool.calc_targets_roll_odds(max(6, self.runner.current_level), self.target_champs)
        if self.target_champs:
            self.odds_lbl.setText(f"Tỉ lệ Roll 5 ô (Lv{max(6, self.runner.current_level)}): {odds['hit_any_pct']:.1f}% ra mục tiêu")
        self.refresh_target_strip()

    def update_active_comp(self, comp: MetaComp) -> None:
        self.active_comp = comp
        self._refresh_s_tier_active_highlight()
        if self._latest_step_guide is None:
            self._render_comp_default_stepper(comp)

    def _cycle_early_level(self) -> None:
        self.early_lvl = {4: 5, 5: 6, 6: 7, 7: 4}.get(self.early_lvl, 5)
        self.btn_early_lvl.setText(f"GIỮ MÁU L{self.early_lvl}")
        self._render_early_line()

    def _render_early_line(self) -> None:
        if not self.active_comp or not self.active_comp.early_options:
            self.early_lbl.setText("Đang tải line giữ máu MetaTFT...")
            return
        opts = self.active_comp.early_options.get(str(self.early_lvl))
        if not opts:
            self.early_lbl.setText(f"Chưa có dữ liệu giữ máu Lv{self.early_lvl}")
            return
        best = opts[0]
        names = [self.db.champions[c].name if c in self.db.champions else c.title() for c in best["champs"]]
        self.early_lbl.setText(f"Lv{self.early_lvl} (Avg #{best['avg']:.2f}): {' + '.join(names)}")

    def _set_unlock_pill(self, text: str, pending: bool = True, done: bool = False, tooltip: str = "") -> None:
        clean = str(text or "").strip()
        visible = bool(clean)
        sig = (visible, clean, bool(done and not pending))
        if sig == self._last_unlock_badge_sig:
            return
        self._last_unlock_badge_sig = sig
        if not visible:
            self.unlock_pill_lbl.setVisible(False)
            self.unlock_pill_lbl.setText("")
            return
        full_tip = str(tooltip or clean).strip()
        if done and not pending:
            disp = clean if clean.startswith("✅") else f"✅ {clean.lstrip('🔓 ').strip()}"
            self.unlock_pill_lbl.setStyleSheet(_UNLOCK_PILL_DONE_QSS)
        else:
            disp = clean if clean.startswith("🔓") else f"🔓 {clean}"
            self.unlock_pill_lbl.setStyleSheet(_UNLOCK_PILL_PENDING_QSS)
        compact_disp = disp if len(disp) <= 36 else (disp[:35] + "…")
        self.unlock_pill_lbl.setText(compact_disp)
        self.unlock_pill_lbl.setToolTip(f"Nhiệm vụ Mở Khóa Mùa 19: {full_tip}")
        self.unlock_pill_lbl.setVisible(True)

    def _champ_disp(self, ck: str) -> str:
        s = str(ck or "").strip()
        if not s:
            return ""
        ch = self.db.champions.get(s) or self.db.champions.get(s.lower())
        return ch.name if ch is not None else s.title()

    def _render_comp_default_stepper(self, comp: MetaComp) -> None:
        """Render an initial 4-stage build stepper preview before live step_guide_signal fires."""
        for getter in ("get_step_guide", "get_active_step_guide"):
            fn = getattr(self.runner, getter, None)
            if callable(fn):
                try:
                    res = fn()
                    if isinstance(res, dict) and res:
                        self.update_step_guide(res)
                        return
                except Exception:
                    pass

        unlock_s = _extract_unlock_text(comp, compact=True)
        tier_bp = get_tier_s_blueprint(comp)
        if isinstance(tier_bp, dict) and tier_bp.get("stage_boards"):
            sb = tier_bp["stage_boards"]
            base_board = sb.get(4) or sb.get(5) or []
            next_board = sb.get(5) or sb.get(6) or []
            lineup = [self._champ_disp(c) for c in list(base_board)[:5]]
            add_cands = [self._champ_disp(c) for c in next_board if self._champ_disp(c) not in lineup][:2]
            lt = tier_bp.get("level_timings") or getattr(comp, "level_timings", None) or {}
            t6 = lt.get(6)
            timing = (
                f"Lv6 @ {int(t6[0])}-{int(t6[1])}"
                if isinstance(t6, (tuple, list)) and len(t6) >= 2
                else "Lv6 @ 3-2"
            )
            next_lvl = 5
        else:
            opts = (comp.early_options or {}).get(str(self.early_lvl)) or (comp.early_options or {}).get("5") or (comp.early_options or {}).get("4")
            if opts:
                lineup = [self._champ_disp(c) for c in (opts[0].get("champs") or [])[:5]]
            else:
                by_cost = sorted(
                    list(comp.champs or []),
                    key=lambda k: (self.db.champions[k].cost if k in self.db.champions else 3, k),
                )
                lineup = [self._champ_disp(c) for c in by_cost[:4]]
            ps_low = str(comp.play_style or "Fast 8").lower()
            timing = (
                "Lv5 @ 3-1" if ("lvl 5" in ps_low or "lv5" in ps_low)
                else ("Lv6 @ 3-2" if ("lvl 6" in ps_low or "lv6" in ps_low)
                      else ("Lv7 @ 4-1" if ("lvl 7" in ps_low or "lv7" in ps_low)
                            else ("Lv9 @ 5-1" if ("fast 9" in ps_low or "fast9" in ps_low) else "Lv8 @ 4-2")))
            )
            by_cost_desc = sorted(
                list(comp.champs or []),
                key=lambda k: (-(self.db.champions[k].cost if k in self.db.champions else 1), k),
            )
            add_cands = [self._champ_disp(c) for c in by_cost_desc if self._champ_disp(c) not in lineup][:2]
            next_lvl = 0
        self.update_step_guide(
            {
                "phase_badge": "S2 Mở bài",
                "next_level_timing": timing,
                "current_champs": lineup,
                "add_champs": add_cands,
                "next_level": next_lvl,
                "unlock_badge_vi": unlock_s,
                "unlock_pending": bool(unlock_s),
                "unlock_done": False,
                "_synthetic_preview": True,
            }
        )
        # Keep _latest_step_guide None for synthetic previews so comp_details arrival can refine early lineup
        self._latest_step_guide = None

    def update_step_guide(self, guide: dict) -> None:
        """Update Live 4-Stage Build Stepper + Set 19 Unlock Pill from runner.step_guide_signal (deduplicated)."""
        if not isinstance(guide, dict) or not guide:
            self._latest_step_guide = None
            self._last_step_sig = None
            self._set_unlock_pill("", pending=False, done=False)
            if self.active_comp is None:
                self.early_lbl.setText("Chọn bài MetaTFT để xem lộ trình 4 giai đoạn & line giữ máu Lv4-7")
            return
        if not guide.get("_synthetic_preview"):
            self._latest_step_guide = dict(guide)

        stage_badge = _normalize_stage_badge(
            guide.get("phase_badge")
            or guide.get("phase_label_vi")
            or guide.get("stage_badge")
            or guide.get("phase_label")
            or guide.get("active_stage_label")
            or guide.get("phase_name")
            or guide.get("phase"),
            guide.get("stage_idx") if "stage_idx" in guide else guide.get("step_index"),
        )
        timing_str = str(
            guide.get("next_level_timing")
            or guide.get("target_level_timing")
            or guide.get("level_timing")
            or guide.get("target_timing")
            or guide.get("timing_vi")
            or guide.get("target_level_label")
            or ""
        ).strip()
        if not timing_str and guide.get("target_level"):
            t_lvl = guide.get("target_level")
            t_st = str(guide.get("target_stage") or "").strip()
            timing_str = f"Lv{t_lvl} @ {t_st}" if t_st else f"Lv{t_lvl}"

        raw_lineup = (
            guide.get("current_champs")
            or guide.get("active_board_targets")
            or guide.get("step_champs")
            or guide.get("lineup")
            or guide.get("board_champs")
            or guide.get("champs")
            or []
        )
        lineup_names = [self._champ_disp(c) for c in list(raw_lineup)[:6] if str(c or "").strip()]
        lineup_str = " + ".join(lineup_names)

        add_hint = str(
            guide.get("next_level_hint")
            or guide.get("add_hint")
            or guide.get("next_add_vi")
            or ""
        ).strip()
        if not add_hint:
            raw_add = guide.get("add_champs") or guide.get("next_level_adds") or guide.get("next_champs") or []
            add_names = [self._champ_disp(c) for c in list(raw_add)[:2] if str(c or "").strip()]
            if add_names:
                nl = guide.get("next_level") or guide.get("target_level")
                cur_l = int(guide.get("current_level") or 0)
                show_nl = int(nl) if nl and int(nl) > cur_l else (cur_l + 1 if cur_l > 0 else 0)
                prefix = f"+Add Lv{show_nl}: " if show_nl else "+Add: "
                add_hint = prefix + ", ".join(add_names)
        elif not add_hint.startswith("+"):
            add_hint = f"+Add {add_hint}"

        fallback_summary = str(guide.get("step_summary_vi") or guide.get("summary_vi") or "").strip()

        unlock_raw = str(
            guide.get("unlock_badge_vi")
            or guide.get("unlock_mission_vi")
            or guide.get("unlock_rule_vi")
            or guide.get("unlock_text")
            or guide.get("unlock_vi")
            or ""
        ).strip()
        unlock_txt = unlock_raw
        missions_list = guide.get("active_unlock_missions") or []
        if isinstance(missions_list, (list, tuple)) and missions_list and len(unlock_raw) > 34:
            pend = [m for m in missions_list if isinstance(m, dict) and not m.get("completed")]
            pick = next((m for m in pend if m.get("urgent")), None) or (pend[0] if pend else (missions_list[0] if isinstance(missions_list[0], dict) else None))
            if isinstance(pick, dict):
                ch_n = self._champ_disp(str(pick.get("champ_key") or pick.get("champ") or ""))
                prog = str(pick.get("progress_text") or "").strip()
                m_type = str(pick.get("mission_type") or "")
                if ch_n and prog:
                    unlock_txt = f"{ch_n}: {prog}"
                elif ch_n and m_type == "stage2_rerolls":
                    unlock_txt = f"{ch_n}: {int(pick.get('required_rolls') or 4)} roll <2-4"
                elif ch_n and m_type == "equip_trait_items":
                    unlock_txt = f"{ch_n}: {int(pick.get('min_items') or 2)} đồ Beach Pop"
        unlock_done = bool(guide.get("unlock_done", False))
        unlock_pending = bool(guide.get("unlock_pending", guide.get("unlock_active", bool(unlock_txt) and not unlock_done)))

        step_sig = (
            stage_badge,
            timing_str,
            lineup_str,
            add_hint,
            fallback_summary,
            unlock_txt,
            unlock_pending,
            unlock_done,
        )
        if step_sig == self._last_step_sig:
            return
        self._last_step_sig = step_sig

        # Render styled Live 4-Stage Build Stepper into self.early_lbl
        badge_parts = [p for p in (stage_badge, timing_str) if p]
        html_chunks: List[str] = []
        if badge_parts:
            badge_col = (
                "#6EE7B7" if stage_badge.startswith("S2")
                else ("#38BDF8" if stage_badge.startswith("S3")
                      else ("#FDE047" if stage_badge.startswith("S4") else "#C084FC"))
            )
            html_chunks.append(
                f"<span style='color:{badge_col}; font-weight:900;'>[{html.escape(' • '.join(badge_parts))}]</span>"
            )
        if lineup_str:
            html_chunks.append(f"<span style='color:#E2E8F0;'>{html.escape(lineup_str)}</span>")
        elif fallback_summary:
            html_chunks.append(f"<span style='color:#E2E8F0;'>{html.escape(fallback_summary)}</span>")
        if add_hint:
            html_chunks.append(f"<span style='color:#7DD3FC; font-weight:800;'>{html.escape(add_hint)}</span>")

        if html_chunks:
            self.early_lbl.setText("  ".join(html_chunks))
        elif fallback_summary:
            self.early_lbl.setText(fallback_summary)

        if unlock_txt and (unlock_pending or unlock_done):
            self._set_unlock_pill(unlock_txt, pending=unlock_pending, done=unlock_done, tooltip=unlock_raw or unlock_txt)
        else:
            self._set_unlock_pill("", pending=False, done=False)

    def _populate_s_tier_bar(self, entries: List[Tuple[MetaComp, str, str]], header_text: str) -> None:
        sig = (
            header_text,
            tuple((c.title, str(getattr(c, "cluster_key", "")), lbl) for c, lbl, _tt in entries),
        )
        if sig == self._last_s_tier_sig:
            self._refresh_s_tier_active_highlight()
            return
        self._last_s_tier_sig = sig
        self._last_s_tier_active_idx = -2

        while self.s_tier_wrap.count():
            it = self.s_tier_wrap.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self._s_tier_buttons.clear()

        if not entries:
            return

        lbl = QLabel(header_text)
        lbl.setStyleSheet("font-size: 9px; font-weight: 900; color: #FDE68A; letter-spacing: 0.3px;")
        self.s_tier_wrap.addWidget(lbl)

        for comp, btn_label, tip in entries[:3]:
            b = QPushButton(btn_label)
            b.setFixedHeight(22)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setStyleSheet(_OVERLAY_TIER_S_INACTIVE_QSS)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c, cp=comp: self.comp_selected_signal.emit(cp))
            self.s_tier_wrap.addWidget(b)
            self._s_tier_buttons.append((comp, b))

        self.s_tier_wrap.addStretch()
        self._refresh_s_tier_active_highlight()

    def _refresh_s_tier_active_highlight(self) -> None:
        active_idx = -1
        for i, (comp, _btn) in enumerate(self._s_tier_buttons):
            if _comps_equal(self.active_comp, comp):
                active_idx = i
                break
        if active_idx == self._last_s_tier_active_idx:
            return
        self._last_s_tier_active_idx = active_idx
        for i, (_comp, btn) in enumerate(self._s_tier_buttons):
            btn.setStyleSheet(_OVERLAY_TIER_S_ACTIVE_QSS if i == active_idx else _OVERLAY_TIER_S_INACTIVE_QSS)

    def _render_default_tier_s_pills(self) -> None:
        tier_s = [c for c in self.all_teams if _is_tier_s_comp(c)][:3]
        entries: List[Tuple[MetaComp, str, str]] = []
        for idx, comp in enumerate(tier_s, start=1):
            rank = _get_tier_s_rank(comp, idx)
            avg_clean = str(getattr(comp, "avg_place", "") or f"{getattr(comp, 'avg_num', 4.20):.2f}").lstrip("#").strip()
            short_title = comp.title if len(comp.title) <= 18 else (comp.title[:17] + "…")
            btn_lbl = f"⭐ S#{rank} {short_title} • {avg_clean}"
            unlock_s = _extract_unlock_text(comp)
            tip = f"Bấm 1 click chuyển bài Tier S#{rank}: {comp.title} ({comp.play_style} • Avg {comp.avg_place})"
            if unlock_s:
                tip += f"\n🔓 Mở khóa Mùa 19: {unlock_s}"
            entries.append((comp, btn_lbl, tip))
        self._populate_s_tier_bar(entries, "⭐ TIER S:")

    def _on_s_tier_suggestions(self, top3: list) -> None:
        if not top3:
            self._render_default_tier_s_pills()
            return
        entries: List[Tuple[MetaComp, str, str]] = []
        for idx, item in enumerate(top3[:3], start=1):
            try:
                comp, _sc, reason = item
            except (TypeError, ValueError):
                continue
            avg_clean = str(getattr(comp, "avg_place", "") or f"{getattr(comp, 'avg_num', 4.20):.2f}").lstrip("#").strip()
            short_title = comp.title if len(comp.title) <= 18 else (comp.title[:17] + "…")
            if _is_tier_s_comp(comp):
                rank = _get_tier_s_rank(comp, idx)
                btn_lbl = f"⭐ S#{rank} {short_title} • {avg_clean}"
            else:
                btn_lbl = f"⭐ {short_title} • {avg_clean}"
            tip = f"Bấm 1 click chuyển sang bài gợi ý: {comp.title} ({reason})"
            unlock_s = _extract_unlock_text(comp)
            if unlock_s:
                tip += f"\n🔓 Mở khóa Mùa 19: {unlock_s}"
            entries.append((comp, btn_lbl, tip))
        if entries:
            self._populate_s_tier_bar(entries, "⭐ S-TIER:")
        else:
            self._render_default_tier_s_pills()

    def refresh_target_strip(self, force: bool = False) -> None:
        if not self.isVisible():
            return

        entries: List[Tuple[str, dict, bool]] = []
        sig_items: List[Tuple[str, bool, int, int]] = []
        for ck in self.target_champs[:12]:
            pinfo = self.runner.live_pool.get_pool_info(ck)
            owned = pinfo["own_copies"] > 0 or ck in self.manual_owned
            sig_items.append((ck, owned, int(pinfo["own_copies"]), int(pinfo["remaining"])))
            entries.append((ck, pinfo, owned))

        sig = tuple(sig_items)
        if not force and sig == self._last_strip_sig:
            return
        self._last_strip_sig = sig
        if force:
            self._icon_cache.clear()

        while self.strip_lay.count():
            it = self.strip_lay.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

        for ck, pinfo, owned in entries:
            ch = self.db.champions.get(ck)
            cost = ch.cost if ch else 1
            cc = COST_COLORS.get(cost, "#94A3B8")

            box = QFrame()
            box.setObjectName("mini_champ_box")
            box.setFixedSize(64, 76)
            box.setCursor(Qt.CursorShape.PointingHandCursor)
            box.setStyleSheet(
                f"QFrame#mini_champ_box {{ background: {'rgba(16,185,129,0.22)' if owned else 'rgba(15,23,42,0.72)'};"
                f" border: 1.5px solid {'#34D399' if owned else cc}; border-radius: 9px; }}"
            )
            bl = QVBoxLayout(box)
            bl.setContentsMargins(3, 4, 3, 3)
            bl.setSpacing(1)

            av = QLabel()
            av.setFixedSize(44, 44)
            av.setAlignment(Qt.AlignmentFlag.AlignCenter)
            av.setStyleSheet("border: none; background: transparent;")
            px = self._icon_cache.get(ck)
            if px is None:
                ip = self.db.get_champ_icon_path(ck)
                if ip and ip.exists():
                    loaded = QPixmap(str(ip))
                    if not loaded.isNull():
                        px = loaded.scaled(42, 42, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
                        self._icon_cache[ck] = px
            if px is not None:
                av.setPixmap(px)
            else:
                av.setText((ch.name[:2] if ch else ck[:2]).upper())
                av.setStyleSheet(f"color: {cc}; font-weight: 900; font-size: 12px; border: none; background: transparent;")
            bl.addWidget(av, alignment=Qt.AlignmentFlag.AlignCenter)

            nm = QLabel((ch.name if ch else ck.title())[:8])
            nm.setAlignment(Qt.AlignmentFlag.AlignCenter)
            nm.setStyleSheet("font-size: 8px; font-weight: 700; color: #F1F5F9; border: none; background: transparent;")
            bl.addWidget(nm)

            cnt = QLabel(f"{pinfo['own_copies']}/{pinfo['remaining']}")
            cnt.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cnt.setStyleSheet("font-size: 8px; font-weight: 800; color: #7DD3FC; border: none; background: transparent;")
            bl.addWidget(cnt)

            box.setToolTip(
                f"{ch.name if ch else ck.title()} ({cost}g)\n"
                f"Sở hữu: {pinfo['own_copies']}/9 • Còn lại bể chung: {pinfo['remaining']}/{pinfo['total']}\n"
                "Bấm để đánh dấu đã có"
            )
            box.mousePressEvent = lambda _e, k=ck: self._toggle_manual_owned(k)
            self.strip_lay.addWidget(box)

        self.strip_lay.addStretch()

    def _toggle_manual_owned(self, ck: str) -> None:
        if ck in self.manual_owned:
            self.manual_owned.remove(ck)
        else:
            self.manual_owned.add(ck)
        self.refresh_target_strip()

    def _on_open_augments_clicked(self) -> None:
        self.open_augments_signal.emit()
        if self.on_open_augments is not None:
            self.on_open_augments()

    def set_augment_live_indicator(self, active: bool, best_tier: str = "") -> None:
        """Highlight the ⚡ LÕI pill button with a live golden indicator when TFT Augment selection is active."""
        if not hasattr(self, "btn_aug"):
            return
        tier_s = str(best_tier or "").strip().upper()
        sig = (bool(active), tier_s)
        if sig == self._last_aug_ind_sig:
            return
        self._last_aug_ind_sig = sig
        if active:
            self.btn_aug.setText(f"⚡ LÕI ({tier_s})" if tier_s else "⚡ LÕI • LIVE")
            self.btn_aug.setStyleSheet(
                "QPushButton { background: rgba(245,158,11,0.34); color: #FEF08A;"
                " border: 1.4px solid #FDE047; border-radius: 10px;"
                " font-weight: 900; font-size: 10px; padding: 1px 8px; }"
                "QPushButton:hover { background: rgba(245,158,11,0.52); color: #FFFFFF; }"
            )
        else:
            self.btn_aug.setText("⚡ LÕI")
            self.btn_aug.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,0.08); color: #FBBF24; border: 1px solid rgba(255,255,255,0.16);"
                " border-top: 1px solid rgba(255,255,255,0.28); border-radius: 10px; font-weight: 700; font-size: 10px; padding: 1px 8px; }"
                "QPushButton:hover { background: rgba(56,189,248,0.28); color: #FFFFFF; border-color: rgba(56,189,248,0.72); }"
            )

    def _on_dnd_btn_clicked(self) -> None:
        if hasattr(self.runner, "toggle_dnd_mode"):
            self.runner.toggle_dnd_mode()
            new_val = bool(getattr(self.runner, "dnd_mode", self.cfg.dnd_mode))
        else:
            new_val = not self.dnd_mode
            self.cfg.dnd_mode = new_val
            self.cfg.save()
        self.set_dnd_visual(new_val)
        self.dnd_toggled_signal.emit(new_val)

    def set_dnd_visual(self, enabled: bool) -> None:
        val = bool(enabled)
        self.dnd_mode = val
        if not hasattr(self, "btn_dnd"):
            return
        if self._last_dnd_visual is val:
            return
        self._last_dnd_visual = val
        if val:
            self.btn_dnd.setText("🌙 DND")
            self.btn_dnd.setStyleSheet(
                "QPushButton { background: rgba(99,102,241,0.28); color: #C7D2FE;"
                " border: 1px solid rgba(129,140,248,0.68); border-radius: 10px;"
                " font-weight: 800; font-size: 10px; padding: 1px 7px; }"
                "QPushButton:hover { background: rgba(99,102,241,0.42); color: #FFFFFF; }"
            )
        else:
            self.btn_dnd.setText("☀️ DND")
            self.btn_dnd.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,0.08); color: #94A3B8;"
                " border: 1px solid rgba(255,255,255,0.16); border-radius: 10px;"
                " font-weight: 700; font-size: 10px; padding: 1px 7px; }"
                "QPushButton:hover { background: rgba(56,189,248,0.28); color: #FFFFFF; border-color: rgba(56,189,248,0.72); }"
            )

    _PLAY_STYLE_ORDER: Tuple[str, ...] = ("auto", "lvl 5", "lvl 6", "lvl 7", "Fast 8", "Fast 9")

    def _cycle_play_style(self) -> None:
        cur = str(
            getattr(self.runner, "play_style_override", getattr(self.cfg, "play_style_override", "auto")) or "auto"
        )
        try:
            idx = self._PLAY_STYLE_ORDER.index(cur)
        except ValueError:
            idx = 0
        next_mode = self._PLAY_STYLE_ORDER[(idx + 1) % len(self._PLAY_STYLE_ORDER)]
        self.set_play_style_visual(next_mode)
        if hasattr(self.runner, "set_play_style_override"):
            self.runner.set_play_style_override(next_mode)
        else:
            setattr(self.cfg, "play_style_override", next_mode)
            self.cfg.save()

    def set_play_style_visual(self, mode: str) -> None:
        if not hasattr(self, "btn_style"):
            return
        raw = str(mode or "auto").strip().lower()
        norm_map = {
            "auto": "auto",
            "lvl 5": "lvl 5",
            "lv 5": "lvl 5",
            "lv5": "lvl 5",
            "lvl 6": "lvl 6",
            "lv 6": "lvl 6",
            "lv6": "lvl 6",
            "lvl 7": "lvl 7",
            "lv 7": "lvl 7",
            "lv7": "lvl 7",
            "fast 8": "Fast 8",
            "fast8": "Fast 8",
            "fast 9": "Fast 9",
            "fast9": "Fast 9",
        }
        norm = norm_map.get(raw, "auto")
        if self._last_ps_visual == norm:
            return
        self._last_ps_visual = norm
        if norm == "auto":
            self.btn_style.setText("🎯 AUTO")
            self.btn_style.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,0.08); color: #7DD3FC; border: 1px solid rgba(255,255,255,0.16);"
                " border-top: 1px solid rgba(255,255,255,0.28); border-radius: 10px; font-weight: 700; font-size: 10px; padding: 1px 8px; }"
                "QPushButton:hover { background: rgba(56,189,248,0.28); color: #FFFFFF; border-color: rgba(56,189,248,0.72); }"
            )
            return

        style_specs: Dict[str, Tuple[str, str, str, str]] = {
            "lvl 5": ("🎯 SLOW LV5", "rgba(16,185,129,0.28)", "#6EE7B7", "rgba(52,211,153,0.82)"),
            "lvl 6": ("🎯 SLOW LV6", "rgba(245,158,11,0.32)", "#FDE047", "rgba(250,204,21,0.88)"),
            "lvl 7": ("🎯 SLOW LV7", "rgba(14,165,233,0.30)", "#BAE6FD", "rgba(56,189,248,0.86)"),
            "Fast 8": ("🎯 FAST 8", "rgba(168,85,247,0.30)", "#E9D5FF", "rgba(192,132,252,0.86)"),
            "Fast 9": ("🎯 FAST 9", "rgba(249,115,22,0.32)", "#FED7AA", "rgba(251,146,60,0.88)"),
        }
        lbl, bg, fg, bd = style_specs[norm]
        self.btn_style.setText(lbl)
        self.btn_style.setStyleSheet(
            f"QPushButton {{ background: {bg}; color: {fg}; border: 1.3px solid {bd};"
            " border-radius: 10px; font-weight: 900; font-size: 10px; padding: 1px 8px; }"
            "QPushButton:hover { background: rgba(56,189,248,0.38); color: #FFFFFF; border-color: #FFFFFF; }"
        )

    def _on_agent_btn_clicked(self) -> None:
        if self.runner.safe_mode:
            self.runner.toggle_shadow_hud()
        else:
            self.runner.toggle_agent_autoplay()

    def refresh_hotkey_labels(self) -> None:
        """Refresh hotkey text on overlay action buttons from self.cfg while respecting runner.safe_mode."""
        auto_on = bool(getattr(self.runner, "auto_running", False))
        xa_on = bool(getattr(self.runner, "xa_running", False))
        roll_on = bool(getattr(self.runner, "auto_roll", False))
        safe = bool(getattr(self.runner, "safe_mode", getattr(self.cfg, "safe_copilot_mode", True)))

        self.btn_auto.setText(f"{'BẬT' if auto_on else 'TẮT'} ({self.cfg.hotkey_auto.upper()})")
        self.btn_xa.setText(f"{'DỪNG XẢ' if xa_on else 'XẢ'} ({self.cfg.hotkey_xa.upper()})")
        self.btn_roll.setText(f"{'ROLL: BẬT' if roll_on else 'ROLL'} ({self.cfg.hotkey_roll.upper()})")
        if safe:
            self.btn_flip.setText("⇄ LẬT HUD")
        else:
            self.btn_flip.setText(f"⇄ ĐẢO ({self.cfg.hotkey_dao.upper()})")
        self.btn_scout.setText(f"🔭 SCOUT ({self.cfg.hotkey_scout.upper()})")
        self._last_safe_visual = None
        self._last_status_sig = None

    def set_safe_mode_visual(self, safe: bool) -> None:
        safe_b = bool(safe)
        dao_hk = self.cfg.hotkey_dao.upper()
        agent_on = bool(
            getattr(self.runner, "shadow_hud_enabled", True)
            if safe_b
            else getattr(self.runner, "agent_autoplay_enabled", False)
        )
        sig = (safe_b, dao_hk, agent_on)
        if sig == self._last_safe_visual:
            return
        prev_safe = self._last_safe_visual[0] if self._last_safe_visual is not None else None
        prev_dao = self._last_safe_visual[1] if self._last_safe_visual is not None else None
        self._last_safe_visual = sig
        if prev_safe != safe_b:
            if safe_b:
                self.safe_badge.setText("🛡️ SAFE")
                self.safe_badge.setStyleSheet(
                    "color: #6EE7B7; font-weight: 900; background: rgba(16,185,129,0.22);"
                    " border: 1px solid rgba(52,211,153,0.65); border-radius: 10px; padding: 2px 8px; font-size: 10px;"
                )
                for b in (self.btn_auto, self.btn_xa, self.btn_roll, self.btn_orb):
                    b.setVisible(False)
                self.btn_flip.setText("⇄ LẬT HUD")
            else:
                self.safe_badge.setText("⚠️ AUTO")
                self.safe_badge.setStyleSheet(
                    "color: #FDE68A; font-weight: 900; background: rgba(245,158,11,0.22);"
                    " border: 1px solid rgba(251,191,36,0.65); border-radius: 10px; padding: 2px 8px; font-size: 10px;"
                )
                for b in (self.btn_auto, self.btn_xa, self.btn_roll, self.btn_orb):
                    b.setVisible(True)
                self.btn_flip.setText(f"⇄ ĐẢO ({dao_hk})")
        elif not safe_b and prev_dao != dao_hk:
            self.btn_flip.setText(f"⇄ ĐẢO ({dao_hk})")
        agent_txt = (
            ("🤖 SHADOW: BẬT" if agent_on else "🤖 SHADOW")
            if safe_b
            else ("🤖 AGENT: BẬT" if agent_on else "🤖 AGENT")
        )
        if self.btn_agent.text() != agent_txt:
            self.btn_agent.setText(agent_txt)

    def update_status(self, st: dict) -> None:
        g = st.get("gold")
        has_safe = "safe_mode" in st
        safe_v = bool(st["safe_mode"]) if has_safe else None
        has_dnd = "dnd_mode" in st
        dnd_v = bool(st["dnd_mode"]) if has_dnd else None
        has_ps = "play_style_override" in st
        ps_v = str(st.get("play_style_override") or "auto") if has_ps else None
        auto_v = bool(st.get("auto"))
        xa_v = bool(st.get("xa"))
        roll_v = bool(st.get("roll"))
        orb_v = bool(st.get("orb"))
        qwen_v = bool(st.get("qwen"))
        flex_v = bool(st.get("flex"))
        shadow_v = bool(st.get("shadow_hud", True))
        agent_auto_v = bool(st.get("agent_auto"))
        hk_sig = (
            self.cfg.hotkey_auto.upper(),
            self.cfg.hotkey_xa.upper(),
            self.cfg.hotkey_roll.upper(),
            self.cfg.hotkey_dao.upper(),
        )
        sig = (
            g,
            has_safe,
            safe_v,
            has_dnd,
            dnd_v,
            has_ps,
            ps_v,
            auto_v,
            xa_v,
            roll_v,
            orb_v,
            qwen_v,
            flex_v,
            shadow_v,
            agent_auto_v,
            hk_sig,
        )
        if sig != self._last_status_sig:
            self._last_status_sig = sig
            gold_txt = f"Vàng: {g if g is not None else '--'}"
            if self.gold_lbl.text() != gold_txt:
                self.gold_lbl.setText(gold_txt)
            if has_safe:
                self.set_safe_mode_visual(bool(safe_v))
            if has_dnd:
                self.set_dnd_visual(bool(dnd_v))
            if has_ps:
                self.set_play_style_visual(str(ps_v))
            auto_txt = f"{'BẬT' if auto_v else 'TẮT'} ({hk_sig[0]})"
            if self.btn_auto.text() != auto_txt:
                self.btn_auto.setText(auto_txt)
            xa_txt = f"{'DỪNG XẢ' if xa_v else 'XẢ'} ({hk_sig[1]})"
            if self.btn_xa.text() != xa_txt:
                self.btn_xa.setText(xa_txt)
            roll_txt = f"{'ROLL: BẬT' if roll_v else 'ROLL'} ({hk_sig[2]})"
            if self.btn_roll.text() != roll_txt:
                self.btn_roll.setText(roll_txt)
            orb_txt = "NHẶT: BẬT" if orb_v else "✨ NHẶT ĐỒ"
            if self.btn_orb.text() != orb_txt:
                self.btn_orb.setText(orb_txt)
            qwen_txt = "QWEN: BẬT" if qwen_v else "🧠 QWEN"
            if self.btn_qwen.text() != qwen_txt:
                self.btn_qwen.setText(qwen_txt)
            flex_txt = "FLEX: BẬT" if flex_v else "🎯 FLEX"
            if self.btn_flex.text() != flex_txt:
                self.btn_flex.setText(flex_txt)
            if bool(st.get("safe_mode")):
                ag_txt = "🤖 SHADOW: BẬT" if shadow_v else "🤖 SHADOW"
            else:
                ag_txt = "🤖 AGENT: BẬT" if agent_auto_v else "🤖 AGENT"
            if self.btn_agent.text() != ag_txt:
                self.btn_agent.setText(ag_txt)
        self._set_click_through(self._should_click_through())

    def update_pool_summary(self, summary: dict) -> None:
        if not self.isVisible():
            return
        odds = summary.get("roll_odds") or {}
        hit_pct = odds.get("hit_any_pct", 0.0)
        zeros = odds.get("zero_odds_champs") or []
        if not self.target_champs:
            odds_txt = "Tỉ lệ Roll (5 ô): chọn tướng để tính xác suất"
        elif hit_pct <= 0.0 and zeros:
            odds_txt = f"⚠️ Lv{self.runner.current_level}: 0% ra mục tiêu (nên lên cấp!)"
        else:
            win_pct = summary.get("overall_win_chance", 50.0)
            odds_txt = f"Roll 5 ô: {hit_pct:.1f}% • Win: {win_pct:.0f}% • {summary.get('coach_action', '')[:44]}"
        if self.odds_lbl.text() != odds_txt:
            self.odds_lbl.setText(odds_txt)
        self.refresh_target_strip()
